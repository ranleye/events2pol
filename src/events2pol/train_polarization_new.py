import argparse
import glob
import os
import re
import sys

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Events2Pol path setup
# ---------------------------------------------------------------------------
EVENTS2POL_DIR = os.path.join(os.path.dirname(__file__), 'events-to-pol-u-net')
sys.path.insert(0, EVENTS2POL_DIR)

from model.model import UNet_v2 as model_arch
from events_contrast_maximization.utils.event_utils import events_to_voxel_torch  # noqa: E402

def plot_grad_flow(named_parameters, count, epoch):
    ave_grads = []
    layers = []
    for n, p in named_parameters:
        if(p.requires_grad) and ("bias" not in n):
            layers.append(n)
            ave_grads.append(p.grad.abs().mean().cpu())
    plt.plot(ave_grads, alpha=0.3, color="b")
    plt.hlines(0, 0, len(ave_grads), linewidth=1, color="k" )
    plt.xticks(range(0,len(ave_grads), 1), layers, rotation="vertical")
    plt.xlim(left=0, right=len(ave_grads))
    plt.xlabel("Layers")
    plt.ylabel("average gradient")
    plt.title("Gradient flow")
    plt.grid(True)
    if count == 200:
        plt.savefig(f'UNet_v2_grad_flow_{epoch}.png', bbox_inches='tight')
        plt.clf()

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

# Matches register.py's group_scene_variants() convention: files named 'scene_{number}
# _{extra info}_trimmed.hdf5', where '{extra info}' is optional and arbitrary, share one GT file
# under the 'scene_{number}' name (e.g. 'scene_0_CT_15_trimmed.hdf5', 'scene_0_CT_20_trimmed.hdf5'
# -> 'scene_0'), even though each variant is a separate training example.
_SCENE_VARIANT_RE = re.compile(r'^(?P<scene>scene_\d+)(?:_.+)?_trimmed\.hdf5$')


class PolarizationEventDataset(Dataset):
    """
    Loads V2E synthetic event HDF5 files and paired GT polarization labels.

    Each item is one scene (one full 180° polarizer rotation):
      - 'windows': list of voxel tensors, one per k-event window (num_bins, H, W)
      - 'gt':      float32 tensor (3, H, W) — [DoLP, sin(2·AoP), cos(2·AoP)]

    V2E HDF5 schema: single dataset 'events', shape (N, 4), dtype uint32,
    columns [t_μs, x, y, p] where p ∈ {0, 1}.

    GT .npy schema: shape (2, H, W) float32 — [DoLP, AoP_radians].

    Two on-disk layouts are supported under events_root, both matched independently:
      - '<scene_name>/*_events.h5': one file per scene subdirectory: scene name comes from the
        directory, so it's also used directly as the display/variant name.
      - '*.hdf5' (flat, no subdirectory -- e.g. raw_to_cropped_events.py's output): the GT scene
        name is recovered from the filename via the 'scene_{number}_{extra info}_trimmed' /
        '_trimmed' convention (see _SCENE_VARIANT_RE above), but the *file's own* basename is kept
        as the display/variant name, since multiple variant files legitimately share one scene
        name/GT file here.
    """

    def __init__(self, data_dir, gt_dir, subset, num_bins, sensor_size):
        """
        Args:
            data_dir:    Root data directory (contains 'training/' and 'test/' subdirs)
            gt_dir:      Root GT directory (contains 'training/' and 'test/' subdirs)
            subset:      'training' or 'test'
            num_bins:    Number of temporal bins in the voxel grid
            sensor_size: (H, W) tuple
        """
        self.num_bins = num_bins
        self.sensor_size = sensor_size  # (H, W)

        gt_subset = subset
        events_root = os.path.join(data_dir, subset)
        gt_root = os.path.join(gt_dir, gt_subset)

        self.scenes = []

        for events_path in sorted(glob.glob(os.path.join(events_root, '*', '*_events.h5'))):
            scene_name = os.path.basename(os.path.dirname(events_path))
            gt_path = os.path.join(gt_root, scene_name + '.npy')
            if os.path.exists(gt_path):
                self.scenes.append((events_path, gt_path, scene_name))

        for events_path in sorted(glob.glob(os.path.join(events_root, '*.hdf5'))):
            basename = os.path.basename(events_path)
            m = _SCENE_VARIANT_RE.match(basename)
            if m:
                scene_name = m.group('scene')
            elif basename.endswith('_trimmed.hdf5'):
                scene_name = basename[:-len('_trimmed.hdf5')]
            else:
                scene_name = os.path.splitext(basename)[0]
            gt_path = os.path.join(gt_root, scene_name + '.npy')
            if os.path.exists(gt_path):
                variant_name = os.path.splitext(basename)[0]
                self.scenes.append((events_path, gt_path, variant_name))

        if len(self.scenes) == 0:
            raise RuntimeError(
                f'No scenes found in {events_root} with matching GT in {gt_root}. '
                'Check --data_dir and --gt_dir.'
            )

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        events_path, gt_path, _ = self.scenes[idx]
        H, W = self.sensor_size

        # Load V2E events: (N, 4) uint32 — [t_μs, x, y, p]
        with h5py.File(events_path, 'r') as f:
            raw = f['events'][:]

        t = torch.from_numpy(raw[:, 0].astype(np.float32))
        x = torch.from_numpy(raw[:, 1].astype(np.float32))
        y = torch.from_numpy(raw[:, 2].astype(np.float32))
        p = torch.from_numpy(raw[:, 3].astype(np.float32)) * 2.0 - 1.0  # {0,1} → {-1,1}

        # Build voxel grids

        voxel = events_to_voxel_torch(
            x, y, t, p,
            self.num_bins, sensor_size=(H, W)
        )

        # Load GT: (2, H, W) [DoLP, AoP_radians]
        label = np.load(gt_path)
        dolp = torch.from_numpy(label[0])
        aop = torch.from_numpy(label[1])
        sin_aop = torch.sin(2.0 * aop)
        cos_aop = torch.cos(2.0 * aop)
        gt = torch.stack([dolp, sin_aop, cos_aop], dim=0)  # (3, H, W)

        return {'voxel': voxel, 'gt': gt}


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def compute_loss(pred, target, debug=False):
    """
    pred, target: (B, 3, H, W) — channels [DoLP, sin(2·AoP), cos(2·AoP)]
    Returns scalar MSE loss summed across channels.
    """
    beta = 0.6
    loss_dolp = F.mse_loss(pred[:,0], target[:,0])

    masked_mse = nn.MSELoss(reduction='none')                  # want to apply mask before summation
    sigmoid_mask = torch.sigmoid(200 * target[:,0] - 5)        # decays from 1 to 0 when GT DoLP within [0, 0.05]
    raw_loss = masked_mse(pred[:,1], target[:,1]) + masked_mse(pred[:,2], target[:,2])
    loss_aop = (raw_loss * sigmoid_mask).sum() / (sigmoid_mask.sum() + 1e-8)       # small constant added for numerical stability

    if debug:
        print(f"  loss_dolp={loss_dolp.item():.5f}  loss_aop={loss_aop.item():.5f}")
        print(f"  mask_frac={sigmoid_mask.mean().item():.4f}")
        print(f"  pred  ch0(dolp): min={pred[:,0].min():.3f}  max={pred[:,0].max():.3f}  mean={pred[:,0].mean():.3f}")
        print(f"  target ch0(dolp): min={target[:,0].min():.3f}  max={target[:,0].max():.3f}  mean={target[:,0].mean():.3f}")

    return beta * loss_dolp + (1 - beta) * loss_aop

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    os.makedirs(args.output_dir, exist_ok=True)

    # Instantiate model and optimizer
    model = model_arch(num_bins=args.num_bins).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    start_epoch = 1

    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        print(f'Resuming from {args.resume}, epoch {start_epoch}')

    sensor_size = (480, 640)  # H, W for 640×480 patches
    train_dataset = PolarizationEventDataset(
        args.data_dir, args.gt_dir, 'training',
        args.num_bins, sensor_size
    )

    test_dataset = PolarizationEventDataset(
        args.data_dir, args.gt_dir, 'test',
        args.num_bins, sensor_size
    )

    train_loader = DataLoader(dataset=train_dataset, batch_size=2, num_workers=4, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=2, num_workers=4, shuffle=False)

    print(f'Training scenes: {len(train_dataset)}  |  Val scenes: {len(test_dataset)}')

    for epoch in range(start_epoch, args.num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.num_epochs}', unit='batch')

        count = 0
        
        for batch in pbar:
            voxel = batch['voxel']       # (B, num_bins, H, W)
            gt = batch['gt'].to(device)  # (B, 3, H, W)

            optimizer.zero_grad()

            pred = model(voxel.to(device))  # (B, 3, H, W)

            loss = compute_loss(pred, gt)
            loss.backward()

            count += 1
            plot_grad_flow(model.named_parameters(), count, epoch)
            
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.5f}')

        avg_loss = epoch_loss / len(train_loader)

        # --- Validation loop ---
        model.eval()
        val_loss_total = 0.0

        with torch.no_grad():
            for batch in test_loader:
                voxel = batch['voxel']
                gt = batch['gt'].to(device)

                pred = model(voxel.to(device))

                val_loss_total += compute_loss(pred, gt).item()

        avg_val_loss = val_loss_total / len(test_loader)

        print(f'Epoch {epoch}: train_loss={avg_loss:.5f}  val_loss={avg_val_loss:.5f}')

        # Save checkpoint
        if epoch % 1 == 0:
            ckpt_path = os.path.join(args.output_dir, f'e2p_unet_epoch{epoch:03d}.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'avg_loss': avg_loss,
                'avg_val_loss': avg_val_loss,
            }, ckpt_path)
            print(f'Saved: {ckpt_path}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Finetune ET-Net for polarization reconstruction')
    parser.add_argument('--data_dir', default='data/',
                        help='Root data dir (must contain training/ and test/ subdirs)')
    parser.add_argument('--gt_dir', default='gt_labels/',
                        help='Root GT dir (must contain training/ and test/ subdirs)')
    parser.add_argument('--output_dir', default='checkpoints/',
                        help='Directory to save finetuned checkpoints')
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--num_bins', type=int, default=600,
                        help='Number of temporal bins per voxel (must match pretrained model)')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate for Adam')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='L2 weight decay. Increase (e.g. 1e-4) when unfreezing many layers.')
    parser.add_argument('--resume', default=None,
                        help='Checkpoint path to resume from')
    args = parser.parse_args()
    main(args)

