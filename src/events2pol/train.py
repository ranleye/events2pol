import argparse
import glob
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from events2pol.events2pol_unet.model.model import UNet_v2 as model_arch
from events2pol.utils.phase_voxel import build_phase_voxel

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

class EventsToPolDataset(Dataset):
    """
    Loads phase-tagged, flat V2E-schema event HDF5 files and paired GT polarization labels, as
    written by phase_crop_and_augment.py's augment stage.

    Each item is one (scene, crop window, rotation) training example:
      - 'voxel': (num_bins, H, W) phase-voxel tensor (see utils/phase_voxel.build_phase_voxel)
      - 'gt':    float32 tensor (3, H, W) -- [DoLP, sin(2*AoP), cos(2*AoP)]

    Event HDF5 schema: 'events' dataset (N, 4) uint32, columns [t_us, x, y, p] (p in {0, 1}), plus
    a sibling 'phase_deg' dataset (N,) float32 (each event's interpolated LP angle, possibly
    rotation-shifted) and a 'start_angle' file attribute (the scene's own, un-shifted start
    angle) -- binning is by phase, not by elapsed time, since the events come from a controlled
    polarizer sweep and phase is the more principled (and augmentation-compatible, via
    build_phase_voxel()'s circular wraparound) representation.

    GT .npy schema: (2, H, W) float32 -- [DoLP, AoP_radians].

    Discovers scenes from a flat '*.hdf5' layout under events_root: each file's own basename
    (without extension) is both its scene/variant name and the GT filename it must match 1:1 in
    gt_root. Unlike the older bias-variant convention (multiple files sharing one GT), every
    rotation-augmented variant here has its own distinct GT -- never one shared across variants of
    the same physical scene -- so file discovery does not need any scene-grouping regex.
    """

    def __init__(self, data_dir, gt_dir, subset, num_bins, sensor_size):
        """
        Args:
            data_dir:    Root data directory (contains 'training/' and 'test/' subdirs)
            gt_dir:      Root GT directory (contains 'training/' and 'test/' subdirs)
            subset:      'training' or 'test'
            num_bins:    Number of phase bins in the voxel grid
            sensor_size: (H, W) tuple
        """
        self.num_bins = num_bins
        self.sensor_size = sensor_size  # (H, W)

        events_root = os.path.join(data_dir, subset)
        gt_root = os.path.join(gt_dir, subset)

        self.scenes = []
        for events_path in sorted(glob.glob(os.path.join(events_root, '*.hdf5'))):
            scene_name = os.path.splitext(os.path.basename(events_path))[0]
            gt_path = os.path.join(gt_root, scene_name + '.npy')
            if os.path.exists(gt_path):
                self.scenes.append((events_path, gt_path, scene_name))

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

        with h5py.File(events_path, 'r') as f:
            raw = f['events'][:]
            phase_deg = f['phase_deg'][:]
            start_angle = float(f.attrs['start_angle'])

        x = torch.from_numpy(raw[:, 1].astype(np.float32))
        y = torch.from_numpy(raw[:, 2].astype(np.float32))
        p = torch.from_numpy(raw[:, 3].astype(np.float32)) * 2.0 - 1.0  # {0,1} → {-1,1}
        phase = torch.from_numpy(phase_deg.astype(np.float32))

        voxel = build_phase_voxel(
            x, y, phase, p, start_angle, self.num_bins, sensor_size=(H, W)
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
    train_dataset = EventsToPolDataset(
        args.data_dir, args.gt_dir, 'training',
        args.num_bins, sensor_size
    )

    val_dataset = EventsToPolDataset(
        args.data_dir, args.gt_dir, 'validation',
        args.num_bins, sensor_size
    )

    train_loader = DataLoader(dataset=train_dataset, batch_size=2, num_workers=4, shuffle=True)
    val_loader = DataLoader(dataset=val_dataset, batch_size=2, num_workers=4, shuffle=False)

    print(f'Training scenes: {len(train_dataset)}  |  Val scenes: {len(val_dataset)}')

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
            for batch in val_loader:
                voxel = batch['voxel']
                gt = batch['gt'].to(device)

                pred = model(voxel.to(device))

                val_loss_total += compute_loss(pred, gt).item()

        avg_val_loss = val_loss_total / len(val_loader)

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
                        help='Root data dir (must contain training/ and validation/ subdirs; a '
                             'test/ subdir may also exist but is never read here -- it is held '
                             'out for a single eval.py run on the final chosen checkpoint)')
    parser.add_argument('--gt_dir', default='gt_labels/',
                        help='Root GT dir (must contain training/ and validation/ subdirs; see '
                             '--data_dir)')
    parser.add_argument('--output_dir', default='checkpoints/',
                        help='Directory to save finetuned checkpoints')
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--num_bins', type=int, default=180,
                        help='Number of phase bins per voxel (must match pretrained model; 180 '
                             'bins = 1 per degree of the 180 deg polarizer sweep)')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Learning rate for Adam')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='L2 weight decay. Increase (e.g. 1e-4) when unfreezing many layers.')
    parser.add_argument('--resume', default=None,
                        help='Checkpoint path to resume from')
    args = parser.parse_args()
    main(args)

