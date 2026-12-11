import argparse
import glob
import json
import os
import random

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

from events2pol.events2pol_unet.model.model import MODEL_ARCHS
from events2pol.utils.phase_voxel import build_phase_voxel

# Defaults for the ReduceLROnPlateau args. The argparse defaults are None so that, on resume, an
# arg that was not passed can be told apart from one that was (see main()).
SCHEDULER_DEFAULTS = {
    'lr_factor': 0.3,
    'lr_patience': 5,
    'min_lr': 1e-6,
    'lr_threshold': 1e-4,
    'lr_threshold_mode': 'rel',
}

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

    def __init__(self, data_dir, gt_dir, subset, num_bins, sensor_size, voxel_rms=None):
        """
        Args:
            data_dir:    Root data directory (contains 'training/' and 'test/' subdirs)
            gt_dir:      Root GT directory (contains 'training/' and 'test/' subdirs)
            subset:      'training' or 'test'
            num_bins:    Number of phase bins in the voxel grid
            sensor_size: (H, W) tuple
            voxel_rms:   If given, every returned voxel is divided by this constant (the RMS over
                         all training-split voxel elements, computed once by
                         compute_voxel_rms.py -- the same constant must be used for every subset,
                         including this one, so no information from held-out data leaks into it).
                         Left at None, voxels are returned unnormalized.
        """
        self.num_bins = num_bins
        self.sensor_size = sensor_size  # (H, W)
        self.voxel_rms = voxel_rms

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
        return load_example(events_path, gt_path, self.num_bins, self.sensor_size, self.voxel_rms)


def load_example(events_path, gt_path, num_bins, sensor_size, voxel_rms=None):
    """
    Loads one (events file, GT file) pair into model input and target tensors. Used by
    EventsToPolDataset and by scripts that work on a single file (visualize_prediction.py).

    Args:
        events_path: phase-tagged event .hdf5 (schema in EventsToPolDataset's docstring)
        gt_path:     GT .npy, (2, H, W) float32 [DoLP, AoP_radians]
        num_bins:    number of phase bins in the voxel grid
        sensor_size: (H, W) tuple
        voxel_rms:   if given, the voxel is divided by this constant

    Returns:
        {'voxel': (num_bins, H, W) tensor, 'gt': (3, H, W) tensor [DoLP, sin(2*AoP), cos(2*AoP)]}
    """
    H, W = sensor_size

    with h5py.File(events_path, 'r') as f:
        raw = f['events'][:]
        phase_deg = f['phase_deg'][:]
        start_angle = float(f.attrs['start_angle'])

    x = torch.from_numpy(raw[:, 1].astype(np.float32))
    y = torch.from_numpy(raw[:, 2].astype(np.float32))
    p = torch.from_numpy(raw[:, 3].astype(np.float32)) * 2.0 - 1.0  # {0,1} → {-1,1}
    phase = torch.from_numpy(phase_deg.astype(np.float32))

    voxel = build_phase_voxel(x, y, phase, p, start_angle, num_bins, sensor_size=(H, W))
    if voxel_rms is not None:
        voxel = voxel / voxel_rms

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

def compute_loss(pred, target, aop_loss_weight, tau_lo, tau_hi, debug=False):
    """
    pred, target: (B, 3, H, W) — channels [DoLP(-logit), sin(2·AoP), cos(2·AoP)]. pred is the raw
    model output (no activation applied to any channel by the model itself).

    DoLP: sigmoid(pred[:,0]) against target[:,0], plain mean L1 over every pixel, unconditionally.

    AoP: the raw predicted (sin, cos) pair is normalized to unit length (target's is already
    unit-length by construction: sin²+cos²=1 exactly), then the signed angle between the two unit
    vectors is recovered via atan2(cross, dot) -- with v̂=(sin α, cos α) and v=(sin β, cos β),
    cross = sin(α−β) and dot = cos(α−β), so atan2(cross, dot) = α−β already wrapped into (−π, π],
    with no separate mod-π logic needed. Halving gives the AoP difference; .abs() gives the
    minimal circular error. Weighted by a linear ramp in GT DoLP (0 below tau_lo, 1 at/above
    tau_hi), normalized batch-wide (sum of weighted errors / sum of weights) so crops with no
    pixel above the ramp don't contribute a spurious term.

    Combined: loss_dolp + aop_loss_weight * loss_aop.

    Returns (loss, loss_dolp, loss_aop). Only loss carries gradients; the two components are
    detached and returned for logging.
    """
    eps = 1e-8

    pred_dolp = torch.sigmoid(pred[:, 0])
    loss_dolp = F.l1_loss(pred_dolp, target[:, 0])

    v_sin, v_cos = pred[:, 1], pred[:, 2]
    # eps goes *inside* the sqrt, not clamped after it: clamping the sqrt's output doesn't protect
    # its backward pass -- d(sqrt(x))/dx = 1/(2*sqrt(x)) is NaN at x=0 regardless of what happens
    # to sqrt(x) afterward, and clamp_min's own zero gradient there multiplies 0 * NaN = NaN, which
    # poisons the whole batch. Adding eps before the sqrt keeps the input strictly positive instead.
    norm = torch.sqrt(v_sin ** 2 + v_cos ** 2 + eps)
    v_sin_hat, v_cos_hat = v_sin / norm, v_cos / norm

    sin_gt, cos_gt = target[:, 1], target[:, 2]
    cross = v_sin_hat * cos_gt - v_cos_hat * sin_gt
    dot = v_sin_hat * sin_gt + v_cos_hat * cos_gt
    circular_error = (0.5 * torch.atan2(cross, dot)).abs()

    weight = ((target[:, 0] - tau_lo) / (tau_hi - tau_lo)).clamp(0, 1)
    loss_aop = (weight * circular_error).sum() / (weight.sum() + eps)

    loss = loss_dolp + aop_loss_weight * loss_aop

    if debug:
        print(f"  loss_dolp={loss_dolp.item():.5f}  loss_aop={loss_aop.item():.5f}  loss={loss.item():.5f}")
        print(f"  weight: mean={weight.mean().item():.4f}  frac_nonzero={(weight > 0).float().mean().item():.4f}")
        print(f"  pred_dolp(sigmoid): min={pred_dolp.min():.3f}  max={pred_dolp.max():.3f}  mean={pred_dolp.mean():.3f}")
        print(f"  target_dolp: min={target[:,0].min():.3f}  max={target[:,0].max():.3f}  mean={target[:,0].mean():.3f}")
        print(f"  pred AoP-vector norm (pre-normalize): mean={norm.mean().item():.5f}  min={norm.min().item():.5f}")
        print(f"  circular_error(rad): mean={circular_error.mean().item():.5f}")

    return loss, loss_dolp.detach(), loss_aop.detach()

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.exists(args.voxel_rms_path):
        raise FileNotFoundError(
            f"--voxel_rms_path {args.voxel_rms_path} does not exist. Run compute_voxel_rms.py "
            "once to produce it before training."
        )
    with open(args.voxel_rms_path) as f:
        voxel_rms = json.load(f)['rms']
    print(f'Voxel RMS (from {args.voxel_rms_path}): {voxel_rms:.6g}')

    # Seeded before the model is built, since weight initialization draws from the global torch RNG
    # (torch.manual_seed also seeds every CUDA device).
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f'Seed: {args.seed}')

    # Instantiate model and optimizer
    model = MODEL_ARCHS[args.model](num_bins=args.num_bins).to(device)
    print(f'Model: {args.model}')
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Multiplies lr by lr_factor when val loss has not improved for lr_patience epochs. Scheduler
    # args left unset (None) take their defaults here; on resume from a checkpoint with scheduler
    # state, unset ones instead keep the checkpoint's values (see below).
    sched = {
        key: getattr(args, key) if getattr(args, key) is not None else default
        for key, default in SCHEDULER_DEFAULTS.items()
    }
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=sched['lr_factor'], patience=sched['lr_patience'],
        min_lr=sched['min_lr'], threshold=sched['lr_threshold'],
        threshold_mode=sched['lr_threshold_mode'],
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    start_epoch = 1

    if args.resume:
        checkpoint = torch.load(args.resume, weights_only=True)
        # Checkpoints without a 'model' key were all trained as UNet_v2.
        checkpoint_model = checkpoint.get('model', 'UNet_v2')
        if checkpoint_model != args.model:
            raise ValueError(f'{args.resume} was trained with --model {checkpoint_model}, '
                             f'but --model {args.model} was given.')
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        # load_state_dict restores the checkpoint's lr, which is kept so the schedule continues.
        # It also restores weight_decay, which is not scheduled, so --weight_decay is reapplied.
        for group in optimizer.param_groups:
            group['weight_decay'] = args.weight_decay
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
            # Apply only the scheduler args passed explicitly on this command line. The scheduler
            # reads these attributes at every step, so changing them here takes effect directly.
            # Its best loss and bad-epoch count are kept as saved.
            overrides = {
                'factor': args.lr_factor, 'patience': args.lr_patience,
                'threshold': args.lr_threshold, 'threshold_mode': args.lr_threshold_mode,
            }
            for attr, value in overrides.items():
                if value is not None:
                    setattr(scheduler, attr, value)
            if args.min_lr is not None:
                scheduler.min_lrs = [args.min_lr] * len(optimizer.param_groups)
        else:
            print(f'WARNING: {args.resume} has no scheduler state. Starting a fresh '
                  'ReduceLROnPlateau from the checkpoint\'s lr.')
        start_epoch = checkpoint['epoch'] + 1
        print(f'Resuming from {args.resume}, epoch {start_epoch}')
        print(f'Resumed lr={optimizer.param_groups[0]["lr"]:.3g} (--lr ignored). Schedule: '
              f'factor={scheduler.factor}, patience={scheduler.patience}, '
              f'min_lr={scheduler.min_lrs[0]:.3g}, threshold={scheduler.threshold}, '
              f'threshold_mode={scheduler.threshold_mode}')

        # The checkpoint's optimizer state and weights were trained under its own recorded
        # voxel_rms/tau_lo/tau_hi/aop_loss_weight -- silently resuming under different values
        # would continue optimizing a different effective loss with no indication why metrics
        # suddenly shifted. Warn (don't error: a deliberate change, e.g. annealing tau, is valid).
        # A different seed changes the sampling order from this epoch on, so it is warned about
        # too.
        resumed_hparams = {
            'voxel_rms': voxel_rms, 'tau_lo': args.tau_lo, 'tau_hi': args.tau_hi,
            'aop_loss_weight': args.aop_loss_weight, 'seed': args.seed,
        }
        for key, current_value in resumed_hparams.items():
            checkpoint_value = checkpoint.get(key)
            if checkpoint_value is not None and checkpoint_value != current_value:
                print(f'WARNING: resuming with {key}={current_value!r}, but {args.resume} was '
                      f'last trained with {key}={checkpoint_value!r}.')

    sensor_size = (480, 640)  # H, W for 640×480 patches
    train_dataset = EventsToPolDataset(
        args.data_dir, args.gt_dir, 'training',
        args.num_bins, sensor_size, voxel_rms=voxel_rms
    )

    val_dataset = EventsToPolDataset(
        args.data_dir, args.gt_dir, 'validation',
        args.num_bins, sensor_size, voxel_rms=voxel_rms
    )

    # The training loader takes its shuffle order (and its workers' base seed) from this generator
    # instead of the global RNG. It is reseeded at the start of every epoch (see below).
    train_generator = torch.Generator()
    train_loader = DataLoader(dataset=train_dataset, batch_size=args.batch_size,
                               num_workers=args.num_workers, shuffle=True,
                               generator=train_generator)
    val_loader = DataLoader(dataset=val_dataset, batch_size=args.batch_size,
                             num_workers=args.num_workers, shuffle=False)

    print(f'Training scenes: {len(train_dataset)}  |  Val scenes: {len(val_dataset)}')

    for epoch in range(start_epoch, args.num_epochs + 1):
        # The sampling order of an epoch depends only on (seed, epoch), so a resumed run gets the
        # same order as an uninterrupted one without storing RNG state in the checkpoint.
        train_generator.manual_seed(args.seed + epoch)
        model.train()
        epoch_loss = 0.0
        epoch_dolp = 0.0
        epoch_aop = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.num_epochs}', unit='batch')

        count = 0
        
        for batch in pbar:
            voxel = batch['voxel']       # (B, num_bins, H, W)
            gt = batch['gt'].to(device)  # (B, 3, H, W)

            optimizer.zero_grad()

            pred = model(voxel.to(device))  # (B, 3, H, W)

            loss, loss_dolp, loss_aop = compute_loss(
                pred, gt, args.aop_loss_weight, args.tau_lo, args.tau_hi,
                debug=(args.debug_loss and count == 0),
            )
            loss.backward()

            count += 1
            optimizer.step()

            epoch_loss += loss.item()
            epoch_dolp += loss_dolp.item()
            epoch_aop += loss_aop.item()
            pbar.set_postfix(loss=f'{loss.item():.5f}')

        avg_loss = epoch_loss / len(train_loader)
        avg_loss_dolp = epoch_dolp / len(train_loader)
        avg_loss_aop = epoch_aop / len(train_loader)

        # --- Validation loop ---
        model.eval()
        val_loss_total = 0.0
        val_dolp_total = 0.0
        val_aop_total = 0.0

        with torch.no_grad():
            for val_count, batch in enumerate(val_loader):
                voxel = batch['voxel']
                gt = batch['gt'].to(device)

                pred = model(voxel.to(device))

                loss, loss_dolp, loss_aop = compute_loss(
                    pred, gt, args.aop_loss_weight, args.tau_lo, args.tau_hi,
                    debug=(args.debug_loss and val_count == 0),
                )
                val_loss_total += loss.item()
                val_dolp_total += loss_dolp.item()
                val_aop_total += loss_aop.item()

        avg_val_loss = val_loss_total / len(val_loader)
        avg_val_loss_dolp = val_dolp_total / len(val_loader)
        avg_val_loss_aop = val_aop_total / len(val_loader)

        # lr used for this epoch, read before the scheduler may lower it for the next one.
        epoch_lr = optimizer.param_groups[0]['lr']
        scheduler.step(avg_val_loss)
        next_lr = optimizer.param_groups[0]['lr']

        print(f'Epoch {epoch}: train_loss={avg_loss:.5f}  val_loss={avg_val_loss:.5f}  '
              f'lr={epoch_lr:.3g}')
        print(f'  components: train loss_dolp={avg_loss_dolp:.5f} loss_aop={avg_loss_aop:.5f}  |  '
              f'val loss_dolp={avg_val_loss_dolp:.5f} loss_aop={avg_val_loss_aop:.5f}')
        if next_lr < epoch_lr:
            print(f'  Val loss plateaued: lr reduced {epoch_lr:.3g} -> {next_lr:.3g}')

        # Save checkpoint
        if epoch % args.save_every == 0 or epoch == args.num_epochs:
            ckpt_path = os.path.join(args.output_dir, f'e2p_unet_epoch{epoch:03d}.pth')
            torch.save({
                'epoch': epoch,
                'model': args.model,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'lr': epoch_lr,
                'avg_loss': avg_loss,
                'avg_val_loss': avg_val_loss,
                'avg_loss_dolp': avg_loss_dolp,
                'avg_loss_aop': avg_loss_aop,
                'avg_val_loss_dolp': avg_val_loss_dolp,
                'avg_val_loss_aop': avg_val_loss_aop,
                'voxel_rms_path': args.voxel_rms_path,
                'voxel_rms': voxel_rms,
                'aop_loss_weight': args.aop_loss_weight,
                'tau_lo': args.tau_lo,
                'tau_hi': args.tau_hi,
                'seed': args.seed,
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
    parser.add_argument('--model', choices=list(MODEL_ARCHS), default='UNet_v2',
                        help='Architecture from model.py\'s MODEL_ARCHS. Must match the checkpoint '
                             'on --resume.')
    parser.add_argument('--num_epochs', type=int, default=20)
    parser.add_argument('--save_every', type=int, default=1,
                        help='Save a checkpoint every N epochs. The final epoch is always saved.')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='Training and validation batch size.')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='DataLoader worker processes (training and validation). Tune for '
                             'the machine this runs on.')
    parser.add_argument('--num_bins', type=int, default=180,
                        help='Number of phase bins per voxel (must match pretrained model; 180 '
                             'bins = 1 per degree of the 180 deg polarizer sweep)')
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Initial learning rate for Adam. Ignored with --resume, where the '
                             'checkpoint\'s current lr and schedule continue.')
    # Scheduler args: default None, filled from SCHEDULER_DEFAULTS in main(). With --resume, only
    # the ones passed explicitly override the checkpoint's saved schedule.
    resume_note = ' With --resume, overrides the checkpoint\'s value only if passed.'
    parser.add_argument('--lr_factor', type=float, default=None,
                        help='Factor ReduceLROnPlateau multiplies lr by when val loss plateaus, '
                             'strictly between 0 and 1 (default 0.3).' + resume_note)
    parser.add_argument('--lr_patience', type=int, default=None,
                        help='Epochs without val loss improvement before lr is reduced '
                             '(default 5).' + resume_note)
    parser.add_argument('--min_lr', type=float, default=None,
                        help='Lower bound on lr (default 1e-6).' + resume_note)
    parser.add_argument('--lr_threshold', type=float, default=None,
                        help='Minimum val loss improvement that resets the patience count. See '
                             '--lr_threshold_mode (default 1e-4).' + resume_note)
    parser.add_argument('--lr_threshold_mode', choices=['rel', 'abs'], default=None,
                        help="'rel': an epoch improves if val loss < best * (1 - lr_threshold). "
                             "'abs': if val loss < best - lr_threshold (default 'rel')."
                             + resume_note)
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='L2 weight decay. Increase (e.g. 1e-4) when unfreezing many layers.')
    parser.add_argument('--resume', default=None,
                        help='Checkpoint path to resume from')
    parser.add_argument('--voxel_rms_path', required=True,
                        help='Path to the JSON written by compute_voxel_rms.py. Required -- every '
                             'voxel (training and validation) is divided by its "rms" value '
                             'before being fed to the model.')
    parser.add_argument('--aop_loss_weight', type=float, default=1.0,
                        help='lambda_A: weight of the AoP loss term relative to DoLP. Tune on '
                             'validation.')
    parser.add_argument('--tau_lo', type=float, default=0.08,
                        help='GT DoLP below which the AoP loss weight is 0. Default chosen from the '
                             'GT noise measurement (E17 in docs/exp_gt_quality.md).')
    parser.add_argument('--tau_hi', type=float, default=0.12,
                        help='GT DoLP at/above which the AoP loss weight is 1 (linear ramp from '
                             'tau_lo). Default chosen from E17.')
    parser.add_argument('--seed', type=int, default=0,
                        help='Seed for weight initialization and the training sampling order. The '
                             'order of epoch N depends only on seed + N, so it is the same after '
                             'a resume.')
    parser.add_argument('--debug_loss', action='store_true',
                        help='Print compute_loss() component breakdowns for the first batch of '
                             'every epoch (train and validation).')
    args = parser.parse_args()
    # ReduceLROnPlateau checks this in its constructor, but not when the attribute is overridden
    # on resume, so it is checked here for both cases.
    if args.lr_factor is not None and not 0 < args.lr_factor < 1:
        parser.error('--lr_factor must be strictly between 0 and 1')
    main(args)

