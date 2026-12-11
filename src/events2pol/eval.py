"""
Evaluates checkpoint against test set

(1) Reports evaluation metrics:
    - DoLP: MAE, PSNR, SSIM (all pixels)
    - AoP: mean and median circular error in degrees, over all pixels (raw) and masked by GT
      DoLP using the checkpoint's own tau_lo/tau_hi (the same values train.py's compute_loss()
      was trained with) -- mean uses the full linear-ramp weight (0 below tau_lo, 1 at/above
      tau_hi), median uses a binary GT DoLP > tau_lo selection (a true weighted median has no
      clean equivalent of the training loss's weighted-mean normalization)

(2) Visualizes predicted values vs. ground truth
    - DoLP > tau_lo mask applied to AoP (GT DoLP for GT AoP and the difference image, predicted
      DoLP for predicted AoP)
    - Difference images for both DoLP and AoP, each with symmetric colour limits at the
      DIFF_PERCENTILE-th percentile of |difference| (AoP: over the GT-masked pixels when masking
      is on), stated in the panel title

Notes:
  - AoP is recovered via 0.5 * atan2(sin, cos) for both GT and prediction (for visualization only;
    landing in [-π/2, π/2]), but the circular-error metrics are computed directly from the
    (sin, cos) vector pairs via utils/eval_utils.circular_error_from_vectors(), matching
    train.py's compute_loss() exactly rather than re-deriving an equivalent formula.
  - voxel_rms/tau_lo/tau_hi are read from the checkpoint itself (not CLI args), so evaluation
    always uses exactly the values its checkpoint was trained with -- a checkpoint predating
    this change (missing these keys) cannot be evaluated here.

Usage:
    python eval.py \
        --checkpoint_path checkpoints/e2p_unet_epochXXX.pth \
        --data_dir data/ \
        --gt_dir gt_labels/ \
        --output_dir eval_output/
"""

import argparse
import csv
import os

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from events2pol.train import EventsToPolDataset
from events2pol.events2pol_unet.model.model import MODEL_ARCHS
from events2pol.utils.eval_utils import (
    shift_aop_range, psnr, mae, aop_weight, circular_error_from_vectors, diff_display_scale,
)

_REQUIRED_CHECKPOINT_KEYS = ('voxel_rms', 'tau_lo', 'tau_hi')
# Percentile of |difference| used as the colour limit of the difference images.
DIFF_PERCENTILE = 99.0

def load_model(args, device):
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=True)
    # Checkpoints without a 'model' key were all trained as UNet_v2.
    arch_name = checkpoint.get('model', 'UNet_v2')
    model = MODEL_ARCHS[arch_name](num_bins=args.num_bins)
    print(f'Model: {arch_name}')
    missing = [k for k in _REQUIRED_CHECKPOINT_KEYS if k not in checkpoint]
    if missing:
        raise KeyError(
            f"Checkpoint is missing {missing} -- it predates the voxel-RMS-normalization/new-loss "
            "change and can't be evaluated with this version of eval.py."
        )
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(avg loss: {checkpoint['avg_loss']:.4f})")
    return model.to(device).eval(), checkpoint

def evaluate_scene(model, scene, scene_name, device, out_path, checkpoint_name, tau_lo, tau_hi, mask):
    voxel = scene['voxel'].unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(voxel)

    pred = pred[0]      # (1, 3, H, W) --> (3, H, W)
    pred_dolp = torch.sigmoid(pred[0]).cpu().numpy().astype(np.float32)
    pred_sin, pred_cos = pred[1].cpu().numpy(), pred[2].cpu().numpy()
    # For visualization only -- scale-invariant, so normalizing first wouldn't change this angle.
    pred_aop = 0.5 * torch.atan2(pred[1], pred[2]).cpu().numpy().astype(np.float32)

    gt = scene['gt']
    gt_dolp = gt[0].numpy()
    gt_sin, gt_cos = gt[1].numpy(), gt[2].numpy()
    gt_aop = 0.5 * torch.atan2(gt[1], gt[2]).numpy()

    # DoLP metrics
    psnr_dolp = psnr(pred_dolp, gt_dolp)
    ssim_dolp = ssim(pred_dolp, gt_dolp, data_range=1.0)
    mae_dolp = mae(pred_dolp, gt_dolp)

    # AoP metrics, in degrees. 2 variants: all pixels (raw), and GT-DoLP-masked -- using exactly
    # the same vector-based circular-error formula and tau_lo/tau_hi ramp as train.py's loss.

    # The pred. AoP image is visualized with a mask from the pred. DoLP, to reflect real-life
    # usage of the network.

    gt_mask = gt_dolp > tau_lo
    pred_mask = pred_dolp > tau_lo

    circular_error = circular_error_from_vectors(pred_sin, pred_cos, gt_sin, gt_cos)
    weight = aop_weight(gt_dolp, tau_lo, tau_hi)

    mce_aop_raw = np.degrees(circular_error.mean())
    mce_aop_masked = np.degrees((weight * circular_error).sum() / (weight.sum() + 1e-8))
    median_ce_aop_raw = np.degrees(np.median(circular_error))
    median_mask = weight > 0
    median_ce_aop_masked = np.degrees(
        np.median(circular_error[median_mask]) if median_mask.any() else np.nan
    )

    # -- Visualization --
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # -- DoLP --
    im1 = axes[0,0].imshow(gt_dolp, cmap='inferno', vmin=0, vmax=1)
    axes[0,0].set_title('GT DoLP')
    axes[0,0].axis('off')
    plt.colorbar(im1, ax=axes[0,0], fraction=0.046, pad=0.04)

    im2 = axes[0,1].imshow(pred_dolp, cmap='inferno', vmin=0, vmax=1)
    axes[0,1].set_title('Predicted DoLP')
    axes[0,1].axis('off')
    plt.colorbar(im2, ax=axes[0,1], fraction=0.046, pad=0.04)

    # DoLP - difference image
    dolp_diff = pred_dolp - gt_dolp

    dolp_scale = diff_display_scale(dolp_diff, percentile=DIFF_PERCENTILE, fallback=1.0)

    im3 = axes[0,2].imshow(dolp_diff, cmap='coolwarm', vmin=-dolp_scale, vmax=dolp_scale)
    axes[0,2].set_title(f'Difference (DoLP)\nscale: ±{dolp_scale:.3f} '
                        f'(p{DIFF_PERCENTILE:g} |diff|)')
    axes[0,2].axis('off')
    plt.colorbar(im3, ax=axes[0,2], fraction=0.046, pad=0.04)

    pred_aop_shifted = shift_aop_range(pred_aop)
    gt_aop_shifted = shift_aop_range(gt_aop)

    # -- AoP --
    if mask:
        im4 = axes[1,0].imshow(gt_aop_shifted, cmap='hsv', alpha=gt_mask.astype(float), vmin=0, vmax=np.pi)
        im5 = axes[1,1].imshow(pred_aop_shifted, cmap='hsv', alpha=pred_mask.astype(float), vmin=0, vmax=np.pi)
    else:
        im4 = axes[1,0].imshow(gt_aop_shifted, cmap='hsv', vmin=0, vmax=np.pi)
        im5 = axes[1,1].imshow(pred_aop_shifted, cmap='hsv', vmin=0, vmax=np.pi)

    axes[1,0].set_title('GT AoP (rad)')
    axes[1,0].axis('off')
    plt.colorbar(im4, ax=axes[1,0], fraction=0.046, pad=0.04)

    axes[1,1].set_title('Predicted AoP (rad)')
    axes[1,1].axis('off')
    plt.colorbar(im5, ax=axes[1,1], fraction=0.046, pad=0.04)

    # AoP - difference image
    aop_diff = pred_aop - gt_aop
    # Wrapped difference image, range is [-pi / 2, pi / 2)
    aop_diff = (aop_diff + np.pi / 2) % np.pi - (np.pi / 2)

    # After wrapping, |aop_diff| is the circular error, so a symmetric scale is valid. With
    # masking on, the scale comes from the drawn (GT-masked) pixels only, since hidden low-DoLP
    # pixels have near-random AoP and would otherwise set it.
    aop_scale = diff_display_scale(aop_diff, gt_mask if mask else None,
                                   percentile=DIFF_PERCENTILE, fallback=np.pi / 2)

    if mask:
        im6 = axes[1,2].imshow(aop_diff, cmap="coolwarm", alpha=gt_mask.astype(float), vmin=-aop_scale, vmax=aop_scale)
    else:
        im6 = axes[1,2].imshow(aop_diff, cmap="coolwarm", vmin=-aop_scale, vmax=aop_scale)

    axes[1,2].set_title(f'Difference (AoP, rad)\nscale: ±{aop_scale:.3f} rad '
                        f'({np.degrees(aop_scale):.1f}°, p{DIFF_PERCENTILE:g} |diff|)')
    axes[1,2].axis('off')
    plt.colorbar(im6, ax=axes[1,2], fraction=0.046, pad=0.04)

    # TODO: Fix so that file is saved under scene name
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, f'{checkpoint_name}_{scene_name}.png'), dpi=100)
    plt.close(fig)
    print(f"Saved: {os.path.join(out_path, f'{checkpoint_name}_{scene_name}.png')}")

    return {
        'ssim_dolp':            ssim_dolp,
        'psnr_dolp':            psnr_dolp,
        'mae_dolp':             mae_dolp,
        'mce_aop_raw':          mce_aop_raw,
        'mce_aop_masked':       mce_aop_masked,
        'median_ce_aop_raw':    median_ce_aop_raw,
        'median_ce_aop_masked': median_ce_aop_masked
    }

def main(args):
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model, checkpoint = load_model(args, device)
    voxel_rms, tau_lo, tau_hi = checkpoint['voxel_rms'], checkpoint['tau_lo'], checkpoint['tau_hi']
    print(f'Using checkpoint-recorded voxel_rms={voxel_rms:.6g}  tau_lo={tau_lo}  tau_hi={tau_hi}')
    # Derived from the actual loaded checkpoint, not a hardcoded constant -- evaluating two
    # different checkpoints into the same --output_dir must not silently overwrite each other's
    # saved images under the same filename prefix.
    checkpoint_name = os.path.splitext(os.path.basename(args.checkpoint_path))[0]
    sensor_size = (480, 640)

    test_dataset = EventsToPolDataset(
        args.data_dir, args.gt_dir, 'test',
        args.num_bins, sensor_size=sensor_size, voxel_rms=voxel_rms
    )
    print(f'Test scenes: {len(test_dataset)}')

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    os.makedirs(os.path.join(args.output_dir, 'eval_images'), exist_ok=True)

    for idx in tqdm(range(len(test_dataset)), desc='Evaluating', unit='scene'):
        scene_name = test_dataset.scenes[idx][2]

        scene = test_dataset[idx]
        out_path = os.path.join(args.output_dir, 'eval_images')
        eval_metrics = evaluate_scene(model, scene, scene_name, device, out_path,
                                      checkpoint_name, tau_lo, tau_hi, args.mask)
        eval_metrics['scene'] = scene_name
        results.append(eval_metrics)

    csv_path = os.path.join(args.output_dir, 'eval_results.csv')
    metric_keys = ['ssim_dolp', 'psnr_dolp', 'mae_dolp',
                   'mce_aop_raw', 'mce_aop_masked', 'median_ce_aop_raw', 'median_ce_aop_masked']
    fieldnames = ['scene'] + metric_keys
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a checkpoint on the test set')
    parser.add_argument('--checkpoint_path', required=True,
                        help='Path to UNet checkpoint (.pth)')
    parser.add_argument('--data_dir', default='data/',
                        help='Root data dir (must contain test/ subdir)')
    parser.add_argument('--gt_dir', default='gt_labels/',
                        help='Root GT dir (must contain test/ subdir)')
    parser.add_argument('--output_dir', default='eval_output/',
                        help='Directory to write eval_results_unet.csv')
    parser.add_argument('--num_bins', type=int, default=180,
                        help='Phase bins per voxel — must match training')
    parser.add_argument('--mask', default=True, action=argparse.BooleanOptionalAction,
                        help='Apply DoLP threshold mask to visualized AoP (--no-mask to disable). '
                             'The threshold itself is the checkpoint\'s own tau_lo, not a CLI arg.')
    parser.add_argument('--device', default='0',
                        help='GPU index (e.g. 0), or "cpu"')
    args = parser.parse_args()
    main(args)
