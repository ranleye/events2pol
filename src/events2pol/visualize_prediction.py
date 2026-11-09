"""
Runs a checkpoint on one events file and saves its DoLP and AoP predictions next to the GT, as a
2x2 figure: GT DoLP | predicted DoLP on top, GT AoP | predicted AoP below.

voxel_rms and tau_lo are read from the checkpoint, as in eval.py. With --mask (default), AoP pixels
at or below tau_lo are transparent: GT AoP is masked by GT DoLP, predicted AoP by predicted DoLP.

Usage:
    python -m events2pol.visualize_prediction \
        --checkpoint_path checkpoints/overfit_one/e2p_unet_epoch080.pth \
        --events_path data/overfit/one/events/validation/scene_I65_cropL_rot0.hdf5 \
        --gt_path data/overfit/one/gt/validation/scene_I65_cropL_rot0.npy \
        --output_dir viz/
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from events2pol.eval import load_model
from events2pol.train import load_example
from events2pol.utils.eval_utils import shift_aop_range

SENSOR_SIZE = (480, 640)  # (H, W), as in train.py and eval.py


def main(args):
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model, checkpoint = load_model(args, device)
    tau_lo = checkpoint['tau_lo']

    example = load_example(
        args.events_path, args.gt_path, args.num_bins, SENSOR_SIZE, checkpoint['voxel_rms']
    )

    with torch.no_grad():
        pred = model(example['voxel'].unsqueeze(0).to(device))[0].cpu()  # (3, H, W)

    # Same conversions as eval.py: sigmoid on the DoLP logit, AoP = 0.5 * atan2(sin, cos) shifted
    # from [-pi/2, pi/2] to [0, pi).
    pred_dolp = torch.sigmoid(pred[0]).numpy()
    pred_aop = shift_aop_range(0.5 * torch.atan2(pred[1], pred[2]).numpy())

    gt = example['gt']
    gt_dolp = gt[0].numpy()
    gt_aop = shift_aop_range(0.5 * torch.atan2(gt[1], gt[2]).numpy())

    # imshow's alpha takes a per-pixel array; None leaves every pixel opaque.
    gt_alpha = (gt_dolp > tau_lo).astype(float) if args.mask else None
    pred_alpha = (pred_dolp > tau_lo).astype(float) if args.mask else None

    # (row, col, image, title, colormap, vmin, vmax, alpha)
    panels = [
        (0, 0, gt_dolp, 'GT DoLP', 'inferno', 0, 1, None),
        (0, 1, pred_dolp, 'Predicted DoLP', 'inferno', 0, 1, None),
        (1, 0, gt_aop, 'GT AoP (rad)', 'hsv', 0, np.pi, gt_alpha),
        (1, 1, pred_aop, 'Predicted AoP (rad)', 'hsv', 0, np.pi, pred_alpha),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for row, col, image, title, cmap, vmin, vmax, alpha in panels:
        ax = axes[row, col]
        im = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax, alpha=alpha)
        ax.set_title(title)
        ax.axis('off')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    checkpoint_name = os.path.splitext(os.path.basename(args.checkpoint_path))[0]
    scene_name = os.path.splitext(os.path.basename(args.events_path))[0]
    fig.suptitle(f'{checkpoint_name}  |  {scene_name}')
    fig.tight_layout()

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f'{checkpoint_name}_{scene_name}.png')
    fig.savefig(out_path, dpi=100)
    plt.close(fig)
    print(f'Saved: {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Save predicted vs. GT DoLP and AoP for one events file'
    )
    parser.add_argument('--checkpoint_path', required=True,
                        help='Path to UNet checkpoint (.pth)')
    parser.add_argument('--events_path', required=True,
                        help='Phase-tagged event .hdf5 file')
    parser.add_argument('--gt_path', required=True,
                        help='Matching GT .npy file, (2, H, W) [DoLP, AoP_radians]')
    parser.add_argument('--output_dir', default='viz/',
                        help='Directory to save the figure in')
    parser.add_argument('--num_bins', type=int, default=180,
                        help='Phase bins per voxel. Must match training.')
    parser.add_argument('--mask', default=True, action=argparse.BooleanOptionalAction,
                        help='Make AoP pixels with DoLP <= the checkpoint\'s tau_lo transparent '
                             '(--no-mask to disable).')
    parser.add_argument('--device', default='0',
                        help='GPU index (e.g. 0), or "cpu"')
    args = parser.parse_args()
    main(args)
