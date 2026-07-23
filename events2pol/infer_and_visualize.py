"""
Runs UNet inference on a single cropped, flat V2E-schema event .hdf5 file and visualizes the
predicted DoLP/AoP -- no GT comparison. Useful for quickly sanity-checking what a checkpoint is
actually predicting.

Reuses register.py's event reading (read_v2e_hdf5) and visualization (save_visualization)
directly rather than duplicating them. Model loading and inference (load_model/run_inference)
live here rather than in register.py, since register.py's registration no longer needs a model
prediction at all (it registers against a polarity-agnostic event-count heatmap instead) -- this
script is now the only remaining consumer of the trained checkpoint.

Input:
    - events_path: a single cropped V2E-schema .hdf5 file (as produced by
      raw_to_cropped_events.py), already at TARGET_HW resolution.
Output:
    - output_path: a .png visualization (DoLP + AoP side by side).
"""

import argparse
import os
import sys

import numpy as np
import torch

from register import TARGET_HW, read_v2e_hdf5, save_visualization

EVENTS2POL_DIR = os.path.join(os.path.dirname(__file__), 'events-to-pol-u-net')
sys.path.insert(0, EVENTS2POL_DIR)
from model.model import UNet_v1 as model_arch  # noqa: E402
from events_contrast_maximization.utils.event_utils import events_to_voxel_torch  # noqa: E402


def load_model(args, device):
    model = model_arch(num_bins=args.num_bins)
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(avg loss: {checkpoint['avg_loss']:.4f})")
    return model.to(device).eval()


def run_inference(model, t, x, y, p, device, num_bins, target_hw=TARGET_HW):
    """
    Builds a voxel grid from cropped event arrays and runs the model, following eval.py's
    extraction convention: channel 0 = DoLP (clamped [0,1]), channels 1-2 = sin/cos(2*AoP).
    """
    t_torch = torch.from_numpy(t.astype(np.float32)).to(device)
    x_torch = torch.from_numpy(x.astype(np.float32)).to(device)
    y_torch = torch.from_numpy(y.astype(np.float32)).to(device)
    p_torch = (torch.from_numpy(p.astype(np.float32)) * 2.0 - 1.0).to(device)  # {0,1} -> {-1,1}

    voxel = events_to_voxel_torch(x_torch, y_torch, t_torch, p_torch, num_bins,
                                  device=device, sensor_size=target_hw)
    voxel = voxel.unsqueeze(0).to(device)  # (1, num_bins, H, W)

    with torch.no_grad():
        pred = model(voxel)
    pred = pred[0]  # (1, 3, H, W) -> (3, H, W)
    pred_dolp = pred[0].clamp(0, 1).cpu().numpy().astype(np.float32)
    pred_aop = 0.5 * torch.atan2(pred[1], pred[2]).cpu().numpy().astype(np.float32)
    return pred_dolp, pred_aop


def main(args):
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = load_model(args, device)

    t, x, y, p = read_v2e_hdf5(args.events_path)

    if args.max_events is not None and len(t) > args.max_events:
        # events_to_voxel_torch is O(num_bins * n_events) -- it re-scans and scatters the full
        # event array once per bin (event_utils.py:466-509), not a per-bin window, so it's
        # extremely slow on CPU for real recordings (tens of millions of events). Since this
        # script is a quick qualitative check, not a metrics run, uniformly thinning the
        # (already time-ordered) array trades voxel density for a large speedup. Not for
        # final evaluation -- use eval.py with the full event stream for that.
        stride = len(t) // args.max_events
        t, x, y, p = t[::stride], x[::stride], y[::stride], p[::stride]
        print(f"Subsampled to {len(t)} events (stride={stride}) for a faster approximate voxel grid")

    pred_dolp, pred_aop = run_inference(model, t, x, y, p, device, args.num_bins, target_hw=TARGET_HW)

    # run_inference's raw atan2 output is in (-pi/2, pi/2]; wrap to [0, pi) to match
    # save_visualization's expected AoP convention (same wrap register.py applies to GT AoP in
    # apply_registration()).
    pred_aop = np.where(pred_aop < 0, pred_aop + np.pi, pred_aop).astype(np.float32)

    save_visualization(pred_dolp, pred_aop, args.output_path, title_suffix=' (predicted)')
    print(f"Wrote visualization to {args.output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run UNet inference on a single cropped V2E-schema event .hdf5 file and '
                    'visualize the predicted DoLP/AoP, with no GT comparison.')
    parser.add_argument('--checkpoint_path', required=True,
                        help='Path to UNet checkpoint (.pth)')
    parser.add_argument('--events_path', required=True,
                        help='Path to a single cropped V2E-schema .hdf5 event file')
    parser.add_argument('--output_path', required=True,
                        help='Path to write the DoLP/AoP visualization .png')
    parser.add_argument('--num_bins', type=int, default=600,
                        help='Temporal bins per voxel — must match training')
    parser.add_argument('--max_events', type=int, default=None,
                        help='If set, uniformly subsample down to about this many events before '
                            'voxelizing — a large speedup on CPU for real (tens-of-millions-of-'
                            'events) recordings, at the cost of voxel density. Approximation only, '
                            'for a quick look — leave unset for a full-fidelity run (e.g. on GPU).')
    parser.add_argument('--device', default='0',
                        help='GPU index (e.g. 0), or "cpu"')
    args = parser.parse_args()
    main(args)
