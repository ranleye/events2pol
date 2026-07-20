"""
Crops .hdf5 events files to desired resolution, performs inference, and uses inferred DoLP image to perform
registration with GT FLIR image.

If FLIR .h5 file contains more than one (DoLP, AoP) frame pair, frame pairs should be averaged. The resulting
    average DoLP and AoP frames should then be registered and cropped to match the inferred DoLP image.
    Spatial upsampling or downsampling may be necessary.

Spatial crop should be centered with respect to the original spatial dimensions.

orig_events_dir may contain multiple event files for the same scene with varying bias parameters. These should
all correspond to only one GT file.

Something to test: We should perform registration and cropping for each of the variants for the same scene, and
make sure that the registration is performed in about the same way (scale, translation) over all the cases.

Note: Ideally we would perform registration without inference, but I currently cannot think of a way to do this.

Input:
    - orig_events_dir: Trimmed .hdf5 files
    - orig_gt_dir: FLIR .h5 files
Output:
    - output_events_dir: Cropped .hdf5 files
    - output_gt_dir: Cropped and registered GT labels, stored as .npy files
        Shape: (2, H, W) float32, where channel 0 --> DoLP and channel 1 --> AoP

Implementation notes:
    - The event crop is a fixed, centered crop taken independently of registration (no search). Only the GT
      is registered, to match that already-fixed crop.
    - Registration searches 3 parameters (crop height/scale, plus the crop box's x/y center within the FLIR
      frame) via a coarse grid search refined by a local continuous optimizer, maximizing SSIM between the
      resized GT DoLP crop and the model's inferred DoLP. Translation is included because the event camera
      and FLIR camera are two independently-mounted cameras -- there's no reason to assume they're
      co-boresighted just because the event-side crop is centered on its own sensor.
    - Output event files are re-encoded into the flat V2E-style schema PolarizationEventDataset actually
      reads (single 'events' dataset, shape (N,4) uint32, columns [t_us, x, y, p]), not the original
      Prophesee CD-group HDF5 schema -- so this script's output is directly trainable, not just cropped.
    - Multiple bias-variant files per scene (e.g. scene_0_CT_15/20/25) are each registered independently
      against their own inferred DoLP (this is the docstring's "test": the fitted registration parameters
      should agree across variants of the same scene), then reconciled to a single per-scene registration
      via the median of each parameter, since exactly one GT .npy is produced per scene.
"""

import argparse
import csv
import glob
import os
import re
import sys

import h5py
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from skimage.metrics import structural_similarity as ssim
from skimage.transform import resize as sk_resize
from tqdm import tqdm

from metavision_core.event_io import EventsIterator

EVENTS2POL_DIR = os.path.join(os.path.dirname(__file__), 'events-to-pol-u-net')
sys.path.insert(0, EVENTS2POL_DIR)
from model.model import UNet_v1 as model_arch  # noqa: E402
from events_contrast_maximization.utils.event_utils import events_to_voxel_torch  # noqa: E402

CHECKPOINT_NAME = 'UNet_v1_epoch_55'

TARGET_HW = (480, 640)  # (H, W) -- matches the resolution UNet_v1_epoch_55 was trained at
                        # (hardcoded the same way in eval.py / train_polarization_new.py)

# "Something to test" tolerance: if per-variant registration parameters (crop_height, center_x,
# center_y) spread by more than this fraction of TARGET_HW[0] across bias variants of the same
# scene, a warning is logged. Adjustable.
CONSISTENCY_TOLERANCE_FRAC = 0.05


# ---------------------------------------------------------------------------
# Scene discovery
# ---------------------------------------------------------------------------

_SCENE_VARIANT_RE = re.compile(r'^(?P<scene>.+?)_CT_\d+_trimmed\.hdf5$')


def group_scene_variants(orig_events_dir):
    """
    Groups trimmed event .hdf5 files by scene name. Files sharing a scene name are treated as
    bias/threshold variants of the same physical capture (e.g. 'scene_0_CT_15_trimmed.hdf5',
    'scene_0_CT_20_trimmed.hdf5' -> scene 'scene_0'), all matching one GT file.

    Only "*_trimmed.hdf5" files are considered -- non-trimmed originals are ignored.
    Falls back to stripping just the "_trimmed.hdf5" suffix if no "_CT_<n>" marker is present, so
    scenes without bias variants are still handled.

    Returns: dict {scene_name: [file_path, ...]} (sorted).
    """
    scenes = {}
    for path in sorted(glob.glob(os.path.join(orig_events_dir, '*_trimmed.hdf5'))):
        basename = os.path.basename(path)
        m = _SCENE_VARIANT_RE.match(basename)
        scene_name = m.group('scene') if m else basename[:-len('_trimmed.hdf5')]
        scenes.setdefault(scene_name, []).append(path)
    return scenes


# ---------------------------------------------------------------------------
# Event cropping / format conversion
# ---------------------------------------------------------------------------

def crop_events(input_hdf5_path, target_hw=TARGET_HW, delta_t=200000):
    """
    Centers-crops an event .hdf5 file's (x, y) coordinates to target_hw, streaming the source in
    delta_t-sized chunks via EventsIterator -- these recordings can be 100-300M events, so chunked
    reading keeps memory bounded regardless of source file size.

    Returns (t, x, y, p) numpy arrays (t rebased to start at 0, x/y shifted to be relative to the
    crop box's top-left corner).
    """
    target_h, target_w = target_hw
    mv_iterator = EventsIterator(input_path=input_hdf5_path, delta_t=delta_t, do_time_shifting=False)
    native_h, native_w = mv_iterator.get_size()
    if target_h > native_h or target_w > native_w:
        raise ValueError(
            f"target_hw {target_hw} exceeds native sensor size ({native_h}, {native_w}) for "
            f"'{input_hdf5_path}'"
        )
    x0 = (native_w - target_w) // 2
    y0 = (native_h - target_h) // 2

    t_chunks, x_chunks, y_chunks, p_chunks = [], [], [], []
    for evs in mv_iterator:
        if len(evs) == 0:
            continue
        mask = (evs['x'] >= x0) & (evs['x'] < x0 + target_w) & (evs['y'] >= y0) & (evs['y'] < y0 + target_h)
        if not np.any(mask):
            continue
        t_chunks.append(evs['t'][mask].astype(np.int64))
        x_chunks.append((evs['x'][mask].astype(np.int32) - x0).astype(np.uint16))
        y_chunks.append((evs['y'][mask].astype(np.int32) - y0).astype(np.uint16))
        p_chunks.append(evs['p'][mask].astype(np.int8))

    if not t_chunks:
        raise RuntimeError(f"No events survived cropping for '{input_hdf5_path}'")

    t = np.concatenate(t_chunks)
    x = np.concatenate(x_chunks)
    y = np.concatenate(y_chunks)
    p = np.concatenate(p_chunks)
    t = t - t.min()
    return t, x, y, p


def write_v2e_hdf5(t, x, y, p, output_path):
    """
    Writes events in the flat V2E-style schema PolarizationEventDataset expects: a single
    'events' dataset, shape (N, 4) uint32, columns [t_us, x, y, p] (p in {0, 1}).
    """
    events = np.stack([
        t.astype(np.uint32),
        x.astype(np.uint32),
        y.astype(np.uint32),
        p.astype(np.uint32),
    ], axis=1)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('events', data=events, compression='gzip', compression_opts=4)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# GT loading: averaging, demosaicing, DoLP/AoP
# ---------------------------------------------------------------------------

def load_and_average_gt(flir_h5_path):
    """
    Reads all frames from a FLIR polarization capture, averages the raw mosaic frames first
    (float64 accumulation for numerical stability), then demosaics once and computes DoLP+AoP
    from the averaged frame -- rather than computing per-frame DoLP/AoP and averaging those.

    Demosaic pattern and AoP formula match read_aop.py exactly.

    Returns (dolp, aop_rad) at native demosaiced resolution (e.g. 1024x1224), aop_rad in [0, pi).
    """
    with h5py.File(flir_h5_path, 'r') as f:
        frames = f['camera/frames'][:]  # (N, H, W, 1) uint16

    raw = frames.squeeze(axis=-1).astype(np.float64).mean(axis=0).astype(np.float32)  # (H, W)

    i0 = raw[0::2, 0::2]
    i45 = raw[0::2, 1::2]
    i135 = raw[1::2, 0::2]
    i90 = raw[1::2, 1::2]

    s1 = i0 - i90
    s2 = i45 - i135
    s0 = (i0 + i45 + i90 + i135) / 2.0

    with np.errstate(invalid='ignore', divide='ignore'):
        dolp = np.sqrt(s1 ** 2 + s2 ** 2) / np.maximum(s0, 1e-6)
    dolp = np.clip(dolp, 0.0, 1.0).astype(np.float32)

    aop_rad = 0.5 * np.arctan2(s2, s1)
    aop_rad = np.where(aop_rad < 0, aop_rad + np.pi, aop_rad).astype(np.float32)

    return dolp, aop_rad


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

def _crop_and_resize(image, crop_height, center_x, center_y, target_hw):
    """
    Center-crops `image` to a box of size (crop_height, crop_width) -- crop_width locked to
    target_hw's aspect ratio -- centered at (center_x, center_y), then resizes to target_hw.
    Returns None if the requested box doesn't fit within `image`'s bounds.
    """
    target_h, target_w = target_hw
    native_h, native_w = image.shape[:2]
    crop_height = max(crop_height, 1.0)
    crop_width = crop_height * target_w / target_h

    x0 = center_x - crop_width / 2.0
    y0 = center_y - crop_height / 2.0
    x1 = x0 + crop_width
    y1 = y0 + crop_height

    if x0 < 0 or y0 < 0 or x1 > native_w or y1 > native_h:
        return None

    xi0, yi0 = int(round(x0)), int(round(y0))
    xi1, yi1 = int(round(x1)), int(round(y1))
    xi1 = max(xi1, xi0 + 1)
    yi1 = max(yi1, yi0 + 1)
    cropped = image[yi0:yi1, xi0:xi1]

    resized = sk_resize(cropped, target_hw, order=1, mode='reflect', anti_aliasing=True, preserve_range=True)
    return resized.astype(np.float32)


def register_crop(gt_dolp_full, inferred_dolp, target_hw=TARGET_HW):
    """
    Searches (crop_height, center_x, center_y) to maximize SSIM between a resized crop of
    gt_dolp_full and inferred_dolp. Two stages: coarse grid over the whole valid range, then a
    local gradient-free continuous refinement (Powell) from the best coarse point, for sub-pixel
    precision.

    Returns (crop_height, center_x, center_y, best_ssim).
    """
    target_h, target_w = target_hw
    native_h, native_w = gt_dolp_full.shape

    max_crop_h = min(native_h, native_w * target_h / target_w)

    def score(params):
        crop_h, cx, cy = params
        candidate = _crop_and_resize(gt_dolp_full, crop_h, cx, cy, target_hw)
        if candidate is None:
            return -1.0
        return float(ssim(candidate, inferred_dolp, data_range=1.0))

    # Coarse grid: sweep crop height (i.e. scale), and at each height sweep a coarse grid of
    # valid center positions.
    best_score = -1.0
    best_params = (float(target_h), native_w / 2.0, native_h / 2.0)
    for crop_h in np.linspace(target_h, max_crop_h, 8):
        crop_w = crop_h * target_w / target_h
        cx_range = np.linspace(crop_w / 2.0, native_w - crop_w / 2.0, 5)
        cy_range = np.linspace(crop_h / 2.0, native_h - crop_h / 2.0, 5)
        for cx in cx_range:
            for cy in cy_range:
                s = score((crop_h, cx, cy))
                if s > best_score:
                    best_score = s
                    best_params = (float(crop_h), float(cx), float(cy))

    # Local refinement around the best coarse point.
    result = minimize(
        lambda params: -score(params),
        x0=np.array(best_params),
        method='Powell',
        bounds=[(target_h, max_crop_h), (0, native_w), (0, native_h)],
    )
    if result.success and -result.fun > best_score:
        crop_h, cx, cy = (float(v) for v in result.x)
        best_score = float(-result.fun)
    else:
        crop_h, cx, cy = best_params

    return crop_h, cx, cy, best_score


def apply_registration(gt_dolp_full, gt_aop_full, crop_height, center_x, center_y, target_hw=TARGET_HW):
    """
    Applies a winning (crop_height, center_x, center_y) to both DoLP and AoP channels.

    AoP is resized via its sin/cos double-angle representation, not directly -- it's a
    circular/periodic quantity (period pi), so a plain bilinear resize across the 0/pi wrap
    boundary would produce wrong values near the wrap.

    Returns (dolp, aop) at target_hw, aop in [0, pi).
    """
    dolp = _crop_and_resize(gt_dolp_full, crop_height, center_x, center_y, target_hw)
    if dolp is None:
        raise ValueError(
            f"Registration parameters (crop_height={crop_height}, center=({center_x},{center_y})) "
            "produced an out-of-bounds crop"
        )

    sin_full = np.sin(2.0 * gt_aop_full)
    cos_full = np.cos(2.0 * gt_aop_full)
    sin_resized = _crop_and_resize(sin_full, crop_height, center_x, center_y, target_hw)
    cos_resized = _crop_and_resize(cos_full, crop_height, center_x, center_y, target_hw)
    aop = 0.5 * np.arctan2(sin_resized, cos_resized)
    aop = np.where(aop < 0, aop + np.pi, aop).astype(np.float32)

    return dolp, aop


# ---------------------------------------------------------------------------
# Visualization (read_aop.py-style)
# ---------------------------------------------------------------------------

def save_visualization(dolp, aop_rad, output_path, title_suffix=""):
    aop_deg = np.degrees(aop_rad)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    im0 = axes[0].imshow(dolp, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im0, ax=axes[0], label="DoLP")
    axes[0].set_title(f"DoLP{title_suffix}")
    axes[0].axis("off")

    im1 = axes[1].imshow(aop_deg, cmap="hsv", vmin=0, vmax=180)
    fig.colorbar(im1, ax=axes[1], label="AoP (degrees)")
    axes[1].set_title(f"AoP{title_suffix}")
    axes[1].axis("off")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_model(args, device):
    model = model_arch(num_bins=args.num_bins)
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(avg loss: {checkpoint['avg_loss']:.4f})")
    return model.to(device).eval()


def main(args):
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = load_model(args, device)

    os.makedirs(args.output_events_dir, exist_ok=True)
    os.makedirs(args.output_gt_dir, exist_ok=True)

    scenes = group_scene_variants(args.orig_events_dir)
    if not scenes:
        raise RuntimeError(f"No '*_trimmed.hdf5' files found in {args.orig_events_dir}")

    csv_rows = []
    tol_px = CONSISTENCY_TOLERANCE_FRAC * TARGET_HW[0]

    for scene_name, variant_paths in tqdm(scenes.items(), desc='Scenes', unit='scene'):
        gt_path = os.path.join(args.orig_gt_dir, scene_name + '.h5')
        if not os.path.exists(gt_path):
            print(f"WARNING: no GT file '{gt_path}' for scene '{scene_name}', skipping")
            continue

        gt_dolp_full, gt_aop_full = load_and_average_gt(gt_path)

        variant_results = []
        for variant_path in variant_paths:
            variant_name = os.path.splitext(os.path.basename(variant_path))[0]

            t, x, y, p = crop_events(variant_path, target_hw=TARGET_HW)

            out_events_path = os.path.join(args.output_events_dir, os.path.basename(variant_path))
            write_v2e_hdf5(t, x, y, p, out_events_path)

            pred_dolp, _ = run_inference(model, t, x, y, p, device, args.num_bins, target_hw=TARGET_HW)

            crop_h, cx, cy, best_ssim = register_crop(gt_dolp_full, pred_dolp, target_hw=TARGET_HW)
            variant_results.append({
                'scene': scene_name,
                'variant': variant_name,
                'crop_height': crop_h,
                'center_x': cx,
                'center_y': cy,
                'ssim': best_ssim,
            })

        # "Something to test": verify registration is consistent across bias variants of the
        # same scene (all variants should agree on roughly the same scale/translation, since
        # they're the same physical camera looking at the same static scene).
        crop_heights = [r['crop_height'] for r in variant_results]
        center_xs = [r['center_x'] for r in variant_results]
        center_ys = [r['center_y'] for r in variant_results]
        spread_h = max(crop_heights) - min(crop_heights)
        spread_x = max(center_xs) - min(center_xs)
        spread_y = max(center_ys) - min(center_ys)
        consistent = spread_h <= tol_px and spread_x <= tol_px and spread_y <= tol_px
        if not consistent:
            print(f"WARNING: registration inconsistent across variants for scene '{scene_name}': "
                  f"crop_height spread={spread_h:.1f}px, center_x spread={spread_x:.1f}px, "
                  f"center_y spread={spread_y:.1f}px (tolerance={tol_px:.1f}px)")
        for r in variant_results:
            r['consistent'] = consistent
        csv_rows.extend(variant_results)

        # Reconcile all variants' registrations into one, via the per-parameter median, since
        # exactly one GT .npy is produced per scene.
        median_crop_h = float(np.median(crop_heights))
        median_cx = float(np.median(center_xs))
        median_cy = float(np.median(center_ys))

        dolp, aop = apply_registration(gt_dolp_full, gt_aop_full, median_crop_h, median_cx, median_cy,
                                       target_hw=TARGET_HW)

        gt_out = np.stack([dolp, aop], axis=0).astype(np.float32)  # (2, H, W)
        np.save(os.path.join(args.output_gt_dir, scene_name + '.npy'), gt_out)

        save_visualization(dolp, aop, os.path.join(args.output_gt_dir, scene_name + '.png'))

    csv_path = os.path.join(args.output_gt_dir, 'registration_report.csv')
    fieldnames = ['scene', 'variant', 'crop_height', 'center_x', 'center_y', 'ssim', 'consistent']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote registration report to {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Crop event .hdf5 files to the training resolution, run UNet inference, and '
                    'register/crop GT FLIR polarization frames to match.')
    parser.add_argument('--checkpoint_path', required=True,
                        help='Path to UNet checkpoint (.pth)')
    parser.add_argument('--orig_events_dir', required=True,
                        help='Directory of trimmed .hdf5 event files (Prophesee CD-group schema)')
    parser.add_argument('--orig_gt_dir', required=True,
                        help='Directory of FLIR .h5 GT captures, one per scene')
    parser.add_argument('--output_events_dir', required=True,
                        help='Directory to write cropped .hdf5 event files (flat V2E schema)')
    parser.add_argument('--output_gt_dir', required=True,
                        help='Directory to write cropped+registered GT .npy files, visualizations, '
                            'and the registration_report.csv consistency report')
    parser.add_argument('--num_bins', type=int, default=600,
                        help='Temporal bins per voxel — must match training')
    parser.add_argument('--device', default='0',
                        help='GPU index (e.g. 0), or "cpu"')
    args = parser.parse_args()
    main(args)
