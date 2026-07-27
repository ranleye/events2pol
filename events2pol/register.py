"""
Computes a polarity-agnostic event-count heatmap from already-cropped .hdf5 event files and uses
it to perform registration with the GT FLIR image -- no model or inference required.

If FLIR .h5 file contains more than one (DoLP, AoP) frame pair, frame pairs should be averaged. The
    resulting average DoLP and AoP frames should then be registered and cropped to match the event
    heatmap. Spatial upsampling or downsampling may be necessary.

Spatial crop should be centered with respect to the original spatial dimensions.

cropped_events_dir may contain multiple event files for the same scene with varying bias parameters. These
should all correspond to only one GT file.

Input:
    - cropped_events_dir: Cropped, flat V2E-schema .hdf5 event files, produced upstream by
      raw_to_cropped_events.py (reads trimmed .raw recordings via the Metavision SDK, center-crops, and
      writes this schema directly -- see that script's docstring). 
    - orig_gt_dir: FLIR .h5 files
Output:
    - output_gt_dir: Cropped and registered GT labels, stored as .npy files
        Shape: (2, H, W) float32, where channel 0 --> DoLP and channel 1 --> AoP

Implementation notes:
    - Registration searches 3 parameters (crop height/scale, plus the crop box's x/y center within the FLIR
      frame) via a coarse grid search refined by a local continuous optimizer, maximizing normalized
      cross-correlation (NCC) between Sobel-gradient edge maps (see compute_edge_map()) of the resized GT
      intensity crop (total unpolarized intensity s0, not DoLP -- see load_and_average_gt()) and of a
      event-count heatmap (ON+OFF combined, log1p-compressed and max-normalized to [0,1], computed
      directly from the cropped event file -- see compute_event_heatmap()), rather than their raw pixel
      values directly. GT intensity is used as the registration target (rather than DoLP) because it's
      expected to correlate with event-count structure more directly, since events fire on log-intensity
      changes; the winning crop parameters are then applied separately to the actual DoLP/AoP channels.
      Edges (not raw pixel values) are scored because intensity brightness and event density still don't
      reliably correspond in absolute terms (can be scaled or inverted), so scoring edges sidesteps that
      assumption. NCC (not SSIM) is used to score the edge maps specifically because both are mostly
      flat/zero background in practice -- windowed SSIM scores flat-vs-flat background agreement as
      near-perfect, which was empirically found to let badly misaligned crops score almost as high as the
      true alignment; global NCC doesn't have this failure mode since constant background regions
      contribute no variance to the correlation.
    - Multiple bias-variant files per scene (e.g. scene_0_CT_15/20/25) are each registered independently
      against their own event heatmap (the fitted registration parameters should agree across variants of
      the same scene), then reconciled to a single per-scene registration
      via the median of each parameter, since exactly one GT .npy is produced per scene.
    - Deliberately has no dependency on the Metavision SDK, OpenEB, or torch/a trained model at all (no
      metavision_core/metavision_hal/torch imports): input event files are already in the flat V2E schema,
      read via plain h5py with no native plugin involved -- unlike raw_to_cropped_events.py's HDF5
      ECF-plugin dependency when it was doing this reading step, no HDF5_PLUGIN_PATH is needed either --
      and the registration target is the event count heatmap itself, not a model prediction.
"""

import argparse
import csv
import glob
import os
import re
from typing import cast

import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from skimage.filters import gaussian, sobel
from skimage.transform import resize as sk_resize
from tqdm import tqdm

TARGET_HW = (480, 640)  # (H, W) -- matches the fixed resolution the downstream UNet training
                        # pipeline expects (hardcoded the same way in eval.py / train_polarization_new.py)

# "Something to test" tolerance: if per-variant registration parameters (crop_height, center_x,
# center_y) spread by more than this fraction of TARGET_HW[0] across bias variants of the same
# scene, a warning is logged. Adjustable.
CONSISTENCY_TOLERANCE_FRAC = 0.05

# Gaussian sigma (pixels) used to smooth images before Sobel edge extraction in
# compute_edge_map(), to reduce noise sensitivity in the gradient. Currently at 1.0 to test
# NCC-based registration against GT intensity (rather than GT DoLP) with minimal smoothing --
# note a prior experiment against GT DoLP found sigma=1 left edges too thin for the coarse grid
# search in register_crop() (only ~200 samples) to reliably land near them, requiring sigma>=~5;
# revisit if the same issue shows up against intensity. Not exposed as a CLI arg, same as
# CONSISTENCY_TOLERANCE_FRAC.
EDGE_SIGMA = 1.0

# Median filter window size (pixels) applied to each image before Gaussian smoothing + Sobel in
# compute_edge_map(), to strip impulsive/salt-and-pepper-style noise (isolated noisy pixels in
# DoLP, hot pixels in the event heatmap) that would otherwise show up as spurious high-gradient
# edges after Sobel. Median filtering removes such outliers without blurring across true edges the
# way Gaussian smoothing alone would. Not exposed as a CLI arg, same as CONSISTENCY_TOLERANCE_FRAC.
MEDIAN_FILTER_SIZE = 5


# ---------------------------------------------------------------------------
# Scene discovery
# ---------------------------------------------------------------------------

_SCENE_VARIANT_RE = re.compile(r'^(?P<scene>scene_\d+)(?:_.+)?_trimmed\.hdf5$')


def group_scene_variants(cropped_events_dir):
    """
    Groups cropped, flat V2E-schema event .hdf5 files by scene name. Filenames are expected to
    follow the convention 'scene_{number}_{extra info}', where '{extra info}' is optional and
    arbitrary (e.g. a bias/threshold marker, a lighting condition, etc.); after
    raw_to_cropped_events.py this becomes 'scene_{number}_{extra info}_trimmed.hdf5'. Files sharing
    a 'scene_{number}' prefix are treated as variants of the same physical capture (e.g.
    'scene_0_CT_15_trimmed.hdf5', 'scene_0_CT_20_trimmed.hdf5' -> scene 'scene_0'), all matching
    one GT file.

    Only "*_trimmed.hdf5" files are considered -- non-trimmed originals are ignored.
    Falls back to stripping just the "_trimmed.hdf5" suffix if the file doesn't start with
    "scene_{number}", so oddly-named files are still handled rather than skipped.

    Returns: dict {scene_name: [file_path, ...]} (sorted).
    """
    scenes = {}
    for path in sorted(glob.glob(os.path.join(cropped_events_dir, '*_trimmed.hdf5'))):
        basename = os.path.basename(path)
        m = _SCENE_VARIANT_RE.match(basename)
        scene_name = m.group('scene') if m else basename[:-len('_trimmed.hdf5')]
        scenes.setdefault(scene_name, []).append(path)
    return scenes


# ---------------------------------------------------------------------------
# Event reading
# ---------------------------------------------------------------------------

def read_v2e_hdf5(input_hdf5_path):
    """
    Reads a flat V2E-schema event .hdf5 file (single 'events' dataset, shape (N,4) uint32,
    columns [t_us, x, y, p]), as written by raw_to_cropped_events.py. Files are already
    center-cropped to TARGET_HW upstream, so no cropping happens here.

    Returns (t, x, y, p) numpy arrays.
    """
    with h5py.File(input_hdf5_path, 'r') as f:
        events = cast(h5py.Dataset, f['events'])[:]
    t, x, y, p = events[:, 0], events[:, 1], events[:, 2], events[:, 3]
    return t, x, y, p


# ---------------------------------------------------------------------------
# Event heatmap (registration target)
# ---------------------------------------------------------------------------

def compute_event_heatmap(x, y, target_hw=TARGET_HW, log_scale=True):
    """
    Accumulates a 2D event-count histogram over (y, x), ignoring polarity entirely (ON+OFF
    combined) -- the intuition being that an object's shape/silhouette should be discernible from
    where events fired a lot vs. a little, regardless of polarity. Trusts the upstream crop
    invariant (x in [0,W), y in [0,H)), same as read_v2e_hdf5()'s docstring.

    Event counts are typically very peaky -- a handful of hot pixels can otherwise dominate the
    registration score -- so the raw counts are log1p-compressed by default, then max-normalized
    to [0,1] to match the domain register_crop() compares against (same convention the GT
    reference image's crops are in).

    Returns a target_hw float32 array in [0,1].
    """
    h, w = target_hw
    heatmap = np.zeros((h, w), dtype=np.float64)
    np.add.at(heatmap, (y, x), 1)  # scatter-add, correct under repeated (x,y) pairs
    if log_scale:
        heatmap = np.log1p(heatmap)
    heatmap = heatmap / max(heatmap.max(), 1e-6)
    return heatmap.astype(np.float32)


# ---------------------------------------------------------------------------
# GT loading: averaging, demosaicing, DoLP/AoP
# ---------------------------------------------------------------------------

def load_and_average_gt(flir_h5_path):
    """
    Reads all frames from a FLIR polarization capture, averages the raw mosaic frames first
    (float64 accumulation for numerical stability), then demosaics once and computes DoLP+AoP
    from the averaged frame -- rather than computing per-frame DoLP/AoP and averaging those.

    Demosaic pattern and AoP formula match read_aop.py exactly.

    Also returns the total (unpolarized) intensity s0 = (i0+i45+i90+i135)/2, max-normalized to
    [0,1] -- used as the registration target in main() instead of DoLP, since intensity structure
    (what an event camera's log-intensity changes actually respond to) is expected to correlate
    with event-count structure more directly than degree-of-polarization does.

    Returns (dolp, aop_rad, intensity) at native demosaiced resolution (e.g. 1024x1224), aop_rad
    in [0, pi), intensity in [0,1].
    """
    with h5py.File(flir_h5_path, 'r') as f:
        frames = cast(h5py.Dataset, f['camera/frames'])[:]  # (N, H, W, 1) uint16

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

    intensity = (s0 / max(s0.max(), 1e-6)).astype(np.float32)

    return dolp, aop_rad, intensity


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


def compute_edge_map(image, sigma=EDGE_SIGMA, median_size=MEDIAN_FILTER_SIZE):
    """
    Median-filters `image` (strips impulsive/salt-and-pepper noise without blurring across true
    edges), Gaussian-smooths the result, then computes its Sobel gradient magnitude,
    max-normalized to [0,1].

    Registration matches structural edges instead of raw pixel values because GT DoLP and the
    event-count heatmap share object silhouette/edges but not a reliable brightness
    correspondence (DoLP can be near-inverted relative to event density) -- raw-pixel SSIM would
    implicitly assume a correspondence that doesn't actually hold. The median-filter pre-pass
    matters because noisy individual pixels (sensor noise in DoLP, hot pixels in the event
    heatmap) otherwise produce spurious high-gradient "edges" after Sobel that have nothing to do
    with real object silhouettes, and can throw off the NCC-based registration search.
    """
    # denoised = median_filter(image, size=median_size)  # disabled for now, testing without it
    denoised = image
    smoothed = gaussian(denoised, sigma=sigma, preserve_range=True)
    edges = sobel(smoothed)
    edges = edges / max(edges.max(), 1e-6)
    return edges.astype(np.float32)


def _normalized_cross_correlation(a, b):
    """
    Global (whole-image) normalized cross-correlation -- i.e. Pearson correlation -- between two
    arrays of the same shape, in [-1, 1].

    Used (instead of windowed SSIM) to score Sobel edge maps specifically: edge maps are mostly
    flat/zero background (~97% in practice for these images), and windowed SSIM scores two flat
    zero regions as near-perfect agreement, which lets badly misaligned crops score almost as
    high as the true alignment purely from background agreement. NCC doesn't have this failure
    mode -- a constant region contributes zero variance, so it can't inflate the correlation.
    """
    a = a.ravel() - a.mean()
    b = b.ravel() - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / max(denom, 1e-12))


def register_crop(gt_reference_full, event_heatmap, target_hw=TARGET_HW):
    """
    Searches (crop_height, center_x, center_y) to maximize normalized cross-correlation (NCC, see
    _normalized_cross_correlation()) between Sobel-edge maps (see compute_edge_map()) of a resized
    crop of gt_reference_full and of event_heatmap, rather than their raw pixel values directly.
    gt_reference_full is whatever full-res GT channel registration is being scored against
    (currently GT intensity -- see main()); the returned crop parameters are then applied to the
    actual DoLP/AoP channels separately via apply_registration(). Two stages: coarse grid over the
    whole valid range, then a local gradient-free continuous refinement (Powell) from the best
    coarse point, for sub-pixel precision.

    Returns (crop_height, center_x, center_y, best_ncc).
    """
    target_h, target_w = target_hw
    native_h, native_w = gt_reference_full.shape

    max_crop_h = min(native_h, native_w * target_h / target_w)

    event_edges = compute_edge_map(event_heatmap)

    def score(params):
        crop_h, cx, cy = params
        candidate = _crop_and_resize(gt_reference_full, crop_h, cx, cy, target_hw)
        if candidate is None:
            return -1.0
        candidate_edges = compute_edge_map(candidate)
        return _normalized_cross_correlation(candidate_edges, event_edges)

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


def save_comparison_plot(gt_reference, event_heatmap, output_path, title_suffix=""):
    """
    Saves a 2x2 grid: top row is the raw registered GT reference crop (currently GT intensity --
    see main()) used for registration vs. the raw event-count heatmap; bottom row is their
    Sobel-gradient edge maps (see compute_edge_map()) -- i.e. what registration actually compares
    -- for visually sanity-checking both the raw inputs and the edge-based registration match.
    """
    reference_edges = compute_edge_map(gt_reference)
    heatmap_edges = compute_edge_map(event_heatmap)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    im00 = axes[0, 0].imshow(gt_reference, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im00, ax=axes[0, 0], label="Intensity")
    axes[0, 0].set_title(f"Registered GT Intensity{title_suffix}")
    axes[0, 0].axis("off")

    im01 = axes[0, 1].imshow(event_heatmap, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im01, ax=axes[0, 1], label="Event count (log1p, normalized)")
    axes[0, 1].set_title(f"Event heatmap{title_suffix}")
    axes[0, 1].axis("off")

    im10 = axes[1, 0].imshow(reference_edges, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im10, ax=axes[1, 0], label="Edge magnitude")
    axes[1, 0].set_title("GT reference edges")
    axes[1, 0].axis("off")

    im11 = axes[1, 1].imshow(heatmap_edges, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im11, ax=axes[1, 1], label="Edge magnitude")
    axes[1, 1].set_title("Event heatmap edges")
    axes[1, 1].axis("off")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    os.makedirs(args.output_gt_dir, exist_ok=True)

    scenes = group_scene_variants(args.cropped_events_dir)
    if not scenes:
        raise RuntimeError(f"No '*_trimmed.hdf5' files found in {args.cropped_events_dir}")

    csv_rows = []
    tol_px = CONSISTENCY_TOLERANCE_FRAC * TARGET_HW[0]

    for scene_name, variant_paths in tqdm(scenes.items(), desc='Scenes', unit='scene'):
        gt_path = os.path.join(args.orig_gt_dir, scene_name + '.h5')
        if not os.path.exists(gt_path):
            print(f"WARNING: no GT file '{gt_path}' for scene '{scene_name}', skipping")
            continue

        gt_dolp_full, gt_aop_full, gt_intensity_full = load_and_average_gt(gt_path)

        variant_results = []
        variant_heatmaps = {}
        for variant_path in variant_paths:
            variant_name = os.path.splitext(os.path.basename(variant_path))[0]

            _, x, y, _ = read_v2e_hdf5(variant_path)

            event_heatmap = compute_event_heatmap(x, y, target_hw=TARGET_HW)

            crop_h, cx, cy, best_ncc = register_crop(gt_intensity_full, event_heatmap, target_hw=TARGET_HW)
            variant_results.append({
                'scene': scene_name,
                'variant': variant_name,
                'crop_height': crop_h,
                'center_x': cx,
                'center_y': cy,
                'ncc': best_ncc,
            })
            if args.plot_comparison:
                variant_heatmaps[variant_name] = event_heatmap

        # Verify registration is consistent across bias variants of the same scene (all variants
        # should agree on roughly the same scale/translation).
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

        if args.plot_comparison:
            intensity_registered = _crop_and_resize(gt_intensity_full, median_crop_h, median_cx, median_cy,
                                                     target_hw=TARGET_HW)
            for variant_name, event_heatmap in variant_heatmaps.items():
                comparison_path = os.path.join(args.output_gt_dir, f'{variant_name}_comparison.png')
                save_comparison_plot(intensity_registered, event_heatmap, comparison_path,
                                      title_suffix=f' ({variant_name})')

    csv_path = os.path.join(args.output_gt_dir, 'registration_report.csv')
    fieldnames = ['scene', 'variant', 'crop_height', 'center_x', 'center_y', 'ncc', 'consistent']
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"Wrote registration report to {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Register/crop GT FLIR polarization frames to match a polarity-agnostic '
                    'event-count heatmap computed from cropped V2E-schema event .hdf5 files.')
    parser.add_argument('--cropped_events_dir', required=True,
                        help='Directory of cropped, trimmed V2E-schema .hdf5 event files, e.g. '
                            'produced by raw_to_cropped_events.py')
    parser.add_argument('--orig_gt_dir', required=True,
                        help='Directory of FLIR .h5 GT captures, one per scene')
    parser.add_argument('--output_gt_dir', required=True,
                        help='Directory to write cropped+registered GT .npy files, visualizations, '
                            'and the registration_report.csv consistency report')
    parser.add_argument('--plot_comparison', action='store_true',
                        help='Off by default. If set, also saves a side-by-side plot of the '
                            'registered GT DoLP and the event-count heatmap for each variant '
                            '(<variant>_comparison.png) in output_gt_dir.')
    args = parser.parse_args()
    main(args)
