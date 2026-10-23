"""
Computes a polarity-agnostic event-count heatmap from already-cropped .hdf5 event files and uses
it to perform registration with the GT FLIR image -- no model or inference required.

If FLIR .h5 file contains more than one (DoLP, AoP) frame pair, frame pairs should be averaged.
    The resulting average frame is demosaiced into DoLP, AoP, and total intensity; intensity is
    registered against the event heatmap (see Implementation notes), and the winning crop is then
    applied to DoLP and AoP to produce the final cropped output. Spatial upsampling or
    downsampling may be necessary.

Spatial crop should be centered with respect to the original spatial dimensions.

cropped_events_dir may contain multiple event files for the same scene with varying bias parameters. These
should all correspond to only one GT file.

Input:
    - cropped_events_dir: Cropped, flat V2E-schema .hdf5 event files, produced upstream by
      raw_to_cropped_events.py (reads trimmed .raw recordings via the Metavision SDK, center-crops, and
      writes this schema directly -- see that script's docstring).
    - orig_gt_dir: FLIR .h5 files
Output:
    - output_gt_dir:
        - '{scene}.npy': Cropped and registered GT labels. Shape: (2, H, W) float32, where
          channel 0 --> DoLP and channel 1 --> AoP.
        - '{scene}.png': DoLP/AoP visualization of the same.
        - '{variant}_comparison.png' (only if --plot_comparison is passed): registered GT
          intensity and the event heatmap, plus their joint histogram and MI score, for visually
          sanity-checking registration quality.
        - 'registration_report.csv': per-variant registration parameters, MI score, and
          cross-variant consistency flag.

Implementation notes:
    - Registration searches 3 parameters (crop height/scale, plus the crop box's x/y center within the FLIR
      frame) via a coarse grid search refined by a local continuous optimizer, maximizing mutual
      information (MI, see _mutual_information()) between the resized GT intensity crop (total
      unpolarized intensity s0, log1p-compressed and max-normalized to [0,1] -- see
      load_and_average_gt()) and the event-count heatmap (ON+OFF combined, log1p-compressed and
      max-normalized to [0,1] -- see compute_event_heatmap()), scored directly on raw pixel/count
      values. GT intensity is used as the registration target because it's
      expected to correlate with event-count structure more directly than degree-of-polarization does,
      since events fire on log-intensity changes; the winning crop parameters are then applied
      separately to the actual DoLP/AoP channels via apply_registration(). MI (rather than a
      linear-correlation metric) is used because it captures arbitrary statistical dependency between
      the two images' value distributions, and involves no derivative/high-pass step, so it doesn't
      mechanically amplify per-pixel sensor noise into spurious structure. The event heatmap is
      additionally median-filtered before scoring (see MEDIAN_FILTER_SIZE) to strip hot/noisy pixels;
      GT intensity crops are not, since they come from a clean averaged camera capture.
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
from matplotlib.patches import Rectangle
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from skimage.transform import resize as sk_resize
from tqdm import tqdm

TARGET_HW = (480, 640)  # (H, W) -- matches the fixed resolution the downstream UNet training
                        # pipeline expects (hardcoded the same way in eval.py / train_polarization_new.py)

# Tolerance: if per-variant registration parameters (crop_height, center_x, center_y) spread by
# more than this fraction of TARGET_HW[0] across bias variants of the same scene, a warning is
# logged. Adjustable.
CONSISTENCY_TOLERANCE_FRAC = 0.05

# Smallest crop_height register_crop() will consider, as a fraction of TARGET_HW[0]. Below 1.0 so
# the search can also consider crops smaller than the target resolution (upsampled to fit), not
# just downsampled ones -- the true registration may require zooming in tighter than target_h.
MIN_CROP_SCALE = 0.5

# Largest crop_height register_crop() will consider, as a fraction of native_h.
MAX_CROP_SCALE = 0.4

# Number of bins per axis for the 2D joint histogram used by _mutual_information(). Not exposed
# as a CLI arg, same as CONSISTENCY_TOLERANCE_FRAC. Coarser than typical 8-bit-image MI use (e.g.
# 256 bins) since both inputs here are continuous, noisy, [0,1]-normalized signals rather than
# clean discrete pixel values -- too many bins makes the joint histogram sparse and the MI
# estimate noisy; too few discards the structure MI needs to detect.
MI_HISTOGRAM_BINS = 28

# Median filter window size (pixels) applied to the event heatmap only (not GT intensity) before
# MI scoring, to strip impulsive/salt-and-pepper-style noise (e.g. hot pixels) that would
# otherwise distort its joint histogram with GT intensity. Not exposed as a CLI arg, same as
# CONSISTENCY_TOLERANCE_FRAC. GT intensity isn't filtered since it's a clean averaged camera
# capture, not per-pixel event counts.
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
# GT loading: averaging, demosaicing, DoLP/AoP/intensity
# ---------------------------------------------------------------------------

def load_and_average_gt(flir_h5_path, log_scale=True):
    """
    Reads all frames from a FLIR polarization capture, averages the raw mosaic frames first
    (float64 accumulation for numerical stability), then demosaics once and computes DoLP+AoP
    from the averaged frame -- rather than computing per-frame DoLP/AoP and averaging those.

    Demosaic pattern and AoP formula match read_aop.py exactly.

    Also returns the total (unpolarized) intensity s0 = (i0+i45+i90+i135)/2 -- used as the
    registration target in main() instead of DoLP, since intensity structure (what an event
    camera's log-intensity changes actually respond to) is expected to correlate with event-count
    structure more directly than degree-of-polarization does. s0 is log1p-compressed by default
    (mirroring compute_event_heatmap()'s treatment of event counts) before max-normalizing to
    [0,1], since a handful of bright outlier pixels (e.g. specular highlights) can otherwise
    dominate _mutual_information()'s adaptive joint-histogram binning and crowd the real,
    lower-intensity scene structure into just a couple of bins.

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

    intensity_raw = np.log1p(s0) if log_scale else s0
    intensity = (intensity_raw / max(intensity_raw.max(), 1e-6)).astype(np.float32)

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


def _mutual_information(a, b, bins=MI_HISTOGRAM_BINS):
    """
    Mutual information between two same-shape arrays, estimated from their 2D joint histogram.

    Captures arbitrary statistical dependency between the two images' value distributions rather
    than assuming a linear/monotonic brightness correspondence, and involves no derivative/
    high-pass step, so it doesn't mechanically amplify per-pixel sensor noise into spurious
    structure the way a gradient-based feature would.

    Always >= 0 (0 iff the two images are statistically independent); no fixed upper bound.
    """
    hgram, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=bins)
    pxy = hgram / hgram.sum()
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    px_py = px[:, None] * py[None, :]
    nzs = pxy > 0
    return float(np.sum(pxy[nzs] * np.log(pxy[nzs] / px_py[nzs])))


def register_crop(gt_reference_full, event_heatmap, target_hw=TARGET_HW, *,
                  min_crop_h=None, max_crop_h=None, num_heights=20, num_positions=16,
                  denoise_heatmap=True, min_center_x=None, max_center_x=None,
                  min_center_y=None, max_center_y=None, powell_maxiter=None):
    """
    Searches (crop_height, center_x, center_y) to maximize mutual information (MI, see
    _mutual_information()) between a resized crop of gt_reference_full and event_heatmap, scored
    directly on raw pixel/count values (no edge extraction). event_heatmap is median-filtered
    (see MEDIAN_FILTER_SIZE) before scoring to strip hot/noisy pixels, unless denoise_heatmap is
    False; gt_reference_full crops are never filtered, since it's a clean averaged camera capture.
    gt_reference_full is whatever full-res GT channel registration is being scored against
    (currently GT intensity -- see main()); the returned crop parameters are then applied to the
    actual DoLP/AoP channels separately via apply_registration(). Two stages: coarse grid over the
    whole valid range, then a local gradient-free continuous refinement (Powell) from the best
    coarse point, for sub-pixel precision.

    Args:
        -   min_crop_h, max_crop_h: Crop height search range, in gt_reference_full pixels. None
            uses MIN_CROP_SCALE / MAX_CROP_SCALE, which are tuned for TARGET_HW. max_crop_h is
            always clamped to the largest crop that fits inside gt_reference_full.
        -   num_heights: Number of crop heights in the coarse grid
        -   num_positions: Number of center positions searched per axis (cx, cy) at each height
            in the coarse grid. If the true optimum sits near a weak/ambiguous region of the MI
            landscape, a sparse position grid can leave Powell's refinement starting from (and
            unable to escape) a coarse point sitting right at the grid's own edge -- raising this
            gives the coarse search, not just Powell, a chance to find the real optimum.
        -   denoise_heatmap: If False, scores directly against the raw event_heatmap instead of
            its median-filtered version -- for testing whether the denoising step itself is
            distorting the registration (e.g. smoothing away real structure near object edges)
            rather than just stripping impulsive noise.
        -   min_center_x, max_center_x, min_center_y, max_center_y: Optional bounds (in
            gt_reference_full pixels) narrowing the center search below its default full valid
            range. None (the default) leaves that axis unrestricted, same as before this option
            existed. Each bound is intersected with the geometric range a given crop_height allows
            (crop_w/2 .. native_w - crop_w/2, and similarly for y); if the intersection is empty
            at some crop_height, that height is skipped in the coarse grid rather than raising, so
            a width range that's only reachable at some heights still works. Narrowing these lets
            a fixed grid density (num_heights x num_positions) resolve a known-good region more
            finely instead of spending evaluations on positions already ruled out.
        -   powell_maxiter: Caps Powell's 'maxiter' and 'maxfev' (at 20x maxiter). None (the
            default) leaves scipy's own default (len(x0)*1000 = 3000) in effect, same as before
            this option existed. On a noisy objective (e.g. denoise_heatmap=False) or a coarse
            point sitting at a tight center_x/center_y bound, Powell's refinement can take far
            longer to decide it has converged than on a smooth one -- observed per-scene cost
            swinging from ~20 min to over an hour on indoor_50 with denoise_heatmap=False and a
            narrow center range, against single-digit seconds of coarse-grid cost. Capping this
            trades a small amount of refinement precision for a predictable worst-case runtime.

    Returns (crop_height, center_x, center_y, best_mi).
    """
    target_h, target_w = target_hw
    native_h, native_w = gt_reference_full.shape

    if min_crop_h is None:
        min_crop_h = target_h * MIN_CROP_SCALE
    if max_crop_h is None:
        max_crop_h = native_h * MAX_CROP_SCALE
    # Largest crop whose width (locked to target_hw's aspect ratio) and height both fit.
    max_crop_h = min(max_crop_h, native_h, native_w * target_h / target_w)
    if min_crop_h >= max_crop_h:
        raise ValueError(f"Minimum crop height is greater than or equal to maximum crop height (min_crop_h: {min_crop_h:.3f}, max_crop_h: {max_crop_h:.3f}).\nPlease give a larger range.")

    scored_heatmap = (median_filter(event_heatmap, size=MEDIAN_FILTER_SIZE) if denoise_heatmap
                      else event_heatmap)

    def score(params):
        crop_h, cx, cy = params
        candidate = _crop_and_resize(gt_reference_full, crop_h, cx, cy, target_hw)
        if candidate is None:
            return -1.0
        return _mutual_information(candidate, scored_heatmap)

    # Coarse grid: sweep crop height (i.e. scale), and at each height sweep a coarse grid of
    # valid center positions, each axis intersected with the caller's restriction (if any).
    best_score = -1.0
    best_params = None
    for crop_h in np.linspace(min_crop_h, max_crop_h, num_heights):
        crop_w = crop_h * target_w / target_h
        cx_lo = crop_w / 2.0 if min_center_x is None else max(crop_w / 2.0, min_center_x)
        cx_hi = native_w - crop_w / 2.0 if max_center_x is None else min(native_w - crop_w / 2.0, max_center_x)
        cy_lo = crop_h / 2.0 if min_center_y is None else max(crop_h / 2.0, min_center_y)
        cy_hi = native_h - crop_h / 2.0 if max_center_y is None else min(native_h - crop_h / 2.0, max_center_y)
        if cx_lo >= cx_hi or cy_lo >= cy_hi:
            continue  # this height's valid center range doesn't overlap the caller's restriction
        cx_range = np.linspace(cx_lo, cx_hi, num_positions)
        cy_range = np.linspace(cy_lo, cy_hi, num_positions)
        for cx in cx_range:
            for cy in cy_range:
                s = score((crop_h, cx, cy))
                if s > best_score:
                    best_score = s
                    best_params = (float(crop_h), float(cx), float(cy))

    if best_params is None:
        raise ValueError("No (crop_height, center_x, center_y) in the search ranges produces a "
                         "valid crop -- min_center_x/max_center_x/min_center_y/max_center_y may be "
                         "too narrow or inconsistent with min_crop_h/max_crop_h.")

    # Local refinement around the best coarse point.
    cx_bound = (0 if min_center_x is None else min_center_x,
               native_w if max_center_x is None else max_center_x)
    cy_bound = (0 if min_center_y is None else min_center_y,
               native_h if max_center_y is None else max_center_y)
    options = ({'maxiter': powell_maxiter, 'maxfev': powell_maxiter * 20}
              if powell_maxiter is not None else None)
    result = minimize(
        lambda params: -score(params),
        x0=np.array(best_params),
        method='Powell',
        bounds=[(min_crop_h, max_crop_h), cx_bound, cy_bound],
        options=options,
    )
    # Powell tracks its best point throughout, so a capped/unconverged run (result.success=False)
    # still returns a usable, likely-improved point -- only the score comparison matters here, not
    # whether scipy considers the run fully converged.
    if -result.fun > best_score:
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

def save_comparison_plot(gt_reference, event_heatmap, output_path, title_suffix="", *,
                          gt_reference_full, crop_height, center_x, center_y, target_hw=TARGET_HW,
                          reference_label="Intensity", denoise_heatmap=True):
    """
    Saves a 2x4 grid: top row is the full-size GT reference image (DoLP or intensity -- see
    reference_label and --registration_target in main()) with the registered crop region
    outlined, the registered crop itself, the raw event-count heatmap, and the heatmap actually
    used for scoring (median-filtered, see MEDIAN_FILTER_SIZE, unless denoise_heatmap is False, in
    which case this is the same raw heatmap scored directly -- see register_crop()); bottom-left is
    the 2D joint histogram of the registered crop vs. that scored heatmap's pixel-intensity pairs
    (log1p-scaled counts) -- i.e. what registration actually compares via mutual information --
    and bottom-second-from-left reports the numeric MI score. A tight/structured joint histogram
    indicates strong statistical dependency (good alignment); a diffuse/uniform one indicates
    weak dependency.

    gt_reference_full, crop_height, center_x, center_y are the full-size image and winning
    registration parameters (see register_crop()) needed to draw the crop-region rectangle.
    reference_label names the GT reference channel (e.g. "DoLP" or "Intensity") for titles/labels.
    denoise_heatmap must match whatever register_crop() was actually called with, so the displayed
    MI score and joint histogram reflect what the search optimized.
    """
    scored_label = "denoised" if denoise_heatmap else "raw"
    scored_heatmap = (median_filter(event_heatmap, size=MEDIAN_FILTER_SIZE) if denoise_heatmap
                      else event_heatmap)
    mi_score = _mutual_information(gt_reference, scored_heatmap)
    hgram, _, _ = np.histogram2d(gt_reference.ravel(), scored_heatmap.ravel(), bins=MI_HISTOGRAM_BINS)

    target_h, target_w = target_hw
    crop_w = crop_height * target_w / target_h
    rect_xy = (center_x - crop_w / 2.0, center_y - crop_height / 2.0)

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    im_full = axes[0, 0].imshow(gt_reference_full, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im_full, ax=axes[0, 0], label=reference_label)
    axes[0, 0].add_patch(Rectangle(rect_xy, crop_w, crop_height,
                                    edgecolor="red", facecolor="none", linewidth=2))
    axes[0, 0].set_title(f"Full-size GT {reference_label}{title_suffix}")
    axes[0, 0].axis("off")

    im00 = axes[0, 1].imshow(gt_reference, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im00, ax=axes[0, 1], label=reference_label)
    axes[0, 1].set_title(f"Registered GT {reference_label}{title_suffix}")
    axes[0, 1].axis("off")

    im01 = axes[0, 2].imshow(event_heatmap, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im01, ax=axes[0, 2], label="Event count (log1p, normalized)")
    axes[0, 2].set_title(f"Event heatmap{title_suffix}")
    axes[0, 2].axis("off")

    im02 = axes[0, 3].imshow(scored_heatmap, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im02, ax=axes[0, 3], label="Event count (log1p, normalized)")
    axes[0, 3].set_title(f"Event heatmap ({scored_label}){title_suffix}")
    axes[0, 3].axis("off")

    im10 = axes[1, 0].imshow(
        np.log1p(hgram).T, origin="lower", cmap="viridis", aspect="auto", extent=[0, 1, 0, 1],
    )
    fig.colorbar(im10, ax=axes[1, 0], label="log(1 + joint count)")
    axes[1, 0].set_xlabel(f"GT {reference_label}")
    axes[1, 0].set_ylabel(f"Event heatmap ({scored_label})")
    axes[1, 0].set_title("Joint histogram (what MI compares)")

    axes[1, 1].axis("off")
    axes[1, 1].text(0.5, 0.5, f"Mutual information:\n{mi_score:.4f}",
                     ha="center", va="center", fontsize=14, transform=axes[1, 1].transAxes)

    axes[1, 2].axis("off")
    axes[1, 3].axis("off")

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

            crop_h, cx, cy, best_mi = register_crop(gt_intensity_full, event_heatmap, target_hw=TARGET_HW)
            variant_results.append({
                'scene': scene_name,
                'variant': variant_name,
                'crop_height': crop_h,
                'center_x': cx,
                'center_y': cy,
                'mi': best_mi,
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
                                      title_suffix=f' ({variant_name})',
                                      gt_reference_full=gt_intensity_full,
                                      crop_height=median_crop_h, center_x=median_cx, center_y=median_cy)

    csv_path = os.path.join(args.output_gt_dir, 'registration_report.csv')
    fieldnames = ['scene', 'variant', 'crop_height', 'center_x', 'center_y', 'mi', 'consistent']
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
                        help='Off by default. If set, also saves a 2x2 plot per variant of the '
                            'registered GT intensity and the event-count heatmap, plus their joint '
                            'histogram and MI score, for visually sanity-checking registration '
                            'quality (<variant>_comparison.png) in output_gt_dir.')
    args = parser.parse_args()
    main(args)