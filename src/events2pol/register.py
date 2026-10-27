"""
Computes a polarity-agnostic event-count heatmap from already-cropped .hdf5 event files and uses
it to perform registration with the GT FLIR image -- no model or inference required.

Function library consumed by check_registration.py, register_sweep.py,
apply_shared_registration.py, and phase_crop_and_augment.py -- this module itself has no
standalone CLI/pipeline stage.

If FLIR .h5 file contains more than one (DoLP, AoP) frame pair, frame pairs should be averaged.
    The resulting average frame is demosaiced into DoLP, AoP, and total intensity; intensity is
    registered against the event heatmap (see Implementation notes), and the winning crop is then
    applied to DoLP and AoP to produce the final cropped output. Spatial upsampling or
    downsampling may be necessary.

Spatial crop should be centered with respect to the original spatial dimensions.

Implementation notes:
    - Registration searches 3 parameters (crop height/scale, plus the crop box's x/y center within
      the FLIR frame) via a coarse grid search refined by a local continuous optimizer, maximizing
      mutual information (MI, see utils.image_utils.mutual_information()) between the resized GT
      intensity crop (total unpolarized intensity s0, log1p-compressed and max-normalized to [0,1]
      -- see load_and_average_gt()) and the event-count heatmap (ON+OFF combined, log1p-compressed
      and max-normalized to [0,1] -- see compute_event_heatmap()), scored directly on raw
      pixel/count values (the raw heatmap -- denoising it before scoring was tried and found
      unnecessary). GT intensity is used as the registration target because it's expected to
      correlate with event-count structure more directly than degree-of-polarization does, since
      events fire on log-intensity changes; the winning crop parameters are then applied
      separately to the actual DoLP/AoP channels via apply_registration(). MI (rather than a
      linear-correlation metric) is used because it captures arbitrary statistical dependency
      between the two images' value distributions, and involves no derivative/high-pass step, so
      it doesn't mechanically amplify per-pixel sensor noise into spurious structure.
    - Multiple bias-variant files per scene (e.g. scene_0_CT_15/20/25) are each registered
      independently against their own event heatmap (the fitted registration parameters should
      agree across variants of the same scene), then reconciled to a single per-scene
      registration via the median of each parameter, since exactly one GT .npy is produced per
      scene.
    - Deliberately has no dependency on the Metavision SDK, OpenEB, or torch/a trained model at all
      (no metavision_core/metavision_hal/torch imports): input event files are already in the flat
      V2E schema, read via plain h5py with no native plugin involved, and the registration target
      is the event count heatmap itself, not a model prediction.
"""

from typing import cast

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.optimize import minimize

from events2pol.utils.image_utils import MI_HISTOGRAM_BINS, crop_and_resize, mutual_information

TARGET_HW = (480, 640)  # (H, W) -- matches the fixed resolution the downstream UNet training
                        # pipeline expects (hardcoded the same way in eval.py / train.py)

# Smallest crop_height register_crop() will consider, as a fraction of TARGET_HW[0]. Below 1.0 so
# the search can also consider crops smaller than the target resolution (upsampled to fit), not
# just downsampled ones -- the true registration may require zooming in tighter than target_h.
MIN_CROP_SCALE = 0.5

# Largest crop_height register_crop() will consider, as a fraction of native_h.
MAX_CROP_SCALE = 0.4


# ---------------------------------------------------------------------------
# Event reading
# ---------------------------------------------------------------------------

def read_v2e_hdf5(input_hdf5_path):
    """
    Reads a flat V2E-schema event .hdf5 file (single 'events' dataset, shape (N,4) uint32,
    columns [t_us, x, y, p]), as written by phase_crop_and_augment.py's phase-crop stage. Files
    are already center-cropped to TARGET_HW upstream, so no cropping happens here.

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
    registration target in check_registration.py/register_sweep.py instead of DoLP, since
    intensity structure (what an event camera's log-intensity changes actually respond to) is
    expected to correlate with event-count structure more directly than degree-of-polarization
    does. s0 is log1p-compressed by default (mirroring compute_event_heatmap()'s treatment of
    event counts) before max-normalizing to [0,1], since a handful of bright outlier pixels (e.g.
    specular highlights) can otherwise dominate mutual_information()'s adaptive joint-histogram
    binning and crowd the real, lower-intensity scene structure into just a couple of bins.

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

def register_crop(gt_reference_full, event_heatmap, target_hw=TARGET_HW, *,
                  min_crop_h=None, max_crop_h=None, num_heights=20, num_positions=16,
                  min_center_x=None, max_center_x=None,
                  min_center_y=None, max_center_y=None, powell_maxiter=None):
    """
    Searches (crop_height, center_x, center_y) to maximize mutual information (MI, see
    utils.image_utils.mutual_information()) between a resized crop of gt_reference_full and
    event_heatmap, scored directly on raw pixel/count values (no edge extraction, no denoising).
    gt_reference_full is whatever full-res GT channel registration is being scored against
    (typically GT intensity); the returned crop parameters are then applied to the actual DoLP/AoP
    channels separately via apply_registration(). Two stages: coarse grid over the whole valid
    range, then a local gradient-free continuous refinement (Powell) from the best coarse point,
    for sub-pixel precision.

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
            this option existed. On a coarse point sitting at a tight center_x/center_y bound,
            Powell's refinement can take far longer to decide it has converged than on a smooth
            one. Capping this trades a small amount of refinement precision for a predictable
            worst-case runtime.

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

    def score(params):
        crop_h, cx, cy = params
        candidate = crop_and_resize(gt_reference_full, crop_h, cx, cy, target_hw)
        if candidate is None:
            return -1.0
        return mutual_information(candidate, event_heatmap)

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
    dolp = crop_and_resize(gt_dolp_full, crop_height, center_x, center_y, target_hw)
    if dolp is None:
        raise ValueError(
            f"Registration parameters (crop_height={crop_height}, center=({center_x},{center_y})) "
            "produced an out-of-bounds crop"
        )

    sin_full = np.sin(2.0 * gt_aop_full)
    cos_full = np.cos(2.0 * gt_aop_full)
    sin_resized = crop_and_resize(sin_full, crop_height, center_x, center_y, target_hw)
    cos_resized = crop_and_resize(cos_full, crop_height, center_x, center_y, target_hw)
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
                          reference_label="Intensity"):
    """
    Saves a 2x3 grid: top row is the full-size GT reference image (DoLP or intensity, chosen by
    the caller -- see reference_label) with the registered crop region outlined, the registered
    crop itself, and the raw event-count heatmap used for scoring; bottom-left is the 2D joint
    histogram of the registered crop vs. the event heatmap's pixel-intensity pairs (log1p-scaled
    counts) -- i.e. what registration actually compares via mutual information -- and
    bottom-middle reports the numeric MI score. A tight/structured joint histogram indicates
    strong statistical dependency (good alignment); a diffuse/uniform one indicates weak
    dependency.

    gt_reference_full, crop_height, center_x, center_y are the full-size image and winning
    registration parameters (see register_crop()) needed to draw the crop-region rectangle.
    reference_label names the GT reference channel (e.g. "DoLP" or "Intensity") for titles/labels.
    """
    mi_score = mutual_information(gt_reference, event_heatmap)
    hgram, _, _ = np.histogram2d(gt_reference.ravel(), event_heatmap.ravel(), bins=MI_HISTOGRAM_BINS)

    target_h, target_w = target_hw
    crop_w = crop_height * target_w / target_h
    rect_xy = (center_x - crop_w / 2.0, center_y - crop_height / 2.0)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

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

    im10 = axes[1, 0].imshow(
        np.log1p(hgram).T, origin="lower", cmap="viridis", aspect="auto", extent=[0, 1, 0, 1],
    )
    fig.colorbar(im10, ax=axes[1, 0], label="log(1 + joint count)")
    axes[1, 0].set_xlabel(f"GT {reference_label}")
    axes[1, 0].set_ylabel("Event heatmap")
    axes[1, 0].set_title("Joint histogram (what MI compares)")

    axes[1, 1].axis("off")
    axes[1, 1].text(0.5, 0.5, f"Mutual information:\n{mi_score:.4f}",
                     ha="center", va="center", fontsize=14, transform=axes[1, 1].transAxes)

    axes[1, 2].axis("off")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
