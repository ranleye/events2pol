"""
Checks indoor_50's training-split events for hot pixels -- the fixed-rate, OFF-polarity-only
sensor defect `eval_bias_configs.py`'s `hot_pixel_masks()` masks per 8x8 patch in the bias-sweep
pipeline, but applied here to a whole 640x480 frame, since `phase_crop_and_augment.py`/`train.py`'s
training pipeline applies no such masking. See docs/src_overview.md's "Hot pixel check (training
split)" section (under "Dataset quality checks (indoor_50)") for the investigation this formalizes.

Needs no Metavision SDK or torch: only h5py/numpy, plus `CROP_WINDOWS`/`ROTATION_VARIANTS`/
`rotate_events_xy()` from `phase_crop_and_augment.py`, importable without the SDK (see that
module's own SDK-separation note).

Method:
    - Per-pixel ON/OFF event counts over the first `--window-fraction` (default 0.5, i.e. the
      first half) of each file by timestamp -- events are stored in non-decreasing time order, so
      this is a contiguous prefix, read without loading the rest of the file -- compared against
      an absolute `--min-count` (default 100,000). A flagged pixel's inter-event interval is also
      summarized (coefficient of variation): a genuinely "stuck" pixel fires near-continuously at
      close to a fixed rate (low CV), while a pixel merely on a busy scene edge fires in a bursty,
      content-driven pattern (high CV).
    - Unlike `eval_bias_configs.py`'s `hot_pixel_masks()`, this script does not use
      `HOT_PIXEL_FACTOR`. That ratio test is meaningful on `hot_pixel_masks()`'s own 8x8 patches,
      where the median reflects real local scene content, but degenerates on a full 640x480 frame:
      the per-polarity median was measured at 1.0 (OFF) or 0 (ON) in literally every one of this
      dataset's 72 `cropL_rot0`/`cropR_rot0` files (every training scene, not a sample) -- for the
      ratio test to ever bind tighter than `--min-count`, the median would need to exceed 5,000,
      about 3-4 orders of magnitude higher than ever observed. `--min-count` alone does all the
      real separating: counts cluster tightly either in the low hundreds (scene content; discarded)
      or above ~110,000 (every confirmed hot pixel, firing near-continuously at a near-fixed rate)
      -- a roughly two-order-of-magnitude gap with nothing in between, checked empirically on this
      dataset (3,315 vs. 111,869, the closest pair across the gap).
    - `cropL_rot0`/`cropR_rot0` files are scanned for every scene found in `--training-dir`
      (together they tile the full sensor *width* at native 640x480 resolution -- `CROP_WINDOWS`
      puts both at y in [120, 600), so the sensor's own top/bottom 120 rows, out of its full
      720-row height, are not covered by either -- so a hot pixel anywhere in that covered strip is
      caught directly, with no coordinate remapping needed: their stored (x, y) is already
      sensor-local up to each window's own `CROP_WINDOWS` offset). `rot180` is skipped for the same
      reason `rotn90` is skipped for cropA/cropB below: it comes from the same source file as
      `rot0`, just rotated differently, so it would only ever find the same physical sensor pixels.
    - `cropA`/`cropB` are scanned for `--cropab-scenes` scenes only, one rotation variant each
      (`rotp90`; mostly redundant with cropL/cropR in their region of sensor overlap -- see
      CROP_WINDOWS -- and checking `rotn90` too would add nothing: `augment_window()`'s caller
      reopens the *same* `{window}.hdf5` file -- the same raw events -- for both variants of one
      window, varying only the rotation applied, so they always find the same physical sensor
      pixels). Their stored (x, y) is in the *post-rotation* frame `augment_window()` wrote
      (640x480, same shape as cropL/cropR's), so it's first mapped back to the *pre-rotation*
      crop-local frame by inverting `rotate_events_xy()`. That function rotates a point by `k`
      steps of 90 degrees; rotating by +90 then by -90 (or vice versa) undoes itself, so the
      inverse of a call made with some `k` is the same function called again with `-k` -- but
      since a 90 degree rotation also swaps which axis is "width" and which is "height", the
      inverse call must be given the *post*-rotation shape as its own "pre" shape (that's what
      it's starting from). Concretely: `rotate_events_xy(x_rot, y_rot, width=pre_height,
      height=pre_width, k=-k)` recovers the original pre-rotation (x, y). From there, adding that
      window's own `CROP_WINDOWS` offset gives full-sensor coordinates, letting a hot pixel found
      via cropA/cropB be cross-checked against one found via cropL/cropR in the same frame.
    - Merges all detections by full-sensor (x, y), since the same physical defect can be (and
      was) found via more than one crop window.

Column definitions (`--output`, default `data/indoor_50/hot_pixels.csv`; one row per distinct
full-sensor hot-pixel location):
    - x_sensor, y_sensor: full 1280x720 sensor coordinates (not crop-local), as mapped above.
    - polarity: empirically found to be always "OFF" -- no ON-polarity candidate survived the
      count threshold in practice.
    - found_via_windows: ';'-joined set of crop windows (cropL/cropR/cropA/cropB) this location
      was detected through, across all scenes and rotation variants scanned.
    - n_scenes_detected: number of distinct scenes in which this sensor location was flagged, via
      any window.
    - scenes_scanned_for_this_pixel: the scan's own denominator for n_scenes_detected -- 36 (every
      training scene) if found_via_windows includes cropL or cropR, else `--cropab-scenes` (since
      a location found only via cropA/cropB was never checked against the other scenes).
    - detection_rate: n_scenes_detected / scenes_scanned_for_this_pixel.
    - confidence: "high" if detection_rate >= 0.9 and the median interval CV (below) is < 1.0,
      "medium" if detection_rate >= 0.4, else "low". A location detected in nearly every scanned
      instance at a near-constant rate is the clearest hot-pixel signature; a low detection rate
      and/or high CV is more likely a scene-content false positive from the coarse whole-frame
      median threshold (which, unlike `hot_pixel_masks()`'s small homogeneous patches, mixes in
      ordinary scene structure) than a genuine fixed defect.
    - median_count_half_window: median, across every (scene, window, rotation) instance this
      location was flagged in, of its raw event count over that instance's first-half time window.
    - approx_rate_events_per_sec: median_count_half_window divided by an approximate 4.4 s half-
      window (the training recordings run close to 8.85 s; not computed per-instance, so treat
      this as indicative, not exact).
    - median_interval_cv: median, across the same instances, of the coefficient of variation of
      this pixel's inter-event interval (std / mean of consecutive event timestamp differences,
      computed on whichever single instance each row's underlying detection recorded it from).
"""

import argparse
import csv
import glob
import os
import statistics as stats
from collections import defaultdict

import h5py
import numpy as np

from events2pol.phase_crop_and_augment import CROP_WINDOWS, ROTATION_VARIANTS, rotate_events_xy

W, H = 640, 480  # every variant's stored event (x, y) range, post-rotation where applicable
APPROX_HALF_WINDOW_S = 4.4  # for approx_rate_events_per_sec; see its column doc above
CROPAB_VARIANT = "rotp90"  # the only cropA/cropB rotation variant scan_cropa_cropb() checks -- see
# this module's docstring for why rotn90 would always find the same physical sensor pixels.


def scan_file(path, window_fraction, min_count):
    """
    Per-pixel ON/OFF counts and hot-pixel candidates over the first `window_fraction` of one
    file's events by timestamp. A candidate is any pixel whose count exceeds `min_count`.

    Returns:
        List of dicts, one per (pixel, polarity) flagged as a candidate: x, y (crop-local,
        post-rotation where applicable), count, n_events, interval_cv.
    """
    with h5py.File(path, "r") as f:
        t_col = f["events"][:, 0]
        t0, t1 = int(t_col[0]), int(t_col[-1])
        cutoff = t0 + int((t1 - t0) * window_fraction)
        n = int(np.searchsorted(t_col, cutoff, side="right"))
        raw = f["events"][:n]

    x = raw[:, 1].astype(np.int64)
    y = raw[:, 2].astype(np.int64)
    p = raw[:, 3].astype(np.int64)  # 0 = OFF, 1 = ON
    t = raw[:, 0].astype(np.int64)

    flat = p * (W * H) + y * W + x
    counts = np.bincount(flat, minlength=2 * W * H).reshape(2, H, W)  # [OFF, ON]
    hot = counts > min_count

    results = []
    for pol in (0, 1):
        ys, xs = np.where(hot[pol])
        for yy, xx in zip(ys, xs):
            mask = (p == pol) & (x == xx) & (y == yy)
            ts = np.sort(t[mask])
            if len(ts) >= 3:
                dt = np.diff(ts).astype(np.float64)
                cv = dt.std() / dt.mean() if dt.mean() > 0 else float("nan")
            else:
                cv = float("nan")
            results.append({
                "polarity": "OFF" if pol == 0 else "ON",
                "x": int(xx), "y": int(yy),
                "count": int(counts[pol, yy, xx]),
                "interval_cv": cv,
            })
    return results


def to_sensor_coords(window, variant, x, y):
    """
    Maps one hot pixel's stored (x, y) -- crop-local, post-rotation for cropA/cropB -- to full
    1280x720 sensor coordinates, inverting the `augment` subcommand's rotate_events_xy() first for
    cropA/cropB. See this module's docstring for why the inverse call swaps shape and negates k.
    """
    x0, y0, x1, y1 = CROP_WINDOWS[window]
    if window in ("cropL", "cropR"):
        return x + x0, y + y0

    _, k = ROTATION_VARIANTS[window][variant]
    pre_width, pre_height = x1 - x0, y1 - y0  # 480, 640
    x_pre, y_pre = rotate_events_xy(x, y, width=pre_height, height=pre_width, k=-k)
    return int(x_pre) + x0, int(y_pre) + y0


def scan_cropl_cropr(training_dir, window_fraction, min_count):
    """Scans every scene's cropL_rot0/cropR_rot0 file. Returns list of (scene, window, sensor_x, sensor_y, row)."""
    detections = []
    files = sorted(
        glob.glob(os.path.join(training_dir, "*_cropL_rot0.hdf5"))
        + glob.glob(os.path.join(training_dir, "*_cropR_rot0.hdf5"))
    )
    for i, path in enumerate(files):
        basename = os.path.basename(path)
        window = "cropL" if "_cropL_" in basename else "cropR"
        scene = basename.split("_crop")[0]
        for row in scan_file(path, window_fraction, min_count):
            if row["polarity"] != "OFF":
                continue
            sx, sy = to_sensor_coords(window, "rot0", row["x"], row["y"])
            detections.append((scene, window, sx, sy, row))
        print(f"[cropL/cropR {i + 1}/{len(files)}] {basename}: scanned")
    return detections, sorted({d[0] for d in detections} | {
        os.path.basename(f).split("_crop")[0] for f in files
    })


def scan_cropa_cropb(training_dir, scenes, window_fraction, min_count):
    """Scans cropA/cropB's CROPAB_VARIANT file for the given scenes. Returns list like scan_cropl_cropr's."""
    detections = []
    files = []
    for scene in scenes:
        for window in ("cropA", "cropB"):
            files.extend(
                glob.glob(os.path.join(training_dir, f"{scene}_{window}_{CROPAB_VARIANT}.hdf5"))
            )
    files = sorted(set(files))
    for i, path in enumerate(files):
        basename = os.path.basename(path)
        window = "cropA" if "_cropA_" in basename else "cropB"
        scene = basename.split("_crop")[0]
        for row in scan_file(path, window_fraction, min_count):
            if row["polarity"] != "OFF":
                continue
            sx, sy = to_sensor_coords(window, CROPAB_VARIANT, row["x"], row["y"])
            detections.append((scene, window, sx, sy, row))
        print(f"[cropA/cropB {i + 1}/{len(files)}] {basename}: scanned")
    return detections


def merge_detections(cl_cr_detections, ab_detections, n_training_scenes, n_cropab_scenes):
    """
    Merges detections from both scans by full-sensor (x, y) and computes each output row's
    columns, as documented in this module's docstring.
    """
    records = defaultdict(lambda: {"windows": set(), "counts": [], "cvs": [], "scenes": set()})
    for scene, window, sx, sy, row in cl_cr_detections + ab_detections:
        rec = records[(sx, sy)]
        rec["windows"].add(window)
        rec["counts"].append(row["count"])
        rec["cvs"].append(row["interval_cv"])
        rec["scenes"].add(scene)

    rows_out = []
    for (sx, sy), rec in sorted(records.items()):
        scanned_cl_cr = bool(rec["windows"] & {"cropL", "cropR"})
        max_n = n_training_scenes if scanned_cl_cr else n_cropab_scenes
        n = len(rec["scenes"])
        rate = n / max_n
        median_cv = stats.median(rec["cvs"])
        if rate >= 0.9 and median_cv < 1.0:
            confidence = "high"
        elif rate >= 0.4:
            confidence = "medium"
        else:
            confidence = "low"
        median_count = stats.median(rec["counts"])
        rows_out.append({
            "x_sensor": sx,
            "y_sensor": sy,
            "polarity": "OFF",
            "found_via_windows": ";".join(sorted(rec["windows"])),
            "n_scenes_detected": n,
            "scenes_scanned_for_this_pixel": max_n,
            "detection_rate": round(rate, 2),
            "confidence": confidence,
            "median_count_half_window": int(median_count),
            "approx_rate_events_per_sec": round(median_count / APPROX_HALF_WINDOW_S, 1),
            "median_interval_cv": round(median_cv, 4),
        })
    return rows_out


def main(args):
    cl_cr_detections, training_scenes = scan_cropl_cropr(
        args.training_dir, args.window_fraction, args.min_count
    )
    cropab_scenes = training_scenes[:args.cropab_scenes]
    print(f"\nCross-checking cropA/cropB against {len(cropab_scenes)} of {len(training_scenes)} "
          f"training scenes: {cropab_scenes}\n")
    ab_detections = scan_cropa_cropb(
        args.training_dir, cropab_scenes, args.window_fraction, args.min_count
    )

    rows_out = merge_detections(
        cl_cr_detections, ab_detections, len(training_scenes), len(cropab_scenes)
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    from collections import Counter
    print(f"\nWrote {len(rows_out)} distinct hot-pixel locations to {args.output}")
    print(f"Confidence breakdown: {dict(Counter(r['confidence'] for r in rows_out))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Checks indoor_50's training-split events for hot pixels (see module "
        "docstring for method and output column definitions).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--training-dir", default="data/indoor_50/splits/events/training",
        help="Directory of training-split event .hdf5 files (one flat directory, all variants).",
    )
    parser.add_argument(
        "--cropab-scenes", type=int, default=5,
        help="Number of training scenes (of those found via cropL/cropR) to additionally "
        "cross-check through cropA/cropB's rotp90 files. Set to a larger number (up to the full "
        "scene count) for more confident detection_rate/confidence values on cropA/cropB-only "
        "locations, at a proportional runtime cost.",
    )
    parser.add_argument(
        "--window-fraction", type=float, default=0.5,
        help="Fraction of each recording's time span (from its start) to scan. Hot pixels were "
        "found to fire for a whole recording, so less than 1.0 is enough to detect them while "
        "reading less data.",
    )
    parser.add_argument(
        "--min-count", type=int, default=100_000,
        help="Absolute event count (within --window-fraction of one recording) above which a "
        "pixel is flagged. 100,000 sits in the gap found empirically on this dataset between "
        "scene-content outliers (at most a few hundred) and confirmed hot pixels (above "
        "~110,000). See module docstring for why a ratio-to-median test (as "
        "eval_bias_configs.py's hot_pixel_masks() uses) was dropped in favor of this alone.",
    )
    parser.add_argument(
        "--output", default="data/indoor_50/hot_pixels.csv",
        help="Output CSV path (see module docstring for column definitions).",
    )
    args = parser.parse_args()
    main(args)
