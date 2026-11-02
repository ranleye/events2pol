"""
Computes the one-time voxel-normalization constant used by train.py/eval.py: the RMS over every
element (bins x H x W, zeros included) of every voxel in the training split, with the sensor's
known hot pixels excluded first so their huge, scene-independent magnitude doesn't set an
artificially large scale. Run once per dataset; train.py/eval.py then divide every voxel (every
subset -- training, validation, test) by the single constant this script writes, so no
information from held-out data ever feeds back into the normalization itself.

Hot pixels are masked **only** for this computation, not in the voxels train.py/eval.py actually
feed to the model -- the network sees them unmasked, at full magnitude (a deliberate choice, not
revisited here).

Needs no Metavision SDK (reads already-augmented `.hdf5` files, same as train.py's
EventsToPolDataset), but does need torch (for the DataLoader/accumulation), same import tier as
train.py.

Method:
    - Loads data/indoor_50/hot_pixels.csv, keeps rows with confidence in {"high", "medium"}
      (79 of 81 locations) -- see check_hot_pixels.py and docs/src_overview.md for how this file
      was produced.
    - For each of the 8 (window, rotation) combinations in phase_crop_and_augment.py's
      ROTATION_VARIANTS (cropL/cropR x rot0/rot180, cropA/cropB x rotp90/rotn90), maps every kept
      sensor coordinate to that variant's own final stored local (x, y) -- the forward direction
      augment_window() itself uses (subtract the window's CROP_WINDOWS offset, bounds-check
      against its pre-rotation shape, apply rotate_events_xy with that variant's own k) -- the
      opposite direction from check_hot_pixels.py's to_sensor_coords(), which inverts this same
      transform to go the other way.
    - Wraps a small local subclass of train.py's EventsToPolDataset (defined only in this script)
      that zeroes a sample's voxel at its own (window, rotation)'s precomputed local hot-pixel
      coordinates, in a DataLoader over the training split only, and accumulates, in float64,
      sum(voxel**2) and the total element count across every batch.
    - rms = sqrt(sum_sq / count), written to a JSON alongside enough metadata to audit how it was
      computed later.
"""

import argparse
import csv
import datetime
import json
import math
import os
import re

import torch
from torch.utils.data import DataLoader

from events2pol.phase_crop_and_augment import CROP_WINDOWS, ROTATION_VARIANTS, rotate_events_xy
from events2pol.train import EventsToPolDataset

SENSOR_SIZE = (480, 640)  # H, W -- matches train.py's own hardcoded voxel shape
_SCENE_RE = re.compile(
    r"^(?P<scene>.+)_(?P<window>cropL|cropR|cropA|cropB)_(?P<rotation>rot0|rot180|rotp90|rotn90)$"
)


def load_hot_pixels(csv_path, confidence_tiers):
    """Reads hot_pixels.csv, keeping only rows whose confidence is in confidence_tiers."""
    coords = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            if row["confidence"] in confidence_tiers:
                coords.append((int(row["x_sensor"]), int(row["y_sensor"])))
    return coords


def to_local_coords(window, variant, x_sensor, y_sensor):
    """
    Forward-maps one full-sensor (x_sensor, y_sensor) to the final stored local (x, y) of one
    (window, variant) training file, or None if this sensor pixel isn't inside this window's box
    at all. See this module's docstring for why this is the forward (not inverted) transform.
    """
    x0, y0, x1, y1 = CROP_WINDOWS[window]
    x_pre, y_pre = x_sensor - x0, y_sensor - y0
    width, height = x1 - x0, y1 - y0  # pre-rotation crop shape
    if not (0 <= x_pre < width and 0 <= y_pre < height):
        return None
    _, k = ROTATION_VARIANTS[window][variant]
    x_local, y_local = rotate_events_xy(x_pre, y_pre, width, height, k)
    return int(x_local), int(y_local)


def precompute_hot_pixel_locals(sensor_coords):
    """
    Returns {(window, rotation): (ys, xs)} -- torch.long tensors of every sensor coordinate's
    local position in that (window, rotation)'s stored files, ready for vectorized
    voxel[:, ys, xs] = 0. Dropped for a given (window, rotation) if out of that window's bounds.
    """
    locals_by_variant = {}
    for window, variants in ROTATION_VARIANTS.items():
        for rotation in variants:
            xs, ys = [], []
            for x_sensor, y_sensor in sensor_coords:
                local = to_local_coords(window, rotation, x_sensor, y_sensor)
                if local is not None:
                    xs.append(local[0])
                    ys.append(local[1])
            locals_by_variant[(window, rotation)] = (
                torch.tensor(ys, dtype=torch.long),
                torch.tensor(xs, dtype=torch.long),
            )
    return locals_by_variant


def parse_window_rotation(scene_name):
    """scene_name, e.g. 'scene_I16_cropL_rot0' -> ('cropL', 'rot0')."""
    m = _SCENE_RE.match(scene_name)
    if not m:
        raise ValueError(f"'{scene_name}' doesn't match <scene>_<window>_<rotation>")
    return m.group("window"), m.group("rotation")


class HotPixelMaskedDataset(EventsToPolDataset):
    """
    EventsToPolDataset, with this sample's own (window, rotation) hot-pixel locations zeroed out
    of the returned voxel before the RMS over it is accumulated. voxel_rms is deliberately left
    at its default (None) -- this script measures the RMS of the raw, not-yet-normalized voxel,
    which is the entire point.
    """

    def __init__(self, *args, hot_pixel_locals, **kwargs):
        super().__init__(*args, **kwargs)
        self.hot_pixel_locals = hot_pixel_locals

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        _, _, scene_name = self.scenes[idx]
        window, rotation = parse_window_rotation(scene_name)
        ys, xs = self.hot_pixel_locals[(window, rotation)]
        if ys.numel():
            item["voxel"][:, ys, xs] = 0
        return item


def main(args):
    hot_pixels = load_hot_pixels(args.hot_pixels_csv, set(args.confidence_tiers))
    print(f"Masking {len(hot_pixels)} hot-pixel locations (tiers: {args.confidence_tiers})")
    hot_pixel_locals = precompute_hot_pixel_locals(hot_pixels)

    dataset = HotPixelMaskedDataset(
        args.data_dir, args.gt_dir, "training", args.num_bins, SENSOR_SIZE,
        hot_pixel_locals=hot_pixel_locals,
    )
    print(f"Training files: {len(dataset)}")

    loader = DataLoader(
        dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False
    )

    sum_sq = 0.0
    count = 0
    for batch in loader:
        v = batch["voxel"].double()
        sum_sq += (v ** 2).sum().item()
        count += v.numel()

    rms = math.sqrt(sum_sq / count)
    print(f"RMS = {rms:.6g}  (over {count:,} elements)")

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({
            "rms": rms,
            "num_bins": args.num_bins,
            "sensor_size": list(SENSOR_SIZE),
            "hot_pixel_confidence_tiers": args.confidence_tiers,
            "num_hot_pixel_locations": len(hot_pixels),
            "hot_pixels_csv": args.hot_pixels_csv,
            "data_dir": args.data_dir,
            "gt_dir": args.gt_dir,
            "subset": "training",
            "num_training_files": len(dataset),
            "total_element_count": count,
            "sum_sq": sum_sq,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "computed_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }, f, indent=2)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Computes the one-time voxel RMS normalization constant over the training "
        "split, with known hot pixels excluded (see module docstring).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_dir", default="data/indoor_50/splits/events",
                        help="Root events dir (contains training/, validation/, test/).")
    parser.add_argument("--gt_dir", default="data/indoor_50/splits/gt",
                        help="Root GT dir (contains training/, validation/, test/).")
    parser.add_argument("--hot_pixels_csv", default="data/indoor_50/hot_pixels.csv",
                        help="Hot-pixel location table (see check_hot_pixels.py).")
    parser.add_argument("--confidence_tiers", nargs="+", default=["high", "medium"],
                        help="hot_pixels.csv confidence tiers to mask.")
    parser.add_argument("--num_bins", type=int, default=180,
                        help="Phase bins per voxel -- must match train.py's --num_bins.")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output", default="data/indoor_50/voxel_rms.json")
    args = parser.parse_args()
    main(args)
