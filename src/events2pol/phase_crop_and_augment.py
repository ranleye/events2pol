"""
Two-stage phase-cropping + rotation-augmentation pipeline, run as two subcommands of this one
file (`phase-crop` then `augment`), merged from the former raw_to_phase_cropped_events.py and
augment_phase_cropped_events.py.

Deliberately NOT fused into one in-memory pass per scene: `phase-crop` is the expensive,
Metavision-SDK-dependent stage (reads rotation.raw); `augment` is the cheap, pure-numpy stage,
meant to be re-run independently (e.g. to try a different rotation/phase-shift scheme) without
re-paying the .raw read cost. Keeping them as two subcommands over an on-disk intermediate
preserves that cheap-rerun property and lets you inspect one scene's 4 phase-cropped windows
before augmenting.

SDK-separation note (load-bearing, read before touching imports): this file imports
eval_bias_configs's load_raw_events_in_boxes() lazily -- the metavision_core import inside that
function is function-local, not module-level (see eval_bias_configs.py) -- so `import
events2pol.phase_crop_and_augment` and the `augment` subcommand alone both still work with no
Metavision SDK installed, exactly as augment_phase_cropped_events.py used to on its own. Only
`phase-crop` actually touches the SDK, at call time. If eval_bias_configs.py's lazy import is ever
hardened to module level, `augment` would silently start requiring the SDK too -- there is no
longer a file boundary making that structurally impossible, now that both stages live here.

=====================================================================================
`phase-crop` (formerly raw_to_phase_cropped_events.py)
=====================================================================================
Converts one indoor_50 scene's raw EVT3 recording into 4 phase-tagged, spatially-cropped event
files plus their own registered GT, one pair per native-sensor crop window in CROP_WINDOWS.

Must be run from .venv-metavision with openeb-5.3.0/build/utils/scripts/setup_env.sh sourced
(reads .raw via metavision_core.event_io.EventsIterator, through
eval_bias_configs.load_raw_events_in_boxes()).

This stage:
    - Computes each kept event's true LP-angle phase, via eval_bias_configs.convert_positions()
      (time-syncs positions.npy/ts_samples.npy into the event camera's timestamp domain) and
      np.interp against that synced position series -- the same pattern
      eval_bias_configs.evaluate_patch() uses.
    - Explicitly drops (not just histogram-range-excludes, the way eval_bias_configs.py does)
      every event whose phase falls outside the scene's own 180 deg period of interest
      [start_angle, start_angle + 180).
    - Crops 4 distinct native-sensor windows (CROP_WINDOWS) in one streaming pass, instead of one
      center crop.
    - Reuses the scene's own already-fitted FULL-SENSOR registration (crop_height, center_x,
      center_y -- in GT pixel units, as written by check_registration.py to each scene's own
      registration_report.csv) to resample GT once onto the full 1280x720 sensor grid via
      register.apply_registration(..., target_hw=SENSOR_HW), then slices each window's own GT by
      plain numpy indexing -- no second resize is needed, since every window is an exact pixel
      sub-rectangle of that already-registered full-sensor grid.

Input (per scene):
    - events_dir/<scene>/: rotation.raw, positions.npy, ts_samples.npy, other_data.csv (as written
      by record_sweep.py)
    - gt_dir/<scene>.h5: FLIR polarization capture
    - registration_dir/<scene>/registration_report.csv: this scene's own full-sensor registration
      fit, as written by check_registration.py (one data row: scale, crop_height, center_x,
      center_y, ...)
Output (per scene, in output_dir/<scene>/):
    - '<window>.hdf5' for window in {cropL, cropR, cropA, cropB}: phase-tagged, spatially-cropped
      events. Schema: 'events' dataset (N,4) uint32 [t_us, x, y, p] (t_us left as absolute
      device-clock time, x/y crop-local 0-indexed), plus a sibling 'phase_deg' dataset (N,)
      float32 (each kept event's interpolated LP angle, already restricted to
      [start_angle, start_angle + 180)). File attributes: start_angle, window, scene, crop_box
      (x0, y0, w, h, native-sensor px).
    - '<window>_gt.npy': (2, H_win, W_win) float32, [DoLP, AoP_radians], AoP in [0, pi) -- same
      (2, H, W) convention as register.py's own GT .npy output.

=====================================================================================
`augment` (formerly augment_phase_cropped_events.py)
=====================================================================================
Turns each scene's 4 phase-tagged crop-window files (the `phase-crop` subcommand's output) into
the 8 final rotation-augmented training variants (4 windows x 2 rotations each). Pure numpy -- no
Metavision SDK or torch import (see SDK-separation note above), so this subcommand runs in any
Python environment.

The idea: preserve the physical relationship between measured AoP and the geometry of the
reflecting medium under a rotation augmentation. Rotating a captured scene by theta degrees
rotates its true AoP field by theta as well (mod pi, since AoP is periodic in pi); GT DoLP is
unchanged (a scalar field, only its pixel positions move). Each of the 4 crop windows' content is
rotated two ways:
    - cropL, cropR (640(W)x480(H), no aspect change under rotation): 'rot0' (identity) and
      'rot180' (k=2). A 180 deg rotation is congruent to 0 mod pi, so neither the GT AoP values
      nor the event phase values are shifted -- only pixel positions move.
    - cropA, cropB (480(W)x640(H) pre-rotation, aspect swaps under +/-90 deg to reach the final
      640x480): 'rotp90' (k=1, CCW) and 'rotn90' (k=-1, CW). Both directions give the same AoP/
      phase shift, +pi/2 (90 deg), since +90 and -90 are congruent mod 180 -- only the spatial
      rotation direction (and therefore the resulting pixel content) differs between them.

The "roll the bins" augmentation (rolling a phase-voxel's bin axis by num_bins/2 to simulate a
pi/2 AoP shift) is implemented here as an equivalent, cheaper per-event operation: adding a
constant to every event's phase_deg before voxelization. build_phase_voxel()'s circular wraparound
kernel (utils/phase_voxel.py) makes a constant phase shift exactly equivalent to building the
un-shifted voxel and then rolling it along its bin axis, so this subcommand never has to build a
voxel at all -- it only ever touches the flat per-event representation, deferring num_bins to
train time.

Input:
    - input_dir/<scene>/: '<window>.hdf5' + '<window>_gt.npy' for window in
      {cropL, cropR, cropA, cropB}, as written by the `phase-crop` subcommand
Output (flat, one pair of files per (scene, window, rotation) -- 8 per scene):
    - events_out_dir/'<scene>_<window>_<rotation>.hdf5': same schema as the input window file,
      but with events rotated into the final frame, t_us rebased to 0, and phase_deg shifted.
      Additional attrs: phase_shift_deg, rotation, source_window.
    - gt_out_dir/'<scene>_<window>_<rotation>.npy': (2, 480, 640) float32, [DoLP, AoP_radians],
      every one of the 8 variants landing at the same (480, 640) target resolution.

Naming is deliberately flat and never ends in '_trimmed.hdf5': register.py's old, now-removed
group_scene_variants() convention treated any '_trimmed.hdf5' file as a bias-setting variant
sharing one GT file with its siblings, which would be wrong here -- every one of these 8 variants
has its OWN, distinct GT, not a shared one. Avoiding that suffix makes EventsToPolDataset's
(train.py) flat-layout discovery (scene_name = os.path.splitext(basename)[0]) give each variant
its own unique scene_name, 1:1 with its own GT file.
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np

from events2pol.eval_bias_configs import (
    convert_positions,
    find_config_dirs,
    load_raw_events_in_boxes,
    load_scene_metadata,
)
from events2pol.register import apply_registration, load_and_average_gt
from events2pol.register_sweep import SENSOR_HW

# ---------------------------------------------------------------------------
# phase-crop
# ---------------------------------------------------------------------------

# Native-sensor crop windows, (x0, y0, x1, y1), x1/y1 exclusive -- matches
# eval_bias_configs.load_raw_events_in_boxes()'s box convention. Geometry confirmed with the
# dataset owner (see docs/experiments.md and the project's plan history):
#   - cropL, cropR: 640(W) x 480(H), tiling the full sensor width, centered vertically.
#   - cropA, cropB: 480(W) x 640(H), each centered within its half of the sensor width, y-margin
#     40 px top/bottom. Swapped aspect vs. cropL/cropR, since a 90 deg rotation (applied in the
#     `augment` subcommand) will swap width<->height to reach the final 640x480.
CROP_WINDOWS = {
    "cropL": (0, 120, 640, 600),
    "cropR": (640, 120, 1280, 600),
    "cropA": (80, 40, 560, 680),
    "cropB": (720, 40, 1200, 680),
}


def load_scene_registration(registration_csv_path) -> dict:
    """
    Reads a scene's own full-sensor registration fit, as written by check_registration.py to its
    registration_report.csv. Each such file holds exactly one data row.

    Returns:
        Dict with crop_height, center_x, center_y (float, GT pixel units, full 1280x720 sensor
        frame -- the convention register_sweep.sensor_mapping() and register.apply_registration()
        with target_hw=SENSOR_HW expect).

    Raises:
        ValueError if the file has no data rows.
    """
    with open(registration_csv_path, mode="r", encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file), None)
    if row is None:
        raise ValueError(f"{registration_csv_path} contains no data rows.")
    return {
        "crop_height": float(row["crop_height"]),
        "center_x": float(row["center_x"]),
        "center_y": float(row["center_y"]),
    }


def write_phase_hdf5(t_us, x, y, p, phase_deg, start_angle, window, scene, crop_box, output_path):
    """
    Writes one crop window's phase-tagged events. See module docstring for the exact schema.
    """
    events = np.stack(
        [
            t_us.astype(np.uint32),
            x.astype(np.uint32),
            y.astype(np.uint32),
            p.astype(np.uint32),
        ],
        axis=1,
    )
    with h5py.File(output_path, "w") as file:
        file.create_dataset("events", data=events, compression="gzip", compression_opts=4)
        file.create_dataset(
            "phase_deg",
            data=phase_deg.astype(np.float32),
            compression="gzip",
            compression_opts=4,
        )
        file.attrs["start_angle"] = float(start_angle)
        file.attrs["window"] = window
        file.attrs["scene"] = scene
        file.attrs["crop_box"] = np.array(crop_box, dtype=np.int64)


def crop_and_phase_tag_scene(scene_dir, registration_csv_path, gt_h5_path, output_dir):
    """
    Converts one indoor_50 scene into 4 phase-tagged, cropped event files + 4 registered GT
    arrays, one pair per CROP_WINDOWS entry. See module docstring for the exact steps.

    Args:
        -   scene_dir: e.g. 'data/indoor_50/indoor_50_events/scene_I4' (rotation.raw,
            positions.npy, ts_samples.npy, other_data.csv)
        -   registration_csv_path: that scene's own registration_report.csv
        -   gt_h5_path: that scene's own FLIR .h5 capture
        -   output_dir: e.g. 'data/indoor_50/indoor_50_phase_cropped/scene_I4' -- 4 *.hdf5 + 4
            *_gt.npy files are written here

    Returns:
        None (writes files; prints per-window event counts).
    """
    scene_dir = Path(scene_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_scene_metadata(scene_dir / "other_data.csv")
    start_angle = metadata["start_angle"]

    positions = np.load(scene_dir / "positions.npy")
    ts_samples = np.load(scene_dir / "ts_samples.npy")

    # One streaming pass over rotation.raw covers all 4 windows at once; t_first/t_last describe
    # the whole recording (needed for convert_positions()'s EVT3 wrap recovery), not just the
    # events kept by the boxes.
    boxes = list(CROP_WINDOWS.values())
    events, info = load_raw_events_in_boxes(scene_dir / "rotation.raw", boxes)

    positions_arr = convert_positions(positions, ts_samples, (info["t_first"], info["t_last"]))
    phases = np.interp(events["t"], positions_arr[:, 0], positions_arr[:, 1])

    # Explicitly drop (not just histogram-range-exclude) events outside the period of interest.
    keep = (phases >= start_angle) & (phases < start_angle + 180.0)
    events = events[keep]
    phases = phases[keep]

    reg = load_scene_registration(registration_csv_path)
    gt_dolp_full, gt_aop_full, _ = load_and_average_gt(gt_h5_path)
    gt_dolp_sensor, gt_aop_sensor = apply_registration(
        gt_dolp_full,
        gt_aop_full,
        reg["crop_height"],
        reg["center_x"],
        reg["center_y"],
        target_hw=SENSOR_HW,
    )

    for window, (x0, y0, x1, y1) in CROP_WINDOWS.items():
        in_window = (
            (events["x"] >= x0)
            & (events["x"] < x1)
            & (events["y"] >= y0)
            & (events["y"] < y1)
        )
        win_events = events[in_window]
        win_phases = phases[in_window]

        t_us = win_events["t"].astype(np.uint32)
        x = (win_events["x"].astype(np.int64) - x0).astype(np.uint32)
        y = (win_events["y"].astype(np.int64) - y0).astype(np.uint32)
        p = win_events["p"].astype(np.uint32)

        write_phase_hdf5(
            t_us,
            x,
            y,
            p,
            win_phases,
            start_angle,
            window,
            scene_dir.name,
            (x0, y0, x1 - x0, y1 - y0),
            output_dir / f"{window}.hdf5",
        )

        gt_window = np.stack(
            [gt_dolp_sensor[y0:y1, x0:x1], gt_aop_sensor[y0:y1, x0:x1]], axis=0
        ).astype(np.float32)
        np.save(output_dir / f"{window}_gt.npy", gt_window)

        print(f"    {window}: {len(win_events)} events, GT shape {gt_window.shape[1:]}")


def main_phase_crop(args):
    scene_dirs = find_config_dirs(args.events_dir, args.scenes)
    if not scene_dirs:
        raise RuntimeError(f"No scene directories matching '{args.scenes}' in {args.events_dir}")
    print(f"{len(scene_dirs)} scene(s) to process.")

    output_root = Path(args.output_dir)
    gt_root = Path(args.gt_dir)
    registration_root = Path(args.registration_dir)

    for i, scene_dir in enumerate(scene_dirs, start=1):
        scene_name = scene_dir.name
        print(f"[{i}/{len(scene_dirs)}] {scene_name}")

        gt_path = gt_root / f"{scene_name}.h5"
        registration_csv = registration_root / scene_name / "registration_report.csv"
        if not gt_path.is_file():
            print(f"    SKIP: no GT file '{gt_path}'")
            continue
        if not registration_csv.is_file():
            print(f"    SKIP: no registration '{registration_csv}'")
            continue

        try:
            crop_and_phase_tag_scene(
                scene_dir, registration_csv, gt_path, output_root / scene_name
            )
        except Exception as exc:
            print(f"    ERROR: {exc!r}")


# ---------------------------------------------------------------------------
# augment
# ---------------------------------------------------------------------------

# Source window -> {variant_name: (delta_deg, rot90_k)}. rot90_k is the np.rot90() argument
# applied identically to the GT array, and used to derive the event (x, y) remap
# (rotate_events_xy()).
ROTATION_VARIANTS = {
    "cropL": {"rot0": (0.0, 0), "rot180": (0.0, 2)},
    "cropR": {"rot0": (0.0, 0), "rot180": (0.0, 2)},
    "cropA": {"rotp90": (90.0, 1), "rotn90": (90.0, -1)},
    "cropB": {"rotp90": (90.0, 1), "rotn90": (90.0, -1)},
}


def rotate_events_xy(x, y, width, height, k):
    """
    Remaps crop-local event (x, y) under the same transform np.rot90(array, k) applies to a
    (height, width) array, so events and the GT array stay pixel-registered after rotation.

    Args:
        -   x, y: (N,) int arrays, 0-indexed, 0 <= x < width, 0 <= y < height (pre-rotation frame)
        -   width, height: pre-rotation crop shape
        -   k: rotation count, one of 0 (identity), 1 (90 deg CCW), -1 (90 deg CW), 2 (180 deg)

    Returns:
        (x_rot, y_rot), in the post-rotation frame. For k in {1, -1}, the post-rotation frame has
        shape (width, height) swapped from the input's (height, width); for k in {0, 2}, shape is
        unchanged.
    """
    if k == 0:
        return x, y
    if k == 1:
        return y, (width - 1) - x
    if k == -1:
        return (height - 1) - y, x
    if k == 2:
        return (width - 1) - x, (height - 1) - y
    raise ValueError(f"Unsupported rotation k={k} (expected one of 0, 1, -1, 2).")


def augment_window(
    window_hdf5_path, window_gt_npy_path, variant_name, delta_deg, k, events_out_path, gt_out_path
):
    """
    Produces one final rotated/phase-shifted variant from one of the `phase-crop` subcommand's
    per-window outputs.

    Rotates event (x, y) via rotate_events_xy(), rotates GT DoLP/AoP via np.rot90(..., k) directly
    on the raw radians array (safe without register.apply_registration()'s sin/cos trick: a
    rot90 only permutes already-sampled pixels, it never interpolates across the 0/pi wrap the way
    a resize would), adds delta_deg (mod pi, in radians) to AoP, adds delta_deg (degrees) to every
    event's phase_deg (no re-wrapping needed -- see utils/phase_voxel.build_phase_voxel()'s
    docstring), and rebases t_us to start at 0.

    Args:
        -   window_hdf5_path, window_gt_npy_path: one of the `phase-crop` subcommand's outputs
        -   variant_name: e.g. 'rot0', 'rot180', 'rotp90', 'rotn90'
        -   delta_deg: 0.0 or 90.0 -- additive phase/AoP shift for this variant
        -   k: np.rot90 argument for this variant
        -   events_out_path, gt_out_path: final flat-layout destinations

    Returns:
        None (writes the two output files).
    """
    with h5py.File(window_hdf5_path, "r") as file:
        events = file["events"][:]
        phase_deg = file["phase_deg"][:]
        start_angle = float(file.attrs["start_angle"])
        window = str(file.attrs["window"])
        crop_box = tuple(int(v) for v in file.attrs["crop_box"])

    t_us = events[:, 0].astype(np.int64)
    x = events[:, 1].astype(np.int64)
    y = events[:, 2].astype(np.int64)
    p = events[:, 3].astype(np.uint32)

    _, _, width, height = crop_box  # pre-rotation crop shape, as written by phase-crop

    x_rot, y_rot = rotate_events_xy(x, y, width, height, k)
    phase_deg_rot = (phase_deg + delta_deg).astype(np.float32)
    t_us = t_us - t_us.min()

    events_out = np.stack(
        [t_us.astype(np.uint32), x_rot.astype(np.uint32), y_rot.astype(np.uint32), p], axis=1
    )
    with h5py.File(events_out_path, "w") as file:
        file.create_dataset("events", data=events_out, compression="gzip", compression_opts=4)
        file.create_dataset(
            "phase_deg", data=phase_deg_rot, compression="gzip", compression_opts=4
        )
        file.attrs["start_angle"] = start_angle
        file.attrs["phase_shift_deg"] = float(delta_deg)
        file.attrs["rotation"] = variant_name
        file.attrs["source_window"] = window

    gt = np.load(window_gt_npy_path)  # (2, H_win, W_win) [DoLP, AoP_rad]
    dolp_rot = np.rot90(gt[0], k).astype(np.float32)
    aop_rot = np.rot90(gt[1], k)
    aop_final = np.mod(aop_rot + np.deg2rad(delta_deg), np.pi).astype(np.float32)
    np.save(gt_out_path, np.stack([dolp_rot, aop_final], axis=0))


def main_augment(args):
    input_root = Path(args.input_dir)
    events_out_root = Path(args.events_out_dir)
    gt_out_root = Path(args.gt_out_dir)
    events_out_root.mkdir(parents=True, exist_ok=True)
    gt_out_root.mkdir(parents=True, exist_ok=True)

    scene_dirs = sorted(d for d in input_root.glob(args.scenes) if d.is_dir())
    if not scene_dirs:
        raise RuntimeError(f"No scene directories matching '{args.scenes}' in {input_root}")
    print(f"{len(scene_dirs)} scene(s) to augment.")

    for i, scene_dir in enumerate(scene_dirs, start=1):
        scene_name = scene_dir.name
        written = 0
        for window, variants in ROTATION_VARIANTS.items():
            window_hdf5 = scene_dir / f"{window}.hdf5"
            window_gt = scene_dir / f"{window}_gt.npy"
            if not window_hdf5.is_file() or not window_gt.is_file():
                print(f"[{i}/{len(scene_dirs)}] {scene_name}: SKIP, missing {window} files")
                continue
            for variant_name, (delta_deg, k) in variants.items():
                events_out = events_out_root / f"{scene_name}_{window}_{variant_name}.hdf5"
                gt_out = gt_out_root / f"{scene_name}_{window}_{variant_name}.npy"
                augment_window(
                    window_hdf5, window_gt, variant_name, delta_deg, k, events_out, gt_out
                )
                written += 1
        print(f"[{i}/{len(scene_dirs)}] {scene_name}: wrote {written} variant(s)")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase-cropping + rotation-augmentation data-prep pipeline (two subcommands, "
        "run in order: phase-crop then augment).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)

    p_crop = subparsers.add_parser(
        "phase-crop",
        help="Phase-tags and spatially crops one or more scenes into 4 crop-window files each.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_crop.add_argument(
        "--events_dir",
        default="data/indoor_50/indoor_50_events",
        help="Directory of scene subdirectories (rotation.raw, positions.npy, ts_samples.npy, "
        "other_data.csv).",
    )
    p_crop.add_argument(
        "--gt_dir",
        default="data/indoor_50/indoor_50_gt",
        help="Directory of FLIR .h5 GT captures, one per scene.",
    )
    p_crop.add_argument(
        "--registration_dir",
        default="data/indoor_50/registration",
        help="Directory of per-scene registration_report.csv files, as written by "
        "check_registration.py.",
    )
    p_crop.add_argument(
        "--output_dir",
        default="data/indoor_50/indoor_50_phase_cropped",
        help="Directory to write per-scene phase-tagged crop-window files.",
    )
    p_crop.add_argument(
        "--scenes", default="*", help="Glob pattern selecting scene directory names."
    )

    p_aug = subparsers.add_parser(
        "augment",
        help="Produces the 8 rotation-augmented training variants per scene from the "
        "phase-crop subcommand's 4 per-scene crop-window outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p_aug.add_argument(
        "--input_dir",
        default="data/indoor_50/indoor_50_phase_cropped",
        help="Directory of per-scene crop-window files, as written by the phase-crop subcommand.",
    )
    p_aug.add_argument(
        "--events_out_dir",
        default="data/indoor_50/indoor_50_events_aug",
        help="Directory to write the final, flat event .hdf5 files.",
    )
    p_aug.add_argument(
        "--gt_out_dir",
        default="data/indoor_50/indoor_50_gt_aug",
        help="Directory to write the final, flat GT .npy files.",
    )
    p_aug.add_argument(
        "--scenes", default="*", help="Glob pattern selecting scene directory names."
    )

    args = parser.parse_args()
    if args.stage == "phase-crop":
        main_phase_crop(args)
    else:
        main_augment(args)
