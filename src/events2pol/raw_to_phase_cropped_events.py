"""
Converts one indoor_50 scene's raw EVT3 recording into 4 phase-tagged, spatially-cropped event
files plus their own registered GT, one pair per native-sensor crop window in CROP_WINDOWS. This is
the expensive, Metavision-SDK-dependent stage of the rotation-augmentation data-prep pipeline;
augment_phase_cropped_events.py is the cheap, pure-numpy stage that turns these 4 per-scene outputs
into the 8 final (4 rotations x 2 crops) training variants.

Must be run from .venv-metavision with openeb-5.3.0/build/utils/scripts/setup_env.sh sourced
(reads .raw via metavision_core.event_io.EventsIterator, through
eval_bias_configs.load_raw_events_in_boxes()).

Unlike raw_to_cropped_events.py (one fixed center crop, time-based, no phase/position logic at
all), this script:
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
      device-clock time, x/y crop-local 0-indexed, matching raw_to_cropped_events.py's convention
      for the events dataset itself), plus a sibling 'phase_deg' dataset (N,) float32 (each kept
      event's interpolated LP angle, already restricted to [start_angle, start_angle + 180)).
      File attributes: start_angle, window, scene, crop_box (x0, y0, w, h, native-sensor px).
    - '<window>_gt.npy': (2, H_win, W_win) float32, [DoLP, AoP_radians], AoP in [0, pi) -- same
      (2, H, W) convention as register.py's own GT .npy output.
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

# Native-sensor crop windows, (x0, y0, x1, y1), x1/y1 exclusive -- matches
# eval_bias_configs.load_raw_events_in_boxes()'s box convention. Geometry confirmed with the
# dataset owner (see docs/experiments.md and the project's plan history):
#   - cropL, cropR: 640(W) x 480(H), tiling the full sensor width, centered vertically.
#   - cropA, cropB: 480(W) x 640(H), each centered within its half of the sensor width, y-margin
#     40 px top/bottom. Swapped aspect vs. cropL/cropR, since a 90 deg rotation (applied in
#     augment_phase_cropped_events.py) will swap width<->height to reach the final 640x480.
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


def main(args):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase-tags and spatially crops one or more indoor_50 scenes into the 4 "
        "crop-window files augment_phase_cropped_events.py consumes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--events_dir",
        default="data/indoor_50/indoor_50_events",
        help="Directory of scene subdirectories (rotation.raw, positions.npy, ts_samples.npy, "
        "other_data.csv).",
    )
    parser.add_argument(
        "--gt_dir",
        default="data/indoor_50/indoor_50_gt",
        help="Directory of FLIR .h5 GT captures, one per scene.",
    )
    parser.add_argument(
        "--registration_dir",
        default="data/indoor_50/registration",
        help="Directory of per-scene registration_report.csv files, as written by "
        "check_registration.py.",
    )
    parser.add_argument(
        "--output_dir",
        default="data/indoor_50/indoor_50_phase_cropped",
        help="Directory to write per-scene phase-tagged crop-window files.",
    )
    parser.add_argument(
        "--scenes", default="*", help="Glob pattern selecting scene directory names."
    )
    args = parser.parse_args()
    main(args)
