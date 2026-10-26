"""
Turns each scene's 4 phase-tagged crop-window files (raw_to_phase_cropped_events.py's output)
into the 8 final rotation-augmented training variants (4 windows x 2 rotations each). Pure numpy
-- no Metavision SDK or torch import, so this runs in any Python environment.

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
un-shifted voxel and then rolling it along its bin axis, so this script never has to build a
voxel at all -- it only ever touches the flat per-event representation, deferring num_bins to
train time.

Input:
    - input_dir/<scene>/: '<window>.hdf5' + '<window>_gt.npy' for window in
      {cropL, cropR, cropA, cropB}, as written by raw_to_phase_cropped_events.py
Output (flat, one pair of files per (scene, window, rotation) -- 8 per scene):
    - events_out_dir/'<scene>_<window>_<rotation>.hdf5': same schema as the input window file
      (see raw_to_phase_cropped_events.py), but with events rotated into the final frame, t_us
      rebased to 0, and phase_deg shifted. Additional attrs: phase_shift_deg, rotation,
      source_window.
    - gt_out_dir/'<scene>_<window>_<rotation>.npy': (2, 480, 640) float32, [DoLP, AoP_radians],
      every one of the 8 variants landing at the same (480, 640) target resolution.

Naming is deliberately flat and never ends in '_trimmed.hdf5': register.py's and the old,
now-removed time-based dataset's _SCENE_VARIANT_RE convention treated any '_trimmed.hdf5' file as
a bias-setting variant sharing one GT file with its siblings, which would be wrong here -- every
one of these 8 variants has its OWN, distinct GT, not a shared one. Avoiding that suffix makes
EventsToPolDataset's (train_polarization_new.py) flat-layout discovery
(scene_name = os.path.splitext(basename)[0]) give each variant its own unique scene_name, 1:1 with
its own GT file.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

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
    Produces one final rotated/phase-shifted variant from one of raw_to_phase_cropped_events.py's
    per-window outputs.

    Rotates event (x, y) via rotate_events_xy(), rotates GT DoLP/AoP via np.rot90(..., k) directly
    on the raw radians array (safe without register.apply_registration()'s sin/cos trick: a
    rot90 only permutes already-sampled pixels, it never interpolates across the 0/pi wrap the way
    a resize would), adds delta_deg (mod pi, in radians) to AoP, adds delta_deg (degrees) to every
    event's phase_deg (no re-wrapping needed -- see utils/phase_voxel.build_phase_voxel()'s
    docstring), and rebases t_us to start at 0.

    Args:
        -   window_hdf5_path, window_gt_npy_path: one of raw_to_phase_cropped_events.py's outputs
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

    _, _, width, height = crop_box  # pre-rotation crop shape, as written by stage (a)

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


def main(args):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Produces the 8 rotation-augmented training variants per scene from "
        "raw_to_phase_cropped_events.py's 4 per-scene crop-window outputs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_dir",
        default="data/indoor_50/indoor_50_phase_cropped",
        help="Directory of per-scene crop-window files, as written by "
        "raw_to_phase_cropped_events.py.",
    )
    parser.add_argument(
        "--events_out_dir",
        default="data/indoor_50/indoor_50_events_aug",
        help="Directory to write the final, flat event .hdf5 files.",
    )
    parser.add_argument(
        "--gt_out_dir",
        default="data/indoor_50/indoor_50_gt_aug",
        help="Directory to write the final, flat GT .npy files.",
    )
    parser.add_argument(
        "--scenes", default="*", help="Glob pattern selecting scene directory names."
    )
    args = parser.parse_args()
    main(args)
