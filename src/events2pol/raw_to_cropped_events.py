"""
Converts trimmed Prophesee .raw event recordings directly to center-cropped, flat V2E-schema
.hdf5 files -- the only step in the events2pol pipeline that depends on the Metavision SDK
(reads .raw via metavision_core.event_io.EventsIterator). Must be run
from .venv-metavision with openeb-5.3.0/build/utils/scripts/setup_env.sh sourced.

This replaces the old two-step manual process (convert_to_h5.sh -> metavision_file_to_hdf5,
producing a full native-resolution CD-group .hdf5, followed by register.py's own
cropping step) with a single direct .raw -> cropped .hdf5 conversion: no full-resolution
intermediate file is ever written, and no HDF5 ECF-plugin dependency is needed downstream
because the output uses plain gzip compression.

Input:
    - input_dir: Trimmed .raw files (e.g. data/orig_events/*_trimmed.raw, produced by
      an earlier version of record_sweep.py). Untrimmed originals are ignored, matching
      register.py's group_scene_variants() convention.
Output:
    - output_dir: Center-cropped .hdf5 files in the flat V2E schema (single 'events' dataset,
      shape (N,4) uint32, columns [t_us, x, y, p]), one per input file, with the same basename
      (extension swapped .raw -> .hdf5) so downstream filename-based scene grouping keeps working
      unchanged. Not readable by EventsToPolDataset (train_polarization_new.py), which expects the
      phase-tagged schema augment_phase_cropped_events.py produces instead.
"""

import argparse
import glob
import os

import h5py
import numpy as np
from metavision_core.event_io import EventsIterator

TARGET_HW = (480, 640)  # (H, W) -- matches the resolution UNet_v1_epoch_55 was trained at
                        # (hardcoded the same way in eval.py / train_polarization_new.py /
                        # register.py)


def crop_raw_to_target(input_raw_path, target_hw=TARGET_HW, delta_t=1_000_000):
    """
    Center-crops a trimmed .raw recording's (x, y) coordinates to target_hw, reading it via
    EventsIterator in delta_t-sized slices to keep memory bounded on large recordings.

    do_time_shifting=True (unlike EventsIterator call sites that need False to preserve absolute
    device-clock timestamps for host-time correlation): this function
    rebases t to 0 at the end regardless, so time-shifting sidesteps the documented "empty
    leading slices" gotcha (see CLAUDE.md) instead of having to special-case it.

    Returns (t, x, y, p) numpy arrays (t rebased to start at 0, x/y shifted to be relative to the
    crop box's top-left corner).
    """
    target_h, target_w = target_hw

    mv_iterator = EventsIterator(input_path=input_raw_path, delta_t=delta_t, do_time_shifting=True)
    native_h, native_w = mv_iterator.get_size()
    if target_h > native_h or target_w > native_w:
        raise ValueError(
            f"target_hw {target_hw} exceeds native sensor size ({native_h}, {native_w}) for "
            f"'{input_raw_path}'"
        )
    x0 = (native_w - target_w) // 2
    y0 = (native_h - target_h) // 2

    t_chunks, x_chunks, y_chunks, p_chunks = [], [], [], []
    for evs in mv_iterator:
        if len(evs) == 0:
            continue
        mask = ((evs['x'] >= x0) & (evs['x'] < x0 + target_w)
                & (evs['y'] >= y0) & (evs['y'] < y0 + target_h))
        if not np.any(mask):
            continue
        t_chunks.append(evs['t'][mask].astype(np.int64))
        x_chunks.append((evs['x'][mask].astype(np.int32) - x0).astype(np.uint16))
        y_chunks.append((evs['y'][mask].astype(np.int32) - y0).astype(np.uint16))
        p_chunks.append(evs['p'][mask].astype(np.int8))

    if not t_chunks:
        raise RuntimeError(f"No events survived cropping for '{input_raw_path}'")

    t = np.concatenate(t_chunks)
    x = np.concatenate(x_chunks)
    y = np.concatenate(y_chunks)
    p = np.concatenate(p_chunks)
    t = t - t.min()
    return t, x, y, p


def write_v2e_hdf5(t, x, y, p, output_path):
    """
    Writes events in the flat V2E-style schema: a single 'events' dataset, shape (N, 4) uint32,
    columns [t_us, x, y, p] (p in {0, 1}).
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


def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    input_paths = sorted(glob.glob(os.path.join(args.input_dir, '*_trimmed.raw')))
    if not input_paths:
        raise RuntimeError(f"No '*_trimmed.raw' files found in {args.input_dir}")

    for input_path in input_paths:
        basename = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(args.output_dir, basename + '.hdf5')
        print(f"-- Cropping '{input_path}' -> '{output_path}' --")

        t, x, y, p = crop_raw_to_target(input_path, target_hw=TARGET_HW, delta_t=args.delta_t)
        write_v2e_hdf5(t, x, y, p, output_path)
        print(f"-- Wrote {len(t)} events --")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Center-crop trimmed .raw event recordings to the training resolution and '
                    'write flat V2E-schema .hdf5 files, directly from .raw (no intermediate '
                    'full-resolution .hdf5 conversion).')
    parser.add_argument('--input_dir', required=True,
                        help='Directory of trimmed .raw event files (e.g. data/orig_events)')
    parser.add_argument('--output_dir', required=True,
                        help='Directory to write cropped .hdf5 event files (flat V2E schema)')
    parser.add_argument('--delta_t', type=int, default=1_000_000,
                        help='EventsIterator slice size in microseconds (default: 1s)')
    args = parser.parse_args()
    main(args)
