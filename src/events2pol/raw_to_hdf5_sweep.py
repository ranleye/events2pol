"""
Converts a bias sweep's rotation.raw/static.raw recordings (as written by sweep_bias_configs.py,
one pair per bias-configuration subdirectory) directly to flat V2E-schema .hdf5 files --
eval_bias_configs.py's input format. Unlike raw_to_cropped_events.py, this performs no spatial
crop and no timestamp rebasing: eval_bias_configs.py's patch origins are in full-sensor
coordinates, and its convert_positions() recovers the EVT3 wrap count by comparing event
timestamps against ts_samples.npy, which only works in the same do_time_shifting=False domain the
live recording used (see "EVK4 Notes" in docs/src_overview.md). This script and
eval_bias_configs.py share no code with raw_to_cropped_events.py or register.py.

Must be run from .venv-metavision with openeb-5.3.0/build/utils/scripts/setup_env.sh sourced
(reads .raw via metavision_core.event_io.EventsIterator, same as record_sweep.py and
raw_to_cropped_events.py).

Input:
    - input_dir: A bias sweep's output directory (sweep_bias_configs.py's --output-dir), or a
      single bias-configuration subdirectory. Every 'rotation.raw' and 'static.raw' found
      anywhere under it (searched recursively) is converted.
Output:
    - Written alongside each source .raw as '<rotation|static>.hdf5' in the same directory, which
      is where eval_bias_configs.py's find_scene_files() looks for them. --delete-raw removes the
      source .raw (and its '.raw.tmp_index', if present) once its .hdf5 has been written and
      verified, to reclaim the disk a bias sweep's full-resolution recordings use.
"""

import argparse
import glob
import os

import h5py
import numpy as np
from metavision_core.event_io import EventsIterator


# Row count each h5py dataset chunk covers. Also caps how many events raw_to_full_hdf5() ever
# holds in memory at once (one delta_t slice, further sub-divided by this if a slice is larger).
HDF5_CHUNK_ROWS = 1 << 20  # ~1M events, 16 MiB uncompressed per chunk

def raw_to_full_hdf5(input_raw_path, output_path, delta_t=1_000_000):
    """
    Converts one .raw recording to a full-sensor-resolution, flat V2E-schema .hdf5 file.

    Reads via EventsIterator in delta_t-sized slices and writes each slice straight into a
    resizable hdf5 dataset, rather than accumulating slices and concatenating them into one array
    afterward (what an earlier version of this function did, and what eval_bias_configs.py's own
    convert_raw_events() did before this script existed). That accumulate-then-concatenate
    approach holds several full-size copies of the recording in memory at once -- the growing
    chunk lists, then each field's concatenated array, then the final stacked array, none of them
    freed before the next is built -- which is fine for a cropped recording (a few hundred MB) but
    not for a full-sensor one: a ~1.5 billion event recording pushed peak memory well past 32 GB
    and was killed by the OS. Writing incrementally bounds peak memory to one delta_t slice
    (further sub-divided by HDF5_CHUNK_ROWS if a slice is larger than that), independent of the
    recording's total size.

    do_time_shifting=False (unlike raw_to_cropped_events.py, which uses True because it rebases t
    to 0 regardless): preserving this domain is what lets eval_bias_configs.py treat a converted
    .hdf5 exactly like the .raw it replaces -- see the module docstring.

    Returns the number of events written. Raises RuntimeError, and removes the (empty) output
    file, if the recording holds no events.
    """
    mv_iterator = EventsIterator(input_path=input_raw_path, delta_t=delta_t,
                                 do_time_shifting=False)

    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    count = 0
    with h5py.File(output_path, 'w') as f:
        dset = f.create_dataset('events', shape=(0, 4), maxshape=(None, 4), dtype=np.uint32,
                                chunks=(HDF5_CHUNK_ROWS, 4), compression='gzip',
                                compression_opts=4)
        for evs in mv_iterator:
            n = len(evs)
            if n == 0:
                continue
            chunk = np.empty((n, 4), dtype=np.uint32)
            chunk[:, 0] = evs['t']
            chunk[:, 1] = evs['x']
            chunk[:, 2] = evs['y']
            chunk[:, 3] = evs['p']
            dset.resize(count + n, axis=0)
            dset[count:count + n] = chunk
            count += n

    if count == 0:
        os.remove(output_path)
        raise RuntimeError(f"No events read from '{input_raw_path}'")

    return count


def verify_hdf5(output_path, expected_count) -> bool:
    """
    Re-opens a just-written .hdf5 and checks its event count, before the caller deletes the
    source .raw it was converted from. Cheap relative to a full byte-for-byte comparison, and
    catches the failure modes that matter here: a truncated write or an empty file.
    """
    with h5py.File(output_path, 'r') as f:
        return f['events'].shape[0] == expected_count


def convert_one(input_raw_path, delta_t, delete_raw, overwrite):
    output_path = os.path.splitext(input_raw_path)[0] + '.hdf5'

    if os.path.exists(output_path) and not overwrite:
        print(f"-- Skipping '{input_raw_path}': '{output_path}' already exists --")
        return

    print(f"-- Converting '{input_raw_path}' -> '{output_path}' --")
    count = raw_to_full_hdf5(input_raw_path, output_path, delta_t=delta_t)
    print(f"-- Wrote {count} events --")

    if delete_raw:
        if not verify_hdf5(output_path, count):
            raise RuntimeError(
                f"'{output_path}' failed verification after writing -- not deleting "
                f"'{input_raw_path}'.")
        os.remove(input_raw_path)
        tmp_index = input_raw_path + '.tmp_index'
        if os.path.exists(tmp_index):
            os.remove(tmp_index)
        print(f"-- Deleted '{input_raw_path}' --")


def main(args):
    raw_paths = sorted(
        glob.glob(os.path.join(args.input_dir, '**', 'rotation.raw'), recursive=True)
        + glob.glob(os.path.join(args.input_dir, '**', 'static.raw'), recursive=True)
    )
    if not raw_paths:
        raise RuntimeError(f"No 'rotation.raw' or 'static.raw' files found under {args.input_dir}")

    print(f"Found {len(raw_paths)} file(s) to convert.")

    for input_raw_path in raw_paths:
        # A sweep can hold dozens of configurations; one bad recording should cost only itself.
        try:
            convert_one(input_raw_path, args.delta_t, args.delete_raw, args.overwrite)
        except Exception as exc:
            print(f"'{input_raw_path}' failed: {exc!r} -- skipping.")
            continue


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Convert a bias sweep's rotation.raw/static.raw recordings to full-sensor, "
                    "flat V2E-schema .hdf5 files, with no crop and no timestamp rebasing "
                    "(eval_bias_configs.py's input format).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-i', '--input-dir', required=True,
        help="A bias sweep's output directory, or a single bias-configuration subdirectory. "
             "Searched recursively for rotation.raw/static.raw.")
    parser.add_argument(
        '--delta_t', type=int, default=1_000_000,
        help='EventsIterator slice size in microseconds (default: 1s).')
    parser.add_argument(
        '--delete-raw', action='store_true',
        help='Delete each source .raw (and its .raw.tmp_index) once its .hdf5 has been written '
             'and verified. Off by default.')
    parser.add_argument(
        '--overwrite', action='store_true',
        help="Re-convert and overwrite a .hdf5 that already exists next to its source .raw. Off "
             "by default, so an interrupted run over a large sweep can be restarted without "
             "redoing completed conversions.")

    args = parser.parse_args()
    main(args)
