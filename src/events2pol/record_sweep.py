"""
Script for recording events while the polarizer rotates through a single 180 degree period.

The recording uses one fixed bias configuration (BIASES) and the same start angle as
sweep_bias_configs.py. Outputs go to their own directory, ORIG_EVENTS_ROOT/<name>, with the same
layout as one sweep_bias_configs.py configuration directory minus static.raw: rotation.raw,
positions.npy, ts_samples.npy, and other_data.csv.

Note: Ensure that EVS focus is calibrated before running.
"""
from bsl_universal import instruments

import argparse
import gc
import os

from events2pol.utils.record_utils import (
    START_ANGLE, record_angle_sweep, open_biased_device, save_recording_data)

# Recordings are kept on the external HDD, one directory per recording.
ORIG_EVENTS_ROOT = "I:/events2pol_data/orig_events"

# Top-ranked configuration of the scene_b3 bias screening (E6 in docs/experiments.md).
BIASES = {
    "bias_diff_off": -10,
    "bias_diff_on": -10,
    "bias_fo": -35,
    "bias_hpf": 0,
}

# Safety timeout for the recording, in seconds. One padded period (200 deg) takes about 10 s, and
# the recording normally stops as soon as the stage does.
MAX_RECORD_DURATION = 30.0

def main(args):
    # Checked before any hardware is touched, so a missing HDD or a name collision fails at once.
    if not os.path.isdir(ORIG_EVENTS_ROOT):
        raise FileNotFoundError(f"'{ORIG_EVENTS_ROOT}' not found. Is the HDD connected?")
    recording_dir = os.path.join(ORIG_EVENTS_ROOT, args.name)
    if os.path.exists(recording_dir):
        raise FileExistsError(f"'{recording_dir}' already exists. Choose another name.")
    os.makedirs(recording_dir)

    # record_angle_sweep() pads [start_angle, end_angle] by 10 deg on both sides.
    config = {
        'start_angle': START_ANGLE,
        'end_angle': START_ANGLE + 180.0,
        'max_record_duration': MAX_RECORD_DURATION,
    }

    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    print(f"-- Recording one period to {recording_dir} with biases {BIASES} --")
    device = open_biased_device(BIASES)
    positions, ts_samples = record_angle_sweep(
        config, stage, device, os.path.join(recording_dir, 'rotation.raw'))
    del device
    gc.collect()

    other_data = {
        'start_angle': START_ANGLE,
        'num_periods': 1,
        **BIASES,
    }
    save_recording_data(recording_dir, positions, ts_samples, other_data)
    print("-- Recording complete --")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Records events over one polarizer period.",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-n', '--name', required=True,
        help=f"Scene name. The recording is saved to {ORIG_EVENTS_ROOT}/<name>.")

    args = parser.parse_args()
    main(args)
