"""
Script for recording events while sweeping across a grid of bias configurations.

For each bias configuration, events are recorded over a set number of 180 degree periods.

Besides events, raw position data and sample event timestamps are recorded for downstream
processing.

"""
from bsl_universal import instruments

import time
import argparse
import itertools
import os
import gc
import numpy as np

from events2pol.utils.record_utils import (
    START_ANGLE, record_events, record_angle_sweep, open_biased_device, save_recording_data)

# Creating a file with this name inside --output-dir pauses the sweep at the next configuration
# boundary; deleting it resumes. See wait_while_paused().
PAUSE_FILENAME = 'PAUSE'

# Files a single configuration's directory holds. Used to clear a previous interrupted attempt
# before re-recording. The .tmp_index entries are written by the Metavision SDK alongside each
# .raw when it is read back, not by this script.
CONFIG_OUTPUT_FILES = ('rotation.raw', 'static.raw', 'positions.npy', 'ts_samples.npy',
                       'other_data.csv', 'rotation.raw.tmp_index', 'static.raw.tmp_index')

# Marks a configuration that ran every step to completion. Written last in the loop body, after
# both recordings and both .npy saves, so its presence cannot precede any of them.
COMPLETION_MARKER = 'other_data.csv'

def wait_while_paused(output_dir, poll_interval=2.0):
    """
    Blocks while a file named PAUSE_FILENAME exists in output_dir. Returns immediately otherwise.

    Create that file to pause the sweep, delete it to resume.

    A file is used rather than a keypress for two reasons. The sweep spends nearly all of its time
    inside Metavision's window loop, whose existing key handler only runs during a recording, which
    is exactly when pausing is not possible. And a file works whether or not an interactive
    terminal is attached, so the sweep can still be paused when it is run over a remote session.

    Pausing takes effect between configurations, never inside one: a rotation recording must cover
    its 180 deg periods continuously while the stage turns, so there is no safe point to stop
    within a configuration. The stage is repositioned to the start angle at the beginning of every
    recording, so it does not matter where it was left standing while paused.
    """
    pause_path = os.path.join(output_dir, PAUSE_FILENAME)
    if not os.path.exists(pause_path):
        return

    print(f"Paused: '{pause_path}' exists. Delete it to resume.")
    while os.path.exists(pause_path):
        time.sleep(poll_interval)
    print("Resuming sweep.")

def config_is_complete(config_dir) -> bool:
    """
    True if config_dir holds a configuration that ran every step to completion.

    Only the completion marker is checked. It is written last, so it cannot exist unless every
    preceding step of that configuration finished.
    """
    return os.path.exists(os.path.join(config_dir, COMPLETION_MARKER))

def clear_stale_outputs(config_dir):
    """
    Deletes any outputs a previous, interrupted attempt at this configuration left behind.

    Called once the decision to record the configuration has been made, so anything already in the
    directory is known to be stale. Two failures this prevents: log_raw_data() opening an existing
    path is not guaranteed to truncate it, and a leftover positions.npy or .raw.tmp_index sitting
    beside a freshly recorded .raw would be read as though it belonged to that recording.

    Only the filenames this script writes are removed, so anything else placed in the directory is
    left alone.
    """
    for name in CONFIG_OUTPUT_FILES:
        path = os.path.join(config_dir, name)
        if os.path.exists(path):
            os.remove(path)

def main(args):
    # Device initialization
    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    num_periods = 5
    # Length of the per-configuration noise reference recording, in seconds. eval_bias_configs
    # discards the first second of it as a recording-start safeguard, so the noise rates are
    # measured over one second less than this.
    static_duration = 5.0

    # Set recording configuration
    config = {}
    config['scene_name'] = args.name
    config['start_angle'] = START_ANGLE
    config['end_angle'] = config['start_angle'] + (180.0 * num_periods)
    config['max_record_duration'] = 120.0        # Make sure this makes sense given num_periods

    # Set bias ranges
    diff_vals = [-30, -20, -10]
    # Excludes configurations that pair the two extremes (diff_off, diff_on) = (-30, -10) or
    # (-10, -30), since a 20-apart diff_off/diff_on combination is not of interest for this sweep.
    max_diff_spread = 20

    fo_min = -35
    fo_max = 35
    fo_step = 35

    hpf_min = 0
    hpf_max = 60
    hpf_step = 60

    if (fo_max - fo_min) % fo_step != 0:
        raise ValueError("FO bias range must be divisible by fo_step.")
    if (hpf_max - hpf_min) % hpf_step != 0:
        raise ValueError("HPF bias range must be divisible by hpf_step.")

    fo_range = np.arange(fo_min, fo_max + fo_step, fo_step)
    hpf_range = np.arange(hpf_min, hpf_max + hpf_step, hpf_step)

    # itertools.product rather than np.meshgrid, since diff_off/diff_on need a pairwise exclusion
    # meshgrid can't express -- filtered directly on the cross product instead of building the
    # full grid and discarding entries after.
    sweep_configs = [
        (diff_off, diff_on, fo, hpf)
        for diff_off, diff_on, fo, hpf in itertools.product(
            diff_vals, diff_vals, fo_range.tolist(), hpf_range.tolist())
        if abs(diff_off - diff_on) < max_diff_spread
    ]

    # Created here rather than only as a side effect of the first configuration's makedirs, so
    # that the PAUSE file has somewhere to go before the sweep reaches that point.
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    print(f"Sweep covers {len(sweep_configs)} bias configurations. Pause it at any time by "
          f"creating '{os.path.join(args.output_dir, PAUSE_FILENAME)}'.")

    # count = 0
    for config_index, (diff_off, diff_on, fo, hpf) in enumerate(sweep_configs, start=1):
        manual_biases = {
            "bias_diff_off": diff_off,
            "bias_diff_on": diff_on,
            "bias_fo": fo,
            "bias_hpf": hpf,
        }

        # One directory per bias configuration. eval_bias_configs.find_scene_files() expects
        # exactly one file per suffix in the directory it is given, so configurations cannot share
        # a directory. The bias values identify the directory; the files inside are named by role
        # only, since repeating the configuration in every filename adds nothing.
        config_name = f"{config['scene_name']}_off_{diff_off}_on_{diff_on}_fo_{fo}_hpf_{hpf}"
        config_dir = os.path.join(args.output_dir, config_name)
        rotation_path = os.path.join(config_dir, 'rotation.raw')
        static_path = os.path.join(config_dir, 'static.raw')

        progress = f"[{config_index}/{len(sweep_configs)}]"

        # Checked before any work for this configuration, so a pause takes effect at the earliest
        # configuration boundary after the file appears.
        wait_while_paused(args.output_dir)

        if args.resume and config_is_complete(config_dir):
            print(f"{progress} {config_name}: already recorded, skipping.")
            continue

        # A sweep is a long unattended run, so one bad configuration should cost only itself.
        try:
            os.makedirs(config_dir, exist_ok=True)
            # Past this point the configuration is being recorded, so anything already in its
            # directory belongs to an earlier interrupted attempt.
            clear_stale_outputs(config_dir)

            print(f"{progress} -- Setting manual biases: "
                f"{ {k: v for k, v in manual_biases.items() if v is not None} } --")

            # Record while rotating. A freshly opened device is used for each recording (see
            # open_biased_device()'s docstring for why), so biases are (re-)applied here rather
            # than once per configuration.
            print(f"Recording for {num_periods} periods.")
            device = open_biased_device(manual_biases)     # all biases should be integers
            positions, ts_samples = record_angle_sweep(config, stage, device, rotation_path)     # Returns lists of tuples
            del device
            gc.collect()
            print("Rotation recording complete. Recording noise reference.")

            # Record with no rotation (noise reference), again on its own freshly opened device.
            device = open_biased_device(manual_biases)
            record_events(device, static_path, static_duration)
            del device
            gc.collect()
            print("Noise reference recording complete. Saving additional data.")

            # The csv holds start_angle, num_periods, and the biases this recording used. The
            # biases are already in the directory name; they are repeated here so that a
            # configuration can be read back without parsing a path.
            other_data = {
                'start_angle': config['start_angle'],
                'num_periods': num_periods,
                **manual_biases,
            }
            save_recording_data(config_dir, positions, ts_samples, other_data)
            print("Results saved.")
        except KeyboardInterrupt:
            # Ctrl-C should end the whole sweep, not advance to the next configuration.
            raise
        except Exception as exc:
            print(f"Configuration {config_name} failed: {exc!r} --- skipping.")
            continue

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for automatic recording of bias configuration sweep",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-o', '--output-dir', default="",
        help="Directory to hold one subdirectory per bias configuration. Defaults to the working "
             "directory.")
    parser.add_argument(
        '-n', '--name', required=True,
        help="Scene name. Prefixes every configuration's directory name.")
    parser.add_argument(
        '-r', '--resume', action='store_true',
        help="Skip configurations already recorded in --output-dir, instead of recording them "
             "again. Use this to continue an interrupted sweep.")

    args = parser.parse_args()
    main(args)