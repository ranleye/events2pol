"""
Script for recording events while sweeping across a grid of bias configurations.

For each bias configuration, events are recorded over a set number of 180 degree periods.

Besides events, raw position data and sample event timestamps are recorded for downstream
processing.

"""
from metavision_core.event_io.raw_reader import initiate_device
from metavision_core.event_io import EventsIterator
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIKeyEvent
from bsl_universal import instruments

import time
import threading
import argparse
import itertools
import os
import gc
import numpy as np
import pandas as pd

# Creating a file with this name inside --output-dir pauses the sweep at the next configuration
# boundary; deleting it resumes. See wait_while_paused().
PAUSE_FILENAME = 'PAUSE'

# LP angle (deg) at the start of the first recorded period. Does not have to be exact:
# record_angle_sweep() pads the range by 10 deg on both sides. Also used by record_sweep.py.
START_ANGLE = 51.15

# Files a single configuration's directory holds. Used to clear a previous interrupted attempt
# before re-recording. The .tmp_index entries are written by the Metavision SDK alongside each
# .raw when it is read back, not by this script.
CONFIG_OUTPUT_FILES = ('rotation.raw', 'static.raw', 'positions.npy', 'ts_samples.npy',
                       'other_data.csv', 'rotation.raw.tmp_index', 'static.raw.tmp_index')

# Marks a configuration that ran every step to completion. Written last in the loop body, after
# both recordings and both .npy saves, so its presence cannot precede any of them.
COMPLETION_MARKER = 'other_data.csv'

def record_events(device, log_path, max_duration, ts_samples=None, recording_started=None, stopped_moving=None):
    """
    ts_samples: list to which (host_time, last_event_ts_us) pairs are appended throughout the
    recording. Used afterwards to correlate wall-clock time (from monitor_motion) to the event
    camera's own timestamp domain. Only read by the caller after this thread has been joined.
    """
    try:
        if device.get_i_events_stream():
            print(f'Recording to {log_path}')
            device.get_i_events_stream().log_raw_data(log_path)

        # Events iterator on Device
        mv_iterator = EventsIterator.from_device(device=device)
        height, width = mv_iterator.get_size()  # Camera Geometry

        # Window - Graphical User Interface
        with MTWindow(title="Metavision Events Viewer", width=width, height=height,
                    mode=BaseWindow.RenderMode.BGR) as window:
            def keyboard_cb(key, scancode, action, mods):
                if key == UIKeyEvent.KEY_ESCAPE or key == UIKeyEvent.KEY_Q:
                    window.set_close_flag()

            window.set_keyboard_callback(keyboard_cb)

            # Event Frame Generator
            event_frame_gen = PeriodicFrameGenerationAlgorithm(sensor_width=width, sensor_height=height, fps=25,
                                                            palette=ColorPalette.Dark)

            def on_cd_frame_cb(ts, cd_frame):
                window.show_async(cd_frame)

            event_frame_gen.set_output_callback(on_cd_frame_cb)

            start_time = time.time()

            if recording_started is not None:
                recording_started.set()

            # Process events
            for evs in mv_iterator:
                # Dispatch system events to the window
                EventLoop.poll_and_dispatch()
                event_frame_gen.process_events(evs)

                if ts_samples is not None and len(evs) > 0:
                    ts_samples.append((time.time(), evs['t'][-1]))

                reached_timeout = (time.time() - start_time) > max_duration
                if (stopped_moving is not None and stopped_moving.is_set()) or window.should_close() or reached_timeout:
                    if stopped_moving is not None:
                        stopped_moving.set()
                    if reached_timeout:
                        print("Recording time reached max_duration --- Stopping recording.")
                    # Stop the recording
                    device.get_i_events_stream().stop_log_raw_data()
                    break
    finally:
        # Regardless of whether exception occurred, set event so that angle_sweep resumes
        if recording_started is not None:
            recording_started.set()
        if stopped_moving is not None:
            stopped_moving.set()

def angle_sweep(stage, dest_angle, recording_started):
    """
    Assumes stage has already been homed and is positioned at correct starting angle.

    Input:
        dest_angle - Destination angle (in deg)
    """
    # Begin moving after recording started
    recording_started.wait()
    stage.set_angle(dest_angle)
    return

def log_positions(stage, positions, recording_started, stopped_moving, poll_interval=0.015):
    # Logs (host_time, position) series over the course of a recording

    recording_started.wait()

    while not stopped_moving.is_set():
        positions.append((time.time(), stage.status['position']))
        time.sleep(poll_interval)

    print(f"Logged {len(positions)} positions total.")

    return

def monitor_motion(stage, recording_started, stopped_moving, poll_interval=0.015, debounce=2, max_wait_s=100.0):
    """
    Polls the stage's live status flags to timestamp (in host wall-clock time) exactly when
    physical motion starts and stops, independent of set_angle()'s own ~300-700ms polling slop.

    Safe to run concurrently with angle_sweep()'s blocking set_angle() call: bsl_universal's
    underlying driver refreshes stage.status from its own background thread with no locking
    around it, and this function only ever reads that dict, never writes to the serial port.

    """
    recording_started.wait()

    def is_moving():
        return bool(stage.status['moving_forward'] or stage.status['moving_reverse'])

    # Wait for motion to start
    t_wait_start = time.time()
    consecutive = 0
    while consecutive < debounce:
        if time.time() - t_wait_start > max_wait_s:
            print("monitor_motion: timed out waiting for stage to start moving")
            stopped_moving.set()
            return
        consecutive = consecutive + 1 if is_moving() else 0
        time.sleep(poll_interval)

    # Wait for motion to stop
    t_wait_start = time.time()
    consecutive = 0
    while consecutive < debounce:
        if time.time() - t_wait_start > max_wait_s:
            print("monitor_motion: timed out waiting for stage to stop moving")
            stopped_moving.set()
            return
        consecutive = consecutive + 1 if not is_moving() else 0
        time.sleep(poll_interval)

    stopped_moving.set()
    return

def record_angle_sweep(config, stage, device, log_path):
    """
    Assumes stepper controller and EVK4 have already been initialized.
    """

    max_duration = config['max_record_duration']
    # Set true angle range such that input range is contained inside, preventing effects due to
    # acceleration (Note that this assumes start_angle > 10.0).
    real_start = config['start_angle'] - 10.0
    real_end = config['end_angle'] + 10.0

    # Set HDR50 to start angle, homing beforehand
    stage.set_angle(real_start, precision=True)

    print(f"Starting position (raw): {stage.status['position']}")       # Remove this later

    threads = []
    positions = []         # (host_time, position)
    ts_samples = []       # (host_time, last_event_ts_us) pairs, filled in by record_events
    recording_started = threading.Event()
    stopped_moving = threading.Event()

    t1 = threading.Thread(target=angle_sweep, args=(stage, real_end, recording_started))
    # If rotation rate varies slowly (i.e. is stable), consider setting poll_interval > 0.015
    t2 = threading.Thread(target=log_positions, args=(stage, positions, recording_started, stopped_moving))
    t3 = threading.Thread(target=monitor_motion, args=(stage, recording_started, stopped_moving), kwargs={'max_wait_s': max_duration})
    threads.append(t1)
    threads.append(t2)
    threads.append(t3)

    for t in threads:
        t.start()

    record_events(device, log_path, max_duration, ts_samples, recording_started, stopped_moving)

    for t in threads:
        t.join()

    return positions, ts_samples

def set_biases(device, bias_diff_off=None, bias_diff_on=None, bias_fo=None, bias_hpf=None):
    """Manually sets any of the given bias values (skips any left as None)."""
    i_ll_biases = device.get_i_ll_biases()
    if i_ll_biases is None:
        raise RuntimeError("Device does not expose an I_LL_Biases facility")

    biases = {
        "bias_diff_off": bias_diff_off,
        "bias_diff_on": bias_diff_on,
        "bias_fo": bias_fo,
        "bias_hpf": bias_hpf,
    }
    for bias_name, value in biases.items():
        if value is not None:
            i_ll_biases.set(bias_name, value)

def open_biased_device(manual_biases):
    """
    Opens a fresh HAL device and applies manual_biases to it.

    Every recording needs its own freshly opened device, for two reasons found by reproducing a
    segfault this script hit in practice (macOS, confirmed via the crash report's backtrace):
    `EventsIterator.from_device()` may only be constructed once per device for the life of the
    process -- a second call on a device already used for a prior recording crashes natively deep
    inside metavision_hal's live-decode path (a dangling/null-pointer dereference left behind by
    the first iterator's torn-down state; the SDK's own Python wrapper separately raises "Can not
    iterate twice over the same EventIterator!" if the *same* iterator object is re-iterated,
    which is a related but distinct restriction). And biases do not survive a device close/reopen
    -- they were confirmed to reset to the factory default of 0 -- so they must be re-applied here,
    immediately after opening, rather than once per configuration.
    """
    device = initiate_device("")
    set_biases(device, **manual_biases)
    return device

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

def save_recording_data(config_dir, positions, ts_samples, other_data: dict):
    """
    Saves the non-event outputs of a rotation recording into config_dir: positions.npy,
    ts_samples.npy, and other_data.csv (a single row holding other_data).

    other_data.csv is written last because it is the completion marker (see COMPLETION_MARKER).
    """
    np.save(os.path.join(config_dir, 'positions.npy'), np.array(positions))
    np.save(os.path.join(config_dir, 'ts_samples.npy'), np.array(ts_samples))
    pd.DataFrame([other_data]).to_csv(os.path.join(config_dir, COMPLETION_MARKER), index=False)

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