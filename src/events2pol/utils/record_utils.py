"""
Shared recording utilities used by both record_sweep.py and sweep_bias_configs.py: angle-sweep
recording (event capture + stage motion + position/timestamp logging), bias control, and saving
the non-event recording outputs (positions.npy, ts_samples.npy, other_data.csv).
"""
from metavision_core.event_io.raw_reader import initiate_device
from metavision_core.event_io import EventsIterator
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIKeyEvent

import time
import threading
import os
import numpy as np
import pandas as pd

# LP angle (deg) at the start of the first recorded period. Although record_angle_sweep() pads the
# range by 10 deg on both sides, this value should be as precise as possible since it is used
# downstream for phase binning.
START_ANGLE = 126.40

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

def load_bias_file(device, bias_file_path):
    """
    Parses a Prophesee .bias file (lines of the form '<value> % <bias_name>', with optional
    '%'-prefixed header lines) and applies each entry through the device's I_LL_Biases facility.

    This mirrors the format read by HAL's own I_LL_Biases::load_from_file
    (hal/cpp/src/facilities/i_ll_biases.cpp), which is not exposed through the Python bindings
    (only set/get/get_all_biases/get_bias_info are bound), hence reimplementing the parsing here.
    """
    if not bias_file_path.lower().endswith(".bias"):
        raise ValueError(f"Expected a '.bias' file, got '{bias_file_path}'")

    i_ll_biases = device.get_i_ll_biases()
    if i_ll_biases is None:
        raise RuntimeError("Device does not expose an I_LL_Biases facility")

    with open(bias_file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("%"):
                continue  # skip header/comment lines

            value_str, sep, bias_name = line.partition("%")
            value_str = value_str.strip()
            bias_name = bias_name.strip()
            if not sep or not value_str or not bias_name:
                raise ValueError(f"Malformed line in bias file '{bias_file_path}': '{line}'")

            value = int(value_str, 16) if value_str.lower().startswith("0x") else int(value_str)

            bias_info = i_ll_biases.get_bias_info(bias_name)
            if not bias_info.is_modifiable():
                continue
            i_ll_biases.set(bias_name, value)

def print_bias_trace_summary(bias_log_path, max_wait_s=3.0, poll_interval_s=0.2):
    """
    Prints the bias-register lines (factory default, current value, diff from default, and valid
    offset range) from the native HAL trace log at bias_log_path. The HAL plugin emits one such
    line per register automatically at device-open time (showing the factory-default/power-on
    state) and again for each register touched by I_LL_Biases.set() (showing the read-back value
    that actually landed), as long as the caller has configured the native HAL logger to write to
    bias_log_path via the MV_LOG_LEVEL=TRACE/MV_LOG_FILE env vars before opening the device -- no
    current script does this (the setup previously lived in now-deleted temp_record.py); a caller
    wiring this in again would need to reinstate it.

    Bias-set commands appear to be processed over USB via a background thread -- I_LL_Biases.set()
    returns once the command is queued, not once the hardware round-trip (and its trace line) has
    completed -- so the file can still be gaining lines for a moment after set_biases() returns,
    even though each line is flushed to disk as soon as it's actually written. Polls for up to
    max_wait_s, stopping early once the matched line count stops changing across two checks.
    """
    def read_bias_lines():
        if not os.path.exists(bias_log_path):
            return []
        with open(bias_log_path, "r", errors="replace") as f:
            return [line.strip() for line in f if "register name:" in line]

    deadline = time.time() + max_wait_s
    bias_lines = read_bias_lines()
    while time.time() < deadline:
        time.sleep(poll_interval_s)
        new_lines = read_bias_lines()
        if new_lines == bias_lines:
            break  # stabilized -- no new lines arrived over the last poll_interval_s
        bias_lines = new_lines

    if not bias_lines:
        print(f"-- No bias register trace lines found in {bias_log_path} after waiting "
              f"{max_wait_s}s -- check the file directly --")
        return

    print(f"-- Bias register trace (factory default / current value / diff / valid offset range), "
          f"from {bias_log_path} --")
    for line in bias_lines:
        print(f"   {line}")

def save_recording_data(config_dir, positions, ts_samples, other_data: dict):
    """
    Saves the non-event outputs of a rotation recording into config_dir: positions.npy,
    ts_samples.npy, and other_data.csv (a single row holding other_data).

    other_data.csv is written last because it is the completion marker for sweep_bias_configs.py's
    config_is_complete()/COMPLETION_MARKER.
    """
    np.save(os.path.join(config_dir, 'positions.npy'), np.array(positions))
    np.save(os.path.join(config_dir, 'ts_samples.npy'), np.array(ts_samples))
    pd.DataFrame([other_data]).to_csv(os.path.join(config_dir, 'other_data.csv'), index=False)
