"""
[Desc. here]
Note: Ensure that EVS focus is calibrated before running.
"""
from metavision_core.event_io.raw_reader import initiate_device
from metavision_core.event_io import EventsIterator
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIAction, UIKeyEvent
from bsl_universal import instruments
from metavision_sdk_stream import RAWEvt2EventFileWriter


import time
import threading
import logging
import argparse
import os
import statistics
import numpy as np
import matplotlib.pyplot as plt

# Open questions:
# 1. Should I combine positions and ts_samples? Unsure about the implications for computational
#       load of convert_positions

# BSC203-specific parameters (for converting stepper positions --> angles)
MOTOR_STAGE_RATIO=66
MOTOR_FREV_STEP=409600

# LP angle offset (LP zero angle in stage's frame, determined via calibration)

def record_events(device, log_path, recording_started, ts_samples):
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

            recording_started.set()

            # Process events
            for evs in mv_iterator:
                # Dispatch system events to the window
                EventLoop.poll_and_dispatch()
                event_frame_gen.process_events(evs)

                if len(evs) > 0:
                    ts_samples.append((time.time(), evs['t'][-1]))

                if window.should_close():
                    # Stop the recording
                    device.get_i_events_stream().stop_log_raw_data()
                    break
    finally:
        # Regardless of whether exception occurred, set event so that angle_sweep resumes
        recording_started.set()

def angle_sweep(stage, dest_angle, recording_started, stopped_moving):
    """
    Assumes stage has already been homed and is positioned at correct starting angle.

    Input:
        dest_angle - Destination angle (in deg)
    """
    # Begin moving after recording started
    recording_started.wait()
    stage.set_angle(dest_angle)
    stopped_moving.set()
    return

def log_positions(stage, positions, recording_started, stopped_moving, poll_interval=0.015):
    # Logs (host_time, position) series over the course of a recording

    recording_started.wait()

    while not stopped_moving.is_set():
        positions.append((time.time(), stage.status['position']))
        time.sleep(poll_interval)

    print(f"Logged {len(positions)} positions total.")

    return

def convert_positions(positions: list, ts_samples: list, consts: dict) -> np.ndarray:
    """
    Converts timestamps and positions as a pre-processing step.
    1. Wall-clock time --> EVS time
    2. Stepper position --> LP angle (in deg)
    """

    if len(ts_samples) > 0 and len(positions) > 0:
        # EVS time
        position_arr = np.array(positions)      # Should be shape (num_positions, 2)
        offset = statistics.median(host_t - event_ts * 1e-6 for host_t, event_ts in ts_samples)
        position_arr[:,0] = (position_arr[:,0] - offset) * 1e-6

        # LP angle (in deg)
        position_arr[:,1] = (position_arr[:,1] * 360) / (consts['stage_ratio'] * consts['frev_step']) 
        position_arr[:,1] -= consts['angle_offset']
    else:
        raise ValueError("positions and/or ts_samples is empty. Nothing to convert.")

    return position_arr

def convert_raw_events(input_raw_path: str, delta_t: int = 1_000_000) -> np.ndarray:
    """
    Convert raw events file to numpy array using EventsIterator
    EVK4 should natively output time-sorted events

    Output:
        (N, 4) ndarray with columns (t, x, y, p)

    Note: Types should be recast before writing to .h5 file
    """
    mv_iterator = EventsIterator(input_path=input_raw_path, delta_t=delta_t, do_time_shifting=False)

    t_chunks, x_chunks, y_chunks, p_chunks = [], [], [], []
    for evs in mv_iterator:
        if len(evs) == 0:
            continue
        t_chunks.append(evs['t'].astype(np.int64))
        x_chunks.append(evs['x'].astype(np.uint16))
        y_chunks.append(evs['y'].astype(np.uint16))
        p_chunks.append(evs['p'].astype(np.int8))

    t = np.concatenate(t_chunks)
    x = np.concatenate(x_chunks)
    y = np.concatenate(y_chunks)
    p = np.concatenate(p_chunks)

    events = np.stack([
       t, x, y, p 
    ], axis=1)

    return events

def long_dft_roi(events: np.ndarray, roi: dict):
    """
    Computes 1-D DFT of event time series within a specified ROI.

    Input:
        events: (N, 4) ndarray of (t, x, y, p) events
        roi:    Dict specifying ROI bounds

    Returns:
        on_dft: DFT of ON events
        off_dft: DFT of OFF events

    Notes:
        1. ROI should be chosen such that pixels receive approx. uniform polarization.
        2. ROI pixels are spatially collapsed and treated as a single pixel.
        3. Output is used for diagnostic purposes only.
    """
    roi_mask = events[:,1] >= roi['x0'] and events[:,1] <= roi['x1'] and events[:,2] >= roi['y0'] and events[:,2] <= roi['y1']
    on_events = events[events[:,3] == 1 and roi_mask]
    off_events = events[events[:,3] == 0 and roi_mask]

    raise NotImplementedError

def record_angle_sweep(biases, start_angle, num_periods):
    # --- INITIALIZATION ---

    # Device initialization
    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    # HAL Device on live camera
    device = initiate_device("")

    if any(value is not None for value in biases.values()):
        print(f"-- Setting manual biases: "
              f"{ {k: v for k, v in biases.items() if v is not None} } --")
        set_biases(device, **biases)

    # Set true angle range such that input range is contained inside, preventing effects due to
    # acceleration (Note that this assumes start_angle > 5.0).
    real_start = start_angle - 5.0
    real_end = start_angle + (180.0 * num_periods) + 5.0

    # Set HDR50 to start angle
    stage.set_angle(real_start)

    consts = {}
    consts['angle_offset'] = 51.33
    consts['stage_ratio'] = 66
    consts['frev_step'] = 409_600

    delta_t = 1_000_000
    num_bins = 360      # Number of bins in a 180 deg rotation

    roi = {}
    roi['x0'] = 300
    roi['x1'] = 305
    roi['y0'] = 200
    roi['y1'] = 205

    # Begin motion by sweeping to end angle
    # Begin recording
    # Once end angle is reached, stop recording
    threads = []
    recording_started = threading.Event()
    stopped_moving = threading.Event()
    positions = []         # (host_time, position)

    ts_samples = []       # (host_time, last_event_ts_us) pairs, filled in by record_events

    log_path = f"{args.name}_" + time.strftime("%y%m%d_%H%M%S", time.localtime()) + ".raw"
    if args.output_dir != "":
        log_path = os.path.join(args.output_dir, log_path)

    # --- RECORDING ---

    t1 = threading.Thread(target=angle_sweep, args=(stage, real_end, recording_started, stopped_moving))
    threads.append(t1)

    # If rotation rate varies slowly (i.e. is stable), consider setting poll_interval > 0.015
    t2 = threading.Thread(target=log_positions, args=(stage, positions, recording_started, stopped_moving))
    threads.append(t2)

    for t in threads:
        t.start()

    record_events(device, log_path, recording_started, ts_samples)

    for t in threads:
        t.join()

    print("-- Recording complete --")

    # --- PROCESSING ---

    # Process position data
    # 1. Wall-clock time --> EVS time
    # 2. Stepper position --> LP angle (in deg)

    positions_arr = convert_positions(positions, ts_samples, consts)

    # Sanity check: Are positions sorted?
    positions_sorted = np.all(positions_arr[:-1,:] <= positions_arr[1:,:], axis=0)
    print("positions_sorted (time, angle):")
    print(positions_sorted)

    # To get the position of an event, use np.interp(event_ts, )
    # Note: I'm not sure if calling np.interp on >50 million events is a good idea. I'll first try
    # estimating the EVS timestamp of the rotation boundary and selecting a large block of N events
    # surrounding that timestamp.
    step_size = 180 / num_bins

    boundary_angles = np.arange(start_angle, start_angle + (180.0 * num_periods) + step_size, step_size)     # End argument is exclusive, but we need the last boundary 

    boundary_times = np.interp(boundary_angles, positions_arr[:,1], positions_arr[:,0])

    # Load events
    events = convert_raw_events(log_path, delta_t=delta_t)      # (N, 4) with columns (t, x, y, p)

    # Build long-series DFT as diagnostic

    phase_histograms = []       # List of 1D arrays
    for i in range(num_periods):

        # Build phase histograms
        start = i * num_bins
        bins = boundary_times[start:start + num_bins + 1].tolist()       # Include rightmost boundary
    # We also have a second type of boundary: phase bins
    # Need to account for those as well

    
    # Split the recorded events by position, into 180 deg rotation blocks. Trim the ends.
    # Note: We don't have to determine where the motion started and stopped because we purposefully
    # kept the actual angle range larger than the range of interest.

    # Correlate monitor_motion's wall-clock motion start/stop times to the event camera's own
    # (unshifted) timestamp domain, using the (host_time, event_ts) samples gathered during
    # recording. The offset should be ~constant modulo USB/host jitter, so take the median
    # across all samples rather than relying on a single nearest-neighbor lookup.
    trimmed_path = None
    start_ts = None
    if len(ts_samples) > 0:
        offset = statistics.median(host_t - event_ts * 1e-6 for host_t, event_ts in ts_samples)
        start_ts = (motion_bounds['start'] - offset) * 1e6
        end_ts = (motion_bounds['stop'] - offset) * 1e6
        print(f"-- Motion detected from t={motion_bounds['start']:.3f}s to t={motion_bounds['stop']:.3f}s "
              f"(host clock), offset={offset:.3f}s --")
        print(f"-- Corresponding event timestamps: start_ts={start_ts:.0f}us, end_ts={end_ts:.0f}us --")

        trimmed_path = os.path.splitext(log_path)[0] + "_trimmed.raw"
        print(f"-- Trimming recording to {trimmed_path} --")
        n_trimmed_events = trim_raw_recording(log_path, trimmed_path, start_ts, end_ts)

        # Only the trimmed file is meant to be kept -- remove the full recording now that its
        # events have been carried over. If trimming came up empty (e.g. the motion window
        # missed the actual recording), keep the full file instead so the capture isn't lost.
        if n_trimmed_events > 0:
            os.remove(log_path)
            print(f"-- Removed full recording {log_path} (trimmed file retained) --")
        else:
            print(f"-- Keeping full recording {log_path}: trimmed file has no events --")
    else:
        print("-- Could not determine motion window (no samples collected); skipping trim --")


    del device
    raise NotImplementedError

def monitor_motion(stage, motion_bounds, recording_started, poll_interval=0.015, debounce=2, max_wait_s=30.0):
    """
    Polls the stage's live status flags to timestamp (in host wall-clock time) exactly when
    physical motion starts and stops, independent of set_angle()'s own ~300-700ms polling slop.

    Safe to run concurrently with angle_sweep()'s blocking set_angle() call: bsl_universal's
    underlying driver refreshes stage.status from its own background thread with no locking
    around it, and this function only ever reads that dict, never writes to the serial port.

    Note: a more precise (hardware-timestamped) alternative exists if ever needed: the stage
    driver supports stage.set_trigger(output_mode="in_motion"/"motion_complete", ...) to emit a
    real TTL signal on motion status, and initiate_device(..., use_external_triggers=[...]) can
    enable the camera's I_TriggerIn facility to capture that signal as an EventExtTrigger in the
    exact same hardware clock as the CD events. Not used here since it requires physically wiring
    the stage's trigger output into the camera's trigger input.

    motion_bounds: dict to be filled with 'start' and 'stop' (host time.time() values). Only read
    by the caller after this thread has been joined.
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
            motion_bounds['start'] = time.time()
            motion_bounds['stop'] = time.time()
            return
        consecutive = consecutive + 1 if is_moving() else 0
        time.sleep(poll_interval)
    motion_bounds['start'] = time.time()

    # Wait for motion to stop
    t_wait_start = time.time()
    consecutive = 0
    while consecutive < debounce:
        if time.time() - t_wait_start > max_wait_s:
            print("monitor_motion: timed out waiting for stage to stop moving")
            motion_bounds['stop'] = time.time()
            return
        consecutive = consecutive + 1 if not is_moving() else 0
        time.sleep(poll_interval)
    motion_bounds['stop'] = time.time()
    return

def position_based_trim(full_raw_path, trimmed_raw_path, start_position, end_position, delta_t=100000):
    """
    Returns the number of events written to trimmed_raw_path.
    """
    # EventsIterator requires start_ts to be an exact multiple of delta_t in "delta_t" mode;
    # round down so we don't lose any of the requested window.
    start_ts = int(start_ts // delta_t) * delta_t

    # do_time_shifting=False: keep the file's raw device-clock timestamps as-is, matching the
    # absolute timestamps start_ts/end_ts were computed in (see main()'s offset computation).
    print(f"-- trim_raw_recording: requested window [{start_ts}, {end_ts}] us --")

    mv_iterator = EventsIterator(input_path=full_raw_path, delta_t=delta_t, do_time_shifting=False,
                                 start_ts=start_ts, max_duration=end_ts - start_ts)
    height, width = mv_iterator.get_size()
    writer = RAWEvt2EventFileWriter(width, height, trimmed_raw_path)

    n_events = 0
    first_ts, last_ts = None, None
    for evs in mv_iterator:
        writer.add_cd_events(evs)
        if len(evs) > 0:
            n_events += len(evs)
            if first_ts is None:
                first_ts = evs['t'][0]
            last_ts = evs['t'][-1]

    writer.flush()
    writer.close()

    if n_events == 0:
        print(f"-- trim_raw_recording: WARNING - no events found in requested window "
              f"[{start_ts}, {end_ts}] us; '{trimmed_raw_path}' is empty. The full recording may "
              f"not cover this range (e.g. it may have been stopped before the stage finished moving). --")
    else:
        print(f"-- trim_raw_recording: wrote {n_events} events, spanning [{first_ts}, {last_ts}] us --")

    return n_events

def trim_raw_recording(full_raw_path, trimmed_raw_path, start_ts, end_ts, delta_t=100000):
    """
    start_ts, end_ts: trim window in microseconds, in the raw file's own unshifted timestamp
    domain (i.e. the same absolute device-clock microseconds seen live during recording, not
    rebased to the file's first event).

    Returns the number of events written to trimmed_raw_path.
    """
    # EventsIterator requires start_ts to be an exact multiple of delta_t in "delta_t" mode;
    # round down so we don't lose any of the requested window.
    start_ts = int(start_ts // delta_t) * delta_t

    # do_time_shifting=False: keep the file's raw device-clock timestamps as-is, matching the
    # absolute timestamps start_ts/end_ts were computed in (see main()'s offset computation).
    print(f"-- trim_raw_recording: requested window [{start_ts}, {end_ts}] us --")

    mv_iterator = EventsIterator(input_path=full_raw_path, delta_t=delta_t, do_time_shifting=False,
                                 start_ts=start_ts, max_duration=end_ts - start_ts)
    height, width = mv_iterator.get_size()
    writer = RAWEvt2EventFileWriter(width, height, trimmed_raw_path)

    n_events = 0
    first_ts, last_ts = None, None
    for evs in mv_iterator:
        writer.add_cd_events(evs)
        if len(evs) > 0:
            n_events += len(evs)
            if first_ts is None:
                first_ts = evs['t'][0]
            last_ts = evs['t'][-1]

    writer.flush()
    writer.close()

    if n_events == 0:
        print(f"-- trim_raw_recording: WARNING - no events found in requested window "
              f"[{start_ts}, {end_ts}] us; '{trimmed_raw_path}' is empty. The full recording may "
              f"not cover this range (e.g. it may have been stopped before the stage finished moving). --")
    else:
        print(f"-- trim_raw_recording: wrote {n_events} events, spanning [{first_ts}, {last_ts}] us --")

    return n_events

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

def main(args):
    """ Main """

    # Device initialization
    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    # HAL Device on live camera
    device = initiate_device("")

    # Set EVS bias parameters: load a .bias file and/or apply manual overrides (overrides are
    # applied after the file, so they take precedence if both are given)
    if args.bias_file:
        print(f"-- Loading biases from {args.bias_file} --")
        load_bias_file(device, args.bias_file)

    manual_biases = {
        "bias_diff_off": args.bias_diff_off,
        "bias_diff_on": args.bias_diff_on,
        "bias_fo": args.bias_fo,
        "bias_hpf": args.bias_hpf,
    }
    if any(value is not None for value in manual_biases.values()):
        print(f"-- Setting manual biases: "
              f"{ {k: v for k, v in manual_biases.items() if v is not None} } --")
        set_biases(device, **manual_biases)

    time.sleep(1)
    stage.set_angle(51.33)
    
    threads = []
    recording_started = threading.Event()
    ts_samples = []       # (host_time, last_event_ts_us) pairs, filled in by record_events
    motion_bounds = {}    # 'start'/'stop' host_time values, filled in by monitor_motion

    log_path = f"{args.name}_" + time.strftime("%y%m%d_%H%M%S", time.localtime()) + ".raw"
    if args.output_dir != "":
        log_path = os.path.join(args.output_dir, log_path)

    # record_events() creates the GUI window (MTWindow/GLFW), which on macOS must run on the
    # process's actual main thread -- Cocoa/AppKit hard-crashes ("NSUpdateCycleInitialize()
    # is called off the main thread") if it's touched from any other thread. So it's called
    # directly below rather than spawned as a background thread. angle_sweep/monitor_motion
    # don't touch any GUI API, so they can stay as background threads.
    t1 = threading.Thread(target=angle_sweep, args=(stage, 231.33, recording_started))
    threads.append(t1)
    t2 = threading.Thread(target=monitor_motion, args=(stage, motion_bounds, recording_started))
    threads.append(t2)

    for t in threads:
        t.start()

    record_events(device, log_path, recording_started, ts_samples)

    for t in threads:
        t.join()

    print("-- Recording complete --")

    # Correlate monitor_motion's wall-clock motion start/stop times to the event camera's own
    # (unshifted) timestamp domain, using the (host_time, event_ts) samples gathered during
    # recording. The offset should be ~constant modulo USB/host jitter, so take the median
    # across all samples rather than relying on a single nearest-neighbor lookup.
    trimmed_path = None
    start_ts = None
    if 'start' in motion_bounds and 'stop' in motion_bounds and len(ts_samples) > 0:
        offset = statistics.median(host_t - event_ts * 1e-6 for host_t, event_ts in ts_samples)
        start_ts = (motion_bounds['start'] - offset) * 1e6
        end_ts = (motion_bounds['stop'] - offset) * 1e6
        print(f"-- Motion detected from t={motion_bounds['start']:.3f}s to t={motion_bounds['stop']:.3f}s "
              f"(host clock), offset={offset:.3f}s --")
        print(f"-- Corresponding event timestamps: start_ts={start_ts:.0f}us, end_ts={end_ts:.0f}us --")

        trimmed_path = os.path.splitext(log_path)[0] + "_trimmed.raw"
        print(f"-- Trimming recording to {trimmed_path} --")
        n_trimmed_events = trim_raw_recording(log_path, trimmed_path, start_ts, end_ts)

        # Only the trimmed file is meant to be kept -- remove the full recording now that its
        # events have been carried over. If trimming came up empty (e.g. the motion window
        # missed the actual recording), keep the full file instead so the capture isn't lost.
        if n_trimmed_events > 0:
            os.remove(log_path)
            print(f"-- Removed full recording {log_path} (trimmed file retained) --")
        else:
            print(f"-- Keeping full recording {log_path}: trimmed file has no events --")
    else:
        print("-- Could not determine motion window (no samples collected); skipping trim --")


    del device

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reports bias config metrics given an event file.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-o', '--output-dir', default="", help="Directory where to create RAW file with recorded event data")
    parser.add_argument(
        '-n', '--name', default="", help="Scene name")
    parser.add_argument(
        '--bias-file', default="", help="Path to a .bias file to load onto the camera before recording")
    parser.add_argument(
        '--bias-diff-off', type=int, default=None, help="Manually set bias_diff_off (applied after --bias-file, if both given)")
    parser.add_argument(
        '--bias-diff-on', type=int, default=None, help="Manually set bias_diff_on (applied after --bias-file, if both given)")
    parser.add_argument(
        '--bias-fo', type=int, default=None, help="Manually set bias_fo (applied after --bias-file, if both given)")
    parser.add_argument(
        '--bias-hpf', type=int, default=None, help="Manually set bias_hpf (applied after --bias-file, if both given)")
    args = parser.parse_args()