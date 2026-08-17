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

    # ROIs are defined manually using registered GT FLIR data.
    high_dolp_rois = []
    low_dolp_rois = []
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

    # --- OUTPUT ---

    # Save positions, ts_samples, and raw events file
    
    del device
    raise NotImplementedError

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
    raise NotImplementedError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reports bias config metrics given an event file.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-o', '--output-dir', default="", help="Directory where to create RAW file with recorded event data")
    parser.add_argument(
        '-n', '--name', default="", help="Scene name")

    args = parser.parse_args()
    main(args)