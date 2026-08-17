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

def record_events(device, log_path, recording_started, stopped_moving, ts_samples, max_duration):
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
            recording_started.set()

            # Process events
            for evs in mv_iterator:
                # Dispatch system events to the window
                EventLoop.poll_and_dispatch()
                event_frame_gen.process_events(evs)

                if len(evs) > 0:
                    ts_samples.append((time.time(), evs['t'][-1]))

                if stopped_moving.is_set() or window.should_close() or (time.time() - start_time) > max_duration:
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

def record_angle_sweep(config, stage, device, log_path):
    """
    Assumes stepper controller and EVK4 have already been initialized.
    """
    # Set true angle range such that input range is contained inside, preventing effects due to
    # acceleration (Note that this assumes start_angle > 5.0).
    real_start = config['start_angle'] - 5.0
    real_end = config['end_angle'] + 5.0

    # Set HDR50 to start angle
    stage.set_angle(real_start)

    threads = []
    positions = []         # (host_time, position)
    ts_samples = []       # (host_time, last_event_ts_us) pairs, filled in by record_events
    recording_started = threading.Event()
    stopped_moving = threading.Event()

    # --- RECORDING ---

    t1 = threading.Thread(target=angle_sweep, args=(stage, real_end, recording_started, stopped_moving))
    threads.append(t1)

    # If rotation rate varies slowly (i.e. is stable), consider setting poll_interval > 0.015
    t2 = threading.Thread(target=log_positions, args=(stage, positions, recording_started, stopped_moving))
    threads.append(t2)

    for t in threads:
        t.start()

    record_events(device, log_path, recording_started, stopped_moving, ts_samples, config['max_record_duration'])

    for t in threads:
        t.join()

    print("-- Recording complete --")
    raise NotImplementedError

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
    # Device initialization
    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    # HAL Device on live camera
    device = initiate_device("")

    num_periods = 10

    # Set recording configuration
    config = {}
    config['scene_name'] = 'scene_90'
    config['stage_ratio'] = 66
    config['frev_step'] = 409_600
    config['delta_t'] = 1_000_000
    config['start_angle'] = 0
    config['end_angle'] = config['start_angle'] + (180.0 * num_periods)
    config['max_record_duration'] = 80.0        # Make sure this makes sense given num_periods

    # Set bias ranges
    diff_max = -15
    diff_min = -35
    diff_step = 10

    fo_min = -35
    fo_max = 35
    fo_step = 35

    hpf_min = 0
    hpf_max = 120
    hpf_step = 60

    if (diff_max - diff_min) % diff_step != 0:
        raise ValueError("DIFF bias range must be divisible by diff_step.")
    if (fo_max - fo_min) % fo_step != 0:
        raise ValueError("FO bias range must be divisible by fo_step.")
    if (hpf_max - hpf_min) % hpf_step != 0:
        raise ValueError("HPF bias range must be divisible by hpf_step.")

    diff_range = np.linspace(diff_min, diff_max, np.abs(diff_max - diff_min) // diff_step)
    fo_range = np.linspace(fo_min, fo_max, np.abs(fo_max - fo_min) // fo_step)
    hpf_range = np.linspace(hpf_min, hpf_max, np.abs(hpf_max - hpf_min) // hpf_step)

    diff_off_vals, diff_on_vals, fo_vals, hpf_vals = np.meshgrid(diff_range, diff_range, fo_range, hpf_range, indexing='ij')

    for diff_off, diff_on, fo, hpf in zip(diff_off_vals.ravel(), diff_on_vals.ravel(), fo_vals.ravel(), hpf_vals.ravel()):
        # Set biases
        manual_biases = {
            "bias_diff_off": diff_off,
            "bias_diff_on": diff_on,
            "bias_fo": fo,
            "bias_hpf": hpf,
        }
        if any(value is not None for value in manual_biases.values()):
            print(f"-- Setting manual biases: "
                f"{ {k: v for k, v in manual_biases.items() if v is not None} } --")
            set_biases(device, **manual_biases)
        
        log_path = f"{config['scene_name']}_off_{diff_off}_on_{diff_on}_fo_{fo}_hpf_{hpf}.raw"
        if args.output_dir != "":
            log_path = os.path.join(args.output_dir, log_path)

        # TODO: Call record_angle_sweep

    # --- OUTPUT ---

    # Save positions, ts_samples, start_angle, num_periods, and raw events file

    del device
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