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
import os
import numpy as np
import pandas as pd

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
    # acceleration (Note that this assumes start_angle > 5.0).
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

def main(args):
    # Device initialization
    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    # HAL Device on live camera
    device = initiate_device("")

    num_periods = 6

    # Set recording configuration
    config = {}
    config['scene_name'] = args.name
    config['start_angle'] = 51.15       # Does not have to be exact -- record_angle_sweep pads this range
    config['end_angle'] = config['start_angle'] + (180.0 * num_periods)
    config['max_record_duration'] = 120.0        # Make sure this makes sense given num_periods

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

    diff_range = np.arange(diff_min, diff_max + diff_step, diff_step)
    fo_range = np.arange(fo_min, fo_max + fo_step, fo_step)
    hpf_range = np.arange(hpf_min, hpf_max + hpf_step, hpf_step)

    # diff_range = np.linspace(diff_min, diff_max, np.abs(diff_max - diff_min) // diff_step, dtype=int)
    # fo_range = np.linspace(fo_min, fo_max, np.abs(fo_max - fo_min) // fo_step, dtype=int)
    # hpf_range = np.linspace(hpf_min, hpf_max, np.abs(hpf_max - hpf_min) // hpf_step, dtype=int)

    diff_off_vals, diff_on_vals, fo_vals, hpf_vals = np.meshgrid(diff_range, diff_range, fo_range, hpf_range, indexing='ij')

    # count = 0
    for diff_off, diff_on, fo, hpf in zip(diff_off_vals.ravel().tolist(), diff_on_vals.ravel().tolist(),
                                          fo_vals.ravel().tolist(), hpf_vals.ravel().tolist()):
        # Set biases
        manual_biases = {
            "bias_diff_off": diff_off,
            "bias_diff_on": diff_on,
            "bias_fo": fo,
            "bias_hpf": hpf,
        }

        print(f"-- Setting manual biases: "
            f"{ {k: v for k, v in manual_biases.items() if v is not None} } --")
        set_biases(device, **manual_biases)     # all biases should be integers
        
        full_name = f"{config['scene_name']}_off_{diff_off}_on_{diff_on}_fo_{fo}_hpf_{hpf}"
        rotation_path = f'{full_name}_rotation.raw'
        static_path = f'{full_name}_static.raw'
        positions_path = f'{full_name}_positions.npy'
        ts_samples_path = f'{full_name}_ts_samples.npy'
        csv_path = f'{full_name}_other_data.csv'
        if args.output_dir != "":
            rotation_path = os.path.join(args.output_dir, rotation_path)
            static_path = os.path.join(args.output_dir, static_path)
            positions_path = os.path.join(args.output_dir, positions_path)
            ts_samples_path = os.path.join(args.output_dir, ts_samples_path)
            csv_path = os.path.join(args.output_dir, csv_path)

        # Record while rotating
        print(f"Recording for {num_periods} periods.")
        positions, ts_samples = record_angle_sweep(config, stage, device, rotation_path)     # Returns lists of tuples
        print("Rotation recording complete. Recording noise reference.")
        # Record with no rotation (noise reference, 5 sec)
        record_events(device, static_path, 8.0)
        print("Noise reference recording complete. Saving additional data.")

        np.save(positions_path, np.array(positions))
        np.save(ts_samples_path, np.array(ts_samples))

        # Save csv containing start_angle and num_periods
        other_data = {
            'start_angle': config['start_angle'],
            'num_periods': num_periods
        }
        df = pd.DataFrame([other_data])
        df.to_csv(csv_path, index=False)
        print("Results saved.")

    del device

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for automatic recording of bias configuration sweep",
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-o', '--output-dir', default="", help="Directory where to create RAW file with recorded event data")
    parser.add_argument(
        '-n', '--name', default="", help="Scene name")

    args = parser.parse_args()
    main(args)