# Copyright (c) Prophesee S.A.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.

# Modified by Ethan Ran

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
import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Metavision RAW file Recorder.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-o', '--output-dir', default="", help="Directory where to create RAW file with recorded event data")
    args = parser.parse_args()
    return args

def record_events(device, log_path, recording_started):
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

                if window.should_close():
                    # Stop the recording
                    device.get_i_events_stream().stop_log_raw_data()
                    break
    finally:
        # Regardless of whether exception occurred, set event so that angle_sweep resumes
        recording_started.set()

def angle_sweep(stage, dest_angle, recording_started):
    """
    Assumes stage has already been homed and is positioned at correct starting angle.

    Input:
        dest_angle - Destination angle (in deg)
    """
    recording_started.wait()
    stage.set_angle(dest_angle)
    return

def plot_event_rate(full_raw_path, delta_t=100000):

    event_rates = []
    first_of_first_ts = None
    first_of_last_ts = None
    num_slices = 0

    for ev in EventsIterator(input_path=full_raw_path, delta_t=delta_t):
        rate = ev.size / (delta_t * 1e-6)
        event_rates.append(rate)

        # Track first and last timestamps
        if first_of_first_ts is None:
            first_of_first_ts = ev['t'][0]
        first_of_last_ts = ev['t'][0]
        num_slices += 1

    event_rate_arr = np.array(event_rates)
    x = np.linspace(first_of_first_ts, first_of_last_ts, num_slices)
    x = (x - start_ts) * 1e-6  # relative time, in seconds, from start_ts

    fig, ax = plt.subplots()
    ax.plot(x, event_rate_arr)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Event rate (events/s)")
    ax.set_title("Event Rate over Time")
    ax.grid(True)

    return fig, ax

def trim_raw_recording(full_raw_path, trimmed_raw_path, start_ts, end_ts, delta_t=100000):
    """
    start_ts, end_ts: trim window in microseconds, relative to the start of full_raw_path
    """
    mv_iterator = EventsIterator(input_path=full_raw_path, delta_t=delta_t,
                                 start_ts=start_ts, max_duration=end_ts - start_ts)
    height, width = mv_iterator.get_size()
    writer = RAWEvt2EventFileWriter(width, height, trimmed_raw_path)

    for evs in mv_iterator:
        writer.add_cd_events(evs)

    writer.flush()
    writer.close()

def main():
    """ Main """
    args = parse_args()

    # Device initialization
    instruments.init_logger("INFO")
    stage = instruments.BSC203_HDR50()

    # HAL Device on live camera
    device = initiate_device("")
    
    # TODO: Set EVS parameters

    # # 7/13: Stage angle = 0 corresponds to AoP = 128.34 deg
    #          Stage angle = 51.66 --> 179.95 deg

    time.sleep(1)
    stage.set_angle(51.66)
    
    threads = []
    recording_started = threading.Event()
    
    log_path = "recording_" + time.strftime("%y%m%d_%H%M%S", time.localtime()) + ".raw"
    if args.output_dir != "":
        log_path = os.path.join(args.output_dir, log_path)

    t0 = threading.Thread(target=record_events, args=(device, log_path, recording_started))
    threads.append(t0)
    t1 = threading.Thread(target=angle_sweep, args=(stage, 231.66, recording_started))
    threads.append(t1)

    for t in threads:
        t.start()

    for t in threads:
        t.join()

    print("-- Recording complete --")

    # Plot event rate
    print("-- Plotting event rate --")
    fig, ax = plot_event_rate(log_path)
    plt.show()

    # TODO: Identify points where relative event rate passes a certain threshold
     
    # TODO: Post-processing: Trim recording by removing dead time before and after angle sweep

    

    # Convert to h5?


    # Cleanup (not needed?)
    del device


if __name__ == "__main__":
    main()





