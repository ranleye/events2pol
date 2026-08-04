from metavision_core.event_io.raw_reader import initiate_device
from metavision_core.event_io import EventsIterator
from metavision_sdk_core import PeriodicFrameGenerationAlgorithm, ColorPalette
from metavision_sdk_ui import EventLoop, BaseWindow, MTWindow, UIKeyEvent
from bsl_universal import instruments

import time
import argparse
import os

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Metavision RAW file Recorder.',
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
    return args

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

def record_events(device, log_path):
    """
    ts_samples: list to which (host_time, last_event_ts_us) pairs are appended throughout the
    recording. Used afterwards to correlate wall-clock time (from monitor_motion) to the event
    camera's own timestamp domain. Only read by the caller after this thread has been joined.
    """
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

        # Process events
        for evs in mv_iterator:
            # Dispatch system events to the window
            EventLoop.poll_and_dispatch()
            event_frame_gen.process_events(evs)

            if window.should_close():
                # Stop the recording
                device.get_i_events_stream().stop_log_raw_data()
                break

def main():
    """ Main """
    args = parse_args()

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

    log_path = f"{args.name}_" + time.strftime("%y%m%d_%H%M%S", time.localtime()) + ".raw"
    if args.output_dir != "":
        log_path = os.path.join(args.output_dir, log_path)

    record_events(device, log_path)

    # Cleanup
    del device

if __name__ == "__main__":
    main()