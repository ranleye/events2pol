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
    parser.add_argument(
        '-d', '--duration', type=float, default=None,
        help="Recording duration in seconds. If not set, recording continues until the window is "
             "closed manually (Esc/Q or the close button).")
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

def print_bias_trace_summary(bias_log_path, max_wait_s=3.0, poll_interval_s=0.2):
    """
    Prints the bias-register lines (factory default, current value, diff from default, and valid
    offset range) from the native HAL trace log at bias_log_path. The HAL plugin emits one such
    line per register automatically at device-open time (showing the factory-default/power-on
    state) and again for each register touched by I_LL_Biases.set() (showing the read-back value
    that actually landed) -- see main()'s MV_LOG_LEVEL/MV_LOG_FILE setup.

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

def record_events(device, log_path, duration=None):
    """
    ts_samples: list to which (host_time, last_event_ts_us) pairs are appended throughout the
    recording. Used afterwards to correlate wall-clock time (from monitor_motion) to the event
    camera's own timestamp domain. Only read by the caller after this thread has been joined.

    duration: if set, recording stops automatically after this many seconds (in addition to the
    existing manual Esc/Q/close-button stop). If None, recording continues until stopped manually.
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

        start_time = time.time()

        # Process events
        for evs in mv_iterator:
            # Dispatch system events to the window
            EventLoop.poll_and_dispatch()
            event_frame_gen.process_events(evs)

            timed_out = duration is not None and time.time() - start_time >= duration
            if window.should_close() or timed_out:
                if timed_out:
                    print(f"-- Reached duration limit of {duration}s, stopping recording --")
                # Stop the recording
                device.get_i_events_stream().stop_log_raw_data()
                break

def main():
    """ Main """
    args = parse_args()

    # Trace bias register changes (factory default, current value, diff from default, and valid
    # offset range) to a log file, by configuring Metavision's native HAL logger via env vars --
    # equivalent to running with `MV_LOG_FILE=... MV_LOG_LEVEL=TRACE python3 temp_record.py ...`
    # by hand (see data/bias_settings_trace.txt for a manually-captured example), just built in so
    # it happens on every run without remembering the incantation. setdefault() so an externally
    # set MV_LOG_FILE/MV_LOG_LEVEL (e.g. still using the env-var invocation directly) takes
    # precedence over this default. The logger reads these env vars lazily on its first log call
    # (sdk/modules/base/cpp/src/log.cpp's gLogLevelEnvRead/gLogStreamEnvRead once-only guards) --
    # in practice triggered by initiate_device() below -- so this only needs to be set before that
    # call, not before the imports at the top of this file.
    log_dir = args.output_dir if args.output_dir else "."
    os.makedirs(log_dir, exist_ok=True)
    bias_log_path = os.path.join(
        log_dir, f"{args.name}_bias_trace_" + time.strftime("%y%m%d_%H%M%S", time.localtime()) + ".log")
    os.environ.setdefault("MV_LOG_LEVEL", "TRACE")
    os.environ.setdefault("MV_LOG_FILE", bias_log_path)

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

    # Bias-set calls above are flushed to bias_log_path immediately (see
    # print_bias_trace_summary()'s docstring), so it's already complete by this point -- print it
    # now, before recording, so a bad bias value is obvious before spending time on a recording.
    print_bias_trace_summary(bias_log_path)

    time.sleep(1)

    log_path = f"{args.name}_" + time.strftime("%y%m%d_%H%M%S", time.localtime()) + ".raw"
    if args.output_dir != "":
        log_path = os.path.join(args.output_dir, log_path)

    record_events(device, log_path, duration=args.duration)

    # Cleanup
    del device

if __name__ == "__main__":
    main()