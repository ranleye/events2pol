"""
Script for evaluating bias sweep recordings.

Input:
    - Scene directory containing:
        - *events.raw file  --> Full, uncut events file
        - *other_data.csv   --> Start angle (deg) and number of 180 deg periods
        - *positions.npy    --> Array of raw position data (first col. host time, second col.
                                position)
        - *ts_samples.npy   --> Array of event timestamps (first col. host time, second col.
                                timestamps)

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
import csv

# Open questions:
# 1. Should I combine positions and ts_samples? Unsure about the implications for computational
#       load of convert_positions

# BSC203-specific parameters (for converting stepper positions --> angles)
MOTOR_STAGE_RATIO=66
MOTOR_FREV_STEP=409600

# LP angle offset (LP zero angle in stage's frame, determined via calibration)

def convert_positions(positions: list, ts_samples: list, consts: dict) -> np.ndarray:
    """
    Converts timestamps and positions as a pre-processing step.
    1. Host time --> EVS time
    2. Stepper position --> LP angle (in deg)

    In addition, duplicate positions are removed.
    """

    if len(ts_samples) > 0 and len(positions) > 0:
        # EVS time
        position_arr = np.array(positions)      # Should be shape (num_positions, 2)
        offset = statistics.median(host_t - event_ts * 1e-6 for host_t, event_ts in ts_samples)
        position_arr[:,0] = (position_arr[:,0] - offset) * 1e-6

        # LP angle (in deg)
        position_arr[:,1] = (position_arr[:,1] * 360) / (consts['stage_ratio'] * consts['frev_step']) 
        position_arr[:,1] -= consts['angle_offset']
        # Unwrap in case the logged angle wraps
        position_arr[:,1] = np.unwrap(position_arr[:,1], period=360)
        # Remove duplicate positions
        _, unique_indices = np.unique(position_arr[:,1], return_index=True)
        # Assuming time column was sorted, this ensures that time column of new filtered array is
        #   sorted also
        position_arr = position_arr[np.sort(unique_indices)]
    else:
        raise ValueError("positions and/or ts_samples is empty. Nothing to convert.")

    return position_arr

def convert_raw_events(input_raw_path: str, delta_t: int = 1_000_000) -> np.ndarray:
    """
    Convert raw events file to numpy array using EventsIterator
    EVK4 should natively output time-sorted events

    Output:
        (N, 4) ndarray with columns (t, x, y, p)

    Notes:
        - Types should be recast before writing to .h5 file
        - Timestamps should remain unmodified to match format used in positions array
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

def rotation_split(events, positions_arr, consts, phase_hist=False):
    """
    Splits events into  
    """

def main(args):

    consts = {}
    consts['angle_offset'] = 51.15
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

    # Load input files
    os.makedirs(args.output_dir, exist_ok=True)

    rotation_path = None
    static_path = None
    positions_path = None
    other_data_path = None
    ts_samples_path = None

    # Load scene files
    for file in os.listdir(args.input):
        if file.endswith('rotation.raw'):
            rotation_path = os.path.join(args.input, file)
        if file.endswith('static.raw'):
            static_path = os.path.join(args.input, file)
        if file.endswith('positions.npy'):
            positions_path = os.path.join(args.input, file)
        if file.endswith('other_data.csv'):
            other_data_path = os.path.join(args.input, file)
        if file.endswith('ts_samples.npy'):
            ts_samples_path = os.path.join(args.input, file)

    if any(v is None for v in (rotation_path, static_path, positions_path, other_data_path, ts_samples_path)):
        raise ValueError("Files in input directory do not follow expected naming convention.")

    positions = np.load(positions_path)
    ts_samples = np.load(ts_samples_path)

    start_angle = None
    num_periods = None

    with open(other_data_path, mode='r', encoding='utf-8') as file:
        csv_reader = csv.DictReader(file)
        for row in csv_reader:
            start_angle = row['start_angle']
            num_periods = row['num_periods']

    # Load events
    events = convert_raw_events(rotation_path, delta_t=delta_t)      # (N, 4) with columns (t, x, y, p)

    # --- PRE-PROCESSING --- 

    # Process position data
    # 1. Host time --> EVS time
    # 2. Stepper position --> LP angle (in deg)

    positions_arr = convert_positions(positions, ts_samples, consts)

    # Sanity check: Are positions strictly increasing?
    positions_sorted = np.all(np.diff(positions_arr) > 0)
    print("positions_sorted (time, angle):")
    print(positions_sorted)

    # Generate phase histograms

    step_size = 180 / num_bins
    boundary_angles = np.arange(start_angle, start_angle + (180.0 * num_periods) + step_size, step_size)     # End argument is exclusive, but we need the last boundary 
    boundary_times = np.interp(boundary_angles, positions_arr[:,1], positions_arr[:,0])

    # --- PROCESSING ---
    # Metrics to report:
    #   - Signal rate balance (use k=1 fundamentals from ON / OFF phase histograms)
    #   - 
    # Everything below should be performed separately for high-DoLP and low-DoLP ROIs.

    # Build long-series DFT as diagnostic

    phase_histograms = np.zeros((num_periods, 2, num_bins))
    for i in range(num_periods):
        # Build phase histograms
        start = i * num_bins
        bin_bounds = boundary_times[start:start + num_bins + 1]       # Include rightmost boundary
        for j in range(num_bins):
            # Count number of ON / OFF events in each time bin
            inside_bin = events[:,0] >= bin_bounds[j] and events[:,0] < bin_bounds[j+1]
            on_event_mask = events[:,3] == 1
            off_event_mask = events[:,3] == -1
            phase_histograms[i,0,j] = events[inside_bin and on_event_mask, :].shape[0]
            phase_histograms[i,1,j] = events[inside_bin and off_event_mask, :].shape[0]

        # Construct log intensity

        

    # We also have a second type of boundary: phase bins
    # Need to account for those as well

    
    # Split the recorded events by position, into 180 deg rotation blocks. Trim the ends.
    # Note: We don't have to determine where the motion started and stopped because we purposefully
    # kept the actual angle range larger than the range of interest.

    raise NotImplementedError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reports bias config metrics given an event file.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-i', '--input', required=True,
                        help="Scene-specific input directory. Should include one .raw, one .csv," \
                        "and two .npy files.")
    parser.add_argument(
        '-o', '--output_dir', required=True,
                        help="Output directory for results.")

    args = parser.parse_args()
    main(args)