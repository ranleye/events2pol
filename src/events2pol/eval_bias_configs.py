"""
Script for evaluating bias sweep recordings.

Input:
    - Scene directory containing:
        - *rotation.raw     --> Full, uncut events file recorded while the stage rotates
        - *static.raw       --> Events recorded with no rotation, used as a noise reference
        - *other_data.csv   --> Start angle (deg) and number of 180 deg periods
        - *positions.npy    --> Array of raw position data (first col. host time, second col.
                                position)
        - *ts_samples.npy   --> Array of event timestamps (first col. host time, second col.
                                timestamps)

"""
from metavision_core.event_io import EventsIterator

import argparse
import csv
import statistics
from pathlib import Path

import numpy as np

# Microseconds per second. The EVK4 reports event timestamps in microseconds, so this is the
# scale factor between the camera's timestamp domain and host wall-clock seconds.
US_PER_S = 1_000_000

# BSC203-specific parameters (for converting raw stepper counts --> LP angle in degrees)
MOTOR_STAGE_RATIO = 66
MOTOR_FREV_STEP = 409_600

# LP angle offset (LP zero angle in the stage's frame, determined via calibration). Currently not
# applied -- see convert_positions().
LP_ANGLE_OFFSET = 51.15

# Default EventsIterator slice size, in microseconds.
DEFAULT_DELTA_T = 1_000_000

# Filename suffix --> key each scene file is looked up by. Exactly one file per suffix is expected.
SCENE_FILE_SUFFIXES = {
    'rotation.raw': 'rotation',
    'static.raw': 'static',
    'positions.npy': 'positions',
    'ts_samples.npy': 'ts_samples',
    'other_data.csv': 'other_data',
}

def find_scene_files(scene_dir) -> dict:
    """
    Locates the five per-recording files in a scene directory, matched by filename suffix.

    Args:
        -   scene_dir: Directory holding one bias configuration's recording

    Returns:
        Dict mapping each value in SCENE_FILE_SUFFIXES to that file's Path.

    Raises:
        ValueError if any expected file is missing, or if a suffix matches more than one file.
    """
    scene_path = Path(scene_dir)
    found = {}
    for suffix, key in SCENE_FILE_SUFFIXES.items():
        matches = sorted(scene_path.glob(f'*{suffix}'))
        if len(matches) > 1:
            raise ValueError(f"Expected one '*{suffix}' file in {scene_dir}, found {len(matches)}.")
        if matches:
            found[key] = matches[0]

    missing = [suffix for suffix, key in SCENE_FILE_SUFFIXES.items() if key not in found]
    if missing:
        raise ValueError(f"Missing expected file(s) in {scene_dir}: {', '.join(missing)}")

    return found

def load_scene_metadata(csv_path) -> tuple:
    """
    Reads the start angle and period count recorded alongside a scene.

    The csv is written with exactly one data row, so only the first row is read.

    Returns:
        (start_angle in deg, num_periods)

    Raises:
        ValueError if the file has no data rows.
    """
    with open(csv_path, mode='r', encoding='utf-8', newline='') as file:
        row = next(csv.DictReader(file), None)
    if row is None:
        raise ValueError(f"{csv_path} contains no data rows.")

    # csv values are read as strings; cast to the types the angle arithmetic expects.
    return float(row['start_angle']), int(row['num_periods'])

def convert_positions(positions: np.ndarray, ts_samples: np.ndarray) -> np.ndarray:
    """
    Converts timestamps and positions as a pre-processing step.
    1. Host time --> EVS time
    2. Stepper position --> LP angle (in deg)

    In addition, duplicate positions are removed.
    """

    if len(ts_samples) == 0 or len(positions) == 0:
        raise ValueError("positions and/or ts_samples is empty. Nothing to convert.")

    # Copy, since the columns below are overwritten in place.
    position_arr = np.array(positions)      # Should be shape (num_positions, 2)

    # EVS time. offset is in seconds: host clock minus event clock. Subtracting it maps host time
    # into the event clock's domain (still seconds), so scale back up to microseconds to match the
    # units of the 't' field on the event arrays.
    offset = statistics.median(host_t - event_ts / US_PER_S for host_t, event_ts in ts_samples)
    position_arr[:,0] = (position_arr[:,0] - offset) * US_PER_S

    # LP angle (in deg)
    position_arr[:,1] = (position_arr[:,1] * 360) / (MOTOR_STAGE_RATIO * MOTOR_FREV_STEP)
    # position_arr[:,1] -= LP_ANGLE_OFFSET
    # Unwrap in case the logged angle wraps
    position_arr[:,1] = np.unwrap(position_arr[:,1], period=360)
    # Remove duplicate positions
    _, unique_indices = np.unique(position_arr[:,1], return_index=True)
    # Assuming time column was sorted, this ensures that time column of new filtered array is
    #   sorted also
    position_arr = position_arr[np.sort(unique_indices)]

    return position_arr

def convert_raw_events(input_raw_path, delta_t: int = DEFAULT_DELTA_T) -> np.ndarray:
    """
    Convert raw events file to numpy array using EventsIterator
    EVK4 should natively output time-sorted events

    Output:
        Metavision structured array with fields 't' (microseconds), 'x', 'y', and 'p'

    Notes:
        - Types should be recast before writing to .h5 file
        - Timestamps should remain unmodified to match format used in positions array
    """

    mv_iterator = EventsIterator(input_path=str(input_raw_path), delta_t=delta_t,
                                 do_time_shifting=False)
    chunks = []

    for evs in mv_iterator:
        if len(evs) == 0:
            continue
        chunks.append(evs)

    events = np.concatenate(chunks, axis=0)

    return events

def long_dft_roi(events: np.ndarray, roi: dict):
    """
    Computes 1-D DFT of event time series within a specified ROI.

    Input:
        events: Structured event array with fields 't', 'x', 'y', 'p'
        roi:    Dict specifying ROI bounds

    Returns:
        on_dft: DFT of ON events
        off_dft: DFT of OFF events

    Notes:
        1. ROI should be chosen such that pixels receive approx. uniform polarization.
        2. ROI pixels are spatially collapsed and treated as a single pixel.
        3. Output is used for diagnostic purposes only.
    """

    raise NotImplementedError

def split_on_off(events):
    """
    Separate an event array into ON and OFF event arrays.
    """
    return events[events['p'] == 1], events[events['p'] == 0]

def patch_mask(events: np.ndarray, patch_x: int, patch_y: int, patch_size: int) -> np.ndarray:
    """
    Boolean mask selecting the events that fall inside a square patch.

    The patch covers x in [patch_x, patch_x + patch_size) and y in [patch_y, patch_y + patch_size).
    Each event array needs its own mask, since masks are indexed by event, not by pixel.
    """
    return ((events['x'] >= patch_x) & (events['x'] < patch_x + patch_size)
            & (events['y'] >= patch_y) & (events['y'] < patch_y + patch_size))

def noise_rates(static_patch: np.ndarray, duration_s: float, num_pixels: int) -> tuple:
    """
    Per-pixel ON and OFF noise rates, in events / (px * sec), from a no-rotation recording.

    Args:
        -   static_patch: Events from the static recording, already restricted to one patch
        -   duration_s: Length of the static recording. A property of the recording as a whole,
            so it should be measured on the full array rather than on the patch, which may be
            quiet enough that its first and last events understate the window.
        -   num_pixels: Number of pixels in the patch
    """
    on_noise, off_noise = split_on_off(static_patch)
    return (on_noise.shape[0] / (duration_s * num_pixels),
            off_noise.shape[0] / (duration_s * num_pixels))

def estimate_threshold_ratio(*, on_count, off_count, on_noise_rate, off_noise_rate, duration):
    """
    Estimate the contrast threshold ratio by subtracting polarity-specific noise estimates from ON
    and OFF event counts and dividing.

    Args:
        -   on_count, off_count: Total ON and OFF event counts (per pixel)
        -   on_noise_rate, off_noise_rate: Estimated ON and OFF noise rates (events / (px * sec))
        -   duration: Duration that ON and OFF events were collected over (sec)

    This estimates theta_ON / theta_OFF.

    Returns NaN when the noise-corrected ON count is non-positive, i.e. the patch produced no
    more ON events than the noise estimate alone accounts for.

    Keyword-only, because every argument is a bare float and a transposed pair would otherwise
    produce a plausible but wrong number with no error.
    """
    on_signal = on_count - on_noise_rate * duration
    off_signal = off_count - off_noise_rate * duration
    if on_signal <= 0:
        return float('nan')
    return off_signal / on_signal

def compute_period_edges(start_angle: float, num_periods: int,
                         positions_arr: np.ndarray) -> tuple:
    """
    LP angle at the boundary of each 180 deg period, and the time spent inside each period.

    Args:
        -   start_angle: LP angle at the start of the first period (deg)
        -   num_periods: Number of 180 deg periods in the recording
        -   positions_arr: (num_positions, 2) array of (EVS time in us, LP angle in deg)

    Returns:
        (period_edges, period_durations), of length num_periods + 1 and num_periods respectively.
        Durations are in seconds, matching the units used for noise rates.

    Notes:
        - positions_arr must NOT be trimmed to [start_angle, end_angle]. np.interp clamps queries
          that fall outside its sample range instead of extrapolating, so trimming would both
          leave the final period edge unbracketed and collapse every out-of-range event onto an
          edge angle. The recording deliberately over-ranges the angles of interest on both sides
          so that every edge is bracketed by real samples.
    """
    period_edges = start_angle + 180.0 * np.arange(num_periods + 1)
    period_edge_times = np.interp(period_edges, positions_arr[:,1], positions_arr[:,0])
    return period_edges, np.diff(period_edge_times) / US_PER_S      # us --> sec

def build_phase_histograms(on_phases: np.ndarray, off_phases: np.ndarray,
                           period_edges: np.ndarray, num_bins: int) -> np.ndarray:
    """
    Per-period ON and OFF phase histograms.

    Returns:
        (num_periods, 2, num_bins) array. Along axis 1, index 0 is ON and index 1 is OFF.

    Notes:
        - Phases falling outside a period's angle range are discarded by np.histogram's range
          argument, which is what excludes the recording's over-ranged lead-in and tail events.
    """
    num_periods = len(period_edges) - 1
    histograms = np.zeros((num_periods, 2, num_bins))

    for i in range(num_periods):
        period_range = (period_edges[i], period_edges[i+1])
        histograms[i,0], _ = np.histogram(on_phases, bins=num_bins, range=period_range)
        histograms[i,1], _ = np.histogram(off_phases, bins=num_bins, range=period_range)

    return histograms

def evaluate_patch(rotation_events: np.ndarray, static_events: np.ndarray,
                   positions_arr: np.ndarray, patch: tuple, patch_size: int,
                   period_edges: np.ndarray, period_durations: np.ndarray,
                   num_bins: int) -> dict:
    """
    Computes bias metrics for one square patch.

    Args:
        -   rotation_events, static_events: Full-sensor structured event arrays
        -   positions_arr: (num_positions, 2) array of (EVS time in us, LP angle in deg)
        -   patch: (x, y) origin of the patch
        -   patch_size: Side length of the patch, in pixels
        -   period_edges, period_durations: As returned by compute_period_edges()
        -   num_bins: Number of phase bins per 180 deg period

    Returns:
        Dict with:
            phase_histograms: (num_periods, 2, num_bins) per-period ON/OFF counts
            pooled_histogram: (2, num_bins), the same counts summed across periods
            threshold_ratios: Per-period contrast threshold ratio estimates
            on_noise_rate, off_noise_rate: Per-pixel noise rates (events / (px * sec))
    """
    patch_x, patch_y = patch
    num_pixels = patch_size ** 2

    static_patch = static_events[patch_mask(static_events, patch_x, patch_y, patch_size)]
    rotation_patch = rotation_events[patch_mask(rotation_events, patch_x, patch_y, patch_size)]

    # Attach an LP angle (phase) to each rotation event
    rotation_phases = np.interp(rotation_patch['t'], positions_arr[:,0], positions_arr[:,1])
    on_phases = rotation_phases[rotation_patch['p'] == 1]
    off_phases = rotation_phases[rotation_patch['p'] == 0]

    # Noise counts come from the patch; the duration is measured on the full static recording.
    static_duration = (static_events['t'][-1] - static_events['t'][0]) / US_PER_S
    on_noise_rate, off_noise_rate = noise_rates(static_patch, static_duration, num_pixels)

    histograms = build_phase_histograms(on_phases, off_phases, period_edges, num_bins)

    # Estimate threshold ratio, one per period, from per-pixel counts
    threshold_ratios = [
        estimate_threshold_ratio(on_count=histograms[i,0].sum() / num_pixels,
                                 off_count=histograms[i,1].sum() / num_pixels,
                                 on_noise_rate=on_noise_rate,
                                 off_noise_rate=off_noise_rate,
                                 duration=period_durations[i])
        for i in range(len(period_durations))
    ]

    return {
        'phase_histograms': histograms,
        'pooled_histogram': histograms.sum(axis=0),     # (2, num_bins)
        'threshold_ratios': threshold_ratios,
        'on_noise_rate': on_noise_rate,
        'off_noise_rate': off_noise_rate,
    }

def evaluate_scene(scene_dir, patches: list, patch_size: int, num_bins: int,
                   delta_t: int = DEFAULT_DELTA_T) -> list:
    """
    Runs the full evaluation for one bias configuration's recording directory.

    Args:
        -   scene_dir: Directory holding one bias configuration's recording
        -   patches: List of (x, y) patch origins to evaluate
        -   patch_size: Side length of each patch, in pixels
        -   num_bins: Number of phase bins per 180 deg period
        -   delta_t: EventsIterator slice size, in microseconds

    Returns:
        One metrics dict per entry in patches (see evaluate_patch).
    """
    scene_files = find_scene_files(scene_dir)
    start_angle, num_periods = load_scene_metadata(scene_files['other_data'])

    # --- PRE-PROCESSING ---

    positions = np.load(scene_files['positions'])
    ts_samples = np.load(scene_files['ts_samples'])
    positions_arr = convert_positions(positions, ts_samples)
    # Note: From this point on, positions_arr values are treated as exactly correct

    # Sanity check: Are positions strictly increasing?
    # axis=0 differences down rows; the outer axis=0 reduces to one bool per column.
    positions_sorted = np.all(np.diff(positions_arr, axis=0) > 0, axis=0)
    print(f"positions_sorted (time, angle): {positions_sorted}")

    # Load events
    rotation_events = convert_raw_events(scene_files['rotation'], delta_t=delta_t)
    static_events = convert_raw_events(scene_files['static'], delta_t=delta_t)

    # Trim events as a safeguard against any artifacts due to recording start
    static_events = static_events[static_events['t'] >= static_events['t'][0] + US_PER_S]

    period_edges, period_durations = compute_period_edges(start_angle, num_periods, positions_arr)

    return [evaluate_patch(rotation_events, static_events, positions_arr, patch, patch_size,
                           period_edges, period_durations, num_bins)
            for patch in patches]

def main(args):

    num_bins = 360      # Number of bins in a 180 deg rotation

    # ROIs are defined manually using registered GT FLIR data. Each entry is a patch origin (x, y).
    patch_size = 8
    high_dolp_patches = [(0, 0)]

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # TODO: Loop over every bias config directory rather than evaluating a single one
    patch_results = evaluate_scene(args.input, high_dolp_patches, patch_size, num_bins)

    # --- PROCESSING ---
    # Metrics to report:
    #   - Signal rate balance (use k=1 fundamentals from ON / OFF phase histograms)
    #   -
    # Everything below should be performed separately for high-DoLP and low-DoLP ROIs.

    # Build long-series DFT as diagnostic

    raise NotImplementedError

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reports bias config metrics given an event file.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-i', '--input', required=True,
                        help="Scene-specific input directory. Should include two .raw, one .csv," \
                        "and two .npy files.")
    parser.add_argument(
        '-o', '--output-dir', required=True,
                        help="Output directory for results.")

    args = parser.parse_args()
    main(args)
