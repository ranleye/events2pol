"""
Script for evaluating bias sweep recordings.

Reads rotation/static events from either format: .hdf5 (flat V2E-style schema, full sensor
resolution, absolute device-clock timestamps -- see raw_to_hdf5_sweep.py, which converts .raw to
this with no crop and no other loss of information) or the original .raw sweep_bias_configs.py
records directly. A sweep converted incrementally by raw_to_hdf5_sweep.py can have both formats
present at once -- even within one configuration, since its rotation and static recordings are
converted independently -- so format is decided per file, not per scene or per sweep.

The Metavision SDK is only needed, and only imported, when a .raw file is actually encountered
(see load_raw_events()); a scene whose files are both already .hdf5 needs no SDK installed.

Input:
    - Scene directory containing:
        - *rotation.hdf5 or *rotation.raw  --> Full, uncut events file recorded while the stage
                                               rotates
        - *static.hdf5 or *static.raw      --> Events recorded with no rotation, used as a noise
                                               reference
        - *other_data.csv                  --> Start angle (deg) and number of 180 deg periods
        - *positions.npy                   --> Array of raw position data (first col. host time,
                                               second col. position)
        - *ts_samples.npy                  --> Array of event timestamps (first col. host time,
                                               second col. timestamps)

"""
import argparse
import csv
import statistics
from pathlib import Path

import h5py
import numpy as np

# Microseconds per second. The EVK4 reports event timestamps in microseconds, so this is the
# scale factor between the camera's timestamp domain and host wall-clock seconds.
US_PER_S = 1_000_000

# EVT3 encodes event times in a 24-bit microsecond field, so the encoded time wraps every 2**24 us
# (~16.78 s). A decoder recovers absolute time by counting those wraps as it goes, and that count
# lives only in the decoder's state -- it is never written to the file. See convert_positions().
EVT3_WRAP_US = 2 ** 24

# BSC203-specific parameters (for converting raw stepper counts --> LP angle in degrees)
MOTOR_STAGE_RATIO = 66
MOTOR_FREV_STEP = 409_600

# LP angle offset (LP zero angle in the stage's frame, determined via calibration). Currently not
# applied -- see convert_positions().
LP_ANGLE_OFFSET = 51.15

# Default EventsIterator slice size, in microseconds.
DEFAULT_DELTA_T = 1_000_000

# Maximum tolerable event rate, in events per second. A recording that exceeds this is treated as
# unusable, and its bias configuration is skipped.
MAX_EVENT_RATE = 100_000_000

# Lowest harmonic included in the noise-floor estimate. k=0 is DC and k=1 is the fundamental the
# metrics are about. k=2 and k=3 are excluded as well, because a mis-estimated threshold ratio and
# a non-uniform stage velocity both distort the waveform in ways that put real (non-noise) power
# into the low harmonics.
FLOOR_K_MIN = 4

class EventRateExceeded(Exception):
    """
    Raised when a recording's event rate exceeds MAX_EVENT_RATE.

    Carries the measured rate and the offending file so the caller can report which recording was
    skipped. Raised rather than exiting so that the decision to skip or stop belongs to the
    caller, not to the reader.
    """
    def __init__(self, rate: float, path):
        self.rate = rate
        self.path = Path(path)
        super().__init__(f"Event rate exceeds {MAX_EVENT_RATE / 1e6:.0f} MEv/s "
                         f"(measured {rate:.3e} events/s in {self.path.name}).")

# Filename suffix(es) each scene file is looked up by, keyed by role. 'rotation' and 'static'
# accept either a .hdf5 (converted, by raw_to_hdf5_sweep.py) or a .raw (not yet converted) file --
# exactly one of the two is expected per role, not both. The other three roles have one suffix
# each, as before.
SCENE_FILE_SUFFIXES = {
    'rotation': ('rotation.hdf5', 'rotation.raw'),
    'static': ('static.hdf5', 'static.raw'),
    'positions': ('positions.npy',),
    'ts_samples': ('ts_samples.npy',),
    'other_data': ('other_data.csv',),
}

def find_scene_files(scene_dir) -> dict:
    """
    Locates the five per-recording files in a scene directory, matched by filename suffix.

    Args:
        -   scene_dir: Directory holding one bias configuration's recording

    Returns:
        Dict mapping each key in SCENE_FILE_SUFFIXES to that file's Path.

    Raises:
        ValueError if any expected file is missing, if a suffix matches more than one file, or if
        both a .raw and a .hdf5 candidate are present for the same role.
    """
    scene_path = Path(scene_dir)
    found = {}
    for key, suffixes in SCENE_FILE_SUFFIXES.items():
        role_matches = []
        for suffix in suffixes:
            matches = sorted(scene_path.glob(f'*{suffix}'))
            if len(matches) > 1:
                raise ValueError(f"Expected one '*{suffix}' file in {scene_dir}, found {len(matches)}.")
            role_matches.extend(matches)
        if len(role_matches) > 1:
            raise ValueError(
                f"Found both {[m.name for m in role_matches]} in {scene_dir} -- expected only one "
                f"'{key}' file (either .raw or .hdf5, not both).")
        if role_matches:
            found[key] = role_matches[0]

    missing = [key for key in SCENE_FILE_SUFFIXES if key not in found]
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

def convert_positions(positions: np.ndarray, ts_samples: np.ndarray,
                      event_ts_range: tuple) -> np.ndarray:
    """
    Converts timestamps and positions as a pre-processing step.
    1. Host time --> EVS time, in the recorded file's timestamp domain
    2. Stepper position --> LP angle (in deg)

    In addition, duplicate positions are removed.

    Args:
        -   positions: (num_positions, 2) array of (host time, raw stepper position)
        -   ts_samples: (num_samples, 2) array of (host time, event timestamp in us)
        -   event_ts_range: (first, last) event timestamp of the rotation recording, as read with
            do_time_shifting=False

    Raises:
        ValueError if positions or ts_samples is empty, or if the wrap count cannot be recovered
        consistently (see below).

    Notes:
        - ts_samples timestamps are produced by the live decoder, which had been counting EVT3
          wraps ever since the device started streaming. Logging writes the encoded bytes from the
          point recording began, so a fresh decoder reading that file starts its wrap counter at
          zero and reports every event n * EVT3_WRAP_US earlier than the live decoder did. n is
          not recorded anywhere, which is why it has to be recovered here.
        - Recovering it is possible because the two clocks can only differ by a whole number of
          wraps. The ratio's fractional part is the sub-wrap lag between whichever two instants
          are being compared, and rounding discards it.
        - n is computed independently from the first and last event, and the two must agree. The
          failure this guards against is silent: an uncorrected offset makes np.interp clamp every
          event onto an end of the position series, which yields empty phase histograms rather
          than an error.
        - The correction is applied to the positions rather than to the events, because the two
          series only need to share a domain and the position series is orders of magnitude
          smaller.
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

    # Recover the wrap count and move the positions from the live decoder's clock into the file's.
    # Logging starts before the first ts_sample is taken and stops after the last, so the file
    # brackets the ts_samples series: the first difference below sits just above n whole wraps and
    # the second just below it, and both round to n.
    first_event_ts, last_event_ts = (float(t) for t in event_ts_range)
    n_from_first = round((float(ts_samples[0,1]) - first_event_ts) / EVT3_WRAP_US)
    n_from_last = round((float(ts_samples[-1,1]) - last_event_ts) / EVT3_WRAP_US)

    if n_from_first != n_from_last:
        raise ValueError(
            f"Inconsistent EVT3 wrap count: {n_from_first} from the first event, "
            f"{n_from_last} from the last. The position series and the recording may not "
            f"correspond to each other.")
    if n_from_first < 0:
        raise ValueError(
            f"Recovered a negative EVT3 wrap count ({n_from_first}). The file's decoder cannot "
            f"be ahead of the live one, so the position series and the recording may not "
            f"correspond to each other.")

    if n_from_first:
        print(f"convert_positions: correcting for {n_from_first} EVT3 timestamp wrap(s) "
              f"({n_from_first * EVT3_WRAP_US / US_PER_S:.3f} s).")
    position_arr[:,0] -= n_from_first * EVT3_WRAP_US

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

# Structured dtype matching what metavision_core.event_io.EventsIterator used to yield (see
# "Event array layout" in docs/src_overview.md): x/y uint16, p int16, t int64. Downstream code
# (patch_mask, split_on_off, convert_positions, ...) indexes events by these field names, so
# reconstructing this exact layout from the flat hdf5 schema keeps that code unchanged.
EVENT_DTYPE = np.dtype([('x', np.uint16), ('y', np.uint16), ('p', np.int16), ('t', np.int64)])

def load_hdf5_events(input_hdf5_path, delta_t: int = DEFAULT_DELTA_T) -> np.ndarray:
    """
    Reads a flat V2E-schema event .hdf5 file, as written by raw_to_hdf5_sweep.py: single 'events'
    dataset, shape (N,4) uint32, columns [t_us, x, y, p], full sensor resolution, absolute
    device-clock timestamps (do_time_shifting=False -- the same convention load_raw_events() uses,
    so convert_positions()'s EVT3 wrap correction against ts_samples.npy works the same regardless
    of which format a scene's files are in).

    Output:
        Structured array with fields 't', 'x', 'y', 'p' (EVENT_DTYPE) -- the same fields
        load_raw_events() produces (by field name; the concrete dtype differs), so every
        downstream function (patch_mask, split_on_off, convert_positions, ...) needs no change.

    Raises:
        EventRateExceeded if any delta_t-sized time window's event rate is above MAX_EVENT_RATE.

    Notes:
        - load_raw_events() rejects an oversized recording mid-read, before the full array is ever
          held in memory, because EventsIterator streams a .raw file in delta_t slices. h5py has
          no comparable partial-read path for a gzip-compressed dataset without decompressing the
          whole chunk anyway, so this reads the full array first and applies the same rate gate
          afterwards, bucketing the (already time-sorted) events into delta_t windows aligned to
          absolute multiples of delta_t -- matching the alignment EventsIterator's own slicing
          uses (see "Live iterator slices are aligned to absolute multiples of delta_t" in
          docs/src_overview.md), so the gate's behavior, including a possibly-short and therefore
          rate-understating final window, is unchanged.
    """
    with h5py.File(input_hdf5_path, 'r') as f:
        raw = f['events'][:]

    t = raw[:, 0].astype(np.int64)

    if len(t) > 0:
        slice_seconds = delta_t / US_PER_S
        first_bin_start = (int(t[0]) // delta_t) * delta_t
        bin_edges = np.arange(first_bin_start, int(t[-1]) + delta_t, delta_t)
        bin_indices = np.searchsorted(t, bin_edges)
        rates = np.diff(bin_indices) / slice_seconds
        if np.any(rates > MAX_EVENT_RATE):
            raise EventRateExceeded(float(rates.max()), input_hdf5_path)

    events = np.empty(len(t), dtype=EVENT_DTYPE)
    events['t'] = t
    events['x'] = raw[:, 1].astype(np.uint16)
    events['y'] = raw[:, 2].astype(np.uint16)
    events['p'] = raw[:, 3].astype(np.int16)
    return events

def load_raw_events(input_raw_path, delta_t: int = DEFAULT_DELTA_T) -> np.ndarray:
    """
    Reads a .raw recording directly, for a bias-sweep configuration raw_to_hdf5_sweep.py hasn't
    converted to .hdf5 yet.

    Imports the Metavision SDK here rather than at module level, so a scene whose files are
    already both .hdf5 -- the common case once a sweep is fully converted -- needs no SDK
    installed. See the module docstring.

    Output: EVK4 should natively output time-sorted events; returns a Metavision structured array
    with fields 't' (microseconds), 'x', 'y', and 'p' -- field-name-compatible with EVENT_DTYPE,
    which is what every downstream function actually relies on.

    Raises:
        EventRateExceeded if any slice's event rate is above MAX_EVENT_RATE. Checked per slice,
        before the full array is built, exactly as load_hdf5_events() aims to reproduce for a
        converted file (see its docstring) -- a .raw file can still be streamed directly, so no
        reproduction is needed here.
    """
    from metavision_core.event_io import EventsIterator

    mv_iterator = EventsIterator(input_path=str(input_raw_path), delta_t=delta_t,
                                 do_time_shifting=False)
    chunks = []
    # Each slice spans delta_t microseconds, so its event count converts straight to a rate.
    slice_seconds = delta_t / US_PER_S

    for evs in mv_iterator:
        if len(evs) == 0:
            continue
        # The final slice may be shorter than delta_t, which can only understate its rate, so this
        # cannot raise on a recording that is actually within range.
        rate = len(evs) / slice_seconds
        if rate > MAX_EVENT_RATE:
            raise EventRateExceeded(rate, input_raw_path)
        chunks.append(evs)

    return np.concatenate(chunks, axis=0)

def load_events(path, delta_t: int = DEFAULT_DELTA_T) -> np.ndarray:
    """
    Reads one recording's events, dispatching on file extension: '.hdf5' via load_hdf5_events(),
    '.raw' via load_raw_events(). find_scene_files() resolves 'rotation'/'static' to whichever of
    the two is present, so this is what lets evaluate_scene() stay agnostic to which format a
    given configuration -- or even a given file within one configuration -- happens to be in.
    """
    path = Path(path)
    if path.suffix == '.hdf5':
        return load_hdf5_events(path, delta_t=delta_t)
    if path.suffix == '.raw':
        return load_raw_events(path, delta_t=delta_t)
    raise ValueError(f"Unrecognized event file extension: '{path}'")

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

def reconstruct_log_intensity(histogram: np.ndarray, threshold_ratio: float) -> tuple:
    """
    Reconstructs one rotation's log-intensity waveform from its ON/OFF phase histograms.

    Each ON event means the log intensity rose by the ON contrast threshold, each OFF event that
    it fell by the OFF threshold, so the running sum of (theta_ON * ON - theta_OFF * OFF) per bin
    recovers the waveform up to an additive constant.

    Args:
        -   histogram: (2, num_bins) counts for one rotation. Index 0 is ON, index 1 is OFF.
        -   threshold_ratio: theta_ON / theta_OFF for this rotation, as returned by
            estimate_threshold_ratio().

    Returns:
        (log_intensity, residual, residual_norm), or (None, nan, nan) when threshold_ratio is not
        finite, so the caller can drop that rotation rather than propagate a NaN waveform.

        -   log_intensity: (num_bins,) closed waveform
        -   residual: Non-closure measured before detrending, in the waveform's own units
        -   residual_norm: abs(residual) divided by the closed waveform's standard deviation

    Notes:
        - Only the threshold ratio is needed, not the thresholds themselves. Writing
          theta_ON = alpha * r and theta_OFF = alpha, alpha multiplies the whole waveform and so,
          by linearity, every DFT coefficient. Both metrics downstream are ratios of DFT
          quantities, so alpha cancels and is simply dropped here.
        - residual is reported because it is not guaranteed to be zero even though
          estimate_threshold_ratio() is derived from the closure condition: that estimate uses
          noise-corrected counts, while the histogram holds raw counts. A large residual therefore
          marks a patch where the noise correction is doing much of the work.
        - residual on its own carries the unknown scale alpha, so it is not comparable between
          patches or bias configurations. residual_norm is, which is why both are returned.
    """
    # NaN arrives from estimate_threshold_ratio() when a patch produced no more ON events than
    # its noise estimate accounts for. There is no waveform to build in that case.
    if not np.isfinite(threshold_ratio):
        return None, float('nan'), float('nan')

    num_bins = histogram.shape[1]

    # Per-bin change in log intensity.
    increments = threshold_ratio * histogram[0] - histogram[1]
    log_intensity = np.cumsum(increments)

    # Captured before the detrend below absorbs it.
    residual = float(log_intensity[-1])

    # Enforce closure: over a full 180 deg period the scene returns to its starting polarization
    # state, so the waveform must return to its starting value. Subtracting a ramp that reaches
    # exactly `residual` over the num_bins samples removes the accumulated drift.
    #
    # arange(1, num_bins + 1) rather than arange(num_bins) because cumsum's first element already
    # contains one increment, so sample j sits j+1 increments into the period. This makes the
    # sequence exactly circular, which matters: the whitening weight in noise_floor() is derived
    # from a circular first-difference identity that only holds for a genuinely periodic waveform.
    log_intensity = log_intensity - np.arange(1, num_bins + 1) * (residual / num_bins)

    waveform_scale = log_intensity.std()
    residual_norm = abs(residual) / waveform_scale if waveform_scale > 0 else float('nan')

    return log_intensity, residual, residual_norm

def stability_q(c1: np.ndarray) -> float:
    """
    Shot-to-shot stability of the fundamental DFT coefficient. Lower is better.

    Q = std(c1) / abs(mean(c1)), a coefficient of variation: scatter over signal, essentially an
    inverse SNR.

    Args:
        -   c1: 1-D complex array with one fundamental coefficient per single-shot measurement,
            such as the rotations of a single patch

    Returns:
        Q, or NaN if fewer than two measurements are available.

    Notes:
        - np.std on a complex array computes sqrt(sum(abs(x - mean)**2) / (N - ddof)) internally
          and returns a real number, so no explicit mean subtraction is needed.
        - The denominator is abs(mean(c1)), the magnitude of the coherent mean, rather than the
          mean of the magnitudes. Averaging coherently means phase scatter shrinks it, which is
          the intended behaviour: phase instability genuinely degrades the measurement, and using
          the mean of magnitudes would hide exactly what Q exists to catch.
    """
    if len(c1) < 2:
        return float('nan')
    return float(np.std(c1, ddof=1) / np.abs(c1.mean()))

def pooled_relative_q(c1: np.ndarray) -> tuple:
    """
    Shot-to-shot stability pooled over a grid of single-shot measurements. Lower is better.

    Each measurement is expressed relative to its own patch's coherent mean before pooling, so
    that systematic differences between patches do not count as scatter.

    Args:
        -   c1: (num_patches, num_periods) complex array, NaN where a measurement is unusable

    Returns:
        (Q, dof). dof is the number of complex degrees of freedom the estimate rests on, which the
        caller needs in order to state Q's own uncertainty. Q is NaN and dof is 0 when no patch
        has two usable measurements.

    Notes:
        - For patch p with mean m_p, each sample becomes e_pr = c_pr / m_p - 1. Dividing by a
          complex number removes both that patch's signal magnitude (DoLP times intensity) and its
          phase (AoP), leaving the fractional deviation of one shot from its own patch's mean.
          Q is then sqrt(sum(abs(e)**2) / dof).
        - dof is sum over patches of (valid measurements - 1), because one complex mean is
          estimated per patch. Substituting the per-patch definition of Q shows that Q**2 is the
          mean of the per-patch Q**2 values weighted by each patch's own degrees of freedom, which
          is the pooled standard deviation of analysis of variance. A patch with one usable
          measurement therefore contributes nothing to either sum, and one with none is ignored.
        - Because the residuals are fractional, pooling them assumes the patches have comparable
          relative scatter, which means comparable signal strength. Patches in a set do not have
          to share an AoP for this to hold, but they should share a DoLP range.
        - A patch whose coherent mean is zero would divide by zero, so it is left out. This
          requires exactly zero and is not the same as a weak patch, whose small mean legitimately
          produces large relative scatter.
    """
    squared_residuals = 0.0
    dof = 0

    for row in c1:
        samples = row[np.isfinite(row)]
        if samples.size < 2:
            continue
        mean = samples.mean()
        if mean == 0:
            continue
        squared_residuals += float((np.abs(samples / mean - 1.0) ** 2).sum())
        dof += samples.size - 1

    if dof < 1:
        return float('nan'), 0
    return float(np.sqrt(squared_residuals / dof)), dof

def noise_floor(spectrum: np.ndarray, k_min: int = FLOOR_K_MIN) -> float:
    """
    Estimates the noise power at the fundamental, from the harmonics above the signal.

    Args:
        -   spectrum: rfft of one rotation's reconstructed log-intensity waveform
        -   k_min: Lowest harmonic included in the estimate

    Returns:
        Estimated mean noise power at k=1, in the same units as abs(spectrum)**2.

    Notes:
        - The waveform is a running sum, and summation is the filter H(z) = 1 / (1 - 1/z). Its
          squared magnitude response is abs(1 - exp(-2j*pi*k/B))**2 = 4 * sin(pi*k/B)**2, so the
          per-bin counting noise, which is close to white, is shaped into a random walk with a
          1/k**2 spectrum. Taking a flat median over high harmonics would therefore measure the
          floor where the summation has suppressed it most: at B=360 the weight differs by a
          factor of roughly 13000 between k=1 and k=B/2.
        - Multiplying by that same weight undoes the shaping and recovers the flat increment
          spectrum, so the median is estimating one well-defined quantity. Dividing by the weight
          at k=1 then refers the result back to the harmonic the signal occupies.
        - The 1/ln(2) factor converts a median to a mean: for real and imaginary parts that are
          independent zero-mean Gaussians, abs(spectrum[k])**2 is exponentially distributed, and
          an exponential's median is ln(2) times its mean. That identity needs the values being
          medianed to be identically distributed, which they are only after whitening, so the two
          corrections are not independent of each other.
        - The median, rather than the mean, keeps a single contaminated harmonic from inflating
          the estimate.
        - B is recovered from the rfft output length, which assumes an even bin count. The bin
          count is set in main() and is even.
    """
    num_bins = 2 * (len(spectrum) - 1)
    k = np.arange(len(spectrum))
    weights = 4.0 * np.sin(np.pi * k / num_bins) ** 2

    band = slice(k_min, len(spectrum))
    whitened_power = np.abs(spectrum[band]) ** 2 * weights[band]

    return float(np.median(whitened_power) / np.log(2) / weights[1])

def snr_single(spectrum: np.ndarray, k_min: int = FLOOR_K_MIN) -> float:
    """
    Single-rotation signal-to-floor ratio: fundamental power over the estimated noise floor.

    Args:
        -   spectrum: rfft of one rotation's reconstructed log-intensity waveform
        -   k_min: Lowest harmonic included in the floor estimate

    A value near 1 means the fundamental is not resolved above the noise for a single rotation.
    """
    return float(np.abs(spectrum[1]) ** 2 / noise_floor(spectrum, k_min))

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

def evaluate_scene(scene_dir, patch_sets: dict, patch_size: int, num_bins: int,
                   delta_t: int = DEFAULT_DELTA_T) -> dict:
    """
    Runs the full evaluation for one bias configuration's recording directory.

    Args:
        -   scene_dir: Directory holding one bias configuration's recording
        -   patch_sets: Dict mapping a set name to a list of (x, y) patch origins. Every patch in a
            set is expected to see the same polarization state.
        -   patch_size: Side length of each patch, in pixels. Shared by every patch in every set.
        -   num_bins: Number of phase bins per 180 deg period
        -   delta_t: EventsIterator slice size, in microseconds

    Returns:
        Dict mapping each set name to a list with one metrics dict per patch (see
        evaluate_patch), in the order the patches were given.

    Raises:
        EventRateExceeded if either recording's event rate is above MAX_EVENT_RATE.
    """
    scene_files = find_scene_files(scene_dir)
    start_angle, num_periods = load_scene_metadata(scene_files['other_data'])

    # Load events. Done before the position pre-processing below so that a recording whose event
    # rate disqualifies it is rejected without any of that work being spent on it first. Each file
    # may independently be .hdf5 or .raw -- see load_events().
    rotation_events = load_events(scene_files['rotation'], delta_t=delta_t)
    static_events = load_events(scene_files['static'], delta_t=delta_t)

    # Trim events as a safeguard against any artifacts due to recording start
    static_events = static_events[static_events['t'] >= static_events['t'][0] + US_PER_S]

    # --- PRE-PROCESSING ---

    positions = np.load(scene_files['positions'])
    ts_samples = np.load(scene_files['ts_samples'])
    # The rotation recording's own timestamps define the domain the positions are mapped into.
    # Events are time-sorted, so the first and last entries bound the file.
    positions_arr = convert_positions(positions, ts_samples,
                                      (rotation_events['t'][0], rotation_events['t'][-1]))
    # Note: From this point on, positions_arr values are treated as exactly correct

    # Sanity check: Are positions strictly increasing?
    # axis=0 differences down rows; the outer axis=0 reduces to one bool per column.
    positions_sorted = np.all(np.diff(positions_arr, axis=0) > 0, axis=0)
    print(f"positions_sorted (time, angle): {positions_sorted}")

    period_edges, period_durations = compute_period_edges(start_angle, num_periods, positions_arr)

    # Sets are only a grouping: each patch is evaluated on its own, and grouping only affects how
    # the results are pooled later in analyze_patch_set().
    return {name: [evaluate_patch(rotation_events, static_events, positions_arr, patch,
                                  patch_size, period_edges, period_durations, num_bins)
                   for patch in patches]
            for name, patches in patch_sets.items()}

def phase_angle_deg(c1):
    """
    Phase angle of a fundamental coefficient, in degrees over [0, 180).

    np.fft.rfft uses exp(-2j*pi*j*k/B). With bin j at angle 180*j/B from the period start, a
    waveform A*cos(2*(theta - phi)) gives c1 = (A*B/2) * exp(-2j*phi), so phi = -angle(c1) / 2.

    This equals the AoP only up to a constant offset and a direction convention, neither of which
    has been calibrated against ground truth yet. Accepts scalars or arrays; NaN stays NaN.
    """
    return (np.rad2deg(-np.angle(c1)) / 2.0) % 180.0

def patch_spectra(patch_metrics: dict, k_min: int = FLOOR_K_MIN) -> dict:
    """
    Reconstructs and transforms every rotation of one patch.

    Args:
        -   patch_metrics: One dict as returned by evaluate_patch()
        -   k_min: Lowest harmonic included in the noise-floor estimate

    Returns:
        Dict of (num_periods,) arrays indexed by rotation, with NaN at rotations whose threshold
        ratio is undefined:
            c1: Complex fundamental coefficient
            snr_single: Single-rotation signal-to-floor ratio
            closure_residuals, closure_residuals_norm: Non-closure before detrending (see
            reconstruct_log_intensity)

    Notes:
        - Arrays are indexed by rotation, with NaN placeholders rather than dropped entries, so
          that the patches of a set can be stacked into a (num_patches, num_periods) grid.
        - Each rotation is reconstructed with its own threshold ratio, so each waveform closes on
          its own counts and the scatter reflects the waveform's shape rather than drift in the
          overall ON/OFF count balance.
    """
    histograms = patch_metrics['phase_histograms']
    num_periods = histograms.shape[0]

    c1 = np.full(num_periods, np.nan, dtype=complex)
    snrs = np.full(num_periods, np.nan)
    residuals = np.full(num_periods, np.nan)
    residuals_norm = np.full(num_periods, np.nan)

    for i, threshold_ratio in enumerate(patch_metrics['threshold_ratios']):
        log_intensity, residual, residual_norm = reconstruct_log_intensity(histograms[i],
                                                                          threshold_ratio)
        if log_intensity is None:
            continue

        spectrum = np.fft.rfft(log_intensity)
        # Index 1 is the fundamental: the polarizer's transmission completes exactly one cycle
        # over the 180 deg period the histogram spans.
        c1[i] = spectrum[1]
        snrs[i] = snr_single(spectrum, k_min)
        residuals[i] = residual
        residuals_norm[i] = residual_norm

    return {
        'c1': c1,
        'snr_single': snrs,
        'closure_residuals': residuals,
        'closure_residuals_norm': residuals_norm,
    }

def analyze_patch_set(set_metrics: list, k_min: int = FLOOR_K_MIN) -> dict:
    """
    Reduces one patch set to the reported bias metrics.

    Every (patch, rotation) pair is one single-shot measurement of the same polarization state,
    and all of them are pooled into one Q and one SNR summary.

    Args:
        -   set_metrics: List of dicts as returned by evaluate_patch(), one per patch in the set
        -   k_min: Lowest harmonic included in the noise-floor estimate

    Returns:
        Dict with:
            c1: (num_patches, num_periods) complex fundamental coefficients, NaN where skipped
            Q: Pooled relative scatter over every valid sample (see pooled_relative_q)
            q_dof: Complex degrees of freedom behind Q
            patch_q: (num_patches,) each patch's own Q across its rotations
            snr_single: (num_patches, num_periods) single-shot SNR, NaN where skipped
            snr_median: Median of snr_single over every valid sample
            closure_residuals, closure_residuals_norm: (num_patches, num_periods), NaN where
            skipped
            n_valid: Number of valid (patch, rotation) samples
            skipped: List of (patch index, rotation index) pairs with an undefined threshold ratio
            set_phase_deg: Phase angle of the coherent mean over every valid sample
            patch_phase_deg: (num_patches,) phase angle of each patch's own coherent mean
            patch_phase_deviation_deg: (num_patches,) patch phase minus set phase, in [-90, 90)

    Notes:
        - Pooling across patches as well as rotations assumes the two are interchangeable sources
          of single-shot scatter. On the recording in data/orig_events/ the patch-to-patch and
          rotation-to-rotation scatter matched and showed no shared per-rotation term; see
          "Experiments to run" in docs/src_overview.md for re-checking this on new data.
        - Q normalizes each patch by its own coherent mean before pooling, so a patch whose AoP or
          brightness differs from the rest of the set does not contribute that difference as
          scatter. What it does require is that the patches have comparable relative scatter,
          meaning a comparable DoLP range. See pooled_relative_q.
        - set_phase_deg and patch_phase_deviation_deg are reported for a different reason: they
          describe how uniform the set's polarization state actually is, which is what the set was
          selected for, and they are what would have to be checked before pooling raw c1 values.
          They no longer affect Q.
        - Every period spans [start_angle + 180*i, start_angle + 180*(i+1)), so bin j of every
          rotation covers the same absolute LP angle modulo 180 deg, which is what makes c1 phases
          comparable across rotations.
    """
    spectra = [patch_spectra(patch_metrics, k_min) for patch_metrics in set_metrics]
    c1 = np.stack([spectrum['c1'] for spectrum in spectra])
    snrs = np.stack([spectrum['snr_single'] for spectrum in spectra])

    # np.isfinite on a complex array is True only where both parts are finite.
    valid = np.isfinite(c1)
    pooled = c1[valid]

    nan = float('nan')
    set_phase = phase_angle_deg(pooled.mean()) if pooled.size else nan
    patch_phase = np.array([phase_angle_deg(row[np.isfinite(row)].mean())
                            if np.isfinite(row).any() else nan
                            for row in c1])
    # Phase angle is periodic in 180 deg, so the difference is wrapped into [-90, 90).
    patch_phase_deviation = (patch_phase - set_phase + 90.0) % 180.0 - 90.0

    q, q_dof = pooled_relative_q(c1)
    # Per patch, for reporting only: shows whether one patch dominates the pooled value.
    patch_q = np.array([stability_q(row[np.isfinite(row)]) for row in c1])

    return {
        'c1': c1,
        'Q': q,
        'q_dof': q_dof,
        'patch_q': patch_q,
        'snr_single': snrs,
        'snr_median': float(np.median(snrs[valid])) if pooled.size else nan,
        'closure_residuals': np.stack([spectrum['closure_residuals'] for spectrum in spectra]),
        'closure_residuals_norm': np.stack([spectrum['closure_residuals_norm']
                                            for spectrum in spectra]),
        'n_valid': int(valid.sum()),
        'skipped': [(int(p), int(r)) for p, r in np.argwhere(~valid)],
        'set_phase_deg': set_phase,
        'patch_phase_deg': patch_phase,
        'patch_phase_deviation_deg': patch_phase_deviation,
    }

def main(args):

    num_bins = 360      # Number of bins in a 180 deg rotation

    # Patch sets are chosen manually from registered GT FLIR data. Each set maps a name to a list
    # of patch origins (x, y) that see the same polarization state; sets are evaluated
    # independently of one another. Origins are in full-sensor coordinates: registered GT is in
    # the 480x640 center crop, whose origin is at (x=320, y=120) on the 1280x720 sensor.
    # All patches share one size, so Q and SNR are comparable across sets and configurations.
    # TODO: Replace the placeholder with real sets, including a low-DoLP set.
    patch_size = 8
    patch_sets = {
        'high_dolp': [(0, 0)],
    }

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # TODO: Loop over every bias config directory rather than evaluating a single one. Once that
    # loop exists, the return below becomes a continue, so one unusable recording skips only its
    # own configuration.
    try:
        set_results = evaluate_scene(args.input, patch_sets, patch_size, num_bins)
    except EventRateExceeded as exc:
        print(f"{exc} Skipping this bias configuration.")
        return

    # --- PROCESSING ---
    # TODO: Write results to args.output_dir as a csv rather than only printing them.

    def finite_summary(values, reduce):
        # Reduces the finite entries of values; NaN if there are none, without numpy's
        # all-NaN warning.
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        return float(reduce(values)) if values.size else float('nan')

    for set_name, set_metrics in set_results.items():
        metrics = analyze_patch_set(set_metrics)
        patches = patch_sets[set_name]
        num_samples = metrics['c1'].size

        print(f"\n=== Set '{set_name}': {len(patches)} patch(es), {patch_size} px square ===")
        print(f"  Samples used        : {metrics['n_valid']} of {num_samples} (patch x rotation)")
        if metrics['skipped']:
            print(f"  Skipped (patch, rot): {metrics['skipped']} (threshold ratio undefined)")

        # Q is a pooled sample standard deviation, so it carries uncertainty of its own. Each
        # complex degree of freedom contributes two real ones, so the relative uncertainty on Q is
        # about 1 / sqrt(4 * dof). This assumes the pooled samples are independent (see
        # analyze_patch_set). Printed so that small differences in Q between bias configurations
        # are not over-read.
        q_dof = metrics['q_dof']
        q_uncertainty = 1.0 / np.sqrt(4 * q_dof) if q_dof else float('nan')

        print(f"  Q                   : {metrics['Q']:.4f}  (lower is better; ~"
              f"{100 * q_uncertainty:.0f}% relative uncertainty at dof={q_dof})")
        print(f"  SNR_single (median) : {metrics['snr_median']:.3f}  (higher is better; ~1 means "
              f"the fundamental is not resolved in a single shot)")
        print(f"  Set phase angle     : {metrics['set_phase_deg']:.2f} deg")

        # One line per patch. 'Q' is that patch's own scatter, and the set's Q is the pooled
        # version of this column, so a single large entry identifies which patch dominates.
        # A large phase deviation means the patch does not share the set's AoP, which no longer
        # affects Q but does mean the set is not the uniform region it was selected to be.
        print(f"  {'origin':>12} {'n':>3} {'Q':>7} {'phase':>7} {'dev':>7} {'SNR med':>8} "
              f"{'max res/RMS':>11} {'r med':>6} {'noise ON / OFF (ev/px/s)':>25}")
        for i, (patch, patch_metrics) in enumerate(zip(patches, set_metrics)):
            n_patch = int(np.isfinite(metrics['c1'][i]).sum())
            print(f"  {str(patch):>12} {n_patch:>3} "
                  f"{metrics['patch_q'][i]:>7.4f} "
                  f"{metrics['patch_phase_deg'][i]:>7.2f} "
                  f"{metrics['patch_phase_deviation_deg'][i]:>+7.2f} "
                  f"{finite_summary(metrics['snr_single'][i], np.median):>8.1f} "
                  f"{finite_summary(metrics['closure_residuals_norm'][i], np.max):>11.3g} "
                  f"{finite_summary(patch_metrics['threshold_ratios'], np.median):>6.3f} "
                  f"{patch_metrics['on_noise_rate']:>12.4g} / "
                  f"{patch_metrics['off_noise_rate']:<10.4g}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reports bias config metrics given an event file.',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        '-i', '--input', required=True,
                        help="Scene-specific input directory. Should include two event files " \
                        "(rotation/static, each either .hdf5 or .raw), one .csv, and two .npy " \
                        "files.")
    parser.add_argument(
        '-o', '--output-dir', required=True,
                        help="Output directory for results.")

    args = parser.parse_args()
    main(args)
