"""
Script for evaluating bias sweep recordings.

Evaluates every configuration directory of a sweep written by sweep_bias_configs.py, for a set
of patch sets chosen with select_patches.py. Reads .raw recordings with the Metavision SDK, so it
must run in the events2pol conda environment.

Only events inside the patch sets' bounding boxes are kept in memory (see
load_raw_events_in_boxes()); a full-sensor rotation recording would otherwise need tens of GB.

Input:
    - Sweep directory with one subdirectory per configuration, each containing:
        - rotation.raw     --> Full, uncut events file recorded while the stage rotates
        - static.raw       --> Events recorded with no rotation, used as a noise reference
        - other_data.csv   --> Start angle (deg), number of 180 deg periods, and the four biases
        - positions.npy    --> Array of raw position data (first col. host time, second col.
                               position)
        - ts_samples.npy   --> Array of event timestamps (first col. host time, second col.
                               timestamps)
    - Patch sets json: {"set name": [[x, y], ...], ...}, origins in full-sensor coordinates
Output (in output_dir):
    - bias_metrics.csv: One row per (configuration, set)
    - arrays/{config}.npz: Per-(patch, rotation) arrays for each configuration that evaluated
      successfully. See write_arrays().
"""

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

# Microseconds per second. The EVK4 reports event timestamps in microseconds, so this is the
# scale factor between the camera's timestamp domain and host wall-clock seconds.
US_PER_S = 1_000_000

# EVT3 encodes event times in a 24-bit microsecond field, so the encoded time wraps every 2**24 us
# (~16.78 s). A decoder recovers absolute time by counting those wraps as it goes, and that count
# lives only in the decoder's state -- it is never written to the file. See convert_positions().
EVT3_WRAP_US = 2**24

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

# A pixel is masked as hot when its ON or OFF count over the rotation periods exceeds this multiple
# of the median count of that polarity over all pixels of its set. On scene_b3 this lies in a wide
# gap between normal and hot pixels for most OFF = -10 and -20 configurations, but at OFF = -30
# some pixels fell between 10x and 20x and some masked pixels were only 20-30x, so there the value
# does affect which pixels are masked. See hot_pixel_masks() and docs/src_overview.md, "Hot pixels".
HOT_PIXEL_FACTOR = 20

# A patch with more than this fraction of its pixels masked is dropped (all its samples NaN).
MAX_MASKED_FRACTION = 0.25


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
        super().__init__(
            f"Event rate exceeds {MAX_EVENT_RATE / 1e6:.0f} MEv/s "
            f"(measured {rate:.3e} events/s in {self.path.name})."
        )


# Filename of each per-configuration file, keyed by role, exactly as sweep_bias_configs.py writes
# them. Matched by exact name rather than by glob, so that other files in the directory (such as
# macOS '._*' metadata files) are never picked up.
SCENE_FILES = {
    "rotation": "rotation.raw",
    "static": "static.raw",
    "positions": "positions.npy",
    "ts_samples": "ts_samples.npy",
    "other_data": "other_data.csv",
}

BIAS_NAMES = ("bias_diff_off", "bias_diff_on", "bias_fo", "bias_hpf")


def find_config_dirs(sweep_dir, pattern: str = "*") -> list:
    """
    Configuration subdirectories of sweep_dir whose names match pattern and that contain
    other_data.csv. sweep_bias_configs.py writes that file last, so its presence means the
    configuration finished recording.
    """
    return sorted(
        d
        for d in Path(sweep_dir).glob(pattern)
        if d.is_dir() and (d / "other_data.csv").is_file()
    )


def find_scene_files(scene_dir) -> dict:
    """
    Locates the five per-recording files in a configuration directory.

    Returns:
        Dict mapping each key in SCENE_FILES to that file's Path.

    Raises:
        ValueError if any expected file is missing.
    """
    scene_path = Path(scene_dir)
    found = {key: scene_path / name for key, name in SCENE_FILES.items()}
    missing = [path.name for path in found.values() if not path.is_file()]
    if missing:
        raise ValueError(
            f"Missing expected file(s) in {scene_dir}: {', '.join(missing)}"
        )
    return found


def load_scene_metadata(csv_path) -> dict:
    """
    Reads the metadata recorded alongside a configuration.

    The csv is written with exactly one data row, so only the first row is read.

    Returns:
        Dict with start_angle (deg, float), num_periods (int), and the four bias values in
        BIAS_NAMES (int).

    Raises:
        ValueError if the file has no data rows.
    """
    with open(csv_path, mode="r", encoding="utf-8", newline="") as file:
        row = next(csv.DictReader(file), None)
    if row is None:
        raise ValueError(f"{csv_path} contains no data rows.")

    # csv values are read as strings; cast to the types the arithmetic expects. Biases go through
    # float first in case pandas wrote them as e.g. '-20.0'.
    metadata = {
        "start_angle": float(row["start_angle"]),
        "num_periods": int(row["num_periods"]),
    }
    for name in BIAS_NAMES:
        metadata[name] = int(float(row[name]))
    return metadata


def convert_positions(
    positions: np.ndarray, ts_samples: np.ndarray, event_ts_range: tuple
) -> np.ndarray:
    """
    Converts timestamps and positions as a pre-processing step.
    1. Host time --> EVS time, in the recorded file's timestamp domain
    2. Stepper position --> LP angle (in deg)

    In addition, duplicate positions are removed.

    Args:
        -   positions: (num_positions, 2) array of (host time, raw stepper position)
        -   ts_samples: (num_samples, 2) array of (host time, event timestamp in us)
        -   event_ts_range: (first, last) event timestamp of the rotation recording, as read with
            do_time_shifting=False. last may be None when only the start of the recording has
            been read; the wrap count then comes from the first event alone, without the
            first/last consistency check below.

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
    position_arr = np.array(positions)  # Should be shape (num_positions, 2)

    # EVS time. offset is in seconds: host clock minus event clock. Subtracting it maps host time
    # into the event clock's domain (still seconds), so scale back up to microseconds to match the
    # units of the 't' field on the event arrays.
    offset = statistics.median(
        host_t - event_ts / US_PER_S for host_t, event_ts in ts_samples
    )
    position_arr[:, 0] = (position_arr[:, 0] - offset) * US_PER_S

    # Recover the wrap count and move the positions from the live decoder's clock into the file's.
    # Logging starts before the first ts_sample is taken and stops after the last, so the file
    # brackets the ts_samples series: the first difference below sits just above n whole wraps and
    # the second just below it, and both round to n.
    first_event_ts, last_event_ts = event_ts_range
    n_from_first = round(
        (float(ts_samples[0, 1]) - float(first_event_ts)) / EVT3_WRAP_US
    )
    if last_event_ts is None:
        n_from_last = n_from_first
    else:
        n_from_last = round(
            (float(ts_samples[-1, 1]) - float(last_event_ts)) / EVT3_WRAP_US
        )

    if n_from_first != n_from_last:
        raise ValueError(
            f"Inconsistent EVT3 wrap count: {n_from_first} from the first event, "
            f"{n_from_last} from the last. The position series and the recording may not "
            f"correspond to each other."
        )
    if n_from_first < 0:
        raise ValueError(
            f"Recovered a negative EVT3 wrap count ({n_from_first}). The file's decoder cannot "
            f"be ahead of the live one, so the position series and the recording may not "
            f"correspond to each other."
        )

    if n_from_first:
        print(
            f"convert_positions: correcting for {n_from_first} EVT3 timestamp wrap(s) "
            f"({n_from_first * EVT3_WRAP_US / US_PER_S:.3f} s)."
        )
    position_arr[:, 0] -= n_from_first * EVT3_WRAP_US

    # LP angle (in deg)
    position_arr[:, 1] = (position_arr[:, 1] * 360) / (
        MOTOR_STAGE_RATIO * MOTOR_FREV_STEP
    )
    # position_arr[:,1] -= LP_ANGLE_OFFSET
    # Unwrap in case the logged angle wraps
    position_arr[:, 1] = np.unwrap(position_arr[:, 1], period=360)
    # Remove duplicate positions
    _, unique_indices = np.unique(position_arr[:, 1], return_index=True)
    # Assuming time column was sorted, this ensures that time column of new filtered array is
    #   sorted also
    position_arr = position_arr[np.sort(unique_indices)]

    return position_arr


def set_bounding_boxes(patch_sets: dict, patch_size: int) -> list:
    """
    One bounding box (x0, y0, x1, y1) per patch set, covering every patch in it. x1 and y1 are
    exclusive, matching patch_mask().
    """
    boxes = []
    for origins in patch_sets.values():
        xs = [x for x, _ in origins]
        ys = [y for _, y in origins]
        boxes.append((min(xs), min(ys), max(xs) + patch_size, max(ys) + patch_size))
    return boxes


def load_raw_events_in_boxes(
    input_raw_path, boxes: list, delta_t: int = DEFAULT_DELTA_T
) -> tuple:
    """
    Streams a .raw recording and keeps only the events inside any of the given boxes.

    A full-sensor recording held whole needs 16 bytes per event, which is tens of GB for a
    rotation recording. Every downstream computation only uses events inside patches, so
    filtering each slice as it is read bounds memory to the events in the boxes.

    Args:
        -   input_raw_path: .raw recording, read with do_time_shifting=False
        -   boxes: List of (x0, y0, x1, y1), x1 and y1 exclusive (see set_bounding_boxes())
        -   delta_t: EventsIterator slice size, in microseconds

    Returns:
        (events, info). events is a Metavision structured array with fields 't' (us), 'x', 'y',
        'p', holding the kept events in time order. info describes the whole recording, not just
        the kept events, because the kept events cannot recover it:
            t_first: Timestamp of the recording's first event
            t_last: Timestamp of the recording's last event
            num_events: Number of events in the recording

    Raises:
        EventRateExceeded if any slice's event rate is above MAX_EVENT_RATE. The rate is measured
        on the whole slice, before filtering, since the boxes cover only a small part of the
        sensor.
        ValueError if the recording contains no events.
    """
    from metavision_core.event_io import EventsIterator

    mv_iterator = EventsIterator(
        input_path=str(input_raw_path), delta_t=delta_t, do_time_shifting=False
    )
    # Each slice spans delta_t microseconds, so its event count converts straight to a rate.
    slice_seconds = delta_t / US_PER_S

    chunks = []
    t_first = None
    t_last = None
    num_events = 0
    for evs in mv_iterator:
        if len(evs) == 0:
            continue
        # The final slice may be shorter than delta_t, which can only understate its rate, so this
        # cannot raise on a recording that is actually within range.
        rate = len(evs) / slice_seconds
        if rate > MAX_EVENT_RATE:
            raise EventRateExceeded(rate, input_raw_path)

        if t_first is None:
            t_first = int(evs["t"][0])
        t_last = int(evs["t"][-1])
        num_events += len(evs)

        keep = np.zeros(len(evs), dtype=bool)
        for x0, y0, x1, y1 in boxes:
            keep |= (
                (evs["x"] >= x0) & (evs["x"] < x1) & (evs["y"] >= y0) & (evs["y"] < y1)
            )
        # Boolean indexing returns a new array, so the full slice can be freed after this.
        chunks.append(evs[keep])

    if t_first is None:
        raise ValueError(f"{input_raw_path} contains no events.")

    events = np.concatenate(chunks, axis=0)
    return events, {"t_first": t_first, "t_last": t_last, "num_events": num_events}


def split_on_off(events):
    """
    Separate an event array into ON and OFF event arrays.
    """
    return events[events["p"] == 1], events[events["p"] == 0]


def patch_mask(
    events: np.ndarray, patch_x: int, patch_y: int, patch_size: int
) -> np.ndarray:
    """
    Boolean mask selecting the events that fall inside a square patch.

    The patch covers x in [patch_x, patch_x + patch_size) and y in [patch_y, patch_y + patch_size).
    Each event array needs its own mask, since masks are indexed by event, not by pixel.
    """
    return (
        (events["x"] >= patch_x)
        & (events["x"] < patch_x + patch_size)
        & (events["y"] >= patch_y)
        & (events["y"] < patch_y + patch_size)
    )


def hot_pixel_masks(
    rotation_events: np.ndarray,
    origins: list,
    patch_size: int,
    t_start: float,
    t_end: float,
) -> tuple:
    """
    Per-pixel event counts and hot-pixel masks for every patch of one set.

    Args:
        -   rotation_events: Structured event array including every event inside the patches
        -   origins: List of (x, y) patch origins of one set
        -   patch_size: Side length of each patch, in pixels
        -   t_start, t_end: Time window to count over (us), the span of the analyzed periods

    Returns:
        (counts, masks):
            counts: (num_patches, 2, patch_size, patch_size) int64, index 0 ON and 1 OFF along
                axis 1, matching the phase histograms
            masks: (num_patches, patch_size, patch_size) bool, True where the pixel is hot

    Notes:
        - The median is taken per polarity over all pixels of the set, since every patch of a set
          sees the same polarization state and so the same expected count. It is floored at 1 so
          that a nearly empty set does not mask every pixel with an event.
        - Hot pixels on scene_b3 fired in one polarity only (OFF), so each polarity is tested
          separately rather than on the combined count.
    """
    in_window = rotation_events[
        (rotation_events["t"] >= t_start) & (rotation_events["t"] < t_end)
    ]
    num_px = patch_size**2

    counts = np.zeros((len(origins), 2, patch_size, patch_size), dtype=np.int64)
    for i, (patch_x, patch_y) in enumerate(origins):
        evs = in_window[patch_mask(in_window, patch_x, patch_y, patch_size)]
        # Flat index polarity_index * num_px + local_y * patch_size + local_x, with ON (p == 1)
        # at polarity index 0, so one bincount fills the whole (2, size, size) array.
        polarity_index = (evs["p"] == 0).astype(np.int64)
        flat = (
            polarity_index * num_px
            + (evs["y"].astype(np.int64) - patch_y) * patch_size
            + (evs["x"].astype(np.int64) - patch_x)
        )
        counts[i] = np.bincount(flat, minlength=2 * num_px).reshape(
            2, patch_size, patch_size
        )

    medians = np.maximum(np.median(counts, axis=(0, 2, 3)), 1.0)  # (2,) ON, OFF
    masks = np.any(counts > HOT_PIXEL_FACTOR * medians[None, :, None, None], axis=1)
    return counts, masks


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
    return (
        on_noise.shape[0] / (duration_s * num_pixels),
        off_noise.shape[0] / (duration_s * num_pixels),
    )


def estimate_threshold_ratio(
    *, on_count, off_count, on_noise_rate, off_noise_rate, duration
):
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
        return float("nan")
    return off_signal / on_signal


def raw_threshold_ratios(patch_metrics: dict) -> list:
    """
    Per-period threshold ratio without noise subtraction: total OFF count over total ON count.

    Args:
        -   patch_metrics: One dict as returned by evaluate_patch()

    Returns:
        List with one ratio per period; NaN where the ON count is zero or the patch was dropped.

    Notes:
        - This is the ratio that makes each period's waveform close exactly, so its closure
          residual is zero by construction. It includes noise events, so it lies between the
          signal's ratio and the noise's ratio, but it cannot become negative or unbounded the
          way the noise-corrected estimate can when noise dominates. Reported alongside the
          noise-corrected metrics; see docs/src_overview.md, "Threshold ratio and the static
          noise reference".
    """
    histograms = patch_metrics["phase_histograms"]
    ratios = []
    for period in histograms:
        on_total, off_total = period[0].sum(), period[1].sum()
        if patch_metrics["dropped"] or on_total == 0:
            ratios.append(float("nan"))
        else:
            ratios.append(float(off_total / on_total))
    return ratios


def compute_period_edges(
    start_angle: float, num_periods: int, positions_arr: np.ndarray
) -> tuple:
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
    period_edge_times = np.interp(
        period_edges, positions_arr[:, 1], positions_arr[:, 0]
    )
    return period_edges, np.diff(period_edge_times) / US_PER_S  # us --> sec


def build_phase_histograms(
    on_phases: np.ndarray,
    off_phases: np.ndarray,
    period_edges: np.ndarray,
    num_bins: int,
) -> np.ndarray:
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
        period_range = (period_edges[i], period_edges[i + 1])
        histograms[i, 0], _ = np.histogram(on_phases, bins=num_bins, range=period_range)
        histograms[i, 1], _ = np.histogram(
            off_phases, bins=num_bins, range=period_range
        )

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
        return None, float("nan"), float("nan")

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
    residual_norm = (
        abs(residual) / waveform_scale if waveform_scale > 0 else float("nan")
    )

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
        return float("nan")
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
        return float("nan"), 0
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


def evaluate_patch(
    rotation_events: np.ndarray,
    static_events: np.ndarray,
    static_duration: float,
    positions_arr: np.ndarray,
    patch: tuple,
    patch_size: int,
    period_edges: np.ndarray,
    period_durations: np.ndarray,
    num_bins: int,
    mask: np.ndarray = None,
) -> dict:
    """
    Computes bias metrics for one square patch, excluding masked pixels.

    Args:
        -   rotation_events, static_events: Structured event arrays that include every event
            inside the patch (they may be restricted to a larger region)
        -   static_duration: Length of the static recording used for noise rates, in seconds.
            Measured on the whole recording by the caller, since the patch's own events may be
            too sparse to bound the window.
        -   positions_arr: (num_positions, 2) array of (EVS time in us, LP angle in deg)
        -   patch: (x, y) origin of the patch
        -   patch_size: Side length of the patch, in pixels
        -   period_edges, period_durations: As returned by compute_period_edges()
        -   num_bins: Number of phase bins per 180 deg period
        -   mask: (patch_size, patch_size) bool, True for pixels to exclude (see
            hot_pixel_masks()). None excludes nothing.

    Returns:
        Dict with:
            phase_histograms: (num_periods, 2, num_bins) per-period ON/OFF counts
            pooled_histogram: (2, num_bins), the same counts summed across periods
            threshold_ratios: Per-period contrast threshold ratio estimates, all NaN if the patch
                was dropped
            on_noise_rate, off_noise_rate: Per-pixel noise rates (events / (px * sec))
            num_masked: Number of masked pixels
            dropped: True if more than MAX_MASKED_FRACTION of the pixels were masked

    Notes:
        - Masked pixels are removed from both recordings, and the per-pixel normalizations use
          the number of unmasked pixels.
        - A dropped patch gets NaN threshold ratios, which removes all of its samples from Q and
          SNR through the same path as an undefined threshold ratio.
    """
    patch_x, patch_y = patch
    if mask is None:
        mask = np.zeros((patch_size, patch_size), dtype=bool)
    num_masked = int(mask.sum())
    # Floored at 1 so a fully masked (and therefore dropped) patch does not divide by zero below.
    num_pixels = max(patch_size**2 - num_masked, 1)
    dropped = num_masked > MAX_MASKED_FRACTION * patch_size**2

    def unmasked(events):
        # Events inside the patch whose pixel is not masked. mask is indexed [local y, local x].
        events = events[patch_mask(events, patch_x, patch_y, patch_size)]
        local_y = events["y"].astype(np.int64) - patch_y
        local_x = events["x"].astype(np.int64) - patch_x
        return events[~mask[local_y, local_x]]

    static_patch = unmasked(static_events)
    rotation_patch = unmasked(rotation_events)

    # Attach an LP angle (phase) to each rotation event
    rotation_phases = np.interp(
        rotation_patch["t"], positions_arr[:, 0], positions_arr[:, 1]
    )
    on_phases = rotation_phases[rotation_patch["p"] == 1]
    off_phases = rotation_phases[rotation_patch["p"] == 0]

    # Noise counts come from the patch; the duration is measured on the full static recording.
    on_noise_rate, off_noise_rate = noise_rates(
        static_patch, static_duration, num_pixels
    )

    histograms = build_phase_histograms(on_phases, off_phases, period_edges, num_bins)

    # Estimate threshold ratio, one per period, from per-pixel counts
    threshold_ratios = [
        estimate_threshold_ratio(
            on_count=histograms[i, 0].sum() / num_pixels,
            off_count=histograms[i, 1].sum() / num_pixels,
            on_noise_rate=on_noise_rate,
            off_noise_rate=off_noise_rate,
            duration=period_durations[i],
        )
        for i in range(len(period_durations))
    ]
    if dropped:
        threshold_ratios = [float("nan")] * len(period_durations)

    return {
        "phase_histograms": histograms,
        "pooled_histogram": histograms.sum(axis=0),  # (2, num_bins)
        "threshold_ratios": threshold_ratios,
        "on_noise_rate": on_noise_rate,
        "off_noise_rate": off_noise_rate,
        "num_masked": num_masked,
        "dropped": dropped,
    }


def evaluate_scene(
    scene_dir,
    patch_sets: dict,
    patch_size: int,
    num_bins: int,
    delta_t: int = DEFAULT_DELTA_T,
) -> dict:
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
        Dict with:
            sets: Dict mapping each set name to a list with one metrics dict per patch (see
                evaluate_patch), in the order the patches were given
            metadata: As returned by load_scene_metadata()
            period_edges, period_durations: As returned by compute_period_edges()
            rotation_events, static_events: Number of events in each whole recording
            pixel_counts, masks: Dicts mapping each set name to the per-pixel counts and hot-pixel
                masks of its patches (see hot_pixel_masks())

    Raises:
        EventRateExceeded if either recording's event rate is above MAX_EVENT_RATE.
    """
    scene_files = find_scene_files(scene_dir)
    metadata = load_scene_metadata(scene_files["other_data"])

    # Load events. Done before the position pre-processing below so that a recording whose event
    # rate disqualifies it is rejected without any of that work being spent on it first. Only
    # events inside the sets' bounding boxes are kept.
    boxes = set_bounding_boxes(patch_sets, patch_size)
    rotation_events, rotation_info = load_raw_events_in_boxes(
        scene_files["rotation"], boxes, delta_t=delta_t
    )
    static_events, static_info = load_raw_events_in_boxes(
        scene_files["static"], boxes, delta_t=delta_t
    )

    # Trim the first second of the static recording as a safeguard against any artifacts due to
    # recording start. The cut is relative to the recording's first event, not the first kept one.
    static_start = static_info["t_first"] + US_PER_S
    static_events = static_events[static_events["t"] >= static_start]
    static_duration = (static_info["t_last"] - static_start) / US_PER_S

    # --- PRE-PROCESSING ---

    positions = np.load(scene_files["positions"])
    ts_samples = np.load(scene_files["ts_samples"])
    # The rotation recording's own timestamps define the domain the positions are mapped into.
    positions_arr = convert_positions(
        positions, ts_samples, (rotation_info["t_first"], rotation_info["t_last"])
    )

    # Sanity check: Are positions strictly increasing?
    # axis=0 differences down rows; the outer axis=0 reduces to one bool per column.
    positions_sorted = np.all(np.diff(positions_arr, axis=0) > 0, axis=0)
    if not positions_sorted.all():
        print(
            f"    WARNING: positions not strictly increasing (time, angle): {positions_sorted}"
        )

    period_edges, period_durations = compute_period_edges(
        metadata["start_angle"], metadata["num_periods"], positions_arr
    )

    # Hot pixels are found from rotation counts over the analyzed periods only, the same events the
    # histograms use. The window's times are those of the first and last period edge.
    t_start, t_end = np.interp(
        [period_edges[0], period_edges[-1]], positions_arr[:, 1], positions_arr[:, 0]
    )
    pixel_counts, masks = {}, {}
    for name, patches in patch_sets.items():
        pixel_counts[name], masks[name] = hot_pixel_masks(
            rotation_events, patches, patch_size, t_start, t_end
        )

    # Sets are only a grouping: each patch is evaluated on its own, and grouping only affects how
    # the results are pooled later in analyze_patch_set().
    sets = {
        name: [
            evaluate_patch(
                rotation_events,
                static_events,
                static_duration,
                positions_arr,
                patch,
                patch_size,
                period_edges,
                period_durations,
                num_bins,
                mask=masks[name][i],
            )
            for i, patch in enumerate(patches)
        ]
        for name, patches in patch_sets.items()
    }
    return {
        "sets": sets,
        "metadata": metadata,
        "period_edges": period_edges,
        "period_durations": period_durations,
        "rotation_events": rotation_info["num_events"],
        "static_events": static_info["num_events"],
        "pixel_counts": pixel_counts,
        "masks": masks,
    }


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
    histograms = patch_metrics["phase_histograms"]
    num_periods = histograms.shape[0]

    c1 = np.full(num_periods, np.nan, dtype=complex)
    snrs = np.full(num_periods, np.nan)
    residuals = np.full(num_periods, np.nan)
    residuals_norm = np.full(num_periods, np.nan)

    for i, threshold_ratio in enumerate(patch_metrics["threshold_ratios"]):
        log_intensity, residual, residual_norm = reconstruct_log_intensity(
            histograms[i], threshold_ratio
        )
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
        "c1": c1,
        "snr_single": snrs,
        "closure_residuals": residuals,
        "closure_residuals_norm": residuals_norm,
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
          rotation-to-rotation scatter matched and showed no shared per-rotation term; see P1 in
          docs/experiments.md for re-checking this on new data.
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
    c1 = np.stack([spectrum["c1"] for spectrum in spectra])
    snrs = np.stack([spectrum["snr_single"] for spectrum in spectra])

    # np.isfinite on a complex array is True only where both parts are finite.
    valid = np.isfinite(c1)
    pooled = c1[valid]

    nan = float("nan")
    set_phase = phase_angle_deg(pooled.mean()) if pooled.size else nan
    patch_phase = np.array(
        [
            (
                phase_angle_deg(row[np.isfinite(row)].mean())
                if np.isfinite(row).any()
                else nan
            )
            for row in c1
        ]
    )
    # Phase angle is periodic in 180 deg, so the difference is wrapped into [-90, 90).
    patch_phase_deviation = (patch_phase - set_phase + 90.0) % 180.0 - 90.0

    q, q_dof = pooled_relative_q(c1)
    # Per patch, for reporting only: shows whether one patch dominates the pooled value.
    patch_q = np.array([stability_q(row[np.isfinite(row)]) for row in c1])

    return {
        "c1": c1,
        "Q": q,
        "q_dof": q_dof,
        "patch_q": patch_q,
        "snr_single": snrs,
        "snr_median": float(np.median(snrs[valid])) if pooled.size else nan,
        "closure_residuals": np.stack(
            [spectrum["closure_residuals"] for spectrum in spectra]
        ),
        "closure_residuals_norm": np.stack(
            [spectrum["closure_residuals_norm"] for spectrum in spectra]
        ),
        "n_valid": int(valid.sum()),
        "skipped": [(int(p), int(r)) for p, r in np.argwhere(~valid)],
        "set_phase_deg": set_phase,
        "patch_phase_deg": patch_phase,
        "patch_phase_deviation_deg": patch_phase_deviation,
    }


def finite_summary(values, reduce) -> float:
    """
    Reduces the finite entries of values (any shape); NaN if there are none, without numpy's
    all-NaN warning.
    """
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    return float(reduce(values)) if values.size else float("nan")


# Columns of bias_metrics.csv, one row per (configuration, set).
CSV_FIELDS = [
    "config",
    *BIAS_NAMES,
    "set",
    "status",
    "message",
    "num_patches",
    "n_valid",
    "n_samples",
    "Q",
    "q_dof",
    "q_rel_uncertainty",
    "snr_median",
    "set_phase_deg",
    "max_abs_phase_dev_deg",
    "threshold_ratio_median",
    "on_noise_rate_median",
    "off_noise_rate_median",
    "closure_residual_norm_median",
    "masked_pixels",
    "dropped_patches",
    "Q_raw_r",
    "q_dof_raw_r",
    "snr_median_raw_r",
    "n_valid_raw_r",
    "rotation_events",
    "static_events",
    "elapsed_s",
]


def csv_row(
    config_name: str,
    metadata: dict,
    set_name: str,
    num_patches: int,
    status: str,
    message: str,
    elapsed_s: float,
    result: dict = None,
    analysis: dict = None,
    analysis_raw: dict = None,
) -> dict:
    """
    One bias_metrics.csv row. Metrics are NaN unless result (from evaluate_scene()) and analysis
    (from analyze_patch_set() for this set) are given; a failed configuration passes neither.
    analysis_raw is the same analysis with raw_threshold_ratios() in place of the noise-corrected
    ratios, and fills the '_raw_r' columns.
    """
    nan = float("nan")
    row = dict.fromkeys(CSV_FIELDS, nan)
    row.update(
        config=config_name,
        set=set_name,
        status=status,
        message=message,
        num_patches=num_patches,
        elapsed_s=round(elapsed_s, 1),
    )
    for name in BIAS_NAMES:
        row[name] = metadata.get(name, nan)
    if result is None or analysis is None:
        return row

    set_metrics = result["sets"][set_name]
    q_dof = analysis["q_dof"]
    row.update(
        n_valid=analysis["n_valid"],
        n_samples=analysis["c1"].size,
        Q=analysis["Q"],
        q_dof=q_dof,
        # Q is a pooled standard deviation; each complex degree of freedom contributes two real
        # ones, so its relative uncertainty is about 1 / sqrt(4 * dof). See analyze_patch_set().
        q_rel_uncertainty=1.0 / np.sqrt(4 * q_dof) if q_dof else nan,
        snr_median=analysis["snr_median"],
        set_phase_deg=analysis["set_phase_deg"],
        max_abs_phase_dev_deg=finite_summary(
            np.abs(analysis["patch_phase_deviation_deg"]), np.max
        ),
        threshold_ratio_median=finite_summary(
            [m["threshold_ratios"] for m in set_metrics], np.median
        ),
        on_noise_rate_median=finite_summary(
            [m["on_noise_rate"] for m in set_metrics], np.median
        ),
        off_noise_rate_median=finite_summary(
            [m["off_noise_rate"] for m in set_metrics], np.median
        ),
        closure_residual_norm_median=finite_summary(
            analysis["closure_residuals_norm"], np.median
        ),
        masked_pixels=sum(m["num_masked"] for m in set_metrics),
        dropped_patches=sum(m["dropped"] for m in set_metrics),
        rotation_events=result["rotation_events"],
        static_events=result["static_events"],
    )
    if analysis_raw is not None:
        row.update(
            Q_raw_r=analysis_raw["Q"],
            q_dof_raw_r=analysis_raw["q_dof"],
            snr_median_raw_r=analysis_raw["snr_median"],
            n_valid_raw_r=analysis_raw["n_valid"],
        )
    return row


def write_arrays(
    path, result: dict, analyses: dict, patch_sets: dict, patch_size: int, num_bins: int
):
    """
    Saves one configuration's per-(patch, rotation) arrays with np.savez_compressed.

    Keys of each set are prefixed '{set}__' (a double underscore, since set names contain single
    underscores). P = patches, R = rotations, B = num_bins:
        {set}__origins                  (P, 2) int      patch origins [x, y], in the json's order
        {set}__c1                       (P, R) complex  fundamental coefficient, NaN where skipped
        {set}__snr_single               (P, R) float
        {set}__threshold_ratios         (P, R) float
        {set}__closure_residuals        (P, R) float
        {set}__closure_residuals_norm   (P, R) float
        {set}__phase_histograms         (P, R, 2, B) int32  ON (index 0) / OFF (index 1) counts
        {set}__on_noise_rate            (P,) float      ev / (px * s)
        {set}__off_noise_rate           (P,) float
        {set}__pixel_counts             (P, 2, S, S) int32  per-pixel ON (0) / OFF (1) rotation
                                        counts over the analyzed periods, S = patch_size
        {set}__mask                     (P, S, S) bool  True where a pixel was masked as hot
    Shared keys: period_edges (R+1,) deg, period_durations (R,) s, patch_size, num_bins, and the
    four bias values in BIAS_NAMES.

    Read back with d = np.load(path); d['high_dolp__c1'].
    """
    arrays = {
        "period_edges": np.asarray(result["period_edges"]),
        "period_durations": np.asarray(result["period_durations"]),
        "patch_size": np.array(patch_size),
        "num_bins": np.array(num_bins),
    }
    for name in BIAS_NAMES:
        arrays[name] = np.array(result["metadata"][name])

    for set_name, origins in patch_sets.items():
        set_metrics = result["sets"][set_name]
        analysis = analyses[set_name]
        prefix = f"{set_name}__"
        arrays[prefix + "origins"] = np.array(origins, dtype=np.int64)
        arrays[prefix + "c1"] = analysis["c1"]
        arrays[prefix + "snr_single"] = analysis["snr_single"]
        arrays[prefix + "threshold_ratios"] = np.array(
            [m["threshold_ratios"] for m in set_metrics], dtype=float
        )
        arrays[prefix + "closure_residuals"] = analysis["closure_residuals"]
        arrays[prefix + "closure_residuals_norm"] = analysis["closure_residuals_norm"]
        # Histograms hold counts, so int32 stores them exactly at half the size of float64.
        arrays[prefix + "phase_histograms"] = np.stack(
            [m["phase_histograms"] for m in set_metrics]
        ).astype(np.int32)
        arrays[prefix + "on_noise_rate"] = np.array(
            [m["on_noise_rate"] for m in set_metrics]
        )
        arrays[prefix + "off_noise_rate"] = np.array(
            [m["off_noise_rate"] for m in set_metrics]
        )
        arrays[prefix + "pixel_counts"] = result["pixel_counts"][set_name].astype(
            np.int32
        )
        arrays[prefix + "mask"] = result["masks"][set_name]

    np.savez_compressed(path, **arrays)


def print_set_line(row: dict):
    """
    One terminal line summarizing a csv row of status 'ok'. Lower Q is better; SNR near 1 means
    the fundamental is not resolved in a single shot.
    """
    print(
        f"    {row['set']:<12} Q {row['Q']:.4f} (+/-{100 * row['q_rel_uncertainty']:.0f}%)  "
        f"SNR {row['snr_median']:.1f}  n {row['n_valid']}/{row['n_samples']}  "
        f"dev {row['max_abs_phase_dev_deg']:.2f} deg  r {row['threshold_ratio_median']:.3f}  "
        f"masked {row['masked_pixels']} px, {row['dropped_patches']} dropped  "
        f"Q_raw {row['Q_raw_r']:.4f}"
    )


def main(args):

    num_bins = 360  # Number of bins in a 180 deg rotation
    patch_size = 8  # Shared by every patch, so Q and SNR are comparable across sets

    # Patch sets are chosen with select_patches.py. Each set maps a name to a list of patch
    # origins (x, y), in full-sensor coordinates, that see the same polarization state; sets are
    # evaluated independently of one another.
    with open(args.patches, "r") as file:
        patch_sets = {
            name: [tuple(origin) for origin in origins]
            for name, origins in json.load(file).items()
        }

    output_dir = Path(args.output_dir)
    arrays_dir = output_dir / "arrays"
    arrays_dir.mkdir(parents=True, exist_ok=True)

    config_dirs = find_config_dirs(args.input, args.configs)
    if not config_dirs:
        raise RuntimeError(
            f"No configuration directories matching '{args.configs}' in "
            f"{args.input}"
        )
    print(
        f"{len(config_dirs)} configuration(s), sets: "
        f"{', '.join(f'{name} ({len(origins)})' for name, origins in patch_sets.items())}"
    )

    csv_path = output_dir / "bias_metrics.csv"
    with open(csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        for i, config_dir in enumerate(config_dirs, start=1):
            name = config_dir.name
            print(f"[{i}/{len(config_dirs)}] {name}")
            start = time.perf_counter()

            # A failure costs only this configuration. KeyboardInterrupt is not an Exception, so
            # Ctrl-C still ends the run.
            result = None
            try:
                result = evaluate_scene(
                    config_dir, patch_sets, patch_size, num_bins, delta_t=args.delta_t
                )
                analyses = {
                    set_name: analyze_patch_set(result["sets"][set_name])
                    for set_name in patch_sets
                }
                # The same analysis with the raw OFF/ON ratio, reported alongside for comparison.
                analyses_raw = {
                    set_name: analyze_patch_set(
                        [
                            {**m, "threshold_ratios": raw_threshold_ratios(m)}
                            for m in result["sets"][set_name]
                        ]
                    )
                    for set_name in patch_sets
                }
                write_arrays(
                    arrays_dir / f"{name}.npz",
                    result,
                    analyses,
                    patch_sets,
                    patch_size,
                    num_bins,
                )
                status, message = "ok", ""
            except EventRateExceeded as exc:
                status, message = "rate_exceeded", str(exc)
            except Exception as exc:
                status, message = "error", repr(exc)
            elapsed = time.perf_counter() - start

            if status == "ok":
                rows = [
                    csv_row(
                        name,
                        result["metadata"],
                        set_name,
                        len(origins),
                        status,
                        message,
                        elapsed,
                        result,
                        analyses[set_name],
                        analyses_raw[set_name],
                    )
                    for set_name, origins in patch_sets.items()
                ]
                for row in rows:
                    print_set_line(row)
            else:
                print(f"    {status}: {message}")
                # The biases still identify the row, if the csv itself is readable.
                try:
                    metadata = load_scene_metadata(
                        config_dir / SCENE_FILES["other_data"]
                    )
                except Exception:
                    metadata = {}
                rows = [
                    csv_row(
                        name, metadata, set_name, len(origins), status, message, elapsed
                    )
                    for set_name, origins in patch_sets.items()
                ]
            print(f"    ({elapsed:.0f} s)")

            # Flushed per configuration, so an interrupted run keeps every finished one.
            writer.writerows(rows)
            csv_file.flush()

    print(f"Wrote {csv_path} and {arrays_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reports bias metrics for every configuration " "of a bias sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Sweep directory, with one subdirectory per configuration "
        "(rotation.raw, static.raw, other_data.csv, positions.npy, "
        "ts_samples.npy).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        required=True,
        help="Output directory for bias_metrics.csv and arrays/.",
    )
    parser.add_argument(
        "--patches",
        required=True,
        help="Patch sets json, as written by select_patches.py.",
    )
    parser.add_argument(
        "--configs",
        default="*",
        help="Glob pattern selecting configuration directory names.",
    )
    parser.add_argument(
        "--delta-t",
        type=int,
        default=DEFAULT_DELTA_T,
        help="EventsIterator slice size in microseconds; also the rate gate's "
        "window.",
    )

    args = parser.parse_args()
    main(args)
