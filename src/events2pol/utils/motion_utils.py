"""
Stepper-position -> LP-angle-in-degrees conversion, smoothing, and velocity estimation. Originally
duplicated across temp_bias_sweep_sanity_check.py and check_recording_health.py (both since
deleted); consolidated here. No current caller as of this cleanup -- kept as reusable capability
for future sanity-checking/diagnostic scripts.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

# BSC203-specific parameters, converting raw stepper counts -> LP angle in degrees. Mirrors the
# conversion in eval_bias_configs.convert_positions(), which is EVT3-timestamp-domain-specific and
# intentionally not replaced by this module -- it needs to interleave an EVT3-wrap correction step
# that this module has no equivalent of.
MOTOR_STAGE_RATIO = 66
MOTOR_FREV_STEP = 409_600

# Nominal position-polling interval used when logging positions (record_utils.log_positions's
# poll_interval default). Translates the smoothing window below from samples into a time span.
NOMINAL_POLL_INTERVAL = 0.015  # seconds
SMOOTHING_WINDOW_SAMPLES = 10


def stepper_counts_to_angle_deg(raw_position):
    """Raw stepper counts -> unwrapped LP angle in degrees. No dedup, no time offset applied."""
    angle = (np.asarray(raw_position, dtype=float) * 360.0) / (MOTOR_STAGE_RATIO * MOTOR_FREV_STEP)
    return np.unwrap(angle, period=360)


def pos_to_vel(times, positions):
    """
    Estimates velocities from (smoothed) positions using the centered finite difference method.

    Samples whose time delta is zero (e.g. duplicate consecutive timestamps) have no valid
    velocity estimate; those entries are set to NaN rather than dividing by zero.
    """
    velocities = np.full_like(positions, np.nan, dtype=float)

    dt_center = times[2:] - times[:-2]
    valid_center = dt_center != 0
    velocities[1:-1][valid_center] = (
        (positions[2:] - positions[:-2])[valid_center] / dt_center[valid_center])

    dt_fwd = times[1] - times[0]
    if dt_fwd != 0:
        velocities[0] = (positions[1] - positions[0]) / dt_fwd

    dt_bwd = times[-1] - times[-2]
    if dt_bwd != 0:
        velocities[-1] = (positions[-1] - positions[-2]) / dt_bwd

    n_bad = np.count_nonzero(np.isnan(velocities))
    if n_bad > 0:
        print(f"Warning: {n_bad} velocity sample(s) undefined due to duplicate/zero-delta "
              "timestamps; plotted as gaps.")

    return velocities


def load_and_smooth_positions(positions, smoothing_window_samples=SMOOTHING_WINDOW_SAMPLES,
                               nominal_poll_interval=NOMINAL_POLL_INTERVAL):
    """
    Args:
        positions: path to a positions.npy file (str/Path), OR an already-loaded (N, 2) array of
            (host_time, raw stepper position) -- the schema record_utils.save_recording_data()
            writes.
        smoothing_window_samples, nominal_poll_interval: together set the Gaussian smoothing
            window as a span of time (smoothing_window_samples * nominal_poll_interval seconds),
            converted to a sigma in samples via this recording's own median sample spacing.

    Returns:
        (times, angles, smoothed_angles, velocities):
            times: host time, rebased to start at 0 (seconds)
            angles: unwrapped LP angle in degrees, deduped to unique angle values (time-sorted)
            smoothed_angles: angles after Gaussian smoothing
            velocities: centered finite-difference velocity of smoothed_angles (deg/s); NaN at
                zero-dt samples
    """
    if isinstance(positions, (str, Path)):
        positions = np.load(positions)
    positions = np.asarray(positions)

    times = positions[:, 0] - positions[0, 0]
    angles = stepper_counts_to_angle_deg(positions[:, 1])

    _, unique_indices = np.unique(angles, return_index=True)
    order = np.sort(unique_indices)
    times, angles = times[order], angles[order]

    median_dt = np.median(np.diff(times)) if len(times) > 1 else nominal_poll_interval
    sigma_samples = smoothing_window_samples * nominal_poll_interval / max(median_dt, 1e-9)
    smoothed_angles = gaussian_filter1d(angles, sigma_samples)

    velocities = pos_to_vel(times, smoothed_angles)

    return times, angles, smoothed_angles, velocities
