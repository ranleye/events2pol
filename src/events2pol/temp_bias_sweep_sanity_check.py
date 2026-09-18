"""
Checks event rate and angular velocity of (bias sweep) events file for any red flags.

Notes:
    - This script should not modify any existing files.
"""
import argparse
import os

# matplotlib must be imported before metavision_core: importing metavision_core first adds
# Prophesee's own bundled DLL directory (which ships its own, incompatible libexpat.dll) to the
# process's native DLL search path, which then breaks matplotlib's later pyexpat import
# (ImportError: DLL load failed while importing pyexpat: The operating system cannot run %1).
import matplotlib.pyplot as plt
from metavision_core.event_io import EventsIterator

import numpy as np
from scipy.ndimage import gaussian_filter1d

# BSC203-specific parameters (for converting raw stepper counts --> LP angle in degrees).
# Mirrors the conversion in eval_bias_configs.convert_positions(); the constant calibration
# offset applied there is omitted here since it doesn't affect velocity.
MOTOR_STAGE_RATIO = 66
MOTOR_FREV_STEP = 409600

# Nominal position-polling interval used when logging positions (see
# eval_bias_configs.log_positions's poll_interval default). Used to translate the smoothing
# window below from a fixed number of samples into a fixed span of time.
NOMINAL_POLL_INTERVAL = 0.015  # seconds
SMOOTHING_WINDOW_SAMPLES = 10   # tuned assuming ~NOMINAL_POLL_INTERVAL spacing

def pos_to_vel(times, positions):
    """
    Estimates velocities from smoothed positions using the centered finite difference method.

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

def main(args):

    os.makedirs(args.output_dir, exist_ok=True)

    events_path = None
    positions_path = None

    # Load scene files
    for file in os.listdir(args.input):
        if file.endswith('rotation.raw'):
            events_path = os.path.join(args.input, file)
        if file.endswith('positions.npy'):
            positions_path = os.path.join(args.input, file)

    if any(v is None for v in (events_path, positions_path)):
        raise ValueError("Files in input directory do not follow expected naming convention.")

    event_rates = []
    for ev in EventsIterator(events_path, delta_t=1_000_000):
        event_rates.append(ev.size)

    event_rates = np.array(event_rates)
    # The final chunk may cover less than a full 1s window if the recording length isn't an
    # exact multiple of delta_t, which would understate that last "events/s" value. Drop it
    # rather than plot a misleading dip.
    if len(event_rates) > 1:
        event_rates = event_rates[:-1]

    if np.max(event_rates) >= 1e8:
        print(f"Event rate reached {np.max(event_rates):e} -- Data may not be usable.")

    positions = np.load(positions_path)

    # Raw logged position is in stepper counts, not angle -- convert to LP angle in degrees.
    positions[:,1] = (positions[:,1] * 360) / (MOTOR_STAGE_RATIO * MOTOR_FREV_STEP)
    # Unwrap in case the logged angle wraps (e.g. modulo 360); a no-op otherwise.
    positions[:,1] = np.unwrap(positions[:,1], period=360)

    # Remove duplicate values
    print(f"Shape before: {positions.shape}")

    _, unique_indices = np.unique(positions[:,1], return_index=True)
    # Assuming time column was sorted, this ensures that time column of new filtered array is
    #   sorted also
    positions = positions[np.sort(unique_indices)]
    print(f"Shape after: {positions.shape}")

    position_times = positions[:,0] - positions[0,0]

    # SMOOTHING_WINDOW_SAMPLES * NOMINAL_POLL_INTERVAL represents the target Gaussian spread in
    #   time.
    # median_dt is recording-specific and used for unit conversion:
    #   spread in time --> spread in samples.
    # Expect median_dt to be around 25-30 ms.
    median_dt = np.median(np.diff(position_times))
    sigma_samples = SMOOTHING_WINDOW_SAMPLES * NOMINAL_POLL_INTERVAL / median_dt
    smoothed_positions = gaussian_filter1d(positions[:,1], sigma_samples)

    velocities = pos_to_vel(position_times, smoothed_positions)
    # velocities = pos_to_vel(position_times, positions[:,1])

    # # Plot event rate
    # ev_times = np.arange(0.5, len(event_rates))
    # fig, ax = plt.subplots()
    # ax.plot(ev_times, event_rates)
    # ax.set_title("Event Rate")
    # ax.set_xlabel("Time (s)")
    # ax.set_ylabel("Event Rate (events / s)")
    # plt.savefig(os.path.join(args.output_dir, 'event_rate.png'), dpi=300, bbox_inches='tight')
    # plt.show()

    # Plot angular position (raw vs. smoothed)
    fig, ax = plt.subplots()
    ax.plot(position_times, positions[:,1], label="Unsmoothed")
    ax.plot(position_times, smoothed_positions, label="Smoothed")
    ax.set_title("Angular Position")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (deg)")
    plt.legend()
    plt.savefig(os.path.join(args.output_dir, 'ang_pos.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Plot rotation velocity

    fig, ax = plt.subplots()
    ax.plot(position_times, velocities)
    ax.set_title("Angular Velocity")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular Velocity (deg/s)")
    plt.savefig(os.path.join(args.output_dir, 'ang_vel.png'), dpi=300, bbox_inches='tight')
    plt.show()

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