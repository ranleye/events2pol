"""
Checks event rate and angular velocity of (bias sweep) events file for any red flags.

Notes:
    - This script should not modify any existing files.
"""
from metavision_core.event_io import EventsIterator

import argparse
import os
import numpy as np
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

def pos_to_vel(times, positions):
    """
    Estimates velocities from smoothed positions using the centered finite difference method.
    """
    velocities = np.zeros_like(positions)
    velocities[1:-1] = (positions[2:] - positions[:-2]) / (times[2:] - times[:-2])
    velocities[0] = (positions[1] - positions[0]) / (times[1] - times[0])
    velocities[-1] = (positions[-1] - positions[-2]) / (times[-1] - times[-2])

    return velocities

def main(args):

    os.makedirs(args.output_dir, exist_ok=True)

    events_path = None
    positions_path = None

    # Load scene files
    for file in os.listdir(args.input):
        if file.endswith('events.raw'):
            events_path = os.path.join(args.input, file)
        if file.endswith('positions.npy'):
            positions_path = os.path.join(args.input, file)

    if any(v is None for v in (events_path, positions_path)):
        raise ValueError("Files in input directory do not follow expected naming convention.")

    event_rates = []
    for ev in EventsIterator(events_path, delta_t=1_000_000):
        event_rates.append(ev.size)

    event_rates = np.array(event_rates)
    positions = np.load(positions_path)

    # Smooth positions with Gaussian filter, then compute velocity
    smoothed_positions = gaussian_filter1d(positions[:,1], 2)
    position_times = positions[:,0] - positions[0,0]
    velocities = pos_to_vel(position_times, smoothed_positions)
    # Note: May need to convert units and fix wraparound effects

    # Plot event rate
    ev_times = np.arange(0.5, len(event_rates))
    fig, ax = plt.subplots()
    ax.plot(ev_times, event_rates)
    ax.set_title("Event Rate")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Event Rate (events / s)")
    plt.savefig(os.path.join(args.output_dir, 'event_rate.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Plot rotation velocity

    fig, ax = plt.subplots()
    ax.plot(position_times, velocities)
    ax.set_title("Angular Velocity")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity")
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