"""
Per-scene sanity check for the raw rotation recordings: did the stage actually sweep its intended
angular range, and did the event rate stay sane over the whole recording (not just the first-period
window check_registration.py's registration uses)?

Reuses temp_bias_sweep_sanity_check.py's stepper-count -> LP-angle conversion and velocity-smoothing
logic directly, batched across all scenes with plots saved to disk (rather than one interactive
single-scene run with plt.show()).

Needs the Metavision SDK (reads .raw) -- run in .venv-metavision with OpenEB's setup_env.sh sourced.
No .raw-to-.hdf5 conversion: events are read directly via EventsIterator and reduced to a per-slice
rate on the fly.

Input:
    - events_dir: directory of scene subdirectories: rotation.raw, positions.npy, other_data.csv
Output (in output_dir):
    - recording_health_report.csv: one row per scene
    - '<scene>_ang_pos.png' / '<scene>_ang_vel.png': for optional visual spot-checking
"""
import argparse
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from events2pol.eval_bias_configs import find_config_dirs, load_scene_metadata
from events2pol.temp_bias_sweep_sanity_check import (MOTOR_FREV_STEP, MOTOR_STAGE_RATIO,
                                                      NOMINAL_POLL_INTERVAL,
                                                      SMOOTHING_WINDOW_SAMPLES, pos_to_vel)

MAX_EVENT_RATE = 1e8  # events/s -- same red-flag threshold temp_bias_sweep_sanity_check.py prints on.
ANGLE_TOLERANCE_DEG = 5.0  # slack for the sweep's own start/stop transients.


def whole_file_event_rate(raw_path, delta_t=1_000_000):
    """Highest per-second event rate over the whole recording, read in delta_t-sized slices."""
    from metavision_core.event_io import EventsIterator

    rates = []
    for evs in EventsIterator(str(raw_path), delta_t=delta_t):
        rates.append(len(evs) / (delta_t / 1_000_000))
    if len(rates) > 1:
        rates = rates[:-1]  # final chunk may be shorter than delta_t, understating its rate
    return float(max(rates)) if rates else 0.0


def angular_range(scene_dir):
    """Unwrapped LP angle vs. host time, smoothed and differentiated, plus the total range covered."""
    positions = np.load(scene_dir / 'positions.npy')
    times = positions[:, 0] - positions[0, 0]
    angles = (positions[:, 1] * 360) / (MOTOR_STAGE_RATIO * MOTOR_FREV_STEP)
    angles = np.unwrap(angles, period=360)

    _, unique_indices = np.unique(angles, return_index=True)
    order = np.sort(unique_indices)
    times, angles = times[order], angles[order]

    median_dt = np.median(np.diff(times)) if len(times) > 1 else NOMINAL_POLL_INTERVAL
    sigma_samples = SMOOTHING_WINDOW_SAMPLES * NOMINAL_POLL_INTERVAL / max(median_dt, 1e-9)
    smoothed = gaussian_filter1d(angles, sigma_samples)
    velocities = pos_to_vel(times, smoothed)

    return times, angles, smoothed, velocities, float(np.ptp(angles))


def check_scene(scene_dir, config, output_dir):
    max_rate = whole_file_event_rate(scene_dir / 'rotation.raw')
    times, angles, smoothed, velocities, covered_deg = angular_range(scene_dir)
    expected_deg = config['num_periods'] * 180.0

    fig, ax = plt.subplots()
    ax.plot(times, angles, label='Unsmoothed')
    ax.plot(times, smoothed, label='Smoothed')
    ax.set_title(f'Angular position ({scene_dir.name})')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Position (deg)')
    ax.legend()
    fig.savefig(output_dir / f'{scene_dir.name}_ang_pos.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(times, velocities)
    ax.set_title(f'Angular velocity ({scene_dir.name})')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angular velocity (deg/s)')
    fig.savefig(output_dir / f'{scene_dir.name}_ang_vel.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    return {
        'max_event_rate': max_rate,
        'rate_exceeded': max_rate >= MAX_EVENT_RATE,
        'angular_range_deg': covered_deg,
        'expected_range_deg': expected_deg,
        'range_short': covered_deg < expected_deg - ANGLE_TOLERANCE_DEG,
    }


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = find_config_dirs(args.events_dir, args.scenes)
    if not scene_dirs:
        raise RuntimeError(f"No scene directories matching '{args.scenes}' in {args.events_dir}")
    print(f"{len(scene_dirs)} scene(s) to check.")

    rows = []
    for i, scene_dir in enumerate(scene_dirs, start=1):
        name = scene_dir.name
        print(f"[{i}/{len(scene_dirs)}] {name}")
        row = {'scene': name, 'error': ''}
        try:
            config = load_scene_metadata(scene_dir / 'other_data.csv')
            row.update(check_scene(scene_dir, config, output_dir))
        except Exception as e:
            print(f"    ERROR: {e}")
            row['error'] = str(e)
            rows.append(row)
            continue
        flags = []
        if row['rate_exceeded']:
            flags.append('rate_exceeded')
        if row['range_short']:
            flags.append('range_short')
        row['flags'] = ';'.join(flags)
        print(f"    max_rate={row['max_event_rate']:.3e} events/s, "
              f"range={row['angular_range_deg']:.1f} deg (expected {row['expected_range_deg']:.1f})"
              f"{'  ' + row['flags'] if flags else ''}")
        rows.append(row)

    fieldnames = ['scene', 'max_event_rate', 'rate_exceeded', 'angular_range_deg',
                 'expected_range_deg', 'range_short', 'flags', 'error']
    csv_path = output_dir / 'recording_health_report.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fieldnames})
    print(f"\nWrote {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Checks each scene's rotation recording for stage/event-rate red flags.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--events-dir', default='data/indoor_50/indoor_50_events',
                        help='Directory of scene subdirectories')
    parser.add_argument('--output-dir', default='data/indoor_50/recording_health',
                        help='Directory for the outputs')
    parser.add_argument('--scenes', default='*', help='Glob pattern selecting scene directory names')
    main(parser.parse_args())
