"""
Registers one shared FLIR GT capture to every bias configuration of a sweep, then reduces the
per-configuration results to a single GT --> sensor mapping.

Every configuration of a sweep records the same scene under the same illumination, so the true
registration is the same for all of them; registering each independently is a consistency check.

The event heatmap for a configuration is the ON+OFF count image over the first 180 deg period of
its rotation recording, registered against GT DoLP with register.register_crop(). DoLP rather
than intensity, because the rotating polarizer produces events in proportion to how polarized a
pixel is, while intensity can be uniform across the scene (e.g. an LCD monitor with its
polarizing film removed).

Registration is done at full sensor resolution, so crop_height / center_x / center_y describe
the GT box that corresponds to the whole 1280x720 sensor.

Requires the Metavision SDK (reads .raw), so run it in the events2pol conda environment.

Input:
    - sweep_dir: Directory of configuration subdirectories, as written by sweep_bias_configs.py.
      Only rotation.raw, positions.npy, ts_samples.npy, and other_data.csv are read.
    - gt: FLIR .h5 capture of the scene
Output (in output_dir):
    - registration_report.csv: One row per configuration
    - registration.json: Median registration over the configurations that were not excluded,
      and the explicit GT <--> sensor pixel mapping
    - {config}_comparison.png: With --plot-comparison, one per configuration
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from events2pol.eval_bias_configs import (BIAS_NAMES, MAX_EVENT_RATE, US_PER_S, convert_positions,
                                          find_config_dirs, load_scene_metadata)
from events2pol.register import load_and_average_gt, register_crop, save_comparison_plot
from events2pol.utils.image_utils import crop_and_resize

# EVK4 sensor geometry, (H, W).
SENSOR_HW = (720, 1280)

# EventsIterator slice size in microseconds. Short, so that reading stops close to the end of the
# first period rather than up to a whole slice past it.
DELTA_T = 100_000

# A fitted scale within this fraction of either search limit is flagged as at_bound: the true
# scale may lie outside the searched range.
AT_BOUND_FRAC = 0.01


def first_period_counts(config_dir, start_angle: float, delta_t: int = DELTA_T) -> dict:
    """
    Per-pixel ON+OFF event counts over the first 180 deg period of a configuration's rotation
    recording.

    The period is [start_angle, start_angle + 180] in LP angle. Its time window is found by
    mapping the logged stage positions into the file's timestamp domain with convert_positions()
    and interpolating angle --> time. Only the first event's timestamp is known when the window is
    computed, so the EVT3 wrap count is recovered from it alone (see convert_positions()).

    Reading stops at the first slice that reaches the end of the window, so only the start of the
    file is read.

    Returns:
        Dict with:
            counts: SENSOR_HW int64 array
            num_events: Number of events counted
            duration_s: Length of the window
            max_rate: Highest per-slice event rate inside the window (events / s)
    """
    from metavision_core.event_io import EventsIterator

    config_dir = Path(config_dir)
    positions = np.load(config_dir / 'positions.npy')
    ts_samples = np.load(config_dir / 'ts_samples.npy')

    slices = iter(EventsIterator(input_path=str(config_dir / 'rotation.raw'), delta_t=delta_t,
                                 do_time_shifting=False))
    first_slice = next((evs for evs in slices if len(evs)), None)
    if first_slice is None:
        raise ValueError(f"{config_dir / 'rotation.raw'} contains no events.")

    positions_arr = convert_positions(positions, ts_samples, (first_slice['t'][0], None))
    t_start, t_end = np.interp([start_angle, start_angle + 180.0],
                               positions_arr[:, 1], positions_arr[:, 0])

    height, width = SENSOR_HW
    counts = np.zeros(height * width, dtype=np.int64)
    num_events = 0
    max_rate = 0.0

    def accumulate(evs):
        nonlocal num_events, max_rate
        evs = evs[(evs['t'] >= t_start) & (evs['t'] < t_end)]
        num_events += len(evs)
        # Rate over a whole slice; the slices at either end of the window are partly outside it,
        # which can only understate their rate.
        max_rate = max(max_rate, len(evs) / (delta_t / US_PER_S))
        # Flattened pixel index y * W + x, so one bincount replaces a 2-D scatter-add.
        counts[:] += np.bincount(evs['y'].astype(np.int64) * width + evs['x'],
                                 minlength=height * width)

    accumulate(first_slice)
    for evs in slices:
        if len(evs) == 0:
            continue
        accumulate(evs)
        if evs['t'][-1] >= t_end:
            break

    return {
        'counts': counts.reshape(height, width),
        'num_events': num_events,
        'duration_s': (t_end - t_start) / US_PER_S,
        'max_rate': max_rate,
    }


def heatmap_from_counts(counts: np.ndarray) -> np.ndarray:
    """
    log1p-compresses and max-normalizes a count image to [0, 1], the same treatment
    register.compute_event_heatmap() gives its histogram.
    """
    heatmap = np.log1p(counts.astype(np.float64))
    heatmap = heatmap / max(heatmap.max(), 1e-6)
    return heatmap.astype(np.float32)


def sensor_mapping(crop_h: float, center_x: float, center_y: float) -> dict:
    """
    Explicit mapping between sensor pixels and GT pixels for a registration.

    The registered GT box (crop_h tall, centered at (center_x, center_y)) is resized onto the
    whole sensor, so one sensor pixel spans scale = crop_h / H GT pixels on each axis. With pixel
    i covering the continuous interval [i, i+1) in both frames, the center of sensor pixel
    (sx, sy) lies at GT coordinates
        gx = gx0 + scale * (sx + 0.5),  gy = gy0 + scale * (sy + 0.5)
    where (gx0, gy0) is the GT position of the sensor's top-left corner.
    """
    height, width = SENSOR_HW
    scale = crop_h / height
    return {
        'scale': scale,
        'gx0': center_x - scale * width / 2.0,
        'gy0': center_y - scale * height / 2.0,
    }


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config_dirs = find_config_dirs(args.sweep_dir, args.configs)
    if not config_dirs:
        raise RuntimeError(f"No configuration directories matching '{args.configs}' in "
                           f"{args.sweep_dir}")
    print(f"{len(config_dirs)} configuration(s) to register.")

    gt_dolp, _, _ = load_and_average_gt(args.gt)

    height = SENSOR_HW[0]
    min_crop_h = args.min_scale * height
    max_crop_h = args.max_scale * height

    rows = []
    for i, config_dir in enumerate(config_dirs, start=1):
        name = config_dir.name
        print(f"[{i}/{len(config_dirs)}] {name}")
        config = load_scene_metadata(config_dir / 'other_data.csv')

        period = first_period_counts(config_dir, config['start_angle'])
        heatmap = heatmap_from_counts(period['counts'])

        crop_h, cx, cy, mi = register_crop(gt_dolp, heatmap, target_hw=SENSOR_HW,
                                           min_crop_h=min_crop_h, max_crop_h=max_crop_h,
                                           num_heights=args.num_scales)
        scale = crop_h / height
        at_bound = (abs(scale - args.min_scale) <= AT_BOUND_FRAC * args.min_scale
                    or abs(scale - args.max_scale) <= AT_BOUND_FRAC * args.max_scale)
        # A saturated recording's heatmap does not reflect the scene, and eval_bias_configs.py
        # skips these configurations anyway.
        excluded = period['max_rate'] > MAX_EVENT_RATE

        print(f"    {period['num_events']:,} events over {period['duration_s']:.2f} s, "
              f"scale={scale:.4f}, center=({cx:.1f}, {cy:.1f}), MI={mi:.4f}"
              f"{', AT BOUND' if at_bound else ''}{', EXCLUDED (rate)' if excluded else ''}")

        rows.append({
            'config': name,
            **{bias: config[bias] for bias in BIAS_NAMES},
            'num_events': period['num_events'],
            'duration_s': period['duration_s'],
            'max_rate': period['max_rate'],
            'scale': scale,
            'crop_height': crop_h,
            'center_x': cx,
            'center_y': cy,
            'mi': mi,
            'at_bound': at_bound,
            'excluded': excluded,
        })

        if args.plot_comparison:
            gt_registered = crop_and_resize(gt_dolp, crop_h, cx, cy, SENSOR_HW)
            save_comparison_plot(gt_registered, heatmap, output_dir / f'{name}_comparison.png',
                                 title_suffix=f' ({name})', gt_reference_full=gt_dolp,
                                 crop_height=crop_h, center_x=cx, center_y=cy,
                                 target_hw=SENSOR_HW, reference_label="DoLP")

    with open(output_dir / 'registration_report.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    used = [row for row in rows if not row['excluded']]
    if not used:
        print("Every configuration was excluded; no registration.json written.")
        return

    median_crop_h = float(np.median([row['crop_height'] for row in used]))
    median_cx = float(np.median([row['center_x'] for row in used]))
    median_cy = float(np.median([row['center_y'] for row in used]))
    mapping = sensor_mapping(median_crop_h, median_cx, median_cy)

    # Spreads expressed in sensor pixels, so they compare directly with the patch size. A center
    # spread in GT pixels divides by the scale. A scale spread moves pixels in proportion to their
    # distance from the sensor center, so it is stated as the displacement at the left/right edge.
    scale_med = mapping['scale']
    spread_cx = np.ptp([row['center_x'] for row in used]) / scale_med
    spread_cy = np.ptp([row['center_y'] for row in used]) / scale_med
    spread_edge = np.ptp([row['scale'] for row in used]) / scale_med * SENSOR_HW[1] / 2.0
    consistent = max(spread_cx, spread_cy, spread_edge) <= args.tolerance_px

    print(f"\nMedian over {len(used)} configuration(s): scale={scale_med:.4f}, "
          f"center=({median_cx:.1f}, {median_cy:.1f})")
    print(f"Spread in sensor px: center x {spread_cx:.2f}, center y {spread_cy:.2f}, "
          f"scale (at edge) {spread_edge:.2f}  (tolerance {args.tolerance_px} px)"
          f"{'' if consistent else '  -- INCONSISTENT'}")

    with open(output_dir / 'registration.json', 'w') as file:
        json.dump({
            'gt_file': str(args.gt),
            'sensor_hw': list(SENSOR_HW),
            'crop_height': median_crop_h,
            'center_x': median_cx,
            'center_y': median_cy,
            **mapping,
            'mapping': 'gx = gx0 + scale * (sx + 0.5), gy = gy0 + scale * (sy + 0.5)',
            'num_configs_used': len(used),
            'spread_px': {'center_x': spread_cx, 'center_y': spread_cy, 'scale_at_edge': spread_edge},
            'consistent': bool(consistent),
        }, file, indent=2)
    print(f"Wrote {output_dir / 'registration_report.csv'} and {output_dir / 'registration.json'}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Registers one GT capture to every configuration of a bias sweep.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--sweep-dir', required=True,
                        help='Directory of configuration subdirectories')
    parser.add_argument('--gt', required=True, help='FLIR .h5 capture of the scene')
    parser.add_argument('--output-dir', required=True, help='Directory for the outputs')
    parser.add_argument('--min-scale', type=float, required=True,
                        help='Smallest scale searched, in GT px per sensor px')
    parser.add_argument('--max-scale', type=float, required=True,
                        help='Largest scale searched, in GT px per sensor px')
    parser.add_argument('--num-scales', type=int, default=5,
                        help='Number of scales in the coarse grid')
    parser.add_argument('--configs', default='*',
                        help='Glob pattern selecting configuration directory names')
    parser.add_argument('--tolerance-px', type=float, default=2.0,
                        help='Largest acceptable spread across configurations, in sensor px')
    parser.add_argument('--plot-comparison', action='store_true',
                        help='Save a comparison plot per configuration')
    main(parser.parse_args())
