"""
Registers each indoor_50 scene's own FLIR GT capture to its own raw EVT3 event recording, at full
sensor resolution, independently per scene -- no model/inference, no .raw-to-.hdf5 conversion
(events are read directly from rotation.raw and accumulated in memory; nothing is cached to disk).

Unlike register_sweep.py (one GT shared across many bias configs of one physical scene, reduced to
one mapping via a cross-config median), this is the opposite shape: one scene, one rotation
recording, one own GT, no bias variants -- so register_sweep.py's and register.py's individual
functions are reused directly rather than its main().

The camera mount was also physically readjusted at least once partway through collection, so scenes
are expected to fall into a few mount-consistency clusters rather than share one global rigid
mapping. --clean-range names a scene-index range confirmed to share one fixed mount configuration;
its registration spread is the calibrated "how much do these parameters naturally vary scene-to-
scene under one fixed mount" baseline -- i.e. the actual parallax-at-this-baseline signal. Every
other scene's deviation from that cluster's median is reported on the same scale, and consecutive-
scene jumps outside the clean range are flagged as candidate (unconfirmed) mount-change points.

Registers against GT total intensity (s0), not DoLP: intensity structure (edges, objects) is
expected to correlate with where an event camera actually fires more directly than degree-of-
polarization does for ordinary photographed scenes (DoLP is the right choice only for a scene with
near-uniform intensity, which is not the case here).

Needs the Metavision SDK (reads .raw) -- run in .venv-metavision with OpenEB's setup_env.sh sourced.

Input:
    - events_dir: directory of scene subdirectories (as written by record_sweep.py): rotation.raw,
      positions.npy, ts_samples.npy, other_data.csv
    - gt_dir: FLIR .h5 captures, one per scene, named '<scene_name>.h5'
Output (in output_dir):
    - registration_report.csv: one row per scene
    - '<scene>_comparison.png': with --plot-comparison (default on)
    - cross_scene_params.png: scale/center_x/center_y vs. scene index, for spotting mount-change
      cluster boundaries by eye
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from events2pol.eval_bias_configs import MAX_EVENT_RATE, find_config_dirs, load_scene_metadata
from events2pol.register import (_crop_and_resize, load_and_average_gt, register_crop,
                                 save_comparison_plot)
from events2pol.register_sweep import (AT_BOUND_FRAC, SENSOR_HW, first_period_counts,
                                       heatmap_from_counts, sensor_mapping)

_SCENE_INDEX_RE = re.compile(r'(\d+)')


def scene_index(name):
    """Numeric index from a scene name like 'scene_I7' -> 7, for sorting/plotting in collection order."""
    m = _SCENE_INDEX_RE.search(name)
    return int(m.group(1)) if m else None


def parse_range(s):
    lo, hi = s.split('-')
    return int(lo), int(hi)


def _near(value, bound):
    """True if value sits within AT_BOUND_FRAC of a given search bound; bound=None is never near."""
    return bound is not None and abs(value - bound) <= AT_BOUND_FRAC * max(abs(bound), 1.0)


def check_scene(scene_dir, gt_path, args):
    config = load_scene_metadata(scene_dir / 'other_data.csv')
    period = first_period_counts(scene_dir, config['start_angle'])
    heatmap = heatmap_from_counts(period['counts'])

    gt_dolp, _, gt_intensity = load_and_average_gt(gt_path)
    gt_reference = gt_dolp if args.reference_channel == 'dolp' else gt_intensity
    reference_label = 'DoLP' if args.reference_channel == 'dolp' else 'Intensity'

    height = SENSOR_HW[0]
    min_crop_h = args.min_scale * height
    max_crop_h = args.max_scale * height
    crop_h, cx, cy, mi = register_crop(gt_reference, heatmap, target_hw=SENSOR_HW,
                                       min_crop_h=min_crop_h, max_crop_h=max_crop_h,
                                       num_heights=args.num_scales, num_positions=args.num_positions,
                                       denoise_heatmap=args.denoise_heatmap,
                                       min_center_x=args.min_center_x, max_center_x=args.max_center_x,
                                       min_center_y=args.min_center_y, max_center_y=args.max_center_y,
                                       powell_maxiter=args.powell_maxiter)
    scale = crop_h / height
    at_bound = (abs(scale - args.min_scale) <= AT_BOUND_FRAC * args.min_scale
                or abs(scale - args.max_scale) <= AT_BOUND_FRAC * args.max_scale
                or _near(cx, args.min_center_x) or _near(cx, args.max_center_x)
                or _near(cy, args.min_center_y) or _near(cy, args.max_center_y))
    excluded = period['max_rate'] > MAX_EVENT_RATE

    result = {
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
    }

    if args.plot_comparison:
        gt_registered = _crop_and_resize(gt_reference, crop_h, cx, cy, SENSOR_HW)
        comparison_path = Path(args.output_dir) / f'{scene_dir.name}_comparison.png'
        save_comparison_plot(gt_registered, heatmap, comparison_path,
                             title_suffix=f' ({scene_dir.name})', gt_reference_full=gt_reference,
                             crop_height=crop_h, center_x=cx, center_y=cy, target_hw=SENSOR_HW,
                             reference_label=reference_label, denoise_heatmap=args.denoise_heatmap)

    return result


def summarize_clean_cluster(rows, clean_indices):
    """
    Median registration + register_sweep.py-style spread (in sensor px) over the scenes confirmed
    to share one fixed mount configuration. Returns None if no usable scene falls in that range.
    """
    cluster_rows = [r for r in rows if r.get('index') in clean_indices and not r.get('error')
                    and not r.get('excluded')]
    if not cluster_rows:
        return None

    scale_med = float(np.median([r['scale'] for r in cluster_rows]))
    cx_med = float(np.median([r['center_x'] for r in cluster_rows]))
    cy_med = float(np.median([r['center_y'] for r in cluster_rows]))
    mapping = sensor_mapping(scale_med * SENSOR_HW[0], cx_med, cy_med)

    spread_cx = float(np.ptp([r['center_x'] for r in cluster_rows])) / scale_med
    spread_cy = float(np.ptp([r['center_y'] for r in cluster_rows])) / scale_med
    spread_edge = float(np.ptp([r['scale'] for r in cluster_rows])) / scale_med * SENSOR_HW[1] / 2.0

    return {
        'n_scenes': len(cluster_rows),
        'median_scale': scale_med,
        'median_center_x': cx_med,
        'median_center_y': cy_med,
        'spread_center_x_px': spread_cx,
        'spread_center_y_px': spread_cy,
        'spread_scale_at_edge_px': spread_edge,
        **mapping,
    }


def deviation_from_clean_median(row, summary):
    """Max of the center-x/center-y/scale-at-edge deviations from the clean cluster's median, in sensor px."""
    scale_med = summary['median_scale']
    d_cx = abs(row['center_x'] - summary['median_center_x']) / scale_med
    d_cy = abs(row['center_y'] - summary['median_center_y']) / scale_med
    d_edge = abs(row['scale'] - scale_med) / scale_med * SENSOR_HW[1] / 2.0
    return max(d_cx, d_cy, d_edge)


def report_breakpoint_candidates(rows, clean_indices, scale_ref, tolerance_px):
    """
    Prints consecutive-scene jumps in (scale, center_x, center_y) outside the known-clean range,
    calibrated against tolerance_px (the clean range's own spread). A flagging aid for visually
    confirming mount-change boundaries on cross_scene_params.png -- never an automatic hard split.
    """
    candidates = sorted((r for r in rows if r.get('index') is not None and not r.get('error')
                        and not r.get('excluded')), key=lambda r: r['index'])
    if len(candidates) < 2:
        return

    print("\nConsecutive-scene jumps outside the known-clean range (candidate mount-change points):")
    found = False
    for prev, cur in zip(candidates, candidates[1:]):
        if prev['index'] in clean_indices and cur['index'] in clean_indices:
            continue  # inside the confirmed-stable block, nothing to flag
        d_cx = abs(cur['center_x'] - prev['center_x']) / scale_ref
        d_cy = abs(cur['center_y'] - prev['center_y']) / scale_ref
        d_edge = abs(cur['scale'] - prev['scale']) / scale_ref * SENSOR_HW[1] / 2.0
        jump = max(d_cx, d_cy, d_edge)
        if jump > tolerance_px:
            found = True
            print(f"    between {prev['scene']} and {cur['scene']}: ~{jump:.1f} sensor px jump")
    if not found:
        print("    none found above tolerance -- but review cross_scene_params.png visually too.")


def plot_cross_scene_params(rows, output_path, clean_lo):
    """Plots scale/center_x/center_y vs. scene index, to spot step changes from a mount readjustment."""
    plot_rows = [r for r in rows if r.get('index') is not None and not r.get('error')]
    if len(plot_rows) < 2:
        return
    plot_rows.sort(key=lambda r: r['index'])
    idx = [r['index'] for r in plot_rows]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    for ax, key, label in zip(axes, ['scale', 'center_x', 'center_y'],
                              ['scale (GT px / sensor px)', 'center_x (GT px)', 'center_y (GT px)']):
        values = [r[key] for r in plot_rows]
        ax.plot(idx, values, marker='o')
        ax.axvline(clean_lo, color='gray', linestyle='--', linewidth=1)
        ax.set_ylabel(label)
    axes[-1].set_xlabel('scene index (N in scene_I<N>)')
    fig.suptitle('Registration parameters vs. scene index\n'
                "(dashed line: start of the confirmed-clean range; step changes elsewhere "
                "suggest a mount readjustment)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = find_config_dirs(args.events_dir, args.scenes)
    if not scene_dirs:
        raise RuntimeError(f"No scene directories matching '{args.scenes}' in {args.events_dir}")
    print(f"{len(scene_dirs)} scene(s) to register.")

    rows = []
    for i, scene_dir in enumerate(scene_dirs, start=1):
        name = scene_dir.name
        idx = scene_index(name)
        print(f"[{i}/{len(scene_dirs)}] {name}")
        row = {'scene': name, 'index': idx, 'error': ''}
        gt_path = Path(args.gt_dir) / f'{name}.h5'
        if not gt_path.exists():
            print(f"    SKIP: no GT file {gt_path}")
            row['error'] = 'gt_missing'
            rows.append(row)
            continue
        try:
            result = check_scene(scene_dir, gt_path, args)
        except Exception as e:
            print(f"    ERROR: {e}")
            row['error'] = str(e)
            rows.append(row)
            continue
        row.update(result)
        print(f"    scale={result['scale']:.4f} center=({result['center_x']:.1f},{result['center_y']:.1f}) "
              f"mi={result['mi']:.4f}{' AT_BOUND' if result['at_bound'] else ''}"
              f"{' EXCLUDED(rate)' if result['excluded'] else ''}")
        rows.append(row)

    clean_lo, clean_hi = args.clean_range
    clean_indices = set(range(clean_lo, clean_hi + 1))
    summary = summarize_clean_cluster(rows, clean_indices)

    for row in rows:
        if summary and not row.get('error') and not row.get('excluded'):
            dev = deviation_from_clean_median(row, summary)
            row['dev_from_clean_median_px'] = dev
            row['likely_different_cluster'] = dev > args.tolerance_px
        else:
            row['dev_from_clean_median_px'] = ''
            row['likely_different_cluster'] = ''

    plot_cross_scene_params(rows, output_dir / 'cross_scene_params.png', clean_lo)

    fieldnames = ['scene', 'index', 'num_events', 'duration_s', 'max_rate', 'scale', 'crop_height',
                 'center_x', 'center_y', 'mi', 'at_bound', 'excluded', 'dev_from_clean_median_px',
                 'likely_different_cluster', 'error']
    csv_path = output_dir / 'registration_report.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fieldnames})
    print(f"\nWrote {csv_path}")

    if summary:
        print(f"\nKnown-clean cluster (scene index {clean_lo}-{clean_hi}, n={summary['n_scenes']}): "
              f"median scale={summary['median_scale']:.4f}, "
              f"center=({summary['median_center_x']:.1f}, {summary['median_center_y']:.1f})")
        print(f"Spread in sensor px: center_x {summary['spread_center_x_px']:.2f}, "
              f"center_y {summary['spread_center_y_px']:.2f}, "
              f"scale(at edge) {summary['spread_scale_at_edge_px']:.2f}  "
              f"(tolerance {args.tolerance_px} px) -- this is the calibrated parallax-at-this-"
              "baseline signal for scenes sharing this one mount configuration.")
        report_breakpoint_candidates(rows, clean_indices, summary['median_scale'], args.tolerance_px)
    else:
        print("\nNo usable scenes in the known-clean range; cannot calibrate cross-scene spread.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Registers each scene's own FLIR GT capture to its own raw EVT3 event "
                    "recording, independently per scene, at full sensor resolution.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--events-dir', default='data/indoor_50/indoor_50_events',
                        help='Directory of scene subdirectories (rotation.raw, positions.npy, '
                            'ts_samples.npy, other_data.csv)')
    parser.add_argument('--gt-dir', default='data/indoor_50/indoor_50_gt',
                        help="Directory of FLIR .h5 captures, one per scene, named '<scene>.h5'")
    parser.add_argument('--output-dir', default='data/indoor_50/registration',
                        help='Directory for the outputs')
    parser.add_argument('--min-scale', type=float, required=True,
                        help='Smallest scale searched, in GT px per sensor px')
    parser.add_argument('--max-scale', type=float, required=True,
                        help='Largest scale searched, in GT px per sensor px')
    parser.add_argument('--num-scales', type=int, default=5,
                        help='Number of scales in the coarse grid')
    parser.add_argument('--num-positions', type=int, default=16,
                        help='Number of center positions searched per axis (cx, cy) at each '
                            'coarse-grid height; raise this for scenes whose fit lands exactly on '
                            'the default grid boundary (a sign the coarse search, not just Powell, '
                            'needs to look harder)')
    parser.add_argument('--min-center-x', type=float, default=None,
                        help='Smallest center_x searched, in GT px. Unset searches the full valid '
                            'range (same as before this option existed)')
    parser.add_argument('--max-center-x', type=float, default=None,
                        help='Largest center_x searched, in GT px')
    parser.add_argument('--min-center-y', type=float, default=None,
                        help='Smallest center_y searched, in GT px')
    parser.add_argument('--max-center-y', type=float, default=None,
                        help='Largest center_y searched, in GT px')
    parser.add_argument('--powell-maxiter', type=int, default=None,
                        help="Caps Powell's refinement iterations (and 20x that in function "
                            'evaluations), bounding its worst-case runtime at some cost in '
                            'precision. Unset uses scipy default (len(x0)*1000=3000), same as '
                            'before this option existed -- on a noisy (--no-denoise-heatmap) '
                            'objective or a coarse point sitting at a tight center bound, Powell '
                            'can otherwise take 20-90+ minutes per scene instead of seconds')
    parser.add_argument('--denoise-heatmap', dest='denoise_heatmap', action='store_true', default=True,
                        help='Median-filter the event heatmap before MI scoring (default on)')
    parser.add_argument('--no-denoise-heatmap', dest='denoise_heatmap', action='store_false',
                        help='Score MI against the raw event heatmap instead of the median-'
                            'filtered version, to test whether denoising itself is distorting '
                            'the registration rather than just stripping impulsive noise')
    parser.add_argument('--reference-channel', choices=['intensity', 'dolp'], default='intensity',
                        help='GT channel to register against. Intensity is the default (matches '
                            "register.py's own rationale: intensity structure correlates with "
                            'event-count structure better than DoLP for ordinary scenes). DoLP is '
                            'a fallback for scenes where intensity registration keeps failing.')
    parser.add_argument('--scenes', default='*', help='Glob pattern selecting scene directory names')
    parser.add_argument('--tolerance-px', type=float, default=2.0,
                        help="Largest acceptable deviation from the known-clean cluster's median, "
                            'in sensor px')
    parser.add_argument('--clean-range', type=parse_range, default=(20, 50),
                        help="Scene index range (inclusive) confirmed to share one fixed mount "
                            "configuration, e.g. '20-50'")
    parser.add_argument('--plot-comparison', dest='plot_comparison', action='store_true', default=True,
                        help='Save a comparison plot per scene (default on)')
    parser.add_argument('--no-plot-comparison', dest='plot_comparison', action='store_false',
                        help='Skip per-scene comparison plots')
    main(parser.parse_args())
