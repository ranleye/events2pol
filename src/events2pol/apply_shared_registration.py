"""
Applies one fixed (crop_height, center_x, center_y) registration mapping -- typically the median
over many independently-registered scenes -- to every scene's own GT and event heatmap, and saves a
comparison plot for each. No per-scene search: this is for visually checking whether a single
shared mapping (justified when one rigid camera-to-camera relationship holds across scenes, since
the mount itself doesn't change) works as well as, or better than, per-scene independent
registration -- see check_registration.py's cross-scene consistency findings.

Needs the Metavision SDK (reads .raw) -- run in .venv-metavision with OpenEB's setup_env.sh sourced.
No .raw-to-.hdf5 conversion: events are read directly via EventsIterator, nothing is cached to disk.

Input:
    - events_dir, gt_dir: same as check_registration.py
    - crop-height, center-x, center-y: the fixed mapping to apply (sensor target_hw=(720,1280))
Output (in output_dir):
    - '<scene>_comparison.png' for every scene
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from events2pol.eval_bias_configs import find_config_dirs, load_scene_metadata
from events2pol.register import load_and_average_gt, save_comparison_plot
from events2pol.register_sweep import SENSOR_HW, first_period_counts, heatmap_from_counts
from events2pol.utils.image_utils import crop_and_resize


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scene_dirs = find_config_dirs(args.events_dir, args.scenes)
    if not scene_dirs:
        raise RuntimeError(f"No scene directories matching '{args.scenes}' in {args.events_dir}")
    print(f"{len(scene_dirs)} scene(s) to render with the shared mapping "
          f"(crop_height={args.crop_height:.2f}, center=({args.center_x:.2f},{args.center_y:.2f})).")

    reference_label = 'DoLP' if args.reference_channel == 'dolp' else 'Intensity'

    for i, scene_dir in enumerate(scene_dirs, start=1):
        name = scene_dir.name
        print(f"[{i}/{len(scene_dirs)}] {name}")
        gt_path = Path(args.gt_dir) / f'{name}.h5'
        if not gt_path.exists():
            print(f"    SKIP: no GT file {gt_path}")
            continue
        try:
            config = load_scene_metadata(scene_dir / 'other_data.csv')
            period = first_period_counts(scene_dir, config['start_angle'])
            heatmap = heatmap_from_counts(period['counts'])

            gt_dolp, _, gt_intensity = load_and_average_gt(gt_path)
            gt_reference = gt_dolp if args.reference_channel == 'dolp' else gt_intensity

            gt_registered = crop_and_resize(gt_reference, args.crop_height, args.center_x,
                                            args.center_y, SENSOR_HW)
            if gt_registered is None:
                print(f"    SKIP: shared mapping falls outside {name}'s GT bounds")
                continue
            comparison_path = output_dir / f'{name}_comparison.png'
            save_comparison_plot(gt_registered, heatmap, comparison_path,
                                 title_suffix=f' ({name}, shared mapping)',
                                 gt_reference_full=gt_reference, crop_height=args.crop_height,
                                 center_x=args.center_x, center_y=args.center_y,
                                 target_hw=SENSOR_HW, reference_label=reference_label)
        except Exception as e:
            print(f"    ERROR: {e}")

    print(f"\nWrote comparison plots to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Applies one fixed registration mapping to every scene, for visually checking '
                    'whether a single shared mapping works across the whole dataset.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--events-dir', default='data/indoor_50/indoor_50_events', help='Directory of scene subdirectories')
    parser.add_argument('--gt-dir', default='data/indoor_50/indoor_50_gt', help='Directory of FLIR .h5 captures')
    parser.add_argument('--output-dir', required=True, help='Directory for the comparison plots')
    parser.add_argument('--crop-height', type=float, required=True, help='Fixed crop height, in GT px')
    parser.add_argument('--center-x', type=float, required=True, help='Fixed crop center x, in GT px')
    parser.add_argument('--center-y', type=float, required=True, help='Fixed crop center y, in GT px')
    parser.add_argument('--reference-channel', choices=['intensity', 'dolp'], default='intensity',
                        help='GT channel to render against')
    parser.add_argument('--scenes', default='*', help='Glob pattern selecting scene directory names')
    main(parser.parse_args())
