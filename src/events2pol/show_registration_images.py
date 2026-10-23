"""
Interactively displays one scene's full-size GT intensity and full-sensor event heatmap, one after
another, so their pixel coordinates can be read directly off the matplotlib toolbar by hovering --
for manually estimating the registration scale (GT px per sensor px) between two corresponding
features in the two images, to narrow check_registration.py's --min-scale/--max-scale search range.

Needs the Metavision SDK (reads .raw) and a real display -- run in .venv-metavision with OpenEB's
setup_env.sh sourced, in an interactive terminal (not headless/SSH-without-X).

No .raw-to-.hdf5 conversion: events are read directly via EventsIterator, nothing is cached to disk.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from events2pol.eval_bias_configs import find_config_dirs, load_scene_metadata
from events2pol.register import load_and_average_gt
from events2pol.register_sweep import first_period_counts, heatmap_from_counts


def show(image, title):
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image, cmap='viridis')
    ax.set_title(f"{title}\nHover to read pixel (x, y) in the toolbar. Close this window to continue.")
    ax.set_xlabel('x (px)')
    ax.set_ylabel('y (px)')
    plt.show()


def main(args):
    scene_dirs = find_config_dirs(args.events_dir, args.scene)
    if not scene_dirs:
        raise RuntimeError(f"No scene directory named '{args.scene}' in {args.events_dir}")
    scene_dir = scene_dirs[0]

    config = load_scene_metadata(scene_dir / 'other_data.csv')
    period = first_period_counts(scene_dir, config['start_angle'])
    heatmap = heatmap_from_counts(period['counts'])

    gt_path = Path(args.gt_dir) / f'{scene_dir.name}.h5'
    _, _, gt_intensity = load_and_average_gt(gt_path)

    show(gt_intensity, f'Full-size GT intensity ({scene_dir.name})')
    show(heatmap, f'Event heatmap ({scene_dir.name})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--events-dir', default='data/indoor_50/indoor_50_events')
    parser.add_argument('--gt-dir', default='data/indoor_50/indoor_50_gt')
    parser.add_argument('--scene', required=True, help="Scene directory name, e.g. 'scene_I1'")
    main(parser.parse_args())
