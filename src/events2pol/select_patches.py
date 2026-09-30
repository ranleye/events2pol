"""
Interactive tool for choosing patch origins, in full-sensor coordinates, from registered GT.

Uses the mapping written by register_sweep.py to resample GT DoLP and AoP onto the 1280x720
sensor grid, so coordinates read off the plot are the ones eval_bias_configs.py takes.

Figure:
    (a) Full GT DoLP, with the sensor's field of view outlined in red
    (b) GT DoLP in sensor coordinates
    (c) GT AoP in sensor coordinates (deg)
    (d) With --config-dir, that configuration's first-period rotation heatmap; otherwise empty
    (b)-(d) share axes, so zooming or panning one moves all three.

Left-clicking in (b)-(d) (with the toolbar's zoom/pan tools off) places a grid of --grid x --grid
patches whose top-left patch origin is the pixel under the cursor. Patches are --gap pixels
apart. Clicking again moves the grid. Each placement prints a summary of the grid's statistics.
When the window is closed, the last grid placed is added to the --output json file under the
first unused key 'set_1', 'set_2', ...; existing keys are left unchanged. Closing without placing
a grid writes nothing.

--patches draws previously chosen sets, given as a json file {"set name": [[x, y], ...], ...},
and prints each patch's statistics and a summary per set.

Notes:
    - register.apply_registration() rounds the GT box to whole GT pixels, which can shift the
      resampled layers by up to about 0.7 sensor pixels.
    - AoP statistics use the doubled angle, since AoP is periodic in 180 deg.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from events2pol.register import apply_registration, load_and_average_gt

SENSOR_HW = (720, 1280)

# Colours for --patches sets, in order. Chosen to stand out on viridis and hsv.
SET_COLORS = ('white', 'red', 'black', 'magenta', 'cyan')

# Colour of the grid placed by clicking.
CLICK_COLOR = 'orange'

# Key prefix for sets saved to --output; the first unused 'set_{n}' is used.
SET_KEY_PREFIX = 'set_'


def load_registration(path) -> dict:
    with open(path, 'r') as file:
        return json.load(file)


def sensor_frame_layers(gt_path, reg: dict) -> tuple:
    """
    Loads the GT capture and resamples DoLP and AoP onto the sensor grid.

    Returns:
        (dolp_full, dolp, aop_deg): the full-resolution GT DoLP, and DoLP and AoP (deg, [0, 180))
        in sensor coordinates.
    """
    dolp_full, aop_full, _ = load_and_average_gt(gt_path)
    dolp, aop = apply_registration(dolp_full, aop_full, reg['crop_height'], reg['center_x'],
                                   reg['center_y'], target_hw=SENSOR_HW)
    return dolp_full, dolp, np.degrees(aop)


def patch_stats(dolp: np.ndarray, aop_deg: np.ndarray, x: int, y: int, size: int) -> dict:
    """
    DoLP mean and std, and AoP circular mean and spread, over the patch
    [x, x + size) x [y, y + size).

    AoP is doubled before averaging so that angles near 0 and near 180 deg average correctly.
    The resultant length R of the doubled angles gives the circular standard deviation
    sqrt(-2 ln R), which is halved to return to AoP units.
    """
    d = dolp[y:y + size, x:x + size]
    doubled = np.exp(2j * np.radians(aop_deg[y:y + size, x:x + size]))
    resultant = doubled.mean()
    r = min(abs(resultant), 1.0)
    return {
        'dolp_mean': float(d.mean()),
        'dolp_std': float(d.std()),
        'aop_mean': float(np.degrees(np.angle(resultant)) / 2.0 % 180.0),
        'aop_spread': float(np.degrees(np.sqrt(-2.0 * np.log(r))) / 2.0) if r > 0 else float('nan'),
    }


def format_stats(x: int, y: int, stats: dict) -> str:
    return (f"origin ({x:4d}, {y:4d})  DoLP {stats['dolp_mean']:.3f} +/- {stats['dolp_std']:.3f}"
            f"  AoP {stats['aop_mean']:6.1f} deg, spread {stats['aop_spread']:.1f} deg")


def draw_patch(axes, x: int, y: int, size: int, color: str) -> list:
    """
    Outlines one patch on every axis in axes. Returns the Rectangle artists, so they can be
    removed later.
    """
    # imshow centres pixel i on coordinate i, so a patch starting at pixel x has its edge at x - 0.5.
    return [ax.add_patch(Rectangle((x - 0.5, y - 0.5), size, size, edgecolor=color,
                                   facecolor='none', linewidth=1.5))
            for ax in axes]


def grid_origins(x0: int, y0: int, n: int, size: int, gap: int) -> list:
    """
    Origins of an n x n grid of patches, row by row, starting at (x0, y0). Neighbouring patches
    are separated by gap pixels, so origins are size + gap apart.
    """
    stride = size + gap
    return [[x0 + col * stride, y0 + row * stride] for row in range(n) for col in range(n)]


def print_set_summary(stats: list):
    """
    Summary of one set: the range of patch mean DoLP, the mean within-patch DoLP std, and the
    set's AoP with each patch's deviation from it (circular, on doubled angles).
    """
    means = np.array([s['dolp_mean'] for s in stats])
    within_std = np.mean([s['dolp_std'] for s in stats])
    aops = np.array([s['aop_mean'] for s in stats])
    set_aop = np.degrees(np.angle(np.exp(2j * np.radians(aops)).mean())) / 2.0 % 180.0
    # AoP is periodic in 180 deg, so deviations are wrapped into [-90, 90).
    deviations = (aops - set_aop + 90.0) % 180.0 - 90.0
    print(f"  patch mean DoLP range: {means.min():.3f} .. {means.max():.3f}  "
          f"(mean within-patch std {within_std:.3f})")
    print(f"  set AoP {set_aop:.1f} deg, patch deviations {deviations.min():+.1f} .. "
          f"{deviations.max():+.1f} deg")


def print_patch_sets(patch_sets: dict, dolp, aop_deg, size: int):
    """
    Prints each patch's statistics, then a summary per set (see print_set_summary).
    """
    for name, origins in patch_sets.items():
        print(f"\n=== {name}: {len(origins)} patch(es) ===")
        stats = [patch_stats(dolp, aop_deg, x, y, size) for x, y in origins]
        for (x, y), s in zip(origins, stats):
            print("  " + format_stats(x, y, s))
        print_set_summary(stats)


def save_patch_set(path, origins: list) -> str:
    """
    Adds origins to the json file at path under the first unused key 'set_1', 'set_2', ...,
    leaving existing keys unchanged. Creates the file if it does not exist. Returns the key used.
    """
    path = Path(path)
    patch_sets = {}
    if path.exists():
        with open(path, 'r') as file:
            patch_sets = json.load(file)

    n = 1
    while f'{SET_KEY_PREFIX}{n}' in patch_sets:
        n += 1
    key = f'{SET_KEY_PREFIX}{n}'
    patch_sets[key] = origins

    with open(path, 'w') as file:
        json.dump(patch_sets, file, indent=2)
    return key


def main(args):
    reg = load_registration(args.registration)
    gt_path = args.gt or reg['gt_file']
    dolp_full, dolp, aop_deg = sensor_frame_layers(gt_path, reg)
    height, width = SENSOR_HW
    size = args.patch_size

    heatmap = None
    if args.config_dir:
        # Imported here because it needs the Metavision SDK.
        from events2pol.eval_bias_configs import load_scene_metadata
        from events2pol.register_sweep import first_period_counts, heatmap_from_counts
        config = load_scene_metadata(Path(args.config_dir) / 'other_data.csv')
        heatmap = heatmap_from_counts(
            first_period_counts(args.config_dir, config['start_angle'])['counts'])

    fig = plt.figure(figsize=(16, 10))
    ax_full = fig.add_subplot(2, 2, 1)
    ax_dolp = fig.add_subplot(2, 2, 2)
    ax_aop = fig.add_subplot(2, 2, 3, sharex=ax_dolp, sharey=ax_dolp)
    ax_heat = fig.add_subplot(2, 2, 4, sharex=ax_dolp, sharey=ax_dolp)
    sensor_axes = (ax_dolp, ax_aop, ax_heat)

    im = ax_full.imshow(dolp_full, cmap='viridis', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax_full, label='DoLP')
    ax_full.add_patch(Rectangle((reg['gx0'], reg['gy0']), width * reg['scale'],
                                height * reg['scale'], edgecolor='red', facecolor='none',
                                linewidth=2))
    ax_full.set_title('(a) Full GT DoLP (GT px), sensor field of view in red')

    im = ax_dolp.imshow(dolp, cmap='viridis', vmin=0, vmax=1)
    fig.colorbar(im, ax=ax_dolp, label='DoLP')
    ax_dolp.set_title('(b) GT DoLP (sensor px)')

    im = ax_aop.imshow(aop_deg, cmap='hsv', vmin=0, vmax=180)
    fig.colorbar(im, ax=ax_aop, label='AoP (deg)')
    ax_aop.set_title('(c) GT AoP (sensor px)')

    if heatmap is not None:
        im = ax_heat.imshow(heatmap, cmap='viridis')
        fig.colorbar(im, ax=ax_heat, label='Event count (log1p, normalized)')
        ax_heat.set_title('(d) First-period heatmap (sensor px)')
    else:
        ax_heat.imshow(np.zeros(SENSOR_HW), cmap='gray')
        ax_heat.set_title('(d) No --config-dir given')

    if args.patches:
        with open(args.patches, 'r') as file:
            patch_sets = json.load(file)
        for (name, origins), color in zip(patch_sets.items(), SET_COLORS):
            for x, y in origins:
                draw_patch(sensor_axes, x, y, size, color)
        print_patch_sets(patch_sets, dolp, aop_deg, size)
        print(f"\nSet colours: {dict(zip(patch_sets, SET_COLORS))}")

    # The grid currently placed: its origins, and the artists drawing it (removed on the next
    # click).
    state = {'origins': None, 'artists': []}
    # Distance from the grid's first origin to the far edge of its last patch, on either axis.
    grid_extent = (args.grid - 1) * (size + args.gap) + size

    def on_click(event):
        if event.button != 1 or event.inaxes not in sensor_axes or event.xdata is None:
            return
        # Zoom and pan also use left clicks; only place a grid when neither is active.
        toolbar = fig.canvas.toolbar
        if toolbar is not None and toolbar.mode != '':
            return
        x, y = int(round(event.xdata)), int(round(event.ydata))
        if not (0 <= x <= width - grid_extent and 0 <= y <= height - grid_extent):
            print(f"origin ({x}, {y}) puts the grid outside the sensor.")
            return

        for artist in state['artists']:
            artist.remove()
        origins = grid_origins(x, y, args.grid, size, args.gap)
        state['origins'] = origins
        state['artists'] = [artist for ox, oy in origins
                            for artist in draw_patch(sensor_axes, ox, oy, size, CLICK_COLOR)]

        print(f"\nGrid at ({x}, {y}): {args.grid}x{args.grid} patches, "
              f"{grid_extent} px square")
        print_set_summary([patch_stats(dolp, aop_deg, ox, oy, size) for ox, oy in origins])
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', on_click)
    fig.tight_layout()
    # Blocks until the window is closed.
    plt.show()

    if state['origins'] is None:
        print("No grid placed; nothing saved.")
        return
    output = args.output or Path(args.registration).parent / 'patch_sets.json'
    key = save_patch_set(output, state['origins'])
    print(f"Saved grid as '{key}' in {output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Choose patch origins in sensor coordinates from registered GT.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--registration', required=True,
                        help='registration.json written by register_sweep.py')
    parser.add_argument('--gt', default=None,
                        help="FLIR .h5 capture. Defaults to the registration's gt_file.")
    parser.add_argument('--patch-size', type=int, default=8, help='Patch side length (px)')
    parser.add_argument('--grid', type=int, default=6,
                        help='Patches per row and per column of the grid placed by clicking')
    parser.add_argument('--gap', type=int, default=8,
                        help='Gap between neighbouring patches in the grid (px)')
    parser.add_argument('--output', default=None,
                        help="json file the grid is added to on close. Defaults to "
                             "patch_sets.json next to --registration.")
    parser.add_argument('--patches', default=None,
                        help='json file of patch sets to draw and summarize')
    parser.add_argument('--config-dir', default=None,
                        help='Configuration directory whose first-period heatmap to show in (d)')
    main(parser.parse_args())
