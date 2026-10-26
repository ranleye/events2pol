"""
Saves, per scene, one diagnostic PNG showing the 4 native-sensor crop windows
(raw_to_phase_cropped_events.CROP_WINDOWS) as colored rectangles over both the scene's registered
GT DoLP and its first-period event-count heatmap, at full 1280x720 sensor resolution -- for the
dataset owner's own visual review of whether cropA/cropB (the +/-90 deg rotation pair) actually
capture meaningfully different scene content from cropL/cropR (the 0/180 deg pair), given their
overlapping x-ranges (see raw_to_phase_cropped_events.py's module docstring).

Needs the Metavision SDK (reads rotation.raw via register_sweep.first_period_counts()) -- run in
.venv-metavision with OpenEB's setup_env.sh sourced.

Input:
    - events_dir, gt_dir, registration_dir: same layout as raw_to_phase_cropped_events.py
Output:
    - output_dir/'<scene>_crop_windows.png': 2-panel figure, GT DoLP (left) and the event heatmap
      (right), both in sensor coordinates, with cropL/cropR/cropA/cropB outlined and labeled.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from events2pol.eval_bias_configs import find_config_dirs, load_scene_metadata
from events2pol.register import apply_registration, load_and_average_gt
from events2pol.register_sweep import SENSOR_HW, first_period_counts, heatmap_from_counts
from events2pol.raw_to_phase_cropped_events import CROP_WINDOWS, load_scene_registration

# Distinct, high-contrast colors for the 4 windows, chosen to stand out on both viridis (DoLP) and
# the event heatmap. The 0/180 pair (cropL/cropR) and the +/-90 pair (cropA/cropB) use visually
# related color pairs so the two rotation groups are easy to tell apart at a glance.
WINDOW_COLORS = {
    "cropL": "red",
    "cropR": "deeppink",
    "cropA": "lime",
    "cropB": "yellow",
}


def plot_crop_windows(scene_dir, registration_csv_path, gt_h5_path, output_path):
    """
    Saves one scene's crop-window diagnostic PNG. See module docstring for the exact layout.
    """
    metadata = load_scene_metadata(scene_dir / "other_data.csv")
    reg = load_scene_registration(registration_csv_path)

    gt_dolp_full, gt_aop_full, _ = load_and_average_gt(gt_h5_path)
    gt_dolp_sensor, _ = apply_registration(
        gt_dolp_full,
        gt_aop_full,
        reg["crop_height"],
        reg["center_x"],
        reg["center_y"],
        target_hw=SENSOR_HW,
    )

    period = first_period_counts(scene_dir, metadata["start_angle"])
    heatmap = heatmap_from_counts(period["counts"])

    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    im0 = axes[0].imshow(gt_dolp_sensor, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im0, ax=axes[0], label="DoLP")
    axes[0].set_title(f"GT DoLP (sensor px) -- {scene_dir.name}")

    im1 = axes[1].imshow(heatmap, cmap="viridis", vmin=0, vmax=1)
    fig.colorbar(im1, ax=axes[1], label="Event count (log1p, normalized)")
    axes[1].set_title(f"First-period event heatmap (sensor px) -- {scene_dir.name}")

    for window, (x0, y0, x1, y1) in CROP_WINDOWS.items():
        color = WINDOW_COLORS[window]
        for ax in axes:
            ax.add_patch(
                Rectangle(
                    (x0 - 0.5, y0 - 0.5),
                    x1 - x0,
                    y1 - y0,
                    edgecolor=color,
                    facecolor="none",
                    linewidth=2,
                )
            )
        axes[1].text(
            x0 + 5, y0 + 15, window, color=color, fontsize=11, fontweight="bold"
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(args):
    scene_dirs = find_config_dirs(args.events_dir, args.scenes)
    if not scene_dirs:
        raise RuntimeError(f"No scene directories matching '{args.scenes}' in {args.events_dir}")
    print(f"{len(scene_dirs)} scene(s) to plot.")

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    gt_root = Path(args.gt_dir)
    registration_root = Path(args.registration_dir)

    for i, scene_dir in enumerate(scene_dirs, start=1):
        scene_name = scene_dir.name
        print(f"[{i}/{len(scene_dirs)}] {scene_name}")

        gt_path = gt_root / f"{scene_name}.h5"
        registration_csv = registration_root / scene_name / "registration_report.csv"
        if not gt_path.is_file():
            print(f"    SKIP: no GT file '{gt_path}'")
            continue
        if not registration_csv.is_file():
            print(f"    SKIP: no registration '{registration_csv}'")
            continue

        output_path = output_root / f"{scene_name}_crop_windows.png"
        try:
            plot_crop_windows(scene_dir, registration_csv, gt_path, output_path)
            print(f"    wrote {output_path}")
        except Exception as exc:
            print(f"    ERROR: {exc!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Saves a diagnostic PNG per scene showing the 4 phase-augmentation crop "
        "windows as colored rectangles over GT DoLP and the event heatmap.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--events_dir",
        default="data/indoor_50/indoor_50_events",
        help="Directory of scene subdirectories (rotation.raw, positions.npy, ts_samples.npy, "
        "other_data.csv).",
    )
    parser.add_argument(
        "--gt_dir",
        default="data/indoor_50/indoor_50_gt",
        help="Directory of FLIR .h5 GT captures, one per scene.",
    )
    parser.add_argument(
        "--registration_dir",
        default="data/indoor_50/registration",
        help="Directory of per-scene registration_report.csv files.",
    )
    parser.add_argument(
        "--output_dir",
        default="data/indoor_50/crop_window_plots",
        help="Directory to write the per-scene diagnostic PNGs.",
    )
    parser.add_argument(
        "--scenes", default="*", help="Glob pattern selecting scene directory names."
    )
    args = parser.parse_args()
    main(args)
