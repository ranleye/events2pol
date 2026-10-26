"""
Sanity-checks that GT DoLP looks similarly distributed across the training/validation/test splits
produced by split_indoor50_scenes.py. A sanity check, not a pass/fail test: the three splits are
expected to look "roughly the same", and this is for the dataset owner to judge by eye and by the
printed summary statistics.

Needs no Metavision SDK or torch -- plain numpy/matplotlib over the GT .npy files, consistent with
register.py's and the other check_*.py scripts' zero-SDK-dependency convention.

Input:
    - gt_dir: directory with 'training', 'validation', 'test' subdirectories of (2, H, W) float32
      GT .npy files (channel 0 DoLP, channel 1 AoP), as written by split_indoor50_scenes.py
Output:
    - output: one PNG with an overlaid, density-normalized DoLP histogram per split
    - Printed per-split pixel count, mean, median, and std
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SPLIT_NAMES = ("training", "validation", "test")
SPLIT_COLORS = {"training": "tab:blue", "validation": "tab:orange", "test": "tab:green"}


def load_split_dolp(gt_split_dir) -> np.ndarray:
    """
    Loads channel 0 (DoLP) from every '*.npy' GT file in one split directory and concatenates all
    of their pixels into one flat array -- pooling over every variant actually used in that split
    (i.e. exactly the pixel distribution the model will train/validate/test on), not deduplicated
    across the rot0/rot180 or rotp90/rotn90 pairs that share the same DoLP pixel VALUES under a
    spatial permutation, since each is still a distinct training example.
    """
    paths = sorted(Path(gt_split_dir).glob("*.npy"))
    if not paths:
        raise ValueError(f"No '*.npy' files found in {gt_split_dir}")
    return np.concatenate([np.load(p)[0].ravel() for p in paths])


def summarize_and_plot(pooled_by_split: dict, output_path):
    """
    Prints mean/median/std per split, and saves one overlaid, density-normalized histogram (one
    color per split) as output_path.
    """
    print(f"{'split':<12} {'n_pixels':>14} {'mean':>8} {'median':>8} {'std':>8}")
    for split_name in SPLIT_NAMES:
        pixels = pooled_by_split[split_name]
        print(
            f"{split_name:<12} {pixels.size:>14,} {pixels.mean():>8.4f} "
            f"{np.median(pixels):>8.4f} {pixels.std():>8.4f}"
        )

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0.0, 1.0, 51)
    for split_name in SPLIT_NAMES:
        ax.hist(
            pooled_by_split[split_name],
            bins=bins,
            density=True,
            histtype="step",
            linewidth=2,
            color=SPLIT_COLORS[split_name],
            label=f"{split_name} (n={pooled_by_split[split_name].size:,})",
        )
    ax.set_xlabel("GT DoLP")
    ax.set_ylabel("Density")
    ax.set_title("GT DoLP distribution by split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(args):
    gt_dir = Path(args.gt_dir)
    pooled_by_split = {
        split_name: load_split_dolp(gt_dir / split_name) for split_name in SPLIT_NAMES
    }
    summarize_and_plot(pooled_by_split, args.output)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sanity-checks GT DoLP distribution across the training/validation/test "
        "splits produced by split_indoor50_scenes.py.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--gt_dir",
        default="data/indoor_50/splits/gt",
        help="Directory with training/validation/test subdirectories of GT .npy files.",
    )
    parser.add_argument(
        "--output",
        default="data/indoor_50/splits/dolp_distribution_check.png",
        help="Path to write the overlaid histogram PNG.",
    )
    args = parser.parse_args()
    main(args)
