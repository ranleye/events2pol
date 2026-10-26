"""
Splits the 50 kept indoor_50 scenes into train/validation/test subdirectories, stratified by the
rig-mount group a scene belongs to, and materializes the subset-directory layout EventsToPolDataset
(train_polarization_new.py) expects via symlinks to the existing augmented files -- no event/GT
data is duplicated on disk.

Group A/B (docs/experiments.md E11): Group A is scene index <= 50, the closer-distance rig
(26 scenes, more parallax expected); Group B is scene index >= 51, the farther, reset rig
(24 scenes). The split is stratified by group so each of train/validation/test sees a comparable
A/B mix, per the dataset owner's confirmed allocation: 18A+18B train, 4A+3B validation,
4A+3B test. All 8 rotation/crop variants of a scene always land in the same split, since they're
the same physical capture -- splitting them across train/val/test would leak information.

Needs no Metavision SDK or torch; only reads scene directory names (to classify by index) and
symlinks existing files.

Input:
    - events_dir: scene subdirectories (only their names/indices are used, to classify Group A/B)
    - events_aug_dir, gt_aug_dir: the 400 flat augmented files (indoor_50_events_aug/_gt_aug), as
      written by augment_phase_cropped_events.py
Output (in output_dir):
    - scene_split_manifest.csv: one row per scene (scene, group, split)
    - events/{training,validation,test}/*.hdf5, gt/{training,validation,test}/*.npy: symlinks into
      events_aug_dir/gt_aug_dir, grouped by split
"""

import argparse
import csv
import random
import re
from pathlib import Path

_SCENE_INDEX_RE = re.compile(r"scene_I(\d+)$")

# Per-group scene counts for each split, confirmed with the dataset owner. Must sum to each
# group's total count (26 and 24 respectively) and to the overall 36/7/7 split sizes.
SPLIT_COUNTS = {
    "training": {"a": 18, "b": 18},
    "validation": {"a": 4, "b": 3},
    "test": {"a": 4, "b": 3},
}

GROUP_A_MAX_INDEX = 50  # Group A is scene index <= this; Group B is everything above.


def classify_scene_groups(events_dir) -> tuple:
    """
    Scans events_dir for 'scene_I<N>' subdirectories and splits their names into (group_a,
    group_b) by scene index (<= GROUP_A_MAX_INDEX vs. above), each sorted by index.
    """
    scenes = []
    for path in Path(events_dir).iterdir():
        m = _SCENE_INDEX_RE.match(path.name)
        if path.is_dir() and m:
            scenes.append((int(m.group(1)), path.name))
    scenes.sort()

    group_a = [name for index, name in scenes if index <= GROUP_A_MAX_INDEX]
    group_b = [name for index, name in scenes if index > GROUP_A_MAX_INDEX]
    return group_a, group_b


def stratified_split(group_a, group_b, *, seed) -> dict:
    """
    Seeded-random stratified split into {'training': [...], 'validation': [...], 'test': [...]}
    using SPLIT_COUNTS. Shuffles each group independently with random.Random(seed) before
    slicing, so group order in the source directory listing doesn't bias which scenes land where.

    Raises:
        ValueError if len(group_a)/len(group_b) don't match the counts SPLIT_COUNTS expects.
    """
    expected_a = sum(counts["a"] for counts in SPLIT_COUNTS.values())
    expected_b = sum(counts["b"] for counts in SPLIT_COUNTS.values())
    if len(group_a) != expected_a or len(group_b) != expected_b:
        raise ValueError(
            f"Expected {expected_a} Group-A and {expected_b} Group-B scenes, found "
            f"{len(group_a)} and {len(group_b)}. SPLIT_COUNTS needs updating if the dataset "
            f"changed."
        )

    rng = random.Random(seed)
    shuffled_a = list(group_a)
    shuffled_b = list(group_b)
    rng.shuffle(shuffled_a)
    rng.shuffle(shuffled_b)

    splits = {}
    idx_a = idx_b = 0
    for split_name, counts in SPLIT_COUNTS.items():
        a_slice = shuffled_a[idx_a : idx_a + counts["a"]]
        b_slice = shuffled_b[idx_b : idx_b + counts["b"]]
        splits[split_name] = sorted(a_slice + b_slice, key=lambda n: int(_SCENE_INDEX_RE.search(n).group(1)))
        idx_a += counts["a"]
        idx_b += counts["b"]
    return splits


def write_manifest(splits, group_of, output_path):
    """
    Writes a csv (scene, group, split) -- one row per scene -- for auditability/reproducibility,
    independent of re-deriving the split from directory contents later.
    """
    rows = [
        {"scene": scene, "group": group_of[scene], "split": split_name}
        for split_name, scenes in splits.items()
        for scene in scenes
    ]
    rows.sort(key=lambda r: int(_SCENE_INDEX_RE.search(r["scene"]).group(1)))
    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["scene", "group", "split"])
        writer.writeheader()
        writer.writerows(rows)


def materialize_split(splits, events_aug_dir, gt_aug_dir, events_out_dir, gt_out_dir):
    """
    For each split name and each scene assigned to it, symlinks that scene's 8
    '<scene>_<window>_<rotation>.hdf5'/'.npy' files (globbed from events_aug_dir/gt_aug_dir) into
    events_out_dir/<split>/ and gt_out_dir/<split>/ respectively. Clears any existing split
    directories first so re-running with a different --seed doesn't leave stale symlinks from a
    previous split behind.

    Raises:
        ValueError if a scene has no matching files in events_aug_dir/gt_aug_dir (e.g. the
        augmentation stage hasn't been run for it).
    """
    events_aug_dir = Path(events_aug_dir)
    gt_aug_dir = Path(gt_aug_dir)
    events_out_dir = Path(events_out_dir)
    gt_out_dir = Path(gt_out_dir)

    for split_name, scenes in splits.items():
        events_split_dir = events_out_dir / split_name
        gt_split_dir = gt_out_dir / split_name
        for d in (events_split_dir, gt_split_dir):
            if d.exists():
                for existing in d.iterdir():
                    if existing.is_symlink() or existing.is_file():
                        existing.unlink()
            d.mkdir(parents=True, exist_ok=True)

        for scene in scenes:
            events_files = sorted(events_aug_dir.glob(f"{scene}_*.hdf5"))
            gt_files = sorted(gt_aug_dir.glob(f"{scene}_*.npy"))
            if not events_files or not gt_files:
                raise ValueError(
                    f"No augmented files found for '{scene}' in {events_aug_dir}/{gt_aug_dir}."
                )
            for src in events_files:
                (events_split_dir / src.name).symlink_to(src.resolve())
            for src in gt_files:
                (gt_split_dir / src.name).symlink_to(src.resolve())


def main(args):
    group_a, group_b = classify_scene_groups(args.events_dir)
    print(f"Group A (index <= {GROUP_A_MAX_INDEX}): {len(group_a)} scenes")
    print(f"Group B (index > {GROUP_A_MAX_INDEX}): {len(group_b)} scenes")

    splits = stratified_split(group_a, group_b, seed=args.seed)
    for split_name, scenes in splits.items():
        n_a = sum(1 for s in scenes if s in group_a)
        n_b = sum(1 for s in scenes if s in group_b)
        print(f"{split_name}: {len(scenes)} scenes ({n_a}A + {n_b}B) -> {len(scenes) * 8} files")

    group_of = {s: "a" for s in group_a}
    group_of.update({s: "b" for s in group_b})

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "scene_split_manifest.csv"
    write_manifest(splits, group_of, manifest_path)
    print(f"Wrote {manifest_path}")

    materialize_split(
        splits,
        args.events_aug_dir,
        args.gt_aug_dir,
        output_dir / "events",
        output_dir / "gt",
    )
    print(f"Wrote symlinked split directories under {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Splits indoor_50 into train/validation/test subdirectories, stratified by "
        "rig-mount group, and symlinks the augmented files into the resulting layout.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--events_dir",
        default="data/indoor_50/indoor_50_events",
        help="Directory of scene subdirectories, used only to enumerate scene names/indices.",
    )
    parser.add_argument(
        "--events_aug_dir",
        default="data/indoor_50/indoor_50_events_aug",
        help="Directory of the 400 flat augmented event .hdf5 files.",
    )
    parser.add_argument(
        "--gt_aug_dir",
        default="data/indoor_50/indoor_50_gt_aug",
        help="Directory of the 400 flat augmented GT .npy files.",
    )
    parser.add_argument(
        "--output_dir",
        default="data/indoor_50/splits",
        help="Directory to write the manifest and the events/ and gt/ split subdirectories.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed for the stratified scene split."
    )
    args = parser.parse_args()
    main(args)
