"""
Checks each scene's FLIR GT capture for a frame-grab bug: duplicate raw frames among the 25
captured per scene, duplicate/non-monotonic frame timestamps (a corroborating signal, read from the
same file for free), and clipped (saturated) frames.

Pure h5py/numpy, no Metavision SDK or torch dependency -- runs in plain system Python, same as
register.py's own design.

Input:
    - gt_dir: FLIR .h5 captures, one per scene ('camera/frames' (N,H,W,1) uint16, 'camera/timestamp'
      (N,) float64)
Output (in output_dir):
    - gt_duplicate_report.csv: one row per scene
"""
import argparse
import csv
import hashlib
from pathlib import Path

import h5py
import numpy as np


def hash_frames(frames):
    """sha256 of each frame's raw bytes, for cheap candidate-duplicate detection."""
    return [hashlib.sha256(frames[i].tobytes()).hexdigest() for i in range(len(frames))]


def find_duplicate_frames(frames):
    """
    Pairs (i, j), i < j, of frames confirmed bit-identical. Hash-matches first (cheap), then
    confirms with np.array_equal to rule out a hash collision.
    """
    hashes = hash_frames(frames)
    by_hash = {}
    for i, h in enumerate(hashes):
        by_hash.setdefault(h, []).append(i)

    pairs = []
    for indices in by_hash.values():
        if len(indices) < 2:
            continue
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                i, j = indices[a], indices[b]
                if np.array_equal(frames[i], frames[j]):
                    pairs.append((i, j))
    return pairs


def check_timestamps(ts):
    diffs = np.diff(ts)
    return {
        'n_duplicate_timestamps': int(np.sum(diffs == 0)),
        'n_nonmonotonic_timestamps': int(np.sum(diffs <= 0)),
    }


def frame_stats(frames):
    """
    Per-frame min/max/mean, plus the fraction of pixels sitting at that frame's own max value -- a
    model-free clipping signal (a real scene rarely has many pixels tied exactly at its single
    brightest value) that doesn't depend on knowing the sensor's actual bit depth.
    """
    flat = frames.reshape(len(frames), -1).astype(np.float64)
    maxes = flat.max(axis=1)
    plateau_frac = (flat == maxes[:, None]).mean(axis=1)
    return {
        'frame_max': float(maxes.max()),
        'frame_mean': float(flat.mean()),
        'max_plateau_frac': float(plateau_frac.max()),
    }


def check_scene(gt_path):
    with h5py.File(gt_path, 'r') as f:
        frames = f['camera/frames'][:]
        ts = f['camera/timestamp'][:]

    frames = frames.squeeze(axis=-1)  # (N, H, W)
    dup_pairs = find_duplicate_frames(frames)

    return {
        'n_frames': len(frames),
        'n_exact_duplicate_pairs': len(dup_pairs),
        'duplicate_pairs': ';'.join(f'{i}-{j}' for i, j in dup_pairs),
        **check_timestamps(ts),
        **frame_stats(frames),
    }


def main(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gt_paths = sorted(Path(args.gt_dir).glob(args.scenes + '.h5'))
    if not gt_paths:
        raise RuntimeError(f"No '{args.scenes}.h5' files found in {args.gt_dir}")
    print(f"{len(gt_paths)} scene(s) to check.")

    rows = []
    for i, gt_path in enumerate(gt_paths, start=1):
        scene = gt_path.stem
        print(f"[{i}/{len(gt_paths)}] {scene}")
        row = {'scene': scene, 'error': ''}
        try:
            row.update(check_scene(gt_path))
        except Exception as e:
            print(f"    ERROR: {e}")
            row['error'] = str(e)
            rows.append(row)
            continue
        if row['n_exact_duplicate_pairs']:
            print(f"    DUPLICATE FRAMES: {row['duplicate_pairs']}")
        if row['n_duplicate_timestamps'] or row['n_nonmonotonic_timestamps']:
            print(f"    timestamp issue: {row['n_duplicate_timestamps']} duplicate, "
                  f"{row['n_nonmonotonic_timestamps']} non-monotonic")
        rows.append(row)

    fieldnames = ['scene', 'n_frames', 'n_exact_duplicate_pairs', 'duplicate_pairs',
                 'n_duplicate_timestamps', 'n_nonmonotonic_timestamps', 'frame_max', 'frame_mean',
                 'max_plateau_frac', 'error']
    csv_path = output_dir / 'gt_duplicate_report.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fieldnames})
    print(f"\nWrote {csv_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Checks each scene's FLIR GT capture for duplicate/suspicious frames.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--gt-dir', default='data/indoor_50/indoor_50_gt', help='Directory of FLIR .h5 captures')
    parser.add_argument('--output-dir', default='data/indoor_50/gt_duplicates',
                        help='Directory for the output report')
    parser.add_argument('--scenes', default='*', help='Glob pattern (without .h5) selecting scenes')
    main(parser.parse_args())
