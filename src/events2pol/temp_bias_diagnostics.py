"""
Bias-tuning diagnostic: analyzes a set of cropped, flat V2E-schema .hdf5 event files (e.g. a bias
sweep like data/orig_events_converted/scene_03/scene_03_HPF_{0,25,50,75,100}_trimmed.hdf5) and
reports, per file and per polarity:
  - total event count, recording duration, and rate (events/s) -- controls for duration
    differences across recordings before comparing "more events" claims
  - time-profile flatness (coefficient of variation of rate across n_bins time bins) -- flags a
    settling transient right after a bias change, or an in-progress illumination ramp (e.g. active
    polarizer rotation), as opposed to a genuine steady-state rate change
  - spatial concentration ("hot pixel") stats -- flags whether the total is dominated by a small
    number of pixels firing near a hard ceiling (consistent with refractory-period-limited
    oscillation, i.e. a marginal/unstable pixel) versus a broad, sensor-wide rate change

Built to investigate a specific observation: increasing bias_hpf increased total event count on a
real HPF sweep despite Prophesee's docs suggesting a higher bias_hpf should filter out more
slow/background content. That ad hoc analysis found the increase was asymmetric between polarities
(ON events dropped, OFF events rose), the rate was flat over time in each recording (ruling out a
settling transient or the polarizer sweep itself), and a small (~0.4% of pixels) population fires
at an apparent refractory-period ceiling but is a *different* set of pixels at each bias value
(ruling out fixed/defective pixels, pointing to bias-dependent marginal-pixel instability instead)
while the broader, typical pixel population was independently getting more active too. This script
reproduces that analysis as a reusable tool for future sweeps.

Input:
    - input_dir: directory of cropped, flat V2E-schema .hdf5 files (e.g. produced by
      raw_to_cropped_events.py), one file per condition being compared (e.g. one per bias value).
      Each file's label is its basename (without extension).
Output:
    - Printed table to stdout (one row per file x polarity).
    - --output_csv (optional): the same table written to CSV.
    - --output_plot (optional): a rate-over-time comparison plot (one line per file, OFF and ON
      side by side) to visually confirm the flatness check.
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import matplotlib.pyplot as plt

EVENTS2POL_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, EVENTS2POL_DIR)
from events2pol.register import TARGET_HW, read_v2e_hdf5  # noqa: E402


def _natural_sort_key(path):
    """
    Sorts filenames with embedded numbers numerically rather than lexically (e.g. HPF_0 < HPF_25
    < HPF_100, not HPF_0 < HPF_100 < HPF_25). Each token is tagged (0, str) or (1, int) so tuples
    of differing structure across filenames never compare a str against an int.
    """
    tokens = re.split(r'(\d+)', os.path.basename(path))
    return [(1, int(tok)) if tok.isdigit() else (0, tok) for tok in tokens]


def analyze_polarity(t, x, y, target_hw, n_bins, hot_pixel_frac):
    """
    Computes rate/spatial diagnostics for one polarity's (t, x, y) events (already filtered to a
    single polarity by the caller).

    Returns a dict of metrics, or None if there are no events of this polarity at all.
    """
    n = len(t)
    if n == 0:
        return None

    duration_s = (t.max() - t.min()) / 1e6
    rate = n / duration_s if duration_s > 0 else float('nan')

    # Time-profile flatness: coefficient of variation of per-bin rate. A high CV means the rate
    # ramps or bursts rather than staying steady -- e.g. a settling transient right after a bias
    # change, or an in-progress illumination sweep -- rather than a genuine steady-state shift.
    t_rel = t - t.min()
    bin_edges = np.linspace(0, max(t_rel.max(), 1), n_bins + 1)
    bin_counts, _ = np.histogram(t_rel, bins=bin_edges)
    bin_dur_s = np.diff(bin_edges) / 1e6
    bin_rates = bin_counts / bin_dur_s
    rate_cv = float(np.std(bin_rates) / np.mean(bin_rates)) if np.mean(bin_rates) > 0 else float('nan')

    # Spatial concentration ("hot pixel") stats.
    h, w = target_hw
    heatmap = np.zeros((h, w), dtype=np.int64)
    np.add.at(heatmap, (y, x), 1)
    flat = heatmap.flatten()
    n_pixels = flat.size

    top1pct_n = max(n_pixels // 100, 1)
    top1pct_share = float(np.sort(flat)[::-1][:top1pct_n].sum() / n)

    max_count = int(flat.max())
    hot_mask = flat >= hot_pixel_frac * max_count
    hot_pixel_count = int(hot_mask.sum())
    hot_pixel_share = float(flat[hot_mask].sum() / n)
    # If a pixel is maxed out at a fixed ceiling (e.g. refractory-period-limited oscillation),
    # this approximates that ceiling's frequency -- compare against the device's bias_refr setting.
    max_pixel_rate_hz = max_count / duration_s if duration_s > 0 else float('nan')

    return {
        'n_events': n,
        'duration_s': duration_s,
        'rate_ev_s': rate,
        'rate_cv': rate_cv,
        'mean_per_pixel': float(flat.mean()),
        'median_per_pixel': float(np.median(flat)),
        'frac_zero_pixels': float((flat == 0).sum() / n_pixels),
        'top1pct_pixel_share': top1pct_share,
        'max_per_pixel': max_count,
        'max_pixel_rate_hz': max_pixel_rate_hz,
        'hot_pixel_count': hot_pixel_count,
        'hot_pixel_share': hot_pixel_share,
        'bin_starts_s': (bin_edges[:-1] / 1e6).tolist(),
        'bin_rates': bin_rates.tolist(),
    }


def analyze_file(path, target_hw, n_bins, hot_pixel_frac):
    """Returns {'OFF': {...} or None, 'ON': {...} or None} -- see analyze_polarity()."""
    t, x, y, p = read_v2e_hdf5(path)
    results = {}
    for pol_name, pol_val in [('OFF', 0), ('ON', 1)]:
        mask = p == pol_val
        results[pol_name] = analyze_polarity(t[mask], x[mask], y[mask], target_hw, n_bins, hot_pixel_frac)
    return results


_TABLE_COLUMNS = [
    ('label', 'label'), ('polarity', 'pol'), ('n_events', 'n_events'), ('duration_s', 'duration_s'),
    ('rate_ev_s', 'rate_ev_s'), ('rate_cv', 'rate_cv'), ('mean_per_pixel', 'mean/px'),
    ('median_per_pixel', 'median/px'), ('frac_zero_pixels', 'frac_zero_px'),
    ('top1pct_pixel_share', 'top1%_share'), ('max_per_pixel', 'max/px'),
    ('max_pixel_rate_hz', 'max_rate_hz'), ('hot_pixel_count', 'hot_px_n'),
    ('hot_pixel_share', 'hot_px_share'),
]


def format_cell(v):
    if isinstance(v, float):
        return f'{v:.4g}'
    return str(v)


def print_table(csv_rows):
    headers = [header for _, header in _TABLE_COLUMNS]
    col_widths = [max(len(header), 10) for header in headers]
    fmt = '  '.join(f'{{:<{w}}}' for w in col_widths)
    print(fmt.format(*headers))
    for row in csv_rows:
        print(fmt.format(*[format_cell(row[key]) for key, _ in _TABLE_COLUMNS]))


def main(args):
    input_paths = sorted(
        (p for p in glob.glob(os.path.join(args.input_dir, '*.hdf5'))
         if not os.path.basename(p).startswith('._')),  # skip macOS AppleDouble sidecar files
        key=_natural_sort_key,
    )
    if not input_paths:
        raise RuntimeError(f"No '*.hdf5' files found in {args.input_dir}")

    csv_rows = []
    plot_data = {}  # label -> {'OFF': {...} or None, 'ON': {...} or None}

    for path in input_paths:
        label = os.path.splitext(os.path.basename(path))[0]
        print(f"-- Analyzing '{label}' --")
        results = analyze_file(path, TARGET_HW, args.n_bins, args.hot_pixel_frac)
        plot_data[label] = results

        for pol_name, metrics in results.items():
            if metrics is None:
                print(f"   ({pol_name}: no events)")
                continue
            csv_rows.append({
                'label': label,
                'polarity': pol_name,
                **{k: v for k, v in metrics.items() if k not in ('bin_starts_s', 'bin_rates')},
            })

    print()
    print_table(csv_rows)

    if args.output_csv:
        fieldnames = [key for key, _ in _TABLE_COLUMNS]
        with open(args.output_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\nWrote CSV report to {args.output_csv}")

    if args.output_plot:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)
        for label, results in plot_data.items():
            for ax, pol_name in zip(axes, ['OFF', 'ON']):
                metrics = results[pol_name]
                if metrics is None:
                    continue
                ax.plot(metrics['bin_starts_s'], metrics['bin_rates'], label=label, marker='o', markersize=3)
        for ax, pol_name in zip(axes, ['OFF', 'ON']):
            ax.set_title(f'{pol_name} event rate over time')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Rate (events/s)')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        fig.savefig(args.output_plot, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Wrote rate-over-time plot to {args.output_plot}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Diagnose why a bias sweep changes total event count: per-file/per-polarity '
                    'rate, time-profile flatness, and hot-pixel concentration stats.')
    parser.add_argument('--input_dir', required=True,
                        help='Directory of cropped V2E-schema .hdf5 files to compare, one per '
                            'condition (e.g. one per bias value); label = filename stem')
    parser.add_argument('--output_csv', default=None,
                        help='Optional path to write the full per-file/per-polarity metrics as CSV')
    parser.add_argument('--output_plot', default=None,
                        help='Optional path to write a rate-over-time comparison PNG (OFF and ON '
                            'side by side, one line per file)')
    parser.add_argument('--n_bins', type=int, default=20,
                        help='Number of time bins for the rate-over-time / flatness check')
    parser.add_argument('--hot_pixel_frac', type=float, default=0.95,
                        help="Pixels firing at least this fraction of that file/polarity's own "
                            'max per-pixel count are counted as "hot"/maxed-out')
    args = parser.parse_args()
    main(args)
