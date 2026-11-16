"""
Estimates the temporal noise of indoor_50's FLIR ground truth, i.e. how much the DoLP and AoP that
`register.load_and_average_gt()` computes from a scene's 25 averaged mosaic frames would change on
a re-capture. Used to choose `tau_lo`/`tau_hi` for the AoP loss weight (`aop_weight()`).

Needs only h5py/numpy/matplotlib (no Metavision SDK, no torch). Frames are assumed independent.

Stages, per scene:
    A. Raw noise model. Per raw pixel: mean and ddof=1 variance over the frames. Pixels with any
       frame at `--floor-value` (clipped) are excluded; the rest are binned by mean and
       `var = g * mean + R` is fitted (weighted least squares over bins).
    B. Analytic sigma maps. Per superpixel, the fitted model gives each averaged sub-pixel's
       variance (`(g*i + R) / n_frames`), propagated to sigma_DoLP and sigma_AoP (first order, s0
       noise ignored). Model check: measured sigma_s1/sigma_s2 (std of per-frame s1/s2, divided
       by sqrt(n_frames)) over model-predicted, median over superpixels with no clipped sub-pixel.
    Bootstrap. For `--bootstrap-pixels` random superpixels: `--n-bootstrap` multinomial resamples
       of the frames, each run through the same average -> Stokes -> DoLP/AoP steps; std (DoLP) and
       circular std (AoP) over resamples.
Then, once:
    C. Monte Carlo. True DoLP x true s0 (percentiles of the pooled s0) x true AoP; Gaussian noise
       from the median fitted model, with and without quantization to steps of `QUANT_STEP` plus
       clamping at the floor; measured-DoLP bias and AoP error vs true DoLP.

All values are at native FLIR superpixel resolution, before registration resampling.

Outputs (`--output-dir`, default data/indoor_50/gt_noise):
    noise_model.csv      one row per scene (see CSV_FIELDS)
    histograms.npz       pooled histograms and bin edges, for re-plotting without re-running
    monte_carlo.csv      one row per (clip, s0 level, true DoLP)
    var_vs_mean.png, sigma_vs_s0.png, sigma_aop_vs_dolp.png, monte_carlo.png
    summary.txt          pooled numbers and threshold crossings
"""
import argparse
import csv
import glob
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_GT_DIR = 'data/indoor_50/indoor_50_gt'
DEFAULT_OUTPUT_DIR = 'data/indoor_50/gt_noise'

QUANT_STEP = 8                      # observed spacing of raw values (DN)
RAW_BIN_EDGES = np.geomspace(16, 65536, 73)   # raw-pixel mean bins for the noise fit, 6 per octave
MIN_PIXELS_PER_BIN = 1000

S0_FINE_EDGES = np.geomspace(8, 131072, 561)  # pooled s0 histogram (percentiles for Monte Carlo)
S0_BIN_EDGES = np.geomspace(16, 131072, 79)   # x axis of sigma_DoLP vs s0
S0_BAND_EDGES = np.array([0, 64, 128, 256, 512, np.inf])  # brightness bands for sigma_AoP vs DoLP
DOLP_BIN_EDGES = np.linspace(0.0, 0.6, 61)
SIGMA_DOLP_EDGES = np.geomspace(1e-3, 1.0, 241)
SIGMA_AOP_EDGES_DEG = np.geomspace(0.05, 90.0, 241)
MIN_ROW_COUNT = 100

MC_DOLP = np.linspace(0.0, 0.5, 26)
MC_PHI_DEG = np.array([0.0, 22.5, 45.0, 67.5])
MC_S0_PERCENTILES = [10, 25, 50, 75, 90]
MC_TRIALS = 2000
AOP_THRESHOLDS_DEG = [15, 10, 5, 3, 2]

SEQ_COLORS = ['#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#104281']  # ordinal blue ramp
COLOR_A, COLOR_B, COLOR_MUTED, COLOR_INK = '#2a78d6', '#eb6834', '#b5b4ad', '#3d3d3a'

CSV_FIELDS = ['scene', 'g', 'R', 'fit_rel_resid', 'n_fit_bins', 'floor_fraction',
              'clipped_superpixel_fraction', 'mean_s0', 'median_s0', 'median_sigma_dolp',
              'sigma_s1_ratio', 'sigma_s2_ratio']


# ---------------------------------------------------------------- pipeline primitives

def demosaic(raw):
    """(..., H, W) mosaic -> (i0, i45, i135, i90), same layout as register.load_and_average_gt()."""
    return raw[..., 0::2, 0::2], raw[..., 0::2, 1::2], raw[..., 1::2, 0::2], raw[..., 1::2, 1::2]


def stokes(i0, i45, i135, i90):
    s0 = (i0 + i45 + i90 + i135) / 2.0
    return s0, i0 - i90, i45 - i135


def dolp_aop(s0, s1, s2):
    """DoLP clipped to [0, 1] and AoP in [0, pi), as in register.load_and_average_gt()."""
    with np.errstate(invalid='ignore', divide='ignore'):
        dolp = np.sqrt(s1 ** 2 + s2 ** 2) / np.maximum(s0, 1e-6)
    dolp = np.clip(dolp, 0.0, 1.0)
    aop = 0.5 * np.arctan2(s2, s1)
    aop = np.where(aop < 0, aop + np.pi, aop)
    return dolp, aop


def load_frames(path):
    with h5py.File(path, 'r') as f:
        return f['camera/frames'][:, :, :, 0].astype(np.float32)  # (N, H, W)


# ---------------------------------------------------------------- stage A

def fit_noise_model(frames, floor_value):
    n_frames = frames.shape[0]
    mean = frames.mean(axis=0, dtype=np.float64)
    var = frames.var(axis=0, ddof=1)
    clipped = (frames <= floor_value).any(axis=0)

    m, v = mean[~clipped], var[~clipped]
    idx = np.digitize(m, RAW_BIN_EDGES) - 1
    nb = len(RAW_BIN_EDGES) - 1
    ok = (idx >= 0) & (idx < nb)
    n = np.bincount(idx[ok], minlength=nb)
    sum_m = np.bincount(idx[ok], weights=m[ok], minlength=nb)
    sum_v = np.bincount(idx[ok], weights=v[ok], minlength=nb)

    good = n >= MIN_PIXELS_PER_BIN
    bin_n = n[good]
    bin_mean = sum_m[good] / bin_n
    bin_var = sum_v[good] / bin_n
    # Sample variance of n_frames Gaussian samples has relative std sqrt(2/(n_frames-1));
    # averaging bin_n pixels divides that by sqrt(bin_n).
    bin_err = bin_var * np.sqrt(2.0 / ((n_frames - 1) * bin_n))
    g, R = np.polyfit(bin_mean, bin_var, 1, w=1.0 / bin_err)
    rel_resid = float(np.sqrt(np.mean(((bin_var - (g * bin_mean + R)) / bin_var) ** 2)))

    return {
        'g': float(g), 'R': float(R), 'fit_rel_resid': rel_resid, 'n_fit_bins': int(good.sum()),
        'floor_fraction': float((frames <= floor_value).mean()), 'clipped': clipped,
        'bin_mean': bin_mean, 'bin_var': bin_var,
    }


# ---------------------------------------------------------------- stage B

def analytic_sigmas(i_sub, g, R, n_frames):
    """i_sub = (i0, i45, i135, i90) of the averaged frame. Returns sigma_dolp, sigma_aop (rad),
    var_s1, var_s2 of the average, from the model var = g*i + R per frame."""
    v0, v45, v135, v90 = (np.maximum(g * i + R, 0.0) / n_frames for i in i_sub)
    var_s1 = v0 + v90
    var_s2 = v45 + v135
    s0, s1, s2 = stokes(*i_sub)
    p2 = s1 ** 2 + s2 ** 2
    with np.errstate(invalid='ignore', divide='ignore'):
        sigma_dolp = np.sqrt((s1 ** 2 * var_s1 + s2 ** 2 * var_s2) / (p2 * s0 ** 2))
        sigma_aop = np.sqrt((s2 ** 2 * var_s1 + s1 ** 2 * var_s2) / (4.0 * p2 ** 2))
    return sigma_dolp, sigma_aop, var_s1, var_s2


# ---------------------------------------------------------------- bootstrap

def bootstrap_sigmas(frames, rows, cols, n_boot, rng, chunk=20000):
    """Bootstrap sigma_DoLP and sigma_AoP (rad) of the frame average for superpixels (rows, cols)."""
    n_frames = frames.shape[0]
    weights = rng.multinomial(n_frames, np.full(n_frames, 1.0 / n_frames), size=n_boot)
    weights = weights.astype(np.float32) / n_frames            # (B, N), each row sums to 1
    sd_dolp, sd_aop = [], []
    for start in range(0, len(rows), chunk):
        r = 2 * rows[start:start + chunk]
        c = 2 * cols[start:start + chunk]
        sub = np.stack([frames[:, r, c], frames[:, r, c + 1],
                        frames[:, r + 1, c], frames[:, r + 1, c + 1]], axis=-1)  # (N, K, 4)
        avg = np.einsum('bn,nkc->bkc', weights, sub)                              # (B, K, 4)
        s0, s1, s2 = stokes(avg[..., 0], avg[..., 1], avg[..., 2], avg[..., 3])
        dolp, aop = dolp_aop(s0, s1, s2)
        sd_dolp.append(dolp.std(axis=0, ddof=1))
        rbar = np.abs(np.exp(2j * aop).mean(axis=0))
        sd_aop.append(0.5 * np.sqrt(-2.0 * np.log(np.clip(rbar, 1e-12, 1.0))))
    return np.concatenate(sd_dolp), np.concatenate(sd_aop)


# ---------------------------------------------------------------- stage C

def monte_carlo(g, R, s0_levels, rng, n_frames, floor_value, clip):
    theta = np.deg2rad([0.0, 45.0, 135.0, 90.0])     # order of (i0, i45, i135, i90)
    rows = []
    for s0 in s0_levels:
        for D in MC_DOLP:
            meas, err = [], []
            for phi in np.deg2rad(MC_PHI_DEG):
                i_true = s0 / 2.0 * (1.0 + D * np.cos(2.0 * (theta - phi)))
                sd = np.sqrt(np.maximum(g * i_true + R, 0.0))
                fr = i_true + sd * rng.standard_normal((MC_TRIALS, n_frames, 4))
                if clip:
                    fr = np.maximum(np.round(fr / QUANT_STEP) * QUANT_STEP, floor_value)
                avg = fr.mean(axis=1)
                s0m, s1m, s2m = stokes(avg[:, 0], avg[:, 1], avg[:, 2], avg[:, 3])
                dm, am = dolp_aop(s0m, s1m, s2m)
                meas.append(dm)
                err.append(np.abs((am - phi + np.pi / 2) % np.pi - np.pi / 2))
            meas = np.concatenate(meas)
            err_deg = np.rad2deg(np.concatenate(err))
            rows.append({
                'clip': int(clip), 's0': float(s0), 'dolp_true': float(D),
                'dolp_meas_mean': float(meas.mean()), 'dolp_bias': float(meas.mean() - D),
                'dolp_meas_std': float(meas.std()),
                'aop_err_median_deg': float(np.median(err_deg)),
                'aop_err_p90_deg': float(np.percentile(err_deg, 90)),
            })
    return rows


# ---------------------------------------------------------------- pooling helpers

def bin_index(x, edges, clamp):
    idx = np.digitize(x, edges) - 1
    if clamp:
        idx = np.clip(idx, 0, len(edges) - 2)
    return idx


def hist_add(H, coords, edges_list, clamp_last=True):
    """Add points to count array H. coords/edges_list: one array per axis. Leading axes drop
    out-of-range points; the last axis (a sigma) is clamped into its end bins, NaN/inf -> top bin."""
    coords = list(coords)
    last = np.asarray(coords[-1], dtype=np.float64)
    coords[-1] = np.where(np.isfinite(last), last, edges_list[-1][-1])
    keep = np.ones(np.shape(coords[0]), dtype=bool)
    idxs = []
    for ax, (x, e) in enumerate(zip(coords, edges_list)):
        is_last = ax == len(coords) - 1
        i = bin_index(x, e, clamp=is_last and clamp_last)
        keep &= (i >= 0) & (i < len(e) - 1) & np.isfinite(x)
        idxs.append(i)
    flat = np.ravel_multi_index([i[keep] for i in idxs], H.shape)
    H += np.bincount(flat, minlength=H.size).reshape(H.shape)


def hist_quantiles(H, edges, qs):
    """Quantiles along the last axis of H (geometric bin centres). NaN for rows < MIN_ROW_COUNT."""
    centres = np.sqrt(edges[:-1] * edges[1:])
    total = H.sum(axis=-1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        cdf = np.cumsum(H, axis=-1) / total
    out = []
    for q in qs:
        v = centres[np.argmax(cdf >= q, axis=-1)]
        out.append(np.where(total[..., 0] >= MIN_ROW_COUNT, v, np.nan))
    return out


def crossing(x, y, threshold):
    """Smallest x above which y stays <= threshold (linear interpolation). NaN if never reached."""
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    above = np.nonzero(y > threshold)[0]
    if len(above) == 0:
        return float(x[0]) if len(x) else np.nan
    i = above[-1]
    if i == len(x) - 1:
        return np.nan
    return float(x[i] + (y[i] - threshold) / (y[i] - y[i + 1]) * (x[i + 1] - x[i]))


def percentile_from_hist(counts, edges, q):
    cdf = np.cumsum(counts) / counts.sum()
    i = int(np.argmax(cdf >= q / 100.0))
    return float(np.sqrt(edges[i] * edges[i + 1]))


# ---------------------------------------------------------------- plots

def style(ax, xlabel, ylabel, title):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc='left', fontsize=11)
    ax.grid(True, color='#e6e5e0', linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def plot_var_vs_mean(rows, scene_bins, g_med, R_med, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    for k, (bm, bv) in enumerate(scene_bins):
        ax.plot(bm, bv, color=COLOR_MUTED, linewidth=0.8,
                label=f'scenes ({len(scene_bins)})' if k == 0 else None)
    x = np.geomspace(min(b[0].min() for b in scene_bins), max(b[0].max() for b in scene_bins), 100)
    ax.plot(x, g_med * x + R_med, color=COLOR_A, linewidth=2,
            label=f'var = {g_med:.2f} * mean + {R_med:.0f} (median fit)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    style(ax, 'raw pixel mean over frames (DN)', 'variance over frames (DN$^2$)',
          'Raw temporal variance vs mean (unclipped pixels)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sigma_vs_s0(H, path):
    q25, q50, q75 = hist_quantiles(H, SIGMA_DOLP_EDGES, [0.25, 0.5, 0.75])
    x = np.sqrt(S0_BIN_EDGES[:-1] * S0_BIN_EDGES[1:])
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.fill_between(x, q25, q75, color=COLOR_A, alpha=0.18, linewidth=0, label='25th-75th percentile')
    ax.plot(x, q50, color=COLOR_A, linewidth=2, label='median')
    ax.set_xscale('log')
    ax.set_yscale('log')
    style(ax, 's0 of the averaged frame (DN)', 'sigma_DoLP of the 25-frame average',
          'GT DoLP noise vs brightness (analytic, all scenes)')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sigma_aop_vs_dolp(H_band, H_boot, H_ana_sub, H_dboot, H_dana_sub, path):
    x = 0.5 * (DOLP_BIN_EDGES[:-1] + DOLP_BIN_EDGES[1:])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    ax = axes[0]
    for b in range(H_band.shape[0]):
        (med,) = hist_quantiles(H_band[b], SIGMA_AOP_EDGES_DEG, [0.5])
        lo, hi = S0_BAND_EDGES[b], S0_BAND_EDGES[b + 1]
        label = f's0 {lo:.0f}-{hi:.0f}' if np.isfinite(hi) else f's0 >= {lo:.0f}'
        ax.plot(x, med, color=SEQ_COLORS[b], linewidth=2, label=label)
    (med_all,) = hist_quantiles(H_band.sum(axis=0), SIGMA_AOP_EDGES_DEG, [0.5])
    ax.plot(x, med_all, color=COLOR_INK, linewidth=1.5, linestyle='--', label='all pixels')
    ax.set_yscale('log')
    style(ax, 'measured GT DoLP', 'median sigma_AoP (deg)', 'AoP noise vs DoLP, by brightness (analytic)')
    ax.legend(frameon=False, fontsize=9)

    ax = axes[1]
    (mb,) = hist_quantiles(H_boot, SIGMA_AOP_EDGES_DEG, [0.5])
    (ma,) = hist_quantiles(H_ana_sub, SIGMA_AOP_EDGES_DEG, [0.5])
    ax.plot(x, ma, color=COLOR_A, linewidth=2, label='analytic')
    ax.plot(x, mb, color=COLOR_B, linewidth=2, label='bootstrap')
    ax.set_yscale('log')
    style(ax, 'measured GT DoLP', 'median sigma_AoP (deg)', 'AoP noise: analytic vs bootstrap')
    ax.legend(frameon=False)

    ax = axes[2]
    (mb,) = hist_quantiles(H_dboot, SIGMA_DOLP_EDGES, [0.5])
    (ma,) = hist_quantiles(H_dana_sub, SIGMA_DOLP_EDGES, [0.5])
    ax.plot(x, ma, color=COLOR_A, linewidth=2, label='analytic')
    ax.plot(x, mb, color=COLOR_B, linewidth=2, label='bootstrap')
    style(ax, 'measured GT DoLP', 'median sigma_DoLP', 'DoLP noise: analytic vs bootstrap')
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_monte_carlo(mc_rows, s0_levels, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    for row, clip in enumerate([0, 1]):
        tag = 'quantized + clamped' if clip else 'no quantization/clamp'
        for k, s0 in enumerate(s0_levels):
            sel = [r for r in mc_rows if r['clip'] == clip and r['s0'] == s0]
            d = np.array([r['dolp_true'] for r in sel])
            lab = f's0 {s0:.0f} (p{MC_S0_PERCENTILES[k]})'
            axes[row, 0].plot(d, [r['dolp_bias'] for r in sel], color=SEQ_COLORS[k], linewidth=2, label=lab)
            axes[row, 1].plot(d, [r['aop_err_median_deg'] for r in sel], color=SEQ_COLORS[k], linewidth=2, label=lab)
        axes[row, 0].axhline(0, color=COLOR_INK, linewidth=0.8)
        style(axes[row, 0], 'true DoLP', 'mean measured - true DoLP', f'DoLP bias ({tag})')
        axes[row, 1].set_yscale('log')
        style(axes[row, 1], 'true DoLP', 'median |AoP error| (deg)', f'AoP error ({tag})')
        axes[row, 0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main

def scene_index(path):
    return int(os.path.basename(path)[len('scene_I'):-len('.h5')])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt-dir', default=DEFAULT_GT_DIR)
    ap.add_argument('--output-dir', default=DEFAULT_OUTPUT_DIR)
    ap.add_argument('--scenes', nargs='*', default=None, help='scene names, e.g. scene_I65')
    ap.add_argument('--bootstrap-pixels', type=int, default=200000)
    ap.add_argument('--n-bootstrap', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--floor-value', type=float, default=16.0)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.gt_dir, 'scene_I*.h5')), key=scene_index)
    if args.scenes:
        wanted = set(args.scenes)
        paths = [p for p in paths if os.path.basename(p)[:-3] in wanted]
    if not paths:
        raise SystemExit('No GT files found.')
    os.makedirs(args.output_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    nd, ns, nband = len(DOLP_BIN_EDGES) - 1, len(SIGMA_AOP_EDGES_DEG) - 1, len(S0_BAND_EDGES) - 1
    H_s0_fine = np.zeros(len(S0_FINE_EDGES) - 1, dtype=np.int64)
    H_sdolp_s0 = np.zeros((len(S0_BIN_EDGES) - 1, len(SIGMA_DOLP_EDGES) - 1), dtype=np.int64)
    H_saop_band = np.zeros((nband, nd, ns), dtype=np.int64)
    H_boot_aop = np.zeros((nd, ns), dtype=np.int64)
    H_ana_aop_sub = np.zeros((nd, ns), dtype=np.int64)
    H_boot_dolp = np.zeros((nd, len(SIGMA_DOLP_EDGES) - 1), dtype=np.int64)
    H_ana_dolp_sub = np.zeros((nd, len(SIGMA_DOLP_EDGES) - 1), dtype=np.int64)

    rows, scene_bins, n_frames = [], [], None
    for path in paths:
        scene = os.path.basename(path)[:-3]
        frames = load_frames(path)
        n_frames = frames.shape[0]

        model = fit_noise_model(frames, args.floor_value)
        g, R = model['g'], model['R']

        avg = frames.mean(axis=0, dtype=np.float64).astype(np.float32)
        i_sub = demosaic(avg)
        s0, s1, s2 = stokes(*i_sub)
        dolp, _ = dolp_aop(s0, s1, s2)
        sig_dolp, sig_aop, var_s1, var_s2 = analytic_sigmas(i_sub, g, R, n_frames)
        sig_aop_deg = np.rad2deg(sig_aop)

        # Model check: measured sigma of averaged s1/s2 vs model-predicted.
        c0, c45, c135, c90 = demosaic(model['clipped'])
        clipped_sp = c0 | c45 | c135 | c90
        f0, f45, f135, f90 = demosaic(frames)
        meas_s1 = (f0 - f90).std(axis=0, ddof=1) / np.sqrt(n_frames)
        meas_s2 = (f45 - f135).std(axis=0, ddof=1) / np.sqrt(n_frames)
        u = ~clipped_sp
        ratio_s1 = float(np.median(meas_s1[u] / np.sqrt(var_s1[u])))
        ratio_s2 = float(np.median(meas_s2[u] / np.sqrt(var_s2[u])))

        # Pooled histograms.
        H_s0_fine += np.histogram(s0, bins=S0_FINE_EDGES)[0]
        hist_add(H_sdolp_s0, [s0, sig_dolp], [S0_BIN_EDGES, SIGMA_DOLP_EDGES])
        hist_add(H_saop_band, [s0, dolp, sig_aop_deg],
                 [S0_BAND_EDGES, DOLP_BIN_EDGES, SIGMA_AOP_EDGES_DEG])

        # Bootstrap on a random subset of superpixels.
        h, w = s0.shape
        k = min(args.bootstrap_pixels, h * w)
        flat = rng.choice(h * w, size=k, replace=False)
        rr, cc = np.divmod(flat, w)
        b_dolp, b_aop = bootstrap_sigmas(frames, rr, cc, args.n_bootstrap, rng)
        d_sub = dolp[rr, cc]
        hist_add(H_boot_aop, [d_sub, np.rad2deg(b_aop)], [DOLP_BIN_EDGES, SIGMA_AOP_EDGES_DEG])
        hist_add(H_ana_aop_sub, [d_sub, sig_aop_deg[rr, cc]], [DOLP_BIN_EDGES, SIGMA_AOP_EDGES_DEG])
        hist_add(H_boot_dolp, [d_sub, b_dolp], [DOLP_BIN_EDGES, SIGMA_DOLP_EDGES])
        hist_add(H_ana_dolp_sub, [d_sub, sig_dolp[rr, cc]], [DOLP_BIN_EDGES, SIGMA_DOLP_EDGES])

        row = {
            'scene': scene, 'g': g, 'R': R, 'fit_rel_resid': model['fit_rel_resid'],
            'n_fit_bins': model['n_fit_bins'], 'floor_fraction': model['floor_fraction'],
            'clipped_superpixel_fraction': float(clipped_sp.mean()),
            'mean_s0': float(s0.mean()), 'median_s0': float(np.median(s0)),
            'median_sigma_dolp': float(np.nanmedian(sig_dolp)),
            'sigma_s1_ratio': ratio_s1, 'sigma_s2_ratio': ratio_s2,
        }
        rows.append(row)
        scene_bins.append((model['bin_mean'], model['bin_var']))
        print(f"{scene}: g={g:.3f} R={R:.1f} resid={model['fit_rel_resid']:.3f} "
              f"floor={model['floor_fraction']:.3f} clipped_sp={row['clipped_superpixel_fraction']:.3f} "
              f"median_s0={row['median_s0']:.1f} median_sigma_dolp={row['median_sigma_dolp']:.4f} "
              f"ratio_s1={ratio_s1:.3f} ratio_s2={ratio_s2:.3f}", flush=True)
        del frames, f0, f45, f135, f90

    with open(os.path.join(args.output_dir, 'noise_model.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    g_all = np.array([r['g'] for r in rows])
    R_all = np.array([r['R'] for r in rows])
    g_med, R_med = float(np.median(g_all)), float(np.median(R_all))

    # Monte Carlo at pooled s0 percentiles, with the median noise model.
    s0_levels = [percentile_from_hist(H_s0_fine, S0_FINE_EDGES, q) for q in MC_S0_PERCENTILES]
    mc_rows = []
    for clip in (False, True):
        mc_rows += monte_carlo(g_med, R_med, s0_levels, rng, n_frames, args.floor_value, clip)
    with open(os.path.join(args.output_dir, 'monte_carlo.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(mc_rows[0].keys()))
        wr.writeheader()
        wr.writerows(mc_rows)

    np.savez_compressed(
        os.path.join(args.output_dir, 'histograms.npz'),
        H_s0_fine=H_s0_fine, H_sdolp_s0=H_sdolp_s0, H_saop_band=H_saop_band,
        H_boot_aop=H_boot_aop, H_ana_aop_sub=H_ana_aop_sub,
        H_boot_dolp=H_boot_dolp, H_ana_dolp_sub=H_ana_dolp_sub,
        S0_FINE_EDGES=S0_FINE_EDGES, S0_BIN_EDGES=S0_BIN_EDGES, S0_BAND_EDGES=S0_BAND_EDGES,
        DOLP_BIN_EDGES=DOLP_BIN_EDGES, SIGMA_DOLP_EDGES=SIGMA_DOLP_EDGES,
        SIGMA_AOP_EDGES_DEG=SIGMA_AOP_EDGES_DEG)

    plot_var_vs_mean(rows, scene_bins, g_med, R_med, os.path.join(args.output_dir, 'var_vs_mean.png'))
    plot_sigma_vs_s0(H_sdolp_s0, os.path.join(args.output_dir, 'sigma_vs_s0.png'))
    plot_sigma_aop_vs_dolp(H_saop_band, H_boot_aop, H_ana_aop_sub, H_boot_dolp, H_ana_dolp_sub,
                           os.path.join(args.output_dir, 'sigma_aop_vs_dolp.png'))
    plot_monte_carlo(mc_rows, s0_levels, os.path.join(args.output_dir, 'monte_carlo.png'))

    # Summary.
    x_d = 0.5 * (DOLP_BIN_EDGES[:-1] + DOLP_BIN_EDGES[1:])
    (sd_all,) = hist_quantiles(H_sdolp_s0.sum(axis=0, keepdims=True), SIGMA_DOLP_EDGES, [0.5])
    (aop_ana,) = hist_quantiles(H_saop_band.sum(axis=0), SIGMA_AOP_EDGES_DEG, [0.5])
    (aop_boot,) = hist_quantiles(H_boot_aop, SIGMA_AOP_EDGES_DEG, [0.5])
    lines = [
        f'scenes: {len(rows)}, frames per scene: {n_frames}',
        f'g (DN per electron): median {g_med:.3f}, min {g_all.min():.3f}, max {g_all.max():.3f}, '
        f'CV {g_all.std() / g_all.mean():.3f}',
        f'R (DN^2): median {R_med:.1f}, min {R_all.min():.1f}, max {R_all.max():.1f}',
        f'pooled s0 percentiles {MC_S0_PERCENTILES}: ' + ', '.join(f'{v:.1f}' for v in s0_levels),
        f'pooled median sigma_DoLP (analytic): {sd_all[0]:.4f}; '
        f'noise-bias floor 1.25*sigma = {1.25 * sd_all[0]:.4f}',
        '',
        'Measured GT DoLP above which median sigma_AoP stays below threshold:',
    ]
    for t in AOP_THRESHOLDS_DEG:
        lines.append(f'  {t:>4} deg: analytic {crossing(x_d, aop_ana, t):.3f}, '
                     f'bootstrap {crossing(x_d, aop_boot, t):.3f}')
    for clip in (0, 1):
        tag = 'quantized + clamped' if clip else 'no quantization/clamp'
        lines += ['', f'Monte Carlo ({tag}): true DoLP above which median |AoP error| stays below threshold:']
        for k, s0 in enumerate(s0_levels):
            sel = [r for r in mc_rows if r['clip'] == clip and r['s0'] == s0]
            d = np.array([r['dolp_true'] for r in sel])
            e = np.array([r['aop_err_median_deg'] for r in sel])
            b0 = sel[0]['dolp_meas_mean']
            lines.append(f'  s0 {s0:.0f} (p{MC_S0_PERCENTILES[k]}): mean measured DoLP at true 0 = {b0:.3f}; '
                         + ', '.join(f'{t} deg: {crossing(d, e, t):.3f}' for t in AOP_THRESHOLDS_DEG))
    text = '\n'.join(lines)
    with open(os.path.join(args.output_dir, 'summary.txt'), 'w') as f:
        f.write(text + '\n')
    print('\n' + text)


if __name__ == '__main__':
    main()
