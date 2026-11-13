"""
Metric and display helpers for evaluating DoLP / AoP predictions against ground truth.

circular_error_from_vectors() takes raw (sin(2*AoP), cos(2*AoP)) vector pairs, not pre-recovered
AoP angles, and returns per-pixel circular error in radians -- see its own docstring.
"""

import numpy as np

def shift_aop_range(aop):
    return np.where(aop < 0, aop + np.pi, aop)

def rmse(img1, img2):
    return np.sqrt(np.mean((img1 - img2)**2))

def psnr(img1, img2, max_val=1.0):
    rmse_val = rmse(img1, img2)
    return 20 * np.log10(max_val / rmse_val)

def mae(img1, img2):
    return np.mean(np.abs(img1 - img2))

def aop_weight(gt_dolp, tau_lo, tau_hi):
    """
    Linear ramp in GT DoLP: 0 below tau_lo, rising to 1 at/above tau_hi. The numpy counterpart of
    train.py's compute_loss() AoP-loss weighting, so eval.py's masked AoP metrics use exactly the
    same weighting as the training loss.
    """
    return np.clip((gt_dolp - tau_lo) / (tau_hi - tau_lo), 0.0, 1.0)

def diff_display_scale(diff, mask=None, percentile=99.0, fallback=1.0):
    """
    Symmetric colour limit for a signed difference image: the given percentile of |diff| over the
    pixels selected by the boolean mask (all pixels if mask is None). Pixels beyond it saturate.
    Returns fallback if no pixel is selected or the percentile is 0, since limits of +/-0 would
    map every pixel to one colour.
    """
    values = np.abs(diff if mask is None else diff[mask])
    if values.size == 0:
        return fallback
    scale = float(np.percentile(values, percentile))
    return scale if scale > 0 else fallback

def circular_error_from_vectors(pred_sin, pred_cos, gt_sin, gt_cos, eps=1e-8):
    """
    Per-pixel circular AoP error in radians, from raw (sin(2*AoP), cos(2*AoP)) vector pairs -- the
    numpy counterpart of train.py's compute_loss() AoP term (no autograd needed here). pred_sin/
    pred_cos are normalized to unit length internally (gt is already unit-length by construction).
    With v̂=(sin α, cos α) and v=(sin β, cos β), atan2(cross, dot) = α−β wrapped into (−π, π];
    halving gives the AoP difference, and .abs() gives the minimal circular error.
    """
    norm = np.maximum(np.sqrt(pred_sin ** 2 + pred_cos ** 2), eps)
    pred_sin_hat, pred_cos_hat = pred_sin / norm, pred_cos / norm
    cross = pred_sin_hat * gt_cos - pred_cos_hat * gt_sin
    dot = pred_sin_hat * gt_sin + pred_cos_hat * gt_cos
    return np.abs(0.5 * np.arctan2(cross, dot))
