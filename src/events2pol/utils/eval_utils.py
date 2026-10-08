"""
Metric and display helpers for evaluating DoLP / AoP predictions against ground truth.

AoP inputs to the circular metrics are in radians with period pi; outputs are in radians.
Masks are boolean arrays with the same shape as the images.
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

def _circular_diff(img1, img2):
    # Smallest angular distance between two AoP images with period pi, in [0, pi / 2].
    # Assumes both inputs lie in the same interval of width pi (e.g. [-pi / 2, pi / 2]).
    delta = np.abs(img1 - img2)
    return np.minimum(delta, np.pi - delta)

def mce(img1, img2, mask=None):
    diff = _circular_diff(img1, img2)

    if mask is not None:
        diff = diff[mask]
    return np.mean(diff) if diff.size > 0 else np.nan

def median_ce(img1, img2, mask=None):
    diff = _circular_diff(img1, img2)

    if mask is not None:
        diff = diff[mask]
    return np.median(diff) if diff.size > 0 else np.nan
