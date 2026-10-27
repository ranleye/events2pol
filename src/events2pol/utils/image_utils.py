"""Generic image/array registration primitives shared across the registration pipeline."""
import numpy as np
from skimage.transform import resize as sk_resize

# Number of bins per axis for the 2D joint histogram used by mutual_information(). Coarser than
# typical 8-bit-image MI use (e.g. 256 bins) since both inputs here are continuous, noisy,
# [0,1]-normalized signals rather than clean discrete pixel values -- too many bins makes the
# joint histogram sparse and the MI estimate noisy; too few discards the structure MI needs to
# detect.
MI_HISTOGRAM_BINS = 28


def crop_and_resize(image, crop_height, center_x, center_y, target_hw):
    """
    Center-crops `image` to a box of size (crop_height, crop_width) -- crop_width locked to
    target_hw's aspect ratio -- centered at (center_x, center_y), then resizes to target_hw.
    Returns None if the requested box doesn't fit within `image`'s bounds.
    """
    target_h, target_w = target_hw
    native_h, native_w = image.shape[:2]
    crop_height = max(crop_height, 1.0)
    crop_width = crop_height * target_w / target_h

    x0 = center_x - crop_width / 2.0
    y0 = center_y - crop_height / 2.0
    x1 = x0 + crop_width
    y1 = y0 + crop_height

    if x0 < 0 or y0 < 0 or x1 > native_w or y1 > native_h:
        return None

    xi0, yi0 = int(round(x0)), int(round(y0))
    xi1, yi1 = int(round(x1)), int(round(y1))
    xi1 = max(xi1, xi0 + 1)
    yi1 = max(yi1, yi0 + 1)
    cropped = image[yi0:yi1, xi0:xi1]

    resized = sk_resize(cropped, target_hw, order=1, mode='reflect', anti_aliasing=True, preserve_range=True)
    return resized.astype(np.float32)


def mutual_information(a, b, bins=MI_HISTOGRAM_BINS):
    """
    Mutual information between two same-shape arrays, estimated from their 2D joint histogram.

    Captures arbitrary statistical dependency between the two images' value distributions rather
    than assuming a linear/monotonic brightness correspondence, and involves no derivative/
    high-pass step, so it doesn't mechanically amplify per-pixel sensor noise into spurious
    structure the way a gradient-based feature would.

    Always >= 0 (0 iff the two images are statistically independent); no fixed upper bound.
    """
    hgram, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=bins)
    pxy = hgram / hgram.sum()
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    px_py = px[:, None] * py[None, :]
    nzs = pxy > 0
    return float(np.sum(pxy[nzs] * np.log(pxy[nzs] / px_py[nzs])))
