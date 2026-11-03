"""
Phase-based voxelization, for events already tagged with their interpolated LP (polarizer) angle
(see phase_crop_and_augment.py's phase-crop stage), as an alternative to events_to_voxel_torch's time-based
binning (events2pol_unet/events_contrast_maximization/utils/event_utils.py).

A rotation recording's event-arrival time is only a proxy for LP angle, and a slightly biased one
at that (the stage accelerates/decelerates at the start/end of its sweep). Binning by the
interpolated phase itself is exact, and -- unlike time -- is a quantity where "rolling the bins"
has a direct physical meaning: a constant angle shift. build_phase_voxel() additionally wraps its
triangular bilinear kernel circularly across the 180 deg period boundary (time-based voxels have
no such wraparound, since recordings don't repeat), which is what makes that roll operation
correct at the bin boundary rather than merely closest-bin-correct everywhere else.
"""

import torch


def build_phase_voxel(x, y, phase_deg, p, start_angle, num_bins, sensor_size, device=None):
    """
    Turns phase-tagged events into a (num_bins, H, W) voxel grid via circular temporal-bilinear
    interpolation over phase, wrapping the triangular kernel around the 180 deg period instead of
    clamping it to [0, num_bins - 1] as events_to_voxel_torch does.

    Each event's phase is mapped to a bin-normalized position:
        phase_frac = (phase_deg - start_angle) / 180.0
        phase_norm = phase_frac * num_bins
    and, for each bin bi, weighted by a circular distance:
        d = phase_norm - bi
        d = d - num_bins * round(d / num_bins)   # wraps d into [-num_bins / 2, num_bins / 2)
        weight = max(0, 1 - abs(d))
    so that events near both ends of the period contribute to bin 0 and bin num_bins - 1 together,
    instead of one end being clamped to a boundary bin's full weight.

    Since the kernel is nonzero in at most two adjacent bins, it is computed in one pass: with
    b0 = floor(phase_norm) and f = phase_norm - b0, each event adds p * (1 - f) to bin
    b0 mod num_bins and p * f to bin (b0 + 1) mod num_bins. This equals the per-bin formula
    above for every bin, and takes time proportional to the number of events, not to
    num_bins times the number of events. The wrap is correct for any
    real-valued phase_deg, not just values already inside [start_angle, start_angle + 180) -- a
    constant angle shift added to phase_deg before calling this (the rotation-augmentation "roll
    the bins" trick -- see phase_crop_and_augment.py's augment stage) does not need to be re-wrapped into
    that range first, and is exactly equivalent to building the un-shifted voxel and then rolling
    it circularly along its bin axis.

    Args:
        -   x, y: (N,) tensor, event pixel coordinates
        -   phase_deg: (N,) tensor, per-event interpolated LP angle in degrees (may already carry
            an augmentation shift; need not lie in [start_angle, start_angle + 180))
        -   p: (N,) tensor, polarity, {-1, 1}
        -   start_angle: float, the scene's own (unshifted) start angle, as read from
            other_data.csv / the phase-tagged hdf5 file's 'start_angle' attribute
        -   num_bins: int, number of phase bins (180 is recommended: one bin per degree, matching
            the mechanical sweep's own angular resolution -- no finer information exists in the
            position signal -- and it keeps the bin-roll-by-90-for-a-pi/2-shift identity exact and
            integral)
        -   sensor_size: (H, W) tuple
        -   device: device to put the voxel grid on. If left empty, same device as the events.

    Returns:
        voxel: (num_bins, H, W) tensor
    """
    if device is None:
        device = x.device
    assert len(x) == len(y) == len(phase_deg) == len(p)
    H, W = sensor_size

    phase_frac = (phase_deg - start_angle) / 180.0
    phase_norm = phase_frac * num_bins

    # Lower bin and fractional position past it. The triangular kernel is nonzero only in bins
    # b0 (weight 1 - f) and b0 + 1 (weight f); remainder() applies the circular wrap.
    b0_float = torch.floor(phase_norm)
    f = phase_norm - b0_float
    b0 = b0_float.long().remainder(num_bins)
    b1 = (b0 + 1).remainder(num_bins)

    # Scatter both contributions into a flat (num_bins * H * W) array, then reshape.
    pix = y.long() * W + x.long()
    voxel = torch.zeros(num_bins * H * W, dtype=p.dtype, device=device)
    voxel.index_add_(0, (b0 * (H * W) + pix).to(device), (p * (1.0 - f)).to(device))
    voxel.index_add_(0, (b1 * (H * W) + pix).to(device), (p * f).to(device))
    return voxel.view(num_bins, H, W)
