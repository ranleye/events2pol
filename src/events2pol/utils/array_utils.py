"""Generic numpy array helpers shared across bias-sweep evaluation and diagnostic scripts."""
import numpy as np


def split_on_off(events):
    """
    Separate an event array into ON and OFF event arrays.
    """
    return events[events["p"] == 1], events[events["p"] == 0]


def patch_mask(
    events: np.ndarray, patch_x: int, patch_y: int, patch_size: int
) -> np.ndarray:
    """
    Boolean mask selecting the events that fall inside a square patch.

    The patch covers x in [patch_x, patch_x + patch_size) and y in [patch_y, patch_y + patch_size).
    Each event array needs its own mask, since masks are indexed by event, not by pixel.
    """
    return (
        (events["x"] >= patch_x)
        & (events["x"] < patch_x + patch_size)
        & (events["y"] >= patch_y)
        & (events["y"] < patch_y + patch_size)
    )


def phase_angle_deg(c1):
    """
    Phase angle of a fundamental coefficient, in degrees over [0, 180).

    np.fft.rfft uses exp(-2j*pi*j*k/B). With bin j at angle 180*j/B from the period start, a
    waveform A*cos(2*(theta - phi)) gives c1 = (A*B/2) * exp(-2j*phi), so phi = -angle(c1) / 2.

    This equals the AoP only up to a constant offset and a direction convention, neither of which
    has been calibrated against ground truth yet. Accepts scalars or arrays; NaN stays NaN.
    """
    return (np.rad2deg(-np.angle(c1)) / 2.0) % 180.0


def finite_summary(values, reduce) -> float:
    """
    Reduces the finite entries of values (any shape); NaN if there are none, without numpy's
    all-NaN warning.
    """
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    return float(reduce(values)) if values.size else float("nan")
