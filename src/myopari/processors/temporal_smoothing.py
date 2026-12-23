"""Temporal smoothing for 4D CINE segmentations.

Operates on a sequence of 3D label maps (one per cardiac phase). Per-structure
volumes are expected to vary smoothly over the cycle; frames whose volume is an
outlier are flagged and replaced by their nearest non-flagged neighbour.
"""

from __future__ import annotations

import logging

import numpy as np
from scipy.signal import medfilt

from ._accel import accelerated

logger = logging.getLogger(__name__)


def structure_volumes(seg_4d: np.ndarray, label: int) -> np.ndarray:
    """Voxel count of ``label`` per timepoint for a ``(T, X, Y, Z)`` sequence."""
    return np.array([(seg_4d[t] == label).sum() for t in range(seg_4d.shape[0])])


def _odd(window: int) -> int:
    return window if window % 2 == 1 else window + 1


def smooth_volume_curve(volumes: np.ndarray, window: int) -> np.ndarray:
    """Median-filter a 1D volume curve (window forced odd).

    The cardiac cycle is periodic, so the curve is wrap-padded before filtering;
    zero-padding (the ``medfilt`` default) would corrupt the first and last
    frames, which is exactly where end-diastole usually sits.
    """
    if len(volumes) < 3:
        return volumes
    k = _odd(min(window, len(volumes)))
    pad = k // 2
    padded = np.pad(volumes.astype(float), pad, mode="wrap")
    return medfilt(padded, kernel_size=k)[pad:-pad]


def flag_outliers(
    residual: np.ndarray, threshold: float, min_abs: float = 0.0
) -> np.ndarray:
    """Boolean mask of timepoints whose residual is a z-score outlier.

    A z-score alone always flags the largest residuals, even on a perfectly
    smooth curve (they sit at the true ED / ES extrema, where a median filter
    clips the peak). A frame is therefore flagged only if it is also larger than
    ``min_abs``, in the same unit as ``residual``.
    """
    r = residual.astype(float)
    mu, sd = r.mean(), r.std()
    if sd < 1e-8:
        return np.zeros_like(r, dtype=bool)
    return (np.abs(r - mu) / sd > threshold) & (np.abs(r) > min_abs)


def interpolate_frames(seg_4d: np.ndarray, outlier_mask: np.ndarray) -> np.ndarray:
    """Replace flagged frames with their nearest non-flagged neighbour.

    A nearest-neighbour copy keeps labels integer-valued (no blending of classes).
    """
    out = seg_4d.copy()
    good = np.where(~outlier_mask)[0]
    if good.size == 0:
        return out
    for t in np.where(outlier_mask)[0]:
        nearest = good[np.argmin(np.abs(good - t))]
        out[t] = seg_4d[nearest]
    return out


@accelerated(np.uint8, ndim=4)
def _outlier_frames(seg_4d, foreground_labels, window, threshold, min_rel_deviation):
    """Frames in which the volume of one of the structures is an outlier."""
    combined = np.zeros(seg_4d.shape[0], dtype=bool)
    for label in foreground_labels:
        vols = structure_volumes(seg_4d, label)
        residual = vols.astype(float) - smooth_volume_curve(vols, window)
        min_abs = min_rel_deviation * float(vols.max() - vols.min())
        combined |= flag_outliers(residual, threshold, min_abs)
    return combined


def temporal_smooth(
    seg_4d: np.ndarray,
    foreground_labels: list[int],
    window: int = 3,
    threshold: float = 2.0,
    min_rel_deviation: float = 0.05,
) -> np.ndarray:
    """Smooth a ``(T, X, Y, Z)`` label sequence by flagging volume outliers.

    A frame is replaced if any structure's volume is an outlier relative to the
    median-smoothed curve: a z-score above ``threshold`` and a deviation of more
    than ``min_rel_deviation`` of the structure's volume range over the cycle.
    The second condition keeps real ED / ES frames of a smooth curve.
    """
    if seg_4d.ndim != 4 or seg_4d.shape[0] < 3:
        print("Temporal smoothing: sequence too short, skipping.")
        return seg_4d
    combined = _outlier_frames(seg_4d, foreground_labels, window, threshold, min_rel_deviation)
    if combined.any():
        logger.info("Temporal smoothing: replacing %d outlier frame(s).", int(combined.sum()))
    return interpolate_frames(seg_4d, combined)
