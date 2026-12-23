"""Tests for the LGE heart-only clean-up."""

import numpy as np
import scipy.ndimage as ndi

from myopari.processors.nata_utils import (
    keep_heart_components,
    n4_bias_correction_3d,
    preprocess,
    remove_rv_junction_scar,
)


def _ring(vol, z, cx, cy, r_in=6, r_out=10):
    xx, yy = np.mgrid[: vol.shape[0], : vol.shape[1]]
    d = np.hypot(xx - cx, yy - cy)
    vol[(d < r_out) & (d >= r_in), z] = 2
    vol[d < r_in, z] = 1


def test_blob_far_from_the_heart_is_removed():
    seg = np.zeros((120, 120, 6), np.uint8)
    for z in (1, 2, 3):
        _ring(seg, z, 40, 40)
    _ring(seg, 4, 100, 100)  # kidney-like ring on a single slice
    seg[96:100, 96:100, 4] = 3
    out = keep_heart_components(seg)
    assert (out[..., 4] == 0).all()
    assert (out[..., 1:4] == seg[..., 1:4]).all()


def test_rv_not_touching_the_myocardium_is_kept_if_close():
    seg = np.zeros((120, 120, 3), np.uint8)
    for z in range(3):
        _ring(seg, z, 40, 40)
    seg[35:45, 56:62, :] = 4  # RV 6 voxels away from the myocardium
    out = keep_heart_components(seg)
    assert (out == 4).sum() == (seg == 4).sum()


def test_empty_segmentation_is_unchanged():
    seg = np.zeros((20, 20, 3), np.uint8)
    assert keep_heart_components(seg).sum() == 0


def _scar_case(scar_x):
    """LV ring on slices 0-2, RV on its right, 3D scar block at columns `scar_x`."""
    seg = np.zeros((120, 120, 3), np.uint8)
    for z in range(3):
        _ring(seg, z, 40, 40)
    seg[30:50, 52:64, :] = 4  # RV touching the right side of the wall
    seg[36:44, scar_x, :] = 3
    return seg


def test_scar_at_the_rv_junction_becomes_myocardium():
    seg = _scar_case(slice(49, 51))  # scar next to the RV (columns 49-50, RV from 52)
    out = remove_rv_junction_scar(seg)
    assert (out == 3).sum() == 0
    assert (out[seg == 3] == 2).all()
    assert (out == 4).sum() == (seg == 4).sum()


def test_scar_in_the_free_wall_is_kept():
    seg = _scar_case(slice(30, 32))  # scar on the far (left) side of the wall
    seg[seg == 4] = 4
    assert np.array_equal(remove_rv_junction_scar(seg), seg)


def test_without_rv_or_scar_nothing_changes():
    seg = _scar_case(slice(30, 32))
    seg[seg == 4] = 0
    assert np.array_equal(remove_rv_junction_scar(seg), seg)
    assert np.array_equal(remove_rv_junction_scar(np.zeros((8, 8, 2), np.uint8)), np.zeros((8, 8, 2), np.uint8))


def test_single_slice_image_is_preprocessed():
    rng = np.random.default_rng(0)
    volume = ndi.gaussian_filter(rng.random((96, 80)), 2)[:, :, np.newaxis].astype(np.float32) * 800

    corrected = n4_bias_correction_3d(volume)
    data = preprocess(volume)

    assert corrected.shape == volume.shape and np.isfinite(corrected).all()
    assert data["image"].shape == (1, 1, 256, 256) and np.isfinite(data["image"]).all()
