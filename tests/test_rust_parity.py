"""The Rust kernels must give the results of the Python functions they replace."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as ndi

from myopari.processors import _accel, functions_utils, nata_utils

needs_rust = pytest.mark.skipif(_accel.core is None, reason="myopari_core is not installed")
SEEDS = range(8)


def _image(rng, shape, dtype=np.float32):
    return (ndi.gaussian_filter(rng.random(shape), 1.5) * 800).astype(dtype)


def _labels(rng, shape=(60, 52, 7), classes=5, smooth=(1.5, 1.5, 0.4)):
    """Blobs, holes and isolated voxels of every class."""
    noise = np.stack([ndi.gaussian_filter(rng.random(shape), smooth) for _ in range(classes)])
    noise[0] += noise.std() * rng.uniform(0, 1.5)
    return noise.argmax(0).astype(np.uint8)


def _layouts(array):
    """The same values with other memory layouts."""
    yield array
    yield np.asfortranarray(array)
    yield np.repeat(array, 2, axis=0)[::2]
    yield array[::-1].copy()[::-1]


def _same(function, array, *args, **kwargs):
    expected = function.__wrapped__(array, *args, **kwargs)
    before = array.copy()
    for a in _layouts(array):
        got = function(a, *args, **kwargs)
        assert got.dtype == expected.dtype
        np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(array, before)


@needs_rust
@pytest.mark.parametrize("shape", [(40, 33, 9), (1, 12, 5), (12, 1, 5), (12, 9, 1)])
@pytest.mark.parametrize("options", [{}, {"niter": 4, "kappa": 20, "gamma": 0.1, "step": (1.0, 2.0, 0.5)}])
def test_anisodiff3(shape, options):
    image = _image(np.random.default_rng(0), shape)
    expected = nata_utils.anisodiff3.__wrapped__(image, **options)
    for a in _layouts(image):
        got = nata_utils.anisodiff3(a, **options)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, expected, rtol=1e-5)


@needs_rust
@pytest.mark.parametrize("shape", [(40, 33, 9), (5, 4, 3), (1, 1, 2)])
def test_clip_and_scale(shape):
    image = _image(np.random.default_rng(1), shape)
    expected = nata_utils._clip_and_scale.__wrapped__(image, 0.5, 99.5)
    got = nata_utils._clip_and_scale(image, 0.5, 99.5)
    assert got.dtype == expected.dtype
    np.testing.assert_allclose(got, expected, atol=1e-12)


@needs_rust
@pytest.mark.parametrize("shape", [(8, 40, 36), (2, 33, 41), (5, 64, 64)])
@pytest.mark.parametrize("threads", [1, 3, None])
def test_n4_log_bias_field(shape, threads):
    sitk = pytest.importorskip("SimpleITK")
    rng = np.random.default_rng(shape[1])
    # a smooth bias over blobs, on a background that the mask leaves out
    ramp = np.linspace(0.6, 1.4, shape[2], dtype=np.float32)
    image = _image(rng, shape) * ramp
    mask = (image > np.percentile(image, 30)).astype(np.uint8)
    default = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    units = threads or default
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(units)
    try:
        spacing, origin = (1.0, 2.0, 2.0), (0.0, 0.5, 0.5)
        _same(nata_utils._n4_log_bias_field, image, mask, spacing, origin, [20, 20, 10, 10], units)
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(default)


@needs_rust
def test_clip_and_scale_nan():
    image = np.ones((3, 3, 3), np.float32)
    image[0, 0, 0] = np.nan
    assert np.isnan(nata_utils._clip_and_scale(image, 0.5, 99.5)).all()


@needs_rust
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("size", [30, 63, 64, 97, 200])
def test_resize_slices(size, dtype):
    image = _image(np.random.default_rng(size), (size, size, 4), dtype) / 800
    expected = functions_utils._resize_slices.__wrapped__(image, 64)
    for a in _layouts(image):
        got = functions_utils._resize_slices(a, 64)
        assert got.dtype == expected.dtype
        np.testing.assert_allclose(got, expected, atol=1e-6 if dtype == np.float32 else 1e-12)


@needs_rust
@pytest.mark.parametrize("dim", [20, 47, 64, 65, 101, 150])
def test_resize_argmax(dim):
    prob = np.random.default_rng(dim).random((3, 5, 64, 64), dtype=np.float32)
    prob = ndi.gaussian_filter(prob, (0, 0, 2, 2))
    expected = functions_utils._resize_argmax.__wrapped__(prob, dim)
    got = functions_utils._resize_argmax(prob, dim)
    assert got.dtype == expected.dtype
    assert (got == expected).mean() >= 0.9999


@needs_rust
def test_crop_and_restore_round_trip():
    image = np.zeros((90, 70, 6), np.float32)
    image[7:81, 5:66, 1:5] = 1 + _image(np.random.default_rng(3), (74, 61, 4))
    low, high = functions_utils._nonzero_bounds(image)
    assert (list(low), list(high)) == ([7, 5, 1], [80, 65, 4])
    resized, info = functions_utils.crop_resize_image(image, 64)
    assert resized.shape == (64, 64, 4)
    assert info["crop_index"] == (slice(13, 74), slice(5, 66), slice(1, 5))
    prob = np.random.default_rng(4).random((4, 3, 64, 64), dtype=np.float32)
    mask = functions_utils.restore_mask(prob, info)
    assert mask.shape == image.shape and mask.dtype == np.int16
    with pytest.raises(ValueError):
        functions_utils.crop_resize_image(np.zeros_like(image))


@needs_rust
@pytest.mark.parametrize("seed", SEEDS)
def test_mask_clean_up(seed):
    rng = np.random.default_rng(seed)
    n = nata_utils
    for smooth in [(1.5, 1.5, 0.4), (3, 3, 1), (0, 0, 0)]:
        seg = _labels(rng, smooth=smooth)
        for min_size, hole_area in [(0, 0), (1, 1), (20, 10), (200, 100), (50, 0)]:
            _same(n.postprocess_multiclass_volume, seg, min_size, hole_area)
        # sparse volumes: several separate components of labelled voxels
        sparse = np.where(ndi.gaussian_filter(rng.random(seg.shape), 2) > 0.52, seg, 0).astype(np.uint8)
        for s in (seg, sparse):
            for gap in (0, 1, 3, 12):
                _same(n.keep_heart_components, s, max_gap=gap)
            for dist, fraction in [(3, 0.1), (1.5, 0.5), (0, 0.1), (5, 0.9)]:
                _same(n.remove_rv_junction_scar, s, max_dist=dist, min_fraction=fraction)
            for options in [
                {},
                {"min_ratio": 0.9},
                {"min_component_voxels": 60, "dilation_iter": 1},
                {"min_component_voxels": 10**6},
                {"dilation_iter": 0},
            ]:
                _same(n.postprocess_scar_3d, s, **options)
            for coverage in (0.0, 0.3, 0.9):
                _same(n.trim_unannotated_slices, s, coverage, myo_labels=(2, 3))
            for voxels in (2, 20, 500):
                _same(n.remove_small_mvo, s, voxels)


@needs_rust
def test_scar_far_from_the_wall():
    seg = np.zeros((60, 60, 5), np.uint8)
    seg[10:20, 10:20, 1:4] = 2
    seg[12:18, 12:18, 1:4] = 1
    for column in (20, 25, 40):
        for width in (1, 3, 10):
            s = seg.copy()
            s[10:20, column : column + width, 1:4] = 3
            _same(nata_utils.postprocess_scar_3d, s)


@needs_rust
def test_slices_without_rv_and_ties():
    seg = np.zeros((30, 30, 4), np.uint8)
    seg[0:3, 0:3, 0] = 3  # corner of a slice without RV
    seg[10:14, 10:14, 2] = 3
    seg[15, 15, 2] = 4
    _same(nata_utils.remove_rv_junction_scar, seg)
    # two hearts of the same size: the first one in (x, y, z) order wins
    seg = np.zeros((40, 40, 4), np.uint8)
    seg[2:5, 20:23, 3] = 2
    seg[30:33, 2:5, 0] = 2
    _same(nata_utils.keep_heart_components, seg, max_gap=2)


@needs_rust
@pytest.mark.parametrize("value", [0, 1, 2, 3, 4])
def test_uniform_volumes(value):
    seg = np.full((9, 8, 3), value, np.uint8)
    for name in (
        "postprocess_multiclass_volume",
        "keep_heart_components",
        "remove_rv_junction_scar",
        "postprocess_scar_3d",
        "trim_unannotated_slices",
        "remove_small_mvo",
    ):
        _same(getattr(nata_utils, name), seg)


def test_other_dtypes_use_python():
    seg = _labels(np.random.default_rng(0)).astype(np.int32)
    out = nata_utils.postprocess_multiclass_volume(seg)
    assert out.dtype == np.int32


def test_rust_can_be_switched_off():
    code = (
        "from myopari.processors import _accel, nata_utils; import numpy as np;"
        "assert _accel.core is None;"
        "nata_utils.anisodiff3(np.ones((4, 4, 4), np.float32))"
    )
    src = str(Path(__file__).resolve().parents[1] / "src")
    env = {**os.environ, "MYOPARI_NO_RUST": "1", "PYTHONPATH": src}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
