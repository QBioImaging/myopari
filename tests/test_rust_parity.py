"""The Rust kernels must give the results of the Python functions they replace."""

import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.ndimage as ndi

from myopari.processors import _accel, aha, functions_utils, nata_utils, temporal_smoothing

needs_rust = pytest.mark.skipif(_accel.core is None, reason="myopari_core is not installed")
SEEDS = range(8)
# On ARM64, ITK's compiled code rounds differently from the Rust kernels (most
# likely it fuses multiply-adds), so N4 matches closely there, not bit for bit.
N4_TOLERANCE = 1e-4 if platform.machine().lower() in ("aarch64", "arm64") else 0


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


def _close(got, expected, rtol=0, atol=0):
    """Equal; within the tolerance if one is given."""
    if rtol or atol:
        np.testing.assert_allclose(got, expected, rtol=rtol, atol=atol)
    else:
        np.testing.assert_array_equal(got, expected)


def _same(function, array, *args, rtol=0, atol=0, **kwargs):
    expected = function.__wrapped__(array, *args, **kwargs)
    before = array.copy()
    for a in _layouts(array):
        got = function(a, *args, **kwargs)
        assert got.dtype == expected.dtype
        _close(got, expected, rtol, atol)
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
        _same(
            nata_utils._n4_log_bias_field, image, mask, spacing, origin, [20, 20, 10, 10], units,
            atol=N4_TOLERANCE,  # of the log field
        )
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


# ---------------------------------------------------------------------------
# Temporal smoothing and the report volumes
# ---------------------------------------------------------------------------
def _sequence(rng, frames):
    """A beating blob per class, with a few frames of a wrong size."""
    yy, xx = np.mgrid[:32, :32]
    distance = np.hypot(yy - 15.3, xx - 16.1)
    seg = np.zeros((frames, 32, 32, 3), np.uint8)
    for t in range(frames):
        radius = 8 + 3 * np.cos(2 * np.pi * t / frames)
        if rng.random() < 0.15:
            radius += rng.choice([-5, 5])
        for z in range(3):
            seg[t, ..., z][distance < radius + z] = 2
            seg[t, ..., z][distance < radius / 2 + rng.integers(0, 2)] = 1
    return seg


@needs_rust
@pytest.mark.parametrize("frames", [1, 2, 3, 4, 5, 8, 17, 30, 140])
def test_outlier_frames(frames):
    function = temporal_smoothing._outlier_frames
    rng = np.random.default_rng(frames)
    for _ in range(5):
        seg = _sequence(rng, frames)
        for window in (2, 3, 4, 7, 1000):
            for threshold, relative in [(2.0, 0.05), (1.0, 0.0), (0.5, 0.2), (0.0, 0.0)]:
                args = ([1, 2, 3, 300, -1], window, threshold, relative)
                expected = function.__wrapped__(seg, *args)
                for a in (seg, np.asfortranarray(seg), seg[::-1].copy()[::-1]):
                    got = function(a, *args)
                    assert got.dtype == expected.dtype
                    np.testing.assert_array_equal(got, expected)


@needs_rust
def test_count_voxels():
    seg = _labels(np.random.default_rng(0))
    for ids in ([1], [2, 3], [0], [], [4, 300, -2], [1, 1]):
        for a in _layouts(seg):
            assert functions_utils.count_voxels(a, ids) == functions_utils.count_voxels.__wrapped__(a, ids)


# ---------------------------------------------------------------------------
# The ITK steps around N4
# ---------------------------------------------------------------------------
SHAPES = [(40, 33, 9), (41, 32, 1), (1, 57, 46), (7, 1, 12), (1, 1, 1), (3, 2, 5), (64, 64, 4)]


def _values(rng, shape):
    """Skewed values, two groups, few levels, a constant and a negative range."""
    yield _image(rng, shape)
    yield np.where(rng.random(shape) < 0.3, 500, 20).astype(np.float32) + rng.random(shape, dtype=np.float32)
    yield rng.integers(0, 4, shape).astype(np.float32)
    yield np.full(shape, 7.25, np.float32)
    yield (rng.standard_normal(shape) * 1e-3).astype(np.float32)
    yield (rng.random(shape) ** 8 * 4000).astype(np.float32)


@needs_rust
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("factor", [1, 2, 3, 4])
def test_shrink(shape, factor):
    pytest.importorskip("SimpleITK")
    image = _image(np.random.default_rng(factor), shape)
    for factors in [(factor, factor, 1), (1, factor, factor), (factor, factor, factor)]:
        expected, spacing, origin = nata_utils._shrink.__wrapped__(image, factors)
        for a in _layouts(image):
            got = nata_utils._shrink(a, factors)
            assert got[0].dtype == expected.dtype
            np.testing.assert_array_equal(got[0], expected)
            assert got[1] == spacing and got[2] == origin


@needs_rust
@pytest.mark.parametrize("shape", SHAPES)
def test_otsu_mask(shape):
    pytest.importorskip("SimpleITK")
    rng = np.random.default_rng(shape[1])
    for _ in range(4):
        for image in _values(rng, shape):
            for bins in (2, 7, 128, 200, 1000):
                _same(nata_utils._otsu_mask, image, bins)


@needs_rust
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("factor", [1, 2, 3])
def test_remove_bias(shape, factor):
    pytest.importorskip("SimpleITK")
    if N4_TOLERANCE and factor == 3 and shape == (64, 64, 4):
        # the app shrinks by 2, where the positions are exact
        pytest.skip("its last slice lies on the edge of the shrunk grid, where ITK on ARM rounds the other way")
    rng = np.random.default_rng(factor)
    image = _image(rng, shape)
    for factors in [(factor, factor, 1), (1, factor, factor), (factor, factor, factor)]:
        small = nata_utils._shrink.__wrapped__(image, factors)[0].shape
        field = (rng.standard_normal(small) * 0.3).astype(np.float32)
        _same(nata_utils._remove_bias, image, field, factors, rtol=N4_TOLERANCE)


def _n4_with_itk(volume, shrink_factor=2):
    """`n4_bias_correction_3d` as it was, entirely in SimpleITK."""
    sitk = pytest.importorskip("SimpleITK")
    image = volume.astype(np.float32)
    shrink = [1, shrink_factor, shrink_factor]
    if image.shape[2] == 1:
        image, shrink = image[:, :, 0], shrink[1:]
    itk = sitk.GetImageFromArray(image)
    itk_shrunk = sitk.Shrink(itk, shrink)
    mask_shrunk = sitk.OtsuThreshold(itk_shrunk, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 30, 20])
    corrector.Execute(itk_shrunk, mask_shrunk)
    log_bias = corrector.GetLogBiasFieldAsImage(itk_shrunk)
    corrected = sitk.Divide(itk, sitk.Exp(sitk.Resample(log_bias, itk)))
    return sitk.GetArrayFromImage(corrected).astype(np.float32).reshape(volume.shape)


@pytest.mark.parametrize("shape", [(48, 44, 6), (37, 51, 3), (40, 33, 1), (64, 64, 2)])
def test_n4_matches_itk(shape):
    rng = np.random.default_rng(shape[0])
    volume = _image(rng, shape) * np.linspace(0.6, 1.4, shape[1], dtype=np.float32)[None, :, None]
    for shrink_factor in (1, 2, 3):
        got = nata_utils.n4_bias_correction_3d(volume, shrink_factor)
        # N4 is ill-conditioned on some of these small random volumes: on one,
        # ITK on x86 alone moves by 8e-3 with another number of threads
        _close(got, _n4_with_itk(volume, shrink_factor), rtol=1e-2 if N4_TOLERANCE else 0)


# ---------------------------------------------------------------------------
# AHA 17-segment geometry
# ---------------------------------------------------------------------------
def _heart(rng, size, slices, rv_angle=180.0, noise=0.0):
    """SAX heart (H, W, S): 1 myocardium, 2 LV cavity, 3 RV, apex first."""
    yy, xx = np.mgrid[:size, :size]
    centre = (size - 1) / 2 + rng.integers(-2, 3, 2) / 2  # also on half pixels
    seg = np.zeros((size, size, slices), np.uint8)
    for z in range(slices):
        outer = size * (0.14 + 0.16 * (z + 1) / slices)
        r = np.hypot(yy - centre[0], xx - centre[1])
        a = np.radians(rv_angle)
        rv = np.hypot(yy - (centre[0] - np.sin(a) * outer), xx - (centre[1] + np.cos(a) * outer))
        seg[..., z][(rv < outer * 0.8) & (r > outer)] = 3
        seg[..., z][r <= outer] = 1
        seg[..., z][r <= outer * 0.6] = 2
    if noise:
        flip = rng.random(seg.shape) < noise
        seg[flip] = rng.integers(0, 4, flip.sum())
    return seg


def _hearts():
    rng = np.random.default_rng(7)
    for size, slices, angle in [(48, 8, 180), (49, 4, 180), (64, 11, 150), (64, 6, 0), (40, 5, 90)]:
        yield _heart(rng, size, slices, angle)
        yield _heart(rng, size, slices, angle, noise=0.04)
    seg = _heart(rng, 48, 9)
    seg[seg == 3] = 0  # no RV: the septum is assumed
    yield seg
    seg = _heart(rng, 48, 9)
    seg[..., 4] = 0  # a gap in the stack
    seg[..., -1] = 0
    seg[..., 2][seg[..., 2] == 3] = 0  # a slice that borrows the septum
    yield seg
    seg = _heart(rng, 48, 7)
    yield seg[..., ::-1].copy()  # stored base first
    yield _labels(rng, (40, 36, 6), classes=4)


def _same_info(got, expected):
    assert list(got) == list(expected)
    for s, entry in expected.items():
        assert list(got[s]) == list(entry), s
        for key, value in entry.items():
            if key == "centre":
                np.testing.assert_array_equal(got[s][key], value)
            elif key == "septum" and value is not None:
                # NumPy's AVX-512 arctan2 can differ from libm in the last bit,
                # which near 0 degrees also turns 0 into 360
                turn = (got[s][key] - value + 180) % 360 - 180
                assert abs(turn) < 1e-9, (s, key, got[s][key], value)
            else:
                assert got[s][key] == value, (s, key)


@needs_rust
def test_apex_first():
    rng = np.random.default_rng(1)
    for seg in _hearts():
        for a in (seg, seg[..., ::-1], np.asfortranarray(seg)):
            assert aha.apex_first(a) == aha.apex_first.__wrapped__(a)
    for _ in range(300):  # small areas: many equal values in the ranks
        slices = int(rng.integers(1, 9))
        seg = rng.choice(np.uint8([0, 1, 2, 3]), (3, 3, slices), p=[0.2, 0.4, 0.2, 0.2])
        assert aha.apex_first(seg) == aha.apex_first.__wrapped__(seg)


@needs_rust
@pytest.mark.parametrize(
    "options",
    [{}, {"sense": -1}, {"n_cap": 0}, {"n_cap": 2, "min_myo_frac": 0.8}, {"contact_px": 1.5, "min_contact": 1}],
)
def test_aha17_labels_and_wall_geometry(options):
    for seg in _hearts():
        label, info = aha.aha17_labels.__wrapped__(seg, **options)
        for a in (seg, np.asfortranarray(seg)):
            got_label, got_info = aha.aha17_labels(a, **options)
            assert got_label.dtype == label.dtype
            np.testing.assert_array_equal(got_label, label)
            _same_info(got_info, info)

        for spacing, half_window in [(1.0, 5), (1.6406199932098389, 5), (0.7, 2.5), (1.0, 0)]:
            expected = aha.wall_geometry.__wrapped__(seg, label, info, spacing, half_window)
            got = aha.wall_geometry(seg, label, info, spacing, half_window)
            np.testing.assert_array_equal(got[0], expected[0])
            np.testing.assert_array_equal(got[1], expected[1])

        # a second frame, labelled like the first
        other = np.roll(seg, 2, axis=0)
        other[..., next(iter(info))][other[..., next(iter(info))] == 3] = 0
        expected = aha.aha17_labels.__wrapped__(other, reference=info, **options)
        got = aha.aha17_labels(other, reference=info, **options)
        np.testing.assert_array_equal(got[0], expected[0])
        _same_info(got[1], expected[1])


@needs_rust
def test_compute_aha17(monkeypatch):
    results = []
    for use_rust in (True, False):
        if not use_rust:
            for name in ("apex_first", "aha17_labels", "wall_geometry"):
                monkeypatch.setattr(aha, name, getattr(aha, name).__wrapped__)
        results.append([])
        for seg in _hearts():
            zyx = seg.transpose(2, 0, 1)
            ed = aha.compute_aha17(zyx, 1.37, [1], [2], [3], slice_mm=8.0)
            es = ed and aha.compute_aha17(np.roll(zyx, 1, axis=1), 1.37, [1], [2], [3], reference=ed)
            results[-1].append((ed, es))
    compared = 0
    for got_pair, expected_pair in zip(*results):
        for got, expected in zip(got_pair, expected_pair):
            assert (got is None) == (expected is None)
            if expected is None:
                continue
            compared += 1
            assert got["flip"] == expected["flip"] and got["length_mm"] == expected["length_mm"]
            for key in ("seg", "label", "thickness", "endo"):
                np.testing.assert_array_equal(got[key], expected[key])
            _same_info(got["info"], expected["info"])
    assert compared > 10


@needs_rust
def test_every_accelerated_function_has_a_kernel():
    """A misspelt kernel would silently leave the Python code running."""
    modules = (aha, functions_utils, nata_utils, temporal_smoothing)
    names = {
        name.lstrip("_")
        for module in modules
        for name, value in vars(module).items()
        if hasattr(value, "__wrapped__") and value.__module__.startswith("myopari.")
    }
    assert {"shrink", "otsu_mask", "remove_bias", "outlier_frames", "count_voxels", "wall_geometry"} <= names
    assert not {name for name in names if not hasattr(_accel.core, name)}
