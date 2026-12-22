import numpy as np

from myopari.processors.nata_utils import (
    trim_sequence_to_ed_range,
    trim_unannotated_slices,
)


def _ring_slice(size=40, r_lv=6, wall=3, myo_label=2):
    yy, xx = np.mgrid[:size, :size]
    d = np.hypot(yy - size / 2, xx - size / 2)
    sl = np.zeros((size, size), np.uint8)
    sl[d <= r_lv + wall] = myo_label
    sl[d <= r_lv] = 1
    return sl


def _blob_slice(size=40, r=8):
    """LV label without myocardium (atrium / blood pool)."""
    yy, xx = np.mgrid[:size, :size]
    sl = np.zeros((size, size), np.uint8)
    sl[np.hypot(yy - size / 2, xx - size / 2) <= r] = 1
    return sl


def test_drops_slices_without_myocardium_ring():
    seg = np.stack(
        [_blob_slice(), _ring_slice(), _ring_slice(), _blob_slice()], axis=-1
    )
    out = trim_unannotated_slices(seg)
    assert not out[..., 0].any() and not out[..., 3].any()
    assert np.array_equal(out[..., 1:3], seg[..., 1:3])


def test_keeps_longest_run_by_lv_area():
    big, small = _ring_slice(r_lv=8), _ring_slice(r_lv=4)
    seg = np.stack([small, _blob_slice(), big, big, big], axis=-1)
    out = trim_unannotated_slices(seg)
    assert not out[..., :2].any()
    assert np.array_equal(out[..., 2:], seg[..., 2:])


def test_scar_counts_as_myocardium_only_when_listed():
    seg = np.stack([_ring_slice(myo_label=3)] * 2, axis=-1)
    assert not trim_unannotated_slices(seg).any()
    out = trim_unannotated_slices(seg, myo_labels=(2, 3))
    assert np.array_equal(out, seg)


def test_empty_mask_stays_empty():
    seg = np.zeros((10, 10, 3), np.uint8)
    assert not trim_unannotated_slices(seg).any()


def test_sequence_uses_the_ed_slice_range_for_every_phase():
    ed = np.stack([_ring_slice(r_lv=8)] * 3 + [_blob_slice()], axis=-1)
    # at end-systole the LV is small and the last ring slice is open (no myocardium)
    es = np.stack([_ring_slice(r_lv=4)] * 2 + [_blob_slice(r=4)] * 2, axis=-1)
    # per phase, ES would lose its 3rd slice; with the ED range it is kept
    assert not trim_unannotated_slices(es)[..., 2].any()
    out_ed, out_es = trim_sequence_to_ed_range([es, ed])[::-1]
    assert np.array_equal(out_ed[..., :3], ed[..., :3]) and not out_ed[..., 3].any()
    assert np.array_equal(out_es[..., :3], es[..., :3]) and not out_es[..., 3].any()
