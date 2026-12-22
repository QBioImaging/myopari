import numpy as np

from myopari.processors.temporal_smoothing import temporal_smooth


def _sequence(volumes, size=20):
    """(T, X, Y, Z) label maps whose label-1 voxel count follows `volumes`."""
    seg = np.zeros((len(volumes), size, size, 1), np.uint8)
    for t, v in enumerate(volumes):
        seg[t].reshape(-1)[: int(v)] = 1
    return seg


def _lv_curve(n=40):
    phase = np.arange(n) / n
    return np.round(200 - 120 * np.sin(np.pi * np.minimum(phase * 2.2, 1.0)))


def test_smooth_curve_keeps_ed_and_es_frames():
    seg = _sequence(_lv_curve())
    out = temporal_smooth(seg, [1])
    assert np.array_equal(out, seg)


def test_spike_frame_is_replaced():
    vols = _lv_curve()
    vols[20] = 20  # segmentation failure: LV nearly missing
    seg = _sequence(vols)
    out = temporal_smooth(seg, [1])
    assert (out[20] == 1).sum() > 100
    assert np.array_equal(out[19], seg[19])
