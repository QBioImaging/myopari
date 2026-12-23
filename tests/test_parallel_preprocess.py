"""Preprocessing the cardiac phases in parallel must not change anything."""

import numpy as np
import scipy.ndimage as ndi

from myopari.processors import SEGProcessor, nata_utils


def test_parallel_preprocess_matches_one_by_one(monkeypatch):
    rng = np.random.default_rng(0)
    volumes = [ndi.gaussian_filter(rng.random((96, 80, 4)), 2).astype(np.float32) * 800 for _ in range(6)]
    monkeypatch.setattr(SEGProcessor.os, "cpu_count", lambda: 4)  # threads on a small CI machine too

    parallel = list(SEGProcessor._preprocess_all(volumes))

    assert len(parallel) == len(volumes)
    for volume, data in zip(volumes, parallel):
        expected = nata_utils.preprocess(volume)
        np.testing.assert_array_equal(data["image"], expected["image"])
        assert data["restore_info"] == expected["restore_info"]
