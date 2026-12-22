import numpy as np
import pytest

from myopari.processors import aha

LV, MYO, RV = 1, 2, 3  # class ids of the phantom (as the CINE SAX model)


def phantom(n_slices=10, size=64, rv=True):
    """SAX stack (z, y, x) ordered apex -> base: the ring grows with z.

    The RV sits on the left of the image, so the septum points to 180 deg.
    """
    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(yy - size // 2, xx - size // 2)
    stack = np.zeros((n_slices, size, size), np.uint8)
    for z in range(n_slices):
        inner = 4 + z
        outer = inner + 6
        if rv and z >= 2:
            right = np.hypot(yy - size // 2, xx - (size // 2 - outer - 6))
            stack[z][right < 8] = RV
        stack[z][radius < outer] = MYO
        stack[z][radius < inner] = LV
    return stack


def test_all_17_segments_are_labelled():
    result = aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV])
    assert set(np.unique(result["label"])) == set(range(0, 18))
    assert not result["flip"]
    assert np.isfinite(result["thickness"][:16]).all()  # 17: apex cap


def test_septum_points_to_the_rv():
    result = aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV])
    sources = {i["source"] for i in result["info"].values()}
    assert "RV contact" in sources
    for inf in result["info"].values():
        assert abs(inf["septum"] - 180) < 20


def test_wall_thickness_matches_the_phantom():
    result = aha.compute_aha17(phantom(), 2.0, [MYO], [LV], [RV])
    # the ring is 6 px thick, pixel size 2 mm
    assert np.nanmean(result["thickness"]) == pytest.approx(12.0, abs=3.0)


def test_base_first_stack_is_flipped_to_apex_first():
    stack = phantom()
    forward = aha.compute_aha17(stack, 1.0, [MYO], [LV], [RV])
    reverse = aha.compute_aha17(stack[::-1], 1.0, [MYO], [LV], [RV])
    assert reverse["flip"]
    assert np.array_equal(forward["label"], reverse["label"])


def test_no_rv_assumes_the_septum():
    result = aha.compute_aha17(phantom(rv=False), 1.0, [MYO], [LV], [RV])
    assert {i["source"] for i in result["info"].values()} == {"assumed"}


def test_too_few_slices_returns_none():
    assert aha.compute_aha17(phantom(n_slices=3), 1.0, [MYO], [LV], [RV]) is None
    assert aha.compute_aha17(np.zeros((10, 32, 32)), 1.0, [MYO], [LV], [RV]) is None


def test_reference_frame_reuses_the_slice_grouping():
    ed = aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV])
    shrunk = phantom().copy()
    shrunk[-1] = 0  # the base-most slice is empty in this frame
    es = aha.compute_aha17(shrunk, 1.0, [MYO], [LV], [RV], reference=ed)
    assert {s: i["group"] for s, i in es["info"].items()} == {
        s: i["group"] for s, i in ed["info"].items()
    }
    assert es["flip"] == ed["flip"]
    # the empty slice has no segments, the others keep theirs
    assert not es["label"][..., -1].any()
    assert np.array_equal(es["label"][..., :-1], ed["label"][..., :-1])


def test_missing_rv_takes_the_septum_of_the_reference():
    ed = aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV])
    es = aha.compute_aha17(
        phantom(rv=False), 1.0, [MYO], [LV], [RV], reference=ed
    )
    assert {i["source"] for i in es["info"].values()} == {"from ED"}


def test_wall_thickening_in_percent():
    ed = {"thickness": np.array([10.0, 12.0, np.nan, 0.0])}
    es = {"thickness": np.array([15.0, 12.0, 9.0, 5.0])}
    out = aha.wall_thickening(ed, es)
    assert out[0] == pytest.approx(50.0, abs=1e-6)
    assert out[1] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(out[2]) and np.isnan(out[3])


def test_key_facts_name_the_extremes():
    thickness = np.arange(1.0, 18.0)  # segment i is i mm thick
    ed = {"thickness": thickness}
    es = {"thickness": thickness[::-1]}
    thickening = aha.wall_thickening(ed, es)
    facts = aha.key_facts(ed, es, thickening)
    assert "Thickest wall at ED: segment 17 (apex), 17.0 mm" in facts
    assert "Thinnest wall at ED: segment 1 (basal anterior), 1.0 mm" in facts
    assert "Thickest wall at ES: segment 1 (basal anterior), 17.0 mm" in facts
    assert "Lowest systolic thickening: segment 17 (apex) -94%" in facts
    table = aha.measurement_table(ed, es, thickening)
    assert table.count("Segment ") == 17


def test_endocardial_radius_and_wall_motion():
    ed = aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV], slice_mm=8.0)
    assert ed["length_mm"] == pytest.approx(8.0 * len(ed["info"]))
    # a ring of inner radius 4 + z: the mean radius grows towards the base
    assert np.nanmin(ed["endo"]) > 0
    es = dict(ed, endo=ed["endo"] - 2.0)
    assert np.allclose(aha.wall_motion(ed, es)[:16], 2.0)
    assert aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV])["length_mm"] is None


def test_apex_cap_has_no_value():
    result = aha.compute_aha17(phantom(), 1.0, [MYO], [LV], [RV])
    assert 17 in result["label"]  # still labelled: it decides the grouping
    assert np.isnan(result["thickness"][16]) and np.isnan(result["endo"][16])
    assert np.isfinite(result["thickness"][:16]).all()
    assert "Segment 17" not in aha.measurement_table(result)


def test_empty_slices_around_the_heart_do_not_swap_apex_and_base():
    # the slices outside the heart are empty at both ends of the stack
    padded = np.concatenate(
        [np.zeros((1, 64, 64), np.uint8), phantom(), np.zeros((2, 64, 64), np.uint8)]
    )
    forward = aha.compute_aha17(padded, 1.0, [MYO], [LV], [RV])
    reverse = aha.compute_aha17(padded[::-1], 1.0, [MYO], [LV], [RV])
    assert not forward["flip"]
    assert reverse["flip"]
    assert np.array_equal(forward["label"], reverse["label"])


def test_a_wide_apex_tip_or_a_closed_basal_slice_do_not_swap_apex_and_base():
    stack = phantom()
    # apex tip: the thin wall of the last grazed slice has a high ratio
    tip = np.zeros_like(stack[0])
    yy, xx = np.mgrid[:64, :64]
    radius = np.hypot(yy - 32, xx - 32)
    tip[radius < 9] = MYO
    tip[radius < 8] = LV
    # basal slice partly closed by the valve plane: almost no cavity
    closed = stack[-1].copy()
    closed[closed == LV] = MYO
    stack = np.concatenate([tip[None], stack, closed[None]])
    assert not aha.compute_aha17(stack, 1.0, [MYO], [LV], [RV])["flip"]
    assert aha.compute_aha17(stack[::-1], 1.0, [MYO], [LV], [RV])["flip"]
