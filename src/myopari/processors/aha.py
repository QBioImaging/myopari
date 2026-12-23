"""AHA 17-segment model from a short-axis (SAX) segmentation.

Ported from the CMRSEG_Challenge ``AHA.ipynb`` notebook. Only numpy and
scipy are used. Volumes are (H, W, S) arrays of class ids in display
orientation (anterior up), with the class convention

    1 = LV myocardium, 2 = LV cavity, 3 = RV cavity
"""

import numpy as np
from scipy import ndimage as ndi
from scipy import stats

from ._accel import accelerated

# name, segments in the ring, id offset (the apex cap is segment 17)
GROUPS = (("basal", 6, 0), ("mid", 6, 6), ("apical", 4, 12))
MIN_SLICES = 4  # apex cap + basal + mid + apical


SEGMENT_NAMES = (
    "basal anterior",
    "basal anteroseptal",
    "basal inferoseptal",
    "basal inferior",
    "basal inferolateral",
    "basal anterolateral",
    "mid anterior",
    "mid anteroseptal",
    "mid inferoseptal",
    "mid inferior",
    "mid inferolateral",
    "mid anterolateral",
    "apical anterior",
    "apical septal",
    "apical inferior",
    "apical lateral",
    "apex",
)


def circ_mean(deg):
    """Circular mean of angles in degrees, in [0, 360)."""
    rad = np.radians(np.asarray(deg, float))
    return np.degrees(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360


def sector_index(ang, septum, sense, n_seg):
    """0-based AHA segment of image angle(s) `ang` (deg, 0 = right, 90 = up).

    6 segments: the septum is the 2|3 boundary; 4 segments: the septum is
    the middle of segment 2.
    """
    off = 1.5 if n_seg == 6 else 1.0
    shifted = (off - sense * (septum - ang) / (360 / n_seg)) % n_seg + 0.5
    return np.floor(shifted).astype(int) % n_seg


@accelerated(np.uint8)
def apex_first(seg_f):
    """Are the slices stored apex -> base?

    From the base to the apex the LV cavity and the RV get smaller and the
    cavity-to-myocardium ratio falls. The trend (Spearman correlation with
    the slice position) of the three is summed over the slices with
    myocardium. The two end slices alone are not reliable: the empty slices
    outside the heart, the thin wall of the apex tip and the basal slice
    partly closed by the valve plane all fooled a comparison of the ends and
    swapped the basal and apical slices.
    """
    myo = (seg_f == 1).sum((0, 1))
    inside = np.nonzero(myo)[0]
    if len(inside) < 3:
        return True
    cavity = (seg_f == 2).sum((0, 1))[inside]
    rv = (seg_f == 3).sum((0, 1))[inside]
    position = np.arange(len(inside))
    score = 0.0
    for values in (cavity, rv, cavity / myo[inside]):
        if np.ptp(values) > 0:
            score += stats.spearmanr(position, values)[0]
    return score >= 0


@accelerated(np.uint8)
def aha17_labels(
    seg_f,
    n_cap=1,
    min_myo_frac=0.35,
    sense=1,
    contact_px=4,
    min_contact=15,
    reference=None,
):
    """AHA 17-segment label map from one frame (slices ordered apex -> base).

    The base-most slice is the last with at least `min_myo_frac` of the
    largest myocardium area. The `n_cap` apex-most slices are segment 17;
    the other slices are split in three (basal 1-6, mid 7-12, apical
    13-16). Within a slice the myocardium is cut into angular sectors; the
    septum is where the RV touches the myocardium. Slices without RV
    contact borrow the circular mean of the others. sense=+1 numbers the
    segments counter-clockwise in the display (anterior up).

    `reference` is the `info` of another frame of the same series (e.g.
    end-diastole when labelling end-systole): its slice grouping is reused
    so that the segments of both frames match, and a slice without RV
    contact takes the septum angle of the reference before borrowing.

    Returns (label (H, W, S) int, info {slice: dict}).
    """
    height, width, n_slices = seg_f.shape
    myo = seg_f == 1
    area = myo.sum((0, 1))
    if reference is None:
        base = max(
            s for s in range(n_slices) if area[s] >= min_myo_frac * area.max()
        )
        used = list(range(base + 1))
        cap, rest = used[:n_cap], used[n_cap:][::-1]  # rest: base -> apex
        groups = [list(g) for g in np.array_split(rest, 3)]
    else:
        used = sorted(reference)
        cap = [s for s in used if reference[s]["group"] == "apex cap"]
        groups = [
            [s for s in used if reference[s]["group"] == name]
            for name, _, _ in GROUPS
        ]
    yy, xx = np.mgrid[:height, :width]

    info = {s: {} for s in used}
    for s in used:
        info[s]["septum"] = None
        if not myo[..., s].any():  # e.g. an empty slice in another frame
            info[s]["centre"] = (np.nan, np.nan)
            continue
        filled = ndi.binary_fill_holes(myo[..., s])
        cy, cx = info[s]["centre"] = ndi.center_of_mass(filled)
        near_myo = ndi.distance_transform_edt(~myo[..., s]) <= contact_px
        touch = (seg_f[..., s] == 3) & near_myo
        if touch.sum() >= min_contact:
            y, x = np.nonzero(touch)
            angles = np.degrees(np.arctan2(-(y - cy), x - cx))
            info[s]["septum"] = circ_mean(angles)

    found = [info[s]["septum"] for s in used if info[s]["septum"] is not None]
    # no RV anywhere: assume the usual septum on the left of the image
    fallback = circ_mean(found) if found else 180.0
    for s in used:
        if info[s]["septum"] is not None:
            info[s]["source"] = "RV contact"
        elif reference is not None and s in reference:
            info[s]["source"] = "from ED"
            info[s]["septum"] = reference[s]["septum"]
        else:
            info[s]["source"] = "borrowed" if found else "assumed"
            info[s]["septum"] = fallback

    label = np.zeros((height, width, n_slices), int)
    for s in cap:
        label[..., s][myo[..., s]] = 17
        info[s]["group"] = "apex cap"
    for slices, (name, n_seg, offset) in zip(groups, GROUPS):
        for s in slices:
            info[s]["group"] = name
            if not myo[..., s].any():
                continue
            cy, cx = info[s]["centre"]
            ang = np.degrees(np.arctan2(-(yy - cy), xx - cx))
            idx = sector_index(ang, info[s]["septum"], sense, n_seg)
            label[..., s][myo[..., s]] = (offset + idx + 1)[myo[..., s]]
    return label, info


@accelerated(np.uint8)
def wall_geometry(seg_f, label, info, spacing, half_window=5):
    """Wall thickness and endocardial radius (mm) of each of the 17 segments.

    Along rays from the LV centre: the thickness is the radial extent of
    the myocardium, the endocardial radius its inner end. Segments without
    myocardium are NaN. Returns (thickness (17,), endocardial radius (17,)).
    """
    thick = {i: [] for i in range(1, 18)}
    endo = {i: [] for i in range(1, 18)}
    for s, inf in info.items():
        y, x = np.nonzero(seg_f[..., s] == 1)
        cy, cx = inf["centre"]
        r = np.hypot(y - cy, x - cx)
        a = np.degrees(np.arctan2(-(y - cy), x - cx))
        for a0 in np.arange(-180, 180, 3.0):
            sel = np.abs((a - a0 + 180) % 360 - 180) <= half_window
            if sel.any():
                k = np.bincount(label[y[sel], x[sel], s]).argmax()
                if k:
                    thick[k].append((r[sel].max() - r[sel].min() + 1) * spacing)
                    endo[k].append(r[sel].min() * spacing)

    def mean(samples):
        return np.array(
            [np.mean(samples[i]) if samples[i] else np.nan for i in range(1, 18)]
        )

    return mean(thick), mean(endo)


def wall_thickness(seg_f, label, info, spacing, half_window=5):
    """Mean wall thickness (mm) of each of the 17 segments (NaN if none)."""
    return wall_geometry(seg_f, label, info, spacing, half_window)[0]


def to_sax_classes(seg_zyx, myo_ids, lv_ids, rv_ids):
    """Layer array (z, y, x) -> (H, W, S) with 1 myo, 2 LV cavity, 3 RV."""
    seg = np.asarray(seg_zyx).transpose(1, 2, 0)
    out = np.zeros(seg.shape, np.uint8)
    out[np.isin(seg, rv_ids)] = 3
    out[np.isin(seg, lv_ids)] = 2
    out[np.isin(seg, myo_ids)] = 1
    return out


def compute_aha17(
    seg_zyx, spacing, myo_ids, lv_ids, rv_ids, reference=None, slice_mm=None
):
    """AHA 17-segment analysis of a (z, y, x) SAX segmentation.

    `spacing` is the in-plane pixel size in mm. `reference` is the result
    for another frame of the same series (end-diastole for end-systole): it
    fixes the slice order and the slice grouping. Returns None if there
    are too few slices with myocardium, else a dict with
    ``label`` (H, W, S) and ``seg`` (H, W, S) in apex -> base order,
    ``info``, ``thickness`` (17,; the apex cap, segment 17, is NaN) and ``flip`` (True if the slices of the
    input were reversed to put the apex first), ``endo`` (17,) the mean
    endocardial radius in mm and ``length_mm`` the LV length (slices from
    the apex to the base times `slice_mm`; None without `slice_mm`).
    """
    seg_f = to_sax_classes(seg_zyx, myo_ids, lv_ids, rv_ids)
    myo_area = (seg_f == 1).sum((0, 1))
    if (myo_area > 0).sum() < MIN_SLICES and reference is None:
        return None
    if myo_area.sum() == 0:
        return None
    flip = reference["flip"] if reference else not apex_first(seg_f)
    if flip:
        seg_f = seg_f[..., ::-1]
    label, info = aha17_labels(
        seg_f, reference=reference["info"] if reference else None
    )
    if len(info) < MIN_SLICES:
        return None
    thickness, endo = wall_geometry(seg_f, label, info, spacing)
    # the apex cap is a few voxels thick and is not reported (as in clinical
    # CMR software): no value, so it is left out of the plots and the facts
    thickness[16] = endo[16] = np.nan
    return {
        "seg": seg_f,
        "label": label,
        "info": info,
        "thickness": thickness,
        "endo": endo,
        "flip": flip,
        "length_mm": len(info) * slice_mm if slice_mm else None,
    }


def wall_thickening(ed, es):
    """Systolic wall thickening (%) per segment: (ES - ED) / ED * 100.

    NaN where either frame has no thickness for the segment.
    """
    ed_t, es_t = np.asarray(ed["thickness"]), np.asarray(es["thickness"])
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ed_t > 0, (es_t - ed_t) / ed_t * 100.0, np.nan)


def wall_motion(ed, es):
    """Inward motion (mm) of the endocardium per segment: ED - ES radius.

    NaN where either frame has no myocardium in the segment.
    """
    return np.asarray(ed["endo"], float) - np.asarray(es["endo"], float)


# 1-based segment numbers of the walls
SEPTAL = (2, 3, 8, 9, 14)
LATERAL = (5, 6, 11, 12, 16)
LEVELS = {"basal": range(1, 7), "mid": range(7, 13), "apical": range(13, 17)}


def _label(i):
    return f"segment {i} ({SEGMENT_NAMES[i - 1]})"


def _mean(values, segments):
    picked = [values[i - 1] for i in segments if np.isfinite(values[i - 1])]
    return float(np.mean(picked)) if picked else np.nan


def key_facts(ed, es=None, thickening=None):
    """Exact facts about the measurements, computed here, not by the LLM.

    A small language model picks "the largest value" unreliably, so the
    extremes and the regional means are worked out in code.
    """
    lines = []
    phases = [("ED", ed["thickness"])] if es is not None else [
        ("", ed["thickness"])
    ]
    if es is not None:
        phases.append(("ES", es["thickness"]))
    for name, values in phases:
        values = np.asarray(values, float)
        if not np.isfinite(values).any():
            continue
        tag = f" at {name}" if name else ""
        hi, lo = np.nanargmax(values) + 1, np.nanargmin(values) + 1
        lines.append(
            f"Thickest wall{tag}: {_label(hi)}, {_fmt(values[hi - 1])} mm."
        )
        lines.append(
            f"Thinnest wall{tag}: {_label(lo)}, {_fmt(values[lo - 1])} mm."
        )
        lines.append(
            f"Mean thickness{tag}: septal segments {_fmt(_mean(values, SEPTAL))} mm,"
            f" lateral segments {_fmt(_mean(values, LATERAL))} mm; "
            + ", ".join(
                f"{level} {_fmt(_mean(values, segs))} mm"
                for level, segs in LEVELS.items()
            )
            + "."
        )
    if thickening is not None and np.isfinite(thickening).any():
        thickening = np.asarray(thickening, float)
        order = [i for i in np.argsort(thickening) if np.isfinite(thickening[i])]
        lines.append(
            "Lowest systolic thickening: "
            + "; ".join(
                f"{_label(i + 1)} {_fmt(thickening[i], '%', 0)}" for i in order[:3]
            )
            + "."
        )
        lines.append(
            "Highest systolic thickening: "
            + "; ".join(
                f"{_label(i + 1)} {_fmt(thickening[i], '%', 0)}"
                for i in order[::-1][:3]
            )
            + "."
        )
        lines.append(
            f"Mean systolic thickening: septal {_fmt(_mean(thickening, SEPTAL), '%', 0)}, "
            f"lateral {_fmt(_mean(thickening, LATERAL), '%', 0)}."
        )
    return "\n".join(lines)


def measurement_table(ed, es=None, thickening=None):
    """Per-segment measurements as text (for the LLM and for logs).

    `ed` / `es` are results of `compute_aha17` (`es` and `thickening` only
    for a 4D series).
    """
    lines = [key_facts(ed, es, thickening), ""]
    for i, name in enumerate(SEGMENT_NAMES):
        if i == 16 and not np.isfinite(ed["thickness"][i]):
            continue  # the apex cap has no value
        text = f"Segment {i + 1} ({name}): "
        if es is None:
            text += f"wall thickness {_fmt(ed['thickness'][i])} mm"
        else:
            text += (
                f"wall thickness ED {_fmt(ed['thickness'][i])} mm, "
                f"ES {_fmt(es['thickness'][i])} mm, "
                f"systolic thickening {_fmt(thickening[i], '%', 0)}"
            )
        lines.append(text)
    return "\n".join(lines)


def _fmt(value, unit="", digits=1):
    return "n/a" if not np.isfinite(value) else f"{value:.{digits}f}{unit}"
