"""Non-UI helpers that turn a segmentation into a text report."""

import json
import math
import os
import re

import numpy as np

from .processors.functions_utils import count_voxels

MYOCARDIUM_DENSITY = 1.05  # g/mL
DEFAULT_LABEL_GROUPS = {
    "right_ventricle": [1],
    "myocardium": [2],
    "left_ventricle": [3],
}
SUPPORTED_INFO_EXT = {".cfg", ".txt", ".md"}
LAB_NAME = "Quantitative Bio-Imaging Lab, CCMAR"
LAB_URL = "https://qbioimaging.github.io"
LOGO_PATH = os.path.join(
    os.path.dirname(__file__), "Resources", "qbi_logo.png"
)
# myopari logo shown in the GUI header (the PDF report keeps the lab logo)
MYOPARI_LOGO_PATH = os.path.join(
    os.path.dirname(__file__), "Resources", "myopari_logo.png"
)


def load_model_label_map():
    """Load Resources/model_label_map.json, or {} if missing or invalid."""
    config_path = os.path.join(
        os.path.dirname(__file__), "Resources", "model_label_map.json"
    )
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def get_label_groups(model_label_map, model_key):
    """Return {structure name: [label ids]} for a model."""
    entry = model_label_map.get(model_key, {})
    groups = entry.get("label_groups", {}) if isinstance(entry, dict) else {}
    if not isinstance(groups, dict) or not groups:
        return dict(DEFAULT_LABEL_GROUPS)

    return {
        str(name): [int(v) for v in ids]
        if isinstance(ids, list)
        else [int(ids)]
        for name, ids in groups.items()
    }


def get_voxel_spacing(image_layer, seg, fallback_layer=None):
    """Voxel spacing from the image header, else from the layer scale."""
    metadata = getattr(image_layer, "metadata", None)
    header = None
    if isinstance(metadata, dict):
        for key in ("header", "nifti_header", "image_header"):
            header = metadata.get(key)
            if header is not None:
                break

    if header is not None and hasattr(header, "get_zooms"):
        try:
            return _pad(tuple(float(v) for v in header.get_zooms()), seg.ndim)
        except Exception:
            pass

    scale_source = image_layer if fallback_layer is None else fallback_layer
    scale_values = getattr(scale_source, "scale", None)
    if scale_values is None:
        scale_values = ()
    scale = tuple(float(v) for v in scale_values)
    return _pad(scale, seg.ndim)


def _pad(values, ndim):
    """Pad with 1.0 or truncate so that len(values) == ndim."""
    return (values + (1.0,) * (ndim - len(values)))[:ndim]


def _volume_ml(mask_source, label_ids, voxel_spacing):
    voxels = count_voxels(mask_source, label_ids)
    return float(np.prod(voxel_spacing) * voxels / 1000.0)


def compute_4d_summary(seg, voxel_spacing, label_groups):
    """ED/ES volumes, EF and myocardial mass for a time series.

    The ED/ES frames are taken from the left-ventricle volume curve and
    applied to every structure, so RV EF and myocardial mass refer to the
    same cardiac phases.
    """
    frames = seg[np.newaxis] if seg.ndim == 3 else seg
    lv_label_ids = label_groups.get("left_ventricle")
    if frames.ndim < 4 or not lv_label_ids:
        return {}

    lv_volumes = [_volume_ml(f, lv_label_ids, voxel_spacing) for f in frames]
    if not any(lv_volumes):
        return {}

    ed_index = int(np.argmax(lv_volumes))
    es_index = int(np.argmin(lv_volumes))
    print(f"Identified ED index: {ed_index}, ES index: {es_index} (from LV).")

    summary = {}
    for name, ids in label_groups.items():
        volumes = [_volume_ml(f, ids, voxel_spacing) for f in frames]
        ed, es = volumes[ed_index], volumes[es_index]
        stats = {
            "ED": round(ed, 2),
            "ES": round(es, 2),
            "ED_index": ed_index,
            "ES_index": es_index,
            "volumes_ml": [round(v, 2) for v in volumes],
        }
        if name in {"left_ventricle", "right_ventricle"}:
            stats["EF"] = round((ed - es) / ed * 100.0, 2) if ed > 0 else 0.0
        elif name == "myocardium":
            stats["mass_ED"] = round(ed * MYOCARDIUM_DENSITY, 2)
            stats["mass_ES"] = round(es * MYOCARDIUM_DENSITY, 2)
        summary[name] = stats
    return summary


def read_external_files(paths, log):
    """Report lines for the patient info files; progress goes to `log`."""
    if not paths:
        log("No external patient info files selected.")
        return ["", "No external patient info files were selected."]

    lines = ["", "External patient information:"]
    for path in paths:
        log(f"Reading external file: {path}")
        name = os.path.basename(path)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read().strip() or "<empty file>"
        except Exception as exc:
            msg = f"Failed to read {path}: {exc}"
            lines.append(msg)
            log(msg)
            continue
        lines += ["", f"--- File: {name} ---", content]
        log(f"Loaded {name}")
        log(content[:240] + ("..." if len(content) > 240 else ""))
    return lines


def _fraction_lines(volumes, myocardium_volume):
    lines = []
    for key, text in (
        ("infarction", "infarcted"),
        ("no_reflow", "with no-reflow"),
        ("scar", "with scar"),
    ):
        if key in volumes:
            ratio = round(volumes[key] / myocardium_volume * 100, 2)
            lines.append(f"Fraction of myocardium {text}: {ratio}%")
    return lines


def _summary_lines(summary):
    lines = []
    for name in ["right_ventricle", "myocardium", "left_ventricle"]:
        stats = summary.get(name)
        if stats is None:
            continue
        line = f"  {name}: ED={stats['ED']} mL, ES={stats['ES']} mL"
        if "EF" in stats:
            line += f", EF={stats['EF']}%"
        lines.append(line)
    return lines


def _phase_lines(summary):
    myo = summary.get("myocardium", {})
    lines = [
        f"Myocardium ED volume: {myo.get('ED', 0.0)} mL",
        f"Myocardium ES volume: {myo.get('ES', 0.0)} mL",
        f"Myocardium ED mass: {myo.get('mass_ED', 0.0)} g",
        f"Myocardium ES mass: {myo.get('mass_ES', 0.0)} g",
    ]
    for key, title in (
        ("right_ventricle", "Right ventricle"),
        ("left_ventricle", "Left ventricle"),
    ):
        stats = summary.get(key, {})
        lines += [
            f"{title} ED volume: {stats.get('ED', 0.0)} mL",
            f"{title} ES volume: {stats.get('ES', 0.0)} mL",
            f"{title} EF: {stats.get('EF', 0.0)} %",
        ]
    return lines


def build_report(
    seg,
    voxel_spacing,
    label_groups,
    image_name,
    image_shape,
    seg_layer_name,
    myo_only,
    external_files,
    log,
    read_info=True,
):
    """Build the report content.

    Returns a dict with the plain `text`, the 4D `summary` (or None), the
    per-structure `volumes` (mL) and the patient `info_lines` (left out when
    `read_info` is False, for a part of a combined report).
    """
    is_4d = isinstance(seg, np.ndarray) and seg.ndim == 4
    summary = None
    if is_4d:
        summary = compute_4d_summary(seg, voxel_spacing, label_groups)
        volumes = {name: stats["ED"] for name, stats in summary.items()}
    else:
        volumes = {
            name: round(
                _volume_ml(seg, ids, voxel_spacing),
                2,
            )
            for name, ids in label_groups.items()
        }

    lines = [
        "=== Myopari Segmentation Report ===",
        f"Input image: {image_name}",
        f"Segmentation layer: {seg_layer_name}",
        f"Image shape: {image_shape}",
        f"Segmentation shape: {tuple(seg.shape)}",
    ]
    if myo_only:
        lines.append("Myocardium only: True")
    lines.append("")
    if is_4d:
        lines += [
            "Abbreviations: ED = end-diastole; ES = end-systole; "
            "EF = ejection fraction.",
            "",
        ]

    lines.append("Segmentation information (volume in mL):")
    if is_4d and summary:
        lines += _summary_lines(summary)
    elif volumes:
        lines += [f"  {name}: {vol} mL" for name, vol in volumes.items()]
    else:
        lines.append("No non-background segmentation classes found.")

    myocardium_volume = volumes.get("myocardium", 0.0)
    if myocardium_volume > 0:
        lines += _fraction_lines(volumes, myocardium_volume)
    if not is_4d:
        mass = round(myocardium_volume * MYOCARDIUM_DENSITY, 2)
        lines.append(f"Myocardium mass: {mass} g")
    elif summary:
        lines += _phase_lines(summary)

    info_lines = read_external_files(external_files, log) if read_info else []
    lines += info_lines
    return {
        "text": "\n".join(lines),
        "summary": summary,
        "volumes": volumes,
        "info_lines": info_lines,
    }


# Segmentations that make one study: the CINE gives the function (volumes, EF,
# mass, wall motion), the LGE the scar. Both are short-axis.
STUDY_KIND = {
    "NATA_NET_CINE_SAX": "cine",
    "NATA_NET_LGE_SAX": "lge",
    "NATA_NET_LGE_SAX_INFARCT": "lge",
}
LGE_NOTE = (
    "The LGE is a single cardiac phase: its volumes are not end-diastolic "
    "volumes and are not used for the ejection fraction. Use it for the "
    "scar only; ventricular volumes and function are in the CINE section."
)


def study_pair(model_key, latest, available):
    """The CINE and LGE segmentations of a study, or None for a single one.

    `model_key` is the model of the segmentation being reported, `latest`
    {kind: entry} the most recent segmentation of each kind (an entry holds
    the layer names) and `available(entry)` tells if its layers are still
    in the viewer. Returns (cine entry, lge entry) when the segmentation
    being reported has a partner of the other kind, else None.
    """
    kind = STUDY_KIND.get(model_key)
    other = {"cine": "lge", "lge": "cine"}.get(kind)
    partner = latest.get(other)
    own = latest.get(kind)
    if other is None or partner is None or own is None:
        return None
    if not (available(own) and available(partner)):
        return None
    return (own, partner) if kind == "cine" else (partner, own)


def combine_results(cine, lge, info_lines):
    """One result from the reports of a CINE and an LGE segmentation.

    The CINE report (volumes, EF, mass) comes first and drives the report;
    the LGE part is added after it. `info_lines` is the patient information,
    written once.
    """
    marker = "=== Myopari Segmentation Report ===\n"
    lge_text = lge["text"].replace(marker, "", 1)
    lines = [
        cine["text"],
        "",
        "=== Late gadolinium enhancement (LGE) segmentation ===",
        LGE_NOTE,
        lge_text,
    ]
    lines += info_lines
    return {
        "text": "\n".join(lines),
        "summary": cine["summary"],
        "volumes": cine["volumes"],
        "info_lines": info_lines,
        "lge": {"volumes": lge["volumes"]},
    }


def pretty_name(name):
    """'left_ventricle' -> 'Left ventricle'."""
    return name.replace("_", " ").capitalize()


def label_names(label_groups):
    """{label id: name}; an id takes the name of the smallest group with it.

    Groups may overlap (infarction is part of the myocardium), so the most
    specific group gives the name of a label.
    """
    names, sizes = {}, {}
    for name, ids in label_groups.items():
        for label in ids:
            if label not in names or len(ids) < sizes[label]:
                names[label], sizes[label] = name, len(ids)
    return dict(sorted(names.items()))


_NUMBER = r"([0-9]+(?:[.,][0-9]+)?)"


def _find_number(text, label):
    match = re.search(label + r"[^:=\n]*[:=]\s*" + _NUMBER, text, re.I)
    return float(match.group(1).replace(",", ".")) if match else None


def parse_patient_metrics(text):
    """Height (cm), weight (kg) and heart rate (bpm) found in the text of
    the patient information files, e.g. "patient's Height: 169.0".

    Returns a dict with the keys that were found and are plausible, plus
    ``bsa`` (m2, Mosteller) when the height and the weight are known.
    """
    metrics = {}
    height = _find_number(text, r"height")
    if height is not None and height <= 3:  # given in metres
        height *= 100
    weight = _find_number(text, r"weight")
    heart_rate = _find_number(text, r"(?:heart\s*rate|\bHR\b)")
    for key, value, low, high in (
        ("height_cm", height, 50, 250),
        ("weight_kg", weight, 10, 300),
        ("heart_rate", heart_rate, 20, 250),
    ):
        if value is not None and low <= value <= high:
            metrics[key] = value
    if "height_cm" in metrics and "weight_kg" in metrics:
        metrics["bsa"] = round(
            math.sqrt(metrics["height_cm"] * metrics["weight_kg"] / 3600), 3
        )
    return metrics


def _row(name, value, unit, patient, digits=1):
    """(name, value text, value / height, value / BSA) of a measurement.

    The indexed columns are empty without height and weight."""
    text = f"{value:.{digits}f} {unit}" if unit else f"{value}"
    if "bsa" not in patient:
        return (name, text)
    height_m = patient["height_cm"] / 100
    return (
        name,
        text,
        f"{value / height_m:.1f} {unit}/m",
        f"{value / patient['bsa']:.1f} {unit}/m\u00b2",
    )


def _chamber_rows(prefix, name, volumes, summary, patient):
    """EDV/ESV/SV/EF (and CO/CI with a heart rate) of a chamber of a
    series, else its volume."""
    if summary and name in summary:
        stats = summary[name]
        stroke = stats["ED"] - stats["ES"]
        rows = [
            _row(f"{prefix} EDV", stats["ED"], "mL", patient),
            _row(f"{prefix} ESV", stats["ES"], "mL", patient),
            _row(f"{prefix} SV", stroke, "mL", patient),
        ]
        if "EF" in stats:
            rows.append((f"{prefix} EF", f"{stats['EF']:.0f} %"))
        if "heart_rate" in patient:
            output = stroke * patient["heart_rate"] / 1000
            rows.append((f"{prefix} CO", f"{output:.1f} L/min"))
            if "bsa" in patient:
                rows.append(
                    (f"{prefix} CI", f"{output / patient['bsa']:.1f} L/min/m\u00b2")
                )
        return rows
    if name in volumes:
        return [_row(f"{prefix} volume", volumes[name], "mL", patient)]
    return []


def result_sections(
    volumes, summary, patient=None, peak_wall_mm=None, lge=None
):
    """The results as sections of rows, like a CMR report.

    A row is (name, value) or (name, value, value / height, value / BSA).
    `patient` is the result of `parse_patient_metrics` (height, weight and
    heart rate enable the indexed values, CO and CI); `peak_wall_mm` the
    largest segment wall thickness. Returns [{"title", "rows"}]: the left
    ventricle (volumes, ejection fraction, myocardial mass, scar), the
    right ventricle and the other structures. Empty sections are left out.
    `lge` ({"volumes"}) adds the late gadolinium enhancement section of the
    LGE segmentation of the same study.
    """
    patient = patient or {}
    lv_name = "left_ventricle" if "left_ventricle" in volumes else "cavity"
    rows = _chamber_rows("LV", lv_name, volumes, summary, patient)
    myocardium = volumes.get("myocardium", 0.0)
    if summary and "myocardium" in summary:
        stats = summary["myocardium"]
        # as CMR software: the mass is the mean of the ED and ES masses
        mean_mass = (stats["mass_ED"] + stats["mass_ES"]) / 2
        rows += [
            _row("LV Mass", mean_mass, "g", patient, 0),
            _row("LV EDM", stats["mass_ED"], "g", patient, 0),
            _row("LV ESM", stats["mass_ES"], "g", patient, 0),
        ]
    elif "myocardium" in volumes:
        rows.append(
            _row("LV mass", myocardium * MYOCARDIUM_DENSITY, "g", patient)
        )
    if "heart_rate" in patient and summary:
        rows.append(("Heart rate", f"{patient['heart_rate']:.0f} bpm"))
    if peak_wall_mm is not None:
        rows.append(("Global peak wall thickness", f"{peak_wall_mm:.0f} mm"))
    phase = " (ED)" if summary else ""
    for key, text in (
        ("scar", "Scar"),
        ("infarction", "Infarction"),
        ("no_reflow", "No-reflow"),
    ):
        if key not in volumes:
            continue
        rows.append((f"{text} volume{phase}", f"{volumes[key]} mL"))
        if myocardium > 0:
            ratio = round(volumes[key] / myocardium * 100, 2)
            rows.append((f"{text} fraction of myocardium{phase}", f"{ratio} %"))

    known = {lv_name, "myocardium", "right_ventricle", "scar", "infarction", "no_reflow"}
    other = []
    for name in volumes:
        if name in known:
            continue
        if summary and name in summary:
            other += [
                (f"{pretty_name(name)} ED volume", f"{summary[name]['ED']} mL"),
                (f"{pretty_name(name)} ES volume", f"{summary[name]['ES']} mL"),
            ]
        else:
            other.append((f"{pretty_name(name)} volume", f"{volumes[name]} mL"))

    sections = [
        {"title": "Left ventricle (LV)", "rows": rows},
        {
            "title": "Right ventricle (RV)",
            "rows": _chamber_rows(
                "RV", "right_ventricle", volumes, summary, patient
            ),
        },
        {"title": "Other structures", "rows": other},
    ]
    if lge:
        sections.append(
            {
                "title": "Late gadolinium enhancement (LGE, single phase)",
                "rows": lge_rows(lge["volumes"]),
            }
        )
    return [s for s in sections if s["rows"]]


def lge_rows(volumes):
    """Rows of the LGE section: the volumes of that phase and the scar."""
    lv_name = "left_ventricle" if "left_ventricle" in volumes else "cavity"
    myocardium = volumes.get("myocardium", 0.0)
    rows = []
    if lv_name in volumes:
        rows.append(("LV cavity volume", f"{volumes[lv_name]:.1f} mL"))
    if myocardium:
        rows.append(("Myocardium volume", f"{myocardium:.1f} mL"))
        rows.append(("Myocardial mass", f"{myocardium * MYOCARDIUM_DENSITY:.0f} g"))
    for key, text in (
        ("scar", "Scar"),
        ("infarction", "Infarction"),
        ("no_reflow", "No-reflow"),
    ):
        if key not in volumes:
            continue
        rows.append((f"{text} volume", f"{volumes[key]:.1f} mL"))
        if myocardium > 0:
            ratio = volumes[key] / myocardium * 100
            rows.append((f"{text} fraction of myocardium", f"{ratio:.1f} %"))
    return rows


_UNITS = (("height", "cm"), ("weight", "kg"), ("heart rate", "bpm"))


def clinical_rows(info_lines, patient=None):
    """(label, value) rows for the clinical information of the PDF.

    Every "key: value" line of the patient information files is a row,
    followed by the BMI and BSA when the height and weight are known.
    """
    patient = patient or {}
    rows = []
    for line in "\n".join(info_lines).splitlines():  # items hold whole files
        line = line.replace("\ufffd", "").strip()
        if line.startswith("---") or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = re.sub(r"^patient'?s\s+", "", key, flags=re.I)
        if not key or not value or len(key) > 40 or len(value) > 80:
            continue
        key = key[0].upper() + key[1:]
        for word, unit in _UNITS:
            if key.lower() == word:
                key += f" ({unit})"
        rows.append((key, value))
    if "bsa" in patient:
        bmi = patient["weight_kg"] / (patient["height_cm"] / 100) ** 2
        rows.append(("BMI (kg/m\u00b2)", f"{bmi:.0f}"))
        rows.append(("BSA (m\u00b2)", f"{patient['bsa']:.2f} (Mosteller)"))
    return rows
