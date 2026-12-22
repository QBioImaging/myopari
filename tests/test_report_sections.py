from myopari import _report


def titles(sections):
    return [s["title"] for s in sections]


def test_series_gives_lv_and_rv_tables_like_a_cmr_report():
    summary = {
        "left_ventricle": {"ED": 100.0, "ES": 40.0, "EF": 60.0},
        "myocardium": {"ED": 90.0, "ES": 88.0, "mass_ED": 95.0, "mass_ES": 92.0},
        "right_ventricle": {"ED": 120.0, "ES": 60.0, "EF": 50.0},
    }
    volumes = {k: v["ED"] for k, v in summary.items()}
    sections = _report.result_sections(volumes, summary)
    assert titles(sections) == ["Left ventricle (LV)", "Right ventricle (RV)"]
    lv = {r[0]: r[1] for r in sections[0]["rows"]}
    assert lv["LV EDV"] == "100.0 mL" and lv["LV SV"] == "60.0 mL"
    assert lv["LV EF"] == "60 %" and lv["LV EDM"] == "95 g"
    assert {r[0]: r[1] for r in sections[1]["rows"]}["RV SV"] == "60.0 mL"


def test_single_volume_and_other_structures():
    volumes = {
        "left_ventricle": 100.0,
        "myocardium": 80.0,
        "scar": 8.0,
        "left_atrium": 50.0,
    }
    sections = _report.result_sections(volumes, None)
    assert titles(sections) == ["Left ventricle (LV)", "Other structures"]
    lv = {r[0]: r[1] for r in sections[0]["rows"]}
    assert lv["LV volume"] == "100.0 mL" and lv["LV mass"] == "84.0 g"
    assert lv["Scar fraction of myocardium"] == "10.0 %"
    assert sections[1]["rows"] == [("Left atrium volume", "50.0 mL")]


def test_no_structure_gives_no_section():
    assert _report.result_sections({}, None) == []


SERIES = {
    "left_ventricle": {"ED": 187.0, "ES": 73.0, "EF": 61.0},
    "myocardium": {"ED": 90.0, "ES": 88.0, "mass_ED": 226.0, "mass_ES": 208.0},
}


def test_patient_metrics_from_an_info_file():
    text = "ED: 1\nES: 14\npatient's Height: 169.0\npatient's Weight: 79.0\nHR: 71"
    metrics = _report.parse_patient_metrics(text)
    assert metrics["height_cm"] == 169.0 and metrics["weight_kg"] == 79.0
    assert metrics["heart_rate"] == 71.0
    assert abs(metrics["bsa"] - 1.9258) < 1e-3  # Mosteller
    assert _report.parse_patient_metrics("Height: 1.7\nWeight: 70")["height_cm"] == 170.0
    assert _report.parse_patient_metrics("Sex: F\nAge: 62") == {}
    assert "weight_kg" not in _report.parse_patient_metrics("Weight: 4000")


def test_indexed_values_cardiac_output_and_mean_mass():
    patient = {"height_cm": 160.0, "weight_kg": 80.0, "heart_rate": 70.0}
    patient["bsa"] = 1.886  # sqrt(160 * 80 / 3600) = 1.8856
    volumes = {"left_ventricle": 187.0, "myocardium": 90.0}
    rows = {
        r[0]: r
        for r in _report.result_sections(volumes, SERIES, patient)[0]["rows"]
    }
    assert rows["LV EDV"][1:] == ("187.0 mL", "116.9 mL/m", "99.2 mL/m\u00b2")
    assert rows["LV SV"][1] == "114.0 mL"
    assert rows["LV CO"][1] == "8.0 L/min"  # 114 mL * 70 bpm
    assert rows["LV CI"][1] == "4.2 L/min/m\u00b2"
    assert rows["Heart rate"][1] == "70 bpm"
    assert rows["LV Mass"][1] == "217 g"  # mean of 226 and 208


def test_without_patient_values_nothing_is_indexed_or_invented():
    volumes = {"left_ventricle": 187.0, "myocardium": 90.0}
    rows = _report.result_sections(volumes, SERIES)[0]["rows"]
    assert all(len(r) == 2 for r in rows)
    assert not {"LV CO", "LV CI", "Heart rate"} & {r[0] for r in rows}
    peak = _report.result_sections(volumes, SERIES, peak_wall_mm=18.4)
    assert ("Global peak wall thickness", "18 mm") in peak[0]["rows"]


def test_clinical_rows_from_info_files():
    lines = [
        "",
        "External patient information:",
        "--- File: Info.cfg ---",
        # a whole file is one item of info_lines
        "ED: 1\nGroup: DCM\npatient's Height: 169.0\n"
        "patient's Weight: 79.0\nfree text without a colon",
    ]
    patient = _report.parse_patient_metrics("\n".join(lines))
    rows = _report.clinical_rows(lines, patient)
    assert rows[:4] == [
        ("ED", "1"),
        ("Group", "DCM"),
        ("Height (cm)", "169.0"),
        ("Weight (kg)", "79.0"),
    ]
    assert rows[-2:] == [
        ("BMI (kg/m\u00b2)", "28"),
        ("BSA (m\u00b2)", "1.93 (Mosteller)"),
    ]
    assert _report.clinical_rows([], {}) == []


# ---- a CINE and an LGE segmentation of one study give one report
def _entry(name):
    return {"seg": f"seg_{name}", "image": name, "model_key": ""}


def test_study_pair_needs_a_cine_and_an_lge_still_in_the_viewer():
    cine, lge = _entry("cine"), _entry("lge")
    latest = {"cine": cine, "lge": lge}
    everything = lambda e: True  # noqa: E731
    for key in ("NATA_NET_CINE_SAX", "NATA_NET_LGE_SAX"):
        # the CINE always comes first, whichever one is being reported
        assert _report.study_pair(key, latest, everything) == (cine, lge)
    assert _report.study_pair("NATA_NET_LGE_SAX_INFARCT", latest, everything) == (cine, lge)
    assert _report.study_pair("NATA_NET_CINE_SAX", {"cine": cine}, everything) is None
    assert _report.study_pair("NATA_NET_LGE_SAX", {"lge": lge}, everything) is None
    # a layer closed in napari: report the segmentation alone
    gone = lambda e: e is not lge  # noqa: E731
    assert _report.study_pair("NATA_NET_CINE_SAX", latest, gone) is None
    # other views are never combined
    assert _report.study_pair("NATA_NET_CINE_4CH", latest, everything) is None
    assert _report.study_pair("", latest, everything) is None


def test_combined_result_keeps_cine_numbers_and_adds_the_lge_part():
    cine = {
        "text": "=== Myopari Segmentation Report ===\nCINE text",
        "summary": SERIES,
        "volumes": {"left_ventricle": 187.0, "myocardium": 90.0},
    }
    lge = {
        "text": "=== Myopari Segmentation Report ===\nLGE text",
        "summary": None,
        "volumes": {"left_ventricle": 70.0, "myocardium": 80.0, "scar": 8.0},
    }
    info = ["", "External patient information:"]
    result = _report.combine_results(cine, lge, info)
    text = result["text"]
    assert text.index("CINE text") < text.index("Late gadolinium enhancement")
    assert text.index("LGE text") < text.index("External patient information")
    assert text.count("=== Myopari Segmentation Report ===") == 1
    assert "single cardiac phase" in text
    assert result["summary"] is SERIES and result["volumes"] == cine["volumes"]
    assert result["info_lines"] == info and result["lge"]["volumes"] == lge["volumes"]


def test_lge_section_follows_the_cine_sections_without_mixing_volumes():
    cine_volumes = {"left_ventricle": 187.0, "myocardium": 90.0}
    lge = {"volumes": {"left_ventricle": 70.0, "myocardium": 80.0, "scar": 8.0}}
    sections = _report.result_sections(cine_volumes, SERIES, lge=lge)
    assert titles(sections)[-1].startswith("Late gadolinium enhancement")
    cine_rows = {r[0] for s in sections[:-1] for r in s["rows"]}
    assert not any("Scar" in name for name in cine_rows)  # scar only from the LGE
    rows = {r[0]: r[1] for r in sections[-1]["rows"]}
    assert rows["Scar volume"] == "8.0 mL"
    assert rows["Scar fraction of myocardium"] == "10.0 %"  # of the LGE myocardium
    assert rows["LV cavity volume"] == "70.0 mL"
    assert "LV EDV" not in rows


def test_no_scar_is_reported_as_zero():
    rows = dict(_report.lge_rows({"left_ventricle": 60.0, "myocardium": 70.0, "scar": 0.0}))
    assert rows["Scar volume"] == "0.0 mL"
    assert rows["Scar fraction of myocardium"] == "0.0 %"

