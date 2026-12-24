"""Segment a CINE short-axis series with and without myopari-core and compare.

usage: python e2e_compare.py series_4d.nii.gz

MYOPARI_DEVICE picks the edge device (RASBERRY_PI or JETSON_NANO).
Exits with 1 when the two runs differ.
"""

import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np


def run(image_path, out_path):
    import SimpleITK as sitk

    from myopari import _report
    from myopari.processors import SEGProcessor, _accel, aha
    from myopari.processors import temporal_smoothing as ts

    img = sitk.ReadImage(image_path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (t, z, y, x)
    sx, sy, sz, _ = img.GetSpacing()
    module = SEGProcessor.SEG_module()
    module.model_name = SEGProcessor.SegModel.NATA_NET_CINE_SAX.value
    module.edge_device = SEGProcessor.EdgeDevice[os.environ["MYOPARI_DEVICE"]].value

    start = time.perf_counter()
    segs = module.segment_sequence([a.transpose(2, 1, 0) for a in arr])
    seg = np.stack([s.transpose(2, 1, 0) for s in segs])
    out = {"raw mask": seg}
    seg = ts.temporal_smooth(seg, [int(v) for v in np.unique(seg) if v > 0])
    out["smoothed mask"] = seg
    groups = _report.get_label_groups(_report.load_model_label_map(), "NATA_NET_CINE_SAX")
    summary = _report.compute_4d_summary(seg, (sz, sy, sx), groups)
    out["volumes"] = summary
    first = next(iter(summary.values()))
    myo, lv, rv = groups["myocardium"], groups["left_ventricle"], groups["right_ventricle"]
    ed = aha.compute_aha17(seg[first["ED_index"]], (sx + sy) / 2, myo, lv, rv, slice_mm=sz)
    es = aha.compute_aha17(seg[first["ES_index"]], (sx + sy) / 2, myo, lv, rv, reference=ed)
    out["seconds"] = time.perf_counter() - start
    for name, phase in (("ED", ed), ("ES", es)):
        for key in ("label", "thickness", "endo"):
            out[f"AHA {name} {key}"] = phase[key]
    out["table"] = aha.measurement_table(ed, es, aha.wall_thickening(ed, es))
    out["rust"] = _accel.core is not None
    with open(out_path, "wb") as f:
        pickle.dump(out, f)


def main(image_path):
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for no_rust in ("", "1"):
            path = os.path.join(tmp, f"run{no_rust}.pkl")
            env = dict(os.environ, MYOPARI_NO_RUST=no_rust)
            subprocess.run([sys.executable, __file__, image_path, path], env=env, check=True)
            with open(path, "rb") as f:
                results.append(pickle.load(f))
    rust, python = results
    assert rust.pop("rust") and not python.pop("rust")

    print(f"segmentation and measurements: with Rust {rust.pop('seconds'):.0f} s, "
          f"without {python.pop('seconds'):.0f} s")
    for key, value in python["volumes"].items():
        if "EF" in value:
            print(f"EF {key}: Rust {rust['volumes'][key]['EF']:.2f}, Python {value['EF']:.2f}")

    different = []
    for key, expected in python.items():
        got = rust[key]
        if isinstance(expected, np.ndarray) and "thickness" not in key and "endo" not in key:
            count = int((got != expected).sum())
            print(f"{key}: {count} of {expected.size} voxels differ")
            same = count == 0
        elif isinstance(expected, np.ndarray):
            # mm; NaN marks a segment without myocardium
            same = bool(np.allclose(got, expected, rtol=0, atol=1e-9, equal_nan=True))
            print(f"{key}: {'same' if same else 'differs'}")
        else:
            same = repr(got) == repr(expected)
            print(f"{key}: {'same' if same else 'differs'}")
        if not same:
            different.append(key)
    print("DIFFERENT: " + ", ".join(different) if different else "IDENTICAL")
    return 1 if different else 0


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run(*sys.argv[1:])
    else:
        sys.exit(main(sys.argv[1]))
