"""Reference data for the Rust kernels, recorded from the Python code.

    .venv/bin/python tools/make_golden.py            # record, then check
    .venv/bin/python tools/make_golden.py --check    # check only

Recording segments the ACDC and EMIDEC cases of ``data/`` with the NATA-Net
models, using the Python functions only, and saves the input and output of every
function that has a Rust version, plus the final masks, in ``data/golden/``.

The check replays the recorded calls with Rust, compares the results with the
limits of the plan, prints the timings, and compares the final masks (Dice,
volumes, EF). Inference runs on the CPU so that it is reproducible.
``RAYON_NUM_THREADS`` limits the number of Rust threads.
"""

import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from myopari.processors import _accel, functions_utils, nata_utils  # noqa: E402
from myopari.processors.SEGProcessor import EdgeDevice, SEG_module, SegModel  # noqa: E402

ACDC = ROOT / "data/ACDC2017_test"
EMIDEC = ROOT / "data/EMIDEC_test"
CASES = {
    "acdc_ed": (ACDC / "patient101_frame01.nii.gz", SegModel.NATA_NET_CINE_SAX),
    "acdc_es": (ACDC / "patient101_frame14.nii.gz", SegModel.NATA_NET_CINE_SAX),
    "emidec_infarct": (EMIDEC / "Case_P087.nii.gz", SegModel.NATA_NET_LGE_SAX_INFARCT),
    "emidec_scar": (EMIDEC / "Case_P087.nii.gz", SegModel.NATA_NET_LGE_SAX),
}
# Limits: anisodiff3, relative error 1e-5; other float results, absolute error
# 1e-5; label maps: the share of voxels that must be equal
MIN_EQUAL = {"_resize_argmax": 0.999}
REPEAT = 5


def accelerated_functions():
    for module in (functions_utils, nata_utils):
        for name, function in list(vars(module).items()):
            if hasattr(function, "__wrapped__") and function.__module__ == module.__name__:
                yield module, name, function


def segment(path, model):
    module = SEG_module()
    module.model_name = model.value
    module.edge_device = EdgeDevice.RASBERRY_PI.value  # CPU
    image = nib.load(path)
    volume = np.asarray(image.dataobj, dtype=np.float32)
    return module.segment(volume), float(np.prod(image.header.get_zooms()[:3])) / 1000


def record(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.npz"):
        old.unlink()
    functions = list(accelerated_functions())
    calls = []

    def recorder(name, python):
        signature = inspect.signature(python)

        def call(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            array, *options = bound.arguments.values()
            array = array.copy()
            out = python(*args, **kwargs)
            calls.append((name, array, options, out))
            return out

        return call

    for case, (path, model) in CASES.items():
        calls.clear()
        for module, name, function in functions:
            setattr(module, name, recorder(name, function.__wrapped__))
        try:
            mask, voxel_ml = segment(path, model)
            if model == SegModel.NATA_NET_CINE_SAX:  # not part of the pipeline
                nata_utils.trim_unannotated_slices(mask)
        finally:
            for module, name, function in functions:
                setattr(module, name, function)
        for i, (name, array, options, out) in enumerate(calls):
            extra = {f"array{n}": a for n, a in enumerate(options) if isinstance(a, np.ndarray)}
            np.savez_compressed(
                folder / f"{case}.{i:02d}.{name}.npz",
                input=array,
                options=json.dumps([None if isinstance(a, np.ndarray) else a for a in options]),
                output=np.asarray(out),
                **extra,
            )
        np.savez_compressed(folder / f"{case}.mask.npz", mask=mask, voxel_ml=voxel_ml)
        print(f"recorded {case}: {len(calls)} calls")


def fastest(function, *args):
    times = []
    for _ in range(REPEAT):
        start = time.perf_counter()
        out = function(*args)
        times.append(time.perf_counter() - start)
    return out, min(times) * 1000


def compare(name, got, expected):
    """(within the limit, description)"""
    got = np.asarray(got)
    if expected.dtype.kind == "f":
        error = np.abs(got - expected)
        if name == "anisodiff3":
            error = error / np.maximum(np.abs(expected), 1e-6)
        worst = float(error.max())
        return worst <= 1e-5, f"max error {worst:.1e}"
    equal = float((got == expected).mean())
    return equal >= MIN_EQUAL.get(name, 1.0), f"equal {equal:.4%}"


def check(folder, masks=True):
    functions = {name: function for _, name, function in accelerated_functions()}
    ok = True
    print(f"\n{'case':15}{'function':31}{'Python':>9}{'Rust':>9}{'gain':>7}  result")
    files = [f for f in sorted(folder.glob("*.npz")) if not f.name.endswith(".mask.npz")]
    for file in files:
        case, _, name, _ = file.name.split(".")
        data = np.load(file)
        options = [
            data[f"array{n}"] if f"array{n}" in data.files else value
            for n, value in enumerate(json.loads(str(data["options"])))
        ]
        array, expected = data["input"], data["output"]
        _, python_ms = fastest(functions[name].__wrapped__, array, *options)
        got, rust_ms = fastest(functions[name], array, *options)
        good, text = compare(name, got, expected)
        ok &= good
        print(
            f"{case:15}{name:31}{python_ms:7.2f}ms{rust_ms:7.2f}ms{python_ms / rust_ms:6.1f}x"
            f"  {'ok  ' if good else 'FAIL'} {text}"
        )

    if masks:
        ok &= check_masks(folder)
    print("\nPASSED" if ok else "\nFAILED")
    return ok


def check_masks(folder):
    ok = True
    print("\nFinal masks (whole pipeline with Rust, against the Python reference)")
    volumes = {}
    for case, (path, model) in CASES.items():
        data = np.load(folder / f"{case}.mask.npz")
        reference = data["mask"]
        mask, voxel_ml = segment(path, model)
        for label in np.union1d(np.unique(reference), np.unique(mask)):
            if label == 0:
                continue
            a, b = reference == label, mask == label
            dice = 2 * (a & b).sum() / (a.sum() + b.sum())
            ok &= bool(dice >= 0.999)
            print(
                f"{case:15}label {label}: Dice {dice:.6f}, volume "
                f"{a.sum() * voxel_ml:.3f} -> {b.sum() * voxel_ml:.3f} ml"
            )
        volumes[case] = ((reference == 1).sum(), (mask == 1).sum())
    ed, es = volumes["acdc_ed"], volumes["acdc_es"]
    python_ef, rust_ef = (100 * (1 - es[i] / ed[i]) for i in (0, 1))
    ok &= abs(python_ef - rust_ef) < 0.1
    print(f"EF {python_ef:.3f} % -> {rust_ef:.3f} %")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="do not record again")
    parser.add_argument(
        "--kernels-only",
        action="store_true",
        help="check and time the functions, without the models",
    )
    parser.add_argument("--folder", type=Path, default=ROOT / "data/golden")
    args = parser.parse_args()
    if not args.check:
        record(args.folder)
    if _accel.core is None:
        sys.exit("myopari_core is not installed (or MYOPARI_NO_RUST is set): nothing to check")
    if not list(args.folder.glob("*.mask.npz")):
        sys.exit(f"No reference in {args.folder}: run without --check first")
    print("Rust threads:", os.environ.get("RAYON_NUM_THREADS", f"all ({os.cpu_count()})"))
    sys.exit(not check(args.folder, not args.kernels_only))


if __name__ == "__main__":
    main()
