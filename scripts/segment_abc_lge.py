"""Segment an ABC SAX LGE with the NATA-Net LGE SAX model, on the full field of view.

Input is the PSIR *real* volume written by ``convert_abc_dicom.py``
(``SAX_LGE_<id>.nii.gz``): signed, grey background, bright blood, nulled myocardium.
This is the contrast of the CMR-MULTI LGE the model was trained on, so the volume is
fed as it is: on this sample every intensity change tested (percentile clipping,
gamma, denoising, background flattening, histogram matching to the training set,
using the magnitude image) scored lower than the unmodified PSIR real image.
There is no cropping and no slice trimming (trimming is SAX CINE only).

Labels: 1 LV, 2 myocardium, 3 scar, 4 RV. Writes ``*_seg.nii.gz`` (same grid and
affine as the input) and ``*_seg_overlay.png``.

Usage:
    python scripts/segment_abc_lge.py data/ABC_nii/SAX_LGE_sample2.nii.gz
"""

import argparse
import os
import sys

import matplotlib
import nibabel as nib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from myopari.processors.SEGProcessor import SEG_module, SegModel  # noqa: E402


def save_overlay(volume, seg, path):
    cmap = ListedColormap(
        [(0, 0, 0, 0), (1, 0, 0, 0.5), (0, 1, 0, 0.5), (1, 1, 0, 0.7), (0, 0.4, 1, 0.5)]
    )
    slices = [z for z in range(seg.shape[2]) if (seg[..., z] > 0).any()]
    # zoom the view on the labelled region only (the data are not modified)
    xs, ys = np.where((seg > 0).any(axis=2))
    pad = 25
    xl, xh = max(xs.min() - pad, 0), min(xs.max() + pad, seg.shape[0])
    yl, yh = max(ys.min() - pad, 0), min(ys.max() + pad, seg.shape[1])
    fig, axes = plt.subplots(2, len(slices), figsize=(2.6 * len(slices), 5.6), squeeze=False)
    for col, z in enumerate(slices):
        img = volume[xl:xh, yl:yh, z]
        axes[0, col].imshow(img, cmap="gray")
        axes[1, col].imshow(img, cmap="gray")
        axes[1, col].imshow(
            seg[xl:xh, yl:yh, z], cmap=cmap, vmin=0, vmax=4, interpolation="nearest"
        )
        axes[0, col].set_title(f"z{z}")
        for row in (0, 1):
            axes[row, col].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lge", help="PSIR real SAX LGE NIfTI (H, W, Z)")
    ap.add_argument("--cpu", action="store_true", help="run ONNX on the CPU")
    args = ap.parse_args()

    img = nib.load(args.lge)
    volume = np.asarray(img.dataobj).astype(np.float32)
    base = (
        args.lge[: -len(".nii.gz")]
        if args.lge.endswith(".nii.gz")
        else os.path.splitext(args.lge)[0]
    )

    model = SEG_module()
    model.model_name = SegModel.NATA_NET_LGE_SAX.value
    model.edge_device = 1 if args.cpu else 0
    seg = model.segment(np.ascontiguousarray(volume))

    seg_img = nib.Nifti1Image(seg, img.affine, dtype=np.uint8)
    seg_img.set_qform(img.affine, 1)
    seg_img.set_sform(img.affine, 1)
    nib.save(seg_img, base + "_seg.nii.gz")
    save_overlay(volume, seg, base + "_seg_overlay.png")

    vox_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    for label, name in ((1, "LV cavity"), (2, "myocardium"), (3, "scar"), (4, "RV cavity")):
        print(f"{name:11s} {(seg == label).sum() * vox_ml:7.1f} mL")
    print("LV px per slice:", [int((seg[..., z] == 1).sum()) for z in range(seg.shape[2])])
    print("wrote", base + "_seg.nii.gz,", base + "_seg_overlay.png")


if __name__ == "__main__":
    main()
