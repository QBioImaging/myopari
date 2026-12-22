"""Per-slice intensity normalisation of an ABC SAX LGE (PSIR real) volume.

Some ABC LGE stacks have a different gain on each slice (e.g. sample1: slice
median 94 -> 248 and 99th percentile 1113 -> 2650 across the stack). The NATA-Net
LGE SAX model normalises the whole volume at once, so the brightest slices set
the scale and the others look different from the CMR-MULTI LGE it was trained
on. Each slice is mapped linearly so that its median and 99th percentile equal
the median over slices of those two values. Geometry is unchanged.

Usage:
    python scripts/preprocess_abc_lge.py data/ABC_nii/SAX_LGE_sample1.nii.gz
    -> data/ABC_nii/SAX_LGE_sample1_prep.nii.gz
"""

import argparse

import nibabel as nib
import numpy as np


def slice_normalize(volume):
    n = volume.shape[2]
    q = np.array([np.percentile(volume[..., z], [50, 99]) for z in range(n)])
    target = np.median(q, axis=0)
    out = np.empty_like(volume)
    for z in range(n):
        gain = (target[1] - target[0]) / (q[z, 1] - q[z, 0])
        out[..., z] = (volume[..., z] - q[z, 0]) * gain + target[0]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    a = ap.parse_args()
    img = nib.load(a.path)
    out = slice_normalize(np.asarray(img.dataobj).astype(np.float32))
    dst = a.path.replace(".nii.gz", "_prep.nii.gz")
    res = nib.Nifti1Image(out.astype(np.float32), img.affine, img.header)
    res.set_data_dtype(np.float32)
    nib.save(res, dst)
    print(f"wrote {dst} {out.shape}")
