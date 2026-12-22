"""Convert the ABC Enhanced-MR multiframe DICOMs to NIfTI (.nii.gz).

Output layout (array axes are x=column, y=row, z=slice, t=phase, like the
CMR-MULTI / ACDC NIfTIs the NATA-Net models were trained on):

    SAX_CINE_<id>_4D.nii.gz   (H, W, n_slices, n_phases)   float32
    SAX_LGE_<id>_4D.nii.gz    (H, W, n_slices, 3)           float32
                              volume 0 = magnitude (IR), 1 = PSIR real, 2 = magnitude (2nd)
    SAX_LGE_<id>.nii.gz       (H, W, n_slices)              PSIR real image, the LGE
                              contrast of CMR-MULTI (signed, mid-grey background)
    SAX_LGE_<id>_cinelike.nii.gz   (H, W, n_slices)         LGE re-mapped to CINE-like
                              contrast, to segment with the NATA-Net CINE SAX model
                              (see ``cine_like``)
    2CH_CINE_<id>.nii.gz / 4CH_CINE_<id>.nii.gz   (H, W, n_phases)   long-axis cine,
                              phases on the 3rd axis as in CMR-MULTI

Usage:
    python scripts/convert_abc_dicom.py data/ABC_data data/ABC_nii

Requires pydicom and nibabel (not in requirements.txt: data-prep only).
"""

import argparse
import os
import re

import nibabel as nib
import numpy as np
import pydicom


# ----------------------------------------------------------------- reading
def _frame_values(ds):
    """Frames as float32 with the per-frame rescale slope/intercept applied."""
    raw = ds.pixel_array.astype(np.float32)
    if raw.ndim == 2:
        raw = raw[None]
    out = np.empty_like(raw)
    for i, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        pv = fg.PixelValueTransformationSequence[0]
        out[i] = raw[i] * float(pv.RescaleSlope) + float(pv.RescaleIntercept)
    return out


def read_multiframe(path):
    """Return dict(frames, stack_pos, group, time, geometry) for one DICOM.

    ``stack_pos`` is the In-Stack Position Number (slice), ``group`` the
    image-type group of the LGE file (magnitude / real / ...) and ``time`` the
    trigger-delay index (cine phase).
    """
    ds = pydicom.dcmread(path)
    frames = _frame_values(ds)
    labels = [d.DimensionDescriptionLabel for d in ds.DimensionIndexSequence]
    idx = np.array(
        [list(fg.FrameContentSequence[0].DimensionIndexValues)
         for fg in ds.PerFrameFunctionalGroupsSequence]
    )
    pos = np.array(
        [[float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient]
         for fg in ds.PerFrameFunctionalGroupsSequence]
    )
    fg0 = ds.PerFrameFunctionalGroupsSequence[0]
    orient = np.array(
        [float(v) for v in fg0.PlaneOrientationSequence[0].ImageOrientationPatient]
    )
    pm = fg0.PixelMeasuresSequence[0]
    return dict(
        ds=ds,
        frames=frames,
        labels=labels,
        idx=idx,
        pos=pos,
        orient=orient,
        spacing=[float(v) for v in pm.PixelSpacing],  # (row, col)
        thickness=float(pm.SliceThickness),
        between=float(pm.get("SpacingBetweenSlices", pm.SliceThickness)),
    )


def affine_ras(orient, pos0, pos1, spacing, step_len):
    """NIfTI (RAS+) affine for array axes (col, row, slice) from DICOM geometry."""
    r = orient[:3]  # direction of increasing column index
    c = orient[3:]  # direction of increasing row index
    if pos1 is None:
        k = np.cross(r, c) * step_len
    else:
        k = pos1 - pos0
    lps = np.eye(4)
    lps[:3, 0] = r * spacing[1]
    lps[:3, 1] = c * spacing[0]
    lps[:3, 2] = k
    lps[:3, 3] = pos0
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])  # LPS -> RAS
    return flip @ lps


def stack_to_array(info, select):
    """Frames (selected by boolean mask) -> (C, R, S, T) array and affine.

    Frames are ordered by slice (In-Stack Position) then by the remaining
    dimension index (phase or image-type group).
    """
    idx, frames, pos = info["idx"][select], info["frames"][select], info["pos"][select]
    n_rows, n_cols = frames.shape[1:]
    slice_idx = idx[:, 1]
    other = idx[:, 2:] if idx.shape[1] > 2 else np.zeros((len(idx), 1), int)
    # rank every distinct combination of the non-slice indices -> t
    keys = [tuple(o) for o in other]
    uniq = sorted(set(keys))
    t_of = {k: i for i, k in enumerate(uniq)}
    slices = sorted(set(slice_idx))
    out = np.zeros((n_cols, n_rows, len(slices), len(uniq)), np.float32)
    slice_pos = {}
    for f, s, k in zip(frames, slice_idx, keys):
        out[:, :, slices.index(s), t_of[k]] = f.T
    for p, s in zip(pos, slice_idx):
        slice_pos[s] = p
    p0 = slice_pos[slices[0]]
    p1 = slice_pos[slices[1]] if len(slices) > 1 else None
    aff = affine_ras(info["orient"], p0, p1, info["spacing"], info["between"])
    return out, aff, uniq


# --------------------------------------------------- LGE -> CINE-like contrast
def cine_like(lge_mag, cine_ref):
    """Re-map the LGE inversion-recovery magnitude image to CINE contrast.

    The NATA-Net CINE SAX model never saw LGE contrast (nulled myocardium, very
    different intensity distribution), so the LGE volume is histogram-matched
    to a CINE volume (bright blood, grey myocardium). The magnitude IR image is
    used: it segments best with the CINE model. Checked on the ABC sample with
    the NATA LGE model output as pseudo-reference (mean Dice of LV/MYO/RV on
    mid-ventricular slices): histogram-matched magnitude 0.74, PSIR real 0.70,
    2nd magnitude (no nulling) 0.28 even after matching, where it labels the
    whole blood pool and liver as LV.

    lge_mag: (H, W, S) magnitude volume; cine_ref: any CINE volume (3D).
    """
    from skimage.exposure import match_histograms

    lo, hi = np.percentile(lge_mag, [0.5, 99.5])
    return match_histograms(np.clip(lge_mag, lo, hi), cine_ref).astype(np.float32)


# ------------------------------------------------------------------ writing
def save(arr, aff, path):
    img = nib.Nifti1Image(arr.astype(np.float32), aff)
    img.header.set_xyzt_units("mm", "sec")
    img.set_qform(aff, 1)
    img.set_sform(aff, 1)
    nib.save(img, path)
    print(f"wrote {path} {arr.shape} zooms={np.round(img.header.get_zooms(), 2)}"
          f" orient={''.join(nib.aff2axcodes(aff))}")


def convert_folder(src, dst, cine_ref_path=None):
    os.makedirs(dst, exist_ok=True)
    names = sorted(
        n for n in os.listdir(src)
        if re.match(r"(SAX_CINE|SAX_LGE|2CH_CINE|4CH_CINE)_.+\.dcm$", n)
    )
    cine_ref = None
    if cine_ref_path:
        cine_ref = np.asarray(nib.load(cine_ref_path).dataobj)
        cine_ref = cine_ref[..., 0] if cine_ref.ndim == 4 else cine_ref
    # SAX_CINE sorts before SAX_LGE, so the CINE ED volume exists by then
    for name in names:
        kind, sample = re.match(r"(SAX_CINE|SAX_LGE|2CH_CINE|4CH_CINE)_(.+)\.dcm", name).groups()
        info = read_multiframe(os.path.join(src, name))
        arr, aff, uniq = stack_to_array(info, np.ones(len(info["idx"]), bool))
        base = os.path.join(dst, f"{kind}_{sample}")
        if kind == "SAX_CINE":
            save(arr, aff, base + "_4D.nii.gz")
            if cine_ref is None:
                cine_ref = arr[..., 0]  # ED (first phase), histogram reference
        elif kind in ("2CH_CINE", "4CH_CINE"):
            aff = aff.copy()
            aff[:3, 2] /= np.linalg.norm(aff[:3, 2])  # 3rd axis is time, not space
            save(arr[:, :, 0, :], aff, base + ".nii.gz")
        else:  # SAX_LGE
            # index keys sort as (mag, scan0) (mag, scan2) (real) -> mag, real, mag2
            assert uniq == [(0, 0), (0, 2), (4, 0)], uniq
            arr = arr[..., [0, 2, 1]]
            save(arr, aff, base + "_4D.nii.gz")
            save(arr[..., 1], aff, base + ".nii.gz")  # PSIR real = LGE of CMR-MULTI
            if cine_ref is None:
                print("no CINE reference (pass --cine-ref); skipping *_cinelike")
            else:
                save(cine_like(arr[..., 0], cine_ref), aff, base + "_cinelike.nii.gz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--cine-ref", help="CINE NIfTI used as histogram reference "
                    "for the LGE (default: the SAX CINE found in src)")
    a = ap.parse_args()
    convert_folder(a.src, a.dst, a.cine_ref)
