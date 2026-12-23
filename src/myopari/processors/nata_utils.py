"""Pre/post-processing for the NATA-Net ONNX models (CMR-MULTI)."""

import numpy as np
import scipy.ndimage as ndi

from ._accel import accelerated
from .functions_utils import crop_resize_image

RESIZE_DIM = 256


@accelerated(np.float32)
def anisodiff3(stack, niter=1, kappa=50, gamma=0.015, step=(1.0, 1.0, 1.0)):
    """3D Perona-Malik anisotropic diffusion (conduction function 1)."""
    out = stack.astype(np.float32)
    for _ in range(niter):
        flux = []
        for axis in range(3):
            delta = np.zeros_like(out)
            index = [slice(None)] * 3
            index[axis] = slice(None, -1)
            delta[tuple(index)] = np.diff(out, axis=axis)
            g = np.exp(-((delta / kappa) ** 2.0)) / step[axis]
            f = g * delta
            update = f.copy()
            shifted = [slice(None)] * 3
            shifted[axis] = slice(1, None)
            previous = [slice(None)] * 3
            previous[axis] = slice(None, -1)
            update[tuple(shifted)] -= f[tuple(previous)]
            flux.append(update)
        out += gamma * sum(flux)
    return out


@accelerated(np.float32)
def _n4_log_bias_field(image, mask, spacing, origin, max_iterations, work_units):
    """ITK's N4 on (z, y, x) arrays: the log of the bias field found in `mask`.

    2D arrays are accepted too; they always run in ITK.

    ITK's result depends on its thread count. The Rust version takes it as
    `work_units`; ITK reads its own setting.
    """
    import SimpleITK as sitk

    itk_image = sitk.GetImageFromArray(image)
    itk_image.SetSpacing(spacing)
    itk_image.SetOrigin(origin)
    itk_mask = sitk.GetImageFromArray(mask)
    itk_mask.CopyInformation(itk_image)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(max_iterations)
    corrector.Execute(itk_image, itk_mask)
    return sitk.GetArrayFromImage(corrector.GetLogBiasFieldAsImage(itk_image))


@accelerated(np.float32)
def _shrink(image, factors):
    """Shrunk copy of `image`, with its spacing and origin in ITK (x, y, z) order.

    `factors` are in the axis order of the array, as for the two functions below.
    """
    import SimpleITK as sitk

    small = sitk.Shrink(sitk.GetImageFromArray(image), [int(f) for f in factors[::-1]])
    return sitk.GetArrayFromImage(small), small.GetSpacing(), small.GetOrigin()


@accelerated(np.float32)
def _otsu_mask(image, bins):
    """1 above the Otsu threshold of the image, else 0."""
    import SimpleITK as sitk

    return sitk.GetArrayFromImage(sitk.OtsuThreshold(sitk.GetImageFromArray(image), 0, 1, bins))


@accelerated(np.float32)
def _remove_bias(image, log_field, factors):
    """Divide `image` by the bias field, given as its log on the shrunk grid."""
    import SimpleITK as sitk

    itk = sitk.GetImageFromArray(image)
    log_bias = sitk.GetImageFromArray(log_field)
    log_bias.CopyInformation(sitk.Shrink(itk, [int(f) for f in factors[::-1]]))
    corrected = sitk.Divide(itk, sitk.Exp(sitk.Resample(log_bias, itk)))
    return sitk.GetArrayFromImage(corrected).astype(np.float32)


def n4_bias_correction_3d(volume, shrink_factor=2):
    """N4 bias-field correction; the field is estimated on a shrunk copy.

    A single slice (a 2D image) is corrected in 2D: the spline cannot be fitted
    along an axis with only one voxel.
    """
    import SimpleITK as sitk  # for its number of threads

    image = volume.astype(np.float32)
    factors = (shrink_factor, shrink_factor, 1)
    single = image.shape[2] == 1
    if single:  # (1, H, W): one plane for ITK
        image, factors = image[np.newaxis, :, :, 0], (1, shrink_factor, shrink_factor)
    shrunk, spacing, origin = _shrink(image, factors)
    # the Rust threshold is for finite values only
    otsu = _otsu_mask if np.isfinite(shrunk).all() else _otsu_mask.__wrapped__
    mask = otsu(shrunk, 200)

    if single:
        shrunk, mask, spacing, origin = shrunk[0], mask[0], spacing[:2], origin[:2]
    field = _n4_log_bias_field(
        shrunk,
        mask,
        spacing,
        origin,
        [50, 50, 30, 20],
        sitk.ProcessObject.GetGlobalDefaultNumberOfThreads(),
    )
    if single:
        field = field[np.newaxis]
    return _remove_bias(image, field, factors).reshape(volume.shape)


@accelerated(np.float32)
def _clip_and_scale(image, low_perc, high_perc):
    """Clip to two percentiles, then scale to [0, 1]."""
    low, high = np.percentile(image, [low_perc, high_perc])
    image = np.clip(image, low, high)
    return (image - image.min()) / (image.max() - image.min())


def normalize(volume):
    """Anisotropic diffusion, N4 bias correction, clip, scale to [0, 1].

    The same pipeline is used for CINE and LGE.
    """
    enhanced = anisodiff3(volume)
    enhanced = n4_bias_correction_3d(enhanced)
    return _clip_and_scale(enhanced, 0.5, 99.5)


def preprocess(volume):
    """Volume (x, y, z) -> dict(image=(z, 1, 256, 256), restore_info)."""
    resized, restore_info = crop_resize_image(normalize(volume.astype(np.float32)), RESIZE_DIM)
    images = resized.transpose(2, 0, 1)[:, np.newaxis].astype(np.float32)
    return {"image": images, "restore_info": restore_info}


def _drop_small_components(mask, max_size):
    """Remove connected components with at most `max_size` voxels."""
    labels, _ = ndi.label(mask)
    keep = np.bincount(labels.ravel()) > max_size
    keep[0] = False
    return keep[labels]


@accelerated(np.uint8)
def postprocess_multiclass_volume(volume, min_size=200, hole_area=100):
    """Per class: drop small components, then fill small holes."""
    out = np.zeros_like(volume)
    for class_value in (c for c in np.unique(volume) if c > 0):
        mask = _drop_small_components(volume == class_value, min_size)
        if not mask.any():
            continue
        if hole_area > 0:
            mask = ~_drop_small_components(~mask, hole_area)
        out[mask] = class_value
    return out


@accelerated(np.uint8)
def keep_heart_components(
    pred,
    lv_label=1,
    myo_label=2,
    scar_label=3,
    max_gap=12,
):
    """Drop labelled blobs that are not connected to the heart.

    The LGE model sometimes labels bright round organs (e.g. the left kidney)
    as LV / myocardium / scar. The heart is the 3D connected component of the
    labelled voxels holding most of the LV + myocardium + scar. Other
    components are kept only if they come within `max_gap` voxels in the slice
    plane of it (e.g. an RV that is not touching the myocardium).
    """
    foreground = pred > 0
    if not foreground.any():
        return pred
    components, count = ndi.label(foreground, structure=np.ones((3, 3, 3)))
    left = np.isin(pred, (lv_label, myo_label, scar_label))
    left_counts = np.bincount(components[left], minlength=count + 1)
    left_counts[0] = 0
    if left_counts.max() == 0:
        return pred
    main = components == left_counts.argmax()
    in_plane = np.zeros((3, 3, 3), bool)
    in_plane[:, :, 1] = ndi.generate_binary_structure(2, 1)
    near = ndi.binary_dilation(main, structure=in_plane, iterations=max_gap)
    keep = np.unique(components[near & foreground])
    keep = keep[keep > 0]
    out = np.where(np.isin(components, keep), pred, 0)
    return out.astype(pred.dtype)


@accelerated(np.uint8)
def remove_rv_junction_scar(
    pred,
    myo_label=2,
    scar_label=3,
    rv_label=4,
    max_dist=3,
    min_fraction=0.1,
):
    """Relabel as myocardium the scar that sits at the RV insertion points.

    Enhancement where the RV meets the LV (the anterior and inferior
    insertion points) is non-specific, and the model also labels the partial
    volume of bright blood there. A 3D scar component with at least
    `min_fraction` of its voxels within `max_dist` pixels (in the slice plane)
    of the RV is rejected; scar in the free LV wall is kept.
    """
    scar = pred == scar_label
    rv = pred == rv_label
    if not scar.any() or not rv.any():
        return pred
    near_rv = np.stack(
        [ndi.distance_transform_edt(~rv[..., z]) <= max_dist for z in range(pred.shape[2])],
        axis=-1,
    )
    components, count = ndi.label(scar, structure=np.ones((3, 3, 3)))
    out = pred.copy()
    for i in range(1, count + 1):
        component = components == i
        if near_rv[component].mean() >= min_fraction:
            out[component] = myo_label
    return out


@accelerated(np.uint8)
def postprocess_scar_3d(
    pred,
    lv_label=1,
    myo_label=2,
    scar_label=3,
    min_ratio=0.03,
    min_scar_voxels=50,
    min_component_voxels=5,
    dilation_iter=5,
):
    """Conservative LGE scar clean-up; rejected scar becomes myocardium.

    Scar must lie near the LV cavity or myocardium and be made of
    components of at least `min_component_voxels`. Each filter is skipped
    if it would remove more than half of the scar.
    """
    out = pred.copy()
    scar = out == scar_label
    scar_voxels = int(scar.sum())
    if scar_voxels == 0:
        return out

    myo_total = int(((out == myo_label) | scar).sum())
    if myo_total == 0 or scar_voxels < min_scar_voxels or scar_voxels / myo_total < min_ratio:
        out[scar] = myo_label
        return out

    near = ndi.binary_dilation(out == lv_label, iterations=dilation_iter) | ndi.binary_dilation(
        out == myo_label, iterations=dilation_iter
    )
    valid = scar & near
    if valid.sum() < 0.5 * scar_voxels:
        valid = scar

    components, count = ndi.label(valid, structure=ndi.generate_binary_structure(3, 2))
    sizes = np.bincount(components.ravel(), minlength=count + 1)
    keep = sizes >= min_component_voxels
    keep[0] = False
    cleaned = keep[components]
    if cleaned.sum() < 0.5 * scar_voxels:
        cleaned = scar

    out[scar] = myo_label
    out[cleaned] = scar_label
    return out


@accelerated(np.uint8)
def trim_unannotated_slices(seg, min_coverage=0.9, myo_labels=(2,)):
    """Zero every slice outside the longest run of slices whose LV is ringed by myocardium (largest LV area wins).

    `seg` is a (H, W, Z) mask in the model label convention (1 = LV, 2 = MYO, 3 = RV). A slice is kept when at least
    `min_coverage` of the 2 px rim around the LV is myocardium; this drops atrium / blood-pool slices beyond the
    ventricles that the model labels as LV. `myo_labels` lists every label that counts as myocardium (LGE scar and
    infarct labels are part of the wall).
    """
    valid = np.zeros(seg.shape[2], dtype=bool)
    lv_area = np.zeros(seg.shape[2])
    for z in range(seg.shape[2]):
        lv, myo = seg[..., z] == 1, np.isin(seg[..., z], myo_labels)
        lv_area[z] = lv.sum()
        if lv_area[z] == 0:
            continue
        rim = ndi.binary_dilation(lv, iterations=2) & ~lv
        valid[z] = (rim & myo).sum() / max(rim.sum(), 1) >= min_coverage
    runs, z = [], 0
    while z < len(valid):
        if not valid[z]:
            z += 1
            continue
        end = z
        while end + 1 < len(valid) and valid[end + 1]:
            end += 1
        runs.append((z, end, lv_area[z : end + 1].sum()))
        z = end + 1
    out = np.zeros_like(seg)
    if runs:
        start, end, _ = max(runs, key=lambda r: r[2])
        out[..., start : end + 1] = seg[..., start : end + 1]
    return out


def trim_sequence_to_ed_range(segs, myo_labels=(2,), **kwargs):
    """`trim_unannotated_slices` for a cardiac cycle: one slice range for every phase.

    Trimming each phase on its own drops the basal slices at end-systole (the LV ring
    opens at the valve plane) but keeps them at end-diastole, which shrinks ESV and
    inflates EF. The range is therefore found once on the ED phase (largest LV) and
    applied to all phases. `segs` is a list of (H, W, Z) masks; `kwargs` go to
    `trim_unannotated_slices`.
    """
    ed = int(np.argmax([(s == 1).sum() for s in segs]))
    kept = np.where(trim_unannotated_slices(segs[ed], myo_labels=myo_labels, **kwargs).any(axis=(0, 1)))[0]
    out = []
    for seg in segs:
        trimmed = np.zeros_like(seg)
        if kept.size:
            trimmed[..., kept[0] : kept[-1] + 1] = seg[..., kept[0] : kept[-1] + 1]
        out.append(trimmed)
    return out


def remove_small_infarction(seg, min_fraction=0.025):
    """Relabel infarction as myocardium if it is a tiny part of the wall.

    Infarction (3) + no-reflow (4) below `min_fraction` of the whole
    myocardium (2, 3, 4) is treated as noise.
    """
    myo = np.isin(seg, (2, 3, 4)).sum()
    infarction = np.isin(seg, (3, 4)).sum()
    if myo > 0 and infarction / myo < min_fraction:
        seg = seg.copy()
        seg[np.isin(seg, (3, 4))] = 2
    return seg


@accelerated(np.uint8)
def remove_small_mvo(seg, min_voxels=20):
    """Relabel small 3D no-reflow components as infarction.

    No-reflow always lies inside the infarct.
    """
    labels, count = ndi.label(seg == 4)
    if count == 0:
        return seg
    sizes = np.bincount(labels.ravel())
    small = np.isin(labels, [i for i in range(1, count + 1) if sizes[i] < min_voxels])
    seg = seg.copy()
    seg[small] = 3
    return seg


def postprocess_infarct(seg):
    """EMIDEC-style post-processing of the restored LGE SAX_INFARCT mask."""
    seg = remove_small_infarction(seg)
    seg = remove_small_mvo(seg)
    return postprocess_multiclass_volume(seg, min_size=50, hole_area=0)
