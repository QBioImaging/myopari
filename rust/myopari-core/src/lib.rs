//! Rust kernels of myopari. They reproduce the NumPy / SciPy / scikit-image
//! code in `myopari/processors`, which stays the reference and the fallback.
//!
//! Every function accepts arrays with any strides and releases the GIL.

pub mod diffusion;
pub mod intensity;
pub mod label;
pub mod n4;
pub mod postprocess;
pub mod resize;

use numpy::{IntoPyArray, PyArray3, PyReadonlyArray3, PyReadonlyArray4};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use label::Volume;

type Labels<'py> = PyReadonlyArray3<'py, u8>;

/// Run an in-place clean-up on a copy of `seg`.
fn clean<'py>(
    py: Python<'py>,
    seg: Labels<'py>,
    f: impl FnOnce(&mut Volume) + Send,
) -> Bound<'py, PyArray3<u8>> {
    let view = seg.as_array();
    py.detach(|| {
        let mut volume = Volume::from_xyz(view);
        if !volume.data.is_empty() {
            f(&mut volume);
        }
        volume.into_xyz()
    })
    .into_pyarray(py)
}

fn check(ok: bool, message: &'static str) -> PyResult<()> {
    if ok {
        Ok(())
    } else {
        Err(PyValueError::new_err(message))
    }
}

#[derive(FromPyObject)]
enum Image<'py> {
    F32(PyReadonlyArray3<'py, f32>),
    F64(PyReadonlyArray3<'py, f64>),
}

#[pymodule]
mod myopari_core {
    use super::*;

    #[pymodule_export]
    #[allow(non_upper_case_globals)]
    const __version__: &str = env!("CARGO_PKG_VERSION");

    #[pyfunction]
    fn anisodiff3<'py>(
        py: Python<'py>,
        stack: PyReadonlyArray3<'py, f32>,
        niter: usize,
        kappa: f32,
        gamma: f32,
        step: [f32; 3],
    ) -> Bound<'py, PyArray3<f32>> {
        let view = stack.as_array();
        py.detach(|| diffusion::anisodiff3(view, niter, kappa, gamma, step))
            .into_pyarray(py)
    }

    /// Log bias field that ITK's N4 filter finds in `image` inside `mask`.
    /// Arrays are (z, y, x); `spacing` and `origin` are (x, y, z).
    #[pyfunction]
    fn n4_log_bias_field<'py>(
        py: Python<'py>,
        image: PyReadonlyArray3<'py, f32>,
        mask: PyReadonlyArray3<'py, u8>,
        spacing: [f64; 3],
        origin: [f64; 3],
        max_iterations: Vec<usize>,
        work_units: usize,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let (view, mask) = (image.as_array(), mask.as_array());
        let (nz, ny, nx) = view.dim();
        check(view.dim() == mask.dim(), "image and mask differ in shape")?;
        check(
            nz >= 2 && ny >= 2 && nx >= 2,
            "every size must be at least 2",
        )?;
        check(spacing.iter().all(|&s| s > 0.0), "spacing must be positive")?;
        check(work_units > 0, "work_units must be positive")?;
        let grid = n4::Grid {
            size: [nx, ny, nz],
            spacing,
            origin,
        };
        let field = py.detach(|| {
            let image: Vec<f32> = view.iter().copied().collect();
            let mask: Vec<bool> = mask.iter().map(|&m| m == 1).collect();
            n4::log_bias_field(&image, &mask, &grid, &max_iterations, work_units)
        });
        Ok(ndarray::Array3::from_shape_vec((nz, ny, nx), field)
            .expect("one value per voxel")
            .into_pyarray(py))
    }

    #[pyfunction]
    fn clip_and_scale<'py>(
        py: Python<'py>,
        image: PyReadonlyArray3<'py, f32>,
        low_perc: f64,
        high_perc: f64,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let view = image.as_array();
        check(!view.is_empty(), "empty image")?;
        let valid = 0.0..=100.0;
        check(
            valid.contains(&low_perc) && valid.contains(&high_perc),
            "Percentiles must be in the range [0, 100]",
        )?;
        Ok(py
            .detach(|| intensity::clip_and_scale(view, low_perc, high_perc))
            .into_pyarray(py))
    }

    #[pyfunction]
    fn nonzero_bounds(py: Python<'_>, image: Image<'_>) -> PyResult<([usize; 3], [usize; 3])> {
        match &image {
            Image::F32(a) => {
                let view = a.as_array();
                py.detach(|| resize::nonzero_bounds(view))
            }
            Image::F64(a) => {
                let view = a.as_array();
                py.detach(|| resize::nonzero_bounds(view))
            }
        }
        .ok_or_else(|| PyValueError::new_err("the image has no non-zero voxel"))
    }

    #[pyfunction]
    fn resize_slices<'py>(
        py: Python<'py>,
        image: Image<'py>,
        new_dim: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        check(new_dim > 0, "new_dim must be positive")?;
        Ok(match &image {
            Image::F32(a) => {
                let view = a.as_array();
                check(!view.is_empty(), "empty image")?;
                py.detach(|| resize::resize_slices(view, new_dim))
                    .into_pyarray(py)
                    .into_any()
            }
            Image::F64(a) => {
                let view = a.as_array();
                check(!view.is_empty(), "empty image")?;
                py.detach(|| resize::resize_slices(view, new_dim))
                    .into_pyarray(py)
                    .into_any()
            }
        })
    }

    #[pyfunction]
    fn resize_argmax<'py>(
        py: Python<'py>,
        prob: PyReadonlyArray4<'py, f32>,
        dim: usize,
    ) -> PyResult<Bound<'py, PyArray3<i16>>> {
        let view = prob.as_array();
        check(dim > 0 && !view.is_empty(), "empty probabilities or output")?;
        Ok(py
            .detach(|| resize::resize_argmax(view, dim))
            .into_pyarray(py))
    }

    #[pyfunction]
    fn postprocess_multiclass_volume<'py>(
        py: Python<'py>,
        volume: Labels<'py>,
        min_size: i64,
        hole_area: i64,
    ) -> Bound<'py, PyArray3<u8>> {
        clean(py, volume, |v| {
            postprocess::postprocess_multiclass_volume(v, min_size, hole_area)
        })
    }

    #[pyfunction]
    fn keep_heart_components<'py>(
        py: Python<'py>,
        pred: Labels<'py>,
        lv_label: u8,
        myo_label: u8,
        scar_label: u8,
        max_gap: i64,
    ) -> Bound<'py, PyArray3<u8>> {
        clean(py, pred, |v| {
            postprocess::keep_heart_components(v, [lv_label, myo_label, scar_label], max_gap)
        })
    }

    #[pyfunction]
    fn remove_rv_junction_scar<'py>(
        py: Python<'py>,
        pred: Labels<'py>,
        myo_label: u8,
        scar_label: u8,
        rv_label: u8,
        max_dist: f64,
        min_fraction: f64,
    ) -> Bound<'py, PyArray3<u8>> {
        clean(py, pred, |v| {
            postprocess::remove_rv_junction_scar(
                v,
                myo_label,
                scar_label,
                rv_label,
                max_dist,
                min_fraction,
            )
        })
    }

    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn postprocess_scar_3d<'py>(
        py: Python<'py>,
        pred: Labels<'py>,
        lv_label: u8,
        myo_label: u8,
        scar_label: u8,
        min_ratio: f64,
        min_scar_voxels: i64,
        min_component_voxels: i64,
        dilation_iter: i64,
    ) -> Bound<'py, PyArray3<u8>> {
        let options = postprocess::ScarOptions {
            lv: lv_label,
            myo: myo_label,
            scar: scar_label,
            min_ratio,
            min_scar_voxels,
            min_component_voxels,
            dilation_iter,
        };
        clean(py, pred, |v| postprocess::postprocess_scar_3d(v, &options))
    }

    #[pyfunction]
    fn trim_unannotated_slices<'py>(
        py: Python<'py>,
        seg: Labels<'py>,
        min_coverage: f64,
        myo_labels: Vec<u8>,
    ) -> Bound<'py, PyArray3<u8>> {
        clean(py, seg, |v| {
            postprocess::trim_unannotated_slices(v, min_coverage, &myo_labels)
        })
    }

    #[pyfunction]
    fn remove_small_mvo<'py>(
        py: Python<'py>,
        seg: Labels<'py>,
        min_voxels: i64,
    ) -> Bound<'py, PyArray3<u8>> {
        clean(py, seg, |v| postprocess::remove_small_mvo(v, min_voxels))
    }
}
