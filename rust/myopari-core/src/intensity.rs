//! Percentile clipping and scaling.

use ndarray::{Array3, ArrayView3};
use rayon::prelude::*;

/// `np.percentile(values, perc)` (linear method); reorders `values`.
fn percentile(values: &mut [f32], perc: f64) -> f64 {
    let last = values.len() - 1;
    let position = last as f64 * (perc / 100.0);
    let index = (position.floor() as usize).min(last);
    let t = position - index as f64;
    let (_, &mut a, above) = values.select_nth_unstable_by(index, f32::total_cmp);
    let b = above.iter().copied().reduce(f32::min).unwrap_or(a);
    let diff = (b - a) as f64;
    if t >= 0.5 {
        b as f64 - diff * (1.0 - t)
    } else {
        a as f64 + diff * t
    }
}

/// Clip to the two percentiles, then scale to [0, 1]. The volume is not empty.
pub fn clip_and_scale(image: ArrayView3<f32>, low_perc: f64, high_perc: f64) -> Array3<f64> {
    let image = image.as_standard_layout();
    let src = image.as_slice().expect("standard layout");
    let mut out = vec![f64::NAN; src.len()];
    // like NumPy, one NaN makes the percentiles, hence the result, NaN
    if !src.iter().any(|v| v.is_nan()) {
        let mut work = src.to_vec();
        let low = percentile(&mut work, low_perc);
        let high = percentile(&mut work, high_perc);
        let clip = |v: f32| (v as f64).max(low).min(high);
        // Each percentile lies between two voxel values, so the clipped image
        // reaches both of them: they are its minimum and maximum.
        const CHUNK: usize = 1 << 15;
        out.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(out, src)| {
                for (o, &v) in out.iter_mut().zip(src) {
                    *o = (clip(v) - low) / (high - low);
                }
            });
    }
    Array3::from_shape_vec(image.dim(), out).expect("same length")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_is_linear() {
        let v = [4f32, 1.0, 3.0, 2.0, 5.0];
        assert_eq!(percentile(&mut v.clone(), 0.0), 1.0);
        assert_eq!(percentile(&mut v.clone(), 100.0), 5.0);
        assert!((percentile(&mut v.clone(), 30.0) - 2.2).abs() < 1e-12);
        assert!((percentile(&mut v.clone(), 40.0) - 2.6).abs() < 1e-12);
    }
}
