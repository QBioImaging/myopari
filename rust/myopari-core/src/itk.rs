//! The three ITK steps around N4, ported from ITK 5.4 to give the same numbers:
//! shrink, Otsu threshold, and division by the resampled bias field.
//!
//! Derived from `itkShrinkImageFilter`, `itkResampleImageFilter`,
//! `itkLinearInterpolateImageFunction`, `itkImageToHistogramFilter`,
//! `itkHistogram` and `itkOtsuMultipleThresholdsCalculator`
//! (Copyright NumFOCUS, Apache License 2.0).
//!
//! Arrays are in NumPy order, so their last axis is ITK's x. The input image
//! has spacing 1 and origin 0, as `SimpleITK.GetImageFromArray` gives it.

use ndarray::{Array3, ArrayView3};
use rayon::prelude::*;

/// Size and origin of one axis of an image shrunk by `factor`; the centres of
/// the two images coincide.
fn shrunk_axis(size: usize, factor: usize) -> (usize, f64) {
    let out = (size / factor).max(1);
    let origin = (size - 1) as f64 / 2.0 - factor as f64 * ((out - 1) as f64 / 2.0);
    (out, origin)
}

/// Shrunk copy, its origin and spacing, both in NumPy axis order.
pub fn shrink(image: ArrayView3<f32>, factors: [usize; 3]) -> (Array3<f32>, [f64; 3]) {
    let shape = [image.dim().0, image.dim().1, image.dim().2];
    let axes: [(usize, f64); 3] = std::array::from_fn(|a| shrunk_axis(shape[a], factors[a]));
    // the input pixel of the first output pixel
    let offset = axes.map(|(_, origin)| (origin + 0.5).floor().max(0.0) as usize);
    let small = Array3::from_shape_fn((axes[0].0, axes[1].0, axes[2].0), |(i, j, k)| {
        image[[
            i * factors[0] + offset[0],
            j * factors[1] + offset[1],
            k * factors[2] + offset[2],
        ]]
    });
    (small, axes.map(|(_, origin)| origin))
}

/// `itk::Math::FloatAlmostEqual` for doubles.
fn almost_equal(a: f64, b: f64, max_ulps: i64) -> bool {
    if (a - b).abs() <= 0.1 * f64::EPSILON {
        return true;
    }
    a.is_sign_negative() == b.is_sign_negative()
        && (a.to_bits() as i64 - b.to_bits() as i64).abs() <= max_ulps
}

/// Threshold of `SimpleITK.OtsuThreshold` for finite values; `bins` >= 2.
pub fn otsu_threshold(values: &[f32], bins: usize) -> f32 {
    let lower = values.iter().fold(f64::INFINITY, |m, &v| m.min(v as f64));
    let mut upper = values
        .iter()
        .fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
    // the upper bound is moved up by a margin, to include the largest value
    let margin = (upper - lower) / bins as f64 / 100.0;
    if f64::MAX - upper > margin {
        upper += margin;
    }

    // ITK computes the bin width in single precision
    let interval = (upper as f32 - lower as f32) / bins as f32;
    let low: Vec<f64> = (0..bins)
        .map(|j| lower + (j as f32 * interval) as f64)
        .collect();
    let high: Vec<f64> = (0..bins)
        .map(|j| {
            if j == bins - 1 {
                upper
            } else {
                lower + ((j as f32 + 1.0) * interval) as f64
            }
        })
        .collect();

    let last = bins - 1;
    let mut frequency = vec![0u64; bins];
    for &v in values {
        let v = v as f64;
        if v < low[0] {
            continue;
        }
        if v >= high[last] {
            if almost_equal(v, high[last], 4) {
                frequency[last] += 1;
            }
            continue;
        }
        let (mut begin, mut end) = (0isize, last as isize);
        let mut mid = (end + 1) / 2;
        loop {
            let m = mid as usize;
            if v < low[m] {
                end = mid - 1;
            } else if v > low[m] {
                if v < high[m] {
                    break;
                }
                begin = mid + 1;
            } else {
                break;
            }
            mid = begin + (end - begin) / 2;
        }
        frequency[mid as usize] += 1;
    }

    // the split with the largest variance between the two classes
    let centre: Vec<f64> = low.iter().zip(&high).map(|(a, b)| (a + b) / 2.0).collect();
    let total: u64 = frequency.iter().sum();
    let mut global_mean = 0.0;
    for (&c, &f) in centre.iter().zip(&frequency) {
        global_mean += c * f as f64;
    }
    global_mean /= total as f64;

    let mut count = [frequency[0], total - frequency[0]];
    let mut mean = [if count[0] > 0 { centre[0] } else { 0.0 }, 0.0];
    if count[1] > 0 {
        mean[1] = (global_mean * total as f64 - mean[0] * count[0] as f64) / count[1] as f64;
    }
    let variance = |count: [u64; 2], mean: [f64; 2]| {
        (count[0] as f64 * (mean[0] * mean[0]) + count[1] as f64 * (mean[1] * mean[1]))
            / total as f64
    };
    let mut best = (variance(count, mean), 0);
    for i in 1..bins - 1 {
        let (old_mean, old_count) = (mean[0], count[0]);
        count[0] += frequency[i];
        mean[0] = if count[0] > 0 {
            (old_mean * old_count as f64 + centre[i] * frequency[i] as f64) / count[0] as f64
        } else {
            0.0
        };
        count[1] = total - count[0];
        mean[1] = global_mean * total as f64 - mean[0] * count[0] as f64;
        mean[1] = if count[1] > 0 {
            mean[1] / count[1] as f64
        } else {
            0.0
        };
        let between = variance(count, mean);
        if between > best.0 && !almost_equal(best.0, between, 1) {
            best = (between, i);
        }
    }
    high[best.1] as f32
}

/// Base index and weight of the next one for linear interpolation at `c`.
fn neighbour(c: f64, size: usize) -> (usize, f64) {
    let base = (c.floor() as isize).max(0) as usize;
    let weight = c - base as f64;
    if weight <= 0.0 || base + 1 >= size {
        (base, 0.0)
    } else {
        (base, weight)
    }
}

/// `image / exp(log_field)`, with the field of the shrunk grid resampled
/// linearly onto the grid of the image; 0 outside of it. None if the field
/// does not have the shape of `shrink`.
pub fn remove_bias(
    image: ArrayView3<f32>,
    log_field: ArrayView3<f32>,
    factors: [usize; 3],
) -> Option<Array3<f32>> {
    let (n0, n1, n2) = image.dim();
    let axes: [(usize, f64); 3] = std::array::from_fn(|a| shrunk_axis([n0, n1, n2][a], factors[a]));
    let size = axes.map(|(out, _)| out);
    if size != [log_field.dim().0, log_field.dim().1, log_field.dim().2] {
        return None;
    }
    let step = factors.map(|f| 1.0 / f as f64);
    let at = |a: usize, i: f64| (i - axes[a].1) * step[a];
    let inside = |a: usize, c: f64| c >= -0.5 && c < (size[a] - 1) as f64 + 0.5;
    let lerp = |a: f64, b: f64, w: f64| a + (b - a) * w;

    // ITK walks each line along x between the positions of its two ends
    let start = at(2, 0.0);
    let along = at(2, n2 as f64) - start;

    let mut out = vec![0.0f32; n0 * n1 * n2];
    out.par_chunks_mut(n2)
        .enumerate()
        .for_each(|(line, values)| {
            let (i, j) = (line / n1, line % n1);
            let (c0, c1) = (at(0, i as f64), at(1, j as f64));
            for (k, value) in values.iter_mut().enumerate() {
                let c2 = start + (k as f64 / n2 as f64) * along;
                let field = if inside(0, c0) && inside(1, c1) && inside(2, c2) {
                    let (i0, w0) = neighbour(c0, size[0]);
                    let (j0, w1) = neighbour(c1, size[1]);
                    let (k0, w2) = neighbour(c2, size[2]);
                    let get = |a: usize, b: usize, c: usize| log_field[[a, b, c]] as f64;
                    let along_x = |a: usize, b: usize| {
                        if w2 > 0.0 {
                            lerp(get(a, b, k0), get(a, b, k0 + 1), w2)
                        } else {
                            get(a, b, k0)
                        }
                    };
                    let along_xy = |a: usize| {
                        if w1 > 0.0 {
                            lerp(along_x(a, j0), along_x(a, j0 + 1), w1)
                        } else {
                            along_x(a, j0)
                        }
                    };
                    let v = if w0 > 0.0 {
                        lerp(along_xy(i0), along_xy(i0 + 1), w0)
                    } else {
                        along_xy(i0)
                    };
                    v as f32
                } else {
                    0.0
                };
                let bias = (field as f64).exp() as f32;
                *value = if bias != 0.0 {
                    image[[i, j, k]] / bias
                } else {
                    f32::MAX
                };
            }
        });
    Some(Array3::from_shape_vec((n0, n1, n2), out).expect("one value per voxel"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrink_keeps_the_centre() {
        assert_eq!(shrunk_axis(10, 2), (5, 0.5));
        assert_eq!(shrunk_axis(11, 2), (5, 1.0));
        assert_eq!(shrunk_axis(1, 2), (1, 0.0));
    }

    #[test]
    fn otsu_splits_two_groups() {
        let values = [0.0f32, 1.0, 1.0, 9.0, 10.0, 10.0];
        let threshold = otsu_threshold(&values, 200);
        assert!((1.0..9.0).contains(&threshold));
        assert_eq!(otsu_threshold(&[3.0; 8], 200), 3.0);
    }
}
