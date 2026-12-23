//! Outlier frames of a 4D segmentation, as `processors/temporal_smoothing.py`.

use ndarray::{ArrayView4, Axis};
use rayon::prelude::*;

use crate::numeric::mean;

/// Median of a periodic curve over `window` frames (made odd).
fn smooth(volumes: &[f64], window: usize) -> Vec<f64> {
    let n = volumes.len();
    if n < 3 {
        return volumes.to_vec();
    }
    let k = window.min(n) | 1;
    let pad = k / 2;
    let mut values = vec![0.0; k];
    (0..n)
        .map(|i| {
            for (j, v) in values.iter_mut().enumerate() {
                *v = volumes[(i + n + j - pad) % n];
            }
            values.sort_by(f64::total_cmp);
            values[pad]
        })
        .collect()
}

/// Frames in which the volume of one of the `labels` is an outlier.
/// `seg` is (T, X, Y, Z).
pub fn outlier_frames(
    seg: ArrayView4<u8>,
    labels: &[i64],
    window: usize,
    threshold: f64,
    min_rel_deviation: f64,
) -> Vec<bool> {
    let frames = seg.len_of(Axis(0));
    let histograms: Vec<[usize; 256]> = (0..frames)
        .into_par_iter()
        .map(|t| {
            let mut counts = [0usize; 256];
            seg.index_axis(Axis(0), t)
                .iter()
                .for_each(|&v| counts[v as usize] += 1);
            counts
        })
        .collect();

    let mut combined = vec![false; frames];
    for &label in labels {
        let volumes: Vec<f64> = histograms
            .iter()
            .map(|h| usize::try_from(label).map_or(0, |l| h.get(l).copied().unwrap_or(0)) as f64)
            .collect();
        let residual: Vec<f64> = volumes
            .iter()
            .zip(smooth(&volumes, window))
            .map(|(v, s)| v - s)
            .collect();
        let low = volumes.iter().copied().fold(f64::INFINITY, f64::min);
        let high = volumes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_abs = min_rel_deviation * (high - low);

        let mu = mean(&residual);
        let squared: Vec<f64> = residual.iter().map(|r| (r - mu) * (r - mu)).collect();
        let sd = mean(&squared).sqrt();
        if sd < 1e-8 {
            continue;
        }
        for (flag, r) in combined.iter_mut().zip(&residual) {
            *flag |= (r - mu).abs() / sd > threshold && r.abs() > min_abs;
        }
    }
    combined
}
