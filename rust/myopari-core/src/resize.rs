//! Slice-wise equivalent of `skimage.transform.resize(order=1, anti_aliasing=True)`.
//!
//! Follows the arithmetic of `scipy.ndimage` (`gaussian_filter`, then `zoom`
//! with `grid_mode=True`): sums in f64, stored in the type of the input.

use ndarray::{Array3, ArrayView2, ArrayView3, ArrayView4, Axis};
use rayon::prelude::*;

pub trait Real: Copy + Default + PartialOrd + Send + Sync {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}
impl Real for f32 {
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}
impl Real for f64 {
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(v: f64) -> Self {
        v
    }
}

/// What lies outside of the image, with the names used by skimage.
#[derive(Clone, Copy)]
pub enum Edge {
    /// `reflect`: mirror about the centre of the edge pixel
    Reflect,
    /// `edge`: repeat the edge pixel
    Nearest,
}

impl Edge {
    fn index(self, i: isize, n: usize) -> usize {
        let last = n as isize - 1;
        match self {
            Edge::Nearest => i.clamp(0, last) as usize,
            Edge::Reflect if last == 0 => 0,
            Edge::Reflect => {
                let m = i.rem_euclid(2 * last);
                m.min(2 * last - m) as usize
            }
        }
    }

    fn coordinate(self, c: f64, n: usize) -> f64 {
        let last = (n - 1) as f64;
        match self {
            Edge::Nearest => c.clamp(0.0, last),
            Edge::Reflect if n == 1 => 0.0,
            // c is at most half an input pixel outside
            Edge::Reflect if c < 0.0 => -c,
            Edge::Reflect if c > last => 2.0 * last - c,
            Edge::Reflect => c,
        }
    }
}

/// Linear interpolation between pixels `i0` and `i1`.
struct Tap {
    i0: usize,
    i1: usize,
    w0: f64,
    w1: f64,
}

/// Resampling of one axis.
struct AxisPlan {
    taps: Vec<Tap>,
    /// Half of the symmetric Gaussian kernel, centre first; empty = no filter.
    kernel: Vec<f64>,
}

impl AxisPlan {
    fn new(n_in: usize, n_out: usize, edge: Edge) -> Self {
        let factor = n_in as f64 / n_out as f64;
        let taps = (0..n_out)
            .map(|k| {
                let c = edge.coordinate((k as f64 + 0.5) * factor - 0.5, n_in);
                let i0 = c.floor();
                let w1 = c - i0;
                let i0 = i0 as usize;
                Tap {
                    i0,
                    i1: (i0 + 1).min(n_in - 1),
                    w0: 1.0 - w1,
                    w1,
                }
            })
            .collect();
        let sigma = ((factor - 1.0) / 2.0).max(0.0);
        let mut kernel = Vec::new();
        if sigma > 1e-15 {
            let radius = (4.0 * sigma + 0.5) as usize;
            kernel.extend((0..=radius).map(|x| (-0.5 / (sigma * sigma) * (x * x) as f64).exp()));
            let sum = kernel[0] + 2.0 * kernel[1..].iter().sum::<f64>();
            kernel.iter_mut().for_each(|w| *w /= sum);
        }
        AxisPlan { taps, kernel }
    }
}

/// Resampling of (h, w) images to a fixed size.
struct Plan<T> {
    rows: AxisPlan,
    cols: AxisPlan,
    edge: Edge,
    h: usize,
    w: usize,
    /// range of the whole input; skimage clips the result to it
    range: (T, T),
}

impl<T: Real> Plan<T> {
    fn new(
        (h, w): (usize, usize),
        (out_h, out_w): (usize, usize),
        edge: Edge,
        range: (T, T),
    ) -> Self {
        Plan {
            rows: AxisPlan::new(h, out_h, edge),
            cols: AxisPlan::new(w, out_w, edge),
            edge,
            h,
            w,
            range,
        }
    }

    fn smooth_rows(&self, img: &mut Vec<T>) {
        let kernel = &self.rows.kernel;
        if kernel.is_empty() {
            return;
        }
        let w = self.w;
        let mut out = vec![T::default(); img.len()];
        let mut acc = vec![0f64; w];
        let row = |r: isize| {
            let r = self.edge.index(r, self.h);
            &img[r * w..(r + 1) * w]
        };
        for (r, out) in out.chunks_exact_mut(w).enumerate() {
            let r = r as isize;
            for (a, v) in acc.iter_mut().zip(row(r)) {
                *a = v.to_f64() * kernel[0];
            }
            for d in (1..kernel.len()).rev() {
                let (above, below) = (row(r - d as isize), row(r + d as isize));
                for ((a, p), q) in acc.iter_mut().zip(above).zip(below) {
                    *a += (p.to_f64() + q.to_f64()) * kernel[d];
                }
            }
            for (o, &a) in out.iter_mut().zip(&acc) {
                *o = T::from_f64(a);
            }
        }
        *img = out;
    }

    fn smooth_cols(&self, img: &mut [T]) {
        let kernel = &self.cols.kernel;
        if kernel.is_empty() {
            return;
        }
        let radius = kernel.len() - 1;
        let mut line = vec![0f64; self.w + 2 * radius];
        for row in img.chunks_exact_mut(self.w) {
            for (i, l) in line.iter_mut().enumerate() {
                *l = row[self.edge.index(i as isize - radius as isize, self.w)].to_f64();
            }
            for (o, win) in row.iter_mut().zip(line.windows(2 * radius + 1)) {
                let mut a = win[radius] * kernel[0];
                for d in (1..=radius).rev() {
                    a += (win[radius - d] + win[radius + d]) * kernel[d];
                }
                *o = T::from_f64(a);
            }
        }
    }

    fn run(&self, image: ArrayView2<T>, out: &mut [T]) {
        let mut img: Vec<T> = image.iter().copied().collect();
        self.smooth_rows(&mut img);
        self.smooth_cols(&mut img);
        let (lo, hi) = self.range;
        let w = self.w;
        for (tr, out) in self
            .rows
            .taps
            .iter()
            .zip(out.chunks_exact_mut(self.cols.taps.len()))
        {
            let r0 = &img[tr.i0 * w..(tr.i0 + 1) * w];
            let r1 = &img[tr.i1 * w..(tr.i1 + 1) * w];
            for (tc, o) in self.cols.taps.iter().zip(out) {
                let v = T::from_f64(
                    r0[tc.i0].to_f64() * tr.w0 * tc.w0
                        + r0[tc.i1].to_f64() * tr.w0 * tc.w1
                        + r1[tc.i0].to_f64() * tr.w1 * tc.w0
                        + r1[tc.i1].to_f64() * tr.w1 * tc.w1,
                );
                *o = if v < lo {
                    lo
                } else if v > hi {
                    hi
                } else {
                    v
                };
            }
        }
    }
}

fn range<'a, T: Real + 'a>(values: impl Iterator<Item = &'a T>) -> (T, T) {
    let mut values = values.copied();
    let first = values.next().expect("not empty");
    values.fold((first, first), |(lo, hi), v| {
        (if v < lo { v } else { lo }, if v > hi { v } else { hi })
    })
}

/// Resize every slice of a (H, W, Z) image to (dim, dim), `reflect` edges.
pub fn resize_slices<T: Real>(image: ArrayView3<T>, dim: usize) -> Array3<T> {
    let (h, w, nz) = image.dim();
    let plan = Plan::new((h, w), (dim, dim), Edge::Reflect, range(image.iter()));
    let mut out = vec![T::default(); nz * dim * dim];
    out.par_chunks_mut(dim * dim)
        .enumerate()
        .for_each(|(z, out)| plan.run(image.index_axis(Axis(2), z), out));
    Array3::from_shape_vec((nz, dim, dim), out)
        .expect("same length")
        .permuted_axes([1, 2, 0])
}

/// Resize (Z, C, H, W) probabilities to (dim, dim), `edge` edges, and take the
/// argmax over the classes: (dim, dim, Z) labels.
///
/// Holds one resized class per thread instead of the whole resized volume.
pub fn resize_argmax(prob: ArrayView4<f32>, dim: usize) -> Array3<i16> {
    let (nz, _, h, w) = prob.dim();
    let plan = Plan::new((h, w), (dim, dim), Edge::Nearest, range(prob.iter()));
    let mut out = vec![0i16; nz * dim * dim];
    out.par_chunks_mut(dim * dim)
        .enumerate()
        .for_each(|(z, labels)| {
            let classes = prob.index_axis(Axis(0), z);
            let mut best = vec![0f32; dim * dim];
            let mut current = vec![0f32; dim * dim];
            plan.run(classes.index_axis(Axis(0), 0), &mut best);
            for c in 1..classes.dim().0 {
                plan.run(classes.index_axis(Axis(0), c), &mut current);
                for ((l, b), &v) in labels.iter_mut().zip(&mut best).zip(&current) {
                    if v > *b {
                        *b = v;
                        *l = c as i16;
                    }
                }
            }
        });
    Array3::from_shape_vec((nz, dim, dim), out)
        .expect("same length")
        .permuted_axes([1, 2, 0])
}

/// First and last index of the non-zero voxels along each axis.
pub fn nonzero_bounds<T: Real>(image: ArrayView3<T>) -> Option<([usize; 3], [usize; 3])> {
    let zero = T::default();
    let mut lo = [usize::MAX; 3];
    let mut hi = [0; 3];
    for (x, plane) in image.outer_iter().enumerate() {
        for (y, line) in plane.outer_iter().enumerate() {
            let Some(first) = line.iter().position(|&v| v != zero) else {
                continue;
            };
            let last = line.iter().rposition(|&v| v != zero).unwrap_or(first);
            lo = [lo[0].min(x), lo[1].min(y), lo[2].min(first)];
            hi = [hi[0].max(x), hi[1].max(y), hi[2].max(last)];
        }
    }
    (lo[0] != usize::MAX).then_some((lo, hi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_size_is_identity() {
        let img = Array3::from_shape_fn((6, 6, 2), |(x, y, z)| (x * 13 + y * 5 + z) as f32);
        assert_eq!(resize_slices(img.view(), 6), img);
    }

    #[test]
    fn constant_stays_constant() {
        let img = Array3::from_elem((9, 9, 1), 0.3f64);
        for dim in [4, 20] {
            assert!(
                resize_slices(img.view(), dim)
                    .iter()
                    .all(|v| (v - 0.3).abs() < 1e-12)
            );
        }
    }

    #[test]
    fn edges() {
        let r: Vec<_> = (-3..6).map(|i| Edge::Reflect.index(i, 3)).collect();
        assert_eq!(r, [1, 2, 1, 0, 1, 2, 1, 0, 1]);
        let n: Vec<_> = (-2..5).map(|i| Edge::Nearest.index(i, 3)).collect();
        assert_eq!(n, [0, 0, 0, 1, 2, 2, 2]);
    }

    #[test]
    fn bounds() {
        let mut img = Array3::<f32>::zeros((5, 6, 4));
        assert_eq!(nonzero_bounds(img.view()), None);
        img[[1, 4, 2]] = 1.0;
        img[[3, 2, 3]] = -1.0;
        assert_eq!(nonzero_bounds(img.view()), Some(([1, 2, 2], [3, 4, 3])));
    }
}
