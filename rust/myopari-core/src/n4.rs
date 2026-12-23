//! N4 bias field estimation, ported from ITK 5.4 to give the same numbers.
//!
//! Derived from `itkN4BiasFieldCorrectionImageFilter`,
//! `itkBSplineScatteredDataPointSetToImageFilter` and
//! `itkBSplineControlPointImageFilter` (Copyright NumFOCUS, Apache License 2.0).
//!
//! The mixed `f32` / `f64` casts follow the C++ expressions on purpose: changing
//! them changes the result. Only what myopari uses is ported: 3-D, cubic
//! splines, identity direction, one mask label, no confidence image.
//!
//! ITK sums the spline fit over one block of points per thread, so its result
//! depends on the thread count. `work_units` is that number of blocks.
//!
//! All arrays are flat with x fastest, and sizes are `[nx, ny, nz]`.

use rayon::prelude::*;

const BINS: usize = 200;
const PADDED: usize = 512; // 2^(ceil(log2(BINS)) + 1)
const WIENER_NOISE: f32 = 0.01;
const FWHM: f32 = 0.15;
const CONVERGENCE: f32 = 0.001;
const SPLINE_EPSILON: f32 = 1e-3;
const ORDER: usize = 3;
/// Entries `[off][psi]` of the matrix that doubles a cubic spline mesh. The
/// exact values are 1/2, 1/2, 0, 0 and 1/8, 3/4, 1/8, 0; ITK solves for them
/// with a single-precision SVD, and these are its round-off results.
const REFINE: [[f32; 4]; 2] = [
    bits([0x3f000000, 0x3f000000, 0x33c00000, 0xb1000000]),
    bits([0x3e000005, 0x3f400004, 0x3e000005, 0xb2a00000]),
];

const fn bits(b: [u32; 4]) -> [f32; 4] {
    [
        f32::from_bits(b[0]),
        f32::from_bits(b[1]),
        f32::from_bits(b[2]),
        f32::from_bits(b[3]),
    ]
}

pub struct Grid {
    pub size: [usize; 3],
    pub spacing: [f64; 3],
    pub origin: [f64; 3],
}

#[derive(Clone)]
struct Lattice {
    size: [usize; 3],
    data: Vec<f32>,
}

/// Cubic B-spline kernel.
fn kernel(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0 {
        let s = a * a;
        (4.0 - 6.0 * s + 3.0 * s * a) / 6.0
    } else if a < 2.0 {
        let s = a * a;
        (8.0 - 12.0 * a + 6.0 * s - s * a) / 6.0
    } else {
        0.0
    }
}

/// `r` and `epsilon` of the parametric domain along one axis.
fn domain(spans: usize, size: usize, spacing: f64) -> (f32, f32) {
    let r = (spans as f32 as f64 / ((size - 1) as f32 as f64 * spacing)) as f32;
    let epsilon = (r as f64 * spacing * SPLINE_EPSILON as f64) as f32;
    (r, epsilon)
}

fn clamp_to_domain(mut u: f32, spans: usize, epsilon: f32) -> f32 {
    if (u - spans as f32).abs() <= epsilon {
        u = spans as f32 - epsilon;
    }
    if u < 0.0 && u.abs() <= epsilon {
        u = 0.0;
    }
    u
}

/// Weight of support `n` (of 4 x 4 x 4) from the kernel values of each axis.
fn tensor(w: &[[f64; 4]; 3], n: usize) -> f32 {
    let b = (1.0f32 as f64 * w[0][n & 3]) as f32;
    let b = (b as f64 * w[1][(n >> 2) & 3]) as f32;
    (b as f64 * w[2][n >> 4]) as f32
}

// ── Fitting (scattered data approximation) ──────────────────────────────────

/// What stays the same while the lattice size does not change.
struct Fit {
    size: [usize; 3],
    work_units: usize,
    first: Vec<u32>,      // per point: lattice index of the first support
    offsets: [usize; 64], // lattice index of each support, relative to `first`
    coef: Vec<f32>,       // per point and support: B^3 / sum(B^2)
    omega: Vec<f32>,      // per lattice node: sum of B^2
}

/// The points of work unit `unit`, split as ITK splits them.
fn block(points: usize, units: usize, unit: usize) -> std::ops::Range<usize> {
    let per = points / units;
    let end = if unit == units - 1 {
        points
    } else {
        (unit + 1) * per
    };
    unit * per..end
}

fn sum_in_order(parts: Vec<Vec<f32>>) -> Vec<f32> {
    let mut parts = parts.into_iter();
    let mut total = parts.next().unwrap_or_default();
    for part in parts {
        total.iter_mut().zip(part).for_each(|(t, p)| *t += p);
    }
    total
}

impl Fit {
    fn new(grid: &Grid, points: &[[u32; 3]], size: [usize; 3], work_units: usize) -> Fit {
        // Per axis and grid index: first support and the four kernel values.
        let axes: [Vec<(usize, [f64; 4])>; 3] = std::array::from_fn(|d| {
            let spans = size[d] - ORDER;
            let (r, epsilon) = domain(spans, grid.size[d], grid.spacing[d]);
            (0..grid.size[d])
                .map(|i| {
                    let point = (grid.origin[d] + i as f64 * grid.spacing[d]) as f32;
                    let p = ((point as f64 - grid.origin[d]) * r as f64) as f32;
                    let p = clamp_to_domain(p, spans, epsilon);
                    let span = p as usize;
                    let weights = std::array::from_fn(|k| {
                        let u = (((p - span as f32) - k as f32) as f64 + 1.0) as f32;
                        kernel(u as f64)
                    });
                    (span, weights)
                })
                .collect()
        });

        let offsets =
            std::array::from_fn(|n| (n & 3) + size[0] * (((n >> 2) & 3) + size[1] * (n >> 4)));
        let first: Vec<u32> = points
            .iter()
            .map(|p| {
                let [x, y, z] = std::array::from_fn(|d| axes[d][p[d] as usize].0);
                (x + size[0] * (y + size[1] * z)) as u32
            })
            .collect();

        let mut coef = vec![0.0f32; points.len() * 64];
        coef.par_chunks_mut(64).zip(points).for_each(|(coef, p)| {
            let w = std::array::from_fn(|d| axes[d][p[d] as usize].1);
            let b: [f32; 64] = std::array::from_fn(|n| tensor(&w, n));
            let sum = b.iter().fold(0.0f32, |sum, &v| sum + v * v);
            for (c, &t) in coef.iter_mut().zip(&b) {
                *c = t * t * t / sum;
            }
        });

        let nodes = size.iter().product();
        let omega = sum_in_order(
            (0..work_units)
                .into_par_iter()
                .map(|unit| {
                    let mut omega = vec![0.0f32; nodes];
                    for n in block(points.len(), work_units, unit) {
                        let w = std::array::from_fn(|d| axes[d][points[n][d] as usize].1);
                        for (s, &o) in offsets.iter().enumerate() {
                            let t = tensor(&w, s);
                            omega[first[n] as usize + o] += t * t;
                        }
                    }
                    omega
                })
                .collect(),
        );

        Fit {
            size,
            work_units,
            first,
            offsets,
            coef,
            omega,
        }
    }

    /// Spline lattice that approximates `values`, one per point.
    fn lattice(&self, values: &[f32]) -> Lattice {
        let nodes = self.omega.len();
        let delta = sum_in_order(
            (0..self.work_units)
                .into_par_iter()
                .map(|unit| {
                    let mut delta = vec![0.0f32; nodes];
                    for n in block(values.len(), self.work_units, unit) {
                        let value = values[n];
                        let first = self.first[n] as usize;
                        let coef = &self.coef[64 * n..64 * n + 64];
                        for (&o, &c) in self.offsets.iter().zip(coef) {
                            delta[first + o] += value * c;
                        }
                    }
                    delta
                })
                .collect(),
        );
        let data = delta
            .iter()
            .zip(&self.omega)
            .map(|(&d, &o)| {
                if o.abs() <= 0.1 * f32::EPSILON {
                    return 0.0;
                }
                let p = d / o;
                if p.is_finite() { p } else { 0.0 }
            })
            .collect();
        Lattice {
            size: self.size,
            data,
        }
    }
}

// ── Lattice evaluation and refinement ───────────────────────────────────────

/// The spline of `lattice` at every voxel of `grid`.
fn evaluate(grid: &Grid, lattice: &Lattice, out: &mut [f32]) {
    let axes: [Vec<(usize, [f32; 4])>; 3] = std::array::from_fn(|d| {
        let spans = lattice.size[d] - ORDER;
        let (_, epsilon) = domain(spans, grid.size[d], grid.spacing[d]);
        (0..grid.size[d])
            .map(|i| {
                let u = spans as f32 * i as f32 / (grid.size[d] - 1) as f32;
                let u = clamp_to_domain(u, spans, epsilon);
                let base = u as usize;
                let weights = std::array::from_fn(|k| {
                    let v = ((u - (base + k) as f32) as f64 + 1.0) as f32;
                    kernel(v as f64) as f32
                });
                (base, weights)
            })
            .collect()
    });

    let [nx, ny, _] = grid.size;
    let [cx, cy, _] = lattice.size;
    out.par_chunks_mut(nx * ny)
        .enumerate()
        .for_each(|(z, slice)| {
            let (kz, wz) = axes[2][z];
            let plane: Vec<f32> = (0..cx * cy)
                .map(|i| {
                    (0..4).fold(0.0f32, |sum, k| {
                        sum + lattice.data[i + cx * cy * (kz + k)] * wz[k]
                    })
                })
                .collect();
            for (y, row) in slice.chunks_mut(nx).enumerate() {
                let (ky, wy) = axes[1][y];
                let line: Vec<f32> = (0..cx)
                    .map(|x| (0..4).fold(0.0f32, |sum, k| sum + plane[x + cx * (ky + k)] * wy[k]))
                    .collect();
                for (x, value) in row.iter_mut().enumerate() {
                    let (kx, wx) = axes[0][x];
                    *value = (0..4).fold(0.0f32, |sum, k| sum + line[kx + k] * wx[k]);
                }
            }
        });
}

/// The same spline on a mesh with twice as many elements.
fn refine(old: &Lattice) -> Lattice {
    let size: [usize; 3] = std::array::from_fn(|d| 2 * old.size[d] - ORDER);
    let mut data = vec![0.0f32; size.iter().product()];
    for z in (0..size[2]).step_by(2) {
        for y in (0..size[1]).step_by(2) {
            for x in (0..size[0]).step_by(2) {
                for off in 0..8usize {
                    let o = [off & 1, (off >> 1) & 1, off >> 2];
                    let target = [x + o[0], y + o[1], z + o[2]];
                    if (0..3).any(|d| target[d] >= size[d]) {
                        continue;
                    }
                    let mut sum = 0.0f32;
                    for n in 0..64usize {
                        let s = [n & 3, (n >> 2) & 3, n >> 4];
                        let from = [x / 2 + s[0], y / 2 + s[1], z / 2 + s[2]];
                        if (0..3).any(|d| from[d] >= old.size[d]) {
                            continue;
                        }
                        let coeff = (0..3).fold(1.0f32, |c, d| c * REFINE[o[d]][s[d]]);
                        let index = from[0] + old.size[0] * (from[1] + old.size[1] * from[2]);
                        sum += old.data[index] * coeff;
                    }
                    data[target[0] + size[0] * (target[1] + size[1] * target[2])] = sum;
                }
            }
        }
    }
    Lattice { size, data }
}

// ── Histogram sharpening ────────────────────────────────────────────────────

type Complex = (f64, f64);

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// Unnormalised radix-2 FFT of `PADDED` values; `sign` -1 forward, 1 backward.
fn fft(a: &mut [Complex], sign: f64) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let angle = sign * 2.0 * std::f64::consts::PI / len as f64;
        for k in 0..len / 2 {
            let w = ((angle * k as f64).cos(), (angle * k as f64).sin());
            for start in (0..n).step_by(len) {
                let u = a[start + k];
                let v = mul(a[start + k + len / 2], w);
                a[start + k] = (u.0 + v.0, u.1 + v.1);
                a[start + k + len / 2] = (u.0 - v.0, u.1 - v.1);
            }
        }
        len <<= 1;
    }
}

/// Map every masked value to the value expected from the deconvolved histogram.
fn sharpen(values: &[f32], mask: &[bool], out: &mut [f32]) {
    let masked = || {
        values
            .iter()
            .zip(mask)
            .filter(|(_, m)| **m)
            .map(|(&v, _)| v)
    };
    let (mut max, mut min) = (-f32::MAX, f32::MAX);
    for v in masked() {
        // `else` as in ITK
        if v > max {
            max = v;
        } else if v < min {
            min = v;
        }
    }
    let slope = (max - min) / (BINS - 1) as f32;

    let mut histogram = [0.0f32; BINS];
    for v in masked() {
        let cidx = (v - min) / slope;
        let idx = cidx.floor() as usize;
        let offset = cidx - idx as f32;
        if offset == 0.0 && idx < BINS {
            histogram[idx] = (histogram[idx] as f64 + 1.0) as f32;
        } else if idx < BINS - 1 {
            histogram[idx] = (histogram[idx] as f64 + (1.0 - offset as f64)) as f32;
            histogram[idx + 1] += offset;
        }
    }

    let padding = (PADDED - BINS) / 2;
    let mut vf = vec![(0.0, 0.0); PADDED];
    for (n, &h) in histogram.iter().enumerate() {
        vf[n + padding].0 = h as f64;
    }
    fft(&mut vf, -1.0);

    let ln2 = std::f64::consts::LN_2;
    let fwhm = FWHM / slope;
    let exp_factor = (4.0 * ln2 / (fwhm * fwhm) as f64) as f32;
    let scale = (2.0 * (ln2 / std::f64::consts::PI).sqrt() / fwhm as f64) as f32;
    let mut ff = vec![(0.0, 0.0); PADDED];
    ff[0].0 = scale as f64;
    for n in 1..=PADDED / 2 {
        let g = (scale * (-(n as f32 * n as f32) * exp_factor).exp()) as f64;
        ff[n].0 = g;
        ff[PADDED - n].0 = g;
    }
    let size = PADDED as f32;
    ff[PADDED / 2].0 = scale as f64 * (0.25 * -(size * size) as f64 * exp_factor as f64).exp();
    fft(&mut ff, -1.0);

    let mut u: Vec<Complex> = vf
        .iter()
        .zip(&ff)
        .map(|(&v, &f)| {
            let gain = f.0 / (f.0 * f.0 + f.1 * f.1 + WIENER_NOISE as f64);
            (v.0 * gain, v.1 * gain)
        })
        .collect();
    fft(&mut u, 1.0);
    for c in &mut u {
        *c = (c.0.max(0.0), 0.0);
    }

    let smooth = |mut a: Vec<Complex>| {
        fft(&mut a, -1.0);
        a.iter_mut().zip(&ff).for_each(|(a, &f)| *a = mul(*a, f));
        fft(&mut a, 1.0);
        a
    };
    let numerator = smooth(
        u.iter()
            .enumerate()
            .map(|(n, c)| {
                let value = min + (n as f32 - padding as f32) * slope;
                (value as f64 * c.0, 0.0)
            })
            .collect(),
    );
    let denominator = smooth(u);
    let expected: [f32; BINS] = std::array::from_fn(|n| {
        let d = denominator[n + padding].0;
        if d != 0.0 {
            (numerator[n + padding].0 / d) as f32
        } else {
            0.0
        }
    });

    out.par_iter_mut().enumerate().for_each(|(i, out)| {
        *out = 0.0;
        if !mask[i] {
            return;
        }
        let cidx = (values[i] - min) / slope;
        let floor = cidx.floor();
        *out = if floor >= 0.0 && (floor as usize) < BINS - 1 {
            let idx = floor as usize;
            expected[idx] + (expected[idx + 1] - expected[idx]) * (cidx - idx as f32)
        } else {
            expected[BINS - 1]
        };
    });
}

/// Coefficient of variation of `exp(old - new)` over the mask.
fn convergence(old: &[f32], new: &[f32], mask: &[bool]) -> f32 {
    let (mut mu, mut sigma, mut n) = (0.0f32, 0.0f32, 0.0f32);
    for ((&a, &b), &m) in old.iter().zip(new).zip(mask) {
        if !m {
            continue;
        }
        let pixel = (a - b).exp();
        n += 1.0;
        if n > 1.0 {
            let d = pixel - mu;
            sigma = (sigma as f64 + (d * d) as f64 * (n as f64 - 1.0) / n as f64) as f32;
        }
        mu = (mu as f64 * (1.0 - 1.0 / n as f64) + (pixel / n) as f64) as f32;
    }
    let sigma = (sigma as f64 / (n as f64 - 1.0)).sqrt() as f32;
    sigma / mu
}

// ── The filter ──────────────────────────────────────────────────────────────

/// The log bias field of `image`, estimated inside `mask`.
///
/// `max_iterations` has one entry per fitting level. Every size must be at
/// least 2.
pub fn log_bias_field(
    image: &[f32],
    mask: &[bool],
    grid: &Grid,
    max_iterations: &[usize],
    work_units: usize,
) -> Vec<f32> {
    let voxels = image.len();
    let points: Vec<[u32; 3]> = (0..voxels)
        .filter(|&i| mask[i])
        .map(|i| {
            let [nx, ny, _] = grid.size;
            [(i % nx) as u32, (i / nx % ny) as u32, (i / nx / ny) as u32]
        })
        .collect();
    let log_image: Vec<f32> = image
        .iter()
        .zip(mask)
        .map(|(&v, &m)| if m && v > 0.0 { v.ln() } else { v })
        .collect();

    let mut uncorrected = log_image.clone();
    let mut field = vec![0.0f32; voxels];
    let mut new_field = vec![0.0f32; voxels];
    let mut sharpened = vec![0.0f32; voxels];
    let mut total: Option<Lattice> = None;

    for level in 0..max_iterations.len() {
        let size = total.as_ref().map_or([ORDER + 1; 3], |l| l.size);
        let fit = Fit::new(grid, &points, size, work_units);
        let mut change = f32::MAX;
        for _ in 0..max_iterations[level] {
            if change.is_nan() || change <= CONVERGENCE {
                break;
            }
            sharpen(&uncorrected, mask, &mut sharpened);
            let residual: Vec<f32> = (0..voxels)
                .filter(|&i| mask[i])
                .map(|i| uncorrected[i] - sharpened[i])
                .collect();
            let mut lattice = fit.lattice(&residual);
            if let Some(previous) = &total {
                for (new, &old) in lattice.data.iter_mut().zip(&previous.data) {
                    *new += old;
                }
            }
            evaluate(grid, &lattice, &mut new_field);
            total = Some(lattice);
            change = convergence(&field, &new_field, mask);
            std::mem::swap(&mut field, &mut new_field);
            for i in 0..voxels {
                uncorrected[i] = log_image[i] - field[i];
            }
        }
        if level + 1 < max_iterations.len() {
            total = total.map(|l| refine(&l));
        }
    }
    field
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lattice(size: [usize; 3]) -> Lattice {
        let data = (0..size.iter().product())
            .map(|i: usize| (i as f32 * 0.37).sin())
            .collect();
        Lattice { size, data }
    }

    #[test]
    fn refining_keeps_the_spline() {
        let grid = Grid {
            size: [7, 9, 5],
            spacing: [1.0, 2.0, 2.0],
            origin: [0.0, 0.5, 0.5],
        };
        let coarse = lattice([4, 5, 4]);
        let (mut a, mut b) = (vec![0.0; 315], vec![0.0; 315]);
        evaluate(&grid, &coarse, &mut a);
        evaluate(&grid, &refine(&coarse), &mut b);
        for (a, b) in a.iter().zip(&b) {
            assert!((a - b).abs() < 1e-5, "{a} {b}");
        }
    }

    #[test]
    fn fft_round_trip() {
        let start: Vec<Complex> = (0..PADDED).map(|i| ((i as f64).cos(), 0.0)).collect();
        let mut a = start.clone();
        fft(&mut a, -1.0);
        fft(&mut a, 1.0);
        for (a, b) in a.iter().zip(&start) {
            assert!((a.0 / PADDED as f64 - b.0).abs() < 1e-12);
        }
    }

    #[test]
    fn nothing_to_correct_gives_a_zero_field() {
        let grid = Grid {
            size: [8, 8, 4],
            spacing: [1.0; 3],
            origin: [0.0; 3],
        };
        for (value, masked) in [(0.0, true), (5.0, false)] {
            let field = log_bias_field(&[value; 256], &[masked; 256], &grid, &[3, 3], 4);
            assert!(field.iter().all(|&v| v == 0.0), "{field:?}");
        }
    }
}
