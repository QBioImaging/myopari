//! 3D Perona-Malik anisotropic diffusion.

use ndarray::{Array3, ArrayView3};
use rayon::prelude::*;

/// `exp(x)` for `x <= 0` (Cephes polynomial, ~1 ulp).
///
/// Branch-free so that the loops calling it are vectorised by the compiler.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    // Adding 1.5 * 2^23 rounds to an integer, which ends up in the low bits.
    const ROUND: f32 = 12_582_912.0;
    let t = x * std::f32::consts::LOG2_E + ROUND;
    let n = t - ROUND;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4;
    let p = p * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 0.5;
    let y = p * r * r + r + 1.0;
    let exponent = (t.to_bits() as i32).wrapping_sub(ROUND.to_bits() as i32);
    let scale = f32::from_bits((exponent.wrapping_add(127) as u32) << 23);
    if x < -87.0 { 0.0 } else { y * scale }
}

pub fn anisodiff3(
    stack: ArrayView3<f32>,
    niter: usize,
    kappa: f32,
    gamma: f32,
    step: [f32; 3],
) -> Array3<f32> {
    let mut out = stack.as_standard_layout().into_owned();
    let (nx, ny, nz) = out.dim();
    let plane = ny * nz;
    if nx * plane == 0 {
        return out;
    }
    let data = out.as_slice_mut().expect("standard layout");

    // flux[axis][i]: flow between voxel i and the next one along the axis;
    // it stays 0 on the last voxel of the axis.
    let mut flux = [(); 3].map(|_| vec![0f32; nx * plane]);
    let [f0, f1, f2] = &mut flux;

    for _ in 0..niter {
        let src: &[f32] = data;
        (
            f0.par_chunks_mut(plane),
            f1.par_chunks_mut(plane),
            f2.par_chunks_mut(plane),
        )
            .into_par_iter()
            .enumerate()
            .for_each(|(x, (f0, f1, f2))| {
                let flow = |f: &mut [f32], here: &[f32], next: &[f32], step: f32| {
                    for ((f, &a), &b) in f.iter_mut().zip(here).zip(next) {
                        let delta = b - a;
                        let q = delta / kappa;
                        *f = exp_neg(-(q * q)) / step * delta;
                    }
                };
                let here = &src[x * plane..(x + 1) * plane];
                if x + 1 < nx {
                    flow(f0, here, &src[(x + 1) * plane..(x + 2) * plane], step[0]);
                }
                flow(f1, here, &here[nz..], step[1]);
                flow(f2, here, &here[1..], step[2]);
                f2[nz - 1..].iter_mut().step_by(nz).for_each(|f| *f = 0.0);
            });

        let (f0, f1, f2) = (&f0[..], &f1[..], &f2[..]);
        data.par_chunks_mut(plane).enumerate().for_each(|(x, row)| {
            let base = x * plane;
            for (i, v) in row.iter_mut().enumerate() {
                let at = base + i;
                let u0 = f0[at] - if x > 0 { f0[at - plane] } else { 0.0 };
                let u1 = f1[at] - if i >= nz { f1[at - nz] } else { 0.0 };
                // the flux before the first voxel of a line is the 0 stored
                // on the last voxel of the previous line
                let u2 = f2[at] - if i > 0 { f2[at - 1] } else { 0.0 };
                *v += gamma * (u0 + u1 + u2);
            }
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_std() {
        for i in 0..87_000 {
            let x = -(i as f32) / 1000.0;
            let (got, want) = (exp_neg(x), x.exp());
            assert!((got - want).abs() <= 3e-7 * want, "x={x} {got} {want}");
        }
        assert_eq!(exp_neg(-1e6), 0.0);
        assert!(exp_neg(f32::NAN).is_nan());
    }

    #[test]
    fn constant_volume_is_unchanged_and_mass_is_kept() {
        let flat = Array3::from_elem((4, 5, 3), 7f32);
        assert_eq!(anisodiff3(flat.view(), 2, 50.0, 0.015, [1.0; 3]), flat);
        let ramp = Array3::from_shape_fn((4, 5, 3), |(x, y, z)| (x * 7 + y * 3 + z) as f32);
        let out = anisodiff3(ramp.view(), 3, 50.0, 0.015, [1.0; 3]);
        assert!((out.sum() - ramp.sum()).abs() < 1e-2);
    }
}
