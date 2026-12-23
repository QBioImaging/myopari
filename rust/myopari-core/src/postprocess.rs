//! Clean-up of the restored label volumes. Each function mirrors the Python
//! function of the same name in `myopari/processors/nata_utils.py`.

use rayon::prelude::*;

use crate::label::{Connectivity, Volume, dilate};

pub fn postprocess_multiclass_volume(volume: &mut Volume, min_size: i64, hole_area: i64) {
    let mut present = [false; 256];
    volume.data.iter().for_each(|&v| present[v as usize] = true);
    let classes: Vec<u8> = (1..=255).filter(|&c| present[c as usize]).collect();

    let source: &Volume = volume;
    let kept: Vec<Vec<(usize, usize)>> = classes
        .par_iter()
        .map(|&class| {
            let found = source.components(Connectivity::Faces, |v| v == class);
            let mut spans: Vec<_> = found
                .runs
                .iter()
                .filter(|r| found.sizes[r.label] as i64 > min_size)
                .map(|r| (r.start, r.end))
                .collect();
            if hole_area > 0 && !spans.is_empty() {
                let mut mask = Volume {
                    data: vec![0; source.data.len()],
                    ..*source
                };
                for &(start, end) in &spans {
                    mask.data[start..end].fill(1);
                }
                let holes = mask.components(Connectivity::Faces, |v| v == 0);
                spans.extend(
                    holes
                        .runs
                        .iter()
                        .filter(|r| holes.sizes[r.label] as i64 <= hole_area)
                        .map(|r| (r.start, r.end)),
                );
            }
            spans
        })
        .collect();

    // in class order: a filled hole may cover a lower class
    volume.data.fill(0);
    for (class, spans) in classes.into_iter().zip(kept) {
        for (start, end) in spans {
            volume.data[start..end].fill(class);
        }
    }
}

pub fn keep_heart_components(volume: &mut Volume, left: [u8; 3], max_gap: i64) {
    let found = volume.components(Connectivity::Corners, |v| v > 0);
    let (nx, ny, nz, plane) = (volume.nx, volume.ny, volume.nz, volume.plane());

    // For each component: number of LV + myocardium + scar voxels, and its
    // first voxel in (x, y, z) order, which is how SciPy numbers components
    // and therefore how a tie is decided.
    let mut stats = vec![(0usize, usize::MAX); found.sizes.len()];
    for r in &found.runs {
        let stat = &mut stats[r.label];
        stat.0 += volume.data[r.start..r.end]
            .iter()
            .filter(|v| left.contains(v))
            .count();
        stat.1 = stat.1.min(r.start % plane * nz + r.start / plane);
    }
    let Some((main, stat)) = stats
        .iter()
        .enumerate()
        .max_by_key(|(_, s)| (s.0, std::cmp::Reverse(s.1)))
    else {
        return;
    };
    if stat.0 == 0 {
        return;
    }

    let mut heart = vec![false; volume.data.len()];
    for r in found.runs.iter().filter(|r| r.label == main) {
        heart[r.start..r.end].fill(true);
    }
    let near = dilate([nz, nx, ny], true, max_gap, |i| heart[i]);
    let mut keep = vec![false; found.sizes.len()];
    for r in &found.runs {
        keep[r.label] = keep[r.label] || near[r.start..r.end].contains(&true);
    }
    for r in found.runs.iter().filter(|r| !keep[r.label]) {
        volume.data[r.start..r.end].fill(0);
    }
}

pub fn remove_rv_junction_scar(
    volume: &mut Volume,
    myo: u8,
    scar: u8,
    rv: u8,
    max_dist: f64,
    min_fraction: f64,
) {
    if !volume.data.contains(&scar) || !volume.data.contains(&rv) {
        return;
    }
    let (nx, ny, plane) = (volume.nx as isize, volume.ny as isize, volume.plane());
    let within = |dx: isize, dy: isize| ((dx * dx + dy * dy) as f64).sqrt() <= max_dist;
    let reach = max_dist.clamp(-1.0, nx.max(ny) as f64).floor() as isize;
    let disc: Vec<(isize, isize)> = (-reach..=reach)
        .flat_map(|dx| (-reach..=reach).map(move |dy| (dx, dy)))
        .filter(|&(dx, dy)| within(dx, dy))
        .collect();
    let has_rv: Vec<bool> = volume
        .data
        .chunks_exact(plane)
        .map(|s| s.contains(&rv))
        .collect();

    let found = volume.components(Connectivity::Corners, |v| v == scar);
    let mut near = vec![0usize; found.sizes.len()];
    for r in &found.runs {
        let z = r.start / plane;
        for i in r.start..r.end {
            let (x, y) = ((i % plane) as isize / ny, (i % plane) as isize % ny);
            near[r.label] += if has_rv[z] {
                disc.iter().any(|&(dx, dy)| {
                    let (x, y) = (x + dx, y + dy);
                    (0..nx).contains(&x)
                        && (0..ny).contains(&y)
                        && volume.data[z * plane + (x * ny + y) as usize] == rv
                })
            } else {
                // SciPy's distance transform of a slice without RV measures
                // the distance to pixel (-1, 0); kept for identical results.
                within(x + 1, y)
            } as usize;
        }
    }
    for r in &found.runs {
        if near[r.label] as f64 / found.sizes[r.label] as f64 >= min_fraction {
            volume.data[r.start..r.end].fill(myo);
        }
    }
}

pub struct ScarOptions {
    pub lv: u8,
    pub myo: u8,
    pub scar: u8,
    pub min_ratio: f64,
    pub min_scar_voxels: i64,
    pub min_component_voxels: i64,
    pub dilation_iter: i64,
}

pub fn postprocess_scar_3d(volume: &mut Volume, o: &ScarOptions) {
    let scar_voxels = volume.count(|v| v == o.scar);
    if scar_voxels == 0 {
        return;
    }
    let wall = volume.count(|v| v == o.myo || v == o.scar);
    let too_small = (scar_voxels as i64) < o.min_scar_voxels
        || (scar_voxels as f64 / wall as f64) < o.min_ratio;
    let half = 0.5 * scar_voxels as f64;

    // 1 = valid scar; every scar voxel becomes myocardium, then the scar that
    // passes the filters is written back
    let mut valid = Volume {
        data: volume.data.iter().map(|&v| (v == o.scar) as u8).collect(),
        ..*volume
    };
    let mut spans: Vec<(usize, usize)> = Vec::new();
    if !too_small {
        let near = dilate(
            [volume.nz, volume.nx, volume.ny],
            false,
            o.dilation_iter,
            |i| volume.data[i] == o.lv || volume.data[i] == o.myo,
        );
        let all = valid.data.clone();
        for (v, near) in valid.data.iter_mut().zip(near) {
            *v &= near as u8;
        }
        if (valid.count(|v| v == 1) as f64) < half {
            valid.data.copy_from_slice(&all);
        }
        let found = valid.components(Connectivity::Edges, |v| v == 1);
        spans.extend(
            found
                .runs
                .iter()
                .filter(|r| found.sizes[r.label] as i64 >= o.min_component_voxels)
                .map(|r| (r.start, r.end)),
        );
        if (spans.iter().map(|(s, e)| e - s).sum::<usize>() as f64) < half {
            return; // every scar voxel is kept
        }
    }
    for v in volume.data.iter_mut().filter(|v| **v == o.scar) {
        *v = o.myo;
    }
    for (start, end) in spans {
        volume.data[start..end].fill(o.scar);
    }
}

pub fn trim_unannotated_slices(volume: &mut Volume, min_coverage: f64, myo_labels: &[u8]) {
    let plane = volume.plane();
    let near = dilate([volume.nz, volume.nx, volume.ny], true, 2, |i| {
        volume.data[i] == 1
    });
    // LV area of the slices whose LV is ringed by myocardium
    let areas: Vec<Option<usize>> = volume
        .data
        .chunks_exact(plane)
        .zip(near.chunks_exact(plane))
        .map(|(seg, near)| {
            let (mut lv, mut rim, mut ringed) = (0, 0usize, 0);
            for (&v, &near) in seg.iter().zip(near) {
                if v == 1 {
                    lv += 1;
                } else if near {
                    rim += 1;
                    ringed += myo_labels.contains(&v) as usize;
                }
            }
            (lv > 0 && ringed as f64 / rim.max(1) as f64 >= min_coverage).then_some(lv)
        })
        .collect();

    let mut best: Option<(usize, usize, usize)> = None; // area, start, end
    let mut start = 0;
    for run in areas.split(Option::is_none) {
        let area = run.iter().flatten().sum();
        if !run.is_empty() && best.is_none_or(|b| area > b.0) {
            best = Some((area, start, start + run.len()));
        }
        start += run.len() + 1;
    }
    let (_, start, end) = best.unwrap_or((0, 0, 0));
    volume.data[..start * plane].fill(0);
    volume.data[end * plane..].fill(0);
}

pub fn remove_small_mvo(volume: &mut Volume, min_voxels: i64) {
    let found = volume.components(Connectivity::Faces, |v| v == 4);
    for r in &found.runs {
        if (found.sizes[r.label] as i64) < min_voxels {
            volume.data[r.start..r.end].fill(3);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(data: &[u8]) -> Volume {
        Volume {
            data: data.to_vec(),
            nz: 1,
            nx: 1,
            ny: data.len(),
        }
    }

    #[test]
    fn size_threshold_is_exclusive() {
        let mut v = line(&[1, 1, 0, 1, 1, 1, 0, 2]);
        postprocess_multiclass_volume(&mut v, 2, 0);
        assert_eq!(v.data, [0, 0, 0, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn hole_threshold_is_inclusive() {
        let mut v = line(&[0, 0, 0, 1, 0, 0, 1, 0, 0, 0]);
        postprocess_multiclass_volume(&mut v, 0, 2);
        assert_eq!(v.data, [0, 0, 0, 1, 1, 1, 1, 0, 0, 0]);
    }

    #[test]
    fn small_no_reflow_becomes_infarct() {
        let mut v = line(&[4, 4, 3, 4]);
        remove_small_mvo(&mut v, 2);
        assert_eq!(v.data, [4, 4, 3, 3]);
    }
}
