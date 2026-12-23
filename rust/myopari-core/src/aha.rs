//! AHA 17-segment geometry, as `processors/aha.py`.
//!
//! Volumes are (H, W, S) with 1 = LV myocardium, 2 = LV cavity, 3 = RV.

use ndarray::{Array3, ArrayView2, ArrayView3, Axis, s};

use crate::numeric::{mean, modulo};

/// Name and number of segments of each ring; the ids follow each other.
const GROUPS: [(&str, usize, i64); 3] = [("basal", 6, 0), ("mid", 6, 6), ("apical", 4, 12)];
pub const APEX_CAP: &str = "apex cap";

fn count(slice: ArrayView2<u8>, value: u8) -> usize {
    slice.iter().filter(|&&v| v == value).count()
}

/// Ranks starting at 1; equal values share the average rank.
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let mut out = vec![0.0; values.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && values[order[j]] == values[order[i]] {
            j += 1;
        }
        for &k in &order[i..j] {
            out[k] = (i + j + 1) as f64 / 2.0;
        }
        i = j;
    }
    out
}

/// Spearman correlation, rounded as `numpy.corrcoef` of the ranks does.
fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let (x, y) = (ranks(x), ranks(y));
    let (mx, my) = (mean(&x), mean(&y));
    let factor = 1.0 / (x.len() - 1) as f64;
    let dot = |a: &[f64], ma: f64, b: &[f64], mb: f64| {
        a.iter()
            .zip(b)
            .map(|(p, q)| (p - ma) * (q - mb))
            .sum::<f64>()
            * factor
    };
    let (sx, sy) = (dot(&x, mx, &x, mx).sqrt(), dot(&y, my, &y, my).sqrt());
    (dot(&x, mx, &y, my) / sx / sy).clamp(-1.0, 1.0)
}

/// Are the slices stored apex -> base?
pub fn apex_first(seg: ArrayView3<u8>) -> bool {
    let slices: Vec<[usize; 3]> = seg
        .axis_iter(Axis(2))
        .map(|s| [count(s, 1), count(s, 2), count(s, 3)])
        .filter(|c| c[0] > 0)
        .collect();
    if slices.len() < 3 {
        return true;
    }
    let position: Vec<f64> = (0..slices.len()).map(|i| i as f64).collect();
    let cavity: Vec<f64> = slices.iter().map(|c| c[1] as f64).collect();
    let rv: Vec<f64> = slices.iter().map(|c| c[2] as f64).collect();
    let ratio: Vec<f64> = slices.iter().map(|c| c[1] as f64 / c[0] as f64).collect();
    let mut score = 0.0;
    for values in [cavity, rv, ratio] {
        if values.iter().any(|&v| v != values[0]) {
            score += spearman(&position, &values);
        }
    }
    score >= 0.0
}

/// Holes of a 2D mask: background that no 4-connected path joins to the border.
fn fill_holes(mask: &[bool], height: usize, width: usize) -> Vec<bool> {
    let mut outside = vec![false; mask.len()];
    let mut stack: Vec<usize> = (0..mask.len())
        .filter(|&i| {
            let (y, x) = (i / width, i % width);
            (y == 0 || x == 0 || y == height - 1 || x == width - 1) && !mask[i]
        })
        .collect();
    stack.iter().for_each(|&i| outside[i] = true);
    while let Some(i) = stack.pop() {
        let (y, x) = (i / width, i % width);
        let neighbours = [
            (y > 0).then(|| i - width),
            (y + 1 < height).then(|| i + width),
            (x > 0).then(|| i - 1),
            (x + 1 < width).then(|| i + 1),
        ];
        for n in neighbours.into_iter().flatten() {
            if !mask[n] && !outside[n] {
                outside[n] = true;
                stack.push(n);
            }
        }
    }
    outside.iter().map(|&o| !o).collect()
}

/// Circular mean of angles in degrees, in [0, 360).
fn circ_mean(degrees: &[f64]) -> f64 {
    let sin: Vec<f64> = degrees.iter().map(|d| d.to_radians().sin()).collect();
    let cos: Vec<f64> = degrees.iter().map(|d| d.to_radians().cos()).collect();
    modulo(mean(&sin).atan2(mean(&cos)).to_degrees(), 360.0)
}

/// Direction of pixel (y, x) from the centre: 0 = right, 90 = up.
fn angle(y: usize, x: usize, (cy, cx): (f64, f64)) -> f64 {
    (-(y as f64 - cy)).atan2(x as f64 - cx).to_degrees()
}

pub struct SliceInfo {
    pub slice: usize,
    pub septum: Option<f64>,
    pub centre: (f64, f64),
    pub source: &'static str,
    pub group: Option<&'static str>,
}

/// Slice and group of another frame of the series, to label this one alike.
pub struct Reference {
    pub slice: usize,
    pub group: String,
    pub septum: f64,
}

pub struct Options {
    pub n_cap: usize,
    pub min_myo_frac: f64,
    pub sense: f64,
    pub contact_px: f64,
    pub min_contact: i64,
}

pub fn labels(
    seg: ArrayView3<u8>,
    o: &Options,
    reference: Option<&[Reference]>,
) -> (Array3<i64>, Vec<SliceInfo>) {
    let (height, width, slices) = seg.dim();
    let (used, cap, groups): (Vec<usize>, Vec<usize>, [Vec<usize>; 3]) = match reference {
        None => {
            let area: Vec<usize> = (0..slices)
                .map(|z| count(seg.slice(s![.., .., z]), 1))
                .collect();
            let largest = area.iter().copied().max().unwrap_or(0) as f64;
            let base = (0..slices)
                .rev()
                .find(|&z| area[z] as f64 >= o.min_myo_frac * largest)
                .unwrap_or(0);
            let used: Vec<usize> = (0..=base).collect();
            let n_cap = o.n_cap.min(used.len());
            let cap = used[..n_cap].to_vec();
            let rest: Vec<usize> = used[n_cap..].iter().rev().copied().collect();
            // as numpy.array_split: the first groups take the remainder
            let (size, extra) = (rest.len() / 3, rest.len() % 3);
            let mut from = 0;
            let groups = [0, 1, 2].map(|g| {
                let to = from + size + usize::from(g < extra);
                let group = rest[from..to].to_vec();
                from = to;
                group
            });
            (used, cap, groups)
        }
        Some(reference) => {
            let of = |name: &str| {
                reference
                    .iter()
                    .filter(|r| r.group == name)
                    .map(|r| r.slice)
                    .collect::<Vec<_>>()
            };
            (
                reference.iter().map(|r| r.slice).collect(),
                of(APEX_CAP),
                GROUPS.map(|(name, _, _)| of(name)),
            )
        }
    };

    let reach = o.contact_px.clamp(-1.0, height.max(width) as f64).floor() as isize;
    let disc: Vec<(isize, isize)> = (-reach..=reach)
        .flat_map(|dy| (-reach..=reach).map(move |dx| (dy, dx)))
        .filter(|&(dy, dx)| ((dy * dy + dx * dx) as f64).sqrt() <= o.contact_px)
        .collect();

    let myo: Vec<Vec<bool>> = (0..slices)
        .map(|z| seg.slice(s![.., .., z]).iter().map(|&v| v == 1).collect())
        .collect();

    let mut info: Vec<SliceInfo> = used
        .iter()
        .map(|&z| {
            let mut entry = SliceInfo {
                slice: z,
                septum: None,
                centre: (f64::NAN, f64::NAN),
                source: "",
                group: None,
            };
            let myo = &myo[z];
            if !myo.contains(&true) {
                return entry;
            }
            let filled = fill_holes(myo, height, width);
            let (mut sum_y, mut sum_x, mut n) = (0usize, 0usize, 0usize);
            for i in (0..filled.len()).filter(|&i| filled[i]) {
                sum_y += i / width;
                sum_x += i % width;
                n += 1;
            }
            entry.centre = (sum_y as f64 / n as f64, sum_x as f64 / n as f64);

            let near_myo = |y: usize, x: usize| {
                disc.iter().any(|&(dy, dx)| {
                    let (y, x) = (y as isize + dy, x as isize + dx);
                    (0..height as isize).contains(&y)
                        && (0..width as isize).contains(&x)
                        && myo[y as usize * width + x as usize]
                })
            };
            let angles: Vec<f64> = seg
                .slice(s![.., .., z])
                .indexed_iter()
                .filter(|&((y, x), &v)| v == 3 && near_myo(y, x))
                .map(|((y, x), _)| angle(y, x, entry.centre))
                .collect();
            if angles.len() as i64 >= o.min_contact {
                entry.septum = Some(circ_mean(&angles));
            }
            entry
        })
        .collect();

    let found: Vec<f64> = info.iter().filter_map(|i| i.septum).collect();
    // no RV anywhere: assume the usual septum on the left of the image
    let fallback = if found.is_empty() {
        180.0
    } else {
        circ_mean(&found)
    };
    for entry in &mut info {
        if entry.septum.is_some() {
            entry.source = "RV contact";
        } else if let Some(r) = reference.and_then(|r| r.iter().find(|r| r.slice == entry.slice)) {
            entry.source = "from ED";
            entry.septum = Some(r.septum);
        } else {
            entry.source = if found.is_empty() {
                "assumed"
            } else {
                "borrowed"
            };
            entry.septum = Some(fallback);
        }
    }

    let mut label = Array3::<i64>::zeros((height, width, slices));
    for &z in &cap {
        for (i, v) in label.slice_mut(s![.., .., z]).iter_mut().enumerate() {
            if myo[z][i] {
                *v = 17;
            }
        }
        if let Some(entry) = info.iter_mut().find(|e| e.slice == z) {
            entry.group = Some(APEX_CAP);
        }
    }
    for (members, (name, n_seg, offset)) in groups.iter().zip(GROUPS) {
        // 6 segments: the septum is the 2|3 boundary; 4: the middle of segment 2
        let off = if n_seg == 6 { 1.5 } else { 1.0 };
        for &z in members {
            let Some(entry) = info.iter_mut().find(|e| e.slice == z) else {
                continue;
            };
            entry.group = Some(name);
            let (centre, septum) = (entry.centre, entry.septum.unwrap_or(fallback));
            let mut out = label.slice_mut(s![.., .., z]);
            for i in (0..height * width).filter(|&i| myo[z][i]) {
                let (y, x) = (i / width, i % width);
                let turn = (septum - angle(y, x, centre)) / (360.0 / n_seg as f64);
                let shifted = modulo(off - o.sense * turn, n_seg as f64) + 0.5;
                out[[y, x]] = offset + (shifted.floor() as i64).rem_euclid(n_seg as i64) + 1;
            }
        }
    }
    (label, info)
}

/// Mean wall thickness and endocardial radius (mm) of the 17 segments, from
/// rays every 3 degrees. `centres` gives (slice, (cy, cx)). None if a label is
/// not in 0..=17.
pub fn wall_geometry(
    seg: ArrayView3<u8>,
    label: ArrayView3<i64>,
    centres: &[(usize, (f64, f64))],
    spacing: f64,
    half_window: f64,
) -> Option<([f64; 17], [f64; 17])> {
    let mut thick: [Vec<f64>; 17] = Default::default();
    let mut endo: [Vec<f64>; 17] = Default::default();
    for &(z, centre) in centres {
        // radius, angle and segment of every myocardium pixel
        let pixels: Vec<(f64, f64, i64)> = seg
            .index_axis(Axis(2), z)
            .indexed_iter()
            .filter(|&(_, &v)| v == 1)
            .map(|((y, x), _)| {
                let r = (y as f64 - centre.0).hypot(x as f64 - centre.1);
                (r, angle(y, x, centre), label[[y, x, z]])
            })
            .collect();
        if pixels.iter().any(|p| !(0..=17).contains(&p.2)) {
            return None;
        }
        for ray in 0..120 {
            let a0 = -180.0 + ray as f64 * 3.0;
            let mut counts = [0usize; 18];
            let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(r, a, k) in &pixels {
                if (modulo(a - a0 + 180.0, 360.0) - 180.0).abs() <= half_window {
                    counts[k as usize] += 1;
                    low = low.min(r);
                    high = high.max(r);
                }
            }
            let mut k = 0;
            for (i, &c) in counts.iter().enumerate() {
                if c > counts[k] {
                    k = i;
                }
            }
            if k > 0 {
                thick[k - 1].push((high - low + 1.0) * spacing);
                endo[k - 1].push(low * spacing);
            }
        }
    }
    let average = |samples: &[Vec<f64>; 17]| std::array::from_fn(|i| mean(&samples[i]));
    Some((average(&thick), average(&endo)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tied_ranks() {
        assert_eq!(ranks(&[3.0, 1.0, 3.0, 2.0]), [3.5, 1.0, 3.5, 2.0]);
        assert_eq!(spearman(&[0.0, 1.0, 2.0], &[5.0, 7.0, 9.0]), 1.0);
    }

    #[test]
    fn holes_are_filled() {
        #[rustfmt::skip]
        let ring = [0, 0, 0, 0,
                    0, 1, 1, 1,
                    0, 1, 0, 1,
                    0, 1, 1, 1].map(|v| v == 1);
        let filled = fill_holes(&ring, 4, 4);
        assert!(filled[10] && !filled[0]);
    }
}
