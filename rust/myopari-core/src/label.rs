//! Label volumes, 3D connected components and city-block distances.

use ndarray::{Array3, ArrayView3};

/// Label volume stored as (z, x, y): the in-plane lines are contiguous, which
/// makes long runs and in-plane filters cheap.
#[derive(Clone)]
pub struct Volume {
    pub data: Vec<u8>,
    pub nz: usize,
    pub nx: usize,
    pub ny: usize,
}

impl Volume {
    /// From a (x, y, z) array with any memory layout.
    pub fn from_xyz(view: ArrayView3<u8>) -> Self {
        let (nx, ny, nz) = view.dim();
        let view = view.permuted_axes([2, 0, 1]);
        Volume {
            data: view.iter().copied().collect(),
            nz,
            nx,
            ny,
        }
    }

    /// Back to (x, y, z), without copying.
    pub fn into_xyz(self) -> Array3<u8> {
        Array3::from_shape_vec((self.nz, self.nx, self.ny), self.data)
            .expect("same length")
            .permuted_axes([1, 2, 0])
    }

    pub fn plane(&self) -> usize {
        self.nx * self.ny
    }

    pub fn count(&self, pred: impl Fn(u8) -> bool) -> usize {
        self.data.iter().filter(|&&v| pred(v)).count()
    }

    pub fn components(&self, conn: Connectivity, pred: impl Fn(u8) -> bool) -> Components {
        Components::new(&self.data, [self.nz, self.nx, self.ny], conn, pred)
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum Connectivity {
    /// 6 neighbours
    Faces,
    /// 18 neighbours
    Edges,
    /// 26 neighbours
    Corners,
}

/// Consecutive foreground voxels of a line, as flat indices.
#[derive(Clone, Copy)]
pub struct Run {
    pub start: usize,
    pub end: usize,
    pub label: usize,
}

pub struct Components {
    pub runs: Vec<Run>,
    /// Voxels per component; labels start at 0.
    pub sizes: Vec<usize>,
}

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

impl Components {
    pub fn new(
        data: &[u8],
        [nz, nx, ny]: [usize; 3],
        conn: Connectivity,
        pred: impl Fn(u8) -> bool,
    ) -> Self {
        // Neighbour lines already visited: (dz, dx, reach along y). A reach of
        // 1 also connects runs that only touch diagonally.
        let neighbours: &[(usize, isize, usize)] = match conn {
            Connectivity::Faces => &[(0, -1, 0), (1, 0, 0)],
            Connectivity::Edges => &[(0, -1, 1), (1, -1, 0), (1, 0, 1), (1, 1, 0)],
            Connectivity::Corners => &[(0, -1, 1), (1, -1, 1), (1, 0, 1), (1, 1, 1)],
        };
        let mut runs: Vec<Run> = Vec::new();
        let mut line_runs = Vec::with_capacity(nz * nx + 1); // first run of each line
        line_runs.push(0);
        let mut parent: Vec<usize> = Vec::new();

        for (l, line) in data.chunks_exact(ny.max(1)).enumerate() {
            let base = l * ny;
            let first = runs.len();
            let mut y = 0;
            while let Some(skip) = line[y..].iter().position(|&v| pred(v)) {
                let start = y + skip;
                let end = line[start..]
                    .iter()
                    .position(|&v| !pred(v))
                    .map_or(ny, |len| start + len);
                parent.push(runs.len());
                runs.push(Run {
                    start: base + start,
                    end: base + end,
                    label: 0,
                });
                y = end;
            }
            line_runs.push(runs.len());

            let (z, x) = (l / nx, l % nx);
            for &(dz, dx, reach) in neighbours {
                let Some(other_x) = x.checked_add_signed(dx).filter(|&v| v < nx) else {
                    continue;
                };
                if dz > z {
                    continue;
                }
                let other = (z - dz) * nx + other_x;
                let shift = (l - other) * ny; // moves the other line onto this one
                let (mut i, mut j) = (first, line_runs[other]);
                while i < runs.len() && j < line_runs[other + 1] {
                    let a = runs[i];
                    let (start, end) = (runs[j].start + shift, runs[j].end + shift);
                    if a.start < end + reach && start < a.end + reach {
                        let (p, q) = (find(&mut parent, i), find(&mut parent, j));
                        parent[p.max(q)] = p.min(q);
                    }
                    if a.end < end {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
            }
        }

        let mut sizes = Vec::new();
        for i in 0..runs.len() {
            let root = find(&mut parent, i);
            // the root is the first run of its component
            let label = if root == i {
                sizes.push(0);
                sizes.len() - 1
            } else {
                runs[root].label
            };
            runs[i].label = label;
            sizes[label] += runs[i].end - runs[i].start;
        }
        Components { runs, sizes }
    }
}

const FAR: u16 = u16::MAX;

fn relax(line: &mut [u16], from: &[u16]) {
    for (d, &p) in line.iter_mut().zip(from) {
        *d = (*d).min(p.saturating_add(1));
    }
}

/// Is a voxel within `iterations` steps (face neighbours) of a seed? Same as
/// `binary_dilation` with the default cross; `in_plane` ignores other slices.
/// As in SciPy, `iterations < 1` dilates until nothing changes.
pub fn dilate(
    [nz, nx, ny]: [usize; 3],
    in_plane: bool,
    iterations: i64,
    seed: impl Fn(usize) -> bool,
) -> Vec<bool> {
    let mut near = vec![false; nz * nx * ny];
    let limit = if iterations < 1 {
        FAR - 1
    } else {
        iterations.min(FAR as i64 - 1) as u16
    };

    // Box around the seeds, grown by the reach of the dilation: nothing
    // outside of it can be reached.
    let (mut lo, mut hi) = ([usize::MAX; 3], [0; 3]);
    for l in 0..nz * nx {
        let line = l * ny..(l + 1) * ny;
        if let Some(first) = line.clone().find(|&i| seed(i)) {
            let last = line.rev().find(|&i| seed(i)).unwrap_or(first);
            for (a, (from, to)) in [(l / nx, l / nx), (l % nx, l % nx), (first % ny, last % ny)]
                .into_iter()
                .enumerate()
            {
                lo[a] = lo[a].min(from);
                hi[a] = hi[a].max(to + 1);
            }
        }
    }
    if lo[0] == usize::MAX {
        return near;
    }
    for (a, n) in [nz, nx, ny].into_iter().enumerate() {
        if a > 0 || !in_plane {
            lo[a] = lo[a].saturating_sub(limit as usize);
            hi[a] = (hi[a] + limit as usize).min(n);
        }
    }
    let [bz, bx, by] = [0, 1, 2].map(|a| hi[a] - lo[a]);
    let start = |l: usize| ((lo[0] + l / bx) * nx + lo[1] + l % bx) * ny + lo[2];

    // The city-block distance is separable: one pass each way per axis.
    let mut dist = vec![FAR; bz * bx * by];
    for (l, line) in dist.chunks_exact_mut(by).enumerate() {
        let from = start(l);
        let mut d = FAR;
        for (y, v) in line.iter_mut().enumerate() {
            d = if seed(from + y) {
                0
            } else {
                d.saturating_add(1)
            };
            *v = d;
        }
        for v in line.iter_mut().rev() {
            d = d.saturating_add(1).min(*v);
            *v = d;
        }
    }
    let mut sweep = |block: usize, stride: usize| {
        for block in dist.chunks_exact_mut(block) {
            for i in 1..block.len() / stride {
                let (before, here) = block.split_at_mut(i * stride);
                relax(&mut here[..stride], &before[(i - 1) * stride..]);
            }
            for i in (1..block.len() / stride).rev() {
                let (before, here) = block.split_at_mut(i * stride);
                relax(&mut before[(i - 1) * stride..], &here[..stride]);
            }
        }
    };
    sweep(bx * by, by);
    if !in_plane {
        sweep(bz * bx * by, bx * by);
    }
    for (l, line) in dist.chunks_exact(by).enumerate() {
        for (n, &d) in near[start(l)..].iter_mut().zip(line) {
            *n = d <= limit;
        }
    }
    near
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count(points: &[[usize; 3]], conn: Connectivity) -> usize {
        let mut data = vec![0u8; 27];
        for [z, x, y] in points {
            data[z * 9 + x * 3 + y] = 1;
        }
        Components::new(&data, [3, 3, 3], conn, |v| v == 1)
            .sizes
            .len()
    }

    #[test]
    fn connectivity() {
        use Connectivity::*;
        let face = [[0, 0, 0], [1, 0, 0]];
        let edge = [[0, 0, 1], [1, 1, 1]];
        let edge_y = [[0, 0, 1], [1, 0, 0]];
        let corner = [[0, 0, 2], [1, 1, 1]];
        for (points, want) in [
            (face, [1, 1, 1]),
            (edge, [2, 1, 1]),
            (edge_y, [2, 1, 1]),
            (corner, [2, 2, 1]),
        ] {
            let got = [Faces, Edges, Corners].map(|c| count(&points, c));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn branches_merge_into_one_component() {
        #[rustfmt::skip]
        let u = [1, 0, 1, 0, 1,
                 1, 0, 1, 0, 1,
                 1, 1, 1, 1, 1];
        let c = Components::new(&u, [1, 3, 5], Connectivity::Faces, |v| v == 1);
        assert_eq!(c.sizes, [11]);
    }

    #[test]
    fn dilation_is_a_city_block_ball() {
        let near = dilate([5, 5, 5], false, 2, |i| i == 62);
        assert_eq!(near.iter().filter(|&&b| b).count(), 25);
        let near = dilate([5, 5, 5], true, 2, |i| i == 62);
        assert_eq!(near.iter().filter(|&&b| b).count(), 13);
        assert!(dilate([2, 3, 3], false, 0, |i| i == 0).iter().all(|&b| b));
        assert!(!dilate([2, 3, 3], false, 0, |_| false).iter().any(|&b| b));
    }
}
