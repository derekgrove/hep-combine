//! Scattered mass points onto a regular grid, and contour lines on the grid.
//!
//! - Interpolation: linear over a Delaunay triangulation of the points (as matplotlib's `LinearTriInterpolator` and
//!   ROOT's `TGraph2D` do); grid points outside the triangulation, or in a triangle with a missing value, are NaN.
//! - Contours: marching squares at one level, cells with a NaN corner skipped, saddles decided by the cell's mean,
//!   the segments joined into lines.

use std::collections::HashMap;

/// A Delaunay triangulation of points, located once for every point of a grid.
pub struct TriGrid {
    /// For each grid point (row-major, y outer): its triangle's three vertices and barycentric weights.
    cells: Vec<Option<([usize; 3], [f64; 3])>>,
}

impl TriGrid {
    /// Triangulate `points` and locate every grid point (gx[i], gy[j]), stored as j * gx.len() + i.
    pub fn new(points: &[(f64, f64)], gx: &[f64], gy: &[f64]) -> Self {
        let pts: Vec<delaunator::Point> = points
            .iter()
            .map(|&(x, y)| delaunator::Point { x, y })
            .collect();
        let tri = delaunator::triangulate(&pts);
        let triangles: Vec<[usize; 3]> = tri
            .triangles
            .chunks(3)
            .map(|t| [t[0], t[1], t[2]])
            .collect();
        // `VAL-23`: O(n) min/max span instead of O(n^2) pairwise loop.
        let span = if points.is_empty() {
            1.0
        } else {
            let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut min_y, mut max_y) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(x, y) in points {
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
            (max_x - min_x).max(max_y - min_y).max(1.0)
        };
        let eps = 1e-10 * span * span; // tolerance on twice the signed areas
        let nx = gx.len();
        let ny = gy.len();
        let mut cells: Vec<Option<([usize; 3], [f64; 3])>> = vec![None; nx * ny];
        if nx == 0 || ny == 0 {
            return TriGrid { cells };
        }
        // `VAL-17`: per-triangle bounding-box rasterization for sorted axes (O(sum bbox_area)
        // instead of O(nx * ny * n_triangles)).
        let gx_sorted = gx.windows(2).all(|w| w[0] <= w[1]);
        let gy_sorted = gy.windows(2).all(|w| w[0] <= w[1]);
        if gx_sorted && gy_sorted {
            let pad = 1e-9 * span;
            for t in &triangles {
                let [a, b, c] = t.map(|i| points[i]);
                let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
                if area.abs() <= eps {
                    continue;
                }
                let tol = eps / area.abs();
                let bx_lo = a.0.min(b.0).min(c.0);
                let bx_hi = a.0.max(b.0).max(c.0);
                let by_lo = a.1.min(b.1).min(c.1);
                let by_hi = a.1.max(b.1).max(c.1);
                let i_start = gx.partition_point(|&x| x < bx_lo - pad);
                let i_end = gx.partition_point(|&x| x <= bx_hi + pad);
                let j_start = gy.partition_point(|&y| y < by_lo - pad);
                let j_end = gy.partition_point(|&y| y <= by_hi + pad);
                for (j, &y) in gy.iter().enumerate().take(j_end).skip(j_start) {
                    let row = j * nx;
                    for (i, &x) in gx.iter().enumerate().take(i_end).skip(i_start) {
                        if cells[row + i].is_some() {
                            continue;
                        }
                        let wa = ((b.0 - x) * (c.1 - y) - (c.0 - x) * (b.1 - y)) / area;
                        let wb = ((c.0 - x) * (a.1 - y) - (a.0 - x) * (c.1 - y)) / area;
                        let wc = 1.0 - wa - wb;
                        if wa >= -tol && wb >= -tol && wc >= -tol {
                            cells[row + i] = Some((*t, [wa, wb, wc]));
                        }
                    }
                }
            }
        } else {
            for (j, &y) in gy.iter().enumerate() {
                let row = j * nx;
                for (i, &x) in gx.iter().enumerate() {
                    for t in &triangles {
                        let [a, b, c] = t.map(|idx| points[idx]);
                        let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
                        if area.abs() <= eps {
                            continue;
                        }
                        let wa = ((b.0 - x) * (c.1 - y) - (c.0 - x) * (b.1 - y)) / area;
                        let wb = ((c.0 - x) * (a.1 - y) - (a.0 - x) * (c.1 - y)) / area;
                        let wc = 1.0 - wa - wb;
                        let tol = eps / area.abs();
                        if wa >= -tol && wb >= -tol && wc >= -tol {
                            cells[row + i] = Some((*t, [wa, wb, wc]));
                            break;
                        }
                    }
                }
            }
        }
        TriGrid { cells }
    }

    /// The values `z` (one per point) interpolated onto the grid.
    pub fn interpolate(&self, z: &[f64]) -> Vec<f64> {
        self.cells
            .iter()
            .map(|cell| match cell {
                Some((t, w)) => w[0] * z[t[0]] + w[1] * z[t[1]] + w[2] * z[t[2]],
                None => f64::NAN,
            })
            .collect()
    }
}

/// The lines where `f` (on the grid gx x gy, row-major, y outer) crosses `level`, in data coordinates.
pub fn contour(f: &[f64], gx: &[f64], gy: &[f64], level: f64) -> Vec<Vec<(f64, f64)>> {
    let nx = gx.len();
    let at = |i: usize, j: usize| f[j * nx + i];
    // a crossing point lives on an edge: (horizontal?, i, j) of its lower-left end
    type Edge = (bool, usize, usize);
    let point = |e: Edge| -> (f64, f64) {
        let (horizontal, i, j) = e;
        let (i2, j2) = if horizontal { (i + 1, j) } else { (i, j + 1) };
        let (a, b) = (at(i, j), at(i2, j2));
        let t = (level - a) / (b - a);
        (gx[i] + t * (gx[i2] - gx[i]), gy[j] + t * (gy[j2] - gy[j]))
    };
    let mut segments: Vec<(Edge, Edge)> = Vec::new();
    for j in 0..gy.len().saturating_sub(1) {
        for i in 0..nx.saturating_sub(1) {
            let v = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if v.iter().any(|v| v.is_nan()) {
                continue;
            }
            let above: Vec<bool> = v.iter().map(|&v| v >= level).collect();
            // edges in order: bottom, right, top, left
            let edges: [Edge; 4] = [
                (true, i, j),
                (false, i + 1, j),
                (true, i, j + 1),
                (false, i, j),
            ];
            let crossed: Vec<usize> = (0..4).filter(|&k| above[k] != above[(k + 1) % 4]).collect();
            match crossed.len() {
                2 => segments.push((edges[crossed[0]], edges[crossed[1]])),
                4 => {
                    // a saddle: the mean decides which corners connect
                    let centre_above = v.iter().sum::<f64>() / 4.0 >= level;
                    if centre_above == above[0] {
                        segments.push((edges[0], edges[1]));
                        segments.push((edges[2], edges[3]));
                    } else {
                        segments.push((edges[3], edges[0]));
                        segments.push((edges[1], edges[2]));
                    }
                }
                _ => {}
            }
        }
    }
    // join the segments into lines through their shared edges
    let mut by_edge: HashMap<Edge, Vec<usize>> = HashMap::new();
    for (k, (a, b)) in segments.iter().enumerate() {
        by_edge.entry(*a).or_default().push(k);
        by_edge.entry(*b).or_default().push(k);
    }
    let mut used = vec![false; segments.len()];
    let mut lines = Vec::new();
    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![segments[start].0, segments[start].1];
        for forward in [true, false] {
            loop {
                let end = if forward {
                    chain[chain.len() - 1]
                } else {
                    chain[0]
                };
                let next = by_edge[&end].iter().copied().find(|&k| !used[k]);
                let Some(k) = next else { break };
                used[k] = true;
                let (a, b) = segments[k];
                let other = if a == end { b } else { a };
                if forward {
                    chain.push(other);
                } else {
                    chain.insert(0, other);
                }
            }
        }
        lines.push(chain.into_iter().map(point).collect());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_data_is_reproduced_and_contoured() {
        // z = x + 2 y on a triangulated square: exact inside, NaN outside
        let pts = [
            (0.0, 0.0),
            (10.0, 0.0),
            (0.0, 10.0),
            (10.0, 10.0),
            (4.0, 6.0),
        ];
        let z: Vec<f64> = pts.iter().map(|p| p.0 + 2.0 * p.1).collect();
        let gx: Vec<f64> = (0..=12).map(|i| i as f64).collect();
        let gy = gx.clone();
        let tg = TriGrid::new(&pts, &gx, &gy);
        let f = tg.interpolate(&z);
        assert!((f[3 * 13 + 7] - 13.0).abs() < 1e-12);
        assert!(f[11].is_nan());
        let lines = contour(&f, &gx, &gy, 10.0);
        assert_eq!(lines.len(), 1);
        for (x, y) in &lines[0] {
            assert!((x + 2.0 * y - 10.0).abs() < 1e-9);
        }
    }
}
