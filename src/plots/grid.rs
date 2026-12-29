//! Scattered mass points onto a regular grid: linear interpolation over a Delaunay triangulation of the points (as
//! matplotlib's `LinearTriInterpolator` and ROOT's `TGraph2D` do). Grid points outside the triangulation, or in a
//! triangle with a missing value, are NaN.

use std::ops::Range;

use super::canvas::min_max;

/// The indices of the axis values within `pad` of [lo, hi]; all of them if the axis does not ascend.
fn near(axis: &[f64], (lo, hi): (f64, f64), pad: f64) -> Range<usize> {
    if !axis.is_sorted() {
        return 0..axis.len();
    }
    let start = axis.partition_point(|&v| v < lo - pad);
    start..axis.partition_point(|&v| v <= hi + pad)
}

/// Whether the points lie on one line (the rank of their scatter matrix is below 2).
pub fn collinear(points: &[(f64, f64)]) -> bool {
    let n = points.len() as f64;
    let mx = points.iter().map(|p| p.0).sum::<f64>() / n;
    let my = points.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (x, y) in points {
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
        sxy += (x - mx) * (y - my);
    }
    sxx * syy - sxy * sxy <= 1e-12 * (sxx + syy).powi(2)
}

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
        let (min_x, max_x) = min_max(points.iter().map(|p| p.0));
        let (min_y, max_y) = min_max(points.iter().map(|p| p.1));
        let span = (max_x - min_x).max(max_y - min_y).max(1.0);
        let eps = 1e-10 * span * span; // tolerance on twice the signed areas
        let pad = 1e-9 * span;
        let nx = gx.len();
        let mut cells: Vec<Option<([usize; 3], [f64; 3])>> = vec![None; nx * gy.len()];
        for t in &triangles {
            let [a, b, c] = t.map(|i| points[i]);
            let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1);
            if area.abs() <= eps {
                continue;
            }
            let tol = eps / area.abs();
            // `VAL-17`: only the grid points around the triangle
            let columns = near(gx, min_max([a.0, b.0, c.0]), pad);
            for j in near(gy, min_max([a.1, b.1, c.1]), pad) {
                for i in columns.clone() {
                    let cell = &mut cells[j * nx + i];
                    if cell.is_some() {
                        continue;
                    }
                    let (x, y) = (gx[i], gy[j]);
                    let wa = ((b.0 - x) * (c.1 - y) - (c.0 - x) * (b.1 - y)) / area;
                    let wb = ((c.0 - x) * (a.1 - y) - (a.0 - x) * (c.1 - y)) / area;
                    let wc = 1.0 - wa - wb;
                    if wa >= -tol && wb >= -tol && wc >= -tol {
                        *cell = Some((*t, [wa, wb, wc]));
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
        let lines = crate::multidim::extract_contours_from_grid(&gx, &gy, &f, 10.0);
        assert_eq!(lines.len(), 1);
        for (x, y) in &lines[0] {
            assert!((x + 2.0 * y - 10.0).abs() < 1e-9);
        }
    }
}
