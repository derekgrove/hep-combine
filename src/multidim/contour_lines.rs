//! Lines of constant height through a grid of values (marching squares).

use std::collections::HashMap;

/// An edge between two neighbouring points of the grid: whether it is horizontal, and its lower left end.
type Edge = (bool, usize, usize);

/// Count non-finite (`NaN` / `±inf`) cells in a 2D `two_delta_nll` grid before marching-squares
/// contour extraction (`TOY-18`).
pub fn count_nan_grid_cells(two_delta_nll: &[f64]) -> usize {
    two_delta_nll.iter().filter(|z| !z.is_finite()).count()
}

/// Extract marching-squares iso-contours where `two_delta_nll` (row-major `j * xs.len() + i`) equals `level`.
///
/// Cells with any non-finite corner are skipped; saddle cells are disambiguated by the 4-corner mean. Closed contours
/// repeat their starting vertex at the end.
pub fn extract_contours_from_grid(
    xs: &[f64],
    ys: &[f64],
    two_delta_nll: &[f64],
    level: f64,
) -> Vec<Vec<(f64, f64)>> {
    let (nx, ny) = (xs.len(), ys.len());
    if nx < 2 || ny < 2 || two_delta_nll.len() != nx * ny || !level.is_finite() {
        return Vec::new();
    }
    let at = |i: usize, j: usize| two_delta_nll[j * nx + i];
    let mut segments: Vec<(Edge, Edge)> = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let corners = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if corners.iter().all(|z| z.is_finite()) {
                segments.extend(cell_segments(corners, level, i, j).into_iter().flatten());
            }
        }
    }
    let crossing = |(horizontal, i, j): Edge| {
        let (i2, j2) = if horizontal { (i + 1, j) } else { (i, j + 1) };
        let (a, b) = (at(i, j), at(i2, j2));
        let t = if (b - a).abs() <= 1e-30 {
            0.5
        } else {
            ((level - a) / (b - a)).clamp(0.0, 1.0)
        };
        (xs[i] + t * (xs[i2] - xs[i]), ys[j] + t * (ys[j2] - ys[j]))
    };
    join(&segments)
        .into_iter()
        .map(|line| line.into_iter().map(crossing).collect())
        .collect()
}

/// The lines through one cell, between the edges where the level is crossed. The corners go around the cell from
/// (i, j).
fn cell_segments(corners: [f64; 4], level: f64, i: usize, j: usize) -> [Option<(Edge, Edge)>; 2] {
    let [bottom, right, top, left] = [
        (true, i, j),
        (false, i + 1, j),
        (true, i, j + 1),
        (false, i, j),
    ];
    let above = corners.map(|z| z >= level);
    let is_crossed = |k: usize| above[k] != above[(k + 1) % 4];
    let edges = [bottom, right, top, left];
    let mut crossed = (0..4).filter(|&k| is_crossed(k)).map(|k| edges[k]);
    match (crossed.next(), crossed.next(), crossed.next()) {
        (Some(from), Some(to), None) => [Some((from, to)), None],
        (Some(_), Some(_), Some(_)) => {
            // a saddle: the mean decides which corners connect
            let centre_is_above = 0.25 * corners.iter().sum::<f64>() >= level;
            if centre_is_above == above[0] {
                [Some((bottom, right)), Some((top, left))]
            } else {
                [Some((left, bottom)), Some((right, top))]
            }
        }
        _ => [None, None],
    }
}

/// Join segments that share an edge into lines.
fn join(segments: &[(Edge, Edge)]) -> Vec<Vec<Edge>> {
    let mut at_edge: HashMap<Edge, Vec<usize>> = HashMap::new();
    for (k, &(from, to)) in segments.iter().enumerate() {
        at_edge.entry(from).or_default().push(k);
        at_edge.entry(to).or_default().push(k);
    }
    let mut used = vec![false; segments.len()];
    // the edges reached from `end` on, over segments that no line has used yet
    let follow = |mut end: Edge, used: &mut Vec<bool>| {
        let mut path = Vec::new();
        while let Some(k) = at_edge[&end].iter().copied().find(|&k| !used[k]) {
            used[k] = true;
            let (from, to) = segments[k];
            end = if from == end { to } else { from };
            path.push(end);
        }
        path
    };
    let mut lines = Vec::new();
    for (k, &(from, to)) in segments.iter().enumerate() {
        if used[k] {
            continue;
        }
        used[k] = true;
        let after = follow(to, &mut used);
        let mut line = follow(from, &mut used);
        line.reverse();
        line.extend([from, to]);
        line.extend(after);
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marching_squares_recovers_circle() {
        let n = 41;
        let xs: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * i as f64 / (n - 1) as f64)
            .collect();
        let ys = xs.clone();
        let mut z = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                z[j * n + i] = xs[i] * xs[i] + ys[j] * ys[j];
            }
        }
        let loops = extract_contours_from_grid(&xs, &ys, &z, 1.0);
        assert_eq!(loops.len(), 1);
        assert!(loops[0].len() > 20);
        for &(x, y) in &loops[0] {
            let r = (x * x + y * y).sqrt();
            assert!((r - 1.0).abs() < 0.01, "expected unit circle, got r={r}");
        }
    }
}
