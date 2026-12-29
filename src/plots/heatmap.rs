//! Colour maps of a quantity on a regular grid, and their colour bar.

use super::axes::Axes;
use super::canvas::Canvas;
use super::viridis;

/// The edges of cells centred on the grid points `g`.
fn cell_edges(g: &[f64]) -> Vec<f64> {
    let last = g.len() - 1;
    let mut edges = vec![g[0] - 0.5 * (g[1] - g[0])];
    edges.extend(g.windows(2).map(|w| 0.5 * (w[0] + w[1])));
    edges.push(g[last] + 0.5 * (g[last] - g[last - 1]));
    edges
}

/// Render values `z` at `(gx[i], gy[j])` (stored in row-major order `j * gx.len() + i`) as colored
/// cells mapped through `norm(z)` in `[0, 1]`. Adjacent cells with the same color are merged into a
/// single rectangle, and non-finite cells are omitted.
pub fn heat_map(
    canvas: &mut Canvas,
    ax: &Axes,
    (gx, gy): (&[f64], &[f64]),
    z: &[f64],
    norm: impl Fn(f64) -> f64,
) {
    if gx.len() < 2 || gy.len() < 2 {
        return;
    }
    let (ex, ey) = (cell_edges(gx), cell_edges(gy));
    for (j, row) in z.chunks(gx.len()).enumerate() {
        let (top, bottom) = (ax.py(ey[j + 1]), ax.py(ey[j]));
        let colors: Vec<Option<[u8; 3]>> = row
            .iter()
            .map(|v| v.is_finite().then(|| viridis::rgb(norm(*v))))
            .collect();
        let mut start = 0;
        for run in colors.chunk_by(|a, b| a == b) {
            let end = start + run.len();
            if let Some(color) = run[0].map(viridis::hex) {
                let (left, right) = (ax.px(ex[start]), ax.px(ex[end]));
                canvas.rect(left, top, right - left, bottom - top, &color, 1.0, true);
            }
            start = end;
        }
    }
}

/// `steps` equal rectangles that fill `bar` from the bottom up, in the colours of `color`.
pub fn color_bar(canvas: &mut Canvas, bar: &Axes, steps: usize, color: impl Fn(usize) -> String) {
    let edge = |i: usize| bar.top + bar.height * (1.0 - i as f64 / steps as f64);
    for i in 0..steps {
        let (top, bottom) = (edge(i + 1), edge(i));
        canvas.rect(bar.left, top, bar.width, bottom - top, &color(i), 1.0, true);
    }
    bar.frame(canvas);
}
