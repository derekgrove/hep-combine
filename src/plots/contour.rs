//! Native zero-ROOT 2D profile-likelihood contour plotter (PNG / SVG / PDF, `G2.02`).
//!
//! Draws a smooth viridis $-2\Delta\ln L$ heatmap with colorbar, solid 68% CL and dashed 95% CL
//! confidence contours (using exact [`crate::multidim::Contour2DLevel`] curves when present or `grid::contour` over
//! a smoothly interpolated grid), best-fit crosshair marker, optional Standard Model 5-pointed star,
//! and collision-avoiding legend.

use std::path::Path;

use super::axes::{
    auto_ticks, draw_ticks, grid, labelled, xlabel, ylabel, Axes, Scale, Side, TickStyle,
};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::grid::{contour as marching_contour, TriGrid};
use super::viridis;
use super::{cms_ticks, CMS_TEXT};
use crate::multidim::MultiDimResult;
use crate::pyfmt::g;

/// Configuration for [`plot_contour_2d`].
#[derive(Debug, Clone)]
pub struct ContourPlotOptions {
    /// Optional title placed cleanly above the axes (never overlapping CMS/lumi headers).
    pub title: Option<String>,
    /// Optional x-axis label override (defaults to `result.poi_names[0]`).
    pub xlabel: Option<String>,
    /// Optional y-axis label override (defaults to `result.poi_names[1]`).
    pub ylabel: Option<String>,
    /// Upper cap of the $-2\Delta\ln L$ viridis color scale (default: `10.0`).
    pub zmax: f64,
    /// Contour levels as `(two_delta_nll, label, dashed)`.
    /// Default: `[(2.2957, "68% CL", false), (5.9915, "95% CL", true)]` (solid 68%, dashed 95%).
    pub levels: Vec<(f64, String, bool)>,
    /// Draw the viridis $-2\Delta\ln L$ heatmap and colorbar behind the contours (default: `true`).
    pub show_heatmap: bool,
    /// Optional Standard Model (or reference theory) point `(x, y)` drawn as a crimson 5-pointed star.
    pub sm_point: Option<(f64, f64)>,
    /// Optional integrated luminosity / energy header (e.g. `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi: Option<String>,
    /// Optional CMS header override (`None` = `CMS Preliminary`, `Some("")` = omit header, `VAL-13`).
    pub cms_label: Option<String>,
    /// Optional annotation badge placed inside the plot opposite the legend.
    pub note: Option<String>,
}

impl Default for ContourPlotOptions {
    fn default() -> Self {
        ContourPlotOptions {
            title: None,
            xlabel: None,
            ylabel: None,
            zmax: 10.0,
            levels: vec![
                (2.2957, "68% CL".into(), false),
                (5.9915, "95% CL".into(), true),
            ],
            show_heatmap: true,
            sm_point: None,
            lumi: None,
            cms_label: None,
            note: None,
        }
    }
}

/// One contour level rendered by [`plot_contour_2d`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlottedContour {
    /// $-2\Delta\ln L$ threshold level.
    pub level: f64,
    /// Legend label (e.g. `"68% CL"`).
    pub label: String,
    /// Whether this contour was drawn dashed (`true`) or solid (`false`).
    pub dashed: bool,
    /// Extracted polylines `(x, y)` in data coordinates.
    pub loops: Vec<Vec<(f64, f64)>>,
}

/// Summary geometry and extracted contours returned by [`plot_contour_2d`].
#[derive(Debug, Clone, PartialEq)]
pub struct ContourPlotResult {
    /// Name of the x-axis POI (`result.poi_names[0]`).
    pub x_name: String,
    /// Name of the y-axis POI (`result.poi_names[1]`).
    pub y_name: String,
    /// Global best-fit `(x, y)` coordinate.
    pub best_fit: (f64, f64),
    /// Plotted x-axis `(min, max)` domain.
    pub x_range: (f64, f64),
    /// Plotted y-axis `(min, max)` domain.
    pub y_range: (f64, f64),
    /// Colorbar maximum `zmax`.
    pub zmax: f64,
    /// Contours drawn for every entry in `opts.levels`.
    pub contours: Vec<PlottedContour>,
    /// Diagnostic warnings (e.g. coarse grid where a contour spans fewer than 5 grid cells per axis, `VAL-21`).
    pub warnings: Vec<String>,
}

/// Bilinearly resample a regular grid `raw_z[iy * nx + ix]` (row-major, y outer) onto `(gx, gy)`.
fn bilinear_resample(
    raw_xs: &[f64],
    raw_ys: &[f64],
    raw_z: &[f64],
    gx: &[f64],
    gy: &[f64],
) -> Vec<f64> {
    let nx = raw_xs.len();
    let locate = |arr: &[f64], v: f64| -> (usize, usize, f64) {
        if v <= arr[0] {
            return (0, 0, 0.0);
        }
        let last = arr.len() - 1;
        if v >= arr[last] {
            return (last, last, 0.0);
        }
        let pos = arr.partition_point(|&a| a < v);
        let i0 = pos.saturating_sub(1).min(last - 1);
        let i1 = i0 + 1;
        let denom = arr[i1] - arr[i0];
        let t = if denom.abs() > 1e-30 {
            ((v - arr[i0]) / denom).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (i0, i1, t)
    };

    let mut out = Vec::with_capacity(gx.len() * gy.len());
    for &y in gy {
        let (j0, j1, ty) = locate(raw_ys, y);
        for &x in gx {
            let (i0, i1, tx) = locate(raw_xs, x);
            let z00 = raw_z[j0 * nx + i0];
            let z10 = raw_z[j0 * nx + i1];
            let z01 = raw_z[j1 * nx + i0];
            let z11 = raw_z[j1 * nx + i1];
            let val = if z00.is_finite() && z10.is_finite() && z01.is_finite() && z11.is_finite() {
                let a = z00 * (1.0 - tx) + z10 * tx;
                let b = z01 * (1.0 - tx) + z11 * tx;
                a * (1.0 - ty) + b * ty
            } else {
                // Nearest finite corner fallback if only partial cell corners converged
                let corners = [
                    (z00, (1.0 - tx) * (1.0 - ty)),
                    (z10, tx * (1.0 - ty)),
                    (z01, (1.0 - tx) * ty),
                    (z11, tx * ty),
                ];
                let mut sum_w = 0.0;
                let mut sum_v = 0.0;
                for (zc, wc) in corners {
                    if zc.is_finite() {
                        sum_w += wc;
                        sum_v += wc * zc;
                    }
                }
                if sum_w > 0.25 {
                    sum_v / sum_w
                } else {
                    f64::NAN
                }
            };
            out.push(val);
        }
    }
    out
}

/// Build uniform 1D axis samples of length `n` spanning `[lo, hi]`.
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![0.5 * (lo + hi)];
    }
    (0..n)
        .map(|i| {
            if i + 1 == n {
                hi
            } else {
                lo + (hi - lo) * (i as f64 / (n - 1) as f64)
            }
        })
        .collect()
}

/// Evaluate a 1D not-a-knot cubic spline through `(xs, ys)` at every point in `targets`.
fn eval_not_a_knot_1d(xs: &[f64], ys: &[f64], targets: &[f64]) -> Option<Vec<f64>> {
    let n = xs.len();
    if n < 2 || ys.len() != n {
        return None;
    }
    let h: Vec<f64> = xs.windows(2).map(|w| w[1] - w[0]).collect();
    if h.iter().any(|&hi| hi <= 0.0 || !hi.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let delta: Vec<f64> = (0..n - 1).map(|i| (ys[i + 1] - ys[i]) / h[i]).collect();

    let (a, b, c, d): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = if n == 2 {
        (vec![ys[0]], vec![delta[0]], vec![0.0], vec![0.0])
    } else if n == 3 {
        let c0 = (delta[1] - delta[0]) / (h[0] + h[1]);
        (
            vec![ys[0], ys[1]],
            vec![delta[0] - c0 * h[0], delta[0] + c0 * h[0]],
            vec![c0, c0],
            vec![0.0, 0.0],
        )
    } else {
        let k = n - 2;
        let mut lower = vec![0.0; k];
        let mut diag = vec![0.0; k];
        let mut upper = vec![0.0; k];
        let mut rhs = vec![0.0; k];
        for j in 0..k {
            let i = j + 1;
            rhs[j] = 6.0 * (delta[i] - delta[i - 1]);
            if j == 0 {
                diag[0] = (h[0] + h[1]) * (h[0] + 2.0 * h[1]) / h[1];
                upper[0] = (h[1] * h[1] - h[0] * h[0]) / h[1];
            } else if j == k - 1 {
                lower[j] = (h[n - 3] * h[n - 3] - h[n - 2] * h[n - 2]) / h[n - 3];
                diag[j] = (h[n - 3] + h[n - 2]) * (2.0 * h[n - 3] + h[n - 2]) / h[n - 3];
            } else {
                lower[j] = h[i - 1];
                diag[j] = 2.0 * (h[i - 1] + h[i]);
                upper[j] = h[i];
            }
        }
        // Thomas tridiagonal solve
        let mut cp = vec![0.0; k];
        let mut dp = vec![0.0; k];
        if diag[0].abs() < 1e-15 {
            return None;
        }
        cp[0] = upper[0] / diag[0];
        dp[0] = rhs[0] / diag[0];
        for i in 1..k {
            let denom = diag[i] - lower[i] * cp[i - 1];
            if denom.abs() < 1e-15 || !denom.is_finite() {
                return None;
            }
            cp[i] = if i + 1 < k { upper[i] / denom } else { 0.0 };
            dp[i] = (rhs[i] - lower[i] * dp[i - 1]) / denom;
        }
        let mut inner = vec![0.0; k];
        inner[k - 1] = dp[k - 1];
        for i in (0..k - 1).rev() {
            inner[i] = dp[i] - cp[i] * inner[i + 1];
        }
        let mut m = vec![0.0; n];
        m[1..n - 1].copy_from_slice(&inner);
        m[0] = ((h[0] + h[1]) * m[1] - h[0] * m[2]) / h[1];
        m[n - 1] = ((h[n - 3] + h[n - 2]) * m[n - 2] - h[n - 2] * m[n - 3]) / h[n - 3];

        let mut a = Vec::with_capacity(n - 1);
        let mut b = Vec::with_capacity(n - 1);
        let mut c = Vec::with_capacity(n - 1);
        let mut d = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            a.push(ys[i]);
            b.push(delta[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0);
            c.push(0.5 * m[i]);
            d.push((m[i + 1] - m[i]) / (6.0 * h[i]));
        }
        (a, b, c, d)
    };

    let last = n - 1;
    let mut out = Vec::with_capacity(targets.len());
    for &x in targets {
        let clamped = x.clamp(xs[0], xs[last]);
        let idx = xs
            .partition_point(|&xi| xi < clamped)
            .saturating_sub(1)
            .min(last - 1);
        let t = clamped - xs[idx];
        let v = ((d[idx] * t + c[idx]) * t + b[idx]) * t + a[idx];
        if !v.is_finite() {
            return None;
        }
        out.push(v);
    }
    Some(out)
}

/// Tensor-product not-a-knot bicubic spline resampling of a complete finite regular grid (`VAL-21`),
/// reproducing quadratic 2D likelihood bowls smoothly without bilinear diamond artifacts.
/// Returns `None` if any grid node is non-finite or spline overshoots severely (falling back to bilinear).
fn bicubic_resample(
    raw_xs: &[f64],
    raw_ys: &[f64],
    raw_z: &[f64],
    gx: &[f64],
    gy: &[f64],
) -> Option<Vec<f64>> {
    let (nx, ny) = (raw_xs.len(), raw_ys.len());
    if nx < 3 || ny < 3 || raw_z.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let min_raw = raw_z.iter().copied().fold(f64::INFINITY, f64::min);
    let max_raw = raw_z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut mid = Vec::with_capacity(ny);
    for j in 0..ny {
        let row = &raw_z[j * nx..(j + 1) * nx];
        mid.push(eval_not_a_knot_1d(raw_xs, row, gx)?);
    }
    let fnx = gx.len();
    let fny = gy.len();
    let mut out = vec![0.0; fnx * fny];
    let mut col_in = vec![0.0; ny];
    for ix in 0..fnx {
        for j in 0..ny {
            col_in[j] = mid[j][ix];
        }
        let col_out = eval_not_a_knot_1d(raw_ys, &col_in, gy)?;
        for iy in 0..fny {
            let v = col_out[iy];
            // Reject pathological Runge overshoot far outside the raw surface range
            if v < min_raw - 0.5 * (max_raw - min_raw).max(1.0) - 2.0 {
                return None;
            }
            out[iy * fnx + ix] = v.max(0.0);
        }
    }
    Some(out)
}

/// Regular 2D display grid ready for heatmap and contour rendering.
struct DisplayField {
    gx: Vec<f64>,
    gy: Vec<f64>,
    z: Vec<f64>,
    x_range: (f64, f64),
    y_range: (f64, f64),
    /// Raw underlying scan grid spacing `(dx, dy)` for coarse-contour resolution checks (`VAL-21`).
    raw_step: Option<(f64, f64)>,
}

/// Build the regular 2D $-2\Delta\ln L$ display field from `result`.
fn build_display_field(result: &MultiDimResult) -> Result<DisplayField, String> {
    // Path A: Complete regular 2D grid directly from MultiDimAlgo::Grid or MultiDimAlgo::Contour2D
    if let Some(grid_meta) = &result.grid {
        if grid_meta.complete && grid_meta.axes.len() == 2 {
            let raw_xs = &grid_meta.axes[0];
            let raw_ys = &grid_meta.axes[1];
            let (nx, ny) = (raw_xs.len(), raw_ys.len());
            if nx >= 2 && ny >= 2 && result.points.len() == 1 + nx * ny {
                let mut raw_z = vec![f64::NAN; nx * ny];
                // Grid points are stored dim-0 (x) outer, dim-1 (y) inner
                for (flat, pt) in result.points[1..].iter().enumerate() {
                    let ix = flat / ny;
                    let iy = flat % ny;
                    if pt.converged && pt.delta_nll.is_finite() {
                        raw_z[iy * nx + ix] = (2.0 * pt.delta_nll).max(0.0);
                    }
                }
                let x_range = (raw_xs[0], raw_xs[nx - 1]);
                let y_range = (raw_ys[0], raw_ys[ny - 1]);
                let raw_dx = ((x_range.1 - x_range.0) / (nx - 1) as f64).abs();
                let raw_dy = ((y_range.1 - y_range.0) / (ny - 1) as f64).abs();

                // `VAL-21`: incorporate `result.points[0]` (the global best-fit point with z = 0).
                let best_pt = result.points.first().and_then(|p| {
                    if p.converged && p.delta_nll.is_finite() && p.poi_values.len() >= 2 {
                        let (bx, by) = (p.poi_values[0], p.poi_values[1]);
                        if bx.is_finite()
                            && by.is_finite()
                            && bx >= x_range.0
                            && bx <= x_range.1
                            && by >= y_range.0
                            && by <= y_range.1
                        {
                            return Some((bx, by, (2.0 * p.delta_nll).max(0.0)));
                        }
                    }
                    None
                });
                if let Some((bx, by, z0)) = best_pt {
                    for (iy, &ry) in raw_ys.iter().enumerate() {
                        for (ix, &rx) in raw_xs.iter().enumerate() {
                            if (rx - bx).abs() <= 1e-9 * raw_dx.max(1.0)
                                && (ry - by).abs() <= 1e-9 * raw_dy.max(1.0)
                            {
                                let slot = &mut raw_z[iy * nx + ix];
                                *slot = if slot.is_finite() { slot.min(z0) } else { z0 };
                            }
                        }
                    }
                }

                let (gx, gy, mut z) = if nx >= 100 && ny >= 100 {
                    (raw_xs.clone(), raw_ys.clone(), raw_z)
                } else {
                    let target_n = 120usize;
                    let gx = linspace(x_range.0, x_range.1, target_n);
                    let gy = linspace(y_range.0, y_range.1, target_n);
                    let z = bicubic_resample(raw_xs, raw_ys, &raw_z, &gx, &gy)
                        .unwrap_or_else(|| bilinear_resample(raw_xs, raw_ys, &raw_z, &gx, &gy));
                    (gx, gy, z)
                };

                // Anchor the resampled display surface at `points[0]` if the interpolated surface
                // still overestimates the best-fit minimum inside a coarse cell (`VAL-21`).
                if let Some((bx, by, z0)) = best_pt {
                    if raw_dx > 0.0 && raw_dy > 0.0 {
                        let z_bf = bilinear_resample(&gx, &gy, &z, &[bx], &[by])[0];
                        if z_bf.is_finite() && z0 < z_bf - 1e-9 {
                            let mut r_min = f64::INFINITY;
                            for &ry in raw_ys {
                                for &rx in raw_xs {
                                    let d = (((rx - bx) / raw_dx).powi(2)
                                        + ((ry - by) / raw_dy).powi(2))
                                    .sqrt();
                                    if d < r_min {
                                        r_min = d;
                                    }
                                }
                            }
                            if r_min > 1e-6 {
                                let radius = r_min.clamp(0.15, 0.95);
                                let diff = z0 - z_bf;
                                let fnx = gx.len();
                                for (iy, &y) in gy.iter().enumerate() {
                                    for (ix, &x) in gx.iter().enumerate() {
                                        let u = (((x - bx) / raw_dx).powi(2)
                                            + ((y - by) / raw_dy).powi(2))
                                        .sqrt()
                                            / radius;
                                        if u < 1.0 && z[iy * fnx + ix].is_finite() {
                                            let w = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
                                            z[iy * fnx + ix] =
                                                (z[iy * fnx + ix] + diff * w).max(0.0);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                return Ok(DisplayField {
                    gx,
                    gy,
                    z,
                    x_range,
                    y_range,
                    raw_step: (raw_dx > 0.0 && raw_dy > 0.0).then_some((raw_dx, raw_dy)),
                });
            }
        }
    }

    // Path B: Scattered 2D points (Random, FromFile, partial Grid slice) -> Delaunay TriGrid
    let mut sites: Vec<(f64, f64)> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    for pt in &result.points {
        if pt.poi_values.len() < 2 || !pt.converged || !pt.delta_nll.is_finite() {
            continue;
        }
        let (x, y) = (pt.poi_values[0], pt.poi_values[1]);
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let z = (2.0 * pt.delta_nll).max(0.0);
        if let Some(pos) = sites
            .iter()
            .position(|&(sx, sy)| (sx - x).abs() <= 1e-12 && (sy - y).abs() <= 1e-12)
        {
            vals[pos] = vals[pos].min(z);
        } else {
            sites.push((x, y));
            vals.push(z);
        }
    }

    if sites.len() < 3 {
        return Err(format!(
            "plot_contour_2d: need at least 3 finite 2D points to build a contour map (found {})",
            sites.len()
        ));
    }

    // Check non-collinearity (rank-2 scatter matrix)
    let n = sites.len() as f64;
    let mx = sites.iter().map(|p| p.0).sum::<f64>() / n;
    let my = sites.iter().map(|p| p.1).sum::<f64>() / n;
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for &(x, y) in &sites {
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
        sxy += (x - mx) * (y - my);
    }
    if sxx * syy - sxy * sxy <= 1e-12 * (sxx + syy).powi(2) {
        return Err("plot_contour_2d: 2D scan points are collinear; cannot triangulate".into());
    }

    let x_lo = sites.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
    let x_hi = sites.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
    let y_lo = sites.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let y_hi = sites.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);

    let gx = linspace(x_lo, x_hi, 100);
    let gy = linspace(y_lo, y_hi, 100);
    let tri = TriGrid::new(&sites, &gx, &gy);
    let z = tri.interpolate(&vals);
    let approx_n = (sites.len() as f64).sqrt().max(2.0) - 1.0;
    let approx_dx = (x_hi - x_lo) / approx_n;
    let approx_dy = (y_hi - y_lo) / approx_n;
    Ok(DisplayField {
        gx,
        gy,
        z,
        x_range: (x_lo, x_hi),
        y_range: (y_lo, y_hi),
        raw_step: (approx_dx > 0.0 && approx_dy > 0.0).then_some((approx_dx, approx_dy)),
    })
}

/// Vertices of a 5-pointed star centered at `(cx, cy)` with outer radius `r_outer` and inner radius `r_inner`.
fn star_polygon(cx: f64, cy: f64, r_outer: f64, r_inner: f64) -> Vec<(f64, f64)> {
    let mut pts = Vec::with_capacity(10);
    for i in 0..10 {
        let angle = -std::f64::consts::FRAC_PI_2 + (i as f64) * std::f64::consts::PI / 5.0;
        let r = if i % 2 == 0 { r_outer } else { r_inner };
        pts.push((cx + r * angle.cos(), cy + r * angle.sin()));
    }
    pts
}

/// Draw a bold best-fit `+` crosshair with contrasting halo at pixel `(px, py)`.
fn draw_best_fit_cross(c: &mut Canvas, px: f64, py: f64, half_len: f64, on_heatmap: bool) {
    let (halo_col, fg_col) = if on_heatmap {
        ("black", "white")
    } else {
        ("white", "black")
    };
    let halo = Stroke::solid(halo_col, 3.8).alpha(0.85);
    let fg = Stroke::solid(fg_col, 2.0);
    c.line((px - half_len, py), (px + half_len, py), &halo);
    c.line((px, py - half_len), (px, py + half_len), &halo);
    c.line((px - half_len, py), (px + half_len, py), &fg);
    c.line((px, py - half_len), (px, py + half_len), &fg);
}

/// Draw a crisp 5-pointed SM star marker at pixel `(px, py)`.
fn draw_sm_star(c: &mut Canvas, px: f64, py: f64, r_outer: f64, on_heatmap: bool) {
    let pts = star_polygon(px, py, r_outer, r_outer * 0.43);
    let outline = if on_heatmap {
        Stroke::solid("white", 1.1)
    } else {
        Stroke::solid("#7a0010", 0.9)
    };
    c.polygon(&pts, "#e63946", 1.0, Some(&outline));
}

/// Legend entry handle style.
enum LegendHandle {
    Cross,
    Star,
    Contour(Stroke),
}

/// Choose the corner of `ax` with fewest colliding plotted features for a box of size `(box_w, box_h)`.
/// Returns `(box_left, box_top, corner_index)` where `0 = upper-right, 1 = upper-left, 2 = lower-right, 3 = lower-left`.
fn choose_corner(
    ax: &Axes,
    box_w: f64,
    box_h: f64,
    margin: f64,
    obstacles: &[(f64, f64)],
) -> (f64, f64, usize) {
    let candidates = [
        (ax.right() - margin - box_w, ax.top + margin), // 0: upper-right
        (ax.left + margin, ax.top + margin),            // 1: upper-left
        (ax.right() - margin - box_w, ax.bottom() - margin - box_h), // 2: lower-right
        (ax.left + margin, ax.bottom() - margin - box_h), // 3: lower-left
    ];
    let pad = 8.0;
    let mut best_idx = 0usize;
    let mut best_score = usize::MAX;
    for (idx, &(lx, ly)) in candidates.iter().enumerate() {
        let mut score = 0usize;
        for &(ox, oy) in obstacles {
            if ox >= lx - pad && ox <= lx + box_w + pad && oy >= ly - pad && oy <= ly + box_h + pad
            {
                score += 1;
            }
        }
        if score < best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    let (lx, ly) = candidates[best_idx];
    (lx, ly, best_idx)
}

/// Render a 2D profile-likelihood contour plot (PNG, SVG, or PDF by file extension) from a 2-POI
/// [`MultiDimResult`].
pub fn plot_contour_2d(
    result: &MultiDimResult,
    out: &Path,
    opts: &ContourPlotOptions,
) -> Result<ContourPlotResult, String> {
    if result.poi_names.len() < 2 {
        return Err(format!(
            "plot_contour_2d: requires at least 2 active POIs, got {} ({:?})",
            result.poi_names.len(),
            result.poi_names
        ));
    }
    if !(opts.zmax > 0.0 && opts.zmax.is_finite()) {
        return Err(format!(
            "plot_contour_2d: zmax must be finite and > 0, got {}",
            opts.zmax
        ));
    }

    let DisplayField {
        gx,
        gy,
        z: z_fine,
        x_range,
        y_range,
        raw_step,
    } = build_display_field(result)?;
    let best_fit = result
        .best_point_2d()
        .ok_or_else(|| "plot_contour_2d: missing 2D best-fit coordinates".to_string())?;
    let x_name = result.poi_names[0].clone();
    let y_name = result.poi_names[1].clone();

    // Extract contour polylines for each requested level (preferring exact precomputed radial contours
    // from Contour2D when the threshold matches, else marching squares via grid::contour).
    let mut plotted_contours = Vec::with_capacity(opts.levels.len());
    let mut warnings = Vec::new();
    for (level, label, dashed) in &opts.levels {
        let precomputed = result
            .contours
            .iter()
            .find(|c| (c.level - *level).abs() <= 0.03 && !c.loops.is_empty());
        let (loops, from_grid) = match precomputed {
            Some(c) => (c.loops.clone(), false),
            None => (marching_contour(&z_fine, &gx, &gy, *level), true),
        };
        if from_grid {
            if let Some((raw_dx, raw_dy)) = raw_step {
                let mut cx_lo = f64::INFINITY;
                let mut cx_hi = f64::NEG_INFINITY;
                let mut cy_lo = f64::INFINITY;
                let mut cy_hi = f64::NEG_INFINITY;
                for poly in &loops {
                    for &(x, y) in poly {
                        cx_lo = cx_lo.min(x);
                        cx_hi = cx_hi.max(x);
                        cy_lo = cy_lo.min(y);
                        cy_hi = cy_hi.max(y);
                    }
                }
                if loops.is_empty() || !cx_lo.is_finite() {
                    warnings.push(format!(
                        "contour '{label}' (2*dNLL = {}): no contour crossing found on grid (grid may be too coarse or range too narrow)",
                        g(*level, 4)
                    ));
                } else {
                    let cells_x = (cx_hi - cx_lo) / raw_dx;
                    let cells_y = (cy_hi - cy_lo) / raw_dy;
                    if cells_x < 5.0 || cells_y < 5.0 {
                        warnings.push(format!(
                            "contour '{label}' (2*dNLL = {}) spans only {:.1} x {:.1} scan grid cells (< 5 cells/axis); consider a finer --points grid or --algo contour2d",
                            g(*level, 4),
                            cells_x,
                            cells_y
                        ));
                    }
                }
            }
        }
        plotted_contours.push(PlottedContour {
            level: *level,
            label: label.clone(),
            dashed: *dashed,
            loops,
        });
    }

    // Set up canvas & axes geometry
    let (fig_w, fig_h) = if opts.show_heatmap {
        (7.6, 6.2)
    } else {
        (7.0, 6.2)
    };
    let mut c = Canvas::new(fig_w, fig_h);
    let ax_rect = if opts.show_heatmap {
        [0.14, 0.14, 0.62, 0.74]
    } else {
        [0.14, 0.14, 0.80, 0.74]
    };
    let ax = Axes::at(
        &c,
        ax_rect,
        Scale::linear(x_range.0, x_range.1),
        Scale::linear(y_range.0, y_range.1),
    );
    let cax = Axes::at(
        &c,
        [0.785, 0.14, 0.032, 0.74],
        Scale::linear(0.0, 1.0),
        Scale::linear(0.0, opts.zmax),
    );

    // 1. Clipped plot interior: heatmap, subtle grid, contours, best-fit & SM markers
    ax.clip(&mut c);
    if opts.show_heatmap {
        let edges = |g: &[f64]| -> Vec<f64> {
            let mut e = vec![g[0] - 0.5 * (g[1] - g[0])];
            e.extend(g.windows(2).map(|w| 0.5 * (w[0] + w[1])));
            e.push(g[g.len() - 1] + 0.5 * (g[g.len() - 1] - g[g.len() - 2]));
            e
        };
        let (ex, ey) = (edges(&gx), edges(&gy));
        let nx = gx.len();
        let norm = |v: f64| (v / opts.zmax).clamp(0.0, 1.0);
        for j in 0..gy.len() {
            let (top, bottom) = (ax.py(ey[j + 1]), ax.py(ey[j]));
            let mut i = 0;
            while i < nx {
                let v = z_fine[j * nx + i];
                if !v.is_finite() {
                    i += 1;
                    continue;
                }
                let color = viridis::color(norm(v));
                let mut end = i + 1;
                while end < nx
                    && z_fine[j * nx + end].is_finite()
                    && viridis::color(norm(z_fine[j * nx + end])) == color
                {
                    end += 1;
                }
                let (left, right) = (ax.px(ex[i]), ax.px(ex[end]));
                c.rect(left, top, right - left, bottom - top, &color, 1.0, true);
                i = end;
            }
        }
    }

    let xticks = auto_ticks(&ax.x, ax.width, 12.5, true);
    let yticks = auto_ticks(&ax.y, ax.height, 12.5, false);
    let grid_stroke = if opts.show_heatmap {
        Stroke::dotted("white", 0.6).alpha(0.30)
    } else {
        Stroke::dotted("#888888", 0.6).alpha(0.45)
    };
    grid(&mut c, &ax, &xticks, &yticks, &grid_stroke);

    // Draw contour curves (highest levels first so 68% CL sits crisply on top)
    let heatmap_colors = ["white", "white", "#ffe066", "#ff8787"];
    let plain_colors = ["black", "#1f77b4", "#d62728", "#2ca02c"];
    let mut contour_strokes: Vec<Stroke> = Vec::with_capacity(plotted_contours.len());
    for (idx, pc) in plotted_contours.iter().enumerate() {
        let color = if opts.show_heatmap {
            heatmap_colors[idx % heatmap_colors.len()]
        } else {
            plain_colors[idx % plain_colors.len()]
        };
        let width = if pc.dashed { 2.1 } else { 2.5 };
        let stroke = if pc.dashed {
            Stroke::dashed(color, width, &[4.2, 2.4])
        } else {
            Stroke::solid(color, width)
        };
        contour_strokes.push(stroke);
    }

    for (idx, pc) in plotted_contours.iter().enumerate().rev() {
        let fg_stroke = &contour_strokes[idx];
        let under_stroke = if opts.show_heatmap {
            let mut s = if pc.dashed {
                Stroke::dashed("black", fg_stroke.width + 1.4, &[4.2, 2.4])
            } else {
                Stroke::solid("black", fg_stroke.width + 1.4)
            };
            s = s.alpha(0.45);
            Some(s)
        } else {
            None
        };
        for poly in &pc.loops {
            let px: Vec<(f64, f64)> = poly.iter().map(|&(x, y)| ax.p(x, y)).collect();
            if let Some(ref us) = under_stroke {
                c.polyline(&px, us);
            }
            c.polyline(&px, fg_stroke);
        }
    }

    // Best-fit crosshair and optional SM 5-pointed star
    let (bx_px, by_px) = ax.p(best_fit.0, best_fit.1);
    draw_best_fit_cross(&mut c, bx_px, by_px, pt(5.5), opts.show_heatmap);
    if let Some((sx, sy)) = opts.sm_point {
        let (sx_px, sy_px) = ax.p(sx, sy);
        draw_sm_star(&mut c, sx_px, sy_px, pt(6.5), opts.show_heatmap);
    }
    c.end_clip();

    // 2. Axes frame, ticks, and axis labels
    ax.frame(&mut c);
    let tstyle = cms_ticks();
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &labelled(&xticks), &tstyle);
    let left = draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &tstyle);
    let x_label = opts.xlabel.as_deref().unwrap_or(&x_name);
    let y_label = opts.ylabel.as_deref().unwrap_or(&y_name);
    xlabel(&mut c, &ax, x_label, 15.0, below);
    ylabel(&mut c, &ax, y_label, 15.0, left, false);

    // 3. Viridis colorbar (when show_heatmap is enabled)
    if opts.show_heatmap {
        for i in 0..256 {
            let y0 = cax.top + cax.height * (1.0 - (i + 1) as f64 / 256.0);
            let y1 = cax.top + cax.height * (1.0 - i as f64 / 256.0);
            let [r, g_col, b] = viridis::VIRIDIS[i];
            c.rect(
                cax.left,
                y0,
                cax.width,
                y1 - y0,
                &format!("#{r:02x}{g_col:02x}{b:02x}"),
                1.0,
                true,
            );
        }
        cax.frame(&mut c);
        let cticks = auto_ticks(&cax.y, cax.height, 12.0, false);
        let reach = draw_ticks(
            &mut c,
            &cax,
            Side::Right,
            &labelled(&cticks),
            &TickStyle::new(12.0),
        );
        ylabel(&mut c, &cax, r"$-2\Delta\mathrm{ln}\,L$", 14.5, reach, true);
    }

    // 4. Headers: CMS label, optional lumi, and non-overlapping title
    let header_y = ax.top - pt(7.0);
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    let cms_bounds = if !cms.is_empty() {
        Some(c.text(ax.left, header_y, cms, &TextStyle::new(15.0)))
    } else {
        None
    };
    let lumi_bounds = opts.lumi.as_deref().map(|lumi| {
        c.text(
            ax.right(),
            header_y,
            lumi,
            &TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline),
        )
    });
    if let Some(title) = opts.title.as_deref() {
        let title_size = 12.5;
        let (tw, _, _) = measure(title, title_size);
        let center_x = ax.left + 0.5 * ax.width;
        let left_limit = cms_bounds.map(|b| b.2 + pt(10.0)).unwrap_or(ax.left);
        let right_limit = lumi_bounds.map(|b| b.0 - pt(10.0)).unwrap_or(ax.right());
        let fits_inline = center_x - 0.5 * tw >= left_limit && center_x + 0.5 * tw <= right_limit;
        let ty = if fits_inline {
            header_y
        } else {
            ax.top - pt(26.0)
        };
        c.text(
            center_x,
            ty,
            title,
            &TextStyle::new(title_size).align(HAlign::Center, VAlign::Baseline),
        );
    }

    // 5. Collision-avoiding legend box inside `ax`
    let mut entries: Vec<(LegendHandle, String)> = Vec::new();
    entries.push((
        LegendHandle::Cross,
        format!("Best fit ({}, {})", g(best_fit.0, 3), g(best_fit.1, 3)),
    ));
    for (idx, pc) in plotted_contours.iter().enumerate() {
        // Inside the white legend box, white heatmap contours render in crisp dark slate so they're clearly visible
        let legend_stroke = if opts.show_heatmap && contour_strokes[idx].color == "white" {
            if pc.dashed {
                Stroke::dashed("#222222", 2.0, &[4.2, 2.4])
            } else {
                Stroke::solid("#222222", 2.3)
            }
        } else {
            contour_strokes[idx].clone()
        };
        entries.push((LegendHandle::Contour(legend_stroke), pc.label.clone()));
    }
    if opts.sm_point.is_some() {
        entries.push((LegendHandle::Star, "SM".into()));
    }

    let leg_font = 10.5;
    let em = pt(leg_font);
    let pad = 0.65 * em;
    let handle_w = 2.0 * em;
    let gap_w = 0.65 * em;
    let row_h = 1.45 * em;
    let max_label_w = entries
        .iter()
        .map(|(_, lbl)| measure(lbl, leg_font).0)
        .fold(0.0_f64, f64::max);
    let box_w = 2.0 * pad + handle_w + gap_w + max_label_w;
    let box_h = 2.0 * pad + (entries.len() as f64) * row_h - 0.35 * em;

    let mut obstacles: Vec<(f64, f64)> = vec![(bx_px, by_px)];
    if let Some((sx, sy)) = opts.sm_point {
        obstacles.push(ax.p(sx, sy));
    }
    for pc in &plotted_contours {
        for poly in &pc.loops {
            for &(x, y) in poly {
                obstacles.push(ax.p(x, y));
            }
        }
    }

    let (leg_x, leg_y, leg_corner) = choose_corner(&ax, box_w, box_h, pt(8.0), &obstacles);
    c.rect(leg_x, leg_y, box_w, box_h, "white", 0.90, false);
    c.polyline(
        &[
            (leg_x, leg_y),
            (leg_x + box_w, leg_y),
            (leg_x + box_w, leg_y + box_h),
            (leg_x, leg_y + box_h),
            (leg_x, leg_y),
        ],
        &Stroke::solid("#555555", 0.7),
    );

    for (i, (handle, label)) in entries.iter().enumerate() {
        let cy = leg_y + pad + 0.55 * em + (i as f64) * row_h;
        let hx = leg_x + pad;
        match handle {
            LegendHandle::Cross => {
                let cx = hx + 0.5 * handle_w;
                let r = 0.42 * em;
                let s = Stroke::solid("black", 1.8);
                c.line((cx - r, cy), (cx + r, cy), &s);
                c.line((cx, cy - r), (cx, cy + r), &s);
            }
            LegendHandle::Star => {
                let cx = hx + 0.5 * handle_w;
                draw_sm_star(&mut c, cx, cy, 0.52 * em, false);
            }
            LegendHandle::Contour(stroke) => {
                c.line((hx, cy), (hx + handle_w, cy), stroke);
            }
        }
        c.text(
            hx + handle_w + gap_w,
            cy,
            label,
            &TextStyle::new(leg_font).align(HAlign::Left, VAlign::Center),
        );
    }

    // 6. Optional note badge placed in the horizontally opposite top/bottom corner from the legend
    if let Some(note) = opts.note.as_deref() {
        let note_size = 9.5;
        let (nw, na, nd) = measure(note, note_size);
        let npad = pt(4.0);
        let nbw = nw + 2.0 * npad;
        let nbh = na + nd + 2.0 * npad;
        let margin = pt(8.0);
        let (nx_box, ny_box) = match leg_corner {
            0 => (ax.left + margin, ax.bottom() - margin - nbh), // legend UR -> note LL
            1 => (ax.right() - margin - nbw, ax.bottom() - margin - nbh), // legend UL -> note LR
            2 => (ax.left + margin, ax.top + margin),            // legend LR -> note UL
            _ => (ax.right() - margin - nbw, ax.top + margin),   // legend LL -> note UR
        };
        c.rect(nx_box, ny_box, nbw, nbh, "white", 0.88, false);
        c.text(
            nx_box + npad,
            ny_box + npad,
            note,
            &TextStyle::new(note_size)
                .color("#222222")
                .align(HAlign::Left, VAlign::Top),
        );
    }

    c.tight(0.12);
    c.save(out)?;

    Ok(ContourPlotResult {
        x_name,
        y_name,
        best_fit,
        x_range,
        y_range,
        zmax: opts.zmax,
        contours: plotted_contours,
        warnings,
    })
}
