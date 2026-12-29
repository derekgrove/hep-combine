//! Native zero-ROOT 2D profile-likelihood contour plotter (PNG / SVG / PDF, `G2.02`).
//!
//! Draws a smooth viridis $-2\Delta\ln L$ heatmap with colorbar, solid 68% CL and dashed 95% CL
//! confidence contours (using exact [`crate::multidim::Contour2DLevel`] curves when present or marching squares over
//! a smoothly interpolated grid), best-fit crosshair marker, optional Standard Model 5-pointed star,
//! and collision-avoiding legend.

use std::path::Path;

use super::axes::{
    auto_ticks, draw_ticks, header, labelled, linspace, ylabel, Axes, Scale, Side, TickStyle, Ticks,
};
use super::canvas::{measure, min_max, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::grid::{collinear, TriGrid};
use super::heatmap::{color_bar, heat_map};
use super::spline::CubicSpline;
use super::{viridis, CMS_TEXT, DELTA_NLL_TITLE};
use crate::multidim::{extract_contours_from_grid, MultiDimPoint, MultiDimResult};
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

/// The not-a-knot cubic spline through `(xs, ys)` at every point in `targets`; `None` if any value is not finite.
fn spline_values(xs: &[f64], ys: &[f64], targets: &[f64]) -> Option<Vec<f64>> {
    let spline = CubicSpline::not_a_knot(xs, ys)?;
    let values: Vec<f64> = targets.iter().map(|&x| spline.eval(x)).collect();
    values.iter().all(|v| v.is_finite()).then_some(values)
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
    let (lowest, highest) = min_max(raw_z.iter().copied());
    // Reject pathological Runge overshoot far outside the raw surface range
    let floor = lowest - 0.5 * (highest - lowest).max(1.0) - 2.0;
    let rows: Option<Vec<Vec<f64>>> = raw_z
        .chunks(nx)
        .map(|row| spline_values(raw_xs, row, gx))
        .collect();
    let rows = rows?;
    let mut out = vec![0.0; gx.len() * gy.len()];
    for ix in 0..gx.len() {
        let column: Vec<f64> = rows.iter().map(|row| row[ix]).collect();
        for (iy, v) in spline_values(raw_ys, &column, gy)?.into_iter().enumerate() {
            if v < floor {
                return None;
            }
            out[iy * gx.len() + ix] = v.max(0.0);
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
    // a complete regular grid, from MultiDimAlgo::Grid or MultiDimAlgo::Contour2D
    if let Some(grid) = result.grid.as_ref().filter(|grid| grid.complete) {
        if let [xs, ys] = grid.axes.as_slice() {
            let complete = result.points.len() == 1 + xs.len() * ys.len();
            if xs.len() >= 2 && ys.len() >= 2 && complete {
                return Ok(field_of_grid(xs, ys, &result.points));
            }
        }
    }
    // scattered points: Random, FromFile, or a part of a grid
    field_of_points(&result.points)
}

/// `-2 delta ln L` of a scan point, never negative; `None` if its fit failed.
fn height(point: &MultiDimPoint) -> Option<f64> {
    let known = point.converged && point.delta_nll.is_finite();
    known.then(|| (2.0 * point.delta_nll).max(0.0))
}

/// The spacing of the scan along both axes, if it has one.
fn positive_step(dx: f64, dy: f64) -> Option<(f64, f64)> {
    (dx > 0.0 && dy > 0.0).then_some((dx, dy))
}

/// The field of a complete grid: `points` holds the best fit, then the grid points, x outer and y inner.
fn field_of_grid(xs: &[f64], ys: &[f64], points: &[MultiDimPoint]) -> DisplayField {
    let (nx, ny) = (xs.len(), ys.len());
    let mut raw = vec![f64::NAN; nx * ny];
    for (flat, point) in points[1..].iter().enumerate() {
        if let Some(z) = height(point) {
            raw[(flat % ny) * nx + flat / ny] = z;
        }
    }
    let x_range = (xs[0], xs[nx - 1]);
    let y_range = (ys[0], ys[ny - 1]);
    let dx = ((x_range.1 - x_range.0) / (nx - 1) as f64).abs();
    let dy = ((y_range.1 - y_range.0) / (ny - 1) as f64).abs();

    // `VAL-21`: incorporate the global best-fit point
    let inside = |v: f64, (lo, hi): (f64, f64)| v >= lo && v <= hi;
    let best = height(&points[0]).and_then(|z| match points[0].poi_values[..] {
        [x, y, ..] if inside(x, x_range) && inside(y, y_range) => Some((x, y, z)),
        _ => None,
    });
    if let Some((bx, by, z)) = best {
        let same = |a: f64, b: f64, step: f64| (a - b).abs() <= 1e-9 * step.max(1.0);
        for iy in (0..ny).filter(|&iy| same(ys[iy], by, dy)) {
            for ix in (0..nx).filter(|&ix| same(xs[ix], bx, dx)) {
                let node = &mut raw[iy * nx + ix];
                *node = node.min(z);
            }
        }
    }

    let (gx, gy, mut z) = if nx >= 100 && ny >= 100 {
        (xs.to_vec(), ys.to_vec(), raw)
    } else {
        const FINE: usize = 120;
        let gx = linspace(x_range.0, x_range.1, FINE);
        let gy = linspace(y_range.0, y_range.1, FINE);
        let z = bicubic_resample(xs, ys, &raw, &gx, &gy)
            .unwrap_or_else(|| bilinear_resample(xs, ys, &raw, &gx, &gy));
        (gx, gy, z)
    };
    if let Some(best) = best.filter(|_| dx > 0.0 && dy > 0.0) {
        anchor_minimum(&gx, &gy, &mut z, best, (xs, ys), (dx, dy));
    }
    DisplayField {
        gx,
        gy,
        z,
        x_range,
        y_range,
        raw_step: positive_step(dx, dy),
    }
}

/// Lower the resampled surface `z` smoothly to the best fit `(bx, by, minimum)` if it still overestimates it inside
/// a coarse cell of the grid `(xs, ys)` with spacing `(dx, dy)` (`VAL-21`).
fn anchor_minimum(
    gx: &[f64],
    gy: &[f64],
    z: &mut [f64],
    (bx, by, minimum): (f64, f64, f64),
    (xs, ys): (&[f64], &[f64]),
    (dx, dy): (f64, f64),
) {
    let at_best = bilinear_resample(gx, gy, z, &[bx], &[by])[0];
    if !at_best.is_finite() || minimum >= at_best - 1e-9 {
        return;
    }
    let distance = |x: f64, y: f64| (((x - bx) / dx).powi(2) + ((y - by) / dy).powi(2)).sqrt();
    let nodes = ys.iter().flat_map(|&y| xs.iter().map(move |&x| (x, y)));
    let nearest = nodes
        .map(|(x, y)| distance(x, y))
        .fold(f64::INFINITY, f64::min);
    if nearest <= 1e-6 {
        return;
    }
    let radius = nearest.clamp(0.15, 0.95);
    for (row, &y) in z.chunks_mut(gx.len()).zip(gy) {
        for (value, &x) in row.iter_mut().zip(gx) {
            let u = distance(x, y) / radius;
            if u < 1.0 && value.is_finite() {
                let weight = 0.5 * (1.0 + (std::f64::consts::PI * u).cos());
                *value = (*value + (minimum - at_best) * weight).max(0.0);
            }
        }
    }
}

/// The field of scattered points, interpolated over their Delaunay triangulation.
fn field_of_points(points: &[MultiDimPoint]) -> Result<DisplayField, String> {
    let mut sites: Vec<(f64, f64)> = Vec::new();
    let mut heights: Vec<f64> = Vec::new();
    for point in points {
        let (&[x, y, ..], Some(z)) = (&point.poi_values[..], height(point)) else {
            continue;
        };
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let same = |site: &(f64, f64)| (site.0 - x).abs() <= 1e-12 && (site.1 - y).abs() <= 1e-12;
        if let Some(i) = sites.iter().position(same) {
            heights[i] = heights[i].min(z);
        } else {
            sites.push((x, y));
            heights.push(z);
        }
    }
    if sites.len() < 3 {
        return Err(format!(
            "plot_contour_2d: need at least 3 finite 2D points to build a contour map (found {})",
            sites.len()
        ));
    }
    if collinear(&sites) {
        return Err("plot_contour_2d: 2D scan points are collinear; cannot triangulate".into());
    }
    let x_range = min_max(sites.iter().map(|p| p.0));
    let y_range = min_max(sites.iter().map(|p| p.1));
    let gx = linspace(x_range.0, x_range.1, 100);
    let gy = linspace(y_range.0, y_range.1, 100);
    let z = TriGrid::new(&sites, &gx, &gy).interpolate(&heights);
    let steps = (sites.len() as f64).sqrt().max(2.0) - 1.0;
    let dx = (x_range.1 - x_range.0) / steps;
    let dy = (y_range.1 - y_range.0) / steps;
    Ok(DisplayField {
        gx,
        gy,
        z,
        x_range,
        y_range,
        raw_step: positive_step(dx, dy),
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

/// A `+` with arms of length `arm`.
fn cross(c: &mut Canvas, (x, y): (f64, f64), arm: f64, stroke: &Stroke) {
    c.line((x - arm, y), (x + arm, y), stroke);
    c.line((x, y - arm), (x, y + arm), stroke);
}

/// Draw a bold best-fit `+` crosshair with contrasting halo.
fn draw_best_fit_cross(c: &mut Canvas, center: (f64, f64), arm: f64, on_heatmap: bool) {
    let (halo, line) = if on_heatmap {
        ("black", "white")
    } else {
        ("white", "black")
    };
    cross(c, center, arm, &Stroke::solid(halo, 3.8).alpha(0.85));
    cross(c, center, arm, &Stroke::solid(line, 2.0));
}

/// Draw a crisp 5-pointed SM star marker.
fn draw_sm_star(c: &mut Canvas, (x, y): (f64, f64), r_outer: f64, on_heatmap: bool) {
    let points = star_polygon(x, y, r_outer, r_outer * 0.43);
    let outline = if on_heatmap {
        Stroke::solid("white", 1.1)
    } else {
        Stroke::solid("#7a0010", 0.9)
    };
    c.polygon(&points, "#e63946", 1.0, Some(&outline));
}

/// Legend entry handle style.
enum LegendHandle {
    Cross,
    Star,
    Contour(Stroke),
}

/// The top left points of a `w` x `h` box in each corner of `ax`: upper right, upper left, lower right, lower left.
fn corners(ax: &Axes, w: f64, h: f64) -> [(f64, f64); 4] {
    let margin = pt(8.0);
    let (left, right) = (ax.left + margin, ax.right() - margin - w);
    let (top, bottom) = (ax.top + margin, ax.bottom() - margin - h);
    [(right, top), (left, top), (right, bottom), (left, bottom)]
}

/// The corner of `ax` where a `w` x `h` box hides the fewest `obstacles` (points in pixels).
fn emptiest_corner(ax: &Axes, w: f64, h: f64, obstacles: &[(f64, f64)]) -> usize {
    let pad = 8.0;
    let hidden = corners(ax, w, h).map(|(left, top)| {
        let inside = |&&(x, y): &&(f64, f64)| {
            x >= left - pad && x <= left + w + pad && y >= top - pad && y <= top + h + pad
        };
        obstacles.iter().filter(inside).count()
    });
    (0..4).min_by_key(|&i| hidden[i]).unwrap_or(0)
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

    // Prefer the exact radial contours of Contour2D when the threshold matches, else march over the grid.
    let mut plotted_contours = Vec::with_capacity(opts.levels.len());
    let mut warnings = Vec::new();
    for (level, label, dashed) in &opts.levels {
        let mut precomputed = result.contours.iter();
        let loops = match precomputed
            .find(|c| (c.level - *level).abs() <= 0.03 && !c.loops.is_empty())
        {
            Some(contour) => contour.loops.clone(),
            None => {
                let loops = extract_contours_from_grid(&gx, &gy, &z_fine, *level);
                warnings
                    .extend(raw_step.and_then(|step| coarse_warning(&loops, step, *level, label)));
                loops
            }
        };
        plotted_contours.push(PlottedContour {
            level: *level,
            label: label.clone(),
            dashed: *dashed,
            loops,
        });
    }

    let (figure_width, axes_width) = if opts.show_heatmap {
        (7.6, 0.62)
    } else {
        (7.0, 0.80)
    };
    let mut c = Canvas::new(figure_width, 6.2);
    let ax = Axes::at(
        &c,
        [0.14, 0.14, axes_width, 0.74],
        Scale::linear(x_range.0, x_range.1),
        Scale::linear(y_range.0, y_range.1),
    );

    // 1. Clipped plot interior: heatmap, subtle grid, contours, best-fit & SM markers
    ax.clip(&mut c);
    let grid_stroke = if opts.show_heatmap {
        let norm = |v: f64| (v / opts.zmax).clamp(0.0, 1.0);
        heat_map(&mut c, &ax, (&gx, &gy), &z_fine, norm);
        Stroke::dotted("white", 0.6).alpha(0.30)
    } else {
        Stroke::dotted("#888888", 0.6).alpha(0.45)
    };
    let ticks = Ticks::new(&ax, 12.5);
    ticks.grid(&mut c, &ax, &grid_stroke);

    let colors = if opts.show_heatmap {
        ["white", "white", "#ffe066", "#ff8787"]
    } else {
        ["black", "#1f77b4", "#d62728", "#2ca02c"]
    };
    // highest levels first so that the 68% CL contour sits on top
    for (i, contour) in plotted_contours.iter().enumerate().rev() {
        let color = colors[i % colors.len()];
        let line = contour_stroke(contour.dashed, color, [2.5, 2.1]);
        let shadow = contour_stroke(contour.dashed, "black", [2.5 + 1.4, 2.1 + 1.4]).alpha(0.45);
        for points in &contour.loops {
            let points: Vec<(f64, f64)> = points.iter().map(|&(x, y)| ax.p(x, y)).collect();
            if opts.show_heatmap {
                c.polyline(&points, &shadow);
            }
            c.polyline(&points, &line);
        }
    }

    let best_pixel = ax.p(best_fit.0, best_fit.1);
    draw_best_fit_cross(&mut c, best_pixel, pt(5.5), opts.show_heatmap);
    let sm_pixel = opts.sm_point.map(|(x, y)| ax.p(x, y));
    if let Some(center) = sm_pixel {
        draw_sm_star(&mut c, center, pt(6.5), opts.show_heatmap);
    }
    c.end_clip();

    // 2. Axes frame, ticks, and axis labels
    let titles = [
        opts.xlabel.as_deref().unwrap_or(&x_name),
        opts.ylabel.as_deref().unwrap_or(&y_name),
    ];
    ticks.finish(&mut c, &ax, titles, 15.0);

    // 3. Viridis colorbar
    if opts.show_heatmap {
        let bar = Axes::at(
            &c,
            [0.785, 0.14, 0.032, 0.74],
            Scale::linear(0.0, 1.0),
            Scale::linear(0.0, opts.zmax),
        );
        color_bar(&mut c, &bar, 256, viridis::color);
        let bar_ticks = labelled(&auto_ticks(&bar.y, bar.height, 12.0, false));
        let style = TickStyle::new(12.0);
        let reach = draw_ticks(&mut c, &bar, Side::Right, &bar_ticks, &style);
        ylabel(&mut c, &bar, DELTA_NLL_TITLE, 14.5, reach, true);
    }

    // 4. Headers: CMS label, optional lumi, and the title between them if it fits, else above them
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    let [cms_bounds, lumi_bounds] = header(&mut c, &ax, cms, opts.lumi.as_deref());
    if let Some(title) = opts.title.as_deref() {
        let half = 0.5 * measure(title, 12.5).0;
        let center = ax.left + 0.5 * ax.width;
        let from = cms_bounds.map_or(ax.left, |b| b.2 + pt(10.0));
        let to = lumi_bounds.map_or(ax.right(), |b| b.0 - pt(10.0));
        let fits = center - half >= from && center + half <= to;
        let above = if fits { pt(7.0) } else { pt(26.0) };
        let style = TextStyle::new(12.5).align(HAlign::Center, VAlign::Baseline);
        c.text(center, ax.top - above, title, &style);
    }

    // 5. Collision-avoiding legend box inside `ax`
    let best_label = format!("Best fit ({}, {})", g(best_fit.0, 3), g(best_fit.1, 3));
    let mut entries = vec![(LegendHandle::Cross, best_label)];
    for (contour, color) in plotted_contours.iter().zip(colors.iter().cycle()) {
        // white contours are drawn in dark slate on the white legend box
        let stroke = if *color == "white" {
            contour_stroke(contour.dashed, "#222222", [2.3, 2.0])
        } else {
            contour_stroke(contour.dashed, color, [2.5, 2.1])
        };
        entries.push((LegendHandle::Contour(stroke), contour.label.clone()));
    }
    if opts.sm_point.is_some() {
        entries.push((LegendHandle::Star, "SM".into()));
    }
    let mut obstacles = vec![best_pixel];
    obstacles.extend(sm_pixel);
    let points = plotted_contours.iter().flat_map(|c| &c.loops).flatten();
    obstacles.extend(points.map(|&(x, y)| ax.p(x, y)));
    let corner = draw_legend(&mut c, &ax, &entries, &obstacles);

    // 6. Optional note badge, in the corner diagonally opposite the legend
    if let Some(note) = opts.note.as_deref() {
        let (width, ascent, descent) = measure(note, 9.5);
        let pad = pt(4.0);
        let (w, h) = (width + 2.0 * pad, ascent + descent + 2.0 * pad);
        let (left, top) = corners(&ax, w, h)[3 - corner];
        c.rect(left, top, w, h, "white", 0.88, false);
        let style = TextStyle::new(9.5)
            .color("#222222")
            .align(HAlign::Left, VAlign::Top);
        c.text(left + pad, top + pad, note, &style);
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

/// What to say about a contour marched over a grid too coarse for it, or that is not there.
fn coarse_warning(
    loops: &[Vec<(f64, f64)>],
    (dx, dy): (f64, f64),
    level: f64,
    label: &str,
) -> Option<String> {
    let name = format!("contour '{label}' (2*dNLL = {})", g(level, 4));
    let (x_lo, x_hi) = min_max(loops.iter().flatten().map(|p| p.0));
    let (y_lo, y_hi) = min_max(loops.iter().flatten().map(|p| p.1));
    if !x_lo.is_finite() {
        return Some(format!("{name}: no contour crossing found on grid (grid may be too coarse or range too narrow)"));
    }
    let (cells_x, cells_y) = ((x_hi - x_lo) / dx, (y_hi - y_lo) / dy);
    (cells_x < 5.0 || cells_y < 5.0).then(|| {
        format!("{name} spans only {cells_x:.1} x {cells_y:.1} scan grid cells (< 5 cells/axis); consider a finer --points grid or --algo contour2d")
    })
}

/// The line of a contour; `widths` are those of a solid and of a dashed one.
fn contour_stroke(dashed: bool, color: &str, widths: [f64; 2]) -> Stroke {
    if dashed {
        Stroke::dashed(color, widths[1], &[4.2, 2.4])
    } else {
        Stroke::solid(color, widths[0])
    }
}

/// Draw the legend in the corner of `ax` that hides the fewest `obstacles`; returns the corner's index in `corners`.
fn draw_legend(
    c: &mut Canvas,
    ax: &Axes,
    entries: &[(LegendHandle, String)],
    obstacles: &[(f64, f64)],
) -> usize {
    let size = 10.5;
    let em = pt(size);
    let (pad, handle, gap, row) = (0.65 * em, 2.0 * em, 0.65 * em, 1.45 * em);
    let labels = entries.iter().map(|(_, label)| measure(label, size).0);
    let width = 2.0 * pad + handle + gap + labels.fold(0.0, f64::max);
    let height = 2.0 * pad + (entries.len() as f64) * row - 0.35 * em;
    let corner = emptiest_corner(ax, width, height, obstacles);
    let (left, top) = corners(ax, width, height)[corner];
    c.rect(left, top, width, height, "white", 0.90, false);
    c.outline(left, top, width, height, &Stroke::solid("#555555", 0.7));
    let style = TextStyle::new(size).align(HAlign::Left, VAlign::Center);
    for (i, (kind, label)) in entries.iter().enumerate() {
        let y = top + pad + 0.55 * em + (i as f64) * row;
        let x = left + pad;
        let middle = (x + 0.5 * handle, y);
        match kind {
            LegendHandle::Cross => cross(c, middle, 0.42 * em, &Stroke::solid("black", 1.8)),
            LegendHandle::Star => draw_sm_star(c, middle, 0.52 * em, false),
            LegendHandle::Contour(stroke) => c.line((x, y), (x + handle, y), stroke),
        }
        c.text(x + handle + gap, y, label, &style);
    }
    corner
}
