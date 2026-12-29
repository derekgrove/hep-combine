//! Discrete profiling envelope scan & `bias-study` pull/matrix plotter (`G2.06`, PNG / SVG / PDF).
//!
//! Provides two publication-grade zero-ROOT visualizers built on `super::canvas::Canvas`:
//! - [`plot_envelope_scan`]: renders every individual candidate PDF's colored $2\Delta\mathrm{NLL}$
//!   curve, the bold black lower envelope, optional dotted Laplace-BMA smooth diagnostic curve
//!   (`REV-STAT-13`), vertical switching-point markers, horizontal $1\sigma$ (`1.0`) and $2\sigma$
//!   (`3.8415`) reference lines, exact 68% CL drop lines, auto-placed legend, and CMS Preliminary header.
//! - [`plot_bias_study`]: renders either a pull histogram with unit-Gaussian $\mathcal{N}(0, 1)$
//!   overlay (for single-cell / single-truth studies) OR an $M \times M$ (+ envelope) annotated bias
//!   heatmap color-coded by $|\text{median pull}|$ relative to the CMS pass criterion (`0.14`).

use std::f64::consts::PI;
use std::path::Path;

use super::axes::{auto_ticks, draw_ticks, grid, labelled, xlabel, ylabel, Axes, Scale, Side};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::scan::{LEVEL_1SIGMA, LEVEL_2SIGMA};
use super::{cms_ticks, CMS_TEXT};
use crate::discrete::{BiasCellSummary, BiasStudyResult, EnvelopeScanResult};
use crate::pyfmt::g;

/// Colorblind-friendly categorical palette for individual candidate PDF curves.
const CANDIDATE_COLORS: [&str; 10] = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#8c564b", "#e377c2",
    "#bcbd22", "#393b79",
];

// ============================================================================
// 1. Discrete Profiling Envelope Scan Plotter
// ============================================================================

/// Configuration for [`plot_envelope_scan`].
#[derive(Debug, Clone)]
pub struct EnvelopePlotOptions {
    /// Optional custom x-axis label (defaults to `scan.poi`).
    pub x_label: Option<String>,
    /// Optional custom y-axis label (defaults to `"$-2\\Delta\\mathrm{ln}\\,L$"`).
    pub y_label: Option<String>,
    /// Optional explicit y-axis maximum (defaults to automatic headroom above $2\sigma$ and legend).
    pub y_max: Option<f64>,
    /// Optional explicit x-axis range `(lo, hi)`.
    pub x_range: Option<(f64, f64)>,
    /// Optional title line inside the header / legend box.
    pub title: Option<String>,
    /// CMS header label (defaults to `CMS Preliminary`).
    pub cms_label: String,
    /// Optional luminosity / energy label on top right (e.g., `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi_label: Option<String>,
    /// Draw the smooth Laplace-BMA diagnostic curve (`REV-STAT-13`, default `true`).
    pub show_bma: bool,
    /// Draw vertical dashed markers at discrete PDF switching points (default `true`).
    pub show_switching_points: bool,
    /// Draw markers at evaluated grid points along the lower envelope (default `false`).
    pub show_points: bool,
    /// Maximum number of individual candidate curves shown in the plot and legend (default `12`).
    pub max_candidate_curves: usize,
}

impl Default for EnvelopePlotOptions {
    fn default() -> Self {
        Self {
            x_label: None,
            y_label: None,
            y_max: None,
            x_range: None,
            title: None,
            cms_label: CMS_TEXT.to_string(),
            lumi_label: None,
            show_bma: true,
            show_switching_points: true,
            show_points: false,
            max_candidate_curves: 12,
        }
    }
}

/// Render a publication-grade discrete-profiling envelope scan to `out_path` (SVG, PNG, or PDF).
pub fn plot_envelope_scan(
    scan: &EnvelopeScanResult,
    out_path: &Path,
    opts: &EnvelopePlotOptions,
) -> Result<(), String> {
    if scan.points.len() < 2 {
        return Err(format!(
            "plot_envelope_scan: need at least 2 scan points (got {})",
            scan.points.len()
        ));
    }

    // Sort indices by poi_val ascending.
    let mut order: Vec<usize> = (0..scan.points.len())
        .filter(|&i| scan.points[i].poi_val.is_finite() && scan.points[i].delta_2nll.is_finite())
        .collect();
    if order.len() < 2 {
        return Err("plot_envelope_scan: fewer than 2 finite envelope points".into());
    }
    order.sort_by(|&a, &b| scan.points[a].poi_val.total_cmp(&scan.points[b].poi_val));

    let auto_x_lo = scan.points[order[0]].poi_val;
    let auto_x_hi = scan.points[order[order.len() - 1]].poi_val;
    let (x_lo, x_hi) = opts.x_range.unwrap_or((auto_x_lo, auto_x_hi));
    if !(x_lo.is_finite() && x_hi.is_finite() && x_hi > x_lo) {
        return Err(format!(
            "plot_envelope_scan: invalid x range [{x_lo}, {x_hi}]"
        ));
    }

    // Choose y_max with clean headroom above 2-sigma (3.8415) and legend box.
    let mut env_y_max = 0.0_f64;
    for &i in &order {
        let p = &scan.points[i];
        if p.poi_val >= x_lo && p.poi_val <= x_hi && p.delta_2nll.is_finite() {
            env_y_max = env_y_max.max(p.delta_2nll);
        }
    }
    let y_hi = opts.y_max.unwrap_or_else(|| {
        let base = env_y_max.clamp(5.0, 12.0);
        (base * 1.38).max(7.5)
    });
    if !(y_hi.is_finite() && y_hi > 0.0) {
        return Err(format!("plot_envelope_scan: invalid y_max {y_hi}"));
    }

    // Determine which individual candidates have finite curves to draw (up to max_candidate_curves).
    let n_combos = scan.combo_labels.len();
    let mut cand_indices: Vec<usize> = Vec::new();
    for ci in 0..n_combos {
        let n_fin = order
            .iter()
            .filter(|&&pi| {
                scan.points[pi]
                    .per_combo_delta_2nll
                    .get(ci)
                    .copied()
                    .is_some_and(f64::is_finite)
            })
            .count();
        if n_fin >= 2 {
            cand_indices.push(ci);
        }
    }
    // Sort by minimum 2dNLL so the most competitive candidates always appear when truncated.
    cand_indices.sort_by(|&a, &b| {
        let min_of = |ci: usize| {
            order
                .iter()
                .filter_map(|&pi| scan.points[pi].per_combo_delta_2nll.get(ci).copied())
                .filter(|v| v.is_finite())
                .fold(f64::INFINITY, f64::min)
        };
        min_of(a).total_cmp(&min_of(b)).then_with(|| a.cmp(&b))
    });
    cand_indices.truncate(opts.max_candidate_curves);

    let mut c = Canvas::new(7.4, 6.2);
    let ax = Axes::at(
        &c,
        [0.14, 0.14, 0.81, 0.77],
        Scale::linear(x_lo, x_hi),
        Scale::linear(0.0, y_hi),
    );

    let xticks = auto_ticks(&ax.x, ax.width, 13.0, true);
    let yticks = auto_ticks(&ax.y, ax.height, 13.0, false);

    ax.clip(&mut c);
    grid(
        &mut c,
        &ax,
        &xticks,
        &yticks,
        &Stroke::dotted("#dddddd", 0.7),
    );

    // 1. Horizontal 1-sigma (1.0) and 2-sigma (3.8415) reference lines.
    let ref_stroke = Stroke::dashed("#777777", 1.1, &[4.0, 3.0]);
    for (level, label) in [
        (LEVEL_1SIGMA, r"68% CL ($1\sigma$)"),
        (LEVEL_2SIGMA, r"95% CL ($2\sigma$)"),
    ] {
        if level < y_hi {
            let py = ax.py(level);
            c.line((ax.left, py), (ax.right(), py), &ref_stroke);
            c.text(
                ax.right() - pt(5.0),
                py - pt(3.0),
                label,
                &TextStyle::new(9.5)
                    .color("#555555")
                    .align(HAlign::Right, VAlign::Bottom)
                    .halo(2.0),
            );
        }
    }

    // 2. Vertical switching-point markers.
    if opts.show_switching_points {
        let sw_stroke = Stroke::dashed("#999999", 1.0, &[2.5, 2.5]);
        for &(x_sw, _, _) in &scan.switching_points {
            if x_sw >= x_lo && x_sw <= x_hi {
                let px = ax.px(x_sw);
                c.line((px, ax.bottom()), (px, ax.top), &sw_stroke);
                c.marker(px, ax.bottom() - pt(3.5), 4.0, "#666666");
            }
        }
    }

    // 3. Drop lines for exact 68% envelope interval.
    if let Some((lo68, hi68)) = scan.interval_68 {
        let drop_stroke = Stroke::dotted("#444444", 1.0);
        for xc in [lo68, hi68] {
            if xc >= x_lo && xc <= x_hi && LEVEL_1SIGMA <= y_hi {
                c.line(ax.p(xc, 0.0), ax.p(xc, LEVEL_1SIGMA), &drop_stroke);
            }
        }
    }

    // 4. Individual candidate curves (splitting on NaN gaps cleanly).
    let mut legend_entries: Vec<(Stroke, String)> = Vec::new();
    for (color_slot, &ci) in cand_indices.iter().enumerate() {
        let color = CANDIDATE_COLORS[color_slot % CANDIDATE_COLORS.len()];
        let stroke = Stroke::solid(color, 1.55).alpha(0.82);
        let mut segment: Vec<(f64, f64)> = Vec::new();
        for &pi in &order {
            let p = &scan.points[pi];
            let yv = p.per_combo_delta_2nll.get(ci).copied().unwrap_or(f64::NAN);
            if yv.is_finite() {
                segment.push(ax.p(p.poi_val, yv.max(0.0)));
            } else if segment.len() >= 2 {
                c.polyline(&segment, &stroke);
                segment.clear();
            } else {
                segment.clear();
            }
        }
        if segment.len() >= 2 {
            c.polyline(&segment, &stroke);
        }
        let label = scan
            .combo_labels
            .get(ci)
            .cloned()
            .unwrap_or_else(|| format!("PDF {ci}"));
        legend_entries.push((stroke, label));
    }

    // 5. Optional dotted Laplace-BMA smooth diagnostic curve.
    let has_bma = opts.show_bma
        && order
            .iter()
            .filter(|&&pi| scan.points[pi].bma_delta_2nll.is_finite())
            .count()
            >= 2;
    let bma_stroke = Stroke::dotted("#333333", 2.0);
    if has_bma {
        let bma_pts: Vec<(f64, f64)> = order
            .iter()
            .filter_map(|&pi| {
                let p = &scan.points[pi];
                p.bma_delta_2nll
                    .is_finite()
                    .then(|| ax.p(p.poi_val, p.bma_delta_2nll.max(0.0)))
            })
            .collect();
        if bma_pts.len() >= 2 {
            c.polyline(&bma_pts, &bma_stroke);
        }
    }

    // 6. Bold black lower envelope curve on top!
    let env_stroke = Stroke::solid("black", 2.7);
    let env_pts: Vec<(f64, f64)> = order
        .iter()
        .map(|&pi| {
            let p = &scan.points[pi];
            ax.p(p.poi_val, p.delta_2nll.max(0.0))
        })
        .collect();
    if env_pts.len() >= 2 {
        c.polyline(&env_pts, &env_stroke);
    }
    if opts.show_points {
        for &(px, py) in &env_pts {
            c.marker(px, py, 4.2, "black");
        }
    }

    // Best-fit minimum marker on the envelope.
    let best_x = scan
        .best_fit
        .best_fit
        .names
        .iter()
        .position(|n| n == &scan.poi)
        .and_then(|i| scan.best_fit.best_fit.values.get(i).copied());
    if let Some(bx) = best_x {
        if bx >= x_lo && bx <= x_hi {
            c.marker(ax.px(bx), ax.py(0.0), 6.0, "black");
        }
    }

    // 7. Legend + interval summary card (centered near top inside axes).
    let mut header_lines = Vec::new();
    if let Some(title) = &opts.title {
        header_lines.push(title.clone());
    }
    if let (Some(bx), Some((lo68, hi68))) = (best_x, scan.interval_68) {
        let dm = (bx - lo68).max(0.0);
        let dp = (hi68 - bx).max(0.0);
        header_lines.push(format!(
            "${} = {}_{{-{}}}^{{+{}}}$ (68% CL)",
            scan.poi,
            g(bx, 3),
            g(dm, 3),
            g(dp, 3)
        ));
    } else if let Some(bx) = best_x {
        header_lines.push(format!("${} = {}$", scan.poi, g(bx, 4)));
    }
    if !scan.switching_points.is_empty() {
        header_lines.push(format!(
            "{} PDF switch{}",
            scan.switching_points.len(),
            if scan.switching_points.len() == 1 {
                ""
            } else {
                "es"
            }
        ));
    }

    let mut full_legend: Vec<(Stroke, String)> = Vec::with_capacity(legend_entries.len() + 2);
    full_legend.push((env_stroke, "Envelope (min)".to_string()));
    if has_bma {
        full_legend.push((bma_stroke, "Laplace-BMA".to_string()));
    }
    full_legend.extend(legend_entries);
    draw_envelope_legend(&mut c, &ax, &header_lines, &full_legend);

    c.end_clip();

    // Frame, ticks, axis labels, and CMS Preliminary / lumi headers.
    ax.frame(&mut c);
    let tick_style = cms_ticks();
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &labelled(&xticks), &tick_style);
    let left = draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &tick_style);
    let x_title = opts.x_label.as_deref().unwrap_or(&scan.poi);
    let y_title = opts
        .y_label
        .as_deref()
        .unwrap_or(r"$-2\Delta\mathrm{ln}\,L$");
    xlabel(&mut c, &ax, x_title, 15.5, below);
    ylabel(&mut c, &ax, y_title, 15.5, left, false);

    c.text(
        ax.left,
        ax.top - pt(7.0),
        &opts.cms_label,
        &TextStyle::new(15.0),
    );
    if let Some(lumi) = &opts.lumi_label {
        c.text(
            ax.right(),
            ax.top - pt(7.0),
            lumi,
            &TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline),
        );
    }

    c.save(out_path)
}

fn draw_envelope_legend(
    c: &mut Canvas,
    ax: &Axes,
    header_lines: &[String],
    entries: &[(Stroke, String)],
) {
    let header_size = 10.0;
    let leg_size = 9.5;
    let pad = pt(6.5);
    let header_h = pt(header_size * 1.42);
    let leg_h = pt(leg_size * 1.40);
    let swatch_w = pt(18.0);
    let gap = pt(5.5);

    // Arrange legend in 2 columns when there are >= 5 entries so it stays compact and never covers the minimum.
    let n_cols = if entries.len() >= 5 { 2usize } else { 1usize };
    let n_rows = entries.len().div_ceil(n_cols);

    let max_entry_w = entries
        .iter()
        .map(|(_, l)| swatch_w + gap + measure(l, leg_size).0)
        .fold(0.0_f64, f64::max);
    let col_gap = if n_cols > 1 { pt(12.0) } else { 0.0 };
    let leg_w = max_entry_w * n_cols as f64 + col_gap * (n_cols - 1) as f64;
    let header_w = header_lines
        .iter()
        .map(|l| measure(l, header_size).0)
        .fold(0.0_f64, f64::max);

    let box_w = (leg_w.max(header_w) + 2.0 * pad).min(ax.width - 2.0 * pt(6.0));
    let sep_gap = if !header_lines.is_empty() && !entries.is_empty() {
        pt(3.5)
    } else {
        0.0
    };
    let box_h = 2.0 * pad + header_lines.len() as f64 * header_h + sep_gap + n_rows as f64 * leg_h;
    let bx = ax.left + (ax.width - box_w) * 0.5;
    let by = ax.top + pt(7.0);

    c.rect(bx, by, box_w, box_h, "white", 0.90, false);
    c.polyline(
        &[
            (bx, by),
            (bx + box_w, by),
            (bx + box_w, by + box_h),
            (bx, by + box_h),
            (bx, by),
        ],
        &Stroke::solid("#cccccc", 0.8),
    );

    let mut y = by + pad + 0.5 * header_h;
    for line in header_lines {
        c.text(
            bx + box_w * 0.5,
            y,
            line,
            &TextStyle::new(header_size).align(HAlign::Center, VAlign::Center),
        );
        y += header_h;
    }

    let leg_top = by + pad + header_lines.len() as f64 * header_h + sep_gap;
    let col_step = (box_w - 2.0 * pad + col_gap) / n_cols as f64;
    for (idx, (stroke, label)) in entries.iter().enumerate() {
        let col = idx / n_rows;
        let row = idx % n_rows;
        let lx = bx + pad + col as f64 * col_step;
        let cy = leg_top + (row as f64 + 0.5) * leg_h;
        c.line((lx, cy), (lx + swatch_w, cy), stroke);
        c.text(
            lx + swatch_w + gap,
            cy,
            label,
            &TextStyle::new(leg_size).align(HAlign::Left, VAlign::Center),
        );
    }
}

// ============================================================================
// 2. Bias-Study Pull Histogram & M x M Heatmap Plotter
// ============================================================================

/// Rendering mode for [`plot_bias_study`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiasPlotMode {
    /// Pull distribution histogram with unit-Gaussian $\mathcal{N}(0, 1)$ overlay.
    PullHistogram,
    /// Annotated $M \times M$ (truth vs fit) bias heatmap color-coded against `pull_threshold`.
    Heatmap,
}

/// Configuration for [`plot_bias_study`].
#[derive(Debug, Clone)]
pub struct BiasPlotOptions {
    /// Optional explicit plot mode (`None` = `PullHistogram` when there is 1 cell, else `Heatmap`).
    pub mode: Option<BiasPlotMode>,
    /// Optional filter to plot only cells matching a specific injected signal strength $\mu_{\text{inj}}$.
    pub injected_mu: Option<f64>,
    /// Optional number of histogram bins for `PullHistogram` mode (`None` = auto).
    pub bins: Option<usize>,
    /// Optional title displayed above the figure or inside the summary box.
    pub title: Option<String>,
    /// CMS header label (defaults to `CMS Preliminary`).
    pub cms_label: String,
    /// Optional luminosity / energy label on top right.
    pub lumi_label: Option<String>,
    /// Optional threshold override for heatmap coloring (defaults to `study.pull_threshold`).
    pub pull_threshold: Option<f64>,
}

impl Default for BiasPlotOptions {
    fn default() -> Self {
        Self {
            mode: None,
            injected_mu: None,
            bins: None,
            title: None,
            cms_label: CMS_TEXT.to_string(),
            lumi_label: None,
            pull_threshold: None,
        }
    }
}

/// Render a publication-grade bias-study visualization to `out_path` (SVG, PNG, or PDF):
/// - Draws a pull histogram with unit-Gaussian $\mathcal{N}(0, 1)$ overlay when plotting a single
///   cell (1 truth × 1 fit) or when `opts.mode == Some(BiasPlotMode::PullHistogram)`;
/// - Draws an $M \times M$ (+ envelope) annotated bias heatmap color-coded by
///   $|\text{median pull}|$ vs `pull_threshold` (`0.14`) when multiple truth/fit cells exist.
pub fn plot_bias_study(
    study: &BiasStudyResult,
    out_path: &Path,
    opts: &BiasPlotOptions,
) -> Result<(), String> {
    if study.cells.is_empty() {
        return Err("plot_bias_study: study contains no cells".into());
    }

    // Filter cells by optional injected_mu if requested.
    let selected: Vec<&BiasCellSummary> = match opts.injected_mu {
        Some(target_mu) => study
            .cells
            .iter()
            .filter(|c| (c.injected_mu - target_mu).abs() <= 1e-6 * (1.0 + target_mu.abs()))
            .collect(),
        None => study.cells.iter().collect(),
    };
    if selected.is_empty() {
        return Err("plot_bias_study: no cells match the requested injected_mu filter".into());
    }

    let threshold = opts
        .pull_threshold
        .unwrap_or(study.pull_threshold)
        .max(1e-6);

    let mode = opts.mode.unwrap_or(if selected.len() == 1 {
        BiasPlotMode::PullHistogram
    } else {
        BiasPlotMode::Heatmap
    });

    match mode {
        BiasPlotMode::PullHistogram => {
            // Prefer the first "envelope" cell if multiple exist, otherwise the first cell.
            let cell = selected
                .iter()
                .copied()
                .find(|c| c.fit_label == "envelope")
                .unwrap_or(selected[0]);
            render_pull_histogram(study, cell, threshold, out_path, opts)
        }
        BiasPlotMode::Heatmap => render_bias_heatmap(study, &selected, threshold, out_path, opts),
    }
}

fn render_pull_histogram(
    study: &BiasStudyResult,
    cell: &BiasCellSummary,
    threshold: f64,
    out_path: &Path,
    opts: &BiasPlotOptions,
) -> Result<(), String> {
    let finite: Vec<f64> = cell
        .pulls
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if finite.is_empty() {
        return Err(format!(
            "plot_bias_study: cell ({} -> {}) has no finite pulls to histogram",
            cell.truth_label, cell.fit_label
        ));
    }

    let max_abs = finite
        .iter()
        .map(|v| v.abs())
        .fold(3.5_f64, f64::max)
        .min(6.0);
    let x_lim = (max_abs * 1.12).ceil().max(4.0);
    let (x_lo, x_hi) = (-x_lim, x_lim);

    let n_bins = opts
        .bins
        .unwrap_or_else(|| ((finite.len() as f64).sqrt().round() as usize).clamp(12, 36))
        .max(4);
    let width = (x_hi - x_lo) / n_bins as f64;
    let edges: Vec<f64> = (0..=n_bins)
        .map(|i| {
            if i == n_bins {
                x_hi
            } else {
                x_lo + width * i as f64
            }
        })
        .collect();

    let mut counts = vec![0usize; n_bins];
    for &p in &finite {
        if p >= x_lo && p <= x_hi {
            let b = (((p - x_lo) / width).floor() as usize).min(n_bins - 1);
            counts[b] += 1;
        }
    }

    // Normalize histogram to probability density so unit Gaussian N(0, 1) overlays directly.
    let norm = (finite.len() as f64) * width;
    let densities: Vec<f64> = counts.iter().map(|&cnt| cnt as f64 / norm).collect();

    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    let hist_peak = densities.iter().copied().fold(0.0_f64, f64::max);
    let y_hi = hist_peak.max(inv_sqrt_2pi) * 1.38;

    let mut c = Canvas::new(7.4, 6.0);
    let ax = Axes::at(
        &c,
        [0.14, 0.14, 0.81, 0.77],
        Scale::linear(x_lo, x_hi),
        Scale::linear(0.0, y_hi),
    );
    let xticks = auto_ticks(&ax.x, ax.width, 13.0, true);
    let yticks = auto_ticks(&ax.y, ax.height, 13.0, false);

    ax.clip(&mut c);
    grid(
        &mut c,
        &ax,
        &xticks,
        &yticks,
        &Stroke::dotted("#dddddd", 0.7),
    );

    // Subtle shaded +/- pull_threshold pass band around 0.
    let band_x0 = ax.px(-threshold);
    let band_x1 = ax.px(threshold);
    c.rect(
        band_x0,
        ax.top,
        (band_x1 - band_x0).max(1.0),
        ax.height,
        "#d4edda",
        0.55,
        false,
    );

    // Filled histogram bars + crisp outline.
    for b in 0..n_bins {
        let d = densities[b];
        if d <= 0.0 {
            continue;
        }
        let x0 = ax.px(edges[b]);
        let x1 = ax.px(edges[b + 1]);
        let y_top = ax.py(d);
        let h = (ax.bottom() - y_top).max(0.0);
        c.rect(x0, y_top, (x1 - x0).max(0.5), h, "#5b8ec9", 0.52, true);
    }
    let mut step_pts = Vec::with_capacity(n_bins * 2 + 2);
    step_pts.push(ax.p(edges[0], 0.0));
    for b in 0..n_bins {
        step_pts.push(ax.p(edges[b], densities[b]));
        step_pts.push(ax.p(edges[b + 1], densities[b]));
    }
    step_pts.push(ax.p(edges[n_bins], 0.0));
    c.polyline(&step_pts, &Stroke::solid("#1f5a99", 1.7));

    // Unit-Gaussian N(0, 1) overlay curve.
    let n_gauss = 240usize;
    let gauss_pts: Vec<(f64, f64)> = (0..n_gauss)
        .map(|i| {
            let x = x_lo + (x_hi - x_lo) * (i as f64 / (n_gauss - 1) as f64);
            let y = inv_sqrt_2pi * (-0.5 * x * x).exp();
            ax.p(x, y)
        })
        .collect();
    c.polyline(&gauss_pts, &Stroke::solid("#d62728", 2.2));

    // Reference x = 0 line and median pull vertical marker.
    c.line(
        ax.p(0.0, 0.0),
        ax.p(0.0, y_hi),
        &Stroke::dotted("#555555", 1.0),
    );
    if cell.median_pull.is_finite() && cell.median_pull >= x_lo && cell.median_pull <= x_hi {
        let med_color = if cell.passed { "#1e7e34" } else { "#c82333" };
        c.line(
            ax.p(cell.median_pull, 0.0),
            ax.p(cell.median_pull, y_hi * 0.85),
            &Stroke::dashes(med_color, 2.0),
        );
    }

    // Summary & legend box in upper right.
    let status = if cell.passed { "PASS" } else { "FAIL" };
    let mut lines = Vec::new();
    if let Some(title) = &opts.title {
        lines.push(title.clone());
    }
    lines.push(format!(
        "Truth: {} | Fit: {}",
        cell.truth_label, cell.fit_label
    ));
    lines.push(format!(
        "$\\mu_{{\\mathrm{{inj}}}} = {}$ ({}/{} toys)",
        g(cell.injected_mu, 3),
        cell.n_converged,
        cell.n_toys
    ));
    lines.push(format!(
        "Median pull: ${:+.3}$ (Mean: ${:+.3}$)",
        cell.median_pull, cell.mean_pull
    ));
    lines.push(format!(
        "Width: {:.3} | Cov68: {:.1}% | {}",
        cell.pull_width,
        cell.coverage_68 * 100.0,
        status
    ));

    let fsize = 9.5;
    let pad = pt(6.5);
    let row_h = pt(fsize * 1.48);
    let max_w = lines
        .iter()
        .map(|l| measure(l, fsize).0)
        .fold(pt(140.0), f64::max);
    let box_w = (max_w + 2.0 * pad).min(ax.width * 0.56);
    let box_h = 2.0 * pad + (lines.len() + 2) as f64 * row_h;
    let bx = ax.right() - box_w - pt(7.0);
    let by = ax.top + pt(7.0);

    c.rect(bx, by, box_w, box_h, "white", 0.90, false);
    c.polyline(
        &[
            (bx, by),
            (bx + box_w, by),
            (bx + box_w, by + box_h),
            (bx, by + box_h),
            (bx, by),
        ],
        &Stroke::solid("#cccccc", 0.8),
    );
    let mut y = by + pad + 0.5 * row_h;
    for line in &lines {
        c.text(
            bx + pad,
            y,
            line,
            &TextStyle::new(fsize).align(HAlign::Left, VAlign::Center),
        );
        y += row_h;
    }
    // Two compact legend rows (Toys histogram + Unit Gaussian).
    let sw = pt(16.0);
    c.rect(bx + pad, y - pt(4.0), sw, pt(8.0), "#5b8ec9", 0.55, false);
    c.text(
        bx + pad + sw + pt(5.0),
        y,
        "Toy pulls",
        &TextStyle::new(fsize).align(HAlign::Left, VAlign::Center),
    );
    y += row_h;
    c.line(
        (bx + pad, y),
        (bx + pad + sw, y),
        &Stroke::solid("#d62728", 2.2),
    );
    c.text(
        bx + pad + sw + pt(5.0),
        y,
        r"Unit Gaussian $\mathcal{N}(0, 1)$",
        &TextStyle::new(fsize).align(HAlign::Left, VAlign::Center),
    );

    c.end_clip();

    ax.frame(&mut c);
    let tick_style = cms_ticks();
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &labelled(&xticks), &tick_style);
    let left = draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &tick_style);
    xlabel(
        &mut c,
        &ax,
        &format!(r"Pull $({} - \mu_{{\mathrm{{inj}}}}) / \sigma$", study.poi),
        15.0,
        below,
    );
    ylabel(&mut c, &ax, "Probability density", 15.0, left, false);

    c.text(
        ax.left,
        ax.top - pt(7.0),
        &opts.cms_label,
        &TextStyle::new(15.0),
    );
    if let Some(lumi) = &opts.lumi_label {
        c.text(
            ax.right(),
            ax.top - pt(7.0),
            lumi,
            &TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline),
        );
    }

    c.save(out_path)
}

/// Smooth severity color scale for `|median_pull| / threshold` (0 -> soft green, 1 -> warm amber, >=2 -> deep red).
/// Returns `(hex_fill, is_dark_background)` so cell annotations always have crisp contrast.
fn bias_severity_color(abs_pull: f64, threshold: f64) -> (String, bool) {
    if !abs_pull.is_finite() {
        return ("#e0e0e0".to_string(), false);
    }
    let ratio = (abs_pull / threshold.max(1e-6)).clamp(0.0, 2.5);
    // Piecewise linear RGB stops:
    // 0.0 -> (220, 245, 224) soft green
    // 0.7 -> (168, 221, 181) medium green
    // 1.0 -> (254, 224, 144) threshold amber
    // 1.5 -> (244, 109, 67)  coral red
    // 2.5 -> (165, 0, 38)    deep crimson
    let stops: [(f64, [f64; 3]); 5] = [
        (0.0, [224.0, 245.0, 226.0]),
        (0.7, [168.0, 221.0, 181.0]),
        (1.0, [254.0, 224.0, 144.0]),
        (1.5, [244.0, 109.0, 67.0]),
        (2.5, [165.0, 0.0, 38.0]),
    ];
    let mut rgb = stops[stops.len() - 1].1;
    for w in stops.windows(2) {
        if ratio >= w[0].0 && ratio <= w[1].0 {
            let t = (ratio - w[0].0) / (w[1].0 - w[0].0).max(1e-12);
            rgb = [
                w[0].1[0] + t * (w[1].1[0] - w[0].1[0]),
                w[0].1[1] + t * (w[1].1[1] - w[0].1[1]),
                w[0].1[2] + t * (w[1].1[2] - w[0].1[2]),
            ];
            break;
        }
    }
    let (r, gr, b) = (
        rgb[0].round().clamp(0.0, 255.0) as u8,
        rgb[1].round().clamp(0.0, 255.0) as u8,
        rgb[2].round().clamp(0.0, 255.0) as u8,
    );
    let luminance = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2];
    (format!("#{r:02x}{gr:02x}{b:02x}"), luminance < 138.0)
}

fn render_bias_heatmap(
    _study: &BiasStudyResult,
    cells: &[&BiasCellSummary],
    threshold: f64,
    out_path: &Path,
    opts: &BiasPlotOptions,
) -> Result<(), String> {
    // Determine distinct injected_mu values among selected cells.
    let mut mus: Vec<f64> = Vec::new();
    for c in cells {
        if !mus.iter().any(|&m| (m - c.injected_mu).abs() <= 1e-9) {
            mus.push(c.injected_mu);
        }
    }
    let multi_mu = mus.len() > 1;

    // Collect ordered unique row keys `(truth_label, injected_mu)` and column keys `fit_label`.
    let mut rows: Vec<(String, f64, String)> = Vec::new();
    let mut cols: Vec<String> = Vec::new();
    for cell in cells {
        let row_label = if multi_mu {
            format!("{} (μ={})", cell.truth_label, g(cell.injected_mu, 3))
        } else {
            cell.truth_label.clone()
        };
        if !rows
            .iter()
            .any(|(tl, mu, _)| tl == &cell.truth_label && (*mu - cell.injected_mu).abs() <= 1e-9)
        {
            rows.push((cell.truth_label.clone(), cell.injected_mu, row_label));
        }
        if !cols.iter().any(|fl| fl == &cell.fit_label) {
            cols.push(cell.fit_label.clone());
        }
    }
    // Put "envelope" cleanly as the rightmost summary column if present.
    if let Some(env_pos) = cols.iter().position(|c| c == "envelope") {
        let env = cols.remove(env_pos);
        cols.push(env);
    }

    let n_rows = rows.len().max(1);
    let n_cols = cols.len().max(1);

    let fig_w = (2.8 + 1.35 * n_cols as f64).clamp(6.8, 12.5);
    let fig_h = (2.3 + 0.95 * n_rows as f64).clamp(5.2, 10.5);
    let mut c = Canvas::new(fig_w, fig_h);

    let ax = Axes::at(
        &c,
        [0.23, 0.17, 0.60, 0.72],
        Scale::linear(0.0, n_cols as f64),
        Scale::linear(0.0, n_rows as f64),
    );
    let cax = Axes::at(
        &c,
        [0.86, 0.17, 0.032, 0.72],
        Scale::linear(0.0, 1.0),
        Scale::linear(0.0, 2.5 * threshold),
    );

    // Draw annotated heatmap cells (row 0 at top).
    for (r_idx, (truth_lbl, mu_val, _)) in rows.iter().enumerate() {
        let y_top = ax.py((n_rows - r_idx) as f64);
        let y_bot = ax.py((n_rows - r_idx - 1) as f64);
        let cell_h = (y_bot - y_top).max(1.0);
        for (c_idx, fit_lbl) in cols.iter().enumerate() {
            let x_l = ax.px(c_idx as f64);
            let x_r = ax.px((c_idx + 1) as f64);
            let cell_w = (x_r - x_l).max(1.0);
            let cell_opt = cells.iter().copied().find(|cell| {
                &cell.truth_label == truth_lbl
                    && &cell.fit_label == fit_lbl
                    && (cell.injected_mu - *mu_val).abs() <= 1e-9
            });

            if let Some(cell) = cell_opt {
                let (fill, dark) = bias_severity_color(cell.median_pull.abs(), threshold);
                c.rect(x_l, y_top, cell_w, cell_h, &fill, 1.0, true);
                let txt_color = if dark { "white" } else { "#111111" };
                let cx = 0.5 * (x_l + x_r);
                let cy = 0.5 * (y_top + y_bot);
                let main_text = if cell.median_pull.is_finite() {
                    format!("{:+.3}", cell.median_pull)
                } else {
                    "N/A".to_string()
                };
                let sub_text = if cell.pull_width.is_finite() {
                    format!(
                        "w={:.2} | {:.0}%",
                        cell.pull_width,
                        cell.coverage_68 * 100.0
                    )
                } else {
                    format!("{}/{}", cell.n_converged, cell.n_toys)
                };
                c.text(
                    cx,
                    cy - pt(6.5),
                    &main_text,
                    &TextStyle::new(11.5)
                        .color(txt_color)
                        .align(HAlign::Center, VAlign::Center),
                );
                c.text(
                    cx,
                    cy + pt(7.5),
                    &sub_text,
                    &TextStyle::new(8.2)
                        .color(txt_color)
                        .align(HAlign::Center, VAlign::Center),
                );
            } else {
                c.rect(x_l, y_top, cell_w, cell_h, "#f2f2f2", 1.0, true);
            }

            // Crisp white cell grid separators.
            c.polyline(
                &[
                    (x_l, y_top),
                    (x_r, y_top),
                    (x_r, y_bot),
                    (x_l, y_bot),
                    (x_l, y_top),
                ],
                &Stroke::solid("white", 1.5),
            );
        }
    }

    // Highlight the "envelope" column boundary slightly if present with other columns.
    if cols.len() > 1 && cols.last().map(String::as_str) == Some("envelope") {
        let sep_x = ax.px((cols.len() - 1) as f64);
        c.line(
            (sep_x, ax.top),
            (sep_x, ax.bottom()),
            &Stroke::solid("#222222", 1.8),
        );
    }

    ax.frame(&mut c);

    // Column labels along bottom.
    for (c_idx, fit_lbl) in cols.iter().enumerate() {
        let cx = ax.px(c_idx as f64 + 0.5);
        c.text(
            cx,
            ax.bottom() + pt(12.0),
            fit_lbl,
            &TextStyle::new(10.5).align(HAlign::Center, VAlign::Top),
        );
    }
    xlabel(&mut c, &ax, "Fit PDF", 13.5, pt(28.0));

    // Row labels along left.
    let mut max_row_w = 0.0_f64;
    for (r_idx, (_, _, row_lbl)) in rows.iter().enumerate() {
        let cy = ax.py((n_rows - r_idx) as f64 - 0.5);
        let (w, _, _) = measure(row_lbl, 10.0);
        max_row_w = max_row_w.max(w);
        c.text(
            ax.left - pt(8.0),
            cy,
            row_lbl,
            &TextStyle::new(10.0).align(HAlign::Right, VAlign::Center),
        );
    }
    ylabel(
        &mut c,
        &ax,
        "Truth PDF",
        13.5,
        (max_row_w + pt(14.0)).min(ax.left - pt(16.0)).max(pt(24.0)),
        false,
    );

    // Colorbar on the right showing |median pull| and explicit pass threshold tick.
    let n_cb = 128usize;
    let cb_max = 2.5 * threshold;
    for i in 0..n_cb {
        let val = cb_max * (i as f64 + 0.5) / n_cb as f64;
        let (col_hex, _) = bias_severity_color(val, threshold);
        let y0 = cax.top + cax.height * (1.0 - (i + 1) as f64 / n_cb as f64);
        let y1 = cax.top + cax.height * (1.0 - i as f64 / n_cb as f64);
        c.rect(
            cax.left,
            y0,
            cax.width,
            (y1 - y0).max(0.5),
            &col_hex,
            1.0,
            true,
        );
    }
    cax.frame(&mut c);
    // Threshold marker line across colorbar.
    let y_thr = cax.py(threshold);
    c.line(
        (cax.left, y_thr),
        (cax.right(), y_thr),
        &Stroke::solid("black", 1.8),
    );
    let cb_ticks = [
        (0.0, "0.00".to_string()),
        (threshold, format!("{threshold:.2} (thr)")),
        (cb_max, format!("{cb_max:.2}")),
    ];
    for (val, lbl) in &cb_ticks {
        let py = cax.py(*val);
        c.line(
            (cax.right(), py),
            (cax.right() + pt(3.5), py),
            &Stroke::solid("black", 0.8),
        );
        c.text(
            cax.right() + pt(5.5),
            py,
            lbl,
            &TextStyle::new(9.0).align(HAlign::Left, VAlign::Center),
        );
    }
    ylabel(
        &mut c,
        &cax,
        r"$|\mathrm{median\ pull}|$",
        12.0,
        pt(54.0),
        true,
    );

    // CMS Preliminary, optional title, and lumi header.
    c.text(
        ax.left,
        ax.top - pt(8.0),
        &opts.cms_label,
        &TextStyle::new(14.5),
    );
    if let Some(title) = &opts.title {
        c.text(
            ax.left + ax.width * 0.5,
            ax.top - pt(24.0),
            title,
            &TextStyle::new(12.0).align(HAlign::Center, VAlign::Baseline),
        );
    }
    if let Some(lumi) = &opts.lumi_label {
        c.text(
            ax.right(),
            ax.top - pt(8.0),
            lumi,
            &TextStyle::new(12.5).align(HAlign::Right, VAlign::Baseline),
        );
    }

    c.save(out_path)
}
