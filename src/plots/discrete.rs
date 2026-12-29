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

use super::axes::{header, widest, xlabel, ylabel, Axes, Scale, Ticks};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::heatmap::color_bar;
use super::histogram::{steps, Bins};
use super::legend::{text_lines, Legend, Swatch};
use super::scan::{draw_levels, LEVEL_1SIGMA, LEVEL_2SIGMA};
use super::{CMS_TEXT, DELTA_NLL_TITLE};
use crate::discrete::{BiasCellSummary, BiasStudyResult, EnvelopePoint, EnvelopeScanResult};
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

    let mut points: Vec<&EnvelopePoint> = scan
        .points
        .iter()
        .filter(|p| p.poi_val.is_finite() && p.delta_2nll.is_finite())
        .collect();
    if points.len() < 2 {
        return Err("plot_envelope_scan: fewer than 2 finite envelope points".into());
    }
    points.sort_by(|a, b| a.poi_val.total_cmp(&b.poi_val));

    let scanned = (points[0].poi_val, points[points.len() - 1].poi_val);
    let (x_lo, x_hi) = opts.x_range.unwrap_or(scanned);
    if !(x_lo.is_finite() && x_hi.is_finite() && x_hi > x_lo) {
        return Err(format!(
            "plot_envelope_scan: invalid x range [{x_lo}, {x_hi}]"
        ));
    }
    let in_range = |x: f64| x >= x_lo && x <= x_hi;
    let y_hi = opts.y_max.unwrap_or_else(|| {
        // headroom above 2-sigma (3.8415) and for the legend box
        let visible = points.iter().filter(|p| in_range(p.poi_val));
        let highest = visible.map(|p| p.delta_2nll).fold(0.0, f64::max);
        (highest.clamp(5.0, 12.0) * 1.38).max(7.5)
    });
    if !(y_hi.is_finite() && y_hi > 0.0) {
        return Err(format!("plot_envelope_scan: invalid y_max {y_hi}"));
    }

    let mut c = Canvas::new(7.4, 6.2);
    let ax = Axes::at(
        &c,
        [0.14, 0.14, 0.81, 0.77],
        Scale::linear(x_lo, x_hi),
        Scale::linear(0.0, y_hi),
    );
    let ticks = Ticks::new(&ax, 13.0);
    ax.clip(&mut c);
    ticks.grid(&mut c, &ax, &Stroke::dotted("#dddddd", 0.7));
    let levels = [
        (LEVEL_1SIGMA, r"68% CL ($1\sigma$)"),
        (LEVEL_2SIGMA, r"95% CL ($2\sigma$)"),
    ];
    draw_levels(&mut c, &ax, "#777777", levels);

    if opts.show_switching_points {
        let line = Stroke::dashed("#999999", 1.0, &[2.5, 2.5]);
        let switches = scan.switching_points.iter().map(|s| s.0);
        for x in switches.filter(|x| in_range(*x)) {
            let px = ax.px(x);
            c.line((px, ax.bottom()), (px, ax.top), &line);
            c.marker(px, ax.bottom() - pt(3.5), 4.0, "#666666");
        }
    }
    let ends = scan.interval_68.map_or(vec![], |(lo, hi)| vec![lo, hi]);
    for x in ends.into_iter().filter(|x| in_range(*x)) {
        if LEVEL_1SIGMA <= y_hi {
            let drop_line = Stroke::dotted("#444444", 1.0);
            c.line(ax.p(x, 0.0), ax.p(x, LEVEL_1SIGMA), &drop_line);
        }
    }

    // the candidates' curves, broken where a candidate was not evaluated
    let mut candidate_entries = Vec::new();
    let candidates = best_candidates(scan, &points, opts.max_candidate_curves);
    for (&candidate, color) in candidates.iter().zip(CANDIDATE_COLORS.iter().cycle()) {
        let stroke = Stroke::solid(color, 1.55).alpha(0.82);
        let known = |p: &&EnvelopePoint| candidate_height(p, candidate).is_some();
        for run in points.chunk_by(|a, b| known(a) && known(b)) {
            let curve: Vec<(f64, f64)> = run
                .iter()
                .filter_map(|p| Some(ax.p(p.poi_val, candidate_height(p, candidate)?.max(0.0))))
                .collect();
            c.polyline(&curve, &stroke);
        }
        candidate_entries.push((Swatch::Line(stroke), scan.combo_labels[candidate].clone()));
    }

    let averaged: Vec<(f64, f64)> = points
        .iter()
        .filter(|p| opts.show_bma && p.bma_delta_2nll.is_finite())
        .map(|p| ax.p(p.poi_val, p.bma_delta_2nll.max(0.0)))
        .collect();
    let average_stroke = Stroke::dotted("#333333", 2.0);
    c.polyline(&averaged, &average_stroke);

    let envelope: Vec<(f64, f64)> = points
        .iter()
        .map(|p| ax.p(p.poi_val, p.delta_2nll.max(0.0)))
        .collect();
    let envelope_stroke = Stroke::solid("black", 2.7);
    c.polyline(&envelope, &envelope_stroke);
    if opts.show_points {
        for &(px, py) in &envelope {
            c.marker(px, py, 4.2, "black");
        }
    }

    let fit = &scan.best_fit.best_fit;
    let poi = fit.names.iter().position(|name| name == &scan.poi);
    let best = poi.and_then(|i| fit.values.get(i).copied());
    if let Some(x) = best.filter(|x| in_range(*x)) {
        c.marker(ax.px(x), ax.py(0.0), 6.0, "black");
    }

    let mut results: Vec<String> = opts.title.iter().cloned().collect();
    results.extend(result_lines(scan, best));
    let mut entries = vec![(Swatch::Line(envelope_stroke), "Envelope (min)".to_string())];
    if averaged.len() >= 2 {
        entries.push((Swatch::Line(average_stroke), "Laplace-BMA".to_string()));
    }
    entries.extend(candidate_entries);
    draw_envelope_legend(&mut c, &ax, &results, &entries);
    c.end_clip();

    let titles = [
        opts.x_label.as_deref().unwrap_or(&scan.poi),
        opts.y_label.as_deref().unwrap_or(DELTA_NLL_TITLE),
    ];
    ticks.finish(&mut c, &ax, titles, 15.5);
    header(&mut c, &ax, &opts.cms_label, opts.lumi_label.as_deref());
    c.save(out_path)
}

/// `2 delta NLL` of a candidate at a scan point, if it was evaluated there.
fn candidate_height(point: &EnvelopePoint, candidate: usize) -> Option<f64> {
    let height = point.per_combo_delta_2nll.get(candidate).copied();
    height.filter(|v| v.is_finite())
}

/// The `most` candidates with the lowest minima, lowest first, among those evaluated at two points or more.
fn best_candidates(
    scan: &EnvelopeScanResult,
    points: &[&EnvelopePoint],
    most: usize,
) -> Vec<usize> {
    let mut candidates: Vec<(f64, usize)> = Vec::new();
    for i in 0..scan.combo_labels.len() {
        let heights: Vec<f64> = points
            .iter()
            .filter_map(|p| candidate_height(p, i))
            .collect();
        if heights.len() >= 2 {
            candidates.push((heights.into_iter().fold(f64::INFINITY, f64::min), i));
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    candidates.truncate(most);
    candidates.into_iter().map(|(_, i)| i).collect()
}

/// The best fit with its 68% interval, and the number of switches between the PDFs.
fn result_lines(scan: &EnvelopeScanResult, best: Option<f64>) -> Vec<String> {
    let poi = &scan.poi;
    let mut lines = Vec::new();
    match (best, scan.interval_68) {
        (Some(x), Some((lo, hi))) => {
            let (down, up) = (g((x - lo).max(0.0), 3), g((hi - x).max(0.0), 3));
            let x = g(x, 3);
            lines.push(format!("${poi} = {x}_{{-{down}}}^{{+{up}}}$ (68% CL)"));
        }
        (Some(x), None) => lines.push(format!("${poi} = {}$", g(x, 4))),
        (None, _) => {}
    }
    match scan.switching_points.len() {
        0 => {}
        1 => lines.push("1 PDF switch".into()),
        n => lines.push(format!("{n} PDF switches")),
    }
    lines
}

/// The card with the results and the legend, centred below the top of the axes. Five entries or more are set in two
/// columns, so that the card stays clear of the minimum.
fn draw_envelope_legend(
    c: &mut Canvas,
    ax: &Axes,
    results: &[String],
    entries: &[(Swatch, String)],
) {
    let (size, row) = (10.0, pt(10.0 * 1.42));
    let legend = Legend {
        size: 9.5,
        row: pt(9.5 * 1.40),
        swatch: pt(18.0),
        gap: pt(5.5),
    };
    let (columns, column_gap) = if entries.len() >= 5 {
        (2, pt(12.0))
    } else {
        (1, 0.0)
    };
    let rows = entries.len().div_ceil(columns);
    let legend_width = legend.width(entries) * columns as f64 + column_gap * (columns - 1) as f64;
    let pad = pt(6.5);
    let content = legend_width.max(widest(results, size));
    let width = (content + 2.0 * pad).min(ax.width - 2.0 * pt(6.0));
    let gap = if results.is_empty() { 0.0 } else { pt(3.5) };
    let height = 2.0 * pad + results.len() as f64 * row + gap + rows as f64 * legend.row;
    let left = ax.left + (ax.width - width) * 0.5;
    let top = ax.top + pt(7.0);
    c.card(left, top, width, height, 0.90, "#cccccc");

    let first = (left + width * 0.5, top + pad + 0.5 * row);
    text_lines(c, first, HAlign::Center, results, size, row);
    let first_entry = top + pad + results.len() as f64 * row + gap + 0.5 * legend.row;
    let step = (width - 2.0 * pad + column_gap) / columns as f64;
    for (column, entries) in entries.chunks(rows).enumerate() {
        let x = left + pad + column as f64 * step;
        legend.draw(c, x, first_entry, entries);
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
        BiasPlotMode::Heatmap => render_bias_heatmap(&selected, threshold, out_path, opts),
    }
}

fn render_pull_histogram(
    study: &BiasStudyResult,
    cell: &BiasCellSummary,
    threshold: f64,
    out_path: &Path,
    opts: &BiasPlotOptions,
) -> Result<(), String> {
    let pulls = cell.pulls.iter().copied();
    let finite: Vec<f64> = pulls.filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return Err(format!(
            "plot_bias_study: cell ({} -> {}) has no finite pulls to histogram",
            cell.truth_label, cell.fit_label
        ));
    }
    let largest = finite.iter().map(|v| v.abs()).fold(3.5, f64::max).min(6.0);
    let limit = (largest * 1.12).ceil().max(4.0);
    let auto_bins = || ((finite.len() as f64).sqrt().round() as usize).clamp(12, 36);
    let bins = Bins {
        lo: -limit,
        hi: limit,
        n: opts.bins.unwrap_or_else(auto_bins).max(4),
    };
    let mut counts = vec![0usize; bins.n];
    for bin in finite.iter().filter_map(|&pull| bins.find(pull)) {
        counts[bin] += 1;
    }
    // a probability density, so that the unit Gaussian overlays directly
    let norm = (finite.len() as f64) * bins.width();
    let densities: Vec<f64> = counts.iter().map(|&count| count as f64 / norm).collect();
    let gaussian = |x: f64| 1.0 / (2.0 * PI).sqrt() * (-0.5 * x * x).exp();
    let y_hi = densities.iter().copied().fold(gaussian(0.0), f64::max) * 1.38;

    let mut c = Canvas::new(7.4, 6.0);
    let ax = Axes::at(
        &c,
        [0.14, 0.14, 0.81, 0.77],
        Scale::linear(bins.lo, bins.hi),
        Scale::linear(0.0, y_hi),
    );
    let ticks = Ticks::new(&ax, 13.0);
    ax.clip(&mut c);
    ticks.grid(&mut c, &ax, &Stroke::dotted("#dddddd", 0.7));

    // the band of medians that pass
    let (left, right) = (ax.px(-threshold), ax.px(threshold));
    let width = (right - left).max(1.0);
    c.rect(left, ax.top, width, ax.height, "#d4edda", 0.55, false);

    let edges = bins.edges();
    for (edge, &density) in edges.windows(2).zip(&densities) {
        if density > 0.0 {
            let (left, top) = ax.p(edge[0], density);
            let width = (ax.px(edge[1]) - left).max(0.5);
            let height = (ax.bottom() - top).max(0.0);
            c.rect(left, top, width, height, "#5b8ec9", 0.52, true);
        }
    }
    steps(
        &mut c,
        &ax,
        &edges,
        &densities,
        &Stroke::solid("#1f5a99", 1.7),
    );
    let gaussian_stroke = Stroke::solid("#d62728", 2.2);
    let curve: Vec<(f64, f64)> = (0..240)
        .map(|i| bins.lo + (bins.hi - bins.lo) * (i as f64 / 239.0))
        .map(|x| ax.p(x, gaussian(x)))
        .collect();
    c.polyline(&curve, &gaussian_stroke);
    let zero = Stroke::dotted("#555555", 1.0);
    c.line(ax.p(0.0, 0.0), ax.p(0.0, y_hi), &zero);
    let median = cell.median_pull;
    if median >= bins.lo && median <= bins.hi {
        let color = if cell.passed { "#1e7e34" } else { "#c82333" };
        let (from, to) = (ax.p(median, 0.0), ax.p(median, y_hi * 0.85));
        c.line(from, to, &Stroke::dashes(color, 2.0));
    }

    let mut results: Vec<String> = opts.title.iter().cloned().collect();
    results.extend([
        format!("Truth: {} | Fit: {}", cell.truth_label, cell.fit_label),
        format!(
            r"$\mu_{{\mathrm{{inj}}}} = {}$ ({}/{} toys)",
            g(cell.injected_mu, 3),
            cell.n_converged,
            cell.n_toys
        ),
        format!(
            "Median pull: ${median:+.3}$ (Mean: ${:+.3}$)",
            cell.mean_pull
        ),
        format!(
            "Width: {:.3} | Cov68: {:.1}% | {}",
            cell.pull_width,
            cell.coverage_68 * 100.0,
            if cell.passed { "PASS" } else { "FAIL" }
        ),
    ]);
    let legend = Legend {
        size: 9.5,
        row: pt(9.5 * 1.48),
        swatch: pt(16.0),
        gap: pt(5.0),
    };
    let toys = Swatch::Patch {
        fill: "#5b8ec9",
        opacity: 0.55,
        height: pt(8.0),
        border: None,
    };
    let entries = [
        (toys, "Toy pulls".to_string()),
        (
            Swatch::Line(gaussian_stroke),
            r"Unit Gaussian $\mathcal{N}(0, 1)$".to_string(),
        ),
    ];
    let pad = pt(6.5);
    let content = widest(&results, legend.size).max(pt(140.0));
    let width = (content + 2.0 * pad).min(ax.width * 0.56);
    let height = 2.0 * pad + (results.len() + entries.len()) as f64 * legend.row;
    let left = ax.right() - width - pt(7.0);
    let top = ax.top + pt(7.0);
    c.card(left, top, width, height, 0.90, "#cccccc");
    let first = (left + pad, top + pad + 0.5 * legend.row);
    let (size, row) = (legend.size, legend.row);
    let next = text_lines(&mut c, first, HAlign::Left, &results, size, row);
    legend.draw(&mut c, left + pad, next, &entries);
    c.end_clip();

    let x_title = format!(r"Pull $({} - \mu_{{\mathrm{{inj}}}}) / \sigma$", study.poi);
    ticks.finish(&mut c, &ax, [&x_title, "Probability density"], 15.0);
    header(&mut c, &ax, &opts.cms_label, opts.lumi_label.as_deref());
    c.save(out_path)
}

/// Smooth severity color scale for `|median_pull| / threshold` (0 -> soft green, 1 -> warm amber, >=2 -> deep red).
/// Returns `(hex_fill, is_dark_background)` so cell annotations always have crisp contrast.
fn bias_severity_color(abs_pull: f64, threshold: f64) -> (String, bool) {
    if !abs_pull.is_finite() {
        return ("#e0e0e0".to_string(), false);
    }
    let ratio = (abs_pull / threshold.max(1e-6)).clamp(0.0, 2.5);
    // Piecewise linear RGB stops: soft green, medium green, amber at the threshold, coral red, deep crimson
    let stops: [(f64, [f64; 3]); 5] = [
        (0.0, [224.0, 245.0, 226.0]),
        (0.7, [168.0, 221.0, 181.0]),
        (1.0, [254.0, 224.0, 144.0]),
        (1.5, [244.0, 109.0, 67.0]),
        (2.5, [165.0, 0.0, 38.0]),
    ];
    let right = (1..4).find(|&i| ratio <= stops[i].0).unwrap_or(4);
    let ((r0, from), (r1, to)) = (stops[right - 1], stops[right]);
    let t = (ratio - r0) / (r1 - r0);
    let [red, green, blue] = [0, 1, 2].map(|i| from[i] + t * (to[i] - from[i]));
    let [r, gr, b] = [red, green, blue].map(|v| v.round() as u8);
    let luminance = 0.299 * red + 0.587 * green + 0.114 * blue;
    (format!("#{r:02x}{gr:02x}{b:02x}"), luminance < 138.0)
}

fn render_bias_heatmap(
    cells: &[&BiasCellSummary],
    threshold: f64,
    out_path: &Path,
    opts: &BiasPlotOptions,
) -> Result<(), String> {
    // one row per truth and injected signal, one column per fit, both in the study's order
    let same_mu = |a: f64, b: f64| (a - b).abs() <= 1e-9;
    let mut rows: Vec<(&str, f64)> = Vec::new();
    let mut columns: Vec<&str> = Vec::new();
    for cell in cells {
        let (truth, mu) = (cell.truth_label.as_str(), cell.injected_mu);
        if !rows.iter().any(|row| row.0 == truth && same_mu(row.1, mu)) {
            rows.push((truth, mu));
        }
        if !columns.contains(&cell.fit_label.as_str()) {
            columns.push(&cell.fit_label);
        }
    }
    let several_mu = rows.iter().any(|row| !same_mu(row.1, rows[0].1));
    // the envelope is the summary: the rightmost column
    columns.sort_by_key(|fit| *fit == "envelope");

    let (n_rows, n_columns) = (rows.len(), columns.len());
    let mut c = Canvas::new(
        (2.8 + 1.35 * n_columns as f64).clamp(6.8, 12.5),
        (2.3 + 0.95 * n_rows as f64).clamp(5.2, 10.5),
    );
    let ax = Axes::at(
        &c,
        [0.23, 0.17, 0.60, 0.72],
        Scale::linear(0.0, n_columns as f64),
        Scale::linear(0.0, n_rows as f64),
    );

    // the cells, the first row at the top
    for (i, &(truth, mu)) in rows.iter().enumerate() {
        let (top, bottom) = (ax.py((n_rows - i) as f64), ax.py((n_rows - i - 1) as f64));
        let height = (bottom - top).max(1.0);
        for (j, &fit) in columns.iter().enumerate() {
            let (left, right) = (ax.px(j as f64), ax.px((j + 1) as f64));
            let width = (right - left).max(1.0);
            let cell = cells.iter().find(|cell| {
                cell.truth_label == truth && cell.fit_label == fit && same_mu(cell.injected_mu, mu)
            });
            if let Some(cell) = cell {
                let (fill, dark) = bias_severity_color(cell.median_pull.abs(), threshold);
                c.rect(left, top, width, height, &fill, 1.0, true);
                let color = if dark { "white" } else { "#111111" };
                let (x, y) = (0.5 * (left + right), 0.5 * (top + bottom));
                let [median, details] = cell_text(cell);
                for (text, size, dy) in [(median, 11.5, -6.5), (details, 8.2, 7.5)] {
                    let style = TextStyle::new(size).color(color);
                    let style = style.align(HAlign::Center, VAlign::Center);
                    c.text(x, y + pt(dy), &text, &style);
                }
            } else {
                c.rect(left, top, width, height, "#f2f2f2", 1.0, true);
            }
            let separator = Stroke::solid("white", 1.5);
            c.outline(left, top, right - left, bottom - top, &separator);
        }
    }
    if n_columns > 1 && columns[n_columns - 1] == "envelope" {
        let x = ax.px((n_columns - 1) as f64);
        c.line(
            (x, ax.top),
            (x, ax.bottom()),
            &Stroke::solid("#222222", 1.8),
        );
    }
    ax.frame(&mut c);

    let style = TextStyle::new(10.5).align(HAlign::Center, VAlign::Top);
    for (j, fit) in columns.iter().enumerate() {
        c.text(ax.px(j as f64 + 0.5), ax.bottom() + pt(12.0), fit, &style);
    }
    xlabel(&mut c, &ax, "Fit PDF", 13.5, pt(28.0));

    let style = TextStyle::new(10.0).align(HAlign::Right, VAlign::Center);
    let mut widest_row = 0.0_f64;
    for (i, (truth, mu)) in rows.iter().enumerate() {
        let label = if several_mu {
            format!("{truth} (μ={})", g(*mu, 3))
        } else {
            truth.to_string()
        };
        widest_row = widest_row.max(measure(&label, 10.0).0);
        let y = ax.py((n_rows - i) as f64 - 0.5);
        c.text(ax.left - pt(8.0), y, &label, &style);
    }
    let reach = (widest_row + pt(14.0)).min(ax.left - pt(16.0));
    ylabel(&mut c, &ax, "Truth PDF", 13.5, reach.max(pt(24.0)), false);

    draw_severity_bar(&mut c, threshold);

    let cms_style = TextStyle::new(14.5);
    c.text(ax.left, ax.top - pt(8.0), &opts.cms_label, &cms_style);
    if let Some(title) = &opts.title {
        let style = TextStyle::new(12.0).align(HAlign::Center, VAlign::Baseline);
        c.text(ax.left + ax.width * 0.5, ax.top - pt(24.0), title, &style);
    }
    if let Some(lumi) = &opts.lumi_label {
        let style = TextStyle::new(12.5).align(HAlign::Right, VAlign::Baseline);
        c.text(ax.right(), ax.top - pt(8.0), lumi, &style);
    }
    c.save(out_path)
}

/// The two lines in a cell: the median pull, and the width with the coverage (else how many toys converged).
fn cell_text(cell: &BiasCellSummary) -> [String; 2] {
    let median = if cell.median_pull.is_finite() {
        format!("{:+.3}", cell.median_pull)
    } else {
        "N/A".to_string()
    };
    let details = if cell.pull_width.is_finite() {
        let coverage = cell.coverage_68 * 100.0;
        format!("w={:.2} | {coverage:.0}%", cell.pull_width)
    } else {
        format!("{}/{}", cell.n_converged, cell.n_toys)
    };
    [median, details]
}

/// The colour bar of |median pull|, with a line at the threshold.
fn draw_severity_bar(c: &mut Canvas, threshold: f64) {
    let highest = 2.5 * threshold;
    let bar = Axes::at(
        c,
        [0.86, 0.17, 0.032, 0.72],
        Scale::linear(0.0, 1.0),
        Scale::linear(0.0, highest),
    );
    color_bar(c, &bar, 128, |i| {
        let pull = highest * (i as f64 + 0.5) / 128.0;
        bias_severity_color(pull, threshold).0
    });
    bar.horizontal(c, threshold, &Stroke::solid("black", 1.8));
    let style = TextStyle::new(9.0).align(HAlign::Left, VAlign::Center);
    for (value, label) in [
        (0.0, "0.00".to_string()),
        (threshold, format!("{threshold:.2} (thr)")),
        (highest, format!("{highest:.2}")),
    ] {
        let (x, y) = (bar.right(), bar.py(value));
        c.line((x, y), (x + pt(3.5), y), &Stroke::solid("black", 0.8));
        c.text(x + pt(5.5), y, &label, &style);
    }
    let title = r"$|\mathrm{median\ pull}|$";
    ylabel(c, &bar, title, 12.0, pt(54.0), true);
}
