//! Native zero-ROOT 1D likelihood scan plotter (`plot1DScan.py` equivalent, PNG / SVG / PDF).
//!
//! Renders $-2\Delta\ln L$ curves (primary total scan plus optional `--breakdown` frozen-group overlays such as
//! stat-only or systematic groups) with horizontal $1\sigma$ ($2\Delta\mathrm{NLL} = 1$) and $2\sigma$
//! ($2\Delta\mathrm{NLL} = 3.8415$) reference lines, exact not-a-knot cubic-spline interpolated crossings, and
//! quadrature uncertainty breakdown.
//!
//! ## Bug Fixed vs. CMS Combine `scripts/plot1DScan.py`
//!
//! In Combine's `python/util/plotting.py:1039-1041` and `scripts/plot1DScan.py:67-69,198`, when $2\Delta\mathrm{NLL}$
//! never crosses `1.0` (or `3.8415`) before reaching the left or right boundary of the scan, `FindCrossingsWithSpline`
//! returns `[x_min, x_max]` with `valid_lo/hi = False`, which `plot1DScan.py` silently ignores—printing the scan
//! boundaries as if they were valid 68% CL uncertainties.
//!
//! Here every crossing is represented explicitly as [`Crossing::Crossed`] or [`Crossing::Unbounded`], and any
//! uncrossed side is clearly annotated with `< edge` / `> edge` (one-sided / unbounded) on both the plot and the
//! returned [`ScanPlotResult`].

use std::path::Path;

use serde_json::Value;

use super::axes::{auto_ticks, draw_ticks, grid, labelled, xlabel, ylabel, Axes, Scale, Side};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::{cms_ticks, CMS_TEXT};
use crate::pyfmt::g;
use crate::roots::brentq;

/// $1\sigma$ (68.27% CL) threshold in $2\Delta\mathrm{NLL}$ for 1 degree of freedom.
pub const LEVEL_1SIGMA: f64 = 1.0;
/// 95% CL threshold in $2\Delta\mathrm{NLL}$ for 1 degree of freedom ($F^{-1}_{\chi^2_1}(0.95) \approx 3.8415$).
pub const LEVEL_95: f64 = 3.841_458_820_694_124;
/// Legacy SemVer-compatible alias for [`LEVEL_95`] ($F^{-1}_{\chi^2_1}(0.95) \approx 3.8415$,
/// i.e. 95.00% CL rather than $2\sigma = 4.0$). Prefer [`LEVEL_95`] in new code (`VAL-20`).
#[doc(alias = "LEVEL_95")]
pub const LEVEL_2SIGMA: f64 = LEVEL_95;

/// Default line color palette for primary + overlay/breakdown curves.
const CURVE_COLORS: [&str; 8] = [
    "black", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b",
];

/// Line dash style for scan curves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineStyle {
    Solid,
    Dashed,
    DashDot,
    Dotted,
}

impl LineStyle {
    fn stroke(self, color: &str, width: f64) -> Stroke {
        match self {
            LineStyle::Solid => Stroke::solid(color, width),
            LineStyle::Dashed => Stroke::dashes(color, width),
            LineStyle::DashDot => Stroke::dashed(color, width, &[4.0, 1.6, 1.0, 1.6]),
            LineStyle::Dotted => Stroke::dotted(color, width),
        }
    }
}

const DEFAULT_STYLES: [LineStyle; 4] = [
    LineStyle::Solid,
    LineStyle::Dashed,
    LineStyle::DashDot,
    LineStyle::Dotted,
];

/// One 1D likelihood scan curve: parameter coordinates `x` and $2\Delta\mathrm{NLL}(x)$.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanCurve {
    /// Legend label (e.g. `"Total"`, `"Stat. only"`, `"Freeze theory"`).
    pub label: String,
    /// Parameter coordinates.
    pub x: Vec<f64>,
    /// Twice the negative log-likelihood shift $2\Delta\mathrm{NLL}(x) \ge 0$.
    pub two_delta_nll: Vec<f64>,
    /// Optional SVG color override; auto-assigned from the palette if `None`.
    pub color: Option<String>,
    /// Optional line dash style override; auto-assigned if `None`.
    pub style: Option<LineStyle>,
}

impl ScanCurve {
    /// Construct a `ScanCurve` from `(x, two_delta_nll)` pairs, filtering non-finite points and Combine's
    /// failed-grid sentinel (`deltaNLL >= 9990`, i.e. `two_delta_nll >= 19980`).
    pub fn from_points(label: impl Into<String>, points: &[(f64, f64)]) -> Self {
        let mut x = Vec::with_capacity(points.len());
        let mut y = Vec::with_capacity(points.len());
        for &(xi, yi) in points {
            if xi.is_finite() && yi.is_finite() && yi < 19_980.0 {
                x.push(xi);
                y.push(yi);
            }
        }
        ScanCurve {
            label: label.into(),
            x,
            two_delta_nll: y,
            color: None,
            style: None,
        }
    }

    /// Parse a scan curve from JSON (`{"label": "...", "x": [...], "two_delta_nll": [...]}` or `"2dnll"` / `"y"`).
    pub fn from_json(value: &Value, default_label: &str) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "scan curve JSON must be an object".to_string())?;
        let label = obj
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or(default_label)
            .to_string();
        let x_arr = obj
            .get("x")
            .and_then(Value::as_array)
            .ok_or_else(|| "scan curve JSON missing numeric array 'x'".to_string())?;
        let y_arr = obj
            .get("two_delta_nll")
            .or_else(|| obj.get("2dnll"))
            .or_else(|| obj.get("y"))
            .and_then(Value::as_array)
            .ok_or_else(|| "scan curve JSON missing numeric array 'two_delta_nll'".to_string())?;
        if x_arr.len() != y_arr.len() {
            return Err(format!(
                "scan curve '{label}': x has {} entries, y has {}",
                x_arr.len(),
                y_arr.len()
            ));
        }
        let mut pts = Vec::with_capacity(x_arr.len());
        for (xv, yv) in x_arr.iter().zip(y_arr) {
            if let (Some(x), Some(y)) = (xv.as_f64(), yv.as_f64()) {
                pts.push((x, y));
            }
        }
        let mut curve = Self::from_points(label, &pts);
        if let Some(c) = obj.get("color").and_then(Value::as_str) {
            curve.color = Some(c.to_string());
        }
        Ok(curve)
    }

    /// Set a custom SVG color.
    pub fn with_color(mut self, color: impl Into<String>) -> Self {
        self.color = Some(color.into());
        self
    }

    /// Set a custom line style.
    pub fn with_style(mut self, style: LineStyle) -> Self {
        self.style = Some(style);
        self
    }
}

/// One side (lower or upper) of a likelihood-level crossing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Crossing {
    /// Exact interpolated crossing $x^*$ where $2\Delta\mathrm{NLL}(x^*) = \text{level}$.
    Crossed(f64),
    /// The curve never reached `level` before reaching the scan boundary `edge`.
    Unbounded {
        /// Boundary coordinate of the scan on this side.
        edge: f64,
        /// Curve height $2\Delta\mathrm{NLL}$ at `edge` (strictly below `level`).
        y_at_edge: f64,
    },
}

impl Crossing {
    /// Return `Some(x)` if crossed, or `None` if unbounded at the scan edge.
    pub fn crossed(self) -> Option<f64> {
        match self {
            Crossing::Crossed(x) => Some(x),
            Crossing::Unbounded { .. } => None,
        }
    }

    /// Whether this side reached the target threshold inside the scanned domain.
    pub fn is_crossed(self) -> bool {
        matches!(self, Crossing::Crossed(_))
    }
}

/// Lower and upper crossings of a curve at a given $2\Delta\mathrm{NLL}$ `level`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelInterval {
    /// Target $2\Delta\mathrm{NLL}$ threshold (e.g. `1.0` or `3.8415`).
    pub level: f64,
    /// Lower crossing (searching left from the best fit).
    pub lo: Crossing,
    /// Upper crossing (searching right from the best fit).
    pub hi: Crossing,
}

impl LevelInterval {
    /// Lower error magnitude $\hat x - x_{\mathrm{lo}} \ge 0$ if the lower crossing occurred.
    pub fn err_lo(&self, best_x: f64) -> Option<f64> {
        self.lo.crossed().map(|x| (best_x - x).max(0.0))
    }

    /// Upper error magnitude $x_{\mathrm{hi}} - \hat x \ge 0$ if the upper crossing occurred.
    pub fn err_hi(&self, best_x: f64) -> Option<f64> {
        self.hi.crossed().map(|x| (x - best_x).max(0.0))
    }
}

/// Interpolated minimum and 68% CL ($1\sigma$) / 95% CL intervals for one scan curve, including
/// any disjoint secondary allowed regions (`VAL-11`, `VAL-20`).
#[derive(Debug, Clone, PartialEq)]
#[allow(deprecated)]
pub struct ScanSummary {
    /// Curve legend label.
    pub label: String,
    /// Spline-refined best-fit parameter value $\hat x$.
    pub best_x: f64,
    /// Minimum $2\Delta\mathrm{NLL}$ before re-zeroing (typically `0.0`).
    pub best_y: f64,
    /// Left boundary of the cleaned scan.
    pub x_min: f64,
    /// Right boundary of the cleaned scan.
    pub x_max: f64,
    /// Primary 68% CL ($1\sigma$, $2\Delta\mathrm{NLL} = 1$) interval containing `best_x`.
    pub ci_1sigma: LevelInterval,
    /// Primary 95% CL ($2\Delta\mathrm{NLL} = 3.8415$) interval containing `best_x`.
    pub ci_95: LevelInterval,
    /// Deprecated SemVer-compatible alias for [`ci_95`](Self::ci_95) (`VAL-20`).
    #[deprecated(note = "use `ci_95` (95% CL at 2*DeltaNLL = 3.8415, not 2 sigma = 4.0)")]
    pub ci_2sigma: LevelInterval,
    /// Additional disjoint 68% CL ($2\Delta\mathrm{NLL} \le 1$) allowed intervals not containing `best_x` (`VAL-11`).
    pub secondary_1sigma: Vec<LevelInterval>,
    /// Additional disjoint 95% CL ($2\Delta\mathrm{NLL} \le 3.8415$) allowed intervals not containing `best_x` (`VAL-11`).
    pub secondary_95: Vec<LevelInterval>,
}

impl ScanSummary {
    /// Human-readable 68% CL summary string, explicitly annotating `< edge` / `> edge` whenever a crossing is
    /// missing instead of silently treating the scan boundary as a $1\sigma$ error.
    pub fn format_1sigma(&self, poi: &str) -> String {
        format_interval_text(poi, self.best_x, &self.ci_1sigma)
    }

    /// Human-readable 95% CL summary string with explicit `< edge` / `> edge` unbounded annotations.
    pub fn format_95(&self, poi: &str) -> String {
        format_interval_text(poi, self.best_x, &self.ci_95)
    }

    /// Deprecated alias for [`format_95`](Self::format_95) (`VAL-20`).
    #[deprecated(note = "use `format_95` (95% CL at 2*DeltaNLL = 3.8415)")]
    pub fn format_2sigma(&self, poi: &str) -> String {
        self.format_95(poi)
    }

    /// Mathtext-formatted 68% CL annotation line for `Canvas::text`.
    pub fn format_1sigma_math(&self, poi: &str) -> String {
        format_interval_math(poi, self.best_x, &self.ci_1sigma)
    }

    /// All 68% CL allowed intervals (primary plus any disjoint secondary intervals), sorted left-to-right.
    pub fn all_1sigma_intervals(&self) -> Vec<LevelInterval> {
        let mut all = Vec::with_capacity(1 + self.secondary_1sigma.len());
        all.push(self.ci_1sigma);
        all.extend(self.secondary_1sigma.iter().copied());
        all.sort_by(|a, b| interval_left_key(a).total_cmp(&interval_left_key(b)));
        all
    }

    /// All 95% CL allowed intervals (primary plus any disjoint secondary intervals), sorted left-to-right.
    pub fn all_95_intervals(&self) -> Vec<LevelInterval> {
        let mut all = Vec::with_capacity(1 + self.secondary_95.len());
        all.push(self.ci_95);
        all.extend(self.secondary_95.iter().copied());
        all.sort_by(|a, b| interval_left_key(a).total_cmp(&interval_left_key(b)));
        all
    }
}

fn interval_left_key(iv: &LevelInterval) -> f64 {
    match iv.lo {
        Crossing::Crossed(x) => x,
        Crossing::Unbounded { edge, .. } => edge,
    }
}

/// One quadrature-decomposed uncertainty component from `--breakdown` overlays.
#[derive(Debug, Clone, PartialEq)]
pub struct BreakdownComponent {
    /// Component name (e.g. `"syst"`, `"theory"`, `"stat"`).
    pub label: String,
    /// Lower uncertainty component (`None` if either curve was unbounded on the lower side).
    pub err_lo: Option<f64>,
    /// Upper uncertainty component (`None` if either curve was unbounded on the upper side).
    pub err_hi: Option<f64>,
    /// True if $(\sigma_{m-1}^\pm)^2 < (\sigma_m^\pm)^2$ on either side (e.g. frozen curve hit a deeper minimum).
    pub inverted: bool,
}

/// Options controlling [`plot_scan`].
#[derive(Debug, Clone)]
pub struct ScanPlotOptions {
    /// POI name for the x-axis and interval annotation (e.g. `"r"`).
    pub poi: String,
    /// Optional custom x-axis label (defaults to `poi`).
    pub x_title: Option<String>,
    /// Optional custom y-axis label (defaults to `$-2\Delta\mathrm{ln}\,L$`).
    pub y_title: Option<String>,
    /// Optional explicit y-axis upper bound (default auto with clean headroom above $2\sigma$ and legend).
    pub y_max: Option<f64>,
    /// Optional explicit x-axis range `(lo, hi)` (default full span of the input curves).
    pub x_range: Option<(f64, f64)>,
    /// Optional `--breakdown` component labels for sequential quadrature subtraction across curves
    /// (e.g. `["syst", "stat"]` for 2 curves `[total, stat_only]`, or `["theory", "exp", "stat"]` for 3 curves).
    pub breakdown_labels: Vec<String>,
    /// Optional luminosity / energy header on the upper right (e.g. `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi: Option<String>,
    /// Optional CMS header override (default `CMS Preliminary`).
    pub cms_label: Option<String>,
    /// Optional subtitle / note drawn inside the upper plot area.
    pub title: Option<String>,
    /// Re-zero each curve so its spline minimum sits at $2\Delta\mathrm{NLL} = 0$ (default `true`).
    pub rezero_minimum: bool,
    /// Draw individual grid markers on top of the smooth interpolated curves (default `false`).
    pub show_points: bool,
}

impl Default for ScanPlotOptions {
    fn default() -> Self {
        ScanPlotOptions {
            poi: "r".to_string(),
            x_title: None,
            y_title: None,
            y_max: None,
            x_range: None,
            breakdown_labels: Vec::new(),
            lumi: None,
            cms_label: None,
            title: None,
            rezero_minimum: true,
            show_points: false,
        }
    }
}

/// Quantitative outputs returned alongside rendering a 1D scan plot.
#[derive(Debug, Clone, PartialEq)]
pub struct ScanPlotResult {
    /// Per-curve spline-interpolated minima and $1\sigma$/$2\sigma$ crossing summaries.
    pub summaries: Vec<ScanSummary>,
    /// Quadrature-split uncertainty components (non-empty when `breakdown_labels` are supplied with $\ge 2$ curves).
    pub breakdown: Vec<BreakdownComponent>,
    /// Plain-text annotation lines rendered on the plot (including any `< edge` / `> edge` warnings).
    pub annotations: Vec<String>,
}

/// Compute spline-interpolated minimum, $1\sigma$ and $2\sigma$ crossings for a single [`ScanCurve`].
pub fn analyze_scan(curve: &ScanCurve, rezero_minimum: bool) -> Result<ScanSummary, String> {
    let clean = clean_points(curve)?;
    let interp = Interpolator::new(&clean);
    Ok(summarize_curve(
        &curve.label,
        &clean,
        &interp,
        rezero_minimum,
    ))
}

struct PreparedCurve {
    clean: Vec<(f64, f64)>,
    interp: Interpolator,
    summary: ScanSummary,
    color: String,
    stroke: Stroke,
}

/// Render a 1D $-2\Delta\ln L$ likelihood scan plot (with optional breakdown overlays) to `out` (PNG, SVG, or PDF).
pub fn plot_scan(
    curves: &[ScanCurve],
    out: &Path,
    opts: &ScanPlotOptions,
) -> Result<ScanPlotResult, String> {
    if curves.is_empty() {
        return Err("plot_scan: at least one scan curve is required".into());
    }

    let mut prepared: Vec<PreparedCurve> = Vec::with_capacity(curves.len());
    for (idx, curve) in curves.iter().enumerate() {
        let clean = clean_points(curve)?;
        let interp = Interpolator::new(&clean);
        let summary = summarize_curve(&curve.label, &clean, &interp, opts.rezero_minimum);
        let color = curve
            .color
            .clone()
            .unwrap_or_else(|| CURVE_COLORS[idx % CURVE_COLORS.len()].to_string());
        let style = curve
            .style
            .unwrap_or(DEFAULT_STYLES[idx % DEFAULT_STYLES.len()]);
        let width = if idx == 0 { 2.2 } else { 2.0 };
        let stroke = style.stroke(&color, width);
        prepared.push(PreparedCurve {
            clean,
            interp,
            summary,
            color,
            stroke,
        });
    }

    let summaries: Vec<ScanSummary> = prepared.iter().map(|p| p.summary.clone()).collect();
    let breakdown = compute_breakdown(&summaries, &opts.breakdown_labels);

    // Axis bounds.
    let (auto_x_min, auto_x_max) = prepared
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p.summary.x_min), hi.max(p.summary.x_max))
        });
    let (x_lo, x_hi) = opts.x_range.unwrap_or((auto_x_min, auto_x_max));
    if !(x_lo.is_finite() && x_hi.is_finite() && x_hi > x_lo) {
        return Err(format!("plot_scan: invalid x-axis range [{x_lo}, {x_hi}]"));
    }

    let mut observed_y_max = 0.0f64;
    for p in &prepared {
        let shift = if opts.rezero_minimum {
            p.summary.best_y
        } else {
            0.0
        };
        for &(x, y) in &p.clean {
            if x >= x_lo && x <= x_hi {
                observed_y_max = observed_y_max.max(y - shift);
            }
        }
    }
    let y_hi = opts.y_max.unwrap_or_else(|| {
        // Leave headroom above the 2-sigma line (3.8415) for the top legend & annotation box.
        let base = observed_y_max.clamp(4.5, 12.0);
        (base * 1.32).max(6.5)
    });
    if !(y_hi.is_finite() && y_hi > 0.0) {
        return Err(format!("plot_scan: invalid y_max {y_hi}"));
    }

    // Build annotation lines (plain text for return struct + mathtext for canvas).
    let primary = &summaries[0];
    let mut annotations = vec![primary.format_1sigma(&opts.poi)];
    let mut math_lines = vec![primary.format_1sigma_math(&opts.poi)];
    if !primary.secondary_1sigma.is_empty() {
        let other = format_secondary_intervals(&primary.secondary_1sigma);
        annotations.push(format!("68% CL (other): {other}"));
        math_lines.push(format!("68% CL other: {other}"));
    }
    if !primary.ci_95.lo.is_crossed() || !primary.ci_95.hi.is_crossed() {
        annotations.push(format!("95% CL: {}", primary.format_95(&opts.poi)));
    }
    if !primary.secondary_95.is_empty() {
        let other = format_secondary_intervals(&primary.secondary_95);
        annotations.push(format!("95% CL (other): {other}"));
        math_lines.push(format!("95% CL other: {other}"));
    }
    if !breakdown.is_empty() {
        let (plain_bd, math_bd) = format_breakdown(&breakdown);
        annotations.push(plain_bd);
        math_lines.push(math_bd);
    }
    if let Some(title) = &opts.title {
        annotations.push(title.clone());
        math_lines.push(title.clone());
    }

    // Draw figure.
    let mut c = Canvas::new(7.0, 6.0);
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
        &Stroke::dotted("#cccccc", 0.7),
    );

    // Horizontal 68% CL (1-sigma, 1.0) and 95% CL (3.8415) reference lines (`VAL-20`).
    let ref_stroke = Stroke::dashed("#666666", 1.1, &[4.0, 3.0]);
    for (level, label) in [(LEVEL_1SIGMA, r"68% CL ($1\sigma$)"), (LEVEL_95, "95% CL")] {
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

    // Subtle vertical drop-lines for primary and secondary 68% CL crossings (`VAL-11`).
    let drop_stroke = Stroke::dotted("#888888", 1.0);
    for iv in std::iter::once(&primary.ci_1sigma).chain(&primary.secondary_1sigma) {
        for crossing in [iv.lo, iv.hi] {
            if let Crossing::Crossed(xc) = crossing {
                if xc >= x_lo && xc <= x_hi && LEVEL_1SIGMA <= y_hi {
                    c.line(ax.p(xc, 0.0), ax.p(xc, LEVEL_1SIGMA), &drop_stroke);
                }
            }
        }
    }
    if !primary.secondary_95.is_empty() && LEVEL_95 <= y_hi {
        let drop95 = Stroke::dotted("#aaaaaa", 0.9);
        for iv in &primary.secondary_95 {
            for crossing in [iv.lo, iv.hi] {
                if let Crossing::Crossed(xc) = crossing {
                    if xc >= x_lo && xc <= x_hi {
                        c.line(ax.p(xc, 0.0), ax.p(xc, LEVEL_95), &drop95);
                    }
                }
            }
        }
    }

    // Smooth densely sampled curves (draw secondary overlays first, primary on top).
    let n_dense = 320usize;
    for p in prepared.iter().rev() {
        let shift = if opts.rezero_minimum {
            p.summary.best_y
        } else {
            0.0
        };
        let seg_lo = p.summary.x_min.max(x_lo);
        let seg_hi = p.summary.x_max.min(x_hi);
        if seg_hi > seg_lo {
            let mut poly = Vec::with_capacity(n_dense);
            for i in 0..n_dense {
                let x = seg_lo + (seg_hi - seg_lo) * (i as f64) / ((n_dense - 1) as f64);
                let y = (p.interp.eval(x) - shift).max(0.0);
                poly.push(ax.p(x, y));
            }
            c.polyline(&poly, &p.stroke);
        }
        if opts.show_points {
            for &(x, y) in &p.clean {
                if x >= x_lo && x <= x_hi {
                    c.marker(ax.px(x), ax.py((y - shift).max(0.0)), 4.0, &p.color);
                }
            }
        }
    }

    // Primary minimum marker.
    if primary.best_x >= x_lo && primary.best_x <= x_hi {
        let y0 = if opts.rezero_minimum {
            0.0
        } else {
            primary.best_y.max(0.0)
        };
        c.marker(ax.px(primary.best_x), ax.py(y0), 5.5, &prepared[0].color);
    }

    // Top annotation + legend card (centered near top inside axes frame).
    draw_scan_header_box(&mut c, &ax, &math_lines, &prepared);

    c.end_clip();

    // Frame, ticks, and axis titles.
    ax.frame(&mut c);
    let tick_style = cms_ticks();
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &labelled(&xticks), &tick_style);
    let left = draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &tick_style);
    let x_label = opts.x_title.as_deref().unwrap_or(&opts.poi);
    let y_label = opts
        .y_title
        .as_deref()
        .unwrap_or(r"$-2\Delta\mathrm{ln}\,L$");
    xlabel(&mut c, &ax, x_label, 16.0, below);
    ylabel(&mut c, &ax, y_label, 16.0, left, false);

    // CMS & luminosity headers.
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    if !cms.is_empty() {
        c.text(ax.left, ax.top - pt(7.0), cms, &TextStyle::new(15.0));
    }
    if let Some(lumi) = &opts.lumi {
        c.text(
            ax.right(),
            ax.top - pt(7.0),
            lumi,
            &TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline),
        );
    }

    c.save(out)?;
    Ok(ScanPlotResult {
        summaries,
        breakdown,
        annotations,
    })
}

fn draw_scan_header_box(
    c: &mut Canvas,
    ax: &Axes,
    math_lines: &[String],
    prepared: &[PreparedCurve],
) {
    let text_size = 10.5;
    let legend_size = 10.0;
    let pad = pt(7.0);
    let line_h = pt(text_size * 1.48);
    let leg_h = pt(legend_size * 1.45);
    let swatch_w = pt(20.0);
    let swatch_gap = pt(6.0);

    let max_text_w = math_lines
        .iter()
        .map(|l| measure(l, text_size).0)
        .fold(0.0f64, f64::max);
    let show_legend = prepared.len() > 1 || !prepared[0].summary.label.is_empty();
    let max_leg_w = if show_legend {
        prepared
            .iter()
            .map(|p| swatch_w + swatch_gap + measure(&p.summary.label, legend_size).0)
            .fold(0.0f64, f64::max)
    } else {
        0.0
    };

    let content_w = max_text_w.max(max_leg_w);
    let n_leg = if show_legend { prepared.len() } else { 0 };
    let gap_between = if !math_lines.is_empty() && n_leg > 0 {
        pt(4.0)
    } else {
        0.0
    };
    let box_w = (content_w + 2.0 * pad).min(ax.width - 2.0 * pt(6.0));
    let box_h = 2.0 * pad + math_lines.len() as f64 * line_h + gap_between + n_leg as f64 * leg_h;
    let bx = ax.left + (ax.width - box_w) / 2.0;
    let by = ax.top + pt(8.0);

    // Semi-transparent white card with thin light-gray border.
    c.rect(bx, by, box_w, box_h, "white", 0.88, false);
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

    let mut y = by + pad + 0.5 * line_h;
    for line in math_lines {
        c.text(
            bx + box_w / 2.0,
            y,
            line,
            &TextStyle::new(text_size).align(HAlign::Center, VAlign::Center),
        );
        y += line_h;
    }

    if show_legend {
        y += gap_between + 0.5 * (leg_h - line_h);
        let lx = bx + pad;
        for p in prepared {
            c.line((lx, y), (lx + swatch_w, y), &p.stroke);
            c.text(
                lx + swatch_w + swatch_gap,
                y,
                &p.summary.label,
                &TextStyle::new(legend_size).align(HAlign::Left, VAlign::Center),
            );
            y += leg_h;
        }
    }
}

/// Filter, sort, and deduplicate `(x, y)` points (keeping minimum `y` on duplicate `x`).
fn clean_points(curve: &ScanCurve) -> Result<Vec<(f64, f64)>, String> {
    if curve.x.len() != curve.two_delta_nll.len() {
        return Err(format!(
            "scan curve '{}': x ({}) and two_delta_nll ({}) lengths differ",
            curve.label,
            curve.x.len(),
            curve.two_delta_nll.len()
        ));
    }
    let mut pts: Vec<(f64, f64)> = curve
        .x
        .iter()
        .copied()
        .zip(curve.two_delta_nll.iter().copied())
        .filter(|(x, y)| x.is_finite() && y.is_finite() && *y < 19_980.0)
        .collect();
    if pts.len() < 2 {
        return Err(format!(
            "scan curve '{}': need at least 2 finite points (got {})",
            curve.label,
            pts.len()
        ));
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Collapse duplicate x coordinates, keeping the lowest 2*DeltaNLL.
    let mut dedup: Vec<(f64, f64)> = Vec::with_capacity(pts.len());
    for (x, y) in pts {
        if let Some(last) = dedup.last_mut() {
            if (x - last.0).abs() <= 1e-12 * last.0.abs().max(1.0) {
                last.1 = last.1.min(y);
                continue;
            }
        }
        dedup.push((x, y));
    }
    if dedup.len() < 2 {
        return Err(format!(
            "scan curve '{}': need at least 2 distinct x coordinates",
            curve.label
        ));
    }
    Ok(dedup)
}

/// Piecewise cubic spline (not-a-knot) with automatic fallback to piecewise linear if spline overshoots badly.
enum Interpolator {
    Spline(CubicSpline),
    Linear(Vec<(f64, f64)>),
}

impl Interpolator {
    fn new(pts: &[(f64, f64)]) -> Self {
        let min_y = pts.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        if let Some(spline) = CubicSpline::not_a_knot(pts) {
            // Guard against severe Runge oscillation dipping far below the input grid minimum.
            let mut bad = false;
            for seg in 0..pts.len() - 1 {
                let (x0, x1) = (pts[seg].0, pts[seg + 1].0);
                for k in 1..8 {
                    let x = x0 + (x1 - x0) * (k as f64 / 8.0);
                    let y = spline.eval(x);
                    if !y.is_finite() || y < min_y - 0.5 {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
            }
            if !bad {
                return Interpolator::Spline(spline);
            }
        }
        Interpolator::Linear(pts.to_vec())
    }

    fn eval(&self, x: f64) -> f64 {
        match self {
            Interpolator::Spline(s) => s.eval(x),
            Interpolator::Linear(pts) => eval_linear(pts, x),
        }
    }

    fn find_minimum(&self, pts: &[(f64, f64)]) -> (f64, f64) {
        let mut best = pts[0];
        for &p in pts.iter().skip(1) {
            if p.1 < best.1 {
                best = p;
            }
        }
        if let Interpolator::Spline(s) = self {
            for seg in 0..s.x.len() - 1 {
                let h = s.x[seg + 1] - s.x[seg];
                let (b, c, d) = (s.b[seg], s.c[seg], s.d[seg]);
                // Stationary points of S'(t) = 3 d t^2 + 2 c t + b = 0 inside (0, h), using the
                // cancellation-free Citardauq formula so near-parabolic segments (|d| ~ 1e-13) stay exact.
                let mut candidates = Vec::with_capacity(2);
                let disc = c * c - 3.0 * b * d;
                if disc >= 0.0 {
                    let root = disc.sqrt();
                    let q = -(c + c.signum() * root);
                    if q.abs() > 1e-15 {
                        candidates.push(b / q);
                    }
                    if d.abs() > 1e-15 {
                        candidates.push(q / (3.0 * d));
                    } else if c.abs() > 1e-15 {
                        candidates.push(-b / (2.0 * c));
                    }
                }
                for t in candidates {
                    if t > 0.0 && t < h {
                        let x = s.x[seg] + t;
                        let y = s.eval(x);
                        if y.is_finite() && y < best.1 {
                            best = (x, y);
                        }
                    }
                }
            }
        }
        best
    }
}

fn eval_linear(pts: &[(f64, f64)], x: f64) -> f64 {
    if x <= pts[0].0 {
        return pts[0].1;
    }
    let last = pts.len() - 1;
    if x >= pts[last].0 {
        return pts[last].1;
    }
    let idx = pts
        .partition_point(|p| p.0 < x)
        .saturating_sub(1)
        .min(last - 1);
    let (x0, y0) = pts[idx];
    let (x1, y1) = pts[idx + 1];
    let frac = (x - x0) / (x1 - x0);
    y0 + frac * (y1 - y0)
}

/// Not-a-knot cubic spline ($C^2$, exact on all polynomials up to degree 3).
struct CubicSpline {
    x: Vec<f64>,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
}

impl CubicSpline {
    fn not_a_knot(pts: &[(f64, f64)]) -> Option<Self> {
        let n = pts.len();
        if n < 2 {
            return None;
        }
        let x: Vec<f64> = pts.iter().map(|p| p.0).collect();
        let y: Vec<f64> = pts.iter().map(|p| p.1).collect();
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        if h.iter().any(|&hi| hi <= 0.0 || !hi.is_finite()) {
            return None;
        }
        let delta: Vec<f64> = (0..n - 1).map(|i| (y[i + 1] - y[i]) / h[i]).collect();

        if n == 2 {
            return Some(CubicSpline {
                x,
                a: vec![y[0]],
                b: vec![delta[0]],
                c: vec![0.0],
                d: vec![0.0],
            });
        }
        if n == 3 {
            let c = (delta[1] - delta[0]) / (h[0] + h[1]);
            return Some(CubicSpline {
                x,
                a: vec![y[0], y[1]],
                b: vec![delta[0] - c * h[0], delta[0] + c * h[0]],
                c: vec![c, c],
                d: vec![0.0, 0.0],
            });
        }

        // Solve the (n - 2) x (n - 2) tridiagonal system for interior second derivatives m[1..n-1].
        let k = n - 2;
        let mut lower = vec![0.0; k];
        let mut diag = vec![0.0; k];
        let mut upper = vec![0.0; k];
        let mut rhs = vec![0.0; k];

        for j in 0..k {
            let i = j + 1; // knot index 1..n-2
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

        let inner_m = solve_tridiagonal(&lower, &diag, &upper, &rhs)?;
        let mut m = vec![0.0; n];
        m[1..n - 1].copy_from_slice(&inner_m);
        m[0] = ((h[0] + h[1]) * m[1] - h[0] * m[2]) / h[1];
        m[n - 1] = ((h[n - 3] + h[n - 2]) * m[n - 2] - h[n - 2] * m[n - 3]) / h[n - 3];

        let mut a = Vec::with_capacity(n - 1);
        let mut b = Vec::with_capacity(n - 1);
        let mut c = Vec::with_capacity(n - 1);
        let mut d = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            a.push(y[i]);
            b.push(delta[i] - h[i] * (2.0 * m[i] + m[i + 1]) / 6.0);
            c.push(0.5 * m[i]);
            d.push((m[i + 1] - m[i]) / (6.0 * h[i]));
        }
        Some(CubicSpline { x, a, b, c, d })
    }

    fn eval(&self, x: f64) -> f64 {
        let last = self.x.len() - 1;
        let clamped = x.clamp(self.x[0], self.x[last]);
        let idx = self
            .x
            .partition_point(|&xi| xi < clamped)
            .saturating_sub(1)
            .min(last - 1);
        let t = clamped - self.x[idx];
        ((self.d[idx] * t + self.c[idx]) * t + self.b[idx]) * t + self.a[idx]
    }
}

fn solve_tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Option<Vec<f64>> {
    let n = diag.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let mut c_prime = vec![0.0; n];
    let mut d_prime = vec![0.0; n];
    if diag[0].abs() < 1e-15 {
        return None;
    }
    c_prime[0] = upper[0] / diag[0];
    d_prime[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i] * c_prime[i - 1];
        if denom.abs() < 1e-15 || !denom.is_finite() {
            return None;
        }
        c_prime[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d_prime[i] = (rhs[i] - lower[i] * d_prime[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = d_prime[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d_prime[i] - c_prime[i] * x[i + 1];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

#[allow(deprecated)]
fn summarize_curve(
    label: &str,
    pts: &[(f64, f64)],
    interp: &Interpolator,
    rezero_minimum: bool,
) -> ScanSummary {
    let (best_x, best_y) = interp.find_minimum(pts);
    let shift = if rezero_minimum { best_y } else { 0.0 };
    let x_min = pts[0].0;
    let x_max = pts[pts.len() - 1].0;

    let (ci_1sigma, secondary_1sigma) =
        find_all_intervals(pts, interp, best_x, shift, LEVEL_1SIGMA);
    let (ci_95, secondary_95) = find_all_intervals(pts, interp, best_x, shift, LEVEL_95);

    ScanSummary {
        label: label.to_string(),
        best_x,
        best_y,
        x_min,
        x_max,
        ci_1sigma,
        ci_95,
        ci_2sigma: ci_95,
        secondary_1sigma,
        secondary_95,
    }
}

/// Scan the full domain `[x_min, x_max]` for ALL maximal connected allowed intervals where
/// `interp(x) - shift <= level` (`VAL-11`). Returns `(primary, secondary)` where `primary`
/// contains `best_x` and `secondary` holds all other disjoint allowed regions in ascending order.
fn find_all_intervals(
    pts: &[(f64, f64)],
    interp: &Interpolator,
    best_x: f64,
    shift: f64,
    level: f64,
) -> (LevelInterval, Vec<LevelInterval>) {
    let x_min = pts[0].0;
    let x_max = pts[pts.len() - 1].0;
    let eval_rel = |x: f64| interp.eval(x) - shift;
    let eval_f = |x: f64| eval_rel(x) - level;

    // Dense monotone probe sequence spanning the full domain, always including `best_x`.
    const SUB: usize = 16;
    let mut xs = Vec::with_capacity((pts.len() - 1) * SUB + 2);
    xs.push(x_min);
    for seg in 0..pts.len() - 1 {
        let (a, b) = (pts[seg].0, pts[seg + 1].0);
        for s in 1..=SUB {
            xs.push(a + (b - a) * (s as f64 / SUB as f64));
        }
    }
    if best_x >= x_min && best_x <= x_max {
        xs.push(best_x);
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    let mut probes: Vec<f64> = Vec::with_capacity(xs.len());
    for x in xs {
        if probes
            .last()
            .is_none_or(|&prev| (x - prev).abs() > 1e-13 * prev.abs().max(1.0))
        {
            probes.push(x);
        }
    }

    let solve_root = |x0: f64, f0: f64, x1: f64, f1: f64| -> f64 {
        let (a, b) = (x0.min(x1), x0.max(x1));
        let mut f = |x: f64| eval_rel(x) - level;
        brentq(&mut f, a, b, 1e-9, 1e-9, 100).unwrap_or_else(|_| {
            let denom = f1 - f0;
            if denom.abs() > 1e-15 {
                (x0 + (x1 - x0) * (-f0 / denom)).clamp(a, b)
            } else {
                0.5 * (a + b)
            }
        })
    };

    let mut intervals: Vec<LevelInterval> = Vec::new();
    let mut prev_x = probes[0];
    let mut prev_f = eval_f(prev_x);
    let mut open_lo: Option<Crossing> = if prev_f < 0.0 {
        Some(Crossing::Unbounded {
            edge: x_min,
            y_at_edge: eval_rel(x_min),
        })
    } else if prev_f == 0.0 {
        Some(Crossing::Crossed(x_min))
    } else {
        None
    };

    for &cur_x in probes.iter().skip(1) {
        let cur_f = eval_f(cur_x);
        match open_lo {
            None => {
                if cur_f <= 0.0 {
                    let root = if cur_f == 0.0 {
                        cur_x
                    } else {
                        solve_root(prev_x, prev_f, cur_x, cur_f)
                    };
                    open_lo = Some(Crossing::Crossed(root));
                }
            }
            Some(lo) => {
                if cur_f > 0.0 {
                    let root = if prev_f == 0.0 {
                        prev_x
                    } else {
                        solve_root(prev_x, prev_f, cur_x, cur_f)
                    };
                    intervals.push(LevelInterval {
                        level,
                        lo,
                        hi: Crossing::Crossed(root),
                    });
                    open_lo = None;
                }
            }
        }
        prev_x = cur_x;
        prev_f = cur_f;
    }

    if let Some(lo) = open_lo {
        let hi = if prev_f < 0.0 {
            Crossing::Unbounded {
                edge: x_max,
                y_at_edge: eval_rel(x_max),
            }
        } else {
            Crossing::Crossed(x_max)
        };
        intervals.push(LevelInterval { level, lo, hi });
    }

    if intervals.is_empty() {
        // Curve never dipped below `level` (e.g. degenerate shifted scan with `rezero_minimum = false`).
        return (
            LevelInterval {
                level,
                lo: Crossing::Crossed(best_x),
                hi: Crossing::Crossed(best_x),
            },
            Vec::new(),
        );
    }

    // Select the interval containing `best_x` as primary (or closest to `best_x` if numerical tie).
    let tol = 1e-8 * (x_max - x_min).max(1.0);
    let primary_idx = intervals
        .iter()
        .position(|iv| {
            let lo_ok = match iv.lo {
                Crossing::Crossed(a) => best_x >= a - tol,
                Crossing::Unbounded { .. } => true,
            };
            let hi_ok = match iv.hi {
                Crossing::Crossed(b) => best_x <= b + tol,
                Crossing::Unbounded { .. } => true,
            };
            lo_ok && hi_ok
        })
        .unwrap_or(0);

    let primary = intervals.remove(primary_idx);
    (primary, intervals)
}

fn format_secondary_intervals(intervals: &[LevelInterval]) -> String {
    intervals
        .iter()
        .map(|iv| {
            let lo = match iv.lo {
                Crossing::Crossed(a) => format!("[{}", g(a, 4)),
                Crossing::Unbounded { edge, .. } => format!("(< edge {}", g(edge, 3)),
            };
            let hi = match iv.hi {
                Crossing::Crossed(b) => format!("{}]", g(b, 4)),
                Crossing::Unbounded { edge, .. } => format!("> edge {})", g(edge, 3)),
            };
            format!("{lo}, {hi}")
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn compute_breakdown(summaries: &[ScanSummary], labels: &[String]) -> Vec<BreakdownComponent> {
    if summaries.len() < 2 || labels.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    // Sequential quadrature differences for pairs (0 vs 1), (1 vs 2), ..., then final stat-like component.
    let n_pairs = summaries.len() - 1;
    for i in 0..n_pairs {
        let a = &summaries[i];
        let b = &summaries[i + 1];
        let label = labels
            .get(i)
            .cloned()
            .unwrap_or_else(|| format!("comp{}", i + 1));
        let (err_lo, inv_lo) =
            quad_diff(a.ci_1sigma.err_lo(a.best_x), b.ci_1sigma.err_lo(b.best_x));
        let (err_hi, inv_hi) =
            quad_diff(a.ci_1sigma.err_hi(a.best_x), b.ci_1sigma.err_hi(b.best_x));
        out.push(BreakdownComponent {
            label,
            err_lo,
            err_hi,
            inverted: inv_lo || inv_hi,
        });
    }
    // Last component is the innermost curve's own uncertainty (typically "stat").
    let last = summaries.last().unwrap();
    let last_label = labels
        .get(n_pairs)
        .cloned()
        .unwrap_or_else(|| last.label.clone());
    out.push(BreakdownComponent {
        label: last_label,
        err_lo: last.ci_1sigma.err_lo(last.best_x),
        err_hi: last.ci_1sigma.err_hi(last.best_x),
        inverted: false,
    });
    out
}

fn quad_diff(outer: Option<f64>, inner: Option<f64>) -> (Option<f64>, bool) {
    match (outer, inner) {
        (Some(o), Some(i)) => {
            let d = o * o - i * i;
            if d >= 0.0 {
                (Some(d.sqrt()), false)
            } else {
                (Some(0.0), true)
            }
        }
        _ => (None, false),
    }
}

fn format_interval_text(poi: &str, best_x: f64, iv: &LevelInterval) -> String {
    match (iv.lo, iv.hi) {
        (Crossing::Crossed(lo), Crossing::Crossed(hi)) => format!(
            "{poi} = {} +{} / -{}",
            g(best_x, 4),
            g((hi - best_x).max(0.0), 3),
            g((best_x - lo).max(0.0), 3),
        ),
        (Crossing::Unbounded { edge, .. }, Crossing::Crossed(hi)) => format!(
            "{poi} = {} +{} / (< edge {}; one-sided)",
            g(best_x, 4),
            g((hi - best_x).max(0.0), 3),
            g(edge, 3),
        ),
        (Crossing::Crossed(lo), Crossing::Unbounded { edge, .. }) => format!(
            "{poi} = {} (> edge {}) / -{} (one-sided)",
            g(best_x, 4),
            g(edge, 3),
            g((best_x - lo).max(0.0), 3),
        ),
        (Crossing::Unbounded { edge: e_lo, .. }, Crossing::Unbounded { edge: e_hi, .. }) => {
            format!(
                "{poi} = {} (< edge {}, > edge {}; unbounded)",
                g(best_x, 4),
                g(e_lo, 3),
                g(e_hi, 3),
            )
        }
    }
}

fn format_interval_math(poi: &str, best_x: f64, iv: &LevelInterval) -> String {
    match (iv.lo, iv.hi) {
        (Crossing::Crossed(lo), Crossing::Crossed(hi)) => format!(
            r"${poi} = {}^{{+{}}}_{{-{}}}$",
            g(best_x, 4),
            g((hi - best_x).max(0.0), 3),
            g((best_x - lo).max(0.0), 3),
        ),
        (Crossing::Unbounded { edge, .. }, Crossing::Crossed(hi)) => format!(
            r"${poi} = {}^{{+{}}}$ (< edge {})",
            g(best_x, 4),
            g((hi - best_x).max(0.0), 3),
            g(edge, 3),
        ),
        (Crossing::Crossed(lo), Crossing::Unbounded { edge, .. }) => format!(
            r"${poi} = {}_{{-{}}}$ (> edge {})",
            g(best_x, 4),
            g((best_x - lo).max(0.0), 3),
            g(edge, 3),
        ),
        (Crossing::Unbounded { edge: e_lo, .. }, Crossing::Unbounded { edge: e_hi, .. }) => {
            format!(
                r"${poi} = {}$ (< edge {}, > edge {})",
                g(best_x, 4),
                g(e_lo, 3),
                g(e_hi, 3),
            )
        }
    }
}

fn format_breakdown(components: &[BreakdownComponent]) -> (String, String) {
    let mut plain_parts = Vec::with_capacity(components.len());
    let mut math_parts = Vec::with_capacity(components.len());
    for comp in components {
        let p_hi = comp
            .err_hi
            .map(|v| format!("+{}", g(v, 3)))
            .unwrap_or_else(|| "(> edge)".into());
        let p_lo = comp
            .err_lo
            .map(|v| format!("-{}", g(v, 3)))
            .unwrap_or_else(|| "(< edge)".into());
        let inv = if comp.inverted { "*" } else { "" };
        plain_parts.push(format!("{p_hi}/{p_lo} ({}{inv})", comp.label));

        match (comp.err_lo, comp.err_hi) {
            (Some(lo), Some(hi)) => math_parts.push(format!(
                r"$^{{+{}}}_{{-{}}}$ ({}{inv})",
                g(hi, 3),
                g(lo, 3),
                comp.label
            )),
            _ => math_parts.push(format!("{p_hi}/{p_lo} ({}{inv})", comp.label)),
        }
    }
    (
        format!("breakdown: {}", plain_parts.join("  ")),
        math_parts.join("  "),
    )
}
