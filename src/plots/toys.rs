//! Native zero-ROOT `HybridNew` test-statistic CLs distribution plotter (`plotTestStatCLs.py`
//! equivalent, PNG / SVG / PDF).
//!
//! Renders normalized S+B and B-only toy test-statistic histograms from a [`HypoTestPoint`], with:
//! - shared closed-right binning across both toy distributions and `q_obs`,
//! - exact shaded $p_\mu$ ($\mathrm{CL}_{s+b}$) and $1 - p_b$ ($\mathrm{CL}_b$) tails split
//!   cleanly at $q_{\mathrm{obs}}$ for both [`TailDirection::Right`] (`LHC`, `LHCFC`, `Profile`,
//!   `MLZ`) and [`TailDirection::Left`] (`LEP`, `TEV`),
//! - bold vertical observed-value arrow pointing onto $q_{\mathrm{obs}}$ (or off-range indicator),
//! - auto-placed summary & legend box displaying $r$, $q_{\mathrm{obs}}$, $\mathrm{CL}_s$,
//!   $\mathrm{CL}_{s+b}$, $\mathrm{CL}_b$, and $N_{\mathrm{toys}}$ (S+B / B-only).

use std::path::Path;

use super::axes::{
    auto_ticks, draw_ticks, grid, labelled, log_ticks, xlabel, ylabel, Axes, Scale, Side,
};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::{cms_ticks, CMS_TEXT};
use crate::pyfmt::g;
use crate::toys::{HypoTestPoint, TailDirection, TestStatKind};

/// Configuration for [`plot_hypo_test`].
#[derive(Debug, Clone, Default)]
pub struct ToyPlotOptions {
    /// Number of histogram bins (`None` = automatic Freedman–Diaconis / Sturges choice in `[16, 60]`).
    pub bins: Option<usize>,
    /// Optional explicit x-axis `(min, max)` range (`None` = auto range covering `q_sb`, `q_b`, `q_obs`).
    pub x_range: Option<(f64, f64)>,
    /// Optional test-statistic kind (sets default x-axis label and tail direction).
    pub test_stat: Option<TestStatKind>,
    /// Optional explicit tail direction override (`None` = from `test_stat` or inferred from `point`).
    pub tail: Option<TailDirection>,
    /// Optional custom x-axis title.
    pub x_title: Option<String>,
    /// Optional custom y-axis title (defaults to `"Normalized toys"`).
    pub y_title: Option<String>,
    /// Optional subtitle shown at top of the summary box.
    pub title: Option<String>,
    /// Optional luminosity / energy header (e.g. `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi: Option<String>,
    /// Optional CMS label override (defaults to `CMS Preliminary`).
    pub cms_label: Option<String>,
    /// Use a logarithmic y-axis (default `false`).
    pub log_y: bool,
}

/// Render a `HybridNew` test-statistic CLs comparison plot (normalized S+B and B-only histograms,
/// shaded $p_\mu$ and $1 - p_b$ tails, observed arrow, and legend/summary box) to `out` (PNG,
/// SVG, or PDF by extension).
pub fn plot_hypo_test(
    point: &HypoTestPoint,
    out: &Path,
    opts: &ToyPlotOptions,
) -> Result<(), String> {
    if !point.q_obs.is_finite() {
        return Err("plot_hypo_test: observed test statistic q_obs is not finite".into());
    }
    let sb_finite: Vec<f64> = point
        .q_sb
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let b_finite: Vec<f64> = point
        .q_b
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if sb_finite.is_empty() && b_finite.is_empty() {
        return Err("plot_hypo_test: both q_sb and q_b contain no finite toys".into());
    }

    let tail = opts
        .tail
        .or_else(|| opts.test_stat.map(TestStatKind::tail_direction))
        .unwrap_or_else(|| infer_tail_direction(point, &sb_finite, &b_finite));

    let mut combined: Vec<f64> = Vec::with_capacity(sb_finite.len() + b_finite.len());
    combined.extend_from_slice(&sb_finite);
    combined.extend_from_slice(&b_finite);
    combined.sort_by(f64::total_cmp);

    let (x_lo, x_hi) = match opts.x_range {
        Some((lo, hi)) => {
            if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                return Err(format!("plot_hypo_test: invalid x_range [{lo}, {hi}]"));
            }
            (lo, hi)
        }
        None => auto_x_range(&combined, point.q_obs),
    };

    let nbins = match opts.bins {
        Some(n) if n >= 1 => n,
        Some(_) => return Err("plot_hypo_test: bins must be at least 1".into()),
        None => auto_bin_count(&combined, x_lo, x_hi),
    };

    let width = (x_hi - x_lo) / nbins as f64;
    let bin_edges: Vec<f64> = (0..=nbins)
        .map(|i| {
            if i == nbins {
                x_hi
            } else {
                x_lo + width * i as f64
            }
        })
        .collect();

    let sb_norm = histogram_normalized(&sb_finite, x_lo, x_hi, nbins);
    let b_norm = histogram_normalized(&b_finite, x_lo, x_hi, nbins);

    let y_peak = sb_norm
        .iter()
        .chain(b_norm.iter())
        .copied()
        .fold(0.0f64, f64::max)
        .max(1e-6);

    let y_min_pos = sb_norm
        .iter()
        .chain(b_norm.iter())
        .copied()
        .filter(|&v| v > 0.0)
        .fold(f64::INFINITY, f64::min);

    let y_scale = if opts.log_y {
        let lo = if y_min_pos.is_finite() {
            (0.3 * y_min_pos).max(1e-6)
        } else {
            1e-4
        };
        Scale::log(lo, (y_peak * 6.0).max(lo * 10.0))
    } else {
        Scale::linear(0.0, y_peak * 1.32)
    };

    let mut c = Canvas::new(7.2, 6.0);
    let ax = Axes::at(
        &c,
        [0.14, 0.14, 0.81, 0.77],
        Scale::linear(x_lo, x_hi),
        y_scale,
    );

    let xticks = auto_ticks(&ax.x, ax.width, 13.0, true);
    let yticks = if opts.log_y {
        Vec::new()
    } else {
        auto_ticks(&ax.y, ax.height, 13.0, false)
    };

    ax.clip(&mut c);
    if !opts.log_y {
        grid(
            &mut c,
            &ax,
            &xticks,
            &yticks,
            &Stroke::dotted("#dddddd", 0.7),
        );
    }

    let baseline_py = ax.bottom();

    // 1. Soft base fills + shaded tail regions (p_mu for S+B, 1 - p_b for B-only), splitting
    //    the bin straddling q_obs cleanly right at q_obs.
    draw_hist_fill_and_tail(
        &mut c,
        &ax,
        &bin_edges,
        &b_norm,
        point.q_obs,
        tail,
        "#fde8e8",
        0.55,
        "#d62728",
        0.34,
        baseline_py,
        opts.log_y,
    );
    draw_hist_fill_and_tail(
        &mut c,
        &ax,
        &bin_edges,
        &sb_norm,
        point.q_obs,
        tail,
        "#e6f0fa",
        0.55,
        "#1f77b4",
        0.42,
        baseline_py,
        opts.log_y,
    );

    // 2. Crisp step outlines for B-only (crimson) and S+B (blue).
    if !b_finite.is_empty() {
        draw_step_outline(
            &mut c,
            &ax,
            &bin_edges,
            &b_norm,
            baseline_py,
            opts.log_y,
            &Stroke::solid("#c0392b", 1.7),
        );
    }
    if !sb_finite.is_empty() {
        draw_step_outline(
            &mut c,
            &ax,
            &bin_edges,
            &sb_norm,
            baseline_py,
            opts.log_y,
            &Stroke::solid("#1f4e79", 1.7),
        );
    }

    // 3. Observed test-statistic arrow.
    draw_observed_arrow(&mut c, &ax, point.q_obs, x_lo, x_hi);

    // 4. Auto-placed legend & CLs summary box.
    let place_right = choose_box_right(&bin_edges, &sb_norm, &b_norm, x_lo, x_hi);
    draw_summary_box(
        &mut c,
        &ax,
        point,
        tail,
        opts.test_stat,
        opts.title.as_deref(),
        sb_finite.len(),
        b_finite.len(),
        place_right,
    );

    c.end_clip();

    // Frame, ticks, and axis labels.
    ax.frame(&mut c);
    let tick_style = cms_ticks();
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &labelled(&xticks), &tick_style);
    let left = if opts.log_y {
        draw_ticks(
            &mut c,
            &ax,
            Side::Left,
            &log_ticks(ax.y.lo, ax.y.hi),
            &tick_style,
        )
    } else {
        draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &tick_style)
    };
    let default_x = default_x_title(opts.test_stat);
    let x_label = opts.x_title.as_deref().unwrap_or(default_x);
    let y_label = opts.y_title.as_deref().unwrap_or("Normalized toys");
    xlabel(&mut c, &ax, x_label, 16.0, below);
    ylabel(&mut c, &ax, y_label, 16.0, left, false);

    // CMS & luminosity headers.
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    c.text(ax.left, ax.top - pt(7.0), cms, &TextStyle::new(15.0));
    if let Some(lumi) = &opts.lumi {
        c.text(
            ax.right(),
            ax.top - pt(7.0),
            lumi,
            &TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline),
        );
    }

    c.save(out)
}

fn infer_tail_direction(point: &HypoTestPoint, sb: &[f64], b: &[f64]) -> TailDirection {
    if !sb.is_empty() {
        let eps = 1e-9;
        let n = sb.len() as f64;
        let right_frac = sb.iter().filter(|&&q| q >= point.q_obs - eps).count() as f64 / n;
        let left_frac = sb.iter().filter(|&&q| q <= point.q_obs + eps).count() as f64 / n;
        let d_right = (right_frac - point.clsb).abs();
        let d_left = (left_frac - point.clsb).abs();
        if (d_left - d_right).abs() > 1e-6 {
            return if d_left < d_right {
                TailDirection::Left
            } else {
                TailDirection::Right
            };
        }
    }
    if !sb.is_empty() && !b.is_empty() {
        let mean_sb = sb.iter().sum::<f64>() / sb.len() as f64;
        let mean_b = b.iter().sum::<f64>() / b.len() as f64;
        // For LEP/TEV (Left tail), S+B shifts positive and B-only shifts negative -> mean_sb > mean_b.
        // For LHC (Right tail), B-only shifts positive and S+B shifts toward 0 -> mean_b >= mean_sb.
        if mean_sb > mean_b + 1e-6 {
            return TailDirection::Left;
        }
    }
    TailDirection::Right
}

fn default_x_title(ts: Option<TestStatKind>) -> &'static str {
    match ts {
        Some(TestStatKind::Lhc) => r"Test statistic $\tilde{q}_{\mu}$ (LHC)",
        Some(TestStatKind::LhcFc) => r"Test statistic $\tilde{t}_{\mu}$ (LHCFC)",
        Some(TestStatKind::Profile) => r"Test statistic $t_{\mu}$ (Profile)",
        Some(TestStatKind::Lep) => r"Test statistic $q_{\mathrm{LEP}}$",
        Some(TestStatKind::Tev) => r"Test statistic $q_{\mathrm{TEV}}$",
        Some(TestStatKind::Mlz) => r"Test statistic $q_{0}$ (MLZ)",
        None => r"Test statistic $q$",
    }
}

fn histogram_normalized(samples: &[f64], x_lo: f64, x_hi: f64, nbins: usize) -> Vec<f64> {
    let mut counts = vec![0usize; nbins];
    if samples.is_empty() {
        return vec![0.0; nbins];
    }
    let width = (x_hi - x_lo) / nbins as f64;
    let mut in_range = 0usize;
    for &q in samples {
        if q >= x_lo && q <= x_hi {
            let idx = (((q - x_lo) / width).floor() as usize).min(nbins - 1);
            counts[idx] += 1;
            in_range += 1;
        }
    }
    let denom = (in_range.max(samples.len())) as f64;
    counts.iter().map(|&k| k as f64 / denom).collect()
}

fn auto_x_range(sorted: &[f64], q_obs: f64) -> (f64, f64) {
    let lo_data = sorted[0].min(q_obs);
    let hi_data = sorted[sorted.len() - 1].max(q_obs);
    let span = hi_data - lo_data;
    if span <= 1e-12 {
        let pad = lo_data.abs().max(1.0) * 0.25;
        let lo = if lo_data >= 0.0 {
            (lo_data - pad).max(0.0)
        } else {
            lo_data - pad
        };
        return (lo, hi_data + pad);
    }
    let pad = 0.07 * span;
    let lo = if lo_data >= 0.0 {
        (lo_data - pad).max(0.0)
    } else {
        lo_data - pad
    };
    (lo, hi_data + pad)
}

fn auto_bin_count(sorted: &[f64], x_lo: f64, x_hi: f64) -> usize {
    let n = sorted.len();
    if n < 4 {
        return 16;
    }
    let q25 = sorted[n / 4];
    let q75 = sorted[(3 * n) / 4];
    let iqr = q75 - q25;
    let fd = if iqr > 0.0 {
        let h = 2.0 * iqr * (n as f64).powf(-1.0 / 3.0);
        if h > 0.0 {
            ((x_hi - x_lo) / h).ceil() as usize
        } else {
            0
        }
    } else {
        0
    };
    let sturges = ((n as f64).log2().ceil() as usize + 2).max(16);
    let chosen = if fd > 0 { fd } else { sturges };
    chosen.clamp(16, 60)
}

#[allow(clippy::too_many_arguments)]
fn draw_hist_fill_and_tail(
    c: &mut Canvas,
    ax: &Axes,
    edges: &[f64],
    vals: &[f64],
    q_obs: f64,
    tail: TailDirection,
    base_color: &str,
    base_alpha: f64,
    tail_color: &str,
    tail_alpha: f64,
    baseline_py: f64,
    log_y: bool,
) {
    for (b, &v) in vals.iter().enumerate() {
        if v <= 0.0 || (log_y && v <= ax.y.lo) {
            continue;
        }
        let y_top = ax.py(v);
        let h = (baseline_py - y_top).max(0.0);
        if h <= 0.0 {
            continue;
        }
        let e0 = edges[b];
        let e1 = edges[b + 1];
        let x0 = ax.px(e0);
        let x1 = ax.px(e1);
        c.rect(x0, y_top, x1 - x0, h, base_color, base_alpha, true);

        match tail {
            TailDirection::Right => {
                if e1 > q_obs {
                    let tx0 = ax.px(e0.max(q_obs));
                    if x1 > tx0 {
                        c.rect(tx0, y_top, x1 - tx0, h, tail_color, tail_alpha, true);
                    }
                }
            }
            TailDirection::Left => {
                if e0 < q_obs {
                    let tx1 = ax.px(e1.min(q_obs));
                    if tx1 > x0 {
                        c.rect(x0, y_top, tx1 - x0, h, tail_color, tail_alpha, true);
                    }
                }
            }
        }
    }
}

fn draw_step_outline(
    c: &mut Canvas,
    ax: &Axes,
    edges: &[f64],
    vals: &[f64],
    baseline_py: f64,
    log_y: bool,
    stroke: &Stroke,
) {
    let nbins = vals.len();
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(2 * nbins + 2);
    pts.push((ax.px(edges[0]), baseline_py));
    for (b, &v) in vals.iter().enumerate() {
        let y_px = if v > 0.0 && (!log_y || v > ax.y.lo) {
            ax.py(v)
        } else {
            baseline_py
        };
        pts.push((ax.px(edges[b]), y_px));
        pts.push((ax.px(edges[b + 1]), y_px));
    }
    pts.push((ax.px(edges[nbins]), baseline_py));
    c.polyline(&pts, stroke);
}

fn draw_observed_arrow(c: &mut Canvas, ax: &Axes, obs: f64, x_lo: f64, x_hi: f64) {
    let color = "#111111";
    if obs >= x_lo && obs <= x_hi {
        let px = ax.px(obs);
        c.line(
            (px, ax.top),
            (px, ax.bottom()),
            &Stroke::dashed(color, 1.1, &[3.5, 3.0]).alpha(0.55),
        );
        let arrow_top = ax.top + 0.50 * ax.height;
        let tip_y = ax.bottom() - pt(1.5);
        let head_len = pt(9.0);
        let head_half_w = pt(4.5);
        let shaft_end = (tip_y - head_len).max(arrow_top);
        c.line((px, arrow_top), (px, shaft_end), &Stroke::solid(color, 2.4));
        c.polygon(
            &[
                (px, tip_y),
                (px - head_half_w, tip_y - head_len),
                (px + head_half_w, tip_y - head_len),
            ],
            color,
            1.0,
            None,
        );
        let frac = (obs - x_lo) / (x_hi - x_lo);
        let (lx, ha) = if frac > 0.72 {
            (px - pt(6.0), HAlign::Right)
        } else {
            (px + pt(6.0), HAlign::Left)
        };
        c.text(
            lx,
            arrow_top + pt(6.0),
            "Observed",
            &TextStyle::new(10.5)
                .color(color)
                .align(ha, VAlign::Top)
                .halo(2.5),
        );
    } else {
        let y_mid = ax.top + 0.50 * ax.height;
        let head_len = pt(8.0);
        let head_half = pt(4.0);
        if obs > x_hi {
            let tip_x = ax.right() - pt(3.0);
            let start_x = tip_x - pt(26.0);
            c.line(
                (start_x, y_mid),
                (tip_x - head_len, y_mid),
                &Stroke::solid(color, 2.2),
            );
            c.polygon(
                &[
                    (tip_x, y_mid),
                    (tip_x - head_len, y_mid - head_half),
                    (tip_x - head_len, y_mid + head_half),
                ],
                color,
                1.0,
                None,
            );
            c.text(
                tip_x - pt(4.0),
                y_mid - pt(7.0),
                &format!("Obs = {} (> range)", g(obs, 4)),
                &TextStyle::new(9.5)
                    .color(color)
                    .align(HAlign::Right, VAlign::Bottom)
                    .halo(2.0),
            );
        } else {
            let tip_x = ax.left + pt(3.0);
            let start_x = tip_x + pt(26.0);
            c.line(
                (start_x, y_mid),
                (tip_x + head_len, y_mid),
                &Stroke::solid(color, 2.2),
            );
            c.polygon(
                &[
                    (tip_x, y_mid),
                    (tip_x + head_len, y_mid - head_half),
                    (tip_x + head_len, y_mid + head_half),
                ],
                color,
                1.0,
                None,
            );
            c.text(
                tip_x + pt(4.0),
                y_mid - pt(7.0),
                &format!("Obs = {} (< range)", g(obs, 4)),
                &TextStyle::new(9.5)
                    .color(color)
                    .align(HAlign::Left, VAlign::Bottom)
                    .halo(2.0),
            );
        }
    }
}

fn choose_box_right(edges: &[f64], sb: &[f64], b: &[f64], x_lo: f64, x_hi: f64) -> bool {
    let mut sum_w = 0.0;
    let mut sum_x = 0.0;
    for i in 0..sb.len() {
        let w = sb[i] + b[i];
        let mid = 0.5 * (edges[i] + edges[i + 1]);
        sum_w += w;
        sum_x += w * mid;
    }
    if sum_w <= 0.0 {
        return true;
    }
    let com = (sum_x / sum_w - x_lo) / (x_hi - x_lo);
    com <= 0.55
}

#[allow(clippy::too_many_arguments)]
fn draw_summary_box(
    c: &mut Canvas,
    ax: &Axes,
    point: &HypoTestPoint,
    tail: TailDirection,
    test_stat: Option<TestStatKind>,
    title: Option<&str>,
    n_sb: usize,
    n_b: usize,
    place_right: bool,
) {
    let text_size = 9.5;
    let leg_size = 9.0;
    let pad = pt(7.0);
    let line_h = pt(text_size * 1.46);
    let leg_h = pt(leg_size * 1.44);
    let swatch_w = pt(16.0);
    let swatch_gap = pt(6.0);

    let mut stat_lines: Vec<String> = Vec::new();
    if let Some(t) = title {
        stat_lines.push(t.to_string());
    } else if let Some(ts) = test_stat {
        stat_lines.push(format!(
            "HybridNew ({})  r = {}",
            ts.as_str(),
            g(point.r, 4)
        ));
    } else {
        stat_lines.push(format!("r = {}", g(point.r, 4)));
    }
    stat_lines.push(format!(r"$q_{{\mathrm{{obs}}}} = {}$", g(point.q_obs, 4)));
    stat_lines.push(format!(
        r"$\mathrm{{CL}}_s = {:.4} \pm {:.4}$",
        point.cls, point.cls_err
    ));
    stat_lines.push(format!(
        r"$\mathrm{{CL}}_{{s+b}} = {:.4} \pm {:.4}$",
        point.clsb, point.clsb_err
    ));
    stat_lines.push(format!(
        r"$\mathrm{{CL}}_b = {:.4} \pm {:.4}$",
        point.clb, point.clb_err
    ));
    stat_lines.push(format!(r"$N_{{\mathrm{{toys}}}} = {n_sb} / {n_b}$"));

    enum Swatch {
        Sb,
        BOnly,
        TailSb,
        TailB,
        Obs,
    }
    let cmp = match tail {
        TailDirection::Right => r"\geq",
        TailDirection::Left => r"\leq",
    };
    let legend_items = vec![
        (Swatch::Sb, format!("S+B toys (r = {})", g(point.r, 3))),
        (Swatch::BOnly, "B-only toys (r = 0)".to_string()),
        (
            Swatch::TailSb,
            format!(r"$p_{{\mu}}$ tail ($q {cmp} q_{{\mathrm{{obs}}}}$)"),
        ),
        (
            Swatch::TailB,
            format!(r"$1 - p_b$ tail ($q {cmp} q_{{\mathrm{{obs}}}}$)"),
        ),
        (Swatch::Obs, "Observed".to_string()),
    ];

    let max_stat_w = stat_lines
        .iter()
        .map(|l| measure(l, text_size).0)
        .fold(0.0f64, f64::max);
    let max_leg_w = legend_items
        .iter()
        .map(|(_, l)| swatch_w + swatch_gap + measure(l, leg_size).0)
        .fold(0.0f64, f64::max);

    let content_w = max_stat_w.max(max_leg_w);
    let sep_gap = pt(5.0);
    let box_w = (content_w + 2.0 * pad).min(ax.width * 0.56);
    let box_h =
        2.0 * pad + stat_lines.len() as f64 * line_h + sep_gap + legend_items.len() as f64 * leg_h;
    let margin = pt(8.0);
    let bx = if place_right {
        ax.right() - box_w - margin
    } else {
        ax.left + margin
    };
    let by = ax.top + margin;

    c.rect(bx, by, box_w, box_h, "white", 0.91, false);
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
    for line in &stat_lines {
        c.text(
            bx + pad,
            y,
            line,
            &TextStyle::new(text_size).align(HAlign::Left, VAlign::Center),
        );
        y += line_h;
    }

    let div_y = y - 0.5 * line_h + 0.5 * sep_gap;
    c.line(
        (bx + pad, div_y),
        (bx + box_w - pad, div_y),
        &Stroke::solid("#e0e0e0", 0.7),
    );
    y = div_y + 0.5 * sep_gap + 0.5 * leg_h;

    let lx = bx + pad;
    let sh = pt(leg_size * 0.65);
    for (swatch, label) in &legend_items {
        match swatch {
            Swatch::Sb => {
                c.rect(lx, y - 0.5 * sh, swatch_w, sh, "#e6f0fa", 0.8, false);
                c.polyline(
                    &[
                        (lx, y - 0.5 * sh),
                        (lx + swatch_w, y - 0.5 * sh),
                        (lx + swatch_w, y + 0.5 * sh),
                        (lx, y + 0.5 * sh),
                        (lx, y - 0.5 * sh),
                    ],
                    &Stroke::solid("#1f4e79", 1.2),
                );
            }
            Swatch::BOnly => {
                c.rect(lx, y - 0.5 * sh, swatch_w, sh, "#fde8e8", 0.8, false);
                c.polyline(
                    &[
                        (lx, y - 0.5 * sh),
                        (lx + swatch_w, y - 0.5 * sh),
                        (lx + swatch_w, y + 0.5 * sh),
                        (lx, y + 0.5 * sh),
                        (lx, y - 0.5 * sh),
                    ],
                    &Stroke::solid("#c0392b", 1.2),
                );
            }
            Swatch::TailSb => {
                c.rect(lx, y - 0.5 * sh, swatch_w, sh, "#1f77b4", 0.52, false);
            }
            Swatch::TailB => {
                c.rect(lx, y - 0.5 * sh, swatch_w, sh, "#d62728", 0.44, false);
            }
            Swatch::Obs => {
                c.line((lx, y), (lx + swatch_w, y), &Stroke::solid("#111111", 2.2));
            }
        }
        c.text(
            lx + swatch_w + swatch_gap,
            y,
            label,
            &TextStyle::new(leg_size).align(HAlign::Left, VAlign::Center),
        );
        y += leg_h;
    }
}
