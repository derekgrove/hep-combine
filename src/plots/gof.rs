//! Native zero-ROOT Goodness-of-Fit toy-distribution plotter (`plotGof.py` equivalent, PNG / SVG / PDF).
//!
//! Renders the binned toy test-statistic histogram from a [`GofSummary`] (`gof.json`), with:
//! - proper closed-right binning and explicit underflow/overflow accounting (fixing `plotGof.py:270`'s off-by-one
//!   underflow check),
//! - exact shaded tail area for $t \ge t_{\mathrm{obs}}$ (including splitting the bin containing $t_{\mathrm{obs}}$),
//! - a bold vertical observed-value arrow pointing onto $t_{\mathrm{obs}}$ (or an explicit off-range indicator when an
//!   explicit `x_range` excludes $t_{\mathrm{obs}}$),
//! - a clean auto-placed annotation box with algorithm, $t_{\mathrm{obs}}$, $N_{\mathrm{toys}}$, and empirical
//!   $p$-value $\pm$ binomial error, plus optional $\chi^2(k)$ reference curve overlay.

use std::path::Path;

use statrs::distribution::{ChiSquared, Continuous};

use super::axes::{
    auto_ticks, draw_ticks, grid, labelled, log_ticks, xlabel, ylabel, Axes, Scale, Side,
};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::{cms_ticks, CMS_TEXT};
use crate::pyfmt::g;
use crate::zscore::GofSummary;

/// Configuration for [`plot_gof`].
#[derive(Debug, Clone, Default)]
pub struct GofPlotOptions {
    /// Number of histogram bins (`None` = automatic Freedman-Diaconis / Sturges choice clamped to `[12, 50]`).
    pub bins: Option<usize>,
    /// Optional explicit x-axis `(min, max)` range (`None` = auto range covering all toys and `obs`).
    pub x_range: Option<(f64, f64)>,
    /// Optional custom x-axis title (defaults to `"Goodness of fit (<algo>)"`).
    pub x_title: Option<String>,
    /// Optional custom y-axis title (defaults to `"Number of toys"`).
    pub y_title: Option<String>,
    /// Optional subtitle shown at the top of the annotation box.
    pub title: Option<String>,
    /// Optional luminosity / energy header on top right (e.g. `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi: Option<String>,
    /// Optional CMS label override (defaults to `CMS Preliminary`).
    pub cms_label: Option<String>,
    /// Use a logarithmic y-axis (default `false`).
    pub log_y: bool,
    /// Optional reference $\chi^2(\mathrm{ndof})$ density curve scaled to the toy histogram (for saturated GoF).
    pub chi2_ndof: Option<f64>,
}

/// Histogram binning and summary statistics returned alongside rendering a GoF plot.
#[derive(Debug, Clone, PartialEq)]
pub struct GofPlotResult {
    /// `nbins + 1` monotonically increasing bin edges.
    pub bin_edges: Vec<f64>,
    /// Toy counts in each bin (`counts.len() == bin_edges.len() - 1`).
    pub counts: Vec<usize>,
    /// Toys strictly below `bin_edges[0]` (always `0` under automatic `x_range`).
    pub underflow: usize,
    /// Toys strictly above `*bin_edges.last().unwrap()` (always `0` under automatic `x_range`).
    pub overflow: usize,
    /// Observed test-statistic value $t_{\mathrm{obs}}$.
    pub obs: f64,
    /// Total number of valid toys in `summary`.
    pub n_toys: usize,
    /// Empirical tail probability $p = N(t_k \ge t_{\mathrm{obs}}) / N_{\mathrm{toys}}$.
    pub p_value: Option<f64>,
    /// Binomial standard error $\sqrt{p(1-p)/N_{\mathrm{toys}}}$.
    pub p_value_err: Option<f64>,
}

/// Render a Goodness-of-Fit toy distribution histogram, shaded tail, observed arrow, and p-value box to `out`
/// (PNG, SVG, or PDF by extension).
pub fn plot_gof(
    summary: &GofSummary,
    out: &Path,
    opts: &GofPlotOptions,
) -> Result<GofPlotResult, String> {
    if summary.toys.is_empty() {
        return Err("plot_gof: summary contains no valid toys to histogram".into());
    }
    if !summary.obs.is_finite() {
        return Err("plot_gof: observed test statistic is not finite".into());
    }

    let mut sorted: Vec<f64> = summary
        .toys
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if sorted.is_empty() {
        return Err("plot_gof: summary contains no finite toys".into());
    }
    sorted.sort_by(f64::total_cmp);

    let (x_lo, x_hi) = match opts.x_range {
        Some((lo, hi)) => {
            if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                return Err(format!("plot_gof: invalid x_range [{lo}, {hi}]"));
            }
            (lo, hi)
        }
        None => auto_x_range(&sorted, summary.obs),
    };

    let nbins = match opts.bins {
        Some(n) if n >= 1 => n,
        Some(_) => return Err("plot_gof: bins must be at least 1".into()),
        None => auto_bin_count(&sorted, x_lo, x_hi),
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

    let mut counts = vec![0usize; nbins];
    let mut underflow = 0usize;
    let mut overflow = 0usize;
    for &t in &sorted {
        if t < x_lo {
            underflow += 1;
        } else if t > x_hi {
            overflow += 1;
        } else {
            let idx = (((t - x_lo) / width).floor() as usize).min(nbins - 1);
            counts[idx] += 1;
        }
    }

    let max_count = counts.iter().copied().max().unwrap_or(1).max(1) as f64;
    let chi2_curve = opts.chi2_ndof.and_then(|ndof| {
        if ndof.is_finite() && ndof > 0.0 {
            ChiSquared::new(ndof).ok().map(|dist| {
                let scale = sorted.len() as f64 * width;
                let mut pts = Vec::with_capacity(220);
                for i in 0..220 {
                    let x = x_lo + (x_hi - x_lo) * (i as f64 / 219.0);
                    if x > 0.0 {
                        let y = scale * dist.pdf(x);
                        if y.is_finite() {
                            pts.push((x, y));
                        }
                    }
                }
                (ndof, pts)
            })
        } else {
            None
        }
    });
    let chi2_peak = chi2_curve
        .as_ref()
        .map(|(_, pts)| pts.iter().map(|p| p.1).fold(0.0f64, f64::max))
        .unwrap_or(0.0);
    let y_peak = max_count.max(chi2_peak);

    let y_scale = if opts.log_y {
        Scale::log(0.5, (y_peak * 4.0).max(5.0))
    } else {
        Scale::linear(0.0, y_peak * 1.30)
    };

    // Draw figure.
    let mut c = Canvas::new(7.0, 6.0);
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

    // 1. Base histogram fill + shaded tail (t >= obs), splitting the straddling bin cleanly at obs.
    for (b, &cnt) in counts.iter().enumerate() {
        if cnt == 0 {
            continue;
        }
        let y_top = ax.py(cnt as f64);
        let h = (baseline_py - y_top).max(0.0);
        if h <= 0.0 {
            continue;
        }
        let e0 = bin_edges[b];
        let e1 = bin_edges[b + 1];
        let x0 = ax.px(e0);
        let x1 = ax.px(e1);
        c.rect(x0, y_top, x1 - x0, h, "#e6eef7", 1.0, true);

        if e1 > summary.obs {
            let tail_start = e0.max(summary.obs);
            let tx0 = ax.px(tail_start);
            if x1 > tx0 {
                c.rect(tx0, y_top, x1 - tx0, h, "#5b9bd5", 0.58, true);
            }
        }
    }

    // 2. Crisp step outline for the toy distribution.
    let mut step_pts: Vec<(f64, f64)> = Vec::with_capacity(2 * nbins + 2);
    step_pts.push((ax.px(bin_edges[0]), baseline_py));
    for (b, &cnt) in counts.iter().enumerate() {
        let y_px = if cnt > 0 {
            ax.py(cnt as f64)
        } else {
            baseline_py
        };
        step_pts.push((ax.px(bin_edges[b]), y_px));
        step_pts.push((ax.px(bin_edges[b + 1]), y_px));
    }
    step_pts.push((ax.px(bin_edges[nbins]), baseline_py));
    c.polyline(&step_pts, &Stroke::solid("#1f4e79", 1.6));

    // 3. Optional reference chi2(ndof) overlay curve.
    if let Some((_, pts)) = &chi2_curve {
        let px_pts: Vec<(f64, f64)> = pts
            .iter()
            .filter(|&&(_, y)| !opts.log_y || y >= y_scale.lo)
            .map(|&(x, y)| ax.p(x, y))
            .collect();
        c.polyline(&px_pts, &Stroke::dashes("#444444", 1.7));
    }

    // 4. Vertical observed-value arrow (or explicit edge indicator if outside explicit x_range).
    draw_observed_arrow(&mut c, &ax, summary.obs, x_lo, x_hi);

    // 5. Auto-placed annotation + legend box (opposite side of the histogram's center of mass).
    let place_right = choose_box_right(&bin_edges, &counts, x_lo, x_hi);
    draw_gof_info_box(
        &mut c,
        &ax,
        summary,
        underflow,
        overflow,
        chi2_curve.as_ref().map(|(k, _)| *k),
        opts.title.as_deref(),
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
    let default_x = format!("Goodness of fit ({})", summary.algo);
    let x_label = opts.x_title.as_deref().unwrap_or(&default_x);
    let y_label = opts.y_title.as_deref().unwrap_or("Number of toys");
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

    c.save(out)?;
    Ok(GofPlotResult {
        bin_edges,
        counts,
        underflow,
        overflow,
        obs: summary.obs,
        n_toys: summary.toys.len(),
        p_value: summary.p_value,
        p_value_err: summary.p_value_err,
    })
}

fn auto_x_range(sorted_toys: &[f64], obs: f64) -> (f64, f64) {
    let lo_data = sorted_toys[0].min(obs);
    let hi_data = sorted_toys[sorted_toys.len() - 1].max(obs);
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
    let pad = 0.06 * span;
    let lo = if lo_data >= 0.0 {
        (lo_data - pad).max(0.0)
    } else {
        lo_data - pad
    };
    (lo, hi_data + pad)
}

fn auto_bin_count(sorted_toys: &[f64], x_lo: f64, x_hi: f64) -> usize {
    let n = sorted_toys.len();
    if n < 4 {
        return 12;
    }
    let q25 = sorted_toys[n / 4];
    let q75 = sorted_toys[(3 * n) / 4];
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
    let sturges = ((n as f64).log2().ceil() as usize + 1).max(12);
    let chosen = if fd > 0 { fd } else { sturges };
    chosen.clamp(12, 50)
}

fn choose_box_right(edges: &[f64], counts: &[usize], x_lo: f64, x_hi: f64) -> bool {
    let mut sum_w = 0.0;
    let mut sum_x = 0.0;
    for (b, &cnt) in counts.iter().enumerate() {
        let w = cnt as f64;
        let mid = 0.5 * (edges[b] + edges[b + 1]);
        sum_w += w;
        sum_x += w * mid;
    }
    if sum_w <= 0.0 {
        return true;
    }
    let com = (sum_x / sum_w - x_lo) / (x_hi - x_lo);
    com <= 0.55
}

fn draw_observed_arrow(c: &mut Canvas, ax: &Axes, obs: f64, x_lo: f64, x_hi: f64) {
    let color = "#d62728";
    if obs >= x_lo && obs <= x_hi {
        let px = ax.px(obs);
        // Subtle dashed guide line across the full plot height.
        c.line(
            (px, ax.top),
            (px, ax.bottom()),
            &Stroke::dashed(color, 1.1, &[3.5, 3.0]).alpha(0.45),
        );
        // Bold downward arrow pointing at the observed value on the x-axis.
        let arrow_top = ax.top + 0.52 * ax.height;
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
        // Place "Observed" label to the left or right of the shaft with a halo.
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
        // Explicit off-range arrow indicator so an out-of-range observed value is never silently invisible.
        let y_mid = ax.top + 0.52 * ax.height;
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

#[allow(clippy::too_many_arguments)]
fn draw_gof_info_box(
    c: &mut Canvas,
    ax: &Axes,
    summary: &GofSummary,
    underflow: usize,
    overflow: usize,
    chi2_ndof: Option<f64>,
    title: Option<&str>,
    place_right: bool,
) {
    let text_size = 10.0;
    let leg_size = 9.5;
    let pad = pt(7.0);
    let line_h = pt(text_size * 1.48);
    let leg_h = pt(leg_size * 1.45);
    let swatch_w = pt(16.0);
    let swatch_gap = pt(6.0);

    let mut stat_lines: Vec<String> = Vec::new();
    if let Some(t) = title {
        stat_lines.push(t.to_string());
    }
    stat_lines.push(format!(r"$t_{{\mathrm{{obs}}}} = {}$", g(summary.obs, 4)));
    let toys_line = if summary.n_dropped > 0 {
        format!(
            r"$N_{{\mathrm{{toys}}}} = {}$ ({} dropped)",
            summary.toys.len(),
            summary.n_dropped
        )
    } else {
        format!(r"$N_{{\mathrm{{toys}}}} = {}$", summary.toys.len())
    };
    stat_lines.push(toys_line);
    if let (Some(p), Some(pe)) = (summary.p_value, summary.p_value_err) {
        stat_lines.push(format!(r"$p = {:.3} \pm {:.3}$", p, pe));
    }
    if underflow > 0 || overflow > 0 {
        stat_lines.push(format!("underflow: {underflow}, overflow: {overflow}"));
    }

    enum Swatch {
        Hist,
        Tail,
        Obs,
        Chi2,
    }
    let mut legend_items: Vec<(Swatch, String)> = vec![
        (Swatch::Hist, "Toy distribution".to_string()),
        (
            Swatch::Tail,
            r"Tail ($t \geq t_{\mathrm{obs}}$)".to_string(),
        ),
        (Swatch::Obs, "Observed".to_string()),
    ];
    if let Some(ndof) = chi2_ndof {
        legend_items.push((Swatch::Chi2, format!(r"$\chi^2$ (ndof = {})", g(ndof, 3))));
    }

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
    let box_w = (content_w + 2.0 * pad).min(ax.width * 0.55);
    let box_h =
        2.0 * pad + stat_lines.len() as f64 * line_h + sep_gap + legend_items.len() as f64 * leg_h;
    let margin = pt(8.0);
    let bx = if place_right {
        ax.right() - box_w - margin
    } else {
        ax.left + margin
    };
    let by = ax.top + margin;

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

    // Thin divider rule between statistics and legend swatches.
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
            Swatch::Hist => {
                c.rect(lx, y - 0.5 * sh, swatch_w, sh, "#e6eef7", 1.0, false);
                c.polyline(
                    &[
                        (lx, y - 0.5 * sh),
                        (lx + swatch_w, y - 0.5 * sh),
                        (lx + swatch_w, y + 0.5 * sh),
                        (lx, y + 0.5 * sh),
                        (lx, y - 0.5 * sh),
                    ],
                    &Stroke::solid("#1f4e79", 1.1),
                );
            }
            Swatch::Tail => {
                c.rect(lx, y - 0.5 * sh, swatch_w, sh, "#5b9bd5", 0.65, false);
            }
            Swatch::Obs => {
                c.line((lx, y), (lx + swatch_w, y), &Stroke::solid("#d62728", 2.2));
            }
            Swatch::Chi2 => {
                c.line((lx, y), (lx + swatch_w, y), &Stroke::dashes("#444444", 1.5));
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
