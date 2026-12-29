//! Publication-grade parametric fit & residual/pull plotter (`G2.04`–`G2.05`, PNG / SVG / PDF).
//!
//! Renders an unbinned or binned parametric channel of a [`crate::parametric::ParametricModel`]:
//! - Upper panel: histogrammed unbinned data (or binned counts) with 68% Garwood Poisson (or
//!   $\sqrt{\sum w^2}$) asymmetric error bars, smooth evaluated total `S+B` fit curve, optional
//!   dashed `B-only` curve, subtle colored per-component curves, CMS Preliminary header,
//!   luminosity header, and auto-placed legend box.
//! - Optional lower pull panel: per-bin normalized residual bars `(Data - Fit) / σ` with
//!   shaded `±1σ` band and dashed `±1σ, ±2σ` reference lines.

use std::path::Path;

use super::axes::{
    auto_ticks, draw_ticks, grid, labelled, linear_ticks, log_ticks, xlabel, ylabel, Axes, Scale,
    Side, TickStyle,
};
use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::{cms_ticks, CMS_TEXT};
use crate::diagnostics::garwood;
use crate::parametric::{ParamComponent, ParametricChannel, ParametricModel};

/// Distinct publication-friendly colors for individual component curves.
const COMPONENT_COLORS: [&str; 8] = [
    "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#8c564b", "#e377c2", "#bcbd22", "#7f7f7f",
];

/// Configuration for [`plot_parametric_fit`].
#[derive(Debug, Clone)]
pub struct ParametricPlotOptions {
    /// Optional title displayed above the legend / upper panel.
    pub title: Option<String>,
    /// X-axis label (e.g. `"$m_{\\gamma\\gamma}$ [GeV]"`).
    pub x_label: String,
    /// Y-axis label (e.g. `"Events / 1.5 GeV"`).
    pub y_label: String,
    /// Number of histogram bins for [`ParametricChannel::Unbinned`] channels (default `40`).
    pub n_bins: usize,
    /// CMS header text (default `"$\\mathbf{CMS}$ $\\mathit{Preliminary}$"`).
    pub cms_label: String,
    /// Optional luminosity / energy label on top right (e.g. `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi_label: Option<String>,
    /// Draw a lower normalized-residual pull panel `(Data - Fit) / σ` (default `true`).
    pub show_pull_panel: bool,
    /// Use a logarithmic y-axis on the upper panel (default `false`).
    pub log_y: bool,
    /// Optional custom legend labels for each component (falls back to `comp.name`).
    pub component_labels: Vec<String>,
}

impl Default for ParametricPlotOptions {
    fn default() -> Self {
        Self {
            title: None,
            x_label: "x".to_string(),
            y_label: "Events / bin".to_string(),
            n_bins: 40,
            cms_label: CMS_TEXT.to_string(),
            lumi_label: None,
            show_pull_panel: true,
            log_y: false,
            component_labels: Vec::new(),
        }
    }
}

/// Evaluate a 1D slice (or exact 1D density) of `comp.pdf` at `x_val` over `domain`.
fn eval_component_density_1d(
    comp: &ParamComponent,
    x_val: f64,
    domain: &[(f64, f64)],
    params: &[f64],
    cond_defaults: &[f64],
) -> Result<f64, String> {
    let mut x_buf = cond_defaults.to_vec();
    if x_buf.is_empty() {
        x_buf.push(x_val);
    } else {
        x_buf[0] = x_val;
    }
    comp.pdf.eval_norm(&x_buf, domain, params)
}

/// Evaluate exact expected bin counts for all components over `edges`.
fn expected_bin_counts(
    components: &[ParamComponent],
    edges: &[f64],
    domain: &[(f64, f64)],
    params: &[f64],
    cond_defaults: &[f64],
) -> Result<Vec<f64>, String> {
    let n_bins = edges.len().saturating_sub(1);
    let mut totals = vec![0.0_f64; n_bins];
    for comp in components {
        let nu = comp.yield_ref.eval(params);
        if !nu.is_finite() {
            return Err(format!(
                "plot_parametric_fit: component '{}' has non-finite yield {nu}",
                comp.name
            ));
        }
        if comp.pdf.observables().len() == 1 {
            let (probs, _) = comp.pdf.bin_integrals_and_grad(edges, params)?;
            for b in 0..n_bins {
                totals[b] += nu * probs[b];
            }
        } else {
            // Multi-observable fallback: 4-point midpoint composite quadrature per bin along obs 0.
            for b in 0..n_bins {
                let a = edges[b];
                let c = edges[b + 1];
                let step = (c - a) / 4.0;
                let mut sum = 0.0_f64;
                for k in 0..4 {
                    let xm = a + (k as f64 + 0.5) * step;
                    let p = eval_component_density_1d(comp, xm, domain, params, cond_defaults)?;
                    sum += p * step;
                }
                totals[b] += nu * sum;
            }
        }
    }
    Ok(totals)
}

/// Render a publication-grade parametric fit & pull/residual plot for `model.channels[channel_idx]`
/// to `out_path` (PNG, SVG, or PDF selected by file extension).
pub fn plot_parametric_fit(
    model: &ParametricModel,
    channel_idx: usize,
    fit_point: &[f64],
    bonly_point: Option<&[f64]>,
    out_path: &Path,
    opts: &ParametricPlotOptions,
) -> Result<(), String> {
    model.validate()?;
    if fit_point.len() != model.names.len() {
        return Err(format!(
            "plot_parametric_fit: fit_point length ({}) does not match model ({})",
            fit_point.len(),
            model.names.len()
        ));
    }
    if let Some(bp) = bonly_point {
        if bp.len() != model.names.len() {
            return Err(format!(
                "plot_parametric_fit: bonly_point length ({}) does not match model ({})",
                bp.len(),
                model.names.len()
            ));
        }
    }

    let channel = model.channels.get(channel_idx).ok_or_else(|| {
        format!(
            "plot_parametric_fit: channel_idx {channel_idx} out of range (model has {} channels)",
            model.channels.len()
        )
    })?;

    struct ChannelPlotData<'a> {
        edges: Vec<f64>,
        counts: Vec<f64>,
        sumw2_opt: Option<Vec<f64>>,
        components: &'a [ParamComponent],
        domain: Vec<(f64, f64)>,
        cond_defaults: Vec<f64>,
    }

    // Extract bin edges, observed counts, per-bin sumw2 (if weighted), components, and domain.
    let ChannelPlotData {
        edges,
        counts,
        sumw2_opt,
        components,
        domain,
        cond_defaults,
    } = match channel {
        ParametricChannel::Unbinned {
            domain,
            components,
            data,
            ..
        } => {
            if opts.n_bins == 0 {
                return Err("plot_parametric_fit: opts.n_bins must be >= 1".into());
            }
            let (x_lo, x_hi) = domain[0];
            let nb = opts.n_bins;
            let width = (x_hi - x_lo) / nb as f64;
            let edges: Vec<f64> = (0..=nb)
                .map(|i| {
                    if i == nb {
                        x_hi
                    } else {
                        x_lo + width * i as f64
                    }
                })
                .collect();
            let mut counts = vec![0.0_f64; nb];
            let mut sumw2 = vec![0.0_f64; nb];
            let is_weighted = data.weights.is_some();
            if let Some(col0) = data.columns.first() {
                for (e, &xv) in col0.iter().enumerate() {
                    if xv >= x_lo && xv <= x_hi {
                        let b = (((xv - x_lo) / width).floor() as usize).min(nb - 1);
                        let we = data.weights.as_ref().map_or(1.0, |ws| ws[e]);
                        counts[b] += we;
                        sumw2[b] += we * we;
                    }
                }
            }
            // Mean defaults for any extra conditioning observables (d >= 1).
            let mut cond_defaults = vec![0.5 * (x_lo + x_hi); data.columns.len()];
            for (dst, col) in cond_defaults[1..].iter_mut().zip(&data.columns[1..]) {
                if !col.is_empty() {
                    *dst = col.iter().sum::<f64>() / col.len() as f64;
                }
            }
            ChannelPlotData {
                edges,
                counts,
                sumw2_opt: is_weighted.then_some(sumw2),
                components: components.as_slice(),
                domain: domain.clone(),
                cond_defaults,
            }
        }
        ParametricChannel::BinnedParametric {
            bin_edges,
            components,
            data,
            ..
        } => {
            let x_lo = bin_edges[0];
            let x_hi = bin_edges[bin_edges.len() - 1];
            ChannelPlotData {
                edges: bin_edges.clone(),
                counts: data.counts.clone(),
                sumw2_opt: data.sumw2.clone(),
                components: components.as_slice(),
                domain: vec![(x_lo, x_hi)],
                cond_defaults: vec![0.5 * (x_lo + x_hi)],
            }
        }
        ParametricChannel::BinnedTemplate { name, .. } => {
            return Err(format!(
                "plot_parametric_fit: channel '{name}' is a BinnedTemplate channel (use plots::stack for template channels)"
            ));
        }
    };

    let n_bins = counts.len();
    let x_lo = edges[0];
    let x_hi = edges[n_bins];
    let widths: Vec<f64> = edges.windows(2).map(|w| w[1] - w[0]).collect();
    let w_min = widths.iter().copied().fold(f64::INFINITY, f64::min);
    let w_max = widths.iter().copied().fold(0.0_f64, f64::max);
    let uniform_bins = w_min > 0.0 && (w_max - w_min) / w_max <= 1e-3;
    let curve_scale = if uniform_bins { widths[0] } else { 1.0 };

    // Convert plotted data to counts/bin (when uniform) or density counts/unit-x (when variable-width).
    let mut y_data = Vec::with_capacity(n_bins);
    let mut y_err_lo = Vec::with_capacity(n_bins);
    let mut y_err_hi = Vec::with_capacity(n_bins);
    let mut raw_err_lo = Vec::with_capacity(n_bins);
    let mut raw_err_hi = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let cnt = counts[b];
        let (elo, ehi) = match &sumw2_opt {
            Some(s2) => {
                let sig = s2[b].max(0.0).sqrt();
                (sig, sig)
            }
            None => garwood(cnt.max(0.0)),
        };
        raw_err_lo.push(elo);
        raw_err_hi.push(ehi);
        let div = if uniform_bins { 1.0 } else { widths[b] };
        y_data.push(cnt / div);
        y_err_lo.push(elo / div);
        y_err_hi.push(ehi / div);
    }

    // Evaluate smooth curves across [x_lo, x_hi].
    const N_CURVE: usize = 300;
    let curve_x: Vec<f64> = (0..N_CURVE)
        .map(|i| x_lo + (x_hi - x_lo) * (i as f64 / (N_CURVE - 1) as f64))
        .collect();

    let mut comp_curves: Vec<Vec<f64>> = vec![Vec::with_capacity(N_CURVE); components.len()];
    let mut total_curve: Vec<f64> = vec![0.0_f64; N_CURVE];
    for (c, comp) in components.iter().enumerate() {
        let nu = comp.yield_ref.eval(fit_point);
        for (i, &xv) in curve_x.iter().enumerate() {
            let dens = eval_component_density_1d(comp, xv, &domain, fit_point, &cond_defaults)?;
            let yv = (nu * dens * curve_scale).max(0.0);
            comp_curves[c].push(yv);
            total_curve[i] += yv;
        }
    }

    let bonly_curve: Option<Vec<f64>> = match bonly_point {
        Some(bp) => {
            let mut curve = vec![0.0_f64; N_CURVE];
            for comp in components {
                let nu = comp.yield_ref.eval(bp);
                if nu == 0.0 {
                    continue;
                }
                for (i, &xv) in curve_x.iter().enumerate() {
                    let dens = eval_component_density_1d(comp, xv, &domain, bp, &cond_defaults)?;
                    curve[i] += nu * dens * curve_scale;
                }
            }
            Some(curve)
        }
        None => None,
    };

    // Exact bin-integrated expected yields for pulls `(Data - Fit) / sigma`.
    let exp_fit = expected_bin_counts(components, &edges, &domain, fit_point, &cond_defaults)?;
    let mut pulls = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let diff = counts[b] - exp_fit[b];
        let sigma = if diff >= 0.0 {
            raw_err_lo[b]
        } else {
            raw_err_hi[b]
        };
        let fallback_sig = exp_fit[b].max(1.0).sqrt();
        let denom = if sigma > 0.0 && sigma.is_finite() {
            sigma
        } else {
            fallback_sig
        };
        let pull = if denom > 0.0 { diff / denom } else { 0.0 };
        pulls.push(pull);
    }

    // Determine upper panel Y range.
    let mut y_max = 0.0_f64;
    let mut y_min_pos = f64::INFINITY;
    for b in 0..n_bins {
        let top = y_data[b] + y_err_hi[b];
        if top.is_finite() {
            y_max = y_max.max(top);
        }
        if y_data[b] > 0.0 && y_data[b].is_finite() {
            y_min_pos = y_min_pos.min(y_data[b]);
        }
    }
    for &yv in &total_curve {
        if yv.is_finite() {
            y_max = y_max.max(yv);
            if yv > 0.0 {
                y_min_pos = y_min_pos.min(yv);
            }
        }
    }
    if let Some(bc) = &bonly_curve {
        for &yv in bc {
            if yv.is_finite() {
                y_max = y_max.max(yv);
            }
        }
    }
    if y_max <= 0.0 || !y_max.is_finite() {
        y_max = 1.0;
    }

    let y_scale = if opts.log_y {
        let lo = if y_min_pos.is_finite() && y_min_pos > 0.0 {
            (y_min_pos * 0.25).min(0.5)
        } else {
            0.1
        };
        Scale::log(lo, (y_max * 12.0).max(lo * 100.0))
    } else {
        Scale::linear(0.0, y_max * 1.32)
    };

    // Canvas and panel geometry.
    let fig_h = if opts.show_pull_panel { 7.0 } else { 5.8 };
    let mut c = Canvas::new(7.4, fig_h);
    let x_scale = Scale::linear(x_lo, x_hi);
    let (ax, pull_ax_opt) = if opts.show_pull_panel {
        let upper = Axes::at(&c, [0.14, 0.34, 0.81, 0.58], x_scale, y_scale);
        let max_pull = pulls
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        let pull_lim = (max_pull * 1.15).ceil().clamp(3.5, 8.0);
        let lower = Axes::at(
            &c,
            [0.14, 0.11, 0.81, 0.20],
            x_scale,
            Scale::linear(-pull_lim, pull_lim),
        );
        (upper, Some(lower))
    } else {
        (
            Axes::at(&c, [0.14, 0.14, 0.81, 0.77], x_scale, y_scale),
            None,
        )
    };

    let xticks = auto_ticks(&ax.x, ax.width, 12.5, true);
    let yticks = if opts.log_y {
        Vec::new()
    } else {
        auto_ticks(&ax.y, ax.height, 12.5, false)
    };

    // ---- Draw Upper Panel ----
    ax.clip(&mut c);
    if !opts.log_y {
        grid(
            &mut c,
            &ax,
            &xticks,
            &yticks,
            &Stroke::dotted("#e2e2e2", 0.7),
        );
    }

    // Helper to convert curve (x, y) into clipped pixel polyline points.
    let to_px = |ys: &[f64]| -> Vec<(f64, f64)> {
        curve_x
            .iter()
            .zip(ys)
            .filter_map(|(&xv, &yv)| {
                if !yv.is_finite() {
                    return None;
                }
                if opts.log_y {
                    let clamped = yv.max(y_scale.lo * 0.5);
                    Some(ax.p(xv, clamped))
                } else {
                    Some(ax.p(xv, yv))
                }
            })
            .collect()
    };

    // 1. Subtle per-component curves.
    for (ci, comp_y) in comp_curves.iter().enumerate() {
        let color = COMPONENT_COLORS[ci % COMPONENT_COLORS.len()];
        let stroke = if components[ci].is_signal {
            Stroke::dashed(color, 1.5, &[4.0, 2.0, 1.2, 2.0]).alpha(0.85)
        } else {
            Stroke::dotted(color, 1.5).alpha(0.85)
        };
        let pts = to_px(comp_y);
        if pts.len() >= 2 {
            c.polyline(&pts, &stroke);
        }
    }

    // 2. Dashed B-only curve (if provided).
    if let Some(bc) = &bonly_curve {
        let pts = to_px(bc);
        if pts.len() >= 2 {
            c.polyline(&pts, &Stroke::dashes("#d62728", 1.9));
        }
    }

    // 3. Bold solid total S+B fit curve.
    let tot_pts = to_px(&total_curve);
    if tot_pts.len() >= 2 {
        c.polyline(&tot_pts, &Stroke::solid("#1f77b4", 2.2));
    }

    // 4. Data points with asymmetric Garwood / SumW2 error bars.
    let err_stroke = Stroke::solid("black", 1.25);
    for b in 0..n_bins {
        let xm = 0.5 * (edges[b] + edges[b + 1]);
        let yv = y_data[b];
        if opts.log_y && yv <= 0.0 {
            continue;
        }
        let px = ax.px(xm);
        let py = ax.py(yv);
        let y_low = (yv - y_err_lo[b]).max(if opts.log_y { y_scale.lo } else { 0.0 });
        let y_high = yv + y_err_hi[b];
        // Vertical error bar.
        c.line((px, ax.py(y_low)), (px, ax.py(y_high)), &err_stroke);
        // Horizontal bin bar.
        c.line(
            (ax.px(edges[b]), py),
            (ax.px(edges[b + 1]), py),
            &err_stroke,
        );
        // Crisp circular marker.
        c.marker(px, py, 5.2, "black");
    }

    // 5. Auto-placed legend box (opposite the data center of mass).
    let place_right = choose_legend_right(&edges, &counts, x_lo, x_hi);
    draw_parametric_legend(
        &mut c,
        &ax,
        components,
        bonly_curve.is_some(),
        opts,
        place_right,
    );

    c.end_clip();

    // Upper panel frame, ticks, and y-axis label.
    ax.frame(&mut c);
    let mut upper_x_style = cms_ticks();
    if opts.show_pull_panel {
        upper_x_style.labels = false;
    }
    let upper_below = draw_ticks(
        &mut c,
        &ax,
        Side::Bottom,
        &labelled(&xticks),
        &upper_x_style,
    );
    let y_tick_style = cms_ticks();
    let upper_left = if opts.log_y {
        draw_ticks(
            &mut c,
            &ax,
            Side::Left,
            &log_ticks(ax.y.lo, ax.y.hi),
            &y_tick_style,
        )
    } else {
        draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &y_tick_style)
    };
    ylabel(&mut c, &ax, &opts.y_label, 14.5, upper_left, false);
    if !opts.show_pull_panel {
        xlabel(&mut c, &ax, &opts.x_label, 15.0, upper_below);
    }

    // CMS & luminosity headers.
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

    // ---- Draw Lower Pull Panel ----
    if let Some(pax) = pull_ax_opt {
        pax.clip(&mut c);
        // Subtle ±2σ and ±1σ horizontal bands + reference lines.
        let y_p2 = pax.py(2.0);
        let y_m2 = pax.py(-2.0);
        c.rect(
            pax.left,
            y_p2,
            pax.width,
            (y_m2 - y_p2).max(0.0),
            "#f5f5f5",
            0.85,
            false,
        );
        let y_p1 = pax.py(1.0);
        let y_m1 = pax.py(-1.0);
        c.rect(
            pax.left,
            y_p1,
            pax.width,
            (y_m1 - y_p1).max(0.0),
            "#e8f1fa",
            0.85,
            false,
        );
        for level in [-2.0_f64, 2.0] {
            let py = pax.py(level);
            c.line(
                (pax.left, py),
                (pax.right(), py),
                &Stroke::dashed("#999999", 0.85, &[3.0, 3.0]),
            );
        }
        for level in [-1.0_f64, 1.0] {
            let py = pax.py(level);
            c.line(
                (pax.left, py),
                (pax.right(), py),
                &Stroke::dashed("#6c8ebf", 0.9, &[4.0, 2.5]),
            );
        }
        let y0 = pax.py(0.0);
        c.line(
            (pax.left, y0),
            (pax.right(), y0),
            &Stroke::solid("#444444", 0.9),
        );

        // Pull bars from y = 0 to pull[b].
        for b in 0..n_bins {
            let pv = pulls[b];
            if !pv.is_finite() {
                continue;
            }
            let x0 = pax.px(edges[b]);
            let x1 = pax.px(edges[b + 1]);
            let pad = 0.08 * (x1 - x0);
            let bx = x0 + pad;
            let bw = ((x1 - x0) - 2.0 * pad).max(1.0);
            let yp = pax.py(pv);
            let (top, h) = if pv >= 0.0 {
                (yp, (y0 - yp).max(0.5))
            } else {
                (y0, (yp - y0).max(0.5))
            };
            let fill = if pv.abs() > 2.0 { "#d62728" } else { "#4c78a8" };
            c.rect(bx, top, bw, h, fill, 0.78, true);
        }
        pax.end_clip_helper(&mut c);

        pax.frame(&mut c);
        let p_style = TickStyle {
            inward: true,
            mirror: true,
            ..TickStyle::new(12.0)
        };
        let below = draw_ticks(&mut c, &pax, Side::Bottom, &labelled(&xticks), &p_style);
        let py_ticks = linear_ticks(pax.y.lo, pax.y.hi, 4);
        let left = draw_ticks(&mut c, &pax, Side::Left, &labelled(&py_ticks), &p_style);
        xlabel(&mut c, &pax, &opts.x_label, 15.0, below);
        ylabel(&mut c, &pax, r"(Data − Fit) / $\sigma$", 11.5, left, false);
    }

    c.save(out_path)
}

/// Extension trait to keep clip-end calls clean.
trait EndClipHelper {
    fn end_clip_helper(&self, canvas: &mut Canvas);
}

impl EndClipHelper for Axes {
    fn end_clip_helper(&self, canvas: &mut Canvas) {
        canvas.end_clip();
    }
}

fn choose_legend_right(edges: &[f64], counts: &[f64], x_lo: f64, x_hi: f64) -> bool {
    let mut sum_w = 0.0_f64;
    let mut sum_x = 0.0_f64;
    for (b, &cnt) in counts.iter().enumerate() {
        let mid = 0.5 * (edges[b] + edges[b + 1]);
        sum_w += cnt.max(0.0);
        sum_x += cnt.max(0.0) * mid;
    }
    if sum_w <= 0.0 {
        return true;
    }
    let com = (sum_x / sum_w - x_lo) / (x_hi - x_lo);
    com <= 0.55
}

fn draw_parametric_legend(
    c: &mut Canvas,
    ax: &Axes,
    components: &[ParamComponent],
    has_bonly: bool,
    opts: &ParametricPlotOptions,
    place_right: bool,
) {
    enum EntryKind {
        Data,
        Line(Stroke),
    }

    let mut items: Vec<(EntryKind, String)> = vec![
        (EntryKind::Data, "Data".to_string()),
        (
            EntryKind::Line(Stroke::solid("#1f77b4", 2.2)),
            "Total fit (S+B)".to_string(),
        ),
    ];
    if has_bonly {
        items.push((
            EntryKind::Line(Stroke::dashes("#d62728", 1.9)),
            "B-only fit".to_string(),
        ));
    }
    for (ci, comp) in components.iter().enumerate() {
        let label = opts
            .component_labels
            .get(ci)
            .cloned()
            .unwrap_or_else(|| comp.name.clone());
        let color = COMPONENT_COLORS[ci % COMPONENT_COLORS.len()];
        let stroke = if comp.is_signal {
            Stroke::dashed(color, 1.5, &[4.0, 2.0, 1.2, 2.0]).alpha(0.85)
        } else {
            Stroke::dotted(color, 1.5).alpha(0.85)
        };
        items.push((EntryKind::Line(stroke), label));
    }

    let font_size = 10.5;
    let pad = pt(6.5);
    let row_h = pt(font_size * 1.48);
    let swatch_w = pt(18.0);
    let gap = pt(6.0);

    let title_w = opts
        .title
        .as_deref()
        .map_or(0.0, |t| measure(t, font_size).0);
    let max_item_w = items
        .iter()
        .map(|(_, l)| swatch_w + gap + measure(l, font_size).0)
        .fold(0.0_f64, f64::max);
    let box_w = (title_w.max(max_item_w) + 2.0 * pad).min(ax.width * 0.52);
    let title_rows = usize::from(opts.title.is_some());
    let box_h = 2.0 * pad + (items.len() + title_rows) as f64 * row_h;

    let margin = pt(8.0);
    let bx = if place_right {
        ax.right() - box_w - margin
    } else {
        ax.left + margin
    };
    let by = ax.top + margin;

    c.rect(bx, by, box_w, box_h, "white", 0.88, false);
    c.polyline(
        &[
            (bx, by),
            (bx + box_w, by),
            (bx + box_w, by + box_h),
            (bx, by + box_h),
            (bx, by),
        ],
        &Stroke::solid("#d0d0d0", 0.8),
    );

    let mut y = by + pad + 0.5 * row_h;
    if let Some(title) = &opts.title {
        c.text(
            bx + pad,
            y,
            title,
            &TextStyle::new(font_size).align(HAlign::Left, VAlign::Center),
        );
        y += row_h;
    }

    let lx = bx + pad;
    for (kind, label) in &items {
        match kind {
            EntryKind::Data => {
                let cx = lx + 0.5 * swatch_w;
                let s = Stroke::solid("black", 1.2);
                c.line((lx + pt(2.0), y), (lx + swatch_w - pt(2.0), y), &s);
                c.line((cx, y - pt(4.0)), (cx, y + pt(4.0)), &s);
                c.marker(cx, y, 4.8, "black");
            }
            EntryKind::Line(stroke) => {
                c.line((lx, y), (lx + swatch_w, y), stroke);
            }
        }
        c.text(
            lx + swatch_w + gap,
            y,
            label,
            &TextStyle::new(font_size).align(HAlign::Left, VAlign::Center),
        );
        y += row_h;
    }
}
