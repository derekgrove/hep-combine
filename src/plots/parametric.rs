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
    cms_ticks, draw_ticks, header, labelled, linear_ticks, linspace, xlabel, ylabel, Axes, Scale,
    Side, TickStyle, Ticks,
};
use super::canvas::{pt, Canvas, HAlign, Stroke};
use super::histogram::{room_on_the_right, Bins};
use super::legend::{text_lines, Legend, Swatch};
use super::CMS_TEXT;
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

/// What is drawn of one channel.
struct ChannelData<'a> {
    edges: Vec<f64>,
    counts: Vec<f64>,
    /// The sum of squared weights in each bin, for weighted data.
    sumw2: Option<Vec<f64>>,
    components: &'a [ParamComponent],
    domain: Vec<(f64, f64)>,
    /// Where the observables sit while the first one is scanned: at their means.
    at: Vec<f64>,
}

impl<'a> ChannelData<'a> {
    fn new(channel: &'a ParametricChannel, n_bins: usize) -> Result<Self, String> {
        match channel {
            ParametricChannel::Unbinned {
                domain,
                components,
                data,
                ..
            } => {
                if n_bins == 0 {
                    return Err("plot_parametric_fit: opts.n_bins must be >= 1".into());
                }
                let (lo, hi) = domain[0];
                let bins = Bins { lo, hi, n: n_bins };
                let (mut counts, mut sumw2) = (vec![0.0; n_bins], vec![0.0; n_bins]);
                let events = data.columns.first().into_iter().flatten().enumerate();
                for (event, bin) in events.filter_map(|(e, &x)| Some((e, bins.find(x)?))) {
                    let weight = data.weights.as_ref().map_or(1.0, |w| w[event]);
                    counts[bin] += weight;
                    sumw2[bin] += weight * weight;
                }
                let mut at = vec![0.5 * (lo + hi); data.columns.len()];
                for (mean, column) in at.iter_mut().zip(&data.columns).skip(1) {
                    if !column.is_empty() {
                        *mean = column.iter().sum::<f64>() / column.len() as f64;
                    }
                }
                Ok(ChannelData {
                    edges: bins.edges(),
                    counts,
                    sumw2: data.weights.is_some().then_some(sumw2),
                    components,
                    domain: domain.clone(),
                    at,
                })
            }
            ParametricChannel::BinnedParametric {
                bin_edges,
                components,
                data,
                ..
            } => {
                let (lo, hi) = (bin_edges[0], bin_edges[bin_edges.len() - 1]);
                Ok(ChannelData {
                    edges: bin_edges.clone(),
                    counts: data.counts.clone(),
                    sumw2: data.sumw2.clone(),
                    components,
                    domain: vec![(lo, hi)],
                    at: vec![0.5 * (lo + hi)],
                })
            }
            ParametricChannel::BinnedTemplate { name, .. } => Err(format!(
                "plot_parametric_fit: channel '{name}' is a BinnedTemplate channel (use plots::stack for template channels)"
            )),
        }
    }

    /// The error bars (down, up) of the counts.
    fn errors(&self) -> Vec<(f64, f64)> {
        match &self.sumw2 {
            Some(sumw2) => {
                let errors = sumw2.iter().map(|w2| w2.max(0.0).sqrt());
                errors.map(|e| (e, e)).collect()
            }
            None => self.counts.iter().map(|n| garwood(n.max(0.0))).collect(),
        }
    }

    /// The density of a component at `x` of the first observable.
    fn density(&self, comp: &ParamComponent, x: f64, params: &[f64]) -> Result<f64, String> {
        let mut point = self.at.clone();
        match point.first_mut() {
            Some(first) => *first = x,
            None => point.push(x),
        }
        comp.pdf.eval_norm(&point, &self.domain, params)
    }

    /// The expected events per unit of `x` of a component at every `x`.
    fn rate(&self, comp: &ParamComponent, xs: &[f64], params: &[f64]) -> Result<Vec<f64>, String> {
        let events = comp.yield_ref.eval(params);
        let rate = |&x: &f64| Ok(events * self.density(comp, x, params)?);
        xs.iter().map(rate).collect()
    }

    /// The expected events in each bin, all components together.
    fn expected(&self, params: &[f64]) -> Result<Vec<f64>, String> {
        let mut totals = vec![0.0; self.counts.len()];
        for comp in self.components {
            let events = comp.yield_ref.eval(params);
            if !events.is_finite() {
                return Err(format!(
                    "plot_parametric_fit: component '{}' has non-finite yield {events}",
                    comp.name
                ));
            }
            let fractions = if comp.pdf.observables().len() == 1 {
                comp.pdf.bin_integrals_and_grad(&self.edges, params)?.0
            } else {
                self.slice_integrals(comp, params)?
            };
            for (total, fraction) in totals.iter_mut().zip(fractions) {
                *total += events * fraction;
            }
        }
        Ok(totals)
    }

    /// The integrals over the bins of a density of several observables, along the first one (midpoint rule, four
    /// points per bin).
    fn slice_integrals(&self, comp: &ParamComponent, params: &[f64]) -> Result<Vec<f64>, String> {
        let integral = |bin: &[f64]| {
            let step = (bin[1] - bin[0]) / 4.0;
            let mut sum = 0.0;
            for k in 0..4 {
                let x = bin[0] + (k as f64 + 0.5) * step;
                sum += self.density(comp, x, params)? * step;
            }
            Ok(sum)
        };
        self.edges.windows(2).map(integral).collect()
    }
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
    let data = ChannelData::new(channel, opts.n_bins)?;
    let (edges, counts, components) = (&data.edges, &data.counts, data.components);
    let (x_lo, x_hi) = (edges[0], edges[counts.len()]);
    let widths: Vec<f64> = edges.windows(2).map(|w| w[1] - w[0]).collect();
    let narrowest = widths.iter().copied().fold(f64::INFINITY, f64::min);
    let widest = widths.iter().copied().fold(0.0_f64, f64::max);
    // events per bin for equal bins, else per unit of x
    let equal_bins = narrowest > 0.0 && (widest - narrowest) / widest <= 1e-3;
    let curve_scale = if equal_bins { widths[0] } else { 1.0 };
    let errors = data.errors();
    let points: Vec<DataPoint> = (0..counts.len())
        .map(|b| {
            let unit = if equal_bins { 1.0 } else { widths[b] };
            DataPoint {
                bin: (edges[b], edges[b + 1]),
                y: counts[b] / unit,
                down: errors[b].0 / unit,
                up: errors[b].1 / unit,
            }
        })
        .collect();

    let curve_x = linspace(x_lo, x_hi, 300);
    let mut component_curves: Vec<Vec<f64>> = Vec::with_capacity(components.len());
    let mut total = vec![0.0; curve_x.len()];
    for comp in components {
        let mut curve = data.rate(comp, &curve_x, fit_point)?;
        for (y, total) in curve.iter_mut().zip(&mut total) {
            *y = (*y * curve_scale).max(0.0);
            *total += *y;
        }
        component_curves.push(curve);
    }
    let bonly_curve = match bonly_point {
        Some(params) => {
            let mut total = vec![0.0; curve_x.len()];
            for comp in components {
                if comp.yield_ref.eval(params) == 0.0 {
                    continue;
                }
                let curve = data.rate(comp, &curve_x, params)?;
                for (total, y) in total.iter_mut().zip(curve) {
                    *total += y * curve_scale;
                }
            }
            Some(total)
        }
        None => None,
    };

    // pulls (data - fit) / sigma, from the exact integrals over the bins
    let expected = data.expected(fit_point)?;
    let pulls: Vec<f64> = (0..counts.len())
        .map(|b| {
            let difference = counts[b] - expected[b];
            let sigma = if difference >= 0.0 {
                errors[b].0
            } else {
                errors[b].1
            };
            if sigma > 0.0 && sigma.is_finite() {
                difference / sigma
            } else {
                difference / expected[b].max(1.0).sqrt()
            }
        })
        .collect();

    let y_scale = y_scale(&points, &total, bonly_curve.as_deref(), opts.log_y);
    let mut c = Canvas::new(7.4, if opts.show_pull_panel { 7.0 } else { 5.8 });
    let x_scale = Scale::linear(x_lo, x_hi);
    let area = if opts.show_pull_panel {
        [0.14, 0.34, 0.81, 0.58]
    } else {
        [0.14, 0.14, 0.81, 0.77]
    };
    let ax = Axes::at(&c, area, x_scale, y_scale);
    let ticks = Ticks::new(&ax, 12.5);
    ax.clip(&mut c);
    ticks.grid(&mut c, &ax, &Stroke::dotted("#e2e2e2", 0.7));

    let mut draw_curve = |ys: &[f64], stroke: &Stroke| {
        let lowest = if opts.log_y {
            y_scale.lo * 0.5
        } else {
            f64::NEG_INFINITY
        };
        let finite = curve_x.iter().zip(ys).filter(|(_, y)| y.is_finite());
        let points: Vec<(f64, f64)> = finite.map(|(&x, y)| ax.p(x, y.max(lowest))).collect();
        c.polyline(&points, stroke);
    };
    for (i, curve) in component_curves.iter().enumerate() {
        draw_curve(curve, &component_stroke(i, &components[i]));
    }
    let bonly_stroke = Stroke::dashes("#d62728", 1.9);
    if let Some(curve) = &bonly_curve {
        draw_curve(curve, &bonly_stroke);
    }
    let total_stroke = Stroke::solid("#1f77b4", 2.2);
    draw_curve(&total, &total_stroke);
    draw_data(&mut c, &ax, &points);

    let mut entries = vec![
        (Swatch::Point, "Data".to_string()),
        (Swatch::Line(total_stroke), "Total fit (S+B)".to_string()),
    ];
    if bonly_curve.is_some() {
        entries.push((Swatch::Line(bonly_stroke), "B-only fit".to_string()));
    }
    for (i, comp) in components.iter().enumerate() {
        let label = opts.component_labels.get(i).unwrap_or(&comp.name);
        entries.push((Swatch::Line(component_stroke(i, comp)), label.clone()));
    }
    let on_the_right = room_on_the_right(edges, counts.iter().map(|n| n.max(0.0)));
    draw_parametric_legend(&mut c, &ax, opts.title.as_ref(), &entries, on_the_right);
    c.end_clip();

    ax.frame(&mut c);
    let x_style = TickStyle {
        labels: !opts.show_pull_panel,
        ..cms_ticks()
    };
    let x_ticks = labelled(&ticks.x);
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &x_ticks, &x_style);
    let y_ticks = ticks.labelled_y(&ax);
    let left = draw_ticks(&mut c, &ax, Side::Left, &y_ticks, &cms_ticks());
    ylabel(&mut c, &ax, &opts.y_label, 14.5, left, false);
    if !opts.show_pull_panel {
        xlabel(&mut c, &ax, &opts.x_label, 15.0, below);
    }
    header(&mut c, &ax, &opts.cms_label, opts.lumi_label.as_deref());
    if opts.show_pull_panel {
        draw_pull_panel(&mut c, edges, &pulls, &x_ticks, &opts.x_label);
    }
    c.save(out_path)
}

/// A bin's content as it is drawn, with its error bars.
struct DataPoint {
    bin: (f64, f64),
    y: f64,
    down: f64,
    up: f64,
}

/// The dash-dotted line of a signal component or the dotted one of a background.
fn component_stroke(i: usize, comp: &ParamComponent) -> Stroke {
    let color = COMPONENT_COLORS[i % COMPONENT_COLORS.len()];
    let stroke = if comp.is_signal {
        Stroke::dashed(color, 1.5, &[4.0, 2.0, 1.2, 2.0])
    } else {
        Stroke::dotted(color, 1.5)
    };
    stroke.alpha(0.85)
}

/// A y range that holds the data with their error bars and the curves, with room for the legend.
fn y_scale(points: &[DataPoint], total: &[f64], bonly: Option<&[f64]>, log: bool) -> Scale {
    let tops = points.iter().map(|p| p.y + p.up);
    let curves = total.iter().chain(bonly.unwrap_or_default()).copied();
    let finite = tops.chain(curves).filter(|y| y.is_finite());
    let mut highest = finite.fold(0.0, f64::max);
    if highest <= 0.0 {
        highest = 1.0;
    }
    if !log {
        return Scale::linear(0.0, highest * 1.32);
    }
    let heights = points.iter().map(|p| p.y).chain(total.iter().copied());
    let positive = heights.filter(|y| y.is_finite() && *y > 0.0);
    let lowest = positive.fold(f64::INFINITY, f64::min);
    let lo = if lowest.is_finite() {
        (lowest * 0.25).min(0.5)
    } else {
        0.1
    };
    Scale::log(lo, (highest * 12.0).max(lo * 100.0))
}

fn draw_data(c: &mut Canvas, ax: &Axes, points: &[DataPoint]) {
    let stroke = Stroke::solid("black", 1.25);
    for point in points.iter().filter(|p| !ax.y.log || p.y > 0.0) {
        let (lo, hi) = point.bin;
        let (x, y) = ax.p(0.5 * (lo + hi), point.y);
        let low = (point.y - point.down).max(ax.y.lo);
        c.line((x, ax.py(low)), (x, ax.py(point.y + point.up)), &stroke);
        c.line((ax.px(lo), y), (ax.px(hi), y), &stroke);
        c.marker(x, y, 5.2, "black");
    }
}

/// The panel below the fit: a bar per bin from zero to its pull, over bands at one and two standard deviations.
fn draw_pull_panel(
    c: &mut Canvas,
    edges: &[f64],
    pulls: &[f64],
    x_ticks: &[(f64, Option<String>, bool)],
    x_label: &str,
) {
    let finite = pulls.iter().copied().filter(|v| v.is_finite());
    let largest = finite.map(f64::abs).fold(0.0, f64::max);
    let limit = (largest * 1.15).ceil().clamp(3.5, 8.0);
    let ax = Axes::at(
        c,
        [0.14, 0.11, 0.81, 0.20],
        Scale::linear(edges[0], edges[edges.len() - 1]),
        Scale::linear(-limit, limit),
    );
    ax.clip(c);
    for (level, color) in [(2.0, "#f5f5f5"), (1.0, "#e8f1fa")] {
        let (top, bottom) = (ax.py(level), ax.py(-level));
        c.rect(ax.left, top, ax.width, bottom - top, color, 0.85, false);
    }
    let two_sigma = Stroke::dashed("#999999", 0.85, &[3.0, 3.0]);
    let one_sigma = Stroke::dashed("#6c8ebf", 0.9, &[4.0, 2.5]);
    for (level, stroke) in [(2.0, two_sigma), (1.0, one_sigma)] {
        ax.horizontal(c, -level, &stroke);
        ax.horizontal(c, level, &stroke);
    }
    ax.horizontal(c, 0.0, &Stroke::solid("#444444", 0.9));
    for (bin, &pull) in edges.windows(2).zip(pulls) {
        if !pull.is_finite() {
            continue;
        }
        let (left, right) = (ax.px(bin[0]), ax.px(bin[1]));
        let pad = 0.08 * (right - left);
        let width = ((right - left) - 2.0 * pad).max(1.0);
        let top = ax.py(pull.max(0.0));
        let height = (ax.py(pull.min(0.0)) - top).max(0.5);
        let fill = if pull.abs() > 2.0 {
            "#d62728"
        } else {
            "#4c78a8"
        };
        c.rect(left + pad, top, width, height, fill, 0.78, true);
    }
    c.end_clip();

    ax.frame(c);
    let style = TickStyle {
        inward: true,
        mirror: true,
        ..TickStyle::new(12.0)
    };
    let below = draw_ticks(c, &ax, Side::Bottom, x_ticks, &style);
    let y_ticks = labelled(&linear_ticks(ax.y.lo, ax.y.hi, 4));
    let left = draw_ticks(c, &ax, Side::Left, &y_ticks, &style);
    xlabel(c, &ax, x_label, 15.0, below);
    ylabel(c, &ax, r"(Data − Fit) / $\sigma$", 11.5, left, false);
}

fn draw_parametric_legend(
    c: &mut Canvas,
    ax: &Axes,
    title: Option<&String>,
    entries: &[(Swatch, String)],
    on_the_right: bool,
) {
    let legend = Legend {
        size: 10.5,
        row: pt(10.5 * 1.48),
        swatch: pt(18.0),
        gap: pt(6.0),
    };
    let title = title.map_or(&[][..], std::slice::from_ref);
    let (pad, margin) = (pt(6.5), pt(8.0));
    let content = super::axes::widest(title, legend.size).max(legend.width(entries));
    let width = (content + 2.0 * pad).min(ax.width * 0.52);
    let height = 2.0 * pad + (entries.len() + title.len()) as f64 * legend.row;
    let left = if on_the_right {
        ax.right() - width - margin
    } else {
        ax.left + margin
    };
    let top = ax.top + margin;
    c.card(left, top, width, height, 0.88, "#d0d0d0");
    let first = (left + pad, top + pad + 0.5 * legend.row);
    let next = text_lines(c, first, HAlign::Left, title, legend.size, legend.row);
    legend.draw(c, left + pad, next, entries);
}
