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

use super::axes::{header, Axes, Scale, Ticks};
use super::canvas::{Canvas, Stroke};
use super::histogram::{bars, room_on_the_right, steps, Arrow, AutoBins, Bins, ResultCard};
use super::legend::Swatch;
use super::CMS_TEXT;
use crate::pyfmt::g;
use crate::toys::TailDirection;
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

const BINS: AutoBins = AutoBins {
    margin: 0.06,
    more: 1,
    fewest: 12,
    most: 50,
};
const OBSERVED: Arrow = Arrow {
    color: "#d62728",
    guide_opacity: 0.45,
    start: 0.52,
};
const RESULTS: ResultCard = ResultCard {
    text: (10.0, 1.48),
    legend: (9.5, 1.45),
    widest: 0.55,
    opacity: 0.90,
};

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
    let toys = summary.toys.iter().copied();
    let mut sorted: Vec<f64> = toys.filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return Err("plot_gof: summary contains no finite toys".into());
    }
    sorted.sort_by(f64::total_cmp);
    let bins = BINS.choose("plot_gof", &sorted, summary.obs, opts.x_range, opts.bins)?;

    let mut counts = vec![0usize; bins.n];
    let (mut underflow, mut overflow) = (0, 0);
    for &toy in &sorted {
        match bins.find(toy) {
            Some(bin) => counts[bin] += 1,
            None if toy < bins.lo => underflow += 1,
            None => overflow += 1,
        }
    }
    let heights: Vec<f64> = counts.iter().map(|&count| count as f64).collect();
    let ndof = opts.chi2_ndof.filter(|k| k.is_finite() && *k > 0.0);
    let chi2_curve = ndof.map_or(Vec::new(), |k| {
        chi2_curve(k, &bins, sorted.len() as f64 * bins.width())
    });
    let curve_heights = chi2_curve.iter().map(|point| point.1);
    let peak = heights
        .iter()
        .copied()
        .chain(curve_heights)
        .fold(1.0, f64::max);
    let y_scale = if opts.log_y {
        Scale::log(0.5, (peak * 4.0).max(5.0))
    } else {
        Scale::linear(0.0, peak * 1.30)
    };

    let mut c = Canvas::new(7.0, 6.0);
    let x_scale = Scale::linear(bins.lo, bins.hi);
    let ax = Axes::at(&c, [0.14, 0.14, 0.81, 0.77], x_scale, y_scale);
    let ticks = Ticks::new(&ax, 13.0);
    ax.clip(&mut c);
    ticks.grid(&mut c, &ax, &Stroke::dotted("#dddddd", 0.7));

    let bin_edges = bins.edges();
    let tail = (summary.obs, TailDirection::Right);
    let fills = [("#e6eef7", 1.0), ("#5b9bd5", 0.58)];
    bars(&mut c, &ax, &bin_edges, &heights, tail, fills);
    let outline = Stroke::solid("#1f4e79", 1.6);
    steps(&mut c, &ax, &bin_edges, &heights, &outline);
    let curve: Vec<(f64, f64)> = chi2_curve
        .iter()
        .filter(|(_, y)| !opts.log_y || *y >= y_scale.lo)
        .map(|&(x, y)| ax.p(x, y))
        .collect();
    c.polyline(&curve, &Stroke::dashes("#444444", 1.7));
    OBSERVED.draw(&mut c, &ax, summary.obs);

    let mut results: Vec<String> = opts.title.iter().cloned().collect();
    results.extend(result_lines(summary));
    if underflow > 0 || overflow > 0 {
        results.push(format!("underflow: {underflow}, overflow: {overflow}"));
    }
    let on_the_right = room_on_the_right(&bin_edges, heights);
    RESULTS.draw(&mut c, &ax, on_the_right, &results, &legend_entries(ndof));
    c.end_clip();

    let default_x = format!("Goodness of fit ({})", summary.algo);
    let titles = [
        opts.x_title.as_deref().unwrap_or(&default_x),
        opts.y_title.as_deref().unwrap_or("Number of toys"),
    ];
    ticks.finish(&mut c, &ax, titles, 16.0);
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    header(&mut c, &ax, cms, opts.lumi.as_deref());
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

/// The density of chi-squared with `ndof` degrees of freedom over the bins' range, times `scale`.
fn chi2_curve(ndof: f64, bins: &Bins, scale: f64) -> Vec<(f64, f64)> {
    let Ok(density) = ChiSquared::new(ndof) else {
        return Vec::new();
    };
    (0..220)
        .map(|i| bins.lo + (bins.hi - bins.lo) * (i as f64 / 219.0))
        .filter(|x| *x > 0.0)
        .map(|x| (x, scale * density.pdf(x)))
        .filter(|(_, y)| y.is_finite())
        .collect()
}

fn result_lines(summary: &GofSummary) -> Vec<String> {
    let n = summary.toys.len();
    let dropped = match summary.n_dropped {
        0 => String::new(),
        k => format!(" ({k} dropped)"),
    };
    let mut lines = vec![
        format!(r"$t_{{\mathrm{{obs}}}} = {}$", g(summary.obs, 4)),
        format!(r"$N_{{\mathrm{{toys}}}} = {n}${dropped}"),
    ];
    if let (Some(p), Some(error)) = (summary.p_value, summary.p_value_err) {
        lines.push(format!(r"$p = {p:.3} \pm {error:.3}$"));
    }
    lines
}

fn legend_entries(ndof: Option<f64>) -> Vec<(Swatch, String)> {
    let patch = |fill, opacity, border| Swatch::Patch {
        fill,
        opacity,
        height: RESULTS.patch_height(),
        border,
    };
    let outline = Some(Stroke::solid("#1f4e79", 1.1));
    let mut entries = vec![
        (patch("#e6eef7", 1.0, outline), "Toy distribution".into()),
        (
            patch("#5b9bd5", 0.65, None),
            r"Tail ($t \geq t_{\mathrm{obs}}$)".into(),
        ),
        (
            Swatch::Line(Stroke::solid(OBSERVED.color, 2.2)),
            "Observed".into(),
        ),
    ];
    if let Some(ndof) = ndof {
        let label = format!(r"$\chi^2$ (ndof = {})", g(ndof, 3));
        entries.push((Swatch::Line(Stroke::dashes("#444444", 1.5)), label));
    }
    entries
}
