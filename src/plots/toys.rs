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

use super::axes::{header, Axes, Scale, Ticks};
use super::canvas::{Canvas, Stroke};
use super::histogram::{bars, room_on_the_right, steps, Arrow, AutoBins, Bins, ResultCard};
use super::legend::Swatch;
use super::CMS_TEXT;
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

const BINS: AutoBins = AutoBins {
    margin: 0.07,
    more: 2,
    fewest: 16,
    most: 60,
};
const OBSERVED: Arrow = Arrow {
    color: "#111111",
    guide_opacity: 0.55,
    start: 0.50,
};
const RESULTS: ResultCard = ResultCard {
    text: (9.5, 1.46),
    legend: (9.0, 1.44),
    widest: 0.56,
    opacity: 0.91,
};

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
    let finite = |toys: &[f64]| -> Vec<f64> {
        let toys = toys.iter().copied();
        toys.filter(|v| v.is_finite()).collect()
    };
    let (sb, b) = (finite(&point.q_sb), finite(&point.q_b));
    let mut sorted = [sb.as_slice(), b.as_slice()].concat();
    if sorted.is_empty() {
        return Err("plot_hypo_test: both q_sb and q_b contain no finite toys".into());
    }
    sorted.sort_by(f64::total_cmp);
    let tail = opts
        .tail
        .or_else(|| opts.test_stat.map(TestStatKind::tail_direction))
        .unwrap_or_else(|| infer_tail_direction(point, &sb, &b));
    let (range, count) = (opts.x_range, opts.bins);
    let bins = BINS.choose("plot_hypo_test", &sorted, point.q_obs, range, count)?;
    let (sb_heights, b_heights) = (fractions(&sb, &bins), fractions(&b, &bins));
    let heights = || sb_heights.iter().chain(&b_heights).copied();
    let peak = heights().fold(1e-6, f64::max);
    let y_scale = if opts.log_y {
        let lowest = heights().filter(|v| *v > 0.0).fold(f64::INFINITY, f64::min);
        let lo = if lowest.is_finite() {
            (0.3 * lowest).max(1e-6)
        } else {
            1e-4
        };
        Scale::log(lo, (peak * 6.0).max(lo * 10.0))
    } else {
        Scale::linear(0.0, peak * 1.32)
    };

    let mut c = Canvas::new(7.2, 6.0);
    let x_scale = Scale::linear(bins.lo, bins.hi);
    let ax = Axes::at(&c, [0.14, 0.14, 0.81, 0.77], x_scale, y_scale);
    let ticks = Ticks::new(&ax, 13.0);
    ax.clip(&mut c);
    ticks.grid(&mut c, &ax, &Stroke::dotted("#dddddd", 0.7));

    let edges = bins.edges();
    let beyond = (point.q_obs, tail);
    let b_fills = [("#fde8e8", 0.55), ("#d62728", 0.34)];
    let sb_fills = [("#e6f0fa", 0.55), ("#1f77b4", 0.42)];
    bars(&mut c, &ax, &edges, &b_heights, beyond, b_fills);
    bars(&mut c, &ax, &edges, &sb_heights, beyond, sb_fills);
    for (toys, heights, color) in [(&b, &b_heights, "#c0392b"), (&sb, &sb_heights, "#1f4e79")] {
        if !toys.is_empty() {
            steps(&mut c, &ax, &edges, heights, &Stroke::solid(color, 1.7));
        }
    }
    OBSERVED.draw(&mut c, &ax, point.q_obs);

    let both = sb_heights.iter().zip(&b_heights).map(|(sb, b)| sb + b);
    let on_the_right = room_on_the_right(&edges, both);
    let results = result_lines(point, opts, sb.len(), b.len());
    let entries = legend_entries(point.r, tail);
    RESULTS.draw(&mut c, &ax, on_the_right, &results, &entries);
    c.end_clip();

    let default_x = default_x_title(opts.test_stat);
    let titles = [
        opts.x_title.as_deref().unwrap_or(default_x),
        opts.y_title.as_deref().unwrap_or("Normalized toys"),
    ];
    ticks.finish(&mut c, &ax, titles, 16.0);
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    header(&mut c, &ax, cms, opts.lumi.as_deref());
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

/// The fraction of all `toys` in each bin.
fn fractions(toys: &[f64], bins: &Bins) -> Vec<f64> {
    let mut counts = vec![0usize; bins.n];
    for bin in toys.iter().filter_map(|&q| bins.find(q)) {
        counts[bin] += 1;
    }
    let all = toys.len().max(1) as f64;
    counts.iter().map(|&count| count as f64 / all).collect()
}

fn result_lines(
    point: &HypoTestPoint,
    opts: &ToyPlotOptions,
    n_sb: usize,
    n_b: usize,
) -> Vec<String> {
    let r = g(point.r, 4);
    let title = match (&opts.title, opts.test_stat) {
        (Some(title), _) => title.clone(),
        (None, Some(statistic)) => format!("HybridNew ({})  r = {r}", statistic.as_str()),
        (None, None) => format!("r = {r}"),
    };
    let level = |name: &str, value: f64, error: f64| {
        format!(r"$\mathrm{{CL}}_{name} = {value:.4} \pm {error:.4}$")
    };
    vec![
        title,
        format!(r"$q_{{\mathrm{{obs}}}} = {}$", g(point.q_obs, 4)),
        level("s", point.cls, point.cls_err),
        level("{s+b}", point.clsb, point.clsb_err),
        level("b", point.clb, point.clb_err),
        format!(r"$N_{{\mathrm{{toys}}}} = {n_sb} / {n_b}$"),
    ]
}

fn legend_entries(r: f64, tail: TailDirection) -> Vec<(Swatch, String)> {
    let patch = |fill, opacity, border: Option<&str>| Swatch::Patch {
        fill,
        opacity,
        height: RESULTS.patch_height(),
        border: border.map(|color| Stroke::solid(color, 1.2)),
    };
    let beyond = match tail {
        TailDirection::Right => r"($q \geq q_{\mathrm{obs}}$)",
        TailDirection::Left => r"($q \leq q_{\mathrm{obs}}$)",
    };
    vec![
        (
            patch("#e6f0fa", 0.8, Some("#1f4e79")),
            format!("S+B toys (r = {})", g(r, 3)),
        ),
        (
            patch("#fde8e8", 0.8, Some("#c0392b")),
            "B-only toys (r = 0)".into(),
        ),
        (
            patch("#1f77b4", 0.52, None),
            format!(r"$p_{{\mu}}$ tail {beyond}"),
        ),
        (
            patch("#d62728", 0.44, None),
            format!("$1 - p_b$ tail {beyond}"),
        ),
        (
            Swatch::Line(Stroke::solid(OBSERVED.color, 2.2)),
            "Observed".into(),
        ),
    ]
}
