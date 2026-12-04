//! Plots: the 2D exclusion map and 1D limit bands, pre/post-fit stacks per region group, pulls and impacts, each as
//! PNG, SVG or PDF (by the file's extension), drawn as the Python reference draws them with matplotlib.
//!
//! The exclusion map (dM against the parent mass) is a 700 x 600
//! canvas, viridis colour map of the 95% CL cross-section upper limit (r x sigma_theory, log scale, fb), the expected
//! exclusion (r = 1) in magenta with its +-1 sigma band dashed, the observed in black, a grid, "CMS Preliminary". The
//! limit is interpolated linearly in 1/r over a Delaunay triangulation of the mass points, as ROOT's `TGraph2D` does.

mod axes;
mod canvas;
pub mod contour;
pub mod discrete;
pub mod gof;
mod grid;
pub mod parametric;
pub mod scan;
pub mod toys;
mod viridis;

pub use contour::{plot_contour_2d, ContourPlotOptions, ContourPlotResult, PlottedContour};
pub use discrete::{
    plot_bias_study, plot_envelope_scan, BiasPlotMode, BiasPlotOptions, EnvelopePlotOptions,
};
pub use gof::{plot_gof, GofPlotOptions, GofPlotResult};
pub use parametric::{plot_parametric_fit, ParametricPlotOptions};
pub use scan::{
    analyze_scan, plot_scan, BreakdownComponent, Crossing, LevelInterval, LineStyle, ScanCurve,
    ScanPlotOptions, ScanPlotResult, ScanSummary,
};
pub use toys::{plot_hypo_test, ToyPlotOptions};

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use axes::{
    auto_ticks, draw_ticks, labelled, linear_ticks, log_ticks, widest, xlabel, ylabel, Axes, Scale,
    Side, TickStyle,
};
use canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};

use crate::datacard::matches;
use crate::diagnostics::{garwood, Diagnostics};
use crate::impacts::Impacts;
use crate::pyfmt::g;

/// The order of a point's limits.
const KEYS: [&str; 6] = ["exp-2", "exp-1", "exp0", "exp+1", "exp+2", "obs"];

const CMS_TEXT: &str = r"$\mathbf{CMS}$ $\mathit{Preliminary}$";

/// Axis labels, the process text and the plotted ranges of one kind of signal.
struct Spec {
    x: &'static str,
    y: &'static str,
    lines: &'static [&'static str],
    x_range: Option<(f64, f64)>,
    y_range: Option<(f64, f64)>,
    generic: bool,
}

fn spec(process: &str) -> Spec {
    match process {
        "TChiWZ" => Spec {
            x: r"$m_{(\tilde{\chi}^{\pm}_{1},\,\tilde{\chi}^{0}_{2})}$ [GeV]",
            y: r"$\Delta m(\tilde{\chi}^{\pm}_{1}, \tilde{\chi}^{0}_{1})$ [GeV]",
            lines: &[
                r"$pp \rightarrow \tilde{\chi}^{\pm}_{1}\,\tilde{\chi}^{0}_{2}$  (Wino)",
                r"$\tilde{\chi}^{\pm}_{1} \rightarrow W^{*}\tilde{\chi}^{0}_{1},\ \tilde{\chi}^{0}_{2} \rightarrow Z^{*}\tilde{\chi}^{0}_{1}$",
            ],
            x_range: Some((100.0, 500.0)),
            y_range: Some((3.0, 150.0)),
            generic: false,
        },
        "TSlepSlep" => Spec {
            x: r"$m_{\tilde{\ell}}$ [GeV]",
            y: r"$m_{\tilde{\ell}} - m_{\tilde{\chi}^{0}_{1}}$ [GeV]",
            lines: &[
                r"$pp \rightarrow \tilde{\ell}_{L/R}\,\tilde{\ell}_{L/R};\ \tilde{\ell} \rightarrow \ell\,\tilde{\chi}^{0}_{1}$",
            ],
            x_range: Some((100.0, 350.0)),
            y_range: Some((0.0, 140.0)),
            generic: false,
        },
        _ => Spec {
            x: r"$m_{P}$ [GeV]",
            y: r"$m_{P} - m_{\tilde{\chi}^{0}_{1}}$ [GeV]",
            lines: &[],
            x_range: None,
            y_range: None,
            generic: true,
        },
    }
}

pub use crate::names::masses;

/// A cross-section as a function of the parent mass, from a CSV (`mass,xsec`), interpolated exponentially between
/// points as `XsecTool::GetXsec_SMS` does, 0 outside the table.
#[derive(Debug, Clone, PartialEq)]
pub struct XsecTable {
    mass: Vec<f64>,
    xsec: Vec<f64>,
    br: f64,
}

impl XsecTable {
    /// Read `path` (lines `mass,xsec`; `#` comments and a `mass` header skipped), scaled by the branching fraction `br`.
    pub fn read(path: &str, br: f64) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let (mut mass, mut xsec) = (Vec::new(), Vec::new());
        for line in text.lines() {
            if line.trim().is_empty() || line.starts_with('#') || line.starts_with("mass") {
                continue;
            }
            let fields: Vec<&str> = line.split(',').collect();
            let number = |i: usize| -> Result<f64, String> {
                fields
                    .get(i)
                    .and_then(|v| v.trim().parse().ok())
                    .ok_or_else(|| format!("{path}: not mass,xsec: {line}"))
            };
            mass.push(number(0)?);
            xsec.push(number(1)?);
        }
        if mass.len() < 2 {
            return Err(format!("{path}: fewer than two mass points"));
        }
        Ok(XsecTable { mass, xsec, br })
    }

    /// The cross-section at parent mass `mp`.
    pub fn at(&self, mp: f64) -> f64 {
        let (m, x) = (&self.mass, &self.xsec);
        if !(mp >= m[0] && mp <= m[m.len() - 1]) {
            return 0.0;
        }
        let first_not_below = m.partition_point(|&v| v < mp);
        let i = first_not_below.saturating_sub(1).min(m.len() - 2);
        let beta = (x[i] / x[i + 1]).ln() / (m[i + 1] - m[i]);
        self.br * x[i] * (beta * (m[i] - mp)).exp()
    }
}

/// One mass point's limits: its name and {"exp-2", ..., "obs"}.
pub type LimitPoint = (String, HashMap<String, f64>);

/// The points of a limits JSON (`{signal: {"exp-2": .., "obs": ..}}`, as `hep-combine limits` and CollectLimits write
/// it), in the file's order.
pub fn read_limits(text: &str) -> Result<Vec<LimitPoint>, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let object = value.as_object().ok_or("not a JSON object")?;
    let mut out = Vec::new();
    for (name, v) in object {
        let mut values = HashMap::new();
        for (k, x) in v
            .as_object()
            .ok_or_else(|| format!("{name}: not an object"))?
        {
            if let Some(x) = x.as_f64() {
                values.insert(k.clone(), x);
            }
        }
        out.push((name.clone(), values));
    }
    Ok(out)
}

/// matplotlib's tick look of these plots: ticks in, on all four sides, 13-point labels.
fn cms_ticks() -> TickStyle {
    TickStyle {
        inward: true,
        mirror: true,
        ..TickStyle::new(13.0)
    }
}

/// The 2D exclusion map of `limits`, written to `out`. `xsec`: colour the cross-section upper limit in fb (else r);
/// `process`: TChiWZ, TSlepSlep or generic (labels and ranges); `observed`: draw the observed contour and colour by
/// it (when every point has one).
pub fn limit_map(
    limits: &[LimitPoint],
    out: &Path,
    xsec: Option<&XsecTable>,
    process: &str,
    observed: bool,
    lumi: Option<&str>,
    note: Option<&str>,
) -> Result<(), String> {
    let spec = spec(process);
    let mut pts = Vec::new();
    for (name, values) in limits {
        pts.push((masses(name)?, values));
    }
    let mp: Vec<f64> = pts.iter().map(|p| p.0 .0).collect();
    let dm: Vec<f64> = pts.iter().map(|p| p.0 .0 - p.0 .1).collect();
    // at least three points not on one line (the centred points' scatter matrix has rank 2)
    let n = mp.len() as f64;
    let (mx, my) = (mp.iter().sum::<f64>() / n, dm.iter().sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for (x, y) in mp.iter().zip(&dm) {
        sxx += (x - mx) * (x - mx);
        syy += (y - my) * (y - my);
        sxy += (x - mx) * (y - my);
    }
    if pts.len() < 3 || sxx * syy - sxy * sxy <= 1e-12 * (sxx + syy).powi(2) {
        return Err(
            "a 2D map needs at least three mass points that are not on one line; use limit_bands"
                .into(),
        );
    }
    let span = |v: &[f64]| {
        (
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let xr = spec.x_range.unwrap_or_else(|| span(&mp));
    let yr = spec.y_range.unwrap_or_else(|| span(&dm));
    let steps = |(a, b): (f64, f64)| -> Vec<f64> {
        (0..)
            .map(|k| a + k as f64)
            .take_while(|v| *v < b + 1.0)
            .collect()
    };
    let (gx, gy) = (steps(xr), steps(yr));
    let points: Vec<(f64, f64)> = mp.iter().copied().zip(dm.iter().copied()).collect();
    let tri = grid::TriGrid::new(&points, &gx, &gy);
    let has = |key: &str| pts.iter().all(|p| p.1.contains_key(key));
    // r on the grid: linear in 1/r
    let grid_r = |key: &str| -> Vec<f64> {
        let inv: Vec<f64> = pts
            .iter()
            .map(|p| match p.1.get(key) {
                Some(&v) if v > 0.0 => 1.0 / v,
                _ => f64::NAN,
            })
            .collect();
        tri.interpolate(&inv)
            .iter()
            .map(|z| if *z == 0.0 { f64::NAN } else { 1.0 / z })
            .collect()
    };
    let color_key = if observed && has("obs") {
        "obs"
    } else {
        "exp0"
    };
    let r = grid_r(color_key);
    let nx = gx.len();
    let ul: Vec<f64> = r
        .iter()
        .enumerate()
        .map(|(k, r)| {
            let v = r * xsec.map_or(1.0, |x| x.at(gx[k % nx]));
            if v.is_finite() && v > 0.0 {
                v
            } else {
                f64::NAN
            }
        })
        .collect();
    let finite = ul.iter().copied().filter(|v| v.is_finite());
    let (vmin, vmax) = (
        finite.clone().fold(f64::INFINITY, f64::min),
        finite.fold(f64::NEG_INFINITY, f64::max),
    );
    if !vmin.is_finite() {
        return Err("no mass point inside the plotted range".into());
    }
    let norm = |v: f64| (v.ln() - vmin.ln()) / (vmax.ln() - vmin.ln());

    let mut c = Canvas::new(7.0, 6.0);
    let ax = Axes::at(
        &c,
        [0.15, 0.15, 0.65, 0.78],
        Scale::linear(xr.0, xr.1),
        Scale::linear(yr.0, yr.1),
    );
    let cax = Axes::at(
        &c,
        [0.81, 0.15, 0.03, 0.78],
        Scale::linear(0.0, 1.0),
        Scale::log(vmin, vmax),
    );

    // the colour map: cells centred on the grid points, a run of equal colours as one rectangle
    ax.clip(&mut c);
    let edges = |g: &[f64]| -> Vec<f64> {
        let mut e = vec![g[0] - 0.5 * (g[1] - g[0])];
        e.extend(g.windows(2).map(|w| 0.5 * (w[0] + w[1])));
        e.push(g[g.len() - 1] + 0.5 * (g[g.len() - 1] - g[g.len() - 2]));
        e
    };
    let (ex, ey) = (edges(&gx), edges(&gy));
    for j in 0..gy.len() {
        let (top, bottom) = (ax.py(ey[j + 1]), ax.py(ey[j]));
        let mut i = 0;
        while i < nx {
            let v = ul[j * nx + i];
            if !v.is_finite() {
                i += 1;
                continue;
            }
            let color = viridis::color(norm(v));
            let mut end = i + 1;
            while end < nx
                && ul[j * nx + end].is_finite()
                && viridis::color(norm(ul[j * nx + end])) == color
            {
                end += 1;
            }
            let (left, right) = (ax.px(ex[i]), ax.px(ex[end]));
            c.rect(left, top, right - left, bottom - top, &color, 1.0, true);
            i = end;
        }
    }
    // the grid, then the contours
    let xticks = auto_ticks(&ax.x, ax.width, 13.0, true);
    let yticks = auto_ticks(&ax.y, ax.height, 13.0, false);
    axes::grid(
        &mut c,
        &ax,
        &xticks,
        &yticks,
        &Stroke::dotted("black", 0.6).alpha(0.6),
    );
    let mut styles = vec![
        ("exp0", Stroke::solid("magenta", 5.0)),
        ("exp+1", Stroke::dashed("#cc00cc", 4.0, &[5.0, 3.0])),
        ("exp-1", Stroke::dashed("#cc00cc", 4.0, &[5.0, 3.0])),
    ];
    if observed && has("obs") {
        styles.push(("obs", Stroke::solid("black", 4.0)));
    }
    for (key, stroke) in &styles {
        if !has(key) {
            continue;
        }
        for line in grid::contour(&grid_r(key), &gx, &gy, 1.0) {
            let px: Vec<(f64, f64)> = line.iter().map(|&(x, y)| ax.p(x, y)).collect();
            c.polyline(&px, stroke);
        }
    }
    c.end_clip();

    // axes, ticks and labels
    ax.frame(&mut c);
    let style = cms_ticks();
    let below = draw_ticks(&mut c, &ax, Side::Bottom, &labelled(&xticks), &style);
    let left = draw_ticks(&mut c, &ax, Side::Left, &labelled(&yticks), &style);
    xlabel(&mut c, &ax, spec.x, 17.0, below);
    ylabel(&mut c, &ax, spec.y, 17.0, left, false);

    // the colour bar
    for i in 0..256 {
        let (y0, y1) = (
            cax.top + cax.height * (1.0 - (i + 1) as f64 / 256.0),
            cax.top + cax.height * (1.0 - i as f64 / 256.0),
        );
        let [r, g, b] = viridis::VIRIDIS[i];
        c.rect(
            cax.left,
            y0,
            cax.width,
            y1 - y0,
            &format!("#{r:02x}{g:02x}{b:02x}"),
            1.0,
            true,
        );
    }
    cax.frame(&mut c);
    let reach = draw_ticks(
        &mut c,
        &cax,
        Side::Right,
        &log_ticks(vmin, vmax),
        &TickStyle::new(13.0),
    );
    let label = if xsec.is_some() {
        "95% CL upper limit [fb]"
    } else {
        "95% CL upper limit on r"
    };
    ylabel(&mut c, &cax, label, 15.0, reach, true);

    // texts in figure coordinates
    let fig = |x: f64, y: f64, c: &Canvas| (x * c.width, (1.0 - y) * c.height);
    let (x, y) = fig(0.16, 0.95, &c);
    c.text(x, y, CMS_TEXT, &TextStyle::new(16.0));
    if let Some(lumi) = lumi {
        let (x, y) = fig(0.80, 0.95, &c);
        c.text(
            x,
            y,
            lumi,
            &TextStyle::new(14.0).align(HAlign::Right, VAlign::Baseline),
        );
    }
    let mut y = 0.36;
    for line in spec.lines {
        let (px, py) = fig(0.18, y, &c);
        c.text(px, py, line, &TextStyle::new(12.5).halo(2.5));
        y -= 0.06;
    }
    // the legend
    let (lx, ly) = (0.18, 0.24);
    let seg = |c: &mut Canvas, y: f64, stroke: &Stroke| {
        let (a, b) = (fig(lx, y, c), fig(lx + 0.04, y, c));
        c.line(a, b, stroke);
    };
    seg(&mut c, ly, &Stroke::solid("magenta", 2.5));
    for d in [0.012, -0.012] {
        seg(&mut c, ly + d, &Stroke::dotted("#cc00cc", 1.5));
    }
    let middle = TextStyle::new(12.5)
        .align(HAlign::Left, VAlign::Center)
        .halo(2.5);
    let (px, py) = fig(lx + 0.05, ly, &c);
    c.text(px, py, r"expected $\pm$ 1 $\sigma$", &middle);
    if styles.iter().any(|s| s.0 == "obs") {
        seg(&mut c, ly - 0.05, &Stroke::solid("black", 2.5));
        let (px, py) = fig(lx + 0.05, ly - 0.05, &c);
        c.text(px, py, "observed", &middle);
    }
    if !spec.generic {
        // the region where the LSP would be massless or lighter (dM >= mP), as the macro labels it
        let (x0, x1) = (xr.0.max(yr.0), xr.1.min(yr.1));
        if x1 > x0 {
            let (p0, p1) = (ax.p(x0, x0), ax.p(x1, x1));
            let angle = (-(p1.1 - p0.1)).atan2(p1.0 - p0.0).to_degrees();
            let xm = x0 + 0.35 * (x1 - x0);
            let (px, py) = ax.p(xm - 4.0, xm + 4.0);
            let t = TextStyle::new(11.0)
                .color("gray")
                .align(HAlign::Center, VAlign::Bottom)
                .rotate(angle);
            c.text(px, py, r"$m_{\tilde{\chi}^{0}_{1}} < 0$", &t);
        }
    }
    if let Some(note) = note {
        let (w, a, d) = measure(note, 9.0);
        let (x, y) = (ax.left + 0.98 * ax.width, ax.top + 0.02 * ax.height);
        let pad = pt(0.3 * 9.0);
        c.rect(
            x - w - pad,
            y - pad,
            w + 2.0 * pad,
            a + d + 2.0 * pad,
            "white",
            0.8,
            false,
        );
        c.text(
            x,
            y,
            note,
            &TextStyle::new(9.0)
                .color("red")
                .align(HAlign::Right, VAlign::Top),
        );
    }
    c.save(out)
}

/// Legend entries: a filled patch, or a line (optionally with a marker).
enum Handle<'a> {
    Patch(&'a str),
    Line(Stroke, bool),
}

/// A frameless legend in the upper right corner of `ax` (matplotlib's `loc="upper right"` spacing), `size` points.
fn legend(c: &mut Canvas, ax: &Axes, entries: &[(Handle, &str)], size: f64) {
    let em = pt(size);
    let width = entries
        .iter()
        .map(|(_, l)| measure(l, size).0)
        .fold(0.0, f64::max);
    let right = ax.right() - 0.9 * em;
    let left = right - width - 2.8 * em;
    let mut y = ax.top + 0.9 * em + 0.5 * em;
    for (handle, label) in entries {
        let cy = y;
        match handle {
            Handle::Patch(color) => {
                c.rect(left, cy - 0.35 * em, 2.0 * em, 0.7 * em, color, 1.0, false)
            }
            Handle::Line(stroke, marker) => {
                c.line((left, cy), (left + 2.0 * em, cy), stroke);
                if *marker {
                    c.marker(left + em, cy, 6.0, &stroke.color);
                }
            }
        }
        c.text(
            left + 2.8 * em,
            cy,
            label,
            &TextStyle::new(size).align(HAlign::Left, VAlign::Center),
        );
        y += 1.5 * em;
    }
}

/// Parse a single mass token: digits with optional `p` or `.` decimal separator (e.g. `125`, `125p5`, `125.5`).
fn parse_mass_token(token: &str) -> Option<f64> {
    if token.is_empty() {
        return None;
    }
    if let Some((int, frac)) = token.split_once('p') {
        if !int.is_empty()
            && !frac.is_empty()
            && int.chars().all(|c| c.is_ascii_digit())
            && frac.chars().all(|c| c.is_ascii_digit())
        {
            return format!("{int}.{frac}")
                .parse::<f64>()
                .ok()
                .filter(|v| v.is_finite());
        }
        return None;
    }
    token.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Extract `(x_coord, parent_mass_for_xsec, is_two_mass)` from a 1D limit point key.
///
/// Accepts both two-mass SUSY keys (`..._<mP>_<mLSP>`, `..._SMS_<mP*100>_<mLSP*100>`, packed
/// `mP * 10000 + mLSP >= 100_000`) and single-mass keys (`"125"`, `"125.0"`, `"mH125"`,
/// `"ggH_125"`, `"Zprime_1500p5"`, etc.).
fn parse_band_point(name: &str) -> Result<(f64, f64, bool), String> {
    let mut parts = name.rsplitn(3, '_');
    if let (Some(b), Some(a)) = (parts.next(), parts.next()) {
        if let (Some(m1), Some(m2)) = (parse_mass_token(a), parse_mass_token(b)) {
            let (mp, mlsp) = if m1 >= 10000.0 {
                (m1 / 100.0, m2 / 100.0)
            } else {
                (m1, m2)
            };
            return Ok((mp - mlsp, mp, true));
        }
        if let Some(m) = parse_mass_token(b) {
            return Ok((m, m, false));
        }
        let stripped_b = b.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        if let Some(m) = parse_mass_token(stripped_b) {
            return Ok((m, m, false));
        }
    }
    if let Some(v) = parse_mass_token(name) {
        if v >= 100_000.0 && (v - v.trunc()).abs() < 1e-9 {
            let k = v as i64;
            let mp = (k / 10000) as f64;
            let mlsp = (k % 10000) as f64;
            return Ok((mp - mlsp, mp, true));
        }
        return Ok((v, v, false));
    }
    let stripped = name.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    if let Some(m) = parse_mass_token(stripped) {
        return Ok((m, m, false));
    }
    Err(format!("{name}: no mass in the name"))
}

fn limit_bands_xlabel(all_two_mass: bool, process: Option<&str>) -> String {
    if all_two_mass {
        match process {
            Some("TChiWZ") => spec("TChiWZ").y.to_string(),
            Some("TSlepSlep") => spec("TSlepSlep").y.to_string(),
            _ => r"$\Delta m$ [GeV]".to_string(),
        }
    } else {
        match process {
            Some("TChiWZ") => spec("TChiWZ").x.to_string(),
            Some("TSlepSlep") => spec("TSlepSlep").x.to_string(),
            Some("generic") | None => "Mass [GeV]".to_string(),
            Some(other) => format!("{other} mass [GeV]"),
        }
    }
}

/// The 1D limit plot: expected limit with its 68% (green) and 95% (yellow) bands and the observed,
/// against mass (for single-mass keys) or dM (for two-mass keys), in r or (with `xsec`) in fb,
/// written to `out`.
pub fn limit_bands(
    limits: &[LimitPoint],
    out: &Path,
    xsec: Option<&XsecTable>,
    lumi: Option<&str>,
) -> Result<(), String> {
    limit_bands_with_process(limits, out, xsec, None, lumi)
}

/// Like [`limit_bands`], taking an optional `--process` specification (`TChiWZ`, `TSlepSlep`,
/// `generic`, or a custom label) to determine the x-axis label instead of hard-coding `TChiWZ`.
pub fn limit_bands_with_process(
    limits: &[LimitPoint],
    out: &Path,
    xsec: Option<&XsecTable>,
    process: Option<&str>,
    lumi: Option<&str>,
) -> Result<(), String> {
    let mut pts = Vec::new();
    for (name, values) in limits {
        let (x, mp, is_two_mass) = parse_band_point(name)?;
        pts.push((x, mp, is_two_mass, values));
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let all_two_mass = !pts.is_empty() && pts.iter().all(|p| p.2);
    let xs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let scale: Vec<f64> = pts
        .iter()
        .map(|p| xsec.map_or(1.0, |x| x.at(p.1)))
        .collect();
    let col = |key: &str| -> Vec<f64> {
        pts.iter()
            .zip(&scale)
            .map(|(p, s)| p.3.get(key).copied().unwrap_or(f64::NAN) * s)
            .collect()
    };
    let cols: HashMap<&str, Vec<f64>> = KEYS.iter().map(|k| (*k, col(k))).collect();
    let mut ys: Vec<f64> = cols
        .values()
        .flatten()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if xsec.is_none() {
        ys.push(1.0);
    }
    if xs.is_empty() || ys.is_empty() {
        return Err("no limits to plot".into());
    }
    let lo = |v: &[f64]| v.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = |v: &[f64]| v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let mut c = Canvas::new(7.0, 6.0);
    let ax = Axes::at(
        &c,
        [0.15, 0.13, 0.80, 0.79],
        Scale::auto(lo(&xs), hi(&xs), false),
        Scale::auto(lo(&ys), hi(&ys), true),
    );
    ax.clip(&mut c);
    let band = |c: &mut Canvas, a: &[f64], b: &[f64], color: &str| {
        let mut poly: Vec<(f64, f64)> = xs.iter().zip(a).map(|(x, y)| ax.p(*x, *y)).collect();
        poly.extend(xs.iter().zip(b).rev().map(|(x, y)| ax.p(*x, *y)));
        c.polygon(&poly, color, 1.0, None);
    };
    band(&mut c, &cols["exp-2"], &cols["exp+2"], "#ffcc00");
    band(&mut c, &cols["exp-1"], &cols["exp+1"], "#00cc00");
    let line = |key: &str| -> Vec<(f64, f64)> {
        xs.iter()
            .zip(&cols[key])
            .filter(|(_, y)| y.is_finite())
            .map(|(x, y)| ax.p(*x, *y))
            .collect()
    };
    c.polyline(&line("exp0"), &Stroke::dashes("black", 2.0));
    let has_obs = cols["obs"].iter().any(|v| v.is_finite());
    if has_obs {
        let obs = line("obs");
        c.polyline(&obs, &Stroke::solid("black", 2.0));
        for (x, y) in obs {
            c.marker(x, y, 6.0, "black");
        }
    }
    if xsec.is_none() {
        c.line(
            (ax.left, ax.py(1.0)),
            (ax.right(), ax.py(1.0)),
            &Stroke::solid("red", 1.5),
        );
    }
    c.end_clip();
    ax.frame(&mut c);
    let style = cms_ticks();
    let below = draw_ticks(
        &mut c,
        &ax,
        Side::Bottom,
        &labelled(&auto_ticks(&ax.x, ax.width, 13.0, true)),
        &style,
    );
    let left = draw_ticks(
        &mut c,
        &ax,
        Side::Left,
        &log_ticks(ax.y.lo, ax.y.hi),
        &style,
    );
    let x_label = limit_bands_xlabel(all_two_mass, process);
    xlabel(&mut c, &ax, &x_label, 16.0, below);
    let label = if xsec.is_some() {
        "95% CL upper limit [fb]"
    } else {
        "95% CL upper limit on r"
    };
    ylabel(&mut c, &ax, label, 16.0, left, false);
    let mut entries = vec![
        (Handle::Patch("#ffcc00"), r"expected $\pm$ 2 $\sigma$"),
        (Handle::Patch("#00cc00"), r"expected $\pm$ 1 $\sigma$"),
        (
            Handle::Line(Stroke::dashes("black", 2.0), false),
            "median expected",
        ),
    ];
    if has_obs {
        entries.push((Handle::Line(Stroke::solid("black", 2.0), true), "observed"));
    }
    legend(&mut c, &ax, &entries, 12.0);
    c.text(
        0.15 * c.width,
        0.06 * c.height,
        CMS_TEXT,
        &TextStyle::new(15.0),
    );
    if let Some(lumi) = lumi {
        c.text(
            0.95 * c.width,
            0.06 * c.height,
            lumi,
            &TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline),
        );
    }
    c.save(out)
}

/// A named set of glob patterns: a group of bins for the stack plots, or a merge of processes into one label. A
/// name belongs to it when it matches one of `include` and none of `exclude`.
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    /// The group's name (plots) or the merged processes' label.
    pub name: String,
    /// Patterns a member matches (any one).
    pub include: Vec<String>,
    /// Patterns a member must not match.
    pub exclude: Vec<String>,
}

impl Group {
    /// A group of the names matching any of `include`.
    pub fn new(name: &str, include: Vec<String>) -> Self {
        Group {
            name: name.into(),
            include,
            exclude: Vec::new(),
        }
    }

    /// Whether `name` belongs to the group.
    pub fn contains(&self, name: &str) -> bool {
        self.include.iter().any(|p| matches(p, name))
            && !self.exclude.iter().any(|p| matches(p, name))
    }
}

/// matplotlib's `tab20` colours.
const TAB20: [&str; 20] = [
    "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a", "#d62728", "#ff9896",
    "#9467bd", "#c5b0d5", "#8c564b", "#c49c94", "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7",
    "#bcbd22", "#dbdb8d", "#17becf", "#9edae5",
];

/// Pre- or post-fit stacks of the background processes over the bins of each group, data on top, data / background
/// below; `which` is "prefit", "fit_b" or "fit_s". Processes join the first `merge` they belong to (others are drawn
/// as themselves); signal processes (`diag.signal_processes`, falling back to `*SMS*` only when empty) are left out.
/// Writes `<out>/<which>_<group>.<ext>` for each group with bins, and returns the paths.
pub fn stack(
    diag: &Diagnostics,
    out: &Path,
    which: &str,
    groups: &[Group],
    merge: &[Group],
    ext: &str,
) -> Result<Vec<PathBuf>, String> {
    let tab = diag
        .yields_of(which)
        .ok_or_else(|| format!("no {which} in these diagnostics"))?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let all = [Group::new("all", vec!["*".into()])];
    let groups = if groups.is_empty() { &all[..] } else { groups };
    let is_signal_proc = |process: &str| -> bool {
        if !diag.signal_processes.is_empty() {
            diag.signal_processes.iter().any(|s| s == process)
        } else {
            process.contains("SMS")
        }
    };
    let mut written = Vec::new();
    for group in groups {
        let bins: Vec<usize> = (0..diag.bins.len())
            .filter(|&b| group.contains(&diag.bins[b]))
            .collect();
        if bins.is_empty() {
            continue;
        }
        let n = bins.len();
        let mut stacks: Vec<(String, Vec<f64>)> = Vec::new();
        for (j, &b) in bins.iter().enumerate() {
            for (process, [value, _]) in &tab.bins[b].processes {
                if is_signal_proc(process) {
                    continue;
                }
                let label = merge
                    .iter()
                    .find(|m| m.contains(process))
                    .map_or(process.clone(), |m| m.name.clone());
                match stacks.iter_mut().find(|(l, _)| *l == label) {
                    Some((_, v)) => v[j] += value,
                    None => {
                        let mut v = vec![0.0; n];
                        v[j] = *value;
                        stacks.push((label, v));
                    }
                }
            }
        }
        stacks.sort_by(|a, b| a.1.iter().sum::<f64>().total_cmp(&b.1.iter().sum::<f64>()));
        let total: Vec<f64> = bins
            .iter()
            .map(|&b| tab.bins[b].total_background[0])
            .collect();
        let err: Vec<f64> = bins
            .iter()
            .map(|&b| tab.bins[b].total_background[1])
            .collect();
        let data: Vec<f64> = bins.iter().map(|&b| diag.data[b]).collect();
        let (lo, hi): (Vec<f64>, Vec<f64>) = data.iter().map(|&d| garwood(d)).unzip();

        let width = (0.32 * n as f64 + 3.0).max(8.0);
        let mut c = Canvas::new(width, 7.0);
        // the log range: every positive height drawn
        let mut heights: Vec<f64> = Vec::new();
        for (_, v) in &stacks {
            let mut bottom = vec![0.0; n];
            for j in 0..n {
                heights.push(bottom[j]);
                bottom[j] += v[j];
                heights.push(bottom[j]);
            }
        }
        for j in 0..n {
            heights.extend([
                total[j] - err[j],
                total[j] + err[j],
                data[j] - lo[j],
                data[j] + hi[j],
            ]);
        }
        let positive: Vec<f64> = heights
            .into_iter()
            .filter(|h| h.is_finite() && *h > 0.0)
            .collect();
        let ymin = positive.iter().cloned().fold(f64::INFINITY, f64::min);
        let ymax = positive.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let xscale = Scale::linear(-0.5, n as f64 - 0.5);
        let ax = Axes::at(
            &c,
            [0.08, 0.36, 0.72, 0.56],
            xscale,
            Scale::auto(ymin.min(ymax), ymax.max(ymin), true),
        );
        let rx = Axes::at(
            &c,
            [0.08, 0.12, 0.72, 0.22],
            xscale,
            Scale::linear(0.0, 2.0),
        );

        ax.clip(&mut c);
        let mut bottom = vec![0.0; n];
        for (i, (_, v)) in stacks.iter().enumerate() {
            for j in 0..n {
                let (y0, y1) = (bottom[j], bottom[j] + v[j]);
                if y1 > 0.0 {
                    let x = j as f64;
                    let top = ax.py(y1);
                    let base = if y0 > 0.0 {
                        ax.py(y0)
                    } else {
                        ax.bottom() + 1.0
                    };
                    c.rect(
                        ax.px(x - 0.5),
                        top,
                        ax.px(x + 0.5) - ax.px(x - 0.5),
                        base - top,
                        TAB20[i % 20],
                        1.0,
                        false,
                    );
                }
                bottom[j] += v[j];
            }
        }
        for j in 0..n {
            let (y0, y1) = (total[j] - err[j], total[j] + err[j]);
            if y1 > 0.0 {
                let x = j as f64;
                let base = if y0 > 0.0 {
                    ax.py(y0)
                } else {
                    ax.bottom() + 1.0
                };
                c.hatched_rect(
                    ax.px(x - 0.5),
                    ax.py(y1),
                    ax.px(x + 0.5) - ax.px(x - 0.5),
                    base - ax.py(y1),
                    "gray",
                );
            }
        }
        let error_bar = |c: &mut Canvas, a: &Axes, x: f64, y: f64, down: f64, up: f64| {
            let low = if y - down > 0.0 || !a.y.log {
                a.py(y - down)
            } else {
                a.bottom() + 1.0
            };
            c.line(
                (a.px(x), low),
                (a.px(x), a.py(y + up)),
                &Stroke::solid("black", 1.5),
            );
            if y > 0.0 || !a.y.log {
                c.marker(a.px(x), a.py(y), 4.0, "black");
            }
        };
        for j in 0..n {
            error_bar(&mut c, &ax, j as f64, data[j], lo[j], hi[j]);
        }
        c.end_clip();
        ax.frame(&mut c);
        let style = TickStyle::new(10.0);
        draw_ticks(&mut c, &ax, Side::Bottom, &[], &style);
        let left = draw_ticks(
            &mut c,
            &ax,
            Side::Left,
            &log_ticks(ax.y.lo, ax.y.hi),
            &style,
        );
        ylabel(&mut c, &ax, "events", 14.0, left, false);

        // the legend, outside on the right, in drawing order
        let em = pt(9.0);
        let mut y = ax.top + 0.5 * em;
        let lx = ax.right() + 0.01 * ax.width;
        let mut entry = |c: &mut Canvas, label: &str, draw: &dyn Fn(&mut Canvas, f64, f64)| {
            draw(c, lx + 0.4 * em, y + 0.5 * em);
            c.text(
                lx + 3.2 * em,
                y + 0.5 * em,
                label,
                &TextStyle::new(9.0).align(HAlign::Left, VAlign::Center),
            );
            y += 1.5 * em;
        };
        for (i, (label, _)) in stacks.iter().enumerate() {
            let color = TAB20[i % 20];
            entry(&mut c, label, &|c, x, y| {
                c.rect(x, y - 0.35 * em, 2.0 * em, 0.7 * em, color, 1.0, false)
            });
        }
        entry(&mut c, "uncertainty", &|c, x, y| {
            c.hatched_rect(x, y - 0.35 * em, 2.0 * em, 0.7 * em, "gray")
        });
        entry(&mut c, "data", &|c, x, y| {
            c.line(
                (x + em, y - 0.35 * em),
                (x + em, y + 0.35 * em),
                &Stroke::solid("black", 1.5),
            );
            c.marker(x + em, y, 4.0, "black");
        });

        // data / background
        rx.clip(&mut c);
        for j in 0..n {
            if total[j] > 0.0 {
                let x = j as f64;
                let (y0, y1) = (1.0 - err[j] / total[j], 1.0 + err[j] / total[j]);
                c.rect(
                    rx.px(x - 0.5),
                    rx.py(y1),
                    rx.px(x + 0.5) - rx.px(x - 0.5),
                    rx.py(y0) - rx.py(y1),
                    "lightgray",
                    1.0,
                    false,
                );
            }
        }
        for j in 0..n {
            if total[j] > 0.0 {
                error_bar(
                    &mut c,
                    &rx,
                    j as f64,
                    data[j] / total[j],
                    lo[j] / total[j],
                    hi[j] / total[j],
                );
            }
        }
        c.line(
            (rx.left, rx.py(1.0)),
            (rx.right(), rx.py(1.0)),
            &Stroke::solid("black", 1.0),
        );
        c.end_clip();
        rx.frame(&mut c);
        let names: Vec<(f64, Option<String>, bool)> = bins
            .iter()
            .enumerate()
            .map(|(j, &b)| (j as f64, Some(diag.bins[b].replace("Bin_", "")), true))
            .collect();
        draw_ticks(
            &mut c,
            &rx,
            Side::Bottom,
            &names,
            &TickStyle {
                rotation: 90.0,
                ..TickStyle::new(6.0)
            },
        );
        let ratio_ticks = linear_ticks(0.0, 2.0, 4);
        let left = draw_ticks(&mut c, &rx, Side::Left, &labelled(&ratio_ticks), &style);
        ylabel(&mut c, &rx, "data / bkg", 12.0, left, false);

        c.text(
            0.08 * c.width,
            0.06 * c.height,
            CMS_TEXT,
            &TextStyle::new(14.0),
        );
        let title = format!(
            "{}: {}",
            group.name,
            if which == "prefit" { "pre-fit" } else { which }
        );
        c.text(
            0.80 * c.width,
            0.06 * c.height,
            &title,
            &TextStyle::new(11.0).align(HAlign::Right, VAlign::Baseline),
        );
        c.tight(0.1);
        let path = out.join(format!("{which}_{}.{ext}", group.name));
        c.save(&path)?;
        written.push(path);
    }
    Ok(written)
}

/// matplotlib's `tight_layout` padding: 1.08 font sizes (10 points), in pixels.
fn tight_pad() -> f64 {
    pt(1.08 * 10.0)
}

/// Every constrained nuisance's post-fit value and error from fit `which` ("fit_b" or "fit_s"), on green (1 sigma)
/// and yellow (2 sigma) bands, written to `out`.
pub fn pulls_plot(diag: &Diagnostics, out: &Path, which: &str) -> Result<(), String> {
    let entry = match which {
        "fit_s" => diag.fit_s.as_ref().ok_or("no fit_s in these diagnostics")?,
        _ => &diag.fit_b,
    };
    let res = &entry.result;
    let pars: Vec<(String, f64, f64)> = if !diag.gaussian_nuisances.is_empty() {
        (0..res.names.len())
            .filter_map(|i| {
                let (_, prior_mean, prior_sigma) = diag
                    .gaussian_nuisances
                    .iter()
                    .find(|(nm, _, _)| nm == &res.names[i])?;
                let sigma = if prior_sigma.is_finite() && *prior_sigma > 0.0 {
                    *prior_sigma
                } else {
                    1.0
                };
                Some((
                    res.names[i].clone(),
                    (res.values[i] - prior_mean) / sigma,
                    res.errors[i] / sigma,
                ))
            })
            .collect()
    } else {
        (0..res.names.len())
            .filter(|&i| res.names[i] != "r")
            .map(|i| (res.names[i].clone(), res.values[i], res.errors[i]))
            .collect()
    };
    let n = pars.len().max(1);
    let mut c = Canvas::new(7.0, 0.25 * n as f64 + 1.5);
    let names: Vec<String> = pars.iter().map(|p| p.0.clone()).collect();
    let tick_out = pt(3.5) + pt(3.5);
    let left = tight_pad() + widest(&names, 8.0) + tick_out;
    let (_, a, d) = measure("0", 10.0);
    let (_, la, ld) = measure(r"post-fit $\theta$ ($\pm\sigma$)", 13.0);
    let bottom = tight_pad() + la + ld + pt(4.0) + a + d + tick_out;
    let (_, ta, td) = measure(which, 11.0);
    let top = tight_pad() + ta + td + pt(6.0);
    let right = tight_pad() + pt(5.0);
    let mut xs: Vec<f64> = vec![-2.0, 2.0];
    for (_, v, e) in &pars {
        xs.extend([v - e, v + e]);
    }
    let xs: Vec<f64> = xs.into_iter().filter(|v| v.is_finite()).collect();
    let ax = Axes {
        left,
        top,
        width: c.width - left - right,
        height: c.height - top - bottom,
        x: Scale::auto(
            xs.iter().cloned().fold(f64::INFINITY, f64::min),
            xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            false,
        ),
        y: Scale::auto(0.0, pars.len().saturating_sub(1) as f64, false),
    };
    ax.clip(&mut c);
    let span = |c: &mut Canvas, a: f64, b: f64, color: &str| {
        c.rect(
            ax.px(a),
            ax.top,
            ax.px(b) - ax.px(a),
            ax.height,
            color,
            0.3,
            false,
        );
    };
    span(&mut c, -1.0, 1.0, "#00cc00");
    span(&mut c, -2.0, -1.0, "#ffcc00");
    span(&mut c, 1.0, 2.0, "#ffcc00");
    for (i, (_, v, e)) in pars.iter().enumerate() {
        let y = ax.py(i as f64);
        c.line(
            (ax.px(v - e), y),
            (ax.px(v + e), y),
            &Stroke::solid("black", 1.5),
        );
        c.marker(ax.px(*v), y, 4.0, "black");
    }
    c.end_clip();
    ax.frame(&mut c);
    let style = TickStyle::new(10.0);
    let below = draw_ticks(
        &mut c,
        &ax,
        Side::Bottom,
        &labelled(&auto_ticks(&ax.x, ax.width, 10.0, true)),
        &style,
    );
    let ticks: Vec<(f64, Option<String>, bool)> = names
        .iter()
        .enumerate()
        .map(|(i, nm)| (i as f64, Some(nm.clone()), true))
        .collect();
    draw_ticks(&mut c, &ax, Side::Left, &ticks, &TickStyle::new(8.0));
    xlabel(&mut c, &ax, r"post-fit $\theta$ ($\pm\sigma$)", 13.0, below);
    c.text(
        ax.right(),
        ax.top - pt(6.0),
        which,
        &TextStyle::new(11.0).align(HAlign::Right, VAlign::Baseline),
    );
    c.save(out)
}

/// Pulls (left) and impacts on r (right) of the `top` highest-impact parameters, as `plotImpacts.py` lays them out,
/// written to `out`.
pub fn impacts_plot(imp: &Impacts, out: &Path, top: usize) -> Result<(), String> {
    let poi = &imp.poi;
    let params: Vec<_> = imp.params.iter().take(top).rev().collect();
    let [r_lo, r_hat, r_hi] = imp.poi_fit;
    let n = params.len();
    let mut c = Canvas::new(11.0, 0.3 * n as f64 + 2.0);
    let names: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
    let tick_out = pt(7.0);
    let left = tight_pad() + widest(&names, 8.0) + tick_out;
    let (_, a, d) = measure("0", 10.0);
    let xl = r"$(\hat{\theta} - \theta_0) / \Delta\theta$";
    let (_, la, ld) = measure(xl, 13.0);
    let bottom = tight_pad() + la + ld + pt(4.0) + a + d + tick_out;
    let title = format!(
        r"$\hat{{{poi}}}$ = {} $^{{+{}}}_{{-{}}}$",
        g(r_hat, 3),
        g(r_hi - r_hat, 2),
        g(r_hat - r_lo, 2)
    );
    let (_, sa, sd) = measure(&title, 13.0);
    let top_margin = tight_pad() + sa + sd + tight_pad();
    let gap = tight_pad() * 2.0;
    let right = tight_pad() + pt(5.0);
    let w = (c.width - left - right - gap) / 2.0;
    let h = c.height - top_margin - bottom;

    let mut pulls = Vec::new();
    let mut bars: Vec<f64> = vec![0.0];
    for p in &params {
        let [lo, best, hi] = p.fit;
        let (width, centre) = if p.constrained {
            ((p.prefit[2] - p.prefit[0]) / 2.0, p.prefit[1])
        } else {
            (1.0, p.prefit[1])
        };
        pulls.push((
            (best - centre) / width,
            (best - lo) / width,
            (hi - best) / width,
        ));
        bars.extend([p.r[0] - r_hat, p.r[2] - r_hat]);
    }
    let px: Vec<f64> = pulls
        .iter()
        .flat_map(|&(x, l, u)| [x - l, x + u])
        .filter(|v| v.is_finite())
        .collect();
    let ext = |v: &[f64]| {
        (
            v.iter().cloned().fold(f64::INFINITY, f64::min),
            v.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        )
    };
    let (pa, pb) = if px.is_empty() { (-1.0, 1.0) } else { ext(&px) };
    let (ba, bb) = ext(&bars);
    let yscale = Scale::auto(-0.35, n as f64 - 1.0 + 0.35, false);
    let axp = Axes {
        left,
        top: top_margin,
        width: w,
        height: h,
        x: Scale::auto(pa, pb, false),
        y: yscale,
    };
    let axi = Axes {
        left: left + w + gap,
        top: top_margin,
        width: w,
        height: h,
        x: Scale::auto(ba, bb, false),
        y: yscale,
    };

    axp.clip(&mut c);
    let gray = Stroke::solid("gray", 1.5);
    c.line((axp.px(0.0), axp.top), (axp.px(0.0), axp.bottom()), &gray);
    for v in [-1.0, 1.0] {
        c.line(
            (axp.px(v), axp.top),
            (axp.px(v), axp.bottom()),
            &Stroke::dotted("gray", 1.5),
        );
    }
    for (i, &(x, l, u)) in pulls.iter().enumerate() {
        let y = axp.py(i as f64);
        c.line(
            (axp.px(x - l), y),
            (axp.px(x + u), y),
            &Stroke::solid("black", 1.5),
        );
        c.marker(axp.px(x), y, 4.0, "black");
    }
    c.end_clip();
    axi.clip(&mut c);
    for (i, p) in params.iter().enumerate() {
        let (y0, y1) = (axi.py(i as f64 + 0.35), axi.py(i as f64 - 0.35));
        let y_mid = axi.py(i as f64);
        let d_up = p.r[2] - r_hat;
        let d_dn = p.r[0] - r_hat;
        let same_side = d_up * d_dn > 0.0;
        let (up_top, up_bot, dn_top, dn_bot) = if same_side {
            // Split the row vertically (upper half +1 sigma red, lower half -1 sigma blue) so
            // same-sided impact bars never occlude each other (`REV-UX-10.5`).
            (y0, y_mid, y_mid, y1)
        } else {
            (y0, y1, y0, y1)
        };
        for (d, top, bot, color) in [
            (d_up, up_top, up_bot, "#e0464b"),
            (d_dn, dn_top, dn_bot, "#4b7be0"),
        ] {
            let (a, b) = (axi.px(0.0).min(axi.px(d)), axi.px(0.0).max(axi.px(d)));
            c.rect(a, top, b - a, bot - top, color, 1.0, false);
        }
    }
    c.line((axi.px(0.0), axi.top), (axi.px(0.0), axi.bottom()), &gray);
    c.end_clip();
    let style = TickStyle::new(10.0);
    let ticks: Vec<(f64, Option<String>, bool)> = names
        .iter()
        .enumerate()
        .map(|(i, nm)| (i as f64, Some(nm.clone()), true))
        .collect();
    for (ax, label) in [
        (&axp, xl.to_string()),
        (&axi, format!(r"$\Delta\hat{{{poi}}}$")),
    ] {
        ax.frame(&mut c);
        let below = draw_ticks(
            &mut c,
            ax,
            Side::Bottom,
            &labelled(&auto_ticks(&ax.x, ax.width, 10.0, true)),
            &style,
        );
        xlabel(&mut c, ax, &label, 13.0, below);
    }
    draw_ticks(&mut c, &axp, Side::Left, &ticks, &TickStyle::new(8.0));
    draw_ticks(
        &mut c,
        &axi,
        Side::Left,
        &ticks,
        &TickStyle {
            labels: false,
            ..TickStyle::new(8.0)
        },
    );
    c.text(
        c.width / 2.0,
        0.02 * c.height,
        &title,
        &TextStyle::new(13.0).align(HAlign::Center, VAlign::Top),
    );
    c.save(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_point_parsing_and_xlabels_support_single_and_two_mass_keys() {
        assert_eq!(parse_band_point("125").unwrap(), (125.0, 125.0, false));
        assert_eq!(parse_band_point("ggH_125").unwrap(), (125.0, 125.0, false));
        assert_eq!(parse_band_point("mH125").unwrap(), (125.0, 125.0, false));
        assert_eq!(parse_band_point("Zprime_1500p5").unwrap(), (1500.5, 1500.5, false));
        assert_eq!(parse_band_point("TChiWZ_200_190").unwrap(), (10.0, 200.0, true));
        assert_eq!(parse_band_point("2000190").unwrap(), (10.0, 200.0, true));

        assert_eq!(limit_bands_xlabel(false, None), "Mass [GeV]");
        assert_eq!(limit_bands_xlabel(false, Some("generic")), "Mass [GeV]");
        assert_eq!(limit_bands_xlabel(false, Some("ggH")), "ggH mass [GeV]");
        assert_eq!(limit_bands_xlabel(true, None), r"$\Delta m$ [GeV]");
        assert_eq!(limit_bands_xlabel(true, Some("TChiWZ")), spec("TChiWZ").y);
        assert_eq!(limit_bands_xlabel(true, Some("TSlepSlep")), spec("TSlepSlep").y);
    }
}
