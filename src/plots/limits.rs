//! Limits against mass: the 2D exclusion map and the 1D bands.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;

use super::axes::{draw_ticks, linspace, log_ticks, ylabel, Axes, Scale, Side, TickStyle, Ticks};
use super::canvas::{measure, min_max, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::heatmap::{color_bar, heat_map};
use super::legend::{Legend, Swatch};
use super::{grid, viridis, CMS_TEXT};
use crate::multidim::extract_contours_from_grid;
use crate::names::{masses, parse_mass_token};

/// The limits of a mass point.
const KEYS: [&str; 6] = ["exp-2", "exp-1", "exp0", "exp+1", "exp+2", "obs"];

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
            x: r"$m_{1}$ [GeV]",
            y: r"$m_{2}$ [GeV]",
            lines: &[],
            x_range: None,
            y_range: None,
            generic: true,
        },
    }
}

/// Configuration for [`limit_map_with_options`] and [`limit_bands_with_options`] (`VAL-13`).
#[derive(Debug, Clone)]
pub struct LimitPlotOptions {
    /// Process preset (`"generic"`, `"TChiWZ"`, `"TSlepSlep"`, or custom label). Defaults to `"generic"`.
    pub process: String,
    /// Draw observed limit curve/contour when present (default `true`).
    pub observed: bool,
    /// Optional luminosity / energy header (e.g. `"138 fb$^{-1}$ (13 TeV)"`).
    pub lumi: Option<String>,
    /// Optional annotation badge inside the plot.
    pub note: Option<String>,
    /// Optional CMS header override (`None` = `CMS Preliminary`, `Some("")` = omit header).
    pub cms_label: Option<String>,
    /// Optional x-axis label override.
    pub xlabel: Option<String>,
    /// Optional y-axis label override.
    pub ylabel: Option<String>,
    /// Optional x-axis range override `(lo, hi)`.
    pub x_range: Option<(f64, f64)>,
    /// Optional y-axis range override `(lo, hi)`.
    pub y_range: Option<(f64, f64)>,
}

impl Default for LimitPlotOptions {
    fn default() -> Self {
        LimitPlotOptions {
            process: "generic".to_string(),
            observed: true,
            lumi: None,
            note: None,
            cms_label: None,
            xlabel: None,
            ylabel: None,
            x_range: None,
            y_range: None,
        }
    }
}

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

/// The 2D exclusion map of `limits`, written to `out`. `xsec`: colour the cross-section upper limit in fb (else r);
/// `process`: `generic`, `TChiWZ`, or `TSlepSlep` (labels and ranges); `observed`: draw the observed contour and
/// colour by it (when every point has one).
pub fn limit_map(
    limits: &[LimitPoint],
    out: &Path,
    xsec: Option<&XsecTable>,
    process: &str,
    observed: bool,
    lumi: Option<&str>,
    note: Option<&str>,
) -> Result<(), String> {
    let opts = LimitPlotOptions {
        process: process.to_string(),
        observed,
        lumi: lumi.map(str::to_string),
        note: note.map(str::to_string),
        ..LimitPlotOptions::default()
    };
    limit_map_with_options(limits, out, xsec, &opts)
}

/// Like [`limit_map`], configured via [`LimitPlotOptions`] (supports custom `cms_label`, explicit
/// JSON `x`/`y` coordinates, and generic non-SUSY coordinate axes; `VAL-13`, `VAL-14`, `VAL-17`).
pub fn limit_map_with_options(
    limits: &[LimitPoint],
    out: &Path,
    xsec: Option<&XsecTable>,
    opts: &LimitPlotOptions,
) -> Result<(), String> {
    let spec = spec(&opts.process);
    let points = limits
        .iter()
        .map(|(name, values)| map_point(name, values, &opts.process))
        .collect::<Result<Vec<_>, _>>()?;
    // at least three points not on one line
    if points.len() < 3 || grid::collinear(&points) {
        return Err(
            "a 2D map needs at least three mass points that are not on one line; use limit_bands"
                .into(),
        );
    }
    let x_values = points.iter().map(|p| p.0);
    let y_values = points.iter().map(|p| p.1);
    let x_range = opts.x_range.or(spec.x_range);
    let y_range = opts.y_range.or(spec.y_range);
    let xr = x_range.unwrap_or_else(|| min_max(x_values));
    let yr = y_range.unwrap_or_else(|| min_max(y_values));
    // `VAL-17`: a fixed resolution, whatever the range
    const RESOLUTION: usize = 400;
    let gx = linspace(xr.0, xr.1, RESOLUTION);
    let gy = linspace(yr.0, yr.1, RESOLUTION);
    let triangulation = grid::TriGrid::new(&points, &gx, &gy);
    let has = |key: &str| limits.iter().all(|(_, values)| values.contains_key(key));
    // r on the grid: linear in 1/r
    let grid_r = |key: &str| -> Vec<f64> {
        let inverse = |(_, values): &LimitPoint| {
            let r = values.get(key).copied().filter(|r| *r > 0.0);
            r.map_or(f64::NAN, |r| 1.0 / r)
        };
        let inverse: Vec<f64> = limits.iter().map(inverse).collect();
        let on_grid = triangulation.interpolate(&inverse);
        let r = |z: f64| if z == 0.0 { f64::NAN } else { 1.0 / z };
        on_grid.into_iter().map(r).collect()
    };
    let observed = opts.observed && has("obs");
    let mut upper_limit = grid_r(if observed { "obs" } else { "exp0" });
    for row in upper_limit.chunks_mut(gx.len()) {
        for (value, &x) in row.iter_mut().zip(&gx) {
            *value *= xsec.map_or(1.0, |table| table.at(x));
            if !(value.is_finite() && *value > 0.0) {
                *value = f64::NAN;
            }
        }
    }
    let (lowest, highest) = min_max(upper_limit.iter().copied());
    if !lowest.is_finite() {
        return Err("no mass point inside the plotted range".into());
    }
    let (cmin, cmax) = if (highest - lowest).abs() <= 1e-12 * lowest.max(1e-30) {
        (lowest * 0.5, highest * 2.0)
    } else {
        (lowest, highest)
    };

    let mut c = Canvas::new(7.0, 6.0);
    let ax = Axes::at(
        &c,
        [0.15, 0.15, 0.65, 0.78],
        Scale::linear(xr.0, xr.1),
        Scale::linear(yr.0, yr.1),
    );
    ax.clip(&mut c);
    let norm = |v: f64| ((v.ln() - cmin.ln()) / (cmax.ln() - cmin.ln())).clamp(0.0, 1.0);
    heat_map(&mut c, &ax, (&gx, &gy), &upper_limit, norm);
    let ticks = Ticks::new(&ax, 13.0);
    ticks.grid(&mut c, &ax, &Stroke::dotted("black", 0.6).alpha(0.6));
    let one_sigma = Stroke::dashed("#cc00cc", 4.0, &[5.0, 3.0]);
    for (key, drawn, stroke) in [
        ("exp0", has("exp0"), Stroke::solid("magenta", 5.0)),
        ("exp+1", has("exp+1"), one_sigma.clone()),
        ("exp-1", has("exp-1"), one_sigma),
        ("obs", observed, Stroke::solid("black", 4.0)),
    ] {
        if !drawn {
            continue;
        }
        for line in extract_contours_from_grid(&gx, &gy, &grid_r(key), 1.0) {
            let line: Vec<(f64, f64)> = line.iter().map(|&(x, y)| ax.p(x, y)).collect();
            c.polyline(&line, &stroke);
        }
    }
    c.end_clip();

    // explicit coordinates of an unknown process are not masses
    let any_explicit = limits
        .iter()
        .any(|(_, values)| explicit_xy(values).is_some());
    let (default_x, default_y) = if any_explicit && spec.generic {
        ("x", "y")
    } else {
        (spec.x, spec.y)
    };
    let titles = [
        opts.xlabel.as_deref().unwrap_or(default_x),
        opts.ylabel.as_deref().unwrap_or(default_y),
    ];
    ticks.finish(&mut c, &ax, titles, 17.0);

    let bar = Axes::at(
        &c,
        [0.81, 0.15, 0.03, 0.78],
        Scale::linear(0.0, 1.0),
        Scale::log(cmin, cmax),
    );
    color_bar(&mut c, &bar, 256, viridis::color);
    let bar_ticks = log_ticks(cmin, cmax);
    let style = TickStyle::new(13.0);
    let reach = draw_ticks(&mut c, &bar, Side::Right, &bar_ticks, &style);
    ylabel(&mut c, &bar, limit_title(xsec), 15.0, reach, true);

    draw_map_texts(&mut c, opts, spec.lines, observed);
    if !spec.generic {
        draw_massless_line(&mut c, &ax);
    }
    if let Some(note) = opts.note.as_deref() {
        let (w, ascent, descent) = measure(note, 9.0);
        let (x, y) = (ax.left + 0.98 * ax.width, ax.top + 0.02 * ax.height);
        let pad = pt(0.3 * 9.0);
        let (width, height) = (w + 2.0 * pad, ascent + descent + 2.0 * pad);
        c.rect(x - w - pad, y - pad, width, height, "white", 0.8, false);
        let style = TextStyle::new(9.0)
            .color("red")
            .align(HAlign::Right, VAlign::Top);
        c.text(x, y, note, &style);
    }
    c.save(out)
}

/// The finite `x` and `y` given with a point, if both are.
fn explicit_xy(values: &HashMap<String, f64>) -> Option<(f64, f64)> {
    Some((finite(values, "x")?, finite(values, "y")?))
}

fn finite(values: &HashMap<String, f64>, key: &str) -> Option<f64> {
    values.get(key).copied().filter(|v| v.is_finite())
}

/// Where a limit goes on the map: its explicit coordinates, or those in its name (for a SUSY process the parent mass
/// and the mass difference).
fn map_point(
    name: &str,
    values: &HashMap<String, f64>,
    process: &str,
) -> Result<(f64, f64), String> {
    if let Some(point) = explicit_xy(values) {
        return Ok(point);
    }
    if !spec(process).generic {
        let (parent, lsp) = masses(name)?;
        return Ok((parent, parent - lsp));
    }
    last_two_numbers(name).ok_or_else(|| {
        format!(
            "{name}: no 2D coordinates in key name (supply explicit JSON 'x'/'y' fields or '<prefix>_<x>_<y>')"
        )
    })
}

/// The last two `_`-separated parts of a name, if both are numbers.
fn last_two_numbers(name: &str) -> Option<(f64, f64)> {
    let mut parts = name.rsplitn(3, '_');
    let (last, before) = (parts.next()?, parts.next()?);
    Some((parse_mass_token(before)?, parse_mass_token(last)?))
}

/// What a limit is quoted in.
fn limit_title(xsec: Option<&XsecTable>) -> &'static str {
    match xsec {
        Some(_) => "95% CL upper limit [fb]",
        None => "95% CL upper limit on r",
    }
}

/// The header, the process and the legend of a limit map, at fixed places of the figure.
fn draw_map_texts(c: &mut Canvas, opts: &LimitPlotOptions, process: &[&str], observed: bool) {
    let (width, height) = (c.width, c.height);
    let at = |x: f64, y: f64| (x * width, (1.0 - y) * height);
    let mut text = |x: f64, y: f64, text: &str, style: &TextStyle| {
        let (x, y) = at(x, y);
        c.text(x, y, text, style);
    };
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    text(0.16, 0.95, cms, &TextStyle::new(16.0));
    if let Some(lumi) = opts.lumi.as_deref() {
        let style = TextStyle::new(14.0).align(HAlign::Right, VAlign::Baseline);
        text(0.80, 0.95, lumi, &style);
    }
    let mut y = 0.36;
    for line in process {
        text(0.18, y, line, &TextStyle::new(12.5).halo(2.5));
        y -= 0.06;
    }
    let sigma = Stroke::dotted("#cc00cc", 1.5);
    let expected = [
        (0.0, Stroke::solid("magenta", 2.5)),
        (0.012, sigma.clone()),
        (-0.012, sigma),
    ];
    let observation = [(0.0, Stroke::solid("black", 2.5))];
    let style = TextStyle::new(12.5)
        .align(HAlign::Left, VAlign::Center)
        .halo(2.5);
    let mut entry = |y: f64, lines: &[(f64, Stroke)], label: &str| {
        for (offset, stroke) in lines {
            let y = y + offset;
            c.line(at(0.18, y), at(0.18 + 0.04, y), stroke);
        }
        let (x, y) = at(0.18 + 0.05, y);
        c.text(x, y, label, &style);
    };
    entry(0.24, &expected, r"expected $\pm$ 1 $\sigma$");
    if observed {
        entry(0.24 - 0.05, &observation, "observed");
    }
}

/// The name of the region where the LSP would be massless or lighter (dM >= mP), along its border.
fn draw_massless_line(c: &mut Canvas, ax: &Axes) {
    let (from, to) = (ax.x.lo.max(ax.y.lo), ax.x.hi.min(ax.y.hi));
    if to <= from {
        return;
    }
    let ((x0, y0), (x1, y1)) = (ax.p(from, from), ax.p(to, to));
    let angle = (-(y1 - y0)).atan2(x1 - x0).to_degrees();
    let mass = from + 0.35 * (to - from);
    let (x, y) = ax.p(mass - 4.0, mass + 4.0);
    let style = TextStyle::new(11.0)
        .color("gray")
        .align(HAlign::Center, VAlign::Bottom)
        .rotate(angle);
    c.text(x, y, r"$m_{\tilde{\chi}^{0}_{1}} < 0$", &style);
}

/// Where a limit goes on the 1D plot: `(x, parent mass for the cross-section, whether x is a mass difference)`.
///
/// The Δm = mP - mLSP of two masses, masses in hundredths and packed keys (mP x 10000 + mLSP, from 100000 on) are
/// read so only for a SUSY preset (`VAL-14`); otherwise a number in a name is the mass itself.
fn parse_band_point_with_mode(name: &str, susy_preset: bool) -> Result<(f64, f64, bool), String> {
    if let Some((first, _)) = last_two_numbers(name) {
        if susy_preset {
            let (parent, lsp) = masses(name)?;
            return Ok((parent - lsp, parent, true));
        }
        return Ok((first, first, false));
    }
    let packed = |v: &f64| *v >= 100_000.0 && v.fract().abs() < 1e-9;
    if susy_preset && parse_mass_token(name).is_some_and(|v| packed(&v)) {
        let (parent, lsp) = masses(name)?;
        return Ok((parent - lsp, parent, true));
    }
    let last = name.rsplit_once('_').map_or(name, |(_, last)| last);
    let digits = last.trim_start_matches(|c: char| c.is_ascii_alphabetic());
    parse_mass_token(last)
        .or_else(|| parse_mass_token(digits))
        .map(|mass| (mass, mass, false))
        .ok_or_else(|| format!("{name}: no mass in the name"))
}

/// Whether the names hold two numbers of which only the second varies (`SMS_30000_29000`, `SMS_30000_22000`).
fn only_second_number_varies(limits: &[LimitPoint]) -> bool {
    let pairs: Vec<(f64, f64)> = limits
        .iter()
        .filter(|(_, values)| !values.contains_key("x") && !values.contains_key("mass"))
        .filter_map(|(name, _)| last_two_numbers(name))
        .collect();
    let Some(&(first, second)) = pairs.first() else {
        return false;
    };
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1.0);
    pairs.iter().all(|p| same(p.0, first)) && pairs.iter().any(|p| !same(p.1, second))
}

/// A mass point of the 1D plot.
struct BandPoint<'a> {
    name: &'a str,
    x: f64,
    /// The mass that the cross-section is taken at.
    parent: f64,
    /// Whether `x` is the difference of two masses.
    is_difference: bool,
    values: &'a HashMap<String, f64>,
}

/// Where every limit goes, by its explicit `"x"` and `"mass"` or else by its name (`VAL-14`), in the order of x.
fn resolve_band_points<'a>(
    limits: &'a [LimitPoint],
    process: &str,
) -> Result<Vec<BandPoint<'a>>, String> {
    let susy = !spec(process).generic;
    let second = !susy && only_second_number_varies(limits);
    let place = |name: &str, values: &HashMap<String, f64>| {
        let mass = finite(values, "mass");
        if let Some(x) = finite(values, "x").or(mass) {
            return Ok((x, mass.unwrap_or(x), false));
        }
        match last_two_numbers(name).filter(|_| second) {
            Some((first, second)) => Ok((second, first, false)),
            None => parse_band_point_with_mode(name, susy),
        }
    };
    let mut points = Vec::with_capacity(limits.len());
    for (name, values) in limits {
        let (x, parent, is_difference) = place(name, values)?;
        points.push(BandPoint {
            name,
            x,
            parent,
            is_difference,
            values,
        });
    }
    points.sort_by(|a, b| a.x.total_cmp(&b.x));
    Ok(points)
}

fn limit_bands_xlabel(all_two_mass: bool, process: Option<&str>) -> String {
    match (all_two_mass, process) {
        (true, Some(susy @ ("TChiWZ" | "TSlepSlep"))) => spec(susy).y.to_string(),
        (false, Some(susy @ ("TChiWZ" | "TSlepSlep"))) => spec(susy).x.to_string(),
        (true, _) => r"$\Delta m$ [GeV]".to_string(),
        (false, Some("generic") | None) => "Mass [GeV]".to_string(),
        (false, Some(other)) => format!("{other} mass [GeV]"),
    }
}

/// The 1D limit plot: expected limit with its 68% (green) and 95% (yellow) bands and the observed,
/// against mass (for single-mass/generic keys) or dM (for SUSY two-mass presets), in r or (with `xsec`) in fb,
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
    let opts = LimitPlotOptions {
        process: process.unwrap_or("generic").to_string(),
        lumi: lumi.map(str::to_string),
        ..LimitPlotOptions::default()
    };
    limit_bands_with_options(limits, out, xsec, &opts)
}

/// Like [`limit_bands_with_process`], configured via [`LimitPlotOptions`] (supports custom
/// `cms_label`, explicit JSON `x`/`mass` fields, and segmented contiguous finite positive bands;
/// `VAL-12`, `VAL-13`, `VAL-14`).
pub fn limit_bands_with_options(
    limits: &[LimitPoint],
    out: &Path,
    xsec: Option<&XsecTable>,
    opts: &LimitPlotOptions,
) -> Result<(), String> {
    let points = resolve_band_points(limits, &opts.process)?;
    let scale: Vec<f64> = points
        .iter()
        .map(|p| xsec.map_or(1.0, |table| table.at(p.parent)))
        .collect();
    let curve = |key: &str| -> Vec<f64> {
        let limit = |p: &BandPoint| p.values.get(key).copied().unwrap_or(f64::NAN);
        points
            .iter()
            .zip(&scale)
            .map(|(p, s)| limit(p) * s)
            .collect()
    };
    let curves = KEYS.map(curve);
    // r = 1 is drawn, so it is inside the range
    let exclusion = xsec.is_none().then_some(1.0);
    let drawn = curves.iter().flatten().copied().filter(|v| is_drawn(*v));
    let (y_min, y_max) = min_max(drawn.chain(exclusion));
    if points.is_empty() || y_min > y_max {
        return Err("no limits to plot".into());
    }
    let x_scale = match opts.x_range {
        Some((a, b)) => Scale::linear(a, b),
        None => {
            let (x_min, x_max) = min_max(points.iter().map(|p| p.x));
            Scale::auto(x_min, x_max, false)
        }
    };
    let y_scale = match opts.y_range {
        Some((a, b)) if a > 0.0 && b > a => Scale::log(a, b),
        _ => Scale::auto(y_min, y_max, true),
    };

    let mut c = Canvas::new(7.0, 6.0);
    let ax = Axes::at(&c, [0.15, 0.13, 0.80, 0.79], x_scale, y_scale);
    ax.clip(&mut c);
    let [down2, down1, median, up1, up2, observed] = &curves;
    let mut entries = Vec::new();
    for (sigmas, low, high, fill) in [(2, down2, up2, "#ffcc00"), (1, down1, up1, "#00cc00")] {
        if draw_band(&mut c, &ax, &points, sigmas, [low, high], fill) {
            let label = format!(r"expected $\pm$ {sigmas} $\sigma$");
            entries.push((Swatch::patch(fill, 12.0), label));
        }
    }
    let dashes = Stroke::dashes("black", 2.0);
    if draw_curve(&mut c, &ax, &points, median, &dashes, false) {
        entries.push((Swatch::Line(dashes), "median expected".into()));
    }
    let solid = Stroke::solid("black", 2.0);
    if opts.observed && draw_curve(&mut c, &ax, &points, observed, &solid, true) {
        entries.push((Swatch::MarkedLine(solid), "observed".into()));
    }
    if let Some(r) = exclusion {
        ax.horizontal(&mut c, r, &Stroke::solid("red", 1.5));
    }
    c.end_clip();

    let all_differences = points.iter().all(|p| p.is_difference);
    let default_title = limit_bands_xlabel(all_differences, Some(&opts.process));
    let titles = [
        opts.xlabel.as_deref().unwrap_or(&default_title),
        opts.ylabel.as_deref().unwrap_or(limit_title(xsec)),
    ];
    Ticks::new(&ax, 13.0).finish(&mut c, &ax, titles, 16.0);
    let legend = Legend::matplotlib(12.0);
    let em = pt(12.0);
    let left = ax.right() - 0.9 * em - legend.width(&entries);
    legend.draw(&mut c, left, ax.top + 1.4 * em, &entries);
    let y = 0.06 * c.height;
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    c.text(0.15 * c.width, y, cms, &TextStyle::new(15.0));
    if let Some(lumi) = opts.lumi.as_deref() {
        let style = TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline);
        c.text(0.95 * c.width, y, lumi, &style);
    }
    c.save(out)
}

/// Whether a limit has a place on the logarithmic axis.
fn is_drawn(limit: f64) -> bool {
    limit.is_finite() && limit > 0.0
}

/// The runs of consecutive indices below `n` for which `included` holds.
fn runs(n: usize, included: impl Fn(usize) -> bool) -> Vec<Range<usize>> {
    let mut runs: Vec<Range<usize>> = Vec::new();
    for i in (0..n).filter(|&i| included(i)) {
        match runs.last_mut() {
            Some(run) if run.end == i => run.end = i + 1,
            _ => runs.push(i..i + 1),
        }
    }
    runs
}

/// The band between two curves, interrupted at the points that lack one of them (`VAL-12`). Whether any of it was
/// drawn.
fn draw_band(
    c: &mut Canvas,
    ax: &Axes,
    points: &[BandPoint],
    sigmas: u8,
    [low, high]: [&[f64]; 2],
    fill: &str,
) -> bool {
    let has_both = |i: usize| is_drawn(low[i]) && is_drawn(high[i]);
    let skipped: Vec<&str> = (0..points.len())
        .filter(|&i| !has_both(i))
        .map(|i| points[i].name)
        .collect();
    if !skipped.is_empty() {
        eprintln!(
            "warning: limit_bands skipped {} mass point(s) with missing or non-positive exp±{sigmas} values: {}",
            skipped.len(),
            skipped.join(", ")
        );
    }
    let runs = runs(points.len(), has_both);
    for run in &runs {
        let along = |curve: &[f64]| -> Vec<(f64, f64)> {
            run.clone().map(|i| ax.p(points[i].x, curve[i])).collect()
        };
        let (mut outline, upper) = (along(low), along(high));
        if run.len() == 1 {
            c.line(outline[0], upper[0], &Stroke::solid(fill, 4.0));
        } else {
            outline.extend(upper.iter().rev());
            c.polygon(&outline, fill, 1.0, None);
        }
    }
    !runs.is_empty()
}

/// A curve, interrupted at the points that lack it. Whether it has any point.
fn draw_curve(
    c: &mut Canvas,
    ax: &Axes,
    points: &[BandPoint],
    curve: &[f64],
    stroke: &Stroke,
    markers: bool,
) -> bool {
    let runs = runs(points.len(), |i| is_drawn(curve[i]));
    for run in &runs {
        let line: Vec<(f64, f64)> = run.clone().map(|i| ax.p(points[i].x, curve[i])).collect();
        c.polyline(&line, stroke);
        for &(x, y) in line.iter().filter(|_| markers) {
            c.marker(x, y, 6.0, &stroke.color);
        }
    }
    !runs.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_point_parsing_and_xlabels_support_single_and_two_mass_keys() {
        // Generic mode: single-mass and non-SUSY two-number keys do NOT subtract Δm or unpack >= 100000 (`VAL-14`).
        assert_eq!(
            parse_band_point_with_mode("125", false).unwrap(),
            (125.0, 125.0, false)
        );
        assert_eq!(
            parse_band_point_with_mode("ggH_125", false).unwrap(),
            (125.0, 125.0, false)
        );
        assert_eq!(
            parse_band_point_with_mode("mH125", false).unwrap(),
            (125.0, 125.0, false)
        );
        assert_eq!(
            parse_band_point_with_mode("Zprime_1500p5", false).unwrap(),
            (1500.5, 1500.5, false)
        );
        assert_eq!(
            parse_band_point_with_mode("X_260_125", false).unwrap(),
            (260.0, 260.0, false)
        );
        assert_eq!(
            parse_band_point_with_mode("2000190", false).unwrap(),
            (2000190.0, 2000190.0, false)
        );

        // SUSY preset mode: Δm = mP - mLSP and packed mP*10000 + mLSP unpacking enabled.
        assert_eq!(
            parse_band_point_with_mode("TChiWZ_200_190", true).unwrap(),
            (10.0, 200.0, true)
        );
        assert_eq!(
            parse_band_point_with_mode("2000190", true).unwrap(),
            (10.0, 200.0, true)
        );

        assert_eq!(limit_bands_xlabel(false, None), "Mass [GeV]");
        assert_eq!(limit_bands_xlabel(false, Some("generic")), "Mass [GeV]");
        assert_eq!(limit_bands_xlabel(false, Some("ggH")), "ggH mass [GeV]");
        assert_eq!(limit_bands_xlabel(true, None), r"$\Delta m$ [GeV]");
        assert_eq!(limit_bands_xlabel(true, Some("TChiWZ")), spec("TChiWZ").y);
        assert_eq!(
            limit_bands_xlabel(true, Some("TSlepSlep")),
            spec("TSlepSlep").y
        );
    }
}
