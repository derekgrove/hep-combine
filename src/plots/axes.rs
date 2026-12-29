//! Axes in matplotlib's manner: a data-to-pixel map, the frame, ticks placed as `MaxNLocator` (linear) and
//! `LogLocator` (log) place them, labelled as `ScalarFormatter` and `LogFormatterSciNotation` label them, grids and
//! axis labels.

use super::canvas::{measure, pt, Bounds, Canvas, HAlign, Stroke, TextStyle, VAlign};

/// One axis' range and scale.
#[derive(Debug, Clone, Copy)]
pub struct Scale {
    /// The value at the left (bottom).
    pub lo: f64,
    /// The value at the right (top).
    pub hi: f64,
    /// Logarithmic.
    pub log: bool,
}

impl Scale {
    /// A linear range.
    pub fn linear(lo: f64, hi: f64) -> Self {
        Scale { lo, hi, log: false }
    }

    /// A logarithmic range.
    pub fn log(lo: f64, hi: f64) -> Self {
        Scale { lo, hi, log: true }
    }

    /// Where `v` falls, 0 at `lo` and 1 at `hi`.
    pub fn frac(&self, v: f64) -> f64 {
        if self.log {
            (v.log10() - self.lo.log10()) / (self.hi.log10() - self.lo.log10())
        } else {
            (v - self.lo) / (self.hi - self.lo)
        }
    }

    /// A data range with matplotlib's 5% margins (in log space for a log scale), from the smallest and largest value.
    pub fn auto(lo: f64, hi: f64, log: bool) -> Self {
        if log {
            let (a, b) = (lo.log10(), hi.log10());
            let m = if b > a { 0.05 * (b - a) } else { 0.5 };
            Scale::log(10f64.powf(a - m), 10f64.powf(b + m))
        } else {
            let m = if hi > lo { 0.05 * (hi - lo) } else { 0.5 };
            Scale::linear(lo - m, hi + m)
        }
    }
}

/// A plotting area: its pixel rectangle and its two scales.
#[derive(Debug, Clone, Copy)]
pub struct Axes {
    /// Left edge, pixels.
    pub left: f64,
    /// Top edge, pixels.
    pub top: f64,
    /// Width, pixels.
    pub width: f64,
    /// Height, pixels.
    pub height: f64,
    /// The horizontal scale.
    pub x: Scale,
    /// The vertical scale.
    pub y: Scale,
}

impl Axes {
    /// Axes at figure fractions [left, bottom, width, height] (matplotlib's `add_axes`).
    pub fn at(canvas: &Canvas, rect: [f64; 4], x: Scale, y: Scale) -> Self {
        Axes {
            left: rect[0] * canvas.width,
            top: (1.0 - rect[1] - rect[3]) * canvas.height,
            width: rect[2] * canvas.width,
            height: rect[3] * canvas.height,
            x,
            y,
        }
    }

    /// The pixel column of data `x`.
    pub fn px(&self, x: f64) -> f64 {
        self.left + self.x.frac(x) * self.width
    }

    /// The pixel row of data `y`.
    pub fn py(&self, y: f64) -> f64 {
        self.top + (1.0 - self.y.frac(y)) * self.height
    }

    /// The pixel point of data (x, y).
    pub fn p(&self, x: f64, y: f64) -> (f64, f64) {
        (self.px(x), self.py(y))
    }

    /// The bottom edge, pixels.
    pub fn bottom(&self) -> f64 {
        self.top + self.height
    }

    /// The right edge, pixels.
    pub fn right(&self) -> f64 {
        self.left + self.width
    }

    /// A line across the axes at data `y`.
    pub fn horizontal(&self, canvas: &mut Canvas, y: f64, stroke: &Stroke) {
        let y = self.py(y);
        canvas.line((self.left, y), (self.right(), y), stroke);
    }

    /// A line up the axes at data `x`.
    pub fn vertical(&self, canvas: &mut Canvas, x: f64, stroke: &Stroke) {
        let x = self.px(x);
        canvas.line((x, self.top), (x, self.bottom()), stroke);
    }

    /// Clip drawing to these axes until `canvas.end_clip()`.
    pub fn clip(&self, canvas: &mut Canvas) {
        canvas.begin_clip(self.left, self.top, self.width, self.height);
    }

    /// The four spines.
    pub fn frame(&self, canvas: &mut Canvas) {
        let spine = Stroke::solid("black", 0.8);
        canvas.outline(self.left, self.top, self.width, self.height, &spine);
    }
}

/// matplotlib's `scale_range` and `MaxNLocator._raw_ticks` (steps 1, 2, 2.5, 5, 10; no offset), for `nbins`.
pub fn linear_ticks(vmin: f64, vmax: f64, nbins: usize) -> Vec<f64> {
    let nbins = nbins.clamp(1, 9) as f64;
    let scale = 10f64.powf(((vmax - vmin) / nbins).log10().floor());
    let steps = [0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0];
    let raw_step = (vmax - vmin) / nbins;
    let mut istep = steps.len() - 1;
    for (i, s) in steps.iter().enumerate() {
        if s * scale >= raw_step {
            istep = i;
            break;
        }
    }
    let mut ticks = Vec::new();
    for i in (0..=istep).rev() {
        let step = steps[i] * scale;
        let best_vmin = (vmin / step).floor() * step;
        let edge = |x: f64, up: bool| {
            let (d, m) = ((x / step).floor(), x.rem_euclid(step));
            let close = |a: f64, b: f64| (a - b).abs() < 1e-10;
            if up {
                if close(m / step, 0.0) {
                    d
                } else {
                    d + 1.0
                }
            } else if close(m / step, 1.0) {
                d + 1.0
            } else {
                d
            }
        };
        let low = edge(vmin - best_vmin, false);
        let high = edge(vmax - best_vmin, true);
        ticks = (low as i64..=high as i64)
            .map(|k| k as f64 * step + best_vmin)
            .collect();
        let inside = ticks
            .iter()
            .filter(|&&t| t >= vmin - 1e-10 * step && t <= vmax + 1e-10 * step)
            .count();
        if inside >= 2 {
            break;
        }
    }
    ticks
}

/// Ticks for an axis of `length` pixels with labels of `size` points: matplotlib's `get_tick_space` (3 label sizes
/// per tick horizontally, 2 vertically).
pub fn auto_ticks(scale: &Scale, length: f64, size: f64, horizontal: bool) -> Vec<f64> {
    let per_tick = size * if horizontal { 3.0 } else { 2.0 };
    let nbins = ((length * 72.0 / super::canvas::DPI) / per_tick).floor() as usize;
    linear_ticks(scale.lo.min(scale.hi), scale.lo.max(scale.hi), nbins)
}

/// `ScalarFormatter`'s labels: as many decimals as the step needs, a true minus sign.
pub fn linear_labels(ticks: &[f64]) -> Vec<String> {
    let step = if ticks.len() > 1 {
        (ticks[1] - ticks[0]).abs()
    } else {
        1.0
    };
    let mut decimals = 0;
    while decimals < 10
        && ((step * 10f64.powi(decimals)).round() - step * 10f64.powi(decimals)).abs() > 1e-6
    {
        decimals += 1;
    }
    ticks
        .iter()
        .map(|t| {
            let t = if t.abs() < step * 1e-10 { 0.0 } else { *t };
            format!("{t:.*}", decimals as usize).replace('-', "−")
        })
        .collect()
}

/// `LogLocator` and `LogFormatterSciNotation`: major ticks at decades, minor ones at 2..9 times them; which are
/// labelled follows matplotlib's rule (only decades when the range holds more than one; otherwise 2, 3, 4, 6 too,
/// or every multiple within 0.4 decades). Returns (value, label or None, is major).
///
/// Returns an empty list if `lo <= 0.0`, `hi <= lo`, or either bound is non-finite (`VAL-23`).
pub fn log_ticks(lo: f64, hi: f64) -> Vec<(f64, Option<String>, bool)> {
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi <= lo {
        return Vec::new();
    }
    let (lmin, lmax) = (lo.log10(), hi.log10());
    if !lmin.is_finite() || !lmax.is_finite() {
        return Vec::new();
    }
    let numticks = lmax.floor() - lmin.next_down().floor();
    let numdec = (lmax - lmin).abs();
    let sublabels: &[u32] = if numticks > 1.0 {
        &[1]
    } else if numdec > 0.4 {
        &[1, 2, 3, 4, 6]
    } else {
        &[1, 2, 3, 4, 5, 6, 7, 8, 9]
    };
    // more than ~10 decades: label every n-th
    let stride = ((lmax.ceil() - lmin.floor()) / 10.0)
        .ceil()
        .clamp(1.0, 1000.0) as i32;
    let e_lo = (lmin.floor().clamp(-308.0, 308.0) as i32).saturating_sub(1);
    let e_hi = lmax.ceil().clamp(-308.0, 308.0) as i32;
    if e_lo > e_hi {
        return Vec::new();
    }
    let mut out = Vec::new();
    for e in e_lo..=e_hi {
        let base = 10f64.powi(e);
        if !base.is_finite() {
            continue;
        }
        for m in 1..=9u32 {
            let v = m as f64 * base;
            if !v.is_finite() || v < lo * (1.0 - 1e-12) || v > hi * (1.0 + 1e-12) {
                continue;
            }
            let major = m == 1;
            let label = if sublabels.contains(&m) && (!major || e.rem_euclid(stride) == 0) {
                Some(if m == 1 {
                    format!(
                        "$\\mathdefault{{10^{{{}}}}}$",
                        e.to_string().replace('-', "−")
                    )
                } else {
                    format!(
                        "$\\mathdefault{{{m}\\times10^{{{}}}}}$",
                        e.to_string().replace('-', "−")
                    )
                })
            } else {
                None
            };
            out.push((v, label, major));
        }
    }
    out
}

/// How an axis' ticks look.
#[derive(Debug, Clone)]
pub struct TickStyle {
    /// Label size, points.
    pub size: f64,
    /// Label size of minor ticks (matplotlib's `tick_params` leaves them at 10 points).
    pub minor_size: f64,
    /// Ticks point into the axes (else out).
    pub inward: bool,
    /// Ticks on the opposite side too.
    pub mirror: bool,
    /// Labels shown.
    pub labels: bool,
    /// Label rotation (degrees).
    pub rotation: f64,
}

impl TickStyle {
    /// matplotlib's defaults: 10-point labels, ticks out, one side.
    pub fn new(size: f64) -> Self {
        TickStyle {
            size,
            minor_size: 10.0,
            inward: false,
            mirror: false,
            labels: true,
            rotation: 0.0,
        }
    }
}

/// Which side of the axes an axis is drawn on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Side {
    /// x axis at the bottom.
    Bottom,
    /// y axis on the left.
    Left,
    /// y axis on the right (colour bars).
    Right,
}

/// Draw ticks (value, label, major) on one side; returns how far the labels reach out from the spine (pixels).
pub fn draw_ticks(
    canvas: &mut Canvas,
    ax: &Axes,
    side: Side,
    ticks: &[(f64, Option<String>, bool)],
    style: &TickStyle,
) -> f64 {
    let horizontal = side == Side::Bottom;
    let scale = if horizontal { ax.x } else { ax.y };
    let (lo, hi) = (scale.lo.min(scale.hi), scale.lo.max(scale.hi));
    let mut reach: f64 = 0.0;
    for (v, label, major) in ticks {
        if *v < lo - 1e-9 * (hi - lo).abs() || *v > hi + 1e-9 * (hi - lo).abs() {
            continue;
        }
        let (len, width) = if *major { (3.5, 0.8) } else { (2.0, 0.6) };
        let s = Stroke::solid("black", width);
        let l = pt(len);
        let dir = if style.inward { -1.0 } else { 1.0 };
        match side {
            Side::Bottom => {
                let x = ax.px(*v);
                canvas.line((x, ax.bottom()), (x, ax.bottom() + dir * l), &s);
                if style.mirror {
                    canvas.line((x, ax.top), (x, ax.top - dir * l), &s);
                }
            }
            Side::Left => {
                let y = ax.py(*v);
                canvas.line((ax.left, y), (ax.left - dir * l, y), &s);
                if style.mirror {
                    canvas.line((ax.right(), y), (ax.right() + dir * l, y), &s);
                }
            }
            Side::Right => {
                let y = ax.py(*v);
                canvas.line((ax.right(), y), (ax.right() + dir * l, y), &s);
            }
        }
        let Some(label) = label.as_ref().filter(|_| style.labels) else {
            continue;
        };
        // matplotlib's pad: 3.5 points beyond the tick (ticks out) or the spine (ticks in)
        let gap = pt(3.5) + if style.inward { 0.0 } else { l };
        let size = if *major { style.size } else { style.minor_size };
        let b = match side {
            Side::Bottom => {
                let (ha, va) = if style.rotation != 0.0 {
                    (HAlign::Right, VAlign::Center)
                } else {
                    (HAlign::Center, VAlign::Top)
                };
                let t = TextStyle::new(size).align(ha, va).rotate(style.rotation);
                canvas.text(ax.px(*v), ax.bottom() + gap, label, &t)
            }
            Side::Left => {
                let t = TextStyle::new(size).align(HAlign::Right, VAlign::Center);
                canvas.text(ax.left - gap, ax.py(*v), label, &t)
            }
            Side::Right => {
                let t = TextStyle::new(size).align(HAlign::Left, VAlign::Center);
                canvas.text(ax.right() + gap, ax.py(*v), label, &t)
            }
        };
        reach = reach.max(match side {
            Side::Bottom => b.3 - ax.bottom(),
            Side::Left => ax.left - b.0,
            Side::Right => b.2 - ax.right(),
        });
    }
    reach
}

/// Linear ticks as `draw_ticks` takes them, labelled.
pub fn labelled(ticks: &[f64]) -> Vec<(f64, Option<String>, bool)> {
    let labels = linear_labels(ticks);
    ticks
        .iter()
        .zip(labels)
        .map(|(t, l)| (*t, Some(l), true))
        .collect()
}

/// One major tick per name, at 0, 1, 2, ...
pub fn name_ticks(names: &[String]) -> Vec<(f64, Option<String>, bool)> {
    let names = names.iter().enumerate();
    names
        .map(|(i, name)| (i as f64, Some(name.clone()), true))
        .collect()
}

/// matplotlib's tick look of these plots: ticks in, on all four sides, 13-point labels.
pub fn cms_ticks() -> TickStyle {
    TickStyle {
        inward: true,
        mirror: true,
        ..TickStyle::new(13.0)
    }
}

/// The ticks of both axes. A logarithmic y axis has none here: it has no grid, and `finish` places its ticks.
pub struct Ticks {
    /// On the x axis.
    pub x: Vec<f64>,
    /// On the y axis.
    pub y: Vec<f64>,
}

impl Ticks {
    /// The ticks of `ax` for labels of `size` points.
    pub fn new(ax: &Axes, size: f64) -> Self {
        let y = if ax.y.log {
            Vec::new()
        } else {
            auto_ticks(&ax.y, ax.height, size, false)
        };
        Ticks {
            x: auto_ticks(&ax.x, ax.width, size, true),
            y,
        }
    }

    /// Grid lines at the ticks, unless the y axis is logarithmic.
    pub fn grid(&self, canvas: &mut Canvas, ax: &Axes, stroke: &Stroke) {
        if ax.y.log {
            return;
        }
        for &x in &self.x {
            if x >= ax.x.lo.min(ax.x.hi) && x <= ax.x.lo.max(ax.x.hi) {
                canvas.line((ax.px(x), ax.top), (ax.px(x), ax.bottom()), stroke);
            }
        }
        for &y in &self.y {
            if y >= ax.y.lo.min(ax.y.hi) && y <= ax.y.lo.max(ax.y.hi) {
                ax.horizontal(canvas, y, stroke);
            }
        }
    }

    /// The labelled ticks of the y axis.
    pub fn labelled_y(&self, ax: &Axes) -> Vec<(f64, Option<String>, bool)> {
        if ax.y.log {
            log_ticks(ax.y.lo, ax.y.hi)
        } else {
            labelled(&self.y)
        }
    }

    /// The frame, the ticks and the axis titles (of `size` points).
    pub fn finish(&self, canvas: &mut Canvas, ax: &Axes, titles: [&str; 2], size: f64) {
        ax.frame(canvas);
        let style = cms_ticks();
        let below = draw_ticks(canvas, ax, Side::Bottom, &labelled(&self.x), &style);
        let left = draw_ticks(canvas, ax, Side::Left, &self.labelled_y(ax), &style);
        xlabel(canvas, ax, titles[0], size, below);
        ylabel(canvas, ax, titles[1], size, left, false);
    }
}

/// The CMS label (none if empty) above the left end of `ax`, the luminosity above the right one. Returns their bounds.
pub fn header(
    canvas: &mut Canvas,
    ax: &Axes,
    cms: &str,
    lumi: Option<&str>,
) -> [Option<Bounds>; 2] {
    let y = ax.top - pt(7.0);
    let right = TextStyle::new(13.0).align(HAlign::Right, VAlign::Baseline);
    [
        (!cms.is_empty()).then(|| canvas.text(ax.left, y, cms, &TextStyle::new(15.0))),
        lumi.map(|lumi| canvas.text(ax.right(), y, lumi, &right)),
    ]
}

/// `n` points from `lo` to `hi`, both included (their middle if `n` is 1).
pub fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![0.5 * (lo + hi)];
    }
    let mut points: Vec<f64> = (0..n)
        .map(|i| lo + (hi - lo) * (i as f64 / (n - 1) as f64))
        .collect();
    points[n - 1] = hi;
    points
}

/// The x-axis label, 4 points below the tick labels (which reach `reach` pixels below the spine).
pub fn xlabel(canvas: &mut Canvas, ax: &Axes, text: &str, size: f64, reach: f64) {
    let t = TextStyle::new(size).align(HAlign::Center, VAlign::Top);
    canvas.text(
        ax.left + ax.width / 2.0,
        ax.bottom() + reach + pt(4.0),
        text,
        &t,
    );
}

/// The y-axis label, rotated, 4 points left of the tick labels (or right of them on the right side).
pub fn ylabel(canvas: &mut Canvas, ax: &Axes, text: &str, size: f64, reach: f64, right: bool) {
    let y = ax.top + ax.height / 2.0;
    if right {
        let t = TextStyle::new(size)
            .align(HAlign::Center, VAlign::Top)
            .rotate(90.0);
        canvas.text(ax.right() + reach + pt(4.0), y, text, &t);
    } else {
        let t = TextStyle::new(size)
            .align(HAlign::Center, VAlign::Bottom)
            .rotate(90.0);
        canvas.text(ax.left - reach - pt(4.0), y, text, &t);
    }
}

/// The widest of `labels` at `size` points, in pixels.
pub fn widest(labels: &[String], size: f64) -> f64 {
    labels
        .iter()
        .map(|l| measure(l, size).0)
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_ticks_handles_invalid_bounds_without_hang() {
        assert!(log_ticks(0.0, 10.0).is_empty());
        assert!(log_ticks(-1.0, 10.0).is_empty());
        assert!(log_ticks(10.0, 10.0).is_empty());
        assert!(log_ticks(10.0, 1.0).is_empty());
        assert!(log_ticks(f64::NAN, 10.0).is_empty());
        assert!(log_ticks(1.0, f64::NAN).is_empty());
        assert!(log_ticks(1.0, f64::INFINITY).is_empty());
        assert!(log_ticks(f64::NEG_INFINITY, 10.0).is_empty());
        let ok = log_ticks(1e-2, 1e2);
        assert!(!ok.is_empty());
        assert!(ok.iter().all(|(v, _, _)| v.is_finite() && *v > 0.0));
    }
}
