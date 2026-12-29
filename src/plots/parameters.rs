//! Pulls and impacts: a row per parameter.

use std::path::Path;

use super::axes::{
    auto_ticks, draw_ticks, labelled, name_ticks, widest, xlabel, Axes, Scale, Side, TickStyle,
};
use super::canvas::{measure, min_max, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use crate::diagnostics::Diagnostics;
use crate::impacts::Impacts;
use crate::pyfmt::g;

/// matplotlib's `tight_layout` padding: 1.08 font sizes (10 points), in pixels.
fn tight_pad() -> f64 {
    pt(1.08 * 10.0)
}

/// The space around the axes for the rows' names, the tick labels and the title of the x axis.
struct Margins {
    left: f64,
    right: f64,
    bottom: f64,
}

impl Margins {
    fn new(names: &[String], title: &str) -> Self {
        let ticks = pt(7.0);
        let height = |text: &str, size: f64| {
            let (_, ascent, descent) = measure(text, size);
            ascent + descent
        };
        Margins {
            left: tight_pad() + widest(names, 8.0) + ticks,
            right: tight_pad() + pt(5.0),
            bottom: tight_pad() + height(title, 13.0) + pt(4.0) + height("0", 10.0) + ticks,
        }
    }
}

/// The frame and the ticks of the x axis. Returns how far they reach.
fn frame_with_x_ticks(c: &mut Canvas, ax: &Axes) -> f64 {
    ax.frame(c);
    let ticks = labelled(&auto_ticks(&ax.x, ax.width, 10.0, true));
    draw_ticks(c, ax, Side::Bottom, &ticks, &TickStyle::new(10.0))
}

/// The value and error bar of row `i`.
fn draw_row(c: &mut Canvas, ax: &Axes, i: usize, value: f64, [down, up]: [f64; 2]) {
    let y = ax.py(i as f64);
    let bar = Stroke::solid("black", 1.5);
    c.line((ax.px(value - down), y), (ax.px(value + up), y), &bar);
    c.marker(ax.px(value), y, 4.0, "black");
}

/// Every constrained nuisance's post-fit value and error from fit `which` ("fit_b" or "fit_s"), on green (1 sigma)
/// and yellow (2 sigma) bands, written to `out`.
pub fn pulls_plot(diag: &Diagnostics, out: &Path, which: &str) -> Result<(), String> {
    let pulls = pulls(diag, which)?;
    let names: Vec<String> = pulls.iter().map(|p| p.0.clone()).collect();
    let title = r"post-fit $\theta$ ($\pm\sigma$)";
    let mut c = Canvas::new(7.0, 0.25 * pulls.len().max(1) as f64 + 1.5);
    let margins = Margins::new(&names, title);
    let (_, ascent, descent) = measure(which, 11.0);
    let top = tight_pad() + ascent + descent + pt(6.0);
    let ends = pulls.iter().flat_map(|(_, v, e)| [v - e, v + e]);
    let (lo, hi) = min_max(ends.filter(|v| v.is_finite()).chain([-2.0, 2.0]));
    let ax = Axes {
        left: margins.left,
        top,
        width: c.width - margins.left - margins.right,
        height: c.height - top - margins.bottom,
        x: Scale::auto(lo, hi, false),
        y: Scale::auto(0.0, pulls.len().saturating_sub(1) as f64, false),
    };
    ax.clip(&mut c);
    for (from, to, color) in [
        (-1.0, 1.0, "#00cc00"),
        (-2.0, -1.0, "#ffcc00"),
        (1.0, 2.0, "#ffcc00"),
    ] {
        let (left, right) = (ax.px(from), ax.px(to));
        c.rect(left, ax.top, right - left, ax.height, color, 0.3, false);
    }
    for (i, (_, value, error)) in pulls.iter().enumerate() {
        draw_row(&mut c, &ax, i, *value, [*error, *error]);
    }
    c.end_clip();
    let below = frame_with_x_ticks(&mut c, &ax);
    let rows = name_ticks(&names);
    draw_ticks(&mut c, &ax, Side::Left, &rows, &TickStyle::new(8.0));
    xlabel(&mut c, &ax, title, 13.0, below);
    let style = TextStyle::new(11.0).align(HAlign::Right, VAlign::Baseline);
    c.text(ax.right(), ax.top - pt(6.0), which, &style);
    c.save(out)
}

/// The name, value and error of every nuisance of fit `which`, in units of its constraint. Without a list of
/// constraints, every parameter but the POIs as fitted.
fn pulls(diag: &Diagnostics, which: &str) -> Result<Vec<(String, f64, f64)>, String> {
    let entry = match which {
        "fit_s" => diag.fit_s.as_ref().ok_or("no fit_s in these diagnostics")?,
        _ => &diag.fit_b,
    };
    let fit = &entry.result;
    let fitted = (0..fit.names.len()).map(|i| (&fit.names[i], fit.values[i], fit.errors[i]));
    if diag.gaussian_nuisances.is_empty() {
        // the POIs are what only the signal fit floats (`VAL-13`)
        let background = &diag.fit_b.result.names;
        let signal = diag.fit_s.iter().flat_map(|f| &f.result.names);
        let mut pois: Vec<&str> = signal
            .filter(|name| !background.contains(name))
            .map(String::as_str)
            .collect();
        if pois.is_empty() {
            pois.push("r");
        }
        return Ok(fitted
            .filter(|(name, _, _)| !pois.contains(&name.as_str()))
            .map(|(name, value, error)| (name.clone(), value, error))
            .collect());
    }
    let constraints = &diag.gaussian_nuisances;
    let pull = |(name, value, error): (&String, f64, f64)| {
        let (_, mean, sigma) = constraints.iter().find(|(n, _, _)| n == name)?;
        let sigma = if sigma.is_finite() && *sigma > 0.0 {
            *sigma
        } else {
            1.0
        };
        Some((name.clone(), (value - mean) / sigma, error / sigma))
    };
    Ok(fitted.filter_map(pull).collect())
}

/// Pulls (left) and impacts on r (right) of the `top` highest-impact parameters, as `plotImpacts.py` lays them out,
/// written to `out`.
pub fn impacts_plot(imp: &Impacts, out: &Path, top: usize) -> Result<(), String> {
    let poi = &imp.poi;
    let params: Vec<_> = imp.params.iter().take(top).rev().collect();
    let [r_lo, r_hat, r_hi] = imp.poi_fit;
    let names: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
    // the pull and its lower and upper error
    let pulls: Vec<(f64, [f64; 2])> = params
        .iter()
        .map(|p| {
            let [lo, best, hi] = p.fit;
            let width = if p.constrained {
                (p.prefit[2] - p.prefit[0]) / 2.0
            } else {
                1.0
            };
            let errors = [(best - lo) / width, (hi - best) / width];
            ((best - p.prefit[1]) / width, errors)
        })
        .collect();
    let ends = pulls.iter().flat_map(|(x, [down, up])| [x - down, x + up]);
    let (mut pull_lo, mut pull_hi) = min_max(ends.filter(|v| v.is_finite()));
    if pull_lo > pull_hi {
        (pull_lo, pull_hi) = (-1.0, 1.0);
    }
    let shifts = params.iter().flat_map(|p| [p.r[0] - r_hat, p.r[2] - r_hat]);
    let (shift_lo, shift_hi) = min_max(shifts.chain([0.0]));

    let mut c = Canvas::new(11.0, 0.3 * params.len() as f64 + 2.0);
    let pull_title = r"$(\hat{\theta} - \theta_0) / \Delta\theta$";
    let title = format!(
        r"$\hat{{{poi}}}$ = {} $^{{+{}}}_{{-{}}}$",
        g(r_hat, 3),
        g(r_hi - r_hat, 2),
        g(r_hat - r_lo, 2)
    );
    let margins = Margins::new(&names, pull_title);
    let (_, ascent, descent) = measure(&title, 13.0);
    let top_margin = tight_pad() + ascent + descent + tight_pad();
    let gap = tight_pad() * 2.0;
    let width = (c.width - margins.left - margins.right - gap) / 2.0;
    let pull_axes = Axes {
        left: margins.left,
        top: top_margin,
        width,
        height: c.height - top_margin - margins.bottom,
        x: Scale::auto(pull_lo, pull_hi, false),
        y: Scale::auto(-0.35, params.len() as f64 - 1.0 + 0.35, false),
    };
    let shift_axes = Axes {
        left: margins.left + width + gap,
        x: Scale::auto(shift_lo, shift_hi, false),
        ..pull_axes
    };

    let gray = Stroke::solid("gray", 1.5);
    let dots = Stroke::dotted("gray", 1.5);
    pull_axes.clip(&mut c);
    for (x, stroke) in [(0.0, &gray), (-1.0, &dots), (1.0, &dots)] {
        pull_axes.vertical(&mut c, x, stroke);
    }
    for (i, &(pull, errors)) in pulls.iter().enumerate() {
        draw_row(&mut c, &pull_axes, i, pull, errors);
    }
    c.end_clip();
    shift_axes.clip(&mut c);
    for (i, p) in params.iter().enumerate() {
        draw_shifts(&mut c, &shift_axes, i, [p.r[2] - r_hat, p.r[0] - r_hat]);
    }
    shift_axes.vertical(&mut c, 0.0, &gray);
    c.end_clip();

    for (ax, title) in [
        (&pull_axes, pull_title),
        (&shift_axes, &format!(r"$\Delta\hat{{{poi}}}$")),
    ] {
        let below = frame_with_x_ticks(&mut c, ax);
        xlabel(&mut c, ax, title, 13.0, below);
    }
    let rows = name_ticks(&names);
    let style = TickStyle::new(8.0);
    draw_ticks(&mut c, &pull_axes, Side::Left, &rows, &style);
    let unnamed = TickStyle {
        labels: false,
        ..style
    };
    draw_ticks(&mut c, &shift_axes, Side::Left, &rows, &unnamed);
    let style = TextStyle::new(13.0).align(HAlign::Center, VAlign::Top);
    c.text(c.width / 2.0, 0.02 * c.height, &title, &style);
    c.save(out)
}

/// The bars of row `i`: the shifts of the POI for the parameter up (red) and down (blue). When both go to the same
/// side each takes half of the row, up above down, so that neither hides the other (`REV-UX-10.5`).
fn draw_shifts(c: &mut Canvas, ax: &Axes, i: usize, [up, down]: [f64; 2]) {
    let row = |offset: f64| ax.py(i as f64 + offset);
    let (top, middle, bottom) = (row(0.35), row(0.0), row(-0.35));
    let (above, below) = if up * down > 0.0 {
        ((top, middle), (middle, bottom))
    } else {
        ((top, bottom), (top, bottom))
    };
    for (shift, (top, bottom), color) in [(up, above, "#e0464b"), (down, below, "#4b7be0")] {
        let (left, right) = min_max([ax.px(0.0), ax.px(shift)]);
        c.rect(left, top, right - left, bottom - top, color, 1.0, false);
    }
}
