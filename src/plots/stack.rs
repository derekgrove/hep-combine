//! Pre- and post-fit stacks of the backgrounds, with the data and their ratio.

use std::path::{Path, PathBuf};

use super::axes::{
    draw_ticks, labelled, linear_ticks, log_ticks, name_ticks, ylabel, Axes, Scale, Side, TickStyle,
};
use super::canvas::{min_max, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::legend::{Legend, Swatch};
use super::CMS_TEXT;
use crate::datacard::matches;
use crate::diagnostics::{garwood, Diagnostics, Yields};

/// Configuration for [`stack_with_options`] (`VAL-13`).
#[derive(Debug, Clone, Default)]
pub struct StackPlotOptions {
    /// Optional CMS header override (`None` = `CMS Preliminary`, `Some("")` = omit header).
    pub cms_label: Option<String>,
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
/// as themselves); signal processes (`diag.signal_processes`) are left out.
/// Writes `<out>/<which>_<group>.<ext>` for each group with bins, and returns the paths.
pub fn stack(
    diag: &Diagnostics,
    out: &Path,
    which: &str,
    groups: &[Group],
    merge: &[Group],
    ext: &str,
) -> Result<Vec<PathBuf>, String> {
    stack_with_options(
        diag,
        out,
        which,
        groups,
        merge,
        ext,
        &StackPlotOptions::default(),
    )
}

/// Like [`stack`], with configurable [`StackPlotOptions`] (`VAL-13`).
pub fn stack_with_options(
    diag: &Diagnostics,
    out: &Path,
    which: &str,
    groups: &[Group],
    merge: &[Group],
    ext: &str,
    opts: &StackPlotOptions,
) -> Result<Vec<PathBuf>, String> {
    let yields = diag
        .yields_of(which)
        .ok_or_else(|| format!("no {which} in these diagnostics"))?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let all = [Group::new("all", vec!["*".into()])];
    let groups = if groups.is_empty() { &all[..] } else { groups };
    let fit = if which == "prefit" { "pre-fit" } else { which };
    let cms = opts.cms_label.as_deref().unwrap_or(CMS_TEXT);
    let mut written = Vec::new();
    for group in groups {
        let bins: Vec<usize> = (0..diag.bins.len())
            .filter(|&b| group.contains(&diag.bins[b]))
            .collect();
        if bins.is_empty() {
            continue;
        }
        let title = format!("{}: {fit}", group.name);
        let canvas = GroupYields::new(diag, yields, &bins, merge).plot(cms, &title);
        let path = out.join(format!("{which}_{}.{ext}", group.name));
        canvas.save(&path)?;
        written.push(path);
    }
    Ok(written)
}

/// What is drawn for the bins of a group.
struct GroupYields {
    bin_names: Vec<String>,
    /// The merged background processes and their yields in every bin, the smallest at the bottom.
    processes: Vec<(String, Vec<f64>)>,
    /// Total background and its uncertainty.
    totals: Vec<[f64; 2]>,
    data: Vec<DataPoint>,
}

/// Observed events with their lower and upper errors.
#[derive(Clone, Copy)]
struct DataPoint {
    value: f64,
    down: f64,
    up: f64,
}

impl GroupYields {
    fn new(diag: &Diagnostics, yields: &Yields, bins: &[usize], merge: &[Group]) -> Self {
        let mut processes: Vec<(String, Vec<f64>)> = Vec::new();
        for (j, &b) in bins.iter().enumerate() {
            for (process, [value, _]) in &yields.bins[b].processes {
                if diag.signal_processes.contains(process) {
                    continue;
                }
                let merged = merge.iter().find(|m| m.contains(process));
                let label = merged.map_or(process, |m| &m.name);
                let known = processes.iter().position(|(l, _)| l == label);
                let index = known.unwrap_or_else(|| {
                    processes.push((label.clone(), vec![0.0; bins.len()]));
                    processes.len() - 1
                });
                processes[index].1[j] += value;
            }
        }
        let sum = |v: &[f64]| v.iter().sum::<f64>();
        processes.sort_by(|a, b| sum(&a.1).total_cmp(&sum(&b.1)));
        let data = bins.iter().map(|&b| {
            let (down, up) = garwood(diag.data[b]);
            DataPoint {
                value: diag.data[b],
                down,
                up,
            }
        });
        GroupYields {
            bin_names: bins.iter().map(|&b| diag.bins[b].clone()).collect(),
            processes,
            totals: bins
                .iter()
                .map(|&b| yields.bins[b].total_background)
                .collect(),
            data: data.collect(),
        }
    }

    /// The bottom and top of every process in every bin.
    fn layers(&self) -> Vec<Vec<(f64, f64)>> {
        let mut heights = vec![0.0; self.data.len()];
        let mut layer = |yields: &Vec<f64>| {
            let on_top = heights.iter_mut().zip(yields).map(|(height, y)| {
                let bottom = *height;
                *height += y;
                (bottom, *height)
            });
            on_top.collect()
        };
        self.processes.iter().map(|(_, y)| layer(y)).collect()
    }

    fn plot(&self, cms: &str, title: &str) -> Canvas {
        let n = self.data.len() as f64;
        let mut c = Canvas::new((0.32 * n + 3.0).max(8.0), 7.0);
        let layers = self.layers();
        // the logarithmic range reaches down to the smallest yield of a process
        let yields = self.processes.iter().flat_map(|(_, y)| y).copied();
        let bands = self.totals.iter().flat_map(|[t, e]| [t - e, t + e]);
        let points = self
            .data
            .iter()
            .flat_map(|d| [d.value - d.down, d.value + d.up]);
        let heights = yields.chain(bands).chain(points);
        let (y_min, y_max) = min_max(heights.filter(|h| h.is_finite() && *h > 0.0));
        let x = Scale::linear(-0.5, n - 0.5);
        let y = Scale::auto(y_min, y_max, true);
        let ax = Axes::at(&c, [0.08, 0.36, 0.72, 0.56], x, y);
        let ratio = Axes::at(&c, [0.08, 0.12, 0.72, 0.22], x, Scale::linear(0.0, 2.0));

        ax.clip(&mut c);
        for (layer, color) in layers.iter().zip(TAB20.iter().cycle()) {
            for (j, &(y0, y1)) in layer.iter().enumerate() {
                if y1 > 0.0 {
                    let [left, top, width, height] = column(&ax, j, y0, y1);
                    c.rect(left, top, width, height, color, 1.0, false);
                }
            }
        }
        for (j, [total, error]) in self.totals.iter().enumerate() {
            if total + error > 0.0 {
                let [left, top, width, height] = column(&ax, j, total - error, total + error);
                c.hatched_rect(left, top, width, height, "gray");
            }
        }
        for (j, point) in self.data.iter().enumerate() {
            draw_point(&mut c, &ax, j, point);
        }
        c.end_clip();
        ax.frame(&mut c);
        let style = TickStyle::new(10.0);
        draw_ticks(&mut c, &ax, Side::Bottom, &[], &style);
        let y_ticks = log_ticks(ax.y.lo, ax.y.hi);
        let left = draw_ticks(&mut c, &ax, Side::Left, &y_ticks, &style);
        ylabel(&mut c, &ax, "events", 14.0, left, false);

        self.draw_legend(&mut c, &ax);
        self.draw_ratio(&mut c, &ratio);

        let y = 0.06 * c.height;
        if !cms.is_empty() {
            c.text(0.08 * c.width, y, cms, &TextStyle::new(14.0));
        }
        let style = TextStyle::new(11.0).align(HAlign::Right, VAlign::Baseline);
        c.text(0.80 * c.width, y, title, &style);
        c.tight(0.1);
        c
    }

    /// The legend, outside on the right, in drawing order.
    fn draw_legend(&self, c: &mut Canvas, ax: &Axes) {
        let legend = Legend::matplotlib(9.0);
        let em = pt(9.0);
        let height = 0.7 * em;
        let colors = TAB20.iter().cycle();
        let mut entries: Vec<(Swatch, String)> = self
            .processes
            .iter()
            .zip(colors)
            .map(|((label, _), color)| (Swatch::patch(color, 9.0), label.clone()))
            .collect();
        entries.push((Swatch::Hatched { height }, "uncertainty".into()));
        entries.push((Swatch::ErrorBar { height }, "data".into()));
        let x = ax.right() + 0.01 * ax.width + 0.4 * em;
        legend.draw(c, x, ax.top + em, &entries);
    }

    /// Data / background, with the background's uncertainty around 1.
    fn draw_ratio(&self, c: &mut Canvas, ax: &Axes) {
        ax.clip(c);
        let totals = || {
            self.totals
                .iter()
                .enumerate()
                .filter(|(_, [t, _])| *t > 0.0)
        };
        for (j, [total, error]) in totals() {
            let (y0, y1) = (1.0 - error / total, 1.0 + error / total);
            let [left, top, width, height] = column(ax, j, y0, y1);
            c.rect(left, top, width, height, "lightgray", 1.0, false);
        }
        for (j, [total, _]) in totals() {
            let point = self.data[j];
            let ratio = DataPoint {
                value: point.value / total,
                down: point.down / total,
                up: point.up / total,
            };
            draw_point(c, ax, j, &ratio);
        }
        ax.horizontal(c, 1.0, &Stroke::solid("black", 1.0));
        c.end_clip();
        ax.frame(c);
        let names = TickStyle {
            rotation: 90.0,
            ..TickStyle::new(6.0)
        };
        draw_ticks(c, ax, Side::Bottom, &name_ticks(&self.bin_names), &names);
        let ticks = labelled(&linear_ticks(0.0, 2.0, 4));
        let left = draw_ticks(c, ax, Side::Left, &ticks, &TickStyle::new(10.0));
        ylabel(c, ax, "data / bkg", 12.0, left, false);
    }
}

/// The pixel row of `y`; just below the axes for what a logarithmic range does not reach.
fn row(ax: &Axes, y: f64) -> f64 {
    if y > 0.0 || !ax.y.log {
        ax.py(y)
    } else {
        ax.bottom() + 1.0
    }
}

/// Left, top, width and height of the column of bin `j` between two values.
fn column(ax: &Axes, j: usize, low: f64, high: f64) -> [f64; 4] {
    let (left, right) = (ax.px(j as f64 - 0.5), ax.px(j as f64 + 0.5));
    let top = ax.py(high);
    [left, top, right - left, row(ax, low) - top]
}

/// The data of bin `j`: the error bar, and the marker if the value is on the axis.
fn draw_point(c: &mut Canvas, ax: &Axes, j: usize, point: &DataPoint) {
    let DataPoint { value, down, up } = *point;
    let x = ax.px(j as f64);
    let bar = Stroke::solid("black", 1.5);
    c.line((x, row(ax, value - down)), (x, ax.py(value + up)), &bar);
    if value > 0.0 || !ax.y.log {
        c.marker(x, ax.py(value), 4.0, "black");
    }
}
