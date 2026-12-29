//! What the plots of toy distributions share: equal bins, filled and outlined histograms, the arrow at the observed
//! value and the card with the results.

use super::axes::Axes;
use super::canvas::{pt, Canvas, HAlign, Stroke, TextStyle, VAlign};
use super::legend::{text_lines, Legend, Swatch};
use crate::pyfmt::g;
use crate::toys::TailDirection;

/// Equal bins from `lo` to `hi`.
#[derive(Debug, Clone, Copy)]
pub struct Bins {
    /// The lower edge of the first bin.
    pub lo: f64,
    /// The upper edge of the last bin.
    pub hi: f64,
    /// Their number.
    pub n: usize,
}

impl Bins {
    /// The width of a bin.
    pub fn width(&self) -> f64 {
        (self.hi - self.lo) / self.n as f64
    }

    /// The `n + 1` edges.
    pub fn edges(&self) -> Vec<f64> {
        let mut edges: Vec<f64> = (0..=self.n)
            .map(|i| self.lo + self.width() * i as f64)
            .collect();
        edges[self.n] = self.hi;
        edges
    }

    /// The bin that holds `x` (the last one for `hi` itself), `None` outside.
    pub fn find(&self, x: f64) -> Option<usize> {
        let bin = || ((x - self.lo) / self.width()).floor() as usize;
        (x >= self.lo && x <= self.hi).then(|| bin().min(self.n - 1))
    }
}

/// The bins a plot chooses when it is not told: the range of the values and the observation with a margin (relative
/// to their span), and the number of Freedman and Diaconis, or of Sturges (plus `more`) if that has no answer.
pub struct AutoBins {
    pub margin: f64,
    pub more: usize,
    pub fewest: usize,
    pub most: usize,
}

impl AutoBins {
    /// The bins for `sorted` toys and the `observed` value; `range` and `count` are the caller's wishes.
    pub fn choose(
        &self,
        plot: &str,
        sorted: &[f64],
        observed: f64,
        range: Option<(f64, f64)>,
        count: Option<usize>,
    ) -> Result<Bins, String> {
        let (lo, hi) = range.unwrap_or_else(|| self.range(sorted, observed));
        if range.is_some() && !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return Err(format!("{plot}: invalid x_range [{lo}, {hi}]"));
        }
        let n = count.unwrap_or_else(|| self.count(sorted, hi - lo));
        if n == 0 {
            return Err(format!("{plot}: bins must be at least 1"));
        }
        Ok(Bins { lo, hi, n })
    }

    fn range(&self, sorted: &[f64], observed: f64) -> (f64, f64) {
        let lo = sorted[0].min(observed);
        let hi = sorted[sorted.len() - 1].max(observed);
        let span = hi - lo;
        let pad = if span <= 1e-12 {
            lo.abs().max(1.0) * 0.25
        } else {
            self.margin * span
        };
        // values that are never negative do not get a negative axis
        let floor = if lo >= 0.0 { 0.0 } else { f64::NEG_INFINITY };
        ((lo - pad).max(floor), hi + pad)
    }

    fn count(&self, sorted: &[f64], span: f64) -> usize {
        let n = sorted.len();
        if n < 4 {
            return self.fewest;
        }
        let quartile_range = sorted[(3 * n) / 4] - sorted[n / 4];
        let width = 2.0 * quartile_range * (n as f64).powf(-1.0 / 3.0);
        let bins = if width > 0.0 {
            (span / width).ceil() as usize
        } else {
            0
        };
        let sturges = (n as f64).log2().ceil() as usize + self.more;
        let bins = if bins > 0 { bins } else { sturges };
        bins.clamp(self.fewest, self.most)
    }
}

/// The pixel row of the top of a bar: the bottom of the axes for an empty one, or one below a logarithmic range.
fn bar_top(ax: &Axes, height: f64) -> f64 {
    if height > 0.0 && (!ax.y.log || height > ax.y.lo) {
        ax.py(height)
    } else {
        ax.bottom()
    }
}

/// A colour and its opacity.
pub type Fill = (&'static str, f64);

/// Bars filled with `body`, and with `shade` where they reach into the tail beyond `observed`; the bin with
/// `observed` inside is split there.
pub fn bars(
    c: &mut Canvas,
    ax: &Axes,
    edges: &[f64],
    heights: &[f64],
    (observed, tail): (f64, TailDirection),
    [body, shade]: [Fill; 2],
) {
    for (edge, &height) in edges.windows(2).zip(heights) {
        let top = bar_top(ax, height);
        let h = ax.bottom() - top;
        if h <= 0.0 {
            continue;
        }
        let (left, right) = (ax.px(edge[0]), ax.px(edge[1]));
        c.rect(left, top, right - left, h, body.0, body.1, true);
        let (left, right) = match tail {
            TailDirection::Right => (ax.px(edge[0].max(observed)), right),
            TailDirection::Left => (left, ax.px(edge[1].min(observed))),
        };
        if right > left {
            c.rect(left, top, right - left, h, shade.0, shade.1, true);
        }
    }
}

/// The outline of a histogram, from the axis up and back down to it.
pub fn steps(c: &mut Canvas, ax: &Axes, edges: &[f64], heights: &[f64], stroke: &Stroke) {
    let mut line = vec![(ax.px(edges[0]), ax.bottom())];
    for (edge, &height) in edges.windows(2).zip(heights) {
        let top = bar_top(ax, height);
        line.extend([(ax.px(edge[0]), top), (ax.px(edge[1]), top)]);
    }
    line.push((ax.px(edges[heights.len()]), ax.bottom()));
    c.polyline(&line, stroke);
}

/// Whether the upper right corner has more room than the upper left: the mean of the histogram `weights` is not
/// far to the right.
pub fn room_on_the_right(edges: &[f64], weights: impl IntoIterator<Item = f64>) -> bool {
    let (mut total, mut moment) = (0.0, 0.0);
    for (edge, weight) in edges.windows(2).zip(weights) {
        total += weight;
        moment += weight * (0.5 * (edge[0] + edge[1]));
    }
    let (lo, hi) = (edges[0], edges[edges.len() - 1]);
    total <= 0.0 || (moment / total - lo) / (hi - lo) <= 0.55
}

/// How a plot marks the observed value.
pub struct Arrow {
    pub color: &'static str,
    /// Opacity of the dashed line behind the arrow.
    pub guide_opacity: f64,
    /// Where the arrow starts, as a fraction of the axes' height from the top.
    pub start: f64,
}

impl Arrow {
    /// An arrow down to `observed` on the x axis, or one towards the edge that `observed` lies beyond.
    pub fn draw(&self, c: &mut Canvas, ax: &Axes, observed: f64) {
        let start = ax.top + self.start * ax.height;
        let label = |size: f64, halo: f64, ha: HAlign, va: VAlign| {
            let style = TextStyle::new(size).color(self.color);
            style.align(ha, va).halo(halo)
        };
        if observed >= ax.x.lo && observed <= ax.x.hi {
            let x = ax.px(observed);
            let guide = Stroke::dashed(self.color, 1.1, &[3.5, 3.0]).alpha(self.guide_opacity);
            c.line((x, ax.top), (x, ax.bottom()), &guide);
            let tip = ax.bottom() - pt(1.5);
            let neck = tip - pt(9.0);
            let shaft = Stroke::solid(self.color, 2.4);
            c.line((x, start), (x, neck.max(start)), &shaft);
            let head = [(x, tip), (x - pt(4.5), neck), (x + pt(4.5), neck)];
            c.polygon(&head, self.color, 1.0, None);
            let (dx, ha) = if ax.x.frac(observed) > 0.72 {
                (-pt(6.0), HAlign::Right)
            } else {
                (pt(6.0), HAlign::Left)
            };
            let style = label(10.5, 2.5, ha, VAlign::Top);
            c.text(x + dx, start + pt(6.0), "Observed", &style);
            return;
        }
        let (edge, towards, side, ha) = if observed > ax.x.hi {
            (ax.right(), 1.0, '>', HAlign::Right)
        } else {
            (ax.left, -1.0, '<', HAlign::Left)
        };
        let tip = edge - towards * pt(3.0);
        let neck = tip - towards * pt(8.0);
        let shaft = Stroke::solid(self.color, 2.2);
        c.line((tip - towards * pt(26.0), start), (neck, start), &shaft);
        let head = [
            (tip, start),
            (neck, start - pt(4.0)),
            (neck, start + pt(4.0)),
        ];
        c.polygon(&head, self.color, 1.0, None);
        c.text(
            tip - towards * pt(4.0),
            start - pt(7.0),
            &format!("Obs = {} ({side} range)", g(observed, 4)),
            &label(9.5, 2.0, ha, VAlign::Bottom),
        );
    }
}

/// The look of the card with the results.
pub struct ResultCard {
    /// Font size of the results, points, and the height of their lines in font sizes.
    pub text: (f64, f64),
    /// The same for the legend.
    pub legend: (f64, f64),
    /// The largest width, as a fraction of the axes' width.
    pub widest: f64,
    pub opacity: f64,
}

impl ResultCard {
    /// The height of the legend's patches, pixels.
    pub fn patch_height(&self) -> f64 {
        pt(self.legend.0 * 0.65)
    }

    /// The results, a rule and the legend, in the upper right or left corner.
    pub fn draw(
        &self,
        c: &mut Canvas,
        ax: &Axes,
        on_the_right: bool,
        results: &[String],
        entries: &[(Swatch, String)],
    ) {
        let (size, row) = (self.text.0, pt(self.text.0 * self.text.1));
        let legend = Legend {
            size: self.legend.0,
            row: pt(self.legend.0 * self.legend.1),
            swatch: pt(16.0),
            gap: pt(6.0),
        };
        let (pad, margin, rule_gap) = (pt(7.0), pt(8.0), pt(5.0));
        let content = super::axes::widest(results, size).max(legend.width(entries));
        let width = (content + 2.0 * pad).min(ax.width * self.widest);
        let height =
            2.0 * pad + results.len() as f64 * row + rule_gap + entries.len() as f64 * legend.row;
        let left = if on_the_right {
            ax.right() - width - margin
        } else {
            ax.left + margin
        };
        let top = ax.top + margin;
        c.card(left, top, width, height, self.opacity, "#cccccc");

        let x = left + pad;
        let first = top + pad + 0.5 * row;
        let next = text_lines(c, (x, first), HAlign::Left, results, size, row);
        let rule = next - 0.5 * row + 0.5 * rule_gap;
        let end = left + width - pad;
        c.line((x, rule), (end, rule), &Stroke::solid("#e0e0e0", 0.7));
        legend.draw(c, x, rule + 0.5 * rule_gap + 0.5 * legend.row, entries);
    }
}
