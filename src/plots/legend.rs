//! Lines of text and legend rows, as the cards inside the axes hold them.

use super::canvas::{measure, pt, Canvas, HAlign, Stroke, TextStyle, VAlign};

/// The sample in front of a legend's label.
pub enum Swatch {
    /// A filled rectangle of this height (pixels), optionally outlined.
    Patch {
        fill: &'static str,
        opacity: f64,
        height: f64,
        border: Option<Stroke>,
    },
    /// A line.
    Line(Stroke),
    /// A line with a marker on it.
    MarkedLine(Stroke),
    /// A data point with error bars.
    Point,
    /// A hatched rectangle.
    Hatched { height: f64 },
    /// A data point with a vertical error bar.
    ErrorBar { height: f64 },
}

impl Swatch {
    /// A filled rectangle as matplotlib draws it beside text of `size` points.
    pub fn patch(fill: &'static str, size: f64) -> Self {
        Swatch::Patch {
            fill,
            opacity: 1.0,
            height: 0.7 * pt(size),
            border: None,
        }
    }
}

/// The sizes of a legend's rows.
pub struct Legend {
    /// Font size, points.
    pub size: f64,
    /// Height of a row, pixels.
    pub row: f64,
    /// Width of the samples, pixels.
    pub swatch: f64,
    /// Space between a sample and its label, pixels.
    pub gap: f64,
}

impl Legend {
    /// matplotlib's spacing for text of `size` points.
    pub fn matplotlib(size: f64) -> Self {
        let em = pt(size);
        Legend {
            size,
            row: 1.5 * em,
            swatch: 2.0 * em,
            gap: 0.8 * em,
        }
    }

    /// The width of the widest row.
    pub fn width(&self, entries: &[(Swatch, String)]) -> f64 {
        let row =
            |(_, label): &(Swatch, String)| self.swatch + self.gap + measure(label, self.size).0;
        entries.iter().map(row).fold(0.0, f64::max)
    }

    /// One row: its left end at `x`, its middle at `y`.
    pub fn entry(&self, c: &mut Canvas, x: f64, y: f64, (swatch, label): &(Swatch, String)) {
        let middle = x + 0.5 * self.swatch;
        match swatch {
            Swatch::Patch {
                fill,
                opacity,
                height,
                border,
            } => {
                let top = y - 0.5 * height;
                c.rect(x, top, self.swatch, *height, fill, *opacity, false);
                if let Some(stroke) = border {
                    c.outline(x, top, self.swatch, *height, stroke);
                }
            }
            Swatch::Line(stroke) => c.line((x, y), (x + self.swatch, y), stroke),
            Swatch::MarkedLine(stroke) => {
                c.line((x, y), (x + self.swatch, y), stroke);
                c.marker(middle, y, 6.0, &stroke.color);
            }
            Swatch::Point => {
                let bar = Stroke::solid("black", 1.2);
                c.line((x + pt(2.0), y), (x + self.swatch - pt(2.0), y), &bar);
                c.line((middle, y - pt(4.0)), (middle, y + pt(4.0)), &bar);
                c.marker(middle, y, 4.8, "black");
            }
            Swatch::Hatched { height } => {
                c.hatched_rect(x, y - 0.5 * height, self.swatch, *height, "gray");
            }
            Swatch::ErrorBar { height } => {
                let ends = [y - 0.5 * height, y + 0.5 * height];
                c.line(
                    (middle, ends[0]),
                    (middle, ends[1]),
                    &Stroke::solid("black", 1.5),
                );
                c.marker(middle, y, 4.0, "black");
            }
        }
        let style = TextStyle::new(self.size).align(HAlign::Left, VAlign::Center);
        c.text(x + self.swatch + self.gap, y, label, &style);
    }

    /// Every row, the first one's middle at `y`.
    pub fn draw(&self, c: &mut Canvas, x: f64, mut y: f64, entries: &[(Swatch, String)]) {
        for entry in entries {
            self.entry(c, x, y, entry);
            y += self.row;
        }
    }
}

/// `lines` of `size` points, `row` pixels apart, the first one's middle at `y`. Returns the middle of the next one.
pub fn text_lines(
    c: &mut Canvas,
    (x, mut y): (f64, f64),
    align: HAlign,
    lines: &[String],
    size: f64,
    row: f64,
) -> f64 {
    for line in lines {
        c.text(
            x,
            y,
            line,
            &TextStyle::new(size).align(align, VAlign::Center),
        );
        y += row;
    }
    y
}
