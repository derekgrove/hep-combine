//! A small drawing surface for the plots: lines, polygons, rectangles, markers and text, in pixels of a 100-dpi
//! figure (matplotlib's default), kept as SVG and saved as SVG, PNG (rendered with `resvg`) or PDF (`svg2pdf`).
//!
//! Text understands the subset of matplotlib's mathtext the plots use: `$...$` for math, `^{}` and `_{}` (also
//! together), Greek letters, `\tilde{}`, `\hat{}`, `\mathbf{}`, `\mathit{}`, `\mathdefault{}`, `\pm`, `\rightarrow`,
//! `\times`, `\,` and `\ `. As in mathtext, latin and lowercase Greek letters in math are italic, spaces are
//! ignored and operators get space around them. The bundled fonts are matplotlib's **DejaVu Sans**
//! (regular, bold, oblique; derived from Bitstream Vera with glyphs from Arev — see
//! `assets/fonts/LICENSE_DEJAVU` for the full Bitstream Vera and Arev license terms), embedded
//! (subset to Latin, Greek and the symbols above), so every format looks the same on every machine.

use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use resvg::{tiny_skia, usvg};

/// Pixels per inch of the figure.
pub const DPI: f64 = 100.0;

/// Points (1/72 inch, matplotlib's unit for line widths and font sizes) in pixels.
pub fn pt(points: f64) -> f64 {
    points * DPI / 72.0
}

const REGULAR: &[u8] = include_bytes!("../../assets/fonts/DejaVuSans.ttf");
const BOLD: &[u8] = include_bytes!("../../assets/fonts/DejaVuSans-Bold.ttf");
const OBLIQUE: &[u8] = include_bytes!("../../assets/fonts/DejaVuSans-Oblique.ttf");

/// One of the three faces of DejaVu Sans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Font {
    /// Upright.
    Regular,
    /// Oblique (math letters, `\mathit`).
    Italic,
    /// Bold (`\mathbf`).
    Bold,
}

fn faces() -> &'static [ttf_parser::Face<'static>; 3] {
    static FACES: OnceLock<[ttf_parser::Face<'static>; 3]> = OnceLock::new();
    FACES.get_or_init(|| {
        let face =
            |data: &'static [u8]| ttf_parser::Face::parse(data, 0).expect("an embedded font");
        [face(REGULAR), face(OBLIQUE), face(BOLD)]
    })
}

/// The advance width of `c` in `font`, in ems (from the regular face if `font` lacks it).
fn advance(c: char, font: Font) -> f64 {
    let all = faces();
    let index = match font {
        Font::Regular => 0,
        Font::Italic => 1,
        Font::Bold => 2,
    };
    for face in [&all[index], &all[0]] {
        if let Some(glyph) = face.glyph_index(c) {
            let width = face.glyph_hor_advance(glyph).unwrap_or(0) as f64;
            return width / face.units_per_em() as f64;
        }
    }
    0.6
}

/// The width of `text` in `font` at `size` pixels.
pub fn text_width(text: &str, font: Font, size: f64) -> f64 {
    text.chars().map(|c| advance(c, font)).sum::<f64>() * size
}

/// The fonts, as the SVG renderers look them up.
fn font_database() -> Arc<usvg::fontdb::Database> {
    static DB: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = usvg::fontdb::Database::new();
        for data in [REGULAR, BOLD, OBLIQUE] {
            db.load_font_data(data.to_vec());
        }
        db.set_sans_serif_family("DejaVu Sans");
        Arc::new(db)
    })
    .clone()
}

// ---- math text ----

/// One piece of parsed (math) text.
#[derive(Debug, Clone)]
enum Item {
    /// Characters, in a given face (`None`: math's default, italic letters and upright everything else).
    Text(String, Option<Font>),
    /// Horizontal space, in ems.
    Space(f64),
    /// A braced group.
    Group(Vec<Item>),
    /// A face for everything inside.
    Face(Font, Vec<Item>),
    /// A base with a superscript and/or a subscript.
    Scripts(Box<Item>, Option<Vec<Item>>, Option<Vec<Item>>),
    /// An accent (its character) over a base.
    Accent(char, Vec<Item>),
}

/// The symbol a mathtext command stands for, and whether it is an operator (spaced in math).
fn symbol(name: &str) -> Option<(&'static str, bool)> {
    let greek = [
        ("alpha", "α"),
        ("beta", "β"),
        ("gamma", "γ"),
        ("delta", "δ"),
        ("epsilon", "ε"),
        ("zeta", "ζ"),
        ("eta", "η"),
        ("theta", "θ"),
        ("iota", "ι"),
        ("kappa", "κ"),
        ("lambda", "λ"),
        ("mu", "μ"),
        ("nu", "ν"),
        ("xi", "ξ"),
        ("pi", "π"),
        ("rho", "ρ"),
        ("sigma", "σ"),
        ("tau", "τ"),
        ("upsilon", "υ"),
        ("phi", "φ"),
        ("chi", "χ"),
        ("psi", "ψ"),
        ("omega", "ω"),
        ("Gamma", "Γ"),
        ("Delta", "Δ"),
        ("Theta", "Θ"),
        ("Lambda", "Λ"),
        ("Xi", "Ξ"),
        ("Pi", "Π"),
        ("Sigma", "Σ"),
        ("Phi", "Φ"),
        ("Psi", "Ψ"),
        ("Omega", "Ω"),
        ("ell", "ℓ"),
        ("prime", "′"),
        ("infty", "∞"),
        ("partial", "∂"),
        ("ast", "∗"),
    ];
    let operators = [
        ("pm", "±"),
        ("mp", "∓"),
        ("times", "×"),
        ("cdot", "⋅"),
        ("rightarrow", "→"),
        ("to", "→"),
        ("leftarrow", "←"),
        ("leftrightarrow", "↔"),
        ("leq", "≤"),
        ("geq", "≥"),
        ("neq", "≠"),
        ("approx", "≈"),
        ("sim", "∼"),
        ("equiv", "≡"),
    ];
    if let Some((_, s)) = greek.iter().find(|(n, _)| *n == name) {
        return Some((s, false));
    }
    operators
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, s)| (*s, true))
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<char> {
        let c = self.peek();
        self.pos += 1;
        c
    }

    /// Items up to a closing brace (consumed) or the end.
    fn list(&mut self) -> Vec<Item> {
        let mut items: Vec<Item> = Vec::new();
        while let Some(c) = self.next() {
            match c {
                '}' => break,
                '{' => items.push(Item::Group(self.list())),
                '^' | '_' => {
                    let arg = self.argument();
                    let base = match items.pop() {
                        Some(Item::Scripts(base, sup, sub)) => {
                            // a second script on the same base
                            let (sup, sub) = if c == '^' {
                                (Some(arg), sub)
                            } else {
                                (sup, Some(arg))
                            };
                            items.push(Item::Scripts(base, sup, sub));
                            continue;
                        }
                        Some(item) => item,
                        None => Item::Text(String::new(), None),
                    };
                    let (sup, sub) = if c == '^' {
                        (Some(arg), None)
                    } else {
                        (None, Some(arg))
                    };
                    items.push(Item::Scripts(Box::new(base), sup, sub));
                }
                '\\' => self.command(&mut items),
                ' ' => {}
                ',' | ';' => {
                    // punctuation: a space after it, as mathtext does
                    items.push(Item::Text(c.to_string(), Some(Font::Regular)));
                    items.push(Item::Space(0.2));
                }
                '-' | '+' | '=' | '<' | '>' => {
                    let s = if c == '-' {
                        "−".to_string()
                    } else {
                        c.to_string()
                    };
                    Self::operator(&mut items, s);
                }
                _ => items.push(Item::Text(c.to_string(), None)),
            }
        }
        items
    }

    /// An operator: spaced on both sides, unless it starts the list (a sign).
    fn operator(items: &mut Vec<Item>, s: String) {
        if items.is_empty() {
            items.push(Item::Text(s, Some(Font::Regular)));
        } else {
            items.push(Item::Space(0.22));
            items.push(Item::Text(s, Some(Font::Regular)));
            items.push(Item::Space(0.22));
        }
    }

    /// The argument of a command or script: a braced group, a command, or one character.
    fn argument(&mut self) -> Vec<Item> {
        while self.peek() == Some(' ') {
            self.pos += 1;
        }
        match self.next() {
            Some('{') => self.list(),
            Some('\\') => {
                let mut items = Vec::new();
                self.command(&mut items);
                items
            }
            Some(c) => vec![Item::Text(c.to_string(), None)],
            None => Vec::new(),
        }
    }

    fn command(&mut self, items: &mut Vec<Item>) {
        let mut name = String::new();
        while let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
            name.push(c);
            self.pos += 1;
        }
        if name.is_empty() {
            match self.next() {
                Some(',') => items.push(Item::Space(1.0 / 6.0)),
                Some(';') => items.push(Item::Space(5.0 / 18.0)),
                Some('!') => items.push(Item::Space(-1.0 / 6.0)),
                Some(' ') => items.push(Item::Space(0.32)),
                Some(c) => items.push(Item::Text(c.to_string(), Some(Font::Regular))),
                None => {}
            }
            return;
        }
        match name.as_str() {
            "mathbf" | "textbf" => items.push(Item::Face(Font::Bold, self.argument())),
            "mathit" | "textit" => items.push(Item::Face(Font::Italic, self.argument())),
            "mathrm" | "mathdefault" | "mathsf" | "text" | "textrm" => {
                items.push(Item::Face(Font::Regular, self.argument()))
            }
            "tilde" | "widetilde" => items.push(Item::Accent('˜', self.argument())),
            "hat" | "widehat" => items.push(Item::Accent('ˆ', self.argument())),
            "bar" | "overline" => items.push(Item::Accent('¯', self.argument())),
            "quad" => items.push(Item::Space(1.0)),
            _ => match symbol(&name) {
                Some((s, true)) => Self::operator(items, s.to_string()),
                Some((s, false)) => items.push(Item::Text(s.to_string(), None)),
                None => items.push(Item::Text(format!("\\{name}"), Some(Font::Regular))),
            },
        }
    }
}

/// Parse text with `$...$` math segments (`\$` is a dollar sign).
fn parse(text: &str) -> Vec<Item> {
    let mut items = Vec::new();
    let mut plain = String::new();
    let mut math = String::new();
    let mut in_math = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'$') {
            chars.next();
            if in_math {
                math.push_str("\\$");
            } else {
                plain.push('$');
            }
        } else if c == '$' {
            if in_math {
                let mut p = Parser {
                    chars: math.chars().collect(),
                    pos: 0,
                };
                items.push(Item::Group(p.list()));
                math.clear();
            } else if !plain.is_empty() {
                items.push(Item::Text(std::mem::take(&mut plain), Some(Font::Regular)));
            }
            in_math = !in_math;
        } else if in_math {
            math.push(c);
        } else {
            plain.push(c);
        }
    }
    if !plain.is_empty() {
        items.push(Item::Text(plain, Some(Font::Regular)));
    }
    items
}

/// A run of characters placed by the layout: offset from the text's origin (x right, dy down), size in pixels.
#[derive(Debug, Clone)]
struct Run {
    text: String,
    x: f64,
    dy: f64,
    size: f64,
    font: Font,
}

/// Height above the baseline and depth below it of a line of text, in ems (DejaVu Sans' "l" and "p").
const ASCENT: f64 = 0.76;
const DESCENT: f64 = 0.24;

struct Layout {
    runs: Vec<Run>,
    /// Highest point above the baseline (pixels, positive up).
    ascent: f64,
    /// Lowest point below the baseline (pixels, positive down).
    descent: f64,
}

impl Layout {
    fn push(&mut self, run: Run) {
        self.ascent = self.ascent.max(ASCENT * run.size - run.dy);
        self.descent = self.descent.max(DESCENT * run.size + run.dy);
        self.runs.push(run);
    }

    /// Lay `items` out from x at baseline offset `dy`, in `size` pixels; `face`: the enclosing `\mathxx`. Returns
    /// the advance.
    fn items(&mut self, items: &[Item], x: f64, dy: f64, size: f64, face: Option<Font>) -> f64 {
        let mut w = 0.0;
        for item in items {
            w += self.item(item, x + w, dy, size, face);
        }
        w
    }

    fn item(&mut self, item: &Item, x: f64, dy: f64, size: f64, face: Option<Font>) -> f64 {
        match item {
            Item::Text(text, font) => {
                // math default: italic letters, upright everything else; a run per face
                let mut w = 0.0;
                let mut run = String::new();
                let mut run_font = Font::Regular;
                let font_of = |c: char| {
                    font.or(face).unwrap_or(
                        if c.is_ascii_alphabetic() || ('α'..='ω').contains(&c) {
                            Font::Italic
                        } else {
                            Font::Regular
                        },
                    )
                };
                for c in text.chars() {
                    let f = font_of(c);
                    if f != run_font && !run.is_empty() {
                        let width = text_width(&run, run_font, size);
                        self.push(Run {
                            text: std::mem::take(&mut run),
                            x: x + w,
                            dy,
                            size,
                            font: run_font,
                        });
                        w += width;
                    }
                    run_font = f;
                    run.push(c);
                }
                if !run.is_empty() {
                    let width = text_width(&run, run_font, size);
                    self.push(Run {
                        text: run,
                        x: x + w,
                        dy,
                        size,
                        font: run_font,
                    });
                    w += width;
                }
                w
            }
            Item::Space(em) => em * size,
            Item::Group(items) => self.items(items, x, dy, size, face),
            Item::Face(f, items) => self.items(items, x, dy, size, Some(*f)),
            Item::Scripts(base, sup, sub) => {
                let wb = self.item(base, x, dy, size, face);
                let small = 0.7 * size;
                let both = sup.is_some() && sub.is_some();
                let mut ws: f64 = 0.0;
                if let Some(sup) = sup {
                    let rise = if both { 0.42 } else { 0.38 } * size;
                    ws = ws.max(self.items(sup, x + wb, dy - rise, small, face));
                }
                if let Some(sub) = sub {
                    let drop = if both { 0.24 } else { 0.18 } * size;
                    ws = ws.max(self.items(sub, x + wb, dy + drop, small, face));
                }
                wb + ws + 0.05 * size
            }
            Item::Accent(mark, base) => {
                let wb = self.items(base, x, dy, size, face);
                // lowercase bases (x-height) take the accent lower than capitals and tall letters
                let low = matches!(base.first(), Some(Item::Text(t, _)) if t.chars().all(|c| c.is_lowercase() && !"bdfhkltℓβδζθλξ".contains(c)));
                let italic_shift = if face.is_none() || face == Some(Font::Italic) {
                    0.06 * size
                } else {
                    0.0
                };
                let wm = text_width(&mark.to_string(), Font::Regular, size);
                // DejaVu's spacing accents sit at 0.64-0.78 em: just above the x-height; capitals need them higher
                let drop = if low { 0.0 } else { -0.14 * size };
                self.push(Run {
                    text: mark.to_string(),
                    x: x + (wb - wm) / 2.0 + italic_shift,
                    dy: dy + drop,
                    size,
                    font: Font::Regular,
                });
                wb
            }
        }
    }
}

fn layout(text: &str, size: f64) -> (Layout, f64) {
    let mut l = Layout {
        runs: Vec::new(),
        ascent: ASCENT * size,
        descent: DESCENT * size,
    };
    let width = l.items(&parse(text), 0.0, 0.0, size, None);
    (l, width)
}

/// The size of `text` at `size_pt` points: (width, height above the baseline, depth below it), in pixels.
pub fn measure(text: &str, size_pt: f64) -> (f64, f64, f64) {
    let (l, w) = layout(text, pt(size_pt));
    (w, l.ascent, l.descent)
}

// ---- styles ----

/// How a line is drawn.
#[derive(Debug, Clone)]
pub struct Stroke {
    /// Colour, as SVG understands it.
    pub color: String,
    /// Width in points.
    pub width: f64,
    /// Dash pattern in points (on, off, ...), or solid.
    pub dash: Option<Vec<f64>>,
    /// Opacity, 0 to 1.
    pub opacity: f64,
}

impl Stroke {
    /// A solid line.
    pub fn solid(color: &str, width: f64) -> Self {
        Stroke {
            color: color.into(),
            width,
            dash: None,
            opacity: 1.0,
        }
    }

    /// A dashed line, matplotlib's way: the pattern in multiples of the line width.
    pub fn dashed(color: &str, width: f64, pattern: &[f64]) -> Self {
        Stroke {
            dash: Some(pattern.iter().map(|p| p * width).collect()),
            ..Stroke::solid(color, width)
        }
    }

    /// matplotlib's dotted line style `:` (1, 1.65 line widths).
    pub fn dotted(color: &str, width: f64) -> Self {
        Self::dashed(color, width, &[1.0, 1.65])
    }

    /// matplotlib's dashed line style `--` (3.7, 1.6 line widths).
    pub fn dashes(color: &str, width: f64) -> Self {
        Self::dashed(color, width, &[3.7, 1.6])
    }

    /// The same line at `opacity`.
    pub fn alpha(mut self, opacity: f64) -> Self {
        self.opacity = opacity;
        self
    }

    fn attributes(&self) -> String {
        let mut a = format!(
            r#"fill="none" stroke="{}" stroke-width="{:.3}" stroke-linejoin="round" stroke-linecap="butt""#,
            self.color,
            pt(self.width)
        );
        if let Some(dash) = &self.dash {
            let d: Vec<String> = dash.iter().map(|d| format!("{:.3}", pt(*d))).collect();
            let _ = write!(a, r#" stroke-dasharray="{}""#, d.join(" "));
        }
        if self.opacity < 1.0 {
            let _ = write!(a, r#" stroke-opacity="{}""#, self.opacity);
        }
        a
    }
}

/// Horizontal alignment of text on its anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HAlign {
    /// The anchor at the text's start.
    Left,
    /// At its middle.
    Center,
    /// At its end.
    Right,
}

/// Vertical alignment of text on its anchor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VAlign {
    /// On the baseline.
    Baseline,
    /// The anchor at the bottom of the text.
    Bottom,
    /// At its middle.
    Center,
    /// At its top.
    Top,
}

/// How text is drawn.
#[derive(Debug, Clone)]
pub struct TextStyle {
    /// Size in points.
    pub size: f64,
    /// Colour.
    pub color: String,
    /// Horizontal alignment.
    pub ha: HAlign,
    /// Vertical alignment.
    pub va: VAlign,
    /// Rotation in degrees, counter-clockwise, about the anchor (matplotlib's `rotation_mode="anchor"`).
    pub rotation: f64,
    /// A white outline of this width in points behind the text (matplotlib's `withStroke` path effect).
    pub halo: Option<f64>,
}

impl TextStyle {
    /// Black text at `size` points, left and baseline aligned.
    pub fn new(size: f64) -> Self {
        TextStyle {
            size,
            color: "black".into(),
            ha: HAlign::Left,
            va: VAlign::Baseline,
            rotation: 0.0,
            halo: None,
        }
    }

    /// With this alignment.
    pub fn align(mut self, ha: HAlign, va: VAlign) -> Self {
        self.ha = ha;
        self.va = va;
        self
    }

    /// With this colour.
    pub fn color(mut self, color: &str) -> Self {
        self.color = color.into();
        self
    }

    /// Rotated by `degrees`.
    pub fn rotate(mut self, degrees: f64) -> Self {
        self.rotation = degrees;
        self
    }

    /// With a white halo.
    pub fn halo(mut self, width: f64) -> Self {
        self.halo = Some(width);
        self
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// A rectangle in pixels: left, top, right, bottom.
pub type Bounds = (f64, f64, f64, f64);

/// The smallest rectangle around `points`.
fn bounds(points: &[(f64, f64)]) -> Bounds {
    let (left, right) = min_max(points.iter().map(|p| p.0));
    let (top, bottom) = min_max(points.iter().map(|p| p.1));
    (left, top, right, bottom)
}

/// The smallest and the largest of `values`, NaNs ignored; (inf, -inf) if there are none.
pub fn min_max(values: impl IntoIterator<Item = f64>) -> (f64, f64) {
    let start = (f64::INFINITY, f64::NEG_INFINITY);
    let widen = |(lo, hi): (f64, f64), v: f64| (lo.min(v), hi.max(v));
    values.into_iter().fold(start, widen)
}

/// `points` as the value of an SVG `points` attribute.
fn points_attribute(points: &[(f64, f64)]) -> String {
    let pairs = points.iter().map(|(x, y)| format!("{x:.2},{y:.2}"));
    pairs.collect::<Vec<_>>().join(" ")
}

/// The drawing: its size in pixels, and its SVG elements so far.
pub struct Canvas {
    /// Width in pixels.
    pub width: f64,
    /// Height in pixels.
    pub height: f64,
    defs: String,
    body: String,
    next_id: usize,
    /// Everything drawn so far fits in this (for a tight crop).
    extent: Option<Bounds>,
}

impl Canvas {
    /// A white figure of `width` x `height` inches.
    pub fn new(width: f64, height: f64) -> Self {
        Canvas {
            width: width * DPI,
            height: height * DPI,
            defs: String::new(),
            body: String::new(),
            next_id: 0,
            extent: None,
        }
    }

    fn grow(&mut self, b: Bounds) {
        self.extent = Some(match self.extent {
            None => b,
            Some(e) => (e.0.min(b.0), e.1.min(b.1), e.2.max(b.2), e.3.max(b.3)),
        });
    }

    fn grow_points(&mut self, points: &[(f64, f64)], pad: f64) {
        if points.is_empty() {
            return;
        }
        let (l, t, r, b) = bounds(points);
        self.grow((l - pad, t - pad, r + pad, b + pad));
    }

    /// A filled rectangle (`opacity` 0 to 1); `crisp`: no anti-aliasing (for colour maps of adjacent cells).
    #[allow(clippy::too_many_arguments)] // x, y, width, height read best as they are in SVG
    pub fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str, opacity: f64, crisp: bool) {
        let _ = write!(
            self.body,
            r#"<rect x="{x:.3}" y="{y:.3}" width="{w:.3}" height="{h:.3}" fill="{fill}""#
        );
        if opacity < 1.0 {
            let _ = write!(self.body, r#" fill-opacity="{opacity}""#);
        }
        if crisp {
            self.body.push_str(r#" shape-rendering="crispEdges""#);
        }
        self.body.push_str("/>\n");
        self.grow((x.min(x + w), y.min(y + h), x.max(x + w), y.max(y + h)));
    }

    /// An open line through `points`.
    pub fn polyline(&mut self, points: &[(f64, f64)], stroke: &Stroke) {
        if points.len() < 2 {
            return;
        }
        let _ = writeln!(
            self.body,
            r#"<polyline points="{}" {}/>"#,
            points_attribute(points),
            stroke.attributes()
        );
        self.grow_points(points, pt(stroke.width) / 2.0);
    }

    /// A straight line.
    pub fn line(&mut self, a: (f64, f64), b: (f64, f64), stroke: &Stroke) {
        self.polyline(&[a, b], stroke);
    }

    /// The outline of a rectangle.
    pub fn outline(&mut self, x: f64, y: f64, w: f64, h: f64, stroke: &Stroke) {
        let corners = [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)];
        self.polyline(&corners, stroke);
    }

    /// A white card for text, with a thin border.
    pub fn card(&mut self, x: f64, y: f64, w: f64, h: f64, opacity: f64, border: &str) {
        self.rect(x, y, w, h, "white", opacity, false);
        self.outline(x, y, w, h, &Stroke::solid(border, 0.8));
    }

    /// A filled polygon, optionally outlined.
    pub fn polygon(
        &mut self,
        points: &[(f64, f64)],
        fill: &str,
        opacity: f64,
        stroke: Option<&Stroke>,
    ) {
        let _ = write!(
            self.body,
            r#"<polygon points="{}" fill="{fill}""#,
            points_attribute(points)
        );
        if opacity < 1.0 {
            let _ = write!(self.body, r#" fill-opacity="{opacity}""#);
        }
        if let Some(s) = stroke {
            let attributes = s.attributes().replace(r#"fill="none" "#, "");
            let _ = write!(self.body, " {attributes}");
        }
        self.body.push_str("/>\n");
        self.grow_points(points, 0.0);
    }

    /// A rectangle filled with diagonal hatching (matplotlib's `////`) in `color`, no background.
    pub fn hatched_rect(&mut self, x: f64, y: f64, w: f64, h: f64, color: &str) {
        let id = self.id();
        let spacing = DPI / 16.0; // lines 1/16 inch apart, close to matplotlib's "////"
        let _ = write!(
            self.defs,
            r#"<pattern id="h{id}" patternUnits="userSpaceOnUse" width="{s:.3}" height="{s:.3}"><path d="M0,{s:.3} L{s:.3},0 M-1,1 L1,-1 M{t:.3},{u:.3} L{u:.3},{t:.3}" stroke="{color}" stroke-width="{lw:.3}"/></pattern>"#,
            s = spacing,
            t = spacing - 1.0,
            u = spacing + 1.0,
            lw = pt(1.0)
        );
        let _ = writeln!(
            self.body,
            r#"<rect x="{x:.3}" y="{y:.3}" width="{w:.3}" height="{h:.3}" fill="url(#h{id})"/>"#
        );
        self.grow((x, y, x + w, y + h));
    }

    /// A filled circle (a marker) of diameter `size` points.
    pub fn marker(&mut self, x: f64, y: f64, size: f64, color: &str) {
        let r = pt(size) / 2.0;
        let _ = writeln!(
            self.body,
            r#"<circle cx="{x:.2}" cy="{y:.2}" r="{r:.3}" fill="{color}"/>"#
        );
        self.grow((x - r, y - r, x + r, y + r));
    }

    fn id(&mut self) -> usize {
        self.next_id += 1;
        self.next_id
    }

    /// Clip what is drawn until `end_clip` to a rectangle.
    pub fn begin_clip(&mut self, x: f64, y: f64, w: f64, h: f64) {
        let id = self.id();
        let _ = write!(
            self.defs,
            r#"<clipPath id="c{id}"><rect x="{x:.3}" y="{y:.3}" width="{w:.3}" height="{h:.3}"/></clipPath>"#
        );
        let _ = writeln!(self.body, r#"<g clip-path="url(#c{id})">"#);
    }

    /// The end of a clipped part.
    pub fn end_clip(&mut self) {
        self.body.push_str("</g>\n");
    }

    /// Text at (x, y), laid out as mathtext. Returns its bounds.
    pub fn text(&mut self, x: f64, y: f64, text: &str, style: &TextStyle) -> Bounds {
        let size = pt(style.size);
        let (l, w) = layout(text, size);
        let x0 = match style.ha {
            HAlign::Left => 0.0,
            HAlign::Center => -w / 2.0,
            HAlign::Right => -w,
        };
        let y0 = match style.va {
            VAlign::Baseline => 0.0,
            VAlign::Bottom => -l.descent,
            VAlign::Center => (l.ascent - l.descent) / 2.0,
            VAlign::Top => l.ascent,
        };
        if !text.is_empty() {
            self.write_runs(&l.runs, (x, y), (x0, y0), style);
        }
        // the rotated box
        let corners = [
            (x0, y0 - l.ascent),
            (x0 + w, y0 - l.ascent),
            (x0, y0 + l.descent),
            (x0 + w, y0 + l.descent),
        ];
        let (s, c) = (-style.rotation).to_radians().sin_cos();
        let rotated: Vec<(f64, f64)> = corners
            .iter()
            .map(|&(u, v)| (x + u * c - v * s, y + u * s + v * c))
            .collect();
        self.grow_points(&rotated, 0.0);
        bounds(&rotated)
    }

    /// The runs of a text, shifted by (x0, y0) and then rotated about (x, y).
    fn write_runs(
        &mut self,
        runs: &[Run],
        (x, y): (f64, f64),
        (x0, y0): (f64, f64),
        style: &TextStyle,
    ) {
        let _ = writeln!(
            self.body,
            r#"<g transform="translate({x:.3},{y:.3}) rotate({:.3})" fill="{}">"#,
            -style.rotation, style.color
        );
        for pass in [true, false] {
            // the halo first, under every run
            if pass && style.halo.is_none() {
                continue;
            }
            for run in runs {
                let face = match run.font {
                    Font::Regular => "",
                    Font::Italic => r#" font-style="oblique""#,
                    Font::Bold => r#" font-weight="bold""#,
                };
                let halo = match (pass, style.halo) {
                    (true, Some(hw)) => format!(
                        r#" stroke="white" stroke-width="{:.3}" stroke-linejoin="round" fill="white""#,
                        pt(hw)
                    ),
                    _ => String::new(),
                };
                let _ = writeln!(
                    self.body,
                    r#"<text x="{:.3}" y="{:.3}" font-family="DejaVu Sans" font-size="{:.3}"{face}{halo}>{}</text>"#,
                    x0 + run.x,
                    y0 + run.dy,
                    run.size,
                    escape(&run.text)
                );
            }
        }
        self.body.push_str("</g>\n");
    }

    /// Crop the figure to what was drawn, with `pad` inches around it (matplotlib's `bbox_inches="tight"`).
    pub fn tight(&mut self, pad: f64) {
        if let Some((l, t, r, b)) = self.extent {
            let p = pad * DPI;
            let (l, t, r, b) = (l - p, t - p, r + p, b + p);
            self.body = format!(
                "<g transform=\"translate({:.3},{:.3})\">\n{}</g>\n",
                -l, -t, self.body
            );
            self.width = r - l;
            self.height = b - t;
            self.extent = Some((0.0, 0.0, self.width, self.height));
        }
    }

    /// The figure as an SVG document (text as text, in DejaVu Sans).
    pub fn svg(&self) -> String {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.0}\" height=\"{h:.0}\" viewBox=\"0 0 {w:.3} {h:.3}\" xml:space=\"preserve\">\n<defs>{}</defs>\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n{}</svg>\n",
            self.defs,
            self.body,
            w = self.width,
            h = self.height,
        )
    }

    /// Save as SVG (text turned into outlines, so it looks the same everywhere), PNG or PDF, by the extension.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let options = usvg::Options {
            fontdb: font_database(),
            font_family: "DejaVu Sans".into(),
            ..usvg::Options::default()
        };
        let tree = usvg::Tree::from_str(&self.svg(), &options).map_err(|e| e.to_string())?;
        let bytes = match ext.as_str() {
            "svg" => {
                let options = usvg::WriteOptions {
                    indent: usvg::Indent::None,
                    attributes_indent: usvg::Indent::None,
                    coordinates_precision: 3,
                    ..usvg::WriteOptions::default()
                };
                tree.to_string(&options).into_bytes()
            }
            "png" => {
                let size = tree.size().to_int_size();
                let mut pixmap = tiny_skia::Pixmap::new(size.width(), size.height())
                    .ok_or("the figure has no area")?;
                resvg::render(
                    &tree,
                    tiny_skia::Transform::identity(),
                    &mut pixmap.as_mut(),
                );
                pixmap.encode_png().map_err(|e| e.to_string())?
            }
            "pdf" => svg2pdf::to_pdf(
                &tree,
                svg2pdf::ConversionOptions::default(),
                svg2pdf::PageOptions { dpi: DPI as f32 },
            )
            .map_err(|e| format!("{e:?}"))?,
            other => {
                return Err(format!(
                    "{}: unknown plot format '{other}' (png, svg or pdf)",
                    path.display()
                ))
            }
        };
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_text_layout() {
        // scripts stack at the same x; an accent adds no width; operators are spaced
        let (l, w) = layout(r"$\tilde{\chi}^{\pm}_{1}$", 10.0);
        let sup = l.runs.iter().find(|r| r.text == "±").unwrap();
        let sub = l.runs.iter().find(|r| r.text == "1").unwrap();
        assert_eq!(sup.x, sub.x);
        assert!(sup.dy < 0.0 && sub.dy > 0.0 && sup.size < 10.0);
        assert!(l.runs.iter().any(|r| r.text == "˜"));
        let chi = text_width("χ", Font::Italic, 10.0);
        assert!(w > chi && w < chi + 10.0);
        let (_, plain) = layout("a-b", 10.0);
        let (_, math) = layout("$a-b$", 10.0);
        assert!(math > plain);
    }
}
