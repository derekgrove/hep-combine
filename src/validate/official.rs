//! The eleven checks of CombineHarvester's `ValidateDatacards.py`, on the numbers CombineHarvester holds.
//!
//! The checks (`CombineTools/src/ValidationTools.cc`, `ValidateCards` and the functions it calls) look at
//! CombineHarvester's `Process` and `Systematic` objects, whose numbers are not the card's:
//! - a process read from a histogram has the histogram's integral as its rate, whatever the rate line says, and
//!   its shape normalised to 1 (`CombineHarvester::LoadShapes(Process*)`, `Process::set_shape`);
//! - a `shape` systematic's `value_u` / `value_d` are the integrals of its Up / Down histograms over the nominal's
//!   (when the nominal's integral is positive; otherwise the card's number and 0), and its Up / Down shapes are
//!   normalised to 1 (`Systematic::set_shapes`); `shape?` becomes `shape` when both histograms exist, else `lnN`;
//! - an `lnN` entry `k` has `value_u = k` and `value_d = 0`, an entry `d/u` has `value_d = d`, `value_u = u`
//!   (`CombineHarvester::ParseDatacard`), and entries of `0` or `1` are kept;
//! - `GetShape()` adds the processes as `TH1F`s, each its normalised shape with negative bins set to 0, scaled by its
//!   rate, the bin errors added in quadrature (`CombineHarvester::GetShapeInternal`); `GetRate()` sums the rates
//!   (`GetRateInternal`), both with every nuisance at its value (0, or a `param` line's mean);
//! - a histogram of an integer class (`TH1I`, ...) is taken like any other, so normalising it cuts every bin to a
//!   whole number, which empties it; `GetShape()` throws on such a process (`Process::ShapeAsTH1F` takes a `TH1F`
//!   or a `TH1D`), and the checks that do not call it go on with the emptied shape.
//!
//! This module reads the card as `CombineHarvester::ParseDatacard` does (not as Combine does: inline comments
//! are not stripped, a nuisance line of the wrong length is skipped, an `autoMCStats` line names one bin or `*`,
//! shapes paths are joined to the card's directory as written) and keeps those numbers. Where CombineHarvester
//! would throw, reading the card or summing its shapes in a check, the Python tool writes nothing; that is reported
//! as `officialToolStops` and the object is left out. Shapes from a RooWorkspace are not evaluated: such a process
//! makes the card a non-shape card, as in CombineHarvester, and its rate stays the card's (a `_norm` function in
//! the workspace is not applied).

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;

use hep_root::BinErrorOption;

use super::hists::{resolve, Fetched, Files, H};
use super::text::{ch_space, split, Word};
use super::{Finding, Options, Severity};
use crate::pyfmt::g;

/// One `shapes` line, as `HistMapping`.
struct Mapping {
    process: String,
    category: String,
    file: Option<PathBuf>,
    pattern: String,
    syst_pattern: String,
    fake: bool,
}

impl Mapping {
    fn is_hist(&self) -> bool {
        !self.pattern.is_empty() && !self.pattern.contains(':')
    }
    fn is_pdf(&self) -> bool {
        !self.pattern.is_empty() && self.pattern.contains(':')
    }
}

/// A `ch::Process`.
#[derive(Debug, Clone)]
pub struct Proc {
    pub bin: String,
    pub process: String,
    pub signal: bool,
    /// The histogram's integral for a histogram process, else the rate line's value.
    pub rate: f64,
    /// The histogram, normalised to 1 when its integral is positive.
    pub shape: Option<H>,
    /// From a RooWorkspace.
    pub pdf: bool,
    pub line: usize,
    pub columns: (usize, usize),
}

/// A `ch::Systematic` (one per entry of a nuisance line).
#[derive(Debug, Clone)]
pub struct Syst {
    pub name: String,
    pub kind: String,
    pub bin: String,
    pub process: String,
    pub signal: bool,
    pub value_u: f64,
    pub value_d: f64,
    pub scale: f64,
    pub asymm: bool,
    pub shape_u: Option<H>,
    pub shape_d: Option<H>,
    pub line: usize,
    pub columns: (usize, usize),
}

/// What CombineHarvester holds after `ParseDatacard`.
#[derive(Debug, Clone, Default)]
pub struct Ch {
    pub procs: Vec<Proc>,
    pub systs: Vec<Syst>,
    /// `GetAutoMCStatsBins()`.
    pub auto_bins: BTreeSet<String>,
    /// Parameter values set by `param` lines (their mean); every other parameter is 0.
    pub params: HashMap<String, f64>,
    /// Where CombineHarvester would throw.
    pub stops: Vec<Finding>,
}

impl Ch {
    /// `ValidateCards`'s `is_shape_card`: every process has a histogram and none a pdf.
    pub fn is_shape_card(&self) -> bool {
        self.procs.iter().all(|p| !p.pdf && p.shape.is_some())
    }

    fn matching<'a>(&'a self, p: &'a Proc) -> impl Iterator<Item = &'a Syst> + 'a {
        // `MatchingProcess`: bin, process and signal flag (the other fields are the same for one card)
        self.systs.iter().filter(move |s| s.bin == p.bin && s.process == p.process && s.signal == p.signal)
    }

    fn x(&self, name: &str) -> f64 {
        self.params.get(name).copied().unwrap_or(0.0)
    }

    /// `GetRate()` over `procs`.
    fn rate<'a>(&self, procs: impl Iterator<Item = &'a Proc>) -> f64 {
        let mut rate = 0.0;
        for p in procs {
            let mut p_rate = p.rate;
            for s in self.matching(p) {
                if s.kind == "rateParam" {
                    continue;
                }
                let x = self.x(&s.name);
                p_rate *= if s.asymm { log_kappa_for_x(x * s.scale, s.value_d, s.value_u) } else { s.value_u.powf(x * s.scale) };
            }
            rate += p_rate;
        }
        rate
    }

    /// `GetShape()` over `procs` (the processes with a histogram), as a `TH1F`; `None` when there is none. A
    /// process whose histogram is not a `TH1F` or a `TH1D` is left out and added to `refused`: `ShapeAsTH1F` throws
    /// on it.
    fn shape<'a>(&self, procs: impl Iterator<Item = &'a Proc>, refused: &RefCell<Vec<&'a Proc>>) -> Option<H> {
        let mut total: Option<H> = None;
        for p in procs {
            let Some(nominal) = &p.shape else { continue };
            if !nominal.class.real() {
                refused.borrow_mut().push(p);
                continue;
            }
            let mut p_rate = p.rate;
            let mut h = nominal.to_th1f();
            for s in self.matching(p) {
                if s.kind == "rateParam" {
                    continue;
                }
                let x = self.x(&s.name);
                if s.asymm {
                    p_rate *= log_kappa_for_x(x * s.scale, s.value_d, s.value_u);
                    if matches!(s.kind.as_str(), "shape" | "shapeN" | "shapeN2" | "shapeU") {
                        if let (Some(u), Some(d)) = (&s.shape_u, &s.shape_d) {
                            shape_diff(x * s.scale, &mut h, nominal, d, u, s.kind != "shapeN2");
                        }
                    }
                } else {
                    p_rate *= s.value_u.powf(x * s.scale);
                }
            }
            for b in 1..=h.nbins() {
                if h.content(b) < 0.0 {
                    h.set_content(b, 0.0);
                }
            }
            h.scale(p_rate);
            match &mut total {
                None => {
                    let mut t = h.clone();
                    t.reset();
                    t.add(&h);
                    total = Some(t);
                }
                Some(t) => {
                    t.add(&h);
                }
            }
        }
        total
    }
}

/// `CombineHarvester::logKappaForX`: the asymmetric log-normal factor at x (1 when a kappa is 0).
pub fn log_kappa_for_x(x: f64, k_low: f64, k_high: f64) -> f64 {
    if k_high == 0.0 || k_low == 0.0 {
        return 1.0;
    }
    if x.abs() >= 0.5 {
        return if x >= 0.0 { k_high.powf(x) } else { k_low.powf(-x) };
    }
    let (log_hi, log_lo) = (k_high.ln(), -k_low.ln());
    let (avg, halfdiff) = (0.5 * (log_hi + log_lo), 0.5 * (log_hi - log_lo));
    let twox = x + x;
    let twox2 = twox * twox;
    let alpha = 0.125 * twox * (twox2 * (3.0 * twox2 - 10.0) + 15.0);
    ((avg + alpha * halfdiff) * x).exp()
}

/// `CombineHarvester::smoothStepFunc`.
fn smooth_step(x: f64) -> f64 {
    if x.abs() >= 1.0 {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let x2 = x * x;
    0.125 * x * (x2 * (3.0 * x2 - 10.0) + 15.0)
}

/// `CombineHarvester::ShapeDiff` (TH1 version): the vertical morph of `target` at x, in float as the C++ does.
fn shape_diff(x: f64, target: &mut H, nom: &H, low: &H, high: &H, linear: bool) {
    let fx = smooth_step(x);
    for i in 1..=target.nbins() {
        let mut h = high.content(i) as f32;
        let mut l = low.content(i) as f32;
        let n = nom.content(i) as f32;
        if linear {
            let v = target.content(i) + 0.5 * x * (((h - l) as f64) + ((h + l) as f64 - 2.0 * n as f64) * fx);
            target.set_content(i, v);
        } else {
            let t = target.content(i) as f32;
            target.set_content(i, if t > 0.0 { t.ln() as f64 } else { -999.0 });
            h = if h > 0.0 && n > 0.0 { (h / n).ln() } else { 0.0 };
            l = if l > 0.0 && n > 0.0 { (l / n).ln() } else { 0.0 };
            let v = target.content(i) + 0.5 * x * (((h - l) as f64) + ((h + l) as f64) * fx);
            target.set_content(i, v);
            let e = target.content(i).exp();
            target.set_content(i, e);
        }
    }
}

/// `HistErrorsAreSqrtN(hist, rate)`: whether every non-empty bin of the shape scaled by `rate` has error² equal
/// to its |content| within 1e-6.
fn errors_are_sqrt_n(shape: &H, rate: f64) -> bool {
    let mut h = shape.clone();
    h.scale(rate);
    for i in 1..=h.nbins() {
        let content = h.content(i).abs();
        if content != 0.0 {
            let err2 = h.error(i).powi(2);
            if (content - err2).abs() > 1e-6 * content.max(err2) {
                return false;
            }
        }
    }
    true
}

fn iequals(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b)
}

/// C's `isspace`, which `boost::trim` strips.
fn c_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

/// A line of the card as `ParseDatacard` keeps it: trimmed, split at spaces and tabs.
struct ChLine {
    number: usize,
    words: Vec<Word>,
}

impl ChLine {
    fn w(&self, i: usize) -> &str {
        &self.words[i].text
    }
}

fn subst(pattern: &str, bin: &str, process: &str, mass: &str) -> String {
    pattern.replace("$CHANNEL", bin).replace("$BIN", bin).replace("$PROCESS", process).replace("$MASS", mass)
}

struct Reader<'a> {
    mappings: Vec<Mapping>,
    rules: Vec<(String, String)>,
    files: &'a mut Files,
    mass: String,
}

impl Reader<'_> {
    fn mapping(&self, process: &str, bin: &str) -> Result<usize, String> {
        resolve(&self.rules, process, bin).ok_or_else(|| format!("no shapes line for ({bin}, {process}): \"Valid mapping not found\""))
    }

    /// `GetClonedTH1` from the file of mapping `m`.
    fn th1(&mut self, m: usize, name: &str) -> Result<H, String> {
        let Some(path) = self.mappings[m].file.clone() else { return Err("\"Supplied ROOT file pointer is null\"".into()) };
        match self.files.get(&path, name) {
            Fetched::Hist(h) => Ok(h),
            Fetched::Missing | Fetched::NoFile(_) => Err(format!("\"TH1 {name} not found in {}\"", path.display())),
            Fetched::Unreadable(e) => Err(format!("{name} in {}: {e}", path.display())),
        }
    }

    /// `LoadShapes(Process*)`: the histogram, the rate set to its integral, the shape normalised.
    fn load_process(&mut self, p: &mut Proc) -> Result<(), String> {
        if self.mappings.is_empty() {
            return Ok(()); // "No mappings in this card, assuming FAKE"
        }
        let i = self.mapping(&p.process, &p.bin)?;
        let m = &self.mappings[i];
        if m.fake {
            return Ok(());
        }
        if m.is_pdf() {
            p.pdf = true;
            return Ok(());
        }
        if m.is_hist() {
            let name = subst(&m.pattern, &p.bin, &p.process, &self.mass);
            let mut h = self.th1(i, &name)?;
            p.rate = h.integral();
            if h.integral() > 0.0 {
                let c = 1.0 / h.integral();
                h.scale(c);
            }
            p.shape = Some(h);
        }
        Ok(())
    }

    /// `LoadShapes(Systematic*)` and `Systematic::set_shapes`.
    fn load_syst(&mut self, s: &mut Syst) -> Result<(), String> {
        let i = self.mapping(&s.process, &s.bin)?;
        let m = &self.mappings[i];
        let (is_hist, is_pdf) = (m.is_hist(), m.is_pdf());
        let nominal = subst(&m.pattern, &s.bin, &s.process, &self.mass);
        let p_s = subst(&m.syst_pattern, &s.bin, &s.process, &self.mass);
        if is_hist {
            let h = self.th1(i, &nominal)?;
            let mut u = self.th1(i, &p_s.replace("$SYSTEMATIC", &format!("{}Up", s.name)))?;
            let mut d = self.th1(i, &p_s.replace("$SYSTEMATIC", &format!("{}Down", s.name)))?;
            if h.integral() > 0.0 {
                s.value_u = u.integral() / h.integral();
                s.value_d = d.integral() / h.integral();
            }
            if u.integral() > 0.0 {
                let c = 1.0 / u.integral();
                u.scale(c);
            }
            if d.integral() > 0.0 {
                let c = 1.0 / d.integral();
                d.scale(c);
            }
            s.shape_u = Some(u);
            s.shape_d = Some(d);
            Ok(())
        } else if is_pdf {
            Ok(()) // RooDataHist / pdf variations: not evaluated here
        } else {
            Err("\"Resolved mapping is not of TH1 / RooAbsData type\"".into())
        }
    }
}

fn stop(line: usize, columns: Option<(usize, usize)>, what: String) -> Finding {
    let f = Finding::new(
        "officialToolStops",
        Severity::Warning,
        format!("CombineHarvester stops reading the card here ({what}), so ValidateDatacards.py writes no validation.json; this report leaves the object out"),
    )
    .line(line);
    match columns {
        Some(c) => f.columns(c),
        None => f,
    }
}

/// The card at `path` (text `text`) as `CombineHarvester::ParseDatacard` reads it, with `$MASS` = `mass`.
pub fn read(path: &str, text: &str, mass: &str, files: &mut Files) -> Ch {
    let mut ch = Ch::default();
    let lines: Vec<ChLine> = text
        .lines()
        .enumerate()
        .filter_map(|(i, raw)| {
            let lead = raw.chars().take_while(|&c| c_space(c)).count();
            let trimmed = raw.trim_matches(c_space);
            if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('-') {
                return None;
            }
            let words = split(trimmed, ch_space).into_iter().map(|w| Word { first: w.first + lead, last: w.last + lead, ..w }).collect();
            Some(ChLine { number: i + 1, words })
        })
        .collect();
    let dir = path.rfind('/').map(|i| &path[..i]);

    let mut reader = Reader { mappings: Vec::new(), rules: Vec::new(), files, mass: mass.to_string() };
    let mut shapes_lines: Vec<usize> = Vec::new();
    for l in &lines {
        let n = l.words.len();
        if n <= 1 || !iequals(l.w(0), "shapes") {
            continue;
        }
        if n >= 5 {
            // the file is joined to the card's directory as written, even when absolute
            let file = match dir {
                Some(d) => format!("{d}/{}", l.w(3)),
                None => l.w(3).to_string(),
            };
            reader.mappings.push(Mapping {
                process: l.w(1).into(),
                category: l.w(2).into(),
                file: Some(PathBuf::from(&file)),
                pattern: l.w(4).into(),
                syst_pattern: if n > 5 { l.w(5).into() } else { String::new() },
                fake: false,
            });
            shapes_lines.push(l.number);
        } else if n == 4 && iequals(l.w(3), "FAKE") {
            reader.mappings.push(Mapping { process: l.w(1).into(), category: l.w(2).into(), file: None, pattern: String::new(), syst_pattern: String::new(), fake: true });
            shapes_lines.push(l.number);
        }
    }
    reader.rules = reader.mappings.iter().map(|m| (m.process.clone(), m.category.clone())).collect();
    // a RooWorkspace mapping: CombineHarvester loads the workspace while reading the shapes lines
    for (k, m) in reader.mappings.iter().enumerate() {
        if !m.is_pdf() {
            continue;
        }
        let ws = &m.pattern[..m.pattern.rfind(':').unwrap()];
        let found = match &m.file {
            Some(path) => matches!(reader.files.get(path, ws), Fetched::Unreadable(_) | Fetched::Hist(_)),
            None => false,
        };
        if !found {
            ch.stops.push(stop(shapes_lines[k], None, format!("\"Workspace not found in file\" ({ws})")));
        }
    }

    let mut r: Option<usize> = None; // the rate line
    let mut bin_names: BTreeSet<String> = BTreeSet::new();
    let mut single_obs: Option<usize> = None;
    let number = |w: &Word| w.text.parse::<f64>().map_err(|_| format!("\"{}\" is not a number (boost::bad_lexical_cast)", w.text));
    for i in 0..lines.len() {
        let l = &lines[i];
        let n = l.words.len();
        if n <= 1 {
            continue;
        }
        if i >= 1 && iequals(l.w(0), "observation") && iequals(lines[i - 1].w(0), "bin") && n == lines[i - 1].words.len() {
            for p in 1..n {
                if let Err(e) = number(&l.words[p]) {
                    ch.stops.push(stop(l.number, Some(l.words[p].columns()), e));
                    continue;
                }
                let bin = lines[i - 1].w(p).to_string();
                if let Err(e) = load_observation(&mut reader, &bin) {
                    ch.stops.push(stop(l.number, Some(l.words[p].columns()), e));
                }
            }
        }
        if iequals(l.w(0), "observation") && (i == 0 || !iequals(lines[i - 1].w(0), "bin")) && n == 2 && single_obs.is_none() {
            single_obs = Some(i);
        }
        if i >= 3
            && iequals(l.w(0), "rate")
            && iequals(lines[i - 1].w(0), "process")
            && iequals(lines[i - 2].w(0), "process")
            && iequals(lines[i - 3].w(0), "bin")
            && n == lines[i - 1].words.len()
            && n == lines[i - 2].words.len()
            && n == lines[i - 3].words.len()
        {
            for p in 1..n {
                let bin = lines[i - 3].w(p).to_string();
                bin_names.insert(bin.clone());
                let Some((process, signal)) = process_of(&lines[i - 2], &lines[i - 1], p) else {
                    ch.stops.push(stop(lines[i - 1].number, Some(lines[i - 1].words[p].columns()), "a process index that is not an integer".into()));
                    continue;
                };
                let rate = match number(&l.words[p]) {
                    Ok(v) => v,
                    Err(e) => {
                        ch.stops.push(stop(l.number, Some(l.words[p].columns()), e));
                        continue;
                    }
                };
                let mut proc = Proc { bin, process, signal, rate, shape: None, pdf: false, line: l.number, columns: l.words[p].columns() };
                match reader.load_process(&mut proc) {
                    Ok(()) => ch.procs.push(proc),
                    Err(e) => ch.stops.push(stop(l.number, Some(l.words[p].columns()), e)),
                }
            }
            r = Some(i);
            continue;
        }
        let Some(r) = r else { continue };
        let kind = l.w(1);
        if n >= 4 && iequals(kind, "param") {
            // boost::lexical_cast of the mean, the sigma (or both halves of `d/u`) and a `[lo,hi]` range
            let mut words: Vec<(&Word, String)> = vec![(&l.words[2], l.w(2).to_string())];
            match l.w(3).split_once('/') {
                Some((d, u)) => words.extend([(&l.words[3], d.to_string()), (&l.words[3], u.to_string())]),
                None => words.push((&l.words[3], l.w(3).to_string())),
            }
            if n >= 5 {
                let tokens: Vec<&str> = l.w(4).split(['[', ']', ',']).collect();
                if tokens.len() == 4 {
                    words.extend([(&l.words[4], tokens[1].to_string()), (&l.words[4], tokens[2].to_string())]);
                }
            }
            match words.iter().find(|(_, t)| t.parse::<f64>().is_err()) {
                Some((w, t)) => ch.stops.push(stop(l.number, Some(w.columns()), format!("\"{t}\" is not a number (boost::bad_lexical_cast)"))),
                None => {
                    ch.params.insert(l.w(0).to_string(), l.w(2).parse::<f64>().unwrap());
                }
            }
            continue;
        }
        if n >= 5 && iequals(kind, "rateParam") {
            continue;
        }
        if n >= 4 && iequals(kind, "group") {
            continue;
        }
        if n >= 3 && iequals(kind, "autoMCStats") {
            // the threshold is cast to double, the optional flags to int, once per bin it applies to
            let applies = l.w(0) != "*" || !bin_names.is_empty();
            let bad = (2..n.min(5)).find(|&k| if k == 2 { l.w(k).parse::<f64>().is_err() } else { l.w(k).parse::<i32>().is_err() });
            if let (true, Some(k)) = (applies, bad) {
                ch.stops.push(stop(l.number, Some(l.words[k].columns()), format!("\"{}\" is not a number (boost::bad_lexical_cast)", l.w(k))));
                continue;
            }
            if l.w(0) == "*" {
                ch.auto_bins.extend(bin_names.iter().cloned());
            } else {
                ch.auto_bins.insert(l.w(0).to_string());
            }
            continue;
        }
        let rate_line = &lines[r];
        if n - 1 != rate_line.words.len() {
            continue; // not a nuisance line for CombineHarvester: skipped without a word
        }
        if !["shape", "shape?", "shapeN", "shapeN2", "shapeU", "lnN", "lnU"].contains(&kind) {
            if l.words[2..].iter().any(|w| w.text != "-") {
                ch.stops.push(stop(l.number, Some(l.words[1].columns()), format!("\"Systematic type {kind} not supported\"")));
            }
            continue;
        }
        for p in 2..n {
            let word = &l.words[p];
            if word.text == "-" {
                continue;
            }
            let bin = lines[r - 3].w(p - 1).to_string();
            let Some((process, signal)) = process_of(&lines[r - 2], &lines[r - 1], p - 1) else { continue };
            let mut s = Syst {
                name: l.w(0).to_string(),
                kind: kind.to_string(),
                bin,
                process,
                signal,
                value_u: 0.0,
                value_d: 0.0,
                scale: 1.0,
                asymm: false,
                shape_u: None,
                shape_d: None,
                line: l.number,
                columns: word.columns(),
            };
            let parsed = match word.text.split_once('/') {
                Some((d, u)) => d.parse::<f64>().and_then(|d| u.parse::<f64>().map(|u| (d, u, true))),
                None => word.text.parse::<f64>().map(|u| (0.0, u, false)),
            };
            let Ok((d, u, asymm)) = parsed else {
                ch.stops.push(stop(l.number, Some(word.columns()), format!("\"{}\" is not a number (boost::bad_lexical_cast)", word.text)));
                continue;
            };
            (s.value_d, s.value_u, s.asymm) = (d, u, asymm);
            let shape_kind = matches!(kind, "shape" | "shapeN" | "shapeN2" | "shapeU");
            if shape_kind {
                let Ok(scale) = word.text.parse::<f64>() else {
                    ch.stops.push(stop(l.number, Some(word.columns()), format!("\"{}\" is not a number (boost::bad_lexical_cast)", word.text)));
                    continue;
                };
                s.scale = scale;
                if let Err(e) = reader.load_syst(&mut s) {
                    ch.stops.push(stop(l.number, Some(word.columns()), e));
                    continue;
                }
            } else if kind == "shape?" {
                let loaded = reader.load_syst(&mut s);
                if loaded.is_err() || s.shape_u.is_none() || s.shape_d.is_none() {
                    s.kind = "lnN".into();
                    s.shape_u = None;
                    s.shape_d = None;
                    (s.value_d, s.value_u) = (d, u);
                } else {
                    s.kind = "shape".into();
                    match word.text.parse::<f64>() {
                        Ok(scale) => s.scale = scale,
                        Err(_) => {
                            ch.stops.push(stop(l.number, Some(word.columns()), format!("\"{}\" is not a number (boost::bad_lexical_cast)", word.text)));
                            continue;
                        }
                    }
                }
            }
            if matches!(s.kind.as_str(), "shape" | "shapeN" | "shapeN2" | "shapeU") {
                s.asymm = true;
            }
            ch.systs.push(s);
        }
    }
    if let Some(i) = single_obs {
        let l = &lines[i];
        if bin_names.len() == 1 {
            let bin = bin_names.iter().next().unwrap().clone();
            if let Err(e) = load_observation(&mut reader, &bin) {
                ch.stops.push(stop(l.number, Some(l.words[1].columns()), e));
            }
        } else {
            ch.stops.push(stop(l.number, None, "\"Input card specifies a single observation entry without a bin, but multiple bins defined elsewhere\"".into()));
        }
    }
    ch
}

/// `LoadShapes(Observation*)`, for what it can throw.
fn load_observation(reader: &mut Reader, bin: &str) -> Result<(), String> {
    if reader.mappings.is_empty() {
        return Ok(());
    }
    let i = resolve(&reader.rules, "data_obs", bin).ok_or_else(|| format!("no shapes line for ({bin}, data_obs): \"Valid mapping not found\""))?;
    let m = &reader.mappings[i];
    if m.fake || !m.is_hist() {
        return Ok(());
    }
    let name = subst(&m.pattern, bin, "data_obs", &reader.mass);
    reader.th1(i, &name).map(|_| ())
}

/// The process name and signal flag of column `p`: the first process line as indices if they are integers, else
/// the second (as `ParseDatacard`).
fn process_of(first: &ChLine, second: &ChLine, p: usize) -> Option<(String, bool)> {
    match first.w(p).parse::<i32>() {
        Ok(id) => Some((second.w(p).to_string(), id <= 0)),
        Err(_) => second.w(p).parse::<i32>().ok().map(|id| (first.w(p).to_string(), id <= 0)),
    }
}

fn pct(x: f64) -> String {
    format!("{}%", g(100.0 * x, 4))
}

fn syst_finding(rule: &'static str, severity: Severity, s: &Syst, message: String) -> Finding {
    Finding::new(rule, severity, message).channel(&s.bin).process(&s.process).nuisance(&s.name).line(s.line).columns(s.columns)
}

/// The eleven checks of `ValidateCards`, with its thresholds from `o`.
pub fn checks(ch: &Ch, o: &Options) -> Vec<Finding> {
    let mut out = Vec::new();
    let bins: BTreeSet<&str> = ch.procs.iter().map(|p| p.bin.as_str()).collect();
    // the processes GetShape() throws on, in the order the checks come to them
    let refused = RefCell::new(Vec::new());
    let backgrounds = |b: &str| ch.shape(ch.procs.iter().filter(move |p| p.bin == b && !p.signal), &refused);

    if ch.is_shape_card() {
        // ValidateShapeUncertaintyDirection
        for s in ch.systs.iter().filter(|s| s.kind == "shape") {
            let (u, d) = (s.value_u, s.value_d);
            if (u > 1.0 && d > 1.0) || (u < 1.0 && d < 1.0) {
                let way = if u > 1.0 { "raise" } else { "lower" };
                out.push(
                    syst_finding("uncertVarySameDirect", Severity::Warning, s, format!("{}: Up and Down both {way} the yield of {} in {} (x{} and x{})", s.name, s.process, s.bin, g(u, 4), g(d, 4)))
                        .number("value_u", u)
                        .number("value_d", d),
                );
            }
        }
        // CheckSizeOfShapeEffect
        for s in ch.systs.iter().filter(|s| s.kind == "shape") {
            let (Some(hu), Some(hd)) = (&s.shape_u, &s.shape_d) else { continue };
            let Some(mut nom) = ch.shape(ch.procs.iter().filter(|p| p.bin == s.bin && p.process == s.process), &refused) else { continue };
            let c = 1.0 / nom.integral();
            nom.scale(c);
            let diff = |h: &H| {
                let mut total = 0.0;
                for i in 1..=h.nbins() {
                    let (a, b) = (h.content(i), nom.content(i));
                    if a.abs() + b.abs() > 0.0 {
                        total += 2.0 * (a - b).abs() / (a.abs() + b.abs());
                    }
                }
                total
            };
            let (du, dd) = (diff(hu), diff(hd));
            if hu.nbins() == 1 {
                out.push(
                    syst_finding("smallShapeEff1bin", Severity::Info, s, format!("{}: a shape uncertainty on the one-bin template of {} in {}; an lnN does the same", s.name, s.process, s.bin))
                        .number("diff_u", du)
                        .number("diff_d", dd),
                );
            } else if du < 0.001 && dd < 0.001 {
                out.push(
                    syst_finding(
                        "smallShapeEff",
                        Severity::Warning,
                        s,
                        format!("{}: no genuine shape effect on {} in {} (summed relative differences to the nominal {} and {}, both below 0.001); an lnN would do", s.name, s.process, s.bin, g(du, 3), g(dd, 3)),
                    )
                    .number("diff_u", du)
                    .number("diff_d", dd),
                );
            }
        }
        // ValidateShapeTemplates
        for s in ch.systs.iter().filter(|s| s.kind == "shape" && (s.value_u - s.value_d).abs() < 0.0000001) {
            let (Some(hu), Some(hd)) = (&s.shape_u, &s.shape_d) else { continue };
            let same = (1..=hu.nbins()).all(|i| {
                let (a, b) = (hu.content(i), hd.content(i));
                !(a.abs() + b.abs() > 0.0 && 2.0 * (a - b).abs() / (a.abs() + b.abs()) > 0.001)
            });
            if same {
                out.push(
                    syst_finding("uncertTemplSame", Severity::Warning, s, format!("{}: the Up and Down templates of {} in {} are identical (x{} both)", s.name, s.process, s.bin, g(s.value_u, 4)))
                        .number("value_u", s.value_u)
                        .number("value_d", s.value_d),
                );
            }
        }
        // CheckEmptyBins
        for &b in &bins {
            let Some(total) = backgrounds(b) else { continue };
            for i in 1..=total.nbins() {
                if total.content(i) <= 0.0 {
                    out.push(Finding::new("emptyBkgBin", Severity::Warning, format!("bin {i} of {b} has no background")).channel(b).bin(i).integer("bin", i as i64));
                }
            }
        }
        // CheckBinErrors, on the bins of autoMCStats lines
        for p in ch.procs.iter().filter(|p| ch.auto_bins.contains(&p.bin)) {
            let Some(shape) = &p.shape else { continue };
            let (kind, message) = if shape.error_option != BinErrorOption::Normal {
                let option = if shape.error_option == BinErrorOption::Poisson { "TH1::kPoisson" } else { "TH1::kPoisson2" };
                (
                    format!("BinErrorOption={option}"),
                    format!("the histogram of {} in {} is set to give Poisson intervals as its bin errors ({option}), not TH1::kNormal: autoMCStats needs sqrt(sum of w^2)", p.process, p.bin),
                )
            } else if shape.cells.len() >= 3 && shape.sumw2.is_none() {
                ("NoSumw2Defined".to_string(), format!("the histogram of {} in {} has no sums of squared weights (Sumw2): autoMCStats takes its errors from them", p.process, p.bin))
            } else if errors_are_sqrt_n(shape, p.rate) {
                (
                    "BinErrorIsSqrtN".to_string(),
                    format!("the bin errors of {} in {} are sqrt(N) of the yields, not sqrt(sum of w^2): autoMCStats would use Poisson errors of the weighted yields", p.process, p.bin),
                )
            } else {
                continue;
            };
            out.push(Finding::new("binErrorIsNotSumw2", Severity::Warning, message).channel(&p.bin).process(&p.process).line(p.line).columns(p.columns).text("error", &kind));
        }
        for b in bins.iter().filter(|b| ch.auto_bins.contains(**b)) {
            let Some(total) = backgrounds(b) else { continue };
            for i in 1..=total.nbins() {
                let content = total.content(i);
                if content != 0.0 {
                    let rel = total.error(i) / content;
                    if rel > o.report_bin_err_over {
                        out.push(
                            Finding::new("largeBinError", Severity::Warning, format!("bin {i} of {b}: the background's relative MC error is {} (above {})", g(rel, 3), g(o.report_bin_err_over, 3)))
                                .channel(b)
                                .bin(i)
                                .integer("bin", i as i64)
                                .number("relative_error", rel),
                        );
                    }
                }
            }
        }
    }

    // GetShape() threw on these (once is enough for the tool; each is said here)
    let mut said = BTreeSet::new();
    for p in refused.into_inner() {
        let Some(shape) = p.shape.as_ref().filter(|_| said.insert((p.line, p.columns))) else { continue };
        out.push(
            Finding::new(
                "officialToolStops",
                Severity::Warning,
                format!(
                    "the histogram of {} in {} is a {}: CombineHarvester takes it, cuts it to whole numbers when it normalises it, and stops when a check needs it as a TH1F (\"TH1 shape is not a TH1F or a TH1D\"), so ValidateDatacards.py writes no validation.json; this report leaves the process out of the sums of shapes",
                    p.process,
                    p.bin,
                    shape.class.name()
                ),
            )
            .channel(&p.bin)
            .process(&p.process)
            .line(p.line)
            .columns(p.columns),
        );
    }

    // CheckEmptyShapes
    let empty: Vec<&Proc> = ch.procs.iter().filter(|p| p.rate == 0.0).collect();
    for p in &empty {
        out.push(Finding::new("emptyProcessShape", Severity::Warning, format!("{} in {} has zero yield", p.process, p.bin)).channel(&p.bin).process(&p.process).line(p.line).columns(p.columns));
    }
    let of_empty = |s: &Syst| empty.iter().any(|p| p.bin == s.bin && p.process == s.process && p.signal == s.signal);
    for s in ch.systs.iter().filter(|s| !of_empty(s) && s.kind == "shape" && (s.value_u == 0.0 || s.value_d == 0.0)) {
        let which = match (s.value_u == 0.0, s.value_d == 0.0) {
            (true, true) => "Up and Down templates",
            (true, false) => "Up template",
            _ => "Down template",
        };
        out.push(
            syst_finding("emptySystematicShape", Severity::Warning, s, format!("{}: the {which} of {} in {} is empty, the nominal is not", s.name, s.process, s.bin))
                .number("value_u", s.value_u)
                .number("value_d", s.value_d),
        );
    }
    // CheckNormEff: both sides for shape, only value_u for lnN
    let t = o.check_uncert_over;
    for s in ch.systs.iter().filter(|s| !of_empty(s)) {
        let large = (s.kind == "shape" && ((s.value_u - 1.0).abs() > t || (s.value_d - 1.0).abs() > t)) || (s.kind == "lnN" && (s.value_u - 1.0).abs() > t);
        if large {
            let effect = if s.kind == "shape" { format!("x{} (Up) and x{} (Down)", g(s.value_u, 4), g(s.value_d, 4)) } else { format!("x{}", g(s.value_u, 4)) };
            out.push(
                syst_finding("largeNormEff", Severity::Warning, s, format!("{} changes the yield of {} in {} by more than {}: {effect}", s.name, s.process, s.bin, pct(t)))
                    .number("value_u", s.value_u)
                    .number("value_d", s.value_d),
            );
        }
    }
    // CheckSmallSignals
    for &b in &bins {
        let signals: Vec<&Proc> = ch.procs.iter().filter(|p| p.bin == b && p.signal).collect();
        let total = ch.rate(signals.iter().copied());
        let names: BTreeSet<&str> = signals.iter().map(|p| p.process.as_str()).collect();
        for name in names {
            let rate = ch.rate(signals.iter().copied().filter(|p| p.process == name));
            if rate < o.report_sig_under * total {
                let first = signals.iter().find(|p| p.process == name).unwrap();
                out.push(
                    Finding::new("smallSignalProc", Severity::Info, format!("signal {name} has {} of the {} signal events in {b} (below {})", g(rate, 4), g(total, 4), pct(o.report_sig_under)))
                        .channel(b)
                        .process(name)
                        .line(first.line)
                        .columns(first.columns)
                        .number("sigrate_tot", total)
                        .number("procrate", rate),
                );
            }
        }
    }
    out
}
