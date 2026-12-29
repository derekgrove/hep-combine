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
//! - `bin_set()` is the bins of the observations, the processes and the systematics, and `GetShape()` over no
//!   process at all returns a default `TH1F`, which has one bin with nothing in it: a channel of a shape card
//!   without a background histogram gets an `emptyBkgBin` for bin 1; so does every channel of a card whose
//!   process block CombineHarvester does not recognise (it then holds no process, and a card with no process
//!   passes for a shape card).
//!
//! This module reads the card as `CombineHarvester::ParseDatacard` does (not as Combine does: inline comments
//! are not stripped, the `bin`, `process`, `process` and `rate` lines are the process block only when all four have
//! the same number of words, a nuisance line of the wrong length is skipped, an `autoMCStats` line names one bin
//! or `*`, shapes paths are joined to the card's directory as written, the file of a `rateParam` or `extArg` taken
//! from a workspace is opened from the working directory) and keeps those numbers. Where CombineHarvester would
//! throw or crash, reading the card or summing its shapes in a check, the Python tool writes nothing; that is
//! reported as `officialToolStops` and the object is left out. What it does with a formula `rateParam` and with an
//! object imported from a workspace was observed on ROOT 6.34: `RooWorkspace::argSet` throws there on a name the
//! workspace does not have, where older versions only print an error.
//!
//! A RooWorkspace is read with hep-root's RooFit reader, which lists what it holds (nodes and their classes,
//! variables with their values and ranges, datasets with their sums of entries) and evaluates nothing; whether a
//! class is a `RooAbsReal`, a `RooAbsPdf` or a `RooDataHist` is told from the base classes the file's streamer infos
//! give. A process whose shape is in one makes the card a non-shape card, as in CombineHarvester
//! (`LoadShapes(Process*)`): a dataset of the object's name sets its rate to the sum of entries; otherwise the
//! object (any `RooAbsReal`; a missing one is allowed) is its pdf and the rate line's value stays; then a function
//! `<object>_norm` (the systematics pattern instead, for a pdf whose shapes line has one) normalises it, and
//! `Process::rate()` multiplies by its value: a `RooRealVar`'s, as the last `param` or `rateParam` line of its name
//! left it (`Parameter::set_val`, clipped to the range by `RooRealVar::setVal`). A `shape` systematic takes
//! `value_u` / `value_d` from three `RooDataHist`s of the systematics pattern's workspace (`Systematic::set_data`).
//! `data_obs` must be a dataset of the workspace (`RooWorkspace::data`, which does not see embedded datasets), and
//! a `rateParam` or `extArg` taken from a workspace must be a node it owns (`RooWorkspace::arg`). What would have to
//! be evaluated (a normalisation that is a function, a pdf that is a function of the observable, whose integral
//! `Process::rate()` takes) or what hep-root does not read is a `workspaceNotEvaluated` finding naming the reason,
//! and the checks that need the number are skipped. Each of these was compared with `ValidateDatacards.py` on a
//! card written for it.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use hep_root::BinErrorOption;

use hep_root::Node;

use super::hists::{resolve, Class, Fetched, Files, Ws, WsRead, H};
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
    /// `Process::rate()`: the histogram's integral for a histogram process, a dataset's sum of entries for one in a
    /// RooWorkspace, else the rate line's value; times the value of the `_norm` variable when the workspace has one.
    pub rate: f64,
    /// Why the rate CombineHarvester gets is not known here (something in a RooWorkspace that hep-root does not read,
    /// or that would have to be evaluated); `None` when it is.
    pub unknown: Option<String>,
    /// The histogram, normalised to 1 when its integral is positive.
    pub shape: Option<H>,
    /// From a RooWorkspace.
    pub pdf: bool,
    /// The `RooRealVar` that normalises it (`<object>_norm`): its name, value and range. A `param` or `rateParam`
    /// line of that name sets it later (`Parameter::set_val`, which `RooRealVar::setVal` clips to the range).
    pub norm: Option<(String, f64, f64, f64)>,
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
    /// Why `value_u` / `value_d` are not known here (the sums of entries of RooDataHists hep-root cannot work out,
    /// or a workspace it does not read); `None` when they are.
    pub unknown: Option<String>,
    pub line: usize,
    pub columns: (usize, usize),
}

/// What CombineHarvester holds after `ParseDatacard`.
#[derive(Debug, Clone, Default)]
pub struct Ch {
    pub procs: Vec<Proc>,
    pub systs: Vec<Syst>,
    /// The bin of each `Observation`.
    pub obs_bins: Vec<String>,
    /// `GetAutoMCStatsBins()`.
    pub auto_bins: BTreeSet<String>,
    /// Parameter values set by `param` lines (their mean); every other parameter is 0.
    pub params: HashMap<String, f64>,
    /// A `param` line was read. Its `Systematic` has no bin, so `bin_set()` has the empty name among the bins.
    pub param_bin: bool,
    /// Where CombineHarvester would throw or crash.
    pub stops: Vec<Finding>,
    /// Where CombineHarvester reads the card differently from Combine, without stopping, and what of a RooWorkspace
    /// could not be read or evaluated here.
    pub notes: Vec<Finding>,
}

impl Ch {
    /// `ValidateCards`'s `is_shape_card`: every process has a histogram and none a pdf (so a card with no process
    /// at all is one).
    pub fn is_shape_card(&self) -> bool {
        self.procs.iter().all(|p| !p.pdf && p.shape.is_some())
    }

    /// `bin_set()`: the bins of the observations, the processes and the systematics. A `param` line is a
    /// systematic without a bin, which makes the empty name one of them.
    fn bin_set(&self) -> BTreeSet<&str> {
        let systs = self.systs.iter().map(|s| s.bin.as_str());
        let of_params = self.param_bin.then_some("");
        self.obs_bins
            .iter()
            .map(String::as_str)
            .chain(self.procs.iter().map(|p| p.bin.as_str()))
            .chain(systs)
            .chain(of_params)
            .collect()
    }

    fn matching<'a>(&'a self, p: &'a Proc) -> impl Iterator<Item = &'a Syst> + 'a {
        // `MatchingProcess`: bin, process and signal flag (the other fields are the same for one card)
        self.systs
            .iter()
            .filter(move |s| s.bin == p.bin && s.process == p.process && s.signal == p.signal)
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
                p_rate *= if s.asymm {
                    log_kappa_for_x(x * s.scale, s.value_d, s.value_u)
                } else {
                    s.value_u.powf(x * s.scale)
                };
            }
            rate += p_rate;
        }
        rate
    }

    /// `GetShape()` over `procs` (the processes with a histogram), as a `TH1F`; `None` when nothing was summed,
    /// where CombineHarvester returns a default `TH1F` (see [`default_th1f`]). A process whose histogram is not a
    /// `TH1F` or a `TH1D` is left out and added to `refused`: `ShapeAsTH1F` throws on it.
    fn shape<'a>(
        &self,
        procs: impl Iterator<Item = &'a Proc>,
        refused: &RefCell<Vec<&'a Proc>>,
    ) -> Option<H> {
        let mut total: Option<H> = None;
        for p in procs {
            let Some(nominal) = &p.shape else { continue };
            if !nominal.class.real_1d() {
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

/// `TH1F()`, what `GetShape()` returns when it summed no process: one bin from 0 to 1 with nothing in it.
fn default_th1f() -> H {
    H::from_bins(Class::F, &[0.0], None)
}

/// `CombineHarvester::logKappaForX`: the asymmetric log-normal factor at x (1 when a kappa is 0).
pub fn log_kappa_for_x(x: f64, k_low: f64, k_high: f64) -> f64 {
    if k_high == 0.0 || k_low == 0.0 {
        return 1.0;
    }
    if x.abs() >= 0.5 {
        return if x >= 0.0 {
            k_high.powf(x)
        } else {
            k_low.powf(-x)
        };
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
            let v = target.content(i)
                + 0.5 * x * (((h - l) as f64) + ((h + l) as f64 - 2.0 * n as f64) * fx);
            target.set_content(i, v);
        } else {
            let t = target.content(i) as f32;
            target.set_content(i, if t > 0.0 { t.ln() as f64 } else { -999.0 });
            h = if h > 0.0 && n > 0.0 {
                (h / n).ln()
            } else {
                0.0
            };
            l = if l > 0.0 && n > 0.0 {
                (l / n).ln()
            } else {
                0.0
            };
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
    pattern
        .replace("$CHANNEL", bin)
        .replace("$BIN", bin)
        .replace("$PROCESS", process)
        .replace("$MASS", mass)
}

/// What follows the last `:` of a workspace pattern (`HistMapping::WorkspaceObj`), the whole when there is none.
fn object(pattern: &str) -> &str {
    pattern.rfind(':').map_or(pattern, |at| &pattern[at + 1..])
}

/// `RooWorkspace::function(name)`: the node of that name if it is a `RooAbsReal` (a pdf, a function, a variable;
/// not a category). `Err` when the file does not describe its class far enough to tell.
fn function<'w>(w: &'w Ws, name: &str) -> Result<Option<&'w Node>, String> {
    let Some(n) = w.arg(name) else {
        return Ok(None);
    };
    match w.is_a(&n.class_name, "RooAbsReal") {
        Some(real) => Ok(real.then_some(n)),
        None => Err(format!(
            "the class {} of {name} is not described in the file",
            n.class_name
        )),
    }
}

struct Reader<'a> {
    mappings: Vec<Mapping>,
    rules: Vec<(String, String)>,
    files: &'a mut Files,
    mass: String,
    /// The channels whose observation was loaded from a workspace's dataset so far (`FindMatchingData`).
    obs_ws_bins: BTreeSet<String>,
}

impl Reader<'_> {
    fn mapping(&self, process: &str, bin: &str) -> Result<usize, String> {
        resolve(&self.rules, process, bin).ok_or_else(|| {
            format!("no shapes line for ({bin}, {process}): \"Valid mapping not found\"")
        })
    }

    /// `GetClonedTH1` from the file of mapping `m`.
    fn th1(&mut self, m: usize, name: &str) -> Result<H, String> {
        let Some(path) = self.mappings[m].file.clone() else {
            return Err("\"Supplied ROOT file pointer is null\"".into());
        };
        match self.files.get(&path, name) {
            Fetched::Hist(h) => Ok(h),
            Fetched::Missing | Fetched::NoFile(_) => {
                Err(format!("\"TH1 {name} not found in {}\"", path.display()))
            }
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
            self.load_ws_process(i, p);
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

    /// The workspace mapping `m` loaded at its shapes line (`mapping.ws`, or `mapping.sys_ws` for `syst`); `None`
    /// when there was none (CombineHarvester stopped there, which is said at that line).
    fn ws(&mut self, m: usize, syst: bool) -> Option<WsRead> {
        let mapping = &self.mappings[m];
        let pattern = if syst {
            &mapping.syst_pattern
        } else {
            &mapping.pattern
        };
        let name = pattern.rfind(':').map(|at| pattern[..at].to_string())?;
        let path = mapping.file.clone()?;
        self.files.workspace(&path, &name).ok().flatten()
    }

    /// `LoadShapes(Process*)` for a RooWorkspace mapping: a dataset of the object's name gives the rate (its sum
    /// of entries), else a function (any `RooAbsReal`) of that name is the pdf and the rate line's value stays,
    /// else nothing is found, which CombineHarvester allows (`allow-missing-shapes`). Then the normalisation: a
    /// function `<object>_norm` (the systematics pattern instead, for a pdf with one) multiplies the rate.
    fn load_ws_process(&mut self, m: usize, p: &mut Proc) {
        let Some(read) = self.ws(m, false) else {
            return;
        };
        let w = match read.as_ref() {
            Ok(w) => w,
            Err(e) => {
                p.unknown = Some(format!("hep-root does not read the workspace ({e})"));
                return;
            }
        };
        let mapping = &self.mappings[m];
        let pattern = subst(&mapping.pattern, &p.bin, &p.process, &self.mass);
        let obj = object(&pattern);
        let data = w.data(obj);
        if let Some(d) = data {
            match d.sum_entries {
                Some(sum) => p.rate = sum,
                None => {
                    p.unknown = Some(format!(
                        "{obj} is a {} whose sum of entries hep-root does not work out",
                        d.class_name
                    ))
                }
            }
        } else {
            match function(w, obj) {
                Err(e) => p.unknown = Some(e),
                // a function that is not a pdf, with the observable of the channel's data as a server: its rate is
                // multiplied by its integral over the observable (`Process::rate`). A RooRealVar has no servers; of
                // another function, what hep-root reads does not say whether the observable is one
                Ok(Some(n))
                    if self.obs_ws_bins.contains(&p.bin)
                        && w.is_a(&n.class_name, "RooAbsPdf") != Some(true)
                        && n.class_name != "RooRealVar" =>
                {
                    p.unknown = Some(format!("{obj} is a {}, not a pdf: if the observable is one of its servers, CombineHarvester multiplies the rate by its integral over the observable, which is not evaluated here", n.class_name));
                }
                Ok(_) => {}
            }
        }
        let norm = if data.is_none() && !mapping.syst_pattern.is_empty() {
            object(&subst(
                &mapping.syst_pattern,
                &p.bin,
                &p.process,
                &self.mass,
            ))
            .to_string()
        } else {
            format!("{obj}_norm")
        };
        match function(w, &norm) {
            Err(e) => {
                p.unknown.get_or_insert(e);
            }
            Ok(Some(n)) => match w.w.variable(&norm).filter(|_| n.class_name == "RooRealVar") {
                Some(v) => p.norm = Some((norm, v.value, v.min, v.max)),
                None => {
                    p.unknown.get_or_insert(format!(
                        "its normalisation {norm} is a {}, whose value is not evaluated here",
                        n.class_name
                    ));
                }
            },
            Ok(None) => {}
        }
    }

    /// `LoadShapes(Systematic*)` for a RooWorkspace mapping: the nominal and the Up and Down objects are looked up
    /// in the workspace of the systematics pattern (none without one); three `RooDataHist`s set `value_u` and
    /// `value_d` to the Up and Down sums of entries over the nominal's (when that is positive). Three functions,
    /// or anything missing (allowed), leave the card's numbers.
    fn load_ws_syst(&mut self, m: usize, nominal: &str, s: &mut Syst) {
        if self.mappings[m].syst_pattern.is_empty() {
            return;
        }
        let Some(read) = self.ws(m, true) else { return };
        let w = match read.as_ref() {
            Ok(w) => w,
            Err(e) => {
                s.unknown = Some(format!(
                    "hep-root does not read the workspace of its Up and Down shapes ({e})"
                ));
                return;
            }
        };
        let p_s = subst(
            object(&self.mappings[m].syst_pattern),
            &s.bin,
            &s.process,
            &self.mass,
        );
        let names = [
            object(nominal).to_string(),
            p_s.replace("$SYSTEMATIC", &format!("{}Up", s.name)),
            p_s.replace("$SYSTEMATIC", &format!("{}Down", s.name)),
        ];
        let mut hists = Vec::new();
        for name in &names {
            match w
                .data(name)
                .map(|d| (d, w.is_a(&d.class_name, "RooDataHist")))
            {
                Some((d, Some(true))) => hists.push(d),
                Some((d, None)) => {
                    s.unknown = Some(format!(
                        "the class {} of {name} is not described in the file",
                        d.class_name
                    ));
                    return;
                }
                _ => return,
            }
        }
        match (
            hists[0].sum_entries,
            hists[1].sum_entries,
            hists[2].sum_entries,
        ) {
            (Some(n), Some(u), Some(d)) => {
                if n > 0.0 {
                    (s.value_u, s.value_d) = (u / n, d / n);
                }
            }
            _ => {
                s.unknown = Some(format!(
                    "hep-root does not work out the sums of entries of {}",
                    names.join(", ")
                ))
            }
        }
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
            self.load_ws_syst(i, &nominal, s);
            Ok(())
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
            let words: Vec<Word> = split(trimmed, ch_space)
                .into_iter()
                .map(|w| Word {
                    first: w.first + lead,
                    last: w.last + lead,
                    ..w
                })
                .collect();
            if words.is_empty() {
                return None;
            }
            Some(ChLine {
                number: i + 1,
                words,
            })
        })
        .collect();
    let dir = path.rfind('/').map(|i| &path[..i]);

    let mut reader = Reader {
        mappings: Vec::new(),
        rules: Vec::new(),
        files,
        mass: mass.to_string(),
        obs_ws_bins: BTreeSet::new(),
    };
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
            reader.mappings.push(Mapping {
                process: l.w(1).into(),
                category: l.w(2).into(),
                file: None,
                pattern: String::new(),
                syst_pattern: String::new(),
                fake: true,
            });
            shapes_lines.push(l.number);
        }
    }
    reader.rules = reader
        .mappings
        .iter()
        .map(|m| (m.process.clone(), m.category.clone()))
        .collect();
    // a RooWorkspace mapping: CombineHarvester loads the workspace while reading the shapes lines, and the one of
    // its systematics pattern when it has one (`SystWorkspaceName`, empty when the pattern has no `:`); `ws_store`
    // keeps each under the file as written followed by the workspace's name, in the order of a `std::map`
    let mut store: BTreeMap<String, (PathBuf, String)> = BTreeMap::new();
    for (k, m) in reader.mappings.iter().enumerate() {
        if !m.is_pdf() {
            continue;
        }
        let syst = (!m.syst_pattern.is_empty()).then(|| {
            m.syst_pattern
                .rfind(':')
                .map_or("", |at| &m.syst_pattern[..at])
        });
        for ws in std::iter::once(&m.pattern[..m.pattern.rfind(':').unwrap()]).chain(syst) {
            let found = match &m.file {
                Some(path) => {
                    matches!(reader.files.class_of(path, ws), Ok(Some(class)) if class == "RooWorkspace")
                }
                None => false,
            };
            if !found {
                ch.stops.push(stop(
                    shapes_lines[k],
                    None,
                    format!("\"Workspace not found in file\" ({ws})"),
                ));
                break;
            }
            let path = m.file.clone().unwrap();
            store.insert(format!("{}{ws}", path.display()), (path, ws.to_string()));
        }
    }

    let mut rate_params = RateParams::default();
    // extArg lines are read first, wherever they are
    for l in &lines {
        let n = l.words.len();
        if n < 3 || !iequals(l.w(1), "extArg") {
            continue;
        }
        let has_range = n == 4 && l.w(3).starts_with('[');
        let from_workspace = l.w(2).parse::<f64>().is_err();
        if !from_workspace && (n == 3 || has_range) {
            if let Err(e) = rate_params.var(l.w(0)) {
                ch.stops.push(crash(l.number, l.words[0].columns(), e));
            } else if let Some(bad) = bad_range(l.w(n - 1)).filter(|_| has_range) {
                ch.stops.push(stop(
                    l.number,
                    Some(l.words[3].columns()),
                    format!("\"{bad}\" is not a number (boost::bad_lexical_cast)"),
                ));
            }
        } else if n == 3 && from_workspace {
            let tokens: Vec<&str> = l.w(2).split(':').collect();
            if tokens.len() < 2 {
                let e = format!("{} is not a number and not file:workspace: the workspace's name is read past the end of what was split", l.w(2));
                ch.stops.push(crash(l.number, l.words[2].columns(), e));
                continue;
            }
            // `SetupRateParamWspObjFromWsStore`: the first workspace of the store whose key ends with the file and
            // the workspace as written, if it has the object (and `_rateParams` does not yet); else the import
            // from the file as written
            let suffix = format!("{}{}", tokens[0], tokens[1]);
            let from_store = store
                .iter()
                .find(|(key, _)| key.ends_with(&suffix))
                .map(|(_, (path, ws))| reader.files.workspace(path, ws));
            if let Some(Ok(Some(read))) = from_store {
                match read.as_ref() {
                    Ok(w) if w.arg(l.w(0)).is_some() => {
                        rate_params.imported(l.w(0));
                        continue;
                    }
                    Ok(_) => {}
                    Err(e) => {
                        ch.notes.push(not_read(l.number, l.words[2].columns(), format!("whether workspace {} holds {} is not known: hep-root does not read it ({e})", tokens[1], l.w(0))));
                        rate_params.imported(l.w(0));
                        continue;
                    }
                }
            }
            match rate_params.import(l.w(0), l.w(2), reader.files) {
                Err(e) => ch.stops.push(crash(l.number, l.words[2].columns(), e)),
                Ok(Some(note)) => ch
                    .notes
                    .push(not_read(l.number, l.words[2].columns(), note)),
                Ok(None) => {}
            }
        }
    }

    let mut r: Option<usize> = None; // the rate line
                                     // the values `param` and `rateParam` lines give their names after the processes are loaded
    let mut set_later: HashMap<String, f64> = HashMap::new();
    let mut bin_names: BTreeSet<String> = BTreeSet::new();
    let mut single_obs: Option<usize> = None;
    let number = |w: &Word| {
        w.text
            .parse::<f64>()
            .map_err(|_| format!("\"{}\" is not a number (boost::bad_lexical_cast)", w.text))
    };
    for i in 0..lines.len() {
        let l = &lines[i];
        let n = l.words.len();
        if n <= 1 {
            continue;
        }
        if i >= 1
            && iequals(l.w(0), "observation")
            && iequals(lines[i - 1].w(0), "bin")
            && n == lines[i - 1].words.len()
        {
            for p in 1..n {
                if let Err(e) = number(&l.words[p]) {
                    ch.stops.push(stop(l.number, Some(l.words[p].columns()), e));
                    continue;
                }
                let bin = lines[i - 1].w(p).to_string();
                match load_observation(&mut reader, &bin) {
                    Ok(note) => {
                        ch.notes
                            .extend(note.map(|e| not_read(l.number, l.words[p].columns(), e)));
                        ch.obs_bins.push(bin);
                    }
                    Err(e) => ch.stops.push(stop(l.number, Some(l.words[p].columns()), e)),
                }
            }
        }
        if iequals(l.w(0), "observation")
            && (i == 0 || !iequals(lines[i - 1].w(0), "bin"))
            && n == 2
            && single_obs.is_none()
        {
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
                    ch.stops.push(stop(
                        lines[i - 1].number,
                        Some(lines[i - 1].words[p].columns()),
                        "a process index that is not an integer".into(),
                    ));
                    continue;
                };
                let rate = match number(&l.words[p]) {
                    Ok(v) => v,
                    Err(e) => {
                        ch.stops.push(stop(l.number, Some(l.words[p].columns()), e));
                        continue;
                    }
                };
                let mut proc = Proc {
                    bin,
                    process,
                    signal,
                    rate,
                    unknown: None,
                    shape: None,
                    pdf: false,
                    norm: None,
                    line: l.number,
                    columns: l.words[p].columns(),
                };
                match reader.load_process(&mut proc) {
                    Ok(()) => ch.procs.push(proc),
                    Err(e) => ch.stops.push(stop(l.number, Some(l.words[p].columns()), e)),
                }
            }
            r = Some(i);
            continue;
        }
        if i >= 3
            && r.is_none()
            && iequals(l.w(0), "rate")
            && iequals(lines[i - 1].w(0), "process")
            && iequals(lines[i - 2].w(0), "process")
            && iequals(lines[i - 3].w(0), "bin")
        {
            let counts: Vec<String> = (0..4)
                .rev()
                .map(|k| lines[i - k].words.len().to_string())
                .collect();
            ch.notes.push(
                Finding::new(
                    "officialToolReadsDifferently",
                    Severity::Warning,
                    format!(
                        "CombineHarvester takes the bin, process, process and rate lines as the process block only when all four have the same number of words (here {}): it reads no process and no nuisance from this card, without a word, and its checks run on nothing",
                        counts.join(", ")
                    ),
                )
                .line(l.number),
            );
        }
        let Some(r) = r else { continue };
        let kind = l.w(1);
        if n >= 4 && iequals(kind, "param") {
            // boost::lexical_cast of the mean, then the RooRealVar, then the sigma (or both halves of `d/u`) and a
            // `[lo,hi]` range
            let mut words: Vec<(&Word, String)> = Vec::new();
            match l.w(3).split_once('/') {
                Some((d, u)) => {
                    words.extend([(&l.words[3], d.to_string()), (&l.words[3], u.to_string())])
                }
                None => words.push((&l.words[3], l.w(3).to_string())),
            }
            if n >= 5 {
                if let Some([lo, hi]) = range(l.w(4)) {
                    words.extend([(&l.words[4], lo.to_string()), (&l.words[4], hi.to_string())]);
                }
            }
            let not_a_number =
                |t: &str| format!("\"{t}\" is not a number (boost::bad_lexical_cast)");
            if l.w(2).parse::<f64>().is_err() {
                ch.stops.push(stop(
                    l.number,
                    Some(l.words[2].columns()),
                    not_a_number(l.w(2)),
                ));
            } else if let Err(e) = rate_params.var(l.w(0)) {
                ch.stops.push(crash(l.number, l.words[0].columns(), e));
            } else if let Some((w, t)) = words.iter().find(|(_, t)| t.parse::<f64>().is_err()) {
                ch.stops
                    .push(stop(l.number, Some(w.columns()), not_a_number(t)));
            } else {
                ch.params
                    .insert(l.w(0).to_string(), l.w(2).parse::<f64>().unwrap());
                set_later.insert(l.w(0).to_string(), l.w(2).parse::<f64>().unwrap());
                ch.param_bin = true;
            }
            continue;
        }
        if n >= 5 && iequals(kind, "rateParam") {
            // a number (with an optional range), a formula and its arguments, or an object of a workspace
            let has_range = n == 6 && l.w(5).starts_with('[');
            let from_workspace = l.w(4).parse::<f64>().is_err();
            if !from_workspace && (n == 5 || has_range) {
                if let Err(e) = rate_params.var(l.w(0)) {
                    ch.stops.push(crash(l.number, l.words[0].columns(), e));
                } else if let Some(bad) = bad_range(l.w(n - 1)).filter(|_| has_range) {
                    ch.stops.push(stop(
                        l.number,
                        Some(l.words[5].columns()),
                        format!("\"{bad}\" is not a number (boost::bad_lexical_cast)"),
                    ));
                } else {
                    set_later.insert(l.w(0).to_string(), l.w(4).parse::<f64>().unwrap());
                }
            } else if n == 6 && !has_range {
                if let Some((at, e)) = rate_params.formula(l.w(0), l.w(4), l.w(5)) {
                    ch.stops.push(crash(l.number, l.words[at].columns(), e));
                }
            } else if n == 5 && from_workspace {
                match rate_params.import(l.w(0), l.w(4), reader.files) {
                    Err(e) => ch.stops.push(crash(l.number, l.words[4].columns(), e)),
                    Ok(Some(note)) => ch
                        .notes
                        .push(not_read(l.number, l.words[4].columns(), note)),
                    Ok(None) => {}
                }
            }
            continue;
        }
        if n >= 4 && iequals(kind, "group") {
            continue;
        }
        if iequals(kind, "constr")
            || iequals(kind, "discrete")
            || iequals(kind, "edit")
            || iequals(kind, "flatParam")
        {
            continue;
        }
        if n >= 3 && iequals(kind, "autoMCStats") {
            // the threshold is cast to double, the optional flags to int, once per bin it applies to
            let applies = l.w(0) != "*" || !bin_names.is_empty();
            let bad = (2..n.min(5)).find(|&k| {
                if k == 2 {
                    l.w(k).parse::<f64>().is_err()
                } else {
                    l.w(k).parse::<i32>().is_err()
                }
            });
            if let (true, Some(k)) = (applies, bad) {
                ch.stops.push(stop(
                    l.number,
                    Some(l.words[k].columns()),
                    format!("\"{}\" is not a number (boost::bad_lexical_cast)", l.w(k)),
                ));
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
        if ![
            "shape", "shape?", "shapeN", "shapeN2", "shapeU", "lnN", "lnU",
        ]
        .contains(&kind)
        {
            if l.words[2..].iter().any(|w| w.text != "-") {
                ch.stops.push(stop(
                    l.number,
                    Some(l.words[1].columns()),
                    format!("\"Systematic type {kind} not supported\""),
                ));
            }
            continue;
        }
        for p in 2..n {
            let word = &l.words[p];
            if word.text == "-" {
                continue;
            }
            let bin = lines[r - 3].w(p - 1).to_string();
            let Some((process, signal)) = process_of(&lines[r - 2], &lines[r - 1], p - 1) else {
                continue;
            };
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
                unknown: None,
                line: l.number,
                columns: word.columns(),
            };
            let parsed = match word.text.split_once('/') {
                Some((d, u)) => d
                    .parse::<f64>()
                    .and_then(|d| u.parse::<f64>().map(|u| (d, u, true))),
                None => word.text.parse::<f64>().map(|u| (0.0, u, false)),
            };
            let Ok((d, u, asymm)) = parsed else {
                ch.stops.push(stop(
                    l.number,
                    Some(word.columns()),
                    format!(
                        "\"{}\" is not a number (boost::bad_lexical_cast)",
                        word.text
                    ),
                ));
                continue;
            };
            (s.value_d, s.value_u, s.asymm) = (d, u, asymm);
            let shape_kind = matches!(kind, "shape" | "shapeN" | "shapeN2" | "shapeU");
            if shape_kind {
                let Ok(scale) = word.text.parse::<f64>() else {
                    ch.stops.push(stop(
                        l.number,
                        Some(word.columns()),
                        format!(
                            "\"{}\" is not a number (boost::bad_lexical_cast)",
                            word.text
                        ),
                    ));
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
                    // an lnN, with the numbers loading left: the card's, or for three RooDataHists their ratios
                    s.kind = "lnN".into();
                    s.shape_u = None;
                    s.shape_d = None;
                } else {
                    s.kind = "shape".into();
                    match word.text.parse::<f64>() {
                        Ok(scale) => s.scale = scale,
                        Err(_) => {
                            ch.stops.push(stop(
                                l.number,
                                Some(word.columns()),
                                format!(
                                    "\"{}\" is not a number (boost::bad_lexical_cast)",
                                    word.text
                                ),
                            ));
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
            match load_observation(&mut reader, &bin) {
                Ok(note) => {
                    ch.notes
                        .extend(note.map(|e| not_read(l.number, l.words[1].columns(), e)));
                    ch.obs_bins.push(bin);
                }
                Err(e) => ch.stops.push(stop(l.number, Some(l.words[1].columns()), e)),
            }
        } else {
            ch.stops.push(stop(l.number, None, "\"Input card specifies a single observation entry without a bin, but multiple bins defined elsewhere\"".into()));
        }
    }
    // `Process::rate()`: the rate times the `_norm` variable, as the last line of its name left it
    for p in &mut ch.procs {
        if let Some((name, value, min, max)) = &p.norm {
            let v = match set_later.get(name) {
                Some(&x) if x < *min => *min,
                Some(&x) if x > *max => *max,
                Some(&x) => x,
                None => *value,
            };
            p.rate *= v;
        }
    }
    ch
}

/// `LoadShapes(Observation*)`, for what it can throw: a histogram that is not there, or a workspace without a
/// dataset of that name (`RooAbsData not found in workspace`; allowing missing shapes does not cover this one).
/// `Ok(Some)` is why that could not be checked.
fn load_observation(reader: &mut Reader, bin: &str) -> Result<Option<String>, String> {
    if reader.mappings.is_empty() {
        return Ok(None);
    }
    let i = resolve(&reader.rules, "data_obs", bin).ok_or_else(|| {
        format!("no shapes line for ({bin}, data_obs): \"Valid mapping not found\"")
    })?;
    let m = &reader.mappings[i];
    if m.fake {
        return Ok(None);
    }
    let name = subst(&m.pattern, bin, "data_obs", &reader.mass);
    if m.is_pdf() {
        let Some(read) = reader.ws(i, false) else {
            return Ok(None);
        };
        reader.obs_ws_bins.insert(bin.to_string());
        return match read.as_ref() {
            Ok(w) if w.data(object(&name)).is_none() => Err(format!("\"RooAbsData not found in workspace\" ({} in {})", object(&name), w.w.name)),
            Ok(_) => Ok(None),
            Err(e) => Ok(Some(format!("whether the workspace holds {} for data_obs in {bin} is not known: hep-root does not read it ({e})", object(&name)))),
        };
    }
    if !m.is_hist() {
        return Ok(None);
    }
    reader.th1(i, &name).map(|_| None)
}

/// A crash of CombineHarvester while it reads the card (a null pointer, an exception nobody catches).
fn crash(line: usize, columns: (usize, usize), what: String) -> Finding {
    Finding::new("officialToolStops", Severity::Warning, format!("CombineHarvester crashes reading the card here ({what}), so ValidateDatacards.py writes no validation.json"))
        .line(line)
        .columns(columns)
}

/// A `[lo,hi]` word as `ParseDatacard` reads it: split at `[`, `]` and `,`, and four pieces make a range, of which
/// the two in the middle are cast to numbers.
fn range(word: &str) -> Option<[&str; 2]> {
    let tokens: Vec<&str> = word.split(['[', ']', ',']).collect();
    (tokens.len() == 4).then(|| [tokens[1], tokens[2]])
}

/// The piece of a `[lo,hi]` range that is not a number, if any.
fn bad_range(word: &str) -> Option<&str> {
    range(word)?.into_iter().find(|t| t.parse::<f64>().is_err())
}

/// `TSystem::ExpandPathName` for the usual cases: `$NAME`, `${NAME}` and `$(NAME)` from the environment, and a
/// leading `~`. `None` when a variable is not set (ROOT then fails to open the file).
fn expand(path: &str) -> Option<String> {
    let mut out = String::new();
    let mut rest = path;
    if let Some(tail) = rest
        .strip_prefix('~')
        .filter(|t| t.is_empty() || t.starts_with('/'))
    {
        out.push_str(&std::env::var("HOME").ok()?);
        rest = tail;
    }
    while let Some(at) = rest.find('$') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        let (name, tail) = match after.chars().next() {
            Some(open @ ('{' | '(')) => {
                let end = after.find(if open == '{' { '}' } else { ')' })?;
                (&after[1..end], &after[end + 1..])
            }
            _ => {
                let end = after
                    .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .unwrap_or(after.len());
                (&after[..end], &after[end..])
            }
        };
        out.push_str(&std::env::var(name).ok()?);
        rest = tail;
    }
    out.push_str(rest);
    Some(out)
}

/// `RooWorkspace::import("<spec>:<name>")` for a `rateParam` or `extArg` given as `file:workspace`, and the
/// `RooAbsArg` CombineHarvester then takes from `_rateParams` under `name`: the whole must be
/// `filename:wsname:objname`, the file is opened as written (so from the working directory, with `$NAME` taken
/// from the environment), it must hold a `RooWorkspace` of that name, and that must own a node called `name` (a
/// dataset of that name is imported as data, which leaves no `RooAbsArg` of the name). `Err` is ROOT's reason, or
/// why the pointer CombineHarvester uses is null; `Ok(Some)` is why the object could not be looked for.
fn import_from_workspace(
    spec: &str,
    name: &str,
    files: &mut Files,
) -> Result<Option<String>, String> {
    let tokens: Vec<&str> = spec.split(':').collect();
    let [file, workspace] = tokens[..] else {
        return Err(format!("\"ERROR in file specification, expecting 'filename:wsname:objname'\": {spec} is not file:workspace"));
    };
    if file.starts_with('~') && !file.starts_with("~/") {
        return Ok(Some(format!(
            "{file} is in another user's home directory, which is not looked up"
        )));
    }
    let Some(path) = expand(file) else {
        return Err(format!(
            "\"ERROR opening file {file}\": a variable in it is not set"
        ));
    };
    match files.workspace(Path::new(&path), workspace) {
        Err(_) => Err(format!("\"ERROR opening file {file}\", which is looked for from the working directory, not from the card's")),
        Ok(None) => Err(format!("\"No object named {workspace} in file {file} or object is not a RooWorkspace\"")),
        Ok(Some(read)) => match read.as_ref() {
            Ok(w) if w.arg(name).is_some() => Ok(None),
            Ok(w) => match w.data(name) {
                Some(d) => Err(format!("{name} in workspace {workspace} in file {file} is a {}, a dataset: RooWorkspace::import takes it as data (and refuses RecycleConflictNodes), which leaves no RooAbsArg of that name, and the null pointer CombineHarvester then asks for is used", d.class_name)),
                None => Err(format!("\"No RooAbsArg or RooAbsData object named {name} in workspace {workspace} in file {file}\", and the null pointer that leaves is used")),
            },
            Err(e) => Ok(Some(format!("whether workspace {workspace} in {file} holds {name} is not known: hep-root does not read it ({e})"))),
        },
    }
}

/// A `workspaceNotEvaluated` finding at a word of the card.
fn not_read(line: usize, columns: (usize, usize), what: String) -> Finding {
    Finding::new(
        "workspaceNotEvaluated",
        Severity::Info,
        format!("{what}; the official checks go on as if CombineHarvester got past it"),
    )
    .line(line)
    .columns(columns)
}

/// What the `_rateParams` workspace holds under a name.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Held {
    /// A `RooRealVar`: a `param`, or a `rateParam` or `extArg` given as a number.
    Var,
    /// A `RooFormulaVar`: a `rateParam` given as a formula.
    Function,
    /// An object imported from a workspace file; its class is not known here.
    Imported,
}

/// CombineHarvester's `_rateParams` workspace, as far as the card tells: `SetupRateParamVar`, `SetupRateParamFunc`
/// and `SetupRateParamWspObj` put the `param`, `rateParam` and `extArg` names in it (not the other nuisances), and
/// each of them fails in its own way on what is already there.
#[derive(Default)]
struct RateParams {
    held: HashMap<String, Held>,
    /// Something was imported from a workspace file. It came with everything it depends on, under names not known
    /// here: from then on a name this does not hold may be in the workspace all the same.
    anything_imported: bool,
}

impl RateParams {
    /// `SetupRateParamVar`: the `RooRealVar` of that name, made if there is none. Over a formula of that name the
    /// import fails ("another instance with same name already in the workspace") and the null pointer it leaves is
    /// used. `Err` is why it crashes.
    fn var(&mut self, name: &str) -> Result<(), String> {
        match self.held.get(name) {
            Some(Held::Function) => Err(format!("{name} is a formula rateParam already: no RooRealVar of that name can be added to it, and the null pointer that leaves is used")),
            Some(_) => Ok(()),
            None => {
                self.held.insert(name.to_string(), Held::Var);
                Ok(())
            }
        }
    }

    /// An object taken from a workspace under `name`.
    fn imported(&mut self, name: &str) {
        self.held.entry(name.to_string()).or_insert(Held::Imported);
        self.anything_imported = true;
    }

    /// `SetupRateParamWspObj(name, spec)`: the import, whose outcome CombineHarvester does not look at, and then
    /// the object it expects to have: after a failed import that is a null pointer, unless the name was there
    /// before. `Err` is why it crashes, `Ok(Some)` why that could not be told.
    fn import(
        &mut self,
        name: &str,
        spec: &str,
        files: &mut Files,
    ) -> Result<Option<String>, String> {
        match import_from_workspace(spec, name, files) {
            Ok(note) => {
                self.imported(name);
                Ok(note)
            }
            Err(_) if self.held.contains_key(name) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// `SetupRateParamFunc(name, formula, arguments)`: nothing when the workspace has a function of that name,
    /// else `RooFormulaVar(name, formula, RooArgList(argSet(arguments)))`. `Some` is the word of the line at fault
    /// and why CombineHarvester does not get past it: an argument the workspace does not hold (`argSet` throws on
    /// it with ROOT 6.34, and nothing catches that), an `@k` past the arguments (which `argSet` counts once each),
    /// a parameter used by name without being an argument, or brackets that do not close (the formula does not
    /// compile). Whether the formula compiles is not checked beyond that.
    fn formula(&mut self, name: &str, formula: &str, arguments: &str) -> Option<(usize, String)> {
        if self.held.contains_key(name) {
            return None;
        }
        if self.anything_imported {
            // the name, or an argument, may have come with an imported object
            self.held.insert(name.to_string(), Held::Imported);
            return None;
        }
        let mut args: Vec<&str> = Vec::new();
        for a in arguments.split(',') {
            if !self.held.contains_key(a) {
                let why = if a.is_empty() {
                    "an empty name in the list of arguments".to_string()
                } else {
                    format!("{a} is not a param, a rateParam or an extArg that CombineHarvester has read at this line")
                };
                return Some((5, format!("\"RooWorkspace::argSet(_rateParams) no RooAbsArg named \"{a}\" in workspace\": {why}")));
            }
            if !args.contains(&a) {
                args.push(a);
            }
        }
        let mut depth = (0i32, 0i32);
        for c in formula.chars() {
            match c {
                '(' => depth.0 += 1,
                ')' => depth.0 -= 1,
                '[' => depth.1 += 1,
                ']' => depth.1 -= 1,
                _ => {}
            }
            if depth.0 < 0 || depth.1 < 0 {
                break;
            }
        }
        if depth != (0, 0) {
            return Some((4, "\"RooFormula did not compile or is invalid\": the brackets of the formula do not close".into()));
        }
        let bytes = formula.as_bytes();
        let word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        let mut i = 0;
        while i < bytes.len() {
            let c = bytes[i];
            if c == b'@' {
                let end = (i + 1..bytes.len())
                    .find(|&k| !bytes[k].is_ascii_digit())
                    .unwrap_or(bytes.len());
                if let Ok(k) = formula[i + 1..end].parse::<usize>() {
                    if k >= args.len() {
                        let n = args.len();
                        return Some((
                            4,
                            format!(
                                "@{k} in a formula with {n} argument{}",
                                if n == 1 { "" } else { "s" }
                            ),
                        ));
                    }
                }
                i = end.max(i + 1);
            } else if c.is_ascii_digit()
                || (c == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
            {
                // a number, with its exponent and suffix
                i = (i..bytes.len())
                    .find(|&k| !(word(bytes[k]) || bytes[k] == b'.'))
                    .unwrap_or(bytes.len());
            } else if c.is_ascii_alphabetic() || c == b'_' {
                let end = (i..bytes.len())
                    .find(|&k| !word(bytes[k]))
                    .unwrap_or(bytes.len());
                let id = &formula[i..end];
                let member = matches!(bytes.get(end), Some(b'(' | b':'))
                    || (i >= 1 && matches!(bytes[i - 1], b':' | b'.'));
                if !member && self.held.contains_key(id) && !args.contains(&id) {
                    return Some((4, format!("\"RooFormula did not compile or is invalid\": {id} is used in the formula by name and is not one of its arguments")));
                }
                i = end;
            } else {
                i += 1;
            }
        }
        self.held.insert(name.to_string(), Held::Function);
        None
    }
}

/// The process name and signal flag of column `p`: the first process line as indices if they are integers, else
/// the second (as `ParseDatacard`).
fn process_of(first: &ChLine, second: &ChLine, p: usize) -> Option<(String, bool)> {
    match first.w(p).parse::<i32>() {
        Ok(id) => Some((second.w(p).to_string(), id <= 0)),
        Err(_) => second
            .w(p)
            .parse::<i32>()
            .ok()
            .map(|id| (first.w(p).to_string(), id <= 0)),
    }
}

fn pct(x: f64) -> String {
    format!("{}%", g(100.0 * x, 4))
}

fn syst_finding(rule: &'static str, severity: Severity, s: &Syst, message: String) -> Finding {
    Finding::new(rule, severity, message)
        .channel(&s.bin)
        .process(&s.process)
        .nuisance(&s.name)
        .line(s.line)
        .columns(s.columns)
}

/// The eleven checks of `ValidateCards`, with its thresholds from `o`.
pub fn checks(ch: &Ch, o: &Options) -> Vec<Finding> {
    let mut out = Vec::new();
    let bins = ch.bin_set();
    // the processes GetShape() throws on, in the order the checks come to them
    let refused = RefCell::new(Vec::new());
    let backgrounds = |b: &str| {
        ch.shape(
            ch.procs.iter().filter(move |p| p.bin == b && !p.signal),
            &refused,
        )
    };

    if ch.is_shape_card() {
        // ValidateShapeUncertaintyDirection
        for s in ch.systs.iter().filter(|s| s.kind == "shape") {
            let (u, d) = (s.value_u, s.value_d);
            if (u > 1.0 && d > 1.0) || (u < 1.0 && d < 1.0) {
                let way = if u > 1.0 { "raise" } else { "lower" };
                out.push(
                    syst_finding(
                        "uncertVarySameDirect",
                        Severity::Warning,
                        s,
                        format!(
                            "{}: Up and Down both {way} the yield of {} in {} (x{} and x{})",
                            s.name,
                            s.process,
                            s.bin,
                            g(u, 4),
                            g(d, 4)
                        ),
                    )
                    .number("value_u", u)
                    .number("value_d", d),
                );
            }
        }
        // CheckSizeOfShapeEffect
        for s in ch.systs.iter().filter(|s| s.kind == "shape") {
            let (Some(hu), Some(hd)) = (&s.shape_u, &s.shape_d) else {
                continue;
            };
            let Some(mut nom) = ch.shape(
                ch.procs
                    .iter()
                    .filter(|p| p.bin == s.bin && p.process == s.process),
                &refused,
            ) else {
                continue;
            };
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
        for s in ch
            .systs
            .iter()
            .filter(|s| s.kind == "shape" && (s.value_u - s.value_d).abs() < 0.0000001)
        {
            let (Some(hu), Some(hd)) = (&s.shape_u, &s.shape_d) else {
                continue;
            };
            let same = (1..=hu.nbins()).all(|i| {
                let (a, b) = (hu.content(i), hd.content(i));
                !(a.abs() + b.abs() > 0.0 && 2.0 * (a - b).abs() / (a.abs() + b.abs()) > 0.001)
            });
            if same {
                out.push(
                    syst_finding(
                        "uncertTemplSame",
                        Severity::Warning,
                        s,
                        format!(
                            "{}: the Up and Down templates of {} in {} are identical (x{} both)",
                            s.name,
                            s.process,
                            s.bin,
                            g(s.value_u, 4)
                        ),
                    )
                    .number("value_u", s.value_u)
                    .number("value_d", s.value_d),
                );
            }
        }
        // CheckEmptyBins
        for &b in &bins {
            let (total, summed) = match backgrounds(b) {
                Some(total) => (total, true),
                // every background histogram of the channel was refused: GetShape() throws
                None if ch
                    .procs
                    .iter()
                    .any(|p| p.bin == b && !p.signal && p.shape.is_some()) =>
                {
                    continue
                }
                None => (default_th1f(), false),
            };
            for i in 1..=total.nbins() {
                if total.content(i) <= 0.0 {
                    let (severity, message) = if summed {
                        (
                            Severity::Warning,
                            format!("bin {i} of {b} has no background"),
                        )
                    } else if b.is_empty() {
                        let what = "an artefact of ValidateDatacards.py, not a fault of the card: CombineHarvester files a param line under a channel with no name, which has no process, sums nothing for it, and reports bin 1 of the empty one-bin histogram it gets";
                        (Severity::Info, what.to_string())
                    } else {
                        (Severity::Warning, format!("{b} has no background process: CombineHarvester sums nothing for it, and reports bin 1 of the empty one-bin histogram it gets"))
                    };
                    out.push(
                        Finding::new("emptyBkgBin", severity, message)
                            .channel(b)
                            .bin(i)
                            .integer("bin", i as i64),
                    );
                }
            }
        }
        // CheckBinErrors, on the bins of autoMCStats lines
        for p in ch.procs.iter().filter(|p| ch.auto_bins.contains(&p.bin)) {
            let Some(shape) = &p.shape else { continue };
            let (kind, message) = if shape.error_option != BinErrorOption::Normal {
                let option = if shape.error_option == BinErrorOption::Poisson {
                    "TH1::kPoisson"
                } else {
                    "TH1::kPoisson2"
                };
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
            out.push(
                Finding::new("binErrorIsNotSumw2", Severity::Warning, message)
                    .channel(&p.bin)
                    .process(&p.process)
                    .line(p.line)
                    .columns(p.columns)
                    .text("error", &kind),
            );
        }
        for b in bins.iter().filter(|b| ch.auto_bins.contains(**b)) {
            let Some(total) = backgrounds(b) else {
                continue;
            };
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
        let Some(shape) = p
            .shape
            .as_ref()
            .filter(|_| said.insert((p.line, p.columns)))
        else {
            continue;
        };
        let message = if shape.class.dimension() == 2 {
            format!(
                "the histogram of {} in {} is a {}: CombineHarvester's ShapeAsTH1F accepts only TH1F and TH1D (\"TH1 shape is not a TH1F or a TH1D\"), so ValidateDatacards.py writes no validation.json; this report leaves the process out of the sums of shapes",
                p.process,
                p.bin,
                shape.class.name()
            )
        } else {
            format!(
                "the histogram of {} in {} is a {}: CombineHarvester takes it, cuts it to whole numbers when it normalises it, and stops when a check needs it as a TH1F (\"TH1 shape is not a TH1F or a TH1D\"), so ValidateDatacards.py writes no validation.json; this report leaves the process out of the sums of shapes",
                p.process,
                p.bin,
                shape.class.name()
            )
        };
        out.push(
            Finding::new("officialToolStops", Severity::Warning, message)
                .channel(&p.bin)
                .process(&p.process)
                .line(p.line)
                .columns(p.columns),
        );
    }

    // what of a RooWorkspace is not known here: a process is taken as not empty (so its systematics are checked)
    // and its channel's signals are not compared; a systematic whose numbers are not known is not checked
    for p in ch.procs.iter() {
        let Some(why) = &p.unknown else { continue };
        out.push(
            Finding::new(
                "workspaceNotEvaluated",
                Severity::Info,
                format!(
                    "the rate CombineHarvester gives {} in {} is not known here: {why}; so emptyProcessShape for it and smallSignalProc for the signals of {} were not checked, and its systematics were checked as if it were not empty",
                    p.process, p.bin, p.bin
                ),
            )
            .channel(&p.bin)
            .process(&p.process)
            .line(p.line)
            .columns(p.columns),
        );
    }
    for s in ch.systs.iter() {
        let Some(why) = &s.unknown else { continue };
        out.push(syst_finding("workspaceNotEvaluated", Severity::Info, s, format!("{} on {} in {}: {why}; so emptySystematicShape and largeNormEff were not checked for it", s.name, s.process, s.bin)));
    }
    let unknown = |s: &Syst| s.unknown.is_some();

    // CheckEmptyShapes
    let empty: Vec<&Proc> = ch
        .procs
        .iter()
        .filter(|p| p.unknown.is_none() && p.rate == 0.0)
        .collect();
    for p in &empty {
        out.push(
            Finding::new(
                "emptyProcessShape",
                Severity::Warning,
                format!("{} in {} has zero yield", p.process, p.bin),
            )
            .channel(&p.bin)
            .process(&p.process)
            .line(p.line)
            .columns(p.columns),
        );
    }
    let of_empty = |s: &Syst| {
        empty
            .iter()
            .any(|p| p.bin == s.bin && p.process == s.process && p.signal == s.signal)
    };
    for s in ch.systs.iter().filter(|s| {
        !of_empty(s) && !unknown(s) && s.kind == "shape" && (s.value_u == 0.0 || s.value_d == 0.0)
    }) {
        let which = match (s.value_u == 0.0, s.value_d == 0.0) {
            (true, true) => "Up and Down templates",
            (true, false) => "Up template",
            _ => "Down template",
        };
        out.push(
            syst_finding(
                "emptySystematicShape",
                Severity::Warning,
                s,
                format!(
                    "{}: the {which} of {} in {} is empty, the nominal is not",
                    s.name, s.process, s.bin
                ),
            )
            .number("value_u", s.value_u)
            .number("value_d", s.value_d),
        );
    }
    // CheckNormEff: both sides for shape, only value_u for lnN
    let t = o.check_uncert_over;
    for s in ch.systs.iter().filter(|s| !of_empty(s) && !unknown(s)) {
        let large = (s.kind == "shape"
            && ((s.value_u - 1.0).abs() > t || (s.value_d - 1.0).abs() > t))
            || (s.kind == "lnN" && (s.value_u - 1.0).abs() > t);
        if large {
            let effect = if s.kind == "shape" {
                format!("x{} (Up) and x{} (Down)", g(s.value_u, 4), g(s.value_d, 4))
            } else {
                format!("x{}", g(s.value_u, 4))
            };
            out.push(
                syst_finding(
                    "largeNormEff",
                    Severity::Warning,
                    s,
                    format!(
                        "{} changes the yield of {} in {} by more than {}: {effect}",
                        s.name,
                        s.process,
                        s.bin,
                        pct(t)
                    ),
                )
                .number("value_u", s.value_u)
                .number("value_d", s.value_d),
            );
        }
    }
    // CheckSmallSignals
    for &b in &bins {
        let signals: Vec<&Proc> = ch.procs.iter().filter(|p| p.bin == b && p.signal).collect();
        if signals.iter().any(|p| p.unknown.is_some()) {
            continue;
        }
        let total = ch.rate(signals.iter().copied());
        let names: BTreeSet<&str> = signals.iter().map(|p| p.process.as_str()).collect();
        for name in names {
            let rate = ch.rate(signals.iter().copied().filter(|p| p.process == name));
            if rate < o.report_sig_under * total {
                let first = signals.iter().find(|p| p.process == name).unwrap();
                out.push(
                    Finding::new(
                        "smallSignalProc",
                        Severity::Info,
                        format!(
                            "signal {name} has {} of the {} signal events in {b} (below {})",
                            g(rate, 4),
                            g(total, 4),
                            pct(o.report_sig_under)
                        ),
                    )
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_as_parse_datacard_splits_them() {
        assert_eq!(range("[0,2]"), Some(["0", "2"]));
        assert_eq!(range("[0,2,3]"), None);
        assert_eq!(range("[0;2]"), None);
        assert_eq!(range("0,2]x"), None);
        assert_eq!(range("a[0,2"), None);
        assert_eq!(range("a[0,2]"), Some(["0", "2"]), "any four pieces");
        assert_eq!(bad_range("[0,2]"), None);
        assert_eq!(bad_range("[0,two]"), Some("two"));
        assert_eq!(bad_range("[,2]"), Some(""));
        assert_eq!(bad_range("[x,y,z]"), None);
    }

    #[test]
    fn paths_expand_from_the_environment() {
        assert_eq!(expand("ws.root").as_deref(), Some("ws.root"));
        assert_eq!(expand("$HEP_COMBINE_NO_SUCH_VARIABLE/ws.root"), None);
        assert_eq!(expand("a/${HEP_COMBINE_NO_SUCH_VARIABLE}"), None);
        assert_eq!(expand("a/${PATH"), None, "an open brace");
        if let Ok(path) = std::env::var("PATH") {
            assert_eq!(expand("$PATH/ws.root"), Some(format!("{path}/ws.root")));
            assert_eq!(expand("a/${PATH}b"), Some(format!("a/{path}b")));
            assert_eq!(expand("$(PATH)"), Some(path));
        }
        if let Ok(home) = std::env::var("HOME") {
            assert_eq!(expand("~/ws.root"), Some(format!("{home}/ws.root")));
        }
        assert_eq!(expand("~other/ws.root").as_deref(), Some("~other/ws.root"));
    }

    #[test]
    fn formulas_against_what_the_workspace_holds() {
        let mut w = RateParams::default();
        w.var("beta").unwrap();
        w.var("e").unwrap();
        assert_eq!(w.formula("f1", "@0*2", "beta"), None);
        assert_eq!(w.held["f1"], Held::Function);
        // a number over a formula; a formula over anything
        assert!(w.var("f1").is_err());
        assert_eq!(w.formula("beta", "@7", "nobody"), None);
        // arguments: unknown, empty, counted once
        assert_eq!(w.formula("f2", "@0", "gamma").unwrap().0, 5);
        assert_eq!(w.formula("f2", "@0", "beta,").unwrap().0, 5);
        assert_eq!(w.formula("f2", "@0+@1", "beta,beta").unwrap().0, 4);
        assert_eq!(w.formula("f2", "@0+@1", "beta,e"), None);
        // by name: an argument is fine, a parameter that is not one is not; numbers and calls are neither
        assert_eq!(w.formula("f3", "beta*1e-3+2.E2+.5e1", "beta"), None);
        assert_eq!(w.formula("f4", "e*2", "beta").unwrap().0, 4);
        assert_eq!(w.formula("f4", "TMath::Exp(@0)+e(1)+a.e", "beta"), None);
        assert_eq!(w.formula("f5", "(@0", "beta").unwrap().0, 4);
        assert_eq!(w.formula("f5", "@0)(", "beta").unwrap().0, 4);
        assert!(!w.held.contains_key("f5"));
        // once something came from a workspace file, a name not held may be there all the same
        w.imported("alpha");
        assert_eq!(w.formula("f6", "@0*@5", "nobody"), None);
        assert_eq!(w.held["f6"], Held::Imported);
    }
}
