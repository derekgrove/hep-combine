//! The card as Combine reads it, with every problem `text2workspace.py` would stop on collected in one pass.
//!
//! Follows Combine's `DatacardParser.py` (`parseCard`) for the text and `ShapeTools.py` (`prepareAllShapes`,
//! `getShape`, `getExtraNorm`) for the shapes files, both from the `main` branch: where Combine raises, this records
//! an error with the line (and the columns of the word) and goes on. `datacard::read` stays strict; this pass does
//! not replace it. What Combine accepts but `datacard.rs` refuses is reported as `notSupportedByHepCombine`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use super::hists::{resolve, Fetched, Files, H};
use super::text::{python_space, split, Word};
use super::{Finding, Options, Severity};
use crate::datacard::matches as fnmatch;
use crate::pyfmt::g;

/// A (bin, process) of the rate block.
#[derive(Debug, Clone)]
pub struct Cell {
    pub bin: String,
    pub process: String,
    pub signal: bool,
    /// The rate line's value (after `-1` is replaced by the histogram's integral).
    pub rate: f64,
    pub line: usize,
    pub columns: (usize, usize),
    /// A shapes line gives it a histogram (or a RooWorkspace pdf), so a rate of `-1` means the integral.
    pub shaped: bool,
}

/// One entry of a nuisance line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Entry {
    /// `k` (a kappa for lnN, a scale for shapes, alpha for gmN).
    Value(f64),
    /// `kd/ku`.
    Asym(f64, f64),
}

/// A nuisance line with one entry per cell (`None` for `-` and 0).
#[derive(Debug, Clone)]
pub struct Nuisance {
    pub line: usize,
    pub name: String,
    pub pdf: String,
    pub columns: (usize, usize),
    /// One per cell (`None` for `-`), padded with `None` when the line is short.
    pub entries: Vec<Option<Entry>>,
    /// The line has fewer entries than there are cells.
    pub short: bool,
    /// Combine keeps it: an entry other than `-`, 0 (or 1 for lnN) on a cell with a non-zero rate (`parseCard`'s
    /// cleanup of systematics with no effect).
    pub effective: bool,
}

/// A histogram read for the card: nominal (`nuisance` None), data (`process` data_obs) or a variation.
#[derive(Debug, Clone)]
pub struct Loaded {
    pub channel: String,
    pub process: String,
    pub nuisance: Option<String>,
    /// `Up` or `Down`.
    pub variation: Option<&'static str>,
    pub object: String,
    pub h: H,
}

/// What the model checks need of the card.
#[derive(Debug, Clone, Default)]
pub struct Card {
    pub bins: Vec<String>,
    pub observation: Vec<f64>,
    /// The observation line and its entries' columns.
    pub observation_at: Option<(usize, Vec<(usize, usize)>)>,
    pub cells: Vec<Cell>,
    pub nuisances: Vec<Nuisance>,
    /// Every parameter name the card declares (nuisance lines, rateParam, param, extArg, flatParam), with its line.
    pub names: Vec<(String, usize)>,
    pub hists: Vec<Loaded>,
    /// The autoMCStats lines: channel (or pattern), threshold, include-signal.
    pub auto: Vec<(String, f64, bool)>,
    /// Whether the text was read to the end of its process block.
    pub complete: bool,
    /// The card has a `shapes` line, well formed or not (so a rate of `-1` asks for an integral).
    pub has_shapes: bool,
}

/// The pdf types and directives Combine knows (`parseCard`).
const KNOWN: &[&str] = &[
    "lnN",
    "lnU",
    "gmM",
    "trG",
    "gmN",
    "unif",
    "dFD",
    "dFD2",
    "constr",
    "param",
    "flatParam",
    "extArg",
    "rateParam",
    "discrete",
    "edit",
    "group",
    "autoMCStats",
];

fn is_entry_pdf(pdf: &str) -> bool {
    matches!(
        pdf,
        "lnN" | "lnU" | "gmM" | "trG" | "gmN" | "unif" | "dFD" | "dFD2"
    ) || pdf.starts_with("shape")
}

struct Out<'a> {
    findings: &'a mut Vec<Finding>,
}

impl Out<'_> {
    fn at(
        &mut self,
        rule: &'static str,
        severity: Severity,
        line: usize,
        word: Option<&Word>,
        message: String,
    ) {
        let mut f = Finding::new(rule, severity, message).line(line);
        if let Some(w) = word {
            f = f.columns(w.columns());
        }
        self.findings.push(f);
    }
}

fn parse_f64(w: &Word) -> Option<f64> {
    w.text.parse::<f64>().ok()
}

/// `w` as a number: a `badNumber` finding when it is not one, a `nonFinite` one when it is NaN or infinite.
fn number_at(out: &mut Out, line: usize, w: &Word, what: &str) -> Option<f64> {
    match w.text.parse::<f64>() {
        Ok(v) => {
            if !v.is_finite() {
                out.at(
                    "nonFinite",
                    Severity::Error,
                    line,
                    Some(w),
                    format!("{what} is {}", w.text),
                );
            }
            Some(v)
        }
        Err(_) => {
            out.at(
                "badNumber",
                Severity::Error,
                line,
                Some(w),
                format!("{what} '{}' is not a number", w.text),
            );
            None
        }
    }
}

/// The text of `raw` without a comment, as Combine's nuisance section strips it (`strip`: from a `#` that is not the
/// first character), and whether there was one.
fn strip_comment(raw: &str) -> (&str, bool) {
    match raw.find('#') {
        Some(i) if i > 0 => (raw[..i].trim_end(), true),
        _ => (raw.trim_end(), false),
    }
}

/// Read the card for the structure checks, appending their findings to `findings`.
pub fn read(
    path: &str,
    text: &str,
    o: &Options,
    files: &mut Files,
    findings: &mut Vec<Finding>,
) -> Card {
    let mut out = Out { findings };
    let mut card = Card::default();
    let lines: Vec<&str> = text.lines().collect();

    // ---- the header, up to the rate line (parseCard's first loop) ----
    // (line, value) of each header line
    let (mut imax, mut jmax, mut kmax) = (
        None::<(usize, i64)>,
        None::<(usize, i64)>,
        None::<(usize, i64)>,
    );
    let mut binline: Vec<Word> = Vec::new();
    let mut bins_declared = false;
    let mut process_names: Option<(usize, Vec<Word>)> = None;
    let mut process_ids: Option<(usize, Vec<Word>)> = None;
    let mut shapes: Vec<(usize, Vec<Word>)> = Vec::new();
    let mut rate_at: Option<usize> = None;
    for (index, raw) in lines.iter().enumerate() {
        let n = index + 1;
        let words = split(raw, python_space);
        let Some(first) = words.first() else { continue };
        let key = first.text.clone();
        let key = key.as_str();
        let header = matches!(
            key,
            "imax"
                | "jmax"
                | "kmax"
                | "shapes"
                | "observation"
                | "Observation"
                | "bin"
                | "process"
                | "rate"
        );
        // Combine does not strip comments in the header; hep-combine and this pass do
        let (stripped, had_comment) = strip_comment(raw);
        let words = if had_comment {
            split(stripped, python_space)
        } else {
            words
        };
        if words.is_empty() {
            continue;
        }
        if header && had_comment {
            match key {
                // parseCard reads only f[1] of these
                "imax" | "jmax" | "kmax" => {}
                // the comment's words are extra entries: the systematic pattern when there is only a nominal one
                "shapes" => {
                    let kept = split(stripped, python_space).len();
                    let why = if kept == 5 {
                        "with only a nominal pattern before it, Combine takes the comment's first word as the systematic pattern, so every shape nuisance on this line fails (\"Failed to find #...\"); hep-combine strips it"
                    } else {
                        "Combine keeps the comment's words as extra entries of the line and ignores them here; hep-combine strips it"
                    };
                    out.at("inlineComment", Severity::Warning, n, None, format!("an inline comment on a shapes line: {why}"));
                }
                _ => out.at("inlineComment", Severity::Error, n, None, format!("an inline comment on the '{key}' line: Combine does not strip comments before the rate line, so it reads the comment's words as entries")),
            }
        }
        if !header {
            if key.starts_with('#') || key.starts_with("--") {
                continue;
            }
            match words.get(1) {
                Some(w) if is_entry_pdf(&w.text) || KNOWN.contains(&w.text.as_str()) => out.at(
                    "ignoredLine",
                    Severity::Warning,
                    n,
                    Some(&words[0]),
                    format!("'{}' ({}) comes before the rate line: Combine ignores it (hep-combine stops on it); nuisances go after the bin/process/process/rate block", words[0].text, w.text),
                ),
                _ => out.at("ignoredLine", Severity::Warning, n, Some(&words[0]), format!("'{key}' is not a header keyword (imax, jmax, kmax, shapes, bin, observation, process, rate): Combine ignores this line")),
            }
            continue;
        }
        match key {
            "imax" | "jmax" | "kmax" => {
                let Some(v) = words.get(1) else {
                    out.at(
                        "badNumber",
                        Severity::Error,
                        n,
                        Some(&words[0]),
                        format!("'{key}' needs a value"),
                    );
                    continue;
                };
                if v.text == "*" {
                    continue;
                }
                match v.text.parse::<i64>() {
                    Ok(x) => {
                        let slot = match key {
                            "imax" => &mut imax,
                            "jmax" => &mut jmax,
                            _ => &mut kmax,
                        };
                        *slot = Some((n, x));
                    }
                    Err(_) => out.at(
                        "badNumber",
                        Severity::Error,
                        n,
                        Some(v),
                        format!("'{key} {}': expected an integer or *", v.text),
                    ),
                }
            }
            "shapes" => {
                card.has_shapes = true;
                if words.len() < 4 || (words.len() == 4 && words[3].text != "FAKE") {
                    out.at("badShapesLine", Severity::Error, n, Some(&words[0]), "malformed shapes line: expected shapes <process> <channel> <file> <histogram> [<systematic histogram>], or shapes <process> <channel> FAKE".into());
                    continue;
                }
                if let Some((first, _)) = shapes
                    .iter()
                    .find(|(_, w)| w[1].text == words[1].text && w[2].text == words[2].text)
                {
                    out.at("badShapesLine", Severity::Error, n, Some(&words[0]), format!("duplicate shapes line for process '{}', channel '{}' (first on line {first})", words[1].text, words[2].text));
                    continue;
                }
                shapes.push((n, words));
            }
            "observation" | "Observation" => {
                let mut values = Vec::new();
                for w in &words[1..] {
                    values.push(number_at(&mut out, n, w, "an observation").unwrap_or(f64::NAN));
                }
                if let Some((at, i)) = imax {
                    if values.len() as i64 != i {
                        out.at(
                            "headerCount",
                            Severity::Error,
                            n,
                            Some(&words[0]),
                            format!("{} observations but imax {i} (line {at})", values.len()),
                        );
                    }
                }
                if !binline.is_empty() {
                    if binline.len() != values.len() {
                        out.at(
                            "columnCount",
                            Severity::Error,
                            n,
                            Some(&words[0]),
                            format!(
                                "{} observations for the {} bins of the bin line above",
                                values.len(),
                                binline.len()
                            ),
                        );
                    }
                    card.bins = binline.iter().map(|w| w.text.clone()).collect();
                    bins_declared = true;
                    binline.clear();
                }
                card.observation = values;
                card.observation_at = Some((n, words[1..].iter().map(|w| w.columns()).collect()));
            }
            "bin" => {
                binline = words[1..].to_vec();
                for w in &binline {
                    if w.text.starts_with(|c: char| c.is_ascii_digit()) {
                        out.at(
                            "badBinName",
                            Severity::Error,
                            n,
                            Some(w),
                            format!(
                                "bin '{}' starts with a digit, which Combine refuses",
                                w.text
                            ),
                        );
                    }
                }
            }
            "process" => {
                if process_names.is_none() {
                    if binline.len() != words.len() - 1 {
                        out.at(
                            "columnCount",
                            Severity::Error,
                            n,
                            Some(&words[0]),
                            format!(
                                "{} processes for the {} entries of the bin line",
                                words.len() - 1,
                                binline.len()
                            ),
                        );
                    }
                    process_names = Some((n, words[1..].to_vec()));
                    continue;
                }
                let (mut names_at, mut names) = process_names.clone().unwrap();
                let (mut ids_at, mut ids) = (n, words[1..].to_vec());
                let integer = |w: &Word| {
                    w.text
                        .strip_prefix('-')
                        .unwrap_or(&w.text)
                        .starts_with(|c: char| c.is_ascii_digit())
                };
                if names.first().is_some_and(integer) && !ids.first().is_some_and(integer) {
                    std::mem::swap(&mut names, &mut ids);
                    std::mem::swap(&mut names_at, &mut ids_at);
                }
                if ids.len() != names.len() {
                    out.at(
                        "columnCount",
                        Severity::Error,
                        n,
                        Some(&words[0]),
                        format!(
                            "the two process lines have {} and {} entries",
                            names.len(),
                            ids.len()
                        ),
                    );
                }
                process_names = Some((names_at, names));
                process_ids = Some((ids_at, ids));
            }
            "rate" => {
                let (Some((_, names)), Some((ids_at, ids))) = (&process_names, &process_ids) else {
                    out.at(
                        "missingLine",
                        Severity::Error,
                        n,
                        Some(&words[0]),
                        "the rate line needs the two process lines (names and indices) before it"
                            .into(),
                    );
                    rate_at = Some(index);
                    break;
                };
                let width = binline.len().min(names.len()).min(ids.len());
                if words.len() - 1 != binline.len().min(names.len()) {
                    out.at(
                        "columnCount",
                        Severity::Error,
                        n,
                        Some(&words[0]),
                        format!(
                            "{} rates for {} (bin, process) entries",
                            words.len() - 1,
                            binline.len().min(names.len())
                        ),
                    );
                }
                let mut signal_of: HashMap<String, (bool, usize)> = HashMap::new();
                for k in 0..width.min(words.len() - 1) {
                    let id = match ids[k].text.parse::<i64>() {
                        Ok(id) => id,
                        Err(_) => {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                *ids_at,
                                Some(&ids[k]),
                                format!("process index '{}' is not an integer", ids[k].text),
                            );
                            continue;
                        }
                    };
                    let rate = number_at(
                        &mut out,
                        n,
                        &words[k + 1],
                        &format!("the rate of {} in {}", names[k].text, binline[k].text),
                    )
                    .unwrap_or(f64::NAN);
                    let (b, p) = (binline[k].text.clone(), names[k].text.clone());
                    let signal = id <= 0;
                    match signal_of.get(&p) {
                        Some(&(s, _)) if s != signal => out.at(
                            "signalBackgroundConflict",
                            Severity::Error,
                            *ids_at,
                            Some(&ids[k]),
                            format!("process {p} is signal in some bins and background in others"),
                        ),
                        _ => {
                            signal_of.entry(p.clone()).or_insert((signal, k));
                        }
                    }
                    card.cells.push(Cell {
                        bin: b,
                        process: p,
                        signal,
                        rate,
                        line: n,
                        columns: words[k + 1].columns(),
                        shaped: false,
                    });
                }
                rate_at = Some(index);
                break;
            }
            _ => unreachable!(),
        }
    }
    let Some(rate_index) = rate_at else {
        let missing: Vec<&str> = [
            ("observation", !card.observation.is_empty() || bins_declared),
            ("process", process_ids.is_some()),
            ("rate", false),
        ]
        .iter()
        .filter(|(_, ok)| !ok)
        .map(|(k, _)| *k)
        .collect();
        out.findings.push(Finding::new(
            "missingLine",
            Severity::Error,
            format!(
                "no bin/process/process/rate block: missing {}",
                missing.join(", ")
            ),
        ));
        return card;
    };
    card.complete = true;

    // bins: from the observation's bin line, else from the process block (a one-bin card may omit the first)
    let mut processes: Vec<String> = Vec::new();
    for c in &card.cells {
        if !processes.contains(&c.process) {
            processes.push(c.process.clone());
        }
    }
    if bins_declared {
        for c in &card.cells {
            if !card.bins.contains(&c.bin) {
                out.at(
                    "unknownName",
                    Severity::Error,
                    c.line,
                    None,
                    format!(
                        "bin {} of the process block is not among the declared bins ({})",
                        c.bin,
                        card.bins.join(", ")
                    ),
                );
            }
        }
    } else {
        for c in &card.cells {
            if !card.bins.contains(&c.bin) {
                card.bins.push(c.bin.clone());
            }
        }
        if card.observation.is_empty() {
            out.findings.push(Finding::new("notSupportedByHepCombine", Severity::Info, "the card has no observation line: Combine accepts that (toys or Asimov only); hep-combine needs one"));
        } else if card.observation.len() != card.bins.len() {
            if let Some((l, _)) = card.observation_at {
                out.at(
                    "columnCount",
                    Severity::Error,
                    l,
                    None,
                    format!(
                        "{} observations for {} bins",
                        card.observation.len(),
                        card.bins.len()
                    ),
                );
            }
        }
    }
    if let Some((at, i)) = imax {
        if card.bins.len() as i64 != i {
            out.at(
                "headerCount",
                Severity::Error,
                at,
                None,
                format!("imax {i}, but the card has {} bins", card.bins.len()),
            );
        }
    }
    if let Some((at, j)) = jmax {
        if processes.len() as i64 != j + 1 {
            out.at("headerCount", Severity::Error, at, None, format!("jmax {j}, but the card has {} processes (jmax counts the processes after the first)", processes.len()));
        }
    }
    if !card.cells.is_empty() && !card.cells.iter().any(|c| c.signal) {
        out.at(
            "noSignal",
            Severity::Error,
            card.cells[0].line,
            None,
            "no signal process (index <= 0): Combine stops unless run with --allowNoSignal".into(),
        );
    }
    let mut seen: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, c) in card.cells.iter().enumerate() {
        if let Some(&first) = seen.get(&(c.bin.as_str(), c.process.as_str())) {
            out.findings.push(Finding::new("duplicateCell", Severity::Error, format!("({}, {}) appears twice in the process block (entries {} and {}): Combine keeps the last of them, hep-combine stops", c.bin, c.process, first + 1, i + 1)).channel(&c.bin).process(&c.process).line(c.line).columns(c.columns));
        } else {
            seen.insert((c.bin.as_str(), c.process.as_str()), i);
        }
    }

    // ---- nuisances and directives (parseCard's second loop) ----
    let n_cells = card.cells.len();
    let mut pdf_of: HashMap<String, (String, usize)> = HashMap::new();
    let mut groups: HashMap<String, usize> = HashMap::new();
    let mut group_members: Vec<(usize, String, Word)> = Vec::new();
    let mut params: Vec<(usize, Word)> = Vec::new();
    let mut auto_lines: Vec<(usize, String, Option<bool>, i64)> = Vec::new();
    // parseCard appends every line of entries to ret.systs, effect or not, and every param and constr line; its
    // cleanup drops a line with no effect and lowers the declared count with it, so kmax must count them all
    let mut kmax_count: i64 = 0;
    // the names `Datacard.getAllVariables` knows, besides the nuisance lines Combine keeps
    let mut existing: HashSet<String> = HashSet::new();
    let mut kmax_unknown = false;
    let mut gamma_bumped: HashSet<usize> = HashSet::new();
    for (index, raw) in lines.iter().enumerate().skip(rate_index + 1) {
        let n = index + 1;
        if raw.starts_with("--") || raw.starts_with('#') {
            continue;
        }
        let (stripped, had_comment) = strip_comment(raw);
        let words = split(stripped, python_space);
        if words.len() == 1 {
            out.at(
                "ignoredLine",
                Severity::Warning,
                n,
                Some(&words[0]),
                format!(
                    "'{}' alone on a line: Combine skips it, hep-combine stops on it",
                    words[0].text
                ),
            );
            continue;
        }
        if words.is_empty() {
            continue;
        }
        if had_comment {
            out.at("inlineComment", Severity::Warning, n, None, "an inline comment: Combine and hep-combine strip it, but CombineHarvester (ValidateDatacards.py) does not, and skips this line or stops on it".into());
        }
        let mut name = words[0].text.clone();
        if let Some(base) = name.strip_suffix("[nofloat]") {
            name = base.to_string();
        }
        let pdf = words[1].text.as_str();
        if let Some((other, first)) = pdf_of.get(&name) {
            let lnn_vs_shape =
                (other == "lnN" && pdf == "shape") || (other == "shape" && pdf == "lnN");
            if lnn_vs_shape {
                out.at("mixedNuisanceTypes", Severity::Error, n, Some(&words[1]), format!("{name} is {other} on line {first} and {pdf} here: Combine refuses lnN and shape for one nuisance (use shape?)"));
            } else if is_entry_pdf(pdf) && is_entry_pdf(other) {
                if other == pdf {
                    out.at("duplicateNuisance", Severity::Warning, n, Some(&words[0]), format!("{name} is declared again (first on line {first}); keep one line per nuisance"));
                } else {
                    out.at(
                        "mixedNuisanceTypes",
                        Severity::Warning,
                        n,
                        Some(&words[1]),
                        format!("{name} is {other} on line {first} and {pdf} here"),
                    );
                }
            }
        }
        let (args_n, numbers): (usize, &[Word]) = match pdf {
            p if is_entry_pdf(p) && !matches!(p, "gmN" | "unif" | "dFD" | "dFD2") => {
                (0, &words[2..])
            }
            "gmN" => {
                // (Python's int() of the word, and a count: Combine stops at 2.0 as at 2.5)
                match words.get(2).map(|w| w.text.parse::<i64>()) {
                    Some(Ok(count)) if count >= 0 => {}
                    _ => out.at(
                        "badNumber",
                        Severity::Error,
                        n,
                        words.get(2).or(Some(&words[1])),
                        format!("gmN {name}: N must be a whole number, 0 or more"),
                    ),
                }
                (1, words.get(3..).unwrap_or(&[]))
            }
            "unif" => (2, words.get(4..).unwrap_or(&[])),
            "dFD" | "dFD2" => (1, words.get(3..).unwrap_or(&[])),
            _ => (0, &[][..]),
        };
        let _ = args_n;
        match pdf {
            p if is_entry_pdf(p) => {}
            "constr" => {
                kmax_count += 1;
                if words.len() < 4 || words.len() > 5 {
                    out.at(
                        "badSyntax",
                        Severity::Error,
                        n,
                        Some(&words[1]),
                        format!(
                            "constr {name}: expected '<name> constr <formula> [<args>] <delta>'"
                        ),
                    );
                } else {
                    let delta_word = words.last().unwrap();
                    let raw_delta = if let Some((_, rest)) = delta_word.text.split_once('[') {
                        rest.strip_suffix(']').unwrap_or(rest)
                    } else {
                        delta_word.text.as_str()
                    };
                    match raw_delta.parse::<f64>() {
                        Ok(v) if !v.is_finite() => {
                            out.at(
                                "nonFinite",
                                Severity::Error,
                                n,
                                Some(delta_word),
                                format!("constr {name}: delta is {}", delta_word.text),
                            );
                        }
                        Ok(v) if v <= 0.0 => {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                n,
                                Some(delta_word),
                                format!(
                                    "constr {name}: delta must be > 0, got {}",
                                    delta_word.text
                                ),
                            );
                        }
                        Err(_) => {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                n,
                                Some(delta_word),
                                format!(
                                    "constr {name}: '{}' is not a valid positive delta",
                                    delta_word.text
                                ),
                            );
                        }
                        Ok(_) => {}
                    }
                }
                existing.insert(name.clone());
                card.names.push((name, n));
                continue;
            }
            "discrete" => {
                if words.len() != 2 {
                    out.at(
                        "badSyntax",
                        Severity::Error,
                        n,
                        words.get(2),
                        format!(
                            "discrete {name}: expected '<name> discrete' with no extra arguments"
                        ),
                    );
                }
                existing.insert(name.clone());
                card.names.push((name, n));
                continue;
            }
            "edit" => {
                kmax_unknown = true;
                let word_strs: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
                let place = format!("{path}:{n}");
                match crate::cards::nuisance_edit::parse_edit_words(&word_strs, &place) {
                    Ok(edit) => {
                        for created in edit.created_names() {
                            existing.insert(created.to_string());
                        }
                    }
                    Err(e) => {
                        out.at(
                            "badSyntax",
                            Severity::Error,
                            n,
                            words.get(2).or(Some(&words[1])),
                            e.0,
                        );
                    }
                }
                continue;
            }
            "param" => {
                if words.len() < 4 {
                    out.at(
                        "badSyntax",
                        Severity::Error,
                        n,
                        Some(&words[1]),
                        format!("param {name} needs a mean and a sigma"),
                    );
                } else {
                    for w in &words[2..4] {
                        let ok = match w.text.split_once('/') {
                            Some((a, b)) => a.parse::<f64>().is_ok() && b.parse::<f64>().is_ok(),
                            None => w.text.parse::<f64>().is_ok(),
                        };
                        if !ok {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                n,
                                Some(w),
                                format!("param {name}: '{}' is not a number", w.text),
                            );
                        }
                    }
                }
                kmax_count += 1;
                existing.insert(name.clone());
                params.push((n, words[0].clone()));
                if let Some((other, first)) = pdf_of.get(&name) {
                    if is_entry_pdf(other) {
                        out.at(
                            "mixedNuisanceTypes",
                            Severity::Warning,
                            n,
                            Some(&words[0]),
                            format!("{name} is {other} on line {first} and also has a param line"),
                        );
                    }
                }
                card.names.push((name, n));
                continue;
            }
            "flatParam" => {
                existing.insert(name.clone());
                card.names.push((name, n));
                continue;
            }
            "extArg" => {
                if words.get(2).is_some_and(|w| w.text.contains(".root:")) {
                    out.at("notSupportedByHepCombine", Severity::Info, n, Some(&words[2]), format!("extArg {name} from a RooWorkspace is valid for Combine but not supported by hep-combine"));
                }
                existing.insert(name.clone());
                card.names.push((name, n));
                continue;
            }
            "rateParam" => {
                existing.insert(name.clone());
                card.names.push((name.clone(), n));
                if words.len() < 5 || words.len() > 6 {
                    out.at("badSyntax", Severity::Error, n, Some(&words[1]), format!("rateParam {name}: expected <name> rateParam <channel> <process> <initial value> [range], or a formula and its arguments"));
                    continue;
                }
                let (b, p) = (&words[2], &words[3]);
                if words[4].text.contains(".root") && words[4].text.contains(':') {
                    out.at("notSupportedByHepCombine", Severity::Info, n, Some(&words[4]), format!("rateParam {name} from a RooWorkspace is valid for Combine but not supported by hep-combine"));
                } else if words[4].text.parse::<f64>().is_err()
                    && words
                        .get(5)
                        .is_none_or(|w| w.text.contains('[') && w.text.contains(']'))
                {
                    // the value of a line of five words, and of a line that ends in a range, is a number to Combine
                    out.at("badSyntax", Severity::Error, n, Some(&words[4]), format!("rateParam {name}: \"{}\" is not a number, and a formula needs its arguments after it (Combine: could not convert string to float)", words[4].text));
                }
                if b.text.contains('*') || p.text.contains('*') {
                    let found = card
                        .cells
                        .iter()
                        .any(|c| fnmatch(&p.text, &c.process) && fnmatch(&b.text, &c.bin))
                        || processes.iter().any(|pr| fnmatch(&p.text, pr))
                            && card.bins.iter().any(|bn| fnmatch(&b.text, bn));
                    if !found {
                        out.at("unknownName", Severity::Error, n, Some(&words[2]), format!("rateParam {name} with process '{}' bin '{}' doesn't match anything", p.text, b.text));
                    }
                } else if !card.bins.contains(&b.text) || !processes.contains(&p.text) {
                    let w = if !card.bins.contains(&b.text) { b } else { p };
                    out.at(
                        "unknownName",
                        Severity::Error,
                        n,
                        Some(w),
                        format!(
                            "rateParam {name}: no such channel/process '{}/{}'",
                            b.text, p.text
                        ),
                    );
                } else if !card
                    .cells
                    .iter()
                    .any(|c| c.bin == b.text && c.process == p.text)
                {
                    out.at("unknownName", Severity::Warning, n, Some(p), format!("rateParam {name}: process {} has no entry in bin {}, so it scales nothing there", p.text, b.text));
                }
                continue;
            }
            "group" => {
                let rest = &words[2..];
                let Some(tok) = rest.first() else {
                    out.at(
                        "badSyntax",
                        Severity::Error,
                        n,
                        Some(&words[1]),
                        format!("group {name}: empty line after 'group'"),
                    );
                    continue;
                };
                match tok.text.as_str() {
                    "=" => {
                        if let Some(first) = groups.get(&name) {
                            out.at("badSyntax", Severity::Error, n, Some(tok), format!("group {name} is defined again with '=' (first on line {first}); use '+=' to add to it"));
                        }
                        groups.entry(name.clone()).or_insert(n);
                    }
                    "+=" => {
                        if !groups.contains_key(&name) {
                            out.at("badSyntax", Severity::Error, n, Some(tok), format!("group {name}: '+=' before the group is defined"));
                        }
                    }
                    _ => out.at("badSyntax", Severity::Error, n, Some(tok), format!("group {name}: the first thing after 'group' must be '=' or '+=', not '{}' (hep-combine accepts it)", tok.text)),
                }
                let members = if matches!(tok.text.as_str(), "=" | "+=") {
                    &rest[1..]
                } else {
                    rest
                };
                group_members.extend(members.iter().map(|w| (n, name.clone(), w.clone())));
                continue;
            }
            "autoMCStats" => {
                if words.len() > 5 {
                    out.at("badSyntax", Severity::Error, n, Some(&words[1]), "autoMCStats takes: channel autoMCStats threshold [include-signal] [hist-mode]".into());
                    continue;
                }
                let threshold = words.get(2).and_then(parse_f64);
                if threshold.is_none() {
                    out.at(
                        "badNumber",
                        Severity::Error,
                        n,
                        words.get(2).or(Some(&words[1])),
                        "autoMCStats needs a numeric threshold".into(),
                    );
                }
                let include = match words.get(3) {
                    Some(w) => match w.text.parse::<i64>() {
                        Ok(v) => Some(v != 0),
                        Err(_) => {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                n,
                                Some(w),
                                format!(
                                    "autoMCStats include-signal '{}' is not an integer",
                                    w.text
                                ),
                            );
                            None
                        }
                    },
                    None => Some(false),
                };
                let mode = match words.get(4) {
                    Some(w) => w.text.parse::<i64>().unwrap_or_else(|_| {
                        out.at(
                            "badNumber",
                            Severity::Error,
                            n,
                            Some(w),
                            format!("autoMCStats hist-mode '{}' is not an integer", w.text),
                        );
                        1
                    }),
                    None => 1,
                };
                if words[0].text.contains('*') {
                    if !card.bins.iter().any(|b| fnmatch(&words[0].text, b)) {
                        out.at(
                            "unknownName",
                            Severity::Warning,
                            n,
                            Some(&words[0]),
                            format!("autoMCStats pattern '{}' matches no channel", words[0].text),
                        );
                    }
                } else if !card.bins.contains(&words[0].text) {
                    out.at(
                        "unknownName",
                        Severity::Error,
                        n,
                        Some(&words[0]),
                        format!("autoMCStats: no such channel '{}'", words[0].text),
                    );
                }
                if words[0].text != "*" && words[0].text.contains('*') {
                    out.at("officialToolReadsDifferently", Severity::Info, n, Some(&words[0]), format!("autoMCStats '{}': CombineHarvester takes the channel literally (only '*' means every channel), so ValidateDatacards.py makes no autoMCStats checks for these channels", words[0].text));
                }
                if let (Some(t), Some(inc)) = (threshold, include) {
                    card.auto.push((words[0].text.clone(), t, inc));
                }
                auto_lines.push((n, words[0].text.clone(), include, mode));
                continue;
            }
            _ => {
                out.at(
                    "unknownDirective",
                    Severity::Error,
                    n,
                    Some(&words[1]),
                    format!("unsupported pdf or directive '{pdf}' ({name})"),
                );
                continue;
            }
        }
        // a line of entries
        pdf_of.entry(name.clone()).or_insert((pdf.to_string(), n));
        card.names.push((name.clone(), n));
        if numbers.len() < n_cells {
            out.at(
                "nuisanceColumnCount",
                Severity::Error,
                n,
                Some(&words[0]),
                format!(
                    "{name} has {} entries for {n_cells} (bin, process) entries",
                    numbers.len()
                ),
            );
        } else if numbers.len() > n_cells {
            out.at(
                "nuisanceColumnCount",
                Severity::Warning,
                n,
                Some(&numbers[n_cells]),
                format!("{name} has {} entries for {n_cells} (bin, process) entries: Combine ignores the extra ones, CombineHarvester (ValidateDatacards.py) skips the whole line, hep-combine stops", numbers.len()),
            );
        }
        kmax_count += 1;
        let mut entries = vec![None; n_cells];
        for (k, w) in numbers.iter().enumerate().take(n_cells) {
            let cell = &card.cells[k];
            let entry = if let Some((a, b)) = w.text.split_once('/') {
                if !matches!(pdf, "lnN" | "lnU") && !pdf.contains('?') {
                    out.at("badNumber", Severity::Error, n, Some(w), format!("{name}: asymmetric entries are allowed only for log-normals, not {pdf}"));
                }
                match (a.parse::<f64>(), b.parse::<f64>()) {
                    (Ok(a), Ok(b)) => {
                        if !a.is_finite() || !b.is_finite() {
                            out.at(
                                "nonFinite",
                                Severity::Error,
                                n,
                                Some(w),
                                format!(
                                    "{name}: the entry for {} in {} is {}",
                                    cell.process, cell.bin, w.text
                                ),
                            );
                        }
                        if a <= 0.0 || b <= 0.0 {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                n,
                                Some(w),
                                format!(
                                    "{name}: '{}' on ({}, {}) would give NaN (kappas must be > 0)",
                                    w.text, cell.bin, cell.process
                                ),
                            );
                        }
                        Some(Entry::Asym(a, b))
                    }
                    _ => {
                        out.at(
                            "badNumber",
                            Severity::Error,
                            n,
                            Some(w),
                            format!("{name}: '{}' is not a number", w.text),
                        );
                        None
                    }
                }
            } else if w.text.chars().all(|c| c == '-') {
                None
            } else {
                match w.text.parse::<f64>() {
                    Ok(v) => {
                        if !v.is_finite() {
                            out.at(
                                "nonFinite",
                                Severity::Error,
                                n,
                                Some(w),
                                format!(
                                    "{name}: the entry for {} in {} is {}",
                                    cell.process, cell.bin, w.text
                                ),
                            );
                        }
                        if v < 0.0 && !matches!(pdf, "trG" | "dFD" | "dFD2") {
                            out.at("badNumber", Severity::Error, n, Some(w), format!("{name}: '{}' on ({}, {}) would give NaN (entries must be >= 0)", w.text, cell.bin, cell.process));
                        }
                        if pdf == "gmN" && cell.rate == 0.0 && v != 0.0 {
                            gamma_bumped.insert(k); // Combine sets such a rate to 1e-6
                        }
                        (v != 0.0).then_some(Entry::Value(v))
                    }
                    Err(_) => {
                        out.at(
                            "badNumber",
                            Severity::Error,
                            n,
                            Some(w),
                            format!("{name}: '{}' is not a number", w.text),
                        );
                        None
                    }
                }
            };
            entries[k] = entry;
        }
        if pdf == "gmN" {
            if let Some(Ok(big_n)) = words.get(2).map(|w| w.text.parse::<f64>()) {
                for (k, e) in entries.iter().enumerate() {
                    if let Some(Entry::Value(alpha)) = e {
                        let rate = card.cells[k].rate;
                        if (alpha * big_n - rate).abs() > (0.05 * rate.max(1.0)).max(*alpha)
                            && rate != 0.0
                        {
                            out.at(
                                "badNumber",
                                Severity::Error,
                                n,
                                numbers.get(k),
                                format!(
                                    "gmN {name}: alpha x N = {} but the rate of ({}, {}) is {}",
                                    g(alpha * big_n, 6),
                                    card.cells[k].bin,
                                    card.cells[k].process,
                                    g(rate, 6)
                                ),
                            );
                        }
                    }
                }
            }
        }
        card.nuisances.push(Nuisance {
            line: n,
            name,
            pdf: pdf.to_string(),
            columns: words[0].columns(),
            entries,
            short: numbers.len() < n_cells,
            effective: false,
        });
    }
    for k in gamma_bumped {
        if card.cells[k].rate == 0.0 {
            card.cells[k].rate = 1e-6;
        }
    }
    for nu in &mut card.nuisances {
        nu.effective = nu.entries.iter().zip(&card.cells).any(|(e, c)| {
            let null = match e {
                None => true,
                Some(Entry::Value(v)) => nu.pdf == "lnN" && *v == 1.0,
                Some(Entry::Asym(..)) => false,
            };
            !null && c.rate != 0.0
        });
        if nu.effective {
            existing.insert(nu.name.clone());
        }
    }

    // channels with nothing (or no background) in them
    for b in &card.bins {
        let in_bin: Vec<&Cell> = card.cells.iter().filter(|c| &c.bin == b).collect();
        if in_bin.iter().all(|c| c.rate == 0.0) {
            out.findings.push(
                Finding::new(
                    "emptyChannel",
                    Severity::Error,
                    format!("channel {b} has no process contributing to it (every rate is 0)"),
                )
                .channel(b),
            );
        } else if in_bin.iter().all(|c| c.rate == 0.0 || c.signal) {
            out.findings.push(Finding::new("emptyChannel", Severity::Error, format!("channel {b} has no background contributing to it: Combine stops unless run with --allowNoBackground")).channel(b));
        }
    }
    if let Some((at, k)) = kmax {
        if !kmax_unknown && kmax_count != k {
            out.at("headerCount", Severity::Error, at, None, format!("kmax {k}, but Combine counts {kmax_count}: every line of entries (with an effect or not) and every param and constr line"));
        }
    }
    // ModelTools.doNuisancesGroups: a member must be a nuisance Combine keeps, or a param, constr, flatParam, extArg,
    // discrete or rateParam
    for (n, group, w) in &group_members {
        if !existing.contains(&w.text) {
            let why = if card.nuisances.iter().any(|x| x.name == w.text) {
                " (it has no effect, so Combine drops it)"
            } else {
                ""
            };
            out.at("unknownName", Severity::Error, *n, Some(w), format!("group {group} names {}, which does not exist{why}: Combine stops ('Nuisance group refers to nuisance ... but it does not exist')", w.text));
        }
    }
    mixed_morphing(&mut card, !shapes.is_empty(), &mut out);
    // the signal strength scales the signal of every card: a param line on it is its constraint
    let used: HashSet<&str> = std::iter::once("r")
        .chain(card.nuisances.iter().map(|x| x.name.as_str()))
        .chain(
            card.names
                .iter()
                .filter(|(_, l)| params.iter().all(|(pl, _)| pl != l))
                .map(|(n, _)| n.as_str()),
        )
        .collect();
    for (n, w) in &params {
        if !used.contains(w.text.as_str()) {
            out.at(
                "unknownName",
                Severity::Warning,
                *n,
                Some(w),
                format!(
                    "param {} constrains a parameter that nothing in the card uses",
                    w.text
                ),
            );
        }
    }

    // ---- the shapes files (ShapeTools.py) ----
    if !shapes.is_empty() {
        check_shapes(path, o, &shapes, &mut card, &auto_lines, files, &mut out);
    }
    card
}

/// `getShape`'s file and object names for the rule `words` (`shapes p c file hist [syst]`).
fn names(
    words: &[Word],
    process: &str,
    channel: &str,
    syst: Option<&str>,
    mass: &str,
) -> Option<(String, String)> {
    let file = &words[3].text;
    let pattern = match syst {
        None => &words.get(4)?.text,
        Some(_) => &words.get(5)?.text,
    };
    let fill = |s: &str| {
        s.replace("$PROCESS", process)
            .replace("$CHANNEL", channel)
            .replace("$SYSTEMATIC", syst.unwrap_or(""))
            .replace("$MASS", mass)
    };
    Some((fill(file), fill(pattern)))
}

/// Where Combine's `FileCache` (ShapeTools.py) finds a shapes file: the name as given (an absolute path, or one
/// relative to the working directory) when that exists, otherwise the name relative to the card's directory. A file
/// found nowhere is named relative to the card.
fn shapes_path(base: &Path, file: &str) -> PathBuf {
    let given = Path::new(file);
    if given.is_absolute() || given.exists() {
        given.to_path_buf()
    } else {
        base.join(given)
    }
}

/// What to add to the message of a shapes file that is not there, when its path is absolute.
fn absolute_hint(file: &str) -> &'static str {
    if Path::new(file).is_absolute() {
        " The path is absolute: shapes files are usually given relative to the card, so the card can move with them."
    } else {
        ""
    }
}

fn check_shapes(
    path: &str,
    o: &Options,
    shapes: &[(usize, Vec<Word>)],
    card: &mut Card,
    auto_lines: &[(usize, String, Option<bool>, i64)],
    files: &mut Files,
    out: &mut Out,
) {
    let base = Path::new(path)
        .parent()
        .unwrap_or(Path::new(""))
        .to_path_buf();
    let rules: Vec<(String, String)> = shapes
        .iter()
        .map(|(_, w)| (w[1].text.clone(), w[2].text.clone()))
        .collect();
    let mut reported_files: HashSet<PathBuf> = HashSet::new();
    let mut reported_ws: HashSet<usize> = HashSet::new();
    let mut missing_ws_files: HashSet<PathBuf> = HashSet::new();
    let hist_mode = |channel: &str| {
        auto_lines
            .iter()
            .rev()
            .find(|(_, pat, _, _)| fnmatch(pat, channel))
            .map(|a| a.3)
    };

    // fetch one object: None (with a finding) when it cannot be had
    let mut fetch = |files: &mut Files,
                     out: &mut Out,
                     rule: usize,
                     file: &str,
                     object: &str,
                     what: &str,
                     f: &dyn Fn(Finding) -> Finding|
     -> Option<H> {
        let (line, words) = &shapes[rule];
        let full = shapes_path(&base, file);
        match files.get(&full, object) {
            Fetched::Hist(h) => Some(h),
            Fetched::NoFile(e) => {
                if reported_files.insert(full.clone()) {
                    let hint = absolute_hint(file);
                    let exists = full.exists();
                    let why = if exists {
                        format!("it does not open as a ROOT file ({e})")
                    } else {
                        "it does not exist".to_string()
                    };
                    out.findings.push(
                        Finding::new(
                            "missingFile",
                            Severity::Error,
                            format!("shapes file {}: {why}.{hint}", full.display()),
                        )
                        .line(*line)
                        .columns(words[3].columns()),
                    );
                }
                None
            }
            Fetched::Missing => {
                out.findings.push(f(Finding::new(
                    "missingHistogram",
                    Severity::Error,
                    format!("{what}: no {object} in {}", full.display()),
                )
                .line(*line)
                .columns(words[4.min(words.len() - 1)].columns())));
                None
            }
            Fetched::Unreadable(e) => {
                out.findings.push(f(Finding::new(
                    "missingHistogram",
                    Severity::Error,
                    format!("{what}: {object} in {} cannot be read: {e}", full.display()),
                )
                .line(*line)));
                None
            }
        }
    };

    // nominal templates of every (channel, process) with a rate, and data_obs
    let mut nominal: Vec<Option<H>> = vec![None; card.cells.len()];
    let mut data: Vec<Option<H>> = vec![None; card.bins.len()];
    let has_obs = !card.observation.is_empty();
    let targets: Vec<(Option<usize>, String, String)> = (0..card.bins.len())
        .filter(|_| has_obs)
        .map(|j| (None, card.bins[j].clone(), "data_obs".to_string()))
        .chain(
            card.cells
                .iter()
                .enumerate()
                .filter(|(_, c)| c.rate != 0.0)
                .map(|(i, c)| (Some(i), c.bin.clone(), c.process.clone())),
        )
        .collect();
    let mut fake_auto: Vec<String> = Vec::new();
    for (cell, channel, process) in targets {
        let Some(rule) = resolve(&rules, &process, &channel) else {
            let mut f = Finding::new(
                "noShapesRule",
                Severity::Error,
                format!("no shapes line covers {process} in {channel}"),
            )
            .channel(&channel)
            .process(&process);
            if let Some(i) = cell {
                f = f.line(card.cells[i].line).columns(card.cells[i].columns);
            }
            out.findings.push(f);
            continue;
        };
        let words = &shapes[rule].1;
        if words.len() == 4 {
            // FAKE: a channel without histograms. Combine stops where an autoMCStats line covers one
            if cell.is_some() && !fake_auto.contains(&channel) {
                if let Some((line, ..)) = auto_lines
                    .iter()
                    .rev()
                    .find(|(_, pattern, _, _)| fnmatch(pattern, &channel))
                {
                    fake_auto.push(channel.clone());
                    let message = format!("autoMCStats on channel {channel}, which has no histograms (shapes FAKE): Combine stops there. Name the channels that have histograms, one autoMCStats line each");
                    out.findings.push(
                        Finding::new("autoMcStatsWithoutHistograms", Severity::Error, message)
                            .channel(&channel)
                            .line(*line),
                    );
                }
            }
            continue;
        }
        if let Some(i) = cell {
            card.cells[i].shaped = true;
        }
        if words[4].text.contains(':') {
            // a RooWorkspace (or a data frame): what it holds is not read here, but Combine opens the file whatever it
            // holds, and stops when it is not there ("Failed to open file")
            let Some((file, _)) = names(words, &process, &channel, None, &o.mass) else {
                continue;
            };
            let full = shapes_path(&base, &file);
            if !full.exists() && missing_ws_files.insert(full.clone()) {
                out.findings.push(
                    Finding::new(
                        "missingFile",
                        Severity::Error,
                        format!(
                            "shapes file {}: it does not exist.{}",
                            full.display(),
                            absolute_hint(&file)
                        ),
                    )
                    .line(shapes[rule].0)
                    .columns(words[3].columns()),
                );
            }
            if reported_ws.insert(rule) {
                out.findings.push(Finding::new("notSupportedByHepCombine", Severity::Info, format!("shapes from a RooWorkspace ({}) are valid for Combine but not supported by hep-combine; they are not checked here", words[4].text)).line(shapes[rule].0).columns(words[4].columns()));
            }
            continue;
        }
        let Some((file, object)) = names(words, &process, &channel, None, &o.mass) else {
            continue;
        };
        let what = format!("{process} in {channel}");
        let label = |f: Finding| f.channel(&channel).process(&process);
        if let Some(h) = fetch(files, out, rule, &file, &object, &what, &label) {
            card.hists.push(Loaded {
                channel: channel.clone(),
                process: process.clone(),
                nuisance: None,
                variation: None,
                object: object.clone(),
                h: h.clone(),
            });
            match cell {
                Some(i) => nominal[i] = Some(h),
                None => {
                    if let Some(j) = card.bins.iter().position(|b| *b == channel) {
                        data[j] = Some(h);
                    }
                }
            }
        }
    }

    // bin counts within each channel
    for (j, b) in card.bins.iter().enumerate() {
        let mut counts: Vec<(String, usize)> = Vec::new();
        if let Some(h) = &data[j] {
            counts.push(("data_obs".into(), h.nbins()));
        }
        for (i, c) in card.cells.iter().enumerate() {
            if &c.bin == b {
                if let Some(h) = &nominal[i] {
                    counts.push((c.process.clone(), h.nbins()));
                }
            }
        }
        if let Some((_, first)) = counts.first() {
            if counts.iter().any(|(_, k)| k != first) {
                let list: Vec<String> = counts.iter().map(|(p, k)| format!("{p} {k}")).collect();
                out.findings.push(Finding::new("binCountMismatch", Severity::Error, format!("channel {b}: the templates have different numbers of bins ({}); Combine builds a workspace anyway, hep-combine stops, and the inputs disagree on the binning", list.join(", "))).channel(b));
            }
        }
    }

    // normalisations (prepareAllShapes, getExtraNorm)
    for (i, c) in card.cells.iter_mut().enumerate() {
        let Some(h) = &nominal[i] else { continue };
        let norm = h.integral();
        if norm != 0.0 {
            if c.rate == -1.0 {
                c.rate = norm;
            } else if c.rate > 0.0 && (norm - c.rate).abs() > 0.01 * c.rate.max(1.0) {
                out.findings.push(
                    Finding::new("rateMismatch", Severity::Error, format!("{} in {}: rate {} in the card, but the histogram's integral is {} (Combine allows 1%)", c.process, c.bin, g(c.rate, 6), g(norm, 6)))
                        .channel(&c.bin)
                        .process(&c.process)
                        .line(c.line)
                        .columns(c.columns)
                        .number("rate", c.rate)
                        .number("integral", norm),
                );
            }
        } else if hist_mode(&c.bin) != Some(2) {
            out.findings.push(
                Finding::new("nullNorm", Severity::Error, format!("{} in {}: rate {} in the card, but its histogram is empty (Combine stops: 'Null norm')", c.process, c.bin, g(c.rate, 6))).channel(&c.bin).process(&c.process).line(c.line).columns(c.columns),
            );
        }
    }
    for (j, b) in card.bins.iter().enumerate() {
        let Some(h) = &data[j] else { continue };
        let norm = h.integral();
        let Some(&obs) = card.observation.get(j) else {
            continue;
        };
        let bad = (obs == 0.0 && norm > 0.01) || (obs > 0.0 && (norm / obs - 1.0).abs() > 0.005);
        if obs == -1.0 {
            card.observation[j] = norm;
        } else if bad {
            let mut f = Finding::new("observationMismatch", Severity::Error, format!("channel {b}: observation {} in the card, but data_obs has {} (Combine allows 0.5%)", g(obs, 6), g(norm, 6))).channel(b).number("observation", obs).number("integral", norm);
            if let Some((l, cols)) = &card.observation_at {
                f = f.line(*l);
                if let Some(c) = cols.get(j) {
                    f = f.columns(*c);
                }
            }
            out.findings.push(f);
        }
    }

    // shape nuisances: the Up and Down templates of every entry
    for k in 0..card.nuisances.len() {
        let nu = card.nuisances[k].clone();
        if !nu.pdf.starts_with("shape") {
            continue;
        }
        for (i, e) in nu.entries.iter().enumerate() {
            if e.is_none() || card.cells.get(i).is_none_or(|c| c.rate == 0.0) {
                continue;
            }
            let (channel, process) = (card.cells[i].bin.clone(), card.cells[i].process.clone());
            let Some(rule) = resolve(&rules, &process, &channel) else {
                continue;
            };
            let words = &shapes[rule].1;
            if words.len() == 4 || words[4].text.contains(':') {
                continue;
            }
            let optional = nu.pdf.ends_with('?');
            if words.len() < 6 {
                if !optional {
                    out.findings.push(
                        Finding::new("missingHistogram", Severity::Error, format!("{}: the shapes line for {process} in {channel} (line {}) has no systematic pattern, so Combine cannot find its Up/Down templates", nu.name, shapes[rule].0))
                            .channel(&channel)
                            .process(&process)
                            .nuisance(&nu.name)
                            .line(nu.line),
                    );
                }
                continue;
            }
            let mut varied: Vec<(&'static str, Option<H>)> = Vec::new();
            for variation in ["Up", "Down"] {
                let syst = format!("{}{variation}", nu.name);
                let Some((file, object)) = names(words, &process, &channel, Some(&syst), &o.mass)
                else {
                    continue;
                };
                let full = shapes_path(&base, &file);
                // isShapeSystematic looks at the Up template only: without it shape? is an lnN; with it, Down must exist
                if optional
                    && variation == "Up"
                    && !matches!(files.get(&full, &object), Fetched::Hist(_))
                {
                    break;
                }
                let what = format!("{} {variation} for {process} in {channel}", nu.name);
                let (c, p, name) = (channel.clone(), process.clone(), nu.name.clone());
                let label = move |f: Finding| f.channel(&c).process(&p).nuisance(&name);
                let h = fetch(files, out, rule, &file, &object, &what, &label);
                if let Some(h) = &h {
                    card.hists.push(Loaded {
                        channel: card.cells[i].bin.clone(),
                        process: card.cells[i].process.clone(),
                        nuisance: Some(nu.name.clone()),
                        variation: Some(variation),
                        object: object.clone(),
                        h: h.clone(),
                    });
                }
                varied.push((variation, h));
            }
            let (channel, process) = (&card.cells[i].bin, &card.cells[i].process);
            let Some(nom) = nominal.get(i).and_then(|o| o.as_ref()) else {
                continue;
            };
            for (variation, h) in &varied {
                let Some(h) = h else { continue };
                if h.class != nom.class {
                    out.findings.push(
                        Finding::new(
                            "shapeTypeMismatch",
                            Severity::Error,
                            format!("{} {variation} for {process} in {channel} is a {}, the nominal a {} (Combine stops: 'Mismatched shape types')", nu.name, h.class.name(), nom.class.name()),
                        )
                        .channel(channel)
                        .process(process)
                        .nuisance(&nu.name)
                        .line(nu.line),
                    );
                }
                if h.nbins() != nom.nbins() {
                    out.findings.push(
                        Finding::new("binCountMismatch", Severity::Error, format!("{} {variation} for {process} in {channel} has {} bins, the nominal {}; Combine builds a workspace anyway, hep-combine stops, and the inputs disagree on the binning", nu.name, h.nbins(), nom.nbins())).channel(channel).process(process).nuisance(&nu.name).line(nu.line),
                    );
                }
                let norm = h.integral();
                if nom.integral() != 0.0 && (norm.is_nan() || norm <= 0.0) {
                    out.findings.push(
                        Finding::new("badVariationNorm", Severity::Error, format!("{} {variation} for {process} in {channel} has integral {} (Combine stops: 'Bogus norm'; it must be positive)", nu.name, g(norm, 6)))
                            .channel(channel)
                            .process(process)
                            .nuisance(&nu.name)
                            .line(nu.line)
                            .number("integral", norm),
                    );
                }
            }
        }
    }
}

/// `ShapeTools.getPdf`: the shape nuisances Combine keeps that act on one (channel, process) must use one morphing
/// algorithm, their pdf with `?` and then one trailing `U` removed (`shape` = `shape?` = `shapeU`; `shapeN2` differs).
/// A `shape?` line counts even when it has no templates.
fn mixed_morphing(card: &mut Card, has_shapes: bool, out: &mut Out) {
    if !has_shapes {
        return;
    }
    let algorithm = |pdf: &str| {
        let p = pdf.replace('?', "");
        p.strip_suffix('U').map(str::to_string).unwrap_or(p)
    };
    for (i, c) in card.cells.iter().enumerate() {
        if c.rate == 0.0 {
            continue;
        }
        let mut first: Option<(&str, String)> = None;
        for nu in card.nuisances.iter().filter(|x| {
            x.effective
                && x.pdf.starts_with("shape")
                && x.entries.get(i).is_some_and(|e| e.is_some())
        }) {
            let a = algorithm(&nu.pdf);
            match &first {
                None => first = Some((nu.name.as_str(), a)),
                Some((other, b)) if *b != a => {
                    out.findings.push(
                        Finding::new(
                            "mixedMorphing",
                            Severity::Error,
                            format!("{} on {} in {} morphs with {}, but {other} already asked for {b}: Combine stops ('One can use only one morphing algorithm for a given shape')", nu.name, c.process, c.bin, nu.pdf),
                        )
                        .channel(&c.bin)
                        .process(&c.process)
                        .nuisance(&nu.name)
                        .line(nu.line)
                        .columns(nu.columns),
                    );
                    break;
                }
                _ => {}
            }
        }
    }
}
