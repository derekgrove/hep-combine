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
use super::{Finding, Options, Place};
use crate::cards::nuisance_edit::parse_edit_words;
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
    /// Its word on the rate line.
    pub at: Place,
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
    pub name: String,
    /// Where the name is.
    pub at: Place,
    pub pdf: String,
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
    fn push(&mut self, finding: Finding) {
        self.findings.push(finding);
    }

    fn error(&mut self, rule: &'static str, place: impl Into<Place>, message: impl Into<String>) {
        self.push(Finding::error(rule, message).at(place));
    }

    fn warning(&mut self, rule: &'static str, place: impl Into<Place>, message: impl Into<String>) {
        self.findings
            .push(Finding::warning(rule, message).at(place));
    }

    fn info(&mut self, rule: &'static str, place: impl Into<Place>, message: impl Into<String>) {
        self.push(Finding::info(rule, message).at(place));
    }
}

/// `w` as a number: a `badNumber` finding when it is not one, a `nonFinite` one when it is NaN or infinite.
fn number_at(out: &mut Out, w: &Word, what: &str) -> Option<f64> {
    let value = w.text.parse::<f64>().ok();
    match value {
        Some(v) if v.is_finite() => {}
        Some(_) => out.error("nonFinite", w, format!("{what} is {}", w.text)),
        None => out.error(
            "badNumber",
            w,
            format!("{what} '{}' is not a number", w.text),
        ),
    }
    value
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
    type Count = Option<(usize, i64)>; // the line and the value
    let (mut imax, mut jmax, mut kmax): (Count, Count, Count) = (None, None, None);
    let mut binline: Vec<Word> = Vec::new();
    let mut bins_declared = false;
    let mut process_names: Option<Vec<Word>> = None;
    let mut process_ids: Option<Vec<Word>> = None;
    let mut shapes: Vec<Vec<Word>> = Vec::new();
    let mut rate_at: Option<usize> = None;
    for (index, raw) in lines.iter().enumerate() {
        let n = index + 1;
        let words = split(raw, n, python_space);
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
            split(stripped, n, python_space)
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
                    let kept = split(stripped, n, python_space).len();
                    let why = if kept == 5 {
                        "with only a nominal pattern before it, Combine takes the comment's first word as the systematic pattern, so every shape nuisance on this line fails (\"Failed to find #...\"); hep-combine strips it"
                    } else {
                        "Combine keeps the comment's words as extra entries of the line and ignores them here; hep-combine strips it"
                    };
                    out.warning("inlineComment", n, format!("an inline comment on a shapes line: {why}"));
                }
                _ => out.error("inlineComment", n, format!("an inline comment on the '{key}' line: Combine does not strip comments before the rate line, so it reads the comment's words as entries")),
            }
        }
        if !header {
            if key.starts_with('#') || key.starts_with("--") {
                continue;
            }
            match words.get(1) {
                Some(w) if is_entry_pdf(&w.text) || KNOWN.contains(&w.text.as_str()) => out.warning("ignoredLine", &words[0], format!("'{}' ({}) comes before the rate line: Combine ignores it (hep-combine stops on it); nuisances go after the bin/process/process/rate block", words[0].text, w.text)),
                _ => out.warning("ignoredLine", &words[0], format!("'{key}' is not a header keyword (imax, jmax, kmax, shapes, bin, observation, process, rate): Combine ignores this line")),
            }
            continue;
        }
        let entries = words.len() - 1;
        match key {
            "imax" | "jmax" | "kmax" => {
                let Some(v) = words.get(1) else {
                    out.error("badNumber", &words[0], format!("'{key}' needs a value"));
                    continue;
                };
                if v.text == "*" {
                    continue;
                }
                match (v.text.parse::<i64>(), key) {
                    (Ok(x), "imax") => imax = Some((n, x)),
                    (Ok(x), "jmax") => jmax = Some((n, x)),
                    (Ok(x), _) => kmax = Some((n, x)),
                    (Err(_), _) => {
                        let message = format!("'{key} {}': expected an integer or *", v.text);
                        out.error("badNumber", v, message);
                    }
                }
            }
            "shapes" => {
                card.has_shapes = true;
                if words.len() < 4 || (words.len() == 4 && words[3].text != "FAKE") {
                    out.error("badShapesLine", &words[0], "malformed shapes line: expected shapes <process> <channel> <file> <histogram> [<systematic histogram>], or shapes <process> <channel> FAKE");
                    continue;
                }
                let (process, channel) = (&words[1].text, &words[2].text);
                if let Some(first) = shapes
                    .iter()
                    .find(|w| w[1].text == *process && w[2].text == *channel)
                {
                    out.error("badShapesLine", &words[0], format!("duplicate shapes line for process '{process}', channel '{channel}' (first on line {})", first[0].line));
                    continue;
                }
                shapes.push(words);
            }
            "observation" | "Observation" => {
                card.observation = words[1..]
                    .iter()
                    .map(|w| number_at(&mut out, w, "an observation").unwrap_or(f64::NAN))
                    .collect();
                card.observation_at = Some((n, words[1..].iter().map(|w| w.columns()).collect()));
                if let Some((at, i)) = imax.filter(|&(_, i)| entries as i64 != i) {
                    let message = format!("{entries} observations but imax {i} (line {at})");
                    out.error("headerCount", &words[0], message);
                }
                if !binline.is_empty() {
                    let bins = binline.len();
                    if bins != entries {
                        out.error(
                            "columnCount",
                            &words[0],
                            format!(
                                "{entries} observations for the {bins} bins of the bin line above"
                            ),
                        );
                    }
                    card.bins = binline.drain(..).map(|w| w.text).collect();
                    bins_declared = true;
                }
            }
            "bin" => {
                binline = words[1..].to_vec();
                for w in &binline {
                    if w.text.starts_with(|c: char| c.is_ascii_digit()) {
                        out.error(
                            "badBinName",
                            w,
                            format!(
                                "bin '{}' starts with a digit, which Combine refuses",
                                w.text
                            ),
                        );
                    }
                }
            }
            "process" => {
                let mut ids = words[1..].to_vec();
                let Some(names) = &mut process_names else {
                    let bins = binline.len();
                    if bins != entries {
                        out.error(
                            "columnCount",
                            &words[0],
                            format!("{entries} processes for the {bins} entries of the bin line"),
                        );
                    }
                    process_names = Some(ids);
                    continue;
                };
                let integer = |w: &Word| {
                    w.text
                        .strip_prefix('-')
                        .unwrap_or(&w.text)
                        .starts_with(|c: char| c.is_ascii_digit())
                };
                if names.first().is_some_and(integer) && !ids.first().is_some_and(integer) {
                    std::mem::swap(names, &mut ids);
                }
                let (first, second) = (names.len(), ids.len());
                if first != second {
                    out.error(
                        "columnCount",
                        &words[0],
                        format!("the two process lines have {first} and {second} entries"),
                    );
                }
                process_ids = Some(ids);
            }
            "rate" => {
                rate_at = Some(index);
                let (Some(names), Some(ids)) = (&process_names, &process_ids) else {
                    out.error(
                        "missingLine",
                        &words[0],
                        "the rate line needs the two process lines (names and indices) before it",
                    );
                    break;
                };
                let expected = binline.len().min(names.len());
                if entries != expected {
                    out.error(
                        "columnCount",
                        &words[0],
                        format!("{entries} rates for {expected} (bin, process) entries"),
                    );
                }
                let mut signal_of: HashMap<&str, bool> = HashMap::new();
                for k in 0..entries.min(expected).min(ids.len()) {
                    let (bin, process, rate) = (&binline[k].text, &names[k].text, &words[k + 1]);
                    let Ok(id) = ids[k].text.parse::<i64>() else {
                        let message = format!("process index '{}' is not an integer", ids[k].text);
                        out.error("badNumber", &ids[k], message);
                        continue;
                    };
                    let signal = id <= 0;
                    let value =
                        number_at(&mut out, rate, &format!("the rate of {process} in {bin}"));
                    if *signal_of.entry(process).or_insert(signal) != signal {
                        out.error(
                            "signalBackgroundConflict",
                            &ids[k],
                            format!(
                                "process {process} is signal in some bins and background in others"
                            ),
                        );
                    }
                    card.cells.push(Cell {
                        bin: bin.clone(),
                        process: process.clone(),
                        signal,
                        rate: value.unwrap_or(f64::NAN),
                        at: rate.into(),
                        shaped: false,
                    });
                }
                break;
            }
            _ => unreachable!(),
        }
    }
    let Some(rate_index) = rate_at else {
        let mut missing = Vec::new();
        if card.observation.is_empty() && !bins_declared {
            missing.push("observation");
        }
        if process_ids.is_none() {
            missing.push("process");
        }
        missing.push("rate");
        out.push(Finding::error(
            "missingLine",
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
        for c in card.cells.iter().filter(|c| !card.bins.contains(&c.bin)) {
            out.error(
                "unknownName",
                c.at.line,
                format!(
                    "bin {} of the process block is not among the declared bins ({})",
                    c.bin,
                    card.bins.join(", ")
                ),
            );
        }
    } else {
        for c in &card.cells {
            if !card.bins.contains(&c.bin) {
                card.bins.push(c.bin.clone());
            }
        }
        let (observations, bins) = (card.observation.len(), card.bins.len());
        if observations == 0 {
            out.push(Finding::info("notSupportedByHepCombine", "the card has no observation line: Combine accepts that (toys or Asimov only); hep-combine needs one"));
        } else if observations != bins {
            if let Some((line, _)) = card.observation_at {
                let message = format!("{observations} observations for {bins} bins");
                out.error("columnCount", line, message);
            }
        }
    }
    if let Some((at, i)) = imax.filter(|&(_, i)| card.bins.len() as i64 != i) {
        let message = format!("imax {i}, but the card has {} bins", card.bins.len());
        out.error("headerCount", at, message);
    }
    if let Some((at, j)) = jmax.filter(|&(_, j)| processes.len() as i64 != j + 1) {
        out.error("headerCount", at, format!("jmax {j}, but the card has {} processes (jmax counts the processes after the first)", processes.len()));
    }
    if !card.cells.is_empty() && !card.cells.iter().any(|c| c.signal) {
        out.error(
            "noSignal",
            card.cells[0].at.line,
            "no signal process (index <= 0): Combine stops unless run with --allowNoSignal",
        );
    }
    let mut seen: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, c) in card.cells.iter().enumerate() {
        let first = *seen.entry((&c.bin, &c.process)).or_insert(i);
        if first != i {
            out.push(Finding::error("duplicateCell", format!("({}, {}) appears twice in the process block (entries {} and {}): Combine keeps the last of them, hep-combine stops", c.bin, c.process, first + 1, i + 1)).cell(&c.bin, &c.process).at(c.at));
        }
    }

    // ---- nuisances and directives (parseCard's second loop) ----
    // the pdf and the line that first declared each nuisance
    let mut pdf_of: HashMap<String, (String, usize)> = HashMap::new();
    let mut groups: HashMap<String, usize> = HashMap::new();
    let mut group_members: Vec<(String, Word)> = Vec::new();
    let mut params: Vec<Word> = Vec::new();
    let mut auto_lines: Vec<AutoLine> = Vec::new();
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
        let words = split(stripped, n, python_space);
        let (first, pdf_word) = match &words[..] {
            [] => continue,
            [word] => {
                out.warning(
                    "ignoredLine",
                    word,
                    format!(
                        "'{}' alone on a line: Combine skips it, hep-combine stops on it",
                        word.text
                    ),
                );
                continue;
            }
            [first, second, ..] => (first, second),
        };
        if had_comment {
            out.warning("inlineComment", n, "an inline comment: Combine and hep-combine strip it, but CombineHarvester (ValidateDatacards.py) does not, and skips this line or stops on it");
        }
        let name = first.text.strip_suffix("[nofloat]").unwrap_or(&first.text);
        let pdf = pdf_word.text.as_str();
        if let Some((other, line)) = pdf_of.get(name) {
            if matches!((other.as_str(), pdf), ("lnN", "shape") | ("shape", "lnN")) {
                out.error("mixedNuisanceTypes", pdf_word, format!("{name} is {other} on line {line} and {pdf} here: Combine refuses lnN and shape for one nuisance (use shape?)"));
            } else if is_entry_pdf(pdf) && other == pdf {
                out.warning("duplicateNuisance", first, format!("{name} is declared again (first on line {line}); keep one line per nuisance"));
            } else if is_entry_pdf(pdf) {
                let message = format!("{name} is {other} on line {line} and {pdf} here");
                out.warning("mixedNuisanceTypes", pdf_word, message);
            }
        }
        if is_entry_pdf(pdf) {
            kmax_count += 1;
            pdf_of
                .entry(name.to_string())
                .or_insert((pdf.to_string(), n));
            card.names.push((name.to_string(), n));
            let nuisance = read_entries(&mut out, &card.cells, name, &words, &mut gamma_bumped);
            card.nuisances.push(nuisance);
            continue;
        }
        match pdf {
            "constr" => {
                kmax_count += 1;
                check_constr(&mut out, name, &words);
            }
            "discrete" => {
                if let Some(extra) = words.get(2) {
                    out.error(
                        "badSyntax",
                        extra,
                        format!(
                            "discrete {name}: expected '<name> discrete' with no extra arguments"
                        ),
                    );
                }
            }
            "param" => {
                kmax_count += 1;
                params.push(first.clone());
                if words.len() < 4 {
                    let message = format!("param {name} needs a mean and a sigma");
                    out.error("badSyntax", pdf_word, message);
                }
                for w in words.get(2..4).unwrap_or(&[]) {
                    let (a, b) = w.text.split_once('/').unwrap_or((&w.text, "0"));
                    if a.parse::<f64>().is_err() || b.parse::<f64>().is_err() {
                        let message = format!("param {name}: '{}' is not a number", w.text);
                        out.error("badNumber", w, message);
                    }
                }
                if let Some((other, line)) = pdf_of.get(name) {
                    out.warning(
                        "mixedNuisanceTypes",
                        first,
                        format!("{name} is {other} on line {line} and also has a param line"),
                    );
                }
            }
            "flatParam" => {}
            "extArg" => {
                if let Some(w) = words.get(2).filter(|w| w.text.contains(".root:")) {
                    out.info("notSupportedByHepCombine", w, format!("extArg {name} from a RooWorkspace is valid for Combine but not supported by hep-combine"));
                }
            }
            "rateParam" => check_rate_param(&mut out, &card, &processes, name, &words),
            "edit" => {
                kmax_unknown = true;
                let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
                match parse_edit_words(&texts, &format!("{path}:{n}")) {
                    Ok(edit) => existing.extend(edit.created_names().iter().map(|x| x.to_string())),
                    Err(e) => out.error("badSyntax", words.get(2).unwrap_or(pdf_word), e.0),
                }
                continue;
            }
            "group" => {
                let Some(operator) = words.get(2) else {
                    let message = format!("group {name}: empty line after 'group'");
                    out.error("badSyntax", pdf_word, message);
                    continue;
                };
                let mut members = &words[3..];
                match (operator.text.as_str(), groups.get(name)) {
                    ("=", Some(line)) => out.error("badSyntax", operator, format!("group {name} is defined again with '=' (first on line {line}); use '+=' to add to it")),
                    ("=", None) => {
                        groups.insert(name.to_string(), n);
                    }
                    ("+=", Some(_)) => {}
                    ("+=", None) => out.error("badSyntax", operator, format!("group {name}: '+=' before the group is defined")),
                    (other, _) => {
                        out.error("badSyntax", operator, format!("group {name}: the first thing after 'group' must be '=' or '+=', not '{other}' (hep-combine accepts it)"));
                        members = &words[2..];
                    }
                }
                group_members.extend(members.iter().map(|w| (name.to_string(), w.clone())));
                continue;
            }
            "autoMCStats" => {
                auto_lines.extend(read_auto_mc_stats(&mut out, &mut card, &words));
                continue;
            }
            _ => {
                let message = format!("unsupported pdf or directive '{pdf}' ({name})");
                out.error("unknownDirective", pdf_word, message);
                continue;
            }
        }
        existing.insert(name.to_string());
        card.names.push((name.to_string(), n));
    }
    for k in gamma_bumped {
        card.cells[k].rate = 1e-6;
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
        let message = if in_bin.iter().all(|c| c.rate == 0.0) {
            format!("channel {b} has no process contributing to it (every rate is 0)")
        } else if in_bin.iter().all(|c| c.rate == 0.0 || c.signal) {
            format!("channel {b} has no background contributing to it: Combine stops unless run with --allowNoBackground")
        } else {
            continue;
        };
        out.push(Finding::error("emptyChannel", message).channel(b));
    }
    if let Some((at, k)) = kmax.filter(|&(_, k)| !kmax_unknown && kmax_count != k) {
        out.error("headerCount", at, format!("kmax {k}, but Combine counts {kmax_count}: every line of entries (with an effect or not) and every param and constr line"));
    }
    // ModelTools.doNuisancesGroups: a member must be a nuisance Combine keeps, or a param, constr, flatParam, extArg,
    // discrete or rateParam
    for (group, w) in group_members
        .iter()
        .filter(|(_, w)| !existing.contains(&w.text))
    {
        let why = if card.nuisances.iter().any(|x| x.name == w.text) {
            " (it has no effect, so Combine drops it)"
        } else {
            ""
        };
        out.error("unknownName", w, format!("group {group} names {}, which does not exist{why}: Combine stops ('Nuisance group refers to nuisance ... but it does not exist')", w.text));
    }
    if !shapes.is_empty() {
        mixed_morphing(&card, &mut out);
    }
    // the signal strength scales the signal of every card: a param line on it is its constraint
    let used = |name: &str| {
        name == "r"
            || card.nuisances.iter().any(|nu| nu.name == name)
            || (card.names.iter())
                .any(|(other, line)| other == name && params.iter().all(|w| w.line != *line))
    };
    for w in params.iter().filter(|w| !used(&w.text)) {
        out.warning(
            "unknownName",
            w,
            format!(
                "param {} constrains a parameter that nothing in the card uses",
                w.text
            ),
        );
    }

    // ---- the shapes files (ShapeTools.py) ----
    if !shapes.is_empty() {
        check_shapes(path, o, &shapes, &mut card, &auto_lines, files, &mut out);
    }
    card
}

/// An autoMCStats line: its channel (or pattern) and its hist-mode.
struct AutoLine {
    channel: Word,
    mode: i64,
}

/// `name constr formula [args] delta`: the delta (alone or in brackets) must be a positive number.
fn check_constr(out: &mut Out, name: &str, words: &[Word]) {
    if !(4..=5).contains(&words.len()) {
        out.error(
            "badSyntax",
            &words[1],
            format!("constr {name}: expected '<name> constr <formula> [<args>] <delta>'"),
        );
        return;
    }
    let word = &words[words.len() - 1];
    let delta = &word.text;
    let number = match delta.split_once('[') {
        Some((_, rest)) => rest.strip_suffix(']').unwrap_or(rest),
        None => delta,
    };
    let (rule, message) = match number.parse::<f64>() {
        Err(_) => (
            "badNumber",
            format!("constr {name}: '{delta}' is not a valid positive delta"),
        ),
        Ok(v) if !v.is_finite() => ("nonFinite", format!("constr {name}: delta is {delta}")),
        Ok(v) if v <= 0.0 => (
            "badNumber",
            format!("constr {name}: delta must be > 0, got {delta}"),
        ),
        Ok(_) => return,
    };
    out.error(rule, word, message);
}

/// `name rateParam channel process value [range]`, or a formula and its arguments.
fn check_rate_param(out: &mut Out, card: &Card, processes: &[String], name: &str, words: &[Word]) {
    if !(5..=6).contains(&words.len()) {
        out.error("badSyntax", &words[1], format!("rateParam {name}: expected <name> rateParam <channel> <process> <initial value> [range], or a formula and its arguments"));
        return;
    }
    let value = &words[4];
    let is_range = |w: &Word| w.text.contains('[') && w.text.contains(']');
    if value.text.contains(".root") && value.text.contains(':') {
        out.info("notSupportedByHepCombine", value, format!("rateParam {name} from a RooWorkspace is valid for Combine but not supported by hep-combine"));
    } else if value.text.parse::<f64>().is_err() && words.get(5).is_none_or(is_range) {
        // the value of a line of five words, and of a line that ends in a range, is a number to Combine
        out.error("badSyntax", value, format!("rateParam {name}: \"{}\" is not a number, and a formula needs its arguments after it (Combine: could not convert string to float)", value.text));
    }
    let (b, p) = (&words[2].text, &words[3].text);
    if b.contains('*') || p.contains('*') {
        let mut cells = card.cells.iter();
        let has_cell = cells.any(|c| fnmatch(p, &c.process) && fnmatch(b, &c.bin));
        let known_process = processes.iter().any(|x| fnmatch(p, x));
        let known_bin = card.bins.iter().any(|x| fnmatch(b, x));
        if !(has_cell || known_process && known_bin) {
            out.error(
                "unknownName",
                &words[2],
                format!("rateParam {name} with process '{p}' bin '{b}' doesn't match anything"),
            );
        }
    } else if !card.bins.contains(b) || !processes.contains(p) {
        let unknown = if card.bins.contains(b) {
            &words[3]
        } else {
            &words[2]
        };
        out.error(
            "unknownName",
            unknown,
            format!("rateParam {name}: no such channel/process '{b}/{p}'"),
        );
    } else if !card.cells.iter().any(|c| c.bin == *b && c.process == *p) {
        out.warning(
            "unknownName",
            &words[3],
            format!(
                "rateParam {name}: process {p} has no entry in bin {b}, so it scales nothing there"
            ),
        );
    }
}

/// `channel autoMCStats threshold [include-signal] [hist-mode]`.
fn read_auto_mc_stats(out: &mut Out, card: &mut Card, words: &[Word]) -> Option<AutoLine> {
    if words.len() > 5 {
        out.error(
            "badSyntax",
            &words[1],
            "autoMCStats takes: channel autoMCStats threshold [include-signal] [hist-mode]",
        );
        return None;
    }
    let threshold = words.get(2).and_then(|w| w.text.parse::<f64>().ok());
    if threshold.is_none() {
        let place = words.get(2).unwrap_or(&words[1]);
        out.error("badNumber", place, "autoMCStats needs a numeric threshold");
    }
    let mut integer = |k: usize, what: &str, default: i64| {
        let Some(w) = words.get(k) else {
            return Some(default);
        };
        let value = w.text.parse::<i64>().ok();
        if value.is_none() {
            let message = format!("autoMCStats {what} '{}' is not an integer", w.text);
            out.error("badNumber", w, message);
        }
        value
    };
    let include_signal = integer(3, "include-signal", 0).map(|v| v != 0);
    let mode = integer(4, "hist-mode", 1).unwrap_or(1);
    let channel = &words[0];
    if channel.text.contains('*') {
        if !card.bins.iter().any(|b| fnmatch(&channel.text, b)) {
            let message = format!("autoMCStats pattern '{}' matches no channel", channel.text);
            out.warning("unknownName", channel, message);
        }
        if channel.text != "*" {
            out.info("officialToolReadsDifferently", channel, format!("autoMCStats '{}': CombineHarvester takes the channel literally (only '*' means every channel), so ValidateDatacards.py makes no autoMCStats checks for these channels", channel.text));
        }
    } else if !card.bins.contains(&channel.text) {
        let message = format!("autoMCStats: no such channel '{}'", channel.text);
        out.error("unknownName", channel, message);
    }
    if let (Some(threshold), Some(include_signal)) = (threshold, include_signal) {
        card.auto
            .push((channel.text.clone(), threshold, include_signal));
    }
    Some(AutoLine {
        channel: channel.clone(),
        mode,
    })
}

/// A nuisance line with an entry per cell. A cell with rate 0 and a gmN entry goes into `gamma_bumped`: Combine sets
/// its rate to 1e-6.
fn read_entries(
    out: &mut Out,
    cells: &[Cell],
    name: &str,
    words: &[Word],
    gamma_bumped: &mut HashSet<usize>,
) -> Nuisance {
    let pdf = words[1].text.as_str();
    let numbers = match pdf {
        "gmN" | "dFD" | "dFD2" => words.get(3..),
        "unif" => words.get(4..),
        _ => words.get(2..),
    }
    .unwrap_or(&[]);
    if pdf == "gmN" {
        // (Python's int() of the word, and a count: Combine stops at 2.0 as at 2.5)
        let count = words.get(2).and_then(|w| w.text.parse::<i64>().ok());
        if count.is_none_or(|count| count < 0) {
            let place = words.get(2).unwrap_or(&words[1]);
            let message = format!("gmN {name}: N must be a whole number, 0 or more");
            out.error("badNumber", place, message);
        }
    }
    let (given, wanted) = (numbers.len(), cells.len());
    if given < wanted {
        out.error(
            "nuisanceColumnCount",
            &words[0],
            format!("{name} has {given} entries for {wanted} (bin, process) entries"),
        );
    } else if given > wanted {
        out.warning("nuisanceColumnCount", &numbers[wanted], format!("{name} has {given} entries for {wanted} (bin, process) entries: Combine ignores the extra ones, CombineHarvester (ValidateDatacards.py) skips the whole line, hep-combine stops"));
    }
    let mut entries = vec![None; wanted];
    for (k, (w, cell)) in numbers.iter().zip(cells).enumerate() {
        let text = w.text.as_str();
        if text.chars().all(|c| c == '-') {
            continue;
        }
        let asymmetric = text.split_once('/');
        if asymmetric.is_some() && !matches!(pdf, "lnN" | "lnU") && !pdf.contains('?') {
            out.error(
                "badNumber",
                w,
                format!("{name}: asymmetric entries are allowed only for log-normals, not {pdf}"),
            );
        }
        let parsed = match asymmetric {
            Some((down, up)) => match (down.parse::<f64>(), up.parse::<f64>()) {
                (Ok(down), Ok(up)) => Some(Entry::Asym(down, up)),
                _ => None,
            },
            None => text.parse::<f64>().ok().map(Entry::Value),
        };
        let Some(entry) = parsed else {
            out.error("badNumber", w, format!("{name}: '{text}' is not a number"));
            continue;
        };
        let (finite, refused) = match entry {
            Entry::Asym(down, up) => (
                down.is_finite() && up.is_finite(),
                (down <= 0.0 || up <= 0.0).then_some("kappas must be > 0"),
            ),
            Entry::Value(v) => (
                v.is_finite(),
                (v < 0.0 && !matches!(pdf, "trG" | "dFD" | "dFD2"))
                    .then_some("entries must be >= 0"),
            ),
        };
        if !finite {
            out.error(
                "nonFinite",
                w,
                format!(
                    "{name}: the entry for {} in {} is {text}",
                    cell.process, cell.bin
                ),
            );
        }
        if let Some(why) = refused {
            out.error(
                "badNumber",
                w,
                format!(
                    "{name}: '{text}' on ({}, {}) would give NaN ({why})",
                    cell.bin, cell.process
                ),
            );
        }
        if entry == Entry::Value(0.0) {
            continue;
        }
        if pdf == "gmN" && cell.rate == 0.0 && matches!(entry, Entry::Value(_)) {
            gamma_bumped.insert(k);
        }
        entries[k] = Some(entry);
    }
    if let Some(count) = words.get(2).filter(|_| pdf == "gmN") {
        let count = count.text.parse::<f64>().unwrap_or(f64::NAN);
        for ((entry, cell), w) in entries.iter().zip(cells).zip(numbers) {
            let Some(Entry::Value(alpha)) = entry else {
                continue;
            };
            let (events, rate) = (alpha * count, cell.rate);
            if rate != 0.0 && (events - rate).abs() > (0.05 * rate.max(1.0)).max(*alpha) {
                out.error(
                    "badNumber",
                    w,
                    format!(
                        "gmN {name}: alpha x N = {} but the rate of ({}, {}) is {}",
                        g(events, 6),
                        cell.bin,
                        cell.process,
                        g(rate, 6)
                    ),
                );
            }
        }
    }
    Nuisance {
        name: name.to_string(),
        at: (&words[0]).into(),
        pdf: pdf.to_string(),
        entries,
        short: given < wanted,
        effective: false,
    }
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

/// Fetches the objects the shapes lines point to, reporting each file that does not open once.
struct Fetcher<'a> {
    files: &'a mut Files,
    base: PathBuf,
    reported: HashSet<PathBuf>,
}

impl Fetcher<'_> {
    /// `object` of `file`, given by the shapes line `words`; `None` (with a finding, completed by `label`) when it
    /// cannot be had.
    fn get(
        &mut self,
        out: &mut Out,
        words: &[Word],
        file: &str,
        object: &str,
        what: &str,
        label: impl Fn(Finding) -> Finding,
    ) -> Option<H> {
        let full = shapes_path(&self.base, file);
        match self.files.get(&full, object) {
            Fetched::Hist(h) => return Some(h),
            Fetched::NoFile(e) => {
                if self.reported.insert(full.clone()) {
                    let why = if full.exists() {
                        format!("it does not open as a ROOT file ({e})")
                    } else {
                        "it does not exist".to_string()
                    };
                    out.error(
                        "missingFile",
                        &words[3],
                        format!(
                            "shapes file {}: {why}.{}",
                            full.display(),
                            absolute_hint(file)
                        ),
                    );
                }
            }
            Fetched::Missing => {
                let message = format!("{what}: no {object} in {}", full.display());
                let place = &words[4.min(words.len() - 1)];
                out.push(label(Finding::error("missingHistogram", message).at(place)));
            }
            Fetched::Unreadable(e) => {
                let message = format!("{what}: {object} in {} cannot be read: {e}", full.display());
                out.push(label(
                    Finding::error("missingHistogram", message).at(words[0].line),
                ));
            }
        }
        None
    }
}

fn check_shapes(
    path: &str,
    o: &Options,
    shapes: &[Vec<Word>],
    card: &mut Card,
    auto_lines: &[AutoLine],
    files: &mut Files,
    out: &mut Out,
) {
    let base = Path::new(path).parent().unwrap_or(Path::new(""));
    let mut fetcher = Fetcher {
        files,
        base: base.to_path_buf(),
        reported: HashSet::new(),
    };
    let rules: Vec<(String, String)> = shapes
        .iter()
        .map(|w| (w[1].text.clone(), w[2].text.clone()))
        .collect();
    let mut reported_ws: HashSet<usize> = HashSet::new();
    let mut missing_ws_files: HashSet<PathBuf> = HashSet::new();
    // the last autoMCStats line that covers the channel
    let auto_line = |channel: &str| {
        auto_lines
            .iter()
            .rfind(|line| fnmatch(&line.channel.text, channel))
    };

    // nominal templates of every (channel, process) with a rate, and data_obs
    let mut nominal: Vec<Option<H>> = vec![None; card.cells.len()];
    let mut data: Vec<Option<H>> = vec![None; card.bins.len()];
    let mut targets: Vec<(Option<usize>, String, String)> = Vec::new();
    if !card.observation.is_empty() {
        targets.extend(
            card.bins
                .iter()
                .map(|b| (None, b.clone(), "data_obs".into())),
        );
    }
    for (i, c) in card.cells.iter().enumerate().filter(|(_, c)| c.rate != 0.0) {
        targets.push((Some(i), c.bin.clone(), c.process.clone()));
    }
    let mut fake_auto: Vec<String> = Vec::new();
    for (cell, channel, process) in targets {
        let label = |f: Finding| f.cell(&channel, &process);
        let Some(rule) = resolve(&rules, &process, &channel) else {
            let message = format!("no shapes line covers {process} in {channel}");
            let mut f = label(Finding::error("noShapesRule", message));
            if let Some(i) = cell {
                f = f.at(card.cells[i].at);
            }
            out.push(f);
            continue;
        };
        let words = &shapes[rule];
        if words.len() == 4 {
            // FAKE: a channel without histograms. Combine stops where an autoMCStats line covers one
            if cell.is_some() && !fake_auto.contains(&channel) {
                if let Some(auto) = auto_line(&channel) {
                    fake_auto.push(channel.clone());
                    let message = format!("autoMCStats on channel {channel}, which has no histograms (shapes FAKE): Combine stops there. Name the channels that have histograms, one autoMCStats line each");
                    out.push(
                        Finding::error("autoMcStatsWithoutHistograms", message)
                            .channel(&channel)
                            .at(auto.channel.line),
                    );
                }
            }
            continue;
        }
        if let Some(i) = cell {
            card.cells[i].shaped = true;
        }
        let Some((file, object)) = names(words, &process, &channel, None, &o.mass) else {
            continue;
        };
        if words[4].text.contains(':') {
            // a RooWorkspace (or a data frame): what it holds is not read here, but Combine opens the file whatever it
            // holds, and stops when it is not there ("Failed to open file")
            let full = shapes_path(base, &file);
            if !full.exists() && missing_ws_files.insert(full.clone()) {
                out.error(
                    "missingFile",
                    &words[3],
                    format!(
                        "shapes file {}: it does not exist.{}",
                        full.display(),
                        absolute_hint(&file)
                    ),
                );
            }
            if reported_ws.insert(rule) {
                out.info("notSupportedByHepCombine", &words[4], format!("shapes from a RooWorkspace ({}) are valid for Combine but not supported by hep-combine; they are not checked here", words[4].text));
            }
            continue;
        }
        let what = format!("{process} in {channel}");
        let Some(h) = fetcher.get(out, words, &file, &object, &what, label) else {
            continue;
        };
        match cell {
            Some(i) => nominal[i] = Some(h.clone()),
            None => {
                if let Some(j) = card.bins.iter().position(|b| *b == channel) {
                    data[j] = Some(h.clone());
                }
            }
        }
        card.hists.push(Loaded {
            channel,
            process,
            nuisance: None,
            variation: None,
            object,
            h,
        });
    }

    // bin counts within each channel
    for (b, data) in card.bins.iter().zip(&data) {
        let mut counts: Vec<(&str, usize)> = Vec::new();
        counts.extend(data.as_ref().map(|h| ("data_obs", h.nbins())));
        for (c, h) in card.cells.iter().zip(&nominal).filter(|(c, _)| &c.bin == b) {
            counts.extend(h.as_ref().map(|h| (c.process.as_str(), h.nbins())));
        }
        if counts.windows(2).any(|pair| pair[0].1 != pair[1].1) {
            let list: Vec<String> = counts.iter().map(|(p, k)| format!("{p} {k}")).collect();
            out.push(Finding::error("binCountMismatch", format!("channel {b}: the templates have different numbers of bins ({}); Combine builds a workspace anyway, hep-combine stops, and the inputs disagree on the binning", list.join(", "))).channel(b));
        }
    }

    // normalisations (prepareAllShapes, getExtraNorm)
    for (c, h) in card.cells.iter_mut().zip(&nominal) {
        let Some(h) = h else { continue };
        let norm = h.integral();
        let (process, channel, rate) = (&c.process, &c.bin, g(c.rate, 6));
        if norm == 0.0 {
            if auto_line(channel).is_none_or(|line| line.mode != 2) {
                out.push(Finding::error("nullNorm", format!("{process} in {channel}: rate {rate} in the card, but its histogram is empty (Combine stops: 'Null norm')")).cell(channel, process).at(c.at));
            }
        } else if c.rate == -1.0 {
            c.rate = norm;
        } else if c.rate > 0.0 && (norm - c.rate).abs() > 0.01 * c.rate.max(1.0) {
            out.push(
                Finding::error("rateMismatch", format!("{process} in {channel}: rate {rate} in the card, but the histogram's integral is {} (Combine allows 1%)", g(norm, 6)))
                    .cell(channel, process)
                    .at(c.at)
                    .number("rate", c.rate)
                    .number("integral", norm),
            );
        }
    }
    for (j, (b, h)) in card.bins.iter().zip(&data).enumerate() {
        let (Some(h), Some(obs)) = (h, card.observation.get_mut(j)) else {
            continue;
        };
        let norm = h.integral();
        if *obs == -1.0 {
            *obs = norm;
        } else if (*obs == 0.0 && norm > 0.01) || (*obs > 0.0 && (norm / *obs - 1.0).abs() > 0.005)
        {
            let mut f = Finding::error("observationMismatch", format!("channel {b}: observation {} in the card, but data_obs has {} (Combine allows 0.5%)", g(*obs, 6), g(norm, 6))).channel(b).number("observation", *obs).number("integral", norm);
            if let Some((line, columns)) = &card.observation_at {
                f = f.at(*line);
                f.at.columns = columns.get(j).copied();
            }
            out.push(f);
        }
    }

    // shape nuisances: the Up and Down templates of every entry
    for nu in card
        .nuisances
        .iter()
        .filter(|nu| nu.pdf.starts_with("shape"))
    {
        for ((entry, cell), nominal) in nu.entries.iter().zip(&card.cells).zip(&nominal) {
            if entry.is_none() || cell.rate == 0.0 {
                continue;
            }
            let (channel, process, name) = (&cell.bin, &cell.process, &nu.name);
            let Some(rule) = resolve(&rules, process, channel) else {
                continue;
            };
            let words = &shapes[rule];
            if words.len() == 4 || words[4].text.contains(':') {
                continue;
            }
            let label = |f: Finding| f.cell(channel, process).nuisance(name);
            let optional = nu.pdf.ends_with('?');
            if words.len() < 6 {
                if !optional {
                    out.push(label(Finding::error("missingHistogram", format!("{name}: the shapes line for {process} in {channel} (line {}) has no systematic pattern, so Combine cannot find its Up/Down templates", words[0].line)).at(nu.at.line)));
                }
                continue;
            }
            let mut varied: Vec<(&'static str, H)> = Vec::new();
            for variation in ["Up", "Down"] {
                let syst = format!("{name}{variation}");
                let Some((file, object)) = names(words, process, channel, Some(&syst), &o.mass)
                else {
                    continue;
                };
                // isShapeSystematic looks at the Up template only: without it shape? is an lnN; with it, Down must exist
                if optional && variation == "Up" {
                    let full = shapes_path(base, &file);
                    if !matches!(fetcher.files.get(&full, &object), Fetched::Hist(_)) {
                        break;
                    }
                }
                let what = format!("{name} {variation} for {process} in {channel}");
                let Some(h) = fetcher.get(out, words, &file, &object, &what, label) else {
                    continue;
                };
                varied.push((variation, h.clone()));
                card.hists.push(Loaded {
                    channel: channel.clone(),
                    process: process.clone(),
                    nuisance: Some(name.clone()),
                    variation: Some(variation),
                    object,
                    h,
                });
            }
            let Some(nominal) = nominal else { continue };
            for (variation, h) in &varied {
                let report = |rule, message: String| {
                    let what = format!("{name} {variation} for {process} in {channel}");
                    let finding = Finding::error(rule, format!("{what} {message}"));
                    label(finding.at(nu.at.line))
                };
                if h.class != nominal.class {
                    out.push(report(
                        "shapeTypeMismatch",
                        format!(
                            "is a {}, the nominal a {} (Combine stops: 'Mismatched shape types')",
                            h.class.name(),
                            nominal.class.name()
                        ),
                    ));
                }
                if h.nbins() != nominal.nbins() {
                    out.push(report("binCountMismatch", format!("has {} bins, the nominal {}; Combine builds a workspace anyway, hep-combine stops, and the inputs disagree on the binning", h.nbins(), nominal.nbins())));
                }
                let norm = h.integral();
                if nominal.integral() != 0.0 && (norm.is_nan() || norm <= 0.0) {
                    let message = format!(
                        "has integral {} (Combine stops: 'Bogus norm'; it must be positive)",
                        g(norm, 6)
                    );
                    out.push(report("badVariationNorm", message).number("integral", norm));
                }
            }
        }
    }
}

/// `ShapeTools.getPdf`: the shape nuisances Combine keeps that act on one (channel, process) must use one morphing
/// algorithm, their pdf with `?` and then one trailing `U` removed (`shape` = `shape?` = `shapeU`; `shapeN2` differs).
/// A `shape?` line counts even when it has no templates.
fn mixed_morphing(card: &Card, out: &mut Out) {
    let algorithm = |nu: &Nuisance| {
        let pdf = nu.pdf.replace('?', "");
        pdf.strip_suffix('U').map(str::to_string).unwrap_or(pdf)
    };
    for (i, c) in card.cells.iter().enumerate().filter(|(_, c)| c.rate != 0.0) {
        let mut on_cell = card.nuisances.iter().filter(|nu| {
            nu.effective
                && nu.pdf.starts_with("shape")
                && matches!(nu.entries.get(i), Some(Some(_)))
        });
        let Some(first) = on_cell.next() else {
            continue;
        };
        let asked = algorithm(first);
        if let Some(nu) = on_cell.find(|nu| algorithm(nu) != asked) {
            out.push(Finding::error("mixedMorphing", format!("{} on {} in {} morphs with {}, but {} already asked for {asked}: Combine stops ('One can use only one morphing algorithm for a given shape')", nu.name, c.process, c.bin, nu.pdf, first.name)).cell(&c.bin, &c.process).nuisance(&nu.name).at(nu.at));
        }
    }
}
