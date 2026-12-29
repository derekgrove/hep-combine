//! Validate a datacard: CombineHarvester's official checks, the errors Combine would stop on, and checks on the
//! model that neither tool makes.
//!
//! Three layers, each a list of [`Finding`]s with a stable rule code:
//! - official: the eleven checks of CombineHarvester's `ValidateDatacards.py` (`CombineTools/src/ValidationTools.cc`),
//!   with its rule keys, thresholds and conditions, computed on the numbers CombineHarvester itself holds after
//!   reading the card. [`Report::to_official_json`] writes its `validation.json`.
//! - structure: everything in the card text that `text2workspace.py` would stop on (`DatacardParser.py`,
//!   `ShapeTools.py`), collected in one pass with line numbers, instead of one crash at a time; and what Combine
//!   accepts but hep-combine's reader does not.
//! - model: the likelihood itself: flat or weak directions of the Hessian before any fit, bins with data and no
//!   background, autoMCStats bins with nothing to float and how many parameters autoMCStats will add, negative or
//!   non-finite templates, nuisances that do nothing, duplicate or near-miss nuisances, and the findings of
//!   [`crate::lint`].

pub mod hists;
mod model_checks;
mod official;
mod output;
mod structure;
mod text;

use std::panic::{catch_unwind, AssertUnwindSafe};

use serde_json::{json, Map, Value as Json};

use text::Word;

/// How much a finding matters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// Combine (or the fit) will fail, or the model is wrong.
    Error,
    /// Probably a mistake; look at it.
    Warning,
    /// Worth knowing; not a problem in itself.
    Info,
}

impl Severity {
    /// `error`, `warning` or `info`.
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Info => "info",
        }
    }
}

/// Which layer a rule belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layer {
    /// One of the eleven checks of `ValidateDatacards.py`.
    Official,
    /// What `text2workspace.py` would stop on, from the card text and its shapes files.
    Structure,
    /// Checks on the likelihood.
    Model,
}

/// A rule: its code, its layer and what it reports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rule {
    /// The stable code (for the official checks, `ValidateDatacards.py`'s key).
    pub code: &'static str,
    pub layer: Layer,
    /// One line on what a finding of this rule means.
    pub title: &'static str,
}

const fn rule(code: &'static str, layer: Layer, title: &'static str) -> Rule {
    Rule { code, layer, title }
}

/// Every rule, the official ones first in the order `ValidateDatacards.py` prints them.
pub const RULES: &[Rule] = &[
    rule("uncertVarySameDirect", Layer::Official, "up/down templates vary the yield in the same direction"),
    rule("uncertTemplSame", Layer::Official, "up/down templates are identical"),
    rule("emptySystematicShape", Layer::Official, "at least one of the up/down systematic uncertainty templates is empty"),
    rule("largeNormEff", Layer::Official, "uncertainty has a large normalisation effect"),
    rule("smallShapeEff", Layer::Official, "uncertainty probably has no genuine shape effect"),
    rule("emptyProcessShape", Layer::Official, "empty process"),
    rule("emptyBkgBin", Layer::Official, "bins of the template empty in background"),
    rule("binErrorIsNotSumw2", Layer::Official, "histogram bin errors are not sqrt(sumw2), needed for accurate bin-by-bin uncertainties"),
    rule("largeBinError", Layer::Official, "bins of the background template have a large relative bin error"),
    rule("smallSignalProc", Layer::Official, "small signal process"),
    rule("smallShapeEff1bin", Layer::Official, "shape uncertainties with 1 bin only (consider lnN)"),
    rule("officialToolStops", Layer::Structure, "CombineHarvester would stop or crash here, reading the card or in a check, so ValidateDatacards.py gives no result"),
    rule("officialToolReadsDifferently", Layer::Structure, "CombineHarvester reads this differently from Combine, so ValidateDatacards.py checks another card than Combine fits"),
    rule("workspaceNotEvaluated", Layer::Structure, "something in a RooWorkspace that would need evaluating, or that hep-root does not read: the official checks that need it were skipped"),
    rule("unreadableCard", Layer::Structure, "the card cannot be read"),
    rule("badNumber", Layer::Structure, "a number that does not parse, or one Combine refuses"),
    rule("badSyntax", Layer::Structure, "a directive line not in the form Combine expects"),
    rule("headerCount", Layer::Structure, "imax / jmax / kmax disagree with the card"),
    rule("missingLine", Layer::Structure, "a line the card needs (observation, bin, process or rate) is missing"),
    rule("columnCount", Layer::Structure, "bin / observation / process / rate lines of different lengths"),
    rule("nuisanceColumnCount", Layer::Structure, "a nuisance line with the wrong number of entries"),
    rule("ignoredLine", Layer::Structure, "a line Combine does not read"),
    rule("inlineComment", Layer::Structure, "an inline comment on a line that a reader does not strip it from"),
    rule("unknownDirective", Layer::Structure, "an unknown directive or pdf type"),
    rule("notSupportedByHepCombine", Layer::Structure, "valid for Combine, not supported by hep-combine"),
    rule("badBinName", Layer::Structure, "a bin name Combine refuses"),
    rule("duplicateCell", Layer::Structure, "a (bin, process) pair listed twice"),
    rule("signalBackgroundConflict", Layer::Structure, "a process that is signal in one bin and background in another"),
    rule("noSignal", Layer::Structure, "no signal process"),
    rule("emptyChannel", Layer::Structure, "a channel with no process (or no background) contributing"),
    rule("duplicateNuisance", Layer::Structure, "a nuisance declared on more than one line"),
    rule("mixedNuisanceTypes", Layer::Structure, "a nuisance declared with different pdf types"),
    rule("unknownName", Layer::Structure, "a rateParam, param, group or autoMCStats line naming something that does not exist"),
    rule("badShapesLine", Layer::Structure, "a malformed or duplicate shapes line"),
    rule("noShapesRule", Layer::Structure, "no shapes line covers a (channel, process)"),
    rule("autoMcStatsWithoutHistograms", Layer::Structure, "an autoMCStats line on a channel whose shapes line says FAKE, where Combine stops"),
    rule("missingFile", Layer::Structure, "a shapes file that does not exist or does not open"),
    rule("missingHistogram", Layer::Structure, "a histogram that the shapes lines point to but the file does not have"),
    rule("binCountMismatch", Layer::Structure, "templates of one channel with different numbers of bins"),
    rule("rateMismatch", Layer::Structure, "the rate disagrees with the histogram's integral beyond Combine's tolerance"),
    rule("observationMismatch", Layer::Structure, "the observation disagrees with data_obs beyond Combine's tolerance"),
    rule("nullNorm", Layer::Structure, "a process with a rate whose histogram is empty"),
    rule("shapeTypeMismatch", Layer::Structure, "an Up or Down template of another class (TH1F, TH1D, TH1I, ...) than its nominal"),
    rule("mixedMorphing", Layer::Structure, "shape nuisances of one process asking for different morphing algorithms"),
    rule("badVariationNorm", Layer::Structure, "an Up or Down template whose integral is not positive"),
    rule("flatDirection", Layer::Model, "a direction of the parameters the pre-fit Asimov data do not constrain at all"),
    rule("weakDirection", Layer::Model, "a direction of the parameters the pre-fit Asimov data barely constrain"),
    rule("dataWithoutBackground", Layer::Model, "a bin that observes events but expects no background"),
    rule("signalWithoutBackground", Layer::Model, "a bin with signal but no background"),
    rule("mcStatsEmptyBin", Layer::Model, "an autoMCStats bin with no MC error: Barlow-Beeston has nothing to float"),
    rule("mcStatsPreview", Layer::Model, "the parameters autoMCStats will add"),
    rule("negativeRate", Layer::Model, "a rate below zero (other than -1 for a histogram's integral)"),
    rule("negativeBin", Layer::Model, "a template bin with negative content"),
    rule("nonFinite", Layer::Model, "a NaN or infinite number"),
    rule("nonIntegerObservation", Layer::Model, "observations that are not integers (an Asimov or blinded card?)"),
    rule("nuisanceNoEffect", Layer::Model, "a nuisance that affects nothing"),
    rule("identicalNuisances", Layer::Model, "nuisances with the same effect on every cell (merge candidates)"),
    rule("nearMissName", Layer::Model, "nuisance names so alike they may be one nuisance split by a typo"),
    rule("lintLargeKappa", Layer::Model, "lnN factors beyond lint's maximum kappa"),
    rule("lintSameSidedKappa", Layer::Model, "lnN factors with both kappas on one side of 1"),
    rule("lintMcErrorAboveYield", Layer::Model, "cells whose MC error exceeds their yield"),
    rule("lintEmptyBinMcStat", Layer::Model, "a bin observing 0 whose MC-stat parameter can pin its expectation at 0"),
    rule("modelNotBuilt", Layer::Model, "hep-combine could not build the model, so the model checks did not run"),
];

/// The rule with this code.
pub fn rule_of(code: &str) -> Option<&'static Rule> {
    RULES.iter().find(|r| r.code == code)
}

/// Where a finding is: any of channel, process, nuisance, template bin (1-based, as ROOT numbers them), and for
/// findings about the text, the line (1-based) and the columns (1-based, first and last character).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Location {
    pub channel: Option<String>,
    pub process: Option<String>,
    pub nuisance: Option<String>,
    pub bin: Option<usize>,
    pub line: Option<usize>,
    pub columns: Option<(usize, usize)>,
}

/// A line of the card (1-based), with the columns of the word at fault when it is about one.
#[derive(Debug, Clone, Copy, Default)]
pub struct Place {
    line: usize,
    columns: Option<(usize, usize)>,
}

impl From<usize> for Place {
    fn from(line: usize) -> Self {
        Place {
            line,
            columns: None,
        }
    }
}

impl From<&Word> for Place {
    fn from(word: &Word) -> Self {
        Place {
            line: word.line,
            columns: Some((word.first, word.last)),
        }
    }
}

/// A number or a word that a finding carries.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Number(f64),
    Integer(i64),
    Text(String),
}

impl Value {
    fn to_json(&self) -> Json {
        match self {
            Value::Number(x) => json!(x), // null when not finite
            Value::Integer(i) => json!(i),
            Value::Text(s) => json!(s),
        }
    }
}

/// One finding: its rule, severity, location, the numbers behind it and a sentence a physicist can act on.
#[derive(Debug, Clone, PartialEq)]
pub struct Finding {
    pub rule: &'static str,
    pub severity: Severity,
    pub at: Location,
    /// Named values; for an official rule, exactly the fields of its entry in `validation.json`.
    pub values: Vec<(&'static str, Value)>,
    pub message: String,
}

impl Finding {
    /// A finding of `rule` with no location or values yet.
    pub fn new(rule: &'static str, severity: Severity, message: impl Into<String>) -> Finding {
        debug_assert!(rule_of(rule).is_some(), "unknown rule {rule}");
        Finding {
            rule,
            severity,
            at: Location::default(),
            values: Vec::new(),
            message: message.into(),
        }
    }
    fn error(rule: &'static str, message: impl Into<String>) -> Finding {
        Finding::new(rule, Severity::Error, message)
    }
    fn warning(rule: &'static str, message: impl Into<String>) -> Finding {
        Finding::new(rule, Severity::Warning, message)
    }
    fn info(rule: &'static str, message: impl Into<String>) -> Finding {
        Finding::new(rule, Severity::Info, message)
    }

    fn at(mut self, place: impl Into<Place>) -> Self {
        let place = place.into();
        self.at.line = Some(place.line);
        self.at.columns = place.columns;
        self
    }
    /// About `process` in `channel`.
    fn cell(self, channel: &str, process: &str) -> Self {
        self.channel(channel).process(process)
    }
    pub fn channel(mut self, c: &str) -> Self {
        self.at.channel = Some(c.to_string());
        self
    }
    pub fn process(mut self, p: &str) -> Self {
        self.at.process = Some(p.to_string());
        self
    }
    pub fn nuisance(mut self, n: &str) -> Self {
        self.at.nuisance = Some(n.to_string());
        self
    }
    pub fn bin(mut self, b: usize) -> Self {
        self.at.bin = Some(b);
        self
    }
    pub fn line(mut self, l: usize) -> Self {
        self.at.line = Some(l);
        self
    }
    pub fn columns(mut self, c: (usize, usize)) -> Self {
        self.at.columns = Some(c);
        self
    }
    pub fn number(mut self, name: &'static str, x: f64) -> Self {
        self.values.push((name, Value::Number(x)));
        self
    }
    pub fn integer(mut self, name: &'static str, i: i64) -> Self {
        self.values.push((name, Value::Integer(i)));
        self
    }
    pub fn text(mut self, name: &'static str, s: &str) -> Self {
        self.values.push((name, Value::Text(s.to_string())));
        self
    }

    /// This finding's layer.
    pub fn layer(&self) -> Layer {
        rule_of(self.rule).map(|r| r.layer).unwrap_or(Layer::Model)
    }

    /// The value named `name`.
    pub fn value(&self, name: &str) -> Option<&Value> {
        self.values.iter().find(|(n, _)| *n == name).map(|(_, v)| v)
    }

    fn to_json(&self) -> Json {
        let a = &self.at;
        let at: Map<String, Json> = [
            ("channel", a.channel.as_ref().map(|c| json!(c))),
            ("process", a.process.as_ref().map(|p| json!(p))),
            ("nuisance", a.nuisance.as_ref().map(|n| json!(n))),
            ("bin", a.bin.map(|b| json!(b))),
            ("line", a.line.map(|l| json!(l))),
            ("columns", a.columns.map(|c| json!(c))),
        ]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_string(), value?)))
        .collect();
        let values: Map<String, Json> = self
            .values
            .iter()
            .map(|(n, v)| (n.to_string(), v.to_json()))
            .collect();
        json!({
            "rule": self.rule,
            "severity": self.severity.as_str(),
            "location": at,
            "values": values,
            "message": self.message,
        })
    }
}

/// The thresholds and settings of a validation.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// `largeNormEff`: report normalisation effects beyond this fraction (`--checkUncertOver`, 0.1).
    pub check_uncert_over: f64,
    /// `smallSignalProc`: report signals below this fraction of a channel's total signal (`--reportSigUnder`,
    /// 0.001).
    pub report_sig_under: f64,
    /// `largeBinError`: report background bins whose relative error exceeds this (`--reportBinErrOver`, 2).
    pub report_bin_err_over: f64,
    /// The value of `$MASS` in shapes lines (hep-combine's default, 120, as Combine's; `ValidateDatacards.py` uses `*`).
    pub mass: String,
    /// `lintLargeKappa`: lnN factors beyond x this (lint's `--max-kappa`, 3).
    pub max_kappa: f64,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            check_uncert_over: 0.1,
            report_sig_under: 0.001,
            report_bin_err_over: 2.0,
            mass: "120".into(),
            max_kappa: 3.0,
        }
    }
}

/// The findings for one card.
#[derive(Debug, Clone)]
pub struct Report {
    /// The card's path.
    pub card: String,
    pub options: Options,
    /// Every finding: official, then structure, then model, each in the order of [`RULES`].
    pub findings: Vec<Finding>,
    /// Whether CombineHarvester sees a shape card (every process a histogram); the official checks on templates
    /// run only then.
    pub shape_card: bool,
}

fn panic_message(panic: Box<dyn std::any::Any + Send>) -> String {
    panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// Run one pass of the validation and keep its findings. No card may crash `validate`: when the pass panics, its
/// findings are dropped and `on_panic` says what went wrong.
fn guarded<T: Default>(
    findings: &mut Vec<Finding>,
    on_panic: impl FnOnce(String) -> Finding,
    pass: impl FnOnce(&mut Vec<Finding>) -> T,
) -> T {
    let mut found = Vec::new();
    match catch_unwind(AssertUnwindSafe(|| pass(&mut found))) {
        Ok(result) => {
            findings.append(&mut found);
            result
        }
        Err(panic) => {
            findings.push(on_panic(panic_message(panic)));
            T::default()
        }
    }
}

/// Validate the card at `card_path`. Never fails: an unreadable card is a finding.
pub fn validate(card_path: &str, options: &Options) -> Report {
    let mut findings = Vec::new();
    let mut shape_card = false;
    match std::fs::read_to_string(card_path) {
        Err(e) => findings.push(Finding::error(
            "unreadableCard",
            format!("{card_path}: {e}"),
        )),
        Ok(text) => {
            let mut files = hists::Files::default();
            let card = guarded(
                &mut findings,
                |what| {
                    Finding::error("unreadableCard", format!("internal error parsing structure of {card_path} ({what}); please report it"))
                },
                |found| structure::read(card_path, &text, options, &mut files, found),
            );
            shape_card = guarded(
                &mut findings,
                |what| {
                    Finding::warning("officialToolStops", format!("internal error running official validation layer on {card_path} ({what}); please report it"))
                },
                |found| {
                    let ch = official::read(card_path, &text, &options.mass, &mut files);
                    found.extend(ch.stops.iter().chain(&ch.notes).cloned());
                    found.extend(official::checks(&ch, options));
                    ch.is_shape_card()
                },
            );
            guarded(
                &mut findings,
                |what| {
                    Finding::warning("modelNotBuilt", format!("internal error running model checks on {card_path} ({what}); please report it"))
                },
                |found| model_checks::run(card_path, &card, options, found),
            );
        }
    }
    // stable: each rule's findings keep the order they were found in
    findings.sort_by_key(|f| {
        RULES
            .iter()
            .position(|r| r.code == f.rule)
            .unwrap_or(RULES.len())
    });
    Report {
        card: card_path.into(),
        options: options.clone(),
        findings,
        shape_card,
    }
}

impl Report {
    /// The findings of `rule`.
    pub fn of<'a>(&'a self, rule: &'a str) -> impl Iterator<Item = &'a Finding> + 'a {
        self.findings.iter().filter(move |f| f.rule == rule)
    }

    /// Whether any finding is an error.
    pub fn has_errors(&self) -> bool {
        self.findings.iter().any(|f| f.severity == Severity::Error)
    }

    /// `validation.json` as `ValidateDatacards.py` writes it: the eleven official rules only, nested as
    /// `ValidationTools.cc` nests them, keys sorted, four-space indentation and numbers as nlohmann::json prints
    /// them; `null` when there is nothing to report.
    pub fn to_official_json(&self) -> String {
        output::nlohmann(&self.official_tree())
    }

    /// The official rules as a JSON value (what `to_official_json` prints).
    pub fn official_value(&self) -> Json {
        output::tree_to_json(&self.official_tree())
    }

    fn official_tree(&self) -> output::Tree {
        output::official_tree(
            self.findings
                .iter()
                .filter(|f| f.layer() == Layer::Official),
        )
    }

    /// Everything: the card, the options, a count per rule and every finding.
    pub fn to_json(&self) -> Json {
        let mut counts = Map::new();
        for r in RULES {
            let n = self.of(r.code).count();
            if n > 0 {
                counts.insert(r.code.into(), json!(n));
            }
        }
        json!({
            "card": self.card,
            "options": {
                "check_uncert_over": self.options.check_uncert_over,
                "report_sig_under": self.options.report_sig_under,
                "report_bin_err_over": self.options.report_bin_err_over,
                "mass": self.options.mass,
                "max_kappa": self.options.max_kappa,
            },
            "shape_card": self.shape_card,
            "counts": counts,
            "findings": self.findings.iter().map(Finding::to_json).collect::<Vec<_>>(),
        })
    }

    /// The text summary at `print_level` (as `ValidateDatacards.py --printLevel`): 0 nothing; 1 the official block
    /// exactly as the Python tool prints it, then a count per hep-combine rule with its first finding; 2 also the
    /// uncertainties or processes affected (official) and up to ten findings per rule; 3 also the processes per
    /// bin (official) and every finding.
    pub fn summary(&self, print_level: u8) -> String {
        output::summary(self, print_level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_rule_has_one_entry() {
        for (i, r) in RULES.iter().enumerate() {
            assert!(
                RULES[..i].iter().all(|o| o.code != r.code),
                "{} twice",
                r.code
            );
        }
        assert_eq!(
            RULES.iter().filter(|r| r.layer == Layer::Official).count(),
            11
        );
    }
}
