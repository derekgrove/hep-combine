//! Read a Combine datacard (text).
//!
//! Follows Combine's own reader (HiggsAnalysis/CombinedLimit `python/DatacardParser.py`, v10.3.1) for the parts
//! it supports, and stops with a clear message on anything it does not: silently ignoring a line would change the
//! model.
//!
//! Supported: `imax` / `jmax` / `kmax`, `shapes`, `bin` + `observation`, `bin` / `process` / `process` / `rate`,
//! `lnN` (symmetric `1.1` and asymmetric `0.9/1.1`), `rateParam` (a number, optional `[min,max]`), `param`,
//! `lnU`, `gmN`, `shape` / `shapeN` / `shapeU` / `shape*` / `shape?`, rateParam formulas, `extArg`, `flatParam`,
//! `autoMCStats`, `group`, `constr`, `discrete`, `nuisance edit`.
//! Not yet: `gmM`, `trG`, `unif`, `dFD`, parametric shapes: these stop the read.

use std::collections::{HashMap, HashSet};
use std::fmt;

/// A datacard that cannot be read, with the file and line it stopped at.
#[derive(Debug, Clone, PartialEq)]
pub struct DatacardError(pub String);

impl fmt::Display for DatacardError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DatacardError {}

/// One lnN entry: the cell it scales and its (kappa_down, kappa_up). A symmetric entry `k` is stored as
/// `(1/k, k)`, which is exactly how Combine's interpolation treats it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Effect {
    /// Index into `Datacard::cells`.
    pub cell: usize,
    /// Down factor: the yield is multiplied by it at theta = -1.
    pub kappa_down: f64,
    /// Up factor: the yield is multiplied by it at theta = +1.
    pub kappa_up: f64,
}

/// One lnN nuisance and the cells it touches, in the order of the rate line.
#[derive(Debug, Clone, PartialEq)]
pub struct LogNormal {
    /// The nuisance's name (the first word of its line).
    pub name: String,
    /// Its effects, one per cell it touches.
    pub effects: Vec<Effect>,
    /// `lnU`: no constraint, the nuisance is flat on [-1, 1].
    pub flat: bool,
}

/// A `gmN` nuisance: the cells' yields are alpha x theta, theta constrained by Poisson(N; theta), starting at N + 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Gamma {
    pub name: String,
    /// N, the control-region count.
    pub n: f64,
    /// (cell, alpha).
    pub alphas: Vec<(usize, f64)>,
}

/// A shape systematic: its pdf name as written, and the scale on each cell it touches.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapeSyst {
    pub name: String,
    pub kind: String,
    /// (cell, scale).
    pub scales: Vec<(usize, f64)>,
}

/// A rateParam defined by a formula of other parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct RateFormula {
    pub name: String,
    pub targets: Vec<(String, String)>,
    pub text: String,
    pub expr: crate::formula::Expr,
    /// The parameters `@0`, `@1`, ...
    pub args: Vec<String>,
}

impl LogNormal {
    /// The (kappa_down, kappa_up) of this nuisance on `cell`, if it has an effect there.
    pub fn effect(&self, cell: usize) -> Option<(f64, f64)> {
        self.effects
            .iter()
            .find(|e| e.cell == cell)
            .map(|e| (e.kappa_down, e.kappa_up))
    }
}

/// A free multiplicative factor on every (bin, process) its patterns match.
#[derive(Debug, Clone, PartialEq)]
pub struct RateParam {
    /// The parameter's name.
    pub name: String,
    /// (bin pattern, process pattern), shell-style wildcards (`*`, `?`, `[...]`).
    pub targets: Vec<(String, String)>,
    /// The value of the line that makes it: Combine keeps the `rateParam` lines by (bin, process), in the order each
    /// pair is first named, and makes a parameter from the first line of its name it meets going through the pairs in
    /// that order (`ModelTools.py`, `doRateParams`); the other lines of its name only say what it scales.
    pub initial: f64,
    /// The `[min,max]` of that line; without one the parameter has no range.
    pub bounds: Option<(f64, f64)>,
}

/// A Gaussian constraint on a parameter: mean, and sigma (or sigma_down, sigma_up).
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    /// The constrained parameter's name.
    pub name: String,
    /// Mean of the Gaussian.
    pub mean: f64,
    /// Its width below the mean.
    pub sigma_down: f64,
    /// Its width above the mean.
    pub sigma_up: f64,
    /// The `[min,max]` a third argument gives. Without one Combine keeps the parameter within 4 sigma of the mean.
    pub range: Option<(f64, f64)>,
}

impl Param {
    /// The parameter's range, as Combine makes it (`ModelTools.py`, `doNuisances`): the line's own, or 4 sigma either
    /// side of the mean.
    pub fn bounds(&self) -> (f64, f64) {
        self.range.unwrap_or((self.mean - 4.0 * self.sigma_down, self.mean + 4.0 * self.sigma_up))
    }
}

/// An `autoMCStats` line: `<channel> autoMCStats <threshold> [include-signal] [hist-mode]`.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoMcStats {
    /// Bin name or pattern.
    pub channel: String,
    /// Bins whose total MC events (sum^2 / err^2) are at most this get per-process parameters; below 0, the channel
    /// gets no MC-statistics parameters at all.
    pub threshold: f64,
    /// Whether signal processes count in the bin's MC error.
    pub include_signal: bool,
    /// Combine's histogram mode (read, not used).
    pub hist_mode: i64,
}

/// A `constr` formula Gaussian constraint: `<name> constr <formula> [<args>] <delta>`
/// (used e.g. for Tikhonov regularization in unfolding).
#[derive(Debug, Clone, PartialEq)]
pub struct Constr {
    pub name: String,
    pub formula: String,
    pub args: Vec<String>,
    pub delta: f64,
}

/// A `discrete` category index parameter: `<name> discrete` (for `RooMultiPdf` discrete profiling).
#[derive(Debug, Clone, PartialEq)]
pub struct Discrete {
    pub name: String,
}

/// A `shapes` line: process, channel, file, histogram, and the systematic histogram if given.
#[derive(Debug, Clone, PartialEq)]
pub struct ShapesLine {
    /// Process name or `*`.
    pub process: String,
    /// Channel (bin) name or `*`.
    pub channel: String,
    /// The ROOT file, relative to the card, or `FAKE`.
    pub file: String,
    /// Histogram path template (`$CHANNEL`, `$PROCESS`, `$MASS`).
    pub histogram: String,
    /// Template of the systematic variations' histograms (`$SYSTEMATIC`).
    pub systematic: Option<String>,
}

/// An `extArg` parameter declaration: `(name, initial_value, optional_bounds)`.
pub type ExtArg = (String, f64, Option<(f64, f64)>);

/// A datacard read into plain values.
#[derive(Debug, Clone, PartialEq)]
pub struct Datacard {
    /// Where the card was read from.
    pub path: String,
    /// Channel names, in the order of the observation line.
    pub bins: Vec<String>,
    /// Observed count of each bin, in the order of `bins`.
    pub observation: Vec<f64>,
    /// (bin, process), in the order of the rate line.
    pub cells: Vec<(String, String)>,
    /// Expected rate of each cell.
    pub rates: Vec<f64>,
    /// Process names with process index <= 0.
    pub signals: HashSet<String>,
    /// The `shapes` lines, in order.
    pub shapes: Vec<ShapesLine>,
    /// The `lnN` nuisances, in order.
    pub lognormals: Vec<LogNormal>,
    /// The `rateParam`s, in the order first named.
    pub rate_params: Vec<RateParam>,
    /// The `param` constraints.
    pub params: Vec<Param>,
    /// The `autoMCStats` lines.
    pub auto_mc_stats: Vec<AutoMcStats>,
    /// The `gmN` nuisances.
    pub gammas: Vec<Gamma>,
    /// The shape systematics.
    pub shape_systs: Vec<ShapeSyst>,
    /// rateParams defined by a formula.
    pub formulas: Vec<RateFormula>,
    /// `extArg` parameters: name, value, range.
    pub ext_args: Vec<ExtArg>,
    /// The `extArg` parameters the card holds constant (`[const]` where the range goes),
    /// plus parameters frozen by `nuisance edit freeze`.
    pub constants: Vec<String>,
    /// Group name and its members, in the order first defined.
    pub groups: Vec<(String, Vec<String>)>,
    /// The names of the systematic lines (`lnN`, `lnU`, `shape*`, `gmN`, `param`), each once, in the order of the card:
    /// the order of Combine's nuisance parameters.
    pub systematics: Vec<String>,
    /// The type of the first line of each name in `systematics`: the line that makes Combine's variable, and with it
    /// the variable's range, whatever a later line of the name says.
    pub first_kinds: Vec<String>,
    /// `constr` formula Gaussian constraints, in order.
    pub constrs: Vec<Constr>,
    /// `discrete` category parameters, in order.
    pub discretes: Vec<Discrete>,
    /// `nuisance edit ...` directives recorded from the card, in order.
    pub nuisance_edits: Vec<crate::cards::nuisance_edit::NuisanceEdit>,
    /// Parameters frozen via `nuisance edit freeze` (also mirrored into `constants`).
    pub frozen_nuisances: Vec<String>,
    /// Original template systematic names for shape systematics renamed via `nuisance edit rename`:
    /// `(new_syst_name, bin, process) -> original_syst_name` (Combine's `systematicsShapeMap`).
    pub shape_rename_map: HashMap<(String, String, String), String>,
    /// Global `param` renamings (`old_name -> new_name`, Combine's `systematicsParamMap`).
    pub param_rename_map: HashMap<String, String>,
    /// Shape systematic `(syst_name, bin, process)` cells whose Up/Down templates are flagged as flipped.
    pub flipped_shapes: HashSet<(String, String, String)>,
    /// Asymmetric `lo/hi` fallback kappas on `shape?` lines: `(syst_name, cell) -> (kappa_down, kappa_up)`.
    pub shape_opt_asym: HashMap<(String, usize), (f64, f64)>,
    /// Process IDs from the card's integer `process` line, in the order of `cells`.
    pub process_ids: Vec<i64>,
    /// `flatParam` names declared in the card, in order.
    pub flat_params: Vec<String>,
    /// Nuisance names declared with the `[nofloat]` suffix.
    pub nofloat: HashSet<String>,
    /// Whether `nuisance_edits` have already been applied to the card AST.
    pub edits_applied: bool,
}

impl Datacard {
    /// Process names, in the order they first appear on the rate line.
    pub fn processes(&self) -> Vec<&str> {
        let mut seen: Vec<&str> = Vec::new();
        for (_, p) in &self.cells {
            if !seen.contains(&p.as_str()) {
                seen.push(p);
            }
        }
        seen
    }

    /// Three lines: the path, the counts of bins, processes and cells, and the counts of each kind of nuisance.
    pub fn summary(&self) -> String {
        let n_entries: usize = self.lognormals.iter().map(|l| l.effects.len()).sum();
        // formulas and extArgs are named where a card has them
        let mut more = String::new();
        if !self.formulas.is_empty() {
            more += &format!(", {} rateParam formulas", self.formulas.len());
        }
        if !self.ext_args.is_empty() {
            more += &format!(", {} extArgs", self.ext_args.len());
        }
        format!(
            "{}\n  {} bins, {} processes ({} signal), {} (bin, process) cells\n  {} lnN nuisances ({} entries), {} rateParams{more}, {} param constraints, autoMCStats: {}",
            self.path,
            self.bins.len(),
            self.processes().len(),
            self.signals.len(),
            self.cells.len(),
            self.lognormals.len(),
            n_entries,
            self.rate_params.len(),
            self.params.len(),
            if self.auto_mc_stats.is_empty() { "no" } else { "yes" },
        )
    }
}

/// Pre-tokenized glob element for linear-backtracking $O(n \cdot m)$ matching (`REV-ARCH-05`).
enum GlobTok<'a> {
    Star,
    Any,
    Char(char),
    Set(&'a [char]),
}

/// Shell-style wildcard match of the whole `name`, case-sensitive (Python's `fnmatch.fnmatchcase`): `*` any run,
/// `?` one character, `[abc]`, `[a-z]`, `[!abc]` one character of (or not of) a set.
///
/// Uses an iterative two-pointer matcher with single-star backtracking ($O(n \cdot m)$ worst-case
/// time, immune to exponential multi-star blowup).
pub fn matches(pattern: &str, name: &str) -> bool {
    if !pattern.contains(['*', '?', '[']) {
        return pattern == name;
    }
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    let mut toks: Vec<GlobTok<'_>> = Vec::with_capacity(p.len());
    let mut i = 0;
    while i < p.len() {
        match p[i] {
            '*' => {
                if !matches!(toks.last(), Some(GlobTok::Star)) {
                    toks.push(GlobTok::Star);
                }
                i += 1;
            }
            '?' => {
                toks.push(GlobTok::Any);
                i += 1;
            }
            '[' => match set_end(&p[i..]) {
                Some(end) => {
                    toks.push(GlobTok::Set(&p[i + 1..i + end]));
                    i += end + 1;
                }
                // An unclosed `[` is a literal character, as in fnmatch.
                None => {
                    toks.push(GlobTok::Char('['));
                    i += 1;
                }
            },
            c => {
                toks.push(GlobTok::Char(c));
                i += 1;
            }
        }
    }

    let (mut ti, mut ni) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while ni < n.len() {
        match toks.get(ti) {
            Some(GlobTok::Star) => {
                ti += 1;
                star = Some((ti, ni));
            }
            Some(GlobTok::Any) => {
                ti += 1;
                ni += 1;
            }
            Some(GlobTok::Char(c)) if *c == n[ni] => {
                ti += 1;
                ni += 1;
            }
            Some(GlobTok::Set(set)) if in_set(set, n[ni]) => {
                ti += 1;
                ni += 1;
            }
            _ => {
                if let Some((star_ti, star_ni)) = star {
                    let next_ni = star_ni + 1;
                    star = Some((star_ti, next_ni));
                    ti = star_ti;
                    ni = next_ni;
                } else {
                    return false;
                }
            }
        }
    }
    while matches!(toks.get(ti), Some(GlobTok::Star)) {
        ti += 1;
    }
    ti == toks.len()
}

/// Index of the `]` closing the set that starts at `p[0] == '['` (a `]` right after `[` or `[!` is a member).
fn set_end(p: &[char]) -> Option<usize> {
    let mut i = 1;
    if p.get(i) == Some(&'!') {
        i += 1;
    }
    if p.get(i) == Some(&']') {
        i += 1;
    }
    (i..p.len()).find(|&j| p[j] == ']')
}

fn in_set(set: &[char], c: char) -> bool {
    let (negate, set) = match set.first() {
        Some('!') => (true, &set[1..]),
        _ => (false, set),
    };
    let mut found = false;
    let mut i = 0;
    while i < set.len() {
        if i + 2 < set.len() && set[i + 1] == '-' {
            found |= set[i] <= c && c <= set[i + 2];
            i += 3;
        } else {
            found |= set[i] == c;
            i += 1;
        }
    }
    found != negate
}

fn number(text: &str, place: &str) -> Result<f64, DatacardError> {
    // `nan` and `inf` parse, here as in Python, and no card means either: every result would be NaN
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(DatacardError(format!("{place}: expected a number, got '{text}'"))),
    }
}

/// The two ends of a range written `min,max`: numbers, or an infinity for an open end, with something between them.
fn ends(inner: &str) -> Option<(f64, f64)> {
    let (lo, hi) = inner.split_once(',')?;
    let (lo, hi) = (lo.trim().parse::<f64>().ok()?, hi.trim().parse::<f64>().ok()?);
    (lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY).then_some((lo, hi))
}

/// An lnN entry as (kappa_down, kappa_up), or `None` for `-` and for an entry of exactly 0 or 1 (no effect).
fn kappa(text: &str, place: &str) -> Result<Option<(f64, f64)>, DatacardError> {
    if text == "-" {
        return Ok(None);
    }
    if let Some((lo, hi)) = text.split_once('/') {
        let (lo, hi) = (number(lo, place)?, number(hi, place)?);
        if lo <= 0.0 || hi <= 0.0 {
            return Err(DatacardError(format!(
                "{place}: lnN kappas must be > 0, got {text}"
            )));
        }
        return Ok(Some((lo, hi)));
    }
    let k = number(text, place)?;
    if k == 0.0 || k == 1.0 {
        return Ok(None); // Combine skips 0 ("-") and 1 (no effect)
    }
    if k < 0.0 {
        return Err(DatacardError(format!(
            "{place}: lnN kappa must be > 0, got {text}"
        )));
    }
    Ok(Some((1.0 / k, k)))
}

/// Read the datacard at `path` (applying all `nuisance edit` directives in order).
pub fn read(path: &str) -> Result<Datacard, DatacardError> {
    let text = std::fs::read_to_string(path).map_err(|e| DatacardError(format!("{path}: {e}")))?;
    parse(path, &text)
}

/// Read the datacard at `path` without applying `nuisance edit` directives (used by `combine_cards`,
/// matching Combine's `combineCards.py` `evaluateEdits = False`).
pub fn read_raw(path: &str) -> Result<Datacard, DatacardError> {
    let text = std::fs::read_to_string(path).map_err(|e| DatacardError(format!("{path}: {e}")))?;
    parse_raw(path, &text)
}

/// A `rateParam` line with a number, for one of the (bin, process) pairs it names.
struct RateParamLine {
    /// The pair's place in the order the card first names the pairs.
    pair: usize,
    /// The line of the card, from 1.
    line: usize,
    name: String,
    value: f64,
    range: Option<(f64, f64)>,
}

/// Whether a line before the rate line reads as a systematic or a directive of the card: its second word is a type
/// and what follows has that type's form (columns of numbers and dashes after `lnN` or `shape`, a mean after `param`,
/// a value or a formula after a rateParam's bin and process). Free text does not: a title, `Combination of ...`,
/// `Signal shape study`.
fn misplaced(words: &[&str]) -> bool {
    let number = |k: usize| words.get(k).is_some_and(|w| w.parse::<f64>().is_ok());
    // the columns of a systematic: numbers, two with a slash, dashes
    let columns = |from: usize| {
        words.len() > from && words[from..].iter().all(|w| *w == "-" || w.split('/').all(|x| x.parse::<f64>().is_ok()))
    };
    match words[1] {
        "lnN" | "lnU" | "gmM" | "trG" => columns(2),
        kind if kind.starts_with("shape") => columns(2),
        "gmN" | "dFD" | "dFD2" => number(2) && columns(3),
        "unif" => number(2) && number(3) && columns(4),
        "param" | "autoMCStats" => number(2),
        "rateParam" => number(4) || words.get(4).is_some_and(|w| w.contains(['@', '(']) || w.contains(".root:")),
        "group" => matches!(words.get(2), Some(&"=") | Some(&"+=")),
        "extArg" => number(2) || words.get(2).is_some_and(|w| w.contains(".root:")),
        "flatParam" | "discrete" => words.len() == 2,
        "constr" => words.len() > 2,
        "edit" => words.len() >= 3,
        _ => false,
    }
}

/// Extract variable names referenced in a `constr` formula when explicit `<args>` are omitted.
fn extract_formula_args(formula: &str) -> Vec<String> {
    let bytes = formula.as_bytes();
    let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut args = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c == b'@' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else if c.is_ascii_digit() || (c == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                let mut j = i + 1;
                if j < bytes.len() && matches!(bytes[j], b'+' | b'-') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    i = j;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < bytes.len() && is_word(bytes[i]) {
                i += 1;
            }
            let ident = &formula[start..i];
            let is_func_or_ns = matches!(bytes.get(i), Some(b'(' | b':'))
                || (start >= 1 && matches!(bytes[start - 1], b':' | b'.'));
            if !is_func_or_ns && !args.iter().any(|a| a == ident) {
                args.push(ident.to_string());
            }
        } else {
            i += 1;
        }
    }
    args
}

/// Parse the `<delta>` sigma of a `constr` line: either a positive number or RooFit factory syntax `name[number]`.
fn parse_constr_delta(text: &str, place: &str) -> Result<f64, DatacardError> {
    let raw = if let Some((_, rest)) = text.split_once('[') {
        rest.strip_suffix(']').unwrap_or(rest)
    } else {
        text
    };
    let v = number(raw, place)?;
    if v <= 0.0 {
        return Err(DatacardError(format!("{place}: constr delta must be > 0, got '{text}'")));
    }
    Ok(v)
}

/// Read a datacard from its text and apply all `nuisance edit` directives in Combine execution order;
/// `path` is where it came from (for messages, and the base of relative shapes files).
pub fn parse(path: &str, text: &str) -> Result<Datacard, DatacardError> {
    let mut card = parse_raw(path, text)?;
    if !card.nuisance_edits.is_empty() {
        crate::cards::nuisance_edit::apply_edits(&mut card)?;
    } else {
        card.edits_applied = true;
    }
    Ok(card)
}

/// Read a datacard from its text without applying `nuisance edit` directives (records them in
/// `Datacard::nuisance_edits` with `edits_applied = false` when any are present).
pub fn parse_raw(path: &str, text: &str) -> Result<Datacard, DatacardError> {
    let mut bins: Option<Vec<String>> = None;
    let mut observation: Option<Vec<f64>> = None;
    let mut shapes = Vec::new();
    let mut cell_bins: Option<Vec<String>> = None;
    let mut cell_procs: Option<Vec<String>> = None;
    let mut cell_ids: Option<Vec<i64>> = None;
    let mut cell_rates: Option<Vec<f64>> = None;
    let mut lognormals = Vec::new();
    let mut rate_params: Vec<RateParam> = Vec::new();
    let mut params = Vec::new();
    let mut auto = Vec::new();
    let mut groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut gammas: Vec<Gamma> = Vec::new();
    let mut shape_systs: Vec<ShapeSyst> = Vec::new();
    let mut formulas: Vec<RateFormula> = Vec::new();
    let mut ext_args: Vec<ExtArg> = Vec::new();
    let mut constants: Vec<String> = Vec::new();
    let mut systematics: Vec<String> = Vec::new();
    let mut first_kinds: Vec<String> = Vec::new();
    let mut constrs: Vec<Constr> = Vec::new();
    let mut discretes: Vec<Discrete> = Vec::new();
    let mut nuisance_edits: Vec<crate::cards::nuisance_edit::NuisanceEdit> = Vec::new();
    let mut shape_opt_asym: HashMap<(String, usize), (f64, f64)> = HashMap::new();
    let mut flat_params: Vec<String> = Vec::new();
    let mut nofloat: HashSet<String> = HashSet::new();
    // Combine's table of the rateParam lines: the (bin, process) pairs in the order each is first named, and every
    // line with a number, once for each pair it names
    let mut rp_pairs: HashMap<(String, String), usize> = HashMap::new();
    let mut rp_lines: Vec<RateParamLine> = Vec::new();
    // the first line before the rate line that reads as a systematic
    let mut early: Option<String> = None;

    for (index, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        // a line of dashes parts the card; Combine skips whatever starts with two
        if line.is_empty() || line.starts_with("--") {
            continue;
        }
        let place = format!("{path}:{}", index + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        let key = words[0];

        // After the rate line Combine reads every line as a systematic or a directive, the card's keywords among them
        // (it stops at one: "Unsupported pdf"): none is taken a second time here.
        let header = cell_rates.is_none();
        if header && matches!(key, "imax" | "jmax" | "kmax") {
            continue;
        }
        if header && key == "shapes" {
            // a FAKE line (a counting channel in a card of shapes) names no histogram
            if words.len() < 5 && !(words.len() == 4 && words[3] == "FAKE") {
                return Err(DatacardError(format!(
                    "{place}: shapes line needs process, channel, file, histogram"
                )));
            }
            shapes.push(ShapesLine {
                process: words[1].into(),
                channel: words[2].into(),
                file: words[3].into(),
                histogram: words.get(4).map_or(String::new(), |s| s.to_string()),
                systematic: words.get(5).map(|s| s.to_string()),
            });
            continue;
        }
        // The first `bin` line names the channels; the second (after observation) names each cell's bin.
        if header && key == "bin" && cell_bins.is_none() && observation.is_none() && bins.is_none() {
            bins = Some(words[1..].iter().map(|s| s.to_string()).collect());
            continue;
        }
        if header && (key == "observation" || key == "Observation") {
            let Some(names) = &bins else {
                return Err(DatacardError(format!(
                    "{place}: observation before its bin line"
                )));
            };
            if words.len() - 1 != names.len() {
                return Err(DatacardError(format!(
                    "{place}: {} observations for {} bins",
                    words.len() - 1,
                    names.len()
                )));
            }
            observation = Some(
                words[1..]
                    .iter()
                    .map(|v| number(v, &place))
                    .collect::<Result<_, _>>()?,
            );
            continue;
        }
        if header && key == "bin" {
            cell_bins = Some(words[1..].iter().map(|s| s.to_string()).collect());
            continue;
        }
        if header && key == "process" {
            // Two process lines: one of indices (all integers), one of names.
            match words[1..]
                .iter()
                .map(|v| v.parse::<i64>())
                .collect::<Result<Vec<i64>, _>>()
            {
                Ok(ids) => cell_ids = Some(ids),
                Err(_) => cell_procs = Some(words[1..].iter().map(|s| s.to_string()).collect()),
            }
            continue;
        }
        if header && key == "rate" {
            cell_rates = Some(
                words[1..]
                    .iter()
                    .map(|v| number(v, &place))
                    .collect::<Result<_, _>>()?,
            );
            continue;
        }

        // Before the rate line Combine reads only its keywords and skips any other line: `combineCards.py` writes one
        // ("Combination of ..."). A line that reads as a systematic there is refused once the card is read (Combine
        // would leave it out without a word), if the card has a rate line: without one, that is what is wrong.
        if header {
            if words.len() > 1 && early.is_none() && misplaced(&words) {
                early = Some(format!("{place}: {} {} comes before the rate line, where Combine skips it", words[0], words[1]));
            }
            continue;
        }

        // systematics and directives: "<name> <type> ..."; a line of one word is none, and Combine skips it
        if words.len() < 2 {
            continue;
        }
        let (raw_name, kind) = (words[0], words[1]);
        let name = if let Some(base) = raw_name.strip_suffix("[nofloat]") {
            nofloat.insert(base.to_string());
            base
        } else {
            raw_name
        };
        if (matches!(kind, "lnN" | "lnU" | "param" | "gmN") || kind.starts_with("shape"))
            && !systematics.iter().any(|s| s == name)
        {
            systematics.push(name.into());
            first_kinds.push(kind.into());
        }
        match kind {
            "lnN" | "lnU" => {
                let (Some(rates), Some(cbins), Some(cprocs)) =
                    (&cell_rates, &cell_bins, &cell_procs)
                else {
                    return Err(DatacardError(format!("{place}: lnN before the rate line")));
                };
                let values = &words[2..];
                if values.len() != rates.len() {
                    return Err(DatacardError(format!(
                        "{place}: {name} has {} entries for {} cells",
                        values.len(),
                        rates.len()
                    )));
                }
                let mut ln = LogNormal {
                    name: name.into(),
                    effects: Vec::new(),
                    flat: kind == "lnU",
                };
                for (cell, value) in values
                    .iter()
                    .enumerate()
                    .take(cbins.len().min(cprocs.len()))
                {
                    let at = format!("{place} ({name}, {}, {})", cbins[cell], cprocs[cell]);
                    if let Some((kappa_down, kappa_up)) = kappa(value, &at)? {
                        ln.effects.push(Effect {
                            cell,
                            kappa_down,
                            kappa_up,
                        });
                    }
                }
                lognormals.push(ln);
            }
            "rateParam" => {
                if words.len() < 5 || words.len() > 6 {
                    return Err(DatacardError(format!(
                        "{place}: rateParam takes a bin, a process and a value with an optional [min,max], or a formula and its arguments"
                    )));
                }
                if words[4].contains(".root:") {
                    return Err(DatacardError(format!(
                        "{place}: rateParams from a workspace are not supported yet"
                    )));
                }
                // The pairs the line names. With a `*` in the bin or in the process Combine goes through every process
                // and for each every bin, and takes those that match the two as patterns; without one the two are
                // names as they stand.
                let named: Vec<(String, String)> = if words[2].contains('*') || words[3].contains('*') {
                    let mut seen = HashSet::new();
                    let processes = cell_procs.iter().flatten().filter(|p| seen.insert(p.as_str()));
                    processes
                        .filter(|p| matches(words[3], p))
                        .flat_map(|p| bins.iter().flatten().filter(|b| matches(words[2], b)).map(move |b| (b.clone(), p.clone())))
                        .collect()
                } else {
                    // a bin of the card and a process of the card, though not every bin has every process: of the
                    // lines `combineCards.py` writes for a `*`, those for a bin without the process scale nothing
                    if let (Some(bins), Some(processes)) = (&bins, &cell_procs) {
                        if !bins.iter().any(|b| b == words[2]) || !processes.iter().any(|p| p == words[3]) {
                            return Err(DatacardError(format!("{place}: rateParam {name}: no such channel/process '{}/{}'", words[2], words[3])));
                        }
                    }
                    vec![(words[2].to_string(), words[3].to_string())]
                };
                if named.is_empty() {
                    return Err(DatacardError(format!(
                        "{place}: rateParam {name} with process '{}' bin '{}' doesn't match anything",
                        words[3], words[2]
                    )));
                }
                let mut pairs = Vec::with_capacity(named.len());
                for pair in named {
                    let next = rp_pairs.len();
                    pairs.push(*rp_pairs.entry(pair).or_insert(next));
                }
                if words[4].parse::<f64>().is_err() {
                    // A formula comes with its arguments. The value of a line of five words, and of a line that ends
                    // in a range, is a number to Combine, which stops where it is none (`addRateParam`)
                    if words.get(5).is_none_or(|w| w.contains('[') && w.contains(']')) {
                        return Err(DatacardError(format!(
                            "{place}: rateParam {name}: {} is not a number, and a formula needs its arguments after it",
                            words[4]
                        )));
                    }
                    let args: Vec<String> = words
                        .get(5)
                        .map(|a| a.split(',').map(String::from).collect())
                        .unwrap_or_default();
                    let target = (words[2].to_string(), words[3].to_string());
                    if let Some(f) = formulas.iter_mut().find(|f| f.name == name) {
                        // Combine makes the first formula of a name and takes the other lines for it
                        if f.text != words[4] || f.args != args {
                            return Err(DatacardError(format!(
                                "{place}: rateParam {name} is the formula {} of {} on another line, and {} of {} here",
                                f.text,
                                f.args.join(","),
                                words[4],
                                args.join(",")
                            )));
                        }
                        f.targets.push(target);
                        continue;
                    }
                    let expr = crate::formula::parse(words[4])
                        .and_then(|e| e.check().map(|_| e))
                        .map_err(|e| DatacardError(format!("{place}: {e}")))?;
                    formulas.push(RateFormula {
                        name: name.into(),
                        targets: vec![target],
                        text: words[4].into(),
                        expr,
                        args,
                    });
                    continue;
                }
                let value = number(words[4], &place)?;
                let range = match words.get(5) {
                    Some(range) => Some(ends(range.trim_matches(['[', ']'])).ok_or_else(|| {
                        DatacardError(format!("{place}: rateParam range should be [min,max], got {range}"))
                    })?),
                    None => None,
                };
                rp_lines.extend(pairs.into_iter().map(|pair| RateParamLine { pair, line: index + 1, name: name.to_string(), value, range }));
                let at = match rate_params.iter().position(|rp| rp.name == name) {
                    Some(at) => at,
                    None => {
                        // its value and range are set below, from the line that makes it
                        rate_params.push(RateParam {
                            name: name.into(),
                            targets: Vec::new(),
                            initial: value,
                            bounds: range,
                        });
                        rate_params.len() - 1
                    }
                };
                rate_params[at]
                    .targets
                    .push((words[2].into(), words[3].into()));
            }
            "param" => {
                let (Some(mean), Some(sigma)) = (words.get(2), words.get(3)) else {
                    return Err(DatacardError(format!(
                        "{place}: param needs a mean and a sigma"
                    )));
                };
                let mean = number(mean, &place)?;
                let range = match words.get(4) {
                    Some(r) => Some(r.strip_prefix('[').and_then(|r| r.strip_suffix(']')).and_then(ends).ok_or_else(|| {
                        DatacardError(format!("{place}: param range should be [min,max], got {r}"))
                    })?),
                    None => None,
                };
                let (sigma_down, sigma_up) = match sigma.split_once('/') {
                    Some((lo, hi)) => (number(lo, &place)?.abs(), number(hi, &place)?.abs()),
                    None => (number(sigma, &place)?, number(sigma, &place)?),
                };
                // a width of 0 or below gives a range that holds nothing (RooFit says so, and Combine goes on)
                if sigma_down <= 0.0 || sigma_up <= 0.0 {
                    return Err(DatacardError(format!("{place}: param {name} needs a sigma above 0, got {sigma}")));
                }
                // Accept `r param` with arbitrary (including negative) lower bounds (`REV-PHYS-07.7c`).
                let param = Param { name: name.into(), mean, sigma_down, sigma_up, range };
                params.push(param);
            }
            "autoMCStats" => {
                let integer = |text: &str| {
                    text.parse::<i64>().map_err(|_| {
                        DatacardError(format!("{place}: expected an integer, got '{text}'"))
                    })
                };
                let Some(threshold) = words.get(2) else {
                    return Err(DatacardError(format!(
                        "{place}: autoMCStats needs a threshold"
                    )));
                };
                // as Combine reads the line (DatacardParser.py): at most five words, and a channel of the card
                // unless the name is a pattern
                if words.len() > 5 {
                    return Err(DatacardError(format!(
                        "{place}: autoMCStats takes a threshold, include-signal and hist-mode, got {}",
                        words[2..].join(" ")
                    )));
                }
                if !name.contains('*') && !bins.iter().flatten().chain(cell_bins.iter().flatten()).any(|b| b == name) {
                    return Err(DatacardError(format!("{place}: autoMCStats: no such channel '{name}'")));
                }
                auto.push(AutoMcStats {
                    channel: name.into(),
                    threshold: number(threshold, &place)?,
                    include_signal: match words.get(3) {
                        Some(v) => integer(v)? != 0,
                        None => false,
                    },
                    hist_mode: match words.get(4) {
                        Some(v) => integer(v)?,
                        None => 1,
                    },
                });
            }
            "group" => {
                // `=` names a group and `+=` adds to one, as in Combine, which stops at anything else
                let members = words.get(3..).unwrap_or_default().iter().map(|s| s.to_string());
                match (words.get(2), groups.iter_mut().find(|(g, _)| g == name)) {
                    (Some(&"="), None) => groups.push((name.into(), members.collect())),
                    (Some(&"+="), Some(group)) => {
                        for member in members {
                            if !group.1.contains(&member) {
                                group.1.push(member);
                            }
                        }
                    }
                    (Some(&"="), Some(_)) => return Err(DatacardError(format!("{place}: group {name} is defined twice"))),
                    (Some(&"+="), None) => {
                        return Err(DatacardError(format!("{place}: group {name} is added to before it is defined")))
                    }
                    _ => return Err(DatacardError(format!("{place}: group {name} needs = or += before its members"))),
                }
            }
            "gmN" => {
                let (Some(rates), Some(n)) = (&cell_rates, words.get(2)) else {
                    return Err(DatacardError(format!("{place}: gmN needs N, after the rate line")));
                };
                // Combine reads the count with Python's int(): 2.0 is none, and nothing is observed a negative
                // number of times
                let n = match n.parse::<i64>() {
                    Ok(n) if n >= 0 => n as f64,
                    _ => return Err(DatacardError(format!("{place}: gmN {name}: N is a whole number, 0 or more, got {n}"))),
                };
                let values = &words[3..];
                if values.len() != rates.len() {
                    return Err(DatacardError(format!(
                        "{place}: {name} has {} entries for {} cells",
                        values.len(),
                        rates.len()
                    )));
                }
                let mut alphas = Vec::new();
                for (cell, v) in values.iter().enumerate() {
                    if v.chars().all(|c| c == '-') {
                        continue;
                    }
                    let alpha = number(v, &place)?;
                    if alpha != 0.0 {
                        // as Combine (ModelTools.py): the rate must agree with alpha x N.
                        // When `rates[cell] < 0.0` (the `-1` shape-integral sentinel), defer the
                        // normalization cross-check until `shapes::expand` resolves the template
                        // integral (`REV-PHYS-03`, matching Combine `ShapeTools.py:564-566`).
                        if rates[cell] >= 0.0
                            && (alpha * n - rates[cell]).abs() > (0.05 * rates[cell].max(1.0)).max(alpha)
                        {
                            return Err(DatacardError(format!(
                                "{place}: {name}: alpha x N = {} but the rate is {}",
                                alpha * n,
                                rates[cell]
                            )));
                        }
                        alphas.push((cell, alpha));
                    }
                }
                gammas.push(Gamma { name: name.into(), n, alphas });
            }
            k if k.starts_with("shape") => {
                let Some(rates) = &cell_rates else {
                    return Err(DatacardError(format!("{place}: {kind} before the rate line")));
                };
                let values = &words[2..];
                if values.len() != rates.len() {
                    return Err(DatacardError(format!(
                        "{place}: {name} has {} entries for {} cells",
                        values.len(),
                        rates.len()
                    )));
                }
                let mut scales = Vec::new();
                for (cell, v) in values.iter().enumerate() {
                    if v.chars().all(|c| c == '-') {
                        continue;
                    }
                    if kind.contains('?') && v.contains('/') {
                        let at = format!("{place} ({name})");
                        if let Some((kd, ku)) = kappa(v, &at)? {
                            scales.push((cell, 1.0));
                            shape_opt_asym.insert((name.to_string(), cell), (kd, ku));
                        }
                        continue;
                    }
                    let scale = number(v, &place)?;
                    if scale != 0.0 {
                        scales.push((cell, scale));
                    }
                }
                shape_systs.push(ShapeSyst { name: name.into(), kind: kind.into(), scales });
            }
            "flatParam" => {
                if !flat_params.iter().any(|f| f == name) {
                    flat_params.push(name.into());
                }
            }
            "constr" => {
                if words.len() < 4 || words.len() > 5 {
                    return Err(DatacardError(format!(
                        "{place}: constr takes '<name> constr <formula> [<args>] <delta>'"
                    )));
                }
                let formula = words[2].to_string();
                let (args, delta_tok) = if words.len() == 5 {
                    let raw_args = words[3].trim_matches(|c| c == '{' || c == '}');
                    let args: Vec<String> = raw_args
                        .split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .collect();
                    (args, words[4])
                } else {
                    (extract_formula_args(&formula), words[3])
                };
                let delta = parse_constr_delta(delta_tok, &place)?;
                constrs.push(Constr {
                    name: name.into(),
                    formula,
                    args,
                    delta,
                });
            }
            "discrete" => {
                if words.len() != 2 {
                    return Err(DatacardError(format!(
                        "{place}: discrete takes '<name> discrete'"
                    )));
                }
                if !discretes.iter().any(|d| d.name == name) {
                    discretes.push(Discrete { name: name.into() });
                }
            }
            "edit" => {
                let edit = crate::cards::nuisance_edit::parse_edit_words(&words, &place)?;
                nuisance_edits.push(edit);
            }
            "extArg" => {
                let Some(v) = words.get(2) else {
                    return Err(DatacardError(format!("{place}: extArg needs a value")));
                };
                if v.contains(".root:") {
                    return Err(DatacardError(format!("{place}: extArg from a workspace is not supported yet")));
                }
                // after the value: nothing (floating, without a range), [min,max], or [const] (held where it is), as
                // `ModelTools.doExtArgs` reads the line
                let bad = |r: &str| DatacardError(format!("{place}: extArg range should be [min,max] or [const], got {r}"));
                if words.len() > 4 {
                    return Err(bad(&words[3..].join(" ")));
                }
                let mut constant = false;
                let range = match words.get(3).map(|r| (*r, r.trim_matches(['[', ']']))) {
                    None => None,
                    Some((r, _)) if !r.contains('[') => return Err(bad(r)),
                    Some((_, "")) => None,
                    Some((_, "const")) => {
                        constant = true;
                        None
                    }
                    Some((r, inner)) => Some(ends(inner).ok_or_else(|| bad(r))?),
                };
                // a second line of a name replaces the first, as in Combine's table of them
                let entry = (name.to_string(), number(v, &place)?, range);
                constants.retain(|c| c != name);
                if constant {
                    constants.push(name.into());
                }
                match ext_args.iter_mut().find(|e| e.0 == name) {
                    Some(old) => *old = entry,
                    None => ext_args.push(entry),
                }
            }
            _ if matches!(name, "imax" | "jmax" | "kmax" | "shapes" | "bin" | "process" | "rate" | "observation" | "Observation") => {
                return Err(DatacardError(format!(
                    "{place}: a {name} line after the rate line, where Combine reads it as a systematic and stops"
                )))
            }
            _ => {
                return Err(DatacardError(format!(
                    "{place}: '{kind}' ({name}) is not supported yet"
                )))
            }
        }
    }
    if let (Some(e), true) = (early, cell_rates.is_some()) {
        return Err(DatacardError(e));
    }

    let (Some(bins), Some(observation)) = (bins, observation) else {
        return Err(DatacardError(format!("{path}: no bin/observation lines")));
    };
    let (Some(cell_bins), Some(cell_procs), Some(cell_ids), Some(cell_rates)) =
        (cell_bins, cell_procs, cell_ids, cell_rates)
    else {
        return Err(DatacardError(format!(
            "{path}: incomplete bin/process/process/rate block"
        )));
    };
    if !(cell_bins.len() == cell_procs.len()
        && cell_procs.len() == cell_ids.len()
        && cell_ids.len() == cell_rates.len())
    {
        return Err(DatacardError(format!(
            "{path}: bin/process/rate lines have different lengths"
        )));
    }
    let cells: Vec<(String, String)> = cell_bins
        .into_iter()
        .zip(cell_procs.iter().cloned())
        .collect();
    if cells.iter().collect::<HashSet<_>>().len() != cells.len() {
        return Err(DatacardError(format!(
            "{path}: a (bin, process) pair appears twice"
        )));
    }
    for (b, _) in &cells {
        if !bins.contains(b) {
            return Err(DatacardError(format!(
                "{path}: bin {b} of the rate block has no observation"
            )));
        }
    }
    let signals = cell_procs
        .iter()
        .zip(&cell_ids)
        .filter(|(_, &i)| i <= 0)
        .map(|(p, _)| p.clone())
        .collect();
    // the line that makes each rateParam: the first of its name, going through the pairs in the order they were named
    let mut made: HashMap<&str, &RateParamLine> = HashMap::new();
    for line in &rp_lines {
        if made.get(line.name.as_str()).is_none_or(|first| line.pair < first.pair) {
            made.insert(&line.name, line);
        }
    }
    for rp in &mut rate_params {
        if let Some(line) = made.get(rp.name.as_str()) {
            (rp.initial, rp.bounds) = (line.value, line.range);
            // Combine stops at a parameter it is to make outside its range. One that a param or an extArg line
            // makes is made before these lines are read, and they are not looked at.
            let made_before = params.iter().any(|p| p.name == rp.name) || ext_args.iter().any(|(n, ..)| *n == rp.name);
            if let (Some((lo, hi)), false) = (line.range, made_before) {
                if line.value < lo || line.value > hi {
                    return Err(DatacardError(format!(
                        "{path}:{}: rateParam {} starts at {}, outside its range [{lo},{hi}]",
                        line.line, rp.name, line.value
                    )));
                }
            }
        }
    }
    let edits_applied = nuisance_edits.is_empty();
    Ok(Datacard {
        path: path.to_string(),
        bins,
        observation,
        cells,
        rates: cell_rates,
        signals,
        shapes,
        lognormals,
        rate_params,
        params,
        auto_mc_stats: auto,
        gammas,
        shape_systs,
        formulas,
        ext_args,
        constants,
        groups,
        systematics,
        first_kinds,
        constrs,
        discretes,
        nuisance_edits,
        frozen_nuisances: Vec::new(),
        shape_rename_map: HashMap::new(),
        param_rename_map: HashMap::new(),
        flipped_shapes: HashSet::new(),
        shape_opt_asym,
        process_ids: cell_ids,
        flat_params,
        nofloat,
        edits_applied,
    })
}

#[cfg(test)]
mod tests {
    use super::matches;

    #[test]
    fn wildcards_as_fnmatchcase() {
        assert!(matches("*", "anything") && matches("*", ""));
        assert!(matches("top_Run2*", "top_Run2") && matches("top_Run2*", "top_Run2_x"));
        assert!(!matches("top_Run2*", "xtop_Run2"));
        assert!(
            matches("*_FAKES_HFElec", "diboson_Run2_FAKES_HFElec")
                && !matches("*_FAKES_HFElec", "diboson_Run2_FAKES_HFElecX")
        );
        assert!(matches("a?c", "abc") && !matches("a?c", "ac"));
        assert!(
            matches("[ab]x", "bx")
                && !matches("[ab]x", "cx")
                && matches("[!ab]x", "cx")
                && matches("[a-c]x", "cx")
        );
        assert!(matches("Bin", "Bin") && !matches("bin", "Bin"));
        assert!(matches("[x", "[x"));
    }
}
