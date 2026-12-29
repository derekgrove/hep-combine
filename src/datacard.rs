//! Read a Combine datacard (text).
//!
//! Follows Combine's own reader (HiggsAnalysis/CombinedLimit `python/DatacardParser.py`, v10.3.1) for the parts
//! it supports, and stops with a clear message on anything it does not: silently ignoring a line would change the
//! model.
//!
//! Supported: `imax` / `jmax` / `kmax`, `shapes`, `bin` + `observation`, `bin` / `process` / `process` / `rate`,
//! `lnN` (symmetric `1.1` and asymmetric `0.9/1.1`), `rateParam` (a number, optional `[min,max]`), `param`,
//! `lnU`, `gmN`, `gmM`, `trG`, `unif`, `dFD`, `dFD2`, `shape` / `shapeN` / `shapeU` / `shape*` / `shape?`,
//! rateParam formulas, `extArg`, `flatParam`, `autoMCStats`, `group`, `constr`, `discrete`, `nuisance edit`.
//! Not yet: parametric shapes: these stop the read.

mod parse;

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::error::{EngineError, EngineResult};

/// A datacard that cannot be read, with the file and line it stopped at.
#[derive(Debug, Clone, PartialEq)]
pub struct DatacardError(pub String);

impl fmt::Display for DatacardError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DatacardError {}

impl From<EngineError> for DatacardError {
    fn from(e: EngineError) -> Self {
        DatacardError(e.to_string())
    }
}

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
        self.range.unwrap_or((
            self.mean - 4.0 * self.sigma_down,
            self.mean + 4.0 * self.sigma_up,
        ))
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

/// Kind and hyperparameters of an exotic systematic line (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) (`PDF-09`).
#[derive(Debug, Clone, PartialEq)]
pub enum ExoticSystKind {
    /// Multiplicative Gamma prior (`<name> gmM <delta_0> ...`) with relative uncertainty `delta > 0`.
    GammaMult { delta: f64 },
    /// Standard Gaussian prior truncated to `[lo, hi]` (`<name> trG <v_0> ...`), linear scaling `1 + v*theta`.
    TruncatedGauss { lo: f64, hi: f64 },
    /// Uniform prior on `[lo, hi]` (`<name> unif <lo> <hi> <v_0> ...`), linear scaling `1 + v*theta`.
    Uniform { lo: f64, hi: f64 },
    /// Combine two-sided double-Fermi–Dirac window on `[-1, 1]` (`<name> dFD <k> <v_0> ...`), width `1/k`.
    FermiDirac { steepness_k: f64 },
    /// Two-sided double-Fermi–Dirac window on `[-1, 1]` (`<name> dFD2 <k> <v_0> ...`), width `1/k`.
    DoubleFermiDirac { steepness_k: f64 },
}

/// One parsed exotic systematic stored on a [`Datacard`] (`PDF-09`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExoticSyst {
    pub name: String,
    pub kind: ExoticSystKind,
}

fn encode_exotic_kind(kind: &ExoticSystKind) -> String {
    match *kind {
        ExoticSystKind::GammaMult { delta } => format!("gmM:{delta:.17e}"),
        ExoticSystKind::TruncatedGauss { lo, hi } => format!("trG:{lo:.17e},{hi:.17e}"),
        ExoticSystKind::Uniform { lo, hi } => format!("unif:{lo:.17e},{hi:.17e}"),
        ExoticSystKind::FermiDirac { steepness_k } => format!("dFD:{steepness_k:.17e}"),
        ExoticSystKind::DoubleFermiDirac { steepness_k } => format!("dFD2:{steepness_k:.17e}"),
    }
}

/// Decode an exotic systematic kind entry from [`Datacard::first_kinds`], if it encodes one.
pub fn parse_exotic_kind(raw: &str) -> Option<ExoticSystKind> {
    let (tag, payload) = raw.split_once(':')?;
    let values = payload.split(',').map(|v| v.parse().ok());
    let values: Vec<f64> = values.collect::<Option<_>>()?;
    if !values.iter().all(|v| v.is_finite()) {
        return None;
    }
    match (tag, &values[..]) {
        ("gmM", &[delta]) if delta > 0.0 => Some(ExoticSystKind::GammaMult { delta }),
        ("trG", &[lo, hi]) if hi > lo => Some(ExoticSystKind::TruncatedGauss { lo, hi }),
        ("unif", &[lo, hi]) if hi > lo => Some(ExoticSystKind::Uniform { lo, hi }),
        ("dFD", &[steepness_k]) if steepness_k > 0.0 => {
            Some(ExoticSystKind::FermiDirac { steepness_k })
        }
        ("dFD2", &[steepness_k]) if steepness_k > 0.0 => {
            Some(ExoticSystKind::DoubleFermiDirac { steepness_k })
        }
        _ => None,
    }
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
#[derive(Debug, Clone, Default, PartialEq)]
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
    /// Return all parsed exotic systematic lines (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) in card order (`PDF-09`).
    pub fn exotic_systematics(&self) -> Vec<ExoticSyst> {
        self.systematics
            .iter()
            .zip(&self.first_kinds)
            .filter_map(|(name, raw_kind)| {
                parse_exotic_kind(raw_kind).map(|kind| ExoticSyst {
                    name: name.clone(),
                    kind,
                })
            })
            .collect()
    }

    /// Base systematic kind string without any internal hyperparameter suffix (e.g. `"gmM"` from `"gmM:..."`).
    pub fn systematic_base_kind(raw: &str) -> &str {
        raw.split(':').next().unwrap_or(raw)
    }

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

/// Options controlling datacard parsing and Combine-parity validation checks (`CARD-03`, `CARD-09`, `CARD-10`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseOptions {
    /// Apply `nuisance edit` directives in file order as they are encountered (`true` for
    /// [`parse()`], `false` for [`parse_raw`] / `combineCards.py`).
    pub apply_edits: bool,
    /// Allow cards with no signal process (`process_id <= 0`), matching Combine's `--X-allow-no-signal`.
    pub allow_no_signal: bool,
    /// Allow bins with zero total background rate, matching Combine's `--X-allow-no-background`.
    pub allow_no_background: bool,
    /// Validate non-`*` `imax`, `jmax`, and `kmax` header counts against the parsed card.
    pub check_counts: bool,
    /// Prune systematic lines whose only non-dash entries sit on zero-rate processes (matching
    /// Combine `DatacardParser.py:669-696` / v10.6.0 PR #1238). Set to `false` in [`parse_raw`].
    pub prune_zero_rate_systematics: bool,
}

impl Default for ParseOptions {
    fn default() -> Self {
        Self {
            apply_edits: true,
            allow_no_signal: false,
            allow_no_background: false,
            check_counts: true,
            prune_zero_rate_systematics: true,
        }
    }
}

impl ParseOptions {
    /// Options used by [`parse_raw`] / `combine-cards` (matching `combineCards.py:96-97`):
    /// defers `nuisance edit` lines, allows signal-only or background-only component cards,
    /// retains zero-rate systematics for explicit combination/pruning, and still checks header counts.
    pub fn raw() -> Self {
        Self {
            apply_edits: false,
            allow_no_signal: true,
            allow_no_background: true,
            check_counts: true,
            prune_zero_rate_systematics: false,
        }
    }
}

/// Read the datacard at `path` (applying all `nuisance edit` directives in file order with strict Combine checks),
/// returning a typed [`EngineError`] (`Io`, `Parse`, or `Unsupported`) directly (`ARCH-04`).
pub fn read_typed(path: &str) -> EngineResult<Datacard> {
    read_with_options_typed(path, ParseOptions::default())
}

fn read_with_options_typed(path: &str, opts: ParseOptions) -> EngineResult<Datacard> {
    let text = std::fs::read_to_string(path).map_err(|e| EngineError::io_with_path(path, e))?;
    parse::parse(path, &text, opts)
}

/// Read the datacard at `path` (applying all `nuisance edit` directives in file order with strict Combine checks).
pub fn read(path: &str) -> Result<Datacard, DatacardError> {
    Ok(read_typed(path)?)
}

/// Read the datacard at `path` without applying `nuisance edit` directives (used by `combine_cards`,
/// matching Combine's `combineCards.py` `evaluateEdits = False`).
pub fn read_raw(path: &str) -> Result<Datacard, DatacardError> {
    read_with_options(path, ParseOptions::raw())
}

/// Read the datacard at `path` using explicit [`ParseOptions`].
pub fn read_with_options(path: &str, opts: ParseOptions) -> Result<Datacard, DatacardError> {
    Ok(read_with_options_typed(path, opts)?)
}

/// Parse a datacard from text with strict Combine checks, returning a typed [`EngineError`]
/// (`Parse` for syntax/semantic defects, `Unsupported` for unsupported directives/PDFs) directly (`ARCH-04`).
pub fn parse_typed(path: &str, text: &str) -> EngineResult<Datacard> {
    parse::parse(path, text, ParseOptions::default())
}

/// Read a datacard from its text with strict Combine checks, applying all `nuisance edit`
/// directives in file order; `path` is where it came from (for messages and relative shapes files).
pub fn parse(path: &str, text: &str) -> Result<Datacard, DatacardError> {
    parse_with_options(path, text, ParseOptions::default())
}

/// Read a datacard from its text without applying `nuisance edit` directives (records them in
/// `Datacard::nuisance_edits` with `edits_applied = false` when any are present), allowing
/// signal-only or background-only component cards for `combine-cards`.
pub fn parse_raw(path: &str, text: &str) -> Result<Datacard, DatacardError> {
    parse_with_options(path, text, ParseOptions::raw())
}

/// Read a datacard from its text using explicit [`ParseOptions`].
pub fn parse_with_options(
    path: &str,
    text: &str,
    opts: ParseOptions,
) -> Result<Datacard, DatacardError> {
    Ok(parse::parse(path, text, opts)?)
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
