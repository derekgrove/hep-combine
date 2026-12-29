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
    match tag {
        "gmM" => {
            let delta = payload.parse::<f64>().ok()?;
            (delta > 0.0 && delta.is_finite()).then_some(ExoticSystKind::GammaMult { delta })
        }
        "trG" => {
            let (lo_s, hi_s) = payload.split_once(',')?;
            let (lo, hi) = (lo_s.parse::<f64>().ok()?, hi_s.parse::<f64>().ok()?);
            (lo.is_finite() && hi.is_finite() && hi > lo)
                .then_some(ExoticSystKind::TruncatedGauss { lo, hi })
        }
        "unif" => {
            let (lo_s, hi_s) = payload.split_once(',')?;
            let (lo, hi) = (lo_s.parse::<f64>().ok()?, hi_s.parse::<f64>().ok()?);
            (lo.is_finite() && hi.is_finite() && hi > lo)
                .then_some(ExoticSystKind::Uniform { lo, hi })
        }
        "dFD" => {
            let k = payload.parse::<f64>().ok()?;
            (k > 0.0 && k.is_finite()).then_some(ExoticSystKind::FermiDirac { steepness_k: k })
        }
        "dFD2" => {
            let k = payload.parse::<f64>().ok()?;
            (k > 0.0 && k.is_finite())
                .then_some(ExoticSystKind::DoubleFermiDirac { steepness_k: k })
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
    /// [`parse`], `false` for [`parse_raw`] / `combineCards.py`).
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

fn is_dash_placeholder(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c == '-')
}

fn number_at(text: &str, path: &str, line: usize) -> EngineResult<f64> {
    // `nan` and `inf` parse, here as in Python, and no card means either: every result would be NaN
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(EngineError::parse_at(
            path,
            Some(line),
            format!("expected a number, got '{text}'"),
        )),
    }
}

fn number_ctx(
    text: &str,
    path: &str,
    line: usize,
    ctx: impl FnOnce() -> String,
) -> EngineResult<f64> {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => Ok(value),
        _ => Err(EngineError::parse_at(
            path,
            Some(line),
            format!("{}: expected a number, got '{text}'", ctx()),
        )),
    }
}

/// The two ends of a range written `min,max`: numbers, or an infinity for an open end, with something between them.
fn ends(inner: &str) -> Option<(f64, f64)> {
    let (lo, hi) = inner.split_once(',')?;
    let (lo, hi) = (
        lo.trim().parse::<f64>().ok()?,
        hi.trim().parse::<f64>().ok()?,
    );
    (lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY).then_some((lo, hi))
}

/// An lnN entry as (kappa_down, kappa_up), or `None` for `-`/`--`... and for an entry of exactly 0 or 1 (no effect).
fn kappa_at(
    text: &str,
    path: &str,
    line: usize,
    ctx: impl Fn() -> String,
) -> EngineResult<Option<(f64, f64)>> {
    if is_dash_placeholder(text) {
        return Ok(None);
    }
    if let Some((lo, hi)) = text.split_once('/') {
        let (lo, hi) = (
            number_ctx(lo, path, line, &ctx)?,
            number_ctx(hi, path, line, &ctx)?,
        );
        if lo <= 0.0 || hi <= 0.0 {
            return Err(EngineError::parse_at(
                path,
                Some(line),
                format!("{}: lnN kappas must be > 0, got {text}", ctx()),
            ));
        }
        return Ok(Some((lo, hi)));
    }
    let k = number_ctx(text, path, line, &ctx)?;
    if k == 0.0 || k == 1.0 {
        return Ok(None); // Combine skips 0 ("-") and 1 (no effect)
    }
    if k < 0.0 {
        return Err(EngineError::parse_at(
            path,
            Some(line),
            format!("{}: lnN kappa must be > 0, got {text}", ctx()),
        ));
    }
    Ok(Some((1.0 / k, k)))
}

/// Read the datacard at `path` (applying all `nuisance edit` directives in file order with strict Combine checks),
/// returning a typed [`EngineError`] (`Io`, `Parse`, or `Unsupported`) directly (`ARCH-04`).
pub fn read_typed(path: &str) -> EngineResult<Datacard> {
    read_with_options_typed(path, ParseOptions::default())
}

/// Read the datacard at `path` without applying `nuisance edit` directives, returning a typed [`EngineError`].
pub fn read_raw_typed(path: &str) -> EngineResult<Datacard> {
    read_with_options_typed(path, ParseOptions::raw())
}

/// Read the datacard at `path` using explicit [`ParseOptions`], returning a typed [`EngineError`].
pub fn read_with_options_typed(path: &str, opts: ParseOptions) -> EngineResult<Datacard> {
    let text = std::fs::read_to_string(path).map_err(|e| EngineError::io_with_path(path, e))?;
    parse_with_options_typed(path, &text, opts)
}

/// Read the datacard at `path` (applying all `nuisance edit` directives in file order with strict Combine checks).
pub fn read(path: &str) -> Result<Datacard, DatacardError> {
    read_typed(path).map_err(|e| DatacardError(e.to_string()))
}

/// Read the datacard at `path` without applying `nuisance edit` directives (used by `combine_cards`,
/// matching Combine's `combineCards.py` `evaluateEdits = False`).
pub fn read_raw(path: &str) -> Result<Datacard, DatacardError> {
    read_raw_typed(path).map_err(|e| DatacardError(e.to_string()))
}

/// Read the datacard at `path` using explicit [`ParseOptions`].
pub fn read_with_options(path: &str, opts: ParseOptions) -> Result<Datacard, DatacardError> {
    read_with_options_typed(path, opts).map_err(|e| DatacardError(e.to_string()))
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
        words.len() > from
            && words[from..]
                .iter()
                .all(|w| is_dash_placeholder(w) || w.split('/').all(|x| x.parse::<f64>().is_ok()))
    };
    match words[1] {
        "lnN" | "lnU" | "gmM" | "trG" => columns(2),
        kind if kind.starts_with("shape") => columns(2),
        "gmN" | "dFD" | "dFD2" => number(2) && columns(3),
        "unif" => number(2) && number(3) && columns(4),
        "param" | "autoMCStats" => number(2),
        "rateParam" => {
            number(4)
                || words
                    .get(4)
                    .is_some_and(|w| w.contains(['@', '(']) || w.contains(".root:"))
        }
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
        } else if c.is_ascii_digit()
            || (c == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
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
fn parse_constr_delta(text: &str, path: &str, line: usize) -> EngineResult<f64> {
    let raw = if let Some((_, rest)) = text.split_once('[') {
        rest.strip_suffix(']').unwrap_or(rest)
    } else {
        text
    };
    let v = number_at(raw, path, line)?;
    if v <= 0.0 {
        return Err(EngineError::parse_at(
            path,
            Some(line),
            format!("constr delta must be > 0, got '{text}'"),
        ));
    }
    Ok(v)
}

/// Parse a datacard from text with strict Combine checks, returning a typed [`EngineError`]
/// (`Parse` vs `Unsupported`) directly (`ARCH-04`).
pub fn parse_typed(path: &str, text: &str) -> EngineResult<Datacard> {
    parse_with_options_typed(path, text, ParseOptions::default())
}

/// Parse a datacard from text without applying `nuisance edit` directives, returning a typed
/// [`EngineError`].
pub fn parse_raw_typed(path: &str, text: &str) -> EngineResult<Datacard> {
    parse_with_options_typed(path, text, ParseOptions::raw())
}

/// Read a datacard from its text with strict Combine checks, applying all `nuisance edit`
/// directives in file order; `path` is where it came from (for messages and relative shapes files).
pub fn parse(path: &str, text: &str) -> Result<Datacard, DatacardError> {
    parse_typed(path, text).map_err(|e| DatacardError(e.to_string()))
}

/// Read a datacard from its text without applying `nuisance edit` directives (records them in
/// `Datacard::nuisance_edits` with `edits_applied = false` when any are present), allowing
/// signal-only or background-only component cards for `combine-cards`.
pub fn parse_raw(path: &str, text: &str) -> Result<Datacard, DatacardError> {
    parse_raw_typed(path, text).map_err(|e| DatacardError(e.to_string()))
}

/// Read a datacard from its text using explicit [`ParseOptions`].
pub fn parse_with_options(
    path: &str,
    text: &str,
    opts: ParseOptions,
) -> Result<Datacard, DatacardError> {
    parse_with_options_typed(path, text, opts).map_err(|e| DatacardError(e.to_string()))
}

/// Read a datacard from its text using explicit [`ParseOptions`], returning a typed [`EngineError`]
/// (`Parse` for syntax/semantic defects, `Unsupported` for unsupported directives/PDFs).
pub fn parse_with_options_typed(
    path: &str,
    text: &str,
    opts: ParseOptions,
) -> EngineResult<Datacard> {
    let mut bins: Option<Vec<String>> = None;
    let mut observation: Option<Vec<f64>> = None;
    let mut shapes = Vec::new();
    let mut seen_shapes: HashMap<(String, String), usize> = HashMap::new();
    let mut cell_bins: Option<Vec<String>> = None;
    let mut cell_procs: Option<Vec<String>> = None;
    let mut cell_ids: Option<Vec<i64>> = None;
    let mut declared_imax: Option<(usize, usize)> = None;
    let mut declared_jmax: Option<(usize, usize)> = None;
    let mut declared_kmax: Option<(usize, usize)> = None;

    // Populated as soon as the `rate` line completes Phase 1 so Phase 2 applies `nuisance edit`
    // directives in file order directly against the nuisances parsed so far (`CARD-05`).
    let mut card: Option<Datacard> = None;
    // Combine's table of the rateParam lines: the (bin, process) pairs in the order each is first named, and every
    // line with a number, once for each pair it names
    let mut rp_pairs: HashMap<(String, String), usize> = HashMap::new();
    let mut rp_lines: Vec<RateParamLine> = Vec::new();
    let mut rp_best_pair: HashMap<String, usize> = HashMap::new();
    // Number of `kmax`-counted systematic lines parsed (lnN/lnU/gmN/gmM/trG/unif/dFD/dFD2/shape*/param/constr)
    let mut kmax_count: usize = 0;
    let mut has_nuisance_edit = false;
    // Exotic systematic lines parsed in Phase 2, tracked for CARD-10 zero-rate pruning
    struct PendingExotic {
        name: String,
        active_cells: Vec<usize>,
        formula_names: Vec<String>,
        is_rate_param: bool,
    }
    let mut pending_exotics: Vec<PendingExotic> = Vec::new();
    // the first line before the rate line that reads as a systematic
    let mut early: Option<(usize, String)> = None;

    for (index, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        // a line of dashes parts the card; Combine skips whatever starts with two
        if line.is_empty() || line.starts_with("--") {
            continue;
        }
        let line_no = index + 1;
        let words: Vec<&str> = line.split_whitespace().collect();
        let key = words[0];

        // After the rate line Combine reads every line as a systematic or a directive, the card's keywords among them
        // (it stops at one: "Unsupported pdf"): none is taken a second time here.
        let header = card.is_none();
        if header {
            if matches!(key, "imax" | "jmax" | "kmax") {
                let Some(val_str) = words.get(1) else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{key} requires an integer or '*'"),
                    ));
                };
                let parsed = if *val_str == "*" {
                    None
                } else {
                    let count = val_str.parse::<usize>().map_err(|_| {
                        EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("{key} must be a non-negative integer or '*', got '{val_str}'"),
                        )
                    })?;
                    Some((line_no, count))
                };
                match key {
                    "imax" => declared_imax = parsed,
                    "jmax" => declared_jmax = parsed,
                    "kmax" => declared_kmax = parsed,
                    _ => {}
                }
                continue;
            }
            if key == "shapes" {
                // a FAKE line (a counting channel in a card of shapes) names no histogram
                if words.len() < 5 && !(words.len() == 4 && words[3] == "FAKE") {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "shapes line needs process, channel, file, histogram",
                    ));
                }
                let skey = (words[1].to_string(), words[2].to_string());
                if let Some(&prev_line) = seen_shapes.get(&skey) {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!(
                            "Duplicate definition of shapes for process '{}' in channel '{}' (first defined on line {prev_line})",
                            skey.0, skey.1
                        ),
                    ));
                }
                seen_shapes.insert(skey, line_no);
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
            if key == "bin" && cell_bins.is_none() && observation.is_none() && bins.is_none() {
                let names: Vec<String> = words[1..].iter().map(|s| s.to_string()).collect();
                if let Some(i) = (1..names.len()).find(|&i| names[..i].contains(&names[i])) {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("channel '{}' appears twice in the bin line", names[i]),
                    ));
                }
                bins = Some(names);
                continue;
            }
            if key == "observation" || key == "Observation" {
                let Some(names) = &bins else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "observation before its bin line",
                    ));
                };
                if words.len() - 1 != names.len() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{} observations for {} bins", words.len() - 1, names.len()),
                    ));
                }
                let mut obs_vals = Vec::with_capacity(names.len());
                for (bname, v) in names.iter().zip(&words[1..]) {
                    let x = number_at(v, path, line_no)?;
                    if x < 0.0 && x != -1.0 {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!(
                                "observation for bin '{bname}' cannot be negative (got {x}; only -1 is allowed as shape-histogram sentinel)"
                            ),
                        ));
                    }
                    obs_vals.push(x);
                }
                observation = Some(obs_vals);
                continue;
            }
            if key == "bin" {
                cell_bins = Some(words[1..].iter().map(|s| s.to_string()).collect());
                continue;
            }
            if key == "process" {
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
            if key == "rate" {
                let rates: Vec<f64> = words[1..]
                    .iter()
                    .map(|v| number_at(v, path, line_no))
                    .collect::<EngineResult<_>>()?;
                if let Some((el, msg)) = early.take() {
                    return Err(EngineError::parse_at(path, Some(el), msg));
                }
                let (Some(b_vec), Some(obs_vec)) = (bins.take(), observation.take()) else {
                    return Err(EngineError::parse_at(
                        path,
                        None,
                        "no bin/observation lines",
                    ));
                };
                let (Some(cb_vec), Some(cp_vec), Some(cid_vec)) =
                    (cell_bins.take(), cell_procs.take(), cell_ids.take())
                else {
                    return Err(EngineError::parse_at(
                        path,
                        None,
                        "incomplete bin/process/process/rate block",
                    ));
                };
                if !(cb_vec.len() == cp_vec.len()
                    && cp_vec.len() == cid_vec.len()
                    && cid_vec.len() == rates.len())
                {
                    return Err(EngineError::parse_at(
                        path,
                        None,
                        "bin/process/rate lines have different lengths",
                    ));
                }
                let cells: Vec<(String, String)> =
                    cb_vec.into_iter().zip(cp_vec.iter().cloned()).collect();
                if cells.iter().collect::<HashSet<_>>().len() != cells.len() {
                    return Err(EngineError::parse_at(
                        path,
                        None,
                        "a (bin, process) pair appears twice",
                    ));
                }
                for (b, _) in &cells {
                    if !b_vec.contains(b) {
                        return Err(EngineError::parse_at(
                            path,
                            None,
                            format!("bin {b} of the rate block has no observation"),
                        ));
                    }
                }
                // CARD-03: signal/background consistency across all bins + non-empty signal set
                let mut proc_is_signal: HashMap<&str, bool> = HashMap::new();
                for (p, &id) in cp_vec.iter().zip(&cid_vec) {
                    let is_sig = id <= 0;
                    if let Some(&prev) = proc_is_signal.get(p.as_str()) {
                        if prev != is_sig {
                            return Err(EngineError::parse_at(
                                path,
                                None,
                                format!(
                                    "process '{p}' is declared as both signal (id <= 0) and background (id > 0) across bins"
                                ),
                            ));
                        }
                    } else {
                        proc_is_signal.insert(p.as_str(), is_sig);
                    }
                }
                let n_unique_procs = proc_is_signal.len();
                let signals: HashSet<String> = proc_is_signal
                    .into_iter()
                    .filter(|&(_, is_sig)| is_sig)
                    .map(|(p, _)| p.to_string())
                    .collect();
                if !opts.allow_no_signal && signals.is_empty() {
                    return Err(EngineError::parse_at(
                        path,
                        None,
                        "datacard has no signal process (process index <= 0)",
                    ));
                }
                // CARD-09: validate imax and jmax when non-'*'
                if opts.check_counts {
                    if let Some((imax_line, imax)) = declared_imax {
                        if b_vec.len() != imax {
                            return Err(EngineError::parse_at(
                                path,
                                Some(imax_line),
                                format!("imax {imax}, but datacard has {} bin(s)", b_vec.len()),
                            ));
                        }
                    }
                    if let Some((jmax_line, jmax)) = declared_jmax {
                        if n_unique_procs != jmax + 1 {
                            return Err(EngineError::parse_at(
                                path,
                                Some(jmax_line),
                                format!(
                                    "jmax {jmax} expects {} process(es), but datacard has {n_unique_procs}",
                                    jmax + 1
                                ),
                            ));
                        }
                    }
                }
                card = Some(Datacard {
                    path: path.to_string(),
                    bins: b_vec,
                    observation: obs_vec,
                    cells,
                    rates,
                    signals,
                    shapes: std::mem::take(&mut shapes),
                    lognormals: Vec::new(),
                    rate_params: Vec::new(),
                    params: Vec::new(),
                    auto_mc_stats: Vec::new(),
                    gammas: Vec::new(),
                    shape_systs: Vec::new(),
                    formulas: Vec::new(),
                    ext_args: Vec::new(),
                    constants: Vec::new(),
                    groups: Vec::new(),
                    systematics: Vec::new(),
                    first_kinds: Vec::new(),
                    constrs: Vec::new(),
                    discretes: Vec::new(),
                    nuisance_edits: Vec::new(),
                    frozen_nuisances: Vec::new(),
                    shape_rename_map: HashMap::new(),
                    param_rename_map: HashMap::new(),
                    flipped_shapes: HashSet::new(),
                    shape_opt_asym: HashMap::new(),
                    process_ids: cid_vec,
                    flat_params: Vec::new(),
                    nofloat: HashSet::new(),
                    edits_applied: opts.apply_edits,
                });
                continue;
            }

            // Before the rate line Combine reads only its keywords and skips any other line: `combineCards.py` writes one
            // ("Combination of ..."). A line that reads as a systematic there is refused once the card is read (Combine
            // would leave it out without a word), if the card has a rate line: without one, that is what is wrong.
            if words.len() > 1 && early.is_none() && misplaced(&words) {
                early = Some((
                    line_no,
                    format!(
                        "{} {} comes before the rate line, where Combine skips it",
                        words[0], words[1]
                    ),
                ));
            }
            continue;
        }

        let Some(card) = card.as_mut() else {
            return Err(EngineError::internal(format!(
                "{path}:{line_no}: parser state missing initialized card"
            )));
        };

        // systematics and directives: "<name> <type> ..."; a line of one word is none, and Combine skips it
        if words.len() < 2 {
            continue;
        }
        let (raw_name, kind) = (words[0], words[1]);
        let name = if let Some(base) = raw_name.strip_suffix("[nofloat]") {
            card.nofloat.insert(base.to_string());
            base
        } else {
            raw_name
        };
        if (matches!(kind, "lnN" | "lnU" | "param" | "gmN") || kind.starts_with("shape"))
            && !card.systematics.iter().any(|s| s == name)
        {
            card.systematics.push(name.into());
            card.first_kinds.push(kind.into());
        }
        match kind {
            "lnN" | "lnU" => {
                kmax_count += 1;
                let values = &words[2..];
                if values.len() != card.rates.len() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{name} has {} entries for {} cells", values.len(), card.rates.len()),
                    ));
                }
                let mut ln = LogNormal {
                    name: name.into(),
                    effects: Vec::new(),
                    flat: kind == "lnU",
                };
                for (cell, value) in values.iter().enumerate().take(card.cells.len()) {
                    let cell_ref = &card.cells[cell];
                    if let Some((kappa_down, kappa_up)) = kappa_at(value, path, line_no, || {
                        format!("({name}, {}, {})", cell_ref.0, cell_ref.1)
                    })? {
                        ln.effects.push(Effect {
                            cell,
                            kappa_down,
                            kappa_up,
                        });
                    }
                }
                card.lognormals.push(ln);
            }
            "rateParam" => {
                if words.len() < 5 || words.len() > 6 {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "rateParam takes a bin, a process and a value with an optional [min,max], or a formula and its arguments",
                    ));
                }
                if words[4].contains(".root:") {
                    return Err(EngineError::unsupported(
                        "workspace rateParam",
                        format!("{path}:{line_no}: rateParams from a workspace are not supported yet"),
                    ));
                }
                // The pairs the line names. With a `*` in the bin or in the process Combine goes through every process
                // and for each every bin, and takes those that match the two as patterns; without one the two are
                // names as they stand.
                let named: Vec<(String, String)> = if words[2].contains('*') || words[3].contains('*') {
                    let mut seen = HashSet::new();
                    let processes = card.cells.iter().map(|(_, p)| p).filter(|p| seen.insert(p.as_str()));
                    processes
                        .filter(|p| matches(words[3], p))
                        .flat_map(|p| {
                            card.bins
                                .iter()
                                .filter(|b| matches(words[2], b))
                                .map(move |b| (b.clone(), p.clone()))
                        })
                        .collect()
                } else {
                    // a bin of the card and a process of the card, though not every bin has every process: of the
                    // lines `combineCards.py` writes for a `*`, those for a bin without the process scale nothing
                    if !card.bins.iter().any(|b| b == words[2])
                        || !card.cells.iter().any(|(_, p)| p == words[3])
                    {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!(
                                "rateParam {name}: no such channel/process '{}/{}'",
                                words[2], words[3]
                            ),
                        ));
                    }
                    vec![(words[2].to_string(), words[3].to_string())]
                };
                if named.is_empty() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!(
                            "rateParam {name} with process '{}' bin '{}' doesn't match anything",
                            words[3], words[2]
                        ),
                    ));
                }
                let mut pairs = Vec::with_capacity(named.len());
                for pair in named {
                    let next = rp_pairs.len();
                    pairs.push(*rp_pairs.entry(pair).or_insert(next));
                }
                if words[4].parse::<f64>().is_err() {
                    // A formula comes with its arguments. The value of a line of five words, and of a line that ends
                    // in a range, is a number to Combine, which stops where it is none (`addRateParam`)
                    if words.get(5).is_none_or(|w| w.starts_with('[') && w.ends_with(']')) {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!(
                                "rateParam {name}: {} is not a number, and a formula needs its arguments after it",
                                words[4]
                            ),
                        ));
                    }
                    let args: Vec<String> = words
                        .get(5)
                        .map(|a| a.split(',').map(String::from).collect())
                        .unwrap_or_default();
                    let target = (words[2].to_string(), words[3].to_string());
                    if let Some(f) = card.formulas.iter_mut().find(|f| f.name == name) {
                        // Combine makes the first formula of a name and takes the other lines for it
                        if f.text != words[4] || f.args != args {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!(
                                    "rateParam {name} is the formula {} of {} on another line, and {} of {} here",
                                    f.text,
                                    f.args.join(","),
                                    words[4],
                                    args.join(",")
                                ),
                            ));
                        }
                        f.targets.push(target);
                        continue;
                    }
                    let expr = crate::formula::parse(words[4])
                        .and_then(|e| e.check().map(|_| e))
                        .and_then(|e| e.check_args(args.len()).map(|_| e))
                        .map_err(|e| EngineError::parse_at(path, Some(line_no), e))?;
                    card.formulas.push(RateFormula {
                        name: name.into(),
                        targets: vec![target],
                        text: words[4].into(),
                        expr,
                        args,
                    });
                    continue;
                }
                let value = number_at(words[4], path, line_no)?;
                // CARD-12: require explicit `[min,max]` brackets on numeric rateParam range
                let range = match words.get(5) {
                    Some(range) => Some(
                        range
                            .strip_prefix('[')
                            .and_then(|r| r.strip_suffix(']'))
                            .and_then(ends)
                            .ok_or_else(|| {
                                EngineError::parse_at(
                                    path,
                                    Some(line_no),
                                    format!("rateParam range should be [min,max], got {range}"),
                                )
                            })?,
                    ),
                    None => None,
                };
                let min_pair = pairs.iter().copied().min().unwrap_or(usize::MAX);
                rp_lines.extend(pairs.into_iter().map(|pair| RateParamLine {
                    pair,
                    line: line_no,
                    name: name.to_string(),
                    value,
                    range,
                }));
                let at = match card.rate_params.iter().position(|rp| rp.name == name) {
                    Some(at) => at,
                    None => {
                        card.rate_params.push(RateParam {
                            name: name.into(),
                            targets: Vec::new(),
                            initial: value,
                            bounds: range,
                        });
                        card.rate_params.len() - 1
                    }
                };
                if rp_best_pair
                    .get(name)
                    .is_none_or(|&prev| min_pair < prev)
                {
                    rp_best_pair.insert(name.to_string(), min_pair);
                    card.rate_params[at].initial = value;
                    card.rate_params[at].bounds = range;
                }
                card.rate_params[at]
                    .targets
                    .push((words[2].into(), words[3].into()));
            }
            "param" => {
                kmax_count += 1;
                let (Some(mean), Some(sigma)) = (words.get(2), words.get(3)) else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "param needs a mean and a sigma",
                    ));
                };
                let mean = number_at(mean, path, line_no)?;
                let range = match words.get(4) {
                    Some(r) => Some(
                        r.strip_prefix('[')
                            .and_then(|r| r.strip_suffix(']'))
                            .and_then(ends)
                            .ok_or_else(|| {
                                EngineError::parse_at(
                                    path,
                                    Some(line_no),
                                    format!("param range should be [min,max], got {r}"),
                                )
                            })?,
                    ),
                    None => None,
                };
                // CARD-12: asymmetric param sigma requires `-down/+up` sign prefixes (`ModelTools.py:641-642`)
                let (sigma_down, sigma_up) = match sigma.split_once('/') {
                    Some((lo, hi)) => {
                        let (Some(lo_mag), Some(hi_mag)) =
                            (lo.strip_prefix('-'), hi.strip_prefix('+'))
                        else {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!(
                                    "asymmetric param {name} sigma must use -down/+up sign prefixes, got '{sigma}'"
                                ),
                            ));
                        };
                        (number_at(lo_mag, path, line_no)?, number_at(hi_mag, path, line_no)?)
                    }
                    None => (number_at(sigma, path, line_no)?, number_at(sigma, path, line_no)?),
                };
                // a width of 0 or below gives a range that holds nothing (RooFit says so, and Combine goes on)
                if sigma_down <= 0.0 || sigma_up <= 0.0 {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("param {name} needs a sigma above 0, got {sigma}"),
                    ));
                }
                // Accept `r param` with arbitrary (including negative) lower bounds (`REV-PHYS-07.7c`).
                let param = Param {
                    name: name.into(),
                    mean,
                    sigma_down,
                    sigma_up,
                    range,
                };
                card.params.push(param);
            }
            "autoMCStats" => {
                let integer = |text: &str| {
                    text.parse::<i64>().map_err(|_| {
                        EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("expected an integer, got '{text}'"),
                        )
                    })
                };
                let Some(threshold) = words.get(2) else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "autoMCStats needs a threshold",
                    ));
                };
                // as Combine reads the line (DatacardParser.py): at most five words, and a channel of the card
                // unless the name is a pattern
                if words.len() > 5 {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!(
                            "autoMCStats takes a threshold, include-signal and hist-mode, got {}",
                            words[2..].join(" ")
                        ),
                    ));
                }
                if !name.contains('*')
                    && !card
                        .bins
                        .iter()
                        .chain(card.cells.iter().map(|(b, _)| b))
                        .any(|b| b == name)
                {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("autoMCStats: no such channel '{name}'"),
                    ));
                }
                card.auto_mc_stats.push(AutoMcStats {
                    channel: name.into(),
                    threshold: number_at(threshold, path, line_no)?,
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
                match (words.get(2), card.groups.iter_mut().find(|(g, _)| g == name)) {
                    (Some(&"="), None) => card.groups.push((name.into(), members.collect())),
                    (Some(&"+="), Some(group)) => {
                        for member in members {
                            if !group.1.contains(&member) {
                                group.1.push(member);
                            }
                        }
                    }
                    (Some(&"="), Some(_)) => {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("group {name} is defined twice"),
                        ))
                    }
                    (Some(&"+="), None) => {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("group {name} is added to before it is defined"),
                        ))
                    }
                    _ => {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("group {name} needs = or += before its members"),
                        ))
                    }
                }
            }
            "gmN" => {
                kmax_count += 1;
                let Some(n) = words.get(2) else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "gmN needs N, after the rate line",
                    ));
                };
                // Combine reads the count with Python's int(): 2.0 is none, and nothing is observed a negative
                // number of times
                let n = match n.parse::<i64>() {
                    Ok(n) if n >= 0 => n as f64,
                    _ => {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("gmN {name}: N is a whole number, 0 or more, got {n}"),
                        ))
                    }
                };
                let values = &words[3..];
                if values.len() != card.rates.len() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{name} has {} entries for {} cells", values.len(), card.rates.len()),
                    ));
                }
                let mut alphas = Vec::new();
                for (cell, v) in values.iter().enumerate() {
                    if is_dash_placeholder(v) {
                        continue;
                    }
                    let alpha = number_at(v, path, line_no)?;
                    if alpha != 0.0 {
                        // as Combine (ModelTools.py): the rate must agree with alpha x N.
                        // When `rates[cell] < 0.0` (the `-1` shape-integral sentinel), defer the
                        // normalization cross-check until `shapes::expand` resolves the template
                        // integral (`REV-PHYS-03`, matching Combine `ShapeTools.py:564-566`).
                        if card.rates[cell] >= 0.0
                            && (alpha * n - card.rates[cell]).abs()
                                > (0.05 * card.rates[cell].max(1.0)).max(alpha)
                        {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!(
                                    "{name}: alpha x N = {} but the rate is {}",
                                    alpha * n,
                                    card.rates[cell]
                                ),
                            ));
                        }
                        alphas.push((cell, alpha));
                    }
                }
                card.gammas.push(Gamma {
                    name: name.into(),
                    n,
                    alphas,
                });
            }
            "gmM" => {
                kmax_count += 1;
                if card.systematics.iter().any(|s| s == name) {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("gmM {name}: duplicate systematic name"),
                    ));
                }
                let values = &words[2..];
                if values.len() != card.rates.len() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{name} has {} entries for {} cells", values.len(), card.rates.len()),
                    ));
                }
                let mut entries: Vec<(usize, f64)> = Vec::new();
                for (cell, v) in values.iter().enumerate() {
                    if is_dash_placeholder(v) {
                        continue;
                    }
                    let delta = number_at(v, path, line_no)?;
                    if delta < 0.0 {
                        return Err(EngineError::parse_at(
                            path,
                            Some(line_no),
                            format!("gmM {name}: relative uncertainty must be >= 0, got {delta}"),
                        ));
                    }
                    if delta > 0.0 {
                        entries.push((cell, delta));
                    }
                }
                let Some(&(_, delta_ref)) = entries.first() else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("gmM {name}: requires at least one positive relative uncertainty entry"),
                    ));
                };
                let mut direct_targets = Vec::new();
                let mut extra_slopes: Vec<(usize, f64)> = Vec::new();
                for &(cell, d) in &entries {
                    if (d - delta_ref).abs() <= 1e-12 * delta_ref.max(1.0) {
                        direct_targets.push(card.cells[cell].clone());
                    } else {
                        extra_slopes.push((cell, d / delta_ref));
                    }
                }
                card.rate_params.push(RateParam {
                    name: name.into(),
                    targets: direct_targets,
                    initial: 1.0,
                    bounds: Some((1e-12, f64::INFINITY)),
                });
                let mut formula_names = Vec::new();
                for (idx, (cell, ratio)) in extra_slopes.into_iter().enumerate() {
                    let fname = format!("__exotic_gmM_{name}_{idx}");
                    let text = format!("1.0 + ({ratio:.17e}) * (@0 - 1.0)");
                    let expr = crate::formula::parse(&text)
                        .and_then(|e| e.check().map(|_| e))
                        .map_err(|e| EngineError::parse_at(path, Some(line_no), e))?;
                    card.formulas.push(RateFormula {
                        name: fname.clone(),
                        targets: vec![card.cells[cell].clone()],
                        text,
                        expr,
                        args: vec![name.into()],
                    });
                    formula_names.push(fname);
                }
                card.systematics.push(name.into());
                card.first_kinds
                    .push(encode_exotic_kind(&ExoticSystKind::GammaMult { delta: delta_ref }));
                pending_exotics.push(PendingExotic {
                    name: name.into(),
                    active_cells: entries.iter().map(|&(c, _)| c).collect(),
                    formula_names,
                    is_rate_param: true,
                });
            }
            "trG" | "unif" | "dFD" | "dFD2" => {
                kmax_count += 1;
                if card.systematics.iter().any(|s| s == name) {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{kind} {name}: duplicate systematic name"),
                    ));
                }
                let (col_start, base_bounds, dfd_k) = match kind {
                    "trG" => (2usize, (-7.0_f64, 7.0_f64), None),
                    "unif" => {
                        let (Some(lo_s), Some(hi_s)) = (words.get(2), words.get(3)) else {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!("unif {name}: requires <lo> <hi> followed by cell entries"),
                            ));
                        };
                        let lo = number_at(lo_s, path, line_no)?;
                        let hi = number_at(hi_s, path, line_no)?;
                        if hi <= lo || !lo.is_finite() || !hi.is_finite() {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!("unif {name}: require lo < hi, got [{lo}, {hi}]"),
                            ));
                        }
                        (4usize, (lo, hi), None)
                    }
                    "dFD" | "dFD2" => {
                        let Some(k_s) = words.get(2) else {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!("{kind} {name}: requires steepness k followed by cell entries"),
                            ));
                        };
                        let k = number_at(k_s, path, line_no)?;
                        if k <= 0.0 || !k.is_finite() {
                            return Err(EngineError::parse_at(
                                path,
                                Some(line_no),
                                format!("{kind} {name}: steepness k must be > 0, got {k}"),
                            ));
                        }
                        (3usize, (f64::NEG_INFINITY, f64::INFINITY), Some(k))
                    }
                    _ => unreachable!(),
                };
                let values = &words[col_start..];
                if values.len() != card.rates.len() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{name} has {} entries for {} cells", values.len(), card.rates.len()),
                    ));
                }
                let (mut lo, mut hi) = base_bounds;
                let mut slopes: Vec<(usize, f64)> = Vec::new();
                for (cell, v) in values.iter().enumerate() {
                    if is_dash_placeholder(v) {
                        continue;
                    }
                    let slope = number_at(v, path, line_no)?;
                    if slope != 0.0 {
                        if slope > 0.0 {
                            lo = lo.max(-1.0 / slope);
                        } else {
                            hi = hi.min(-1.0 / slope);
                        }
                        slopes.push((cell, slope));
                    }
                }
                if hi <= lo || lo.is_nan() || hi.is_nan() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!(
                            "{kind} {name}: non-negativity clipping produced empty range [{lo}, {hi}]"
                        ),
                    ));
                }
                let (initial, bounds, ex_kind) = match kind {
                    "trG" => (
                        0.0_f64.clamp(lo, hi),
                        Some((lo, hi)),
                        ExoticSystKind::TruncatedGauss { lo, hi },
                    ),
                    "unif" => (
                        0.5 * (lo + hi),
                        Some((lo, hi)),
                        ExoticSystKind::Uniform { lo, hi },
                    ),
                    "dFD" => (
                        0.0_f64.clamp(lo, hi),
                        (lo.is_finite() || hi.is_finite()).then_some((lo, hi)),
                        ExoticSystKind::FermiDirac {
                            steepness_k: dfd_k.unwrap_or(1.0),
                        },
                    ),
                    "dFD2" => (
                        0.0_f64.clamp(lo, hi),
                        (lo.is_finite() || hi.is_finite()).then_some((lo, hi)),
                        ExoticSystKind::DoubleFermiDirac {
                            steepness_k: dfd_k.unwrap_or(1.0),
                        },
                    ),
                    _ => unreachable!(),
                };
                card.ext_args.push((name.into(), initial, bounds));
                // Group cells sharing the same slope `v` into one linear RateFormula `1 + v * @0`.
                let mut grouped: Vec<(f64, Vec<(String, String)>)> = Vec::new();
                for &(cell, slope) in &slopes {
                    if let Some((_, targets)) = grouped
                        .iter_mut()
                        .find(|(s, _)| (*s - slope).abs() <= 1e-15 * slope.abs().max(1.0))
                    {
                        targets.push(card.cells[cell].clone());
                    } else {
                        grouped.push((slope, vec![card.cells[cell].clone()]));
                    }
                }
                let mut formula_names = Vec::with_capacity(grouped.len());
                for (gidx, (slope, targets)) in grouped.into_iter().enumerate() {
                    let fname = format!("__exotic_{kind}_{name}_{gidx}");
                    let text = format!("1.0 + ({slope:.17e}) * @0");
                    let expr = crate::formula::parse(&text)
                        .and_then(|e| e.check().map(|_| e))
                        .map_err(|e| EngineError::parse_at(path, Some(line_no), e))?;
                    card.formulas.push(RateFormula {
                        name: fname.clone(),
                        targets,
                        text,
                        expr,
                        args: vec![name.into()],
                    });
                    formula_names.push(fname);
                }
                card.systematics.push(name.into());
                card.first_kinds.push(encode_exotic_kind(&ex_kind));
                pending_exotics.push(PendingExotic {
                    name: name.into(),
                    active_cells: slopes.iter().map(|&(c, _)| c).collect(),
                    formula_names,
                    is_rate_param: false,
                });
            }
            k if k.starts_with("shape") => {
                kmax_count += 1;
                let values = &words[2..];
                if values.len() != card.rates.len() {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("{name} has {} entries for {} cells", values.len(), card.rates.len()),
                    ));
                }
                let mut scales = Vec::new();
                for (cell, v) in values.iter().enumerate() {
                    if is_dash_placeholder(v) {
                        continue;
                    }
                    if kind.contains('?') && v.contains('/') {
                        if let Some((kd, ku)) = kappa_at(v, path, line_no, || format!("({name})"))? {
                            scales.push((cell, 1.0));
                            card.shape_opt_asym.insert((name.to_string(), cell), (kd, ku));
                        }
                        continue;
                    }
                    let scale = number_at(v, path, line_no)?;
                    if scale != 0.0 {
                        scales.push((cell, scale));
                    }
                }
                card.shape_systs.push(ShapeSyst {
                    name: name.into(),
                    kind: kind.into(),
                    scales,
                });
            }
            "flatParam" => {
                if !card.flat_params.iter().any(|f| f == name) {
                    card.flat_params.push(name.into());
                }
            }
            "constr" => {
                kmax_count += 1;
                if words.len() < 4 || words.len() > 5 {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "constr takes '<name> constr <formula> [<args>] <delta>'",
                    ));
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
                let delta = parse_constr_delta(delta_tok, path, line_no)?;
                card.constrs.push(Constr {
                    name: name.into(),
                    formula,
                    args,
                    delta,
                });
            }
            "discrete" => {
                if words.len() != 2 {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "discrete takes '<name> discrete'",
                    ));
                }
                if !card.discretes.iter().any(|d| d.name == name) {
                    card.discretes.push(Discrete { name: name.into() });
                }
            }
            "edit" => {
                let place = format!("{path}:{line_no}");
                // Combine disables the kmax check whenever any `nuisance edit` is present (`DatacardParser.py:566-567`).
                has_nuisance_edit = true;
                let edit = crate::cards::nuisance_edit::parse_edit_words(&words, &place)
                    .map_err(|e| EngineError::parse_at(path, Some(line_no), e.0))?;
                card.nuisance_edits.push(edit.clone());
                // CARD-05: apply edits in file order against nuisances defined so far!
                if opts.apply_edits {
                    crate::cards::nuisance_edit::apply_edit(card, &edit)
                        .map_err(|e| EngineError::parse_at(path, Some(line_no), e.0))?;
                }
            }
            "extArg" => {
                let Some(v) = words.get(2) else {
                    return Err(EngineError::parse_at(
                        path,
                        Some(line_no),
                        "extArg needs a value",
                    ));
                };
                if v.contains(".root:") {
                    return Err(EngineError::unsupported(
                        "workspace extArg",
                        format!("{path}:{line_no}: extArg from a workspace is not supported yet"),
                    ));
                }
                // after the value: nothing (floating, without a range), [min,max], or [const] (held where it is), as
                // `ModelTools.doExtArgs` reads the line
                let bad = |r: &str| {
                    EngineError::parse_at(
                        path,
                        Some(line_no),
                        format!("extArg range should be [min,max] or [const], got {r}"),
                    )
                };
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
                let entry = (name.to_string(), number_at(v, path, line_no)?, range);
                card.constants.retain(|c| c != name);
                if constant {
                    card.constants.push(name.into());
                }
                match card.ext_args.iter_mut().find(|e| e.0 == name) {
                    Some(old) => *old = entry,
                    None => card.ext_args.push(entry),
                }
            }
            _ if matches!(
                name,
                "imax" | "jmax" | "kmax" | "shapes" | "bin" | "process" | "rate" | "observation" | "Observation"
            ) =>
            {
                return Err(EngineError::parse_at(
                    path,
                    Some(line_no),
                    format!("a {name} line after the rate line, where Combine reads it as a systematic and stops"),
                ))
            }
            _ => {
                return Err(EngineError::unsupported(
                    kind,
                    format!("{path}:{line_no}: '{kind}' ({name}) is not supported yet"),
                ))
            }
        }
    }

    let Some(mut card) = card else {
        if bins.is_none() || observation.is_none() {
            return Err(EngineError::parse_at(
                path,
                None,
                "no bin/observation lines",
            ));
        }
        return Err(EngineError::parse_at(
            path,
            None,
            "incomplete bin/process/process/rate block",
        ));
    };

    // Validate the line that makes each numeric rateParam: the first of its name, going through the pairs
    // in the order they were named.
    let mut made: HashMap<&str, &RateParamLine> = HashMap::new();
    for line in &rp_lines {
        if made
            .get(line.name.as_str())
            .is_none_or(|first| line.pair < first.pair)
        {
            made.insert(&line.name, line);
        }
    }
    for (rp_name, line) in &made {
        // Combine stops at a parameter it is to make outside its range. One that a param or an extArg line
        // makes is made before these lines are read, and they are not looked at.
        let made_before = card.params.iter().any(|p| p.name == *rp_name)
            || card.ext_args.iter().any(|(n, ..)| n == *rp_name);
        if let (Some((lo, hi)), false) = (line.range, made_before) {
            if line.value < lo || line.value > hi {
                return Err(EngineError::parse_at(
                    path,
                    Some(line.line),
                    format!(
                        "rateParam {} starts at {}, outside its range [{lo},{hi}]",
                        rp_name, line.value
                    ),
                ));
            }
        }
    }

    // Cells with non-zero gmN alpha (e.g. `gmN 0` with alpha > 0) count as active (Combine bumps
    // their rate to 1e-6 internally for empty-channel and zero-rate systematic checks).
    let mut gamma_bumped = vec![false; card.cells.len()];
    for g in &card.gammas {
        for &(cell, alpha) in &g.alphas {
            if cell < gamma_bumped.len() && alpha != 0.0 {
                gamma_bumped[cell] = true;
            }
        }
    }

    // CARD-10: reject bins with zero total background unless `allow_no_background` is set.
    if !opts.allow_no_background {
        for b in &card.bins {
            let has_bkg = card.cells.iter().enumerate().any(|(i, (cb, proc_name))| {
                cb == b
                    && !card.signals.contains(proc_name)
                    && (card.rates[i] != 0.0 || gamma_bumped[i])
            });
            if !has_bkg {
                return Err(EngineError::parse_at(
                    path,
                    None,
                    format!("Bin {b} has no background processes contributing to it"),
                ));
            }
        }
    }

    // CARD-10: prune systematic lines whose only non-dash entries sit on rate-0 processes
    // (matching Combine `DatacardParser.py:669-696` and v10.6.0 PR #1238).
    let mut pruned_kmax: usize = 0;
    if opts.prune_zero_rate_systematics {
        let cell_active: Vec<bool> = card
            .rates
            .iter()
            .enumerate()
            .map(|(i, &r)| r != 0.0 || gamma_bumped[i])
            .collect();

        let mut pruned_names: Vec<String> = Vec::new();

        let mut kept_ln = Vec::with_capacity(card.lognormals.len());
        for mut ln in card.lognormals.drain(..) {
            let had_effects = !ln.effects.is_empty();
            ln.effects
                .retain(|e| cell_active.get(e.cell).copied().unwrap_or(false));
            if had_effects && ln.effects.is_empty() {
                pruned_names.push(ln.name);
                pruned_kmax += 1;
            } else {
                kept_ln.push(ln);
            }
        }
        card.lognormals = kept_ln;

        let mut kept_sh = Vec::with_capacity(card.shape_systs.len());
        for mut ss in card.shape_systs.drain(..) {
            let had_scales = !ss.scales.is_empty();
            let sname = ss.name.clone();
            ss.scales.retain(|&(c, _)| {
                let active = cell_active.get(c).copied().unwrap_or(false);
                if !active {
                    card.shape_opt_asym.remove(&(sname.clone(), c));
                }
                active
            });
            if had_scales && ss.scales.is_empty() {
                pruned_names.push(ss.name);
                pruned_kmax += 1;
            } else {
                kept_sh.push(ss);
            }
        }
        card.shape_systs = kept_sh;

        for pe in pending_exotics {
            let had_cells = !pe.active_cells.is_empty();
            let any_active = pe
                .active_cells
                .iter()
                .any(|&c| cell_active.get(c).copied().unwrap_or(false));
            if had_cells && !any_active {
                if pe.is_rate_param {
                    card.rate_params.retain(|rp| rp.name != pe.name);
                } else {
                    card.ext_args.retain(|(n, ..)| n != &pe.name);
                }
                card.formulas
                    .retain(|f| !pe.formula_names.iter().any(|fnm| fnm == &f.name));
                pruned_names.push(pe.name);
                pruned_kmax += 1;
            }
        }

        for pname in pruned_names {
            let still_used = card.lognormals.iter().any(|l| l.name == pname)
                || card.shape_systs.iter().any(|s| s.name == pname)
                || card.gammas.iter().any(|g| g.name == pname)
                || card.params.iter().any(|p| p.name == pname);
            if !still_used {
                if let Some(pos) = card.systematics.iter().position(|s| s == &pname) {
                    card.systematics.remove(pos);
                    if pos < card.first_kinds.len() {
                        card.first_kinds.remove(pos);
                    }
                }
                for (_, members) in &mut card.groups {
                    members.retain(|m| m != &pname);
                }
                card.nofloat.remove(&pname);
            }
        }
    }

    // CARD-09: validate `kmax` when non-'*' and no `nuisance edit` line is present
    // (`DatacardParser.py:566-567, 694, 702-705`: decrement declared kmax for each pruned zero-rate syst).
    if opts.check_counts && !has_nuisance_edit {
        if let Some((kmax_line, declared_k)) = declared_kmax {
            let surviving = kmax_count.saturating_sub(pruned_kmax);
            let expected = declared_k.checked_sub(pruned_kmax);
            if expected != Some(surviving) {
                return Err(EngineError::parse_at(
                    path,
                    Some(kmax_line),
                    format!("kmax {declared_k}, but datacard has {kmax_count} systematic line(s)"),
                ));
            }
        }
    }

    card.edits_applied = opts.apply_edits || card.nuisance_edits.is_empty();
    Ok(card)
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
