//! Read a Combine datacard (text).
//!
//! Follows Combine's own reader (HiggsAnalysis/CombinedLimit `python/DatacardParser.py`, v10.3.1) for the parts
//! it supports, and stops with a clear message on anything it does not: silently ignoring a line would change the
//! model.
//!
//! Supported: `imax` / `jmax` / `kmax`, `shapes`, `bin` + `observation`, `bin` / `process` / `process` / `rate`,
//! `lnN` (symmetric `1.1` and asymmetric `0.9/1.1`), `rateParam` (a number, optional `[min,max]`), `param`,
//! `lnU`, `gmN`, `shape` / `shapeN` / `shapeU` / `shape*` / `shape?`, rateParam formulas, `extArg`, `flatParam`,
//! `autoMCStats`, `group`.
//! Not yet: `gmM`, `trG`, `unif`, `dFD`, `constr`, `nuisance edit`, `discrete`, parametric shapes: these stop the read.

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
    /// Bins whose total MC events (sum^2 / err^2) are at most this get per-process parameters (not supported yet).
    pub threshold: f64,
    /// Whether signal processes count in the bin's MC error.
    pub include_signal: bool,
    /// Combine's histogram mode (read, not used).
    pub hist_mode: i64,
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
    pub ext_args: Vec<(String, f64, Option<(f64, f64)>)>,
    /// Group name and its members, in the order first defined.
    pub groups: Vec<(String, Vec<String>)>,
    /// The names of the systematic lines (`lnN`, `lnU`, `shape*`, `gmN`, `param`), each once, in the order of the card:
    /// the order of Combine's nuisance parameters.
    pub systematics: Vec<String>,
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
        format!(
            "{}\n  {} bins, {} processes ({} signal), {} (bin, process) cells\n  {} lnN nuisances ({} entries), {} rateParams, {} param constraints, autoMCStats: {}",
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

/// Shell-style wildcard match of the whole `name`, case-sensitive (Python's `fnmatch.fnmatchcase`): `*` any run,
/// `?` one character, `[abc]`, `[a-z]`, `[!abc]` one character of (or not of) a set.
pub fn matches(pattern: &str, name: &str) -> bool {
    if !pattern.contains(['*', '?', '[']) {
        return pattern == name;
    }
    let p: Vec<char> = pattern.chars().collect();
    let n: Vec<char> = name.chars().collect();
    match_from(&p, &n)
}

fn match_from(p: &[char], n: &[char]) -> bool {
    match p.first() {
        None => n.is_empty(),
        Some('*') => (0..=n.len()).any(|skip| match_from(&p[1..], &n[skip..])),
        Some('?') => !n.is_empty() && match_from(&p[1..], &n[1..]),
        Some('[') => match (n.first(), set_end(p)) {
            (Some(&c), Some(end)) => in_set(&p[1..end], c) && match_from(&p[end + 1..], &n[1..]),
            // An unclosed `[` is a literal character, as in fnmatch.
            (Some(&c), None) => c == '[' && match_from(&p[1..], &n[1..]),
            (None, _) => false,
        },
        Some(&c) => n.first() == Some(&c) && match_from(&p[1..], &n[1..]),
    }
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
    text.parse::<f64>()
        .map_err(|_| DatacardError(format!("{place}: expected a number, got '{text}'")))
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

/// Read the datacard at `path`.
pub fn read(path: &str) -> Result<Datacard, DatacardError> {
    let text = std::fs::read_to_string(path).map_err(|e| DatacardError(format!("{path}: {e}")))?;
    parse(path, &text)
}

/// A `rateParam` line with a number, for one of the (bin, process) pairs it names.
struct RateParamLine {
    /// The pair's place in the order the card first names the pairs.
    pair: usize,
    name: String,
    value: f64,
    range: Option<(f64, f64)>,
}

/// Whether a line before the rate line reads as a systematic or a directive of the card, from its second word and
/// what follows it. Free text there (a title, `Combination of ...`) does not.
fn misplaced(words: &[&str]) -> bool {
    let number = |k: usize| words.get(k).is_some_and(|w| w.parse::<f64>().is_ok());
    match words[1] {
        "lnN" | "lnU" | "gmN" | "gmM" | "trG" | "unif" | "dFD" | "dFD2" | "shape" | "shapeN" | "shapeN2" | "shapeU" | "shape?" => words.len() > 2,
        "param" | "autoMCStats" => number(2),
        "rateParam" => words.len() > 4,
        "group" => words.get(2) == Some(&"="),
        "extArg" | "flatParam" | "constr" | "discrete" => true,
        _ => false,
    }
}

/// Read a datacard from its text; `path` is where it came from (for messages, and the base of relative shapes
/// files).
pub fn parse(path: &str, text: &str) -> Result<Datacard, DatacardError> {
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
    let mut ext_args: Vec<(String, f64, Option<(f64, f64)>)> = Vec::new();
    let mut systematics: Vec<String> = Vec::new();
    // Combine's table of the rateParam lines: the (bin, process) pairs in the order each is first named, and every
    // line with a number, once for each pair it names
    let mut rp_pairs: HashMap<(String, String), usize> = HashMap::new();
    let mut rp_lines: Vec<RateParamLine> = Vec::new();

    for (index, raw) in text.lines().enumerate() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with("---") {
            continue;
        }
        let place = format!("{path}:{}", index + 1);
        let words: Vec<&str> = line.split_whitespace().collect();
        let key = words[0];

        if matches!(key, "imax" | "jmax" | "kmax") {
            continue;
        }
        if key == "shapes" {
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
        if key == "bin" && cell_bins.is_none() && observation.is_none() && bins.is_none() {
            bins = Some(words[1..].iter().map(|s| s.to_string()).collect());
            continue;
        }
        if key == "observation" || key == "Observation" {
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
            cell_rates = Some(
                words[1..]
                    .iter()
                    .map(|v| number(v, &place))
                    .collect::<Result<_, _>>()?,
            );
            continue;
        }

        // Before the rate line Combine reads only its keywords and skips any other line: `combineCards.py` writes one
        // ("Combination of ..."). A line that reads as a systematic there is refused: Combine would leave it out
        // without a word.
        if cell_rates.is_none() {
            if words.len() > 1 && misplaced(&words) {
                return Err(DatacardError(format!(
                    "{place}: {} {} comes before the rate line, where Combine skips it",
                    words[0], words[1]
                )));
            }
            continue;
        }

        // systematics and directives: "<name> <type> ..."
        if words.len() < 2 {
            return Err(DatacardError(format!("{place}: cannot read '{line}'")));
        }
        let (name, kind) = (words[0], words[1]);
        if matches!(kind, "lnN" | "lnU" | "param" | "gmN") || kind.starts_with("shape") {
            if !systematics.iter().any(|s| s == name) {
                systematics.push(name.into());
            }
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
                if words.len() < 5 {
                    return Err(DatacardError(format!(
                        "{place}: rateParam needs bin, process and an initial value"
                    )));
                }
                if words[4].contains(".root:") {
                    return Err(DatacardError(format!(
                        "{place}: rateParams from a workspace are not supported yet"
                    )));
                }
                // the pairs the line names, as Combine goes through them: every process, and for each every bin
                let wild = |s: &str| s.contains(['*', '?', '[']);
                let named: Vec<(String, String)> = if wild(words[2]) || wild(words[3]) {
                    let mut seen = HashSet::new();
                    let processes = cell_procs.iter().flatten().filter(|p| seen.insert(p.as_str()));
                    processes
                        .filter(|p| matches(words[3], p))
                        .flat_map(|p| bins.iter().flatten().filter(|b| matches(words[2], b)).map(move |b| (b.clone(), p.clone())))
                        .collect()
                } else {
                    vec![(words[2].to_string(), words[3].to_string())]
                };
                let mut pairs = Vec::with_capacity(named.len());
                for pair in named {
                    let next = rp_pairs.len();
                    pairs.push(*rp_pairs.entry(pair).or_insert(next));
                }
                if words[4].parse::<f64>().is_err() {
                    let args: Vec<String> = words
                        .get(5)
                        .map(|a| a.split(',').map(String::from).collect())
                        .unwrap_or_default();
                    let target = (words[2].to_string(), words[3].to_string());
                    if let Some(f) = formulas.iter_mut().find(|f| f.name == name) {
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
                    Some(range) => {
                        let Some((lo, hi)) = range.trim_matches(['[', ']']).split_once(',') else {
                            return Err(DatacardError(format!(
                                "{place}: rateParam range should be [min,max], got {}",
                                words[5]
                            )));
                        };
                        Some((number(lo, &place)?, number(hi, &place)?))
                    }
                    None => None,
                };
                rp_lines.extend(pairs.into_iter().map(|pair| RateParamLine { pair, name: name.to_string(), value, range }));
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
                    Some(r) => {
                        let inner = r.strip_prefix('[').and_then(|r| r.strip_suffix(']')).and_then(|r| r.split_once(','));
                        let Some((lo, hi)) = inner else {
                            return Err(DatacardError(format!("{place}: param range should be [min,max], got {r}")));
                        };
                        Some((number(lo, &place)?, number(hi, &place)?))
                    }
                    None => None,
                };
                if let Some((lo, hi)) = sigma.split_once('/') {
                    params.push(Param {
                        name: name.into(),
                        mean,
                        sigma_down: number(lo, &place)?.abs(),
                        sigma_up: number(hi, &place)?.abs(),
                        range,
                    });
                } else {
                    let s = number(sigma, &place)?;
                    params.push(Param {
                        name: name.into(),
                        mean,
                        sigma_down: s,
                        sigma_up: s,
                        range,
                    });
                }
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
                let members = if words.len() > 2 && words[2] == "=" {
                    &words[3..]
                } else {
                    &words[2..]
                };
                let members: Vec<String> = members.iter().map(|s| s.to_string()).collect();
                match groups.iter_mut().find(|(g, _)| g == name) {
                    Some(group) => group.1 = members,
                    None => groups.push((name.into(), members)),
                }
            }
            "gmN" => {
                let (Some(rates), Some(n)) = (&cell_rates, words.get(2)) else {
                    return Err(DatacardError(format!("{place}: gmN needs N, after the rate line")));
                };
                let n = number(n, &place)?;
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
                        // as Combine (ModelTools.py): the rate must agree with alpha x N
                        if (alpha * n - rates[cell]).abs() > (0.05 * rates[cell].max(1.0)).max(alpha) {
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
                    let scale = number(v, &place)?;
                    if scale != 0.0 {
                        scales.push((cell, scale));
                    }
                }
                shape_systs.push(ShapeSyst { name: name.into(), kind: kind.into(), scales });
            }
            "flatParam" => {} // floating and unconstrained, as every rateParam and extArg already is
            "extArg" => {
                let Some(v) = words.get(2) else {
                    return Err(DatacardError(format!("{place}: extArg needs a value")));
                };
                if v.contains(".root:") {
                    return Err(DatacardError(format!("{place}: extArg from a workspace is not supported yet")));
                }
                let range = match words.get(3) {
                    Some(r) if r.contains(',') => {
                        let (lo, hi) = r.trim_matches(['[', ']']).split_once(',').unwrap();
                        Some((number(lo, &place)?, number(hi, &place)?))
                    }
                    _ => None,
                };
                ext_args.push((name.into(), number(v, &place)?, range));
            }
            _ => {
                return Err(DatacardError(format!(
                    "{place}: '{kind}' ({name}) is not supported yet"
                )))
            }
        }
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
        }
    }
    let cell_set: HashSet<(&str, &str)> = cells.iter().map(|(b, p)| (b.as_str(), p.as_str())).collect();
    for rp in rate_params.iter().map(|r| (&r.name, &r.targets)).chain(formulas.iter().map(|f| (&f.name, &f.targets))) {
        for (bpat, ppat) in rp.1 {
            let wild = |s: &str| s.contains(['*', '?', '[']);
            let found = if wild(bpat) || wild(ppat) {
                cells.iter().any(|(b, p)| matches(bpat, b) && matches(ppat, p))
            } else {
                cell_set.contains(&(bpat.as_str(), ppat.as_str()))
            };
            if !found {
                return Err(DatacardError(format!(
                    "{path}: rateParam {} ({bpat}, {ppat}) matches no cell",
                    rp.0
                )));
            }
        }
    }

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
        groups,
        systematics,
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
