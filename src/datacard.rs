//! Read a Combine datacard (text).
//!
//! Follows Combine's own reader (HiggsAnalysis/CombinedLimit `python/DatacardParser.py`, v10.3.1) for the parts
//! it supports, and stops with a clear message on anything it does not: silently ignoring a line would change the
//! model.
//!
//! Supported: `imax` / `jmax` / `kmax`, `shapes`, `bin` + `observation`, `bin` / `process` / `process` / `rate`,
//! `lnN` (symmetric `1.1` and asymmetric `0.9/1.1`), `rateParam` (a number, optional `[min,max]`), `param`,
//! `autoMCStats`, `group`.
//! Not yet: `gmN`, `lnU`, shape systematics, `extArg`, `nuisance edit`, rateParam formulas, `discrete`, ...

use std::collections::HashSet;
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
    /// The initial value of the first line that names it.
    pub initial: f64,
    /// `[min,max]`, from the last line that gives one.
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
    /// Group name and its members, in the order first defined.
    pub groups: Vec<(String, Vec<String>)>,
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
            if words.len() < 5 {
                return Err(DatacardError(format!(
                    "{place}: shapes line needs process, channel, file, histogram"
                )));
            }
            shapes.push(ShapesLine {
                process: words[1].into(),
                channel: words[2].into(),
                file: words[3].into(),
                histogram: words[4].into(),
                systematic: words.get(5).map(|s| s.to_string()),
            });
            continue;
        }
        // The first `bin` line names the channels; the second (after observation) names each cell's bin.
        if key == "bin" && cell_bins.is_none() && observation.is_none() && bins.is_none() {
            bins = Some(words[1..].iter().map(|s| s.to_string()).collect());
            continue;
        }
        if key == "observation" {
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

        // systematics and directives: "<name> <type> ..."
        if words.len() < 2 {
            return Err(DatacardError(format!("{place}: cannot read '{line}'")));
        }
        let (name, kind) = (words[0], words[1]);
        match kind {
            "lnN" => {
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
                if words[4].contains(['@', '(', ')']) {
                    return Err(DatacardError(format!(
                        "{place}: rateParam formulas are not supported yet"
                    )));
                }
                let at = match rate_params.iter().position(|rp| rp.name == name) {
                    Some(at) => at,
                    None => {
                        rate_params.push(RateParam {
                            name: name.into(),
                            targets: Vec::new(),
                            initial: number(words[4], &place)?,
                            bounds: None,
                        });
                        rate_params.len() - 1
                    }
                };
                rate_params[at]
                    .targets
                    .push((words[2].into(), words[3].into()));
                if let Some(range) = words.get(5) {
                    let range = range.trim_matches(['[', ']']);
                    let Some((lo, hi)) = range.split_once(',') else {
                        return Err(DatacardError(format!(
                            "{place}: rateParam range should be [min,max], got {}",
                            words[5]
                        )));
                    };
                    rate_params[at].bounds = Some((number(lo, &place)?, number(hi, &place)?));
                }
            }
            "param" => {
                let (Some(mean), Some(sigma)) = (words.get(2), words.get(3)) else {
                    return Err(DatacardError(format!(
                        "{place}: param needs a mean and a sigma"
                    )));
                };
                let mean = number(mean, &place)?;
                if let Some((lo, hi)) = sigma.split_once('/') {
                    params.push(Param {
                        name: name.into(),
                        mean,
                        sigma_down: number(lo, &place)?.abs(),
                        sigma_up: number(hi, &place)?.abs(),
                    });
                } else {
                    let s = number(sigma, &place)?;
                    params.push(Param {
                        name: name.into(),
                        mean,
                        sigma_down: s,
                        sigma_up: s,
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
    for rp in &rate_params {
        for (bpat, ppat) in &rp.targets {
            if !cells
                .iter()
                .any(|(b, p)| matches(bpat, b) && matches(ppat, p))
            {
                return Err(DatacardError(format!(
                    "{path}: rateParam {} ({bpat}, {ppat}) matches no cell",
                    rp.name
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
        groups,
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
