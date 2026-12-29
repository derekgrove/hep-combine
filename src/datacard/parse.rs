//! The reader of a card's text: the lines up to the rate line, then the systematics and directives.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::{
    encode_exotic_kind, matches, AutoMcStats, Constr, Datacard, Discrete, Effect, ExoticSystKind,
    Gamma, LogNormal, Param, ParseOptions, RateFormula, RateParam, ShapeSyst, ShapesLine,
};
use crate::cards::nuisance_edit;
use crate::error::{EngineError, EngineResult};
use crate::formula::{self, Expr};
use crate::physics_model::replace_names;

type Range = (f64, f64);

/// Read a datacard from its text; `path` is where it came from.
pub(super) fn parse(path: &str, text: &str, opts: ParseOptions) -> EngineResult<Datacard> {
    let mut lines = text.lines().enumerate().filter_map(|(index, line)| {
        let text = line.split('#').next().unwrap_or_default().trim();
        // a line of dashes parts the card; Combine skips whatever starts with two
        let has_words = !text.is_empty() && !text.starts_with("--");
        has_words.then(|| Line {
            path,
            number: index + 1,
            words: text.split_whitespace().collect(),
        })
    });
    let mut header = Header::default();
    let rate_line = loop {
        let Some(line) = lines.next() else {
            let has_observation = header.bins.is_some() && header.observation.is_some();
            let missing = if has_observation {
                NO_RATES
            } else {
                NO_OBSERVATION
            };
            return Err(EngineError::parse_at(path, None, missing));
        };
        if line.words[0] == "rate" {
            break line;
        }
        header.read(&line)?;
    };
    let kmax = header.kmax;
    let mut body = Body {
        card: header.finish(&rate_line, opts)?,
        opts,
        pairs: HashMap::new(),
        makers: BTreeMap::new(),
        exotics: Vec::new(),
        n_systematics: 0,
    };
    for line in lines {
        body.read(&line)?;
    }
    body.finish(kmax)
}

/// A line of a card, without its comment.
struct Line<'a> {
    path: &'a str,
    /// From 1.
    number: usize,
    /// At least one.
    words: Vec<&'a str>,
}

impl<'a> Line<'a> {
    fn error(&self, message: impl Into<String>) -> EngineError {
        EngineError::parse_at(self.path, Some(self.number), message)
    }

    fn unsupported(&self, feature: &str, message: String) -> EngineError {
        let (path, number) = (self.path, self.number);
        EngineError::unsupported(feature, format!("{path}:{number}: {message}"))
    }

    fn word(&self, k: usize) -> Option<&'a str> {
        self.words.get(k).copied()
    }

    /// The words from the `k`-th on.
    fn owned_words(&self, k: usize) -> Vec<String> {
        let words = self.words.iter().skip(k);
        words.map(|w| w.to_string()).collect()
    }

    fn value(&self, text: &str) -> EngineResult<f64> {
        finite(text).ok_or_else(|| self.error(format!("expected a number, got '{text}'")))
    }

    fn integer(&self, text: &str) -> EngineResult<i64> {
        let value = text.parse();
        value.map_err(|_| self.error(format!("expected an integer, got '{text}'")))
    }

    /// The count of an `imax`, `jmax` or `kmax` line with the line's number, `None` for `*`.
    fn count(&self) -> EngineResult<Option<(usize, usize)>> {
        let key = self.words[0];
        let Some(text) = self.word(1) else {
            return Err(self.error(format!("{key} requires an integer or '*'")));
        };
        if text == "*" {
            return Ok(None);
        }
        let count = text.parse().map_err(|_| {
            self.error(format!(
                "{key} must be a non-negative integer or '*', got '{text}'"
            ))
        })?;
        Ok(Some((self.number, count)))
    }

    /// The `[min,max]` that the `k`-th word gives a parameter, if there is one.
    fn range(&self, k: usize) -> EngineResult<Option<Range>> {
        let Some(text) = self.word(k) else {
            return Ok(None);
        };
        let inner = text.strip_prefix('[').and_then(|r| r.strip_suffix(']'));
        match inner.and_then(ends) {
            Some(range) => Ok(Some(range)),
            None => Err(self.error(format!(
                "{} range should be [min,max], got {text}",
                self.words[1]
            ))),
        }
    }

    /// The columns of a systematic from the `k`-th word on, one for each cell of `card`: (cell, text) of those that
    /// are no dash.
    fn columns(
        &self,
        k: usize,
        name: &str,
        card: &Datacard,
    ) -> EngineResult<impl Iterator<Item = (usize, &'a str)> + use<'a, '_>> {
        let columns = &self.words[k..];
        if columns.len() != card.rates.len() {
            return Err(self.error(format!(
                "{name} has {} entries for {} cells",
                columns.len(),
                card.rates.len()
            )));
        }
        let columns = columns.iter().copied().enumerate();
        Ok(columns.filter(|(_, text)| !is_dash_placeholder(text)))
    }

    /// An lnN entry as (kappa_down, kappa_up), or `None` for an entry of exactly 0 or 1 (no effect); `place` is what
    /// messages call the entry.
    fn kappas(&self, text: &str, place: impl Fn() -> String) -> EngineResult<Option<Range>> {
        let value = |text: &str| {
            finite(text)
                .ok_or_else(|| self.error(format!("{}: expected a number, got '{text}'", place())))
        };
        if let Some((down, up)) = text.split_once('/') {
            let (down, up) = (value(down)?, value(up)?);
            if down <= 0.0 || up <= 0.0 {
                let place = place();
                return Err(self.error(format!("{place}: lnN kappas must be > 0, got {text}")));
            }
            return Ok(Some((down, up)));
        }
        let kappa = value(text)?;
        if kappa < 0.0 {
            let place = place();
            return Err(self.error(format!("{place}: lnN kappa must be > 0, got {text}")));
        }
        // Combine skips 0 ("-") and 1 (no effect)
        let has_effect = kappa != 0.0 && kappa != 1.0;
        Ok(has_effect.then_some((1.0 / kappa, kappa)))
    }

    fn compile(&self, text: &str, n_args: usize) -> EngineResult<Expr> {
        let checked = |expr: Expr| {
            expr.check()?;
            expr.check_args(n_args)?;
            Ok(expr)
        };
        let expr = formula::parse(text).and_then(checked);
        expr.map_err(|e| self.error(e))
    }
}

fn is_dash_placeholder(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| c == '-')
}

/// `nan` and `inf` parse, here as in Python, and no card means either: every result would be NaN.
fn finite(text: &str) -> Option<f64> {
    text.parse().ok().filter(|x: &f64| x.is_finite())
}

/// The two ends of a range written `min,max`: numbers, or an infinity for an open end, with something between them.
fn ends(inner: &str) -> Option<Range> {
    let (lo, hi) = inner.split_once(',')?;
    let (lo, hi) = (lo.trim().parse().ok()?, hi.trim().parse().ok()?);
    (lo <= hi && lo < f64::INFINITY && hi > f64::NEG_INFINITY).then_some((lo, hi))
}

/// Whether a line before the rate line reads as a systematic or a directive of the card: its second word is a type
/// and what follows has that type's form (columns of numbers and dashes after `lnN` or `shape`, a mean after `param`,
/// a value or a formula after a rateParam's bin and process). Free text does not: a title, `Combination of ...`,
/// `Signal shape study`.
fn is_misplaced(words: &[&str]) -> bool {
    let is_number = |text: &str| text.parse::<f64>().is_ok();
    let number = |k: usize| words.get(k).is_some_and(|w| is_number(w));
    // the columns of a systematic: numbers, two with a slash, dashes
    let is_column = |w: &&str| is_dash_placeholder(w) || w.split('/').all(is_number);
    let columns = |from: usize| words.len() > from && words[from..].iter().all(is_column);
    let holds = |k: usize, marks: &[&str]| {
        let word = words.get(k);
        word.is_some_and(|w| marks.iter().any(|mark| w.contains(mark)))
    };
    let Some(&kind) = words.get(1) else {
        return false;
    };
    match kind {
        "lnN" | "lnU" | "gmM" | "trG" => columns(2),
        kind if kind.starts_with("shape") => columns(2),
        "gmN" | "dFD" | "dFD2" => number(2) && columns(3),
        "unif" => number(2) && number(3) && columns(4),
        "param" | "autoMCStats" => number(2),
        "rateParam" => number(4) || holds(4, &["@", "(", ".root:"]),
        "group" => matches!(words.get(2), Some(&"=") | Some(&"+=")),
        "extArg" => number(2) || holds(2, &[".root:"]),
        "flatParam" | "discrete" => words.len() == 2,
        "constr" => words.len() > 2,
        "edit" => words.len() >= 3,
        _ => false,
    }
}

/// The names of the parameters in a `constr` formula, for a line that does not list them.
fn names_in_formula(formula: &str) -> EngineResult<Vec<String>> {
    let mut names: Vec<String> = Vec::new();
    replace_names(formula, |name| {
        if !name.contains(':') && !names.iter().any(|n| n == name) {
            names.push(name.to_string());
        }
        Ok(None)
    })
    .map_err(EngineError::internal)?;
    Ok(names)
}

/// What the lines before the rate line say.
#[derive(Default)]
struct Header {
    bins: Option<Vec<String>>,
    observation: Option<Vec<f64>>,
    shapes: Vec<ShapesLine>,
    /// The number of the line for each (process, channel).
    shapes_lines: HashMap<(String, String), usize>,
    cell_bins: Option<Vec<String>>,
    cell_processes: Option<Vec<String>>,
    cell_ids: Option<Vec<i64>>,
    /// The declared counts, with the numbers of their lines.
    imax: Option<(usize, usize)>,
    jmax: Option<(usize, usize)>,
    kmax: Option<(usize, usize)>,
    /// About the first line that reads as a systematic.
    misplaced: Option<EngineError>,
}

impl Header {
    fn read(&mut self, line: &Line) -> EngineResult<()> {
        match line.words[0] {
            "imax" => self.imax = line.count()?,
            "jmax" => self.jmax = line.count()?,
            "kmax" => self.kmax = line.count()?,
            "shapes" => self.read_shapes(line)?,
            // The first `bin` line names the channels; the second (after observation) names each cell's bin.
            "bin" if self.bins.is_none() => {
                let names = line.owned_words(1);
                let mut seen = HashSet::new();
                if let Some(twice) = names.iter().find(|name| !seen.insert(*name)) {
                    let error = format!("channel '{twice}' appears twice in the bin line");
                    return Err(line.error(error));
                }
                self.bins = Some(names);
            }
            "bin" => self.cell_bins = Some(line.owned_words(1)),
            "observation" | "Observation" => self.read_observation(line)?,
            // Two process lines: one of indices (all integers), one of names.
            "process" => {
                let ids = line.words[1..].iter().map(|w| w.parse::<i64>());
                match ids.collect::<Result<_, _>>() {
                    Ok(ids) => self.cell_ids = Some(ids),
                    Err(_) => self.cell_processes = Some(line.owned_words(1)),
                }
            }
            // Before the rate line Combine reads only its keywords and skips any other line: `combineCards.py` writes one
            // ("Combination of ..."). A line that reads as a systematic there is refused once the card is read (Combine
            // would leave it out without a word), if the card has a rate line: without one, that is what is wrong.
            _ => {
                if self.misplaced.is_none() && is_misplaced(&line.words) {
                    self.misplaced = Some(line.error(format!(
                        "{} {} comes before the rate line, where Combine skips it",
                        line.words[0], line.words[1]
                    )));
                }
            }
        }
        Ok(())
    }

    fn read_shapes(&mut self, line: &Line) -> EngineResult<()> {
        let (process, channel, file) = match line.words[1..] {
            // a FAKE line (a counting channel in a card of shapes) names no histogram
            [process, channel, "FAKE"] => (process, channel, "FAKE"),
            [process, channel, file, _, ..] => (process, channel, file),
            _ => {
                return Err(line.error("shapes line needs process, channel, file, histogram"));
            }
        };
        let key = (process.to_string(), channel.to_string());
        if let Some(first) = self.shapes_lines.insert(key, line.number) {
            return Err(line.error(format!(
                "Duplicate definition of shapes for process '{process}' in channel '{channel}' (first defined on line {first})"
            )));
        }
        self.shapes.push(ShapesLine {
            process: process.into(),
            channel: channel.into(),
            file: file.into(),
            histogram: line.word(4).unwrap_or_default().into(),
            systematic: line.word(5).map(String::from),
        });
        Ok(())
    }

    fn read_observation(&mut self, line: &Line) -> EngineResult<()> {
        let Some(bins) = &self.bins else {
            return Err(line.error("observation before its bin line"));
        };
        let counts = &line.words[1..];
        if counts.len() != bins.len() {
            return Err(line.error(format!(
                "{} observations for {} bins",
                counts.len(),
                bins.len()
            )));
        }
        let count = |(bin, text): (&String, &&str)| {
            let n = line.value(text)?;
            if n < 0.0 && n != -1.0 {
                return Err(line.error(format!(
                    "observation for bin '{bin}' cannot be negative (got {n}; only -1 is allowed as shape-histogram sentinel)"
                )));
            }
            Ok(n)
        };
        let observation: EngineResult<_> = bins.iter().zip(counts).map(count).collect();
        self.observation = Some(observation?);
        Ok(())
    }

    /// The card as far as its rate line.
    fn finish(self, line: &Line, opts: ParseOptions) -> EngineResult<Datacard> {
        let refuse = |message: String| Err(EngineError::parse_at(line.path, None, message));
        let rates = line.words[1..].iter().map(|v| line.value(v));
        let rates: Vec<f64> = rates.collect::<EngineResult<_>>()?;
        if let Some(misplaced) = self.misplaced {
            return Err(misplaced);
        }
        let (Some(bins), Some(observation)) = (self.bins, self.observation) else {
            return refuse(NO_OBSERVATION.into());
        };
        let (Some(cell_bins), Some(processes), Some(process_ids)) =
            (self.cell_bins, self.cell_processes, self.cell_ids)
        else {
            return refuse(NO_RATES.into());
        };
        let lengths = [cell_bins.len(), processes.len(), process_ids.len()];
        if lengths != [rates.len(); 3] {
            return refuse("bin/process/rate lines have different lengths".into());
        }
        let cells: Vec<(String, String)> = cell_bins.into_iter().zip(processes).collect();
        if cells.iter().collect::<HashSet<_>>().len() != cells.len() {
            return refuse("a (bin, process) pair appears twice".into());
        }
        let known: HashSet<&String> = bins.iter().collect();
        if let Some((bin, _)) = cells.iter().find(|(bin, _)| !known.contains(bin)) {
            return refuse(format!("bin {bin} of the rate block has no observation"));
        }

        // CARD-03: signal/background consistency across all bins + non-empty signal set
        let mut is_signal: HashMap<&str, bool> = HashMap::new();
        for ((_, process), &id) in cells.iter().zip(&process_ids) {
            if *is_signal.entry(process).or_insert(id <= 0) != (id <= 0) {
                return refuse(format!(
                    "process '{process}' is declared as both signal (id <= 0) and background (id > 0) across bins"
                ));
            }
        }
        let n_processes = is_signal.len();
        let signals = is_signal.into_iter().filter(|&(_, is_signal)| is_signal);
        let signals: HashSet<String> = signals.map(|(process, _)| process.to_string()).collect();
        if !opts.allow_no_signal && signals.is_empty() {
            return refuse("datacard has no signal process (process index <= 0)".into());
        }

        // CARD-09: validate imax and jmax when non-'*'
        if opts.check_counts {
            let refuse_line =
                |number, message: String| EngineError::parse_at(line.path, Some(number), message);
            if let Some((number, imax)) = self.imax.filter(|&(_, imax)| imax != bins.len()) {
                let message = format!("imax {imax}, but datacard has {} bin(s)", bins.len());
                return Err(refuse_line(number, message));
            }
            let expected = |jmax: usize| jmax.saturating_add(1);
            let jmax = self.jmax.filter(|&(_, jmax)| expected(jmax) != n_processes);
            if let Some((number, jmax)) = jmax {
                let message = format!(
                    "jmax {jmax} expects {} process(es), but datacard has {n_processes}",
                    expected(jmax)
                );
                return Err(refuse_line(number, message));
            }
        }
        Ok(Datacard {
            path: line.path.to_string(),
            bins,
            observation,
            cells,
            rates,
            signals,
            shapes: self.shapes,
            process_ids,
            edits_applied: opts.apply_edits,
            ..Datacard::default()
        })
    }
}

const HEADER_KEYS: [&str; 9] = [
    "imax",
    "jmax",
    "kmax",
    "shapes",
    "bin",
    "process",
    "rate",
    "observation",
    "Observation",
];
const NO_OBSERVATION: &str = "no bin/observation lines";
const NO_RATES: &str = "incomplete bin/process/process/rate block";

/// The line that makes a rateParam with a number.
struct Maker {
    /// The place of its (bin, process) in the order the card first names the pairs.
    pair: usize,
    line: usize,
    value: f64,
    range: Option<Range>,
}

/// What a `gmM`, `trG`, `unif`, `dFD` or `dFD2` line has made, to take it back if all its cells have no rate.
struct Exotic {
    name: String,
    cells: Vec<usize>,
    formulas: Vec<String>,
    is_rate_param: bool,
}

/// The reader of the lines after the rate line. `nuisance edit` directives are applied in file order against the
/// nuisances read so far (`CARD-05`).
struct Body {
    card: Datacard,
    opts: ParseOptions,
    /// The (bin, process) pairs the rateParam lines name, in the order each is first named.
    pairs: HashMap<(String, String), usize>,
    makers: BTreeMap<String, Maker>,
    exotics: Vec<Exotic>,
    /// How many lines there are that `kmax` counts.
    n_systematics: usize,
}

impl Body {
    fn read(&mut self, line: &Line) -> EngineResult<()> {
        // systematics and directives: "<name> <type> ..."; a line of one word is none, and Combine skips it
        let [raw_name, kind, ..] = line.words[..] else {
            return Ok(());
        };
        let name = raw_name.strip_suffix("[nofloat]").unwrap_or(raw_name);
        let card = &mut self.card;
        if name != raw_name {
            card.nofloat.insert(name.to_string());
        }
        let is_shape = kind.starts_with("shape");
        let is_exotic = matches!(kind, "gmM" | "trG" | "unif" | "dFD" | "dFD2");
        if is_exotic || is_shape || matches!(kind, "lnN" | "lnU" | "param" | "gmN" | "constr") {
            self.n_systematics += 1;
        }
        let is_named = card.systematics.iter().any(|s| s == name);
        if is_exotic && is_named {
            return Err(line.error(format!("{kind} {name}: duplicate systematic name")));
        }
        if !is_named && (is_shape || matches!(kind, "lnN" | "lnU" | "param" | "gmN")) {
            card.systematics.push(name.into());
            card.first_kinds.push(kind.into());
        }
        match kind {
            "lnN" | "lnU" => self.read_lognormal(line, name),
            "rateParam" => self.read_rate_param(line, name),
            "param" => self.read_param(line, name),
            "autoMCStats" => self.read_auto_mc_stats(line, name),
            "group" => self.read_group(line, name),
            "gmN" => self.read_gamma(line, name),
            "gmM" => self.read_gamma_mult(line, name),
            "trG" | "unif" | "dFD" | "dFD2" => self.read_window(line, name),
            _ if is_shape => self.read_shape(line, name),
            "flatParam" => {
                if !card.flat_params.iter().any(|f| f == name) {
                    card.flat_params.push(name.into());
                }
                Ok(())
            }
            "constr" => self.read_constr(line, name),
            "discrete" => {
                if line.words.len() != 2 {
                    return Err(line.error("discrete takes '<name> discrete'"));
                }
                if !card.discretes.iter().any(|d| d.name == name) {
                    card.discretes.push(Discrete { name: name.into() });
                }
                Ok(())
            }
            "edit" => {
                let place = format!("{}:{}", line.path, line.number);
                let edit = nuisance_edit::parse_edit_words(&line.words, &place)
                    .map_err(|e| line.error(e.0))?;
                card.nuisance_edits.push(edit.clone());
                if self.opts.apply_edits {
                    nuisance_edit::apply_edit(card, &edit).map_err(|e| line.error(e.0))?;
                }
                Ok(())
            }
            "extArg" => self.read_ext_arg(line, name),
            // After the rate line Combine reads every line as a systematic or a directive, the card's keywords among
            // them (it stops at one: "Unsupported pdf"): none is taken a second time here.
            _ if HEADER_KEYS.contains(&name) => {
                Err(line.error(format!(
                    "a {name} line after the rate line, where Combine reads it as a systematic and stops"
                )))
            }
            _ => Err(line.unsupported(kind, format!("'{kind}' ({name}) is not supported yet"))),
        }
    }

    fn read_lognormal(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let mut effects = Vec::new();
        for (cell, text) in line.columns(2, name, &self.card)? {
            let (bin, process) = &self.card.cells[cell];
            let kappas = line.kappas(text, || format!("({name}, {bin}, {process})"))?;
            if let Some((kappa_down, kappa_up)) = kappas {
                effects.push(Effect {
                    cell,
                    kappa_down,
                    kappa_up,
                });
            }
        }
        self.card.lognormals.push(LogNormal {
            name: name.into(),
            effects,
            flat: line.words[1] == "lnU",
        });
        Ok(())
    }

    fn read_rate_param(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        if !(5..=6).contains(&line.words.len()) {
            return Err(line.error("rateParam takes a bin, a process and a value with an optional [min,max], or a formula and its arguments"));
        }
        let (bin, process, value) = (line.words[2], line.words[3], line.words[4]);
        if value.contains(".root:") {
            let message = "rateParams from a workspace are not supported yet".into();
            return Err(line.unsupported("workspace rateParam", message));
        }
        let first_pair = self.name_pairs(line, name)?;
        let target = (bin.to_string(), process.to_string());
        if value.parse::<f64>().is_err() {
            return self.read_rate_formula(line, name, target);
        }
        let value = line.value(value)?;
        // CARD-12: require explicit `[min,max]` brackets on numeric rateParam range
        let range = line.range(5)?;
        let params = &mut self.card.rate_params;
        let at = match params.iter().position(|rp| rp.name == name) {
            Some(at) => at,
            None => {
                params.push(RateParam {
                    name: name.into(),
                    targets: Vec::new(),
                    initial: value,
                    bounds: range,
                });
                params.len() - 1
            }
        };
        params[at].targets.push(target);
        let maker = self.makers.get(name);
        if maker.is_none_or(|maker| first_pair < maker.pair) {
            (params[at].initial, params[at].bounds) = (value, range);
            let maker = Maker {
                pair: first_pair,
                line: line.number,
                value,
                range,
            };
            self.makers.insert(name.to_string(), maker);
        }
        Ok(())
    }

    /// Number the (bin, process) pairs a rateParam line names, and give the lowest. With a `*` in the bin or in the
    /// process Combine goes through every process and for each every bin, and takes those that match the two as
    /// patterns; without one the two are names as they stand.
    fn name_pairs(&mut self, line: &Line, name: &str) -> EngineResult<usize> {
        let (bin, process) = (line.words[2], line.words[3]);
        let mut first = None;
        let mut add = |bin: &str, process: &str| {
            let next = self.pairs.len();
            let pair = self.pairs.entry((bin.to_string(), process.to_string()));
            let number = *pair.or_insert(next);
            first = Some(first.map_or(number, |first: usize| first.min(number)));
        };
        let card = &self.card;
        if bin.contains('*') || process.contains('*') {
            for p in card.processes().into_iter().filter(|p| matches(process, p)) {
                for b in card.bins.iter().filter(|b| matches(bin, b)) {
                    add(b, p);
                }
            }
        } else {
            // a bin of the card and a process of the card, though not every bin has every process: of the
            // lines `combineCards.py` writes for a `*`, those for a bin without the process scale nothing
            let is_bin = card.bins.iter().any(|b| b == bin);
            if !is_bin || !card.cells.iter().any(|(_, p)| p == process) {
                return Err(line.error(format!(
                    "rateParam {name}: no such channel/process '{bin}/{process}'"
                )));
            }
            add(bin, process);
        }
        first.ok_or_else(|| {
            line.error(format!(
                "rateParam {name} with process '{process}' bin '{bin}' doesn't match anything"
            ))
        })
    }

    fn read_rate_formula(
        &mut self,
        line: &Line,
        name: &str,
        target: (String, String),
    ) -> EngineResult<()> {
        let text = line.words[4];
        // A formula comes with its arguments. The value of a line of five words, and of a line that ends
        // in a range, is a number to Combine, which stops where it is none (`addRateParam`)
        let is_range = |w: &&str| w.starts_with('[') && w.ends_with(']');
        let Some(args) = line.word(5).filter(|w| !is_range(w)) else {
            return Err(line.error(format!(
                "rateParam {name}: {text} is not a number, and a formula needs its arguments after it"
            )));
        };
        let args: Vec<String> = args.split(',').map(String::from).collect();
        let formulas = &mut self.card.formulas;
        if let Some(f) = formulas.iter_mut().find(|f| f.name == name) {
            // Combine makes the first formula of a name and takes the other lines for it
            if f.text != text || f.args != args {
                return Err(line.error(format!(
                    "rateParam {name} is the formula {} of {} on another line, and {text} of {} here",
                    f.text,
                    f.args.join(","),
                    args.join(",")
                )));
            }
            f.targets.push(target);
            return Ok(());
        }
        formulas.push(RateFormula {
            name: name.into(),
            targets: vec![target],
            text: text.into(),
            expr: line.compile(text, args.len())?,
            args,
        });
        Ok(())
    }

    fn read_param(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let (Some(mean), Some(sigma)) = (line.word(2), line.word(3)) else {
            return Err(line.error("param needs a mean and a sigma"));
        };
        let mean = line.value(mean)?;
        let range = line.range(4)?;
        // CARD-12: asymmetric param sigma requires `-down/+up` sign prefixes (`ModelTools.py:641-642`)
        let (sigma_down, sigma_up) = match sigma.split_once('/') {
            None => (line.value(sigma)?, line.value(sigma)?),
            Some((down, up)) => match (down.strip_prefix('-'), up.strip_prefix('+')) {
                (Some(down), Some(up)) => (line.value(down)?, line.value(up)?),
                _ => {
                    return Err(line.error(format!(
                    "asymmetric param {name} sigma must use -down/+up sign prefixes, got '{sigma}'"
                )))
                }
            },
        };
        // a width of 0 or below gives a range that holds nothing (RooFit says so, and Combine goes on)
        if sigma_down <= 0.0 || sigma_up <= 0.0 {
            return Err(line.error(format!("param {name} needs a sigma above 0, got {sigma}")));
        }
        // Accept `r param` with arbitrary (including negative) lower bounds (`REV-PHYS-07.7c`).
        self.card.params.push(Param {
            name: name.into(),
            mean,
            sigma_down,
            sigma_up,
            range,
        });
        Ok(())
    }

    fn read_auto_mc_stats(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let Some(threshold) = line.word(2) else {
            return Err(line.error("autoMCStats needs a threshold"));
        };
        // as Combine reads the line (DatacardParser.py): at most five words, and a channel of the card
        // unless the name is a pattern
        if line.words.len() > 5 {
            return Err(line.error(format!(
                "autoMCStats takes a threshold, include-signal and hist-mode, got {}",
                line.words[2..].join(" ")
            )));
        }
        // every bin of a cell is one of these
        if !name.contains('*') && !self.card.bins.iter().any(|b| b == name) {
            return Err(line.error(format!("autoMCStats: no such channel '{name}'")));
        }
        let integer_or = |k: usize, default: i64| match line.word(k) {
            Some(text) => line.integer(text),
            None => Ok(default),
        };
        self.card.auto_mc_stats.push(AutoMcStats {
            channel: name.into(),
            threshold: line.value(threshold)?,
            include_signal: integer_or(3, 0)? != 0,
            hist_mode: integer_or(4, 1)?,
        });
        Ok(())
    }

    fn read_group(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let groups = &mut self.card.groups;
        // `=` names a group and `+=` adds to one, as in Combine, which stops at anything else
        let wrong = match (line.word(2), groups.iter_mut().find(|(g, _)| g == name)) {
            (Some("="), None) => {
                groups.push((name.into(), line.owned_words(3)));
                return Ok(());
            }
            (Some("+="), Some((_, members))) => {
                for member in line.owned_words(3) {
                    if !members.contains(&member) {
                        members.push(member);
                    }
                }
                return Ok(());
            }
            (Some("="), Some(_)) => "is defined twice",
            (Some("+="), None) => "is added to before it is defined",
            _ => "needs = or += before its members",
        };
        Err(line.error(format!("group {name} {wrong}")))
    }

    fn read_gamma(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let Some(n) = line.word(2) else {
            return Err(line.error("gmN needs N, after the rate line"));
        };
        // Combine reads the count with Python's int(): 2.0 is none, and nothing is observed a negative
        // number of times
        let Some(n) = n.parse::<i64>().ok().filter(|&n| n >= 0) else {
            return Err(line.error(format!(
                "gmN {name}: N is a whole number, 0 or more, got {n}"
            )));
        };
        let n = n as f64;
        let mut alphas = Vec::new();
        for (cell, text) in line.columns(3, name, &self.card)? {
            let alpha = line.value(text)?;
            if alpha == 0.0 {
                continue;
            }
            // as Combine (ModelTools.py): the rate must agree with alpha x N.
            // When `rates[cell] < 0.0` (the `-1` shape-integral sentinel), defer the
            // normalization cross-check until `shapes::expand` resolves the template
            // integral (`REV-PHYS-03`, matching Combine `ShapeTools.py:564-566`).
            let rate = self.card.rates[cell];
            if rate >= 0.0 && (alpha * n - rate).abs() > (0.05 * rate.max(1.0)).max(alpha) {
                return Err(line.error(format!(
                    "{name}: alpha x N = {} but the rate is {rate}",
                    alpha * n
                )));
            }
            alphas.push((cell, alpha));
        }
        self.card.gammas.push(Gamma {
            name: name.into(),
            n,
            alphas,
        });
        Ok(())
    }

    /// A formula that scales `targets` with the parameter of an exotic systematic.
    fn add_response(
        &mut self,
        line: &Line,
        exotic: &mut Exotic,
        targets: Vec<(String, String)>,
        text: String,
    ) -> EngineResult<()> {
        let (kind, count) = (line.words[1], exotic.formulas.len());
        let name = format!("__exotic_{kind}_{}_{count}", exotic.name);
        exotic.formulas.push(name.clone());
        self.card.formulas.push(RateFormula {
            name,
            targets,
            expr: line.compile(&text, 1)?,
            text,
            args: vec![exotic.name.clone()],
        });
        Ok(())
    }

    fn finish_exotic(&mut self, exotic: Exotic, kind: ExoticSystKind) {
        self.card.systematics.push(exotic.name.clone());
        self.card.first_kinds.push(encode_exotic_kind(&kind));
        self.exotics.push(exotic);
    }

    fn read_gamma_mult(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let mut entries: Vec<(usize, f64)> = Vec::new();
        for (cell, text) in line.columns(2, name, &self.card)? {
            let delta = line.value(text)?;
            if delta < 0.0 {
                return Err(line.error(format!(
                    "gmM {name}: relative uncertainty must be >= 0, got {delta}"
                )));
            }
            if delta > 0.0 {
                entries.push((cell, delta));
            }
        }
        let Some(&(_, reference)) = entries.first() else {
            return Err(line.error(format!(
                "gmM {name}: requires at least one positive relative uncertainty entry"
            )));
        };
        let mut exotic = Exotic {
            name: name.into(),
            cells: entries.iter().map(|&(cell, _)| cell).collect(),
            formulas: Vec::new(),
            is_rate_param: true,
        };
        // the parameter itself scales the cells of the first uncertainty, a formula of it each other one
        let is_direct = |delta: f64| (delta - reference).abs() <= 1e-12 * reference.max(1.0);
        let mut targets = Vec::new();
        for (cell, delta) in entries {
            let target = self.card.cells[cell].clone();
            if is_direct(delta) {
                targets.push(target);
            } else {
                let ratio = delta / reference;
                let text = format!("1.0 + ({ratio:.17e}) * (@0 - 1.0)");
                self.add_response(line, &mut exotic, vec![target], text)?;
            }
        }
        self.card.rate_params.push(RateParam {
            name: name.into(),
            targets,
            initial: 1.0,
            bounds: Some((1e-12, f64::INFINITY)),
        });
        self.finish_exotic(exotic, ExoticSystKind::GammaMult { delta: reference });
        Ok(())
    }

    /// The kinds that scale their cells by `1 + slope * theta`, with `theta` in a window where no yield is negative.
    fn read_window(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let kind = line.words[1];
        let mut steepness_k = 1.0;
        let (first_column, (mut lo, mut hi)) = match kind {
            "trG" => (2, (-7.0, 7.0)),
            "unif" => {
                let (Some(lo), Some(hi)) = (line.word(2), line.word(3)) else {
                    return Err(line.error(format!(
                        "unif {name}: requires <lo> <hi> followed by cell entries"
                    )));
                };
                let (lo, hi) = (line.value(lo)?, line.value(hi)?);
                if hi <= lo {
                    return Err(
                        line.error(format!("unif {name}: require lo < hi, got [{lo}, {hi}]"))
                    );
                }
                (4, (lo, hi))
            }
            _ => {
                let Some(k) = line.word(2) else {
                    return Err(line.error(format!(
                        "{kind} {name}: requires steepness k followed by cell entries"
                    )));
                };
                steepness_k = line.value(k)?;
                if steepness_k <= 0.0 {
                    return Err(line.error(format!(
                        "{kind} {name}: steepness k must be > 0, got {steepness_k}"
                    )));
                }
                (3, (f64::NEG_INFINITY, f64::INFINITY))
            }
        };
        let mut exotic = Exotic {
            name: name.into(),
            cells: Vec::new(),
            formulas: Vec::new(),
            is_rate_param: false,
        };
        // Cells sharing the same slope are scaled by one formula.
        let mut by_slope: Vec<(f64, Vec<(String, String)>)> = Vec::new();
        for (cell, text) in line.columns(first_column, name, &self.card)? {
            let slope = line.value(text)?;
            if slope == 0.0 {
                continue;
            }
            if slope > 0.0 {
                lo = lo.max(-1.0 / slope);
            } else {
                hi = hi.min(-1.0 / slope);
            }
            exotic.cells.push(cell);
            let target = self.card.cells[cell].clone();
            let same = |s: f64| (s - slope).abs() <= 1e-15 * slope.abs().max(1.0);
            match by_slope.iter_mut().find(|(s, _)| same(*s)) {
                Some((_, targets)) => targets.push(target),
                None => by_slope.push((slope, vec![target])),
            }
        }
        if hi <= lo {
            return Err(line.error(format!(
                "{kind} {name}: non-negativity clipping produced empty range [{lo}, {hi}]"
            )));
        }
        let initial = match kind {
            "unif" => 0.5 * (lo + hi),
            _ => 0.0_f64.clamp(lo, hi),
        };
        let range = (lo.is_finite() || hi.is_finite()).then_some((lo, hi));
        self.card.ext_args.push((name.into(), initial, range));
        for (slope, targets) in by_slope {
            let text = format!("1.0 + ({slope:.17e}) * @0");
            self.add_response(line, &mut exotic, targets, text)?;
        }
        let kind = match kind {
            "trG" => ExoticSystKind::TruncatedGauss { lo, hi },
            "unif" => ExoticSystKind::Uniform { lo, hi },
            "dFD" => ExoticSystKind::FermiDirac { steepness_k },
            _ => ExoticSystKind::DoubleFermiDirac { steepness_k },
        };
        self.finish_exotic(exotic, kind);
        Ok(())
    }

    fn read_shape(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let kind = line.words[1];
        let mut scales = Vec::new();
        let mut kappas = Vec::new();
        for (cell, text) in line.columns(2, name, &self.card)? {
            if kind.contains('?') && text.contains('/') {
                if let Some(pair) = line.kappas(text, || format!("({name})"))? {
                    scales.push((cell, 1.0));
                    kappas.push(((name.to_string(), cell), pair));
                }
                continue;
            }
            let scale = line.value(text)?;
            if scale != 0.0 {
                scales.push((cell, scale));
            }
        }
        self.card.shape_opt_asym.extend(kappas);
        self.card.shape_systs.push(ShapeSyst {
            name: name.into(),
            kind: kind.into(),
            scales,
        });
        Ok(())
    }

    fn read_constr(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let (formula, args, sigma) = match line.words[2..] {
            [formula, sigma] => (formula, names_in_formula(formula)?, sigma),
            [formula, args, sigma] => {
                let args = args.trim_matches(['{', '}']).split(',').map(str::trim);
                let args = args.filter(|arg| !arg.is_empty()).map(String::from);
                (formula, args.collect(), sigma)
            }
            _ => {
                return Err(line.error("constr takes '<name> constr <formula> [<args>] <delta>'"));
            }
        };
        // a number, or RooFit's factory syntax `name[number]`
        let number = match sigma.split_once('[') {
            Some((_, rest)) => rest.strip_suffix(']').unwrap_or(rest),
            None => sigma,
        };
        let delta = line.value(number)?;
        if delta <= 0.0 {
            return Err(line.error(format!("constr delta must be > 0, got '{sigma}'")));
        }
        self.card.constrs.push(Constr {
            name: name.into(),
            formula: formula.into(),
            args,
            delta,
        });
        Ok(())
    }

    fn read_ext_arg(&mut self, line: &Line, name: &str) -> EngineResult<()> {
        let Some(value) = line.word(2) else {
            return Err(line.error("extArg needs a value"));
        };
        if value.contains(".root:") {
            let message = "extArg from a workspace is not supported yet".into();
            return Err(line.unsupported("workspace extArg", message));
        }
        // after the value: nothing (floating, without a range), [min,max], or [const] (held where it is), as
        // `ModelTools.doExtArgs` reads the line
        let bad = |text: &str| {
            line.error(format!(
                "extArg range should be [min,max] or [const], got {text}"
            ))
        };
        if line.words.len() > 4 {
            return Err(bad(&line.words[3..].join(" ")));
        }
        let mut is_constant = false;
        let range = match line.word(3).map(|r| (r, r.trim_matches(['[', ']']))) {
            None => None,
            Some((text, _)) if !text.contains('[') => return Err(bad(text)),
            Some((_, "")) => None,
            Some((_, "const")) => {
                is_constant = true;
                None
            }
            Some((text, inner)) => Some(ends(inner).ok_or_else(|| bad(text))?),
        };
        // a second line of a name replaces the first, as in Combine's table of them
        let entry = (name.to_string(), line.value(value)?, range);
        self.card.constants.retain(|c| c != name);
        if is_constant {
            self.card.constants.push(name.into());
        }
        match self.card.ext_args.iter_mut().find(|e| e.0 == name) {
            Some(old) => *old = entry,
            None => self.card.ext_args.push(entry),
        }
        Ok(())
    }

    /// Combine stops at a parameter it is to make outside its range. One that a param or an extArg line
    /// makes is made before the rateParam lines are read, and they are not looked at.
    fn check_makers(&self) -> EngineResult<()> {
        let card = &self.card;
        for (name, maker) in &self.makers {
            let Some((lo, hi)) = maker.range else {
                continue;
            };
            let made_before = card.params.iter().any(|p| p.name == *name)
                || card.ext_args.iter().any(|(n, ..)| n == name);
            if !made_before && !(lo..=hi).contains(&maker.value) {
                return Err(EngineError::parse_at(
                    &card.path,
                    Some(maker.line),
                    format!(
                        "rateParam {name} starts at {}, outside its range [{lo},{hi}]",
                        maker.value
                    ),
                ));
            }
        }
        Ok(())
    }

    /// CARD-10: take out the systematics whose only entries sit on processes without a rate
    /// (matching Combine `DatacardParser.py:669-696` and v10.6.0 PR #1238).
    fn prune(&mut self, is_active: &[bool]) {
        /// Drop the entries of inactive cells; whether the line stays.
        fn keep<T>(entries: &mut Vec<T>, is_active: impl Fn(&T) -> bool) -> bool {
            let was_empty = entries.is_empty();
            entries.retain(is_active);
            was_empty || !entries.is_empty()
        }
        let card = &mut self.card;
        let mut pruned: Vec<String> = Vec::new();
        card.lognormals.retain_mut(|line| {
            let stays = keep(&mut line.effects, |e| is_active[e.cell]);
            if !stays {
                pruned.push(line.name.clone());
            }
            stays
        });
        card.shape_systs.retain_mut(|line| {
            let stays = keep(&mut line.scales, |&(cell, _)| is_active[cell]);
            if !stays {
                pruned.push(line.name.clone());
            }
            stays
        });
        card.shape_opt_asym.retain(|&(_, cell), _| is_active[cell]);
        for exotic in &mut self.exotics {
            if keep(&mut exotic.cells, |&cell| is_active[cell]) {
                continue;
            }
            if exotic.is_rate_param {
                card.rate_params.retain(|rp| rp.name != exotic.name);
            } else {
                card.ext_args.retain(|(name, ..)| *name != exotic.name);
            }
            card.formulas.retain(|f| !exotic.formulas.contains(&f.name));
            pruned.push(exotic.name.clone());
        }

        for name in pruned {
            let is_used = card.lognormals.iter().any(|l| l.name == name)
                || card.shape_systs.iter().any(|s| s.name == name)
                || card.gammas.iter().any(|g| g.name == name)
                || card.params.iter().any(|p| p.name == name);
            if is_used {
                continue;
            }
            if let Some(k) = card.systematics.iter().position(|s| *s == name) {
                card.systematics.remove(k);
                card.first_kinds.remove(k);
            }
            for (_, members) in &mut card.groups {
                members.retain(|m| *m != name);
            }
            card.nofloat.remove(&name);
        }
    }

    /// The checks of the whole card, and Combine's pruning.
    fn finish(mut self, kmax: Option<(usize, usize)>) -> EngineResult<Datacard> {
        let opts = self.opts;
        self.check_makers()?;
        // Cells with non-zero gmN alpha (e.g. `gmN 0` with alpha > 0) count as active (Combine bumps
        // their rate to 1e-6 internally for empty-channel and zero-rate systematic checks).
        let mut is_active: Vec<bool> = self.card.rates.iter().map(|&rate| rate != 0.0).collect();
        for &(cell, alpha) in self.card.gammas.iter().flat_map(|g| &g.alphas) {
            is_active[cell] |= alpha != 0.0;
        }
        // CARD-10: reject bins with zero total background unless `allow_no_background` is set.
        if !opts.allow_no_background {
            let card = &self.card;
            let active = card
                .cells
                .iter()
                .zip(&is_active)
                .filter(|(_, &active)| active);
            let with_background: HashSet<&String> = active
                .filter(|((_, process), _)| !card.signals.contains(process))
                .map(|((bin, _), _)| bin)
                .collect();
            if let Some(b) = card.bins.iter().find(|&b| !with_background.contains(b)) {
                return Err(EngineError::parse_at(
                    &card.path,
                    None,
                    format!("Bin {b} has no background processes contributing to it"),
                ));
            }
        }
        if opts.prune_zero_rate_systematics {
            self.prune(&is_active);
        }

        let mut card = self.card;
        // CARD-09: validate `kmax` when non-'*' and no `nuisance edit` line is present, before the pruning: Combine
        // counts after it, and takes each pruned line off the declared count too
        // (`DatacardParser.py:566-567, 694, 702-705`).
        if opts.check_counts && card.nuisance_edits.is_empty() {
            let expected = self.n_systematics;
            if let Some((number, kmax)) = kmax.filter(|&(_, kmax)| kmax != expected) {
                return Err(EngineError::parse_at(
                    &card.path,
                    Some(number),
                    format!("kmax {kmax}, but datacard has {expected} systematic line(s)"),
                ));
            }
        }
        card.edits_applied = opts.apply_edits || card.nuisance_edits.is_empty();
        Ok(card)
    }
}
