//! Multi-card combiner (`combineCards.py` semantics) and aligned Combine text datacard serializer.
//!
//! Implements:
//! - [`CombineCardsOptions`]: PR #1238 unused-systematic pruning, `--xc`/`--ic` channel regex filtering,
//!   and relative `shapes` path rebasing against an output directory.
//! - [`combine_cards`] / [`combine_datacards`]: full `combineCards.py` merging semantics including label
//!   prefixing, automatic `shapes * <ch> FAKE` synthesis for mixed counting+shape combinations, aligned
//!   signal/background process IDs, `shape?` auto-promotion, channel rewriting across `rateParam`/formulas/
//!   `autoMCStats`/`group`/`nuisance edit`, and strict `param`/`extArg`/`constr`/`discrete` conflict checks.
//! - [`format_datacard`]: aligned Combine ASCII serializer that round-trips cleanly through
//!   [`crate::datacard::parse`] and Combine's `text2workspace.py`.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use regex::Regex;

use super::nuisance_edit::{compile_fullmatch, extend_new, NuisanceEdit};
use super::table::{
    fmt_kappas, fmt_num, is_symmetric, kmax, process_ids, renumber, standard_process_ids,
};
use crate::datacard::{
    self, AutoMcStats, Datacard, Effect, Gamma, LogNormal, Param, RateFormula, RateParam,
    ShapeSyst, ShapesLine,
};

/// Options controlling multi-card combination (`combineCards.py` equivalents).
#[derive(Debug, Clone, PartialEq)]
pub struct CombineCardsOptions {
    /// Prune systematics with no effective entries across all retained channels (Combine v10.6+ PR #1238),
    /// and remove pruned names from `group` definitions.
    pub prune_unused_systematics: bool,
    /// Directory where the combined datacard will be written, used to rebase relative `shapes` ROOT paths.
    /// When `None`, paths are kept relative to the current working directory (as `combineCards.py` stdout).
    pub out_dir: Option<PathBuf>,
    /// Exclude channels matching any of these regex patterns (`--xc` / `--exclude-channel`, start-anchored).
    pub xc: Vec<String>,
    /// Include only channels matching at least one of these regex patterns (`--ic` / `--include-channel`,
    /// start-anchored). Empty means include all channels.
    pub ic: Vec<String>,
}

impl Default for CombineCardsOptions {
    fn default() -> Self {
        Self {
            prune_unused_systematics: true,
            out_dir: None,
            xc: Vec::new(),
            ic: Vec::new(),
        }
    }
}

/// Combine multiple datacard files into a single multi-channel [`Datacard`].
///
/// Each input is `(optional_label, card_path)`:
/// - `Some("ch1")` prefixes channels as `ch1` (single-bin card) or `ch1_<bin>` (multi-bin card).
/// - `Some(".")` preserves the input card's original bin names verbatim.
/// - `None` assigns automatic labels `ch1`, `ch2`, ... (matching `combineCards.py`).
pub fn combine_cards(
    inputs: &[(Option<String>, PathBuf)],
    opts: &CombineCardsOptions,
) -> Result<Datacard, String> {
    let mut cards = Vec::with_capacity(inputs.len());
    for (label, path) in inputs {
        let card = datacard::read_raw(&path.to_string_lossy()).map_err(|e| e.0)?;
        cards.push((label.clone(), card));
    }
    combine_datacards(&cards, opts)
}

/// A row of the combined systematics table.
enum MergedSyst {
    LogNormal {
        flat: bool,
        effects: Vec<Effect>,
    },
    Gamma {
        n: f64,
        alphas: Vec<(usize, f64)>,
    },
    Shape {
        kind: String,
        scales: Vec<(usize, f64)>,
        asym: HashMap<usize, (f64, f64)>,
    },
}

impl MergedSyst {
    fn kind(&self) -> &str {
        match self {
            MergedSyst::LogNormal { flat: true, .. } => "lnU",
            MergedSyst::LogNormal { flat: false, .. } => "lnN",
            MergedSyst::Gamma { .. } => "gmN",
            MergedSyst::Shape { kind, .. } => kind,
        }
    }

    /// Whether every entry of the row is `-`.
    fn is_empty(&self) -> bool {
        match self {
            MergedSyst::LogNormal { effects, .. } => effects.is_empty(),
            MergedSyst::Gamma { alphas, .. } => alphas.is_empty(),
            MergedSyst::Shape { scales, .. } => scales.is_empty(),
        }
    }

    /// Add the entries that the same systematic has in a later card. The error says how the two cards disagree.
    fn merge(self, later: MergedSyst) -> Result<MergedSyst, String> {
        use MergedSyst::{Gamma, LogNormal, Shape};
        match (self, later) {
            (
                LogNormal { flat, mut effects },
                LogNormal {
                    flat: later_flat,
                    effects: more,
                },
            ) if flat == later_flat => {
                effects.extend(more);
                effects.sort_by_key(|e| e.cell);
                Ok(LogNormal { flat, effects })
            }
            (
                Gamma { n, mut alphas },
                Gamma {
                    n: later_n,
                    alphas: more,
                },
            ) => {
                if !floats_close(n, later_n) {
                    return Err(format!(
                        "gmN N={later_n}, conflicting with N={n} in an earlier card"
                    ));
                }
                alphas.extend(more);
                alphas.sort_by_key(|(cell, _)| *cell);
                Ok(Gamma { n, alphas })
            }
            (
                Shape {
                    kind,
                    mut scales,
                    mut asym,
                },
                Shape {
                    kind: later_kind,
                    scales: more,
                    asym: more_asym,
                },
            ) if kind.trim_end_matches('?') == later_kind.trim_end_matches('?') => {
                scales.extend(more);
                scales.sort_by_key(|(cell, _)| *cell);
                asym.extend(more_asym);
                let kind = if later_kind.ends_with('?') {
                    later_kind
                } else {
                    kind
                };
                Ok(Shape { kind, scales, asym })
            }
            // `lnN` in one card and `shape` in another make a `shape?`, which can be either in each channel.
            (
                LogNormal {
                    flat: false,
                    effects,
                },
                Shape {
                    mut kind,
                    mut scales,
                    mut asym,
                },
            )
            | (
                Shape {
                    mut kind,
                    mut scales,
                    mut asym,
                },
                LogNormal {
                    flat: false,
                    effects,
                },
            ) => {
                if !kind.ends_with('?') {
                    kind.push('?');
                }
                for e in effects {
                    if is_symmetric(e.kappa_down, e.kappa_up) {
                        scales.push((e.cell, e.kappa_up));
                    } else {
                        scales.push((e.cell, 1.0));
                        asym.insert(e.cell, (e.kappa_down, e.kappa_up));
                    }
                }
                scales.sort_by_key(|(cell, _)| *cell);
                Ok(Shape { kind, scales, asym })
            }
            (earlier, later) => Err(format!(
                "pdf '{}', conflicting with '{}' in an earlier card",
                later.kind(),
                earlier.kind()
            )),
        }
    }
}

/// The channels that `--xc` and `--ic` leave.
struct ChannelFilter {
    excluded: Vec<Regex>,
    included: Vec<Regex>,
}

impl ChannelFilter {
    fn new(opts: &CombineCardsOptions) -> Result<Self, String> {
        // Combine uses Python's `re.match`, which looks at the start of the name only.
        let compile = |patterns: &[String], flag: &str| -> Result<Vec<Regex>, String> {
            let patterns = patterns.iter().filter(|pattern| !pattern.is_empty());
            patterns
                .map(|pattern| {
                    Regex::new(&format!("^(?:{pattern})"))
                        .map_err(|e| format!("invalid {flag} regex '{pattern}': {e}"))
                })
                .collect()
        };
        Ok(ChannelFilter {
            excluded: compile(&opts.xc, "--xc")?,
            included: compile(&opts.ic, "--ic")?,
        })
    }

    fn keeps(&self, name: &str) -> bool {
        let any = |patterns: &[Regex]| patterns.iter().any(|re| re.is_match(name));
        !any(&self.excluded) && (self.included.is_empty() || any(&self.included))
    }
}

/// Lexically normalize `.` and `..` components of a path without touching the filesystem.
fn normalize_path(path: &Path) -> PathBuf {
    let mut stack: Vec<Component<'_>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match stack.last() {
                Some(Component::Normal(_)) => {
                    stack.pop();
                }
                Some(Component::RootDir) => {}
                _ => stack.push(comp),
            },
            other => stack.push(other),
        }
    }
    if stack.is_empty() {
        PathBuf::from(".")
    } else {
        stack.into_iter().collect()
    }
}

/// Compute a relative path from `base_dir` to `target` without requiring either path to exist on disk.
fn relative_path(target: &Path, base_dir: &Path) -> PathBuf {
    let absolute = |path: &Path| {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        normalize_path(&cwd.join(path))
    };
    let (t_abs, b_abs) = if target.is_absolute() == base_dir.is_absolute() {
        (normalize_path(target), normalize_path(base_dir))
    } else {
        (absolute(target), absolute(base_dir))
    };
    let t_comps: Vec<Component<'_>> = t_abs.components().collect();
    let b_comps: Vec<Component<'_>> = b_abs.components().collect();

    // If roots/prefixes differ, fall back to normalized target
    if t_comps.first() != b_comps.first()
        && matches!(
            t_comps.first(),
            Some(Component::RootDir | Component::Prefix(_))
        )
    {
        return t_abs;
    }

    let common = t_comps
        .iter()
        .zip(&b_comps)
        .take_while(|(t, b)| t == b)
        .count();
    let mut rel = PathBuf::new();
    for comp in &b_comps[common..] {
        match comp {
            Component::Normal(_) => rel.push(".."),
            // Nothing is known about what lies below an unknown parent.
            Component::ParentDir => return t_abs,
            _ => {}
        }
    }
    for comp in &t_comps[common..] {
        rel.push(comp.as_os_str());
    }
    if rel.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        rel
    }
}

/// Rebase a `shapes` ROOT file path from `card_path`'s directory to `out_dir` (preserving `FAKE` and absolute paths).
fn rebase_shape_file(file: &str, card_path: &str, out_dir: Option<&Path>) -> String {
    if file == "FAKE" || Path::new(file).is_absolute() {
        return file.to_string();
    }
    let card_dir = Path::new(card_path)
        .parent()
        .unwrap_or_else(|| Path::new(""));
    let joined = normalize_path(&card_dir.join(file));
    let final_path = match out_dir {
        Some(dir) => relative_path(&joined, dir),
        None => joined,
    };
    final_path.to_string_lossy().replace('\\', "/")
}

fn floats_close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

fn ranges_close(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some((a0, a1)), Some((b0, b1))) => floats_close(a0, b0) && floats_close(a1, b1),
        _ => false,
    }
}

/// One input card and the part of it that goes into the combination.
struct Input<'a> {
    card: &'a Datacard,
    /// Prefix of the new channel names, or `.` to keep the old ones.
    label: String,
    /// Old and new name of each retained channel.
    bins: Vec<(String, String)>,
    /// Processes with a cell in a retained channel.
    processes: Vec<String>,
    /// New index of each retained cell.
    new_cells: HashMap<usize, usize>,
}

impl Input<'_> {
    fn has_one_channel(&self) -> bool {
        self.card.bins.len() == 1
    }

    fn prefixed(&self, channel: &str) -> String {
        if self.label == "." {
            channel.to_string()
        } else {
            format!("{}_{channel}", self.label)
        }
    }

    fn new_channel_name(&self, bin: &str) -> String {
        if self.has_one_channel() && self.label != "." {
            self.label.clone()
        } else {
            self.prefixed(bin)
        }
    }

    /// The pattern that picks, among the new channels, those that `pattern` picked in this card.
    fn rewrite_channel_pattern(&self, pattern: &str) -> String {
        if pattern == "*" {
            let new_names: Vec<&str> = self.bins.iter().map(|(_, new)| new.as_str()).collect();
            return any_of(&new_names);
        }
        if self.has_one_channel() {
            let (old, new) = &self.bins[0];
            return match compile_fullmatch(pattern, true) {
                Ok(re) if re.is_match(old) => new.clone(),
                _ => self.prefixed(pattern),
            };
        }
        if self.label == "." {
            return pattern.to_string();
        }
        let inner = pattern.trim_start_matches('^').trim_end_matches('$');
        if inner.contains('|') {
            self.prefixed(&format!("(?:{inner})"))
        } else {
            self.prefixed(inner)
        }
    }

    /// Limit a `nuisance edit` to the channels and processes of this card.
    fn rewrite_edit(&self, edit: &NuisanceEdit) -> NuisanceEdit {
        let mut edit = edit.clone();
        let (process, channel, options) = match &mut edit {
            NuisanceEdit::Add {
                process,
                channel,
                options,
                ..
            }
            | NuisanceEdit::Drop {
                process,
                channel,
                options,
                ..
            }
            | NuisanceEdit::Rename {
                process: Some(process),
                channel: Some(channel),
                options,
                ..
            }
            | NuisanceEdit::Merge {
                process,
                channel,
                options,
                ..
            }
            | NuisanceEdit::Split {
                process,
                channel,
                options,
                ..
            }
            | NuisanceEdit::Flip {
                process,
                channel,
                options,
                ..
            } => (process, channel, options),
            NuisanceEdit::Rename { .. }
            | NuisanceEdit::ChangePdf { .. }
            | NuisanceEdit::Freeze { .. } => return edit,
        };
        // `*` never fails to match, but the list of names that replaces it can.
        if process == "*" || channel == "*" {
            extend_new(options, ["ifexists".to_string()]);
        }
        *channel = self.rewrite_channel_pattern(channel);
        if process == "*" {
            *process = any_of(&self.processes);
        }
        edit
    }

    /// The targets of a `rateParam` in the combined card.
    fn rewrite_targets(&self, targets: &[(String, String)]) -> Vec<(String, String)> {
        let new_name = |bin: &str| {
            let mut bins = self.bins.iter();
            bins.find(|(old, _)| old == bin).map(|(_, new)| new)
        };
        let mut rewritten = Vec::new();
        for (bin_pattern, process_pattern) in targets {
            let mut has_cell = false;
            for (cell, (bin, process)) in self.card.cells.iter().enumerate() {
                if self.new_cells.contains_key(&cell)
                    && datacard::matches(bin_pattern, bin)
                    && datacard::matches(process_pattern, process)
                {
                    has_cell = true;
                    let new_bin = new_name(bin).expect("a retained cell is in a retained channel");
                    extend_new(&mut rewritten, [(new_bin.clone(), process.clone())]);
                }
            }
            // Like combineCards.py, keep a target that names a channel and a process without a cell there.
            if !has_cell && !bin_pattern.contains('*') && !process_pattern.contains('*') {
                let target =
                    new_name(bin_pattern).map(|bin| (bin.clone(), process_pattern.clone()));
                extend_new(&mut rewritten, target);
            }
        }
        rewritten
    }
}

/// A pattern that matches any of the names.
fn any_of<S: AsRef<str>>(names: &[S]) -> String {
    let names: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
    match names[..] {
        [name] => name.to_string(),
        _ => format!("({})", names.join("|")),
    }
}

/// The combination so far.
struct Combiner {
    out: Datacard,
    /// Whether any input has `shapes` lines, so that the counting cards need them too.
    has_shapes: bool,
    /// Systematics rows by name, with their order of appearance.
    rows: HashMap<String, MergedSyst>,
    row_names: Vec<String>,
    /// Whether each process is a signal, and the first channel that says so.
    process_kinds: HashMap<String, (bool, String)>,
    const_ext_args: HashSet<String>,
    /// Global renames come after the edits of single cards.
    global_renames: Vec<NuisanceEdit>,
}

/// Combine already-parsed [`Datacard`] values into a single combined [`Datacard`].
pub fn combine_datacards(
    inputs: &[(Option<String>, Datacard)],
    opts: &CombineCardsOptions,
) -> Result<Datacard, String> {
    if inputs.is_empty() {
        return Err("no input datacards specified".into());
    }
    let filter = ChannelFilter::new(opts)?;
    let path = match &opts.out_dir {
        Some(dir) => dir.join("combined.txt").to_string_lossy().into_owned(),
        None => "combined.txt".to_string(),
    };
    let mut combiner = Combiner {
        out: empty_card(path),
        has_shapes: inputs.iter().any(|(_, card)| !card.shapes.is_empty()),
        rows: HashMap::new(),
        row_names: Vec::new(),
        process_kinds: HashMap::new(),
        const_ext_args: HashSet::new(),
        global_renames: Vec::new(),
    };
    for (i, (label, card)) in inputs.iter().enumerate() {
        let label = label.clone().unwrap_or_else(|| format!("ch{}", i + 1));
        let mut input = Input {
            card,
            label,
            bins: Vec::new(),
            processes: Vec::new(),
            new_cells: HashMap::new(),
        };
        combiner.add_channels(&mut input, &filter)?;
        if input.bins.is_empty() {
            continue;
        }
        combiner.add_cells(&mut input)?;
        combiner.add_shapes(&input, opts.out_dir.as_deref());
        combiner.add_rows(&input)?;
        combiner.add_parameters(card)?;
        combiner.add_rate_params(&input)?;
        combiner.add_auto_mc_stats(&input);
        combiner.add_edits(&input);
    }
    if combiner.out.bins.is_empty() {
        return Err("no channels remaining after --xc/--ic filtering".into());
    }
    Ok(combiner.finish(opts.prune_unused_systematics))
}

fn empty_card(path: String) -> Datacard {
    Datacard {
        path,
        bins: Vec::new(),
        observation: Vec::new(),
        cells: Vec::new(),
        rates: Vec::new(),
        signals: HashSet::new(),
        shapes: Vec::new(),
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
        process_ids: Vec::new(),
        flat_params: Vec::new(),
        nofloat: HashSet::new(),
        edits_applied: false,
    }
}

impl Combiner {
    fn add_channels(&mut self, input: &mut Input, filter: &ChannelFilter) -> Result<(), String> {
        let starts_with_digit = |name: &str| name.starts_with(|c: char| c.is_ascii_digit());
        let (card, label) = (input.card, &input.label);
        if starts_with_digit(label) {
            return Err(format!(
                "channel label '{label}' starts with a digit, which Combine refuses"
            ));
        }
        for (bin, &observation) in card.bins.iter().zip(&card.observation) {
            // combineCards.py:286, 301-334 filter on the label of a single-channel card and on the input channel
            // names of any other card.
            let new_bin = input.new_channel_name(bin);
            let filtered_name = if input.has_one_channel() {
                &new_bin
            } else {
                bin
            };
            if !filter.keeps(filtered_name) {
                continue;
            }
            if starts_with_digit(&new_bin) {
                return Err(format!(
                    "combined channel '{new_bin}' starts with a digit, which Combine refuses"
                ));
            }
            if self.out.bins.contains(&new_bin) {
                return Err(format!(
                    "duplicate channel name '{new_bin}' across input cards; supply distinct labels"
                ));
            }
            self.out.bins.push(new_bin.clone());
            self.out.observation.push(observation);
            input.bins.push((bin.clone(), new_bin));
        }
        Ok(())
    }

    /// Add the cells channel by channel, signals first, like combineCards.py.
    fn add_cells(&mut self, input: &mut Input) -> Result<(), String> {
        let card = input.card;
        let kind = |is_signal| if is_signal { "signal" } else { "background" };
        for (old_bin, new_bin) in &input.bins {
            for is_signal in [true, false] {
                for (cell, (bin, process)) in card.cells.iter().enumerate() {
                    if bin != old_bin || card.signals.contains(process) != is_signal {
                        continue;
                    }
                    let (was_signal, first_bin) = self
                        .process_kinds
                        .entry(process.clone())
                        .or_insert_with(|| (is_signal, new_bin.clone()));
                    if *was_signal != is_signal {
                        return Err(format!(
                            "process '{process}' is {} in channel '{new_bin}' and {} in channel '{first_bin}'",
                            kind(is_signal),
                            kind(*was_signal)
                        ));
                    }
                    if is_signal {
                        self.out.signals.insert(process.clone());
                    }
                    extend_new(&mut input.processes, [process.clone()]);
                    input.new_cells.insert(cell, self.out.cells.len());
                    self.out.cells.push((new_bin.clone(), process.clone()));
                    self.out.rates.push(card.rates[cell]);
                }
            }
        }
        Ok(())
    }

    fn add_shapes(&mut self, input: &Input, out_dir: Option<&Path>) {
        let lines = &input.card.shapes;
        for (old_bin, new_bin) in &input.bins {
            if lines.is_empty() {
                if self.has_shapes {
                    self.out.shapes.push(ShapesLine {
                        process: "*".into(),
                        channel: new_bin.clone(),
                        file: "FAKE".into(),
                        histogram: String::new(),
                        systematic: None,
                    });
                }
                continue;
            }
            let own: Vec<&ShapesLine> = lines.iter().filter(|l| l.channel == *old_bin).collect();
            let is_overridden = |line: &ShapesLine| own.iter().any(|l| l.process == line.process);
            let general = lines
                .iter()
                .filter(|l| l.channel == "*" && !is_overridden(l));
            for line in own.iter().copied().chain(general) {
                let in_channel = |text: &str| text.replace("$CHANNEL", old_bin);
                let file = rebase_shape_file(&in_channel(&line.file), &input.card.path, out_dir);
                let is_fake = file == "FAKE";
                self.out.shapes.push(ShapesLine {
                    process: line.process.clone(),
                    channel: new_bin.clone(),
                    file,
                    histogram: if is_fake {
                        String::new()
                    } else {
                        in_channel(&line.histogram)
                    },
                    systematic: line
                        .systematic
                        .as_ref()
                        .filter(|_| !is_fake)
                        .map(|name| in_channel(name)),
                });
            }
        }
    }

    fn add_rows(&mut self, input: &Input) -> Result<(), String> {
        let card = input.card;
        let new_cell = |cell: usize| input.new_cells.get(&cell).copied();
        for row in &card.lognormals {
            let merged = MergedSyst::LogNormal {
                flat: row.flat,
                effects: renumber(&row.effects, new_cell),
            };
            self.add_row(card, &row.name, merged)?;
        }
        for row in &card.gammas {
            let merged = MergedSyst::Gamma {
                n: row.n,
                alphas: renumber(&row.alphas, new_cell),
            };
            self.add_row(card, &row.name, merged)?;
        }
        for row in &card.shape_systs {
            let mut asym = HashMap::new();
            for &(cell, _) in &row.scales {
                let kappas = card.shape_opt_asym.get(&(row.name.clone(), cell));
                asym.extend(new_cell(cell).zip(kappas.copied()));
            }
            let merged = MergedSyst::Shape {
                kind: row.kind.clone(),
                scales: renumber(&row.scales, new_cell),
                asym,
            };
            self.add_row(card, &row.name, merged)?;
        }
        self.out.nofloat.extend(card.nofloat.iter().cloned());
        Ok(())
    }

    fn add_row(&mut self, card: &Datacard, name: &str, row: MergedSyst) -> Result<(), String> {
        let row = match self.rows.remove(name) {
            Some(earlier) => earlier
                .merge(row)
                .map_err(|e| format!("systematic '{name}' in '{}' has {e}", card.path))?,
            None => {
                self.row_names.push(name.to_string());
                row
            }
        };
        self.rows.insert(name.to_string(), row);
        Ok(())
    }

    /// Add the lines that define one parameter for the whole card. Two cards may share a name only if they agree.
    fn add_parameters(&mut self, card: &Datacard) -> Result<(), String> {
        let out = &mut self.out;
        let path = &card.path;
        for p in &card.params {
            let Some(earlier) = out.params.iter().find(|x| x.name == p.name) else {
                out.params.push(p.clone());
                continue;
            };
            // combineCards.py compares a value with itself here and never sees a conflict.
            let agree = floats_close(earlier.mean, p.mean)
                && floats_close(earlier.sigma_down, p.sigma_down)
                && floats_close(earlier.sigma_up, p.sigma_up)
                && ranges_close(earlier.range, p.range);
            if !agree {
                let values = |p: &Param| {
                    format!(
                        "({}, {}/{}, {:?})",
                        p.mean, p.sigma_down, p.sigma_up, p.range
                    )
                };
                return Err(format!(
                    "conflicting param definition for '{}' in '{path}': {} vs {}",
                    p.name,
                    values(earlier),
                    values(p)
                ));
            }
        }
        for (name, value, range) in &card.ext_args {
            let is_const = card.constants.contains(name) && !card.frozen_nuisances.contains(name);
            let Some(earlier) = out.ext_args.iter().find(|(n, ..)| n == name) else {
                out.ext_args.push((name.clone(), *value, *range));
                if is_const {
                    self.const_ext_args.insert(name.clone());
                    extend_new(&mut out.constants, [name.clone()]);
                }
                continue;
            };
            if !floats_close(earlier.1, *value)
                || !ranges_close(earlier.2, *range)
                || self.const_ext_args.contains(name) != is_const
            {
                return Err(format!(
                    "conflicting extArg definition for '{name}' in '{path}': value/range/const mismatch"
                ));
            }
        }
        extend_new(&mut out.flat_params, card.flat_params.iter().cloned());
        for d in &card.discretes {
            // The same rule as combineCards.py:297-301.
            if out.discretes.iter().any(|x| x.name == d.name) {
                return Err(format!(
                    "cannot correlate discrete nuisance '{}' across cards; rename it in one",
                    d.name
                ));
            }
            out.discretes.push(d.clone());
        }
        for c in &card.constrs {
            let Some(earlier) = out.constrs.iter().find(|x| x.name == c.name) else {
                out.constrs.push(c.clone());
                continue;
            };
            if earlier.formula != c.formula
                || earlier.args != c.args
                || !floats_close(earlier.delta, c.delta)
            {
                return Err(format!(
                    "conflicting constr definition for '{}' in '{path}'",
                    c.name
                ));
            }
        }
        for (name, members) in &card.groups {
            match out.groups.iter_mut().find(|(n, _)| n == name) {
                Some((_, earlier)) => extend_new(earlier, members.iter().cloned()),
                None => out.groups.push((name.clone(), members.clone())),
            }
        }
        let frozen = &card.frozen_nuisances;
        extend_new(&mut out.frozen_nuisances, frozen.iter().cloned());
        extend_new(&mut out.constants, frozen.iter().cloned());
        Ok(())
    }

    fn add_rate_params(&mut self, input: &Input) -> Result<(), String> {
        let out = &mut self.out;
        for rp in &input.card.rate_params {
            let targets = input.rewrite_targets(&rp.targets);
            match out.rate_params.iter_mut().find(|r| r.name == rp.name) {
                _ if targets.is_empty() => {}
                Some(earlier) => extend_new(&mut earlier.targets, targets),
                None => out.rate_params.push(RateParam {
                    targets,
                    ..rp.clone()
                }),
            }
        }
        for f in &input.card.formulas {
            let targets = input.rewrite_targets(&f.targets);
            match out.formulas.iter_mut().find(|x| x.name == f.name) {
                _ if targets.is_empty() => {}
                Some(earlier) if earlier.text != f.text || earlier.args != f.args => {
                    let text = |f: &RateFormula| format!("'{} ({})'", f.text, f.args.join(","));
                    return Err(format!(
                        "conflicting rateParam formula for '{}' in '{}': {} vs {}",
                        f.name,
                        input.card.path,
                        text(earlier),
                        text(f)
                    ));
                }
                Some(earlier) => extend_new(&mut earlier.targets, targets),
                None => out.formulas.push(RateFormula {
                    targets,
                    ..f.clone()
                }),
            }
        }
        Ok(())
    }

    /// Give each channel the last `autoMCStats` line that matches it, the one Combine uses.
    fn add_auto_mc_stats(&mut self, input: &Input) {
        for (old_bin, new_bin) in &input.bins {
            let mut lines = input.card.auto_mc_stats.iter().rev();
            if let Some(line) = lines.find(|a| datacard::matches(&a.channel, old_bin)) {
                self.out.auto_mc_stats.push(AutoMcStats {
                    channel: new_bin.clone(),
                    ..line.clone()
                });
            }
        }
    }

    fn add_edits(&mut self, input: &Input) {
        if input.card.edits_applied {
            return;
        }
        for edit in &input.card.nuisance_edits {
            let edit = input.rewrite_edit(edit);
            if edit.is_global_rename() {
                extend_new(&mut self.global_renames, [edit]);
            } else {
                extend_new(&mut self.out.nuisance_edits, [edit]);
            }
        }
    }

    fn finish(self, prune_unused: bool) -> Datacard {
        let mut out = self.out;
        out.nuisance_edits.extend(self.global_renames);
        out.edits_applied = out.nuisance_edits.is_empty();

        // Like combineCards.py:425 since PR #1238, drop a row only when all its entries are `-`: a row that acts on
        // a cell of rate zero stays. So does a row that a later edit may fill or needs to find.
        let edits = out.nuisance_edits.iter();
        let edited: HashSet<&str> = edits.flat_map(NuisanceEdit::mentioned_names).collect();
        let mut pruned: HashSet<String> = HashSet::new();
        let mut rows = self.rows;
        for name in self.row_names {
            let row = rows.remove(&name).expect("every listed row is stored");
            if prune_unused && row.is_empty() && !edited.contains(name.as_str()) {
                pruned.insert(name);
                continue;
            }
            out.systematics.push(name.clone());
            out.first_kinds.push(row.kind().to_string());
            match row {
                MergedSyst::LogNormal { flat, effects } => out.lognormals.push(LogNormal {
                    name,
                    effects,
                    flat,
                }),
                MergedSyst::Gamma { n, alphas } => out.gammas.push(Gamma { name, n, alphas }),
                MergedSyst::Shape { kind, scales, asym } => {
                    let asym = asym.into_iter();
                    out.shape_opt_asym
                        .extend(asym.map(|(cell, kappas)| ((name.clone(), cell), kappas)));
                    out.shape_systs.push(ShapeSyst { name, kind, scales });
                }
            }
        }
        for p in &out.params {
            if !out.systematics.contains(&p.name) {
                out.systematics.push(p.name.clone());
                out.first_kinds.push("param".into());
            }
        }
        if !pruned.is_empty() {
            for (_, members) in &mut out.groups {
                members.retain(|m| !pruned.contains(m));
            }
            out.groups.retain(|(_, members)| !members.is_empty());
            out.nofloat.retain(|n| !pruned.contains(n));
            out.frozen_nuisances.retain(|n| !pruned.contains(n));
            out.constants.retain(|n| !pruned.contains(n));
        }
        out.shapes
            .sort_by(|a, b| (&a.channel, &a.process).cmp(&(&b.channel, &b.process)));
        out.process_ids = standard_process_ids(&out.cells, &out.signals);
        out
    }
}

/// A line of columns: the label and each value padded to their widths.
fn aligned(label: &str, label_width: usize, values: &[String], widths: &[usize]) -> String {
    let mut line = format!("{label:<label_width$}");
    for (value, &width) in values.iter().zip(widths) {
        let _ = write!(line, "  {value:<width$}");
    }
    line
}

/// The rows of the systematics table as text, in the order of `card.systematics`: the name and kind, then one column
/// per cell.
fn table_rows(card: &Datacard) -> Vec<(String, Vec<String>)> {
    let mut places: HashMap<&str, usize> = HashMap::new();
    for (i, name) in card.systematics.iter().enumerate() {
        places.entry(name).or_insert(i);
    }
    let row = |name: &str, kind: &str, entries: Vec<(usize, String)>| {
        let nofloat = if card.nofloat.contains(name) {
            "[nofloat]"
        } else {
            ""
        };
        let mut columns = vec!["-".to_string(); card.cells.len()];
        for (cell, text) in entries {
            if let Some(column) = columns.get_mut(cell) {
                *column = text;
            }
        }
        let place = places.get(name).copied().unwrap_or(usize::MAX);
        (place, format!("{name}{nofloat}  {kind}"), columns)
    };
    let mut rows = Vec::new();
    for LogNormal {
        name,
        effects,
        flat,
    } in &card.lognormals
    {
        let entries = effects.iter();
        let entries = entries.map(|e| (e.cell, fmt_kappas(e.kappa_down, e.kappa_up)));
        rows.push(row(
            name,
            if *flat { "lnU" } else { "lnN" },
            entries.collect(),
        ));
    }
    for Gamma { name, n, alphas } in &card.gammas {
        let entries = alphas.iter().map(|&(cell, alpha)| (cell, fmt_num(alpha)));
        let kind = format!("gmN  {}", n.round() as i64);
        rows.push(row(name, &kind, entries.collect()));
    }
    for ShapeSyst { name, kind, scales } in &card.shape_systs {
        let entries = scales.iter().map(|&(cell, scale)| {
            match card.shape_opt_asym.get(&(name.clone(), cell)) {
                Some((down, up)) => (cell, format!("{}/{}", fmt_num(*down), fmt_num(*up))),
                None => (cell, fmt_num(scale)),
            }
        });
        rows.push(row(name, kind, entries.collect()));
    }
    rows.sort_by_key(|(place, ..)| *place);
    rows.into_iter()
        .map(|(_, title, columns)| (title, columns))
        .collect()
}

/// Serialize a [`Datacard`] into a clean, column-aligned Combine ASCII datacard string that
/// round-trips identically through [`crate::datacard::parse`] and Combine's `text2workspace.py`.
pub fn format_datacard(card: &Datacard) -> String {
    // Edits that were applied leave only their frozen parameters to repeat.
    let edits: Vec<String> = if card.edits_applied {
        let frozen = card.frozen_nuisances.iter();
        frozen
            .map(|n| format!("nuisance edit freeze {n}"))
            .collect()
    } else {
        card.nuisance_edits
            .iter()
            .map(NuisanceEdit::to_line)
            .collect()
    };
    let range_text = |range: Option<(f64, f64)>| match range {
        Some((lo, hi)) => format!(" [{},{}]", fmt_num(lo), fmt_num(hi)),
        None => String::new(),
    };
    let separator = "-".repeat(100);

    let jmax = match card.processes().len() {
        0 => "*".to_string(),
        n => (n - 1).to_string(),
    };
    let kmax = if edits.is_empty() {
        kmax(card).to_string()
    } else {
        "*".to_string()
    };
    let mut lines = vec![
        format!("imax {}  number of channels", card.bins.len()),
        format!("jmax {jmax}  number of backgrounds"),
        format!("kmax {kmax}  number of nuisance parameters"),
        separator.clone(),
    ];

    if !card.shapes.is_empty() {
        let width = |len: fn(&ShapesLine) -> usize| card.shapes.iter().map(len).max().unwrap_or(1);
        let (process_width, channel_width) =
            (width(|s| s.process.len()), width(|s| s.channel.len()));
        for s in &card.shapes {
            let mut line = format!(
                "shapes {:<process_width$} {:<channel_width$} {}",
                s.process, s.channel, s.file
            );
            if s.file != "FAKE" {
                for histogram in [Some(&s.histogram), s.systematic.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    line.push(' ');
                    line.push_str(histogram);
                }
            }
            lines.push(line);
        }
        lines.push(separator.clone());
    }

    let observations: Vec<String> = card.observation.iter().map(|&v| fmt_num(v)).collect();
    let widths: Vec<usize> = card
        .bins
        .iter()
        .zip(&observations)
        .map(|(bin, observation)| bin.len().max(observation.len()).max(5))
        .collect();
    lines.push(aligned("bin", 12, &card.bins, &widths));
    lines.push(aligned("observation", 12, &observations, &widths));
    lines.push(separator.clone());

    let (cell_bins, cell_processes): (Vec<String>, Vec<String>) =
        card.cells.iter().cloned().unzip();
    let ids: Vec<String> = process_ids(card).iter().map(i64::to_string).collect();
    let rates: Vec<String> = card.rates.iter().map(|&r| fmt_num(r)).collect();
    let head = [
        ("bin", cell_bins),
        ("process", cell_processes),
        ("process", ids),
        ("rate", rates),
    ];
    let rows = table_rows(card);
    let title_width = rows.iter().map(|(title, _)| title.len()).max();
    let title_width = title_width.unwrap_or(0).max(10);
    let mut widths = vec![4; card.cells.len()];
    let columns = head.iter().map(|(_, columns)| columns);
    for columns in columns.chain(rows.iter().map(|(_, columns)| columns)) {
        for (width, text) in widths.iter_mut().zip(columns) {
            *width = text.len().max(*width);
        }
    }
    for (title, columns) in &head {
        lines.push(aligned(title, title_width, columns, &widths));
    }
    lines.push(separator);
    for (title, columns) in &rows {
        lines.push(aligned(title, title_width, columns, &widths));
    }

    for p in &card.params {
        let sigma = if floats_close(p.sigma_down, p.sigma_up) {
            fmt_num(p.sigma_up)
        } else {
            format!("-{}/+{}", fmt_num(p.sigma_down), fmt_num(p.sigma_up))
        };
        let (mean, range) = (fmt_num(p.mean), range_text(p.range));
        lines.push(format!("{} param {mean} {sigma}{range}", p.name));
    }
    for name in &card.flat_params {
        lines.push(format!("{name} flatParam"));
    }
    // Combine (PR #1047) needs the numeric `rateParam` lines first, then `extArg`, then the formulas that use both.
    for rp in &card.rate_params {
        let (initial, range) = (fmt_num(rp.initial), range_text(rp.bounds));
        for (bin, process) in &rp.targets {
            lines.push(format!(
                "{} rateParam {bin} {process} {initial}{range}",
                rp.name
            ));
        }
    }
    for d in &card.discretes {
        lines.push(format!("{} discrete", d.name));
    }
    for (name, value, range) in &card.ext_args {
        let is_const = card.constants.contains(name) && !card.frozen_nuisances.contains(name);
        let end = match range {
            None if is_const => " [const]".to_string(),
            range => range_text(*range),
        };
        lines.push(format!("{name} extArg {}{end}", fmt_num(*value)));
    }
    for f in &card.formulas {
        let args = f.args.join(",");
        for (bin, process) in &f.targets {
            lines.push(format!(
                "{} rateParam {bin} {process} {} {args}",
                f.name, f.text
            ));
        }
    }
    for c in &card.constrs {
        let mut words = vec![c.name.clone(), "constr".into(), c.formula.clone()];
        if !c.args.is_empty() {
            words.push(c.args.join(","));
        }
        words.push(fmt_num(c.delta));
        lines.push(words.join(" "));
    }
    for (name, members) in &card.groups {
        if !members.is_empty() {
            lines.push(format!("{name} group = {}", members.join(" ")));
        }
    }
    for a in &card.auto_mc_stats {
        lines.push(format!(
            "{} autoMCStats {} {} {}",
            a.channel,
            fmt_num(a.threshold),
            u8::from(a.include_signal),
            a.hist_mode
        ));
    }
    lines.extend(edits);
    lines.join("\n") + "\n"
}
