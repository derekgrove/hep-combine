//! Combine `nuisance edit` AST and execution engine (`NuisanceModifier.py` semantics).
//!
//! Supports all 8 Combine `nuisance edit` commands with full-string regex matching (`^(?:pattern)$`,
//! matching Combine v7.0.13+ `fullmatch`):
//! - `add <proc> <ch> <name> <pdf> <val> [options]` (`lnN`, `lnU`, `shape*`, `gmN`; options `addq`, `overwrite`, `ifexists`, `unif`)
//! - `drop <proc> <ch> <name> [ifexists]`
//! - `rename <oldname> <newname> [ifexists]` (global) and `rename <proc> <ch> <oldname> <newname> [ifexists]` (local/split/merge)
//! - `changepdf <name> <newpdf> [options]`
//! - `merge <proc> <ch> <name1> <name2> [ifexists]` (log-quadrature combination)
//! - `split <proc> <ch> <oldname> <newname1> <newname2> <val1> [<val2>] [ifexists]` (explicit values or quadrature fraction)
//! - `freeze <pattern> [ifexists]` (searches all parameter containers, fixing Combine's short-circuit bug)
//! - `flip <proc> <ch> <name> [p2n|n2p|ifexists]` (inverts `kappa_down`/`kappa_up` to `1/kappa` using
//!   Combine's `NuisanceModifier.py::doFlipNuisance` `kappaLow < 1` / `kappaLow > 1` rule for `p2n`/`n2p`;
//!   unconditional flip when neither `p2n`/`n2p` is passed and `shape` Up/Down flip via `flipped_shapes`
//!   are supported as documented extensions)

use regex::Regex;

use super::table::{find, has, is_symmetric, position, put, Entry, Row};
use crate::datacard::{
    matches, Datacard, DatacardError, Effect, Gamma, LogNormal, Param, RateParam, ShapeSyst,
};

/// A single parsed `nuisance edit ...` directive.
#[derive(Debug, Clone, PartialEq)]
pub enum NuisanceEdit {
    /// `nuisance edit add <process> <channel> <name> <pdf> [<gmN_N>] <value> [options...]`
    Add {
        process: String,
        channel: String,
        name: String,
        pdf: String,
        /// Optional control-region event count `N` when `pdf == "gmN"`.
        gm_n: Option<f64>,
        value: String,
        options: Vec<String>,
    },
    /// `nuisance edit drop <process> <channel> <name> [options...]`
    Drop {
        process: String,
        channel: String,
        name: String,
        options: Vec<String>,
    },
    /// `nuisance edit rename <oldname> <newname> [ifexists]` (when `process`/`channel` are `None`)
    /// or `nuisance edit rename <process> <channel> <oldname> <newname> [options...]` (local).
    Rename {
        process: Option<String>,
        channel: Option<String>,
        old_name: String,
        new_name: String,
        options: Vec<String>,
    },
    /// `nuisance edit changepdf <name> <newpdf> [options...]`
    ChangePdf {
        name: String,
        new_pdf: String,
        options: Vec<String>,
    },
    /// `nuisance edit merge <process> <channel> <name1> <name2> [options...]`
    Merge {
        process: String,
        channel: String,
        name1: String,
        name2: String,
        options: Vec<String>,
    },
    /// `nuisance edit split <process> <channel> <oldname> <newname1> <newname2> <value1> [<value2>] [options...]`
    Split {
        process: String,
        channel: String,
        old_name: String,
        new_name1: String,
        new_name2: String,
        value1: String,
        value2: Option<String>,
        options: Vec<String>,
    },
    /// `nuisance edit freeze <name_pattern> [ifexists]`
    Freeze { name: String, options: Vec<String> },
    /// `nuisance edit flip <process> <channel> <name> [p2n|n2p|ifexists]`
    Flip {
        process: String,
        channel: String,
        name: String,
        options: Vec<String>,
    },
}

impl NuisanceEdit {
    /// Whether this edit is a global (non-channel-scoped) rename.
    pub fn is_global_rename(&self) -> bool {
        matches!(
            self,
            NuisanceEdit::Rename {
                process: None,
                channel: None,
                ..
            }
        )
    }

    /// Names of nuisances that this directive may create or populate (used by validation and pruning).
    pub fn created_names(&self) -> Vec<&str> {
        match self {
            NuisanceEdit::Add { name, .. } => vec![name],
            NuisanceEdit::Rename { new_name, .. } => vec![new_name],
            NuisanceEdit::Merge { name1, .. } => vec![name1],
            NuisanceEdit::Split {
                new_name1,
                new_name2,
                ..
            } => vec![new_name1, new_name2],
            _ => Vec::new(),
        }
    }

    /// Every nuisance name or name pattern that this directive mentions.
    pub(super) fn mentioned_names(&self) -> Vec<&str> {
        match self {
            NuisanceEdit::Add { name, .. }
            | NuisanceEdit::Drop { name, .. }
            | NuisanceEdit::ChangePdf { name, .. }
            | NuisanceEdit::Freeze { name, .. }
            | NuisanceEdit::Flip { name, .. } => vec![name],
            NuisanceEdit::Rename {
                old_name, new_name, ..
            } => vec![old_name, new_name],
            NuisanceEdit::Merge { name1, name2, .. } => vec![name1, name2],
            NuisanceEdit::Split {
                old_name,
                new_name1,
                new_name2,
                ..
            } => vec![old_name, new_name1, new_name2],
        }
    }

    /// Format this directive back to a valid Combine `nuisance edit ...` datacard line.
    pub fn to_line(&self) -> String {
        let count;
        let (command, words, options): (&str, Vec<&str>, &[String]) = match self {
            NuisanceEdit::Add {
                process,
                channel,
                name,
                pdf,
                gm_n,
                value,
                options,
            } => {
                let mut words: Vec<&str> = vec![process, channel, name, pdf];
                if let Some(n) = gm_n {
                    count = (n.round() as i64).to_string();
                    words.push(&count);
                }
                words.push(value);
                ("add", words, options)
            }
            NuisanceEdit::Drop {
                process,
                channel,
                name,
                options,
            } => ("drop", vec![process, channel, name], options),
            NuisanceEdit::Rename {
                process,
                channel,
                old_name,
                new_name,
                options,
            } => {
                let mut words: Vec<&str> = Vec::new();
                if let (Some(process), Some(channel)) = (process, channel) {
                    words.extend([process.as_str(), channel]);
                }
                words.extend([old_name.as_str(), new_name]);
                ("rename", words, options)
            }
            NuisanceEdit::ChangePdf {
                name,
                new_pdf,
                options,
            } => ("changepdf", vec![name, new_pdf], options),
            NuisanceEdit::Merge {
                process,
                channel,
                name1,
                name2,
                options,
            } => ("merge", vec![process, channel, name1, name2], options),
            NuisanceEdit::Split {
                process,
                channel,
                old_name,
                new_name1,
                new_name2,
                value1,
                value2,
                options,
            } => {
                let mut words: Vec<&str> =
                    vec![process, channel, old_name, new_name1, new_name2, value1];
                words.extend(value2.as_deref());
                ("split", words, options)
            }
            NuisanceEdit::Freeze { name, options } => ("freeze", vec![name], options),
            NuisanceEdit::Flip {
                process,
                channel,
                name,
                options,
            } => ("flip", vec![process, channel, name], options),
        };
        let mut line = format!("nuisance edit {command}");
        for word in words.into_iter().chain(options.iter().map(String::as_str)) {
            line.push(' ');
            line.push_str(word);
        }
        line
    }
}

fn fail<T>(message: impl Into<String>) -> Result<T, DatacardError> {
    Err(DatacardError(message.into()))
}

/// Escape literal `+` characters in channel patterns (like CMS channel names `e+mu` or `tau+`),
/// while preserving regex quantifiers (`+` after `.`, `]`, `)`, or `\d`/`\w`/`\s` and already-escaped `\+`).
fn escape_channel_plus(pattern: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        let is_quantifier = matches!(
            chars[..i],
            [.., '.' | ']' | ')' | '\\'] | [.., '\\', 'd' | 'D' | 'w' | 'W' | 's' | 'S']
        );
        if c == '+' && !is_quantifier {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Compile a Combine full-string regex (`^(?:pattern)$`), ensuring `procA` never matches `procAB`.
pub(crate) fn compile_fullmatch(pattern: &str, is_channel: bool) -> Result<Regex, DatacardError> {
    let anchored = if is_channel {
        format!("^(?:{})$", escape_channel_plus(pattern))
    } else {
        format!("^(?:{pattern})$")
    };
    Regex::new(&anchored)
        .map_err(|e| DatacardError(format!("nuisance edit: invalid regex '{pattern}': {e}")))
}

/// A channel and a process (or a pattern for each) that a `rateParam` acts on.
type Target = (String, String);

/// The cells of a card that a directive's process and channel patterns pick out (`None` stands for `*`).
struct Scope {
    process: Option<Regex>,
    channel: Option<Regex>,
}

impl Scope {
    fn new(process: &str, channel: &str) -> Result<Self, DatacardError> {
        let compile = |pattern: &str, is_channel| match pattern {
            "*" => Ok(None),
            _ => compile_fullmatch(pattern, is_channel).map(Some),
        };
        Ok(Scope {
            process: compile(process, false)?,
            channel: compile(channel, true)?,
        })
    }

    fn has_channel(&self, bin: &str) -> bool {
        self.channel.as_ref().is_none_or(|re| re.is_match(bin))
    }

    fn has_process(&self, process: &str) -> bool {
        self.process.as_ref().is_none_or(|re| re.is_match(process))
    }

    fn contains(&self, (bin, process): &(String, String)) -> bool {
        self.has_channel(bin) && self.has_process(process)
    }

    /// The indices of the cells in scope.
    fn cells(&self, card: &Datacard) -> Vec<usize> {
        (0..card.cells.len())
            .filter(|&i| self.contains(&card.cells[i]))
            .collect()
    }

    /// Whether the card has any cell in scope.
    fn found(&self, card: &Datacard) -> bool {
        card.cells.iter().any(|cell| self.contains(cell))
    }

    /// Take the entries in scope out of a row.
    fn take<E: Entry>(&self, cells: &[(String, String)], entries: &mut Vec<E>) -> Vec<E> {
        entries
            .extract_if(.., |entry| self.contains(&cells[entry.cell()]))
            .collect()
    }

    /// Split `rateParam` targets into those outside and those inside the scope. A target whose cells fall on both
    /// sides is replaced by its cells.
    fn split_targets(&self, cells: &[Target], targets: &[Target]) -> (Vec<Target>, Vec<Target>) {
        let (mut outside, mut inside) = (Vec::new(), Vec::new());
        for target in targets {
            let (taken, left): (Vec<_>, Vec<_>) = cells
                .iter()
                .filter(|(bin, process)| matches(&target.0, bin) && matches(&target.1, process))
                .partition(|cell| self.contains(cell));
            if taken.is_empty() {
                outside.push(target.clone());
                continue;
            }
            extend_new(&mut inside, taken.into_iter().cloned());
            extend_new(&mut outside, left.into_iter().cloned());
        }
        (outside, inside)
    }
}

/// Append the items that `list` does not hold yet.
pub(super) fn extend_new<T: PartialEq>(list: &mut Vec<T>, items: impl IntoIterator<Item = T>) {
    for item in items {
        if !list.contains(&item) {
            list.push(item);
        }
    }
}

fn is_edit_option(word: &str) -> bool {
    matches!(
        word,
        "ifexists" | "overwrite" | "addq" | "unif" | "p2n" | "n2p"
    )
}

/// Parse a `nuisance edit ...` line (full text line, comments already stripped).
pub fn parse_edit(line: &str, place: &str) -> Result<NuisanceEdit, DatacardError> {
    let words: Vec<&str> = line.split_whitespace().collect();
    parse_edit_words(&words, place)
}

/// Parse a `nuisance edit ...` directive from already-tokenized words (`words[1] == "edit"`).
pub fn parse_edit_words(words: &[&str], place: &str) -> Result<NuisanceEdit, DatacardError> {
    let [_, "edit", command, args @ ..] = words else {
        return fail(format!("{place}: expected 'nuisance edit <command> ...'"));
    };
    let directive = format!("{place}: nuisance edit {command}");
    let requires = |usage: &str| fail(format!("{directive} requires {usage}"));
    let word = |i: usize| args[i].to_string();
    let words_from = |i: usize| args[i..].iter().map(|s| s.to_string()).collect();
    // A pattern that does not compile is an error of the card, not of the first use.
    let check_scope = || Scope::new(args[0], args[1]).map(drop);
    let check_name = |i: usize| compile_fullmatch(args[i], false).map(drop);

    match *command {
        "add" => {
            if args.len() < 5 {
                return requires("<process> <channel> <name> <pdf> <value> [options]");
            }
            let pdf = args[3];
            if !matches!(pdf, "lnN" | "lnU" | "gmN") && !pdf.starts_with("shape") {
                return fail(format!("{directive}: unsupported pdf '{pdf}'"));
            }
            check_scope()?;
            let count = match args[4].parse::<i64>() {
                Ok(n) if pdf == "gmN" && args.len() >= 6 && !is_edit_option(args[5]) => Some(n),
                _ => None,
            };
            if let Some(n) = count.filter(|&n| n < 0) {
                return fail(format!("{directive} gmN: N must be >= 0, got {n}"));
            }
            let value_at = if count.is_some() { 5 } else { 4 };
            check_value(pdf, args[value_at], place)?;
            Ok(NuisanceEdit::Add {
                process: word(0),
                channel: word(1),
                name: word(2),
                pdf: word(3),
                gm_n: count.map(|n| n as f64),
                value: word(value_at),
                options: words_from(value_at + 1),
            })
        }
        "drop" => {
            if args.len() < 3 {
                return requires("<process> <channel> <name> [ifexists]");
            }
            check_scope()?;
            check_name(2)?;
            Ok(NuisanceEdit::Drop {
                process: word(0),
                channel: word(1),
                name: word(2),
                options: words_from(3),
            })
        }
        "rename" => match args {
            [_, _] | [_, _, "ifexists"] => Ok(NuisanceEdit::Rename {
                process: None,
                channel: None,
                old_name: word(0),
                new_name: word(1),
                options: words_from(2),
            }),
            [_, _, _, _, ..] => {
                check_scope()?;
                Ok(NuisanceEdit::Rename {
                    process: Some(word(0)),
                    channel: Some(word(1)),
                    old_name: word(2),
                    new_name: word(3),
                    options: words_from(4),
                })
            }
            _ => requires(
                "<oldname> <newname> or <process> <channel> <oldname> <newname> [ifexists]",
            ),
        },
        "changepdf" => {
            if args.len() < 2 {
                return requires("<name> <newpdf>");
            }
            check_name(0)?;
            check_new_pdf(args[1], &directive)?;
            Ok(NuisanceEdit::ChangePdf {
                name: word(0),
                new_pdf: word(1),
                options: words_from(2),
            })
        }
        "merge" => {
            if args.len() < 4 {
                return requires("<process> <channel> <name1> <name2> [ifexists]");
            }
            check_scope()?;
            check_name(3)?;
            Ok(NuisanceEdit::Merge {
                process: word(0),
                channel: word(1),
                name1: word(2),
                name2: word(3),
                options: words_from(4),
            })
        }
        "split" => {
            if args.len() < 6 {
                return requires("<process> <channel> <oldname> <newname1> <newname2> <val1> [<val2>] [ifexists]");
            }
            check_scope()?;
            check_name(2)?;
            let value2 = args.get(6).filter(|word| !is_edit_option(word));
            Ok(NuisanceEdit::Split {
                process: word(0),
                channel: word(1),
                old_name: word(2),
                new_name1: word(3),
                new_name2: word(4),
                value1: word(5),
                value2: value2.map(|value| value.to_string()),
                options: words_from(if value2.is_some() { 7 } else { 6 }),
            })
        }
        "freeze" => {
            if args.is_empty() || args.len() > 2 {
                return requires("<name_pattern> [ifexists]");
            }
            check_name(0)?;
            Ok(NuisanceEdit::Freeze {
                name: word(0),
                options: words_from(1),
            })
        }
        "flip" => {
            if args.len() < 3 {
                return requires("<process> <channel> <name> [p2n|n2p|ifexists]");
            }
            check_scope()?;
            check_name(2)?;
            let is_known = |option: &str| matches!(option, "p2n" | "n2p" | "ifexists");
            if let Some(option) = args[3..].iter().find(|option| !is_known(option)) {
                return fail(format!("{directive}: unknown option '{option}'"));
            }
            Ok(NuisanceEdit::Flip {
                process: word(0),
                channel: word(1),
                name: word(2),
                options: words_from(3),
            })
        }
        other => fail(format!("{place}: unknown nuisance edit command '{other}'")),
    }
}

/// `changepdf` can turn a systematic into any pdf but `gmN`, which would need an event count.
fn check_new_pdf(pdf: &str, directive: &str) -> Result<(), DatacardError> {
    if matches!(pdf, "lnN" | "lnU") || pdf.starts_with("shape") {
        Ok(())
    } else {
        fail(format!("{directive}: unsupported target pdf '{pdf}'"))
    }
}

fn check_value(pdf: &str, value: &str, place: &str) -> Result<(), DatacardError> {
    if value == "-" {
        return Ok(());
    }
    if matches!(pdf, "lnN" | "lnU") || (pdf.contains('?') && value.contains('/')) {
        return parse_lnn_value(value, place).map(drop);
    }
    if value.parse().is_ok_and(|x: f64| x.is_finite() && x >= 0.0) {
        return Ok(());
    }
    let what = if pdf == "gmN" { "alpha" } else { "value" };
    fail(format!("{place}: {pdf} {what} must be >= 0, got '{value}'"))
}

/// Parse an lnN/lnU value (`-`, `0`, `1` -> `None`; `k` -> `Some((1/k, k))`; `lo/hi` -> `Some((lo, hi))`).
fn parse_lnn_value(text: &str, place: &str) -> Result<Option<(f64, f64)>, DatacardError> {
    if !text.is_empty() && text.chars().all(|c| c == '-') {
        return Ok(None);
    }
    let number = |s: &str| s.parse().ok().filter(|x: &f64| x.is_finite());
    if let Some((down, up)) = text.split_once('/') {
        return match (number(down), number(up)) {
            (Some(down), Some(up)) if down > 0.0 && up > 0.0 => Ok(Some((down, up))),
            _ => fail(format!("{place}: lnN kappas must be > 0, got '{text}'")),
        };
    }
    match number(text) {
        None => fail(format!("{place}: expected a number, got '{text}'")),
        Some(k) if k == 0.0 || k == 1.0 => Ok(None),
        Some(k) if k < 0.0 => fail(format!("{place}: lnN kappa must be > 0, got '{text}'")),
        Some(k) => Ok(Some((1.0 / k, k))),
    }
}

/// Combine the effects of two nuisances on one cell in log-quadrature (exact `NuisanceModifier.py::quadratureAdd`).
fn quadrature_add(a: Effect, b: Effect, context: &str) -> Result<Effect, DatacardError> {
    let add = |a: f64, b: f64| {
        if a == 1.0 {
            return Ok(b);
        }
        if b == 1.0 {
            return Ok(a);
        }
        let (log_a, log_b) = (a.ln(), b.ln());
        if log_a * log_b < 0.0 {
            return fail(format!(
                "cannot add in quadrature nuisances with values {a} and {b} going in opposite directions ({context})"
            ));
        }
        let size = log_a.abs().hypot(log_b.abs()).exp();
        Ok(if log_a >= 0.0 { size } else { 1.0 / size })
    };
    Ok(Effect {
        cell: a.cell,
        kappa_down: add(a.kappa_down, b.kappa_down)?,
        kappa_up: add(a.kappa_up, b.kappa_up)?,
    })
}

fn has_opt(options: &[String], opt: &str) -> bool {
    options.iter().any(|o| o == opt)
}

fn lnn_kind(flat: bool) -> &'static str {
    if flat {
        "lnU"
    } else {
        "lnN"
    }
}

/// List a systematic among the card's names, unless it is listed already.
fn record_systematic(card: &mut Datacard, name: &str, kind: &str) {
    if !card.systematics.iter().any(|s| s == name) {
        card.systematics.push(name.to_string());
        card.first_kinds.push(kind.to_string());
    }
}

/// Give the `lnN` row called `name` these effects, creating the row if needed.
fn put_effects(card: &mut Datacard, name: &str, effects: Vec<Effect>, flat: bool) {
    match card.lognormals.iter_mut().find(|row| row.name == name) {
        Some(row) => put(&mut row.effects, effects),
        None => card.lognormals.push(LogNormal {
            name: name.to_string(),
            effects,
            flat,
        }),
    }
    record_systematic(card, name, lnn_kind(flat));
}

/// Give the `shape*` row called `name` these scales, creating the row if needed.
fn put_scales(card: &mut Datacard, name: &str, scales: Vec<(usize, f64)>, kind: &str) {
    match card.shape_systs.iter_mut().find(|row| row.name == name) {
        Some(row) => put(&mut row.scales, scales),
        None => card.shape_systs.push(ShapeSyst {
            name: name.to_string(),
            kind: kind.to_string(),
            scales,
        }),
    }
    record_systematic(card, name, kind);
}

/// Take the entries in scope out of every row that `is_wanted` by name; the index and the entries of each row that
/// had any.
fn take_from_rows<R: Row>(
    rows: &mut [R],
    cells: &[(String, String)],
    scope: &Scope,
    is_wanted: impl Fn(&str) -> bool,
) -> Vec<(usize, Vec<R::Entry>)> {
    rows.iter_mut()
        .enumerate()
        .filter(|(_, row)| is_wanted(row.name()))
        .map(|(i, row)| (i, scope.take(cells, row.entries_mut())))
        .filter(|(_, taken)| !taken.is_empty())
        .collect()
}

/// Remove the rows without entries and return their names.
fn remove_empty_rows<R: Row>(rows: &mut Vec<R>) -> Vec<String> {
    rows.extract_if(.., |row| row.entries().is_empty())
        .map(|row| row.name().to_string())
        .collect()
}

/// The key of a card's notes on the templates of a shape systematic in one cell.
fn template_key(card: &Datacard, name: &str, cell: usize) -> (String, String, String) {
    let (bin, process) = &card.cells[cell];
    (name.to_string(), bin.clone(), process.clone())
}

/// Let `new` use the templates of `old` in a cell, with their asymmetric `shape?` effect and flip.
fn move_templates(card: &mut Datacard, old: &str, new: &str, cell: usize) {
    let (old_key, new_key) = (template_key(card, old, cell), template_key(card, new, cell));
    let stored_as = card.shape_rename_map.remove(&old_key);
    card.shape_rename_map.insert(
        new_key.clone(),
        stored_as.unwrap_or_else(|| old.to_string()),
    );
    if card.flipped_shapes.remove(&old_key) {
        card.flipped_shapes.insert(new_key);
    }
    if let Some(kappas) = card.shape_opt_asym.remove(&(old.to_string(), cell)) {
        card.shape_opt_asym.insert((new.to_string(), cell), kappas);
    }
}

fn name_exists_in_card(card: &Datacard, name: &str) -> bool {
    has(&card.lognormals, name)
        || has(&card.shape_systs, name)
        || has(&card.gammas, name)
        || card.params.iter().any(|p| p.name == name)
        || card.rate_params.iter().any(|r| r.name == name)
        || card.formulas.iter().any(|f| f.name == name)
        || card.ext_args.iter().any(|(n, ..)| n == name)
        || card.flat_params.iter().any(|n| n == name)
        || card.discretes.iter().any(|d| d.name == name)
}

/// Forget a name that no line of the card defines any more.
fn cleanup_removed_name(card: &mut Datacard, name: &str) {
    if name_exists_in_card(card, name) {
        return;
    }
    if let Some(pos) = card.systematics.iter().position(|s| s == name) {
        card.systematics.remove(pos);
        card.first_kinds.remove(pos);
    }
    card.nofloat.remove(name);
    card.frozen_nuisances.retain(|n| n != name);
    card.constants.retain(|n| n != name);
    for (_, members) in &mut card.groups {
        members.retain(|m| m != name);
    }
}

/// Put `new` in the place of `old` in every list of names that holds `old`, or beside it with `keep_old`.
fn rename_in_lists(card: &mut Datacard, old: &str, new: &str, keep_old: bool) {
    let groups = card.groups.iter_mut().map(|(_, members)| members);
    for names in groups.chain([&mut card.frozen_nuisances, &mut card.constants]) {
        let Some(at) = names.iter().position(|n| n == old) else {
            continue;
        };
        let has_new = names.iter().any(|n| n == new);
        if keep_old {
            if !has_new {
                names.push(new.to_string());
            }
            continue;
        }
        if !has_new {
            names[at] = new.to_string();
        }
        names.retain(|n| n != old);
    }
}

/// Apply all recorded `card.nuisance_edits` in order to `card`, setting `card.edits_applied = true`.
pub fn apply_edits(card: &mut Datacard) -> Result<(), DatacardError> {
    for edit in &card.nuisance_edits.clone() {
        apply_edit(card, edit)?;
    }
    card.edits_applied = true;
    Ok(())
}

/// Apply a single [`NuisanceEdit`] to `card` in place.
pub fn apply_edit(card: &mut Datacard, edit: &NuisanceEdit) -> Result<(), DatacardError> {
    match edit {
        NuisanceEdit::Add {
            process,
            channel,
            name,
            pdf,
            gm_n,
            value,
            options,
        } => {
            let scope = Scope::new(process, channel)?;
            let pdf = match pdf.as_str() {
                "lnN" if has_opt(options, "unif") => "lnU",
                "shape" if has_opt(options, "unif") => "shapeU",
                other => other,
            };
            match pdf {
                "lnN" | "lnU" => add_lognormal(card, &scope, name, pdf, value, options),
                "gmN" => add_gamma(card, &scope, name, *gm_n, value, options),
                _ if pdf.starts_with("shape") => add_shape(card, &scope, name, pdf, value, options),
                _ => fail(format!("nuisance edit add: unsupported pdf '{pdf}'")),
            }
        }
        NuisanceEdit::Drop {
            process,
            channel,
            name,
            options,
        } => apply_drop(card, process, channel, name, options),
        NuisanceEdit::Rename {
            old_name, new_name, ..
        } if old_name == new_name => Ok(()),
        NuisanceEdit::Rename {
            process,
            channel,
            old_name,
            new_name,
            options,
        } => {
            let ifexists = has_opt(options, "ifexists");
            let is_global = process.is_none() && channel.is_none();
            if !check_rename(card, old_name, new_name, is_global, ifexists)? {
                return Ok(());
            }
            match (process, channel) {
                (None, None) => {
                    rename_everywhere(card, old_name, new_name);
                    Ok(())
                }
                (Some(process), Some(channel)) => {
                    rename_in_scope(card, process, channel, old_name, new_name, ifexists)
                }
                _ => fail(format!(
                    "nuisance edit rename '{old_name}' -> '{new_name}': local rename requires both process and channel patterns"
                )),
            }
        }
        NuisanceEdit::ChangePdf { name, new_pdf, .. } => apply_changepdf(card, name, new_pdf),
        NuisanceEdit::Merge {
            process,
            channel,
            name1,
            name2,
            options,
        } => apply_merge(card, process, channel, name1, name2, options),
        NuisanceEdit::Split {
            process,
            channel,
            old_name,
            new_name1,
            new_name2,
            value1,
            value2,
            options,
        } => {
            let scope = Scope::new(process, channel)?;
            let old_names = compile_fullmatch(old_name, false)?;
            let is_old = |name: &str| old_names.is_match(name);
            let found = scope.found(card)
                && (card.lognormals.iter().any(|row| is_old(&row.name))
                    || card.shape_systs.iter().any(|row| is_old(&row.name)));
            if !found && channel != "*" {
                return found_nothing(
                    options,
                    format!("nuisance edit split {process} {channel} {old_name}"),
                );
            }
            let shares = Shares::new(value1, value2.as_deref())?;
            split_effects(card, &scope, is_old, [new_name1, new_name2], &shares)?;
            split_scales(card, &scope, is_old, [new_name1, new_name2], &shares)?;
            let mut removed = remove_empty_rows(&mut card.lognormals);
            removed.extend(remove_empty_rows(&mut card.shape_systs));
            for name in &removed {
                cleanup_removed_name(card, name);
            }
            Ok(())
        }
        NuisanceEdit::Freeze { name, options } => apply_freeze(card, name, options),
        NuisanceEdit::Flip {
            process,
            channel,
            name,
            options,
        } => apply_flip(card, process, channel, name, options),
    }
}

/// The end of a directive that matched nothing: an error unless `ifexists` was given.
fn found_nothing(options: &[String], directive: String) -> Result<(), DatacardError> {
    if has_opt(options, "ifexists") {
        return Ok(());
    }
    fail(format!(
        "{directive}: found nothing (pass 'ifexists' to allow)"
    ))
}

fn add_lognormal(
    card: &mut Datacard,
    scope: &Scope,
    name: &str,
    pdf: &str,
    value: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let flat = pdf == "lnU";
    if has(&card.shape_systs, name) || has(&card.gammas, name) {
        return fail(format!(
            "nuisance edit add: cannot add '{name}' with pdf '{pdf}' as it already exists with a different pdf"
        ));
    }
    let row = find(&card.lognormals, name);
    if row.is_some_and(|row| row.flat != flat) {
        return fail(format!(
            "nuisance edit add: cannot add '{name}' with pdf '{pdf}' as it already exists as '{}'",
            lnn_kind(!flat)
        ));
    }
    let Some((kappa_down, kappa_up)) = parse_lnn_value(value, "nuisance edit add")? else {
        return Ok(());
    };
    let old_effects = row.map_or(&[][..], |row| &row.effects);
    let mut effects = Vec::new();
    for cell in scope.cells(card) {
        let (b, p) = &card.cells[cell];
        let context = format!("nuisance edit add {name} on ({b}, {p})");
        let new = Effect {
            cell,
            kappa_down,
            kappa_up,
        };
        effects.push(match old_effects.iter().find(|e| e.cell == cell) {
            Some(&old) if has_opt(options, "addq") => quadrature_add(old, new, &context)?,
            Some(_) if !has_opt(options, "overwrite") => {
                return fail(format!(
                    "{context}: cell already has an effect and neither 'addq' nor 'overwrite' was specified"
                ));
            }
            _ => new,
        });
    }
    if !effects.is_empty() {
        put_effects(card, name, effects, flat);
    }
    Ok(())
}

fn add_shape(
    card: &mut Datacard,
    scope: &Scope,
    name: &str,
    pdf: &str,
    value: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    if has(&card.lognormals, name) || has(&card.gammas, name) {
        return fail(format!(
            "nuisance edit add: cannot add '{name}' with pdf '{pdf}' as it already exists with a different pdf"
        ));
    }
    let row = find(&card.shape_systs, name);
    if let Some(row) = row.filter(|row| row.kind != pdf) {
        return fail(format!(
            "nuisance edit add: cannot add '{name}' with pdf '{pdf}' as it already exists as '{}'",
            row.kind
        ));
    }
    if value == "-" {
        return Ok(());
    }
    let kappas = if pdf.contains('?') && value.contains('/') {
        parse_lnn_value(value, "nuisance edit add")?
    } else {
        None
    };
    let scale: f64 = match kappas {
        Some(_) => 1.0,
        None => value
            .parse()
            .map_err(|_| DatacardError(format!("nuisance edit add: invalid scale '{value}'")))?,
    };
    if scale == 0.0 {
        return Ok(());
    }
    if !scale.is_finite() || scale < 0.0 {
        return fail(format!(
            "nuisance edit add: shape scale must be >= 0, got '{value}'"
        ));
    }
    let cells = scope.cells(card);
    let taken = |cell: &&usize| row.is_some_and(|row| row.scales.iter().any(|(c, _)| c == *cell));
    if let Some(&cell) = cells.iter().find(taken) {
        if has_opt(options, "addq") {
            return fail(format!(
                "nuisance edit add: quadrature add not supported for pdf '{pdf}'"
            ));
        }
        if !has_opt(options, "overwrite") {
            let (b, p) = &card.cells[cell];
            return fail(format!(
                "nuisance edit add {name} on ({b}, {p}): cell already has an effect and no 'overwrite' option was given"
            ));
        }
    }
    for &cell in &cells {
        let key = (name.to_string(), cell);
        match kappas {
            Some(kappas) => card.shape_opt_asym.insert(key, kappas),
            None => card.shape_opt_asym.remove(&key),
        };
    }
    if !cells.is_empty() {
        let scales = cells.into_iter().map(|cell| (cell, scale)).collect();
        put_scales(card, name, scales, pdf);
    }
    Ok(())
}

fn add_gamma(
    card: &mut Datacard,
    scope: &Scope,
    name: &str,
    count: Option<f64>,
    value: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    if has(&card.lognormals, name) || has(&card.shape_systs, name) {
        return fail(format!(
            "nuisance edit add: cannot add '{name}' as gmN as it already exists with a different pdf"
        ));
    }
    if value == "-" {
        return Ok(());
    }
    let alpha: f64 = value
        .parse()
        .ok()
        .filter(|x: &f64| x.is_finite() && *x >= 0.0)
        .ok_or_else(|| DatacardError(format!("nuisance edit add gmN: invalid alpha '{value}'")))?;
    let cells = scope.cells(card);
    if alpha == 0.0 || cells.is_empty() {
        return Ok(());
    }
    let at = match (position(&card.gammas, name), count) {
        (Some(at), Some(n)) if (card.gammas[at].n - n).abs() > 1e-9 => {
            return fail(format!(
                "nuisance edit add gmN '{name}': N={n} conflicts with existing N={}",
                card.gammas[at].n
            ));
        }
        (Some(at), _) => at,
        (None, Some(n)) => {
            card.gammas.push(Gamma {
                name: name.to_string(),
                n,
                alphas: Vec::new(),
            });
            record_systematic(card, name, "gmN");
            card.gammas.len() - 1
        }
        (None, None) => {
            return fail(format!(
                "nuisance edit add gmN '{name}': creating a new gmN requires count N before alpha"
            ));
        }
    };
    let alphas = &mut card.gammas[at].alphas;
    let taken = |cell: &&usize| alphas.iter().any(|(c, _)| c == *cell);
    if let Some(&cell) = cells.iter().find(taken) {
        if !has_opt(options, "overwrite") {
            let (b, p) = &card.cells[cell];
            return fail(format!(
                "nuisance edit add gmN {name} on ({b}, {p}): cell already has an effect and no 'overwrite' option was given"
            ));
        }
    }
    put(alphas, cells.into_iter().map(|cell| (cell, alpha)));
    Ok(())
}

fn apply_drop(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let scope = Scope::new(process, channel)?;
    let names = compile_fullmatch(name, false)?;
    let is_wanted = |name: &str| names.is_match(name);
    // As in Combine, a matching row counts as found even when its cells in scope were already empty.
    let mut found = scope.found(card)
        && (card.lognormals.iter().any(|row| is_wanted(&row.name))
            || card.shape_systs.iter().any(|row| is_wanted(&row.name))
            || card.gammas.iter().any(|row| is_wanted(&row.name)));
    let mut dropped: Vec<String> = Vec::new();

    for (row, _) in take_from_rows(&mut card.lognormals, &card.cells, &scope, is_wanted) {
        dropped.push(card.lognormals[row].name.clone());
    }
    for (row, scales) in take_from_rows(&mut card.shape_systs, &card.cells, &scope, is_wanted) {
        let name = card.shape_systs[row].name.clone();
        for (cell, _) in scales {
            let key = template_key(card, &name, cell);
            card.shape_rename_map.remove(&key);
            card.flipped_shapes.remove(&key);
            card.shape_opt_asym.remove(&(name.clone(), cell));
        }
        dropped.push(name);
    }
    for (row, _) in take_from_rows(&mut card.gammas, &card.cells, &scope, is_wanted) {
        dropped.push(card.gammas[row].name.clone());
    }
    for rate_param in &mut card.rate_params {
        if is_wanted(&rate_param.name) {
            let (kept, taken) = scope.split_targets(&card.cells, &rate_param.targets);
            rate_param.targets = kept;
            if !taken.is_empty() {
                found = true;
                dropped.push(rate_param.name.clone());
            }
        }
    }
    // A `param` line belongs to no channel, so only `drop * *` reaches it.
    if channel == "*" && process == "*" {
        let params = card.params.extract_if(.., |param| is_wanted(&param.name));
        dropped.extend(params.map(|param| param.name));
    }

    remove_empty_rows(&mut card.lognormals);
    remove_empty_rows(&mut card.shape_systs);
    remove_empty_rows(&mut card.gammas);
    card.rate_params.retain(|rp| !rp.targets.is_empty());
    for name in &dropped {
        cleanup_removed_name(card, name);
    }
    if !found && channel != "*" {
        return found_nothing(
            options,
            format!("nuisance edit drop {process} {channel} {name}"),
        );
    }
    Ok(())
}

/// Whether a rename has something to do. An error if it is not allowed, or if there is no such nuisance and
/// `ifexists` was not given.
fn check_rename(
    card: &Datacard,
    old: &str,
    new: &str,
    is_global: bool,
    ifexists: bool,
) -> Result<bool, DatacardError> {
    // The same exceptions as NuisanceModifier.py:177.
    if has(&card.gammas, old)
        || card.constrs.iter().any(|c| c.name == old)
        || card.flat_params.iter().any(|f| f == old)
    {
        return fail(format!(
            "nuisance edit rename: cannot rename '{old}' (gmN/constr/flatParam not supported for rename)"
        ));
    }
    let find_param = |name: &str| card.params.iter().find(|p| p.name == name);
    let same_gaussian = |p: &Param, mean: f64, down: f64, up: f64| {
        (p.mean - mean).abs() <= 1e-6
            && (p.sigma_down - down).abs() <= 1e-6
            && (p.sigma_up - up).abs() <= 1e-6
    };
    let is_unit_gaussian = |p: &Param| same_gaussian(p, 0.0, 1.0, 1.0);
    let new_param_fits = find_param(new).is_none_or(is_unit_gaussian);

    let (lognormal, shape) = (find(&card.lognormals, old), find(&card.shape_systs, old));
    let param = find_param(old);
    if lognormal.is_none()
        && shape.is_none()
        && param.is_none()
        && !card.rate_params.iter().any(|r| r.name == old)
    {
        if ifexists {
            return Ok(false);
        }
        return fail(format!(
            "nuisance edit rename: no nuisance parameter found with name '{old}'"
        ));
    }

    if let Some(row) = lognormal {
        if has(&card.shape_systs, new) || has(&card.gammas, new) {
            return fail(format!(
                "nuisance edit rename: cannot rename '{old}' to '{new}', which exists with incompatible pdf"
            ));
        }
        if find(&card.lognormals, new).is_some_and(|other| other.flat != row.flat) {
            return fail(format!(
                "nuisance edit rename: cannot rename '{old}' to '{new}' (lnN vs lnU conflict)"
            ));
        }
    }
    if let Some(row) = shape {
        if has(&card.lognormals, new) || has(&card.gammas, new) {
            return fail(format!(
                "nuisance edit rename: cannot rename shape '{old}' to '{new}', which exists with incompatible pdf"
            ));
        }
        if let Some(other) = find(&card.shape_systs, new).filter(|s| s.kind != row.kind) {
            return fail(format!(
                "nuisance edit rename: cannot rename '{old}' ({}) to '{new}' ({})",
                row.kind, other.kind
            ));
        }
    }
    if (lognormal.is_some() || shape.is_some()) && !new_param_fits {
        return fail(format!(
            "nuisance edit rename: cannot rename '{old}' to '{new}', which exists as an incompatible param"
        ));
    }
    if let Some(param) = param.filter(|_| is_global) {
        if find_param(new).is_some_and(|other| {
            !same_gaussian(param, other.mean, other.sigma_down, other.sigma_up)
        }) {
            return fail(format!(
                "nuisance edit rename: cannot rename param '{old}' to '{new}', which exists with incompatible mean/sigma"
            ));
        }
        let new_is_row = has(&card.lognormals, new) || has(&card.shape_systs, new);
        if new_is_row && !is_unit_gaussian(param) {
            return fail(format!(
                "nuisance edit rename: cannot rename param '{old}' to '{new}', which is a unit-Gaussian systematic"
            ));
        }
    }
    Ok(true)
}

/// Rename a nuisance on every line of the card. Where the new name exists already, the two are merged.
fn rename_everywhere(card: &mut Datacard, old: &str, new: &str) {
    if let Some(at) = position(&card.lognormals, old) {
        if has(&card.lognormals, new) {
            let row = card.lognormals.remove(at);
            put_effects(card, new, row.effects, row.flat);
        } else {
            card.lognormals[at].name = new.to_string();
            let kind = lnn_kind(card.lognormals[at].flat);
            record_systematic(card, new, kind);
        }
    }
    if let Some(at) = position(&card.shape_systs, old) {
        for (cell, _) in card.shape_systs[at].scales.clone() {
            move_templates(card, old, new, cell);
        }
        if has(&card.shape_systs, new) {
            let row = card.shape_systs.remove(at);
            put_scales(card, new, row.scales, &row.kind);
        } else {
            card.shape_systs[at].name = new.to_string();
            let kind = card.shape_systs[at].kind.clone();
            record_systematic(card, new, &kind);
        }
    }
    if let Some(at) = card.params.iter().position(|p| p.name == old) {
        card.param_rename_map
            .insert(old.to_string(), new.to_string());
        if card.params.iter().any(|p| p.name == new) {
            card.params.remove(at);
        } else {
            card.params[at].name = new.to_string();
            record_systematic(card, new, "param");
        }
    }
    if let Some(at) = card.rate_params.iter().position(|r| r.name == old) {
        if card.rate_params.iter().any(|r| r.name == new) {
            let RateParam { targets, .. } = card.rate_params.remove(at);
            add_targets(card, new, targets);
        } else {
            card.rate_params[at].name = new.to_string();
        }
    }
    if !card.ext_args.iter().any(|(n, ..)| n == new) {
        if let Some(ext_arg) = card.ext_args.iter_mut().find(|(n, ..)| n == old) {
            ext_arg.0 = new.to_string();
        }
    }
    if card.nofloat.remove(old) {
        card.nofloat.insert(new.to_string());
    }
    if let Some(at) = card.systematics.iter().position(|s| s == old) {
        if card.systematics.iter().any(|s| s == new) {
            card.systematics.remove(at);
            card.first_kinds.remove(at);
        } else {
            card.systematics[at] = new.to_string();
        }
    }
    let formula_args = card.formulas.iter_mut().flat_map(|f| &mut f.args);
    let constr_args = card.constrs.iter_mut().flat_map(|c| &mut c.args);
    for arg in formula_args.chain(constr_args).filter(|arg| *arg == old) {
        *arg = new.to_string();
    }
    rename_in_lists(card, old, new, false);
}

/// Add targets to an existing `rateParam`.
fn add_targets(card: &mut Datacard, name: &str, targets: Vec<Target>) {
    if let Some(rate_param) = card.rate_params.iter_mut().find(|r| r.name == name) {
        extend_new(&mut rate_param.targets, targets);
    }
}

/// Rename a nuisance in some cells only: the entries there move to the new name, which may exist already.
fn rename_in_scope(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    old: &str,
    new: &str,
    ifexists: bool,
) -> Result<(), DatacardError> {
    let scope = Scope::new(process, channel)?;
    let bins: Vec<&String> = card.bins.iter().filter(|b| scope.has_channel(b)).collect();
    if bins.is_empty() && !ifexists {
        return fail(format!(
            "nuisance edit rename: no channel matching '{channel}' (pass 'ifexists' to allow)"
        ));
    }
    let has_process = |bin: &String| {
        let mut cells = card.cells.iter();
        cells.any(|(b, p)| b == bin && scope.has_process(p))
    };
    if let Some(bin) = bins.iter().find(|bin| !ifexists && !has_process(bin)) {
        return fail(format!(
            "nuisance edit rename: no process matching '{process}' in channel '{bin}' (pass 'ifexists' to allow)"
        ));
    }
    if bins.is_empty() {
        return Ok(());
    }

    let mut old_remains = card.params.iter().any(|p| p.name == old);
    let mut any_moved = false;
    if let Some(at) = position(&card.lognormals, old) {
        let moved = scope.take(&card.cells, &mut card.lognormals[at].effects);
        let flat = card.lognormals[at].flat;
        if card.lognormals[at].effects.is_empty() {
            card.lognormals.remove(at);
        } else {
            old_remains = true;
        }
        if !moved.is_empty() {
            any_moved = true;
            put_effects(card, new, moved, flat);
        }
    }
    if let Some(at) = position(&card.shape_systs, old) {
        let moved = scope.take(&card.cells, &mut card.shape_systs[at].scales);
        let kind = card.shape_systs[at].kind.clone();
        for &(cell, _) in &moved {
            move_templates(card, old, new, cell);
        }
        if card.shape_systs[at].scales.is_empty() {
            card.shape_systs.remove(at);
        } else {
            old_remains = true;
        }
        if !moved.is_empty() {
            any_moved = true;
            put_scales(card, new, moved, &kind);
        }
    }
    if let Some(at) = card.rate_params.iter().position(|r| r.name == old) {
        let old_param = &mut card.rate_params[at];
        let (kept, moved) = scope.split_targets(&card.cells, &old_param.targets);
        let (initial, bounds) = (old_param.initial, old_param.bounds);
        old_param.targets = kept;
        if old_param.targets.is_empty() {
            card.rate_params.remove(at);
        } else {
            old_remains = true;
        }
        if !moved.is_empty() {
            any_moved = true;
            if card.rate_params.iter().any(|r| r.name == new) {
                add_targets(card, new, moved);
            } else {
                card.rate_params.push(RateParam {
                    name: new.to_string(),
                    targets: moved,
                    initial,
                    bounds,
                });
            }
        }
    }

    if any_moved {
        if card.nofloat.contains(old) {
            card.nofloat.insert(new.to_string());
        }
        rename_in_lists(card, old, new, old_remains);
        if !old_remains {
            cleanup_removed_name(card, old);
        }
    }
    Ok(())
}

fn apply_changepdf(card: &mut Datacard, name: &str, new_pdf: &str) -> Result<(), DatacardError> {
    let names = compile_fullmatch(name, false)?;
    check_new_pdf(new_pdf, "nuisance edit changepdf")?;
    let mut changed: Vec<String> = Vec::new();

    if matches!(new_pdf, "lnN" | "lnU") {
        let flat = new_pdf == "lnU";
        for row in &mut card.lognormals {
            if names.is_match(&row.name) {
                row.flat = flat;
                changed.push(row.name.clone());
            }
        }
        let shapes: Vec<ShapeSyst> = card
            .shape_systs
            .extract_if(.., |row| names.is_match(&row.name))
            .collect();
        for shape in shapes {
            let mut effects = Vec::with_capacity(shape.scales.len());
            for (cell, scale) in shape.scales {
                let kappas = card.shape_opt_asym.remove(&(shape.name.clone(), cell));
                let kappas = kappas.or((scale > 0.0).then_some((1.0 / scale, scale)));
                effects.extend(kappas.map(|(kappa_down, kappa_up)| Effect {
                    cell,
                    kappa_down,
                    kappa_up,
                }));
            }
            put_effects(card, &shape.name, effects, flat);
            changed.push(shape.name);
        }
    } else {
        for row in &mut card.shape_systs {
            if names.is_match(&row.name) {
                row.kind = new_pdf.to_string();
                changed.push(row.name.clone());
            }
        }
        let lognormals: Vec<LogNormal> = card
            .lognormals
            .extract_if(.., |row| names.is_match(&row.name))
            .collect();
        for lognormal in lognormals {
            let mut scales = Vec::with_capacity(lognormal.effects.len());
            for effect in lognormal.effects {
                let (down, up) = (effect.kappa_down, effect.kappa_up);
                if new_pdf.contains('?') && !is_symmetric(down, up) {
                    let key = (lognormal.name.clone(), effect.cell);
                    card.shape_opt_asym.insert(key, (down, up));
                    scales.push((effect.cell, 1.0));
                } else {
                    scales.push((effect.cell, up));
                }
            }
            put_scales(card, &lognormal.name, scales, new_pdf);
            changed.push(lognormal.name);
        }
    }

    for (name, kind) in card.systematics.iter().zip(&mut card.first_kinds) {
        if changed.contains(name) {
            *kind = new_pdf.to_string();
        }
    }
    Ok(())
}

fn apply_merge(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name1: &str,
    name2: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let scope = Scope::new(process, channel)?;
    let sources = compile_fullmatch(name2, false)?;
    if let Some(row) = card.shape_systs.iter().find(|s| sources.is_match(&s.name)) {
        return fail(format!(
            "nuisance edit merge: quadrature merge not implemented for shape systematic '{}'",
            row.name
        ));
    }
    if let Some(row) = card.gammas.iter().find(|g| sources.is_match(&g.name)) {
        return fail(format!(
            "nuisance edit merge: quadrature merge not implemented for gmN systematic '{}'",
            row.name
        ));
    }

    let is_source = |name: &str| sources.is_match(name) && name != name1;
    let found = scope.found(card) && card.lognormals.iter().any(|row| is_source(&row.name));
    if !found && channel != "*" {
        return found_nothing(
            options,
            format!("nuisance edit merge {process} {channel} {name1} {name2}"),
        );
    }

    let mut merged: Vec<String> = Vec::new();
    for (row, effects) in take_from_rows(&mut card.lognormals, &card.cells, &scope, is_source) {
        let LogNormal { name, flat, .. } = &card.lognormals[row];
        let (source, flat) = (name.clone(), *flat);
        let pdf = lnn_kind(flat);
        if has(&card.shape_systs, name1) || has(&card.gammas, name1) {
            return fail(format!(
                "nuisance edit merge: target '{name1}' has incompatible pdf type (expected {pdf})"
            ));
        }
        let target = find(&card.lognormals, name1);
        if target.is_some_and(|target| target.flat != flat) {
            return fail(format!(
                "nuisance edit merge: target '{name1}' has different pdf than '{source}' ({pdf})"
            ));
        }
        let old_effects = target.map_or(&[][..], |target| &target.effects);
        let mut new_effects = Vec::with_capacity(effects.len());
        for effect in effects {
            let (b, p) = &card.cells[effect.cell];
            let context = format!("nuisance edit merge {name1} <- {source} on ({b}, {p})");
            new_effects.push(match old_effects.iter().find(|e| e.cell == effect.cell) {
                Some(&old) => quadrature_add(old, effect, &context)?,
                None => effect,
            });
        }
        put_effects(card, name1, new_effects, flat);
        merged.push(source);
    }
    remove_empty_rows(&mut card.lognormals);
    for name in &merged {
        cleanup_removed_name(card, name);
    }
    Ok(())
}

/// How `split` divides an effect between two nuisances.
enum Shares<'a> {
    /// Fractions of the logarithm (or the scale) that add up in quadrature.
    Fractions(f64, f64),
    /// The two values of the directive replace the effect.
    Values(&'a str, &'a str),
}

impl<'a> Shares<'a> {
    fn new(value1: &'a str, value2: Option<&'a str>) -> Result<Self, DatacardError> {
        if let Some(value2) = value2 {
            return Ok(Shares::Values(value1, value2));
        }
        match value1.parse::<f64>() {
            Ok(f) if f > 0.0 && f < 1.0 => Ok(Shares::Fractions(f, (1.0 - f * f).sqrt())),
            _ => fail(format!(
                "nuisance edit split: single-value split requires a fraction in (0, 1), got '{value1}' (or pass two explicit values <val1> <val2>)"
            )),
        }
    }
}

/// Move the `lnN` effects in scope to the two new names of a `split`.
fn split_effects(
    card: &mut Datacard,
    scope: &Scope,
    is_old: impl Fn(&str) -> bool,
    new_names: [&String; 2],
    shares: &Shares,
) -> Result<(), DatacardError> {
    for (row, effects) in take_from_rows(&mut card.lognormals, &card.cells, scope, is_old) {
        let LogNormal { name, flat, .. } = &card.lognormals[row];
        let (old, flat) = (name.clone(), *flat);
        for effect in effects {
            let scaled = |f: f64| Some((effect.kappa_down.powf(f), effect.kappa_up.powf(f)));
            let kappas = match shares {
                Shares::Fractions(f1, f2) => [scaled(*f1), scaled(*f2)],
                Shares::Values(value1, value2) => [
                    parse_lnn_value(value1, "nuisance edit split")?,
                    parse_lnn_value(value2, "nuisance edit split")?,
                ],
            };
            for (name, kappas) in new_names.into_iter().zip(kappas) {
                if let Some((kappa_down, kappa_up)) = kappas {
                    let cell = effect.cell;
                    let effect = Effect {
                        cell,
                        kappa_down,
                        kappa_up,
                    };
                    put_effects(card, name, vec![effect], flat);
                }
            }
        }
        for name in new_names {
            if has(&card.lognormals, name) {
                add_to_groups_of(card, &old, name);
            }
        }
    }
    Ok(())
}

/// Move the `shape*` scales in scope to the two new names of a `split`, which use the old templates.
fn split_scales(
    card: &mut Datacard,
    scope: &Scope,
    is_old: impl Fn(&str) -> bool,
    new_names: [&String; 2],
    shares: &Shares,
) -> Result<(), DatacardError> {
    let parse_scale = |value: &str| match value {
        "-" => Ok(0.0),
        _ => value.parse::<f64>().map_err(|_| {
            DatacardError(format!(
                "nuisance edit split: invalid shape scale '{value}'"
            ))
        }),
    };
    for (row, scales) in take_from_rows(&mut card.shape_systs, &card.cells, scope, is_old) {
        let ShapeSyst { name, kind, .. } = &card.shape_systs[row];
        let (old, kind) = (name.clone(), kind.clone());
        for (cell, scale) in scales {
            let new_scales = match shares {
                Shares::Fractions(f1, f2) => [scale * f1, scale * f2],
                Shares::Values(value1, value2) => [parse_scale(value1)?, parse_scale(value2)?],
            };
            let old_key = template_key(card, &old, cell);
            let stored_as = card.shape_rename_map.remove(&old_key);
            let stored_as = stored_as.unwrap_or_else(|| old.clone());
            let is_flipped = card.flipped_shapes.remove(&old_key);
            for (name, scale) in new_names.into_iter().zip(new_scales) {
                if scale == 0.0 {
                    continue;
                }
                put_scales(card, name, vec![(cell, scale)], &kind);
                let key = template_key(card, name, cell);
                card.shape_rename_map.insert(key.clone(), stored_as.clone());
                if is_flipped {
                    card.flipped_shapes.insert(key);
                }
            }
        }
        for name in new_names {
            if has(&card.shape_systs, name) {
                add_to_groups_of(card, &old, name);
            }
        }
    }
    Ok(())
}

/// Add a nuisance to every group that holds `member`.
fn add_to_groups_of(card: &mut Datacard, member: &str, name: &str) {
    for (_, members) in &mut card.groups {
        if members.iter().any(|m| m == member) {
            extend_new(members, [name.to_string()]);
        }
    }
}

/// Freeze every parameter whose name matches. All kinds of lines are searched, where NuisanceModifier.py:388-397
/// stops at the first kind that has a match.
fn apply_freeze(
    card: &mut Datacard,
    pattern: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let names = compile_fullmatch(pattern, false)?;
    let matched: Vec<String> = card
        .flat_params
        .iter()
        .chain(card.rate_params.iter().map(|r| &r.name))
        .chain(card.formulas.iter().map(|f| &f.name))
        .chain(card.discretes.iter().map(|d| &d.name))
        .chain(card.ext_args.iter().map(|(n, ..)| n))
        .chain(card.lognormals.iter().map(|l| &l.name))
        .chain(card.shape_systs.iter().map(|s| &s.name))
        .chain(card.gammas.iter().map(|g| &g.name))
        .chain(card.params.iter().map(|p| &p.name))
        .filter(|name| names.is_match(name))
        .cloned()
        .collect();
    if matched.is_empty() {
        return found_nothing(options, format!("nuisance edit freeze '{pattern}'"));
    }
    extend_new(&mut card.frozen_nuisances, matched.iter().cloned());
    extend_new(&mut card.constants, matched);
    Ok(())
}

fn apply_flip(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let scope = Scope::new(process, channel)?;
    let names = compile_fullmatch(name, false)?;
    let (p2n, n2p) = (has_opt(options, "p2n"), has_opt(options, "n2p"));
    // An extension of Combine: without `p2n` or `n2p` every effect is flipped, and `shape` nuisances can be flipped.
    let always = !p2n && !n2p;
    let mut found = false;

    for row in &mut card.lognormals {
        if !names.is_match(&row.name) {
            continue;
        }
        found = true;
        for effect in &mut row.effects {
            // As in NuisanceModifier.py::doFlipNuisance, the lower factor decides the direction (a single `k` is
            // stored as `1/k` and `k`) and both factors are inverted, so that f(theta) becomes 1/f(theta).
            let is_flipped =
                always || (p2n && effect.kappa_down < 1.0) || (n2p && effect.kappa_down > 1.0);
            if is_flipped && scope.contains(&card.cells[effect.cell]) {
                effect.kappa_down = 1.0 / effect.kappa_down;
                effect.kappa_up = 1.0 / effect.kappa_up;
            }
        }
    }
    for row in &card.shape_systs {
        if !names.is_match(&row.name) {
            continue;
        }
        found = true;
        for &(cell, _) in &row.scales {
            if scope.contains(&card.cells[cell]) {
                let key = template_key(card, &row.name, cell);
                if !card.flipped_shapes.remove(&key) {
                    card.flipped_shapes.insert(key);
                }
            }
        }
    }

    if !(found && scope.found(card)) && channel != "*" {
        return found_nothing(
            options,
            format!("nuisance edit flip {process} {channel} {name}"),
        );
    }
    Ok(())
}
