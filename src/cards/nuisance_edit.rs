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

use crate::datacard::{Datacard, DatacardError, Effect, Gamma, LogNormal, ShapeSyst};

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
            NuisanceEdit::Add { name, .. } => vec![name.as_str()],
            NuisanceEdit::Rename { new_name, .. } => vec![new_name.as_str()],
            NuisanceEdit::Merge { name1, .. } => vec![name1.as_str()],
            NuisanceEdit::Split {
                new_name1,
                new_name2,
                ..
            } => vec![new_name1.as_str(), new_name2.as_str()],
            _ => Vec::new(),
        }
    }

    /// Format this directive back to a valid Combine `nuisance edit ...` datacard line.
    pub fn to_line(&self) -> String {
        let mut parts: Vec<String> = vec!["nuisance".into(), "edit".into()];
        match self {
            NuisanceEdit::Add {
                process,
                channel,
                name,
                pdf,
                gm_n,
                value,
                options,
            } => {
                parts.extend([
                    "add".into(),
                    process.clone(),
                    channel.clone(),
                    name.clone(),
                    pdf.clone(),
                ]);
                if let Some(n) = gm_n {
                    parts.push(format!("{}", n.round() as i64));
                }
                parts.push(value.clone());
                parts.extend(options.iter().cloned());
            }
            NuisanceEdit::Drop {
                process,
                channel,
                name,
                options,
            } => {
                parts.extend([
                    "drop".into(),
                    process.clone(),
                    channel.clone(),
                    name.clone(),
                ]);
                parts.extend(options.iter().cloned());
            }
            NuisanceEdit::Rename {
                process,
                channel,
                old_name,
                new_name,
                options,
            } => {
                parts.push("rename".into());
                if let (Some(p), Some(c)) = (process, channel) {
                    parts.push(p.clone());
                    parts.push(c.clone());
                }
                parts.push(old_name.clone());
                parts.push(new_name.clone());
                parts.extend(options.iter().cloned());
            }
            NuisanceEdit::ChangePdf {
                name,
                new_pdf,
                options,
            } => {
                parts.extend(["changepdf".into(), name.clone(), new_pdf.clone()]);
                parts.extend(options.iter().cloned());
            }
            NuisanceEdit::Merge {
                process,
                channel,
                name1,
                name2,
                options,
            } => {
                parts.extend([
                    "merge".into(),
                    process.clone(),
                    channel.clone(),
                    name1.clone(),
                    name2.clone(),
                ]);
                parts.extend(options.iter().cloned());
            }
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
                parts.extend([
                    "split".into(),
                    process.clone(),
                    channel.clone(),
                    old_name.clone(),
                    new_name1.clone(),
                    new_name2.clone(),
                    value1.clone(),
                ]);
                if let Some(v2) = value2 {
                    parts.push(v2.clone());
                }
                parts.extend(options.iter().cloned());
            }
            NuisanceEdit::Freeze { name, options } => {
                parts.extend(["freeze".into(), name.clone()]);
                parts.extend(options.iter().cloned());
            }
            NuisanceEdit::Flip {
                process,
                channel,
                name,
                options,
            } => {
                parts.extend([
                    "flip".into(),
                    process.clone(),
                    channel.clone(),
                    name.clone(),
                ]);
                parts.extend(options.iter().cloned());
            }
        }
        parts.join(" ")
    }
}

/// Escape literal `+` characters in channel patterns (like CMS channel names `e+mu` or `tau+`),
/// while preserving regex quantifiers (`+` after `.`, `]`, `)`, or `\d`/`\w`/`\s` and already-escaped `\+`).
fn escape_channel_plus(pattern: &str) -> String {
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        if c == '+' {
            let prev = i.checked_sub(1).map(|k| chars[k]);
            let prev2 = i.checked_sub(2).map(|k| chars[k]);
            let is_quantifier = matches!(prev, Some('.' | ']' | ')' | '\\'))
                || (prev2 == Some('\\') && matches!(prev, Some('d' | 'D' | 'w' | 'W' | 's' | 'S')));
            if !is_quantifier {
                out.push('\\');
            }
        }
        out.push(c);
    }
    out
}

/// Compile a Combine full-string regex (`^(?:pattern)$`), ensuring `procA` never matches `procAB`.
pub(crate) fn compile_fullmatch(pattern: &str, is_channel: bool) -> Result<Regex, DatacardError> {
    let pat = if is_channel {
        escape_channel_plus(pattern)
    } else {
        pattern.to_string()
    };
    let anchored = format!("^(?:{pat})$");
    Regex::new(&anchored)
        .map_err(|e| DatacardError(format!("nuisance edit: invalid regex '{pattern}': {e}")))
}

/// Full-string match helper (`*` matches any string; otherwise `^(?:pattern)$`).
pub fn fullmatch(pattern: &str, text: &str, is_channel: bool) -> Result<bool, DatacardError> {
    if pattern == "*" {
        return Ok(true);
    }
    Ok(compile_fullmatch(pattern, is_channel)?.is_match(text))
}

struct Matcher(Option<Regex>);

impl Matcher {
    fn new(pattern: &str, is_channel: bool) -> Result<Self, DatacardError> {
        if pattern == "*" {
            Ok(Self(None))
        } else {
            Ok(Self(Some(compile_fullmatch(pattern, is_channel)?)))
        }
    }

    fn is_match(&self, text: &str) -> bool {
        match &self.0 {
            None => true,
            Some(re) => re.is_match(text),
        }
    }
}

fn is_supported_pdf(pdf: &str) -> bool {
    matches!(pdf, "lnN" | "lnU" | "gmN") || pdf.starts_with("shape")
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
    if words.len() < 3 || words[1] != "edit" {
        return Err(DatacardError(format!(
            "{place}: expected 'nuisance edit <command> ...'"
        )));
    }
    let cmd = words[2];
    let args = &words[3..];
    match cmd {
        "add" => {
            if args.len() < 5 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit add requires <process> <channel> <name> <pdf> <value> [options]"
                )));
            }
            let (process, channel, name, pdf) = (args[0], args[1], args[2], args[3]);
            if !is_supported_pdf(pdf) {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit add: unsupported pdf '{pdf}'"
                )));
            }
            // Validate regexes upfront
            let _ = Matcher::new(process, false)?;
            let _ = Matcher::new(channel, true)?;
            let (gm_n, value, opts_slice) = if pdf == "gmN"
                && args.len() >= 6
                && args[4].parse::<i64>().is_ok()
                && !is_edit_option(args[5])
            {
                let n = args[4].parse::<i64>().unwrap();
                if n < 0 {
                    return Err(DatacardError(format!(
                        "{place}: nuisance edit add gmN: N must be >= 0, got {n}"
                    )));
                }
                (Some(n as f64), args[5], &args[6..])
            } else {
                (None, args[4], &args[5..])
            };
            // Validate value syntax
            validate_value_for_pdf(pdf, value, place)?;
            Ok(NuisanceEdit::Add {
                process: process.into(),
                channel: channel.into(),
                name: name.into(),
                pdf: pdf.into(),
                gm_n,
                value: value.into(),
                options: opts_slice.iter().map(|s| (*s).into()).collect(),
            })
        }
        "drop" => {
            if args.len() < 3 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit drop requires <process> <channel> <name> [ifexists]"
                )));
            }
            let _ = Matcher::new(args[0], false)?;
            let _ = Matcher::new(args[1], true)?;
            let _ = compile_fullmatch(args[2], false)?;
            Ok(NuisanceEdit::Drop {
                process: args[0].into(),
                channel: args[1].into(),
                name: args[2].into(),
                options: args[3..].iter().map(|s| (*s).into()).collect(),
            })
        }
        "rename" => {
            if args.len() == 2 || (args.len() == 3 && args[2] == "ifexists") {
                Ok(NuisanceEdit::Rename {
                    process: None,
                    channel: None,
                    old_name: args[0].into(),
                    new_name: args[1].into(),
                    options: args[2..].iter().map(|s| (*s).into()).collect(),
                })
            } else if args.len() >= 4 {
                let _ = Matcher::new(args[0], false)?;
                let _ = Matcher::new(args[1], true)?;
                Ok(NuisanceEdit::Rename {
                    process: Some(args[0].into()),
                    channel: Some(args[1].into()),
                    old_name: args[2].into(),
                    new_name: args[3].into(),
                    options: args[4..].iter().map(|s| (*s).into()).collect(),
                })
            } else {
                Err(DatacardError(format!(
                    "{place}: nuisance edit rename requires <oldname> <newname> or <process> <channel> <oldname> <newname> [ifexists]"
                )))
            }
        }
        "changepdf" => {
            if args.len() < 2 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit changepdf requires <name> <newpdf>"
                )));
            }
            let _ = compile_fullmatch(args[0], false)?;
            if !is_supported_pdf(args[1]) || args[1] == "gmN" {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit changepdf: unsupported target pdf '{}'",
                    args[1]
                )));
            }
            Ok(NuisanceEdit::ChangePdf {
                name: args[0].into(),
                new_pdf: args[1].into(),
                options: args[2..].iter().map(|s| (*s).into()).collect(),
            })
        }
        "merge" => {
            if args.len() < 4 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit merge requires <process> <channel> <name1> <name2> [ifexists]"
                )));
            }
            let _ = Matcher::new(args[0], false)?;
            let _ = Matcher::new(args[1], true)?;
            let _ = compile_fullmatch(args[3], false)?;
            Ok(NuisanceEdit::Merge {
                process: args[0].into(),
                channel: args[1].into(),
                name1: args[2].into(),
                name2: args[3].into(),
                options: args[4..].iter().map(|s| (*s).into()).collect(),
            })
        }
        "split" => {
            if args.len() < 6 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit split requires <process> <channel> <oldname> <newname1> <newname2> <val1> [<val2>] [ifexists]"
                )));
            }
            let _ = Matcher::new(args[0], false)?;
            let _ = Matcher::new(args[1], true)?;
            let _ = compile_fullmatch(args[2], false)?;
            let (value2, opts_slice) = match args.get(6) {
                None => (None, &args[6..]),
                Some(&tok) if is_edit_option(tok) => (None, &args[6..]),
                Some(&tok) => (Some(tok.to_string()), &args[7..]),
            };
            Ok(NuisanceEdit::Split {
                process: args[0].into(),
                channel: args[1].into(),
                old_name: args[2].into(),
                new_name1: args[3].into(),
                new_name2: args[4].into(),
                value1: args[5].into(),
                value2,
                options: opts_slice.iter().map(|s| (*s).into()).collect(),
            })
        }
        "freeze" => {
            if args.is_empty() || args.len() > 2 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit freeze requires <name_pattern> [ifexists]"
                )));
            }
            let _ = compile_fullmatch(args[0], false)?;
            Ok(NuisanceEdit::Freeze {
                name: args[0].into(),
                options: args[1..].iter().map(|s| (*s).into()).collect(),
            })
        }
        "flip" => {
            if args.len() < 3 {
                return Err(DatacardError(format!(
                    "{place}: nuisance edit flip requires <process> <channel> <name> [p2n|n2p|ifexists]"
                )));
            }
            let _ = Matcher::new(args[0], false)?;
            let _ = Matcher::new(args[1], true)?;
            let _ = compile_fullmatch(args[2], false)?;
            for &opt in &args[3..] {
                if !matches!(opt, "p2n" | "n2p" | "ifexists") {
                    return Err(DatacardError(format!(
                        "{place}: nuisance edit flip: unknown option '{opt}'"
                    )));
                }
            }
            Ok(NuisanceEdit::Flip {
                process: args[0].into(),
                channel: args[1].into(),
                name: args[2].into(),
                options: args[3..].iter().map(|s| (*s).into()).collect(),
            })
        }
        other => Err(DatacardError(format!(
            "{place}: unknown nuisance edit command '{other}'"
        ))),
    }
}

fn validate_value_for_pdf(pdf: &str, value: &str, place: &str) -> Result<(), DatacardError> {
    if value == "-" {
        return Ok(());
    }
    match pdf {
        "lnN" | "lnU" => {
            let _ = parse_lnn_value(value, place)?;
            Ok(())
        }
        "gmN" => {
            let v: f64 = value
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| {
                    DatacardError(format!("{place}: gmN alpha must be >= 0, got '{value}'"))
                })?;
            let _ = v;
            Ok(())
        }
        k if k.starts_with("shape") => {
            if k.contains('?') && value.contains('/') {
                let _ = parse_lnn_value(value, place)?;
                return Ok(());
            }
            let v: f64 = value
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| {
                    DatacardError(format!("{place}: {pdf} value must be >= 0, got '{value}'"))
                })?;
            let _ = v;
            Ok(())
        }
        _ => Err(DatacardError(format!("{place}: unsupported pdf '{pdf}'"))),
    }
}

/// Parse an lnN/lnU value (`-`, `0`, `1` -> `None`; `k` -> `Some((1/k, k))`; `lo/hi` -> `Some((lo, hi))`).
fn parse_lnn_value(text: &str, place: &str) -> Result<Option<(f64, f64)>, DatacardError> {
    if !text.is_empty() && text.chars().all(|c| c == '-') {
        return Ok(None);
    }
    if let Some((lo_s, hi_s)) = text.split_once('/') {
        let lo = lo_s
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| {
                DatacardError(format!("{place}: lnN kappas must be > 0, got '{text}'"))
            })?;
        let hi = hi_s
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.0)
            .ok_or_else(|| {
                DatacardError(format!("{place}: lnN kappas must be > 0, got '{text}'"))
            })?;
        return Ok(Some((lo, hi)));
    }
    let k = text
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| DatacardError(format!("{place}: expected a number, got '{text}'")))?;
    if k == 0.0 || k == 1.0 {
        return Ok(None);
    }
    if k < 0.0 {
        return Err(DatacardError(format!(
            "{place}: lnN kappa must be > 0, got '{text}'"
        )));
    }
    Ok(Some((1.0 / k, k)))
}

/// Combine two positive log-normal kappas in log-quadrature (exact `NuisanceModifier.py::quadratureAdd`).
fn quadrature_add_scalar(a: f64, b: f64, context: &str) -> Result<f64, DatacardError> {
    if a == 1.0 {
        return Ok(b);
    }
    if b == 1.0 {
        return Ok(a);
    }
    let la = a.ln();
    let lb = b.ln();
    if la * lb < 0.0 {
        return Err(DatacardError(format!(
            "cannot add in quadrature nuisances with values {a} and {b} going in opposite directions ({context})"
        )));
    }
    let mag = la.abs().hypot(lb.abs()).exp();
    Ok(if la >= 0.0 { mag } else { 1.0 / mag })
}

/// Combine two `(kappa_down, kappa_up)` effects in log-quadrature.
pub fn quadrature_add(
    e1: (f64, f64),
    e2: (f64, f64),
    context: &str,
) -> Result<(f64, f64), DatacardError> {
    let down = quadrature_add_scalar(e1.0, e2.0, context)?;
    let up = quadrature_add_scalar(e1.1, e2.1, context)?;
    Ok((down, up))
}

fn has_opt(options: &[String], opt: &str) -> bool {
    options.iter().any(|o| o == opt)
}

fn ensure_systematic_record(card: &mut Datacard, name: &str, kind: &str) {
    if !card.systematics.iter().any(|s| s == name) {
        card.systematics.push(name.to_string());
        card.first_kinds.push(kind.to_string());
    }
}

fn set_systematic_kind(card: &mut Datacard, name: &str, new_kind: &str) {
    if let Some(pos) = card.systematics.iter().position(|s| s == name) {
        card.first_kinds[pos] = new_kind.to_string();
    } else {
        card.systematics.push(name.to_string());
        card.first_kinds.push(new_kind.to_string());
    }
}

fn name_exists_in_card(card: &Datacard, name: &str) -> bool {
    card.lognormals.iter().any(|l| l.name == name)
        || card.shape_systs.iter().any(|s| s.name == name)
        || card.gammas.iter().any(|g| g.name == name)
        || card.params.iter().any(|p| p.name == name)
        || card.rate_params.iter().any(|r| r.name == name)
        || card.formulas.iter().any(|f| f.name == name)
        || card.ext_args.iter().any(|(n, ..)| n == name)
        || card.flat_params.iter().any(|n| n == name)
        || card.discretes.iter().any(|d| d.name == name)
}

fn cleanup_removed_name(card: &mut Datacard, name: &str) {
    if !name_exists_in_card(card, name) {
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
}

fn rename_in_groups(card: &mut Datacard, old_name: &str, new_name: &str, keep_old: bool) {
    for (_, members) in &mut card.groups {
        if members.iter().any(|m| m == old_name) {
            if keep_old {
                if !members.iter().any(|m| m == new_name) {
                    members.push(new_name.to_string());
                }
            } else {
                let mut already_has_new = members.iter().any(|m| m == new_name);
                let mut updated = Vec::with_capacity(members.len());
                for m in members.drain(..) {
                    if m == old_name {
                        if !already_has_new {
                            updated.push(new_name.to_string());
                            already_has_new = true;
                        }
                    } else {
                        updated.push(m);
                    }
                }
                *members = updated;
            }
        }
    }
}

fn rename_in_formula_args(card: &mut Datacard, old_name: &str, new_name: &str) {
    for f in &mut card.formulas {
        for a in &mut f.args {
            if a == old_name {
                *a = new_name.to_string();
            }
        }
    }
    for c in &mut card.constrs {
        for a in &mut c.args {
            if a == old_name {
                *a = new_name.to_string();
            }
        }
    }
}

fn rename_in_frozen(card: &mut Datacard, old_name: &str, new_name: &str, keep_old: bool) {
    if card.frozen_nuisances.iter().any(|n| n == old_name) {
        if keep_old {
            if !card.frozen_nuisances.iter().any(|n| n == new_name) {
                card.frozen_nuisances.push(new_name.to_string());
            }
        } else {
            for n in &mut card.frozen_nuisances {
                if n == old_name {
                    *n = new_name.to_string();
                }
            }
            dedup_vec(&mut card.frozen_nuisances);
        }
    }
    if card.constants.iter().any(|n| n == old_name) {
        if keep_old {
            if !card.constants.iter().any(|n| n == new_name) {
                card.constants.push(new_name.to_string());
            }
        } else {
            for n in &mut card.constants {
                if n == old_name {
                    *n = new_name.to_string();
                }
            }
            dedup_vec(&mut card.constants);
        }
    }
}

fn dedup_vec(v: &mut Vec<String>) {
    let mut out = Vec::with_capacity(v.len());
    for item in v.drain(..) {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    *v = out;
}

/// Apply all recorded `card.nuisance_edits` in order to `card`, setting `card.edits_applied = true`.
pub fn apply_edits(card: &mut Datacard) -> Result<(), DatacardError> {
    let edits = card.nuisance_edits.clone();
    for edit in &edits {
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
        } => apply_add(card, process, channel, name, pdf, *gm_n, value, options),
        NuisanceEdit::Drop {
            process,
            channel,
            name,
            options,
        } => apply_drop(card, process, channel, name, options),
        NuisanceEdit::Rename {
            process,
            channel,
            old_name,
            new_name,
            options,
        } => apply_rename(
            card,
            process.as_deref(),
            channel.as_deref(),
            old_name,
            new_name,
            options,
        ),
        NuisanceEdit::ChangePdf {
            name,
            new_pdf,
            options,
        } => apply_changepdf(card, name, new_pdf, options),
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
        } => apply_split(
            card,
            process,
            channel,
            old_name,
            new_name1,
            new_name2,
            value1,
            value2.as_deref(),
            options,
        ),
        NuisanceEdit::Freeze { name, options } => apply_freeze(card, name, options),
        NuisanceEdit::Flip {
            process,
            channel,
            name,
            options,
        } => apply_flip(card, process, channel, name, options),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_add(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name: &str,
    pdf: &str,
    gm_n: Option<f64>,
    value: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let proc_m = Matcher::new(process, false)?;
    let chan_m = Matcher::new(channel, true)?;
    let addq = has_opt(options, "addq");
    let overwrite = has_opt(options, "overwrite");
    let unif = has_opt(options, "unif");

    let matched_cells: Vec<usize> = card
        .cells
        .iter()
        .enumerate()
        .filter(|(_, (b, p))| chan_m.is_match(b) && proc_m.is_match(p))
        .map(|(i, _)| i)
        .collect();

    let effective_pdf = if unif && pdf == "lnN" {
        "lnU"
    } else if unif && pdf == "shape" {
        "shapeU"
    } else {
        pdf
    };

    if matches!(effective_pdf, "lnN" | "lnU") {
        let flat = effective_pdf == "lnU";
        // Check pdf compatibility with existing containers
        if card.shape_systs.iter().any(|s| s.name == name)
            || card.gammas.iter().any(|g| g.name == name)
        {
            return Err(DatacardError(format!(
                "nuisance edit add: cannot add '{name}' with pdf '{effective_pdf}' as it already exists with a different pdf"
            )));
        }
        if let Some(existing) = card.lognormals.iter().find(|l| l.name == name) {
            if existing.flat != flat {
                let existing_pdf = if existing.flat { "lnU" } else { "lnN" };
                return Err(DatacardError(format!(
                    "nuisance edit add: cannot add '{name}' with pdf '{effective_pdf}' as it already exists as '{existing_pdf}'"
                )));
            }
        }
        let parsed = parse_lnn_value(value, "nuisance edit add")?;
        let Some((kd, ku)) = parsed else {
            return Ok(()); // 0 or 1 or '-': no-op
        };
        if matched_cells.is_empty() {
            return Ok(());
        }
        let idx = match card.lognormals.iter().position(|l| l.name == name) {
            Some(i) => i,
            None => {
                card.lognormals.push(LogNormal {
                    name: name.to_string(),
                    effects: Vec::new(),
                    flat,
                });
                ensure_systematic_record(card, name, effective_pdf);
                card.lognormals.len() - 1
            }
        };
        for cell in matched_cells {
            let (b, p) = &card.cells[cell];
            let ctx = format!("nuisance edit add {name} on ({b}, {p})");
            if let Some(eff) = card.lognormals[idx]
                .effects
                .iter_mut()
                .find(|e| e.cell == cell)
            {
                if addq {
                    let (new_d, new_u) =
                        quadrature_add((eff.kappa_down, eff.kappa_up), (kd, ku), &ctx)?;
                    eff.kappa_down = new_d;
                    eff.kappa_up = new_u;
                } else if overwrite {
                    eff.kappa_down = kd;
                    eff.kappa_up = ku;
                } else {
                    return Err(DatacardError(format!(
                        "{ctx}: cell already has an effect and neither 'addq' nor 'overwrite' was specified"
                    )));
                }
            } else {
                card.lognormals[idx].effects.push(Effect {
                    cell,
                    kappa_down: kd,
                    kappa_up: ku,
                });
            }
        }
        card.lognormals[idx].effects.sort_by_key(|e| e.cell);
        Ok(())
    } else if effective_pdf.starts_with("shape") {
        if card.lognormals.iter().any(|l| l.name == name)
            || card.gammas.iter().any(|g| g.name == name)
        {
            return Err(DatacardError(format!(
                "nuisance edit add: cannot add '{name}' with pdf '{effective_pdf}' as it already exists with a different pdf"
            )));
        }
        if let Some(existing) = card.shape_systs.iter().find(|s| s.name == name) {
            if existing.kind != effective_pdf {
                return Err(DatacardError(format!(
                    "nuisance edit add: cannot add '{name}' with pdf '{effective_pdf}' as it already exists as '{}'",
                    existing.kind
                )));
            }
        }
        if value == "-" {
            return Ok(());
        }
        let asym = if effective_pdf.contains('?') && value.contains('/') {
            parse_lnn_value(value, "nuisance edit add")?
        } else {
            None
        };
        let scale = if asym.is_some() {
            1.0
        } else {
            let s: f64 = value.parse().map_err(|_| {
                DatacardError(format!("nuisance edit add: invalid scale '{value}'"))
            })?;
            if s == 0.0 {
                return Ok(());
            }
            if !s.is_finite() || s < 0.0 {
                return Err(DatacardError(format!(
                    "nuisance edit add: shape scale must be >= 0, got '{value}'"
                )));
            }
            s
        };
        if matched_cells.is_empty() {
            return Ok(());
        }
        let idx = match card.shape_systs.iter().position(|s| s.name == name) {
            Some(i) => i,
            None => {
                card.shape_systs.push(ShapeSyst {
                    name: name.to_string(),
                    kind: effective_pdf.to_string(),
                    scales: Vec::new(),
                });
                ensure_systematic_record(card, name, effective_pdf);
                card.shape_systs.len() - 1
            }
        };
        for cell in matched_cells {
            let (b, p) = &card.cells[cell];
            if let Some(entry) = card.shape_systs[idx]
                .scales
                .iter_mut()
                .find(|(c, _)| *c == cell)
            {
                if addq {
                    return Err(DatacardError(format!(
                        "nuisance edit add: quadrature add not supported for pdf '{effective_pdf}'"
                    )));
                } else if overwrite {
                    entry.1 = scale;
                    if let Some((kd, ku)) = asym {
                        card.shape_opt_asym
                            .insert((name.to_string(), cell), (kd, ku));
                    } else {
                        card.shape_opt_asym.remove(&(name.to_string(), cell));
                    }
                } else {
                    return Err(DatacardError(format!(
                        "nuisance edit add {name} on ({b}, {p}): cell already has an effect and no 'overwrite' option was given"
                    )));
                }
            } else {
                card.shape_systs[idx].scales.push((cell, scale));
                if let Some((kd, ku)) = asym {
                    card.shape_opt_asym
                        .insert((name.to_string(), cell), (kd, ku));
                }
            }
        }
        card.shape_systs[idx].scales.sort_by_key(|(c, _)| *c);
        Ok(())
    } else if effective_pdf == "gmN" {
        if card.lognormals.iter().any(|l| l.name == name)
            || card.shape_systs.iter().any(|s| s.name == name)
        {
            return Err(DatacardError(format!(
                "nuisance edit add: cannot add '{name}' as gmN as it already exists with a different pdf"
            )));
        }
        if value == "-" {
            return Ok(());
        }
        let alpha: f64 = value
            .parse()
            .ok()
            .filter(|v: &f64| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                DatacardError(format!("nuisance edit add gmN: invalid alpha '{value}'"))
            })?;
        if alpha == 0.0 || matched_cells.is_empty() {
            return Ok(());
        }
        let idx = match card.gammas.iter().position(|g| g.name == name) {
            Some(i) => {
                if let Some(n) = gm_n {
                    if (card.gammas[i].n - n).abs() > 1e-9 {
                        return Err(DatacardError(format!(
                            "nuisance edit add gmN '{name}': N={n} conflicts with existing N={}",
                            card.gammas[i].n
                        )));
                    }
                }
                i
            }
            None => {
                let n = gm_n.ok_or_else(|| {
                    DatacardError(format!(
                        "nuisance edit add gmN '{name}': creating a new gmN requires count N before alpha"
                    ))
                })?;
                card.gammas.push(Gamma {
                    name: name.to_string(),
                    n,
                    alphas: Vec::new(),
                });
                ensure_systematic_record(card, name, "gmN");
                card.gammas.len() - 1
            }
        };
        for cell in matched_cells {
            let (b, p) = &card.cells[cell];
            if let Some(entry) = card.gammas[idx].alphas.iter_mut().find(|(c, _)| *c == cell) {
                if overwrite {
                    entry.1 = alpha;
                } else {
                    return Err(DatacardError(format!(
                        "nuisance edit add gmN {name} on ({b}, {p}): cell already has an effect and no 'overwrite' option was given"
                    )));
                }
            } else {
                card.gammas[idx].alphas.push((cell, alpha));
            }
        }
        card.gammas[idx].alphas.sort_by_key(|(c, _)| *c);
        Ok(())
    } else {
        Err(DatacardError(format!(
            "nuisance edit add: unsupported pdf '{effective_pdf}'"
        )))
    }
}

fn apply_drop(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let proc_m = Matcher::new(process, false)?;
    let chan_m = Matcher::new(channel, true)?;
    let name_re = compile_fullmatch(name, false)?;
    let ifexists = has_opt(options, "ifexists");

    let mut found_proc = false;
    let mut touched_names: Vec<String> = Vec::new();

    // Log-normals (`lnN` / `lnU`)
    for ln in &mut card.lognormals {
        if name_re.is_match(&ln.name) {
            let mut matched_here = false;
            ln.effects.retain(|e| {
                let (b, p) = &card.cells[e.cell];
                if chan_m.is_match(b) && proc_m.is_match(p) {
                    matched_here = true;
                    false
                } else {
                    true
                }
            });
            // In Combine, matching a cell in the card counts as foundProc even if the cell was already 0
            if matched_here
                || card
                    .cells
                    .iter()
                    .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
            {
                found_proc = true;
            }
            if matched_here {
                touched_names.push(ln.name.clone());
            }
        }
    }
    card.lognormals.retain(|l| !l.effects.is_empty());

    // Shape systematics
    for ss in &mut card.shape_systs {
        if name_re.is_match(&ss.name) {
            let mut matched_here = false;
            ss.scales.retain(|(cell, _)| {
                let (b, p) = &card.cells[*cell];
                if chan_m.is_match(b) && proc_m.is_match(p) {
                    matched_here = true;
                    card.shape_opt_asym.remove(&(ss.name.clone(), *cell));
                    card.shape_rename_map
                        .remove(&(ss.name.clone(), b.clone(), p.clone()));
                    card.flipped_shapes
                        .remove(&(ss.name.clone(), b.clone(), p.clone()));
                    false
                } else {
                    true
                }
            });
            if matched_here
                || card
                    .cells
                    .iter()
                    .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
            {
                found_proc = true;
            }
            if matched_here {
                touched_names.push(ss.name.clone());
            }
        }
    }
    card.shape_systs.retain(|s| !s.scales.is_empty());

    // Gamma (`gmN`)
    for g in &mut card.gammas {
        if name_re.is_match(&g.name) {
            let mut matched_here = false;
            g.alphas.retain(|(cell, _)| {
                let (b, p) = &card.cells[*cell];
                if chan_m.is_match(b) && proc_m.is_match(p) {
                    matched_here = true;
                    false
                } else {
                    true
                }
            });
            if matched_here
                || card
                    .cells
                    .iter()
                    .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
            {
                found_proc = true;
            }
            if matched_here {
                touched_names.push(g.name.clone());
            }
        }
    }
    card.gammas.retain(|g| !g.alphas.is_empty());

    // RateParams (only if matched by name)
    for rp in &mut card.rate_params {
        if name_re.is_match(&rp.name) {
            let mut matched_here = false;
            let mut new_targets = Vec::new();
            for (bp, pp) in &rp.targets {
                let matching_cells: Vec<(String, String)> = card
                    .cells
                    .iter()
                    .filter(|(b, p)| {
                        crate::datacard::matches(bp, b) && crate::datacard::matches(pp, p)
                    })
                    .cloned()
                    .collect();
                let any_dropped = matching_cells
                    .iter()
                    .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p));
                if !any_dropped {
                    new_targets.push((bp.clone(), pp.clone()));
                } else {
                    matched_here = true;
                    for (b, p) in matching_cells {
                        let drop_cell = chan_m.is_match(&b) && proc_m.is_match(&p);
                        if !drop_cell && !new_targets.contains(&(b.clone(), p.clone())) {
                            new_targets.push((b, p));
                        }
                    }
                }
            }
            rp.targets = new_targets;
            if matched_here {
                found_proc = true;
                touched_names.push(rp.name.clone());
            }
        }
    }
    card.rate_params.retain(|rp| !rp.targets.is_empty());

    // Params (only when channel == "*" and process == "*")
    if channel == "*" && process == "*" {
        let before = card.params.len();
        let mut removed_params = Vec::new();
        card.params.retain(|p| {
            if name_re.is_match(&p.name) {
                removed_params.push(p.name.clone());
                false
            } else {
                true
            }
        });
        if card.params.len() != before {
            found_proc = true;
            touched_names.extend(removed_params);
        }
    }

    for n in &touched_names {
        cleanup_removed_name(card, n);
    }

    if !found_proc && channel != "*" && !ifexists {
        return Err(DatacardError(format!(
            "nuisance edit drop {process} {channel} {name}: found nothing (pass 'ifexists' to allow)"
        )));
    }
    Ok(())
}

fn check_param_compat(mean1: f64, sd1: f64, su1: f64, mean2: f64, sd2: f64, su2: f64) -> bool {
    (mean1 - mean2).abs() <= 1e-6 && (sd1 - sd2).abs() <= 1e-6 && (su1 - su2).abs() <= 1e-6
}

fn apply_rename(
    card: &mut Datacard,
    process: Option<&str>,
    channel: Option<&str>,
    old_name: &str,
    new_name: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let ifexists = has_opt(options, "ifexists");
    if old_name == new_name {
        return Ok(());
    }

    // Veto gmN, constr, flatParam (matching NuisanceModifier.py:177)
    if card.gammas.iter().any(|g| g.name == old_name)
        || card.constrs.iter().any(|c| c.name == old_name)
        || card.flat_params.iter().any(|f| f == old_name)
    {
        return Err(DatacardError(format!(
            "nuisance edit rename: cannot rename '{old_name}' (gmN/constr/flatParam not supported for rename)"
        )));
    }

    let is_global = process.is_none() && channel.is_none();

    let has_lnn = card.lognormals.iter().any(|l| l.name == old_name);
    let has_shape = card.shape_systs.iter().any(|s| s.name == old_name);
    let has_param = card.params.iter().any(|p| p.name == old_name);
    let has_rp = card.rate_params.iter().any(|r| r.name == old_name);

    if !(has_lnn || has_shape || has_param || has_rp) {
        if ifexists {
            return Ok(());
        }
        return Err(DatacardError(format!(
            "nuisance edit rename: no nuisance parameter found with name '{old_name}'"
        )));
    }

    // Check rename safety against existing `new_name`
    if has_lnn {
        let old_flat = card
            .lognormals
            .iter()
            .find(|l| l.name == old_name)
            .unwrap()
            .flat;
        if card.shape_systs.iter().any(|s| s.name == new_name)
            || card.gammas.iter().any(|g| g.name == new_name)
        {
            return Err(DatacardError(format!(
                "nuisance edit rename: cannot rename '{old_name}' to '{new_name}', which exists with incompatible pdf"
            )));
        }
        if let Some(new_ln) = card.lognormals.iter().find(|l| l.name == new_name) {
            if new_ln.flat != old_flat {
                return Err(DatacardError(format!(
                    "nuisance edit rename: cannot rename '{old_name}' to '{new_name}' (lnN vs lnU conflict)"
                )));
            }
        }
        if let Some(p) = card.params.iter().find(|p| p.name == new_name) {
            if !check_param_compat(p.mean, p.sigma_down, p.sigma_up, 0.0, 1.0, 1.0) {
                return Err(DatacardError(format!(
                    "nuisance edit rename: cannot rename '{old_name}' to '{new_name}', which exists as an incompatible param"
                )));
            }
        }
    }
    if has_shape {
        let old_kind = card
            .shape_systs
            .iter()
            .find(|s| s.name == old_name)
            .unwrap()
            .kind
            .clone();
        if card.lognormals.iter().any(|l| l.name == new_name)
            || card.gammas.iter().any(|g| g.name == new_name)
        {
            return Err(DatacardError(format!(
                "nuisance edit rename: cannot rename shape '{old_name}' to '{new_name}', which exists with incompatible pdf"
            )));
        }
        if let Some(new_s) = card.shape_systs.iter().find(|s| s.name == new_name) {
            if new_s.kind != old_kind {
                return Err(DatacardError(format!(
                    "nuisance edit rename: cannot rename '{old_name}' ({old_kind}) to '{new_name}' ({})",
                    new_s.kind
                )));
            }
        }
        if let Some(p) = card.params.iter().find(|p| p.name == new_name) {
            if !check_param_compat(p.mean, p.sigma_down, p.sigma_up, 0.0, 1.0, 1.0) {
                return Err(DatacardError(format!(
                    "nuisance edit rename: cannot rename '{old_name}' to '{new_name}', which exists as an incompatible param"
                )));
            }
        }
    }
    if has_param && is_global {
        let old_p = card
            .params
            .iter()
            .find(|p| p.name == old_name)
            .unwrap()
            .clone();
        if let Some(new_p) = card.params.iter().find(|p| p.name == new_name) {
            if !check_param_compat(
                old_p.mean,
                old_p.sigma_down,
                old_p.sigma_up,
                new_p.mean,
                new_p.sigma_down,
                new_p.sigma_up,
            ) {
                return Err(DatacardError(format!(
                    "nuisance edit rename: cannot rename param '{old_name}' to '{new_name}', which exists with incompatible mean/sigma"
                )));
            }
        }
        if (card.lognormals.iter().any(|l| l.name == new_name)
            || card.shape_systs.iter().any(|s| s.name == new_name))
            && !check_param_compat(old_p.mean, old_p.sigma_down, old_p.sigma_up, 0.0, 1.0, 1.0)
        {
            return Err(DatacardError(format!(
                "nuisance edit rename: cannot rename param '{old_name}' to '{new_name}', which is a unit-Gaussian systematic"
            )));
        }
    }

    if is_global {
        // ---- Global rename ----
        if let Some(old_pos) = card.lognormals.iter().position(|l| l.name == old_name) {
            let old_ln = card.lognormals.remove(old_pos);
            let kind = if old_ln.flat { "lnU" } else { "lnN" };
            if let Some(new_ln) = card.lognormals.iter_mut().find(|l| l.name == new_name) {
                for eff in old_ln.effects {
                    if let Some(dst) = new_ln.effects.iter_mut().find(|e| e.cell == eff.cell) {
                        *dst = eff;
                    } else {
                        new_ln.effects.push(eff);
                    }
                }
                new_ln.effects.sort_by_key(|e| e.cell);
            } else {
                card.lognormals.insert(
                    old_pos,
                    LogNormal {
                        name: new_name.to_string(),
                        effects: old_ln.effects,
                        flat: old_ln.flat,
                    },
                );
                ensure_systematic_record(card, new_name, kind);
            }
        }
        if let Some(old_pos) = card.shape_systs.iter().position(|s| s.name == old_name) {
            let old_s = card.shape_systs.remove(old_pos);
            let kind = old_s.kind.clone();
            for &(cell, _) in &old_s.scales {
                let (b, p) = &card.cells[cell];
                let orig = card
                    .shape_rename_map
                    .remove(&(old_name.to_string(), b.clone(), p.clone()))
                    .unwrap_or_else(|| old_name.to_string());
                card.shape_rename_map
                    .insert((new_name.to_string(), b.clone(), p.clone()), orig);
                if let Some(asym) = card.shape_opt_asym.remove(&(old_name.to_string(), cell)) {
                    card.shape_opt_asym
                        .insert((new_name.to_string(), cell), asym);
                }
                if card
                    .flipped_shapes
                    .remove(&(old_name.to_string(), b.clone(), p.clone()))
                {
                    card.flipped_shapes
                        .insert((new_name.to_string(), b.clone(), p.clone()));
                }
            }
            if let Some(new_s) = card.shape_systs.iter_mut().find(|s| s.name == new_name) {
                for (cell, sc) in old_s.scales {
                    if let Some(dst) = new_s.scales.iter_mut().find(|(c, _)| *c == cell) {
                        dst.1 = sc;
                    } else {
                        new_s.scales.push((cell, sc));
                    }
                }
                new_s.scales.sort_by_key(|(c, _)| *c);
            } else {
                card.shape_systs.insert(
                    old_pos,
                    ShapeSyst {
                        name: new_name.to_string(),
                        kind: kind.clone(),
                        scales: old_s.scales,
                    },
                );
                ensure_systematic_record(card, new_name, &kind);
            }
        }
        if let Some(old_pos) = card.params.iter().position(|p| p.name == old_name) {
            let old_p = card.params.remove(old_pos);
            card.param_rename_map
                .insert(old_name.to_string(), new_name.to_string());
            if !card.params.iter().any(|p| p.name == new_name) {
                let mut renamed = old_p;
                renamed.name = new_name.to_string();
                card.params.insert(old_pos, renamed);
                ensure_systematic_record(card, new_name, "param");
            }
        }
        // Keep associated rateParams / extArgs / formula args in sync
        if let Some(old_pos) = card.rate_params.iter().position(|r| r.name == old_name) {
            let old_rp = card.rate_params.remove(old_pos);
            if let Some(new_rp) = card.rate_params.iter_mut().find(|r| r.name == new_name) {
                for t in old_rp.targets {
                    if !new_rp.targets.contains(&t) {
                        new_rp.targets.push(t);
                    }
                }
            } else {
                let mut renamed = old_rp;
                renamed.name = new_name.to_string();
                card.rate_params.insert(old_pos, renamed);
            }
        }
        if !card.ext_args.iter().any(|(n, ..)| n == new_name) {
            if let Some(ext) = card.ext_args.iter_mut().find(|(n, ..)| n == old_name) {
                ext.0 = new_name.to_string();
            }
        }
        if card.nofloat.remove(old_name) {
            card.nofloat.insert(new_name.to_string());
        }
        if let Some(pos) = card.systematics.iter().position(|s| s == old_name) {
            if card.systematics.iter().any(|s| s == new_name) {
                card.systematics.remove(pos);
                card.first_kinds.remove(pos);
            } else {
                card.systematics[pos] = new_name.to_string();
            }
        }
        rename_in_groups(card, old_name, new_name, false);
        rename_in_formula_args(card, old_name, new_name);
        rename_in_frozen(card, old_name, new_name, false);
        return Ok(());
    }

    // ---- Local (channel/process-scoped) rename ----
    let (Some(proc_pat), Some(chan_pat)) = (process, channel) else {
        return Err(DatacardError(format!(
            "nuisance edit rename '{old_name}' -> '{new_name}': local rename requires both process and channel patterns"
        )));
    };
    let proc_m = Matcher::new(proc_pat, false)?;
    let chan_m = Matcher::new(chan_pat, true)?;

    // Verify channel & process matching (exact Combine semantics)
    let matching_bins: Vec<&str> = card
        .bins
        .iter()
        .map(String::as_str)
        .filter(|b| chan_m.is_match(b))
        .collect();
    if matching_bins.is_empty() {
        if ifexists {
            return Ok(());
        }
        return Err(DatacardError(format!(
            "nuisance edit rename: no channel matching '{chan_pat}' (pass 'ifexists' to allow)"
        )));
    }
    for &b in &matching_bins {
        let has_proc_in_bin = card
            .cells
            .iter()
            .any(|(cb, cp)| cb == b && proc_m.is_match(cp));
        if !has_proc_in_bin && !ifexists {
            return Err(DatacardError(format!(
                "nuisance edit rename: no process matching '{proc_pat}' in channel '{b}' (pass 'ifexists' to allow)"
            )));
        }
    }

    let mut old_has_remaining = false;
    let mut moved_any = false;

    // 1. LogNormal local rename (splits if partial, merges if new_name already exists)
    if let Some(old_pos) = card.lognormals.iter().position(|l| l.name == old_name) {
        let flat = card.lognormals[old_pos].flat;
        let kind = if flat { "lnU" } else { "lnN" };
        let mut kept = Vec::new();
        let mut moved = Vec::new();
        for eff in card.lognormals[old_pos].effects.drain(..) {
            let (b, p) = &card.cells[eff.cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                moved.push(eff);
            } else {
                kept.push(eff);
            }
        }
        if !moved.is_empty() {
            moved_any = true;
        }
        if kept.is_empty() {
            card.lognormals.remove(old_pos);
        } else {
            card.lognormals[old_pos].effects = kept;
            old_has_remaining = true;
        }
        if !moved.is_empty() {
            if let Some(dst) = card.lognormals.iter_mut().find(|l| l.name == new_name) {
                for eff in moved {
                    if let Some(existing) = dst.effects.iter_mut().find(|e| e.cell == eff.cell) {
                        *existing = eff;
                    } else {
                        dst.effects.push(eff);
                    }
                }
                dst.effects.sort_by_key(|e| e.cell);
            } else {
                moved.sort_by_key(|e| e.cell);
                card.lognormals.push(LogNormal {
                    name: new_name.to_string(),
                    effects: moved,
                    flat,
                });
                ensure_systematic_record(card, new_name, kind);
            }
        }
    }

    // 2. ShapeSyst local rename (splits if partial, merges if new_name exists, records shape_rename_map)
    if let Some(old_pos) = card.shape_systs.iter().position(|s| s.name == old_name) {
        let kind = card.shape_systs[old_pos].kind.clone();
        let mut kept = Vec::new();
        let mut moved = Vec::new();
        for (cell, sc) in card.shape_systs[old_pos].scales.drain(..) {
            let (b, p) = &card.cells[cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                let orig = card
                    .shape_rename_map
                    .remove(&(old_name.to_string(), b.clone(), p.clone()))
                    .unwrap_or_else(|| old_name.to_string());
                card.shape_rename_map
                    .insert((new_name.to_string(), b.clone(), p.clone()), orig);
                if let Some(asym) = card.shape_opt_asym.remove(&(old_name.to_string(), cell)) {
                    card.shape_opt_asym
                        .insert((new_name.to_string(), cell), asym);
                }
                if card
                    .flipped_shapes
                    .remove(&(old_name.to_string(), b.clone(), p.clone()))
                {
                    card.flipped_shapes
                        .insert((new_name.to_string(), b.clone(), p.clone()));
                }
                moved.push((cell, sc));
            } else {
                kept.push((cell, sc));
            }
        }
        if !moved.is_empty() {
            moved_any = true;
        }
        if kept.is_empty() {
            card.shape_systs.remove(old_pos);
        } else {
            card.shape_systs[old_pos].scales = kept;
            old_has_remaining = true;
        }
        if !moved.is_empty() {
            if let Some(dst) = card.shape_systs.iter_mut().find(|s| s.name == new_name) {
                for (cell, sc) in moved {
                    if let Some(existing) = dst.scales.iter_mut().find(|(c, _)| *c == cell) {
                        existing.1 = sc;
                    } else {
                        dst.scales.push((cell, sc));
                    }
                }
                dst.scales.sort_by_key(|(c, _)| *c);
            } else {
                moved.sort_by_key(|(c, _)| *c);
                card.shape_systs.push(ShapeSyst {
                    name: new_name.to_string(),
                    kind: kind.clone(),
                    scales: moved,
                });
                ensure_systematic_record(card, new_name, &kind);
            }
        }
    }

    // 3. RateParam local rename (splits matching targets into new_name)
    if let Some(old_pos) = card.rate_params.iter().position(|r| r.name == old_name) {
        let initial = card.rate_params[old_pos].initial;
        let bounds = card.rate_params[old_pos].bounds;
        let mut kept_targets = Vec::new();
        let mut moved_targets = Vec::new();
        let orig_targets = card.rate_params[old_pos].targets.clone();
        for (bp, pp) in orig_targets {
            let matching_cells: Vec<(String, String)> = card
                .cells
                .iter()
                .filter(|(b, p)| {
                    crate::datacard::matches(&bp, b) && crate::datacard::matches(&pp, p)
                })
                .cloned()
                .collect();
            let any_moved = matching_cells
                .iter()
                .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p));
            if !any_moved {
                kept_targets.push((bp, pp));
            } else {
                for (b, p) in matching_cells {
                    if chan_m.is_match(&b) && proc_m.is_match(&p) {
                        if !moved_targets.contains(&(b.clone(), p.clone())) {
                            moved_targets.push((b, p));
                        }
                    } else if !kept_targets.contains(&(b.clone(), p.clone())) {
                        kept_targets.push((b, p));
                    }
                }
            }
        }
        if !moved_targets.is_empty() {
            moved_any = true;
        }
        if kept_targets.is_empty() {
            card.rate_params.remove(old_pos);
        } else {
            card.rate_params[old_pos].targets = kept_targets;
            old_has_remaining = true;
        }
        if !moved_targets.is_empty() {
            if let Some(dst) = card.rate_params.iter_mut().find(|r| r.name == new_name) {
                for t in moved_targets {
                    if !dst.targets.contains(&t) {
                        dst.targets.push(t);
                    }
                }
            } else {
                card.rate_params.push(crate::datacard::RateParam {
                    name: new_name.to_string(),
                    targets: moved_targets,
                    initial,
                    bounds,
                });
            }
        }
    }

    if card.params.iter().any(|p| p.name == old_name) {
        old_has_remaining = true;
    }

    if moved_any {
        if card.nofloat.contains(old_name) {
            card.nofloat.insert(new_name.to_string());
        }
        rename_in_groups(card, old_name, new_name, old_has_remaining);
        rename_in_frozen(card, old_name, new_name, old_has_remaining);
        if !old_has_remaining {
            cleanup_removed_name(card, old_name);
        }
    }
    Ok(())
}

fn apply_changepdf(
    card: &mut Datacard,
    name: &str,
    new_pdf: &str,
    _options: &[String],
) -> Result<(), DatacardError> {
    let name_re = compile_fullmatch(name, false)?;
    if !(matches!(new_pdf, "lnN" | "lnU") || new_pdf.starts_with("shape")) {
        return Err(DatacardError(format!(
            "nuisance edit changepdf: unsupported target pdf '{new_pdf}'"
        )));
    }

    if matches!(new_pdf, "lnN" | "lnU") {
        let flat = new_pdf == "lnU";
        // Convert matching lognormals (lnN <-> lnU)
        let mut updated_names = Vec::new();
        for ln in &mut card.lognormals {
            if name_re.is_match(&ln.name) {
                ln.flat = flat;
                updated_names.push(ln.name.clone());
            }
        }
        // Convert matching shape_systs (shape* -> lnN / lnU)
        let mut converted_shapes: Vec<ShapeSyst> = Vec::new();
        card.shape_systs.retain(|s| {
            if name_re.is_match(&s.name) {
                converted_shapes.push(s.clone());
                false
            } else {
                true
            }
        });
        for ss in converted_shapes {
            let mut effects = Vec::with_capacity(ss.scales.len());
            for (cell, scale) in ss.scales {
                if let Some((kd, ku)) = card.shape_opt_asym.remove(&(ss.name.clone(), cell)) {
                    effects.push(Effect {
                        cell,
                        kappa_down: kd,
                        kappa_up: ku,
                    });
                } else if scale > 0.0 {
                    effects.push(Effect {
                        cell,
                        kappa_down: 1.0 / scale,
                        kappa_up: scale,
                    });
                }
            }
            if let Some(existing) = card.lognormals.iter_mut().find(|l| l.name == ss.name) {
                existing.flat = flat;
                for eff in effects {
                    if let Some(dst) = existing.effects.iter_mut().find(|e| e.cell == eff.cell) {
                        *dst = eff;
                    } else {
                        existing.effects.push(eff);
                    }
                }
                existing.effects.sort_by_key(|e| e.cell);
            } else {
                card.lognormals.push(LogNormal {
                    name: ss.name.clone(),
                    effects,
                    flat,
                });
            }
            updated_names.push(ss.name);
        }
        for n in updated_names {
            set_systematic_kind(card, &n, new_pdf);
        }
        Ok(())
    } else {
        // Target is `shape*`
        let mut updated_names = Vec::new();
        for ss in &mut card.shape_systs {
            if name_re.is_match(&ss.name) {
                ss.kind = new_pdf.to_string();
                updated_names.push(ss.name.clone());
            }
        }
        // Also support converting lnN/lnU -> shape*
        let mut converted_lnns: Vec<LogNormal> = Vec::new();
        card.lognormals.retain(|l| {
            if name_re.is_match(&l.name) {
                converted_lnns.push(l.clone());
                false
            } else {
                true
            }
        });
        for ln in converted_lnns {
            let mut scales = Vec::with_capacity(ln.effects.len());
            for eff in ln.effects {
                if new_pdf.contains('?')
                    && (eff.kappa_down * eff.kappa_up - 1.0).abs() > 1e-12 * eff.kappa_up.max(1.0)
                {
                    scales.push((eff.cell, 1.0));
                    card.shape_opt_asym
                        .insert((ln.name.clone(), eff.cell), (eff.kappa_down, eff.kappa_up));
                } else {
                    scales.push((eff.cell, eff.kappa_up));
                }
            }
            if let Some(existing) = card.shape_systs.iter_mut().find(|s| s.name == ln.name) {
                existing.kind = new_pdf.to_string();
                for (cell, sc) in scales {
                    if let Some(dst) = existing.scales.iter_mut().find(|(c, _)| *c == cell) {
                        dst.1 = sc;
                    } else {
                        existing.scales.push((cell, sc));
                    }
                }
                existing.scales.sort_by_key(|(c, _)| *c);
            } else {
                card.shape_systs.push(ShapeSyst {
                    name: ln.name.clone(),
                    kind: new_pdf.to_string(),
                    scales,
                });
            }
            updated_names.push(ln.name);
        }
        for n in updated_names {
            set_systematic_kind(card, &n, new_pdf);
        }
        Ok(())
    }
}

fn apply_merge(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name1: &str,
    name2: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let proc_m = Matcher::new(process, false)?;
    let chan_m = Matcher::new(channel, true)?;
    let name2_re = compile_fullmatch(name2, false)?;
    let ifexists = has_opt(options, "ifexists");

    // Check if name2 matches any non-lnN/lnU systematic
    for ss in &card.shape_systs {
        if name2_re.is_match(&ss.name) {
            return Err(DatacardError(format!(
                "nuisance edit merge: quadrature merge not implemented for shape systematic '{}'",
                ss.name
            )));
        }
    }
    for g in &card.gammas {
        if name2_re.is_match(&g.name) {
            return Err(DatacardError(format!(
                "nuisance edit merge: quadrature merge not implemented for gmN systematic '{}'",
                g.name
            )));
        }
    }

    // Collect effects to merge from matching `name2` lognormals
    let mut to_merge: Vec<(String, bool, Effect)> = Vec::new();
    let mut found_proc = false;
    let mut source_names: Vec<String> = Vec::new();

    for ln2 in &mut card.lognormals {
        if !name2_re.is_match(&ln2.name) || ln2.name == name1 {
            continue;
        }
        let flat = ln2.flat;
        let src_name = ln2.name.clone();
        let mut matched_any = false;
        ln2.effects.retain(|e| {
            let (b, p) = &card.cells[e.cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                matched_any = true;
                to_merge.push((src_name.clone(), flat, *e));
                false
            } else {
                true
            }
        });
        if matched_any
            || card
                .cells
                .iter()
                .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
        {
            found_proc = true;
        }
        if matched_any {
            source_names.push(src_name);
        }
    }

    if !found_proc && channel != "*" {
        if !ifexists {
            return Err(DatacardError(format!(
                "nuisance edit merge {process} {channel} {name1} {name2}: found nothing (pass 'ifexists' to allow)"
            )));
        }
        return Ok(());
    }

    for (src_name, flat, eff2) in to_merge {
        let pdf2 = if flat { "lnU" } else { "lnN" };
        // Ensure target `name1` exists with compatible pdf
        if card.shape_systs.iter().any(|s| s.name == name1)
            || card.gammas.iter().any(|g| g.name == name1)
        {
            return Err(DatacardError(format!(
                "nuisance edit merge: target '{name1}' has incompatible pdf type (expected {pdf2})"
            )));
        }
        let idx1 = match card.lognormals.iter().position(|l| l.name == name1) {
            Some(i) => {
                if card.lognormals[i].flat != flat {
                    return Err(DatacardError(format!(
                        "nuisance edit merge: target '{name1}' has different pdf than '{src_name}' ({pdf2})"
                    )));
                }
                i
            }
            None => {
                card.lognormals.push(LogNormal {
                    name: name1.to_string(),
                    effects: Vec::new(),
                    flat,
                });
                ensure_systematic_record(card, name1, pdf2);
                card.lognormals.len() - 1
            }
        };
        let (b, p) = &card.cells[eff2.cell];
        let ctx = format!("nuisance edit merge {name1} <- {src_name} on ({b}, {p})");
        if let Some(eff1) = card.lognormals[idx1]
            .effects
            .iter_mut()
            .find(|e| e.cell == eff2.cell)
        {
            let (new_d, new_u) = quadrature_add(
                (eff1.kappa_down, eff1.kappa_up),
                (eff2.kappa_down, eff2.kappa_up),
                &ctx,
            )?;
            eff1.kappa_down = new_d;
            eff1.kappa_up = new_u;
        } else {
            card.lognormals[idx1].effects.push(eff2);
        }
        card.lognormals[idx1].effects.sort_by_key(|e| e.cell);
    }

    card.lognormals.retain(|l| !l.effects.is_empty());
    for src in source_names {
        cleanup_removed_name(card, &src);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_split(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    old_name: &str,
    new_name1: &str,
    new_name2: &str,
    value1: &str,
    value2: Option<&str>,
    options: &[String],
) -> Result<(), DatacardError> {
    let proc_m = Matcher::new(process, false)?;
    let chan_m = Matcher::new(channel, true)?;
    let old_re = compile_fullmatch(old_name, false)?;
    let ifexists = has_opt(options, "ifexists");

    let mut found_proc = false;
    let mut lnn_splits: Vec<(String, bool, Vec<Effect>)> = Vec::new();
    let mut shape_splits = Vec::new();

    for ln in &mut card.lognormals {
        if !old_re.is_match(&ln.name) {
            continue;
        }
        let mut matched = Vec::new();
        ln.effects.retain(|e| {
            let (b, p) = &card.cells[e.cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                matched.push(*e);
                false
            } else {
                true
            }
        });
        if !matched.is_empty()
            || card
                .cells
                .iter()
                .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
        {
            found_proc = true;
        }
        if !matched.is_empty() {
            lnn_splits.push((ln.name.clone(), ln.flat, matched));
        }
    }

    for ss in &mut card.shape_systs {
        if !old_re.is_match(&ss.name) {
            continue;
        }
        let mut matched = Vec::new();
        ss.scales.retain(|&(cell, sc)| {
            let (b, p) = &card.cells[cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                matched.push((cell, sc));
                false
            } else {
                true
            }
        });
        if !matched.is_empty()
            || card
                .cells
                .iter()
                .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
        {
            found_proc = true;
        }
        if !matched.is_empty() {
            shape_splits.push((ss.name.clone(), ss.kind.clone(), matched));
        }
    }

    if !found_proc && channel != "*" {
        if !ifexists {
            return Err(DatacardError(format!(
                "nuisance edit split {process} {channel} {old_name}: found nothing (pass 'ifexists' to allow)"
            )));
        }
        return Ok(());
    }

    let fraction = if value2.is_none() {
        let f: f64 = value1
            .parse()
            .ok()
            .filter(|x: &f64| x.is_finite() && *x > 0.0 && *x < 1.0)
            .ok_or_else(|| {
                DatacardError(format!(
                    "nuisance edit split: single-value split requires a fraction in (0, 1), got '{value1}' (or pass two explicit values <val1> <val2>)"
                ))
            })?;
        Some((f, (1.0 - f * f).sqrt()))
    } else {
        None
    };

    // Materialize LogNormal splits
    for (src_name, flat, effects) in lnn_splits {
        let pdf = if flat { "lnU" } else { "lnN" };
        let explicit = match value2 {
            Some(v2) => Some((
                parse_lnn_value(value1, "nuisance edit split")?,
                parse_lnn_value(v2, "nuisance edit split")?,
            )),
            None => None,
        };
        let add_eff =
            |card: &mut Datacard, target_name: &str, cell: usize, eff: Option<(f64, f64)>| {
                let Some((kd, ku)) = eff else { return };
                let idx = match card.lognormals.iter().position(|l| l.name == target_name) {
                    Some(i) => i,
                    None => {
                        card.lognormals.push(LogNormal {
                            name: target_name.to_string(),
                            effects: Vec::new(),
                            flat,
                        });
                        ensure_systematic_record(card, target_name, pdf);
                        card.lognormals.len() - 1
                    }
                };
                if let Some(existing) = card.lognormals[idx]
                    .effects
                    .iter_mut()
                    .find(|e| e.cell == cell)
                {
                    existing.kappa_down = kd;
                    existing.kappa_up = ku;
                } else {
                    card.lognormals[idx].effects.push(Effect {
                        cell,
                        kappa_down: kd,
                        kappa_up: ku,
                    });
                }
                card.lognormals[idx].effects.sort_by_key(|e| e.cell);
            };
        for e in effects {
            let (e1, e2) = if let Some((f1, f2)) = fraction {
                (
                    Some((e.kappa_down.powf(f1), e.kappa_up.powf(f1))),
                    Some((e.kappa_down.powf(f2), e.kappa_up.powf(f2))),
                )
            } else if let Some(pair) = explicit {
                pair
            } else {
                return Err(DatacardError(
                    "nuisance edit split: internal error resolving split values".into(),
                ));
            };
            add_eff(card, new_name1, e.cell, e1);
            add_eff(card, new_name2, e.cell, e2);
        }
        // Update groups containing `src_name`
        for (_, members) in &mut card.groups {
            if members.iter().any(|m| m == &src_name) {
                if card.lognormals.iter().any(|l| l.name == new_name1)
                    && !members.iter().any(|m| m == new_name1)
                {
                    members.push(new_name1.to_string());
                }
                if card.lognormals.iter().any(|l| l.name == new_name2)
                    && !members.iter().any(|m| m == new_name2)
                {
                    members.push(new_name2.to_string());
                }
            }
        }
    }

    // Materialize ShapeSyst splits
    for (src_name, kind, scales) in shape_splits {
        let explicit_scales = match value2 {
            Some(v2) => {
                let s1 = if value1 == "-" {
                    0.0
                } else {
                    value1.parse::<f64>().map_err(|_| {
                        DatacardError(format!(
                            "nuisance edit split: invalid shape scale '{value1}'"
                        ))
                    })?
                };
                let s2 = if v2 == "-" {
                    0.0
                } else {
                    v2.parse::<f64>().map_err(|_| {
                        DatacardError(format!("nuisance edit split: invalid shape scale '{v2}'"))
                    })?
                };
                Some((s1, s2))
            }
            None => None,
        };
        let add_shape = |card: &mut Datacard,
                         target_name: &str,
                         cell: usize,
                         sc: f64,
                         b: &str,
                         p: &str,
                         orig_hist_syst: &str,
                         was_flipped: bool| {
            if sc == 0.0 {
                return;
            }
            let idx = match card.shape_systs.iter().position(|s| s.name == target_name) {
                Some(i) => i,
                None => {
                    card.shape_systs.push(ShapeSyst {
                        name: target_name.to_string(),
                        kind: kind.clone(),
                        scales: Vec::new(),
                    });
                    ensure_systematic_record(card, target_name, &kind);
                    card.shape_systs.len() - 1
                }
            };
            if let Some(existing) = card.shape_systs[idx]
                .scales
                .iter_mut()
                .find(|(c, _)| *c == cell)
            {
                existing.1 = sc;
            } else {
                card.shape_systs[idx].scales.push((cell, sc));
            }
            card.shape_systs[idx].scales.sort_by_key(|(c, _)| *c);
            // Record `(new, bin, process) -> original_hist_syst` so shape loading finds Up/Down
            // templates under the original systematic name (`REV-PHYS-07.1`).
            card.shape_rename_map.insert(
                (target_name.to_string(), b.to_string(), p.to_string()),
                orig_hist_syst.to_string(),
            );
            if was_flipped {
                card.flipped_shapes
                    .insert((target_name.to_string(), b.to_string(), p.to_string()));
            }
        };
        for (cell, orig_sc) in scales {
            let (s1, s2) = if let Some((f1, f2)) = fraction {
                (orig_sc * f1, orig_sc * f2)
            } else if let Some(pair) = explicit_scales {
                pair
            } else {
                return Err(DatacardError(
                    "nuisance edit split: internal error resolving split shape scales".into(),
                ));
            };
            let (b, p) = card.cells[cell].clone();
            let orig_hist_syst = card
                .shape_rename_map
                .remove(&(src_name.clone(), b.clone(), p.clone()))
                .unwrap_or_else(|| src_name.clone());
            let was_flipped = card
                .flipped_shapes
                .remove(&(src_name.clone(), b.clone(), p.clone()));
            add_shape(
                card,
                new_name1,
                cell,
                s1,
                &b,
                &p,
                &orig_hist_syst,
                was_flipped,
            );
            add_shape(
                card,
                new_name2,
                cell,
                s2,
                &b,
                &p,
                &orig_hist_syst,
                was_flipped,
            );
        }
        for (_, members) in &mut card.groups {
            if members.iter().any(|m| m == &src_name) {
                if card.shape_systs.iter().any(|s| s.name == new_name1)
                    && !members.iter().any(|m| m == new_name1)
                {
                    members.push(new_name1.to_string());
                }
                if card.shape_systs.iter().any(|s| s.name == new_name2)
                    && !members.iter().any(|m| m == new_name2)
                {
                    members.push(new_name2.to_string());
                }
            }
        }
    }

    // Remove emptied source nuisances and prune from groups
    let empty_lnns: Vec<String> = card
        .lognormals
        .iter()
        .filter(|l| l.effects.is_empty())
        .map(|l| l.name.clone())
        .collect();
    card.lognormals.retain(|l| !l.effects.is_empty());
    for n in empty_lnns {
        cleanup_removed_name(card, &n);
    }

    let empty_shapes: Vec<String> = card
        .shape_systs
        .iter()
        .filter(|s| s.scales.is_empty())
        .map(|s| s.name.clone())
        .collect();
    card.shape_systs.retain(|s| !s.scales.is_empty());
    for n in empty_shapes {
        cleanup_removed_name(card, &n);
    }

    Ok(())
}

fn apply_freeze(
    card: &mut Datacard,
    pattern: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let pat = compile_fullmatch(pattern, false)?;
    let ifexists = has_opt(options, "ifexists");

    // Search ALL parameter containers (fixes NuisanceModifier.py:388-397 short-circuit bug!).
    let mut matched: Vec<String> = Vec::new();
    let all_names = card
        .flat_params
        .iter()
        .chain(card.rate_params.iter().map(|r| &r.name))
        .chain(card.formulas.iter().map(|f| &f.name))
        .chain(card.discretes.iter().map(|d| &d.name))
        .chain(card.ext_args.iter().map(|(n, ..)| n))
        .chain(card.lognormals.iter().map(|l| &l.name))
        .chain(card.shape_systs.iter().map(|s| &s.name))
        .chain(card.gammas.iter().map(|g| &g.name))
        .chain(card.params.iter().map(|p| &p.name));

    for name in all_names {
        if pat.is_match(name) && !matched.contains(name) {
            matched.push(name.clone());
        }
    }

    if matched.is_empty() {
        if ifexists {
            return Ok(());
        }
        return Err(DatacardError(format!(
            "nuisance edit freeze '{pattern}': found nothing (pass 'ifexists' to allow)"
        )));
    }

    for name in matched {
        if !card.frozen_nuisances.contains(&name) {
            card.frozen_nuisances.push(name.clone());
        }
        if !card.constants.contains(&name) {
            card.constants.push(name);
        }
    }
    Ok(())
}

fn apply_flip(
    card: &mut Datacard,
    process: &str,
    channel: &str,
    name: &str,
    options: &[String],
) -> Result<(), DatacardError> {
    let proc_m = Matcher::new(process, false)?;
    let chan_m = Matcher::new(channel, true)?;
    let name_re = compile_fullmatch(name, false)?;
    let ifexists = has_opt(options, "ifexists");
    let p2n = has_opt(options, "p2n");
    let n2p = has_opt(options, "n2p");
    // Documented extension (Owner Decision D2): when neither `p2n` nor `n2p` is passed,
    // flip unconditionally; `shape` nuisances are also flipped via `flipped_shapes`.
    let unconditional = !p2n && !n2p;

    let mut found_proc = false;

    for ln in &mut card.lognormals {
        if !name_re.is_match(&ln.name) {
            continue;
        }
        let mut matched_cell = false;
        for eff in &mut ln.effects {
            let (b, p) = &card.cells[eff.cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                matched_cell = true;
                // Match Combine `NuisanceModifier.py:407-452` (`doFlipNuisance`):
                // - symmetric `k` is stored as `(1/k, k)`, so `k > 1 <=> kappa_down < 1` (`p2n`)
                //   and `k < 1 <=> kappa_down > 1` (`n2p`);
                // - asymmetric `kappaLow/kappaHigh` keys strictly on `kappaLow < 1` (`p2n`)
                //   and `kappaLow > 1` (`n2p`).
                let is_pos = eff.kappa_down < 1.0;
                let is_neg = eff.kappa_down > 1.0;
                let should_flip = unconditional || (p2n && is_pos) || (n2p && is_neg);
                if should_flip {
                    // Matches Combine `NuisanceModifier.py::doFlipNuisance`: inverts both factors
                    // (`1/kd`, `1/ku`) so f(theta) -> 1/f(theta) (identical to swapping for symmetric lnN).
                    eff.kappa_down = 1.0 / eff.kappa_down;
                    eff.kappa_up = 1.0 / eff.kappa_up;
                }
            }
        }
        if matched_cell
            || card
                .cells
                .iter()
                .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
        {
            found_proc = true;
        }
    }

    for ss in &card.shape_systs {
        if !name_re.is_match(&ss.name) {
            continue;
        }
        let mut matched_cell = false;
        for &(cell, _) in &ss.scales {
            let (b, p) = &card.cells[cell];
            if chan_m.is_match(b) && proc_m.is_match(p) {
                matched_cell = true;
                let key = (ss.name.clone(), b.clone(), p.clone());
                if !card.flipped_shapes.remove(&key) {
                    card.flipped_shapes.insert(key);
                }
            }
        }
        if matched_cell
            || card
                .cells
                .iter()
                .any(|(b, p)| chan_m.is_match(b) && proc_m.is_match(p))
        {
            found_proc = true;
        }
    }

    if !found_proc && channel != "*" && !ifexists {
        return Err(DatacardError(format!(
            "nuisance edit flip {process} {channel} {name}: found nothing (pass 'ifexists' to allow)"
        )));
    }
    Ok(())
}
