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

use crate::cards::nuisance_edit::{compile_fullmatch, NuisanceEdit};
use crate::datacard::{
    self, AutoMcStats, Constr, Datacard, Discrete, Effect, Gamma, LogNormal, Param, RateFormula,
    RateParam, ShapeSyst, ShapesLine,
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
    if inputs.is_empty() {
        return Err("no input datacards specified".into());
    }
    let mut loaded: Vec<(Option<String>, Datacard)> = Vec::with_capacity(inputs.len());
    for (label, path) in inputs {
        let path_str = path.to_string_lossy();
        let card = datacard::read_raw(&path_str).map_err(|e| e.0)?;
        loaded.push((label.clone(), card));
    }
    combine_datacards(&loaded, opts)
}

/// Internal merged systematic representation during combination.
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

fn compile_channel_filters(patterns: &[String], flag: &str) -> Result<Vec<Regex>, String> {
    let mut out = Vec::with_capacity(patterns.len());
    for pat in patterns {
        if pat.is_empty() {
            continue;
        }
        // Combine's isVetoed / isIncluded uses Python `re.match` (start-anchored).
        let anchored = format!("^(?:{pat})");
        let re = Regex::new(&anchored).map_err(|e| format!("invalid {flag} regex '{pat}': {e}"))?;
        out.push(re);
    }
    Ok(out)
}

fn is_vetoed(b_in: &str, xc: &[Regex]) -> bool {
    xc.iter().any(|re| re.is_match(b_in))
}

fn is_included(b_in: &str, ic: &[Regex]) -> bool {
    ic.is_empty() || ic.iter().any(|re| re.is_match(b_in))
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
    let (t_abs, b_abs) = match (target.is_absolute(), base_dir.is_absolute()) {
        (true, true) | (false, false) => (normalize_path(target), normalize_path(base_dir)),
        (true, false) => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            (normalize_path(target), normalize_path(&cwd.join(base_dir)))
        }
        (false, true) => {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            (normalize_path(&cwd.join(target)), normalize_path(base_dir))
        }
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

    let mut common = 0;
    while common < t_comps.len() && common < b_comps.len() && t_comps[common] == b_comps[common] {
        common += 1;
    }

    let mut rel = PathBuf::new();
    for comp in &b_comps[common..] {
        if matches!(comp, Component::Normal(_)) {
            rel.push("..");
        } else if matches!(comp, Component::ParentDir) {
            // Cannot step down through an unknown parent; fall back to target path
            return t_abs;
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
    let joined = if card_dir.as_os_str().is_empty() || card_dir == Path::new(".") {
        normalize_path(Path::new(file))
    } else {
        normalize_path(&card_dir.join(file))
    };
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

fn is_symmetric_effect(e: &Effect) -> bool {
    (e.kappa_down * e.kappa_up - 1.0).abs() <= 1e-12 * e.kappa_up.max(1.0)
}

fn ensure_qmark(kind: &str) -> String {
    if kind.ends_with('?') {
        kind.to_string()
    } else {
        format!("{kind}?")
    }
}

fn convert_lnn_to_shape(
    effects: Vec<Effect>,
    kind: String,
    extra_scales: Vec<(usize, f64)>,
    extra_asym: HashMap<usize, (f64, f64)>,
) -> MergedSyst {
    let mut scales = Vec::with_capacity(effects.len() + extra_scales.len());
    let mut asym = extra_asym;
    for e in effects {
        if is_symmetric_effect(&e) {
            scales.push((e.cell, e.kappa_up));
        } else {
            scales.push((e.cell, 1.0));
            asym.insert(e.cell, (e.kappa_down, e.kappa_up));
        }
    }
    scales.extend(extra_scales);
    scales.sort_by_key(|(c, _)| *c);
    MergedSyst::Shape {
        kind: ensure_qmark(&kind),
        scales,
        asym,
    }
}

/// Rewrite a single `NuisanceEdit` from one input card to the combined card's channel & process scope.
fn rewrite_edit(
    edit: &NuisanceEdit,
    singlebin: bool,
    label_raw: &str,
    orig_bins: &[String],
    retained_bins: &[(String, String)],
    retained_procs: &[String],
) -> Option<NuisanceEdit> {
    let rewrite_chan_proc =
        |proc_pat: &str, chan_pat: &str, opts: &[String]| -> (String, String, Vec<String>) {
            let mut new_opts = opts.to_vec();
            let new_chan = if chan_pat == "*" {
                if !new_opts.iter().any(|o| o == "ifexists") {
                    new_opts.push("ifexists".into());
                }
                if retained_bins.len() == 1 {
                    retained_bins[0].1.clone()
                } else {
                    let alts: Vec<&str> = retained_bins
                        .iter()
                        .map(|(_, bout)| bout.as_str())
                        .collect();
                    format!("({})", alts.join("|"))
                }
            } else if singlebin {
                let b0 = &orig_bins[0];
                let bout = &retained_bins[0].1;
                if compile_fullmatch(chan_pat, true).is_ok_and(|re| re.is_match(b0)) {
                    bout.clone()
                } else if label_raw == "." {
                    chan_pat.to_string()
                } else {
                    format!("{label_raw}_{chan_pat}")
                }
            } else if label_raw == "." {
                chan_pat.to_string()
            } else {
                let inner = chan_pat.trim_start_matches('^').trim_end_matches('$');
                if inner.contains('|') {
                    format!("{label_raw}_(?:{inner})")
                } else {
                    format!("{label_raw}_{inner}")
                }
            };

            let new_proc = if proc_pat == "*" {
                if !new_opts.iter().any(|o| o == "ifexists") {
                    new_opts.push("ifexists".into());
                }
                if retained_procs.len() == 1 {
                    retained_procs[0].clone()
                } else {
                    format!("({})", retained_procs.join("|"))
                }
            } else {
                proc_pat.to_string()
            };

            (new_proc, new_chan, new_opts)
        };

    match edit {
        NuisanceEdit::ChangePdf { .. }
        | NuisanceEdit::Freeze { .. }
        | NuisanceEdit::Rename {
            process: None,
            channel: None,
            ..
        } => Some(edit.clone()),
        NuisanceEdit::Add {
            process,
            channel,
            name,
            pdf,
            gm_n,
            value,
            options,
        } => {
            let (p, c, opts) = rewrite_chan_proc(process, channel, options);
            Some(NuisanceEdit::Add {
                process: p,
                channel: c,
                name: name.clone(),
                pdf: pdf.clone(),
                gm_n: *gm_n,
                value: value.clone(),
                options: opts,
            })
        }
        NuisanceEdit::Drop {
            process,
            channel,
            name,
            options,
        } => {
            let (p, c, opts) = rewrite_chan_proc(process, channel, options);
            Some(NuisanceEdit::Drop {
                process: p,
                channel: c,
                name: name.clone(),
                options: opts,
            })
        }
        NuisanceEdit::Rename {
            process: Some(process),
            channel: Some(channel),
            old_name,
            new_name,
            options,
        } => {
            let (p, c, opts) = rewrite_chan_proc(process, channel, options);
            Some(NuisanceEdit::Rename {
                process: Some(p),
                channel: Some(c),
                old_name: old_name.clone(),
                new_name: new_name.clone(),
                options: opts,
            })
        }
        NuisanceEdit::Rename { .. } => Some(edit.clone()),
        NuisanceEdit::Merge {
            process,
            channel,
            name1,
            name2,
            options,
        } => {
            let (p, c, opts) = rewrite_chan_proc(process, channel, options);
            Some(NuisanceEdit::Merge {
                process: p,
                channel: c,
                name1: name1.clone(),
                name2: name2.clone(),
                options: opts,
            })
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
            let (p, c, opts) = rewrite_chan_proc(process, channel, options);
            Some(NuisanceEdit::Split {
                process: p,
                channel: c,
                old_name: old_name.clone(),
                new_name1: new_name1.clone(),
                new_name2: new_name2.clone(),
                value1: value1.clone(),
                value2: value2.clone(),
                options: opts,
            })
        }
        NuisanceEdit::Flip {
            process,
            channel,
            name,
            options,
        } => {
            let (p, c, opts) = rewrite_chan_proc(process, channel, options);
            Some(NuisanceEdit::Flip {
                process: p,
                channel: c,
                name: name.clone(),
                options: opts,
            })
        }
    }
}

/// Combine already-parsed [`Datacard`] values into a single combined [`Datacard`].
pub fn combine_datacards(
    inputs: &[(Option<String>, Datacard)],
    opts: &CombineCardsOptions,
) -> Result<Datacard, String> {
    if inputs.is_empty() {
        return Err("no input datacards specified".into());
    }
    let xc_res = compile_channel_filters(&opts.xc, "--xc")?;
    let ic_res = compile_channel_filters(&opts.ic, "--ic")?;

    let any_has_shapes = inputs.iter().any(|(_, c)| !c.shapes.is_empty());

    let mut out_bins: Vec<String> = Vec::new();
    let mut out_obs: Vec<f64> = Vec::new();
    let mut out_cells: Vec<(String, String)> = Vec::new();
    let mut out_rates: Vec<f64> = Vec::new();
    let mut out_signals: HashSet<String> = HashSet::new();
    let mut out_shapes: Vec<ShapesLine> = Vec::new();
    let mut out_params: Vec<Param> = Vec::new();
    let mut out_rate_params: Vec<RateParam> = Vec::new();
    let mut out_formulas: Vec<RateFormula> = Vec::new();
    type ExtArgEntry = (String, f64, Option<(f64, f64)>);
    let mut out_ext_args: Vec<ExtArgEntry> = Vec::new();
    let mut out_ext_const: HashMap<String, bool> = HashMap::new();
    let mut out_constants: Vec<String> = Vec::new();
    let mut out_frozen: Vec<String> = Vec::new();
    let mut out_flat_params: Vec<String> = Vec::new();
    let mut out_auto: Vec<AutoMcStats> = Vec::new();
    let mut out_groups: Vec<(String, Vec<String>)> = Vec::new();
    let mut out_constrs: Vec<Constr> = Vec::new();
    let mut out_discretes: Vec<Discrete> = Vec::new();
    let mut out_nofloat: HashSet<String> = HashSet::new();
    let mut local_edits: Vec<NuisanceEdit> = Vec::new();
    let mut global_renames: Vec<NuisanceEdit> = Vec::new();

    let mut syst_order: Vec<String> = Vec::new();
    let mut merged_systs: HashMap<String, MergedSyst> = HashMap::new();

    // Signal/background consistency check across all cards: process -> (is_signal, first_channel)
    let mut proc_kind: HashMap<String, (bool, String)> = HashMap::new();
    let mut seen_out_bins: HashSet<String> = HashSet::new();

    for (ich, (label_opt, card)) in inputs.iter().enumerate() {
        let label_raw = match label_opt {
            Some(l) => l.clone(),
            None => format!("ch{}", ich + 1),
        };
        if label_raw != "." && label_raw.starts_with(|c: char| c.is_ascii_digit()) {
            return Err(format!(
                "channel label '{label_raw}' starts with a digit, which Combine refuses"
            ));
        }
        let singlebin = card.bins.len() == 1;

        // Determine retained bins and map old_bin -> bout
        let mut retained_bins: Vec<(String, String)> = Vec::new();
        let mut bin_map: HashMap<String, String> = HashMap::new();
        for (bi, b) in card.bins.iter().enumerate() {
            let bout = if label_raw == "." {
                b.clone()
            } else if singlebin {
                label_raw.clone()
            } else {
                format!("{label_raw}_{b}")
            };
            // CARD-06: match `--xc` and `--ic` ONLY against `b_in` (the label for single-bin cards,
            // the input bin name for multi-bin cards), matching `combineCards.py:286, 301-334`.
            let b_in = if singlebin && label_raw != "." {
                label_raw.as_str()
            } else {
                b.as_str()
            };
            if is_vetoed(b_in, &xc_res) || !is_included(b_in, &ic_res) {
                continue;
            }
            if bout.starts_with(|c: char| c.is_ascii_digit()) {
                return Err(format!(
                    "combined channel '{bout}' starts with a digit, which Combine refuses"
                ));
            }
            if !seen_out_bins.insert(bout.clone()) {
                return Err(format!(
                    "duplicate channel name '{bout}' across input cards; supply distinct labels"
                ));
            }
            out_bins.push(bout.clone());
            out_obs.push(card.observation[bi]);
            retained_bins.push((b.clone(), bout.clone()));
            bin_map.insert(b.clone(), bout);
        }

        if retained_bins.is_empty() {
            continue;
        }

        // Build cells for retained bins (signals first, then backgrounds within each bin, matching combineCards.py)
        let mut cell_remap: HashMap<usize, usize> = HashMap::new();
        let mut retained_procs: Vec<String> = Vec::new();
        for (old_bin, bout) in &retained_bins {
            for pass_signal in [true, false] {
                for (old_idx, (cb, cp)) in card.cells.iter().enumerate() {
                    if cb != old_bin {
                        continue;
                    }
                    let is_sig = card.signals.contains(cp);
                    if is_sig != pass_signal {
                        continue;
                    }
                    if let Some(&(prev_sig, ref prev_bin)) = proc_kind.get(cp) {
                        if prev_sig != is_sig {
                            return Err(format!(
                                "process '{cp}' is {} in channel '{bout}' and {} in channel '{prev_bin}'",
                                if is_sig { "signal" } else { "background" },
                                if prev_sig { "signal" } else { "background" }
                            ));
                        }
                    } else {
                        proc_kind.insert(cp.clone(), (is_sig, bout.clone()));
                    }
                    if is_sig {
                        out_signals.insert(cp.clone());
                    }
                    if !retained_procs.contains(cp) {
                        retained_procs.push(cp.clone());
                    }
                    let new_idx = out_cells.len();
                    out_cells.push((bout.clone(), cp.clone()));
                    out_rates.push(card.rates[old_idx]);
                    cell_remap.insert(old_idx, new_idx);
                }
            }
        }

        // Shapes lines (or FAKE synthesis when combining a counting card with a shape card)
        if !card.shapes.is_empty() {
            for (old_bin, bout) in &retained_bins {
                let mut covered_procs: HashSet<&str> = HashSet::new();
                for s in card.shapes.iter().filter(|l| l.channel == *old_bin) {
                    covered_procs.insert(s.process.as_str());
                    out_shapes.push(rewrite_shape_line(
                        s,
                        old_bin,
                        bout,
                        &card.path,
                        opts.out_dir.as_deref(),
                    ));
                }
                for s in card.shapes.iter().filter(|l| l.channel == "*") {
                    if covered_procs.contains(s.process.as_str()) {
                        continue;
                    }
                    out_shapes.push(rewrite_shape_line(
                        s,
                        old_bin,
                        bout,
                        &card.path,
                        opts.out_dir.as_deref(),
                    ));
                }
            }
        } else if any_has_shapes {
            for (_, bout) in &retained_bins {
                out_shapes.push(ShapesLine {
                    process: "*".into(),
                    channel: bout.clone(),
                    file: "FAKE".into(),
                    histogram: String::new(),
                    systematic: None,
                });
            }
        }

        // Track nofloat nuisances
        for nf in &card.nofloat {
            out_nofloat.insert(nf.clone());
        }

        // Merge table systematics: LogNormal (`lnN`/`lnU`)
        for ln in &card.lognormals {
            let remapped: Vec<Effect> = ln
                .effects
                .iter()
                .filter_map(|e| {
                    cell_remap.get(&e.cell).map(|&nc| Effect {
                        cell: nc,
                        kappa_down: e.kappa_down,
                        kappa_up: e.kappa_up,
                    })
                })
                .collect();
            match merged_systs.remove(&ln.name) {
                None => {
                    syst_order.push(ln.name.clone());
                    merged_systs.insert(
                        ln.name.clone(),
                        MergedSyst::LogNormal {
                            flat: ln.flat,
                            effects: remapped,
                        },
                    );
                }
                Some(MergedSyst::LogNormal { flat, mut effects }) if flat == ln.flat => {
                    effects.extend(remapped);
                    effects.sort_by_key(|e| e.cell);
                    merged_systs.insert(ln.name.clone(), MergedSyst::LogNormal { flat, effects });
                }
                Some(MergedSyst::Shape { kind, scales, asym }) if !ln.flat => {
                    // Promote shape + lnN -> shape?
                    let promoted = convert_lnn_to_shape(remapped, kind, scales, asym);
                    merged_systs.insert(ln.name.clone(), promoted);
                }
                Some(other) => {
                    let other_kind = match other {
                        MergedSyst::LogNormal { flat: true, .. } => "lnU".to_string(),
                        MergedSyst::LogNormal { flat: false, .. } => "lnN".to_string(),
                        MergedSyst::Gamma { .. } => "gmN".to_string(),
                        MergedSyst::Shape { kind, .. } => kind,
                    };
                    let cur_kind = if ln.flat { "lnU" } else { "lnN" };
                    return Err(format!(
                        "systematic '{}' in '{}' has pdf '{cur_kind}', conflicting with '{other_kind}' in an earlier card",
                        ln.name, card.path
                    ));
                }
            }
        }

        // Merge table systematics: Gamma (`gmN`)
        for g in &card.gammas {
            let remapped: Vec<(usize, f64)> = g
                .alphas
                .iter()
                .filter_map(|&(c, a)| cell_remap.get(&c).map(|&nc| (nc, a)))
                .collect();
            match merged_systs.remove(&g.name) {
                None => {
                    syst_order.push(g.name.clone());
                    merged_systs.insert(
                        g.name.clone(),
                        MergedSyst::Gamma {
                            n: g.n,
                            alphas: remapped,
                        },
                    );
                }
                Some(MergedSyst::Gamma { n, mut alphas }) => {
                    if !floats_close(n, g.n) {
                        return Err(format!(
                            "systematic '{}' in '{}' has gmN N={}, conflicting with N={n} in an earlier card",
                            g.name, card.path, g.n
                        ));
                    }
                    alphas.extend(remapped);
                    alphas.sort_by_key(|(c, _)| *c);
                    merged_systs.insert(g.name.clone(), MergedSyst::Gamma { n, alphas });
                }
                Some(other) => {
                    let other_kind = match other {
                        MergedSyst::LogNormal { flat: true, .. } => "lnU".to_string(),
                        MergedSyst::LogNormal { flat: false, .. } => "lnN".to_string(),
                        MergedSyst::Gamma { .. } => "gmN".to_string(),
                        MergedSyst::Shape { kind, .. } => kind,
                    };
                    return Err(format!(
                        "systematic '{}' in '{}' has pdf 'gmN', conflicting with '{other_kind}' in an earlier card",
                        g.name, card.path
                    ));
                }
            }
        }

        // Merge table systematics: Shape (`shape*`)
        for ss in &card.shape_systs {
            let mut remapped_scales = Vec::new();
            let mut remapped_asym = HashMap::new();
            for &(c, sc) in &ss.scales {
                if let Some(&nc) = cell_remap.get(&c) {
                    remapped_scales.push((nc, sc));
                    if let Some(&asym) = card.shape_opt_asym.get(&(ss.name.clone(), c)) {
                        remapped_asym.insert(nc, asym);
                    }
                }
            }
            match merged_systs.remove(&ss.name) {
                None => {
                    syst_order.push(ss.name.clone());
                    merged_systs.insert(
                        ss.name.clone(),
                        MergedSyst::Shape {
                            kind: ss.kind.clone(),
                            scales: remapped_scales,
                            asym: remapped_asym,
                        },
                    );
                }
                Some(MergedSyst::Shape {
                    kind,
                    mut scales,
                    mut asym,
                }) => {
                    let base_old = kind.trim_end_matches('?');
                    let base_new = ss.kind.trim_end_matches('?');
                    if base_old != base_new {
                        return Err(format!(
                            "systematic '{}' in '{}' has pdf '{}', conflicting with '{kind}' in an earlier card",
                            ss.name, card.path, ss.kind
                        ));
                    }
                    let merged_kind = if kind.ends_with('?') || ss.kind.ends_with('?') {
                        format!("{base_old}?")
                    } else {
                        kind
                    };
                    scales.extend(remapped_scales);
                    scales.sort_by_key(|(c, _)| *c);
                    asym.extend(remapped_asym);
                    merged_systs.insert(
                        ss.name.clone(),
                        MergedSyst::Shape {
                            kind: merged_kind,
                            scales,
                            asym,
                        },
                    );
                }
                Some(MergedSyst::LogNormal {
                    flat: false,
                    effects,
                }) => {
                    // Promote lnN + shape -> shape?
                    let promoted = convert_lnn_to_shape(
                        effects,
                        ss.kind.clone(),
                        remapped_scales,
                        remapped_asym,
                    );
                    merged_systs.insert(ss.name.clone(), promoted);
                }
                Some(other) => {
                    let other_kind = match other {
                        MergedSyst::LogNormal { flat: true, .. } => "lnU".to_string(),
                        MergedSyst::LogNormal { flat: false, .. } => "lnN".to_string(),
                        MergedSyst::Gamma { .. } => "gmN".to_string(),
                        MergedSyst::Shape { kind, .. } => kind,
                    };
                    return Err(format!(
                        "systematic '{}' in '{}' has pdf '{}', conflicting with '{other_kind}' in an earlier card",
                        ss.name, card.path, ss.kind
                    ));
                }
            }
        }

        // Deduplicate & validate `param` definitions (fixes combineCards.py's a[1] != a[1] bug!)
        for p in &card.params {
            if let Some(prev) = out_params.iter().find(|x| x.name == p.name) {
                if !floats_close(prev.mean, p.mean)
                    || !floats_close(prev.sigma_down, p.sigma_down)
                    || !floats_close(prev.sigma_up, p.sigma_up)
                    || !ranges_close(prev.range, p.range)
                {
                    return Err(format!(
                        "conflicting param definition for '{}' in '{}': ({}, {}/{}, {:?}) vs ({}, {}/{}, {:?})",
                        p.name,
                        card.path,
                        prev.mean,
                        prev.sigma_down,
                        prev.sigma_up,
                        prev.range,
                        p.mean,
                        p.sigma_down,
                        p.sigma_up,
                        p.range
                    ));
                }
            } else {
                out_params.push(p.clone());
            }
        }

        // Deduplicate & validate `extArg` definitions
        for (name, val, range) in &card.ext_args {
            let is_const = card.constants.contains(name) && !card.frozen_nuisances.contains(name);
            if let Some(prev) = out_ext_args.iter().find(|(n, ..)| n == name) {
                let prev_const = out_ext_const.get(name).copied().unwrap_or(false);
                if !floats_close(prev.1, *val)
                    || !ranges_close(prev.2, *range)
                    || prev_const != is_const
                {
                    return Err(format!(
                        "conflicting extArg definition for '{name}' in '{}': value/range/const mismatch",
                        card.path
                    ));
                }
            } else {
                out_ext_args.push((name.clone(), *val, *range));
                out_ext_const.insert(name.clone(), is_const);
                if is_const && !out_constants.contains(name) {
                    out_constants.push(name.clone());
                }
            }
        }

        // `flatParam` deduplication
        for fp in &card.flat_params {
            if !out_flat_params.contains(fp) {
                out_flat_params.push(fp.clone());
            }
        }

        // `discrete` uniqueness check across cards (matching combineCards.py:297-301)
        for d in &card.discretes {
            if out_discretes.iter().any(|x| x.name == d.name) {
                return Err(format!(
                    "cannot correlate discrete nuisance '{}' across cards; rename it in one",
                    d.name
                ));
            }
            out_discretes.push(d.clone());
        }

        // `constr` deduplication & conflict check
        for c in &card.constrs {
            if let Some(prev) = out_constrs.iter().find(|x| x.name == c.name) {
                if prev.formula != c.formula
                    || prev.args != c.args
                    || !floats_close(prev.delta, c.delta)
                {
                    return Err(format!(
                        "conflicting constr definition for '{}' in '{}'",
                        c.name, card.path
                    ));
                }
            } else {
                out_constrs.push(c.clone());
            }
        }

        // Rewrite `rateParam` targets scoped to this card's retained bins & processes
        for rp in &card.rate_params {
            let rewritten = rewrite_rate_targets(&rp.targets, card, &bin_map, &cell_remap);
            if rewritten.is_empty() {
                continue;
            }
            if let Some(existing) = out_rate_params.iter_mut().find(|r| r.name == rp.name) {
                for t in rewritten {
                    if !existing.targets.contains(&t) {
                        existing.targets.push(t);
                    }
                }
            } else {
                out_rate_params.push(RateParam {
                    name: rp.name.clone(),
                    targets: rewritten,
                    initial: rp.initial,
                    bounds: rp.bounds,
                });
            }
        }

        // Rewrite `rateParam` formulas scoped to this card's retained bins & processes
        for f in &card.formulas {
            let rewritten = rewrite_rate_targets(&f.targets, card, &bin_map, &cell_remap);
            if rewritten.is_empty() {
                continue;
            }
            if let Some(existing) = out_formulas.iter_mut().find(|x| x.name == f.name) {
                if existing.text != f.text || existing.args != f.args {
                    return Err(format!(
                        "conflicting rateParam formula for '{}' in '{}': '{} ({})' vs '{} ({})'",
                        f.name,
                        card.path,
                        existing.text,
                        existing.args.join(","),
                        f.text,
                        f.args.join(",")
                    ));
                }
                for t in rewritten {
                    if !existing.targets.contains(&t) {
                        existing.targets.push(t);
                    }
                }
            } else {
                out_formulas.push(RateFormula {
                    name: f.name.clone(),
                    targets: rewritten,
                    text: f.text.clone(),
                    expr: f.expr.clone(),
                    args: f.args.clone(),
                });
            }
        }

        // Rewrite `autoMCStats` per retained channel (last matching rule in card wins, as Combine does)
        for (old_bin, bout) in &retained_bins {
            if let Some(a) = card
                .auto_mc_stats
                .iter()
                .rev()
                .find(|a| datacard::matches(&a.channel, old_bin))
            {
                out_auto.push(AutoMcStats {
                    channel: bout.clone(),
                    threshold: a.threshold,
                    include_signal: a.include_signal,
                    hist_mode: a.hist_mode,
                });
            }
        }

        // Merge `group` definitions
        for (gname, members) in &card.groups {
            if let Some(existing) = out_groups.iter_mut().find(|(g, _)| g == gname) {
                for m in members {
                    if !existing.1.contains(m) {
                        existing.1.push(m.clone());
                    }
                }
            } else {
                out_groups.push((gname.clone(), members.clone()));
            }
        }

        // Preserve any already-frozen nuisances on in-memory input cards
        for fn_name in &card.frozen_nuisances {
            if !out_frozen.contains(fn_name) {
                out_frozen.push(fn_name.clone());
            }
            if !out_constants.contains(fn_name) {
                out_constants.push(fn_name.clone());
            }
        }

        // Rewrite `nuisance edit` directives scoped to this card's retained channels/processes
        if !card.edits_applied {
            for edit in &card.nuisance_edits {
                if let Some(rewritten) = rewrite_edit(
                    edit,
                    singlebin,
                    &label_raw,
                    &card.bins,
                    &retained_bins,
                    &retained_procs,
                ) {
                    if rewritten.is_global_rename() {
                        if !global_renames.contains(&rewritten) {
                            global_renames.push(rewritten);
                        }
                    } else if !local_edits.contains(&rewritten) {
                        local_edits.push(rewritten);
                    }
                }
            }
        }
    }

    if out_bins.is_empty() {
        return Err("no channels remaining after --xc/--ic filtering".into());
    }

    // Collect combined deferred `nuisance edit` directives (local edits first, global renames last)
    let mut out_edits = local_edits;
    out_edits.extend(global_renames);

    // Names referenced by deferred `nuisance edit` directives (protected from PR #1238 pre-edit pruning)
    let edit_referenced: HashSet<String> = out_edits
        .iter()
        .flat_map(|e| match e {
            NuisanceEdit::Add { name, .. } => vec![name.clone()],
            NuisanceEdit::Drop { name, .. } => vec![name.clone()],
            NuisanceEdit::Rename {
                old_name, new_name, ..
            } => vec![old_name.clone(), new_name.clone()],
            NuisanceEdit::ChangePdf { name, .. } => vec![name.clone()],
            NuisanceEdit::Merge { name1, name2, .. } => vec![name1.clone(), name2.clone()],
            NuisanceEdit::Split {
                old_name,
                new_name1,
                new_name2,
                ..
            } => {
                vec![old_name.clone(), new_name1.clone(), new_name2.clone()]
            }
            NuisanceEdit::Freeze { name, .. } => vec![name.clone()],
            NuisanceEdit::Flip { name, .. } => vec![name.clone()],
        })
        .collect();

    // PR #1238 unused-systematic pruning (also cleans up `groups`)
    let mut pruned: HashSet<String> = HashSet::new();
    let mut out_lognormals = Vec::new();
    let mut out_gammas = Vec::new();
    let mut out_shape_systs = Vec::new();
    let mut out_shape_opt_asym: HashMap<(String, usize), (f64, f64)> = HashMap::new();
    let mut out_systematics: Vec<String> = Vec::new();
    let mut out_first_kinds: Vec<String> = Vec::new();

    for name in syst_order {
        let Some(syst) = merged_systs.remove(&name) else {
            continue;
        };
        // Match Combine (`combineCards.py:425`): prune a systematic only when every entry over
        // retained cells is `-` (do NOT drop nuisances / `lnN` on zero-rate processes, e.g. `gmN 0`,
        // `REV-PHYS-03`).
        let is_empty = match &syst {
            MergedSyst::LogNormal { effects, .. } => effects.is_empty(),
            MergedSyst::Gamma { alphas, .. } => alphas.is_empty(),
            MergedSyst::Shape { scales, asym, .. } => scales.is_empty() && asym.is_empty(),
        };
        if opts.prune_unused_systematics && is_empty && !edit_referenced.contains(&name) {
            pruned.insert(name.clone());
            out_nofloat.remove(&name);
            continue;
        }
        match syst {
            MergedSyst::LogNormal { flat, effects } => {
                let kind = if flat { "lnU" } else { "lnN" };
                out_systematics.push(name.clone());
                out_first_kinds.push(kind.into());
                out_lognormals.push(LogNormal {
                    name,
                    effects,
                    flat,
                });
            }
            MergedSyst::Gamma { n, alphas } => {
                out_systematics.push(name.clone());
                out_first_kinds.push("gmN".into());
                out_gammas.push(Gamma { name, n, alphas });
            }
            MergedSyst::Shape { kind, scales, asym } => {
                out_systematics.push(name.clone());
                out_first_kinds.push(kind.clone());
                for (c, pair) in asym {
                    out_shape_opt_asym.insert((name.clone(), c), pair);
                }
                out_shape_systs.push(ShapeSyst { name, kind, scales });
            }
        }
    }

    for p in &out_params {
        if !out_systematics.contains(&p.name) {
            out_systematics.push(p.name.clone());
            out_first_kinds.push("param".into());
        }
    }

    if !pruned.is_empty() {
        for (_, members) in &mut out_groups {
            members.retain(|m| !pruned.contains(m));
        }
        out_groups.retain(|(_, members)| !members.is_empty());
        out_frozen.retain(|n| !pruned.contains(n));
        out_constants.retain(|n| !pruned.contains(n));
    }

    // Sort `shapes` deterministically by (channel, process)
    out_shapes.sort_by(|a, b| {
        a.channel
            .cmp(&b.channel)
            .then_with(|| a.process.cmp(&b.process))
    });

    // Compute aligned process IDs (exact combineCards.py convention: signals <= 0 ending at 0, backgrounds >= 1)
    let out_process_ids = compute_process_ids(&out_cells, &out_signals);

    let edits_applied = out_edits.is_empty();
    let combined_path = match &opts.out_dir {
        Some(dir) => dir.join("combined.txt").to_string_lossy().into_owned(),
        None => "combined.txt".to_string(),
    };

    Ok(Datacard {
        path: combined_path,
        bins: out_bins,
        observation: out_obs,
        cells: out_cells,
        rates: out_rates,
        signals: out_signals,
        shapes: out_shapes,
        lognormals: out_lognormals,
        rate_params: out_rate_params,
        params: out_params,
        auto_mc_stats: out_auto,
        gammas: out_gammas,
        shape_systs: out_shape_systs,
        formulas: out_formulas,
        ext_args: out_ext_args,
        constants: out_constants,
        groups: out_groups,
        systematics: out_systematics,
        first_kinds: out_first_kinds,
        constrs: out_constrs,
        discretes: out_discretes,
        nuisance_edits: out_edits,
        frozen_nuisances: out_frozen,
        shape_rename_map: HashMap::new(),
        param_rename_map: HashMap::new(),
        flipped_shapes: HashSet::new(),
        shape_opt_asym: out_shape_opt_asym,
        process_ids: out_process_ids,
        flat_params: out_flat_params,
        nofloat: out_nofloat,
        edits_applied,
    })
}

fn rewrite_shape_line(
    s: &ShapesLine,
    old_bin: &str,
    bout: &str,
    card_path: &str,
    out_dir: Option<&Path>,
) -> ShapesLine {
    let file_sub = s.file.replace("$CHANNEL", old_bin);
    let rebased = rebase_shape_file(&file_sub, card_path, out_dir);
    let histogram = if rebased == "FAKE" {
        String::new()
    } else {
        s.histogram.replace("$CHANNEL", old_bin)
    };
    let systematic = if rebased == "FAKE" {
        None
    } else {
        s.systematic
            .as_ref()
            .map(|t| t.replace("$CHANNEL", old_bin))
    };
    ShapesLine {
        process: s.process.clone(),
        channel: bout.to_string(),
        file: rebased,
        histogram,
        systematic,
    }
}

fn rewrite_rate_targets(
    targets: &[(String, String)],
    card: &Datacard,
    bin_map: &HashMap<String, String>,
    cell_remap: &HashMap<usize, usize>,
) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for (bp, pp) in targets {
        let mut matched_cell = false;
        for (old_idx, (cb, cp)) in card.cells.iter().enumerate() {
            if !cell_remap.contains_key(&old_idx) {
                continue;
            }
            if datacard::matches(bp, cb) && datacard::matches(pp, cp) {
                matched_cell = true;
                let bout = &bin_map[cb];
                let pair = (bout.clone(), cp.clone());
                if !out.contains(&pair) {
                    out.push(pair);
                }
            }
        }
        // Preserve exact (bin, proc) lines where bin is retained and process exists in the card
        // even if that bin has no cell for that process (same as combineCards.py).
        if !matched_cell && !bp.contains('*') && !pp.contains('*') {
            if let Some(bout) = bin_map.get(bp) {
                let pair = (bout.clone(), pp.clone());
                if !out.contains(&pair) {
                    out.push(pair);
                }
            }
        }
    }
    out
}

/// Compute Combine's standard aligned process IDs (`signals <= 0` ending at `0`, `backgrounds >= 1`).
fn compute_process_ids(cells: &[(String, String)], signals: &HashSet<String>) -> Vec<i64> {
    let mut sig_names: Vec<&str> = Vec::new();
    let mut bkg_names: Vec<&str> = Vec::new();
    for (_, p) in cells {
        if signals.contains(p) {
            if !sig_names.contains(&p.as_str()) {
                sig_names.push(p.as_str());
            }
        } else if !bkg_names.contains(&p.as_str()) {
            bkg_names.push(p.as_str());
        }
    }
    let n_sig = sig_names.len() as i64;
    cells
        .iter()
        .map(|(_, p)| {
            if let Some(idx) = sig_names.iter().position(|&s| s == p) {
                (idx as i64) - n_sig + 1
            } else {
                let idx = bkg_names.iter().position(|&b| b == p).unwrap();
                (idx as i64) + 1
            }
        })
        .collect()
}

/// Format a floating-point number cleanly for Combine datacards with exact round-trip precision.
fn fmt_num(x: f64) -> String {
    if x == 0.0 {
        return "0".into();
    }
    let ax = x.abs();
    if !(1e-4..1e12).contains(&ax) {
        format!("{x:e}")
    } else {
        format!("{x}")
    }
}

/// Serialize a [`Datacard`] into a clean, column-aligned Combine ASCII datacard string that
/// round-trips identically through [`crate::datacard::parse`] and Combine's `text2workspace.py`.
pub fn format_datacard(card: &Datacard) -> String {
    let mut out = String::new();
    let n_bins = card.bins.len();
    let n_procs = card.processes().len();

    let pending_edits: Vec<String> = if !card.edits_applied {
        card.nuisance_edits
            .iter()
            .map(NuisanceEdit::to_line)
            .collect()
    } else {
        card.frozen_nuisances
            .iter()
            .map(|n| format!("nuisance edit freeze {n}"))
            .collect()
    };

    let n_kmax = card.lognormals.len()
        + card.gammas.len()
        + card.shape_systs.len()
        + card.params.len()
        + card.constrs.len();

    let _ = writeln!(out, "imax {n_bins}  number of channels");
    if n_procs > 0 {
        let _ = writeln!(out, "jmax {}  number of backgrounds", n_procs - 1);
    } else {
        let _ = writeln!(out, "jmax *  number of backgrounds");
    }
    if pending_edits.is_empty() {
        let _ = writeln!(out, "kmax {n_kmax}  number of nuisance parameters");
    } else {
        let _ = writeln!(out, "kmax *  number of nuisance parameters");
    }
    let sep = "-".repeat(100);
    let _ = writeln!(out, "{sep}");

    // Shapes block
    if !card.shapes.is_empty() {
        let pw = card
            .shapes
            .iter()
            .map(|s| s.process.len())
            .max()
            .unwrap_or(1);
        let cw = card
            .shapes
            .iter()
            .map(|s| s.channel.len())
            .max()
            .unwrap_or(1);
        for s in &card.shapes {
            if s.file == "FAKE" {
                let _ = writeln!(out, "shapes {:<pw$} {:<cw$} FAKE", s.process, s.channel);
            } else if let Some(syst) = &s.systematic {
                let _ = writeln!(
                    out,
                    "shapes {:<pw$} {:<cw$} {} {} {}",
                    s.process, s.channel, s.file, s.histogram, syst
                );
            } else {
                let _ = writeln!(
                    out,
                    "shapes {:<pw$} {:<cw$} {} {}",
                    s.process, s.channel, s.file, s.histogram
                );
            }
        }
        let _ = writeln!(out, "{sep}");
    }

    // Observation block
    let obs_strs: Vec<String> = card.observation.iter().map(|&v| fmt_num(v)).collect();
    let obs_widths: Vec<usize> = card
        .bins
        .iter()
        .zip(&obs_strs)
        .map(|(b, o)| b.len().max(o.len()).max(5))
        .collect();
    let _ = write!(out, "{:<12}", "bin");
    for (b, &w) in card.bins.iter().zip(&obs_widths) {
        let _ = write!(out, "  {b:<w$}");
    }
    let _ = writeln!(out);
    let _ = write!(out, "{:<12}", "observation");
    for (o, &w) in obs_strs.iter().zip(&obs_widths) {
        let _ = write!(out, "  {o:<w$}");
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "{sep}");

    // Process / rate / systematic table
    let pids: Vec<i64> = if card.process_ids.len() == card.cells.len() {
        card.process_ids.clone()
    } else {
        compute_process_ids(&card.cells, &card.signals)
    };
    let pid_strs: Vec<String> = pids.iter().map(|id| id.to_string()).collect();
    let rate_strs: Vec<String> = card.rates.iter().map(|&r| fmt_num(r)).collect();

    // Build systematic rows in deterministic `card.systematics` order (then any extras) in O(S) (`CARD-18`)
    let mut syst_rows: Vec<(String, Vec<String>)> =
        Vec::with_capacity(card.lognormals.len() + card.gammas.len() + card.shape_systs.len());
    let mut emitted_lnn = vec![false; card.lognormals.len()];
    let mut emitted_gamma = vec![false; card.gammas.len()];
    let mut emitted_shape = vec![false; card.shape_systs.len()];

    let mut lnn_by_name: HashMap<&str, Vec<usize>> = HashMap::with_capacity(card.lognormals.len());
    for (i, ln) in card.lognormals.iter().enumerate() {
        lnn_by_name.entry(ln.name.as_str()).or_default().push(i);
    }
    let mut gamma_by_name: HashMap<&str, Vec<usize>> = HashMap::with_capacity(card.gammas.len());
    for (i, g) in card.gammas.iter().enumerate() {
        gamma_by_name.entry(g.name.as_str()).or_default().push(i);
    }
    let mut shape_by_name: HashMap<&str, Vec<usize>> =
        HashMap::with_capacity(card.shape_systs.len());
    for (i, ss) in card.shape_systs.iter().enumerate() {
        shape_by_name.entry(ss.name.as_str()).or_default().push(i);
    }

    let push_lnn = |ln: &LogNormal, rows: &mut Vec<(String, Vec<String>)>| {
        let name = if card.nofloat.contains(&ln.name) {
            format!("{}[nofloat]", ln.name)
        } else {
            ln.name.clone()
        };
        let kind = if ln.flat { "lnU" } else { "lnN" };
        let header = format!("{name}  {kind}");
        let mut cols = vec!["-".to_string(); card.cells.len()];
        for e in &ln.effects {
            if e.cell < cols.len() {
                cols[e.cell] = if is_symmetric_effect(e) {
                    fmt_num(e.kappa_up)
                } else {
                    format!("{}/{}", fmt_num(e.kappa_down), fmt_num(e.kappa_up))
                };
            }
        }
        rows.push((header, cols));
    };

    let push_gamma = |g: &Gamma, rows: &mut Vec<(String, Vec<String>)>| {
        let name = if card.nofloat.contains(&g.name) {
            format!("{}[nofloat]", g.name)
        } else {
            g.name.clone()
        };
        let header = format!("{name}  gmN  {}", g.n.round() as i64);
        let mut cols = vec!["-".to_string(); card.cells.len()];
        for &(cell, alpha) in &g.alphas {
            if cell < cols.len() {
                cols[cell] = fmt_num(alpha);
            }
        }
        rows.push((header, cols));
    };

    let push_shape = |ss: &ShapeSyst, rows: &mut Vec<(String, Vec<String>)>| {
        let name = if card.nofloat.contains(&ss.name) {
            format!("{}[nofloat]", ss.name)
        } else {
            ss.name.clone()
        };
        let header = format!("{name}  {}", ss.kind);
        let mut cols = vec!["-".to_string(); card.cells.len()];
        for &(cell, sc) in &ss.scales {
            if cell < cols.len() {
                if let Some(&(kd, ku)) = card.shape_opt_asym.get(&(ss.name.clone(), cell)) {
                    cols[cell] = format!("{}/{}", fmt_num(kd), fmt_num(ku));
                } else {
                    cols[cell] = fmt_num(sc);
                }
            }
        }
        rows.push((header, cols));
    };

    for sname in &card.systematics {
        if let Some(indices) = lnn_by_name.get(sname.as_str()) {
            for &i in indices {
                if !emitted_lnn[i] {
                    emitted_lnn[i] = true;
                    push_lnn(&card.lognormals[i], &mut syst_rows);
                }
            }
        }
        if let Some(indices) = gamma_by_name.get(sname.as_str()) {
            for &i in indices {
                if !emitted_gamma[i] {
                    emitted_gamma[i] = true;
                    push_gamma(&card.gammas[i], &mut syst_rows);
                }
            }
        }
        if let Some(indices) = shape_by_name.get(sname.as_str()) {
            for &i in indices {
                if !emitted_shape[i] {
                    emitted_shape[i] = true;
                    push_shape(&card.shape_systs[i], &mut syst_rows);
                }
            }
        }
    }
    for (i, ln) in card.lognormals.iter().enumerate() {
        if !emitted_lnn[i] {
            emitted_lnn[i] = true;
            push_lnn(ln, &mut syst_rows);
        }
    }
    for (i, g) in card.gammas.iter().enumerate() {
        if !emitted_gamma[i] {
            emitted_gamma[i] = true;
            push_gamma(g, &mut syst_rows);
        }
    }
    for (i, ss) in card.shape_systs.iter().enumerate() {
        if !emitted_shape[i] {
            emitted_shape[i] = true;
            push_shape(ss, &mut syst_rows);
        }
    }

    // Column widths across process block + all systematic rows
    let hmax = syst_rows
        .iter()
        .map(|(h, _)| h.len())
        .max()
        .unwrap_or(10)
        .max(10);
    let mut col_widths: Vec<usize> = (0..card.cells.len())
        .map(|i| {
            card.cells[i]
                .0
                .len()
                .max(card.cells[i].1.len())
                .max(pid_strs[i].len())
                .max(rate_strs[i].len())
                .max(4)
        })
        .collect();
    for (_, cols) in &syst_rows {
        for (i, c) in cols.iter().enumerate() {
            col_widths[i] = col_widths[i].max(c.len());
        }
    }

    let write_row = |out: &mut String, label: &str, vals: &[String]| {
        let _ = write!(out, "{label:<hmax$}");
        for (v, &w) in vals.iter().zip(&col_widths) {
            let _ = write!(out, "  {v:<w$}");
        }
        let _ = writeln!(out);
    };

    let cell_bins: Vec<String> = card.cells.iter().map(|(b, _)| b.clone()).collect();
    let cell_procs: Vec<String> = card.cells.iter().map(|(_, p)| p.clone()).collect();
    write_row(&mut out, "bin", &cell_bins);
    write_row(&mut out, "process", &cell_procs);
    write_row(&mut out, "process", &pid_strs);
    write_row(&mut out, "rate", &rate_strs);
    let _ = writeln!(out, "{sep}");

    for (hdr, cols) in &syst_rows {
        write_row(&mut out, hdr, cols);
    }

    // `param` lines
    for p in &card.params {
        let sigma = if floats_close(p.sigma_down, p.sigma_up) {
            fmt_num(p.sigma_up)
        } else {
            format!("-{}/+{}", fmt_num(p.sigma_down), fmt_num(p.sigma_up))
        };
        if let Some((lo, hi)) = p.range {
            let _ = writeln!(
                out,
                "{} param {} {} [{},{}]",
                p.name,
                fmt_num(p.mean),
                sigma,
                fmt_num(lo),
                fmt_num(hi)
            );
        } else {
            let _ = writeln!(out, "{} param {} {}", p.name, fmt_num(p.mean), sigma);
        }
    }

    // `flatParam` lines
    for fp in &card.flat_params {
        let _ = writeln!(out, "{fp} flatParam");
    }

    // Numeric `rateParam` lines (emitted BEFORE `extArg` and formula `rateParam`, per Combine PR #1047)
    for rp in &card.rate_params {
        for (bp, pp) in &rp.targets {
            if let Some((lo, hi)) = rp.bounds {
                let _ = writeln!(
                    out,
                    "{} rateParam {} {} {} [{},{}]",
                    rp.name,
                    bp,
                    pp,
                    fmt_num(rp.initial),
                    fmt_num(lo),
                    fmt_num(hi)
                );
            } else {
                let _ = writeln!(
                    out,
                    "{} rateParam {} {} {}",
                    rp.name,
                    bp,
                    pp,
                    fmt_num(rp.initial)
                );
            }
        }
    }

    // `discrete` lines
    for d in &card.discretes {
        let _ = writeln!(out, "{} discrete", d.name);
    }

    // `extArg` lines
    for (name, val, range) in &card.ext_args {
        if let Some((lo, hi)) = range {
            let _ = writeln!(
                out,
                "{name} extArg {} [{},{}]",
                fmt_num(*val),
                fmt_num(*lo),
                fmt_num(*hi)
            );
        } else if card.constants.contains(name) && !card.frozen_nuisances.contains(name) {
            let _ = writeln!(out, "{name} extArg {} [const]", fmt_num(*val));
        } else {
            let _ = writeln!(out, "{name} extArg {}", fmt_num(*val));
        }
    }

    // Formula `rateParam` lines (emitted AFTER numeric `rateParam` and `extArg`)
    for f in &card.formulas {
        let args = f.args.join(",");
        for (bp, pp) in &f.targets {
            let _ = writeln!(
                out,
                "{} rateParam {} {} {} {}",
                f.name, bp, pp, f.text, args
            );
        }
    }

    // `constr` lines
    for c in &card.constrs {
        if c.args.is_empty() {
            let _ = writeln!(out, "{} constr {} {}", c.name, c.formula, fmt_num(c.delta));
        } else {
            let _ = writeln!(
                out,
                "{} constr {} {} {}",
                c.name,
                c.formula,
                c.args.join(","),
                fmt_num(c.delta)
            );
        }
    }

    // `group` lines
    for (gname, members) in &card.groups {
        if !members.is_empty() {
            let _ = writeln!(out, "{gname} group = {}", members.join(" "));
        }
    }

    // `autoMCStats` lines
    for a in &card.auto_mc_stats {
        let _ = writeln!(
            out,
            "{} autoMCStats {} {} {}",
            a.channel,
            fmt_num(a.threshold),
            if a.include_signal { 1 } else { 0 },
            a.hist_mode
        );
    }

    // Pending `nuisance edit` lines (or `nuisance edit freeze` for applied frozen nuisances)
    for line in &pending_edits {
        let _ = writeln!(out, "{line}");
    }

    out
}
