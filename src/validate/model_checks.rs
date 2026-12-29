//! Checks on the model that neither ValidateDatacards.py nor text2workspace.py makes.
//!
//! From the card and its histograms: negative or non-finite numbers, non-integer observations, nuisances that do
//! nothing or the same thing, near-miss nuisance names. From hep-combine's model of the card (`crate::load`): the
//! Hessian of the NLL on the pre-fit Asimov data, bins with data but no background, the autoMCStats bins and the
//! parameters they will add, and `lint`'s findings.

use std::collections::BTreeMap;

use nalgebra::DMatrix;

use super::hists::Files;
use super::structure::{Card, Entry};
use super::{Finding, Options, Severity};
use crate::datacard::matches as fnmatch;
use crate::model::Model;
use crate::pyfmt::g;

/// A direction with an eigenvalue at or below this fraction of max(1, the largest) is flat: numerically singular
/// with the 1e-5 finite-difference Hessian of `fit::hessian`, so Hesse cannot invert it.
pub const FLAT: f64 = 1e-8;
/// A direction with an eigenvalue below this (after rescaling unconstrained parameters such as
/// `rateParam`/`extArg`/`flatParam` by $S_{ii} = \max(|x_{0,i}|, 1)$ via $S H S$) is weak.
/// Constrained nuisances have unit prior scale (eigenvalue 1) and unconstrained parameters are
/// evaluated in relative units of $\max(|x_0|, 1)$, so an eigenvalue below `1e-3` means a
/// dimensionless/relative uncertainty above $\sqrt{1000} \approx 32$.
pub const WEAK: f64 = 1e-3;
/// An expectation below this many events is empty: hep-combine (as Combine's histogram pdfs) crops a template bin at
/// 1e-9 events, so an empty bin of a shape card never expects exactly 0.
pub const EMPTY: f64 = 1e-6;

pub fn run(path: &str, card: &Card, _files: &mut Files, o: &Options, out: &mut Vec<Finding>) {
    card_checks(card, out);
    if !card.complete {
        return;
    }
    // validate must report on any card, never crash: a panic inside hep-combine's reader or model on an input it does not
    // expect is caught here and becomes a finding (the model checks only read, so nothing is left half-changed)
    let mut found = Vec::new();
    let load_for_validate = || -> Result<Model, String> {
        let opts = crate::datacard::ParseOptions {
            apply_edits: true,
            allow_no_signal: true,
            allow_no_background: true,
            check_counts: false,
            prune_zero_rate_systematics: true,
        };
        let parsed = crate::datacard::read_with_options(path, opts).map_err(|e| e.to_string())?;
        if let Some((expanded, mc, extra)) = crate::shapes::expand(&parsed, &o.mass, &crate::quiet)?
        {
            return Model::build(&expanded, Some(&mc), Some(extra)).map_err(String::from);
        }
        Model::new(&parsed, None).map_err(String::from)
    };
    let result =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match load_for_validate() {
            Ok(model) => {
                model_checks(&model, card, o, &mut found);
                Ok(())
            }
            Err(e) => Err(e),
        }));
    match result {
        Ok(Ok(())) => out.extend(found),
        Ok(Err(e)) => out.push(Finding::new("modelNotBuilt", Severity::Info, format!("hep-combine cannot build the model ({e}); the Hessian, background, autoMCStats and lint checks did not run"))),
        Err(panic) => {
            let what = panic.downcast_ref::<String>().cloned().or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            out.push(Finding::new("modelNotBuilt", Severity::Warning, format!("hep-combine hit an internal error building or checking the model ({what}); please report it. The Hessian, background, autoMCStats and lint checks did not run")));
        }
    }
}

fn label(
    process: &str,
    channel: &str,
    nuisance: &Option<String>,
    variation: Option<&str>,
) -> String {
    match (nuisance, variation) {
        (Some(n), Some(v)) => format!("{n} {v} of {process} in {channel}"),
        _ => format!("{process} in {channel}"),
    }
}

fn card_checks(card: &Card, out: &mut Vec<Finding>) {
    // (non-finite numbers in the text are reported by the structure pass, with their columns)

    // negative rates: -1 is the integral of the cell's histogram, any other value below 0 a negative yield
    for c in &card.cells {
        if c.rate < 0.0 && !((c.shaped || card.has_shapes) && c.rate == -1.0) {
            out.push(
                Finding::new("negativeRate", Severity::Error, format!("the rate of {} in {} is {}: a negative expected yield (Combine builds the workspace anyway)", c.process, c.bin, g(c.rate, 6)))
                    .channel(&c.bin)
                    .process(&c.process)
                    .line(c.line)
                    .columns(c.columns)
                    .number("rate", c.rate),
            );
        }
    }
    // the histograms: negative, NaN and infinite contents
    for l in &card.hists {
        let what = label(&l.process, &l.channel, &l.nuisance, l.variation);
        let at = |f: Finding| {
            let f = f.channel(&l.channel).process(&l.process);
            match &l.nuisance {
                Some(n) => f.nuisance(n),
                None => f,
            }
        };
        let bins = l.h.bins();
        let nonfinite: Vec<usize> = (1..=bins.len())
            .filter(|&i| !l.h.content(i).is_finite())
            .collect();
        if let Some(&first) = nonfinite.first() {
            out.push(
                at(Finding::new(
                    "nonFinite",
                    Severity::Error,
                    format!(
                        "{what} ({}): {} bins with a NaN or infinite content, e.g. bin {first}",
                        l.object,
                        nonfinite.len()
                    ),
                )
                .bin(first))
                .integer("bins", nonfinite.len() as i64),
            );
        }
        // a finite content with a NaN or infinite error (fSumw2): Combine reads errors only for autoMCStats, and never
        // those of data_obs (the input file of Combine's own shapes tutorial has such a data_obs bin)
        let bad_errors: Vec<usize> = (1..=bins.len())
            .filter(|&i| {
                l.h.content(i).is_finite() && l.h.sumw2.as_ref().is_some_and(|s| !s[i].is_finite())
            })
            .collect();
        if let Some(&first) = bad_errors.first() {
            let (severity, why) = if l.process == "data_obs" {
                (
                    Severity::Info,
                    "Combine reads only the contents of data_obs, so nothing uses it",
                )
            } else if card
                .auto
                .iter()
                .any(|(pattern, _, _)| fnmatch(pattern, &l.channel))
            {
                (
                    Severity::Error,
                    "autoMCStats builds its parameters from these errors",
                )
            } else {
                (Severity::Warning, "Combine uses template errors only with autoMCStats, which this channel does not have")
            };
            out.push(at(Finding::new("nonFinite", severity, format!("{what} ({}): {} bins with a NaN or infinite error, e.g. bin {first}; {why}", l.object, bad_errors.len())).bin(first)).integer("bins", bad_errors.len() as i64));
        }
        let negative: Vec<usize> = (1..=bins.len()).filter(|&i| l.h.content(i) < 0.0).collect();
        if let Some(&first) = negative.first() {
            let lowest = negative
                .iter()
                .map(|&i| l.h.content(i))
                .fold(f64::INFINITY, f64::min);
            let listed: Vec<String> = negative.iter().take(8).map(|i| i.to_string()).collect();
            out.push(
                at(Finding::new(
                    "negativeBin",
                    Severity::Warning,
                    format!("{what}: {} negative bins ({}{}), lowest {}; Combine clips the expectation at 0 per bin", negative.len(), listed.join(", "), if negative.len() > 8 { ", ..." } else { "" }, g(lowest, 4)),
                )
                .bin(first))
                .integer("bins", negative.len() as i64)
                .number("lowest", lowest),
            );
        }
    }

    // observations that are not integers
    for (j, b) in card.bins.iter().enumerate() {
        let mut values: Vec<f64> = card
            .hists
            .iter()
            .filter(|l| &l.channel == b && l.process == "data_obs" && l.nuisance.is_none())
            .flat_map(|l| l.h.bins().to_vec())
            .collect();
        if values.is_empty() {
            values.extend(card.observation.get(j).copied());
        }
        let odd: Vec<f64> = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && v.fract() != 0.0)
            .collect();
        if let Some(first) = odd.first() {
            let mut f = Finding::new("nonIntegerObservation", Severity::Info, format!("channel {b} observes {} (not an integer{}): an Asimov or blinded card? Real data are counts", g(*first, 6), if odd.len() > 1 { format!(", nor {} other bins", odd.len() - 1) } else { String::new() })).channel(b);
            if let Some((l, _)) = &card.observation_at {
                f = f.line(*l);
            }
            out.push(f);
        }
    }

    // nuisances that do nothing, and nuisances that do the same thing
    // (pdf, [(cell, kappa down bits, kappa up bits)]) -> the nuisances with exactly that effect
    type Effect = (String, Vec<(usize, u64, u64)>);
    let mut effects: BTreeMap<Effect, Vec<usize>> = BTreeMap::new();
    for (k, nu) in card.nuisances.iter().enumerate() {
        if nu.short {
            continue; // a malformed line: nuisanceColumnCount
        }
        let live: Vec<(usize, Entry)> = nu
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| e.map(|e| (i, e)))
            .filter(|&(i, e)| {
                card.cells[i].rate != 0.0 && !(nu.pdf == "lnN" && e == Entry::Value(1.0))
            })
            .collect();
        if live.is_empty() {
            out.push(
                Finding::new("nuisanceNoEffect", Severity::Info, format!("{} ({}) affects nothing: every entry is '-' or 0{}, or on a process with rate 0; Combine drops it", nu.name, nu.pdf, if nu.pdf == "lnN" { " or 1" } else { "" }))
                    .nuisance(&nu.name)
                    .line(nu.line)
                    .columns(nu.columns),
            );
            continue;
        }
        if matches!(nu.pdf.as_str(), "lnN" | "lnU") {
            let key: Vec<(usize, u64, u64)> = live
                .iter()
                .map(|&(i, e)| match e {
                    Entry::Value(v) => (i, (1.0 / v).to_bits(), v.to_bits()),
                    Entry::Asym(d, u) => (i, d.to_bits(), u.to_bits()),
                })
                .collect();
            effects.entry((nu.pdf.clone(), key)).or_default().push(k);
        }
    }
    let mut groups: Vec<&Vec<usize>> = effects.values().filter(|v| v.len() > 1).collect();
    groups.sort();
    for group in groups {
        let names: Vec<&str> = group
            .iter()
            .map(|&k| card.nuisances[k].name.as_str())
            .collect();
        let first = &card.nuisances[group[0]];
        if names.windows(2).all(|w| w[0] == w[1]) {
            continue; // one name on several lines: duplicateNuisance
        }
        out.push(
            Finding::new(
                "identicalNuisances",
                Severity::Info,
                format!("{} have the same {} effect on every cell: the data cannot tell them apart; if they are one source, merge them (two independent ones act as one with log kappa x sqrt(2))", names.join(", "), first.pdf),
            )
            .nuisance(names[0])
            .line(first.line)
            .columns(first.columns),
        );
    }

    near_miss(card, out);
}

/// Whether `a` and `b` are within edit distance `k` (Levenshtein), by a DP restricted to the band |i - j| <= k.
fn within(a: &[char], b: &[char], k: usize) -> bool {
    if a.len().abs_diff(b.len()) > k {
        return false;
    }
    let far = k + 1;
    let mut prev: Vec<usize> = (0..=b.len()).map(|j| j.min(far)).collect();
    for i in 1..=a.len() {
        let mut row = vec![far; b.len() + 1];
        row[0] = i.min(far);
        let lo = i.saturating_sub(k).max(1);
        let hi = (i + k).min(b.len());
        for j in lo..=hi {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            row[j] = (prev[j - 1] + cost)
                .min(prev[j] + 1)
                .min(row[j - 1] + 1)
                .min(far);
        }
        if row.iter().all(|&v| v >= far) {
            return false;
        }
        prev = row;
    }
    prev[b.len()] <= k
}

/// The name with every run of digits replaced by `#`, and the runs.
fn digit_runs(s: &str) -> (String, Vec<String>) {
    let (mut shape, mut runs, mut current) = (String::new(), Vec::new(), String::new());
    for c in s.chars() {
        if c.is_ascii_digit() {
            current.push(c);
        } else {
            if !current.is_empty() {
                shape.push('#');
                runs.push(std::mem::take(&mut current));
            }
            shape.push(c);
        }
    }
    if !current.is_empty() {
        shape.push('#');
        runs.push(current);
    }
    (shape, runs)
}

/// Whether two names differ in exactly one `_`-separated token, and that token is short or numeric in both: a
/// deliberate family (`CMS_eff_e` / `CMS_eff_m`, `..._2016` / `..._2017`), not a typo.
fn one_token_family(a: &str, b: &str) -> bool {
    let (ta, tb): (Vec<&str>, Vec<&str>) = (a.split('_').collect(), b.split('_').collect());
    if ta.len() != tb.len() {
        return false;
    }
    let diff: Vec<usize> = (0..ta.len()).filter(|&i| ta[i] != tb[i]).collect();
    diff.len() == 1 && {
        let (x, y) = (ta[diff[0]], tb[diff[0]]);
        x.len() < 4
            || y.len() < 4
            || x.chars().all(|c| c.is_ascii_digit())
            || y.chars().all(|c| c.is_ascii_digit())
    }
}

/// Two names a typo apart: at most two edits when both have 8 characters or more, one when the shorter has 5 to 7
/// (two edits turn many short names into each other: `short` and `ghost`), none below 5.
fn edit_typo(a: &[char], b: &[char]) -> bool {
    match a.len().min(b.len()) {
        0..=4 => false,
        5..=7 => within(a, b, 1),
        _ => within(a, b, 2),
    }
}

/// Names that are the same but for their numbers (`CMS_lumi_2016` / `CMS_Lumi_2017`, `bin3` / `bin12`): a numbered
/// family, compared with case and underscores folded.
fn numbered_family(a: &(String, Vec<String>), b: &(String, Vec<String>)) -> bool {
    let fold = |s: &str| s.to_lowercase().replace(['_', '-'], "");
    a.1 != b.1 && fold(&a.0) == fold(&b.0)
}

fn near_miss(card: &Card, out: &mut Vec<Finding>) {
    let mut names: Vec<(&str, usize)> = Vec::new();
    for (n, l) in &card.names {
        if !names.iter().any(|(m, _)| m == n) {
            names.push((n.as_str(), *l));
        }
    }
    let folded: Vec<String> = names
        .iter()
        .map(|(n, _)| n.to_lowercase().replace(['_', '-'], ""))
        .collect();
    let runs: Vec<(String, Vec<String>)> = names.iter().map(|(n, _)| digit_runs(n)).collect();
    let chars: Vec<Vec<char>> = names.iter().map(|(n, _)| n.chars().collect()).collect();
    for i in 0..names.len() {
        for j in i + 1..names.len() {
            let (a, b) = (names[i].0, names[j].0);
            let why = if folded[i] == folded[j] {
                Some((Severity::Warning, "they differ only in case or underscores"))
            } else if runs[i].1 == runs[j].1
                && !runs[i].1.is_empty()
                && runs[i].0.replace(['#', '_'], "") == runs[j].0.replace(['#', '_'], "")
            {
                Some((
                    Severity::Warning,
                    "they differ only in where the digits are",
                ))
            } else if edit_typo(&chars[i], &chars[j])
                && !numbered_family(&runs[i], &runs[j])
                && !one_token_family(a, b)
            {
                Some((Severity::Info, "they are within two edits of each other"))
            } else {
                None
            };
            if let Some((severity, reason)) = why {
                out.push(
                    Finding::new("nearMissName", severity, format!("{a} (line {}) and {b} (line {}): {reason}; one nuisance split in two by a typo? (they are separate parameters)", names[i].1, names[j].1))
                        .nuisance(a)
                        .line(names[j].1)
                        .text("other", b),
                );
            }
        }
    }
}

/// The channel and 1-based template bin of model bin `j`.
fn where_is(model: &Model, j: usize) -> (String, usize) {
    let channel = model.channel_of[j].clone();
    let b = &model.bins[j];
    let k = if *b == channel {
        1
    } else {
        b.rsplit("__b")
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1)
    };
    (channel, k)
}

fn model_checks(model: &Model, card: &Card, o: &Options, out: &mut Vec<Finding>) {
    for (code, text) in crate::lint::lint_coded(model, o.max_kappa, 5) {
        out.push(Finding::new(code, Severity::Warning, text));
    }

    let p = model.nominal(1.0);
    let all = model.bin_yields(&p, true);
    let bkg = model.bin_yields(&p, false);
    for j in 0..model.bins.len() {
        let (channel, k) = where_is(model, j);
        let (n, b, s) = (model.n_obs[j], bkg[j], all[j] - bkg[j]);
        if n > 0.0 && b < EMPTY {
            let (severity, tail) = if all[j] < EMPTY {
                (
                    Severity::Error,
                    "and nothing else either: the likelihood is zero for every parameter value",
                )
            } else {
                (
                    Severity::Warning,
                    "so a background-only fit (r = 0) has zero likelihood there",
                )
            };
            out.push(
                Finding::new("dataWithoutBackground", severity, format!("bin {k} of {channel} observes {} events but expects no background, {tail} (Combine only prints this)", g(n, 6)))
                    .channel(&channel)
                    .bin(k)
                    .number("observed", n)
                    .number("signal", s),
            );
        }
        if s >= EMPTY && b < EMPTY {
            out.push(
                Finding::new(
                    "signalWithoutBackground",
                    Severity::Warning,
                    format!(
                        "bin {k} of {channel} has signal ({}) but no background",
                        g(s, 4)
                    ),
                )
                .channel(&channel)
                .bin(k)
                .number("signal", s),
            );
        }
    }

    mc_stats(model, card, out);
    directions(model, out);
}

/// The autoMCStats decision of every bin, as `Model::setup_mc_stats` (and Combine's CMSHistErrorPropagator) makes
/// it: no parameter when the bin's MC error is 0, per-process parameters when round(sum² / err²) is at most the
/// threshold, otherwise one Barlow-Beeston-lite parameter.
fn mc_stats(model: &Model, card: &Card, out: &mut Vec<Finding>) {
    if card.auto.is_empty() {
        return;
    }
    let p = model.nominal(1.0);
    let coeff = model.cell_coeffs(&p);
    let nu = model.cell_yields(&p);
    // `VAL-23`: pre-group cells by bin in one O(n_cells) pass instead of scanning bins * cells twice.
    let mut cells_by_bin: Vec<Vec<usize>> = vec![Vec::new(); model.bins.len()];
    for (i, &b) in model.cell_bin.iter().enumerate() {
        if b < cells_by_bin.len() {
            cells_by_bin[b].push(i);
        }
    }
    // per channel: bins at or below the threshold, their parameters, bins above, bins without error
    let mut per: BTreeMap<String, (usize, usize, usize, usize, f64)> = BTreeMap::new();
    for (j, bin_cells) in cells_by_bin.iter().enumerate() {
        let (channel, k) = where_is(model, j);
        let Some((_, threshold, include_signal)) = card
            .auto
            .iter()
            .rev()
            .find(|(pat, _, _)| fnmatch(pat, &channel))
        else {
            continue;
        };
        let (mut sum, mut err2) = (0.0, 0.0);
        for &i in bin_cells {
            if *include_signal || !model.is_signal[i] {
                sum += nu[i];
                err2 += (model.rel_err[i] * coeff[i]).powi(2);
            }
        }
        let entry = per
            .entry(channel.clone())
            .or_insert((0, 0, 0, 0, *threshold));
        if err2.sqrt() <= 0.0 {
            entry.3 += 1;
            if sum < EMPTY {
                out.push(
                    Finding::new("mcStatsEmptyBin", Severity::Warning, format!("bin {k} of {channel} is empty in MC with zero error: autoMCStats adds no parameter, so nothing can float its expectation{}", if model.n_obs[j] > 0.0 { format!(", yet it observes {}", g(model.n_obs[j], 6)) } else { String::new() }))
                        .channel(&channel)
                        .bin(k),
                );
            }
        } else if (0.5 + sum * sum / err2).floor() <= *threshold {
            entry.0 += 1;
            // one parameter per process with an MC error, signal included (CMSHistErrorPropagator::setupBinPars)
            entry.1 += bin_cells
                .iter()
                .filter(|&&i| {
                    model.rate[i] != 0.0 && nu[i] >= 0.0 && model.rel_err[i] * coeff[i] > 0.0
                })
                .count();
        } else {
            entry.2 += 1;
        }
    }
    let (mut total, mut channels) = (0, 0);
    for (channel, (below, below_params, above, none, threshold)) in &per {
        let params = below_params + above;
        total += params;
        channels += 1;
        out.push(
            Finding::new(
                "mcStatsPreview",
                Severity::Info,
                format!(
                    "{channel}: {below} bins at or below the threshold {} ({below_params} per-process parameters), {above} above it (one Barlow-Beeston-lite parameter each), {none} with no MC error: {params} parameters",
                    g(*threshold, 6)
                ),
            )
            .channel(channel)
            .integer("bins_at_or_below", *below as i64)
            .integer("per_process_parameters", *below_params as i64)
            .integer("bins_above", *above as i64)
            .integer("bins_without_error", *none as i64)
            .integer("parameters", params as i64),
        );
    }
    out.push(
        Finding::new(
            "mcStatsPreview",
            Severity::Info,
            format!("autoMCStats adds {total} parameters over {channels} channels"),
        )
        .integer("parameters", total as i64),
    );
}

/// The Hessian of the NLL on the pre-fit Asimov data (r = 1, every nuisance at its nominal value), and its flat and
/// weak eigen-directions.
fn directions(model: &Model, out: &mut Vec<Finding>) {
    let p = model.nominal(1.0);
    let asimov = model.with_data(Some(model.bin_yields(&p, true)), None, None);
    // Intentionally uses straddling finite differences (`fit::hessian`) rather than one-sided
    // exact HVPs so nominal direction checks match `fit()`/`hesse()` across bifurcated-constraint
    // kinks and parameter bounds (`PROP-03`).
    let grad = |x: &[f64]| asimov.nll_and_grad(x).1;
    let whole: DMatrix<f64> = crate::fit::hessian(&grad, &p, 1e-5, Some(&model.bounds));
    // what the card holds constant (an extArg with [const]) is not a direction of the fit
    let free: Vec<usize> = (0..whole.nrows())
        .filter(|k| !model.constant.contains(k))
        .collect();
    if free.is_empty() {
        return;
    }
    // `VAL-10`: rescale unconstrained parameters (`rateParam` / `extArg` / `flatParam`) by
    // `S_ii = |x0_i|.max(1.0)` via symmetric `S H S` so absolute-yield rateParams (e.g. nA = 40000)
    // are checked in dimensionless/relative units instead of tripping absolute `WEAK = 1e-3`.
    let scale: Vec<f64> = free
        .iter()
        .map(|&k| {
            let is_constrained = (model.constraints.iter().any(|c| c.index == k)
                || model.poisson.contains(&k))
                && !model.ignored_constraints.contains(&k);
            if is_constrained {
                1.0
            } else {
                p[k].abs().max(1.0)
            }
        })
        .collect();
    let h = DMatrix::from_fn(free.len(), free.len(), |r, c| {
        scale[r] * whole[(free[r], free[c])] * scale[c]
    });
    if h.iter().any(|v| !v.is_finite()) {
        out.push(Finding::new("flatDirection", Severity::Warning, "the Hessian of the NLL at the nominal point is not finite (a bin with data and no expectation?); its directions were not checked"));
        return;
    }
    let n = h.nrows();
    let eigen = h.symmetric_eigen();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    let largest = order.last().map_or(1.0, |&i| eigen.eigenvalues[i]).max(1.0);
    for &c in &order {
        let lambda = eigen.eigenvalues[c];
        let flat = lambda <= FLAT * largest;
        if !flat && lambda >= WEAK {
            break;
        }
        let v: Vec<f64> = eigen.eigenvectors.column(c).iter().copied().collect();
        let mut by_size: Vec<usize> = (0..n).collect();
        by_size.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
        let sign = if v[by_size[0]] < 0.0 { -1.0 } else { 1.0 };
        let parts: Vec<String> = by_size
            .iter()
            .take(4)
            .filter(|&&i| v[i].abs() >= 0.01)
            .map(|&i| format!("{:+.2} {}", sign * v[i], model.names[free[i]]))
            .collect();
        let lead = &model.names[free[by_size[0]]];
        let f = if flat {
            Finding::new("flatDirection", Severity::Warning, format!("a flat direction (eigenvalue {}): {}. The data cannot fix this combination at all; Hesse will fail or report huge errors", g(lambda, 3), parts.join(", ")))
        } else {
            let severity = if model.pois.contains(&free[by_size[0]]) {
                Severity::Info
            } else {
                Severity::Warning
            };
            Finding::new(
                "weakDirection",
                severity,
                format!(
                    "a weak direction (eigenvalue {}, so an uncertainty of about {} along it): {}",
                    g(lambda, 3),
                    g(1.0 / lambda.sqrt(), 3),
                    parts.join(", ")
                ),
            )
        };
        out.push(f.nuisance(lead).number("eigenvalue", lambda));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_distance_two() {
        let c = |s: &str| s.chars().collect::<Vec<_>>();
        assert!(within(&c("CMS_btag_heavy"), &c("CMS_btag_haevy"), 2));
        assert!(within(&c("lumi"), &c("lumi_x"), 2));
        assert!(!within(&c("lumi"), &c("lumi_xy"), 2));
        assert!(!within(&c("abcdef"), &c("abcxyz"), 2));
        assert!(!within(&c("CMS_btag_heavy"), &c("CMS_btag_haevy"), 1));
        assert!(!edit_typo(&c("short"), &c("ghost")));
        assert!(!edit_typo(&c("jetres"), &c("jetrse")) && edit_typo(&c("jetres"), &c("jetre5")));
        assert!(numbered_family(
            &digit_runs("CMS_Lumi_2016"),
            &digit_runs("CMS_lumi_2017")
        ));
        assert!(!numbered_family(
            &digit_runs("CMS_lumi_2016"),
            &digit_runs("CMS_lumi_2016")
        ));
        assert!(one_token_family("CMS_eff_e", "CMS_eff_m"));
        assert!(!one_token_family("CMS_btag_heavy", "CMS_btag_haevy"));
        assert_eq!(
            digit_runs("CMS_2016_eff3"),
            (
                "CMS_#_eff#".to_string(),
                vec!["2016".to_string(), "3".to_string()]
            )
        );
    }
}
