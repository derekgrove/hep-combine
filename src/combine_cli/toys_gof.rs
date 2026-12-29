//! Toy-based and Goodness-of-Fit CLI handlers: `HybridNew`, `FeldmanCousins`, `GenerateOnly`
//! (binned & parametric/discrete), and `GoodnessOfFit` (`saturated`, `KS`, `AD`).

use std::path::{Path, PathBuf};

use hep_root::write::Column;
use rayon::prelude::*;

use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::{fit, FitResult, Rng};
use crate::gof_extra::{self, GofAlgorithm, GofExtraOptions};
use crate::model::Model;
use crate::parametric::{self, ParametricFitOptions};
use crate::pyfmt::g;
use crate::stats::{self, LimitRule, LimitsOptions};
use crate::toys::{
    self, FeldmanCousinsOptions, FeldmanCousinsRefineOptions, HybridNewGrid, HybridNewOptions,
    HybridRule, TestStatKind, ToyDataset, ToyMode,
};
use crate::zscore::GofSummary;

use super::options::{parse_hybrid_rule, r_stranded, save_workspace_snapshot, Options};
use super::root_out::{
    active_i_toy, append_wave3_extra_branches, build_toys_directory, file_name,
    finalize_limit_tree, grid_companion_path, limit_tree, mh, set_limit_syst, toys_companion_path,
    write, write_result, write_result_with_toys,
};
use super::wave4::{has_floating_discrete, materialize_locked, wave3_generated_signal};
use super::{
    asimov_saved_toy, check_fit_quality, check_profile_best_fit, combine_warn_log,
    fit_capturing_warnings, generated_signal, param_index, split_path_list, with_r_range,
};

/// Evaluate the minimum constraint NLL of the saturated model (where bin expectations match `n_obs`
/// exactly so the data Poisson term is constant, while all constraint terms — Poisson `gmN`/MC-stat,
/// Gaussian/asymmetric `param`, Barlow-Beeston-lite, and `constr` formula constraints — remain active).
fn saturated_constraints_nll(m: &Model, fixed: &[(String, f64)], best_point: &[f64]) -> f64 {
    let nearest = |k: usize| {
        if let Some((_, v)) = fixed.iter().find(|(name, _)| *name == m.names[k]) {
            return *v;
        }
        if m.constant.contains(&k) {
            return m.initial[k];
        }
        m.gobs[k].clamp(m.bounds[k].0, m.bounds[k].1)
    };
    if m.formula_constraints.is_empty() {
        let mut constraints = 0.0;
        for &k in &m.poisson {
            if m.is_constraint_ignored(k) {
                continue;
            }
            let (g, v) = (m.gobs[k], nearest(k));
            constraints += if v > 0.0 { v - g * v.ln() } else { v };
        }
        for c in &m.constraints {
            if m.is_constraint_ignored(c.index) {
                continue;
            }
            let d = nearest(c.index) - m.gobs[c.index];
            let sigma = if d >= 0.0 { c.sigma_up } else { c.sigma_down };
            constraints += 0.5 * (d / sigma).powi(2);
        }
        for ex in &m.exotic_constraints {
            let k = ex.param_idx();
            if m.is_constraint_ignored(k) {
                continue;
            }
            let v_sat = if let Some((_, v)) = fixed.iter().find(|(name, _)| *name == m.names[k]) {
                *v
            } else if m.constant.contains(&k) {
                m.initial[k]
            } else {
                ex.saturated_param_for_gobs(m.gobs[k], m.bounds[k])
            };
            let (enll, _) = ex.nll_and_grad_with_gobs(v_sat, m.gobs[k]);
            if enll.is_finite() {
                constraints += enll;
            }
        }
        for j in 0..m.bins.len() {
            if m.bb[j] {
                let x_sat = match m.bb_frozen[j] {
                    Some(v) => v,
                    None => {
                        let (lo, hi) = m.bb_effective_bounds(j);
                        m.bb_gobs[j].clamp(lo, hi)
                    }
                };
                constraints += 0.5 * (x_sat - m.bb_gobs[j]).powi(2);
            }
        }
        return constraints;
    }

    // With `constr` formula constraints (`REV-STAT-06.2a`), mask all data channels so `m_sat.nll`
    // equals the exact sum of all active constraint terms (`poisson`, `constraints`, `bb`, and
    // `formula_constraints`), freeze parameters outside `formula_constraints` at their analytic
    // saturated optimum, and minimize over any free formula-constrained parameters.
    let mut m_sat = m.clone();
    m_sat.channel_mask.fill(true);

    let mut in_formula = vec![false; m.names.len()];
    for fc in &m.formula_constraints {
        for &k in &fc.args {
            in_formula[k] = true;
        }
    }
    let has_individual_constraint = |k: usize| {
        !m.is_constraint_ignored(k)
            && (m.poisson.contains(&k) || m.constraints.iter().any(|c| c.index == k))
    };

    let mut sat_fixed: Vec<(String, f64)> = fixed.to_vec();
    let mut sat_guess = best_point.to_vec();
    for k in 0..m.names.len() {
        let already_fixed = fixed.iter().any(|(name, _)| *name == m.names[k]);
        if already_fixed {
            if let Some((_, v)) = fixed.iter().find(|(name, _)| *name == m.names[k]) {
                sat_guess[k] = *v;
            }
            continue;
        }
        if m.constant.contains(&k) {
            sat_guess[k] = m.initial[k];
            continue;
        }
        if has_individual_constraint(k) {
            sat_guess[k] = nearest(k);
        } else {
            sat_guess[k] = best_point[k].clamp(m.bounds[k].0, m.bounds[k].1);
        }
        if !in_formula[k] {
            sat_fixed.push((m.names[k].clone(), sat_guess[k]));
        }
    }

    let mut min_c = m_sat.nll(best_point);
    let nll_guess = m_sat.nll(&sat_guess);
    if nll_guess.is_finite() && (!min_c.is_finite() || nll_guess < min_c) {
        min_c = nll_guess;
    }
    if let Ok(r1) = fit(&m_sat, &sat_fixed, Some(best_point), &crate::quiet) {
        if r1.nll.is_finite() && (!min_c.is_finite() || r1.nll < min_c) {
            min_c = r1.nll;
        }
    }
    if let Ok(r2) = fit(&m_sat, &sat_fixed, Some(&sat_guess), &crate::quiet) {
        if r2.nll.is_finite() && (!min_c.is_finite() || r2.nll < min_c) {
            min_c = r2.nll;
        }
    }
    min_c
}

/// The saturated test statistic of a dataset together with the underlying fit result.
fn saturated_with_fit(
    m: &Model,
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<(f64, FitResult), String> {
    let f = fit(m, fixed, None, log)?;
    let sat: f64 = m
        .n_obs
        .iter()
        .enumerate()
        .filter(|&(j, _)| !m.channel_mask[j])
        .map(|(_, &n)| if n > 0.0 { n - n * n.ln() } else { 0.0 })
        .sum();
    let constraints = saturated_constraints_nll(m, fixed, &f.point);
    Ok((2.0 * (f.nll - sat - constraints), f))
}

/// The saturated test statistic of a dataset: twice the NLL of the best fit above that of the saturated model, whose
/// bins expect what they hold. Combine keeps the constraints in the saturated model and minimises it too
/// (`GoodnessOfFit::runSaturatedModel`): each constraint is there as near to its observable as its parameter can
/// come, which is at it unless the parameter is held (frozen, constant, the signal strength of
/// `--fixedSignalStrength`) or its range ends before it. What a held parameter's constraint adds, it adds to both.
fn saturated(m: &Model, fixed: &[(String, f64)]) -> Result<f64, String> {
    saturated_with_fit(m, fixed, &crate::quiet).map(|(t, _)| t)
}

/// Draw one frequentist toy dataset (Poisson bin counts + bounded constraint global observables
/// + Barlow-Beeston-lite pulls) for saturated Goodness-of-Fit.
fn draw_saturated_toy(
    model: &Model,
    mu: &[f64],
    point: &[f64],
    bb_x: &[f64],
    held: &[bool],
    seed: u64,
) -> Model {
    let mut rng = Rng::new(seed);
    let n: Vec<f64> = mu.iter().map(|&v| poisson(&mut rng, v)).collect();
    // an observable is drawn within its range, as RooFit draws it: again until it is inside
    let mut gobs = model.gobs.clone();
    for c in model
        .constraints
        .iter()
        .filter(|c| !held[c.index] && !model.is_constraint_ignored(c.index))
    {
        let (lo, hi) = model.gobs_bounds[c.index];
        gobs[c.index] = within(lo, hi, false, || c.sample_gobs(point[c.index], &mut rng));
    }
    for &k in model
        .poisson
        .iter()
        .filter(|&&k| !held[k] && !model.is_constraint_ignored(k))
    {
        let (lo, hi) = model.gobs_bounds[k];
        gobs[k] = within(lo, hi, true, || poisson(&mut rng, point[k]));
    }
    for ex in &model.exotic_constraints {
        let k = ex.param_idx();
        if held[k] || model.is_constraint_ignored(k) {
            continue;
        }
        if let Some(drawn) = ex.sample_gobs(point[k], model.gobs_bounds[k], &mut rng) {
            gobs[k] = drawn;
        }
    }
    let bb: Vec<f64> = (0..model.bins.len())
        .map(|j| {
            if !model.bb[j] {
                0.0
            } else if model.bb_frozen[j].is_some() {
                model.bb_gobs[j]
            } else {
                let (lo, hi) = model.bb_effective_bounds(j);
                within(lo, hi, false, || rng.normal(bb_x[j], 1.0))
            }
        })
        .collect();
    model.with_data(Some(n), Some(gobs), Some(bb))
}

/// Run the saturated Goodness-of-Fit test (observed + `toys` frequentist toys) and return a [`GofSummary`].
pub fn saturated_gof(
    model: &Model,
    toys: usize,
    seed: u64,
    mass: f64,
) -> Result<GofSummary, String> {
    let obs = saturated(model, &[])?;
    let mut values = Vec::new();
    if toys > 0 {
        let held: Vec<bool> = (0..model.names.len())
            .map(|k| model.constant.contains(&k))
            .collect();
        // Fix ALL POIs (primary at 0.0 clamped to bounds, remaining POIs at their default/initial values, `STAT-06.2c`).
        let primary_poi = model.primary_poi();
        let mut base_fixed: Vec<(String, f64)> = Vec::with_capacity(model.pois.len());
        for &poi_idx in &model.pois {
            let (lo, hi) = model.bounds[poi_idx];
            let val = if poi_idx == primary_poi {
                0.0_f64.clamp(lo, hi)
            } else {
                model.initial[poi_idx].clamp(lo, hi)
            };
            base_fixed.push((model.names[poi_idx].clone(), val));
        }
        let base = fit(model, &base_fixed, None, &crate::quiet)?;
        let (mu, x) = model.expected(&base.point);
        let point = base.point;
        let toy_vals: Vec<Option<f64>> = (0..toys)
            .into_par_iter()
            .map(|i| {
                let toy = draw_saturated_toy(
                    model,
                    &mu,
                    &point,
                    &x,
                    &held,
                    (seed << 20) ^ (i as u64 + 1),
                );
                saturated(&toy, &[]).ok()
            })
            .collect();
        values = toy_vals.into_iter().flatten().collect();
    }
    Ok(GofSummary::new(mass, "saturated", obs, &values))
}

/// A draw inside `lo..hi` (the ends count with `closed`): drawn again while it is outside, and after 100,000 draws
/// moved to the nearer end.
fn within(lo: f64, hi: f64, closed: bool, mut draw: impl FnMut() -> f64) -> f64 {
    let inside = |v: f64| {
        if closed {
            v >= lo && v <= hi
        } else {
            v > lo && v < hi
        }
    };
    let mut v = draw();
    for _ in 0..100_000 {
        if inside(v) {
            return v;
        }
        v = draw();
    }
    v.clamp(lo, hi)
}

/// A Poisson draw (inversion below 30, the normal approximation with continuity above is not exact: PTRS there).
fn poisson(rng: &mut Rng, mu: f64) -> f64 {
    if mu <= 0.0 {
        return 0.0;
    }
    if mu < 30.0 {
        let limit = (-mu).exp();
        let (mut k, mut p) = (0.0, rng.uniform());
        while p > limit {
            k += 1.0;
            p *= rng.uniform();
        }
        return k;
    }
    // Hörmann's PTRS
    let b = 0.931 + 2.53 * mu.sqrt();
    let a = -0.059 + 0.02483 * b;
    let inv = 1.1239 + 1.1328 / (b - 3.4);
    let v_r = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = rng.uniform() - 0.5;
        let v = rng.uniform();
        let us = 0.5 - u.abs();
        let k = ((2.0 * a / us + b) * u + mu + 0.43).floor();
        if us >= 0.07 && v <= v_r {
            return k;
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        let lhs = v.ln() + inv.ln() - (a / (us * us) + b).ln();
        if lhs <= -mu + k * mu.ln() - statrs::function::gamma::ln_gamma(k + 1.0) {
            return k;
        }
    }
}

/// Parse a Wave 4 non-saturated GoodnessOfFit algorithm (`KS` / `AD` / `KolmogorovSmirnov` / `AndersonDarling`, case-insensitive).
fn parse_gof_extra_algo(raw: &str) -> Result<GofAlgorithm, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "ks" | "kolmogorov" | "kolmogorovsmirnov" | "kolmogorov-smirnov" | "kolmogorov_smirnov" => {
            Ok(GofAlgorithm::KolmogorovSmirnov)
        }
        "ad" | "anderson" | "andersondarling" | "anderson-darling" | "anderson_darling" => {
            Ok(GofAlgorithm::AndersonDarling)
        }
        other => GofAlgorithm::parse(other),
    }
}

/// Whether `raw` is a supported `GoodnessOfFit` algorithm name (`saturated`, `KS`, or `AD`).
pub(super) fn is_valid_gof_algo(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("saturated") || parse_gof_extra_algo(raw).is_ok()
}

/// Binned `GoodnessOfFit` (`saturated`, `KS`, `AD`) CLI entry point (including `--toysFile -t N`
/// replay where the card's observed data is preserved and every toy in the file is evaluated,
/// `REV-06`).
pub(super) fn goodness_of_fit(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    if !o.algo.eq_ignore_ascii_case("saturated") {
        let algo = parse_gof_extra_algo(&o.algo)?;
        if o.toys < 0 {
            return Err(format!(
                "GoodnessOfFit with -t {}: not supported (the toys of the test are -t N, N above 0)",
                o.toys
            ));
        }
        let fixed: Vec<(String, f64)> = o
            .fixed_signal
            .map(|r| vec![(model.poi.clone(), r)])
            .unwrap_or_default();
        if fixed.is_empty() {
            r_stranded(model, o)?;
        }
        let mut m = model.clone();
        with_r_range(&mut m, o);
        // Verify observed-data fit quality honestly (`EXT-29`).
        let (obs_fit, obs_logs) = fit_capturing_warnings(&m, &fixed, None)?;
        if !obs_fit.converged || !obs_fit.warnings.is_empty() {
            for line in &obs_logs {
                if !line.to_ascii_lowercase().starts_with("warning:") {
                    eprintln!("combine: warning (GoodnessOfFit {}): {line}", algo.as_str());
                }
            }
        }
        check_fit_quality(
            &format!("GoodnessOfFit ({})", algo.as_str()),
            &obs_fit,
            Some(&m),
            false,
        )?;
        let (observed, toy_rows, n_dropped, n_toys_requested, p_value) =
            if let Some(batch) = toy_batch {
                // Evaluate the real observed dataset's KS/AD statistic untouched, then replay every
                // toy from `--toysFile` (`REV-06`).
                let obs_bd = gof_extra::evaluate_gof_statistic(&m, algo, &obs_fit.point)?;
                let outcomes: Vec<Option<(f64, i32)>> = batch
                    .par_iter()
                    .map(|(toy, i_toy)| {
                        let toy_model = toy.to_model(&m);
                        let toy_fit =
                            match fit(&toy_model, &fixed, Some(&obs_fit.point), &crate::quiet) {
                                Ok(res) if res.nll.is_finite() => res,
                                _ => return None,
                            };
                        match gof_extra::evaluate_gof_statistic(&toy_model, algo, &toy_fit.point) {
                            Ok(bd) if !bd.combined.is_nan() => Some((bd.combined, *i_toy)),
                            _ => None,
                        }
                    })
                    .collect();
                let mut rows = Vec::with_capacity(batch.len());
                let mut dropped = 0usize;
                for outcome in outcomes {
                    match outcome {
                        Some((val, i_toy)) => rows.push((val, 0.0, i_toy, -1.0f32)),
                        None => dropped += 1,
                    }
                }
                let p_val = if rows.is_empty() || obs_bd.combined.is_nan() {
                    None
                } else {
                    let ge = rows
                        .iter()
                        .filter(|&&(t, _, _, _)| {
                            if obs_bd.combined.is_infinite() {
                                t.is_infinite() && t.is_sign_positive()
                            } else {
                                t >= obs_bd.combined - 1e-15
                            }
                        })
                        .count() as f64;
                    Some(ge / (rows.len() as f64))
                };
                (obs_bd, rows, dropped, batch.len(), p_val)
            } else {
                let toy_mode = resolve_toy_mode(o, ToyMode::PriorPredictive);
                let opts = GofExtraOptions {
                    n_toys: o.toys as usize,
                    seed: o.seed as u64,
                    toy_mode,
                    fixed_r: o.fixed_signal,
                    fit_toys: true,
                    mass: mh(o),
                };
                // Honor `--expectSignal` for KS / AD toys (`TOY-05`), clamping to POI bounds consistently.
                let expect_signal = o.expect_signal.map(|_| generated_signal(&m, o));
                let res = gof_extra::run_gof_extra_with_expect_signal(
                    &m,
                    algo,
                    &opts,
                    expect_signal,
                    &combine_warn_log,
                )?;
                let rows: Vec<(f64, f64, i32, f32)> = res
                    .toy_values
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (t, 0.0, i as i32 + 1, -1.0f32))
                    .collect();
                (
                    res.observed,
                    rows,
                    res.n_dropped,
                    res.n_toys_requested,
                    res.p_value,
                )
            };
        if n_dropped > 0 {
            eprintln!(
                "combine: warning (GoodnessOfFit {}): {} of {} toy fit(s) failed and were dropped",
                algo.as_str(),
                n_dropped,
                n_toys_requested
            );
        }
        println!("\n --- GoodnessOfFit ({}) --- ", algo.as_str());
        println!("Best fit test statistic: {}", g(observed.combined, 6));
        for ch in &observed.channels {
            if ch.empty {
                println!("  channel {:20}: empty (0 events)", ch.channel);
            } else {
                println!(
                    "  channel {:20}: {} = {} (n_obs = {}, n_exp = {})",
                    ch.channel,
                    algo.as_str(),
                    g(ch.statistic, 6),
                    g(ch.n_obs_total, 6),
                    g(ch.n_exp_total, 6)
                );
            }
        }
        let rows: Vec<(f64, f64, i32, f32)> = if o.toys == 0 {
            vec![(observed.combined, 0.0, 0, -1.0f32)]
        } else {
            let mean = toy_rows.iter().map(|r| r.0).sum::<f64>() / toy_rows.len().max(1) as f64;
            if let Some(p) = p_value {
                println!(
                    "{} toys; mean test statistic {} (p-value = {})",
                    toy_rows.len(),
                    g(mean, 6),
                    g(p, 5)
                );
            } else {
                println!(
                    "{} toys; mean test statistic {}",
                    toy_rows.len(),
                    g(mean, 6)
                );
            }
            toy_rows
        };
        let root_path = file_name(o, "GoodnessOfFit");
        let mut tree =
            finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, Some(&obs_fit))?;
        // Per-channel KS/AD branches on observed runs (`EXT-43.1`, matching Combine `GoodnessOfFit.cc:117`).
        if o.toys == 0 {
            for ch in &observed.channels {
                if !tree.columns.iter().any(|(name, _)| name == &ch.channel) {
                    tree.columns
                        .push((ch.channel.clone(), Column::F32(vec![ch.statistic as f32])));
                }
            }
        }
        write_result(&root_path, tree)?;
        if o.save_workspace {
            save_workspace_snapshot(
                &root_path,
                card_path,
                &m,
                Some(&obs_fit),
                "GoodnessOfFit",
                mh(o),
            )?;
        }
        return Ok(());
    }
    let fixed: Vec<(String, f64)> = o
        .fixed_signal
        .map(|r| vec![(model.poi.clone(), r)])
        .unwrap_or_default();
    if fixed.is_empty() {
        r_stranded(model, o)?;
    }
    // r stays in its range in these fits too
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let model = &m;
    if let Some(batch) = toy_batch {
        // Replay toys from `--toysFile` for saturated Goodness-of-Fit while keeping the card's
        // real observed dataset intact (`REV-06`).
        let toy_outcomes: Vec<_> = batch
            .par_iter()
            .map(|(toy, i_toy)| {
                let toy_model = toy.to_model(model);
                match saturated_with_fit(&toy_model, &fixed, &crate::quiet) {
                    Ok((t, f)) if t.is_finite() => (Some((t, 0.0, *i_toy, -1.0f32)), !f.converged),
                    _ => (None, true),
                }
            })
            .collect();
        let n_failed_toys = toy_outcomes.iter().filter(|(row, _)| row.is_none()).count();
        let n_unconverged_toys = toy_outcomes
            .iter()
            .filter(|(row, unconv)| row.is_some() && *unconv)
            .count();
        if n_failed_toys > 0 || n_unconverged_toys > 0 {
            eprintln!(
                "combine: warning (GoodnessOfFit saturated): {} of {} toy fit(s) failed ({} dropped, {} did not converge)",
                n_failed_toys + n_unconverged_toys,
                batch.len(),
                n_failed_toys,
                n_unconverged_toys
            );
        }
        let rows: Vec<_> = toy_outcomes.into_iter().filter_map(|(r, _)| r).collect();
        let values: Vec<f64> = rows.iter().map(|r| r.0).collect();
        println!("\n --- GoodnessOfFit --- ");
        println!(
            "{} toys; mean test statistic {}",
            values.len(),
            g(values.iter().sum::<f64>() / values.len().max(1) as f64, 6)
        );
        let root_path = file_name(o, "GoodnessOfFit");
        let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), model, o, None)?;
        write_result(&root_path, tree)?;
        if o.save_workspace {
            let best_fit = fit(model, &fixed, None, &crate::quiet).ok();
            save_workspace_snapshot(
                &root_path,
                card_path,
                model,
                best_fit.as_ref(),
                "GoodnessOfFit",
                mh(o),
            )?;
        }
        return Ok(());
    }
    if o.toys == 0 {
        let (t, f) = saturated_with_fit(model, &fixed, &combine_warn_log)?;
        check_fit_quality("GoodnessOfFit", &f, Some(model), false)?;
        println!("\n --- GoodnessOfFit --- ");
        println!("Best fit test statistic: {}", g(t, 6));
        let root_path = file_name(o, "GoodnessOfFit");
        let tree = finalize_limit_tree(
            limit_tree(&[(t, 0.0, 0, -1.0)], mh(o), o.seed),
            model,
            o,
            None,
        )?;
        write_result(&root_path, tree)?;
        if o.save_workspace {
            save_workspace_snapshot(
                &root_path,
                card_path,
                model,
                Some(&f),
                "GoodnessOfFit",
                mh(o),
            )?;
        }
        return Ok(());
    }
    if o.toys < 0 {
        return Err(format!(
            "GoodnessOfFit with -t {}: not supported (the toys of the test are -t N, N above 0)",
            o.toys
        ));
    }
    if !o.toys_frequentist {
        return Err("GoodnessOfFit toys: use --toysFrequentist, as Combine's documentation requires for the saturated test".into());
    }
    // Combine's frequentist toys: the nuisances are fitted to the data with all POIs held at their
    // expected/default values (primary POI at `--expectSignal` / `--setParameters` / 0, other POIs at
    // `--setParameters` / `--expectSignal` / default `initial`, `STAT-06.2c`), a toy's counts are drawn
    // at that point and its global observables around the nuisances' values there. --fixedSignalStrength
    // is for the fits of the test statistic alone. A parameter the command line or the card holds is no
    // nuisance of Combine's then, and its observable is not drawn. Every toy has its own stream, so the
    // result does not depend on threads
    let held: Vec<bool> = (0..model.names.len())
        .map(|k| model.constant.contains(&k))
        .collect();
    let explicit_r = o.expect_signal.is_some() || o.set.iter().any(|(k, _)| k == &model.poi);
    if !explicit_r {
        if o.quirks.is_strict() {
            o.quirks.emit("Q008");
        } else {
            o.quirks.emit_with_detail(
                "Q008",
                &format!(
                    "no --expectSignal given; generating toys at {} = 0 (pass --expectSignal R to override)",
                    model.poi
                ),
            );
        }
    }
    let signal = generated_signal(model, o);
    let primary_poi = model.primary_poi();
    let mut base_fixed: Vec<(String, f64)> = Vec::with_capacity(model.pois.len());
    for &poi_idx in &model.pois {
        let (lo, hi) = model.bounds[poi_idx];
        let val = if poi_idx == primary_poi {
            signal
        } else {
            let name = &model.names[poi_idx];
            let explicit = o.set.iter().rev().find(|(k, _)| k == name).map(|(_, v)| *v);
            explicit
                .or(o.expect_signal)
                .unwrap_or(model.initial[poi_idx])
                .clamp(lo, hi)
        };
        base_fixed.push((model.names[poi_idx].clone(), val));
    }
    let (point, mu, x) = if o.bypass_frequentist_fit {
        let mut at = model.initial.clone();
        for (name, val) in &base_fixed {
            let idx = param_index(model, name)?;
            at[idx] = *val;
        }
        let mu = model.bin_yields(&at, true);
        (at, mu, model.bb_gobs.clone())
    } else {
        let base = fit(model, &base_fixed, None, &combine_warn_log)?;
        check_fit_quality("GoodnessOfFit (base fit)", &base, Some(model), false)?;
        let (mu, x) = model.expected(&base.point);
        (base.point, mu, x)
    };
    let toy_outcomes: Vec<_> = (0..o.toys)
        .into_par_iter()
        .map(|i| {
            let toy = draw_saturated_toy(
                model,
                &mu,
                &point,
                &x,
                &held,
                ((o.seed as u64) << 20) ^ (i as u64 + 1),
            );
            match saturated_with_fit(&toy, &fixed, &crate::quiet) {
                Ok((t, f)) if t.is_finite() => {
                    (Some((t, 0.0, i as i32 + 1, -1.0f32)), !f.converged)
                }
                _ => (None, true),
            }
        })
        .collect();
    let n_failed_toys = toy_outcomes.iter().filter(|(row, _)| row.is_none()).count();
    let n_unconverged_toys = toy_outcomes
        .iter()
        .filter(|(row, unconv)| row.is_some() && *unconv)
        .count();
    if n_failed_toys > 0 || n_unconverged_toys > 0 {
        eprintln!(
            "combine: warning (GoodnessOfFit saturated): {} of {} toy fit(s) failed ({} dropped, {} did not converge)",
            n_failed_toys + n_unconverged_toys,
            o.toys,
            n_failed_toys,
            n_unconverged_toys
        );
    }
    let rows: Vec<_> = toy_outcomes.into_iter().filter_map(|(r, _)| r).collect();
    let values: Vec<f64> = rows.iter().map(|r| r.0).collect();
    println!("\n --- GoodnessOfFit --- ");
    println!(
        "{} toys; mean test statistic {}",
        values.len(),
        g(values.iter().sum::<f64>() / values.len().max(1) as f64, 6)
    );
    let root_path = file_name(o, "GoodnessOfFit");
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), model, o, None)?;
    write_result(&root_path, tree)?;
    if o.save_workspace {
        let best_fit = fit(model, &fixed, None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            best_fit.as_ref(),
            "GoodnessOfFit",
            mh(o),
        )?;
    }
    Ok(())
}

/// Resolve toy mode from CLI flags (defaulting to `default_mode`).
fn resolve_toy_mode(o: &Options, default_mode: ToyMode) -> ToyMode {
    if o.toys_frequentist || o.frequentist {
        ToyMode::Frequentist
    } else if o.toys_no_systematics {
        ToyMode::NoSystematics
    } else if o.toys_prior_predictive {
        ToyMode::PriorPredictive
    } else {
        default_mode
    }
}

/// Resolve `HybridNew` toy mode honoring `--frequentist`, `--generateNuisances <0|1>`,
/// `--toysFrequentist`, `--toysNoSystematics`, and `--toysPriorPredictive`.
fn resolve_hybrid_toy_mode(o: &Options, default_mode: ToyMode) -> ToyMode {
    if o.generate_nuisances == Some(false) || o.toys_no_systematics {
        ToyMode::NoSystematics
    } else if o.frequentist || o.toys_frequentist {
        ToyMode::Frequentist
    } else if o.toys_prior_predictive
        || (o.generate_nuisances == Some(true) && default_mode == ToyMode::NoSystematics)
    {
        ToyMode::PriorPredictive
    } else {
        default_mode
    }
}

/// Execute `work` inside a bounded `rayon` thread pool when `--fork N` (`N > 0`) is specified,
/// preserving deterministic per-toy SplitMix64 seeding across any thread count.
fn run_with_fork<T: Send>(
    fork: Option<usize>,
    work: impl FnOnce() -> Result<T, String> + Send,
) -> Result<T, String> {
    match fork {
        Some(n) if n > 0 => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(|e| format!("--fork {n}: cannot create rayon worker pool: {e}"))?;
            pool.install(work)
        }
        _ => work(),
    }
}

/// Evaluate `HybridNew` from one or more saved JSON grid files OR real CMS Combine / RooStats
/// ROOT files (`toys/HypoTestResult_*` / `HypoTestInverterResult`) via `--readHybridResults` / `--grid`.
pub(super) fn hybrid_new_from_grid(o: &Options, model: Option<&Model>) -> Result<(), String> {
    let rule = if o.rule.is_empty() && o.lhc_mode == "LHC-feldman-cousins" {
        HybridRule::Pmu
    } else {
        parse_hybrid_rule(&o.rule)?
    };
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a limit has a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let paths = split_path_list(&o.grid_files);
    if paths.is_empty() {
        return Err(
            "HybridNew --readHybridResults requires --grid <file.grid.json|file.root>".into(),
        );
    }
    let poi_hint = model.map(|m| m.poi.as_str());
    let mut grids = Vec::with_capacity(paths.len());
    for raw in &paths {
        let path = PathBuf::from(raw);
        let companion = grid_companion_path(&path);
        if raw.ends_with(".root") && companion.is_file() {
            grids.push(toys::load_grid(&companion)?);
        } else if raw.ends_with(".root") {
            grids.push(toys::load_grid_from_root(&path, poi_hint)?);
        } else {
            grids.push(toys::load_grid(&path)?);
        }
    }
    let merged = toys::merge_grids(&grids);
    let (lim, lim_err) = toys::limit_from_grid(&merged, o.cl, rule, o.expected_from_grid)?;
    let poi_name = model.map_or("r", |m| m.poi.as_str());
    println!("\n -- Hybrid New -- ");
    let q_exp = match o.expected_from_grid {
        Some(q) => {
            println!(
                "Expected {:4.1}%: {poi_name} < {} +/- {} @ {}% CL",
                q * 100.0,
                g(lim, 6),
                g(lim_err, 5),
                g(100.0 * o.cl, 6)
            );
            q as f32
        }
        None => {
            println!(
                "Limit: {poi_name} < {} +/- {} @ {}% CL",
                g(lim, 6),
                g(lim_err, 5),
                g(100.0 * o.cl, 6)
            );
            -1.0f32
        }
    };
    let root_path = file_name(o, "HybridNew");
    let mut tree = limit_tree(&[(lim, lim_err, 0, q_exp)], mh(o), o.seed);
    set_limit_syst(&mut tree, o.systematics);
    if let Some(m) = model {
        tree = finalize_limit_tree(tree, m, o, None)?;
    }
    write_result(&root_path, tree)?;
    if o.save_hybrid_result {
        toys::save_grid(&merged, &grid_companion_path(&root_path))?;
    }
    if let Some(out_grid) = &o.save_grid {
        toys::save_grid(&merged, Path::new(out_grid))?;
    }
    Ok(())
}

/// Output of a strictly blinded expected-only `HybridNew` search (`REV-UX-04`):
/// never computes, logs, prints, or returns an observed limit.
#[derive(Debug, Clone)]
pub struct HybridExpectedResult {
    /// Expected upper limits `(quantile, limit, limit_err)` for each requested quantile.
    pub expected: Vec<(f64, f64, f64)>,
    /// Populated hypothesis-test grid (`q_obs` blinded to `0.0`).
    pub grid: HybridNewGrid,
    /// Total adaptive search iterations performed across requested quantiles.
    pub iterations: usize,
    /// Whether all requested quantiles satisfied accuracy criteria within `max_iters`.
    pub converged: bool,
    /// Total S+B + B-only toys evaluated across the grid.
    pub total_toys: usize,
}

/// Interpolate a bracket crossing between `(r0, v0, e0)` and `(r1, v1, e1)` at target `alpha`.
fn hybrid_interp_crossing(
    r0: f64,
    v0: f64,
    e0: f64,
    r1: f64,
    v1: f64,
    e1: f64,
    alpha: f64,
) -> (f64, f64) {
    let dr = (r1 - r0).abs();
    if (v0 - alpha).abs() <= 1e-12 {
        return (r0, 0.5 * dr);
    }
    if (v1 - alpha).abs() <= 1e-12 {
        return (r1, 0.5 * dr);
    }
    if v0 > 0.0 && v1 > 0.0 && v0 > v1 {
        let log0 = v0.ln();
        let log1 = v1.ln();
        let log_t = alpha.ln();
        let dlog = log1 - log0;
        let frac = ((log_t - log0) / dlog).clamp(0.0, 1.0);
        let r_est = r0 + (r1 - r0) * frac;
        let err = if e0 > 0.0 || e1 > 0.0 {
            let t0 = ((log_t - log1) * (e0 / v0)).abs();
            let t1 = ((log_t - log0) * (e1 / v1)).abs();
            let prop = t0.hypot(t1) * dr / (dlog * dlog);
            prop.max(0.1 * dr)
        } else {
            0.5 * dr
        };
        (r_est, err)
    } else {
        let dv = v1 - v0;
        let frac = if dv.abs() > 1e-15 {
            ((alpha - v0) / dv).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let r_est = r0 + (r1 - r0) * frac;
        let err = if dv.abs() > 1e-15 && (e0 > 0.0 || e1 > 0.0) {
            let prop = ((1.0 - frac) * e0).hypot(frac * e1) * dr / dv.abs();
            prop.max(0.1 * dr)
        } else {
            0.5 * dr
        };
        (r_est, err)
    }
}

/// Blinded expected-only `HybridNew` adaptive search (`REV-UX-04`): searches directly for the
/// requested background-only quantile crossing(s) without ever computing, logging, printing, or
/// emitting an observed limit.
pub fn hybrid_new_expected_search(
    model: &Model,
    opts: &HybridNewOptions,
    quantiles: &[f64],
    log: &dyn Fn(&str),
) -> Result<HybridExpectedResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!("HybridNew: cl must be in (0, 1), got {}", opts.cl));
    }
    if opts.toys_per_point == 0 {
        return Err("HybridNew: toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(format!(
            "HybridNew: invalid search range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }
    if opts.max_iters == 0 {
        return Err("HybridNew: max_iters must be >= 1".into());
    }
    if quantiles.is_empty() {
        return Err("HybridNew expected search: quantiles list must not be empty".into());
    }
    for &q in quantiles {
        if !(0.0..=1.0).contains(&q) || !q.is_finite() {
            return Err(format!(
                "HybridNew expected search: quantile must be in [0, 1], got {q}"
            ));
        }
    }
    toys::limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;

    let alpha = 1.0 - opts.cl;
    let tail = opts.test_stat.tail_direction();
    let mut eval_opts = opts.clone();
    eval_opts.full_b_toys = true;
    eval_opts.expected_quantiles = quantiles.to_vec();

    // For non-frequentist toy modes, replace `n_obs` with pre-fit B-only Asimov so real observed
    // counts are never even touched during toy point evaluation.
    let eval_model = if opts.toy_mode == ToyMode::Frequentist {
        model.clone()
    } else {
        let b_asimov = model.bin_yields(&model.nominal(0.0), true);
        model.with_data(Some(b_asimov), None, None)
    };

    // Strictly blind asymptotic hint (never touches observed data).
    let asym_opts = LimitsOptions {
        cl: opts.cl,
        blind: true,
        qtilde: true,
        rule: match opts.rule {
            HybridRule::Cls => LimitRule::Cls,
            HybridRule::Pmu => LimitRule::Pmu,
        },
        signal_for_expected: 0.0,
        expected_only: true,
        observed_only: false,
        legacy_pmu_compat: false,
    };
    let asym = stats::limits_with(model, &asym_opts, &crate::quiet).ok();
    let eps_r = 1e-9 * (opts.r_max - opts.r_min).max(1.0);
    let hint_for_quantile = |q: f64| -> f64 {
        let qs = [0.025, 0.16, 0.5, 0.84, 0.975];
        let raw = if let Some(a) = &asym {
            let ex = a.expected;
            if ex.iter().all(|v| v.is_finite() && *v > 0.0) {
                if q <= qs[0] {
                    ex[0]
                } else if q >= qs[4] {
                    ex[4]
                } else {
                    let mut val = ex[2];
                    for k in 0..4 {
                        if q >= qs[k] && q <= qs[k + 1] {
                            let frac = (q - qs[k]) / (qs[k + 1] - qs[k]);
                            val = ex[k] + frac * (ex[k + 1] - ex[k]);
                            break;
                        }
                    }
                    val
                }
            } else {
                1.0
            }
        } else {
            1.0
        };
        raw.clamp(opts.r_min + eps_r, opts.r_max)
    };

    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
    let eval_blind_at = |r: f64, grid: &mut HybridNewGrid| -> Result<toys::HypoTestPoint, String> {
        let tol = 1e-9 * r.abs().max(1.0);
        if let Some(existing) = grid.points.iter().find(|p| (p.r - r).abs() <= tol) {
            return Ok(existing.clone());
        }
        let mut pt = toys::eval_hypo_test(&eval_model, r, &eval_opts)?;
        // Blind observed fields on the point so even saved grids cannot leak `q_obs`.
        pt.q_obs = 0.0;
        pt.clsb = 0.0;
        pt.clsb_err = 0.0;
        pt.clb = 0.0;
        pt.clb_err = 0.0;
        pt.cls = 0.0;
        pt.cls_err = 0.0;
        grid.insert(pt.clone());
        Ok(pt)
    };

    let mut expected = Vec::with_capacity(quantiles.len());
    let mut total_iters = 0usize;
    let mut all_converged = true;

    for &q in quantiles {
        let r_hint = hint_for_quantile(q);
        // Ensure anchor at `r_min` (or analytic CLs(0) = 1) and evaluate `r_hint`.
        let (mut r_lo, mut val_lo, mut err_lo) =
            if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
                (0.0, 1.0, 0.0)
            } else {
                let pt0 = eval_blind_at(opts.r_min, &mut grid)?;
                let (v0, e0) = pt0.expected_metric(q, opts.rule, tail)?;
                (opts.r_min, v0, e0)
            };
        if val_lo < alpha {
            return Err(format!(
                "HybridNew expected ({:.1}%): {} = {} at r_min = {} is already below target {}",
                q * 100.0,
                opts.rule.as_str(),
                g(val_lo, 4),
                g(opts.r_min, 5),
                g(alpha, 4)
            ));
        }

        // Reuse any existing grid points to form the tightest starting bracket around `alpha`.
        let mut best_hi: Option<(f64, f64, f64)> = None;
        for pt in &grid.points {
            let (v, e) = pt.expected_metric(q, opts.rule, tail)?;
            if v > alpha {
                if pt.r > r_lo {
                    r_lo = pt.r;
                    val_lo = v;
                    err_lo = e;
                }
            } else if best_hi.is_none_or(|(rh, _, _)| pt.r < rh) {
                best_hi = Some((pt.r, v, e));
            }
        }

        if best_hi.is_none() || best_hi.is_some_and(|(rh, _, _)| rh <= r_lo) {
            let pt_h = eval_blind_at(r_hint, &mut grid)?;
            let (vh, eh) = pt_h.expected_metric(q, opts.rule, tail)?;
            if vh > alpha {
                if r_hint > r_lo {
                    r_lo = r_hint;
                    val_lo = vh;
                    err_lo = eh;
                }
                let mut r_try = (r_lo * 1.5).max(r_lo + 0.1).min(opts.r_max);
                for _ in 0..20 {
                    if r_try <= r_lo {
                        break;
                    }
                    let pt = eval_blind_at(r_try, &mut grid)?;
                    let (v, e) = pt.expected_metric(q, opts.rule, tail)?;
                    if v <= alpha {
                        best_hi = Some((r_try, v, e));
                        break;
                    }
                    r_lo = r_try;
                    val_lo = v;
                    err_lo = e;
                    if (r_try - opts.r_max).abs() <= 1e-12 * opts.r_max.abs().max(1.0) {
                        break;
                    }
                    r_try = (r_try * 2.0).min(opts.r_max);
                }
            } else {
                best_hi = Some((r_hint, vh, eh));
            }
        }

        let Some((mut r_hi, mut val_hi, mut err_hi)) = best_hi else {
            return Err(format!(
                "HybridNew expected ({:.1}%): could not bracket upper limit below r_max = {} ({} = {})",
                q * 100.0,
                g(opts.r_max, 5),
                opts.rule.as_str(),
                g(val_lo, 4)
            ));
        };

        // Tighten lower end if `r_lo` is still far below `r_hi`.
        if r_lo == opts.r_min && r_hi > r_lo + eps_r {
            let mut r_try = 0.5 * (r_lo + r_hi);
            for _ in 0..12 {
                if r_try <= r_lo + 1e-12 * r_hi.abs().max(1.0) {
                    break;
                }
                let pt = eval_blind_at(r_try, &mut grid)?;
                let (v, e) = pt.expected_metric(q, opts.rule, tail)?;
                if v > alpha {
                    r_lo = r_try;
                    val_lo = v;
                    err_lo = e;
                    break;
                }
                r_hi = r_try;
                val_hi = v;
                err_hi = e;
                r_try = 0.5 * (r_lo + r_hi);
            }
        }

        // Safeguarded log-secant / bisection refinement directly on `expected_metric(q)`.
        let mut q_conv = false;
        let mut last_err = err_lo.max(err_hi);
        for _ in 1..=opts.max_iters {
            let (r_est, _) =
                hybrid_interp_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
            let half_bracket = 0.5 * (r_hi - r_lo);
            let dr_req = toys::limit_accuracy(r_est, opts.r_abs_acc, opts.r_rel_acc)?;
            if toys::is_converged(r_est, half_bracket, last_err, opts)?
                || half_bracket <= 0.25 * dr_req
            {
                q_conv = half_bracket <= dr_req;
                break;
            }
            total_iters += 1;
            let dr = r_hi - r_lo;
            let r_mid = if val_lo > 0.0 && val_hi > 0.0 && val_lo > val_hi {
                let log_lo = val_lo.ln();
                let log_hi = val_hi.ln();
                let frac = ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85);
                r_lo + dr * frac
            } else {
                0.5 * (r_lo + r_hi)
            };
            let pt = eval_blind_at(r_mid, &mut grid)?;
            let (v_mid, e_mid) = pt.expected_metric(q, opts.rule, tail)?;
            last_err = e_mid;
            if v_mid > alpha {
                r_lo = r_mid;
                val_lo = v_mid;
                err_lo = e_mid;
            } else {
                r_hi = r_mid;
                val_hi = v_mid;
                err_hi = e_mid;
            }
        }
        all_converged &= q_conv;

        let (lim, lim_err) = match toys::limit_from_grid(&grid, opts.cl, opts.rule, Some(q)) {
            Ok(pair) => pair,
            Err(_) => {
                let (r_est, err) =
                    hybrid_interp_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
                (r_est, err.max(1e-12))
            }
        };
        log(&format!(
            "  HybridNew expected {:4.1}%: r < {} +/- {} @ {}% CL ({})",
            q * 100.0,
            g(lim, 5),
            g(lim_err, 4),
            g(100.0 * opts.cl, 6),
            if q_conv { "converged" } else { "max_iters" }
        ));
        expected.push((q, lim, lim_err));
    }

    let total_toys = grid.total_toys();
    Ok(HybridExpectedResult {
        expected,
        grid,
        iterations: total_iters,
        converged: all_converged,
        total_toys,
    })
}

/// Binned `HybridNew` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N -T M` toy loop).
pub(super) fn hybrid_new(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    if o.read_hybrid_results || !o.grid_files.is_empty() {
        return hybrid_new_from_grid(o, Some(model));
    }
    // `-t N` (N > 0) means N toy datasets in Combine, NOT toys per point (`CLI-05`): require `-T/--toysH`
    // explicitly whenever `-t N` is passed without `--toysFile`.
    if o.toys > 0 && o.toys_file.is_none() && o.toys_h.is_none() {
        return Err(format!(
            "HybridNew with -t {} (toy datasets) without -T/--toysH: pass -T/--toysH <M> to set toys per point (or omit -t for observed data)",
            o.toys
        ));
    }
    if o.toys < -1 {
        return Err(format!("HybridNew with -t {}: not supported yet", o.toys));
    }
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a limit has a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let mut m = model.clone();
    with_r_range(&mut m, o);

    // Combine v10.3.1 defaults (`CLI-01`, `TOY-07`):
    // - omitted `--LHCmode`: `(TestStatKind::Lep, ToyMode::PriorPredictive, HybridRule::Cls)`
    // - `LHC-limits`: `HybridNewOptions::lhc_limits()`
    // - `LHC-significance`: `HybridNewOptions::lhc_significance()`
    // - `LHC-feldman-cousins`: `HybridNewOptions::lhc_feldman_cousins()` (`Profile` + `Frequentist` + `Pmu`)
    let (preset, is_sig_mode) = match o.lhc_mode.as_str() {
        "" => (
            HybridNewOptions {
                test_stat: TestStatKind::Lep,
                toy_mode: ToyMode::PriorPredictive,
                rule: HybridRule::Cls,
                ..HybridNewOptions::default()
            },
            o.significance_flag,
        ),
        "LHC-limits" => (HybridNewOptions::lhc_limits(), o.significance_flag),
        "LHC-significance" => (HybridNewOptions::lhc_significance(), true),
        "LHC-feldman-cousins" => (HybridNewOptions::lhc_feldman_cousins(), false),
        other => {
            return Err(format!(
                "HybridNew --LHCmode {other}: expected LHC-limits, LHC-significance, or LHC-feldman-cousins"
            ));
        }
    };
    let rule = if o.rule.is_empty() {
        preset.rule
    } else {
        let parsed = parse_hybrid_rule(&o.rule)?;
        if o.lhc_mode == "LHC-feldman-cousins" && parsed != HybridRule::Pmu {
            return Err(
                "HybridNew --LHCmode LHC-feldman-cousins uses pure frequentist Pmu (CLs+b) rule; incompatible with --rule CLs"
                    .into(),
            );
        }
        parsed
    };
    if o.lhc_mode == "LHC-feldman-cousins" && o.single_point.is_none() {
        return Err(
            "HybridNew --LHCmode LHC-feldman-cousins requires --singlePoint <r> (or --readHybridResults --grid <files>); for a full 1D Feldman-Cousins scan use -M FeldmanCousins"
                .into(),
        );
    }
    let test_stat = if o.test_stat.is_empty() {
        preset.test_stat
    } else {
        TestStatKind::parse(&o.test_stat)?
    };
    let toy_mode = resolve_hybrid_toy_mode(o, preset.toy_mode);
    let fit_nuisances = o.fit_nuisances.unwrap_or(true);
    let toys_per_point = o.toys_h.unwrap_or(500);
    let (r_min, r_max) = m.bounds[m.primary_poi()];
    let r_min = if r_min.is_finite() { r_min } else { 0.0 };
    let r_max = if r_max.is_finite() { r_max } else { 20.0 };
    if r_min.is_nan() || r_max.is_nan() || r_min > r_max {
        return Err(format!(
            "HybridNew: invalid/inverted POI range [{}, {}]",
            g(r_min, 6),
            g(r_max, 6)
        ));
    }
    if matches!(test_stat, TestStatKind::Lhc | TestStatKind::Mlz) && r_max < 0.0 {
        return Err(format!(
            "HybridNew: --rMax ({}) must be >= 0 when using testStat {}",
            g(r_max, 6),
            test_stat.as_str()
        ));
    }
    if o.single_point.is_none() && !is_sig_mode && test_stat == TestStatKind::Lhc && r_max <= 0.0 {
        return Err(format!(
            "HybridNew: --rMax ({}) must be > 0 for upper-limit search with testStat LHC",
            g(r_max, 6)
        ));
    }
    if let Some(r_pt) = o.single_point {
        if test_stat == TestStatKind::Lhc && r_pt < 0.0 {
            return Err(format!(
                "HybridNew: --singlePoint {} must be >= 0 for testStat LHC",
                g(r_pt, 6)
            ));
        }
        if (o.r_min.is_some() || o.r_max.is_some()) && (r_pt < r_min || r_pt > r_max) {
            return Err(format!(
                "HybridNew: --singlePoint {} lies outside POI range [{}, {}]",
                g(r_pt, 6),
                g(r_min, 6),
                g(r_max, 6)
            ));
        }
    }

    // Verify primary data fit convergence honestly (`EXT-29`) without touching observed data when
    // strictly blinded (`--expectedFromGrid` with non-frequentist toys).
    if o.expected_from_grid.is_none() {
        let mut m_check = m.clone();
        let poi_idx = m_check.primary_poi();
        if test_stat == TestStatKind::Lhc && m_check.bounds[poi_idx].0 < 0.0 {
            m_check.bounds[poi_idx].0 = 0.0;
        }
        let _ = check_profile_best_fit("HybridNew", &m_check, o.single_point)?;
    } else if toy_mode == ToyMode::Frequentist {
        let (b_fit, b_logs) = fit_capturing_warnings(&m, &[(m.poi.clone(), 0.0)], None)?;
        if !b_fit.converged || !b_fit.warnings.is_empty() {
            for line in &b_logs {
                if !line.to_ascii_lowercase().starts_with("warning:") {
                    eprintln!("combine: warning (HybridNew B-only fit): {line}");
                }
            }
        }
        check_fit_quality("HybridNew (B-only fit)", &b_fit, Some(&m), false)?;
    }

    let mut opts = HybridNewOptions {
        test_stat,
        toy_mode,
        rule,
        cl: o.cl,
        toys_per_point,
        seed: o.seed as u64,
        r_abs_acc: o.r_abs_acc.unwrap_or(0.0),
        r_rel_acc: o.r_rel_acc.unwrap_or(0.05),
        cls_acc: o.cls_acc,
        full_b_toys: o.full_b_toys,
        expected_quantiles: o.expected_from_grid.into_iter().collect(),
        r_min,
        r_max,
        fit_nuisances,
        ..HybridNewOptions::default()
    };

    let root_path = file_name(o, "HybridNew");
    let i_toy = active_i_toy(o);
    let asimov_toys = asimov_saved_toy(&m, o);

    // Multi-toy (`-t N -T M` or `--toysFile -t N`) outer toy dataset loop (`CLI-14`).
    if let Some(batch) = toy_batch {
        let mut all_rows: Vec<(f64, f64, i32, f32)> = Vec::with_capacity(batch.len());
        let mut merged_grid = HybridNewGrid::new(test_stat, toy_mode);
        let run_sig = is_sig_mode || (test_stat == TestStatKind::Mlz && o.single_point.is_none());
        type HybridBatchEntry = (Vec<(f64, f64, i32, f32)>, Option<HybridNewGrid>);
        let batch_results: Vec<HybridBatchEntry> = run_with_fork(o.fork, || {
            let mut out = Vec::with_capacity(batch.len());
            for (toy, toy_idx) in batch {
                let toy_m = toy.to_model(&m);
                let mut toy_opts = opts.clone();
                toy_opts.seed =
                    toys::derive_toy_seed(o.seed as u64, 0x4859_4252_4944_0001, *toy_idx as usize);
                if run_sig {
                    let sig = toys::hybrid_new_significance(&toy_m, &toy_opts)?;
                    let (val, err) = if sig.is_lower_bound {
                        if o.pvalue {
                            (sig.p_upper, 0.0)
                        } else {
                            (sig.z_lower, 0.0)
                        }
                    } else if o.pvalue {
                        (sig.p_value, sig.p_value_err)
                    } else {
                        (sig.significance, sig.significance_err)
                    };
                    out.push((vec![(val, err, *toy_idx, -1.0f32)], None));
                } else if let Some(r_pt) = o.single_point {
                    let pt = toys::eval_hypo_test_with_clb_refinement(&toy_m, r_pt, &toy_opts)?;
                    let (metric, metric_err) = pt.metric(rule);
                    let mut g_one = HybridNewGrid::new(test_stat, toy_mode);
                    g_one.insert(pt);
                    out.push((vec![(metric, metric_err, *toy_idx, -1.0f32)], Some(g_one)));
                } else if let Some(q) = o.expected_from_grid {
                    let res = hybrid_new_expected_search(&toy_m, &toy_opts, &[q], &crate::quiet)?;
                    let rows: Vec<(f64, f64, i32, f32)> = res
                        .expected
                        .iter()
                        .map(|&(qf, lim, err)| (lim, err, *toy_idx, qf as f32))
                        .collect();
                    out.push((rows, Some(res.grid)));
                } else {
                    let res = toys::hybrid_new_limit(&toy_m, &toy_opts, &crate::quiet)?;
                    if !res.converged || !res.observed.is_finite() {
                        return Err(format!(
                                "HybridNew toy #{toy_idx} limit search did not converge ({}, last estimate {} +/- {})",
                                res.stop_reason.as_str(),
                                g(res.observed, 6),
                                g(res.observed_err, 5)
                            ));
                    }
                    out.push((
                        vec![(res.observed, res.observed_err, *toy_idx, -1.0f32)],
                        Some(res.grid),
                    ));
                }
            }
            Ok(out)
        })?;
        for (rows, grid_opt) in batch_results {
            all_rows.extend(rows);
            if let Some(g_one) = grid_opt {
                for pt in g_one.points {
                    merged_grid.insert(pt);
                }
            }
        }
        println!("\n -- Hybrid New -- ");
        let mean_val = all_rows.iter().map(|r| r.0).sum::<f64>() / all_rows.len().max(1) as f64;
        println!(
            "{} toys evaluated (mean {} = {})",
            batch.len(),
            if run_sig {
                "significance"
            } else if o.single_point.is_some() {
                rule.as_str()
            } else {
                "limit"
            },
            g(mean_val, 6)
        );
        let tree = finalize_limit_tree(limit_tree(&all_rows, mh(o), o.seed), &m, o, None)?;
        let raw_toys: Vec<ToyDataset> = batch.iter().map(|(t, _)| t.clone()).collect();
        write_result_with_toys(&root_path, tree, &m, o, Some((&raw_toys, false)))?;
        if !merged_grid.points.is_empty() && (o.save_hybrid_result || o.save_grid.is_some()) {
            toys::save_grid(&merged_grid, &grid_companion_path(&root_path))?;
            if let Some(out_grid) = &o.save_grid {
                toys::save_grid(&merged_grid, Path::new(out_grid))?;
            }
        }
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, None, "HybridNew", mh(o))?;
        }
        return Ok(());
    }

    // 1. Discovery significance (`--LHCmode LHC-significance` / `--significance`)
    if is_sig_mode || (test_stat == TestStatKind::Mlz && o.single_point.is_none()) {
        let sig = run_with_fork(o.fork, || toys::hybrid_new_significance(&m, &opts))?;
        println!("\n -- Hybrid New -- ");
        let (val, err) = if sig.is_lower_bound {
            // `TOY-09`: zero surviving toys -> print one-sided Clopper-Pearson lower bound without bogus `+/-`.
            println!("{}", sig.format_summary(o.pvalue));
            println!("       (q0_obs = {})", g(sig.q0_obs, 6));
            if o.pvalue {
                (sig.p_upper, 0.0)
            } else {
                (sig.z_lower, 0.0)
            }
        } else if o.pvalue {
            println!(
                "p-value of background: {} +/- {}",
                g(sig.p_value, 6),
                g(sig.p_value_err, 5)
            );
            println!(
                "       (Significance = {} +/- {}, q0_obs = {})",
                g(sig.significance, 6),
                g(sig.significance_err, 5),
                g(sig.q0_obs, 6)
            );
            (sig.p_value, sig.p_value_err)
        } else {
            println!(
                "Significance: {} +/- {}",
                g(sig.significance, 6),
                g(sig.significance_err, 5)
            );
            println!(
                "       (p-value = {} +/- {}, q0_obs = {})",
                g(sig.p_value, 6),
                g(sig.p_value_err, 5),
                g(sig.q0_obs, 6)
            );
            (sig.significance, sig.significance_err)
        };
        let tree = finalize_limit_tree(
            limit_tree(&[(val, err, i_toy, -1.0)], mh(o), o.seed),
            &m,
            o,
            None,
        )?;
        write_result_with_toys(
            &root_path,
            tree,
            &m,
            o,
            asimov_toys.as_deref().map(|ts| (ts, true)),
        )?;
        if o.save_workspace {
            let best_fit = fit(&m, &[], None, &crate::quiet).ok();
            save_workspace_snapshot(
                &root_path,
                card_path,
                &m,
                best_fit.as_ref(),
                "HybridNew",
                mh(o),
            )?;
        }
        return Ok(());
    }

    // 2. Single hypothesis-test point (`--singlePoint <r>`)
    if let Some(r_pt) = o.single_point {
        if let Some(q) = o.expected_from_grid {
            opts.full_b_toys = true;
            let eval_model = if opts.toy_mode == ToyMode::Frequentist {
                m.clone()
            } else {
                let b_asimov = m.bin_yields(&m.nominal(0.0), true);
                m.with_data(Some(b_asimov), None, None)
            };
            let mut pt = run_with_fork(o.fork, || toys::eval_hypo_test(&eval_model, r_pt, &opts))?;
            pt.q_obs = 0.0;
            pt.clsb = 0.0;
            pt.clsb_err = 0.0;
            pt.clb = 0.0;
            pt.clb_err = 0.0;
            pt.cls = 0.0;
            pt.cls_err = 0.0;
            let (exp_metric, exp_err) = pt.expected_metric(q, rule, test_stat.tail_direction())?;
            println!("\n -- Hybrid New -- ");
            println!(
                "Expected {:4.1}% ({} = {}): {} = {} +/- {}",
                q * 100.0,
                m.poi,
                g(r_pt, 6),
                rule.as_str(),
                g(exp_metric, 5),
                g(exp_err, 4),
            );
            let mut grid = HybridNewGrid::new(test_stat, toy_mode);
            grid.insert(pt);
            let tree = finalize_limit_tree(
                limit_tree(&[(exp_metric, exp_err, i_toy, q as f32)], mh(o), o.seed),
                &m,
                o,
                None,
            )?;
            write_result_with_toys(
                &root_path,
                tree,
                &m,
                o,
                asimov_toys.as_deref().map(|ts| (ts, true)),
            )?;
            toys::save_grid(&grid, &grid_companion_path(&root_path))?;
            if let Some(out_grid) = &o.save_grid {
                toys::save_grid(&grid, Path::new(out_grid))?;
            }
            if o.save_workspace {
                save_workspace_snapshot(&root_path, card_path, &m, None, "HybridNew", mh(o))?;
            }
            return Ok(());
        }
        let pt = run_with_fork(o.fork, || {
            toys::eval_hypo_test_with_clb_refinement(&m, r_pt, &opts)
        })?;
        let (metric, metric_err) = pt.metric(rule);
        println!("\n -- Hybrid New -- ");
        println!(
            "{} = {}: {} = {} +/- {}  (CLs = {} +/- {}, CLs+b = {} +/- {}, CLb = {} +/- {})",
            m.poi,
            g(r_pt, 6),
            rule.as_str(),
            g(metric, 5),
            g(metric_err, 4),
            g(pt.cls, 5),
            g(pt.cls_err, 4),
            g(pt.clsb, 5),
            g(pt.clsb_err, 4),
            g(pt.clb, 5),
            g(pt.clb_err, 4)
        );
        if rule == HybridRule::Cls && pt.clb < 0.05 {
            eprintln!(
                "combine: note (HybridNew): small CLb = {} (refined with {} B-only toys)",
                g(pt.clb, 4),
                pt.q_b.len()
            );
        }
        let mut grid = HybridNewGrid::new(test_stat, toy_mode);
        grid.insert(pt);
        let tree = finalize_limit_tree(
            limit_tree(&[(metric, metric_err, i_toy, -1.0)], mh(o), o.seed),
            &m,
            o,
            None,
        )?;
        write_result_with_toys(
            &root_path,
            tree,
            &m,
            o,
            asimov_toys.as_deref().map(|ts| (ts, true)),
        )?;
        toys::save_grid(&grid, &grid_companion_path(&root_path))?;
        if let Some(out_grid) = &o.save_grid {
            toys::save_grid(&grid, Path::new(out_grid))?;
        }
        if o.save_workspace {
            let best_fit = fit(&m, &[], None, &crate::quiet).ok();
            save_workspace_snapshot(
                &root_path,
                card_path,
                &m,
                best_fit.as_ref(),
                "HybridNew",
                mh(o),
            )?;
        }
        return Ok(());
    }

    // 3. Adaptive upper-limit search: strictly blinded when `--expectedFromGrid` is set (`REV-UX-04`).
    if let Some(q) = o.expected_from_grid {
        let res = run_with_fork(o.fork, || {
            hybrid_new_expected_search(&m, &opts, &[q], &combine_warn_log)
        })?;
        if !res.converged || res.expected.iter().any(|&(_, lim, _)| !lim.is_finite()) {
            let msg = format!(
                "HybridNew expected ({:.1}%) limit search did not converge within {} iterations",
                q * 100.0,
                opts.max_iters
            );
            eprintln!("combine: warning: {msg}");
            return Err(msg);
        }
        println!("\n -- Hybrid New -- ");
        let mut rows = Vec::new();
        for &(qf, lim, err) in &res.expected {
            println!(
                "Expected {:4.1}%: {} < {} +/- {} @ {}% CL",
                qf * 100.0,
                m.poi,
                g(lim, 6),
                g(err, 5),
                g(100.0 * o.cl, 6)
            );
            rows.push((lim, err, i_toy, qf as f32));
        }
        let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
        write_result_with_toys(
            &root_path,
            tree,
            &m,
            o,
            asimov_toys.as_deref().map(|ts| (ts, true)),
        )?;
        toys::save_grid(&res.grid, &grid_companion_path(&root_path))?;
        if let Some(out_grid) = &o.save_grid {
            toys::save_grid(&res.grid, Path::new(out_grid))?;
        }
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, None, "HybridNew", mh(o))?;
        }
        return Ok(());
    }

    let res = run_with_fork(o.fork, || {
        toys::hybrid_new_limit(&m, &opts, &combine_warn_log)
    })?;
    if !res.converged || !res.observed.is_finite() {
        let msg = format!(
            "HybridNew limit search did not converge ({:?}, last estimate {} +/- {} after {} iterations)",
            res.stop_reason,
            g(res.observed, 6),
            g(res.observed_err, 5),
            res.iterations
        );
        eprintln!("combine: warning: {msg}");
        return Err(msg);
    }
    println!("\n -- Hybrid New -- ");
    println!(
        "Limit: {} < {} +/- {} @ {}% CL",
        m.poi,
        g(res.observed, 6),
        g(res.observed_err, 5),
        g(100.0 * o.cl, 6)
    );
    println!(
        "Convergence: {} ({} iterations, {} total toys)",
        res.stop_reason.as_str(),
        res.iterations,
        res.total_toys
    );
    let rows = vec![(res.observed, res.observed_err, i_toy, -1.0)];
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
    write_result_with_toys(
        &root_path,
        tree,
        &m,
        o,
        asimov_toys.as_deref().map(|ts| (ts, true)),
    )?;
    toys::save_grid(&res.grid, &grid_companion_path(&root_path))?;
    if let Some(out_grid) = &o.save_grid {
        toys::save_grid(&res.grid, Path::new(out_grid))?;
    }
    if o.save_workspace {
        let best_fit = fit(&m, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            &m,
            best_fit.as_ref(),
            "HybridNew",
            mh(o),
        )?;
    }
    Ok(())
}

/// Binned `FeldmanCousins` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N -T M` toy loop).
pub(super) fn feldman_cousins(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    // `-t N` (N > 0) means N toy datasets in Combine, NOT toys per point (`CLI-05`): require `-T/--toysH`
    // explicitly whenever `-t N` is passed without `--toysFile`.
    if o.toys > 0 && o.toys_file.is_none() && o.toys_h.is_none() {
        return Err(format!(
            "FeldmanCousins with -t {} (toy datasets) without -T/--toysH: pass -T/--toysH <M> to set toys per point (or omit -t for observed data)",
            o.toys
        ));
    }
    if o.toys < -1 {
        return Err(format!(
            "FeldmanCousins with -t {}: not supported yet",
            o.toys
        ));
    }
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a confidence interval requires a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let toy_mode = resolve_toy_mode(o, ToyMode::Frequentist);
    let toys_per_point = o.toys_h.unwrap_or(500);
    let (r_min, r_max_bound) = m.bounds[m.primary_poi()];
    let r_min = if r_min.is_finite() { r_min } else { 0.0 };
    let r_max_bound = if r_max_bound.is_finite() {
        r_max_bound
    } else {
        5.0
    };
    if r_min.is_nan() || r_max_bound.is_nan() || r_min >= r_max_bound {
        return Err(format!(
            "FeldmanCousins: invalid POI range [{}, {}]",
            g(r_min, 6),
            g(r_max_bound, 6)
        ));
    }
    // When `--rMax` is not explicitly restricted, start the initial grid at `5.0` (when `r_min < 5.0`
    // and model bound exceeds `5.0`) so geometric auto-extension (`TOY-06`) expands seamlessly up to
    // `model.bounds[poi].1` while maintaining fine scan resolution.
    let initial_r_max = if o.r_max.is_none()
        && o.set_parameter_ranges_raw.is_empty()
        && r_min < 5.0
        && r_max_bound > 5.0
    {
        5.0
    } else {
        r_max_bound
    };
    let points = if o.points_given { o.points } else { 21 };

    let opts = FeldmanCousinsOptions {
        cl: o.cl,
        toys_per_point,
        toy_mode,
        seed: o.seed as u64,
        points,
        r_min,
        r_max: initial_r_max,
    };
    let refine = FeldmanCousinsRefineOptions {
        r_abs_acc: o.r_abs_acc.unwrap_or(0.0),
        r_rel_acc: o.r_rel_acc.unwrap_or(0.01),
        ..FeldmanCousinsRefineOptions::default()
    };

    let root_path = file_name(o, "FeldmanCousins");
    let i_toy = active_i_toy(o);

    if let Some(batch) = toy_batch {
        let rows: Vec<(f64, f64, i32, f32)> = run_with_fork(o.fork, || {
            let mut out = Vec::with_capacity(batch.len());
            for (toy, toy_idx) in batch {
                let toy_m = toy.to_model(&m);
                let mut toy_opts = opts.clone();
                toy_opts.seed =
                    toys::derive_toy_seed(o.seed as u64, 0x4645_4C44_434F_0001, *toy_idx as usize);
                if let Some(r_pt) = o.single_point {
                    let pt = toys::feldman_cousins_point(
                        &toy_m,
                        &[(toy_m.poi.clone(), r_pt)],
                        &toy_opts,
                    )?;
                    out.push((pt.p_value, pt.p_value_err, *toy_idx, -1.0f32));
                } else {
                    let res = toys::feldman_cousins_1d_with_refine(
                        &toy_m,
                        &toy_opts,
                        &refine,
                        &crate::quiet,
                    )?;
                    if o.lower_limit {
                        out.push((res.lower, res.lower_err, *toy_idx, -1.0f32));
                    } else {
                        out.push((res.upper, res.upper_err, *toy_idx, -1.0f32));
                    }
                }
            }
            Ok(out)
        })?;
        println!("\n -- FeldmanCousins++ -- ");
        let mean_val = rows.iter().map(|r| r.0).sum::<f64>() / rows.len().max(1) as f64;
        println!("{} toys evaluated; mean = {}", rows.len(), g(mean_val, 6));
        let mut tree = limit_tree(&rows, mh(o), o.seed);
        if let Some(r_pt) = o.single_point {
            tree.columns
                .push((m.poi.clone(), Column::F32(vec![r_pt as f32; rows.len()])));
        }
        tree = finalize_limit_tree(tree, &m, o, None)?;
        let raw_toys: Vec<ToyDataset> = batch.iter().map(|(t, _)| t.clone()).collect();
        write_result_with_toys(&root_path, tree, &m, o, Some((&raw_toys, false)))?;
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, None, "FeldmanCousins", mh(o))?;
        }
        return Ok(());
    }

    // Verify primary data fit convergence honestly (`EXT-29`).
    let _ = check_profile_best_fit("FeldmanCousins", &m, o.single_point)?;
    let asimov_toys = asimov_saved_toy(&m, o);

    if let Some(r_pt) = o.single_point {
        let pt = run_with_fork(o.fork, || {
            toys::feldman_cousins_point(&m, &[(m.poi.clone(), r_pt)], &opts)
        })?;
        println!("\n -- FeldmanCousins++ -- ");
        println!(
            "{} = {}: q_obs = {}, q_crit = {}, p-value = {} +/- {} ({})",
            m.poi,
            g(r_pt, 6),
            g(pt.q_obs, 5),
            g(pt.q_crit, 5),
            g(pt.p_value, 5),
            g(pt.p_value_err, 4),
            if pt.in_belt { "accepted" } else { "excluded" }
        );
        let mut tree = limit_tree(&[(pt.p_value, pt.p_value_err, i_toy, -1.0)], mh(o), o.seed);
        tree.columns
            .push((m.poi.clone(), Column::F32(vec![r_pt as f32])));
        tree = finalize_limit_tree(tree, &m, o, None)?;
        write_result_with_toys(
            &root_path,
            tree,
            &m,
            o,
            asimov_toys.as_deref().map(|ts| (ts, true)),
        )?;
        if o.save_workspace {
            let best_fit = fit(&m, &[], None, &crate::quiet).ok();
            save_workspace_snapshot(
                &root_path,
                card_path,
                &m,
                best_fit.as_ref(),
                "FeldmanCousins",
                mh(o),
            )?;
        }
        return Ok(());
    }

    let res = run_with_fork(o.fork, || {
        toys::feldman_cousins_1d_with_refine(&m, &opts, &refine, &crate::quiet)
    })?;
    for w in &res.warnings {
        eprintln!("combine: warning (FeldmanCousins): {w}");
    }
    // Fail closed when the requested endpoint is truncated at a scan edge (`TOY-06`, `CLI-11`).
    if o.lower_limit {
        if res.hit_lower_scan_edge || !res.lower.is_finite() {
            return Err(format!(
                "FeldmanCousins lower limit did not converge (truncated at scan edge r_min = {}); widen --rMin",
                g(res.lower, 6)
            ));
        }
    } else if res.hit_upper_scan_edge || !res.upper.is_finite() {
        return Err(format!(
            "FeldmanCousins upper limit did not converge (truncated at scan edge r_max = {}); widen --rMax",
            g(res.upper, 6)
        ));
    }
    println!("\n -- FeldmanCousins++ -- ");
    let rows = if o.lower_limit {
        println!(
            "Limit: {} > {} +/- {} @ {}% CL",
            m.poi,
            g(res.lower, 6),
            g(res.lower_err, 5),
            g(100.0 * res.cl, 6)
        );
        vec![(res.lower, res.lower_err, i_toy, -1.0f32)]
    } else {
        println!(
            "Limit: {} < {} +/- {} @ {}% CL",
            m.poi,
            g(res.upper, 6),
            g(res.upper_err, 5),
            g(100.0 * res.cl, 6)
        );
        vec![(res.upper, res.upper_err, i_toy, -1.0f32)]
    };
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
    write_result_with_toys(
        &root_path,
        tree,
        &m,
        o,
        asimov_toys.as_deref().map(|ts| (ts, true)),
    )?;
    if o.save_workspace {
        let best_fit = fit(&m, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            &m,
            best_fit.as_ref(),
            "FeldmanCousins",
            mh(o),
        )?;
    }
    Ok(())
}

/// Binned `GenerateOnly` CLI entry point.
pub(super) fn generate_only(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let r = generated_signal(&m, o);
    let root_path = file_name(o, "GenerateOnly");
    let toys_path = toys_companion_path(&root_path);

    let (generated, rows) = if o.toys == -1 {
        // `dataset()` already replaced `m` with the requested Asimov dataset.
        let toy = ToyDataset {
            seed: o.seed as u64,
            index: 0,
            n_obs: m.n_obs.clone(),
            gobs: m.gobs.clone(),
            bb_gobs: m.bb_gobs.clone(),
            signal_strength: r,
        };
        (vec![toy], vec![(r, 0.0, -1, -1.0f32)])
    } else if o.toys > 0 {
        let mode = resolve_toy_mode(o, ToyMode::PriorPredictive);
        // Verify model fit quality honestly (`EXT-29`).
        let _ = check_profile_best_fit("GenerateOnly", &m, Some(r))?;
        if mode == ToyMode::Frequentist && !o.bypass_frequentist_fit {
            let (base_fit, base_logs) = fit_capturing_warnings(&m, &[(m.poi.clone(), r)], None)?;
            if !base_fit.converged || !base_fit.warnings.is_empty() {
                for line in &base_logs {
                    if !line.to_ascii_lowercase().starts_with("warning:") {
                        eprintln!("combine: warning (GenerateOnly frequentist fit): {line}");
                    }
                }
            }
            check_fit_quality("GenerateOnly (frequentist fit)", &base_fit, Some(&m), false)?;
        }
        let generated = toys::generate_toys_at_pois_with_options(
            &m,
            o.toys as usize,
            &[(m.poi.clone(), r)],
            mode,
            o.seed as u64,
            toys::OtherPoisPolicy::FixAllPois,
            o.bypass_frequentist_fit,
        )?;
        let rows: Vec<(f64, f64, i32, f32)> = (0..generated.len())
            .map(|i| (r, 0.0, i as i32 + 1, -1.0f32))
            .collect();
        (generated, rows)
    } else {
        return Err("GenerateOnly requires -t N (N > 0, or -t -1 for Asimov)".into());
    };

    println!("\n --- GenerateOnly --- ");
    println!(
        "Generated {} toy(s) at {} = {} (seed = {})",
        generated.len(),
        m.poi,
        g(r, 6),
        o.seed
    );
    let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
    let toys_dir = build_toys_directory(&m, &generated, o.toys == -1);
    write(&root_path, vec![("toys", toys_dir)], vec![tree])?;
    toys::save_toys(&generated, &toys_path)?;
    println!(
        "Saved toys to {} (toys/toy_*) and {}",
        root_path.display(),
        toys_path.display()
    );
    if o.save_workspace {
        save_workspace_snapshot(&root_path, card_path, &m, None, "GenerateOnly", mh(o))?;
    }
    Ok(())
}

/// Parametric & discrete-profiling `GenerateOnly` CLI entry point.
pub(super) fn wave3_generate_only(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    // `CLI-22`: never silently write summary-only JSON that cannot be replayed on workspace/unbinned inputs.
    if o.save_toys {
        return Err(
            "GenerateOnly --saveToys is not supported on workspace or parametric datacard inputs (replayable event-level toys cannot be written to .toys.json yet); stopping rather than writing summary-only output"
                .into(),
        );
    }
    let poi_name = dm.base.primary_poi_name()?.to_string();
    let r = wave3_generated_signal(dm, o)?;
    let root_path = file_name(o, "GenerateOnly");

    let (gen_combo, gen_params) = if o.toys_frequentist && !o.bypass_frequentist_fit {
        let fast_opts = ParametricFitOptions {
            compute_covariance: false,
            ..ParametricFitOptions::default()
        };
        if has_floating_discrete(dm) {
            let cond = discrete::fit_discrete_with(
                dm,
                &[(poi_name.clone(), r)],
                None,
                &fast_opts,
                EnvelopeStrategy::Auto,
                &combine_warn_log,
            )?;
            check_fit_quality(
                "GenerateOnly (frequentist fit)",
                &cond.best_fit,
                None,
                false,
            )?;
            (cond.best_combo, cond.best_fit.point)
        } else {
            let mat = materialize_locked(dm)?;
            let cond = parametric::fit_parametric_with(
                &mat,
                &[(poi_name.clone(), r)],
                None,
                &fast_opts,
                &combine_warn_log,
            )?;
            check_fit_quality("GenerateOnly (frequentist fit)", &cond, None, false)?;
            (dm.default_combo(), cond.point)
        }
    } else {
        (dm.default_combo(), dm.base.nominal(r))
    };
    let (gen_model, _, _) = dm.materialize(&gen_combo)?;

    let rows = if o.toys == -1 {
        let _asimov = parametric::generate_asimov_parametric_at(&gen_model, &gen_params)?;
        vec![(r, 0.0, -1, -1.0f32)]
    } else if o.toys > 0 {
        let n = o.toys as usize;
        let mut rows = Vec::with_capacity(n);
        let base_seed = o.seed as u64;
        for i in 0..n {
            let toy_seed = base_seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(i as u64 + 1);
            let mut rng = Rng::new(toy_seed);
            let _toy_model =
                parametric::generate_toy_parametric(&gen_model, &gen_params, &mut rng)?;
            rows.push((r, 0.0, i as i32 + 1, -1.0f32));
        }
        rows
    } else {
        return Err("GenerateOnly requires -t N (N > 0, or -t -1 for Asimov)".into());
    };

    println!("\n --- GenerateOnly --- ");
    println!(
        "Generated {} parametric toy(s) at {poi_name} = {} (seed = {})",
        rows.len(),
        g(r, 6),
        o.seed
    );
    let mut tree = limit_tree(&rows, mh(o), o.seed);
    let combo_rows = vec![gen_combo.clone(); rows.len()];
    append_wave3_extra_branches(
        &mut tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&combo_rows),
        None,
    )?;
    write_result(&root_path, tree)?;
    Ok(())
}
