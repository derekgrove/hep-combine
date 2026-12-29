//! Unified `AsymptoticLimits` and `Significance` CLI handlers across binned ([`Model`]),
//! parametric ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`])
//! likelihoods via [`ProfileableLikelihood`].

use std::path::PathBuf;

use hep_root::write::Tree;
use rayon::prelude::*;

use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::fit;
use crate::likelihood::{
    self, asymptotic_limits_with_flags, significance_generic, single_point_generic,
    ProfileableLikelihood,
};
use crate::model::Model;
use crate::parametric;
use crate::pyfmt::g;
use crate::stats::{
    self, LimitRule, Limits, LimitsOptions, SignificanceOptions, SinglePointResult, QUANTILES,
};
use crate::toys::ToyDataset;

use super::options::{parse_limit_rule, save_workspace_snapshot, Options};
use super::root_out::{
    active_i_toy, append_wave3_extra_branches, file_name, finalize_limit_tree, grid_companion_path,
    limit_tree, mh, set_limit_syst, write_result, write_result_with_toys,
};
use super::wave4::{has_floating_discrete, materialize_locked};
use super::{
    asimov_saved_toy, check_fit_quality, check_likelihood_fit_quality, check_profile_best_fit,
    combine_warn_log, fit_capturing_warnings, split_path_list, with_r_range,
};

/// Parse one or more `SinglePointResult` objects from a JSON value (single object, array, or `{"points": [...]}`).
fn parse_single_point_json(
    val: &serde_json::Value,
    ctx: &str,
) -> Result<Vec<SinglePointResult>, String> {
    let parse_one =
        |obj: &serde_json::Map<String, serde_json::Value>| -> Result<SinglePointResult, String> {
            let r = obj
                .get("r")
                .and_then(serde_json::Value::as_f64)
                .ok_or_else(|| format!("{ctx}: grid entry missing finite 'r'"))?;
            let cls = obj
                .get("cls")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(f64::NAN);
            let clsb = obj
                .get("clsb")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(f64::NAN);
            let clb = obj
                .get("clb")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(f64::NAN);
            let cls_obs = obj
                .get("cls_obs")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(cls);
            let mut expected = [f64::NAN; 5];
            if let Some(exp) = obj.get("expected") {
                if let Some(map) = exp.as_object() {
                    for (idx, (key, _)) in QUANTILES.iter().enumerate() {
                        if let Some(v) = map.get(*key).and_then(serde_json::Value::as_f64) {
                            expected[idx] = v;
                        }
                    }
                } else if let Some(arr) = exp.as_array() {
                    for (idx, item) in arr.iter().take(5).enumerate() {
                        if let Some(v) = item.as_f64() {
                            expected[idx] = v;
                        }
                    }
                }
            }
            Ok(SinglePointResult {
                r,
                cls,
                cls_obs,
                clsb,
                clb,
                expected,
            })
        };

    if let Some(arr) = val.as_array() {
        arr.iter()
            .enumerate()
            .map(|(i, v)| {
                v.as_object()
                    .ok_or_else(|| format!("{ctx}[{i}]: expected JSON object"))
                    .and_then(parse_one)
            })
            .collect()
    } else if let Some(obj) = val.as_object() {
        if let Some(arr) = obj.get("points").and_then(serde_json::Value::as_array) {
            arr.iter()
                .enumerate()
                .map(|(i, v)| {
                    v.as_object()
                        .ok_or_else(|| format!("{ctx}.points[{i}]: expected JSON object"))
                        .and_then(parse_one)
                })
                .collect()
        } else {
            Ok(vec![parse_one(obj)?])
        }
    } else {
        Err(format!("{ctx}: expected JSON object or array"))
    }
}

/// Validated `AsymptoticLimits` execution configuration shared across all likelihood backends.
struct AsymptoticPlan {
    rule: LimitRule,
    rule_label: &'static str,
    prefit: bool,
    observed: bool,
    expected: bool,
    legacy_pmu_compat: bool,
}

impl AsymptoticPlan {
    fn from_options(o: &Options) -> Result<Self, String> {
        let rule = parse_limit_rule(&o.rule)?;
        let rule_label = match rule {
            LimitRule::Cls => "CLs",
            LimitRule::Pmu => "Pmu",
        };
        // (Combine prints a number at any level: the end of a search that has found nothing. The level is a float:
        // 0.99999998 is 1. And below 1.1e-16 one minus the level is 1, and Combine's searches find nothing either)
        if !(o.cl > 0.0 && o.cl < 1.0) {
            return Err(format!(
                "--cl {}: a limit has a confidence level above 0 and below 1",
                g(o.cl, 6)
            ));
        }
        if 1.0 - o.cl >= 1.0 {
            return Err(format!(
                "--cl {}: too near 0 for a limit (one minus the level is 1)",
                g(o.cl, 6)
            ));
        }
        // --bypassFrequentistFit counts as --noFitAsimov here, as in Combine
        let prefit = o.run == "blind" || o.no_fit_asimov || o.bypass_frequentist_fit;
        let observed = matches!(o.run.as_str(), "both" | "observed") && o.run != "blind";
        let expected = matches!(o.run.as_str(), "both" | "blind" | "expected");
        let legacy_pmu_compat = rule == LimitRule::Pmu && o.quirks.is_strict();
        if legacy_pmu_compat {
            o.quirks.emit("Q003");
        }
        Ok(Self {
            rule,
            rule_label,
            prefit,
            observed,
            expected,
            legacy_pmu_compat,
        })
    }

    fn limits_options(&self, o: &Options) -> LimitsOptions {
        LimitsOptions {
            cl: o.cl,
            blind: self.prefit && !self.observed,
            qtilde: o.qtilde,
            rule: self.rule,
            signal_for_expected: o.signal_for_expected,
            expected_only: !self.observed && !self.prefit,
            observed_only: !self.expected,
            legacy_pmu_compat: self.legacy_pmu_compat,
        }
    }
}

/// Interpolate `AsymptoticLimits` from `--getLimitFromGrid` JSON files (with or without a datacard).
pub(super) fn asymptotic_from_grid(o: &Options, model: Option<&Model>) -> Result<(), String> {
    let rule = parse_limit_rule(&o.rule)?;
    if !(o.cl > 0.0 && o.cl < 1.0) {
        return Err(format!(
            "--cl {}: a limit has a confidence level above 0 and below 1",
            g(o.cl, 6)
        ));
    }
    if 1.0 - o.cl >= 1.0 {
        return Err(format!(
            "--cl {}: too near 0 for a limit (one minus the level is 1)",
            g(o.cl, 6)
        ));
    }
    let mut raw_paths = split_path_list(&o.get_limit_from_grid);
    if raw_paths.is_empty() {
        raw_paths = split_path_list(&o.grid_files);
    }
    if raw_paths.is_empty() {
        return Err(
            "AsymptoticLimits --getLimitFromGrid requires at least one grid JSON file".into(),
        );
    }
    let mut points = Vec::new();
    for raw in &raw_paths {
        let mut path = PathBuf::from(raw);
        if raw.ends_with(".root") && grid_companion_path(&path).is_file() {
            path = grid_companion_path(&path);
        }
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("--getLimitFromGrid {}: {e}", path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("--getLimitFromGrid {}: {e}", path.display()))?;
        points.extend(parse_single_point_json(&val, &path.display().to_string())?);
    }
    let lim = likelihood::limit_from_grid(&points, o.cl, rule)?;
    let rule_label = match rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    let show_observed = matches!(o.run.as_str(), "both" | "observed");
    let show_expected = matches!(o.run.as_str(), "both" | "blind" | "expected");
    let poi_name = model.map_or("r", |m| m.poi.as_str());
    println!("\n -- AsymptoticLimits ( {rule_label} ) --");
    let mut rows = Vec::new();
    if show_observed {
        if let Some(v) = lim.observed {
            println!("Observed Limit: {poi_name} < {v:6.4}");
        }
    }
    if show_expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&lim.expected) {
            if v.is_finite() {
                println!("Expected {:4.1}%: {poi_name} < {v:6.4}", q * 100.0);
                rows.push((*v, 0.0, 0, *q));
            }
        }
    }
    if show_observed {
        if let Some(v) = lim.observed {
            rows.push((v, 0.0, 0, -1.0));
        }
    }
    let root_path = file_name(o, "AsymptoticLimits");
    let mut tree = limit_tree(&rows, mh(o), o.seed);
    set_limit_syst(&mut tree, o.systematics);
    if let Some(m) = model {
        tree = finalize_limit_tree(tree, m, o, None)?;
    }
    write_result(&root_path, tree)
}

/// Polymorphic `AsymptoticLimits --singlePoint <r>` driver over any [`ProfileableLikelihood`].
fn run_single_point_generic<L: ProfileableLikelihood>(
    like: &L,
    r_pt: f64,
    plan: &AsymptoticPlan,
    o: &Options,
    finalize_tree: impl FnOnce(Tree, usize) -> Result<Tree, String>,
) -> Result<PathBuf, String> {
    let sp_opts = LimitsOptions {
        cl: o.cl,
        blind: o.run == "blind",
        qtilde: o.qtilde,
        rule: plan.rule,
        signal_for_expected: o.signal_for_expected,
        expected_only: o.run == "expected",
        observed_only: o.run == "observed",
        legacy_pmu_compat: plan.legacy_pmu_compat,
    };
    let sp = single_point_generic(like, r_pt, &sp_opts, &combine_warn_log)?;
    let poi_name = like.primary_poi_name();
    let toy = active_i_toy(o);
    println!("\n -- AsymptoticLimits ( {} ) --", plan.rule_label);
    if plan.observed && sp.cls_obs.is_finite() {
        println!(
            "Single point {poi_name} = {}: {} = {:.4}  (CLs = {:.4}, CLs+b = {:.4}, CLb = {:.4})",
            g(sp.r, 6),
            plan.rule_label,
            sp.cls_obs,
            sp.cls,
            sp.clsb,
            sp.clb
        );
    }
    let mut rows = Vec::new();
    if plan.expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&sp.expected) {
            if v.is_finite() {
                println!(
                    "Expected {:4.1}% ({} at {poi_name} = {}): {:.4}",
                    q * 100.0,
                    plan.rule_label,
                    g(sp.r, 6),
                    v
                );
                rows.push((*v, 0.0, toy, *q));
            }
        }
    }
    if plan.observed && sp.cls_obs.is_finite() {
        rows.push((sp.cls_obs, 0.0, toy, -1.0));
    }
    let root_path = file_name(o, "AsymptoticLimits");
    let tree = finalize_tree(limit_tree(&rows, mh(o), o.seed), rows.len())?;
    write_result(&root_path, tree)?;
    let grid_path = grid_companion_path(&root_path);
    let text = serde_json::to_string_pretty(&sp.to_json())
        .map_err(|e| format!("{}: {e}", grid_path.display()))?;
    std::fs::write(&grid_path, text + "\n").map_err(|e| format!("{}: {e}", grid_path.display()))?;
    Ok(root_path)
}

/// Polymorphic `AsymptoticLimits` driver over any [`ProfileableLikelihood`] (`Model`,
/// `ParametricModel`, `DiscreteModel`).
fn run_asymptotic_generic<L: ProfileableLikelihood>(
    like: &L,
    plan: &AsymptoticPlan,
    o: &Options,
    adjust_limits: impl FnOnce(&mut Limits) -> Result<(), String>,
    finalize_tree: impl FnOnce(Tree, usize) -> Result<Tree, String>,
) -> Result<PathBuf, String> {
    let lim_opts = plan.limits_options(o);
    let mut l = asymptotic_limits_with_flags(
        like,
        &lim_opts,
        plan.prefit,
        plan.expected,
        plan.observed,
        &combine_warn_log,
    )?;
    adjust_limits(&mut l)?;

    let poi_name = like.primary_poi_name();
    let toy = active_i_toy(o);
    println!("\n -- AsymptoticLimits ( {} ) --", plan.rule_label);
    let mut rows = Vec::new();
    if plan.observed {
        if let Some(v) = l.observed {
            println!("Observed Limit: {poi_name} < {v:6.4}");
        }
    }
    if plan.expected {
        for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&l.expected) {
            println!("Expected {:4.1}%: {poi_name} < {v:6.4}", q * 100.0);
            rows.push((*v, 0.0, toy, *q));
        }
    }
    if plan.observed {
        if let Some(v) = l.observed {
            rows.push((v, 0.0, toy, -1.0));
        }
    }
    let root_path = file_name(o, "AsymptoticLimits");
    let tree = finalize_tree(limit_tree(&rows, mh(o), o.seed), rows.len())?;
    write_result(&root_path, tree)?;
    Ok(root_path)
}

/// Polymorphic `Significance` driver over any [`ProfileableLikelihood`] (`Model`,
/// `ParametricModel`, `DiscreteModel`).
fn run_significance_generic<L: ProfileableLikelihood>(
    like: &L,
    o: &Options,
    finalize_tree: impl FnOnce(Tree) -> Result<Tree, String>,
) -> Result<PathBuf, String> {
    if o.toys > 0 && o.toys_file.is_none() {
        return Err("Significance with -t N (N > 0) is not supported yet".into());
    }
    let opts = SignificanceOptions {
        expected: false, // `dataset()` / `prepare_wave3_dataset()` already applied `-t -1` or `--toysFile`
        expect_signal: 0.0,
        uncapped: o.uncapped,
        signal_for_significance: o.signal_for_significance,
        use_minos: o.use_minos,
    };
    let s = significance_generic(like, &opts, &combine_warn_log)?;
    println!("\n -- Significance -- ");
    let stored = if o.pvalue {
        println!("p-value of background: {}", g(s.pvalue, 6));
        println!("       (Significance = {})", g(s.significance, 6));
        s.pvalue
    } else {
        println!("Significance: {}", g(s.significance, 6));
        s.significance
    };
    let row = (stored, 0.0, active_i_toy(o), -1.0);
    let root_path = file_name(o, "Significance");
    let tree = finalize_tree(limit_tree(&[row], mh(o), o.seed))?;
    write_result(&root_path, tree)?;
    Ok(root_path)
}

/// Combine's binned standard-CLs range-widening check & warning diagnostics when the observed
/// best fit hits `rMax` or the observed limit exceeds Combine's 32x search horizon.
fn adjust_binned_observed_range(
    model: &Model,
    o: &Options,
    prefit: bool,
    l: &mut Limits,
) -> Result<(), String> {
    let Some(mut limit) = l.observed else {
        return Ok(());
    };
    let poi_idx = model.primary_poi();
    let best =
        |m: &Model| -> Result<f64, String> { Ok(fit(m, &[], None, &crate::quiet)?.point[poi_idx]) };
    let at = |r: f64, top: f64| r >= top * (1.0 - 1e-6);
    let (lo, top) = model.bounds[poi_idx];
    let mut r = best(model)?;
    // Where Combine's own search for the observed limit ends (`AsymptoticLimits::runLimit`): it looks from the
    // best r to three of the errors its fit has for r beyond it, takes that end five times to its double, and
    // where the limit is further still it prints the end, which is no limit. The error is Minuit's, and at
    // the least a fiftieth of r's range. At an end of a range that the fit would leave it is no measure of
    // anything: at most the range, and half of it or more where the likelihood is flat across the range
    // (0.65 to 1 of it in every run of Combine looked at); only at a top that the likelihood falls steeply
    // towards is it small (b100's 0.036 of the range)
    let search_ends =
        |r: f64, top: f64, errors: f64| 32.0 * (r.max(0.0) + 3.0 * errors * (top - lo));
    // The top of r's range is the one Combine fits the data in: after its search for the expected limits,
    // where that runs first. It counts where the best r is at the top, and the limit is measured from there,
    // and where the limit is far above the range
    let mut reached = top;
    if o.run == "both" && (at(r, top) || limit > search_ends(r, top, 0.5)) {
        let asimov_bg = stats::asimov_background(model, prefit, &crate::quiet)?;
        reached = top_after_expected_search(&asimov_bg, o)?;
    }
    if at(r, top) && reached > top {
        let mut wide = model.clone();
        wide.bounds[poi_idx].1 = reached;
        l.observed = stats::limits(&wide, o.cl, prefit, true, &crate::quiet)?.observed;
        limit = l.observed.unwrap_or(limit);
        r = best(&wide)?;
    }
    let stuck = at(r, reached);
    let (nearest, furthest) = (search_ends(r, reached, 0.02), search_ends(r, reached, 1.0));
    let ends = format!(
        "between {} and {} (32 times the sum of the best r and three of the errors its fit has for r)",
        g(nearest, 6),
        g(furthest, 6)
    );
    let search = if limit > furthest {
        format!(
            ". Combine's own search for the limit ends before it, {ends}, and Combine prints where it ends"
        )
    } else if limit > search_ends(r, reached, if stuck { 0.02 } else { 0.5 }) {
        format!(
            ". Combine's own search for the limit ends {ends}, and where that is before the limit Combine prints where it ends"
        )
    } else {
        String::new()
    };
    let widened = if reached > top {
        format!(
            ", where Combine's search for the expected limits has taken it from {}",
            g(top, 6)
        )
    } else {
        String::new()
    };
    if stuck && search.is_empty() {
        eprintln!(
            "combine: the best fit of r is at the top of its range, {}{widened}: the observed limit is measured from there, as Combine's is, and is further out than with a range that holds the best fit (--rMax)",
            g(reached, 6)
        );
    } else if stuck {
        eprintln!(
            "combine: the best fit of r is at the top of its range, {}{widened}: the observed limit, {}, is measured from there and is further out than with a range that holds the best fit (--rMax){search}",
            g(reached, 6),
            g(limit, 6)
        );
    } else if !search.is_empty() {
        eprintln!(
            "combine: the observed limit, {}, is far above r's range, {} to {}{widened} (--rMax){search}",
            g(limit, 6),
            g(lo, 6),
            g(reached, 6)
        );
    }
    Ok(())
}

/// Binned `AsymptoticLimits` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N` toy loop).
pub(super) fn asymptotic(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    if o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty() {
        return asymptotic_from_grid(o, Some(model));
    }
    let plan = AsymptoticPlan::from_options(o)?;
    // with -t -1 the data are an Asimov dataset, and the limit is "observed" on it. The fits of r on the data and on
    // the Asimov dataset stay in r's range, as Combine's do: where the data's best r is beyond it, the limit is
    // further out than with a range that holds it
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let poi_idx = m.primary_poi();
    let (r_lo, r_hi) = m.bounds[poi_idx];
    if r_lo.is_nan() || r_hi.is_nan() || r_lo > r_hi {
        return Err(format!(
            "AsymptoticLimits: invalid/inverted POI bounds [{}, {}]",
            g(r_lo, 6),
            g(r_hi, 6)
        ));
    }
    if o.qtilde && r_hi < 0.0 {
        return Err(format!(
            "--rMax ({}) must be >= 0 when qtilde=1",
            g(r_hi, 6)
        ));
    }
    let model = &m;

    if let Some(batch) = toy_batch {
        let lim_opts = plan.limits_options(o);
        let sp_opts = LimitsOptions {
            cl: o.cl,
            blind: o.run == "blind",
            qtilde: o.qtilde,
            rule: plan.rule,
            signal_for_expected: o.signal_for_expected,
            expected_only: o.run == "expected",
            observed_only: o.run == "observed",
            legacy_pmu_compat: plan.legacy_pmu_compat,
        };
        let per_toy: Vec<Vec<(f64, f64, i32, f32)>> = batch
            .par_iter()
            .map(
                |(toy, i_toy)| -> Result<Vec<(f64, f64, i32, f32)>, String> {
                    let toy_model = toy.to_model(model);
                    let mut rows = Vec::with_capacity(6);
                    if let Some(r_pt) = o.single_point {
                        let sp = single_point_generic(&toy_model, r_pt, &sp_opts, &crate::quiet)?;
                        if plan.expected {
                            for (q, v) in
                                [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&sp.expected)
                            {
                                if v.is_finite() {
                                    rows.push((*v, 0.0, *i_toy, *q));
                                }
                            }
                        }
                        if plan.observed && sp.cls_obs.is_finite() {
                            rows.push((sp.cls_obs, 0.0, *i_toy, -1.0));
                        }
                    } else {
                        let l = asymptotic_limits_with_flags(
                            &toy_model,
                            &lim_opts,
                            plan.prefit,
                            plan.expected,
                            plan.observed,
                            &crate::quiet,
                        )?;
                        if plan.expected {
                            for (q, v) in [0.025f32, 0.16, 0.5, 0.84, 0.975].iter().zip(&l.expected)
                            {
                                if v.is_finite() {
                                    rows.push((*v, 0.0, *i_toy, *q));
                                }
                            }
                        }
                        if plan.observed {
                            if let Some(v) = l.observed {
                                rows.push((v, 0.0, *i_toy, -1.0));
                            }
                        }
                    }
                    Ok(rows)
                },
            )
            .collect::<Result<Vec<_>, String>>()?;

        let mut all_rows = Vec::with_capacity(batch.len() * 6);
        let mut obs_vals = Vec::with_capacity(batch.len());
        for rows in per_toy {
            for r in &rows {
                if (r.3 + 1.0).abs() < 1e-6 && r.0.is_finite() {
                    obs_vals.push(r.0);
                }
            }
            all_rows.extend(rows);
        }
        println!("\n -- AsymptoticLimits ( {} ) --", plan.rule_label);
        if !obs_vals.is_empty() {
            let mean = obs_vals.iter().sum::<f64>() / obs_vals.len() as f64;
            println!(
                "{} toys; mean observed limit: {} < {:6.4}",
                batch.len(),
                model.poi,
                mean
            );
        } else {
            println!("{} toys evaluated.", batch.len());
        }
        let root_path = file_name(o, "AsymptoticLimits");
        let tree = finalize_limit_tree(limit_tree(&all_rows, mh(o), o.seed), model, o, None)?;
        let raw_toys: Vec<ToyDataset> = batch.iter().map(|(t, _)| t.clone()).collect();
        write_result_with_toys(&root_path, tree, model, o, Some((&raw_toys, false)))?;
        if o.save_workspace {
            save_workspace_snapshot(
                &root_path,
                card_path,
                model,
                None,
                "AsymptoticLimits",
                mh(o),
            )?;
        }
        return Ok(());
    }

    if plan.prefit {
        // the expected limits are then on a dataset made at the parameters' values as they stand, which here is the
        // card's: not after a fit has moved them, nor with a nuisance set by hand
        if o.toys == -1 && o.toys_frequentist && !o.bypass_frequentist_fit {
            return Err(
                "AsymptoticLimits --run blind or --noFitAsimov with -t -1 --toysFrequentist: not supported yet"
                    .into(),
            );
        }
        if let Some((k, _)) = o.set.iter().find(|(k, _)| {
            model
                .names
                .iter()
                .position(|n| n == k)
                .is_some_and(|at| at < model.n_lnn)
        }) {
            return Err(format!(
                "AsymptoticLimits --run blind or --noFitAsimov with --setParameters {k}: not supported yet"
            ));
        }
    }

    // Check primary fit quality honestly (`EXT-15`) without ever touching observed data when blinded.
    if !plan.prefit {
        let (b_fit, b_logs) = fit_capturing_warnings(model, &[(model.poi.clone(), 0.0)], None)?;
        if !b_fit.converged || !b_fit.warnings.is_empty() {
            for line in &b_logs {
                if !line.to_ascii_lowercase().starts_with("warning:") {
                    eprintln!("combine: warning (AsymptoticLimits B-only fit): {line}");
                }
            }
        }
        check_fit_quality("AsymptoticLimits (B-only fit)", &b_fit, Some(model), false)?;
    }
    if plan.observed {
        let mut data_check = model.clone();
        let poi_idx = data_check.primary_poi();
        if o.qtilde {
            data_check.bounds[poi_idx].0 = 0.0;
        } else if data_check.bounds[poi_idx].0 >= 0.0 {
            data_check.bounds[poi_idx].0 = f64::NEG_INFINITY;
        }
        let _ = check_profile_best_fit("AsymptoticLimits (data fit)", &data_check, None)?;
    }

    let finalize = |tree: Tree, _n_rows: usize| finalize_limit_tree(tree, model, o, None);
    let root_path = if let Some(r_pt) = o.single_point {
        run_single_point_generic(model, r_pt, &plan, o, finalize)?
    } else {
        let is_standard_cls =
            o.qtilde && plan.rule == LimitRule::Cls && o.signal_for_expected == 0.0;
        run_asymptotic_generic(
            model,
            &plan,
            o,
            |lim| {
                if is_standard_cls {
                    adjust_binned_observed_range(model, o, plan.prefit, lim)
                } else {
                    Ok(())
                }
            },
            finalize,
        )?
    };
    if let Some(asimov_toys) = asimov_saved_toy(model, o) {
        let sidecar = super::root_out::toys_companion_path(&root_path);
        crate::toys::save_toys(&asimov_toys, &sidecar)?;
    }
    if o.save_workspace {
        let best_fit = if plan.observed {
            fit(model, &[], None, &crate::quiet).ok()
        } else {
            None
        };
        save_workspace_snapshot(
            &root_path,
            card_path,
            model,
            best_fit.as_ref(),
            "AsymptoticLimits",
            mh(o),
        )?;
    }
    Ok(())
}

/// The top of r's range when Combine's AsymptoticLimits comes to fit the data. Its search for the expected limits
/// runs first, takes the top to 1.1 times every r it tries at or beyond it, and the range stays that way
/// (`AsymptoticLimits::findExpectedLimitFromCrossing`). This is that search on the Asimov dataset `asimov`, step for
/// step.
fn top_after_expected_search(asimov: &Model, o: &Options) -> Result<f64, String> {
    let poi_idx = asimov.primary_poi();
    let top = asimov.bounds[poi_idx].1;
    let mut reached = top;
    let mut p = stats::Profile::new(asimov)?;
    let nll0 = p.min_nll;
    let alpha = 1.0 - o.cl;
    // the NLL above the best fit where the limit of a quantile is
    let level = |quantile: f64| {
        0.5 * (stats::norm_ppf(quantile) + stats::norm_isf(quantile * alpha)).powi(2)
    };
    let r_abs_acc = o.r_abs_acc.unwrap_or(0.0005);
    let r_rel_acc = o.r_rel_acc.unwrap_or(0.005);
    let accurate = |r: f64, err: f64| err <= (r_rel_acc * r).max(r_abs_acc);
    let close = 0.05 * o.tolerance;

    // the first step is compared with the NLL in the middle of the range, where Combine has put r before it starts,
    // the nuisances at the best fit
    let wanted = level(0.5);
    let mut there = asimov.nll(&asimov.with_value(&p.best.point, &asimov.poi, 0.5 * top)?) - nll0;
    let (mut r, mut err, mut overstepped) = (0.05 * top, top, false);
    let mut stride = r;
    let mut stepped = false;
    // (Combine's loops end by the accuracies alone; these also end where a step no longer moves r, as none does once
    // the accuracies are 0. The dataset has a median limit, so the steps reach the level)
    for step in 0.. {
        if accurate(r, err) {
            break;
        }
        if step == 100_000_000 {
            return Err(format!(
                "the search for the expected limits has not reached the median in {step} steps of {} from the top of r's range, {}",
                g(0.05 * top, 6),
                g(top, 6)
            ));
        }
        if r >= reached {
            reached = 1.1 * r;
        }
        let here = p.nll(r) - nll0;
        stepped = true;
        if (here - wanted).abs() < close {
            break;
        }
        let from = r;
        if here < wanted {
            if wanted - here < 0.5 * (wanted - there).abs() {
                stride *= 0.5;
            }
            r += stride;
        } else {
            stride *= 0.5;
            overstepped = true;
            r -= stride;
        }
        if overstepped {
            err = stride;
        }
        there = here;
        if r == from {
            break;
        }
    }
    if !stepped {
        return Ok(reached);
    }
    let median = r;
    let sigma = median / stats::norm_isf(0.5 * alpha);
    {
        // a limit, or none where the search has made no step
        let mut bisect = |quantile: f64, mut lo: f64, mut hi: f64| {
            let wanted = level(quantile);
            let (mut r, mut err) = (0.5 * (lo + hi), 0.5 * (hi - lo));
            let mut stepped = false;
            while !accurate(r, err) {
                if r >= reached {
                    reached = 1.1 * r;
                }
                let here = p.nll(r) - nll0;
                stepped = true;
                if (here - wanted).abs() < close {
                    break;
                }
                if here < wanted {
                    lo = r;
                } else {
                    hi = r;
                }
                let from = r;
                (r, err) = (0.5 * (lo + hi), 0.5 * (hi - lo));
                if r == from {
                    break;
                }
            }
            stepped.then_some(r)
        };
        let bottom = asimov.bounds[poi_idx].0.max(0.0);
        let mut the_rest = || {
            let lowest = bisect(0.025, bottom, median)?;
            bisect(0.16, lowest, median)?;
            let above = bisect(0.84, median, median + 2.0 * sigma)?;
            bisect(0.975, above, median + 4.0 * sigma)
        };
        the_rest();
    }
    Ok(reached)
}

/// Binned `Significance` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N` toy loop).
pub(super) fn significance(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    let mut m = model.clone();
    if o.redefine_signal_pois.is_empty()
        && o.physics_model.is_none()
        && o.physics_model_file.is_none()
        && !o.snapshot_loaded
    {
        let poi_idx = m.primary_poi();
        m.bounds[poi_idx].1 = m.r_max.unwrap_or(f64::INFINITY);
    }
    if !o.uncapped {
        let poi_idx = m.primary_poi();
        if o.signal_for_significance > m.bounds[poi_idx].1 {
            return Err(format!(
                "Significance: --rMax ({}) must be >= --signalForSignificance ({})",
                g(m.bounds[poi_idx].1, 6),
                g(o.signal_for_significance, 6)
            ));
        }
    }

    if let Some(batch) = toy_batch {
        let opts = SignificanceOptions {
            expected: false,
            expect_signal: 0.0,
            uncapped: o.uncapped,
            signal_for_significance: o.signal_for_significance,
            use_minos: o.use_minos,
        };
        let rows: Vec<(f64, f64, i32, f32)> = batch
            .par_iter()
            .map(|(toy, i_toy)| -> Result<(f64, f64, i32, f32), String> {
                let toy_model = toy.to_model(&m);
                let s = significance_generic(&toy_model, &opts, &crate::quiet)?;
                let stored = if o.pvalue { s.pvalue } else { s.significance };
                Ok((stored, 0.0, *i_toy, -1.0f32))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mean = rows.iter().map(|r| r.0).sum::<f64>() / rows.len().max(1) as f64;
        println!("\n -- Significance -- ");
        if o.pvalue {
            println!(
                "{} toys; mean p-value of background: {}",
                rows.len(),
                g(mean, 6)
            );
        } else {
            println!("{} toys; mean Significance: {}", rows.len(), g(mean, 6));
        }
        let root_path = file_name(o, "Significance");
        let tree = finalize_limit_tree(limit_tree(&rows, mh(o), o.seed), &m, o, None)?;
        let raw_toys: Vec<ToyDataset> = batch.iter().map(|(t, _)| t.clone()).collect();
        write_result_with_toys(&root_path, tree, &m, o, Some((&raw_toys, false)))?;
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, None, "Significance", mh(o))?;
        }
        return Ok(());
    }
    // Verify primary free and null fits converged honestly (`EXT-15`).
    {
        let mut m_check = m.clone();
        let poi_idx = m_check.primary_poi();
        let mu0 = o.signal_for_significance;
        if o.uncapped {
            if m_check.bounds[poi_idx].0 >= mu0 || m_check.bounds[poi_idx].0 == 0.0 {
                m_check.bounds[poi_idx].0 = f64::NEG_INFINITY;
            }
        } else {
            if mu0 > m_check.bounds[poi_idx].1 {
                return Err(format!(
                    "Significance: --rMax ({}) must be >= --signalForSignificance ({})",
                    g(m_check.bounds[poi_idx].1, 6),
                    g(mu0, 6)
                ));
            }
            m_check.bounds[poi_idx].0 = mu0;
        }
        let hint = (mu0 != 0.0).then_some(mu0);
        let best_fit = check_profile_best_fit("Significance (free fit)", &m_check, hint)?;
        let (null_fit, null_logs) = fit_capturing_warnings(
            &m_check,
            &[(m_check.poi.clone(), mu0)],
            Some(&best_fit.point),
        )?;
        if !null_fit.converged || !null_fit.warnings.is_empty() {
            for line in &null_logs {
                if !line.to_ascii_lowercase().starts_with("warning:") {
                    eprintln!("combine: warning (Significance null fit): {line}");
                }
            }
        }
        check_fit_quality("Significance (null fit)", &null_fit, Some(&m_check), false)?;
    }

    let root_path = run_significance_generic(&m, o, |tree| finalize_limit_tree(tree, &m, o, None))?;
    if let Some(asimov_toys) = asimov_saved_toy(&m, o) {
        let sidecar = super::root_out::toys_companion_path(&root_path);
        crate::toys::save_toys(&asimov_toys, &sidecar)?;
    }
    if o.save_workspace {
        let best_fit = fit(&m, &[], None, &crate::quiet).ok();
        save_workspace_snapshot(
            &root_path,
            card_path,
            &m,
            best_fit.as_ref(),
            "Significance",
            mh(o),
        )?;
    }
    Ok(())
}

/// Parametric & discrete-profiling `Significance` CLI entry point, dispatching cleanly through
/// [`run_significance_generic`] over [`ProfileableLikelihood`].
pub(super) fn wave3_significance(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    // Verify primary free and null fits converged honestly (`EXT-29`).
    {
        let poi_idx = dm.base.primary_poi()?;
        let poi_name = dm.base.names[poi_idx].clone();
        let mu0 = o.signal_for_significance;
        let mut dm_check = dm.clone();
        if o.uncapped {
            if dm_check.base.bounds[poi_idx].0 >= mu0 || dm_check.base.bounds[poi_idx].0 == 0.0 {
                dm_check.base.bounds[poi_idx].0 = f64::NEG_INFINITY;
            }
        } else {
            if mu0 > dm_check.base.bounds[poi_idx].1 {
                return Err(format!(
                    "Significance: --rMax ({}) must be >= --signalForSignificance ({})",
                    g(dm_check.base.bounds[poi_idx].1, 6),
                    g(mu0, 6)
                ));
            }
            dm_check.base.bounds[poi_idx].0 = mu0;
        }
        if has_floating_discrete(&dm_check) {
            let free =
                discrete::fit_discrete(&dm_check, &[], EnvelopeStrategy::Auto, &combine_warn_log)?;
            let (win_free, _, _) = dm_check.materialize(&free.best_combo)?;
            check_likelihood_fit_quality(
                "Significance (free fit)",
                &free.best_fit,
                Some(&win_free),
                false,
            )?;
            let null = discrete::fit_discrete(
                &dm_check,
                &[(poi_name, mu0)],
                EnvelopeStrategy::Auto,
                &combine_warn_log,
            )?;
            let (win_null, _, _) = dm_check.materialize(&null.best_combo)?;
            check_likelihood_fit_quality(
                "Significance (null fit)",
                &null.best_fit,
                Some(&win_null),
                false,
            )?;
        } else {
            let mat = materialize_locked(&dm_check)?;
            let free = parametric::fit_parametric(&mat, &[], None, &combine_warn_log)?;
            check_likelihood_fit_quality("Significance (free fit)", &free, Some(&mat), false)?;
            let null = parametric::fit_parametric(
                &mat,
                &[(poi_name, mu0)],
                Some(&free.point),
                &combine_warn_log,
            )?;
            check_likelihood_fit_quality("Significance (null fit)", &null, Some(&mat), false)?;
        }
    }

    let finalize = |mut tree: Tree| -> Result<Tree, String> {
        let def_rows = vec![dm.default_combo()];
        append_wave3_extra_branches(
            &mut tree,
            o,
            dm,
            (!dm.slots.is_empty()).then_some(&def_rows),
            None,
        )?;
        Ok(tree)
    };
    if has_floating_discrete(dm) {
        run_significance_generic(dm, o, finalize)?;
    } else {
        let mat = materialize_locked(dm)?;
        run_significance_generic(&mat, o, finalize)?;
    }
    Ok(())
}

/// Parametric & discrete-profiling `AsymptoticLimits` CLI entry point, dispatching cleanly through
/// [`run_asymptotic_generic`] and [`run_single_point_generic`] over [`ProfileableLikelihood`].
pub(super) fn wave3_asymptotic_limits(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty() {
        return asymptotic_from_grid(o, None);
    }
    let plan = AsymptoticPlan::from_options(o)?;
    let poi_idx = dm.base.primary_poi()?;
    let poi_name = dm.base.names[poi_idx].clone();
    let (r_lo, r_hi) = dm.base.bounds[poi_idx];
    if r_lo.is_nan() || r_hi.is_nan() || r_lo > r_hi {
        return Err(format!(
            "AsymptoticLimits: invalid/inverted POI bounds [{}, {}]",
            g(r_lo, 6),
            g(r_hi, 6)
        ));
    }
    if o.qtilde && r_hi < 0.0 {
        return Err(format!(
            "--rMax ({}) must be >= 0 when qtilde=1",
            g(r_hi, 6)
        ));
    }

    // Verify primary B-only and observed data fits converged honestly (`EXT-29`) without touching
    // observed data when strictly blinded.
    if !plan.prefit {
        if has_floating_discrete(dm) {
            let b_fit = discrete::fit_discrete(
                dm,
                &[(poi_name.clone(), 0.0)],
                EnvelopeStrategy::Auto,
                &combine_warn_log,
            )?;
            let (win_b, _, _) = dm.materialize(&b_fit.best_combo)?;
            check_likelihood_fit_quality(
                "AsymptoticLimits (B-only fit)",
                &b_fit.best_fit,
                Some(&win_b),
                false,
            )?;
        } else {
            let mat = materialize_locked(dm)?;
            let b_fit = parametric::fit_parametric(
                &mat,
                &[(poi_name.clone(), 0.0)],
                None,
                &combine_warn_log,
            )?;
            check_likelihood_fit_quality(
                "AsymptoticLimits (B-only fit)",
                &b_fit,
                Some(&mat),
                false,
            )?;
        }
    }
    if plan.observed {
        let mut dm_check = dm.clone();
        if o.qtilde {
            dm_check.base.bounds[poi_idx].0 = 0.0;
        } else if dm_check.base.bounds[poi_idx].0 >= 0.0 {
            dm_check.base.bounds[poi_idx].0 = f64::NEG_INFINITY;
        }
        if has_floating_discrete(&dm_check) {
            let data_fit =
                discrete::fit_discrete(&dm_check, &[], EnvelopeStrategy::Auto, &combine_warn_log)?;
            let (win_d, _, _) = dm_check.materialize(&data_fit.best_combo)?;
            check_likelihood_fit_quality(
                "AsymptoticLimits (data fit)",
                &data_fit.best_fit,
                Some(&win_d),
                false,
            )?;
        } else {
            let mat = materialize_locked(&dm_check)?;
            let data_fit = parametric::fit_parametric(&mat, &[], None, &combine_warn_log)?;
            check_likelihood_fit_quality(
                "AsymptoticLimits (data fit)",
                &data_fit,
                Some(&mat),
                false,
            )?;
        }
    }

    let finalize = |mut tree: Tree, n_rows: usize| -> Result<Tree, String> {
        let def_rows = vec![dm.default_combo(); n_rows];
        append_wave3_extra_branches(
            &mut tree,
            o,
            dm,
            (!dm.slots.is_empty()).then_some(&def_rows),
            None,
        )?;
        Ok(tree)
    };
    if has_floating_discrete(dm) {
        if let Some(r_pt) = o.single_point {
            run_single_point_generic(dm, r_pt, &plan, o, finalize)?;
        } else {
            run_asymptotic_generic(dm, &plan, o, |_| Ok(()), finalize)?;
        }
    } else {
        let mat = materialize_locked(dm)?;
        if let Some(r_pt) = o.single_point {
            run_single_point_generic(&mat, r_pt, &plan, o, finalize)?;
        } else {
            run_asymptotic_generic(&mat, &plan, o, |_| Ok(()), finalize)?;
        }
    }
    Ok(())
}
