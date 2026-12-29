//! Unified `AsymptoticLimits` and `Significance` CLI handlers across binned ([`Model`]),
//! parametric ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`])
//! likelihoods via [`ProfileableLikelihood`].

use std::path::PathBuf;

use rayon::prelude::*;
use serde_json::Value;

use crate::discrete::DiscreteModel;
use crate::fit::fit;
use crate::likelihood::{
    self, asymptotic_limits_with_flags, significance_generic, single_point_generic,
    ProfileableLikelihood,
};
use crate::model::Model;
use crate::pyfmt::g;
use crate::stats::{
    self, LimitRule, Limits, LimitsOptions, SignificanceOptions, SinglePointResult, QUANTILES,
};
use crate::toys::ToyDataset;

use super::options::{parse_limit_rule, Options};
use super::root_out::{active_i_toy, grid_companion_path, LimitRow, Output, Source};
use super::wave4::WorkspaceFitter;
use super::{
    asimov_saved_toy, check_cl, check_profile_best_fit, checked_fit, combine_warn_log,
    split_path_list, with_r_range,
};

/// The quantiles of the expected limits, as `quantileExpected` has them.
const EXPECTED_QUANTILES: [f32; 5] = [0.025, 0.16, 0.5, 0.84, 0.975];

/// Parse one or more `SinglePointResult` objects from a JSON value (single object, array, or `{"points": [...]}`).
fn parse_single_point_json(val: &Value, ctx: &str) -> Result<Vec<SinglePointResult>, String> {
    let points = val.get("points").and_then(Value::as_array);
    let (entries, ctx_of_entry) = match (val, points) {
        (Value::Array(entries), _) => (entries, ctx.to_string()),
        (_, Some(entries)) => (entries, format!("{ctx}.points")),
        (Value::Object(_), None) => return Ok(vec![parse_single_point(val, ctx)?]),
        _ => return Err(format!("{ctx}: expected JSON object or array")),
    };
    entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            if !entry.is_object() {
                return Err(format!("{ctx_of_entry}[{i}]: expected JSON object"));
            }
            parse_single_point(entry, ctx)
        })
        .collect()
}

fn parse_single_point(entry: &Value, ctx: &str) -> Result<SinglePointResult, String> {
    let number = |key: &str| entry.get(key).and_then(Value::as_f64);
    let r = number("r").ok_or_else(|| format!("{ctx}: grid entry missing finite 'r'"))?;
    let cls = number("cls").unwrap_or(f64::NAN);
    let mut expected = [f64::NAN; 5];
    if let Some(given) = entry.get("expected") {
        for (idx, (key, _)) in QUANTILES.iter().enumerate() {
            let value = given.get(*key).or_else(|| given.get(idx));
            if let Some(v) = value.and_then(Value::as_f64) {
                expected[idx] = v;
            }
        }
    }
    Ok(SinglePointResult {
        r,
        cls,
        cls_obs: number("cls_obs").unwrap_or(cls),
        clsb: number("clsb").unwrap_or(f64::NAN),
        clb: number("clb").unwrap_or(f64::NAN),
        expected,
    })
}

/// The exclusion rule of `--rule` and its name, with a confidence level a limit can have.
fn rule_and_label(o: &Options) -> Result<(LimitRule, &'static str), String> {
    let rule = parse_limit_rule(&o.rule)?;
    // (Combine prints a number at any level: the end of a search that has found nothing. The level is a float:
    // 0.99999998 is 1. And below 1.1e-16 one minus the level is 1, and Combine's searches find nothing either)
    check_cl(o, "a limit has")?;
    if 1.0 - o.cl >= 1.0 {
        return Err(format!(
            "--cl {}: too near 0 for a limit (one minus the level is 1)",
            g(o.cl, 6)
        ));
    }
    let label = match rule {
        LimitRule::Cls => "CLs",
        LimitRule::Pmu => "Pmu",
    };
    Ok((rule, label))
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
        let (rule, rule_label) = rule_and_label(o)?;
        // --bypassFrequentistFit counts as --noFitAsimov here, as in Combine
        let prefit = o.run == "blind" || o.no_fit_asimov || o.bypass_frequentist_fit;
        let observed = matches!(o.run.as_str(), "both" | "observed");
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

    /// The options of `--singlePoint`, which takes what `--run` says as it stands.
    fn single_point_options(&self, o: &Options) -> LimitsOptions {
        LimitsOptions {
            blind: o.run == "blind",
            expected_only: o.run == "expected",
            observed_only: o.run == "observed",
            ..self.limits_options(o)
        }
    }

    /// The rows of the `limit` tree: the expected quantiles, and then the observed value, of those `--run` asks for.
    fn rows(&self, expected: &[f64; 5], observed: Option<f64>, toy: i32) -> Vec<LimitRow> {
        let mut rows = Vec::with_capacity(6);
        if self.expected {
            let quantiles = EXPECTED_QUANTILES.iter().zip(expected);
            rows.extend(quantiles.map(|(q, v)| (*v, 0.0, toy, *q)));
        }
        if self.observed {
            rows.extend(observed.map(|v| (v, 0.0, toy, -1.0)));
        }
        rows
    }
}

/// Whether AsymptoticLimits is to interpolate a saved grid.
fn wants_saved_grid(o: &Options) -> bool {
    o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty()
}

/// Interpolate `AsymptoticLimits` from `--getLimitFromGrid` JSON files, with the model of a datacard or without one.
pub(super) fn asymptotic_from_grid(
    o: &Options,
    card: Option<(&Model, &str)>,
) -> Result<(), String> {
    let (rule, rule_label) = rule_and_label(o)?;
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
        let fail = |e: String| format!("--getLimitFromGrid {}: {e}", path.display());
        let text = std::fs::read_to_string(&path).map_err(|e| fail(e.to_string()))?;
        let val: Value = serde_json::from_str(&text).map_err(|e| fail(e.to_string()))?;
        points.extend(parse_single_point_json(&val, &path.display().to_string())?);
    }
    let lim = likelihood::limit_from_grid(&points, o.cl, rule)?;
    let observed = lim
        .observed
        .filter(|_| matches!(o.run.as_str(), "both" | "observed"));
    let poi_name = card.map_or("r", |(model, _)| model.poi.as_str());
    println!("\n -- AsymptoticLimits ( {rule_label} ) --");
    let mut rows = Vec::new();
    if let Some(v) = observed {
        println!("Observed Limit: {poi_name} < {v:6.4}");
    }
    if matches!(o.run.as_str(), "both" | "blind" | "expected") {
        for (q, v) in EXPECTED_QUANTILES.iter().zip(&lim.expected) {
            if v.is_finite() {
                println!("Expected {:4.1}%: {poi_name} < {v:6.4}", q * 100.0);
                rows.push((*v, 0.0, 0, *q));
            }
        }
    }
    rows.extend(observed.map(|v| (v, 0.0, 0, -1.0)));
    let source = match card {
        Some((model, card_path)) => Source::Binned(model, card_path),
        None => Source::Grid,
    };
    Output::new("AsymptoticLimits", source, o).write(&rows, None, &[])
}

/// Polymorphic `AsymptoticLimits --singlePoint <r>` driver over any [`ProfileableLikelihood`].
fn run_single_point_generic<L: ProfileableLikelihood>(
    like: &L,
    r_pt: f64,
    plan: &AsymptoticPlan,
    o: &Options,
    output: &Output,
) -> Result<(), String> {
    let sp = single_point_generic(like, r_pt, &plan.single_point_options(o), &combine_warn_log)?;
    let poi_name = like.primary_poi_name();
    let rule = plan.rule_label;
    let r = g(sp.r, 6);
    println!("\n -- AsymptoticLimits ( {rule} ) --");
    if plan.observed && sp.cls_obs.is_finite() {
        println!(
            "Single point {poi_name} = {r}: {rule} = {:.4}  (CLs = {:.4}, CLs+b = {:.4}, CLb = {:.4})",
            sp.cls_obs, sp.cls, sp.clsb, sp.clb
        );
    }
    let mut rows = plan.rows(&sp.expected, Some(sp.cls_obs), active_i_toy(o));
    rows.retain(|row| row.0.is_finite());
    for (v, _, _, q) in &rows {
        if *q > 0.0 {
            println!(
                "Expected {:4.1}% ({rule} at {poi_name} = {r}): {v:.4}",
                q * 100.0
            );
        }
    }
    output.write(&rows, None, &[])?;
    output.save_companion("grid", &sp.to_json())?;
    Ok(())
}

/// Polymorphic `AsymptoticLimits` driver over any [`ProfileableLikelihood`] (`Model`,
/// `ParametricModel`, `DiscreteModel`).
fn run_asymptotic_generic<L: ProfileableLikelihood>(
    like: &L,
    plan: &AsymptoticPlan,
    o: &Options,
    adjust_limits: impl FnOnce(&mut Limits) -> Result<(), String>,
    output: &Output,
) -> Result<(), String> {
    if let Some(r_pt) = o.single_point {
        return run_single_point_generic(like, r_pt, plan, o, output);
    }
    let mut l = asymptotic_limits_with_flags(
        like,
        &plan.limits_options(o),
        plan.prefit,
        plan.expected,
        plan.observed,
        &combine_warn_log,
    )?;
    adjust_limits(&mut l)?;

    let poi_name = like.primary_poi_name();
    println!("\n -- AsymptoticLimits ( {} ) --", plan.rule_label);
    if let Some(v) = l.observed.filter(|_| plan.observed) {
        println!("Observed Limit: {poi_name} < {v:6.4}");
    }
    let rows = plan.rows(&l.expected, l.observed, active_i_toy(o));
    for (v, _, _, q) in &rows {
        if *q > 0.0 {
            println!("Expected {:4.1}%: {poi_name} < {v:6.4}", q * 100.0);
        }
    }
    output.write(&rows, None, &[])
}

fn significance_options(o: &Options) -> SignificanceOptions {
    SignificanceOptions {
        expected: false, // `dataset()` / `prepare_wave3_dataset()` already applied `-t -1` or `--toysFile`
        expect_signal: 0.0,
        uncapped: o.uncapped,
        signal_for_significance: o.signal_for_significance,
        use_minos: o.use_minos,
    }
}

/// Polymorphic `Significance` driver over any [`ProfileableLikelihood`] (`Model`,
/// `ParametricModel`, `DiscreteModel`).
fn run_significance_generic<L: ProfileableLikelihood>(
    like: &L,
    o: &Options,
    output: &Output,
) -> Result<(), String> {
    if o.toys > 0 && o.toys_file.is_none() {
        return Err("Significance with -t N (N > 0) is not supported yet".into());
    }
    let s = significance_generic(like, &significance_options(o), &combine_warn_log)?;
    println!("\n -- Significance -- ");
    let stored = if o.pvalue {
        println!("p-value of background: {}", g(s.pvalue, 6));
        println!("       (Significance = {})", g(s.significance, 6));
        s.pvalue
    } else {
        println!("Significance: {}", g(s.significance, 6));
        s.significance
    };
    output.write(&[(stored, 0.0, active_i_toy(o), -1.0)], None, &[])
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

/// Refuse a range of the POI that AsymptoticLimits has no limit in.
fn check_poi_range(o: &Options, (lo, hi): (f64, f64)) -> Result<(), String> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(format!(
            "AsymptoticLimits: invalid/inverted POI bounds [{}, {}]",
            g(lo, 6),
            g(hi, 6)
        ));
    }
    if o.qtilde && hi < 0.0 {
        return Err(format!("--rMax ({}) must be >= 0 when qtilde=1", g(hi, 6)));
    }
    Ok(())
}

/// The lower end of the POI's range in the fit of the data: 0 for q-tilde, and none for q where it would stop at 0.
fn data_fit_lower_end(o: &Options, lo: f64) -> f64 {
    if o.qtilde {
        0.0
    } else if lo >= 0.0 {
        f64::NEG_INFINITY
    } else {
        lo
    }
}

/// Binned `AsymptoticLimits` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N` toy loop).
pub(super) fn asymptotic(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[ToyDataset]>,
) -> Result<(), String> {
    if wants_saved_grid(o) {
        return asymptotic_from_grid(o, Some((model, card_path)));
    }
    let plan = AsymptoticPlan::from_options(o)?;
    // with -t -1 the data are an Asimov dataset, and the limit is "observed" on it. The fits of r on the data and on
    // the Asimov dataset stay in r's range, as Combine's do: where the data's best r is beyond it, the limit is
    // further out than with a range that holds it
    let model = &with_r_range(model);
    let poi_idx = model.primary_poi();
    check_poi_range(o, model.bounds[poi_idx])?;
    let output = Output::new("AsymptoticLimits", Source::Binned(model, card_path), o);

    if let Some(batch) = toy_batch {
        let limits_options = plan.limits_options(o);
        let single_point_options = plan.single_point_options(o);
        let limits_of_toy = |(k, toy): (usize, &ToyDataset)| -> Result<Vec<LimitRow>, String> {
            let toy_model = toy.to_model(model);
            let i_toy = k as i32 + 1;
            if let Some(r_pt) = o.single_point {
                let sp =
                    single_point_generic(&toy_model, r_pt, &single_point_options, &crate::quiet)?;
                let observed = Some(sp.cls_obs).filter(|v| v.is_finite());
                return Ok(plan.rows(&sp.expected, observed, i_toy));
            }
            let l = asymptotic_limits_with_flags(
                &toy_model,
                &limits_options,
                plan.prefit,
                plan.expected,
                plan.observed,
                &crate::quiet,
            )?;
            Ok(plan.rows(&l.expected, l.observed, i_toy))
        };
        let per_toy = batch
            .par_iter()
            .enumerate()
            .map(limits_of_toy)
            .collect::<Result<Vec<_>, String>>()?;
        let mut rows = per_toy.concat();
        let is_observed = |row: &LimitRow| row.3 == -1.0;
        rows.retain(|row| is_observed(row) || row.0.is_finite());
        let observed: Vec<f64> = rows
            .iter()
            .filter(|row| is_observed(row) && row.0.is_finite())
            .map(|row| row.0)
            .collect();
        println!("\n -- AsymptoticLimits ( {} ) --", plan.rule_label);
        if observed.is_empty() {
            println!("{} toys evaluated.", batch.len());
        } else {
            println!(
                "{} toys; mean observed limit: {} < {:6.4}",
                batch.len(),
                model.poi,
                observed.iter().sum::<f64>() / observed.len() as f64
            );
        }
        output.write(&rows, None, batch)?;
        return output.save_snapshot(None);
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
        if let Some((k, _)) = o
            .set
            .iter()
            .find(|(k, _)| model.names[..model.n_lnn].contains(k))
        {
            return Err(format!(
                "AsymptoticLimits --run blind or --noFitAsimov with --setParameters {k}: not supported yet"
            ));
        }
    } else {
        // Check primary fit quality honestly (`EXT-15`) without ever touching observed data when blinded.
        let r_at_0 = [(model.poi.clone(), 0.0)];
        checked_fit("AsymptoticLimits", "B-only fit", model, &r_at_0, None)?;
    }
    if plan.observed {
        let mut data_check = model.clone();
        let bounds = &mut data_check.bounds[poi_idx];
        bounds.0 = data_fit_lower_end(o, bounds.0);
        check_profile_best_fit("AsymptoticLimits (data fit)", &data_check, None)?;
    }

    let is_standard_cls = o.qtilde && plan.rule == LimitRule::Cls && o.signal_for_expected == 0.0;
    let adjust = |limits: &mut Limits| {
        if is_standard_cls {
            adjust_binned_observed_range(model, o, plan.prefit, limits)
        } else {
            Ok(())
        }
    };
    run_asymptotic_generic(model, &plan, o, adjust, &output)?;
    let asimov = asimov_saved_toy(model, o);
    if !asimov.is_empty() {
        output.save_toys(&asimov)?;
    }
    if plan.observed {
        output.save_snapshot_of_fit(&[])
    } else {
        output.save_snapshot(None)
    }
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

/// The POI's range in the fits of the significance: from the null hypothesis up, or uncapped without an end at or
/// above it.
fn significance_range(o: &Options, (lo, hi): (f64, f64)) -> Result<(f64, f64), String> {
    let mu0 = o.signal_for_significance;
    if o.uncapped {
        let ends_the_search = lo >= mu0 || lo == 0.0;
        return Ok((
            if ends_the_search {
                f64::NEG_INFINITY
            } else {
                lo
            },
            hi,
        ));
    }
    if mu0 > hi {
        return Err(format!(
            "Significance: --rMax ({}) must be >= --signalForSignificance ({})",
            g(hi, 6),
            g(mu0, 6)
        ));
    }
    Ok((mu0, hi))
}

/// Binned `Significance` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N` toy loop).
pub(super) fn significance(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[ToyDataset]>,
) -> Result<(), String> {
    let mut m = model.clone();
    let poi_idx = m.primary_poi();
    if o.redefine_signal_pois.is_empty()
        && o.physics_model.is_none()
        && o.physics_model_file.is_none()
        && !o.snapshot_loaded
    {
        m.bounds[poi_idx].1 = m.r_max.unwrap_or(f64::INFINITY);
    }
    let fit_range = significance_range(o, m.bounds[poi_idx])?;
    let output = Output::new("Significance", Source::Binned(&m, card_path), o);

    if let Some(batch) = toy_batch {
        let opts = significance_options(o);
        let rows = batch
            .par_iter()
            .enumerate()
            .map(|(k, toy)| -> Result<LimitRow, String> {
                let s = significance_generic(&toy.to_model(&m), &opts, &crate::quiet)?;
                let stored = if o.pvalue { s.pvalue } else { s.significance };
                Ok((stored, 0.0, k as i32 + 1, -1.0))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mean = rows.iter().map(|r| r.0).sum::<f64>() / rows.len().max(1) as f64;
        println!("\n -- Significance -- ");
        let what = if o.pvalue {
            "p-value of background"
        } else {
            "Significance"
        };
        println!("{} toys; mean {what}: {}", rows.len(), g(mean, 6));
        output.write(&rows, None, batch)?;
        return output.save_snapshot(None);
    }

    // Verify primary free and null fits converged honestly (`EXT-15`).
    let mut m_check = m.clone();
    m_check.bounds[poi_idx] = fit_range;
    let mu0 = o.signal_for_significance;
    let hint = (mu0 != 0.0).then_some(mu0);
    let best_fit = check_profile_best_fit("Significance (free fit)", &m_check, hint)?;
    let null = [(m_check.poi.clone(), mu0)];
    let start = Some(best_fit.point.as_slice());
    checked_fit("Significance", "null fit", &m_check, &null, start)?;

    run_significance_generic(&m, o, &output)?;
    let asimov = asimov_saved_toy(&m, o);
    if !asimov.is_empty() {
        output.save_toys(&asimov)?;
    }
    output.save_snapshot_of_fit(&[])
}

/// Parametric & discrete-profiling `Significance` CLI entry point, dispatching cleanly through
/// [`run_significance_generic`] over [`ProfileableLikelihood`].
pub(super) fn wave3_significance(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    // Verify primary free and null fits converged honestly (`EXT-29`).
    let poi_idx = dm.base.primary_poi()?;
    let mut dm_check = dm.clone();
    dm_check.base.bounds[poi_idx] = significance_range(o, dm.base.bounds[poi_idx])?;
    let checks = WorkspaceFitter::new(&dm_check)?;
    let free = checks.checked_fit("Significance (free fit)", &[], None)?;
    let null = [(dm.base.names[poi_idx].clone(), o.signal_for_significance)];
    checks.checked_fit("Significance (null fit)", &null, Some(&free.fit.point))?;

    let output = Output::new("Significance", Source::Workspace(dm), o);
    let fitter = WorkspaceFitter::new(dm)?;
    if fitter.floating {
        run_significance_generic(dm, o, &output)
    } else {
        run_significance_generic(&fitter.locked, o, &output)
    }
}

/// Parametric & discrete-profiling `AsymptoticLimits` CLI entry point, dispatching cleanly through
/// [`run_asymptotic_generic`] over [`ProfileableLikelihood`].
pub(super) fn wave3_asymptotic_limits(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if wants_saved_grid(o) {
        return asymptotic_from_grid(o, None);
    }
    let plan = AsymptoticPlan::from_options(o)?;
    let poi_idx = dm.base.primary_poi()?;
    check_poi_range(o, dm.base.bounds[poi_idx])?;
    let fitter = WorkspaceFitter::new(dm)?;

    // Verify primary B-only and observed data fits converged honestly (`EXT-29`) without touching
    // observed data when strictly blinded.
    if !plan.prefit {
        let r_at_0 = [(dm.base.names[poi_idx].clone(), 0.0)];
        fitter.checked_fit("AsymptoticLimits (B-only fit)", &r_at_0, None)?;
    }
    if plan.observed {
        let mut dm_check = dm.clone();
        let bounds = &mut dm_check.base.bounds[poi_idx];
        bounds.0 = data_fit_lower_end(o, bounds.0);
        let checks = WorkspaceFitter::new(&dm_check)?;
        checks.checked_fit("AsymptoticLimits (data fit)", &[], None)?;
    }

    let output = Output::new("AsymptoticLimits", Source::Workspace(dm), o);
    if fitter.floating {
        run_asymptotic_generic(dm, &plan, o, |_| Ok(()), &output)
    } else {
        run_asymptotic_generic(&fitter.locked, &plan, o, |_| Ok(()), &output)
    }
}
