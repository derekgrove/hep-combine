//! Toy-based and Goodness-of-Fit CLI handlers: `HybridNew`, `FeldmanCousins`, `GenerateOnly`
//! (binned & parametric/discrete), and `GoodnessOfFit` (`saturated`, `KS`, `AD`).

use std::path::Path;

use hep_root::write::Column;
use rayon::prelude::*;

use crate::backend::{Backend, EnsembleMonitor};
use crate::discrete::DiscreteModel;
#[cfg(feature = "gpu")]
use crate::ensemble::{certify::Certificate, statistics::CONTESTED, Engine, Verdict};
use crate::fit::{fit, FitResult, Rng};
use crate::gof_extra::{self, GofAlgorithm, GofExtraOptions, Refit};
#[cfg(feature = "gpu")]
use crate::model::DataOverlay;
use crate::model::Model;
use crate::parametric;
use crate::pyfmt::g;
use crate::stats::{self, LimitRule, LimitsOptions};
use crate::toys::{
    self, FeldmanCousinsOptions, FeldmanCousinsRefineOptions, HybridNewGrid, HybridNewOptions,
    HybridRule, HypoTestPoint, TestStatKind, ToyDataset, ToyMode,
};
use crate::zscore::GofSummary;

use super::options::{parse_hybrid_rule, r_stranded, Options};
use super::root_out::{
    active_i_toy, add_branch, add_workspace_branches, grid_companion_path, limit_tree, mh,
    LimitRow, Output, Source,
};
use super::wave4::{wave3_generated_signal, without_covariance, WorkspaceFitter};
use super::{
    asimov_saved_toy, asimov_toy, check_cl, check_fit_quality, check_profile_best_fit, checked_fit,
    combine_warn_log, generated_signal, param_index, split_path_list, toy_mode, with_r_range,
};

/// Evaluate the minimum constraint NLL of the saturated model (where bin expectations match `n_obs`
/// exactly so the data Poisson term is constant, while all constraint terms — Poisson `gmN`/MC-stat,
/// Gaussian/asymmetric `param`, Barlow-Beeston-lite, and `constr` formula constraints — remain active).
fn saturated_constraints_nll(m: &Model, fixed: &[(String, f64)], best_point: &[f64]) -> f64 {
    let held = |k: usize| {
        let given = fixed.iter().find(|(name, _)| *name == m.names[k]);
        given
            .map(|(_, v)| *v)
            .or_else(|| m.constant.contains(&k).then(|| m.initial[k]))
    };
    let nearest =
        |k: usize| held(k).unwrap_or_else(|| m.gobs[k].clamp(m.bounds[k].0, m.bounds[k].1));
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
            let v_sat =
                held(k).unwrap_or_else(|| ex.saturated_param_for_gobs(m.gobs[k], m.bounds[k]));
            let (enll, _) = ex.nll_and_grad_with_gobs(v_sat, m.gobs[k]);
            if enll.is_finite() {
                constraints += enll;
            }
        }
        for j in 0..m.bins.len() {
            if m.bb[j] {
                let x_sat = m.bb_frozen[j].unwrap_or_else(|| {
                    let (lo, hi) = m.bb_effective_bounds(j);
                    m.bb_gobs[j].clamp(lo, hi)
                });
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
        if let Some(value) = held(k) {
            sat_guess[k] = value;
            continue;
        }
        sat_guess[k] = if has_individual_constraint(k) {
            nearest(k)
        } else {
            best_point[k].clamp(m.bounds[k].0, m.bounds[k].1)
        };
        if !in_formula[k] {
            sat_fixed.push((m.names[k].clone(), sat_guess[k]));
        }
    }

    let mut lowest = m_sat.nll(best_point);
    let mut lower = |nll: f64| {
        if nll.is_finite() && (!lowest.is_finite() || nll < lowest) {
            lowest = nll;
        }
    };
    lower(m_sat.nll(&sat_guess));
    for start in [best_point, &sat_guess] {
        if let Ok(res) = fit(&m_sat, &sat_fixed, Some(start), &crate::quiet) {
            lower(res.nll);
        }
    }
    lowest
}

/// The saturated test statistic of a dataset together with the underlying fit result.
fn saturated_with_fit(
    m: &Model,
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<(f64, FitResult), String> {
    let f = fit(m, fixed, None, log)?;
    Ok((above_saturated(m, fixed, f.nll, &f.point), f))
}

/// Twice the NLL `nll` of the best fit at `point`, above that of the saturated model.
fn above_saturated(m: &Model, fixed: &[(String, f64)], nll: f64, point: &[f64]) -> f64 {
    let sat: f64 = m
        .n_obs
        .iter()
        .enumerate()
        .filter(|&(j, _)| !m.channel_mask[j])
        .map(|(_, &n)| if n > 0.0 { n - n * n.ln() } else { 0.0 })
        .sum();
    let constraints = saturated_constraints_nll(m, fixed, point);
    2.0 * (nll - sat - constraints)
}

/// The saturated test statistic of a dataset: twice the NLL of the best fit above that of the saturated model, whose
/// bins expect what they hold. Combine keeps the constraints in the saturated model and minimises it too
/// (`GoodnessOfFit::runSaturatedModel`): each constraint is there as near to its observable as its parameter can
/// come, which is at it unless the parameter is held (frozen, constant, the signal strength of
/// `--fixedSignalStrength`) or its range ends before it. What a held parameter's constraint adds, it adds to both.
fn saturated(m: &Model, fixed: &[(String, f64)]) -> Result<f64, String> {
    saturated_with_fit(m, fixed, &crate::quiet).map(|(t, _)| t)
}

/// What the toys of the saturated test are drawn from: the expected counts, the parameters and the bins' MC-statistics
/// pulls at a fit, the parameters that are held there, whose observables are not drawn, and the seed.
struct SaturatedToys<'a> {
    model: &'a Model,
    mu: Vec<f64>,
    point: Vec<f64>,
    bb_x: Vec<f64>,
    held: Vec<bool>,
    seed: u64,
}

impl<'a> SaturatedToys<'a> {
    fn new(model: &'a Model, point: Vec<f64>, (mu, bb_x): (Vec<f64>, Vec<f64>), seed: u64) -> Self {
        let held = (0..model.names.len())
            .map(|k| model.constant.contains(&k))
            .collect();
        Self {
            model,
            mu,
            point,
            bb_x,
            held,
            seed,
        }
    }

    /// Draw frequentist toy `i` (Poisson bin counts + bounded constraint global observables
    /// + Barlow-Beeston-lite pulls). Every toy has its own stream, so the result does not depend on threads.
    fn draw(&self, i: usize) -> Model {
        let Self {
            model, point, held, ..
        } = self;
        let mut rng = Rng::new((self.seed << 20) ^ (i as u64 + 1));
        let n: Vec<f64> = self.mu.iter().map(|&v| poisson(&mut rng, v)).collect();
        // an observable is drawn within its range, as RooFit draws it: again until it is inside
        let mut gobs = model.gobs.clone();
        let drawn = |k: usize| !held[k] && !model.is_constraint_ignored(k);
        for c in model.constraints.iter().filter(|c| drawn(c.index)) {
            let (lo, hi) = model.gobs_bounds[c.index];
            gobs[c.index] = within(lo, hi, false, || c.sample_gobs(point[c.index], &mut rng));
        }
        for &k in model.poisson.iter().filter(|&&k| drawn(k)) {
            let (lo, hi) = model.gobs_bounds[k];
            gobs[k] = within(lo, hi, true, || poisson(&mut rng, point[k]));
        }
        for ex in &model.exotic_constraints {
            let k = ex.param_idx();
            if drawn(k) {
                if let Some(value) = ex.sample_gobs(point[k], model.gobs_bounds[k], &mut rng) {
                    gobs[k] = value;
                }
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
                    within(lo, hi, false, || rng.normal(self.bb_x[j], 1.0))
                }
            })
            .collect();
        model.with_data(Some(n), Some(gobs), Some(bb))
    }
}

/// Every POI held for the fit the toys are drawn at: the primary one at `r`, another at `value_of` its index.
fn held_pois(model: &Model, r: f64, value_of: impl Fn(usize) -> f64) -> Vec<(String, f64)> {
    let primary_poi = model.primary_poi();
    model
        .pois
        .iter()
        .map(|&k| {
            let (lo, hi) = model.bounds[k];
            let value = if k == primary_poi {
                r
            } else {
                value_of(k).clamp(lo, hi)
            };
            (model.names[k].clone(), value)
        })
        .collect()
}

/// The saturated statistic of a toy, and whether its fit converged; `None` if the fit failed.
type SaturatedToy = Option<(f64, bool)>;

/// The saturated tests of many toys. (A build without GPU support only needs some of the fields.)
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
struct SaturatedEnsemble<'a> {
    model: &'a Model,
    /// The parameters that are held in the fits.
    fixed: &'a [(String, f64)],
    /// The statistic that the toys are compared with; `None` if somebody else will compare them. The CPU fits the toys
    /// that are close to it.
    observed: Option<f64>,
    backend: Backend,
    monitor: &'a EnsembleMonitor,
}

impl SaturatedEnsemble<'_> {
    fn on_cpu(&self, toy: &Model) -> SaturatedToy {
        let (t, best) = saturated_with_fit(toy, self.fixed, &crate::quiet).ok()?;
        Some((t, best.converged))
    }

    /// The statistics of the toys `toy(0)` to `toy(n_toys - 1)`. `point` is a point near all their best fits.
    fn statistics(
        &self,
        n_toys: usize,
        toy: impl Fn(usize) -> Model + Sync,
        point: impl FnOnce() -> Result<Vec<f64>, String>,
    ) -> Result<Vec<SaturatedToy>, String> {
        self.backend.check_available()?;
        if self.backend.is_cpu() {
            let toys = (0..n_toys).into_par_iter();
            return Ok(toys.map(|i| self.on_cpu(&toy(i))).collect());
        }
        #[cfg(feature = "gpu")]
        return self.on_device(n_toys, toy, &point()?);
        #[cfg(not(feature = "gpu"))]
        {
            let _ = point;
            Err(format!("this build has no backend '{}'", self.backend))
        }
    }

    #[cfg(feature = "gpu")]
    fn on_device(
        &self,
        n_toys: usize,
        toy: impl Fn(usize) -> Model + Sync,
        point: &[f64],
    ) -> Result<Vec<SaturatedToy>, String> {
        let engine = Engine::new(self.model, self.backend, self.monitor)?;
        let toys: Vec<DataOverlay> = (0..n_toys)
            .into_par_iter()
            .map(|i| toy(i).data_overlay())
            .collect();
        let toy_model = |i: usize| self.model.with_data_overlay(toys[i].clone());

        let values = engine.best_fits(
            self.fixed,
            Certificate::OF_THE_LIKELIHOOD,
            point,
            &toys,
            |i, best| {
                let t = above_saturated(&toy_model(i), self.fixed, best.nll, &best.point);
                match self.observed {
                    Some(observed) if (t - observed).abs() <= CONTESTED => Verdict::Contested,
                    _ => Verdict::Value(Some((t, true))),
                }
            },
            |i| Ok(self.on_cpu(&toy_model(i))),
        )?;
        values.into_iter().collect()
    }
}

/// Run the saturated Goodness-of-Fit test (observed + `toys` frequentist toys) and return a [`GofSummary`].
pub fn saturated_gof(
    model: &Model,
    toys: usize,
    seed: u64,
    mass: f64,
) -> Result<GofSummary, String> {
    let monitor = EnsembleMonitor::default();
    saturated_gof_with_backend(model, toys, seed, mass, Backend::Cpu, &monitor)
}

/// [`saturated_gof`] with the fits of the toys on `backend`; `monitor` collects what a device did with them.
pub fn saturated_gof_with_backend(
    model: &Model,
    toys: usize,
    seed: u64,
    mass: f64,
    backend: Backend,
    monitor: &EnsembleMonitor,
) -> Result<GofSummary, String> {
    backend.check_available()?;
    let obs = saturated(model, &[])?;
    let mut values = Vec::new();
    if toys > 0 {
        // Fix ALL POIs (primary at 0.0 clamped to bounds, remaining POIs at their default/initial values, `STAT-06.2c`).
        let (lo, hi) = model.bounds[model.primary_poi()];
        let base_fixed = held_pois(model, 0.0_f64.clamp(lo, hi), |k| model.initial[k]);
        let base = fit(model, &base_fixed, None, &crate::quiet)?;
        let expected = model.expected(&base.point);
        let drawn = SaturatedToys::new(model, base.point, expected, seed);
        let ensemble = SaturatedEnsemble {
            model,
            fixed: &[],
            observed: Some(obs),
            backend,
            monitor,
        };
        let toys = ensemble.statistics(toys, |i| drawn.draw(i), || Ok(drawn.point.clone()))?;
        values = toys.into_iter().flatten().map(|(t, _)| t).collect();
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
pub fn parse_gof_extra_algo(raw: &str) -> Result<GofAlgorithm, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "kolmogorovsmirnov" => Ok(GofAlgorithm::KolmogorovSmirnov),
        "andersondarling" => Ok(GofAlgorithm::AndersonDarling),
        other => GofAlgorithm::parse(other),
    }
}

/// Whether `raw` is a supported `GoodnessOfFit` algorithm name (`saturated`, `KS`, or `AD`).
pub(super) fn is_valid_gof_algo(raw: &str) -> bool {
    raw.eq_ignore_ascii_case("saturated") || parse_gof_extra_algo(raw).is_ok()
}

fn mean(rows: &[LimitRow]) -> f64 {
    rows.iter().map(|row| row.0).sum::<f64>() / rows.len().max(1) as f64
}

/// Binned `GoodnessOfFit` (`saturated`, `KS`, `AD`) CLI entry point (including `--toysFile -t N`
/// replay where the card's observed data is preserved and every toy in the file is evaluated,
/// `REV-06`).
pub(super) fn goodness_of_fit(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[ToyDataset]>,
) -> Result<(), String> {
    let algorithm = if o.algo.eq_ignore_ascii_case("saturated") {
        None
    } else {
        Some(parse_gof_extra_algo(&o.algo)?)
    };
    if o.toys < 0 {
        return Err(format!(
            "GoodnessOfFit with -t {}: not supported (the toys of the test are -t N, N above 0)",
            o.toys
        ));
    }
    let fixed: Vec<(String, f64)> = o
        .fixed_signal
        .map(|r| (model.poi.clone(), r))
        .into_iter()
        .collect();
    if fixed.is_empty() {
        r_stranded(model, o)?;
    }
    // r stays in its range in the fits of the test too
    let model = &with_r_range(model);
    let output = Output::new("GoodnessOfFit", Source::Binned(model, card_path), o);
    match algorithm {
        Some(algorithm) => distance_test(algorithm, model, o, &fixed, toy_batch, &output),
        None => saturated_test(model, o, &fixed, toy_batch, &output),
    }
}

/// The result of a KS or AD test: the observed statistic, the toys' rows, how many of how many toys were dropped, and
/// the p-value.
struct DistanceTest {
    observed: gof_extra::GofChannelBreakdown,
    toy_rows: Vec<LimitRow>,
    n_dropped: usize,
    n_toys: usize,
    p_value: Option<f64>,
}

/// Evaluate the KS or AD statistic of the card's data, whose fit is at `best_point`, and of every toy of a file
/// (`REV-06`).
fn replay_distance_test(
    algorithm: GofAlgorithm,
    model: &Model,
    o: &Options,
    fixed: &[(String, f64)],
    best_point: &[f64],
    batch: &[ToyDataset],
) -> Result<DistanceTest, String> {
    let observed = gof_extra::evaluate_gof_statistic(model, algorithm, best_point)?;
    let refit = Refit {
        model,
        algorithm,
        fixed,
        start: best_point,
    };
    let toys = refit.statistics_of(batch, &observed, o.backend, &o.monitor)?;
    let toy_rows: Vec<LimitRow> = (toys.into_iter().enumerate())
        .filter_map(|(k, toy)| Some((toy?.combined, 0.0, k as i32 + 1, -1.0)))
        .collect();
    let as_far = |t: f64| {
        if observed.combined.is_infinite() {
            t == f64::INFINITY
        } else {
            t >= observed.combined - 1e-15
        }
    };
    let n_as_far = toy_rows.iter().filter(|row| as_far(row.0)).count() as f64;
    let defined = !toy_rows.is_empty() && !observed.combined.is_nan();
    Ok(DistanceTest {
        p_value: defined.then(|| n_as_far / toy_rows.len() as f64),
        observed,
        n_dropped: batch.len() - toy_rows.len(),
        n_toys: batch.len(),
        toy_rows,
    })
}

/// The Kolmogorov-Smirnov and Anderson-Darling tests.
fn distance_test(
    algorithm: GofAlgorithm,
    model: &Model,
    o: &Options,
    fixed: &[(String, f64)],
    toy_batch: Option<&[ToyDataset]>,
    output: &Output,
) -> Result<(), String> {
    let name = algorithm.as_str();
    // Verify observed-data fit quality honestly (`EXT-29`).
    let obs_fit = checked_fit("GoodnessOfFit", name, model, fixed, None)?;
    let test = if let Some(batch) = toy_batch {
        replay_distance_test(algorithm, model, o, fixed, &obs_fit.point, batch)?
    } else {
        let opts = GofExtraOptions {
            n_toys: o.toys as usize,
            seed: o.seed as u64,
            toy_mode: toy_mode(o, ToyMode::PriorPredictive),
            fixed_r: o.fixed_signal,
            fit_toys: true,
            mass: mh(o),
            backend: o.backend,
            monitor: o.monitor.clone(),
        };
        // Honor `--expectSignal` for KS / AD toys (`TOY-05`), clamping to POI bounds consistently.
        let expect_signal = o.expect_signal.map(|_| generated_signal(model, o));
        let res = gof_extra::run_gof_extra_with_expect_signal(
            model,
            algorithm,
            &opts,
            expect_signal,
            &combine_warn_log,
        )?;
        let toys = (1..).zip(&res.toy_values);
        DistanceTest {
            toy_rows: toys.map(|(k, &t)| (t, 0.0, k, -1.0)).collect(),
            observed: res.observed,
            n_dropped: res.n_dropped,
            n_toys: res.n_toys_requested,
            p_value: res.p_value,
        }
    };
    if test.n_dropped > 0 {
        eprintln!(
            "combine: warning (GoodnessOfFit {name}): {} of {} toy fit(s) failed and were dropped",
            test.n_dropped, test.n_toys
        );
    }
    println!("\n --- GoodnessOfFit ({name}) --- ");
    println!("Best fit test statistic: {}", g(test.observed.combined, 6));
    for ch in &test.observed.channels {
        if ch.empty {
            println!("  channel {:20}: empty (0 events)", ch.channel);
        } else {
            println!(
                "  channel {:20}: {name} = {} (n_obs = {}, n_exp = {})",
                ch.channel,
                g(ch.statistic, 6),
                g(ch.n_obs_total, 6),
                g(ch.n_exp_total, 6)
            );
        }
    }
    let rows = if o.toys == 0 {
        vec![(test.observed.combined, 0.0, 0, -1.0)]
    } else {
        let p_value = test.p_value.map(|p| format!(" (p-value = {})", g(p, 5)));
        println!(
            "{} toys; mean test statistic {}{}",
            test.toy_rows.len(),
            g(mean(&test.toy_rows), 6),
            p_value.unwrap_or_default()
        );
        test.toy_rows
    };
    let mut tree = limit_tree(&rows, o);
    output.add_run_branches(&mut tree, Some(&obs_fit))?;
    // Per-channel KS/AD branches on observed runs (`EXT-43.1`, matching Combine `GoodnessOfFit.cc:117`).
    if o.toys == 0 {
        for ch in &test.observed.channels {
            let column = Column::F32(vec![ch.statistic as f32]);
            add_branch(&mut tree, &ch.channel, column);
        }
    }
    output.write_tree(tree, &[])?;
    output.save_snapshot(Some(&obs_fit))
}

/// Say how the saturated tests of `toys` went, and return the toys' rows.
fn report_saturated_toys(toys: Vec<SaturatedToy>) -> Vec<LimitRow> {
    let n_toys = toys.len();
    // a toy's row where it has a finite statistic, and whether its fit converged
    let outcomes: Vec<(Option<LimitRow>, bool)> = (toys.into_iter().enumerate())
        .map(|(i, toy)| match toy {
            Some((t, converged)) if t.is_finite() => {
                (Some((t, 0.0, i as i32 + 1, -1.0)), converged)
            }
            _ => (None, false),
        })
        .collect();
    let n_unconverged = outcomes
        .iter()
        .filter(|(row, converged)| row.is_some() && !converged)
        .count();
    let rows: Vec<LimitRow> = outcomes.into_iter().filter_map(|(row, _)| row).collect();
    let n_dropped = n_toys - rows.len();
    if n_dropped > 0 || n_unconverged > 0 {
        eprintln!(
            "combine: warning (GoodnessOfFit saturated): {} of {n_toys} toy fit(s) failed ({n_dropped} dropped, {n_unconverged} did not converge)",
            n_dropped + n_unconverged
        );
    }
    println!("\n --- GoodnessOfFit --- ");
    println!(
        "{} toys; mean test statistic {}",
        rows.len(),
        g(mean(&rows), 6)
    );
    rows
}

/// The test against the saturated model.
fn saturated_test(
    model: &Model,
    o: &Options,
    fixed: &[(String, f64)],
    toy_batch: Option<&[ToyDataset]>,
    output: &Output,
) -> Result<(), String> {
    if o.toys == 0 {
        let (t, f) = saturated_with_fit(model, fixed, &combine_warn_log)?;
        check_fit_quality("GoodnessOfFit", &f, Some(model))?;
        println!("\n --- GoodnessOfFit --- ");
        println!("Best fit test statistic: {}", g(t, 6));
        output.write(&[(t, 0.0, 0, -1.0)], None, &[])?;
        return output.save_snapshot(Some(&f));
    }
    let ensemble = SaturatedEnsemble {
        model,
        fixed,
        observed: None,
        backend: o.backend,
        monitor: &o.monitor,
    };
    let toys = if let Some(batch) = toy_batch {
        let of_data = || Ok(fit(model, fixed, None, &crate::quiet)?.point);
        ensemble.statistics(batch.len(), |i| batch[i].to_model(model), of_data)?
    } else {
        if !o.toys_frequentist {
            return Err("GoodnessOfFit toys: use --toysFrequentist, as Combine's documentation requires for the saturated test".into());
        }
        let drawn = saturated_toys(model, o)?;
        let generated_from = || Ok(drawn.point.clone());
        ensemble.statistics(o.toys as usize, |i| drawn.draw(i), generated_from)?
    };
    let rows = report_saturated_toys(toys);
    output.write(&rows, None, &[])?;
    output.save_snapshot_of_fit(fixed)
}

/// Combine's frequentist toys: the nuisances are fitted to the data with all POIs held at their
/// expected/default values (primary POI at `--expectSignal` / `--setParameters` / 0, other POIs at
/// `--setParameters` / `--expectSignal` / default `initial`, `STAT-06.2c`), a toy's counts are drawn
/// at that point and its global observables around the nuisances' values there. --fixedSignalStrength
/// is for the fits of the test statistic alone. A parameter the command line or the card holds is no
/// nuisance of Combine's then, and its observable is not drawn.
fn saturated_toys<'a>(model: &'a Model, o: &Options) -> Result<SaturatedToys<'a>, String> {
    let value_set = |name: &str| {
        let set = o.set.iter().rev().find(|set| set.selector == name);
        set.map(|set| set.value)
    };
    if o.expect_signal.is_none() && value_set(&model.poi).is_none() {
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
    let base_fixed = held_pois(model, generated_signal(model, o), |k| {
        value_set(&model.names[k])
            .or(o.expect_signal)
            .unwrap_or(model.initial[k])
    });
    let (point, expected) = if o.bypass_frequentist_fit {
        let mut at = model.initial.clone();
        for (name, val) in &base_fixed {
            at[param_index(model, name)?] = *val;
        }
        let mu = model.bin_yields(&at, true);
        (at, (mu, model.bb_gobs.clone()))
    } else {
        let base = fit(model, &base_fixed, None, &combine_warn_log)?;
        check_fit_quality("GoodnessOfFit (base fit)", &base, Some(model))?;
        let expected = model.expected(&base.point);
        (base.point, expected)
    };
    Ok(SaturatedToys::new(model, point, expected, o.seed as u64))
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
/// ROOT files (`toys/HypoTestResult_*` / `HypoTestInverterResult`) via `--readHybridResults` / `--grid`,
/// with the model of a datacard or without one.
pub(super) fn hybrid_new_from_grid(
    o: &Options,
    card: Option<(&Model, &str)>,
) -> Result<(), String> {
    let rule = if o.rule.is_empty() && o.lhc_mode == "LHC-feldman-cousins" {
        HybridRule::Pmu
    } else {
        parse_hybrid_rule(&o.rule)?
    };
    check_cl(o, "a limit has")?;
    let paths = split_path_list(&o.grid_files);
    if paths.is_empty() {
        return Err(
            "HybridNew --readHybridResults requires --grid <file.grid.json|file.root>".into(),
        );
    }
    let poi = card.map(|(model, _)| model.poi.as_str());
    let mut grids = Vec::with_capacity(paths.len());
    for raw in &paths {
        let path = Path::new(raw);
        let companion = grid_companion_path(path);
        grids.push(if !raw.ends_with(".root") {
            toys::load_grid(path)?
        } else if companion.is_file() {
            toys::load_grid(&companion)?
        } else {
            toys::load_grid_from_root(path, poi)?
        });
    }
    let merged = toys::merge_grids(&grids);
    let (lim, lim_err) = toys::limit_from_grid(&merged, o.cl, rule, o.expected_from_grid)?;
    let what = match o.expected_from_grid {
        Some(q) => format!("Expected {:4.1}%", q * 100.0),
        None => "Limit".to_string(),
    };
    println!("\n -- Hybrid New -- ");
    println!(
        "{what}: {} < {} +/- {} @ {}% CL",
        poi.unwrap_or("r"),
        g(lim, 6),
        g(lim_err, 5),
        g(100.0 * o.cl, 6)
    );
    let source = match card {
        Some((model, card_path)) => Source::Binned(model, card_path),
        None => Source::Grid,
    };
    let output = Output::new("HybridNew", source, o);
    let quantile = o.expected_from_grid.map_or(-1.0, |q| q as f32);
    output.write(&[(lim, lim_err, 0, quantile)], None, &[])?;
    if o.save_hybrid_result {
        toys::save_grid(&merged, &grid_companion_path(&output.path))?;
    }
    if let Some(path) = &o.save_grid {
        toys::save_grid(&merged, Path::new(path))?;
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

/// A tested signal strength: the expected metric there and its uncertainty.
#[derive(Clone, Copy)]
struct Tested {
    r: f64,
    value: f64,
    err: f64,
}

/// Interpolate where the metric crosses `alpha` between two tested signal strengths.
fn hybrid_interp_crossing(at0: Tested, at1: Tested, alpha: f64) -> (f64, f64) {
    let (r0, v0, e0) = (at0.r, at0.value, at0.err);
    let (r1, v1, e1) = (at1.r, at1.value, at1.err);
    let dr = (r1 - r0).abs();
    if (v0 - alpha).abs() <= 1e-12 {
        return (r0, 0.5 * dr);
    }
    if (v1 - alpha).abs() <= 1e-12 {
        return (r1, 0.5 * dr);
    }
    let has_errors = e0 > 0.0 || e1 > 0.0;
    // the crossing as a fraction of the way from r0 to r1, and the uncertainty the metric's errors give it
    let (frac, propagated) = if v0 > 0.0 && v1 > 0.0 && v0 > v1 {
        let log0 = v0.ln();
        let log1 = v1.ln();
        let log_t = alpha.ln();
        let dlog = log1 - log0;
        let t0 = ((log_t - log1) * (e0 / v0)).abs();
        let t1 = ((log_t - log0) * (e1 / v1)).abs();
        let err = has_errors.then(|| t0.hypot(t1) * dr / (dlog * dlog));
        (((log_t - log0) / dlog).clamp(0.0, 1.0), err)
    } else {
        let dv = v1 - v0;
        if dv.abs() > 1e-15 {
            let frac = ((alpha - v0) / dv).clamp(0.0, 1.0);
            let err = has_errors.then(|| ((1.0 - frac) * e0).hypot(frac * e1) * dr / dv.abs());
            (frac, err)
        } else {
            (0.5, None)
        }
    };
    let err = propagated.map_or(0.5 * dr, |err| err.max(0.1 * dr));
    (r0 + (r1 - r0) * frac, err)
}

/// Take what a point says of the observed data out of it, so that not even a saved grid can leak `q_obs`.
fn blind(pt: &mut HypoTestPoint) {
    pt.q_obs = 0.0;
    pt.clsb = 0.0;
    pt.clsb_err = 0.0;
    pt.clb = 0.0;
    pt.clb_err = 0.0;
    pt.cls = 0.0;
    pt.cls_err = 0.0;
}

/// The model blinded points are evaluated on. Unless the toys are frequentist, and need the data, it has the counts of
/// the pre-fit B-only Asimov dataset, so real observed counts are never even touched.
fn blinded_model(model: &Model, toy_mode: ToyMode) -> Model {
    if toy_mode == ToyMode::Frequentist {
        return model.clone();
    }
    let b_asimov = model.bin_yields(&model.nominal(0.0), true);
    model.with_data(Some(b_asimov), None, None)
}

/// Where the asymptotic expected limits, at the quantiles of `stats::QUANTILES`, put the limit of quantile `q`.
fn interpolate_expected(limits: &[f64; 5], q: f64) -> f64 {
    let quantile = |k: usize| stats::QUANTILES[k].1;
    if q <= quantile(0) {
        return limits[0];
    }
    if q >= quantile(4) {
        return limits[4];
    }
    let below = (0..4).find(|&k| q >= quantile(k) && q <= quantile(k + 1));
    below.map_or(limits[2], |k| {
        let frac = (q - quantile(k)) / (quantile(k + 1) - quantile(k));
        limits[k] + frac * (limits[k + 1] - limits[k])
    })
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

    let eval_model = blinded_model(model, opts.toy_mode);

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
        asym.as_ref()
            .filter(|a| a.expected.iter().all(|v| v.is_finite() && *v > 0.0))
            .map_or(1.0, |a| interpolate_expected(&a.expected, q))
            .clamp(opts.r_min + eps_r, opts.r_max)
    };

    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
    let test_blind_at = |r: f64, q: f64, grid: &mut HybridNewGrid| -> Result<Tested, String> {
        let tol = 1e-9 * r.abs().max(1.0);
        let known = grid.points.iter().find(|p| (p.r - r).abs() <= tol);
        let (value, err) = if let Some(pt) = known {
            pt.expected_metric(q, opts.rule, tail)?
        } else {
            let mut pt = toys::eval_hypo_test(&eval_model, r, &eval_opts)?;
            blind(&mut pt);
            grid.insert(pt.clone());
            pt.expected_metric(q, opts.rule, tail)?
        };
        Ok(Tested { r, value, err })
    };

    let mut expected = Vec::with_capacity(quantiles.len());
    let mut total_iters = 0usize;
    let mut all_converged = true;

    for &q in quantiles {
        let r_hint = hint_for_quantile(q);
        // Anchor at `r_min` (or analytic CLs(0) = 1).
        let mut lo = if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
            Tested {
                r: 0.0,
                value: 1.0,
                err: 0.0,
            }
        } else {
            test_blind_at(opts.r_min, q, &mut grid)?
        };
        if lo.value < alpha {
            return Err(format!(
                "HybridNew expected ({:.1}%): {} = {} at r_min = {} is already below target {}",
                q * 100.0,
                opts.rule.as_str(),
                g(lo.value, 4),
                g(opts.r_min, 5),
                g(alpha, 4)
            ));
        }

        // Reuse any existing grid points to form the tightest starting bracket around `alpha`.
        let mut above: Option<Tested> = None;
        for pt in &grid.points {
            let (value, err) = pt.expected_metric(q, opts.rule, tail)?;
            let tested = Tested {
                r: pt.r,
                value,
                err,
            };
            if value > alpha {
                if tested.r > lo.r {
                    lo = tested;
                }
            } else if above.is_none_or(|hi| tested.r < hi.r) {
                above = Some(tested);
            }
        }

        if above.is_none_or(|hi| hi.r <= lo.r) {
            let hint = test_blind_at(r_hint, q, &mut grid)?;
            if hint.value > alpha {
                if hint.r > lo.r {
                    lo = hint;
                }
                let mut r_try = (lo.r * 1.5).max(lo.r + 0.1).min(opts.r_max);
                for _ in 0..20 {
                    if r_try <= lo.r {
                        break;
                    }
                    let tested = test_blind_at(r_try, q, &mut grid)?;
                    if tested.value <= alpha {
                        above = Some(tested);
                        break;
                    }
                    lo = tested;
                    if (r_try - opts.r_max).abs() <= 1e-12 * opts.r_max.abs().max(1.0) {
                        break;
                    }
                    r_try = (r_try * 2.0).min(opts.r_max);
                }
            } else {
                above = Some(hint);
            }
        }

        let Some(mut hi) = above else {
            return Err(format!(
                "HybridNew expected ({:.1}%): could not bracket upper limit below r_max = {} ({} = {})",
                q * 100.0,
                g(opts.r_max, 5),
                opts.rule.as_str(),
                g(lo.value, 4)
            ));
        };

        // Tighten the lower end if it is still far below the upper one.
        if lo.r == opts.r_min && hi.r > lo.r + eps_r {
            let mut r_try = 0.5 * (lo.r + hi.r);
            for _ in 0..12 {
                if r_try <= lo.r + 1e-12 * hi.r.abs().max(1.0) {
                    break;
                }
                let tested = test_blind_at(r_try, q, &mut grid)?;
                if tested.value > alpha {
                    lo = tested;
                    break;
                }
                hi = tested;
                r_try = 0.5 * (lo.r + hi.r);
            }
        }

        // Safeguarded log-secant / bisection refinement directly on `expected_metric(q)`.
        let mut q_conv = false;
        let mut last_err = lo.err.max(hi.err);
        for _ in 1..=opts.max_iters {
            let (r_est, _) = hybrid_interp_crossing(lo, hi, alpha);
            let half_bracket = 0.5 * (hi.r - lo.r);
            let dr_req = toys::limit_accuracy(r_est, opts.r_abs_acc, opts.r_rel_acc)?;
            if toys::is_converged(r_est, half_bracket, last_err, opts)?
                || half_bracket <= 0.25 * dr_req
            {
                q_conv = half_bracket <= dr_req;
                break;
            }
            total_iters += 1;
            let r_mid = if lo.value > 0.0 && hi.value > 0.0 && lo.value > hi.value {
                let log_lo = lo.value.ln();
                let log_hi = hi.value.ln();
                let frac = ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85);
                lo.r + (hi.r - lo.r) * frac
            } else {
                0.5 * (lo.r + hi.r)
            };
            let mid = test_blind_at(r_mid, q, &mut grid)?;
            last_err = mid.err;
            if mid.value > alpha {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        all_converged &= q_conv;

        let from_grid = toys::limit_from_grid(&grid, opts.cl, opts.rule, Some(q));
        let (lim, lim_err) = from_grid.unwrap_or_else(|_| {
            let (r_est, err) = hybrid_interp_crossing(lo, hi, alpha);
            (r_est, err.max(1e-12))
        });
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

/// `-t N` (N > 0) means N toy datasets in Combine, NOT toys per point (`CLI-05`): require `-T/--toysH`
/// explicitly whenever `-t N` is passed without `--toysFile`.
fn check_toy_counts(method: &str, o: &Options) -> Result<(), String> {
    if o.toys > 0 && o.toys_file.is_none() && o.toys_h.is_none() {
        return Err(format!(
            "{method} with -t {} (toy datasets) without -T/--toysH: pass -T/--toysH <M> to set toys per point (or omit -t for observed data)",
            o.toys
        ));
    }
    if o.toys < -1 {
        return Err(format!("{method} with -t {}: not supported yet", o.toys));
    }
    Ok(())
}

/// The options of a `HybridNew` run on `m`, and whether it computes a significance.
fn hybrid_options(m: &Model, o: &Options) -> Result<(HybridNewOptions, bool), String> {
    // Combine v10.3.1 defaults (`CLI-01`, `TOY-07`):
    // - omitted `--LHCmode`: `(TestStatKind::Lep, ToyMode::PriorPredictive, HybridRule::Cls)`
    // - `LHC-limits`: `HybridNewOptions::lhc_limits()`
    // - `LHC-significance`: `HybridNewOptions::lhc_significance()`
    // - `LHC-feldman-cousins`: `HybridNewOptions::lhc_feldman_cousins()` (`Profile` + `Frequentist` + `Pmu`)
    let feldman_cousins = o.lhc_mode == "LHC-feldman-cousins";
    let preset = match o.lhc_mode.as_str() {
        "" => HybridNewOptions {
            test_stat: TestStatKind::Lep,
            toy_mode: ToyMode::PriorPredictive,
            rule: HybridRule::Cls,
            ..HybridNewOptions::default()
        },
        "LHC-limits" => HybridNewOptions::lhc_limits(),
        "LHC-significance" => HybridNewOptions::lhc_significance(),
        "LHC-feldman-cousins" => HybridNewOptions::lhc_feldman_cousins(),
        other => {
            return Err(format!(
                "HybridNew --LHCmode {other}: expected LHC-limits, LHC-significance, or LHC-feldman-cousins"
            ));
        }
    };
    let rule = if o.rule.is_empty() {
        preset.rule
    } else {
        parse_hybrid_rule(&o.rule)?
    };
    if feldman_cousins && rule != HybridRule::Pmu {
        return Err(
            "HybridNew --LHCmode LHC-feldman-cousins uses pure frequentist Pmu (CLs+b) rule; incompatible with --rule CLs"
                .into(),
        );
    }
    if feldman_cousins && o.single_point.is_none() {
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
    let significance = o.lhc_mode == "LHC-significance"
        || (o.significance_flag && !feldman_cousins)
        || (test_stat == TestStatKind::Mlz && o.single_point.is_none());

    let (r_min, r_max) = m.bounds[m.primary_poi()];
    let r_min = if r_min.is_finite() { r_min } else { 0.0 };
    let r_max = if r_max.is_finite() { r_max } else { 20.0 };
    if r_min > r_max {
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
    match o.single_point {
        None if !significance && test_stat == TestStatKind::Lhc && r_max <= 0.0 => {
            return Err(format!(
                "HybridNew: --rMax ({}) must be > 0 for upper-limit search with testStat LHC",
                g(r_max, 6)
            ));
        }
        Some(r_pt) if test_stat == TestStatKind::Lhc && r_pt < 0.0 => {
            return Err(format!(
                "HybridNew: --singlePoint {} must be >= 0 for testStat LHC",
                g(r_pt, 6)
            ));
        }
        Some(r_pt)
            if (o.r_min.is_some() || o.r_max.is_some()) && (r_pt < r_min || r_pt > r_max) =>
        {
            return Err(format!(
                "HybridNew: --singlePoint {} lies outside POI range [{}, {}]",
                g(r_pt, 6),
                g(r_min, 6),
                g(r_max, 6)
            ));
        }
        _ => {}
    }
    let opts = HybridNewOptions {
        test_stat,
        toy_mode: resolve_hybrid_toy_mode(o, preset.toy_mode),
        rule,
        cl: o.cl,
        toys_per_point: o.toys_h.unwrap_or(500),
        seed: o.seed as u64,
        r_abs_acc: o.r_abs_acc.unwrap_or(0.0),
        r_rel_acc: o.r_rel_acc.unwrap_or(0.05),
        cls_acc: o.cls_acc,
        full_b_toys: o.full_b_toys,
        expected_quantiles: o.expected_from_grid.into_iter().collect(),
        r_min,
        r_max,
        fit_nuisances: o.fit_nuisances.unwrap_or(true),
        backend: o.backend,
        monitor: o.monitor.clone(),
        ..HybridNewOptions::default()
    };
    Ok((opts, significance))
}

/// The significance, or with `--pvalue` the p-value, and its uncertainty, as the `limit` tree stores them. Without a
/// surviving toy it is a one-sided bound, which has no uncertainty (`TOY-09`).
fn stored_significance(sig: &toys::HybridSignificanceResult, pvalue: bool) -> (f64, f64) {
    match (pvalue, sig.is_lower_bound) {
        (true, true) => (sig.p_upper, 0.0),
        (true, false) => (sig.p_value, sig.p_value_err),
        (false, true) => (sig.z_lower, 0.0),
        (false, false) => (sig.significance, sig.significance_err),
    }
}

/// Binned `HybridNew` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N -T M` toy loop).
pub(super) fn hybrid_new(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[ToyDataset]>,
) -> Result<(), String> {
    if o.read_hybrid_results || !o.grid_files.is_empty() {
        return hybrid_new_from_grid(o, Some((model, card_path)));
    }
    check_toy_counts("HybridNew", o)?;
    check_cl(o, "a limit has")?;
    let m = with_r_range(model);
    let (opts, significance) = hybrid_options(&m, o)?;

    // Verify primary data fit convergence honestly (`EXT-29`) without touching observed data when
    // strictly blinded (`--expectedFromGrid` with non-frequentist toys).
    if o.expected_from_grid.is_none() {
        let mut m_check = m.clone();
        let lower_end = &mut m_check.bounds[m.primary_poi()].0;
        if opts.test_stat == TestStatKind::Lhc && *lower_end < 0.0 {
            *lower_end = 0.0;
        }
        check_profile_best_fit("HybridNew", &m_check, o.single_point)?;
    } else if opts.toy_mode == ToyMode::Frequentist {
        let r_at_0 = [(m.poi.clone(), 0.0)];
        checked_fit("HybridNew", "B-only fit", &m, &r_at_0, None)?;
    }

    let output = Output::new("HybridNew", Source::Binned(&m, card_path), o);
    let asimov_toys = asimov_saved_toy(&m, o);
    if let Some(batch) = toy_batch {
        return hybrid_new_toys(&m, o, &opts, significance, batch, &output);
    }

    let i_toy = active_i_toy(o);
    if significance {
        let row = hybrid_significance(&m, o, &opts, i_toy)?;
        output.write(&[row], None, &asimov_toys)?;
        return output.save_snapshot_of_fit(&[]);
    }
    let (rows, grid) = match (o.single_point, o.expected_from_grid) {
        (Some(r_pt), Some(q)) => hybrid_expected_point(&m, o, &opts, r_pt, q, i_toy)?,
        (Some(r_pt), None) => hybrid_point(&m, o, &opts, r_pt, i_toy)?,
        // strictly blinded (`REV-UX-04`)
        (None, Some(q)) => hybrid_expected_limit(&m, o, &opts, q, i_toy)?,
        (None, None) => hybrid_limit(&m, o, &opts, i_toy)?,
    };
    output.write(&rows, None, &asimov_toys)?;
    output.save_grid(&grid)?;
    if o.expected_from_grid.is_some() {
        output.save_snapshot(None)
    } else {
        output.save_snapshot_of_fit(&[])
    }
}

/// Outer loop of `HybridNew` over toy datasets (`-t N -T M` or `--toysFile -t N`, `CLI-14`).
fn hybrid_new_toys(
    m: &Model,
    o: &Options,
    opts: &HybridNewOptions,
    significance: bool,
    batch: &[ToyDataset],
    output: &Output,
) -> Result<(), String> {
    let (rows, grid) = run_with_fork(o.fork, || {
        let mut rows: Vec<LimitRow> = Vec::with_capacity(batch.len());
        let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
        for (toy, i_toy) in batch.iter().zip(1..) {
            let toy_m = toy.to_model(m);
            let mut toy_opts = opts.clone();
            toy_opts.seed =
                toys::derive_toy_seed(o.seed as u64, 0x4859_4252_4944_0001, i_toy as usize);
            let tested = if significance {
                let sig = toys::hybrid_new_significance(&toy_m, &toy_opts)?;
                let (value, err) = stored_significance(&sig, o.pvalue);
                rows.push((value, err, i_toy, -1.0));
                Vec::new()
            } else if let Some(r_pt) = o.single_point {
                let pt = toys::eval_hypo_test_with_clb_refinement(&toy_m, r_pt, &toy_opts)?;
                let (value, err) = pt.metric(opts.rule);
                rows.push((value, err, i_toy, -1.0));
                vec![pt]
            } else if let Some(q) = o.expected_from_grid {
                let res = hybrid_new_expected_search(&toy_m, &toy_opts, &[q], &crate::quiet)?;
                for (q, value, err) in res.expected {
                    rows.push((value, err, i_toy, q as f32));
                }
                res.grid.points
            } else {
                let res = toys::hybrid_new_limit(&toy_m, &toy_opts, &crate::quiet)?;
                if !res.converged || !res.observed.is_finite() {
                    return Err(format!(
                        "HybridNew toy #{i_toy} limit search did not converge ({}, last estimate {} +/- {})",
                        res.stop_reason.as_str(),
                        g(res.observed, 6),
                        g(res.observed_err, 5)
                    ));
                }
                rows.push((res.observed, res.observed_err, i_toy, -1.0));
                res.grid.points
            };
            for pt in tested {
                grid.insert(pt);
            }
        }
        Ok((rows, grid))
    })?;
    println!("\n -- Hybrid New -- ");
    println!(
        "{} toys evaluated (mean {} = {})",
        batch.len(),
        if significance {
            "significance"
        } else if o.single_point.is_some() {
            opts.rule.as_str()
        } else {
            "limit"
        },
        g(mean(&rows), 6)
    );
    output.write(&rows, None, batch)?;
    if !grid.points.is_empty() && (o.save_hybrid_result || o.save_grid.is_some()) {
        output.save_grid(&grid)?;
    }
    output.save_snapshot(None)
}

/// Discovery significance (`--LHCmode LHC-significance` / `--significance`).
fn hybrid_significance(
    m: &Model,
    o: &Options,
    opts: &HybridNewOptions,
    i_toy: i32,
) -> Result<LimitRow, String> {
    let sig = run_with_fork(o.fork, || toys::hybrid_new_significance(m, opts))?;
    let q0_obs = g(sig.q0_obs, 6);
    let p_value = format!("{} +/- {}", g(sig.p_value, 6), g(sig.p_value_err, 5));
    let z = format!(
        "{} +/- {}",
        g(sig.significance, 6),
        g(sig.significance_err, 5)
    );
    println!("\n -- Hybrid New -- ");
    if sig.is_lower_bound {
        // `TOY-09`: zero surviving toys -> print one-sided Clopper-Pearson lower bound without bogus `+/-`.
        println!("{}", sig.format_summary(o.pvalue));
        println!("       (q0_obs = {q0_obs})");
    } else if o.pvalue {
        println!("p-value of background: {p_value}");
        println!("       (Significance = {z}, q0_obs = {q0_obs})");
    } else {
        println!("Significance: {z}");
        println!("       (p-value = {p_value}, q0_obs = {q0_obs})");
    }
    let (value, err) = stored_significance(&sig, o.pvalue);
    Ok((value, err, i_toy, -1.0))
}

/// What a `HybridNew` run stores: the rows of the `limit` tree and the tested points.
type HybridOutcome = (Vec<LimitRow>, HybridNewGrid);

fn grid_of_point(opts: &HybridNewOptions, pt: HypoTestPoint) -> HybridNewGrid {
    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
    grid.insert(pt);
    grid
}

/// A single hypothesis-test point (`--singlePoint <r>`).
fn hybrid_point(
    m: &Model,
    o: &Options,
    opts: &HybridNewOptions,
    r_pt: f64,
    i_toy: i32,
) -> Result<HybridOutcome, String> {
    let pt = run_with_fork(o.fork, || {
        toys::eval_hypo_test_with_clb_refinement(m, r_pt, opts)
    })?;
    let (value, err) = pt.metric(opts.rule);
    println!("\n -- Hybrid New -- ");
    println!(
        "{} = {}: {} = {} +/- {}  (CLs = {} +/- {}, CLs+b = {} +/- {}, CLb = {} +/- {})",
        m.poi,
        g(r_pt, 6),
        opts.rule.as_str(),
        g(value, 5),
        g(err, 4),
        g(pt.cls, 5),
        g(pt.cls_err, 4),
        g(pt.clsb, 5),
        g(pt.clsb_err, 4),
        g(pt.clb, 5),
        g(pt.clb_err, 4)
    );
    if opts.rule == HybridRule::Cls && pt.clb < 0.05 {
        eprintln!(
            "combine: note (HybridNew): small CLb = {} (refined with {} B-only toys)",
            g(pt.clb, 4),
            pt.q_b.len()
        );
    }
    Ok((vec![(value, err, i_toy, -1.0)], grid_of_point(opts, pt)))
}

/// The expected quantile `q` at a single hypothesis-test point, blinded.
fn hybrid_expected_point(
    m: &Model,
    o: &Options,
    opts: &HybridNewOptions,
    r_pt: f64,
    q: f64,
    i_toy: i32,
) -> Result<HybridOutcome, String> {
    let blinded = blinded_model(m, opts.toy_mode);
    let mut opts = opts.clone();
    opts.full_b_toys = true;
    let mut pt = run_with_fork(o.fork, || toys::eval_hypo_test(&blinded, r_pt, &opts))?;
    blind(&mut pt);
    let (value, err) = pt.expected_metric(q, opts.rule, opts.test_stat.tail_direction())?;
    println!("\n -- Hybrid New -- ");
    println!(
        "Expected {:4.1}% ({} = {}): {} = {} +/- {}",
        q * 100.0,
        m.poi,
        g(r_pt, 6),
        opts.rule.as_str(),
        g(value, 5),
        g(err, 4),
    );
    Ok((
        vec![(value, err, i_toy, q as f32)],
        grid_of_point(&opts, pt),
    ))
}

/// The expected upper limit of quantile `q`, blinded.
fn hybrid_expected_limit(
    m: &Model,
    o: &Options,
    opts: &HybridNewOptions,
    q: f64,
    i_toy: i32,
) -> Result<HybridOutcome, String> {
    let res = run_with_fork(o.fork, || {
        hybrid_new_expected_search(m, opts, &[q], &combine_warn_log)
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
    for &(q, lim, err) in &res.expected {
        println!(
            "Expected {:4.1}%: {} < {} +/- {} @ {}% CL",
            q * 100.0,
            m.poi,
            g(lim, 6),
            g(err, 5),
            g(100.0 * o.cl, 6)
        );
        rows.push((lim, err, i_toy, q as f32));
    }
    Ok((rows, res.grid))
}

/// The upper limit.
fn hybrid_limit(
    m: &Model,
    o: &Options,
    opts: &HybridNewOptions,
    i_toy: i32,
) -> Result<HybridOutcome, String> {
    let res = run_with_fork(o.fork, || {
        toys::hybrid_new_limit(m, opts, &combine_warn_log)
    })?;
    let limit = g(res.observed, 6);
    let limit_err = g(res.observed_err, 5);
    if !res.converged || !res.observed.is_finite() {
        let msg = format!(
            "HybridNew limit search did not converge ({:?}, last estimate {limit} +/- {limit_err} after {} iterations)",
            res.stop_reason, res.iterations
        );
        eprintln!("combine: warning: {msg}");
        return Err(msg);
    }
    println!("\n -- Hybrid New -- ");
    println!(
        "Limit: {} < {limit} +/- {limit_err} @ {}% CL",
        m.poi,
        g(100.0 * o.cl, 6)
    );
    println!(
        "Convergence: {} ({} iterations, {} total toys)",
        res.stop_reason.as_str(),
        res.iterations,
        res.total_toys
    );
    Ok((
        vec![(res.observed, res.observed_err, i_toy, -1.0)],
        res.grid,
    ))
}

/// Binned `FeldmanCousins` CLI entry point (single dataset, `-t -1`, `--toysFile`, or `-t N -T M` toy loop).
pub(super) fn feldman_cousins(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[ToyDataset]>,
) -> Result<(), String> {
    check_toy_counts("FeldmanCousins", o)?;
    check_cl(o, "a confidence interval requires")?;
    let m = with_r_range(model);
    let (r_min, r_max) = m.bounds[m.primary_poi()];
    let r_min = if r_min.is_finite() { r_min } else { 0.0 };
    let r_max = if r_max.is_finite() { r_max } else { 5.0 };
    if r_min >= r_max {
        return Err(format!(
            "FeldmanCousins: invalid POI range [{}, {}]",
            g(r_min, 6),
            g(r_max, 6)
        ));
    }
    // When `--rMax` is not explicitly restricted, start the initial grid at `5.0` (when `r_min < 5.0`
    // and model bound exceeds `5.0`) so geometric auto-extension (`TOY-06`) expands seamlessly up to
    // `model.bounds[poi].1` while maintaining fine scan resolution.
    let restricted = o.r_max.is_some() || !o.ranges.is_empty();
    let initial_r_max = if !restricted && r_min < 5.0 {
        r_max.min(5.0)
    } else {
        r_max
    };
    let opts = FeldmanCousinsOptions {
        cl: o.cl,
        toys_per_point: o.toys_h.unwrap_or(500),
        toy_mode: toy_mode(o, ToyMode::Frequentist),
        seed: o.seed as u64,
        points: if o.points_given { o.points } else { 21 },
        r_min,
        r_max: initial_r_max,
        backend: o.backend,
        monitor: o.monitor.clone(),
    };
    let refine = FeldmanCousinsRefineOptions {
        r_abs_acc: o.r_abs_acc.unwrap_or(0.0),
        r_rel_acc: o.r_rel_acc.unwrap_or(0.01),
        ..FeldmanCousinsRefineOptions::default()
    };
    let output = Output::new("FeldmanCousins", Source::Binned(&m, card_path), o);
    let write = |rows: &[LimitRow], toys: &[ToyDataset]| -> Result<(), String> {
        let mut tree = limit_tree(rows, o);
        if let Some(r_pt) = o.single_point {
            let column = Column::F32(vec![r_pt as f32; rows.len()]);
            tree.columns.push((m.poi.clone(), column));
        }
        output.add_run_branches(&mut tree, None)?;
        output.write_tree(tree, toys)
    };
    let endpoint = |res: &toys::FeldmanCousinsResult| {
        if o.lower_limit {
            (res.lower, res.lower_err)
        } else {
            (res.upper, res.upper_err)
        }
    };

    if let Some(batch) = toy_batch {
        let rows = run_with_fork(o.fork, || {
            let mut rows: Vec<LimitRow> = Vec::with_capacity(batch.len());
            for (toy, i_toy) in batch.iter().zip(1..) {
                let toy_m = toy.to_model(&m);
                let mut toy_opts = opts.clone();
                toy_opts.seed =
                    toys::derive_toy_seed(o.seed as u64, 0x4645_4C44_434F_0001, i_toy as usize);
                let (value, err) = if let Some(r_pt) = o.single_point {
                    let at = [(toy_m.poi.clone(), r_pt)];
                    let pt = toys::feldman_cousins_point(&toy_m, &at, &toy_opts)?;
                    (pt.p_value, pt.p_value_err)
                } else {
                    endpoint(&toys::feldman_cousins_1d_with_refine(
                        &toy_m,
                        &toy_opts,
                        &refine,
                        &crate::quiet,
                    )?)
                };
                rows.push((value, err, i_toy, -1.0));
            }
            Ok(rows)
        })?;
        println!("\n -- FeldmanCousins++ -- ");
        println!(
            "{} toys evaluated; mean = {}",
            rows.len(),
            g(mean(&rows), 6)
        );
        write(&rows, batch)?;
        return output.save_snapshot(None);
    }

    // Verify primary data fit convergence honestly (`EXT-29`).
    check_profile_best_fit("FeldmanCousins", &m, o.single_point)?;
    let asimov_toys = asimov_saved_toy(&m, o);
    let (value, err) = if let Some(r_pt) = o.single_point {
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
        (pt.p_value, pt.p_value_err)
    } else {
        let res = run_with_fork(o.fork, || {
            toys::feldman_cousins_1d_with_refine(&m, &opts, &refine, &crate::quiet)
        })?;
        for w in &res.warnings {
            eprintln!("combine: warning (FeldmanCousins): {w}");
        }
        let (value, err) = endpoint(&res);
        let (which, sign, edge, option, truncated) = if o.lower_limit {
            ("lower", ">", "r_min", "--rMin", res.hit_lower_scan_edge)
        } else {
            ("upper", "<", "r_max", "--rMax", res.hit_upper_scan_edge)
        };
        // Fail closed when the requested endpoint is truncated at a scan edge (`TOY-06`, `CLI-11`).
        if truncated || !value.is_finite() {
            return Err(format!(
                "FeldmanCousins {which} limit did not converge (truncated at scan edge {edge} = {}); widen {option}",
                g(value, 6)
            ));
        }
        println!("\n -- FeldmanCousins++ -- ");
        println!(
            "Limit: {} {sign} {} +/- {} @ {}% CL",
            m.poi,
            g(value, 6),
            g(err, 5),
            g(100.0 * res.cl, 6)
        );
        (value, err)
    };
    write(&[(value, err, active_i_toy(o), -1.0)], &asimov_toys)?;
    output.save_snapshot_of_fit(&[])
}

const GENERATE_ONLY_NEEDS_TOYS: &str = "GenerateOnly requires -t N (N > 0, or -t -1 for Asimov)";

/// The rows of `GenerateOnly`: the signal strength of each toy, or of the Asimov dataset.
fn generated_rows(o: &Options, r: f64) -> Vec<LimitRow> {
    if o.toys == -1 {
        return vec![(r, 0.0, -1, -1.0)];
    }
    (1..=o.toys as i32)
        .map(|i_toy| (r, 0.0, i_toy, -1.0))
        .collect()
}

/// Binned `GenerateOnly` CLI entry point.
pub(super) fn generate_only(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    let m = with_r_range(model);
    let r = generated_signal(&m, o);
    let at_r = [(m.poi.clone(), r)];
    let generated = if o.toys == -1 {
        // `dataset()` already replaced `m` with the requested Asimov dataset.
        vec![asimov_toy(&m, o, r)]
    } else if o.toys > 0 {
        let mode = toy_mode(o, ToyMode::PriorPredictive);
        // Verify model fit quality honestly (`EXT-29`).
        check_profile_best_fit("GenerateOnly", &m, Some(r))?;
        if mode == ToyMode::Frequentist && !o.bypass_frequentist_fit {
            checked_fit("GenerateOnly", "frequentist fit", &m, &at_r, None)?;
        }
        toys::generate_toys_at_pois_with_options(
            &m,
            o.toys as usize,
            &at_r,
            mode,
            o.seed as u64,
            toys::OtherPoisPolicy::FixAllPois,
            o.bypass_frequentist_fit,
        )?
    } else {
        return Err(GENERATE_ONLY_NEEDS_TOYS.into());
    };

    println!("\n --- GenerateOnly --- ");
    println!(
        "Generated {} toy(s) at {} = {} (seed = {})",
        generated.len(),
        m.poi,
        g(r, 6),
        o.seed
    );
    let output = Output::new("GenerateOnly", Source::Binned(&m, card_path), o);
    let mut tree = limit_tree(&generated_rows(o, r), o);
    output.add_run_branches(&mut tree, None)?;
    output.write_tree_and_toys(tree, &generated)?;
    println!(
        "Saved toys to {} (toys/toy_*) and {}",
        output.path.display(),
        output.toys_path().display()
    );
    output.save_snapshot(None)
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
    let (combo, params) = if o.toys_frequentist && !o.bypass_frequentist_fit {
        let at_r = [(poi_name.clone(), r)];
        let options = without_covariance();
        let at = WorkspaceFitter::new(dm)?.fit_with(&at_r, None, &options, &combine_warn_log)?;
        check_fit_quality("GenerateOnly (frequentist fit)", &at.fit, None)?;
        (at.combo, at.fit.point)
    } else {
        (dm.default_combo(), dm.base.nominal(r))
    };
    let (gen_model, _, _) = dm.materialize(&combo)?;

    // The datasets are made to see that they can be made: none is written yet (`--saveToys` above).
    if o.toys == -1 {
        parametric::generate_asimov_parametric_at(&gen_model, &params)?;
    } else if o.toys > 0 {
        for i in 0..o.toys as u64 {
            let toy_seed = (o.seed as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(i + 1);
            parametric::generate_toy_parametric(&gen_model, &params, &mut Rng::new(toy_seed))?;
        }
    } else {
        return Err(GENERATE_ONLY_NEEDS_TOYS.into());
    }

    let rows = generated_rows(o, r);
    println!("\n --- GenerateOnly --- ");
    println!(
        "Generated {} parametric toy(s) at {poi_name} = {} (seed = {})",
        rows.len(),
        g(r, 6),
        o.seed
    );
    let mut tree = limit_tree(&rows, o);
    add_workspace_branches(&mut tree, o, dm, &vec![combo; rows.len()], None)?;
    Output::new("GenerateOnly", Source::Workspace(dm), o).write_tree(tree, &[])
}
