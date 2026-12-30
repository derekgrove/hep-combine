//! Hypothesis tests at single signal strengths.

use std::borrow::Cow;
use std::ops::Range;

use rayon::prelude::*;

use super::{HybridNewOptions, HybridRule, HypoTestPoint};
#[cfg(feature = "gpu")]
use crate::ensemble::{statistics::TestedStat, Engine};
use crate::error::{EngineError, EngineResult};
#[cfg(feature = "gpu")]
use crate::model::DataOverlay;
use crate::model::Model;
use crate::pyfmt::g;
use crate::toys::crn::CommonNumbers;
use crate::toys::generator::{NearestStarts, Streams, ToyGeneratorState};
#[cfg(feature = "gpu")]
use crate::toys::test_stats::WarmStart;
use crate::toys::test_stats::{evaluate_test_stat, test_statistic, TailDirection, TestStatKind};
use crate::toys::{CrnSequence, ToyDataset};

/// Minimum background-only tail count required before accepting a `CLs = CLs+b / CLb` denominator
/// during adaptive evaluation (`TOY-01`).
const MIN_CLB_TAIL_COUNT: usize = 5;

/// Hard cap on adaptively generated B-only toys per point when resolving extreme data deficits
/// (`TOY-01`).
const MAX_ADAPTIVE_B_TOYS: usize = 20_000;

/// The independent random numbers of an ensemble of toys: a factor of the number of the batch, and an offset.
type Ensemble = (u64, u64);
const SB_TOYS: Ensemble = (0xD1B5_4A32_D192_ED03, 0x5B5B_5B5B_5B5B_5B5B);
const B_TOYS: Ensemble = (0x94D0_49BB_1331_11EB, 0xB0B0_B0B0_B0B0_B0B0);
const ADDED_B_TOYS: Ensemble = (0x94D0_49BB_1331_11EB, 0xB0B0_CAFE_B0B0_1234);

/// The stream of batch `batch` of an ensemble at `r`.
fn stream(r: f64, batch: u64, (factor, offset): Ensemble) -> u64 {
    stream_at(r, batch.wrapping_mul(factor) ^ offset)
}

/// The stream `tag` at `r`.
pub(super) fn stream_at(r: f64, tag: u64) -> u64 {
    let r_bits = if r == 0.0 { 0 } else { r.to_bits() };
    r_bits ^ tag
}

/// Evaluate a single hypothesis-test point at signal strength `r` by generating and evaluating
/// S+B and B-only toys in parallel with `rayon`.
///
/// - When `opts.use_importance_sampling` is `true`, dispatches to [`eval_hypo_test_importance`].
/// - When `opts.use_crn` is `true`, dispatches to [`eval_hypo_test_crn`].
///
/// [`eval_hypo_test_importance`]: super::eval_hypo_test_importance
pub fn eval_hypo_test(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
) -> Result<HypoTestPoint, String> {
    check_options(opts, "HybridNew")?;
    if opts.use_importance_sampling {
        return super::eval_hypo_test_importance(model, r, opts).map(|p| p.to_hypo_test_point());
    }
    if opts.use_crn {
        return eval_hypo_test_crn(model, r, opts);
    }
    check_point(model, r, opts)?;
    let mut evaluator = PointEvaluator::new(model, opts, Streams::Independent { seed: opts.seed })?;
    Ok(evaluator.first_toys(r)?.0)
}

/// Evaluate a single hypothesis-test point at `r`, additionally throwing adaptive B-only toy batches
/// whenever `rule == HybridRule::Cls` and fewer than 5 B-only toys pass `q_obs` (`TOY-01`).
pub fn eval_hypo_test_with_clb_refinement(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
) -> Result<HypoTestPoint, String> {
    if opts.use_crn || opts.use_importance_sampling || opts.rule != HybridRule::Cls {
        return eval_hypo_test(model, r, opts);
    }
    check_point(model, r, opts)?;
    let mut evaluator = PointEvaluator::new(model, opts, Streams::Independent { seed: opts.seed })?;
    let (mut point, _) = evaluator.first_toys(r)?;
    evaluator.resolve_clb(&mut point)?;
    Ok(point)
}

/// Evaluate a single hypothesis-test point at signal strength `r` using Common Random Numbers
/// (CRN) with the default digitally-shifted Sobol sequence (`REV-NUM-15`).
///
/// Toy index `t in 0..toys_per_point` draws its latent uniform vector keyed strictly by
/// `(opts.seed, t)` (independent of `r`), mapped through exact inverse CDFs so `CLs(r)` varies
/// smoothly and monotonically across candidate signal strengths.
pub fn eval_hypo_test_crn(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
) -> Result<HypoTestPoint, String> {
    eval_hypo_test_crn_with_sequence(model, r, opts, CrnSequence::Sobol)
}

/// Evaluate a single hypothesis-test point at signal strength `r` using CRN with an explicit
/// [`CrnSequence`] (`Sobol` or `PseudoRandom`).
pub fn eval_hypo_test_crn_with_sequence(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
    sequence: CrnSequence,
) -> Result<HypoTestPoint, String> {
    check_point(model, r, opts)?;
    let numbers = CommonNumbers::new(model, opts.seed, sequence);
    let mut evaluator = PointEvaluator::new(model, opts, Streams::Common(numbers))?;
    Ok(evaluator.first_toys(r)?.0)
}

/// Refuse options that contradict each other, or that this build cannot do.
pub(super) fn check_options(opts: &HybridNewOptions, ctx: &str) -> EngineResult<()> {
    if opts.use_crn && opts.use_importance_sampling {
        return Err(EngineError::invalid_argument(
            ctx,
            "use_crn and use_importance_sampling cannot both be enabled simultaneously",
        ));
    }
    (opts.backend.check_available()).map_err(|why| EngineError::invalid_argument(ctx, why))?;
    if opts.use_importance_sampling && !opts.backend.is_cpu() {
        return Err(EngineError::invalid_argument(
            ctx,
            format!(
                "importance sampling runs on the CPU only: it cannot be combined with backend '{}'",
                opts.backend
            ),
        ));
    }
    Ok(())
}

pub(super) fn check_point(model: &Model, r: f64, opts: &HybridNewOptions) -> Result<(), String> {
    check_options(opts, "HybridNew")?;
    if !r.is_finite() {
        return Err(format!("eval_hypo_test: r must be finite, got {r}"));
    }
    if opts.toys_per_point == 0 {
        return Err("eval_hypo_test: toys_per_point must be >= 1".into());
    }
    let (lo, hi) = model.bounds[model.primary_poi()];
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(format!(
            "HybridNew: invalid/inverted POI bounds [{}, {}]",
            g(lo, 6),
            g(hi, 6)
        ));
    }
    if matches!(opts.test_stat, TestStatKind::Lhc | TestStatKind::Mlz) && hi < 0.0 {
        return Err(format!(
            "HybridNew: POI upper bound ({}) must be >= 0 for testStat {}",
            g(hi, 6),
            opts.test_stat.as_str()
        ));
    }
    Ok(())
}

/// `model` as its test statistics are evaluated: with all nuisances and BB-lite bin shifts fixed if they are not to be
/// fitted (`--fitNuisances 0`).
pub(super) fn fitted_model(model: &Model, fit_nuisances: bool) -> Cow<'_, Model> {
    if fit_nuisances {
        return Cow::Borrowed(model);
    }
    let mut fixed = model.clone();
    for k in 0..fixed.names.len() {
        if !fixed.pois.contains(&k) && !fixed.constant.contains(&k) {
            fixed.constant.push(k);
        }
    }
    for j in 0..fixed.bins.len() {
        if fixed.bb[j] && fixed.bb_frozen[j].is_none() {
            fixed.bb_frozen[j] = Some(fixed.bb_gobs[j]);
        }
    }
    Cow::Owned(fixed)
}

/// Tests signal strengths of a model with toys, and keeps what they have in common: the background-only toys, and the
/// conditional fits that the next one can start from (`TOY-14`).
pub(super) struct PointEvaluator<'a> {
    pub(super) model: &'a Model,
    pub(super) opts: &'a HybridNewOptions,
    pub(super) fitted: Cow<'a, Model>,
    pub(super) state_b: ToyGeneratorState,
    streams: Streams,
    tail: TailDirection,
    starts: NearestStarts,
    /// The first background-only toys, which with common random numbers are the same at all signal strengths.
    b_toys: Vec<ToyDataset>,
    /// Fits the toys, if that is not left to the CPU (`--backend`).
    #[cfg(feature = "gpu")]
    engine: Option<Engine>,
}

/// What toys are compared with: a signal strength, and the test statistic of the data there.
#[derive(Clone, Copy)]
pub(super) struct Tested {
    pub(super) r: f64,
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(super) q_obs: f64,
}

impl From<&HypoTestPoint> for Tested {
    fn from(point: &HypoTestPoint) -> Self {
        Self {
            r: point.r,
            q_obs: point.q_obs,
        }
    }
}

impl<'a> PointEvaluator<'a> {
    pub(super) fn new(
        model: &'a Model,
        opts: &'a HybridNewOptions,
        streams: Streams,
    ) -> Result<Self, String> {
        let mut starts = NearestStarts::default();
        let fitted = fitted_model(model, opts.fit_nuisances);
        Ok(PointEvaluator {
            model,
            opts,
            #[cfg(feature = "gpu")]
            engine: Engine::unless_cpu(&fitted, opts.backend, &opts.monitor)?,
            fitted,
            state_b: starts.prepare(model, 0.0, opts.toy_mode)?,
            streams,
            tail: opts.test_stat.tail_direction(),
            starts,
            b_toys: Vec::new(),
        })
    }

    fn has_common_numbers(&self) -> bool {
        matches!(self.streams, Streams::Common(_))
    }

    /// The observed test statistic at `r`, and the state of its S+B toys.
    pub(super) fn prepare(&mut self, r: f64) -> Result<(f64, ToyGeneratorState), String> {
        let q_obs = evaluate_test_stat(&self.fitted, self.opts.test_stat, r)?;
        let state_sb = self.starts.prepare(self.model, r, self.opts.toy_mode)?;
        Ok((q_obs, state_sb))
    }

    /// The test at `r` with the usual number of toys, and the state of its S+B toys.
    pub(super) fn first_toys(
        &mut self,
        r: f64,
    ) -> Result<(HypoTestPoint, ToyGeneratorState), String> {
        let (q_obs, state_sb) = self.prepare(r)?;
        let mut point = HypoTestPoint::from_samples(r, q_obs, Vec::new(), Vec::new(), self.tail);
        self.add_toys(&mut point, &state_sb, self.opts.b_toys_per_point(), 0)?;
        Ok((point, state_sb))
    }

    /// The test at `r` with as many toys as it takes to know on which side of `alpha` it is.
    pub(super) fn adaptive_point(&mut self, r: f64, alpha: f64) -> Result<HypoTestPoint, String> {
        let opts = self.opts;
        let common = self.has_common_numbers();
        if opts.use_importance_sampling && !common {
            return Ok(self.importance_point(r)?.to_hypo_test_point());
        }
        let n_b = opts.b_toys_per_point();
        self.keep_b_toys(n_b);
        let (mut point, state_sb) = self.first_toys(r)?;
        if opts.rule == HybridRule::Cls {
            // Before CLs is compared to anything: a downward fluctuation of the data must not exclude the signal.
            self.resolve_clb(&mut point)?;
        }

        // Guard adaptive bisection against locking onto Monte Carlo noise:
        // - when cls_acc > 0, refine near alpha until err <= cls_acc or |val - alpha| >= 3 * err;
        // - even when cls_acc == 0, refine ambiguous sign flips (|val - alpha| < 1.5 * err and err > 0.1 * alpha)
        //   up to 4 extra batches so a 1-sigma MC fluctuation cannot permanently lock the bracket on the wrong side.
        let (max_extra_batches, target_err, z_sep) = if opts.cls_acc > 0.0 {
            (8, opts.cls_acc, 3.0)
        } else {
            (4, 0.1 * alpha, 1.5)
        };
        for batch in 1..=max_extra_batches {
            let (val, err) = point.metric(opts.rule);
            // not finite if CLb is still 0, which the caller reports
            if !val.is_finite()
                || err <= target_err
                || (val - alpha).abs() >= z_sep * err.max(target_err)
            {
                break;
            }
            // When CLb is small, its uncertainty needs more B-only toys too. With common random numbers all points keep
            // the same numbers of toys, and thereby their pairs.
            let missing = self.max_b_toys().saturating_sub(point.q_b.len());
            let few_b = opts.rule == HybridRule::Cls && point.clb < 0.05;
            let n_b = if few_b && missing > 0 && !common {
                n_b.max(opts.toys_per_point).min(missing)
            } else {
                n_b
            };
            self.keep_b_toys(point.q_b.len() + n_b);
            self.add_toys(&mut point, &state_sb, n_b, batch)?;
        }
        Ok(point)
    }

    /// Adaptive B-only toy ceiling per point when resolving low `CLb` tail counts (`TOY-01`).
    fn max_b_toys(&self) -> usize {
        let n = self.opts.toys_per_point.saturating_mul(10);
        n.min(MAX_ADAPTIVE_B_TOYS).max(self.opts.b_toys_per_point())
    }

    /// Add B-only toys until enough of them are in the tail for `CLb`, without wasting S+B toys (`TOY-01`).
    fn resolve_clb(&mut self, point: &mut HypoTestPoint) -> Result<(), String> {
        let max_b = self.max_b_toys();
        let n_b = self.opts.b_toys_per_point();
        let mut step = n_b.max(self.opts.toys_per_point / 2).max(1);
        let mut round = 1;
        while point.k_b(self.tail) < MIN_CLB_TAIL_COUNT && point.q_b.len() < max_b {
            let tested = Tested::from(&*point);
            let r = point.r;
            let start = point.q_b.len();
            let n = step.min(max_b - start);
            self.keep_b_toys(start + n);
            let more = if self.has_common_numbers() {
                self.common_b_toys(tested, start..start + n, "adaptive B-only")?
            } else {
                let tag = stream(r, round, ADDED_B_TOYS);
                let toys = self.independent_toys(tested, &self.state_b, tag, n)?;
                if toys.failed > 0 {
                    eprintln!(
                        "combine: warning (HybridNew): {} of {n} adaptive B-only toy fit(s) failed at r = {}",
                        toys.failed,
                        g(r, 6)
                    );
                }
                toys.or_all_failed(|| all_failed(n, "adaptive B-only", r))?
            };
            point.q_b.extend(more);
            step = step.saturating_mul(2);
            round += 1;
        }
        point.update(self.tail);
        Ok(())
    }

    /// Add batch number `batch` to a point: the usual number of S+B toys, and `n_b` B-only toys.
    fn add_toys(
        &self,
        point: &mut HypoTestPoint,
        state_sb: &ToyGeneratorState,
        n_b: usize,
        batch: u64,
    ) -> Result<(), String> {
        let tested = Tested::from(&*point);
        let r = point.r;
        let n_sb = self.opts.toys_per_point;
        if self.has_common_numbers() {
            let next = |known: &[f64], n: usize| known.len()..known.len() + n;
            let toy = |i| Cow::Owned(state_sb.toy(self.model, &self.streams, 0, i));
            let (sb, b) = self.both(
                || self.common_toys(tested, state_sb, next(&point.q_sb, n_sb), toy, "S+B"),
                || self.common_b_toys(tested, next(&point.q_b, n_b), "B-only"),
            );
            let (sb, b) = (sb?, b?);
            point.q_sb.extend(sb);
            point.q_b.extend(b);
        } else {
            let (sb, b) = self.both(
                || self.independent_toys(tested, state_sb, stream(r, batch, SB_TOYS), n_sb),
                || self.independent_toys(tested, &self.state_b, stream(r, batch, B_TOYS), n_b),
            );
            let (sb, b) = (sb?, b?);
            if sb.failed + b.failed > 0 {
                eprintln!(
                    "combine: warning (HybridNew): {} of {} toy fit(s) failed at r = {} ({}/{n_sb} S+B, {}/{n_b} B-only)",
                    sb.failed + b.failed,
                    n_sb + n_b,
                    g(r, 6),
                    sb.failed,
                    b.failed
                );
            }
            let sb = sb.or_all_failed(|| all_failed(n_sb, "S+B", r))?;
            let b = b.or_all_failed(|| all_failed(n_b, "B-only", r))?;
            point.q_sb.extend(sb);
            point.q_b.extend(b);
        }
        point.update(self.tail);
        Ok(())
    }

    /// Do both, at the same time if a device fits the toys: it computes one batch while the CPU works on the other.
    fn both<A: Send, B: Send>(
        &self,
        a: impl FnOnce() -> A + Send,
        b: impl FnOnce() -> B + Send,
    ) -> (A, B) {
        #[cfg(feature = "gpu")]
        if self.engine.is_some() {
            return rayon::join(a, b);
        }
        (a(), b())
    }

    /// The test statistics of `n` toys of `state` from stream `tag`.
    pub(super) fn independent_toys(
        &self,
        tested: Tested,
        state: &ToyGeneratorState,
        tag: u64,
        n: usize,
    ) -> Result<FittedToys, String> {
        let toy = |i| Cow::Owned(state.toy(self.model, &self.streams, tag, i));
        let mut fitted = FittedToys {
            q: Vec::with_capacity(n),
            failed: 0,
            first_error: None,
        };
        for result in self.statistics(tested, state, 0..n, toy)? {
            match result {
                Ok(q) if q.is_finite() => fitted.q.push(q),
                Ok(_) => fitted.failed += 1,
                Err(e) => {
                    fitted.failed += 1;
                    fitted.first_error.get_or_insert(e);
                }
            }
        }
        Ok(fitted)
    }

    /// The test statistics of toys with common random numbers. None of them may fail, because those of different
    /// points are compared one by one; `name` is what they are called then.
    fn common_toys<'t>(
        &self,
        tested: Tested,
        state: &ToyGeneratorState,
        indices: Range<usize>,
        toy: impl Fn(usize) -> Cow<'t, ToyDataset> + Sync,
        name: &str,
    ) -> Result<Vec<f64>, String> {
        let results = self.statistics(tested, state, indices.clone(), toy)?;
        let finite = |(i, result): (usize, Result<f64, String>)| {
            let q = result?;
            if q.is_finite() {
                Ok(q)
            } else {
                Err(format!(
                    "HybridNew(CRN): non-finite {name} test statistic on toy {i} at r = {}",
                    g(tested.r, 6)
                ))
            }
        };
        indices.zip(results).map(finite).collect()
    }

    fn common_b_toys(
        &self,
        tested: Tested,
        indices: Range<usize>,
        name: &str,
    ) -> Result<Vec<f64>, String> {
        let toy = |i| match self.b_toys.get(i) {
            Some(toy) => Cow::Borrowed(toy),
            None => Cow::Owned(self.state_b.toy(self.model, &self.streams, 0, i)),
        };
        self.common_toys(tested, &self.state_b, indices, toy, name)
    }

    /// Keep the first `n` background-only toys for the next points, if those have the same.
    fn keep_b_toys(&mut self, n: usize) {
        if self.has_common_numbers() {
            let more: Vec<ToyDataset> = (self.b_toys.len()..n)
                .into_par_iter()
                .map(|i| self.state_b.toy(self.model, &self.streams, 0, i))
                .collect();
            self.b_toys.extend(more);
        }
    }

    /// The test statistics of the toys `indices` that `state` generates, with fits that start from it.
    fn statistics<'t>(
        &self,
        tested: Tested,
        state: &ToyGeneratorState,
        indices: Range<usize>,
        toy: impl Fn(usize) -> Cow<'t, ToyDataset> + Sync,
    ) -> Result<Vec<Result<f64, String>>, String> {
        let warm = state.warm_start(self.model, self.opts.fit_nuisances);
        let evaluate =
            |toy_model: Model| test_statistic(&toy_model, self.opts.test_stat, tested.r, warm);
        #[cfg(feature = "gpu")]
        if let Some(engine) = &self.engine {
            let toys: Vec<DataOverlay> = (indices.into_par_iter())
                .map(|i| toy(i).into_owned().into_overlay())
                .collect();
            let on_cpu = |i: usize| evaluate(self.fitted.with_data_overlay(toys[i].clone()));
            // the CPU does without a metric if only the signal strength is fitted, a device does not
            let own_metric = match warm.metric {
                None => state.curvature(&self.fitted),
                Some(_) => None,
            };
            let start = WarmStart {
                metric: warm.metric.or(own_metric.as_ref()),
                ..warm
            };
            let spec = TestedStat {
                kind: self.opts.test_stat,
                mu: tested.r,
                observed: tested.q_obs,
                tight_for_grid: !self.opts.expected_quantiles.is_empty(),
            };
            return engine.test_statistics(spec, start, &toys, on_cpu);
        }
        Ok(indices
            .into_par_iter()
            .map(|i| evaluate(toy(i).to_model(&self.fitted)))
            .collect())
    }
}

fn all_failed(n: usize, name: &str, r: f64) -> String {
    format!(
        "HybridNew: all {n} {name} toy fits failed at r = {}",
        g(r, 6)
    )
}

/// The test statistics of the toys whose fits did not fail.
pub(super) struct FittedToys {
    pub(super) q: Vec<f64>,
    pub(super) failed: usize,
    first_error: Option<String>,
}

impl FittedToys {
    /// The test statistics, or if there are none the first error or that `message`.
    pub(super) fn or_all_failed(
        self,
        message: impl FnOnce() -> String,
    ) -> Result<Vec<f64>, String> {
        if self.q.is_empty() {
            return Err(self.first_error.unwrap_or_else(message));
        }
        Ok(self.q)
    }
}
