//! The search for the upper limit.

use serde::Serialize;

use super::evaluate::{check_not_both, check_point, PointEvaluator};
use super::grid::{Crossing, CurvePoint};
use super::{
    limit_from_grid, summarize_crn_grid, CrnSummary, HybridNewGrid, HybridNewOptions, HybridRule,
};
use crate::error::{EngineError, EngineResult};
use crate::model::Model;
use crate::pyfmt::g;
use crate::stats;
use crate::toys::crn::CommonNumbers;
use crate::toys::generator::Streams;
use crate::toys::test_stats::TestStatKind;
use crate::toys::CrnSequence;

/// Reason why the [`hybrid_new_limit`] root search terminated (`TOY-20`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum StopReason {
    /// Both `r` bracket accuracy and `cls_acc` satisfied Combine `main` AND-convergence.
    Converged,
    /// The `r` bracket tightened to `<= 0.25 * dr_req` (4x tighter than requested in `r`),
    /// halting to prevent bracket collapse when `cls_acc` is bounded by the toy budget.
    BracketTight,
    /// Reached `opts.max_iters` before achieving the requested convergence criteria.
    MaxIters,
}

impl StopReason {
    /// Canonical lowercase label for logs and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Converged => "converged",
            StopReason::BracketTight => "bracket_tight",
            StopReason::MaxIters => "max_iters",
        }
    }
}

/// Complete output of [`hybrid_new_limit`].
#[derive(Debug, Clone, PartialEq)]
pub struct HybridNewResult {
    /// Observed upper limit on the primary POI (`r`).
    pub observed: f64,
    /// Estimated uncertainty on `observed`.
    pub observed_err: f64,
    /// Expected limits `(quantile, limit, limit_err)` for each requested quantile in
    /// `opts.expected_quantiles`.
    pub expected: Vec<(f64, f64, f64)>,
    /// All evaluated hypothesis-test points, ready for persistence or merging.
    pub grid: HybridNewGrid,
    /// Number of adaptive root-finding iterations performed.
    pub iterations: usize,
    /// Whether Combine `main` (`684754e`) AND-convergence (or `BracketTight`, `TOY-20`) was reached within `max_iters`.
    pub converged: bool,
    /// Explicit termination reason (`Converged`, `BracketTight`, or `MaxIters`, `TOY-20`).
    pub stop_reason: StopReason,
    /// Total number of S+B + B-only toys evaluated.
    pub total_toys: usize,
}

/// Combined output of [`hybrid_new_limit_crn_detailed`]: standard [`HybridNewResult`] plus
/// [`CrnSummary`] curve-smoothness and paired variance-reduction diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct CrnHybridNewResult {
    /// Standard `HybridNew` limit and grid output.
    pub result: HybridNewResult,
    /// CRN smoothness and paired uncertainty diagnostics over `result.grid`.
    pub crn: CrnSummary,
}

/// Combine `main` (`684754e`) AND-logic target accuracy `dr_max` for signal strength `r`.
///
/// - Rejects negative `r_abs_acc`/`r_rel_acc` or both zero.
/// - When both are `> 0`: returns `min(r_abs_acc, r_rel_acc * |r|)` (**AND-logic**).
/// - When `r_abs_acc == 0` (the `main` default): returns `r_rel_acc * |r|`.
/// - When `r_rel_acc == 0`: returns `r_abs_acc`.
pub fn limit_accuracy(r: f64, r_abs_acc: f64, r_rel_acc: f64) -> Result<f64, String> {
    if !r_abs_acc.is_finite() || !r_rel_acc.is_finite() || r_abs_acc < 0.0 || r_rel_acc < 0.0 {
        return Err(format!(
            "HybridNew: r_abs_acc ({r_abs_acc}) and r_rel_acc ({r_rel_acc}) must be finite and >= 0"
        ));
    }
    if r_abs_acc == 0.0 && r_rel_acc == 0.0 {
        return Err("HybridNew: at least one of r_abs_acc or r_rel_acc must be > 0".into());
    }
    let unless_zero = |acc: f64, dr: f64| if acc > 0.0 { dr } else { f64::INFINITY };
    let abs_req = unless_zero(r_abs_acc, r_abs_acc);
    let rel_req = unless_zero(r_rel_acc, r_rel_acc * r.abs().max(1e-12));
    Ok(abs_req.min(rel_req))
}

/// Evaluate Combine `main` (`684754e`) AND-convergence:
/// - `dr <= r_abs_acc` (when `r_abs_acc > 0`), **AND**
/// - `dr / |r| <= r_rel_acc` (when `r_rel_acc > 0`), **AND**
/// - `cls_err <= cls_acc` (when `cls_acc > 0`).
pub fn is_converged(
    r: f64,
    dr: f64,
    cls_err: f64,
    opts: &HybridNewOptions,
) -> Result<bool, String> {
    let dr_req = limit_accuracy(r, opts.r_abs_acc, opts.r_rel_acc)?;
    let cls_ok = opts.cls_acc <= 0.0 || cls_err <= opts.cls_acc;
    Ok(dr <= dr_req && cls_ok)
}

/// Compute exact toy-based upper limit (and optional expected bands) via `HybridNew`:
/// asymptotic hint $\to$ bracketing $\to$ safeguarded `logSecant` / bisection with Combine `main`
/// (`684754e`) AND-convergence.
///
/// When `opts.use_crn` is `true`, dispatches to [`hybrid_new_limit_crn`] using Common Random
/// Numbers coupled across all candidate signal strengths.
pub fn hybrid_new_limit(
    model: &Model,
    opts: &HybridNewOptions,
    log: &dyn Fn(&str),
) -> Result<HybridNewResult, String> {
    check_not_both(opts, "HybridNew")?;
    if opts.use_crn {
        return hybrid_new_limit_crn(model, opts, log);
    }
    check_limit(model, opts, "HybridNew")?;
    limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;
    let names = Names {
        errors: "HybridNew",
        log: "HybridNew",
    };
    let result = find_limit(
        model,
        opts,
        Streams::Independent { seed: opts.seed },
        names,
        log,
    )?;
    log_observed(&result, opts, names, "", log);
    Ok(result)
}

/// Typed variant of [`hybrid_new_limit`] returning [`EngineError`] directly (`REV-41`).
pub fn hybrid_new_limit_typed(
    model: &Model,
    opts: &HybridNewOptions,
    log: &dyn Fn(&str),
) -> EngineResult<HybridNewResult> {
    let invalid = |message: String| EngineError::invalid_argument("HybridNew", message);
    check_not_both(opts, "HybridNew")?;
    check_limit(model, opts, "HybridNew")?;
    if !opts.cls_acc.is_finite() || opts.cls_acc < 0.0 {
        return Err(invalid(format!(
            "cls_acc must be finite and >= 0, got {}",
            opts.cls_acc
        )));
    }
    limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc).map_err(invalid)?;
    hybrid_new_limit(model, opts, log)
        .map_err(|e| crate::likelihood::map_likelihood_error("HybridNew", e))
}

/// Compute a toy-based upper limit using Common Random Numbers (`REV-NUM-15`), sharing exact
/// inverse-CDF latent draws keyed strictly by `(opts.seed, toy_index)` across all candidate `r`
/// values.
pub fn hybrid_new_limit_crn(
    model: &Model,
    opts: &HybridNewOptions,
    log: &dyn Fn(&str),
) -> Result<HybridNewResult, String> {
    Ok(hybrid_new_limit_crn_detailed(model, opts, CrnSequence::Sobol, log)?.result)
}

/// Compute a CRN `HybridNew` upper limit with explicit [`CrnSequence`] and full [`CrnSummary`]
/// diagnostics (`monotonicity_violations`, `total_variation`, paired `delta_cls_err`, and
/// variance-reduction factors).
pub fn hybrid_new_limit_crn_detailed(
    model: &Model,
    opts: &HybridNewOptions,
    sequence: CrnSequence,
    log: &dyn Fn(&str),
) -> Result<CrnHybridNewResult, String> {
    let names = Names {
        errors: "HybridNew(CRN)",
        log: "HybridNew-CRN",
    };
    check_limit(model, opts, names.errors)?;
    limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;
    let numbers = CommonNumbers::new(model, opts.seed, sequence);
    let result = find_limit(model, opts, Streams::Common(numbers), names, log)?;
    let crn = summarize_crn_grid(&result.grid, opts.rule, sequence);
    let inversions = format!(", inversions={}", crn.monotonicity_violations);
    log_observed(&result, opts, names, &inversions, log);
    Ok(CrnHybridNewResult { result, crn })
}

/// What a method is called.
#[derive(Clone, Copy)]
struct Names {
    errors: &'static str,
    log: &'static str,
}

/// Whether `opts` make sense for a limit; `ctx` names the method in errors.
fn check_limit(model: &Model, opts: &HybridNewOptions, ctx: &str) -> EngineResult<()> {
    let invalid = |message: String| Err(EngineError::invalid_argument(ctx, message));
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return invalid(format!("cl must be in (0, 1), got {}", opts.cl));
    }
    if opts.toys_per_point == 0 {
        return invalid("toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return invalid(format!(
            "invalid search range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }
    if matches!(opts.test_stat, TestStatKind::Lhc | TestStatKind::Mlz) && opts.r_max <= 0.0 {
        return invalid(format!(
            "r_max ({}) must be > 0 for testStat {}",
            opts.r_max,
            opts.test_stat.as_str()
        ));
    }
    check_point(model, opts.r_max, opts)
        .map_err(|message| EngineError::invalid_argument("HybridNew", message))?;
    if opts.max_iters == 0 {
        return invalid("max_iters must be >= 1".into());
    }
    Ok(())
}

fn log_observed(
    result: &HybridNewResult,
    opts: &HybridNewOptions,
    names: Names,
    remark: &str,
    log: &dyn Fn(&str),
) {
    log(&format!(
        "  {} observed limit: r < {} +/- {} @ {:.1}% CL ({}{remark})",
        names.log,
        g(result.observed, 5),
        g(result.observed_err, 4),
        100.0 * opts.cl,
        result.stop_reason.as_str()
    ));
}

fn find_limit(
    model: &Model,
    opts: &HybridNewOptions,
    streams: Streams,
    names: Names,
    log: &dyn Fn(&str),
) -> Result<HybridNewResult, String> {
    let alpha = 1.0 - opts.cl;
    let rule = opts.rule.as_str();
    let mut search = Search {
        evaluator: PointEvaluator::new(model, opts, streams)?,
        opts,
        alpha,
        grid: HybridNewGrid::new(opts.test_stat, opts.toy_mode),
        log,
    };

    // Step 1: asymptotic hint for fast bracketing (even when true r << 1 or r >> 1).
    let asymptotic = stats::limits(model, opts.cl, false, true, &crate::quiet)
        .or_else(|_| stats::limits(model, opts.cl, true, true, &crate::quiet))
        .ok();
    let hint = asymptotic
        .and_then(|l| l.observed.or(Some(l.expected[2])))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0)
        .clamp(opts.r_min + 1e-9 * (opts.r_max - opts.r_min), opts.r_max);
    log(&format!(
        "{} ({}, {}, {rule}): target = {}, asymptotic hint r = {}",
        names.log,
        opts.test_stat.as_str(),
        opts.toy_mode.as_str(),
        g(alpha, 4),
        g(hint, 5)
    ));

    // Step 2: bracket the limit.
    let at_min = if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
        CurvePoint {
            r: opts.r_min,
            value: 1.0,
            err: 0.0,
        }
    } else {
        search.test(opts.r_min)?
    };
    if at_min.value < alpha {
        return Err(format!(
            "{}: {rule} = {} at r_min = {} is already below target {}",
            names.errors,
            g(at_min.value, 4),
            g(opts.r_min, 5),
            g(alpha, 4)
        ));
    }
    let at_hint = search.test(hint)?;
    log(&format!(
        "  r = {:>10}: {rule} = {:.4} +/- {:.4}",
        g(hint, 5),
        at_hint.value,
        at_hint.err
    ));
    let (mut lo, mut hi) = if at_hint.value > alpha {
        search.bracket_above(at_hint, names)?
    } else {
        search.bracket_below(at_min, at_hint)?
    };

    // Step 3: safeguarded logSecant + bisection loop with Combine main 684754e AND-convergence.
    let mut iterations = 0;
    let mut last_err = lo.err.max(hi.err);
    let stop_reason = loop {
        let (r, _) = Crossing::new(lo, hi, alpha).between_neighbours();
        let dr = hi.r - lo.r;
        if is_converged(r, 0.5 * dr, last_err, opts)? {
            break StopReason::Converged;
        }
        if iterations == opts.max_iters {
            break StopReason::MaxIters;
        }
        if 0.5 * dr <= 0.25 * limit_accuracy(r, opts.r_abs_acc, opts.r_rel_acc)? {
            // Bracket is already 4x tighter than required in r; avoid collapsing dr to 1e-12
            // when cls_acc cannot be reached at fixed toy budget (`EXT-30`, `TOY-20`).
            break StopReason::BracketTight;
        }
        iterations += 1;

        // Not too close to either end, so that the bracket always becomes smaller.
        let r_mid = if lo.value > 0.0 && hi.value > 0.0 && lo.value > hi.value {
            let (log_lo, log_hi) = (lo.value.ln(), hi.value.ln());
            lo.r + dr * ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85)
        } else {
            0.5 * (lo.r + hi.r)
        };
        let mid = search.test(r_mid)?;
        last_err = mid.err;
        log(&format!(
            "  iter {iterations:2}: r = {:>10} [{}, {}]  {rule} = {:.4} +/- {:.4}",
            g(r_mid, 5),
            g(lo.r, 5),
            g(hi.r, 5),
            mid.value,
            mid.err
        ));
        if mid.value > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    };
    let (mut observed, mut observed_err) = Crossing::new(lo, hi, alpha).between_neighbours();

    // Step 4: optional expected quantiles from the grid (extending grid coverage if needed).
    let mut expected = Vec::with_capacity(opts.expected_quantiles.len());
    if !opts.expected_quantiles.is_empty() {
        let (from, to) = match asymptotic {
            Some(l) => (0.65 * l.expected[0], 1.35 * l.expected[4]),
            None => (0.35 * observed, 2.5 * observed),
        };
        search.cover(from.max(opts.r_min + 1e-6), to.min(opts.r_max))?;
        for &q in &opts.expected_quantiles {
            if let Ok((limit, err)) = limit_from_grid(&search.grid, opts.cl, opts.rule, Some(q)) {
                expected.push((q, limit, err));
            }
        }
    }

    // Recompute observed from the final merged grid so merged toy pools at repeated r values
    // are reflected accurately and live search matches `--from-grid` reload.
    if let Ok(from_grid) = limit_from_grid(&search.grid, opts.cl, opts.rule, None) {
        (observed, observed_err) = from_grid;
    }
    Ok(HybridNewResult {
        observed,
        observed_err: observed_err.max(1e-12),
        expected,
        iterations,
        converged: stop_reason != StopReason::MaxIters,
        stop_reason,
        total_toys: search.grid.total_toys(),
        grid: search.grid,
    })
}

struct Search<'a> {
    evaluator: PointEvaluator<'a>,
    opts: &'a HybridNewOptions,
    alpha: f64,
    grid: HybridNewGrid,
    log: &'a dyn Fn(&str),
}

impl Search<'_> {
    /// Test `r`. A CLs of `NaN`, for `CLb = 0`, is an error: it neither excludes the point nor accepts it (`TOY-01`).
    fn test(&mut self, r: f64) -> Result<CurvePoint, String> {
        let point = self.evaluator.adaptive_point(r, self.alpha)?;
        let (value, err) = point.metric(self.opts.rule);
        if !value.is_finite() {
            return Err(format!(
                "HybridNew: unresolved {} = NaN at r = {} (CLb = 0 with 0 of {} B-only toys passing after adaptive refinement); increase toys_per_point or widen the toy budget to resolve this data deficit",
                self.opts.rule.as_str(),
                g(r, 5),
                point.q_b.len()
            ));
        }
        self.grid.insert(point);
        Ok(CurvePoint { r, value, err })
    }

    /// Raise `r` from `lo`, which is allowed, until one is excluded.
    fn bracket_above(
        &mut self,
        mut lo: CurvePoint,
        names: Names,
    ) -> Result<(CurvePoint, CurvePoint), String> {
        let r_max = self.opts.r_max;
        let rule = self.opts.rule.as_str();
        let mut r = (lo.r * 1.5).min(r_max);
        for step in 1..=20 {
            if r <= lo.r {
                break;
            }
            let tested = self.test(r)?;
            (self.log)(&format!(
                "  bracket up #{step}: r = {:>10}, {rule} = {:.4} +/- {:.4}",
                g(r, 5),
                tested.value,
                tested.err
            ));
            if tested.value <= self.alpha {
                return Ok((lo, tested));
            }
            lo = tested;
            if (r - r_max).abs() <= 1e-12 * r_max.abs().max(1.0) {
                break;
            }
            r = (r * 2.0).min(r_max);
        }
        Err(format!(
            "{}: could not bracket upper limit below r_max = {} ({rule} = {})",
            names.errors,
            g(r_max, 5),
            g(lo.value, 4)
        ))
    }

    /// Halve the distance of `hi`, which is excluded, to `lo`, until one is allowed.
    fn bracket_below(
        &mut self,
        lo: CurvePoint,
        mut hi: CurvePoint,
    ) -> Result<(CurvePoint, CurvePoint), String> {
        for _ in 0..16 {
            let r = 0.5 * (lo.r + hi.r);
            if r <= lo.r + 1e-12 * hi.r.abs().max(1.0) {
                break;
            }
            let tested = self.test(r)?;
            if tested.value > self.alpha {
                return Ok((tested, hi));
            }
            hi = tested;
        }
        Ok((lo, hi))
    }

    /// Test 7 points from `from` to `to`, except where there is one already.
    fn cover(&mut self, from: f64, to: f64) -> Result<(), String> {
        if to <= from {
            return Ok(());
        }
        let step = (to - from) / 6.0;
        for k in 0..=6 {
            let r = from + step * k as f64;
            let is_near = |p: &super::HypoTestPoint| (p.r - r).abs() < 0.25 * step;
            if !self.grid.points.iter().any(is_near) {
                self.grid.insert(self.evaluator.first_toys(r)?.0);
            }
        }
        Ok(())
    }
}
