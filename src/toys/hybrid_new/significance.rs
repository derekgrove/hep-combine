//! Discovery significances from toys.

use serde_json::{json, Value};

use super::evaluate::{check_options, PointEvaluator, Tested};
use super::{
    beta_quantile, clopper_pearson_1sigma, count_tail, hybrid_new_significance_importance,
    HybridNewOptions, ImportanceSamplingConfig,
};
use crate::model::Model;
use crate::pyfmt::g;
use crate::toys::distributions::p_to_z;
use crate::toys::generator::Streams;
use crate::toys::test_stats::{evaluate_test_stat, TailDirection, TestStatKind};

/// The stream of the background-only toys.
const STREAM: u64 = 0x5160_5160_D15C_07E5;

/// Output of toy-based discovery significance (`--LHCmode LHC-significance` / `TestStatKind::Mlz`).
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSignificanceResult {
    /// Observed discovery test statistic $q_0^{\mathrm{obs}}$.
    pub q0_obs: f64,
    /// Number of B-only toys landing in the extreme tail $q_0^{\mathrm{toy}} \ge q_0^{\mathrm{obs}}$ (`TOY-09`).
    pub k_tail: usize,
    /// `true` when zero B-only toys survived (`k_tail == 0`), meaning `p_value == 0.0` with a
    /// one-sided Clopper–Pearson upper bound `p_upper` and lower bound `z_lower` (and NO symmetric
    /// `± z_err` — `TOY-09`).
    pub is_lower_bound: bool,
    /// Empirical null $p$-value $p_0 = P(q_0^{\mathrm{toy}} \ge q_0^{\mathrm{obs}} \mid \mu = 0)$.
    pub p_value: f64,
    /// Clopper–Pearson 68.27% uncertainty on `p_value` (or 68.27% upper bound `1 - 0.3173^(1/n)` when `k_tail == 0`).
    pub p_value_err: f64,
    /// Clopper–Pearson 68.27% upper bound on `p_value` (`TOY-09`).
    pub p_upper: f64,
    /// Clopper–Pearson 95% upper bound on `p_value` (`TOY-09`).
    pub p_upper_95: f64,
    /// One-sided Gaussian significance $Z_0 = \Phi^{-1}(1 - p_0)$ (`0.0` if $p_0 \ge 0.5$; when `k_tail == 0`,
    /// equals `z_lower`, the 68.27% Clopper–Pearson lower bound $Z_{\mathrm{lo}} = \Phi^{-1}(1 - p_{\mathrm{upper}})$).
    pub significance: f64,
    /// Exact 68.27% Clopper–Pearson lower bound on significance $Z_{\mathrm{lo}} = \Phi^{-1}(1 - p_{\mathrm{upper}})$ (`TOY-09`).
    pub z_lower: f64,
    /// Exact 95% Clopper–Pearson lower bound on significance $Z_{95} = \Phi^{-1}(1 - p_{\mathrm{upper}, 95})$ (`TOY-09`).
    pub z_lower_95: f64,
    /// Symmetric uncertainty on `significance` when `k_tail > 0`; `None` when `k_tail == 0`
    /// (`is_lower_bound == true`), so callers never print a bogus symmetric `± z_err` on a lower bound (`TOY-09`).
    pub z_symmetric_err: Option<f64>,
    /// Legacy non-zero finite significance uncertainty field (equals `z_symmetric_err` when `k_tail > 0`,
    /// or `|z_lower - z_lower_95|` when `k_tail == 0`; prefer checking `is_lower_bound` / `z_symmetric_err`).
    pub significance_err: f64,
    /// Background-only toy distribution of $q_0$.
    pub q0_toys: Vec<f64>,
}

impl HybridSignificanceResult {
    /// Whether zero background-only toys survived (`k_tail == 0`), meaning `p_upper` is a one-sided
    /// 68.27% Clopper–Pearson upper bound on `p` and `z_lower` is the corresponding lower bound on `Z`.
    pub fn is_lower_bound(&self) -> bool {
        self.is_lower_bound
    }

    /// Human-readable one-line summary distinguishing point estimates (`k_tail > 0`) from
    /// zero-tail lower bounds (`k_tail == 0`, `TOY-09`, no bogus `+/-`).
    pub fn format_summary(&self, pvalue_mode: bool) -> String {
        let n = self.q0_toys.len();
        if self.is_lower_bound {
            if pvalue_mode {
                format!(
                    "p-value of background < {} @ 68.3% CL (< {} @ 95% CL; 0 of {} toys, Significance > {})",
                    g(self.p_upper, 5),
                    g(self.p_upper_95, 5),
                    n,
                    g(self.z_lower, 5)
                )
            } else {
                format!(
                    "Significance > {} (0 of {} toys; p-value < {} @ 68.3% CL, < {} @ 95% CL)",
                    g(self.z_lower, 5),
                    n,
                    g(self.p_upper, 5),
                    g(self.p_upper_95, 5)
                )
            }
        } else if pvalue_mode {
            format!(
                "p-value of background: {} +/- {} (Significance = {} +/- {}, {} of {} toys)",
                g(self.p_value, 6),
                g(self.p_value_err, 5),
                g(self.significance, 6),
                g(self.significance_err, 5),
                self.k_tail,
                n
            )
        } else {
            format!(
                "Significance: {} +/- {} (p-value = {} +/- {}, {} of {} toys)",
                g(self.significance, 6),
                g(self.significance_err, 5),
                g(self.p_value, 6),
                g(self.p_value_err, 5),
                self.k_tail,
                n
            )
        }
    }

    /// Serialize to structured JSON (`TOY-09`: omits symmetric `significance_err` when `is_lower_bound`).
    pub fn to_json(&self) -> Value {
        json!({
            "q0_obs": self.q0_obs,
            "k_tail": self.k_tail,
            "n_toys": self.q0_toys.len(),
            "is_lower_bound": self.is_lower_bound,
            "p_value": self.p_value,
            "p_value_err": if self.is_lower_bound { Value::Null } else { json!(self.p_value_err) },
            "p_upper": self.p_upper,
            "p_upper_95": self.p_upper_95,
            "significance": self.significance,
            "significance_err": self.z_symmetric_err,
            "z_lower": self.z_lower,
            "z_lower_95": self.z_lower_95,
        })
    }
}

/// Compute toy-based frequentist discovery significance (`HybridNew --LHCmode LHC-significance`).
pub fn hybrid_new_significance(
    model: &Model,
    opts: &HybridNewOptions,
) -> Result<HybridSignificanceResult, String> {
    let ctx = "hybrid_new_significance";
    check_options(opts, ctx)?;
    if opts.use_importance_sampling {
        return significance_from_importance_sampling(model, opts);
    }
    let n_toys = opts.toys_per_point;
    if n_toys == 0 {
        return Err(format!("{ctx}: toys_per_point must be >= 1"));
    }
    let (lo, hi) = model.bounds[model.primary_poi()];
    if lo.is_nan() || hi.is_nan() || lo > hi || hi < 0.0 {
        return Err(format!(
            "{ctx}: invalid POI bounds [{}, {}]",
            g(lo, 6),
            g(hi, 6)
        ));
    }
    let opts = opts.clone().with_test_stat(TestStatKind::Mlz);
    let evaluator = PointEvaluator::new(model, &opts, Streams::Independent { seed: opts.seed })?;
    let q0_obs = evaluate_test_stat(&evaluator.fitted, TestStatKind::Mlz, 0.0)?;
    let tested = Tested {
        r: 0.0,
        q_obs: q0_obs,
    };
    let toys = evaluator.independent_toys(tested, &evaluator.state_b, STREAM, n_toys)?;
    if toys.failed > 0 {
        eprintln!(
            "combine: warning (HybridNew significance): {} of {n_toys} B-only toy fit(s) failed",
            toys.failed
        );
    }
    let q0_toys = toys.or_all_failed(|| format!("{ctx}: all {n_toys} B-only toy fits failed"))?;

    let n = q0_toys.len();
    let k_tail = count_tail(&q0_toys, q0_obs, TailDirection::Right);
    let p_value = k_tail as f64 / n as f64;
    let (p_lo, p_upper, p_value_err) = clopper_pearson_1sigma(k_tail, n);
    let p_upper_95 = if k_tail == 0 {
        (1.0 - 0.05_f64.powf(1.0 / n as f64)).min(1.0)
    } else if k_tail >= n {
        1.0
    } else {
        beta_quantile(k_tail as f64 + 1.0, n as f64 - k_tail as f64, 0.95).unwrap_or(1.0)
    };
    let z = p_to_z(p_value);
    let up = (p_to_z(p_lo.max(1e-16)) - z).abs();
    let down = (z - p_to_z(p_upper.min(1.0))).abs();
    let tail = TailEstimate {
        k_tail,
        p_value,
        p_value_err,
        p_upper,
        p_upper_95,
        significance: z,
        significance_err: up.max(down),
    };
    Ok(tail.into_result(q0_obs, q0_toys))
}

fn significance_from_importance_sampling(
    model: &Model,
    opts: &HybridNewOptions,
) -> Result<HybridSignificanceResult, String> {
    let config = ImportanceSamplingConfig {
        n_toys: opts.toys_per_point,
        toy_mode: opts.toy_mode,
        seed: opts.seed,
        fit_nuisances: opts.fit_nuisances,
        ..ImportanceSamplingConfig::default()
    };
    let found = hybrid_new_significance_importance(model, &config, &crate::quiet)?;
    let above = |n_sigma: f64| (found.p_value + n_sigma * found.p_value_err).clamp(0.0, 1.0);
    let tail = TailEstimate {
        k_tail: found.k_tail,
        p_value: found.p_value,
        p_value_err: found.p_value_err,
        p_upper: above(1.0),
        p_upper_95: above(1.959_963_984_540_054),
        significance: found.significance,
        significance_err: found.significance_err,
    };
    Ok(tail.into_result(found.q0_obs, Vec::new()))
}

/// What the toys say about the p-value. The significance is only used if there are toys in the tail.
struct TailEstimate {
    k_tail: usize,
    p_value: f64,
    p_value_err: f64,
    p_upper: f64,
    p_upper_95: f64,
    significance: f64,
    significance_err: f64,
}

impl TailEstimate {
    fn into_result(self, q0_obs: f64, q0_toys: Vec<f64>) -> HybridSignificanceResult {
        let z_lower = p_to_z(self.p_upper);
        let z_lower_95 = p_to_z(self.p_upper_95);
        // Without a toy in the tail there is only a lower limit, and no symmetric error (`TOY-09`): the legacy
        // `significance_err` then is the distance of the limits at 68 % and 95 %, which is positive and finite.
        let is_lower_bound = self.k_tail == 0;
        let (significance, z_symmetric_err, significance_err) = if is_lower_bound {
            (z_lower, None, (z_lower - z_lower_95).abs().max(1e-12))
        } else {
            let err = self.significance_err;
            (self.significance, Some(err), err)
        };
        HybridSignificanceResult {
            q0_obs,
            k_tail: self.k_tail,
            is_lower_bound,
            p_value: self.p_value,
            p_value_err: self.p_value_err,
            p_upper: self.p_upper,
            p_upper_95: self.p_upper_95,
            significance,
            z_lower,
            z_lower_95,
            z_symmetric_err,
            significance_err,
            q0_toys,
        }
    }
}
