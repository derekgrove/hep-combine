//! Massively parallel `HybridNew` frequentist / hybrid-Bayesian engine (`G2.07`, `G2.09`).
//!
//! Features:
//! - Parallel `rayon` evaluation of S+B and B-only toys with deterministic per-toy SplitMix64 seeds
//!   (bit-reproducible across any thread count).
//! - Combine `main` (`684754e`) **AND-convergence** defaults (`r_abs_acc = 0.0`, `r_rel_acc = 0.05`),
//!   eliminating Combine `v11.1.0`'s broken OR-stopping when $r \ll 1$.
//! - Exact `CLs` and `Pmu` exclusion rules (explicitly rejecting Combine's broken doc flag
//!   `"CLsplusb"`, per `IR-06`).
//! - Race-free JSON grid persistence (`save_grid` / `load_grid`), exact toy-pool merging
//!   (`merge_grids`), and `--expectedFromGrid` quantile extraction (fixing `HybridNew.cc:1235`'s
//!   out-of-bounds index bug).
//! - Discovery significance via `HybridNew` (`hybrid_new_significance`, `--LHCmode LHC-significance`).
//! - Production HTCondor & Slurm batch campaign generator (`generate_batch_script`, `G2.09`).

mod batch;
mod evaluate;
mod grid;
mod importance;
mod limit;
mod pairs;
mod root_grid;
mod significance;

use serde::Serialize;
use serde_json::{json, Map, Value};
use statrs::distribution::{Beta, ContinuousCDF};

use crate::backend::{Backend, EnsembleMonitor};
use crate::pyfmt::g;

use super::test_stats::{TailDirection, TestStatKind};
use super::{json_field, parse_f64_vec, ToyMode};
use importance::{Mixture, WeightedTail};

pub use batch::{generate_batch_script, BatchBackend, BatchBundle, BatchConfig};
pub use evaluate::{
    eval_hypo_test, eval_hypo_test_crn, eval_hypo_test_crn_with_sequence,
    eval_hypo_test_with_clb_refinement,
};
pub use grid::{limit_from_grid, load_grid, merge_grids, save_grid, HybridNewGrid};
pub use importance::{
    eval_hypo_test_importance, hybrid_new_significance_importance, ImportanceHypoTestPoint,
    ImportanceSampledSignificance,
};
pub use limit::{
    hybrid_new_limit, hybrid_new_limit_crn, hybrid_new_limit_crn_detailed, hybrid_new_limit_typed,
    is_converged, limit_accuracy, CrnHybridNewResult, HybridNewResult, StopReason,
};
pub use pairs::{compare_crn_pair, summarize_crn_grid, CrnPairSummary, CrnSummary};
pub use root_grid::load_grid_from_root;
pub use significance::{hybrid_new_significance, HybridSignificanceResult};

/// Discrete-model tie-breaking tolerance (matching Combine's `HybridNew::EPS` concept without
/// distorting continuous distributions: toys with `q_toy == q_obs` within floating-point rounding
/// are included in the tail).
pub(crate) const TAIL_EPS: f64 = 1e-9;

/// Exclusion rule used by `HybridNew` (`--rule CLs` or `--rule Pmu`; per Combine `IR-06`,
/// `--rule CLsplusb` is rejected by Combine and must not be silently accepted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HybridRule {
    /// Modified frequentist $\mathrm{CL}_s = p_\mu / (1 - p_b)$ (recommended LHC default).
    Cls,
    /// Pure frequentist S+B $p$-value $p_\mu \equiv \mathrm{CL}_{s+b}$ (`--rule Pmu`).
    Pmu,
}

impl HybridRule {
    /// Canonical Combine string (`"CLs"` or `"Pmu"`).
    pub fn as_str(self) -> &'static str {
        match self {
            HybridRule::Cls => "CLs",
            HybridRule::Pmu => "Pmu",
        }
    }

    /// Parse a `--rule` value, matching Combine's exact validation (`IR-06`).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cls" => Ok(HybridRule::Cls),
            "pmu" => Ok(HybridRule::Pmu),
            "clsplusb" => Err(
                "HybridNew: rule 'CLsplusb' is invalid in Combine (IR-06); use 'Pmu' instead"
                    .into(),
            ),
            _ => Err(format!(
                "HybridNew: unknown rule '{s}' (must be 'CLs' or 'Pmu')"
            )),
        }
    }
}

/// Configuration for [`eval_hypo_test`], [`hybrid_new_limit`], and [`hybrid_new_significance`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct HybridNewOptions {
    /// Test statistic (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub test_stat: TestStatKind,
    /// Toy generation prescription (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub toy_mode: ToyMode,
    /// Exclusion rule (`Cls` or `Pmu`).
    pub rule: HybridRule,
    /// Confidence level (default `0.95`, corresponding to $\alpha = 1 - \mathrm{CL} = 0.05$).
    pub cl: f64,
    /// Number of S+B toys thrown per hypothesis-test point (default `500`).
    pub toys_per_point: usize,
    /// Master RNG seed (default `123456`).
    pub seed: u64,
    /// Absolute accuracy requirement on `r` (`0.0` disables; Combine `main` `684754e` default `0.0`).
    pub r_abs_acc: f64,
    /// Relative accuracy requirement on `r` (`0.0` disables; Combine `main` `684754e` default `0.05`).
    pub r_rel_acc: f64,
    /// Target statistical error on `CLs`/`Pmu` near the crossing (`0.0` disables adaptive toy
    /// refinement; default `0.005`).
    pub cls_acc: f64,
    /// If `true`, throw as many B-only toys as S+B toys at every point; if `false`, throw
    /// `max(1, toys_per_point / 4)` B-only toys (upgraded automatically to `toys_per_point` when
    /// `expected_quantiles` is non-empty).
    pub full_b_toys: bool,
    /// Optional background-only expected limit quantiles to compute from the grid
    /// (e.g. `vec![0.025, 0.16, 0.5, 0.84, 0.975]`).
    pub expected_quantiles: Vec<f64>,
    /// Lower bound of POI search domain (default `0.0`).
    pub r_min: f64,
    /// Upper bound of POI search domain (default `20.0`).
    pub r_max: f64,
    /// Maximum adaptive root-finding iterations (default `30`).
    pub max_iters: usize,
    /// Use Common Random Numbers (CRN) coupled toy generation keyed only by `(seed, toy_index)`
    /// across candidate signal strengths (`REV-NUM-15`; default `false` for exact backward
    /// compatibility).
    pub use_crn: bool,
    /// Use Importance Sampling (exponential tilting with Owen–Zhou defensive mixture) for rare
    /// tails — resolving `CLb ≈ 0` deficit regimes in `eval_hypo_test` / `hybrid_new_limit` and
    /// $4\sigma$–$6\sigma$ discovery tails in `hybrid_new_significance` (`TOY-04`, `REV-NUM-15`;
    /// default `false` for exact backward compatibility).
    pub use_importance_sampling: bool,
    /// Profile nuisance parameters when evaluating the test statistic on data and toys
    /// (`--fitNuisances <0|1>`, default `true`). When `false`, all non-POI nuisances and active
    /// Barlow–Beeston-lite bin parameters are held fixed during test-statistic evaluation even
    /// when toys fluctuate nuisances (`--generateNuisances 1 --fitNuisances 0`).
    pub fit_nuisances: bool,
    /// Where the fits of the toys run (`--backend`, default [`Backend::Cpu`]).
    pub backend: Backend,
    /// Collects what a device did with the toys.
    pub monitor: EnsembleMonitor,
}

impl Default for HybridNewOptions {
    fn default() -> Self {
        HybridNewOptions {
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            toys_per_point: 500,
            seed: 123456,
            r_abs_acc: 0.0,
            r_rel_acc: 0.05,
            cls_acc: 0.005,
            full_b_toys: false,
            expected_quantiles: Vec::new(),
            r_min: 0.0,
            r_max: 20.0,
            max_iters: 30,
            use_crn: false,
            use_importance_sampling: false,
            fit_nuisances: true,
            backend: Backend::Cpu,
            monitor: EnsembleMonitor::default(),
        }
    }
}

impl HybridNewOptions {
    /// Enable or disable Common Random Numbers (CRN) coupled toy generation (`REV-NUM-15`).
    pub fn with_crn(mut self, use_crn: bool) -> Self {
        self.use_crn = use_crn;
        self
    }

    /// Enable or disable Importance Sampling for rare tail evaluation (`TOY-04`, `REV-NUM-15`).
    pub fn with_importance_sampling(mut self, use_importance_sampling: bool) -> Self {
        self.use_importance_sampling = use_importance_sampling;
        self
    }

    /// Enable or disable nuisance profiling in test-statistic evaluations (`--fitNuisances 0|1`).
    pub fn with_fit_nuisances(mut self, fit_nuisances: bool) -> Self {
        self.fit_nuisances = fit_nuisances;
        self
    }

    /// Select where the fits of the toys run (`--backend cpu|gpu|metal|cuda|reference`).
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Collect in `monitor` what a device does with the toys.
    pub fn with_monitor(mut self, monitor: &EnsembleMonitor) -> Self {
        self.monitor = monitor.clone();
        self
    }

    /// Select the exclusion rule (`HybridRule::Cls` or `HybridRule::Pmu`).
    pub fn with_rule(mut self, rule: HybridRule) -> Self {
        self.rule = rule;
        self
    }

    /// Select the test statistic (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub fn with_test_stat(mut self, test_stat: TestStatKind) -> Self {
        self.test_stat = test_stat;
        self
    }

    /// Select the toy generation prescription (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub fn with_toy_mode(mut self, toy_mode: ToyMode) -> Self {
        self.toy_mode = toy_mode;
        self
    }

    /// Set the confidence level in `(0, 1)`.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Set the number of S+B toys thrown per hypothesis-test point.
    pub fn with_toys_per_point(mut self, toys_per_point: usize) -> Self {
        self.toys_per_point = toys_per_point;
        self
    }

    /// Set the master deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set the absolute accuracy requirement on `r` (`0.0` disables).
    pub fn with_r_abs_acc(mut self, r_abs_acc: f64) -> Self {
        self.r_abs_acc = r_abs_acc;
        self
    }

    /// Set the relative accuracy requirement on `r` (`0.0` disables).
    pub fn with_r_rel_acc(mut self, r_rel_acc: f64) -> Self {
        self.r_rel_acc = r_rel_acc;
        self
    }

    /// Set the target statistical error on `CLs`/`Pmu` near the crossing (`0.0` disables).
    pub fn with_cls_acc(mut self, cls_acc: f64) -> Self {
        self.cls_acc = cls_acc;
        self
    }

    /// Throw as many B-only toys as S+B toys at every point.
    pub fn with_full_b_toys(mut self, full_b_toys: bool) -> Self {
        self.full_b_toys = full_b_toys;
        self
    }

    /// Set background-only expected limit quantiles to compute from the grid.
    pub fn with_expected_quantiles(mut self, expected_quantiles: Vec<f64>) -> Self {
        self.expected_quantiles = expected_quantiles;
        self
    }

    /// Set the lower bound of the POI search domain.
    pub fn with_r_min(mut self, r_min: f64) -> Self {
        self.r_min = r_min;
        self
    }

    /// Set the upper bound of the POI search domain.
    pub fn with_r_max(mut self, r_max: f64) -> Self {
        self.r_max = r_max;
        self
    }

    /// Set the maximum number of adaptive root-finding iterations.
    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    /// How many B-only toys belong to the S+B toys of a point.
    fn b_toys_per_point(&self) -> usize {
        let share = match self.rule {
            _ if self.full_b_toys || !self.expected_quantiles.is_empty() => 1,
            HybridRule::Cls => 4,
            HybridRule::Pmu => 10,
        };
        (self.toys_per_point / share).max(1)
    }

    /// Preset matching CMS Combine `--LHCmode LHC-limits`:
    /// `Frequentist` toys, `TestStatKind::Lhc` ($\tilde{q}_\mu$), `HybridRule::Cls`.
    pub fn lhc_limits() -> Self {
        HybridNewOptions {
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            ..HybridNewOptions::default()
        }
    }

    /// Preset matching CMS Combine `--LHCmode LHC-significance`:
    /// `Frequentist` toys, `TestStatKind::Mlz` ($q_0$), `HybridRule::Pmu`.
    pub fn lhc_significance() -> Self {
        HybridNewOptions {
            test_stat: TestStatKind::Mlz,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Pmu,
            ..HybridNewOptions::default()
        }
    }

    /// Preset matching CMS Combine `--LHCmode LHC-feldman-cousins` (`TOY-07`):
    /// `Frequentist` toys, `TestStatKind::Profile` (`PL`, non-negative profile likelihood
    /// including physical boundaries), and `HybridRule::Pmu` (pure frequentist $p_\mu$, not CLs).
    pub fn lhc_feldman_cousins() -> Self {
        HybridNewOptions {
            test_stat: TestStatKind::Profile,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Pmu,
            ..HybridNewOptions::default()
        }
    }
}

/// Hypothesis test evaluation at a single signal-strength point `r`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HypoTestPoint {
    /// Tested signal strength `r`.
    pub r: f64,
    /// Observed test statistic $q_{\mathrm{obs}}$ on data ($2\Delta\mathrm{NLL}$ scale).
    pub q_obs: f64,
    /// Toy test-statistic distribution under the S+B hypothesis ($\mu = r$).
    pub q_sb: Vec<f64>,
    /// Toy test-statistic distribution under the B-only hypothesis ($\mu = 0$).
    pub q_b: Vec<f64>,
    /// Optional importance-sampling weights paired with `q_sb` (`None` for unweighted toys).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w_sb: Option<Vec<f64>>,
    /// Optional importance-sampling weights paired with `q_b` (`None` for unweighted toys).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub w_b: Option<Vec<f64>>,
    /// $\mathrm{CL}_{s+b} = p_\mu$.
    pub clsb: f64,
    /// Standard error on $\mathrm{CL}_{s+b}$ (Clopper–Pearson for unweighted, Horvitz–Thompson for weighted).
    pub clsb_err: f64,
    /// $\mathrm{CL}_b = 1 - p_b$.
    pub clb: f64,
    /// Standard error on $\mathrm{CL}_b$ (Clopper–Pearson for unweighted, Horvitz–Thompson for weighted).
    pub clb_err: f64,
    /// $\mathrm{CL}_s = \mathrm{CL}_{s+b} / \mathrm{CL}_b$ (`f64::NAN` if $\mathrm{CL}_b = 0$,
    /// never silently `0.0`, per `TOY-01`; valid values are uncapped to match RooStats).
    pub cls: f64,
    /// Propagated error on $\mathrm{CL}_s$ (exact RooStats `HypoTestResult::CLsError` formula;
    /// `f64::NAN` when $\mathrm{CL}_b = 0$).
    pub cls_err: f64,
}

/// Configuration for [`hybrid_new_significance_importance`] (`REV-NUM-15`).
#[non_exhaustive]
#[derive(Debug, Clone, Serialize)]
pub struct ImportanceSamplingConfig {
    /// Total number of importance-sampled pseudo-experiments (default `2000`).
    pub n_toys: usize,
    /// Toy generation prescription (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub toy_mode: ToyMode,
    /// Master deterministic RNG seed (default `123456`).
    pub seed: u64,
    /// Optional explicit tilted proposal signal strength $\mu_{\mathrm{IS}} \ge 0$.
    /// When `None` (recommended default), automatically selects the saddle-point / MLE
    /// proposal $\mu_{\mathrm{IS}} = \max(0, \hat{r}_{\mathrm{obs}})$.
    pub mu_is: Option<f64>,
    /// Owen–Zhou defensive null mixture weight $\alpha \in [0, 0.9]$ (default `0.15`): draws
    /// $\lfloor \alpha N \rfloor$ stratified toys from the background-only null $P_0$ and the
    /// remainder from the tilted proposal $P_{\mathrm{tilt}}$, weighting every toy by the exact
    /// balance-heuristic ratio $w(\mathbf{x}) = P_0(\mathbf{x}) / [(1-\alpha)P_{\mathrm{tilt}}(\mathbf{x}) + \alpha P_0(\mathbf{x})]$.
    /// Bounds all weights by $1/\alpha$ so `mean_weight ≈ 1.0` with tiny variance even at $6\sigma$.
    /// Set to `0.0` for pure single-component tilted IS.
    pub defensive_fraction: f64,
    /// Minimum Kish effective sample size among tail hits below which `weight_degeneracy_warning`
    /// is raised (default `20.0`; degeneracy is also always flagged when `ess_tail < 10.0`).
    pub ess_min_warning: f64,
    /// Profile nuisance parameters when evaluating $q_0$ on data and toys (default `true`).
    pub fit_nuisances: bool,
}

impl Default for ImportanceSamplingConfig {
    fn default() -> Self {
        ImportanceSamplingConfig {
            n_toys: 2000,
            toy_mode: ToyMode::Frequentist,
            seed: 123456,
            mu_is: None,
            defensive_fraction: 0.15,
            ess_min_warning: 20.0,
            fit_nuisances: true,
        }
    }
}

impl ImportanceSamplingConfig {
    /// Set the total number of importance-sampled pseudo-experiments.
    pub fn with_n_toys(mut self, n_toys: usize) -> Self {
        self.n_toys = n_toys;
        self
    }

    /// Set the toy generation prescription.
    pub fn with_toy_mode(mut self, toy_mode: ToyMode) -> Self {
        self.toy_mode = toy_mode;
        self
    }

    /// Set the master deterministic RNG seed.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Set an explicit tilted proposal signal strength `mu_is >= 0`.
    pub fn with_mu_is(mut self, mu_is: Option<f64>) -> Self {
        self.mu_is = mu_is;
        self
    }

    /// Set the Owen–Zhou defensive null mixture weight in `[0, 0.9]`.
    pub fn with_defensive_fraction(mut self, defensive_fraction: f64) -> Self {
        self.defensive_fraction = defensive_fraction;
        self
    }

    /// Enable or disable nuisance profiling during $q_0$ evaluation.
    pub fn with_fit_nuisances(mut self, fit_nuisances: bool) -> Self {
        self.fit_nuisances = fit_nuisances;
        self
    }
}

impl HypoTestPoint {
    /// Build an unweighted [`HypoTestPoint`] from observed `q_obs` and toy samples `(q_sb, q_b)`
    /// under `tail`.
    pub fn from_samples(
        r: f64,
        q_obs: f64,
        q_sb: Vec<f64>,
        q_b: Vec<f64>,
        tail: TailDirection,
    ) -> Self {
        Self::from_toys(r, q_obs, (q_sb, None), (q_b, None), tail)
    }

    /// The point of S+B and B-only toys, each with its test statistics and importance weights, if it has some (`REV-02`).
    fn from_toys(
        r: f64,
        q_obs: f64,
        (q_sb, w_sb): (Vec<f64>, Option<Vec<f64>>),
        (q_b, w_b): (Vec<f64>, Option<Vec<f64>>),
        tail: TailDirection,
    ) -> Self {
        let mut point = HypoTestPoint {
            r,
            q_obs,
            q_sb,
            q_b,
            w_sb,
            w_b,
            clsb: 0.0,
            clsb_err: 0.0,
            clb: 0.0,
            clb_err: 0.0,
            cls: 0.0,
            cls_err: 0.0,
        };
        point.update(tail);
        point
    }

    /// Compute the p-values from the toys.
    fn update(&mut self, tail: TailDirection) {
        (
            self.clsb,
            self.clsb_err,
            self.clb,
            self.clb_err,
            self.cls,
            self.cls_err,
        ) = self.recompute_at_q(self.q_obs, tail);
    }

    /// Returns `true` when this point carries importance-sampling weights on either ensemble.
    pub fn is_weighted(&self) -> bool {
        self.w_sb.is_some() || self.w_b.is_some()
    }

    /// Recompute `(clsb, clsb_err, clb, clb_err, cls, cls_err)` at an arbitrary threshold `q_val`,
    /// using importance weights and Horvitz–Thompson variance whenever `w_sb`/`w_b` are present.
    pub fn recompute_at_q(
        &self,
        q_val: f64,
        tail: TailDirection,
    ) -> (f64, f64, f64, f64, f64, f64) {
        let clsb = tail_probability(&self.q_sb, self.w_sb.as_deref(), q_val, tail);
        let clb = tail_probability(&self.q_b, self.w_b.as_deref(), q_val, tail);
        let cls = cls_ratio(clsb, clb);
        (clsb.0, clsb.1, clb.0, clb.1, cls.0, cls.1)
    }

    /// Value and uncertainty of the exclusion metric (`CLs` or `Pmu`) at the observed `q_obs`.
    pub fn metric(&self, rule: HybridRule) -> (f64, f64) {
        match rule {
            HybridRule::Cls => (self.cls, self.cls_err),
            HybridRule::Pmu => (self.clsb, self.clsb_err),
        }
    }

    /// Raw (unweighted) count of B-only toys in the observed tail (`k_b`).
    /// For importance-weighted points, see [`Self::weighted_k_b`].
    pub fn k_b(&self, tail: TailDirection) -> usize {
        count_tail(&self.q_b, self.q_obs, tail)
    }

    /// Weighted tail sum of B-only toys in the observed tail ($\sum_{i \in \mathrm{tail}} w_{b,i}$,
    /// equal to `k_b() as f64` for unweighted points).
    pub fn weighted_k_b(&self, tail: TailDirection) -> f64 {
        match one_each(self.w_b.as_deref(), self.q_b.len()) {
            Some(weights) => (self.q_b.iter().zip(weights))
                .filter(|(&q, _)| is_in_tail(q, self.q_obs, tail))
                .map(|(_, weight)| weight)
                .sum(),
            None => self.k_b(tail) as f64,
        }
    }

    /// Expected `(metric, metric_err)` at background-only quantile `quantile` $\in [0, 1]$
    /// (Combine's `applyClsQuantile` algorithm, with OOB-safe clamping and exact importance-weight
    /// support when `w_sb`/`w_b` are present).
    pub fn expected_metric(
        &self,
        quantile: f64,
        rule: HybridRule,
        tail: TailDirection,
    ) -> Result<(f64, f64), String> {
        if !(0.0..=1.0).contains(&quantile) {
            return Err(format!(
                "expected_metric: quantile must be in [0, 1], got {quantile}"
            ));
        }
        if self.q_b.is_empty() || self.q_sb.is_empty() {
            return Err(format!(
                "expected_metric at r={}: empty toy distribution (n_sb={}, n_b={})",
                g(self.r, 5),
                self.q_sb.len(),
                self.q_b.len()
            ));
        }
        let sb = SortedToys::new(&self.q_sb, self.w_sb.as_deref(), tail);
        let b = SortedToys::new(&self.q_b, self.w_b.as_deref(), tail);
        let total = b.total_weight();
        if !(total > 0.0 && total.is_finite()) {
            return Err(format!(
                "expected_metric at r={}: B-only toy weights sum to {total}",
                g(self.r, 5)
            ));
        }

        // The metric if a B-only toy were the data, for each of them: small for downward fluctuations, which are the
        // low quantiles of the limit.
        let mut outcomes: Vec<(f64, f64, f64)> = (b.toys.iter())
            .filter(|(_, weight)| weight.is_finite() && *weight > 0.0)
            .map(|&(q, weight)| {
                let (clsb, clb) = (sb.tail_probability(q), b.tail_probability(q));
                let metric = match rule {
                    HybridRule::Cls if clb > 0.0 => clsb / clb,
                    HybridRule::Cls => f64::NAN,
                    HybridRule::Pmu => clsb,
                };
                (metric, q, weight)
            })
            .collect();
        outcomes.sort_by(|a, b| a.0.total_cmp(&b.0));

        // The first toy above the quantile; without weights the one at `floor(quantile * n)`, or the last one.
        let mut below = 0.0;
        let at_quantile = outcomes.iter().find(|(_, _, weight)| {
            below += weight;
            below > quantile * total
        });
        let Some(&(_, q, _)) = at_quantile.or(outcomes.last()) else {
            return Err(format!(
                "expected_metric at r={}: no positive-weight B-only toys",
                g(self.r, 5)
            ));
        };
        let (clsb, clsb_err, _, _, cls, cls_err) = self.recompute_at_q(q, tail);
        Ok(match rule {
            HybridRule::Cls => (cls, cls_err),
            HybridRule::Pmu => (clsb, clsb_err),
        })
    }

    /// Serialize this point to JSON (including `w_sb`/`w_b` when weighted).
    pub fn to_json(&self) -> Value {
        json!(self)
    }

    /// Deserialize a point from JSON (preserving importance weights `w_sb`/`w_b` when present,
    /// backward-compatible with unweighted JSON where those keys are omitted).
    pub fn from_json(value: &Value, tail: TailDirection) -> Result<Self, String> {
        let ctx = "HypoTestPoint";
        let obj = value
            .as_object()
            .ok_or_else(|| format!("{ctx}: expected JSON object"))?;
        let r = json_field(obj, "r", ctx, Value::as_f64)?;
        let q_obs = json_field(obj, "q_obs", ctx, Value::as_f64)?;
        let q_sb = parse_f64_vec(obj, "q_sb", ctx)?;
        let q_b = parse_f64_vec(obj, "q_b", ctx)?;
        let w_sb = weights_from_json(obj, "sb", q_sb.len(), "S+B")?;
        let w_b = weights_from_json(obj, "b", q_b.len(), "B-only")?;
        Ok(Self::from_toys(r, q_obs, (q_sb, w_sb), (q_b, w_b), tail))
    }
}

/// The importance weights of the `n` toys of hypothesis `key` (`name` in messages), if a JSON point has some.
fn weights_from_json(
    obj: &Map<String, Value>,
    key: &str,
    n: usize,
    name: &str,
) -> Result<Option<Vec<f64>>, String> {
    let field = format!("w_{key}");
    if obj.get(&field).is_none_or(Value::is_null) {
        return Ok(None);
    }
    let weights = parse_f64_vec(obj, &field, "HypoTestPoint")?;
    if weights.len() != n {
        return Err(format!(
            "HypoTestPoint: {field} length ({}) != q_{key} length ({n})",
            weights.len()
        ));
    }
    if let Some(bad) = weights.iter().find(|&&w| !w.is_finite() || w < 0.0) {
        return Err(format!(
            "HypoTestPoint: invalid {name} importance weight {bad} (must be finite and >= 0)"
        ));
    }
    Ok(Some(weights))
}

/// Toys in the order of their test statistics.
struct SortedToys {
    /// The test statistic and the weight of each.
    toys: Vec<(f64, f64)>,
    /// The weight of the tail that begins at each toy, or that ends before it, summed from the far end of the tail, where
    /// the weights are not lost in the sum of the others.
    tail_weight: Vec<f64>,
    tail: TailDirection,
}

impl SortedToys {
    fn new(q: &[f64], weights: Option<&[f64]>, tail: TailDirection) -> Self {
        let n = q.len();
        let weight = |i: usize| one_each(weights, n).map_or(1.0, |w| w[i]);
        let mut toys: Vec<(f64, f64)> = (0..n).map(|i| (q[i], weight(i))).collect();
        toys.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut tail_weight = vec![0.0; n + 1];
        match tail {
            TailDirection::Right => {
                for i in (0..n).rev() {
                    tail_weight[i] = tail_weight[i + 1] + toys[i].1;
                }
            }
            TailDirection::Left => {
                for i in 0..n {
                    tail_weight[i + 1] = tail_weight[i] + toys[i].1;
                }
            }
        }
        SortedToys {
            toys,
            tail_weight,
            tail,
        }
    }

    fn total_weight(&self) -> f64 {
        match self.tail {
            TailDirection::Right => self.tail_weight[0],
            TailDirection::Left => self.tail_weight[self.toys.len()],
        }
    }

    /// The probability of the tail from `q_obs`.
    fn tail_probability(&self, q_obs: f64) -> f64 {
        let edge = self.toys.partition_point(|&(q, _)| match self.tail {
            TailDirection::Right => q < q_obs - TAIL_EPS,
            TailDirection::Left => q <= q_obs + TAIL_EPS,
        });
        (self.tail_weight[edge] / self.toys.len() as f64).min(1.0)
    }
}

/// Exact 1-sigma (68.27% CL) Clopper–Pearson binomial confidence interval `(p_lo, p_hi, err)`
/// for `k` surviving toys out of `n` total toys (`REV-STAT-05`).
///
/// - `k == 0`: one-sided 68.27% upper bound `p_hi = 1 - alpha^(1/n)` (`alpha = 2 * Phi(-1) ≈ 0.3173105`),
///   `p_lo = 0.0`, `err = p_hi > 0` (never collapses to `0`).
/// - `k == n`: symmetric lower bound `p_lo = alpha^(1/n)`, `p_hi = 1.0`, `err = 1.0 - p_lo > 0`.
/// - `0 < k < n`: exact Beta-quantile two-sided 68.27% interval with `err = 0.5 * (p_hi - p_lo)`.
pub(super) fn clopper_pearson_1sigma(k: usize, n: usize) -> (f64, f64, f64) {
    if n == 0 {
        return (0.0, 1.0, 0.0);
    }
    const ALPHA_1SIGMA: f64 = 0.317_310_507_862_914_15; // 1 - erf(1 / sqrt(2))
    let nf = n as f64;
    if k == 0 {
        let p_hi = 1.0 - ALPHA_1SIGMA.powf(1.0 / nf);
        return (0.0, p_hi, p_hi);
    }
    if k >= n {
        let p_lo = ALPHA_1SIGMA.powf(1.0 / nf);
        return (p_lo, 1.0, 1.0 - p_lo);
    }
    let kf = k as f64;
    let p_lo = beta_quantile(kf, nf - kf + 1.0, 0.5 * ALPHA_1SIGMA).unwrap_or(0.0);
    let p_hi = beta_quantile(kf + 1.0, nf - kf, 1.0 - 0.5 * ALPHA_1SIGMA).unwrap_or(1.0);
    (p_lo, p_hi, 0.5 * (p_hi - p_lo))
}

fn beta_quantile(a: f64, b: f64, p: f64) -> Option<f64> {
    Beta::new(a, b).ok().map(|beta| beta.inverse_cdf(p))
}

/// Whether the statistic `q` of a toy is as extreme as the observed one.
fn is_in_tail(q: f64, q_obs: f64, tail: TailDirection) -> bool {
    match tail {
        TailDirection::Right => q >= q_obs - TAIL_EPS,
        TailDirection::Left => q <= q_obs + TAIL_EPS,
    }
}

/// Count toys in the extreme tail relative to `q_obs`.
fn count_tail(samples: &[f64], q_obs: f64, tail: TailDirection) -> usize {
    let in_tail = samples.iter().filter(|&&q| is_in_tail(q, q_obs, tail));
    in_tail.count()
}

/// 1 for each toy in the tail, 0 for the others.
pub(super) fn tail_indicators(samples: &[f64], q_obs: f64, tail: TailDirection) -> Vec<f64> {
    let indicator = |&q: &f64| f64::from(u8::from(is_in_tail(q, q_obs, tail)));
    samples.iter().map(indicator).collect()
}

/// The importance weights of `n` toys, unless there are none.
fn one_each(weights: Option<&[f64]>, n: usize) -> Option<&[f64]> {
    weights.filter(|w| w.len() == n)
}

/// The probability of the tail from `q_obs` and its uncertainty: from the number of toys there with the Clopper–Pearson
/// interval, which is never 0 for 0 or all toys, or from their importance weights.
fn tail_probability(
    samples: &[f64],
    weights: Option<&[f64]>,
    q_obs: f64,
    tail: TailDirection,
) -> (f64, f64) {
    let n = samples.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if let Some(weights) = one_each(weights, n) {
        let in_tail = samples.iter().map(|&q| is_in_tail(q, q_obs, tail));
        let estimate = WeightedTail::new(weights, in_tail, &Mixture::only_proposal(n));
        return (estimate.p, estimate.p_err);
    }
    let k = count_tail(samples, q_obs, tail);
    let (_, _, err) = clopper_pearson_1sigma(k, n);
    (k as f64 / n as f64, err)
}

/// `CLs = CLs+b / CLb` and its uncertainty (`HypoTestResult::CLsError` of RooStats) from both values with theirs.
///
/// `NaN` for `CLb = 0`, and never 0, which would make a downward fluctuation of the data an exclusion (`TOY-01`). A ratio
/// above 1 stays as it is, as in RooStats.
fn cls_ratio((clsb, clsb_err): (f64, f64), (clb, clb_err): (f64, f64)) -> (f64, f64) {
    if clb > 0.0 {
        let cls = clsb / clb;
        let err = (clsb_err * clsb_err + (cls * clb_err).powi(2)).sqrt() / clb;
        (cls, err)
    } else {
        (f64::NAN, f64::NAN)
    }
}
