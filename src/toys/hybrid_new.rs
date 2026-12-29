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

use std::path::Path;

use hep_root::file::{latest_cycles, Key as RootKey};
use hep_root::roofit::HypoTestResult as RootHypoTestResult;
use hep_root::{LocalFile, RootFile};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use statrs::distribution::{Beta, ContinuousCDF};

use crate::error::{EngineError, EngineResult};
use crate::fit::Rng;
use crate::model::Model;
use crate::pyfmt::g;
use crate::stats::{self, norm_isf};

use super::test_stats::{
    evaluate_best_fit_poi, evaluate_test_stat, evaluate_test_stat_with_hint_and_metric,
    TailDirection, TestStatKind,
};
use super::{
    bifur_gauss_log_pdf_ratio, derive_toy_seed, parse_f64_vec, poisson_log_pmf_ratio, CrnSequence,
    CrnShiftTable, CrnSlotMap, OtherPoisPolicy, ToyDataset, ToyGeneratorState, ToyMode,
};

/// Cache of previously prepared conditional fits `(r, cond_point)` so each new signal strength
/// warm-starts [`ToyGeneratorState::prepare_with_start`] from the nearest evaluated `r` (`TOY-14`).
struct PreparedStartCache {
    entries: Vec<(f64, Vec<f64>)>,
}

impl PreparedStartCache {
    fn new(r0: f64, pt0: Vec<f64>) -> Self {
        PreparedStartCache {
            entries: vec![(r0, pt0)],
        }
    }

    fn nearest(&self, r: f64) -> Option<&[f64]> {
        self.entries
            .iter()
            .min_by(|(ra, _), (rb, _)| (ra - r).abs().total_cmp(&(rb - r).abs()))
            .map(|(_, pt)| pt.as_slice())
    }

    fn record(&mut self, r: f64, pt: &[f64]) {
        if !self.entries.iter().any(|(rx, _)| (rx - r).abs() <= 1e-12) {
            self.entries.push((r, pt.to_vec()));
        }
    }
}

/// Schema identifier stored in saved HybridNew grid JSON files.
pub const GRID_FORMAT: &str = "hep_combine_hybrid_grid_v1";
const LEGACY_GRID_FORMAT: &str = "combine_fit_hybrid_grid_v1";

/// Discrete-model tie-breaking tolerance (matching Combine's `HybridNew::EPS` concept without
/// distorting continuous distributions: toys with `q_toy == q_obs` within floating-point rounding
/// are included in the tail).
const TAIL_EPS: f64 = 1e-9;

/// Minimum background-only tail count required before accepting a `CLs = CLs+b / CLb` denominator
/// during adaptive evaluation (`TOY-01`).
const MIN_CLB_TAIL_COUNT: usize = 5;

/// Hard cap on adaptively generated B-only toys per point when resolving extreme data deficits
/// (`TOY-01`).
const MAX_ADAPTIVE_B_TOYS: usize = 20_000;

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
#[derive(Debug, Clone, PartialEq)]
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
    pub w_sb: Option<Vec<f64>>,
    /// Optional importance-sampling weights paired with `q_b` (`None` for unweighted toys).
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
        let (clsb, clsb_err, clb, clb_err, cls, cls_err) =
            compute_cls_stats(q_obs, &q_sb, &q_b, tail);
        HypoTestPoint {
            r,
            q_obs,
            q_sb,
            q_b,
            w_sb: None,
            w_b: None,
            clsb,
            clsb_err,
            clb,
            clb_err,
            cls,
            cls_err,
        }
    }

    /// Build a [`HypoTestPoint`] from observed `q_obs`, toy samples `(q_sb, q_b)`, and optional
    /// importance-sampling weights `(w_sb, w_b)` under `tail` (`REV-02`).
    pub fn from_weighted_samples(
        r: f64,
        q_obs: f64,
        q_sb: Vec<f64>,
        w_sb: Option<Vec<f64>>,
        q_b: Vec<f64>,
        w_b: Option<Vec<f64>>,
        tail: TailDirection,
    ) -> Result<Self, String> {
        if let Some(ref w) = w_sb {
            if w.len() != q_sb.len() {
                return Err(format!(
                    "HypoTestPoint: w_sb length ({}) != q_sb length ({})",
                    w.len(),
                    q_sb.len()
                ));
            }
            if let Some(bad) = w.iter().find(|&&v| !v.is_finite() || v < 0.0) {
                return Err(format!(
                    "HypoTestPoint: invalid S+B importance weight {bad} (must be finite and >= 0)"
                ));
            }
        }
        if let Some(ref w) = w_b {
            if w.len() != q_b.len() {
                return Err(format!(
                    "HypoTestPoint: w_b length ({}) != q_b length ({})",
                    w.len(),
                    q_b.len()
                ));
            }
            if let Some(bad) = w.iter().find(|&&v| !v.is_finite() || v < 0.0) {
                return Err(format!(
                    "HypoTestPoint: invalid B-only importance weight {bad} (must be finite and >= 0)"
                ));
            }
        }
        let (clsb, clsb_err, clb, clb_err, cls, cls_err) =
            compute_cls_stats_weighted(q_obs, &q_sb, w_sb.as_deref(), &q_b, w_b.as_deref(), tail);
        Ok(HypoTestPoint {
            r,
            q_obs,
            q_sb,
            q_b,
            w_sb,
            w_b,
            clsb,
            clsb_err,
            clb,
            clb_err,
            cls,
            cls_err,
        })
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
        compute_cls_stats_weighted(
            q_val,
            &self.q_sb,
            self.w_sb.as_deref(),
            &self.q_b,
            self.w_b.as_deref(),
            tail,
        )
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

    /// Raw (unweighted) count of S+B toys in the observed tail (`k_sb`).
    /// For importance-weighted points, see [`Self::weighted_k_sb`].
    pub fn k_sb(&self, tail: TailDirection) -> usize {
        count_tail(&self.q_sb, self.q_obs, tail)
    }

    /// Weighted tail sum of B-only toys in the observed tail ($\sum_{i \in \mathrm{tail}} w_{b,i}$,
    /// equal to `k_b() as f64` for unweighted points).
    pub fn weighted_k_b(&self, tail: TailDirection) -> f64 {
        weighted_tail_sum(&self.q_b, self.w_b.as_deref(), self.q_obs, tail)
    }

    /// Weighted tail sum of S+B toys in the observed tail ($\sum_{i \in \mathrm{tail}} w_{sb,i}$,
    /// equal to `k_sb() as f64` for unweighted points).
    pub fn weighted_k_sb(&self, tail: TailDirection) -> f64 {
        weighted_tail_sum(&self.q_sb, self.w_sb.as_deref(), self.q_obs, tail)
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
        if !(0.0..=1.0).contains(&quantile) || !quantile.is_finite() {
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

        let sb_len = self.q_sb.len();
        let b_len = self.q_b.len();
        let mut sb_sorted: Vec<(f64, f64)> = match self.w_sb.as_deref() {
            Some(w) if w.len() == sb_len => {
                self.q_sb.iter().copied().zip(w.iter().copied()).collect()
            }
            _ => self.q_sb.iter().copied().map(|q| (q, 1.0)).collect(),
        };
        let mut b_sorted: Vec<(f64, f64)> = match self.w_b.as_deref() {
            Some(w) if w.len() == b_len => {
                self.q_b.iter().copied().zip(w.iter().copied()).collect()
            }
            _ => self.q_b.iter().copied().map(|q| (q, 1.0)).collect(),
        };
        sb_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
        b_sorted.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Build exact directional cumulative weight tables (suffix for Right, prefix for Left)
        // so tail sums never suffer catastrophic subtraction cancellation.
        let (cum_sb, cum_b, total_w_b) = match tail {
            TailDirection::Right => {
                let mut suff_sb = vec![0.0_f64; sb_len + 1];
                for i in (0..sb_len).rev() {
                    suff_sb[i] = suff_sb[i + 1] + sb_sorted[i].1;
                }
                let mut suff_b = vec![0.0_f64; b_len + 1];
                for i in (0..b_len).rev() {
                    suff_b[i] = suff_b[i + 1] + b_sorted[i].1;
                }
                let tot_b = suff_b[0];
                (suff_sb, suff_b, tot_b)
            }
            TailDirection::Left => {
                let mut pref_sb = vec![0.0_f64; sb_len + 1];
                for i in 0..sb_len {
                    pref_sb[i + 1] = pref_sb[i] + sb_sorted[i].1;
                }
                let mut pref_b = vec![0.0_f64; b_len + 1];
                for i in 0..b_len {
                    pref_b[i + 1] = pref_b[i] + b_sorted[i].1;
                }
                let tot_b = pref_b[b_len];
                (pref_sb, pref_b, tot_b)
            }
        };

        if !(total_w_b > 0.0 && total_w_b.is_finite()) {
            return Err(format!(
                "expected_metric at r={}: B-only toy weights sum to {total_w_b}",
                g(self.r, 5)
            ));
        }

        let n_sb = sb_len as f64;
        let n_b = b_len as f64;

        // Evaluate (metric, q_thresh, b_weight) at every positive-weight B-only toy in O((N_sb + N_b) log N_sb).
        let mut triples: Vec<(f64, f64, f64)> = Vec::with_capacity(b_len);
        for &(qb, wb) in &b_sorted {
            if !wb.is_finite() || wb <= 0.0 {
                continue;
            }
            let (sum_w_sb, sum_w_b) = match tail {
                TailDirection::Right => {
                    let cut = qb - TAIL_EPS;
                    let idx_sb = sb_sorted.partition_point(|&(v, _)| v < cut);
                    let idx_b = b_sorted.partition_point(|&(v, _)| v < cut);
                    (cum_sb[idx_sb], cum_b[idx_b])
                }
                TailDirection::Left => {
                    let cut = qb + TAIL_EPS;
                    let idx_sb = sb_sorted.partition_point(|&(v, _)| v <= cut);
                    let idx_b = b_sorted.partition_point(|&(v, _)| v <= cut);
                    (cum_sb[idx_sb], cum_b[idx_b])
                }
            };
            let p_sb = (sum_w_sb / n_sb).min(1.0);
            let p_b = (sum_w_b / n_b).min(1.0);
            let val = match rule {
                HybridRule::Cls => {
                    if p_b > 0.0 {
                        p_sb / p_b
                    } else {
                        f64::NAN
                    }
                }
                HybridRule::Pmu => p_sb,
            };
            triples.push((val, qb, wb));
        }
        if triples.is_empty() {
            return Err(format!(
                "expected_metric at r={}: no positive-weight B-only toys",
                g(self.r, 5)
            ));
        }

        // Sort ascending by CLs/Pmu: low quantile (e.g. 0.025 = -2 sigma) has small CLs -> lower r limit,
        // high quantile (e.g. 0.975 = +2 sigma) has large CLs -> higher r limit.
        triples.sort_by(|a, b| a.0.total_cmp(&b.0));

        // OOB-safe weighted quantile index (matches unweighted `floor(q * N).min(N - 1)` when all w = 1).
        let target_w = quantile * total_w_b;
        let mut cum_w = 0.0_f64;
        let mut idx = triples.len() - 1;
        for (i, &(_, _, wb)) in triples.iter().enumerate() {
            cum_w += wb;
            if cum_w > target_w {
                idx = i;
                break;
            }
        }
        let q_at_quantile = triples[idx].1;
        let (clsb, clsb_err, _clb, _clb_err, cls, cls_err) =
            self.recompute_at_q(q_at_quantile, tail);
        Ok(match rule {
            HybridRule::Cls => (cls, cls_err),
            HybridRule::Pmu => (clsb, clsb_err),
        })
    }

    /// Serialize this point to JSON (including `w_sb`/`w_b` when weighted).
    pub fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("r".into(), json!(self.r));
        map.insert("q_obs".into(), json!(self.q_obs));
        map.insert("q_sb".into(), json!(self.q_sb));
        map.insert("q_b".into(), json!(self.q_b));
        if let Some(ref w_sb) = self.w_sb {
            map.insert("w_sb".into(), json!(w_sb));
        }
        if let Some(ref w_b) = self.w_b {
            map.insert("w_b".into(), json!(w_b));
        }
        map.insert("clsb".into(), json!(self.clsb));
        map.insert("clsb_err".into(), json!(self.clsb_err));
        map.insert("clb".into(), json!(self.clb));
        map.insert("clb_err".into(), json!(self.clb_err));
        map.insert("cls".into(), json!(self.cls));
        map.insert("cls_err".into(), json!(self.cls_err));
        Value::Object(map)
    }

    /// Deserialize a point from JSON (preserving importance weights `w_sb`/`w_b` when present,
    /// backward-compatible with unweighted JSON where those keys are omitted).
    pub fn from_json(value: &Value, tail: TailDirection) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "HypoTestPoint: expected JSON object".to_string())?;
        let r = obj
            .get("r")
            .and_then(Value::as_f64)
            .ok_or_else(|| "HypoTestPoint: missing or invalid 'r'".to_string())?;
        let q_obs = obj
            .get("q_obs")
            .and_then(Value::as_f64)
            .ok_or_else(|| "HypoTestPoint: missing or invalid 'q_obs'".to_string())?;
        let q_sb = parse_f64_vec(obj, "q_sb", "HypoTestPoint")?;
        let q_b = parse_f64_vec(obj, "q_b", "HypoTestPoint")?;
        let w_sb = match obj.get("w_sb") {
            None | Some(Value::Null) => None,
            Some(_) => Some(parse_f64_vec(obj, "w_sb", "HypoTestPoint")?),
        };
        let w_b = match obj.get("w_b") {
            None | Some(Value::Null) => None,
            Some(_) => Some(parse_f64_vec(obj, "w_b", "HypoTestPoint")?),
        };
        HypoTestPoint::from_weighted_samples(r, q_obs, q_sb, w_sb, q_b, w_b, tail)
    }
}

/// Exact 1-sigma (68.27% CL) Clopper–Pearson binomial confidence interval `(p_lo, p_hi, err)`
/// for `k` surviving toys out of `n` total toys (`REV-STAT-05`).
///
/// - `k == 0`: one-sided 68.27% upper bound `p_hi = 1 - alpha^(1/n)` (`alpha = 2 * Phi(-1) ≈ 0.3173105`),
///   `p_lo = 0.0`, `err = p_hi > 0` (never collapses to `0`).
/// - `k == n`: symmetric lower bound `p_lo = alpha^(1/n)`, `p_hi = 1.0`, `err = 1.0 - p_lo > 0`.
/// - `0 < k < n`: exact Beta-quantile two-sided 68.27% interval with `err = 0.5 * (p_hi - p_lo)`.
pub(crate) fn clopper_pearson_1sigma(k: usize, n: usize) -> (f64, f64, f64) {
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
    let p_lo = Beta::new(kf, nf - kf + 1.0)
        .map(|b| b.inverse_cdf(0.5 * ALPHA_1SIGMA))
        .unwrap_or(0.0);
    let p_hi = Beta::new(kf + 1.0, nf - kf)
        .map(|b| b.inverse_cdf(1.0 - 0.5 * ALPHA_1SIGMA))
        .unwrap_or(1.0);
    let err = 0.5 * (p_hi - p_lo);
    (p_lo, p_hi, err)
}

/// Count toys in the extreme tail relative to `q_obs`.
fn count_tail(samples: &[f64], q_obs: f64, tail: TailDirection) -> usize {
    match tail {
        TailDirection::Right => samples.iter().filter(|&&q| q >= q_obs - TAIL_EPS).count(),
        TailDirection::Left => samples.iter().filter(|&&q| q <= q_obs + TAIL_EPS).count(),
    }
}

/// Weighted sum of toys in the extreme tail relative to `q_obs` (`count_tail` when unweighted).
fn weighted_tail_sum(
    samples: &[f64],
    weights: Option<&[f64]>,
    q_obs: f64,
    tail: TailDirection,
) -> f64 {
    match weights {
        Some(w) if w.len() == samples.len() => samples
            .iter()
            .zip(w.iter())
            .filter(|&(&q, _)| match tail {
                TailDirection::Right => q >= q_obs - TAIL_EPS,
                TailDirection::Left => q <= q_obs + TAIL_EPS,
            })
            .map(|(_, &wi)| wi)
            .sum(),
        _ => count_tail(samples, q_obs, tail) as f64,
    }
}

/// Compute tail probability and standard error for a single (optionally weighted) toy ensemble.
///
/// - Unweighted (`weights == None`): exact Clopper–Pearson 1-sigma binomial uncertainty.
/// - Weighted (`weights == Some(w)`): unbiased importance-sampling tail estimator
///   $\hat{p} = \min(1, \frac{1}{N} \sum_{i \in \mathrm{tail}} w_i)$ and Horvitz–Thompson
///   standard error $\sqrt{\widehat{\mathrm{Var}}(y) / N}$ where $y_i = w_i \mathbf{1}_{i \in \mathrm{tail}}$.
fn compute_weighted_tail_stats(
    samples: &[f64],
    weights: Option<&[f64]>,
    q_thresh: f64,
    tail: TailDirection,
) -> (f64, f64) {
    let n = samples.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let Some(w) = weights.filter(|w| w.len() == n) else {
        let k = count_tail(samples, q_thresh, tail);
        let p = k as f64 / n as f64;
        let (_, _, err) = clopper_pearson_1sigma(k, n);
        return (p, err);
    };
    let nf = n as f64;
    let mut k_tail = 0usize;
    let mut sum_w_tail = 0.0_f64;
    let mut sum_w2_tail = 0.0_f64;
    let mut max_w_all = 0.0_f64;
    let mut y = Vec::with_capacity(n);
    for (&q, &wi) in samples.iter().zip(w.iter()) {
        if wi > max_w_all {
            max_w_all = wi;
        }
        let in_tail = match tail {
            TailDirection::Right => q >= q_thresh - TAIL_EPS,
            TailDirection::Left => q <= q_thresh + TAIL_EPS,
        };
        if in_tail {
            k_tail += 1;
            sum_w_tail += wi;
            sum_w2_tail += wi * wi;
            y.push(wi);
        } else {
            y.push(0.0);
        }
    }
    let p_hat = (sum_w_tail / nf).min(1.0);
    let (_, var_y) = sample_mean_and_var(&y);
    let var_p = var_y / nf;
    let p_err = if n >= 2 && var_p > 0.0 && var_p.is_finite() {
        var_p.sqrt()
    } else if k_tail == 0 {
        let cp_zero = 1.0 - (1.0 - 0.682_689_492_137_086_f64).powf(1.0 / nf);
        (cp_zero * max_w_all.max(1.0)).min(1.0)
    } else if k_tail < n && sum_w2_tail > 0.0 {
        (sum_w2_tail / (nf * nf)).sqrt()
    } else {
        0.0
    };
    (p_hat, p_err)
}

/// Compute `(clsb, clsb_err, clb, clb_err, cls, cls_err)` at threshold `q_obs` for optionally
/// importance-weighted S+B and B-only toy ensembles (`REV-02`).
pub(crate) fn compute_cls_stats_weighted(
    q_obs: f64,
    q_sb: &[f64],
    w_sb: Option<&[f64]>,
    q_b: &[f64],
    w_b: Option<&[f64]>,
    tail: TailDirection,
) -> (f64, f64, f64, f64, f64, f64) {
    if w_sb.is_none() && w_b.is_none() {
        return compute_cls_stats(q_obs, q_sb, q_b, tail);
    }
    let (clsb, clsb_err) = compute_weighted_tail_stats(q_sb, w_sb, q_obs, tail);
    let (clb, clb_err) = compute_weighted_tail_stats(q_b, w_b, q_obs, tail);
    let (cls, cls_err) = if clb > 0.0 && clb.is_finite() {
        let cls = clsb / clb;
        let err = (clsb_err * clsb_err + (cls * clb_err).powi(2)).sqrt() / clb;
        (cls, err)
    } else {
        (f64::NAN, f64::NAN)
    };
    (clsb, clsb_err, clb, clb_err, cls, cls_err)
}

/// Concatenate optional importance-weight vectors across two merged toy ensembles at the same `r`.
///
/// Each job's likelihood-ratio weights $w_i = p(x_i)/q_{\mathrm{job}}(x_i)$ satisfy
/// $\mathbb{E}[w_i \mathbf{1}_A(x_i)] = P(A)$, so concatenating raw weights across jobs of sizes
/// $N_1, N_2$ produces the exact unbiased pooled estimator
/// $\frac{1}{N_1+N_2}(\sum w^{(1)}\mathbf{1}_A + \sum w^{(2)}\mathbf{1}_A)$.
/// If one job is unweighted (`None`) and the other is weighted (`Some`), the unweighted samples
/// receive unit weight `1.0`.
fn merge_optional_weights(
    existing_w: Option<Vec<f64>>,
    existing_len: usize,
    incoming_w: Option<Vec<f64>>,
    incoming_len: usize,
) -> Option<Vec<f64>> {
    match (existing_w, incoming_w) {
        (None, None) => None,
        (Some(mut ew), Some(iw)) => {
            ew.extend(iw);
            Some(ew)
        }
        (Some(mut ew), None) => {
            ew.extend(std::iter::repeat_n(1.0, incoming_len));
            Some(ew)
        }
        (None, Some(iw)) => {
            let mut merged = Vec::with_capacity(existing_len + incoming_len);
            merged.extend(std::iter::repeat_n(1.0, existing_len));
            merged.extend(iw);
            Some(merged)
        }
    }
}

/// Compute exact `(clsb, clsb_err, clb, clb_err, cls, cls_err)` directly from tail counts
/// `(k_sb, n_sb, k_b, n_b)` without cloning or rescanning toy vectors across adaptive batches.
fn compute_cls_stats_from_counts(
    k_sb: usize,
    n_sb: usize,
    k_b: usize,
    n_b: usize,
) -> (f64, f64, f64, f64, f64, f64) {
    let tail_frac = |k: usize, n: usize| -> (f64, f64) {
        if n == 0 {
            return (0.0, 0.0);
        }
        let p = k as f64 / n as f64;
        let (_, _, err) = clopper_pearson_1sigma(k, n);
        (p, err)
    };

    let (clsb, clsb_err) = tail_frac(k_sb, n_sb);
    let (clb, clb_err) = tail_frac(k_b, n_b);
    let (cls, cls_err) = if clb > 0.0 {
        let cls = clsb / clb;
        let err = (clsb_err * clsb_err + (cls * clb_err).powi(2)).sqrt() / clb;
        (cls, err)
    } else {
        (f64::NAN, f64::NAN)
    };
    (clsb, clsb_err, clb, clb_err, cls, cls_err)
}

/// Compute exact `(clsb, clsb_err, clb, clb_err, cls, cls_err)` at threshold `q_obs`, using exact
/// Clopper–Pearson 1-sigma binomial uncertainties so `k == 0` or `k == n` never collapses to zero error.
///
/// When `clb == 0.0` (`k_b == 0`), `cls` and `cls_err` are returned as `f64::NAN` (never `0.0`,
/// preventing data deficits from collapsing into false exclusions — `TOY-01`). Valid `cls` ratios
/// are not capped at `1.0`, matching RooStats.
pub(crate) fn compute_cls_stats(
    q_obs: f64,
    q_sb: &[f64],
    q_b: &[f64],
    tail: TailDirection,
) -> (f64, f64, f64, f64, f64, f64) {
    let k_sb = count_tail(q_sb, q_obs, tail);
    let k_b = count_tail(q_b, q_obs, tail);
    compute_cls_stats_from_counts(k_sb, q_sb.len(), k_b, q_b.len())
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
    let abs_req = if r_abs_acc > 0.0 {
        r_abs_acc
    } else {
        f64::INFINITY
    };
    let rel_req = if r_rel_acc > 0.0 {
        r_rel_acc * r.abs().max(1e-12)
    } else {
        f64::INFINITY
    };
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
    let r_ok = dr <= dr_req;
    let cls_ok = opts.cls_acc <= 0.0 || cls_err <= opts.cls_acc;
    Ok(r_ok && cls_ok)
}

/// Construct a lightweight `Model` overlay with all non-POI nuisances and BB-lite bin shifts
/// frozen for `--fitNuisances 0` test-statistic evaluations.
fn freeze_nuisances_for_eval(model: &Model) -> Model {
    let mut m = model.clone();
    for k in 0..m.names.len() {
        if !m.pois.contains(&k) && !m.constant.contains(&k) {
            m.constant.push(k);
        }
    }
    for j in 0..m.bins.len() {
        if m.bb[j] && m.bb_frozen[j].is_none() {
            m.bb_frozen[j] = Some(m.bb_gobs[j]);
        }
    }
    m
}

/// Evaluate a single hypothesis-test point at signal strength `r` by generating and evaluating
/// S+B and B-only toys in parallel with `rayon`.
///
/// - When `opts.use_importance_sampling` is `true`, dispatches to [`eval_hypo_test_importance`].
/// - When `opts.use_crn` is `true`, dispatches to [`eval_hypo_test_crn`].
pub fn eval_hypo_test(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
) -> Result<HypoTestPoint, String> {
    if opts.use_crn && opts.use_importance_sampling {
        return Err(
            "HybridNew: use_crn and use_importance_sampling cannot both be enabled simultaneously"
                .into(),
        );
    }
    if opts.use_importance_sampling {
        return eval_hypo_test_importance(model, r, opts).map(|p| p.to_hypo_test_point());
    }
    if opts.use_crn {
        return eval_hypo_test_crn(model, r, opts);
    }
    validate_eval_opts(model, r, opts)?;
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_model = frozen_opt.as_ref().unwrap_or(model);
    let q_obs = evaluate_test_stat(eval_model, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let poi_name = model.names[model.primary_poi()].clone();

    let state_b = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], opts.toy_mode)?;
    let state_sb = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name, r)],
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        Some(state_b.base_params()),
    )?;

    let (q_sb, q_b) = eval_toy_batch(model, r, &state_sb, &state_b, n_sb, n_b, opts, 0)?;
    Ok(HypoTestPoint::from_samples(
        r,
        q_obs,
        q_sb,
        q_b,
        opts.test_stat.tail_direction(),
    ))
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
    validate_eval_opts(model, r, opts)?;
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_model = frozen_opt.as_ref().unwrap_or(model);
    let q_obs = evaluate_test_stat(eval_model, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let poi_name = model.names[model.primary_poi()].clone();

    let state_b = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], opts.toy_mode)?;
    let state_sb = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name, r)],
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        Some(state_b.base_params()),
    )?;

    let (q_sb, mut q_b) = eval_toy_batch(model, r, &state_sb, &state_b, n_sb, n_b, opts, 0)?;
    let tail = opts.test_stat.tail_direction();
    let mut k_b = count_tail(&q_b, q_obs, tail);
    let max_b = max_adaptive_b_toys(opts, n_b);
    let mut b_round = 1u64;
    let mut b_step = n_b.max(opts.toys_per_point / 2).max(1);
    while k_b < MIN_CLB_TAIL_COUNT && q_b.len() < max_b {
        let add = b_step.min(max_b - q_b.len());
        let more_b = eval_b_only_batch(model, r, &state_b, add, opts, b_round)?;
        k_b += count_tail(&more_b, q_obs, tail);
        q_b.extend(more_b);
        b_step = b_step.saturating_mul(2);
        b_round += 1;
    }
    Ok(HypoTestPoint::from_samples(r, q_obs, q_sb, q_b, tail))
}

fn n_b_toys_for_point(opts: &HybridNewOptions) -> usize {
    if opts.full_b_toys || !opts.expected_quantiles.is_empty() {
        opts.toys_per_point
    } else {
        match opts.rule {
            HybridRule::Cls => (opts.toys_per_point / 4).max(1),
            HybridRule::Pmu => (opts.toys_per_point / 10).max(1),
        }
    }
}

fn validate_eval_opts(model: &Model, r: f64, opts: &HybridNewOptions) -> Result<(), String> {
    if opts.use_crn && opts.use_importance_sampling {
        return Err(
            "HybridNew: use_crn and use_importance_sampling cannot both be enabled simultaneously"
                .into(),
        );
    }
    if !r.is_finite() {
        return Err(format!("eval_hypo_test: r must be finite, got {r}"));
    }
    if opts.toys_per_point == 0 {
        return Err("eval_hypo_test: toys_per_point must be >= 1".into());
    }
    let poi_idx = model.primary_poi();
    let (lo, hi) = model.bounds[poi_idx];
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

#[allow(clippy::too_many_arguments)]
fn eval_toy_batch(
    model: &Model,
    r: f64,
    state_sb: &ToyGeneratorState,
    state_b: &ToyGeneratorState,
    n_sb: usize,
    n_b: usize,
    opts: &HybridNewOptions,
    batch_idx: u64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let r_bits = if r == 0.0 { 0u64 } else { r.to_bits() };
    let stream_sb =
        r_bits ^ (batch_idx.wrapping_mul(0xD1B5_4A32_D192_ED03)) ^ 0x5B5B_5B5B_5B5B_5B5B;
    let stream_b = r_bits ^ (batch_idx.wrapping_mul(0x94D0_49BB_1331_11EB)) ^ 0xB0B0_B0B0_B0B0_B0B0;

    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let sb_hint = Some(state_sb.base_params());
    let sb_metric = if opts.fit_nuisances {
        state_sb.metric(model)
    } else {
        None
    };
    let sb_results: Vec<Result<f64, String>> = (0..n_sb)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_sb, i);
            let toy = state_sb.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(eval_base);
            evaluate_test_stat_with_hint_and_metric(
                &toy_model,
                opts.test_stat,
                r,
                sb_hint,
                sb_metric,
            )
        })
        .collect();
    let mut q_sb = Vec::with_capacity(n_sb);
    let mut failed_sb = 0usize;
    let mut first_sb_err: Option<String> = None;
    for res in sb_results {
        match res {
            Ok(q) if q.is_finite() => q_sb.push(q),
            Ok(_) => failed_sb += 1,
            Err(e) => {
                failed_sb += 1;
                if first_sb_err.is_none() {
                    first_sb_err = Some(e);
                }
            }
        }
    }

    let b_hint = Some(state_b.base_params());
    let b_metric = if opts.fit_nuisances {
        state_b.metric(model)
    } else {
        None
    };
    let b_results: Vec<Result<f64, String>> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_b, i);
            let toy = state_b.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(eval_base);
            evaluate_test_stat_with_hint_and_metric(&toy_model, opts.test_stat, r, b_hint, b_metric)
        })
        .collect();
    let mut q_b = Vec::with_capacity(n_b);
    let mut failed_b = 0usize;
    let mut first_b_err: Option<String> = None;
    for res in b_results {
        match res {
            Ok(q) if q.is_finite() => q_b.push(q),
            Ok(_) => failed_b += 1,
            Err(e) => {
                failed_b += 1;
                if first_b_err.is_none() {
                    first_b_err = Some(e);
                }
            }
        }
    }

    let total_failed = failed_sb + failed_b;
    if total_failed > 0 {
        eprintln!(
            "combine: warning (HybridNew): {total_failed} of {} toy fit(s) failed at r = {} ({failed_sb}/{n_sb} S+B, {failed_b}/{n_b} B-only)",
            n_sb + n_b,
            g(r, 6)
        );
    }
    if q_sb.is_empty() {
        return Err(first_sb_err.unwrap_or_else(|| {
            format!(
                "HybridNew: all {n_sb} S+B toy fits failed at r = {}",
                g(r, 6)
            )
        }));
    }
    if q_b.is_empty() {
        return Err(first_b_err.unwrap_or_else(|| {
            format!(
                "HybridNew: all {n_b} B-only toy fits failed at r = {}",
                g(r, 6)
            )
        }));
    }

    Ok((q_sb, q_b))
}

/// Throw a parallel batch of ONLY B-only toys (used to adaptively resolve low `CLb` counts
/// during data deficits without wasting S+B toy evaluations — `TOY-01`).
fn eval_b_only_batch(
    model: &Model,
    r: f64,
    state_b: &ToyGeneratorState,
    n_b: usize,
    opts: &HybridNewOptions,
    b_batch_idx: u64,
) -> Result<Vec<f64>, String> {
    if n_b == 0 {
        return Ok(Vec::new());
    }
    let r_bits = if r == 0.0 { 0u64 } else { r.to_bits() };
    let stream_b =
        r_bits ^ (b_batch_idx.wrapping_mul(0x94D0_49BB_1331_11EB)) ^ 0xB0B0_CAFE_B0B0_1234;
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let b_hint = Some(state_b.base_params());
    let b_metric = if opts.fit_nuisances {
        state_b.metric(model)
    } else {
        None
    };
    let b_results: Vec<Result<f64, String>> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_b, i);
            let toy = state_b.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(eval_base);
            evaluate_test_stat_with_hint_and_metric(&toy_model, opts.test_stat, r, b_hint, b_metric)
        })
        .collect();
    let mut q_b = Vec::with_capacity(n_b);
    let mut failed_b = 0usize;
    let mut first_b_err: Option<String> = None;
    for res in b_results {
        match res {
            Ok(q) if q.is_finite() => q_b.push(q),
            Ok(_) => failed_b += 1,
            Err(e) => {
                failed_b += 1;
                if first_b_err.is_none() {
                    first_b_err = Some(e);
                }
            }
        }
    }
    if failed_b > 0 {
        eprintln!(
            "combine: warning (HybridNew): {failed_b} of {n_b} adaptive B-only toy fit(s) failed at r = {}",
            g(r, 6)
        );
    }
    if q_b.is_empty() {
        return Err(first_b_err.unwrap_or_else(|| {
            format!(
                "HybridNew: all {n_b} adaptive B-only toy fits failed at r = {}",
                g(r, 6)
            )
        }));
    }
    Ok(q_b)
}

/// Adaptive B-only toy ceiling per point when resolving low `CLb` tail counts (`TOY-01`).
fn max_adaptive_b_toys(opts: &HybridNewOptions, n_b: usize) -> usize {
    opts.toys_per_point
        .saturating_mul(10)
        .min(MAX_ADAPTIVE_B_TOYS)
        .max(n_b)
}

/// Evaluate a point reusing a hoisted B-only `ToyGeneratorState` and nearest-`r` warm-start
/// cache (`TOY-14`), adaptively resolving low B-only tail counts (`k_b < 5`, `TOY-01`) and
/// appending parallel toy batches near `alpha` without cloning or rescanning accumulated `q` vectors.
#[allow(clippy::too_many_arguments)]
fn eval_point_adaptive(
    model: &Model,
    r: f64,
    alpha: f64,
    opts: &HybridNewOptions,
    poi_name: &str,
    state_b: &ToyGeneratorState,
    start_cache: &mut PreparedStartCache,
) -> Result<HypoTestPoint, String> {
    if opts.use_importance_sampling {
        let is_pt =
            eval_hypo_test_importance_with_states(model, r, opts, poi_name, state_b, start_cache)?;
        return Ok(is_pt.to_hypo_test_point());
    }
    validate_eval_opts(model, r, opts)?;
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_model = frozen_opt.as_ref().unwrap_or(model);
    let q_obs = evaluate_test_stat(eval_model, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let state_sb = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name.to_string(), r)],
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        start_cache.nearest(r),
    )?;
    start_cache.record(r, state_sb.base_params());
    let tail = opts.test_stat.tail_direction();

    let (mut q_sb, mut q_b) = eval_toy_batch(model, r, &state_sb, state_b, n_sb, n_b, opts, 0)?;
    let mut k_sb = count_tail(&q_sb, q_obs, tail);
    let mut k_b = count_tail(&q_b, q_obs, tail);

    // TOY-01: resolve low B-only tail counts (`k_b < 5`) before classifying CLs so downward
    // fluctuations never collapse CLb -> 0 and falsely exclude the signal hypothesis.
    let max_b = max_adaptive_b_toys(opts, n_b);
    if opts.rule == HybridRule::Cls {
        let mut b_round = 1u64;
        let mut b_step = n_b.max(opts.toys_per_point / 2).max(1);
        while k_b < MIN_CLB_TAIL_COUNT && q_b.len() < max_b {
            let add = b_step.min(max_b - q_b.len());
            let more_b = eval_b_only_batch(model, r, state_b, add, opts, b_round)?;
            k_b += count_tail(&more_b, q_obs, tail);
            q_b.extend(more_b);
            b_step = b_step.saturating_mul(2);
            b_round += 1;
        }
    }

    // Guard adaptive bisection against locking onto Monte Carlo noise:
    // - when cls_acc > 0, refine near alpha until err <= cls_acc or |val - alpha| >= 3 * err;
    // - even when cls_acc == 0, refine ambiguous sign flips (|val - alpha| < 1.5 * err and err > 0.1 * alpha)
    //   up to 4 extra batches so a 1-sigma MC fluctuation cannot permanently lock the bracket on the wrong side.
    let (max_extra_batches, target_err, z_sep) = if opts.cls_acc > 0.0 {
        (8u64, opts.cls_acc, 3.0)
    } else {
        (4u64, 0.1 * alpha, 1.5)
    };
    for batch in 1..=max_extra_batches {
        let (clsb, clsb_err, clb, _clb_err, cls, cls_err) =
            compute_cls_stats_from_counts(k_sb, q_sb.len(), k_b, q_b.len());
        let (val, err) = match opts.rule {
            HybridRule::Cls => (cls, cls_err),
            HybridRule::Pmu => (clsb, clsb_err),
        };
        if !val.is_finite() {
            // CLb remained 0 even at the adaptive B-only cap; stop and let the caller report it.
            break;
        }
        if err <= target_err || (val - alpha).abs() >= z_sep * err.max(target_err) {
            break;
        }
        // When CLb is small (< 0.05), also grow B-only toys alongside S+B toys (up to `max_b`).
        let batch_n_b = if opts.rule == HybridRule::Cls && clb < 0.05 {
            let rem = max_b.saturating_sub(q_b.len());
            if rem > 0 {
                n_b.max(opts.toys_per_point).min(rem)
            } else {
                n_b
            }
        } else {
            n_b
        };
        let (more_sb, more_b) =
            eval_toy_batch(model, r, &state_sb, state_b, n_sb, batch_n_b, opts, batch)?;
        k_sb += count_tail(&more_sb, q_obs, tail);
        k_b += count_tail(&more_b, q_obs, tail);
        q_sb.extend(more_sb);
        q_b.extend(more_b);
    }

    let (clsb, clsb_err, clb, clb_err, cls, cls_err) =
        compute_cls_stats_from_counts(k_sb, q_sb.len(), k_b, q_b.len());
    Ok(HypoTestPoint {
        r,
        q_obs,
        q_sb,
        q_b,
        w_sb: None,
        w_b: None,
        clsb,
        clsb_err,
        clb,
        clb_err,
        cls,
        cls_err,
    })
}

/// Guard bracketing and bisection against ever classifying an unresolved `CLs = NaN` (`CLb == 0`)
/// point as excluded (`< alpha`) or accepted (`TOY-01`).
fn ensure_finite_metric(
    r: f64,
    pt: &HypoTestPoint,
    opts: &HybridNewOptions,
) -> Result<(f64, f64), String> {
    let (v, e) = pt.metric(opts.rule);
    if !v.is_finite() {
        return Err(format!(
            "HybridNew: unresolved {} = NaN at r = {} (CLb = 0 with 0 of {} B-only toys passing after adaptive refinement); increase toys_per_point or widen the toy budget to resolve this data deficit",
            opts.rule.as_str(),
            g(r, 5),
            pt.q_b.len()
        ));
    }
    Ok((v, e))
}

/// Collection of [`HypoTestPoint`]s across a grid of signal-strength hypotheses, supporting
/// JSON persistence, race-free multi-job merging, and observed / `--expectedFromGrid` limits.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridNewGrid {
    /// Test statistic used to construct all points in this grid.
    pub test_stat: TestStatKind,
    /// Toy generation mode used to construct all points in this grid.
    pub toy_mode: ToyMode,
    /// Hypothesis-test points, kept sorted ascending by `r`.
    pub points: Vec<HypoTestPoint>,
}

impl HybridNewGrid {
    /// Create a new empty grid.
    pub fn new(test_stat: TestStatKind, toy_mode: ToyMode) -> Self {
        HybridNewGrid {
            test_stat,
            toy_mode,
            points: Vec::new(),
        }
    }

    /// Insert or merge a point into this grid (merging toy pools and importance weights if an
    /// existing point has matching `r`).
    pub fn insert(&mut self, point: HypoTestPoint) {
        let tol = 1e-9 * point.r.abs().max(1.0);
        let tail = self.test_stat.tail_direction();
        if let Some(existing) = self
            .points
            .iter_mut()
            .find(|p| (p.r - point.r).abs() <= tol)
        {
            let existing_sb_len = existing.q_sb.len();
            let existing_b_len = existing.q_b.len();
            let point_sb_len = point.q_sb.len();
            let point_b_len = point.q_b.len();
            existing.w_sb = merge_optional_weights(
                existing.w_sb.take(),
                existing_sb_len,
                point.w_sb,
                point_sb_len,
            );
            existing.w_b =
                merge_optional_weights(existing.w_b.take(), existing_b_len, point.w_b, point_b_len);
            existing.q_sb.extend(point.q_sb);
            existing.q_b.extend(point.q_b);
            let (clsb, clsb_err, clb, clb_err, cls, cls_err) = compute_cls_stats_weighted(
                existing.q_obs,
                &existing.q_sb,
                existing.w_sb.as_deref(),
                &existing.q_b,
                existing.w_b.as_deref(),
                tail,
            );
            existing.clsb = clsb;
            existing.clsb_err = clsb_err;
            existing.clb = clb;
            existing.clb_err = clb_err;
            existing.cls = cls;
            existing.cls_err = cls_err;
        } else {
            self.points.push(point);
            self.points.sort_by(|a, b| a.r.total_cmp(&b.r));
        }
    }

    /// Total number of S+B and B-only toys stored across all grid points.
    pub fn total_toys(&self) -> usize {
        self.points.iter().map(|p| p.q_sb.len() + p.q_b.len()).sum()
    }

    /// Serialize to a JSON value (`hep_combine_hybrid_grid_v1`).
    pub fn to_json(&self) -> Value {
        json!({
            "format": GRID_FORMAT,
            "test_stat": self.test_stat.as_str(),
            "toy_mode": self.toy_mode.as_str(),
            "points": self.points.iter().map(HypoTestPoint::to_json).collect::<Vec<Value>>(),
        })
    }

    /// Deserialize from a JSON value.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "HybridNewGrid: expected JSON object".to_string())?;
        if let Some(fmt) = obj.get("format").and_then(Value::as_str) {
            if fmt != GRID_FORMAT && fmt != LEGACY_GRID_FORMAT {
                return Err(format!(
                    "HybridNewGrid: unsupported format '{fmt}' (expected '{GRID_FORMAT}')"
                ));
            }
        }
        let test_stat = obj
            .get("test_stat")
            .and_then(Value::as_str)
            .ok_or_else(|| "HybridNewGrid: missing 'test_stat'".to_string())
            .and_then(TestStatKind::parse)?;
        let toy_mode = obj
            .get("toy_mode")
            .and_then(Value::as_str)
            .ok_or_else(|| "HybridNewGrid: missing 'toy_mode'".to_string())
            .and_then(ToyMode::parse)?;
        let arr = obj
            .get("points")
            .and_then(Value::as_array)
            .ok_or_else(|| "HybridNewGrid: missing 'points' array".to_string())?;
        let tail = test_stat.tail_direction();
        let mut points: Vec<HypoTestPoint> = arr
            .iter()
            .map(|v| HypoTestPoint::from_json(v, tail))
            .collect::<Result<Vec<_>, String>>()?;
        points.sort_by(|a, b| a.r.total_cmp(&b.r));
        Ok(HybridNewGrid {
            test_stat,
            toy_mode,
            points,
        })
    }
}

/// Save a [`HybridNewGrid`] to `path` as JSON.
pub fn save_grid(grid: &HybridNewGrid, path: &Path) -> Result<(), String> {
    let text = serde_json::to_string_pretty(&grid.to_json())
        .map_err(|e| format!("save_grid: JSON serialization failed: {e}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("save_grid: cannot create {}: {e}", parent.display()))?;
        }
    }
    std::fs::write(path, text)
        .map_err(|e| format!("save_grid: cannot write {}: {e}", path.display()))
}

/// Extract the tested signal-strength `r` from a CMS Combine `HybridNew` key name such as
/// `HypoTestResult_mh120_r1.5_4170655849` or `HypoTestResult_mh125_mu0.25_12345`.
fn parse_r_from_hypo_test_key(key_name: &str, poi_name: Option<&str>) -> Option<f64> {
    let trimmed = key_name.strip_prefix("HypoTestResult_").unwrap_or(key_name);
    let tokens: Vec<&str> = trimmed.split('_').collect();
    let parse_prefixed = |tok: &str, prefix: &str| -> Option<f64> {
        let rest = tok.strip_prefix(prefix)?;
        if rest.is_empty() {
            return None;
        }
        let first = rest.as_bytes()[0];
        if !(first.is_ascii_digit() || first == b'-' || first == b'+' || first == b'.') {
            return None;
        }
        rest.parse::<f64>().ok().filter(|v| v.is_finite())
    };
    if let Some(poi) = poi_name {
        for &tok in &tokens {
            if let Some(v) = parse_prefixed(tok, poi) {
                return Some(v);
            }
        }
    }
    for &tok in &tokens {
        if let Some(v) = parse_prefixed(tok, "r") {
            return Some(v);
        }
    }
    // Fallback for custom POI names when `poi_name` was not passed: look for `<alpha_prefix><number>`
    // skipping the leading `mh<mass>` token and pure numeric hash suffix.
    for &tok in &tokens {
        if tok.starts_with("mh") || tok.starts_with("MH") {
            continue;
        }
        if let Some(pos) = tok.find(|c: char| c.is_ascii_digit() || c == '-' || c == '+') {
            if pos > 0 {
                if let Ok(v) = tok[pos..].parse::<f64>() {
                    if v.is_finite() {
                        return Some(v);
                    }
                }
            }
        }
    }
    None
}

fn hypo_test_point_from_root(r: f64, htr: &RootHypoTestResult) -> (TestStatKind, HypoTestPoint) {
    let test_stat = if htr.pvalue_is_right_tail {
        TestStatKind::Lhc
    } else {
        TestStatKind::Lep
    };
    let tail = test_stat.tail_direction();
    // CMS Combine stores DeltaNLL = q / 2 in RooStats::HypoTestResult; scale by 2 to match
    // hep-combine's 2*DeltaNLL convention (all tail probabilities CLsb/CLb/CLs are invariant).
    let q_obs = 2.0 * htr.test_statistic_data;
    // CRITICAL RooStats / Combine convention: when `!background_is_alt` (Combine's default),
    // `null_distribution` is B-only (`q_b`) and `alt_distribution` is S+B (`q_sb`).
    let (sb_dist, b_dist) = if !htr.background_is_alt {
        (
            htr.alt_distribution.as_ref(),
            htr.null_distribution.as_ref(),
        )
    } else {
        (
            htr.null_distribution.as_ref(),
            htr.alt_distribution.as_ref(),
        )
    };
    let q_sb: Vec<f64> = sb_dist
        .map(|d| d.values.iter().map(|&v| 2.0 * v).collect())
        .unwrap_or_default();
    let q_b: Vec<f64> = b_dist
        .map(|d| d.values.iter().map(|&v| 2.0 * v).collect())
        .unwrap_or_default();
    let extract_weights =
        |dist: Option<&hep_root::roofit::SamplingDistribution>, n: usize| -> Option<Vec<f64>> {
            let d = dist?;
            if d.weights.len() == n
                && d.weights.iter().all(|&w| w.is_finite() && w >= 0.0)
                && d.weights.iter().any(|&w| (w - 1.0).abs() > 1e-12)
            {
                Some(d.weights.clone())
            } else {
                None
            }
        };
    let w_sb = extract_weights(sb_dist, q_sb.len());
    let w_b = extract_weights(b_dist, q_b.len());

    let pt = if !q_sb.is_empty() && !q_b.is_empty() {
        HypoTestPoint::from_weighted_samples(r, q_obs, q_sb, w_sb, q_b, w_b, tail)
            .unwrap_or_else(|_| HypoTestPoint::from_samples(r, q_obs, Vec::new(), Vec::new(), tail))
    } else {
        let clsb = htr.cls_b();
        let clb = htr.cl_b();
        let (clsb_err, clb_err) = if !htr.background_is_alt {
            (htr.alternate_pvalue_error, htr.null_pvalue_error)
        } else {
            (htr.null_pvalue_error, htr.alternate_pvalue_error)
        };
        let (cls, cls_err) = if clb > 0.0 {
            let cls = clsb / clb;
            let err = (clsb_err * clsb_err + (cls * clb_err).powi(2)).sqrt() / clb;
            (cls, err)
        } else {
            (f64::NAN, f64::NAN)
        };
        HypoTestPoint {
            r,
            q_obs,
            q_sb,
            q_b,
            w_sb: None,
            w_b: None,
            clsb,
            clsb_err,
            clb,
            clb_err,
            cls,
            cls_err,
        }
    };
    (test_stat, pt)
}

/// Load a [`HybridNewGrid`] directly from a CMS Combine / RooStats ROOT file containing
/// `toys/HypoTestResult_*` keys, a `RooStats::HypoTestInverterResult`, or a `RooWorkspace`
/// embedding RooStats hypothesis-test objects (`CLI-14`, `hep-root 0.8.0`).
pub fn load_grid_from_root(path: &Path, poi_name: Option<&str>) -> Result<HybridNewGrid, String> {
    let local = LocalFile::open(path)
        .map_err(|e| format!("load_grid_from_root: cannot open {}: {e}", path.display()))?;
    let file = RootFile::open(local).map_err(|e| {
        format!(
            "load_grid_from_root: cannot read ROOT {}: {e}",
            path.display()
        )
    })?;

    let mut collected: Vec<(TestStatKind, HypoTestPoint)> = Vec::new();
    let mut collect_dir = |prefix: &str, keys: &[RootKey]| -> Result<(), String> {
        for key in latest_cycles(keys) {
            let key_path = if prefix.is_empty() {
                key.name.clone()
            } else {
                format!("{prefix}/{}", key.name)
            };
            match key.class_name.as_str() {
                "RooStats::HypoTestInverterResult" => {
                    let inv = file.hypo_test_inverter_result_at(&key_path).map_err(|e| {
                        format!("load_grid_from_root: {} '{key_path}': {e}", path.display())
                    })?;
                    for ipt in &inv.points {
                        if ipt.x.is_finite() {
                            collected.push(hypo_test_point_from_root(ipt.x, &ipt.result));
                        }
                    }
                }
                "RooStats::HypoTestResult" => {
                    let htr = file.hypo_test_result_at(&key_path).map_err(|e| {
                        format!("load_grid_from_root: {} '{key_path}': {e}", path.display())
                    })?;
                    let r = parse_r_from_hypo_test_key(&key.name, poi_name)
                        .or_else(|| parse_r_from_hypo_test_key(&htr.name, poi_name))
                        .or_else(|| parse_r_from_hypo_test_key(&htr.title, poi_name))
                        .ok_or_else(|| {
                            format!(
                                "load_grid_from_root: cannot determine POI value from key '{}' in {}",
                                key.name,
                                path.display()
                            )
                        })?;
                    collected.push(hypo_test_point_from_root(r, &htr));
                }
                _ => {}
            }
        }
        Ok(())
    };

    if let Ok(toy_keys) = file.directory_keys_at("toys") {
        collect_dir("toys", &toy_keys)?;
    }
    collect_dir("", file.keys())?;

    // Fallback: inspect RooWorkspace objects for embedded RooStats results.
    if collected.is_empty() {
        for key in latest_cycles(file.keys()) {
            if key.class_name == "RooWorkspace" {
                if let Ok(ws) = file.workspace(key) {
                    for inv in &ws.hypo_test_inverter_results {
                        for ipt in &inv.points {
                            if ipt.x.is_finite() {
                                collected.push(hypo_test_point_from_root(ipt.x, &ipt.result));
                            }
                        }
                    }
                    for htr in &ws.hypo_test_results {
                        if let Some(r) = parse_r_from_hypo_test_key(&htr.name, poi_name)
                            .or_else(|| parse_r_from_hypo_test_key(&htr.title, poi_name))
                        {
                            collected.push(hypo_test_point_from_root(r, htr));
                        }
                    }
                }
            }
        }
    }

    if collected.is_empty() {
        return Err(format!(
            "load_grid_from_root: {} contains no RooStats::HypoTestResult or HypoTestInverterResult objects",
            path.display()
        ));
    }

    let test_stat = collected[0].0;
    let mut grid = HybridNewGrid::new(test_stat, ToyMode::Frequentist);
    for (_, pt) in collected {
        grid.insert(pt);
    }
    Ok(grid)
}

/// Load a [`HybridNewGrid`] from a JSON file written by [`save_grid`] OR a CMS Combine / RooStats
/// `HybridNew` ROOT file (`toys/HypoTestResult_*` or `HypoTestInverterResult`).
pub fn load_grid(path: &Path) -> Result<HybridNewGrid, String> {
    if super::is_root_file(path)
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("root"))
    {
        return load_grid_from_root(path, None);
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("load_grid: cannot read {}: {e}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| format!("load_grid: invalid JSON in {}: {e}", path.display()))?;
    HybridNewGrid::from_json(&value)
}

/// Race-free deterministic merging of multiple [`HybridNewGrid`]s (e.g. from parallel HTCondor /
/// Slurm array jobs).
///
/// Points with matching `r` (within relative tolerance `1e-9`) have their S+B and B-only toy pools
/// concatenated and their `CLs`, `CLs+b`, `CLb`, and binomial errors recomputed from the combined
/// ensemble.
pub fn merge_grids(grids: &[HybridNewGrid]) -> HybridNewGrid {
    let Some(first) = grids.first() else {
        return HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    };
    let mut merged = HybridNewGrid::new(first.test_stat, first.toy_mode);
    for grid in grids {
        for pt in &grid.points {
            merged.insert(pt.clone());
        }
    }
    merged
}

/// Extract the observed (`quantile = None`) or expected (`quantile = Some(q)`, e.g. `0.025`, `0.16`,
/// `0.5`, `0.84`, `0.975`) upper limit and its estimated uncertainty `(limit, limit_err)` from a
/// [`HybridNewGrid`].
pub fn limit_from_grid(
    grid: &HybridNewGrid,
    cl: f64,
    rule: HybridRule,
    quantile: Option<f64>,
) -> Result<(f64, f64), String> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("limit_from_grid: cl must be in (0, 1), got {cl}"));
    }
    if grid.points.is_empty() {
        return Err("limit_from_grid: grid contains no points".into());
    }
    let alpha = 1.0 - cl;
    let tail = grid.test_stat.tail_direction();

    let mut curve: Vec<(f64, f64, f64)> = Vec::with_capacity(grid.points.len());
    for pt in &grid.points {
        let (val, err) = match quantile {
            None => pt.metric(rule),
            Some(q) => pt.expected_metric(q, rule, tail)?,
        };
        if val.is_finite() {
            curve.push((pt.r, val, err));
        }
    }
    curve.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Anchor r = 0 at CLs = 1.0 if CLs rule and grid starts above 0 with val < alpha.
    if rule == HybridRule::Cls && curve.first().is_some_and(|p| p.0 > 0.0 && p.1 < alpha) {
        curve.insert(0, (0.0, 1.0, 0.0));
    }

    if curve.len() < 2 {
        return Err("limit_from_grid: need at least 2 grid points to interpolate a limit".into());
    }

    // Locate bracket straddling alpha (val_lo >= alpha >= val_hi).
    let mut bracket: Option<usize> = None;
    for i in 0..curve.len() - 1 {
        if curve[i].1 >= alpha && curve[i + 1].1 <= alpha {
            bracket = Some(i);
            break;
        }
    }
    let Some(i) = bracket else {
        let first = curve[0];
        let last = curve[curve.len() - 1];
        return Err(format!(
            "limit_from_grid: grid [{}, {}] does not bracket target {} = {} (values {} .. {})",
            g(first.0, 5),
            g(last.0, 5),
            rule.as_str(),
            g(alpha, 4),
            g(first.1, 4),
            g(last.1, 4)
        ));
    };

    Ok(interpolate_crossing_with_curve(&curve, i, alpha))
}

/// Weighted linear regression slope `dy/dx` for points `(x, y, sigma_y)`.
/// Returns `None` if fewer than 2 distinct `x` points or degenerate denominator.
fn weighted_slope(pts: &[(f64, f64, f64)]) -> Option<f64> {
    if pts.len() < 2 {
        return None;
    }
    let mut sum_w = 0.0;
    let mut sum_wx = 0.0;
    let mut sum_wy = 0.0;
    for &(x, y, sy) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let s = if sy.is_finite() && sy > 0.0 {
            sy.max(1e-3)
        } else {
            0.25
        };
        let w = 1.0 / (s * s);
        sum_w += w;
        sum_wx += w * x;
        sum_wy += w * y;
    }
    if sum_w <= 0.0 {
        return None;
    }
    let x_bar = sum_wx / sum_w;
    let y_bar = sum_wy / sum_w;
    let mut s_xx = 0.0;
    let mut s_xy = 0.0;
    for &(x, y, sy) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let s = if sy.is_finite() && sy > 0.0 {
            sy.max(1e-3)
        } else {
            0.25
        };
        let w = 1.0 / (s * s);
        let dx = x - x_bar;
        s_xx += w * dx * dx;
        s_xy += w * dx * (y - y_bar);
    }
    if s_xx <= 1e-24 {
        return None;
    }
    let slope = s_xy / s_xx;
    slope.is_finite().then_some(slope)
}

/// Estimate the local log-linear slope `|d(ln CLs)/dr|` (or linear `|dCLs/dr|` fallback) across
/// grid points in `curve` bracketing crossing index `i`, and compute the true statistical limit
/// uncertainty `sigma_r = sigma_CLs / |dCLs/dr|` without capping at the bisection bracket (`EXT-30`).
fn interpolate_crossing_with_curve(curve: &[(f64, f64, f64)], i: usize, alpha: f64) -> (f64, f64) {
    let (r0, v0, e0) = curve[i];
    let (r1, v1, e1) = curve[i + 1];
    let dr = (r1 - r0).abs();

    // 1. Local crossing point `r_est` and bracket weight `frac`.
    let (r_est, frac, use_log) = if (v0 - alpha).abs() <= 1e-12 {
        (r0, 0.0, v0 > 0.0 && v1 > 0.0)
    } else if (v1 - alpha).abs() <= 1e-12 {
        (r1, 1.0, v0 > 0.0 && v1 > 0.0)
    } else if v0 > 0.0 && v1 > 0.0 && v0 > v1 {
        let log0 = v0.ln();
        let log1 = v1.ln();
        let log_t = alpha.ln();
        let dlog = log1 - log0;
        let f = ((log_t - log0) / dlog).clamp(0.0, 1.0);
        (r0 + (r1 - r0) * f, f, true)
    } else {
        let dv = v1 - v0;
        let f = if dv.abs() > 1e-15 {
            ((alpha - v0) / dv).clamp(0.0, 1.0)
        } else {
            0.5
        };
        (r0 + (r1 - r0) * f, f, false)
    };

    // If neither bracketing point carries a positive statistical uncertainty (e.g., noiseless
    // synthetic curve), fall back conservatively to half the bracket.
    if e0 <= 0.0 && e1 <= 0.0 {
        return (r_est, 0.5 * dr);
    }

    // 2. Estimate local slope over a statistically well-separated neighborhood around `[i, i+1]`,
    // avoiding finite-difference division by a tiny collapsed bisection bracket `dr`.
    let has_significant_drop = |pts: &[(f64, f64, f64)]| -> bool {
        if pts.len() < 2 {
            return false;
        }
        let Some(&(ra, va, ea)) = pts.first() else {
            return false;
        };
        let Some(&(rb, vb, eb)) = pts.last() else {
            return false;
        };
        (rb - ra).abs() > 1e-12 && (va - vb) >= 2.0 * ea.hypot(eb).max(1e-6)
    };

    if use_log {
        // Prefer real evaluated points in the transition band around `alpha` (excluding synthetic
        // zero-error `(0, 1, 0)` anchor unless needed).
        let lo_v = (0.02 * alpha).max(1e-6);
        let hi_v = (15.0 * alpha).min(0.98);
        let mut win: Vec<(f64, f64, f64)> = curve
            .iter()
            .copied()
            .filter(|&(r, v, e)| {
                v >= lo_v
                    && v <= hi_v
                    && (e > 0.0 || (r - r0).abs() <= 1e-12 || (r - r1).abs() <= 1e-12)
            })
            .collect();
        if !has_significant_drop(&win) {
            // Expand to all positive evaluated points with v < 1.0 (or all positive points if needed).
            win = curve
                .iter()
                .copied()
                .filter(|&(_, v, e)| v > 0.0 && v < 1.0 && e > 0.0)
                .collect();
            if !has_significant_drop(&win) {
                win = curve.iter().copied().filter(|&(_, v, _)| v > 0.0).collect();
            }
        }
        let log_pts: Vec<(f64, f64, f64)> = win
            .iter()
            .map(|&(r, v, e)| (r, v.ln(), if e > 0.0 { e / v } else { 0.0 }))
            .collect();
        let sigma_ln_cls = ((1.0 - frac) * (e0 / v0)).hypot(frac * (e1 / v1));
        if let Some(b) = weighted_slope(&log_pts) {
            if b < -1e-12 {
                let sigma_r = sigma_ln_cls / b.abs();
                if sigma_r.is_finite() && sigma_r > 0.0 {
                    return (r_est, sigma_r.max(1e-12));
                }
            }
        }
    }

    // Linear slope fallback (when `v1 == 0.0` or log-linear slope is unavailable).
    let hi_v = (15.0 * alpha).min(0.98);
    let mut lin_win: Vec<(f64, f64, f64)> = curve
        .iter()
        .copied()
        .filter(|&(r, v, e)| {
            v <= hi_v && (e > 0.0 || (r - r0).abs() <= 1e-12 || (r - r1).abs() <= 1e-12)
        })
        .collect();
    if !has_significant_drop(&lin_win) {
        lin_win = curve.to_vec();
    }
    let sigma_cls = ((1.0 - frac) * e0).hypot(frac * e1);
    if let Some(b_lin) = weighted_slope(&lin_win) {
        if b_lin < -1e-12 {
            let sigma_r = sigma_cls / b_lin.abs();
            if sigma_r.is_finite() && sigma_r > 0.0 {
                return (r_est, sigma_r.max(1e-12));
            }
        }
    }

    interpolate_crossing(r0, v0, e0, r1, v1, e1, alpha)
}

fn interpolate_crossing(
    r0: f64,
    v0: f64,
    e0: f64,
    r1: f64,
    v1: f64,
    e1: f64,
    alpha: f64,
) -> (f64, f64) {
    let dr = (r1 - r0).abs();
    if v0 > 0.0 && v1 > 0.0 && v0 > v1 {
        let log0 = v0.ln();
        let log1 = v1.ln();
        let log_t = alpha.ln();
        let dlog = log1 - log0;
        let frac = if (v0 - alpha).abs() <= 1e-12 {
            0.0
        } else if (v1 - alpha).abs() <= 1e-12 {
            1.0
        } else {
            ((log_t - log0) / dlog).clamp(0.0, 1.0)
        };
        let r_est = r0 + (r1 - r0) * frac;
        let err = if e0 > 0.0 || e1 > 0.0 {
            let sigma_ln = ((1.0 - frac) * (e0 / v0)).hypot(frac * (e1 / v1));
            let slope = dlog.abs() / dr.max(1e-15);
            if slope > 1e-12 {
                (sigma_ln / slope).max(1e-12)
            } else {
                0.5 * dr
            }
        } else {
            0.5 * dr
        };
        (r_est, err)
    } else {
        // Linear fallback when v1 == 0.0 (zero toys survived in the upper tail).
        let dv = v1 - v0;
        let frac = if (v0 - alpha).abs() <= 1e-12 {
            0.0
        } else if (v1 - alpha).abs() <= 1e-12 {
            1.0
        } else if dv.abs() > 1e-15 {
            ((alpha - v0) / dv).clamp(0.0, 1.0)
        } else {
            0.5
        };
        let r_est = r0 + (r1 - r0) * frac;
        let err = if dv.abs() > 1e-15 && (e0 > 0.0 || e1 > 0.0) {
            let prop = ((1.0 - frac) * e0).hypot(frac * e1) * dr / dv.abs();
            prop.max(1e-12)
        } else {
            0.5 * dr
        };
        (r_est, err)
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

fn validate_limit_opts_typed(model: &Model, opts: &HybridNewOptions) -> EngineResult<()> {
    if opts.use_crn && opts.use_importance_sampling {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            "use_crn and use_importance_sampling cannot both be enabled simultaneously",
        ));
    }
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            format!("cl must be in (0, 1), got {}", opts.cl),
        ));
    }
    if opts.toys_per_point == 0 {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            "toys_per_point must be >= 1",
        ));
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            format!("invalid search range [{}, {}]", opts.r_min, opts.r_max),
        ));
    }
    if matches!(opts.test_stat, TestStatKind::Lhc | TestStatKind::Mlz) && opts.r_max <= 0.0 {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            format!(
                "r_max ({}) must be > 0 for testStat {}",
                opts.r_max,
                opts.test_stat.as_str()
            ),
        ));
    }
    if let Err(msg) = validate_eval_opts(model, opts.r_max, opts) {
        return Err(EngineError::invalid_argument("HybridNew", msg));
    }
    if opts.max_iters == 0 {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            "max_iters must be >= 1",
        ));
    }
    if !opts.cls_acc.is_finite() || opts.cls_acc < 0.0 {
        return Err(EngineError::invalid_argument(
            "HybridNew",
            format!("cls_acc must be finite and >= 0, got {}", opts.cls_acc),
        ));
    }
    if let Err(msg) = limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc) {
        return Err(EngineError::invalid_argument("HybridNew", msg));
    }
    Ok(())
}

/// Typed variant of [`hybrid_new_limit`] returning [`EngineError`] directly (`REV-41`).
pub fn hybrid_new_limit_typed(
    model: &Model,
    opts: &HybridNewOptions,
    log: &dyn Fn(&str),
) -> EngineResult<HybridNewResult> {
    validate_limit_opts_typed(model, opts)?;
    hybrid_new_limit(model, opts, log)
        .map_err(|e| crate::likelihood::map_likelihood_error("HybridNew", e))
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
    if opts.use_crn && opts.use_importance_sampling {
        return Err(
            "HybridNew: use_crn and use_importance_sampling cannot both be enabled simultaneously"
                .into(),
        );
    }
    if opts.use_crn {
        return hybrid_new_limit_crn(model, opts, log);
    }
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
    if matches!(opts.test_stat, TestStatKind::Lhc | TestStatKind::Mlz) && opts.r_max <= 0.0 {
        return Err(format!(
            "HybridNew: r_max ({}) must be > 0 for testStat {}",
            opts.r_max,
            opts.test_stat.as_str()
        ));
    }
    validate_eval_opts(model, opts.r_max, opts)?;
    if opts.max_iters == 0 {
        return Err("HybridNew: max_iters must be >= 1".into());
    }
    // Validate r_abs_acc / r_rel_acc upfront per Combine main 684754e.
    limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;

    let alpha = 1.0 - opts.cl;
    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
    let poi_name = model.names[model.primary_poi()].clone();
    // Hoist the r-independent B-only generating state across all search points (`TOY-14`).
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], opts.toy_mode)?;
    let mut start_cache = PreparedStartCache::new(0.0, state_b.base_params().to_vec());

    // Step 1: asymptotic hint for fast bracketing (even when true r << 1 or r >> 1).
    let asym = stats::limits(model, opts.cl, false, true, &crate::quiet)
        .or_else(|_| stats::limits(model, opts.cl, true, true, &crate::quiet))
        .ok();
    let hint = asym
        .and_then(|l| l.observed.or(Some(l.expected[2])))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0)
        .clamp(opts.r_min + 1e-9 * (opts.r_max - opts.r_min), opts.r_max);
    log(&format!(
        "HybridNew ({}, {}, {}): target = {}, asymptotic hint r = {}",
        opts.test_stat.as_str(),
        opts.toy_mode.as_str(),
        opts.rule.as_str(),
        g(alpha, 4),
        g(hint, 5)
    ));

    // Step 2: bracket [r_lo, r_hi] with val(r_lo) > alpha > val(r_hi).
    let mut r_lo = opts.r_min;
    let (mut val_lo, mut err_lo) = if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
        (1.0, 0.0)
    } else {
        let pt = eval_point_adaptive(
            model,
            opts.r_min,
            alpha,
            opts,
            &poi_name,
            &state_b,
            &mut start_cache,
        )?;
        let (v, e) = ensure_finite_metric(opts.r_min, &pt, opts)?;
        grid.insert(pt);
        (v, e)
    };
    if val_lo < alpha {
        return Err(format!(
            "HybridNew: {} = {} at r_min = {} is already below target {}",
            opts.rule.as_str(),
            g(val_lo, 4),
            g(opts.r_min, 5),
            g(alpha, 4)
        ));
    }

    let first_pt = eval_point_adaptive(
        model,
        hint,
        alpha,
        opts,
        &poi_name,
        &state_b,
        &mut start_cache,
    )?;
    let (v_hint, e_hint) = ensure_finite_metric(hint, &first_pt, opts)?;
    grid.insert(first_pt);
    log(&format!(
        "  r = {:>10}: {} = {:.4} +/- {:.4}",
        g(hint, 5),
        opts.rule.as_str(),
        v_hint,
        e_hint
    ));

    let (mut r_hi, mut val_hi, mut err_hi);
    if v_hint > alpha {
        r_lo = hint;
        val_lo = v_hint;
        err_lo = e_hint;
        let mut r_try = (hint * 1.5).min(opts.r_max);
        let mut found = None;
        for step in 0..20 {
            if r_try <= r_lo {
                break;
            }
            let pt = eval_point_adaptive(
                model,
                r_try,
                alpha,
                opts,
                &poi_name,
                &state_b,
                &mut start_cache,
            )?;
            let (v, e) = ensure_finite_metric(r_try, &pt, opts)?;
            grid.insert(pt);
            log(&format!(
                "  bracket up #{}: r = {:>10}, {} = {:.4} +/- {:.4}",
                step + 1,
                g(r_try, 5),
                opts.rule.as_str(),
                v,
                e
            ));
            if v <= alpha {
                found = Some((r_try, v, e));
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
        let Some((rh, vh, eh)) = found else {
            return Err(format!(
                "HybridNew: could not bracket upper limit below r_max = {} ({} = {})",
                g(opts.r_max, 5),
                opts.rule.as_str(),
                g(val_lo, 4)
            ));
        };
        r_hi = rh;
        val_hi = vh;
        err_hi = eh;
    } else {
        r_hi = hint;
        val_hi = v_hint;
        err_hi = e_hint;
        // Tighten lower end from hint downward if r_lo is still far away.
        let mut r_try = 0.5 * (r_lo + r_hi);
        for _ in 0..16 {
            if r_try <= r_lo + 1e-12 * r_hi.abs().max(1.0) {
                break;
            }
            let pt = eval_point_adaptive(
                model,
                r_try,
                alpha,
                opts,
                &poi_name,
                &state_b,
                &mut start_cache,
            )?;
            let (v, e) = ensure_finite_metric(r_try, &pt, opts)?;
            grid.insert(pt);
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

    // Step 3: safeguarded logSecant + bisection loop with Combine main 684754e AND-convergence.
    let mut iterations = 0usize;
    let mut converged = false;
    let mut stop_reason = StopReason::MaxIters;
    let mut last_cls_err = err_lo.max(err_hi);

    for iter in 1..=opts.max_iters {
        let (r_est, _) = interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
        let half_bracket = 0.5 * (r_hi - r_lo);
        if is_converged(r_est, half_bracket, last_cls_err, opts)? {
            converged = true;
            stop_reason = StopReason::Converged;
            break;
        }
        let dr_req = limit_accuracy(r_est, opts.r_abs_acc, opts.r_rel_acc)?;
        if half_bracket <= 0.25 * dr_req {
            // Bracket is already 4x tighter than required in r; avoid collapsing dr to 1e-12
            // when cls_acc cannot be reached at fixed toy budget (`EXT-30`, `TOY-20`).
            converged = true;
            stop_reason = StopReason::BracketTight;
            break;
        }
        iterations = iter;

        // Safeguarded logSecant proposal inside [r_lo + 0.15*dr, r_hi - 0.15*dr] (guarantees contraction).
        let dr = r_hi - r_lo;
        let r_mid = if val_lo > 0.0 && val_hi > 0.0 && val_lo > val_hi {
            let log_lo = val_lo.ln();
            let log_hi = val_hi.ln();
            let frac = ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85);
            r_lo + dr * frac
        } else {
            0.5 * (r_lo + r_hi)
        };

        let pt = eval_point_adaptive(
            model,
            r_mid,
            alpha,
            opts,
            &poi_name,
            &state_b,
            &mut start_cache,
        )?;
        let (v_mid, e_mid) = ensure_finite_metric(r_mid, &pt, opts)?;
        grid.insert(pt);
        last_cls_err = e_mid;
        log(&format!(
            "  iter {:2}: r = {:>10} [{}, {}]  {} = {:.4} +/- {:.4}",
            iter,
            g(r_mid, 5),
            g(r_lo, 5),
            g(r_hi, 5),
            opts.rule.as_str(),
            v_mid,
            e_mid
        ));

        if v_mid > alpha {
            r_lo = r_mid;
            val_lo = v_mid;
            err_lo = e_mid;
        } else {
            r_hi = r_mid;
            val_hi = v_mid;
            err_hi = e_mid;
        }

        let (r_est_after, _) =
            interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
        let half_after = 0.5 * (r_hi - r_lo);
        if is_converged(r_est_after, half_after, e_mid, opts)? {
            converged = true;
            stop_reason = StopReason::Converged;
            break;
        }
    }

    let (mut observed, mut observed_err) =
        interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
    observed_err = observed_err.max(1e-12);

    // Step 4: optional expected quantiles from the grid (extending grid coverage if needed).
    let mut expected = Vec::with_capacity(opts.expected_quantiles.len());
    if !opts.expected_quantiles.is_empty() {
        ensure_expected_grid_coverage(
            model,
            &mut grid,
            asym,
            observed,
            opts,
            &poi_name,
            &state_b,
            &mut start_cache,
        )?;
        for &q in &opts.expected_quantiles {
            if let Ok((lim, err)) = limit_from_grid(&grid, opts.cl, opts.rule, Some(q)) {
                expected.push((q, lim, err));
            }
        }
    }

    // Recompute observed from the final merged grid so merged toy pools at repeated r values
    // are reflected accurately and live search matches `--from-grid` reload.
    if let Ok((grid_obs, grid_err)) = limit_from_grid(&grid, opts.cl, opts.rule, None) {
        observed = grid_obs;
        observed_err = grid_err.max(1e-12);
    }

    log(&format!(
        "  HybridNew observed limit: r < {} +/- {} @ {:.1}% CL ({})",
        g(observed, 5),
        g(observed_err, 4),
        100.0 * opts.cl,
        stop_reason.as_str()
    ));

    let total_toys = grid.total_toys();
    Ok(HybridNewResult {
        observed,
        observed_err,
        expected,
        grid,
        iterations,
        converged,
        stop_reason,
        total_toys,
    })
}

#[allow(clippy::too_many_arguments)]
fn ensure_expected_grid_coverage(
    model: &Model,
    grid: &mut HybridNewGrid,
    asym: Option<stats::Limits>,
    observed: f64,
    opts: &HybridNewOptions,
    poi_name: &str,
    state_b: &ToyGeneratorState,
    start_cache: &mut PreparedStartCache,
) -> Result<(), String> {
    let (lo_target, hi_target) = if let Some(a) = asym {
        (
            (0.65 * a.expected[0]).max(opts.r_min + 1e-6),
            (1.35 * a.expected[4]).min(opts.r_max),
        )
    } else {
        (
            (0.35 * observed).max(opts.r_min + 1e-6),
            (2.5 * observed).min(opts.r_max),
        )
    };
    if hi_target <= lo_target {
        return Ok(());
    }
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let tail = opts.test_stat.tail_direction();
    let probes = 6usize;
    let step = (hi_target - lo_target) / (probes as f64);
    for k in 0..=probes {
        let r_probe = lo_target + step * k as f64;
        let already_close = grid
            .points
            .iter()
            .any(|p| (p.r - r_probe).abs() < 0.25 * step);
        if !already_close {
            validate_eval_opts(model, r_probe, opts)?;
            let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
            let eval_model = frozen_opt.as_ref().unwrap_or(model);
            let q_obs = evaluate_test_stat(eval_model, opts.test_stat, r_probe)?;
            let state_sb = ToyGeneratorState::prepare_with_start(
                model,
                &[(poi_name.to_string(), r_probe)],
                opts.toy_mode,
                OtherPoisPolicy::FixExplicitOnly,
                start_cache.nearest(r_probe),
            )?;
            start_cache.record(r_probe, state_sb.base_params());
            let (q_sb, q_b) =
                eval_toy_batch(model, r_probe, &state_sb, state_b, n_sb, n_b, opts, 0)?;
            grid.insert(HypoTestPoint::from_samples(r_probe, q_obs, q_sb, q_b, tail));
        }
    }
    Ok(())
}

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
    if opts.use_crn && opts.use_importance_sampling {
        return Err(
            "hybrid_new_significance: use_crn and use_importance_sampling cannot both be enabled simultaneously"
                .into(),
        );
    }
    if opts.use_importance_sampling {
        let is_cfg = ImportanceSamplingConfig {
            n_toys: opts.toys_per_point,
            toy_mode: opts.toy_mode,
            seed: opts.seed,
            fit_nuisances: opts.fit_nuisances,
            ..ImportanceSamplingConfig::default()
        };
        let is_res = hybrid_new_significance_importance(model, &is_cfg, &crate::quiet)?;
        let p_to_z = |p: f64| -> f64 {
            if p <= 0.0 {
                f64::INFINITY
            } else if p >= 0.5 {
                0.0
            } else {
                norm_isf(p)
            }
        };
        let is_lower_bound = is_res.k_tail == 0;
        let p_upper = (is_res.p_value + is_res.p_value_err).clamp(0.0, 1.0);
        let p_upper_95 =
            (is_res.p_value + 1.959_963_984_540_054 * is_res.p_value_err).clamp(0.0, 1.0);
        let z_lower = p_to_z(p_upper);
        let z_lower_95 = p_to_z(p_upper_95);
        let (significance, z_symmetric_err, significance_err) = if is_lower_bound {
            let z_gap = (z_lower - z_lower_95).abs().max(1e-12);
            (z_lower, None, z_gap)
        } else {
            (
                is_res.significance,
                Some(is_res.significance_err),
                is_res.significance_err,
            )
        };
        return Ok(HybridSignificanceResult {
            q0_obs: is_res.q0_obs,
            k_tail: is_res.k_tail,
            is_lower_bound,
            p_value: is_res.p_value,
            p_value_err: is_res.p_value_err,
            p_upper,
            p_upper_95,
            significance,
            z_lower,
            z_lower_95,
            z_symmetric_err,
            significance_err,
            q0_toys: Vec::new(),
        });
    }
    if opts.toys_per_point == 0 {
        return Err("hybrid_new_significance: toys_per_point must be >= 1".into());
    }
    let poi_idx = model.primary_poi();
    let (lo, hi) = model.bounds[poi_idx];
    if lo.is_nan() || hi.is_nan() || lo > hi || hi < 0.0 {
        return Err(format!(
            "hybrid_new_significance: invalid POI bounds [{}, {}]",
            g(lo, 6),
            g(hi, 6)
        ));
    }
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let q0_obs = evaluate_test_stat(eval_base, TestStatKind::Mlz, 0.0)?;
    let poi_name = model.names[poi_idx].clone();
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name, 0.0)], opts.toy_mode)?;
    let stream_tag = 0x5160_5160_D15C_07E5u64;

    let b_hint = Some(state_b.base_params());
    let b_metric = if opts.fit_nuisances {
        state_b.metric(model)
    } else {
        None
    };
    let raw_q0: Vec<Result<f64, String>> = (0..opts.toys_per_point)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_tag, i);
            let toy = state_b.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(eval_base);
            evaluate_test_stat_with_hint_and_metric(
                &toy_model,
                TestStatKind::Mlz,
                0.0,
                b_hint,
                b_metric,
            )
        })
        .collect();
    let mut q0_toys = Vec::with_capacity(opts.toys_per_point);
    let mut n_failed = 0usize;
    let mut first_err: Option<String> = None;
    for res in raw_q0 {
        match res {
            Ok(q) if q.is_finite() => q0_toys.push(q),
            Ok(_) => n_failed += 1,
            Err(e) => {
                n_failed += 1;
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    if n_failed > 0 {
        eprintln!(
            "combine: warning (HybridNew significance): {n_failed} of {} B-only toy fit(s) failed",
            opts.toys_per_point
        );
    }
    if q0_toys.is_empty() {
        return Err(first_err.unwrap_or_else(|| {
            format!(
                "hybrid_new_significance: all {} B-only toy fits failed",
                opts.toys_per_point
            )
        }));
    }

    let n_usize = q0_toys.len();
    let k_usize = q0_toys.iter().filter(|&&q| q >= q0_obs - TAIL_EPS).count();
    let n = n_usize as f64;
    let p_value = k_usize as f64 / n;
    let (p_lo, p_hi, p_value_err) = clopper_pearson_1sigma(k_usize, n_usize);

    let p_to_z = |p: f64| -> f64 {
        if p <= 0.0 {
            f64::INFINITY
        } else if p >= 0.5 {
            0.0
        } else {
            norm_isf(p)
        }
    };
    let p_upper = p_hi;
    let p_upper_95 = if k_usize == 0 {
        (1.0 - 0.05_f64.powf(1.0 / n)).min(1.0)
    } else if k_usize >= n_usize {
        1.0
    } else {
        Beta::new(k_usize as f64 + 1.0, n - k_usize as f64)
            .map(|b| b.inverse_cdf(0.95))
            .unwrap_or(1.0)
    };
    let z_lower = p_to_z(p_upper);
    let z_lower_95 = p_to_z(p_upper_95);
    let is_lower_bound = k_usize == 0;

    let (significance, z_symmetric_err, significance_err) = if k_usize == 0 {
        // Zero surviving toys (`TOY-09`): `z_symmetric_err = None` (NO bogus symmetric ± z_err),
        // with exact Clopper-Pearson upper bounds `p_upper` / `p_upper_95` and lower bounds
        // `z_lower` / `z_lower_95`. Legacy `significance_err` holds the positive finite gap
        // between the 68% and 95% lower bounds.
        let z_gap = (z_lower - z_lower_95).abs().max(1e-12);
        (z_lower, None, z_gap)
    } else if k_usize >= n_usize {
        let z_hi = p_to_z(p_lo.max(1e-16));
        (0.0, Some(z_hi), z_hi)
    } else {
        let z = p_to_z(p_value);
        let z_hi = p_to_z(p_lo.max(1e-16));
        let z_lo = p_to_z(p_hi.min(1.0));
        let z_err = (z_hi - z).abs().max((z - z_lo).abs());
        (z, Some(z_err), z_err)
    };

    Ok(HybridSignificanceResult {
        q0_obs,
        k_tail: k_usize,
        is_lower_bound,
        p_value,
        p_value_err,
        p_upper,
        p_upper_95,
        significance,
        z_lower,
        z_lower_95,
        z_symmetric_err,
        significance_err,
        q0_toys,
    })
}

// ---- Common Random Numbers (CRN) Coupled HybridNew Engine (REV-NUM-15) ----

/// Paired Common-Random-Numbers comparison between two hypothesis-test points evaluated with the
/// same latent toy stream `(seed, toy_index)`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CrnPairSummary {
    /// Lower / first tested signal strength `r1`.
    pub r1: f64,
    /// Upper / second tested signal strength `r2`.
    pub r2: f64,
    /// Exclusion metric (`CLs` or `Pmu`) at `r1`.
    pub metric1: f64,
    /// Exclusion metric (`CLs` or `Pmu`) at `r2`.
    pub metric2: f64,
    /// Difference `metric2 - metric1`.
    pub delta_cls: f64,
    /// Exact paired CRN standard error on `metric2 - metric1` accounting for positive covariance
    /// between coupled toys (dramatically smaller than `unpaired_delta_err` when `r1 ≈ r2`).
    pub delta_cls_err: f64,
    /// Baseline unpaired standard error `hypot(err1, err2)` assuming independent toys at `r1`, `r2`.
    pub unpaired_delta_err: f64,
    /// Variance reduction factor `(unpaired_delta_err / delta_cls_err)^2` (capped at `1e12` for
    /// JSON finiteness when `delta_cls_err == 0`).
    pub variance_reduction: f64,
    /// Empirical paired correlation $\rho \in [-1, 1]$ between the toy exclusion estimators at
    /// `r1` and `r2`.
    pub correlation: f64,
    /// Number of paired S+B toys shared by `r1` and `r2`.
    pub paired_sb_toys: usize,
    /// Number of paired B-only toys shared by `r1` and `r2`.
    pub paired_b_toys: usize,
}

/// Summary diagnostics for a CRN-evaluated [`HybridNewGrid`] (`REV-NUM-15`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CrnSummary {
    /// Latent sequence family used (`Sobol` or `PseudoRandom`).
    pub sequence: CrnSequence,
    /// Number of adjacent sorted grid pairs `r_i < r_{i+1}` with an upward jump
    /// `metric(r_{i+1}) > metric(r_i) + 1e-12` (zero for a perfectly monotone curve).
    pub monotonicity_violations: usize,
    /// Largest upward inversion $\max_i \max(0, \mathrm{metric}(r_{i+1}) - \mathrm{metric}(r_i))$.
    pub max_inversion: f64,
    /// Total variation $\sum_i |\mathrm{metric}(r_{i+1}) - \mathrm{metric}(r_i)|$ along the sorted grid.
    pub total_variation: f64,
    /// Mean paired CRN difference error `delta_cls_err` across adjacent grid points.
    pub mean_paired_delta_err: f64,
    /// Mean unpaired difference error `hypot(err_i, err_{i+1})` across adjacent grid points.
    pub mean_unpaired_delta_err: f64,
    /// Mean variance reduction factor across adjacent grid points.
    pub mean_variance_reduction: f64,
    /// Detailed pairwise comparison for every adjacent grid pair `(points[i], points[i+1])`.
    pub adjacent_pairs: Vec<CrnPairSummary>,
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

fn tail_indicators(samples: &[f64], q_obs: f64, tail: TailDirection) -> Vec<f64> {
    samples
        .iter()
        .map(|&q| {
            let hit = match tail {
                TailDirection::Right => q >= q_obs - TAIL_EPS,
                TailDirection::Left => q <= q_obs + TAIL_EPS,
            };
            if hit {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

/// Exact sample covariance $\widehat{\mathrm{Cov}}(\bar{x}, \bar{y})$ between two sample means
/// whose first `m = min(x.len(), y.len())` observations are paired on identical toy indices.
fn paired_cov_of_means(x: &[f64], y: &[f64]) -> f64 {
    let nx = x.len();
    let ny = y.len();
    let m = nx.min(ny);
    if m < 2 {
        return 0.0;
    }
    let mf = m as f64;
    let mx: f64 = x[..m].iter().sum::<f64>() / mf;
    let my: f64 = y[..m].iter().sum::<f64>() / mf;
    let sxy: f64 = x[..m]
        .iter()
        .zip(&y[..m])
        .map(|(&a, &b)| (a - mx) * (b - my))
        .sum::<f64>()
        / (mf - 1.0);
    sxy * (mf / ((nx as f64) * (ny as f64)))
}

/// Compute exact paired CRN uncertainty `delta_cls_err`, correlation, and variance-reduction factor
/// between two [`HypoTestPoint`]s evaluated on the same `(seed, toy_index)` latent stream.
pub fn compare_crn_pair(
    pt1: &HypoTestPoint,
    pt2: &HypoTestPoint,
    rule: HybridRule,
    tail: TailDirection,
) -> CrnPairSummary {
    let (metric1, err1) = pt1.metric(rule);
    let (metric2, err2) = pt2.metric(rule);
    let delta_cls = metric2 - metric1;
    let unpaired_delta_err = err1.hypot(err2);
    let paired_sb_toys = pt1.q_sb.len().min(pt2.q_sb.len());
    let paired_b_toys = pt1.q_b.len().min(pt2.q_b.len());

    let (delta_cls_err, correlation) = match rule {
        HybridRule::Pmu => {
            let i1 = tail_indicators(&pt1.q_sb, pt1.q_obs, tail);
            let i2 = tail_indicators(&pt2.q_sb, pt2.q_obs, tail);
            let v1 = paired_cov_of_means(&i1, &i1);
            let v2 = paired_cov_of_means(&i2, &i2);
            let c12 = paired_cov_of_means(&i1, &i2);
            let var_diff = (v1 + v2 - 2.0 * c12).max(0.0);
            let corr = if v1 > 0.0 && v2 > 0.0 {
                (c12 / (v1 * v2).sqrt()).clamp(-1.0, 1.0)
            } else if delta_cls.abs() <= 1e-12 {
                1.0
            } else {
                0.0
            };
            (var_diff.sqrt(), corr)
        }
        HybridRule::Cls => {
            if pt1.clb > 0.0 && pt2.clb > 0.0 {
                let isb1 = tail_indicators(&pt1.q_sb, pt1.q_obs, tail);
                let isb2 = tail_indicators(&pt2.q_sb, pt2.q_obs, tail);
                let ib1 = tail_indicators(&pt1.q_b, pt1.q_obs, tail);
                let ib2 = tail_indicators(&pt2.q_b, pt2.q_obs, tail);

                let a1: Vec<f64> = isb1.into_iter().map(|v| v / pt1.clb).collect();
                let a2: Vec<f64> = isb2.into_iter().map(|v| v / pt2.clb).collect();
                let b1: Vec<f64> = ib1.into_iter().map(|v| -(pt1.cls / pt1.clb) * v).collect();
                let b2: Vec<f64> = ib2.into_iter().map(|v| -(pt2.cls / pt2.clb) * v).collect();

                let v1 = (paired_cov_of_means(&a1, &a1)
                    + paired_cov_of_means(&b1, &b1)
                    + 2.0 * paired_cov_of_means(&a1, &b1))
                .max(0.0);
                let v2 = (paired_cov_of_means(&a2, &a2)
                    + paired_cov_of_means(&b2, &b2)
                    + 2.0 * paired_cov_of_means(&a2, &b2))
                .max(0.0);
                let c12 = paired_cov_of_means(&a1, &a2)
                    + paired_cov_of_means(&b1, &b2)
                    + paired_cov_of_means(&a1, &b2)
                    + paired_cov_of_means(&b1, &a2);
                let var_diff = (v1 + v2 - 2.0 * c12).max(0.0);
                let corr = if v1 > 0.0 && v2 > 0.0 {
                    (c12 / (v1 * v2).sqrt()).clamp(-1.0, 1.0)
                } else if delta_cls.abs() <= 1e-12 {
                    1.0
                } else {
                    0.0
                };
                (var_diff.sqrt(), corr)
            } else {
                (unpaired_delta_err, 0.0)
            }
        }
    };

    let variance_reduction = if delta_cls_err > 1e-15 {
        ((unpaired_delta_err / delta_cls_err).powi(2)).min(1e12)
    } else if unpaired_delta_err > 0.0 {
        1e12
    } else {
        1.0
    };

    CrnPairSummary {
        r1: pt1.r,
        r2: pt2.r,
        metric1,
        metric2,
        delta_cls,
        delta_cls_err,
        unpaired_delta_err,
        variance_reduction,
        correlation,
        paired_sb_toys,
        paired_b_toys,
    }
}

/// Summarize monotonicity, total variation, and paired CRN variance reduction across a
/// [`HybridNewGrid`].
pub fn summarize_crn_grid(
    grid: &HybridNewGrid,
    rule: HybridRule,
    sequence: CrnSequence,
) -> CrnSummary {
    let tail = grid.test_stat.tail_direction();
    let mut monotonicity_violations = 0usize;
    let mut max_inversion = 0.0f64;
    let mut total_variation = 0.0f64;
    let mut adjacent_pairs = Vec::new();

    if grid.points.len() >= 2 {
        adjacent_pairs.reserve(grid.points.len() - 1);
        for w in grid.points.windows(2) {
            let pair = compare_crn_pair(&w[0], &w[1], rule, tail);
            total_variation += pair.delta_cls.abs();
            if pair.delta_cls > 1e-12 {
                monotonicity_violations += 1;
                max_inversion = max_inversion.max(pair.delta_cls);
            }
            adjacent_pairs.push(pair);
        }
    }

    let n_pairs = adjacent_pairs.len() as f64;
    let (mean_paired_delta_err, mean_unpaired_delta_err, mean_variance_reduction) =
        if adjacent_pairs.is_empty() {
            (0.0, 0.0, 1.0)
        } else {
            let mp = adjacent_pairs.iter().map(|p| p.delta_cls_err).sum::<f64>() / n_pairs;
            let mu = adjacent_pairs
                .iter()
                .map(|p| p.unpaired_delta_err)
                .sum::<f64>()
                / n_pairs;
            let mv = adjacent_pairs
                .iter()
                .map(|p| p.variance_reduction)
                .sum::<f64>()
                / n_pairs;
            (mp, mu, mv)
        };

    CrnSummary {
        sequence,
        monotonicity_violations,
        max_inversion,
        total_variation,
        mean_paired_delta_err,
        mean_unpaired_delta_err,
        mean_variance_reduction,
        adjacent_pairs,
    }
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
    validate_eval_opts(model, r, opts)?;
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_model = frozen_opt.as_ref().unwrap_or(model);
    let q_obs = evaluate_test_stat(eval_model, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let poi_name = model.names[model.primary_poi()].clone();

    let state_b = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], opts.toy_mode)?;
    let state_sb = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name, r)],
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        Some(state_b.base_params()),
    )?;
    let slots = CrnSlotMap::from_model(model);
    let shifts = CrnShiftTable::new(opts.seed, slots.total_dims, sequence);

    let (q_sb, q_b) = eval_toy_batch_crn(
        model, r, &state_sb, &state_b, &slots, &shifts, n_sb, n_b, opts, 0, None,
    )?;
    Ok(HypoTestPoint::from_samples(
        r,
        q_obs,
        q_sb,
        q_b,
        opts.test_stat.tail_direction(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn eval_toy_batch_crn(
    model: &Model,
    r: f64,
    state_sb: &ToyGeneratorState,
    state_b: &ToyGeneratorState,
    slots: &CrnSlotMap,
    shifts: &CrnShiftTable,
    n_sb: usize,
    n_b: usize,
    opts: &HybridNewOptions,
    batch_idx: usize,
    cached_b_toys: Option<&[ToyDataset]>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let sb_offset = batch_idx * n_sb;
    let b_offset = batch_idx * n_b;

    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let sb_hint = Some(state_sb.base_params());
    let b_hint = Some(state_b.base_params());
    let sb_metric = if opts.fit_nuisances {
        state_sb.metric(model)
    } else {
        None
    };
    let b_metric = if opts.fit_nuisances {
        state_b.metric(model)
    } else {
        None
    };
    let q_sb: Vec<f64> = (sb_offset..sb_offset + n_sb)
        .into_par_iter()
        .map(|idx| {
            let toy = state_sb.sample_one_crn(model, idx, shifts, slots);
            let toy_model = toy.to_model(eval_base);
            let q = evaluate_test_stat_with_hint_and_metric(
                &toy_model,
                opts.test_stat,
                r,
                sb_hint,
                sb_metric,
            )?;
            if !q.is_finite() {
                return Err(format!(
                    "HybridNew(CRN): non-finite S+B test statistic on toy {idx} at r = {}",
                    g(r, 6)
                ));
            }
            Ok(q)
        })
        .collect::<Result<Vec<f64>, String>>()?;

    let q_b: Vec<f64> = if let Some(cache) = cached_b_toys {
        cache[b_offset..b_offset + n_b]
            .par_iter()
            .enumerate()
            .map(|(k, toy)| {
                let toy_model = toy.to_model(eval_base);
                let q = evaluate_test_stat_with_hint_and_metric(
                    &toy_model,
                    opts.test_stat,
                    r,
                    b_hint,
                    b_metric,
                )?;
                if !q.is_finite() {
                    return Err(format!(
                        "HybridNew(CRN): non-finite B-only test statistic on toy {} at r = {}",
                        b_offset + k,
                        g(r, 6)
                    ));
                }
                Ok(q)
            })
            .collect::<Result<Vec<f64>, String>>()?
    } else {
        (b_offset..b_offset + n_b)
            .into_par_iter()
            .map(|idx| {
                let toy = state_b.sample_one_crn(model, idx, shifts, slots);
                let toy_model = toy.to_model(eval_base);
                let q = evaluate_test_stat_with_hint_and_metric(
                    &toy_model,
                    opts.test_stat,
                    r,
                    b_hint,
                    b_metric,
                )?;
                if !q.is_finite() {
                    return Err(format!(
                        "HybridNew(CRN): non-finite B-only test statistic on toy {idx} at r = {}",
                        g(r, 6)
                    ));
                }
                Ok(q)
            })
            .collect::<Result<Vec<f64>, String>>()?
    };

    Ok((q_sb, q_b))
}

fn ensure_b_toy_cache(
    cache: &mut Vec<ToyDataset>,
    needed: usize,
    model: &Model,
    state_b: &ToyGeneratorState,
    slots: &CrnSlotMap,
    shifts: &CrnShiftTable,
) {
    if cache.len() >= needed {
        return;
    }
    let start = cache.len();
    let more: Vec<ToyDataset> = (start..needed)
        .into_par_iter()
        .map(|idx| state_b.sample_one_crn(model, idx, shifts, slots))
        .collect();
    cache.extend(more);
}

#[allow(clippy::too_many_arguments)]
fn eval_point_adaptive_crn(
    model: &Model,
    r: f64,
    alpha: f64,
    opts: &HybridNewOptions,
    poi_name: &str,
    state_b: &ToyGeneratorState,
    slots: &CrnSlotMap,
    shifts: &CrnShiftTable,
    b_cache: &mut Vec<ToyDataset>,
    start_cache: &mut PreparedStartCache,
) -> Result<HypoTestPoint, String> {
    validate_eval_opts(model, r, opts)?;
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let q_obs = evaluate_test_stat(eval_base, opts.test_stat, r)?;
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    let state_sb = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name.to_string(), r)],
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        start_cache.nearest(r),
    )?;
    start_cache.record(r, state_sb.base_params());
    let tail = opts.test_stat.tail_direction();
    let sb_hint = Some(state_sb.base_params());
    let b_hint = Some(state_b.base_params());
    let sb_metric = if opts.fit_nuisances {
        state_sb.metric(model)
    } else {
        None
    };
    let b_metric = if opts.fit_nuisances {
        state_b.metric(model)
    } else {
        None
    };

    ensure_b_toy_cache(b_cache, n_b, model, state_b, slots, shifts);
    let (mut q_sb, mut q_b) = eval_toy_batch_crn(
        model,
        r,
        &state_sb,
        state_b,
        slots,
        shifts,
        n_sb,
        n_b,
        opts,
        0,
        Some(b_cache.as_slice()),
    )?;
    let mut k_sb = count_tail(&q_sb, q_obs, tail);
    let mut k_b = count_tail(&q_b, q_obs, tail);

    // TOY-01: adaptively expand cached B-only CRN toys when k_b < MIN_CLB_TAIL_COUNT.
    let max_b = max_adaptive_b_toys(opts, n_b);
    if opts.rule == HybridRule::Cls {
        let mut b_step = n_b.max(opts.toys_per_point / 2).max(1);
        while k_b < MIN_CLB_TAIL_COUNT && q_b.len() < max_b {
            let start = q_b.len();
            let target_len = (start + b_step).min(max_b);
            ensure_b_toy_cache(b_cache, target_len, model, state_b, slots, shifts);
            let more_b: Vec<f64> = b_cache[start..target_len]
                .par_iter()
                .enumerate()
                .map(|(k, toy)| {
                    let toy_model = toy.to_model(eval_base);
                    let q = evaluate_test_stat_with_hint_and_metric(
                        &toy_model,
                        opts.test_stat,
                        r,
                        b_hint,
                        b_metric,
                    )?;
                    if !q.is_finite() {
                        return Err(format!(
                            "HybridNew(CRN): non-finite adaptive B-only test statistic on toy {} at r = {}",
                            start + k,
                            g(r, 6)
                        ));
                    }
                    Ok(q)
                })
                .collect::<Result<Vec<f64>, String>>()?;
            k_b += count_tail(&more_b, q_obs, tail);
            q_b.extend(more_b);
            b_step = b_step.saturating_mul(2);
        }
    }

    // Use the exact same adaptive batch budget as standard `eval_point_adaptive` so CRN and
    // standard `HybridNew` remain apples-to-apples for any `cls_acc` setting; because CRN
    // extends the Sobol sequence contiguously (`batch * n .. (batch + 1) * n`), every extra
    // batch further tightens digital-net stratification while preserving full pairing on prefix
    // indices across candidate `r` values.
    let (max_extra_batches, target_err, z_sep) = if opts.cls_acc > 0.0 {
        (8usize, opts.cls_acc, 3.0)
    } else {
        (4usize, 0.1 * alpha, 1.5)
    };
    for batch in 1..=max_extra_batches {
        let (clsb, clsb_err, _clb, _clb_err, cls, cls_err) =
            compute_cls_stats_from_counts(k_sb, q_sb.len(), k_b, q_b.len());
        let (val, err) = match opts.rule {
            HybridRule::Cls => (cls, cls_err),
            HybridRule::Pmu => (clsb, clsb_err),
        };
        if !val.is_finite() {
            break;
        }
        if err <= target_err || (val - alpha).abs() >= z_sep * err.max(target_err) {
            break;
        }
        let b_start = q_b.len();
        let b_end = b_start + n_b;
        ensure_b_toy_cache(b_cache, b_end, model, state_b, slots, shifts);
        let sb_offset = batch * n_sb;
        let more_sb: Vec<f64> = (sb_offset..sb_offset + n_sb)
            .into_par_iter()
            .map(|idx| {
                let toy = state_sb.sample_one_crn(model, idx, shifts, slots);
                let toy_model = toy.to_model(eval_base);
                let q = evaluate_test_stat_with_hint_and_metric(
                    &toy_model,
                    opts.test_stat,
                    r,
                    sb_hint,
                    sb_metric,
                )?;
                if !q.is_finite() {
                    return Err(format!(
                        "HybridNew(CRN): non-finite S+B test statistic on toy {idx} at r = {}",
                        g(r, 6)
                    ));
                }
                Ok(q)
            })
            .collect::<Result<Vec<f64>, String>>()?;
        let more_b: Vec<f64> = b_cache[b_start..b_end]
            .par_iter()
            .enumerate()
            .map(|(k, toy)| {
                let toy_model = toy.to_model(eval_base);
                let q = evaluate_test_stat_with_hint_and_metric(
                    &toy_model,
                    opts.test_stat,
                    r,
                    b_hint,
                    b_metric,
                )?;
                if !q.is_finite() {
                    return Err(format!(
                        "HybridNew(CRN): non-finite B-only test statistic on toy {} at r = {}",
                        b_start + k,
                        g(r, 6)
                    ));
                }
                Ok(q)
            })
            .collect::<Result<Vec<f64>, String>>()?;
        k_sb += count_tail(&more_sb, q_obs, tail);
        k_b += count_tail(&more_b, q_obs, tail);
        q_sb.extend(more_sb);
        q_b.extend(more_b);
    }

    let (clsb, clsb_err, clb, clb_err, cls, cls_err) =
        compute_cls_stats_from_counts(k_sb, q_sb.len(), k_b, q_b.len());
    Ok(HypoTestPoint {
        r,
        q_obs,
        q_sb,
        q_b,
        w_sb: None,
        w_b: None,
        clsb,
        clsb_err,
        clb,
        clb_err,
        cls,
        cls_err,
    })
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
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!(
            "HybridNew(CRN): cl must be in (0, 1), got {}",
            opts.cl
        ));
    }
    if opts.toys_per_point == 0 {
        return Err("HybridNew(CRN): toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(format!(
            "HybridNew(CRN): invalid search range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }
    if matches!(opts.test_stat, TestStatKind::Lhc | TestStatKind::Mlz) && opts.r_max <= 0.0 {
        return Err(format!(
            "HybridNew(CRN): r_max ({}) must be > 0 for testStat {}",
            opts.r_max,
            opts.test_stat.as_str()
        ));
    }
    validate_eval_opts(model, opts.r_max, opts)?;
    if opts.max_iters == 0 {
        return Err("HybridNew(CRN): max_iters must be >= 1".into());
    }
    limit_accuracy(1.0, opts.r_abs_acc, opts.r_rel_acc)?;

    let alpha = 1.0 - opts.cl;
    let mut grid = HybridNewGrid::new(opts.test_stat, opts.toy_mode);
    let poi_name = model.names[model.primary_poi()].clone();
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], opts.toy_mode)?;
    let mut start_cache = PreparedStartCache::new(0.0, state_b.base_params().to_vec());
    let slots = CrnSlotMap::from_model(model);
    let shifts = CrnShiftTable::new(opts.seed, slots.total_dims, sequence);
    let mut b_cache: Vec<ToyDataset> = Vec::new();

    let asym = stats::limits(model, opts.cl, false, true, &crate::quiet)
        .or_else(|_| stats::limits(model, opts.cl, true, true, &crate::quiet))
        .ok();
    let hint = asym
        .and_then(|l| l.observed.or(Some(l.expected[2])))
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0)
        .clamp(opts.r_min + 1e-9 * (opts.r_max - opts.r_min), opts.r_max);
    log(&format!(
        "HybridNew-CRN ({}, {}, {}): target = {}, asymptotic hint r = {}",
        opts.test_stat.as_str(),
        opts.toy_mode.as_str(),
        opts.rule.as_str(),
        g(alpha, 4),
        g(hint, 5)
    ));

    let mut r_lo = opts.r_min;
    let (mut val_lo, mut err_lo) = if opts.rule == HybridRule::Cls && opts.r_min == 0.0 {
        (1.0, 0.0)
    } else {
        let pt = eval_point_adaptive_crn(
            model,
            opts.r_min,
            alpha,
            opts,
            &poi_name,
            &state_b,
            &slots,
            &shifts,
            &mut b_cache,
            &mut start_cache,
        )?;
        let (v, e) = ensure_finite_metric(opts.r_min, &pt, opts)?;
        grid.insert(pt);
        (v, e)
    };
    if val_lo < alpha {
        return Err(format!(
            "HybridNew(CRN): {} = {} at r_min = {} is already below target {}",
            opts.rule.as_str(),
            g(val_lo, 4),
            g(opts.r_min, 5),
            g(alpha, 4)
        ));
    }

    let first_pt = eval_point_adaptive_crn(
        model,
        hint,
        alpha,
        opts,
        &poi_name,
        &state_b,
        &slots,
        &shifts,
        &mut b_cache,
        &mut start_cache,
    )?;
    let (v_hint, e_hint) = ensure_finite_metric(hint, &first_pt, opts)?;
    grid.insert(first_pt);
    log(&format!(
        "  r = {:>10}: {} = {:.4} +/- {:.4}",
        g(hint, 5),
        opts.rule.as_str(),
        v_hint,
        e_hint
    ));

    let (mut r_hi, mut val_hi, mut err_hi);
    if v_hint > alpha {
        r_lo = hint;
        val_lo = v_hint;
        err_lo = e_hint;
        let mut r_try = (hint * 1.5).min(opts.r_max);
        let mut found = None;
        for step in 0..20 {
            if r_try <= r_lo {
                break;
            }
            let pt = eval_point_adaptive_crn(
                model,
                r_try,
                alpha,
                opts,
                &poi_name,
                &state_b,
                &slots,
                &shifts,
                &mut b_cache,
                &mut start_cache,
            )?;
            let (v, e) = ensure_finite_metric(r_try, &pt, opts)?;
            grid.insert(pt);
            log(&format!(
                "  bracket up #{}: r = {:>10}, {} = {:.4} +/- {:.4}",
                step + 1,
                g(r_try, 5),
                opts.rule.as_str(),
                v,
                e
            ));
            if v <= alpha {
                found = Some((r_try, v, e));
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
        let Some((rh, vh, eh)) = found else {
            return Err(format!(
                "HybridNew(CRN): could not bracket upper limit below r_max = {} ({} = {})",
                g(opts.r_max, 5),
                opts.rule.as_str(),
                g(val_lo, 4)
            ));
        };
        r_hi = rh;
        val_hi = vh;
        err_hi = eh;
    } else {
        r_hi = hint;
        val_hi = v_hint;
        err_hi = e_hint;
        let mut r_try = 0.5 * (r_lo + r_hi);
        for _ in 0..16 {
            if r_try <= r_lo + 1e-12 * r_hi.abs().max(1.0) {
                break;
            }
            let pt = eval_point_adaptive_crn(
                model,
                r_try,
                alpha,
                opts,
                &poi_name,
                &state_b,
                &slots,
                &shifts,
                &mut b_cache,
                &mut start_cache,
            )?;
            let (v, e) = ensure_finite_metric(r_try, &pt, opts)?;
            grid.insert(pt);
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

    let mut iterations = 0usize;
    let mut converged = false;
    let mut stop_reason = StopReason::MaxIters;
    let mut last_cls_err = err_lo.max(err_hi);

    for iter in 1..=opts.max_iters {
        let (r_est, _) = interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
        let half_bracket = 0.5 * (r_hi - r_lo);
        if is_converged(r_est, half_bracket, last_cls_err, opts)? {
            converged = true;
            stop_reason = StopReason::Converged;
            break;
        }
        let dr_req = limit_accuracy(r_est, opts.r_abs_acc, opts.r_rel_acc)?;
        if half_bracket <= 0.25 * dr_req {
            // Bracket is already 4x tighter than required in r; avoid collapsing dr to 1e-12
            // when cls_acc cannot be reached at fixed toy budget (`TOY-20`).
            converged = true;
            stop_reason = StopReason::BracketTight;
            break;
        }
        iterations = iter;

        let dr = r_hi - r_lo;
        let r_mid = if val_lo > 0.0 && val_hi > 0.0 && val_lo > val_hi {
            let log_lo = val_lo.ln();
            let log_hi = val_hi.ln();
            let frac = ((alpha.ln() - log_lo) / (log_hi - log_lo)).clamp(0.15, 0.85);
            r_lo + dr * frac
        } else {
            0.5 * (r_lo + r_hi)
        };

        let pt = eval_point_adaptive_crn(
            model,
            r_mid,
            alpha,
            opts,
            &poi_name,
            &state_b,
            &slots,
            &shifts,
            &mut b_cache,
            &mut start_cache,
        )?;
        let (v_mid, e_mid) = ensure_finite_metric(r_mid, &pt, opts)?;
        grid.insert(pt);
        last_cls_err = e_mid;
        log(&format!(
            "  iter {:2}: r = {:>10} [{}, {}]  {} = {:.4} +/- {:.4}",
            iter,
            g(r_mid, 5),
            g(r_lo, 5),
            g(r_hi, 5),
            opts.rule.as_str(),
            v_mid,
            e_mid
        ));

        if v_mid > alpha {
            r_lo = r_mid;
            val_lo = v_mid;
            err_lo = e_mid;
        } else {
            r_hi = r_mid;
            val_hi = v_mid;
            err_hi = e_mid;
        }

        let (r_est_after, _) =
            interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
        let half_after = 0.5 * (r_hi - r_lo);
        if is_converged(r_est_after, half_after, e_mid, opts)? {
            converged = true;
            stop_reason = StopReason::Converged;
            break;
        }
    }

    let (mut observed, mut observed_err) =
        interpolate_crossing(r_lo, val_lo, err_lo, r_hi, val_hi, err_hi, alpha);
    observed_err = observed_err.max(1e-12);

    let mut expected = Vec::with_capacity(opts.expected_quantiles.len());
    if !opts.expected_quantiles.is_empty() {
        ensure_expected_grid_coverage_crn(
            model,
            &mut grid,
            asym,
            observed,
            opts,
            &poi_name,
            &state_b,
            &slots,
            &shifts,
            &mut b_cache,
            &mut start_cache,
        )?;
        for &q in &opts.expected_quantiles {
            if let Ok((lim, err)) = limit_from_grid(&grid, opts.cl, opts.rule, Some(q)) {
                expected.push((q, lim, err));
            }
        }
    }

    if let Ok((grid_obs, grid_err)) = limit_from_grid(&grid, opts.cl, opts.rule, None) {
        observed = grid_obs;
        observed_err = grid_err.max(1e-12);
    }

    let crn = summarize_crn_grid(&grid, opts.rule, sequence);
    log(&format!(
        "  HybridNew-CRN observed limit: r < {} +/- {} @ {:.1}% CL ({}, inversions={})",
        g(observed, 5),
        g(observed_err, 4),
        100.0 * opts.cl,
        stop_reason.as_str(),
        crn.monotonicity_violations
    ));

    let total_toys = grid.total_toys();
    Ok(CrnHybridNewResult {
        result: HybridNewResult {
            observed,
            observed_err,
            expected,
            grid,
            iterations,
            converged,
            stop_reason,
            total_toys,
        },
        crn,
    })
}

#[allow(clippy::too_many_arguments)]
fn ensure_expected_grid_coverage_crn(
    model: &Model,
    grid: &mut HybridNewGrid,
    asym: Option<stats::Limits>,
    observed: f64,
    opts: &HybridNewOptions,
    poi_name: &str,
    state_b: &ToyGeneratorState,
    slots: &CrnSlotMap,
    shifts: &CrnShiftTable,
    b_cache: &mut Vec<ToyDataset>,
    start_cache: &mut PreparedStartCache,
) -> Result<(), String> {
    let (lo_target, hi_target) = if let Some(a) = asym {
        (
            (0.65 * a.expected[0]).max(opts.r_min + 1e-6),
            (1.35 * a.expected[4]).min(opts.r_max),
        )
    } else {
        (
            (0.35 * observed).max(opts.r_min + 1e-6),
            (2.5 * observed).min(opts.r_max),
        )
    };
    if hi_target <= lo_target {
        return Ok(());
    }
    let n_sb = opts.toys_per_point;
    let n_b = n_b_toys_for_point(opts);
    ensure_b_toy_cache(b_cache, n_b, model, state_b, slots, shifts);
    let tail = opts.test_stat.tail_direction();
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let probes = 6usize;
    let step = (hi_target - lo_target) / (probes as f64);
    for k in 0..=probes {
        let r_probe = lo_target + step * k as f64;
        let already_close = grid
            .points
            .iter()
            .any(|p| (p.r - r_probe).abs() < 0.25 * step);
        if !already_close {
            let q_obs = evaluate_test_stat(eval_base, opts.test_stat, r_probe)?;
            let state_sb = ToyGeneratorState::prepare_with_start(
                model,
                &[(poi_name.to_string(), r_probe)],
                opts.toy_mode,
                OtherPoisPolicy::FixExplicitOnly,
                start_cache.nearest(r_probe),
            )?;
            start_cache.record(r_probe, state_sb.base_params());
            let (q_sb, q_b) = eval_toy_batch_crn(
                model,
                r_probe,
                &state_sb,
                state_b,
                slots,
                shifts,
                n_sb,
                n_b,
                opts,
                0,
                Some(b_cache.as_slice()),
            )?;
            grid.insert(HypoTestPoint::from_samples(r_probe, q_obs, q_sb, q_b, tail));
        }
    }
    Ok(())
}

// ---- Importance-Sampled 5-Sigma Discovery Significance (REV-NUM-15) ----

const IS_STREAM_TAG: u64 = 0x15A1_5160_D15C_5EED;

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

    /// Set the Kish ESS warning threshold.
    pub fn with_ess_min_warning(mut self, ess_min_warning: f64) -> Self {
        self.ess_min_warning = ess_min_warning;
        self
    }

    /// Enable or disable nuisance profiling during $q_0$ evaluation.
    pub fn with_fit_nuisances(mut self, fit_nuisances: bool) -> Self {
        self.fit_nuisances = fit_nuisances;
        self
    }
}

/// Result of [`hybrid_new_significance_importance`] (`REV-NUM-15`), enabling exact $4\sigma$–$6\sigma$
/// frequentist discovery significance with $O(10^3)$ toys instead of $O(10^8)$.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ImportanceSampledSignificance {
    /// Observed one-sided discovery test statistic $q_{0,\mathrm{obs}}$.
    pub q0_obs: f64,
    /// Observed best-fit primary POI $\hat{r}_{\mathrm{obs}}$.
    pub r_hat_obs: f64,
    /// Proposal signal strength $\mu_{\mathrm{IS}}$ actually used for the tilted component.
    pub mu_is: f64,
    /// Effective defensive null mixture weight $\alpha = N_0 / N$ actually used.
    pub defensive_fraction: f64,
    /// Total number of IS toys evaluated.
    pub n_toys: usize,
    /// Number of toys landing in the extreme discovery tail $q_0^{(i)} \ge q_{0,\mathrm{obs}}$.
    pub k_tail: usize,
    /// Unbiased importance-sampled background-only $p$-value $\hat{p}_0$.
    pub p_value: f64,
    /// Exact Horvitz–Thompson IS standard error $\sqrt{\widehat{\mathrm{Var}}(\hat{p}_0)}$ (or
    /// conservative finite upper-bound scale when `k_tail == 0` and `q0_obs > 0`).
    pub p_value_err: f64,
    /// One-sided Gaussian significance $Z = \Phi^{-1}(1 - \hat{p}_0)$.
    pub significance: f64,
    /// Propagated uncertainty $\sigma_Z$ on `significance`.
    pub significance_err: f64,
    /// Kish effective sample size among tail hits: $(\sum_{i \in \mathrm{tail}} w_i)^2 / \sum_{i \in \mathrm{tail}} w_i^2$.
    pub ess_tail: f64,
    /// Kish effective sample size across all toys: $(\sum_i w_i)^2 / \sum_i w_i^2$.
    pub ess_total: f64,
    /// Normalization self-check $\frac{1}{N} \sum_{i=1}^N w_i$ (exact expectation is `1.0`).
    pub mean_weight: f64,
    /// Standard error on `mean_weight`.
    pub mean_weight_err: f64,
    /// Maximum individual toy importance weight $\max_i w_i$.
    pub max_weight: f64,
    /// Largest single tail toy's fractional share of the tail probability estimate:
    /// $\max_{i \in \mathrm{tail}} w_i / \sum_{i \in \mathrm{tail}} w_i \in [0, 1]$ (`0.0` if `k_tail == 0`).
    pub max_weight_fraction: f64,
    /// Largest single toy's fractional share of the total weight sum: $\max_i w_i / \sum_i w_i$.
    pub max_total_weight_fraction: f64,
    /// `true` if `k_tail == 0`, `ess_tail < max(cfg.ess_min_warning, 10.0)`, `max_weight_fraction > 0.5`,
    /// or `mean_weight` deviates significantly from `1.0`.
    pub weight_degeneracy_warning: bool,
    /// Human-readable diagnostic warnings (empty when healthy).
    pub warnings: Vec<String>,
}

impl ImportanceSampledSignificance {
    /// Total Kish effective sample size across all toys (alias for [`Self::ess_total`]).
    pub fn ess(&self) -> f64 {
        self.ess_total
    }

    /// Tail Kish effective sample size across tail hits (alias for [`Self::ess_tail`]).
    pub fn tail_ess(&self) -> f64 {
        self.ess_tail
    }

    /// Serialize diagnostics to an RFC 8259 compliant JSON [`Value`].
    pub fn to_json(&self) -> Value {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        json!({
            "q0_obs": opt_num(self.q0_obs),
            "r_hat_obs": opt_num(self.r_hat_obs),
            "mu_is": opt_num(self.mu_is),
            "defensive_fraction": opt_num(self.defensive_fraction),
            "n_toys": self.n_toys,
            "k_tail": self.k_tail,
            "p_value": opt_num(self.p_value),
            "p_value_err": opt_num(self.p_value_err),
            "significance": opt_num(self.significance),
            "significance_err": opt_num(self.significance_err),
            "ess": opt_num(self.ess_total),
            "tail_ess": opt_num(self.ess_tail),
            "ess_total": opt_num(self.ess_total),
            "ess_tail": opt_num(self.ess_tail),
            "mean_weight": opt_num(self.mean_weight),
            "mean_weight_err": opt_num(self.mean_weight_err),
            "max_weight": opt_num(self.max_weight),
            "max_weight_fraction": opt_num(self.max_weight_fraction),
            "max_total_weight_fraction": opt_num(self.max_total_weight_fraction),
            "weight_degeneracy_warning": self.weight_degeneracy_warning,
            "warnings": self.warnings,
        })
    }
}

/// Numerically stable balance-heuristic mixture importance weight
/// $w = \frac{1}{(1 - \alpha) e^{-\Delta\ell} + \alpha}$ where $\Delta\ell = \ln P_0 - \ln P_{\mathrm{tilt}}$.
fn mixture_weight(delta_ell: f64, alpha: f64) -> f64 {
    if delta_ell.is_nan() {
        return 0.0;
    }
    if delta_ell == f64::NEG_INFINITY {
        return 0.0;
    }
    if alpha <= 0.0 {
        return delta_ell.exp();
    }
    if delta_ell == f64::INFINITY || delta_ell > 700.0 {
        return 1.0 / alpha;
    }
    let neg_d = -delta_ell;
    if neg_d > 700.0 {
        // Underflow-safe log-domain tail: (1 - alpha) * exp(neg_d) >> alpha.
        return (delta_ell - (1.0 - alpha).ln()).exp();
    }
    let denom = (1.0 - alpha) * neg_d.exp() + alpha;
    if denom > 0.0 && denom.is_finite() {
        1.0 / denom
    } else {
        0.0
    }
}

fn sample_mean_and_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let mean = xs.iter().sum::<f64>() / nf;
    if n < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0);
    (mean, var)
}

/// Exact log-likelihood ratio $\ln P_0(\mathrm{toy}) - \ln P_{\mathrm{tilt}}(\mathrm{toy})$ for
/// `Frequentist` and `NoSystematics` toys.
fn frequentist_or_stat_log_weight(
    model: &Model,
    toy: &ToyDataset,
    state_0: &ToyGeneratorState,
    state_q: &ToyGeneratorState,
    mode: ToyMode,
) -> f64 {
    let mut delta = 0.0;
    let mu0 = state_0.expected_counts();
    let muq = state_q.expected_counts();
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        delta += poisson_log_pmf_ratio(
            toy.n_obs[j],
            mu0[j],
            muq[j],
            f64::NEG_INFINITY,
            f64::INFINITY,
        );
        if !delta.is_finite() {
            return delta;
        }
    }

    if mode == ToyMode::Frequentist {
        let p0 = state_0.base_params();
        let pq = state_q.base_params();
        for c in &model.constraints {
            if model.is_constraint_ignored(c.index) || model.constant.contains(&c.index) {
                continue;
            }
            let (lo, hi) = model.gobs_bounds[c.index];
            // Matches Combine's RooBifurGauss sigma_down / sigma_up swap when drawing gobs.
            delta += bifur_gauss_log_pdf_ratio(
                toy.gobs[c.index],
                p0[c.index],
                pq[c.index],
                c.sigma_up,
                c.sigma_down,
                lo,
                hi,
            );
        }
        for &k in &model.poisson {
            if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                continue;
            }
            let (lo, hi) = model.gobs_bounds[k];
            delta += poisson_log_pmf_ratio(toy.gobs[k], p0[k], pq[k], lo, hi);
            if !delta.is_finite() {
                return delta;
            }
        }
        for ex in &model.exotic_constraints {
            let k = ex.param_idx();
            if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                continue;
            }
            delta += ex.gobs_log_pdf_ratio(toy.gobs[k], p0[k], pq[k], model.gobs_bounds[k]);
            if !delta.is_finite() {
                return delta;
            }
        }
        let bb0 = state_0.bb_x_hat();
        let bbq = state_q.bb_x_hat();
        for j in 0..model.bins.len() {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                let (lo, hi) = model.bb_effective_bounds(j);
                delta +=
                    bifur_gauss_log_pdf_ratio(toy.bb_gobs[j], bb0[j], bbq[j], 1.0, 1.0, lo, hi);
            }
        }
    }

    delta
}

/// Draw one augmented `(toy, delta_ell)` under `ToyMode::PriorPredictive`, sharing the nuisance
/// prior draw between $P_0$ and $P_{\mathrm{tilt}}$ so the prior cancels identically in the
/// likelihood ratio.
fn sample_prior_predictive_is_toy(
    model: &Model,
    poi_idx: usize,
    mu_is: f64,
    is_defensive: bool,
    index: usize,
    toy_seed: u64,
) -> (ToyDataset, f64) {
    let mut rng = Rng::new(toy_seed);
    let mut params_0 = model.nominal(0.0);
    for (k, val) in params_0.iter_mut().enumerate().take(model.names.len()) {
        if k == poi_idx {
            continue;
        }
        if let Some(drawn) = model.sample_prior_param(k, &mut rng) {
            *val = drawn;
        }
    }
    let mut params_q = params_0.clone();
    params_0[poi_idx] = 0.0;
    params_q[poi_idx] = mu_is;

    let nu_b0 = model.bin_yields(&params_0, true);
    let t0 = model.mc_error(&model.cell_coeffs(&params_0));
    let nu_bq = model.bin_yields(&params_q, true);
    let tq = model.mc_error(&model.cell_coeffs(&params_q));

    let mut n_obs = Vec::with_capacity(model.bins.len());
    let mut delta_ell = 0.0_f64;
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            n_obs.push(model.n_obs[j]);
            continue;
        }
        let x_j = if model.bb[j] {
            match model.bb_frozen[j] {
                Some(v) => v,
                None => {
                    let (lo, hi) = model.bb_effective_bounds(j);
                    crate::model::sample_within(lo, hi, || rng.normal(model.bb_gobs[j], 1.0))
                }
            }
        } else {
            0.0
        };
        let mu0 = (nu_b0[j] + t0[j] * x_j).max(0.0);
        let muq = (nu_bq[j] + tq[j] * x_j).max(0.0);
        let lam_draw = if is_defensive { mu0 } else { muq };
        let n_j = rng.poisson(lam_draw);
        n_obs.push(n_j);
        if delta_ell.is_finite() {
            delta_ell += poisson_log_pmf_ratio(n_j, mu0, muq, f64::NEG_INFINITY, f64::INFINITY);
        }
    }

    let toy = ToyDataset {
        seed: toy_seed,
        index,
        n_obs,
        gobs: model.gobs.clone(),
        bb_gobs: model.bb_gobs.clone(),
        signal_strength: if is_defensive { 0.0 } else { mu_is },
    };
    (toy, delta_ell)
}

/// Compute exact Importance-Sampled frequentist / hybrid discovery significance (`REV-NUM-15`),
/// accurately resolving ultra-rare $4\sigma$–$6\sigma$ tails ($p_0 \sim 10^{-5}$ to $10^{-9}$) with
/// only $O(10^3)$ toys in parallel across `rayon` threads with deterministic per-toy seeds.
pub fn hybrid_new_significance_importance(
    model: &Model,
    cfg: &ImportanceSamplingConfig,
    log: &dyn Fn(&str),
) -> Result<ImportanceSampledSignificance, String> {
    if cfg.n_toys < 2 {
        return Err("hybrid_new_significance_importance: n_toys must be >= 2".into());
    }
    if !cfg.defensive_fraction.is_finite() || !(0.0..=0.9).contains(&cfg.defensive_fraction) {
        return Err(format!(
            "hybrid_new_significance_importance: defensive_fraction must be in [0, 0.9], got {}",
            cfg.defensive_fraction
        ));
    }
    if !cfg.ess_min_warning.is_finite() || cfg.ess_min_warning < 0.0 {
        return Err(format!(
            "hybrid_new_significance_importance: ess_min_warning must be finite and >= 0, got {}",
            cfg.ess_min_warning
        ));
    }
    if let Some(mu) = cfg.mu_is {
        if !mu.is_finite() || mu < 0.0 {
            return Err(format!(
                "hybrid_new_significance_importance: mu_is must be finite and >= 0, got {mu}"
            ));
        }
    }

    let frozen_opt = (!cfg.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let q0_obs = evaluate_test_stat(eval_base, TestStatKind::Mlz, 0.0)?;
    let r_hat_obs = evaluate_best_fit_poi(eval_base)?;
    let mu_is = match cfg.mu_is {
        Some(mu) => mu,
        None => {
            if q0_obs > 0.0 && r_hat_obs > 0.0 {
                r_hat_obs
            } else {
                0.0
            }
        }
    };

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let state_0 = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], cfg.toy_mode)?;
    let state_q = if mu_is == 0.0 {
        state_0.clone()
    } else {
        ToyGeneratorState::prepare_with_start(
            model,
            &[(poi_name, mu_is)],
            cfg.toy_mode,
            OtherPoisPolicy::FixExplicitOnly,
            Some(state_0.base_params()),
        )?
    };

    // Stratified deterministic Owen–Zhou defensive mixture allocation (keeping >= 2 samples in
    // each stratum whenever `n_toys >= 4` so exact stratified Horvitz–Thompson variance is used).
    let (n_tilt, n_defensive, alpha_eff) = if mu_is == 0.0 || cfg.defensive_fraction == 0.0 {
        (cfg.n_toys, 0usize, 0.0)
    } else {
        let min_s = if cfg.n_toys >= 4 { 2usize } else { 1usize };
        let max_s = cfg.n_toys.saturating_sub(min_s).max(min_s);
        let nd = ((cfg.n_toys as f64) * cfg.defensive_fraction)
            .round()
            .clamp(min_s as f64, max_s as f64) as usize;
        (cfg.n_toys - nd, nd, (nd as f64) / (cfg.n_toys as f64))
    };

    // Guard support coverage when pure single-component proposal (alpha == 0) is requested.
    if alpha_eff == 0.0 && cfg.toy_mode != ToyMode::PriorPredictive && mu_is > 0.0 {
        for j in 0..model.bins.len() {
            if !model.channel_mask[j]
                && state_0.expected_counts()[j] > 0.0
                && state_q.expected_counts()[j] <= 0.0
            {
                return Err(format!(
                    "hybrid_new_significance_importance: pure proposal (defensive_fraction=0) has zero expected count in bin '{}' where null expectation is > 0; set defensive_fraction > 0",
                    model.bins[j]
                ));
            }
        }
        if cfg.toy_mode == ToyMode::Frequentist {
            for &k in &model.poisson {
                if !model.is_constraint_ignored(k)
                    && !model.constant.contains(&k)
                    && state_0.base_params()[k] > 0.0
                    && state_q.base_params()[k] <= 0.0
                {
                    return Err(format!(
                        "hybrid_new_significance_importance: pure proposal (defensive_fraction=0) has zero Poisson constraint mean for '{}' where null mean is > 0; set defensive_fraction > 0",
                        model.names[k]
                    ));
                }
            }
        }
    }

    log(&format!(
        "HybridNew-IS ({}, N={}, mu_IS={}, defensive={:.2}): q0_obs = {:.4}, r_hat = {:.4}",
        cfg.toy_mode.as_str(),
        cfg.n_toys,
        g(mu_is, 5),
        alpha_eff,
        q0_obs,
        r_hat_obs
    ));

    // Hoist both Fisher metrics BEFORE entering rayon `into_par_iter()` so `Metric::from_model`
    // is computed once upfront on the calling thread and never nested inside the toy loop (REV-03).
    let metric_0 = if cfg.fit_nuisances {
        state_0.metric(model)
    } else {
        None
    };
    let metric_q = if cfg.fit_nuisances {
        state_q.metric(model)
    } else {
        None
    };

    // Deterministic parallel per-toy evaluation across rayon threads (REV-ARCH-15).
    let samples: Vec<(f64, bool)> = (0..cfg.n_toys)
        .into_par_iter()
        .map(|i| {
            let is_defensive = i >= n_tilt;
            let toy_seed = derive_toy_seed(cfg.seed, IS_STREAM_TAG, i);
            let (toy, delta_ell) = match cfg.toy_mode {
                ToyMode::Frequentist | ToyMode::NoSystematics => {
                    let toy = if is_defensive {
                        state_0.sample_one(model, i, toy_seed)
                    } else {
                        state_q.sample_one(model, i, toy_seed)
                    };
                    let dl = if mu_is == 0.0 {
                        0.0
                    } else {
                        frequentist_or_stat_log_weight(
                            model,
                            &toy,
                            &state_0,
                            &state_q,
                            cfg.toy_mode,
                        )
                    };
                    (toy, dl)
                }
                ToyMode::PriorPredictive => {
                    if mu_is == 0.0 {
                        let toy = state_0.sample_one(model, i, toy_seed);
                        (toy, 0.0)
                    } else {
                        sample_prior_predictive_is_toy(
                            model,
                            poi_idx,
                            mu_is,
                            is_defensive,
                            i,
                            toy_seed,
                        )
                    }
                }
            };
            let w = mixture_weight(delta_ell, alpha_eff);
            let toy_model = toy.to_model(eval_base);
            let (hint, metric) = if is_defensive {
                (state_0.base_params(), metric_0)
            } else {
                (state_q.base_params(), metric_q)
            };
            let q0 = evaluate_test_stat_with_hint_and_metric(
                &toy_model,
                TestStatKind::Mlz,
                0.0,
                Some(hint),
                metric,
            )?;
            if !q0.is_finite() {
                return Err(format!(
                    "hybrid_new_significance_importance: non-finite q0 on toy {i}"
                ));
            }
            let in_tail = q0 >= q0_obs - TAIL_EPS;
            Ok((w, in_tail))
        })
        .collect::<Result<Vec<(f64, bool)>, String>>()?;

    let nf = cfg.n_toys as f64;
    let mut k_tail = 0usize;
    let mut sum_w_all = 0.0;
    let mut sum_w2_all = 0.0;
    let mut sum_w_tail = 0.0;
    let mut sum_w2_tail = 0.0;
    let mut max_weight = 0.0_f64;
    let mut max_tail_weight = 0.0_f64;

    let mut y_all = Vec::with_capacity(cfg.n_toys);
    let mut w_all = Vec::with_capacity(cfg.n_toys);
    for &(w, in_tail) in &samples {
        let y = if in_tail { w } else { 0.0 };
        y_all.push(y);
        w_all.push(w);
        sum_w_all += w;
        sum_w2_all += w * w;
        if w > max_weight {
            max_weight = w;
        }
        if in_tail {
            k_tail += 1;
            sum_w_tail += w;
            sum_w2_tail += w * w;
            if w > max_tail_weight {
                max_tail_weight = w;
            }
        }
    }

    let p_value = (sum_w_tail / nf).min(1.0);
    let mean_weight = sum_w_all / nf;

    let (var_p, var_w) = if n_defensive >= 2 && n_tilt >= 2 {
        let (_, var_y_tilt) = sample_mean_and_var(&y_all[..n_tilt]);
        let (_, var_y_def) = sample_mean_and_var(&y_all[n_tilt..]);
        let (_, var_w_tilt) = sample_mean_and_var(&w_all[..n_tilt]);
        let (_, var_w_def) = sample_mean_and_var(&w_all[n_tilt..]);
        let a1 = 1.0 - alpha_eff;
        let vp = a1 * a1 * var_y_tilt / (n_tilt as f64)
            + alpha_eff * alpha_eff * var_y_def / (n_defensive as f64);
        let vw = a1 * a1 * var_w_tilt / (n_tilt as f64)
            + alpha_eff * alpha_eff * var_w_def / (n_defensive as f64);
        (vp, vw)
    } else {
        let (_, vy) = sample_mean_and_var(&y_all);
        let (_, vw) = sample_mean_and_var(&w_all);
        (vy / nf, vw / nf)
    };

    // Never fabricate zero error when k_tail == 0 on a genuine excess (q0_obs > 0) or when
    // tail weights collapse: fall back to the exact Clopper-Pearson / weight-envelope scale.
    let p_value_err = if var_p > 0.0 && var_p.is_finite() {
        var_p.sqrt()
    } else if k_tail == 0 && q0_obs > TAIL_EPS {
        let cp_zero = 1.0 - (1.0 - 0.682_689_492_137_086_f64).powf(1.0 / nf);
        let scale = if alpha_eff > 0.0 {
            1.0 / alpha_eff
        } else {
            max_weight.max(1.0)
        };
        (cp_zero * scale).min(1.0)
    } else if k_tail > 0 && k_tail < cfg.n_toys && sum_w2_tail > 0.0 {
        (sum_w2_tail / (nf * nf)).sqrt()
    } else {
        0.0
    };
    let mean_weight_err = if var_w > 0.0 && var_w.is_finite() {
        var_w.sqrt()
    } else {
        0.0
    };

    let ess_tail = if sum_w2_tail > 0.0 {
        (sum_w_tail * sum_w_tail) / sum_w2_tail
    } else {
        0.0
    };
    let ess_total = if sum_w2_all > 0.0 {
        (sum_w_all * sum_w_all) / sum_w2_all
    } else {
        0.0
    };
    let max_weight_fraction = if sum_w_tail > 0.0 {
        (max_tail_weight / sum_w_tail).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let max_total_weight_fraction = if sum_w_all > 0.0 {
        (max_weight / sum_w_all).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let p_to_z = |p: f64| -> f64 {
        if p <= 0.0 || p >= 0.5 {
            0.0
        } else {
            norm_isf(p)
        }
    };

    let (significance, significance_err) = if k_tail == 0 || p_value <= 0.0 {
        (0.0, 0.0)
    } else if p_value >= 0.5 {
        let p_lo = (p_value - p_value_err).max(1e-300);
        (0.0, p_to_z(p_lo))
    } else {
        let z = p_to_z(p_value);
        let p_hi = (p_value + p_value_err).min(1.0);
        let p_lo = p_value - p_value_err;
        let z_err = if p_lo > 0.0 {
            let z_hi = p_to_z(p_lo);
            let z_lo = p_to_z(p_hi);
            0.5 * (z_hi - z_lo).abs()
        } else {
            let delta_z = p_value_err * (2.0 * std::f64::consts::PI).sqrt() * (0.5 * z * z).exp();
            let one_sided = (z - p_to_z(p_hi)).abs();
            if delta_z.is_finite() {
                delta_z.max(one_sided)
            } else {
                one_sided
            }
        };
        (z, z_err)
    };

    let mut warnings = Vec::new();
    let eff_ess_min = cfg.ess_min_warning.max(10.0);
    if k_tail == 0 {
        warnings.push(format!(
            "importance sampling produced 0 tail hits out of {} toys (mu_IS = {}); increase mu_IS closer to r_hat = {}",
            cfg.n_toys,
            g(mu_is, 5),
            g(r_hat_obs, 5)
        ));
    } else if ess_tail < eff_ess_min {
        warnings.push(format!(
            "low tail effective sample size: ESS_tail = {:.1} < {:.1} ({} tail hits, max_weight_fraction = {:.3}); consider increasing n_toys or adjusting mu_IS",
            ess_tail, eff_ess_min, k_tail, max_weight_fraction
        ));
    }
    if k_tail > 0 && q0_obs > TAIL_EPS && max_weight_fraction > 0.5 {
        warnings.push(format!(
            "severe IS tail weight concentration: single toy carries {:.1}% of total tail weight (max_weight_fraction = {:.3})",
            100.0 * max_weight_fraction,
            max_weight_fraction
        ));
    }
    let mean_w_tol = 4.0 * mean_weight_err.max(0.05);
    if (mean_weight - 1.0).abs() > mean_w_tol {
        warnings.push(format!(
            "importance weight self-check deviation: mean_weight = {:.4} +/- {:.4} (expected 1.0); enable defensive_fraction > 0 or increase n_toys",
            mean_weight, mean_weight_err
        ));
    }
    let weight_degeneracy_warning = !warnings.is_empty();

    log(&format!(
        "  HybridNew-IS: p0 = {:.4e} +/- {:.4e}, Z = {:.3} +/- {:.3} sigma (k_tail={}, ESS_tail={:.1}, max_w_frac={:.3}, mean_w={:.4})",
        p_value, p_value_err, significance, significance_err, k_tail, ess_tail, max_weight_fraction, mean_weight
    ));

    Ok(ImportanceSampledSignificance {
        q0_obs,
        r_hat_obs,
        mu_is,
        defensive_fraction: alpha_eff,
        n_toys: cfg.n_toys,
        k_tail,
        p_value,
        p_value_err,
        significance,
        significance_err,
        ess_tail,
        ess_total,
        mean_weight,
        mean_weight_err,
        max_weight,
        max_weight_fraction,
        max_total_weight_fraction,
        weight_degeneracy_warning,
        warnings,
    })
}

// ---- Importance-Sampled CLs / CLb Evaluation for Deficit Regimes (Wave 5 / TOY-04) ----

const IS_CLS_SB_STREAM_TAG: u64 = 0x15C1_5B5B_D3F1_C171;
const IS_CLS_B_STREAM_TAG: u64 = 0x15C1_B0B0_D3F1_C172;
const IS_CLS_DEFENSIVE_FRACTION: f64 = 0.15;

/// Result of [`eval_hypo_test_importance`]: exact unbiased importance-sampled `CLs+b`, `CLb`,
/// and `CLs` at a single signal-strength point `r`, with Kish effective sample sizes, tail weight
/// concentration diagnostics, and Horvitz–Thompson uncertainties for both S+B and B-only ensembles.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ImportanceHypoTestPoint {
    /// Tested signal strength `r`.
    pub r: f64,
    /// Observed test statistic $q_{\mathrm{obs}}$ on data ($2\Delta\mathrm{NLL}$ scale).
    pub q_obs: f64,
    /// Unbiased importance-sampled $\mathrm{CL}_{s+b} = p_\mu$.
    pub clsb: f64,
    /// Exact stratified Horvitz–Thompson standard error on $\mathrm{CL}_{s+b}$.
    pub clsb_err: f64,
    /// Unbiased importance-sampled $\mathrm{CL}_b = 1 - p_b$.
    pub clb: f64,
    /// Exact stratified Horvitz–Thompson standard error on $\mathrm{CL}_b$.
    pub clb_err: f64,
    /// $\mathrm{CL}_s = \mathrm{CL}_{s+b} / \mathrm{CL}_b$ (`f64::NAN` if $\mathrm{CL}_b = 0$).
    pub cls: f64,
    /// Exact propagated error on $\mathrm{CL}_s$ (`f64::NAN` if $\mathrm{CL}_b = 0$).
    pub cls_err: f64,
    /// Number of S+B toys landing in the observed exclusion tail.
    pub k_sb_tail: usize,
    /// Total S+B IS toys evaluated.
    pub n_sb_toys: usize,
    /// Number of B-only toys landing in the observed exclusion tail.
    pub k_b_tail: usize,
    /// Total B-only IS toys evaluated.
    pub n_b_toys: usize,
    /// Exponential tilting parameter $\eta_{SB}$ applied to S+B bin rates (`0.0` if untilted).
    pub tilt_eta_sb: f64,
    /// Exponential tilting parameter $\eta_B$ applied to B-only bin rates (`0.0` if untilted).
    pub tilt_eta_b: f64,
    /// Kish effective sample size across all S+B toys.
    pub ess_sb: f64,
    /// Kish effective sample size across S+B tail hits.
    pub tail_ess_sb: f64,
    /// Largest single S+B tail toy's fractional share of $\mathrm{CL}_{s+b}$.
    pub max_weight_fraction_sb: f64,
    /// Normalization self-check $\frac{1}{N_{SB}}\sum w_i$ for S+B toys (exact expectation `1.0`).
    pub mean_weight_sb: f64,
    /// Standard error on `mean_weight_sb`.
    pub mean_weight_sb_err: f64,
    /// Kish effective sample size across all B-only toys.
    pub ess_b: f64,
    /// Kish effective sample size across B-only tail hits.
    pub tail_ess_b: f64,
    /// Largest single B-only tail toy's fractional share of $\mathrm{CL}_b$.
    pub max_weight_fraction_b: f64,
    /// Normalization self-check $\frac{1}{N_B}\sum w_i$ for B-only toys (exact expectation `1.0`).
    pub mean_weight_b: f64,
    /// Standard error on `mean_weight_b`.
    pub mean_weight_b_err: f64,
    /// `true` if either S+B or B-only exhibits zero tail hits, `tail_ess < 10`, severe weight
    /// concentration (`max_weight_fraction > 0.5`), or weight normalization drift.
    pub weight_degeneracy_warning: bool,
    /// Human-readable IS diagnostic warnings (empty when healthy).
    pub warnings: Vec<String>,
    /// Toy test-statistic values under the S+B proposal.
    pub q_sb: Vec<f64>,
    /// Importance weights paired with `q_sb`.
    pub w_sb: Vec<f64>,
    /// Toy test-statistic values under the B-only proposal.
    pub q_b: Vec<f64>,
    /// Importance weights paired with `q_b`.
    pub w_b: Vec<f64>,
}

impl ImportanceHypoTestPoint {
    /// Convert into a standard [`HypoTestPoint`] preserving the exact IS-computed `clsb`, `clb`,
    /// `cls`, their Horvitz–Thompson uncertainties, and the paired importance weights `w_sb`/`w_b`
    /// (`REV-02`).
    pub fn to_hypo_test_point(&self) -> HypoTestPoint {
        HypoTestPoint {
            r: self.r,
            q_obs: self.q_obs,
            q_sb: self.q_sb.clone(),
            q_b: self.q_b.clone(),
            w_sb: (self.tilt_eta_sb != 0.0).then(|| self.w_sb.clone()),
            w_b: (self.tilt_eta_b != 0.0).then(|| self.w_b.clone()),
            clsb: self.clsb,
            clsb_err: self.clsb_err,
            clb: self.clb,
            clb_err: self.clb_err,
            cls: self.cls,
            cls_err: self.cls_err,
        }
    }

    /// Serialize to RFC 8259 compliant JSON [`Value`].
    pub fn to_json(&self) -> Value {
        let opt_num = |v: f64| -> Value {
            if v.is_finite() {
                json!(v)
            } else {
                Value::Null
            }
        };
        json!({
            "r": opt_num(self.r),
            "q_obs": opt_num(self.q_obs),
            "clsb": opt_num(self.clsb),
            "clsb_err": opt_num(self.clsb_err),
            "clb": opt_num(self.clb),
            "clb_err": opt_num(self.clb_err),
            "cls": opt_num(self.cls),
            "cls_err": opt_num(self.cls_err),
            "k_sb_tail": self.k_sb_tail,
            "n_sb_toys": self.n_sb_toys,
            "k_b_tail": self.k_b_tail,
            "n_b_toys": self.n_b_toys,
            "tilt_eta_sb": opt_num(self.tilt_eta_sb),
            "tilt_eta_b": opt_num(self.tilt_eta_b),
            "ess_sb": opt_num(self.ess_sb),
            "tail_ess_sb": opt_num(self.tail_ess_sb),
            "max_weight_fraction_sb": opt_num(self.max_weight_fraction_sb),
            "mean_weight_sb": opt_num(self.mean_weight_sb),
            "mean_weight_sb_err": opt_num(self.mean_weight_sb_err),
            "ess_b": opt_num(self.ess_b),
            "tail_ess_b": opt_num(self.tail_ess_b),
            "max_weight_fraction_b": opt_num(self.max_weight_fraction_b),
            "mean_weight_b": opt_num(self.mean_weight_b),
            "mean_weight_b_err": opt_num(self.mean_weight_b_err),
            "weight_degeneracy_warning": self.weight_degeneracy_warning,
            "warnings": self.warnings,
        })
    }
}

/// Compute per-bin Neyman–Pearson log-ratio direction $v_j = \ln(\lambda^{(SB)}_j / \lambda^{(B)}_j)$
/// across unmasked bins (`0.0` in signal-free control regions so control bins are never tilted).
fn neyman_pearson_tilt_direction(model: &Model, exp_b: &[f64], exp_sb: &[f64]) -> Vec<f64> {
    let mut v = vec![0.0_f64; model.bins.len()];
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        let lb = exp_b[j].max(0.0);
        let lsb = exp_sb[j].max(0.0);
        if lsb > lb + 1e-12 {
            if lb > 1e-12 {
                v[j] = (lsb / lb).ln();
            } else {
                v[j] = 1.0;
            }
        }
    }
    v
}

/// Solve the 1D monotone saddle-point equation $\sum_j v_j \lambda_j e^{\eta v_j} = T_{\mathrm{goal}}$
/// for the Neyman–Pearson exponential tilt scalar $\eta$, shifting `target_exp` gently toward the
/// observed data deficit (or upward excess for `TestStatKind::Mlz`).
///
/// Returns `0.0` when observed data does not lie in the extreme tail of `target_exp`.
fn solve_np_tilt_eta(model: &Model, target_exp: &[f64], v: &[f64], upward_tail: bool) -> f64 {
    let mut t_obs = 0.0_f64;
    let mut t_0 = 0.0_f64;
    let mut var_t = 0.0_f64;
    let mut sum_lam_sig = 0.0_f64;
    let mut v_max = 0.0_f64;

    for j in 0..model.bins.len() {
        if model.channel_mask[j] || v[j] <= 0.0 {
            continue;
        }
        let lam = target_exp[j].max(0.0);
        if lam <= 0.0 {
            continue;
        }
        t_obs += v[j] * model.n_obs[j].max(0.0);
        t_0 += v[j] * lam;
        var_t += v[j] * v[j] * lam;
        sum_lam_sig += lam;
        if v[j] > v_max {
            v_max = v[j];
        }
    }
    if t_0 <= 0.0 || var_t <= 0.0 || v_max <= 0.0 {
        return 0.0;
    }
    let sd_t = var_t.sqrt();

    let eval_t = |eta: f64| -> f64 {
        let mut s = 0.0_f64;
        for j in 0..model.bins.len() {
            if model.channel_mask[j] || v[j] <= 0.0 {
                continue;
            }
            let lam = target_exp[j].max(0.0);
            if lam > 0.0 {
                let arg = (eta * v[j]).clamp(-50.0, 50.0);
                s += v[j] * lam * arg.exp();
            }
        }
        s
    };

    if upward_tail {
        if t_obs <= t_0 + 0.5 * sd_t {
            return 0.0;
        }
        let t_goal = t_obs;
        let mut lo = 0.0_f64;
        let mut hi = (1.0 / v_max).min(20.0);
        while eval_t(hi) < t_goal && hi < 50.0 / v_max {
            lo = hi;
            hi = (hi * 2.0).min(50.0 / v_max);
        }
        if eval_t(hi) < t_goal {
            return hi;
        }
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if eval_t(mid) < t_goal {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    } else {
        // Exclusion downward deficit tail: tilt when observed score is below target expectation.
        if t_obs >= t_0 - 0.5 * sd_t {
            return 0.0;
        }
        let mean_v = t_0 / sum_lam_sig.max(1e-12);
        // Keep total tilted signal-bin rate >= 0.5 so even n_obs == 0 retains rich tail support.
        let t_floor = (0.5 * mean_v).min(0.5 * t_0);
        let t_goal = t_obs.max(t_floor).min(t_0);
        let mut hi = 0.0_f64;
        let mut lo = -(1.0 / v_max).min(20.0);
        let lo_limit = -40.0 / v_max;
        while eval_t(lo) > t_goal && lo > lo_limit {
            hi = lo;
            lo = (lo * 2.0).max(lo_limit);
        }
        if eval_t(lo) > t_goal {
            return lo;
        }
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            if eval_t(mid) > t_goal {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Build an exponentially tilted proposal [`ToyGeneratorState`] from `state_target` with tilt
/// scalar `eta` along `v`, gently shifting frequentist global-observable centers toward observed
/// `model.gobs` / `model.bb_gobs` when `eta != 0.0`.
fn build_tilted_proposal_state(
    model: &Model,
    state_target: &ToyGeneratorState,
    v: &[f64],
    eta: f64,
    mode: ToyMode,
) -> ToyGeneratorState {
    if eta == 0.0 || mode == ToyMode::PriorPredictive {
        return state_target.clone();
    }
    let exp_target = state_target.expected_counts();
    let mut exp_tilt = Vec::with_capacity(exp_target.len());
    for (j, &lam) in exp_target.iter().enumerate() {
        let lam_pos = lam.max(0.0);
        if !model.channel_mask[j] && v[j] > 0.0 && lam_pos > 0.0 {
            let arg = (eta * v[j]).clamp(-50.0, 50.0);
            let shifted = (lam_pos * arg.exp()).max(1e-6 * lam_pos);
            exp_tilt.push(shifted);
        } else {
            exp_tilt.push(lam_pos);
        }
    }

    let mut params_tilt = state_target.base_params().to_vec();
    let mut bb_tilt = state_target.bb_x_hat().to_vec();

    if mode == ToyMode::Frequentist {
        // Gently shift constrained global-observable generating centers toward the observed
        // `model.gobs` / `model.bb_gobs` so toys populate the joint data+nuisance tail region.
        let tau_g = 0.7_f64;
        for c in &model.constraints {
            if model.is_constraint_ignored(c.index) || model.constant.contains(&c.index) {
                continue;
            }
            let (lo, hi) = model.gobs_bounds[c.index];
            let shifted = (1.0 - tau_g) * params_tilt[c.index] + tau_g * model.gobs[c.index];
            params_tilt[c.index] = shifted.clamp(lo, hi);
        }
        for &k in &model.poisson {
            if model.is_constraint_ignored(k) || model.constant.contains(&k) {
                continue;
            }
            let mu0 = params_tilt[k].max(0.0);
            if mu0 > 0.0 {
                let (lo, hi) = model.gobs_bounds[k];
                let g_obs = model.gobs[k].max(0.5_f64.min(0.5 * mu0));
                let shifted = ((1.0 - tau_g) * mu0 + tau_g * g_obs)
                    .max(1e-6 * mu0)
                    .clamp(lo, hi);
                params_tilt[k] = shifted;
            }
        }
        for j in 0..model.bins.len().min(bb_tilt.len()) {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                let (lo, hi) = model.bb_effective_bounds(j);
                let shifted = (1.0 - tau_g) * bb_tilt[j] + tau_g * model.bb_gobs[j];
                bb_tilt[j] = shifted.clamp(lo, hi);
            }
        }
    }

    state_target.with_proposal(params_tilt, exp_tilt, bb_tilt)
}

/// Sample one `PriorPredictive` toy with conditional Neyman–Pearson exponential tilting `eta`
/// along `v` (nuisance prior draw shared between target and proposal so the prior cancels exactly).
#[allow(clippy::too_many_arguments)]
fn sample_prior_predictive_tilted_toy(
    model: &Model,
    poi_idx: usize,
    r_hyp: f64,
    v: &[f64],
    eta: f64,
    is_defensive: bool,
    index: usize,
    toy_seed: u64,
) -> (ToyDataset, f64) {
    let mut rng = Rng::new(toy_seed);
    let mut params = model.nominal(r_hyp);
    for (k, val) in params.iter_mut().enumerate().take(model.names.len()) {
        if k == poi_idx {
            continue;
        }
        if let Some(drawn) = model.sample_prior_param(k, &mut rng) {
            *val = drawn;
        }
    }
    params[poi_idx] = r_hyp;

    let nu_b = model.bin_yields(&params, true);
    let t = model.mc_error(&model.cell_coeffs(&params));
    let mut n_obs = Vec::with_capacity(model.bins.len());
    let mut delta_ell = 0.0_f64;

    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            n_obs.push(model.n_obs[j]);
            continue;
        }
        let x_j = if model.bb[j] {
            match model.bb_frozen[j] {
                Some(val) => val,
                None => {
                    let (lo, hi) = model.bb_effective_bounds(j);
                    crate::model::sample_within(lo, hi, || rng.normal(model.bb_gobs[j], 1.0))
                }
            }
        } else {
            0.0
        };
        let mu_target = (nu_b[j] + t[j] * x_j).max(0.0);
        let mu_tilt = if eta != 0.0 && v[j] > 0.0 && mu_target > 0.0 {
            let arg = (eta * v[j]).clamp(-50.0, 50.0);
            (mu_target * arg.exp()).max(1e-6 * mu_target)
        } else {
            mu_target
        };
        let lam_draw = if is_defensive { mu_target } else { mu_tilt };
        let n_j = rng.poisson(lam_draw);
        n_obs.push(n_j);
        if eta != 0.0 && delta_ell.is_finite() {
            delta_ell +=
                poisson_log_pmf_ratio(n_j, mu_target, mu_tilt, f64::NEG_INFINITY, f64::INFINITY);
        }
    }

    let toy = ToyDataset {
        seed: toy_seed,
        index,
        n_obs,
        gobs: model.gobs.clone(),
        bb_gobs: model.bb_gobs.clone(),
        signal_strength: r_hyp,
    };
    (toy, delta_ell)
}

struct IsEnsembleStats {
    p_hat: f64,
    p_err: f64,
    k_tail: usize,
    ess: f64,
    tail_ess: f64,
    max_weight_fraction: f64,
    mean_weight: f64,
    mean_weight_err: f64,
    q_vals: Vec<f64>,
    weights: Vec<f64>,
}

/// Evaluate one importance-sampled tail probability ensemble (either S+B or B-only) with exact
/// Owen–Zhou defensive mixture stratification and Horvitz–Thompson variance estimation.
#[allow(clippy::too_many_arguments)]
fn eval_is_tail_ensemble(
    model: &Model,
    eval_base: &Model,
    r_test: f64,
    r_hyp: f64,
    q_obs: f64,
    state_target: &ToyGeneratorState,
    state_tilt: &ToyGeneratorState,
    v: &[f64],
    eta: f64,
    n_toys: usize,
    opts: &HybridNewOptions,
    stream_tag: u64,
    label: &str,
) -> Result<IsEnsembleStats, String> {
    let tail = opts.test_stat.tail_direction();
    let poi_idx = model.primary_poi();
    let tilted = eta != 0.0;

    let (n_tilt, n_defensive, alpha_eff) = if !tilted {
        (0usize, n_toys, 1.0)
    } else {
        let min_s = if n_toys >= 4 { 2usize } else { 1usize };
        let max_s = n_toys.saturating_sub(min_s).max(min_s);
        let nd = ((n_toys as f64) * IS_CLS_DEFENSIVE_FRACTION)
            .round()
            .clamp(min_s as f64, max_s as f64) as usize;
        (n_toys - nd, nd, (nd as f64) / (n_toys as f64))
    };

    let target_hint = Some(state_target.base_params());
    let target_metric = if opts.fit_nuisances {
        state_target.metric(model)
    } else {
        None
    };

    let raw: Vec<(f64, f64, bool)> = (0..n_toys)
        .into_par_iter()
        .map(|i| {
            let is_defensive = !tilted || i >= n_tilt;
            let toy_seed = derive_toy_seed(opts.seed, stream_tag, i);
            let (toy, delta_ell) = match opts.toy_mode {
                ToyMode::Frequentist | ToyMode::NoSystematics => {
                    let toy = if is_defensive {
                        state_target.sample_one(model, i, toy_seed)
                    } else {
                        state_tilt.sample_one(model, i, toy_seed)
                    };
                    let dl = if !tilted {
                        0.0
                    } else {
                        frequentist_or_stat_log_weight(
                            model,
                            &toy,
                            state_target,
                            state_tilt,
                            opts.toy_mode,
                        )
                    };
                    (toy, dl)
                }
                ToyMode::PriorPredictive => {
                    if !tilted {
                        let toy = state_target.sample_one(model, i, toy_seed);
                        (toy, 0.0)
                    } else {
                        sample_prior_predictive_tilted_toy(
                            model,
                            poi_idx,
                            r_hyp,
                            v,
                            eta,
                            is_defensive,
                            i,
                            toy_seed,
                        )
                    }
                }
            };
            let w = if !tilted {
                1.0
            } else {
                mixture_weight(delta_ell, alpha_eff)
            };
            let toy_model = toy.to_model(eval_base);
            let q = evaluate_test_stat_with_hint_and_metric(
                &toy_model,
                opts.test_stat,
                r_test,
                target_hint,
                target_metric,
            )?;
            if !q.is_finite() {
                return Err(format!(
                    "eval_hypo_test_importance: non-finite {label} test statistic on toy {i} at r = {}",
                    g(r_test, 6)
                ));
            }
            let in_tail = match tail {
                TailDirection::Right => q >= q_obs - TAIL_EPS,
                TailDirection::Left => q <= q_obs + TAIL_EPS,
            };
            Ok((q, w, in_tail))
        })
        .collect::<Result<Vec<(f64, f64, bool)>, String>>()?;

    let nf = n_toys as f64;
    let mut k_tail = 0usize;
    let mut sum_w_all = 0.0_f64;
    let mut sum_w2_all = 0.0_f64;
    let mut sum_w_tail = 0.0_f64;
    let mut sum_w2_tail = 0.0_f64;
    let mut max_w_all = 0.0_f64;
    let mut max_w_tail = 0.0_f64;

    let mut q_vals = Vec::with_capacity(n_toys);
    let mut weights = Vec::with_capacity(n_toys);
    let mut y_all = Vec::with_capacity(n_toys);

    for &(q, w, in_tail) in &raw {
        q_vals.push(q);
        weights.push(w);
        let y = if in_tail { w } else { 0.0 };
        y_all.push(y);
        sum_w_all += w;
        sum_w2_all += w * w;
        if w > max_w_all {
            max_w_all = w;
        }
        if in_tail {
            k_tail += 1;
            sum_w_tail += w;
            sum_w2_tail += w * w;
            if w > max_w_tail {
                max_w_tail = w;
            }
        }
    }

    let p_hat = (sum_w_tail / nf).min(1.0);
    let mean_weight = sum_w_all / nf;

    let (p_err, mean_weight_err) = if !tilted {
        // Exact Clopper–Pearson 1-sigma error for untilted unweighted toys (consistent with TOY-01).
        let (_, _, err) = clopper_pearson_1sigma(k_tail, n_toys);
        (err, 0.0)
    } else {
        let (var_p, var_w) = if n_defensive >= 2 && n_tilt >= 2 {
            let (_, var_y_tilt) = sample_mean_and_var(&y_all[..n_tilt]);
            let (_, var_y_def) = sample_mean_and_var(&y_all[n_tilt..]);
            let (_, var_w_tilt) = sample_mean_and_var(&weights[..n_tilt]);
            let (_, var_w_def) = sample_mean_and_var(&weights[n_tilt..]);
            let a1 = 1.0 - alpha_eff;
            let vp = a1 * a1 * var_y_tilt / (n_tilt as f64)
                + alpha_eff * alpha_eff * var_y_def / (n_defensive as f64);
            let vw = a1 * a1 * var_w_tilt / (n_tilt as f64)
                + alpha_eff * alpha_eff * var_w_def / (n_defensive as f64);
            (vp, vw)
        } else {
            let (_, vy) = sample_mean_and_var(&y_all);
            let (_, vw) = sample_mean_and_var(&weights);
            (vy / nf, vw / nf)
        };
        let pe = if var_p > 0.0 && var_p.is_finite() {
            var_p.sqrt()
        } else if k_tail == 0 {
            let cp_zero = 1.0 - (1.0 - 0.682_689_492_137_086_f64).powf(1.0 / nf);
            let scale = if alpha_eff > 0.0 {
                1.0 / alpha_eff
            } else {
                max_w_all.max(1.0)
            };
            (cp_zero * scale).min(1.0)
        } else if k_tail < n_toys && sum_w2_tail > 0.0 {
            (sum_w2_tail / (nf * nf)).sqrt()
        } else {
            0.0
        };
        let we = if var_w > 0.0 && var_w.is_finite() {
            var_w.sqrt()
        } else {
            0.0
        };
        (pe, we)
    };

    let ess = if sum_w2_all > 0.0 {
        (sum_w_all * sum_w_all) / sum_w2_all
    } else {
        0.0
    };
    let tail_ess = if sum_w2_tail > 0.0 {
        (sum_w_tail * sum_w_tail) / sum_w2_tail
    } else {
        0.0
    };
    let max_weight_fraction = if sum_w_tail > 0.0 {
        (max_w_tail / sum_w_tail).clamp(0.0, 1.0)
    } else {
        0.0
    };

    Ok(IsEnsembleStats {
        p_hat,
        p_err,
        k_tail,
        ess,
        tail_ess,
        max_weight_fraction,
        mean_weight,
        mean_weight_err,
        q_vals,
        weights,
    })
}

/// Evaluate a single hypothesis-test point at signal strength `r` using **Importance Sampling**
/// (Neyman–Pearson 1D exponential tilting + Owen–Zhou defensive mixture) to accurately resolve
/// `CLb ≈ 0` data-deficit regimes and extreme `CLs+b` tails where unweighted toys hit zero tail
/// counts (`TOY-04`, Wave 5 companion to `TOY-01`).
pub fn eval_hypo_test_importance(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
) -> Result<ImportanceHypoTestPoint, String> {
    // Allow direct invocation regardless of `opts.use_importance_sampling`, while still enforcing
    // basic parameter and `toys_per_point` validity.
    let mut check_opts = opts.clone();
    check_opts.use_crn = false;
    check_opts.use_importance_sampling = true;
    validate_eval_opts(model, r, &check_opts)?;
    if opts.toys_per_point < 2 {
        return Err("eval_hypo_test_importance: toys_per_point must be >= 2".into());
    }
    let poi_name = model.names[model.primary_poi()].clone();
    let state_b = ToyGeneratorState::prepare(model, &[(poi_name.clone(), 0.0)], opts.toy_mode)?;
    let mut start_cache = PreparedStartCache::new(0.0, state_b.base_params().to_vec());
    eval_hypo_test_importance_with_states(
        model,
        r,
        &check_opts,
        &poi_name,
        &state_b,
        &mut start_cache,
    )
}

fn eval_hypo_test_importance_with_states(
    model: &Model,
    r: f64,
    opts: &HybridNewOptions,
    poi_name: &str,
    state_b: &ToyGeneratorState,
    start_cache: &mut PreparedStartCache,
) -> Result<ImportanceHypoTestPoint, String> {
    if opts.toys_per_point < 2 {
        return Err("eval_hypo_test_importance: toys_per_point must be >= 2".into());
    }
    let frozen_opt = (!opts.fit_nuisances).then(|| freeze_nuisances_for_eval(model));
    let eval_base = frozen_opt.as_ref().unwrap_or(model);
    let q_obs = evaluate_test_stat(eval_base, opts.test_stat, r)?;

    let state_sb = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name.to_string(), r)],
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        start_cache.nearest(r),
    )?;
    start_cache.record(r, state_sb.base_params());

    // Reference expected bin counts for computing the Neyman–Pearson tilt direction `v`.
    let exp_b_ref: Vec<f64> = if state_b.expected_counts().len() == model.bins.len() {
        state_b.expected_counts().to_vec()
    } else {
        model.expected(state_b.base_params()).0
    };
    let exp_sb_ref: Vec<f64> = if state_sb.expected_counts().len() == model.bins.len() {
        state_sb.expected_counts().to_vec()
    } else {
        model.expected(state_sb.base_params()).0
    };

    let v = neyman_pearson_tilt_direction(model, &exp_b_ref, &exp_sb_ref);
    let upward_tail = opts.test_stat == TestStatKind::Mlz;
    let tilt_eta_sb = solve_np_tilt_eta(model, &exp_sb_ref, &v, upward_tail);
    let tilt_eta_b = solve_np_tilt_eta(model, &exp_b_ref, &v, upward_tail);

    let state_sb_tilt =
        build_tilted_proposal_state(model, &state_sb, &v, tilt_eta_sb, opts.toy_mode);
    let state_b_tilt = build_tilted_proposal_state(model, state_b, &v, tilt_eta_b, opts.toy_mode);

    let n_sb = opts.toys_per_point;
    let n_b = if opts.full_b_toys {
        opts.toys_per_point
    } else if opts.rule == HybridRule::Cls {
        (opts.toys_per_point / 2).max(4).min(opts.toys_per_point)
    } else {
        n_b_toys_for_point(opts).max(4).min(opts.toys_per_point)
    };

    let r_bits = if r == 0.0 { 0u64 } else { r.to_bits() };
    let sb_tag = r_bits ^ IS_CLS_SB_STREAM_TAG;
    let b_tag = r_bits ^ IS_CLS_B_STREAM_TAG;

    let sb_stats = eval_is_tail_ensemble(
        model,
        eval_base,
        r,
        r,
        q_obs,
        &state_sb,
        &state_sb_tilt,
        &v,
        tilt_eta_sb,
        n_sb,
        opts,
        sb_tag,
        "S+B",
    )?;
    let b_stats = eval_is_tail_ensemble(
        model,
        eval_base,
        r,
        0.0,
        q_obs,
        state_b,
        &state_b_tilt,
        &v,
        tilt_eta_b,
        n_b,
        opts,
        b_tag,
        "B-only",
    )?;

    let (cls, cls_err) = if b_stats.p_hat > 0.0 && b_stats.p_hat.is_finite() {
        let cls_val = sb_stats.p_hat / b_stats.p_hat;
        let err = (sb_stats.p_err * sb_stats.p_err
            + (cls_val * b_stats.p_err) * (cls_val * b_stats.p_err))
            .sqrt()
            / b_stats.p_hat;
        (cls_val, err)
    } else {
        (f64::NAN, f64::NAN)
    };

    let mut warnings = Vec::new();
    if sb_stats.k_tail == 0 {
        warnings.push(format!(
            "IS S+B produced 0 tail hits out of {n_sb} toys at r = {} (eta_SB = {:.3})",
            g(r, 5),
            tilt_eta_sb
        ));
    } else if tilt_eta_sb != 0.0 && sb_stats.tail_ess < 10.0 {
        warnings.push(format!(
            "low IS S+B tail effective sample size: tail_ess = {:.1} < 10.0 ({} tail hits, max_weight_fraction = {:.3})",
            sb_stats.tail_ess, sb_stats.k_tail, sb_stats.max_weight_fraction
        ));
    }
    if sb_stats.k_tail > 0 && tilt_eta_sb != 0.0 && sb_stats.max_weight_fraction > 0.5 {
        warnings.push(format!(
            "IS S+B tail weight concentration: max_weight_fraction = {:.3} > 0.5",
            sb_stats.max_weight_fraction
        ));
    }
    if tilt_eta_sb != 0.0
        && (sb_stats.mean_weight - 1.0).abs() > 4.0 * sb_stats.mean_weight_err.max(0.05)
    {
        warnings.push(format!(
            "IS S+B weight normalization drift: mean_weight = {:.4} +/- {:.4}",
            sb_stats.mean_weight, sb_stats.mean_weight_err
        ));
    }

    if opts.rule == HybridRule::Cls {
        if b_stats.k_tail == 0 {
            warnings.push(format!(
                "IS B-only produced 0 tail hits out of {n_b} toys at r = {} (eta_B = {:.3}); CLs is NaN",
                g(r, 5),
                tilt_eta_b
            ));
        } else if tilt_eta_b != 0.0 && b_stats.tail_ess < 10.0 {
            warnings.push(format!(
                "low IS B-only tail effective sample size: tail_ess = {:.1} < 10.0 ({} tail hits, max_weight_fraction = {:.3})",
                b_stats.tail_ess, b_stats.k_tail, b_stats.max_weight_fraction
            ));
        }
        if b_stats.k_tail > 0 && tilt_eta_b != 0.0 && b_stats.max_weight_fraction > 0.5 {
            warnings.push(format!(
                "IS B-only tail weight concentration: max_weight_fraction = {:.3} > 0.5",
                b_stats.max_weight_fraction
            ));
        }
        if tilt_eta_b != 0.0
            && (b_stats.mean_weight - 1.0).abs() > 4.0 * b_stats.mean_weight_err.max(0.05)
        {
            warnings.push(format!(
                "IS B-only weight normalization drift: mean_weight = {:.4} +/- {:.4}",
                b_stats.mean_weight, b_stats.mean_weight_err
            ));
        }
    }

    let weight_degeneracy_warning = !warnings.is_empty();

    Ok(ImportanceHypoTestPoint {
        r,
        q_obs,
        clsb: sb_stats.p_hat,
        clsb_err: sb_stats.p_err,
        clb: b_stats.p_hat,
        clb_err: b_stats.p_err,
        cls,
        cls_err,
        k_sb_tail: sb_stats.k_tail,
        n_sb_toys: n_sb,
        k_b_tail: b_stats.k_tail,
        n_b_toys: n_b,
        tilt_eta_sb,
        tilt_eta_b,
        ess_sb: sb_stats.ess,
        tail_ess_sb: sb_stats.tail_ess,
        max_weight_fraction_sb: sb_stats.max_weight_fraction,
        mean_weight_sb: sb_stats.mean_weight,
        mean_weight_sb_err: sb_stats.mean_weight_err,
        ess_b: b_stats.ess,
        tail_ess_b: b_stats.tail_ess,
        max_weight_fraction_b: b_stats.max_weight_fraction,
        mean_weight_b: b_stats.mean_weight,
        mean_weight_b_err: b_stats.mean_weight_err,
        weight_degeneracy_warning,
        warnings,
        q_sb: sb_stats.q_vals,
        w_sb: sb_stats.weights,
        q_b: b_stats.q_vals,
        w_b: b_stats.weights,
    })
}

// ---- Cluster Batch Script Generator (G2.09) ----

/// Cluster batch scheduler backend for distributed multi-thousand-toy `HybridNew` campaigns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchBackend {
    /// HTCondor (e.g. CERN LXPLUS / CMS Tier-3).
    Condor,
    /// Slurm HPC array jobs.
    Slurm,
}

impl BatchBackend {
    /// Canonical lowercase name (`"condor"` or `"slurm"`).
    pub fn as_str(self) -> &'static str {
        match self {
            BatchBackend::Condor => "condor",
            BatchBackend::Slurm => "slurm",
        }
    }

    /// Parse a batch backend string.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "condor" | "htcondor" => Ok(BatchBackend::Condor),
            "slurm" | "sbatch" => Ok(BatchBackend::Slurm),
            _ => Err(format!(
                "unknown batch backend '{s}': expected 'condor' or 'slurm'"
            )),
        }
    }
}

/// Configuration for [`generate_batch_script`].
#[derive(Debug, Clone)]
pub struct BatchConfig {
    /// Path to datacard file passed to each worker job.
    pub datacard: String,
    /// Logical campaign / job name (used for filenames and scheduler job name).
    pub job_name: String,
    /// Directory where per-job grid JSON files and logs are written.
    pub output_dir: String,
    /// Grid of signal-strength values `r` to scan.
    pub r_values: Vec<f64>,
    /// Number of S+B toys per worker job.
    pub toys_per_job: usize,
    /// Independent jobs (with distinct seeds) per `r` grid point.
    pub jobs_per_point: usize,
    /// Starting RNG seed; task `k` receives `base_seed + k`.
    pub base_seed: u64,
    /// Test statistic (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub test_stat: TestStatKind,
    /// Toy generation mode (`Frequentist`, `PriorPredictive`, `NoSystematics`).
    pub toy_mode: ToyMode,
    /// Exclusion rule (`Cls` or `Pmu`).
    pub rule: HybridRule,
    /// Confidence level (e.g. `0.95`).
    pub cl: f64,
    /// `RAYON_NUM_THREADS` / CPU cores requested per job.
    pub threads_per_job: usize,
    /// Executable name or path (defaults to `"hep-combine"`).
    pub binary: String,
    /// Optional HTCondor `+JobFlavour` (e.g. `"workday"`) or Slurm `--time` (e.g. `"02:00:00"`).
    pub walltime: Option<String>,
    /// Optional Slurm `--partition` (ignored by Condor).
    pub partition: Option<String>,
    /// Optional memory request in MB (defaults to `2000`).
    pub memory_mb: Option<usize>,
}

impl Default for BatchConfig {
    fn default() -> Self {
        BatchConfig {
            datacard: "datacard.txt".into(),
            job_name: "hybrid_grid".into(),
            output_dir: "hybrid_grids".into(),
            r_values: vec![0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0],
            toys_per_job: 1000,
            jobs_per_point: 5,
            base_seed: 100001,
            test_stat: TestStatKind::Lhc,
            toy_mode: ToyMode::Frequentist,
            rule: HybridRule::Cls,
            cl: 0.95,
            threads_per_job: 4,
            binary: "hep-combine".into(),
            walltime: None,
            partition: None,
            memory_mb: Some(2000),
        }
    }
}

/// Generated cluster submission bundle (scheduler submit file + worker script + task manifest +
/// race-free merge command).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchBundle {
    pub backend: BatchBackend,
    pub submit_filename: String,
    pub submit_script: String,
    pub worker_filename: String,
    pub worker_script: String,
    pub manifest_filename: String,
    pub manifest: String,
    pub merge_command: String,
    pub total_jobs: usize,
}

impl BatchBundle {
    /// Write submit file, worker script (executable `0o755` on Unix), task manifest, and the
    /// scheduler's `logs/` directory into `dir` so jobs can be submitted immediately (`REV-UX-01`).
    pub fn write_to_dir(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| {
            format!(
                "BatchBundle::write_to_dir: cannot create {}: {e}",
                dir.display()
            )
        })?;
        let submit_path = dir.join(&self.submit_filename);
        let worker_path = dir.join(&self.worker_filename);
        let manifest_path = dir.join(&self.manifest_filename);
        std::fs::write(&submit_path, &self.submit_script)
            .map_err(|e| format!("cannot write {}: {e}", self.submit_filename))?;
        std::fs::write(&worker_path, &self.worker_script)
            .map_err(|e| format!("cannot write {}: {e}", self.worker_filename))?;
        std::fs::write(&manifest_path, &self.manifest)
            .map_err(|e| format!("cannot write {}: {e}", self.manifest_filename))?;
        // Ensure logs/ exists before condor_submit / sbatch opens output/error log files.
        let mut created_logs = false;
        for line in self.submit_script.lines() {
            let trimmed = line.trim();
            let log_target = trimmed
                .strip_prefix("#SBATCH --output=")
                .or_else(|| {
                    trimmed
                        .strip_prefix("output")
                        .and_then(|s| s.trim_start().strip_prefix('='))
                })
                .map(str::trim);
            if let Some(target) = log_target {
                if let Some(parent) = Path::new(target).parent() {
                    if !parent.as_os_str().is_empty() && parent.is_relative() {
                        std::fs::create_dir_all(dir.join(parent)).map_err(|e| {
                            format!("cannot create log directory {}: {e}", parent.display())
                        })?;
                        created_logs = true;
                    }
                }
            }
        }
        if !created_logs {
            std::fs::create_dir_all(dir.join("logs"))
                .map_err(|e| format!("cannot create logs directory: {e}"))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&worker_path)
                .map_err(|e| format!("cannot stat {}: {e}", self.worker_filename))?
                .permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&worker_path, perms)
                .map_err(|e| format!("cannot chmod {}: {e}", self.worker_filename))?;
            if self.backend == BatchBackend::Slurm {
                let mut sperms = std::fs::metadata(&submit_path)
                    .map_err(|e| format!("cannot stat {}: {e}", self.submit_filename))?
                    .permissions();
                sperms.set_mode(0o755);
                std::fs::set_permissions(&submit_path, sperms)
                    .map_err(|e| format!("cannot chmod {}: {e}", self.submit_filename))?;
            }
        }
        Ok(())
    }
}

/// Generate a race-free HTCondor or Slurm batch campaign bundle (`G2.09`) for distributed
/// `HybridNew` toy-grid production.
pub fn generate_batch_script(
    backend: BatchBackend,
    cfg: &BatchConfig,
) -> Result<BatchBundle, String> {
    if cfg.r_values.is_empty() {
        return Err("generate_batch_script: r_values must not be empty".into());
    }
    if cfg.r_values.iter().any(|r| !r.is_finite()) {
        return Err("generate_batch_script: all r_values must be finite".into());
    }
    if cfg.toys_per_job == 0 {
        return Err("generate_batch_script: toys_per_job must be >= 1".into());
    }
    if cfg.jobs_per_point == 0 {
        return Err("generate_batch_script: jobs_per_point must be >= 1".into());
    }
    if cfg.threads_per_job == 0 {
        return Err("generate_batch_script: threads_per_job must be >= 1".into());
    }
    if !(cfg.cl > 0.0 && cfg.cl < 1.0) {
        return Err(format!(
            "generate_batch_script: cl must be in (0, 1), got {}",
            cfg.cl
        ));
    }

    let safe_name = sanitize_job_name(&cfg.job_name);
    let mem_mb = cfg.memory_mb.unwrap_or(2000);
    let mut manifest_lines = Vec::with_capacity(cfg.r_values.len() * cfg.jobs_per_point);
    let mut task_id = 0usize;
    for (ri, &r) in cfg.r_values.iter().enumerate() {
        for ji in 0..cfg.jobs_per_point {
            let seed = cfg.base_seed.wrapping_add(task_id as u64);
            let grid_out = format!(
                "{}/{}_r{:03}_j{:03}_s{}.json",
                cfg.output_dir.trim_end_matches('/'),
                safe_name,
                ri,
                ji,
                seed
            );
            manifest_lines.push(format!("{:.8} {} {}", r, seed, grid_out));
            task_id += 1;
        }
    }
    let total_jobs = manifest_lines.len();
    let manifest = manifest_lines.join("\n") + "\n";

    let worker_filename = format!("run_{safe_name}.sh");
    let manifest_filename = format!("{safe_name}_tasks.txt");
    let toy_flag = match cfg.toy_mode {
        ToyMode::Frequentist => "--toysFrequentist",
        ToyMode::PriorPredictive => "--toysPriorPredictive",
        ToyMode::NoSystematics => "--toysNoSystematics",
    };

    let worker_script = format!(
        "#!/usr/bin/env bash\n\
         set -euo pipefail\n\
         R_VAL=\"$1\"\n\
         SEED=\"$2\"\n\
         GRID_OUT=\"$3\"\n\
         mkdir -p \"$(dirname \"$GRID_OUT\")\"\n\
         export RAYON_NUM_THREADS={threads}\n\
         \"{bin}\" combine -M HybridNew \"{card}\" \\\n\
           --singlePoint \"$R_VAL\" \\\n\
           --testStat {ts} \\\n\
           --rule {rule} \\\n\
           --cl {cl} \\\n\
           -T {toys} \\\n\
           -s \"$SEED\" \\\n\
           {toy_flag} \\\n\
           --saveGrid \"$GRID_OUT\"\n",
        threads = cfg.threads_per_job,
        bin = cfg.binary,
        card = cfg.datacard,
        ts = cfg.test_stat.as_str(),
        rule = cfg.rule.as_str(),
        cl = cfg.cl,
        toys = cfg.toys_per_job,
        toy_flag = toy_flag,
    );

    // TOY-03: emit a real working CLI merge command (`hybrid-limits --from-grid ... --grid-out ...`)
    // that expands per-job JSON grids into a comma-separated list, merges them, computes the limit,
    // and writes the merged grid file.
    let merge_command = format!(
        "\"{bin}\" hybrid-limits --from-grid \"$(printf '%s,' \"{out}/{name}\"_r*.json | sed 's/,$//')\" --grid-out \"{out}/{name}_merged.json\" --cl {cl} --rule {rule}",
        bin = cfg.binary,
        out = cfg.output_dir.trim_end_matches('/'),
        name = safe_name,
        cl = cfg.cl,
        rule = cfg.rule.as_str(),
    );

    match backend {
        BatchBackend::Condor => {
            let flavour = cfg.walltime.as_deref().unwrap_or("workday");
            let submit_filename = format!("{safe_name}.sub");
            let submit_script = format!(
                "# Auto-generated HTCondor submission file for hep-combine HybridNew ({total_jobs} jobs)\n\
                 # Prerequisite (before condor_submit): mkdir -p \"{out}/logs\" && chmod +x \"{worker}\"\n\
                 universe                = vanilla\n\
                 executable              = {worker}\n\
                 arguments               = $(R_VAL) $(SEED) $(GRID_OUT)\n\
                 output                  = {out}/logs/{name}_$(ClusterId)_$(ProcId).out\n\
                 error                   = {out}/logs/{name}_$(ClusterId)_$(ProcId).err\n\
                 log                     = {out}/logs/{name}_$(ClusterId).log\n\
                 request_cpus            = {cpus}\n\
                 request_memory          = {mem}MB\n\
                 +JobFlavour             = \"{flavour}\"\n\
                 should_transfer_files   = YES\n\
                 when_to_transfer_output = ON_EXIT\n\
                 queue R_VAL,SEED,GRID_OUT from {manifest}\n",
                total_jobs = total_jobs,
                worker = worker_filename,
                out = cfg.output_dir.trim_end_matches('/'),
                name = safe_name,
                cpus = cfg.threads_per_job,
                mem = mem_mb,
                flavour = flavour,
                manifest = manifest_filename,
            );
            Ok(BatchBundle {
                backend,
                submit_filename,
                submit_script,
                worker_filename,
                worker_script,
                manifest_filename,
                manifest,
                merge_command,
                total_jobs,
            })
        }
        BatchBackend::Slurm => {
            let walltime = cfg.walltime.as_deref().unwrap_or("02:00:00");
            let partition_line = cfg
                .partition
                .as_deref()
                .map(|p| format!("#SBATCH --partition={p}\n"))
                .unwrap_or_default();
            let submit_filename = format!("{safe_name}.sbatch");
            let submit_script = format!(
                "#!/usr/bin/env bash\n\
                 #SBATCH --job-name={name}\n\
                 #SBATCH --array=0-{last}\n\
                 #SBATCH --cpus-per-task={cpus}\n\
                 #SBATCH --mem={mem}M\n\
                 #SBATCH --time={time}\n\
                 {partition}\
                 #SBATCH --output={out}/logs/{name}_%A_%a.out\n\
                 #SBATCH --error={out}/logs/{name}_%A_%a.err\n\
                 # Prerequisite (run BEFORE sbatch so Slurm can open log files): mkdir -p \"{out}/logs\" && chmod +x \"{worker}\"\n\
                 set -euo pipefail\n\
                 LINE=$(sed -n \"$((SLURM_ARRAY_TASK_ID + 1))p\" \"{manifest}\")\n\
                 read -r R_VAL SEED GRID_OUT <<< \"$LINE\"\n\
                 bash \"{worker}\" \"$R_VAL\" \"$SEED\" \"$GRID_OUT\"\n",
                name = safe_name,
                last = total_jobs - 1,
                cpus = cfg.threads_per_job,
                mem = mem_mb,
                time = walltime,
                partition = partition_line,
                out = cfg.output_dir.trim_end_matches('/'),
                manifest = manifest_filename,
                worker = worker_filename,
            );
            Ok(BatchBundle {
                backend,
                submit_filename,
                submit_script,
                worker_filename,
                worker_script,
                manifest_filename,
                manifest,
                merge_command,
                total_jobs,
            })
        }
    }
}

fn sanitize_job_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "hybrid_grid".into()
    } else {
        cleaned
    }
}
