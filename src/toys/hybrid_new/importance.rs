//! Importance sampling: toys of a proposal under which a rare tail is likely, with weights that undo the choice.

use rayon::prelude::*;
use serde::Serialize;

use super::evaluate::{check_point, fitted_model, stream_at, PointEvaluator};
use super::{
    clopper_pearson_1sigma, cls_ratio, is_in_tail, HybridNewOptions, HybridRule, HypoTestPoint,
    ImportanceSamplingConfig, TAIL_EPS,
};
use crate::fit::Rng;
use crate::model::{sample_within, Model};
use crate::pyfmt::g;
use crate::toys::distributions::{bifur_gauss_log_pdf_ratio, p_to_z, poisson_log_pmf_ratio};
use crate::toys::generator::{ShiftedYields, Streams, ToyGeneratorState};
use crate::toys::test_stats::{
    evaluate_best_fit_poi, evaluate_test_stat, test_statistic, TailDirection, TestStatKind,
    WarmStart,
};
use crate::toys::{derive_toy_seed, in_order, ToyDataset, ToyMode};

/// The streams of the discovery significance, and of the S+B and B-only toys of a hypothesis test.
const SIGNIFICANCE_STREAM: u64 = 0x15A1_5160_D15C_5EED;
const SB_STREAM: u64 = 0x15C1_5B5B_D3F1_C171;
const B_STREAM: u64 = 0x15C1_B0B0_D3F1_C172;

/// The share of toys of the hypothesis itself in the toys of [`eval_hypo_test_importance`].
const DEFENSIVE_FRACTION: f64 = 0.15;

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
}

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
}

/// How many toys come from the proposal, the others being toys of the hypothesis itself (Owen–Zhou defensive mixture),
/// which keep the weights below `1 / defensive_share`.
pub(super) struct Mixture {
    proposed: usize,
    defensive: usize,
    defensive_share: f64,
}

impl Mixture {
    pub(super) fn only_proposal(n: usize) -> Self {
        Mixture {
            proposed: n,
            defensive: 0,
            defensive_share: 0.0,
        }
    }

    /// At least 2 toys of each kind, if there are 4, so that both have a variance.
    fn new(n: usize, defensive_fraction: f64) -> Self {
        if defensive_fraction == 0.0 {
            return Self::only_proposal(n);
        }
        let least = if n >= 4 { 2 } else { 1 };
        let most = n.saturating_sub(least).max(least);
        let wanted = (n as f64 * defensive_fraction).round();
        let defensive = wanted.clamp(least as f64, most as f64) as usize;
        Mixture {
            proposed: n - defensive,
            defensive,
            defensive_share: defensive as f64 / n as f64,
        }
    }

    fn n_toys(&self) -> usize {
        self.proposed + self.defensive
    }

    fn is_defensive(&self, index: usize) -> bool {
        index >= self.proposed
    }

    /// The weight $1 / ((1 - \alpha) e^{-\Delta} + \alpha)$ of a toy whose probability is $e^\Delta$ times as high under
    /// the hypothesis as under the proposal, with the defensive share $\alpha$.
    fn weight(&self, log_ratio: f64) -> f64 {
        let share = self.defensive_share;
        if log_ratio.is_nan() || log_ratio == f64::NEG_INFINITY {
            return 0.0;
        }
        if share <= 0.0 {
            return log_ratio.exp();
        }
        if log_ratio > 700.0 {
            return 1.0 / share;
        }
        if log_ratio < -700.0 {
            // the exponential below would overflow, and the share is negligible
            return (log_ratio - (1.0 - share).ln()).exp();
        }
        1.0 / ((1.0 - share) * (-log_ratio).exp() + share)
    }

    /// The variance of the mean of `values`, one for each toy, with that of the two kinds of toys separately.
    fn variance_of_mean(&self, values: &[f64]) -> f64 {
        if self.proposed < 2 || self.defensive < 2 {
            return sample_variance(values) / values.len() as f64;
        }
        let (proposed, defensive) = values.split_at(self.proposed);
        let share = self.defensive_share;
        let rest = 1.0 - share;
        rest * rest * sample_variance(proposed) / proposed.len() as f64
            + share * share * sample_variance(defensive) / defensive.len() as f64
    }
}

fn sample_variance(values: &[f64]) -> f64 {
    if values.len() < 2 {
        return 0.0;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
}

/// What toys with importance weights say about the probability of a tail.
pub(super) struct WeightedTail {
    /// Unbiased estimate $\min(1, \frac{1}{N} \sum_{i \in \mathrm{tail}} w_i)$.
    pub(super) p: f64,
    /// Its Horvitz–Thompson standard error, never 0 for a tail without toys.
    pub(super) p_err: f64,
    k_tail: usize,
    tail: WeightSums,
    all: WeightSums,
    /// The mean of all weights, whose expectation is 1.
    mean_weight: f64,
    mean_weight_err: f64,
}

struct WeightSums {
    sum: f64,
    squares: f64,
    max: f64,
}

impl WeightSums {
    fn new(weights: &[f64]) -> Self {
        WeightSums {
            sum: weights.iter().sum(),
            squares: weights.iter().map(|w| w * w).sum(),
            max: weights.iter().copied().fold(0.0, f64::max),
        }
    }

    /// Kish effective sample size.
    fn ess(&self) -> f64 {
        if self.squares > 0.0 {
            (self.sum * self.sum) / self.squares
        } else {
            0.0
        }
    }

    /// The share of the largest weight in the sum.
    fn max_fraction(&self) -> f64 {
        if self.sum > 0.0 {
            (self.max / self.sum).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

impl WeightedTail {
    pub(super) fn new(
        weights: &[f64],
        in_tail: impl Iterator<Item = bool>,
        mixture: &Mixture,
    ) -> Self {
        let n = weights.len();
        let nf = n as f64;
        let mut k_tail = 0;
        let weights_in_tail: Vec<f64> = (weights.iter().zip(in_tail))
            .map(|(&weight, in_tail)| {
                k_tail += usize::from(in_tail);
                if in_tail {
                    weight
                } else {
                    0.0
                }
            })
            .collect();
        let tail = WeightSums::new(&weights_in_tail);
        let all = WeightSums::new(weights);

        let variance = mixture.variance_of_mean(&weights_in_tail);
        let p_err = if variance > 0.0 && variance.is_finite() {
            variance.sqrt()
        } else if k_tail == 0 {
            // the upper limit at 68 % for no toy, as if each had the largest possible weight
            let no_toy = 1.0 - (1.0 - 0.682_689_492_137_086_f64).powf(1.0 / nf);
            let largest = if mixture.defensive_share > 0.0 {
                1.0 / mixture.defensive_share
            } else {
                all.max.max(1.0)
            };
            (no_toy * largest).min(1.0)
        } else if k_tail < n && tail.squares > 0.0 {
            (tail.squares / (nf * nf)).sqrt()
        } else {
            0.0
        };
        let variance = mixture.variance_of_mean(weights);
        let has_variance = variance > 0.0 && variance.is_finite();
        WeightedTail {
            p: (tail.sum / nf).min(1.0),
            p_err,
            k_tail,
            mean_weight: all.sum / nf,
            mean_weight_err: if has_variance { variance.sqrt() } else { 0.0 },
            tail,
            all,
        }
    }

    /// Whether the mean weight is too far from 1 for its uncertainty.
    fn is_off_normalization(&self) -> bool {
        (self.mean_weight - 1.0).abs() > 4.0 * self.mean_weight_err.max(0.05)
    }
}

/// A factor $e^{\eta v_j}$ on the expected count of each bin.
#[derive(Default)]
struct Tilt {
    direction: Vec<f64>,
    eta: f64,
}

impl Tilt {
    fn apply(&self, j: usize, mean: f64) -> f64 {
        if self.eta != 0.0 && self.direction[j] > 0.0 && mean > 0.0 {
            let exponent = (self.eta * self.direction[j]).clamp(-50.0, 50.0);
            (mean * exponent.exp()).max(1e-6 * mean)
        } else {
            mean
        }
    }
}

/// Toys of the hypothesis `target` from a mixture with a proposal.
struct ImportanceToys<'a> {
    model: &'a Model,
    target: &'a ToyGeneratorState,
    proposal: ToyGeneratorState,
    /// By what the proposal differs from the target, besides its state.
    tilt: Tilt,
    /// Whether the two differ at all.
    is_shifted: bool,
    mixture: Mixture,
}

impl ImportanceToys<'_> {
    /// Toy `index` and its weight.
    fn draw(&self, index: usize, seed: u64) -> (ToyDataset, f64) {
        let state = if self.mixture.is_defensive(index) {
            self.target
        } else {
            &self.proposal
        };
        let (toy, log_ratio) = if !self.is_shifted {
            (state.sample_one(self.model, index, seed), 0.0)
        } else if self.target.mode() == ToyMode::PriorPredictive {
            self.draw_prior_predictive(index, seed)
        } else {
            let toy = state.sample_one(self.model, index, seed);
            let log_ratio = self.log_likelihood_ratio(&toy);
            (toy, log_ratio)
        };
        (toy, self.mixture.weight(log_ratio))
    }

    /// A toy with nuisances from their priors, and the logarithm of the ratio of its probabilities under the target and
    /// the proposal. Both have the same nuisances and MC-statistical shifts, whose densities cancel in the ratio.
    fn draw_prior_predictive(&self, index: usize, seed: u64) -> (ToyDataset, f64) {
        let model = self.model;
        let poi = model.primary_poi();
        let mut rng = Rng::new(seed);
        let mut params = self.target.base_params().to_vec();
        for (k, val) in params.iter_mut().enumerate().filter(|(k, _)| *k != poi) {
            if let Some(drawn) = model.sample_prior_param(k, &mut rng) {
                *val = drawn;
            }
        }
        let target = ShiftedYields::new(model, &params);
        let (r, proposed_r) = (params[poi], self.proposal.base_params()[poi]);
        let proposal = (proposed_r != r).then(|| {
            params[poi] = proposed_r;
            ShiftedYields::new(model, &params)
        });

        let is_defensive = self.mixture.is_defensive(index);
        let mut n_obs = model.n_obs.clone();
        let mut log_ratio = 0.0_f64;
        for j in (0..model.bins.len()).filter(|&j| !model.channel_mask[j]) {
            let mut shift = 0.0;
            let mean = target.count(model, j, || {
                let (lo, hi) = model.bb_effective_bounds(j);
                shift = sample_within(lo, hi, || rng.normal(model.bb_gobs[j], 1.0));
                shift
            });
            let proposed = (proposal.as_ref()).map_or(mean, |y| y.count(model, j, || shift));
            let proposed = self.tilt.apply(j, proposed);
            n_obs[j] = rng.poisson(if is_defensive { mean } else { proposed });
            if log_ratio.is_finite() {
                log_ratio += log_count_ratio(n_obs[j], mean, proposed);
            }
        }
        let toy = ToyDataset {
            seed,
            index,
            n_obs,
            gobs: model.gobs.clone(),
            bb_gobs: model.bb_gobs.clone(),
            signal_strength: if is_defensive { r } else { proposed_r },
        };
        (toy, log_ratio)
    }

    /// The logarithm of the ratio of the probabilities of `toy` under the target and the proposal, which generate its
    /// counts and in the frequentist mode its global observables.
    fn log_likelihood_ratio(&self, toy: &ToyDataset) -> f64 {
        let model = self.model;
        let (target, proposal) = (self.target, &self.proposal);
        let mut sum = 0.0;
        for j in (0..model.bins.len()).filter(|&j| !model.channel_mask[j]) {
            let (mean, proposed) = (target.expected_counts()[j], proposal.expected_counts()[j]);
            sum += log_count_ratio(toy.n_obs[j], mean, proposed);
            if !sum.is_finite() {
                return sum;
            }
        }
        if target.mode() != ToyMode::Frequentist {
            return sum;
        }

        let (at, proposed) = (target.base_params(), proposal.base_params());
        for c in model
            .constraints
            .iter()
            .filter(|c| fluctuates(model, c.index))
        {
            let k = c.index;
            // Matches Combine's RooBifurGauss sigma_down / sigma_up swap when drawing gobs.
            let sigmas = (c.sigma_up, c.sigma_down);
            let range = model.gobs_bounds[k];
            sum += bifur_gauss_log_pdf_ratio(toy.gobs[k], at[k], proposed[k], sigmas, range);
        }
        for &k in model.poisson.iter().filter(|&&k| fluctuates(model, k)) {
            let (lo, hi) = model.gobs_bounds[k];
            sum += poisson_log_pmf_ratio(toy.gobs[k], at[k], proposed[k], lo, hi);
            if !sum.is_finite() {
                return sum;
            }
        }
        for constraint in &model.exotic_constraints {
            let k = constraint.param_idx();
            if fluctuates(model, k) {
                let range = model.gobs_bounds[k];
                sum += constraint.gobs_log_pdf_ratio(toy.gobs[k], at[k], proposed[k], range);
                if !sum.is_finite() {
                    return sum;
                }
            }
        }
        let (at, proposed) = (target.bb_x_hat(), proposal.bb_x_hat());
        for j in 0..model.bins.len() {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                let range = model.bb_effective_bounds(j);
                let x = toy.bb_gobs[j];
                sum += bifur_gauss_log_pdf_ratio(x, at[j], proposed[j], (1.0, 1.0), range);
            }
        }
        sum
    }

    /// The test statistic `kind` at `r` of each toy of `stream`, and their weights. The fits to the toys of the proposal
    /// start from `proposal_warm`.
    fn evaluate(
        &self,
        fitted: &Model,
        (kind, r): (TestStatKind, f64),
        (seed, stream): (u64, u64),
        (target_warm, proposal_warm): (WarmStart, WarmStart),
        non_finite: impl Fn(usize) -> String + Sync,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let toys = (0..self.mixture.n_toys()).into_par_iter().map(|i| {
            let (toy, weight) = self.draw(i, derive_toy_seed(seed, stream, i));
            let warm = if self.mixture.is_defensive(i) {
                target_warm
            } else {
                proposal_warm
            };
            let q = test_statistic(&toy.to_model(fitted), kind, r, warm)?;
            if q.is_finite() {
                Ok((q, weight))
            } else {
                Err(non_finite(i))
            }
        });
        Ok(in_order(toys)?.into_iter().unzip())
    }

    /// Without toys of the target, the proposal must be able to generate all of them.
    fn check_support(&self, ctx: &str) -> Result<(), String> {
        let model = self.model;
        let (target, proposal) = (self.target, &self.proposal);
        let mode = target.mode();
        if mode == ToyMode::PriorPredictive {
            return Ok(());
        }
        let is_lost = |known: f64, proposed: f64| known > 0.0 && proposed <= 0.0;
        let (means, proposed) = (target.expected_counts(), proposal.expected_counts());
        let lost_bin = (0..model.bins.len())
            .find(|&j| !model.channel_mask[j] && is_lost(means[j], proposed[j]));
        if let Some(j) = lost_bin {
            return Err(format!(
                "{ctx}: pure proposal (defensive_fraction=0) has zero expected count in bin '{}' where null expectation is > 0; set defensive_fraction > 0",
                model.bins[j]
            ));
        }
        let (means, proposed) = (target.base_params(), proposal.base_params());
        let lost_constraint = (model.poisson.iter())
            .find(|&&k| fluctuates(model, k) && is_lost(means[k], proposed[k]));
        match lost_constraint {
            Some(&k) if mode == ToyMode::Frequentist => Err(format!(
                "{ctx}: pure proposal (defensive_fraction=0) has zero Poisson constraint mean for '{}' where null mean is > 0; set defensive_fraction > 0",
                model.names[k]
            )),
            _ => Ok(()),
        }
    }
}

/// The logarithm of the ratio of the probabilities of a count for two means.
fn log_count_ratio(n: f64, mean: f64, proposed: f64) -> f64 {
    poisson_log_pmf_ratio(n, mean, proposed, f64::NEG_INFINITY, f64::INFINITY)
}

/// Whether the global observable of parameter `k` is different in each frequentist toy.
fn fluctuates(model: &Model, k: usize) -> bool {
    !model.is_constraint_ignored(k) && !model.constant.contains(&k)
}

/// Compute exact Importance-Sampled frequentist / hybrid discovery significance (`REV-NUM-15`),
/// accurately resolving ultra-rare $4\sigma$–$6\sigma$ tails ($p_0 \sim 10^{-5}$ to $10^{-9}$) with
/// only $O(10^3)$ toys in parallel across `rayon` threads with deterministic per-toy seeds.
pub fn hybrid_new_significance_importance(
    model: &Model,
    cfg: &ImportanceSamplingConfig,
    log: &dyn Fn(&str),
) -> Result<ImportanceSampledSignificance, String> {
    let ctx = "hybrid_new_significance_importance";
    if cfg.n_toys < 2 {
        return Err(format!("{ctx}: n_toys must be >= 2"));
    }
    if !(0.0..=0.9).contains(&cfg.defensive_fraction) {
        return Err(format!(
            "{ctx}: defensive_fraction must be in [0, 0.9], got {}",
            cfg.defensive_fraction
        ));
    }
    if !cfg.ess_min_warning.is_finite() || cfg.ess_min_warning < 0.0 {
        return Err(format!(
            "{ctx}: ess_min_warning must be finite and >= 0, got {}",
            cfg.ess_min_warning
        ));
    }
    if let Some(mu) = cfg.mu_is.filter(|mu| !mu.is_finite() || *mu < 0.0) {
        return Err(format!("{ctx}: mu_is must be finite and >= 0, got {mu}"));
    }

    let fitted = fitted_model(model, cfg.fit_nuisances);
    let q0_obs = evaluate_test_stat(&fitted, TestStatKind::Mlz, 0.0)?;
    let r_hat_obs = evaluate_best_fit_poi(&fitted)?;
    let mu_is = match cfg.mu_is {
        Some(mu) => mu,
        None if q0_obs > 0.0 && r_hat_obs > 0.0 => r_hat_obs,
        None => 0.0,
    };

    let at_poi = |r: f64| [(model.names[model.primary_poi()].clone(), r)];
    let background = ToyGeneratorState::prepare(model, &at_poi(0.0), cfg.toy_mode, None)?;
    let is_shifted = mu_is != 0.0;
    let proposal = if is_shifted {
        let start = Some(background.base_params());
        ToyGeneratorState::prepare(model, &at_poi(mu_is), cfg.toy_mode, start)?
    } else {
        background.clone()
    };
    let fraction = if is_shifted {
        cfg.defensive_fraction
    } else {
        0.0
    };
    let toys = ImportanceToys {
        model,
        target: &background,
        proposal,
        tilt: Tilt::default(),
        is_shifted,
        mixture: Mixture::new(cfg.n_toys, fraction),
    };
    let defensive_share = toys.mixture.defensive_share;
    if is_shifted && defensive_share == 0.0 {
        toys.check_support(ctx)?;
    }
    log(&format!(
        "HybridNew-IS ({}, N={}, mu_IS={}, defensive={:.2}): q0_obs = {:.4}, r_hat = {:.4}",
        cfg.toy_mode.as_str(),
        cfg.n_toys,
        g(mu_is, 5),
        defensive_share,
        q0_obs,
        r_hat_obs
    ));

    let warm = (
        toys.target.warm_start(model, cfg.fit_nuisances),
        toys.proposal.warm_start(model, cfg.fit_nuisances),
    );
    let (q0, weights) = toys.evaluate(
        &fitted,
        (TestStatKind::Mlz, 0.0),
        (cfg.seed, SIGNIFICANCE_STREAM),
        warm,
        |i| format!("{ctx}: non-finite q0 on toy {i}"),
    )?;
    let in_tail = q0
        .iter()
        .map(|&q| is_in_tail(q, q0_obs, TailDirection::Right));
    let found = WeightedTail::new(&weights, in_tail, &toys.mixture);
    let (p_value, p_value_err, k_tail) = (found.p, found.p_err, found.k_tail);
    let (significance, significance_err) = significance_of(&found);
    let (ess_tail, max_weight_fraction) = (found.tail.ess(), found.tail.max_fraction());

    let mut warnings = Vec::new();
    let least_ess = cfg.ess_min_warning.max(10.0);
    if k_tail == 0 {
        warnings.push(format!(
            "importance sampling produced 0 tail hits out of {} toys (mu_IS = {}); increase mu_IS closer to r_hat = {}",
            cfg.n_toys,
            g(mu_is, 5),
            g(r_hat_obs, 5)
        ));
    } else if ess_tail < least_ess {
        warnings.push(format!(
            "low tail effective sample size: ESS_tail = {ess_tail:.1} < {least_ess:.1} ({k_tail} tail hits, max_weight_fraction = {max_weight_fraction:.3}); consider increasing n_toys or adjusting mu_IS"
        ));
    }
    if k_tail > 0 && q0_obs > TAIL_EPS && max_weight_fraction > 0.5 {
        warnings.push(format!(
            "severe IS tail weight concentration: single toy carries {:.1}% of total tail weight (max_weight_fraction = {max_weight_fraction:.3})",
            100.0 * max_weight_fraction
        ));
    }
    if found.is_off_normalization() {
        warnings.push(format!(
            "importance weight self-check deviation: mean_weight = {:.4} +/- {:.4} (expected 1.0); enable defensive_fraction > 0 or increase n_toys",
            found.mean_weight, found.mean_weight_err
        ));
    }
    log(&format!(
        "  HybridNew-IS: p0 = {p_value:.4e} +/- {p_value_err:.4e}, Z = {significance:.3} +/- {significance_err:.3} sigma (k_tail={k_tail}, ESS_tail={ess_tail:.1}, max_w_frac={max_weight_fraction:.3}, mean_w={:.4})",
        found.mean_weight
    ));

    Ok(ImportanceSampledSignificance {
        q0_obs,
        r_hat_obs,
        mu_is,
        defensive_fraction: defensive_share,
        n_toys: cfg.n_toys,
        k_tail,
        p_value,
        p_value_err,
        significance,
        significance_err,
        ess_tail,
        ess_total: found.all.ess(),
        mean_weight: found.mean_weight,
        mean_weight_err: found.mean_weight_err,
        max_weight: found.all.max,
        max_weight_fraction,
        max_total_weight_fraction: found.all.max_fraction(),
        weight_degeneracy_warning: !warnings.is_empty(),
        warnings,
    })
}

/// The significance of a p-value from weighted toys, and its uncertainty.
fn significance_of(found: &WeightedTail) -> (f64, f64) {
    let (p, err) = (found.p, found.p_err);
    if found.k_tail == 0 || p <= 0.0 {
        return (0.0, 0.0);
    }
    let z = p_to_z(p);
    if p >= 0.5 {
        return (z, p_to_z((p - err).max(1e-300)));
    }
    let z_lo = p_to_z((p + err).min(1.0));
    if p > err {
        return (z, 0.5 * (p_to_z(p - err) - z_lo).abs());
    }
    // no upper end: the slope of the significance at p
    let linear = err * (2.0 * std::f64::consts::PI).sqrt() * (0.5 * z * z).exp();
    let one_sided = (z - z_lo).abs();
    if linear.is_finite() {
        (z, linear.max(one_sided))
    } else {
        (z, one_sided)
    }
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
    // whether or not the options ask for importance sampling
    let opts = opts.clone().with_crn(false).with_importance_sampling(true);
    check_point(model, r, &opts)?;
    check_enough_toys(&opts)?;
    PointEvaluator::new(model, &opts, Streams::Independent { seed: opts.seed })?.importance_point(r)
}

fn check_enough_toys(opts: &HybridNewOptions) -> Result<(), String> {
    if opts.toys_per_point < 2 {
        return Err("eval_hypo_test_importance: toys_per_point must be >= 2".into());
    }
    Ok(())
}

impl PointEvaluator<'_> {
    /// The test at `r` with importance sampling.
    pub(super) fn importance_point(&mut self, r: f64) -> Result<ImportanceHypoTestPoint, String> {
        let (model, opts) = (self.model, self.opts);
        check_enough_toys(opts)?;
        let (q_obs, state_sb) = self.prepare(r)?;

        let b_counts = expected_counts(model, &self.state_b);
        let sb_counts = expected_counts(model, &state_sb);
        let direction = likelihood_ratio_direction(model, &b_counts, &sb_counts);
        let n_sb = opts.toys_per_point;
        let n_b = match opts.rule {
            _ if opts.full_b_toys => n_sb,
            HybridRule::Cls => (n_sb / 2).max(4).min(n_sb),
            HybridRule::Pmu => opts.b_toys_per_point().max(4).min(n_sb),
        };
        let evaluator = &*self;
        let evaluate = |state: &ToyGeneratorState, counts: &[f64], n, stream, name: &str| {
            let is_upward = opts.test_stat == TestStatKind::Mlz;
            let tilt = Tilt {
                direction: direction.clone(),
                eta: tilt_towards_data(model, counts, &direction, is_upward),
            };
            let stream = stream_at(r, stream);
            evaluate_ensemble(evaluator, state, tilt, (r, q_obs), n, stream, name)
        };
        let sb = evaluate(&state_sb, &sb_counts, n_sb, SB_STREAM, "S+B")?;
        let b = evaluate(&evaluator.state_b, &b_counts, n_b, B_STREAM, "B-only")?;

        let mut warnings = sb.warnings(r, "S+B", "eta_SB", "");
        if opts.rule == HybridRule::Cls {
            warnings.extend(b.warnings(r, "B-only", "eta_B", "; CLs is NaN"));
        }
        let (cls, cls_err) = cls_ratio((sb.found.p, sb.found.p_err), (b.found.p, b.found.p_err));
        Ok(ImportanceHypoTestPoint {
            r,
            q_obs,
            clsb: sb.found.p,
            clsb_err: sb.found.p_err,
            clb: b.found.p,
            clb_err: b.found.p_err,
            cls,
            cls_err,
            k_sb_tail: sb.found.k_tail,
            n_sb_toys: n_sb,
            k_b_tail: b.found.k_tail,
            n_b_toys: n_b,
            tilt_eta_sb: sb.eta,
            tilt_eta_b: b.eta,
            ess_sb: sb.found.all.ess(),
            tail_ess_sb: sb.found.tail.ess(),
            max_weight_fraction_sb: sb.found.tail.max_fraction(),
            mean_weight_sb: sb.found.mean_weight,
            mean_weight_sb_err: sb.found.mean_weight_err,
            ess_b: b.found.all.ess(),
            tail_ess_b: b.found.tail.ess(),
            max_weight_fraction_b: b.found.tail.max_fraction(),
            mean_weight_b: b.found.mean_weight,
            mean_weight_b_err: b.found.mean_weight_err,
            weight_degeneracy_warning: !warnings.is_empty(),
            warnings,
            q_sb: sb.q,
            w_sb: sb.weights,
            q_b: b.q,
            w_b: b.weights,
        })
    }
}

/// The toys of one hypothesis of an importance-sampled test.
struct ImportanceEnsemble {
    eta: f64,
    found: WeightedTail,
    q: Vec<f64>,
    weights: Vec<f64>,
}

fn evaluate_ensemble(
    evaluator: &PointEvaluator,
    target: &ToyGeneratorState,
    tilt: Tilt,
    (r, q_obs): (f64, f64),
    n_toys: usize,
    stream: u64,
    name: &str,
) -> Result<ImportanceEnsemble, String> {
    let (model, opts) = (evaluator.model, evaluator.opts);
    let eta = tilt.eta;
    let is_shifted = eta != 0.0;
    let fraction = if is_shifted { DEFENSIVE_FRACTION } else { 0.0 };
    let toys = ImportanceToys {
        model,
        target,
        proposal: tilted_state(model, target, &tilt),
        tilt,
        is_shifted,
        mixture: Mixture::new(n_toys, fraction),
    };
    let warm = target.warm_start(model, opts.fit_nuisances);
    let (q, weights) = toys.evaluate(
        &evaluator.fitted,
        (opts.test_stat, r),
        (opts.seed, stream),
        (warm, warm),
        |i| {
            format!(
                "eval_hypo_test_importance: non-finite {name} test statistic on toy {i} at r = {}",
                g(r, 6)
            )
        },
    )?;
    let tail = opts.test_stat.tail_direction();
    let in_tail = q.iter().map(|&q| is_in_tail(q, q_obs, tail));
    let mut found = WeightedTail::new(&weights, in_tail, &toys.mixture);
    if !is_shifted {
        // toys without weights, as elsewhere (`TOY-01`)
        (_, _, found.p_err) = clopper_pearson_1sigma(found.k_tail, n_toys);
    }
    Ok(ImportanceEnsemble {
        eta,
        found,
        q,
        weights,
    })
}

impl ImportanceEnsemble {
    /// Reasons not to trust the toys at `r` of hypothesis `name`, whose tilt is called `eta`; `consequence` follows if none
    /// is in the tail.
    fn warnings(&self, r: f64, name: &str, eta: &str, consequence: &str) -> Vec<String> {
        let found = &self.found;
        let (k_tail, ess) = (found.k_tail, found.tail.ess());
        let max_fraction = found.tail.max_fraction();
        let is_tilted = self.eta != 0.0;
        let mut warnings = Vec::new();
        if k_tail == 0 {
            warnings.push(format!(
                "IS {name} produced 0 tail hits out of {} toys at r = {} ({eta} = {:.3}){consequence}",
                self.q.len(),
                g(r, 5),
                self.eta
            ));
        } else if is_tilted && ess < 10.0 {
            warnings.push(format!(
                "low IS {name} tail effective sample size: tail_ess = {ess:.1} < 10.0 ({k_tail} tail hits, max_weight_fraction = {max_fraction:.3})"
            ));
        }
        if k_tail > 0 && is_tilted && max_fraction > 0.5 {
            warnings.push(format!(
                "IS {name} tail weight concentration: max_weight_fraction = {max_fraction:.3} > 0.5"
            ));
        }
        if is_tilted && found.is_off_normalization() {
            warnings.push(format!(
                "IS {name} weight normalization drift: mean_weight = {:.4} +/- {:.4}",
                found.mean_weight, found.mean_weight_err
            ));
        }
        warnings
    }
}

/// The expected counts of a state, which one with nuisances from their priors does not have.
fn expected_counts(model: &Model, state: &ToyGeneratorState) -> Vec<f64> {
    if state.expected_counts().len() == model.bins.len() {
        state.expected_counts().to_vec()
    } else {
        model.expected(state.base_params()).0
    }
}

/// Compute per-bin Neyman–Pearson log-ratio direction $v_j = \ln(\lambda^{(SB)}_j / \lambda^{(B)}_j)$
/// across unmasked bins (`0.0` in signal-free control regions so control bins are never tilted).
fn likelihood_ratio_direction(model: &Model, b_counts: &[f64], sb_counts: &[f64]) -> Vec<f64> {
    (0..model.bins.len())
        .map(|j| {
            let (b, sb) = (b_counts[j].max(0.0), sb_counts[j].max(0.0));
            let has_signal = !model.channel_mask[j] && sb > b + 1e-12;
            match has_signal {
                true if b > 1e-12 => (sb / b).ln(),
                true => 1.0,
                false => 0.0,
            }
        })
        .collect()
}

/// Solve the 1D monotone saddle-point equation $\sum_j v_j \lambda_j e^{\eta v_j} = T_{\mathrm{goal}}$
/// for the Neyman–Pearson exponential tilt scalar $\eta$, shifting `counts` gently toward the
/// observed data deficit (or upward excess for `TestStatKind::Mlz`).
///
/// Returns `0.0` when observed data does not lie in the extreme tail of `counts`.
fn tilt_towards_data(model: &Model, counts: &[f64], direction: &[f64], is_upward: bool) -> f64 {
    let bins: Vec<(f64, f64, f64)> = (0..model.bins.len())
        .filter(|&j| !model.channel_mask[j] && direction[j] > 0.0 && counts[j] > 0.0)
        .map(|j| (direction[j], counts[j], model.n_obs[j].max(0.0)))
        .collect();
    let sum = |term: &dyn Fn(&(f64, f64, f64)) -> f64| bins.iter().map(term).sum::<f64>();
    let observed = sum(&|&(v, _, n)| v * n);
    let expected = sum(&|&(v, count, _)| v * count);
    let variance = sum(&|&(v, count, _)| v * v * count);
    let v_max = bins.iter().map(|bin| bin.0).fold(0.0, f64::max);
    if expected <= 0.0 || variance <= 0.0 || v_max <= 0.0 {
        return 0.0;
    }
    let tolerance = 0.5 * variance.sqrt();
    let (sign, goal, most) = if is_upward {
        if observed <= expected + tolerance {
            return 0.0;
        }
        (1.0, observed, 50.0 / v_max)
    } else {
        if observed >= expected - tolerance {
            return 0.0;
        }
        // Keep total tilted signal-bin rate >= 0.5 so even n_obs == 0 retains rich tail support.
        let mean_v = expected / sum(&|&(_, count, _)| count).max(1e-12);
        let floor = (0.5 * mean_v).min(0.5 * expected);
        (-1.0, observed.max(floor).min(expected), 40.0 / v_max)
    };
    let falls_short = |size: f64| {
        let eta = sign * size;
        let tilted = sum(&|&(v, count, _)| v * count * (eta * v).clamp(-50.0, 50.0).exp());
        if is_upward {
            tilted < goal
        } else {
            tilted > goal
        }
    };
    let mut near = 0.0;
    let mut far = (1.0 / v_max).min(20.0);
    while falls_short(far) && far < most {
        near = far;
        far = (far * 2.0).min(most);
    }
    if falls_short(far) {
        return sign * far;
    }
    for _ in 0..48 {
        let middle = 0.5 * (near + far);
        if falls_short(middle) {
            near = middle;
        } else {
            far = middle;
        }
    }
    sign * (0.5 * (near + far))
}

/// The state of a proposal with tilted counts, which for frequentist toys also moves the centers of the global observables
/// towards the observed ones, so that the toys populate the joint tail region of data and nuisances.
fn tilted_state(model: &Model, target: &ToyGeneratorState, tilt: &Tilt) -> ToyGeneratorState {
    if tilt.eta == 0.0 || target.mode() == ToyMode::PriorPredictive {
        return target.clone();
    }
    let counts = (target.expected_counts().iter().enumerate())
        .map(|(j, count)| tilt.apply(j, count.max(0.0)))
        .collect();

    let mut params = target.base_params().to_vec();
    let mut bb_shifts = target.bb_x_hat().to_vec();
    if target.mode() == ToyMode::Frequentist {
        const SHARE: f64 = 0.7;
        let towards = |from: f64, observed: f64| (1.0 - SHARE) * from + SHARE * observed;
        for c in model
            .constraints
            .iter()
            .filter(|c| fluctuates(model, c.index))
        {
            let k = c.index;
            let (lo, hi) = model.gobs_bounds[k];
            params[k] = towards(params[k], model.gobs[k]).clamp(lo, hi);
        }
        for &k in model.poisson.iter().filter(|&&k| fluctuates(model, k)) {
            let mean = params[k].max(0.0);
            if mean > 0.0 {
                let (lo, hi) = model.gobs_bounds[k];
                let observed = model.gobs[k].max(0.5_f64.min(0.5 * mean));
                params[k] = towards(mean, observed).max(1e-6 * mean).clamp(lo, hi);
            }
        }
        for (j, shift) in bb_shifts.iter_mut().enumerate() {
            if model.bb[j] && model.bb_frozen[j].is_none() {
                let (lo, hi) = model.bb_effective_bounds(j);
                *shift = towards(*shift, model.bb_gobs[j]).clamp(lo, hi);
            }
        }
    }
    target.with_proposal(params, counts, bb_shifts)
}
