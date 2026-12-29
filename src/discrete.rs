//! `RooMultiPdf` discrete profiling, envelope optimization & single-command `bias-study` (`G2.06`, `REV-STAT-13`).
//!
//! Built directly on top of [`crate::parametric`] and [`crate::pdfs`] with `#![forbid(unsafe_code)]`
//! and zero duplicated likelihood or optimizer code:
//! - [`DiscreteCandidate`], [`DiscreteSlot`], and [`DiscreteModel`] manage multi-category discrete
//!   background model families (`RooMultiPdf`), automatically inferring candidate-exclusive shape
//!   parameters (`own_params`) so inactive parameters are frozen during each fit (preventing flat
//!   directions and singular Hessians) and computing CMS Combine's exact AIC-style penalty
//!   $\Delta\mathrm{NLL}_{\text{pen}}(\vec k) = \sum_s c_s N_{\text{param}, s, k_s}$ (default $c_s = 0.5$,
//!   corresponding to $+N_{\text{param}}$ on $2\mathrm{NLL}$).
//! - Four envelope solvers ([`EnvelopeStrategy`]):
//!   - [`EnvelopeStrategy::Exhaustive`]: exact enumeration over $\prod_s K_s$ combinations;
//!   - [`EnvelopeStrategy::CoordDescent`]: CMS Combine's `CascadeMinimizer` discrete coordinate descent;
//!   - [`EnvelopeStrategy::BranchAndBound`]: *Beyond Combine* branch-and-bound pruning using
//!     per-channel uncoupled lower bounds (exact *conditional* on each non-convex relaxation
//!     sub-fit attaining its global minimum via multi-start search, with automatic leaf bound
//!     verification and exhaustive fallback on any detected violation);
//!   - [`EnvelopeStrategy::Auto`]: `Exhaustive` for $\le 2048$ combos (guaranteeing exact envelope
//!     optima and full-space AIC/profile-NLL model-averaging weights), else `CoordDescent`
//!     (explicitly flagged as heuristic).
//! - Smooth AIC / penalized profile-NLL model-averaging diagnostics (`REV-STAT-13`): exact
//!   overflow-free Akaike weights $w_{\vec k} \propto \exp(-\Delta\mathrm{NLL}_{\text{pen}}(\vec k))$
//!   and smooth log-sum-exp curve
//!   $2\Delta\mathrm{NLL}_{\text{AIC}}(\mu) = 2\bigl(\mathrm{FE}(\mu) - \min_{\mu'}\mathrm{FE}(\mu')\bigr)$
//!   where $\mathrm{FE}(\mu) = -\ln\sum_{\vec k}\exp(-\mathrm{NLL}_{\text{pen}}(\mu; \vec k))$
//!   (normalized to `0` at its minimum over $\mu$, without a Laplace Hessian-determinant or
//!   prior-volume Occam factor) alongside the exact discrete lower envelope.
//! - Full statistical drivers: [`fit_discrete`], parallel [`profile_envelope_1d`] (with exact
//!   switching points and 68%/95% crossings), [`envelope_significance`], [`envelope_limits`],
//!   stat-only discrete floating ([`DiscreteModel::freeze_constrained_nuisances_keeping_discrete`]),
//!   index locking ([`DiscreteModel::lock_index`]), and single-command [`run_bias_study`].

mod averaging;
mod bias;
mod box_probability;
mod branch_and_bound;
mod envelope;
mod evidence;
mod fit;
mod model;
mod relaxation;

pub use averaging::{
    model_average_discrete, CandidateEvidence, LaplacePriorSpec, ModelAveragingResult,
};
pub use bias::{run_bias_study, run_bias_study_typed};
pub use branch_and_bound::{
    fit_discrete_bnb_audited, AuditedBnbFitResult, BnbAuditReport, DiscreteFitOptions,
};
pub use envelope::{
    envelope_limits, envelope_significance, profile_envelope_1d, EnvelopePoint, EnvelopeScanResult,
};
pub use fit::{fit_discrete, fit_discrete_with, DiscreteFitResult, EnvelopeStrategy};
pub use model::{DiscreteCandidate, DiscreteModel, DiscreteSlot};

use serde::Serialize;

use crate::fit::FitResult;

/// Model-averaging weighting scheme for discrete background families (`PAR-07`, `PAR-08`, `REV-25`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelAveragingMethod {
    /// Combine's `PVAL` penalized profile-NLL weights
    /// $w_m \propto \exp(-\mathrm{NLL}_{\mathrm{pen}, m}) = \exp(-(\mathrm{NLL}_m + \sum_s c_s k_{s,m}))$
    /// using each slot's configured `correction` factor (default $c = 0.5$). Does NOT include a
    /// Hessian-determinant or prior-volume Occam factor (`PAR-08`, `REV-25`).
    PenalizedProfile,
    /// True Akaike Information Criterion (AIC) weights
    /// $w_m \propto \exp(-\tfrac{1}{2}\mathrm{AIC}_m) = \exp(-(\mathrm{NLL}_m + k_m))$
    /// always using $c = 1.0$ per effective free parameter (`REV-25`).
    Aic,
    /// Box-integrated Laplace marginal-likelihood evidence approximation using the local Hessian
    /// determinant, gradient/box truncation mass $P_{\mathrm{box}}$, and explicitly specified
    /// priors $\pi_m$ (`PAR-07`, `REV-13`).
    LaplaceEvidence,
}

/// Explicit per-parameter prior density $\pi(\theta)$ used in [`ModelAveragingMethod::LaplaceEvidence`]
/// (`PAR-07`: priors are always explicit and never hidden).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum ParameterPrior {
    /// Uniform prior over the closed finite box `[lo, hi]`, with constant density
    /// $\pi(\theta) = 1 / (\mathrm{hi} - \mathrm{lo})$ and $\ln \pi(\theta) = -\ln(\mathrm{hi} - \mathrm{lo})$.
    UniformBox { lo: f64, hi: f64 },
    /// Normalized Gaussian prior $\mathcal{N}(\mathrm{mean}, \sigma^2)$ with
    /// $\ln \pi(\theta) = -\tfrac{1}{2}\ln(2\pi\sigma^2) - \tfrac{(\theta - \mathrm{mean})^2}{2\sigma^2}$.
    Gaussian { mean: f64, sigma: f64 },
}

/// Configuration for [`run_bias_study`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct BiasStudyConfig {
    /// Truth discrete combinations to generate toys from. If empty, uses ALL active combinations
    /// of the model for a full $M \times M$ cross-check matrix.
    pub truth_combos: Vec<Vec<usize>>,
    /// If `true`, fits BOTH the discrete envelope AND every fixed active candidate combination on
    /// every toy for a full $M \times M$ (+ envelope) bias matrix; if `false`, fits only `"envelope"`.
    pub fit_fixed_combos: bool,
    /// Injected signal strengths $\mu_{\text{inj}}$ to test (e.g., `vec![0.0, 1.0]`).
    pub injected_signals: Vec<f64>,
    /// Number of frequentist toys per `(truth_combo, injected_mu)` cell.
    pub n_toys: usize,
    /// Base deterministic seed (each toy receives an independent SplitMix64 seed so `rayon`
    /// execution is bit-reproducible regardless of thread count).
    pub seed: u64,
    /// Envelope optimization strategy used when fitting `"envelope"`.
    pub strategy: EnvelopeStrategy,
    /// Pass criterion on $|\text{median pull}|$ (default `0.14`, CMS $H\to\gamma\gamma$ bias criterion).
    pub pull_threshold: f64,
}

/// Three-state statistical verdict for a bias-study cell accounting for the finite-toy
/// standard error of the median pull $\mathrm{SE}_{\text{med}} = \sqrt{\pi/2}\,\sigma_{\text{pull}} / \sqrt{N}$
/// (`PAR-06`).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum BiasVerdict {
    /// $|\text{median pull}| < \text{pull\_threshold}$.
    Pass,
    /// $|\text{median pull}| \ge \text{pull\_threshold}$ but within $2\,\mathrm{SE}_{\text{med}}$
    /// of the threshold (not statistically significant; increase `--toys` to resolve).
    Inconclusive,
    /// Statistically significant bias ($|\text{median pull}| > \text{pull\_threshold} + 2\,\mathrm{SE}_{\text{med}}$)
    /// or zero converged toys.
    Fail,
}

/// Summary statistics for one `(truth_label, fit_label, injected_mu)` cell of a bias study.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BiasCellSummary {
    /// Label of the generating truth PDF combination.
    pub truth_label: String,
    /// Label of the fitting model (`"envelope"` or a fixed candidate combination label).
    pub fit_label: String,
    /// Injected true signal strength $\mu_{\text{inj}}$.
    pub injected_mu: f64,
    /// Number of toys with finite global and constrained envelope fits (denominator for coverage and bias).
    pub n_converged: usize,
    /// Total number of toys generated for this cell.
    pub n_toys: usize,
    /// Number of converged toys whose best-fit POI $\hat\mu$ sat on a finite POI bound (`REV-12`).
    pub n_at_poi_bound: usize,
    /// Number of converged toys with finite coverage where no one-sided $1\sigma$ crossing toward
    /// $\mu_{\mathrm{inj}}$ existed inside the POI range (included in coverage, excluded from pulls, `REV-12`).
    pub n_no_crossing: usize,
    /// Sample mean of pulls $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$.
    /// For `"envelope"` cells, uses the true asymmetric 1σ envelope error toward $\mu_{\text{inj}}$ (`PAR-05`).
    pub mean_pull: f64,
    /// Standard error of `mean_pull`: $\sigma_{\text{pull}} / \sqrt{N_{\text{conv}}}$ (`PAR-06`).
    pub mean_pull_err: f64,
    /// Sample median of pulls $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$.
    /// For `"envelope"` cells, uses the true asymmetric 1σ envelope error toward $\mu_{\text{inj}}$ (`PAR-05`).
    pub median_pull: f64,
    /// Asymptotic standard error of the median pull:
    /// $\sqrt{\pi/2} \cdot \text{pull\_width} / \sqrt{N_{\text{conv}}} \approx 1.2533 \cdot \sigma_{\text{pull}} / \sqrt{N}$
    /// (`PAR-06`).
    pub median_pull_se: f64,
    /// Alias of [`Self::median_pull_se`] for uniform `*_err` naming across all summaries (`PAR-06`).
    pub median_pull_err: f64,
    /// Sample standard deviation of pulls.
    pub pull_width: f64,
    /// Asymptotic standard error of `pull_width` (fourth-moment / kurtosis-adjusted SE of sample SD,
    /// falling back to $\sigma_{\text{pull}} / \sqrt{2(N_{\text{conv}} - 1)}$ when $N < 4$, `PAR-06`).
    pub pull_width_err: f64,
    /// Mean raw signal-strength bias $\langle \hat\mu - \mu_{\text{inj}} \rangle$.
    pub mean_bias_mu: f64,
    /// Standard error of raw signal-strength bias `mean_bias_mu`: $\sigma_{\text{bias}} / \sqrt{N_{\text{conv}}}$ (`PAR-06`).
    pub bias_err: f64,
    /// Empirical 68% coverage. For `"envelope"` cells, computed from the exact constrained
    /// envelope test $2(\mathrm{NLL}_{\text{env}}(\mu_{\text{inj}}) - \mathrm{NLL}_{\text{env}}(\hat\mu)) \le 1.0$ (`PAR-05`).
    pub coverage_68: f64,
    /// Exact binomial standard error on `coverage_68` (with 68.3% Clopper–Pearson boundary guard when $k \in \{0, N\}$, `PAR-06`).
    pub coverage_68_err: f64,
    /// Empirical 95% coverage. For `"envelope"` cells, computed from the exact constrained
    /// envelope test $2(\mathrm{NLL}_{\text{env}}(\mu_{\text{inj}}) - \mathrm{NLL}_{\text{env}}(\hat\mu)) \le 3.8415$ (`PAR-05`).
    pub coverage_95: f64,
    /// Exact binomial standard error on `coverage_95` (with 68.3% Clopper–Pearson boundary guard when $k \in \{0, N\}$, `PAR-06`).
    pub coverage_95_err: f64,
    /// Profile-likelihood envelope 68% coverage (`coverage_68` for `"envelope"` cells, `PAR-05`).
    pub envelope_coverage_68: f64,
    /// Standard error on `envelope_coverage_68` (`PAR-05`, `PAR-06`).
    pub envelope_coverage_68_err: f64,
    /// Profile-likelihood envelope median pull (`median_pull` for `"envelope"` cells, `PAR-05`).
    pub envelope_median_pull: f64,
    /// Profile-likelihood envelope mean pull (`mean_pull` for `"envelope"` cells, `PAR-05`).
    pub envelope_mean_pull: f64,
    /// Standard error on `envelope_mean_pull` (`PAR-05`, `PAR-06`).
    pub envelope_mean_pull_err: f64,
    /// Diagnostic winning-candidate Hesse median pull (equals `median_pull` for fixed-combo cells;
    /// lets `"envelope"` cells be compared directly against the naive winner-Hesse approximation, `PAR-05`).
    pub hesse_median_pull: f64,
    /// Diagnostic winning-candidate Hesse 68% coverage (equals `coverage_68` for fixed-combo cells, `PAR-05`).
    pub hesse_coverage_68: f64,
    /// Exact binomial standard error on `hesse_coverage_68` (`PAR-06`).
    pub hesse_coverage_68_err: f64,
    /// Three-state statistical verdict (`Pass`, `Inconclusive`, `Fail`) incorporating `median_pull_se` (`PAR-06`).
    pub verdict: BiasVerdict,
    /// `true` iff `|median_pull| > pull_threshold + 2 * median_pull_se` (statistically significant exceedance, `PAR-06`).
    pub statistically_significant_bias: bool,
    /// `true` iff `verdict == BiasVerdict::Pass` (`Inconclusive` and `Fail` both give `false`, `REV-27`).
    pub passed: bool,
    /// All per-toy pulls $(\hat\mu - \mu_{\text{inj}}) / \sigma_{\hat\mu}$ with a defined $\sigma_{\hat\mu}$,
    /// in toy-index order.
    pub pulls: Vec<f64>,
}

/// Aggregated result of [`run_bias_study`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BiasStudyResult {
    /// Primary POI name (e.g., `"r"`).
    pub poi: String,
    /// Bias pass criterion on $|\text{median pull}|$ used to evaluate `verdict` / `passed`.
    pub pull_threshold: f64,
    /// Three-state overall verdict across `"envelope"` cells (or all cells if no `"envelope"` cells
    /// exist): `Pass` iff all cells `Pass`, `Fail` if any cell `Fail`, else `Inconclusive` (`REV-27`).
    pub overall_verdict: BiasVerdict,
    /// `true` iff `overall_verdict == BiasVerdict::Pass` (`REV-27`).
    pub all_passed: bool,
    /// Diagnostic warnings (e.g., low toy count where `median_pull_se > pull_threshold / 3`, `PAR-06`,
    /// or toys hitting POI bounds / truncated crossings, `REV-12`).
    pub warnings: Vec<String>,
    /// All evaluated `(truth, fit, injected_mu)` cells.
    pub cells: Vec<BiasCellSummary>,
}

/// Mix the bits of a seed (SplitMix64).
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Derive an independent deterministic seed from `(base_seed, truth_idx, mu_idx, toy_idx)`.
fn derive_toy_seed(base_seed: u64, truth_idx: usize, mu_idx: usize, toy_idx: usize) -> u64 {
    let mut s = splitmix64(base_seed ^ 0xD15C_2E7E_B1A5_0001);
    s = splitmix64(s ^ (truth_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    s = splitmix64(s ^ (mu_idx as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    splitmix64(s ^ (toy_idx as u64).wrapping_mul(0x94D0_49BB_1331_11EB))
}

/// `fixed`, after those of `others` that have a different name.
fn merge_fixed(fixed: &[(String, f64)], others: &[(String, f64)]) -> Vec<(String, f64)> {
    let is_free = |(name, _): &&(String, f64)| fixed.iter().all(|(other, _)| other != name);
    let others = others.iter().filter(is_free);
    others.chain(fixed).cloned().collect()
}

/// The value of the free parameter `name`, the `k`-th of the model, and its error, if the fit found both.
fn poi_and_error(fit: &FitResult, name: &str, k: usize) -> Option<(f64, f64)> {
    let value = fit.point[k];
    let error = fit.errors[fit.names.iter().position(|free| free == name)?];
    let is_good = fit.converged && value.is_finite() && error.is_finite() && error > 0.0;
    is_good.then_some((value, error))
}

// Compile-time thread-safety guarantees (`Send + Sync + Clone + Debug`).
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone + std::fmt::Debug>() {}
    assert_send_sync::<DiscreteCandidate>();
    assert_send_sync::<DiscreteSlot>();
    assert_send_sync::<DiscreteModel>();
    assert_send_sync::<EnvelopeStrategy>();
    assert_send_sync::<DiscreteFitResult>();
    assert_send_sync::<EnvelopePoint>();
    assert_send_sync::<EnvelopeScanResult>();
    assert_send_sync::<BiasStudyConfig>();
    assert_send_sync::<BiasCellSummary>();
    assert_send_sync::<BiasStudyResult>();
};
