//! Bayesian inference: `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC` & Hessian-preconditioned
//! Hamiltonian Monte Carlo (`G4.01` + `REV-STAT-16`).
//!
//! # Methods
//! - [`bayesian_simple`]: deterministic adaptive 15-point Gauss–Kronrod (G7–K15) quadrature
//!   marginalization for 0–3 free nuisance parameters (log-sum-exp stabilized, matching CMS Combine
//!   `-M BayesianSimple` on flat priors and supporting objective Jeffreys priors and exact HPD
//!   intervals natively).
//! - [`bayesian_toy_mc`]: parallel `rayon` Monte Carlo nuisance marginalization sampling from
//!   exact constraint priors with log-sum-exp weight integration and bug-free batch standard errors
//!   (fixing Combine `BayesianToyMC.cc:107`'s double-division SEM bug).
//! - [`markov_chain_mc`]: parallel multi-chain MCMC supporting BOTH:
//!   - [`ProposalKind::MetropolisHastings`]: regularized Hessian-covariance-tuned random-walk MH
//!     with Robbins–Monro warmup adaptation.
//!   - [`ProposalKind::PreconditionedHmc`]: *Beyond Combine* — Hessian-mass-matrix preconditioned
//!     Hamiltonian Monte Carlo using exact analytic gradients (`Model::nll_and_grad`), unconstrained
//!     bijection transforms with exact log-Jacobians, Hoffman–Gelman dual-averaging step-size
//!     adaptation, exact Metropolis accept/reject, split-$\hat R$, Geyer autocorrelation ESS,
//!     divergence tracking, and [`McmcResult::debug_chains_json`] (`debugChains.py` replacement).

use serde_json::{json, Map, Value};

use crate::model::Model;
use crate::stats::quantile_sorted;

mod convergence;
mod marginal;
mod mcmc;
mod posterior;
mod prior;
mod quadrature;
mod sampler;
mod simple;
mod spline;
mod target;
mod toy_mc;

pub use convergence::{quantile_ess, split_rhat_and_ess, tail_ess};
pub use mcmc::markov_chain_mc;
pub use prior::jeffreys_fisher_info;
pub use simple::bayesian_simple;
pub use toy_mc::bayesian_toy_mc;

use convergence::{mean_and_std, pooled};
use posterior::Summary;

/// Prior density $\pi(\mu)$ placed on the Parameter of Interest (POI) $\mu \in [r_{\min}, r_{\max}]$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PriorKind {
    /// Uniform flat prior $\pi(\mu) \propto 1$ on $[r_{\min}, r_{\max}]$ (CMS Combine default).
    Flat,
    /// Objective 1D Fisher-information prior $\pi(\mu) \propto \sqrt{I(\mu)}$ (`REV-STAT-16`, `TOY-16`).
    ///
    /// When there are no free nuisances, this is the exact reparameterization-invariant 1D Jeffreys
    /// prior (reducing to CMS Combine's `1/sqrt(r)` when $b = 0$). When free nuisances are present,
    /// it evaluates the **nominal-nuisance Schur-complement Fisher prior**
    /// $I_{\mathrm{eff}}(\mu) = F_{\mu\mu} - F_{\mu\nu} F_{\nu\nu}^{-1} F_{\nu\mu}$ at nominal
    /// nuisances (not the full multivariate $\sqrt{\det F}$ or a Bernardo reference prior).
    /// Accepted under both `"jeffreys"` and CMS Combine's `"1/sqrt(r)"` alias via [`PriorKind::parse`].
    Jeffreys,
    /// Scale-invariant log-uniform prior $\pi(\mu) \propto 1/\mu$ (requires $r_{\min} > 0$).
    LogUniform,
    /// Gaussian prior $\mathcal{N}(\text{mean}, \text{sigma}^2)$ truncated to $[r_{\min}, r_{\max}]$.
    Gaussian { mean: f64, sigma: f64 },
}

impl PriorKind {
    /// Short human-readable identifier for JSON / logs.
    pub fn as_str(&self) -> &'static str {
        match self {
            PriorKind::Flat => "flat",
            PriorKind::Jeffreys => "jeffreys",
            PriorKind::LogUniform => "log_uniform",
            PriorKind::Gaussian { .. } => "gaussian",
        }
    }

    /// Parse a prior specification (accepting CMS Combine's `"1/sqrt(r)"` alias for
    /// [`PriorKind::Jeffreys`], `TOY-16`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let mut text = raw.to_ascii_lowercase();
        text.retain(|c| !c.is_ascii_whitespace());
        match text.as_str() {
            "" | "flat" | "uniform" => return Ok(PriorKind::Flat),
            "jeffreys" | "1/sqrt(r)" | "1/sqrt(mu)" => return Ok(PriorKind::Jeffreys),
            "log-uniform" | "log_uniform" | "loguniform" | "1/r" => {
                return Ok(PriorKind::LogUniform)
            }
            _ => {}
        }
        let gaussian = text
            .strip_prefix("gaussian:")
            .or_else(|| text.strip_prefix("gauss:"));
        let Some(gaussian) = gaussian else {
            return Err(format!(
                "unknown prior '{raw}': expected 'flat', 'jeffreys', '1/sqrt(r)', 'log-uniform', or 'gaussian:<mean>,<sigma>'"
            ));
        };
        let numbers = gaussian
            .split_once(',')
            .filter(|(_, rest)| !rest.contains(','));
        let Some((mean, sigma)) = numbers else {
            return Err(format!(
                "invalid gaussian prior '{raw}': expected 'gaussian:<mean>,<sigma>'"
            ));
        };
        let number = |text: &str, what: &str| -> Result<f64, String> {
            text.parse()
                .map_err(|_| format!("invalid gaussian prior {what} in '{raw}'"))
        };
        let (mean, sigma) = (number(mean, "mean")?, number(sigma, "sigma")?);
        if !(mean.is_finite() && sigma.is_finite() && sigma > 0.0) {
            return Err(format!(
                "invalid gaussian prior '{raw}': mean must be finite and sigma > 0"
            ));
        }
        Ok(PriorKind::Gaussian { mean, sigma })
    }
}

/// Posterior credible interval convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntervalKind {
    /// One-sided upper credible limit $[r_{\min}, r_{\mathrm{up}}]$ with posterior probability `cl`
    /// (Combine default `leftSideTailFraction = 0`).
    UpperLimit,
    /// Equal-tailed central credible interval $[Q((1 - \mathrm{cl})/2), Q((1 + \mathrm{cl})/2)]$.
    Central,
    /// Exact Highest Posterior Density (HPD) shortest credible interval of probability `cl`.
    ShortestHpd,
}

impl IntervalKind {
    /// Short identifier for JSON / logs.
    pub fn as_str(self) -> &'static str {
        match self {
            IntervalKind::UpperLimit => "upper_limit",
            IntervalKind::Central => "central",
            IntervalKind::ShortestHpd => "shortest_hpd",
        }
    }
}

/// MCMC proposal transition kernel for [`markov_chain_mc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalKind {
    /// Covariance-tuned Gaussian random-walk Metropolis–Hastings.
    MetropolisHastings,
    /// Hessian-mass-matrix preconditioned Hamiltonian Monte Carlo with exact analytic gradients.
    PreconditionedHmc,
}

impl ProposalKind {
    /// Short identifier for JSON / logs.
    pub fn as_str(self) -> &'static str {
        match self {
            ProposalKind::MetropolisHastings => "metropolis_hastings",
            ProposalKind::PreconditionedHmc => "preconditioned_hmc",
        }
    }
}

/// Configuration for [`bayesian_simple`] and [`bayesian_toy_mc`].
#[derive(Debug, Clone, PartialEq)]
pub struct BayesianOptions {
    /// Credibility level in `(0, 1)` (default: `0.95`).
    pub cl: f64,
    /// Lower prior bound on the primary POI (default: `0.0`).
    pub r_min: f64,
    /// Upper prior bound on the primary POI (default: `20.0`).
    pub r_max: f64,
    /// Prior distribution on the POI (default: [`PriorKind::Flat`]).
    pub prior: PriorKind,
    /// Credible interval convention (default: [`IntervalKind::UpperLimit`]).
    pub interval: IntervalKind,
    /// Number of tabulated posterior density/CDF grid points (default: `200`).
    pub n_grid: usize,
    /// Maximum free nuisance parameters allowed in [`bayesian_simple`] (default: `3`).
    pub max_nuis_dim: usize,
    /// Total Monte Carlo nuisance draws for [`bayesian_toy_mc`] (default: `4000`).
    pub n_toys: usize,
    /// Independent sub-batches used by [`bayesian_toy_mc`] to estimate exact MC SEM (default: `10`).
    pub n_tries: usize,
    /// Deterministic base RNG seed for [`bayesian_toy_mc`] (default: `12345`).
    pub seed: u64,
    /// Relative integration tolerance for [`bayesian_simple`] (default: `1e-7`).
    pub tolerance: f64,
}

impl Default for BayesianOptions {
    fn default() -> Self {
        Self {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Flat,
            interval: IntervalKind::UpperLimit,
            n_grid: 200,
            max_nuis_dim: 3,
            n_toys: 4000,
            n_tries: 10,
            seed: 12345,
            tolerance: 1e-7,
        }
    }
}

/// Result returned by [`bayesian_simple`] and [`bayesian_toy_mc`].
#[derive(Debug, Clone, PartialEq)]
pub struct BayesianResult {
    /// Method name (`"BayesianSimple"` or `"BayesianToyMC"`).
    pub method: String,
    /// Primary POI name.
    pub poi: String,
    /// Credibility level `cl`.
    pub cl: f64,
    /// Prior used on the POI.
    pub prior: PriorKind,
    /// Credible interval convention used.
    pub interval_kind: IntervalKind,
    /// Credible interval lower endpoint (`r_min` for `UpperLimit`).
    pub lower: f64,
    /// Credible interval upper endpoint (the credible upper limit for `UpperLimit`).
    pub upper: f64,
    /// Monte Carlo standard error on the upper limit / interval endpoint (`0.0` for deterministic quadrature).
    pub limit_err: f64,
    /// Posterior mean $\mathbb{E}[\mu \mid x]$.
    pub posterior_mean: f64,
    /// Posterior median $Q(0.5)$.
    pub posterior_median: f64,
    /// Posterior mode (MAP) $\arg\max_\mu p(\mu \mid x)$.
    pub posterior_mode: f64,
    /// Posterior standard deviation $\sqrt{\mathrm{Var}[\mu \mid x]}$.
    pub posterior_std: f64,
    /// Log marginal evidence $\ln Z$ (up to constant data Stirling terms).
    pub log_evidence: f64,
    /// Tabulated POI values $\mu_i \in [r_{\min}, r_{\max}]$.
    pub r_grid: Vec<f64>,
    /// Normalized posterior density $p(\mu_i \mid x)$ at each grid point.
    pub posterior_density: Vec<f64>,
    /// Posterior CDF $F(\mu_i \mid x)$ at each grid point.
    pub posterior_cdf: Vec<f64>,
    /// Number of free nuisance parameters marginalized over.
    pub n_free_nuisances: usize,
}

impl BayesianResult {
    /// The result of `method`, with an error of 0.
    fn new(
        method: &str,
        model: &Model,
        opts: &BayesianOptions,
        n_free_nuisances: usize,
        r_grid: Vec<f64>,
        posterior: Summary,
    ) -> Self {
        BayesianResult {
            method: method.to_string(),
            poi: model.names[model.primary_poi()].clone(),
            cl: opts.cl,
            prior: opts.prior,
            interval_kind: opts.interval,
            lower: posterior.lower,
            upper: posterior.upper,
            limit_err: 0.0,
            posterior_mean: posterior.mean,
            posterior_median: posterior.median,
            posterior_mode: posterior.mode,
            posterior_std: posterior.std,
            log_evidence: posterior.ln_evidence,
            r_grid,
            posterior_density: posterior.density,
            posterior_cdf: posterior.cdf,
            n_free_nuisances,
        }
    }

    /// Serialize this Bayesian inference result to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "method": self.method,
            "poi": self.poi,
            "cl": self.cl,
            "prior": self.prior.as_str(),
            "interval_kind": self.interval_kind.as_str(),
            "lower": self.lower,
            "upper": self.upper,
            "limit_err": self.limit_err,
            "posterior_mean": self.posterior_mean,
            "posterior_median": self.posterior_median,
            "posterior_mode": self.posterior_mode,
            "posterior_std": self.posterior_std,
            "log_evidence": self.log_evidence,
            "n_free_nuisances": self.n_free_nuisances,
            "r_grid": self.r_grid,
            "posterior_density": self.posterior_density,
            "posterior_cdf": self.posterior_cdf,
        })
    }
}

/// Configuration for [`markov_chain_mc`].
#[derive(Debug, Clone, PartialEq)]
pub struct McmcOptions {
    /// Credibility level in `(0, 1)` (default: `0.95`).
    pub cl: f64,
    /// Lower prior bound on the primary POI (default: `0.0`).
    pub r_min: f64,
    /// Upper prior bound on the primary POI (default: `20.0`).
    pub r_max: f64,
    /// Prior distribution on the POI (default: [`PriorKind::Flat`]).
    pub prior: PriorKind,
    /// Credible interval convention (default: [`IntervalKind::UpperLimit`]).
    pub interval: IntervalKind,
    /// Transition kernel: [`ProposalKind::PreconditionedHmc`] (default) or [`ProposalKind::MetropolisHastings`].
    pub proposal: ProposalKind,
    /// Number of parallel MCMC chains (default: `4`).
    pub n_chains: usize,
    /// Retained post-burn-in draws per chain (default: `2000`).
    pub n_samples: usize,
    /// Burn-in / warmup iterations discarded per chain (default: `500`).
    pub burn_in: usize,
    /// Thinning interval after burn-in (default: `1`).
    pub thin: usize,
    /// Deterministic base RNG seed (default: `12345`).
    pub seed: u64,
    /// Number of leapfrog integration steps per HMC trajectory (default: `10`).
    pub hmc_leapfrog_steps: usize,
    /// Optional fixed HMC step size; `None` enables Hoffman–Gelman dual-averaging warmup adaptation.
    pub hmc_step_size: Option<f64>,
    /// Optional target acceptance probability (`None` selects `0.65` for HMC and `0.234`/`0.44` for MH).
    pub target_accept: Option<f64>,
}

impl Default for McmcOptions {
    fn default() -> Self {
        Self {
            cl: 0.95,
            r_min: 0.0,
            r_max: 20.0,
            prior: PriorKind::Flat,
            interval: IntervalKind::UpperLimit,
            proposal: ProposalKind::PreconditionedHmc,
            n_chains: 4,
            n_samples: 2000,
            burn_in: 500,
            thin: 1,
            seed: 12345,
            hmc_leapfrog_steps: 10,
            hmc_step_size: None,
            target_accept: None,
        }
    }
}

/// Per-parameter posterior summary and convergence diagnostics from [`markov_chain_mc`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParamMcmcSummary {
    /// Parameter name in `Model::names`.
    pub name: String,
    /// Posterior sample mean across all chains.
    pub mean: f64,
    /// Posterior sample standard deviation across all chains.
    pub std: f64,
    /// Posterior sample median.
    pub median: f64,
    /// 2.5% posterior quantile.
    pub q025: f64,
    /// 16% posterior quantile.
    pub q16: f64,
    /// 84% posterior quantile.
    pub q84: f64,
    /// 97.5% posterior quantile.
    pub q975: f64,
    /// Rank-normalized folded split-$\hat R$ Gelman–Rubin convergence diagnostic (Vehtari et al. 2021; target `< 1.01`).
    pub split_rhat: f64,
    /// Bulk Effective Sample Size (ESS) via Geyer's initial monotone positive sequence on rank-normalized chains.
    pub ess: f64,
    /// Tail Effective Sample Size ($\min(\mathrm{ESS}_{q05}, \mathrm{ESS}_{q95})$, Vehtari et al. 2021; `TOY-22`).
    pub ess_tail: f64,
}

impl ParamMcmcSummary {
    /// Serialize this parameter summary to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "mean": self.mean,
            "std": self.std,
            "median": self.median,
            "q025": self.q025,
            "q16": self.q16,
            "q84": self.q84,
            "q975": self.q975,
            "split_rhat": self.split_rhat,
            "ess": self.ess,
            "ess_tail": self.ess_tail,
        })
    }
}

/// Result returned by [`markov_chain_mc`], including full convergence diagnostics and
/// [`McmcResult::debug_chains_json`] (`debugChains.py` replacement).
#[derive(Debug, Clone, PartialEq)]
pub struct McmcResult {
    /// Primary POI name.
    pub poi: String,
    /// Credibility level `cl`.
    pub cl: f64,
    /// Prior used on the POI.
    pub prior: PriorKind,
    /// Credible interval convention used.
    pub interval_kind: IntervalKind,
    /// Proposal algorithm executed.
    pub proposal: ProposalKind,
    /// Credible interval lower endpoint (`r_min` for `UpperLimit`).
    pub lower: f64,
    /// Credible interval upper endpoint.
    pub upper: f64,
    /// Estimated Monte Carlo / cross-chain standard error on `upper` (`EXT-31c`).
    pub limit_err: f64,
    /// Posterior mean of the primary POI.
    pub posterior_mean: f64,
    /// Posterior median of the primary POI.
    pub posterior_median: f64,
    /// Posterior standard deviation of the primary POI.
    pub posterior_std: f64,
    /// Split-$\hat R$ Gelman–Rubin diagnostic of the primary POI.
    pub split_rhat: f64,
    /// Worst (maximum) split-$\hat R$ across all sampled parameters.
    pub max_split_rhat: f64,
    /// Bulk Effective Sample Size (ESS) of the primary POI.
    pub ess: f64,
    /// Minimum bulk ESS across all sampled parameters.
    pub min_ess: f64,
    /// Tail Effective Sample Size ($\min(\mathrm{ESS}_{q05}, \mathrm{ESS}_{q95})$) of the primary POI (`TOY-22`).
    pub ess_tail: f64,
    /// Minimum tail ESS across all sampled parameters (`TOY-22`).
    pub min_ess_tail: f64,
    /// Diagnostic convergence/mixing warnings (`TOY-22`).
    pub warnings: Vec<String>,
    /// Mean Metropolis accept rate across all chains (post-burn-in).
    pub acceptance_rate: f64,
    /// Per-chain Metropolis accept rates (post-burn-in).
    pub chain_acceptance_rates: Vec<f64>,
    /// Number of parallel chains executed.
    pub n_chains: usize,
    /// Retained samples per chain.
    pub n_samples_per_chain: usize,
    /// Burn-in iterations discarded per chain.
    pub burn_in: usize,
    /// Total retained samples (`n_chains * n_samples_per_chain`).
    pub total_samples: usize,
    /// Total post-burn-in divergent HMC transitions (`0` for MH).
    pub n_divergences: usize,
    /// Mean adapted step size (HMC $\epsilon$ or MH scale) used post-burn-in.
    pub adapted_step_size: f64,
    /// Posterior summaries and diagnostics for every sampled parameter (POI first).
    pub param_summaries: Vec<ParamMcmcSummary>,
    /// Retained POI sample traces, one `Vec<f64>` per chain.
    pub poi_chains: Vec<Vec<f64>>,
}

impl McmcResult {
    /// Produce a structured diagnostic JSON report replacing Combine's `debugChains.py`:
    /// includes per-chain summary statistics, traces, acceptance rates, split-$\hat R$, ESS,
    /// divergence counts, and credible interval metadata.
    pub fn debug_chains_json(&self) -> Value {
        let chain_json = |(id, trace): (usize, &Vec<f64>)| {
            let (mean, std) = mean_and_std(trace);
            let sorted = pooled(std::slice::from_ref(trace));
            json!({
                "chain_id": id,
                "n_samples": trace.len(),
                "acceptance_rate": self.chain_acceptance_rates.get(id).copied().unwrap_or(0.0),
                "mean": mean,
                "std": std,
                "median": quantile_sorted(&sorted, 0.5),
                "q95": quantile_sorted(&sorted, 0.95),
                "poi_trace": trace,
            })
        };
        let mut json = self.summary_json();
        json.insert(
            "chains".into(),
            self.poi_chains.iter().enumerate().map(chain_json).collect(),
        );
        Value::Object(json)
    }

    /// Serialize compact MCMC summary (without raw sample traces) to JSON.
    pub fn to_json(&self) -> Value {
        let mut json = self.summary_json();
        json.shift_remove("limit_err");
        Value::Object(json)
    }

    fn summary_json(&self) -> Map<String, Value> {
        let parameters = self.param_summaries.iter();
        let parameters: Vec<Value> = parameters.map(ParamMcmcSummary::to_json).collect();
        let entries = [
            ("method", json!("MarkovChainMC")),
            ("poi", json!(self.poi)),
            ("proposal", json!(self.proposal.as_str())),
            ("prior", json!(self.prior.as_str())),
            ("interval_kind", json!(self.interval_kind.as_str())),
            ("cl", json!(self.cl)),
            ("lower", json!(self.lower)),
            ("upper", json!(self.upper)),
            ("limit_err", json!(self.limit_err)),
            ("posterior_mean", json!(self.posterior_mean)),
            ("posterior_median", json!(self.posterior_median)),
            ("posterior_std", json!(self.posterior_std)),
            ("split_rhat", json!(self.split_rhat)),
            ("max_split_rhat", json!(self.max_split_rhat)),
            ("ess", json!(self.ess)),
            ("min_ess", json!(self.min_ess)),
            ("ess_tail", json!(self.ess_tail)),
            ("min_ess_tail", json!(self.min_ess_tail)),
            ("warnings", json!(self.warnings)),
            ("acceptance_rate", json!(self.acceptance_rate)),
            ("n_chains", json!(self.n_chains)),
            ("n_samples_per_chain", json!(self.n_samples_per_chain)),
            ("burn_in", json!(self.burn_in)),
            ("total_samples", json!(self.total_samples)),
            ("n_divergences", json!(self.n_divergences)),
            ("adapted_step_size", json!(self.adapted_step_size)),
            ("parameters", json!(parameters)),
        ];
        let entries = entries.into_iter();
        entries
            .map(|(key, value)| (key.to_string(), value))
            .collect()
    }
}

/// Check the options that all methods share.
fn check_prior(cl: f64, r_min: f64, r_max: f64, prior: PriorKind) -> Result<(), String> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("bayesian: cl must lie in (0, 1), got {cl}"));
    }
    if !(r_min.is_finite() && r_max.is_finite() && r_max > r_min) {
        return Err(format!(
            "bayesian: require finite r_min < r_max, got [{r_min}, {r_max}]"
        ));
    }
    match prior {
        PriorKind::LogUniform if r_min <= 0.0 => Err(format!(
            "bayesian: LogUniform prior requires r_min > 0, got r_min = {r_min}"
        )),
        PriorKind::Gaussian { mean, sigma }
            if !(mean.is_finite() && sigma > 0.0 && sigma.is_finite()) =>
        {
            Err(format!(
                "bayesian: Gaussian prior requires finite mean and sigma > 0, got ({mean}, {sigma})"
            ))
        }
        _ => Ok(()),
    }
}

/// The parameters that are integrated over: all but the primary POI and the constant ones.
fn free_nuisances(model: &Model) -> Vec<usize> {
    let poi = model.primary_poi();
    let parameters = 0..model.names.len();
    parameters
        .filter(|k| *k != poi && !model.constant.contains(k))
        .collect()
}
