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

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use nalgebra::DMatrix;
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use statrs::function::gamma::{gamma_lr, ln_gamma};

use crate::fit::{fit, hessian_fg, Rng};
use crate::lbfgs;
use crate::likelihood::norm_ppf;
use crate::model::Model;
use crate::roots::brentq;
use crate::toys::{bifur_gauss_cdf, derive_toy_seed};

// ---------------------------------------------------------------------------
// Public enums & option/result structs
// ---------------------------------------------------------------------------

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
        let s: String = raw
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect::<String>()
            .to_ascii_lowercase();
        match s.as_str() {
            "" | "flat" | "uniform" => Ok(PriorKind::Flat),
            "jeffreys" | "1/sqrt(r)" | "1/sqrt(mu)" => Ok(PriorKind::Jeffreys),
            "log-uniform" | "log_uniform" | "loguniform" | "1/r" => Ok(PriorKind::LogUniform),
            other => {
                if let Some(rest) = other
                    .strip_prefix("gaussian:")
                    .or_else(|| other.strip_prefix("gauss:"))
                {
                    let parts: Vec<&str> = rest.split(',').collect();
                    if parts.len() != 2 {
                        return Err(format!(
                            "invalid gaussian prior '{raw}': expected 'gaussian:<mean>,<sigma>'"
                        ));
                    }
                    let mean: f64 = parts[0]
                        .parse()
                        .map_err(|_| format!("invalid gaussian prior mean in '{raw}'"))?;
                    let sigma: f64 = parts[1]
                        .parse()
                        .map_err(|_| format!("invalid gaussian prior sigma in '{raw}'"))?;
                    if !(mean.is_finite() && sigma.is_finite() && sigma > 0.0) {
                        return Err(format!(
                            "invalid gaussian prior '{raw}': mean must be finite and sigma > 0"
                        ));
                    }
                    return Ok(PriorKind::Gaussian { mean, sigma });
                }
                Err(format!(
                    "unknown prior '{raw}': expected 'flat', 'jeffreys', '1/sqrt(r)', 'log-uniform', or 'gaussian:<mean>,<sigma>'"
                ))
            }
        }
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
    /// Serialize this Bayesian inference result to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "method": self.method,
            "poi": self.poi,
            "cl": self.cl,
            "prior": self.prior.as_str(),
            "interval_kind": self.interval_kind.as_str(),
            "lower": json_num(self.lower),
            "upper": json_num(self.upper),
            "limit_err": json_num(self.limit_err),
            "posterior_mean": json_num(self.posterior_mean),
            "posterior_median": json_num(self.posterior_median),
            "posterior_mode": json_num(self.posterior_mode),
            "posterior_std": json_num(self.posterior_std),
            "log_evidence": json_num(self.log_evidence),
            "n_free_nuisances": self.n_free_nuisances,
            "r_grid": self.r_grid.iter().copied().map(json_num).collect::<Vec<_>>(),
            "posterior_density": self.posterior_density.iter().copied().map(json_num).collect::<Vec<_>>(),
            "posterior_cdf": self.posterior_cdf.iter().copied().map(json_num).collect::<Vec<_>>(),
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
            "mean": json_num(self.mean),
            "std": json_num(self.std),
            "median": json_num(self.median),
            "q025": json_num(self.q025),
            "q16": json_num(self.q16),
            "q84": json_num(self.q84),
            "q975": json_num(self.q975),
            "split_rhat": json_num(self.split_rhat),
            "ess": json_num(self.ess),
            "ess_tail": json_num(self.ess_tail),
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
        let chains_meta: Vec<Value> = self
            .poi_chains
            .iter()
            .enumerate()
            .map(|(cid, trace)| {
                let (m, s) = mean_and_std(trace);
                let mut sorted = trace.clone();
                sorted.sort_by(f64::total_cmp);
                let q50 = quantile_sorted(&sorted, 0.5);
                let q95 = quantile_sorted(&sorted, 0.95);
                let acc = self.chain_acceptance_rates.get(cid).copied().unwrap_or(0.0);
                json!({
                    "chain_id": cid,
                    "n_samples": trace.len(),
                    "acceptance_rate": json_num(acc),
                    "mean": json_num(m),
                    "std": json_num(s),
                    "median": json_num(q50),
                    "q95": json_num(q95),
                    "poi_trace": trace.iter().copied().map(json_num).collect::<Vec<_>>(),
                })
            })
            .collect();

        let mut root = Map::new();
        root.insert("method".into(), json!("MarkovChainMC"));
        root.insert("poi".into(), json!(self.poi));
        root.insert("proposal".into(), json!(self.proposal.as_str()));
        root.insert("prior".into(), json!(self.prior.as_str()));
        root.insert("interval_kind".into(), json!(self.interval_kind.as_str()));
        root.insert("cl".into(), json!(self.cl));
        root.insert("lower".into(), json_num(self.lower));
        root.insert("upper".into(), json_num(self.upper));
        root.insert("limit_err".into(), json_num(self.limit_err));
        root.insert("posterior_mean".into(), json_num(self.posterior_mean));
        root.insert("posterior_median".into(), json_num(self.posterior_median));
        root.insert("posterior_std".into(), json_num(self.posterior_std));
        root.insert("split_rhat".into(), json_num(self.split_rhat));
        root.insert("max_split_rhat".into(), json_num(self.max_split_rhat));
        root.insert("ess".into(), json_num(self.ess));
        root.insert("min_ess".into(), json_num(self.min_ess));
        root.insert("ess_tail".into(), json_num(self.ess_tail));
        root.insert("min_ess_tail".into(), json_num(self.min_ess_tail));
        root.insert("warnings".into(), json!(self.warnings));
        root.insert("acceptance_rate".into(), json_num(self.acceptance_rate));
        root.insert("n_chains".into(), json!(self.n_chains));
        root.insert(
            "n_samples_per_chain".into(),
            json!(self.n_samples_per_chain),
        );
        root.insert("burn_in".into(), json!(self.burn_in));
        root.insert("total_samples".into(), json!(self.total_samples));
        root.insert("n_divergences".into(), json!(self.n_divergences));
        root.insert("adapted_step_size".into(), json_num(self.adapted_step_size));
        root.insert(
            "parameters".into(),
            Value::Array(
                self.param_summaries
                    .iter()
                    .map(ParamMcmcSummary::to_json)
                    .collect(),
            ),
        );
        root.insert("chains".into(), Value::Array(chains_meta));
        Value::Object(root)
    }

    /// Serialize compact MCMC summary (without raw sample traces) to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "method": "MarkovChainMC",
            "poi": self.poi,
            "proposal": self.proposal.as_str(),
            "prior": self.prior.as_str(),
            "interval_kind": self.interval_kind.as_str(),
            "cl": self.cl,
            "lower": json_num(self.lower),
            "upper": json_num(self.upper),
            "posterior_mean": json_num(self.posterior_mean),
            "posterior_median": json_num(self.posterior_median),
            "posterior_std": json_num(self.posterior_std),
            "split_rhat": json_num(self.split_rhat),
            "max_split_rhat": json_num(self.max_split_rhat),
            "ess": json_num(self.ess),
            "min_ess": json_num(self.min_ess),
            "ess_tail": json_num(self.ess_tail),
            "min_ess_tail": json_num(self.min_ess_tail),
            "warnings": self.warnings,
            "acceptance_rate": json_num(self.acceptance_rate),
            "n_chains": self.n_chains,
            "n_samples_per_chain": self.n_samples_per_chain,
            "burn_in": self.burn_in,
            "total_samples": self.total_samples,
            "n_divergences": self.n_divergences,
            "adapted_step_size": json_num(self.adapted_step_size),
            "parameters": self.param_summaries.iter().map(ParamMcmcSummary::to_json).collect::<Vec<_>>(),
        })
    }
}

fn json_num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

// ---------------------------------------------------------------------------
// Prior validation & 1D Fisher-information Jeffreys prior
// ---------------------------------------------------------------------------

fn validate_prior_and_bounds(
    cl: f64,
    r_min: f64,
    r_max: f64,
    prior: PriorKind,
) -> Result<(), String> {
    if !(cl > 0.0 && cl < 1.0 && cl.is_finite()) {
        return Err(format!("bayesian: cl must lie in (0, 1), got {cl}"));
    }
    if !(r_min.is_finite() && r_max.is_finite() && r_max > r_min) {
        return Err(format!(
            "bayesian: require finite r_min < r_max, got [{r_min}, {r_max}]"
        ));
    }
    match prior {
        PriorKind::Flat | PriorKind::Jeffreys => {}
        PriorKind::LogUniform => {
            if r_min <= 0.0 {
                return Err(format!(
                    "bayesian: LogUniform prior requires r_min > 0, got r_min = {r_min}"
                ));
            }
        }
        PriorKind::Gaussian { mean, sigma } => {
            if !(mean.is_finite() && sigma > 0.0 && sigma.is_finite()) {
                return Err(format!(
                    "bayesian: Gaussian prior requires finite mean and sigma > 0, got ({mean}, {sigma})"
                ));
            }
        }
    }
    Ok(())
}

/// Active free non-POI parameter indices of `model` (excluding constants and primary POI).
fn free_nuisance_indices(model: &Model, poi_idx: usize) -> Vec<usize> {
    (0..model.names.len())
        .filter(|&k| k != poi_idx && !model.constant.contains(&k))
        .collect()
}

/// Compute the 1D expected Fisher information $I(\mu)$ of `model` for the primary POI at
/// value `mu` (evaluated at nominal nuisances, with Schur complement profiling over free nuisances).
///
/// For a 1-bin counting experiment $\nu(\mu) = s\mu + b$ with no nuisances, this evaluates to
/// $I(\mu) = s^2 / (s\mu + b)$, yielding the exact Demortier–Jain–Prosper Jeffreys prior
/// $\pi_J(\mu) \propto 1 / \sqrt{s\mu + b}$ (reducing to Combine's `1/sqrt(r)` when $b = 0$).
/// When free nuisances are present, this is the **nominal-nuisance Schur-complement Fisher prior**
/// (holding nuisances fixed at nominal rather than computing multivariate $\sqrt{\det F}$ or a
/// Bernardo reference prior — `TOY-16`). Under smooth 1D reparameterizations $\mu = \phi(g)$,
/// $I_g(g) = (\phi'(g))^2 I_\mu(\phi(g))$ preserves 1D reparameterization invariance.
pub fn jeffreys_fisher_info(model: &Model, mu: f64) -> f64 {
    let poi_idx = model.primary_poi();
    let free_nuis = free_nuisance_indices(model, poi_idx);
    let mut base = model.nominal(mu);
    base[poi_idx] = mu;

    let jac_sparse = model.sparse_yield_jacobian(&base);
    let nu0 = &jac_sparse.nu_b;
    let t0 = &jac_sparse.t_b;
    let n_bins = model.bins.len();
    let d = 1 + free_nuis.len();

    // Build exact analytic Jacobian columns d(nu_b)/d(phi_j) for phi = [poi, free_nuis...]
    // directly from `Model::sparse_yield_jacobian` (`PROP-03`).
    let mut param_to_col: Vec<Option<usize>> = vec![None; model.names.len()];
    param_to_col[poi_idx] = Some(0);
    for (local_j, &idx) in free_nuis.iter().enumerate() {
        param_to_col[idx] = Some(local_j + 1);
    }
    let mut jac: Vec<Vec<f64>> = vec![vec![0.0; n_bins]; d];
    for i in 0..model.cells.len() {
        let b = model.cell_bin[i];
        if model.channel_mask[b] {
            continue;
        }
        let shape_i = jac_sparse.shape[i];
        let nu_c_i = jac_sparse.nu_c[i];
        for &(k, dn) in &jac_sparse.cell_dnuc[i] {
            if let Some(col) = param_to_col[k] {
                jac[col][b] += dn * shape_i;
            }
        }
        for &(k, ds) in &jac_sparse.cell_dshape[i] {
            if let Some(col) = param_to_col[k] {
                jac[col][b] += nu_c_i * ds;
            }
        }
    }

    // Fisher matrix F = J^T W J + F_constraints, with W_b = 1 / (nu_b + T_b^2).
    let mut fisher: DMatrix<f64> = DMatrix::zeros(d, d);
    for b in 0..n_bins {
        if model.channel_mask[b] {
            continue;
        }
        let var_b = nu0[b] + if model.bb[b] { t0[b] * t0[b] } else { 0.0 };
        if !(var_b > 1e-18 && var_b.is_finite()) {
            continue;
        }
        let w = 1.0 / var_b;
        for i in 0..d {
            let ji = jac[i][b];
            if ji == 0.0 {
                continue;
            }
            for j in i..d {
                let val = w * ji * jac[j][b];
                fisher[(i, j)] += val;
                if j != i {
                    fisher[(j, i)] += val;
                }
            }
        }
    }

    if d == 1 {
        return fisher[(0, 0)].max(1e-30);
    }

    // Add auxiliary constraint expected Fisher information on nuisances (i >= 1).
    for (local_j, &idx) in free_nuis.iter().enumerate() {
        let j = local_j + 1;
        if model.is_constraint_ignored(idx) {
            continue;
        }
        if let Some(c) = model.constraints.iter().find(|c| c.index == idx) {
            let s = 0.5 * (c.sigma_down + c.sigma_up);
            if s > 0.0 && s.is_finite() {
                fisher[(j, j)] += 1.0 / (s * s);
            }
        } else if model.poisson.contains(&idx) {
            let v = base[idx].max(1e-9);
            fisher[(j, j)] += 1.0 / v;
        }
    }

    // Schur complement: I_eff = F_00 - F_01 * (F_11)^-1 * F_10.
    let m = d - 1;
    let mut f11 = DMatrix::from_fn(m, m, |r, c| fisher[(r + 1, c + 1)]);
    for i in 0..m {
        f11[(i, i)] += 1e-12;
    }
    let f10 = nalgebra::DVector::from_fn(m, |r, _| fisher[(r + 1, 0)]);
    let info = match f11.lu().solve(&f10) {
        Some(sol) => (fisher[(0, 0)] - f10.dot(&sol)).max(1e-30),
        None => fisher[(0, 0)].max(1e-30),
    };
    if info.is_finite() {
        info
    } else {
        1e-30
    }
}

/// Evaluate unnormalized log-prior $\ln \pi(\mu)$ and exact/numeric derivative
/// $\frac{\mathrm{d}}{\mathrm{d}\mu}\ln\pi(\mu)$ on $[r_{\min}, r_{\max}]$.
struct PoiPriorEval {
    prior: PriorKind,
    r_min: f64,
    r_max: f64,
    /// Pre-tabulated `(x, log_pi, dlog_pi)` spline table for fast HMC evaluation of `Jeffreys`.
    jeffreys_x: Vec<f64>,
    jeffreys_y: Vec<f64>,
    jeffreys_dy: Vec<f64>,
}

impl PoiPriorEval {
    fn new(model: &Model, prior: PriorKind, r_min: f64, r_max: f64) -> Self {
        let mut jeffreys_x = Vec::new();
        let mut jeffreys_y = Vec::new();
        let mut jeffreys_dy = Vec::new();

        if matches!(prior, PriorKind::Jeffreys) {
            // Cluster nodes smoothly near r_min (for near-zero background 1/sqrt(r) behavior)
            // while covering the entire [r_min, r_max] span.
            let n_nodes = 256usize;
            let span = r_max - r_min;
            let eps = (span * 1e-9).max(1e-12);
            jeffreys_x.reserve(n_nodes);
            for i in 0..n_nodes {
                let u = i as f64 / (n_nodes - 1) as f64;
                // Quadratic clustering near r_min keeps resolution dense at small r while smooth everywhere.
                let x = r_min + eps + (span - 2.0 * eps) * (0.25 * u + 0.75 * u * u);
                jeffreys_x.push(x);
            }
            jeffreys_y = jeffreys_x
                .iter()
                .map(|&x| 0.5 * jeffreys_fisher_info(model, x).ln())
                .collect();
            // Tabulated spline node slopes are intentionally computed by non-uniform finite
            // differences of the exact log-Fisher curve (analytic differentiation of the
            // Schur-complement Fisher information would require third-order model derivatives).
            jeffreys_dy = vec![0.0; n_nodes];
            for i in 0..n_nodes {
                let d = if i == 0 {
                    (jeffreys_y[1] - jeffreys_y[0]) / (jeffreys_x[1] - jeffreys_x[0])
                } else if i + 1 == n_nodes {
                    (jeffreys_y[i] - jeffreys_y[i - 1]) / (jeffreys_x[i] - jeffreys_x[i - 1])
                } else {
                    // Weighted centered derivative for non-uniform spacing
                    let h0 = jeffreys_x[i] - jeffreys_x[i - 1];
                    let h1 = jeffreys_x[i + 1] - jeffreys_x[i];
                    let s0 = (jeffreys_y[i] - jeffreys_y[i - 1]) / h0;
                    let s1 = (jeffreys_y[i + 1] - jeffreys_y[i]) / h1;
                    (h1 * s0 + h0 * s1) / (h0 + h1)
                };
                jeffreys_dy[i] = d;
            }
        }

        Self {
            prior,
            r_min,
            r_max,
            jeffreys_x,
            jeffreys_y,
            jeffreys_dy,
        }
    }

    /// Evaluate unnormalized log prior $\ln \pi(\mu)$ directly (using exact Fisher evaluation for `Jeffreys`).
    fn log_prior_exact(&self, model: &Model, mu: f64) -> f64 {
        if !mu.is_finite() || mu < self.r_min || mu > self.r_max {
            return f64::NEG_INFINITY;
        }
        match self.prior {
            PriorKind::Flat => 0.0,
            PriorKind::Jeffreys => {
                let safe_mu = mu.max(self.r_min + 1e-12 * (self.r_max - self.r_min).max(1.0));
                0.5 * jeffreys_fisher_info(model, safe_mu).ln()
            }
            PriorKind::LogUniform => {
                if mu <= 0.0 {
                    f64::NEG_INFINITY
                } else {
                    -mu.ln()
                }
            }
            PriorKind::Gaussian { mean, sigma } => {
                let d = (mu - mean) / sigma;
                -0.5 * d * d
            }
        }
    }

    /// Fast `(log_pi, d_log_pi_d_mu)` evaluator for MCMC / HMC leapfrog trajectories.
    fn log_prior_and_grad(&self, mu: f64) -> (f64, f64) {
        if !mu.is_finite() || mu < self.r_min || mu > self.r_max {
            return (f64::NEG_INFINITY, 0.0);
        }
        match self.prior {
            PriorKind::Flat => (0.0, 0.0),
            PriorKind::LogUniform => {
                if mu <= 0.0 {
                    (f64::NEG_INFINITY, 0.0)
                } else {
                    (-mu.ln(), -1.0 / mu)
                }
            }
            PriorKind::Gaussian { mean, sigma } => {
                let d = (mu - mean) / sigma;
                (-0.5 * d * d, -(mu - mean) / (sigma * sigma))
            }
            PriorKind::Jeffreys => {
                let xs = &self.jeffreys_x;
                if xs.len() < 2 {
                    return (0.0, 0.0);
                }
                let x = mu.clamp(xs[0], xs[xs.len() - 1]);
                let idx = match xs.binary_search_by(|v| v.total_cmp(&x)) {
                    Ok(i) => i.min(xs.len() - 2),
                    Err(ins) => ins.saturating_sub(1).min(xs.len() - 2),
                };
                let x0 = xs[idx];
                let x1 = xs[idx + 1];
                let h = x1 - x0;
                let t = ((x - x0) / h).clamp(0.0, 1.0);
                let t2 = t * t;
                let t3 = t2 * t;
                let y0 = self.jeffreys_y[idx];
                let y1 = self.jeffreys_y[idx + 1];
                let m0 = self.jeffreys_dy[idx] * h;
                let m1 = self.jeffreys_dy[idx + 1] * h;
                // Cubic Hermite interpolation & exact derivative
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                let val = h00 * y0 + h10 * m0 + h01 * y1 + h11 * m1;

                let dh00 = 6.0 * t2 - 6.0 * t;
                let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
                let dh01 = -6.0 * t2 + 6.0 * t;
                let dh11 = 3.0 * t2 - 2.0 * t;
                let deriv = (dh00 * y0 + dh10 * m0 + dh01 * y1 + dh11 * m1) / h;
                (val, deriv)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Adaptive 15-point Gauss–Kronrod (G7–K15) quadrature in log-space
// ---------------------------------------------------------------------------

/// Non-negative abscissae of the 15-point Gauss–Kronrod rule (QUADPACK `dqk15`).
#[allow(clippy::excessive_precision)]
const GK15_X: [f64; 8] = [
    0.0,
    0.207_784_955_007_898_47,
    0.405_845_151_377_397_17,
    0.586_087_235_467_691_13,
    0.741_531_185_599_394_44,
    0.864_864_423_359_769_07,
    0.949_107_912_342_758_52,
    0.991_455_371_120_812_64,
];

/// Kronrod weights for `GK15_X` (`wk[0] + 2 * sum(wk[1..8]) == 2.0`).
#[allow(clippy::excessive_precision)]
const GK15_WK: [f64; 8] = [
    0.209_482_141_084_727_83,
    0.204_432_940_075_298_89,
    0.190_350_578_064_785_41,
    0.169_004_726_639_267_90,
    0.140_653_259_715_525_92,
    0.104_790_010_322_250_18,
    0.063_092_092_629_978_55,
    0.022_935_322_010_529_225,
];

/// Embedded 7-point Gauss weights at indices `0, 2, 4, 6` of `GK15_X`.
#[allow(clippy::excessive_precision)]
const GK15_WG: [(usize, f64); 4] = [
    (0, 0.417_959_183_673_469_4),
    (2, 0.381_830_050_505_118_94),
    (4, 0.279_705_391_489_276_67),
    (6, 0.129_484_966_168_869_7),
];

/// Numerically stable `log(exp(a) + exp(b))`.
#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// Numerically stable `log(sum_i exp(xs[i]))`.
fn log_sum_exp(xs: &[f64]) -> f64 {
    let max_v = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max_v).exp()).sum();
    if sum > 0.0 {
        max_v + sum.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Single panel G7–K15 evaluation of $\int_a^b e^{g(t)}\,\mathrm{d}t$, returning
/// `(log_kronrod, log_err_est)` where `log_err_est = ln|K15 - G7|`.
fn gk15_panel_log(a: f64, b: f64, log_f: &dyn Fn(f64) -> f64) -> (f64, f64) {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    if half <= 0.0 {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }

    let mut vals_pos = [f64::NEG_INFINITY; 8];
    let mut vals_neg = [f64::NEG_INFINITY; 8];
    let mut max_log = f64::NEG_INFINITY;

    let f0 = log_f(mid);
    vals_pos[0] = f0;
    if f0 > max_log {
        max_log = f0;
    }
    for k in 1..8 {
        let dx = half * GK15_X[k];
        let fp = log_f(mid + dx);
        let fn_ = log_f(mid - dx);
        vals_pos[k] = fp;
        vals_neg[k] = fn_;
        if fp > max_log {
            max_log = fp;
        }
        if fn_ > max_log {
            max_log = fn_;
        }
    }
    if !max_log.is_finite() {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }

    let mut k_sum = GK15_WK[0] * (vals_pos[0] - max_log).exp();
    for k in 1..8 {
        let ep = if vals_pos[k].is_finite() {
            (vals_pos[k] - max_log).exp()
        } else {
            0.0
        };
        let en = if vals_neg[k].is_finite() {
            (vals_neg[k] - max_log).exp()
        } else {
            0.0
        };
        k_sum += GK15_WK[k] * (ep + en);
    }
    let mut g_sum = GK15_WG[0].1 * (vals_pos[0] - max_log).exp();
    for &(idx, w) in &GK15_WG[1..] {
        let ep = if vals_pos[idx].is_finite() {
            (vals_pos[idx] - max_log).exp()
        } else {
            0.0
        };
        let en = if vals_neg[idx].is_finite() {
            (vals_neg[idx] - max_log).exp()
        } else {
            0.0
        };
        g_sum += w * (ep + en);
    }

    let log_h = half.ln();
    let log_k = if k_sum > 0.0 {
        max_log + log_h + k_sum.ln()
    } else {
        f64::NEG_INFINITY
    };
    let diff = (k_sum - g_sum).abs();
    let log_err = if diff > 0.0 {
        max_log + log_h + diff.ln()
    } else {
        f64::NEG_INFINITY
    };
    (log_k, log_err)
}

#[derive(Debug, Clone, Copy)]
struct QuadInterval {
    a: f64,
    b: f64,
    log_val: f64,
    log_err: f64,
}

impl PartialEq for QuadInterval {
    fn eq(&self, other: &Self) -> bool {
        self.log_err.to_bits() == other.log_err.to_bits()
    }
}
impl Eq for QuadInterval {}

impl PartialOrd for QuadInterval {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QuadInterval {
    fn cmp(&self, other: &Self) -> Ordering {
        self.log_err.total_cmp(&other.log_err)
    }
}

/// Adaptive log-space G7–K15 integration of $\ln \int_a^b e^{g(t)}\,\mathrm{d}t$,
/// accepting optional interior split points `splits` (e.g. posterior mode) so sharp peaks
/// are always resolved.
fn adaptive_gk15_log(
    a: f64,
    b: f64,
    splits: &[f64],
    rel_tol: f64,
    max_panels: usize,
    log_f: &dyn Fn(f64) -> f64,
) -> f64 {
    if !(a.is_finite() && b.is_finite() && b > a) {
        return f64::NEG_INFINITY;
    }
    let mut pts = Vec::with_capacity(splits.len() + 2);
    pts.push(a);
    for &s in splits {
        if s > a + 1e-14 * (b - a) && s < b - 1e-14 * (b - a) {
            pts.push(s);
        }
    }
    pts.push(b);
    pts.sort_by(f64::total_cmp);
    pts.dedup_by(|x, y| (*x - *y).abs() <= 1e-14 * (b - a).max(1.0));

    let mut heap: BinaryHeap<QuadInterval> = BinaryHeap::new();
    for win in pts.windows(2) {
        let (log_val, log_err) = gk15_panel_log(win[0], win[1], log_f);
        heap.push(QuadInterval {
            a: win[0],
            b: win[1],
            log_val,
            log_err,
        });
    }

    let log_tol = rel_tol.max(1e-13).ln();
    while heap.len() < max_panels {
        let total_log_val = heap
            .iter()
            .fold(f64::NEG_INFINITY, |acc, iv| log_add_exp(acc, iv.log_val));
        let total_log_err = heap
            .iter()
            .fold(f64::NEG_INFINITY, |acc, iv| log_add_exp(acc, iv.log_err));

        if !total_log_val.is_finite() || !total_log_err.is_finite() {
            break;
        }
        if total_log_err <= total_log_val + log_tol {
            break;
        }
        let Some(worst) = heap.pop() else {
            break;
        };
        if (worst.b - worst.a) <= 1e-13 * (b - a).max(1.0) {
            heap.push(worst);
            break;
        }
        let mid = 0.5 * (worst.a + worst.b);
        let (lv1, le1) = gk15_panel_log(worst.a, mid, log_f);
        let (lv2, le2) = gk15_panel_log(mid, worst.b, log_f);
        heap.push(QuadInterval {
            a: worst.a,
            b: mid,
            log_val: lv1,
            log_err: le1,
        });
        heap.push(QuadInterval {
            a: mid,
            b: worst.b,
            log_val: lv2,
            log_err: le2,
        });
    }

    heap.iter()
        .fold(f64::NEG_INFINITY, |acc, iv| log_add_exp(acc, iv.log_val))
}

/// 11-point probabilists' Gauss–Hermite nodes for $\int_{-\infty}^\infty e^{-z^2/2} f(z)\,dz \approx \sum_i w_i f(z_i)$.
#[allow(clippy::excessive_precision)]
const GH11_X: [f64; 11] = [
    -5.188_001_224_374_870_5,
    -3.936_166_607_129_977,
    -2.865_123_160_643_645,
    -1.876_035_020_154_846,
    -0.928_868_997_381_064,
    0.0,
    0.928_868_997_381_064,
    1.876_035_020_154_846,
    2.865_123_160_643_645,
    3.936_166_607_129_977,
    5.188_001_224_374_870_5,
];

/// Log-weights $\ln w_i$ of the 11-point probabilists' Gauss–Hermite rule ($\sum_i w_i = \sqrt{2\pi}$).
#[allow(clippy::excessive_precision)]
const GH11_LOG_W: [f64; 11] = [
    -13.104_599_182_847_348,
    -7.620_132_593_086_359,
    -4.083_686_146_378_727,
    -1.797_061_997_111_462_3,
    -0.498_886_537_608_200_7,
    -0.076_914_021_505_668_37,
    -0.498_886_537_608_200_7,
    -1.797_061_997_111_462_3,
    -4.083_686_146_378_727,
    -7.620_132_593_086_359,
    -13.104_599_182_847_348,
];

/// Log normalization constant $\sum_j \ln Z_{\pi,j}$ of the unnormalized nuisance constraint priors
/// embedded in `Model::nll`, unifying `log_evidence` between `BayesianSimple` and `BayesianToyMC`
/// (`TOY-08`).
fn nuisance_prior_log_norm(model: &Model, free_nuis: &[usize]) -> f64 {
    let mut total = 0.0;
    let half_pi_sqrt = (0.5 * std::f64::consts::PI).sqrt();
    for &idx in free_nuis {
        let (lo, hi) = model.bounds[idx];
        if !model.is_constraint_ignored(idx) {
            if let Some(c) = model.constraints.iter().find(|c| c.index == idx) {
                let full_z = half_pi_sqrt * (c.sigma_down + c.sigma_up);
                let g = model.gobs[idx];
                let trunc_mass = if lo.is_finite() || hi.is_finite() {
                    (bifur_gauss_cdf(hi, g, c.sigma_down, c.sigma_up)
                        - bifur_gauss_cdf(lo, g, c.sigma_down, c.sigma_up))
                    .max(1e-300)
                } else {
                    1.0
                };
                if full_z > 0.0 && full_z.is_finite() {
                    total += (full_z * trunc_mass).ln();
                }
                continue;
            }
            if model.poisson.contains(&idx) {
                let shape = model.gobs[idx] + 1.0;
                let mut lz = ln_gamma(shape);
                if lo > 0.0 || hi.is_finite() {
                    let p_lo = if lo <= 0.0 {
                        0.0
                    } else {
                        gamma_lr(shape, lo).clamp(0.0, 1.0)
                    };
                    let p_hi = if hi.is_infinite() {
                        1.0
                    } else if hi <= 0.0 {
                        0.0
                    } else {
                        gamma_lr(shape, hi).clamp(0.0, 1.0)
                    };
                    lz += (p_hi - p_lo).max(1e-300).ln();
                }
                if lz.is_finite() {
                    total += lz;
                }
                continue;
            }
        }
        // Bounded uniform / flat nuisance prior (matches `bayesian_toy_mc` drawing Uniform(lo, hi)).
        if lo.is_finite() && hi.is_finite() && hi > lo {
            total += (hi - lo).ln();
        }
    }
    total
}

/// Check whether nuisance `idx` has a smooth unconstrained-like prior suitable for Gauss–Hermite
/// quadrature (no asymmetric `BifurGauss` kink, no flat uniform box).
fn nuisance_is_smooth_for_gh(model: &Model, idx: usize) -> bool {
    if model.has_uniform_prior(idx) {
        return false;
    }
    if !model.is_constraint_ignored(idx) {
        if let Some(c) = model.constraints.iter().find(|c| c.index == idx) {
            if (c.sigma_down - c.sigma_up).abs() > 1e-12 * c.sigma_down.max(c.sigma_up).max(1.0) {
                return false;
            }
        }
    }
    true
}

/// Determine finite nuisance integration window `(lo, hi, split, extra_split)` anchored on the
/// conditional mode `center` and local curvature width `local_sigma` (`TOY-08`, `TOY-23`).
fn nuisance_quad_bounds_local(
    model: &Model,
    idx: usize,
    center: f64,
    local_sigma: Option<f64>,
) -> (f64, f64, f64, Option<f64>) {
    let (blo, bhi) = model.bounds[idx];
    let center = if center.is_finite() {
        center
    } else {
        model.gobs[idx]
    };

    // Uniform / flat prior on a finite box: integrate the full box directly.
    if model.has_uniform_prior(idx) && blo.is_finite() && bhi.is_finite() && bhi > blo {
        let split = center.clamp(blo, bhi);
        return (blo, bhi, split, None);
    }

    let prior_width = if !model.is_constraint_ignored(idx) {
        if let Some(c) = model.constraints.iter().find(|c| c.index == idx) {
            Some(c.sigma_down.max(c.sigma_up).max(1e-6))
        } else if model.poisson.contains(&idx) {
            Some((model.gobs[idx] + 1.0).sqrt().max(1e-3))
        } else {
            None
        }
    } else {
        None
    };

    // Prefer local profile curvature width so sharply constrained CR nuisances (`c3cr.txt`) and
    // unconstrained `rateParam`s of arbitrary scale (`1000` or `0.001`, `TOY-23`) get exact windows!
    let width = match (
        local_sigma.filter(|s| s.is_finite() && *s > 1e-12),
        prior_width,
    ) {
        (Some(ls), Some(pw)) => ls.min(pw).max(1e-8),
        (Some(ls), None) => ls,
        (None, Some(pw)) => pw,
        (None, None) => center.abs().max(1.0) * 0.5,
    };

    let span = 10.0 * width;
    let lo_eff = if blo.is_finite() {
        blo.max(center - span)
    } else {
        center - span
    };
    let hi_eff = if bhi.is_finite() {
        bhi.min(center + span)
    } else {
        center + span
    };
    let (lo, hi) = if hi_eff > lo_eff {
        (lo_eff, hi_eff)
    } else if blo.is_finite() && bhi.is_finite() && bhi > blo {
        (blo, bhi)
    } else {
        (center - span, center + span)
    };
    let split = center.clamp(lo, hi);

    // For asymmetric BifurGauss constraints, also split at `gobs` where the slope changes.
    let kink = model
        .constraints
        .iter()
        .find(|c| c.index == idx && (c.sigma_down - c.sigma_up).abs() > 1e-12)
        .map(|_| model.gobs[idx])
        .filter(|&g| {
            g > lo + 1e-9 * (hi - lo)
                && g < hi - 1e-9 * (hi - lo)
                && (g - split).abs() > 1e-9 * (hi - lo)
        });

    (lo, hi, split, kink)
}

/// Solve conditional mode $\hat{\hat\nu}(\mu)$ and compute the $d \times d$ conditional Hessian
/// $H_\nu(\mu)$ for `nuis_indices` (`1 <= d <= 3`) at fixed POI value `base_params[poi_idx]`.
fn conditional_mode_and_hessian(
    model: &Model,
    base_params: &[f64],
    nuis_indices: &[usize],
) -> (Vec<f64>, DMatrix<f64>) {
    let d = nuis_indices.len();
    let bounds: Vec<(f64, f64)> = nuis_indices.iter().map(|&i| model.bounds[i]).collect();
    let x0: Vec<f64> = nuis_indices
        .iter()
        .zip(&bounds)
        .map(|(&i, &(lo, hi))| base_params[i].clamp(lo, hi))
        .collect();

    let mut p_buf = base_params.to_vec();
    let mut scratch = model.new_scratch();
    let mut eval_fg = |x: &[f64]| -> (f64, Vec<f64>) {
        for (k, &idx) in nuis_indices.iter().enumerate() {
            p_buf[idx] = x[k];
        }
        let (v, g) = model.nll_and_grad_with_scratch(&p_buf, &mut scratch);
        let gn: Vec<f64> = nuis_indices.iter().map(|&idx| g[idx]).collect();
        if !v.is_finite() || gn.iter().any(|c| !c.is_finite()) {
            (f64::INFINITY, vec![0.0; d])
        } else {
            (v, gn)
        }
    };

    let lbfgs_opts = lbfgs::Options {
        max_iterations: 120,
        max_evaluations: 400,
        gtol: 1e-9,
        ..lbfgs::Options::default()
    };
    let outcome = lbfgs::minimize(&mut eval_fg, &x0, &bounds, &lbfgs_opts);
    let mode = if outcome.f.is_finite() { outcome.x } else { x0 };

    // Straddling central-difference Hessian of the analytic gradient at `mode` (FD, kink-safe
    // across bifurcated constraints).
    let mut h_mat = DMatrix::zeros(d, d);
    let (_, g0) = eval_fg(&mode);
    for j in 0..d {
        let (lo, hi) = bounds[j];
        let step = 1e-5 * mode[j].abs().max(1.0);
        let can_p = mode[j] + step <= hi;
        let can_m = mode[j] - step >= lo;
        let col_diff: Vec<f64> = if can_p && can_m {
            let mut xp = mode.clone();
            let mut xm = mode.clone();
            xp[j] += step;
            xm[j] -= step;
            let (vp, gp) = eval_fg(&xp);
            let (vm, gm) = eval_fg(&xm);
            if vp.is_finite() && vm.is_finite() {
                (0..d).map(|i| (gp[i] - gm[i]) / (2.0 * step)).collect()
            } else {
                vec![0.0; d]
            }
        } else if can_p {
            let mut xp = mode.clone();
            xp[j] += step;
            let (vp, gp) = eval_fg(&xp);
            if vp.is_finite() {
                (0..d).map(|i| (gp[i] - g0[i]) / step).collect()
            } else {
                vec![0.0; d]
            }
        } else if can_m {
            let mut xm = mode.clone();
            xm[j] -= step;
            let (vm, gm) = eval_fg(&xm);
            if vm.is_finite() {
                (0..d).map(|i| (g0[i] - gm[i]) / step).collect()
            } else {
                vec![0.0; d]
            }
        } else {
            vec![0.0; d]
        };
        for i in 0..d {
            h_mat[(i, j)] = col_diff[i];
        }
    }
    // Symmetrize H = 0.5 * (H + H^T)
    let mut h_sym = DMatrix::zeros(d, d);
    for i in 0..d {
        for j in 0..d {
            h_sym[(i, j)] = 0.5 * (h_mat[(i, j)] + h_mat[(j, i)]);
        }
    }
    (mode, h_sym)
}

/// Attempt Laplace-centered Cholesky 11-point Gauss–Hermite marginalization over `nuis_indices`
/// (`1 <= d <= 3`). Returns `Some(log_integral)` when the Hessian is strictly PD, all nuisances are
/// smooth, and all transformed GH11 nodes lie strictly inside the model's parameter bounds (`TOY-08`, `TOY-23`).
fn try_cholesky_gh11_marginalize(
    model: &Model,
    base_params: &[f64],
    nuis_indices: &[usize],
    mode: &[f64],
    h_sym: &DMatrix<f64>,
) -> Option<f64> {
    let d = nuis_indices.len();
    if d == 0 || d > 3 {
        return None;
    }
    if !nuis_indices
        .iter()
        .all(|&idx| nuisance_is_smooth_for_gh(model, idx))
    {
        return None;
    }

    // Require strictly positive-definite conditional Hessian so `cov = H^{-1}` and Cholesky `L` exist.
    let eig = h_sym.clone().symmetric_eigen();
    let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let min_ev = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if !(max_ev > 0.0 && max_ev.is_finite() && min_ev > 1e-10 * max_ev) {
        return None;
    }
    let cov = h_sym.clone().try_inverse()?;
    let chol = cov.cholesky()?;
    let l_mat = chol.l();
    let mut log_det_l = 0.0;
    for i in 0..d {
        let diag = l_mat[(i, i)];
        if !(diag > 0.0 && diag.is_finite()) {
            return None;
        }
        log_det_l += diag.ln();
    }

    // Verify the entire GH11 tensor bounding box stays strictly inside `model.bounds` (with a small
    // safety margin so no truncation discontinuity degrades Gauss–Hermite accuracy).
    let z_max = GH11_X[10].abs();
    for i in 0..d {
        let mut row_l1 = 0.0;
        for j in 0..=i {
            row_l1 += l_mat[(i, j)].abs();
        }
        let reach = z_max * row_l1;
        let (lo, hi) = model.bounds[nuis_indices[i]];
        if mode[i] - reach < lo || mode[i] + reach > hi {
            return None;
        }
    }

    // Evaluate tensor-product GH11 in whitened coordinates:
    //   int exp(-NLL(mu, mode + L z)) |det L| dz
    //   = |det L| * sum_a W_a exp(-NLL(mu, mode + L z_a) + 0.5 * ||z_a||^2).
    let mut p = base_params.to_vec();
    let mut terms = Vec::with_capacity(11usize.pow(d as u32));
    match d {
        1 => {
            let l00 = l_mat[(0, 0)];
            for i in 0..11 {
                let z0 = GH11_X[i];
                p[nuis_indices[0]] = mode[0] + l00 * z0;
                let nll = model.nll(&p);
                if !nll.is_finite() {
                    return None;
                }
                terms.push(-nll + 0.5 * z0 * z0 + GH11_LOG_W[i]);
            }
        }
        2 => {
            let (l00, l10, l11) = (l_mat[(0, 0)], l_mat[(1, 0)], l_mat[(1, 1)]);
            for i in 0..11 {
                let z0 = GH11_X[i];
                p[nuis_indices[0]] = mode[0] + l00 * z0;
                let base1 = mode[1] + l10 * z0;
                let lw0 = GH11_LOG_W[i] + 0.5 * z0 * z0;
                for j in 0..11 {
                    let z1 = GH11_X[j];
                    p[nuis_indices[1]] = base1 + l11 * z1;
                    let nll = model.nll(&p);
                    if !nll.is_finite() {
                        return None;
                    }
                    terms.push(-nll + 0.5 * z1 * z1 + lw0 + GH11_LOG_W[j]);
                }
            }
        }
        3 => {
            let (l00, l10, l11) = (l_mat[(0, 0)], l_mat[(1, 0)], l_mat[(1, 1)]);
            let (l20, l21, l22) = (l_mat[(2, 0)], l_mat[(2, 1)], l_mat[(2, 2)]);
            for i in 0..11 {
                let z0 = GH11_X[i];
                p[nuis_indices[0]] = mode[0] + l00 * z0;
                let base1 = mode[1] + l10 * z0;
                let base2_0 = mode[2] + l20 * z0;
                let lw0 = GH11_LOG_W[i] + 0.5 * z0 * z0;
                for j in 0..11 {
                    let z1 = GH11_X[j];
                    p[nuis_indices[1]] = base1 + l11 * z1;
                    let base2 = base2_0 + l21 * z1;
                    let lw01 = lw0 + GH11_LOG_W[j] + 0.5 * z1 * z1;
                    for k in 0..11 {
                        let z2 = GH11_X[k];
                        p[nuis_indices[2]] = base2 + l22 * z2;
                        let nll = model.nll(&p);
                        if !nll.is_finite() {
                            return None;
                        }
                        terms.push(-nll + 0.5 * z2 * z2 + lw01 + GH11_LOG_W[k]);
                    }
                }
            }
        }
        _ => return None,
    }

    let lv = log_sum_exp(&terms) + log_det_l;
    lv.is_finite().then_some(lv)
}

/// Recursive nested adaptive G7–K15 marginalization of $-\mathrm{NLL}(\mu, \vec\nu)$ over
/// `nuis_indices[dim..]` (`0 <= nuis_indices.len() <= 3`) using conditional-mode-centered windows.
fn marginalize_nuisances_gk15_log(
    model: &Model,
    base_params: &[f64],
    nuis_indices: &[usize],
    nuis_boxes: &[(f64, f64, f64, Option<f64>)],
    dim: usize,
    rel_tol: f64,
    max_panels: usize,
) -> f64 {
    if dim >= nuis_indices.len() {
        let nll = model.nll(base_params);
        return if nll.is_finite() {
            -nll
        } else {
            f64::NEG_INFINITY
        };
    }
    let idx = nuis_indices[dim];
    let (lo, hi, split, kink) = nuis_boxes[dim];
    let total_dim = nuis_indices.len();
    let mut splits = Vec::with_capacity(2);
    splits.push(split);
    if let Some(k) = kink {
        splits.push(k);
    }
    let inner_tol = match total_dim {
        1 => rel_tol.max(1e-7),
        2 => rel_tol.max(1e-5),
        _ => rel_tol.max(1e-4),
    };
    let inner_panels = match total_dim {
        1 => max_panels.min(24),
        2 => 6,
        _ => 4,
    };
    adaptive_gk15_log(lo, hi, &splits, inner_tol, inner_panels, &|val| {
        let mut p = base_params.to_vec();
        p[idx] = val;
        marginalize_nuisances_gk15_log(
            model,
            &p,
            nuis_indices,
            nuis_boxes,
            dim + 1,
            rel_tol,
            max_panels,
        )
    })
}

/// Marginalize $-\mathrm{NLL}(\mu, \vec\nu)$ over `nuis_indices` (`0 <= d <= 3`) at fixed POI
/// value `base_params[poi_idx]`, using conditional-mode Laplace-centered Cholesky 11-point
/// Gauss–Hermite when interior & smooth (achieving $\sim 10^{-10}$ accuracy even on strongly
/// CR-constrained 3D models and arbitrary-scale unconstrained `rateParam`s — `TOY-08`, `TOY-23`),
/// and seamlessly falling back to local-curvature-windowed adaptive G7–K15 when near box bounds
/// or asymmetric constraint kinks.
fn marginalize_nuisances_at_mu(
    model: &Model,
    base_params: &[f64],
    nuis_indices: &[usize],
    mle_nuis_sigmas: &[Option<f64>],
    rel_tol: f64,
    max_panels: usize,
) -> f64 {
    if nuis_indices.is_empty() {
        let nll = model.nll(base_params);
        return if nll.is_finite() {
            -nll
        } else {
            f64::NEG_INFINITY
        };
    }
    let (mode, h_sym) = conditional_mode_and_hessian(model, base_params, nuis_indices);
    if let Some(lv) = try_cholesky_gh11_marginalize(model, base_params, nuis_indices, &mode, &h_sym)
    {
        return lv;
    }

    // Fallback: adaptive G7-K15 anchored at conditional mode with local profile curvature width.
    let cov_opt = h_sym.clone().try_inverse();
    let nuis_boxes: Vec<(f64, f64, f64, Option<f64>)> = nuis_indices
        .iter()
        .enumerate()
        .map(|(k, &idx)| {
            let local_sigma = cov_opt
                .as_ref()
                .map(|c| c[(k, k)])
                .filter(|v| v.is_finite() && *v > 1e-24)
                .map(f64::sqrt)
                .or_else(|| {
                    let h_kk = h_sym[(k, k)];
                    (h_kk.is_finite() && h_kk > 1e-12).then(|| 1.0 / h_kk.sqrt())
                })
                .or_else(|| mle_nuis_sigmas.get(k).copied().flatten());
            nuisance_quad_bounds_local(model, idx, mode[k], local_sigma)
        })
        .collect();

    let mut anchored = base_params.to_vec();
    for (k, &idx) in nuis_indices.iter().enumerate() {
        anchored[idx] = mode[k];
    }
    marginalize_nuisances_gk15_log(
        model,
        &anchored,
        nuis_indices,
        &nuis_boxes,
        0,
        rel_tol,
        max_panels,
    )
}

/// Smooth 1D cubic-Hermite interpolant of a tabulated log-posterior curve `(xs, ys)`.
struct LogPostSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    dys: Vec<f64>,
}

impl LogPostSpline {
    fn new(xs: &[f64], ys: &[f64]) -> Self {
        let n = xs.len();
        let mut dys = vec![0.0; n];
        if n >= 2 {
            for i in 0..n {
                if !ys[i].is_finite() {
                    continue;
                }
                let slope = if i == 0 {
                    if ys[1].is_finite() {
                        (ys[1] - ys[0]) / (xs[1] - xs[0])
                    } else {
                        0.0
                    }
                } else if i + 1 == n {
                    if ys[i - 1].is_finite() {
                        (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1])
                    } else {
                        0.0
                    }
                } else if ys[i - 1].is_finite() && ys[i + 1].is_finite() {
                    let h0 = xs[i] - xs[i - 1];
                    let h1 = xs[i + 1] - xs[i];
                    let s0 = (ys[i] - ys[i - 1]) / h0;
                    let s1 = (ys[i + 1] - ys[i]) / h1;
                    (h1 * s0 + h0 * s1) / (h0 + h1)
                } else if ys[i - 1].is_finite() {
                    (ys[i] - ys[i - 1]) / (xs[i] - xs[i - 1])
                } else if ys[i + 1].is_finite() {
                    (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i])
                } else {
                    0.0
                };
                dys[i] = slope;
            }
        }
        Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            dys,
        }
    }

    fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if n < 2 || x < self.xs[0] || x > self.xs[n - 1] {
            return f64::NEG_INFINITY;
        }
        let idx = match self.xs.binary_search_by(|v| v.total_cmp(&x)) {
            Ok(i) => return self.ys[i],
            Err(ins) => ins.saturating_sub(1).min(n - 2),
        };
        let y0 = self.ys[idx];
        let y1 = self.ys[idx + 1];
        if !y0.is_finite() || !y1.is_finite() {
            return f64::NEG_INFINITY;
        }
        let x0 = self.xs[idx];
        let x1 = self.xs[idx + 1];
        let h = x1 - x0;
        let t = ((x - x0) / h).clamp(0.0, 1.0);
        let t2 = t * t;
        let t3 = t2 * t;
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * y0 + h10 * (self.dys[idx] * h) + h01 * y1 + h11 * (self.dys[idx + 1] * h)
    }
}

// ---------------------------------------------------------------------------
// Posterior grid, CDF, moments, and credible intervals (UpperLimit / Central / HPD)
// ---------------------------------------------------------------------------

/// Build a sorted, deduplicated peak-refined grid spanning `[r_min, r_max]`.
fn build_posterior_grid(
    r_min: f64,
    r_max: f64,
    peak: f64,
    sigma: f64,
    n_grid: usize,
    cluster_left: bool,
) -> Vec<f64> {
    let target = n_grid.max(60);
    let mut pts = Vec::with_capacity(target + 32);

    // Base uniform skeleton covering the entire [r_min, r_max] box.
    let n_base = target / 2;
    for i in 0..=n_base {
        let u = i as f64 / n_base as f64;
        pts.push(r_min + (r_max - r_min) * u);
    }

    // Peak-focused refinement around [peak - 6*sigma, peak + 6*sigma].
    let sig = if sigma.is_finite() && sigma > 0.0 {
        sigma
    } else {
        (r_max - r_min) * 0.1
    };
    let pk = peak.clamp(r_min, r_max);
    let p_lo = (pk - 6.0 * sig).max(r_min);
    let p_hi = (pk + 6.0 * sig).min(r_max);
    let n_peak = target - n_base;
    if p_hi > p_lo && n_peak > 1 {
        for i in 0..=n_peak {
            let u = i as f64 / n_peak as f64;
            pts.push(p_lo + (p_hi - p_lo) * u);
        }
    }

    // Optional left-endpoint clustering (for Jeffreys/LogUniform steep density near r_min).
    if cluster_left {
        if r_min > 0.0 && r_max > r_min {
            let n_log = 96usize;
            let log_ratio = (r_max / r_min).ln();
            for i in 1..n_log {
                let u = i as f64 / n_log as f64;
                pts.push(r_min * (u * log_ratio).exp());
            }
        } else {
            let span = (p_hi - r_min).max((r_max - r_min) * 0.05);
            for i in 1..=16 {
                let u = i as f64 / 16.0;
                pts.push(r_min + span * u * u * u);
            }
        }
    }

    pts.sort_by(f64::total_cmp);
    let min_sep = 1e-12 * (r_max - r_min).max(1.0);
    pts.dedup_by(|a, b| (*a - *b).abs() <= min_sep);
    if let Some(first) = pts.first_mut() {
        *first = r_min;
    }
    if let Some(last) = pts.last_mut() {
        *last = r_max;
    }
    pts
}

/// Invert a monotone non-decreasing CDF defined on `(xs, cdf)` with linear/quadratic refinement
/// using the exact local trapezoid density `(xs, pdf)`.
fn invert_grid_cdf(xs: &[f64], pdf: &[f64], cdf: &[f64], q: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    if q <= 0.0 {
        return xs[0];
    }
    if q >= 1.0 {
        return xs[xs.len() - 1];
    }
    // Locate first index i with cdf[i] >= q.
    let mut hi = 0usize;
    while hi + 1 < cdf.len() && cdf[hi] < q {
        hi += 1;
    }
    if hi == 0 {
        return xs[0];
    }
    let lo = hi - 1;
    let dc = cdf[hi] - cdf[lo];
    if dc <= 0.0 {
        return 0.5 * (xs[lo] + xs[hi]);
    }
    let x0 = xs[lo];
    let x1 = xs[hi];
    let dx = x1 - x0;
    let rem = (q - cdf[lo]).clamp(0.0, dc);
    // Exact inversion of linear pdf interpolation on [x0, x1] (matches trapezoidal CDF identically!):
    // Integral from 0 to t of (p0 + (p1 - p0) * s / dx) ds = p0*t + 0.5*(p1-p0)/dx * t^2 = rem.
    let p0 = pdf[lo].max(0.0);
    let p1 = pdf[hi].max(0.0);
    let trap_area = 0.5 * (p0 + p1) * dx;
    if trap_area <= 0.0 {
        return x0 + dx * (rem / dc);
    }
    let scaled_rem = rem * (trap_area / dc);
    let a = 0.5 * (p1 - p0) / dx;
    if a.abs() * dx * dx <= 1e-12 * trap_area {
        return (x0 + scaled_rem / p0.max(1e-30)).clamp(x0, x1);
    }
    let disc = (p0 * p0 + 4.0 * a * scaled_rem).max(0.0);
    let t = (-p0 + disc.sqrt()) / (2.0 * a);
    (x0 + t).clamp(x0, x1)
}

/// Exact Highest Posterior Density (shortest credible interval) given any monotone quantile
/// function `quantile(p)` for `p in [0, 1]`.
fn shortest_hpd_from_quantile(cl: f64, quantile: &dyn Fn(f64) -> f64) -> (f64, f64) {
    let max_alpha = (1.0 - cl).max(0.0);
    if max_alpha <= 1e-14 {
        return (quantile(0.0), quantile(1.0));
    }

    let width = |alpha: f64| -> f64 {
        let a = alpha.clamp(0.0, max_alpha);
        quantile((a + cl).min(1.0)) - quantile(a)
    };

    // Coarse grid search across [0, 1 - cl] to handle skewed/boundary modes cleanly.
    let n_scan = 200usize;
    let mut best_k = 0usize;
    let mut best_w = f64::INFINITY;
    for k in 0..=n_scan {
        let alpha = max_alpha * (k as f64 / n_scan as f64);
        let w = width(alpha);
        if w < best_w {
            best_w = w;
            best_k = k;
        }
    }

    let bracket_lo = if best_k == 0 {
        0.0
    } else {
        max_alpha * ((best_k - 1) as f64 / n_scan as f64)
    };
    let bracket_hi = if best_k == n_scan {
        max_alpha
    } else {
        max_alpha * ((best_k + 1) as f64 / n_scan as f64)
    };

    // Golden-section minimization inside [bracket_lo, bracket_hi].
    let inv_phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = bracket_lo;
    let mut b = bracket_hi;
    let mut c = b - inv_phi * (b - a);
    let mut d = a + inv_phi * (b - a);
    let mut fc = width(c);
    let mut fd = width(d);
    for _ in 0..64 {
        if (b - a) <= 1e-13 * max_alpha.max(1.0) {
            break;
        }
        if fc <= fd {
            b = d;
            d = c;
            fd = fc;
            c = b - inv_phi * (b - a);
            fc = width(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + inv_phi * (b - a);
            fd = width(d);
        }
    }

    // Compare interior optimum with exact boundary endpoints 0.0 and max_alpha.
    let mut best_alpha = 0.5 * (a + b);
    let mut min_w = width(best_alpha);
    for &cand in &[0.0, max_alpha] {
        let w = width(cand);
        if w < min_w {
            min_w = w;
            best_alpha = cand;
        }
    }

    (quantile(best_alpha), quantile((best_alpha + cl).min(1.0)))
}

/// Compute credible interval `(lower, upper)` from a quantile function according to `kind`.
fn interval_from_quantile(
    kind: IntervalKind,
    cl: f64,
    r_min: f64,
    quantile: &dyn Fn(f64) -> f64,
) -> (f64, f64) {
    match kind {
        IntervalKind::UpperLimit => (r_min, quantile(cl)),
        IntervalKind::Central => {
            let tail = 0.5 * (1.0 - cl);
            (quantile(tail), quantile(1.0 - tail))
        }
        IntervalKind::ShortestHpd => shortest_hpd_from_quantile(cl, quantile),
    }
}

struct TabulatedSummary {
    lower: f64,
    upper: f64,
    mean: f64,
    median: f64,
    mode: f64,
    std: f64,
    log_evidence: f64,
    pdf: Vec<f64>,
    cdf: Vec<f64>,
}

/// Summarize a tabulated marginalized log-likelihood `(r_grid, log_lik)` paired with exact prior
/// `prior_eval` via cubic-Hermite spline interpolation of `log_lik` + 15-point Gauss–Kronrod
/// quadrature per cell (integrating in `u = ln r` for `LogUniform` so `(1/r) dr = du` eliminates
/// all left-endpoint `1/r` grid bias, `EXT-43.13`).
fn summarize_spline_posterior(
    model: &Model,
    r_grid: &[f64],
    log_lik: &[f64],
    prior_kind: PriorKind,
    prior_eval: &PoiPriorEval,
    cl: f64,
    interval_kind: IntervalKind,
) -> Result<TabulatedSummary, String> {
    if r_grid.len() < 2 || r_grid.len() != log_lik.len() {
        return Err("bayesian: invalid posterior grid".into());
    }
    let has_finite = log_lik
        .iter()
        .zip(r_grid)
        .any(|(&ll, &r)| ll.is_finite() && prior_eval.log_prior_exact(model, r).is_finite());
    if !has_finite {
        return Err("bayesian: posterior is zero everywhere on [r_min, r_max]".into());
    }

    let spline = LogPostSpline::new(r_grid, log_lik);
    let eval_log_post = |mu: f64| -> f64 {
        let lp = prior_eval.log_prior_exact(model, mu);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        let ll = spline.eval(mu);
        if ll.is_finite() {
            lp + ll
        } else {
            f64::NEG_INFINITY
        }
    };
    let use_log_u = prior_kind == PriorKind::LogUniform && r_grid[0] > 0.0;
    let eval_seg_log_area = |a: f64, b: f64| -> f64 {
        if use_log_u {
            let (lv, _) = gk15_panel_log(a.ln(), b.ln(), &|u| spline.eval(u.exp()));
            lv
        } else {
            let (lv, _) = gk15_panel_log(a, b, &eval_log_post);
            lv
        }
    };

    let n = r_grid.len();
    let n_seg = n - 1;
    let seg_log_areas: Vec<f64> = (0..n_seg)
        .map(|i| eval_seg_log_area(r_grid[i], r_grid[i + 1]))
        .collect();
    let log_evidence = log_sum_exp(&seg_log_areas);
    if !log_evidence.is_finite() {
        return Err("bayesian: integrated posterior normalization is zero or non-finite".into());
    }

    let pdf: Vec<f64> = r_grid
        .iter()
        .zip(log_lik)
        .map(|(&r, &ll)| {
            let lp = prior_eval.log_prior_exact(model, r);
            if lp.is_finite() && ll.is_finite() {
                (lp + ll - log_evidence).exp()
            } else {
                0.0
            }
        })
        .collect();

    let mut cdf = vec![0.0; n];
    let mut acc = 0.0;
    for i in 0..n_seg {
        let seg_prob = if seg_log_areas[i].is_finite() {
            (seg_log_areas[i] - log_evidence).exp()
        } else {
            0.0
        };
        acc += seg_prob;
        cdf[i + 1] = acc;
    }
    let total_prob = cdf[n_seg];
    if !(total_prob > 0.0 && total_prob.is_finite()) {
        return Err("bayesian: integrated posterior normalization is zero or non-finite".into());
    }
    for c in &mut cdf {
        *c = (*c / total_prob).clamp(0.0, 1.0);
    }
    cdf[0] = 0.0;
    cdf[n_seg] = 1.0;

    // Exact quantile inversion inside the bracketed cell using the same GK15 quadrature.
    let q_fn = |q: f64| -> f64 {
        if q <= 0.0 {
            return r_grid[0];
        }
        if q >= 1.0 {
            return r_grid[n_seg];
        }
        let mut hi = 0usize;
        while hi < n_seg && cdf[hi] < q {
            hi += 1;
        }
        if hi == 0 {
            return r_grid[0];
        }
        let lo = hi - 1;
        let x0 = r_grid[lo];
        let x1 = r_grid[hi];
        let c0 = cdf[lo];
        let c1 = cdf[hi];
        if (c1 - c0) <= 1e-15 || (x1 - x0) <= 1e-14 {
            return 0.5 * (x0 + x1);
        }
        let target_in_seg = (q - c0) * total_prob;
        let solved = brentq(
            &mut |x| {
                if x <= x0 {
                    return -target_in_seg;
                }
                let log_part = eval_seg_log_area(x0, x);
                let part = if log_part.is_finite() {
                    (log_part - log_evidence).exp()
                } else {
                    0.0
                };
                part - target_in_seg
            },
            x0,
            x1,
            1e-9,
            1e-9,
            50,
        );
        match solved {
            Ok(val) => val.clamp(x0, x1),
            Err(_) => invert_grid_cdf(r_grid, &pdf, &cdf, q),
        }
    };

    // Moments via 15-point GK15 per cell (in u = ln r for LogUniform).
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for i in 0..n_seg {
        if use_log_u {
            let ua = r_grid[i].ln();
            let ub = r_grid[i + 1].ln();
            let mid = 0.5 * (ua + ub);
            let half = 0.5 * (ub - ua);
            let eval_u = |u: f64| -> (f64, f64) {
                let r = u.exp();
                let ll = spline.eval(r);
                let w = if ll.is_finite() {
                    (ll - log_evidence).exp()
                } else {
                    0.0
                };
                (r * w, r * r * w)
            };
            let (s1, s2) = eval_u(mid);
            let mut c1 = GK15_WK[0] * s1;
            let mut c2 = GK15_WK[0] * s2;
            for k in 1..8 {
                let du = half * GK15_X[k];
                let (a1, a2) = eval_u(mid + du);
                let (b1, b2) = eval_u(mid - du);
                c1 += GK15_WK[k] * (a1 + b1);
                c2 += GK15_WK[k] * (a2 + b2);
            }
            m1 += half * c1;
            m2 += half * c2;
        } else {
            let a = r_grid[i];
            let b = r_grid[i + 1];
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let eval_r = |r: f64| -> (f64, f64) {
                let lp = eval_log_post(r);
                let p = if lp.is_finite() {
                    (lp - log_evidence).exp()
                } else {
                    0.0
                };
                (r * p, r * r * p)
            };
            let (s1, s2) = eval_r(mid);
            let mut c1 = GK15_WK[0] * s1;
            let mut c2 = GK15_WK[0] * s2;
            for k in 1..8 {
                let dx = half * GK15_X[k];
                let (a1, a2) = eval_r(mid + dx);
                let (b1, b2) = eval_r(mid - dx);
                c1 += GK15_WK[k] * (a1 + b1);
                c2 += GK15_WK[k] * (a2 + b2);
            }
            m1 += half * c1;
            m2 += half * c2;
        }
    }
    let mean = m1 / total_prob;
    let second = m2 / total_prob;
    let std = (second - mean * mean).max(0.0).sqrt();

    let mut mode_idx = 0usize;
    for i in 1..n {
        if pdf[i] > pdf[mode_idx] {
            mode_idx = i;
        }
    }
    let mode = r_grid[mode_idx];
    let median = q_fn(0.5);
    let (lower, upper) = interval_from_quantile(interval_kind, cl, r_grid[0], &q_fn);

    Ok(TabulatedSummary {
        lower,
        upper,
        mean,
        median,
        mode,
        std,
        log_evidence,
        pdf,
        cdf,
    })
}

// ---------------------------------------------------------------------------
// 1. bayesian_simple (exact adaptive Gauss–Kronrod quadrature, 0–3 nuisances)
// ---------------------------------------------------------------------------

/// Exact adaptive Gauss–Kronrod quadrature Bayesian inference for 0–3 free nuisance parameters
/// (`G4.01`, CMS Combine `-M BayesianSimple` parity + Jeffreys prior & exact HPD support).
pub fn bayesian_simple(
    model: &Model,
    opts: &BayesianOptions,
    log: &dyn Fn(&str),
) -> Result<BayesianResult, String> {
    validate_prior_and_bounds(opts.cl, opts.r_min, opts.r_max, opts.prior)?;
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(format!(
            "bayesian_simple: tolerance must be finite and > 0, got {}",
            opts.tolerance
        ));
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let free_nuis = free_nuisance_indices(model, poi_idx);
    if free_nuis.len() > opts.max_nuis_dim {
        return Err(format!(
            "bayesian_simple: model has {} free nuisances (max_nuis_dim = {}); use bayesian_toy_mc or markov_chain_mc for higher dimensions",
            free_nuis.len(),
            opts.max_nuis_dim
        ));
    }

    // Locate MLE within [r_min, r_max] to anchor quadrature splits and nuisance integration windows.
    let mut bounded = model.clone();
    bounded.bounds[poi_idx] = (opts.r_min, opts.r_max);
    bounded.initial[poi_idx] = bounded.initial[poi_idx].clamp(opts.r_min, opts.r_max);
    let mle = fit(&bounded, &[], None, &crate::quiet);
    let (mle_point, peak_r, peak_sigma, mle_nuis_sigmas) = match mle {
        Ok(res) if res.nll.is_finite() => {
            let pr = res.point[poi_idx].clamp(opts.r_min, opts.r_max);
            let ps = res
                .names
                .iter()
                .position(|n| n == &poi_name)
                .map(|i| res.errors[i])
                .filter(|s| s.is_finite() && *s > 1e-6)
                .unwrap_or((opts.r_max - opts.r_min) * 0.1);
            let ns: Vec<Option<f64>> = free_nuis
                .iter()
                .map(|&idx| {
                    let pname = &model.names[idx];
                    res.names
                        .iter()
                        .position(|n| n == pname)
                        .map(|i| res.errors[i])
                        .filter(|s| s.is_finite() && *s > 1e-12)
                })
                .collect();
            (res.point, pr, ps, ns)
        }
        _ => {
            let mut p = bounded.initial.clone();
            let mid = 0.5 * (opts.r_min + opts.r_max);
            p[poi_idx] = mid;
            (
                p,
                mid,
                (opts.r_max - opts.r_min) * 0.15,
                vec![None; free_nuis.len()],
            )
        }
    };

    // Subtract nuisance constraint prior normalizers so `log_evidence` matches `BayesianToyMC`'s
    // normalized-prior convention identically (`TOY-08`).
    let nuis_log_norm = nuisance_prior_log_norm(model, &free_nuis);

    let prior_eval = PoiPriorEval::new(model, opts.prior, opts.r_min, opts.r_max);
    let log_lik_fn = |mu: f64| -> f64 {
        let mut p = mle_point.clone();
        p[poi_idx] = mu;
        let raw = marginalize_nuisances_at_mu(
            model,
            &p,
            &free_nuis,
            &mle_nuis_sigmas,
            opts.tolerance,
            48,
        );
        if raw.is_finite() {
            raw - nuis_log_norm
        } else {
            f64::NEG_INFINITY
        }
    };
    let log_post_fn = |mu: f64| -> f64 {
        let lp = prior_eval.log_prior_exact(model, mu);
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }
        let log_lik = log_lik_fn(mu);
        if log_lik.is_finite() {
            lp + log_lik
        } else {
            f64::NEG_INFINITY
        }
    };

    let cluster_left = matches!(opts.prior, PriorKind::Jeffreys | PriorKind::LogUniform);
    let r_grid = build_posterior_grid(
        opts.r_min,
        opts.r_max,
        peak_r,
        peak_sigma,
        opts.n_grid,
        cluster_left,
    );

    // Evaluate marginalized log-likelihood across the peak-refined grid in parallel.
    let log_lik_grid: Vec<f64> = r_grid.par_iter().map(|&r| log_lik_fn(r)).collect();
    let log_post_grid: Vec<f64> = r_grid
        .iter()
        .zip(&log_lik_grid)
        .map(|(&r, &ll)| {
            let lp = prior_eval.log_prior_exact(model, r);
            if lp.is_finite() && ll.is_finite() {
                lp + ll
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();

    // For d == 0 evaluate exact G7–K15 directly on log_post_fn; for d >= 1 interpolate the smooth
    // marginalized `log_lik` with a cubic-Hermite spline and add exact analytical `log_prior` so
    // steep `1/r` (LogUniform) or `sqrt(I(r))` (Jeffreys) priors are never blurred by spline knots!
    let spline = if free_nuis.is_empty() {
        None
    } else {
        Some(LogPostSpline::new(&r_grid, &log_lik_grid))
    };
    let fast_log_post = |mu: f64| -> f64 {
        match &spline {
            Some(sp) => {
                let lp = prior_eval.log_prior_exact(model, mu);
                if !lp.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let ll = sp.eval(mu);
                if ll.is_finite() {
                    lp + ll
                } else {
                    f64::NEG_INFINITY
                }
            }
            None => log_post_fn(mu),
        }
    };

    let n_seg = r_grid.len() - 1;
    let seg_tol = opts.tolerance.min(1e-8);
    let seg_max_panels = 32usize;

    let seg_log_areas: Vec<f64> = (0..n_seg)
        .into_par_iter()
        .map(|i| {
            adaptive_gk15_log(
                r_grid[i],
                r_grid[i + 1],
                &[],
                seg_tol,
                seg_max_panels,
                &fast_log_post,
            )
        })
        .collect();

    let log_evidence = log_sum_exp(&seg_log_areas);
    if !log_evidence.is_finite() {
        return Err("bayesian_simple: posterior integral vanished on [r_min, r_max]".into());
    }

    let posterior_density: Vec<f64> = log_post_grid
        .iter()
        .map(|&lp| {
            if lp.is_finite() {
                (lp - log_evidence).exp()
            } else {
                0.0
            }
        })
        .collect();

    let mut posterior_cdf = vec![0.0; r_grid.len()];
    let mut acc = 0.0;
    for i in 0..n_seg {
        let seg_prob = if seg_log_areas[i].is_finite() {
            (seg_log_areas[i] - log_evidence).exp()
        } else {
            0.0
        };
        acc += seg_prob;
        posterior_cdf[i + 1] = acc;
    }
    let total_prob = posterior_cdf[n_seg];
    if total_prob > 0.0 {
        for c in &mut posterior_cdf {
            *c = (*c / total_prob).clamp(0.0, 1.0);
        }
    }
    posterior_cdf[0] = 0.0;
    posterior_cdf[n_seg] = 1.0;

    // Exact quantile inversion with Brent refinement inside the bracketed grid cell using exact G7–K15!
    let exact_quantile = |q: f64| -> f64 {
        if q <= 0.0 {
            return r_grid[0];
        }
        if q >= 1.0 {
            return r_grid[n_seg];
        }
        let mut hi = 0usize;
        while hi < n_seg && posterior_cdf[hi] < q {
            hi += 1;
        }
        if hi == 0 {
            return r_grid[0];
        }
        let lo = hi - 1;
        let x0 = r_grid[lo];
        let x1 = r_grid[hi];
        let c0 = posterior_cdf[lo];
        let c1 = posterior_cdf[hi];
        if (c1 - c0) <= 1e-15 || (x1 - x0) <= 1e-14 {
            return 0.5 * (x0 + x1);
        }
        let target_in_seg = (q - c0) * total_prob;
        let solved = brentq(
            &mut |x| {
                if x <= x0 {
                    return -target_in_seg;
                }
                let log_part = adaptive_gk15_log(x0, x, &[], seg_tol, 12, &fast_log_post);
                let part = if log_part.is_finite() {
                    (log_part - log_evidence).exp()
                } else {
                    0.0
                };
                part - target_in_seg
            },
            x0,
            x1,
            1e-9,
            1e-9,
            50,
        );
        match solved {
            Ok(val) => val.clamp(x0, x1),
            Err(_) => invert_grid_cdf(&r_grid, &posterior_density, &posterior_cdf, q),
        }
    };

    let (lower, upper) =
        interval_from_quantile(opts.interval, opts.cl, opts.r_min, &exact_quantile);
    let posterior_median = exact_quantile(0.5);

    // Exact moments on the normalized density using subinterval G7–K15.
    let seg_moments: Vec<(f64, f64)> = (0..n_seg)
        .into_par_iter()
        .map(|i| {
            let a = r_grid[i];
            let b = r_grid[i + 1];
            let mid = 0.5 * (a + b);
            let half = 0.5 * (b - a);
            let mut m1 = 0.0;
            let mut m2 = 0.0;
            let p0 = {
                let lp = fast_log_post(mid);
                if lp.is_finite() {
                    (lp - log_evidence).exp()
                } else {
                    0.0
                }
            };
            m1 += GK15_WK[0] * mid * p0;
            m2 += GK15_WK[0] * mid * mid * p0;
            for k in 1..8 {
                let dx = half * GK15_X[k];
                for &x in &[mid + dx, mid - dx] {
                    let lp = fast_log_post(x);
                    let px = if lp.is_finite() {
                        (lp - log_evidence).exp()
                    } else {
                        0.0
                    };
                    m1 += GK15_WK[k] * x * px;
                    m2 += GK15_WK[k] * x * x * px;
                }
            }
            (half * m1, half * m2)
        })
        .collect();
    let posterior_mean: f64 = seg_moments.iter().map(|(m1, _)| *m1).sum::<f64>() / total_prob;
    let second_moment: f64 = seg_moments.iter().map(|(_, m2)| *m2).sum::<f64>() / total_prob;
    let posterior_std = (second_moment - posterior_mean * posterior_mean)
        .max(0.0)
        .sqrt();

    let mut mode_idx = 0usize;
    for i in 1..posterior_density.len() {
        if posterior_density[i] > posterior_density[mode_idx] {
            mode_idx = i;
        }
    }
    let posterior_mode = r_grid[mode_idx];

    log(&format!(
        "BayesianSimple ({}, {}): [{:.5}, {:.5}] @ {:.1}% CL (mean = {:.5}, std = {:.5})",
        opts.prior.as_str(),
        opts.interval.as_str(),
        lower,
        upper,
        opts.cl * 100.0,
        posterior_mean,
        posterior_std
    ));

    Ok(BayesianResult {
        method: "BayesianSimple".to_string(),
        poi: poi_name,
        cl: opts.cl,
        prior: opts.prior,
        interval_kind: opts.interval,
        lower,
        upper,
        limit_err: 0.0,
        posterior_mean,
        posterior_median,
        posterior_mode,
        posterior_std,
        log_evidence,
        r_grid,
        posterior_density,
        posterior_cdf,
        n_free_nuisances: free_nuis.len(),
    })
}

// ---------------------------------------------------------------------------
// 2. bayesian_toy_mc (parallel rayon Monte Carlo nuisance marginalization)
// ---------------------------------------------------------------------------

/// Compute primary data Poisson NLL (without auxiliary constraint penalties!) for a single
/// nuisance draw `(params, bb_shifts)`.
fn primary_data_nll(model: &Model, params: &[f64], bb_shifts: &[f64]) -> f64 {
    let nu_b = model.bin_yields(params, true);
    let has_bb = model.bb.iter().any(|&b| b);
    let t = if has_bb {
        model.mc_error(&model.cell_coeffs(params))
    } else {
        Vec::new()
    };

    let mut nll = 0.0;
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        let mu = if has_bb && model.bb[j] {
            nu_b[j] + t[j] * bb_shifts[j]
        } else {
            nu_b[j]
        };
        if !mu.is_finite() {
            return f64::INFINITY;
        }
        let n = model.n_obs[j];
        if n <= 0.0 {
            nll += mu.max(0.0);
        } else if mu <= 0.0 {
            return f64::INFINITY;
        } else {
            nll += mu - n * mu.ln();
        }
    }
    nll
}

/// Draw one nuisance parameter vector `(params, bb_shifts)` from exact constraint priors.
fn draw_nuisance_prior(
    model: &Model,
    poi_idx: usize,
    free_nuis: &[usize],
    rng: &mut Rng,
) -> (Vec<f64>, Vec<f64>) {
    let mut params = model.initial.clone();
    for &k in free_nuis {
        if k == poi_idx {
            continue;
        }
        if let Some(val) = model.sample_prior_param(k, rng) {
            params[k] = val;
        } else {
            let (lo, hi) = model.bounds[k];
            if lo.is_finite() && hi.is_finite() && hi > lo {
                params[k] = lo + (hi - lo) * rng.uniform();
            }
        }
    }
    let bb_shifts: Vec<f64> = (0..model.bins.len())
        .map(|j| {
            if !model.bb[j] {
                return 0.0;
            }
            if let Some(v) = model.bb_frozen[j] {
                v
            } else {
                let (lo, hi) = model.bb_effective_bounds(j);
                crate::model::sample_within(lo, hi, || rng.normal(model.bb_gobs[j], 1.0))
            }
        })
        .collect();
    (params, bb_shifts)
}

/// Parallel `rayon` Monte Carlo nuisance marginalization (`G4.01`, CMS Combine `-M BayesianToyMC`
/// with exact log-sum-exp integration and bug-free batch standard error estimation).
pub fn bayesian_toy_mc(
    model: &Model,
    opts: &BayesianOptions,
    log: &dyn Fn(&str),
) -> Result<BayesianResult, String> {
    validate_prior_and_bounds(opts.cl, opts.r_min, opts.r_max, opts.prior)?;
    if opts.n_toys == 0 {
        return Err("bayesian_toy_mc: n_toys must be >= 1".into());
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let free_nuis = free_nuisance_indices(model, poi_idx);

    // Ensure every free nuisance has either a constraint prior or finite bounds.
    for &k in &free_nuis {
        let has_prior = model.is_constrained(k)
            || model.has_uniform_prior(k)
            || (model.bounds[k].0.is_finite() && model.bounds[k].1.is_finite());
        if !has_prior {
            return Err(format!(
                "bayesian_toy_mc: free parameter '{}' has no constraint prior and infinite bounds",
                model.names[k]
            ));
        }
    }

    // Locate MLE to refine the POI grid around the posterior peak.
    let mut bounded = model.clone();
    bounded.bounds[poi_idx] = (opts.r_min, opts.r_max);
    bounded.initial[poi_idx] = bounded.initial[poi_idx].clamp(opts.r_min, opts.r_max);
    let (peak_r, peak_sigma) = match fit(&bounded, &[], None, &crate::quiet) {
        Ok(res) if res.nll.is_finite() => {
            let pr = res.point[poi_idx].clamp(opts.r_min, opts.r_max);
            let ps = res
                .names
                .iter()
                .position(|n| n == &poi_name)
                .map(|i| res.errors[i])
                .filter(|s| s.is_finite() && *s > 1e-6)
                .unwrap_or((opts.r_max - opts.r_min) * 0.1);
            (pr, ps)
        }
        _ => (
            0.5 * (opts.r_min + opts.r_max),
            (opts.r_max - opts.r_min) * 0.15,
        ),
    };

    let cluster_left = matches!(opts.prior, PriorKind::Jeffreys | PriorKind::LogUniform);
    let r_grid = build_posterior_grid(
        opts.r_min,
        opts.r_max,
        peak_r,
        peak_sigma,
        opts.n_grid.max(200),
        cluster_left,
    );
    let prior_eval = PoiPriorEval::new(model, opts.prior, opts.r_min, opts.r_max);

    let n_grid = r_grid.len();
    // Always use multiple sub-batches internally when nuisances float and enough draws exist so
    // MC SEM is never falsely 0.0 when `n_tries == 1` (`EXT-43.13`).
    let n_batches = if opts.n_tries >= 2 {
        opts.n_tries.min(opts.n_toys)
    } else if !free_nuis.is_empty() && opts.n_toys >= 20 {
        10usize.min(opts.n_toys / 2)
    } else {
        1
    };
    let base_per_batch = opts.n_toys / n_batches;
    let extra = opts.n_toys % n_batches;

    // Run independent deterministic MC batches in parallel with rayon.
    // Each batch returns its log-marginal-likelihood vector (length n_grid) and sample count.
    let batch_log_liks: Vec<(Vec<f64>, usize)> = (0..n_batches)
        .into_par_iter()
        .map(|b| {
            let count = base_per_batch + usize::from(b < extra);
            let mut per_grid_logs: Vec<Vec<f64>> = vec![Vec::with_capacity(count); n_grid];
            for local_i in 0..count {
                let global_i = b * base_per_batch + local_i + b.min(extra);
                let seed = derive_toy_seed(opts.seed, 0x4254_4D43_0000_0001, global_i);
                let mut rng = Rng::new(seed);
                let (mut params, bb_shifts) =
                    draw_nuisance_prior(model, poi_idx, &free_nuis, &mut rng);
                for g_idx in 0..n_grid {
                    params[poi_idx] = r_grid[g_idx];
                    let nll = primary_data_nll(model, &params, &bb_shifts);
                    per_grid_logs[g_idx].push(if nll.is_finite() {
                        -nll
                    } else {
                        f64::NEG_INFINITY
                    });
                }
            }
            let log_mean: Vec<f64> = per_grid_logs
                .iter()
                .map(|vals| log_sum_exp(vals) - (count as f64).ln())
                .collect();
            (log_mean, count)
        })
        .collect();

    // Combine all batches with exact weighted log-sum-exp for the full-statistics log-likelihood.
    let total_n = opts.n_toys as f64;
    let mut full_log_lik = vec![f64::NEG_INFINITY; n_grid];
    for g_idx in 0..n_grid {
        let mut combined = f64::NEG_INFINITY;
        for (bl, count) in &batch_log_liks {
            if bl[g_idx].is_finite() {
                combined = log_add_exp(combined, bl[g_idx] + (*count as f64).ln());
            }
        }
        if combined.is_finite() {
            full_log_lik[g_idx] = combined - total_n.ln();
        }
    }

    let TabulatedSummary {
        lower,
        upper,
        mean: posterior_mean,
        median: posterior_median,
        mode: posterior_mode,
        std: posterior_std,
        log_evidence,
        pdf: posterior_density,
        cdf: posterior_cdf,
    } = summarize_spline_posterior(
        model,
        &r_grid,
        &full_log_lik,
        opts.prior,
        &prior_eval,
        opts.cl,
        opts.interval,
    )?;

    // Exact MC standard error across independent batches: SEM = s_batch / sqrt(K) (single division!).
    // When there are no floating nuisances, estimate numerical grid-discretization error by
    // comparing the full grid against the half-density subgrid (`EXT-43.13`).
    let limit_err = if n_batches >= 2 && !free_nuis.is_empty() {
        let mut batch_uppers = Vec::with_capacity(n_batches);
        for (bl, _) in &batch_log_liks {
            if let Ok(b_sum) = summarize_spline_posterior(
                model,
                &r_grid,
                bl,
                opts.prior,
                &prior_eval,
                opts.cl,
                opts.interval,
            ) {
                if b_sum.upper.is_finite() {
                    batch_uppers.push(b_sum.upper);
                }
            }
        }
        if batch_uppers.len() >= 2 {
            let (_, sd) = mean_and_std(&batch_uppers);
            sd / (batch_uppers.len() as f64).sqrt()
        } else {
            0.0
        }
    } else if r_grid.len() >= 8 {
        let mut coarse_r = Vec::with_capacity(r_grid.len() / 2 + 2);
        let mut coarse_ll = Vec::with_capacity(r_grid.len() / 2 + 2);
        for (idx, (&r, &ll)) in r_grid.iter().zip(&full_log_lik).enumerate() {
            if idx % 2 == 0 || idx + 1 == r_grid.len() {
                coarse_r.push(r);
                coarse_ll.push(ll);
            }
        }
        match summarize_spline_posterior(
            model,
            &coarse_r,
            &coarse_ll,
            opts.prior,
            &prior_eval,
            opts.cl,
            opts.interval,
        ) {
            Ok(c_sum) if c_sum.upper.is_finite() => (upper - c_sum.upper).abs(),
            _ => 0.0,
        }
    } else {
        0.0
    };

    log(&format!(
        "BayesianToyMC ({}, {}, {} toys): [{:.5}, {:.5}] +/- {:.5} @ {:.1}% CL",
        opts.prior.as_str(),
        opts.interval.as_str(),
        opts.n_toys,
        lower,
        upper,
        limit_err,
        opts.cl * 100.0
    ));

    Ok(BayesianResult {
        method: "BayesianToyMC".to_string(),
        poi: poi_name,
        cl: opts.cl,
        prior: opts.prior,
        interval_kind: opts.interval,
        lower,
        upper,
        limit_err,
        posterior_mean,
        posterior_median,
        posterior_mode,
        posterior_std,
        log_evidence,
        r_grid,
        posterior_density,
        posterior_cdf,
        n_free_nuisances: free_nuis.len(),
    })
}

// ---------------------------------------------------------------------------
// 3. markov_chain_mc (Tuned Metropolis–Hastings + Preconditioned HMC)
// ---------------------------------------------------------------------------

#[inline]
fn softplus_stable(t: f64) -> f64 {
    if t > 0.0 {
        t + (-t).exp().ln_1p()
    } else {
        t.exp().ln_1p()
    }
}

#[inline]
fn sigmoid_stable(t: f64) -> f64 {
    if t >= 0.0 {
        1.0 / (1.0 + (-t).exp())
    } else {
        let e = t.exp();
        e / (1.0 + e)
    }
}

/// Smooth $C^\infty$ coordinate bijection mapping unconstrained $u \in \mathbb{R}$ to
/// constrained parameter $q \in (a, b)$ with exact log-Jacobian and derivatives.
#[derive(Debug, Clone, Copy)]
enum BoundTransform {
    Unbounded,
    Lower(f64),
    Upper(f64),
    Interval(f64, f64),
}

impl BoundTransform {
    fn from_bounds(lo: f64, hi: f64) -> Self {
        match (lo.is_finite(), hi.is_finite()) {
            (false, false) => BoundTransform::Unbounded,
            (true, false) => BoundTransform::Lower(lo),
            (false, true) => BoundTransform::Upper(hi),
            (true, true) => BoundTransform::Interval(lo, hi),
        }
    }

    /// Map constrained `q` strictly inside bounds to unconstrained `u`.
    fn to_unconstrained(self, q: f64) -> f64 {
        match self {
            BoundTransform::Unbounded => q,
            BoundTransform::Lower(a) => (q - a).max(1e-8).ln(),
            BoundTransform::Upper(b) => (b - q).max(1e-8).ln(),
            BoundTransform::Interval(a, b) => {
                let span = (b - a).max(1e-12);
                let frac = ((q - a) / span).clamp(1e-6, 1.0 - 1e-6);
                (frac / (1.0 - frac)).ln()
            }
        }
    }

    /// Map unconstrained `u` to `(q, dq_du, log_abs_dq_du, d_log_jac_du)`.
    fn to_constrained(self, u: f64) -> (f64, f64, f64, f64) {
        match self {
            BoundTransform::Unbounded => (u, 1.0, 0.0, 0.0),
            BoundTransform::Lower(a) => {
                let u_c = u.clamp(-500.0, 500.0);
                let eu = u_c.exp();
                (a + eu, eu, u_c, 1.0)
            }
            BoundTransform::Upper(b) => {
                let u_c = u.clamp(-500.0, 500.0);
                let eu = u_c.exp();
                (b - eu, -eu, u_c, 1.0)
            }
            BoundTransform::Interval(a, b) => {
                let span = b - a;
                let s = sigmoid_stable(u);
                let q = a + span * s;
                let dq_du = span * s * (1.0 - s);
                let log_jac = span.ln() - softplus_stable(-u) - softplus_stable(u);
                let d_log_jac = 1.0 - 2.0 * s;
                (q, dq_du, log_jac, d_log_jac)
            }
        }
    }
}

/// Target potential energy $U(u) = \mathrm{NLL}(q(u)) - \ln \pi(q_{\mathrm{poi}}(u)) - \sum \ln|T'_j(u_j)|$
/// and its exact analytic gradient $\nabla_u U(u)$.
struct UnconstrainedTarget<'a> {
    model: &'a Model,
    prior: &'a PoiPriorEval,
    /// Indices into `Model::names` for the active sampled dimensions (`active[0] == poi_idx`).
    active: Vec<usize>,
    transforms: Vec<BoundTransform>,
    base_full: Vec<f64>,
}

impl<'a> UnconstrainedTarget<'a> {
    fn dim(&self) -> usize {
        self.active.len()
    }

    fn u_to_q(&self, u: &[f64]) -> Vec<f64> {
        u.iter()
            .zip(&self.transforms)
            .map(|(&uj, &tr)| tr.to_constrained(uj).0)
            .collect()
    }

    fn potential_and_grad(&self, u: &[f64]) -> (f64, Vec<f64>) {
        let d = self.active.len();
        let mut full = self.base_full.clone();
        let mut dq_du = vec![0.0; d];
        let mut d_log_jac = vec![0.0; d];
        let mut sum_log_jac = 0.0;

        for j in 0..d {
            if !u[j].is_finite() {
                return (f64::INFINITY, vec![0.0; d]);
            }
            let (q, dq, lj, dlj) = self.transforms[j].to_constrained(u[j]);
            full[self.active[j]] = q;
            dq_du[j] = dq;
            sum_log_jac += lj;
            d_log_jac[j] = dlj;
        }

        let (lp, dlp_dq) = self.prior.log_prior_and_grad(full[self.active[0]]);
        if !lp.is_finite() || !dlp_dq.is_finite() {
            return (f64::INFINITY, vec![0.0; d]);
        }

        let (nll, grad_full) = self.model.nll_and_grad(&full);
        if !nll.is_finite() {
            return (f64::INFINITY, vec![0.0; d]);
        }

        let potential = nll - lp - sum_log_jac;
        if !potential.is_finite() {
            return (f64::INFINITY, vec![0.0; d]);
        }

        let mut grad_u = vec![0.0; d];
        for j in 0..d {
            let mut gq = grad_full[self.active[j]];
            if j == 0 {
                gq -= dlp_dq;
            }
            let gu = gq * dq_du[j] - d_log_jac[j];
            if !gu.is_finite() {
                return (f64::INFINITY, vec![0.0; d]);
            }
            grad_u[j] = gu;
        }
        (potential, grad_u)
    }
}

/// Eigendecomposed regularized Hessian mass matrix $M = Q \Lambda Q^T$ in unconstrained space.
struct MassMatrix {
    /// Eigenvector columns `Q` ($d \times d$, orthogonal).
    q: DMatrix<f64>,
    /// Regularized strictly positive eigenvalues $\lambda_i$ of $M$.
    lambda: Vec<f64>,
    /// $\sqrt{\lambda_i}$.
    sqrt_lambda: Vec<f64>,
    /// $1 / \sqrt{\lambda_i}$.
    inv_sqrt_lambda: Vec<f64>,
    /// $1 / \lambda_i$.
    inv_lambda: Vec<f64>,
}

impl MassMatrix {
    fn from_hessian(h: &DMatrix<f64>) -> Self {
        let d = h.nrows();
        let sym = (h + h.transpose()) * 0.5;
        let finite = sym.iter().all(|v| v.is_finite());
        if !finite || d == 0 {
            return Self::identity(d);
        }
        let eig = sym.symmetric_eigen();
        let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        if !(max_ev > 1e-8 && max_ev.is_finite()) {
            return Self::identity(d);
        }
        let floor = (max_ev * 1e-4).max(1e-3);
        let ceil = max_ev.max(1e6);
        let lambda: Vec<f64> = eig
            .eigenvalues
            .iter()
            .map(|&ev| {
                if ev.is_finite() {
                    ev.clamp(floor, ceil)
                } else {
                    1.0
                }
            })
            .collect();
        let sqrt_lambda: Vec<f64> = lambda.iter().map(|&l| l.sqrt()).collect();
        let inv_sqrt_lambda: Vec<f64> = sqrt_lambda.iter().map(|&s| 1.0 / s).collect();
        let inv_lambda: Vec<f64> = lambda.iter().map(|&l| 1.0 / l).collect();
        Self {
            q: eig.eigenvectors,
            lambda,
            sqrt_lambda,
            inv_sqrt_lambda,
            inv_lambda,
        }
    }

    fn identity(d: usize) -> Self {
        Self {
            q: DMatrix::identity(d, d),
            lambda: vec![1.0; d],
            sqrt_lambda: vec![1.0; d],
            inv_sqrt_lambda: vec![1.0; d],
            inv_lambda: vec![1.0; d],
        }
    }

    /// Sample momentum $p \sim \mathcal{N}(0, M)$ as $p = Q (\Lambda^{1/2} \odot z)$.
    fn sample_momentum(&self, rng: &mut Rng) -> Vec<f64> {
        let d = self.lambda.len();
        let scaled: Vec<f64> = (0..d)
            .map(|i| self.sqrt_lambda[i] * rng.normal(0.0, 1.0))
            .collect();
        self.mul_q(&scaled)
    }

    /// Sample covariance step $\Delta u \sim \mathcal{N}(0, M^{-1})$ as $Q (\Lambda^{-1/2} \odot z)$.
    fn sample_cov_step(&self, rng: &mut Rng) -> Vec<f64> {
        let d = self.lambda.len();
        let scaled: Vec<f64> = (0..d)
            .map(|i| self.inv_sqrt_lambda[i] * rng.normal(0.0, 1.0))
            .collect();
        self.mul_q(&scaled)
    }

    /// Compute velocity $M^{-1} p = Q (\Lambda^{-1} \odot (Q^T p))$.
    fn inv_m_mul(&self, p: &[f64]) -> Vec<f64> {
        let qt_p = self.mul_qt(p);
        let scaled: Vec<f64> = qt_p
            .iter()
            .zip(&self.inv_lambda)
            .map(|(&v, &il)| v * il)
            .collect();
        self.mul_q(&scaled)
    }

    /// Kinetic energy $K(p) = \frac{1}{2} p^T M^{-1} p = \frac{1}{2} \sum_i (Q^T p)_i^2 / \lambda_i$.
    fn kinetic_energy(&self, p: &[f64]) -> f64 {
        let qt_p = self.mul_qt(p);
        0.5 * qt_p
            .iter()
            .zip(&self.inv_lambda)
            .map(|(&v, &il)| v * v * il)
            .sum::<f64>()
    }

    fn mul_q(&self, v: &[f64]) -> Vec<f64> {
        let d = self.lambda.len();
        let mut out = vec![0.0; d];
        for (c, &vc) in v.iter().enumerate().take(d) {
            for (r, slot) in out.iter_mut().enumerate() {
                *slot += self.q[(r, c)] * vc;
            }
        }
        out
    }

    fn mul_qt(&self, v: &[f64]) -> Vec<f64> {
        let d = self.lambda.len();
        let mut out = vec![0.0; d];
        for (c, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (r, &vr) in v.iter().enumerate().take(d) {
                sum += self.q[(r, c)] * vr;
            }
            *slot = sum;
        }
        out
    }
}

/// Perform one leapfrog-integrated HMC transition from `(u, pot, grad)`.
/// Returns `(next_u, next_pot, next_grad, accept_prob, accepted, diverged)`.
#[allow(clippy::too_many_arguments)]
fn hmc_step(
    target: &UnconstrainedTarget<'_>,
    mass: &MassMatrix,
    u: &[f64],
    pot: f64,
    grad: &[f64],
    eps: f64,
    n_steps: usize,
    rng: &mut Rng,
) -> (Vec<f64>, f64, Vec<f64>, f64, bool, bool) {
    let d = u.len();
    let p0 = mass.sample_momentum(rng);
    let k0 = mass.kinetic_energy(&p0);
    let h0 = pot + k0;

    let mut q = u.to_vec();
    let mut p = p0;
    let mut g = grad.to_vec();

    // Initial half-step momentum kick.
    for j in 0..d {
        p[j] -= 0.5 * eps * g[j];
    }

    let mut new_pot = pot;
    for step in 0..n_steps {
        // Full position drift: q <- q + eps * M^-1 * p
        let vel = mass.inv_m_mul(&p);
        for j in 0..d {
            q[j] += eps * vel[j];
        }
        let (u_val, g_val) = target.potential_and_grad(&q);
        if !u_val.is_finite() || g_val.iter().any(|v| !v.is_finite()) {
            return (u.to_vec(), pot, grad.to_vec(), 0.0, false, true);
        }
        new_pot = u_val;
        g = g_val;
        let kick = if step + 1 == n_steps { 0.5 * eps } else { eps };
        for j in 0..d {
            p[j] -= kick * g[j];
        }
    }

    let k1 = mass.kinetic_energy(&p);
    let h1 = new_pot + k1;
    let delta_h = h1 - h0;
    if !delta_h.is_finite() || delta_h.abs() > 1000.0 {
        return (u.to_vec(), pot, grad.to_vec(), 0.0, false, true);
    }

    let log_acc = (-delta_h).min(0.0);
    let acc_prob = log_acc.exp();
    let u_draw = (1.0 - rng.uniform()).max(1e-300);
    if u_draw.ln() < log_acc {
        (q, new_pot, g, acc_prob, true, false)
    } else {
        (u.to_vec(), pot, grad.to_vec(), acc_prob, false, false)
    }
}

/// Find a reasonable initial HMC step size (Hoffman & Gelman 2014 Algorithm 4).
fn find_reasonable_epsilon(
    target: &UnconstrainedTarget<'_>,
    mass: &MassMatrix,
    u0: &[f64],
    pot0: f64,
    grad0: &[f64],
    rng: &mut Rng,
) -> f64 {
    let mut eps = 0.25;
    let (_, _, _, acc0, _, div0) = hmc_step(target, mass, u0, pot0, grad0, eps, 1, rng);
    let dir = if !div0 && acc0 > 0.5 { 1.0 } else { -1.0 };
    for _ in 0..20 {
        let cand = if dir > 0.0 { eps * 2.0 } else { eps * 0.5 };
        if !(1e-4..=2.0).contains(&cand) {
            break;
        }
        let (_, _, _, acc, _, div) = hmc_step(target, mass, u0, pot0, grad0, cand, 1, rng);
        let cond = if dir > 0.0 {
            !div && acc > 0.5
        } else {
            div || acc < 0.5
        };
        eps = cand;
        if !cond {
            break;
        }
    }
    eps.clamp(1e-4, 2.0)
}

/// Per-chain execution output: retained samples `samples[param_idx][sample_idx]`, accept rate,
/// divergence count, and final adapted step size.
struct ChainOutcome {
    samples: Vec<Vec<f64>>,
    acceptance_rate: f64,
    n_divergences: usize,
    adapted_step_size: f64,
}

fn run_single_chain(
    target: &UnconstrainedTarget<'_>,
    mass: &MassMatrix,
    u_mode: &[f64],
    opts: &McmcOptions,
    chain_id: usize,
) -> ChainOutcome {
    let d = target.dim();
    let seed = derive_toy_seed(opts.seed, 0x4D43_4D43_0000_0001, chain_id);
    let mut rng = Rng::new(seed);

    // Overdispersed initialization around the unconstrained posterior mode so split-Rhat probes
    // wider regions / secondary modes (`TOY-22`), falling back gracefully if a large jump lands
    // in a non-finite region.
    let mut u = u_mode.to_vec();
    let mut pot = f64::INFINITY;
    let mut grad = vec![0.0; d];
    for scale in [2.0, 1.5, 1.0, 0.5, 0.25, 0.0] {
        let pert = mass.sample_cov_step(&mut rng);
        let cand: Vec<f64> = u_mode
            .iter()
            .zip(&pert)
            .map(|(&m, &dp)| m + scale * dp)
            .collect();
        let (p_val, g_val) = target.potential_and_grad(&cand);
        if p_val.is_finite() && g_val.iter().all(|v| v.is_finite()) {
            u = cand;
            pot = p_val;
            grad = g_val;
            break;
        }
    }

    let thin = opts.thin.max(1);
    let total_post_steps = opts.n_samples * thin;
    let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(opts.n_samples); d];
    let mut post_accepted = 0usize;
    let mut post_divergences = 0usize;

    match opts.proposal {
        ProposalKind::PreconditionedHmc => {
            let n_steps = opts.hmc_leapfrog_steps.max(1);
            let target_acc = opts.target_accept.unwrap_or(0.65).clamp(0.3, 0.95);
            let mut eps = match opts.hmc_step_size {
                Some(e) => e.clamp(1e-5, 5.0),
                None => find_reasonable_epsilon(target, mass, &u, pot, &grad, &mut rng),
            };
            let adapt = opts.hmc_step_size.is_none() && opts.burn_in > 0;

            // Hoffman & Gelman (2014) dual averaging state.
            let mu = (10.0 * eps).ln();
            let gamma = 0.05;
            let t0 = 10.0;
            let kappa = 0.75;
            let mut log_eps_bar = eps.ln();
            let mut h_bar = 0.0;

            for m in 1..=opts.burn_in {
                let jitter = eps * (0.85 + 0.30 * rng.uniform());
                let (nu, npot, ngrad, acc_p, _, _) =
                    hmc_step(target, mass, &u, pot, &grad, jitter, n_steps, &mut rng);
                u = nu;
                pot = npot;
                grad = ngrad;

                if adapt {
                    let mf = m as f64;
                    let w = 1.0 / (mf + t0);
                    h_bar = (1.0 - w) * h_bar + w * (target_acc - acc_p);
                    let log_eps = (mu - (mf.sqrt() / gamma) * h_bar).clamp(-9.0, 1.5);
                    eps = log_eps.exp();
                    let w_bar = mf.powf(-kappa);
                    log_eps_bar = w_bar * log_eps + (1.0 - w_bar) * log_eps_bar;
                }
            }

            let final_eps = if adapt {
                log_eps_bar.exp().clamp(1e-4, 2.0)
            } else {
                eps
            };

            for step in 0..total_post_steps {
                let jitter = final_eps * (0.85 + 0.30 * rng.uniform());
                let (nu, npot, ngrad, _, accepted, diverged) =
                    hmc_step(target, mass, &u, pot, &grad, jitter, n_steps, &mut rng);
                u = nu;
                pot = npot;
                grad = ngrad;
                if accepted {
                    post_accepted += 1;
                }
                if diverged {
                    post_divergences += 1;
                }
                if step % thin == 0 {
                    let q = target.u_to_q(&u);
                    for j in 0..d {
                        samples[j].push(q[j]);
                    }
                }
            }

            ChainOutcome {
                samples,
                acceptance_rate: if total_post_steps > 0 {
                    post_accepted as f64 / total_post_steps as f64
                } else {
                    0.0
                },
                n_divergences: post_divergences,
                adapted_step_size: final_eps,
            }
        }
        ProposalKind::MetropolisHastings => {
            let target_acc = opts
                .target_accept
                .unwrap_or(if d == 1 { 0.44 } else { 0.234 })
                .clamp(0.1, 0.8);
            let mut log_scale = (2.38 / (d as f64).sqrt()).ln();

            for m in 1..=opts.burn_in {
                let scale = log_scale.exp();
                let delta = mass.sample_cov_step(&mut rng);
                let cand: Vec<f64> = u
                    .iter()
                    .zip(&delta)
                    .map(|(&x, &dx)| x + scale * dx)
                    .collect();
                let (cand_pot, _) = target.potential_and_grad(&cand);
                let acc_prob = if cand_pot.is_finite() {
                    (-(cand_pot - pot)).min(0.0).exp()
                } else {
                    0.0
                };
                if rng.uniform() < acc_prob {
                    u = cand;
                    pot = cand_pot;
                }
                let step_w = 1.0 / (m as f64 + 10.0).powf(0.6);
                log_scale = (log_scale + step_w * (acc_prob - target_acc)).clamp(-8.0, 3.0);
            }

            let final_scale = log_scale.exp();
            for step in 0..total_post_steps {
                let delta = mass.sample_cov_step(&mut rng);
                let cand: Vec<f64> = u
                    .iter()
                    .zip(&delta)
                    .map(|(&x, &dx)| x + final_scale * dx)
                    .collect();
                let (cand_pot, _) = target.potential_and_grad(&cand);
                if cand_pot.is_finite() {
                    let log_acc = (-(cand_pot - pot)).min(0.0);
                    let u_draw = (1.0 - rng.uniform()).max(1e-300);
                    if u_draw.ln() < log_acc {
                        u = cand;
                        pot = cand_pot;
                        post_accepted += 1;
                    }
                }
                if step % thin == 0 {
                    let q = target.u_to_q(&u);
                    for j in 0..d {
                        samples[j].push(q[j]);
                    }
                }
            }

            ChainOutcome {
                samples,
                acceptance_rate: if total_post_steps > 0 {
                    post_accepted as f64 / total_post_steps as f64
                } else {
                    0.0
                },
                n_divergences: 0,
                adapted_step_size: final_scale,
            }
        }
    }
}

/// Compute raw split-chain $(\hat R, \mathrm{ESS})$ on pre-split equal-length slices using
/// Vehtari et al. (2021) Eq. 10 & Geyer's initial monotone positive sequence.
fn raw_split_rhat_and_ess(split_chains: &[Vec<f64>]) -> (f64, f64) {
    let m = split_chains.len();
    if m < 2 {
        return (f64::NAN, 0.0);
    }
    let n = split_chains[0].len();
    if n < 2 {
        return (f64::NAN, 0.0);
    }
    let mf = m as f64;
    let nf = n as f64;

    let mut means = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);
    for sc in split_chains {
        let first = sc[0];
        if sc.iter().all(|&x| x == first) {
            means.push(first);
            vars.push(0.0);
        } else {
            let mean = sc.iter().sum::<f64>() / nf;
            let var = sc.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0);
            means.push(mean);
            vars.push(var);
        }
    }

    let grand_mean = means.iter().sum::<f64>() / mf;
    let w = vars.iter().sum::<f64>() / mf;
    let b = nf
        * means
            .iter()
            .map(|&mu| (mu - grand_mean).powi(2))
            .sum::<f64>()
        / (mf - 1.0);

    // Constant / zero-variance chains have undefined split-Rhat and zero effective sample size
    // (ArviZ / Stan convention, `EXT-29`; never report Rhat = 1.0 or sqrt((N-1)/N), ESS = m * n!).
    let scale = grand_mean.abs().max(1.0);
    if w <= 1e-24 * scale * scale || !w.is_finite() {
        return (f64::NAN, 0.0);
    }

    let var_plus = ((nf - 1.0) / nf) * w + (1.0 / nf) * b;
    let split_rhat = (var_plus / w).sqrt();

    let max_lag = (n - 1).min(500);
    let compute_rho = |lag: usize| -> f64 {
        if lag == 0 {
            return 1.0;
        }
        let mut mean_acov = 0.0;
        for (sc, &mu) in split_chains.iter().zip(&means) {
            let mut sum = 0.0;
            for t in 0..(n - lag) {
                sum += (sc[t] - mu) * (sc[t + lag] - mu);
            }
            mean_acov += sum / nf;
        }
        mean_acov /= mf;
        1.0 - (w - mean_acov) / var_plus
    };

    let mut prev_pair = f64::INFINITY;
    let mut sum_pairs = 0.0;
    let mut k = 0usize;
    while 2 * k < max_lag {
        let r0 = compute_rho(2 * k);
        let r1 = compute_rho(2 * k + 1);
        let pair = r0 + r1;
        if pair <= 0.0 {
            break;
        }
        let mono_pair = pair.min(prev_pair);
        prev_pair = mono_pair;
        sum_pairs += mono_pair;
        k += 1;
    }

    let tau = (-1.0 + 2.0 * sum_pairs).max(0.5);
    let ess = ((m * n) as f64 / tau).min(2.0 * (m * n) as f64);
    (split_rhat, ess)
}

/// Split chains into `2 * n_chains` equal-length halves.
fn build_split_chains(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let min_half = chains.iter().map(|c| c.len() / 2).min().unwrap_or(0);
    if min_half < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(chains.len() * 2);
    for ch in chains {
        out.push(ch[..min_half].to_vec());
        out.push(ch[min_half..2 * min_half].to_vec());
    }
    out
}

/// Rank-normalize split chains using average ties and Blom's inverse-normal score
/// $z_i = \Phi^{-1}((r_i - 3/8) / (S + 1/4))$ (Vehtari et al. 2021, Section 3.2; `TOY-22`).
fn rank_normalize_split_chains(split_chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = split_chains.len();
    if m == 0 {
        return Vec::new();
    }
    let n = split_chains[0].len();
    let total = m * n;
    let mut indexed: Vec<(f64, usize, usize)> = Vec::with_capacity(total);
    for (ci, sc) in split_chains.iter().enumerate() {
        for (ti, &val) in sc.iter().enumerate() {
            indexed.push((val, ci, ti));
        }
    }
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut out = vec![vec![0.0; n]; m];
    let s_f = total as f64;
    let mut i = 0;
    while i < total {
        let mut j = i + 1;
        while j < total && indexed[j].0 == indexed[i].0 {
            j += 1;
        }
        // Average 1-based rank across ties in [i, j).
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        let p = ((avg_rank - 0.375) / (s_f + 0.25)).clamp(1e-12, 1.0 - 1e-12);
        let z = norm_ppf(p);
        for &(_, ci, ti) in &indexed[i..j] {
            out[ci][ti] = z;
        }
        i = j;
    }
    out
}

/// Compute rank-normalized folded split-$\hat R = \max(\hat R_{\mathrm{bulk}}, \hat R_{\mathrm{folded}})$
/// and bulk Effective Sample Size ($\mathrm{ESS}_{\mathrm{bulk}}$) via Vehtari et al. (2021) (`TOY-22`).
pub fn split_rhat_and_ess(chains: &[Vec<f64>]) -> (f64, f64) {
    let split = build_split_chains(chains);
    if split.len() < 2 {
        return (f64::NAN, 0.0);
    }
    // Check for constant / degenerate chains before rank-normalizing.
    let first = split[0][0];
    if split.iter().all(|sc| sc.iter().all(|&x| x == first)) {
        return (f64::NAN, 0.0);
    }
    let ranked = rank_normalize_split_chains(&split);
    let (rhat_bulk, ess_bulk) = raw_split_rhat_and_ess(&ranked);

    // Folded rank-normalized split-Rhat detects scale / tail-dispersion disagreements across chains.
    let mut pooled: Vec<f64> = split.iter().flat_map(|sc| sc.iter().copied()).collect();
    pooled.sort_by(f64::total_cmp);
    let med = quantile_sorted(&pooled, 0.5);
    let folded: Vec<Vec<f64>> = split
        .iter()
        .map(|sc| sc.iter().map(|&x| (x - med).abs()).collect())
        .collect();
    let folded_ranked = rank_normalize_split_chains(&folded);
    let (rhat_folded, _) = raw_split_rhat_and_ess(&folded_ranked);

    let rhat = if rhat_bulk.is_finite() && rhat_folded.is_finite() {
        rhat_bulk.max(rhat_folded)
    } else if rhat_bulk.is_finite() {
        rhat_bulk
    } else {
        f64::NAN
    };
    (rhat, ess_bulk)
}

/// Effective Sample Size of the binary tail indicator $\mathbf{1}(x \le \hat q_p)$ at quantile `p`
/// (Vehtari et al. 2021 Section 4.3; `TOY-22`).
pub fn quantile_ess(chains: &[Vec<f64>], p: f64) -> f64 {
    let split = build_split_chains(chains);
    if split.len() < 2 {
        return 0.0;
    }
    let mut pooled: Vec<f64> = split.iter().flat_map(|sc| sc.iter().copied()).collect();
    pooled.sort_by(f64::total_cmp);
    let q_p = quantile_sorted(&pooled, p);
    let indicators: Vec<Vec<f64>> = split
        .iter()
        .map(|sc| {
            sc.iter()
                .map(|&x| if x <= q_p { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let (_, ess_q) = raw_split_rhat_and_ess(&indicators);
    if ess_q.is_finite() {
        ess_q
    } else {
        0.0
    }
}

/// Tail Effective Sample Size $\mathrm{ESS}_{\mathrm{tail}} = \min(\mathrm{ESS}_{q05}, \mathrm{ESS}_{q95})$
/// (Vehtari et al. 2021; `TOY-22`).
pub fn tail_ess(chains: &[Vec<f64>]) -> f64 {
    let e05 = quantile_ess(chains, 0.05);
    let e95 = quantile_ess(chains, 0.95);
    if e05 > 0.0 && e95 > 0.0 {
        e05.min(e95)
    } else {
        e05.max(e95)
    }
}

fn mean_and_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.max(0.0).sqrt())
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Parallel multi-chain Markov Chain Monte Carlo (`G4.01` + `REV-STAT-16`) supporting BOTH
/// covariance-tuned [`ProposalKind::MetropolisHastings`] and Hessian-preconditioned
/// [`ProposalKind::PreconditionedHmc`].
pub fn markov_chain_mc(
    model: &Model,
    opts: &McmcOptions,
    log: &dyn Fn(&str),
) -> Result<McmcResult, String> {
    validate_prior_and_bounds(opts.cl, opts.r_min, opts.r_max, opts.prior)?;
    if opts.n_chains == 0 {
        return Err("markov_chain_mc: n_chains must be >= 1".into());
    }
    if opts.n_samples < 4 {
        return Err(format!(
            "markov_chain_mc: n_samples must be >= 4, got {}",
            opts.n_samples
        ));
    }
    if opts.hmc_leapfrog_steps == 0 {
        return Err("markov_chain_mc: hmc_leapfrog_steps must be >= 1".into());
    }
    if let Some(e) = opts.hmc_step_size {
        if !(e > 0.0 && e.is_finite()) {
            return Err(format!(
                "markov_chain_mc: hmc_step_size must be finite and > 0, got {e}"
            ));
        }
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let free_nuis = free_nuisance_indices(model, poi_idx);

    let mut active = Vec::with_capacity(1 + free_nuis.len());
    active.push(poi_idx);
    active.extend_from_slice(&free_nuis);
    let d = active.len();

    let mut transforms = Vec::with_capacity(d);
    transforms.push(BoundTransform::from_bounds(opts.r_min, opts.r_max));
    for &idx in &free_nuis {
        let (lo, hi) = model.bounds[idx];
        transforms.push(BoundTransform::from_bounds(lo, hi));
    }

    let prior_eval = PoiPriorEval::new(model, opts.prior, opts.r_min, opts.r_max);

    // Find a valid starting point via bounded MLE, then polish the unconstrained MAP u_mode
    // and compute its finite-difference Hessian M = H_u(u_mode) (of the analytic gradient) for
    // preconditioning.
    let mut bounded = model.clone();
    bounded.bounds[poi_idx] = (opts.r_min, opts.r_max);
    bounded.initial[poi_idx] = bounded.initial[poi_idx].clamp(opts.r_min, opts.r_max);
    let base_full = match fit(&bounded, &[], None, &crate::quiet) {
        Ok(res) if res.nll.is_finite() => res.point,
        _ => bounded.initial.clone(),
    };

    let target = UnconstrainedTarget {
        model,
        prior: &prior_eval,
        active: active.clone(),
        transforms,
        base_full,
    };

    let u_init: Vec<f64> = (0..d)
        .map(|j| target.transforms[j].to_unconstrained(target.base_full[active[j]]))
        .collect();
    let unbounded_box = vec![(f64::NEG_INFINITY, f64::INFINITY); d];
    let lbfgs_opts = lbfgs::Options {
        max_iterations: 400,
        max_evaluations: 1200,
        gtol: 1e-7,
        ..lbfgs::Options::default()
    };
    let map_res = lbfgs::minimize(
        &mut |u: &[f64]| target.potential_and_grad(u),
        &u_init,
        &unbounded_box,
        &lbfgs_opts,
    );
    let u_mode = if map_res.f.is_finite() {
        map_res.x
    } else {
        u_init
    };

    let h_u = hessian_fg(&|u| target.potential_and_grad(u), &u_mode, 1e-5, None);
    let mass = MassMatrix::from_hessian(&h_u);

    // Run all chains in parallel via rayon.
    let outcomes: Vec<ChainOutcome> = (0..opts.n_chains)
        .into_par_iter()
        .map(|cid| run_single_chain(&target, &mass, &u_mode, opts, cid))
        .collect();

    let chain_acceptance_rates: Vec<f64> = outcomes.iter().map(|o| o.acceptance_rate).collect();
    let acceptance_rate = chain_acceptance_rates.iter().sum::<f64>() / (opts.n_chains as f64);
    let n_divergences: usize = outcomes.iter().map(|o| o.n_divergences).sum();
    let adapted_step_size =
        outcomes.iter().map(|o| o.adapted_step_size).sum::<f64>() / (opts.n_chains as f64);

    // Compute per-parameter summaries, rank-normalized split-Rhat, bulk ESS, and tail ESS (`TOY-22`).
    let mut param_summaries = Vec::with_capacity(d);
    let mut max_split_rhat = 0.0_f64;
    let mut min_ess = f64::INFINITY;
    let mut min_ess_tail = f64::INFINITY;
    let mut poi_chains = Vec::with_capacity(opts.n_chains);

    for (j, &param_idx) in active.iter().enumerate() {
        let per_chain: Vec<Vec<f64>> = outcomes.iter().map(|o| o.samples[j].clone()).collect();
        if j == 0 {
            poi_chains = per_chain.clone();
        }
        let (rhat, ess) = split_rhat_and_ess(&per_chain);
        let ess_t = tail_ess(&per_chain);
        if !rhat.is_finite() {
            max_split_rhat = f64::NAN;
        } else if max_split_rhat.is_finite() && rhat > max_split_rhat {
            max_split_rhat = rhat;
        }
        if ess.is_finite() && ess < min_ess {
            min_ess = ess;
        }
        if ess_t.is_finite() && ess_t < min_ess_tail {
            min_ess_tail = ess_t;
        }
        let mut pooled: Vec<f64> = Vec::with_capacity(opts.n_chains * opts.n_samples);
        for ch in &per_chain {
            pooled.extend_from_slice(ch);
        }
        let (mean, std) = mean_and_std(&pooled);
        pooled.sort_by(f64::total_cmp);
        param_summaries.push(ParamMcmcSummary {
            name: model.names[param_idx].clone(),
            mean,
            std,
            median: quantile_sorted(&pooled, 0.5),
            q025: quantile_sorted(&pooled, 0.025),
            q16: quantile_sorted(&pooled, 0.16),
            q84: quantile_sorted(&pooled, 0.84),
            q975: quantile_sorted(&pooled, 0.975),
            split_rhat: rhat,
            ess,
            ess_tail: ess_t,
        });
    }

    // Primary POI pooled quantile & credible interval.
    let mut poi_pooled: Vec<f64> = Vec::with_capacity(opts.n_chains * opts.n_samples);
    for ch in &poi_chains {
        poi_pooled.extend_from_slice(ch);
    }
    poi_pooled.sort_by(f64::total_cmp);
    let q_fn = |q: f64| quantile_sorted(&poi_pooled, q);
    let (lower, upper) = interval_from_quantile(opts.interval, opts.cl, opts.r_min, &q_fn);

    let poi_summary = &param_summaries[0];
    let total_samples = opts.n_chains * opts.n_samples;

    // Quantile Monte Carlo standard error derived from quantile-specific ESS (`TOY-22`, Vehtari et al. 2021):
    //   MCSE(q_p) = sqrt(p * (1 - p) / ESS_q) / f_hat(q_p)
    // avoiding the noisy 8-half-chain scatter where high-ESS HMC could quote a larger error than low-ESS MH.
    let limit_err = if acceptance_rate <= 0.0
        || !poi_summary.split_rhat.is_finite()
        || poi_summary.ess <= 0.0
    {
        f64::NAN
    } else {
        let target_p = match opts.interval {
            IntervalKind::UpperLimit => opts.cl,
            IntervalKind::Central => 0.5 * (1.0 + opts.cl),
            IntervalKind::ShortestHpd => {
                // Empirical CDF position of the HPD upper endpoint.
                let pos = poi_pooled.partition_point(|&v| v <= upper);
                (pos as f64 / (poi_pooled.len().max(1) as f64)).clamp(1e-4, 1.0 - 1e-4)
            }
        };
        let ess_q = quantile_ess(&poi_chains, target_p);
        let eff_n = if ess_q > 1.0 && ess_q.is_finite() {
            ess_q
        } else if poi_summary.ess_tail > 1.0 && poi_summary.ess_tail.is_finite() {
            poi_summary.ess_tail
        } else {
            poi_summary.ess.max(1.0)
        };
        let sigma_p = (target_p * (1.0 - target_p) / eff_n).sqrt();
        let dp = sigma_p
            .max(0.015_f64.min(0.4 * (1.0 - target_p)).min(0.4 * target_p))
            .max(1e-4);
        let q_lo = (target_p - dp).max(0.0);
        let q_hi = (target_p + dp).min(1.0);
        let span_p = (q_hi - q_lo).max(1e-6);
        let dr = (q_fn(q_hi) - q_fn(q_lo)).abs();
        let mcse = (sigma_p * dr / span_p).max(0.0);
        if mcse > 0.0 && mcse.is_finite() {
            mcse
        } else {
            (poi_summary.std / eff_n.sqrt()).max(0.0)
        }
    };

    let mut warnings = Vec::new();
    if !max_split_rhat.is_finite() || max_split_rhat > 1.01 {
        warnings.push(format!(
            "elevated rank-normalized split-Rhat (max = {:.4} > 1.01); increase burn_in or n_samples",
            max_split_rhat
        ));
    }
    let ess_floor = 100.0 * (opts.n_chains as f64);
    if !min_ess.is_finite() || min_ess < ess_floor {
        warnings.push(format!(
            "low bulk ESS (min_ess = {:.1} < {:.0}); increase n_samples",
            min_ess, ess_floor
        ));
    }
    let tail_floor = 50.0 * (opts.n_chains as f64);
    if !min_ess_tail.is_finite() || min_ess_tail < tail_floor {
        warnings.push(format!(
            "low tail ESS (min_ess_tail = {:.1} < {:.0}); quantile uncertainty may be noisy",
            min_ess_tail, tail_floor
        ));
    }
    if n_divergences > 0 {
        warnings.push(format!(
            "{n_divergences} divergent HMC transition(s) observed after warmup"
        ));
    }

    log(&format!(
        "MarkovChainMC ({}, {}, {}x{} draws): [{:.5}, {:.5}] +/- {:.5} @ {:.1}% CL | split-Rhat = {:.4}, ESS(bulk/tail) = {:.0}/{:.0}, acc = {:.1}%, div = {}",
        opts.proposal.as_str(),
        opts.prior.as_str(),
        opts.n_chains,
        opts.n_samples,
        lower,
        upper,
        limit_err,
        opts.cl * 100.0,
        poi_summary.split_rhat,
        poi_summary.ess,
        poi_summary.ess_tail,
        acceptance_rate * 100.0,
        n_divergences
    ));

    Ok(McmcResult {
        poi: poi_name,
        cl: opts.cl,
        prior: opts.prior,
        interval_kind: opts.interval,
        proposal: opts.proposal,
        lower,
        upper,
        limit_err,
        posterior_mean: poi_summary.mean,
        posterior_median: poi_summary.median,
        posterior_std: poi_summary.std,
        split_rhat: poi_summary.split_rhat,
        max_split_rhat,
        ess: poi_summary.ess,
        min_ess,
        ess_tail: poi_summary.ess_tail,
        min_ess_tail,
        warnings,
        acceptance_rate,
        chain_acceptance_rates,
        n_chains: opts.n_chains,
        n_samples_per_chain: opts.n_samples,
        burn_in: opts.burn_in,
        total_samples,
        n_divergences,
        adapted_step_size,
        param_summaries,
        poi_chains,
    })
}
