//! Averages over the discrete combinations, weighted by their penalized NLL or by their evidence.

use std::collections::HashMap;

use rayon::prelude::*;
use serde_json::{json, Map, Value};

use super::evidence::laplace_evidence;
use super::{merge_fixed, poi_and_error, DiscreteModel, ModelAveragingMethod, ParameterPrior};
use crate::fit::FitResult;
use crate::parametric::{fit_parametric_with, FreeNll, ParametricFitOptions, ParametricModel};

impl ModelAveragingMethod {
    /// Canonical lowercase identifier for logs and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PenalizedProfile => "penalized_profile",
            Self::Aic => "aic",
            Self::LaplaceEvidence => "laplace_evidence",
        }
    }
}

impl ParameterPrior {
    /// ln of the density at `x`, and a description.
    fn log_density(&self, x: f64, name: &str) -> Result<(f64, String), String> {
        match *self {
            Self::UniformBox { lo, hi } => {
                if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                    return Err(format!(
                        "LaplacePriorSpec: UniformBox for '{name}' requires finite lo < hi, got [{lo}, {hi}]"
                    ));
                }
                let width = hi - lo;
                let tolerance = 1e-9 * width.max(1.0);
                let log_density = if x < lo - tolerance || x > hi + tolerance {
                    f64::NEG_INFINITY
                } else {
                    -width.ln()
                };
                Ok((log_density, format!("Uniform([{lo:.6}, {hi:.6}])")))
            }
            Self::Gaussian { mean, sigma } => {
                if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                    return Err(format!(
                        "LaplacePriorSpec: Gaussian prior for '{name}' requires finite mean and sigma > 0, got mean={mean}, sigma={sigma}"
                    ));
                }
                let pull = (x - mean) / sigma;
                let log_norm = -0.5 * (2.0 * std::f64::consts::PI).ln() - sigma.ln();
                Ok((
                    log_norm - 0.5 * pull * pull,
                    format!("Normal({mean:.6}, {sigma:.6}^2)"),
                ))
            }
        }
    }
}

/// Explicit prior specification for [`ModelAveragingMethod::LaplaceEvidence`] (`PAR-07`).
///
/// By default (`default_box_uniform = true`), every free parameter without an explicit override in
/// `param_priors` receives a uniform prior over its declared finite box `[lo, hi]` from
/// `DiscreteModel::base.bounds` ($\ln\pi = -\sum_j \ln(\mathrm{hi}_j - \mathrm{lo}_j)$). Any free
/// parameter with an unbounded limit (`±inf`) and no override in `param_priors` returns an explicit
/// error rather than silently assuming an improper/hidden prior.
#[derive(Debug, Clone, PartialEq)]
pub struct LaplacePriorSpec {
    /// When `true` (default), free parameters not present in `param_priors` use a uniform prior
    /// over their finite box `[lo, hi]` declared on the model.
    pub default_box_uniform: bool,
    /// Optional explicit per-parameter prior overrides keyed by parameter name.
    pub param_priors: HashMap<String, ParameterPrior>,
    /// Optional explicit prior probabilities $P(M_m)$ over discrete combinations (`None` = uniform
    /// prior $P(M_m) = 1 / M$ across all active combinations).
    pub model_prior_weights: Option<Vec<(Vec<usize>, f64)>>,
    /// When `true` (default), integrates over ALL free active parameters of candidate $m$ (shared
    /// + candidate-exclusive); when `false`, integrates only over candidate-exclusive `own_params`.
    pub include_shared_params: bool,
}

impl Default for LaplacePriorSpec {
    fn default() -> Self {
        Self {
            default_box_uniform: true,
            param_priors: HashMap::new(),
            model_prior_weights: None,
            include_shared_params: true,
        }
    }
}

impl LaplacePriorSpec {
    /// Attach an explicit prior for parameter `name`.
    pub fn with_param_prior(mut self, name: impl Into<String>, prior: ParameterPrior) -> Self {
        self.param_priors.insert(name.into(), prior);
        self
    }

    /// Set explicit prior probabilities over discrete combinations.
    pub fn with_model_priors(mut self, weights: Vec<(Vec<usize>, f64)>) -> Self {
        self.model_prior_weights = Some(weights);
        self
    }

    /// Control whether shared free parameters are included in the Laplace marginal integral.
    pub fn with_include_shared_params(mut self, include: bool) -> Self {
        self.include_shared_params = include;
        self
    }

    /// The prior probabilities of the combinations.
    fn model_priors(&self, combos: &[Vec<usize>]) -> Result<Vec<f64>, String> {
        let error = |why: String| Err(format!("model_average_discrete: {why}"));
        let Some(given) = &self.model_prior_weights else {
            return Ok(vec![1.0 / combos.len() as f64; combos.len()]);
        };
        let mut weights = Vec::with_capacity(combos.len());
        for combo in combos {
            let Some((_, weight)) = given.iter().find(|(c, _)| c == combo) else {
                return error(format!(
                    "model_prior_weights missing active combination {combo:?}"
                ));
            };
            if !weight.is_finite() || *weight < 0.0 {
                return error(format!(
                    "invalid model prior weight {weight} for combination {combo:?}"
                ));
            }
            weights.push(*weight);
        }
        let sum: f64 = weights.iter().sum();
        if !sum.is_finite() || sum <= 0.0 {
            return error("model_prior_weights must have positive sum".into());
        }
        Ok(weights.into_iter().map(|weight| weight / sum).collect())
    }

    /// The prior of a parameter, by default uniform within its bounds. There are no hidden priors (`PAR-07`): without
    /// bounds one must be given.
    fn prior(&self, name: &str, (lo, hi): (f64, f64)) -> Result<ParameterPrior, String> {
        if let Some(given) = self.param_priors.get(name) {
            return Ok(given.clone());
        }
        let error = |why: String| Err(format!("model_average_discrete(LaplaceEvidence): {why}"));
        if !self.default_box_uniform {
            return error(format!(
                "default_box_uniform=false and no explicit prior provided for free parameter '{name}'"
            ));
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return error(format!(
                "free parameter '{name}' has non-finite or degenerate bounds [{lo}, {hi}] and no explicit entry in LaplacePriorSpec::param_priors; supply finite bounds or an explicit ParameterPrior (no hidden priors, PAR-07)"
            ));
        }
        Ok(ParameterPrior::UniformBox { lo, hi })
    }
}

/// Per-combination marginal-likelihood evidence and posterior weight record produced by
/// [`model_average_discrete`].
#[derive(Debug, Clone)]
pub struct CandidateEvidence {
    /// Active discrete combination indices.
    pub combo: Vec<usize>,
    /// Candidate PDF names per slot.
    pub labels: Vec<String>,
    /// Unpenalized best-fit NLL $\mathrm{NLL}_m(\hat{\theta}_m)$.
    pub raw_nll: f64,
    /// Discrete profiling AIC penalty $\sum_s c_s N_{\text{param}, s, k_s}$.
    pub penalty: f64,
    /// Penalized NLL `raw_nll + penalty`.
    pub penalized_nll: f64,
    /// Dimension $d_m$ of the integrated free parameter space for candidate $m$.
    pub n_free_params: usize,
    /// $\ln\det H_m(\hat{\theta}_m)$ from Cholesky / symmetric eigendecomposition (`NaN` if not PD).
    pub log_det_hessian: f64,
    /// Explicit parameter prior log-density $\ln \pi_m(\hat{\theta}_m)$.
    pub log_prior: f64,
    /// Explicit discrete model prior $\ln P(M_m)$.
    pub log_model_prior: f64,
    /// Laplace log-evidence:
    /// $\ln Z_m = -\mathrm{NLL}_m(\hat{\theta}_m) + \frac{d_m}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_m(\hat{\theta}_m) + \ln \pi_m(\hat{\theta}_m)$.
    pub log_evidence: f64,
    /// Unnormalized log posterior $\ln Z_m + \ln P(M_m)$.
    pub log_posterior_unnorm: f64,
    /// Normalized Laplace posterior model probability $w_m^{\mathrm{Laplace}}$.
    pub weight_laplace: f64,
    /// Normalized true Akaike Information Criterion (AIC, $c = 1.0$) weight $w_m^{\mathrm{AIC}}$.
    pub weight_aic: f64,
    /// Normalized penalized profile-NLL (Combine `PVAL`, configured slot `correction`, default $c = 0.5$) weight.
    pub weight_penalized: f64,
    /// Primary POI MLE $\hat{\mu}_m$ under candidate $m$.
    pub poi_estimate: f64,
    /// Within-model primary POI variance $\sigma_{\hat{\mu}, m}^2$ under candidate $m$.
    pub poi_variance: f64,
    /// `true` iff the box-scaled Hessian $D H_m D$ was strictly positive definite and well-conditioned
    /// ($\lambda_{\min}/\lambda_{\max} \ge 10^{-10}$, `REV-13`).
    pub hessian_positive_definite: bool,
    /// `true` iff any integrated free parameter of candidate $m$ sits on a finite box bound (`REV-13`).
    pub at_bound: bool,
    /// Log box-truncation probability $\ln P_{\mathrm{box}} = \ln P[\mathcal{N}(\theta^*, H^{-1}) \in B] \le 0$
    /// (`NaN` for non-Laplace methods, `REV-13`).
    pub log_box_prob: f64,
    /// Whether candidate $m$'s continuous fit converged.
    pub converged: bool,
    /// Explicit per-parameter prior descriptions `(param_name, prior_spec)` (`PAR-07`).
    pub prior_terms: Vec<(String, String)>,
}

impl CandidateEvidence {
    /// How warnings call it.
    fn tag(&self) -> String {
        format!("candidate {:?} [{}]", self.combo, self.labels.join(" / "))
    }
}

/// Complete model-averaging output from [`model_average_discrete`] (`PAR-07`, `PAR-08`, `REV-13`, `REV-25`),
/// including normalized posterior probabilities, combined BMA POI estimate, and Law-of-Total-Variance
/// decomposition (`within + between`).
#[derive(Debug, Clone)]
pub struct ModelAveragingResult {
    /// Weighting method selected (`PenalizedProfile`, `Aic`, or `LaplaceEvidence`).
    pub method: ModelAveragingMethod,
    /// Primary POI name averaged across candidates.
    pub poi_name: String,
    /// `true` when all active combinations were evaluated exhaustively without boundary/weak-curvature
    /// approximation or singular-Hessian exclusions (`REV-13`).
    pub is_exact: bool,
    /// Per-combination evidence and fit summaries in deterministic lexicographic order.
    pub candidates: Vec<CandidateEvidence>,
    /// Normalized model probabilities `(combo, weight)` for the selected `method`.
    pub weights: Vec<(Vec<usize>, f64)>,
    /// Explicitly labelled true Akaike weights `(combo, weight)` ($c = 1.0$, `REV-25`).
    pub aic_weights: Vec<(Vec<usize>, f64)>,
    /// Explicitly labelled penalized profile-NLL weights `(combo, weight)` (Combine `PVAL`,
    /// using each slot's configured `correction`, default $c = 0.5$, `REV-25`).
    pub penalized_weights: Vec<(Vec<usize>, f64)>,
    /// Laplace marginal-likelihood posterior weights `(combo, weight)` (populated for
    /// `LaplaceEvidence`; empty when `method != ModelAveragingMethod::LaplaceEvidence`).
    pub laplace_weights: Vec<(Vec<usize>, f64)>,
    /// Log total marginal evidence $\ln \sum_m P(M_m) Z_m$ (or `-free_energy` for `PenalizedProfile`/`Aic`).
    pub log_total_evidence: f64,
    /// Effective free energy `-log_total_evidence`.
    pub free_energy: f64,
    /// Combined model-averaged POI estimate $\bar{\mu} = \sum_m w_m \hat{\mu}_m$.
    pub bma_poi_estimate: f64,
    /// Within-model variance $V_{\mathrm{within}} = \sum_m w_m \sigma_{\hat{\mu}, m}^2$.
    pub bma_within_variance: f64,
    /// Between-model variance $V_{\mathrm{between}} = \sum_m w_m (\hat{\mu}_m - \bar{\mu})^2$.
    pub bma_between_variance: f64,
    /// Total BMA variance $V_{\mathrm{total}} = V_{\mathrm{within}} + V_{\mathrm{between}}$.
    pub bma_total_variance: f64,
    /// Total BMA POI uncertainty $\sqrt{V_{\mathrm{total}}}$.
    pub bma_poi_err: f64,
    /// Diagnostic warnings (e.g., singular/ill-conditioned Hessians excluded, active bounds, or
    /// weak-parameter box truncation in Laplace evidence).
    pub warnings: Vec<String>,
}

impl ModelAveragingResult {
    /// Serialize this model-averaging result to RFC 8259 compliant JSON [`Value`]; numbers that are not finite are null.
    pub fn to_json(&self) -> Value {
        let candidate = |c: &CandidateEvidence| {
            let priors = c.prior_terms.iter();
            let priors: Map<String, Value> = priors.map(|(k, v)| (k.clone(), json!(v))).collect();
            json!({
                "combo": c.combo,
                "labels": c.labels,
                "raw_nll": c.raw_nll,
                "penalty": c.penalty,
                "penalized_nll": c.penalized_nll,
                "n_free_params": c.n_free_params,
                "log_det_hessian": c.log_det_hessian,
                "log_prior": c.log_prior,
                "log_model_prior": c.log_model_prior,
                "log_evidence": c.log_evidence,
                "log_box_prob": c.log_box_prob,
                "weight_laplace": c.weight_laplace,
                "weight_aic": c.weight_aic,
                "weight_penalized": c.weight_penalized,
                "poi_estimate": c.poi_estimate,
                "poi_variance": c.poi_variance,
                "hessian_positive_definite": c.hessian_positive_definite,
                "at_bound": c.at_bound,
                "converged": c.converged,
                "priors": priors,
            })
        };
        json!({
            "method": self.method.as_str(),
            "poi_name": self.poi_name,
            "is_exact": self.is_exact,
            "log_total_evidence": self.log_total_evidence,
            "free_energy": self.free_energy,
            "bma_poi_estimate": self.bma_poi_estimate,
            "bma_within_variance": self.bma_within_variance,
            "bma_between_variance": self.bma_between_variance,
            "bma_total_variance": self.bma_total_variance,
            "bma_poi_err": self.bma_poi_err,
            "warnings": self.warnings,
            "candidates": self.candidates.iter().map(candidate).collect::<Vec<_>>(),
        })
    }
}

/// Weights proportional to exp(-nll) with the sum 1, and -ln of the sum of exp(-nll). Values that are not finite have
/// the weight 0; if all are, so have all, and the sum is NaN.
pub(super) fn model_weights(nlls: &[f64]) -> (Vec<f64>, f64) {
    let finite = nlls.iter().copied().filter(|nll| nll.is_finite());
    let lowest = finite.fold(f64::INFINITY, f64::min);
    if !lowest.is_finite() {
        return (vec![0.0; nlls.len()], f64::NAN);
    }
    let relative = |&nll: &f64| {
        if nll.is_finite() {
            (-(nll - lowest)).exp()
        } else {
            0.0
        }
    };
    let relative: Vec<f64> = nlls.iter().map(relative).collect();
    let sum: f64 = relative.iter().sum();
    let weights = relative.into_iter().map(|weight| weight / sum).collect();
    (weights, lowest - sum.ln())
}

/// What a combination contributes to an average.
struct Contribution {
    evidence: CandidateEvidence,
    /// NLL plus the number of parameters.
    aic_nll: f64,
    is_exact: bool,
    warnings: Vec<String>,
}

/// An average to be made.
struct Averaging<'a> {
    model: &'a DiscreteModel,
    fixed: &'a [(String, f64)],
    method: ModelAveragingMethod,
    priors: &'a LaplacePriorSpec,
    fit_options: ParametricFitOptions,
    poi: usize,
}

impl Averaging<'_> {
    /// Fit a combination with the prior probability `prior`.
    fn contribution(&self, combo: &[usize], prior: f64) -> Result<Contribution, String> {
        let (model, inactive, penalty) = self.model.materialize(combo)?;
        let fixed = merge_fixed(self.fixed, &inactive);
        let fit = fit_parametric_with(&model, &fixed, None, &self.fit_options, &crate::quiet)?;
        let penalized = |penalty: f64| {
            if fit.nll.is_finite() {
                fit.nll + penalty
            } else {
                f64::INFINITY
            }
        };
        let mask = self.model.constant_mask();
        let slots = self.model.slots.iter().zip(combo);
        let n_params = slots.map(|(slot, &i)| slot.effective_n_params(i, &mask));

        let poi_name = &model.names[self.poi];
        let fixed_poi = self.fixed.iter().find(|(name, _)| name == poi_name);
        let (poi_estimate, poi_variance) = if let Some((_, value)) = fixed_poi {
            (*value, 0.0)
        } else if let Some((value, error)) = poi_and_error(&fit, poi_name, self.poi) {
            (value, error * error)
        } else {
            (fit.point[self.poi], f64::NAN)
        };
        let mut contribution = Contribution {
            aic_nll: penalized(n_params.sum()),
            is_exact: true,
            warnings: Vec::new(),
            evidence: CandidateEvidence {
                combo: combo.to_vec(),
                labels: self.model.combo_names(combo),
                raw_nll: fit.nll,
                penalty,
                penalized_nll: penalized(penalty),
                n_free_params: fit.names.len(),
                log_det_hessian: f64::NAN,
                log_prior: f64::NAN,
                log_model_prior: prior.ln(),
                log_evidence: f64::NAN,
                log_posterior_unnorm: f64::NAN,
                weight_laplace: f64::NAN,
                weight_aic: 0.0,
                weight_penalized: 0.0,
                poi_estimate,
                poi_variance,
                hessian_positive_definite: fit.converged,
                at_bound: false,
                log_box_prob: f64::NAN,
                converged: fit.converged,
                prior_terms: Vec::new(),
            },
        };
        if self.method == ModelAveragingMethod::LaplaceEvidence {
            self.integrate(&model, fit, &mut contribution)?;
        }
        Ok(contribution)
    }

    /// Integrate the likelihood over the free parameters of a fitted combination, or over those of its candidates only.
    fn integrate(
        &self,
        model: &ParametricModel,
        fit: FitResult,
        contribution: &mut Contribution,
    ) -> Result<(), String> {
        let evidence = &mut contribution.evidence;
        let is_own = |k: &usize| {
            let mut slots = self.model.slots.iter().zip(&evidence.combo);
            slots.any(|(slot, &i)| slot.candidates[i].own_params.contains(k))
        };
        let free = fit.names.iter().filter_map(|name| model.index(name));
        let free: Vec<usize> = free
            .filter(|k| self.priors.include_shared_params || is_own(k))
            .collect();
        let x: Vec<f64> = free.iter().map(|&k| fit.point[k]).collect();
        let mut priors = Vec::with_capacity(free.len());
        evidence.log_prior = 0.0;
        for (&k, &x) in free.iter().zip(&x) {
            let name = &model.names[k];
            let prior = self.priors.prior(name, model.bounds[k])?;
            let (log_density, description) = prior.log_density(x, name)?;
            evidence.log_prior += log_density;
            evidence.prior_terms.push((name.clone(), description));
            priors.push(prior);
        }
        evidence.n_free_params = free.len();

        let nll = FreeNll::new(model, ParametricModel::nll_and_grad, fit.point, free);
        let integral = if fit.nll.is_finite() {
            laplace_evidence(&nll, &x, fit.nll, &priors)
        } else {
            Err("excluded from Laplace evidence (non-finite NLL)".into())
        };
        evidence.hessian_positive_definite = integral.is_ok();
        let warnings = match integral {
            Ok(integral) => {
                evidence.log_det_hessian = integral.log_det_hessian;
                evidence.log_box_prob = integral.log_box_probability;
                evidence.at_bound = integral.at_bound;
                if integral.log_evidence.is_finite() {
                    evidence.log_evidence = integral.log_evidence;
                }
                let log_posterior = integral.log_evidence + evidence.log_model_prior;
                if log_posterior.is_finite() {
                    evidence.log_posterior_unnorm = log_posterior;
                }
                contribution.is_exact = integral.is_exact;
                integral.warnings
            }
            Err(why) => {
                contribution.is_exact = false;
                vec![why]
            }
        };
        let tag = evidence.tag();
        let tagged = warnings.into_iter().map(|why| format!("{tag}: {why}"));
        contribution.warnings.extend(tagged);
        Ok(())
    }
}

/// Perform discrete model averaging over all active combinations of `model` using:
/// - [`ModelAveragingMethod::PenalizedProfile`]: Combine's `PVAL` penalized profile-NLL weights
///   using each slot's configured `correction` (default $c = 0.5$);
/// - [`ModelAveragingMethod::Aic`]: true Akaike Information Criterion weights ($c = 1.0$);
/// - [`ModelAveragingMethod::LaplaceEvidence`]: box-integrated Laplace marginal-likelihood evidence
///   with box-scaled Hessian conditioning checks, boundary truncation, and explicit priors
///   (`PAR-07`, `PAR-08`, `REV-13`, `REV-25`).
pub fn model_average_discrete(
    model: &DiscreteModel,
    fixed: &[(String, f64)],
    method: ModelAveragingMethod,
    prior_spec: &LaplacePriorSpec,
    fit_opts: &ParametricFitOptions,
    log: &dyn Fn(&str),
) -> Result<ModelAveragingResult, String> {
    model.validate()?;
    let poi = model.base.primary_poi()?;
    let combos = model.enumerate_combinations();
    let model_priors = prior_spec.model_priors(&combos)?;
    let averaging = Averaging {
        model,
        fixed,
        method,
        priors: prior_spec,
        fit_options: ParametricFitOptions {
            compute_covariance: true,
            ..*fit_opts
        },
        poi,
    };
    let contributions: Vec<Result<Contribution, String>> = combos
        .par_iter()
        .zip(&model_priors)
        .map(|(combo, prior)| averaging.contribution(combo, *prior))
        .collect();
    let contributions = contributions
        .into_iter()
        .collect::<Result<Vec<_>, String>>()?;

    let aic_nlls: Vec<f64> = contributions.iter().map(|c| c.aic_nll).collect();
    let mut is_exact = contributions.iter().all(|c| c.is_exact);
    let mut warnings = Vec::new();
    let mut candidates = Vec::with_capacity(combos.len());
    for contribution in contributions {
        warnings.extend(contribution.warnings);
        candidates.push(contribution.evidence);
    }
    let penalized_nlls: Vec<f64> = candidates.iter().map(|c| c.penalized_nll).collect();
    let (penalized_weights, penalized_energy) = model_weights(&penalized_nlls);
    let (aic_weights, aic_energy) = model_weights(&aic_nlls);
    for (i, candidate) in candidates.iter_mut().enumerate() {
        candidate.weight_penalized = penalized_weights[i];
        candidate.weight_aic = aic_weights[i];
    }
    let mut laplace_weights = Vec::new();
    let (weights, free_energy) = match method {
        ModelAveragingMethod::PenalizedProfile => (penalized_weights.clone(), penalized_energy),
        ModelAveragingMethod::Aic => (aic_weights.clone(), aic_energy),
        ModelAveragingMethod::LaplaceEvidence => {
            for c in candidates
                .iter()
                .filter(|c| !c.log_posterior_unnorm.is_finite())
            {
                is_exact = false;
                let tag = c.tag();
                if !warnings.iter().any(|w: &String| w.starts_with(&tag)) {
                    warnings.push(format!(
                        "{tag} excluded from Laplace evidence (converged={}, hessian_pd={}, logZ={:.4})",
                        c.converged, c.hessian_positive_definite, c.log_evidence
                    ));
                }
            }
            let nlls: Vec<f64> = candidates.iter().map(|c| -c.log_posterior_unnorm).collect();
            let (weights, energy) = model_weights(&nlls);
            if !energy.is_finite() {
                return Err(
                    "model_average_discrete(LaplaceEvidence): no candidate had a finite positive-definite Laplace log-evidence"
                        .into(),
                );
            }
            for (candidate, weight) in candidates.iter_mut().zip(&weights) {
                candidate.weight_laplace = *weight;
            }
            laplace_weights.clone_from(&weights);
            (weights, energy)
        }
    };

    // The law of total variance, over the candidates with an estimate.
    let weighted = || weights.iter().zip(&candidates);
    let with_estimate: Vec<(&f64, &CandidateEvidence)> = weighted()
        .filter(|(w, c)| **w > 0.0 && c.poi_estimate.is_finite())
        .collect();
    let sum: f64 = with_estimate.iter().map(|(w, _)| *w).sum();
    let average = |value: &dyn Fn(&CandidateEvidence) -> f64| -> f64 {
        if with_estimate.is_empty() {
            return f64::NAN;
        }
        let terms = with_estimate.iter().map(|(w, c)| (*w / sum) * value(c));
        terms.sum()
    };
    let poi_estimate = average(&|c| c.poi_estimate);
    let between = average(&|c| (c.poi_estimate - poi_estimate).powi(2));
    let has_variance = |c: &CandidateEvidence| c.poi_variance.is_finite() && c.poi_variance >= 0.0;
    let within = if weighted().all(|(w, c)| *w <= 1e-12 || has_variance(c)) {
        average(&|c| if has_variance(c) { c.poi_variance } else { 0.0 })
    } else {
        f64::NAN
    };
    let total = within + between;

    let poi_name = model.base.names[poi].clone();
    log(&format!(
        "discrete model-averaging ({}): {poi_name} = {poi_estimate:.5} +/- {:.5} (V_within={within:.5}, V_between={between:.5}, logZ={:.5})",
        method.as_str(),
        total.sqrt(),
        -free_energy
    ));
    let of_combos = |weights: Vec<f64>| combos.iter().cloned().zip(weights).collect();
    Ok(ModelAveragingResult {
        method,
        poi_name,
        is_exact,
        weights: of_combos(weights),
        candidates,
        aic_weights: of_combos(aic_weights),
        penalized_weights: of_combos(penalized_weights),
        laplace_weights: of_combos(laplace_weights),
        log_total_evidence: -free_energy,
        free_energy,
        bma_poi_estimate: poi_estimate,
        bma_within_variance: within,
        bma_between_variance: between,
        bma_total_variance: total,
        bma_poi_err: total.sqrt(),
        warnings,
    })
}
