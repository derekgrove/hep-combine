//! The Laplace approximation of a marginal likelihood within the bounds of the parameters (`REV-13`).

use std::f64::consts::PI;

use nalgebra::{Cholesky, DMatrix, DVector, Dyn};
use rayon::prelude::*;

use super::box_probability::{log_box_probability, log_mean_exp, Conditionals};
use super::ParameterPrior;
use crate::equilibrated::selected;
use crate::fit::hessian_fg;
use crate::parametric::FreeNll;
use crate::toys::sobol_u32;

/// Minimum allowed eigenvalue ratio $\lambda_{\min}/\lambda_{\max}$ of the box-scaled Hessian
/// $D H D$ for Laplace evidence (`REV-13`); candidates below this threshold have a flat or
/// unidentified direction and are rejected rather than credited with a diverging Gaussian volume.
const MIN_EIGENVALUE_RATIO: f64 = 1e-10;
/// Outward pull threshold (in marginal posterior standard deviations) above which an active
/// box bound switches from the truncated-Gaussian integral to the first-order asymptotic boundary
/// expansion (`REV-13`).
const ASYMPTOTIC_PULL: f64 = 8.0;
/// Points of the Sobol net for [`refined_log_evidence`].
const SOBOL_POINTS: usize = 8_192;
/// The net is wider than the posterior by this factor: with tails above those of the posterior the weights are bounded.
const PROPOSAL_SCALE: f64 = 1.25;

pub(super) struct Evidence {
    pub log_evidence: f64,
    /// ln det of the Hessian of the NLL.
    pub log_det_hessian: f64,
    /// ln of the probability of the approximation within the bounds.
    pub log_box_probability: f64,
    pub at_bound: bool,
    /// Whether the approximation is good: no parameter on a bound, or hardly constrained within its bounds.
    pub is_exact: bool,
    pub warnings: Vec<String>,
}

/// A prior density as a factor exp(`log_norm` - `precision` (x - `mean`)^2 / 2) of the integrand within `bounds`.
struct PriorFactor {
    bounds: (f64, f64),
    /// The unit in which the curvature is compared with that of the other parameters.
    scale: f64,
    precision: f64,
    mean: f64,
    log_norm: f64,
}

impl PriorFactor {
    /// `fit_bounds` are those of the parameter, which a Gaussian prior leaves as they are.
    fn new(prior: &ParameterPrior, fit_bounds: (f64, f64)) -> Self {
        match *prior {
            ParameterPrior::UniformBox { lo, hi } => Self {
                bounds: (lo, hi),
                scale: hi - lo,
                precision: 0.0,
                mean: 0.0,
                log_norm: -(hi - lo).ln(),
            },
            ParameterPrior::Gaussian { mean, sigma } => {
                let width = fit_bounds.1 - fit_bounds.0;
                Self {
                    bounds: fit_bounds,
                    scale: if width > 0.0 { sigma.min(width) } else { sigma },
                    precision: 1.0 / (sigma * sigma),
                    mean,
                    log_norm: -0.5 * (2.0 * PI).ln() - sigma.ln(),
                }
            }
        }
    }

    /// -ln of the factor without its norm.
    fn penalty(&self, x: f64) -> f64 {
        let distance = x - self.mean;
        0.5 * self.precision * distance * distance
    }
}

/// ln det M of a positive definite M.
fn log_determinant(factor: &Cholesky<f64, Dyn>) -> f64 {
    let pivots = factor.l_dirty().diagonal();
    pivots.iter().fold(0.0, |sum, pivot| sum + 2.0 * pivot.ln())
}

/// A quadratic function around its minimum.
struct Quadratic {
    minimum: f64,
    at: Vec<f64>,
    /// The inverse of the Hessian.
    covariance: DMatrix<f64>,
    log_det_hessian: f64,
}

impl Quadratic {
    /// From value, gradient and Hessian at `x`. `None` if the Hessian is not positive definite.
    fn new(
        x: DVector<f64>,
        value: f64,
        gradient: DVector<f64>,
        hessian: DMatrix<f64>,
    ) -> Option<Self> {
        let factor = hessian.cholesky()?;
        let covariance = factor.inverse();
        let step = factor.solve(&gradient);
        Some(Self {
            minimum: value - 0.5 * gradient.dot(&step),
            at: (x - step).as_slice().to_vec(),
            covariance: (&covariance + covariance.transpose()) * 0.5,
            log_det_hessian: log_determinant(&factor),
        })
    }
}

/// Importance sampling of the posterior in the box, where it can differ much from its quadratic approximation `at`
/// (`REV-13` / Q4): the logarithm of the integral and the effective number of points.
///
/// Uses a centered $N = 2^{13} = 8192$ base-2 Sobol net (exact 1D midpoint stratification in every
/// coordinate and low-discrepancy 2D+ projections) with defensive scale inflation $\tau = 1.25$
/// and the exact identity
/// $$Z = (2\pi)^{d/2} \tau^d (\det \tilde H)^{-1/2} e^{C_\pi}\,
///       \mathbb{E}_{\mathrm{GHK}}\!\left[W_{\mathrm{GHK}}(z)\,\exp\!\left(-U(\theta) + \tfrac{1}{2}\|z\|^2\right)\right]$$
/// where $\theta = \tilde\theta^* + (\tau C) z \in B$ with $C C^\top = \tilde H^{-1}$.
fn refined_log_evidence(
    nll: &FreeNll,
    priors: &[PriorFactor],
    log_norm: f64,
    at: &Quadratic,
) -> Option<(f64, f64)> {
    let n = priors.len();
    let bounds: Vec<(f64, f64)> = priors.iter().map(|prior| prior.bounds).collect();
    let mut proposal = Conditionals::new(&at.at, &at.covariance, &bounds, true)?;
    proposal.factor *= PROPOSAL_SCALE;
    let log_term = |z: &mut Vec<f64>, s: usize| {
        let uniform = |i: usize| {
            let coordinate = f64::from(sobol_u32(s ^ (s >> 1), i));
            Some(coordinate / 4_294_967_296.0 + 0.5 / SOBOL_POINTS as f64)
        };
        let log_weight = proposal.draw(uniform, z);
        if !log_weight.is_finite() {
            return f64::NEG_INFINITY;
        }
        let x = proposal.point(z);
        let penalties = priors.iter().zip(&x).map(|(prior, &x)| prior.penalty(x));
        let nll = nll.model.nll(&nll.expand(&x));
        let posterior = penalties.fold(nll, |sum, penalty| sum + penalty);
        let square = z.iter().fold(0.0, |sum, z| sum + z * z);
        log_weight - posterior + 0.5 * square
    };
    let log_terms: Vec<f64> = (0..SOBOL_POINTS)
        .into_par_iter()
        .map_init(|| vec![0.0; n], log_term)
        .collect();
    let (log_mean, n_effective) = log_mean_exp(&log_terms)?;
    let log_evidence = 0.5 * n as f64 * (2.0 * PI).ln() + n as f64 * PROPOSAL_SCALE.ln()
        - 0.5 * at.log_det_hessian
        + log_norm
        + log_mean;
    Some((log_evidence, n_effective))
}

/// ln of the integral of likelihood times `priors` over the free parameters of `nll`, from the curvature at the best
/// fit `x` with the value `best_nll`. An error says why there is none.
pub(super) fn laplace_evidence(
    nll: &FreeNll,
    x: &[f64],
    best_nll: f64,
    priors: &[ParameterPrior],
) -> Result<Evidence, String> {
    let rejected = |why: &str| Err(format!("rejected from Laplace evidence {why}"));
    let n = x.len();
    if n == 0 {
        return Ok(Evidence {
            log_evidence: -best_nll,
            log_det_hessian: 0.0,
            log_box_probability: 0.0,
            at_bound: false,
            is_exact: true,
            warnings: Vec::new(),
        });
    }
    let name = |k: usize| &nll.model.names[nll.free[k]];
    let (_, gradient) = nll.value_and_gradient(x);
    let hessian = hessian_fg(&|x| nll.value_and_gradient(x), x, 1e-5, Some(&nll.bounds));
    if !hessian.iter().chain(&gradient).all(|v| v.is_finite()) {
        return rejected("(non-finite Hessian or gradient)");
    }
    let priors = priors.iter().zip(&nll.bounds);
    let priors: Vec<PriorFactor> = priors
        .map(|(prior, &bounds)| PriorFactor::new(prior, bounds))
        .collect();

    // The curvature in units of the widths of the priors tells whether a direction is flat.
    let in_units = DMatrix::from_fn(n, n, |r, c| {
        priors[r].scale * hessian[(r, c)] * priors[c].scale
    });
    let eigenvalues = in_units.symmetric_eigen().eigenvalues;
    if eigenvalues.iter().any(|v| !v.is_finite()) {
        return rejected("(non-finite box-scaled Hessian eigenvalue)");
    }
    let (smallest, largest) = (eigenvalues.min(), eigenvalues.max());
    let ratio = if smallest > 0.0 {
        smallest / largest
    } else {
        0.0
    };
    if ratio < MIN_EIGENVALUE_RATIO {
        return rejected(&format!(
            "— box-scaled Hessian is singular or ill-conditioned (lambda_min={smallest:.3e}, lambda_max={largest:.3e}, ratio={ratio:.3e} < {MIN_EIGENVALUE_RATIO:.0e}; flat or unidentified direction)"
        ));
    }
    let factor = hessian.clone().cholesky();
    let log_det = factor.map(|factor| log_determinant(&factor));
    let log_det_hessian = log_det.filter(|v| v.is_finite()).unwrap_or_else(|| {
        let log_det = eigenvalues.iter().fold(0.0, |sum, v| sum + v.ln());
        log_det - 2.0 * priors.iter().map(|prior| prior.scale.ln()).sum::<f64>()
    });
    if !log_det_hessian.is_finite() {
        return rejected("(non-finite log det H)");
    }

    // The quadratic approximation of the NLL and the Gaussian priors.
    let mut value = best_nll;
    let mut gradient = gradient;
    let mut curvature = hessian;
    for (k, prior) in priors.iter().enumerate() {
        value += prior.penalty(x[k]);
        gradient[k] += prior.precision * (x[k] - prior.mean);
        curvature[(k, k)] += prior.precision;
    }
    let approximation = |over: &[usize]| {
        let curvature = curvature.select_rows(over).select_columns(over);
        Quadratic::new(
            selected(x, over),
            value,
            selected(&gradient, over),
            curvature,
        )
    };
    let all: Vec<usize> = (0..n).collect();
    let Some(full) = approximation(&all) else {
        return rejected("(effective posterior Hessian Cholesky failed)");
    };
    let widths = full.covariance.diagonal().map(f64::sqrt);

    let mut warnings = Vec::new();
    let mut at_bound = false;
    // Beyond some bounds the posterior is so far out that it falls exponentially from the bound on.
    let mut beyond = Vec::new();
    for (k, prior) in priors.iter().enumerate() {
        let (lo, hi) = prior.bounds;
        let tolerance = 1e-6 * prior.scale.max(1.0);
        let on_lower = (x[k] - lo).abs() <= tolerance;
        if !on_lower && (hi - x[k]).abs() > tolerance {
            continue;
        }
        at_bound = true;
        let (side, outside, is_pushed) = if on_lower {
            ("lower", lo - full.at[k], gradient[k] > 0.0)
        } else {
            ("upper", full.at[k] - hi, gradient[k] < 0.0)
        };
        let pull = (outside / widths[k]).max(0.0);
        warnings.push(format!(
            "parameter '{}' sits on its {side} bound (x={:.6}, outward pull z={pull:.2}sigma); box-truncated Laplace evidence applied",
            name(k), x[k]
        ));
        if pull > ASYMPTOTIC_PULL && is_pushed {
            beyond.push(k);
        }
    }
    if !beyond.is_empty() {
        let names: Vec<&str> = beyond.iter().map(|&k| name(k).as_str()).collect();
        warnings.push(format!(
            "active bound(s) [{}] exceed {ASYMPTOTIC_PULL:.0}sigma outward pull; using first-order boundary asymptotic form",
            names.join(", ")
        ));
    }
    let log_beyond = beyond.iter().fold(0.0, |sum, &k| {
        let slope = gradient[k].abs();
        let decrease = slope * (priors[k].bounds.1 - priors[k].bounds.0);
        // (1 - exp(-decrease)) / slope
        sum + ((-(-decrease).exp_m1()).ln() - slope.ln())
    });
    let within: Vec<usize> = (0..n).filter(|k| !beyond.contains(k)).collect();
    let Some(inside) = approximation(&within) else {
        return rejected("(effective posterior Hessian Cholesky failed)");
    };
    let bounds: Vec<(f64, f64)> = within.iter().map(|&k| priors[k].bounds).collect();
    let log_box_probability = log_box_probability(&inside.at, &inside.covariance, &bounds);
    let log_norm = priors.iter().fold(0.0, |sum, prior| sum + prior.log_norm);
    let mut log_evidence = if log_box_probability.is_finite() {
        -inside.minimum + 0.5 * within.len() as f64 * (2.0 * PI).ln() - 0.5 * inside.log_det_hessian
            + log_norm
            + log_beyond
            + log_box_probability
    } else {
        f64::NAN
    };
    let is_cut = log_box_probability.is_finite() && log_box_probability < -1e-3;
    let mut is_exact = !at_bound && !is_cut;

    // A parameter that the data hardly constrain within its bounds.
    let mut is_weak = false;
    for (k, prior) in priors.iter().enumerate() {
        let width = prior.bounds.1 - prior.bounds.0;
        let occam = (2.0 * PI).sqrt() * widths[k] / width;
        let is_uniform = prior.precision == 0.0;
        is_weak |= is_uniform && occam > 0.5;
        if is_uniform && occam > 1.0 {
            is_exact = false;
            warnings.push(format!(
                "parameter '{}' has weak curvature relative to prior box (sigma_post={:.4}, box_width={width:.4}, unconstrained Occam={occam:.3} > 1); truncated Gaussian box integral applied",
                name(k), widths[k]
            ));
        }
    }
    if is_weak && beyond.is_empty() && n <= 8 {
        let refined = refined_log_evidence(nll, &priors, log_norm, &full);
        if let Some((refined, _)) = refined.filter(|(log, n)| log.is_finite() && *n >= 100.0) {
            log_evidence = refined;
        }
    }

    // The integral of a likelihood over a proper prior is at most its maximum.
    if log_evidence > -best_nll + 1e-9 {
        is_exact = false;
        warnings.push(format!(
            "Laplace log_evidence ({log_evidence:.6}) exceeded physical upper bound -NLL_min ({:.6}); clamped to -NLL_min",
            -best_nll
        ));
        log_evidence = -best_nll;
    }
    Ok(Evidence {
        log_evidence,
        log_det_hessian,
        log_box_probability,
        at_bound,
        is_exact,
        warnings,
    })
}
