//! Complete, bug-free nuisance pull diagnostics (Combine's `diffNuisances.py` and `calculate_pulls.py` definitions).
//!
//! Implements all four Combine pull definitions cleanly on
//! [`Diagnostics`](crate::diagnostics::Diagnostics), [`FitResult`](crate::fit::FitResult), and
//! [`Impacts`](crate::impacts::Impacts):
//! 1. [`PullDef::RelDiffAsymErrs`]: pre-fit normalized shift $(\hat\theta - \theta_0)/\sigma_{0,\mathrm{side}}$ and
//!    post/pre-fit uncertainty ratio (constraint) $\hat\sigma/\sigma_0$.
//! 2. [`PullDef::DiffPullAsym`]: Demortier--Lyons (CDF Note 5776) pull
//!    $(\hat\theta - \theta_0)/\sqrt{\sigma_{0,\mathrm{side}}^2 - \hat\sigma_{\mathrm{side}}^2}$ when
//!    $\hat\sigma_{\mathrm{side}} < \sigma_{0,\mathrm{side}}$, returning [`PullValue::NotConstrained`] instead of
//!    Combine's `[0, 999]` sentinel when the data do not constrain the nuisance beyond its prior.
//! 3. [`PullDef::UnconstPullAsym`]: unconstrained pull $(\hat\theta - \theta_0)/\hat\sigma_{\mathrm{side}}$ using the
//!    post-fit asymmetric error magnitude (fixing `diffNuisances.py:288`, where checking `getErrorLo() > 0` silently
//!    discarded RooFit's negative lower MINOS errors).
//! 4. [`PullDef::CompatAsym`]: **mathematically fixed** version of Combine's `calculate_pulls.py::compatAsym`, plus
//!    the deconvolved data-only estimate $(\hat\theta_D, \sigma_D)$.
//!
//! ## Bugs Fixed vs. CMS Combine `v11.1.0` / `main`
//!
//! - **`calculate_pulls.py:24-28` (`compatAsym`) had four simultaneous algebra/precedence bugs:**
//!   ```python
//!   sxo = 1.0 / ((1.0 / (sx * sx)) - (1.0 / sx0 * sx0))   # Bug 1: (1.0/sx0)*sx0 == 1.0 (missing parens)
//!   xo  = (x - (1.0 / (sx0 * sx0)) * x0) * sxo             # Bug 2: missing factor 1/(sx*sx) multiplying x
//!   return [(x - xo) / (sx * sx + sxo * sxo) ** 0.5, 0]    # Bug 3: sxo is already variance, squared again
//!                                                          # Bug 4: numerator x - xo instead of independent xo - x0
//!   ```
//!   In the exact Gaussian limit of combining an independent prior $(\theta_0, \sigma_0)$ with data-only information
//!   $(\hat\theta_D, \sigma_D)$ to yield posterior $(\hat\theta, \hat\sigma)$:
//!   $$\sigma_D^2 = \left(\frac{1}{\hat\sigma^2} - \frac{1}{\sigma_0^2}\right)^{-1}
//!   = \frac{\hat\sigma^2 \sigma_0^2}{\sigma_0^2 - \hat\sigma^2},
//!   \qquad
//!   \hat\theta_D = \sigma_D^2 \left(\frac{\hat\theta}{\hat\sigma^2} - \frac{\theta_0}{\sigma_0^2}\right),$$
//!   and the compatibility pull between the independent data-only measurement and the prior is
//!   $$p_{\mathrm{compat}} = \frac{\hat\theta_D - \theta_0}{\sqrt{\sigma_D^2 + \sigma_0^2}}
//!   = \frac{\hat\theta - \theta_0}{\sqrt{\sigma_0^2 - \hat\sigma^2}}.$$
//!   Notice that fixing all four bugs reveals that Gaussian compatibility between the deconvolved data-only estimate
//!   and the prior is algebraically identical to the Demortier--Lyons CDF-5776 pull, while additionally yielding the
//!   unconstrained data-only estimate $(\hat\theta_D, \sigma_D)$ as a useful diagnostic!
//!
//! - **`diffNuisances.py:409` approximate linear impact bug:** Combine multiplies by an extra factor of
//!   $\hat\sigma_\theta$, computing $\hat\sigma_\theta \rho_{\theta,\mu} \hat\sigma_\mu = \mathrm{Cov}(\theta,\mu)$
//!   (wrong scale for constrained nuisances and wrong units for non-unit parameters like `rateParam`/`gmN`).
//!   Conditioning a joint Gaussian on $\theta = \hat\theta \pm \hat\sigma_\theta$ yields
//!   $$\Delta\hat\mu_{\mathrm{approx}}(\theta)
//!   = \frac{\mathrm{Cov}(\theta, \mu)}{\mathrm{Var}(\theta)} \hat\sigma_\theta
//!   = \rho_{\theta,\mu}\,\hat\sigma_\mu,$$
//!   where $\hat\sigma_\theta$ cancels identically (matching `combineTool.py -M Impacts --approx hesse`).

use serde_json::{json, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::diagnostics::LARGE_COUNT;
use crate::exotic_pdfs::ExoticConstraint;
use crate::model::Model;

mod table;

pub use table::{PullRow, PullSort, PullTable};

/// Minimum relative variance reduction $(\sigma_0^2 - \hat\sigma^2)/\sigma_0^2$ required for `DiffPullAsym` and
/// `CompatAsym` (matching Combine's `calculate_pulls.py` stability guard).
pub const DIFF_PULL_MIN_REDUCTION: f64 = 1e-3;

/// Pull and approximate-impact formula convention (`INF-04`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PullConvention {
    /// Mathematically exact formulas (default):
    /// - Fixes all four algebra/precedence bugs in Combine's `calculate_pulls.py::compatAsym`,
    /// - Uses exact facing asymmetric post-fit error magnitudes `|err_lo|` / `|err_hi|`,
    /// - Computes exact Gaussian linear impact `rho * sigma_poi = Cov(theta, mu) / sigma_theta`.
    #[default]
    Exact,
    /// Opt-in bit-for-bit replication of CMS Combine `diffNuisances.py` / `calculate_pulls.py`
    /// historical formulas:
    /// - `compatAsym` (`calculate_pulls.py:24-28`): reproduces `(1/sx^2 - (1/sx0)*sx0)`, missing
    ///   `1/sx^2` factor on `x`, and `(x - xo) / sqrt(sx^2 + sxo^2)`,
    /// - Facing post-fit error (`diffNuisances.py:288`): when `x >= x0`, falls back to symmetric
    ///   `0.5 * (|err_lo| + |err_hi|)` instead of `|err_lo|` (reproducing RooFit's `getErrorLo() > 0`),
    /// - Linear impact (`diffNuisances.py:409`): includes the extra `sigma_theta` factor
    ///   `sigma_theta * rho * sigma_poi = Cov(theta, mu)`.
    CombineBugCompat,
}

impl PullConvention {
    /// Parse a convention name (`"exact"` / `"default"`, `"combine_bug_compat"` / `"combine"` / `"legacy"`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "exact" | "default" => Ok(PullConvention::Exact),
            "combine_bug_compat" | "combinebugcompat" | "combine" | "legacy" => {
                Ok(PullConvention::CombineBugCompat)
            }
            other => Err(format!(
                "unknown pull convention '{other}' (expected exact or combine_bug_compat)"
            )),
        }
    }

    /// Stable string identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            PullConvention::Exact => "exact",
            PullConvention::CombineBugCompat => "combine_bug_compat",
        }
    }
}

/// Which Combine pull definition to compute and display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PullDef {
    /// Pre-fit normalized shift $(\hat\theta - \theta_0)/\sigma_{0,\mathrm{side}}$ and constraint $\hat\sigma/\sigma_0$.
    RelDiffAsymErrs,
    /// CDF-5776 pull $(\hat\theta - \theta_0)/\sqrt{\sigma_{0,\mathrm{side}}^2 - \hat\sigma_{\mathrm{side}}^2}$.
    DiffPullAsym,
    /// Unconstrained pull $(\hat\theta - \theta_0)/\hat\sigma_{\mathrm{side}}$ using post-fit asymmetric error.
    UnconstPullAsym,
    /// Mathematically fixed Gaussian prior-vs-data compatibility pull with deconvolved data-only estimate.
    CompatAsym,
}

impl PullDef {
    /// Parse a Combine `--pullDef` name (camelCase or snake_case, case-insensitive).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "reldiffasymerrs" | "rel_diff_asym_errs" | "reldiff" | "default" => {
                Ok(PullDef::RelDiffAsymErrs)
            }
            "diffpullasym" | "diff_pull_asym" | "diff" | "cdf5776" => Ok(PullDef::DiffPullAsym),
            "unconstpullasym" | "unconst_pull_asym" | "unconst" => Ok(PullDef::UnconstPullAsym),
            "compatasym" | "compat_asym" | "compat" => Ok(PullDef::CompatAsym),
            other => Err(format!(
                "unknown pull definition '{other}' (expected relDiffAsymErrs, diffPullAsym, unconstPullAsym, or compatAsym)"
            )),
        }
    }

    /// Canonical Combine `--pullDef` identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            PullDef::RelDiffAsymErrs => "relDiffAsymErrs",
            PullDef::DiffPullAsym => "diffPullAsym",
            PullDef::UnconstPullAsym => "unconstPullAsym",
            PullDef::CompatAsym => "compatAsym",
        }
    }
}

/// Evaluated pull value with explicit handling of unconstrained and under-constrained edge cases.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PullValue {
    /// Well-defined numeric pull.
    Defined(f64),
    /// Parameter has no prior constraint width $\sigma_0$ (e.g. `rateParam` or `flatParam`).
    Unconstrained,
    /// For CDF-5776 / compatibility pulls: $\hat\sigma \ge \sigma_0$ or variance reduction is below
    /// [`DIFF_PULL_MIN_REDUCTION`], so $\sqrt{\sigma_0^2 - \hat\sigma^2}$ is undefined or numerically singular.
    NotConstrained {
        /// Ratio $\hat\sigma_{\mathrm{side}} / \sigma_{0,\mathrm{side}}$.
        sigma_ratio: f64,
    },
    /// Post-fit error is zero or non-finite, or inputs are non-finite.
    Invalid,
}

impl PullValue {
    /// Extract the numeric pull value if defined and finite.
    pub fn value(self) -> Option<f64> {
        match self {
            PullValue::Defined(v) if v.is_finite() => Some(v),
            _ => None,
        }
    }

    /// Compact human-readable formatting for tables.
    pub fn format_short(self) -> String {
        match self {
            PullValue::Defined(v) => format!("{v:+.3}"),
            PullValue::Unconstrained => "unconst".to_string(),
            PullValue::NotConstrained { sigma_ratio } => {
                if sigma_ratio >= 1.0 {
                    format!("N/A (s/s0={:.2})", sigma_ratio)
                } else {
                    "N/A (~1)".to_string()
                }
            }
            PullValue::Invalid => "N/A".to_string(),
        }
    }

    /// JSON representation preserving status metadata when not numerically defined.
    pub fn to_json(self) -> Value {
        match self {
            PullValue::Defined(v) => json!(v),
            PullValue::Unconstrained => json!({"status": "unconstrained"}),
            PullValue::NotConstrained { sigma_ratio } => {
                json!({"status": "not_constrained", "sigma_ratio": sigma_ratio})
            }
            PullValue::Invalid => json!({"status": "invalid"}),
        }
    }
}

/// Result of the mathematically fixed `CompatAsym` calculation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompatDetails {
    /// Compatibility pull between the deconvolved data-only estimate and the prior:
    /// $(\hat\theta_D - \theta_0)/\sqrt{\sigma_D^2 + \sigma_0^2}$.
    pub pull: PullValue,
    /// Deconvolved unconstrained data-only central value $\hat\theta_D$, when $\hat\sigma < \sigma_0$.
    pub data_only_value: Option<f64>,
    /// Deconvolved unconstrained data-only uncertainty $\sigma_D = \sqrt{\sigma_D^2}$, when $\hat\sigma < \sigma_0$.
    pub data_only_err: Option<f64>,
}

impl CompatDetails {
    fn undefined(pull: PullValue) -> Self {
        CompatDetails {
            pull,
            data_only_value: None,
            data_only_err: None,
        }
    }
}

/// A value and the sizes of its errors. RooFit's lower errors are negative: taking their size keeps them from being
/// discarded (as in `diffNuisances.py:288`).
#[derive(Clone, Copy)]
struct Estimate {
    value: f64,
    lo: f64,
    hi: f64,
}

impl Estimate {
    fn new(value: f64, lo: f64, hi: f64) -> Self {
        Estimate {
            value,
            lo: lo.abs(),
            hi: hi.abs(),
        }
    }

    fn is_finite(&self) -> bool {
        self.value.is_finite() && self.lo.is_finite() && self.hi.is_finite()
    }

    /// The error on the side of a value `other`.
    fn error_towards(&self, other: f64) -> f64 {
        if self.value >= other {
            self.lo
        } else {
            self.hi
        }
    }

    fn symmetric_error(&self) -> f64 {
        0.5 * (self.lo + self.hi)
    }

    /// The estimate as `convention` takes it: Combine takes the symmetric error for the lower one, because it asks
    /// for a positive one (`diffNuisances.py:288`).
    fn under(self, convention: PullConvention) -> Self {
        match convention {
            PullConvention::Exact => self,
            PullConvention::CombineBugCompat => Estimate {
                lo: self.symmetric_error(),
                ..self
            },
        }
    }
}

/// The errors of a fit and of its prior on the sides that face each other.
fn facing_errors(fit: Estimate, prior: Estimate) -> (f64, f64) {
    let of_prior = if fit.value >= prior.value {
        prior.hi
    } else {
        prior.lo
    };
    (fit.error_towards(prior.value), of_prior)
}

/// Pull definition 1 (`relDiffAsymErrs`): pre-fit normalized shift $(\hat\theta - \theta_0)/\sigma_{0,\mathrm{side}}$
/// and asymmetric constraint ratios $(\hat\sigma_-/\sigma_{0,-},\; \hat\sigma_+/\sigma_{0,+})$.
pub fn rel_diff_asym_errs(
    x: f64,
    sx_lo: f64,
    sx_hi: f64,
    x0: f64,
    sx0_lo: f64,
    sx0_hi: f64,
) -> (PullValue, Option<f64>, Option<f64>) {
    let (fit, prior) = (
        Estimate::new(x, sx_lo, sx_hi),
        Estimate::new(x0, sx0_lo, sx0_hi),
    );
    if !(x.is_finite() && x0.is_finite()) {
        return (PullValue::Invalid, None, None);
    }
    let (_, prior_error) = facing_errors(fit, prior);
    if !(prior_error > 0.0 && prior_error.is_finite()) {
        return (PullValue::Unconstrained, None, None);
    }
    let ratio = |post: f64, pre: f64| {
        (pre > 0.0 && pre.is_finite() && post.is_finite()).then_some(post / pre)
    };
    (
        PullValue::Defined((x - x0) / prior_error),
        ratio(fit.lo, prior.lo),
        ratio(fit.hi, prior.hi),
    )
}

/// Pull definition 2 (`diffPullAsym`, Demortier--Lyons CDF Note 5776):
/// $(\hat\theta - \theta_0) / \sqrt{\sigma_{0,\mathrm{side}}^2 - \hat\sigma_{\mathrm{side}}^2}$
/// when $\hat\sigma_{\mathrm{side}} < \sigma_{0,\mathrm{side}}$ and relative variance reduction exceeds
/// [`DIFF_PULL_MIN_REDUCTION`].
pub fn diff_pull_asym(
    x: f64,
    sx_lo: f64,
    sx_hi: f64,
    x0: f64,
    sx0_lo: f64,
    sx0_hi: f64,
) -> PullValue {
    let (fit, prior) = (
        Estimate::new(x, sx_lo, sx_hi),
        Estimate::new(x0, sx0_lo, sx0_hi),
    );
    if !(fit.is_finite() && prior.is_finite()) {
        return PullValue::Invalid;
    }
    let (error, prior_error) = facing_errors(fit, prior);
    if prior_error <= 0.0 {
        return PullValue::Unconstrained;
    }
    let prior_variance = prior_error * prior_error;
    let variance = error * error;
    if variance_reduction_is_small(variance, prior_variance) {
        return PullValue::NotConstrained {
            sigma_ratio: error / prior_error,
        };
    }
    PullValue::Defined((x - x0) / (prior_variance - variance).sqrt())
}

/// Pull definition 3 (`unconstPullAsym`): shift normalized by post-fit asymmetric error
/// $(\hat\theta - \theta_0) / \hat\sigma_{\mathrm{side}}$. Defined for both constrained and unconstrained parameters.
pub fn unconst_pull_asym(x: f64, sx_lo: f64, sx_hi: f64, x0: f64) -> PullValue {
    let fit = Estimate::new(x, sx_lo, sx_hi);
    let error = fit.error_towards(x0);
    if !(fit.is_finite() && x0.is_finite()) || error <= 0.0 {
        return PullValue::Invalid;
    }
    PullValue::Defined((x - x0) / error)
}

/// Pull definition 4 (`compatAsym`, mathematically fixed):
/// deconvolves the unconstrained data-only estimate $(\hat\theta_D, \sigma_D)$ from the combined posterior
/// $(\hat\theta, \hat\sigma)$ and prior $(\theta_0, \sigma_0)$ via exact inverse-variance subtraction, then
/// computes the standardized compatibility pull between the independent data-only and prior measurements:
///
/// $$\sigma_D^2 = \left(\frac{1}{\hat\sigma^2} - \frac{1}{\sigma_0^2}\right)^{-1}, \qquad
///   \hat\theta_D = \sigma_D^2 \left(\frac{\hat\theta}{\hat\sigma^2} - \frac{\theta_0}{\sigma_0^2}\right), \qquad
///   p_{\mathrm{compat}} = \frac{\hat\theta_D - \theta_0}{\sqrt{\sigma_D^2 + \sigma_0^2}}.$$
///
/// See the module documentation for all four algebra/precedence bugs fixed relative to Combine's
/// `python/calculate_pulls.py:24-28`.
pub fn compat_asym(
    x: f64,
    sx_lo: f64,
    sx_hi: f64,
    x0: f64,
    sx0_lo: f64,
    sx0_hi: f64,
) -> CompatDetails {
    compatibility(
        Estimate::new(x, sx_lo, sx_hi),
        Estimate::new(x0, sx0_lo, sx0_hi),
        PullConvention::Exact,
    )
}

/// Opt-in CMS Combine `calculate_pulls.py:24-28` historical `compatAsym` formula (`INF-04`),
/// faithfully reproducing its four historical algebra/precedence quirks:
/// - `sxo = 1 / ((1 / (sx * sx)) - (1 / sx0) * sx0)` (missing parentheses around `sx0 * sx0`),
/// - `xo = (x - (1 / (sx0 * sx0)) * x0) * sxo` (missing `1 / (sx * sx)` weight on `x`),
/// - `pull = (x - xo) / sqrt(sx * sx + sxo * sxo)` (squaring variance `sxo` and using `x - xo`),
/// - using `diffNuisances.py:288`'s symmetric fallback for `x >= x0`.
pub fn compat_asym_combine_bug_compat(
    x: f64,
    sx_lo: f64,
    sx_hi: f64,
    x0: f64,
    sx0_lo: f64,
    sx0_hi: f64,
) -> CompatDetails {
    compatibility(
        Estimate::new(x, sx_lo, sx_hi),
        Estimate::new(x0, sx0_lo, sx0_hi),
        PullConvention::CombineBugCompat,
    )
}

fn compatibility(fit: Estimate, prior: Estimate, convention: PullConvention) -> CompatDetails {
    if !(fit.is_finite() && prior.is_finite()) {
        return CompatDetails::undefined(PullValue::Invalid);
    }
    let (error, prior_error) = facing_errors(fit.under(convention), prior);
    if prior_error <= 0.0 {
        return CompatDetails::undefined(PullValue::Unconstrained);
    }
    if error <= 0.0 {
        return CompatDetails::undefined(PullValue::Invalid);
    }
    let variance = error * error;
    let prior_variance = prior_error * prior_error;
    let (precision, is_measured) = match convention {
        PullConvention::Exact => ((1.0 / variance) - (1.0 / prior_variance), true),
        PullConvention::CombineBugCompat => {
            // Combine's `(1.0 / (sx * sx)) - (1.0 / sx0 * sx0)`
            let precision = (1.0 / variance) - ((1.0 / prior_error) * prior_error);
            (precision, precision > 1e-12 && precision.is_finite())
        }
    };
    if variance_reduction_is_small(variance, prior_variance) || !is_measured {
        return CompatDetails::undefined(PullValue::NotConstrained {
            sigma_ratio: error / prior_error,
        });
    }
    // the estimate from the data alone, independent of the prior
    let data_variance = 1.0 / precision;
    let (data_value, pull) = match convention {
        PullConvention::Exact => {
            let value = ((fit.value / variance) - (prior.value / prior_variance)) * data_variance;
            let pull = (value - prior.value) / (data_variance + prior_variance).sqrt();
            (value, pull)
        }
        PullConvention::CombineBugCompat => {
            let value = (fit.value - (1.0 / prior_variance) * prior.value) * data_variance;
            let error = (variance + data_variance * data_variance).sqrt();
            (value, (fit.value - value) / error)
        }
    };
    CompatDetails {
        pull: PullValue::Defined(pull),
        data_only_value: Some(data_value),
        data_only_err: Some(data_variance.sqrt()),
    }
}

/// Whether the fit does not constrain a parameter noticeably better than its prior.
fn variance_reduction_is_small(variance: f64, prior_variance: f64) -> bool {
    prior_variance - variance <= DIFF_PULL_MIN_REDUCTION * prior_variance
}

/// Exact linear (Gaussian) approximation of a nuisance parameter's impact on a POI:
/// $\Delta\hat\mu_{\mathrm{approx}} = \rho_{\theta,\mu} \cdot \hat\sigma_\mu$.
///
/// Fixes Combine `test/diffNuisances.py:409`, which erroneously multiplied by an extra factor of $\hat\sigma_\theta$
/// ($\hat\sigma_\theta \rho_{\theta,\mu} \hat\sigma_\mu = \mathrm{Cov}(\theta, \mu)$).
pub fn linear_impact(rho: f64, sigma_poi: f64) -> f64 {
    rho * sigma_poi
}

/// Linear approximate impact under `convention`:
/// - [`PullConvention::Exact`]: $\rho_{\theta,\mu} \cdot \hat\sigma_\mu = \mathrm{Cov}(\theta, \mu)/\hat\sigma_\theta$.
/// - [`PullConvention::CombineBugCompat`]: replicates `diffNuisances.py:409`'s
///   $\hat\sigma_\theta \cdot \rho_{\theta,\mu} \cdot \hat\sigma_\mu = \mathrm{Cov}(\theta, \mu)$.
pub fn linear_impact_with_convention(
    rho: f64,
    sigma_poi: f64,
    sigma_theta: f64,
    convention: PullConvention,
) -> f64 {
    match convention {
        PullConvention::Exact => rho * sigma_poi,
        PullConvention::CombineBugCompat => sigma_theta.abs() * rho * sigma_poi,
    }
}

/// Prior constraint classification of a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PriorKind {
    Gaussian,
    AsymmetricGaussian,
    Poisson,
    Flat,
    Unconstrained,
}

impl PriorKind {
    /// Short label for tables and JSON.
    pub fn as_str(self) -> &'static str {
        match self {
            PriorKind::Gaussian => "Gaussian",
            PriorKind::AsymmetricGaussian => "AsymmetricGaussian",
            PriorKind::Poisson => "Poisson",
            PriorKind::Flat => "Flat",
            PriorKind::Unconstrained => "Unconstrained",
        }
    }
}

/// Pre-fit reference value and prior widths of one parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParameterPrior {
    /// Pre-fit central value $\theta_0$ (global observable for constrained parameters; initial value otherwise).
    pub value: f64,
    /// Pre-fit lower width $\sigma_{0,-}$ (0 when unconstrained).
    pub sigma_lo: f64,
    /// Pre-fit upper width $\sigma_{0,+}$ (0 when unconstrained).
    pub sigma_hi: f64,
    /// Whether the parameter carries a statistical constraint term in the likelihood.
    pub constrained: bool,
    /// Constraint family.
    pub kind: PriorKind,
}

impl ParameterPrior {
    fn unconstrained(value: f64, kind: PriorKind) -> Self {
        ParameterPrior {
            value,
            sigma_lo: 0.0,
            sigma_hi: 0.0,
            constrained: false,
            kind,
        }
    }

    fn constrained(value: f64, (sigma_lo, sigma_hi): (f64, f64), kind: PriorKind) -> Self {
        ParameterPrior {
            value,
            sigma_lo,
            sigma_hi,
            constrained: true,
            kind,
        }
    }
}

/// Extract the prior metadata for parameter `k` of `model`.
pub fn prior_of(model: &Model, k: usize) -> ParameterPrior {
    let constraint = if model.is_constraint_ignored(k) {
        None
    } else {
        constraint_of(model, k)
    };
    constraint.unwrap_or_else(|| {
        let kind = if model.is_flat(k) {
            PriorKind::Flat
        } else {
            PriorKind::Unconstrained
        };
        ParameterPrior::unconstrained(model.initial[k], kind)
    })
}

fn constraint_of(model: &Model, k: usize) -> Option<ParameterPrior> {
    if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
        let is_symmetric = (c.sigma_down - c.sigma_up).abs() <= 1e-12 * c.sigma_up.max(1.0);
        let kind = if is_symmetric {
            PriorKind::Gaussian
        } else {
            PriorKind::AsymmetricGaussian
        };
        let widths = (c.sigma_down, c.sigma_up);
        return Some(ParameterPrior::constrained(model.gobs[k], widths, kind));
    }
    if model.poisson.contains(&k) {
        let events = model.gobs[k];
        let widths = poisson_prior_errors(events);
        return Some(ParameterPrior::constrained(
            events,
            widths,
            PriorKind::Poisson,
        ));
    }
    let exotic = &model.exotic_constraints;
    let exotic = exotic.iter().find(|exotic| exotic.param_idx() == k)?;
    let mean = exotic.theoretical_mean();
    let kind = match exotic {
        ExoticConstraint::Uniform { .. } => {
            return Some(ParameterPrior::unconstrained(mean, PriorKind::Flat));
        }
        ExoticConstraint::GammaMult { .. } => PriorKind::Poisson,
        _ => PriorKind::Gaussian,
    };
    let variance = exotic.theoretical_variance();
    let sigma = if variance.is_finite() && variance >= 0.0 {
        variance.sqrt()
    } else {
        0.0
    };
    Some(ParameterPrior::constrained(mean, (sigma, sigma), kind))
}

/// The 68.27% central Garwood / Gamma-quantile interval for Poisson(gobs | theta), smooth for both integer gmN counts
/// and continuous Asimov global observables.
fn poisson_prior_errors(gobs: f64) -> (f64, f64) {
    const TAIL: f64 = 0.158_655_253_931_457_07;
    if !gobs.is_finite() || gobs < 0.0 {
        let sigma = gobs.abs().max(1.0).sqrt();
        return (sigma, sigma);
    }
    if gobs > LARGE_COUNT {
        return (gobs.sqrt(), gobs.sqrt() + 1.0);
    }
    let quantile = |shape: f64, p: f64| {
        let chi2 = ChiSquared::new(2.0 * shape).ok()?;
        Some(0.5 * chi2.inverse_cdf(p)).filter(|v| v.is_finite())
    };
    let sigma_lo = if gobs > 0.0 {
        quantile(gobs, TAIL).map_or(gobs.sqrt(), |edge| (gobs - edge).max(0.0))
    } else {
        0.0
    };
    let sigma_hi = quantile(gobs + 1.0, 1.0 - TAIL);
    let sigma_hi = sigma_hi.map_or(gobs.max(1.0).sqrt(), |edge| (edge - gobs).max(0.0));
    (sigma_lo, sigma_hi)
}

/// All four pull metrics, constraint ratios, and POI linear correlation impact for one parameter in one fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitPulls {
    /// Best-fit value $\hat\theta$.
    pub value: f64,
    /// Post-fit lower uncertainty magnitude $\hat\sigma_- \ge 0$.
    pub err_lo: f64,
    /// Post-fit upper uncertainty magnitude $\hat\sigma_+ \ge 0$.
    pub err_hi: f64,
    /// Pull definition 1 (`relDiffAsymErrs`).
    pub rel_diff: PullValue,
    /// Lower constraint ratio $\hat\sigma_- / \sigma_{0,-}$.
    pub constraint_lo: Option<f64>,
    /// Upper constraint ratio $\hat\sigma_+ / \sigma_{0,+}$.
    pub constraint_hi: Option<f64>,
    /// Mean constraint ratio $\frac{1}{2}(\hat\sigma_-/\sigma_{0,-} + \hat\sigma_+/\sigma_{0,+})$
    /// (equals $\hat\sigma/\sigma_0$ for symmetric errors).
    pub constraint: Option<f64>,
    /// Pull definition 2 (`diffPullAsym`, CDF-5776).
    pub diff_pull: PullValue,
    /// Pull definition 3 (`unconstPullAsym`).
    pub unconst_pull: PullValue,
    /// Pull definition 4 (fixed `compatAsym` + deconvolved data-only estimate).
    pub compat: CompatDetails,
    /// Linear correlation $\rho(\theta, \mu)$ with the POI (if POI floated in this fit).
    pub rho_poi: Option<f64>,
    /// Signed linear correlation impact $\rho_{\theta,\mu} \hat\sigma_\mu$ (if POI floated in this fit).
    pub approx_impact: Option<f64>,
}

impl FitPulls {
    /// Compute all pull metrics from a post-fit estimate `(value, err_lo, err_hi)` and `prior`
    /// using [`PullConvention::Exact`].
    pub fn compute(
        value: f64,
        err_lo: f64,
        err_hi: f64,
        prior: ParameterPrior,
        rho_poi: Option<f64>,
        sigma_poi: Option<f64>,
    ) -> Self {
        Self::compute_with_convention(
            value,
            err_lo,
            err_hi,
            prior,
            rho_poi,
            sigma_poi,
            PullConvention::Exact,
        )
    }

    /// Compute all pull metrics under the requested [`PullConvention`] (`INF-04`).
    pub fn compute_with_convention(
        value: f64,
        err_lo: f64,
        err_hi: f64,
        prior: ParameterPrior,
        rho_poi: Option<f64>,
        sigma_poi: Option<f64>,
        convention: PullConvention,
    ) -> Self {
        let fit = Estimate::new(value, err_lo, err_hi);
        let sigma = fit.symmetric_error();
        let facing = fit.under(convention);
        let (x0, lo0, hi0) = (prior.value, prior.sigma_lo, prior.sigma_hi);
        let mut pulls = FitPulls {
            value,
            err_lo: fit.lo,
            err_hi: fit.hi,
            rel_diff: PullValue::Unconstrained,
            constraint_lo: None,
            constraint_hi: None,
            constraint: None,
            diff_pull: PullValue::Unconstrained,
            unconst_pull: unconst_pull_asym(value, facing.lo, facing.hi, x0),
            compat: CompatDetails::undefined(PullValue::Unconstrained),
            rho_poi,
            approx_impact: rho_poi
                .zip(sigma_poi)
                .filter(|(rho, sigma_poi)| rho.is_finite() && sigma_poi.is_finite())
                .map(|(rho, sigma_poi)| {
                    linear_impact_with_convention(rho, sigma_poi, sigma, convention)
                }),
        };
        if !prior.constrained {
            return pulls;
        }
        (pulls.rel_diff, pulls.constraint_lo, pulls.constraint_hi) =
            rel_diff_asym_errs(value, fit.lo, fit.hi, x0, lo0, hi0);
        pulls.constraint = match convention {
            PullConvention::Exact => match (pulls.constraint_lo, pulls.constraint_hi) {
                (Some(lo), Some(hi)) => Some(0.5 * (lo + hi)),
                (lo, hi) => lo.or(hi),
            },
            PullConvention::CombineBugCompat => {
                let sigma0 = Estimate::new(x0, lo0, hi0).symmetric_error();
                (sigma0 > 0.0 && sigma0.is_finite() && sigma.is_finite()).then_some(sigma / sigma0)
            }
        };
        pulls.diff_pull = diff_pull_asym(value, facing.lo, facing.hi, x0, lo0, hi0);
        pulls.compat = compatibility(fit, Estimate::new(x0, lo0, hi0), convention);
        pulls
    }

    /// Select the pull corresponding to `def`.
    pub fn pull(&self, def: PullDef) -> PullValue {
        match def {
            PullDef::RelDiffAsymErrs => self.rel_diff,
            PullDef::DiffPullAsym => self.diff_pull,
            PullDef::UnconstPullAsym => self.unconst_pull,
            PullDef::CompatAsym => self.compat.pull,
        }
    }

    fn to_json(self) -> Value {
        json!({
            "value": self.value,
            "err_lo": self.err_lo,
            "err_hi": self.err_hi,
            "relDiffAsymErrs": self.rel_diff.to_json(),
            "diffPullAsym": self.diff_pull.to_json(),
            "unconstPullAsym": self.unconst_pull.to_json(),
            "compatAsym": self.compat.pull.to_json(),
            "compat_data_only_value": self.compat.data_only_value,
            "compat_data_only_err": self.compat.data_only_err,
            "constraint": self.constraint,
            "constraint_lo": self.constraint_lo,
            "constraint_hi": self.constraint_hi,
            "rho_poi": self.rho_poi,
            "approx_impact": self.approx_impact,
        })
    }
}
