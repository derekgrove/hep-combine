//! Complete, bug-free nuisance pull diagnostics (Combine's `diffNuisances.py` and `calculate_pulls.py` definitions).
//!
//! Implements all four Combine pull definitions cleanly on [`Diagnostics`], [`FitResult`], and [`Impacts`]:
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

use std::cmp::Ordering;

use serde_json::{json, Map, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::diagnostics::Diagnostics;
use crate::fit::FitResult;
use crate::impacts::Impacts;
use crate::model::Model;
use crate::pyfmt::g;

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

/// Sort key for [`PullTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PullSort {
    /// Largest `|pull|` first (under the table's active `PullDef`).
    AbsPull,
    /// Tightest constraint (smallest $\hat\sigma/\sigma_0$) first.
    Constraint,
    /// Largest `|approx_impact|` on the POI first.
    Impact,
    /// Alphabetical by parameter name.
    Name,
}

impl PullSort {
    /// Parse a sort key (`abs_pull`, `constraint`, `impact`, `name`, or Combine's `correlation`).
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "abs_pull" | "abspull" | "pull" => Ok(PullSort::AbsPull),
            "constraint" | "sigma" => Ok(PullSort::Constraint),
            "impact" | "correlation" => Ok(PullSort::Impact),
            "name" => Ok(PullSort::Name),
            other => Err(format!(
                "unknown pull sort key '{other}' (expected abs_pull, constraint, impact, or name)"
            )),
        }
    }

    /// Canonical identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            PullSort::AbsPull => "abs_pull",
            PullSort::Constraint => "constraint",
            PullSort::Impact => "impact",
            PullSort::Name => "name",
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
            PullValue::Defined(v) => json_num(v),
            PullValue::Unconstrained => json!({"status": "unconstrained"}),
            PullValue::NotConstrained { sigma_ratio } => {
                json!({"status": "not_constrained", "sigma_ratio": json_num(sigma_ratio)})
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

/// Choose the prior and post-fit error magnitudes facing the shift `x - x0` under `convention`.
///
/// Under [`PullConvention::Exact`], always takes `.abs()` of the facing asymmetric error.
/// Under [`PullConvention::CombineBugCompat`], replicates `diffNuisances.py:288`, where checking
/// RooFit's negative `getErrorLo() > 0` failed for `x >= x0` and fell back to the symmetric error
/// `0.5 * (|err_lo| + |err_hi|)`.
fn side_errors_with_convention(
    x: f64,
    sx_lo: f64,
    sx_hi: f64,
    x0: f64,
    sx0_lo: f64,
    sx0_hi: f64,
    convention: PullConvention,
) -> (f64, f64) {
    let (sx_lo, sx_hi) = (sx_lo.abs(), sx_hi.abs());
    let (sx0_lo, sx0_hi) = (sx0_lo.abs(), sx0_hi.abs());
    if x >= x0 {
        let sx = match convention {
            PullConvention::Exact => sx_lo,
            PullConvention::CombineBugCompat => 0.5 * (sx_lo + sx_hi),
        };
        (sx, sx0_hi)
    } else {
        (sx_hi, sx0_lo)
    }
}

/// Choose the prior and post-fit error magnitudes facing the shift `x - x0`.
///
/// Always takes `.abs()` of error inputs so negative lower MINOS errors (RooFit convention) are never discarded
/// (fixing `diffNuisances.py:288`).
fn side_errors(x: f64, sx_lo: f64, sx_hi: f64, x0: f64, sx0_lo: f64, sx0_hi: f64) -> (f64, f64) {
    side_errors_with_convention(x, sx_lo, sx_hi, x0, sx0_lo, sx0_hi, PullConvention::Exact)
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
    if !(x.is_finite() && x0.is_finite()) {
        return (PullValue::Invalid, None, None);
    }
    let (sx_lo, sx_hi) = (sx_lo.abs(), sx_hi.abs());
    let (sx0_lo, sx0_hi) = (sx0_lo.abs(), sx0_hi.abs());
    let (_, sx0_side) = side_errors(x, sx_lo, sx_hi, x0, sx0_lo, sx0_hi);
    if !(sx0_side > 0.0 && sx0_side.is_finite()) {
        return (PullValue::Unconstrained, None, None);
    }
    let pull = PullValue::Defined((x - x0) / sx0_side);
    let c_lo = (sx0_lo > 0.0 && sx0_lo.is_finite() && sx_lo.is_finite()).then_some(sx_lo / sx0_lo);
    let c_hi = (sx0_hi > 0.0 && sx0_hi.is_finite() && sx_hi.is_finite()).then_some(sx_hi / sx0_hi);
    (pull, c_lo, c_hi)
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
    if !(x.is_finite()
        && x0.is_finite()
        && sx_lo.is_finite()
        && sx_hi.is_finite()
        && sx0_lo.is_finite()
        && sx0_hi.is_finite())
    {
        return PullValue::Invalid;
    }
    let (sx_side, sx0_side) = side_errors(x, sx_lo, sx_hi, x0, sx0_lo, sx0_hi);
    if sx0_side <= 0.0 {
        return PullValue::Unconstrained;
    }
    if sx_side < 0.0 {
        return PullValue::Invalid;
    }
    let var0 = sx0_side * sx0_side;
    let var = sx_side * sx_side;
    let diff = var0 - var;
    if diff <= DIFF_PULL_MIN_REDUCTION * var0 {
        return PullValue::NotConstrained {
            sigma_ratio: sx_side / sx0_side,
        };
    }
    PullValue::Defined((x - x0) / diff.sqrt())
}

/// Pull definition 3 (`unconstPullAsym`): shift normalized by post-fit asymmetric error
/// $(\hat\theta - \theta_0) / \hat\sigma_{\mathrm{side}}$. Defined for both constrained and unconstrained parameters.
pub fn unconst_pull_asym(x: f64, sx_lo: f64, sx_hi: f64, x0: f64) -> PullValue {
    if !(x.is_finite() && x0.is_finite() && sx_lo.is_finite() && sx_hi.is_finite()) {
        return PullValue::Invalid;
    }
    let sx_side = if x >= x0 { sx_lo.abs() } else { sx_hi.abs() };
    if sx_side <= 0.0 {
        return PullValue::Invalid;
    }
    PullValue::Defined((x - x0) / sx_side)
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
    let invalid = CompatDetails {
        pull: PullValue::Invalid,
        data_only_value: None,
        data_only_err: None,
    };
    if !(x.is_finite()
        && x0.is_finite()
        && sx_lo.is_finite()
        && sx_hi.is_finite()
        && sx0_lo.is_finite()
        && sx0_hi.is_finite())
    {
        return invalid;
    }
    let (sx, sx0) = side_errors(x, sx_lo, sx_hi, x0, sx0_lo, sx0_hi);
    if sx0 <= 0.0 {
        return CompatDetails {
            pull: PullValue::Unconstrained,
            data_only_value: None,
            data_only_err: None,
        };
    }
    if sx <= 0.0 {
        return invalid;
    }
    let var = sx * sx;
    let var0 = sx0 * sx0;
    if var0 - var <= DIFF_PULL_MIN_REDUCTION * var0 {
        return CompatDetails {
            pull: PullValue::NotConstrained {
                sigma_ratio: sx / sx0,
            },
            data_only_value: None,
            data_only_err: None,
        };
    }
    // Fix 1: proper parentheses around (sx0 * sx0).
    let prec_diff = (1.0 / var) - (1.0 / var0);
    let var_d = 1.0 / prec_diff;
    // Fix 2: weight x by 1 / (sx * sx).
    let x_d = ((x / var) - (x0 / var0)) * var_d;
    // Fix 3 & 4: independent data-only vs prior difference (x_d - x0) divided by sqrt(var_d + var0)
    // (NOT squaring var_d again, and NOT comparing correlated x - x_d with wrong variance).
    let pull = (x_d - x0) / (var_d + var0).sqrt();
    CompatDetails {
        pull: PullValue::Defined(pull),
        data_only_value: Some(x_d),
        data_only_err: Some(var_d.sqrt()),
    }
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
    let invalid = CompatDetails {
        pull: PullValue::Invalid,
        data_only_value: None,
        data_only_err: None,
    };
    if !(x.is_finite()
        && x0.is_finite()
        && sx_lo.is_finite()
        && sx_hi.is_finite()
        && sx0_lo.is_finite()
        && sx0_hi.is_finite())
    {
        return invalid;
    }
    let (sx, sx0) = side_errors_with_convention(
        x,
        sx_lo,
        sx_hi,
        x0,
        sx0_lo,
        sx0_hi,
        PullConvention::CombineBugCompat,
    );
    if sx0 <= 0.0 {
        return CompatDetails {
            pull: PullValue::Unconstrained,
            data_only_value: None,
            data_only_err: None,
        };
    }
    if sx <= 0.0 {
        return invalid;
    }
    let var = sx * sx;
    let var0 = sx0 * sx0;
    // Combine's exact buggy precision difference: `(1.0 / (sx * sx)) - (1.0 / sx0 * sx0)` == `(1 / sx^2) - 1.0`.
    let prec_diff_bug = (1.0 / var) - ((1.0 / sx0) * sx0);
    if var0 - var <= DIFF_PULL_MIN_REDUCTION * var0
        || !(prec_diff_bug > 1e-12 && prec_diff_bug.is_finite())
    {
        return CompatDetails {
            pull: PullValue::NotConstrained {
                sigma_ratio: sx / sx0,
            },
            data_only_value: None,
            data_only_err: None,
        };
    }
    let sxo = 1.0 / prec_diff_bug;
    let xo = (x - (1.0 / var0) * x0) * sxo;
    let denom = (var + sxo * sxo).sqrt();
    if !(denom > 0.0 && denom.is_finite()) {
        return invalid;
    }
    let pull = (x - xo) / denom;
    CompatDetails {
        pull: PullValue::Defined(pull),
        data_only_value: Some(xo),
        data_only_err: Some(sxo.sqrt()),
    }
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

/// Extract the prior metadata for parameter `k` of `model`.
pub fn prior_of(model: &Model, k: usize) -> ParameterPrior {
    if !model.is_constraint_ignored(k) {
        if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
            let kind = if (c.sigma_down - c.sigma_up).abs() <= 1e-12 * c.sigma_up.max(1.0) {
                PriorKind::Gaussian
            } else {
                PriorKind::AsymmetricGaussian
            };
            return ParameterPrior {
                value: model.gobs[k],
                sigma_lo: c.sigma_down,
                sigma_hi: c.sigma_up,
                constrained: true,
                kind,
            };
        }
        if model.poisson.contains(&k) {
            let gobs = model.gobs[k];
            let (sigma_lo, sigma_hi) = poisson_prior_errors(gobs);
            return ParameterPrior {
                value: gobs,
                sigma_lo,
                sigma_hi,
                constrained: true,
                kind: PriorKind::Poisson,
            };
        }
        if let Some(ex) = model
            .exotic_constraints
            .iter()
            .find(|ex| ex.param_idx() == k)
        {
            let mean = ex.theoretical_mean();
            let var = ex.theoretical_variance();
            let sigma = if var.is_finite() && var >= 0.0 {
                var.sqrt()
            } else {
                0.0
            };
            let (constrained, kind) = match ex {
                crate::exotic_pdfs::ExoticConstraint::Uniform { .. } => (false, PriorKind::Flat),
                crate::exotic_pdfs::ExoticConstraint::GammaMult { .. } => {
                    (true, PriorKind::Poisson)
                }
                _ => (true, PriorKind::Gaussian),
            };
            return ParameterPrior {
                value: mean,
                sigma_lo: if constrained { sigma } else { 0.0 },
                sigma_hi: if constrained { sigma } else { 0.0 },
                constrained,
                kind,
            };
        }
    }
    if model.is_flat(k) {
        return ParameterPrior {
            value: model.initial[k],
            sigma_lo: 0.0,
            sigma_hi: 0.0,
            constrained: false,
            kind: PriorKind::Flat,
        };
    }
    ParameterPrior {
        value: model.initial[k],
        sigma_lo: 0.0,
        sigma_hi: 0.0,
        constrained: false,
        kind: PriorKind::Unconstrained,
    }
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
        let (err_lo, err_hi) = (err_lo.abs(), err_hi.abs());
        let sigma_sym = 0.5 * (err_lo + err_hi);
        let (eff_lo, eff_hi) = match convention {
            PullConvention::Exact => (err_lo, err_hi),
            // Combine `diffNuisances.py:288`: when `value >= x0` it checked `getErrorLo() > 0`
            // (always false for negative RooFit MINOS lower errors) and fell back to symmetric `getError()`.
            PullConvention::CombineBugCompat => (sigma_sym, err_hi),
        };
        let (rel_diff, constraint_lo, constraint_hi) = if prior.constrained {
            rel_diff_asym_errs(
                value,
                err_lo,
                err_hi,
                prior.value,
                prior.sigma_lo,
                prior.sigma_hi,
            )
        } else {
            (PullValue::Unconstrained, None, None)
        };
        let constraint = match convention {
            PullConvention::Exact => match (constraint_lo, constraint_hi) {
                (Some(a), Some(b)) => Some(0.5 * (a + b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                (None, None) => None,
            },
            PullConvention::CombineBugCompat => {
                let s0_sym = 0.5 * (prior.sigma_lo.abs() + prior.sigma_hi.abs());
                (prior.constrained && s0_sym > 0.0 && s0_sym.is_finite() && sigma_sym.is_finite())
                    .then_some(sigma_sym / s0_sym)
            }
        };
        let diff_pull = if prior.constrained {
            diff_pull_asym(
                value,
                eff_lo,
                eff_hi,
                prior.value,
                prior.sigma_lo,
                prior.sigma_hi,
            )
        } else {
            PullValue::Unconstrained
        };
        let unconst_pull = unconst_pull_asym(value, eff_lo, eff_hi, prior.value);
        let compat = if prior.constrained {
            match convention {
                PullConvention::Exact => compat_asym(
                    value,
                    err_lo,
                    err_hi,
                    prior.value,
                    prior.sigma_lo,
                    prior.sigma_hi,
                ),
                PullConvention::CombineBugCompat => compat_asym_combine_bug_compat(
                    value,
                    err_lo,
                    err_hi,
                    prior.value,
                    prior.sigma_lo,
                    prior.sigma_hi,
                ),
            }
        } else {
            CompatDetails {
                pull: PullValue::Unconstrained,
                data_only_value: None,
                data_only_err: None,
            }
        };
        let approx_impact = match (rho_poi, sigma_poi) {
            (Some(rho), Some(s_poi)) if rho.is_finite() && s_poi.is_finite() => Some(
                linear_impact_with_convention(rho, s_poi, sigma_sym, convention),
            ),
            _ => None,
        };
        FitPulls {
            value,
            err_lo,
            err_hi,
            rel_diff,
            constraint_lo,
            constraint_hi,
            constraint,
            diff_pull,
            unconst_pull,
            compat,
            rho_poi,
            approx_impact,
        }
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
        let mut m = Map::new();
        m.insert("value".into(), json_num(self.value));
        m.insert("err_lo".into(), json_num(self.err_lo));
        m.insert("err_hi".into(), json_num(self.err_hi));
        m.insert("relDiffAsymErrs".into(), self.rel_diff.to_json());
        m.insert("diffPullAsym".into(), self.diff_pull.to_json());
        m.insert("unconstPullAsym".into(), self.unconst_pull.to_json());
        m.insert("compatAsym".into(), self.compat.pull.to_json());
        m.insert(
            "compat_data_only_value".into(),
            self.compat
                .data_only_value
                .map(json_num)
                .unwrap_or(Value::Null),
        );
        m.insert(
            "compat_data_only_err".into(),
            self.compat
                .data_only_err
                .map(json_num)
                .unwrap_or(Value::Null),
        );
        m.insert(
            "constraint".into(),
            self.constraint.map(json_num).unwrap_or(Value::Null),
        );
        m.insert(
            "constraint_lo".into(),
            self.constraint_lo.map(json_num).unwrap_or(Value::Null),
        );
        m.insert(
            "constraint_hi".into(),
            self.constraint_hi.map(json_num).unwrap_or(Value::Null),
        );
        m.insert(
            "rho_poi".into(),
            self.rho_poi.map(json_num).unwrap_or(Value::Null),
        );
        m.insert(
            "approx_impact".into(),
            self.approx_impact.map(json_num).unwrap_or(Value::Null),
        );
        Value::Object(m)
    }
}

/// Pull diagnostics for one nuisance parameter across background-only and/or signal-plus-background fits.
#[derive(Debug, Clone, PartialEq)]
pub struct PullRow {
    /// Parameter name.
    pub name: String,
    /// Pre-fit value and uncertainty metadata.
    pub prior: ParameterPrior,
    /// Pulls in the background-only fit (if present).
    pub fit_b: Option<FitPulls>,
    /// Pulls in the signal-plus-background fit (if present).
    pub fit_s: Option<FitPulls>,
}

impl PullRow {
    /// Primary fit entry used for sorting and single-fit summaries (`fit_s` if available, else `fit_b`).
    pub fn primary(&self) -> Option<&FitPulls> {
        self.fit_s.as_ref().or(self.fit_b.as_ref())
    }
}

/// Complete pull comparison table (`diffNuisances.py` equivalent) with sorting and text/Markdown/LaTeX/JSON export.
#[derive(Debug, Clone, PartialEq)]
pub struct PullTable {
    /// Name of the POI used for linear correlation impacts.
    pub poi: String,
    /// Best-fit POI value (when available from `fit_s` or the single fit).
    pub poi_value: Option<f64>,
    /// Best-fit POI uncertainty $\hat\sigma_\mu$ (when available).
    pub poi_error: Option<f64>,
    /// Active pull definition for formatting and `PullSort::AbsPull`.
    pub pull_def: PullDef,
    /// Formula convention (`Exact` default vs opt-in `CombineBugCompat`, `INF-04`).
    pub convention: PullConvention,
    /// Rows, one per non-POI floating parameter.
    pub rows: Vec<PullRow>,
}

impl PullTable {
    /// Build a `PullTable` from a full [`Diagnostics`] run (both `fit_b` and `fit_s`, if present)
    /// using [`PullConvention::Exact`]. When `diag.nuisance_profiles_b` / `diag.nuisance_profiles_s`
    /// are populated, uses their exact asymmetric 68% CL profile-likelihood errors automatically.
    pub fn from_diagnostics(model: &Model, diag: &Diagnostics, pull_def: PullDef) -> Self {
        Self::from_diagnostics_with_convention(model, diag, pull_def, PullConvention::Exact)
    }

    /// Like [`Self::from_diagnostics`], with an explicit [`PullConvention`] (`INF-04`).
    pub fn from_diagnostics_with_convention(
        model: &Model,
        diag: &Diagnostics,
        pull_def: PullDef,
        convention: PullConvention,
    ) -> Self {
        let poi = model.poi.clone();
        let fb = &diag.fit_b.result;
        let fs = diag.fit_s.as_ref().map(|e| &e.result);

        let (poi_value, poi_error, poi_idx_s) = fs
            .and_then(|res| {
                let idx = res.names.iter().position(|n| n == &poi)?;
                let var = res.covariance[(idx, idx)];
                let err = if var.is_finite() && var > 0.0 {
                    var.sqrt()
                } else {
                    res.errors[idx]
                };
                Some((Some(res.values[idx]), Some(err), Some(idx)))
            })
            .unwrap_or((None, None, None));

        let mut rows = Vec::new();
        for (k, name) in model.names.iter().enumerate() {
            if name == &poi {
                continue;
            }
            let in_b = fb.names.iter().position(|n| n == name);
            let in_s = fs.and_then(|res| res.names.iter().position(|n| n == name));
            if in_b.is_none() && in_s.is_none() {
                continue;
            }
            let prior = prior_of(model, k);
            let fit_b = in_b.map(|i| {
                let (err_lo, err_hi) = match diag.nuisance_profile_b(name) {
                    Some(prof) => (prof.profile_err_lo, prof.profile_err_hi),
                    None => {
                        let e = fb.errors[i].abs();
                        (e, e)
                    }
                };
                FitPulls::compute_with_convention(
                    fb.values[i],
                    err_lo,
                    err_hi,
                    prior,
                    None,
                    None,
                    convention,
                )
            });
            let fit_s = in_s.and_then(|i| {
                let res = fs?;
                let (err_lo, err_hi) = match diag.nuisance_profile_s(name) {
                    Some(prof) => (prof.profile_err_lo, prof.profile_err_hi),
                    None => {
                        let e = res.errors[i].abs();
                        (e, e)
                    }
                };
                let rho = poi_idx_s.and_then(|p| correlation_between(res, i, p));
                Some(FitPulls::compute_with_convention(
                    res.values[i],
                    err_lo,
                    err_hi,
                    prior,
                    rho,
                    poi_error,
                    convention,
                ))
            });
            rows.push(PullRow {
                name: name.clone(),
                prior,
                fit_b,
                fit_s,
            });
        }

        PullTable {
            poi,
            poi_value,
            poi_error,
            pull_def,
            convention,
            rows,
        }
    }

    /// Build a `PullTable` from a single [`FitResult`] (stored in `fit_s` when the POI floats, or `fit_b` when fixed)
    /// using [`PullConvention::Exact`].
    pub fn from_fit(
        model: &Model,
        fit: &FitResult,
        pull_def: PullDef,
        poi_name: Option<&str>,
    ) -> Self {
        Self::from_fit_with_convention(model, fit, pull_def, poi_name, PullConvention::Exact)
    }

    /// Like [`Self::from_fit`], with an explicit [`PullConvention`] (`INF-04`).
    pub fn from_fit_with_convention(
        model: &Model,
        fit: &FitResult,
        pull_def: PullDef,
        poi_name: Option<&str>,
        convention: PullConvention,
    ) -> Self {
        let poi = poi_name.unwrap_or(&model.poi).to_string();
        let poi_idx = fit.names.iter().position(|n| n == &poi);
        let (poi_value, poi_error) = match poi_idx {
            Some(idx) => {
                let var = fit.covariance[(idx, idx)];
                let err = if var.is_finite() && var > 0.0 {
                    var.sqrt()
                } else {
                    fit.errors[idx]
                };
                (Some(fit.values[idx]), Some(err))
            }
            None => (None, None),
        };
        let is_sb = poi_idx.is_some();

        let mut rows = Vec::new();
        for (i, name) in fit.names.iter().enumerate() {
            if name == &poi {
                continue;
            }
            let Some(k) = model.names.iter().position(|n| n == name) else {
                continue;
            };
            let prior = prior_of(model, k);
            let err = fit.errors[i].abs();
            let rho = poi_idx.and_then(|p| correlation_between(fit, i, p));
            let fp = FitPulls::compute_with_convention(
                fit.values[i],
                err,
                err,
                prior,
                rho,
                poi_error,
                convention,
            );
            rows.push(PullRow {
                name: name.clone(),
                prior,
                fit_b: (!is_sb).then_some(fp),
                fit_s: is_sb.then_some(fp),
            });
        }

        PullTable {
            poi,
            poi_value,
            poi_error,
            pull_def,
            convention,
            rows,
        }
    }

    /// Build a `PullTable` from profile-likelihood [`Impacts`], using each parameter's asymmetric 68% CL intervals
    /// and [`PullConvention::Exact`].
    pub fn from_impacts(imp: &Impacts, pull_def: PullDef) -> Self {
        Self::from_impacts_with_convention(imp, pull_def, PullConvention::Exact)
    }

    /// Like [`Self::from_impacts`], with an explicit [`PullConvention`] (`INF-04`).
    pub fn from_impacts_with_convention(
        imp: &Impacts,
        pull_def: PullDef,
        convention: PullConvention,
    ) -> Self {
        let [r_lo, r_hat, r_hi] = imp.poi_fit;
        let poi_err = 0.5 * ((r_hi - r_hat).abs() + (r_hat - r_lo).abs());
        let mut rows = Vec::new();
        for p in &imp.params {
            let [pre_lo, pre_val, pre_hi] = p.prefit;
            let [fit_lo, fit_val, fit_hi] = p.fit;
            let s0_lo = (pre_val - pre_lo).abs();
            let s0_hi = (pre_hi - pre_val).abs();
            let prior = ParameterPrior {
                value: pre_val,
                sigma_lo: if p.constrained { s0_lo } else { 0.0 },
                sigma_hi: if p.constrained { s0_hi } else { 0.0 },
                constrained: p.constrained,
                kind: p.prior_kind,
            };
            let err_lo = (fit_val - fit_lo).abs();
            let err_hi = (fit_hi - fit_val).abs();
            let dr_hi = p.r[2] - r_hat;
            let dr_lo = p.r[0] - r_hat;
            let signed_impact = if dr_hi.abs() >= dr_lo.abs() {
                dr_hi
            } else {
                -dr_lo
            };
            let rho = if poi_err > 0.0 {
                Some((signed_impact / poi_err).clamp(-1.0, 1.0))
            } else {
                None
            };
            let mut fp = FitPulls::compute_with_convention(
                fit_val,
                err_lo,
                err_hi,
                prior,
                rho,
                Some(poi_err),
                convention,
            );
            // Preserve the exact signed profile-likelihood impact magnitude from Impacts under Exact;
            // under CombineBugCompat, `compute_with_convention` already applies the extra sigma_theta factor.
            if convention == PullConvention::Exact {
                fp.approx_impact = Some(signed_impact);
            }
            rows.push(PullRow {
                name: p.name.clone(),
                prior,
                fit_b: None,
                fit_s: Some(fp),
            });
        }
        PullTable {
            poi: imp.poi.clone(),
            poi_value: Some(r_hat),
            poi_error: Some(poi_err),
            pull_def,
            convention,
            rows,
        }
    }

    /// Sort rows in place by `sort` (ties broken alphabetically by parameter name).
    pub fn sort_by(&mut self, sort: PullSort) {
        let def = self.pull_def;
        self.rows.sort_by(|a, b| {
            let ord = match sort {
                PullSort::Name => a.name.cmp(&b.name),
                PullSort::AbsPull => {
                    let ka = a.primary().and_then(|p| p.pull(def).value()).map(f64::abs);
                    let kb = b.primary().and_then(|p| p.pull(def).value()).map(f64::abs);
                    cmp_opt_desc(ka, kb)
                }
                PullSort::Constraint => {
                    let ka = a.primary().and_then(|p| p.constraint);
                    let kb = b.primary().and_then(|p| p.constraint);
                    cmp_opt_asc(ka, kb)
                }
                PullSort::Impact => {
                    let ka = a.primary().and_then(|p| p.approx_impact).map(f64::abs);
                    let kb = b.primary().and_then(|p| p.approx_impact).map(f64::abs);
                    cmp_opt_desc(ka, kb)
                }
            };
            ord.then_with(|| a.name.cmp(&b.name))
        });
    }

    /// Return a sorted copy of this table.
    pub fn sorted(&self, sort: PullSort) -> Self {
        let mut copy = self.clone();
        copy.sort_by(sort);
        copy
    }

    /// Plain-text formatted table (`diffNuisances.py` style).
    ///
    /// When `pull_def == PullDef::CompatAsym`, includes the deconvolved unconstrained data-only
    /// estimate columns `(theta_D, sigma_D)` alongside the compatibility pull so the table exposes
    /// the extra diagnostic information beyond `diffPullAsym` (`INF-04`).
    pub fn format_text(&self, top: Option<usize>) -> String {
        let shown = top.unwrap_or(self.rows.len()).min(self.rows.len());
        let rows = &self.rows[..shown];
        let has_b = rows.iter().any(|r| r.fit_b.is_some());
        let has_s = rows.iter().any(|r| r.fit_s.is_some());
        let show_compat = self.pull_def == PullDef::CompatAsym;
        let name_w = rows.iter().map(|r| r.name.len()).max().unwrap_or(9).max(9);

        let mut header = format!("{:<name_w$}", "parameter");
        if has_b {
            header.push_str(&format!("  {:>16} {:>10}", "b-only pull", "b-only s/s0"));
            if show_compat {
                header.push_str(&format!(" {:>12} {:>12}", "b-only th_D", "b-only sig_D"));
            }
        }
        if has_s {
            header.push_str(&format!("  {:>16} {:>10}", "s+b pull", "s+b s/s0"));
            if show_compat {
                header.push_str(&format!(" {:>12} {:>12}", "s+b th_D", "s+b sig_D"));
            }
            header.push_str(&format!(
                " {:>9} {:>11}",
                format!("rho({})", self.poi),
                format!("d{} (lin)", self.poi)
            ));
        }
        let mut lines = vec![
            format!("Pull definition: {}", self.pull_def.as_str()),
            header.clone(),
            "-".repeat(header.len()),
        ];

        for row in rows {
            let mut line = format!("{:<name_w$}", row.name);
            if has_b {
                let (p, c) = format_fit_pair(row.fit_b.as_ref(), self.pull_def);
                line.push_str(&format!("  {:>16} {:>10}", p, c));
                if show_compat {
                    let (td, sd) = format_compat_data_only(row.fit_b.as_ref());
                    line.push_str(&format!(" {:>12} {:>12}", td, sd));
                }
            }
            if has_s {
                let (p, c) = format_fit_pair(row.fit_s.as_ref(), self.pull_def);
                line.push_str(&format!("  {:>16} {:>10}", p, c));
                if show_compat {
                    let (td, sd) = format_compat_data_only(row.fit_s.as_ref());
                    line.push_str(&format!(" {:>12} {:>12}", td, sd));
                }
                let rho = row
                    .fit_s
                    .and_then(|f| f.rho_poi)
                    .map(|v| format!("{v:+.3}"))
                    .unwrap_or_else(|| "-".into());
                let imp = row
                    .fit_s
                    .and_then(|f| f.approx_impact)
                    .map(|v| format!("{v:+.4}"))
                    .unwrap_or_else(|| "-".into());
                line.push_str(&format!(" {:>9} {:>11}", rho, imp));
            }
            lines.push(line);
        }
        lines.join("\n")
    }

    /// GitHub-flavored Markdown table.
    pub fn format_markdown(&self, top: Option<usize>) -> String {
        let shown = top.unwrap_or(self.rows.len()).min(self.rows.len());
        let rows = &self.rows[..shown];
        let has_b = rows.iter().any(|r| r.fit_b.is_some());
        let has_s = rows.iter().any(|r| r.fit_s.is_some());
        let show_compat = self.pull_def == PullDef::CompatAsym;

        let mut cols = vec!["Parameter".to_string(), "Prior".to_string()];
        let mut align = vec!["---".to_string(), "---".to_string()];
        if has_b {
            cols.push(format!("B-only ({})", self.pull_def.as_str()));
            cols.push("B-only σ/σ₀".to_string());
            align.extend(["---:".to_string(), "---:".to_string()]);
            if show_compat {
                cols.push("B-only θ_D".to_string());
                cols.push("B-only σ_D".to_string());
                align.extend(["---:".to_string(), "---:".to_string()]);
            }
        }
        if has_s {
            cols.push(format!("S+B ({})", self.pull_def.as_str()));
            cols.push("S+B σ/σ₀".to_string());
            align.extend(["---:".to_string(), "---:".to_string()]);
            if show_compat {
                cols.push("S+B θ_D".to_string());
                cols.push("S+B σ_D".to_string());
                align.extend(["---:".to_string(), "---:".to_string()]);
            }
            cols.push(format!("ρ(θ, {})", self.poi));
            cols.push(format!("Δ{} (linear)", self.poi));
            align.extend(["---:".to_string(), "---:".to_string()]);
        }

        let mut lines = vec![
            format!("| {} |", cols.join(" | ")),
            format!("| {} |", align.join(" | ")),
        ];
        for row in rows {
            let mut cells = vec![
                format!("`{}`", row.name),
                row.prior.kind.as_str().to_string(),
            ];
            if has_b {
                let (p, c) = format_fit_pair(row.fit_b.as_ref(), self.pull_def);
                cells.push(p);
                cells.push(c);
                if show_compat {
                    let (td, sd) = format_compat_data_only(row.fit_b.as_ref());
                    cells.push(td);
                    cells.push(sd);
                }
            }
            if has_s {
                let (p, c) = format_fit_pair(row.fit_s.as_ref(), self.pull_def);
                cells.push(p);
                cells.push(c);
                if show_compat {
                    let (td, sd) = format_compat_data_only(row.fit_s.as_ref());
                    cells.push(td);
                    cells.push(sd);
                }
                cells.push(
                    row.fit_s
                        .and_then(|f| f.rho_poi)
                        .map(|v| format!("{v:+.3}"))
                        .unwrap_or_else(|| "-".into()),
                );
                cells.push(
                    row.fit_s
                        .and_then(|f| f.approx_impact)
                        .map(|v| format!("{v:+.4}"))
                        .unwrap_or_else(|| "-".into()),
                );
            }
            lines.push(format!("| {} |", cells.join(" | ")));
        }
        lines.join("\n")
    }

    /// Publication-ready LaTeX `tabular` environment (escaping special TeX characters in parameter names).
    pub fn format_latex(&self, top: Option<usize>) -> String {
        let shown = top.unwrap_or(self.rows.len()).min(self.rows.len());
        let rows = &self.rows[..shown];
        let has_b = rows.iter().any(|r| r.fit_b.is_some());
        let has_s = rows.iter().any(|r| r.fit_s.is_some());
        let show_compat = self.pull_def == PullDef::CompatAsym;

        let mut col_spec = String::from("l");
        let mut headers = vec!["Parameter".to_string()];
        if has_b {
            col_spec.push_str("rr");
            headers.push(format!("B-only ({})", latex_escape(self.pull_def.as_str())));
            headers.push(r"B-only $\hat{\sigma}/\sigma_0$".to_string());
            if show_compat {
                col_spec.push_str("rr");
                headers.push(r"B-only $\hat{\theta}_D$".to_string());
                headers.push(r"B-only $\sigma_D$".to_string());
            }
        }
        if has_s {
            col_spec.push_str("rr");
            headers.push(format!("S+B ({})", latex_escape(self.pull_def.as_str())));
            headers.push(r"S+B $\hat{\sigma}/\sigma_0$".to_string());
            if show_compat {
                col_spec.push_str("rr");
                headers.push(r"S+B $\hat{\theta}_D$".to_string());
                headers.push(r"S+B $\sigma_D$".to_string());
            }
            col_spec.push_str("rr");
            headers.push(format!(r"$\rho(\theta, {})$", latex_escape(&self.poi)));
            headers.push(format!(r"$\Delta \hat{{{}}}$", latex_escape(&self.poi)));
        }

        let mut lines = vec![
            format!(r"\begin{{tabular}}{{{col_spec}}}"),
            r"\hline".to_string(),
            format!(r"{} \\", headers.join(" & ")),
            r"\hline".to_string(),
        ];

        for row in rows {
            let mut cells = vec![latex_escape(&row.name)];
            if has_b {
                let (p, c) = format_fit_pair_latex(row.fit_b.as_ref(), self.pull_def);
                cells.push(p);
                cells.push(c);
                if show_compat {
                    let (td, sd) = format_compat_data_only_latex(row.fit_b.as_ref());
                    cells.push(td);
                    cells.push(sd);
                }
            }
            if has_s {
                let (p, c) = format_fit_pair_latex(row.fit_s.as_ref(), self.pull_def);
                cells.push(p);
                cells.push(c);
                if show_compat {
                    let (td, sd) = format_compat_data_only_latex(row.fit_s.as_ref());
                    cells.push(td);
                    cells.push(sd);
                }
                cells.push(
                    row.fit_s
                        .and_then(|f| f.rho_poi)
                        .map(|v| format!("${v:+.3}$"))
                        .unwrap_or_else(|| "--".into()),
                );
                cells.push(
                    row.fit_s
                        .and_then(|f| f.approx_impact)
                        .map(|v| format!("${v:+.4}$"))
                        .unwrap_or_else(|| "--".into()),
                );
            }
            lines.push(format!(r"{} \\", cells.join(" & ")));
        }

        lines.push(r"\hline".to_string());
        lines.push(r"\end{tabular}".to_string());
        lines.join("\n")
    }

    /// Structured JSON export containing all four pull definitions, deconvolved data-only estimates, constraints,
    /// correlations, and exact linear impacts.
    pub fn to_json(&self) -> Value {
        let rows: Vec<Value> = self
            .rows
            .iter()
            .map(|r| {
                let mut m = Map::new();
                m.insert("name".into(), json!(r.name));
                m.insert(
                    "prior".into(),
                    json!({
                        "value": json_num(r.prior.value),
                        "sigma_lo": json_num(r.prior.sigma_lo),
                        "sigma_hi": json_num(r.prior.sigma_hi),
                        "constrained": r.prior.constrained,
                        "kind": r.prior.kind.as_str(),
                    }),
                );
                if let Some(fb) = &r.fit_b {
                    m.insert("fit_b".into(), fb.to_json());
                }
                if let Some(fs) = &r.fit_s {
                    m.insert("fit_s".into(), fs.to_json());
                }
                Value::Object(m)
            })
            .collect();

        json!({
            "poi": self.poi,
            "poi_value": self.poi_value.map(json_num).unwrap_or(Value::Null),
            "poi_error": self.poi_error.map(json_num).unwrap_or(Value::Null),
            "pull_def": self.pull_def.as_str(),
            "convention": self.convention.as_str(),
            "rows": rows,
        })
    }
}

fn correlation_between(fit: &FitResult, i: usize, j: usize) -> Option<f64> {
    let vi = fit.covariance[(i, i)];
    let vj = fit.covariance[(j, j)];
    let cij = fit.covariance[(i, j)];
    if vi.is_finite() && vj.is_finite() && cij.is_finite() && vi > 0.0 && vj > 0.0 {
        Some((cij / (vi * vj).sqrt()).clamp(-1.0, 1.0))
    } else {
        None
    }
}

fn cmp_opt_desc(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn cmp_opt_asc(a: Option<f64>, b: Option<f64>) -> Ordering {
    match (a, b) {
        (Some(x), Some(y)) => x.total_cmp(&y),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn poisson_prior_errors(gobs: f64) -> (f64, f64) {
    // 68.27% central Garwood / Gamma-quantile interval for Poisson(gobs | theta), smooth for
    // both integer gmN counts and continuous Asimov global observables.
    const TAIL: f64 = 0.158_655_253_931_457_07;
    if !gobs.is_finite() || gobs < 0.0 {
        let s = gobs.abs().max(1.0).sqrt();
        return (s, s);
    }
    let sigma_lo = if gobs > 0.0 {
        ChiSquared::new(2.0 * gobs)
            .ok()
            .map(|d| (gobs - 0.5 * d.inverse_cdf(TAIL)).max(0.0))
            .filter(|v| v.is_finite())
            .unwrap_or_else(|| gobs.sqrt())
    } else {
        0.0
    };
    let sigma_hi = ChiSquared::new(2.0 * (gobs + 1.0))
        .ok()
        .map(|d| (0.5 * d.inverse_cdf(1.0 - TAIL) - gobs).max(0.0))
        .filter(|v| v.is_finite())
        .unwrap_or_else(|| gobs.max(1.0).sqrt());
    (sigma_lo, sigma_hi)
}

fn format_fit_pair(fp: Option<&FitPulls>, def: PullDef) -> (String, String) {
    match fp {
        Some(f) => (
            f.pull(def).format_short(),
            f.constraint.map(|c| g(c, 3)).unwrap_or_else(|| "-".into()),
        ),
        None => ("-".into(), "-".into()),
    }
}

fn format_compat_data_only(fp: Option<&FitPulls>) -> (String, String) {
    match fp {
        Some(f) => (
            f.compat
                .data_only_value
                .filter(|v| v.is_finite())
                .map(|v| format!("{v:+.3}"))
                .unwrap_or_else(|| "-".into()),
            f.compat
                .data_only_err
                .filter(|v| v.is_finite())
                .map(|v| g(v, 3))
                .unwrap_or_else(|| "-".into()),
        ),
        None => ("-".into(), "-".into()),
    }
}

fn format_fit_pair_latex(fp: Option<&FitPulls>, def: PullDef) -> (String, String) {
    match fp {
        Some(f) => {
            let p = match f.pull(def) {
                PullValue::Defined(v) => format!("${v:+.3}$"),
                other => latex_escape(&other.format_short()),
            };
            let c = f
                .constraint
                .map(|v| format!("${}$", g(v, 3)))
                .unwrap_or_else(|| "--".into());
            (p, c)
        }
        None => ("--".into(), "--".into()),
    }
}

fn format_compat_data_only_latex(fp: Option<&FitPulls>) -> (String, String) {
    match fp {
        Some(f) => (
            f.compat
                .data_only_value
                .filter(|v| v.is_finite())
                .map(|v| format!("${v:+.3}$"))
                .unwrap_or_else(|| "--".into()),
            f.compat
                .data_only_err
                .filter(|v| v.is_finite())
                .map(|v| format!("${}$", g(v, 3)))
                .unwrap_or_else(|| "--".into()),
        ),
        None => ("--".into(), "--".into()),
    }
}

fn latex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '_' => out.push_str(r"\_"),
            '%' => out.push_str(r"\%"),
            '&' => out.push_str(r"\&"),
            '#' => out.push_str(r"\#"),
            '$' => out.push_str(r"\$"),
            '~' => out.push_str(r"\textasciitilde{}"),
            '^' => out.push_str(r"\textasciicircum{}"),
            _ => out.push(ch),
        }
    }
    out
}

fn json_num(x: f64) -> Value {
    serde_json::Number::from_f64(x)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}
