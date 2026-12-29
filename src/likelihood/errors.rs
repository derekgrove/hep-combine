//! Error text of the root finder and of kernels without typed errors, classified as [`EngineError`]s (`ARCH-04`).

use crate::error::{has_diagnostic_phrase, sanitize_diagnostic_text, EngineError};

/// The [`EngineError`] for a failure of [`crate::roots::brentq`]: `NonFinite`, `OutOfDomain` (no change of sign) or
/// `NonConvergence`.
pub fn map_brentq_error(context: &str, err: String) -> EngineError {
    let lower = err.to_ascii_lowercase();
    if lower.contains("non-finite") || lower.contains("nan") {
        EngineError::non_finite(context, err)
    } else if lower.contains("different signs") {
        EngineError::out_of_domain(context, err)
    } else {
        EngineError::non_convergence(context, err)
    }
}

/// The [`EngineError`] for an error text of a [`ProfileableLikelihood`](super::ProfileableLikelihood). Quoted names
/// and paths in the text are left out of the classification, whatever words they contain (`CLI-16`).
pub fn map_likelihood_error(context: &str, err: String) -> EngineError {
    let diagnostic = sanitize_diagnostic_text(&err);
    let says = |phrases: &[&str]| has_diagnostic_phrase(&diagnostic, phrases);
    if says(&["not supported", "unsupported"]) {
        EngineError::unsupported(context, err)
    } else if says(&["nan", "non-finite", "not finite"]) {
        EngineError::non_finite(context, err)
    } else if says(&[
        "singular hessian",
        "singular matrix",
        "singular covariance",
        "not positive definite",
        "non-positive-definite",
        "indefinite hessian",
    ]) {
        EngineError::singular_hessian(context, err)
    } else if says(&[
        "did not converge",
        "not converged",
        "failed to bracket",
        "bracketing failed",
        "no upper limit",
    ]) {
        EngineError::non_convergence(context, err)
    } else if says(&[
        "out of domain",
        "out of bounds",
        "exceeds upper bound",
        "no observed limit",
        "no limit crossing",
    ]) {
        EngineError::out_of_domain(context, err)
    } else if says(&[
        "unknown parameter",
        "unknown poi",
        "no such parameter",
        "invalid",
        "must be finite",
        "must be >=",
        "must be > 0",
        "has no poi",
    ]) {
        EngineError::invalid_argument(context, err)
    } else {
        EngineError::non_convergence(context, err)
    }
}
