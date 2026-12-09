//! Shared helpers for `hep-combine` integration tests.

/// Assert that `actual` and `expected` are both finite and satisfy
/// `|actual - expected| <= abs_tol.max(rel_tol * expected.abs())`.
///
/// Argument order is always `(actual, expected, abs_tol, rel_tol, label)`:
/// - Pass `rel_tol = 0.0` for a pure absolute tolerance check.
/// - Pass `abs_tol = 0.0` for a pure relative tolerance check.
#[track_caller]
pub fn assert_close(actual: f64, expected: f64, abs_tol: f64, rel_tol: f64, label: &str) {
    assert!(
        actual.is_finite() && expected.is_finite(),
        "{label}: non-finite value (actual={actual}, expected={expected})"
    );
    let diff = (actual - expected).abs();
    let bound = abs_tol.max(rel_tol * expected.abs());
    assert!(
        diff <= bound,
        "{label}: actual={actual:.12e}, expected={expected:.12e}, diff={diff:.3e} > tol={bound:.3e} \
         (abs_tol={abs_tol:.3e}, rel_tol={rel_tol:.3e})"
    );
}
