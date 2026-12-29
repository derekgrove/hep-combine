//! Densities in a single observable as the tree operations of [`super::Pdf`] see them
//! ([`LeafPdf`]), and the common form of those with a fixed number of parameters ([`ShapePdf`]).

use super::{value_or_nan, ParamRef};
use crate::fit::Rng;

/// Helper to read `domain[obs_idx]` and validate `lo < hi` with finite bounds.
#[inline]
pub(crate) fn domain_1d(domain: &[(f64, f64)], obs_idx: usize) -> Result<(f64, f64), String> {
    let &(lo, hi) = domain.get(obs_idx).ok_or_else(|| {
        format!(
            "observable index {obs_idx} out of bounds for domain of length {}",
            domain.len()
        )
    })?;
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Err(format!("invalid 1D domain [{lo}, {hi}] for obs {obs_idx}"));
    }
    Ok((lo, hi))
}

/// Exact draws from a density, `None` if its kind has no direct sampler.
pub(crate) type Draws = Result<Option<Vec<f64>>, String>;

/// A density in the single observable [`Self::obs_idx`], apart from its value and integral.
///
/// `cond_x` holds the observables that the parameters may be conditioned on.
pub(crate) trait LeafPdf {
    fn obs_idx(&self) -> usize;

    /// Points on and around the peak, to seed the majorant of the rejection sampler.
    fn hints(&self, _cond_x: &[f64], _params: &[f64]) -> Vec<f64> {
        Vec::new()
    }

    /// `(centre, scale)` of narrow peaks and steep edges.
    fn features(
        &self,
        _cond_x: &[f64],
        _domain: &[(f64, f64)],
        _params: &[f64],
    ) -> Vec<(f64, f64)> {
        Vec::new()
    }

    /// Junctions, end points and jumps, which quadrature panels must not straddle.
    fn breakpoints(&self, _cond_x: &[f64], _domain: &[(f64, f64)], _params: &[f64]) -> Vec<f64> {
        Vec::new()
    }

    /// `n` exact draws within `range`.
    fn sample_1d(
        &self,
        _cond_x: &[f64],
        _range: (f64, f64),
        _params: &[f64],
        _n: usize,
        _rng: &mut Rng,
    ) -> Draws {
        Ok(None)
    }
}

/// A function value with its partial derivatives in `N` parameters.
pub(crate) type WithPartials<const N: usize> = (f64, [f64; N]);

/// A density in one observable with `N` parameters, written in terms of the parameter *values*
/// (in the order of [`super::params`]).
///
/// The free functions of this module evaluate the parameter expressions and chain the partial
/// derivatives into the gradient over all model parameters.
pub(crate) trait ShapePdf<const N: usize> {
    /// Unnormalized density at the finite point `x` for finite parameters `p`; zero outside its
    /// support and for invalid parameters. The derivatives only matter with `want_grad`.
    fn density(&self, x: f64, p: [f64; N], want_grad: bool) -> WithPartials<N>;

    /// Integral of [`Self::density`] over `[lo, hi]`, or which parameter is invalid.
    fn area(
        &self,
        lo: f64,
        hi: f64,
        p: [f64; N],
        want_grad: bool,
    ) -> Result<WithPartials<N>, String>;

    /// Whether [`Self::area`] is chained in the reverse order of the parameters. Only the rounding
    /// of the gradient depends on it, where several parameters depend on the same variable.
    const REVERSE_AREA_CHAIN: bool = false;

    /// See [`LeafPdf::hints`].
    fn hints_for(&self, _p: [f64; N]) -> Vec<f64> {
        Vec::new()
    }

    /// See [`LeafPdf::features`]. Entries without a finite centre and a finite positive scale are
    /// dropped. `range` is the domain, if it is known and valid.
    fn features_for(&self, _p: [f64; N], _range: Option<(f64, f64)>) -> Vec<(f64, f64)> {
        Vec::new()
    }

    /// See [`LeafPdf::breakpoints`].
    fn breakpoints_for(&self, _p: [f64; N], _range: Option<(f64, f64)>) -> Vec<f64> {
        Vec::new()
    }

    /// See [`LeafPdf::sample_1d`].
    fn draws(&self, _lo: f64, _hi: f64, _p: [f64; N], _n: usize, _rng: &mut Rng) -> Draws {
        Ok(None)
    }
}

/// `value` with `partials()`, which are taken as zero where the value is zero or not finite.
#[inline]
pub(super) fn with_partials<const N: usize>(
    value: f64,
    want_grad: bool,
    partials: impl FnOnce() -> [f64; N],
) -> WithPartials<N> {
    if want_grad && value > 0.0 && value.is_finite() {
        (value, partials())
    } else {
        (value, [0.0; N])
    }
}

/// Accumulate `Σ_k partials[k] * d refs[k] / d params`.
#[inline]
pub(super) fn chain_partials(
    refs: &[&ParamRef],
    partials: &[f64],
    x: &[f64],
    params: &[f64],
    grad_out: &mut [f64],
) {
    for (param, &partial) in refs.iter().zip(partials) {
        param.accum_grad_at(x, params, partial, grad_out);
    }
}

#[inline]
pub(super) fn shape_value<const N: usize>(
    shape: &impl ShapePdf<N>,
    obs_idx: usize,
    refs: [&ParamRef; N],
    x: &[f64],
    params: &[f64],
    grad_out: &mut [f64],
) -> f64 {
    let xv = value_or_nan(x, obs_idx);
    let p = refs.map(|param| param.eval_at(x, params));
    if !xv.is_finite() || !p.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    let want_grad = !grad_out.is_empty();
    let (value, partials) = shape.density(xv, p, want_grad);
    if want_grad {
        chain_partials(&refs, &partials, x, params, grad_out);
    }
    value
}

#[inline]
pub(super) fn shape_integral<const N: usize, S: ShapePdf<N>>(
    shape: &S,
    (lo, hi): (f64, f64),
    refs: [&ParamRef; N],
    cond_x: &[f64],
    params: &[f64],
    grad_out: &mut [f64],
) -> Result<f64, String> {
    let p = refs.map(|param| param.eval_at(cond_x, params));
    let want_grad = !grad_out.is_empty();
    let (integral, partials) = shape.area(lo, hi, p, want_grad)?;
    if want_grad && S::REVERSE_AREA_CHAIN {
        for (param, partial) in refs.iter().zip(partials).rev() {
            param.accum_grad_at(cond_x, params, partial, grad_out);
        }
    } else if want_grad {
        chain_partials(&refs, &partials, cond_x, params, grad_out);
    }
    Ok(integral)
}

pub(super) fn shape_features<const N: usize>(
    shape: &impl ShapePdf<N>,
    p: [f64; N],
    range: Option<(f64, f64)>,
) -> Vec<(f64, f64)> {
    let mut features = shape.features_for(p, range);
    features.retain(|(centre, scale)| centre.is_finite() && scale.is_finite() && *scale > 0.0);
    features
}
