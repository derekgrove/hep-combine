//! Finding where a function that falls away from the best fit becomes negative, on either side of it, and the crossing
//! itself.

use super::map_brentq_error;
use crate::error::{EngineError, EngineResult};
use crate::pyfmt::g;
use crate::roots::brentq;

/// Doublings of the distance from the origin before a search gives up.
const MAX_DOUBLINGS: usize = 60;
/// Bisections between the last point where the function is finite and the first where it is not.
const MAX_BISECTIONS: usize = 50;

/// The zero of `f` between `lo` and `hi`, to the accuracy of every limit; errors are about `context`.
pub(super) fn crossing(
    context: &str,
    f: &mut dyn FnMut(f64) -> f64,
    lo: f64,
    hi: f64,
) -> EngineResult<f64> {
    brentq(f, lo, hi, 1e-9, 1e-7, 100).map_err(|e| map_brentq_error(context, e))
}

/// Two points around the zero of `f` above `lo`, for an `f` that is positive below its zero and negative above it.
/// With a good `estimate` of the zero they are near it; without one, the search goes up from `lo`, first by `step`.
pub(super) fn bracket_from(
    f: &mut dyn FnMut(f64) -> f64,
    lo: f64,
    estimate: Option<f64>,
    step: f64,
) -> EngineResult<(f64, f64)> {
    let estimate = estimate
        .filter(|estimate| *estimate > lo)
        .map(|estimate| (estimate, f(estimate)))
        .filter(|(_, value)| value.is_finite());
    let Some((estimate, value)) = estimate else {
        return Ok((lo, bracket_above_typed(f, lo, step)?));
    };
    let distance = estimate - lo;
    if value <= 0.0 {
        let nearer = lo + 0.82 * distance;
        let value = f(nearer);
        return Ok(if value > 0.0 {
            (nearer, estimate)
        } else if value <= 0.0 {
            (lo, nearer)
        } else {
            (lo, estimate)
        });
    }
    let farther = lo + 1.18 * distance;
    let value = f(farther);
    if value <= 0.0 {
        return Ok((estimate, farther));
    }
    let from = if value.is_finite() { farther } else { estimate };
    Ok((from, bracket_above_typed(f, from, distance)?))
}

/// Where the function of a search stops being finite.
struct Edge {
    /// The farthest point known to have a finite value.
    finite: f64,
    /// The nearest point known to have none.
    beyond: f64,
}

/// Bisect between `finite`, where `f` is finite and not negative, and `beyond`, where it is not finite: a point where
/// `f` is negative after all, or the edge.
fn negative_before_edge(
    f: &mut dyn FnMut(f64) -> f64,
    mut finite: f64,
    mut beyond: f64,
) -> Result<f64, Edge> {
    for _ in 0..MAX_BISECTIONS {
        let middle = 0.5 * (finite + beyond);
        if middle == finite || middle == beyond {
            break;
        }
        let value = f(middle);
        if !value.is_finite() {
            beyond = middle;
        } else if value < 0.0 {
            return Ok(middle);
        } else {
            finite = middle;
        }
    }
    Err(Edge { finite, beyond })
}

fn check_start(context: &str, origin: f64, step: f64) -> EngineResult<()> {
    if origin.is_finite() && step.is_finite() {
        return Ok(());
    }
    Err(EngineError::non_finite(
        context,
        format!("non-finite start (origin = {origin}, step = {step})"),
    ))
}

/// [`bracket_above_typed`] with the error as text.
pub fn bracket_above(f: &mut dyn FnMut(f64) -> f64, origin: f64, step: f64) -> Result<f64, String> {
    bracket_above_typed(f, origin, step).map_err(String::from)
}

/// Find an `r > origin` where `f(r) < 0`, for an `f` that is positive below its zero and negative above it, doubling
/// the distance from `origin` from `step` on.
///
/// Where `f` is not finite (a failed conditional fit, a wall where the likelihood is infinite), the search bisects back
/// for a zero before that point. A value that is not finite never counts as negative (`INF-07`): without a zero the
/// result is an [`EngineError::NonFinite`].
pub fn bracket_above_typed(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
) -> EngineResult<f64> {
    check_start("bracket_above", origin, step)?;
    let mut previous = origin;
    let mut offset = step.max(1e-6);
    for _ in 0..MAX_DOUBLINGS {
        let probe = origin + offset;
        let value = f(probe);
        if !value.is_finite() {
            return negative_before_edge(f, previous, probe).map_err(|edge| {
                EngineError::non_finite(
                    "",
                    format!(
                        "profile fit failed / non-finite CLs or test statistic at r = {} (no finite crossing before boundary near r = {})",
                        g(edge.beyond, 6),
                        g(edge.finite, 6)
                    ),
                )
            });
        }
        if value < 0.0 {
            return Ok(probe);
        }
        previous = probe;
        offset *= 2.0;
    }
    Err(EngineError::non_convergence(
        "",
        format!("no upper limit below r = {}", g(origin + offset, 6)),
    ))
}

/// Find an `r < origin` where `f(r) < 0`, doubling the distance from `origin` from `step` on, but not below `lo_limit`.
///
/// Where `f` is not finite, the search bisects back for a zero before that point; without one, the result is the last
/// point where `f` is finite.
pub fn bracket_below_typed(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
    lo_limit: f64,
) -> EngineResult<f64> {
    check_start("bracket_below", origin, step)?;
    let no_crossing = |above: f64| {
        EngineError::out_of_domain("", format!("no limit crossing above r = {}", g(above, 6)))
    };
    let mut previous = origin;
    let mut offset = step.max(1e-6);
    for _ in 0..MAX_DOUBLINGS {
        let probe = (origin - offset).max(lo_limit);
        let value = f(probe);
        if !value.is_finite() {
            return Ok(negative_before_edge(f, previous, probe).unwrap_or_else(|edge| edge.finite));
        }
        if value < 0.0 {
            return Ok(probe);
        }
        if probe <= lo_limit {
            return Err(no_crossing(lo_limit));
        }
        previous = probe;
        offset *= 2.0;
    }
    Err(no_crossing(origin - offset))
}
