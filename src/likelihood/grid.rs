//! Limits from a grid of single points (`Combine -M AsymptoticLimits --getLimitFromGrid`).

use super::{validate_cl_typed, LimitRule, Limits, SinglePointResult, QUANTILES};
use crate::error::{EngineError, EngineResult};
use crate::pyfmt::g;

const CONTEXT: &str = "limit_from_grid";

/// Where the values of a grid `(r, value)` fall to `alpha`: between the last point above it before the first one that is
/// not, by Combine's log-linear interpolation (`AsymptoticLimits.cc:729`), or a linear one where the logarithm of the
/// lower value does not exist. `label` names the curve in messages.
fn interpolate(
    grid: impl Iterator<Item = (f64, f64)>,
    alpha: f64,
    label: &str,
) -> EngineResult<f64> {
    let mut points: Vec<(f64, f64)> = grid
        .filter(|(r, value)| r.is_finite() && value.is_finite())
        .collect();
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (Some(&(lowest, _)), Some(&(highest, _))) = (points.first(), points.last()) else {
        return Err(EngineError::non_finite(
            CONTEXT,
            format!("no finite grid points for {label}"),
        ));
    };
    let no_point = |side: &str, end: &str, r: f64| {
        EngineError::out_of_domain(
            CONTEXT,
            format!(
                "cannot find grid point {side} alpha = {} for {label} ({end} r = {})",
                g(alpha, 6),
                g(r, 6)
            ),
        )
    };
    let Some(first_above) = points.iter().position(|&(_, value)| value > alpha) else {
        return Err(no_point("above", "lowest", lowest));
    };
    let above = &points[first_above..];
    let Some(crossed) = above.iter().position(|&(_, value)| value <= alpha) else {
        return Err(no_point("at or below", "highest", highest));
    };
    let (r_above, above) = above[crossed - 1];
    let (r_below, below) = points[first_above + crossed];
    Ok(if below == alpha {
        r_below
    } else if below > 0.0 {
        r_below + (r_above - r_below) * (alpha / below).ln() / (above / below).ln()
    } else {
        r_above + (r_below - r_above) * (above - alpha) / (above - below)
    })
}

/// The first value if it is finite, and the second otherwise.
fn finite_or(value: f64, otherwise: f64) -> f64 {
    if value.is_finite() {
        value
    } else {
        otherwise
    }
}

fn limits_from(points: &[SinglePointResult], cl: f64, rule: LimitRule) -> EngineResult<Limits> {
    let alpha = validate_cl_typed(cl)?;
    if points.is_empty() {
        return Err(EngineError::invalid_argument(CONTEXT, "empty point grid"));
    }

    let mut expected = [f64::NAN; 5];
    let has_expected = points.iter().flat_map(|p| p.expected).any(f64::is_finite);
    if has_expected {
        for (i, (label, _)) in QUANTILES.iter().enumerate() {
            let curve = points.iter().map(|p| (p.r, p.expected[i]));
            expected[i] = interpolate(curve, alpha, label)?;
        }
    }

    let observed_curve = points.iter().map(|p| {
        let value = match rule {
            LimitRule::Cls => p.cls,
            LimitRule::Pmu => p.clsb,
        };
        (p.r, finite_or(value, p.cls_obs))
    });
    let has_observed = observed_curve
        .clone()
        .any(|(r, value)| r.is_finite() && value.is_finite());
    if !has_expected && !has_observed {
        return Err(EngineError::non_finite(
            CONTEXT,
            "grid contains neither finite expected nor observed values",
        ));
    }
    let observed = if has_observed {
        Some(interpolate(observed_curve, alpha, "observed")?)
    } else {
        None
    };
    Ok(Limits { expected, observed })
}

/// Interpolate observed and expected upper limits at confidence level `cl` from a grid of
/// [`SinglePointResult`] points (`Combine -M AsymptoticLimits --getLimitFromGrid`).
pub fn limit_from_grid(
    points: &[SinglePointResult],
    cl: f64,
    rule: LimitRule,
) -> Result<Limits, String> {
    limits_from(points, cl, rule).map_err(String::from)
}
