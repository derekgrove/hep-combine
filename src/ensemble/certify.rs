//! The proof that the end point of a device is a minimum, in double precision.
//!
//! A device returns where its fits ended and nothing else. Here the unmodified likelihood of the CPU is evaluated at
//! these points. A point is a minimum if the likelihood and its gradient are finite there and, over the parameters
//! that are not pushed against an end of their range,
//!
//! - the estimated vertical distance to the minimum (EDM), g^T H^-1 g / 2, is at most `largest_distance`, and
//! - every free gradient component satisfies `|g_k| <= sqrt(2.5 * largest_distance * H_conservative,kk)`, where
//!   `H_conservative,kk` accounts for bifurcated-Gaussian curvature drops (`sigma_up != sigma_down`).
//!
//! Scaling each gradient check by `sqrt(H_conservative,kk)` rather than raw `|NLL|` makes certification invariant
//! under both parameter rescaling and large data-only Poisson `n log n` NLL offsets.
//!
//! A point that misses this narrowly is polished with a few monotone quasi-Newton steps. All values of the likelihood
//! that enter a test statistic are those computed here.

use super::setup::FitSetup;

/// Extra factor over the exact Cauchy-Schwarz bound `sqrt(2 * largest_distance * H_kk)` to absorb BB-lite / toy curvature shifts.
const SLOPE_HEADROOM: f64 = 4.0;

/// How close a point has to be to the minimum, and how much is done for that.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Certificate {
    /// The largest estimated vertical distance to the minimum.
    pub largest_distance: f64,
    /// The most steps to improve the end point of a device.
    pub most_steps: usize,
}

impl Certificate {
    /// For a value that depends on the likelihood at the minimum: it is wrong in proportion to the distance.
    pub const OF_THE_LIKELIHOOD: Certificate = Certificate {
        largest_distance: 1e-8,
        most_steps: 4,
    };
    /// For `HybridNew` expected-limit quantiles where toy pairs are compared against `TAIL_EPS = 1e-9`
    /// (`2 * 1e-10 = 2e-10 << 1e-9`, while remaining comfortably above `f64::EPSILON * |NLL|` on large multi-bin cards).
    pub const OF_THE_GRID: Certificate = Certificate {
        largest_distance: 1e-10,
        most_steps: 6,
    };
    /// For a value that depends on the fitted point, like the distances between distributions in tests of goodness of
    /// fit: it is wrong in proportion to the square root of the distance.
    pub const OF_THE_POINT: Certificate = Certificate {
        largest_distance: 1e-13,
        most_steps: 16,
    };
}

/// A proven minimum of the likelihood of a toy.
#[derive(Debug, Clone)]
pub struct Minimum {
    /// All parameters of the model.
    pub point: Vec<f64>,
    /// The likelihood there, from the CPU.
    pub nll: f64,
    /// The parameters that the likelihood pushes against an end of their range.
    pub at_bound: Vec<usize>,
    /// Steps it took from the end point of the device.
    pub steps: usize,
}

/// The end point is not a minimum, and is not near one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotAMinimum;

/// The likelihood of a toy at some point.
struct Evaluated {
    point: Vec<f64>,
    nll: f64,
    gradient: Vec<f64>,
}

/// A quasi-Newton secant pair `(s, y)` from polishing, with a minimum positive curvature threshold.
struct SecantPair {
    step: Vec<f64>,
    change: Vec<f64>,
    min_curvature: f64,
}

/// Check that `end` is a minimum of `likelihood` within `setup`, after some steps if it is close to one.
///
/// `likelihood` gives the value and the gradient in all parameters. `evaluations` counts its calls.
pub fn certify(
    setup: &FitSetup,
    precision_bits: u32,
    mut likelihood: impl FnMut(&[f64]) -> (f64, Vec<f64>),
    mut end: Vec<f64>,
    evaluations: &mut u64,
) -> Result<Minimum, NotAMinimum> {
    if end.iter().any(|x| !x.is_finite()) {
        return Err(NotAMinimum);
    }
    let mut evaluate = |point: Vec<f64>| {
        *evaluations += 1;
        let (nll, gradient) = likelihood(&point);
        let is_finite = nll.is_finite() && gradient.iter().all(|slope| slope.is_finite());
        is_finite.then_some(Evaluated {
            point,
            nll,
            gradient,
        })
    };

    setup.snap(&mut end, precision_bits);
    let mut now = evaluate(end).ok_or(NotAMinimum)?;
    let mut pairs: Vec<SecantPair> = Vec::new();
    let mut moved: Vec<usize> = Vec::new();
    let max_edm = setup.certificate.largest_distance;
    let max_scaled_slope = (SLOPE_HEADROOM * max_edm).sqrt();
    for steps in 0..=setup.certificate.most_steps {
        let (moving, at_bound): (Vec<usize>, Vec<usize>) = setup
            .free
            .iter()
            .partition(|&&k| !setup.is_pushed_out(k, now.point[k], now.gradient[k]));
        if moving != moved {
            pairs.clear();
        }
        let to_minimum =
            inverse_curvature_times(setup, &moving, &now.gradient, &pairs).ok_or(NotAMinimum)?;
        let edm = 0.5 * dot(&moving, &now.gradient, &to_minimum);
        let is_flat = moving.iter().all(|&k| {
            let curvature_scale = setup.conservative_curvature[k].sqrt();
            now.gradient[k].abs() <= max_scaled_slope * curvature_scale
        });
        let base_edm_ok = pairs.is_empty()
            || inverse_curvature_times(setup, &moving, &now.gradient, &[]).is_some_and(
                |base_step| {
                    let base_edm = 0.5 * dot(&moving, &now.gradient, &base_step);
                    (0.0..=100.0 * max_edm).contains(&base_edm)
                },
            );
        if is_flat && base_edm_ok && (0.0..=max_edm).contains(&edm) {
            return Ok(Minimum {
                point: now.point,
                nll: now.nll,
                at_bound,
                steps,
            });
        }
        if steps == setup.certificate.most_steps {
            break;
        }
        // Monotone backtracking polish: reject steps that raise NLL beyond double-precision rounding.
        let nll_limit = now.nll + 1e-11 * (1.0 + now.nll.abs());
        let mut accepted = None;
        for damping in [1.0, 0.5, 0.25, 0.1] {
            let mut trial = scaled_difference(&now.point, damping, &to_minimum);
            setup.clamp(&mut trial);
            if let Some(evaluated) = evaluate(trial) {
                if evaluated.nll <= nll_limit {
                    accepted = Some(evaluated);
                    break;
                }
            }
        }
        let after = accepted.ok_or(NotAMinimum)?;
        let actual_step = difference(&after.point, &now.point);
        let expected_drop = -dot(&moving, &actual_step, &now.gradient);
        pairs.push(SecantPair {
            change: difference(&after.gradient, &now.gradient),
            step: actual_step,
            min_curvature: 1e-2 * expected_drop.max(0.0),
        });
        moved = moving;
        now = after;
    }
    Err(NotAMinimum)
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

fn scaled_difference(a: &[f64], scale: f64, b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(a, b)| a - scale * b).collect()
}

/// The inner product over some of the parameters.
fn dot(parameters: &[usize], a: &[f64], b: &[f64]) -> f64 {
    parameters.iter().map(|&k| a[k] * b[k]).sum()
}

/// H^-1 g over the parameters `moving`, 0 for the others: the two-loop recursion of L-BFGS, which corrects the
/// curvature of the setup by the steps taken so far.
fn inverse_curvature_times(
    setup: &FitSetup,
    moving: &[usize],
    gradient: &[f64],
    pairs: &[SecantPair],
) -> Option<Vec<f64>> {
    let mut residual = gradient.to_vec();
    let mut used = Vec::with_capacity(pairs.len());
    for pair in pairs.iter().rev() {
        let curvature = dot(moving, &pair.step, &pair.change);
        if !curvature.is_finite() || curvature <= pair.min_curvature {
            // Skip steps dominated by gradient rounding noise or kinks.
            continue;
        }
        let projection = dot(moving, &pair.step, &residual) / curvature;
        for &k in moving {
            residual[k] -= projection * pair.change[k];
        }
        used.push((pair, curvature, projection));
    }
    let of_metric = setup.curvature.solve(moving, &residual)?;
    let mut result = vec![0.0; gradient.len()];
    for (&k, value) in moving.iter().zip(&of_metric) {
        result[k] = *value;
    }
    for (pair, curvature, projection) in used.into_iter().rev() {
        let correction = projection - dot(moving, &pair.change, &result) / curvature;
        for &k in moving {
            result[k] += correction * pair.step[k];
        }
    }
    Some(result)
}
