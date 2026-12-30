//! The proof that the end point of a device is a minimum, in double precision.
//!
//! A device returns where its fits ended and nothing else. Here the unmodified likelihood of the CPU is evaluated at
//! these points. A point is a minimum if the likelihood and its gradient g are finite there and, over the parameters
//! that are not pushed against an end of their range,
//!
//! - the estimated vertical distance to the minimum (EDM), g^T H^-1 g / 2, is at most `largest_distance`, and
//! - no slope is larger than such a distance allows: g_k^2 <= 2 EDM H_kk for any g, up to `SLOPE_HEADROOM`.
//!
//! H is the curvature that all toys of an ensemble share, so the second condition is there for the toys that have
//! another one. It takes the smallest H_kk that an asymmetric constraint can have. Neither condition changes with the
//! units of a parameter or with the size of the likelihood.
//!
//! A point that misses this narrowly is polished: quasi-Newton steps that never go up. All values of the likelihood
//! that enter a test statistic are those computed here.

use super::setup::FitSetup;

/// By how much the square of a slope may exceed 2 EDM H_kk, for a toy with another curvature than H.
const SLOPE_HEADROOM: f64 = 2.0;
/// By how much the steps taken so far may lower the EDM that H alone gives. More is not a correction.
const EDM_HEADROOM: f64 = 100.0;
/// A step teaches something about the curvature if the slope along it rises by this part of what H predicts. Less is
/// rounding noise or a kink (as for `remember_step` of the device).
const LEAST_RISE: f64 = 0.01;
/// The rounding error of the likelihood, relative to 1 or its size: a step that raises it by less does not go up.
const NLL_ROUNDING: f64 = 1e-11;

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
    /// For test statistics of toys that are compared with each other, for the quantiles of an expected limit: they
    /// may be wrong by much less than `TAIL_EPS`, the 1e-9 within which two of them are equal.
    pub const OF_THE_GRID: Certificate = Certificate {
        largest_distance: 1e-10,
        most_steps: 6,
    };
    /// For a value that depends on the fitted point, like the distances between distributions in tests of goodness of
    /// fit: it is wrong in proportion to the square root of the distance. This one is 4.5e-8 standard deviations.
    pub const OF_THE_POINT: Certificate = Certificate {
        largest_distance: 1e-15,
        most_steps: 24,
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

/// A step of the polishing, how it changed the gradient, and the product of the two.
struct SecantPair {
    step: Vec<f64>,
    change: Vec<f64>,
    curvature: f64,
}

impl SecantPair {
    /// The step from `before` to `after`, which is `damping` times the full one, over the parameters `moving`. `None` if
    /// it teaches nothing about the curvature.
    fn new(moving: &[usize], before: &Evaluated, after: &Evaluated, damping: f64) -> Option<Self> {
        let step = difference(&after.point, &before.point);
        let change = difference(&after.gradient, &before.gradient);
        let curvature = dot(moving, &step, &change);
        let predicted = -damping * dot(moving, &step, &before.gradient);
        let is_known = curvature.is_finite() && curvature > LEAST_RISE * predicted.max(0.0);
        is_known.then_some(Self {
            step,
            change,
            curvature,
        })
    }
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
    // the steps so far, all of them with the same parameters moving
    let mut pairs: Vec<SecantPair> = Vec::new();
    let mut moved: Vec<usize> = Vec::new();
    let Certificate {
        largest_distance,
        most_steps,
    } = setup.certificate;
    for steps in 0..=most_steps {
        let (moving, at_bound): (Vec<usize>, Vec<usize>) = setup
            .free
            .iter()
            .partition(|&&k| !setup.is_pushed_out(k, now.point[k], now.gradient[k]));
        if moving != moved {
            pairs.clear();
        }
        let gradient = &now.gradient;
        let edm_of = |to_minimum: &[f64]| 0.5 * dot(&moving, gradient, to_minimum);
        let to_minimum =
            inverse_curvature_times(setup, &moving, gradient, &pairs).ok_or(NotAMinimum)?;
        let is_near = (0.0..=largest_distance).contains(&edm_of(&to_minimum))
            && moving.iter().all(|&k| {
                let limit = 2.0 * SLOPE_HEADROOM * largest_distance * setup.least_curvature[k];
                gradient[k].abs() <= limit.sqrt()
            })
            && (pairs.is_empty()
                || inverse_curvature_times(setup, &moving, gradient, &[]).is_some_and(|step| {
                    (0.0..=EDM_HEADROOM * largest_distance).contains(&edm_of(&step))
                }));
        if is_near {
            return Ok(Minimum {
                point: now.point,
                nll: now.nll,
                at_bound,
                steps,
            });
        }
        if steps == most_steps {
            break;
        }

        let highest_nll = now.nll + NLL_ROUNDING * (1.0 + now.nll.abs());
        let lower = [1.0, 0.5, 0.25, 0.1].into_iter().find_map(|damping| {
            let mut trial = scaled_difference(&now.point, damping, &to_minimum);
            setup.clamp(&mut trial);
            let after = evaluate(trial)?;
            (after.nll <= highest_nll).then_some((damping, after))
        });
        let (damping, after) = lower.ok_or(NotAMinimum)?;
        pairs.extend(SecantPair::new(&moving, &now, &after, damping));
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
    let mut projections = Vec::with_capacity(pairs.len());
    for pair in pairs.iter().rev() {
        let projection = dot(moving, &pair.step, &residual) / pair.curvature;
        for &k in moving {
            residual[k] -= projection * pair.change[k];
        }
        projections.push(projection);
    }
    let of_metric = setup.curvature.solve(moving, &residual)?;
    let mut result = vec![0.0; gradient.len()];
    for (&k, value) in moving.iter().zip(&of_metric) {
        result[k] = *value;
    }
    for (pair, projection) in pairs.iter().zip(projections.iter().rev()) {
        let correction = projection - dot(moving, &pair.change, &result) / pair.curvature;
        for &k in moving {
            result[k] += correction * pair.step[k];
        }
    }
    Some(result)
}
