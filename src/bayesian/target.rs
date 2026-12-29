//! The density that the Markov chains sample: the posterior in coordinates without bounds.

use super::prior::Prior;
use crate::model::{Model, NllScratch};

/// How a parameter follows from a coordinate that can have any value.
#[derive(Clone, Copy)]
enum Map {
    /// The parameter itself.
    Free,
    /// `end + e^u`, or `end - e^u` for the side -1.
    Beyond { end: f64, side: f64 },
    /// A logistic curve from the lower to the upper bound.
    Between(f64, f64),
}

/// A parameter at a value of its coordinate, with its derivative there, and the logarithm of that with its own.
struct Mapped {
    value: f64,
    slope: f64,
    ln_slope: f64,
    ln_slope_change: f64,
}

impl Map {
    fn new((lo, hi): (f64, f64)) -> Self {
        match (lo.is_finite(), hi.is_finite()) {
            (false, false) => Map::Free,
            (true, false) => Map::Beyond { end: lo, side: 1.0 },
            (false, true) => Map::Beyond {
                end: hi,
                side: -1.0,
            },
            (true, true) => Map::Between(lo, hi),
        }
    }

    /// The coordinate of a value, or of one just within the bounds.
    fn coordinate(self, value: f64) -> f64 {
        match self {
            Map::Free => value,
            Map::Beyond { end, side } => (side * (value - end)).max(1e-8).ln(),
            Map::Between(lo, hi) => {
                let fraction = (value - lo) / (hi - lo).max(1e-12);
                let fraction = fraction.clamp(1e-6, 1.0 - 1e-6);
                (fraction / (1.0 - fraction)).ln()
            }
        }
    }

    fn at(self, u: f64) -> Mapped {
        match self {
            Map::Free => Mapped {
                value: u,
                slope: 1.0,
                ln_slope: 0.0,
                ln_slope_change: 0.0,
            },
            Map::Beyond { end, side } => {
                let u = u.clamp(-500.0, 500.0);
                let slope = side * u.exp();
                Mapped {
                    value: end + slope,
                    slope,
                    ln_slope: u,
                    ln_slope_change: 1.0,
                }
            }
            Map::Between(lo, hi) => {
                let fraction = logistic(u);
                Mapped {
                    value: lo + (hi - lo) * fraction,
                    slope: (hi - lo) * fraction * (1.0 - fraction),
                    ln_slope: (hi - lo).ln() - softplus(-u) - softplus(u),
                    ln_slope_change: 1.0 - 2.0 * fraction,
                }
            }
        }
    }
}

/// `1 / (1 + e^-u)`
fn logistic(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        u.exp() / (1.0 + u.exp())
    }
}

/// `ln(1 + e^u)`
fn softplus(u: f64) -> f64 {
    u.max(0.0) + (-u.abs()).exp().ln_1p()
}

/// The model at a point of a chain, before its likelihood.
struct Place {
    /// All parameters of the model.
    point: Vec<f64>,
    mapped: Vec<Mapped>,
    ln_prior: f64,
    prior_slope: f64,
    ln_jacobian: f64,
}

/// A point of a chain.
#[derive(Clone)]
pub(super) struct State {
    pub u: Vec<f64>,
    /// `-ln` of the density in the coordinates `u`.
    pub potential: f64,
    pub gradient: Vec<f64>,
}

/// The posterior of the POI (the first coordinate) and the free nuisance parameters.
pub(super) struct Target<'a> {
    pub model: &'a Model,
    prior: &'a Prior<'a>,
    /// The sampled parameters.
    pub parameters: Vec<usize>,
    maps: Vec<Map>,
    /// Values for all parameters of the model.
    point: Vec<f64>,
}

impl<'a> Target<'a> {
    pub fn new(
        model: &'a Model,
        prior: &'a Prior<'a>,
        parameters: Vec<usize>,
        point: Vec<f64>,
    ) -> Self {
        let mut maps: Vec<Map> = parameters
            .iter()
            .map(|&k| Map::new(model.bounds[k]))
            .collect();
        maps[0] = Map::new(prior.range);
        Target {
            model,
            prior,
            parameters,
            maps,
            point,
        }
    }

    /// The coordinates of the parameters it was made with.
    pub fn start(&self) -> Vec<f64> {
        let parameters = self.parameters.iter().zip(&self.maps);
        parameters
            .map(|(&k, map)| map.coordinate(self.point[k]))
            .collect()
    }

    /// The sampled parameters at `u`.
    pub fn values<'b>(&'b self, u: &'b [f64]) -> impl Iterator<Item = f64> + 'b {
        self.maps.iter().zip(u).map(|(map, &u)| map.at(u).value)
    }

    fn place(&self, u: &[f64]) -> Place {
        let mapped: Vec<Mapped> = self.maps.iter().zip(u).map(|(map, &u)| map.at(u)).collect();
        let mut point = self.point.clone();
        for (&k, mapped) in self.parameters.iter().zip(&mapped) {
            point[k] = mapped.value;
        }
        let (ln_prior, prior_slope) = self.prior.ln_and_slope(mapped[0].value);
        let ln_jacobian = mapped.iter().map(|mapped| mapped.ln_slope).sum();
        Place {
            point,
            mapped,
            ln_prior,
            prior_slope,
            ln_jacobian,
        }
    }

    /// `-ln` of the density at `u`; infinite where it is not finite.
    pub fn potential(&self, u: &[f64], scratch: &mut NllScratch) -> f64 {
        let place = self.place(u);
        if !(place.ln_prior.is_finite() && place.ln_jacobian.is_finite()) {
            return f64::INFINITY;
        }
        let nll = self.model.nll_with_scratch(&place.point, scratch);
        let potential = nll - place.ln_prior - place.ln_jacobian;
        if potential.is_finite() {
            potential
        } else {
            f64::INFINITY
        }
    }

    /// [`Self::potential`] and its gradient; returns `(+inf, zeros)` when non-finite or outside
    /// support.
    ///
    /// Note: HMC trajectories amplify floating-point round-off, so changing the evaluation order
    /// here or in the sampler will change chains for the same seed.
    pub fn potential_and_gradient(&self, u: &[f64], scratch: &mut NllScratch) -> (f64, Vec<f64>) {
        let out_of_support = || (f64::INFINITY, vec![0.0; u.len()]);
        let place = self.place(u);
        if !(place.ln_prior.is_finite() && place.ln_jacobian.is_finite()) {
            return out_of_support();
        }
        let (nll, mut slopes) = self.model.nll_and_grad_with_scratch(&place.point, scratch);
        slopes[self.parameters[0]] -= place.prior_slope;
        let of_coordinate =
            |(&k, mapped): (&usize, &Mapped)| slopes[k] * mapped.slope - mapped.ln_slope_change;
        let parameters = self.parameters.iter().zip(&place.mapped);
        let gradient: Vec<f64> = parameters.map(of_coordinate).collect();
        let potential = nll - place.ln_prior - place.ln_jacobian;
        if potential.is_finite() && gradient.iter().all(|slope| slope.is_finite()) {
            (potential, gradient)
        } else {
            out_of_support()
        }
    }

    /// The state at `u`, where the density is finite.
    pub fn state(&self, u: Vec<f64>, scratch: &mut NllScratch) -> Option<State> {
        let (potential, gradient) = self.potential_and_gradient(&u, scratch);
        potential.is_finite().then_some(State {
            u,
            potential,
            gradient,
        })
    }
}
