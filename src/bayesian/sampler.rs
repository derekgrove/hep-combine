//! Markov chains by random-walk Metropolis–Hastings steps or Hamiltonian trajectories.

use nalgebra::{DMatrix, DVector};

use super::target::{State, Target};
use super::{McmcOptions, ProposalKind};
use crate::fit::Rng;
use crate::matrix::columns;
use crate::model::NllScratch;
use crate::toys::derive_toy_seed;

/// The mass matrix `M` of the trajectories: the Hessian at the maximum, with its eigenvalues within limits. The steps
/// of the random walk have the covariance `M^-1`.
pub(super) struct Mass {
    /// The eigenvectors of `M`.
    axes: DMatrix<f64>,
    eigenvalues: DVector<f64>,
}

impl Mass {
    pub fn new(hessian: &DMatrix<f64>) -> Self {
        let n = hessian.nrows();
        let is_finite = hessian.iter().all(|x| x.is_finite());
        let eigen = is_finite.then(|| hessian.clone().symmetric_eigen());
        let largest = |values: &DVector<f64>| values.iter().copied().fold(0.0, f64::max);
        match eigen.filter(|eigen| largest(&eigen.eigenvalues) > 1e-8) {
            Some(eigen) => {
                let lowest = (largest(&eigen.eigenvalues) * 1e-4).max(1e-3);
                Mass {
                    axes: eigen.eigenvectors,
                    eigenvalues: eigen.eigenvalues.map(|x| x.max(lowest)),
                }
            }
            None => Mass {
                axes: DMatrix::identity(n, n),
                eigenvalues: DVector::repeat(n, 1.0),
            },
        }
    }

    /// A random vector of width `width(eigenvalue)` along each axis.
    fn random(&self, rng: &mut Rng, width: impl Fn(f64) -> f64) -> DVector<f64> {
        &self.axes * self.eigenvalues.map(|x| width(x) * rng.normal(0.0, 1.0))
    }

    /// Random momenta, with covariance `M`.
    fn random_momenta(&self, rng: &mut Rng) -> DVector<f64> {
        self.random(rng, f64::sqrt)
    }

    /// A random step, with covariance `M^-1`.
    fn random_step(&self, rng: &mut Rng) -> DVector<f64> {
        self.random(rng, |x| 1.0 / x.sqrt())
    }

    /// The parts of the momenta along each axis, with the inverse of the eigenvalue there.
    fn along_axes<'a>(
        &'a self,
        momenta: &'a DVector<f64>,
    ) -> impl Iterator<Item = (f64, f64)> + 'a {
        let part = move |axis: &[f64]| axis.iter().zip(momenta).map(|(a, p)| a * p).sum();
        let inverses = self.eigenvalues.iter().map(|x| 1.0 / x);
        columns(&self.axes).map(part).zip(inverses)
    }

    /// `M^-1 p`
    fn velocities(&self, momenta: &DVector<f64>) -> DVector<f64> {
        let parts = self.along_axes(momenta).map(|(p, inverse)| p * inverse);
        &self.axes * DVector::from_iterator(momenta.len(), parts)
    }

    /// `p^T M^-1 p / 2`
    fn kinetic_energy(&self, momenta: &DVector<f64>) -> f64 {
        let parts = self.along_axes(momenta);
        0.5 * parts.map(|(p, inverse)| p * p * inverse).sum::<f64>()
    }
}

/// What a step of a chain led to.
struct Step {
    /// The new state, unless the step was rejected.
    state: Option<State>,
    /// The probability to accept the step.
    acceptance: f64,
    /// Whether the trajectory ran away or into a region without a finite density.
    diverged: bool,
}

/// The draws of one chain.
pub(super) struct Chain {
    /// The values of every sampled parameter.
    pub traces: Vec<Vec<f64>>,
    pub acceptance_rate: f64,
    pub n_divergences: usize,
    pub step_size: f64,
}

pub(super) struct Sampler<'a> {
    pub target: &'a Target<'a>,
    pub mass: Mass,
    /// The coordinates of the maximum of the density.
    pub mode: Vec<f64>,
    pub opts: &'a McmcOptions,
}

/// A chain on its way.
struct Walker<'a> {
    target: &'a Target<'a>,
    mass: &'a Mass,
    opts: &'a McmcOptions,
    rng: Rng,
    scratch: NllScratch,
}

/// Whether a step is accepted, by the logarithm of a uniform random number.
fn accepts(ln_acceptance: f64, rng: &mut Rng) -> bool {
    (1.0 - rng.uniform()).max(1e-300).ln() < ln_acceptance
}

impl Walker<'_> {
    /// A state at a random distance from the maximum, so that the chains start apart (`TOY-22`), nearer to it where the
    /// density there is not finite.
    fn start(&mut self, mode: &[f64]) -> State {
        for scale in [2.0, 1.5, 1.0, 0.5, 0.25, 0.0] {
            let step = self.mass.random_step(&mut self.rng);
            let u = mode.iter().zip(&step);
            let u = u.map(|(u, step)| u + scale * step).collect();
            if let Some(state) = self.target.state(u, &mut self.scratch) {
                return state;
            }
        }
        State {
            u: mode.to_vec(),
            potential: f64::INFINITY,
            gradient: vec![0.0; mode.len()],
        }
    }

    /// A Hamiltonian trajectory of `n_steps` leapfrog steps of size `step_size` with random momenta.
    fn trajectory(&mut self, from: &State, step_size: f64, n_steps: usize) -> Step {
        let mass = self.mass;
        let diverged = Step {
            state: None,
            acceptance: 0.0,
            diverged: true,
        };
        let mut momenta = mass.random_momenta(&mut self.rng);
        let energy = from.potential + mass.kinetic_energy(&momenta);
        let kick = |momenta: &mut DVector<f64>, gradient: &[f64], time: f64| {
            for (momentum, slope) in momenta.iter_mut().zip(gradient) {
                *momentum -= time * slope;
            }
        };

        let mut state = from.clone();
        kick(&mut momenta, &state.gradient, 0.5 * step_size);
        for step in 1..=n_steps {
            for (u, velocity) in state.u.iter_mut().zip(&mass.velocities(&momenta)) {
                *u += step_size * velocity;
            }
            let Some(next) = self.target.state(state.u, &mut self.scratch) else {
                return diverged;
            };
            state = next;
            let time = if step == n_steps { 0.5 } else { 1.0 };
            kick(&mut momenta, &state.gradient, time * step_size);
        }
        let gain = state.potential + mass.kinetic_energy(&momenta) - energy;
        if !gain.is_finite() || gain.abs() > 1000.0 {
            return diverged;
        }
        let ln_acceptance = (-gain).min(0.0);
        Step {
            state: accepts(ln_acceptance, &mut self.rng).then_some(state),
            acceptance: ln_acceptance.exp(),
            diverged: false,
        }
    }

    /// A step of the random walk, and `ln` of the probability to accept it.
    fn walk(&mut self, from: &State, scale: f64) -> (State, f64) {
        let step = self.mass.random_step(&mut self.rng);
        let u = from.u.iter().zip(&step);
        let u: Vec<f64> = u.map(|(u, step)| u + scale * step).collect();
        let potential = self.target.potential(&u, &mut self.scratch);
        let ln_acceptance = if potential.is_finite() {
            (from.potential - potential).min(0.0)
        } else {
            f64::NEG_INFINITY
        };
        let to = State {
            u,
            potential,
            gradient: Vec::new(),
        };
        (to, ln_acceptance)
    }

    /// A step size of the trajectories that is accepted about every second time (Hoffman & Gelman 2014, algorithm 4).
    fn first_step_size(&mut self, from: &State) -> f64 {
        let mut is_accepted = |step_size: f64| {
            let step = self.trajectory(from, step_size, 1);
            !step.diverged && step.acceptance > 0.5
        };
        let mut step_size = 0.25;
        let goes_up = is_accepted(step_size);
        for _ in 0..20 {
            let next = step_size * if goes_up { 2.0 } else { 0.5 };
            if !(1e-4..=2.0).contains(&next) {
                break;
            }
            step_size = next;
            if is_accepted(step_size) != goes_up {
                break;
            }
        }
        step_size
    }

    /// The steps before the first draw of the trajectories, with a step size that adapts to the acceptance by dual
    /// averaging (Hoffman & Gelman 2014); the step size for the draws.
    fn warm_up_trajectories(&mut self, state: &mut State) -> f64 {
        const SHRINKAGE: f64 = 0.05;
        const DELAY: f64 = 10.0;
        const DECAY: f64 = 0.75;

        let opts = self.opts;
        let wanted = opts.target_accept.unwrap_or(0.65).clamp(0.3, 0.95);
        let is_adaptive = opts.hmc_step_size.is_none() && opts.burn_in > 0;
        let mut step_size = match opts.hmc_step_size {
            Some(step_size) => step_size.clamp(1e-5, 5.0),
            None => self.first_step_size(state),
        };
        let centre = (10.0 * step_size).ln();
        let mut mean_ln_step_size = step_size.ln();
        let mut missing = 0.0;
        for i in 1..=opts.burn_in {
            let step = self.random_trajectory(state, step_size);
            if let Some(next) = step.state {
                *state = next;
            }
            if is_adaptive {
                let i = i as f64;
                let weight = 1.0 / (i + DELAY);
                missing = (1.0 - weight) * missing + weight * (wanted - step.acceptance);
                let ln_step_size = (centre - i.sqrt() / SHRINKAGE * missing).clamp(-9.0, 1.5);
                step_size = ln_step_size.exp();
                let weight = i.powf(-DECAY);
                mean_ln_step_size = weight * ln_step_size + (1.0 - weight) * mean_ln_step_size;
            }
        }
        if is_adaptive {
            mean_ln_step_size.exp().clamp(1e-4, 2.0)
        } else {
            step_size
        }
    }

    /// A trajectory with a step size within 15% of the given one, so that no trajectory returns to where it started.
    fn random_trajectory(&mut self, from: &State, step_size: f64) -> Step {
        let step_size = step_size * (0.85 + 0.30 * self.rng.uniform());
        self.trajectory(from, step_size, self.opts.hmc_leapfrog_steps)
    }

    /// The steps before the first draw of the random walk, with a scale that adapts to the acceptance (Robbins–Monro);
    /// the scale for the draws.
    fn warm_up_walk(&mut self, state: &mut State) -> f64 {
        let n = state.u.len();
        let best_known = if n == 1 { 0.44 } else { 0.234 };
        let wanted = self
            .opts
            .target_accept
            .unwrap_or(best_known)
            .clamp(0.1, 0.8);
        let mut ln_scale = (2.38 / (n as f64).sqrt()).ln();
        for i in 1..=self.opts.burn_in {
            let (to, ln_acceptance) = self.walk(state, ln_scale.exp());
            let acceptance = ln_acceptance.exp();
            // (not like `accepts`, but as it always was, for the same chains from the same seed)
            if self.rng.uniform() < acceptance {
                *state = to;
            }
            let weight = 1.0 / (i as f64 + 10.0).powf(0.6);
            ln_scale = (ln_scale + weight * (acceptance - wanted)).clamp(-8.0, 3.0);
        }
        ln_scale.exp()
    }
}

impl Sampler<'_> {
    /// Run chain number `id`.
    pub fn run(&self, id: usize) -> Chain {
        let opts = self.opts;
        let mut walker = Walker {
            target: self.target,
            mass: &self.mass,
            opts,
            rng: Rng::new(derive_toy_seed(opts.seed, 0x4D43_4D43_0000_0001, id)),
            scratch: self.target.model.new_scratch(),
        };
        let mut state = walker.start(&self.mode);
        let step_size = match opts.proposal {
            ProposalKind::PreconditionedHmc => walker.warm_up_trajectories(&mut state),
            ProposalKind::MetropolisHastings => walker.warm_up_walk(&mut state),
        };

        let thin = opts.thin.max(1);
        let n_steps = opts.n_samples * thin;
        let (mut n_accepted, mut n_divergences) = (0, 0);
        let mut traces = vec![Vec::with_capacity(opts.n_samples); state.u.len()];
        for i in 0..n_steps {
            let next = match opts.proposal {
                ProposalKind::PreconditionedHmc => {
                    let step = walker.random_trajectory(&state, step_size);
                    n_divergences += usize::from(step.diverged);
                    step.state
                }
                ProposalKind::MetropolisHastings => {
                    let (to, ln_acceptance) = walker.walk(&state, step_size);
                    let is_accepted =
                        to.potential.is_finite() && accepts(ln_acceptance, &mut walker.rng);
                    is_accepted.then_some(to)
                }
            };
            if let Some(next) = next {
                state = next;
                n_accepted += 1;
            }
            if i % thin == 0 {
                for (trace, value) in traces.iter_mut().zip(self.target.values(&state.u)) {
                    trace.push(value);
                }
            }
        }
        Chain {
            traces,
            acceptance_rate: n_accepted as f64 / n_steps as f64,
            n_divergences,
            step_size,
        }
    }
}
