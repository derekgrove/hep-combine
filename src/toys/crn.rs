//! Common random numbers (`REV-NUM-15`): the toys of one index take the same random numbers at every POI value, so that
//! what is computed from them varies smoothly with it.

use std::sync::OnceLock;

use serde::Serialize;

use super::derive_toy_seed;
use super::distributions::{
    bifur_gauss_icdf_truncated, gamma_icdf_truncated, normal_icdf_truncated, poisson_icdf,
    poisson_icdf_truncated,
};
use super::generator::Draws;
use crate::exotic_pdfs::ExoticConstraint;
use crate::fit::Rng;
use crate::model::{sample_within, Constraint, Model};

/// Latent sequence family used by Common Random Numbers (CRN) coupled toy generation (`REV-NUM-15`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum CrnSequence {
    /// Digitally-shifted 32D Joe–Kuo Sobol randomized quasi-Monte Carlo sequence (falling back to
    /// deterministic SplitMix64 uniforms for active dimensions beyond 32), with 21-bit continuous
    /// sub-cell jitter. Every coordinate has an exact `Uniform(0, 1)` marginal and exact mutual
    /// independence for any fixed toy index, keyed only by `(seed, toy_index, dim)` (never by `r`).
    #[default]
    Sobol,
    /// Pure i.i.d. SplitMix64 continuous uniforms in `(0, 1)`, keyed only by
    /// `(seed, toy_index, dim)` (never by `r`), mapped through exact inverse CDFs.
    PseudoRandom,
}

/// Number of leading active stochastic dimensions stratified with the Joe–Kuo Sobol net.
const SOBOL_MAX_DIMS: usize = 32;
const SOBOL_SHIFT_TAG: u64 = 0x50B0_1C4E_2026_0001;
const SOBOL_JITTER_TAG: u64 = 0x50B0_1C4E_2026_0002;
const CRN_PRNG_TAG: u64 = 0xC4E0_1C4E_2026_0003;

/// Cached 32-dimension Joe–Kuo (2008/2010) 32-bit Sobol direction-number matrix.
fn sobol_direction_numbers() -> &'static [[u32; 32]; SOBOL_MAX_DIMS] {
    static TABLE: OnceLock<[[u32; 32]; SOBOL_MAX_DIMS]> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Primitive polynomials (s = degree, a = interior coeff bits) and odd initial direction
        // numbers m_1..m_s from Joe & Kuo `new-joe-kuo-6.21201` for dimensions 2..32.
        const JOE_KUO: [(usize, u32, &[u32]); SOBOL_MAX_DIMS - 1] = [
            (1, 0, &[1]),
            (2, 1, &[1, 3]),
            (3, 1, &[1, 3, 1]),
            (3, 2, &[1, 1, 1]),
            (4, 1, &[1, 1, 3, 3]),
            (4, 4, &[1, 3, 5, 13]),
            (5, 2, &[1, 1, 5, 5, 17]),
            (5, 4, &[1, 1, 5, 5, 5]),
            (5, 7, &[1, 1, 7, 11, 19]),
            (5, 11, &[1, 1, 5, 1, 1]),
            (5, 13, &[1, 1, 1, 3, 11]),
            (5, 14, &[1, 3, 5, 5, 31]),
            (6, 1, &[1, 3, 3, 9, 7, 49]),
            (6, 13, &[1, 1, 1, 15, 21, 21]),
            (6, 16, &[1, 3, 1, 13, 27, 49]),
            (6, 19, &[1, 1, 1, 15, 7, 5]),
            (6, 22, &[1, 3, 1, 15, 13, 25]),
            (6, 25, &[1, 1, 5, 5, 19, 61]),
            (7, 1, &[1, 3, 7, 11, 23, 15, 103]),
            (7, 4, &[1, 3, 7, 13, 13, 15, 69]),
            (7, 7, &[1, 1, 3, 13, 7, 35, 63]),
            (7, 8, &[1, 3, 5, 9, 1, 25, 53]),
            (7, 14, &[1, 3, 1, 13, 9, 35, 107]),
            (7, 19, &[1, 3, 1, 5, 27, 61, 31]),
            (7, 21, &[1, 1, 5, 11, 19, 41, 61]),
            (7, 28, &[1, 3, 5, 3, 3, 13, 69]),
            (7, 31, &[1, 1, 7, 13, 1, 19, 1]),
            (7, 32, &[1, 3, 7, 5, 13, 41, 121]),
            (7, 37, &[1, 1, 5, 3, 27, 13, 55]),
            (7, 41, &[1, 3, 5, 13, 15, 19, 119]),
            (7, 42, &[1, 1, 3, 11, 25, 29, 35]),
        ];

        let mut table = [[0u32; 32]; SOBOL_MAX_DIMS];
        // Dimension 0: van der Corput base 2.
        for (k, slot) in table[0].iter_mut().enumerate() {
            *slot = 1u32 << (31 - k);
        }
        for (idx, &(s, a, init_m)) in JOE_KUO.iter().enumerate() {
            let dim = idx + 1;
            let mut m = [0u32; 32];
            m[..s].copy_from_slice(init_m);
            for k in s..32 {
                let mut val = m[k - s] ^ (m[k - s] << s);
                for i in 1..s {
                    if ((a >> (s - 1 - i)) & 1) != 0 {
                        val ^= m[k - i] << i;
                    }
                }
                m[k] = val;
            }
            for k in 0..32 {
                table[dim][k] = m[k] << (31 - k);
            }
        }
        table
    })
}

/// Evaluate the 32-bit Sobol integer coordinate for `toy_index` in dimension `dim < 32` in O(popcnt).
pub(crate) fn sobol_u32(toy_index: usize, dim: usize) -> u32 {
    let dir = &sobol_direction_numbers()[dim];
    let mut x = toy_index as u32;
    let mut acc = 0u32;
    while x != 0 {
        let bit = x.trailing_zeros() as usize;
        acc ^= dir[bit];
        x &= x - 1;
    }
    acc
}

/// Uniform numbers in (0, 1), one for each random quantity of a model (a dimension) in each toy. They depend on the
/// seed, the toy and the dimension, never on the POIs.
#[derive(Debug, Clone)]
pub(crate) struct CommonNumbers {
    seed: u64,
    /// The digital shifts of the leading dimensions, those that a Sobol net stratifies.
    sobol_masks: Vec<u32>,
    /// The dimensions of the counts of the bins, of the parameters and of the bins' MC-statistical shifts; for one
    /// that is not random the dimension of the next.
    of_bin: Vec<usize>,
    of_parameter: Vec<usize>,
    of_shift: Vec<usize>,
}

impl CommonNumbers {
    pub(crate) fn new(model: &Model, seed: u64, sequence: CrnSequence) -> Self {
        let mut dims = 0;
        let mut dimension = |is_random: bool| {
            dims += usize::from(is_random);
            dims - usize::from(is_random)
        };
        let is_random_parameter = |k: usize| {
            !model.constant.contains(&k) && (model.is_constrained(k) || model.has_uniform_prior(k))
        };
        let bins = 0..model.bins.len();
        let of_bin = (bins.clone())
            .map(|j| dimension(!model.channel_mask[j]))
            .collect();
        let of_parameter = (0..model.names.len())
            .map(|k| dimension(is_random_parameter(k)))
            .collect();
        let of_shift = bins
            .map(|j| dimension(model.bb[j] && model.bb_frozen[j].is_none()))
            .collect();
        let stratified = match sequence {
            CrnSequence::Sobol => dims.min(SOBOL_MAX_DIMS),
            CrnSequence::PseudoRandom => 0,
        };
        CommonNumbers {
            seed,
            sobol_masks: (0..stratified)
                .map(|d| (derive_toy_seed(seed, SOBOL_SHIFT_TAG, d) >> 32) as u32)
                .collect(),
            of_bin,
            of_parameter,
            of_shift,
        }
    }

    fn uniform(&self, toy: usize, dim: usize) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        let of_dim = |tag: u64| tag ^ (dim as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let bits53 = match self.sobol_masks.get(dim) {
            Some(mask) => {
                let high = u64::from(sobol_u32(toy, dim) ^ mask);
                let jitter = derive_toy_seed(self.seed, of_dim(SOBOL_JITTER_TAG), toy);
                (high << 21) | (jitter & ((1u64 << 21) - 1))
            }
            None => derive_toy_seed(self.seed, of_dim(CRN_PRNG_TAG), toy) >> 11,
        };
        ((bits53 as f64) + 0.5) * SCALE
    }

    /// The draws of toy `toy`.
    pub(super) fn toy(&self, toy: usize) -> CommonDraws<'_> {
        CommonDraws {
            numbers: self,
            toy,
            seed: derive_toy_seed(self.seed, CRN_PRNG_TAG, toy),
        }
    }
}

/// The random numbers of one toy, turned into draws by exact inverse CDFs.
pub(super) struct CommonDraws<'a> {
    numbers: &'a CommonNumbers,
    toy: usize,
    pub seed: u64,
}

impl CommonDraws<'_> {
    fn uniform(&self, dim: usize) -> f64 {
        self.numbers.uniform(self.toy, dim)
    }

    /// A generator for parameter `k` alone, whose distribution has no inverse CDF here.
    fn own_rng(&self, tag: u64, k: usize) -> Rng {
        Rng::new(derive_toy_seed(self.seed, tag, k))
    }
}

impl Draws for CommonDraws<'_> {
    fn count(&mut self, bin: usize, mean: f64) -> f64 {
        poisson_icdf(mean, self.uniform(self.numbers.of_bin[bin]))
    }

    fn shift(&mut self, bin: usize, center: f64, (lo, hi): (f64, f64)) -> f64 {
        let u = self.uniform(self.numbers.of_shift[bin]);
        normal_icdf_truncated(center, 1.0, lo, hi, u)
    }

    /// As [`Model::sample_prior_param`].
    fn parameter(&mut self, model: &Model, k: usize) -> Option<f64> {
        if model.constant.contains(&k) {
            return None;
        }
        let (lo, hi) = model.bounds[k];
        let observed = model.gobs[k];
        let u = self.uniform(self.numbers.of_parameter[k]);
        if !model.is_constraint_ignored(k) {
            if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
                let (left, right) = (c.sigma_down, c.sigma_up);
                return Some(bifur_gauss_icdf_truncated(observed, left, right, lo, hi, u));
            }
            if model.poisson.contains(&k) {
                return Some(gamma_icdf_truncated(observed + 1.0, lo, hi, u));
            }
            let mut exotic = model.exotic_constraints.iter();
            if let Some(ex) = exotic.find(|ex| ex.param_idx() == k) {
                let mut rng = self.own_rng(0xE071_C9A7, k);
                return Some(sample_within(lo, hi, || {
                    ex.sample_with_gobs(observed, &mut rng)
                }));
            }
        }
        model.has_uniform_prior(k).then_some(lo + (hi - lo) * u)
    }

    fn gaussian_observable(&mut self, c: &Constraint, at: f64, (lo, hi): (f64, f64)) -> f64 {
        let u = self.uniform(self.numbers.of_parameter[c.index]);
        // the widths change sides, as in Combine: the constraint is a RooBifurGauss of the parameter, not of its
        // observable
        bifur_gauss_icdf_truncated(at, c.sigma_up, c.sigma_down, lo, hi, u)
    }

    fn poisson_observable(&mut self, k: usize, mean: f64, (lo, hi): (f64, f64)) -> f64 {
        let u = self.uniform(self.numbers.of_parameter[k]);
        poisson_icdf_truncated(mean, lo, hi, u)
    }

    fn exotic_observable(
        &mut self,
        constraint: &ExoticConstraint,
        at: f64,
        range: (f64, f64),
    ) -> Option<f64> {
        let mut rng = self.own_rng(0xE071_C60B, constraint.param_idx());
        constraint.sample_gobs(at, range, &mut rng)
    }
}
