//! Unified 1D & multi-D Feldman–Cousins confidence belt construction (`G2.07`).
//!
//! Implements the profiled Feldman–Cousins unified ordering principle
//! (Feldman & Cousins, Phys. Rev. D 57 (1998) 3873; Combine `HybridNew --LHCmode LHC-feldman-cousins`):
//!
//! $$q_{\mathrm{FC}}(\vec{\mu}) = \max\!\left(0,\; 2\Bigl[\mathrm{NLL}\bigl(\vec{\mu}, \hat{\hat{\nu}}(\vec{\mu})\bigr) - \mathrm{NLL}_\Omega(\hat{\vec{\mu}}, \hat{\nu})\Bigr]\right),$$
//!
//! where $(\hat{\vec{\mu}}, \hat{\nu})$ maximizes $\mathcal{L}$ over the physical domain $\Omega$
//! (e.g. $\mu \ge 0$). A point $\vec{\mu} \in \Omega$ is accepted into the $100\,\mathrm{CL}\%$
//! confidence region iff
//!
//! $$p(\vec{\mu}) = P\!\left(q_{\mathrm{FC}}^{\mathrm{toy}}(\vec{\mu}) \ge q_{\mathrm{FC}}^{\mathrm{obs}}(\vec{\mu}) \;\middle|\; \vec{\mu}\right) \ge 1 - \mathrm{CL}.$$
//!
//! Automatically transitions smoothly between one-sided upper limits near the physical boundary
//! ($\mu = 0$) and two-sided intervals away from the boundary, eliminating flip-flopping bias.

use rayon::prelude::*;

use super::crn::CommonNumbers;
use super::generator::{NearestStarts, Streams, ToyGeneratorState};
use super::hybrid_new::{clopper_pearson_1sigma, tail_indicators, TAIL_EPS};
use super::test_stats::{feldman_cousins_ratio, TailDirection, WarmStart};
use super::{derive_toy_seed, hash_pois, in_order, CrnSequence, ToyMode};
use crate::backend::{Backend, EnsembleMonitor};
#[cfg(feature = "gpu")]
use crate::ensemble::{statistics::BeltToys, Engine};
#[cfg(feature = "gpu")]
use crate::model::DataOverlay;
use crate::model::Model;
use crate::pyfmt::g;

/// The seeds of the points of a 1D scan, of the refinement of its crossings, and of a 2D scan.
const SCAN_SEEDS: u64 = 0xFC1D_0000_0000_0001;
const CROSSING_SEEDS: u64 = 0xFC1D_B15E_0000_0002;
const SCAN_2D_SEEDS: u64 = 0xFC2D_0000_0000_0001;

/// The start of [`hash_pois`] for the toys of a point.
const POINT_HASH: u64 = 0xFCFC_4242_1337_9001;

/// Refinement and scan-extension options for 1D Feldman–Cousins confidence belts (`TOY-06`, `TOY-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct FeldmanCousinsRefineOptions {
    /// Automatically extend `r_max` geometrically (up to `model.bounds[poi].1` when finite)
    /// when the upper scan edge is still inside the acceptance region (`TOY-06`; default `true`).
    pub auto_extend_upper: bool,
    /// Maximum number of geometric upper-edge extension rounds (default `8`).
    pub max_extend_steps: usize,
    /// Bisect every crossing cell to target `r` accuracy rather than using coarse fixed-grid
    /// linear interpolation (`TOY-10`; default `true`).
    pub refine_bisection: bool,
    /// Absolute `r` accuracy target for crossing bisection (`0.0` disables; default `0.0`).
    pub r_abs_acc: f64,
    /// Relative `r` accuracy target for crossing bisection (default `0.01`).
    pub r_rel_acc: f64,
    /// Maximum bisection evaluations per crossing endpoint (default `8`).
    pub max_bisect_iters: usize,
}

impl Default for FeldmanCousinsRefineOptions {
    fn default() -> Self {
        FeldmanCousinsRefineOptions {
            auto_extend_upper: true,
            max_extend_steps: 8,
            refine_bisection: true,
            r_abs_acc: 0.0,
            r_rel_acc: 0.01,
            max_bisect_iters: 8,
        }
    }
}

/// Configuration for [`feldman_cousins_1d`], [`feldman_cousins_2d`], and [`feldman_cousins_point`].
#[derive(Debug, Clone)]
pub struct FeldmanCousinsOptions {
    /// Confidence level (default `0.95`; classic Feldman–Cousins Table IV uses `0.90`).
    pub cl: f64,
    /// Number of pseudo-experiments generated at each tested POI point (default `500`).
    pub toys_per_point: usize,
    /// Toy generation prescription (default [`ToyMode::Frequentist`]).
    pub toy_mode: ToyMode,
    /// Master RNG seed (default `123456`).
    pub seed: u64,
    /// Number of evenly spaced scan points in `[r_min, r_max]` for [`feldman_cousins_1d`] (default `21`).
    pub points: usize,
    /// Lower edge of the 1D scan (physical boundary, default `0.0`).
    pub r_min: f64,
    /// Upper edge of the 1D scan (default `5.0`).
    pub r_max: f64,
    /// Where the fits of the toys run (`--backend`, default [`Backend::Cpu`]).
    pub backend: Backend,
    /// Collects what a device did with the toys.
    pub monitor: EnsembleMonitor,
}

impl Default for FeldmanCousinsOptions {
    fn default() -> Self {
        FeldmanCousinsOptions {
            cl: 0.95,
            toys_per_point: 500,
            toy_mode: ToyMode::Frequentist,
            seed: 123456,
            points: 21,
            r_min: 0.0,
            r_max: 5.0,
            backend: Backend::Cpu,
            monitor: EnsembleMonitor::default(),
        }
    }
}

impl FeldmanCousinsOptions {
    /// Select where the fits of the toys run (`--backend cpu|gpu|metal|cuda|reference`).
    pub fn with_backend(mut self, backend: Backend) -> Self {
        self.backend = backend;
        self
    }

    /// Collect in `monitor` what a device does with the toys.
    pub fn with_monitor(mut self, monitor: &EnsembleMonitor) -> Self {
        self.monitor = monitor.clone();
        self
    }
}

/// Feldman–Cousins belt evaluation at a single $K$-dimensional POI point $\vec{\mu}$.
#[derive(Debug, Clone, PartialEq)]
pub struct FcPointResult {
    /// Tested POI coordinates `(name, value)`.
    pub poi_vals: Vec<(String, f64)>,
    /// Observed unified test statistic $q_{\mathrm{FC}}^{\mathrm{obs}}(\vec{\mu}) \ge 0$.
    pub q_obs: f64,
    /// Empirical `cl`-quantile critical value $q_{\mathrm{crit}}(\vec{\mu})$ of the toy distribution.
    pub q_crit: f64,
    /// Empirical $p$-value $P(q_{\mathrm{FC}}^{\mathrm{toy}} \ge q_{\mathrm{FC}}^{\mathrm{obs}} \mid \vec{\mu})$.
    pub p_value: f64,
    /// Binomial standard error on `p_value`.
    pub p_value_err: f64,
    /// Whether $\vec{\mu}$ is accepted into the `cl` confidence belt (`p_value >= 1 - cl`).
    pub in_belt: bool,
    /// Toy test-statistic values generated at $\vec{\mu}$.
    pub q_toys: Vec<f64>,
}

/// Result of a 1D unified Feldman–Cousins belt scan ([`feldman_cousins_1d`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FeldmanCousinsResult {
    /// Confidence level (`opts.cl`).
    pub cl: f64,
    /// Lower endpoint of the primary confidence interval (containing the peak `p_value`;
    /// equals `r_min` when the physical boundary is accepted).
    pub lower: f64,
    /// Estimated uncertainty on `lower`.
    pub lower_err: f64,
    /// Upper endpoint of the primary confidence interval.
    pub upper: f64,
    /// Estimated uncertainty on `upper`.
    pub upper_err: f64,
    /// `true` when `lower` sits on `r_min` (either the physical lower bound or an artificial scan edge).
    pub at_lower_boundary: bool,
    /// `true` when `upper` reached the final scan upper edge without dropping below $1 - \mathrm{CL}$.
    pub at_upper_boundary: bool,
    /// `true` when `lower` was truncated by an artificial lower scan edge (`r_min > physical_lo`)
    /// rather than the model's physical lower boundary (e.g. `r = 0`) (`TOY-06`).
    pub hit_lower_scan_edge: bool,
    /// `true` when `upper` was truncated by the scan/domain upper edge while still inside the
    /// acceptance region (`TOY-06`).
    pub hit_upper_scan_edge: bool,
    /// `true` when neither endpoint was artificially truncated by a scan edge (`TOY-06`).
    pub converged: bool,
    /// Diagnostic warnings (non-empty when a scan edge truncated the interval, `TOY-06`).
    pub warnings: Vec<String>,
    /// All disjoint accepted confidence intervals `(lo, hi)` where `p_value >= 1 - cl`,
    /// sorted ascending (`REV-STAT-07.1`). For unimodal likelihoods this contains a single
    /// entry `[(lower, upper)]`; for multimodal likelihoods secondary islands are preserved.
    pub intervals: Vec<(f64, f64)>,
    /// Full scan across the evaluated grid, sorted ascending by the primary POI value.
    pub scan: Vec<FcPointResult>,
}

/// Evaluate the unified Feldman–Cousins acceptance test at an arbitrary $K$-dimensional point
/// `poi_vals` (supporting 1D, 2D, and higher-dimensional confidence belts) in parallel with `rayon`.
pub fn feldman_cousins_point(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
) -> Result<FcPointResult, String> {
    Belt::new(model, opts)?.single_point(poi_vals)
}

/// Evaluate a single $K$-dimensional Feldman–Cousins point using Common Random Numbers (CRN)
/// latent draws keyed strictly by `(opts.seed, toy_index)` (independent of `poi_vals`, `REV-NUM-15`).
pub fn feldman_cousins_point_crn(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
) -> Result<FcPointResult, String> {
    Belt::with_common_numbers(model, opts)?.single_point(poi_vals)
}

/// Construct a 1D unified Feldman–Cousins confidence belt over `[opts.r_min, opts.r_max]` on the
/// primary POI (`model.poi`), respecting the physical boundary ($\mu \ge 0$), automatically
/// extending `r_max` geometrically within the model's bounds when the upper edge is still accepted
/// (`TOY-06`), and bisecting crossing cells (`TOY-10`).
pub fn feldman_cousins_1d(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    feldman_cousins_1d_with_refine(model, opts, &FeldmanCousinsRefineOptions::default(), log)
}

/// Construct a 1D unified Feldman–Cousins confidence belt with explicit [`FeldmanCousinsRefineOptions`]
/// (`TOY-06`, `TOY-10`).
pub fn feldman_cousins_1d_with_refine(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    refine: &FeldmanCousinsRefineOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    Belt::new(model, opts)?.scan_1d(refine, log)
}

/// Construct a 1D unified Feldman–Cousins confidence belt over `[opts.r_min, opts.r_max]` reusing
/// Common Random Numbers (CRN) across all scan points (`REV-NUM-15`), eliminating Monte Carlo
/// belt-edge jitter and spurious noisy islands.
pub fn feldman_cousins_1d_crn(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    feldman_cousins_1d_crn_with_refine(model, opts, &FeldmanCousinsRefineOptions::default(), log)
}

/// Construct a 1D CRN Feldman–Cousins confidence belt with explicit [`FeldmanCousinsRefineOptions`].
pub fn feldman_cousins_1d_crn_with_refine(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    refine: &FeldmanCousinsRefineOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    Belt::with_common_numbers(model, opts)?.scan_1d(refine, log)
}

/// Evaluate a 2D Feldman–Cousins confidence belt over the Cartesian product of `(poi_x, xs)` and
/// `(poi_y, ys)` in parallel with `rayon`, returning results in row-major `(ix, iy)` order.
pub fn feldman_cousins_2d(
    model: &Model,
    poi_x: (&str, &[f64]),
    poi_y: (&str, &[f64]),
    opts: &FeldmanCousinsOptions,
) -> Result<Vec<FcPointResult>, String> {
    Belt::new(model, opts)?.scan_2d(poi_x, poi_y)
}

/// Evaluate a 2D Feldman–Cousins confidence belt over `(poi_x, xs) × (poi_y, ys)` reusing Common
/// Random Numbers across every 2D scan point (`REV-NUM-15`).
pub fn feldman_cousins_2d_crn(
    model: &Model,
    poi_x: (&str, &[f64]),
    poi_y: (&str, &[f64]),
    opts: &FeldmanCousinsOptions,
) -> Result<Vec<FcPointResult>, String> {
    Belt::with_common_numbers(model, opts)?.scan_2d(poi_x, poi_y)
}

/// Compute exact paired `(delta_p, paired_err, unpaired_err)` between two CRN-evaluated
/// [`FcPointResult`] scan points sharing the same `(seed, toy_index)` latent stream.
pub fn compare_fc_crn_pair(pt1: &FcPointResult, pt2: &FcPointResult) -> (f64, f64, f64) {
    let delta_p = pt2.p_value - pt1.p_value;
    let unpaired_err = pt1.p_value_err.hypot(pt2.p_value_err);
    let in_tail = |pt: &FcPointResult| tail_indicators(&pt.q_toys, pt.q_obs, TailDirection::Right);
    let diffs: Vec<f64> = (in_tail(pt1).iter().zip(in_tail(pt2)))
        .map(|(h1, h2)| h2 - h1)
        .collect();
    if diffs.len() < 2 {
        return (delta_p, unpaired_err, unpaired_err);
    }
    let n = diffs.len() as f64;
    let mean = diffs.iter().sum::<f64>() / n;
    let variance = diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n * (n - 1.0));
    (delta_p, variance.sqrt(), unpaired_err)
}

/// What the points of a confidence belt have in common.
struct Belt<'a> {
    model: &'a Model,
    opts: &'a FeldmanCousinsOptions,
    /// The random numbers that all points share; without them each point has its own seed.
    common: Option<Streams>,
    /// What follows the names of the functions and of the method in messages.
    suffixes: (&'static str, &'static str),
    /// Fits the toys, if that is not left to the CPU (`--backend`).
    #[cfg(feature = "gpu")]
    engine: Option<Engine>,
}

/// A point of a belt to test.
struct ToTest<'s> {
    poi_vals: Vec<(String, f64)>,
    /// What its toys are generated from.
    state: &'s ToyGeneratorState,
    /// The seed of its toys, unless all points share their random numbers.
    seed: u64,
}

impl<'a> Belt<'a> {
    fn new(model: &'a Model, opts: &'a FeldmanCousinsOptions) -> Result<Self, String> {
        opts.backend.check_available()?;
        Ok(Belt {
            model,
            opts,
            common: None,
            suffixes: ("", ""),
            #[cfg(feature = "gpu")]
            engine: Engine::unless_cpu(model, opts.backend, &opts.monitor)?,
        })
    }

    fn with_common_numbers(
        model: &'a Model,
        opts: &'a FeldmanCousinsOptions,
    ) -> Result<Self, String> {
        let numbers = CommonNumbers::new(model, opts.seed, CrnSequence::Sobol);
        Ok(Belt {
            common: Some(Streams::Common(numbers)),
            suffixes: ("_crn", "-CRN"),
            ..Self::new(model, opts)?
        })
    }

    fn check_toys(&self) -> Result<(), String> {
        let ctx = format!("feldman_cousins_point{}", self.suffixes.0);
        if !(self.opts.cl > 0.0 && self.opts.cl < 1.0) {
            return Err(format!("{ctx}: cl must be in (0, 1), got {}", self.opts.cl));
        }
        if self.opts.toys_per_point == 0 {
            return Err(format!("{ctx}: toys_per_point must be >= 1"));
        }
        Ok(())
    }

    fn single_point(&self, poi_vals: &[(String, f64)]) -> Result<FcPointResult, String> {
        self.check_toys()?;
        if poi_vals.is_empty() {
            return Err(format!(
                "feldman_cousins_point{}: poi_vals must not be empty",
                self.suffixes.0
            ));
        }
        let state = ToyGeneratorState::prepare(self.model, poi_vals, self.opts.toy_mode, None)?;
        self.test(poi_vals.to_vec(), &state, self.opts.seed)
    }

    /// Test the point `poi_vals` with toys of `state`, from `seed` unless all points share their random numbers.
    fn test(
        &self,
        poi_vals: Vec<(String, f64)>,
        state: &ToyGeneratorState,
        seed: u64,
    ) -> Result<FcPointResult, String> {
        let point = ToTest {
            poi_vals,
            state,
            seed,
        };
        let tested = self.test_all(vec![point])?;
        tested
            .into_iter()
            .next()
            .ok_or("no point was tested".into())
    }

    /// Test all `points`, on the CPU in parallel.
    fn test_all(&self, points: Vec<ToTest>) -> Result<Vec<FcPointResult>, String> {
        #[cfg(feature = "gpu")]
        if let Some(engine) = &self.engine {
            return self.test_on_device(engine, &points);
        }
        in_order(points.into_par_iter().map(|point| self.test_on_cpu(&point)))
    }

    fn test_on_cpu(&self, point: &ToTest) -> Result<FcPointResult, String> {
        let (model, poi_vals, state) = (self.model, &point.poi_vals, point.state);
        let q_obs = feldman_cousins_ratio(model, poi_vals, WarmStart::default())?;

        let own = Streams::Independent { seed: point.seed };
        let streams = self.common.as_ref().unwrap_or(&own);
        let tag = hash_pois(poi_vals, POINT_HASH);
        let warm = state.warm_start(model, true);
        let toys = (0..self.opts.toys_per_point).into_par_iter().map(|i| {
            let toy = state.toy(model, streams, tag, i);
            feldman_cousins_ratio(&toy.to_model(model), poi_vals, warm)
        });
        Ok(self.result(point, q_obs, in_order(toys)?))
    }

    /// Test `points` with the toys of as many of them as possible in one batch: a device does thousands of toys in
    /// about the time of a few.
    #[cfg(feature = "gpu")]
    fn test_on_device(
        &self,
        engine: &Engine,
        points: &[ToTest],
    ) -> Result<Vec<FcPointResult>, String> {
        /// The most toys whose data are kept in memory at once.
        const TOYS_AT_ONCE: usize = 1 << 14;
        let points_at_once = (TOYS_AT_ONCE / self.opts.toys_per_point).max(1);
        let mut results = Vec::with_capacity(points.len());
        for points in points.chunks(points_at_once) {
            let observed = points.par_iter().map(|point| {
                feldman_cousins_ratio(self.model, &point.poi_vals, WarmStart::default())
            });
            let observed = in_order(observed)?;
            let toys: Vec<Vec<DataOverlay>> =
                points.iter().map(|point| self.toys_of(point)).collect();
            // the states keep their curvatures, so that `for_device` finds them
            points.par_iter().for_each(|point| {
                point.state.warm_start(self.model, true);
            });
            let belt_toys = points.iter().zip(&toys).zip(&observed);
            let belt_toys: Vec<BeltToys> = (belt_toys)
                .map(|((point, toys), &q_obs)| self.for_device(point, toys, q_obs))
                .collect::<Result<_, _>>()?;
            let ratios = engine.feldman_cousins_ratios(belt_toys)?;
            for ((point, q_obs), q_toys) in points.iter().zip(observed).zip(ratios) {
                let q_toys = q_toys.into_iter().collect::<Result<Vec<f64>, _>>()?;
                results.push(self.result(point, q_obs, q_toys));
            }
        }
        Ok(results)
    }

    /// The data of the toys of `point`: the same that [`Self::test_on_cpu`] fits.
    #[cfg(feature = "gpu")]
    fn toys_of(&self, point: &ToTest) -> Vec<DataOverlay> {
        let own = Streams::Independent { seed: point.seed };
        let streams = self.common.as_ref().unwrap_or(&own);
        let tag = hash_pois(&point.poi_vals, POINT_HASH);
        (0..self.opts.toys_per_point)
            .into_par_iter()
            .map(|i| point.state.toy(self.model, streams, tag, i).into_overlay())
            .collect()
    }

    #[cfg(feature = "gpu")]
    fn for_device<'t>(
        &'t self,
        point: &'t ToTest,
        toys: &'t [DataOverlay],
        observed: f64,
    ) -> Result<BeltToys<'t>, String> {
        let start = point.state.warm_start(self.model, true);
        let index_of = |(name, value): &(String, f64)| {
            let index = self.model.index(name);
            index
                .map(|k| (k, *value))
                .ok_or_else(|| format!("unknown POI '{name}'"))
        };
        let tested = point
            .poi_vals
            .iter()
            .map(index_of)
            .collect::<Result<_, _>>()?;
        let on_cpu = move |i: usize| {
            let toy = self.model.with_data_overlay(toys[i].clone());
            feldman_cousins_ratio(&toy, &point.poi_vals, start)
        };
        Ok(BeltToys {
            toys,
            tested,
            observed,
            start,
            on_cpu: Box::new(on_cpu),
        })
    }

    /// The result at a point with the ratios `q_obs` of the data and `q_toys` of the toys.
    fn result(&self, point: &ToTest, q_obs: f64, q_toys: Vec<f64>) -> FcPointResult {
        let n = q_toys.len();
        let k = q_toys.iter().filter(|&&q| q >= q_obs - TAIL_EPS).count();
        let p_value = k as f64 / n as f64;
        let (_, _, p_value_err) = clopper_pearson_1sigma(k, n);
        let mut sorted = q_toys.clone();
        sorted.sort_by(f64::total_cmp);
        let at_quantile = ((self.opts.cl * n as f64).floor() as usize).min(n - 1);
        FcPointResult {
            poi_vals: point.poi_vals.clone(),
            q_obs,
            q_crit: sorted[at_quantile],
            p_value,
            p_value_err,
            in_belt: p_value >= 1.0 - self.opts.cl,
            q_toys,
        }
    }

    fn scan_2d(
        &self,
        (name_x, xs): (&str, &[f64]),
        (name_y, ys): (&str, &[f64]),
    ) -> Result<Vec<FcPointResult>, String> {
        if xs.is_empty() || ys.is_empty() {
            return Err(format!(
                "feldman_cousins_2d{}: grid axes must not be empty",
                self.suffixes.0
            ));
        }
        self.check_toys()?;
        let at = |x: f64, y: f64| vec![(name_x.to_string(), x), (name_y.to_string(), y)];
        let points: Vec<Vec<(String, f64)>> = (xs.iter())
            .flat_map(|&x| ys.iter().map(move |&y| at(x, y)))
            .collect();
        let states = if self.opts.toy_mode == ToyMode::Frequentist {
            // The first column one after the other, and from there all rows (`TOY-14`).
            let column = self.states_along(xs.iter().map(|&x| at(x, ys[0])), None)?;
            let rows = column.into_par_iter().zip(xs).map(|(first, &x)| {
                let others = ys[1..].iter().map(|&y| at(x, y));
                let mut row = self.states_along(others, Some(&first))?;
                row.insert(0, first);
                Ok(row)
            });
            in_order(rows)?.into_iter().flatten().collect()
        } else {
            self.independent_states(&points)?
        };
        let to_test = points.into_iter().zip(&states).enumerate();
        let to_test = to_test.map(|(i, (poi_vals, state))| ToTest {
            poi_vals,
            state,
            seed: derive_toy_seed(self.opts.seed, SCAN_2D_SEEDS, i),
        });
        self.test_all(to_test.collect())
    }

    /// The states at `points`, whose generation does not need a fit.
    fn independent_states(
        &self,
        points: &[Vec<(String, f64)>],
    ) -> Result<Vec<ToyGeneratorState>, String> {
        let prepare = |point: &Vec<(String, f64)>| {
            ToyGeneratorState::prepare(self.model, point, self.opts.toy_mode, None)
        };
        in_order(points.par_iter().map(prepare))
    }

    /// The states at `points` one after the other: the conditional fit of each starts from that of the one before, the
    /// first from that of `neighbour` (`TOY-14`).
    fn states_along(
        &self,
        points: impl Iterator<Item = Vec<(String, f64)>>,
        neighbour: Option<&ToyGeneratorState>,
    ) -> Result<Vec<ToyGeneratorState>, String> {
        let mut states: Vec<ToyGeneratorState> = Vec::new();
        for point in points {
            let start = states.last().or(neighbour).map(|state| state.base_params());
            let state = ToyGeneratorState::prepare(self.model, &point, self.opts.toy_mode, start)?;
            states.push(state);
        }
        Ok(states)
    }

    fn at(&self, r: f64) -> Vec<(String, f64)> {
        vec![(self.model.names[self.model.primary_poi()].clone(), r)]
    }

    /// The states at the ascending `rs`: that nearest to a known fit, and from there one after the other in both
    /// directions (`TOY-14`).
    fn states_1d(
        &self,
        rs: &[f64],
        starts: &mut NearestStarts,
    ) -> Result<Vec<ToyGeneratorState>, String> {
        let (model, mode) = (self.model, self.opts.toy_mode);
        if mode != ToyMode::Frequentist {
            let points: Vec<Vec<(String, f64)>> = rs.iter().map(|&r| self.at(r)).collect();
            return self.independent_states(&points);
        }
        let initial = model.initial[model.primary_poi()];
        let distance = |i: usize| starts.distance(rs[i]).unwrap_or((rs[i] - initial).abs());
        let first = (0..rs.len())
            .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
            .unwrap_or(0);
        let start = starts.nearest(rs[first]);
        let state = ToyGeneratorState::prepare(model, &self.at(rs[first]), mode, start)?;
        let (below, above) = (&rs[..first], &rs[first + 1..]);
        let (below, above) = rayon::join(
            || self.states_along(below.iter().rev().map(|&r| self.at(r)), Some(&state)),
            || self.states_along(above.iter().map(|&r| self.at(r)), Some(&state)),
        );
        let mut states = below?;
        states.reverse();
        states.push(state);
        states.extend(above?);
        for (&r, state) in rs.iter().zip(&states) {
            starts.record(r, state);
        }
        Ok(states)
    }

    fn scan_1d(
        &self,
        refine: &FeldmanCousinsRefineOptions,
        log: &dyn Fn(&str),
    ) -> Result<FeldmanCousinsResult, String> {
        let (model, opts) = (self.model, self.opts);
        let ctx = format!("feldman_cousins_1d{}", self.suffixes.0);
        let label = format!("FeldmanCousins{}", self.suffixes.1);
        if !(opts.cl > 0.0 && opts.cl < 1.0) {
            return Err(format!("{ctx}: cl must be in (0, 1), got {}", opts.cl));
        }
        if opts.points < 2 {
            return Err(format!("{ctx}: points must be >= 2, got {}", opts.points));
        }
        if opts.toys_per_point == 0 {
            return Err(format!("{ctx}: toys_per_point must be >= 1"));
        }
        if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
            return Err(format!(
                "{ctx}: invalid range [{}, {}]",
                opts.r_min, opts.r_max
            ));
        }
        log(&format!(
            "{label} 1D ({:.1}% CL, {} points in [{}, {}], {} toys/point, {}):",
            100.0 * opts.cl,
            opts.points,
            g(opts.r_min, 5),
            g(opts.r_max, 5),
            opts.toys_per_point,
            opts.toy_mode.as_str()
        ));

        let alpha = 1.0 - opts.cl;
        let mut starts = NearestStarts::default();
        let test_all = |rs: &[f64], starts: &mut NearestStarts, n_before: usize| {
            let states = self.states_1d(rs, starts)?;
            let to_test = rs.iter().zip(&states).enumerate();
            let to_test = to_test.map(|(i, (&r, state))| ToTest {
                poi_vals: self.at(r),
                state,
                seed: derive_toy_seed(opts.seed, SCAN_SEEDS, n_before + i),
            });
            self.test_all(to_test.collect())
        };
        let rs: Vec<f64> = std::iter::once(opts.r_min)
            .chain(steps(opts.r_min, opts.r_max, opts.points - 1))
            .collect();
        let mut scan = test_all(&rs, &mut starts, 0)?;

        // TOY-06: geometrically extend r_max (within model.bounds[poi].1) if the upper scan edge is
        // still inside the acceptance region (or holds the highest p_value so far).
        let (model_lo, model_hi) = model.bounds[model.primary_poi()];
        let mut r_max = opts.r_max;
        let max_rounds = if refine.auto_extend_upper {
            refine.max_extend_steps
        } else {
            0
        };
        for _ in 0..max_rounds {
            let edge = scan.len() - 1;
            if scan[edge].p_value < alpha && index_of_peak(&scan) != edge {
                break;
            }
            let next = (r_max + (r_max - opts.r_min).max(1.0)).min(model_hi);
            if next <= r_max + 1e-12 * r_max.abs().max(1.0) {
                break;
            }
            let rs: Vec<f64> = steps(r_max, next, (opts.points / 2).max(5)).collect();
            let more = test_all(&rs, &mut starts, scan.len())?;
            if self.common.is_none() {
                log(&format!(
                    "  {label} auto-extended scan upper edge: {} -> {} (+{} points)",
                    g(r_max, 5),
                    g(next, 5),
                    more.len()
                ));
            }
            scan.extend(more);
            r_max = next;
        }

        let peak = index_of_peak(&scan);
        if scan[peak].p_value < alpha {
            return Err(format!(
                "{ctx}: no scan point in [{}, {}] has p_value >= {:.4} (max p = {:.4} at r = {})",
                g(opts.r_min, 5),
                g(r_max, 5),
                alpha,
                scan[peak].p_value,
                g(scan[peak].poi_vals[0].1, 5)
            ));
        }

        let mut n_refined = 0;
        let mut test_between = |r: f64| {
            let seed = derive_toy_seed(opts.seed, CROSSING_SEEDS, n_refined);
            n_refined += 1;
            let state = starts.prepare(model, r, opts.toy_mode)?;
            self.test(self.at(r), &state, seed)
        };
        let mut crossing = |a: &FcPointResult, b: &FcPointResult| {
            find_crossing(a.into(), b.into(), alpha, refine, &mut test_between)
        };

        // The accepted intervals, whose ends are crossings, or `None` at an edge of the scan.
        let mut intervals = Vec::new();
        let (mut lower, mut upper) = (None, None);
        let is_accepted = |i: &usize| scan[*i].p_value >= alpha;
        let mut next = 0;
        while let Some(start) = (next..scan.len()).find(is_accepted) {
            next = (start..scan.len())
                .find(|i| !is_accepted(i))
                .unwrap_or(scan.len());
            let lo = match start {
                0 => None,
                _ => Some(crossing(&scan[start - 1], &scan[start])?),
            };
            let hi = match scan.get(next) {
                None => None,
                Some(above) => Some(crossing(&scan[next - 1], above)?),
            };
            let end_of = |end: Option<(f64, f64)>, edge: f64| end.map_or(edge, |(r, _)| r);
            intervals.push((end_of(lo, opts.r_min), end_of(hi, r_max)));
            if (start..next).contains(&peak) {
                (lower, upper) = (lo, hi);
            }
        }

        let physical_lo = if model_lo < 0.0 { model_lo } else { 0.0 };
        let is_physical = opts.r_min <= physical_lo + 1e-12 * physical_lo.abs().max(1.0);
        let at_lower_boundary = lower.is_none();
        let at_upper_boundary = upper.is_none();
        let hit_lower_scan_edge = at_lower_boundary && !is_physical;
        let edge_err = if is_physical { 0.0 } else { f64::NAN };
        let (lower, lower_err) = lower.unwrap_or((opts.r_min, edge_err));
        let (upper, upper_err) = upper.unwrap_or((r_max, f64::NAN));

        let mut warnings = Vec::new();
        if hit_lower_scan_edge {
            warnings.push(format!(
                "{label}: lower confidence interval endpoint hit artificial scan edge r_min = {} (physical lower bound is {}); widen r_min to resolve the lower crossing",
                g(lower, 5),
                g(physical_lo, 5)
            ));
        }
        if at_upper_boundary {
            warnings.push(format!(
                "{label}: upper confidence interval endpoint hit scan/domain edge r_max = {} while still accepted (p = {:.4} >= {:.4}); widen r_max / POI upper bound to resolve the upper crossing",
                g(upper, 5),
                scan[scan.len() - 1].p_value,
                alpha
            ));
        }
        for warning in &warnings {
            log(&format!("WARNING: {warning}"));
        }
        let converged = warnings.is_empty();
        log(&format!(
            "  {label} {:.1}% CL interval: [{}, {}] (+/- {}, +/- {}){}",
            100.0 * opts.cl,
            g(lower, 5),
            g(upper, 5),
            g(lower_err, 4),
            g(upper_err, 4),
            if converged {
                ""
            } else {
                " [TRUNCATED AT SCAN EDGE]"
            }
        ));
        Ok(FeldmanCousinsResult {
            cl: opts.cl,
            lower,
            lower_err,
            upper,
            upper_err,
            at_lower_boundary,
            at_upper_boundary,
            hit_lower_scan_edge,
            hit_upper_scan_edge: at_upper_boundary,
            converged,
            warnings,
            intervals,
            scan,
        })
    }
}

/// `n` equal steps from `from` to exactly `to`, without `from`.
fn steps(from: f64, to: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = (to - from) / n as f64;
    (1..=n).map(move |k| if k == n { to } else { from + step * k as f64 })
}

/// The point with the highest p-value, the last one if there are several.
fn index_of_peak(scan: &[FcPointResult]) -> usize {
    (0..scan.len())
        .max_by(|&a, &b| scan[a].p_value.total_cmp(&scan[b].p_value))
        .unwrap_or(0)
}

/// The p-value at a value of the POI.
#[derive(Clone, Copy)]
struct Tested {
    r: f64,
    p: f64,
    err: f64,
}

impl From<&FcPointResult> for Tested {
    fn from(point: &FcPointResult) -> Self {
        Tested {
            r: point.poi_vals[0].1,
            p: point.p_value,
            err: point.p_value_err,
        }
    }
}

/// Where the p-value crosses `alpha` between two points, and the uncertainty of that: by bisection to the accuracy that
/// `refine` asks for (`TOY-10`), and then linearly.
fn find_crossing(
    mut lo: Tested,
    mut hi: Tested,
    alpha: f64,
    refine: &FeldmanCousinsRefineOptions,
    test: &mut dyn FnMut(f64) -> Result<FcPointResult, String>,
) -> Result<(f64, f64), String> {
    let max_iters = if refine.refine_bisection {
        refine.max_bisect_iters
    } else {
        0
    };
    for _ in 0..max_iters {
        let r = 0.5 * (lo.r + hi.r);
        if 0.5 * (hi.r - lo.r).abs() <= target_accuracy(r, refine) {
            break;
        }
        let mid = Tested::from(&test(r)?);
        if (mid.p >= alpha) == (lo.p >= alpha) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dr = (hi.r - lo.r).abs();
    let dp = hi.p - lo.p;
    if dp.abs() <= 1e-15 {
        return Ok((0.5 * (lo.r + hi.r), 0.5 * dr));
    }
    let fraction = ((alpha - lo.p) / dp).clamp(0.0, 1.0);
    let p_err = ((1.0 - fraction) * lo.err).hypot(fraction * hi.err);
    // Floor endpoint uncertainty at half the final bracket width (`TOY-10`).
    let err = (p_err * dr / dp.abs()).max(0.5 * dr).min(dr);
    Ok((lo.r + fraction * (hi.r - lo.r), err))
}

/// The accuracy asked for at `r`: the stricter one of the absolute and the relative one, or 1 % without any.
fn target_accuracy(r: f64, refine: &FeldmanCousinsRefineOptions) -> f64 {
    let scale = r.abs().max(1e-3);
    let is_set = |acc: &f64| *acc > 0.0 && acc.is_finite();
    let absolute = Some(refine.r_abs_acc).filter(is_set);
    let relative = Some(refine.r_rel_acc).filter(is_set).map(|acc| acc * scale);
    match (absolute, relative) {
        (Some(a), Some(b)) => a.min(b),
        (one, other) => one.or(other).unwrap_or(1e-2 * scale),
    }
}
