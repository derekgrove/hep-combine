//! The test statistics of `toys::test_stats` from certified minima.

use super::certify::{Certificate, Minimum};
use super::setup::FitSetup;
use super::{Engine, Ensemble, OnCpu, Values, Verdict};
use crate::model::DataOverlay;
use crate::toys::hybrid_new::TAIL_EPS;
use crate::toys::test_stats::WarmStart;
use crate::toys::{TestStatKind, ToyGeneratorState, ToyMode};

/// Toys whose test statistic is this close to the observed one are fitted by the CPU.
pub const CONTESTED: f64 = 1e-4;
/// The same for the best-fit signal strength, where a one-sided test statistic becomes 0 or changes its sign.
const CONTESTED_POI: f64 = 1e-4;
/// By how much a conditional fit may be below the best fit.
const NLL_PRECISION: f64 = 1e-7;
/// Above the tested signal strength by more than this, a best fit does not speak against it (as in `test_stats`).
const POI_PRECISION: f64 = 1e-12;

/// What a one-sided test statistic makes of the profile likelihood ratio, depending on the best-fit signal strength.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Side {
    /// Nothing: it is two-sided.
    Both,
    /// 0 if the best fit is above this value.
    ZeroAbove(f64),
    /// 0 if the best fit is at most this value.
    ZeroUpTo(f64),
    /// Its negative if the best fit is above this value.
    NegativeAbove(f64),
}

impl Side {
    /// The signal strength at which the test statistic changes.
    fn edge(self) -> Option<f64> {
        match self {
            Side::Both => None,
            Side::ZeroAbove(edge) | Side::ZeroUpTo(edge) | Side::NegativeAbove(edge) => Some(edge),
        }
    }

    /// Whether the test statistic is 0 for the best-fit value `best`.
    fn is_zero_at(self, best: f64) -> bool {
        match self {
            Side::ZeroAbove(edge) => best > edge + POI_PRECISION,
            Side::ZeroUpTo(edge) => best <= edge,
            Side::Both | Side::NegativeAbove(_) => false,
        }
    }

    fn apply(self, ratio: f64, best: f64) -> f64 {
        match self {
            _ if self.is_zero_at(best) => 0.0,
            Side::NegativeAbove(edge) if best > edge + POI_PRECISION => -ratio,
            _ => ratio,
        }
    }
}

/// A profile likelihood ratio: a best fit, and a fit with the tested parameters held.
#[derive(Clone, Copy)]
struct Ratio {
    poi: usize,
    side: Side,
    observed: f64,
}

impl Ratio {
    /// Whether a toy needs its conditional fit, given the end of its best fit on the device.
    /// Uses `2 * CONTESTED_POI` because `best` here is pre-certification (before `f64` polishing).
    fn needs_conditional_fit(&self, best: &[f64]) -> bool {
        let is_near_edge = |edge: f64| (best[self.poi] - edge).abs() <= 2.0 * CONTESTED_POI;
        !self.side.is_zero_at(best[self.poi]) || self.side.edge().is_some_and(is_near_edge)
    }

    fn verdict(&self, minima: &[Minimum]) -> Verdict<f64> {
        let best = &minima[0];
        let best_poi = best.point[self.poi];
        // A best fit that is pushed against the end of its range is exactly there, and on a definite side.
        let is_near = |edge: f64| (best_poi - edge).abs() <= CONTESTED_POI;
        if self.side.edge().is_some_and(is_near) && !best.at_bound.contains(&self.poi) {
            return Verdict::Contested;
        }
        let q = match minima.get(1) {
            Some(conditional) if conditional.nll < best.nll - NLL_PRECISION => {
                return Verdict::Inconsistent;
            }
            Some(conditional) => {
                let ratio = (2.0 * (conditional.nll - best.nll)).max(0.0);
                self.side.apply(ratio, best_poi)
            }
            None if self.side.is_zero_at(best_poi) => 0.0,
            None => return Verdict::Inconsistent,
        };
        // no toy can be below an observed 0 of a statistic that is never negative
        let all_in_tail = self.observed <= TAIL_EPS && !matches!(self.side, Side::NegativeAbove(_));
        if !all_in_tail && (q - self.observed).abs() <= CONTESTED {
            return Verdict::Contested;
        }
        Verdict::Value(q)
    }
}

/// Specification of a hypothesis-test statistic to evaluate across a batch of toys.
#[derive(Clone, Copy)]
pub(crate) struct TestedStat {
    pub kind: TestStatKind,
    pub mu: f64,
    pub observed: f64,
    /// Use `Certificate::OF_THE_GRID` (`1e-12` EDM) when pairwise S+B vs B-only quantile comparisons are active.
    pub tight_for_grid: bool,
}

/// The toys of a point of a Feldman-Cousins belt.
pub(crate) struct BeltToys<'a> {
    pub toys: &'a [DataOverlay],
    /// The tested values of the parameters of interest.
    pub tested: Vec<(usize, f64)>,
    /// The ratio of the data there.
    pub observed: f64,
    /// The point where the toys were generated, with the curvature of the likelihood there.
    pub start: WarmStart<'a>,
    pub on_cpu: OnCpu<'a, f64>,
}

impl Engine {
    /// The test statistic `spec.kind` at `spec.mu` of every toy: what `on_cpu` gives, to the precision of a fit.
    ///
    /// `spec.observed` is the test statistic of the data, which the toys will be compared with, and `start` the point
    /// where they were generated, with the curvature of the likelihood there.
    pub(crate) fn test_statistics(
        &self,
        spec: TestedStat,
        start: WarmStart,
        toys: &[DataOverlay],
        on_cpu: impl Fn(usize) -> Result<f64, String> + Sync,
    ) -> Result<Values<f64>, String> {
        let TestedStat {
            kind,
            mu,
            observed,
            tight_for_grid,
        } = spec;
        let certificate = if tight_for_grid {
            Certificate::OF_THE_GRID
        } else {
            Certificate::OF_THE_LIKELIHOOD
        };
        let poi = self.model().primary_poi();
        let (lo, hi) = self.model().bounds[poi];
        let hi_for_mu = if hi < mu {
            (mu * 2.0).max(mu + 1.0)
        } else {
            hi
        };
        let (tested, range, side) = match kind {
            // it has no fits
            TestStatKind::Lep => return Ok(self.evaluate_unfitted(toys.len(), on_cpu)),
            TestStatKind::Tev => {
                return self.ratios_of_profiled(mu, observed, certificate, start, toys, on_cpu);
            }
            TestStatKind::Lhc => (mu, (lo.max(0.0), hi_for_mu), Side::ZeroAbove(mu)),
            TestStatKind::LhcFc => (mu, (lo.min(0.0), hi), Side::NegativeAbove(mu)),
            TestStatKind::Profile => (mu, (lo.min(mu), hi_for_mu), Side::Both),
            TestStatKind::Mlz => (0.0, (lo, hi), Side::ZeroUpTo(0.0)),
        };
        let ratio = Ratio {
            poi,
            side,
            observed,
        };
        let belt_toys = BeltToys {
            toys,
            tested: vec![(poi, tested)],
            observed,
            start,
            on_cpu: Box::new(on_cpu),
        };
        self.evaluate_one(self.profile_ratios(ratio, belt_toys, Some(range), certificate))
    }

    /// The Feldman-Cousins profile likelihood ratio of every toy of some points.
    pub(crate) fn feldman_cousins_ratios<'a>(
        &'a self,
        points: Vec<BeltToys<'a>>,
    ) -> Result<Vec<Values<f64>>, String> {
        let poi = self.model().primary_poi();
        let (lo, hi) = self.model().bounds[poi];
        let ensemble = |point: BeltToys<'a>| {
            let is_primary_only = matches!(point.tested[..], [(k, _)] if k == poi);
            let range = is_primary_only.then_some((lo.min(0.0), hi));
            let ratio = Ratio {
                poi,
                side: Side::Both,
                observed: point.observed,
            };
            self.profile_ratios(ratio, point, range, Certificate::OF_THE_LIKELIHOOD)
        };
        let ensembles: Vec<Ensemble<f64>> = points.into_iter().map(ensemble).collect();
        self.evaluate(&ensembles)
    }

    /// The best fits and those with the tested values held.
    fn profile_ratios<'a>(
        &'a self,
        ratio: Ratio,
        of: BeltToys<'a>,
        poi_range: Option<(f64, f64)>,
        certificate: Certificate,
    ) -> Ensemble<'a, f64> {
        let pois: Vec<usize> = of.tested.iter().map(|&(k, _)| k).collect();
        let setup = |fixed: &[(usize, f64)]| {
            let mut fit_setup =
                FitSetup::new(self.model(), of.start.metric?, fixed, &pois, poi_range)?;
            fit_setup.certificate = certificate;
            Some(fit_setup)
        };
        let fits = setup(&[]).zip(setup(&of.tested));
        Ensemble {
            toys: of.toys,
            fits: fits.map_or(Vec::new(), |(best, conditional)| vec![best, conditional]),
            start: self.start_point(of.start),
            needs_all: Box::new(move |best| ratio.needs_conditional_fit(best)),
            statistic: Box::new(move |_, minima| ratio.verdict(minima)),
            on_cpu: of.on_cpu,
        }
    }

    /// The Tevatron statistic: 2 [NLL(0) - NLL(mu)], both profiled.
    fn ratios_of_profiled(
        &self,
        mu: f64,
        observed: f64,
        certificate: Certificate,
        start: WarmStart,
        toys: &[DataOverlay],
        on_cpu: impl Fn(usize) -> Result<f64, String> + Sync,
    ) -> Result<Values<f64>, String> {
        let poi = self.model().primary_poi();
        let setup = |value| {
            let mut fit_setup =
                FitSetup::new(self.model(), start.metric?, &[(poi, value)], &[poi], None)?;
            fit_setup.certificate = certificate;
            Some(fit_setup)
        };
        let fits = setup(0.0).zip(setup(mu));
        let statistic = |_: usize, minima: &[Minimum]| match minima {
            [at_zero, at_mu] => {
                let q = 2.0 * (at_zero.nll - at_mu.nll);
                if (q - observed).abs() <= CONTESTED {
                    Verdict::Contested
                } else {
                    Verdict::Value(q)
                }
            }
            _ => Verdict::Inconsistent,
        };
        self.evaluate_one(Ensemble {
            toys,
            fits: fits.map_or(Vec::new(), |(at_zero, at_mu)| vec![at_zero, at_mu]),
            start: self.start_point(start),
            needs_all: Box::new(|_| true),
            statistic: Box::new(statistic),
            on_cpu: Box::new(on_cpu),
        })
    }

    /// The `statistic` of the best fit of every toy, with the parameters `fixed` held: for tests of goodness of fit.
    ///
    /// `start` is a point near all the best fits, and `certificate` depends on whether the statistic is one of the
    /// likelihood or of the fitted point.
    pub(crate) fn best_fits<T: Send>(
        &self,
        fixed: &[(String, f64)],
        certificate: Certificate,
        start: &[f64],
        toys: &[DataOverlay],
        statistic: impl Fn(usize, &Minimum) -> Verdict<T> + Sync,
        on_cpu: impl Fn(usize) -> Result<T, String> + Sync,
    ) -> Result<Values<T>, String> {
        let model = self.model();
        let index_of = |(name, value): &(String, f64)| match model.index(name) {
            Some(k) => Ok((k, *value)),
            None => Err(format!("unknown parameter '{name}'")),
        };
        let fixed: Vec<(usize, f64)> = fixed.iter().map(index_of).collect::<Result<_, _>>()?;
        let held: Vec<usize> = fixed.iter().map(|&(k, _)| k).collect();
        let around_start = ToyGeneratorState::from_fitted_point(
            model,
            ToyMode::Frequentist,
            start.to_vec(),
            model.pois.clone(),
            start[model.primary_poi()],
        );
        let metric = around_start.curvature(model);
        let mut setup =
            metric.and_then(|metric| FitSetup::new(model, &metric, &fixed, &held, None));
        if let Some(setup) = &mut setup {
            setup.certificate = certificate;
        }
        self.evaluate_one(Ensemble {
            toys,
            fits: setup.into_iter().collect(),
            start,
            needs_all: Box::new(|_| true),
            statistic: Box::new(|toy, minima| match minima {
                [best] => statistic(toy, best),
                _ => Verdict::Inconsistent,
            }),
            on_cpu: Box::new(on_cpu),
        })
    }

    fn evaluate_one<T: Send>(&self, ensemble: Ensemble<T>) -> Result<Values<T>, String> {
        let values = self.evaluate(&[ensemble])?;
        Ok(values.into_iter().flatten().collect())
    }

    fn start_point<'a>(&'a self, start: WarmStart<'a>) -> &'a [f64] {
        start.point.unwrap_or(&self.model().initial)
    }
}

#[cfg(test)]
mod tests {
    //! A device that returns wrong end points changes nothing: neither the test statistics nor what is concluded from
    //! them.

    use hep_combine_gpu::{
        DeviceInfo, EnsembleFitter, Evaluations, FitBatch, FitBatchEnd, FitEnd, GpuError, ToyData,
    };

    use super::*;
    use crate::backend::{Backend, EnsembleMonitor, EnsembleStats};
    use crate::model::Model;
    use crate::toys::{
        evaluate_test_stat, generate_toys, TestStatKind, ToyGeneratorState, ToyMode,
    };

    /// A device whose end points are spoiled by `fault`, which gets the number of the toy.
    struct FaultyFitter<F> {
        inner: Box<dyn EnsembleFitter>,
        fault: F,
    }

    impl<F: Fn(usize, &mut FitEnd) + Send + Sync> EnsembleFitter for FaultyFitter<F> {
        fn info(&self) -> &DeviceInfo {
            self.inner.info()
        }

        fn evaluate(&self, data: &ToyData, points: &[f64]) -> Result<Evaluations, GpuError> {
            self.inner.evaluate(data, points)
        }

        fn fit(&self, batch: &FitBatch) -> Result<FitBatchEnd, GpuError> {
            let mut end = self.inner.fit(batch)?;
            for (toy, fits) in end.toys.iter_mut().enumerate() {
                fits.iter_mut().for_each(|fit| (self.fault)(toy, fit));
            }
            Ok(end)
        }
    }

    fn model() -> Model {
        let examples = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/quick_demo/card.txt");
        let (card, model) = crate::load(examples, "125", &crate::quiet).unwrap();
        model.with_combine_ranges(&card)
    }

    const TOYS: usize = 200;
    const TESTED: f64 = 1.0;

    /// The test statistic `kind` of toys whose fits end with `fault`, compared with `observed`; and what became of them.
    /// All toys have to agree with the CPU, and those that the CPU fits itself have to be bit-identical.
    fn check(
        kind: TestStatKind,
        observed: f64,
        fault: impl Fn(usize, &mut FitEnd) + Send + Sync + 'static,
    ) -> EnsembleStats {
        let model = model();
        let monitor = EnsembleMonitor::default();
        let mut engine = Engine::new(&model, Backend::Reference, &monitor).unwrap();
        engine.fitter = Box::new(FaultyFitter {
            inner: engine.fitter,
            fault,
        });

        let toys = generate_toys(&model, TOYS, TESTED, ToyMode::Frequentist, 3).unwrap();
        let toys: Vec<DataOverlay> = toys.into_iter().map(|toy| toy.into_overlay()).collect();
        let state = ToyGeneratorState::from_fitted_point(
            &model,
            ToyMode::Frequentist,
            model.nominal(TESTED),
            model.pois.clone(),
            TESTED,
        );
        let metric = state.curvature(&model);
        let start = WarmStart {
            point: Some(state.base_params()),
            metric: metric.as_ref(),
        };
        let on_cpu =
            |i: usize| evaluate_test_stat(&model.with_data_overlay(toys[i].clone()), kind, TESTED);
        let values = engine
            .test_statistics(
                TestedStat {
                    kind,
                    mu: TESTED,
                    observed,
                    tight_for_grid: false,
                },
                start,
                &toys,
                on_cpu,
            )
            .unwrap();
        for (i, q) in values.into_iter().enumerate() {
            let (q, expected) = (q.unwrap(), on_cpu(i).unwrap());
            assert!(
                (q - expected).abs() <= 2e-6,
                "toy {i}: {q} instead of {expected}"
            );
            if (expected - observed).abs() <= 0.5 * CONTESTED {
                assert_eq!(q.to_bits(), expected.to_bits(), "contested toy {i}");
            }
        }
        let stats = monitor.stats();
        let sum = stats.certified_direct
            + stats.polished
            + stats.contested_fallback
            + stats.failed_fallback;
        assert_eq!((stats.total_toys, sum), (TOYS, TOYS));
        stats
    }

    /// The test statistic of a toy, to be taken as the observed one.
    fn statistic_of_toy(kind: TestStatKind, i: usize) -> f64 {
        let model = model();
        let toys = generate_toys(&model, TOYS, TESTED, ToyMode::Frequentist, 3).unwrap();
        evaluate_test_stat(&toys[i].to_model(&model), kind, TESTED).unwrap()
    }

    #[test]
    fn good_end_points_are_certified() {
        let stats = check(TestStatKind::Profile, 1e3, |_, _| ());
        assert!(stats.certified_direct >= TOYS * 95 / 100, "{stats}");
        assert_eq!((stats.contested_fallback, stats.failed_fallback), (0, 0));
    }

    #[test]
    fn end_points_that_are_no_numbers_go_to_the_cpu() {
        for bad in [f64::NAN, f64::INFINITY] {
            let stats = check(TestStatKind::Profile, 1e3, move |toy, end| {
                let k = toy % end.point.len();
                end.point[k] = bad;
            });
            assert_eq!(stats.failed_fallback, TOYS, "{stats}");
        }
    }

    /// Every nuisance 0.1 sigma from its best value, in turn: none may be taken for a minimum.
    #[test]
    fn moved_end_points_are_never_certified_as_they_are() {
        let nuisances = model().n_lnn;
        let stats = check(TestStatKind::Profile, 1e3, move |toy, end| {
            end.point[toy % nuisances] += 0.1;
        });
        assert_eq!(stats.certified_direct, 0, "{stats}");
    }

    #[test]
    fn far_end_points_and_false_reports_of_convergence_are_found() {
        let stats = check(TestStatKind::Lhc, 1e3, |toy, end| {
            end.converged = true;
            let far = if toy % 2 == 0 { 4.0 } else { -4.0 };
            end.point.iter_mut().for_each(|x| *x += far);
        });
        assert_eq!(stats.certified_direct, 0, "{stats}");
        // every second toy is right, and says that it is not
        let stats = check(TestStatKind::Lhc, 1e3, |toy, end| {
            end.converged = toy % 2 == 0
        });
        assert!(stats.failed_fallback <= TOYS / 2, "{stats}");
    }

    /// A toy exactly at the observed value is on the side where the CPU has it, for every statistic with fits.
    #[test]
    fn contested_toys_are_decided_by_the_cpu() {
        for kind in [
            TestStatKind::Lhc,
            TestStatKind::LhcFc,
            TestStatKind::Profile,
            TestStatKind::Tev,
            TestStatKind::Mlz,
        ] {
            let toy = (0..TOYS).find(|&i| statistic_of_toy(kind, i).abs() > 0.01);
            let observed = statistic_of_toy(kind, toy.unwrap());
            let stats = check(kind, observed, |_, _| ());
            assert!(stats.contested_fallback >= 1, "{kind:?}: {stats}");
        }
    }

    /// Where the best fit is at the tested signal strength, the one-sided statistic becomes 0.
    #[test]
    fn toys_at_the_edge_of_a_one_sided_statistic_are_decided_by_the_cpu() {
        let model = model();
        let monitor = EnsembleMonitor::default();
        let engine = Engine::new(&model, Backend::Reference, &monitor).unwrap();
        let toy = generate_toys(&model, 1, TESTED, ToyMode::Frequentist, 3).unwrap();
        let best = crate::toys::evaluate_best_fit_poi(&toy[0].to_model(&model)).unwrap();
        assert!(best > 0.0);
        let toys = [toy[0].clone().into_overlay()];
        let state = ToyGeneratorState::from_fitted_point(
            &model,
            ToyMode::Frequentist,
            model.nominal(best),
            model.pois.clone(),
            best,
        );
        let metric = state.curvature(&model);
        let start = WarmStart {
            point: Some(state.base_params()),
            metric: metric.as_ref(),
        };
        // the CPU's answer is one that no fit gives
        let on_cpu = |_: usize| Ok(-7.0);
        for (kind, by) in [
            (TestStatKind::Lhc, 0.5e-4),
            (TestStatKind::Lhc, -0.5e-4),
            (TestStatKind::LhcFc, 0.5e-4),
        ] {
            let q = engine.test_statistics(
                TestedStat {
                    kind,
                    mu: best + by,
                    observed: 1e3,
                    tight_for_grid: false,
                },
                start,
                &toys,
                on_cpu,
            );
            assert_eq!(q.unwrap(), [Ok(-7.0)], "{kind:?}");
        }
        assert_eq!(monitor.stats().contested_fallback, 3);
    }
}
