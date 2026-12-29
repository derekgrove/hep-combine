//! The background-only hypothesis, r = 0: its fit to the data and its Asimov datasets, which all signal points share.

use std::sync::Arc;
use std::time::Instant;

use super::{apply_poi_range, signal_cell_indices, validate_options, SignalGridOptions};
use crate::equilibrated::{selected, Equilibrated, EquilibratedCholesky};
use crate::error::{EngineError, EngineResult};
use crate::fit::{fit, minimize_typed, Metric};
use crate::likelihood::observables_moved_to;
use crate::model::{Constraint, DataOverlay, Model, YieldScale};
use crate::pyfmt::g;

/// The curvature of the NLL in the nuisance parameters, without a signal.
#[derive(Debug, Clone)]
pub(super) struct Nuisances {
    metric: Arc<Metric>,
    /// `None` if some combination of the parameters is not constrained.
    factor: Option<EquilibratedCholesky>,
}

impl Nuisances {
    /// `None` if `model` has no free nuisance parameters, or no finite curvature at `point`.
    fn new(model: &Model, point: &[f64]) -> Option<Self> {
        let metric = Metric::from_model(model, point, &[(model.poi.clone(), 0.0)])?;
        let all: Vec<usize> = (0..metric.free().len()).collect();
        let factor = Equilibrated::new(metric.hessian(), &all).and_then(|m| m.cholesky(1e-8));
        Some(Self {
            metric: Arc::new(metric),
            factor,
        })
    }
}

/// The NLL near a point, in r and the nuisance parameters.
pub(super) struct Curvature {
    pub nll: f64,
    /// Its derivative with respect to r.
    pub slope: f64,
    /// The uncertainty of r that the curvature gives; `None` where the NLL does not depend on r.
    pub width: Option<f64>,
    pub metric: Option<Arc<Metric>>,
}

impl Curvature {
    /// The curvature of `model` at `point`: exact for r, and that of the `nuisances` without a signal for the others.
    pub fn new(model: &Model, point: &[f64], nuisances: Option<&Nuisances>) -> Self {
        let poi = model.primary_poi();
        let mut along_r = vec![0.0; point.len()];
        along_r[poi] = 1.0;
        let (nll, gradient, row) = model.eval_dual(point, &along_r);

        let information = match nuisances {
            Some(Nuisances {
                metric,
                factor: Some(factor),
            }) => row[poi] - factor.quadratic_form(&selected(&row, metric.free())),
            Some(_) => f64::NAN,
            None if (0..point.len()).any(|k| k != poi && !model.constant.contains(&k)) => f64::NAN,
            None => row[poi],
        };
        let has_curvature = nll.is_finite() && information.is_finite() && information > 1e-12;
        Self {
            nll,
            slope: gradient[poi],
            width: has_curvature.then(|| information.sqrt().recip()),
            metric: nuisances
                .and_then(|nuisances| nuisances.metric.with_parameter(poi, &row))
                .map(Arc::new),
        }
    }
}

/// A dataset that is what a hypothesis expects.
#[derive(Debug, Clone)]
pub(super) struct Asimov {
    data: DataOverlay,
    /// Whether it is exactly that: no yield was below 0 and no global observable at the end of its range.
    pub is_exact: bool,
}

impl Asimov {
    /// What `model` expects at `truth`, one of its nominal points: the global observables stay.
    pub fn nominal(model: &Model, truth: &[f64]) -> Self {
        let n_obs = model.bin_yields(truth, true);
        Self {
            is_exact: n_obs.iter().all(|n| n.is_finite() && *n >= 0.0),
            data: DataOverlay {
                n_obs,
                ..model.data_overlay()
            },
        }
    }

    /// What `model` expects at `truth`, a fit to its data, with the global observables moved there.
    pub fn fitted(model: &Model, truth: &[f64]) -> Self {
        let (n_obs, bb_gobs) = model.expected(truth);
        let gobs = observables_moved_to(model, truth);
        let moved =
            |k: usize| model.is_constraint_ignored(k) || (gobs[k] - truth[k]).abs() <= 1e-12;
        let mut constrained = model
            .constraints
            .iter()
            .map(|c| c.index)
            .chain(model.poisson.iter().copied());
        // (`expected` has 0 for a yield below 0)
        let is_exact = constrained.all(moved)
            && n_obs.iter().all(|n| n.is_finite())
            && (n_obs.iter().all(|n| *n > 0.0)
                || model.bin_yields(truth, true).iter().all(|n| *n >= 0.0));
        Self {
            data: DataOverlay {
                n_obs,
                gobs,
                bb_gobs,
            },
            is_exact,
        }
    }

    /// `model` with this dataset.
    pub fn applied_to(&self, model: &Model) -> Model {
        model.with_data_overlay(self.data.clone())
    }
}

/// The best fit without a signal to a dataset.
#[derive(Debug, Clone)]
pub(super) struct Background {
    pub point: Vec<f64>,
    pub nll: f64,
    pub nuisances: Option<Nuisances>,
}

impl Background {
    fn new(model: &Model, point: Vec<f64>, nll: f64) -> Self {
        Self {
            nuisances: Nuisances::new(model, &point),
            point,
            nll,
        }
    }

    fn metric(&self) -> Option<&Arc<Metric>> {
        self.nuisances.as_ref().map(|nuisances| &nuisances.metric)
    }
}

/// An Asimov dataset without a signal; the parameters that it was made with are its best fit.
#[derive(Debug, Clone)]
pub(super) struct AsimovBackground {
    pub asimov: Asimov,
    pub fit: Background,
}

impl AsimovBackground {
    fn new(model: &Model, asimov: Asimov, truth: Vec<f64>) -> Self {
        let model = asimov.applied_to(model);
        let nll = model.nll(&truth);
        Self {
            asimov,
            fit: Background::new(&model, truth, nll),
        }
    }
}

/// The background-only fits that the results of a grid need.
#[derive(Debug, Clone, Default)]
pub(super) struct Backgrounds {
    /// The fit to the observed data, and the Asimov dataset of its parameters.
    pub data: Option<(Background, AsimovBackground)>,
    /// The Asimov dataset with nominal nuisance parameters.
    pub prefit: Option<AsimovBackground>,
    /// Why the fit to the data may not be the best one.
    pub warning: Option<String>,
}

impl Backgrounds {
    /// Whether the results that `opts` asks for need the data, and the pre-fit Asimov dataset.
    fn needs(opts: &SignalGridOptions) -> (bool, bool) {
        let blind_limits = opts.blind || opts.limits_options.blind;
        let only_blind_limits = opts.compute_limits && blind_limits && !opts.compute_significance;
        let needs_prefit = opts.compute_significance || (opts.compute_limits && blind_limits);
        (!opts.blind && !only_blind_limits, needs_prefit)
    }

    /// Whether they have what `opts` needs.
    pub fn suffice_for(&self, opts: &SignalGridOptions) -> bool {
        let (needs_data, needs_prefit) = Self::needs(opts);
        (self.data.is_some() || !needs_data) && (self.prefit.is_some() || !needs_prefit)
    }

    pub fn new(model: &Model, opts: &SignalGridOptions) -> EngineResult<Self> {
        let (needs_data, needs_prefit) = Self::needs(opts);
        let mut backgrounds = Self::default();
        if needs_data {
            let without_signal = [(model.poi.clone(), 0.0)];
            let full = fit(model, &without_signal, None, &crate::quiet)?;
            let (point, nll, problem) = if full.nll.is_finite() {
                let problem = format!("{}; EDM = {}", full.message, g(full.edm, 4));
                (full.point, full.nll, (!full.converged).then_some(problem))
            } else {
                let minimum = minimize_typed(model, &without_signal, None, None)?;
                let problem = (!minimum.converged).then(|| "no minimum".to_string());
                (minimum.point, minimum.nll, problem)
            };
            if !nll.is_finite() {
                return Err(EngineError::non_finite(
                    "signal_grid",
                    format!(
                        "background-only fit at {} = 0 produced non-finite NLL",
                        model.poi
                    ),
                ));
            }
            backgrounds.warning = problem.map(|problem| {
                format!(
                    "background-only fit at {} = 0 did not converge ({problem})",
                    model.poi
                )
            });
            let asimov = Asimov::fitted(model, &point);
            backgrounds.data = Some((
                Background::new(model, point.clone(), nll),
                AsimovBackground::new(model, asimov, point),
            ));
        }
        if needs_prefit {
            let truth = model.nominal(0.0);
            let asimov = Asimov::nominal(model, &truth);
            backgrounds.prefit = Some(AsimovBackground::new(model, asimov, truth));
        }
        Ok(backgrounds)
    }
}

/// The nuisance parameters that move the yields in the same direction on both sides of their nominal values, by more
/// than a small part of the statistical uncertainties. The likelihood can have a minimum on either side.
fn one_sided_nuisances(model: &Model) -> Vec<usize> {
    let nominal = model.nominal(1.0);
    let expected = model.bin_yields(&nominal, true);
    let is_one_sided = |constraint: &&Constraint| {
        let yields_after = |step: f64| {
            let mut point = nominal.clone();
            point[constraint.index] += step;
            model.bin_yields(&point, true)
        };
        let down = yields_after(-constraint.sigma_down);
        let up = yields_after(constraint.sigma_up);
        let common_change = |b: usize| {
            (down[b] - expected[b]) * (up[b] - expected[b]) / expected[b].max(f64::MIN_POSITIVE)
        };
        let bins = (0..expected.len()).filter(|&b| !model.channel_mask[b]);
        !model.constant.contains(&constraint.index) && bins.map(common_change).sum::<f64>() > 0.01
    };
    let one_sided = model.constraints.iter().filter(is_one_sided);
    one_sided.map(|constraint| constraint.index).collect()
}

/// Pre-computed background-only ($r = 0$) fit, Asimov datasets, and factored nuisance Hessians
/// shared across every signal point in a grid scan.
#[derive(Debug, Clone)]
pub struct SharedBackgroundCache {
    /// The base model with the range of r from the options.
    pub(super) model: Model,
    pub(super) signal_cells: Vec<usize>,
    /// What there is of the model without a signal (nothing if that depends on the signal).
    pub(super) backgrounds: Backgrounds,
    is_invariant: bool,
    /// Whether formulas of r scale any yields, so that the likelihood can have several minima along r.
    pub(super) has_formulas_of_r: bool,
    /// See [`one_sided_nuisances`].
    pub(super) one_sided: Vec<usize>,
    milliseconds: f64,
}

impl SharedBackgroundCache {
    /// Build the shared background-only cache ONCE for `base_model` and `opts`.
    pub fn build(base_model: &Model, opts: &SignalGridOptions) -> EngineResult<Self> {
        let start = Instant::now();
        validate_options(base_model, opts)?;
        let mut model = base_model.clone();
        if model.lnn_groups().is_none() {
            model.rebuild_lnn_groups();
        }
        apply_poi_range(&mut model, opts)?;

        let signal_cells = signal_cell_indices(&model);
        let scale = YieldScale::Param(model.primary_poi());
        let is_invariant = signal_cells
            .iter()
            .all(|&cell| model.cell_yield_scale[cell] == scale);
        let poi = model.primary_poi();
        let has_formulas_of_r = model.formulas.iter().any(|f| f.args.contains(&poi))
            || model.yield_exprs.iter().any(|e| e.args.contains(&poi));
        let one_sided = one_sided_nuisances(&model);
        let backgrounds = if is_invariant {
            Backgrounds::new(&model, opts)?
        } else {
            Backgrounds::default()
        };
        Ok(Self {
            model,
            signal_cells,
            backgrounds,
            is_invariant,
            has_formulas_of_r,
            one_sided,
            milliseconds: start.elapsed().as_secs_f64() * 1e3,
        })
    }

    fn observed(&self) -> Option<&Background> {
        self.backgrounds.data.as_ref().map(|(data, _)| data)
    }

    fn postfit(&self) -> Option<&Background> {
        let data = self.backgrounds.data.as_ref();
        data.map(|(_, asimov)| &asimov.fit)
    }

    fn prefit(&self) -> Option<&Background> {
        self.backgrounds.prefit.as_ref().map(|asimov| &asimov.fit)
    }

    /// Number of observed background-only fits executed during cache construction.
    pub fn shared_bg_fits(&self) -> usize {
        usize::from(self.observed().is_some())
    }

    /// Wall-clock duration (ms) of shared background cache construction.
    pub fn shared_bg_fit_ms(&self) -> f64 {
        self.milliseconds
    }

    /// Whether all signal cells scale strictly as `YieldScale::Param(primary_poi)`, guaranteeing
    /// exact mathematical invariance of the $r = 0$ background-only model across all points.
    pub fn is_bg_invariant(&self) -> bool {
        self.is_invariant
    }

    /// Cached converged observed background-only parameter vector $\hat{\theta}_b$.
    pub fn theta_b_obs(&self) -> Option<&[f64]> {
        self.observed().map(|fit| fit.point.as_slice())
    }

    /// Cached observed background-only minimum $\mathrm{NLL}(0, \hat{\theta}_b)$.
    pub fn nll_b_obs(&self) -> Option<f64> {
        self.observed().map(|fit| fit.nll)
    }

    /// Optional diagnostic recorded if the shared background-only fit at $r = 0$ did not converge
    /// cleanly (`REV-50`).
    pub fn bg_obs_diagnostic(&self) -> Option<&str> {
        self.backgrounds.warning.as_deref()
    }

    /// Cached post-fit background-only Asimov minimum $\mathrm{NLL}_A(0, \hat{\theta}_b)$.
    pub fn nll_b_asimov_postfit(&self) -> Option<f64> {
        self.postfit().map(|fit| fit.nll)
    }

    /// Cached pre-fit background-only Asimov minimum $\mathrm{NLL}_{A,\text{pre}}(0, \theta_0)$.
    pub fn nll_b_asimov_prefit(&self) -> Option<f64> {
        self.prefit().map(|fit| fit.nll)
    }

    /// Cached observed background-only nuisance curvature [`Metric`].
    pub fn metric_b_obs(&self) -> Option<&Arc<Metric>> {
        self.observed()?.metric()
    }

    /// Cached post-fit background-only Asimov nuisance curvature [`Metric`].
    pub fn metric_b_asimov_postfit(&self) -> Option<&Arc<Metric>> {
        self.postfit()?.metric()
    }

    /// Cached pre-fit background-only Asimov nuisance curvature [`Metric`].
    pub fn metric_b_asimov_prefit(&self) -> Option<&Arc<Metric>> {
        self.prefit()?.metric()
    }

    /// Indices into `Model::cells` that carry signal processes.
    pub fn signal_cell_indices(&self) -> &[usize] {
        &self.signal_cells
    }
}
