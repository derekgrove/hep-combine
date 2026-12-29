//! The fits of a scan, with some parameters held, and the rows they become.

use super::chi2::chi2_pvalue;
use super::options::MultiDimOptions;
use super::result::{
    Contour2DLevel, GridShape, ImpactEntry, MultiDimPoint, SinglesInterval, TangentScanStats,
};
use super::DEEPER_MIN_TOL;
use crate::error::{EngineError, EngineResult};
use crate::fit::{hesse_typed, minimize_typed, FitResult, Metric, MinimizeResult};
use crate::model::Model;

/// What all the fits of a scan have in common.
pub(super) struct Scan<'a> {
    pub model: &'a Model,
    /// For a scan without refits (`--fastScan`): the model with its Barlow-Beeston bins frozen at the best fit.
    pub frozen: Option<&'a Model>,
    /// The scanned parameters.
    pub pois: &'a [usize],
    pub poi_names: &'a [String],
    /// Parameters held in every fit: the other parameters of interest, unless they float.
    pub held: &'a [(String, f64)],
    /// Degrees of freedom of the test statistic.
    pub ndof: usize,
    /// The curvature at the best fit.
    pub metric: Option<&'a Metric>,
    pub best: &'a FitResult,
    pub opts: &'a MultiDimOptions,
}

/// The minimum of the NLL with some parameters held.
#[derive(Debug, Clone)]
pub(super) struct Conditional {
    pub nll: f64,
    /// Whether the fit converged, to a finite NLL.
    pub converged: bool,
    /// All parameters of the model.
    pub point: Vec<f64>,
    /// Errors of the parameters of [`MultiDimOptions::track_errors`]; none in fits that only look for a crossing.
    pub errors: Vec<f64>,
}

impl From<MinimizeResult> for Conditional {
    fn from(fit: MinimizeResult) -> Self {
        Self {
            nll: fit.nll,
            converged: fit.converged && fit.nll.is_finite(),
            point: fit.point,
            errors: Vec::new(),
        }
    }
}

impl From<FitResult> for Conditional {
    fn from(fit: FitResult) -> Self {
        Self {
            nll: fit.nll,
            converged: fit.converged && fit.nll.is_finite(),
            point: fit.point,
            errors: Vec::new(),
        }
    }
}

impl Conditional {
    /// Whether this fit is better than `other` by more than `margin`. Between a fit that converged and one that did
    /// not, a difference below 1e-6 does not count.
    fn improves_on(&self, other: &Self, margin: f64) -> bool {
        if !self.nll.is_finite() || !other.nll.is_finite() {
            return self.nll.is_finite();
        }
        let margin = match (self.converged, other.converged) {
            (true, false) => -1e-6,
            (false, true) => 1e-6,
            _ => margin,
        };
        self.nll < other.nll - margin
    }

    /// Take the place of `other` if this fit is better. Whether it is so much better that its neighbours should be
    /// fitted again from here.
    pub fn replace(self, other: &mut Self) -> bool {
        let is_deeper = self.improves_on(other, 1e-6);
        if self.improves_on(other, 1e-12) {
            *other = self;
        }
        is_deeper
    }
}

/// What an algorithm found.
#[derive(Default)]
pub(super) struct Findings {
    pub rows: Vec<MultiDimPoint>,
    /// The deepest fit, if it is below the best one.
    pub deeper: Option<Conditional>,
    pub intervals: Vec<SinglesInterval>,
    pub contours: Vec<Contour2DLevel>,
    pub contour_nan_cells: usize,
    pub impact: Option<ImpactEntry>,
    pub grid: Option<GridShape>,
    pub tangent: Option<TangentScanStats>,
    pub warnings: Vec<String>,
}

impl Findings {
    pub fn note_deeper(&mut self, fit: Option<Conditional>) {
        let known = self.deeper.take();
        self.deeper = known
            .into_iter()
            .chain(fit)
            .min_by(|a, b| a.nll.total_cmp(&b.nll));
    }

    /// Add the row of a fit at a point of a scan.
    pub fn add(&mut self, scan: &Scan, poi_values: Vec<f64>, fit: Conditional) {
        let quantile = if fit.converged {
            scan.p_value(&fit)
        } else {
            0.0
        };
        self.rows.push(scan.row(poi_values, &fit, quantile));
        self.note_deeper(scan.is_deeper(&fit).then_some(fit));
    }
}

/// Set the parameters `held` in `point`.
pub(super) fn hold(model: &Model, point: &mut [f64], held: &[(String, f64)]) {
    for (name, value) in held {
        if let Some(k) = model.names.iter().position(|n| n == name) {
            point[k] = *value;
        }
    }
}

impl Scan<'_> {
    /// Whether a fit is so far below the best one that it is another, deeper minimum.
    pub fn is_deeper(&self, fit: &Conditional) -> bool {
        fit.converged && fit.nll < self.best.nll - DEEPER_MIN_TOL
    }

    /// The parameters of interest at `coordinates`, by name.
    pub fn at(&self, coordinates: &[f64]) -> Vec<(String, f64)> {
        self.poi_names
            .iter()
            .cloned()
            .zip(coordinates.iter().copied())
            .collect()
    }

    /// Everything held in a fit with `held`, which takes precedence over what is held in every fit.
    pub fn all_held(&self, held: &[(String, f64)]) -> Vec<(String, f64)> {
        let is_free = |(name, _): &&(String, f64)| !held.iter().any(|(other, _)| other == name);
        self.held
            .iter()
            .filter(is_free)
            .chain(held)
            .cloned()
            .collect()
    }

    /// Minimize with the parameters `held` held: from `start`, and if that fails from the best fit and from the
    /// initial values. Counts the evaluations of all attempts.
    pub fn minimize(&self, held: &[(String, f64)], start: &[f64]) -> EngineResult<MinimizeResult> {
        let held = self.all_held(held);
        let mut fit = minimize_typed(self.model, &held, Some(start), self.metric)?;
        for retry in [&self.best.point, &self.model.initial] {
            if fit.converged && fit.nll.is_finite() {
                break;
            }
            if retry == start {
                continue;
            }
            let mut other = minimize_typed(self.model, &held, Some(retry), self.metric)?;
            let evaluations = fit.evaluations + other.evaluations;
            if other.nll.is_finite() && (!fit.nll.is_finite() || other.nll < fit.nll) {
                std::mem::swap(&mut fit, &mut other);
            }
            fit.evaluations = evaluations;
        }
        Ok(fit)
    }

    /// The conditional fit with `held` held, without errors.
    pub fn minimum(&self, held: &[(String, f64)], start: &[f64]) -> EngineResult<Conditional> {
        let Some(frozen) = self.frozen else {
            return Ok(self.minimize(held, start)?.into());
        };
        let mut point = self.best.point.clone();
        hold(frozen, &mut point, self.held);
        hold(frozen, &mut point, held);
        let nll = frozen.nll(&point);
        Ok(Conditional {
            nll,
            converged: nll.is_finite(),
            point,
            errors: Vec::new(),
        })
    }

    /// The same fit with the tracked errors.
    pub fn with_errors(
        &self,
        mut fit: Conditional,
        held: &[(String, f64)],
    ) -> EngineResult<Conditional> {
        let tracked = &self.opts.track_errors;
        if tracked.is_empty() || self.frozen.is_some() {
            return Ok(fit);
        }
        if !fit.nll.is_finite() {
            fit.errors = vec![f64::NAN; tracked.len()];
            return Ok(fit);
        }
        let hesse = hesse_typed(self.model, &fit.point, &self.all_held(held))?;
        fit.converged &= hesse.positive_definite;
        fit.errors = errors_of(tracked, &hesse.names, &hesse.errors);
        Ok(fit)
    }

    /// The conditional fit with `held` held.
    pub fn fit(&self, held: &[(String, f64)], start: &[f64]) -> EngineResult<Conditional> {
        self.with_errors(self.minimum(held, start)?, held)
    }

    /// The conditional fit with the parameters of interest at `coordinates`.
    pub fn fit_at(&self, coordinates: &[f64], start: &[f64]) -> EngineResult<Conditional> {
        self.fit(&self.at(coordinates), start)
    }

    /// The values of the scanned parameters in a point of the model.
    pub fn poi_values(&self, point: &[f64]) -> Vec<f64> {
        self.pois.iter().map(|&k| point[k]).collect()
    }

    /// The probability of a rise of the NLL at least as large as that of `fit`.
    pub fn p_value(&self, fit: &Conditional) -> f64 {
        chi2_pvalue(2.0 * (fit.nll - self.best.nll), self.ndof)
    }

    /// The row of a fit.
    pub fn row(
        &self,
        poi_values: Vec<f64>,
        fit: &Conditional,
        quantile_expected: f64,
    ) -> MultiDimPoint {
        MultiDimPoint {
            poi_values,
            delta_nll: if fit.nll.is_finite() {
                fit.nll - self.best.nll
            } else {
                f64::NAN
            },
            nll: fit.nll,
            quantile_expected,
            converged: fit.converged,
            tracked_params: tracked_values(self.model, &fit.point, &self.opts.track_parameters),
            tracked_errors: with_names(&self.opts.track_errors, &fit.errors),
        }
    }

    /// The ranges of the scanned parameters, which `algorithm` needs to be finite.
    pub fn finite_ranges(&self, algorithm: &str) -> EngineResult<Vec<(f64, f64)>> {
        let range = |&k: &usize| {
            let (lo, hi) = self.model.bounds[k];
            if lo.is_finite() && hi.is_finite() && lo < hi {
                return Ok((lo, hi));
            }
            Err(invalid(format!(
                "MultiDimFit --algo {algorithm} requires finite bounds with lo < hi on POI '{}' (got [{lo}, {hi}])",
                self.model.names[k]
            )))
        };
        self.pois.iter().map(range).collect()
    }
}

/// The row of the best fit.
pub(super) fn best_row(
    model: &Model,
    best: &FitResult,
    poi_values: Vec<f64>,
    opts: &MultiDimOptions,
) -> MultiDimPoint {
    let errors = errors_of(&opts.track_errors, &best.names, &best.errors);
    MultiDimPoint {
        poi_values,
        delta_nll: 0.0,
        nll: best.nll,
        quantile_expected: -1.0,
        converged: best.converged,
        tracked_params: tracked_values(model, &best.point, &opts.track_parameters),
        tracked_errors: with_names(&opts.track_errors, &errors),
    }
}

/// An error about the arguments of the fit.
pub(super) fn invalid(message: impl Into<String>) -> EngineError {
    EngineError::invalid_argument("multi_dim_fit", message.into())
}

/// The errors of the `tracked` parameters: 0 for those a fit does not have.
fn errors_of(tracked: &[String], names: &[String], errors: &[f64]) -> Vec<f64> {
    let error = |name: &String| {
        let k = names.iter().position(|n| n == name);
        k.map_or(0.0, |k| errors[k])
    };
    tracked.iter().map(error).collect()
}

/// `values` with their names; 0 for missing ones.
fn with_names(names: &[String], values: &[f64]) -> Vec<(String, f64)> {
    let values = values.iter().copied().chain(std::iter::repeat(0.0));
    names.iter().cloned().zip(values).collect()
}

/// The values of the `tracked` parameters, which can be parameters of the model or Barlow-Beeston ones.
fn tracked_values(model: &Model, point: &[f64], tracked: &[String]) -> Vec<(String, f64)> {
    let is_bin = |name: &String| model.bb_index(name).is_some();
    let bins = if tracked.iter().any(is_bin) {
        model.expected(point).1
    } else {
        Vec::new()
    };
    let value = |name: &String| {
        let k = model.names.iter().position(|n| n == name);
        let value = k
            .map(|k| point[k])
            .or_else(|| model.bb_index(name).map(|bin| bins[bin]))?;
        Some((name.clone(), value))
    };
    tracked.iter().filter_map(value).collect()
}
