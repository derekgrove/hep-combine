//! The profile of the likelihood along one POI, remembered point by point.

use std::iter::once;
use std::sync::Arc;

use super::{ProfileFit, ProfileableLikelihood};
use crate::error::{EngineError, EngineResult};
use crate::fit::Metric;

/// Whether a fit at `x`, started from a neighbouring solution, should be repeated from the global best fit
/// (`PERF-03`). `cached` holds the profile so far as `(x, NLL)`.
///
/// It should when the fit
/// 1. failed or did not converge;
/// 2. went below the supposed global minimum;
/// 3. is lower than a neighbour nearer to the best fit, or higher than one farther away;
/// 4. lies above the straight line between its two neighbours, as a trapped local minimum does; or
/// 5. beyond the farthest point so far, rises much more than a parabola through that point would.
pub(crate) fn should_retry_from_best(
    x: f64,
    res_nll: Option<f64>,
    converged: bool,
    best_x: f64,
    best_nll: f64,
    cached: &[(f64, f64)],
) -> bool {
    let Some(nll) = res_nll.filter(|nll| nll.is_finite() && converged) else {
        return true;
    };
    if best_nll.is_finite() && nll < best_nll - 1e-6 {
        return true;
    }

    let mut left: Option<(f64, f64)> = None;
    let mut right: Option<(f64, f64)> = None;
    for (at, value) in once((best_x, best_nll)).chain(cached.iter().copied()) {
        if !at.is_finite() || !value.is_finite() {
            continue;
        }
        if at < x && left.is_none_or(|(nearest, _)| at > nearest) {
            left = Some((at, value));
        } else if at > x && right.is_none_or(|(nearest, _)| at < nearest) {
            right = Some((at, value));
        }
    }

    // The neighbour between the best fit and x, and the one beyond x.
    let (inner, outer) = if !best_x.is_finite() || x == best_x {
        (None, None)
    } else if x > best_x {
        (left.filter(|&(at, _)| at >= best_x), right)
    } else {
        (right.filter(|&(at, _)| at <= best_x), left)
    };
    if inner.is_some_and(|(_, value)| nll < value - 1e-5)
        || outer.is_some_and(|(_, value)| nll > value + 1e-5)
    {
        return true;
    }

    if let (Some((lx, lf)), Some((rx, rf))) = (left, right) {
        let chord = lf + (rf - lf) * ((x - lx) / (rx - lx));
        return nll > chord + 1e-4 * (1.0 + (rf - lf).abs());
    }
    inner.is_some_and(|(at, value)| {
        let rise = value - best_nll;
        let ratio = (x - best_x) / (at - best_x);
        at != best_x
            && rise > 1e-6
            && ratio > 1.0
            && nll - best_nll > 4.0 * rise * ratio * ratio + 0.5
    })
}

/// Whether `nll` is a valid minimum, deeper than `best` by more than `margin`.
pub(crate) fn improves(nll: f64, best: f64, margin: f64) -> bool {
    nll.is_finite() && (!best.is_finite() || nll < best - margin)
}

/// The profile NLL of any [`ProfileableLikelihood`] along one POI: the global best fit, and the fits with the POI fixed,
/// each done once. A fit starts from the solution of the nearest earlier point, and is repeated from the best fit
/// where the result looks like another minimum (`PERF-03`); the curvature at the best fit preconditions them all
/// (`PERF-02`).
#[derive(Debug, Clone)]
pub struct ProfileCache<'a, B: ProfileableLikelihood> {
    backend: &'a B,
    poi_name: String,
    poi_idx: usize,
    extra_fixed: Vec<(String, f64)>,
    best: ProfileFit,
    metric: Option<Arc<Metric>>,
    /// Points to start from, `(r, all parameters)`: first the best fit, then every fit with a finite NLL.
    solutions: Vec<(f64, Vec<f64>)>,
    /// The finite profile values so far, `(r, NLL)`.
    memo: Vec<(f64, f64)>,
    /// An estimate of the POI's uncertainty. Where there is one, the searches for limits start from where it
    /// suggests them.
    width: Option<f64>,
    /// How often the fits evaluated the likelihood.
    evaluations: usize,
}

impl<'a, B: ProfileableLikelihood> ProfileCache<'a, B> {
    /// The profile along `backend`'s primary POI.
    pub fn new(backend: &'a B) -> EngineResult<Self> {
        Self::new_with_hint(backend, backend.primary_poi_name(), Vec::new(), None)
    }

    /// The profile along `poi_name` with the parameters `extra_fixed` held. The global minimum is the deepest found
    /// from the initial values, from `poi_name` = 0 and from `hint_r`.
    pub fn new_with_hint(
        backend: &'a B,
        poi_name: &str,
        extra_fixed: Vec<(String, f64)>,
        hint_r: Option<f64>,
    ) -> EngineResult<Self> {
        backend.validate_likelihood_typed()?;
        let poi_idx = backend.param_index(poi_name).ok_or_else(|| {
            EngineError::invalid_argument("ProfileCache", format!("unknown POI '{poi_name}'"))
        })?;
        let (lo, hi) = backend.param_bounds()[poi_idx];
        let initial = backend.param_initial();
        let initial_at = |r: f64| backend.with_param_value_typed(initial, poi_name, r);
        let zero = 0.0_f64.clamp(lo, hi);

        // The first fit starts from the kernel's own suggestion where that is better than the initial values, which
        // are then among the other starts.
        let nominal = backend.nominal_start_at(poi_name, zero).filter(|nominal| {
            let nll = backend.nll(nominal);
            improves(nll, backend.nll(initial), 0.0)
        });
        let mut other_starts = Vec::with_capacity(3);
        if nominal.is_some() {
            other_starts.push(None);
        }
        other_starts.push(Some(initial_at(zero)?));
        if let Some(hint) = hint_r.map(|r| r.clamp(lo, hi)).filter(|&hint| hint != zero) {
            other_starts.push(Some(initial_at(hint)?));
        }

        let mut best = backend.fit_free_typed(&extra_fixed, nominal.as_deref())?;
        let mut metric = backend.build_metric(&best, &extra_fixed);
        for start in &other_starts {
            let found =
                backend.fit_free_fast_typed(&extra_fixed, start.as_deref(), metric.as_deref())?;
            if !improves(found.nll, best.nll, 1e-7) {
                continue;
            }
            // The deeper minimum needs a complete fit, for the errors of `best`.
            let complete = backend.fit_free_typed(&extra_fixed, Some(&found.point))?;
            if improves(complete.nll, best.nll, 0.0) {
                best = complete;
                metric = backend.build_metric(&best, &extra_fixed);
            }
        }

        Ok(Self {
            backend,
            poi_name: poi_name.to_string(),
            poi_idx,
            extra_fixed,
            solutions: vec![(best.point[poi_idx], best.point.clone())],
            evaluations: best.evaluations,
            best,
            metric,
            memo: Vec::new(),
            width: None,
        })
    }

    /// The profile along `backend`'s primary POI around the global minimum `best`, found elsewhere, with the curvature
    /// of the likelihood in all parameters and the uncertainty of the POI that it gives.
    pub(crate) fn from_minimum(
        backend: &'a B,
        best: ProfileFit,
        metric: Option<Arc<Metric>>,
        width: Option<f64>,
    ) -> Self {
        let poi_idx = backend.primary_poi_index();
        let best_r = best.point[poi_idx];
        Self {
            backend,
            poi_name: backend.primary_poi_name().to_string(),
            poi_idx,
            extra_fixed: Vec::new(),
            solutions: vec![(best_r, best.point.clone())],
            memo: vec![(best_r, best.nll)],
            evaluations: best.evaluations,
            best,
            metric,
            width,
        }
    }

    /// Add a fit with the POI fixed at `r` that was done elsewhere, unless there is one.
    pub(crate) fn remember(&mut self, r: f64, nll: f64, point: &[f64]) {
        if nll.is_finite() && !self.memo.iter().any(|&(x, _)| x == r) {
            self.solutions.push((r, point.to_vec()));
            self.memo.push((r, nll));
        }
    }

    /// The underlying likelihood backend.
    pub fn backend(&self) -> &'a B {
        self.backend
    }

    /// Name of the profiled POI.
    pub fn poi_name(&self) -> &str {
        &self.poi_name
    }

    /// Parameter index of the profiled POI.
    pub fn poi_index(&self) -> usize {
        self.poi_idx
    }

    /// Unconstrained best-fit outcome.
    pub fn best_fit(&self) -> &ProfileFit {
        &self.best
    }

    /// Best-fit POI coordinate $\hat{r}$.
    pub fn best_r(&self) -> f64 {
        self.best.point[self.poi_idx]
    }

    /// Global minimum objective value $\mathrm{NLL}(\hat{r}, \hat{\theta})$.
    pub fn min_nll(&self) -> f64 {
        self.best.nll
    }

    /// Number of memoized finite fixed-POI evaluations currently stored in the cache.
    pub fn cached_len(&self) -> usize {
        self.memo.len()
    }

    /// The curvature that the fits of the profile are preconditioned with.
    pub(crate) fn metric(&self) -> Option<&Metric> {
        self.metric.as_deref()
    }

    /// The estimate of the POI's uncertainty that searches for limits may start from.
    pub(crate) fn width(&self) -> Option<f64> {
        self.width
    }

    pub(crate) fn set_width(&mut self, width: f64) {
        self.width = Some(width);
    }

    /// The uncertainty of the POI, NaN where it is not known.
    pub(super) fn uncertainty(&self) -> f64 {
        self.width
            .or_else(|| self.best.hesse_error(&self.poi_name))
            .unwrap_or(f64::NAN)
    }

    /// How often the fits so far evaluated the likelihood.
    pub(crate) fn evaluations(&self) -> usize {
        self.evaluations
    }

    /// The position in `solutions` of the nearest to `r` (the first one of equally near ones).
    fn nearest(&self, r: f64) -> usize {
        let mut nearest = 0;
        for (i, &(x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[nearest].0 - r).abs() {
                nearest = i;
            }
        }
        nearest
    }

    /// The parameters of the fit so far whose POI is the nearest to `r`.
    pub(crate) fn solution_near(&self, r: f64) -> &[f64] {
        &self.solutions[self.nearest(r)].1
    }

    /// The fit with the POI fixed at `r`, started from the solution number `from`.
    fn fit_at(&mut self, r: f64, from: usize) -> Option<ProfileFit> {
        let fitted = self.backend.fit_fixed_poi_with_metric_typed(
            &self.poi_name,
            r,
            &self.extra_fixed,
            Some(&self.solutions[from].1),
            self.metric.as_deref(),
        );
        let fitted = fitted.ok()?;
        self.evaluations += fitted.evaluations;
        Some(fitted)
    }

    /// The NLL with the POI fixed at `r` and everything else profiled; NaN where that fit fails or has no finite NLL.
    pub fn nll(&mut self, r: f64) -> f64 {
        if !r.is_finite() {
            return f64::NAN;
        }
        if let Some(&(_, known)) = self.memo.iter().find(|&&(x, _)| x == r) {
            return known;
        }

        // (the first solution is the best fit)
        let nearest = self.nearest(r);
        let mut fitted = self.fit_at(r, nearest);
        if nearest != 0
            && should_retry_from_best(
                r,
                fitted.as_ref().map(|fit| fit.nll),
                fitted.as_ref().is_some_and(|fit| fit.result.converged),
                self.best_r(),
                self.min_nll(),
                &self.memo,
            )
        {
            let nll = fitted.as_ref().map_or(f64::NAN, |fit| fit.nll);
            let again = self.fit_at(r, 0);
            fitted = again
                .filter(|again| improves(again.nll, nll, 0.0))
                .or(fitted);
        }

        let Some(fitted) = fitted.filter(|fit| fit.nll.is_finite()) else {
            return f64::NAN;
        };
        match self.solutions.iter_mut().find(|(x, _)| *x == r) {
            Some((_, point)) => *point = fitted.point,
            None => self.solutions.push((r, fitted.point)),
        }
        self.memo.push((r, fitted.nll));
        fitted.nll
    }

    /// Two-sided profile test statistic $q(r) = \max(0,\, 2(\mathrm{NLL}(r) - \mathrm{NLL}(\hat{r})))$,
    /// returning `NaN` whenever either profiled NLL is non-finite (`INF-07`, `ARCH-05`).
    pub fn q(&mut self, r: f64) -> f64 {
        let nll = self.nll(r);
        if !nll.is_finite() || !self.min_nll().is_finite() {
            return f64::NAN;
        }
        (2.0 * (nll - self.min_nll())).max(0.0)
    }

    /// One-sided upper-limit profile test statistic ($q_\mu(r)$ / $\tilde{q}_\mu(r)$): `0.0`
    /// whenever $r < \hat{r}$ (`AsymptoticLimits.cc:300`), and [`Self::q`] for $r \ge \hat{r}$.
    pub fn q_tilde(&mut self, r: f64) -> f64 {
        if !r.is_finite() || !self.best_r().is_finite() {
            return f64::NAN;
        }
        if r < self.best_r() {
            0.0
        } else {
            self.q(r)
        }
    }
}
