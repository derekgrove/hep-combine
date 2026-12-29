//! Maximum-likelihood fit of a `Model`: minimise the NLL over the free parameters, then the Hessian for errors.
//!
//! Steps, each reported:
//!   1. L-BFGS-B with the analytic gradient, from the initial values;
//!   2. Newton steps with the Hessian (finite differences of the analytic gradient) until the estimated distance
//!      to the minimum (EDM = g^T H^-1 g / 2) is below the tolerance;
//!   3. errors from the inverse Hessian; the Hessian's eigenvalues are kept, since a near-zero eigenvalue is a
//!      direction the data cannot constrain, and its eigenvector says which parameters make it up.
//!
//! Bounds: a parameter on its bound whose gradient points outwards is held there during the Newton steps (as in
//! L-BFGS-B's active set), and the Hessian is taken with one-sided differences next to a bound (the likelihood may
//! not exist beyond it, e.g. a negative signal strength). Such a parameter is named in the message and in
//! `at_bound`; its error is the Hessian's, as Hesse gives it. (Minuit, whose parameters with a range go through a
//! sine, gives a parameter at a limit no variance and no correlation: `diagnostics::full_covariance` is that
//! covariance, from which the yields' uncertainties are taken.)

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::lbfgs;
use crate::model::{KinkSite, Model, NllScratch};
use crate::pyfmt::g;

/// Method used to compute the reported Hessian and covariance matrix in [`FitResult`] (`PROP-03`).
///
/// Reported covariances always use straddling finite differences ([`HessianMethod::FdStraddle`])
/// so uncertainties stay well-behaved across non-smooth likelihood kinks (e.g. bifurcated Gaussian
/// `param` constraints); exact forward-over-reverse Hessians ([`HessianMethod::Exact`]) are
/// one-sided at kinks and are only used internally for Newton search directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[non_exhaustive]
pub enum HessianMethod {
    /// Straddling finite differences of the analytic gradient (`hessian_fg`).
    #[default]
    FdStraddle,
    /// Exact forward-over-reverse analytic Hessian (`krylov::exact_hessian`).
    Exact,
}

/// Where a fit ended.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct FitResult {
    /// The free parameters' names.
    pub names: Vec<String>,
    /// Best-fit value of each free parameter.
    pub values: Vec<f64>,
    /// Its error: the square root of the covariance's diagonal.
    pub errors: Vec<f64>,
    /// The inverse Hessian (NaN if the Hessian is singular).
    pub covariance: DMatrix<f64>,
    /// The NLL at the minimum (without the constant n log n terms).
    pub nll: f64,
    /// Estimated distance to the minimum, g^T H^-1 g / 2.
    pub edm: f64,
    /// EDM below the tolerance and a positive-definite Hessian.
    pub converged: bool,
    /// `converged`, or why not.
    pub message: String,
    /// Wall time of the fit.
    pub seconds: f64,
    /// The Hessian's eigenvalues, ascending.
    pub eigenvalues: Vec<f64>,
    /// Its eigenvectors, as columns, in the order of `eigenvalues`.
    pub eigenvectors: DMatrix<f64>,
    /// Conditions at the minimum that make the errors unreliable (`Model::warnings` + kink warnings).
    pub warnings: Vec<String>,
    /// Every parameter of the model at the result, fixed ones included (in the order of `Model::names`).
    pub point: Vec<f64>,
    /// The free parameters that ended on a bound, held there by their gradient.
    pub at_bound: Vec<String>,
    /// Method used to compute `covariance` and `errors` (always [`HessianMethod::FdStraddle`]
    /// for reported binned covariances).
    pub hessian_method: HessianMethod,
    /// Non-smooth likelihood kink sites detected within `1e-5` of `point` (`PROP-03`).
    pub kink_sites: Vec<KinkSite>,
}

impl FitResult {
    /// Internal test helper constructing an empty `FitResult` placeholder without struct-literal
    /// syntax (since `FitResult` is `#[non_exhaustive]`).
    #[doc(hidden)]
    pub fn empty() -> Self {
        Self {
            names: Vec::new(),
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            nll: 0.0,
            edm: 0.0,
            converged: false,
            message: String::new(),
            seconds: 0.0,
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: Vec::new(),
            point: Vec::new(),
            at_bound: Vec::new(),
            hessian_method: HessianMethod::FdStraddle,
            kink_sites: Vec::new(),
        }
    }

    /// One line per parameter: name, value and error; with `top`, only the `top` largest values by size.
    pub fn table(&self, top: Option<usize>) -> String {
        let mut order: Vec<usize> = (0..self.names.len()).collect();
        if top.is_some() {
            order.sort_by(|&a, &b| self.values[b].abs().total_cmp(&self.values[a].abs()));
        }
        let rows: Vec<String> = order
            .iter()
            .map(|&i| {
                format!(
                    "{:40} {:+10.4} ± {:.4}",
                    self.names[i], self.values[i], self.errors[i]
                )
            })
            .collect();
        rows[..top.unwrap_or(rows.len()).min(rows.len())].join("\n")
    }

    /// The `n` least-constrained directions: eigenvalue, and the `show` parameters with the largest weights. Each
    /// eigenvector's sign is chosen so its largest weight is positive.
    pub fn weakest_directions(&self, n: usize, show: usize) -> String {
        let mut out = Vec::new();
        for j in 0..n.min(self.eigenvalues.len()) {
            let v: Vec<f64> = self.eigenvectors.column(j).iter().copied().collect();
            let mut order: Vec<usize> = (0..v.len()).collect();
            order.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
            let sign = if v[order[0]] < 0.0 { -1.0 } else { 1.0 };
            let parts: Vec<String> = order
                .iter()
                .take(show)
                .map(|&i| format!("{:+.2} {}", sign * v[i], self.names[i]))
                .collect();
            out.push(format!(
                "eigenvalue {}: {}",
                g(self.eigenvalues[j], 3),
                parts.join(", ")
            ));
        }
        out.join("\n")
    }

    /// Inspect convergence, finiteness, and Hessian positive-definiteness of this fit outcome,
    /// returning a typed [`EngineError`] (`NonFinite`, `SingularHessian`, or `NonConvergence`)
    /// without matching error-message substrings (`ARCH-04`).
    pub fn check_status(&self) -> EngineResult<()> {
        if !self.nll.is_finite() || self.values.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::non_finite("fit", self.message.clone()));
        }
        if !self.converged {
            let hessian_bad = !self.names.is_empty()
                && (self.covariance.iter().any(|v| !v.is_finite())
                    || self.errors.iter().any(|e| !e.is_finite()));
            if hessian_bad {
                return Err(EngineError::singular_hessian("fit", self.message.clone()));
            }
            return Err(EngineError::non_convergence("fit", self.message.clone()));
        }
        Ok(())
    }
}

/// A distinct minimum found by `find_minima`: the best fit that reached it, and how many starts did.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Minimum {
    /// The fit, among those that reached this minimum, that came first.
    pub result: FitResult,
    /// How many starting points reached it.
    pub starts: usize,
}

/// Outcome of a covariance-free NLL minimization ([`minimize`]).
#[derive(Debug, Clone)]
pub struct MinimizeResult {
    /// Every parameter of the model at the minimum, fixed ones included (`Model::names` order).
    pub point: Vec<f64>,
    /// The NLL at `point`.
    pub nll: f64,
    /// Number of objective/gradient evaluations performed by the minimizer.
    pub evaluations: usize,
    /// Whether the minimizer converged cleanly to a finite stationary or boundary-optimal point.
    pub converged: bool,
    /// Model parameter indices (`Model::names`) held at an active box bound by their gradient.
    pub at_bound: Vec<usize>,
    /// Conditions at the minimum that make Hessian-based errors unreliable (`Model::warnings`).
    pub warnings: Vec<String>,
}

impl MinimizeResult {
    /// Convert this covariance-free minimum into a lightweight [`FitResult`] without computing
    /// a finite-difference Hessian, eigendecomposition, or covariance matrix.
    pub fn to_fit_result(&self, model: &Model, fixed: &[(String, f64)]) -> FitResult {
        let free: Vec<usize> = match resolve_fixed_and_bb(model, fixed) {
            Ok(resolved) => resolved.free,
            Err(_) => Vec::new(),
        };
        let n = free.len();
        let names: Vec<String> = free.iter().map(|&i| model.names[i].clone()).collect();
        let values: Vec<f64> = free
            .iter()
            .map(|&i| self.point.get(i).copied().unwrap_or(f64::NAN))
            .collect();
        let at_bound: Vec<String> = self
            .at_bound
            .iter()
            .filter_map(|&idx| model.names.get(idx).cloned())
            .collect();
        let mut message = if self.converged {
            "converged".to_string()
        } else if !self.nll.is_finite() {
            "NLL is not finite".to_string()
        } else {
            "did not converge".to_string()
        };
        if !at_bound.is_empty() {
            message += &format!(" ({} at a bound)", at_bound.join(", "));
        }
        FitResult {
            names,
            values,
            errors: vec![f64::NAN; n],
            covariance: DMatrix::zeros(0, 0),
            nll: self.nll,
            edm: if self.converged { 0.0 } else { f64::INFINITY },
            converged: self.converged,
            message,
            seconds: 0.0,
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: self.warnings.clone(),
            point: self.point.clone(),
            at_bound,
            hessian_method: HessianMethod::FdStraddle,
            kink_sites: Vec::new(),
        }
    }

    /// Inspect finiteness and convergence of this minimization outcome, returning a typed
    /// [`EngineError`] (`NonFinite` or `NonConvergence`) directly (`ARCH-04`).
    pub fn check_status(&self) -> EngineResult<()> {
        if !self.nll.is_finite() || self.point.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::non_finite("minimize", "NLL is not finite"));
        }
        if !self.converged {
            return Err(EngineError::non_convergence("minimize", "did not converge"));
        }
        Ok(())
    }
}

/// Second-order curvature and covariance diagnostics produced by [`hesse`].
#[derive(Debug, Clone)]
pub struct Covariance {
    /// Free parameter names (excluding fixed and constant parameters).
    pub names: Vec<String>,
    /// Symmetric Hessian matrix on the free parameters.
    pub hessian: DMatrix<f64>,
    /// Inverse Hessian on the non-bound-held free block (zeros on bound-held rows/cols; NaN if not SPD).
    pub covariance: DMatrix<f64>,
    /// Parameter uncertainties `sqrt(diag(covariance))` (`NaN` if not SPD).
    pub errors: Vec<f64>,
    /// Ascending eigenvalues of `hessian`.
    pub eigenvalues: Vec<f64>,
    /// Corresponding eigenvectors as columns.
    pub eigenvectors: DMatrix<f64>,
    /// Whether the non-bound-held free Hessian block is strictly positive definite (`EXT-16`/`EXT-26`).
    pub positive_definite: bool,
    /// Free parameters held at an active box bound by their gradient.
    pub at_bound: Vec<String>,
}

impl Covariance {
    /// Verify finiteness and strict positive-definiteness of the free-block Hessian, returning
    /// [`EngineError::NonFinite`] or [`EngineError::SingularHessian`] on failure (`ARCH-04`).
    pub fn check_spd(&self) -> EngineResult<()> {
        if !self.hessian.iter().all(|v| v.is_finite()) {
            return Err(EngineError::non_finite(
                "hesse",
                "Hessian contains non-finite entries",
            ));
        }
        if !self.positive_definite {
            return Err(EngineError::singular_hessian(
                "hesse",
                "Hessian not positive definite",
            ));
        }
        Ok(())
    }
}

/// Cached second-order curvature metric (exact Hessian on the free parameters at a reference point,
/// usually the global ML best fit) for Hessian-preconditioned active-set L-BFGS-B and first-order
/// profile tangent warm-starting across conditional fits (`PERF-02`).
#[derive(Debug, Clone)]
pub struct Metric {
    point: Vec<f64>,
    free: Vec<usize>,
    index_map: Vec<Option<usize>>,
    hessian: DMatrix<f64>,
}

impl Metric {
    /// Build a curvature [`Metric`] for the free parameters of `model` (excluding `fixed` and
    /// `model.constant`) at `point`, computing exact columns in parallel via [`crate::krylov::nll_grad_hvp`].
    ///
    /// Falls back gracefully to finite-difference [`hessian_fg`] if any exact HVP entry is
    /// non-finite, and returns `None` if there are no free parameters or the Hessian is non-finite.
    pub fn from_model(model: &Model, point: &[f64], fixed: &[(String, f64)]) -> Option<Self> {
        use rayon::prelude::*;

        if point.len() != model.names.len() {
            return None;
        }
        let ResolvedFixed {
            overridden,
            held: _held,
            free,
        } = resolve_fixed_and_bb(model, fixed).ok()?;
        if free.is_empty() {
            return None;
        }
        let active_model = overridden.as_ref().unwrap_or(model);
        let n_params = active_model.names.len();
        let n = free.len();

        // Exact analytic Hessian via N parallel forward-over-reverse HVPs reusing per-thread
        // `DualScratch` buffers (`PROP-07`, zero FD step noise, bit-reproducible across threads).
        let hvp_cols: Vec<Option<Vec<f64>>> = (0..n)
            .into_par_iter()
            .map_init(
                || (active_model.new_dual_scratch(), vec![0.0; n_params]),
                |(scratch, e), j| {
                    let k_j = free[j];
                    e[k_j] = 1.0;
                    let (v, _g, hv) = active_model.eval_dual_with_scratch(point, e, scratch);
                    e[k_j] = 0.0;
                    if !v.is_finite() {
                        return None;
                    }
                    let col: Vec<f64> = free.iter().map(|&i| hv[i]).collect();
                    if col.iter().all(|c| c.is_finite()) {
                        Some(col)
                    } else {
                        None
                    }
                },
            )
            .collect();

        let h = if hvp_cols.iter().all(Option::is_some) {
            let mut raw = DMatrix::zeros(n, n);
            for (j, col_opt) in hvp_cols.iter().enumerate() {
                if let Some(col) = col_opt {
                    for i in 0..n {
                        raw[(i, j)] = col[i];
                    }
                }
            }
            (&raw + raw.transpose()) * 0.5
        } else {
            // Graceful fallback to finite-difference Hessian when exact HVP hits a non-finite branch.
            let bounds: Vec<(f64, f64)> = free.iter().map(|&i| active_model.bounds[i]).collect();
            let x_free: Vec<f64> = free.iter().map(|&i| point[i]).collect();
            hessian_model(active_model, point, &free, &x_free, 1e-5, Some(&bounds))
        };

        if !h.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut index_map = vec![None; n_params];
        for (pos, &idx) in free.iter().enumerate() {
            index_map[idx] = Some(pos);
        }
        Some(Self {
            point: point.to_vec(),
            free,
            index_map,
            hessian: h,
        })
    }

    /// Reference parameter vector (in `Model::names` order) where this metric was evaluated.
    pub fn point(&self) -> &[f64] {
        &self.point
    }

    /// Model parameter indices covered by this metric's Hessian.
    pub fn free(&self) -> &[usize] {
        &self.free
    }

    /// Symmetrized Hessian matrix on [`Self::free`].
    pub fn hessian(&self) -> &DMatrix<f64> {
        &self.hessian
    }

    /// Extract the principal submatrix for `target_free` (model parameter indices), returning `None`
    /// if any requested parameter is absent from this metric or if any entry is non-finite.
    pub fn sub_hessian(&self, target_free: &[usize]) -> Option<DMatrix<f64>> {
        let m = target_free.len();
        let mut mapped = Vec::with_capacity(m);
        for &idx in target_free {
            let pos = self.index_map.get(idx).copied().flatten()?;
            mapped.push(pos);
        }
        let sub = DMatrix::from_fn(m, m, |r, c| self.hessian[(mapped[r], mapped[c])]);
        if sub.iter().all(|v| v.is_finite()) {
            Some(sub)
        } else {
            None
        }
    }

    /// First-order profile tangent warm-start predictor:
    /// $$\theta_F \approx \theta_{F,\mathrm{base}} - H_{FF}^{-1} \sum_{(k, v_k)} H_{Fk}\,(v_k - \theta_{k,\mathrm{base}}),$$
    /// clamped to `bounds`, returning the full predicted model parameter vector (length `base_point.len()`).
    ///
    /// Accepts `bounds` indexed either by `target_free` (`bounds.len() == target_free.len()`) or by
    /// full model index (`bounds.len() == base_point.len()`). Returns `None` if `H_{FF}` is not
    /// strictly positive definite or any index is absent from the metric.
    pub fn predict_warm_start(
        &self,
        base_point: &[f64],
        fixed_updates: &[(usize, f64)],
        target_free: &[usize],
        bounds: &[(f64, f64)],
    ) -> Option<Vec<f64>> {
        let n_params = self.index_map.len();
        let m = target_free.len();
        if base_point.len() != n_params || m == 0 || fixed_updates.is_empty() {
            return None;
        }
        let bounds_by_full = if bounds.len() == m {
            false
        } else if bounds.len() == n_params {
            true
        } else {
            return None;
        };

        let mut free_pos = Vec::with_capacity(m);
        for &idx in target_free {
            free_pos.push(self.index_map.get(idx).copied().flatten()?);
        }

        let mut rhs: DVector<f64> = DVector::zeros(m);
        let mut any_delta = false;
        for &(k, new_val) in fixed_updates {
            if k >= n_params || !new_val.is_finite() {
                return None;
            }
            let dk = new_val - base_point[k];
            if !dk.is_finite() {
                return None;
            }
            if dk == 0.0 {
                continue;
            }
            let ik = self.index_map.get(k).copied().flatten()?;
            any_delta = true;
            for r in 0..m {
                rhs[r] += self.hessian[(free_pos[r], ik)] * dk;
            }
        }
        if !any_delta || !rhs.iter().all(|v| v.is_finite()) {
            return None;
        }

        let h_ff = DMatrix::from_fn(m, m, |r, c| self.hessian[(free_pos[r], free_pos[c])]);
        let (d, eq) = equilibrate_spd(&h_ff)?;
        let chol = eq.cholesky()?;
        let l = chol.l();
        for i in 0..m {
            let piv = l[(i, i)];
            if !piv.is_finite() || piv <= 1e-8 {
                return None;
            }
        }
        let rhs_eq = DVector::from_fn(m, |i, _| d[i] * rhs[i]);
        let sol_eq = chol.solve(&rhs_eq);

        let mut pred = base_point.to_vec();
        for &(k, new_val) in fixed_updates {
            pred[k] = new_val;
        }
        for (r, &idx) in target_free.iter().enumerate() {
            let delta = d[r] * sol_eq[r];
            if !delta.is_finite() {
                return None;
            }
            let (lo, hi) = if bounds_by_full {
                bounds[idx]
            } else {
                bounds[r]
            };
            let val = (base_point[idx] - delta).clamp(lo, hi);
            if !val.is_finite() {
                return None;
            }
            pred[idx] = val;
        }
        Some(pred)
    }
}

/// A small seeded random number generator (SplitMix64), enough to draw starting points.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// A generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Normal with mean `mean` and width `sigma` (Box-Muller).
    pub fn normal(&mut self, mean: f64, sigma: f64) -> f64 {
        let u1 = 1.0 - self.uniform(); // in (0, 1]
        let u2 = self.uniform();
        mean + sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Gamma with shape `shape` > 0 and scale 1: mean and variance `shape` (Marsaglia and Tsang's method).
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            // a gamma of shape a is one of shape a + 1 times U^(1/a)
            let u = 1.0 - self.uniform();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal(0.0, 1.0);
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = 1.0 - self.uniform(); // in (0, 1]
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }

    /// Exact Poisson draw with mean `lambda >= 0` (Knuth for `lambda < 30`, Hormann PTRS for `lambda >= 30`).
    pub fn poisson(&mut self, lambda: f64) -> f64 {
        if lambda <= 0.0 || lambda.is_nan() {
            return 0.0;
        }
        if lambda < 30.0 {
            let l = (-lambda).exp();
            let mut k = 0.0;
            let mut p = 1.0;
            loop {
                k += 1.0;
                p *= 1.0 - self.uniform();
                if p <= l {
                    return k - 1.0;
                }
            }
        }
        // Hormann (1993) PTRS transformed rejection algorithm, exact for all lambda >= 10
        let b = 0.931 + 2.53 * lambda.sqrt();
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let v_r = 0.9277 - 3.6224 / (b - 2.0);
        let ln_lambda = lambda.ln();
        loop {
            let u = self.uniform() - 0.5;
            let v = 1.0 - self.uniform(); // in (0, 1] so v == 0.0 cannot happen
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if k < 0.0 {
                continue;
            }
            if us >= 0.07 && v <= v_r {
                return k;
            }
            if us < 0.013 && v > us {
                continue;
            }
            let rhs = k * ln_lambda - lambda - statrs::function::gamma::ln_gamma(k + 1.0);
            if (v * inv_alpha / (a / (us * us) + b)).ln() <= rhs {
                return k;
            }
        }
    }
}

/// The starting points `find_minima` uses: the model's initial values, then `starts` points with every
/// non-constant lnN/shape nuisance drawn from N(0, spread) and every non-constant POI perturbed across
/// its allowed range (including sign-flipped starts on signed/multimodal physics models such as `cVcF`,
/// HH `interferenceModel`, or quadratic SMEFT likelihoods).
pub fn random_starts(model: &Model, starts: usize, seed: u64, spread: f64) -> Vec<Vec<f64>> {
    let mut rng = Rng::new(seed);
    let spread = spread.abs().max(1e-6);
    let cap = 10.0 * spread.max(1.0);
    (0..=starts)
        .map(|s| {
            let mut start = model.initial.clone();
            if s > 0 {
                for (k, v) in start.iter_mut().enumerate().take(model.n_lnn) {
                    if model.constant.contains(&k) {
                        continue;
                    }
                    let (lo, hi) = model.bounds[k];
                    *v = rng.normal(0.0, spread).clamp(lo, hi);
                }
                for &p in &model.pois {
                    if model.constant.contains(&p) {
                        continue;
                    }
                    let (lo, hi) = model.bounds[p];
                    let init = model.initial[p];
                    let val = if lo.is_finite() && hi.is_finite() && hi > lo {
                        let span_lo = lo.max(init.min(0.0) - cap);
                        let span_hi = hi.min(init.max(0.0) + cap);
                        if s % 2 == 1 {
                            span_lo + rng.uniform() * (span_hi - span_lo)
                        } else {
                            let center = if s % 4 == 2 && lo < 0.0 && hi > 0.0 && init.abs() > 1e-6
                            {
                                -init
                            } else {
                                init
                            };
                            center + rng.normal(0.0, spread)
                        }
                    } else if lo < 0.0 && hi > 0.0 {
                        let scale = init.abs().max(1.0) * spread;
                        if s % 2 == 1 {
                            rng.normal(0.0, scale)
                        } else {
                            let center = if s % 4 == 2 && init.abs() > 1e-6 {
                                -init
                            } else {
                                init
                            };
                            center + rng.normal(0.0, spread)
                        }
                    } else {
                        init + rng.normal(0.0, spread)
                    };
                    start[p] = val.clamp(lo, hi);
                }
            }
            start
        })
        .collect()
}

/// Whether two fitted minima represent the same local minimum (matching NLL and parameter vector).
fn same_minimum(a: &FitResult, b: &FitResult) -> bool {
    if (a.nll - b.nll).abs() >= 1e-3 || a.values.len() != b.values.len() {
        return false;
    }
    a.values.iter().zip(&b.values).all(|(&x, &y)| {
        let scale = 1.0 + x.abs().max(y.abs());
        (x - y).abs() < 1e-2 * scale
    })
}

/// Fit from the initial point and from `starts` random points (nuisances drawn from N(0, spread) and
/// free POIs perturbed across their allowed range); return the distinct minima found, best first, each
/// with how many starts reached it. More than one means the likelihood is multimodal and a single fit
/// may stop in the wrong one.
pub fn find_minima(
    model: &Model,
    fixed: &[(String, f64)],
    starts: usize,
    seed: u64,
    spread: f64,
    log: &dyn Fn(&str),
) -> EngineResult<Vec<Minimum>> {
    find_minima_from(
        model,
        fixed,
        &random_starts(model, starts, seed, spread),
        log,
    )
}

/// `find_minima` from given starting points (full parameter vectors).
pub fn find_minima_from(
    model: &Model,
    fixed: &[(String, f64)],
    starts: &[Vec<f64>],
    log: &dyn Fn(&str),
) -> EngineResult<Vec<Minimum>> {
    let mut found: Vec<Minimum> = Vec::new();
    for start in starts {
        let r = fit(model, fixed, Some(start), &crate::quiet)?;
        match found.iter_mut().find(|m| same_minimum(&m.result, &r)) {
            Some(m) => {
                m.starts += 1;
                if r.nll < m.result.nll {
                    m.result = r;
                }
            }
            None => found.push(Minimum {
                result: r,
                starts: 1,
            }),
        }
    }
    found.sort_by(|a, b| a.result.nll.total_cmp(&b.result.nll));
    let best = found.first().map(|m| m.result.nll).unwrap_or(0.0);
    log(&format!(
        "minima from {} starts: {}",
        starts.len(),
        found.len()
    ));
    for m in &found {
        let r = &m.result;
        log(&format!(
            "  NLL {:+10.4}  reached {:3}x  {}",
            r.nll - best,
            m.starts,
            if r.converged { "converged" } else { &r.message }
        ));
    }
    Ok(found)
}

/// A thread-safe `(value, gradient)` callback for Hessian finite differences.
pub type ValueGradFn<'a> = dyn Fn(&[f64]) -> (f64, Vec<f64>) + Sync + 'a;

/// Internal parallel finite-difference Hessian driver using `rayon::map_init` so model-backed
/// callers can reuse per-thread scratch buffers without `RefCell` (`PROP-07`).
fn hessian_fg_with_init<S, Init, F>(
    init: Init,
    fg: F,
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64>
where
    Init: Fn() -> S + Sync + Send,
    F: Fn(&mut S, &[f64]) -> (f64, Vec<f64>) + Sync,
{
    use rayon::prelude::*;
    use std::sync::OnceLock;
    let n = x.len();
    let at_bound = |i: usize| bounds.map_or((f64::NEG_INFINITY, f64::INFINITY), |b| b[i]);
    let g0_cell: OnceLock<Option<Vec<f64>>> = OnceLock::new();
    let eval_ok = |st: &mut S, p: &[f64]| -> Option<Vec<f64>> {
        let (v, g) = fg(st, p);
        (v.is_finite() && g.iter().all(|c| c.is_finite())).then_some(g)
    };
    let get_g0 = |st: &mut S| g0_cell.get_or_init(|| eval_ok(st, x)).as_deref();
    // the columns are independent: one gradient pair each
    let columns: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map_init(init, |state, i| {
            let (lo, hi) = at_bound(i);
            if lo.is_finite() && hi.is_finite() && hi <= lo {
                return vec![0.0; n];
            }
            let span = if lo.is_finite() && hi.is_finite() && hi > lo {
                hi - lo
            } else {
                1.0
            };
            let mut step_i = step * x[i].abs().max(span.min(1.0));
            let d_lo = if lo.is_finite() {
                (x[i] - lo).max(0.0)
            } else {
                f64::INFINITY
            };
            let d_hi = if hi.is_finite() {
                (hi - x[i]).max(0.0)
            } else {
                f64::INFINITY
            };
            // Keep interior probes well clear of finite bounds (e.g. small positive parameters
            // near a pole at 0 on [0, 1]), while letting parameters already sitting on a bound
            // (d <= 1e-12 * scale) take the clean one-sided branch.
            let bound_tol = 1e-12 * span.min(1.0);
            if d_lo > bound_tol && step_i > 0.01 * d_lo {
                step_i = 0.01 * d_lo;
            }
            if d_hi > bound_tol && step_i > 0.01 * d_hi {
                step_i = 0.01 * d_hi;
            }
            let min_rep = 16.0 * f64::EPSILON * x[i].abs().max(1e-300);
            if step_i < min_rep {
                step_i = min_rep;
            }
            let mut up = x.to_vec();
            let mut down = x.to_vec();
            let can_down = x[i] - step_i >= lo;
            let can_up = x[i] + step_i <= hi;
            if can_down && can_up {
                up[i] = x[i] + step_i;
                down[i] = x[i] - step_i;
                let denom = up[i] - down[i];
                let gu = eval_ok(state, &up);
                let gd = eval_ok(state, &down);
                match (gu, gd) {
                    (Some(gu), Some(gd)) if denom > 0.0 => {
                        return (0..n).map(|k| (gu[k] - gd[k]) / denom).collect();
                    }
                    (Some(gu), None) => {
                        let mut h = 0.5 * step_i;
                        let min_h = 16.0 * f64::EPSILON * x[i].abs().max(1e-15);
                        for _ in 0..50 {
                            up[i] = x[i] + h;
                            down[i] = x[i] - h;
                            if eval_ok(state, &down).is_some() {
                                // Back well away from the domain-wall pole (h <= dist/32) so curvature stays accurate.
                                let safe_h = (h * 0.03125).max(min_h);
                                up[i] = x[i] + safe_h;
                                down[i] = x[i] - safe_h;
                                let d_safe = up[i] - down[i];
                                if d_safe > 0.0 {
                                    if let (Some(gu_h), Some(gd_h)) =
                                        (eval_ok(state, &up), eval_ok(state, &down))
                                    {
                                        return (0..n)
                                            .map(|k| (gu_h[k] - gd_h[k]) / d_safe)
                                            .collect();
                                    }
                                }
                                up[i] = x[i] + h;
                                down[i] = x[i] - h;
                                let d_h = up[i] - down[i];
                                if d_h > 0.0 {
                                    if let (Some(gu_h), Some(gd_h)) =
                                        (eval_ok(state, &up), eval_ok(state, &down))
                                    {
                                        return (0..n).map(|k| (gu_h[k] - gd_h[k]) / d_h).collect();
                                    }
                                }
                            }
                            h *= 0.5;
                            if h < min_h {
                                break;
                            }
                        }
                        if let Some(g0) = get_g0(state) {
                            let d_f = (x[i] + step_i) - x[i];
                            if d_f > 0.0 {
                                return (0..n).map(|k| (gu[k] - g0[k]) / d_f).collect();
                            }
                        }
                        return vec![0.0; n];
                    }
                    (None, Some(gd)) => {
                        let mut h = 0.5 * step_i;
                        let min_h = 16.0 * f64::EPSILON * x[i].abs().max(1e-15);
                        for _ in 0..50 {
                            up[i] = x[i] + h;
                            down[i] = x[i] - h;
                            if eval_ok(state, &up).is_some() {
                                let safe_h = (h * 0.03125).max(min_h);
                                up[i] = x[i] + safe_h;
                                down[i] = x[i] - safe_h;
                                let d_safe = up[i] - down[i];
                                if d_safe > 0.0 {
                                    if let (Some(gu_h), Some(gd_h)) =
                                        (eval_ok(state, &up), eval_ok(state, &down))
                                    {
                                        return (0..n)
                                            .map(|k| (gu_h[k] - gd_h[k]) / d_safe)
                                            .collect();
                                    }
                                }
                                up[i] = x[i] + h;
                                down[i] = x[i] - h;
                                let d_h = up[i] - down[i];
                                if d_h > 0.0 {
                                    if let (Some(gu_h), Some(gd_h)) =
                                        (eval_ok(state, &up), eval_ok(state, &down))
                                    {
                                        return (0..n).map(|k| (gu_h[k] - gd_h[k]) / d_h).collect();
                                    }
                                }
                            }
                            h *= 0.5;
                            if h < min_h {
                                break;
                            }
                        }
                        if let Some(g0) = get_g0(state) {
                            let d_b = x[i] - (x[i] - step_i);
                            if d_b > 0.0 {
                                return (0..n).map(|k| (g0[k] - gd[k]) / d_b).collect();
                            }
                        }
                        return vec![0.0; n];
                    }
                    _ => {
                        let mut h = 0.5 * step_i;
                        for _ in 0..32 {
                            up[i] = x[i] + h;
                            down[i] = x[i] - h;
                            let d_c = up[i] - down[i];
                            let d_f = up[i] - x[i];
                            let d_b = x[i] - down[i];
                            match (eval_ok(state, &up), eval_ok(state, &down)) {
                                (Some(gu_h), Some(gd_h)) if d_c > 0.0 => {
                                    return (0..n).map(|k| (gu_h[k] - gd_h[k]) / d_c).collect();
                                }
                                (Some(gu_h), None) if d_f > 0.0 => {
                                    if let Some(g0) = get_g0(state) {
                                        return (0..n).map(|k| (gu_h[k] - g0[k]) / d_f).collect();
                                    }
                                }
                                (None, Some(gd_h)) if d_b > 0.0 => {
                                    if let Some(g0) = get_g0(state) {
                                        return (0..n).map(|k| (g0[k] - gd_h[k]) / d_b).collect();
                                    }
                                }
                                _ => {}
                            }
                            h *= 0.5;
                        }
                        return vec![0.0; n];
                    }
                }
            }
            let Some(g0) = get_g0(state) else {
                return vec![0.0; n];
            };
            let try_forward = |st: &mut S, up: &mut Vec<f64>| -> Option<Vec<f64>> {
                let mut h = step_i;
                for _ in 0..24 {
                    if x[i] + h <= hi {
                        up[i] = x[i] + h;
                        let d_f = up[i] - x[i];
                        if d_f > 0.0 {
                            if let Some(gu) = eval_ok(st, up) {
                                return Some((0..n).map(|k| (gu[k] - g0[k]) / d_f).collect());
                            }
                        }
                    }
                    h *= 0.5;
                }
                None
            };
            let try_backward = |st: &mut S, down: &mut Vec<f64>| -> Option<Vec<f64>> {
                let mut h = step_i;
                for _ in 0..24 {
                    if x[i] - h >= lo {
                        down[i] = x[i] - h;
                        let d_b = x[i] - down[i];
                        if d_b > 0.0 {
                            if let Some(gd) = eval_ok(st, down) {
                                return Some((0..n).map(|k| (g0[k] - gd[k]) / d_b).collect());
                            }
                        }
                    }
                    h *= 0.5;
                }
                None
            };
            if !can_down && can_up {
                try_forward(state, &mut up)
                    .or_else(|| try_backward(state, &mut down))
                    .unwrap_or_else(|| vec![0.0; n])
            } else if !can_up && can_down {
                try_backward(state, &mut down)
                    .or_else(|| try_forward(state, &mut up))
                    .unwrap_or_else(|| vec![0.0; n])
            } else if (hi - x[i]) >= (x[i] - lo) {
                try_forward(state, &mut up)
                    .or_else(|| try_backward(state, &mut down))
                    .unwrap_or_else(|| vec![0.0; n])
            } else {
                try_backward(state, &mut down)
                    .or_else(|| try_forward(state, &mut up))
                    .unwrap_or_else(|| vec![0.0; n])
            }
        })
        .collect();
    let mut h = DMatrix::zeros(n, n);
    for (i, column) in columns.iter().enumerate() {
        for k in 0..n {
            h[(k, i)] = column[k];
        }
    }
    (&h + h.transpose()) * 0.5
}

/// The Hessian by finite differences of `(value, gradient)` `fg` at `x` with relative base `step`
/// (the fit uses 1e-5), symmetrised: central differences using a per-parameter scale-relative step
/// `h_k = step * scale_k` that accounts for parameter magnitude, bound span, and proximity to finite
/// bounds, or adaptive / one-sided differences where a step would cross a box bound in `bounds` or a
/// non-finite likelihood domain wall (such as negative expected bin yields when `r < 0`).
pub fn hessian_fg(
    fg: &ValueGradFn<'_>,
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    hessian_fg_with_init(|| (), |(), p| fg(p), x, step, bounds)
}

/// Model-backed straddling finite-difference Hessian reusing per-thread [`NllScratch`] and
/// full-parameter buffers via `rayon::map_init` (`PROP-07`, bit-reproducible across threads).
fn hessian_model(
    model: &Model,
    base_full: &[f64],
    free: &[usize],
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    hessian_fg_with_init(
        || (model.new_scratch(), base_full.to_vec()),
        |(scratch, buf), p_free| {
            for (k, &idx) in free.iter().enumerate() {
                buf[idx] = p_free[k];
            }
            let (v, gr) = model.nll_and_grad_with_scratch(buf, scratch);
            let g_free: Vec<f64> = free.iter().map(|&idx| gr[idx]).collect();
            if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
                (f64::INFINITY, vec![0.0; free.len()])
            } else {
                (v, g_free)
            }
        },
        x,
        step,
        bounds,
    )
}

/// The Hessian by finite differences of the gradient `grad` at `x` with `step` (the fit uses 1e-5), symmetrised:
/// central differences, or adaptive / one-sided ones where a step would cross a bound in `bounds` (one (min, max)
/// per variable; `None` for no bounds) or a non-finite gradient region.
pub fn hessian(
    grad: &(dyn Fn(&[f64]) -> Vec<f64> + Sync),
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    hessian_fg(&|p| (0.0, grad(p)), x, step, bounds)
}

/// Which variables are held at a bound: on their lower bound with a positive gradient, or on their upper bound with
/// a negative one (the minimiser would push them out). Uses scale-aware bound tolerances (`REV-19` / Q7).
fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            let finite_span = if lo.is_finite() && hi.is_finite() && hi > lo {
                Some(hi - lo)
            } else {
                None
            };
            let tol_lo = if lo.is_finite() {
                let base = 1e-12 * lo.abs().max(1.0);
                match finite_span {
                    Some(span) => base.min(1e-9 * span).max(1e-15 * span),
                    None => base,
                }
            } else {
                0.0
            };
            let tol_hi = if hi.is_finite() {
                let base = 1e-12 * hi.abs().max(1.0);
                match finite_span {
                    Some(span) => base.min(1e-9 * span).max(1e-15 * span),
                    None => base,
                }
            } else {
                0.0
            };
            (lo.is_finite() && x[i] <= lo + tol_lo && gradient[i] > 0.0)
                || (hi.is_finite() && x[i] >= hi - tol_hi && gradient[i] < 0.0)
        })
        .collect()
}

/// The submatrix of `h` on the rows and columns where `keep` is true.
fn submatrix(h: &DMatrix<f64>, keep: &[bool]) -> DMatrix<f64> {
    let idx: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
    DMatrix::from_fn(idx.len(), idx.len(), |r, c| h[(idx[r], idx[c])])
}

/// Compute a positive diagonal coordinate scale `s_k` for each free parameter `k` so L-BFGS-B
/// runs on dimensionless variables `u_k = x_k / s_k`, gradients `g_u = s_k * g_x`, and bounds
/// `[lo_k / s_k, hi_k / s_k]` (`REV-NUM-16`).
///
/// Unit-scale parameters (`lnN`/`shape` nuisances, Gaussian `cell_stats`, and any parameter whose
/// natural scale lies in `[0.05, 20.0]`) receive exact `1.0` so standard fits take the unscaled
/// fast path bit-for-bit identically.
fn compute_lbfgs_scales(
    model: &Model,
    free: &[usize],
    x0: &[f64],
    bounds: &[(f64, f64)],
) -> Vec<f64> {
    const UNIT_LO: f64 = 0.05;
    const UNIT_HI: f64 = 20.0;
    const MIN_SCALE: f64 = 1e-15;
    const MAX_SCALE: f64 = 1e15;

    let snap = |raw: f64| -> f64 {
        if !raw.is_finite() || raw <= 0.0 || (UNIT_LO..=UNIT_HI).contains(&raw) {
            1.0
        } else {
            raw.clamp(MIN_SCALE, MAX_SCALE)
        }
    };

    free.iter()
        .enumerate()
        .map(|(k, &idx)| {
            if idx < model.n_lnn
                || model
                    .cell_stats
                    .iter()
                    .any(|s| s.param == idx && s.poisson.is_none())
            {
                return 1.0;
            }
            if !model.ignored_constraints.contains(&idx) {
                if let Some(c) = model.constraints.iter().find(|c| c.index == idx) {
                    let sigma = 0.5 * (c.sigma_up + c.sigma_down);
                    if sigma.is_finite() && sigma > 0.0 {
                        return snap(sigma);
                    }
                }
                if model.poisson.contains(&idx) {
                    return snap(model.gobs[idx].max(1.0).sqrt());
                }
            }
            let (lo, hi) = bounds[k];
            let x_clamped = x0[k].clamp(lo, hi);
            let mag = x_clamped.abs().max(model.initial[idx].abs());
            if mag > 0.0 && mag.is_finite() {
                snap(mag)
            } else if lo.is_finite() && hi.is_finite() && hi > lo {
                snap(0.1 * (hi - lo))
            } else {
                1.0
            }
        })
        .collect()
}

/// Diagonally equilibrate a symmetric matrix `m` with strictly positive finite diagonal:
/// returns `Some((d, m_eq))` where `d[i] = 1 / sqrt(m[(i, i)])` and `m_eq = D m D` has unit
/// diagonal (preserving positive definiteness by Sylvester's law of inertia).
fn equilibrate_spd(m: &DMatrix<f64>) -> Option<(Vec<f64>, DMatrix<f64>)> {
    let n = m.nrows();
    let mut d = Vec::with_capacity(n);
    for i in 0..n {
        let diag = m[(i, i)];
        if !diag.is_finite() || diag <= 0.0 {
            return None;
        }
        d.push(1.0 / diag.sqrt());
    }
    let mut eq = DMatrix::zeros(n, n);
    for i in 0..n {
        eq[(i, i)] = 1.0;
        for j in (i + 1)..n {
            let v = 0.5 * (m[(i, j)] + m[(j, i)]) * d[i] * d[j];
            eq[(i, j)] = v;
            eq[(j, i)] = v;
        }
    }
    Some((d, eq))
}

/// Whether `m` has all positive finite diagonal entries spanning at least 10 orders of magnitude,
/// where unscaled eigendecomposition/LU loses precision on the smallest-curvature entries.
fn has_extreme_diag_spread(m: &DMatrix<f64>) -> bool {
    let n = m.nrows();
    if n < 2 {
        return false;
    }
    let mut min_d = f64::INFINITY;
    let mut max_d = 0.0_f64;
    for i in 0..n {
        let d = m[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return false;
        }
        min_d = min_d.min(d);
        max_d = max_d.max(d);
    }
    max_d / min_d >= 1e10
}

/// Compute `m^{-1} = D (D m D)^{-1} D` via Cholesky on the unit-diagonal equilibrated matrix,
/// returning `None` if `m` is not strictly positive definite or any equilibrated Cholesky pivot
/// is `<= min_pivot`.
fn spd_equilibrated_inverse(m: &DMatrix<f64>, min_pivot: f64) -> Option<DMatrix<f64>> {
    let n = m.nrows();
    if n == 0 {
        return Some(DMatrix::zeros(0, 0));
    }
    let (d, eq) = equilibrate_spd(m)?;
    let chol = eq.cholesky()?;
    let l = chol.l();
    for i in 0..n {
        let pivot = l[(i, i)];
        if !pivot.is_finite() || pivot <= min_pivot {
            return None;
        }
    }
    let inv_eq = chol.inverse();
    let mut cov = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let v = d[i] * inv_eq[(i, j)] * d[j];
            if !v.is_finite() {
                return None;
            }
            cov[(i, j)] = v;
        }
    }
    let cov = (&cov + cov.transpose()) * 0.5;
    if (0..n).all(|i| cov[(i, i)] >= 0.0) {
        Some(cov)
    } else {
        None
    }
}

/// Check strict positive definiteness of the free-variable (`!held`) Hessian block `h_free`
/// (rejecting negative curvature and numerically flat free directions, `EXT-16` / `EXT-26`)
/// and return its diagonally equilibrated inverse when positive definite.
fn check_spd_and_invert_free(
    model: &Model,
    point: &[f64],
    free_model_idx: &[usize],
    h_free: &DMatrix<f64>,
) -> (bool, Option<DMatrix<f64>>) {
    let m = h_free.nrows();
    if m == 0 {
        return (true, Some(DMatrix::zeros(0, 0)));
    }
    let mut max_diag = 0.0_f64;
    for i in 0..m {
        let d = h_free[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return (false, None);
        }
        max_diag = max_diag.max(d);
    }
    if !max_diag.is_finite() || max_diag <= 0.0 {
        return (false, None);
    }

    // Reject a decoupled flat coordinate whose FD diagonal has only tiny roundoff noise,
    // while keeping well-posed multi-scale parameters (where exact curvature is strictly positive
    // and dimensionless curvature `scale^2 * H_ii` is well above 1e-14).
    for (i, &model_k) in free_model_idx.iter().enumerate() {
        if h_free[(i, i)] <= 1e-12 * max_diag {
            let mut e_i = vec![0.0; model.names.len()];
            e_i[model_k] = 1.0;
            let hv = crate::krylov::hvp(model, point, &e_i);
            let exact_diag = hv[model_k];
            let scale = point[model_k].abs().max(1.0);
            if !exact_diag.is_finite() || exact_diag <= 0.0 || exact_diag * scale * scale <= 1e-14 {
                return (false, None);
            }
        }
    }

    // Diagonally equilibrate `eq = D h_free D` (unit diagonal, scale-invariant inertia).
    let Some((d, eq)) = equilibrate_spd(h_free) else {
        return (false, None);
    };
    let eig = eq.clone().symmetric_eigen();
    let mut min_j = 0usize;
    let mut min_ev_eq = f64::INFINITY;
    for j in 0..m {
        let ev = eig.eigenvalues[j];
        if !ev.is_finite() {
            return (false, None);
        }
        if ev < min_ev_eq {
            min_ev_eq = ev;
            min_j = j;
        }
    }
    if min_ev_eq <= 1e-12 {
        return (false, None);
    }

    // When the FD Hessian looks near-singular (`min_ev_eq < 1e-6`), verify both the exact analytic
    // Hessian curvature and the exact Fisher/Gauss-Newton information along the weakest equilibrated
    // eigenvector via one exact O(nnz) `directional_decomposition` pass. On a nonlinear flat manifold
    // (such as `R1 * R2 = const` in `B4_flat`), a tiny Newton stopping residual `g != 0` leaves
    // `O(g) ~ 1e-10` residual curvature even in the exact Hessian while the Fisher + constraint
    // information `gn_rq` vanishes identically (`<= 1e-12`), preventing bogus finite errors (`EXT-16`).
    if min_ev_eq < 1e-6 {
        let mut v_full = vec![0.0; model.names.len()];
        for (r, &model_k) in free_model_idx.iter().enumerate() {
            v_full[model_k] = d[r] * eig.eigenvectors[(r, min_j)];
        }
        let decomp = crate::krylov::directional_decomposition(model, point, &v_full);
        let exact_rq: f64 = free_model_idx
            .iter()
            .map(|&k| v_full[k] * decomp.hvp[k])
            .sum();
        let mut gn_rq = decomp.data_fisher_var;
        for c in &model.constraints {
            if model.is_constraint_ignored(c.index) {
                continue;
            }
            let s = if point[c.index] >= model.gobs[c.index] {
                c.sigma_up
            } else {
                c.sigma_down
            };
            if s > 0.0 {
                let t = v_full[c.index] / s;
                gn_rq += t * t;
            }
        }
        for &k in &model.poisson {
            if model.is_constraint_ignored(k) {
                continue;
            }
            if point[k] > 0.0 && model.gobs[k] > 0.0 {
                gn_rq += model.gobs[k] * (v_full[k] / point[k]).powi(2);
            }
        }
        for b in 0..model.bins.len() {
            if decomp.bb_active[b] || decomp.bb_pinned_zero[b] {
                gn_rq += decomp.bb_dx[b] * decomp.bb_dx[b];
            }
        }
        for (fc, &df) in model
            .formula_constraints
            .iter()
            .zip(&decomp.fc_directional_derivs)
        {
            if fc.sigma > 0.0 {
                let t = df / fc.sigma;
                gn_rq += t * t;
            }
        }
        if !exact_rq.is_finite()
            || exact_rq <= 1e-12
            || (exact_rq <= 1e-8 && gn_rq.is_finite() && gn_rq <= 1e-12)
        {
            return (false, None);
        }
    }

    let min_piv = if has_extreme_diag_spread(h_free) {
        1e-7
    } else {
        1e-6
    };
    let cov_opt = spd_equilibrated_inverse(h_free, min_piv).or_else(|| {
        spd_equilibrated_inverse(h_free, 0.0).or_else(|| {
            h_free.clone().try_inverse().filter(|cov| {
                cov.iter().all(|v| v.is_finite()) && (0..m).all(|i| cov[(i, i)] >= 0.0)
            })
        })
    });
    match cov_opt {
        Some(cov) => (true, Some(cov)),
        None => (false, None),
    }
}

/// Resolved parameter-fixing state shared by [`fit_with`], [`minimize`], [`hesse`], and [`Metric::from_model`].
struct ResolvedFixed {
    overridden: Option<Model>,
    held: Vec<(usize, f64)>,
    free: Vec<usize>,
}

/// Resolve `fixed` (including optional BB-lite bin overrides `prop_bin...`) and `model.constant`
/// into an optional cloned model with `bb_frozen` applied, unique `(model_idx, value)` held pairs,
/// and ascending `free` model parameter indices.
fn resolve_fixed_and_bb(model: &Model, fixed: &[(String, f64)]) -> EngineResult<ResolvedFixed> {
    let mut bb_overrides: Vec<(usize, f64)> = Vec::new();
    let mut held: Vec<(usize, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        if !val.is_finite() {
            return Err(EngineError::invalid_argument(
                "fit",
                format!("fixed parameter '{name}' value must be finite, got {val}"),
            ));
        }
        if let Some(idx) = model.names.iter().position(|n| n == name) {
            if let Some(existing) = held.iter_mut().find(|(i, _)| *i == idx) {
                existing.1 = *val;
            } else {
                held.push((idx, *val));
            }
        } else if let Some(bin_idx) = model.bb_index(name) {
            bb_overrides.push((bin_idx, *val));
        } else {
            return Err(EngineError::invalid_argument(
                "",
                format!("cannot fix {name}: no such parameter"),
            ));
        }
    }
    let overridden = if bb_overrides.is_empty() {
        None
    } else {
        let mut m = model.clone();
        for (bin_idx, val) in bb_overrides {
            m.bb_frozen[bin_idx] = Some(val);
        }
        Some(m)
    };
    let active_model = overridden.as_ref().unwrap_or(model);
    for &k in &active_model.constant {
        if !held.iter().any(|&(idx, _)| idx == k) {
            held.push((k, active_model.initial[k]));
        }
    }
    let free: Vec<usize> = (0..active_model.names.len())
        .filter(|&i| !held.iter().any(|&(idx, _)| idx == i))
        .collect();
    Ok(ResolvedFixed {
        overridden,
        held,
        free,
    })
}

/// Estimate EDM $\tfrac{1}{2} g_F^\top H_{FF}^{-1} g_F$ on the active non-bound-held subset `F`
/// using diagonally equilibrated Cholesky on `h`. Returns `None` if `H_{FF}` is not SPD.
fn estimate_edm_from_hessian(
    h: &DMatrix<f64>,
    x: &[f64],
    grad: &[f64],
    bounds: &[(f64, f64)],
) -> Option<f64> {
    let n = x.len();
    if h.nrows() != n || h.ncols() != n || grad.len() != n || bounds.len() != n {
        return None;
    }
    let held = held_at_bound(x, grad, bounds);
    let moving: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
    if moving.is_empty() {
        return Some(0.0);
    }
    let m = moving.len();
    let h_move = DMatrix::from_fn(m, m, |r, c| h[(moving[r], moving[c])]);
    let (d, eq) = equilibrate_spd(&h_move)?;
    let chol = eq.cholesky()?;
    let l = chol.l();
    for i in 0..m {
        let piv = l[(i, i)];
        if !piv.is_finite() || piv <= 1e-8 {
            return None;
        }
    }
    let g_eq = DVector::from_fn(m, |i, _| d[i] * grad[moving[i]]);
    let s_eq = chol.solve(&g_eq);
    let edm = 0.5 * g_eq.dot(&s_eq);
    edm.is_finite().then_some(edm)
}

/// Scale-invariant EDM stationarity tolerance (`REV-19` / Q7):
/// `max(1e-6, 4 * f64::EPSILON * max(|nll|, 1.0))`.
#[inline]
pub(crate) fn scale_invariant_edm_tol(nll: f64) -> f64 {
    1e-6_f64.max(4.0 * f64::EPSILON * nll.abs().max(1.0))
}

/// Effective finite parameter box `[lo_eff, hi_eff]` for unit-free flat-subspace stationarity
/// (`|g . v| * L_v <= 5e-4`, `REV-19` / Q7), capping unbounded sides at `±5 sigma_prior`.
fn effective_param_box(model: &Model, model_idx: usize, x_i: f64, bound: (f64, f64)) -> (f64, f64) {
    let (lo, hi) = bound;
    let half_prior = if !model.ignored_constraints.contains(&model_idx) {
        if let Some(c) = model.constraints.iter().find(|c| c.index == model_idx) {
            let s = 0.5 * (c.sigma_up + c.sigma_down);
            if s.is_finite() && s > 0.0 {
                5.0 * s
            } else {
                5.0
            }
        } else if model.poisson.contains(&model_idx) {
            let g0 = model.gobs[model_idx];
            let s = if g0.is_finite() && g0 > 1.0 {
                g0.sqrt()
            } else {
                1.0
            };
            5.0 * s
        } else if model_idx < model.n_lnn {
            5.0
        } else {
            10.0 * x_i.abs().max(1.0)
        }
    } else {
        10.0 * x_i.abs().max(1.0)
    };
    let lo_eff = if lo.is_finite() { lo } else { x_i - half_prior };
    let hi_eff = if hi.is_finite() { hi } else { x_i + half_prior };
    if hi_eff >= lo_eff {
        (lo_eff, hi_eff)
    } else {
        (x_i, x_i)
    }
}

/// Length `L_w = t_max - t_min` of the effective box segment `{ x + t * w : lo_eff <= x + t*w <= hi_eff }`
/// along direction `w` (on `indices` into `x`/`eff_boxes`). Because `|g . w| * L_w` is invariant to
/// multiplying `w` by any nonzero scalar, it is completely coordinate-scale invariant.
fn box_length_along_direction(
    x: &[f64],
    indices: &[usize],
    eff_boxes: &[(f64, f64)],
    w: &[f64],
) -> f64 {
    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;
    let mut any_nz = false;
    for (&i, &wi) in indices.iter().zip(w) {
        if wi.abs() <= 1e-30 || !wi.is_finite() {
            continue;
        }
        any_nz = true;
        let (lo, hi) = eff_boxes[i];
        let a = (lo - x[i]) / wi;
        let b = (hi - x[i]) / wi;
        let (t0, t1) = if a <= b { (a, b) } else { (b, a) };
        if t0 > t_min {
            t_min = t0;
        }
        if t1 < t_max {
            t_max = t1;
        }
    }
    if !any_nz || !t_min.is_finite() || !t_max.is_finite() || t_max < t_min {
        0.0
    } else {
        t_max - t_min
    }
}

/// Scale-invariant stationarity predicate using a Hessian matrix `h` on `free` (`REV-19` / Q7):
/// - Free set `F` excludes bound-held variables.
/// - Stiff subspace (`lambda_j > 1e-8 * lambda_max` of the diagonally equilibrated Hessian):
///   `EDM_F <= max(1e-6, 4 * EPS * max(|nll|, 1.0))`.
/// - Flat subspace (`|lambda_j| <= 1e-8 * lambda_max` or zero diagonal):
///   `|g . v| * L_v <= 5e-4` (unit-free achievable NLL decrease inside the effective parameter box).
/// - Any significant negative eigenvalue (`lambda_j < -1e-8 * lambda_max`) is rejected.
pub(crate) fn is_stationary_with_hessian(
    model: &Model,
    free: &[usize],
    h: &DMatrix<f64>,
    x: &[f64],
    grad: &[f64],
    bounds: &[(f64, f64)],
    nll: f64,
) -> bool {
    let n = x.len();
    if !nll.is_finite()
        || h.nrows() != n
        || h.ncols() != n
        || grad.len() != n
        || bounds.len() != n
        || free.len() != n
        || grad.iter().any(|g| !g.is_finite())
    {
        return false;
    }
    let held = held_at_bound(x, grad, bounds);
    let moving: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
    if moving.is_empty() {
        return true;
    }
    let edm_tol = scale_invariant_edm_tol(nll);

    // Fast path: strictly SPD equilibrated Cholesky
    if let Some(edm) = estimate_edm_from_hessian(h, x, grad, bounds) {
        return edm.is_finite() && edm >= 0.0 && edm <= edm_tol;
    }

    // Flat/semi-definite path: split stiff vs flat subspace in diagonally equilibrated coordinates
    let eff_boxes: Vec<(f64, f64)> = (0..n)
        .map(|i| effective_param_box(model, free[i], x[i], bounds[i]))
        .collect();

    let mut pos_moving: Vec<usize> = Vec::with_capacity(moving.len());
    for &i in &moving {
        let hii = h[(i, i)];
        if !hii.is_finite() || hii < -1e-12 {
            return false;
        }
        if hii <= 0.0 {
            let (lo_eff, hi_eff) = eff_boxes[i];
            if grad[i].abs() * (hi_eff - lo_eff) > 5e-4 {
                return false;
            }
        } else {
            pos_moving.push(i);
        }
    }

    if pos_moving.is_empty() {
        return true;
    }

    let m = pos_moving.len();
    let h_pos = DMatrix::from_fn(m, m, |r, c| h[(pos_moving[r], pos_moving[c])]);
    let Some((d, eq)) = equilibrate_spd(&h_pos) else {
        return false;
    };
    let eig = eq.symmetric_eigen();
    let mut lambda_max = 0.0_f64;
    for j in 0..m {
        let ev = eig.eigenvalues[j];
        if !ev.is_finite() {
            return false;
        }
        lambda_max = lambda_max.max(ev.abs());
    }
    if lambda_max <= 0.0 {
        return false;
    }

    let g_eq = DVector::from_fn(m, |r, _| d[r] * grad[pos_moving[r]]);
    let flat_thresh = 1e-8 * lambda_max;
    let mut edm_stiff = 0.0_f64;

    for j in 0..m {
        let ev = eig.eigenvalues[j];
        if ev < -flat_thresh {
            return false;
        }
        let q = eig.eigenvectors.column(j);
        let proj = g_eq.dot(&q);
        if ev > flat_thresh {
            edm_stiff += 0.5 * proj * proj / ev;
        } else {
            let w: Vec<f64> = (0..m).map(|r| d[r] * q[r]).collect();
            let l_v = box_length_along_direction(x, &pos_moving, &eff_boxes, &w);
            if proj.abs() * l_v > 5e-4 {
                return false;
            }
        }
    }

    edm_stiff.is_finite() && edm_stiff <= edm_tol
}

/// Scale-invariant diagonal-EDM stationarity check used when no full Hessian `Metric` is present
/// (`REV-19` / Q7): requires `0.5 * sum_F g_k^2 / H_kk <= max(1e-6, 4 * EPS * max(|nll|, 1.0))`
/// and `|g_k| * L_k <= 5e-4` on any exactly flat (`H_kk == 0`) coordinate.
fn is_stationary_diagonal_edm(
    model: &Model,
    free: &[usize],
    x: &[f64],
    grad: &[f64],
    bounds: &[(f64, f64)],
    nll: f64,
    diag: &[f64],
) -> bool {
    let n = x.len();
    if !nll.is_finite() || grad.len() != n || bounds.len() != n || free.len() != n {
        return false;
    }
    if grad.iter().any(|g| !g.is_finite()) {
        return false;
    }
    let held = held_at_bound(x, grad, bounds);
    let edm_tol = scale_invariant_edm_tol(nll);
    let mut edm_diag = 0.0_f64;
    for i in 0..n {
        if held[i] {
            continue;
        }
        let model_idx = free[i];
        let d = diag.get(model_idx).copied().unwrap_or(f64::NAN);
        if !d.is_finite() || d < 0.0 {
            return false;
        }
        if d == 0.0 {
            // `hessian_diag` does not include exotic constraint 2nd derivatives; let Newton `fit` verify.
            if !model.exotic_constraints.is_empty() {
                return false;
            }
            let (lo_eff, hi_eff) = effective_param_box(model, model_idx, x[i], bounds[i]);
            if grad[i].abs() * (hi_eff - lo_eff) > 5e-4 {
                return false;
            }
        } else {
            edm_diag += 0.5 * grad[i] * grad[i] / d;
        }
    }
    edm_diag.is_finite() && edm_diag <= edm_tol
}

/// Shared covariance, eigendecomposition, and `EXT-16`/`EXT-26` free-block SPD calculation
/// used by both [`fit_with`] and [`hesse`].
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn compute_covariance_from_hessian(
    model: &Model,
    point: &[f64],
    free: &[usize],
    names: &[String],
    x: &[f64],
    final_grad: &[f64],
    bounds: &[(f64, f64)],
    nll: f64,
    h: &DMatrix<f64>,
) -> (
    Vec<f64>,
    DMatrix<f64>,
    f64,
    bool,
    DMatrix<f64>,
    Vec<f64>,
    Vec<String>,
) {
    let n = x.len();
    let h_finite = nll.is_finite() && h.iter().all(|v| v.is_finite());
    if !h_finite {
        return (
            vec![f64::NAN; n],
            DMatrix::from_element(n, n, f64::NAN),
            f64::NAN,
            false,
            DMatrix::from_element(n, n, f64::NAN),
            vec![f64::NAN; n],
            Vec::new(),
        );
    }
    let eigen = h.clone().symmetric_eigen();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    let eigenvalues: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
    let eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);
    let smallest = eigenvalues.first().copied().unwrap_or(f64::NAN);
    let held = held_at_bound(x, final_grad, bounds);
    let at_bound: Vec<String> = (0..n)
        .filter(|&i| held[i])
        .map(|i| names[i].clone())
        .collect();
    let free_idx: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
    let free_model_idx: Vec<usize> = free_idx.iter().map(|&i| free[i]).collect();
    // EXT-26: ALWAYS invert ONLY the free (`!held`) Hessian block whenever any parameter is
    // held at an active bound (zeroing held rows/cols), matching Combine Hesse and `krylov-fit`
    // regardless of whether unrelated bound-held parameters happen to have positive curvature.
    let (free_is_pd, cov, errs) = if free_idx.is_empty() {
        (true, DMatrix::zeros(n, n), vec![0.0; n])
    } else {
        let h_free = DMatrix::from_fn(free_idx.len(), free_idx.len(), |r, c| {
            h[(free_idx[r], free_idx[c])]
        });
        let (is_pd, cov_free_opt) =
            check_spd_and_invert_free(model, point, &free_model_idx, &h_free);
        match (is_pd, cov_free_opt) {
            (true, Some(cov_free)) => {
                let mut cov = DMatrix::zeros(n, n);
                for (r, &i) in free_idx.iter().enumerate() {
                    for (c, &j) in free_idx.iter().enumerate() {
                        cov[(i, j)] = cov_free[(r, c)];
                    }
                }
                let errs = (0..n)
                    .map(|i| {
                        let v = cov[(i, i)];
                        if v.is_finite() && v >= 0.0 {
                            v.sqrt()
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                (true, cov, errs)
            }
            _ => (
                false,
                DMatrix::from_element(n, n, f64::NAN),
                vec![f64::NAN; n],
            ),
        }
    };
    (
        eigenvalues,
        eigenvectors,
        smallest,
        free_is_pd,
        cov,
        errs,
        at_bound,
    )
}

/// Evaluate the Hessian and inverse-Hessian covariance of `model` at `point` with `fixed` held
/// (using the same finite-difference Hessian, bound active-set masking, and `EXT-16`/`EXT-26`
/// SPD verification as [`fit`]).
pub fn hesse(model: &Model, point: &[f64], fixed: &[(String, f64)]) -> Result<Covariance, String> {
    hesse_typed(model, point, fixed).map_err(String::from)
}

/// Typed variant of [`hesse`] returning [`EngineError`] directly (`ARCH-04`).
pub fn hesse_typed(
    model: &Model,
    point: &[f64],
    fixed: &[(String, f64)],
) -> EngineResult<Covariance> {
    if point.len() != model.names.len() {
        return Err(EngineError::invalid_argument(
            "hesse",
            format!(
                "point length ({}) does not match model ({})",
                point.len(),
                model.names.len()
            ),
        ));
    }
    let ResolvedFixed {
        overridden,
        held,
        free,
    } = resolve_fixed_and_bb(model, fixed)?;
    let model = overridden.as_ref().unwrap_or(model);
    let mut full = point.to_vec();
    for &(idx, val) in &held {
        full[idx] = val;
    }
    let names: Vec<String> = free.iter().map(|&i| model.names[i].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();
    let x: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if x.is_empty() {
        return Ok(Covariance {
            names,
            hessian: DMatrix::zeros(0, 0),
            covariance: DMatrix::zeros(0, 0),
            errors: Vec::new(),
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            positive_definite: model.nll(&full).is_finite(),
            at_bound: Vec::new(),
        });
    }
    let mut eval = SerialModelEval::new(model, &full, &free);
    let (nll, final_grad) = eval.eval_fg(&x);
    let h = if nll.is_finite() {
        hessian_model(model, &full, &free, &x, 1e-5, Some(&bounds))
    } else {
        DMatrix::from_element(x.len(), x.len(), f64::NAN)
    };
    let (eigenvalues, eigenvectors, _smallest, positive_definite, covariance, errors, at_bound) =
        compute_covariance_from_hessian(
            model,
            &full,
            &free,
            &names,
            &x,
            &final_grad,
            &bounds,
            nll,
            &h,
        );
    Ok(Covariance {
        names,
        hessian: h,
        covariance,
        errors,
        eigenvalues,
        eigenvectors,
        positive_definite,
        at_bound,
    })
}

/// Minimize the NLL of `model` over all non-fixed parameters without computing a final Hessian,
/// eigendecomposition, or covariance matrix (`PERF-01`, `PERF-02`).
///
/// When `metric` supplies a cached curvature Hessian covering the free parameters:
/// - If `start` differs from `fixed` on any fixed parameter, tries a first-order tangent warm start
///   (accepted only if its value-only NLL is finite and strictly lower than the raw start).
/// - Runs Hessian-preconditioned active-set L-BFGS-B (`lbfgs::minimize_preconditioned`) with
///   default tight tolerances (`ftol = 1e-15`, `gtol = 1e-9`).
/// - Refreshes the local Hessian via exact HVP and/or falls back to full [`fit`] if the
///   preconditioned attempt does not converge cleanly, guaranteeing `minimize` never returns a
///   worse solution than `fit`.
pub fn minimize(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    metric: Option<&Metric>,
) -> Result<MinimizeResult, String> {
    minimize_typed(model, fixed, start, metric).map_err(String::from)
}

/// Serial reusable model evaluator holding one [`NllScratch`] and one full parameter buffer
/// for allocation-free L-BFGS-B and Newton backtracking loops (`PROP-07`).
struct SerialModelEval<'a> {
    model: &'a Model,
    free: &'a [usize],
    full_buf: Vec<f64>,
    scratch: NllScratch,
}

impl<'a> SerialModelEval<'a> {
    fn new(model: &'a Model, base_full: &[f64], free: &'a [usize]) -> Self {
        Self {
            model,
            free,
            full_buf: base_full.to_vec(),
            scratch: model.new_scratch(),
        }
    }

    fn expand(&mut self, x: &[f64]) -> &[f64] {
        for (k, &i) in self.free.iter().enumerate() {
            self.full_buf[i] = x[k];
        }
        &self.full_buf
    }

    fn eval_f(&mut self, x: &[f64]) -> f64 {
        for (k, &i) in self.free.iter().enumerate() {
            self.full_buf[i] = x[k];
        }
        self.model
            .nll_with_scratch(&self.full_buf, &mut self.scratch)
    }

    fn eval_fg(&mut self, x: &[f64]) -> (f64, Vec<f64>) {
        for (k, &i) in self.free.iter().enumerate() {
            self.full_buf[i] = x[k];
        }
        let (v, gr) = self
            .model
            .nll_and_grad_with_scratch(&self.full_buf, &mut self.scratch);
        let g_free: Vec<f64> = self.free.iter().map(|&i| gr[i]).collect();
        if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
            (f64::INFINITY, vec![0.0; self.free.len()])
        } else {
            (v, g_free)
        }
    }
}

/// Run L-BFGS-B with optional diagonal coordinate scaling and optional constant objective offset
/// subtraction (`f_shift`, applied ONLY inside the L-BFGS objective so `ftol` is offset-independent
/// in Phase 1 while reported NLL always stays strictly raw, `PROP-01` / `PROP-07`).
fn run_lbfgs_scaled(
    eval: &mut SerialModelEval<'_>,
    start_x: &[f64],
    bounds: &[(f64, f64)],
    scales: &[f64],
    opts: &lbfgs::Options,
    f_shift: Option<f64>,
) -> (Vec<f64>, lbfgs::Outcome) {
    if scales.iter().all(|&s| s == 1.0) {
        let mut obj = |p: &[f64]| -> (f64, Vec<f64>) {
            let (v, gr) = eval.eval_fg(p);
            let f = match f_shift {
                Some(s) if v.is_finite() => v - s,
                _ => v,
            };
            (f, gr)
        };
        let out = lbfgs::minimize(&mut obj, start_x, bounds, opts);
        (out.x.clone(), out)
    } else {
        let n_loc = start_x.len();
        let u0: Vec<f64> = (0..n_loc)
            .map(|i| start_x[i].clamp(bounds[i].0, bounds[i].1) / scales[i])
            .collect();
        let u_bounds: Vec<(f64, f64)> = (0..n_loc)
            .map(|i| (bounds[i].0 / scales[i], bounds[i].1 / scales[i]))
            .collect();
        let mut xp = vec![0.0; n_loc];
        let mut fg_scaled = |u: &[f64]| -> (f64, Vec<f64>) {
            for i in 0..n_loc {
                xp[i] = (u[i] * scales[i]).clamp(bounds[i].0, bounds[i].1);
            }
            let (v, mut gr) = eval.eval_fg(&xp);
            for i in 0..n_loc {
                gr[i] *= scales[i];
            }
            let f = match f_shift {
                Some(s) if v.is_finite() => v - s,
                _ => v,
            };
            (f, gr)
        };
        let out = lbfgs::minimize(&mut fg_scaled, &u0, &u_bounds, opts);
        let x_phys: Vec<f64> = (0..n_loc)
            .map(|i| (out.x[i] * scales[i]).clamp(bounds[i].0, bounds[i].1))
            .collect();
        (x_phys, out)
    }
}

/// Run L-BFGS-B followed by the `REV-19` Gauss-Newton diagonal curvature-rescaling retry (using
/// the same `opts` and `f_shift`, and gated on `max_ratio > 10.0` so Phase 1's iteration-limit
/// stop never triggers an unnecessary retry on well-scaled models, `PROP-01`).
fn run_lbfgs_with_rev19_retry(
    bounds: &[(f64, f64)],
    eval: &mut SerialModelEval<'_>,
    start_x: &[f64],
    scales: &[f64],
    opts: &lbfgs::Options,
    f_shift: Option<f64>,
) -> (Vec<f64>, lbfgs::Outcome) {
    let model = eval.model;
    let free = eval.free;
    let (mut x, mut res) = run_lbfgs_scaled(eval, start_x, bounds, scales, opts, f_shift);
    if res.f.is_finite() {
        let (raw_f, g_phys) = if scales.iter().all(|&s| s == 1.0) {
            let rf = match f_shift {
                Some(s) => res.f + s,
                None => res.f,
            };
            (rf, res.gradient.clone())
        } else {
            eval.eval_fg(&x)
        };
        let diag = crate::krylov::hessian_diag(model, eval.expand(&x));
        let lbfgs_ok = res.message.starts_with("CONVERGENCE")
            && is_stationary_diagonal_edm(model, free, &x, &g_phys, bounds, raw_f, &diag);
        if !lbfgs_ok {
            let curv_scales: Vec<f64> = free
                .iter()
                .enumerate()
                .map(|(k, &idx)| {
                    let d = diag[idx];
                    if d.is_finite() && d > 0.0 {
                        let s = (1.0 / d.sqrt()).clamp(1e-15, 1e15);
                        if (0.05..=20.0).contains(&s) {
                            1.0
                        } else {
                            s
                        }
                    } else {
                        scales[k]
                    }
                })
                .collect();
            let max_ratio = curv_scales
                .iter()
                .zip(scales)
                .map(|(&a, &b)| (a / b).max(b / a))
                .fold(1.0_f64, f64::max);
            if max_ratio > 10.0 {
                let (x2, res2) = run_lbfgs_scaled(eval, &x, bounds, &curv_scales, opts, f_shift);
                if res2.f.is_finite() && res2.f <= res.f {
                    x = x2;
                    res = res2;
                }
            }
        }
    }
    (x, res)
}

/// Solve the active-set Newton linear system `H_move * s = g_move` using diagonally equilibrated
/// Cholesky (falling back to LU when ill-conditioned or indefinite), returning `(s, edm)`.
fn solve_newton_system(
    h_move: &DMatrix<f64>,
    g_move: &DVector<f64>,
) -> (Option<DVector<f64>>, Option<f64>) {
    let m = g_move.len();
    let solved = if m == 0 {
        Some(DVector::zeros(0))
    } else if !h_move.iter().all(|v| v.is_finite()) || !g_move.iter().all(|v| v.is_finite()) {
        None
    } else if let Some((d, h_eq)) = equilibrate_spd(h_move) {
        if let Some(chol) = h_eq.cholesky() {
            let l = chol.l();
            let well_cond = (0..m).all(|r| l[(r, r)].is_finite() && l[(r, r)] > 1e-12);
            if well_cond {
                let g_eq = DVector::from_fn(m, |r, _| d[r] * g_move[r]);
                let s_eq = chol.solve(&g_eq);
                Some(DVector::from_fn(m, |r, _| d[r] * s_eq[r]))
            } else {
                h_move.clone().lu().solve(g_move)
            }
        } else {
            h_move.clone().lu().solve(g_move)
        }
    } else {
        h_move.clone().lu().solve(g_move)
    };
    let raw_edm = solved.as_ref().map(|sm| 0.5 * g_move.dot(sm));
    (solved, raw_edm)
}

/// Recompute EDM `0.5 * g_move^T H_move^-1 g_move` consistent with `h` (`PROP-01`).
fn compute_newton_edm(h: &DMatrix<f64>, x: &[f64], grad: &[f64], bounds: &[(f64, f64)]) -> f64 {
    let n = x.len();
    if h.nrows() != n
        || h.ncols() != n
        || grad.len() != n
        || !h.iter().all(|v| v.is_finite())
        || !grad.iter().all(|v| v.is_finite())
    {
        return f64::INFINITY;
    }
    let held = held_at_bound(x, grad, bounds);
    let moving: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
    let g_move = DVector::from_fn(moving.len(), |r, _| grad[moving[r]]);
    let h_move = submatrix(h, &held.iter().map(|b| !b).collect::<Vec<_>>());
    match solve_newton_system(&h_move, &g_move).1 {
        Some(e) if e.is_finite() => e,
        _ => f64::INFINITY,
    }
}

/// Output of one guarded Newton polishing loop.
struct NewtonLoopOutcome {
    x: Vec<f64>,
    h: DMatrix<f64>,
    h_stale: bool,
    h_is_fd: bool,
    edm: f64,
    steps: usize,
}

/// Run guarded Newton polishing with either guarded exact search Hessians (`exact_hessian` when
/// finite and symmetric within `1e-8 * max_diag`, falling back to `hessian_model`) or FD
/// `hessian_model`, preserving active-set bounds, shifted-Hessian saddle escape, and backtracking
/// (`PROP-01`).
#[allow(clippy::too_many_arguments)]
fn run_newton_loop(
    model: &Model,
    base_full: &[f64],
    free: &[usize],
    fixed_indices: &[usize],
    bounds: &[(f64, f64)],
    eval: &mut SerialModelEval<'_>,
    mut x: Vec<f64>,
    caller_tolerance: f64,
    polish_tolerance: f64,
    max_newton: usize,
    allow_exact_search_hessian: bool,
    log: &dyn Fn(&str),
) -> NewtonLoopOutcome {
    let n = x.len();
    // NumPy's clip: a NaN stays NaN
    let clip = |v: Vec<f64>| -> Vec<f64> {
        v.iter()
            .zip(bounds)
            .map(|(&v, &(lo, hi))| {
                if v < lo {
                    lo
                } else if v > hi {
                    hi
                } else {
                    v
                }
            })
            .collect()
    };
    let mut edm = f64::INFINITY;
    let mut h = DMatrix::zeros(n, n);
    let mut h_stale = true;
    let mut h_is_fd = false;
    let mut steps = 0;

    if eval.eval_fg(&x).0.is_finite() {
        for it in 0..max_newton {
            steps = it + 1;
            let (f_old, gr) = eval.eval_fg(&x);
            if !f_old.is_finite() || gr.iter().any(|c| !c.is_finite()) {
                break;
            }
            if allow_exact_search_hessian {
                let ex = crate::krylov::exact_hessian(model, eval.expand(&x), fixed_indices);
                debug_assert_eq!(ex.free_indices, free);
                let max_diag = (0..n)
                    .map(|i| ex.matrix[(i, i)].abs())
                    .fold(1.0_f64, f64::max);
                if ex.is_finite() && max_diag.is_finite() && ex.max_asymmetry <= 1e-8 * max_diag {
                    h = ex.matrix;
                    h_is_fd = false;
                } else {
                    h = hessian_model(model, base_full, free, &x, 1e-5, Some(bounds));
                    h_is_fd = true;
                }
            } else {
                h = hessian_model(model, base_full, free, &x, 1e-5, Some(bounds));
                h_is_fd = true;
            }
            h_stale = false;

            let held = held_at_bound(&x, &gr, bounds);
            let moving: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
            let g_old_inf = moving.iter().map(|&i| gr[i].abs()).fold(0.0_f64, f64::max);
            let g_move = DVector::from_fn(moving.len(), |r, _| gr[moving[r]]);
            let h_move = submatrix(&h, &held.iter().map(|b| !b).collect::<Vec<_>>());
            let (solved, raw_edm) = solve_newton_system(&h_move, &g_move);
            let step_move = match (solved, raw_edm) {
                (Some(sm), Some(e)) if e.is_finite() && e >= 0.0 => {
                    edm = e;
                    let grad_polished = polish_tolerance >= caller_tolerance || g_old_inf <= 1e-10;
                    if edm < polish_tolerance && grad_polished {
                        break;
                    }
                    sm
                }
                (_, opt_e) => {
                    // Saddle (edm < 0) or singular/indefinite Hessian: take a diagonally-equilibrated
                    // shifted-Hessian descent step rather than breaking early on negative EDM.
                    edm = opt_e.unwrap_or(f64::INFINITY);
                    let m_len = moving.len();
                    let d_eq: Vec<f64> = (0..m_len)
                        .map(|r| {
                            let diag = h_move[(r, r)].abs();
                            if diag.is_finite() && diag > 0.0 {
                                1.0 / diag.sqrt()
                            } else {
                                1.0
                            }
                        })
                        .collect();
                    let sym_eq = DMatrix::from_fn(m_len, m_len, |r, c| {
                        0.5 * (h_move[(r, c)] + h_move[(c, r)]) * d_eq[r] * d_eq[c]
                    });
                    let eig = sym_eq.symmetric_eigen();
                    let min_ev = eig
                        .eigenvalues
                        .iter()
                        .copied()
                        .fold(f64::INFINITY, f64::min);
                    let max_ev = eig
                        .eigenvalues
                        .iter()
                        .copied()
                        .fold(0.0_f64, |a, b| a.max(b.abs()));
                    if !min_ev.is_finite() || !max_ev.is_finite() {
                        log("  Newton: singular Hessian, stopping");
                        break;
                    }
                    if g_move.norm() > 0.0 {
                        let g_eq = DVector::from_fn(m_len, |r, _| d_eq[r] * g_move[r]);
                        let shift = if min_ev <= 0.0 {
                            (-min_ev) + 1e-3 * max_ev.max(1.0)
                        } else {
                            1e-3 * max_ev.max(1.0)
                        };
                        let mut sm_eq = DVector::zeros(m_len);
                        for j in 0..m_len {
                            let q = eig.eigenvectors.column(j);
                            let coeff = q.dot(&g_eq) / (eig.eigenvalues[j] + shift);
                            sm_eq += q * coeff;
                        }
                        DVector::from_fn(m_len, |r, _| d_eq[r] * sm_eq[r])
                    } else if min_ev < 0.0 {
                        // Exact stationary saddle (grad == 0, negative curvature): escape along min eigenvector.
                        let min_j = eig
                            .eigenvalues
                            .iter()
                            .enumerate()
                            .min_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(j, _)| j)
                            .unwrap_or(0);
                        let q = eig.eigenvectors.column(min_j);
                        let q_phys = DVector::from_fn(m_len, |r, _| d_eq[r] * q[r]);
                        let mut sp = vec![0.0; n];
                        let mut sm_v = vec![0.0; n];
                        for (r, &i) in moving.iter().enumerate() {
                            sp[i] = 1e-3 * q_phys[r];
                            sm_v[i] = -1e-3 * q_phys[r];
                        }
                        let fp = eval
                            .eval_fg(&clip((0..n).map(|i| x[i] - sp[i]).collect()))
                            .0;
                        let fm = eval
                            .eval_fg(&clip((0..n).map(|i| x[i] - sm_v[i]).collect()))
                            .0;
                        let sign = if fm < fp { -1.0 } else { 1.0 };
                        q_phys * (sign * 1e-3)
                    } else {
                        log("  Newton: singular Hessian, stopping");
                        break;
                    }
                }
            };
            let mut step = vec![0.0; n];
            for (r, &i) in moving.iter().enumerate() {
                step[i] = step_move[r];
            }
            let caller_eff_tol = caller_tolerance.max(4.0 * f64::EPSILON * f_old.abs().max(1.0));
            let u_floor = 8.0 * f64::EPSILON * f_old.abs().max(1.0);
            let min_scale = if edm < caller_eff_tol { 0.25 } else { 1e-12 };
            let mut scale = 1.0;
            let mut new = clip((0..n).map(|i| x[i] - step[i]).collect());
            let (mut f_new, mut g_new) = eval.eval_fg(&new);
            let g_new_inf_full = moving
                .iter()
                .map(|&i| g_new[i].abs())
                .fold(0.0_f64, f64::max);
            let full_step_superlinear_at_floor = edm < caller_eff_tol
                && f_new.is_finite()
                && f_new <= f_old + u_floor
                && g_new_inf_full < 0.5 * g_old_inf;
            if !full_step_superlinear_at_floor {
                while (!f_new.is_finite() || f_new > f_old) && scale > min_scale {
                    // backtrack if a full step goes uphill or crosses a non-finite domain wall
                    scale /= 2.0;
                    new = clip((0..n).map(|i| x[i] - scale * step[i]).collect());
                    (f_new, g_new) = eval.eval_fg(&new);
                }
            }
            let g_new_inf = moving
                .iter()
                .map(|&i| g_new[i].abs())
                .fold(0.0_f64, f64::max);
            // Stop polishing immediately once we satisfy the caller's effective EDM tolerance and
            // hit the floating-point ULP floor of raw NLL without genuine superlinear gradient drop.
            let stalled_at_floor = edm < caller_eff_tol
                && f_new >= f_old
                && !(scale == 1.0 && g_new_inf < 0.5 * g_old_inf);
            if f_new.is_finite()
                && (f_new <= f_old || full_step_superlinear_at_floor)
                && new != x
                && !stalled_at_floor
            {
                x = new;
                h_stale = true;
                // Avoid computing a redundant exact search Hessian at the already-converged point
                // when we are about to assemble the final straddling FD Hessian anyway (`PROP-01`):
                // if `h` (still accurate to O(||step||)) already shows sub-ULP EDM AND tight gradient
                // norm (`<= 1e-10`) at the new point, exit straight into final FD Hessian + EDM.
                if allow_exact_search_hessian {
                    let est_edm = compute_newton_edm(&h, &x, &g_new, bounds);
                    let sub_ulp_tol = polish_tolerance
                        .max(0.25 * f64::EPSILON * f_new.abs().max(1.0))
                        .min(caller_eff_tol);
                    if est_edm.is_finite()
                        && est_edm >= 0.0
                        && est_edm < sub_ulp_tol
                        && g_new_inf <= 1e-10
                    {
                        edm = est_edm;
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    NewtonLoopOutcome {
        x,
        h,
        h_stale,
        h_is_fd,
        edm,
        steps,
    }
}

/// Format a concise human-readable warning when one or more non-smooth interior likelihood kink
/// sites lie within the finite-difference Hessian step (`1e-5`) of the optimum (`PROP-03`).
///
/// `KinkKind::ActiveBound` entries are retained in [`FitResult::kink_sites`] for programmatic
/// inspection, while active parameter bounds are already reported via [`FitResult::at_bound`] and
/// masked by `held_at_bound` during covariance inversion.
fn format_kink_warning(kink_sites: &[KinkSite]) -> Option<String> {
    let non_bound: Vec<&KinkSite> = kink_sites
        .iter()
        .filter(|s| s.kind != crate::model::KinkKind::ActiveBound)
        .collect();
    if non_bound.is_empty() {
        return None;
    }
    let preview: Vec<String> = non_bound
        .iter()
        .take(3)
        .map(|s| format!("{} ({:?})", s.name, s.kind))
        .collect();
    let suffix = if non_bound.len() > 3 {
        format!(" (+{} more)", non_bound.len() - 3)
    } else {
        String::new()
    };
    Some(format!(
        "likelihood kink within FD step (1e-5) at {}{suffix}; reported covariance uses straddling FD Hessian",
        preview.join(", ")
    ))
}

/// Typed variant of [`minimize`] returning [`EngineError::InvalidArgument`] on bad inputs (`ARCH-04`).
pub fn minimize_typed(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    metric: Option<&Metric>,
) -> EngineResult<MinimizeResult> {
    let ResolvedFixed {
        overridden,
        held,
        free,
    } = resolve_fixed_and_bb(model, fixed)?;
    let active_model = overridden.as_ref().unwrap_or(model);
    let n_params = active_model.names.len();

    let raw_full = match start {
        Some(s) => {
            if s.len() != n_params {
                return Err(EngineError::invalid_argument(
                    "minimize",
                    format!(
                        "start length ({}) does not match model ({n_params})",
                        s.len()
                    ),
                ));
            }
            s.to_vec()
        }
        None => active_model.initial.clone(),
    };

    let fixed_updates: Vec<(usize, f64)> = if start.is_some() {
        held.iter()
            .copied()
            .filter(|&(idx, val)| (val - raw_full[idx]).abs() > 0.0)
            .collect()
    } else {
        Vec::new()
    };

    let mut full = raw_full.clone();
    for &(idx, val) in &held {
        full[idx] = val;
    }

    if free.is_empty() {
        let nll = active_model.nll(&full);
        return Ok(MinimizeResult {
            warnings: active_model.warnings(&full),
            point: full,
            nll,
            evaluations: 1,
            converged: nll.is_finite(),
            at_bound: Vec::new(),
        });
    }

    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| active_model.bounds[i]).collect();
    for (k, &idx) in free.iter().enumerate() {
        full[idx] = full[idx].clamp(bounds[k].0, bounds[k].1);
    }

    // First-order profile tangent warm-start (accepted only when strictly improving value-only NLL).
    if let (Some(start_pt), Some(m)) = (start, metric) {
        if !fixed_updates.is_empty() {
            if let Some(pred_full) = m.predict_warm_start(start_pt, &fixed_updates, &free, &bounds)
            {
                let mut warm_scratch = active_model.new_scratch();
                let nll_raw = active_model.nll_with_scratch(&full, &mut warm_scratch);
                let nll_pred = active_model.nll_with_scratch(&pred_full, &mut warm_scratch);
                if nll_pred.is_finite() && (!nll_raw.is_finite() || nll_pred < nll_raw) {
                    full = pred_full;
                }
            }
        }
    }

    let mut eval = SerialModelEval::new(active_model, &full, &free);
    let mut x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if !eval.eval_f(&x0).is_finite() {
        let mut alt_x0 = x0.clone();
        for (k, &idx) in free.iter().enumerate() {
            if active_model.pois.contains(&idx) {
                let (lo, hi) = bounds[k];
                alt_x0[k] = 0.0_f64.clamp(lo, hi);
            }
        }
        if eval.eval_f(&alt_x0).is_finite() {
            x0 = alt_x0;
        } else {
            let poi_idx = active_model.primary_poi();
            if let Some(pos) = free.iter().position(|&i| i == poi_idx) {
                let (lo, hi) = bounds[pos];
                for candidate in [1.0_f64, 0.5, 2.0, 10.0, 0.1] {
                    alt_x0[pos] = candidate.clamp(lo, hi);
                    if eval.eval_f(&alt_x0).is_finite() {
                        x0 = alt_x0;
                        break;
                    }
                }
            }
        }
    }

    let mut total_evals: usize = 0;
    let sub_h = metric.and_then(|m| m.sub_hessian(&free));

    let (mut best_x, mut best_f, mut best_g, mut converged) = if let Some(ref h_sub) = sub_h {
        let precond_opts = lbfgs::Options {
            max_evaluations: 120,
            ..lbfgs::Options::default()
        };
        let out = lbfgs::minimize_preconditioned(
            &mut |p: &[f64]| eval.eval_fg(p),
            &x0,
            &bounds,
            &precond_opts,
            h_sub,
        );
        total_evals += out.evaluations;
        // Scale-invariant EDM + flat-subspace stationarity is NECESSARY for convergence (`REV-19`).
        let ok = out.f.is_finite()
            && out.message.starts_with("CONVERGENCE")
            && is_stationary_with_hessian(
                active_model,
                &free,
                h_sub,
                &out.x,
                &out.gradient,
                &bounds,
                out.f,
            );

        let mut cur_x = out.x;
        let mut cur_f = out.f;
        let mut cur_g = out.gradient;
        let mut cur_ok = ok;

        // Step 4 refresh: if preconditioned L-BFGS-B did not satisfy scale-invariant EDM
        // convergence (e.g. Hessian drifted far from global fit, stopped early on ftol/gtol on a
        // badly scaled coordinate, or hit the 120-eval cap), refresh the local exact HVP Hessian
        // at `cur_x` and retry once before considering a full Newton `fit()` fallback.
        if !cur_ok && cur_f.is_finite() {
            let cur_pt = eval.expand(&cur_x).to_vec();
            if let Some(local_metric) = Metric::from_model(active_model, &cur_pt, fixed) {
                if let Some(local_h) = local_metric.sub_hessian(&free) {
                    if is_stationary_with_hessian(
                        active_model,
                        &free,
                        &local_h,
                        &cur_x,
                        &cur_g,
                        &bounds,
                        cur_f,
                    ) {
                        cur_ok = true;
                    } else {
                        let out2 = lbfgs::minimize_preconditioned(
                            &mut |p: &[f64]| eval.eval_fg(p),
                            &cur_x,
                            &bounds,
                            &precond_opts,
                            &local_h,
                        );
                        total_evals += out2.evaluations;
                        if out2.f.is_finite() && out2.f <= cur_f {
                            cur_ok = out2.message.starts_with("CONVERGENCE")
                                && is_stationary_with_hessian(
                                    active_model,
                                    &free,
                                    &local_h,
                                    &out2.x,
                                    &out2.gradient,
                                    &bounds,
                                    out2.f,
                                );
                            cur_x = out2.x;
                            cur_f = out2.f;
                            cur_g = out2.gradient;
                        }
                    }
                }
            }
        }
        (cur_x, cur_f, cur_g, cur_ok)
    } else {
        let lbfgs_scales = compute_lbfgs_scales(active_model, &free, &x0, &bounds);
        let default_opts = lbfgs::Options::default();
        let (mut x_cur, mut out) =
            run_lbfgs_scaled(&mut eval, &x0, &bounds, &lbfgs_scales, &default_opts, None);
        let mut active_scales = lbfgs_scales.clone();
        total_evals += out.evaluations;

        let mut g_phys = if active_scales.iter().all(|&s| s == 1.0) {
            out.gradient.clone()
        } else {
            eval.eval_fg(&x_cur).1
        };
        let mut diag = if out.f.is_finite() {
            crate::krylov::hessian_diag(active_model, eval.expand(&x_cur))
        } else {
            Vec::new()
        };
        // Scale-invariant diagonal EDM is NECESSARY (never accept on absolute `pg <= 1e-5`, `REV-19`).
        let mut ok = out.f.is_finite()
            && out.message.starts_with("CONVERGENCE")
            && is_stationary_diagonal_edm(
                active_model,
                &free,
                &x_cur,
                &g_phys,
                &bounds,
                out.f,
                &diag,
            );

        // If L-BFGS stopped early (whether ABNORMAL/STOP or premature ftol/gtol with high EDM on
        // a badly scaled coordinate), rescale by local diagonal curvature `1 / sqrt(H_kk)` and retry.
        if !ok && out.f.is_finite() {
            let curv_scales: Vec<f64> = free
                .iter()
                .enumerate()
                .map(|(k, &idx)| {
                    let d = diag.get(idx).copied().unwrap_or(f64::NAN);
                    if d.is_finite() && d > 0.0 {
                        let s = (1.0 / d.sqrt()).clamp(1e-15, 1e15);
                        if (0.05..=20.0).contains(&s) {
                            1.0
                        } else {
                            s
                        }
                    } else {
                        active_scales[k]
                    }
                })
                .collect();
            let max_ratio = curv_scales
                .iter()
                .zip(&active_scales)
                .map(|(&a, &b)| (a / b).max(b / a))
                .fold(1.0_f64, f64::max);
            if max_ratio > 10.0 {
                let (x2, out2) = run_lbfgs_scaled(
                    &mut eval,
                    &x_cur,
                    &bounds,
                    &curv_scales,
                    &default_opts,
                    None,
                );
                total_evals += out2.evaluations;
                if out2.f.is_finite() && out2.f <= out.f {
                    x_cur = x2;
                    out = out2;
                    active_scales = curv_scales;
                    g_phys = if active_scales.iter().all(|&s| s == 1.0) {
                        out.gradient.clone()
                    } else {
                        eval.eval_fg(&x_cur).1
                    };
                    diag = crate::krylov::hessian_diag(active_model, eval.expand(&x_cur));
                    ok = out.f.is_finite()
                        && out.message.starts_with("CONVERGENCE")
                        && is_stationary_diagonal_edm(
                            active_model,
                            &free,
                            &x_cur,
                            &g_phys,
                            &bounds,
                            out.f,
                            &diag,
                        );
                }
            }
        }
        (x_cur, out.f, g_phys, ok)
    };

    // Final safety net: if still not cleanly converged, fall back to full Newton `fit()` so
    // `minimize()` can never return a worse solution than `fit()`.
    let mut point = eval.expand(&best_x).to_vec();
    if !converged {
        if let Ok(fb) = fit(model, fixed, Some(&point), &crate::quiet) {
            if fb.nll.is_finite() && (!best_f.is_finite() || fb.nll <= best_f + 1e-12) {
                point = fb.point;
                best_f = fb.nll;
                best_x = free.iter().map(|&i| point[i]).collect();
                best_g = eval.eval_fg(&best_x).1;
                converged = fb.converged;
            }
        }
    }

    let held_final = held_at_bound(&best_x, &best_g, &bounds);
    let at_bound: Vec<usize> = (0..free.len())
        .filter(|&i| held_final[i])
        .map(|i| free[i])
        .collect();
    let warnings = active_model.warnings(&point);

    Ok(MinimizeResult {
        point,
        nll: best_f,
        evaluations: total_evals,
        converged,
        at_bound,
        warnings,
    })
}

/// Strict typed minimization returning [`EngineError::NonFinite`] or
/// [`EngineError::NonConvergence`] whenever [`minimize_typed`] does not converge to a finite point.
pub fn minimize_checked_typed(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    metric: Option<&Metric>,
) -> EngineResult<MinimizeResult> {
    let res = minimize_typed(model, fixed, start, metric)?;
    res.check_status()?;
    Ok(res)
}

/// Fit `model` with the parameters in `fixed` held at their values, from `start` (a full parameter vector; the
/// model's initial values if `None`). Every step is reported through `log`.
pub fn fit(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    fit_with(model, fixed, start, 1e-6, 50, log)
}

/// Strict typed variant of [`fit`] that also converts non-finite NLL, singular Hessian, or
/// non-convergence into [`EngineError::NonFinite`], [`EngineError::SingularHessian`], or
/// [`EngineError::NonConvergence`] (`ARCH-04`).
pub fn fit_checked_typed(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    let res = fit(model, fixed, start, log)?;
    res.check_status()?;
    Ok(res)
}

/// `fit` with its EDM tolerance and the most Newton steps it takes.
pub fn fit_with(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    tolerance: f64,
    max_newton: usize,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(EngineError::invalid_argument(
            "fit",
            format!("EDM tolerance must be finite and > 0, got {tolerance}"),
        ));
    }
    let t0 = Instant::now();
    let ResolvedFixed {
        overridden,
        held,
        free,
    } = resolve_fixed_and_bb(model, fixed)?;
    let model = overridden.as_ref().unwrap_or(model);
    let mut full = match start {
        Some(s) => {
            if s.len() != model.names.len() {
                return Err(EngineError::invalid_argument(
                    "fit",
                    format!(
                        "start length ({}) does not match model ({})",
                        s.len(),
                        model.names.len()
                    ),
                ));
            }
            s.to_vec()
        }
        None => model.initial.clone(),
    };
    for &(idx, value) in &held {
        full[idx] = value;
    }
    let names: Vec<String> = free.iter().map(|&i| model.names[i].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();

    let fixed_text: Vec<String> = held
        .iter()
        .map(|&(k, v)| format!("{}={}", model.names[k], g(v, 6)))
        .collect();
    log(&format!(
        "fit: {} free parameters, {} fixed ({})",
        names.len(),
        held.len(),
        fixed_text.join(", ")
    ));
    let mut eval = SerialModelEval::new(model, &full, &free);
    let mut x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if x0.is_empty() {
        // nothing to fit: the NLL at the given point
        let nll = eval.eval_fg(&x0).0;
        let mut kink_sites = model.kink_report(&full, 1e-5);
        kink_sites.retain(|site| site.param_index.is_none());
        let mut warnings = model.warnings(&full);
        if let Some(kink_warn) = format_kink_warning(&kink_sites) {
            warnings.push(kink_warn);
        }
        return Ok(FitResult {
            names,
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            nll,
            edm: 0.0,
            converged: nll.is_finite(),
            message: if nll.is_finite() {
                "converged (no free parameters)".into()
            } else {
                "NLL is not finite".into()
            },
            seconds: t0.elapsed().as_secs_f64(),
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings,
            point: full.clone(),
            at_bound: Vec::new(),
            hessian_method: HessianMethod::FdStraddle,
            kink_sites,
        });
    }
    // If the clamped starting point lies outside the finite Poisson domain (e.g. a negative POI start
    // that drives a bin yield <= 0), try starting free POIs at 0 (clamped to bounds) before giving up.
    let x0_clamped: Vec<f64> = x0
        .iter()
        .zip(&bounds)
        .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
        .collect();
    let mut f0_raw = eval.eval_fg(&x0_clamped).0;
    if !f0_raw.is_finite() {
        let mut alt_x0 = x0_clamped;
        for (k, &idx) in free.iter().enumerate() {
            if model.pois.contains(&idx) {
                let (lo, hi) = bounds[k];
                alt_x0[k] = 0.0_f64.clamp(lo, hi);
            }
        }
        let f_alt = eval.eval_fg(&alt_x0).0;
        if f_alt.is_finite() {
            x0 = alt_x0;
            f0_raw = f_alt;
        }
    }

    let fixed_indices: Vec<usize> = held.iter().map(|&(idx, _)| idx).collect();
    let lbfgs_scales = compute_lbfgs_scales(model, &free, &x0, &bounds);
    // Gate coarse two-phase L-BFGS + guarded exact-Hessian Newton on `max_newton >= 5` and
    // `8 <= free.len() <= 400`: below 8 parameters L-BFGS (`memory = 10`) already acts as full
    // BFGS in microseconds (faster than building an extra search Hessian), and above 400 dense
    // Hessian assembly is skipped in favor of full-budget L-BFGS / `fit_krylov` (`PROP-01`).
    let use_two_phase = max_newton >= 5 && (8..=400).contains(&free.len());

    let (x, mut h, mut h_stale, mut h_is_fd, mut edm, steps) = if use_two_phase {
        // PROP-01 Phase 1: coarse L-BFGS-B with offset-independent `ftol` (constant shift applied
        // strictly inside the L-BFGS objective; `FitResult::nll` remains raw).
        let phase1_opts = lbfgs::Options {
            ftol: 1e-7,
            max_iterations: 30,
            ..lbfgs::Options::default()
        };
        let f_sat = model.saturated_nll_offset();
        let f_ref = f_sat
            .is_finite()
            .then_some(f_sat)
            .or_else(|| f0_raw.is_finite().then_some(f0_raw));
        let (x_p1, res_p1) =
            run_lbfgs_with_rev19_retry(&bounds, &mut eval, &x0, &lbfgs_scales, &phase1_opts, f_ref);
        let raw_p1 = match f_ref {
            Some(s) if res_p1.f.is_finite() => res_p1.f + s,
            _ => res_p1.f,
        };
        log(&format!(
            "  L-BFGS-B (phase 1): {} iterations, NLL {:.6}, {}",
            res_p1.iterations, raw_p1, res_p1.message
        ));

        // PROP-01 Phase 2: guarded exact-Hessian Newton polishing (automatically falls back to FD
        // on any non-finite or asymmetric exact Hessian). Polish to `min(tolerance, 1e-14)` inside
        // the quadratic basin so parameter accuracy matches tight full-budget L-BFGS (`gtol=1e-9`)
        // and nonlinear flat manifolds (e.g. `k1*k2 = const`) drive residual gradient noise below
        // the `EXT-16` degeneracy detector; acceptance still uses the caller's `tolerance`.
        let phase2_polish_tol = tolerance.min(1e-14);
        let mut p2 = run_newton_loop(
            model,
            &full,
            &free,
            &fixed_indices,
            &bounds,
            &mut eval,
            x_p1,
            tolerance,
            phase2_polish_tol,
            max_newton,
            true,
            log,
        );

        let (f_cur, g_cur) = eval.eval_fg(&p2.x);
        let eff_tol_cur = tolerance.max(4.0 * f64::EPSILON * f_cur.abs().max(1.0));
        // If Phase 2 Newton converged using exact search Hessians, assemble the final straddling FD
        // Hessian now and recompute EDM consistently before deciding whether fallback is needed.
        if f_cur.is_finite()
            && p2.edm.is_finite()
            && p2.edm >= 0.0
            && p2.edm < eff_tol_cur
            && (p2.h_stale || !p2.h_is_fd)
        {
            p2.h = hessian_model(model, &full, &free, &p2.x, 1e-5, Some(&bounds));
            p2.h_stale = false;
            p2.h_is_fd = true;
            p2.edm = compute_newton_edm(&p2.h, &p2.x, &g_cur, &bounds);
        }

        let phase2_converged =
            f_cur.is_finite() && p2.edm.is_finite() && p2.edm >= 0.0 && p2.edm < eff_tol_cur;
        if phase2_converged {
            (p2.x, p2.h, p2.h_stale, p2.h_is_fd, p2.edm, p2.steps)
        } else {
            // Clean fallback to full-budget raw L-BFGS-B + FD Newton from the best point found so far.
            let (fb_start, fb_best_f) =
                if f_cur.is_finite() && (!f0_raw.is_finite() || f_cur <= f0_raw) {
                    (p2.x, f_cur)
                } else {
                    (x0.clone(), f0_raw)
                };
            let fb_scales = compute_lbfgs_scales(model, &free, &fb_start, &bounds);
            let default_opts = lbfgs::Options::default();
            let (x_fb_lbfgs, res_fb) = run_lbfgs_with_rev19_retry(
                &bounds,
                &mut eval,
                &fb_start,
                &fb_scales,
                &default_opts,
                None,
            );
            log(&format!(
                "  L-BFGS-B (fallback): {} iterations, NLL {:.6}, {}",
                res_fb.iterations, res_fb.f, res_fb.message
            ));
            let newton_start =
                if res_fb.f.is_finite() && (!fb_best_f.is_finite() || res_fb.f <= fb_best_f) {
                    x_fb_lbfgs
                } else {
                    fb_start
                };
            let fb_n = run_newton_loop(
                model,
                &full,
                &free,
                &fixed_indices,
                &bounds,
                &mut eval,
                newton_start,
                tolerance,
                tolerance,
                max_newton,
                false,
                log,
            );
            (
                fb_n.x,
                fb_n.h,
                fb_n.h_stale,
                fb_n.h_is_fd,
                fb_n.edm,
                p2.steps + fb_n.steps,
            )
        }
    } else {
        let default_opts = lbfgs::Options::default();
        let (x_lbfgs, res) =
            run_lbfgs_with_rev19_retry(&bounds, &mut eval, &x0, &lbfgs_scales, &default_opts, None);
        log(&format!(
            "  L-BFGS-B: {} iterations, NLL {:.6}, {}",
            res.iterations, res.f, res.message
        ));
        let n_out = run_newton_loop(
            model,
            &full,
            &free,
            &fixed_indices,
            &bounds,
            &mut eval,
            x_lbfgs,
            tolerance,
            tolerance,
            max_newton,
            false,
            log,
        );
        (
            n_out.x,
            n_out.h,
            n_out.h_stale,
            n_out.h_is_fd,
            n_out.edm,
            n_out.steps,
        )
    };

    // One raw evaluation at the final optimum guarantees `FitResult::nll` is strictly unshifted.
    let (nll, final_grad) = eval.eval_fg(&x);
    // Reported covariances ALWAYS use straddling finite differences (`HessianMethod::FdStraddle`);
    // skip recomputation iff the last Newton iteration already computed FD `h` at this exact `x`.
    if (h_stale || !h_is_fd) && nll.is_finite() {
        h = hessian_model(model, &full, &free, &x, 1e-5, Some(&bounds));
        h_stale = false;
        h_is_fd = true;
        edm = compute_newton_edm(&h, &x, &final_grad, &bounds);
    }
    let _ = (h_stale, h_is_fd);
    log(&format!("  Newton: {steps} step(s), EDM {}", g(edm, 3)));

    let point = eval.expand(&x).to_vec();
    // Eigenvalues ascending (of the full free-parameter Hessian, for diagnostics), plus
    // consistent free-block (`!held`) positive-definiteness and covariance (`EXT-16` / `EXT-26`).
    let (eigenvalues, eigenvectors, smallest, free_is_pd, covariance, errors, at_bound) =
        compute_covariance_from_hessian(
            model,
            &point,
            &free,
            &names,
            &x,
            &final_grad,
            &bounds,
            nll,
            &h,
        );

    let eff_tol = tolerance.max(4.0 * f64::EPSILON * nll.abs().max(1.0));
    let converged = nll.is_finite() && edm.is_finite() && edm >= 0.0 && edm < eff_tol && free_is_pd;
    let mut message = if converged {
        "converged".to_string()
    } else if !nll.is_finite() {
        "NLL is not finite".to_string()
    } else if !free_is_pd {
        "Hessian not positive definite".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }
    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  {message}; NLL {nll:.6}; smallest Hessian eigenvalue {}; {seconds:.1} s",
        g(smallest, 3)
    ));
    let mut kink_sites = model.kink_report(&point, 1e-5);
    kink_sites.retain(|site| site.param_index.is_none_or(|idx| free.contains(&idx)));
    let mut warnings = model.warnings(&point);
    if let Some(kink_warn) = format_kink_warning(&kink_sites) {
        warnings.push(kink_warn);
    }
    for w in &warnings {
        log(&format!("  WARNING: {w}"));
    }
    if !warnings.is_empty() && !converged && smallest <= 0.0 {
        message += " (at a likelihood kink, see warnings)";
    }
    Ok(FitResult {
        names,
        values: x,
        errors,
        covariance,
        nll,
        edm,
        converged,
        message,
        seconds,
        eigenvalues,
        eigenvectors,
        warnings,
        point,
        at_bound,
        hessian_method: HessianMethod::FdStraddle,
        kink_sites,
    })
}
