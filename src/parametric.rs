//! Unbinned 1D/2D/3D extended maximum likelihood, binned parametric channels (`RooParametricShapeBinPdf`),
//! and simultaneous hybrid likelihood engine (`G2.04`–`G2.05`).
//!
//! Built directly on top of [`crate::pdfs`] (19 pure-Rust differentiable CMS analytic PDFs and combinators),
//! [`crate::lbfgs`], [`crate::fit`], [`crate::model`], and [`crate::stats`], with `#![forbid(unsafe_code)]`,
//! exact analytic gradients, precomputed per-component normalizations, deterministic `rayon` parallelization
//! for large datasets (`num_events >= 2048`), RooFit-compatible `SumW2Error(true)` and Huber–White sandwich
//! covariances, Asimov & frequentist toy generation, and full `Significance`, `AsymptoticLimits`, 1D profile
//! scans, and 1D/2D/N-D `MultiDim` grid + singles interval drivers.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use statrs::function::gamma::{digamma, ln_gamma};

use crate::fit::{hessian_fg, FitResult, Rng};
use crate::lbfgs;
use crate::likelihood::{asymptotic_limits_generic, significance_generic};
use crate::model::{Constraint, FormulaConstraint, Model};
use crate::multidim::{chi2_pvalue, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::pdfs::combinators::dedup_features;
use crate::pdfs::special::graded_mesh_edges_params;
use crate::pdfs::{ParamRef, Pdf, PreparedPdf, PreparedScratch};
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::{Limits, LimitsOptions, Significance, SignificanceOptions};

/// Minimum event count in an unbinned channel to enable deterministic chunked `rayon` parallelization.
const PARALLEL_EVENT_THRESHOLD: usize = 2048;

/// Minimum chunk size for deterministic parallel reduction across unbinned events.
const PARALLEL_CHUNK_SIZE_MIN: usize = 512;

/// Maximum chunk size for deterministic parallel reduction across unbinned events.
const PARALLEL_CHUNK_SIZE_MAX: usize = 8192;

/// Target chunk count for large unbinned datasets.
///
/// The chunk size depends strictly on `n_events` (never on `rayon::current_num_threads()`),
/// guaranteeing bitwise-identical reductions across thread counts while keeping chunks coarse
/// enough to eliminate allocator and scheduling contention.
const PARALLEL_TARGET_CHUNKS: usize = 128;

#[inline]
fn deterministic_unbinned_chunk_size(n_events: usize) -> usize {
    (n_events / PARALLEL_TARGET_CHUNKS).clamp(PARALLEL_CHUNK_SIZE_MIN, PARALLEL_CHUNK_SIZE_MAX)
}

/// Positive half of the 8-point Gauss–Legendre rule `(node, weight)` on `[-1, 1]` for exact
/// high-order continuous Asimov dataset quadrature.
#[allow(clippy::excessive_precision)]
const GL8_HALF: [(f64, f64); 4] = [
    (0.183_434_642_495_649_80, 0.362_683_783_378_361_98),
    (0.525_532_409_916_328_99, 0.313_706_645_877_887_29),
    (0.796_666_477_413_626_74, 0.222_381_034_453_374_47),
    (0.960_289_856_497_536_23, 0.101_228_536_290_376_26),
];

// ============================================================================
// 1. Data Containers
// ============================================================================

/// Columnar (Structure-of-Arrays) unbinned event dataset supporting 1D, 2D, 3D, and arbitrary
/// multi-dimensional observables (including per-event conditional observables) with optional weights.
#[derive(Debug, Clone, PartialEq)]
pub struct UnbinnedDataset {
    /// Names of each observable column, in column index order (`0..columns.len()`).
    pub observable_names: Vec<String>,
    /// Columnar event coordinates: `columns[d].len() == num_events` for every observable `d`.
    pub columns: Vec<Vec<f64>>,
    /// Optional per-event weights (`weights.len() == num_events`); `None` means unit weight `1.0`.
    pub weights: Option<Vec<f64>>,
    /// Sum of event weights (`num_events as f64` when `weights` is `None`).
    pub sum_weights: f64,
}

impl UnbinnedDataset {
    /// Construct an unweighted 1D unbinned dataset from a single observable column.
    pub fn from_1d(observable_name: impl Into<String>, values: Vec<f64>) -> Result<Self, String> {
        let sum_weights = values.len() as f64;
        let ds = Self {
            observable_names: vec![observable_name.into()],
            columns: vec![values],
            weights: None,
            sum_weights,
        };
        ds.validate()?;
        Ok(ds)
    }

    /// Construct an unweighted multi-dimensional dataset from named observable columns.
    pub fn from_columns(
        observable_names: Vec<String>,
        columns: Vec<Vec<f64>>,
    ) -> Result<Self, String> {
        let n = columns.first().map_or(0, Vec::len);
        let ds = Self {
            observable_names,
            columns,
            weights: None,
            sum_weights: n as f64,
        };
        ds.validate()?;
        Ok(ds)
    }

    /// Attach per-event weights to this dataset and update `sum_weights`.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self, String> {
        let sum_w: f64 = weights.iter().copied().sum();
        self.weights = Some(weights);
        self.sum_weights = sum_w;
        self.validate()?;
        Ok(self)
    }

    /// Number of events in this dataset.
    #[inline]
    pub fn num_events(&self) -> usize {
        self.columns.first().map_or(0, Vec::len)
    }

    /// Number of observable columns in this dataset.
    #[inline]
    pub fn num_observables(&self) -> usize {
        self.columns.len()
    }

    /// Sum of squared weights $\sum_e w_e^2$ (equals `num_events as f64` when unweighted).
    pub fn sum_weights_sq(&self) -> f64 {
        match &self.weights {
            Some(ws) => ws.iter().map(|&w| w * w).sum(),
            None => self.num_events() as f64,
        }
    }

    /// Borrow columns as slice references suitable for [`Pdf::eval_log_norm_batch`].
    pub fn column_slices(&self) -> Vec<&[f64]> {
        self.columns.iter().map(Vec::as_slice).collect()
    }

    /// Validate structural invariants, finite coordinates, finite weights, and `sum_weights` consistency.
    pub fn validate(&self) -> Result<(), String> {
        if self.observable_names.is_empty() {
            return Err("UnbinnedDataset requires at least one observable".into());
        }
        if self.observable_names.len() != self.columns.len() {
            return Err(format!(
                "UnbinnedDataset observable_names length ({}) does not match columns length ({})",
                self.observable_names.len(),
                self.columns.len()
            ));
        }
        let n = self.num_events();
        for (d, col) in self.columns.iter().enumerate() {
            if col.len() != n {
                return Err(format!(
                    "UnbinnedDataset column {d} ('{}') length ({}) does not match column 0 length ({n})",
                    self.observable_names[d],
                    col.len()
                ));
            }
            for (e, &v) in col.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!(
                        "UnbinnedDataset column {d} ('{}') has non-finite value {v} at event {e}",
                        self.observable_names[d]
                    ));
                }
            }
        }
        if !self.sum_weights.is_finite() {
            return Err(format!(
                "UnbinnedDataset has non-finite sum_weights {}",
                self.sum_weights
            ));
        }
        if let Some(ws) = &self.weights {
            if ws.len() != n {
                return Err(format!(
                    "UnbinnedDataset weights length ({}) does not match event count ({n})",
                    ws.len()
                ));
            }
            let mut sum = 0.0_f64;
            for (e, &w) in ws.iter().enumerate() {
                if !w.is_finite() {
                    return Err(format!(
                        "UnbinnedDataset has non-finite weight {w} at event {e}"
                    ));
                }
                sum += w;
            }
            let tol = 1e-9 * (1.0 + sum.abs().max(self.sum_weights.abs()));
            if (sum - self.sum_weights).abs() > tol {
                return Err(format!(
                    "UnbinnedDataset sum_weights ({}) does not match sum of weights ({sum})",
                    self.sum_weights
                ));
            }
        } else {
            let expected = n as f64;
            if (self.sum_weights - expected).abs() > 1e-9 * (1.0 + expected) {
                return Err(format!(
                    "UnbinnedDataset unweighted sum_weights ({}) does not match event count ({n})",
                    self.sum_weights
                ));
            }
        }
        Ok(())
    }
}

/// Binned 1D dataset for [`ParametricChannel::BinnedParametric`] (`RooParametricShapeBinPdf` / `RooDataHist`),
/// supporting arbitrary variable bin edges and optional per-bin `sumw2`.
#[derive(Debug, Clone, PartialEq)]
pub struct BinnedParametricData {
    /// Observable name along the binned axis.
    pub observable_name: String,
    /// Strictly increasing bin edges (length `n_bins + 1`).
    pub bin_edges: Vec<f64>,
    /// Observed (possibly weighted) bin counts (length `n_bins`).
    pub counts: Vec<f64>,
    /// Optional per-bin sum of squared weights (length `n_bins`).
    pub sumw2: Option<Vec<f64>>,
}

impl BinnedParametricData {
    /// Construct and validate a binned parametric dataset with unweighted counts.
    pub fn new(
        observable_name: impl Into<String>,
        bin_edges: Vec<f64>,
        counts: Vec<f64>,
    ) -> Result<Self, String> {
        let data = Self {
            observable_name: observable_name.into(),
            bin_edges,
            counts,
            sumw2: None,
        };
        data.validate()?;
        Ok(data)
    }

    /// Attach per-bin sum-of-squared-weights to this binned dataset.
    pub fn with_sumw2(mut self, sumw2: Vec<f64>) -> Result<Self, String> {
        self.sumw2 = Some(sumw2);
        self.validate()?;
        Ok(self)
    }

    /// Number of bins.
    #[inline]
    pub fn num_bins(&self) -> usize {
        self.counts.len()
    }

    /// Total observed count across all bins.
    pub fn total_count(&self) -> f64 {
        self.counts.iter().copied().sum()
    }

    /// Validate bin edges, counts, and optional `sumw2`.
    pub fn validate(&self) -> Result<(), String> {
        if self.bin_edges.len() < 2 {
            return Err("BinnedParametricData requires at least 2 bin edges".into());
        }
        for w in self.bin_edges.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(format!(
                    "BinnedParametricData bin_edges must be finite and strictly increasing, got {}..{}",
                    w[0], w[1]
                ));
            }
        }
        let n_bins = self.bin_edges.len() - 1;
        if self.counts.len() != n_bins {
            return Err(format!(
                "BinnedParametricData counts length ({}) does not match bin count ({n_bins})",
                self.counts.len()
            ));
        }
        for (b, &c) in self.counts.iter().enumerate() {
            if !c.is_finite() || c < 0.0 {
                return Err(format!(
                    "BinnedParametricData bin {b} count must be finite >= 0, got {c}"
                ));
            }
        }
        if let Some(s2) = &self.sumw2 {
            if s2.len() != n_bins {
                return Err(format!(
                    "BinnedParametricData sumw2 length ({}) does not match bin count ({n_bins})",
                    s2.len()
                ));
            }
            for (b, &v) in s2.iter().enumerate() {
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "BinnedParametricData bin {b} sumw2 must be finite >= 0, got {v}"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Replacement dataset payload for [`ParametricModel::with_fixed_channel_data`].
#[derive(Debug, Clone)]
pub enum ChannelData {
    /// Replacement dataset for a [`ParametricChannel::Unbinned`] channel.
    Unbinned(UnbinnedDataset),
    /// Replacement binned counts for a [`ParametricChannel::BinnedParametric`] channel.
    BinnedParametric(BinnedParametricData),
    /// Replacement bin counts and optional global observables for a [`ParametricChannel::BinnedTemplate`] channel.
    BinnedTemplate {
        n_obs: Vec<f64>,
        gobs: Option<Vec<f64>>,
        bb_gobs: Option<Vec<f64>>,
    },
}

// ============================================================================
// 2. Channel & Model Structures
// ============================================================================

/// One additive physics process component inside an unbinned or binned parametric channel.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamComponent {
    /// Process / component name (e.g. `"ggH"`, `"bkg"`).
    pub name: String,
    /// Differentiable shape PDF over the channel's observable(s).
    pub pdf: Pdf,
    /// Expected event yield $\nu_c(\theta)$ (constant, parameter index, or derived formula).
    pub yield_ref: ParamRef,
    /// Whether this component represents a signal process.
    pub is_signal: bool,
}

/// One likelihood channel in a simultaneous [`ParametricModel`].
#[derive(Debug, Clone)]
pub enum ParametricChannel {
    /// Unbinned 1D/2D/3D (or conditional per-event observable) Extended (or non-extended) Maximum Likelihood channel.
    Unbinned {
        name: String,
        observables: Vec<String>,
        /// Integration bounds `(lo, hi)` per integrated observable.
        domain: Vec<(f64, f64)>,
        components: Vec<ParamComponent>,
        data: UnbinnedDataset,
        masked: bool,
        extended: bool,
    },
    /// Binned 1D parametric channel (`RooParametricShapeBinPdf` semantics) using exact per-bin integrals.
    BinnedParametric {
        name: String,
        observable: String,
        bin_edges: Vec<f64>,
        components: Vec<ParamComponent>,
        data: BinnedParametricData,
        masked: bool,
    },
    /// Existing binned template datacard [`crate::model::Model`] embedded into a hybrid simultaneous combination.
    BinnedTemplate {
        name: String,
        model: Box<Model>,
        /// Maps each internal `model.names[k]` into `ParametricModel::names[param_map[k]]`.
        param_map: Vec<usize>,
        /// Indices into `model.constraints` to skip when evaluating this channel, avoiding double-counting
        /// shared Gaussian constraints already owned by [`ParametricModel::constraints`].
        skip_constraints: Vec<usize>,
        masked: bool,
    },
}

impl ParametricChannel {
    /// Channel name.
    pub fn name(&self) -> &str {
        match self {
            Self::Unbinned { name, .. }
            | Self::BinnedParametric { name, .. }
            | Self::BinnedTemplate { name, .. } => name,
        }
    }

    /// Whether this channel is currently masked (data likelihood skipped).
    pub fn is_masked(&self) -> bool {
        match self {
            Self::Unbinned { masked, .. }
            | Self::BinnedParametric { masked, .. }
            | Self::BinnedTemplate { masked, .. } => *masked,
        }
    }

    /// Set whether this channel is masked.
    pub fn set_masked(&mut self, value: bool) {
        match self {
            Self::Unbinned { masked, .. }
            | Self::BinnedParametric { masked, .. }
            | Self::BinnedTemplate { masked, .. } => *masked = value,
        }
    }

    /// Whether this channel carries non-unit event weights (`weights.is_some()` or `sumw2.is_some()`).
    pub fn is_weighted(&self) -> bool {
        match self {
            Self::Unbinned { data, .. } => data.weights.is_some(),
            Self::BinnedParametric { data, .. } => data.sumw2.is_some(),
            Self::BinnedTemplate { .. } => false,
        }
    }

    /// Evaluate per-event `(w_e, grad_theta ln p_e)` for an [`ParametricChannel::Unbinned`] channel.
    ///
    /// - When `extended == true`, `p_e` is the rate density $f_e(\theta) = \sum_c \nu_c(\theta) p_c(x_e; \theta)$,
    ///   so $J = \sum_e w_e^2 (\nabla_\theta \ln f_e)(\nabla_\theta \ln f_e)^\top$ gives the exact extended
    ///   compound-Poisson Huber–White / Langenbruch sandwich information matrix.
    /// - When `extended == false`, `p_e = f_e(\theta) / N_{\text{tot}}(\theta)` is the normalized mixture density.
    ///
    /// Component normalizations $Z_c(\theta)$ and $\nabla_\theta Z_c(\theta)$ are computed once outside the
    /// event loop for all cacheable components.
    pub fn per_event_gradients(&self, params: &[f64]) -> Result<Vec<(f64, Vec<f64>)>, String> {
        self.per_event_gradients_in_ranges(params, None)
    }

    /// Evaluate per-event `(w_e, grad_theta ln p_e)` for an [`ParametricChannel::Unbinned`]
    /// channel restricted to optional multi-interval `fit_ranges` (`PAR-03`, `PAR-19`).
    pub fn per_event_gradients_in_ranges(
        &self,
        params: &[f64],
        fit_ranges: Option<&[(f64, f64)]>,
    ) -> Result<Vec<(f64, Vec<f64>)>, String> {
        let Self::Unbinned {
            name,
            domain,
            components,
            data,
            extended,
            ..
        } = self
        else {
            return Err(format!(
                "per_event_gradients is only defined for Unbinned channels (got '{}')",
                self.name()
            ));
        };
        if components.is_empty() {
            return Err(format!("unbinned channel '{name}' has no components"));
        }
        let n_events = data.num_events();
        let n_params = params.len();
        if n_events == 0 {
            return Ok(Vec::new());
        }

        let prep = prepare_unbinned_components(components, domain, params, true)?;
        let (n_tot_eff, grad_ntot) = if let Some(ranges) = fit_ranges {
            let mut nu_sum = 0.0_f64;
            let mut g_nu = vec![0.0_f64; n_params];
            for (c, comp) in components.iter().enumerate() {
                let (fc, dfc) = comp
                    .pdf
                    .range_fraction_and_grad(domain, ranges, params, !*extended)?;
                nu_sum += prep.yields[c] * fc;
                if !*extended {
                    comp.yield_ref.accum_grad_at(&[], params, fc, &mut g_nu);
                    let nu = prep.yields[c];
                    if nu != 0.0 {
                        for (dst, &dg) in g_nu.iter_mut().zip(&dfc) {
                            *dst += nu * dg;
                        }
                    }
                }
            }
            (nu_sum, g_nu)
        } else {
            let mut g_nu = vec![0.0_f64; n_params];
            if !*extended {
                for comp in components {
                    comp.yield_ref.accum_grad_at(&[], params, 1.0, &mut g_nu);
                }
            }
            (prep.n_tot, g_nu)
        };
        if !*extended && (!n_tot_eff.is_finite() || n_tot_eff <= 0.0) {
            return Err(format!(
                "non-extended channel '{name}' has non-positive total yield {n_tot_eff}"
            ));
        }

        let eval_event = |x_ev: &mut [f64],
                          scratch: &mut PreparedScratch,
                          e: usize|
         -> Result<Option<(f64, Vec<f64>)>, String> {
            let we = data.weights.as_ref().map_or(1.0, |ws| ws[e]);
            for (d, col) in data.columns.iter().enumerate() {
                x_ev[d] = col[e];
            }
            if !event_in_fit_ranges(x_ev, domain, fit_ranges) {
                return Ok(None);
            }
            let mut f_e = 0.0_f64;
            let mut grad_f = vec![0.0_f64; n_params];

            for (c, comp) in components.iter().enumerate() {
                let nu = prep.yields[c];
                let p_c = if nu != 0.0 {
                    prep.pdfs[c].eval_scaled_and_accum_grad(x_ev, nu, scratch, &mut grad_f)?
                } else {
                    prep.pdfs[c].eval(x_ev, scratch)?
                };
                f_e += nu * p_c;
                comp.yield_ref.accum_grad_at(&[], params, p_c, &mut grad_f);
            }
            if !f_e.is_finite() || f_e <= 0.0 {
                return Err(format!(
                    "channel '{name}' non-positive density {f_e} at event {e}"
                ));
            }
            let inv_f = 1.0 / f_e;
            for g_slot in &mut grad_f {
                *g_slot *= inv_f;
            }
            if !*extended {
                let inv_ntot = 1.0 / n_tot_eff;
                for j in 0..n_params {
                    grad_f[j] -= grad_ntot[j] * inv_ntot;
                }
            }
            Ok(Some((we, grad_f)))
        };

        type EventGradOpt = Option<(f64, Vec<f64>)>;
        let n_obs = data.columns.len();
        let raw: Result<Vec<EventGradOpt>, String> = if n_events >= PARALLEL_EVENT_THRESHOLD {
            (0..n_events)
                .into_par_iter()
                .map_init(
                    || (vec![0.0_f64; n_obs], PreparedScratch::new(n_params)),
                    |(x_ev, scratch), e| eval_event(x_ev, scratch, e),
                )
                .collect()
        } else {
            let mut x_ev = vec![0.0_f64; n_obs];
            let mut scratch = PreparedScratch::new(n_params);
            (0..n_events)
                .map(|e| eval_event(&mut x_ev, &mut scratch, e))
                .collect()
        };
        Ok(raw?.into_iter().flatten().collect())
    }
}

/// Functional form of an auxiliary counting / Gamma constraint term owned by
/// [`ParametricModel::count_constraints`] (`WS-18`).
#[derive(Debug, Clone, PartialEq)]
pub enum CountConstraintKind {
    /// Poisson auxiliary constraint (`RooPoisson`, datacard `gmN`, or constant-shape `RooGamma`
    /// rewritten as exact saturated Poisson half-deviance
    /// $\mu(\theta) - n_{\mathrm{obs}} - n_{\mathrm{obs}} \ln(\mu(\theta) / n_{\mathrm{obs}})$).
    Poisson {
        /// Expected count expression $\mu(\theta)$.
        mean: ParamRef,
        /// Observed auxiliary count $n_{\mathrm{obs}} \ge 0$ (global observable).
        obs: f64,
    },
    /// General shifted `RooGamma` auxiliary constraint
    /// $-\ln g(x_{\mathrm{obs}}; \gamma(\theta), \beta(\theta), \mu(\theta))$ on $x > \mu$.
    Gamma {
        /// Observed global observable value $x_{\mathrm{obs}}$.
        obs: f64,
        /// Shape parameter $\gamma(\theta) > 0$.
        gamma: ParamRef,
        /// Scale parameter $\beta(\theta) > 0$.
        beta: ParamRef,
        /// Shift / location parameter $\mu(\theta)$.
        mu: ParamRef,
    },
}

/// Dedicated auxiliary Poisson / Gamma / `gmN` constraint term owned by
/// [`ParametricModel::count_constraints`] so auxiliary constraints never masquerade as
/// fake likelihood channels (`WS-18`).
#[derive(Debug, Clone, PartialEq)]
pub struct CountConstraint {
    /// Constraint identifier (e.g. RooFit PDF name or `gmN` nuisance name).
    pub name: String,
    /// Functional form and observed global observable.
    pub kind: CountConstraintKind,
    /// Multiplicative NLL weight (`1.0` in full models; `1 / k` in single-channel BnB relaxations).
    pub weight: f64,
}

impl CountConstraint {
    /// Construct a unit-weight Poisson auxiliary constraint with expected count `mean` and
    /// observed global observable `obs`.
    pub fn poisson(name: impl Into<String>, mean: ParamRef, obs: f64) -> Self {
        Self {
            name: name.into(),
            kind: CountConstraintKind::Poisson { mean, obs },
            weight: 1.0,
        }
    }

    /// Construct a unit-weight shifted `RooGamma` auxiliary constraint with observed global
    /// observable `obs` and `(gamma, beta, mu)` parameter expressions.
    pub fn gamma(
        name: impl Into<String>,
        obs: f64,
        gamma: ParamRef,
        beta: ParamRef,
        mu: ParamRef,
    ) -> Self {
        Self {
            name: name.into(),
            kind: CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            },
            weight: 1.0,
        }
    }

    /// Collect all model parameter indices referenced by this constraint's expressions.
    pub fn collect_params(&self, out: &mut Vec<usize>) {
        match &self.kind {
            CountConstraintKind::Poisson { mean, .. } => {
                mean.collect_params(out);
            }
            CountConstraintKind::Gamma {
                gamma, beta, mu, ..
            } => {
                gamma.collect_params(out);
                beta.collect_params(out);
                mu.collect_params(out);
            }
        }
    }
}

/// Correlated multivariate Gaussian auxiliary constraint (`RooMultiVarGaussian`):
/// $\mathrm{NLL}(\theta) = \frac{w}{2} (v(\theta) - \mu_{\mathrm{gobs}})^\top P (v(\theta) - \mu_{\mathrm{gobs}})$
/// where $P = \Sigma^{-1}$ is a symmetric positive-definite $d \times d$ precision matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiVarGaussianConstraint {
    /// Constraint identifier (e.g. RooFit `RooMultiVarGaussian` PDF name).
    pub name: String,
    /// Parameter expressions $v_i(\theta)$ ($i = 0 \dots d - 1$).
    pub vars: Vec<ParamRef>,
    /// Global observable / mean vector $\mu_{\mathrm{gobs}}$ ($i = 0 \dots d - 1$).
    pub gobs: Vec<f64>,
    /// Symmetric positive-definite $d \times d$ precision matrix $P = \Sigma^{-1}$ (row-major).
    pub precision: Vec<f64>,
    /// Dimension $d = \text{vars.len()}$.
    pub dim: usize,
    /// Multiplicative NLL weight (`1.0` in full models).
    pub weight: f64,
}

impl MultiVarGaussianConstraint {
    /// Construct from a $d \times d$ row-major symmetric positive-definite covariance matrix $\Sigma$.
    pub fn from_covariance(
        name: impl Into<String>,
        vars: Vec<ParamRef>,
        gobs: Vec<f64>,
        cov: &[f64],
    ) -> Result<Self, String> {
        let name = name.into();
        let d = vars.len();
        if d == 0 {
            return Err(format!("MultiVarGaussianConstraint '{name}': empty vars"));
        }
        if gobs.len() != d || gobs.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "MultiVarGaussianConstraint '{name}': gobs must have {d} finite entries"
            ));
        }
        let sym = symmetrize_spd_matrix(cov, d, &format!("MultiVarGaussianConstraint '{name}'.cov"))?;
        let chol = sym.cholesky().ok_or_else(|| {
            format!("MultiVarGaussianConstraint '{name}': covariance matrix is not positive definite")
        })?;
        let inv = chol.inverse();
        let mut precision = Vec::with_capacity(d * d);
        for r in 0..d {
            for c in 0..d {
                let v = 0.5 * (inv[(r, c)] + inv[(c, r)]);
                if !v.is_finite() {
                    return Err(format!(
                        "MultiVarGaussianConstraint '{name}': non-finite precision entry at ({r},{c})"
                    ));
                }
                precision.push(v);
            }
        }
        Ok(Self {
            name,
            vars,
            gobs,
            precision,
            dim: d,
            weight: 1.0,
        })
    }

    /// Construct directly from a $d \times d$ row-major symmetric positive-definite precision matrix $P = \Sigma^{-1}$.
    pub fn from_precision(
        name: impl Into<String>,
        vars: Vec<ParamRef>,
        gobs: Vec<f64>,
        precision: &[f64],
    ) -> Result<Self, String> {
        let name = name.into();
        let d = vars.len();
        if d == 0 {
            return Err(format!("MultiVarGaussianConstraint '{name}': empty vars"));
        }
        if gobs.len() != d || gobs.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "MultiVarGaussianConstraint '{name}': gobs must have {d} finite entries"
            ));
        }
        let sym = symmetrize_spd_matrix(
            precision,
            d,
            &format!("MultiVarGaussianConstraint '{name}'.precision"),
        )?;
        if sym.clone().cholesky().is_none() {
            return Err(format!(
                "MultiVarGaussianConstraint '{name}': precision matrix is not positive definite"
            ));
        }
        let mut prec_flat = Vec::with_capacity(d * d);
        for r in 0..d {
            for c in 0..d {
                prec_flat.push(sym[(r, c)]);
            }
        }
        Ok(Self {
            name,
            vars,
            gobs,
            precision: prec_flat,
            dim: d,
            weight: 1.0,
        })
    }

    /// Collect all global parameter indices referenced by this constraint.
    pub fn collect_params(&self, out: &mut Vec<usize>) {
        for v in &self.vars {
            v.collect_params(out);
        }
    }

    /// Evaluate $\frac{w}{2} r^\top P r$ and accumulate exact gradient $w \sum_i (P r)_i \nabla v_i$
    /// into `grad_out` (when `want_grad` is `true`).
    pub fn nll_and_grad(
        &self,
        params: &[f64],
        want_grad: bool,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let d = self.dim;
        if d == 0
            || self.vars.len() != d
            || self.gobs.len() != d
            || self.precision.len() != d * d
            || !self.weight.is_finite()
            || self.weight < 0.0
        {
            return Err(format!(
                "MultiVarGaussianConstraint '{}' has invalid dimensions/weight",
                self.name
            ));
        }
        if self.weight == 0.0 {
            return Ok(0.0);
        }
        let mut resid = Vec::with_capacity(d);
        for i in 0..d {
            let vi = self.vars[i].eval(params);
            let gi = self.gobs[i];
            if !vi.is_finite() || !gi.is_finite() {
                return Err(format!(
                    "MultiVarGaussianConstraint '{}': non-finite value at dim {i}",
                    self.name
                ));
            }
            resid.push(vi - gi);
        }
        let mut quad = 0.0_f64;
        for i in 0..d {
            let row = &self.precision[i * d..(i + 1) * d];
            let mut pr_i = 0.0_f64;
            for j in 0..d {
                pr_i += row[j] * resid[j];
            }
            quad += resid[i] * pr_i;
            if want_grad {
                self.vars[i].accum_grad_at(&[], params, self.weight * pr_i, grad_out);
            }
        }
        let nll = 0.5 * self.weight * quad;
        if !nll.is_finite() {
            return Err(format!(
                "MultiVarGaussianConstraint '{}': non-finite NLL {nll}",
                self.name
            ));
        }
        Ok(nll)
    }
}

fn symmetrize_spd_matrix(flat: &[f64], d: usize, ctx: &str) -> Result<DMatrix<f64>, String> {
    if flat.len() != d * d {
        return Err(format!(
            "{ctx}: expected {d}x{d}={} entries, got {}",
            d * d,
            flat.len()
        ));
    }
    let mut max_abs = 0.0_f64;
    for &v in flat {
        if !v.is_finite() {
            return Err(format!("{ctx}: non-finite matrix entry {v}"));
        }
        max_abs = max_abs.max(v.abs());
    }
    let sym_tol = 1e-6 * (1.0 + max_abs);
    let mut mat = DMatrix::zeros(d, d);
    for r in 0..d {
        for c in 0..d {
            let a = flat[r * d + c];
            let b = flat[c * d + r];
            if (a - b).abs() > sym_tol {
                return Err(format!(
                    "{ctx}: matrix is not symmetric at ({r},{c}): {a} != {b}"
                ));
            }
            mat[(r, c)] = 0.5 * (a + b);
        }
    }
    Ok(mat)
}

/// Simultaneous parametric, binned-parametric, and hybrid binned-template statistical model.
///
/// All structural fields are `pub` and `Clone + Debug + Send + Sync` so Stage 3B-2 modules
/// (`discrete.rs` discrete profiling / `RooMultiPdf` envelope fits and `workspace/compile.rs`)
/// can swap active PDFs, freeze inactive parameters via `fixed`, and run envelope / bias studies
/// directly on top of this engine without duplicating likelihood or optimizer code.
#[derive(Debug, Clone)]
pub struct ParametricModel {
    /// Global parameter names in index order `0..names.len()`.
    pub names: Vec<String>,
    /// Initial / nominal parameter values.
    pub initial: Vec<f64>,
    /// `(min, max)` box bounds for each parameter (`±inf` where unbounded).
    pub bounds: Vec<(f64, f64)>,
    /// Indices into `names` of the Parameters of Interest (POIs).
    pub pois: Vec<usize>,
    /// Indices into `names` held constant in every fit.
    pub constant: Vec<usize>,
    /// Gaussian / asymmetric bifurcated-Gaussian auxiliary constraints.
    pub constraints: Vec<Constraint>,
    /// Global observables (constraint centers, parallel to `names`).
    pub gobs: Vec<f64>,
    /// Formula-based Gaussian constraints (`0.5 * ((f(args) - gobs) / sigma)^2`).
    pub formula_constraints: Vec<FormulaConstraint>,
    /// Global observables for `formula_constraints` (parallel to `formula_constraints`; missing
    /// entries default to `0.0`). Fluctuated during frequentist toy generation (`PAR-15`) and set
    /// to `f(params)` during Asimov generation.
    pub formula_constraint_gobs: Vec<f64>,
    /// Dedicated Poisson, `gmN`, and `RooGamma` auxiliary constraints (`WS-18`).
    pub count_constraints: Vec<CountConstraint>,
    /// Correlated multivariate Gaussian auxiliary constraints (`RooMultiVarGaussian`).
    pub multivar_constraints: Vec<MultiVarGaussianConstraint>,
    /// Named observable sub-ranges (`observable_name -> (range_name -> (lo, hi))`, `WS-08` / `PAR-03`).
    pub named_ranges: BTreeMap<String, BTreeMap<String, (f64, f64)>>,
    /// Optional active multi-interval fit ranges per channel (`channel_name -> canonical sorted
    /// disjoint intervals [(a_0, b_0), ...]`, e.g. sidebands `[100, 120] U [130, 160]`, `PAR-03` / `PAR-19`).
    pub channel_fit_ranges: BTreeMap<String, Vec<(f64, f64)>>,
    /// Named nuisance groups (`(group_name, member_param_names)`), populated from workspace
    /// `group_*` named sets or parametric datacard `group` lines (`ARCH-03`).
    pub groups: Vec<(String, Vec<String>)>,
    /// Likelihood channels (unbinned, binned parametric, and/or embedded binned datacard templates).
    pub channels: Vec<ParametricChannel>,
    /// Optional metadata hook for Stage 3B-2 `discrete.rs` (`(category_name, active_pdf_index)`).
    pub discrete_indices: Vec<(String, usize)>,
    /// Optional declared RooFit observable bin counts `(channel_name, observable_name, nbins)` used
    /// to warn when a declared binning is coarser than the narrowest signal feature (where Combine's
    /// binned Asimov would disagree with `hep-combine`'s continuous quadrature Asimov).
    pub observable_nbins: Vec<(String, String, usize)>,
    /// Diagnostic warnings accumulated during model construction (e.g. out-of-range unbinned
    /// events dropped under RooFit `CutRange` semantics, `PAR-01`).
    pub warnings: Vec<String>,
}

impl Default for ParametricModel {
    fn default() -> Self {
        Self::new()
    }
}

impl ParametricModel {
    /// Create an empty parametric model.
    pub fn new() -> Self {
        Self {
            names: Vec::new(),
            initial: Vec::new(),
            bounds: Vec::new(),
            pois: Vec::new(),
            constant: Vec::new(),
            constraints: Vec::new(),
            gobs: Vec::new(),
            formula_constraints: Vec::new(),
            formula_constraint_gobs: Vec::new(),
            count_constraints: Vec::new(),
            multivar_constraints: Vec::new(),
            named_ranges: BTreeMap::new(),
            channel_fit_ranges: BTreeMap::new(),
            groups: Vec::new(),
            channels: Vec::new(),
            discrete_indices: Vec::new(),
            observable_nbins: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// Record the declared RooFit binning (`nbins`) for an observable in an unbinned channel so
    /// [`Self::asimov_binning_warnings`] can flag when CMS Combine's binned Asimov construction
    /// would be coarser than the narrowest signal peak feature.
    pub fn set_observable_nbins(
        &mut self,
        channel: impl Into<String>,
        observable: impl Into<String>,
        nbins: usize,
    ) {
        let ch = channel.into();
        let obs = observable.into();
        if let Some(entry) = self
            .observable_nbins
            .iter_mut()
            .find(|(c, o, _)| *c == ch && *o == obs)
        {
            entry.2 = nbins;
        } else {
            self.observable_nbins.push((ch, obs, nbins));
        }
    }

    /// Check every unbinned channel for signal peak features narrower than the declared observable
    /// binning (or RooFit's default 100-bin grid if undeclared), returning human-readable warnings
    /// explaining why CMS Combine's binned Asimov would disagree with `hep-combine`'s continuous
    /// quadrature Asimov.
    pub fn asimov_binning_warnings(&self, params: &[f64]) -> Vec<String> {
        let mut warnings = Vec::new();
        for ch in &self.channels {
            let ParametricChannel::Unbinned {
                name,
                observables,
                domain,
                components,
                ..
            } = ch
            else {
                continue;
            };
            for (d, &(lo, hi)) in domain.iter().enumerate() {
                if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                    continue;
                }
                let obs_name = observables.get(d).map(String::as_str).unwrap_or("obs");
                let mut min_sig_scale = f64::INFINITY;
                for comp in components.iter().filter(|c| c.is_signal) {
                    for &(_, s) in &comp.pdf.features_at(d, &[], domain, params) {
                        if s.is_finite() && s > 0.0 {
                            min_sig_scale = min_sig_scale.min(s);
                        }
                    }
                }
                if !min_sig_scale.is_finite() {
                    continue;
                }
                let range = hi - lo;
                if let Some(&(_, _, nbins)) = self
                    .observable_nbins
                    .iter()
                    .find(|(c, o, _)| c == name && o == obs_name)
                {
                    if nbins > 0 {
                        let bin_w = range / nbins as f64;
                        if bin_w > min_sig_scale {
                            warnings.push(format!(
                                "warning: channel '{name}' observable '{obs_name}' declared binning ({nbins} bins, width {}) is coarser than narrowest signal feature scale ({}); hep-combine uses continuous graded-quadrature Asimov while CMS Combine's binned Asimov will disagree",
                                g(bin_w, 4),
                                g(min_sig_scale, 4)
                            ));
                        }
                    }
                } else {
                    let default_bin_w = range / 100.0;
                    if default_bin_w > min_sig_scale {
                        warnings.push(format!(
                            "warning: channel '{name}' observable '{obs_name}' narrowest signal feature scale ({}) is finer than RooFit's default 100-bin width ({}); hep-combine uses continuous graded-quadrature Asimov while CMS Combine (without setBins) will disagree",
                            g(min_sig_scale, 4),
                            g(default_bin_w, 4)
                        ));
                    }
                }
            }
        }
        warnings
    }

    /// Look up a parameter's global index by name.
    pub fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|n| n == name)
    }

    /// Add a parameter with initial value and `(lo, hi)` bounds, returning its index.
    pub fn add_param(
        &mut self,
        name: impl Into<String>,
        initial: f64,
        bounds: (f64, f64),
    ) -> Result<usize, String> {
        let name = name.into();
        if self.index(&name).is_some() {
            return Err(format!("parameter '{name}' already exists in ParametricModel"));
        }
        if !initial.is_finite() {
            return Err(format!(
                "parameter '{name}' initial value must be finite, got {initial}"
            ));
        }
        if bounds.0.is_nan() || bounds.1.is_nan() || bounds.0 > bounds.1 {
            return Err(format!(
                "parameter '{name}' has invalid bounds [{}, {}]",
                bounds.0, bounds.1
            ));
        }
        let idx = self.names.len();
        self.names.push(name);
        self.initial.push(initial);
        self.bounds.push(bounds);
        self.gobs.push(initial);
        Ok(idx)
    }

    /// Add a constant parameter held fixed at `value` in every fit, returning its index.
    pub fn add_constant_param(
        &mut self,
        name: impl Into<String>,
        value: f64,
    ) -> Result<usize, String> {
        let idx = self.add_param(name, value, (value, value))?;
        self.constant.push(idx);
        Ok(idx)
    }

    /// Add a Parameter of Interest (POI) with initial value and `(lo, hi)` bounds, returning its index.
    pub fn add_poi(
        &mut self,
        name: impl Into<String>,
        initial: f64,
        bounds: (f64, f64),
    ) -> Result<usize, String> {
        let idx = self.add_param(name, initial, bounds)?;
        self.pois.push(idx);
        Ok(idx)
    }

    /// Add (or replace) a symmetric Gaussian auxiliary constraint $\frac{1}{2}((\theta_k - \mu)/\sigma)^2$.
    pub fn add_gaussian_constraint(
        &mut self,
        param_idx: usize,
        mean: f64,
        sigma: f64,
    ) -> Result<(), String> {
        self.add_asym_gaussian_constraint(param_idx, mean, sigma, sigma)
    }

    /// Add (or replace) an asymmetric bifurcated-Gaussian auxiliary constraint (`RooBifurGauss`).
    pub fn add_asym_gaussian_constraint(
        &mut self,
        param_idx: usize,
        mean: f64,
        sigma_down: f64,
        sigma_up: f64,
    ) -> Result<(), String> {
        if param_idx >= self.names.len() {
            return Err(format!(
                "constraint parameter index {param_idx} out of range (model has {} parameters)",
                self.names.len()
            ));
        }
        if !mean.is_finite()
            || !sigma_down.is_finite()
            || !sigma_up.is_finite()
            || sigma_down <= 0.0
            || sigma_up <= 0.0
        {
            return Err(format!(
                "invalid Gaussian constraint (mean={mean}, sigma_down={sigma_down}, sigma_up={sigma_up})"
            ));
        }
        let c = Constraint {
            index: param_idx,
            mean,
            sigma_down,
            sigma_up,
        };
        if let Some(existing) = self.constraints.iter_mut().find(|x| x.index == param_idx) {
            *existing = c;
        } else {
            self.constraints.push(c);
        }
        self.gobs[param_idx] = mean;
        Ok(())
    }

    /// Add a formula-based Gaussian constraint `0.5 * (expr(args) / sigma)^2`, returning its index.
    pub fn add_formula_constraint(
        &mut self,
        name: impl Into<String>,
        expr: crate::formula::Expr,
        args: Vec<usize>,
        sigma: f64,
    ) -> Result<usize, String> {
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(format!(
                "formula constraint sigma must be finite > 0, got {sigma}"
            ));
        }
        expr.check()?;
        if let Some(max_a) = expr.max_arg() {
            if max_a >= args.len() {
                return Err(format!(
                    "formula constraint references @{max_a} but only {} args provided",
                    args.len()
                ));
            }
        }
        for &k in &args {
            if k >= self.names.len() {
                return Err(format!(
                    "formula constraint arg {k} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
        }
        let idx = self.formula_constraints.len();
        self.formula_constraints.push(FormulaConstraint {
            name: name.into(),
            expr,
            args,
            sigma,
        });
        if self.formula_constraint_gobs.len() < self.formula_constraints.len() {
            self.formula_constraint_gobs
                .resize(self.formula_constraints.len(), 0.0);
        }
        Ok(idx)
    }

    /// Add a dedicated Poisson, `gmN`, or `RooGamma` auxiliary constraint (`WS-18`).
    pub fn add_count_constraint(&mut self, constraint: CountConstraint) -> Result<usize, String> {
        validate_count_constraint(&constraint, self.names.len())?;
        let idx = self.count_constraints.len();
        self.count_constraints.push(constraint);
        Ok(idx)
    }

    /// Add a correlated multivariate Gaussian auxiliary constraint (`RooMultiVarGaussian`).
    pub fn add_multivar_gaussian_constraint(
        &mut self,
        constraint: MultiVarGaussianConstraint,
    ) -> Result<usize, String> {
        validate_multivar_constraint(&constraint, self.names.len())?;
        let idx = self.multivar_constraints.len();
        self.multivar_constraints.push(constraint);
        Ok(idx)
    }

    /// Register a named sub-range `[lo, hi]` on observable `observable` (`RooRealVar::setRange`).
    pub fn add_named_range(
        &mut self,
        observable: impl Into<String>,
        range_name: impl Into<String>,
        lo: f64,
        hi: f64,
    ) -> Result<(), String> {
        let obs = observable.into();
        let rname = range_name.into();
        if obs.is_empty() || rname.is_empty() {
            return Err("add_named_range: observable and range_name must be non-empty".into());
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!(
                "add_named_range('{obs}', '{rname}'): require finite lo < hi, got [{lo}, {hi}]"
            ));
        }
        self.named_ranges
            .entry(obs)
            .or_default()
            .insert(rname, (lo, hi));
        Ok(())
    }

    /// Look up a named sub-range `[lo, hi]` registered on `observable`.
    pub fn named_range(&self, observable: &str, range_name: &str) -> Option<(f64, f64)> {
        self.named_ranges
            .get(observable)
            .and_then(|m| m.get(range_name).copied())
    }

    /// Set the active multi-interval fit ranges (e.g. blinded sidebands `[(100.0, 120.0), (130.0, 160.0)]`)
    /// for `channel_name` (`PAR-03`, `PAR-19`). Intervals are validated, sorted, and merged if overlapping.
    /// Passing an empty slice clears any fit-range restriction on `channel_name`.
    pub fn set_fit_ranges(
        &mut self,
        channel_name: impl Into<String>,
        ranges: &[(f64, f64)],
    ) -> Result<(), String> {
        let ch_name = channel_name.into();
        if ranges.is_empty() {
            self.channel_fit_ranges.remove(&ch_name);
            return Ok(());
        }
        let canonical = canonicalize_fit_ranges(ranges, &format!("channel '{ch_name}' fit_ranges"))?;
        self.channel_fit_ranges.insert(ch_name, canonical);
        Ok(())
    }

    /// Apply the same active multi-interval fit ranges to all `Unbinned` and `BinnedParametric` channels.
    pub fn set_all_channels_fit_ranges(&mut self, ranges: &[(f64, f64)]) -> Result<(), String> {
        let names: Vec<String> = self
            .channels
            .iter()
            .filter_map(|ch| match ch {
                ParametricChannel::Unbinned { name, .. }
                | ParametricChannel::BinnedParametric { name, .. } => Some(name.clone()),
                ParametricChannel::BinnedTemplate { .. } => None,
            })
            .collect();
        for name in names {
            self.set_fit_ranges(name, ranges)?;
        }
        Ok(())
    }

    /// Set the active fit ranges for `channel_name` by resolving one or more named ranges (or
    /// comma-separated range lists such as `"low,high"`) declared on that channel's primary observable.
    pub fn set_fit_range_names(
        &mut self,
        channel_name: &str,
        range_names: &[&str],
    ) -> Result<(), String> {
        let obs_name = self
            .channels
            .iter()
            .find_map(|ch| match ch {
                ParametricChannel::Unbinned {
                    name, observables, ..
                } if name == channel_name => observables.first().cloned(),
                ParametricChannel::BinnedParametric {
                    name, observable, ..
                } if name == channel_name => Some(observable.clone()),
                _ => None,
            })
            .ok_or_else(|| {
                format!(
                    "set_fit_range_names: channel '{channel_name}' not found or has no parametric observable"
                )
            })?;
        let mut intervals = Vec::new();
        for &raw in range_names {
            for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let (lo, hi) = self.named_range(&obs_name, part).ok_or_else(|| {
                    format!(
                        "set_fit_range_names('{channel_name}'): undefined named range '{part}' on observable '{obs_name}'"
                    )
                })?;
                intervals.push((lo, hi));
            }
        }
        if intervals.is_empty() {
            return Err(format!(
                "set_fit_range_names('{channel_name}'): empty range list"
            ));
        }
        self.set_fit_ranges(channel_name, &intervals)
    }

    /// Apply named fit ranges (e.g. `&["low", "high"]` or `&["low,high"]`) to all parametric channels.
    pub fn set_all_channels_fit_range_names(&mut self, range_names: &[&str]) -> Result<(), String> {
        let names: Vec<String> = self
            .channels
            .iter()
            .filter_map(|ch| match ch {
                ParametricChannel::Unbinned { name, .. }
                | ParametricChannel::BinnedParametric { name, .. } => Some(name.clone()),
                ParametricChannel::BinnedTemplate { .. } => None,
            })
            .collect();
        for name in names {
            self.set_fit_range_names(&name, range_names)?;
        }
        Ok(())
    }

    /// Clear any active fit-range restriction on `channel_name` (restoring the full domain).
    pub fn clear_fit_ranges(&mut self, channel_name: &str) {
        self.channel_fit_ranges.remove(channel_name);
    }

    /// Active multi-interval fit ranges for `channel_name`, if restricted.
    pub fn fit_ranges_for(&self, channel_name: &str) -> Option<&[(f64, f64)]> {
        self.channel_fit_ranges
            .get(channel_name)
            .filter(|v| !v.is_empty())
            .map(Vec::as_slice)
    }

    /// Append a validated [`ParametricChannel`] to this model and return its channel index.
    ///
    /// For [`ParametricChannel::Unbinned`] channels, events lying strictly outside the declared
    /// observable `domain` are filtered out (matching RooFit `CutRange` import semantics, `PAR-01`)
    /// with a counted warning recorded in [`Self::warnings`].
    pub fn add_channel(&mut self, mut channel: ParametricChannel) -> Result<usize, String> {
        validate_channel(&channel, self.names.len())?;
        if let ParametricChannel::Unbinned {
            name,
            domain,
            data,
            ..
        } = &mut channel
        {
            let (filtered, dropped) = filter_dataset_to_domain(data, domain)?;
            if dropped > 0 {
                *data = filtered;
                self.warnings.push(format!(
                    "channel '{name}': dropped {dropped} unbinned event(s) outside declared observable domain {domain:?} (RooFit CutRange semantics)"
                ));
            }
        }
        let idx = self.channels.len();
        self.channels.push(channel);
        Ok(idx)
    }

    /// Embed an existing binned datacard [`crate::model::Model`] as a simultaneous
    /// [`ParametricChannel::BinnedTemplate`], automatically mapping shared parameters by name,
    /// registering any new parameters, and setting `skip_constraints` so shared Gaussian constraints
    /// are never double-counted.
    pub fn add_binned_template(
        &mut self,
        name: impl Into<String>,
        model: Model,
    ) -> Result<usize, String> {
        let mut param_map = Vec::with_capacity(model.names.len());
        let mut newly_added = Vec::with_capacity(model.names.len());
        for (k, pname) in model.names.iter().enumerate() {
            if let Some(existing) = self.index(pname) {
                param_map.push(existing);
                newly_added.push(false);
            } else {
                let idx = self.add_param(pname.clone(), model.initial[k], model.bounds[k])?;
                self.gobs[idx] = model.gobs[k];
                if model.constant.contains(&k) && !self.constant.contains(&idx) {
                    self.constant.push(idx);
                }
                if self.pois.is_empty() && model.pois.contains(&k) {
                    self.pois.push(idx);
                }
                param_map.push(idx);
                newly_added.push(true);
            }
        }

        // Promote non-ignored Gaussian constraints owned by `model` into `ParametricModel`
        // (unless already constrained in `ParametricModel`) and skip them inside `BinnedTemplate`
        // so every Gaussian constraint has one canonical owner and global observable.
        let mut skip_constraints = Vec::new();
        for (ci, c) in model.constraints.iter().enumerate() {
            if model.ignored_constraints.contains(&c.index) {
                continue;
            }
            let global_idx = param_map[c.index];
            let already_constrained = self.constraints.iter().any(|x| x.index == global_idx);
            if !already_constrained && newly_added[c.index] {
                self.add_asym_gaussian_constraint(global_idx, c.mean, c.sigma_down, c.sigma_up)?;
                self.gobs[global_idx] = model.gobs[c.index];
            } else if !already_constrained {
                // Parameter existed in ParametricModel without a constraint; adopt the binned model's constraint.
                self.add_asym_gaussian_constraint(global_idx, c.mean, c.sigma_down, c.sigma_up)?;
                self.gobs[global_idx] = model.gobs[c.index];
            }
            skip_constraints.push(ci);
        }

        self.add_channel(ParametricChannel::BinnedTemplate {
            name: name.into(),
            model: Box::new(model),
            param_map,
            skip_constraints,
            masked: false,
        })
    }

    /// Primary POI index (`pois[0]`).
    pub fn primary_poi(&self) -> Result<usize, String> {
        self.pois
            .first()
            .copied()
            .ok_or_else(|| "ParametricModel has no POIs defined".to_string())
    }

    /// Primary POI name (`names[pois[0]]`).
    pub fn primary_poi_name(&self) -> Result<&str, String> {
        let idx = self.primary_poi()?;
        self.names
            .get(idx)
            .map(String::as_str)
            .ok_or_else(|| format!("primary POI index {idx} out of bounds"))
    }

    /// Return a copy of `params` with named parameter `name` set to `value`.
    pub fn with_value(
        &self,
        params: &[f64],
        name: &str,
        value: f64,
    ) -> Result<Vec<f64>, String> {
        if params.len() != self.names.len() {
            return Err(format!(
                "parameter vector length ({}) does not match model ({})",
                params.len(),
                self.names.len()
            ));
        }
        let idx = self
            .index(name)
            .ok_or_else(|| format!("unknown parameter '{name}'"))?;
        let mut out = params.to_vec();
        out[idx] = value;
        Ok(out)
    }

    /// Nominal pre-fit parameter vector with constrained parameters at their global observables,
    /// unconstrained parameters at their initial values, and the primary POI set to `r`.
    pub fn nominal(&self, r: f64) -> Vec<f64> {
        let mut p = self.initial.clone();
        for c in &self.constraints {
            if c.index < p.len() && c.index < self.gobs.len() {
                p[c.index] = self.gobs[c.index];
            }
        }
        if let Some(&poi_idx) = self.pois.first() {
            if poi_idx < p.len() {
                p[poi_idx] = r;
            }
        }
        p
    }

    /// Mask or unmask every channel matching `channel_name`. Returns `true` if at least one channel matched.
    pub fn set_channel_masked(&mut self, channel_name: &str, masked: bool) -> bool {
        let mut matched = false;
        for ch in &mut self.channels {
            if ch.name() == channel_name {
                ch.set_masked(masked);
                matched = true;
            }
        }
        matched
    }

    /// Return a clone of this model with channel `channel_idx`'s dataset replaced by `data`.
    pub fn with_fixed_channel_data(
        &self,
        channel_idx: usize,
        data: ChannelData,
    ) -> Result<Self, String> {
        let mut cloned = self.clone();
        let ch = cloned.channels.get_mut(channel_idx).ok_or_else(|| {
            format!(
                "channel_idx {channel_idx} out of range (model has {} channels)",
                self.channels.len()
            )
        })?;
        match (ch, data) {
            (
                ParametricChannel::Unbinned {
                    name,
                    domain,
                    data: dst,
                    observables,
                    ..
                },
                ChannelData::Unbinned(src),
            ) => {
                src.validate()?;
                if src.observable_names.len() != observables.len() {
                    return Err(format!(
                        "replacement UnbinnedDataset has {} observables, channel expects {}",
                        src.observable_names.len(),
                        observables.len()
                    ));
                }
                let ch_name = name.clone();
                let dom_copy = domain.clone();
                let (filtered, dropped) = filter_dataset_to_domain(&src, &dom_copy)?;
                *dst = filtered;
                if dropped > 0 {
                    cloned.warnings.push(format!(
                        "channel '{ch_name}': dropped {dropped} replacement unbinned event(s) outside declared observable domain {dom_copy:?} (RooFit CutRange semantics)"
                    ));
                }
            }
            (
                ParametricChannel::BinnedParametric {
                    data: dst,
                    bin_edges,
                    ..
                },
                ChannelData::BinnedParametric(src),
            ) => {
                src.validate()?;
                if src.bin_edges.len() != bin_edges.len() {
                    return Err(format!(
                        "replacement BinnedParametricData has {} edges, channel expects {}",
                        src.bin_edges.len(),
                        bin_edges.len()
                    ));
                }
                *dst = src;
            }
            (
                ParametricChannel::BinnedTemplate { model, .. },
                ChannelData::BinnedTemplate {
                    n_obs,
                    gobs,
                    bb_gobs,
                },
            ) => {
                if n_obs.len() != model.bins.len() {
                    return Err(format!(
                        "replacement BinnedTemplate n_obs has {} bins, model expects {}",
                        n_obs.len(),
                        model.bins.len()
                    ));
                }
                **model = model.with_data(Some(n_obs), gobs, bb_gobs);
            }
            (ch_ref, _) => {
                return Err(format!(
                    "ChannelData variant does not match channel '{}' type",
                    ch_ref.name()
                ));
            }
        }
        Ok(cloned)
    }

    /// Expected yield `(component_name, yield)` for every component/process in channel `channel_idx` at `params`.
    pub fn channel_expected_yields(
        &self,
        channel_idx: usize,
        params: &[f64],
    ) -> Result<Vec<(String, f64)>, String> {
        if params.len() != self.names.len() {
            return Err(format!(
                "parameter vector length ({}) does not match model ({})",
                params.len(),
                self.names.len()
            ));
        }
        let ch = self.channels.get(channel_idx).ok_or_else(|| {
            format!(
                "channel_idx {channel_idx} out of range (model has {} channels)",
                self.channels.len()
            )
        })?;
        match ch {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => {
                let mut out = Vec::with_capacity(components.len());
                for c in components {
                    let y = c.yield_ref.eval(params);
                    out.push((c.name.clone(), y));
                }
                Ok(out)
            }
            ParametricChannel::BinnedTemplate {
                model, param_map, ..
            } => {
                let sub_p = extract_sub_params(params, param_map)?;
                let yields = model.cell_yields(&sub_p);
                let mut out = Vec::with_capacity(model.cells.len());
                for ((bin, proc_name), y) in model.cells.iter().zip(yields) {
                    out.push((format!("{bin}/{proc_name}"), y));
                }
                Ok(out)
            }
        }
    }

    /// Validate all structural invariants of this model and all of its channels.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.names.len();
        if self.initial.len() != n || self.bounds.len() != n || self.gobs.len() != n {
            return Err(format!(
                "ParametricModel array length mismatch: names={n}, initial={}, bounds={}, gobs={}",
                self.initial.len(),
                self.bounds.len(),
                self.gobs.len()
            ));
        }
        for (i, &(lo, hi)) in self.bounds.iter().enumerate() {
            if lo.is_nan() || hi.is_nan() || lo > hi {
                return Err(format!(
                    "parameter '{}' has invalid bounds [{lo}, {hi}]",
                    self.names[i]
                ));
            }
        }
        for &p in &self.pois {
            if p >= n {
                return Err(format!("POI index {p} out of range (n={n})"));
            }
        }
        for &k in &self.constant {
            if k >= n {
                return Err(format!("constant parameter index {k} out of range (n={n})"));
            }
        }
        for c in &self.constraints {
            if c.index >= n {
                return Err(format!("constraint index {} out of range (n={n})", c.index));
            }
        }
        for (i, &v) in self.formula_constraint_gobs.iter().enumerate() {
            if !v.is_finite() {
                return Err(format!(
                    "formula_constraint_gobs[{i}] must be finite, got {v}"
                ));
            }
        }
        for cc in &self.count_constraints {
            validate_count_constraint(cc, n)?;
        }
        for mvg in &self.multivar_constraints {
            validate_multivar_constraint(mvg, n)?;
        }
        for (ch_name, ranges) in &self.channel_fit_ranges {
            if !ranges.is_empty() {
                canonicalize_fit_ranges(ranges, &format!("channel '{ch_name}' fit_ranges"))?;
            }
        }
        for ch in &self.channels {
            validate_channel(ch, n)?;
        }
        Ok(())
    }

    /// Evaluate the total negative log-likelihood $\mathrm{NLL}(\theta)$ without gradients.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.eval_nll_impl(params, false, false).0
    }

    /// Evaluate the total negative log-likelihood $\mathrm{NLL}(\theta)$ and its exact analytic gradient
    /// $\nabla_\theta \mathrm{NLL}(\theta)$.
    ///
    /// Returns `(f64::INFINITY, vec![0.0; params.len()])` if any active channel encounters a non-positive
    /// probability density or non-finite value.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.eval_nll_impl(params, true, false)
    }

    /// Evaluate the weight-squared negative log-likelihood $\mathrm{NLL}_{w^2}(\theta)$ and exact analytic
    /// gradient used by RooFit's `SumW2Error(true)` covariance matrix $\Sigma = H_1^{-1} H_2 H_1^{-1}$.
    ///
    /// - For weighted [`ParametricChannel::Unbinned`] channels: replaces event weights $w_e \mapsto w_e^2$ and
    ///   scales the extended yield term by $\sum w_e^2 / \sum w_e$ (matching `RooNLLVar::applyWeightSquared(true)`).
    /// - For weighted [`ParametricChannel::BinnedParametric`] channels with `sumw2`: scales each bin's Poisson
    ///   deviance term by $s_{2,b} / n_b$ when $n_b > 0$ (matching exact weighted Poisson score variance).
    /// - Auxiliary constraints keep unit weight (unscaled), matching RooFit `ExternalConstraints` + `SumW2Error(true)`.
    pub fn nll_and_grad_weight_squared(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.eval_nll_impl(params, true, true)
    }

    /// Whether any unmasked channel carries non-unit event weights.
    pub fn has_weighted_channels(&self) -> bool {
        self.channels
            .iter()
            .any(|ch| !ch.is_masked() && ch.is_weighted())
    }

    /// Compute the Huber–White / Langenbruch empirical score sandwich covariance
    /// $\Sigma_{\text{sandwich}} = H^{-1} J H^{-1}$ over the `free` parameter subset using
    /// [`ParametricChannel::per_event_gradients`].
    ///
    /// - Unmasked unbinned channels contribute exact empirical score outer products
    ///   $J_{\text{unb}} = \sum_e w_e^2 g_e g_e^\top$ (restricted to `free`).
    /// - Auxiliary constraints and any non-unbinned channels contribute their observed Hessian
    ///   blocks to $J$ via adaptive central finite differences (`adaptive_hessian` / `hessian_fg`)
    ///   of exact analytic gradients.
    pub fn sandwich_covariance(
        &self,
        params: &[f64],
        free: &[usize],
        h_inv: &DMatrix<f64>,
    ) -> Result<DMatrix<f64>, String> {
        let nf = free.len();
        if h_inv.nrows() != nf || h_inv.ncols() != nf {
            return Err(format!(
                "sandwich_covariance: h_inv dimensions ({}x{}) do not match free.len() ({nf})",
                h_inv.nrows(),
                h_inv.ncols()
            ));
        }
        let mut j_mat = DMatrix::zeros(nf, nf);

        // 1. Exact empirical score outer products from all unmasked Unbinned channels.
        for ch in &self.channels {
            if ch.is_masked() {
                continue;
            }
            if matches!(ch, ParametricChannel::Unbinned { .. }) {
                let ev_grads = ch.per_event_gradients_in_ranges(params, self.fit_ranges_for(ch.name()))?;
                for (we, gf) in &ev_grads {
                    let w2 = we * we;
                    if w2 == 0.0 {
                        continue;
                    }
                    for r in 0..nf {
                        let gr = gf[free[r]];
                        if gr == 0.0 {
                            continue;
                        }
                        let w2_gr = w2 * gr;
                        for c in r..nf {
                            j_mat[(r, c)] += w2_gr * gf[free[c]];
                        }
                    }
                }
            }
        }
        for r in 0..nf {
            for c in (r + 1)..nf {
                j_mat[(c, r)] = j_mat[(r, c)];
            }
        }

        // 2. Add finite-difference curvature contributions (`adaptive_hessian` over exact
        // gradients) from constraints & any non-unbinned channels.
        let mut non_unbinned = self.clone();
        for ch in &mut non_unbinned.channels {
            if matches!(ch, ParametricChannel::Unbinned { .. }) {
                ch.set_masked(true);
            }
        }
        let has_other = !non_unbinned.constraints.is_empty()
            || !non_unbinned.formula_constraints.is_empty()
            || !non_unbinned.count_constraints.is_empty()
            || !non_unbinned.multivar_constraints.is_empty()
            || non_unbinned
                .channels
                .iter()
                .any(|c| !c.is_masked());
        if has_other && nf > 0 {
            let x_free: Vec<f64> = free.iter().map(|&i| params[i]).collect();
            let bounds_free: Vec<(f64, f64)> = free.iter().map(|&i| self.bounds[i]).collect();
            let h_other = adaptive_hessian(
                &|xf: &[f64]| {
                    let mut full = params.to_vec();
                    for (k, &idx) in free.iter().enumerate() {
                        full[idx] = xf[k];
                    }
                    let (v, gr) = non_unbinned.nll_and_grad_weight_squared(&full);
                    (v, free.iter().map(|&idx| gr[idx]).collect())
                },
                &x_free,
                &bounds_free,
            );
            if h_other.iter().all(|v| v.is_finite()) {
                j_mat += h_other;
            }
        }

        let cov = h_inv * j_mat * h_inv;
        Ok((&cov + cov.transpose()) * 0.5)
    }

    /// Core NLL + optional analytic gradient evaluator (both normal weights and weight-squared mode).
    fn eval_nll_impl(&self, params: &[f64], want_grad: bool, weight_squared: bool) -> (f64, Vec<f64>) {
        let n_params = params.len();
        if n_params != self.names.len() || params.iter().any(|p| !p.is_finite()) {
            return (f64::INFINITY, vec![0.0; n_params]);
        }

        let mut total_nll = 0.0_f64;
        let mut grad = if want_grad {
            vec![0.0_f64; n_params]
        } else {
            Vec::new()
        };

        for ch in &self.channels {
            match ch {
                ParametricChannel::Unbinned {
                    name,
                    domain,
                    components,
                    data,
                    masked,
                    extended,
                    ..
                } => {
                    if *masked {
                        continue;
                    }
                    let fit_ranges = self.fit_ranges_for(name);
                    match eval_unbinned_channel(
                        components,
                        domain,
                        data,
                        *extended,
                        fit_ranges,
                        params,
                        &mut grad,
                        weight_squared,
                    ) {
                        Ok(ch_nll) if ch_nll.is_finite() => total_nll += ch_nll,
                        _ => return (f64::INFINITY, vec![0.0; n_params]),
                    }
                }
                ParametricChannel::BinnedParametric {
                    name,
                    bin_edges,
                    components,
                    data,
                    masked,
                    ..
                } => {
                    if *masked {
                        continue;
                    }
                    let fit_ranges = self.fit_ranges_for(name);
                    match eval_binned_parametric_channel(
                        components,
                        bin_edges,
                        data,
                        fit_ranges,
                        params,
                        &mut grad,
                        weight_squared,
                    ) {
                        Ok(ch_nll) if ch_nll.is_finite() => total_nll += ch_nll,
                        _ => return (f64::INFINITY, vec![0.0; n_params]),
                    }
                }
                ParametricChannel::BinnedTemplate {
                    model,
                    param_map,
                    skip_constraints,
                    masked,
                    ..
                } => {
                    match eval_binned_template_channel(
                        model,
                        param_map,
                        skip_constraints,
                        *masked,
                        params,
                        &mut grad,
                    ) {
                        Ok(ch_nll) if ch_nll.is_finite() => total_nll += ch_nll,
                        _ => return (f64::INFINITY, vec![0.0; n_params]),
                    }
                }
            }
        }

        // Gaussian / bifurcated-Gaussian auxiliary constraints (unit weight in both normal & SumW2 modes).
        for c in &self.constraints {
            if c.index >= n_params || c.index >= self.gobs.len() {
                return (f64::INFINITY, vec![0.0; n_params]);
            }
            let (cnll, cgrad) = c.nll_and_grad(params[c.index], self.gobs[c.index]);
            total_nll += cnll;
            if want_grad {
                grad[c.index] += cgrad;
            }
        }

        // Formula-based Gaussian constraints: 0.5 * ((f(args) - gobs) / sigma)^2.
        for (fc_idx, fc) in self.formula_constraints.iter().enumerate() {
            let mut args = Vec::with_capacity(fc.args.len());
            for &k in &fc.args {
                let Some(&v) = params.get(k) else {
                    return (f64::INFINITY, vec![0.0; n_params]);
                };
                args.push(v);
            }
            let gobs = self
                .formula_constraint_gobs
                .get(fc_idx)
                .copied()
                .unwrap_or(0.0);
            if want_grad {
                let (val, df) = fc.expr.eval_grad(&args);
                let resid = val - gobs;
                total_nll += 0.5 * (resid / fc.sigma).powi(2);
                let scale = resid / (fc.sigma * fc.sigma);
                for (&k, &d) in fc.args.iter().zip(&df) {
                    grad[k] += scale * d;
                }
            } else {
                let val = fc.expr.eval_value(&args);
                let resid = val - gobs;
                total_nll += 0.5 * (resid / fc.sigma).powi(2);
            }
        }

        // Dedicated Poisson, gmN, and RooGamma auxiliary constraints (unit weight in both normal & SumW2 modes).
        for cc in &self.count_constraints {
            if !cc.weight.is_finite() || cc.weight < 0.0 {
                return (f64::INFINITY, vec![0.0; n_params]);
            }
            if cc.weight == 0.0 {
                continue;
            }
            match &cc.kind {
                CountConstraintKind::Poisson { mean, obs } => {
                    let mu = mean.eval(params);
                    match poisson_deviance_and_pull(mu, *obs) {
                        Ok((dev, pull)) if dev.is_finite() => {
                            total_nll += cc.weight * dev;
                            if want_grad {
                                mean.accum_grad_at(&[], params, cc.weight * pull, &mut grad);
                            }
                        }
                        _ => return (f64::INFINITY, vec![0.0; n_params]),
                    }
                }
                CountConstraintKind::Gamma {
                    obs,
                    gamma,
                    beta,
                    mu,
                } => {
                    let gv = gamma.eval(params);
                    let bv = beta.eval(params);
                    let mv = mu.eval(params);
                    if !obs.is_finite()
                        || !gv.is_finite()
                        || !bv.is_finite()
                        || !mv.is_finite()
                        || gv <= 0.0
                        || bv <= 0.0
                    {
                        return (f64::INFINITY, vec![0.0; n_params]);
                    }
                    let y = *obs - mv;
                    if y <= 0.0 {
                        if y == 0.0 && (gv - 1.0).abs() == 0.0 {
                            total_nll += cc.weight * bv.ln();
                            if want_grad {
                                beta.accum_grad_at(&[], params, cc.weight / bv, &mut grad);
                            }
                            continue;
                        }
                        return (f64::INFINITY, vec![0.0; n_params]);
                    }
                    let u = y / bv;
                    let ln_u = u.ln();
                    let cnll = u - (gv - 1.0) * ln_u + ln_gamma(gv) + bv.ln();
                    if !cnll.is_finite() {
                        return (f64::INFINITY, vec![0.0; n_params]);
                    }
                    total_nll += cc.weight * cnll;
                    if want_grad {
                        let d_gamma = cc.weight * (digamma(gv) - ln_u);
                        let d_beta = cc.weight * (gv - u) / bv;
                        let d_mu = cc.weight * ((gv - 1.0) / y - 1.0 / bv);
                        gamma.accum_grad_at(&[], params, d_gamma, &mut grad);
                        beta.accum_grad_at(&[], params, d_beta, &mut grad);
                        mu.accum_grad_at(&[], params, d_mu, &mut grad);
                    }
                }
            }
        }

        // Correlated multivariate Gaussian auxiliary constraints (`RooMultiVarGaussian`).
        for mvg in &self.multivar_constraints {
            match mvg.nll_and_grad(params, want_grad, &mut grad) {
                Ok(cnll) if cnll.is_finite() => total_nll += cnll,
                _ => return (f64::INFINITY, vec![0.0; n_params]),
            }
        }

        if !total_nll.is_finite() || (want_grad && grad.iter().any(|g| !g.is_finite())) {
            return (f64::INFINITY, vec![0.0; n_params]);
        }
        (total_nll, grad)
    }
}

// ============================================================================
// Internal Channel Evaluators
// ============================================================================

/// Returns `true` iff every integrated observable coordinate `x[d]` (`0..domain.len()`) lies
/// within `[domain[d].0, domain[d].1]` (inclusive, matching RooFit `CutRange` semantics).
#[inline]
fn event_in_domain(x: &[f64], domain: &[(f64, f64)]) -> bool {
    for (d, &(lo, hi)) in domain.iter().enumerate() {
        let Some(&xv) = x.get(d) else {
            return false;
        };
        if !xv.is_finite() || xv < lo || xv > hi {
            return false;
        }
    }
    true
}

/// Returns `true` iff `x` lies inside `domain` AND (when `fit_ranges` is `Some`) `x[0]` falls
/// inside at least one active fit interval `[lo, hi]`.
#[inline]
fn event_in_fit_ranges(x: &[f64], domain: &[(f64, f64)], fit_ranges: Option<&[(f64, f64)]>) -> bool {
    if !event_in_domain(x, domain) {
        return false;
    }
    if let Some(ranges) = fit_ranges {
        let Some(&x0) = x.first() else {
            return false;
        };
        return ranges.iter().any(|&(lo, hi)| x0 >= lo && x0 <= hi);
    }
    true
}

/// Validate, sort, and merge overlapping `[lo, hi]` intervals into canonical disjoint intervals.
fn canonicalize_fit_ranges(ranges: &[(f64, f64)], ctx: &str) -> Result<Vec<(f64, f64)>, String> {
    if ranges.is_empty() {
        return Ok(Vec::new());
    }
    let mut sorted = Vec::with_capacity(ranges.len());
    for &(lo, hi) in ranges {
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!("{ctx}: require finite lo < hi, got [{lo}, {hi}]"));
        }
        sorted.push((lo, hi));
    }
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(sorted.len());
    for (lo, hi) in sorted {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1 {
                if hi > last.1 {
                    last.1 = hi;
                }
                continue;
            }
        }
        merged.push((lo, hi));
    }
    Ok(merged)
}

fn validate_multivar_constraint(
    mvg: &MultiVarGaussianConstraint,
    n_model_params: usize,
) -> Result<(), String> {
    if !mvg.weight.is_finite() || mvg.weight < 0.0 {
        return Err(format!(
            "multivar Gaussian constraint '{}' has invalid weight {}",
            mvg.name, mvg.weight
        ));
    }
    let d = mvg.dim;
    if d == 0 || mvg.vars.len() != d || mvg.gobs.len() != d || mvg.precision.len() != d * d {
        return Err(format!(
            "multivar Gaussian constraint '{}' dimension mismatch (dim={d}, vars={}, gobs={}, prec={})",
            mvg.name,
            mvg.vars.len(),
            mvg.gobs.len(),
            mvg.precision.len()
        ));
    }
    if mvg.gobs.iter().any(|v| !v.is_finite()) || mvg.precision.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "multivar Gaussian constraint '{}' has non-finite gobs or precision entry",
            mvg.name
        ));
    }
    let mut refs = Vec::new();
    mvg.collect_params(&mut refs);
    for idx in refs {
        if idx >= n_model_params {
            return Err(format!(
                "multivar Gaussian constraint '{}' references parameter index {idx} out of range (n={n_model_params})",
                mvg.name
            ));
        }
    }
    Ok(())
}

/// Count unbinned events lying strictly outside `domain` along any integrated observable.
fn count_out_of_domain(data: &UnbinnedDataset, domain: &[(f64, f64)]) -> usize {
    let n = data.num_events();
    let mut dropped = 0usize;
    for e in 0..n {
        let mut inside = true;
        for (d, &(lo, hi)) in domain.iter().enumerate() {
            let xv = data.columns[d][e];
            if !xv.is_finite() || xv < lo || xv > hi {
                inside = false;
                break;
            }
        }
        if !inside {
            dropped += 1;
        }
    }
    dropped
}

/// Filter an [`UnbinnedDataset`] to retain only events within `domain` along all integrated
/// observables (`0..domain.len()`), returning `(filtered_dataset, num_dropped)`.
fn filter_dataset_to_domain(
    data: &UnbinnedDataset,
    domain: &[(f64, f64)],
) -> Result<(UnbinnedDataset, usize), String> {
    let n = data.num_events();
    let n_obs = data.columns.len();
    let mut keep_indices = Vec::with_capacity(n);
    for e in 0..n {
        let mut inside = true;
        for (d, &(lo, hi)) in domain.iter().enumerate() {
            let xv = data.columns[d][e];
            if !xv.is_finite() || xv < lo || xv > hi {
                inside = false;
                break;
            }
        }
        if inside {
            keep_indices.push(e);
        }
    }
    let dropped = n - keep_indices.len();
    if dropped == 0 {
        return Ok((data.clone(), 0));
    }
    let mut cols = vec![Vec::with_capacity(keep_indices.len()); n_obs];
    for &e in &keep_indices {
        for (dst_col, src_col) in cols.iter_mut().zip(&data.columns) {
            dst_col.push(src_col[e]);
        }
    }
    let ds = UnbinnedDataset::from_columns(data.observable_names.clone(), cols)?;
    if let Some(ws) = &data.weights {
        let filtered_ws: Vec<f64> = keep_indices.iter().map(|&e| ws[e]).collect();
        Ok((ds.with_weights(filtered_ws)?, dropped))
    } else {
        Ok((ds, dropped))
    }
}

fn validate_channel(ch: &ParametricChannel, n_model_params: usize) -> Result<(), String> {
    match ch {
        ParametricChannel::Unbinned {
            name,
            observables,
            domain,
            components,
            data,
            ..
        } => {
            if observables.is_empty() {
                return Err(format!("unbinned channel '{name}' requires >= 1 observable"));
            }
            if domain.is_empty() || domain.len() > observables.len() {
                return Err(format!(
                    "unbinned channel '{name}' domain length ({}) must be in 1..={}",
                    domain.len(),
                    observables.len()
                ));
            }
            for (d, &(lo, hi)) in domain.iter().enumerate() {
                if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                    return Err(format!(
                        "unbinned channel '{name}' invalid domain[{d}] = [{lo}, {hi}]"
                    ));
                }
            }
            if components.is_empty() {
                return Err(format!("unbinned channel '{name}' requires >= 1 component"));
            }
            data.validate()?;
            if data.num_observables() != observables.len() {
                return Err(format!(
                    "unbinned channel '{name}' dataset has {} observables, channel declares {}",
                    data.num_observables(),
                    observables.len()
                ));
            }
            for c in components {
                validate_component_params(c, n_model_params)?;
            }
            Ok(())
        }
        ParametricChannel::BinnedParametric {
            name,
            bin_edges,
            components,
            data,
            ..
        } => {
            if bin_edges.len() < 2 {
                return Err(format!(
                    "binned parametric channel '{name}' requires >= 2 bin edges"
                ));
            }
            for w in bin_edges.windows(2) {
                if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                    return Err(format!(
                        "binned parametric channel '{name}' bin_edges must be strictly increasing, got {}..{}",
                        w[0], w[1]
                    ));
                }
            }
            if components.is_empty() {
                return Err(format!(
                    "binned parametric channel '{name}' requires >= 1 component"
                ));
            }
            data.validate()?;
            if data.bin_edges.len() != bin_edges.len()
                || data
                    .bin_edges
                    .iter()
                    .zip(bin_edges)
                    .any(|(a, b)| (a - b).abs() > 1e-12 * (1.0 + b.abs()))
            {
                return Err(format!(
                    "binned parametric channel '{name}' data.bin_edges do not match channel bin_edges"
                ));
            }
            for c in components {
                validate_component_params(c, n_model_params)?;
            }
            Ok(())
        }
        ParametricChannel::BinnedTemplate {
            name,
            model,
            param_map,
            skip_constraints,
            ..
        } => {
            if param_map.len() != model.names.len() {
                return Err(format!(
                    "BinnedTemplate channel '{name}' param_map length ({}) does not match internal model ({})",
                    param_map.len(),
                    model.names.len()
                ));
            }
            for (k, &global_idx) in param_map.iter().enumerate() {
                if global_idx >= n_model_params {
                    return Err(format!(
                        "BinnedTemplate channel '{name}' param_map[{k}] = {global_idx} out of range (n={n_model_params})"
                    ));
                }
            }
            for &ci in skip_constraints {
                if ci >= model.constraints.len() {
                    return Err(format!(
                        "BinnedTemplate channel '{name}' skip_constraints index {ci} out of range (model has {} constraints)",
                        model.constraints.len()
                    ));
                }
            }
            Ok(())
        }
    }
}

fn validate_count_constraint(cc: &CountConstraint, n_model_params: usize) -> Result<(), String> {
    if !cc.weight.is_finite() || cc.weight < 0.0 {
        return Err(format!(
            "count constraint '{}' has invalid weight {}",
            cc.name, cc.weight
        ));
    }
    match &cc.kind {
        CountConstraintKind::Poisson { obs, .. } => {
            if !obs.is_finite() || *obs < 0.0 {
                return Err(format!(
                    "Poisson count constraint '{}' has invalid observed count {obs}",
                    cc.name
                ));
            }
        }
        CountConstraintKind::Gamma { obs, .. } => {
            if !obs.is_finite() {
                return Err(format!(
                    "Gamma count constraint '{}' has non-finite observed value {obs}",
                    cc.name
                ));
            }
        }
    }
    let mut refs = Vec::new();
    cc.collect_params(&mut refs);
    for idx in refs {
        if idx >= n_model_params {
            return Err(format!(
                "count constraint '{}' references parameter index {idx} out of range (n={n_model_params})",
                cc.name
            ));
        }
    }
    Ok(())
}

fn validate_component_params(comp: &ParamComponent, n_model_params: usize) -> Result<(), String> {
    let mut refs = comp.pdf.active_params();
    comp.yield_ref.collect_params(&mut refs);
    for idx in refs {
        if idx >= n_model_params {
            return Err(format!(
                "component '{}' references parameter index {idx} out of range (n={n_model_params})",
                comp.name
            ));
        }
    }
    Ok(())
}

/// Whether `pdf`'s normalization integral $Z(\theta)$ is independent of per-event coordinates `x`
/// and satisfies `eval_norm(x) == eval_unnorm(x) / integral(domain)`.
fn pdf_has_constant_norm(pdf: &Pdf, domain_len: usize) -> bool {
    pdf.has_constant_norm(domain_len)
}

struct PreparedUnbinned<'a> {
    yields: Vec<f64>,
    n_tot: f64,
    pdfs: Vec<PreparedPdf<'a>>,
    shape_active: Vec<usize>,
}

/// Precompute per-component yields and [`PreparedPdf`] evaluators ONCE per parameter point
/// outside the event loop (`PDF-07`, `PDF-15`, `PDF-17`, `PDF-18`).
fn prepare_unbinned_components<'a>(
    components: &'a [ParamComponent],
    domain: &'a [(f64, f64)],
    params: &'a [f64],
    want_grad: bool,
) -> Result<PreparedUnbinned<'a>, String> {
    let n_comp = components.len();
    let mut yields = Vec::with_capacity(n_comp);
    let mut n_tot = 0.0_f64;
    let mut pdfs = Vec::with_capacity(n_comp);
    let mut shape_active = Vec::new();

    for comp in components {
        let nu = comp.yield_ref.eval(params);
        if !nu.is_finite() {
            return Err(format!("component '{}' has non-finite yield {nu}", comp.name));
        }
        yields.push(nu);
        n_tot += nu;

        let prep_pdf = comp.pdf.prepare(domain, params, want_grad)?;
        if want_grad {
            shape_active.extend_from_slice(prep_pdf.active_params());
        }
        pdfs.push(prep_pdf);
    }

    if want_grad {
        shape_active.sort_unstable();
        shape_active.dedup();
    }

    Ok(PreparedUnbinned {
        yields,
        n_tot,
        pdfs,
        shape_active,
    })
}

/// Inline small-buffer accumulator avoiding per-chunk heap allocations (and cross-thread
/// allocator lock contention) for typical unbinned models while scaling transparently to
/// arbitrary component/parameter counts.
enum SmallAccumVec<const N: usize> {
    Inline { len: usize, buf: [f64; N] },
    Heap(Vec<f64>),
}

impl<const N: usize> SmallAccumVec<N> {
    #[inline]
    fn zeros(len: usize) -> Self {
        if len <= N {
            Self::Inline {
                len,
                buf: [0.0_f64; N],
            }
        } else {
            Self::Heap(vec![0.0_f64; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline { len, buf } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

struct ChunkAccum {
    sum_ll: f64,
    sum_w: f64,
    sum_w_raw: f64,
    sum_w2_raw: f64,
    sum_s: SmallAccumVec<8>,
    grad_data: SmallAccumVec<16>,
}

/// Per-worker reusable scratch buffers initialized once per Rayon task via `map_init`.
///
/// Aligned to 128 bytes with inline small-buffer fast paths (`SmallAccumVec`) so hot per-event
/// writes (`x_ev`, `comp_p`, `ev_grad`, `pdf_scratch.leaf_grad`) live in cache-line-isolated
/// stack/inline storage with zero heap allocations and zero cross-core false sharing.
#[repr(align(128))]
struct UnbinnedChunkScratch {
    x_ev: SmallAccumVec<8>,
    comp_p: SmallAccumVec<8>,
    ev_grad: SmallAccumVec<32>,
    pdf_scratch: PreparedScratch,
}

impl UnbinnedChunkScratch {
    fn new(n_obs: usize, n_comp: usize, n_params: usize, has_shape_grad: bool) -> Self {
        Self {
            x_ev: SmallAccumVec::zeros(n_obs),
            comp_p: SmallAccumVec::zeros(n_comp),
            ev_grad: SmallAccumVec::zeros(if has_shape_grad { n_params } else { 0 }),
            pdf_scratch: PreparedScratch::new(n_params),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_unbinned_chunk(
    range: std::ops::Range<usize>,
    domain: &[(f64, f64)],
    fit_ranges: Option<&[(f64, f64)]>,
    data: &UnbinnedDataset,
    n_params: usize,
    prep: &PreparedUnbinned<'_>,
    want_grad: bool,
    weight_squared: bool,
    work: &mut UnbinnedChunkScratch,
) -> Result<ChunkAccum, String> {
    let n_comp = prep.pdfs.len();

    let mut sum_ll = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut sum_w_raw = 0.0_f64;
    let mut sum_w2_raw = 0.0_f64;
    let mut sum_s_buf = SmallAccumVec::<8>::zeros(n_comp);
    let mut grad_data_buf = SmallAccumVec::<16>::zeros(if want_grad { n_params } else { 0 });
    let sum_s = sum_s_buf.as_mut_slice();
    let grad_data = grad_data_buf.as_mut_slice();

    let x_ev = work.x_ev.as_mut_slice();
    let comp_p = work.comp_p.as_mut_slice();
    let ev_grad = work.ev_grad.as_mut_slice();
    let scratch = &mut work.pdf_scratch;
    let has_shape_grad = want_grad && !prep.shape_active.is_empty();

    for e in range {
        for (d, col) in data.columns.iter().enumerate() {
            x_ev[d] = col[e];
        }
        // PAR-01 / PAR-03: never evaluate events outside the declared domain or active fit_ranges.
        if !event_in_fit_ranges(x_ev, domain, fit_ranges) {
            continue;
        }
        let w_raw = data.weights.as_ref().map_or(1.0, |ws| ws[e]);
        let we = if weight_squared { w_raw * w_raw } else { w_raw };

        let mut f_e = 0.0_f64;
        if has_shape_grad && we != 0.0 {
            for &idx in &prep.shape_active {
                ev_grad[idx] = 0.0;
            }
            for (c, cp) in comp_p.iter_mut().enumerate() {
                let nu = prep.yields[c];
                let p_c = if nu != 0.0 {
                    prep.pdfs[c].eval_scaled_and_accum_grad(x_ev, nu, scratch, ev_grad)?
                } else {
                    prep.pdfs[c].eval(x_ev, scratch)?
                };
                *cp = p_c;
                f_e += nu * p_c;
            }
            if !f_e.is_finite() || f_e <= 0.0 {
                return Err(format!("non-positive unbinned mixture density {f_e} at event {e}"));
            }
            sum_ll += we * f_e.ln();
            sum_w += we;
            sum_w_raw += w_raw;
            sum_w2_raw += w_raw * w_raw;

            let inv_f = we / f_e;
            for (s, &cp) in sum_s.iter_mut().zip(comp_p.iter()) {
                *s += inv_f * cp;
            }
            for &idx in &prep.shape_active {
                grad_data[idx] -= inv_f * ev_grad[idx];
            }
        } else {
            for (c, cp) in comp_p.iter_mut().enumerate() {
                let p_c = prep.pdfs[c].eval(x_ev, scratch)?;
                *cp = p_c;
                f_e += prep.yields[c] * p_c;
            }
            if !f_e.is_finite() || f_e <= 0.0 {
                return Err(format!("non-positive unbinned mixture density {f_e} at event {e}"));
            }
            sum_ll += we * f_e.ln();
            sum_w += we;
            sum_w_raw += w_raw;
            sum_w2_raw += w_raw * w_raw;

            if want_grad && we != 0.0 {
                let inv_f = we / f_e;
                for (s, &cp) in sum_s.iter_mut().zip(comp_p.iter()) {
                    *s += inv_f * cp;
                }
            }
        }
    }

    Ok(ChunkAccum {
        sum_ll,
        sum_w,
        sum_w_raw,
        sum_w2_raw,
        sum_s: sum_s_buf,
        grad_data: grad_data_buf,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_unbinned_channel(
    components: &[ParamComponent],
    domain: &[(f64, f64)],
    data: &UnbinnedDataset,
    extended: bool,
    fit_ranges: Option<&[(f64, f64)]>,
    params: &[f64],
    grad_out: &mut [f64],
    weight_squared: bool,
) -> Result<f64, String> {
    let want_grad = !grad_out.is_empty();
    let n_comp = components.len();
    let n_events = data.num_events();
    let n_params = params.len();
    let prep = prepare_unbinned_components(components, domain, params, want_grad)?;

    // Compute per-component acceptance fractions f_c(U) = int_U p_c^{(D)}(x) dx and exact
    // gradients when active multi-interval fit_ranges are configured (PAR-03, PAR-19).
    let (comp_fracs, comp_dfracs, n_tot_eff) = if let Some(ranges) = fit_ranges {
        let mut fracs = Vec::with_capacity(n_comp);
        let mut dfracs = if want_grad {
            Vec::with_capacity(n_comp)
        } else {
            Vec::new()
        };
        let mut nu_sum = 0.0_f64;
        for (c, comp) in components.iter().enumerate() {
            let (fc, dfc) = comp
                .pdf
                .range_fraction_and_grad(domain, ranges, params, want_grad)?;
            if !fc.is_finite() || fc < 0.0 {
                return Err(format!(
                    "component '{}' has invalid fit-range acceptance fraction {fc}",
                    comp.name
                ));
            }
            nu_sum += prep.yields[c] * fc;
            fracs.push(fc);
            if want_grad {
                dfracs.push(dfc);
            }
        }
        (Some(fracs), dfracs, nu_sum)
    } else {
        (None, Vec::new(), prep.n_tot)
    };

    if !extended && (!n_tot_eff.is_finite() || n_tot_eff <= 0.0) {
        return Err(format!(
            "non-extended channel has non-positive total yield {n_tot_eff}"
        ));
    }
    if extended && n_events == 0 && n_tot_eff < 0.0 {
        return Err(format!(
            "extended channel with 0 events has negative total yield {n_tot_eff}"
        ));
    }

    let n_obs = data.columns.len();
    let has_shape_grad = want_grad && !prep.shape_active.is_empty();
    let (sum_ll, sum_w, sum_w_raw, sum_w2_raw, sum_s) = if n_events == 0 {
        (0.0, 0.0, 0.0, 0.0, vec![0.0; n_comp])
    } else if n_events >= PARALLEL_EVENT_THRESHOLD {
        let chunk_size = deterministic_unbinned_chunk_size(n_events);
        let n_chunks = n_events.div_ceil(chunk_size);
        let chunks: Result<Vec<ChunkAccum>, String> = (0..n_chunks)
            .into_par_iter()
            .map_init(
                || UnbinnedChunkScratch::new(n_obs, n_comp, n_params, has_shape_grad),
                |work, ci| {
                    let start = ci * chunk_size;
                    let end = (start + chunk_size).min(n_events);
                    eval_unbinned_chunk(
                        start..end,
                        domain,
                        fit_ranges,
                        data,
                        n_params,
                        &prep,
                        want_grad,
                        weight_squared,
                        work,
                    )
                },
            )
            .collect();
        let chunks = chunks?;
        // Deterministic sequential reduction over chunks in index order.
        let mut tot_ll = 0.0_f64;
        let mut tot_w = 0.0_f64;
        let mut tot_w_raw = 0.0_f64;
        let mut tot_w2_raw = 0.0_f64;
        let mut tot_s = vec![0.0_f64; n_comp];
        for ch in chunks {
            tot_ll += ch.sum_ll;
            tot_w += ch.sum_w;
            tot_w_raw += ch.sum_w_raw;
            tot_w2_raw += ch.sum_w2_raw;
            for (dst, &src) in tot_s.iter_mut().zip(ch.sum_s.as_slice()) {
                *dst += src;
            }
            if want_grad {
                for (dst, &src) in grad_out.iter_mut().zip(ch.grad_data.as_slice()) {
                    *dst += src;
                }
            }
        }
        (tot_ll, tot_w, tot_w_raw, tot_w2_raw, tot_s)
    } else {
        let mut work = UnbinnedChunkScratch::new(n_obs, n_comp, n_params, has_shape_grad);
        let ch = eval_unbinned_chunk(
            0..n_events,
            domain,
            fit_ranges,
            data,
            n_params,
            &prep,
            want_grad,
            weight_squared,
            &mut work,
        )?;
        if want_grad {
            for (dst, &src) in grad_out.iter_mut().zip(ch.grad_data.as_slice()) {
                *dst += src;
            }
        }
        (
            ch.sum_ll,
            ch.sum_w,
            ch.sum_w_raw,
            ch.sum_w2_raw,
            ch.sum_s.as_slice().to_vec(),
        )
    };

    // Extended term weight scaling in weight-squared (RooFit SumW2Error) mode:
    // ext_scale = sum(w^2) / sum(w) over in-range events when weighted, else 1.0.
    let ext_scale = if weight_squared && data.weights.is_some() {
        if sum_w_raw.abs() > 0.0 {
            sum_w2_raw / sum_w_raw
        } else {
            1.0
        }
    } else {
        1.0
    };

    let nll = if extended {
        ext_scale * n_tot_eff - sum_ll
    } else {
        sum_w * n_tot_eff.ln() - sum_ll
    };

    if want_grad {
        // Accumulate yield and acceptance-fraction gradients ONCE outside the event loop!
        // (Exact shape normalization derivatives -p * grad Z / Z are already included by PreparedPdf.)
        let scale_u = if extended {
            ext_scale
        } else {
            sum_w / n_tot_eff
        };
        if let Some(ref fracs) = comp_fracs {
            for (c, comp) in components.iter().enumerate() {
                comp.yield_ref
                    .accum_grad_at(&[], params, scale_u * fracs[c] - sum_s[c], grad_out);
                let fac = scale_u * prep.yields[c];
                if fac != 0.0 {
                    for (dst, &df_j) in grad_out.iter_mut().zip(&comp_dfracs[c]) {
                        *dst += fac * df_j;
                    }
                }
            }
        } else {
            for (c, comp) in components.iter().enumerate() {
                comp.yield_ref
                    .accum_grad_at(&[], params, scale_u - sum_s[c], grad_out);
            }
        }
    }

    Ok(nll)
}

/// Exact cancellation-free saturated Poisson half-deviance $\mu - n - n \ln(\mu / n)$ and
/// derivative $(\mu - n) / \mu$ with respect to $\mu$.
#[inline]
fn poisson_deviance_and_pull(mu: f64, n: f64) -> Result<(f64, f64), String> {
    if !mu.is_finite() {
        return Err(format!("non-finite expected bin yield {mu}"));
    }
    if n == 0.0 {
        if mu < -1e-12 {
            return Err(format!("negative expected bin yield {mu} for empty bin"));
        }
        return Ok((mu.max(0.0), 1.0));
    }
    if mu <= 0.0 {
        return Err(format!(
            "non-positive expected bin yield {mu} for bin with n={n}"
        ));
    }
    let delta = (mu - n) / n;
    let dev = if delta.abs() < 1e-4 {
        // delta - ln(1 + delta) = delta^2 * (1/2 - delta/3 + delta^2/4 - delta^3/5 + delta^4/6)
        let d2 = delta * delta;
        n * d2
            * (0.5
                + delta * (-1.0 / 3.0 + delta * (0.25 + delta * (-0.2 + delta * (1.0 / 6.0)))))
    } else if delta.abs() < 0.25 {
        n * (delta - delta.ln_1p())
    } else {
        mu - n - n * (mu / n).ln()
    };
    let pull = (mu - n) / mu;
    Ok((dev, pull))
}

#[derive(Default)]
struct BinnedEvalScratch {
    mu: Vec<f64>,
    dmu: Vec<f64>,
}

thread_local! {
    static BINNED_EVAL_SCRATCH: RefCell<BinnedEvalScratch> = RefCell::new(BinnedEvalScratch::default());
}

#[allow(clippy::too_many_arguments)]
fn eval_binned_parametric_channel_with_scratch(
    components: &[ParamComponent],
    bin_edges: &[f64],
    data: &BinnedParametricData,
    fit_ranges: Option<&[(f64, f64)]>,
    params: &[f64],
    grad_out: &mut [f64],
    weight_squared: bool,
    scratch: &mut BinnedEvalScratch,
) -> Result<f64, String> {
    let want_grad = !grad_out.is_empty();
    let n_bins = data.counts.len();
    let n_params = params.len();

    scratch.mu.resize(n_bins, 0.0);
    scratch.mu.fill(0.0);
    if want_grad {
        let flat_len = n_bins.saturating_mul(n_params);
        scratch.dmu.resize(flat_len, 0.0);
        scratch.dmu.fill(0.0);
    }

    for comp in components {
        let nu = comp.yield_ref.eval(params);
        if !nu.is_finite() {
            return Err(format!("component '{}' has non-finite yield {nu}", comp.name));
        }
        let (probs, grads) = comp.pdf.bin_integrals_opt_grad(bin_edges, params, want_grad)?;
        for b in 0..n_bins {
            let pb = probs[b];
            scratch.mu[b] += nu * pb;
            if want_grad {
                let row = &mut scratch.dmu[b * n_params..(b + 1) * n_params];
                comp.yield_ref.accum_grad_at(&[], params, pb, row);
                if nu != 0.0 {
                    for (dst, &g_bj) in row.iter_mut().zip(&grads[b]) {
                        *dst += nu * g_bj;
                    }
                }
            }
        }
    }

    let mut nll = 0.0_f64;
    for b in 0..n_bins {
        if let Some(ranges) = fit_ranges {
            let center = 0.5 * (bin_edges[b] + bin_edges[b + 1]);
            if !ranges.iter().any(|&(lo, hi)| center >= lo && center <= hi) {
                continue;
            }
        }
        let n_b = data.counts[b];
        let (dev, pull) = poisson_deviance_and_pull(scratch.mu[b], n_b)?;
        let bin_scale = if weight_squared {
            match &data.sumw2 {
                Some(s2) if n_b > 0.0 => s2[b] / n_b,
                _ => 1.0,
            }
        } else {
            1.0
        };
        nll += bin_scale * dev;
        if want_grad && bin_scale != 0.0 {
            let fac = bin_scale * pull;
            let row = &scratch.dmu[b * n_params..(b + 1) * n_params];
            for (dst, &d_bj) in grad_out.iter_mut().zip(row) {
                *dst += fac * d_bj;
            }
        }
    }
    Ok(nll)
}

#[allow(clippy::too_many_arguments)]
fn eval_binned_parametric_channel(
    components: &[ParamComponent],
    bin_edges: &[f64],
    data: &BinnedParametricData,
    fit_ranges: Option<&[(f64, f64)]>,
    params: &[f64],
    grad_out: &mut [f64],
    weight_squared: bool,
) -> Result<f64, String> {
    BINNED_EVAL_SCRATCH.with(|cell| {
        if let Ok(mut scratch) = cell.try_borrow_mut() {
            eval_binned_parametric_channel_with_scratch(
                components,
                bin_edges,
                data,
                fit_ranges,
                params,
                grad_out,
                weight_squared,
                &mut scratch,
            )
        } else {
            let mut fallback = BinnedEvalScratch::default();
            eval_binned_parametric_channel_with_scratch(
                components,
                bin_edges,
                data,
                fit_ranges,
                params,
                grad_out,
                weight_squared,
                &mut fallback,
            )
        }
    })
}

fn extract_sub_params(params: &[f64], param_map: &[usize]) -> Result<Vec<f64>, String> {
    let mut sub = Vec::with_capacity(param_map.len());
    for &idx in param_map {
        let &v = params
            .get(idx)
            .ok_or_else(|| format!("param_map index {idx} out of range"))?;
        sub.push(v);
    }
    Ok(sub)
}

fn eval_binned_template_channel(
    model: &Model,
    param_map: &[usize],
    skip_constraints: &[usize],
    masked: bool,
    params: &[f64],
    grad_out: &mut [f64],
) -> Result<f64, String> {
    let want_grad = !grad_out.is_empty();
    let sub_params = extract_sub_params(params, param_map)?;

    if masked {
        // When masked, skip all data Poisson terms while keeping private (non-skipped) constraints active.
        let mut nll = 0.0_f64;
        for (ci, c) in model.constraints.iter().enumerate() {
            if model.ignored_constraints.contains(&c.index) || skip_constraints.contains(&ci) {
                continue;
            }
            let (cnll, cgrad) = c.nll_and_grad(sub_params[c.index], model.gobs[c.index]);
            nll += cnll;
            if want_grad {
                grad_out[param_map[c.index]] += cgrad;
            }
        }
        for &k in &model.poisson {
            if model.ignored_constraints.contains(&k) {
                continue;
            }
            let (v, g_val) = (sub_params[k], model.gobs[k]);
            if v <= 0.0 {
                if g_val > 0.0 {
                    return Err("non-positive Poisson constraint parameter".into());
                }
                nll += v;
                if want_grad {
                    grad_out[param_map[k]] += 1.0;
                }
            } else {
                nll += v - g_val * v.ln();
                if want_grad {
                    grad_out[param_map[k]] += 1.0 - g_val / v;
                }
            }
        }
        for fc in &model.formula_constraints {
            let args: Vec<f64> = fc.args.iter().map(|&k| sub_params[k]).collect();
            let (val, df) = fc.expr.eval_grad(&args);
            nll += 0.5 * (val / fc.sigma).powi(2);
            if want_grad {
                let scale = val / (fc.sigma * fc.sigma);
                for (&k, &d) in fc.args.iter().zip(&df) {
                    grad_out[param_map[k]] += scale * d;
                }
            }
        }
        return Ok(nll);
    }

    let (mut sub_nll, mut sub_grad) = model.nll_and_grad(&sub_params);
    if !sub_nll.is_finite() {
        return Err("BinnedTemplate channel evaluated to non-finite NLL".into());
    }
    // Subtract skipped constraints already owned by ParametricModel to avoid double-counting.
    for &ci in skip_constraints {
        if let Some(c) = model.constraints.get(ci) {
            if !model.ignored_constraints.contains(&c.index) {
                let (cnll, cgrad) = c.nll_and_grad(sub_params[c.index], model.gobs[c.index]);
                sub_nll -= cnll;
                sub_grad[c.index] -= cgrad;
            }
        }
    }
    if want_grad {
        for (k, &global_idx) in param_map.iter().enumerate() {
            grad_out[global_idx] += sub_grad[k];
        }
    }
    Ok(sub_nll)
}

// ============================================================================
// 3. Optimization Engine (L-BFGS-B + Damped Newton with Strict Saddle Guard)
// ============================================================================

/// Configuration for [`fit_parametric_with`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParametricFitOptions {
    /// EDM convergence tolerance (`0.5 * g^T H^-1 g < tolerance`, default `1e-6`).
    pub tolerance: f64,
    /// Maximum damped Newton refinement iterations (default `50`).
    pub max_newton: usize,
    /// Compute RooFit-compatible `SumW2Error(true)` covariance $\Sigma = H_1^{-1} H_2 H_1^{-1}$
    /// for weighted datasets (default `false`).
    pub sumw2_error: bool,
    /// Compute asymptotically exact Huber–White / Langenbruch sandwich covariance
    /// $\Sigma = H^{-1} J H^{-1}$ via [`ParametricModel::sandwich_covariance`] for weighted
    /// datasets (matching RooFit `AsymptoticError(true)`, default `false`). Takes precedence over
    /// `sumw2_error` if both are enabled.
    pub asymptotic_error: bool,
    /// Invert the final Hessian and compute covariance / parameter errors / eigendecomposition (default `true`).
    pub compute_covariance: bool,
}

impl Default for ParametricFitOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_newton: 50,
            sumw2_error: false,
            asymptotic_error: false,
            compute_covariance: true,
        }
    }
}

/// Adaptive-step symmetrized Hessian via [`crate::fit::hessian_fg`] with per-coordinate step
/// $h_i = 10^{-5} \max(1, |x_i|)$ (clamped to narrow finite bounds if needed).
fn adaptive_hessian(
    fg: &crate::fit::ValueGradFn<'_>,
    x: &[f64],
    bounds: &[(f64, f64)],
) -> DMatrix<f64> {
    let n = x.len();
    if n == 0 {
        return DMatrix::zeros(0, 0);
    }
    let scales: Vec<f64> = (0..n)
        .map(|i| {
            let mut s = x[i].abs().max(1.0);
            let (lo, hi) = bounds[i];
            if lo.is_finite() && hi.is_finite() && hi > lo {
                // Keep 1e-5 * s <= 0.1 * (hi - lo) so narrow ranges always take interior steps.
                s = s.min((hi - lo) * 1e4).max(1e-12);
            }
            s
        })
        .collect();
    let u: Vec<f64> = (0..n).map(|i| x[i] / scales[i]).collect();
    let u_bounds: Vec<(f64, f64)> = (0..n)
        .map(|i| (bounds[i].0 / scales[i], bounds[i].1 / scales[i]))
        .collect();
    let fg_u = |u_pt: &[f64]| -> (f64, Vec<f64>) {
        let xp: Vec<f64> = (0..n).map(|i| u_pt[i] * scales[i]).collect();
        let (v, gr) = fg(&xp);
        let gu: Vec<f64> = (0..n).map(|i| gr[i] * scales[i]).collect();
        (v, gu)
    };
    let h_u = hessian_fg(&fg_u, &u, 1e-5, Some(&u_bounds));
    let mut h = DMatrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            h[(r, c)] = h_u[(r, c)] / (scales[r] * scales[c]);
        }
    }
    (&h + h.transpose()) * 0.5
}

/// Which free variables are held on a box bound by an outward-pointing gradient.
fn held_at_bound(x: &[f64], grad: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            let tol = 1e-12 * x[i].abs().max(1.0);
            (lo.is_finite() && x[i] <= lo + tol && grad[i] > 0.0)
                || (hi.is_finite() && x[i] >= hi - tol && grad[i] < 0.0)
        })
        .collect()
}

/// Extract principal submatrix on rows/cols where `keep[i]` is true.
fn submatrix(h: &DMatrix<f64>, keep: &[bool]) -> DMatrix<f64> {
    let idx: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
    DMatrix::from_fn(idx.len(), idx.len(), |r, c| h[(idx[r], idx[c])])
}

/// Minimum eigenvalue of a symmetric matrix (`1.0` if 0x0, `NaN` if any entry is non-finite).
fn smallest_eigenvalue(m: &DMatrix<f64>) -> f64 {
    if m.nrows() == 0 {
        return 1.0;
    }
    if m.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    m.clone()
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .fold(f64::INFINITY, |a, &b| {
            if a.is_nan() || b.is_nan() {
                f64::NAN
            } else {
                a.min(b)
            }
        })
}

/// Compute a safe Newton (or Levenberg–Marquardt regularized) step on the active-free subspace,
/// returning `(step_vec, raw_edm, is_positive_definite)`.
///
/// Strict saddle guard: `is_positive_definite` is `true` ONLY when `h_move` succeeds Cholesky
/// factorization (guaranteeing all eigenvalues $> 0$ and `edm >= 0`). When `h_move` is indefinite
/// or singular, shifts $H + \mu I$ until positive definite so Newton escapes saddle points cleanly.
fn solve_damped_newton_step(
    h_move: &DMatrix<f64>,
    g_move: &DVector<f64>,
) -> Option<(DVector<f64>, f64, bool)> {
    let m = g_move.len();
    if m == 0 {
        return Some((DVector::zeros(0), 0.0, true));
    }
    if h_move.iter().any(|v| !v.is_finite()) || g_move.iter().any(|v| !v.is_finite()) {
        return None;
    }

    // Fast path: unmodified symmetric positive-definite Cholesky solve.
    if let Some(chol) = h_move.clone().cholesky() {
        let step = chol.solve(g_move);
        if step.iter().all(|v| v.is_finite()) {
            let edm = 0.5 * g_move.dot(&step);
            if edm.is_finite() && edm >= 0.0 {
                return Some((step, edm, true));
            }
        }
    }

    // Indefinite / saddle / near-singular Hessian: shift diagonal until strictly positive definite.
    let min_eig = smallest_eigenvalue(h_move);
    let max_diag = (0..m)
        .map(|i| h_move[(i, i)].abs())
        .fold(1.0_f64, f64::max);
    let mut mu = if min_eig.is_finite() && min_eig < 0.0 {
        (-min_eig) * 1.5 + 1e-6 * max_diag
    } else {
        1e-6 * max_diag
    };
    for _ in 0..20 {
        let mut h_reg = h_move.clone();
        for i in 0..m {
            h_reg[(i, i)] += mu;
        }
        if let Some(chol) = h_reg.cholesky() {
            let step = chol.solve(g_move);
            if step.iter().all(|v| v.is_finite()) && g_move.dot(&step) > 0.0 {
                let reg_edm = 0.5 * g_move.dot(&step);
                return Some((step, reg_edm, false));
            }
        }
        mu *= 4.0;
    }
    // Fallback: normalized steepest descent step (still marked not positive definite).
    let g_norm = g_move.norm();
    if g_norm > 0.0 && g_norm.is_finite() {
        Some((g_move / g_norm, f64::INFINITY, false))
    } else {
        None
    }
}

/// Fit a [`ParametricModel`] with default [`ParametricFitOptions`] (`tolerance = 1e-6`, `max_newton = 50`,
/// `sumw2_error = false`, `compute_covariance = true`).
pub fn fit_parametric(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    fit_parametric_with(model, fixed, start, &ParametricFitOptions::default(), log)
}

/// Fit a [`ParametricModel`] with explicit [`ParametricFitOptions`]:
/// 1. Preconditioned L-BFGS-B (`crate::lbfgs::minimize`) with exact analytic gradients;
/// 2. Damped Newton polish with adaptive-step Hessian (`h_i = 1e-5 * max(1, |x_i|)`) and a strict
///    saddle guard (`edm >= 0.0 && edm < tolerance` AND positive-definite active-free Hessian);
/// 3. Optional Hesse or RooFit-compatible `SumW2Error(true)` covariance matrix.
pub fn fit_parametric_with(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    opts: &ParametricFitOptions,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let t0 = Instant::now();
    model.validate()?;

    let mut held: Vec<(usize, String, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        let Some(idx) = model.index(name) else {
            return Err(format!("cannot fix '{name}': no such parameter"));
        };
        if !val.is_finite() {
            return Err(format!("cannot fix '{name}' to non-finite value {val}"));
        }
        if let Some(entry) = held.iter_mut().find(|(i, _, _)| *i == idx) {
            entry.2 = *val;
        } else {
            held.push((idx, name.clone(), *val));
        }
    }
    for &k in &model.constant {
        if !held.iter().any(|(i, _, _)| *i == k) {
            held.push((k, model.names[k].clone(), model.initial[k]));
        }
    }

    let mut full = match start {
        Some(s) => {
            if s.len() != model.names.len() {
                return Err(format!(
                    "start vector length ({}) does not match model ({})",
                    s.len(),
                    model.names.len()
                ));
            }
            s.to_vec()
        }
        None => model.initial.clone(),
    };
    for &(idx, _, val) in &held {
        full[idx] = val;
    }

    let free: Vec<usize> = (0..model.names.len())
        .filter(|i| !held.iter().any(|(hi, _, _)| hi == i))
        .collect();
    let names: Vec<String> = free.iter().map(|&i| model.names[i].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();

    let expand = |x: &[f64]| -> Vec<f64> {
        let mut p = full.clone();
        for (k, &i) in free.iter().enumerate() {
            p[i] = x[k];
        }
        p
    };
    let fg = |x: &[f64]| -> (f64, Vec<f64>) {
        let (v, gr) = model.nll_and_grad(&expand(x));
        (v, free.iter().map(|&i| gr[i]).collect())
    };

    let fixed_text: Vec<String> = held
        .iter()
        .map(|(_, k, v)| format!("{k}={}", g(*v, 6)))
        .collect();
    log(&format!(
        "parametric fit: {} free parameters, {} fixed ({})",
        names.len(),
        held.len(),
        fixed_text.join(", ")
    ));

    let mut warnings: Vec<String> = model.warnings.clone();
    for ch in &model.channels {
        if let ParametricChannel::Unbinned {
            name,
            domain,
            data,
            masked,
            ..
        } = ch
        {
            if !*masked {
                let n_out = count_out_of_domain(data, domain);
                if n_out > 0 {
                    warnings.push(format!(
                        "channel '{name}': ignoring {n_out} unbinned event(s) strictly outside observable domain {domain:?} (RooFit CutRange semantics)"
                    ));
                }
            }
        }
    }
    if opts.compute_covariance
        && model.has_weighted_channels()
        && !opts.sumw2_error
        && !opts.asymptotic_error
    {
        warnings.push(
            "weighted dataset fitted without --sumw2 or --asymptotic-error: reported Hesse errors assume unweighted Poisson counts and may misestimate uncertainty"
                .to_string(),
        );
    }

    let mut x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if x0.is_empty() {
        let nll = fg(&x0).0;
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
            point: full,
            at_bound: Vec::new(),
            hessian_method: crate::fit::HessianMethod::FdStraddle,
            kink_sites: Vec::new(),
        });
    }

    // Clamp starting point and rescue non-finite start by trying POIs at 0 (clamped) or initial.
    let x0_clamped: Vec<f64> = x0
        .iter()
        .zip(&bounds)
        .map(|(&v, &(lo, hi))| v.clamp(lo, hi))
        .collect();
    if !fg(&x0_clamped).0.is_finite() {
        let mut alt = x0_clamped.clone();
        for (k, &idx) in free.iter().enumerate() {
            if model.pois.contains(&idx) {
                let (lo, hi) = bounds[k];
                alt[k] = 0.0_f64.clamp(lo, hi);
            }
        }
        if fg(&alt).0.is_finite() {
            x0 = alt;
        } else {
            let init_free: Vec<f64> = free
                .iter()
                .zip(&bounds)
                .map(|(&i, &(lo, hi))| model.initial[i].clamp(lo, hi))
                .collect();
            if fg(&init_free).0.is_finite() {
                x0 = init_free;
            } else {
                x0 = x0_clamped;
            }
        }
    } else {
        x0 = x0_clamped;
    }

    let n = x0.len();

    // Scale-preconditioned L-BFGS-B so parameters spanning many orders of magnitude
    // (e.g. exponential slope ~ -0.04 alongside background yield ~ 5000) converge rapidly.
    let lbfgs_scales: Vec<f64> = (0..n)
        .map(|i| {
            let v = x0[i].abs();
            if v > 0.0 {
                v.clamp(1e-2, 1e4)
            } else {
                let (lo, hi) = bounds[i];
                if lo.is_finite() && hi.is_finite() && hi > lo {
                    (0.1 * (hi - lo)).clamp(1e-2, 1e4)
                } else {
                    1.0
                }
            }
        })
        .collect();
    let u0: Vec<f64> = (0..n).map(|i| x0[i] / lbfgs_scales[i]).collect();
    let u_bounds: Vec<(f64, f64)> = (0..n)
        .map(|i| (bounds[i].0 / lbfgs_scales[i], bounds[i].1 / lbfgs_scales[i]))
        .collect();
    let mut fg_scaled = |u: &[f64]| -> (f64, Vec<f64>) {
        let xp: Vec<f64> = (0..n).map(|i| u[i] * lbfgs_scales[i]).collect();
        let (v, gr) = fg(&xp);
        let gu: Vec<f64> = (0..n).map(|i| gr[i] * lbfgs_scales[i]).collect();
        (v, gu)
    };
    let lbfgs_res = lbfgs::minimize(&mut fg_scaled, &u0, &u_bounds, &lbfgs::Options::default());
    let mut x: Vec<f64> = (0..n)
        .map(|i| (lbfgs_res.x[i] * lbfgs_scales[i]).clamp(bounds[i].0, bounds[i].1))
        .collect();
    log(&format!(
        "  L-BFGS-B: {} iterations, NLL {:.6}, {}",
        lbfgs_res.iterations, lbfgs_res.f, lbfgs_res.message
    ));

    let clip = |v: Vec<f64>| -> Vec<f64> {
        v.iter()
            .zip(&bounds)
            .map(|(&val, &(lo, hi))| {
                if val < lo {
                    lo
                } else if val > hi {
                    hi
                } else {
                    val
                }
            })
            .collect()
    };

    let mut edm = f64::INFINITY;
    let mut h = DMatrix::zeros(n, n);
    let mut has_h = false;
    let mut steps = 0usize;
    let mut skipped_hessian_clean = false;

    let projected_grad_norm = |xv: &[f64], gv: &[f64], bnds: &[(f64, f64)]| -> f64 {
        xv.iter()
            .zip(gv)
            .zip(bnds)
            .map(|((&xi, &gi), &(lo, hi))| ((xi - gi).clamp(lo, hi) - xi).abs())
            .fold(0.0_f64, f64::max)
    };
    let pg_tol = 1e-6_f64.min(opts.tolerance);

    // Recover (f_cur, gr_cur) directly from L-BFGS-B without a redundant evaluation unless
    // final clamping shifted x.
    let clamped_shift = (0..n).any(|i| (x[i] - lbfgs_res.x[i] * lbfgs_scales[i]).abs() > 0.0);
    let (mut f_cur, mut gr_cur) = if !clamped_shift && lbfgs_res.f.is_finite() {
        let gr_unscaled: Vec<f64> = (0..n)
            .map(|i| lbfgs_res.gradient[i] / lbfgs_scales[i])
            .collect();
        (lbfgs_res.f, gr_unscaled)
    } else {
        fg(&x)
    };

    let check_pg_clean = |xv: &[f64], gv: &[f64]| -> Option<f64> {
        if !gv.iter().all(|v| v.is_finite()) {
            return None;
        }
        let pg_unscaled = projected_grad_norm(xv, gv, &bounds);
        let pg_scaled = (0..n)
            .map(|i| {
                let ui = xv[i] / lbfgs_scales[i];
                let gi = gv[i] * lbfgs_scales[i];
                let (ulo, uhi) = u_bounds[i];
                ((ui - gi).clamp(ulo, uhi) - ui).abs()
            })
            .fold(0.0_f64, f64::max);
        if pg_scaled <= pg_tol && pg_unscaled <= pg_tol {
            Some(0.5 * pg_scaled * pg_scaled)
        } else {
            None
        }
    };

    // PAR-18: When covariance is not requested (profile scans, limits, discrete candidates, toys)
    // and L-BFGS-B already descended (`iterations > 0`, preserving the saddle guard at `x0`) to
    // a point with small projected gradient (<= 1e-6, including when More-Thuente line search
    // stops at machine precision near the exact minimum), skip the 2n-gradient FD-Hessian Newton
    // loop completely.
    if !opts.compute_covariance
        && f_cur.is_finite()
        && lbfgs_res.iterations > 0
        && (lbfgs_res.message.starts_with("CONVERGENCE")
            || lbfgs_res.message.contains("LINE SEARCH"))
    {
        if let Some(proxy_edm) = check_pg_clean(&x, &gr_cur) {
            edm = proxy_edm;
            skipped_hessian_clean = true;
        }
    }

    if !skipped_hessian_clean && f_cur.is_finite() {
        for it in 0..opts.max_newton {
            steps = it + 1;
            let f_old = f_cur;
            if !f_old.is_finite() || gr_cur.iter().any(|c| !c.is_finite()) {
                break;
            }
            h = adaptive_hessian(&fg, &x, &bounds);
            has_h = true;

            let held_flags = held_at_bound(&x, &gr_cur, &bounds);
            let moving: Vec<usize> = (0..n).filter(|&i| !held_flags[i]).collect();
            let g_move = DVector::from_fn(moving.len(), |r, _| gr_cur[moving[r]]);
            let keep: Vec<bool> = held_flags.iter().map(|b| !b).collect();
            let h_move = submatrix(&h, &keep);

            let Some((step_move, step_edm, is_pd)) = solve_damped_newton_step(&h_move, &g_move)
            else {
                log("  Newton: singular Hessian, stopping");
                break;
            };

            if is_pd {
                edm = step_edm;
                // Strict saddle guard: require BOTH edm >= 0.0 && edm < tol AND positive-definite Hessian.
                if edm.is_finite() && edm >= 0.0 && edm < opts.tolerance {
                    break;
                }
            } else {
                edm = f64::INFINITY;
            }

            let mut step = vec![0.0_f64; n];
            for (r, &i) in moving.iter().enumerate() {
                step[i] = step_move[r];
            }

            let mut scale = 1.0_f64;
            let mut new_x = clip((0..n).map(|i| x[i] - step[i]).collect());
            let (mut f_new, mut gr_new) = fg(&new_x);
            while (!f_new.is_finite() || f_new > f_old) && scale > 1e-6 {
                scale *= 0.5;
                new_x = clip((0..n).map(|i| x[i] - scale * step[i]).collect());
                let (fn_i, gn_i) = fg(&new_x);
                f_new = fn_i;
                gr_new = gn_i;
            }
            if f_new.is_finite() && f_new <= f_old {
                let moved = new_x
                    .iter()
                    .zip(&x)
                    .any(|(&a, &b)| (a - b).abs() > 1e-15 * (1.0 + b.abs()));
                x = new_x;
                f_cur = f_new;
                gr_cur = gr_new;
                // PAR-18: After a Newton polish step when covariance is not requested, stop
                // immediately if projected gradient is clean rather than rebuilding a trailing FD Hessian.
                if !opts.compute_covariance {
                    if let Some(proxy_edm) = check_pg_clean(&x, &gr_cur) {
                        edm = proxy_edm;
                        skipped_hessian_clean = true;
                        break;
                    }
                }
                if !moved && is_pd && edm.is_finite() && edm >= 0.0 && edm < opts.tolerance {
                    break;
                }
                if !moved && f_new == f_old {
                    // Refresh Hessian at the stationary point before giving up.
                    break;
                }
            } else {
                break;
            }
        }
    }

    let (nll, final_grad) = (f_cur, gr_cur);
    if nll.is_finite()
        && !skipped_hessian_clean
        && (opts.compute_covariance && (!has_h || opts.max_newton == 0))
    {
        h = adaptive_hessian(&fg, &x, &bounds);
        has_h = true;
    }

    // Recompute final EDM at the final `x` if we stepped on the last Newton iteration.
    let h_finite = has_h && nll.is_finite() && h.iter().all(|v| v.is_finite());
    let held_flags = held_at_bound(&x, &final_grad, &bounds);
    let at_bound: Vec<String> = (0..n)
        .filter(|&i| held_flags[i])
        .map(|i| names[i].clone())
        .collect();

    if h_finite && !edm.is_finite() {
        let moving: Vec<usize> = (0..n).filter(|&i| !held_flags[i]).collect();
        let g_move = DVector::from_fn(moving.len(), |r, _| final_grad[moving[r]]);
        let keep: Vec<bool> = held_flags.iter().map(|b| !b).collect();
        let h_move = submatrix(&h, &keep);
        if let Some((_, final_edm, true)) = solve_damped_newton_step(&h_move, &g_move) {
            edm = final_edm;
        }
    }

    log(&format!("  Newton: {steps} step(s), EDM {}", g(edm, 3)));

    let (eigenvalues, eigenvectors, smallest, free_smallest) = if h_finite {
        let eigen = h.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        let eigenvalues: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
        let eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);
        let smallest = eigenvalues.first().copied().unwrap_or(f64::NAN);
        let free_smallest = if held_flags.iter().all(|&b| b) {
            1.0
        } else {
            let keep: Vec<bool> = held_flags.iter().map(|b| !b).collect();
            smallest_eigenvalue(&submatrix(&h, &keep))
        };
        (eigenvalues, eigenvectors, smallest, free_smallest)
    } else {
        (
            vec![f64::NAN; n],
            DMatrix::from_element(n, n, f64::NAN),
            f64::NAN,
            f64::NAN,
        )
    };

    let converged = if skipped_hessian_clean {
        nll.is_finite() && edm.is_finite() && edm >= 0.0 && edm < opts.tolerance
    } else {
        nll.is_finite()
            && edm.is_finite()
            && edm >= 0.0
            && edm < opts.tolerance
            && free_smallest > 0.0
    };

    let point = expand(&x);

    // PAR-11 & PAR-12: Exclude parameters held at active bounds before inverting the Hessian
    // (zeroing held rows/cols, matching `fit.rs` EXT-26 / Minuit), slice H2 identically under
    // `--sumw2`, wire `opts.asymptotic_error` to `sandwich_covariance`, and never clamp negative
    // diagonal variances to 0.0 (return NaN + warning).
    let (covariance, errors) = if h_finite && opts.compute_covariance {
        let free_idx: Vec<usize> = (0..n).filter(|&i| !held_flags[i]).collect();
        let free_model_idx: Vec<usize> = free_idx.iter().map(|&i| free[i]).collect();
        if free_idx.is_empty() {
            (DMatrix::zeros(n, n), vec![0.0; n])
        } else {
            let nf = free_idx.len();
            let h_free = DMatrix::from_fn(nf, nf, |r, c| h[(free_idx[r], free_idx[c])]);
            match h_free.clone().try_inverse() {
                Some(h_inv_raw) => {
                    let h_inv = (&h_inv_raw + h_inv_raw.transpose()) * 0.5;
                    let cov_free = if opts.asymptotic_error && model.has_weighted_channels() {
                        if opts.sumw2_error {
                            warnings.push(
                                "both asymptotic_error and sumw2_error were requested; using exact Huber-White sandwich covariance (asymptotic_error)"
                                    .to_string(),
                            );
                        }
                        match model.sandwich_covariance(&point, &free_model_idx, &h_inv) {
                            Ok(c) => c,
                            Err(e) => {
                                warnings.push(format!(
                                    "asymptotic_error sandwich covariance failed: {e}"
                                ));
                                DMatrix::from_element(nf, nf, f64::NAN)
                            }
                        }
                    } else if opts.sumw2_error && model.has_weighted_channels() {
                        let x_free: Vec<f64> = free_idx.iter().map(|&i| x[i]).collect();
                        let bounds_free: Vec<(f64, f64)> =
                            free_idx.iter().map(|&i| bounds[i]).collect();
                        let fg_w2 = |xf: &[f64]| -> (f64, Vec<f64>) {
                            let mut x_all = x.clone();
                            for (k, &fi) in free_idx.iter().enumerate() {
                                x_all[fi] = xf[k];
                            }
                            let (v, gr) = model.nll_and_grad_weight_squared(&expand(&x_all));
                            (v, free_model_idx.iter().map(|&gi| gr[gi]).collect())
                        };
                        let h2_free = adaptive_hessian(&fg_w2, &x_free, &bounds_free);
                        if h2_free.iter().all(|v| v.is_finite()) {
                            let raw = &h_inv * &h2_free * &h_inv;
                            (&raw + raw.transpose()) * 0.5
                        } else {
                            warnings.push(
                                "weight-squared Hessian H2 contains non-finite entries; SumW2 covariance unavailable"
                                    .to_string(),
                            );
                            DMatrix::from_element(nf, nf, f64::NAN)
                        }
                    } else {
                        h_inv
                    };

                    let mut cov = DMatrix::zeros(n, n);
                    for (r, &i) in free_idx.iter().enumerate() {
                        for (c, &j) in free_idx.iter().enumerate() {
                            cov[(i, j)] = cov_free[(r, c)];
                        }
                    }
                    let mut has_neg_var = false;
                    let errors = (0..n)
                        .map(|i| {
                            if held_flags[i] {
                                0.0
                            } else {
                                let diag = cov[(i, i)];
                                if diag.is_finite() && diag >= 0.0 {
                                    diag.sqrt()
                                } else {
                                    if diag.is_finite() && diag < 0.0 {
                                        has_neg_var = true;
                                    }
                                    f64::NAN
                                }
                            }
                        })
                        .collect();
                    if has_neg_var {
                        warnings.push(
                            "covariance matrix has negative diagonal variance(s); corresponding parameter errors set to NaN (non-positive-definite Hessian)"
                                .to_string(),
                        );
                    }
                    (cov, errors)
                }
                None => {
                    warnings.push(
                        "active-free Hessian is singular; covariance and parameter errors set to NaN"
                            .to_string(),
                    );
                    (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n])
                }
            }
        }
    } else {
        (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n])
    };

    let mut message = if converged {
        "converged".to_string()
    } else if !nll.is_finite() {
        "NLL is not finite".to_string()
    } else if !skipped_hessian_clean && (free_smallest <= 0.0 || free_smallest.is_nan()) {
        "Hessian not positive definite".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }

    let seconds = t0.elapsed().as_secs_f64();
    log(&format!(
        "  {message}; NLL {nll:.6}; smallest Hessian eigenvalue {}; {seconds:.2} s",
        g(smallest, 3)
    ));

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
        hessian_method: crate::fit::HessianMethod::FdStraddle,
        kink_sites: Vec::new(),
    })
}

// ============================================================================
// 4. Asimov & Frequentist Toy Generation
// ============================================================================

/// Maximum number of conditioning events retained directly in a conditional Asimov dataset
/// before switching to permutation-invariant quantile-spaced representative conditioning values.
const COND_ASIMOV_MAX_EVENTS: usize = 256;

/// Maximum per-component Asimov quadrature normalization closure tolerance `|sum_i w_i p_c(x_i) - 1|`.
const ASIMOV_CLOSURE_TOL: f64 = 1e-9;

/// Maximum panel bisection discrepancy tolerance (GL8 on panel vs GL8 on its two halves).
const ASIMOV_ADAPT_TOL: f64 = 1e-10;

/// Maximum tensor-product quadrature node budget for multi-dimensional (`n_dom >= 2`) Asimov meshes.
const ASIMOV_MAX_TENSOR_NODES: usize = 250_000;

/// Maximum total Asimov points allowed for conditional (`n_dom < n_obs`) channels.
const ASIMOV_MAX_COND_POINTS: usize = 500_000;

/// Emit 8-point Gauss–Legendre nodes `(x_i, w_i)` on a single panel `[a, b]`.
#[inline]
fn gl8_panel_push(a: f64, b: f64, out: &mut Vec<(f64, f64)>) {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    if half <= 0.0 {
        return;
    }
    for &(xi, wi) in GL8_HALF.iter().rev() {
        out.push((mid - half * xi, half * wi));
    }
    for &(xi, wi) in &GL8_HALF {
        out.push((mid + half * xi, half * wi));
    }
}

/// Integrate `f` on `[a, b]` with 8-point Gauss–Legendre quadrature.
#[inline]
fn gl8_panel_int<F: FnMut(f64) -> f64>(f: &mut F, a: f64, b: f64) -> f64 {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    if half <= 0.0 {
        return 0.0;
    }
    let mut s = 0.0_f64;
    for &(xi, wi) in &GL8_HALF {
        s += wi * (f(mid - half * xi) + f(mid + half * xi));
    }
    s * half
}

/// Convert sorted panel edges into composite 8-point Gauss–Legendre `(x, w)` nodes.
fn gl8_nodes_from_edges(edges: &[f64]) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity(edges.len().saturating_sub(1) * 8);
    for w in edges.windows(2) {
        if w[1] > w[0] {
            gl8_panel_push(w[0], w[1], &mut nodes);
        }
    }
    nodes
}

/// Fast cached normalized-density evaluator for an unbinned component during Asimov generation,
/// backed by [`PreparedPdf`] so arbitrarily nested `AddPdf`, `ProdPdf`, `ParametricShapeBinPdf`,
/// `SumTwoExpPdf`, `FftConvPdf`, and `ModZPdf` avoid redundant per-node integrals.
struct AsimovCompEval<'a> {
    prep: PreparedPdf<'a>,
}

impl<'a> AsimovCompEval<'a> {
    fn from_prepared(prep: PreparedPdf<'a>) -> Self {
        Self { prep }
    }

    fn build(
        comp: &'a ParamComponent,
        domain: &'a [(f64, f64)],
        params: &'a [f64],
    ) -> Result<Self, String> {
        Ok(Self {
            prep: comp.pdf.prepare(domain, params, false)?,
        })
    }

    #[inline]
    fn eval(&self, x: &[f64], _domain: &[(f64, f64)], _params: &[f64]) -> Result<f64, String> {
        let mut scratch = PreparedScratch::default();
        self.prep.eval(x, &mut scratch)
    }
}

/// Collect quadrature peak features and exact breakpoints along `axis`, recursing through `Add`
/// and `Prod`, while emitting only exact bin edges (no redundant graded expansion inside flat bins)
/// for piecewise-polynomial `HistPdf` and `ParametricShapeBinPdf`.
fn collect_quadrature_features(
    pdf: &Pdf,
    axis: usize,
    cond_x: &[f64],
    domain: &[(f64, f64)],
    params: &[f64],
    out_feats: &mut Vec<(f64, f64)>,
    out_bps: &mut Vec<f64>,
) {
    match pdf {
        Pdf::Add(a) => {
            for child in &a.pdfs {
                collect_quadrature_features(child, axis, cond_x, domain, params, out_feats, out_bps);
            }
        }
        Pdf::Prod(p) => {
            for f in &p.factors {
                if f.pdf.observables().contains(&axis) {
                    collect_quadrature_features(
                        &f.pdf, axis, cond_x, domain, params, out_feats, out_bps,
                    );
                }
            }
        }
        Pdf::Hist(h) => {
            out_bps.extend(h.breakpoints_at(axis));
        }
        Pdf::ParametricShapeBin(b) => {
            if b.pdf.observables().contains(&axis) {
                out_bps.extend_from_slice(&b.bin_edges);
            }
        }
        leaf => {
            out_feats.extend(leaf.features_at(axis, cond_x, domain, params));
            out_bps.extend(leaf.breakpoints_at(axis, cond_x, domain, params));
        }
    }
}

/// Collect all leaf PDFs acting on `axis` (recursing through `Add` and `Prod`), excluding
/// fixed-bin histogram PDFs (`Hist`, `ParametricShapeBin`) whose breakpoints do not move with
/// shape parameters.
fn collect_shape_leaves_on_axis<'a>(pdf: &'a Pdf, axis: usize, out: &mut Vec<&'a Pdf>) {
    match pdf {
        Pdf::Add(a) => {
            for child in &a.pdfs {
                collect_shape_leaves_on_axis(child, axis, out);
            }
        }
        Pdf::Prod(p) => {
            for f in &p.factors {
                if f.pdf.observables().contains(&axis) {
                    collect_shape_leaves_on_axis(&f.pdf, axis, out);
                }
            }
        }
        Pdf::Hist(_) | Pdf::ParametricShapeBin(_) => {}
        leaf => {
            if leaf.observables().contains(&axis) {
                out.push(leaf);
            }
        }
    }
}

/// Reachable sweep range `[lo, hi]` for a non-constant floating parameter `p` around `nominal_val`,
/// honoring both finite parameter bounds and Gaussian constraints (covering `±10σ` when constrained
/// so narrow floating resonances cannot escape into coarse regions during profile fits or ±2σ bands).
fn floating_param_sweep_range(
    model: &ParametricModel,
    p: usize,
    nominal_val: f64,
) -> Option<(f64, f64)> {
    if p >= model.names.len() || model.constant.contains(&p) || !nominal_val.is_finite() {
        return None;
    }
    let (b_lo, b_hi) = model.bounds[p];
    if b_lo.is_nan() || b_hi.is_nan() || b_lo >= b_hi {
        return None;
    }
    let (lo, hi) = if let Some(c) = model.constraints.iter().find(|c| c.index == p) {
        let s_dn = c.sigma_down.abs();
        let s_up = c.sigma_up.abs();
        let k_sigma = 10.0_f64;
        let lo = if s_dn.is_finite() && s_dn > 0.0 {
            b_lo.max(nominal_val - k_sigma * s_dn)
        } else {
            b_lo
        };
        let hi = if s_up.is_finite() && s_up > 0.0 {
            b_hi.min(nominal_val + k_sigma * s_up)
        } else {
            b_hi
        };
        (lo, hi)
    } else if b_lo.is_finite() && b_hi.is_finite() && (b_hi - b_lo) <= 1e12 {
        (b_lo, b_hi)
    } else {
        let span = nominal_val.abs().max(1.0);
        let lo = if b_lo.is_finite() && (nominal_val - b_lo) <= 1e12 {
            b_lo
        } else {
            b_lo.max(nominal_val - span)
        };
        let hi = if b_hi.is_finite() && (b_hi - nominal_val) <= 1e12 {
            b_hi
        } else {
            b_hi.min(nominal_val + span)
        };
        (lo, hi)
    };
    if lo.is_finite() && hi.is_finite() && hi > lo + 1e-15 {
        Some((lo, hi))
    } else {
        None
    }
}

/// Inspect all non-constant floating shape parameters influencing leaf PDFs on `axis` (`EXT-23`),
/// collecting moving-peak corridors `(corr_lo, corr_hi, min_scale)` and narrowing stationary peaks
/// so the Asimov quadrature mesh stays accurate across the entire reachable parameter space.
#[allow(clippy::too_many_arguments)]
fn collect_floating_shape_corridors(
    model: &ParametricModel,
    components: &[ParamComponent],
    axis: usize,
    probe_coords: &[Vec<f64>],
    domain: &[(f64, f64)],
    params: &[f64],
    out_feats: &mut Vec<(f64, f64)>,
    out_bps: &mut Vec<f64>,
    out_corridors: &mut Vec<(f64, f64, f64)>,
) {
    let (dom_lo, dom_hi) = domain[axis];
    if !dom_lo.is_finite() || !dom_hi.is_finite() || dom_hi <= dom_lo {
        return;
    }
    let mut leaves: Vec<&Pdf> = Vec::new();
    for comp in components {
        collect_shape_leaves_on_axis(&comp.pdf, axis, &mut leaves);
    }

    const N_SWEEP: usize = 8;
    let mut p_vec = params.to_vec();

    for leaf in leaves {
        let mut leaf_floating: Vec<usize> = leaf
            .active_params()
            .into_iter()
            .filter(|&p| floating_param_sweep_range(model, p, params[p]).is_some())
            .collect();
        leaf_floating.sort_unstable();
        leaf_floating.dedup();
        if leaf_floating.is_empty() {
            continue;
        }

        for probe in probe_coords {
            let nom_feats: Vec<(f64, f64)> = leaf
                .features_at(axis, probe, domain, params)
                .into_iter()
                .filter(|&(c, s)| c.is_finite() && s.is_finite() && s > 0.0)
                .collect();
            let n_slots = nom_feats.len().max(1);
            // Track combined additive shifts across multiple floating params for each feature slot.
            let mut slot_c_nom: Vec<Option<f64>> = (0..n_slots)
                .map(|j| nom_feats.get(j).map(|&(c, _)| c))
                .collect();
            let mut slot_delta_lo = vec![0.0_f64; n_slots];
            let mut slot_delta_hi = vec![0.0_f64; n_slots];
            let mut slot_c_min = vec![f64::INFINITY; n_slots];
            let mut slot_c_max = vec![f64::NEG_INFINITY; n_slots];
            let mut slot_s_min: Vec<f64> = (0..n_slots)
                .map(|j| nom_feats.get(j).map_or(f64::INFINITY, |&(_, s)| s))
                .collect();
            for (j, &(c, _)) in nom_feats.iter().enumerate() {
                slot_c_min[j] = c;
                slot_c_max[j] = c;
            }

            for &p in &leaf_floating {
                let Some((r_lo, r_hi)) = floating_param_sweep_range(model, p, params[p]) else {
                    continue;
                };
                let orig = p_vec[p];
                let mut p_c_min = vec![f64::INFINITY; n_slots];
                let mut p_c_max = vec![f64::NEG_INFINITY; n_slots];
                for step in 0..=N_SWEEP {
                    let frac = step as f64 / N_SWEEP as f64;
                    let v = r_lo + frac * (r_hi - r_lo);
                    p_vec[p] = v;
                    let sf: Vec<(f64, f64)> = leaf
                        .features_at(axis, probe, domain, &p_vec)
                        .into_iter()
                        .filter(|&(c, s)| c.is_finite() && s.is_finite() && s > 0.0)
                        .collect();
                    let sb = leaf.breakpoints_at(axis, probe, domain, &p_vec);
                    for bp in sb {
                        if bp.is_finite() && bp > dom_lo && bp < dom_hi {
                            out_bps.push(bp);
                        }
                    }
                    if sf.is_empty() {
                        continue;
                    }
                    // Guard against degenerate parameter boundary where scale collapses to ~0.
                    let nom_min_s = nom_feats
                        .iter()
                        .map(|&(_, s)| s)
                        .fold(f64::INFINITY, f64::min);
                    let cur_min_s = sf.iter().map(|&(_, s)| s).fold(f64::INFINITY, f64::min);
                    if nom_min_s.is_finite() && cur_min_s < 1e-3 * nom_min_s {
                        let valid = leaf
                            .integral_and_grad_at(probe, domain, &p_vec, &mut [])
                            .is_ok_and(|z| z.is_finite() && z > 0.0);
                        if !valid {
                            continue;
                        }
                    }

                    if sf.len() == n_slots && !nom_feats.is_empty() {
                        for (j, &(c, s)) in sf.iter().enumerate() {
                            p_c_min[j] = p_c_min[j].min(c);
                            p_c_max[j] = p_c_max[j].max(c);
                            slot_s_min[j] = slot_s_min[j].min(s);
                            if slot_c_nom[j].is_none() {
                                slot_c_nom[j] = Some(c);
                            }
                        }
                    } else {
                        for &(c, s) in &sf {
                            p_c_min[0] = p_c_min[0].min(c);
                            p_c_max[0] = p_c_max[0].max(c);
                            slot_s_min[0] = slot_s_min[0].min(s);
                            if slot_c_nom[0].is_none() {
                                slot_c_nom[0] = Some(c);
                            }
                        }
                    }
                }
                p_vec[p] = orig;

                for j in 0..n_slots {
                    if p_c_min[j].is_finite() && p_c_max[j].is_finite() {
                        slot_c_min[j] = slot_c_min[j].min(p_c_min[j]);
                        slot_c_max[j] = slot_c_max[j].max(p_c_max[j]);
                        if let Some(c0) = slot_c_nom[j] {
                            slot_delta_lo[j] += (p_c_min[j] - c0).min(0.0);
                            slot_delta_hi[j] += (p_c_max[j] - c0).max(0.0);
                        }
                    }
                }
            }

            for j in 0..n_slots {
                let s_min = slot_s_min[j];
                if !s_min.is_finite() || s_min <= 0.0 || !slot_c_min[j].is_finite() {
                    continue;
                }
                let (c_lo, c_hi) = if let Some(c0) = slot_c_nom[j] {
                    (
                        slot_c_min[j].min(c0 + slot_delta_lo[j]),
                        slot_c_max[j].max(c0 + slot_delta_hi[j]),
                    )
                } else {
                    (slot_c_min[j], slot_c_max[j])
                };
                if c_hi < dom_lo - 6.0 * s_min || c_lo > dom_hi + 6.0 * s_min {
                    continue;
                }
                if c_hi - c_lo > 0.25 * s_min {
                    let corr_lo = (c_lo - 6.0 * s_min).max(dom_lo);
                    let corr_hi = (c_hi + 6.0 * s_min).min(dom_hi);
                    if corr_hi > corr_lo {
                        out_corridors.push((corr_lo, corr_hi, s_min));
                        out_feats.push((corr_lo, s_min));
                        out_feats.push((corr_hi, s_min));
                    }
                } else {
                    out_feats.push((0.5 * (c_lo + c_hi), s_min));
                }
            }
        }
    }
}

/// Merge uniform panel edges across every moving-peak corridor `(corr_lo, corr_hi, scale)` into
/// `init_edges`, keeping total panels bounded by `max_panels_axis`.
#[allow(clippy::too_many_arguments)]
fn merge_corridor_edges(
    init_edges: Vec<f64>,
    lo: f64,
    hi: f64,
    corridors: &[(f64, f64, f64)],
    step_fac: f64,
    max_panels_axis: usize,
    channel_name: &str,
    axis: usize,
) -> Result<Vec<f64>, String> {
    if corridors.is_empty() || !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Ok(init_edges);
    }
    let range = hi - lo;
    let mut edges = init_edges;
    let mut min_s = range;
    let mut added_panels = 0usize;

    for &(c_lo_raw, c_hi_raw, scale) in corridors {
        let c_lo = c_lo_raw.max(lo);
        let c_hi = c_hi_raw.min(hi);
        if !c_lo.is_finite() || !c_hi.is_finite() || c_hi <= c_lo || !scale.is_finite() || scale <= 0.0
        {
            continue;
        }
        let s_eff = scale.max(1e-12 * range);
        min_s = min_s.min(s_eff);
        let h = (step_fac * s_eff).max(1e-12 * range);
        let n_sub_f = ((c_hi - c_lo) / h).ceil().max(1.0);
        if n_sub_f > max_panels_axis as f64 {
            return Err(format!(
                "generate_asimov_parametric_at: channel '{channel_name}' axis {axis} floating-shape corridor [{c_lo:.6}, {c_hi:.6}] (scale {s_eff:.3e}) requires {:.0} panels ({:.0} nodes), exceeding per-axis budget {max_panels_axis}",
                n_sub_f,
                n_sub_f * 8.0
            ));
        }
        let n_sub = n_sub_f as usize;
        added_panels = added_panels.saturating_add(n_sub);
        if added_panels > max_panels_axis {
            return Err(format!(
                "generate_asimov_parametric_at: channel '{channel_name}' axis {axis} floating-shape corridors require > {max_panels_axis} panels, exceeding node budget"
            ));
        }
        edges.reserve(n_sub + 1);
        for k in 0..=n_sub {
            let x = c_lo + (c_hi - c_lo) * (k as f64 / n_sub as f64);
            if x > lo && x < hi {
                edges.push(x);
            }
        }
    }

    edges.sort_by(f64::total_cmp);
    let tol = (1e-6 * min_s)
        .min(1e-9 * range)
        .max(1e-14 * (1.0 + lo.abs().max(hi.abs())));
    let mut out = Vec::with_capacity(edges.len().min(max_panels_axis + 2) + 2);
    out.push(lo);
    for x in edges {
        if x <= lo || x >= hi {
            continue;
        }
        let last = out.last().copied().unwrap_or(lo);
        if x - last >= tol && hi - x >= tol {
            out.push(x);
        }
    }
    out.push(hi);
    Ok(out)
}

/// Build sample parameter vectors `(label, param_vec, affected_comp_indices)` across the reachable
/// range of every non-constant floating shape parameter in `components` for multi-point Asimov
/// closure verification (`EXT-23`).
fn build_shape_closure_verify_points(
    model: &ParametricModel,
    components: &[ParamComponent],
    domain: &[(f64, f64)],
    cond_probe: &[f64],
    params: &[f64],
) -> Vec<(String, Vec<f64>, Vec<usize>)> {
    let mut shape_params: Vec<usize> = Vec::new();
    for comp in components {
        for p in comp.pdf.active_params() {
            if floating_param_sweep_range(model, p, params[p]).is_some() {
                shape_params.push(p);
            }
        }
    }
    shape_params.sort_unstable();
    shape_params.dedup();
    if shape_params.is_empty() {
        return Vec::new();
    }

    let check_valid = |p_vec: &[f64], affected: &[usize]| -> bool {
        affected.iter().all(|&c| {
            components[c]
                .pdf
                .integral_and_grad_at(cond_probe, domain, p_vec, &mut [])
                .is_ok_and(|z| z.is_finite() && z > 0.0)
        })
    };

    let fracs = [0.0_f64, 0.23, 0.5, 0.77, 1.0];
    let mut out = Vec::new();
    for p in shape_params {
        let Some((r_lo, r_hi)) = floating_param_sweep_range(model, p, params[p]) else {
            continue;
        };
        let affected: Vec<usize> = components
            .iter()
            .enumerate()
            .filter_map(|(c, comp)| comp.pdf.active_params().contains(&p).then_some(c))
            .collect();
        if affected.is_empty() {
            continue;
        }
        for &f in &fracs {
            let v_raw = r_lo + f * (r_hi - r_lo);
            if (v_raw - params[p]).abs() <= 1e-12 * (1.0 + params[p].abs()) {
                continue;
            }
            let mut p_vec = params.to_vec();
            p_vec[p] = v_raw;
            let v_use = if check_valid(&p_vec, &affected) {
                Some(v_raw)
            } else if f == 0.0 || f == 1.0 {
                // Degenerate PDF boundary (e.g. sigma(theta=-5) = 0): back off cleanly into valid interior.
                let mut found = None;
                for alpha in [0.9_f64, 0.75, 0.5] {
                    let vb = params[p] + alpha * (v_raw - params[p]);
                    if (vb - params[p]).abs() <= 1e-12 * (1.0 + params[p].abs()) {
                        continue;
                    }
                    p_vec[p] = vb;
                    if check_valid(&p_vec, &affected) {
                        found = Some(vb);
                        break;
                    }
                }
                found
            } else {
                None
            };
            if let Some(vu) = v_use {
                p_vec[p] = vu;
                out.push((
                    format!("{}={}", model.names[p], g(vu, 6)),
                    p_vec,
                    affected.clone(),
                ));
            }
        }
    }
    out
}

/// Collect all 1D leaf PDFs acting exclusively on `axis` (recursing through `Add` and `Prod`)
/// to drive per-axis adaptive panel bisection in multi-dimensional channels.
fn collect_1d_leaves_on_axis<'a>(pdf: &'a Pdf, axis: usize, out: &mut Vec<&'a Pdf>) {
    match pdf {
        Pdf::Add(a) => {
            for child in &a.pdfs {
                collect_1d_leaves_on_axis(child, axis, out);
            }
        }
        Pdf::Prod(p) => {
            for f in &p.factors {
                collect_1d_leaves_on_axis(&f.pdf, axis, out);
            }
        }
        leaf => {
            let obs = leaf.observables();
            if obs.len() == 1 && obs[0] == axis {
                out.push(leaf);
            }
        }
    }
}

/// Deduplicate feature centres while keeping both the narrowest and widest distinct scales at a
/// shared centre (useful for conditional observables where per-event widths span a wide range).
fn consolidate_axis_features(feats: &mut Vec<(f64, f64)>) {
    feats.retain(|&(c, s)| c.is_finite() && s.is_finite() && s > 0.0);
    feats.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut out: Vec<(f64, f64)> = Vec::with_capacity(feats.len());
    let mut i = 0;
    while i < feats.len() {
        let c0 = feats[i].0;
        let min_s = feats[i].1;
        let mut max_s = min_s;
        let c_tol = 1e-9 * (1.0 + c0.abs());
        let mut j = i + 1;
        while j < feats.len() && (feats[j].0 - c0).abs() <= c_tol {
            max_s = max_s.max(feats[j].1);
            j += 1;
        }
        out.push((c0, min_s));
        if max_s > 4.0 * min_s {
            out.push((c0, max_s));
        }
        i = j;
    }
    *feats = out;
}

/// Adaptively bisect panels `[a, b]` in `edges` whenever 8-point Gauss–Legendre on `[a, b]` vs
/// its two halves `[a, m]` and `[m, b]` disagrees by more than `tol` for any driving density in
/// `densities`, subject to `max_depth` and `max_panels`.
fn adapt_panel_edges_1d(
    edges: &[f64],
    densities: &mut [Box<dyn FnMut(f64) -> f64 + '_>],
    tol: f64,
    max_depth: usize,
    max_panels: usize,
) -> Vec<f64> {
    if edges.len() < 2 || densities.is_empty() {
        return edges.to_vec();
    }
    let mut total_panels = edges.len().saturating_sub(1);
    let mut out = Vec::with_capacity(edges.len() * 2);
    out.push(edges[0]);

    for w in edges.windows(2) {
        let mut stack = vec![(w[0], w[1], 0usize)];
        while let Some((a, b, depth)) = stack.pop() {
            let m = 0.5 * (a + b);
            let mut split = false;
            if depth < max_depth
                && total_panels < max_panels
                && (b - a) > 1e-13 * (1.0 + m.abs())
            {
                for f in densities.iter_mut() {
                    let i1 = gl8_panel_int(f, a, b);
                    let i2 = gl8_panel_int(f, a, m) + gl8_panel_int(f, m, b);
                    if !i1.is_finite() || !i2.is_finite() || (i1 - i2).abs() > tol {
                        split = true;
                        break;
                    }
                }
            }
            if split {
                total_panels += 1;
                stack.push((m, b, depth + 1));
                stack.push((a, m, depth + 1));
            } else {
                out.push(b);
            }
        }
    }
    out
}

/// Build an Asimov dataset directly at parameter vector `params` (no fit).
///
/// - For [`ParametricChannel::Unbinned`] channels: builds a per-axis graded composite 8-point
///   Gauss–Legendre mesh from recursive PDF peak features ([`Pdf::features_at`]), refines panels via
///   adaptive bisection (`tol = 1e-10`), and enforces a mandatory per-component normalization closure
///   check (`|sum_i w_i f_c(x_i) - 1| <= 1e-9`) with a targeted refinement pass if needed — returning
///   an explicit `Err` naming the channel and offending component if closure cannot be satisfied within
///   the quadrature node budget. For conditional observables (`domain.len() < observables.len()`),
///   uses all events when `n <= 256` and strictly permutation-invariant sorted quantile-spaced
///   representative conditioning values when `n > 256`.
/// - For [`ParametricChannel::BinnedParametric`] channels: sets `counts[b]` to exact expected bin yields $\mu_b$.
/// - For [`ParametricChannel::BinnedTemplate`] channels: sets expected counts, global observables, and BB-lite shifts.
/// - Updates `gobs[c.index] = params[c.index]` for every constrained parameter.
pub fn generate_asimov_parametric_at(
    model: &ParametricModel,
    params: &[f64],
) -> Result<ParametricModel, String> {
    model.validate()?;
    if params.len() != model.names.len() {
        return Err(format!(
            "generate_asimov_parametric_at: params length ({}) does not match model ({})",
            params.len(),
            model.names.len()
        ));
    }

    let mut asimov = model.clone();
    for c in &asimov.constraints {
        if c.index < asimov.gobs.len() {
            asimov.gobs[c.index] = params[c.index];
        }
    }
    if !asimov.formula_constraints.is_empty() {
        asimov
            .formula_constraint_gobs
            .resize(asimov.formula_constraints.len(), 0.0);
        for (fc_idx, fc) in asimov.formula_constraints.iter().enumerate() {
            let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
            let val0 = fc.expr.eval_value(&args);
            if val0.is_finite() {
                asimov.formula_constraint_gobs[fc_idx] = val0;
            }
        }
    }
    for cc in &mut asimov.count_constraints {
        match &mut cc.kind {
            CountConstraintKind::Poisson { mean, obs } => {
                let mu_val = mean.eval(params);
                if !mu_val.is_finite() || mu_val < 0.0 {
                    return Err(format!(
                        "generate_asimov_parametric_at: Poisson count constraint '{}' evaluated to invalid mean {mu_val}",
                        cc.name
                    ));
                }
                *obs = mu_val;
            }
            CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            } => {
                let gv = gamma.eval(params);
                let bv = beta.eval(params);
                let mv = mu.eval(params);
                if !gv.is_finite() || !bv.is_finite() || !mv.is_finite() || gv <= 0.0 || bv <= 0.0
                {
                    return Err(format!(
                        "generate_asimov_parametric_at: Gamma count constraint '{}' has invalid parameters (gamma={gv}, beta={bv}, mu={mv})",
                        cc.name
                    ));
                }
                *obs = mv + gv * bv;
            }
        }
    }

    for mvg in &mut asimov.multivar_constraints {
        for i in 0..mvg.dim {
            let val = mvg.vars[i].eval(params);
            if !val.is_finite() {
                return Err(format!(
                    "generate_asimov_parametric_at: multivar Gaussian constraint '{}' dim {i} evaluated to non-finite {val}",
                    mvg.name
                ));
            }
            mvg.gobs[i] = val;
        }
    }

    for ch in &mut asimov.channels {
        match ch {
            ParametricChannel::Unbinned {
                name,
                observables,
                domain,
                components,
                data,
                ..
            } => {
                let domain: &[(f64, f64)] = domain.as_slice();
                let n_dom = domain.len();
                let n_obs = observables.len();
                let prep = prepare_unbinned_components(components, domain, params, false)?;
                let comp_evals: Vec<AsimovCompEval<'_>> = prep
                    .pdfs
                    .into_iter()
                    .map(AsimovCompEval::from_prepared)
                    .collect();

                if n_dom == n_obs {
                    // --- Full domain integration (1D / 2D / 3D / kD) ---
                    let mut feats_per_dim: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_dom];
                    let mut bps_per_dim: Vec<Vec<f64>> = vec![Vec::new(); n_dom];
                    let mut corridors_per_dim: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); n_dom];

                    // Probe coordinates for multi-D channels where one factor's width may depend on
                    // another integrated observable (e.g. m4l | dm4l in a 2D domain).
                    let probe_coords: Vec<Vec<f64>> = if n_dom >= 2 {
                        let lo_pt: Vec<f64> = domain.iter().map(|&(a, _)| a).collect();
                        let mid_pt: Vec<f64> =
                            domain.iter().map(|&(a, b)| 0.5 * (a + b)).collect();
                        let hi_pt: Vec<f64> = domain.iter().map(|&(_, b)| b).collect();
                        vec![Vec::new(), lo_pt, mid_pt, hi_pt]
                    } else {
                        vec![Vec::new()]
                    };

                    for d in 0..n_dom {
                        for comp in components.iter() {
                            for probe in &probe_coords {
                                collect_quadrature_features(
                                    &comp.pdf,
                                    d,
                                    probe,
                                    domain,
                                    params,
                                    &mut feats_per_dim[d],
                                    &mut bps_per_dim[d],
                                );
                            }
                        }
                        // Sweep non-constant floating shape parameters to cover moving-peak corridors
                        // and narrowing resolution nuisances across their reachable ranges (`EXT-23`).
                        collect_floating_shape_corridors(
                            model,
                            components,
                            d,
                            &probe_coords,
                            domain,
                            params,
                            &mut feats_per_dim[d],
                            &mut bps_per_dim[d],
                            &mut corridors_per_dim[d],
                        );
                        if n_dom >= 2 {
                            consolidate_axis_features(&mut feats_per_dim[d]);
                        } else {
                            dedup_features(&mut feats_per_dim[d]);
                        }
                    }

                    // Build per-axis graded edges + moving-peak corridors + adaptive bisection.
                    let build_axis_edges = |n_uni: usize,
                                            step_fac: f64,
                                            half_span: f64,
                                            growth: f64,
                                            adapt_tol: f64,
                                            max_panels_axis: usize|
                     -> Result<Vec<Vec<f64>>, String> {
                        let mut all_edges = Vec::with_capacity(n_dom);
                        for d in 0..n_dom {
                            let (lo, hi) = domain[d];
                            let init_edges = graded_mesh_edges_params(
                                lo,
                                hi,
                                n_uni,
                                &feats_per_dim[d],
                                &bps_per_dim[d],
                                step_fac,
                                half_span,
                                growth,
                            );
                            let init_edges = merge_corridor_edges(
                                init_edges,
                                lo,
                                hi,
                                &corridors_per_dim[d],
                                step_fac,
                                max_panels_axis,
                                name,
                                d,
                            )?;
                            if n_dom == 1 {
                                let mut dens: Vec<Box<dyn FnMut(f64) -> f64 + '_>> =
                                    Vec::with_capacity(comp_evals.len());
                                for eval in &comp_evals {
                                    let mut xb = [0.0_f64; 1];
                                    dens.push(Box::new(move |x: f64| {
                                        xb[0] = x;
                                        eval.eval(&xb, domain, params).unwrap_or(f64::NAN)
                                    }));
                                }
                                let refined = adapt_panel_edges_1d(
                                    &init_edges,
                                    &mut dens,
                                    adapt_tol,
                                    30,
                                    max_panels_axis,
                                );
                                all_edges.push(refined);
                            } else {
                                let mut leaves: Vec<&Pdf> = Vec::new();
                                for comp in components.iter() {
                                    collect_1d_leaves_on_axis(&comp.pdf, d, &mut leaves);
                                }
                                let mut cached_leaves: Vec<(&Pdf, Option<f64>)> =
                                    Vec::with_capacity(leaves.len());
                                for leaf in leaves {
                                    let z_opt = if pdf_has_constant_norm(leaf, n_dom) {
                                        leaf.integral(domain, params)
                                            .ok()
                                            .filter(|z| z.is_finite() && *z > 0.0)
                                    } else {
                                        None
                                    };
                                    cached_leaves.push((leaf, z_opt));
                                }
                                let mut dens: Vec<Box<dyn FnMut(f64) -> f64 + '_>> =
                                    Vec::with_capacity(cached_leaves.len());
                                for (leaf, z_opt) in cached_leaves {
                                    let mut xb = vec![0.0_f64; n_dom];
                                    dens.push(Box::new(move |x: f64| {
                                        xb[d] = x;
                                        if let Some(z) = z_opt {
                                            leaf.eval_unnorm(&xb, params) / z
                                        } else {
                                            leaf.eval_norm(&xb, domain, params).unwrap_or(f64::NAN)
                                        }
                                    }));
                                }
                                let refined = adapt_panel_edges_1d(
                                    &init_edges,
                                    &mut dens,
                                    adapt_tol,
                                    20,
                                    max_panels_axis,
                                );
                                all_edges.push(refined);
                            }
                        }
                        Ok(all_edges)
                    };

                    let node_budget = ASIMOV_MAX_TENSOR_NODES;
                    let max_1d_panels = node_budget / 8; // 31,250 panels = 250,000 GL8 nodes
                    let (n_uni, step_fac, half_span, growth, max_panels_axis) = match n_dom {
                        1 => (32usize, 0.5_f64, 12.0_f64, 1.4_f64, max_1d_panels),
                        2 => (12usize, 0.75_f64, 10.0_f64, 1.5_f64, 512usize),
                        _ => (4usize, 1.0_f64, 8.0_f64, 1.6_f64, 64usize),
                    };

                    let count_tensor_nodes = |edges: &[Vec<f64>]| -> Option<usize> {
                        edges.iter().try_fold(1usize, |acc, e| {
                            acc.checked_mul(e.len().saturating_sub(1).saturating_mul(8))
                        })
                    };

                    let mut axis_edges = match build_axis_edges(
                        n_uni,
                        step_fac,
                        half_span,
                        growth,
                        ASIMOV_ADAPT_TOL,
                        max_panels_axis,
                    ) {
                        Ok(edges)
                            if n_dom < 2
                                || count_tensor_nodes(&edges).is_some_and(|n| n <= node_budget) =>
                        {
                            edges
                        }
                        Ok(_) | Err(_) if n_dom >= 2 => {
                            // Retry once with a coarser graded mesh; mandatory closure check below
                            // will verify whether it still resolves every component to <= 1e-9.
                            build_axis_edges(
                                if n_dom == 2 { 6 } else { 3 },
                                1.25,
                                8.0,
                                1.7,
                                ASIMOV_ADAPT_TOL,
                                if n_dom == 2 { 256 } else { 32 },
                            )?
                        }
                        Ok(edges) => edges,
                        Err(e) => return Err(e),
                    };

                    let verify_points =
                        build_shape_closure_verify_points(model, components, domain, &[], params);

                    // Helper to materialize Asimov dataset AND compute exact per-component closure
                    // integrals `sum_i w_i * p_c(x_i)` in a single pass.
                    type AsimovMeshData =
                        (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<Vec<(f64, f64)>>);
                    let eval_mesh_and_closure = |edges: &[Vec<f64>]|
                     -> Result<AsimovMeshData, String> {
                        let dim_nodes: Vec<Vec<(f64, f64)>> =
                            edges.iter().map(|e| gl8_nodes_from_edges(e)).collect();
                        let total_pts = dim_nodes
                            .iter()
                            .try_fold(1usize, |acc, v| acc.checked_mul(v.len()))
                            .ok_or_else(|| {
                                format!(
                                    "generate_asimov_parametric_at: channel '{name}' ({n_dom}D) tensor-product mesh overflows node budget ({node_budget})"
                                )
                            })?;
                        if total_pts > node_budget {
                            let per_axis: Vec<usize> = dim_nodes.iter().map(Vec::len).collect();
                            return Err(format!(
                                "generate_asimov_parametric_at: channel '{name}' ({n_dom}D) requires {total_pts} quadrature nodes ({per_axis:?}/axis), exceeding node budget {node_budget}; cannot reach <= 1e-9 Asimov closure for narrow multi-D features"
                            ));
                        }
                        let mut cols: Vec<Vec<f64>> = (0..n_obs)
                            .map(|_| Vec::with_capacity(total_pts))
                            .collect();
                        let mut weights: Vec<f64> = Vec::with_capacity(total_pts);
                        let mut comp_ints = vec![0.0_f64; components.len()];
                        let mut idx = vec![0usize; n_dom];
                        let mut x_buf = vec![0.0_f64; n_obs];

                        loop {
                            let mut quad_w = 1.0_f64;
                            for d in 0..n_dom {
                                let (xd, wd) = dim_nodes[d][idx[d]];
                                x_buf[d] = xd;
                                quad_w *= wd;
                            }
                            let mut dens = 0.0_f64;
                            for (c, eval) in comp_evals.iter().enumerate() {
                                let pc = eval.eval(&x_buf, domain, params)?;
                                comp_ints[c] += quad_w * pc;
                                let nu = prep.yields[c];
                                if nu != 0.0 {
                                    dens += nu * pc;
                                }
                            }
                            let w_pt = quad_w * dens;
                            if w_pt.is_finite() && w_pt > 0.0 {
                                for d in 0..n_obs {
                                    cols[d].push(x_buf[d]);
                                }
                                weights.push(w_pt);
                            }
                            let mut carry = true;
                            for d in (0..n_dom).rev() {
                                idx[d] += 1;
                                if idx[d] < dim_nodes[d].len() {
                                    carry = false;
                                    break;
                                }
                                idx[d] = 0;
                            }
                            if carry {
                                break;
                            }
                        }
                        Ok((cols, weights, comp_ints, dim_nodes))
                    };

                    // Mandatory closure check: |sum_i w_i * f_c(x_i) - 1.0| <= 1e-9 for EVERY
                    // component at nominal params AND across floating shape parameter sample points (`EXT-23`).
                    let worst_closure = |ints: &[f64]| -> Option<(usize, f64, f64)> {
                        ints.iter()
                            .enumerate()
                            .filter_map(|(c, &v)| {
                                let err = if v.is_finite() {
                                    (v - 1.0).abs()
                                } else {
                                    f64::INFINITY
                                };
                                (err > ASIMOV_CLOSURE_TOL).then_some((c, err, v))
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                    };

                    type MultiPointClosureFail = (usize, f64, f64, String, Vec<f64>);
                    let check_multipoint_closure =
                        |dim_nodes: &[Vec<(f64, f64)>]| -> Result<Option<MultiPointClosureFail>, String> {
                            if verify_points.is_empty() {
                                return Ok(None);
                            }
                            let mut worst: Option<MultiPointClosureFail> = None;
                            let mut x_buf = vec![0.0_f64; n_obs];
                            for (label, p_vec, affected) in &verify_points {
                                let mut evals: Vec<(usize, AsimovCompEval<'_>)> =
                                    Vec::with_capacity(affected.len());
                                for &c in affected {
                                    let ev = AsimovCompEval::build(
                                        &components[c],
                                        domain,
                                        p_vec,
                                    )
                                    .map_err(|e| {
                                        format!(
                                            "generate_asimov_parametric_at: component '{}' failed at {label}: {e}",
                                            components[c].name
                                        )
                                    })?;
                                    evals.push((c, ev));
                                }
                                let mut sub_ints = vec![0.0_f64; evals.len()];
                                let mut idx = vec![0usize; n_dom];
                                loop {
                                    let mut quad_w = 1.0_f64;
                                    for d in 0..n_dom {
                                        let (xd, wd) = dim_nodes[d][idx[d]];
                                        x_buf[d] = xd;
                                        quad_w *= wd;
                                    }
                                    for (k, (_, eval)) in evals.iter().enumerate() {
                                        let pc = eval.eval(&x_buf, domain, p_vec)?;
                                        sub_ints[k] += quad_w * pc;
                                    }
                                    let mut carry = true;
                                    for d in (0..n_dom).rev() {
                                        idx[d] += 1;
                                        if idx[d] < dim_nodes[d].len() {
                                            carry = false;
                                            break;
                                        }
                                        idx[d] = 0;
                                    }
                                    if carry {
                                        break;
                                    }
                                }
                                for ((c, _), v) in evals.iter().zip(sub_ints) {
                                    let err = if v.is_finite() {
                                        (v - 1.0).abs()
                                    } else {
                                        f64::INFINITY
                                    };
                                    if err > ASIMOV_CLOSURE_TOL
                                        && worst.as_ref().is_none_or(|w| err > w.1)
                                    {
                                        worst = Some((*c, err, v, label.clone(), p_vec.clone()));
                                    }
                                }
                            }
                            Ok(worst)
                        };

                    let (mut cols, mut weights, mut comp_ints, mut dim_nodes) =
                        eval_mesh_and_closure(&axis_edges)?;
                    let mut mp_fail = check_multipoint_closure(&dim_nodes)?;

                    if worst_closure(&comp_ints).is_some() || mp_fail.is_some() {
                        // Targeted adaptive refinement pass: tighter bisection (including failing
                        // floating-shape parameter points) + corridor/uniform panel bisection up to budget.
                        let max_rounds = if n_dom == 1 { 12 } else { 1 };
                        for _round in 0..max_rounds {
                            if worst_closure(&comp_ints).is_none() && mp_fail.is_none() {
                                break;
                            }
                            let mut refined_edges = axis_edges.clone();
                            if n_dom == 1 {
                                let cur_panels = refined_edges[0].len().saturating_sub(1);
                                // First inject any shifted PDF breakpoints (e.g. CrystalBall/DCB kinks
                                // at a floating width/alpha) for the failing probe point, then run
                                // targeted adaptive panel bisection including that density.
                                if let Some((bad_c, _, _, _, ref fail_p)) = mp_fail {
                                    let (lo, hi) = domain[0];
                                    let bps = components[bad_c]
                                        .pdf
                                        .breakpoints_at(0, &[], domain, fail_p);
                                    if !bps.is_empty() {
                                        let mut merged = refined_edges[0].clone();
                                        for bp in bps {
                                            if bp.is_finite() && bp > lo && bp < hi {
                                                merged.push(bp);
                                            }
                                        }
                                        merged.sort_by(f64::total_cmp);
                                        let eps = (hi - lo) * 1e-12;
                                        let mut dedup = Vec::with_capacity(merged.len());
                                        for e in merged {
                                            if dedup.last().is_none_or(|&prev| e - prev > eps) {
                                                dedup.push(e);
                                            }
                                        }
                                        if dedup.len().saturating_sub(1) <= max_1d_panels {
                                            refined_edges[0] = dedup;
                                        }
                                    }
                                }
                                let mut dens: Vec<Box<dyn FnMut(f64) -> f64 + '_>> =
                                    Vec::with_capacity(comp_evals.len() + 1);
                                for eval in &comp_evals {
                                    let mut xb = [0.0_f64; 1];
                                    dens.push(Box::new(move |x: f64| {
                                        xb[0] = x;
                                        eval.eval(&xb, domain, params).unwrap_or(f64::NAN)
                                    }));
                                }
                                if let Some((bad_c, _, _, _, ref fail_p)) = mp_fail {
                                    let fail_p_owned = fail_p.clone();
                                    let pdf_ref = &components[bad_c].pdf;
                                    let mut xb = [0.0_f64; 1];
                                    dens.push(Box::new(move |x: f64| {
                                        xb[0] = x;
                                        pdf_ref
                                            .eval_norm(&xb, domain, &fail_p_owned)
                                            .unwrap_or(f64::NAN)
                                    }));
                                }
                                let added_bp = refined_edges[0].len() > axis_edges[0].len();
                                let r1 = adapt_panel_edges_1d(
                                    &refined_edges[0],
                                    &mut dens,
                                    1e-12,
                                    40,
                                    max_1d_panels,
                                );
                                if r1.len() > refined_edges[0].len() {
                                    refined_edges[0] = r1;
                                } else if !added_bp
                                    && mp_fail.is_some()
                                    && !corridors_per_dim[0].is_empty()
                                {
                                    let mut split_corr =
                                        Vec::with_capacity(refined_edges[0].len() * 2);
                                    split_corr.push(refined_edges[0][0]);
                                    let mut added = 0usize;
                                    for w in refined_edges[0].windows(2) {
                                        let in_corr = corridors_per_dim[0]
                                            .iter()
                                            .any(|&(clo, chi, _)| w[1] > clo && w[0] < chi);
                                        if in_corr && cur_panels + added < max_1d_panels {
                                            split_corr.push(0.5 * (w[0] + w[1]));
                                            added += 1;
                                        }
                                        split_corr.push(w[1]);
                                    }
                                    if added > 0 {
                                        refined_edges[0] = split_corr;
                                    }
                                } else if !added_bp && cur_panels * 2 <= max_1d_panels {
                                    let mut split_all =
                                        Vec::with_capacity(refined_edges[0].len() * 2);
                                    split_all.push(refined_edges[0][0]);
                                    for w in refined_edges[0].windows(2) {
                                        split_all.push(0.5 * (w[0] + w[1]));
                                        split_all.push(w[1]);
                                    }
                                    refined_edges[0] = split_all;
                                }
                            } else {
                                // Split panels along each axis if total tensor nodes stay within budget.
                                let can_double_all = count_tensor_nodes(&refined_edges)
                                    .and_then(|n| n.checked_mul(1usize << n_dom))
                                    .is_some_and(|n| n <= node_budget);
                                if can_double_all {
                                    for e in &mut refined_edges {
                                        let mut split_all = Vec::with_capacity(e.len() * 2);
                                        split_all.push(e[0]);
                                        for w in e.windows(2) {
                                            split_all.push(0.5 * (w[0] + w[1]));
                                            split_all.push(w[1]);
                                        }
                                        *e = split_all;
                                    }
                                }
                            }
                            if refined_edges == axis_edges {
                                break;
                            }
                            axis_edges = refined_edges;
                            let (c2, w2, i2, dn2) = eval_mesh_and_closure(&axis_edges)?;
                            cols = c2;
                            weights = w2;
                            comp_ints = i2;
                            dim_nodes = dn2;
                            mp_fail = check_multipoint_closure(&dim_nodes)?;
                        }
                    }

                    if let Some((bad_c, bad_err, bad_int)) = worst_closure(&comp_ints) {
                        return Err(format!(
                            "generate_asimov_parametric_at: Asimov quadrature closure check failed in channel '{name}' for component '{}' (|sum(w * f_c) - 1| = {:.3e} > {:.1e}, integral = {:.12})",
                            components[bad_c].name,
                            bad_err,
                            ASIMOV_CLOSURE_TOL,
                            bad_int
                        ));
                    }
                    if let Some((bad_c, bad_err, bad_int, bad_label, _)) = mp_fail {
                        return Err(format!(
                            "generate_asimov_parametric_at: Asimov quadrature closure check failed in channel '{name}' for component '{}' at floating shape point {bad_label} (|sum(w * f_c) - 1| = {:.3e} > {:.1e}, integral = {:.12})",
                            components[bad_c].name,
                            bad_err,
                            ASIMOV_CLOSURE_TOL,
                            bad_int
                        ));
                    }

                    let ds = UnbinnedDataset::from_columns(observables.clone(), cols)?
                        .with_weights(weights)?;
                    *data = ds;
                } else {
                    // --- Conditional per-event observables outside `domain` (e.g. sigma_m) ---
                    // Permutation-invariant representative selection (EXT-05):
                    // - Sort events canonically by conditioning observable values (breaking ties by weight).
                    // - Use ALL events when n <= 256; pick 256 quantile-spaced values when n > 256.
                    let n_ev = data.num_events();
                    if n_ev == 0 {
                        return Err(
                            "cannot build conditional Asimov dataset from empty empirical dataset"
                                .into(),
                        );
                    }
                    let ev_weight = |e: usize| -> f64 {
                        data.weights.as_ref().map_or(1.0, |ws| ws[e])
                    };

                    let mut order: Vec<usize> = (0..n_ev).collect();
                    order.sort_by(|&a, &b| {
                        for col in &data.columns[n_dom..n_obs] {
                            let cmp = col[a].total_cmp(&col[b]);
                            if cmp != std::cmp::Ordering::Equal {
                                return cmp;
                            }
                        }
                        ev_weight(a).total_cmp(&ev_weight(b))
                    });

                    let selected: Vec<(usize, f64)> = if n_ev <= COND_ASIMOV_MAX_EVENTS {
                        let sum_w: f64 = order.iter().map(|&e| ev_weight(e)).sum();
                        if !sum_w.is_finite() || sum_w <= 0.0 {
                            return Err(
                                "empirical conditioning dataset has non-positive sum of weights"
                                    .into(),
                            );
                        }
                        order
                            .into_iter()
                            .map(|e| (e, ev_weight(e) / sum_w))
                            .collect()
                    } else {
                        let k = COND_ASIMOV_MAX_EVENTS;
                        let all_nonneg = order.iter().all(|&e| {
                            let w = ev_weight(e);
                            w.is_finite() && w >= 0.0
                        });
                        let total_w: f64 = order.iter().map(|&e| ev_weight(e)).sum();
                        if !total_w.is_finite() || total_w <= 0.0 {
                            return Err(
                                "empirical conditioning dataset has non-positive sum of weights"
                                    .into(),
                            );
                        }
                        if all_nonneg {
                            let mut cum_w = Vec::with_capacity(n_ev);
                            let mut acc = 0.0_f64;
                            for &e in &order {
                                acc += ev_weight(e);
                                cum_w.push(acc);
                            }
                            let prob = 1.0 / k as f64;
                            let mut reps = Vec::with_capacity(k);
                            for q in 0..k {
                                let target = ((q as f64 + 0.5) / k as f64) * total_w;
                                let pos = cum_w
                                    .partition_point(|&cw| cw < target)
                                    .min(n_ev - 1);
                                reps.push((order[pos], prob));
                            }
                            reps
                        } else {
                            let mut raw = Vec::with_capacity(k);
                            let mut sel_sum = 0.0_f64;
                            for q in 0..k {
                                let pos = (((q as f64 + 0.5) / k as f64) * n_ev as f64)
                                    .floor()
                                    .clamp(0.0, (n_ev - 1) as f64)
                                    as usize;
                                let e = order[pos];
                                let w = ev_weight(e);
                                sel_sum += w;
                                raw.push((e, w));
                            }
                            if !sel_sum.is_finite() || sel_sum <= 0.0 {
                                return Err(
                                    "selected quantile conditioning dataset has non-positive sum of weights"
                                        .into(),
                                );
                            }
                            raw.into_iter().map(|(e, w)| (e, w / sel_sum)).collect()
                        }
                    };

                    // Extract quadrature features across the selected conditioning values so
                    // per-event widths (e.g. sigma = Obs(1)) evaluate to real finite scales.
                    let mut feats_per_dim: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_dom];
                    let mut bps_per_dim: Vec<Vec<f64>> = vec![Vec::new(); n_dom];
                    let mut corridors_per_dim: Vec<Vec<(f64, f64, f64)>> = vec![Vec::new(); n_dom];
                    let mut cond_probe = vec![0.0_f64; n_obs];
                    for &(e, _) in &selected {
                        for (dst, col) in cond_probe[n_dom..n_obs]
                            .iter_mut()
                            .zip(&data.columns[n_dom..n_obs])
                        {
                            *dst = col[e];
                        }
                        for d in 0..n_dom {
                            for comp in components.iter() {
                                collect_quadrature_features(
                                    &comp.pdf,
                                    d,
                                    &cond_probe,
                                    domain,
                                    params,
                                    &mut feats_per_dim[d],
                                    &mut bps_per_dim[d],
                                );
                            }
                        }
                    }

                    // Representative conditioning probes (first, middle, last in sorted order) for
                    // adaptive panel bisection and floating-shape corridor extraction.
                    let mut adapt_probes: Vec<Vec<f64>> = Vec::new();
                    let probe_indices = [0usize, selected.len() / 2, selected.len() - 1];
                    for &pi in &probe_indices {
                        let e = selected[pi].0;
                        let mut x_p = vec![0.0_f64; n_obs];
                        for (dst, col) in x_p[n_dom..n_obs]
                            .iter_mut()
                            .zip(&data.columns[n_dom..n_obs])
                        {
                            *dst = col[e];
                        }
                        adapt_probes.push(x_p);
                    }
                    for d in 0..n_dom {
                        collect_floating_shape_corridors(
                            model,
                            components,
                            d,
                            &adapt_probes,
                            domain,
                            params,
                            &mut feats_per_dim[d],
                            &mut bps_per_dim[d],
                            &mut corridors_per_dim[d],
                        );
                        consolidate_axis_features(&mut feats_per_dim[d]);
                    }

                    let (n_uni, step_fac, half_span, growth) = match n_dom {
                        1 => (32usize, 0.5_f64, 12.0_f64, 1.4_f64),
                        2 => (10usize, 0.75_f64, 10.0_f64, 1.5_f64),
                        _ => (4usize, 1.0_f64, 8.0_f64, 1.6_f64),
                    };
                    let max_cond_panels = if n_dom == 1 {
                        (ASIMOV_MAX_COND_POINTS / (8 * selected.len().max(1))).max(64)
                    } else {
                        512
                    };
                    let mut axis_edges: Vec<Vec<f64>> = Vec::with_capacity(n_dom);
                    for d in 0..n_dom {
                        let (lo, hi) = domain[d];
                        let init_edges = graded_mesh_edges_params(
                            lo,
                            hi,
                            n_uni,
                            &feats_per_dim[d],
                            &bps_per_dim[d],
                            step_fac,
                            half_span,
                            growth,
                        );
                        let init_edges = merge_corridor_edges(
                            init_edges,
                            lo,
                            hi,
                            &corridors_per_dim[d],
                            step_fac,
                            max_cond_panels,
                            name,
                            d,
                        )?;
                        if n_dom == 1 {
                            let mut dens: Vec<Box<dyn FnMut(f64) -> f64 + '_>> = Vec::new();
                            for eval in &comp_evals {
                                for probe in &adapt_probes {
                                    let mut xb = probe.clone();
                                    dens.push(Box::new(move |x: f64| {
                                        xb[0] = x;
                                        eval.eval(&xb, domain, params).unwrap_or(f64::NAN)
                                    }));
                                }
                            }
                            let refined = adapt_panel_edges_1d(
                                &init_edges,
                                &mut dens,
                                ASIMOV_ADAPT_TOL,
                                24,
                                max_cond_panels.min(4_096),
                            );
                            axis_edges.push(refined);
                        } else {
                            axis_edges.push(init_edges);
                        }
                    }

                    let verify_points = build_shape_closure_verify_points(
                        model,
                        components,
                        domain,
                        &adapt_probes[1],
                        params,
                    );

                    type CondAsimovMeshData =
                        (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, Vec<Vec<(f64, f64)>>);
                    let eval_cond_mesh = |edges: &[Vec<f64>]|
                     -> Result<CondAsimovMeshData, String> {
                        let dim_nodes: Vec<Vec<(f64, f64)>> =
                            edges.iter().map(|e| gl8_nodes_from_edges(e)).collect();
                        let dom_pts = dim_nodes
                            .iter()
                            .try_fold(1usize, |acc, v| acc.checked_mul(v.len()))
                            .ok_or_else(|| {
                                format!(
                                    "generate_asimov_parametric_at: conditional channel '{name}' overflows node budget"
                                )
                            })?;
                        let total_pts =
                            dom_pts.checked_mul(selected.len()).ok_or_else(|| {
                                format!(
                                    "generate_asimov_parametric_at: conditional channel '{name}' overflows node budget"
                                )
                            })?;
                        if total_pts > ASIMOV_MAX_COND_POINTS {
                            return Err(format!(
                                "generate_asimov_parametric_at: conditional channel '{name}' requires {total_pts} Asimov points ({} cond x {dom_pts} quad), exceeding budget {ASIMOV_MAX_COND_POINTS}",
                                selected.len()
                            ));
                        }
                        let mut cols: Vec<Vec<f64>> = (0..n_obs)
                            .map(|_| Vec::with_capacity(total_pts))
                            .collect();
                        let mut weights: Vec<f64> = Vec::with_capacity(total_pts);
                        let mut comp_ints = vec![0.0_f64; components.len()];
                        let mut x_buf = vec![0.0_f64; n_obs];

                        for &(e, cond_prob) in &selected {
                            for (dst, col) in x_buf[n_dom..n_obs]
                                .iter_mut()
                                .zip(&data.columns[n_dom..n_obs])
                            {
                                *dst = col[e];
                            }
                            let mut idx = vec![0usize; n_dom];
                            loop {
                                let mut quad_w = cond_prob;
                                for d in 0..n_dom {
                                    let (xd, wd) = dim_nodes[d][idx[d]];
                                    x_buf[d] = xd;
                                    quad_w *= wd;
                                }
                                let mut dens = 0.0_f64;
                                for (c, eval) in comp_evals.iter().enumerate() {
                                    let pc = eval.eval(&x_buf, domain, params)?;
                                    comp_ints[c] += quad_w * pc;
                                    let nu = prep.yields[c];
                                    if nu != 0.0 {
                                        dens += nu * pc;
                                    }
                                }
                                let w_pt = quad_w * dens;
                                if w_pt.is_finite() && w_pt > 0.0 {
                                    for d in 0..n_obs {
                                        cols[d].push(x_buf[d]);
                                    }
                                    weights.push(w_pt);
                                }
                                let mut carry = true;
                                for d in (0..n_dom).rev() {
                                    idx[d] += 1;
                                    if idx[d] < dim_nodes[d].len() {
                                        carry = false;
                                        break;
                                    }
                                    idx[d] = 0;
                                }
                                if carry {
                                    break;
                                }
                            }
                        }
                        Ok((cols, weights, comp_ints, dim_nodes))
                    };

                    type CondMultiPointClosureFail = (usize, f64, f64, String, Vec<f64>);
                    let check_cond_multipoint_closure =
                        |dim_nodes: &[Vec<(f64, f64)>]| -> Result<Option<CondMultiPointClosureFail>, String> {
                            if verify_points.is_empty() {
                                return Ok(None);
                            }
                            let mut worst: Option<CondMultiPointClosureFail> = None;
                            let mut x_buf = vec![0.0_f64; n_obs];
                            // Verify against the representative conditioning probes (min, median, max).
                            let n_probes = adapt_probes.len().max(1) as f64;
                            for (label, p_vec, affected) in &verify_points {
                                for &c in affected {
                                    let mut avg_int = 0.0_f64;
                                    for probe in &adapt_probes {
                                        x_buf[n_dom..n_obs].copy_from_slice(&probe[n_dom..n_obs]);
                                        let mut p_int = 0.0_f64;
                                        let mut idx = vec![0usize; n_dom];
                                        loop {
                                            let mut quad_w = 1.0_f64;
                                            for d in 0..n_dom {
                                                let (xd, wd) = dim_nodes[d][idx[d]];
                                                x_buf[d] = xd;
                                                quad_w *= wd;
                                            }
                                            let pc = components[c]
                                                .pdf
                                                .eval_norm(&x_buf, domain, p_vec)?;
                                            p_int += quad_w * pc;
                                            let mut carry = true;
                                            for d in (0..n_dom).rev() {
                                                idx[d] += 1;
                                                if idx[d] < dim_nodes[d].len() {
                                                    carry = false;
                                                    break;
                                                }
                                                idx[d] = 0;
                                            }
                                            if carry {
                                                break;
                                            }
                                        }
                                        avg_int += p_int / n_probes;
                                        let err_p = if p_int.is_finite() {
                                            (p_int - 1.0).abs()
                                        } else {
                                            f64::INFINITY
                                        };
                                        if err_p > ASIMOV_CLOSURE_TOL
                                            && worst.as_ref().is_none_or(|w| err_p > w.1)
                                        {
                                            worst = Some((
                                                c,
                                                err_p,
                                                p_int,
                                                label.clone(),
                                                p_vec.clone(),
                                            ));
                                        }
                                    }
                                    let err = if avg_int.is_finite() {
                                        (avg_int - 1.0).abs()
                                    } else {
                                        f64::INFINITY
                                    };
                                    if err > ASIMOV_CLOSURE_TOL
                                        && worst.as_ref().is_none_or(|w| err > w.1)
                                    {
                                        worst = Some((
                                            c,
                                            err,
                                            avg_int,
                                            label.clone(),
                                            p_vec.clone(),
                                        ));
                                    }
                                }
                            }
                            Ok(worst)
                        };

                    let (mut cols, mut weights, mut comp_ints, mut dim_nodes) =
                        eval_cond_mesh(&axis_edges)?;
                    let worst_closure = |ints: &[f64]| -> Option<(usize, f64, f64)> {
                        ints.iter()
                            .enumerate()
                            .filter_map(|(c, &v)| {
                                let err = if v.is_finite() {
                                    (v - 1.0).abs()
                                } else {
                                    f64::INFINITY
                                };
                                (err > ASIMOV_CLOSURE_TOL).then_some((c, err, v))
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                    };
                    let mut mp_fail = check_cond_multipoint_closure(&dim_nodes)?;

                    if (worst_closure(&comp_ints).is_some() || mp_fail.is_some()) && n_dom == 1 {
                        let mut dens: Vec<Box<dyn FnMut(f64) -> f64 + '_>> = Vec::new();
                        for eval in &comp_evals {
                            for probe in &adapt_probes {
                                let mut xb = probe.clone();
                                dens.push(Box::new(move |x: f64| {
                                    xb[0] = x;
                                    eval.eval(&xb, domain, params).unwrap_or(f64::NAN)
                                }));
                            }
                        }
                        if let Some((bad_c, _, _, _, ref fail_p)) = mp_fail {
                            let fail_p_owned = fail_p.clone();
                            let pdf_ref = &components[bad_c].pdf;
                            let mut xb = adapt_probes[1].clone();
                            dens.push(Box::new(move |x: f64| {
                                xb[0] = x;
                                pdf_ref
                                    .eval_norm(&xb, domain, &fail_p_owned)
                                    .unwrap_or(f64::NAN)
                            }));
                        }
                        let mut refined_edges = axis_edges.clone();
                        let r1 = adapt_panel_edges_1d(
                            &refined_edges[0],
                            &mut dens,
                            1e-12,
                            32,
                            max_cond_panels.min(4_096),
                        );
                        if r1.len() > refined_edges[0].len() {
                            refined_edges[0] = r1;
                        } else if refined_edges[0].len().saturating_sub(1) * 2 * 8 * selected.len()
                            <= ASIMOV_MAX_COND_POINTS
                        {
                            let mut split_all = Vec::with_capacity(refined_edges[0].len() * 2);
                            split_all.push(refined_edges[0][0]);
                            for w in refined_edges[0].windows(2) {
                                split_all.push(0.5 * (w[0] + w[1]));
                                split_all.push(w[1]);
                            }
                            refined_edges[0] = split_all;
                        }
                        if refined_edges != axis_edges {
                            let (c2, w2, i2, dn2) = eval_cond_mesh(&refined_edges)?;
                            cols = c2;
                            weights = w2;
                            comp_ints = i2;
                            dim_nodes = dn2;
                            mp_fail = check_cond_multipoint_closure(&dim_nodes)?;
                        }
                    }

                    if let Some((bad_c, bad_err, bad_int)) = worst_closure(&comp_ints) {
                        return Err(format!(
                            "generate_asimov_parametric_at: conditional Asimov quadrature closure check failed in channel '{name}' for component '{}' (|sum(w * f_c) - 1| = {:.3e} > {:.1e}, integral = {:.12})",
                            components[bad_c].name,
                            bad_err,
                            ASIMOV_CLOSURE_TOL,
                            bad_int
                        ));
                    }
                    if let Some((bad_c, bad_err, bad_int, bad_label, _)) = mp_fail {
                        return Err(format!(
                            "generate_asimov_parametric_at: conditional Asimov quadrature closure check failed in channel '{name}' for component '{}' at floating shape point {bad_label} (|sum(w * f_c) - 1| = {:.3e} > {:.1e}, integral = {:.12})",
                            components[bad_c].name,
                            bad_err,
                            ASIMOV_CLOSURE_TOL,
                            bad_int
                        ));
                    }

                    let ds = UnbinnedDataset::from_columns(observables.clone(), cols)?
                        .with_weights(weights)?;
                    *data = ds;
                }
            }
            ParametricChannel::BinnedParametric {
                bin_edges,
                components,
                data,
                ..
            } => {
                let n_bins = bin_edges.len().saturating_sub(1);
                let mut expected = vec![0.0_f64; n_bins];
                for comp in components {
                    let nu = comp.yield_ref.eval(params);
                    if !nu.is_finite() {
                        return Err(format!(
                            "component '{}' has non-finite yield {nu} during Asimov generation",
                            comp.name
                        ));
                    }
                    let (probs, _) = comp.pdf.bin_integrals_and_grad(bin_edges, params)?;
                    for b in 0..n_bins {
                        expected[b] += nu * probs[b];
                    }
                }
                for v in &mut expected {
                    *v = v.max(0.0);
                }
                data.counts = expected;
                data.sumw2 = None;
            }
            ParametricChannel::BinnedTemplate {
                model: sub_model,
                param_map,
                ..
            } => {
                let sub_params = extract_sub_params(params, param_map)?;
                let (counts, x_hat) = sub_model.expected(&sub_params);
                let mut sub_gobs = sub_model.gobs.clone();
                for k in sub_model
                    .constraints
                    .iter()
                    .map(|c| c.index)
                    .chain(sub_model.poisson.iter().copied())
                {
                    if !sub_model.is_constraint_ignored(k) {
                        sub_gobs[k] = sub_params[k]
                            .clamp(sub_model.gobs_bounds[k].0, sub_model.gobs_bounds[k].1);
                    }
                }
                **sub_model = sub_model.with_data(Some(counts), Some(sub_gobs), Some(x_hat));
            }
        }
    }

    Ok(asimov)
}

/// Generate a post-fit conditional Asimov dataset (Combine's `asimovDatasetWithFit`):
/// fits `model` with `fixed` held at their requested values, moves global observables to the fitted
/// parameters, and replaces every channel's dataset with its exact expected Asimov dataset.
pub fn generate_asimov_parametric(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<ParametricModel, String> {
    let fit_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let res = fit_parametric_with(model, fixed, None, &fit_opts, log)?;
    if !res.nll.is_finite() {
        return Err(format!(
            "generate_asimov_parametric: conditional fit failed ({})",
            res.message
        ));
    }
    log(&format!(
        "  Asimov dataset: conditional fit NLL {:.6} ({})",
        res.nll, res.message
    ));
    for w in model.asimov_binning_warnings(&res.point) {
        log(&w);
    }
    generate_asimov_parametric_at(model, &res.point)
}

/// Generate a deterministic frequentist pseudo-experiment (toy) dataset from `model` at `params`:
/// - Fluctuates global observables `gobs` for all non-constant Gaussian constraints;
/// - For extended [`ParametricChannel::Unbinned`] channels: draws $N_c \sim \mathrm{Poisson}(\nu_c(\theta))$
///   per component and samples event coordinates via [`Pdf::sample`] (for non-extended channels, keeps total
///   event count fixed and draws multinomial component counts);
/// - For [`ParametricChannel::BinnedParametric`] channels: draws $n_b \sim \mathrm{Poisson}(\mu_b(\theta))$ per bin;
/// - For [`ParametricChannel::BinnedTemplate`] channels: draws frequentist `gobs`/`bb_gobs` and Poisson bin counts.
pub fn generate_toy_parametric(
    model: &ParametricModel,
    params: &[f64],
    rng: &mut Rng,
) -> Result<ParametricModel, String> {
    model.validate()?;
    if params.len() != model.names.len() {
        return Err(format!(
            "generate_toy_parametric: params length ({}) does not match model ({})",
            params.len(),
            model.names.len()
        ));
    }

    let mut toy = model.clone();

    // Frequentist global-observable fluctuations.
    for c in &toy.constraints {
        if toy.constant.contains(&c.index) {
            continue;
        }
        toy.gobs[c.index] = c.sample_gobs(params[c.index], rng);
    }
    // Fluctuate formula-constraint global observables (PAR-15) so frequentist toys are not
    // under-dispersed for formula-based Gaussian constraints.
    if !toy.formula_constraints.is_empty() {
        toy.formula_constraint_gobs
            .resize(toy.formula_constraints.len(), 0.0);
        for (fc_idx, fc) in toy.formula_constraints.iter().enumerate() {
            if !fc.args.is_empty() && fc.args.iter().all(|k| toy.constant.contains(k)) {
                continue;
            }
            let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
            let val0 = fc.expr.eval_value(&args);
            if !val0.is_finite() {
                return Err(format!(
                    "generate_toy_parametric: formula constraint '{}' evaluated to non-finite {val0}",
                    fc.name
                ));
            }
            toy.formula_constraint_gobs[fc_idx] = rng.normal(val0, fc.sigma);
        }
    }
    // Fluctuate Poisson / Gamma / gmN auxiliary count-constraint global observables in frequentist mode (`WS-18`).
    for cc in &mut toy.count_constraints {
        let mut refs = Vec::new();
        cc.collect_params(&mut refs);
        if !refs.is_empty() && refs.iter().all(|k| toy.constant.contains(k)) {
            continue;
        }
        match &mut cc.kind {
            CountConstraintKind::Poisson { mean, obs } => {
                let mu_val = mean.eval(params);
                if !mu_val.is_finite() || mu_val < 0.0 {
                    return Err(format!(
                        "generate_toy_parametric: Poisson count constraint '{}' evaluated to invalid mean {mu_val}",
                        cc.name
                    ));
                }
                *obs = rng.poisson(mu_val.max(0.0));
            }
            CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            } => {
                let gv = gamma.eval(params);
                let bv = beta.eval(params);
                let mv = mu.eval(params);
                if !gv.is_finite() || !bv.is_finite() || !mv.is_finite() || gv <= 0.0 || bv <= 0.0
                {
                    return Err(format!(
                        "generate_toy_parametric: Gamma count constraint '{}' has invalid parameters (gamma={gv}, beta={bv}, mu={mv})",
                        cc.name
                    ));
                }
                let draw = rng.gamma(gv).max(1e-300);
                *obs = mv + bv * draw;
            }
        }
    }

    // Fluctuate correlated multivariate Gaussian constraint global observables.
    for mvg in &mut toy.multivar_constraints {
        let mut refs = Vec::new();
        mvg.collect_params(&mut refs);
        if !refs.is_empty() && refs.iter().all(|k| toy.constant.contains(k)) {
            continue;
        }
        let d = mvg.dim;
        let p_mat = DMatrix::from_row_slice(d, d, &mvg.precision);
        let p_chol = p_mat.cholesky().ok_or_else(|| {
            format!(
                "generate_toy_parametric: multivar Gaussian '{}' precision is not SPD",
                mvg.name
            )
        })?;
        let cov = p_chol.inverse();
        let sym_cov = (&cov + cov.transpose()) * 0.5;
        let cov_chol = sym_cov.cholesky().ok_or_else(|| {
            format!(
                "generate_toy_parametric: multivar Gaussian '{}' covariance is not SPD",
                mvg.name
            )
        })?;
        let l_mat = cov_chol.l();
        let mut z = vec![0.0_f64; d];
        for zi in &mut z {
            *zi = rng.normal(0.0, 1.0);
        }
        for i in 0..d {
            let v0 = mvg.vars[i].eval(params);
            if !v0.is_finite() {
                return Err(format!(
                    "generate_toy_parametric: multivar Gaussian '{}' dim {i} evaluated to non-finite {v0}",
                    mvg.name
                ));
            }
            let mut shift = 0.0_f64;
            for j in 0..=i {
                shift += l_mat[(i, j)] * z[j];
            }
            mvg.gobs[i] = v0 + shift;
        }
    }

    for ch in &mut toy.channels {
        match ch {
            ParametricChannel::Unbinned {
                name,
                observables,
                domain,
                components,
                data,
                extended,
                ..
            } => {
                let n_obs = observables.len();
                let n_dom = domain.len();
                let mut yields = Vec::with_capacity(components.len());
                for comp in components.iter() {
                    let nu = comp.yield_ref.eval(params);
                    if !nu.is_finite() || nu < 0.0 {
                        return Err(format!(
                            "generate_toy_parametric: channel '{name}' component '{}' has invalid yield {nu}",
                            comp.name
                        ));
                    }
                    yields.push(nu);
                }

                // Check prototype event weights (PAR-15): support compound-Poisson weighted toy
                // generation when all prototype weights are strictly positive, and error cleanly
                // on non-positive weights rather than silently ignoring them.
                let proto_weights: Option<&[f64]> = match &data.weights {
                    Some(ws) if ws.iter().any(|&w| (w - 1.0).abs() > 1e-12) => {
                        if ws.is_empty() {
                            return Err(format!(
                                "generate_toy_parametric: weighted channel '{name}' has no prototype events to resample weights from"
                            ));
                        }
                        if ws.iter().any(|&w| !w.is_finite() || w <= 0.0) {
                            return Err(format!(
                                "generate_toy_parametric: weighted channel '{name}' has non-positive event weights; compound-Poisson weighted toy generation requires strictly positive prototype weights"
                            ));
                        }
                        Some(ws.as_slice())
                    }
                    _ => None,
                };
                let mean_w = proto_weights.map_or(1.0, |ws| {
                    ws.iter().copied().sum::<f64>() / (ws.len() as f64)
                });

                let counts: Vec<usize> = if *extended {
                    yields
                        .iter()
                        .map(|&nu| rng.poisson(nu / mean_w).max(0.0).round() as usize)
                        .collect()
                } else {
                    let n_fixed = data.num_events();
                    let sum_y: f64 = yields.iter().sum();
                    if sum_y <= 0.0 {
                        return Err(format!(
                            "generate_toy_parametric: non-extended channel '{name}' has zero total yield"
                        ));
                    }
                    let mut cdf = Vec::with_capacity(yields.len());
                    let mut acc = 0.0_f64;
                    for &y in &yields {
                        acc += y / sum_y;
                        cdf.push(acc);
                    }
                    let mut cnt = vec![0usize; yields.len()];
                    for _ in 0..n_fixed {
                        let u = rng.uniform() * acc;
                        let k = cdf.partition_point(|&c| c < u).min(yields.len() - 1);
                        cnt[k] += 1;
                    }
                    cnt
                };

                let total_n: usize = counts.iter().sum();
                let mut cols = vec![Vec::with_capacity(total_n); n_obs];
                let mut toy_weights: Option<Vec<f64>> =
                    proto_weights.map(|_| Vec::with_capacity(total_n));

                for (c, &nc) in counts.iter().enumerate() {
                    if nc == 0 {
                        continue;
                    }
                    if n_dom == n_obs {
                        let sampled = components[c].pdf.sample(domain, params, nc, rng)?;
                        for d in 0..n_obs {
                            cols[d].extend_from_slice(&sampled[d]);
                        }
                        if let (Some(ws), Some(tw)) = (proto_weights, toy_weights.as_mut()) {
                            let nw = ws.len();
                            for _ in 0..nc {
                                let pick = ((rng.uniform() * nw as f64).floor() as usize).min(nw - 1);
                                tw.push(ws[pick]);
                            }
                        }
                    } else {
                        // Conditional-only observables: bootstrap conditioning values from existing data,
                        // then sample the 1D integrated observable conditioned on each draw.
                        // When weighted, uniform index selection coupled with `ws[pick]` weight
                        // preserves exact weighted expectation and compound-Poisson variance.
                        let orig_n = data.num_events();
                        if orig_n == 0 {
                            return Err(format!(
                                "generate_toy_parametric: conditional channel '{name}' has no prototype conditioning events"
                            ));
                        }
                        if n_dom != 1 {
                            return Err(format!(
                                "generate_toy_parametric: conditional sampling supports 1D integrated domain, got {n_dom}"
                            ));
                        }
                        let (lo, hi) = domain[0];
                        let mut cond_x = vec![0.0_f64; n_obs];
                        for _ in 0..nc {
                            let pick = ((rng.uniform() * orig_n as f64).floor() as usize)
                                .min(orig_n - 1);
                            for (dst, col) in cond_x[1..n_obs]
                                .iter_mut()
                                .zip(&data.columns[1..n_obs])
                            {
                                *dst = col[pick];
                            }
                            let draw = components[c]
                                .pdf
                                .sample_1d_at(&cond_x, lo, hi, params, 1, rng)?;
                            cols[0].push(draw[0]);
                            for d in 1..n_obs {
                                cols[d].push(cond_x[d]);
                            }
                            if let (Some(ws), Some(tw)) = (proto_weights, toy_weights.as_mut()) {
                                tw.push(ws[pick]);
                            }
                        }
                    }
                }

                let ds = UnbinnedDataset::from_columns(observables.clone(), cols)?;
                *data = if let Some(tw) = toy_weights {
                    ds.with_weights(tw)?
                } else {
                    ds
                };
            }
            ParametricChannel::BinnedParametric {
                name,
                bin_edges,
                components,
                data,
                ..
            } => {
                let n_bins = bin_edges.len().saturating_sub(1);
                let mut expected = vec![0.0_f64; n_bins];
                for comp in components {
                    let nu = comp.yield_ref.eval(params);
                    if !nu.is_finite() || nu < 0.0 {
                        return Err(format!(
                            "generate_toy_parametric: component '{}' has invalid yield {nu}",
                            comp.name
                        ));
                    }
                    let (probs, _) = comp.pdf.bin_integrals_and_grad(bin_edges, params)?;
                    for b in 0..n_bins {
                        expected[b] += nu * probs[b];
                    }
                }
                let weighted_s2 = data.sumw2.as_ref().filter(|s2| {
                    s2.iter()
                        .zip(&data.counts)
                        .any(|(&s, &c)| (s - c).abs() > 1e-9 * (1.0 + c))
                });
                if let Some(s2) = weighted_s2 {
                    let sum_c: f64 = data.counts.iter().copied().sum();
                    let sum_s2: f64 = s2.iter().copied().sum();
                    if sum_c <= 0.0 || sum_s2 <= 0.0 {
                        return Err(format!(
                            "generate_toy_parametric: weighted binned channel '{name}' has non-positive prototype count/sumw2 totals"
                        ));
                    }
                    let avg_alpha = sum_s2 / sum_c;
                    let mut toy_counts = Vec::with_capacity(n_bins);
                    let mut toy_sumw2 = Vec::with_capacity(n_bins);
                    for (b, &mu) in expected.iter().enumerate() {
                        let alpha_b = if data.counts[b] > 0.0 && s2[b] > 0.0 {
                            s2[b] / data.counts[b]
                        } else {
                            avg_alpha
                        };
                        let k = rng.poisson((mu / alpha_b).max(0.0));
                        toy_counts.push(alpha_b * k);
                        toy_sumw2.push(alpha_b * alpha_b * k);
                    }
                    data.counts = toy_counts;
                    data.sumw2 = Some(toy_sumw2);
                } else {
                    data.counts = expected
                        .into_iter()
                        .map(|mu| rng.poisson(mu.max(0.0)))
                        .collect();
                    data.sumw2 = None;
                }
            }
            ParametricChannel::BinnedTemplate {
                model: sub_model,
                param_map,
                ..
            } => {
                let sub_params = extract_sub_params(params, param_map)?;
                let (sub_gobs, sub_bb_gobs) = sub_model.sample_gobs_for_toy(&sub_params, rng);
                let nu_c = sub_model.cell_coeffs(&sub_params);
                let nu_b = sub_model.bin_yields(&sub_params, true);
                let (x_hat, t_b) = sub_model.bb_profile(&nu_c, &nu_b);
                let n_obs: Vec<f64> = (0..sub_model.bins.len())
                    .map(|j| rng.poisson((nu_b[j] + t_b[j] * x_hat[j]).max(0.0)))
                    .collect();
                **sub_model = sub_model.with_data(Some(n_obs), Some(sub_gobs), Some(sub_bb_gobs));
            }
        }
    }

    Ok(toy)
}

// ============================================================================
// 5. Statistical Drivers (Profile 1D, Significance, AsymptoticLimits, MultiDim)
// ============================================================================

/// Evaluate a 1D profiled likelihood scan $2\Delta\mathrm{NLL}(x)$ over `points` for parameter `poi`.
///
/// Returns `(poi_value, two_delta_nll, converged)` for each requested coordinate in `points`.
/// Automatically runs across points in parallel with `rayon` and re-references to the deepest
/// minimum if any scanned point improves on the initial global fit.
pub fn profile_nll_1d_parametric(
    model: &ParametricModel,
    poi: &str,
    points: &[f64],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<Vec<(f64, f64, bool)>, String> {
    model.validate()?;
    if model.index(poi).is_none() {
        return Err(format!("profile_nll_1d_parametric: unknown POI '{poi}'"));
    }
    let best = fit_parametric(model, fixed, None, log)?;
    if !best.nll.is_finite() {
        return Err(format!(
            "profile_nll_1d_parametric: global fit failed ({})",
            best.message
        ));
    }

    let scan_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let eval_pt = |&val: &f64| -> Result<(f64, f64, bool), String> {
        let mut f = fixed.to_vec();
        f.push((poi.to_string(), val));
        let r = fit_parametric_with(model, &f, Some(&best.point), &scan_opts, &crate::quiet)?;
        Ok((val, r.nll, r.converged))
    };

    let raw: Vec<(f64, f64, bool)> = if points.len() >= 4 {
        points
            .par_iter()
            .map(eval_pt)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        points.iter().map(eval_pt).collect::<Result<Vec<_>, _>>()?
    };

    let mut min_nll = best.nll;
    for &(_, nll, _) in &raw {
        if nll.is_finite() && nll < min_nll {
            min_nll = nll;
        }
    }

    Ok(raw
        .into_iter()
        .map(|(x, nll, conv)| {
            let td = if nll.is_finite() {
                (2.0 * (nll - min_nll)).max(0.0)
            } else {
                f64::NAN
            };
            (x, td, conv)
        })
        .collect())
}

/// Profile-likelihood discovery significance for a [`ParametricModel`] (`Combine -M Significance`),
/// supporting capped (`Z >= 0`), uncapped signed (`--uncapped 1`), expected (`-t -1 --expectSignal`),
/// and non-zero null hypotheses (`--signalForSignificance`).
///
/// Delegates to the unified [`crate::likelihood::significance_generic`] engine.
pub fn significance_parametric(
    model: &ParametricModel,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    significance_generic(model, opts, log)
}

/// Observed and 5-quantile expected asymptotic upper limits on the primary POI of a [`ParametricModel`]
/// (`Combine -M AsymptoticLimits`), supporting `qtilde=1/0`, `CLs`/`Pmu`, `blind`, `expected_only`,
/// `observed_only`, and `signal_for_expected`.
///
/// Delegates to the unified [`crate::likelihood::asymptotic_limits_generic`] engine.
pub fn asymptotic_limits_parametric(
    model: &ParametricModel,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    asymptotic_limits_generic(model, opts, log)
}

/// Axis specification for one scanned POI in [`multidim_grid_parametric`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricPoiSpec {
    pub name: String,
    pub min: f64,
    pub max: f64,
    pub n_points: usize,
}

/// One evaluated point in a 1D/2D/N-D parametric profile-likelihood grid scan.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricGridPoint {
    pub poi_values: Vec<f64>,
    pub nll: f64,
    pub delta_nll: f64,
    pub two_delta_nll: f64,
    pub quantile_expected: f64,
    pub converged: bool,
}

/// Exact 68% and 95% 1D profile-likelihood intervals for one POI.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricSinglesInterval {
    pub name: String,
    pub best: f64,
    pub lo_68: f64,
    pub hi_68: f64,
    pub err_lo_68: f64,
    pub err_hi_68: f64,
    pub lo_95: f64,
    pub hi_95: f64,
    pub hesse_err: f64,
    pub hit_lo_bound: bool,
    pub hit_hi_bound: bool,
}

/// Combined output of [`multidim_grid_parametric`]: global best fit, Cartesian profiled grid,
/// and per-POI 68%/95% singles intervals.
#[derive(Debug, Clone)]
pub struct ParametricMultiDimResult {
    pub best_fit: FitResult,
    pub poi_names: Vec<String>,
    pub best_poi_values: Vec<f64>,
    pub axes: Vec<Vec<f64>>,
    pub points: Vec<ParametricGridPoint>,
    pub singles: Vec<ParametricSinglesInterval>,
}

/// Find one side (`dir = -1.0` or `+1.0`) of a 1D profile-likelihood crossing `delta_nll = target`.
#[allow(clippy::too_many_arguments)]
fn find_singles_crossing(
    model: &ParametricModel,
    poi_name: &str,
    best_val: f64,
    best_nll: f64,
    best_point: &[f64],
    fixed: &[(String, f64)],
    step_hint: f64,
    bound: f64,
    dir: f64,
    target_dnll: f64,
) -> (f64, bool) {
    let scan_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let eval_dnll = |val: f64| -> f64 {
        let mut f = fixed.to_vec();
        f.push((poi_name.to_string(), val));
        match fit_parametric_with(model, &f, Some(best_point), &scan_opts, &crate::quiet) {
            Ok(res) if res.nll.is_finite() => (res.nll - best_nll).max(0.0) - target_dnll,
            _ => f64::INFINITY,
        }
    };

    let mut step = step_hint.abs().max(1e-3);
    let mut prev = best_val;
    for _ in 0..32 {
        let raw = best_val + dir * step;
        let cand = if dir < 0.0 {
            raw.max(bound)
        } else {
            raw.min(bound)
        };
        let v = eval_dnll(cand);
        if v >= 0.0 && v.is_finite() {
            let (a, b) = if dir < 0.0 { (cand, prev) } else { (prev, cand) };
            let mut g_fn = |x: f64| eval_dnll(x);
            if let Ok(root) = brentq(&mut g_fn, a, b, 1e-8, 1e-6, 80) {
                return (root, false);
            }
            return (cand, false);
        }
        if (dir < 0.0 && cand <= bound) || (dir > 0.0 && cand >= bound) {
            return (bound, true);
        }
        prev = cand;
        step *= 2.0;
    }
    (prev, true)
}

/// Compute 1D 68%/95% profile-likelihood `singles` intervals anchored to an already-computed
/// global `best` fit (`PAR-18`: avoids redundantly re-running the global fit inside
/// [`multidim_grid_parametric`]).
fn singles_parametric_from_best(
    model: &ParametricModel,
    pois: &[String],
    fixed: &[(String, f64)],
    best: &FitResult,
) -> Result<Vec<ParametricSinglesInterval>, String> {
    let mut out = Vec::with_capacity(pois.len());
    for poi in pois {
        let idx = model
            .index(poi)
            .ok_or_else(|| format!("singles_parametric: unknown parameter '{poi}'"))?;
        let best_val = best.point[idx];
        let (lo_b, hi_b) = model.bounds[idx];
        let hesse_err = best
            .names
            .iter()
            .position(|n| n == poi)
            .map(|i| best.errors[i])
            .unwrap_or(f64::NAN);
        let step_68 = if hesse_err.is_finite() && hesse_err > 0.0 {
            hesse_err
        } else {
            best_val.abs().max(1.0) * 0.2
        };

        let (lo_68, hit_lo_bound) = find_singles_crossing(
            model,
            poi,
            best_val,
            best.nll,
            &best.point,
            fixed,
            step_68,
            lo_b,
            -1.0,
            DELTA_NLL_1SIGMA,
        );
        let (hi_68, hit_hi_bound) = find_singles_crossing(
            model,
            poi,
            best_val,
            best.nll,
            &best.point,
            fixed,
            step_68,
            hi_b,
            1.0,
            DELTA_NLL_1SIGMA,
        );
        let (lo_95, _) = find_singles_crossing(
            model,
            poi,
            best_val,
            best.nll,
            &best.point,
            fixed,
            2.0 * step_68,
            lo_b,
            -1.0,
            DELTA_NLL_95_1D,
        );
        let (hi_95, _) = find_singles_crossing(
            model,
            poi,
            best_val,
            best.nll,
            &best.point,
            fixed,
            2.0 * step_68,
            hi_b,
            1.0,
            DELTA_NLL_95_1D,
        );
        out.push(ParametricSinglesInterval {
            name: poi.clone(),
            best: best_val,
            lo_68,
            hi_68,
            err_lo_68: (best_val - lo_68).max(0.0),
            err_hi_68: (hi_68 - best_val).max(0.0),
            lo_95,
            hi_95,
            hesse_err,
            hit_lo_bound,
            hit_hi_bound,
        });
    }
    Ok(out)
}

/// Compute 1D 68% ($\Delta\mathrm{NLL} = 0.5$) and 95% ($\Delta\mathrm{NLL} = 1.92073$) profile-likelihood
/// `singles` intervals for each requested parameter in `pois`.
pub fn singles_parametric(
    model: &ParametricModel,
    pois: &[String],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<Vec<ParametricSinglesInterval>, String> {
    model.validate()?;
    let best = fit_parametric(model, fixed, None, log)?;
    if !best.nll.is_finite() {
        return Err(format!(
            "singles_parametric: global fit failed ({})",
            best.message
        ));
    }
    singles_parametric_from_best(model, pois, fixed, &best)
}

/// Evaluate a 1D, 2D, or N-D Cartesian profile-likelihood grid (`--algo grid`) AND 68%/95% per-POI
/// profile-likelihood `singles` intervals for a [`ParametricModel`].
pub fn multidim_grid_parametric(
    model: &ParametricModel,
    poi_specs: &[ParametricPoiSpec],
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<ParametricMultiDimResult, String> {
    model.validate()?;
    if poi_specs.is_empty() {
        return Err("multidim_grid_parametric requires at least one ParametricPoiSpec".into());
    }
    let mut poi_names = Vec::with_capacity(poi_specs.len());
    let mut poi_indices = Vec::with_capacity(poi_specs.len());
    let mut axes = Vec::with_capacity(poi_specs.len());
    for spec in poi_specs {
        let idx = model
            .index(&spec.name)
            .ok_or_else(|| format!("multidim_grid_parametric: unknown POI '{}'", spec.name))?;
        if !spec.min.is_finite() || !spec.max.is_finite() || spec.max < spec.min {
            return Err(format!(
                "multidim_grid_parametric: invalid range [{}, {}] for '{}'",
                spec.min, spec.max, spec.name
            ));
        }
        if spec.n_points == 0 {
            return Err(format!(
                "multidim_grid_parametric: n_points must be >= 1 for '{}'",
                spec.name
            ));
        }
        poi_names.push(spec.name.clone());
        poi_indices.push(idx);
        let axis: Vec<f64> = if spec.n_points == 1 {
            vec![0.5 * (spec.min + spec.max)]
        } else {
            (0..spec.n_points)
                .map(|i| {
                    spec.min
                        + (spec.max - spec.min) * (i as f64 / (spec.n_points - 1) as f64)
                })
                .collect()
        };
        axes.push(axis);
    }

    let mut best_fit = fit_parametric(model, fixed, None, log)?;
    if !best_fit.nll.is_finite() {
        return Err(format!(
            "multidim_grid_parametric: global fit failed ({})",
            best_fit.message
        ));
    }

    // Build Cartesian product coordinates.
    let mut coords: Vec<Vec<f64>> = vec![Vec::new()];
    for axis in &axes {
        let mut next = Vec::with_capacity(coords.len() * axis.len());
        for prefix in &coords {
            for &val in axis {
                let mut row = Vec::with_capacity(prefix.len() + 1);
                row.extend_from_slice(prefix);
                row.push(val);
                next.push(row);
            }
        }
        coords = next;
    }

    let scan_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let raw: Vec<(Vec<f64>, f64, bool, Vec<f64>)> = coords
        .par_iter()
        .map(|coord| -> Result<(Vec<f64>, f64, bool, Vec<f64>), String> {
            let mut f = fixed.to_vec();
            for (name, &val) in poi_names.iter().zip(coord) {
                f.push((name.clone(), val));
            }
            let r = fit_parametric_with(model, &f, Some(&best_fit.point), &scan_opts, &crate::quiet)?;
            Ok((coord.clone(), r.nll, r.converged, r.point))
        })
        .collect::<Result<Vec<_>, _>>()?;

    // If any grid point uncovered a strictly deeper minimum, polish from it.
    if let Some((_, best_grid_nll, _, best_grid_pt)) = raw
        .iter()
        .filter(|(_, nll, _, _)| nll.is_finite())
        .min_by(|a, b| a.1.total_cmp(&b.1))
    {
        if *best_grid_nll + 1e-5 < best_fit.nll {
            let polished = fit_parametric(model, fixed, Some(best_grid_pt), &crate::quiet)?;
            if polished.nll.is_finite() && polished.nll < best_fit.nll {
                best_fit = polished;
            }
        }
    }

    let mut min_nll = best_fit.nll;
    for (_, nll, _, _) in &raw {
        if nll.is_finite() && *nll < min_nll {
            min_nll = *nll;
        }
    }

    let ndof = poi_names.len();
    let points: Vec<ParametricGridPoint> = raw
        .into_iter()
        .map(|(poi_values, nll, converged, _)| {
            let delta_nll = if nll.is_finite() {
                (nll - min_nll).max(0.0)
            } else {
                f64::NAN
            };
            let two_delta_nll = 2.0 * delta_nll;
            let quantile_expected = chi2_pvalue(two_delta_nll, ndof);
            ParametricGridPoint {
                poi_values,
                nll,
                delta_nll,
                two_delta_nll,
                quantile_expected,
                converged,
            }
        })
        .collect();

    let singles = singles_parametric_from_best(model, &poi_names, fixed, &best_fit)?;
    let best_poi_values: Vec<f64> = poi_indices.iter().map(|&i| best_fit.point[i]).collect();

    Ok(ParametricMultiDimResult {
        best_fit,
        poi_names,
        best_poi_values,
        axes,
        points,
        singles,
    })
}

// Compile-time thread-safety guarantees for parallel consumers and Stage 3B-2.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync + Clone + std::fmt::Debug>() {}
    assert_send_sync::<UnbinnedDataset>();
    assert_send_sync::<BinnedParametricData>();
    assert_send_sync::<ParamComponent>();
    assert_send_sync::<ParametricChannel>();
    assert_send_sync::<ParametricModel>();
    assert_send_sync::<ParametricFitOptions>();
    assert_send_sync::<ParametricPoiSpec>();
    assert_send_sync::<ParametricGridPoint>();
    assert_send_sync::<ParametricSinglesInterval>();
    assert_send_sync::<ParametricMultiDimResult>();
};
