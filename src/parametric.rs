//! Unbinned 1D/2D/3D extended maximum likelihood, binned parametric channels (`RooParametricShapeBinPdf`),
//! and simultaneous hybrid likelihood engine (`G2.04`–`G2.05`).
//!
//! Built directly on top of [`crate::pdfs`] (19 pure-Rust differentiable CMS analytic PDFs and combinators),
//! [`crate::lbfgs`], [`crate::fit`], [`crate::model`], and [`crate::stats`], with `#![forbid(unsafe_code)]`,
//! exact analytic gradients, precomputed per-component normalizations, deterministic `rayon` parallelization
//! for large datasets (`num_events >= 2048`), RooFit-compatible `SumW2Error(true)` and Huber–White sandwich
//! covariances, Asimov & frequentist toy generation, and full `Significance`, `AsymptoticLimits`, 1D profile
//! scans, and 1D/2D/N-D `MultiDim` grid + singles interval drivers.

use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::fit::{hessian_fg, FitResult, Rng};
use crate::lbfgs;
use crate::model::{Constraint, FormulaConstraint, Model};
use crate::multidim::{chi2_pvalue, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::pdfs::combinators::dedup_features;
use crate::pdfs::special::graded_mesh_edges_params;
use crate::pdfs::{ParamRef, Pdf};
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::{
    norm_cdf, norm_isf, norm_ppf, norm_sf, LimitRule, Limits, LimitsOptions, Significance,
    SignificanceOptions, QUANTILES,
};

/// Minimum event count in an unbinned channel to enable deterministic chunked `rayon` parallelization.
const PARALLEL_EVENT_THRESHOLD: usize = 2048;

/// Chunk size for deterministic parallel reduction across unbinned events.
const PARALLEL_CHUNK_SIZE: usize = 512;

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
        let n_tot = prep.n_tot;
        let mut grad_ntot = vec![0.0_f64; n_params];
        if !*extended {
            if !n_tot.is_finite() || n_tot <= 0.0 {
                return Err(format!(
                    "non-extended channel '{name}' has non-positive total yield {n_tot}"
                ));
            }
            for comp in components {
                comp.yield_ref.accum_grad_at(&[], params, 1.0, &mut grad_ntot);
            }
        }

        let eval_event = |e: usize| -> Result<(f64, Vec<f64>), String> {
            let we = data.weights.as_ref().map_or(1.0, |ws| ws[e]);
            let mut x_ev = vec![0.0_f64; data.columns.len()];
            for (d, col) in data.columns.iter().enumerate() {
                x_ev[d] = col[e];
            }
            let mut f_e = 0.0_f64;
            let mut grad_f = vec![0.0_f64; n_params];
            let mut scratch = vec![0.0_f64; n_params];

            for (c, comp) in components.iter().enumerate() {
                let nu = prep.yields[c];
                if prep.cacheable[c] {
                    let z = prep.z_vals[c];
                    scratch.fill(0.0);
                    let g_val = comp.pdf.eval_unnorm_and_grad(&x_ev, params, &mut scratch);
                    let p_c = g_val / z;
                    f_e += nu * p_c;
                    comp.yield_ref.accum_grad_at(&[], params, p_c, &mut grad_f);
                    if nu != 0.0 {
                        let nu_over_z = nu / z;
                        let nu_p_over_z = nu * p_c / z;
                        for &idx in &prep.active_params[c] {
                            if idx < n_params {
                                grad_f[idx] +=
                                    nu_over_z * scratch[idx] - nu_p_over_z * prep.z_grads[c][idx];
                            }
                        }
                    }
                } else {
                    scratch.fill(0.0);
                    let p_c = comp
                        .pdf
                        .eval_norm_and_grad(&x_ev, domain, params, &mut scratch)?;
                    f_e += nu * p_c;
                    comp.yield_ref.accum_grad_at(&[], params, p_c, &mut grad_f);
                    if nu != 0.0 {
                        for j in 0..n_params {
                            grad_f[j] += nu * scratch[j];
                        }
                    }
                }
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
                let inv_ntot = 1.0 / n_tot;
                for j in 0..n_params {
                    grad_f[j] -= grad_ntot[j] * inv_ntot;
                }
            }
            Ok((we, grad_f))
        };

        if n_events >= PARALLEL_EVENT_THRESHOLD {
            (0..n_events).into_par_iter().map(eval_event).collect()
        } else {
            (0..n_events).map(eval_event).collect()
        }
    }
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
    /// Formula-based Gaussian constraints (`0.5 * (f(args) / sigma)^2`).
    pub formula_constraints: Vec<FormulaConstraint>,
    /// Likelihood channels (unbinned, binned parametric, and/or embedded binned datacard templates).
    pub channels: Vec<ParametricChannel>,
    /// Optional metadata hook for Stage 3B-2 `discrete.rs` (`(category_name, active_pdf_index)`).
    pub discrete_indices: Vec<(String, usize)>,
    /// Optional declared RooFit observable bin counts `(channel_name, observable_name, nbins)` used
    /// to warn when a declared binning is coarser than the narrowest signal feature (where Combine's
    /// binned Asimov would disagree with `combine-fit`'s continuous quadrature Asimov).
    pub observable_nbins: Vec<(String, String, usize)>,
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
            channels: Vec::new(),
            discrete_indices: Vec::new(),
            observable_nbins: Vec::new(),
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
    /// explaining why CMS Combine's binned Asimov would disagree with `combine-fit`'s continuous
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
                                "warning: channel '{name}' observable '{obs_name}' declared binning ({nbins} bins, width {}) is coarser than narrowest signal feature scale ({}); combine-fit uses continuous graded-quadrature Asimov while CMS Combine's binned Asimov will disagree",
                                g(bin_w, 4),
                                g(min_sig_scale, 4)
                            ));
                        }
                    }
                } else {
                    let default_bin_w = range / 100.0;
                    if default_bin_w > min_sig_scale {
                        warnings.push(format!(
                            "warning: channel '{name}' observable '{obs_name}' narrowest signal feature scale ({}) is finer than RooFit's default 100-bin width ({}); combine-fit uses continuous graded-quadrature Asimov while CMS Combine (without setBins) will disagree",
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
        Ok(idx)
    }

    /// Append a validated [`ParametricChannel`] to this model and return its channel index.
    pub fn add_channel(&mut self, channel: ParametricChannel) -> Result<usize, String> {
        validate_channel(&channel, self.names.len())?;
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
            (ParametricChannel::Unbinned { data: dst, observables, .. }, ChannelData::Unbinned(src)) => {
                src.validate()?;
                if src.observable_names.len() != observables.len() {
                    return Err(format!(
                        "replacement UnbinnedDataset has {} observables, channel expects {}",
                        src.observable_names.len(),
                        observables.len()
                    ));
                }
                *dst = src;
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

    /// Compute the exact Huber–White / Langenbruch empirical score sandwich covariance
    /// $\Sigma_{\text{sandwich}} = H^{-1} J H^{-1}$ over the `free` parameter subset using
    /// [`ParametricChannel::per_event_gradients`].
    ///
    /// - Unmasked unbinned channels contribute $J_{\text{unb}} = \sum_e w_e^2 g_e g_e^\top$ (restricted to `free`).
    /// - Auxiliary constraints and any non-unbinned channels contribute their observed Hessian blocks to $J$.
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
                let ev_grads = ch.per_event_gradients(params)?;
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

        // 2. Add exact curvature contributions from constraints & any non-unbinned channels.
        let mut non_unbinned = self.clone();
        for ch in &mut non_unbinned.channels {
            if matches!(ch, ParametricChannel::Unbinned { .. }) {
                ch.set_masked(true);
            }
        }
        let has_other = !non_unbinned.constraints.is_empty()
            || !non_unbinned.formula_constraints.is_empty()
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
                    match eval_unbinned_channel(
                        components,
                        domain,
                        data,
                        *extended,
                        params,
                        &mut grad,
                        weight_squared,
                    ) {
                        Ok(ch_nll) if ch_nll.is_finite() => total_nll += ch_nll,
                        _ => return (f64::INFINITY, vec![0.0; n_params]),
                    }
                }
                ParametricChannel::BinnedParametric {
                    bin_edges,
                    components,
                    data,
                    masked,
                    ..
                } => {
                    if *masked {
                        continue;
                    }
                    match eval_binned_parametric_channel(
                        components,
                        bin_edges,
                        data,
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

        // Formula-based Gaussian constraints.
        for fc in &self.formula_constraints {
            let mut args = Vec::with_capacity(fc.args.len());
            for &k in &fc.args {
                let Some(&v) = params.get(k) else {
                    return (f64::INFINITY, vec![0.0; n_params]);
                };
                args.push(v);
            }
            if want_grad {
                let (val, df) = fc.expr.eval_grad(&args);
                total_nll += 0.5 * (val / fc.sigma).powi(2);
                let scale = val / (fc.sigma * fc.sigma);
                for (&k, &d) in fc.args.iter().zip(&df) {
                    grad[k] += scale * d;
                }
            } else {
                let val = fc.expr.eval_value(&args);
                total_nll += 0.5 * (val / fc.sigma).powi(2);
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
    match pdf {
        Pdf::Add(_) | Pdf::ParametricShapeBin(_) => false,
        Pdf::Prod(p) => {
            p.factors.iter().all(|f| {
                f.conditional_obs.is_none() && pdf_has_constant_norm(&f.pdf, domain_len)
            })
        }
        Pdf::Generic(p) => {
            // GenericPdf integrates over all its observables in `integral_and_grad`; safe when all
            // referenced observables lie inside `domain` and no ParamRef depends on observables.
            let no_param_obs = p.bindings.iter().all(|b| match b {
                crate::pdfs::GenericArg::Obs(oi) => *oi < domain_len,
                crate::pdfs::GenericArg::Param(r) => !param_ref_uses_obs(r),
            });
            no_param_obs
        }
        Pdf::Hist(_) => true,
        // All 1D analytic leaves have constant norm iff none of their parameters depend on an observable.
        Pdf::Gaussian(p) => !param_ref_uses_obs(&p.mean) && !param_ref_uses_obs(&p.sigma),
        Pdf::CrystalBall(p) => {
            !param_ref_uses_obs(&p.mean)
                && !param_ref_uses_obs(&p.sigma)
                && !param_ref_uses_obs(&p.alpha)
                && !param_ref_uses_obs(&p.n)
        }
        Pdf::DoubleCrystalBall(p) => {
            !param_ref_uses_obs(&p.mean)
                && !param_ref_uses_obs(&p.sigma)
                && !param_ref_uses_obs(&p.alpha_l)
                && !param_ref_uses_obs(&p.n_l)
                && !param_ref_uses_obs(&p.alpha_r)
                && !param_ref_uses_obs(&p.n_r)
        }
        Pdf::Voigtian(p) => {
            !param_ref_uses_obs(&p.mean)
                && !param_ref_uses_obs(&p.width)
                && !param_ref_uses_obs(&p.sigma)
        }
        Pdf::BreitWigner(p) => !param_ref_uses_obs(&p.mean) && !param_ref_uses_obs(&p.width),
        Pdf::Landau(p) => !param_ref_uses_obs(&p.mpv) && !param_ref_uses_obs(&p.sigma),
        Pdf::Argus(p) => {
            !param_ref_uses_obs(&p.m0)
                && !param_ref_uses_obs(&p.c)
                && !param_ref_uses_obs(&p.p)
        }
        Pdf::Exponential(p) => !param_ref_uses_obs(&p.lambda),
        Pdf::SumExp(p) => p
            .terms
            .iter()
            .all(|(c, l)| !param_ref_uses_obs(c) && !param_ref_uses_obs(l)),
        Pdf::PowerLaw(p) => !param_ref_uses_obs(&p.alpha),
        Pdf::Bernstein(p) => p.coeffs.iter().all(|r| !param_ref_uses_obs(r)),
        Pdf::Chebychev(p) => p.coeffs.iter().all(|r| !param_ref_uses_obs(r)),
        Pdf::Laurent(p) => p.coeffs.iter().all(|r| !param_ref_uses_obs(r)),
        Pdf::Dijet(p) => p.params.iter().all(|r| !param_ref_uses_obs(r)),
    }
}

fn param_ref_uses_obs(r: &ParamRef) -> bool {
    let mut obs = Vec::new();
    r.collect_obs(&mut obs);
    !obs.is_empty()
}

struct PreparedUnbinned {
    yields: Vec<f64>,
    n_tot: f64,
    cacheable: Vec<bool>,
    z_vals: Vec<f64>,
    z_grads: Vec<Vec<f64>>,
    active_params: Vec<Vec<usize>>,
}

/// Precompute per-component yields, normalization integrals $Z_c(\theta)$, and $\nabla_\theta Z_c(\theta)$
/// ONCE outside the event loop.
fn prepare_unbinned_components(
    components: &[ParamComponent],
    domain: &[(f64, f64)],
    params: &[f64],
    want_grad: bool,
) -> Result<PreparedUnbinned, String> {
    let n_comp = components.len();
    let n_params = params.len();
    let mut yields = Vec::with_capacity(n_comp);
    let mut n_tot = 0.0_f64;
    let mut cacheable = Vec::with_capacity(n_comp);
    let mut z_vals = Vec::with_capacity(n_comp);
    let mut z_grads = Vec::with_capacity(n_comp);
    let mut active_params = Vec::with_capacity(n_comp);

    for comp in components {
        let nu = comp.yield_ref.eval(params);
        if !nu.is_finite() {
            return Err(format!("component '{}' has non-finite yield {nu}", comp.name));
        }
        yields.push(nu);
        n_tot += nu;

        let is_cacheable = pdf_has_constant_norm(&comp.pdf, domain.len());
        cacheable.push(is_cacheable);
        if is_cacheable {
            let mut zg = if want_grad {
                vec![0.0_f64; n_params]
            } else {
                Vec::new()
            };
            let z = comp.pdf.integral_and_grad(domain, params, &mut zg)?;
            if !z.is_finite() || z <= 0.0 {
                return Err(format!(
                    "component '{}' has non-positive normalization integral {z}",
                    comp.name
                ));
            }
            z_vals.push(z);
            z_grads.push(zg);
        } else {
            z_vals.push(1.0);
            z_grads.push(Vec::new());
        }
        if want_grad {
            active_params.push(comp.pdf.active_params());
        } else {
            active_params.push(Vec::new());
        }
    }

    Ok(PreparedUnbinned {
        yields,
        n_tot,
        cacheable,
        z_vals,
        z_grads,
        active_params,
    })
}

struct ChunkAccum {
    sum_ll: f64,
    sum_w: f64,
    sum_s: Vec<f64>,
    grad_data: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn eval_unbinned_chunk(
    range: std::ops::Range<usize>,
    components: &[ParamComponent],
    domain: &[(f64, f64)],
    data: &UnbinnedDataset,
    params: &[f64],
    prep: &PreparedUnbinned,
    want_grad: bool,
    weight_squared: bool,
) -> Result<ChunkAccum, String> {
    let n_comp = components.len();
    let n_params = params.len();
    let n_obs = data.columns.len();

    let mut sum_ll = 0.0_f64;
    let mut sum_w = 0.0_f64;
    let mut sum_s = vec![0.0_f64; n_comp];
    let mut grad_data = if want_grad {
        vec![0.0_f64; n_params]
    } else {
        Vec::new()
    };

    let mut x_ev = vec![0.0_f64; n_obs];
    let mut comp_p = vec![0.0_f64; n_comp];
    let mut g_scratch = if want_grad {
        vec![0.0_f64; n_params]
    } else {
        Vec::new()
    };

    for e in range {
        let w_raw = data.weights.as_ref().map_or(1.0, |ws| ws[e]);
        let we = if weight_squared { w_raw * w_raw } else { w_raw };
        for (d, col) in data.columns.iter().enumerate() {
            x_ev[d] = col[e];
        }

        let mut f_e = 0.0_f64;
        for c in 0..n_comp {
            let p_c = if prep.cacheable[c] {
                components[c].pdf.eval_unnorm(&x_ev, params) / prep.z_vals[c]
            } else {
                components[c].pdf.eval_norm(&x_ev, domain, params)?
            };
            comp_p[c] = p_c;
            f_e += prep.yields[c] * p_c;
        }
        if !f_e.is_finite() || f_e <= 0.0 {
            return Err(format!("non-positive unbinned mixture density {f_e} at event {e}"));
        }

        sum_ll += we * f_e.ln();
        sum_w += we;

        if want_grad && we != 0.0 {
            let inv_f = we / f_e;
            for c in 0..n_comp {
                sum_s[c] += inv_f * comp_p[c];
                let nu = prep.yields[c];
                if nu == 0.0 || prep.active_params[c].is_empty() {
                    continue;
                }
                if prep.cacheable[c] {
                    for &idx in &prep.active_params[c] {
                        if idx < n_params {
                            g_scratch[idx] = 0.0;
                        }
                    }
                    let _ = components[c]
                        .pdf
                        .eval_unnorm_and_grad(&x_ev, params, &mut g_scratch);
                    let fac = inv_f * nu / prep.z_vals[c];
                    for &idx in &prep.active_params[c] {
                        if idx < n_params {
                            grad_data[idx] -= fac * g_scratch[idx];
                        }
                    }
                } else {
                    g_scratch.fill(0.0);
                    let _ = components[c].pdf.eval_norm_and_grad(
                        &x_ev,
                        domain,
                        params,
                        &mut g_scratch,
                    )?;
                    let fac = inv_f * nu;
                    for &idx in &prep.active_params[c] {
                        if idx < n_params {
                            grad_data[idx] -= fac * g_scratch[idx];
                        }
                    }
                }
            }
        }
    }

    Ok(ChunkAccum {
        sum_ll,
        sum_w,
        sum_s,
        grad_data,
    })
}

fn eval_unbinned_channel(
    components: &[ParamComponent],
    domain: &[(f64, f64)],
    data: &UnbinnedDataset,
    extended: bool,
    params: &[f64],
    grad_out: &mut [f64],
    weight_squared: bool,
) -> Result<f64, String> {
    let want_grad = !grad_out.is_empty();
    let n_comp = components.len();
    let n_events = data.num_events();
    let prep = prepare_unbinned_components(components, domain, params, want_grad)?;

    if !extended && (!prep.n_tot.is_finite() || prep.n_tot <= 0.0) {
        return Err(format!(
            "non-extended channel has non-positive total yield {}",
            prep.n_tot
        ));
    }
    if extended && n_events == 0 && prep.n_tot < 0.0 {
        return Err(format!(
            "extended channel with 0 events has negative total yield {}",
            prep.n_tot
        ));
    }

    // Extended term weight scaling in weight-squared (RooFit SumW2Error) mode:
    // ext_scale = sum(w^2) / sum(w) when weighted, else 1.0.
    let ext_scale = if weight_squared && data.weights.is_some() {
        let sw = data.sum_weights;
        if sw.abs() > 0.0 {
            data.sum_weights_sq() / sw
        } else {
            1.0
        }
    } else {
        1.0
    };

    let (sum_ll, sum_w, sum_s) = if n_events == 0 {
        (0.0, 0.0, vec![0.0; n_comp])
    } else if n_events >= PARALLEL_EVENT_THRESHOLD {
        let n_chunks = n_events.div_ceil(PARALLEL_CHUNK_SIZE);
        let chunks: Result<Vec<ChunkAccum>, String> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * PARALLEL_CHUNK_SIZE;
                let end = (start + PARALLEL_CHUNK_SIZE).min(n_events);
                eval_unbinned_chunk(
                    start..end,
                    components,
                    domain,
                    data,
                    params,
                    &prep,
                    want_grad,
                    weight_squared,
                )
            })
            .collect();
        let chunks = chunks?;
        // Deterministic sequential reduction over chunks in index order.
        let mut tot_ll = 0.0_f64;
        let mut tot_w = 0.0_f64;
        let mut tot_s = vec![0.0_f64; n_comp];
        for ch in chunks {
            tot_ll += ch.sum_ll;
            tot_w += ch.sum_w;
            for (dst, &src) in tot_s.iter_mut().zip(&ch.sum_s) {
                *dst += src;
            }
            if want_grad {
                for (dst, &src) in grad_out.iter_mut().zip(&ch.grad_data) {
                    *dst += src;
                }
            }
        }
        (tot_ll, tot_w, tot_s)
    } else {
        let ch = eval_unbinned_chunk(
            0..n_events,
            components,
            domain,
            data,
            params,
            &prep,
            want_grad,
            weight_squared,
        )?;
        if want_grad {
            for (dst, &src) in grad_out.iter_mut().zip(&ch.grad_data) {
                *dst += src;
            }
        }
        (ch.sum_ll, ch.sum_w, ch.sum_s)
    };

    let nll = if extended {
        ext_scale * prep.n_tot - sum_ll
    } else {
        sum_w * prep.n_tot.ln() - sum_ll
    };

    if want_grad {
        // Add normalization derivative term +(nu_c * S_c / Z_c) * grad Z_c ONCE outside the event loop!
        for (c, &sc) in sum_s.iter().enumerate() {
            if prep.cacheable[c] {
                let fac = prep.yields[c] * sc / prep.z_vals[c];
                if fac != 0.0 {
                    for &idx in &prep.active_params[c] {
                        if let Some(slot) = grad_out.get_mut(idx) {
                            *slot += fac * prep.z_grads[c][idx];
                        }
                    }
                }
            }
        }
        // Accumulate yield parameter gradients ONCE outside the event loop!
        let yield_base = if extended {
            ext_scale
        } else {
            sum_w / prep.n_tot
        };
        for (c, comp) in components.iter().enumerate() {
            comp.yield_ref
                .accum_grad_at(&[], params, yield_base - sum_s[c], grad_out);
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

fn eval_binned_parametric_channel(
    components: &[ParamComponent],
    bin_edges: &[f64],
    data: &BinnedParametricData,
    params: &[f64],
    grad_out: &mut [f64],
    weight_squared: bool,
) -> Result<f64, String> {
    let want_grad = !grad_out.is_empty();
    let n_bins = data.counts.len();
    let n_params = params.len();

    let mut mu = vec![0.0_f64; n_bins];
    let mut dmu = if want_grad {
        vec![vec![0.0_f64; n_params]; n_bins]
    } else {
        Vec::new()
    };

    for comp in components {
        let nu = comp.yield_ref.eval(params);
        if !nu.is_finite() {
            return Err(format!("component '{}' has non-finite yield {nu}", comp.name));
        }
        let (probs, grads) = comp.pdf.bin_integrals_and_grad(bin_edges, params)?;
        for b in 0..n_bins {
            let pb = probs[b];
            mu[b] += nu * pb;
            if want_grad {
                comp.yield_ref.accum_grad_at(&[], params, pb, &mut dmu[b]);
                if nu != 0.0 {
                    for j in 0..n_params {
                        dmu[b][j] += nu * grads[b][j];
                    }
                }
            }
        }
    }

    let mut nll = 0.0_f64;
    for b in 0..n_bins {
        let n_b = data.counts[b];
        let (dev, pull) = poisson_deviance_and_pull(mu[b], n_b)?;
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
            for j in 0..n_params {
                grad_out[j] += fac * dmu[b][j];
            }
        }
    }
    Ok(nll)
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
    /// Invert the final Hessian and compute covariance / parameter errors / eigendecomposition (default `true`).
    pub compute_covariance: bool,
}

impl Default for ParametricFitOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_newton: 50,
            sumw2_error: false,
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
            warnings: Vec::new(),
            point: full,
            at_bound: Vec::new(),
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

    if fg(&x).0.is_finite() {
        for it in 0..opts.max_newton {
            steps = it + 1;
            let (f_old, gr) = fg(&x);
            if !f_old.is_finite() || gr.iter().any(|c| !c.is_finite()) {
                break;
            }
            h = adaptive_hessian(&fg, &x, &bounds);
            has_h = true;

            let held_flags = held_at_bound(&x, &gr, &bounds);
            let moving: Vec<usize> = (0..n).filter(|&i| !held_flags[i]).collect();
            let g_move = DVector::from_fn(moving.len(), |r, _| gr[moving[r]]);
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
            let mut f_new = fg(&new_x).0;
            while (!f_new.is_finite() || f_new > f_old) && scale > 1e-6 {
                scale *= 0.5;
                new_x = clip((0..n).map(|i| x[i] - scale * step[i]).collect());
                f_new = fg(&new_x).0;
            }
            if f_new.is_finite() && f_new <= f_old {
                let moved = new_x
                    .iter()
                    .zip(&x)
                    .any(|(&a, &b)| (a - b).abs() > 1e-15 * (1.0 + b.abs()));
                x = new_x;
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

    let (nll, final_grad) = fg(&x);
    if nll.is_finite() && (!has_h || (opts.max_newton == 0 && opts.compute_covariance)) {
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

    let converged =
        nll.is_finite() && edm.is_finite() && edm >= 0.0 && edm < opts.tolerance && free_smallest > 0.0;

    let (covariance, errors) = if h_finite && opts.compute_covariance {
        match h.clone().try_inverse() {
            Some(h_inv) => {
                let cov = if opts.sumw2_error && model.has_weighted_channels() {
                    let fg_w2 = |xf: &[f64]| -> (f64, Vec<f64>) {
                        let (v, gr) = model.nll_and_grad_weight_squared(&expand(xf));
                        (v, free.iter().map(|&i| gr[i]).collect())
                    };
                    let h2 = adaptive_hessian(&fg_w2, &x, &bounds);
                    if h2.iter().all(|v| v.is_finite()) {
                        let raw = &h_inv * &h2 * &h_inv;
                        (&raw + raw.transpose()) * 0.5
                    } else {
                        DMatrix::from_element(n, n, f64::NAN)
                    }
                } else {
                    (&h_inv + h_inv.transpose()) * 0.5
                };
                let errors = (0..n)
                    .map(|i| {
                        let diag = cov[(i, i)];
                        if diag.is_finite() {
                            diag.max(0.0).sqrt()
                        } else {
                            f64::NAN
                        }
                    })
                    .collect();
                (cov, errors)
            }
            None => (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n]),
        }
    } else {
        (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n])
    };

    let mut message = if converged {
        "converged".to_string()
    } else if !nll.is_finite() {
        "NLL is not finite".to_string()
    } else if free_smallest <= 0.0 || free_smallest.is_nan() {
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

    let point = expand(&x);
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
        warnings: Vec::new(),
        point,
        at_bound,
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
/// avoiding redundant per-node normalization integrals for constant-norm leaves and `AddPdf`s.
enum AsimovCompEval<'a> {
    CachedLeaf {
        pdf: &'a Pdf,
        z: f64,
    },
    CachedAdd {
        weights: Vec<f64>,
        children: Vec<(&'a Pdf, f64)>,
    },
    General {
        pdf: &'a Pdf,
    },
}

impl<'a> AsimovCompEval<'a> {
    fn build(
        comp: &'a ParamComponent,
        cacheable: bool,
        z_val: f64,
        n_dom: usize,
        n_obs: usize,
        domain: &[(f64, f64)],
        params: &[f64],
    ) -> Result<Self, String> {
        if cacheable {
            return Ok(Self::CachedLeaf {
                pdf: &comp.pdf,
                z: z_val,
            });
        }
        if n_dom == n_obs {
            if let Pdf::Add(add) = &comp.pdf {
                let coeffs_obs_free = add.coeffs.iter().all(|c| !param_ref_uses_obs(c));
                let children_cacheable = add
                    .pdfs
                    .iter()
                    .all(|child| pdf_has_constant_norm(child, n_dom));
                if coeffs_obs_free && children_cacheable {
                    let (weights, _) = add.component_weights(&[], params)?;
                    let mut children = Vec::with_capacity(add.pdfs.len());
                    for child in &add.pdfs {
                        let zc = child.integral(domain, params)?;
                        if !zc.is_finite() || zc <= 0.0 {
                            return Err(format!(
                                "component '{}' AddPdf child has non-positive normalization integral {zc}",
                                comp.name
                            ));
                        }
                        children.push((child, zc));
                    }
                    return Ok(Self::CachedAdd { weights, children });
                }
            }
        }
        Ok(Self::General { pdf: &comp.pdf })
    }

    #[inline]
    fn eval(&self, x: &[f64], domain: &[(f64, f64)], params: &[f64]) -> Result<f64, String> {
        match self {
            Self::CachedLeaf { pdf, z } => Ok(pdf.eval_unnorm(x, params) / *z),
            Self::CachedAdd { weights, children } => {
                let mut sum = 0.0_f64;
                for (&w, &(child, zc)) in weights.iter().zip(children) {
                    sum += w * (child.eval_unnorm(x, params) / zc);
                }
                Ok(sum)
            }
            Self::General { pdf } => pdf.eval_norm(x, domain, params),
        }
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
                let mut comp_evals = Vec::with_capacity(components.len());
                for (c, comp) in components.iter().enumerate() {
                    comp_evals.push(AsimovCompEval::build(
                        comp,
                        prep.cacheable[c],
                        prep.z_vals[c],
                        n_dom,
                        n_obs,
                        domain,
                        params,
                    )?);
                }

                if n_dom == n_obs {
                    // --- Full domain integration (1D / 2D / 3D / kD) ---
                    let mut feats_per_dim: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_dom];
                    let mut bps_per_dim: Vec<Vec<f64>> = vec![Vec::new(); n_dom];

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
                        if n_dom >= 2 {
                            consolidate_axis_features(&mut feats_per_dim[d]);
                        } else {
                            dedup_features(&mut feats_per_dim[d]);
                        }
                    }

                    // Build per-axis graded edges + adaptive bisection.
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

                    let (n_uni, step_fac, half_span, growth, max_panels_axis) = match n_dom {
                        1 => (32usize, 0.5_f64, 12.0_f64, 1.4_f64, 16_384usize),
                        2 => (12usize, 0.75_f64, 10.0_f64, 1.5_f64, 512usize),
                        _ => (4usize, 1.0_f64, 8.0_f64, 1.6_f64, 64usize),
                    };
                    let mut axis_edges = build_axis_edges(
                        n_uni,
                        step_fac,
                        half_span,
                        growth,
                        ASIMOV_ADAPT_TOL,
                        max_panels_axis,
                    )?;
                    let node_budget = if n_dom == 1 {
                        131_072usize
                    } else {
                        ASIMOV_MAX_TENSOR_NODES
                    };

                    let count_tensor_nodes = |edges: &[Vec<f64>]| -> Option<usize> {
                        edges.iter().try_fold(1usize, |acc, e| {
                            acc.checked_mul(e.len().saturating_sub(1).saturating_mul(8))
                        })
                    };

                    if n_dom >= 2
                        && count_tensor_nodes(&axis_edges).is_none_or(|n| n > node_budget)
                    {
                        // Retry once with a coarser graded mesh; mandatory closure check below
                        // will verify whether it still resolves every component to <= 1e-9.
                        axis_edges = build_axis_edges(
                            if n_dom == 2 { 6 } else { 3 },
                            1.25,
                            8.0,
                            1.7,
                            ASIMOV_ADAPT_TOL,
                            if n_dom == 2 { 256 } else { 32 },
                        )?;
                    }

                    // Helper to materialize Asimov dataset AND compute exact per-component closure
                    // integrals `sum_i w_i * p_c(x_i)` in a single pass.
                    type AsimovMeshData = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);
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
                        Ok((cols, weights, comp_ints))
                    };

                    let (mut cols, mut weights, mut comp_ints) =
                        eval_mesh_and_closure(&axis_edges)?;

                    // Mandatory closure check: |sum_i w_i * f_c(x_i) - 1.0| <= 1e-9 for EVERY component.
                    let worst_closure = |ints: &[f64]| -> Option<(usize, f64)> {
                        ints.iter()
                            .enumerate()
                            .filter_map(|(c, &v)| {
                                let err = if v.is_finite() {
                                    (v - 1.0).abs()
                                } else {
                                    f64::INFINITY
                                };
                                (err > ASIMOV_CLOSURE_TOL).then_some((c, err))
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                    };

                    if worst_closure(&comp_ints).is_some() {
                        // Targeted adaptive refinement pass: tighter bisection + bisect all panels
                        // if still within budget.
                        let mut refined_edges = axis_edges.clone();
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
                            let r1 = adapt_panel_edges_1d(
                                &refined_edges[0],
                                &mut dens,
                                1e-12,
                                40,
                                16_384,
                            );
                            if r1.len() > refined_edges[0].len() {
                                refined_edges[0] = r1;
                            } else if refined_edges[0].len().saturating_sub(1) * 2 <= 16_384 {
                                let mut split_all = Vec::with_capacity(refined_edges[0].len() * 2);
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
                        if refined_edges != axis_edges {
                            let (c2, w2, i2) = eval_mesh_and_closure(&refined_edges)?;
                            cols = c2;
                            weights = w2;
                            comp_ints = i2;
                        }
                    }

                    if let Some((bad_c, bad_err)) = worst_closure(&comp_ints) {
                        return Err(format!(
                            "generate_asimov_parametric_at: Asimov quadrature closure check failed in channel '{name}' for component '{}' (|sum(w * f_c) - 1| = {:.3e} > {:.1e}, integral = {:.12})",
                            components[bad_c].name,
                            bad_err,
                            ASIMOV_CLOSURE_TOL,
                            comp_ints[bad_c]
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
                    for feats in &mut feats_per_dim {
                        consolidate_axis_features(feats);
                    }

                    // Representative conditioning probes (first, middle, last in sorted order) for
                    // adaptive panel bisection.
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

                    let (n_uni, step_fac, half_span, growth) = match n_dom {
                        1 => (32usize, 0.5_f64, 12.0_f64, 1.4_f64),
                        2 => (10usize, 0.75_f64, 10.0_f64, 1.5_f64),
                        _ => (4usize, 1.0_f64, 8.0_f64, 1.6_f64),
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
                                4_096,
                            );
                            axis_edges.push(refined);
                        } else {
                            axis_edges.push(init_edges);
                        }
                    }

                    type CondAsimovMeshData = (Vec<Vec<f64>>, Vec<f64>, Vec<f64>);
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
                        Ok((cols, weights, comp_ints))
                    };

                    let (mut cols, mut weights, mut comp_ints) = eval_cond_mesh(&axis_edges)?;
                    let worst_closure = |ints: &[f64]| -> Option<(usize, f64)> {
                        ints.iter()
                            .enumerate()
                            .filter_map(|(c, &v)| {
                                let err = if v.is_finite() {
                                    (v - 1.0).abs()
                                } else {
                                    f64::INFINITY
                                };
                                (err > ASIMOV_CLOSURE_TOL).then_some((c, err))
                            })
                            .max_by(|a, b| a.1.total_cmp(&b.1))
                    };

                    if worst_closure(&comp_ints).is_some() && n_dom == 1 {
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
                        let mut refined_edges = axis_edges.clone();
                        let r1 =
                            adapt_panel_edges_1d(&refined_edges[0], &mut dens, 1e-12, 32, 4_096);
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
                            let (c2, w2, i2) = eval_cond_mesh(&refined_edges)?;
                            cols = c2;
                            weights = w2;
                            comp_ints = i2;
                        }
                    }

                    if let Some((bad_c, bad_err)) = worst_closure(&comp_ints) {
                        return Err(format!(
                            "generate_asimov_parametric_at: conditional Asimov quadrature closure check failed in channel '{name}' for component '{}' (|sum(w * f_c) - 1| = {:.3e} > {:.1e}, integral = {:.12})",
                            components[bad_c].name,
                            bad_err,
                            ASIMOV_CLOSURE_TOL,
                            comp_ints[bad_c]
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

                let counts: Vec<usize> = if *extended {
                    yields
                        .iter()
                        .map(|&nu| rng.poisson(nu).max(0.0).round() as usize)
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

                for (c, &nc) in counts.iter().enumerate() {
                    if nc == 0 {
                        continue;
                    }
                    if n_dom == n_obs {
                        let sampled = components[c].pdf.sample(domain, params, nc, rng)?;
                        for d in 0..n_obs {
                            cols[d].extend_from_slice(&sampled[d]);
                        }
                    } else {
                        // Conditional-only observables: bootstrap conditioning values from existing data,
                        // then sample the 1D integrated observable conditioned on each draw.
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
                        }
                    }
                }

                *data = UnbinnedDataset::from_columns(observables.clone(), cols)?;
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
                data.counts = expected
                    .into_iter()
                    .map(|mu| rng.poisson(mu.max(0.0)))
                    .collect();
                data.sumw2 = None;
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

/// Multi-start 1D profile-likelihood wrapper for a [`ParametricModel`], mirroring [`crate::stats::Profile`].
struct ParametricProfile<'a> {
    model: &'a ParametricModel,
    poi_name: String,
    extra_fixed: Vec<(String, f64)>,
    best: FitResult,
    best_r: f64,
    min_nll: f64,
    solutions: Vec<(f64, Vec<f64>)>,
    fit_opts: ParametricFitOptions,
}

impl<'a> ParametricProfile<'a> {
    fn new_with_hint(
        model: &'a ParametricModel,
        poi_name: &str,
        extra_fixed: Vec<(String, f64)>,
        hint_r: Option<f64>,
    ) -> Result<Self, String> {
        let poi_idx = model
            .index(poi_name)
            .ok_or_else(|| format!("unknown POI '{poi_name}'"))?;
        let (lo, hi) = model.bounds[poi_idx];
        let fit_opts = ParametricFitOptions {
            compute_covariance: true,
            ..ParametricFitOptions::default()
        };

        let mut best = fit_parametric_with(model, &extra_fixed, None, &fit_opts, &crate::quiet)?;
        let start0 = model.with_value(&model.initial, poi_name, 0.0_f64.clamp(lo, hi))?;
        let alt0 =
            fit_parametric_with(model, &extra_fixed, Some(&start0), &fit_opts, &crate::quiet)?;
        if alt0.nll.is_finite() && (!best.nll.is_finite() || alt0.nll < best.nll) {
            best = alt0;
        }
        if let Some(hr) = hint_r {
            let start_h = model.with_value(&model.initial, poi_name, hr.clamp(lo, hi))?;
            let alt_h = fit_parametric_with(
                model,
                &extra_fixed,
                Some(&start_h),
                &fit_opts,
                &crate::quiet,
            )?;
            if alt_h.nll.is_finite() && (!best.nll.is_finite() || alt_h.nll < best.nll) {
                best = alt_h;
            }
        }
        let best_r = best.point[poi_idx];
        let min_nll = best.nll;
        let solutions = vec![(best_r, best.point.clone())];
        Ok(Self {
            model,
            poi_name: poi_name.to_string(),
            extra_fixed,
            best,
            best_r,
            min_nll,
            solutions,
            fit_opts: ParametricFitOptions {
                compute_covariance: false,
                ..ParametricFitOptions::default()
            },
        })
    }

    fn nll(&mut self, r: f64) -> f64 {
        let mut near = 0usize;
        for (i, (x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }
        let mut fixed = self.extra_fixed.clone();
        fixed.push((self.poi_name.clone(), r));
        let Ok(mut res) = fit_parametric_with(
            self.model,
            &fixed,
            Some(&self.solutions[near].1),
            &self.fit_opts,
            &crate::quiet,
        ) else {
            return f64::NAN;
        };
        if (self.solutions[near].0 - self.best_r).abs() > 0.0 {
            if let Ok(alt) = fit_parametric_with(
                self.model,
                &fixed,
                Some(&self.best.point),
                &self.fit_opts,
                &crate::quiet,
            ) {
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
        }
        if res.nll.is_finite() {
            if let Some(entry) = self.solutions.iter_mut().find(|(x, _)| *x == r) {
                entry.1 = res.point;
            } else {
                self.solutions.push((r, res.point));
            }
        }
        res.nll
    }

    fn q(&mut self, r: f64) -> f64 {
        let q = 2.0 * (self.nll(r) - self.min_nll);
        if q.is_nan() {
            q
        } else {
            q.max(0.0)
        }
    }
}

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
pub fn significance_parametric(
    model: &ParametricModel,
    opts: &SignificanceOptions,
    log: &dyn Fn(&str),
) -> Result<Significance, String> {
    model.validate()?;
    let mu0 = opts.signal_for_significance;
    if !mu0.is_finite() {
        return Err(format!(
            "significance_parametric: signal_for_significance must be finite, got {mu0}"
        ));
    }
    if opts.expected && !opts.expect_signal.is_finite() {
        return Err(format!(
            "significance_parametric: expect_signal must be finite, got {}",
            opts.expect_signal
        ));
    }

    let mut m = if opts.expected {
        let nom = model.nominal(opts.expect_signal);
        for w in model.asimov_binning_warnings(&nom) {
            log(&w);
        }
        generate_asimov_parametric_at(model, &nom)?
    } else {
        model.clone()
    };
    let poi_idx = m.primary_poi()?;
    let poi_name = m.names[poi_idx].clone();
    if m.bounds[poi_idx].1 < mu0 {
        return Err(format!(
            "significance_parametric: null signal {} exceeds upper bound {} of '{}'",
            g(mu0, 6),
            g(m.bounds[poi_idx].1, 6),
            poi_name
        ));
    }
    if opts.uncapped {
        if m.bounds[poi_idx].0 >= mu0 || m.bounds[poi_idx].0 == 0.0 {
            m.bounds[poi_idx].0 = f64::NEG_INFINITY;
        }
    } else {
        m.bounds[poi_idx].0 = mu0;
    }

    let hint = if opts.expected {
        Some(opts.expect_signal)
    } else if mu0 != 0.0 {
        Some(mu0)
    } else {
        None
    };
    let mut prof = ParametricProfile::new_with_hint(&m, &poi_name, Vec::new(), hint)?;
    let null = prof.nll(mu0);
    if !null.is_finite() || !prof.min_nll.is_finite() {
        return Err(format!(
            "significance_parametric: non-finite NLL (min = {}, null at {} = {})",
            prof.min_nll,
            g(mu0, 6),
            null
        ));
    }
    let raw_q = (2.0 * (null - prof.min_nll)).max(0.0);
    let (q0, z) = if opts.uncapped {
        if raw_q > 0.0 {
            let sign = if prof.best_r < mu0 { -1.0 } else { 1.0 };
            (sign * raw_q, sign * raw_q.sqrt())
        } else {
            (0.0, 0.0)
        }
    } else if raw_q > 0.0 && prof.best_r > mu0 {
        (raw_q, raw_q.sqrt())
    } else {
        (0.0, 0.0)
    };
    let pvalue = norm_sf(z);
    log(&format!(
        "  parametric significance: best fit {} = {}, q0 = {}, Z = {}, p = {}",
        poi_name,
        g(prof.best_r, 4),
        g(q0, 5),
        g(z, 5),
        g(pvalue, 5)
    ));
    Ok(Significance {
        significance: z,
        q0,
        best_r: prof.best_r,
        pvalue,
        uncapped: opts.uncapped,
        null_signal: mu0,
    })
}

fn cls_parametric(
    data: &mut ParametricProfile<'_>,
    asimov: &mut ParametricProfile<'_>,
    r: f64,
    qtilde: bool,
) -> (f64, f64, f64) {
    let qmu = if r < data.best_r { 0.0 } else { data.q(r) };
    let qa = asimov.q(r);
    let mut pmu = norm_sf(qmu.sqrt());
    let mut one_minus_pb = norm_cdf(qa.sqrt() - qmu.sqrt());
    if qtilde && qmu > qa && qa > 0.0 {
        let mos = qa.sqrt();
        pmu = norm_sf((qmu + qa) / (2.0 * mos));
        one_minus_pb = norm_sf((qmu - qa) / (2.0 * mos));
    }
    let cls = if one_minus_pb > 0.0 {
        pmu / one_minus_pb
    } else {
        0.0
    };
    (cls, pmu, one_minus_pb)
}

fn bracket_above(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
) -> Result<f64, String> {
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let hi = origin + offset;
        if f(hi) < 0.0 {
            return Ok(hi);
        }
        offset *= 2.0;
    }
    Err(format!(
        "no upper limit below r = {}",
        g(origin + offset, 6)
    ))
}

fn bracket_below(
    f: &mut dyn FnMut(f64) -> f64,
    origin: f64,
    step: f64,
    lo_limit: f64,
) -> Result<f64, String> {
    let mut prev = origin;
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let probe = (origin - offset).max(lo_limit);
        let val = f(probe);
        if val < 0.0 || !val.is_finite() {
            if val.is_finite() {
                return Ok(probe);
            }
            let (mut finite_end, mut bad_end) = (prev, probe);
            for _ in 0..50 {
                let mid = 0.5 * (finite_end + bad_end);
                let vm = f(mid);
                if vm.is_finite() {
                    if vm < 0.0 {
                        return Ok(mid);
                    }
                    finite_end = mid;
                } else {
                    bad_end = mid;
                }
            }
            return Ok(finite_end);
        }
        if probe <= lo_limit {
            return Err(format!("no limit crossing above r = {}", g(lo_limit, 6)));
        }
        prev = probe;
        offset *= 2.0;
    }
    Err(format!(
        "no limit crossing above r = {}",
        g(origin - offset, 6)
    ))
}

fn prepare_asimov_poi_bounds(asimov: &mut ParametricModel, mu0: f64, qtilde: bool) -> Result<(), String> {
    let poi_idx = asimov.primary_poi()?;
    if mu0 == 0.0 {
        asimov.bounds[poi_idx].0 = 0.0;
    } else if qtilde {
        asimov.bounds[poi_idx].0 = 0.0_f64.min(mu0);
    } else if asimov.bounds[poi_idx].0 > 0.0_f64.min(mu0) {
        asimov.bounds[poi_idx].0 = f64::NEG_INFINITY;
    }
    if asimov.bounds[poi_idx].1 < mu0 {
        asimov.bounds[poi_idx].1 = f64::INFINITY;
    }
    // Widen upper bound if finite so Brent bracketing can explore large r if needed.
    if asimov.bounds[poi_idx].1.is_finite() {
        asimov.bounds[poi_idx].1 = f64::INFINITY;
    }
    Ok(())
}

/// Observed and 5-quantile expected asymptotic upper limits on the primary POI of a [`ParametricModel`]
/// (`Combine -M AsymptoticLimits`), supporting `qtilde=1/0`, `CLs`/`Pmu`, `blind`, `expected_only`,
/// `observed_only`, and `signal_for_expected`.
pub fn asymptotic_limits_parametric(
    model: &ParametricModel,
    opts: &LimitsOptions,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    model.validate()?;
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!(
            "asymptotic_limits_parametric: cl must be in (0, 1), got {}",
            opts.cl
        ));
    }
    let alpha = 1.0 - opts.cl;
    if opts.expected_only && opts.observed_only {
        return Err(
            "asymptotic_limits_parametric: expected_only and observed_only cannot both be true"
                .into(),
        );
    }
    if opts.blind && opts.observed_only {
        return Err(
            "asymptotic_limits_parametric: blind and observed_only cannot both be true".into(),
        );
    }
    if !opts.signal_for_expected.is_finite() {
        return Err(format!(
            "asymptotic_limits_parametric: signal_for_expected must be finite, got {}",
            opts.signal_for_expected
        ));
    }

    let poi_idx = model.primary_poi()?;
    let poi_name = model.names[poi_idx].clone();
    let compute_expected = !opts.observed_only;
    let compute_observed = !opts.blind && !opts.expected_only;
    let mu0 = opts.signal_for_expected;

    // Background-only Asimov dataset (r = 0): pre-fit when blind, post-fit otherwise.
    let mut asimov_bkg = if opts.blind {
        let nom0 = model.nominal(0.0);
        for w in model.asimov_binning_warnings(&nom0) {
            log(&w);
        }
        generate_asimov_parametric_at(model, &nom0)?
    } else {
        generate_asimov_parametric(model, &[(poi_name.clone(), 0.0)], log)?
    };
    prepare_asimov_poi_bounds(&mut asimov_bkg, 0.0, opts.qtilde)?;
    let mut pa_bkg = ParametricProfile::new_with_hint(&asimov_bkg, &poi_name, Vec::new(), Some(0.0))?;
    log(&format!(
        "  Asimov best fit {} = {} (should be ~0)",
        poi_name,
        g(pa_bkg.best_r, 4)
    ));

    let compute_exp_on = |pa_exp: &mut ParametricProfile<'_>,
                          mu0_val: f64|
     -> Result<[f64; 5], String> {
        let z_shift = if mu0_val == 0.0 {
            0.0
        } else {
            let nll_zero = pa_exp.nll(0.0);
            if !nll_zero.is_finite() || !pa_exp.min_nll.is_finite() {
                return Err(format!(
                    "cannot evaluate background-only NLL on Asimov dataset at r = {}",
                    g(mu0_val, 6)
                ));
            }
            let q0_a = (2.0 * (nll_zero - pa_exp.min_nll)).max(0.0);
            if mu0_val >= 0.0 {
                q0_a.sqrt()
            } else {
                -q0_a.sqrt()
            }
        };
        let best_r = pa_exp.best_r;
        let poi_lo = pa_exp.model.bounds[poi_idx].0;
        let mut expected = [f64::NAN; 5];

        for (i, &(_, p)) in QUANTILES.iter().enumerate() {
            let n_q = norm_ppf(p);
            let pb_exp = if mu0_val == 0.0 {
                p
            } else {
                norm_cdf(n_q + z_shift)
            };
            let w_q = match opts.rule {
                LimitRule::Cls => pb_exp,
                LimitRule::Pmu => 1.0,
            };
            let s_q = n_q + norm_isf(alpha * w_q);
            let target = s_q * s_q;

            if !opts.legacy_pmu_compat && s_q <= 0.0 {
                // REV-STAT-03: exact non-positive quantile branch (never square negative s_q into a
                // spurious positive limit and never fall through to the right-side search).
                let left_anchor = if opts.qtilde { 0.0_f64.min(best_r) } else { poi_lo };
                if s_q == 0.0 || best_r <= left_anchor {
                    expected[i] = best_r.max(left_anchor);
                    continue;
                }
                let mut f = |r: f64| target - pa_exp.q(r);
                if left_anchor.is_finite() && f(left_anchor) < 0.0 {
                    expected[i] = brentq(&mut f, left_anchor, best_r, 1e-9, 1e-7, 100)?;
                    continue;
                }
                if !opts.qtilde {
                    let step = best_r.abs().max(1.0) * 0.5;
                    if let Ok(lo_cross) = bracket_below(&mut f, best_r, step, poi_lo) {
                        expected[i] = brentq(&mut f, lo_cross, best_r, 1e-9, 1e-7, 100)?;
                        continue;
                    }
                }
                expected[i] = if left_anchor.is_finite() {
                    left_anchor
                } else {
                    0.0
                };
                continue;
            }

            if opts.legacy_pmu_compat && mu0_val != 0.0 && s_q < 0.0 {
                let mut f = |r: f64| target - pa_exp.q(r);
                let left_anchor = if opts.qtilde { 0.0_f64.min(best_r) } else { poi_lo };
                if best_r > left_anchor && left_anchor.is_finite() && f(left_anchor) < 0.0 {
                    expected[i] = brentq(&mut f, left_anchor, best_r, 1e-9, 1e-7, 100)?;
                    continue;
                }
                if !opts.qtilde {
                    let step = best_r.abs().max(1.0) * 0.5;
                    if let Ok(lo_cross) = bracket_below(&mut f, best_r, step, poi_lo) {
                        expected[i] = brentq(&mut f, lo_cross, best_r, 1e-9, 1e-7, 100)?;
                        continue;
                    }
                }
            }

            let mut f = |r: f64| target - pa_exp.q(r);
            if mu0_val == 0.0 {
                let start = if i > 2 && expected[2].is_finite() {
                    expected[2]
                } else {
                    1.0
                };
                let hi = bracket_above(&mut f, 0.0, start.max(1e-3))?;
                expected[i] = match brentq(&mut f, 0.0, hi, 1e-9, 1e-7, 100) {
                    Ok(limit) => limit,
                    Err(_) if best_r > 0.0 => {
                        let hi2 = if hi > best_r {
                            hi
                        } else {
                            bracket_above(&mut f, best_r, best_r.max(1e-3))?
                        };
                        brentq(&mut f, best_r, hi2, 1e-9, 1e-7, 100)?
                    }
                    Err(e) => return Err(e),
                };
            } else {
                let start_step = if i > 2 && expected[2].is_finite() && expected[2] > best_r {
                    expected[2] - best_r
                } else {
                    best_r.abs().max(1.0)
                };
                let hi = bracket_above(&mut f, best_r, start_step.max(1e-3))?;
                expected[i] = brentq(&mut f, best_r, hi, 1e-9, 1e-7, 100)?;
            }
        }
        let text: Vec<String> = QUANTILES
            .iter()
            .zip(&expected)
            .map(|((k, _), v)| format!("{k} {}", g(*v, 5)))
            .collect();
        log(&format!("  expected: {}", text.join(", ")));
        Ok(expected)
    };

    let expected = if compute_expected {
        if mu0 == 0.0 {
            compute_exp_on(&mut pa_bkg, 0.0)?
        } else {
            let mut asimov_exp = if opts.blind {
                generate_asimov_parametric_at(model, &model.nominal(mu0))?
            } else {
                generate_asimov_parametric(model, &[(poi_name.clone(), mu0)], log)?
            };
            prepare_asimov_poi_bounds(&mut asimov_exp, mu0, opts.qtilde)?;
            let mut pa_exp =
                ParametricProfile::new_with_hint(&asimov_exp, &poi_name, Vec::new(), Some(mu0))?;
            compute_exp_on(&mut pa_exp, mu0)?
        }
    } else {
        [f64::NAN; 5]
    };

    let mut out = Limits {
        expected,
        observed: None,
    };

    if compute_observed {
        let mut data_model = model.clone();
        if opts.qtilde {
            data_model.bounds[poi_idx].0 = 0.0;
        } else if data_model.bounds[poi_idx].0 >= 0.0 {
            data_model.bounds[poi_idx].0 = f64::NEG_INFINITY;
        }
        if data_model.bounds[poi_idx].1.is_finite() {
            data_model.bounds[poi_idx].1 = f64::INFINITY;
        }

        let mut pd = ParametricProfile::new_with_hint(&data_model, &poi_name, Vec::new(), None)?;
        log(&format!("  data best fit {} = {}", poi_name, g(pd.best_r, 4)));
        let best = pd.best_r;
        let scale = if expected[2].is_finite() && expected[2] > 0.0 {
            expected[2]
        } else {
            pd.best
                .names
                .iter()
                .position(|n| n == &poi_name)
                .map(|i| pd.best.errors[i])
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(1.0)
        };

        let rule = opts.rule;
        let qtilde = opts.qtilde;
        let mut eval_tails = |r: f64| -> (f64, f64, f64) {
            if !qtilde && rule == LimitRule::Pmu {
                let qmu = if r < pd.best_r { 0.0 } else { pd.q(r) };
                let pmu = norm_sf(qmu.sqrt());
                (pmu, pmu, 1.0)
            } else {
                cls_parametric(&mut pd, &mut pa_bkg, r, qtilde)
            }
        };
        let pick = |(cls_v, pmu_v, _): (f64, f64, f64)| -> f64 {
            match rule {
                LimitRule::Cls => cls_v,
                LimitRule::Pmu => pmu_v,
            }
        };

        let mut lo = best.max(0.0) + 1e-4 * scale;
        if !qtilde && rule == LimitRule::Pmu && best < 0.0 && pick(eval_tails(lo)) <= alpha {
            let lo_neg = best + 1e-4 * scale.min((0.0 - best).abs().max(1e-6));
            let mut f_neg = |r: f64| pick(eval_tails(r)) - alpha;
            if f_neg(lo_neg) > 0.0 && f_neg(lo) <= 0.0 {
                let obs = brentq(&mut f_neg, lo_neg, lo, 1e-9, 1e-7, 100)?;
                log(&format!("  observed: {}", g(obs, 5)));
                out.observed = Some(obs);
                return Ok(out);
            }
            lo = lo_neg;
        }

        let mut f = |r: f64| pick(eval_tails(r)) - alpha;
        let start_offset = scale.max(lo.abs()).max(1e-3);
        let hi = bracket_above(&mut f, lo, start_offset)?;
        let obs = brentq(&mut f, lo, hi, 1e-9, 1e-7, 100)?;
        log(&format!("  observed: {}", g(obs, 5)));
        out.observed = Some(obs);
    }

    Ok(out)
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

    let singles = singles_parametric(model, &poi_names, fixed, &crate::quiet)?;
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
