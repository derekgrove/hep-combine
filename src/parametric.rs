//! Unbinned 1D/2D/3D extended maximum likelihood, binned parametric channels (`RooParametricShapeBinPdf`),
//! and simultaneous hybrid likelihood engine (`G2.04`–`G2.05`).
//!
//! Built directly on top of [`crate::pdfs`] (19 pure-Rust differentiable CMS analytic PDFs and combinators),
//! [`crate::lbfgs`], [`crate::fit`], [`crate::model`], and [`crate::stats`], with `#![forbid(unsafe_code)]`,
//! exact analytic gradients, precomputed per-component normalizations, deterministic `rayon` parallelization
//! for large datasets (`num_events >= 2048`), RooFit-compatible `SumW2Error(true)` and Huber–White sandwich
//! covariances, Asimov & frequentist toy generation, and full `Significance`, `AsymptoticLimits`, 1D profile
//! scans, and 1D/2D/N-D `MultiDim` grid + singles interval drivers.

mod channel;
mod constraints;
mod data;
mod fit;
mod nll;
mod pseudo_data;
mod quadrature;
mod scan;

use std::collections::BTreeMap;

use channel::UnbinnedChannel;
pub use channel::{ParamComponent, ParametricChannel};
pub use constraints::{CountConstraint, CountConstraintKind, MultiVarGaussianConstraint};
pub use data::{BinnedParametricData, ChannelData, UnbinnedDataset};
pub(crate) use fit::FreeNll;
pub use fit::{fit_parametric, fit_parametric_with, ParametricFitOptions};
use nll::{template_params, PreparedUnbinned};
pub use pseudo_data::{
    generate_asimov_parametric, generate_asimov_parametric_at, generate_toy_parametric,
};
pub use scan::{
    asymptotic_limits_parametric, multidim_grid_parametric, profile_nll_1d_parametric,
    significance_parametric, singles_parametric, ParametricGridPoint, ParametricMultiDimResult,
    ParametricPoiSpec, ParametricSinglesInterval,
};

use crate::model::{Constraint, FormulaConstraint, Model};
use crate::pyfmt::g;

/// Simultaneous parametric, binned-parametric, and hybrid binned-template statistical model.
///
/// All structural fields are `pub` and `Clone + Debug + Send + Sync` so Stage 3B-2 modules
/// (`discrete.rs` discrete profiling / `RooMultiPdf` envelope fits and `workspace/compile.rs`)
/// can swap active PDFs, freeze inactive parameters via `fixed`, and run envelope / bias studies
/// directly on top of this engine without duplicating likelihood or optimizer code.
#[derive(Debug, Clone, Default)]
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

impl ParametricModel {
    /// Create an empty parametric model.
    pub fn new() -> Self {
        Self::default()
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
        let (channel, observable) = (channel.into(), observable.into());
        let mut declared = self.observable_nbins.iter_mut();
        match declared.find(|(c, o, _)| *c == channel && *o == observable) {
            Some(entry) => entry.2 = nbins,
            None => self.observable_nbins.push((channel, observable, nbins)),
        }
    }

    /// Check every unbinned channel for signal peak features narrower than the declared observable
    /// binning (or RooFit's default 100-bin grid if undeclared), returning human-readable warnings
    /// explaining why CMS Combine's binned Asimov would disagree with `hep-combine`'s continuous
    /// quadrature Asimov.
    pub fn asimov_binning_warnings(&self, params: &[f64]) -> Vec<String> {
        let mut warnings = Vec::new();
        for channel in &self.channels {
            let ParametricChannel::Unbinned {
                name,
                observables,
                domain,
                components,
                ..
            } = channel
            else {
                continue;
            };
            for (d, (observable, &(lo, hi))) in observables.iter().zip(domain).enumerate() {
                let signals = components.iter().filter(|c| c.is_signal);
                let features = signals.flat_map(|c| c.pdf.features_at(d, &[], domain, params));
                let widths = features.map(|(_, width)| width);
                let narrowest = widths
                    .filter(|width| width.is_finite() && *width > 0.0)
                    .fold(f64::INFINITY, f64::min);
                let mut declared = self.observable_nbins.iter();
                let declared = declared.find(|(c, o, _)| c == name && o == observable);
                let nbins = declared.map_or(100, |(_, _, nbins)| *nbins);
                let bin_width = (hi - lo) / nbins as f64;
                if nbins == 0 || !narrowest.is_finite() || bin_width <= narrowest {
                    continue;
                }
                let (narrowest, bin_width) = (g(narrowest, 4), g(bin_width, 4));
                warnings.push(if declared.is_some() {
                    format!(
                        "warning: channel '{name}' observable '{observable}' declared binning ({nbins} bins, width {bin_width}) is coarser than narrowest signal feature scale ({narrowest}); hep-combine uses continuous graded-quadrature Asimov while CMS Combine's binned Asimov will disagree"
                    )
                } else {
                    format!(
                        "warning: channel '{name}' observable '{observable}' narrowest signal feature scale ({narrowest}) is finer than RooFit's default 100-bin width ({bin_width}); hep-combine uses continuous graded-quadrature Asimov while CMS Combine (without setBins) will disagree"
                    )
                });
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
            return Err(format!(
                "parameter '{name}' already exists in ParametricModel"
            ));
        }
        if !initial.is_finite() {
            return Err(format!(
                "parameter '{name}' initial value must be finite, got {initial}"
            ));
        }
        check_bounds(&name, bounds)?;
        self.names.push(name);
        self.initial.push(initial);
        self.bounds.push(bounds);
        self.gobs.push(initial);
        Ok(self.names.len() - 1)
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
        check_index("constraint parameter", param_idx, self.names.len())?;
        let is_width = |sigma: f64| sigma.is_finite() && sigma > 0.0;
        if !mean.is_finite() || !is_width(sigma_down) || !is_width(sigma_up) {
            return Err(format!(
                "invalid Gaussian constraint (mean={mean}, sigma_down={sigma_down}, sigma_up={sigma_up})"
            ));
        }
        let constraint = Constraint {
            index: param_idx,
            mean,
            sigma_down,
            sigma_up,
        };
        match self.constraints.iter_mut().find(|c| c.index == param_idx) {
            Some(existing) => *existing = constraint,
            None => self.constraints.push(constraint),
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
        if let Some(last) = expr.max_arg().filter(|last| *last >= args.len()) {
            return Err(format!(
                "formula constraint references @{last} but only {} args provided",
                args.len()
            ));
        }
        for &k in &args {
            check_index("formula constraint parameter", k, self.names.len())?;
        }
        self.formula_constraints.push(FormulaConstraint {
            name: name.into(),
            expr,
            args,
            sigma,
        });
        let n = self.formula_constraints.len();
        if self.formula_constraint_gobs.len() < n {
            self.formula_constraint_gobs.resize(n, 0.0);
        }
        Ok(n - 1)
    }

    /// Add a dedicated Poisson, `gmN`, or `RooGamma` auxiliary constraint (`WS-18`).
    pub fn add_count_constraint(&mut self, constraint: CountConstraint) -> Result<usize, String> {
        constraint.validate(self.names.len())?;
        self.count_constraints.push(constraint);
        Ok(self.count_constraints.len() - 1)
    }

    /// Add a correlated multivariate Gaussian auxiliary constraint (`RooMultiVarGaussian`).
    pub fn add_multivar_gaussian_constraint(
        &mut self,
        constraint: MultiVarGaussianConstraint,
    ) -> Result<usize, String> {
        constraint.validate(self.names.len())?;
        self.multivar_constraints.push(constraint);
        Ok(self.multivar_constraints.len() - 1)
    }

    /// Register a named sub-range `[lo, hi]` on observable `observable` (`RooRealVar::setRange`).
    pub fn add_named_range(
        &mut self,
        observable: impl Into<String>,
        range_name: impl Into<String>,
        lo: f64,
        hi: f64,
    ) -> Result<(), String> {
        let (observable, range) = (observable.into(), range_name.into());
        if observable.is_empty() || range.is_empty() {
            return Err("add_named_range: observable and range_name must be non-empty".into());
        }
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(format!(
                "add_named_range('{observable}', '{range}'): require finite lo < hi, got [{lo}, {hi}]"
            ));
        }
        let ranges = self.named_ranges.entry(observable).or_default();
        ranges.insert(range, (lo, hi));
        Ok(())
    }

    /// Look up a named sub-range `[lo, hi]` registered on `observable`.
    pub fn named_range(&self, observable: &str, range_name: &str) -> Option<(f64, f64)> {
        self.named_ranges.get(observable)?.get(range_name).copied()
    }

    /// Set the active multi-interval fit ranges (e.g. blinded sidebands `[(100.0, 120.0), (130.0, 160.0)]`)
    /// for `channel_name` (`PAR-03`, `PAR-19`). Intervals are validated, sorted, and merged if overlapping.
    /// Passing an empty slice clears any fit-range restriction on `channel_name`.
    pub fn set_fit_ranges(
        &mut self,
        channel_name: impl Into<String>,
        ranges: &[(f64, f64)],
    ) -> Result<(), String> {
        let channel = channel_name.into();
        if ranges.is_empty() {
            self.clear_fit_ranges(&channel);
            return Ok(());
        }
        let ranges = canonical_fit_ranges(&channel, ranges)?;
        self.channel_fit_ranges.insert(channel, ranges);
        Ok(())
    }

    /// The names of all `Unbinned` and `BinnedParametric` channels.
    fn parametric_channels(&self) -> Vec<String> {
        let channels = self.channels.iter();
        let parametric = channels.filter(|channel| channel.primary_observable().is_some());
        parametric.map(|channel| channel.name().into()).collect()
    }

    /// Apply the same active multi-interval fit ranges to all `Unbinned` and `BinnedParametric` channels.
    pub fn set_all_channels_fit_ranges(&mut self, ranges: &[(f64, f64)]) -> Result<(), String> {
        let mut channels = self.parametric_channels().into_iter();
        channels.try_for_each(|channel| self.set_fit_ranges(channel, ranges))
    }

    /// Set the active fit ranges for `channel_name` by resolving one or more named ranges (or
    /// comma-separated range lists such as `"low,high"`) declared on that channel's primary observable.
    pub fn set_fit_range_names(
        &mut self,
        channel_name: &str,
        range_names: &[&str],
    ) -> Result<(), String> {
        let mut channels = self.channels.iter().filter(|c| c.name() == channel_name);
        let Some(observable) = channels.find_map(ParametricChannel::primary_observable) else {
            return Err(format!(
                "set_fit_range_names: channel '{channel_name}' not found or has no parametric observable"
            ));
        };
        let names = range_names.iter().flat_map(|names| names.split(','));
        let interval = |name: &str| {
            self.named_range(observable, name).ok_or_else(|| {
                format!(
                    "set_fit_range_names('{channel_name}'): undefined named range '{name}' on observable '{observable}'"
                )
            })
        };
        let names = names.map(str::trim).filter(|name| !name.is_empty());
        let intervals = names.map(interval).collect::<Result<Vec<_>, _>>()?;
        if intervals.is_empty() {
            return Err(format!(
                "set_fit_range_names('{channel_name}'): empty range list"
            ));
        }
        self.set_fit_ranges(channel_name, &intervals)
    }

    /// Apply named fit ranges (e.g. `&["low", "high"]` or `&["low,high"]`) to all parametric channels.
    pub fn set_all_channels_fit_range_names(&mut self, range_names: &[&str]) -> Result<(), String> {
        let mut channels = self.parametric_channels().into_iter();
        channels.try_for_each(|channel| self.set_fit_range_names(&channel, range_names))
    }

    /// Clear any active fit-range restriction on `channel_name` (restoring the full domain).
    pub fn clear_fit_ranges(&mut self, channel_name: &str) {
        self.channel_fit_ranges.remove(channel_name);
    }

    /// Active multi-interval fit ranges for `channel_name`, if restricted.
    pub fn fit_ranges_for(&self, channel_name: &str) -> Option<&[(f64, f64)]> {
        let ranges = self.channel_fit_ranges.get(channel_name)?;
        (!ranges.is_empty()).then_some(ranges)
    }

    /// Append a validated [`ParametricChannel`] to this model and return its channel index.
    ///
    /// For [`ParametricChannel::Unbinned`] channels, events lying strictly outside the declared
    /// observable `domain` are filtered out (matching RooFit `CutRange` import semantics, `PAR-01`)
    /// with a counted warning recorded in [`Self::warnings`].
    pub fn add_channel(&mut self, mut channel: ParametricChannel) -> Result<usize, String> {
        channel.validate(self.names.len())?;
        if let ParametricChannel::Unbinned {
            name, domain, data, ..
        } = &mut channel
        {
            let (filtered, dropped) = data.within(domain)?;
            if dropped > 0 {
                *data = filtered;
                self.warnings.push(format!(
                    "channel '{name}': dropped {dropped} unbinned event(s) outside declared observable domain {domain:?} (RooFit CutRange semantics)"
                ));
            }
        }
        self.channels.push(channel);
        Ok(self.channels.len() - 1)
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
        for (k, name) in model.names.iter().enumerate() {
            if let Some(existing) = self.index(name) {
                param_map.push(existing);
                continue;
            }
            let idx = self.add_param(name.clone(), model.initial[k], model.bounds[k])?;
            self.gobs[idx] = model.gobs[k];
            if model.constant.contains(&k) {
                self.constant.push(idx);
            }
            if self.pois.is_empty() && model.pois.contains(&k) {
                self.pois.push(idx);
            }
            param_map.push(idx);
        }

        // Every Gaussian constraint has one owner and one global observable: `self`, which adopts those of the
        // parameters that it does not constrain itself.
        let mut skip_constraints = Vec::new();
        for (i, c) in model.constraints.iter().enumerate() {
            if model.ignored_constraints.contains(&c.index) {
                continue;
            }
            let idx = param_map[c.index];
            if self.constraints.iter().all(|own| own.index != idx) {
                self.add_asym_gaussian_constraint(idx, c.mean, c.sigma_down, c.sigma_up)?;
                self.gobs[idx] = model.gobs[c.index];
            }
            skip_constraints.push(i);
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
        let first = self.pois.first().copied();
        first.ok_or_else(|| "ParametricModel has no POIs defined".to_string())
    }

    /// Primary POI name (`names[pois[0]]`).
    pub fn primary_poi_name(&self) -> Result<&str, String> {
        let idx = self.primary_poi()?;
        let name = self.names.get(idx).map(String::as_str);
        name.ok_or_else(|| format!("primary POI index {idx} out of bounds"))
    }

    /// Return a copy of `params` with named parameter `name` set to `value`.
    pub fn with_value(&self, params: &[f64], name: &str, value: f64) -> Result<Vec<f64>, String> {
        self.check_length(params)?;
        let Some(idx) = self.index(name) else {
            return Err(format!("unknown parameter '{name}'"));
        };
        let mut out = params.to_vec();
        out[idx] = value;
        Ok(out)
    }

    fn check_length(&self, params: &[f64]) -> Result<(), String> {
        if params.len() == self.names.len() {
            return Ok(());
        }
        Err(format!(
            "parameter vector length ({}) does not match model ({})",
            params.len(),
            self.names.len()
        ))
    }

    /// Nominal pre-fit parameter vector with constrained parameters at their global observables,
    /// unconstrained parameters at their initial values, and the primary POI set to `r`.
    pub fn nominal(&self, r: f64) -> Vec<f64> {
        let mut p = self.initial.clone();
        for c in &self.constraints {
            if let (Some(value), Some(gobs)) = (p.get_mut(c.index), self.gobs.get(c.index)) {
                *value = *gobs;
            }
        }
        if let Some(value) = self.pois.first().and_then(|&k| p.get_mut(k)) {
            *value = r;
        }
        p
    }

    /// Mask or unmask every channel matching `channel_name`. Returns `true` if at least one channel matched.
    pub fn set_channel_masked(&mut self, channel_name: &str, masked: bool) -> bool {
        let mut matched = false;
        for channel in &mut self.channels {
            if channel.name() == channel_name {
                channel.set_masked(masked);
                matched = true;
            }
        }
        matched
    }

    fn check_channel(&self, idx: usize) -> Result<(), String> {
        let n = self.channels.len();
        if idx < n {
            return Ok(());
        }
        Err(format!(
            "channel_idx {idx} out of range (model has {n} channels)"
        ))
    }

    /// Return a clone of this model with channel `channel_idx`'s dataset replaced by `data`.
    pub fn with_fixed_channel_data(
        &self,
        channel_idx: usize,
        data: ChannelData,
    ) -> Result<Self, String> {
        self.check_channel(channel_idx)?;
        let differs = |what: &str, given: usize, expected: usize| {
            Err(format!(
                "replacement data has {given} {what}, channel expects {expected}"
            ))
        };
        let mut replaced = self.clone();
        match (&mut replaced.channels[channel_idx], data) {
            (
                ParametricChannel::Unbinned {
                    name,
                    domain,
                    data,
                    observables,
                    ..
                },
                ChannelData::Unbinned(new),
            ) => {
                new.validate()?;
                let n = new.num_observables();
                if n != observables.len() {
                    return differs("observables", n, observables.len());
                }
                let (filtered, dropped) = new.within(domain)?;
                *data = filtered;
                if dropped > 0 {
                    replaced.warnings.push(format!(
                        "channel '{name}': dropped {dropped} replacement unbinned event(s) outside declared observable domain {domain:?} (RooFit CutRange semantics)"
                    ));
                }
            }
            (
                ParametricChannel::BinnedParametric {
                    data, bin_edges, ..
                },
                ChannelData::BinnedParametric(new),
            ) => {
                new.validate()?;
                let n = new.bin_edges.len();
                if n != bin_edges.len() {
                    return differs("bin edges", n, bin_edges.len());
                }
                *data = new;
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
                    return differs("bins", n_obs.len(), model.bins.len());
                }
                **model = model.with_data(Some(n_obs), gobs, bb_gobs);
            }
            (channel, _) => {
                return Err(format!(
                    "ChannelData variant does not match channel '{}' type",
                    channel.name()
                ));
            }
        }
        Ok(replaced)
    }

    /// Expected yield `(component_name, yield)` for every component/process in channel `channel_idx` at `params`.
    pub fn channel_expected_yields(
        &self,
        channel_idx: usize,
        params: &[f64],
    ) -> Result<Vec<(String, f64)>, String> {
        self.check_length(params)?;
        self.check_channel(channel_idx)?;
        Ok(match &self.channels[channel_idx] {
            ParametricChannel::Unbinned { components, .. }
            | ParametricChannel::BinnedParametric { components, .. } => {
                let expected = |c: &ParamComponent| (c.name.clone(), c.yield_ref.eval(params));
                components.iter().map(expected).collect()
            }
            ParametricChannel::BinnedTemplate {
                model, param_map, ..
            } => {
                let yields = model.cell_yields(&template_params(params, param_map)?);
                let names = model
                    .cells
                    .iter()
                    .map(|(bin, proc)| format!("{bin}/{proc}"));
                names.zip(yields).collect()
            }
        })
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
        for (name, &bounds) in self.names.iter().zip(&self.bounds) {
            check_bounds(name, bounds)?;
        }
        for &k in &self.pois {
            check_index("POI", k, n)?;
        }
        for &k in &self.constant {
            check_index("constant parameter", k, n)?;
        }
        for constraint in &self.constraints {
            check_index("constraint", constraint.index, n)?;
        }
        let gobs = &self.formula_constraint_gobs;
        if let Some(i) = gobs.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "formula_constraint_gobs[{i}] must be finite, got {}",
                gobs[i]
            ));
        }
        for constraint in &self.count_constraints {
            constraint.validate(n)?;
        }
        for constraint in &self.multivar_constraints {
            constraint.validate(n)?;
        }
        for (channel, ranges) in &self.channel_fit_ranges {
            canonical_fit_ranges(channel, ranges)?;
        }
        for channel in &self.channels {
            channel.validate(n)?;
        }
        Ok(())
    }

    /// Whether any unmasked channel carries non-unit event weights.
    pub fn has_weighted_channels(&self) -> bool {
        let mut channels = self.channels.iter();
        channels.any(|channel| !channel.is_masked() && channel.is_weighted())
    }
}

fn check_index(what: &str, index: usize, n_params: usize) -> Result<(), String> {
    if index < n_params {
        return Ok(());
    }
    Err(format!("{what} index {index} out of range (n={n_params})"))
}

/// Checks the parameters that an expression of the `kind` called `name` uses.
fn check_references(kind: &str, name: &str, used: &[usize], n_params: usize) -> Result<(), String> {
    match used.iter().find(|k| **k >= n_params) {
        Some(k) => Err(format!(
            "{kind} '{name}' references parameter index {k} out of range (n={n_params})"
        )),
        None => Ok(()),
    }
}

fn check_bounds(name: &str, (lo, hi): (f64, f64)) -> Result<(), String> {
    if lo <= hi {
        return Ok(());
    }
    Err(format!(
        "parameter '{name}' has invalid bounds [{lo}, {hi}]"
    ))
}

/// The intervals sorted, with those that overlap or touch merged.
fn canonical_fit_ranges(channel: &str, ranges: &[(f64, f64)]) -> Result<Vec<(f64, f64)>, String> {
    let is_empty = |(lo, hi): &&(f64, f64)| !lo.is_finite() || !hi.is_finite() || hi <= lo;
    if let Some((lo, hi)) = ranges.iter().find(is_empty) {
        return Err(format!(
            "channel '{channel}' fit_ranges: require finite lo < hi, got [{lo}, {hi}]"
        ));
    }
    let mut sorted = ranges.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::with_capacity(sorted.len());
    for (lo, hi) in sorted {
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
    }
    Ok(merged)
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
