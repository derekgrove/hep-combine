//! The channels of a parametric model and their components.

use super::check_references;
use super::data::{check_bin_edges, BinnedParametricData, UnbinnedDataset};
use crate::model::Model;
use crate::pdfs::{ParamRef, Pdf};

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

impl ParamComponent {
    /// The expected events, if finite.
    pub(super) fn finite_yield(&self, params: &[f64]) -> Result<f64, String> {
        let events = self.yield_ref.eval(params);
        if events.is_finite() {
            return Ok(events);
        }
        let name = &self.name;
        Err(format!("component '{name}' has non-finite yield {events}"))
    }
}

/// One likelihood channel in a simultaneous [`ParametricModel`](super::ParametricModel).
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
        /// shared Gaussian constraints already owned by
        /// [`ParametricModel::constraints`](super::ParametricModel::constraints).
        skip_constraints: Vec<usize>,
        masked: bool,
    },
}

/// The fields of a [`ParametricChannel::Unbinned`].
#[derive(Clone, Copy)]
pub(super) struct UnbinnedChannel<'a> {
    pub name: &'a str,
    pub domain: &'a [(f64, f64)],
    pub components: &'a [ParamComponent],
    pub data: &'a UnbinnedDataset,
    pub extended: bool,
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

    /// The components; an embedded datacard has none.
    pub(crate) fn components(&self) -> &[ParamComponent] {
        match self {
            Self::Unbinned { components, .. } | Self::BinnedParametric { components, .. } => {
                components
            }
            Self::BinnedTemplate { .. } => &[],
        }
    }

    pub(crate) fn components_mut(&mut self) -> &mut [ParamComponent] {
        match self {
            Self::Unbinned { components, .. } | Self::BinnedParametric { components, .. } => {
                components
            }
            Self::BinnedTemplate { .. } => &mut [],
        }
    }

    /// The observable that fit ranges restrict; an embedded datacard has none.
    pub(super) fn primary_observable(&self) -> Option<&str> {
        match self {
            Self::Unbinned { observables, .. } => observables.first().map(String::as_str),
            Self::BinnedParametric { observable, .. } => Some(observable),
            Self::BinnedTemplate { .. } => None,
        }
    }

    pub(super) fn as_unbinned(&self) -> Option<UnbinnedChannel<'_>> {
        match self {
            Self::Unbinned {
                name,
                domain,
                components,
                data,
                extended,
                ..
            } => Some(UnbinnedChannel {
                name,
                domain,
                components,
                data,
                extended: *extended,
            }),
            _ => None,
        }
    }

    /// Checks the channel in a model with `n_params` parameters.
    pub(super) fn validate(&self, n_params: usize) -> Result<(), String> {
        match self {
            Self::Unbinned {
                name,
                observables,
                domain,
                components,
                data,
                ..
            } => {
                let error = |why: String| Err(format!("unbinned channel '{name}' {why}"));
                if observables.is_empty() {
                    return error("requires >= 1 observable".into());
                }
                if domain.is_empty() || domain.len() > observables.len() {
                    return error(format!(
                        "domain length ({}) must be in 1..={}",
                        domain.len(),
                        observables.len()
                    ));
                }
                for (d, &(lo, hi)) in domain.iter().enumerate() {
                    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                        return error(format!("invalid domain[{d}] = [{lo}, {hi}]"));
                    }
                }
                data.validate()?;
                if data.num_observables() != observables.len() {
                    return error(format!(
                        "dataset has {} observables, channel declares {}",
                        data.num_observables(),
                        observables.len()
                    ));
                }
                check_components(name, components, n_params)
            }
            Self::BinnedParametric {
                name,
                bin_edges,
                components,
                data,
                ..
            } => {
                check_bin_edges(format_args!("channel '{name}'"), bin_edges)?;
                data.validate()?;
                let differs = |(a, b): (&f64, &f64)| (a - b).abs() > 1e-12 * (1.0 + b.abs());
                if data.bin_edges.len() != bin_edges.len()
                    || data.bin_edges.iter().zip(bin_edges).any(differs)
                {
                    return Err(format!(
                        "binned parametric channel '{name}' data.bin_edges do not match channel bin_edges"
                    ));
                }
                check_components(name, components, n_params)
            }
            Self::BinnedTemplate {
                name,
                model,
                param_map,
                skip_constraints,
                ..
            } => {
                let error = |why: String| Err(format!("BinnedTemplate channel '{name}' {why}"));
                if param_map.len() != model.names.len() {
                    return error(format!(
                        "param_map length ({}) does not match internal model ({})",
                        param_map.len(),
                        model.names.len()
                    ));
                }
                if let Some(k) = param_map.iter().find(|k| **k >= n_params) {
                    return error(format!("param_map: {k} out of range (n={n_params})"));
                }
                let n = model.constraints.len();
                if let Some(i) = skip_constraints.iter().find(|i| **i >= n) {
                    return error(format!(
                        "skip_constraints index {i} out of range (model has {n} constraints)"
                    ));
                }
                Ok(())
            }
        }
    }
}

fn check_components(
    channel: &str,
    components: &[ParamComponent],
    n_params: usize,
) -> Result<(), String> {
    if components.is_empty() {
        return Err(format!("channel '{channel}' requires >= 1 component"));
    }
    for component in components {
        let mut used = component.pdf.active_params();
        component.yield_ref.collect_params(&mut used);
        check_references("component", &component.name, &used, n_params)?;
    }
    Ok(())
}
