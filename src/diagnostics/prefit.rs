//! The constraints of the parameters before the fit: their covariance, and Combine's `nuisances_prefit_res`.

use std::collections::HashMap;

use nalgebra::DMatrix;
use serde_json::{json, Value};

use crate::exotic_pdfs::ExoticConstraint;
use crate::model::{McStatModel, Model};
/// Prior/constraint distribution kind for a nuisance parameter in [`NuisancesPrefitRes`].
pub use crate::pulls::PriorKind as NuisancePriorKind;

/// One parameter entry in [`NuisancesPrefitRes`].
#[derive(Debug, Clone, PartialEq)]
pub struct PrefitNuisance {
    /// Parameter name.
    pub name: String,
    /// Prior distribution kind.
    pub kind: NuisancePriorKind,
    /// Pre-fit central value / prior mean.
    pub mean: f64,
    /// Pre-fit symmetric uncertainty (prior standard deviation; never zeroed by flat nuisances).
    pub error: f64,
    /// Lower 1-sigma width.
    pub sigma_down: f64,
    /// Upper 1-sigma width.
    pub sigma_up: f64,
    /// Parameter bounds `(lo, hi)` (infinite where unbounded).
    pub bounds: (f64, f64),
    /// Whether the parameter carries a likelihood constraint term (`false` for `Flat` and `Unconstrained`).
    pub constrained: bool,
}

impl PrefitNuisance {
    fn new(
        name: String,
        kind: NuisancePriorKind,
        mean: f64,
        (sigma_down, sigma_up): (f64, f64),
        bounds: (f64, f64),
    ) -> Self {
        use NuisancePriorKind::{Flat, Unconstrained};
        PrefitNuisance {
            name,
            kind,
            mean,
            error: 0.5 * (sigma_down + sigma_up),
            sigma_down,
            sigma_up,
            bounds,
            constrained: !matches!(kind, Flat | Unconstrained),
        }
    }

    /// Serialize as JSON (infinite bounds are represented as `null`).
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "kind": self.kind.as_str(),
            "mean": self.mean,
            "error": self.error,
            "sigma_down": self.sigma_down,
            "sigma_up": self.sigma_up,
            "bounds": [self.bounds.0, self.bounds.1],
            "constrained": self.constrained,
        })
    }
}

/// Structured pre-fit nuisance summary (`nuisances_prefit_res` in Combine's `FitDiagnostics`).
///
/// Built analytically from the model's prior constraints so flat `lnU`/`shapeU` nuisances retain
/// their uniform prior width `(hi - lo) / sqrt(12)` and never corrupt or zero constrained
/// nuisances' uncertainties (matching Combine `main` commit `1b40285`).
#[derive(Debug, Clone, PartialEq)]
pub struct NuisancesPrefitRes {
    /// Pre-fit nuisance parameters (non-constant, non-POI model parameters plus merged BB-lite parameters).
    pub params: Vec<PrefitNuisance>,
    /// Pre-fit prior covariance matrix (`params.len() x params.len()`, diagonal).
    pub covariance: Vec<Vec<f64>>,
}

impl NuisancesPrefitRes {
    /// Look up one pre-fit nuisance entry by name.
    pub fn get(&self, name: &str) -> Option<&PrefitNuisance> {
        self.params.iter().find(|p| p.name == name)
    }

    /// Names of all nuisances in order.
    pub fn names(&self) -> Vec<&str> {
        self.params.iter().map(|p| p.name.as_str()).collect()
    }

    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "names": self.names(),
            "params": self.params.iter().map(PrefitNuisance::to_json).collect::<Vec<_>>(),
            "covariance": self.covariance,
        })
    }
}

/// The variance of an exotic constraint (`gmM`, `trG`, `unif`, `dFD`, `dFD2`), if it has one.
fn exotic_variance(constraint: &ExoticConstraint) -> Option<f64> {
    Some(constraint.theoretical_variance()).filter(|var| var.is_finite() && *var >= 0.0)
}

/// The pre-fit diagonal prior covariance matrix over all model parameters (`Model::names`).
///
/// Gaussian constraints carry `((sigma_down + sigma_up) / 2)^2`, Poisson constraints carry
/// `initial.max(1)`, flat nuisances (`lnU`/`shapeU`) carry `(hi - lo)^2 / 12`, and constant,
/// unconstrained, and POI parameters carry `0`.
pub fn prior_covariance(model: &Model) -> DMatrix<f64> {
    let n = model.names.len();
    let mut prior = DMatrix::zeros(n, n);
    for c in &model.constraints {
        prior[(c.index, c.index)] = (0.5 * (c.sigma_down + c.sigma_up)).powi(2);
    }
    // a Poisson constraint's prior width: the square root of its mean
    for &k in &model.poisson {
        prior[(k, k)] = model.initial[k].max(1.0);
    }
    // a flat nuisance (lnU, shapeU) is uniform over its range: a twelfth of the range squared
    for k in (0..n).filter(|&k| model.is_flat(k)) {
        let (lo, hi) = model.bounds[k];
        if lo.is_finite() && hi.is_finite() {
            prior[(k, k)] = (hi - lo).powi(2) / 12.0;
        }
    }
    for constraint in &model.exotic_constraints {
        let k = constraint.param_idx();
        if !model.is_constraint_ignored(k) {
            if let Some(variance) = exotic_variance(constraint) {
                prior[(k, k)] = variance;
            }
        }
    }
    for &k in &model.constant {
        prior[(k, k)] = 0.0;
    }
    prior
}

/// The kind, the mean and the widths of parameter `k` before the fit.
fn prefit_of(model: &Model, k: usize) -> (NuisancePriorKind, f64, (f64, f64)) {
    if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
        let kind = if (c.sigma_down - c.sigma_up).abs() < 1e-12 {
            NuisancePriorKind::Gaussian
        } else {
            NuisancePriorKind::AsymmetricGaussian
        };
        return (kind, model.gobs[k], (c.sigma_down, c.sigma_up));
    }
    let start = model.initial[k];
    if model.poisson.contains(&k) {
        let error = start.max(1.0).sqrt();
        return (NuisancePriorKind::Poisson, start, (error, error));
    }
    let mut exotic = model.exotic_constraints.iter();
    if let Some(constraint) = exotic.find(|c| c.param_idx() == k && !model.is_constraint_ignored(k))
    {
        let kind = match constraint {
            ExoticConstraint::Uniform { .. } => NuisancePriorKind::Flat,
            ExoticConstraint::GammaMult { .. } => NuisancePriorKind::Poisson,
            _ => NuisancePriorKind::Gaussian,
        };
        let error = exotic_variance(constraint).map_or(0.0, f64::sqrt);
        return (kind, constraint.theoretical_mean(), (error, error));
    }
    if model.is_flat(k) {
        let (lo, hi) = model.bounds[k];
        let error = if lo.is_finite() && hi.is_finite() {
            (hi - lo) / 12.0_f64.sqrt()
        } else {
            0.0
        };
        return (NuisancePriorKind::Flat, start, (error, error));
    }
    (NuisancePriorKind::Unconstrained, start, (0.0, 0.0))
}

/// Build the structured pre-fit nuisance summary (`nuisances_prefit_res`) for `model`.
///
/// Includes every non-constant, non-POI parameter in `model.names` plus every merged
/// Barlow-Beeston-lite `prop_bin<ch>_bin<idx>` parameter. Flat nuisances (`lnU`/`shapeU`)
/// retain their exact uniform width `(hi - lo) / sqrt(12)` without zeroing any constrained
/// nuisance's uncertainty.
pub fn prefit_nuisance_summary(model: &Model) -> NuisancesPrefitRes {
    let mut params = Vec::new();
    for (k, name) in model.names.iter().enumerate() {
        if model.pois.contains(&k) || *name == model.poi || model.constant.contains(&k) {
            continue;
        }
        let (kind, mean, widths) = prefit_of(model, k);
        params.push(PrefitNuisance::new(
            name.clone(),
            kind,
            mean,
            widths,
            model.bounds[k],
        ));
    }
    // Include merged Barlow-Beeston-lite parameters (`prop_bin<ch>_bin<idx>`), matching Combine.
    let kind = match model.mc_stat_model {
        McStatModel::GaussianBbLite => NuisancePriorKind::Gaussian,
        McStatModel::GammaBbLite => NuisancePriorKind::Poisson,
    };
    let range = model.bb_range.unwrap_or(f64::INFINITY);
    let mut bins_before: HashMap<&str, usize> = HashMap::new();
    for (b, channel) in model.channel_of.iter().enumerate() {
        let in_channel = bins_before.entry(channel).or_insert(0);
        if model.bb[b] {
            let name = format!("prop_bin{channel}_bin{in_channel}");
            let (mean, bounds) = (model.bb_gobs[b], (-range, range));
            params.push(PrefitNuisance::new(name, kind, mean, (1.0, 1.0), bounds));
        }
        *in_channel += 1;
    }
    let mut covariance = vec![vec![0.0; params.len()]; params.len()];
    for (i, p) in params.iter().enumerate() {
        covariance[i][i] = p.error * p.error;
    }
    NuisancesPrefitRes { params, covariance }
}
