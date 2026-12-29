//! 1D NLL and analytic-derivative slice profiler (`combineTool.py -M FastScan` without Minuit or ROOT).
//!
//! Holding every other parameter fixed at a reference point (pre-fit or best-fit), each free parameter is swept
//! independently over a grid. At every point, [`FastScan`] records:
//! - $\Delta\mathrm{NLL}(\theta) = \mathrm{NLL}(\theta) - \mathrm{NLL}(\theta_{\mathrm{ref}})$,
//! - the exact analytic first derivative $\partial\mathrm{NLL}/\partial\theta$ from [`Model::nll_and_grad`], and
//! - the local second derivative $\partial^2\mathrm{NLL}/\partial\theta^2$ via finite differences of the analytic
//!   gradient.
//!
//! Each slice is automatically inspected for five common likelihood pathologies:
//! - [`AnomalyKind::Kink`]: $C^0$ gradient discontinuities or sharp $C^1$ curvature jumps (verified via adaptive
//!   interval bisection to avoid false positives on steep smooth functions such as `AsymPow`),
//! - [`AnomalyKind::NegativeCurvature`]: regions with $\partial^2\mathrm{NLL}/\partial\theta^2 < -\epsilon$
//!   (non-convexity, e.g. same-sided `lnN` or multimodal Barlow-Beeston-lite bins),
//! - [`AnomalyKind::FlatDirection`]: $|\partial^2\mathrm{NLL}/\partial\theta^2| < \epsilon$ everywhere along the
//!   finite slice,
//! - [`AnomalyKind::DomainCliff`]: `NaN` or infinite NLL/gradient evaluations (e.g. non-positive expected yields),
//! - [`AnomalyKind::Asymmetry`]: strong asymmetry of $\Delta\mathrm{NLL}$ between symmetric steps around the
//!   reference value.

use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};

use crate::model::Model;
use crate::pyfmt::g;

mod slice;

/// Configuration for a [`FastScan`] sweep.
#[derive(Debug, Clone)]
pub struct FastScanConfig {
    /// Number of grid points per parameter slice (must be at least 3; default 51).
    pub points: usize,
    /// Number of prior standard deviations (or characteristic scales) to scan on each side of the reference point
    /// when `default_range` is `None` (default `3.0`, giving `[-3, +3]` for standard unit-Gaussian nuisances).
    pub n_sigma: f64,
    /// Optional explicit `(lo, hi)` range applied to all parameters without a per-parameter override.
    pub default_range: Option<(f64, f64)>,
    /// Per-parameter explicit scan range overrides `(name, lo, hi)` (not clamped to model bounds so domain cliffs
    /// outside nominal bounds can also be probed).
    pub ranges: Vec<(String, f64, f64)>,
    /// Optional regex patterns; when non-empty, only matching parameters are scanned (`--match`).
    pub match_patterns: Vec<String>,
    /// Optional regex patterns; matching parameters are excluded (`--no-match`).
    pub exclude_patterns: Vec<String>,
    /// Whether to include parameters marked constant in `Model::constant` (default `false`).
    pub include_constant: bool,
    /// Clamp auto-selected and `default_range` scan endpoints to finite `Model::bounds` (default `true`).
    pub clamp_to_bounds: bool,
    /// Curvature threshold below which a slice is flagged as a flat direction (default `1e-6`).
    pub flat_curvature_eps: f64,
    /// Negative-curvature threshold below which non-convexity is reported (default `1e-4`).
    pub neg_curvature_eps: f64,
    /// Minimum absolute gradient jump required to confirm a $C^0$ kink (default `1e-2`).
    pub kink_grad_jump_abs: f64,
    /// Minimum relative gradient jump required to confirm a $C^0$ kink (default `0.25`).
    pub kink_grad_jump_rel: f64,
    /// Relative $\Delta\mathrm{NLL}$ asymmetry threshold around the reference point (default `0.25`).
    pub asymmetry_threshold: f64,
}

impl Default for FastScanConfig {
    fn default() -> Self {
        FastScanConfig {
            points: 51,
            n_sigma: 3.0,
            default_range: None,
            ranges: Vec::new(),
            match_patterns: Vec::new(),
            exclude_patterns: Vec::new(),
            include_constant: false,
            clamp_to_bounds: true,
            flat_curvature_eps: 1e-6,
            neg_curvature_eps: 1e-4,
            kink_grad_jump_abs: 1e-2,
            kink_grad_jump_rel: 0.25,
            asymmetry_threshold: 0.25,
        }
    }
}

/// Kind of likelihood pathology detected on a 1D parameter slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnomalyKind {
    /// Gradient discontinuity ($C^0$ kink) or abrupt curvature jump ($C^1$ kink).
    Kink,
    /// Non-convex region where $\partial^2\mathrm{NLL}/\partial\theta^2 < -\epsilon$.
    NegativeCurvature,
    /// Flat direction where $|\partial^2\mathrm{NLL}/\partial\theta^2| < \epsilon$ everywhere.
    FlatDirection,
    /// `NaN` or infinite NLL or gradient values encountered inside the scan range.
    DomainCliff,
    /// Pronounced asymmetry of $\Delta\mathrm{NLL}$ on opposite sides of the reference value.
    Asymmetry,
}

impl AnomalyKind {
    /// Short machine-readable tag for JSON and tables.
    pub fn as_str(self) -> &'static str {
        match self {
            AnomalyKind::Kink => "kink",
            AnomalyKind::NegativeCurvature => "negative_curvature",
            AnomalyKind::FlatDirection => "flat_direction",
            AnomalyKind::DomainCliff => "domain_cliff",
            AnomalyKind::Asymmetry => "asymmetry",
        }
    }
}

/// One detected anomaly on a parameter slice.
#[derive(Debug, Clone, PartialEq)]
pub struct Anomaly {
    /// Category of anomaly.
    pub kind: AnomalyKind,
    /// Parameter value where the anomaly occurs (if localized).
    pub theta: Option<f64>,
    /// Quantitative severity (e.g. jump size, minimum negative curvature, asymmetry ratio, or non-finite count).
    pub severity: f64,
    /// Human-readable explanation.
    pub message: String,
}

/// One evaluated point along a parameter's 1D slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanPoint {
    /// Parameter coordinate $\theta$.
    pub theta: f64,
    /// Raw negative log-likelihood $\mathrm{NLL}(\theta)$.
    pub nll: f64,
    /// Shift relative to the reference point, $\mathrm{NLL}(\theta) - \mathrm{NLL}(\theta_{\mathrm{ref}})$.
    pub delta_nll: f64,
    /// Exact analytic first derivative $\partial\mathrm{NLL}/\partial\theta$.
    pub grad: f64,
    /// Second derivative $\partial^2\mathrm{NLL}/\partial\theta^2$ via finite difference of the analytic gradient.
    pub d2nll: f64,
}

/// The complete 1D slice profile and diagnostics of one parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamSlice {
    /// Parameter name.
    pub name: String,
    /// Index in `Model::names`.
    pub index: usize,
    /// Value of this parameter in the reference vector.
    pub reference: f64,
    /// Scanned `[lo, hi]` interval.
    pub range: (f64, f64),
    /// Evaluated points in ascending `theta` order.
    pub points: Vec<ScanPoint>,
    /// Minimum finite $\Delta\mathrm{NLL}$ across the slice (`NaN` if none finite).
    pub min_delta_nll: f64,
    /// Maximum finite $\Delta\mathrm{NLL}$ across the slice (`NaN` if none finite).
    pub max_delta_nll: f64,
    /// Minimum finite $\partial^2\mathrm{NLL}/\partial\theta^2$ across the slice (`NaN` if none finite).
    pub min_d2nll: f64,
    /// Maximum finite $\partial^2\mathrm{NLL}/\partial\theta^2$ across the slice (`NaN` if none finite).
    pub max_d2nll: f64,
    /// Local $\partial^2\mathrm{NLL}/\partial\theta^2$ at `reference`.
    pub d2nll_at_ref: f64,
    /// Peak relative asymmetry of $\Delta\mathrm{NLL}$ for symmetric offsets around `reference` in `[0, 1]`.
    pub asymmetry: f64,
    /// Number of points with non-finite NLL or gradient.
    pub non_finite_count: usize,
    /// Automatically detected anomalies for this parameter.
    pub anomalies: Vec<Anomaly>,
}

impl ParamSlice {
    /// Whether this parameter has at least one anomaly of kind `kind`.
    pub fn has_anomaly(&self, kind: AnomalyKind) -> bool {
        self.anomalies.iter().any(|a| a.kind == kind)
    }

    fn to_json(&self) -> Value {
        let anomaly = |a: &Anomaly| {
            json!({
                "kind": a.kind.as_str(),
                "theta": a.theta,
                "severity": a.severity,
                "message": a.message,
            })
        };
        let point = |p: &ScanPoint| {
            json!({
                "theta": p.theta,
                "nll": p.nll,
                "delta_nll": p.delta_nll,
                "grad": p.grad,
                "d2nll": p.d2nll,
            })
        };
        json!({
            "name": self.name,
            "index": self.index,
            "reference": self.reference,
            "range": [self.range.0, self.range.1],
            "min_delta_nll": self.min_delta_nll,
            "max_delta_nll": self.max_delta_nll,
            "min_d2nll": self.min_d2nll,
            "max_d2nll": self.max_d2nll,
            "d2nll_at_ref": self.d2nll_at_ref,
            "asymmetry": self.asymmetry,
            "non_finite_count": self.non_finite_count,
            "anomalies": self.anomalies.iter().map(anomaly).collect::<Vec<Value>>(),
            "points": self.points.iter().map(point).collect::<Vec<Value>>(),
        })
    }
}

/// Result of running a 1D [`fast_scan`] over a [`Model`].
#[derive(Debug, Clone, PartialEq)]
pub struct FastScan {
    /// Full reference parameter vector (order of `Model::names`).
    pub reference: Vec<f64>,
    /// NLL evaluated at `reference`.
    pub ref_nll: f64,
    /// Per-parameter 1D slices in `Model::names` order.
    pub slices: Vec<ParamSlice>,
}

/// Run a `FastScan` 1D NLL and derivative sweep around `reference` (pre-fit `model.initial` or best-fit `fit.point`).
pub fn fast_scan(
    model: &Model,
    reference: &[f64],
    config: &FastScanConfig,
) -> Result<FastScan, String> {
    FastScan::run(model, reference, config)
}

impl FastScan {
    /// Run a `FastScan` 1D NLL and derivative sweep around `reference`.
    pub fn run(model: &Model, reference: &[f64], config: &FastScanConfig) -> Result<Self, String> {
        if reference.len() != model.names.len() {
            return Err(format!(
                "FastScan: reference vector has {} entries, model has {} parameters",
                reference.len(),
                model.names.len()
            ));
        }
        let selection = config.checked_selection()?;
        let (ref_nll, _) = model.nll_and_grad(reference);
        let is_scanned = |&k: &usize| {
            (config.include_constant || !model.constant.contains(&k))
                && selection.includes(&model.names[k])
        };
        let parameters: Vec<usize> = (0..model.names.len()).filter(is_scanned).collect();
        let slice_of = |k: usize| {
            let range = scan_range(model, k, reference[k], config)?;
            Some(slice::scan(model, reference, ref_nll, k, range, config))
        };
        Ok(FastScan {
            reference: reference.to_vec(),
            ref_nll,
            slices: parameters.into_par_iter().filter_map(slice_of).collect(),
        })
    }

    /// Look up one scanned parameter slice by name.
    pub fn slice(&self, name: &str) -> Option<&ParamSlice> {
        self.slices.iter().find(|s| s.name == name)
    }

    /// Whether any scanned parameter has at least one detected anomaly.
    pub fn has_anomalies(&self) -> bool {
        self.slices.iter().any(|s| !s.anomalies.is_empty())
    }

    /// All slices that have at least one detected anomaly.
    pub fn anomalous_params(&self) -> Vec<&ParamSlice> {
        let slices = self.slices.iter();
        slices.filter(|s| !s.anomalies.is_empty()).collect()
    }

    /// Formatted plain-text diagnostic summary table.
    pub fn table(&self) -> String {
        let widths = self.slices.iter().map(|s| s.name.len());
        let width = widths.max().unwrap_or(0).max(9);
        let row = |cells: [&str; 8]| {
            let [name, reference, range, at_ref, min, max, asymmetry, anomalies] = cells;
            format!(
                "{name:<width$} {reference:>9} {range:>17} {at_ref:>11} {min:>11} {max:>11} {asymmetry:>7}  {anomalies}"
            )
        };
        let titles = [
            "parameter",
            "ref",
            "range",
            "d2NLL@ref",
            "min d2NLL",
            "max dNLL",
            "asym",
            "anomalies",
        ];
        let mut lines = vec![row(titles), "-".repeat(width + 80)];
        for s in &self.slices {
            let kinds: Vec<&str> = s.anomalies.iter().map(|a| a.kind.as_str()).collect();
            let status = if kinds.is_empty() {
                "ok".to_string()
            } else {
                kinds.join(",")
            };
            lines.push(row([
                &s.name,
                &g(s.reference, 4),
                &format!("[{}, {}]", g(s.range.0, 3), g(s.range.1, 3)),
                &g(s.d2nll_at_ref, 4),
                &g(s.min_d2nll, 4),
                &g(s.max_delta_nll, 4),
                &g(s.asymmetry, 3),
                &status,
            ]));
        }
        lines.push(format!(
            "scanned {} parameters (ref NLL = {}); {} with anomalies",
            self.slices.len(),
            g(self.ref_nll, 6),
            self.anomalous_params().len()
        ));
        lines.join("\n")
    }

    /// Export the complete scan (slices, grid points, derivatives, and anomalies) as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "ref_nll": self.ref_nll,
            "n_params": self.slices.len(),
            "n_anomalous": self.anomalous_params().len(),
            "slices": self.slices.iter().map(ParamSlice::to_json).collect::<Vec<Value>>(),
        })
    }
}

/// The patterns that choose the parameters to scan.
struct Selection {
    include: Vec<Regex>,
    exclude: Vec<Regex>,
}

impl Selection {
    fn includes(&self, name: &str) -> bool {
        let matches = |patterns: &[Regex]| patterns.iter().any(|pattern| pattern.is_match(name));
        (self.include.is_empty() || matches(&self.include)) && !matches(&self.exclude)
    }
}

impl FastScanConfig {
    fn checked_selection(&self) -> Result<Selection, String> {
        if self.points < 3 {
            return Err(format!(
                "FastScan: points must be at least 3 (got {})",
                self.points
            ));
        }
        if !(self.n_sigma.is_finite() && self.n_sigma > 0.0) {
            return Err(format!(
                "FastScan: n_sigma must be finite and positive (got {})",
                self.n_sigma
            ));
        }
        let compiled = |patterns: &[String], what: &str| -> Result<Vec<Regex>, String> {
            let compile = |pattern: &String| {
                Regex::new(pattern).map_err(|e| format!("FastScan {what} regex '{pattern}': {e}"))
            };
            patterns.iter().map(compile).collect()
        };
        let selection = Selection {
            include: compiled(&self.match_patterns, "match")?,
            exclude: compiled(&self.exclude_patterns, "exclude")?,
        };
        let is_range = |lo: f64, hi: f64| lo.is_finite() && hi.is_finite() && hi > lo;
        for (name, lo, hi) in &self.ranges {
            if !is_range(*lo, *hi) {
                return Err(format!(
                    "FastScan: invalid range [{lo}, {hi}] for parameter '{name}'"
                ));
            }
        }
        match self.default_range {
            Some((lo, hi)) if !is_range(lo, hi) => {
                Err(format!("FastScan: invalid default_range [{lo}, {hi}]"))
            }
            _ => Ok(selection),
        }
    }
}

/// Choose the scan range `[lo, hi]` for parameter `k` around `x0`. Returns `None` if bounds are degenerate (`lo >= hi`).
fn scan_range(model: &Model, k: usize, x0: f64, config: &FastScanConfig) -> Option<(f64, f64)> {
    let name = &model.names[k];
    if let Some(&(_, lo, hi)) = config.ranges.iter().rev().find(|(n, _, _)| n == name) {
        return Some((lo, hi));
    }

    let (lowest, highest) = model.bounds[k];
    let around = |down: f64, up: f64| (x0 - config.n_sigma * down, x0 + config.n_sigma * up);
    let (mut lo, mut hi) = if let Some(range) = config.default_range {
        range
    } else if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
        around(c.sigma_down, c.sigma_up)
    } else if model.poisson.contains(&k) {
        let sigma = x0.max(model.gobs[k]).max(1.0).sqrt();
        let (lo, hi) = around(sigma, sigma);
        (lo.max(1e-4), hi)
    } else if lowest.is_finite() && highest.is_finite() {
        (lowest, highest)
    } else {
        let scale = x0.abs().max(1.0);
        around(scale, scale)
    };
    if config.clamp_to_bounds {
        (lo, hi) = (lo.max(lowest), hi.min(highest));
    }
    (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
}
