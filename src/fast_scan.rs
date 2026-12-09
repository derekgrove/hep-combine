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
use serde_json::{json, Map, Value};

use crate::model::Model;
use crate::pyfmt::g;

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
    pub fn run(
        model: &Model,
        reference: &[f64],
        config: &FastScanConfig,
    ) -> Result<Self, String> {
        if reference.len() != model.names.len() {
            return Err(format!(
                "FastScan: reference vector has {} entries, model has {} parameters",
                reference.len(),
                model.names.len()
            ));
        }
        if config.points < 3 {
            return Err(format!(
                "FastScan: points must be at least 3 (got {})",
                config.points
            ));
        }
        if !(config.n_sigma.is_finite() && config.n_sigma > 0.0) {
            return Err(format!(
                "FastScan: n_sigma must be finite and positive (got {})",
                config.n_sigma
            ));
        }
        let include_re: Vec<Regex> = config
            .match_patterns
            .iter()
            .map(|p| Regex::new(p).map_err(|e| format!("FastScan match regex '{p}': {e}")))
            .collect::<Result<_, _>>()?;
        let exclude_re: Vec<Regex> = config
            .exclude_patterns
            .iter()
            .map(|p| Regex::new(p).map_err(|e| format!("FastScan exclude regex '{p}': {e}")))
            .collect::<Result<_, _>>()?;
        for (name, lo, hi) in &config.ranges {
            if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                return Err(format!(
                    "FastScan: invalid range [{lo}, {hi}] for parameter '{name}'"
                ));
            }
        }
        if let Some((lo, hi)) = config.default_range {
            if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                return Err(format!("FastScan: invalid default_range [{lo}, {hi}]"));
            }
        }

        let (ref_nll, _) = model.nll_and_grad(reference);

        let indices: Vec<usize> = (0..model.names.len())
            .filter(|&k| {
                if !config.include_constant && model.constant.contains(&k) {
                    return false;
                }
                let name = &model.names[k];
                if !include_re.is_empty() && !include_re.iter().any(|r| r.is_match(name)) {
                    return false;
                }
                if exclude_re.iter().any(|r| r.is_match(name)) {
                    return false;
                }
                true
            })
            .collect();

        let slices: Vec<ParamSlice> = indices
            .into_par_iter()
            .filter_map(|k| {
                let range = scan_range(model, k, reference[k], config)?;
                Some(scan_parameter(model, reference, ref_nll, k, range, config))
            })
            .collect();

        Ok(FastScan {
            reference: reference.to_vec(),
            ref_nll,
            slices,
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
        self.slices
            .iter()
            .filter(|s| !s.anomalies.is_empty())
            .collect()
    }

    /// Formatted plain-text diagnostic summary table.
    pub fn table(&self) -> String {
        let name_w = self
            .slices
            .iter()
            .map(|s| s.name.len())
            .max()
            .unwrap_or(9)
            .max(9);
        let mut lines = vec![format!(
            "{:<name_w$} {:>9} {:>17} {:>11} {:>11} {:>11} {:>7}  {}",
            "parameter", "ref", "range", "d2NLL@ref", "min d2NLL", "max dNLL", "asym", "anomalies"
        )];
        lines.push("-".repeat(name_w + 80));
        for s in &self.slices {
            let range_str = format!("[{}, {}]", g(s.range.0, 3), g(s.range.1, 3));
            let tags: String = if s.anomalies.is_empty() {
                "ok".to_string()
            } else {
                s.anomalies
                    .iter()
                    .map(|a| a.kind.as_str())
                    .collect::<Vec<_>>()
                    .join(",")
            };
            lines.push(format!(
                "{:<name_w$} {:>9} {:>17} {:>11} {:>11} {:>11} {:>7}  {}",
                s.name,
                g(s.reference, 4),
                range_str,
                g(s.d2nll_at_ref, 4),
                g(s.min_d2nll, 4),
                g(s.max_delta_nll, 4),
                g(s.asymmetry, 3),
                tags,
            ));
        }
        let n_anom = self.anomalous_params().len();
        lines.push(format!(
            "scanned {} parameters (ref NLL = {}); {} with anomalies",
            self.slices.len(),
            g(self.ref_nll, 6),
            n_anom
        ));
        lines.join("\n")
    }

    /// Export the complete scan (slices, grid points, derivatives, and anomalies) as JSON.
    pub fn to_json(&self) -> Value {
        let slices: Vec<Value> = self
            .slices
            .iter()
            .map(|s| {
                let points: Vec<Value> = s
                    .points
                    .iter()
                    .map(|pt| {
                        json!({
                            "theta": json_num(pt.theta),
                            "nll": json_num(pt.nll),
                            "delta_nll": json_num(pt.delta_nll),
                            "grad": json_num(pt.grad),
                            "d2nll": json_num(pt.d2nll),
                        })
                    })
                    .collect();
                let anomalies: Vec<Value> = s
                    .anomalies
                    .iter()
                    .map(|a| {
                        json!({
                            "kind": a.kind.as_str(),
                            "theta": a.theta.map(json_num).unwrap_or(Value::Null),
                            "severity": json_num(a.severity),
                            "message": a.message,
                        })
                    })
                    .collect();
                let mut m = Map::new();
                m.insert("name".into(), json!(s.name));
                m.insert("index".into(), json!(s.index));
                m.insert("reference".into(), json_num(s.reference));
                m.insert("range".into(), json!([json_num(s.range.0), json_num(s.range.1)]));
                m.insert("min_delta_nll".into(), json_num(s.min_delta_nll));
                m.insert("max_delta_nll".into(), json_num(s.max_delta_nll));
                m.insert("min_d2nll".into(), json_num(s.min_d2nll));
                m.insert("max_d2nll".into(), json_num(s.max_d2nll));
                m.insert("d2nll_at_ref".into(), json_num(s.d2nll_at_ref));
                m.insert("asymmetry".into(), json_num(s.asymmetry));
                m.insert("non_finite_count".into(), json!(s.non_finite_count));
                m.insert("anomalies".into(), Value::Array(anomalies));
                m.insert("points".into(), Value::Array(points));
                Value::Object(m)
            })
            .collect();

        json!({
            "ref_nll": json_num(self.ref_nll),
            "n_params": self.slices.len(),
            "n_anomalous": self.anomalous_params().len(),
            "slices": slices,
        })
    }
}

fn json_num(x: f64) -> Value {
    serde_json::Number::from_f64(x)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

/// Choose the scan range `[lo, hi]` for parameter `k` around `x0`. Returns `None` if bounds are degenerate (`lo >= hi`).
fn scan_range(
    model: &Model,
    k: usize,
    x0: f64,
    config: &FastScanConfig,
) -> Option<(f64, f64)> {
    let name = &model.names[k];
    if let Some(&(_, lo, hi)) = config.ranges.iter().rev().find(|(n, _, _)| n == name) {
        return Some((lo, hi));
    }

    let (b_lo, b_hi) = model.bounds[k];
    let (mut lo, mut hi) = if let Some((d_lo, d_hi)) = config.default_range {
        (d_lo, d_hi)
    } else if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
        (
            x0 - config.n_sigma * c.sigma_down,
            x0 + config.n_sigma * c.sigma_up,
        )
    } else if model.poisson.contains(&k) {
        let sigma = x0.max(model.gobs[k]).max(1.0).sqrt();
        let lo = (x0 - config.n_sigma * sigma).max(1e-4);
        let hi = x0 + config.n_sigma * sigma;
        (lo, hi)
    } else if b_lo.is_finite() && b_hi.is_finite() {
        (b_lo, b_hi)
    } else {
        let scale = x0.abs().max(1.0);
        (x0 - config.n_sigma * scale, x0 + config.n_sigma * scale)
    };

    if config.clamp_to_bounds {
        if b_lo.is_finite() {
            lo = lo.max(b_lo);
        }
        if b_hi.is_finite() {
            hi = hi.min(b_hi);
        }
    }

    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return None;
    }
    Some((lo, hi))
}

/// Evaluate `(nll, grad_k)` at `theta` for parameter `k`.
fn eval_1d(model: &Model, base: &[f64], k: usize, theta: f64) -> (f64, f64) {
    let mut p = base.to_vec();
    p[k] = theta;
    let (nll, grad) = model.nll_and_grad(&p);
    (nll, grad[k])
}

/// Local second derivative `d2NLL/dtheta^2` at `theta` using finite difference of the analytic gradient.
#[allow(clippy::too_many_arguments)]
fn local_d2nll(
    model: &Model,
    base: &[f64],
    k: usize,
    theta: f64,
    g_center: f64,
    lo: f64,
    hi: f64,
    eps: f64,
) -> f64 {
    if !g_center.is_finite() {
        return f64::NAN;
    }
    let can_lo = theta - eps >= lo;
    let can_hi = theta + eps <= hi;
    if can_lo && can_hi {
        let (nl, gl) = eval_1d(model, base, k, theta - eps);
        let (nh, gh) = eval_1d(model, base, k, theta + eps);
        if nl.is_finite() && gl.is_finite() && nh.is_finite() && gh.is_finite() {
            return (gh - gl) / (2.0 * eps);
        }
        if nh.is_finite() && gh.is_finite() {
            return (gh - g_center) / eps;
        }
        if nl.is_finite() && gl.is_finite() {
            return (g_center - gl) / eps;
        }
        return f64::NAN;
    }
    if can_hi {
        let (nh, gh) = eval_1d(model, base, k, theta + eps);
        if nh.is_finite() && gh.is_finite() {
            return (gh - g_center) / eps;
        }
    }
    if can_lo {
        let (nl, gl) = eval_1d(model, base, k, theta - eps);
        if nl.is_finite() && gl.is_finite() {
            return (g_center - gl) / eps;
        }
    }
    f64::NAN
}

fn scan_parameter(
    model: &Model,
    reference: &[f64],
    ref_nll: f64,
    k: usize,
    range: (f64, f64),
    config: &FastScanConfig,
) -> ParamSlice {
    let (lo, hi) = range;
    let span = hi - lo;
    let n = config.points;
    let step = span / (n - 1) as f64;
    let eps = (span * 1e-5).clamp(1e-7, (0.05 * step).min(1e-4));

    let mut points = Vec::with_capacity(n);
    let mut non_finite_count = 0usize;
    let mut first_cliff: Option<f64> = None;

    for i in 0..n {
        let theta = if i == n - 1 { hi } else { lo + step * i as f64 };
        let (nll, grad) = eval_1d(model, reference, k, theta);
        let finite = nll.is_finite() && grad.is_finite();
        if !finite {
            non_finite_count += 1;
            if first_cliff.is_none() {
                first_cliff = Some(theta);
            }
        }
        let delta_nll = if finite && ref_nll.is_finite() {
            nll - ref_nll
        } else {
            f64::NAN
        };
        let d2nll = if finite {
            local_d2nll(model, reference, k, theta, grad, lo, hi, eps)
        } else {
            f64::NAN
        };
        points.push(ScanPoint {
            theta,
            nll,
            delta_nll,
            grad,
            d2nll,
        });
    }

    let x0 = reference[k];
    let (_, g_ref) = eval_1d(model, reference, k, x0);
    let d2nll_at_ref = local_d2nll(
        model,
        reference,
        k,
        x0,
        g_ref,
        lo.min(x0),
        hi.max(x0),
        eps,
    );

    let mut min_delta_nll = f64::INFINITY;
    let mut max_delta_nll = f64::NEG_INFINITY;
    let mut min_d2nll = f64::INFINITY;
    let mut max_d2nll = f64::NEG_INFINITY;
    let mut min_d2_theta = None;
    let mut max_abs_d2 = 0.0f64;
    let mut max_abs_grad = 0.0f64;
    let mut finite_d2_count = 0usize;

    for pt in &points {
        if pt.delta_nll.is_finite() {
            min_delta_nll = min_delta_nll.min(pt.delta_nll);
            max_delta_nll = max_delta_nll.max(pt.delta_nll);
        }
        if pt.grad.is_finite() {
            max_abs_grad = max_abs_grad.max(pt.grad.abs());
        }
        if pt.d2nll.is_finite() {
            finite_d2_count += 1;
            max_abs_d2 = max_abs_d2.max(pt.d2nll.abs());
            if pt.d2nll < min_d2nll {
                min_d2nll = pt.d2nll;
                min_d2_theta = Some(pt.theta);
            }
            max_d2nll = max_d2nll.max(pt.d2nll);
        }
    }
    if !min_delta_nll.is_finite() {
        min_delta_nll = f64::NAN;
        max_delta_nll = f64::NAN;
    }
    if finite_d2_count == 0 {
        min_d2nll = f64::NAN;
        max_d2nll = f64::NAN;
    }

    let mut anomalies = Vec::new();

    // 1. Domain cliffs (NaN / Inf evaluations).
    if non_finite_count > 0 {
        anomalies.push(Anomaly {
            kind: AnomalyKind::DomainCliff,
            theta: first_cliff,
            severity: non_finite_count as f64,
            message: format!(
                "{} of {} points non-finite (first at theta = {})",
                non_finite_count,
                n,
                g(first_cliff.unwrap_or(f64::NAN), 4)
            ),
        });
    }

    // 2. Flat direction: curvature (and gradient) near zero everywhere finite.
    if finite_d2_count > 0
        && max_abs_d2 < config.flat_curvature_eps
        && max_abs_grad < config.flat_curvature_eps.sqrt().max(1e-6)
    {
        anomalies.push(Anomaly {
            kind: AnomalyKind::FlatDirection,
            theta: Some(x0),
            severity: max_abs_d2,
            message: format!(
                "flat direction: max |d2NLL/dtheta2| = {} (< {})",
                g(max_abs_d2, 3),
                g(config.flat_curvature_eps, 3)
            ),
        });
    }

    // 3. Negative curvature / non-convexity.
    if min_d2nll.is_finite() && min_d2nll < -config.neg_curvature_eps {
        anomalies.push(Anomaly {
            kind: AnomalyKind::NegativeCurvature,
            theta: min_d2_theta,
            severity: -min_d2nll,
            message: format!(
                "non-convex: min d2NLL/dtheta2 = {} at theta = {}",
                g(min_d2nll, 4),
                g(min_d2_theta.unwrap_or(f64::NAN), 4)
            ),
        });
    }

    // 4. Kinks / gradient or curvature discontinuities (verified via bisection).
    detect_kinks(model, reference, k, &points, lo, hi, config, &mut anomalies);

    // 5. Asymmetry around the reference value (linear-detrended to measure true skewness).
    let (asymmetry, asym_delta) = compute_asymmetry(model, reference, ref_nll, g_ref, k, x0, lo, hi);
    if asymmetry > config.asymmetry_threshold {
        anomalies.push(Anomaly {
            kind: AnomalyKind::Asymmetry,
            theta: asym_delta.map(|d| x0 + d),
            severity: asymmetry,
            message: format!(
                "asymmetric DeltaNLL around ref {}: peak asymmetry {:.1}% (at +/-{})",
                g(x0, 4),
                100.0 * asymmetry,
                g(asym_delta.unwrap_or(0.0), 3)
            ),
        });
    }

    ParamSlice {
        name: model.names[k].clone(),
        index: k,
        reference: x0,
        range,
        points,
        min_delta_nll,
        max_delta_nll,
        min_d2nll,
        max_d2nll,
        d2nll_at_ref,
        asymmetry,
        non_finite_count,
        anomalies,
    }
}

/// Detect $C^0$ gradient discontinuities and sharp $C^1$ curvature jumps, confirming candidates by bisection.
#[allow(clippy::too_many_arguments)]
fn detect_kinks(
    model: &Model,
    reference: &[f64],
    k: usize,
    points: &[ScanPoint],
    lo: f64,
    hi: f64,
    config: &FastScanConfig,
    anomalies: &mut Vec<Anomaly>,
) {
    let mut found: Vec<(f64, f64, String)> = Vec::new();
    let grid_step = if points.len() >= 2 {
        (points[1].theta - points[0].theta).abs()
    } else {
        1.0
    };

    for w in points.windows(2) {
        let (p0, p1) = (w[0], w[1]);
        if !(p0.nll.is_finite()
            && p1.nll.is_finite()
            && p0.grad.is_finite()
            && p1.grad.is_finite()
            && p0.d2nll.is_finite()
            && p1.d2nll.is_finite())
        {
            continue;
        }
        let h = p1.theta - p0.theta;
        if h <= 0.0 {
            continue;
        }
        let secant = (p1.grad - p0.grad) / h;
        let c_avg = 0.5 * (p0.d2nll + p1.d2nll);
        let c_scale = p0.d2nll.abs().max(p1.d2nll.abs()).max(1.0);
        let grad_scale = p0.grad.abs().max(p1.grad.abs()).max(1.0);
        let trap_err = ((p1.nll - p0.nll) - 0.5 * h * (p0.grad + p1.grad)).abs();

        let cand_c0 = ((secant - c_avg).abs() > 0.35 * c_scale
            && (p1.grad - p0.grad).abs() > config.kink_grad_jump_abs)
            || trap_err > 0.1 * h * grad_scale;
        let cand_c1 = (p1.d2nll - p0.d2nll).abs() > 0.25 * c_scale
            && (p1.d2nll - p0.d2nll).abs() > 0.05;

        if !cand_c0 && !cand_c1 {
            continue;
        }

        // Bisect to localize the steepest gradient or curvature jump inside [p0.theta, p1.theta].
        if let Some(hit) = bisect_c0_kink(model, reference, k, p0, p1, lo, hi, config) {
            push_dedup(&mut found, hit, 1.5 * grid_step);
        } else if cand_c1 {
            if let Some(hit) = bisect_c1_kink(model, reference, k, p0, p1, lo, hi) {
                push_dedup(&mut found, hit, 1.5 * grid_step);
            }
        }
    }

    for (theta, severity, message) in found {
        anomalies.push(Anomaly {
            kind: AnomalyKind::Kink,
            theta: Some(theta),
            severity,
            message,
        });
    }
}

fn push_dedup(list: &mut Vec<(f64, f64, String)>, item: (f64, f64, String), min_sep: f64) {
    if let Some(existing) = list
        .iter_mut()
        .find(|(t, _, _)| (*t - item.0).abs() <= min_sep)
    {
        if item.1 > existing.1 {
            *existing = item;
        }
    } else {
        list.push(item);
    }
}

#[allow(clippy::too_many_arguments)]
fn bisect_c0_kink(
    model: &Model,
    reference: &[f64],
    k: usize,
    p0: ScanPoint,
    p1: ScanPoint,
    lo: f64,
    hi: f64,
    config: &FastScanConfig,
) -> Option<(f64, f64, String)> {
    let (mut a, mut ga) = (p0.theta, p0.grad);
    let (mut b, mut gb) = (p1.theta, p1.grad);
    for _ in 0..14 {
        let mid = 0.5 * (a + b);
        let (nm, gm) = eval_1d(model, reference, k, mid);
        if !(nm.is_finite() && gm.is_finite()) {
            return None;
        }
        if (gm - ga).abs() >= (gb - gm).abs() {
            b = mid;
            gb = gm;
        } else {
            a = mid;
            ga = gm;
        }
    }
    let w = b - a;
    if w <= 0.0 {
        return None;
    }
    let probe = (0.5 * w).max(1e-8);
    let ca = if a - probe >= lo {
        let (nl, gl) = eval_1d(model, reference, k, a - probe);
        if nl.is_finite() && gl.is_finite() {
            (ga - gl) / probe
        } else {
            p0.d2nll
        }
    } else {
        p0.d2nll
    };
    let cb = if b + probe <= hi {
        let (nr, gr) = eval_1d(model, reference, k, b + probe);
        if nr.is_finite() && gr.is_finite() {
            (gr - gb) / probe
        } else {
            p1.d2nll
        }
    } else {
        p1.d2nll
    };

    let dg = (gb - ga).abs();
    let secant = (gb - ga) / w;
    let slope_bound = ca.abs().max(cb.abs()).max(1.0);
    let grad_scale = ga.abs().max(gb.abs()).max(1.0);
    let c_lo = ca.min(cb);
    let c_hi = ca.max(cb);

    // Confirm a C0 gradient discontinuity in either of two regimes:
    // 1. Classic step jump: |Delta g| >> max(|ca|, |cb|) * w (secant curvature spikes above both neighbors).
    // 2. One-sided floor/cliff kink (e.g. Template 1e-9 crop on n_obs > 0): the bracket secant lies far outside
    //    [min(ca, cb), max(ca, cb)] (impossible for a smooth C1 function by the Mean Value Theorem).
    let step_kink = dg > 10.0 * slope_bound * w;
    let reversed_kink = (secant < c_lo - 5.0 * c_lo.abs().max(1.0)
        && (ca >= 0.0 && cb >= 0.0 || secant < c_lo - 0.5 * slope_bound))
        || (secant > c_hi + 5.0 * c_hi.abs().max(1.0)
            && (ca <= 0.0 && cb <= 0.0 || secant > c_hi + 0.5 * slope_bound));

    if (step_kink || reversed_kink)
        && dg > config.kink_grad_jump_abs
        && dg / grad_scale > config.kink_grad_jump_rel
    {
        let theta = 0.5 * (a + b);
        return Some((
            theta,
            dg,
            format!(
                "gradient discontinuity (C0 kink) at theta = {}: Delta(dNLL/dtheta) = {}",
                g(theta, 4),
                g(dg, 3)
            ),
        ));
    }
    None
}

fn bisect_c1_kink(
    model: &Model,
    reference: &[f64],
    k: usize,
    p0: ScanPoint,
    p1: ScanPoint,
    lo: f64,
    hi: f64,
) -> Option<(f64, f64, String)> {
    let h0 = p1.theta - p0.theta;
    let eps = (h0 * 1e-4).clamp(1e-7, 1e-5);
    let (mut a, mut ca) = (p0.theta, p0.d2nll);
    let (mut b, mut cb) = (p1.theta, p1.d2nll);
    for _ in 0..12 {
        let mid = 0.5 * (a + b);
        let (nm, gm) = eval_1d(model, reference, k, mid);
        if !(nm.is_finite() && gm.is_finite()) {
            return None;
        }
        let cm = local_d2nll(model, reference, k, mid, gm, lo, hi, eps);
        if !cm.is_finite() {
            return None;
        }
        if (cm - ca).abs() >= (cb - cm).abs() {
            b = mid;
            cb = cm;
        } else {
            a = mid;
            ca = cm;
        }
    }
    let w = b - a;
    if w <= 0.0 || a - 2.0 * w < lo || b + 2.0 * w > hi {
        return None;
    }
    let sample_c = |t: f64| -> Option<f64> {
        let (nt, gt) = eval_1d(model, reference, k, t);
        if !(nt.is_finite() && gt.is_finite()) {
            return None;
        }
        let c = local_d2nll(model, reference, k, t, gt, lo, hi, eps.min(0.25 * w));
        c.is_finite().then_some(c)
    };
    let cl1 = sample_c(a - w)?;
    let cl2 = sample_c(a - 2.0 * w)?;
    let cr1 = sample_c(b + w)?;
    let cr2 = sample_c(b + 2.0 * w)?;

    let jump = (cr1 - cl1).abs();
    let side_var = (cl1 - cl2).abs().max((cr1 - cr2).abs());
    let scale = cl1.abs().max(cr1.abs()).max(1.0);
    if jump > 0.35 * scale && jump > 0.1 && jump > 10.0 * side_var.max(1e-4) {
        let theta = 0.5 * (a + b);
        return Some((
            theta,
            jump,
            format!(
                "curvature jump (C1 kink) at theta = {}: d2NLL/dtheta2 {} -> {}",
                g(theta, 4),
                g(cl1, 3),
                g(cr1, 3)
            ),
        ));
    }
    None
}

/// Symmetric relative asymmetry of linear-detrended $\Delta\mathrm{NLL}$ around `x0` within `[lo, hi]`.
///
/// Subtracts the local tangent `g_ref * d` so an exact quadratic curve evaluated at a non-stationary
/// reference (such as the pre-fit point) has zero asymmetry, measuring genuine odd-order skewness.
#[allow(clippy::too_many_arguments)]
fn compute_asymmetry(
    model: &Model,
    reference: &[f64],
    ref_nll: f64,
    g_ref: f64,
    k: usize,
    x0: f64,
    lo: f64,
    hi: f64,
) -> (f64, Option<f64>) {
    if !ref_nll.is_finite() || !g_ref.is_finite() || x0 <= lo || x0 >= hi {
        return (0.0, None);
    }
    let max_half = (x0 - lo).min(hi - x0);
    if max_half <= 0.0 {
        return (0.0, None);
    }
    let mut worst = 0.0f64;
    let mut worst_delta = None;
    for frac in [0.25, 0.5, 0.75, 1.0] {
        let d = max_half * frac;
        let (np, _) = eval_1d(model, reference, k, x0 + d);
        let (nm, _) = eval_1d(model, reference, k, x0 - d);
        if !(np.is_finite() && nm.is_finite()) {
            continue;
        }
        let dp = (np - ref_nll) - g_ref * d;
        let dm = (nm - ref_nll) + g_ref * d;
        let mag = dp.abs().max(dm.abs());
        if mag < 1e-3 {
            continue;
        }
        let denom = (dp.abs() + dm.abs()).max(1e-12);
        let asym = (dp - dm).abs() / denom;
        if asym > worst {
            worst = asym;
            worst_delta = Some(d);
        }
    }
    (worst, worst_delta)
}
