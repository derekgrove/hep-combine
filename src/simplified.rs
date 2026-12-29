//! Simplified Likelihoods (`SLv1` / `SLv2` `overall_total_M3`) and composite likelihood blocks (`G3.03`).
//!
//! Implements:
//! - [`SimplifiedLikelihood`]: CMS HEPData / `Spey` JSON-compatible representation of per-bin
//!   observed data, expected background (`overall_total_M1`), background covariance
//!   (`overall_total_covar` — `SLv1`), optional central third moments (`overall_total_M3` — `SLv2`),
//!   and nominal signal yields.
//! - [`extract_simplified_likelihood`]: extracts exact background expectations, covariance, and
//!   central third moments $m_{3,i} = \mathbb{E}\[(b_i - \mathbb{E}\[b_i\])^3\]$ from any fitted
//!   [`Model`] via deterministic `rayon` toy resampling (with exact Pébay parallel central-moment
//!   accumulation and linear-propagation fallback when `n_toys == 0`).
//! - [`Slv1Likelihood`] (`CMS-NOTE-2017-001`): Gaussian-background simplified likelihood
//!   $\mu_i(r, \theta) = r s_i + b_i + \theta_i$ with multivariate Gaussian prior
//!   $\frac{1}{2}\theta^\top C^{-1}\theta$, exact analytic gradient, fit, asymptotic CLs limits,
//!   and profile-likelihood significance.
//! - [`Slv2Likelihood`] (`arXiv:1809.05548`, Buckley–Citron–Fichet–Kraml–Waltenberger–Wardle):
//!   cubic-moment skewed simplified likelihood $\mu_i(r, \theta) = r s_i + A_i + B_i \theta_i + C_i \theta_i^2$
//!   solving the exact Eqs. (2.6)–(2.9) / (6)–(12) matching `(mean, covariance, third_moments)`,
//!   with exact analytic gradient, fit, asymptotic CLs limits, and significance.
//! - [`CompositeSlLikelihood`]: joint likelihood $\mathcal{L}^{\text{expt}} \times \mathcal{L}^{\text{simpl}}$
//!   combining a full [`Model`] with one or more correlated multivariate-Gaussian, `SLv1`, or `SLv2`
//!   external constraint blocks sharing named POIs (e.g. SMEFT Wilson coefficients), optimized with
//!   joint L-BFGS-B + Newton refinement and exact analytic gradients.

use std::borrow::Cow;
use std::time::Instant;

use nalgebra::{DMatrix, DVector, Dyn, SymmetricEigen};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::diagnostics::{full_covariance, jacobian, prior_covariance};
use crate::fit::{hessian_fg, FitResult, HessianMethod, Rng};
use crate::lbfgs;
use crate::matrix::columns;
use crate::model::{Constraint, Model};
use crate::physics_model::spec_file::first_of;
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::{norm_cdf, norm_isf, norm_ppf, norm_sf, Limits, Significance, QUANTILES};

// ============================================================================
// SimplifiedLikelihood data container & CMS HEPData / Spey JSON codec
// ============================================================================

/// Simplified Likelihood payload (`SLv1` covariance and optional `SLv2` central third moments).
#[derive(Debug, Clone, PartialEq)]
pub struct SimplifiedLikelihood {
    /// Bin names (in `Model::bins` order).
    pub bin_names: Vec<String>,
    /// Observed event counts per bin $n_i$.
    pub observed: Vec<f64>,
    /// Expected background yields per bin $b_i$ (`overall_total_M1`).
    pub background: Vec<f64>,
    /// Background covariance matrix $C_{ij}$ (`overall_total_covar`, $P \times P$ — `SLv1`).
    pub covariance: DMatrix<f64>,
    /// Optional per-bin central third moments $m_{3,i} = \mathbb{E}\[(b_i - \mathbb{E}\[b_i\])^3\]$
    /// (`overall_total_M3` — `SLv2`).
    pub third_moments: Option<Vec<f64>>,
    /// Nominal signal yields per bin $s_i$.
    pub signal_nominal: Vec<f64>,
}

impl SimplifiedLikelihood {
    /// Number of bins $P$.
    pub fn n_bins(&self) -> usize {
        self.observed.len()
    }

    /// Validate consistent dimensions, symmetry, finiteness, and non-negativity of observations.
    pub fn validate(&self) -> Result<(), String> {
        let p = self.observed.len();
        if p == 0 {
            return Err("SimplifiedLikelihood: must have at least 1 bin".into());
        }
        let check_len = |field: &str, len: usize| {
            if len == p {
                return Ok(());
            }
            Err(format!(
                "SimplifiedLikelihood: {field} len {len} != observed len {p}"
            ))
        };
        check_len("bin_names", self.bin_names.len())?;
        check_len("background", self.background.len())?;
        check_len("signal_nominal", self.signal_nominal.len())?;
        if self.covariance.shape() != (p, p) {
            return Err(format!(
                "SimplifiedLikelihood: covariance shape {:?} != ({p}, {p})",
                self.covariance.shape()
            ));
        }
        if let Some(m3) = &self.third_moments {
            check_len("third_moments", m3.len())?;
            if m3.iter().any(|v| !v.is_finite()) {
                return Err("SimplifiedLikelihood: third_moments contains non-finite value".into());
            }
        }
        if self.observed.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(
                "SimplifiedLikelihood: observed counts must be finite and non-negative".into(),
            );
        }
        if self.background.iter().any(|v| !v.is_finite())
            || self.signal_nominal.iter().any(|v| !v.is_finite())
            || self.covariance.iter().any(|v| !v.is_finite())
        {
            return Err(
                "SimplifiedLikelihood: non-finite value in background/signal/covariance".into(),
            );
        }
        Ok(())
    }

    /// Clone with a replaced nominal signal vector (e.g. for scanning a new BSM signal hypothesis).
    pub fn with_signal(&self, signal: Vec<f64>) -> Result<Self, String> {
        if signal.len() != self.observed.len() {
            return Err(format!(
                "with_signal: signal len {} != n_bins {}",
                signal.len(),
                self.observed.len()
            ));
        }
        let mut out = self.clone();
        out.signal_nominal = signal;
        Ok(out)
    }

    /// Construct an [`Slv1Likelihood`] from this payload.
    pub fn to_slv1(&self) -> Result<Slv1Likelihood, String> {
        Slv1Likelihood::new(self)
    }

    /// Construct a strict [`Slv2Likelihood`] from this payload (requires `third_moments` or treats
    /// `None` as zeros). Returns `Err` if moments or correlations lie outside the representable SLv2
    /// domain or if the covariance is not positive semi-definite (`EXT-36`).
    pub fn to_slv2(&self) -> Result<Slv2Likelihood, String> {
        Slv2Likelihood::new(self)
    }

    /// Construct an [`Slv2Likelihood`] with opt-in clamping of unrepresentable skewness/correlations,
    /// returning both the likelihood and explicit warnings describing every clamped entry (`EXT-36`).
    pub fn to_slv2_clamped(&self) -> Result<(Slv2Likelihood, Vec<String>), String> {
        Slv2Likelihood::new_clamped(self)
    }

    /// Serialize to a JSON [`Value`] matching CMS HEPData / `Spey` conventions.
    pub fn to_json_value(&self) -> Value {
        let rows = self.covariance.row_iter();
        let cov_rows: Vec<Vec<f64>> = rows.map(|row| row.iter().copied().collect()).collect();
        let version = if self.third_moments.is_some() {
            "SLv2"
        } else {
            "SLv1"
        };
        let mut out = Map::new();
        out.insert("format".into(), json!("cms-simplified-likelihood"));
        out.insert("version".into(), json!(version));
        out.insert("bin_names".into(), json!(self.bin_names));
        out.insert("observed".into(), json!(self.observed));
        out.insert("background".into(), json!(self.background));
        out.insert("covariance".into(), json!(cov_rows));
        if let Some(m3) = &self.third_moments {
            out.insert("third_moments".into(), json!(m3));
        }
        out.insert("signal_nominal".into(), json!(self.signal_nominal));
        Value::Object(out)
    }

    /// Serialize to a pretty-printed CMS HEPData / `Spey` JSON string.
    pub fn to_json(&self) -> Result<String, String> {
        self.validate()?;
        serde_json::to_string_pretty(&self.to_json_value())
            .map_err(|e| format!("SimplifiedLikelihood::to_json: {e}"))
    }

    /// Parse from a JSON [`Value`] (accepts canonical keys and CMS HEPData / `Spey` aliases such as
    /// `data`, `backgrounds`, `overall_total_M1`, `overall_total_covar`, `overall_total_M3`,
    /// `third_moment`, `signal`).
    pub fn from_json_value(v: &Value) -> Result<Self, String> {
        let missing = |what: &str| format!("SimplifiedLikelihood::from_json: missing {what}");
        let obj = v
            .as_object()
            .ok_or("SimplifiedLikelihood::from_json: expected top-level JSON object")?;
        let observed =
            first_of(obj, &["observed", "data"]).ok_or_else(|| missing("'observed' / 'data'"))?;
        let observed = json_f64_vec(observed, "observed")?;
        let p = observed.len();

        let background = first_of(obj, &["background", "backgrounds", "overall_total_M1"])
            .ok_or_else(|| missing("'background' / 'backgrounds'"))?;
        let background = json_f64_vec(background, "background")?;

        let covariance = first_of(obj, &["covariance", "overall_total_covar", "cov"])
            .ok_or_else(|| missing("'covariance' / 'overall_total_covar'"))?;
        let covariance = json_f64_matrix(covariance, p, "covariance")?;

        let m3_keys = ["third_moments", "overall_total_M3", "third_moment"];
        let third_moments = first_of(obj, &m3_keys)
            .filter(|m3| !m3.is_null())
            .map(|m3| json_f64_vec(m3, "third_moments"))
            .transpose()?;

        let signal_nominal = match first_of(obj, &["signal_nominal", "signal", "signal_yields"]) {
            Some(signal) => json_f64_vec(signal, "signal_nominal")?,
            None => vec![0.0; p],
        };

        let bin_name = |i: usize, name: Option<&Value>| {
            let name = name.and_then(Value::as_str).map(str::to_string);
            name.unwrap_or_else(|| format!("bin_{i}"))
        };
        let bin_names = match obj.get("bin_names").and_then(Value::as_array) {
            Some(names) => (0..names.len())
                .map(|i| bin_name(i, names.get(i)))
                .collect(),
            None => (0..p).map(|i| bin_name(i, None)).collect(),
        };

        let sl = SimplifiedLikelihood {
            bin_names,
            observed,
            background,
            covariance,
            third_moments,
            signal_nominal,
        };
        sl.validate()?;
        Ok(sl)
    }

    /// Parse from a CMS HEPData / `Spey` JSON string.
    pub fn from_json(json_str: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(json_str)
            .map_err(|e| format!("SimplifiedLikelihood::from_json: invalid JSON: {e}"))?;
        Self::from_json_value(&v)
    }
}

fn json_f64_vec(val: &Value, ctx: &str) -> Result<Vec<f64>, String> {
    let items = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array"))?;
    let items = items.iter().enumerate();
    items
        .map(|(i, item)| {
            item.as_f64()
                .ok_or_else(|| format!("{ctx}[{i}]: expected finite number"))
        })
        .collect()
}

fn json_f64_matrix(val: &Value, p: usize, ctx: &str) -> Result<DMatrix<f64>, String> {
    let rows = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected 2D JSON array"))?;
    if rows.len() != p {
        return Err(format!("{ctx}: row count {} != {p}", rows.len()));
    }
    let mut mat = DMatrix::zeros(p, p);
    for (r, row_v) in rows.iter().enumerate() {
        let cols = row_v
            .as_array()
            .ok_or_else(|| format!("{ctx}[{r}]: expected array"))?;
        if cols.len() != p {
            return Err(format!("{ctx}[{r}]: col count {} != {p}", cols.len()));
        }
        for (c, item) in cols.iter().enumerate() {
            mat[(r, c)] = item
                .as_f64()
                .ok_or_else(|| format!("{ctx}[{r}][{c}]: expected number"))?;
        }
    }
    Ok(mat)
}

// ============================================================================
// Moment extraction from a fitted Model (deterministic rayon Pébay accumulator)
// ============================================================================

/// Exact parallel central-moment accumulator (Pébay 2008 / Terriberry 2007) for mean vector,
/// full covariance sum-of-outer-products $S_2$, and per-bin cubic central sum $S_3$.
struct MomentBatch {
    n: usize,
    mean: Vec<f64>,
    s2: DMatrix<f64>,
    s3: Vec<f64>,
    truncated_toys: usize,
    rejected_draws: usize,
    capped_clamps: usize,
}

impl MomentBatch {
    fn empty(p: usize) -> Self {
        Self {
            n: 0,
            mean: vec![0.0; p],
            s2: DMatrix::zeros(p, p),
            s3: vec![0.0; p],
            truncated_toys: 0,
            rejected_draws: 0,
            capped_clamps: 0,
        }
    }

    fn push(&mut self, x: &[f64]) {
        let p = self.mean.len();
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;
        let inv_n = 1.0 / n;
        let mut delta = vec![0.0; p];
        let mut delta_n = vec![0.0; p];
        for i in 0..p {
            let d = x[i] - self.mean[i];
            let dn = d * inv_n;
            delta[i] = d;
            delta_n[i] = dn;
            self.mean[i] += dn;
        }
        // Pébay online update for S3 uses the PREVIOUS S2[(i,i)] before updating S2
        for i in 0..p {
            let d = delta[i];
            let dn = delta_n[i];
            let term1 = d * dn * n1;
            self.s3[i] += term1 * dn * (n - 2.0) - 3.0 * dn * self.s2[(i, i)];
        }
        for (i, &di) in delta.iter().enumerate() {
            for (j, &dj) in delta.iter().enumerate() {
                self.s2[(i, j)] += di * dj * n1 * inv_n;
            }
        }
    }

    fn merge(&mut self, other: &MomentBatch) {
        let p = self.mean.len();
        let na = self.n as f64;
        let nb = other.n as f64;
        let n = na + nb;
        let delta: Vec<f64> = (0..p).map(|i| other.mean[i] - self.mean[i]).collect();

        for (i, &d) in delta.iter().enumerate() {
            self.s3[i] += other.s3[i]
                + d * d * d * (na * nb * (na - nb)) / (n * n)
                + 3.0 * d * (na * other.s2[(i, i)] - nb * self.s2[(i, i)]) / n;
        }
        let scale = (na * nb) / n;
        for (i, &di) in delta.iter().enumerate() {
            for (j, &dj) in delta.iter().enumerate() {
                self.s2[(i, j)] += other.s2[(i, j)] + di * dj * scale;
            }
        }
        for (m, &d) in self.mean.iter_mut().zip(&delta) {
            *m += d * (nb / n);
        }
        self.n += other.n;
        self.truncated_toys += other.truncated_toys;
        self.rejected_draws += other.rejected_draws;
        self.capped_clamps += other.capped_clamps;
    }

    /// Repeat `draw`, which says whether its values are within their bounds, until they are (`PHYS-21`). False
    /// after [`MAX_REJECT_ATTEMPTS`]: the last values are to be clamped.
    fn draw_until_accepted(&mut self, mut draw: impl FnMut() -> bool) -> bool {
        for attempt in 0..MAX_REJECT_ATTEMPTS {
            if draw() {
                self.rejected_draws += attempt;
                return true;
            }
        }
        self.rejected_draws += MAX_REJECT_ATTEMPTS;
        self.capped_clamps += 1;
        false
    }

    /// One value of `draw` within `[lo, hi]`.
    fn draw_within(&mut self, (lo, hi): (f64, f64), mut draw: impl FnMut() -> f64) -> f64 {
        if lo >= hi {
            return lo;
        }
        let mut value = lo;
        self.draw_until_accepted(|| {
            value = draw();
            value >= lo && value <= hi
        });
        value.clamp(lo, hi)
    }
}

/// Maximum rejection-sampling attempts before falling back to clamping (`PHYS-21`).
const MAX_REJECT_ATTEMPTS: usize = 256;

/// Extract a CMS Simplified Likelihood (`SLv1` + `SLv2` `overall_total_M3`) from a [`Model`]'s
/// **pre-fit** background priors (NEVER fitting the same observed data — `EXT-22`).
///
/// - Central parameters are `model.initial` with the primary POI fixed at `0.0` (and Gaussian
///   constraints centered at `model.gobs`); nominal signal is evaluated at `r = 1.0`.
/// - When `n_toys > 0`, draws `n_toys` deterministic independent pre-fit prior samples (Gaussian /
///   bifurcated-Gaussian constraints, Gamma(`gobs + 1`) for `gmN`/Poisson constraints, uniform
///   `lnU`, and unit-normal pre-fit Barlow–Beeston-lite shifts) using `rayon` parallel chunks merged
///   via Pébay's exact central-moment formulas.
/// - When `n_toys == 0`, computes analytical first-order covariance
///   $J_b C_{\text{prior}} J_b^\top + \text{diag}(\sigma_{\text{MC}}^2)$ with `third_moments = None`.
pub fn extract_simplified_likelihood_prefit(
    model: &Model,
    n_toys: usize,
    seed: u64,
) -> Result<SimplifiedLikelihood, String> {
    let nb = model.bins.len();
    if nb == 0 {
        return Err("extract_simplified_likelihood_prefit: model has no bins".into());
    }
    let poi_idx = model.primary_poi();
    let mut params = model.initial.clone();
    params[poi_idx] = 0.0;
    for c in &model.constraints {
        if !model.constant.contains(&c.index) && !model.ignored_constraints.contains(&c.index) {
            params[c.index] = model.gobs[c.index];
        }
    }
    let mut cov = prior_covariance(model);
    for &p in &model.pois {
        if p < cov.nrows() {
            for j in 0..cov.ncols() {
                cov[(p, j)] = 0.0;
                cov[(j, p)] = 0.0;
            }
        }
    }
    let all_bins: Vec<usize> = (0..nb).collect();
    extract_simplified_internal(model, &params, &cov, &all_bins, true, n_toys, seed)
}

/// Extract a CMS Simplified Likelihood (`SLv1` + `SLv2` `overall_total_M3`) from a **control-region
/// background-only fit** (`fit`) evaluated on a [`Model`] whose signal-region channels are masked
/// (`model.channel_mask[b] == true`).
///
/// **Anti-double-counting guard (`EXT-22`):** Refuses loudly (`Err`) if NO channels are masked
/// (which would reuse observed data already fitted into `fit`!), and outputs simplified-likelihood
/// bins **exclusively** for the masked signal-region bins (never including unmasked control-region
/// bins). For unmasked / all-bin extraction without double-counting, call
/// [`extract_simplified_likelihood_prefit`].
pub fn extract_simplified_likelihood(
    model: &Model,
    fit: &FitResult,
    n_toys: usize,
    seed: u64,
) -> Result<SimplifiedLikelihood, String> {
    let nb = model.bins.len();
    if nb == 0 {
        return Err("extract_simplified_likelihood: model has no bins".into());
    }
    if fit.point.len() != model.names.len() {
        return Err(format!(
            "extract_simplified_likelihood: fit.point len {} != model params {}",
            fit.point.len(),
            model.names.len()
        ));
    }
    if !fit.converged || !fit.nll.is_finite() {
        return Err(format!(
            "extract_simplified_likelihood: control-region fit did not converge ({})",
            fit.message
        ));
    }

    let masked_bins: Vec<usize> = (0..nb).filter(|&b| model.channel_mask[b]).collect();
    if masked_bins.is_empty() {
        return Err(
            "extract_simplified_likelihood: refusing post-fit extraction when no signal-region channels are masked (would double-count observed data in the simplified likelihood); use extract_simplified_likelihood_prefit for pre-fit moments, or mask signal regions (--mask mask_<SR>=1) before fitting control regions only"
                .into(),
        );
    }
    if masked_bins.len() == nb {
        return Err(
            "extract_simplified_likelihood: all channels are masked (no unmasked control regions were fitted); use extract_simplified_likelihood_prefit for pre-fit moments"
                .into(),
        );
    }

    let cov = full_covariance(model, fit);
    extract_simplified_internal(model, &fit.point, &cov, &masked_bins, false, n_toys, seed)
}

/// The bins of a model that go into its simplified likelihood.
struct ExtractedBins<'a> {
    model: &'a Model,
    /// The place of every bin of the model in the simplified likelihood.
    position: Vec<Option<usize>>,
    len: usize,
}

impl<'a> ExtractedBins<'a> {
    fn new(model: &'a Model, bins: &[usize]) -> Self {
        let mut position = vec![None; model.bins.len()];
        for (i, &b) in bins.iter().enumerate() {
            position[b] = Some(i);
        }
        Self {
            model,
            position,
            len: bins.len(),
        }
    }

    /// Add `value` of every signal cell, or of every background cell, to its bin's sum.
    fn add_cells(&self, signal: bool, value: impl Fn(usize) -> f64, sums: &mut [f64]) {
        for (c, &b) in self.model.cell_bin.iter().enumerate() {
            if self.model.is_signal[c] == signal {
                if let Some(i) = self.position[b] {
                    sums[i] += value(c);
                }
            }
        }
    }

    /// The background's share of the MC-statistics (BB-lite) variance of every bin.
    fn background_mc_share(&self, coeffs: &[f64], mc_error: &[f64]) -> Vec<f64> {
        let model = self.model;
        let mut share = vec![0.0; self.len];
        let share_of_cell = |c: usize| {
            let b = model.cell_bin[c];
            if model.bb[b] && mc_error[b] > 0.0 {
                (model.rel_err[c] * coeffs[c] / mc_error[b]).powi(2)
            } else {
                0.0
            }
        };
        self.add_cells(false, share_of_cell, &mut share);
        share
    }
}

fn extract_simplified_internal(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    target_bins: &[usize],
    prefit: bool,
    n_toys: usize,
    seed: u64,
) -> Result<SimplifiedLikelihood, String> {
    let nb = target_bins.len();
    let bins = ExtractedBins::new(model, target_bins);

    // Nominal signal at r = 1 with central nuisances
    let mut point_r1 = params.to_vec();
    point_r1[model.primary_poi()] = 1.0;
    let yields_r1 = model.cell_yields(&point_r1);
    let mut signal_nominal = vec![0.0; nb];
    bins.add_cells(true, |c| yields_r1[c], &mut signal_nominal);

    // Centre and prior width of the BB-lite parameters. For both pre-fit bins and masked SR bins they are NOT
    // constrained by the target n_obs, which is never touched here.
    let bb_prior: Vec<(f64, f64)> = target_bins
        .iter()
        .map(|&b| match model.bb_frozen[b] {
            _ if !model.bb[b] => (0.0, 0.0),
            Some(frozen) => (frozen, 0.0),
            None => (model.bb_gobs[b], 1.0),
        })
        .collect();

    // Central background yields + pre-fit/masked BB-lite shift
    let yields = model.cell_yields(params);
    let coeffs = model.cell_coeffs(params);
    let mc_error = model.mc_error(&coeffs);
    let mc_share = bins.background_mc_share(&coeffs, &mc_error);
    let mut background = vec![0.0; nb];
    bins.add_cells(false, |c| yields[c], &mut background);
    for (out_i, &b) in target_bins.iter().enumerate() {
        background[out_i] += mc_share[out_i] * (mc_error[b] * bb_prior[out_i].0);
    }

    let simplified = |background, covariance: DMatrix<f64>, third_moments| SimplifiedLikelihood {
        bin_names: target_bins.iter().map(|&b| model.bins[b].clone()).collect(),
        observed: target_bins.iter().map(|&b| model.n_obs[b]).collect(),
        background,
        covariance: symmetrised(&covariance),
        third_moments,
        signal_nominal: signal_nominal.clone(),
    };

    // Linear propagation path when n_toys == 0
    if n_toys == 0 {
        let j = jacobian(model, params);
        let mut jb = DMatrix::zeros(nb, model.names.len());
        for c in (0..model.cells.len()).filter(|&c| !model.is_signal[c]) {
            if let Some(out_i) = bins.position[model.cell_bin[c]] {
                let mut row = jb.row_mut(out_i);
                row += j.row(c);
            }
        }
        let mut bkg_cov = &jb * cov * jb.transpose();
        for (out_i, &b) in target_bins.iter().enumerate() {
            bkg_cov[(out_i, out_i)] += (mc_share[out_i] * mc_error[b] * bb_prior[out_i].1).powi(2);
        }
        return Ok(simplified(background, bkg_cov, None));
    }

    // Warn when toy count is at or below bin count (`PHYS-16`): sample covariance is rank-deficient
    // and SLv2 third moments/correlations are noisy.
    if n_toys <= nb {
        eprintln!(
            "warning: extract_simplified_likelihood: n_toys ({n_toys}) <= n_bins ({nb}); \
             sample covariance is rank-deficient (rank <= {}) and SLv2 third moments will be noisy; \
             increase n_toys >> n_bins (e.g. >= {})",
            n_toys.saturating_sub(1),
            (nb * 20).max(500),
        );
    }

    let free: Vec<usize> = (0..cov.nrows())
        .filter(|&k| cov[(k, k)].is_finite() && cov[(k, k)] > 0.0)
        .collect();
    let (factor, is_lower) = covariance_factor(cov, &free)?;

    // Pre-fit non-Gaussian priors: Gamma(gobs + 1) for Poisson/gmN, Uniform(lo, hi) for flat lnU,
    // and bifurcated Gaussian for asymmetric `param` constraints. All others are rows of the multivariate Gaussian.
    let is_gamma = |k: &usize| prefit && model.poisson.contains(k);
    let is_flat = |k: &usize| prefit && model.is_flat(*k);
    let gamma_drawn: Vec<usize> = free.iter().copied().filter(is_gamma).collect();
    let flat_drawn: Vec<usize> = free.iter().copied().filter(is_flat).collect();
    let bifurcated: Vec<&Constraint> = model
        .constraints
        .iter()
        .filter(|c| prefit && c.is_asymmetric() && free.contains(&c.index))
        .collect();
    let gauss_rows: Vec<(usize, usize)> = free
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, k)| {
            !is_gamma(k)
                && !is_flat(k)
                && !bifurcated.iter().any(|constraint| constraint.index == *k)
        })
        .collect();

    let any_bb = target_bins.iter().any(|&b| model.bb[b]);

    // Deterministic parallel chunked toys (order-preserving merge via Pébay)
    const CHUNK: usize = 64;
    let n_chunks = n_toys.div_ceil(CHUNK);
    let batches: Vec<MomentBatch> = (0..n_chunks)
        .into_par_iter()
        .map(|chunk_idx| {
            let mut batch = MomentBatch::empty(nb);
            let start = chunk_idx * CHUNK;
            let end = (start + CHUNK).min(n_toys);
            let mut z = vec![0.0; free.len()];
            let mut bkg_toy = vec![0.0; nb];
            for toy in start..end {
                let stream = seed.wrapping_mul(1_000_003).wrapping_add(toy as u64 + 1);
                let mut rng = Rng::new(stream);
                let mut p = params.to_vec();
                let rejected_before = batch.rejected_draws;

                // 1. Correlated multivariate Gaussian nuisance draws (rejection-sampled to bounds, `PHYS-21`)
                if !gauss_rows.is_empty() {
                    let accepted = batch.draw_until_accepted(|| {
                        z.fill_with(|| rng.normal(0.0, 1.0));
                        let mut in_bounds = true;
                        for &(r, k) in &gauss_rows {
                            let n_terms = if is_lower { r + 1 } else { free.len() };
                            let shift: f64 = (0..n_terms).map(|c| factor[(r, c)] * z[c]).sum();
                            let (lo, hi) = model.bounds[k];
                            p[k] = if lo >= hi { lo } else { params[k] + shift };
                            in_bounds &= !(lo < hi && (p[k] < lo || p[k] > hi));
                        }
                        in_bounds
                    });
                    if !accepted {
                        for &(_, k) in &gauss_rows {
                            let (lo, hi) = model.bounds[k];
                            p[k] = p[k].clamp(lo, hi);
                        }
                    }
                }

                // 2. Gamma (gmN / Poisson) nuisance draws
                let mut gamma_rng = Rng::new(stream ^ 0x5851_F42D_4C95_7F2D);
                for &k in &gamma_drawn {
                    let draw = || gamma_rng.gamma(model.gobs[k] + 1.0);
                    p[k] = batch.draw_within(model.bounds[k], draw);
                }

                // 3. Uniform flat lnU draws (inherently inside [lo, hi])
                let mut flat_rng = Rng::new(stream ^ 0x2545_F491_4F6C_DD1D);
                for &k in &flat_drawn {
                    let (lo, hi) = model.bounds[k];
                    if lo.is_finite() && hi.is_finite() {
                        p[k] = lo + (hi - lo) * flat_rng.uniform();
                    }
                }

                // 4. Bifurcated Gaussian asymmetric param draws
                let mut bifurcated_rng = Rng::new(stream ^ 0x9E37_79B9_7F4A_7C15);
                for constraint in &bifurcated {
                    let (k, mean) = (constraint.index, model.gobs[constraint.index]);
                    let (down, up) = (constraint.sigma_down, constraint.sigma_up);
                    p[k] = batch.draw_within(model.bounds[k], || {
                        let size = bifurcated_rng.normal(0.0, 1.0).abs();
                        if bifurcated_rng.uniform() < down / (down + up) {
                            mean - down * size
                        } else {
                            mean + up * size
                        }
                    });
                }

                if batch.rejected_draws > rejected_before {
                    batch.truncated_toys += 1;
                }

                let yields = model.cell_yields(&p);
                bkg_toy.fill(0.0);
                bins.add_cells(false, |c| yields[c], &mut bkg_toy);

                if any_bb {
                    let coeffs = model.cell_coeffs(&p);
                    let mc_error = model.mc_error(&coeffs);
                    let mc_share = bins.background_mc_share(&coeffs, &mc_error);
                    for (out_i, &b) in target_bins.iter().enumerate() {
                        if model.bb[b] && mc_error[b] > 0.0 {
                            let (centre, width) = bb_prior[out_i];
                            let x = centre + rng.normal(0.0, 1.0) * width;
                            bkg_toy[out_i] += mc_share[out_i] * (mc_error[b] * x);
                        }
                    }
                }

                batch.push(&bkg_toy);
            }
            batch
        })
        .collect();

    let mut total = MomentBatch::empty(nb);
    for b in &batches {
        total.merge(b);
    }

    if total.truncated_toys > 0 {
        let frac = total.truncated_toys as f64 / total.n as f64;
        eprintln!(
            "warning: extract_simplified_likelihood: truncated nuisance prior required rejection \
             resampling in {}/{} toys ({:.2}%, {} rejected draws, {} hit cap of {} attempts)",
            total.truncated_toys,
            total.n,
            100.0 * frac,
            total.rejected_draws,
            total.capped_clamps,
            MAX_REJECT_ATTEMPTS,
        );
    }

    let inv_n = 1.0 / (total.n as f64);
    let m3: Vec<f64> = total.s3.iter().map(|&v| v * inv_n).collect();
    Ok(simplified(total.mean, &total.s2 * inv_n, Some(m3)))
}

/// A matrix `F` with `F F^T` the covariance of the `free` parameters, and whether it is lower triangular: the
/// Cholesky factor, or the scaled eigenvectors of a singular matrix.
fn covariance_factor(cov: &DMatrix<f64>, free: &[usize]) -> Result<(DMatrix<f64>, bool), String> {
    let sub = DMatrix::from_fn(free.len(), free.len(), |r, c| {
        0.5 * (cov[(free[r], free[c])] + cov[(free[c], free[r])]) + if r == c { 1e-14 } else { 0.0 }
    });
    if let Some(chol) = sub.clone().cholesky() {
        return Ok((chol.l(), true));
    }
    let eig = sub.symmetric_eigen();
    let (min_ev, max_ev) = eigen_range(&eig);
    if min_ev < -1e-6 * max_ev.max(1.0) {
        return Err(
            "extract_simplified_likelihood: parameter covariance is not positive semi-definite"
                .into(),
        );
    }
    let mut factor = eig.eigenvectors;
    for (mut column, eigenvalue) in factor.column_iter_mut().zip(eig.eigenvalues.iter()) {
        column *= eigenvalue.max(0.0).sqrt();
    }
    Ok((factor, false))
}

// ============================================================================
// Symmetric matrices
// ============================================================================

fn symmetrised(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}

/// The smallest eigenvalue, and the largest (at least 0).
fn eigen_range(eig: &SymmetricEigen<f64, Dyn>) -> (f64, f64) {
    let eigenvalues = eig.eigenvalues.iter().copied();
    (
        eigenvalues.clone().fold(f64::INFINITY, f64::min),
        eigenvalues.fold(0.0_f64, f64::max),
    )
}

/// The matrix with the eigenvectors of `eig` and `weight` of its eigenvalues, without those of weight 0.
fn from_eigenmodes(eig: &SymmetricEigen<f64, Dyn>, weight: impl Fn(f64) -> f64) -> DMatrix<f64> {
    let n = eig.eigenvalues.len();
    let mut sum = DMatrix::zeros(n, n);
    for (v, &eigenvalue) in eig.eigenvectors.column_iter().zip(eig.eigenvalues.iter()) {
        let w = weight(eigenvalue);
        if w > 0.0 {
            sum += (v * v.transpose()) * w;
        }
    }
    symmetrised(&sum)
}

/// Row `i` of a symmetric matrix times a vector. It reads the equal column, which is contiguous.
fn row_dot(symmetric: &DMatrix<f64>, i: usize, vector: impl Iterator<Item = f64>) -> f64 {
    let n = symmetric.nrows();
    let row = &symmetric.as_slice()[i * n..(i + 1) * n];
    row.iter()
        .zip(vector)
        .fold(0.0, |sum, (element, x)| sum + element * x)
}

/// The errors of a covariance: the square roots of its diagonal, NaN where that is negative.
fn diagonal_errors(covariance: &DMatrix<f64>) -> Vec<f64> {
    let error = |i: usize| {
        let variance = covariance[(i, i)];
        if variance.is_finite() && variance >= 0.0 {
            variance.sqrt()
        } else {
            f64::NAN
        }
    };
    (0..covariance.nrows()).map(error).collect()
}

// ============================================================================
// Shared L-BFGS-B + Newton optimizer & asymptotic CLs / significance helpers
// ============================================================================

fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            (x[i] <= lo + 1e-12 && gradient[i] > 0.0) || (x[i] >= hi - 1e-12 && gradient[i] < 0.0)
        })
        .collect()
}

/// The Newton equations of the parameters that no bound holds.
struct NewtonSystem {
    moving: Vec<usize>,
    hessian: DMatrix<f64>,
    gradient: DVector<f64>,
}

impl NewtonSystem {
    fn new(hessian: &DMatrix<f64>, gradient: &[f64], is_held: &[bool]) -> Self {
        let moving: Vec<usize> = (0..is_held.len()).filter(|&i| !is_held[i]).collect();
        let n = moving.len();
        Self {
            hessian: DMatrix::from_fn(n, n, |r, c| hessian[(moving[r], moving[c])]),
            gradient: DVector::from_fn(n, |r, _| gradient[moving[r]]),
            moving,
        }
    }

    /// The Newton step, if the Hessian is positive definite.
    fn solve_spd(&self) -> Option<DVector<f64>> {
        let step = self.hessian.clone().cholesky()?.solve(&self.gradient);
        step.iter().all(|v| v.is_finite()).then_some(step)
    }

    /// A descent step for a Hessian that is not: with a growing term on its diagonal, or else with a floor
    /// under its eigenvalues.
    fn solve_damped(&self) -> Option<DVector<f64>> {
        let m = self.moving.len();
        let is_descent = |step: &DVector<f64>| {
            step.iter().all(|v| v.is_finite()) && self.gradient.dot(step) > 0.0
        };
        let h_sym = symmetrised(&self.hessian);
        let scale = (0..m).map(|i| h_sym[(i, i)].abs()).fold(1.0_f64, f64::max);
        let mut lambda = 1e-6 * scale;
        for _ in 0..16 {
            let mut h_reg = h_sym.clone();
            for i in 0..m {
                h_reg[(i, i)] += lambda;
            }
            let step = h_reg.cholesky().map(|chol| chol.solve(&self.gradient));
            if let Some(step) = step.filter(is_descent) {
                return Some(step);
            }
            lambda *= 10.0;
        }
        let eig = h_sym.symmetric_eigen();
        if eig.eigenvalues.iter().any(|lam| !lam.is_finite()) {
            return None;
        }
        let floor = 1e-4 * scale;
        let mut step = DVector::zeros(m);
        for (v, lam) in eig.eigenvectors.column_iter().zip(eig.eigenvalues.iter()) {
            step += v * (v.dot(&self.gradient) / lam.max(floor));
        }
        Some(step).filter(is_descent)
    }
}

/// Thread-safe analytic Hessian callback for simplified-likelihood Newton refinement (`PHYS-25`).
type HessianFn<'a> = dyn Fn(&[f64]) -> DMatrix<f64> + Sync + 'a;

/// A smooth bounded function `(nll, grad)` of named parameters, and how to minimize it.
struct Objective<'a, F> {
    names: &'a [String],
    bounds: &'a [(f64, f64)],
    start: Vec<f64>,
    /// Parameters that stay at a value of their own.
    held: Vec<(usize, f64)>,
    eval: &'a F,
    hessian: Option<&'a HessianFn<'a>>,
    /// Without it the result has no covariance, errors or eigenvalues.
    compute_covariance: bool,
}

/// Minimize with L-BFGS-B + Newton refinement and optional exact analytic Hessian / covariance
/// computation, producing a standard [`FitResult`].
fn minimize_objective<F>(objective: Objective<'_, F>) -> FitResult
where
    F: Fn(&[f64]) -> (f64, Vec<f64>) + Sync,
{
    let t0 = Instant::now();
    let mut full = objective.start;
    for &(idx, val) in &objective.held {
        full[idx] = val;
    }
    let free: Vec<usize> = (0..full.len())
        .filter(|i| !objective.held.iter().any(|&(idx, _)| idx == *i))
        .collect();
    let n = free.len();
    let all_free = n == full.len();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| objective.bounds[i]).collect();

    let expand = |x: &[f64]| {
        let mut p = full.clone();
        for (&i, &value) in free.iter().zip(x) {
            p[i] = value;
        }
        p
    };
    let fg = |x: &[f64]| {
        if all_free {
            return (objective.eval)(x);
        }
        let (nll, gradient) = (objective.eval)(&expand(x));
        (nll, free.iter().map(|&i| gradient[i]).collect())
    };
    let hessian_at = |x: &[f64]| match objective.hessian {
        Some(hessian) if all_free => hessian(x),
        Some(hessian) => {
            let h = hessian(&expand(x));
            DMatrix::from_fn(n, n, |r, c| h[(free[r], free[c])])
        }
        None => hessian_fg(&fg, x, 1e-5, Some(&bounds)),
    };

    let mut result = FitResult::empty();
    result.names = free.iter().map(|&i| objective.names[i].clone()).collect();
    let x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if n == 0 {
        result.nll = fg(&x0).0;
        result.converged = result.nll.is_finite();
        result.message = if result.converged {
            "converged (no free parameters)".into()
        } else {
            "NLL is not finite".into()
        };
        result.point = full;
        result.seconds = t0.elapsed().as_secs_f64();
        return result;
    }
    if objective.hessian.is_some() {
        result.hessian_method = HessianMethod::Exact;
    }

    let mut x = lbfgs::minimize(&mut |x| fg(x), &x0, &bounds, &lbfgs::Options::default()).x;

    let tolerance = 1e-18;
    let g_tol = 1e-11;
    let max_newton = 40;
    let free_grad_norm = |x: &[f64], gradient: &[f64]| -> f64 {
        let held = held_at_bound(x, gradient, &bounds);
        (0..n)
            .filter(|&i| !held[i])
            .map(|i| gradient[i].abs())
            .fold(0.0_f64, f64::max)
    };
    // `x` moved by `-scale * step`, within the bounds
    let step_from = |x: &[f64], step: &[f64], scale: f64| -> Vec<f64> {
        let moved = |i: usize| {
            let (lo, hi) = bounds[i];
            let value = x[i] - scale * step[i];
            if value < lo {
                lo
            } else if value > hi {
                hi
            } else {
                value
            }
        };
        (0..n).map(moved).collect()
    };
    let (mut nll, mut gradient) = fg(&x);
    let mut edm = f64::INFINITY;
    let mut h = DMatrix::zeros(n, n);
    let mut h_is_at_x = false;
    let mut is_spd = false;
    for _ in 0..max_newton {
        if !nll.is_finite() || gradient.iter().any(|c| !c.is_finite()) {
            break;
        }
        let grad_norm = free_grad_norm(&x, &gradient);
        h = hessian_at(&x);
        h_is_at_x = true;
        is_spd = false;
        if !h.iter().all(|v| v.is_finite()) {
            break;
        }
        let system = NewtonSystem::new(&h, &gradient, &held_at_bound(&x, &gradient, &bounds));
        if system.moving.is_empty() {
            edm = 0.0;
            is_spd = true;
            break;
        }
        let step_moving = if let Some(step) = system.solve_spd() {
            is_spd = true;
            edm = 0.5 * system.gradient.dot(&step);
            if edm.is_finite() && edm >= 0.0 && edm < tolerance && grad_norm < g_tol {
                break;
            }
            step
        } else {
            let Some(step) = system.solve_damped() else {
                break;
            };
            edm = f64::INFINITY;
            if grad_norm < g_tol {
                break;
            }
            step
        };
        let mut step = vec![0.0; n];
        for (&i, &value) in system.moving.iter().zip(step_moving.iter()) {
            step[i] = value;
        }
        let slack = 1e-12 * nll.abs().max(1.0);
        let mut scale = 1.0;
        let accepted = loop {
            let candidate = step_from(&x, &step, scale);
            let (f_new, g_new) = fg(&candidate);
            let is_better = f_new.is_finite()
                && (f_new <= nll
                    || (f_new <= nll + slack && free_grad_norm(&candidate, &g_new) < grad_norm));
            if is_better {
                break Some((candidate, f_new, g_new));
            }
            if scale <= 1e-4 {
                break None;
            }
            scale *= 0.5;
        };
        let Some(accepted) = accepted else {
            break;
        };
        (x, nll, gradient) = accepted;
        h_is_at_x = false;
        is_spd = false;
    }

    let is_held = held_at_bound(&x, &gradient, &bounds);
    if nll.is_finite() && !h_is_at_x {
        h = hessian_at(&x);
        if h.iter().all(|v| v.is_finite()) {
            let system = NewtonSystem::new(&h, &gradient, &is_held);
            if system.moving.is_empty() {
                edm = 0.0;
                is_spd = true;
            } else if let Some(step) = system.solve_spd() {
                edm = 0.5 * system.gradient.dot(&step);
                is_spd = true;
            }
        }
    }

    let h_finite = nll.is_finite() && h.iter().all(|v| v.is_finite());
    if h_finite {
        let held = (0..n).filter(|&i| is_held[i]);
        result.at_bound = held.map(|i| result.names[i].clone()).collect();
    }
    // The smallest eigenvalue of the Hessian of the parameters that no bound holds
    let mut free_smallest = f64::NAN;
    let positive;
    if !objective.compute_covariance {
        // Fast covariance-free profile mode (`PHYS-25`): skip O(n^3) eigendecomposition and
        // matrix inversion; the Cholesky decomposition decides about positive definiteness.
        positive = h_finite && is_spd;
        result.errors = vec![f64::NAN; n];
    } else {
        result.covariance = DMatrix::from_element(n, n, f64::NAN);
        if h_finite {
            let eigen = h.clone().symmetric_eigen();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
            result.eigenvalues = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
            result.eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);
            let smallest = result.eigenvalues[0];
            let moving = NewtonSystem::new(&h, &gradient, &is_held);
            free_smallest = if moving.moving.is_empty() {
                1.0
            } else if moving.moving.len() == n {
                smallest
            } else {
                let eigenvalues = moving.hessian.symmetric_eigen().eigenvalues;
                // `f64::min` would hide a NaN
                let is_nan = eigenvalues.iter().any(|v| v.is_nan());
                let least = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
                if is_nan {
                    f64::NAN
                } else {
                    least
                }
            };
            if smallest > 0.0 {
                let inverse = h.clone().cholesky().map(|c| c.inverse());
                if let Some(inverse) = inverse.or_else(|| h.try_inverse()) {
                    result.covariance = inverse;
                }
            }
        } else {
            result.eigenvalues = vec![f64::NAN; n];
            result.eigenvectors = DMatrix::from_element(n, n, f64::NAN);
        }
        positive = free_smallest > 0.0;
        result.errors = diagonal_errors(&result.covariance);
    }

    result.converged = nll.is_finite() && edm.is_finite() && edm < 1e-4 && positive;
    result.message = if result.converged && result.at_bound.is_empty() {
        "converged".into()
    } else if result.converged {
        format!("converged (at bound: {})", result.at_bound.join(", "))
    } else if !nll.is_finite() {
        "NLL is not finite".into()
    } else if positive {
        format!("EDM {} above tolerance", g(edm, 3))
    } else if free_smallest.is_finite() {
        format!(
            "Hessian not positive definite (smallest eigenvalue {})",
            g(free_smallest, 3)
        )
    } else {
        "Hessian not positive definite".into()
    };
    result.nll = nll;
    result.edm = edm;
    result.point = expand(&x);
    result.values = x;
    result.seconds = t0.elapsed().as_secs_f64();
    result
}

fn is_minimum(fit: &FitResult) -> bool {
    fit.converged && fit.nll.is_finite()
}

/// The better minimum: a converged fit before one that is not, then the lower NLL. `current` wins a tie.
fn better_fit(current: FitResult, other: FitResult) -> FitResult {
    let is_better = (other.converged && !current.converged)
        || (other.converged == current.converged
            && other.nll.is_finite()
            && (!current.nll.is_finite() || other.nll < current.nll));
    if is_better {
        other
    } else {
        current
    }
}

/// The likelihood of a simplified likelihood profiled in `r`, for asymptotic CLs limits and significance.
struct SlProfile<'a, const V: u8> {
    likelihood: &'a SlLikelihood<V>,
    is_convex: bool,
    best_r: f64,
    min_nll: f64,
    /// Cached converged solutions `(r, nll, point)`, the global minimum first.
    solutions: Vec<(f64, f64, Vec<f64>)>,
    last_error: Option<String>,
}

impl<'a, const V: u8> SlProfile<'a, V> {
    /// Find the global minimum: from the default start, and where that may miss it also from `r = 0` with the
    /// nuisance parameters at `background_start`.
    fn new(likelihood: &'a SlLikelihood<V>, background_start: &[f64]) -> Result<Self, String> {
        let is_convex = likelihood.is_convex();
        let mut best = likelihood.fit_from(None, None, false);
        if !is_convex || !is_minimum(&best) {
            let start = [background_start, &[0.0]].concat();
            best = better_fit(best, likelihood.fit_from(None, Some(&start), false));
        }
        // `PHYS-17`: Refuse to construct a profile / emit limits from a non-converged fit.
        if !is_minimum(&best) {
            return Err(format!(
                "simplified likelihood profile: unconstrained fit did not converge ({})",
                best.message
            ));
        }
        let best_r = best.point[likelihood.n_nuisances()];
        Ok(Self {
            likelihood,
            is_convex,
            best_r,
            min_nll: best.nll,
            solutions: vec![(best_r, best.nll, best.point)],
            last_error: None,
        })
    }

    fn nll_checked(&mut self, r: f64) -> Result<f64, String> {
        if let Some(&(_, cached_nll, _)) = self.solutions.iter().find(|&&(x, _, _)| x == r) {
            return Ok(cached_nll);
        }
        let mut near = 0;
        for (i, (x, _, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }
        let fit_from = |start: Option<&[f64]>| self.likelihood.fit_from(Some(r), start, false);
        let mut fit = fit_from(Some(&self.solutions[near].2));
        if (!self.is_convex || !is_minimum(&fit)) && self.solutions[near].0 != self.best_r {
            fit = better_fit(fit, fit_from(Some(&self.solutions[0].2)));
        }
        if !is_minimum(&fit) {
            fit = better_fit(fit, fit_from(None));
        }
        if !is_minimum(&fit) {
            let msg = format!(
                "simplified likelihood profile: conditional fit at r = {} did not converge ({})",
                g(r, 6),
                fit.message
            );
            self.last_error = Some(msg.clone());
            return Err(msg);
        }
        self.solutions.push((r, fit.nll, fit.point));
        Ok(fit.nll)
    }

    /// The test statistic `2 (NLL(r) - NLL_min)`, NaN where the fit fails.
    fn q(&mut self, r: f64) -> f64 {
        match self.nll_checked(r) {
            Ok(nll) => (2.0 * (nll - self.min_nll)).max(0.0),
            Err(_) => f64::NAN,
        }
    }
}

fn bracket_above(f: &mut dyn FnMut(f64) -> f64, origin: f64, step: f64) -> Result<f64, String> {
    let mut offset = step.max(1e-6);
    for _ in 0..60 {
        let hi = origin + offset;
        let val = f(hi);
        if !val.is_finite() {
            return Err(format!(
                "profile fit failed to converge while bracketing upper limit at r = {}",
                g(hi, 6)
            ));
        }
        if val < 0.0 {
            return Ok(hi);
        }
        offset *= 2.0;
    }
    Err(format!(
        "no upper limit crossing below r = {}",
        g(origin + offset, 6)
    ))
}

/// The asymptotic CLs value from the test statistics of the data and of the background-only Asimov dataset.
fn asymptotic_cls(q_data: f64, q_asimov: f64) -> f64 {
    let (p_mu, one_minus_p_b) = if q_data > q_asimov && q_asimov > 0.0 {
        let mos = q_asimov.sqrt();
        (
            norm_sf((q_data + q_asimov) / (2.0 * mos)),
            norm_sf((q_data - q_asimov) / (2.0 * mos)),
        )
    } else {
        (
            norm_sf(q_data.sqrt()),
            norm_cdf(q_asimov.sqrt() - q_data.sqrt()),
        )
    };
    if one_minus_p_b > 0.0 {
        p_mu / one_minus_p_b
    } else {
        0.0
    }
}

/// Upper limits on `r` at confidence level `cl`: expected for `asimov`, and observed for `data` if given.
fn sl_asymptotic_limits<const V: u8>(
    data: Option<&SlLikelihood<V>>,
    asimov: &SlLikelihood<V>,
    cl: f64,
) -> Result<Limits, String> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("limits: confidence level {cl} must lie in (0, 1)"));
    }
    let alpha = 1.0 - cl;
    let mut pa = SlProfile::new(asimov, &asimov.gobs)?;
    let pa_best_r = pa.best_r;
    let mut expected = [f64::NAN; 5];
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let s_q = norm_ppf(p) + norm_isf(alpha * p);
        let target = s_q * s_q;
        let start = if i > 2 { expected[2] } else { 1.0 };
        let mut f = |r: f64| target - pa.q(r);
        let crossing = bracket_above(&mut f, 0.0, start.max(1e-3)).and_then(|hi| {
            brentq(&mut f, 0.0, hi, 1e-9, 1e-7, 100).or_else(|e| {
                if pa_best_r <= 0.0 {
                    return Err(e);
                }
                let hi = if hi > pa_best_r {
                    hi
                } else {
                    bracket_above(&mut f, pa_best_r, pa_best_r.max(1e-3))?
                };
                brentq(&mut f, pa_best_r, hi, 1e-9, 1e-7, 100)
            })
        });
        let limit = crossing.map_err(|e| pa.last_error.clone().unwrap_or(e))?;
        pa.nll_checked(limit)?;
        expected[i] = limit;
    }

    let Some(data) = data else {
        return Ok(Limits {
            expected,
            observed: None,
        });
    };
    let mut pd = SlProfile::new(data, &vec![0.0; data.n_nuisances()])?;
    let scale = if expected[2] > 0.0 { expected[2] } else { 1.0 };
    let lo = pd.best_r.max(0.0) + 1e-4 * scale;
    let mut f = |r: f64| {
        let q_data = if r < pd.best_r { 0.0 } else { pd.q(r) };
        let q_asimov = pa.q(r);
        if q_data.is_finite() && q_asimov.is_finite() {
            asymptotic_cls(q_data, q_asimov) - alpha
        } else {
            f64::NAN
        }
    };
    let crossing = bracket_above(&mut f, lo, scale.max(lo.abs()).max(1e-3))
        .and_then(|hi| brentq(&mut f, lo, hi, 1e-9, 1e-7, 100));
    let observed = crossing.map_err(|e| {
        let failed_fit = pd.last_error.clone().or_else(|| pa.last_error.clone());
        failed_fit.unwrap_or(e)
    })?;
    pd.nll_checked(observed)?;
    pa.nll_checked(observed)?;
    Ok(Limits {
        expected,
        observed: Some(observed),
    })
}

// ============================================================================
// Gaussian prior factorization (full-rank precision OR rank-deficient whitened)
// ============================================================================

/// Representation of a multivariate Gaussian prior on a $P$-dimensional nuisance shift vector
/// $\theta \sim \mathcal{N}(\theta_{\text{gobs}}, \Sigma)$.
#[derive(Debug, Clone)]
enum GaussianPrior {
    /// Strictly positive-definite $\Sigma$: direct coordinates $\theta \in \mathbb{R}^P$ with
    /// exact inverse $\Sigma^{-1}$.
    FullRank { precision: DMatrix<f64> },
    /// Rank-deficient PSD $\Sigma$ of rank $K < P$ (including $K = 0$): whitened coordinates
    /// $z \in \mathbb{R}^K$ with $\theta = L z$, $L \in \mathbb{R}^{P \times K}$, and standard
    /// normal prior $\frac{1}{2} \|z - z_{\text{gobs}}\|^2$.
    Whitened { factor: DMatrix<f64> },
}

impl GaussianPrior {
    /// `label` and `matrix_kind` name the likelihood and the matrix in the error texts.
    fn new(matrix: &DMatrix<f64>, label: &str, matrix_kind: &str) -> Result<Self, String> {
        let p = matrix.nrows();
        let without_modes = GaussianPrior::Whitened {
            factor: DMatrix::zeros(p, 0),
        };
        if p == 0 {
            // No bin varies: there is nothing to decompose (nalgebra refuses an empty matrix)
            return Ok(without_modes);
        }
        let eig = symmetrised(matrix).symmetric_eigen();
        let (min_ev, max_ev) = eigen_range(&eig);
        if max_ev <= 0.0 {
            if min_ev < -1e-10 {
                return Err(format!(
                    "{label}: {matrix_kind} has negative eigenvalue {min_ev}"
                ));
            }
            return Ok(without_modes);
        }
        if min_ev < -1e-10 * max_ev.max(1.0) {
            return Err(format!(
                "{label}: {matrix_kind} is not positive semi-definite (min eigenvalue {min_ev}, max {max_ev})"
            ));
        }
        let tol = 1e-11 * max_ev;
        if min_ev > tol {
            // Strictly PD: exact inverse via eigendecomposition (guaranteed symmetric & accurate)
            return Ok(GaussianPrior::FullRank {
                precision: from_eigenmodes(&eig, |eigenvalue| 1.0 / eigenvalue),
            });
        }
        // Rank-deficient PSD: keep positive eigenmodes L = U_pos * diag(sqrt(lambda_pos))
        let keep: Vec<usize> = (0..p).filter(|&k| eig.eigenvalues[k] > tol).collect();
        let factor = DMatrix::from_fn(p, keep.len(), |r, c| {
            eig.eigenvectors[(r, keep[c])] * eig.eigenvalues[keep[c]].sqrt()
        });
        Ok(GaussianPrior::Whitened { factor })
    }

    fn n_nuisances(&self) -> usize {
        match self {
            GaussianPrior::FullRank { precision } => precision.nrows(),
            GaussianPrior::Whitened { factor } => factor.ncols(),
        }
    }

    /// Map nuisance parameter vector `nuis` to physical $P$-vector $\theta$.
    fn theta<'a>(&self, nuis: &'a [f64]) -> Cow<'a, [f64]> {
        match self {
            GaussianPrior::FullRank { .. } => Cow::Borrowed(nuis),
            GaussianPrior::Whitened { factor } => {
                let mut theta = vec![0.0; factor.nrows()];
                for (column, z) in columns(factor).zip(nuis) {
                    for (sum, element) in theta.iter_mut().zip(column) {
                        *sum += element * z;
                    }
                }
                Cow::Owned(theta)
            }
        }
    }

    /// Add the prior's NLL to `nll`, and its gradient to the one that the gradient `d_theta` in $\theta$ gives for
    /// the nuisance parameters.
    fn add_to(
        &self,
        mut nll: f64,
        nuis: &[f64],
        gobs: &[f64],
        mut d_theta: Vec<f64>,
    ) -> (f64, Vec<f64>) {
        match self {
            GaussianPrior::FullRank { precision } => {
                for (i, slope) in d_theta.iter_mut().enumerate() {
                    let shifts = nuis.iter().zip(gobs).map(|(value, center)| value - center);
                    let q_i = row_dot(precision, i, shifts);
                    nll += 0.5 * (nuis[i] - gobs[i]) * q_i;
                    *slope += q_i;
                }
                (nll, d_theta)
            }
            GaussianPrior::Whitened { factor } => {
                let mut grad = Vec::with_capacity(nuis.len() + 1);
                for (c, column) in columns(factor).enumerate() {
                    let diff = nuis[c] - gobs[c];
                    nll += 0.5 * diff * diff;
                    let mut back = 0.0;
                    for (element, slope) in column.iter().zip(&d_theta) {
                        back += element * slope;
                    }
                    grad.push(back + diff);
                }
                (nll, grad)
            }
        }
    }
}

/// Project a symmetric matrix with unit diagonal onto the nearest positive semi-definite
/// correlation matrix via Higham's alternating Dykstra projection followed by exact $D^{-1/2} X D^{-1/2}$
/// normalization (`PHYS-16`).
fn project_nearest_psd_correlation(rho: &DMatrix<f64>) -> DMatrix<f64> {
    let n = rho.nrows();
    let clip_to_psd = |m: &DMatrix<f64>| {
        from_eigenmodes(&symmetrised(m).symmetric_eigen(), |eigenvalue| {
            eigenvalue.max(0.0)
        })
    };
    let mut y = symmetrised(rho);
    let mut ds = DMatrix::zeros(n, n);
    for _ in 0..50 {
        let r = &y - &ds;
        let x = clip_to_psd(&r);
        ds = &x - &r;
        y = x.clone();
        y.fill_diagonal(1.0);
        let max_diag_err = (0..n)
            .map(|i| (x[(i, i)] - 1.0).abs())
            .fold(0.0_f64, f64::max);
        if max_diag_err < 1e-12 {
            break;
        }
    }
    // Final exact PSD clip + congruent D^{-1/2} X D^{-1/2} normalization guarantees symmetry,
    // exact unit diagonal, off-diagonals in [-1, 1], and exact positive semi-definiteness.
    let x = clip_to_psd(&y);
    let inv_sqrt: Vec<f64> = (0..n)
        .map(|i| {
            let d = x[(i, i)];
            if d > 0.0 {
                1.0 / d.sqrt()
            } else {
                1.0
            }
        })
        .collect();
    symmetrised(&DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            1.0
        } else {
            (x[(i, j)] * inv_sqrt[i] * inv_sqrt[j]).clamp(-1.0, 1.0)
        }
    }))
}

// ============================================================================
// SLv1 (CMS-NOTE-2017-001) and SLv2 (arXiv:1809.05548 — cubic-moment expansion)
// ============================================================================

/// CMS Simplified Likelihood of version `V`, 1 or 2:
///
/// $$\mu_i(r, \theta) = r s_i + A_i + B_i \theta_i + C_i \theta_i^2, \qquad \theta \sim \mathcal{N}(\theta_{\text{gobs}}, \rho)$$
///
/// Parameter vector layout: `[theta_0, ..., theta_{K-1}, r]` (where $K$ is the number of bins with a variance for
/// full-rank positive-definite $\rho$, or $K = \operatorname{rank}(\rho)$ in whitened mode for a rank-deficient one).
#[derive(Debug, Clone)]
pub struct SlLikelihood<const V: u8> {
    pub bin_names: Vec<String>,
    pub observed: Vec<f64>,
    pub signal_nominal: Vec<f64>,
    /// Quadratic expansion constant terms $A_i$.
    pub a: Vec<f64>,
    /// Quadratic expansion linear terms $B_i$.
    pub b: Vec<f64>,
    /// Quadratic expansion quadratic terms $C_i$.
    pub c: Vec<f64>,
    /// Covariance matrix of $\theta$: that of the background yields for `SLv1`, and for `SLv2` the
    /// correlation matrix $\rho_{ij}$ of a unit-variance normal vector ($\rho_{ii} = 1$).
    pub rho: DMatrix<f64>,
    /// Indices of bins participating in $\theta$, in the order of their nuisance parameters.
    active_bins: Vec<usize>,
    prior: GaussianPrior,
    /// Global observable center for the nuisance vector (zeros for observed data; moved for Asimov).
    pub gobs: Vec<f64>,
    names: Vec<String>,
    initial: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

/// CMS Simplified Likelihood v1 (`CMS-NOTE-2017-001`):
/// $\mu_i(r, \theta) = r s_i + b_i + \theta_i$ with multivariate Gaussian prior
/// $\frac{1}{2}(\theta - \theta_{\text{gobs}})^\top C^{-1}(\theta - \theta_{\text{gobs}})$.
pub type Slv1Likelihood = SlLikelihood<1>;

/// CMS Simplified Likelihood v2 (`arXiv:1809.05548`, Buckley–Citron–Fichet–Kraml–Waltenberger–Wardle),
/// where $(A_i, B_i, C_i, \rho_{ij})$ solve the exact Eqs. (2.6)–(2.9) / (6)–(12) matching the
/// background mean $m_{1,i}$, covariance $m_{2,ij}$, and central third moment $m_{3,i}$:
/// - $C_i = \sqrt{2 V_i} \sin\!\left(\frac{1}{3}\arcsin\!\left(\frac{m_{3,i}}{2\sqrt{2} V_i^{3/2}}\right)\right)$
/// - $B_i = \sqrt{V_i - 2 C_i^2}$
/// - $A_i = m_{1,i} - C_i$
/// - $\rho_{ij} = \frac{2 m_{2,ij}}{B_i B_j + \sqrt{(B_i B_j)^2 + 8 C_i C_j m_{2,ij}}}$ for $i \ne j$, $\rho_{ii} = 1$.
pub type Slv2Likelihood = SlLikelihood<2>;

impl SlLikelihood<1> {
    /// Construct an `SLv1` likelihood from a [`SimplifiedLikelihood`].
    pub fn new(sl: &SimplifiedLikelihood) -> Result<Self, String> {
        sl.validate()?;
        let p = sl.n_bins();
        let prior = GaussianPrior::new(&sl.covariance, "Slv1Likelihood", "covariance")?;
        let expansion = Expansion {
            a: sl.background.clone(),
            b: vec![1.0; p],
            c: vec![0.0; p],
        };
        let active_bins = (0..p).collect();
        Ok(Self::from_expansion(
            sl,
            expansion,
            sl.covariance.clone(),
            active_bins,
            prior,
        ))
    }
}

/// The coefficients of $\mu_i - r s_i = A_i + B_i \theta_i + C_i \theta_i^2$ of every bin.
struct Expansion {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
}

/// What to do about moments that `SLv2` cannot represent (`EXT-36`).
struct Clamps {
    allowed: bool,
    warnings: Vec<String>,
}

const CLAMP_HINT: &str =
    "; pass --allow-clamp or use Slv2Likelihood::new_clamped to clamp with warnings";

impl Clamps {
    /// `problem` is an error (which ends with `hint`), or a warning about what has been `clamped`.
    fn clamp(&mut self, problem: String, hint: &str, clamped: String) -> Result<(), String> {
        if !self.allowed {
            return Err(problem + hint);
        }
        self.warnings.push(format!("{problem}; clamped {clamped}"));
        Ok(())
    }
}

impl SlLikelihood<2> {
    /// Construct a strict `SLv2` likelihood from a [`SimplifiedLikelihood`] solving exact
    /// `arXiv:1809.05548` Eqs. (2.6)–(2.9) / (6)–(12).
    ///
    /// Returns `Err` whenever the input covariance is not positive semi-definite (eigenvalue
    /// `< -1e-10`), any bin has unrepresentable skewness ($|m_{3,i}|^2 > 8 m_{2,ii}^3$), any bin
    /// pair requires $|\rho_{ij}| > 1$ or an imaginary correlation, or the resulting $\rho$ matrix
    /// is not positive semi-definite (`EXT-36`). Never silently clamps moments!
    ///
    /// If `sl.third_moments` is `None`, all $m_{3,i} = 0$ (recovering `SLv1` smoothly).
    pub fn new(sl: &SimplifiedLikelihood) -> Result<Self, String> {
        Self::build(sl, false).map(|(lik, _)| lik)
    }

    /// Construct an `SLv2` likelihood with opt-in clamping of unrepresentable skewness/correlations,
    /// returning `(likelihood, warnings)` so callers can surface every clamped moment on stderr and
    /// in JSON output (`EXT-36`). Still refuses non-PSD input covariances.
    pub fn new_clamped(sl: &SimplifiedLikelihood) -> Result<(Self, Vec<String>), String> {
        Self::build(sl, true)
    }

    fn build(sl: &SimplifiedLikelihood, allow_clamp: bool) -> Result<(Self, Vec<String>), String> {
        sl.validate()?;
        let p = sl.n_bins();
        let m3 = sl.third_moments.clone().unwrap_or_else(|| vec![0.0; p]);
        let m2 = symmetrised(&sl.covariance);

        // Validate input covariance is positive semi-definite BEFORE solving SLv2 coefficients (`EXT-36`).
        let (min_ev, max_ev) = eigen_range(&m2.clone().symmetric_eigen());
        if min_ev < -1e-10 * max_ev.max(1.0) {
            return Err(format!(
                "Slv2Likelihood: input covariance is not positive semi-definite (min eigenvalue {min_ev:.3e}, max {max_ev:.3e})"
            ));
        }

        let mut clamps = Clamps {
            allowed: allow_clamp,
            warnings: Vec::new(),
        };
        let expansion = Self::solve_expansion(sl, &m2, &m3, &mut clamps)?;
        let active_bins: Vec<usize> = (0..p).filter(|&i| m2[(i, i)] > 0.0).collect();

        // Full P x P correlation matrix rho
        let mut rho = DMatrix::identity(p, p);
        for i in 0..p {
            for j in (i + 1)..p {
                let rho_ij = Self::solve_correlation((i, j), &expansion, &m2, &m3, &mut clamps)?;
                rho[(i, j)] = rho_ij;
                rho[(j, i)] = rho_ij;
            }
        }

        // Build active sub-matrix of rho for GaussianPrior (`PHYS-16`):
        // The element-wise correlation transform can break positive semi-definiteness even when
        // the input covariance is PSD. Under `allow_clamp`, project to the nearest PSD correlation
        // matrix with an explicit warning; otherwise fail naming the correlation matrix.
        let na = active_bins.len();
        let mut rho_active =
            DMatrix::from_fn(na, na, |r, col| rho[(active_bins[r], active_bins[col])]);
        if na > 0 {
            let (min_ev, max_ev) = eigen_range(&symmetrised(&rho_active).symmetric_eigen());
            if min_ev < -1e-10 * max_ev.max(1.0) {
                if !allow_clamp {
                    return Err(format!(
                        "Slv2Likelihood: transformed correlation matrix is not positive semi-definite \
                         (min eigenvalue {min_ev:.4}, max {max_ev:.4}); pass --allow-clamp or use \
                         Slv2Likelihood::new_clamped to project to nearest PSD correlation matrix"
                    ));
                }
                let projected = project_nearest_psd_correlation(&rho_active);
                let max_delta = (&projected - &rho_active).amax();
                clamps.warnings.push(format!(
                    "Slv2Likelihood: transformed correlation matrix was not positive semi-definite \
                     (min eigenvalue {min_ev:.4}, max {max_ev:.4}); projected to nearest PSD \
                     correlation matrix (max |delta_rho| = {max_delta:.4})"
                ));
                for r in 0..na {
                    for col in 0..na {
                        rho[(active_bins[r], active_bins[col])] = projected[(r, col)];
                    }
                }
                rho_active = projected;
            }
        }
        let prior = GaussianPrior::new(
            &rho_active,
            "Slv2Likelihood",
            "transformed correlation matrix",
        )?;
        let likelihood = Self::from_expansion(sl, expansion, rho, active_bins, prior);
        Ok((likelihood, clamps.warnings))
    }

    /// $A_i$, $B_i$ and $C_i$ from the mean, variance and third moment of every bin.
    fn solve_expansion(
        sl: &SimplifiedLikelihood,
        m2: &DMatrix<f64>,
        m3: &[f64],
        clamps: &mut Clamps,
    ) -> Result<Expansion, String> {
        let p = sl.n_bins();
        let mut expansion = Expansion {
            a: sl.background.clone(),
            b: vec![0.0; p],
            c: vec![0.0; p],
        };
        for i in 0..p {
            let v_i = m2[(i, i)];
            let bin = format!("bin {i} ('{}')", sl.bin_names[i]);
            if v_i < -1e-10 {
                return Err(format!(
                    "Slv2Likelihood: negative diagonal variance {v_i} in {bin}"
                ));
            }
            if v_i <= 0.0 {
                if m3[i].abs() > 1e-12 {
                    let problem = format!(
                        "Slv2Likelihood: {bin} has zero variance ({v_i}) with non-zero third moment m3 = {:.6}",
                        m3[i]
                    );
                    clamps.clamp(problem, "", "third moment to 0.0".into())?;
                }
                continue;
            }
            let largest = 2.0 * std::f64::consts::SQRT_2 * v_i * v_i.sqrt();
            // Exact trigonometric root of 6 V_i C_i - 4 C_i^3 = m_{3,i}, smooth at m3 = 0:
            // C_i = sqrt(2 V_i) * sin(asin(m3 / (2 sqrt(2) V^{3/2})) / 3).
            let ratio = m3[i] / largest;
            if ratio.abs() > 1.0 + 1e-12 {
                let problem = format!(
                    "Slv2Likelihood: {bin} third moment m3 = {:.6} exceeds representable bound ±{largest:.6} (|m3|^2 > 8 m2^3)",
                    m3[i]
                );
                let clamped = format!("to {:.6}", largest * ratio.signum());
                clamps.clamp(problem, CLAMP_HINT, clamped)?;
            }
            let ratio = ratio.clamp(-(1.0 - 1e-12), 1.0 - 1e-12);
            let c_i = (2.0 * v_i).sqrt() * (ratio.asin() / 3.0).sin();
            expansion.a[i] = sl.background[i] - c_i;
            let b_squared = (v_i - 2.0 * c_i * c_i).max(0.0);
            expansion.b[i] = b_squared.sqrt();
            expansion.c[i] = c_i;
        }
        Ok(expansion)
    }

    /// $\rho_{ij}$ (Eq. 12 in cancellation-free Citardauq form).
    fn solve_correlation(
        (i, j): (usize, usize),
        expansion: &Expansion,
        m2: &DMatrix<f64>,
        m3: &[f64],
        clamps: &mut Clamps,
    ) -> Result<f64, String> {
        let bb = expansion.b[i] * expansion.b[j];
        let cc = expansion.c[i] * expansion.c[j];
        let m2_ij = m2[(i, j)];
        if bb == 0.0 && cc == 0.0 {
            if m2_ij.abs() > 1e-12 {
                let problem = format!(
                    "Slv2Likelihood: bins ({i}, {j}) have non-zero covariance {m2_ij:.6} with zero active variance"
                );
                clamps.clamp(problem, "", "rho to 0.0".into())?;
            }
            return Ok(0.0);
        }
        let unrepresentable = || {
            format!(
                "Slv2Likelihood: bins ({i}, {j}) covariance {m2_ij:.6} cannot be represented with third moments ({:.6}, {:.6})",
                m3[i], m3[j]
            )
        };
        let clamped_to = |rho: f64| {
            let reproduced = bb * rho + 2.0 * cc * rho * rho;
            format!("rho={rho:.6} (reproduced m2={reproduced:.6})")
        };
        let disc = bb * bb + 8.0 * cc * m2_ij;
        let disc_tol = 1e-12 * (bb * bb + 8.0 * (cc * m2_ij).abs()).max(1.0);
        if disc < -disc_tol {
            let rho = if bb > 0.0 {
                (2.0 * m2_ij / bb).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let problem = format!("{} (negative discriminant {disc:.3e})", unrepresentable());
            clamps.clamp(problem, CLAMP_HINT, clamped_to(rho))?;
            return Ok(rho);
        }
        // (below 0 only by rounding)
        let disc = disc.max(0.0);
        let denom = bb + disc.sqrt();
        if denom <= 0.0 {
            if m2_ij.abs() > 1e-12 {
                clamps.clamp(unrepresentable(), "", "rho=0.0".into())?;
            }
            return Ok(0.0);
        }
        let implied = 2.0 * m2_ij / denom;
        let rho = implied.clamp(-1.0, 1.0);
        if implied.abs() > 1.0 + 1e-10 {
            let problem = format!(
                "Slv2Likelihood: bins ({i}, {j}) implied correlation rho = {implied:.6} exceeds [-1, 1] for covariance {m2_ij:.6}"
            );
            clamps.clamp(problem, CLAMP_HINT, clamped_to(rho))?;
        }
        Ok(rho)
    }

    /// Compute the exact analytical background moments `(m1, m2, m3)` implied by `(A, B, C, rho)`
    /// via `arXiv:1809.05548` Eqs. (6)–(8).
    pub fn reproduced_moments(&self) -> (Vec<f64>, DMatrix<f64>, Vec<f64>) {
        let p = self.n_bins();
        let (b, c) = (&self.b, &self.c);
        let m1 = (0..p).map(|i| self.a[i] + c[i]).collect();
        let m2 = DMatrix::from_fn(p, p, |i, j| {
            let rho = self.rho[(i, j)];
            b[i] * b[j] * rho + 2.0 * c[i] * c[j] * rho * rho
        });
        let m3 = (0..p)
            .map(|i| 6.0 * b[i] * b[i] * c[i] + 8.0 * c[i].powi(3))
            .collect();
        (m1, m2, m3)
    }
}

/// The Poisson NLL of a bin (without its constant `ln n!`) with its first and second derivative in the yield.
struct PoissonTerm {
    nll: f64,
    pull: f64,
    weight: f64,
}

/// None for a yield that cannot give the observation.
#[inline]
fn poisson_term(yield_: f64, observed: f64) -> Option<PoissonTerm> {
    if !yield_.is_finite() || yield_ < 0.0 || (yield_ == 0.0 && observed != 0.0) {
        return None;
    }
    Some(if observed == 0.0 {
        PoissonTerm {
            nll: yield_,
            pull: 1.0,
            weight: 0.0,
        }
    } else {
        PoissonTerm {
            nll: yield_ - observed * yield_.ln(),
            pull: 1.0 - observed / yield_,
            weight: observed / (yield_ * yield_),
        }
    })
}

impl<const V: u8> SlLikelihood<V> {
    fn from_expansion(
        sl: &SimplifiedLikelihood,
        Expansion { a, b, c }: Expansion,
        rho: DMatrix<f64>,
        active_bins: Vec<usize>,
        prior: GaussianPrior,
    ) -> Self {
        let k = prior.n_nuisances();
        let mut names: Vec<String> = (0..k).map(|i| format!("theta_{i}")).collect();
        names.push("r".to_string());
        let mut initial = vec![0.0; k];
        initial.push(1.0);
        let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); k];
        bounds.push((0.0, f64::INFINITY));
        Self {
            bin_names: sl.bin_names.clone(),
            observed: sl.observed.clone(),
            signal_nominal: sl.signal_nominal.clone(),
            a,
            b,
            c,
            rho,
            active_bins,
            prior,
            gobs: vec![0.0; k],
            names,
            initial,
            bounds,
        }
    }

    /// Number of bins $P$.
    pub fn n_bins(&self) -> usize {
        self.observed.len()
    }

    /// Number of nuisance parameters $K$.
    pub fn n_nuisances(&self) -> usize {
        self.prior.n_nuisances()
    }

    /// Total number of parameters ($K + 1$, with `r` last).
    pub fn n_params(&self) -> usize {
        self.names.len()
    }

    /// Parameter names (`[theta_0, ..., r]`).
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Default initial values (`0` for nuisances, `1` for `r`).
    pub fn initial(&self) -> &[f64] {
        &self.initial
    }

    /// Default bounds (`(-inf, inf)` for nuisances, `[0, inf)` for `r`).
    pub fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    /// Clone with replaced observed counts and optional nuisance global observables.
    pub fn with_data(&self, observed: Vec<f64>, gobs: Option<Vec<f64>>) -> Self {
        let mut out = self.clone();
        out.observed = observed;
        if let Some(g) = gobs {
            out.gobs = g;
        }
        out
    }

    /// Whether the yields are linear in every parameter, so that the NLL has a single minimum.
    fn is_convex(&self) -> bool {
        self.active_bins.iter().all(|&i| self.c[i].abs() <= 1e-15)
    }

    /// Map nuisance coordinates `nuis` to full $P$-vector $\theta$ (0 for inactive zero-variance bins).
    fn full_theta<'a>(&self, nuis: &'a [f64]) -> Cow<'a, [f64]> {
        let theta_active = self.prior.theta(nuis);
        if self.active_bins.len() == self.n_bins() {
            return theta_active;
        }
        let mut theta = vec![0.0; self.n_bins()];
        for (&bin, &value) in self.active_bins.iter().zip(theta_active.iter()) {
            theta[bin] = value;
        }
        Cow::Owned(theta)
    }

    /// $\mu_i$ for a signal yield.
    #[inline]
    fn yield_in_bin(&self, i: usize, signal: f64, theta: f64) -> f64 {
        signal + self.a[i] + self.b[i] * theta + self.c[i] * theta * theta
    }

    /// $d\mu_i / d\theta_i$.
    #[inline]
    fn slope_in_bin(&self, i: usize, theta: f64) -> f64 {
        self.b[i] + 2.0 * self.c[i] * theta
    }

    /// The smallest yield that a fit may give a bin: an observed event needs a positive one.
    fn smallest_yield(&self, i: usize) -> f64 {
        if self.observed[i] == 0.0 {
            0.0
        } else {
            1e-12
        }
    }

    /// Expected counts $\mu_i(r, \theta)$ at parameter vector `params = [nuis..., r]`.
    pub fn expected(&self, params: &[f64]) -> Vec<f64> {
        let k = self.n_nuisances();
        let r = params.get(k).copied().unwrap_or(0.0);
        let theta = self.full_theta(&params[..k.min(params.len())]);
        (0..self.n_bins())
            .map(|i| self.yield_in_bin(i, r * self.signal_nominal[i], theta[i]))
            .collect()
    }

    /// The Poisson NLL of all bins and its derivatives in their yields. None if a yield cannot give the observation.
    #[inline]
    fn poisson_nll(&self, signal: impl Fn(usize) -> f64, theta: &[f64]) -> Option<(f64, Vec<f64>)> {
        let p = self.n_bins();
        let mut nll = 0.0;
        let mut pull = Vec::with_capacity(p + 1);
        for (i, &theta) in theta.iter().enumerate().take(p) {
            let mu = self.yield_in_bin(i, signal(i), theta);
            let term = poisson_term(mu, self.observed[i])?;
            nll += term.nll;
            pull.push(term.pull);
        }
        Some((nll, pull))
    }

    /// The gradient in the $\theta$ of the active bins, from the one in the yields.
    fn d_theta(&self, mut pull: Vec<f64>, theta: &[f64]) -> Vec<f64> {
        for (m, &i) in self.active_bins.iter().enumerate() {
            pull[m] = pull[i] * self.slope_in_bin(i, theta[i]);
        }
        pull.truncate(self.active_bins.len());
        pull
    }

    /// Evaluate NLL and analytic gradient for an arbitrary external signal vector `signal_eff`
    /// (length `n_bins`), returning `(nll, d_nll_d_signal_eff, d_nll_d_nuis)`, or None if it is not finite.
    fn nll_and_grad_with_signal(
        &self,
        signal_eff: &[f64],
        nuis: &[f64],
    ) -> Option<(f64, Vec<f64>, Vec<f64>)> {
        let theta = self.full_theta(nuis);
        let (poisson_nll, pull) = self.poisson_nll(|i| signal_eff[i], &theta)?;
        let d_theta = self.d_theta(pull.clone(), &theta);
        let (prior_nll, grad_nuis) = self.prior.add_to(0.0, nuis, &self.gobs, d_theta);
        let nll = poisson_nll + prior_nll;
        let is_finite = nll.is_finite() && grad_nuis.iter().all(|v| v.is_finite());
        is_finite.then_some((nll, pull, grad_nuis))
    }

    /// Negative log-likelihood at `params = [nuis..., r]`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_and_grad(params).0
    }

    /// Negative log-likelihood and exact analytic gradient at `params = [nuis..., r]`.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let k = self.n_nuisances();
        if params.len() != k + 1 || !params[k].is_finite() {
            return infeasible(params.len());
        }
        let (r, nuis) = (params[k], &params[..k]);
        let theta = self.full_theta(nuis);
        let signal = |i: usize| r * self.signal_nominal[i];
        let Some((nll, pull)) = self.poisson_nll(signal, &theta) else {
            return infeasible(k + 1);
        };
        let mut d_r = 0.0;
        for (pull_i, s_i) in pull.iter().zip(&self.signal_nominal) {
            d_r += pull_i * s_i;
        }
        let d_theta = self.d_theta(pull, &theta);
        let (nll, mut grad) = self.prior.add_to(nll, nuis, &self.gobs, d_theta);
        grad.push(d_r);
        finite_or_infeasible(nll, grad)
    }

    /// Exact analytic Hessian $\nabla^2 \mathrm{NLL}$ at `params = [nuis..., r]` (`PHYS-25`).
    pub fn hessian(&self, params: &[f64]) -> DMatrix<f64> {
        let k = self.n_nuisances();
        let undefined = || DMatrix::from_element(params.len(), params.len(), f64::NAN);
        if params.len() != k + 1 || !params[k].is_finite() {
            return undefined();
        }
        let r = params[k];
        let theta = self.full_theta(&params[..k]);
        let mut h_rr = 0.0;
        let mut terms = Vec::with_capacity(self.n_bins());
        for (i, &s_i) in self.signal_nominal.iter().enumerate() {
            let mu = self.yield_in_bin(i, r * s_i, theta[i]);
            let Some(term) = poisson_term(mu, self.observed[i]) else {
                return undefined();
            };
            h_rr += term.weight * s_i * s_i;
            terms.push(term);
        }
        // Second derivatives of bin i in theta_i, and in theta_i and r
        let derivatives = |i: usize| {
            let (term, slope) = (&terms[i], self.slope_in_bin(i, theta[i]));
            (
                term.weight * slope * slope + 2.0 * self.c[i] * term.pull,
                term.weight * slope * self.signal_nominal[i],
            )
        };
        let mut h = DMatrix::zeros(k + 1, k + 1);
        match &self.prior {
            GaussianPrior::FullRank { precision } => {
                h.view_mut((0, 0), (k, k)).copy_from(precision);
                for (m, &i) in self.active_bins.iter().enumerate() {
                    let (curvature, mixed) = derivatives(i);
                    h[(m, m)] += curvature;
                    h[(m, k)] = mixed;
                    h[(k, m)] = mixed;
                }
            }
            GaussianPrior::Whitened { factor } => {
                h.fill_diagonal(1.0);
                for (m, &i) in self.active_bins.iter().enumerate() {
                    let (curvature, mixed) = derivatives(i);
                    if curvature != 0.0 {
                        for a in 0..k {
                            let left = curvature * factor[(m, a)];
                            for b in a..k {
                                h[(a, b)] += left * factor[(m, b)];
                            }
                        }
                    }
                    if mixed != 0.0 {
                        for a in 0..k {
                            // The versions round this product differently
                            h[(a, k)] += if V == 1 {
                                curvature * factor[(m, a)] * self.signal_nominal[i]
                            } else {
                                mixed * factor[(m, a)]
                            };
                        }
                    }
                }
                h.fill_lower_triangle_with_upper_triangle();
            }
        }
        h[(k, k)] = h_rr;
        if h.iter().all(|v| v.is_finite()) {
            h
        } else {
            undefined()
        }
    }

    /// Maximum-likelihood fit (free `r >= 0` when `fixed_r == None`, or conditional fit at `r`).
    pub fn fit(&self, fixed_r: Option<f64>) -> Result<FitResult, String> {
        Ok(self.fit_from(fixed_r, None, true))
    }

    /// Per-active-bin feasible theta bounds enforcing `mu_i(r, theta_i) >= 0` (or `>= 1e-12` when `n_i > 0`)
    /// for a full-rank prior at fixed `r` (`PHYS-17`).
    fn full_rank_theta_bounds_at_r(&self, r: f64) -> Vec<(f64, f64)> {
        let mut bounds = self.bounds.clone();
        for ((lo, hi), &i) in bounds.iter_mut().zip(&self.active_bins) {
            let (b, c) = (self.b[i], self.c[i]);
            let q = r * self.signal_nominal[i] + self.a[i] - self.smallest_yield(i);
            let disc = b * b - 4.0 * c * q;
            if c.abs() <= 1e-15 {
                if b > 0.0 {
                    *lo = lo.max(-q / b);
                }
            } else if disc > 0.0 {
                let s = disc.sqrt();
                if c > 0.0 {
                    let upper_root = if q >= 0.0 && b > 0.0 {
                        -2.0 * q / (b + s)
                    } else {
                        (-b + s) / (2.0 * c)
                    };
                    *lo = lo.max(upper_root);
                } else {
                    // Downward-opening parabola: the feasible interval lies between its roots
                    let lower_root = (-b + s) / (2.0 * c);
                    let upper_root = (-b - s) / (2.0 * c);
                    if lower_root <= upper_root {
                        *lo = lo.max(lower_root);
                        *hi = hi.min(upper_root);
                    }
                }
            }
        }
        bounds
    }

    /// `PHYS-17`: for a full-rank prior (`theta` are the nuisance parameters), enforce the physical positivity
    /// `mu_i >= 0` as an exact box bound, so empty bins at `mu_i = 0` converge cleanly instead of stalling at an
    /// infinite wall with zero gradient. A fit with free `r` needs yields linear in `theta` for that.
    fn fit_from(
        &self,
        fixed_r: Option<f64>,
        start: Option<&[f64]>,
        compute_covariance: bool,
    ) -> FitResult {
        let k = self.n_nuisances();
        let mut start = start.unwrap_or(&self.initial).to_vec();
        let mut bounds = Cow::Borrowed(&self.bounds);
        let mut held = Vec::new();
        let is_full_rank = matches!(self.prior, GaussianPrior::FullRank { .. });
        if let Some(r) = fixed_r {
            held.push((k, r));
            if is_full_rank {
                let feasible = self.full_rank_theta_bounds_at_r(r);
                for (value, &(lo, hi)) in start[..k].iter_mut().zip(&feasible) {
                    if lo <= hi {
                        *value = value.clamp(lo, hi);
                    }
                }
                bounds = Cow::Owned(feasible);
            }
        } else if let GaussianPrior::FullRank { precision } = &self.prior {
            if self.is_convex() && self.active_bins.iter().all(|&i| self.b[i] > 0.0) {
                return self.fit_in_shifted_theta(precision, &start, compute_covariance);
            }
        }
        let fit = minimize_objective(Objective {
            names: &self.names,
            bounds: &bounds,
            start: start.clone(),
            held,
            eval: &|p: &[f64]| self.nll_and_grad(p),
            hessian: Some(&|p| self.hessian(p)),
            compute_covariance,
        });
        if fixed_r.is_none() && is_full_rank && !fit.converged {
            return self.optimum_without_signal(&start).unwrap_or(fit);
        }
        fit
    }

    /// Fallback for a free-r fit of a skewed full-rank likelihood that an empty bin may have stopped at the
    /// `mu = 0` wall: the fit at `r = 0`, if a small signal does not improve it (the optimum is at the bound).
    fn optimum_without_signal(&self, start: &[f64]) -> Option<FitResult> {
        let mut fit = self.fit_from(Some(0.0), Some(start), false);
        if !is_minimum(&fit) {
            return None;
        }
        let with_signal = self.fit_from(Some(1e-4), Some(&fit.point), false);
        if !(with_signal.converged && with_signal.nll >= fit.nll - 1e-12) {
            return None;
        }
        let n = self.n_params();
        fit.names = self.names.clone();
        fit.values = fit.point.clone();
        fit.errors = vec![f64::NAN; n];
        fit.covariance = DMatrix::from_element(n, n, f64::NAN);
        fit.at_bound.push("r".into());
        Some(fit)
    }

    /// Free-r fit of a full-rank likelihood with yields linear in `theta`, in the coordinates of the exact linear
    /// bijection `u_m = theta_m + r * gamma_m` with `gamma_m = s_i / B_i`, where `mu_i = A_i + B_i * u_m >= 0` is a
    /// box bound for every `r`.
    fn fit_in_shifted_theta(
        &self,
        precision: &DMatrix<f64>,
        start: &[f64],
        compute_covariance: bool,
    ) -> FitResult {
        let k = self.n_nuisances();
        let active = || self.active_bins.iter().copied().enumerate();
        let inactive: Vec<usize> = (0..self.n_bins())
            .filter(|i| !self.active_bins.contains(i))
            .collect();
        let gamma: Vec<f64> = active()
            .map(|(_, i)| self.signal_nominal[i] / self.b[i])
            .collect();
        // Second derivatives of the prior in u and r, and in r alone
        let q_gamma: Vec<f64> = (0..k)
            .map(|m| row_dot(precision, m, gamma.iter().copied()))
            .collect();
        let mut gamma_q_gamma = 0.0;
        for (g_m, q_m) in gamma.iter().zip(&q_gamma) {
            gamma_q_gamma += g_m * q_m;
        }

        let mut bounds = self.bounds.clone();
        let r0 = start[k].clamp(bounds[k].0, bounds[k].1);
        let mut u0 = vec![r0; k + 1];
        for (m, i) in active() {
            let (lo, hi) = &mut bounds[m];
            *lo = lo.max((-self.a[i] + self.smallest_yield(i)) / self.b[i]);
            u0[m] = (start[m] + r0 * self.signal_nominal[i] / self.b[i]).clamp(*lo, *hi);
        }

        let eval = |u: &[f64]| {
            let r = u[k];
            let theta = |m: usize| u[m] - r * gamma[m];
            if V == 1 {
                // The yields depend on u alone: `r` acts through the prior only
                let Some((mut nll, mut grad)) = self.poisson_nll(|_| 0.0, u) else {
                    return infeasible(k + 1);
                };
                let mut d_r = 0.0;
                for m in 0..k {
                    let shifts = self.gobs.iter().enumerate().map(|(b, g)| theta(b) - g);
                    let q_m = row_dot(precision, m, shifts);
                    nll += 0.5 * (theta(m) - self.gobs[m]) * q_m;
                    grad[m] += q_m;
                    d_r -= gamma[m] * q_m;
                }
                grad.push(d_r);
                return finite_or_infeasible(nll, grad);
            }
            let params: Vec<f64> = (0..k).map(theta).chain([r]).collect();
            let (nll, mut grad) = self.nll_and_grad(&params);
            let shift: f64 = (0..k).map(|m| gamma[m] * grad[m]).sum();
            grad[k] -= shift;
            (nll, grad)
        };
        let hessian = |u: &[f64]| {
            let r = u[k];
            let weight = |i: usize, mu: f64| {
                let term = poisson_term(mu, self.observed[i]);
                term.map_or(f64::NAN, |term| term.weight)
            };
            let mut h = DMatrix::zeros(k + 1, k + 1);
            h.view_mut((0, 0), (k, k)).copy_from(precision);
            for (m, i) in active() {
                let weight = weight(i, self.a[i] + self.b[i] * u[m]);
                h[(m, m)] += weight * self.b[i] * self.b[i];
                h[(m, k)] = -q_gamma[m];
                h[(k, m)] = -q_gamma[m];
            }
            let mut inactive_rr = 0.0;
            for &i in &inactive {
                let s_i = self.signal_nominal[i];
                inactive_rr += weight(i, r * s_i + self.a[i]) * s_i * s_i;
            }
            h[(k, k)] = gamma_q_gamma + inactive_rr;
            if r.is_finite() && h.iter().all(|v| v.is_finite()) {
                h
            } else {
                DMatrix::from_element(k + 1, k + 1, f64::NAN)
            }
        };
        let mut fit = minimize_objective(Objective {
            names: &self.names,
            bounds: &bounds,
            start: u0,
            held: Vec::new(),
            eval: &eval,
            hessian: Some(&hessian),
            compute_covariance,
        });

        // Back to theta
        let r_hat = fit.point[k];
        for (value, gamma_m) in fit.point.iter_mut().zip(&gamma) {
            *value -= r_hat * gamma_m;
        }
        fit.values = fit.point.clone();
        if compute_covariance && fit.covariance.iter().all(|v| v.is_finite()) {
            let mut jacobian = DMatrix::identity(k + 1, k + 1);
            for (m, gamma_m) in gamma.iter().enumerate() {
                jacobian[(m, k)] = -gamma_m;
            }
            fit.covariance = symmetrised(&(&jacobian * &fit.covariance * jacobian.transpose()));
            fit.errors = diagonal_errors(&fit.covariance);
        }
        fit
    }

    /// Asymptotic CLs upper limits (observed and 5 expected quantiles).
    pub fn limits(&self, cl: f64, prefit_asimov: bool, observed: bool) -> Result<Limits, String> {
        let k = self.n_nuisances();
        let (yields, gobs) = if prefit_asimov {
            (self.a.clone(), vec![0.0; k])
        } else {
            let mut b_fit = self.fit_from(Some(0.0), None, false);
            if !is_minimum(&b_fit) {
                return Err(format!(
                    "Slv{V}Likelihood::limits: background-only fit (r = 0) did not converge ({})",
                    b_fit.message
                ));
            }
            let yields = self.expected(&b_fit.point);
            b_fit.point.truncate(k);
            (yields, b_fit.point)
        };
        let yields = yields.iter().map(|v| v.max(0.0)).collect();
        let asimov = self.with_data(yields, Some(gobs));
        sl_asymptotic_limits(observed.then_some(self), &asimov, cl)
    }

    /// Asymptotic discovery significance ($q_0$, $Z$, $p_0$).
    pub fn significance(&self, expected: bool, expect_signal: f64) -> Result<Significance, String> {
        let zeros = vec![0.0; self.n_nuisances()];
        let asimov = expected.then(|| {
            let yields = (0..self.n_bins())
                .map(|i| (self.a[i] + expect_signal * self.signal_nominal[i]).max(0.0))
                .collect();
            self.with_data(yields, Some(zeros.clone()))
        });
        let mut profile = SlProfile::new(asimov.as_ref().unwrap_or(self), &zeros)?;
        let null = profile.nll_checked(0.0)?;
        let raw_q = (2.0 * (null - profile.min_nll)).max(0.0);
        let q0 = if profile.best_r > 0.0 { raw_q } else { 0.0 };
        let z = q0.sqrt();
        Ok(Significance {
            significance: z,
            q0,
            best_r: profile.best_r,
            pvalue: norm_sf(z),
            uncapped: false,
            null_signal: 0.0,
        })
    }
}

/// What an objective returns where the likelihood is zero or undefined.
fn infeasible(n: usize) -> (f64, Vec<f64>) {
    (f64::INFINITY, vec![0.0; n])
}

fn finite_or_infeasible(nll: f64, grad: Vec<f64>) -> (f64, Vec<f64>) {
    if nll.is_finite() && grad.iter().all(|v| v.is_finite()) {
        (nll, grad)
    } else {
        infeasible(grad.len())
    }
}

// ============================================================================
// CompositeSlLikelihood: L^expt (Model) x L^simpl (Gaussian / SLv1 / SLv2)
// ============================================================================

#[derive(Debug, Clone)]
struct CompiledBlock {
    name: String,
    /// Indices of the shared parameters in the joint vector.
    param_indices: Vec<usize>,
    term: BlockTerm,
}

#[derive(Debug, Clone)]
enum BlockTerm {
    MultivariateGaussian {
        observed: Vec<f64>,
        precision: DMatrix<f64>,
    },
    Slv1(SlBlock<1>),
    Slv2(SlBlock<2>),
}

#[derive(Debug, Clone)]
struct SlBlock<const V: u8> {
    /// Signal yields per unit of each shared parameter.
    signal_templates: Vec<Vec<f64>>,
    likelihood: SlLikelihood<V>,
    /// Index of the first nuisance parameter in the joint vector.
    nuis_offset: usize,
}

impl<const V: u8> SlBlock<V> {
    /// The NLL at `params`, with its gradient added to `grad`. None if it is not finite.
    fn nll_and_add_grad(
        &self,
        param_indices: &[usize],
        params: &[f64],
        grad: &mut [f64],
    ) -> Option<f64> {
        let mut signal = vec![0.0; self.likelihood.n_bins()];
        for (&index, template) in param_indices.iter().zip(&self.signal_templates) {
            for (sum, s_i) in signal.iter_mut().zip(template) {
                *sum += params[index] * s_i;
            }
        }
        let nuis = self.nuis_offset..self.nuis_offset + self.likelihood.n_nuisances();
        let (nll, pull, grad_nuis) = self
            .likelihood
            .nll_and_grad_with_signal(&signal, &params[nuis.clone()])?;
        for (&index, template) in param_indices.iter().zip(&self.signal_templates) {
            let mut slope = 0.0;
            for (pull_i, s_i) in pull.iter().zip(template) {
                slope += pull_i * s_i;
            }
            grad[index] += slope;
        }
        for (sum, slope) in grad[nuis].iter_mut().zip(&grad_nuis) {
            *sum += slope;
        }
        Some(nll)
    }
}

/// Composite likelihood $\mathcal{L}^{\text{expt}} \times \mathcal{L}^{\text{simpl}}$ combining
/// a full [`Model`] with one or more external correlated multivariate-Gaussian, `SLv1`, or `SLv2`
/// blocks sharing named POIs (such as SMEFT Wilson coefficients in `CMS-SMP-24-003`).
///
/// The joint parameter vector lays out `model.names` first, followed by the internal nuisance
/// parameters of each attached `SLv1`/`SLv2` block. Evaluation and optimization use exact
/// analytic gradients across every term.
#[derive(Debug, Clone)]
pub struct CompositeSlLikelihood {
    model: Model,
    blocks: Vec<CompiledBlock>,
    names: Vec<String>,
    initial: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

impl CompositeSlLikelihood {
    /// Start a composite likelihood from a full experimental [`Model`].
    pub fn new(model: Model) -> Self {
        let names = model.names.clone();
        let initial = model.initial.clone();
        let bounds = model.bounds.clone();
        Self {
            model,
            blocks: Vec::new(),
            names,
            initial,
            bounds,
        }
    }

    /// Reference to the underlying full [`Model`].
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// All joint parameter names (`model.names` followed by external SL block nuisances).
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// Joint initial parameter vector.
    pub fn initial(&self) -> &[f64] {
        &self.initial
    }

    /// Joint parameter bounds.
    pub fn bounds(&self) -> &[(f64, f64)] {
        &self.bounds
    }

    /// Number of attached external blocks.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Names of all attached external blocks.
    pub fn block_names(&self) -> Vec<&str> {
        self.blocks.iter().map(|b| b.name.as_str()).collect()
    }

    fn resolve_params(
        &self,
        block_name: &str,
        param_names: &[String],
    ) -> Result<Vec<usize>, String> {
        if param_names.is_empty() {
            return Err(format!(
                "CompositeSlLikelihood block '{block_name}': at least one shared parameter is required"
            ));
        }
        let index = |name: &String| {
            let position = self.model.names.iter().position(|n| n == name);
            position.ok_or_else(|| {
                format!(
                    "CompositeSlLikelihood block '{block_name}': shared parameter '{name}' not found in Model::names"
                )
            })
        };
        param_names.iter().map(index).collect()
    }

    /// Attach a correlated multivariate-Gaussian external constraint block on shared parameters
    /// `param_names` (e.g., SMEFT Wilson coefficients or STXS measurements):
    /// $\Delta\text{NLL} = \frac{1}{2}(\mathbf{p} - \mathbf{p}_{\text{obs}})^\top \Sigma^{-1}(\mathbf{p} - \mathbf{p}_{\text{obs}})$.
    pub fn add_gaussian_block(
        &mut self,
        name: impl Into<String>,
        param_names: Vec<String>,
        observed: Vec<f64>,
        covariance: DMatrix<f64>,
    ) -> Result<&mut Self, String> {
        let name = name.into();
        let d = param_names.len();
        let invalid = |what: String| {
            Err(format!(
                "CompositeSlLikelihood Gaussian block '{name}': {what}"
            ))
        };
        if observed.len() != d {
            return invalid(format!(
                "observed len {} != param_names len {d}",
                observed.len()
            ));
        }
        if covariance.shape() != (d, d) {
            return invalid(format!(
                "covariance shape {:?} != ({d}, {d})",
                covariance.shape()
            ));
        }
        if observed.iter().any(|v| !v.is_finite()) || covariance.iter().any(|v| !v.is_finite()) {
            return invalid("non-finite observed or covariance".into());
        }
        let param_indices = self.resolve_params(&name, &param_names)?;
        let eig = symmetrised(&covariance).symmetric_eigen();
        let (min_ev, max_ev) = eigen_range(&eig);
        if !(max_ev > 0.0 && min_ev > 1e-12 * max_ev) {
            return invalid(format!(
                "covariance must be strictly positive definite (min eigenvalue {min_ev})"
            ));
        }
        self.blocks.push(CompiledBlock {
            name,
            param_indices,
            term: BlockTerm::MultivariateGaussian {
                observed,
                precision: from_eigenmodes(&eig, |eigenvalue| 1.0 / eigenvalue),
            },
        });
        Ok(self)
    }

    /// Attach an external `SLv1` block whose nominal signal template scales linearly with shared
    /// parameter `poi_name` in `Model::names`.
    pub fn add_slv1_block(
        &mut self,
        name: impl Into<String>,
        poi_name: impl Into<String>,
        sl: &SimplifiedLikelihood,
    ) -> Result<&mut Self, String> {
        let templates = vec![sl.signal_nominal.clone()];
        self.add_slv1_multi_poi_block(name, vec![poi_name.into()], templates, sl)
    }

    /// Attach an external `SLv1` block whose signal yield is a linear combination
    /// $s^{\text{eff}}_i = \sum_a p_a s_{a,i}$ over multiple shared parameters `param_names`.
    pub fn add_slv1_multi_poi_block(
        &mut self,
        name: impl Into<String>,
        param_names: Vec<String>,
        signal_templates: Vec<Vec<f64>>,
        sl: &SimplifiedLikelihood,
    ) -> Result<&mut Self, String> {
        let likelihood = Slv1Likelihood::new(sl)?;
        self.add_sl_block(
            name.into(),
            param_names,
            signal_templates,
            likelihood,
            BlockTerm::Slv1,
        )
    }

    /// Attach an external `SLv2` cubic-moment block whose nominal signal template scales linearly
    /// with shared parameter `poi_name` in `Model::names`.
    pub fn add_slv2_block(
        &mut self,
        name: impl Into<String>,
        poi_name: impl Into<String>,
        sl: &SimplifiedLikelihood,
    ) -> Result<&mut Self, String> {
        let templates = vec![sl.signal_nominal.clone()];
        self.add_slv2_multi_poi_block(name, vec![poi_name.into()], templates, sl)
    }

    /// Attach an external `SLv2` cubic-moment block whose signal yield is a linear combination
    /// $s^{\text{eff}}_i = \sum_a p_a s_{a,i}$ over multiple shared parameters `param_names`.
    pub fn add_slv2_multi_poi_block(
        &mut self,
        name: impl Into<String>,
        param_names: Vec<String>,
        signal_templates: Vec<Vec<f64>>,
        sl: &SimplifiedLikelihood,
    ) -> Result<&mut Self, String> {
        let likelihood = Slv2Likelihood::new(sl)?;
        self.add_sl_block(
            name.into(),
            param_names,
            signal_templates,
            likelihood,
            BlockTerm::Slv2,
        )
    }

    fn add_sl_block<const V: u8>(
        &mut self,
        name: String,
        param_names: Vec<String>,
        signal_templates: Vec<Vec<f64>>,
        likelihood: SlLikelihood<V>,
        term: fn(SlBlock<V>) -> BlockTerm,
    ) -> Result<&mut Self, String> {
        let invalid = |what: String| {
            Err(format!(
                "CompositeSlLikelihood SLv{V} block '{name}': {what}"
            ))
        };
        if signal_templates.len() != param_names.len() {
            return invalid(format!(
                "signal_templates len {} != param_names len {}",
                signal_templates.len(),
                param_names.len()
            ));
        }
        for (a, template) in signal_templates.iter().enumerate() {
            if template.len() != likelihood.n_bins() {
                return invalid(format!(
                    "template[{a}] len {} != n_bins {}",
                    template.len(),
                    likelihood.n_bins()
                ));
            }
        }
        let param_indices = self.resolve_params(&name, &param_names)?;
        let nuis_offset = self.names.len();
        for i in 0..likelihood.n_nuisances() {
            self.names.push(format!("{name}__theta_{i}"));
            self.initial.push(0.0);
            self.bounds.push((f64::NEG_INFINITY, f64::INFINITY));
        }
        self.blocks.push(CompiledBlock {
            name,
            param_indices,
            term: term(SlBlock {
                signal_templates,
                likelihood,
                nuis_offset,
            }),
        });
        Ok(self)
    }

    /// Joint negative log-likelihood at `params`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_and_grad(params).0
    }

    /// Joint negative log-likelihood and exact analytic gradient at `params`.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        if params.len() != self.names.len() {
            return infeasible(params.len());
        }
        let (mut nll, mut grad) = self.model.nll_and_grad(&params[..self.model.names.len()]);
        if !nll.is_finite() {
            return infeasible(params.len());
        }
        grad.resize(params.len(), 0.0);

        for block in &self.blocks {
            let indices = &block.param_indices;
            let block_nll = match &block.term {
                BlockTerm::MultivariateGaussian {
                    observed,
                    precision,
                } => {
                    let diff = |a: usize| params[indices[a]] - observed[a];
                    for (a, &index) in indices.iter().enumerate() {
                        let q_a = row_dot(precision, a, (0..indices.len()).map(diff));
                        nll += 0.5 * diff(a) * q_a;
                        grad[index] += q_a;
                    }
                    continue;
                }
                BlockTerm::Slv1(sl) => sl.nll_and_add_grad(indices, params, &mut grad),
                BlockTerm::Slv2(sl) => sl.nll_and_add_grad(indices, params, &mut grad),
            };
            let Some(block_nll) = block_nll else {
                return infeasible(params.len());
            };
            nll += block_nll;
        }
        finite_or_infeasible(nll, grad)
    }

    /// Joint L-BFGS-B + Newton maximum-likelihood fit across the full `Model` and all attached
    /// external simplified-likelihood blocks.
    pub fn fit(&self, fixed: &[(String, f64)], start: Option<&[f64]>) -> Result<FitResult, String> {
        let mut held: Vec<(usize, f64)> = Vec::new();
        for (name, value) in fixed {
            let index = self.names.iter().position(|n| n == name);
            let index = index.ok_or_else(|| format!("cannot fix '{name}': no such parameter"))?;
            held.push((index, *value));
        }
        for &k in self.model.constant.iter() {
            if !held.iter().any(|&(index, _)| index == k) {
                held.push((k, self.initial[k]));
            }
        }
        let start = start.unwrap_or(&self.initial);
        if start.len() != self.names.len() {
            return Err(format!(
                "start vector len {} != parameter count {}",
                start.len(),
                self.names.len()
            ));
        }
        Ok(minimize_objective(Objective {
            names: &self.names,
            bounds: &self.bounds,
            start: start.to_vec(),
            held,
            eval: &|p: &[f64]| self.nll_and_grad(p),
            hessian: None,
            compute_covariance: true,
        }))
    }
}
