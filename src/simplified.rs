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

use std::collections::HashSet;
use std::time::Instant;

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::diagnostics::{full_covariance, jacobian, prior_covariance};
use crate::fit::{hessian_fg, FitResult, Rng};
use crate::lbfgs;
use crate::model::Model;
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
        if self.bin_names.len() != p {
            return Err(format!(
                "SimplifiedLikelihood: bin_names len {} != observed len {p}",
                self.bin_names.len()
            ));
        }
        if self.background.len() != p {
            return Err(format!(
                "SimplifiedLikelihood: background len {} != observed len {p}",
                self.background.len()
            ));
        }
        if self.signal_nominal.len() != p {
            return Err(format!(
                "SimplifiedLikelihood: signal_nominal len {} != observed len {p}",
                self.signal_nominal.len()
            ));
        }
        if self.covariance.nrows() != p || self.covariance.ncols() != p {
            return Err(format!(
                "SimplifiedLikelihood: covariance shape {:?} != ({p}, {p})",
                self.covariance.shape()
            ));
        }
        if let Some(m3) = &self.third_moments {
            if m3.len() != p {
                return Err(format!(
                    "SimplifiedLikelihood: third_moments len {} != observed len {p}",
                    m3.len()
                ));
            }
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
        let p = self.observed.len();
        let cov_rows: Vec<Vec<f64>> = (0..p)
            .map(|r| (0..p).map(|c| self.covariance[(r, c)]).collect())
            .collect();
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
        let obj = v.as_object().ok_or_else(|| {
            "SimplifiedLikelihood::from_json: expected top-level JSON object".to_string()
        })?;
        let obs_val = obj
            .get("observed")
            .or_else(|| obj.get("data"))
            .ok_or_else(|| {
                "SimplifiedLikelihood::from_json: missing 'observed' / 'data'".to_string()
            })?;
        let observed = json_f64_vec(obs_val, "observed")?;
        let p = observed.len();

        let bkg_val = obj
            .get("background")
            .or_else(|| obj.get("backgrounds"))
            .or_else(|| obj.get("overall_total_M1"))
            .ok_or_else(|| {
                "SimplifiedLikelihood::from_json: missing 'background' / 'backgrounds'".to_string()
            })?;
        let background = json_f64_vec(bkg_val, "background")?;

        let cov_val = obj
            .get("covariance")
            .or_else(|| obj.get("overall_total_covar"))
            .or_else(|| obj.get("cov"))
            .ok_or_else(|| {
                "SimplifiedLikelihood::from_json: missing 'covariance' / 'overall_total_covar'"
                    .to_string()
            })?;
        let covariance = json_f64_matrix(cov_val, p, "covariance")?;

        let third_moments = match obj
            .get("third_moments")
            .or_else(|| obj.get("overall_total_M3"))
            .or_else(|| obj.get("third_moment"))
        {
            Some(Value::Null) | None => None,
            Some(m3v) => Some(json_f64_vec(m3v, "third_moments")?),
        };

        let signal_nominal = match obj
            .get("signal_nominal")
            .or_else(|| obj.get("signal"))
            .or_else(|| obj.get("signal_yields"))
        {
            Some(sv) => json_f64_vec(sv, "signal_nominal")?,
            None => vec![0.0; p],
        };

        let bin_names = match obj.get("bin_names").and_then(Value::as_array) {
            Some(arr) => arr
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    x.as_str()
                        .map(ToString::to_string)
                        .unwrap_or_else(|| format!("bin_{i}"))
                })
                .collect(),
            None => (0..p).map(|i| format!("bin_{i}")).collect(),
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
    let arr = val
        .as_array()
        .ok_or_else(|| format!("{ctx}: expected JSON array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let v = item
            .as_f64()
            .ok_or_else(|| format!("{ctx}[{i}]: expected finite number"))?;
        out.push(v);
    }
    Ok(out)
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
        if other.n == 0 {
            return;
        }
        if self.n == 0 {
            self.n = other.n;
            self.mean = other.mean.clone();
            self.s2 = other.s2.clone();
            self.s3 = other.s3.clone();
            self.truncated_toys = other.truncated_toys;
            self.rejected_draws = other.rejected_draws;
            self.capped_clamps = other.capped_clamps;
            return;
        }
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
}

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

fn extract_simplified_internal(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    target_bins: &[usize],
    prefit: bool,
    n_toys: usize,
    seed: u64,
) -> Result<SimplifiedLikelihood, String> {
    let nb_all = model.bins.len();
    let nb = target_bins.len();
    let mut bin_to_out = vec![None; nb_all];
    for (out_i, &b) in target_bins.iter().enumerate() {
        bin_to_out[b] = Some(out_i);
    }

    // Nominal signal at r = 1 with central nuisances
    let poi_idx = model.primary_poi();
    let mut point_r1 = params.to_vec();
    point_r1[poi_idx] = 1.0;
    let yields_r1 = model.cell_yields(&point_r1);
    let mut signal_nominal = vec![0.0; nb];
    for (c, &y) in yields_r1.iter().enumerate() {
        if model.is_signal[c] {
            if let Some(out_i) = bin_to_out[model.cell_bin[c]] {
                signal_nominal[out_i] += y;
            }
        }
    }

    // Central background yields + pre-fit/masked BB-lite shift (never touching target bin n_obs!)
    let nu_all = model.cell_yields(params);
    let coeffs = model.cell_coeffs(params);
    let t_bb = model.mc_error(&coeffs);
    let x_bb: Vec<f64> = (0..nb_all)
        .map(|b| {
            if !model.bb[b] {
                0.0
            } else if let Some(val) = model.bb_frozen[b] {
                val
            } else {
                model.bb_gobs[b]
            }
        })
        .collect();
    let shift: Vec<f64> = (0..nb_all).map(|b| t_bb[b] * x_bb[b]).collect();

    let bkg_share: Vec<f64> = {
        let mut s = vec![0.0; nb_all];
        for (c, &coeff_c) in coeffs.iter().enumerate() {
            if !model.is_signal[c] {
                let b = model.cell_bin[c];
                if model.bb[b] && t_bb[b] > 0.0 {
                    s[b] += (model.rel_err[c] * coeff_c / t_bb[b]).powi(2);
                }
            }
        }
        s
    };

    let mut bkg_central = vec![0.0; nb];
    for (c, &y) in nu_all.iter().enumerate() {
        if !model.is_signal[c] {
            if let Some(out_i) = bin_to_out[model.cell_bin[c]] {
                bkg_central[out_i] += y;
            }
        }
    }
    for (out_i, &b) in target_bins.iter().enumerate() {
        bkg_central[out_i] += bkg_share[b] * shift[b];
    }

    // For both pre-fit bins and masked SR bins, the BB-lite parameter is NOT constrained by target n_obs:
    // its prior width is 1.0 (0.0 if frozen or no autoMCStats).
    let s_x: Vec<f64> = target_bins
        .iter()
        .map(|&b| {
            if !model.bb[b] || model.bb_frozen[b].is_some() {
                0.0
            } else {
                1.0
            }
        })
        .collect();

    let out_bin_names: Vec<String> = target_bins.iter().map(|&b| model.bins[b].clone()).collect();
    let out_observed: Vec<f64> = target_bins.iter().map(|&b| model.n_obs[b]).collect();

    // Linear propagation path when n_toys == 0
    if n_toys == 0 {
        let j = jacobian(model, params);
        let mut jb = DMatrix::zeros(nb, model.names.len());
        for c in 0..model.cells.len() {
            if !model.is_signal[c] {
                if let Some(out_i) = bin_to_out[model.cell_bin[c]] {
                    let mut row = jb.row_mut(out_i);
                    row += j.row(c);
                }
            }
        }
        let mut bkg_cov = &jb * cov * jb.transpose();
        for (out_i, &b) in target_bins.iter().enumerate() {
            let mc_var = (bkg_share[b] * t_bb[b] * s_x[out_i]).powi(2);
            bkg_cov[(out_i, out_i)] += mc_var;
        }
        bkg_cov = (&bkg_cov + bkg_cov.transpose()) * 0.5;
        return Ok(SimplifiedLikelihood {
            bin_names: out_bin_names,
            observed: out_observed,
            background: bkg_central,
            covariance: bkg_cov,
            third_moments: None,
            signal_nominal,
        });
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

    // Build Cholesky / PSD square-root factor of free parameter covariance
    let free: Vec<usize> = (0..cov.nrows())
        .filter(|&k| cov[(k, k)].is_finite() && cov[(k, k)] > 0.0)
        .collect();
    let (factor, is_lower) = if free.is_empty() {
        (DMatrix::zeros(0, 0), true)
    } else {
        let sub = DMatrix::from_fn(free.len(), free.len(), |r, c| {
            0.5 * (cov[(free[r], free[c])] + cov[(free[c], free[r])])
                + if r == c { 1e-14 } else { 0.0 }
        });
        if let Some(chol) = sub.clone().cholesky() {
            (chol.l(), true)
        } else {
            let eig = sub.symmetric_eigen();
            let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let min_ev = eig
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            if min_ev < -1e-6 * max_ev.max(1.0) {
                return Err(
                    "extract_simplified_likelihood: parameter covariance is not positive semi-definite"
                        .into(),
                );
            }
            let m = free.len();
            let mut fmat = DMatrix::zeros(m, m);
            for c in 0..m {
                let s = eig.eigenvalues[c].max(0.0).sqrt();
                for r in 0..m {
                    fmat[(r, c)] = eig.eigenvectors[(r, c)] * s;
                }
            }
            (fmat, false)
        }
    };

    // Pre-fit non-Gaussian priors: Gamma(gobs + 1) for Poisson/gmN, Uniform(lo, hi) for flat lnU,
    // and bifurcated Gaussian for asymmetric `param` constraints.
    let gamma_drawn: Vec<usize> = if prefit {
        free.iter()
            .copied()
            .filter(|k| model.poisson.contains(k))
            .collect()
    } else {
        Vec::new()
    };
    let flat_drawn: Vec<usize> = if prefit {
        free.iter().copied().filter(|&k| model.is_flat(k)).collect()
    } else {
        Vec::new()
    };
    let asym_drawn: Vec<(usize, f64, f64, f64)> = if prefit {
        model
            .constraints
            .iter()
            .filter(|c| c.is_asymmetric() && free.contains(&c.index))
            .map(|c| (c.index, model.gobs[c.index], c.sigma_down, c.sigma_up))
            .collect()
    } else {
        Vec::new()
    };

    let any_bb = target_bins.iter().any(|&b| model.bb[b]);

    // Partition purely multivariate-Gaussian rows vs parameters drawn from Gamma / flat / bifurcated priors
    let non_gauss_set: HashSet<usize> = gamma_drawn
        .iter()
        .copied()
        .chain(flat_drawn.iter().copied())
        .chain(asym_drawn.iter().map(|&(k, _, _, _)| k))
        .collect();
    let gauss_rows: Vec<(usize, usize)> = free
        .iter()
        .enumerate()
        .filter(|&(_, k)| !non_gauss_set.contains(k))
        .map(|(r, &k)| (r, k))
        .collect();
    let any_bounded_gauss = gauss_rows.iter().any(|&(_, k)| {
        let (lo, hi) = model.bounds[k];
        (lo.is_finite() || hi.is_finite()) && lo < hi
    });

    // Maximum rejection-sampling attempts before falling back to clamping (`PHYS-21`).
    const MAX_REJECT_ATTEMPTS: usize = 256;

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
                let mut toy_had_rejection = false;

                // 1. Correlated multivariate Gaussian nuisance draws (rejection-sampled to bounds, `PHYS-21`)
                if !gauss_rows.is_empty() {
                    if !any_bounded_gauss {
                        for zi in &mut z {
                            *zi = rng.normal(0.0, 1.0);
                        }
                        for &(r, k) in &gauss_rows {
                            let dev = if is_lower {
                                (0..=r).map(|c| factor[(r, c)] * z[c]).sum::<f64>()
                            } else {
                                (0..free.len()).map(|c| factor[(r, c)] * z[c]).sum::<f64>()
                            };
                            let (lo, hi) = model.bounds[k];
                            p[k] = if lo >= hi { lo } else { params[k] + dev };
                        }
                    } else {
                        let mut accepted = false;
                        for attempt in 0..MAX_REJECT_ATTEMPTS {
                            for zi in &mut z {
                                *zi = rng.normal(0.0, 1.0);
                            }
                            let mut in_bounds = true;
                            for &(r, k) in &gauss_rows {
                                let dev = if is_lower {
                                    (0..=r).map(|c| factor[(r, c)] * z[c]).sum::<f64>()
                                } else {
                                    (0..free.len()).map(|c| factor[(r, c)] * z[c]).sum::<f64>()
                                };
                                let (lo, hi) = model.bounds[k];
                                if lo >= hi {
                                    p[k] = lo;
                                } else {
                                    let cand = params[k] + dev;
                                    if cand < lo || cand > hi {
                                        in_bounds = false;
                                    }
                                    p[k] = cand;
                                }
                            }
                            if in_bounds {
                                if attempt > 0 {
                                    toy_had_rejection = true;
                                    batch.rejected_draws += attempt;
                                }
                                accepted = true;
                                break;
                            }
                        }
                        if !accepted {
                            toy_had_rejection = true;
                            batch.rejected_draws += MAX_REJECT_ATTEMPTS;
                            batch.capped_clamps += 1;
                            for &(_, k) in &gauss_rows {
                                let (lo, hi) = model.bounds[k];
                                p[k] = p[k].clamp(lo, hi);
                            }
                        }
                    }
                }

                // 2. Gamma (gmN / Poisson) nuisance draws (rejection-sampled to bounds, `PHYS-21`)
                if !gamma_drawn.is_empty() {
                    let mut grng = Rng::new(stream ^ 0x5851_F42D_4C95_7F2D);
                    for &k in &gamma_drawn {
                        let (lo, hi) = model.bounds[k];
                        if lo >= hi {
                            p[k] = lo;
                            continue;
                        }
                        let mut accepted = false;
                        let mut last = params[k];
                        for attempt in 0..MAX_REJECT_ATTEMPTS {
                            let draw = grng.gamma(model.gobs[k] + 1.0);
                            last = draw;
                            if draw >= lo && draw <= hi {
                                if attempt > 0 {
                                    toy_had_rejection = true;
                                    batch.rejected_draws += attempt;
                                }
                                p[k] = draw;
                                accepted = true;
                                break;
                            }
                        }
                        if !accepted {
                            toy_had_rejection = true;
                            batch.rejected_draws += MAX_REJECT_ATTEMPTS;
                            batch.capped_clamps += 1;
                            p[k] = last.clamp(lo, hi);
                        }
                    }
                }

                // 3. Uniform flat lnU draws (inherently inside [lo, hi])
                if !flat_drawn.is_empty() {
                    let mut frng = Rng::new(stream ^ 0x2545_F491_4F6C_DD1D);
                    for &k in &flat_drawn {
                        let (lo, hi) = model.bounds[k];
                        if lo.is_finite() && hi.is_finite() {
                            p[k] = lo + (hi - lo) * frng.uniform();
                        }
                    }
                }

                // 4. Bifurcated Gaussian asymmetric param draws (rejection-sampled to bounds, `PHYS-21`)
                if !asym_drawn.is_empty() {
                    let mut arng = Rng::new(stream ^ 0x9E37_79B9_7F4A_7C15);
                    for &(k, mean, sd, su) in &asym_drawn {
                        let (lo, hi) = model.bounds[k];
                        if lo >= hi {
                            p[k] = lo;
                            continue;
                        }
                        let p_left = sd / (sd + su);
                        let mut accepted = false;
                        let mut last = mean;
                        for attempt in 0..MAX_REJECT_ATTEMPTS {
                            let mag = arng.normal(0.0, 1.0).abs();
                            let draw = if arng.uniform() < p_left {
                                mean - sd * mag
                            } else {
                                mean + su * mag
                            };
                            last = draw;
                            if draw >= lo && draw <= hi {
                                if attempt > 0 {
                                    toy_had_rejection = true;
                                    batch.rejected_draws += attempt;
                                }
                                p[k] = draw;
                                accepted = true;
                                break;
                            }
                        }
                        if !accepted {
                            toy_had_rejection = true;
                            batch.rejected_draws += MAX_REJECT_ATTEMPTS;
                            batch.capped_clamps += 1;
                            p[k] = last.clamp(lo, hi);
                        }
                    }
                }

                if toy_had_rejection {
                    batch.truncated_toys += 1;
                }

                let nt = model.cell_yields(&p);
                bkg_toy.fill(0.0);
                for (c, &y) in nt.iter().enumerate() {
                    if !model.is_signal[c] {
                        if let Some(out_i) = bin_to_out[model.cell_bin[c]] {
                            bkg_toy[out_i] += y;
                        }
                    }
                }

                if any_bb {
                    let ct = model.cell_coeffs(&p);
                    let tt = model.mc_error(&ct);
                    let mut bkg_share_t = vec![0.0; nb];
                    for (c, &ct_c) in ct.iter().enumerate() {
                        if !model.is_signal[c] {
                            let b = model.cell_bin[c];
                            if let Some(out_i) = bin_to_out[b] {
                                if model.bb[b] && tt[b] > 0.0 {
                                    bkg_share_t[out_i] += (model.rel_err[c] * ct_c / tt[b]).powi(2);
                                }
                            }
                        }
                    }
                    for (out_i, &b) in target_bins.iter().enumerate() {
                        if model.bb[b] && tt[b] > 0.0 {
                            let zb = rng.normal(0.0, 1.0) * s_x[out_i];
                            let shift_b = tt[b] * (x_bb[b] + zb);
                            bkg_toy[out_i] += bkg_share_t[out_i] * shift_b;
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
    let mut bkg_cov = &total.s2 * inv_n;
    bkg_cov = (&bkg_cov + bkg_cov.transpose()) * 0.5;
    let m3: Vec<f64> = total.s3.iter().map(|&v| v * inv_n).collect();

    Ok(SimplifiedLikelihood {
        bin_names: out_bin_names,
        observed: out_observed,
        background: total.mean,
        covariance: bkg_cov,
        third_moments: Some(m3),
        signal_nominal,
    })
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

fn submatrix(h: &DMatrix<f64>, keep: &[bool]) -> DMatrix<f64> {
    let idx: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
    DMatrix::from_fn(idx.len(), idx.len(), |r, c| h[(idx[r], idx[c])])
}

fn solve_damped_spd_step(h_move: &DMatrix<f64>, g_move: &DVector<f64>) -> Option<DVector<f64>> {
    let m = h_move.nrows();
    if m == 0 {
        return Some(DVector::zeros(0));
    }
    let h_sym = (h_move + h_move.transpose()) * 0.5;
    let scale = (0..m).map(|i| h_sym[(i, i)].abs()).fold(1.0_f64, f64::max);
    let mut lambda = 1e-6 * scale;
    for _ in 0..16 {
        let mut h_reg = h_sym.clone();
        for i in 0..m {
            h_reg[(i, i)] += lambda;
        }
        if let Some(chol) = h_reg.cholesky() {
            let step = chol.solve(g_move);
            if step.iter().all(|v| v.is_finite()) && g_move.dot(&step) > 0.0 {
                return Some(step);
            }
        }
        lambda *= 10.0;
    }
    // Eigenvalue floor fallback for strongly indefinite Hessians.
    let eig = h_sym.symmetric_eigen();
    let floor = 1e-4 * scale;
    let mut step = DVector::zeros(m);
    for k in 0..m {
        let lam = eig.eigenvalues[k];
        if !lam.is_finite() {
            return None;
        }
        let v = eig.eigenvectors.column(k);
        let coeff = v.dot(g_move) / lam.max(floor);
        step += v * coeff;
    }
    if step.iter().all(|v| v.is_finite()) && g_move.dot(&step) > 0.0 {
        Some(step)
    } else {
        None
    }
}

/// Thread-safe analytic Hessian callback for simplified-likelihood Newton refinement (`PHYS-25`).
type HessianFn<'a> = dyn Fn(&[f64]) -> DMatrix<f64> + Sync + 'a;

/// Minimize a smooth bounded objective `(nll, grad)` with L-BFGS-B + Newton refinement and
/// optional exact analytic Hessian / covariance computation, producing a standard [`FitResult`].
#[allow(clippy::too_many_arguments)]
fn minimize_objective<F>(
    all_names: &[String],
    initial: &[f64],
    all_bounds: &[(f64, f64)],
    constant: &[usize],
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    compute_covariance: bool,
    eval_fg: &F,
    eval_h: Option<&HessianFn<'_>>,
) -> Result<FitResult, String>
where
    F: Fn(&[f64]) -> (f64, Vec<f64>) + Sync,
{
    let t0 = Instant::now();
    let mut held: Vec<(usize, f64)> = Vec::with_capacity(fixed.len() + constant.len());
    for (name, val) in fixed {
        let idx = all_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("cannot fix '{name}': no such parameter"))?;
        held.push((idx, *val));
    }
    for &k in constant {
        if !held.iter().any(|&(idx, _)| idx == k) {
            held.push((k, initial[k]));
        }
    }

    let mut full = match start {
        Some(s) => {
            if s.len() != all_names.len() {
                return Err(format!(
                    "start vector len {} != parameter count {}",
                    s.len(),
                    all_names.len()
                ));
            }
            s.to_vec()
        }
        None => initial.to_vec(),
    };
    for &(idx, val) in &held {
        full[idx] = val;
    }

    let free: Vec<usize> = (0..all_names.len())
        .filter(|i| !held.iter().any(|&(idx, _)| idx == *i))
        .collect();
    let names: Vec<String> = free.iter().map(|&i| all_names[i].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| all_bounds[i]).collect();
    let free_is_identity =
        free.len() == all_names.len() && free.iter().enumerate().all(|(k, &i)| k == i);

    let expand = |x: &[f64]| {
        if free_is_identity {
            return x.to_vec();
        }
        let mut p = full.clone();
        for (k, &i) in free.iter().enumerate() {
            p[i] = x[k];
        }
        p
    };
    let fg = |x: &[f64]| {
        let (v, gr) = if free_is_identity {
            eval_fg(x)
        } else {
            eval_fg(&expand(x))
        };
        if free_is_identity {
            (v, gr)
        } else {
            (v, free.iter().map(|&i| gr[i]).collect::<Vec<f64>>())
        }
    };
    let eval_free_hessian = |x: &[f64]| -> DMatrix<f64> {
        if let Some(eh) = eval_h {
            let h_full = if free_is_identity {
                eh(x)
            } else {
                eh(&expand(x))
            };
            if free_is_identity {
                h_full
            } else {
                let m = free.len();
                DMatrix::from_fn(m, m, |r, c| h_full[(free[r], free[c])])
            }
        } else {
            hessian_fg(&fg, x, 1e-5, Some(&bounds))
        }
    };

    let x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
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
            hessian_method: crate::fit::HessianMethod::FdStraddle,
            kink_sites: Vec::new(),
        });
    }

    let res = lbfgs::minimize(
        &mut |x: &[f64]| fg(x),
        &x0,
        &bounds,
        &lbfgs::Options::default(),
    );
    let mut x = res.x;
    let n = x.len();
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

    let tolerance = 1e-18;
    let g_tol = 1e-11;
    let max_newton = 40;
    let mut edm = f64::INFINITY;
    let mut h = DMatrix::zeros(n, n);
    let mut h_valid_at_x = false;
    let mut free_is_spd_at_x = false;
    let free_grad_norm = |xv: &[f64], gv: &[f64]| -> f64 {
        let held = held_at_bound(xv, gv, &bounds);
        (0..n)
            .filter(|&i| !held[i])
            .map(|i| gv[i].abs())
            .fold(0.0_f64, f64::max)
    };
    let (mut f_cur, mut g_cur) = fg(&x);
    if f_cur.is_finite() {
        for _ in 0..max_newton {
            if !f_cur.is_finite() || g_cur.iter().any(|c| !c.is_finite()) {
                break;
            }
            let f_old = f_cur;
            let g_old_norm = free_grad_norm(&x, &g_cur);
            h = eval_free_hessian(&x);
            h_valid_at_x = true;
            if !h.iter().all(|v| v.is_finite()) {
                free_is_spd_at_x = false;
                break;
            }
            let is_held = held_at_bound(&x, &g_cur, &bounds);
            let moving: Vec<usize> = (0..n).filter(|&i| !is_held[i]).collect();
            if moving.is_empty() {
                edm = 0.0;
                free_is_spd_at_x = true;
                break;
            }
            let g_move = DVector::from_fn(moving.len(), |r, _| g_cur[moving[r]]);
            let h_move = if moving.len() == n {
                h.clone()
            } else {
                let keep: Vec<bool> = is_held.iter().map(|b| !b).collect();
                submatrix(&h, &keep)
            };
            let (step_move, is_spd) = if let Some(chol) = h_move.clone().cholesky() {
                let step = chol.solve(&g_move);
                if step.iter().all(|v| v.is_finite()) {
                    (step, true)
                } else {
                    let Some(s) = solve_damped_spd_step(&h_move, &g_move) else {
                        free_is_spd_at_x = false;
                        break;
                    };
                    (s, false)
                }
            } else {
                let Some(s) = solve_damped_spd_step(&h_move, &g_move) else {
                    free_is_spd_at_x = false;
                    break;
                };
                (s, false)
            };
            free_is_spd_at_x = is_spd;
            if is_spd {
                edm = 0.5 * g_move.dot(&step_move);
                if edm.is_finite() && edm >= 0.0 && edm < tolerance && g_old_norm < g_tol {
                    break;
                }
            } else {
                edm = f64::INFINITY;
                if g_old_norm < g_tol {
                    break;
                }
            }
            let mut step = vec![0.0; n];
            for (r, &i) in moving.iter().enumerate() {
                step[i] = step_move[r];
            }
            let f_slack = 1e-12 * f_old.abs().max(1.0);
            let mut scale = 1.0;
            let mut cand = clip((0..n).map(|i| x[i] - step[i]).collect());
            let (mut f_new, mut g_new) = fg(&cand);
            let mut accepted = f_new.is_finite()
                && (f_new <= f_old
                    || (f_new <= f_old + f_slack && free_grad_norm(&cand, &g_new) < g_old_norm));
            while !accepted && scale > 1e-4 {
                scale *= 0.5;
                cand = clip((0..n).map(|i| x[i] - scale * step[i]).collect());
                (f_new, g_new) = fg(&cand);
                accepted = f_new.is_finite()
                    && (f_new <= f_old
                        || (f_new <= f_old + f_slack
                            && free_grad_norm(&cand, &g_new) < g_old_norm));
            }
            if accepted {
                x = cand;
                f_cur = f_new;
                g_cur = g_new;
                h_valid_at_x = false;
                free_is_spd_at_x = false;
            } else {
                break;
            }
        }
    }

    let nll = f_cur;
    let final_grad = g_cur;
    if nll.is_finite() && !h_valid_at_x {
        h = eval_free_hessian(&x);
        if h.iter().all(|v| v.is_finite()) {
            let is_held = held_at_bound(&x, &final_grad, &bounds);
            let moving: Vec<usize> = (0..n).filter(|&i| !is_held[i]).collect();
            if moving.is_empty() {
                edm = 0.0;
                free_is_spd_at_x = true;
            } else {
                let g_move = DVector::from_fn(moving.len(), |r, _| final_grad[moving[r]]);
                let h_move = if moving.len() == n {
                    h.clone()
                } else {
                    let keep: Vec<bool> = is_held.iter().map(|b| !b).collect();
                    submatrix(&h, &keep)
                };
                if let Some(chol) = h_move.cholesky() {
                    let step_move = chol.solve(&g_move);
                    if step_move.iter().all(|v| v.is_finite()) {
                        edm = 0.5 * g_move.dot(&step_move);
                        free_is_spd_at_x = true;
                    } else {
                        free_is_spd_at_x = false;
                    }
                } else {
                    free_is_spd_at_x = false;
                }
            }
        } else {
            free_is_spd_at_x = false;
        }
    }

    let h_finite = nll.is_finite() && h.iter().all(|v| v.is_finite());
    let is_held = held_at_bound(&x, &final_grad, &bounds);
    let at_bound: Vec<String> = if h_finite {
        (0..n)
            .filter(|&i| is_held[i])
            .map(|i| names[i].clone())
            .collect()
    } else {
        Vec::new()
    };

    let (eigenvalues, eigenvectors, covariance, errors, positive, free_smallest) =
        if !compute_covariance {
            // Fast covariance-free profile mode (`PHYS-25`): skip O(n^3) eigendecomposition and
            // matrix inversion; Cholesky SPD check `free_is_spd_at_x` is exact for positive
            // definiteness of symmetric `h_move`.
            let pos = h_finite && free_is_spd_at_x;
            (
                Vec::new(),
                DMatrix::zeros(0, 0),
                DMatrix::zeros(0, 0),
                vec![f64::NAN; n],
                pos,
                if pos { 1.0 } else { f64::NAN },
            )
        } else if h_finite {
            let eigen = h.clone().symmetric_eigen();
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
            let eigenvalues: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
            let eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);
            let smallest = eigenvalues.first().copied().unwrap_or(f64::NAN);
            let free_smallest = if is_held.iter().all(|&b| b) {
                1.0
            } else if is_held.iter().all(|&b| !b) {
                smallest
            } else {
                submatrix(&h, &is_held.iter().map(|b| !b).collect::<Vec<_>>())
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
            };
            let covariance = if smallest > 0.0 {
                let inv_opt = h
                    .clone()
                    .cholesky()
                    .map(|c| c.inverse())
                    .or_else(|| h.try_inverse());
                inv_opt.unwrap_or_else(|| DMatrix::from_element(n, n, f64::NAN))
            } else {
                DMatrix::from_element(n, n, f64::NAN)
            };
            let errors: Vec<f64> = (0..n)
                .map(|i| {
                    let v = covariance[(i, i)];
                    if v.is_finite() && v >= 0.0 {
                        v.sqrt()
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            (
                eigenvalues,
                eigenvectors,
                covariance,
                errors,
                free_smallest > 0.0,
                free_smallest,
            )
        } else {
            (
                vec![f64::NAN; n],
                DMatrix::from_element(n, n, f64::NAN),
                DMatrix::from_element(n, n, f64::NAN),
                vec![f64::NAN; n],
                false,
                f64::NAN,
            )
        };

    let converged = nll.is_finite() && edm.is_finite() && edm < 1e-4 && positive;
    let message = if converged {
        if at_bound.is_empty() {
            "converged".into()
        } else {
            format!("converged (at bound: {})", at_bound.join(", "))
        }
    } else if !nll.is_finite() {
        "NLL is not finite".into()
    } else if !positive {
        if free_smallest.is_finite() {
            format!(
                "Hessian not positive definite (smallest eigenvalue {})",
                g(free_smallest, 3)
            )
        } else {
            "Hessian not positive definite".into()
        }
    } else {
        format!("EDM {} above tolerance", g(edm, 3))
    };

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
        seconds: t0.elapsed().as_secs_f64(),
        eigenvalues,
        eigenvectors,
        warnings: Vec::new(),
        point,
        at_bound,
        hessian_method: if eval_h.is_some() {
            crate::fit::HessianMethod::Exact
        } else {
            crate::fit::HessianMethod::FdStraddle
        },
        kink_sites: Vec::new(),
    })
}

/// Generic 1D POI profile cache for asymptotic CLs limits and significance on SLv1/SLv2.
struct SlProfile<'a, F>
where
    F: Fn(Option<f64>, Option<&[f64]>) -> Result<FitResult, String> + 'a,
{
    fit_fn: &'a F,
    is_convex: bool,
    best_r: f64,
    min_nll: f64,
    best_point: Vec<f64>,
    /// Cached converged solutions `(r, nll, point)`.
    solutions: Vec<(f64, f64, Vec<f64>)>,
    last_error: Option<String>,
}

impl<'a, F> SlProfile<'a, F>
where
    F: Fn(Option<f64>, Option<&[f64]>) -> Result<FitResult, String> + 'a,
{
    fn new(
        fit_fn: &'a F,
        poi_idx: usize,
        init_r0: &[f64],
        is_convex: bool,
    ) -> Result<Self, String> {
        let mut best = fit_fn(None, None)?;
        if !is_convex || !best.converged || !best.nll.is_finite() {
            let alt = fit_fn(None, Some(init_r0))?;
            let alt_better = (alt.converged && !best.converged)
                || (alt.converged == best.converged
                    && alt.nll.is_finite()
                    && (!best.nll.is_finite() || alt.nll < best.nll));
            if alt_better {
                best = alt;
            }
        }
        // `PHYS-17`: Refuse to construct a profile / emit limits from a non-converged fit.
        if !best.converged || !best.nll.is_finite() {
            return Err(format!(
                "simplified likelihood profile: unconstrained fit did not converge ({})",
                best.message
            ));
        }
        let best_r = best.point[poi_idx];
        let min_nll = best.nll;
        let best_point = best.point.clone();
        Ok(Self {
            fit_fn,
            is_convex,
            best_r,
            min_nll,
            best_point: best_point.clone(),
            solutions: vec![(best_r, min_nll, best_point)],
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
        let mut res = (self.fit_fn)(Some(r), Some(&self.solutions[near].2))?;
        let prefer = |cand: &FitResult, cur: &FitResult| -> bool {
            (cand.converged && !cur.converged)
                || (cand.converged == cur.converged
                    && cand.nll.is_finite()
                    && (!cur.nll.is_finite() || cand.nll < cur.nll))
        };
        if (!self.is_convex || !res.converged || !res.nll.is_finite())
            && self.solutions[near].0 != self.best_r
        {
            if let Ok(alt) = (self.fit_fn)(Some(r), Some(&self.best_point)) {
                if prefer(&alt, &res) {
                    res = alt;
                }
            }
        }
        if !res.converged || !res.nll.is_finite() {
            if let Ok(fresh) = (self.fit_fn)(Some(r), None) {
                if prefer(&fresh, &res) {
                    res = fresh;
                }
            }
        }
        if !res.converged || !res.nll.is_finite() {
            let msg = format!(
                "simplified likelihood profile: conditional fit at r = {} did not converge ({})",
                g(r, 6),
                res.message
            );
            self.last_error = Some(msg.clone());
            return Err(msg);
        }
        let nll = res.nll;
        match self.solutions.iter_mut().find(|(x, _, _)| *x == r) {
            Some(entry) => {
                entry.1 = nll;
                entry.2 = res.point;
            }
            None => self.solutions.push((r, nll, res.point)),
        }
        Ok(nll)
    }

    fn nll(&mut self, r: f64) -> f64 {
        self.nll_checked(r).unwrap_or(f64::NAN)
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

#[allow(clippy::too_many_arguments)]
fn sl_asymptotic_limits<FD, FA>(
    cl: f64,
    observed: bool,
    is_convex: bool,
    poi_idx: usize,
    init_r0_data: &[f64],
    init_r0_asimov: &[f64],
    fit_data: &FD,
    fit_asimov: &FA,
) -> Result<Limits, String>
where
    FD: Fn(Option<f64>, Option<&[f64]>) -> Result<FitResult, String>,
    FA: Fn(Option<f64>, Option<&[f64]>) -> Result<FitResult, String>,
{
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("limits: confidence level {cl} must lie in (0, 1)"));
    }
    let alpha = 1.0 - cl;
    let mut pa = SlProfile::new(fit_asimov, poi_idx, init_r0_asimov, is_convex)?;
    let pa_best_r = pa.best_r;
    let mut expected = [f64::NAN; 5];
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let s_q = norm_ppf(p) + norm_isf(alpha * p);
        let target = s_q * s_q;
        let start = if i > 2 && expected[2].is_finite() {
            expected[2]
        } else {
            1.0
        };
        let lim = {
            let mut f = |r: f64| target - pa.q(r);
            match bracket_above(&mut f, 0.0, start.max(1e-3)) {
                Ok(hi) => match brentq(&mut f, 0.0, hi, 1e-9, 1e-7, 100) {
                    Ok(v) => Ok(v),
                    Err(_) if pa_best_r > 0.0 => {
                        let hi2 = if hi > pa_best_r {
                            Ok(hi)
                        } else {
                            bracket_above(&mut f, pa_best_r, pa_best_r.max(1e-3))
                        };
                        hi2.and_then(|h| brentq(&mut f, pa_best_r, h, 1e-9, 1e-7, 100))
                    }
                    Err(e) => Err(e),
                },
                Err(e) => Err(e),
            }
        }
        .map_err(|e| pa.last_error.clone().unwrap_or(e))?;
        pa.nll_checked(lim)?;
        expected[i] = lim;
    }

    let obs = if observed {
        let mut pd = SlProfile::new(fit_data, poi_idx, init_r0_data, is_convex)?;
        let scale = if expected[2].is_finite() && expected[2] > 0.0 {
            expected[2]
        } else {
            1.0
        };
        let lo = pd.best_r.max(0.0) + 1e-4 * scale;
        let obs_lim = {
            let mut f = |r: f64| -> f64 {
                let qmu = if r < pd.best_r { 0.0 } else { pd.q(r) };
                let qa = pa.q(r);
                if !qmu.is_finite() || !qa.is_finite() {
                    return f64::NAN;
                }
                let (pmu, one_minus_pb) = if qmu > qa && qa > 0.0 {
                    let mos = qa.sqrt();
                    (
                        norm_sf((qmu + qa) / (2.0 * mos)),
                        norm_sf((qmu - qa) / (2.0 * mos)),
                    )
                } else {
                    (norm_sf(qmu.sqrt()), norm_cdf(qa.sqrt() - qmu.sqrt()))
                };
                let cls = if one_minus_pb > 0.0 {
                    pmu / one_minus_pb
                } else {
                    0.0
                };
                cls - alpha
            };
            bracket_above(&mut f, lo, scale.max(lo.abs()).max(1e-3))
                .and_then(|hi| brentq(&mut f, lo, hi, 1e-9, 1e-7, 100))
        }
        .map_err(|e| {
            pd.last_error
                .clone()
                .or_else(|| pa.last_error.clone())
                .unwrap_or(e)
        })?;
        pd.nll_checked(obs_lim)?;
        pa.nll_checked(obs_lim)?;
        Some(obs_lim)
    } else {
        None
    };

    Ok(Limits {
        expected,
        observed: obs,
    })
}

fn sl_significance<F>(
    poi_idx: usize,
    init_r0: &[f64],
    is_convex: bool,
    fit_fn: &F,
) -> Result<Significance, String>
where
    F: Fn(Option<f64>, Option<&[f64]>) -> Result<FitResult, String>,
{
    let mut prof = SlProfile::new(fit_fn, poi_idx, init_r0, is_convex)?;
    let null = prof.nll_checked(0.0)?;
    if !null.is_finite() || !prof.min_nll.is_finite() {
        return Err("significance: non-finite NLL".into());
    }
    let raw_q = (2.0 * (null - prof.min_nll)).max(0.0);
    let (q0, z) = if raw_q > 0.0 && prof.best_r > 0.0 {
        (raw_q, raw_q.sqrt())
    } else {
        (0.0, 0.0)
    };
    Ok(Significance {
        significance: z,
        q0,
        best_r: prof.best_r,
        pvalue: norm_sf(z),
        uncapped: false,
        null_signal: 0.0,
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

/// Project a symmetric matrix with unit diagonal onto the nearest positive semi-definite
/// correlation matrix via Higham's alternating Dykstra projection followed by exact $D^{-1/2} X D^{-1/2}$
/// normalization (`PHYS-16`).
fn project_nearest_psd_correlation(rho: &DMatrix<f64>) -> DMatrix<f64> {
    let n = rho.nrows();
    if n == 0 {
        return DMatrix::zeros(0, 0);
    }
    let mut y = (rho + rho.transpose()) * 0.5;
    let mut ds = DMatrix::zeros(n, n);
    for _ in 0..50 {
        let r = &y - &ds;
        let r_sym = (&r + r.transpose()) * 0.5;
        let eig = r_sym.symmetric_eigen();
        let mut x = DMatrix::zeros(n, n);
        for k in 0..n {
            let lam = eig.eigenvalues[k].max(0.0);
            if lam > 0.0 {
                let v = eig.eigenvectors.column(k);
                x += (v * v.transpose()) * lam;
            }
        }
        x = (&x + x.transpose()) * 0.5;
        ds = &x - &r;
        y = x.clone();
        for i in 0..n {
            y[(i, i)] = 1.0;
        }
        let max_diag_err = (0..n)
            .map(|i| (x[(i, i)] - 1.0).abs())
            .fold(0.0_f64, f64::max);
        if max_diag_err < 1e-12 {
            break;
        }
    }
    // Final exact PSD clip + congruent D^{-1/2} X D^{-1/2} normalization guarantees symmetry,
    // exact unit diagonal, off-diagonals in [-1, 1], and exact positive semi-definiteness.
    let y_sym = (&y + y.transpose()) * 0.5;
    let eig = y_sym.symmetric_eigen();
    let mut x = DMatrix::zeros(n, n);
    for k in 0..n {
        let lam = eig.eigenvalues[k].max(0.0);
        if lam > 0.0 {
            let v = eig.eigenvectors.column(k);
            x += (v * v.transpose()) * lam;
        }
    }
    x = (&x + x.transpose()) * 0.5;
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
    let mut corr = DMatrix::from_fn(n, n, |i, j| {
        if i == j {
            1.0
        } else {
            (x[(i, j)] * inv_sqrt[i] * inv_sqrt[j]).clamp(-1.0, 1.0)
        }
    });
    corr = (&corr + corr.transpose()) * 0.5;
    corr
}

impl GaussianPrior {
    fn from_covariance(cov: &DMatrix<f64>, label: &str) -> Result<Self, String> {
        Self::from_matrix(cov, label, "covariance")
    }

    fn from_matrix(mat: &DMatrix<f64>, label: &str, matrix_kind: &str) -> Result<Self, String> {
        let p = mat.nrows();
        if p == 0 {
            // No bin varies: there is nothing to decompose (nalgebra refuses an empty matrix)
            return Ok(GaussianPrior::Whitened {
                factor: DMatrix::zeros(0, 0),
            });
        }
        let sym = (mat + mat.transpose()) * 0.5;
        let eig = sym.symmetric_eigen();
        let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let min_ev = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if max_ev <= 0.0 {
            if min_ev < -1e-10 {
                return Err(format!(
                    "{label}: {matrix_kind} has negative eigenvalue {min_ev}"
                ));
            }
            return Ok(GaussianPrior::Whitened {
                factor: DMatrix::zeros(p, 0),
            });
        }
        if min_ev < -1e-10 * max_ev.max(1.0) {
            return Err(format!(
                "{label}: {matrix_kind} is not positive semi-definite (min eigenvalue {min_ev}, max {max_ev})"
            ));
        }
        let tol = 1e-11 * max_ev;
        if min_ev > tol {
            // Strictly PD: exact inverse via eigendecomposition (guaranteed symmetric & accurate)
            let mut inv = DMatrix::zeros(p, p);
            for k in 0..p {
                let inv_lam = 1.0 / eig.eigenvalues[k];
                let v = eig.eigenvectors.column(k);
                inv += (v * v.transpose()) * inv_lam;
            }
            inv = (&inv + inv.transpose()) * 0.5;
            Ok(GaussianPrior::FullRank { precision: inv })
        } else {
            // Rank-deficient PSD: keep positive eigenmodes L = U_pos * diag(sqrt(lambda_pos))
            let keep: Vec<usize> = (0..p).filter(|&k| eig.eigenvalues[k] > tol).collect();
            let k_rank = keep.len();
            let mut factor = DMatrix::zeros(p, k_rank);
            for (col, &idx) in keep.iter().enumerate() {
                let s = eig.eigenvalues[idx].sqrt();
                for r in 0..p {
                    factor[(r, col)] = eig.eigenvectors[(r, idx)] * s;
                }
            }
            Ok(GaussianPrior::Whitened { factor })
        }
    }

    fn n_nuisances(&self) -> usize {
        match self {
            GaussianPrior::FullRank { precision } => precision.nrows(),
            GaussianPrior::Whitened { factor } => factor.ncols(),
        }
    }

    /// Map nuisance parameter vector `nuis` to physical $P$-vector $\theta$.
    fn map_to_theta(&self, nuis: &[f64]) -> Vec<f64> {
        match self {
            GaussianPrior::FullRank { .. } => nuis.to_vec(),
            GaussianPrior::Whitened { factor } => {
                let p = factor.nrows();
                let k = factor.ncols();
                let mut out = vec![0.0; p];
                for r in 0..p {
                    let mut sum = 0.0;
                    for c in 0..k {
                        sum += factor[(r, c)] * nuis[c];
                    }
                    out[r] = sum;
                }
                out
            }
        }
    }

    /// Evaluate prior NLL and add prior gradient + chain-rule backprop of `d_theta` into `grad_nuis`.
    fn prior_and_backprop(&self, nuis: &[f64], gobs: &[f64], d_theta: &[f64]) -> (f64, Vec<f64>) {
        match self {
            GaussianPrior::FullRank { precision } => {
                let p = precision.nrows();
                let mut g = vec![0.0; p];
                let mut prior_nll = 0.0;
                for i in 0..p {
                    let mut q_i = 0.0;
                    for j in 0..p {
                        q_i += precision[(i, j)] * (nuis[j] - gobs[j]);
                    }
                    prior_nll += 0.5 * (nuis[i] - gobs[i]) * q_i;
                    g[i] = d_theta[i] + q_i;
                }
                (prior_nll, g)
            }
            GaussianPrior::Whitened { factor } => {
                let p = factor.nrows();
                let k = factor.ncols();
                let mut g = vec![0.0; k];
                let mut prior_nll = 0.0;
                for c in 0..k {
                    let diff = nuis[c] - gobs[c];
                    prior_nll += 0.5 * diff * diff;
                    let mut back = 0.0;
                    for r in 0..p {
                        back += factor[(r, c)] * d_theta[r];
                    }
                    g[c] = back + diff;
                }
                (prior_nll, g)
            }
        }
    }
}

// ============================================================================
// SLv1 Likelihood (CMS-NOTE-2017-001)
// ============================================================================

/// CMS Simplified Likelihood v1 (`CMS-NOTE-2017-001`):
/// $\mu_i(r, \theta) = r s_i + b_i + \theta_i$ with multivariate Gaussian prior
/// $\frac{1}{2}(\theta - \theta_{\text{gobs}})^\top C^{-1}(\theta - \theta_{\text{gobs}})$.
///
/// Parameter vector layout: `[theta_0, ..., theta_{K-1}, r]` (where $K = P$ for full-rank
/// positive-definite covariance $C$, or $K = \operatorname{rank}(C)$ in whitened mode for
/// rank-deficient covariances).
#[derive(Debug, Clone)]
pub struct Slv1Likelihood {
    pub bin_names: Vec<String>,
    pub observed: Vec<f64>,
    pub background: Vec<f64>,
    pub signal_nominal: Vec<f64>,
    pub covariance: DMatrix<f64>,
    prior: GaussianPrior,
    /// Global observable center for the nuisance vector (zeros for observed data; moved for Asimov).
    pub gobs: Vec<f64>,
    names: Vec<String>,
    initial: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

impl Slv1Likelihood {
    /// Construct an `SLv1` likelihood from a [`SimplifiedLikelihood`].
    pub fn new(sl: &SimplifiedLikelihood) -> Result<Self, String> {
        sl.validate()?;
        let prior = GaussianPrior::from_covariance(&sl.covariance, "Slv1Likelihood")?;
        let k = prior.n_nuisances();
        let mut names: Vec<String> = (0..k).map(|i| format!("theta_{i}")).collect();
        names.push("r".to_string());
        let mut initial = vec![0.0; k + 1];
        initial[k] = 1.0;
        let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); k + 1];
        bounds[k] = (0.0, f64::INFINITY);
        Ok(Self {
            bin_names: sl.bin_names.clone(),
            observed: sl.observed.clone(),
            background: sl.background.clone(),
            signal_nominal: sl.signal_nominal.clone(),
            covariance: sl.covariance.clone(),
            prior,
            gobs: vec![0.0; k],
            names,
            initial,
            bounds,
        })
    }

    /// Number of bins $P$.
    pub fn n_bins(&self) -> usize {
        self.observed.len()
    }

    /// Number of nuisance parameters $K$ ($P$ when full-rank).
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

    /// Expected counts $\mu_i(r, \theta)$ at parameter vector `params = [nuis..., r]`.
    pub fn expected(&self, params: &[f64]) -> Vec<f64> {
        let k = self.n_nuisances();
        let r = params.get(k).copied().unwrap_or(0.0);
        let theta = self.prior.map_to_theta(&params[..k.min(params.len())]);
        (0..self.n_bins())
            .map(|i| r * self.signal_nominal[i] + self.background[i] + theta[i])
            .collect()
    }

    /// Evaluate NLL and analytic gradient for an arbitrary external signal vector `signal_eff`
    /// (length `n_bins`), returning `(nll, d_nll_d_signal_eff, d_nll_d_nuis)`.
    pub(crate) fn nll_and_grad_with_signal(
        &self,
        signal_eff: &[f64],
        nuis: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let p = self.n_bins();
        let k = self.n_nuisances();
        let theta = self.prior.map_to_theta(nuis);
        let mut nll = 0.0;
        let mut pull = vec![0.0; p];
        for i in 0..p {
            let mu = signal_eff[i] + self.background[i] + theta[i];
            let n = self.observed[i];
            if !mu.is_finite() {
                return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
            }
            if n == 0.0 {
                if mu < 0.0 {
                    return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
                }
                nll += mu;
                pull[i] = 1.0;
            } else {
                if mu <= 0.0 {
                    return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
                }
                nll += mu - n * mu.ln();
                pull[i] = 1.0 - n / mu;
            }
        }
        let (prior_nll, grad_nuis) = self.prior.prior_and_backprop(nuis, &self.gobs, &pull);
        nll += prior_nll;
        if !nll.is_finite() || grad_nuis.iter().any(|v| !v.is_finite()) {
            return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
        }
        (nll, pull, grad_nuis)
    }

    /// Negative log-likelihood at `params = [nuis..., r]`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_and_grad(params).0
    }

    /// Negative log-likelihood and exact analytic gradient at `params = [nuis..., r]`.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let k = self.n_nuisances();
        let p = self.n_bins();
        if params.len() != k + 1 {
            return (f64::INFINITY, vec![0.0; params.len()]);
        }
        let r = params[k];
        if !r.is_finite() {
            return (f64::INFINITY, vec![0.0; k + 1]);
        }
        let nuis = &params[..k];
        match &self.prior {
            GaussianPrior::FullRank { precision } => {
                let mut nll = 0.0;
                let mut grad = vec![0.0; k + 1];
                let mut dr = 0.0;
                for i in 0..p {
                    let s_i = self.signal_nominal[i];
                    let mu = r * s_i + self.background[i] + nuis[i];
                    let n = self.observed[i];
                    if !mu.is_finite() {
                        return (f64::INFINITY, vec![0.0; k + 1]);
                    }
                    let pull_i = if n == 0.0 {
                        if mu < 0.0 {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        nll += mu;
                        1.0
                    } else {
                        if mu <= 0.0 {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        nll += mu - n * mu.ln();
                        1.0 - n / mu
                    };
                    grad[i] = pull_i;
                    dr += pull_i * s_i;
                }
                for i in 0..p {
                    let mut q_i = 0.0;
                    for j in 0..p {
                        q_i += precision[(i, j)] * (nuis[j] - self.gobs[j]);
                    }
                    nll += 0.5 * (nuis[i] - self.gobs[i]) * q_i;
                    grad[i] += q_i;
                }
                grad[k] = dr;
                if !nll.is_finite() || grad.iter().any(|v| !v.is_finite()) {
                    return (f64::INFINITY, vec![0.0; k + 1]);
                }
                (nll, grad)
            }
            GaussianPrior::Whitened { factor } => {
                let mut nll = 0.0;
                let mut pull = vec![0.0; p];
                let mut dr = 0.0;
                for i in 0..p {
                    let mut theta_i = 0.0;
                    for c in 0..k {
                        theta_i += factor[(i, c)] * nuis[c];
                    }
                    let s_i = self.signal_nominal[i];
                    let mu = r * s_i + self.background[i] + theta_i;
                    let n = self.observed[i];
                    if !mu.is_finite() {
                        return (f64::INFINITY, vec![0.0; k + 1]);
                    }
                    let pull_i = if n == 0.0 {
                        if mu < 0.0 {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        nll += mu;
                        1.0
                    } else {
                        if mu <= 0.0 {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        nll += mu - n * mu.ln();
                        1.0 - n / mu
                    };
                    pull[i] = pull_i;
                    dr += pull_i * s_i;
                }
                let mut grad = vec![0.0; k + 1];
                for c in 0..k {
                    let diff = nuis[c] - self.gobs[c];
                    nll += 0.5 * diff * diff;
                    let mut back = 0.0;
                    for i in 0..p {
                        back += factor[(i, c)] * pull[i];
                    }
                    grad[c] = back + diff;
                }
                grad[k] = dr;
                if !nll.is_finite() || grad.iter().any(|v| !v.is_finite()) {
                    return (f64::INFINITY, vec![0.0; k + 1]);
                }
                (nll, grad)
            }
        }
    }

    /// Exact analytic Hessian $\nabla^2 \mathrm{NLL}$ at `params = [nuis..., r]` (`PHYS-25`).
    pub fn hessian(&self, params: &[f64]) -> DMatrix<f64> {
        let k = self.n_nuisances();
        let p = self.n_bins();
        let dim = k + 1;
        if params.len() != dim {
            return DMatrix::from_element(params.len(), params.len(), f64::NAN);
        }
        let r = params[k];
        if !r.is_finite() {
            return DMatrix::from_element(dim, dim, f64::NAN);
        }
        let nuis = &params[..k];
        let mut w = vec![0.0; p];
        let mut h_rr = 0.0;
        match &self.prior {
            GaussianPrior::FullRank { precision } => {
                for i in 0..p {
                    let s_i = self.signal_nominal[i];
                    let mu = r * s_i + self.background[i] + nuis[i];
                    let n = self.observed[i];
                    if !mu.is_finite() {
                        return DMatrix::from_element(dim, dim, f64::NAN);
                    }
                    let wi = if n == 0.0 {
                        if mu < 0.0 {
                            return DMatrix::from_element(dim, dim, f64::NAN);
                        }
                        0.0
                    } else {
                        if mu <= 0.0 {
                            return DMatrix::from_element(dim, dim, f64::NAN);
                        }
                        n / (mu * mu)
                    };
                    w[i] = wi;
                    h_rr += wi * s_i * s_i;
                }
                let mut h = DMatrix::zeros(dim, dim);
                for a in 0..p {
                    for b in 0..p {
                        h[(a, b)] = precision[(a, b)];
                    }
                    h[(a, a)] += w[a];
                    let h_ar = w[a] * self.signal_nominal[a];
                    h[(a, k)] = h_ar;
                    h[(k, a)] = h_ar;
                }
                h[(k, k)] = h_rr;
                if h.iter().all(|v| v.is_finite()) {
                    h
                } else {
                    DMatrix::from_element(dim, dim, f64::NAN)
                }
            }
            GaussianPrior::Whitened { factor } => {
                for i in 0..p {
                    let mut theta_i = 0.0;
                    for c in 0..k {
                        theta_i += factor[(i, c)] * nuis[c];
                    }
                    let s_i = self.signal_nominal[i];
                    let mu = r * s_i + self.background[i] + theta_i;
                    let n = self.observed[i];
                    if !mu.is_finite() {
                        return DMatrix::from_element(dim, dim, f64::NAN);
                    }
                    let wi = if n == 0.0 {
                        if mu < 0.0 {
                            return DMatrix::from_element(dim, dim, f64::NAN);
                        }
                        0.0
                    } else {
                        if mu <= 0.0 {
                            return DMatrix::from_element(dim, dim, f64::NAN);
                        }
                        n / (mu * mu)
                    };
                    w[i] = wi;
                    h_rr += wi * s_i * s_i;
                }
                let mut h = DMatrix::zeros(dim, dim);
                for a in 0..k {
                    h[(a, a)] = 1.0;
                }
                for i in 0..p {
                    let wi = w[i];
                    if wi == 0.0 {
                        continue;
                    }
                    let s_i = self.signal_nominal[i];
                    for a in 0..k {
                        let w_lia = wi * factor[(i, a)];
                        for b in a..k {
                            h[(a, b)] += w_lia * factor[(i, b)];
                        }
                        h[(a, k)] += w_lia * s_i;
                    }
                }
                for a in 0..k {
                    for b in (a + 1)..k {
                        h[(b, a)] = h[(a, b)];
                    }
                    h[(k, a)] = h[(a, k)];
                }
                h[(k, k)] = h_rr;
                if h.iter().all(|v| v.is_finite()) {
                    h
                } else {
                    DMatrix::from_element(dim, dim, f64::NAN)
                }
            }
        }
    }

    /// Maximum-likelihood fit (free `r >= 0` when `fixed_r == None`, or conditional fit at `r`).
    pub fn fit(&self, fixed_r: Option<f64>) -> Result<FitResult, String> {
        self.fit_from(fixed_r, None, true)
    }

    fn fit_from(
        &self,
        fixed_r: Option<f64>,
        start: Option<&[f64]>,
        compute_covariance: bool,
    ) -> Result<FitResult, String> {
        let k = self.n_nuisances();
        // `PHYS-17`: For full-rank SLv1 (`theta_i == nuis[i]`), enforce physical positivity
        // `mu_i = b_i + r * s_i + theta_i >= 0` as an exact box bound (and in free-r fits via the
        // exact linear bijection `u_i = theta_i + r * s_i >= -b_i`) so empty bins at `mu_i = 0`
        // converge cleanly instead of stalling at an infinite wall with zero gradient.
        if let GaussianPrior::FullRank { precision } = &self.prior {
            if k == self.n_bins() && start.is_none_or(|s| s.len() == k + 1) {
                if let Some(r) = fixed_r {
                    let mut bounds = self.bounds.clone();
                    for (i, bnd) in bounds.iter_mut().enumerate().take(k) {
                        let eps = if self.observed[i] == 0.0 { 0.0 } else { 1e-12 };
                        let lo = -(self.background[i] + r * self.signal_nominal[i]) + eps;
                        bnd.0 = bnd.0.max(lo);
                    }
                    let mut st = start.unwrap_or(&self.initial).to_vec();
                    st[k] = r;
                    for i in 0..k {
                        if st[i] < bounds[i].0 {
                            st[i] = bounds[i].0;
                        } else if st[i] > bounds[i].1 {
                            st[i] = bounds[i].1;
                        }
                    }
                    return minimize_objective(
                        &self.names,
                        &self.initial,
                        &bounds,
                        &[],
                        &[("r".to_string(), r)],
                        Some(&st),
                        compute_covariance,
                        &|p| self.nll_and_grad(p),
                        Some(&|p| self.hessian(p)),
                    );
                } else {
                    // Free-r bijection: `u_i = theta_i + r * s_i`, `mu_i = b_i + u_i >= 0`.
                    let mut u_bounds = self.bounds.clone();
                    for (i, bnd) in u_bounds.iter_mut().enumerate().take(k) {
                        let eps = if self.observed[i] == 0.0 { 0.0 } else { 1e-12 };
                        bnd.0 = bnd.0.max(-self.background[i] + eps);
                    }
                    let p0 = start.unwrap_or(&self.initial);
                    let mut u0 = vec![0.0; k + 1];
                    let r0 = p0[k].clamp(u_bounds[k].0, u_bounds[k].1);
                    u0[k] = r0;
                    for i in 0..k {
                        let ui = p0[i] + r0 * self.signal_nominal[i];
                        u0[i] = ui.clamp(u_bounds[i].0, u_bounds[i].1);
                    }
                    // Precompute `Q * s` and `s^T Q s` once for exact analytic Hessian in u-coordinates.
                    let mut qs = vec![0.0; k];
                    let mut s_q_s = 0.0;
                    for a in 0..k {
                        let mut sum = 0.0;
                        for b in 0..k {
                            sum += precision[(a, b)] * self.signal_nominal[b];
                        }
                        qs[a] = sum;
                        s_q_s += self.signal_nominal[a] * sum;
                    }
                    let eval_fg_u = |u: &[f64]| -> (f64, Vec<f64>) {
                        let r = u[k];
                        if !r.is_finite() {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        let mut nll = 0.0;
                        let mut g_u = vec![0.0; k + 1];
                        for i in 0..k {
                            let mu = self.background[i] + u[i];
                            let n = self.observed[i];
                            if !mu.is_finite() {
                                return (f64::INFINITY, vec![0.0; k + 1]);
                            }
                            if n == 0.0 {
                                if mu < 0.0 {
                                    return (f64::INFINITY, vec![0.0; k + 1]);
                                }
                                nll += mu;
                                g_u[i] = 1.0;
                            } else {
                                if mu <= 0.0 {
                                    return (f64::INFINITY, vec![0.0; k + 1]);
                                }
                                nll += mu - n * mu.ln();
                                g_u[i] = 1.0 - n / mu;
                            }
                        }
                        let mut dr = 0.0;
                        for a in 0..k {
                            let diff_a = u[a] - r * self.signal_nominal[a] - self.gobs[a];
                            let mut q_a = 0.0;
                            for b in 0..k {
                                q_a += precision[(a, b)]
                                    * (u[b] - r * self.signal_nominal[b] - self.gobs[b]);
                            }
                            nll += 0.5 * diff_a * q_a;
                            g_u[a] += q_a;
                            dr -= self.signal_nominal[a] * q_a;
                        }
                        g_u[k] = dr;
                        if !nll.is_finite() || g_u.iter().any(|v| !v.is_finite()) {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        (nll, g_u)
                    };
                    let eval_h_u = |u: &[f64]| -> DMatrix<f64> {
                        if !u[k].is_finite() {
                            return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                        }
                        let mut h = DMatrix::zeros(k + 1, k + 1);
                        for a in 0..k {
                            let mu = self.background[a] + u[a];
                            let n = self.observed[a];
                            if !mu.is_finite() {
                                return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                            }
                            let wi = if n == 0.0 {
                                if mu < 0.0 {
                                    return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                                }
                                0.0
                            } else {
                                if mu <= 0.0 {
                                    return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                                }
                                n / (mu * mu)
                            };
                            for b in 0..k {
                                h[(a, b)] = precision[(a, b)];
                            }
                            h[(a, a)] += wi;
                            h[(a, k)] = -qs[a];
                            h[(k, a)] = -qs[a];
                        }
                        h[(k, k)] = s_q_s;
                        if h.iter().all(|v| v.is_finite()) {
                            h
                        } else {
                            DMatrix::from_element(k + 1, k + 1, f64::NAN)
                        }
                    };
                    let mut res = minimize_objective(
                        &self.names,
                        &u0,
                        &u_bounds,
                        &[],
                        &[],
                        Some(&u0),
                        compute_covariance,
                        &eval_fg_u,
                        Some(&eval_h_u),
                    )?;
                    let r_hat = res.point[k];
                    for i in 0..k {
                        res.point[i] -= r_hat * self.signal_nominal[i];
                    }
                    res.values = res.point.clone();
                    if compute_covariance
                        && res.covariance.nrows() == k + 1
                        && res.covariance.iter().all(|v| v.is_finite())
                    {
                        let mut a = DMatrix::identity(k + 1, k + 1);
                        for i in 0..k {
                            a[(i, k)] = -self.signal_nominal[i];
                        }
                        let cov_orig = &a * &res.covariance * a.transpose();
                        res.covariance = (&cov_orig + cov_orig.transpose()) * 0.5;
                        for i in 0..=k {
                            let v = res.covariance[(i, i)];
                            res.errors[i] = if v.is_finite() && v >= 0.0 {
                                v.sqrt()
                            } else {
                                f64::NAN
                            };
                        }
                    }
                    return Ok(res);
                }
            }
        }

        let fixed: Vec<(String, f64)> = match fixed_r {
            Some(r) => vec![("r".to_string(), r)],
            None => Vec::new(),
        };
        minimize_objective(
            &self.names,
            &self.initial,
            &self.bounds,
            &[],
            &fixed,
            start,
            compute_covariance,
            &|p| self.nll_and_grad(p),
            Some(&|p| self.hessian(p)),
        )
    }

    /// Asymptotic CLs upper limits (observed and 5 expected quantiles) for `SLv1`.
    pub fn limits(&self, cl: f64, prefit_asimov: bool, observed: bool) -> Result<Limits, String> {
        let k = self.n_nuisances();
        let asimov = if prefit_asimov {
            let obs_a: Vec<f64> = self.background.iter().map(|&b| b.max(0.0)).collect();
            self.with_data(obs_a, Some(vec![0.0; k]))
        } else {
            let b_fit = self.fit_from(Some(0.0), None, false)?;
            if !b_fit.converged || !b_fit.nll.is_finite() {
                return Err(format!(
                    "Slv1Likelihood::limits: background-only fit (r = 0) did not converge ({})",
                    b_fit.message
                ));
            }
            let exp_b: Vec<f64> = self
                .expected(&b_fit.point)
                .into_iter()
                .map(|v| v.max(0.0))
                .collect();
            self.with_data(exp_b, Some(b_fit.point[..k].to_vec()))
        };
        let mut init_r0_data = self.initial.clone();
        init_r0_data[k] = 0.0;
        let mut init_r0_asimov = asimov.initial.clone();
        init_r0_asimov[k] = 0.0;
        init_r0_asimov[..k].copy_from_slice(&asimov.gobs[..k]);
        sl_asymptotic_limits(
            cl,
            observed,
            true,
            k,
            &init_r0_data,
            &init_r0_asimov,
            &|fr, st| self.fit_from(fr, st, false),
            &|fr, st| asimov.fit_from(fr, st, false),
        )
    }

    /// Asymptotic discovery significance ($q_0$, $Z$, $p_0$) for `SLv1`.
    pub fn significance(&self, expected: bool, expect_signal: f64) -> Result<Significance, String> {
        let k = self.n_nuisances();
        let model = if expected {
            let obs_a: Vec<f64> = (0..self.n_bins())
                .map(|i| (self.background[i] + expect_signal * self.signal_nominal[i]).max(0.0))
                .collect();
            self.with_data(obs_a, Some(vec![0.0; k]))
        } else {
            self.clone()
        };
        let mut init_r0 = model.initial.clone();
        init_r0[k] = 0.0;
        sl_significance(k, &init_r0, true, &|fr, st| model.fit_from(fr, st, false))
    }
}

// ============================================================================
// SLv2 Likelihood (arXiv:1809.05548 — cubic-moment expansion)
// ============================================================================

/// CMS Simplified Likelihood v2 (`arXiv:1809.05548`, Buckley–Citron–Fichet–Kraml–Waltenberger–Wardle):
///
/// $$\mu_i(r, \theta) = r s_i + A_i + B_i \theta_i + C_i \theta_i^2, \qquad \theta \sim \mathcal{N}(\theta_{\text{gobs}}, \rho)$$
///
/// where $(A_i, B_i, C_i, \rho_{ij})$ solve the exact Eqs. (2.6)–(2.9) / (6)–(12) matching the
/// background mean $m_{1,i}$, covariance $m_{2,ij}$, and central third moment $m_{3,i}$:
/// - $C_i = \sqrt{2 V_i} \sin\!\left(\frac{1}{3}\arcsin\!\left(\frac{m_{3,i}}{2\sqrt{2} V_i^{3/2}}\right)\right)$
/// - $B_i = \sqrt{V_i - 2 C_i^2}$
/// - $A_i = m_{1,i} - C_i$
/// - $\rho_{ij} = \frac{2 m_{2,ij}}{B_i B_j + \sqrt{(B_i B_j)^2 + 8 C_i C_j m_{2,ij}}}$ for $i \ne j$, $\rho_{ii} = 1$.
#[derive(Debug, Clone)]
pub struct Slv2Likelihood {
    pub bin_names: Vec<String>,
    pub observed: Vec<f64>,
    pub signal_nominal: Vec<f64>,
    /// Quadratic expansion constant terms $A_i = m_{1,i} - C_i$.
    pub a: Vec<f64>,
    /// Quadratic expansion linear terms $B_i = \sqrt{V_i - 2 C_i^2}$.
    pub b: Vec<f64>,
    /// Quadratic expansion quadratic terms $C_i$.
    pub c: Vec<f64>,
    /// Correlation matrix $\rho_{ij}$ of the unit-variance normal vector $\theta$ ($\rho_{ii} = 1$).
    pub rho: DMatrix<f64>,
    /// Indices of bins with positive variance ($V_i > 0$) participating in $\theta$.
    active_bins: Vec<usize>,
    prior: GaussianPrior,
    /// Global observable center for the nuisance vector.
    pub gobs: Vec<f64>,
    names: Vec<String>,
    initial: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

impl Slv2Likelihood {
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
        Self::build_internal(sl, false).map(|(lik, _)| lik)
    }

    /// Construct an `SLv2` likelihood with opt-in clamping of unrepresentable skewness/correlations,
    /// returning `(likelihood, warnings)` so callers can surface every clamped moment on stderr and
    /// in JSON output (`EXT-36`). Still refuses non-PSD input covariances.
    pub fn new_clamped(sl: &SimplifiedLikelihood) -> Result<(Self, Vec<String>), String> {
        Self::build_internal(sl, true)
    }

    fn build_internal(
        sl: &SimplifiedLikelihood,
        allow_clamp: bool,
    ) -> Result<(Self, Vec<String>), String> {
        sl.validate()?;
        let p = sl.n_bins();
        let m3_slice: Vec<f64> = sl.third_moments.clone().unwrap_or_else(|| vec![0.0; p]);

        let sym_cov = (&sl.covariance + sl.covariance.transpose()) * 0.5;

        // Validate input covariance is positive semi-definite BEFORE solving SLv2 coefficients (`EXT-36`).
        {
            let eig = sym_cov.clone().symmetric_eigen();
            let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let min_ev = eig
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            if min_ev < -1e-10 * max_ev.max(1.0) {
                return Err(format!(
                    "Slv2Likelihood: input covariance is not positive semi-definite (min eigenvalue {min_ev:.3e}, max {max_ev:.3e})"
                ));
            }
        }

        let mut a = vec![0.0; p];
        let mut b = vec![0.0; p];
        let mut c = vec![0.0; p];
        let mut active_bins: Vec<usize> = Vec::with_capacity(p);
        let mut warnings: Vec<String> = Vec::new();

        let two_sqrt2 = 2.0 * std::f64::consts::SQRT_2;
        for i in 0..p {
            let v_i = sym_cov[(i, i)];
            if v_i < -1e-10 {
                return Err(format!(
                    "Slv2Likelihood: negative diagonal variance {v_i} in bin {i} ('{}')",
                    sl.bin_names[i]
                ));
            }
            if v_i <= 0.0 {
                if m3_slice[i].abs() > 1e-12 {
                    let msg = format!(
                        "Slv2Likelihood: bin {i} ('{}') has zero variance ({v_i}) with non-zero third moment m3 = {:.6}",
                        sl.bin_names[i], m3_slice[i]
                    );
                    if !allow_clamp {
                        return Err(msg);
                    }
                    warnings.push(format!("{msg}; clamped third moment to 0.0"));
                }
                a[i] = sl.background[i];
                b[i] = 0.0;
                c[i] = 0.0;
                continue;
            }
            active_bins.push(i);
            let denom = two_sqrt2 * v_i * v_i.sqrt();
            // Exact trigonometric root of 6 V_i C_i - 4 C_i^3 = m_{3,i}, smooth at m3 = 0:
            // C_i = sqrt(2 V_i) * sin(asin(m3 / (2 sqrt(2) V^{3/2})) / 3).
            let ratio_raw = m3_slice[i] / denom;
            if ratio_raw.abs() > 1.0 + 1e-12 {
                let bound = denom * ratio_raw.signum();
                let msg = format!(
                    "Slv2Likelihood: bin {i} ('{}') third moment m3 = {:.6} exceeds representable bound ±{denom:.6} (|m3|^2 > 8 m2^3)",
                    sl.bin_names[i], m3_slice[i]
                );
                if !allow_clamp {
                    return Err(format!(
                        "{msg}; pass --allow-clamp or use Slv2Likelihood::new_clamped to clamp with warnings"
                    ));
                }
                warnings.push(format!("{msg}; clamped to {bound:.6}"));
            }
            let ratio = ratio_raw.clamp(-(1.0 - 1e-12), 1.0 - 1e-12);
            let psi = ratio.asin() / 3.0;
            let c_i = (2.0 * v_i).sqrt() * psi.sin();
            let b_sq = (v_i - 2.0 * c_i * c_i).max(0.0);
            let b_i = b_sq.sqrt();
            let a_i = sl.background[i] - c_i;
            a[i] = a_i;
            b[i] = b_i;
            c[i] = c_i;
        }

        // Build full P x P correlation matrix rho (Eq. 12 in cancellation-free Citardauq form)
        let mut rho = DMatrix::identity(p, p);
        for i in 0..p {
            for j in (i + 1)..p {
                let bb_ij = b[i] * b[j];
                let cc_ij = c[i] * c[j];
                let m2_ij = sym_cov[(i, j)];
                let r_ij = if bb_ij == 0.0 && cc_ij == 0.0 {
                    if m2_ij.abs() > 1e-12 {
                        let msg = format!(
                            "Slv2Likelihood: bins ({i}, {j}) have non-zero covariance {m2_ij:.6} with zero active variance"
                        );
                        if !allow_clamp {
                            return Err(msg);
                        }
                        warnings.push(format!("{msg}; clamped rho to 0.0"));
                    }
                    0.0
                } else {
                    let disc_raw = bb_ij * bb_ij + 8.0 * cc_ij * m2_ij;
                    let disc_tol = 1e-12 * (bb_ij * bb_ij + 8.0 * (cc_ij * m2_ij).abs()).max(1.0);
                    if disc_raw < -disc_tol {
                        let msg = format!(
                            "Slv2Likelihood: bins ({i}, {j}) covariance {m2_ij:.6} cannot be represented with third moments ({:.6}, {:.6}) (negative discriminant {disc_raw:.3e})",
                            m3_slice[i], m3_slice[j]
                        );
                        if !allow_clamp {
                            return Err(format!(
                                "{msg}; pass --allow-clamp or use Slv2Likelihood::new_clamped to clamp with warnings"
                            ));
                        }
                        let r_clamped = if bb_ij > 0.0 {
                            (2.0 * m2_ij / bb_ij).clamp(-1.0, 1.0)
                        } else {
                            0.0
                        };
                        let m2_rep = bb_ij * r_clamped + 2.0 * cc_ij * r_clamped * r_clamped;
                        warnings.push(format!(
                            "{msg}; clamped rho={r_clamped:.6} (reproduced m2={m2_rep:.6})"
                        ));
                        r_clamped
                    } else {
                        let disc = disc_raw.max(0.0);
                        let denom = bb_ij + disc.sqrt();
                        if denom <= 0.0 {
                            if m2_ij.abs() > 1e-12 {
                                let msg = format!(
                                    "Slv2Likelihood: bins ({i}, {j}) covariance {m2_ij:.6} cannot be represented with third moments ({:.6}, {:.6})",
                                    m3_slice[i], m3_slice[j]
                                );
                                if !allow_clamp {
                                    return Err(msg);
                                }
                                warnings.push(format!("{msg}; clamped rho=0.0"));
                            }
                            0.0
                        } else {
                            let r_raw = 2.0 * m2_ij / denom;
                            if r_raw.abs() > 1.0 + 1e-10 {
                                let r_clamped = r_raw.clamp(-1.0, 1.0);
                                let m2_rep =
                                    bb_ij * r_clamped + 2.0 * cc_ij * r_clamped * r_clamped;
                                let msg = format!(
                                    "Slv2Likelihood: bins ({i}, {j}) implied correlation rho = {r_raw:.6} exceeds [-1, 1] for covariance {m2_ij:.6}"
                                );
                                if !allow_clamp {
                                    return Err(format!(
                                        "{msg}; pass --allow-clamp or use Slv2Likelihood::new_clamped to clamp with warnings"
                                    ));
                                }
                                warnings.push(format!(
                                    "{msg}; clamped rho={r_clamped:.6} (reproduced m2={m2_rep:.6})"
                                ));
                                r_clamped
                            } else {
                                r_raw.clamp(-1.0, 1.0)
                            }
                        }
                    }
                };
                rho[(i, j)] = r_ij;
                rho[(j, i)] = r_ij;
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
            let sym_rho = (&rho_active + rho_active.transpose()) * 0.5;
            let eig = sym_rho.symmetric_eigen();
            let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let min_ev = eig
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            if min_ev < -1e-10 * max_ev.max(1.0) {
                if !allow_clamp {
                    return Err(format!(
                        "Slv2Likelihood: transformed correlation matrix is not positive semi-definite \
                         (min eigenvalue {min_ev:.4}, max {max_ev:.4}); pass --allow-clamp or use \
                         Slv2Likelihood::new_clamped to project to nearest PSD correlation matrix"
                    ));
                }
                let projected = project_nearest_psd_correlation(&rho_active);
                let mut max_delta = 0.0_f64;
                for r in 0..na {
                    for col in 0..na {
                        let d = (projected[(r, col)] - rho_active[(r, col)]).abs();
                        if d > max_delta {
                            max_delta = d;
                        }
                        rho[(active_bins[r], active_bins[col])] = projected[(r, col)];
                    }
                }
                warnings.push(format!(
                    "Slv2Likelihood: transformed correlation matrix was not positive semi-definite \
                     (min eigenvalue {min_ev:.4}, max {max_ev:.4}); projected to nearest PSD \
                     correlation matrix (max |delta_rho| = {max_delta:.4})"
                ));
                rho_active = projected;
            }
        }
        let prior = GaussianPrior::from_matrix(
            &rho_active,
            "Slv2Likelihood",
            "transformed correlation matrix",
        )?;

        let k = prior.n_nuisances();
        let mut names: Vec<String> = (0..k).map(|i| format!("theta_{i}")).collect();
        names.push("r".to_string());
        let mut initial = vec![0.0; k + 1];
        initial[k] = 1.0;
        let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); k + 1];
        bounds[k] = (0.0, f64::INFINITY);

        Ok((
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
            },
            warnings,
        ))
    }

    /// Compute the exact analytical background moments `(m1, m2, m3)` implied by `(A, B, C, rho)`
    /// via `arXiv:1809.05548` Eqs. (6)–(8).
    pub fn reproduced_moments(&self) -> (Vec<f64>, DMatrix<f64>, Vec<f64>) {
        let p = self.observed.len();
        let m1: Vec<f64> = (0..p).map(|i| self.a[i] + self.c[i]).collect();
        let mut m2 = DMatrix::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                let r = self.rho[(i, j)];
                m2[(i, j)] = self.b[i] * self.b[j] * r + 2.0 * self.c[i] * self.c[j] * r * r;
            }
        }
        let m3: Vec<f64> = (0..p)
            .map(|i| 6.0 * self.b[i] * self.b[i] * self.c[i] + 8.0 * self.c[i].powi(3))
            .collect();
        (m1, m2, m3)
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

    /// Default initial values.
    pub fn initial(&self) -> &[f64] {
        &self.initial
    }

    /// Default parameter bounds.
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

    /// Map nuisance coordinates `nuis` to full $P$-vector $\theta$ (0 for inactive zero-variance bins).
    fn full_theta(&self, nuis: &[f64]) -> Vec<f64> {
        let theta_active = self.prior.map_to_theta(nuis);
        let mut theta = vec![0.0; self.n_bins()];
        for (idx, &bin) in self.active_bins.iter().enumerate() {
            theta[bin] = theta_active[idx];
        }
        theta
    }

    /// Expected counts $\mu_i(r, \theta) = r s_i + A_i + B_i \theta_i + C_i \theta_i^2$.
    pub fn expected(&self, params: &[f64]) -> Vec<f64> {
        let k = self.n_nuisances();
        let r = params.get(k).copied().unwrap_or(0.0);
        let theta = self.full_theta(&params[..k.min(params.len())]);
        (0..self.n_bins())
            .map(|i| {
                let t = theta[i];
                r * self.signal_nominal[i] + self.a[i] + self.b[i] * t + self.c[i] * t * t
            })
            .collect()
    }

    /// Evaluate NLL and analytic gradient for an arbitrary external signal vector `signal_eff`,
    /// returning `(nll, d_nll_d_signal_eff, d_nll_d_nuis)`.
    pub(crate) fn nll_and_grad_with_signal(
        &self,
        signal_eff: &[f64],
        nuis: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let p = self.n_bins();
        let k = self.n_nuisances();
        let theta = self.full_theta(nuis);
        let mut nll = 0.0;
        let mut pull = vec![0.0; p];
        for i in 0..p {
            let t = theta[i];
            let mu = signal_eff[i] + self.a[i] + self.b[i] * t + self.c[i] * t * t;
            let n = self.observed[i];
            if !mu.is_finite() {
                return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
            }
            if n == 0.0 {
                if mu < 0.0 {
                    return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
                }
                nll += mu;
                pull[i] = 1.0;
            } else {
                if mu <= 0.0 {
                    return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
                }
                nll += mu - n * mu.ln();
                pull[i] = 1.0 - n / mu;
            }
        }
        let d_theta_active: Vec<f64> = self
            .active_bins
            .iter()
            .map(|&i| pull[i] * (self.b[i] + 2.0 * self.c[i] * theta[i]))
            .collect();
        let (prior_nll, grad_nuis) =
            self.prior
                .prior_and_backprop(nuis, &self.gobs, &d_theta_active);
        nll += prior_nll;
        if !nll.is_finite() || grad_nuis.iter().any(|v| !v.is_finite()) {
            return (f64::INFINITY, vec![0.0; p], vec![0.0; k]);
        }
        (nll, pull, grad_nuis)
    }

    /// Negative log-likelihood at `params = [nuis..., r]`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_and_grad(params).0
    }

    /// Negative log-likelihood and exact analytic gradient at `params = [nuis..., r]`.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let k = self.n_nuisances();
        let p = self.n_bins();
        if params.len() != k + 1 {
            return (f64::INFINITY, vec![0.0; params.len()]);
        }
        let r = params[k];
        if !r.is_finite() {
            return (f64::INFINITY, vec![0.0; k + 1]);
        }
        let nuis = &params[..k];
        let theta = self.full_theta(nuis);
        let mut nll = 0.0;
        let mut pull = vec![0.0; p];
        let mut dr = 0.0;
        for i in 0..p {
            let t = theta[i];
            let s_i = self.signal_nominal[i];
            let mu = r * s_i + self.a[i] + self.b[i] * t + self.c[i] * t * t;
            let n = self.observed[i];
            if !mu.is_finite() {
                return (f64::INFINITY, vec![0.0; k + 1]);
            }
            let pull_i = if n == 0.0 {
                if mu < 0.0 {
                    return (f64::INFINITY, vec![0.0; k + 1]);
                }
                nll += mu;
                1.0
            } else {
                if mu <= 0.0 {
                    return (f64::INFINITY, vec![0.0; k + 1]);
                }
                nll += mu - n * mu.ln();
                1.0 - n / mu
            };
            pull[i] = pull_i;
            dr += pull_i * s_i;
        }
        let mut grad = vec![0.0; k + 1];
        match &self.prior {
            GaussianPrior::FullRank { precision } => {
                for a in 0..k {
                    let i = self.active_bins[a];
                    let d_theta = pull[i] * (self.b[i] + 2.0 * self.c[i] * theta[i]);
                    let mut q_a = 0.0;
                    for b in 0..k {
                        q_a += precision[(a, b)] * (nuis[b] - self.gobs[b]);
                    }
                    nll += 0.5 * (nuis[a] - self.gobs[a]) * q_a;
                    grad[a] = d_theta + q_a;
                }
            }
            GaussianPrior::Whitened { factor } => {
                let na = self.active_bins.len();
                let mut d_theta_active = vec![0.0; na];
                for (m, &i) in self.active_bins.iter().enumerate() {
                    d_theta_active[m] = pull[i] * (self.b[i] + 2.0 * self.c[i] * theta[i]);
                }
                for c in 0..k {
                    let diff = nuis[c] - self.gobs[c];
                    nll += 0.5 * diff * diff;
                    let mut back = 0.0;
                    for m in 0..na {
                        back += factor[(m, c)] * d_theta_active[m];
                    }
                    grad[c] = back + diff;
                }
            }
        }
        grad[k] = dr;
        if !nll.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return (f64::INFINITY, vec![0.0; k + 1]);
        }
        (nll, grad)
    }

    /// Exact analytic Hessian $\nabla^2 \mathrm{NLL}$ at `params = [nuis..., r]` (`PHYS-25`).
    pub fn hessian(&self, params: &[f64]) -> DMatrix<f64> {
        let k = self.n_nuisances();
        let p = self.n_bins();
        let dim = k + 1;
        if params.len() != dim {
            return DMatrix::from_element(params.len(), params.len(), f64::NAN);
        }
        let r = params[k];
        if !r.is_finite() {
            return DMatrix::from_element(dim, dim, f64::NAN);
        }
        let theta = self.full_theta(&params[..k]);
        let mut pull = vec![0.0; p];
        let mut w = vec![0.0; p];
        let mut h_rr = 0.0;
        for i in 0..p {
            let t = theta[i];
            let s_i = self.signal_nominal[i];
            let mu = r * s_i + self.a[i] + self.b[i] * t + self.c[i] * t * t;
            let n = self.observed[i];
            if !mu.is_finite() {
                return DMatrix::from_element(dim, dim, f64::NAN);
            }
            let (pull_i, wi) = if n == 0.0 {
                if mu < 0.0 {
                    return DMatrix::from_element(dim, dim, f64::NAN);
                }
                (1.0, 0.0)
            } else {
                if mu <= 0.0 {
                    return DMatrix::from_element(dim, dim, f64::NAN);
                }
                (1.0 - n / mu, n / (mu * mu))
            };
            pull[i] = pull_i;
            w[i] = wi;
            h_rr += wi * s_i * s_i;
        }
        let na = self.active_bins.len();
        let mut alpha = vec![0.0; na];
        let mut beta = vec![0.0; na];
        for (m, &i) in self.active_bins.iter().enumerate() {
            let d_i = self.b[i] + 2.0 * self.c[i] * theta[i];
            alpha[m] = w[i] * d_i * d_i + 2.0 * self.c[i] * pull[i];
            beta[m] = w[i] * d_i * self.signal_nominal[i];
        }
        let mut h = DMatrix::zeros(dim, dim);
        match &self.prior {
            GaussianPrior::FullRank { precision } => {
                for a in 0..k {
                    for b in 0..k {
                        h[(a, b)] = precision[(a, b)];
                    }
                    h[(a, a)] += alpha[a];
                    h[(a, k)] = beta[a];
                    h[(k, a)] = beta[a];
                }
            }
            GaussianPrior::Whitened { factor } => {
                for a in 0..k {
                    h[(a, a)] = 1.0;
                }
                for m in 0..na {
                    let am = alpha[m];
                    let bm = beta[m];
                    if am != 0.0 {
                        for a in 0..k {
                            let am_lma = am * factor[(m, a)];
                            for b in a..k {
                                h[(a, b)] += am_lma * factor[(m, b)];
                            }
                        }
                    }
                    if bm != 0.0 {
                        for a in 0..k {
                            h[(a, k)] += bm * factor[(m, a)];
                        }
                    }
                }
                for a in 0..k {
                    for b in (a + 1)..k {
                        h[(b, a)] = h[(a, b)];
                    }
                    h[(k, a)] = h[(a, k)];
                }
            }
        }
        h[(k, k)] = h_rr;
        if h.iter().all(|v| v.is_finite()) {
            h
        } else {
            DMatrix::from_element(dim, dim, f64::NAN)
        }
    }

    /// Maximum-likelihood fit (free `r >= 0` when `fixed_r == None`, or conditional fit at `r`).
    pub fn fit(&self, fixed_r: Option<f64>) -> Result<FitResult, String> {
        self.fit_from(fixed_r, None, true)
    }

    /// Per-active-bin feasible theta bounds enforcing `mu_i(r, theta_i) >= 0` (or `>= 1e-12` when `n_i > 0`)
    /// for full-rank SLv2 at fixed `r` (`PHYS-17`).
    fn full_rank_theta_bounds_at_r(&self, r: f64) -> Vec<(f64, f64)> {
        let k = self.n_nuisances();
        let mut bounds = self.bounds.clone();
        for (idx, &i) in self.active_bins.iter().enumerate().take(k) {
            let eps = if self.observed[i] == 0.0 { 0.0 } else { 1e-12 };
            let q = r * self.signal_nominal[i] + self.a[i] - eps;
            let bi = self.b[i];
            let ci = self.c[i];
            if ci.abs() <= 1e-15 {
                if bi > 0.0 {
                    bounds[idx].0 = bounds[idx].0.max(-q / bi);
                }
            } else if ci > 0.0 {
                let disc = bi * bi - 4.0 * ci * q;
                if disc > 0.0 {
                    let s = disc.sqrt();
                    let r_hi = if q >= 0.0 && bi > 0.0 {
                        -2.0 * q / (bi + s)
                    } else {
                        (-bi + s) / (2.0 * ci)
                    };
                    bounds[idx].0 = bounds[idx].0.max(r_hi);
                }
            } else {
                // ci < 0: downward-opening parabola; feasible interval is [lo, hi] when disc > 0
                let disc = bi * bi - 4.0 * ci * q;
                if disc > 0.0 {
                    let s = disc.sqrt();
                    let lo = (-bi + s) / (2.0 * ci);
                    let hi = (-bi - s) / (2.0 * ci);
                    if lo <= hi {
                        bounds[idx].0 = bounds[idx].0.max(lo);
                        bounds[idx].1 = bounds[idx].1.min(hi);
                    }
                }
            }
        }
        bounds
    }

    fn fit_from(
        &self,
        fixed_r: Option<f64>,
        start: Option<&[f64]>,
        compute_covariance: bool,
    ) -> Result<FitResult, String> {
        let k = self.n_nuisances();
        let is_full_rank = matches!(self.prior, GaussianPrior::FullRank { .. })
            && k == self.active_bins.len()
            && start.is_none_or(|s| s.len() == k + 1);
        if is_full_rank {
            if let Some(r) = fixed_r {
                let bounds = self.full_rank_theta_bounds_at_r(r);
                let mut st = start.unwrap_or(&self.initial).to_vec();
                st[k] = r;
                for i in 0..k {
                    if bounds[i].0 <= bounds[i].1 {
                        st[i] = st[i].clamp(bounds[i].0, bounds[i].1);
                    }
                }
                return minimize_objective(
                    &self.names,
                    &self.initial,
                    &bounds,
                    &[],
                    &[("r".to_string(), r)],
                    Some(&st),
                    compute_covariance,
                    &|p| self.nll_and_grad(p),
                    Some(&|p| self.hessian(p)),
                );
            } else if self
                .active_bins
                .iter()
                .all(|&i| self.c[i].abs() <= 1e-15 && self.b[i] > 0.0)
            {
                if let GaussianPrior::FullRank { precision } = &self.prior {
                    // Symmetric full-rank SLv2 (`C_i == 0`): exact linear bijection `u_idx = theta_idx + r * s_i / B_i`
                    let mut u_bounds = self.bounds.clone();
                    let mut gamma = vec![0.0; k];
                    let mut is_active = vec![false; self.n_bins()];
                    for (idx, &i) in self.active_bins.iter().enumerate() {
                        is_active[i] = true;
                        gamma[idx] = self.signal_nominal[i] / self.b[i];
                        let eps = if self.observed[i] == 0.0 { 0.0 } else { 1e-12 };
                        u_bounds[idx].0 = u_bounds[idx].0.max((-self.a[i] + eps) / self.b[i]);
                    }
                    let inactive_bins: Vec<usize> =
                        (0..self.n_bins()).filter(|&i| !is_active[i]).collect();
                    let mut q_gamma = vec![0.0; k];
                    let mut gamma_q_gamma = 0.0;
                    for a in 0..k {
                        let mut sum = 0.0;
                        for b in 0..k {
                            sum += precision[(a, b)] * gamma[b];
                        }
                        q_gamma[a] = sum;
                        gamma_q_gamma += gamma[a] * sum;
                    }
                    let p0 = start.unwrap_or(&self.initial);
                    let mut u0 = vec![0.0; k + 1];
                    let r0 = p0[k].clamp(u_bounds[k].0, u_bounds[k].1);
                    u0[k] = r0;
                    for (idx, &i) in self.active_bins.iter().enumerate() {
                        let ui = p0[idx] + r0 * self.signal_nominal[i] / self.b[i];
                        u0[idx] = ui.clamp(u_bounds[idx].0, u_bounds[idx].1);
                    }
                    let eval_fg_u = |u: &[f64]| -> (f64, Vec<f64>) {
                        let r = u[k];
                        let mut orig = vec![0.0; k + 1];
                        for idx in 0..k {
                            orig[idx] = u[idx] - r * gamma[idx];
                        }
                        orig[k] = r;
                        let (nll, g_orig) = self.nll_and_grad(&orig);
                        if !nll.is_finite() {
                            return (f64::INFINITY, vec![0.0; k + 1]);
                        }
                        let mut g_u = g_orig;
                        let shift_dr: f64 = (0..k).map(|idx| gamma[idx] * g_u[idx]).sum();
                        g_u[k] -= shift_dr;
                        (nll, g_u)
                    };
                    let eval_h_u = |u: &[f64]| -> DMatrix<f64> {
                        let r = u[k];
                        if !r.is_finite() {
                            return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                        }
                        let mut h = DMatrix::zeros(k + 1, k + 1);
                        for (idx, &i) in self.active_bins.iter().enumerate() {
                            let mu = self.a[i] + self.b[i] * u[idx];
                            let n = self.observed[i];
                            if !mu.is_finite() {
                                return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                            }
                            let wi = if n == 0.0 {
                                if mu < 0.0 {
                                    return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                                }
                                0.0
                            } else {
                                if mu <= 0.0 {
                                    return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                                }
                                n / (mu * mu)
                            };
                            for col in 0..k {
                                h[(idx, col)] = precision[(idx, col)];
                            }
                            h[(idx, idx)] += wi * self.b[i] * self.b[i];
                            h[(idx, k)] = -q_gamma[idx];
                            h[(k, idx)] = -q_gamma[idx];
                        }
                        let mut inactive_rr = 0.0;
                        for &i in &inactive_bins {
                            let s_i = self.signal_nominal[i];
                            let mu = r * s_i + self.a[i];
                            let n = self.observed[i];
                            if !mu.is_finite() {
                                return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                            }
                            let wi = if n == 0.0 {
                                if mu < 0.0 {
                                    return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                                }
                                0.0
                            } else {
                                if mu <= 0.0 {
                                    return DMatrix::from_element(k + 1, k + 1, f64::NAN);
                                }
                                n / (mu * mu)
                            };
                            inactive_rr += wi * s_i * s_i;
                        }
                        h[(k, k)] = gamma_q_gamma + inactive_rr;
                        if h.iter().all(|v| v.is_finite()) {
                            h
                        } else {
                            DMatrix::from_element(k + 1, k + 1, f64::NAN)
                        }
                    };
                    let mut res = minimize_objective(
                        &self.names,
                        &u0,
                        &u_bounds,
                        &[],
                        &[],
                        Some(&u0),
                        compute_covariance,
                        &eval_fg_u,
                        Some(&eval_h_u),
                    )?;
                    let r_hat = res.point[k];
                    for (pt, &g_idx) in res.point.iter_mut().zip(&gamma) {
                        *pt -= r_hat * g_idx;
                    }
                    res.values = res.point.clone();
                    if compute_covariance
                        && res.covariance.nrows() == k + 1
                        && res.covariance.iter().all(|v| v.is_finite())
                    {
                        let mut a = DMatrix::identity(k + 1, k + 1);
                        for (idx, &g_idx) in gamma.iter().enumerate() {
                            a[(idx, k)] = -g_idx;
                        }
                        let cov_orig = &a * &res.covariance * a.transpose();
                        res.covariance = (&cov_orig + cov_orig.transpose()) * 0.5;
                        for i in 0..=k {
                            let v = res.covariance[(i, i)];
                            res.errors[i] = if v.is_finite() && v >= 0.0 {
                                v.sqrt()
                            } else {
                                f64::NAN
                            };
                        }
                    }
                    return Ok(res);
                }
            }
        }

        let fixed: Vec<(String, f64)> = match fixed_r {
            Some(r) => vec![("r".to_string(), r)],
            None => Vec::new(),
        };
        let res = minimize_objective(
            &self.names,
            &self.initial,
            &self.bounds,
            &[],
            &fixed,
            start,
            compute_covariance,
            &|p| self.nll_and_grad(p),
            Some(&|p| self.hessian(p)),
        )?;
        // Fallback for skewed full-rank SLv2 free-r fit if an empty bin hit the `mu = 0` wall at r = 0:
        if fixed_r.is_none() && is_full_rank && !res.converged {
            if let Ok(r0_fit) = self.fit_from(Some(0.0), start, false) {
                if r0_fit.converged && r0_fit.nll.is_finite() {
                    let (_, g_r0) = self.nll_and_grad(&r0_fit.point);
                    // Check if moving r > 0 increases the profiled NLL (confirming r = 0 boundary optimum)
                    let dr = 1e-4;
                    let r_step_worse = self
                        .fit_from(Some(dr), Some(&r0_fit.point), false)
                        .is_ok_and(|f| f.converged && f.nll >= r0_fit.nll - 1e-12);
                    if g_r0[k].is_finite() && r_step_worse {
                        let mut out = r0_fit;
                        out.names = self.names.clone();
                        out.values = out.point.clone();
                        out.errors = vec![f64::NAN; k + 1];
                        out.covariance = DMatrix::from_element(k + 1, k + 1, f64::NAN);
                        if !out.at_bound.iter().any(|n| n == "r") {
                            out.at_bound.push("r".into());
                        }
                        return Ok(out);
                    }
                }
            }
        }
        Ok(res)
    }

    /// Asymptotic CLs upper limits (observed and 5 expected quantiles) for `SLv2`.
    pub fn limits(&self, cl: f64, prefit_asimov: bool, observed: bool) -> Result<Limits, String> {
        let k = self.n_nuisances();
        let is_convex = self.active_bins.iter().all(|&i| self.c[i].abs() <= 1e-15);
        let asimov = if prefit_asimov {
            let obs_a: Vec<f64> = self.a.iter().map(|&ai| ai.max(0.0)).collect();
            self.with_data(obs_a, Some(vec![0.0; k]))
        } else {
            let b_fit = self.fit_from(Some(0.0), None, false)?;
            if !b_fit.converged || !b_fit.nll.is_finite() {
                return Err(format!(
                    "Slv2Likelihood::limits: background-only fit (r = 0) did not converge ({})",
                    b_fit.message
                ));
            }
            let exp_b: Vec<f64> = self
                .expected(&b_fit.point)
                .into_iter()
                .map(|v| v.max(0.0))
                .collect();
            self.with_data(exp_b, Some(b_fit.point[..k].to_vec()))
        };
        let mut init_r0_data = self.initial.clone();
        init_r0_data[k] = 0.0;
        let mut init_r0_asimov = asimov.initial.clone();
        init_r0_asimov[k] = 0.0;
        init_r0_asimov[..k].copy_from_slice(&asimov.gobs[..k]);
        sl_asymptotic_limits(
            cl,
            observed,
            is_convex,
            k,
            &init_r0_data,
            &init_r0_asimov,
            &|fr, st| self.fit_from(fr, st, false),
            &|fr, st| asimov.fit_from(fr, st, false),
        )
    }

    /// Asymptotic discovery significance ($q_0$, $Z$, $p_0$) for `SLv2`.
    pub fn significance(&self, expected: bool, expect_signal: f64) -> Result<Significance, String> {
        let k = self.n_nuisances();
        let is_convex = self.active_bins.iter().all(|&i| self.c[i].abs() <= 1e-15);
        let model = if expected {
            let obs_a: Vec<f64> = (0..self.n_bins())
                .map(|i| (self.a[i] + expect_signal * self.signal_nominal[i]).max(0.0))
                .collect();
            self.with_data(obs_a, Some(vec![0.0; k]))
        } else {
            self.clone()
        };
        let mut init_r0 = model.initial.clone();
        init_r0[k] = 0.0;
        sl_significance(k, &init_r0, is_convex, &|fr, st| {
            model.fit_from(fr, st, false)
        })
    }
}

// ============================================================================
// CompositeSlLikelihood: L^expt (Model) x L^simpl (Gaussian / SLv1 / SLv2)
// ============================================================================

#[derive(Debug, Clone)]
enum CompiledBlock {
    MultivariateGaussian {
        name: String,
        param_indices: Vec<usize>,
        observed: Vec<f64>,
        precision: DMatrix<f64>,
    },
    Slv1 {
        name: String,
        param_indices: Vec<usize>,
        signal_templates: Vec<Vec<f64>>,
        likelihood: Slv1Likelihood,
        nuis_offset: usize,
    },
    Slv2 {
        name: String,
        param_indices: Vec<usize>,
        signal_templates: Vec<Vec<f64>>,
        likelihood: Slv2Likelihood,
        nuis_offset: usize,
    },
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
        self.blocks
            .iter()
            .map(|b| match b {
                CompiledBlock::MultivariateGaussian { name, .. }
                | CompiledBlock::Slv1 { name, .. }
                | CompiledBlock::Slv2 { name, .. } => name.as_str(),
            })
            .collect()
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
        let mut indices = Vec::with_capacity(param_names.len());
        for pn in param_names {
            let idx = self.model.names.iter().position(|n| n == pn).ok_or_else(|| {
                format!(
                    "CompositeSlLikelihood block '{block_name}': shared parameter '{pn}' not found in Model::names"
                )
            })?;
            indices.push(idx);
        }
        Ok(indices)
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
        if observed.len() != d {
            return Err(format!(
                "CompositeSlLikelihood Gaussian block '{name}': observed len {} != param_names len {d}",
                observed.len()
            ));
        }
        if covariance.nrows() != d || covariance.ncols() != d {
            return Err(format!(
                "CompositeSlLikelihood Gaussian block '{name}': covariance shape {:?} != ({d}, {d})",
                covariance.shape()
            ));
        }
        if observed.iter().any(|v| !v.is_finite()) || covariance.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "CompositeSlLikelihood Gaussian block '{name}': non-finite observed or covariance"
            ));
        }
        let param_indices = self.resolve_params(&name, &param_names)?;
        let sym = (&covariance + covariance.transpose()) * 0.5;
        let eig = sym.symmetric_eigen();
        let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let min_ev = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        if !(max_ev > 0.0 && min_ev > 1e-12 * max_ev) {
            return Err(format!(
                "CompositeSlLikelihood Gaussian block '{name}': covariance must be strictly positive definite (min eigenvalue {min_ev})"
            ));
        }
        let mut precision = DMatrix::zeros(d, d);
        for k in 0..d {
            let v = eig.eigenvectors.column(k);
            precision += (v * v.transpose()) * (1.0 / eig.eigenvalues[k]);
        }
        precision = (&precision + precision.transpose()) * 0.5;
        self.blocks.push(CompiledBlock::MultivariateGaussian {
            name,
            param_indices,
            observed,
            precision,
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
        self.add_slv1_multi_poi_block(
            name,
            vec![poi_name.into()],
            vec![sl.signal_nominal.clone()],
            sl,
        )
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
        let name = name.into();
        let likelihood = Slv1Likelihood::new(sl)?;
        if signal_templates.len() != param_names.len() {
            return Err(format!(
                "CompositeSlLikelihood SLv1 block '{name}': signal_templates len {} != param_names len {}",
                signal_templates.len(),
                param_names.len()
            ));
        }
        for (a, tpl) in signal_templates.iter().enumerate() {
            if tpl.len() != likelihood.n_bins() {
                return Err(format!(
                    "CompositeSlLikelihood SLv1 block '{name}': template[{a}] len {} != n_bins {}",
                    tpl.len(),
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
        self.blocks.push(CompiledBlock::Slv1 {
            name,
            param_indices,
            signal_templates,
            likelihood,
            nuis_offset,
        });
        Ok(self)
    }

    /// Attach an external `SLv2` cubic-moment block whose nominal signal template scales linearly
    /// with shared parameter `poi_name` in `Model::names`.
    pub fn add_slv2_block(
        &mut self,
        name: impl Into<String>,
        poi_name: impl Into<String>,
        sl: &SimplifiedLikelihood,
    ) -> Result<&mut Self, String> {
        self.add_slv2_multi_poi_block(
            name,
            vec![poi_name.into()],
            vec![sl.signal_nominal.clone()],
            sl,
        )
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
        let name = name.into();
        let likelihood = Slv2Likelihood::new(sl)?;
        if signal_templates.len() != param_names.len() {
            return Err(format!(
                "CompositeSlLikelihood SLv2 block '{name}': signal_templates len {} != param_names len {}",
                signal_templates.len(),
                param_names.len()
            ));
        }
        for (a, tpl) in signal_templates.iter().enumerate() {
            if tpl.len() != likelihood.n_bins() {
                return Err(format!(
                    "CompositeSlLikelihood SLv2 block '{name}': template[{a}] len {} != n_bins {}",
                    tpl.len(),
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
        self.blocks.push(CompiledBlock::Slv2 {
            name,
            param_indices,
            signal_templates,
            likelihood,
            nuis_offset,
        });
        Ok(self)
    }

    /// Joint negative log-likelihood at `params`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_and_grad(params).0
    }

    /// Joint negative log-likelihood and exact analytic gradient at `params`.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        let total_n = self.names.len();
        if params.len() != total_n {
            return (f64::INFINITY, vec![0.0; params.len()]);
        }
        let n_model = self.model.names.len();
        let (mut nll, model_grad) = self.model.nll_and_grad(&params[..n_model]);
        if !nll.is_finite() {
            return (f64::INFINITY, vec![0.0; total_n]);
        }
        let mut grad = vec![0.0; total_n];
        grad[..n_model].copy_from_slice(&model_grad);

        for block in &self.blocks {
            match block {
                CompiledBlock::MultivariateGaussian {
                    param_indices,
                    observed,
                    precision,
                    ..
                } => {
                    let d = param_indices.len();
                    let diff: Vec<f64> = (0..d)
                        .map(|a| params[param_indices[a]] - observed[a])
                        .collect();
                    for a in 0..d {
                        let mut q_a = 0.0;
                        for b in 0..d {
                            q_a += precision[(a, b)] * diff[b];
                        }
                        nll += 0.5 * diff[a] * q_a;
                        grad[param_indices[a]] += q_a;
                    }
                }
                CompiledBlock::Slv1 {
                    param_indices,
                    signal_templates,
                    likelihood,
                    nuis_offset,
                    ..
                } => {
                    let nb = likelihood.n_bins();
                    let k = likelihood.n_nuisances();
                    let mut sig_eff = vec![0.0; nb];
                    for (a, &p_idx) in param_indices.iter().enumerate() {
                        let pv = params[p_idx];
                        for i in 0..nb {
                            sig_eff[i] += pv * signal_templates[a][i];
                        }
                    }
                    let (bnll, pull, g_nuis) = likelihood.nll_and_grad_with_signal(
                        &sig_eff,
                        &params[*nuis_offset..*nuis_offset + k],
                    );
                    if !bnll.is_finite() {
                        return (f64::INFINITY, vec![0.0; total_n]);
                    }
                    nll += bnll;
                    for (a, &p_idx) in param_indices.iter().enumerate() {
                        let mut da = 0.0;
                        for i in 0..nb {
                            da += pull[i] * signal_templates[a][i];
                        }
                        grad[p_idx] += da;
                    }
                    for j in 0..k {
                        grad[*nuis_offset + j] += g_nuis[j];
                    }
                }
                CompiledBlock::Slv2 {
                    param_indices,
                    signal_templates,
                    likelihood,
                    nuis_offset,
                    ..
                } => {
                    let nb = likelihood.n_bins();
                    let k = likelihood.n_nuisances();
                    let mut sig_eff = vec![0.0; nb];
                    for (a, &p_idx) in param_indices.iter().enumerate() {
                        let pv = params[p_idx];
                        for i in 0..nb {
                            sig_eff[i] += pv * signal_templates[a][i];
                        }
                    }
                    let (bnll, pull, g_nuis) = likelihood.nll_and_grad_with_signal(
                        &sig_eff,
                        &params[*nuis_offset..*nuis_offset + k],
                    );
                    if !bnll.is_finite() {
                        return (f64::INFINITY, vec![0.0; total_n]);
                    }
                    nll += bnll;
                    for (a, &p_idx) in param_indices.iter().enumerate() {
                        let mut da = 0.0;
                        for i in 0..nb {
                            da += pull[i] * signal_templates[a][i];
                        }
                        grad[p_idx] += da;
                    }
                    for j in 0..k {
                        grad[*nuis_offset + j] += g_nuis[j];
                    }
                }
            }
        }

        if !nll.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return (f64::INFINITY, vec![0.0; total_n]);
        }
        (nll, grad)
    }

    /// Joint L-BFGS-B + Newton maximum-likelihood fit across the full `Model` and all attached
    /// external simplified-likelihood blocks.
    pub fn fit(&self, fixed: &[(String, f64)], start: Option<&[f64]>) -> Result<FitResult, String> {
        minimize_objective(
            &self.names,
            &self.initial,
            &self.bounds,
            &self.model.constant,
            fixed,
            start,
            true,
            &|p| self.nll_and_grad(p),
            None,
        )
    }
}
