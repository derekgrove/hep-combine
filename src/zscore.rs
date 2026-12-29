//! How far each bin's observed count is from its post-fit prediction, as a signed z-score, and the fit's
//! saturated chi-square: hep-combine's own, stated definition.
//!
//! For a bin with post-fit background b +- s and n observed events, the prediction is Poisson(n | mu) with mu drawn
//! from a Gaussian(b, s) truncated at 0. Integrating over mu with 4-panel x 16-point composite Gauss-Legendre
//! quadrature in log-shifted density (no toys, so no randomness):
//!
//! ```text
//! p_excess  = P(N >= n),  p_deficit = P(N <= n);
//! z = +Phi^-1(1 - p_excess) when n > b, -Phi^-1(1 - p_deficit) when n < b (0 when either p >= 0.5).
//! ```
//!
//! The saturated chi-square of a bin is `2 (mu - n + n log(n / mu))`, the Poisson deviance, where `mu` is
//! `total` (signal + background) for `"fit_s"` and `total_background` for `"fit_b"` / `"prefit"`; the total is its sum.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use nalgebra::DMatrix;
use serde_json::{json, Map, Value};
use statrs::function::gamma::{gamma_lr, gamma_ur};

use crate::diagnostics::Diagnostics;
use crate::pyfmt::g;
use crate::stats::norm_isf;

/// The normalised Hermite function of order n at x (He_n(x) / sqrt(n! sqrt(2 pi))), by its recurrence (NumPy's
/// `_normed_hermite_e_n`).
fn normed_hermite_e(x: f64, n: usize) -> f64 {
    let norm = 1.0 / (2.0 * std::f64::consts::PI).sqrt().sqrt();
    if n == 0 {
        return norm;
    }
    let (mut c0, mut c1) = (0.0, norm);
    let mut nd = n as f64;
    for _ in 0..n - 1 {
        let tmp = c0;
        c0 = -c1 * ((nd - 1.0) / nd).sqrt();
        c1 = tmp + c1 * x * (1.0 / nd).sqrt();
        nd -= 1.0;
    }
    c0 + c1 * x
}

/// Gauss-Hermite nodes and weights for the weight exp(-x^2 / 2), as NumPy's `hermegauss(deg)` computes them: the
/// eigenvalues of the symmetric companion (Jacobi) matrix, one Newton step, then weights 1 / He_{n-1}(x)^2
/// symmetrised and scaled to sum to sqrt(2 pi).
pub fn hermegauss(deg: usize) -> (Vec<f64>, Vec<f64>) {
    let jacobi = DMatrix::from_fn(deg, deg, |r, c| {
        if r + 1 == c || c + 1 == r {
            (r.max(c) as f64).sqrt()
        } else {
            0.0
        }
    });
    let mut x: Vec<f64> = jacobi
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .copied()
        .collect();
    x.sort_by(f64::total_cmp);
    for xi in x.iter_mut() {
        let dy = normed_hermite_e(*xi, deg);
        let df = normed_hermite_e(*xi, deg - 1) * (deg as f64).sqrt();
        *xi -= dy / df;
    }
    let fm: Vec<f64> = x.iter().map(|&xi| normed_hermite_e(xi, deg - 1)).collect();
    let largest = fm.iter().fold(0.0f64, |a, b| a.max(b.abs()));
    let w: Vec<f64> = fm.iter().map(|f| 1.0 / (f / largest).powi(2)).collect();
    let w: Vec<f64> = (0..deg).map(|i| (w[i] + w[deg - 1 - i]) / 2.0).collect();
    let x: Vec<f64> = (0..deg).map(|i| (x[i] - x[deg - 1 - i]) / 2.0).collect();
    let total: f64 = w.iter().sum();
    let scale = (2.0 * std::f64::consts::PI).sqrt() / total;
    (x, w.iter().map(|w| w * scale).collect())
}

/// Gauss–Legendre nodes and weights on `[-1, 1]` of order `deg`, via the Golub–Welsch Jacobi matrix.
fn gauss_legendre(deg: usize) -> (Vec<f64>, Vec<f64>) {
    let jacobi = DMatrix::from_fn(deg, deg, |r, c| {
        if r + 1 == c || c + 1 == r {
            let k = r.max(c) as f64;
            k / (4.0 * k * k - 1.0).sqrt()
        } else {
            0.0
        }
    });
    let eig = jacobi.symmetric_eigen();
    let mut order: Vec<usize> = (0..deg).collect();
    order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
    let x: Vec<f64> = order.iter().map(|&i| eig.eigenvalues[i]).collect();
    let w: Vec<f64> = order
        .iter()
        .map(|&i| 2.0 * eig.eigenvectors[(0, i)].powi(2))
        .collect();
    (x, w)
}

/// 16-point Gauss–Legendre nodes and weights on `[-1, 1]` cached once for smooth truncated-normal
/// integration (`REV-STAT-07.6a`).
fn gl16() -> &'static (Vec<f64>, Vec<f64>) {
    static GL: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    GL.get_or_init(|| gauss_legendre(16))
}

/// P(N >= n) for N ~ Poisson(mu) (scipy's `poisson.sf(n - 1, mu)`).
fn poisson_at_least(n: f64, mu: f64) -> f64 {
    // n need not be a whole number (an Asimov observation): P(N >= n) = P(N >= floor(n)) as scipy's
    // poisson.sf(n - 1, mu) has it, which is 1 for n < 1
    if n.floor() <= 0.0 {
        1.0
    } else {
        gamma_lr(n.floor(), mu)
    }
}

/// P(N <= n) for N ~ Poisson(mu) (scipy's `poisson.cdf(n, mu)`).
fn poisson_at_most(n: f64, mu: f64) -> f64 {
    if n < 0.0 {
        0.0
    } else {
        gamma_ur(n.floor() + 1.0, mu)
    }
}

/// The z-score of `n` observed against a prediction `b` +- `s`, and `(p_excess, p_deficit)`.
///
/// Guards `s <= 0` with exact Poisson tails (no `NaN` at `b = s = 0`) and integrates the
/// zero-truncated Gaussian `Normal(b, s | mu > 0)` smoothly over `[max(-b/s, -9.5), sqrt(peak^2 + 84)]`
/// using 4-panel × 16-point composite Gauss–Legendre quadrature in log-shifted density so the
/// result is machine-accurate (`~1e-15`), $C^\infty$, and strictly monotone in `b` (`REV-STAT-07.6a`).
pub fn bin_z(n: f64, b: f64, s: f64) -> (f64, f64, f64) {
    if !n.is_finite() || n < 0.0 || !b.is_finite() || s.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (p_excess, p_deficit) = if !(s > 0.0 && s.is_finite()) {
        let mu = b.max(1e-12);
        (poisson_at_least(n, mu), poisson_at_most(n, mu))
    } else {
        let a = -b / s;
        let z_peak = a.max(0.0);
        let z_lo = a.max(-9.5);
        let z_hi = (z_peak * z_peak + 84.0).sqrt();
        let (x16, w16) = gl16();
        const PANELS: usize = 4;
        let panel_w = (z_hi - z_lo) / PANELS as f64;
        let mut total = 0.0;
        let mut p_ex = 0.0;
        let mut p_def = 0.0;
        for p in 0..PANELS {
            let p_lo = z_lo + panel_w * p as f64;
            let mid = p_lo + 0.5 * panel_w;
            let half = 0.5 * panel_w;
            for (&xi, &wi) in x16.iter().zip(w16) {
                let z = mid + half * xi;
                let w = half * wi * (-0.5 * (z * z - z_peak * z_peak)).exp();
                let mu = (b + s * z).max(1e-12);
                total += w;
                p_ex += w * poisson_at_least(n, mu);
                p_def += w * poisson_at_most(n, mu);
            }
        }
        if total > 0.0 {
            (p_ex / total, p_def / total)
        } else {
            let mu = b.max(1e-12);
            (poisson_at_least(n, mu), poisson_at_most(n, mu))
        }
    };
    if n > b && p_excess < 0.5 {
        return (
            norm_isf(p_excess.max(f64::MIN_POSITIVE)),
            p_excess,
            p_deficit,
        );
    }
    if n < b && p_deficit < 0.5 {
        return (
            -norm_isf(p_deficit.max(f64::MIN_POSITIVE)),
            p_excess,
            p_deficit,
        );
    }
    (0.0, p_excess, p_deficit)
}

/// One bin's comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct ZRow {
    /// The bin.
    pub bin: String,
    /// Observed count.
    pub n: f64,
    /// Post-fit background.
    pub b: f64,
    /// Its uncertainty.
    pub b_err: f64,
    /// The signed z-score.
    pub z: f64,
    /// P(N >= n).
    pub p_excess: f64,
    /// P(N <= n).
    pub p_deficit: f64,
    /// The bin's saturated chi-square, `2 (mu - n + n log(n / mu))` (using `total` for `"fit_s"`
    /// and `total_background` for `"fit_b"` / `"prefit"`).
    pub sat_chi2: f64,
}

/// Every unmasked bin's z-score, largest |z| first, and the saturated chi-square.
#[derive(Debug, Clone, PartialEq)]
pub struct ZScores {
    /// The unmasked bins, largest |z| first.
    pub rows: Vec<ZRow>,
    /// The sum of the unmasked bins' saturated chi-squares.
    pub saturated_chi2: f64,
    /// The number of unmasked bins included in `saturated_chi2`.
    pub ndof_bins: usize,
    /// Number of masked bins excluded from `rows`, `saturated_chi2`, and `ndof_bins`.
    pub masked_bins: usize,
}

/// The z-scores against the total background of fit `which` ("fit_b", "fit_s" or "prefit"), and
/// the saturated chi-square deviance (against `total` for `"fit_s"` and `total_background`
/// otherwise, `INF-13`).
///
/// Masked bins (`diag.masked_bins[i] == true`) are excluded from `rows`, `saturated_chi2`,
/// and `ndof_bins` so hidden signal-region observations neither leak nor distort the fit summary.
/// Returns an error if any unmasked bin has a negative/non-finite observation, non-finite
/// prediction/uncertainty, negative expected yield, or `n > 0` with non-positive expected yield.
pub fn zscores(diag: &Diagnostics, which: &str) -> Result<ZScores, String> {
    let fit = diag
        .yields_of(which)
        .ok_or_else(|| format!("no {which} in these diagnostics"))?;
    let mut masked_bins = 0usize;
    let mut rows: Vec<ZRow> = Vec::new();
    for (i, bin) in diag.bins.iter().enumerate() {
        if diag.masked_bins.get(i).copied().unwrap_or(false) {
            masked_bins += 1;
            continue;
        }
        let n = diag.data[i];
        crate::diagnostics::try_garwood(n)
            .map_err(|e| format!("zscores: invalid observation in bin '{bin}': {e}"))?;
        let [bkg, err] = fit.bins[i].total_background;
        let exp = if which == "fit_s" {
            fit.bins[i].total[0]
        } else {
            bkg
        };
        if !bkg.is_finite() || !err.is_finite() || !exp.is_finite() {
            return Err(format!(
                "zscores: non-finite prediction or uncertainty in bin '{bin}' (b = {bkg}, b_err = {err}, expected = {exp})"
            ));
        }
        if bkg < 0.0 || exp < 0.0 {
            return Err(format!(
                "zscores: negative expected yield in bin '{bin}' (b = {bkg}, expected = {exp})"
            ));
        }
        if n > 0.0 && exp <= 0.0 {
            return Err(format!(
                "zscores: non-positive expected yield ({exp}) in bin '{bin}' with observed count {n} > 0 (saturated chi-square is undefined)"
            ));
        }
        let (z, p_excess, p_deficit) = bin_z(n, bkg, err);
        let log_term = if n > 0.0 { n * (n / exp).ln() } else { 0.0 };
        rows.push(ZRow {
            bin: bin.clone(),
            n,
            b: bkg,
            b_err: err,
            z,
            p_excess,
            p_deficit,
            sat_chi2: 2.0 * (exp - n + log_term),
        });
    }
    rows.sort_by(|a, b| b.z.abs().total_cmp(&a.z.abs())); // stable: ties keep the card's order
    let saturated_chi2 = rows.iter().map(|r| r.sat_chi2).sum();
    let ndof_bins = rows.len();
    Ok(ZScores {
        rows,
        saturated_chi2,
        ndof_bins,
        masked_bins,
    })
}

/// The table `zscores.txt` holds: rank, bin, n, b, b error, z, saturated chi-square (the `top` first, or all),
/// and the total.
pub fn table(result: &ZScores, top: Option<usize>) -> String {
    let mut lines = vec![format!(
        "{:>4} {:55} {:>7} {:>10} {:>9} {:>7} {:>9}",
        "rank", "bin", "n", "b", "b err", "z", "sat chi2"
    )];
    let shown = top.unwrap_or(result.rows.len()).min(result.rows.len());
    for (i, r) in result.rows[..shown].iter().enumerate() {
        lines.push(format!(
            "{:4} {:55} {:7.0} {:10.3} {:9.3} {:+7.2} {:9.3}",
            i + 1,
            r.bin,
            r.n,
            r.b,
            r.b_err,
            r.z,
            r.sat_chi2
        ));
    }
    if result.masked_bins > 0 {
        lines.push(format!(
            "saturated chi-square total {:.2} over {} bins ({} masked bin(s) excluded)",
            result.saturated_chi2, result.ndof_bins, result.masked_bins
        ));
    } else {
        lines.push(format!(
            "saturated chi-square total {:.2} over {} bins",
            result.saturated_chi2, result.ndof_bins
        ));
    }
    lines.join("\n")
}

// ---- Goodness-of-Fit (GoF) JSON aggregator (`combineTool.py -M CollectGoodnessOfFit`) ----

/// Empirical quantiles of a Goodness-of-Fit toy test-statistic distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GofQuantiles {
    /// 2.5% quantile (-2 sigma).
    pub q025: f64,
    /// 16% quantile (-1 sigma).
    pub q16: f64,
    /// 50% quantile (median).
    pub q50: f64,
    /// 84% quantile (+1 sigma).
    pub q84: f64,
    /// 97.5% quantile (+2 sigma).
    pub q975: f64,
}

impl GofQuantiles {
    /// Compute linearly interpolated empirical quantiles from `samples`. Returns `None` if `samples` is empty.
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(f64::total_cmp);
        Some(GofQuantiles {
            q025: quantile_sorted(&sorted, 0.025),
            q16: quantile_sorted(&sorted, 0.16),
            q50: quantile_sorted(&sorted, 0.50),
            q84: quantile_sorted(&sorted, 0.84),
            q975: quantile_sorted(&sorted, 0.975),
        })
    }

    /// Serialize to JSON (`{"0.025": .., "0.16": .., "0.5": .., "0.84": .., "0.975": ..}`).
    pub fn to_json(&self) -> Value {
        json!({
            "0.025": gof_json_num(self.q025),
            "0.16": gof_json_num(self.q16),
            "0.5": gof_json_num(self.q50),
            "0.84": gof_json_num(self.q84),
            "0.975": gof_json_num(self.q975),
        })
    }
}

/// Goodness-of-Fit summary compatible with `combineTool.py -M CollectGoodnessOfFit` (`gof.json`) and `plotGof.py`.
///
/// The emitted JSON preserves Combine's exact schema:
/// ```json
/// {
///   "125.0": {
///     "obs": [142.8],
///     "toy": [118.4, 131.2, 149.7],
///     "p": 0.3333333333333333,
///     "p_err": 0.2721655269759087,
///     "algo": "saturated",
///     "n_toys": 3,
///     "n_dropped": 0,
///     "quantiles": {"0.025": ..., "0.16": ..., "0.5": ..., "0.84": ..., "0.975": ...}
///   }
/// }
/// ```
/// while [`GofSummary::from_json`] seamlessly reads both Combine's minimal `gof.json` (containing only `"obs"`,
/// `"toy"`, and optionally `"p"`) and `hep-combine`'s enriched format.
#[derive(Debug, Clone, PartialEq)]
pub struct GofSummary {
    /// Mass hypothesis (`mh`, Combine's default `120.0`).
    pub mass: f64,
    /// Test-statistic algorithm name (`"saturated"`, `"KS"`, `"AD"`).
    pub algo: String,
    /// Observed test-statistic value $t_{\mathrm{obs}}$.
    pub obs: f64,
    /// Valid toy test-statistic values $\{t_k\}$ (excluding failed toys with $t_k < -0.5$ or non-finite values,
    /// matching `CollectGoodnessOfFit`).
    pub toys: Vec<f64>,
    /// Number of failed/unphysical toy entries filtered out ($t_k < -0.5$ or non-finite).
    pub n_dropped: usize,
    /// Empirical tail probability $p = N(t_k \ge t_{\mathrm{obs}}) / N_{\mathrm{toys}}$ (`None` when `toys` is empty,
    /// avoiding `CollectGoodnessOfFit`'s `ZeroDivisionError`).
    pub p_value: Option<f64>,
    /// Binomial standard error $\sqrt{p(1-p)/N_{\mathrm{toys}}}$ (`None` when `toys` is empty).
    pub p_value_err: Option<f64>,
    /// Empirical quantiles of `toys` (`None` when `toys` is empty).
    pub quantiles: Option<GofQuantiles>,
}

impl GofSummary {
    /// Construct a `GofSummary` from an observed test statistic and raw toy values, filtering failed toys
    /// (`t < -0.5` or non-finite, matching Combine's `CollectGoodnessOfFit`).
    pub fn new(mass: f64, algo: impl Into<String>, obs: f64, raw_toys: &[f64]) -> Self {
        let mut toys = Vec::with_capacity(raw_toys.len());
        let mut n_dropped = 0usize;
        for &t in raw_toys {
            if t.is_finite() && t >= -0.5 {
                toys.push(t);
            } else {
                n_dropped += 1;
            }
        }
        let mut summary = GofSummary {
            mass,
            algo: algo.into(),
            obs,
            toys,
            n_dropped,
            p_value: None,
            p_value_err: None,
            quantiles: None,
        };
        summary.recompute();
        summary
    }

    /// Append an additional batch of raw toy evaluations and recompute `p_value`, `p_value_err`, and `quantiles`.
    pub fn merge(&mut self, more_toys: &[f64]) {
        for &t in more_toys {
            if t.is_finite() && t >= -0.5 {
                self.toys.push(t);
            } else {
                self.n_dropped += 1;
            }
        }
        self.recompute();
    }

    /// Recompute `p_value`, `p_value_err`, and `quantiles` from `obs` and `toys`.
    pub fn recompute(&mut self) {
        if self.toys.is_empty() || !self.obs.is_finite() {
            self.p_value = None;
            self.p_value_err = None;
        } else {
            let n = self.toys.len() as f64;
            let tail = self.toys.iter().filter(|&&t| t >= self.obs).count() as f64;
            let p = tail / n;
            self.p_value = Some(p);
            self.p_value_err = Some((p * (1.0 - p) / n).max(0.0).sqrt());
        }
        self.quantiles = GofQuantiles::from_samples(&self.toys);
    }

    /// Aggregate `(mass, i_toy, limit)` rows as emitted by `GoodnessOfFit` `limit` trees:
    /// `i_toy <= 0` gives the observed value and `i_toy > 0` gives toys (filtering `limit < -0.5`).
    pub fn collect_from_rows(
        rows: &[(f64, i32, f64)],
        algo: impl Into<String>,
    ) -> Result<Vec<Self>, String> {
        let algo = algo.into();
        // Group by mass key string (preserving ascending mass order).
        let mut by_mass: BTreeMap<u64, (f64, Option<f64>, Vec<f64>)> = BTreeMap::new();
        for &(mass, i_toy, val) in rows {
            if !mass.is_finite() {
                return Err("CollectGoodnessOfFit: non-finite mass value".into());
            }
            let key = mass.to_bits();
            let entry = by_mass
                .entry(key)
                .or_insert_with(|| (mass, None, Vec::new()));
            if i_toy <= 0 {
                if val.is_finite() {
                    entry.1 = Some(val);
                }
            } else {
                entry.2.push(val);
            }
        }
        let mut out = Vec::new();
        for (_, (mass, obs, toys)) in by_mass {
            let obs = obs.ok_or_else(|| {
                format!(
                    "CollectGoodnessOfFit: missing observed entry (iToy <= 0) for mass {}",
                    format_mass_key(mass)
                )
            })?;
            out.push(GofSummary::new(mass, algo.clone(), obs, &toys));
        }
        out.sort_by(|a, b| a.mass.total_cmp(&b.mass));
        Ok(out)
    }

    /// Stringified mass key matching Combine's `str(float(mh))` (`125.0` -> `"125.0"`).
    pub fn mass_key(&self) -> String {
        format_mass_key(self.mass)
    }

    /// Serialize this mass point's inner JSON object (suitable as a value inside `gof.json`).
    pub fn entry_to_json(&self) -> Value {
        let mut m = Map::new();
        m.insert("obs".into(), json!([gof_json_num(self.obs)]));
        m.insert(
            "toy".into(),
            Value::Array(self.toys.iter().copied().map(gof_json_num).collect()),
        );
        m.insert(
            "p".into(),
            self.p_value.map(gof_json_num).unwrap_or(Value::Null),
        );
        m.insert(
            "p_err".into(),
            self.p_value_err.map(gof_json_num).unwrap_or(Value::Null),
        );
        m.insert("algo".into(), json!(self.algo));
        m.insert("n_toys".into(), json!(self.toys.len()));
        m.insert("n_dropped".into(), json!(self.n_dropped));
        if let Some(q) = &self.quantiles {
            m.insert("quantiles".into(), q.to_json());
        }
        Value::Object(m)
    }

    /// Serialize as a full top-level `gof.json` object keyed by `self.mass_key()`.
    pub fn to_json(&self) -> Value {
        let mut root = Map::new();
        root.insert(self.mass_key(), self.entry_to_json());
        Value::Object(root)
    }

    /// Parse a single mass point from a `gof.json` `Value` (either top-level `{mass: {...}}` or a bare entry object).
    /// When `mass` is `None`, selects the sole mass entry in the file (or errors if multiple exist).
    pub fn from_json(value: &Value, mass: Option<&str>) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "gof.json: top-level value must be a JSON object".to_string())?;
        // Bare entry object (has "obs" directly at top level).
        if obj.contains_key("obs") && !obj["obs"].is_object() {
            let m = mass.and_then(|s| s.parse::<f64>().ok()).unwrap_or(120.0);
            return parse_gof_entry(m, obj);
        }
        let (key, entry) = match mass {
            Some(target) => {
                if let Some(v) = obj.get(target) {
                    (target.to_string(), v)
                } else if let Ok(tf) = target.parse::<f64>() {
                    obj.iter()
                        .find(|(k, _)| {
                            k.parse::<f64>()
                                .is_ok_and(|kf| (kf - tf).abs() <= 1e-6 * tf.abs().max(1.0))
                        })
                        .map(|(k, v)| (k.clone(), v))
                        .ok_or_else(|| {
                            let avail: Vec<&str> = obj.keys().map(String::as_str).collect();
                            format!(
                                "gof.json: mass '{target}' not found (available: {})",
                                avail.join(", ")
                            )
                        })?
                } else {
                    let avail: Vec<&str> = obj.keys().map(String::as_str).collect();
                    return Err(format!(
                        "gof.json: mass '{target}' not found (available: {})",
                        avail.join(", ")
                    ));
                }
            }
            None => {
                if obj.is_empty() {
                    return Err("gof.json: empty JSON object".into());
                }
                if obj.len() > 1 {
                    let avail: Vec<&str> = obj.keys().map(String::as_str).collect();
                    return Err(format!(
                        "gof.json contains multiple masses ({}); specify which mass to read",
                        avail.join(", ")
                    ));
                }
                let (k, v) = obj
                    .iter()
                    .next()
                    .ok_or_else(|| "gof.json: empty JSON object".to_string())?;
                (k.clone(), v)
            }
        };
        let mass_val = key
            .parse::<f64>()
            .map_err(|_| format!("gof.json: mass key '{key}' is not a number"))?;
        let entry_obj = entry
            .as_object()
            .ok_or_else(|| format!("gof.json: entry for mass '{key}' must be an object"))?;
        parse_gof_entry(mass_val, entry_obj)
    }

    /// Parse all mass points from a multi-mass `gof.json` `Value`.
    pub fn from_json_all(value: &Value) -> Result<Vec<Self>, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "gof.json: top-level value must be a JSON object".to_string())?;
        if obj.contains_key("obs") && !obj["obs"].is_object() {
            return Ok(vec![parse_gof_entry(120.0, obj)?]);
        }
        let mut out = Vec::with_capacity(obj.len());
        for (k, v) in obj {
            let m = k
                .parse::<f64>()
                .map_err(|_| format!("gof.json: mass key '{k}' is not a number"))?;
            let entry = v
                .as_object()
                .ok_or_else(|| format!("gof.json: entry for mass '{k}' must be an object"))?;
            out.push(parse_gof_entry(m, entry)?);
        }
        out.sort_by(|a, b| a.mass.total_cmp(&b.mass));
        Ok(out)
    }

    /// Read one mass point from a `gof.json` file on disk.
    pub fn read_json(path: &Path, mass: Option<&str>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let val: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&val, mass)
    }

    /// Write this `GofSummary` to `path` as pretty-printed `gof.json`.
    pub fn write_json(&self, path: &Path) -> Result<(), String> {
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Read all mass points from a `gof.json` file on disk.
    pub fn read_all_json(path: &Path) -> Result<Vec<Self>, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let val: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json_all(&val)
    }

    /// Write multiple mass points into one combined `gof.json` file.
    pub fn write_all_json(summaries: &[Self], path: &Path) -> Result<(), String> {
        let mut root = Map::new();
        for s in summaries {
            root.insert(s.mass_key(), s.entry_to_json());
        }
        let text = serde_json::to_string_pretty(&Value::Object(root))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
    }

    /// One-line human-readable summary.
    pub fn summary_line(&self) -> String {
        match (self.p_value, self.p_value_err) {
            (Some(p), Some(e)) => format!(
                "GoF ({}, m={}): obs = {}, toys = {}, p = {:.4} +/- {:.4}",
                self.algo,
                self.mass_key(),
                g(self.obs, 4),
                self.toys.len(),
                p,
                e
            ),
            _ => format!(
                "GoF ({}, m={}): obs = {}, toys = {} (no p-value)",
                self.algo,
                self.mass_key(),
                g(self.obs, 4),
                self.toys.len()
            ),
        }
    }
}

fn parse_gof_entry(mass: f64, obj: &Map<String, Value>) -> Result<GofSummary, String> {
    let obs = match obj.get("obs") {
        Some(Value::Array(arr)) => arr
            .first()
            .and_then(Value::as_f64)
            .ok_or_else(|| "gof.json: 'obs' array is empty or non-numeric".to_string())?,
        Some(Value::Number(n)) => n
            .as_f64()
            .ok_or_else(|| "gof.json: 'obs' is not a valid f64".to_string())?,
        _ => return Err("gof.json: missing 'obs' field".into()),
    };
    let toys_val = obj.get("toy").or_else(|| obj.get("toys"));
    let mut raw_toys = Vec::new();
    if let Some(Value::Array(arr)) = toys_val {
        for v in arr {
            if let Some(x) = v.as_f64() {
                raw_toys.push(x);
            }
        }
    } else if toys_val.is_some() {
        return Err("gof.json: 'toy' must be a JSON array".into());
    }
    let algo = obj
        .get("algo")
        .and_then(Value::as_str)
        .unwrap_or("saturated")
        .to_string();
    let mut summary = GofSummary::new(mass, algo, obs, &raw_toys);
    if let Some(d) = obj.get("n_dropped").and_then(Value::as_u64) {
        summary.n_dropped = summary.n_dropped.max(d as usize);
    }
    // If the input file had no toys but explicitly stored a precomputed p-value, preserve it.
    if summary.toys.is_empty() {
        if let Some(p) = obj.get("p").and_then(Value::as_f64) {
            summary.p_value = Some(p);
        }
        if let Some(pe) = obj.get("p_err").and_then(Value::as_f64) {
            summary.p_value_err = Some(pe);
        }
    }
    Ok(summary)
}

fn format_mass_key(mass: f64) -> String {
    if mass.is_finite() && mass.fract() == 0.0 {
        format!("{mass:.1}")
    } else {
        format!("{mass}")
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn gof_json_num(x: f64) -> Value {
    serde_json::Number::from_f64(x)
        .map(Value::Number)
        .unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::hermegauss;

    #[test]
    fn hermegauss_matches_numpy() {
        // numpy.polynomial.hermite_e.hermegauss(64): the largest node and its weight, and the node nearest 0
        let (x, w) = hermegauss(64);
        assert!((x[63] - 14.886186143339453).abs() < 1e-12, "{}", x[63]);
        assert!(
            (w[63] / 7.828671260326305e-49 - 1.0).abs() < 1e-8,
            "{}",
            w[63]
        );
        assert!((x[32] - 0.19558891056727556).abs() < 1e-14, "{}", x[32]);
        assert!((w[32] - 0.38378563487387873).abs() < 1e-14, "{}", w[32]);
    }

    #[test]
    fn fractional_observations_below_one() {
        // an Asimov observation of 0.3 events: P(N >= 0.3) = 1 (scipy: poisson.sf(-0.7, mu) = 1), no panic.
        // Exact analytic truncated-normal expectation E[exp(-mu) | mu ~ N(0.5, 0.1^2), mu > 0]
        // = exp(-0.5 + 0.5*0.1^2) * Phi(4.9) / Phi(5.0) = 0.6095707899345497.
        let (z, p_excess, p_deficit) = super::bin_z(0.3, 0.5, 0.1);
        let exact = (-0.495_f64).exp() * crate::stats::norm_cdf(4.9) / crate::stats::norm_cdf(5.0);
        assert!((p_excess - 1.0).abs() < 1e-12);
        assert!(
            (p_deficit - exact).abs() < 1e-12 && z == 0.0,
            "got {p_deficit} vs exact {exact}"
        );
    }
}
