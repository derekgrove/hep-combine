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

use std::sync::OnceLock;

use nalgebra::DMatrix;
use statrs::function::gamma::{gamma_lr, gamma_ur};

use crate::diagnostics::{check_count, Diagnostics};
use crate::stats::norm_isf;

mod gof;

pub use gof::{GofQuantiles, GofSummary};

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
    let tails = |mu: f64| {
        let mu = mu.max(1e-12);
        (poisson_at_least(n, mu), poisson_at_most(n, mu))
    };
    let (p_excess, p_deficit) = if s > 0.0 && s.is_finite() {
        average_tails(b, s, tails)
    } else {
        tails(b)
    };
    let z = if n > b && p_excess < 0.5 {
        norm_isf(p_excess.max(f64::MIN_POSITIVE))
    } else if n < b && p_deficit < 0.5 {
        -norm_isf(p_deficit.max(f64::MIN_POSITIVE))
    } else {
        0.0
    };
    (z, p_excess, p_deficit)
}

/// The mean of `tails(mu)` for mu from a Gaussian(b, s) truncated at 0.
fn average_tails(b: f64, s: f64, tails: impl Fn(f64) -> (f64, f64)) -> (f64, f64) {
    const PANELS: usize = 4;
    let lowest = -b / s;
    let z_peak = lowest.max(0.0);
    let z_lo = lowest.max(-9.5);
    let z_hi = (z_peak * z_peak + 84.0).sqrt();
    let width = (z_hi - z_lo) / PANELS as f64;
    let (nodes, weights) = gl16();
    let (mut total, mut excess, mut deficit) = (0.0, 0.0, 0.0);
    for panel in 0..PANELS {
        let half = 0.5 * width;
        let middle = z_lo + width * panel as f64 + half;
        for (node, weight) in nodes.iter().zip(weights) {
            let z = middle + half * node;
            let weight = half * weight * (-0.5 * (z * z - z_peak * z_peak)).exp();
            let (at_least, at_most) = tails(b + s * z);
            total += weight;
            excess += weight * at_least;
            deficit += weight * at_most;
        }
    }
    if total > 0.0 {
        (excess / total, deficit / total)
    } else {
        tails(b)
    }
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
        check_count(n).map_err(|e| format!("zscores: invalid observation in bin '{bin}': {e}"))?;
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
    let masked = match result.masked_bins {
        0 => String::new(),
        n => format!(" ({n} masked bin(s) excluded)"),
    };
    lines.push(format!(
        "saturated chi-square total {:.2} over {} bins{masked}",
        result.saturated_chi2, result.ndof_bins
    ));
    lines.join("\n")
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
