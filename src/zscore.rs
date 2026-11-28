//! How far each bin's observed count is from its post-fit prediction, as a signed z-score, and the fit's
//! saturated chi-square: combine-fit's version of what the framework's `Zscore.x` reports (whose source is not
//! available, so this is its own, stated definition).
//!
//! For a bin with post-fit background b +- s and n observed events, the prediction is Poisson(n | mu) with mu drawn
//! from a Gaussian(b, s) truncated at 0. Integrating over mu (Gauss-Hermite, 64 points; no toys, so no randomness):
//!
//! ```text
//! p_excess  = P(N >= n),  p_deficit = P(N <= n);
//! z = +Phi^-1(1 - p_excess) when n > b, -Phi^-1(1 - p_deficit) when n < b (0 when either p >= 0.5).
//! ```
//!
//! The saturated chi-square of a bin is 2 (b - n + n log(n / b)), the Poisson deviance; the total is its sum.

use std::sync::OnceLock;

use nalgebra::DMatrix;
use statrs::function::gamma::{gamma_lr, gamma_ur};

use crate::diagnostics::Diagnostics;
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

/// The 64 nodes, and weights normalised to sum to 1 (a standard normal average).
fn nodes() -> &'static (Vec<f64>, Vec<f64>) {
    static NODES: OnceLock<(Vec<f64>, Vec<f64>)> = OnceLock::new();
    NODES.get_or_init(|| {
        let (x, w) = hermegauss(64);
        let total: f64 = w.iter().sum();
        (x, w.iter().map(|w| w / total).collect())
    })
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

/// The z-score of `n` observed against a prediction `b` +- `s`, and (p_excess, p_deficit).
pub fn bin_z(n: f64, b: f64, s: f64) -> (f64, f64, f64) {
    let (x, w0) = nodes();
    let mu: Vec<f64> = x.iter().map(|x| (b + s * x).max(1e-12)).collect();
    let w: Vec<f64> = x
        .iter()
        .zip(w0)
        .map(|(x, w)| if b + s * x > 0.0 { *w } else { 0.0 })
        .collect();
    let total: f64 = w.iter().sum();
    let w: Vec<f64> = w.iter().map(|w| w / total).collect();
    let p_excess: f64 = (0..mu.len())
        .map(|i| w[i] * poisson_at_least(n, mu[i]))
        .sum();
    let p_deficit: f64 = (0..mu.len())
        .map(|i| w[i] * poisson_at_most(n, mu[i]))
        .sum();
    if n > b && p_excess < 0.5 {
        return (norm_isf(p_excess), p_excess, p_deficit);
    }
    if n < b && p_deficit < 0.5 {
        return (-norm_isf(p_deficit), p_excess, p_deficit);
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
    /// The bin's saturated chi-square, 2 (b - n + n log(n / b)).
    pub sat_chi2: f64,
}

/// Every bin's z-score, largest |z| first, and the saturated chi-square.
#[derive(Debug, Clone, PartialEq)]
pub struct ZScores {
    /// The bins, largest |z| first.
    pub rows: Vec<ZRow>,
    /// The sum of the bins' saturated chi-squares.
    pub saturated_chi2: f64,
    /// The number of bins.
    pub ndof_bins: usize,
}

/// The z-scores against the total background of fit `which` ("fit_b" as the framework uses, or "fit_s",
/// "prefit").
pub fn zscores(diag: &Diagnostics, which: &str) -> Result<ZScores, String> {
    let fit = diag
        .yields_of(which)
        .ok_or_else(|| format!("no {which} in these diagnostics"))?;
    let mut rows: Vec<ZRow> = diag
        .bins
        .iter()
        .enumerate()
        .map(|(i, bin)| {
            let [bkg, err] = fit.bins[i].total_background;
            let n = diag.data[i];
            let (z, p_excess, p_deficit) = bin_z(n, bkg, err);
            let log_term = if n > 0.0 { n * (n / bkg).ln() } else { 0.0 };
            ZRow {
                bin: bin.clone(),
                n,
                b: bkg,
                b_err: err,
                z,
                p_excess,
                p_deficit,
                sat_chi2: 2.0 * (bkg - n + log_term),
            }
        })
        .collect();
    rows.sort_by(|a, b| b.z.abs().total_cmp(&a.z.abs())); // stable: ties keep the card's order
    let saturated_chi2 = rows.iter().map(|r| r.sat_chi2).sum();
    let ndof_bins = rows.len();
    Ok(ZScores {
        rows,
        saturated_chi2,
        ndof_bins,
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
    lines.push(format!(
        "saturated chi-square total {:.2} over {} bins",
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
        // an Asimov observation of 0.3 events: P(N >= 0.3) = 1 (scipy: poisson.sf(-0.7, mu) = 1), no panic
        let (z, p_excess, p_deficit) = super::bin_z(0.3, 0.5, 0.1);
        assert!((p_excess - 1.0).abs() < 1e-12);
        assert!((p_deficit - 0.6095708667694735).abs() < 1e-12 && z == 0.0); // the Python reference (scipy)
    }
}
