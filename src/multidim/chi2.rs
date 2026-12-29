//! Confidence levels as rises of the NLL.

use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::stats::{norm_isf, norm_sf};

/// Exact $1\sigma$ (68.2689% CL) 1D profile-likelihood NLL rise ($\Delta\mathrm{NLL} = 0.5$).
pub const DELTA_NLL_1SIGMA: f64 = 0.5;

/// Combine's `FitterAlgoBase` 68.00% CL 1D NLL rise: $\frac{1}{2} F^{-1}_{\chi^2_1}(0.68) \approx 0.4944732407$.
/// Used by Combine's `--robustFit 1` and `--X-rtd MINIMIZER_no_analytic`.
pub const DELTA_NLL_68_COMBINE: f64 = 0.494_473_240_739_011_4;

/// 1D 95.00% CL NLL rise: $\frac{1}{2} F^{-1}_{\chi^2_1}(0.95) \approx 1.92072941$.
pub const DELTA_NLL_95_1D: f64 = 1.920_729_410_347_062;

/// Standard $1\sigma$ confidence level $\operatorname{erf}(1/\sqrt{2}) \approx 0.68268949$.
/// In 2D, $F^{-1}_{\chi^2_2}(\mathrm{CL}_{1\sigma}) = -2\ln(1 - \mathrm{CL}_{1\sigma}) \approx 2.2957489$.
pub const CL_1SIGMA: f64 = 0.682_689_492_137_085_9;

/// Standard 2D 68.27% CL ($1\sigma$) contour level in $2\Delta\mathrm{NLL}$: $2.2957489\ldots$
pub const TWO_DELTA_NLL_2D_68: f64 = 2.295_748_928_898_636;

/// Standard 2D 95.00% CL contour level in $2\Delta\mathrm{NLL}$: $F^{-1}_{\chi^2_2}(0.95) = 5.9914645\ldots$
pub const TWO_DELTA_NLL_2D_95: f64 = 5.991_464_547_107_982;

/// Chi-squared upper-tail quantile $F^{-1}_{\chi^2_k}(\mathrm{cl})$ for $k \ge 1$ degrees of freedom and
/// $\mathrm{cl} \in (0, 1)$.
pub fn chi2_quantile(cl: f64, ndof: usize) -> Result<f64, String> {
    if ndof == 0 {
        return Err("chi2_quantile: degrees of freedom must be >= 1".into());
    }
    if !(cl > 0.0 && cl < 1.0 && cl.is_finite()) {
        return Err(format!("chi2_quantile: cl must lie in (0, 1), got {cl}"));
    }
    let q = match ndof {
        1 => {
            let z = norm_isf(0.5 * (1.0 - cl));
            z * z
        }
        2 => -2.0 * (1.0 - cl).ln(),
        k => {
            let dist = ChiSquared::new(k as f64).map_err(|e| format!("chi2_quantile: {e}"))?;
            dist.inverse_cdf(cl)
        }
    };
    Ok(q)
}

/// Chi-squared upper-tail probability $p = 1 - F_{\chi^2_k}(2\Delta\mathrm{NLL})$ (Combine's
/// `ROOT::Math::chisquared_cdf_c(q, k)`). Returns `1.0` for `two_delta_nll <= 0` and `0.0` for non-finite values.
pub fn chi2_pvalue(two_delta_nll: f64, ndof: usize) -> f64 {
    if ndof == 0 || !two_delta_nll.is_finite() {
        return 0.0;
    }
    if two_delta_nll <= 0.0 {
        return 1.0;
    }
    match ndof {
        1 => (2.0 * norm_sf(two_delta_nll.sqrt())).clamp(0.0, 1.0),
        2 => (-0.5 * two_delta_nll).exp().clamp(0.0, 1.0),
        k => ChiSquared::new(k as f64)
            .map(|d| d.sf(two_delta_nll).clamp(0.0, 1.0))
            .unwrap_or(0.0),
    }
}

/// Name of a confidence level in legends (`68% CL`, `95% CL`).
pub(super) fn level_label(cl: f64) -> String {
    let percent = cl * 100.0;
    if (cl - CL_1SIGMA).abs() < 5e-3 {
        "68% CL".to_string()
    } else if (percent - percent.round()).abs() < 1e-2 {
        format!("{:.0}% CL", percent.round())
    } else {
        format!("{percent:.1}% CL")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_quantiles_and_pvalues_match_exact_values() {
        // 1D 68.00% CL (Combine) vs 1-sigma (68.27%) vs 95%
        assert!((0.5 * chi2_quantile(0.68, 1).unwrap() - DELTA_NLL_68_COMBINE).abs() < 1e-10);
        assert!((0.5 * chi2_quantile(CL_1SIGMA, 1).unwrap() - 0.5).abs() < 1e-10);
        assert!((0.5 * chi2_quantile(0.95, 1).unwrap() - DELTA_NLL_95_1D).abs() < 1e-10);

        // 2D 68.27% CL (2.2957) & 95% CL (5.9915)
        assert!((chi2_quantile(CL_1SIGMA, 2).unwrap() - TWO_DELTA_NLL_2D_68).abs() < 1e-10);
        assert!((chi2_quantile(0.95, 2).unwrap() - TWO_DELTA_NLL_2D_95).abs() < 1e-10);

        // Round-trip chi2_pvalue(chi2_quantile(cl, k), k) == 1 - cl for k = 1, 2, 3, 5
        for k in [1, 2, 3, 5] {
            for cl in [0.68, CL_1SIGMA, 0.90, 0.95, 0.99] {
                let q = chi2_quantile(cl, k).unwrap();
                let p = chi2_pvalue(q, k);
                assert!(
                    (p - (1.0 - cl)).abs() < 1e-10,
                    "k={k}, cl={cl}: q={q}, p={p}"
                );
            }
        }
    }
}
