//! Gross–Vitells Look-Elsewhere Effect (global significance from upcrossings, `arXiv:1005.1891`).
//!
//! For a 1D resonance search over an unknown location parameter (e.g. mass $m \in [m_{\min}, m_{\max}]$)
//! using the one-sided discovery statistic $q_0(m)$ (where deficits have $q_0 = 0$), the global
//! tail probability $p_{\mathrm{global}} = P(\max_m q_0(m) \ge Z_{\max}^2 \mid H_0)$ obeys the
//! Gross–Vitells bound (`arXiv:1005.1891` Eqs. 1–12; `audit_report.md` M9):
//!
//! $$p_{\mathrm{global}} \le p_{\mathrm{local}} + \langle N(c_0)\rangle_{\text{1-sided}}\, e^{-(Z_{\max}^2 - c_0)/2},$$
//!
//! where:
//! - $p_{\mathrm{local}} = 1 - \Phi(Z_{\max})$,
//! - $c_0 \ge 0$ is a low reference threshold (commonly $c_0 = 0.5$ or $c_0 = 1.0$, or $c_0 = 0$ on
//!   one-sided $q_0$ curves),
//! - $\langle N(c_0)\rangle_{\text{1-sided}} = \frac{1}{2}\langle N(c_0)\rangle_{\chi^2_1}$ is the
//!   expected number of upward crossings of level $c_0$ across the search range on **one-sided**
//!   $q_0(m)$ curves (already halved relative to two-sided $\chi^2_1$, matching Combine `main`'s
//!   `test/leeFromUpcrossings.py`).
//!
//! Unlike Combine `v11.1.0`'s `leeFromUpcrossings.py`, this module:
//! - automatically sorts input points ascending by mass (fixing missing `Sort()`),
//! - supports arbitrary mass ranges with **no hardcoded `999 GeV` cutoff**, and
//! - natively aggregates multiple background-only toy scans via [`lee_from_toy_scans`] (eliminating
//!   the single-observed-scan variance and signal-bias trap).

use crate::stats::{norm_isf, norm_sf};

/// Mass-scan discovery curve $(m_i, q_0(m_i))$ sorted ascending by mass.
#[derive(Debug, Clone, PartialEq)]
pub struct LeeInput {
    /// Scan mass (or location parameter) points, sorted ascending.
    pub masses: Vec<f64>,
    /// One-sided discovery test statistic $q_0(m_i) \ge 0$ at each mass point.
    pub q0_values: Vec<f64>,
}

impl LeeInput {
    /// Validate and construct a mass-sorted [`LeeInput`] from parallel `(masses, q0_values)` slices
    /// (arbitrary mass range, no `999 GeV` cutoff; automatically sorts ascending by mass).
    pub fn new(masses: Vec<f64>, q0_values: Vec<f64>) -> Result<Self, String> {
        if masses.len() != q0_values.len() {
            return Err(format!(
                "LeeInput: masses length ({}) != q0_values length ({})",
                masses.len(),
                q0_values.len()
            ));
        }
        if masses.is_empty() {
            return Err("LeeInput: scan must not be empty".into());
        }
        let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(masses.len());
        for (&m, &q) in masses.iter().zip(&q0_values) {
            if !m.is_finite() || !q.is_finite() {
                return Err(format!(
                    "LeeInput: non-finite entry (mass={m}, q0={q})"
                ));
            }
            pairs.push((m, q));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (sorted_m, sorted_q): (Vec<f64>, Vec<f64>) = pairs.into_iter().unzip();
        Ok(LeeInput {
            masses: sorted_m,
            q0_values: sorted_q,
        })
    }

    /// Construct a mass-sorted [`LeeInput`] from local significances $Z_0(m_i)$, mapping
    /// $q_0 = \max(0, Z_0)^2$.
    pub fn from_z0(masses: Vec<f64>, z0_values: Vec<f64>) -> Result<Self, String> {
        let q0: Vec<f64> = z0_values.iter().map(|&z| z.max(0.0).powi(2)).collect();
        Self::new(masses, q0)
    }

    /// Maximum observed local significance $Z_{\max} = \sqrt{\max_i q_0(m_i)}$ and its mass.
    pub fn peak(&self) -> Option<(f64, f64)> {
        self.masses
            .iter()
            .zip(&self.q0_values)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&m, &q)| (m, q.max(0.0).sqrt()))
    }
}

/// Global significance output from Gross–Vitells upcrossing extrapolation.
#[derive(Debug, Clone, PartialEq)]
pub struct LeeResult {
    /// Local maximum significance $Z_{\max}$.
    pub z_local: f64,
    /// Local one-sided $p$-value $p_{\mathrm{local}} = 1 - \Phi(Z_{\max})$.
    pub p_local: f64,
    /// Reference level $c_0$ at which upcrossings were counted.
    pub c0: f64,
    /// Mean one-sided upcrossings $\langle N(c_0)\rangle_{\text{1-sided}}$.
    pub n_upcrossings: f64,
    /// Standard error on $\langle N(c_0)\rangle_{\text{1-sided}}$.
    pub n_upcrossings_err: f64,
    /// Global $p$-value $p_{\mathrm{global}} = \min(1, p_{\mathrm{local}} + \langle N(c_0)\rangle e^{-(Z_{\max}^2 - c_0)/2})$.
    pub p_global: f64,
    /// Propagated uncertainty on $p_{\mathrm{global}}$.
    pub p_global_err: f64,
    /// Global one-sided significance $Z_{\mathrm{global}} = \Phi^{-1}(1 - p_{\mathrm{global}})$ (`0.0` if $p_{\mathrm{global}} \ge 0.5$).
    pub z_global: f64,
    /// Downward uncertainty on $Z_{\mathrm{global}}$ (from $+1\sigma$ on $\langle N(c_0)\rangle$).
    pub z_global_err_down: f64,
    /// Upward uncertainty on $Z_{\mathrm{global}}$ (from $-1\sigma$ on $\langle N(c_0)\rangle$).
    pub z_global_err_up: f64,
    /// Effective trials factor $p_{\mathrm{global}}^{\mathrm{raw}} / p_{\mathrm{local}}$.
    pub trial_factor: f64,
}

/// Convert a two-sided $\chi^2_1$ upcrossing count to the one-sided $q_0$ upcrossing rate
/// $\langle N(c_0)\rangle_{\text{1-sided}} = \frac{1}{2}\langle N(c_0)\rangle_{\chi^2_1}$.
pub fn chi2_to_one_sided_upcrossings(n_chi2: f64) -> f64 {
    0.5 * n_chi2
}

/// Count upward crossings of threshold `c0` across the entire `(masses, q0)` scan.
///
/// Automatically sorts `(masses, q0)` ascending by mass (fixing `leeFromUpcrossings.py`'s missing
/// `Sort()` bug) and applies **no** `999 GeV` mass cutoff. An upcrossing occurs each time the sorted
/// curve transitions from $\le c_0$ to strictly $> c_0$ (flat touches at $c_0$ without exceeding it
/// are not counted).
pub fn count_upcrossings(masses: &[f64], q0: &[f64], c0: f64) -> usize {
    count_upcrossings_in_range(masses, q0, c0, None)
}

/// Count upward crossings of threshold `c0`, optionally restricted to an explicit mass window
/// `[m_min, m_max]` (`None` = full mass range, no upper cutoff).
pub fn count_upcrossings_in_range(
    masses: &[f64],
    q0: &[f64],
    c0: f64,
    mass_range: Option<(f64, f64)>,
) -> usize {
    let n = masses.len().min(q0.len());
    if n < 2 || !c0.is_finite() {
        return 0;
    }
    let mut pairs: Vec<(f64, f64)> = masses
        .iter()
        .zip(q0.iter())
        .filter(|&(m, q)| {
            m.is_finite()
                && q.is_finite()
                && mass_range.is_none_or(|(lo, hi)| *m >= lo && *m <= hi)
        })
        .map(|(&m, &q)| (m, q))
        .collect();
    if pairs.len() < 2 {
        return 0;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut count = 0usize;
    let mut above = pairs[0].1 > c0;
    for &(_, q) in &pairs[1..] {
        if !above && q > c0 {
            count += 1;
            above = true;
        } else if q <= c0 {
            above = false;
        }
    }
    count
}

/// Compute global significance via the exact Gross–Vitells (`arXiv:1005.1891`) formula:
///
/// $$p_{\mathrm{global}} = p_{\mathrm{local}} + \langle N(c_0)\rangle_{\text{1-sided}}\, e^{-(Z_{\max}^2 - c_0)/2}.$$
///
/// `n_upcrossings` is the one-sided $q_0$ upcrossing rate $\langle N(c_0)\rangle_{\text{1-sided}}$
/// (as returned directly by [`count_upcrossings`] on one-sided $q_0$ scans; if you instead counted
/// upcrossings on a two-sided $\chi^2_1$ process, pass [`chi2_to_one_sided_upcrossings`]).
pub fn global_significance(
    z_max: f64,
    c0: f64,
    n_upcrossings: f64,
    n_upcrossings_err: f64,
) -> LeeResult {
    let z_eff = z_max.max(0.0);
    let p_local = norm_sf(z_max);
    let n_u = n_upcrossings.max(0.0);
    let n_u_err = n_upcrossings_err.max(0.0);

    let exp_factor = (-0.5 * (z_eff * z_eff - c0)).exp();
    let p_global_raw = p_local + n_u * exp_factor;
    let p_global = p_global_raw.clamp(0.0, 1.0);
    let p_global_err = n_u_err * exp_factor;

    let p_to_z = |p: f64| -> f64 {
        if p <= 0.0 {
            f64::INFINITY
        } else if p >= 0.5 {
            0.0
        } else {
            norm_isf(p)
        }
    };

    let z_global = p_to_z(p_global);
    let p_lo = (p_global_raw - p_global_err).max(p_local).clamp(0.0, 1.0);
    let p_hi = (p_global_raw + p_global_err).clamp(0.0, 1.0);
    let z_hi = p_to_z(p_lo);
    let z_lo = p_to_z(p_hi);

    let z_global_err_up = if z_hi.is_finite() && z_global.is_finite() {
        (z_hi - z_global).max(0.0)
    } else {
        0.0
    };
    let z_global_err_down = if z_lo.is_finite() && z_global.is_finite() {
        (z_global - z_lo).max(0.0)
    } else {
        0.0
    };

    let trial_factor = if p_local > 0.0 {
        p_global_raw / p_local
    } else {
        1.0
    };

    LeeResult {
        z_local: z_max,
        p_local,
        c0,
        n_upcrossings: n_u,
        n_upcrossings_err: n_u_err,
        p_global,
        p_global_err,
        z_global,
        z_global_err_down,
        z_global_err_up,
        trial_factor,
    }
}

/// Estimate $\langle N(c_0)\rangle_{\text{1-sided}}$ and its standard error from an ensemble of
/// background-only toy mass scans `toy_scans`, then evaluate global significance at `z_max`.
pub fn lee_from_toy_scans(
    z_max: f64,
    toy_scans: &[LeeInput],
    c0: f64,
) -> Result<LeeResult, String> {
    if toy_scans.is_empty() {
        return Err("lee_from_toy_scans: toy_scans must not be empty".into());
    }
    if !z_max.is_finite() {
        return Err(format!("lee_from_toy_scans: z_max must be finite, got {z_max}"));
    }
    if !c0.is_finite() || c0 < 0.0 {
        return Err(format!("lee_from_toy_scans: c0 must be finite and >= 0, got {c0}"));
    }

    let counts: Vec<f64> = toy_scans
        .iter()
        .map(|scan| count_upcrossings(&scan.masses, &scan.q0_values, c0) as f64)
        .collect();
    let m = counts.len() as f64;
    let mean = counts.iter().sum::<f64>() / m;
    let sem = if counts.len() > 1 {
        let var = counts.iter().map(|&c| (c - mean).powi(2)).sum::<f64>() / (m - 1.0);
        (var / m).max(0.0).sqrt()
    } else {
        // Single-scan fallback: Poisson sqrt(N) uncertainty (matches leeFromUpcrossings.py).
        mean.max(0.0).sqrt()
    };

    Ok(global_significance(z_max, c0, mean, sem))
}

/// Convenience wrapper for estimating global significance from a single observed mass scan
/// (equivalent to Combine `main`'s `leeFromUpcrossings.py`, using Poisson $\sqrt{N(c_0)}$ error).
///
/// Note: as documented in `02_STATISTICAL_REFERENCE.md` §4.5, estimating $\langle N(c_0)\rangle$
/// from a single observed scan has large Poisson variance and upward signal bias; prefer
/// [`lee_from_toy_scans`] on background-only toys for publication-grade global significance.
pub fn lee_from_observed_scan(scan: &LeeInput, c0: f64) -> Result<LeeResult, String> {
    let Some((_, z_max)) = scan.peak() else {
        return Err("lee_from_observed_scan: scan is empty".into());
    };
    lee_from_toy_scans(z_max, std::slice::from_ref(scan), c0)
}
