//! Whether the asymptotic formulas hold for a likelihood (`REV-STAT-09`): the report on any
//! [`ProfileableLikelihood`].

use serde::Serialize;

use super::limits::asimov_range;
use super::{norm_isf, validate_cl_typed, ProfileCache, ProfileableLikelihood};
use crate::error::{EngineError, EngineResult};
use crate::pyfmt::g;
use crate::roots::brentq;

/// Diagnostic report assessing whether the asymptotic Cowan–Cranmer–Gross–Vitells (CCGV)
/// Wilks / Wald profile-likelihood approximations are reliable for a likelihood model, or whether
/// frequentist toys (`HybridNew`) should be run instead (`REV-STAT-09`).
#[derive(Debug, Clone, Serialize)]
pub struct AsymptoticValidityReport {
    /// Primary POI name inspected.
    pub poi_name: String,
    /// Confidence level at which tail quadraticity was evaluated.
    pub cl: f64,
    /// `true` when all asymptotic validity checks pass (`severity == "ok"`).
    pub reliable: bool,
    /// Overall severity classification: `"ok"`, `"caution"`, or `"breakdown"`.
    pub severity: &'static str,
    /// Best-fit primary POI value $\hat{r}$.
    pub best_r: f64,
    /// Observed $1\sigma$ uncertainty $\sigma_{\mathrm{obs}}$ on the primary POI (Hesse error when
    /// well-conditioned, otherwise 1-sigma profile half-width).
    pub sigma_obs: f64,
    /// Background-only Asimov uncertainty $\sigma_A$ on the primary POI.
    pub sigma_asimov: f64,
    /// Ratio $\sigma_A / \sigma_{\mathrm{obs}}$ (`1.0` in the constant-variance Gaussian limit).
    pub asimov_curvature_ratio: f64,
    /// Distance from $\hat{r}$ to the nearest finite POI boundary in units of $\sigma_{\mathrm{obs}}$
    /// (`None` if the POI is unbounded on both sides).
    pub boundary_distance_sigma: Option<f64>,
    /// Profile test statistic $q(\hat{r} + \sigma_{\mathrm{obs}})$ (`1.0` for an exact quadratic NLL).
    pub q_plus_1sigma: f64,
    /// Profile test statistic $q(\hat{r} - \sigma_{\mathrm{obs}})$ (`None` if outside the valid domain).
    pub q_minus_1sigma: Option<f64>,
    /// Normalized tail profile statistic $q(\hat{r} + z_{\mathrm{cl}}\sigma_{\mathrm{obs}}) / z_{\mathrm{cl}}^2$
    /// (`1.0` for an exact quadratic NLL).
    pub q_cl_ratio: Option<f64>,
    /// Maximum fractional deviation from quadraticity across the probed points.
    pub non_quadraticity: f64,
    /// Profile asymmetry $|q_+ - q_-| / (q_+ + q_-)$ (`0.0` for a symmetric quadratic NLL).
    pub skewness: f64,
    /// Whether the observed Hesse curvature on the primary POI at $\hat{r}$ was strictly positive
    /// and well-conditioned.
    pub wald_hesse_valid: bool,
    /// Minimum expected count among unmasked signal-sensitive bins (binned [`Model`](crate::model::Model) only).
    pub min_expected_signal_bin: Option<f64>,
    /// Total expected count summed across unmasked signal-sensitive bins (binned [`Model`](crate::model::Model) only).
    pub total_expected_signal_bins: Option<f64>,
    /// Number of unmasked signal-sensitive bins with expected count `< 5.0` (binned [`Model`](crate::model::Model) only).
    pub low_count_signal_bins: Option<usize>,
    /// Actionable human-readable diagnostic warnings advising when to run `HybridNew` toys.
    pub warnings: Vec<String>,
}

/// How bad a finding is.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Severity {
    Ok,
    Caution,
    Breakdown,
}

/// The warnings so far, and the worst severity among them.
struct Findings {
    worst: Severity,
    warnings: Vec<String>,
}

impl Findings {
    fn add(&mut self, severity: Severity, warning: String) {
        self.worst = self.worst.max(severity);
        self.warnings.push(warning);
    }
}

/// How far from `r0`, on the side of `end`, the `profile` rises to q = 1; from a parabola through the last point where
/// that cannot be solved. `None` where the profile does not rise before `end`.
fn one_sigma_towards<L: ProfileableLikelihood>(
    profile: &mut ProfileCache<'_, L>,
    r0: f64,
    end: f64,
) -> Option<f64> {
    let upwards = end > r0;
    let mut step = r0.abs().max(1.0) * 0.1;
    if end.is_finite() {
        step = step.min(0.25 * (end - r0).abs());
    }
    step = step.max(1e-6);
    let mut below_one = r0;
    for _ in 0..48 {
        let probe = if upwards {
            (r0 + step).min(end)
        } else {
            (r0 - step).max(end)
        };
        let q = profile.q(probe);
        let from_parabola = (probe - r0).abs() / q.sqrt();
        if q >= 1.0 {
            let (lo, hi) = if upwards {
                (below_one, probe)
            } else {
                (probe, below_one)
            };
            let root = brentq(&mut |r| profile.q(r) - 1.0, lo, hi, 1e-6, 1e-6, 64);
            let distance = root.map_or(f64::NAN, |root| (root - r0).abs());
            return Some(if distance > 1e-12 {
                distance
            } else {
                from_parabola
            });
        }
        if (probe - end).abs() <= 1e-12 {
            return (q > 1e-12).then_some(from_parabola);
        }
        below_one = probe;
        step *= 2.0;
    }
    None
}

/// The distance from `r0` at which the `profile` reaches q = 1, for best fits whose Hessian has no answer: upwards,
/// where a signal strength always has room, or else downwards, within (`lo`, `hi`).
pub(super) fn one_sigma_of_profile<L: ProfileableLikelihood>(
    profile: &mut ProfileCache<'_, L>,
    r0: f64,
    lo: f64,
    hi: f64,
) -> Option<f64> {
    if hi > r0 + 1e-9 {
        if let Some(sigma) = one_sigma_towards(profile, r0, hi) {
            return Some(sigma);
        }
    }
    if lo < r0 - 1e-9 {
        return one_sigma_towards(profile, r0, lo);
    }
    None
}

/// The background-only Asimov dataset of `model`: post-fit, or pre-fit where that fit fails.
pub(super) fn background_asimov<L: ProfileableLikelihood>(model: &L) -> EngineResult<L> {
    model
        .generate_asimov_at_typed(0.0, false, &crate::quiet)
        .or_else(|_| model.generate_asimov_at_typed(0.0, true, &crate::quiet))
}

/// The curvature uncertainty of the POI on the background-only Asimov dataset of `like`, from a step of a quarter of
/// `sigma_obs`, or else from the Hessian or the profile.
fn asimov_sigma<L: ProfileableLikelihood>(like: &L, sigma_obs: f64) -> EngineResult<f64> {
    let asimov = asimov_range(&background_asimov(like)?, 0.0, true)?;
    let mut profile = ProfileCache::new(&asimov)?;
    let best = profile.best_r();
    let hi = asimov.param_bounds()[like.primary_poi_index()].1;
    let room = if hi.is_finite() {
        0.5 * (hi - best).max(1e-5)
    } else {
        f64::INFINITY
    };
    let step = (0.25 * sigma_obs).max(1e-5).min(room);
    let q = profile.q(best + step);
    if q > 1e-12 {
        return Ok(step / q.sqrt());
    }
    let from_hessian = profile.uncertainty();
    if from_hessian.is_finite() && from_hessian > 1e-12 {
        return Ok(from_hessian);
    }
    Ok(one_sigma_of_profile(&mut profile, best, 0.0, hi).unwrap_or(f64::NAN))
}

/// Check whether the asymptotic formulas (Wilks / Wald / CCGV) can be trusted for `like` at confidence level `cl`, or
/// whether toys (`HybridNew`) should replace them (`REV-STAT-09`):
/// 1. **Boundary**: the best fit is less than one $\sigma_{\mathrm{obs}}$ from a bound of the POI.
/// 2. **Shape**: $q(\hat{r} \pm \sigma_{\mathrm{obs}})$ and
///    $q(\hat{r} + z_{\mathrm{cl}}\sigma_{\mathrm{obs}}) / z_{\mathrm{cl}}^2$ differ from the 1 of a parabola.
/// 3. **Curvature**: $\sigma_A / \sigma_{\mathrm{obs}}$ differs from 1.
/// 4. **Low counts** (binned [`Model`](crate::model::Model) only): bins with signal expect fewer than 5 events.
pub fn check_asymptotic_validity<L: ProfileableLikelihood>(
    like: &L,
    cl: f64,
    log: &dyn Fn(&str),
) -> Result<AsymptoticValidityReport, String> {
    report(like, cl, log).map_err(String::from)
}

fn report<L: ProfileableLikelihood>(
    like: &L,
    cl: f64,
    log: &dyn Fn(&str),
) -> EngineResult<AsymptoticValidityReport> {
    const CONTEXT: &str = "check_asymptotic_validity";
    like.validate_likelihood_typed()?;
    let alpha = validate_cl_typed(cl)?;
    let poi_name = like.primary_poi_name().to_string();
    let (r_lo, r_hi) = like.param_bounds()[like.primary_poi_index()];

    let mut obs = ProfileCache::new(like)?;
    let best_r = obs.best_r();
    if !best_r.is_finite() || !obs.min_nll().is_finite() {
        return Err(EngineError::non_finite(
            CONTEXT,
            format!("non-finite best fit for '{poi_name}'"),
        ));
    }
    let hesse_sigma = obs.uncertainty();
    let wald_hesse_valid = hesse_sigma > 1e-12 && hesse_sigma < 1e12;
    let sigma_obs = if wald_hesse_valid {
        hesse_sigma
    } else {
        one_sigma_of_profile(&mut obs, best_r, r_lo, r_hi).ok_or_else(|| {
            EngineError::non_convergence(
                CONTEXT,
                format!("could not determine uncertainty scale for '{poi_name}'"),
            )
        })?
    };

    let mut findings = Findings {
        worst: Severity::Ok,
        warnings: Vec::new(),
    };

    // 1. The distance to the nearest bound.
    let boundary_distance_sigma = [r_lo, r_hi]
        .into_iter()
        .filter(|bound| bound.is_finite())
        .map(|bound| (best_r - bound).abs() / sigma_obs)
        .reduce(f64::min);
    if let Some(distance) = boundary_distance_sigma.filter(|&distance| distance < 1.0) {
        let severity = if distance < 0.25 && !wald_hesse_valid {
            Severity::Breakdown
        } else {
            Severity::Caution
        };
        findings.add(
            severity,
            format!(
                "boundary proximity: best-fit {poi_name} = {} lies {distance:.2}σ from a parameter bound (< 1.0σ); boundary truncation alters asymptotic distributions — cross-check with HybridNew toys",
                g(best_r, 4)
            ),
        );
    }

    // 2. The shape of the profile, which would be a parabola.
    let mut q_at = |distance: f64| {
        let r = best_r + distance * sigma_obs;
        if (r_lo..=r_hi).contains(&r) {
            Some(obs.q(r)).filter(|q| q.is_finite())
        } else {
            None
        }
    };
    let q_plus = q_at(1.0);
    let q_minus_1sigma = q_at(-1.0);
    let z_cl = norm_isf(0.5 * alpha);
    let z_tail = if z_cl < 1.25 && (!wald_hesse_valid || q_minus_1sigma.is_none()) {
        2.0
    } else {
        z_cl
    };
    let tail = if best_r + z_tail * sigma_obs <= r_hi {
        z_tail
    } else {
        -z_tail
    };
    let q_cl_ratio = q_at(tail).map(|q| q / (z_tail * z_tail));

    let non_quadraticity = [q_plus, q_minus_1sigma, q_cl_ratio]
        .into_iter()
        .flatten()
        .map(|q| (q - 1.0).abs())
        .fold(0.0, f64::max);
    let skewness = match (q_plus, q_minus_1sigma, q_cl_ratio) {
        (Some(plus), Some(minus), _) => (plus - minus).abs() / (plus + minus).max(1e-12),
        (_, _, Some(ratio)) => (ratio - 1.0).abs(),
        _ => 0.0,
    };
    let or_na = |q: Option<f64>| q.map_or_else(|| "n/a".to_string(), |q| g(q, 3));
    if !wald_hesse_valid {
        findings.add(
            Severity::Breakdown,
            format!(
                "singular or boundary-pinned Hessian curvature at {poi_name} = {}; Wald quadratic approximation breaks down — run HybridNew frequentist toys",
                g(best_r, 4)
            ),
        );
    }
    if non_quadraticity > 0.35 {
        findings.add(
            Severity::Breakdown,
            format!(
                "strong likelihood non-quadraticity ({:.0}% deviation from Wald parabola: q(+1σ)={}, q(-1σ)={}, tail ratio={}); run HybridNew frequentist toys",
                100.0 * non_quadraticity,
                or_na(q_plus),
                or_na(q_minus_1sigma),
                or_na(q_cl_ratio)
            ),
        );
    } else if non_quadraticity > 0.15 || skewness > 0.15 {
        findings.add(
            Severity::Caution,
            format!(
                "moderate profile-likelihood skewness/non-quadraticity (dev={:.0}%, skew={:.0}%, q(+1σ)={}, q(-1σ)={}); consider verifying with HybridNew toys",
                100.0 * non_quadraticity,
                100.0 * skewness,
                or_na(q_plus),
                or_na(q_minus_1sigma)
            ),
        );
    }

    // 3. The curvature of the Asimov dataset against that of the data.
    let sigma_asimov = asimov_sigma(like, sigma_obs)?;
    let asimov_curvature_ratio = sigma_asimov / sigma_obs;
    let sigmas = format!(
        "(σ_A / σ_obs = {asimov_curvature_ratio:.3}, σ_A = {}, σ_obs = {})",
        g(sigma_asimov, 4),
        g(sigma_obs, 4)
    );
    if !(0.5..=2.0).contains(&asimov_curvature_ratio) {
        findings.add(
            Severity::Breakdown,
            format!("large Asimov-vs-observed curvature discrepancy {sigmas}; constant-variance Wald approximation breaks down — run HybridNew frequentist toys"),
        );
    } else if !(0.7..=1.43).contains(&asimov_curvature_ratio) {
        findings.add(
            Severity::Caution,
            format!("noticeable Asimov-vs-observed curvature shift {sigmas}; consider verifying asymptotic intervals with HybridNew toys"),
        );
    }

    // 4. The counts expected in the bins with signal.
    let low_counts = like.low_count_regime_summary(&obs.best_fit().point);
    if let Some((min, low_bins, total, signal_weighted)) = low_counts {
        if total < 5.0 || signal_weighted < 5.0 {
            findings.add(
                Severity::Breakdown,
                format!(
                    "low-count Poisson regime: signal-sensitive bins have total expected yield {total:.2} (min bin {min:.2}, {low_bins} bin(s) < 5); discrete Poisson fluctuations invalidate Wilks/Wald asymptotics — run HybridNew frequentist toys"
                ),
            );
        } else if min < 5.0 && total < 25.0 {
            findings.add(
                Severity::Caution,
                format!(
                    "sparse signal-sensitive bin(s): minimum expected yield {min:.2} < 5 ({low_bins} low-count bin(s), total {total:.2}); verify asymptotic limits with HybridNew toys"
                ),
            );
        }
    }

    let Findings { worst, warnings } = findings;
    let severity = match worst {
        Severity::Ok => "ok",
        Severity::Caution => "caution",
        Severity::Breakdown => "breakdown",
    };
    log(&format!(
        "Asymptotic validity ({poi_name}, CL={:.1}%): {severity} (r̂={}, σ_obs={}, σ_A={}, σ_A/σ_obs={asimov_curvature_ratio:.3}, non-quad={:.1}%)",
        100.0 * cl,
        g(best_r, 4),
        g(sigma_obs, 4),
        g(sigma_asimov, 4),
        100.0 * non_quadraticity
    ));
    for warning in &warnings {
        log(&format!("  WARNING: {warning}"));
    }
    Ok(AsymptoticValidityReport {
        poi_name,
        cl,
        reliable: worst == Severity::Ok,
        severity,
        best_r,
        sigma_obs,
        sigma_asimov,
        asimov_curvature_ratio,
        boundary_distance_sigma,
        q_plus_1sigma: q_plus.unwrap_or(f64::NAN),
        q_minus_1sigma,
        q_cl_ratio,
        non_quadraticity,
        skewness,
        wald_hesse_valid,
        min_expected_signal_bin: low_counts.map(|(min, _, _, _)| min),
        total_expected_signal_bins: low_counts.map(|(_, _, total, _)| total),
        low_count_signal_bins: low_counts.map(|(_, low_bins, _, _)| low_bins),
        warnings,
    })
}
