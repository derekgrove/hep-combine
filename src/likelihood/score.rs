//! Whether the asymptotic formulas hold for a binned [`Model`], as a score in [0, 1] with its reasons, optionally
//! checked against a few toys.

mod inputs;

use serde_json::{json, Value};

use inputs::{at_a_bound, AsimovProfile, SensitiveBins};

use super::limits::data_range;
use super::{
    cls_at_r, map_likelihood_error, norm_isf, validate_cl_typed, AsymptoticRegime,
    AsymptoticValidityOptions, AsymptoticValidityScore, Likelihood, ProfileCache,
    ToyCalibrationCheck,
};
use crate::error::{EngineError, EngineResult};
use crate::fit::minimize_typed;
use crate::model::Model;
use crate::pyfmt::g;
use crate::toys::{
    eval_hypo_test_with_clb_refinement, HybridNewOptions, HybridRule, TestStatKind, ToyMode,
};

impl AsymptoticRegime {
    fn of(score: f64) -> Self {
        if score >= 0.75 {
            AsymptoticRegime::Reliable
        } else if score >= 0.50 {
            AsymptoticRegime::Borderline
        } else {
            AsymptoticRegime::Unreliable
        }
    }

    /// Canonical lowercase label for logs and JSON output.
    pub fn as_str(self) -> &'static str {
        match self {
            AsymptoticRegime::Reliable => "reliable",
            AsymptoticRegime::Borderline => "borderline",
            AsymptoticRegime::Unreliable => "unreliable",
        }
    }
}

impl Default for AsymptoticValidityOptions {
    fn default() -> Self {
        Self {
            cl: 0.95,
            sensitivity_threshold: 0.05,
            bound_tol: 1e-3,
            toy_check_count: None,
            always_run_toy_check: false,
            toy_seed: 123456,
            toy_mode: ToyMode::Frequentist,
            test_stat: TestStatKind::Lhc,
        }
    }
}

impl AsymptoticValidityOptions {
    /// Enable optional adaptive toy calibration with `n_toys` toys per hypothesis.
    pub fn with_toy_check(mut self, n_toys: usize) -> Self {
        self.toy_check_count = Some(n_toys);
        self
    }

    /// Force the optional toy calibration check to run even in the `Reliable` regime.
    pub fn with_always_run_toy_check(mut self, always: bool) -> Self {
        self.always_run_toy_check = always;
        self
    }

    /// Set the confidence level for probing asymptotic limits and toy calibration.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Set the deterministic RNG seed for the optional toy calibration batch.
    pub fn with_toy_seed(mut self, seed: u64) -> Self {
        self.toy_seed = seed;
        self
    }

    /// Set the optional adaptive toy calibration batch size (`None` disables toy calibration).
    pub fn with_toy_check_count(mut self, count: Option<usize>) -> Self {
        self.toy_check_count = count;
        self
    }

    /// Set the minimum Fisher sensitivity fraction for signal-sensitive bins.
    pub fn with_sensitivity_threshold(mut self, threshold: f64) -> Self {
        self.sensitivity_threshold = threshold;
        self
    }

    /// Set the relative box-boundary tolerance used to detect boundary-active nuisances.
    pub fn with_bound_tol(mut self, bound_tol: f64) -> Self {
        self.bound_tol = bound_tol;
        self
    }

    /// Set the test statistic for the optional calibration check.
    pub fn with_test_stat(mut self, test_stat: TestStatKind) -> Self {
        self.test_stat = test_stat;
        self
    }

    /// Set the toy generation mode for the optional calibration check.
    pub fn with_toy_mode(mut self, mode: ToyMode) -> Self {
        self.toy_mode = mode;
        self
    }
}

impl AsymptoticValidityScore {
    /// The score as JSON (representing any non-finite floats as `null`).
    pub fn to_json(&self) -> Value {
        let mut out = json!(self);
        out["regime"] = json!(self.regime.as_str());
        out
    }
}

/// The score so far, which every problem lowers by a factor, and the warnings about them.
struct Scoring {
    score: f64,
    warnings: Vec<String>,
}

impl Scoring {
    /// Few events in the bins that decide the limit.
    fn counts(&mut self, bins: &SensitiveBins) {
        let n_bins = bins.selected.len();
        if n_bins == 0 {
            self.score *= 0.25;
            self.warnings.push(
                "no signal-sensitive unmasked bins found; asymptotic limit sensitivity is degenerate"
                    .into(),
            );
            return;
        }
        let n_eff = bins.effective_count;
        let min_background = bins.min_background();
        if n_eff < 5.0 {
            self.score *= 0.20 + 0.45 * (n_eff / 5.0).clamp(0.0, 1.0);
            self.warnings.push(format!(
                "low signal-weighted effective count N_eff = {n_eff:.2} (< 5.0; min sensitive B = {min_background:.2}, S+B = {:.2}): discrete Poisson regime invalidates Wilks/Wald asymptotics — run HybridNew toys",
                bins.min_with_signal()
            ));
        } else if n_eff < 20.0 {
            self.score *= 0.65 + 0.35 * ((n_eff - 5.0) / 15.0).clamp(0.0, 1.0);
            self.warnings.push(format!(
                "moderate signal-weighted effective count N_eff = {n_eff:.2} (< 20.0; min sensitive B = {min_background:.2}): consider cross-checking asymptotic limits with HybridNew toys"
            ));
        }

        let n_low = bins.low_or_empty();
        if n_low > 0 {
            self.score *= 1.0 - 0.35 * (n_low as f64 / n_bins as f64);
            if min_background < 5.0 && bins.selected.iter().any(|bin| bin.observed <= 0.0) {
                self.score *= 0.85;
            }
            self.warnings.push(format!(
                "{n_low} of {n_bins} signal-sensitive bin(s) have n_obs == 0 or expected_b < 5.0 (min expected_b = {min_background:.2})"
            ));
        }
    }

    /// An Asimov profile that is not a parabola.
    fn shape(&mut self, asimov: &AsimovProfile) {
        let AsimovProfile { q1, q2, .. } = *asimov;
        let deviation = asimov.deviation();
        let percent = 100.0 * deviation;
        if !deviation.is_finite() {
            self.score *= 0.40;
            self.warnings.push(
                "could not evaluate Asimov profile quadraticity at 1σ/2σ; run HybridNew toys"
                    .into(),
            );
        } else if deviation > 0.35 {
            self.score *= (0.65 - 0.9 * (deviation - 0.35)).max(0.20);
            self.warnings.push(format!(
                "strong Asimov non-quadraticity ({percent:.1}% deviation from Wald parabola: q_A(1σ)={q1:.3}, q_A(2σ)={q2:.3}): Wilks/Wald approximation breaks down — run HybridNew toys"
            ));
        } else if deviation > 0.10 {
            self.score *= 0.95 - 1.2 * (deviation - 0.10);
            if deviation > 0.15 {
                self.warnings.push(format!(
                    "moderate Asimov non-quadraticity ({percent:.1}% deviation from Wald parabola: q_A(1σ)={q1:.3}, q_A(2σ)={q2:.3})"
                ));
            }
        } else {
            self.score *= 1.0 - 0.5 * deviation;
        }
    }

    /// Nuisance parameters at a bound, where Wilks' theorem does not hold.
    fn bounds(&mut self, at_bound: &[String]) {
        let n = at_bound.len();
        if n == 0 {
            return;
        }
        self.score *= if n == 1 {
            0.72
        } else {
            (0.72 * 0.85_f64.powi((n - 1).min(4) as i32)).max(0.35)
        };
        self.warnings.push(format!(
            "{n} nuisance parameter(s) sitting on a box bound at best fit ({}): violates Wilks interior-point regularity",
            at_bound.join(", ")
        ));
    }

    /// Toys that disagree with the asymptotic formulas.
    fn toys(&mut self, check: &ToyCalibrationCheck) {
        let sigmas = check.z_discrepancy;
        let differ =
            !check.toy_cls.is_finite() || (check.toy_cls - check.asymptotic_cls).abs() > 0.015;
        if !(sigmas.is_finite() && sigmas > 2.5 && differ) {
            return;
        }
        self.warnings.push(format!(
            "toy calibration discrepancy at r = {}: asymptotic CLs = {:.4} vs toy CLs = {:.4} +/- {:.4} ({sigmas:.2}σ discrepancy)",
            g(check.r_probe, 4),
            check.asymptotic_cls,
            check.toy_cls,
            check.toy_cls_err
        ));
        if sigmas > 3.0 {
            self.score = self.score.min(0.45);
        }
    }
}

/// CLs and CLb from `n_toys` toys per hypothesis and from the asymptotic formulas, at the asymptotic limit of `model`.
/// Where that cannot be calculated, the comparison is at $z_{\mathrm{cl}}$ uncertainties `sigma` above `best_r`.
fn compare_with_toys(
    model: &Model,
    opts: &AsymptoticValidityOptions,
    n_toys: usize,
    asimov: &mut ProfileCache<'_, Model>,
    best_r: f64,
    sigma: f64,
) -> EngineResult<ToyCalibrationCheck> {
    let limits = |prefit| crate::stats::limits(model, opts.cl, prefit, true, &crate::quiet);
    let r_probe = limits(false)
        .or_else(|_| limits(true))
        .ok()
        .and_then(|limits| limits.observed.or(Some(limits.expected[2])))
        .filter(|limit| limit.is_finite() && *limit > 0.0)
        .unwrap_or_else(|| {
            let from = if best_r.is_finite() {
                best_r.max(0.0)
            } else {
                0.0
            };
            let sigma = if sigma.is_finite() && sigma > 0.0 {
                sigma
            } else {
                1.0
            };
            (from + norm_isf(1.0 - opts.cl) * sigma).max(0.25)
        });

    let with_data = data_range(model, true)?;
    let mut data = ProfileCache::new(&with_data)?;
    let (asymptotic_cls, _, asymptotic_clb) = cls_at_r(&mut data, asimov, r_probe, true);
    let toy_options = HybridNewOptions {
        test_stat: opts.test_stat,
        toy_mode: opts.toy_mode,
        rule: HybridRule::Cls,
        cl: opts.cl,
        toys_per_point: n_toys,
        seed: opts.toy_seed,
        cls_acc: 0.0,
        full_b_toys: true,
        ..HybridNewOptions::default()
    };
    let toys = eval_hypo_test_with_clb_refinement(model, r_probe, &toy_options)
        .map_err(|e| map_likelihood_error("assess_asymptotic_validity", e))?;
    let discrepancy = |toy: f64, error: f64, asymptotic: f64| {
        let known = toy.is_finite() && asymptotic.is_finite() && error > 0.0;
        known.then(|| (toy - asymptotic).abs() / error)
    };
    let z_discrepancy = discrepancy(toys.cls, toys.cls_err, asymptotic_cls)
        .or_else(|| discrepancy(toys.clb, toys.clb_err, asymptotic_clb))
        .unwrap_or(f64::NAN);
    Ok(ToyCalibrationCheck {
        r_probe,
        n_toys: toys.q_sb.len(),
        n_b_toys: toys.q_b.len(),
        asymptotic_pb: 1.0 - asymptotic_clb,
        asymptotic_clb,
        toy_pb: 1.0 - toys.clb,
        toy_clb: toys.clb,
        toy_clb_err: toys.clb_err,
        asymptotic_cls,
        toy_cls: toys.cls,
        toy_cls_err: toys.cls_err,
        z_discrepancy,
    })
}

/// Score how well the asymptotic (Wilks / Wald / CCGV) formulas hold for a binned [`Model`]: from the counts in the
/// bins that decide the limit, the shape of the Asimov profile, nuisance parameters at a bound, and, with
/// `opts.toy_check_count`, a comparison with toys.
pub fn assess_asymptotic_validity(
    model: &Model,
    opts: &AsymptoticValidityOptions,
) -> Result<AsymptoticValidityScore, String> {
    assess_asymptotic_validity_typed(model, opts).map_err(String::from)
}

fn check_options(opts: &AsymptoticValidityOptions) -> EngineResult<()> {
    let refused = |message: String| {
        Err(EngineError::invalid_argument(
            "assess_asymptotic_validity",
            message,
        ))
    };
    let threshold = opts.sensitivity_threshold;
    if !(threshold > 0.0 && threshold <= 1.0) {
        return refused(format!(
            "sensitivity_threshold must be in (0, 1], got {threshold}"
        ));
    }
    if !opts.bound_tol.is_finite() || opts.bound_tol < 0.0 {
        return refused(format!(
            "bound_tol must be finite and >= 0, got {}",
            opts.bound_tol
        ));
    }
    if opts.toy_check_count == Some(0) {
        return refused("toy_check_count must be >= 1 when set".into());
    }
    Ok(())
}

/// [`assess_asymptotic_validity`] with a typed error (`REV-41`).
pub fn assess_asymptotic_validity_typed(
    model: &Model,
    opts: &AsymptoticValidityOptions,
) -> EngineResult<AsymptoticValidityScore> {
    model.validate_likelihood_typed()?;
    validate_cl_typed(opts.cl)?;
    check_options(opts)?;
    let poi = model.primary_poi();
    let poi_name = model.names[poi].clone();

    let background = minimize_typed(model, &[(poi_name.clone(), 0.0)], None, None)?;
    let best = minimize_typed(model, &[], None, None)?;
    let best_r = best.point[poi];
    let bins = SensitiveBins::new(model, &background.point, &best.point, opts);
    let active_bound_nuisances =
        at_a_bound(model, [&background.point, &best.point], opts.bound_tol);

    let asimov = AsimovProfile::dataset(model)?;
    let mut profile = ProfileCache::new(&asimov)?;
    let shape = AsimovProfile::new(&mut profile, &bins, &background.point);

    let mut scoring = Scoring {
        score: 1.0,
        warnings: Vec::new(),
    };
    scoring.counts(&bins);
    scoring.shape(&shape);
    scoring.bounds(&active_bound_nuisances);
    scoring.score = scoring.score.clamp(0.0, 1.0);

    let doubtful = AsymptoticRegime::of(scoring.score) != AsymptoticRegime::Reliable;
    let toy_calibration = match opts.toy_check_count {
        Some(n_toys) if doubtful || opts.always_run_toy_check => {
            let sigma = shape.sigma;
            let check = compare_with_toys(model, opts, n_toys, &mut profile, best_r, sigma)?;
            scoring.toys(&check);
            Some(check)
        }
        _ => None,
    };

    let Scoring { score, warnings } = scoring;
    let regime = AsymptoticRegime::of(score);
    Ok(AsymptoticValidityScore {
        poi_name,
        cl: opts.cl,
        score,
        regime,
        recommend_toys: regime == AsymptoticRegime::Unreliable,
        sensitive_bin_count: bins.selected.len(),
        sensitive_bin_min_expected_b: bins.min_background(),
        sensitive_bin_min_expected_sb: bins.min_with_signal(),
        effective_count_n_eff: bins.effective_count,
        asimov_sigma: shape.sigma,
        asimov_q_1sigma: shape.q1,
        asimov_q_2sigma: shape.q2,
        asimov_quadratic_deviation: shape.deviation(),
        active_bound_nuisances,
        zero_count_sensitive_bins: bins.low_or_empty(),
        warnings,
        toy_calibration,
    })
}
