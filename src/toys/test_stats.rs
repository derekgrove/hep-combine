//! All 6 CMS Combine test statistics (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
//!
//! # Scaling & Sign Conventions
//! Every test statistic in this module is returned on the standard $\chi^2$ / Wilks scale
//! $q = 2\,\Delta\mathrm{NLL} = -2\ln\lambda$, matching CMS Combine `arXiv:2404.06614` Eqs. (23)–(25)
//! and `test/plotTestStatCLs.py`.
//!
//! **Combine `HypoTestResult` factor-of-2 note:** Combine's internal RooStats classes
//! (`SimplerLikelihoodRatioTestStatOpt::Evaluate` and `ProfiledLikelihoodTestStatOpt::Evaluate`)
//! return $\Delta\mathrm{NLL} = q / 2$ (without the factor of 2). Use [`combine_half_scale`] when
//! comparing directly against values stored inside a Combine `RooStats::HypoTestResult` branch.
//! Because scaling by 2 is strictly monotonic, all $p$-values ($p_\mu$, $1 - p_b$, $\mathrm{CL}_s$,
//! $p_0$) are identical on both scales.
//!
//! **Combine `IR-15` sign convention for `LEP` and `TEV`:**
//! Both `Lep` and `Tev` implement Combine's exact sign convention
//! $q_{\mathrm{LEP/TEV}}(\mu) = -2\ln(\mathcal{L}(0)/\mathcal{L}(\mu)) = 2[\mathrm{NLL}(0) - \mathrm{NLL}(\mu)]$:
//! signal-like observations yield **positive** $q$ and background-like observations yield **negative**
//! $q$, so their exclusion tail direction is [`TailDirection::Left`] ($p_\mu = P(q \le q_{\mathrm{obs}} \mid \mu)$,
//! $1 - p_b = P(q \le q_{\mathrm{obs}} \mid 0)$).
//! Conversely, `Lhc`, `Profile`, and `Mlz` are non-negative likelihood ratios with
//! [`TailDirection::Right`] ($p = P(q \ge q_{\mathrm{obs}})$), and `LhcFc` is CMS Combine's
//! sign-flipped profile likelihood ratio (`ProfiledLikelihoodTestStatOpt::signFlipDef = 2`,
//! positive for $\hat\mu \le \mu$ and negative for $\hat\mu > \mu$) with [`TailDirection::Right`].

use crate::fit;
use crate::lbfgs;
use crate::model::Model;

/// Direction of the extreme / exclusion tail for a test statistic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailDirection {
    /// Right tail: $p = P(q^{\mathrm{toy}} \ge q^{\mathrm{obs}})$ (`Lhc`, `LhcFc`, `Profile`, `Mlz`).
    Right,
    /// Left tail: $p = P(q^{\mathrm{toy}} \le q^{\mathrm{obs}})$ (`Lep`, `Tev`, per Combine `IR-15`).
    Left,
}

/// The 6 CMS Combine test statistics (`--testStat LHC|LHCFC|Profile|LEP|TEV|MLZ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestStatKind {
    /// One-sided LHC upper-limit test statistic $\tilde{q}_\mu$ (`--testStat LHC` / `MPL` / `Atlas`):
    /// $0$ if $\hat\mu > \mu$, else $\max(0, 2[\mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu) - \mathrm{NLL}(\hat\mu_{\ge 0}, \hat\nu)])$.
    Lhc,
    /// CMS Combine sign-flipped profile likelihood ratio (`--testStat LHCFC` / `SFPL`,
    /// `ProfiledLikelihoodTestStatOpt::signFlipDef = 2`):
    /// $+2[\mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu) - \mathrm{NLL}(\hat\mu_\Omega, \hat\nu)]$
    /// when $\hat\mu_\Omega \le \mu$, and
    /// $-2[\mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu) - \mathrm{NLL}(\hat\mu_\Omega, \hat\nu)]$
    /// when $\hat\mu_\Omega > \mu$, respecting the model's physical domain $\Omega$.
    ///
    /// Note: CMS Combine's `--LHCmode LHC-feldman-cousins` uses [`TestStatKind::Profile`] (`PL`,
    /// non-negative two-sided profile likelihood ratio) paired with [`crate::toys::HybridRule::Pmu`].
    LhcFc,
    /// Two-sided profile likelihood ratio $t_\mu$ respecting the model's POI bounds (unconstrained
    /// below when `model.bounds[poi].0 < 0`):
    /// $\max(0, 2[\mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu) - \mathrm{NLL}(\hat\mu, \hat\nu)])$.
    Profile,
    /// LEP unprofiled simple likelihood ratio (`--testStat LEP` / `SLR`, exact Combine `IR-15` sign):
    /// $q_{\mathrm{LEP}}(\mu) = -2\ln(\mathcal{L}(0, \nu_0)/\mathcal{L}(\mu, \nu_0)) = 2[\mathrm{NLL}(0, \nu_0) - \mathrm{NLL}(\mu, \nu_0)]$
    /// with nuisances held fixed at nominal (or B-only snapshot).
    Lep,
    /// Tevatron profiled likelihood ratio (`--testStat TEV` / `ROPL`, exact Combine `IR-15` sign):
    /// $q_{\mathrm{TEV}}(\mu) = -2\ln(\mathcal{L}(0, \hat{\hat{\nu}}_0)/\mathcal{L}(\mu, \hat{\hat{\nu}}_\mu)) = 2[\mathrm{NLL}(0, \hat{\hat{\nu}}_0) - \mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu)]$.
    Tev,
    /// One-sided discovery test statistic $q_0$ (`LHC-significance` / `MLZ` discovery mode):
    /// $\max(0, 2[\mathrm{NLL}(0, \hat{\hat{\nu}}_0) - \mathrm{NLL}(\hat\mu, \hat\nu)])$ for $\hat\mu \ge 0$,
    /// and $0$ when $\hat\mu < 0$.
    ///
    /// Note: Combine's undocumented `--testStat MLZ` C++ class (`BestFitSigmaTestStat`) returns the
    /// raw MLE $\hat\mu$; that helper is also exposed as [`evaluate_best_fit_poi`].
    Mlz,
}

impl TestStatKind {
    /// Canonical Combine name (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`).
    pub fn as_str(self) -> &'static str {
        match self {
            TestStatKind::Lhc => "LHC",
            TestStatKind::LhcFc => "LHCFC",
            TestStatKind::Profile => "Profile",
            TestStatKind::Lep => "LEP",
            TestStatKind::Tev => "TEV",
            TestStatKind::Mlz => "MLZ",
        }
    }

    /// Parse a Combine `--testStat` token (including Combine's official aliases).
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lhc" | "modifiedprofilelikelihood" | "mpl" | "atlas" => Ok(TestStatKind::Lhc),
            "lhcfc" | "signflipprofilelikelihood" | "sfpl" => Ok(TestStatKind::LhcFc),
            "profile" | "profilelikelihood" | "pl" | "profilefc" | "fc" => {
                Ok(TestStatKind::Profile)
            }
            "lep" | "simplelikelihoodratio" | "slr" => Ok(TestStatKind::Lep),
            "tev" | "ratioofprofiledlikelihoods" | "ropl" => Ok(TestStatKind::Tev),
            "mlz" | "q0" | "discovery" => Ok(TestStatKind::Mlz),
            _ => Err(format!(
                "unknown testStat '{s}': expected one of LHC, LHCFC, Profile, LEP, TEV, MLZ"
            )),
        }
    }

    /// Tail direction used when integrating $p_\mu$ / $1 - p_b$ / $p_0$.
    pub fn tail_direction(self) -> TailDirection {
        match self {
            TestStatKind::Lhc | TestStatKind::LhcFc | TestStatKind::Profile | TestStatKind::Mlz => {
                TailDirection::Right
            }
            TestStatKind::Lep | TestStatKind::Tev => TailDirection::Left,
        }
    }
}

/// Convert a $q = 2\Delta\mathrm{NLL}$ value to Combine's internal `HypoTestResult` $\Delta\mathrm{NLL} = q/2$ scale.
pub fn combine_half_scale(q: f64) -> f64 {
    0.5 * q
}

/// Evaluate test statistic `kind` on `model` at primary POI hypothesis `mu`.
///
/// Returns $q$ on the $2\Delta\mathrm{NLL}$ scale (see module docs for Combine's $q/2$ storage
/// convention and `IR-15` signs).
pub fn evaluate_test_stat(model: &Model, kind: TestStatKind, mu: f64) -> Result<f64, String> {
    evaluate_test_stat_with_nuisances_hint_and_metric(model, kind, mu, None, None, None)
}

/// Evaluate test statistic `kind` on `model` at primary POI hypothesis `mu`, warm-starting the
/// unconstrained minimisation from an optional generation-point hint `gen_hint` (`PERF-05`, `TOY-14`).
#[allow(dead_code)]
pub(crate) fn evaluate_test_stat_with_hint(
    model: &Model,
    kind: TestStatKind,
    mu: f64,
    gen_hint: Option<&[f64]>,
) -> Result<f64, String> {
    evaluate_test_stat_with_nuisances_hint_and_metric(model, kind, mu, None, gen_hint, None)
}

/// Evaluate test statistic `kind` at `mu` with an optional warm-start hint `gen_hint` and cached
/// curvature [`fit::Metric`] for Hessian-preconditioned toy minimisations (`PERF-02`, `PERF-05`).
pub(crate) fn evaluate_test_stat_with_hint_and_metric(
    model: &Model,
    kind: TestStatKind,
    mu: f64,
    gen_hint: Option<&[f64]>,
    metric: Option<&fit::Metric>,
) -> Result<f64, String> {
    evaluate_test_stat_with_nuisances_hint_and_metric(model, kind, mu, None, gen_hint, metric)
}

/// Evaluate test statistic `kind` at `mu`, optionally supplying fixed nuisance parameters
/// `fixed_nuisances` (used by `TestStatKind::Lep` when evaluating around a B-only fitted nuisance
/// vector instead of nominal).
pub fn evaluate_test_stat_with_nuisances(
    model: &Model,
    kind: TestStatKind,
    mu: f64,
    fixed_nuisances: Option<&[f64]>,
) -> Result<f64, String> {
    evaluate_test_stat_with_nuisances_hint_and_metric(model, kind, mu, fixed_nuisances, None, None)
}

/// Internal implementation supporting fixed LEP nuisances, an optional warm-start hint `gen_hint`,
/// and an optional cached curvature [`fit::Metric`] without cloning `Model` (`PERF-02`, `PERF-05`).
pub(crate) fn evaluate_test_stat_with_nuisances_hint_and_metric(
    model: &Model,
    kind: TestStatKind,
    mu: f64,
    fixed_nuisances: Option<&[f64]>,
    gen_hint: Option<&[f64]>,
    metric: Option<&fit::Metric>,
) -> Result<f64, String> {
    if !mu.is_finite() {
        return Err(format!("evaluate_test_stat: mu must be finite, got {mu}"));
    }
    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let valid_hint = gen_hint.filter(|h| h.len() == model.names.len());

    match kind {
        TestStatKind::Lep => {
            let mut p0 = match fixed_nuisances {
                Some(nuis) if nuis.len() == model.names.len() => nuis.to_vec(),
                Some(nuis) => {
                    return Err(format!(
                        "evaluate_test_stat(LEP): fixed_nuisances length {} != model params {}",
                        nuis.len(),
                        model.names.len()
                    ));
                }
                None => model.nominal(0.0),
            };
            p0[poi_idx] = 0.0;
            let mut pmu = p0.clone();
            pmu[poi_idx] = mu;
            // Fixed nuisances (including unprofiled BB-lite shifts via nll_prefit):
            // q_LEP = -2 ln(L(0, nu0) / L(mu, nu0)) = 2 [NLL(0, nu0) - NLL(mu, nu0)].
            let nll0 = model.nll_prefit(&p0);
            let nll_mu = model.nll_prefit(&pmu);
            if !nll0.is_finite() || !nll_mu.is_finite() {
                return Err(format!(
                    "evaluate_test_stat(LEP): non-finite NLL (nll0={nll0}, nll_mu={nll_mu})"
                ));
            }
            Ok(2.0 * (nll0 - nll_mu))
        }
        TestStatKind::Tev => {
            let mut start0 = match valid_hint {
                Some(h) => h.to_vec(),
                None => model.nominal(0.0),
            };
            start0[poi_idx] = 0.0;
            let (nll0, pt0) = fast_minimize_best_with_bounds_and_metric(
                model,
                &[(poi_name.clone(), 0.0)],
                Some(&start0),
                &[],
                None,
                metric,
            )?;
            let mut start_mu = pt0;
            start_mu[poi_idx] = mu;
            let (nll_mu, _) = fast_minimize_best_with_bounds_and_metric(
                model,
                &[(poi_name, mu)],
                Some(&start_mu),
                &[],
                None,
                metric,
            )?;
            if !nll0.is_finite() || !nll_mu.is_finite() {
                return Err(format!(
                    "evaluate_test_stat(TEV): non-finite NLL (nll0={nll0}, nll_mu={nll_mu})"
                ));
            }
            // q_TEV = -2 ln(L(0, nu_hat0) / L(mu, nu_hat_mu)) = 2 [NLL(0, nu_hat0) - NLL(mu, nu_hat_mu)].
            Ok(2.0 * (nll0 - nll_mu))
        }
        TestStatKind::Lhc => {
            // Physical boundary hat_mu >= 0, one-sided upper limit: 0 if hat_mu > mu.
            let ov = poi_lower_bound_override(model, poi_idx, 0.0, mu);
            let overrides = ov.as_slice();
            let (mut nll_best, mut best_pt) =
                unconstrained_best(model, poi_idx, mu, overrides, valid_hint, metric)?;
            let mut hat_mu = best_pt[poi_idx];
            if hat_mu > mu + 1e-12 {
                return Ok(0.0);
            }
            let (nll_mu, pt_mu) = fast_minimize_best_with_bounds_and_metric(
                model,
                &[(poi_name, mu)],
                Some(&best_pt),
                overrides,
                Some(nll_best),
                metric,
            )?;
            // Guard against numerical overshoot where constrained fit finds a deeper minimum:
            // re-run unconstrained from pt_mu so we never suffer Combine's discovery-zeroing bug.
            if nll_mu < nll_best - 1e-7 {
                let (nll_re, pt_re, _) = fast_minimize_with_bounds_and_metric(
                    model,
                    &[],
                    Some(&pt_mu),
                    overrides,
                    metric,
                )?;
                if nll_re < nll_best {
                    nll_best = nll_re;
                    best_pt = pt_re;
                    hat_mu = best_pt[poi_idx];
                    if hat_mu > mu + 1e-12 {
                        return Ok(0.0);
                    }
                }
            }
            Ok((2.0 * (nll_mu - nll_best)).max(0.0))
        }
        TestStatKind::LhcFc => {
            // CMS Combine `ProfiledLikelihoodTestStatOpt::signFlipDef = 2` (TOY-07):
            // +2 * (NLL(mu) - NLL(hat_mu)) when hat_mu <= mu,
            // -2 * (NLL(mu) - NLL(hat_mu)) when hat_mu > mu,
            // preserving the model's physical domain (negative lower bounds for e.g. kappa_lambda)
            // and rejecting tested points outside model bounds (`REV-STAT-07.1`).
            let (q_mag, hat_mu) = evaluate_fc_profile_with_hat_hint_and_metric(
                model, mu, "LHCFC", valid_hint, metric,
            )?;
            if hat_mu > mu + 1e-12 {
                Ok(-q_mag)
            } else {
                Ok(q_mag)
            }
        }
        TestStatKind::Profile => {
            // Two-sided profile likelihood ratio respecting model.bounds[poi_idx] (unconstrained
            // below when bounds[poi_idx].0 < 0).
            let ov = poi_span_override(model, poi_idx, mu);
            let overrides = ov.as_slice();
            let (mut nll_best, best_pt) =
                unconstrained_best(model, poi_idx, mu, overrides, valid_hint, metric)?;
            let (nll_mu, pt_mu) = fast_minimize_best_with_bounds_and_metric(
                model,
                &[(poi_name, mu)],
                Some(&best_pt),
                overrides,
                Some(nll_best),
                metric,
            )?;
            if nll_mu < nll_best - 1e-7 {
                let (nll_re, _, _) = fast_minimize_with_bounds_and_metric(
                    model,
                    &[],
                    Some(&pt_mu),
                    overrides,
                    metric,
                )?;
                if nll_re < nll_best {
                    nll_best = nll_re;
                }
            }
            Ok((2.0 * (nll_mu - nll_best)).max(0.0))
        }
        TestStatKind::Mlz => {
            // One-sided discovery test statistic q_0:
            // 2 * [NLL(0, nu_hat0) - NLL(hat_mu, hat_nu)] for hat_mu >= 0, else 0.
            let (mut nll_best, mut best_pt) =
                unconstrained_best(model, poi_idx, 0.0, &[], valid_hint, metric)?;
            let mut hat_mu = best_pt[poi_idx];
            if hat_mu <= 0.0 {
                return Ok(0.0);
            }
            let (nll0, pt0) = fast_minimize_best_with_bounds_and_metric(
                model,
                &[(poi_name, 0.0)],
                Some(&best_pt),
                &[],
                Some(nll_best),
                metric,
            )?;
            if nll0 < nll_best - 1e-7 {
                let (nll_re, pt_re, _) =
                    fast_minimize_with_bounds_and_metric(model, &[], Some(&pt0), &[], metric)?;
                if nll_re < nll_best {
                    nll_best = nll_re;
                    best_pt = pt_re;
                    hat_mu = best_pt[poi_idx];
                    if hat_mu <= 0.0 {
                        return Ok(0.0);
                    }
                }
            }
            Ok((2.0 * (nll0 - nll_best)).max(0.0))
        }
    }
}

/// Evaluate the non-negative 1D unified Feldman–Cousins profile likelihood ratio
/// $q_{\mathrm{FC}}(\mu) = \max(0, 2[\mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu) - \mathrm{NLL}_\Omega(\hat\mu, \hat\nu)])$
/// over the model's physical domain $\Omega = [\min(0, \mathrm{lo}), \mathrm{hi}]$ (rejecting
/// $\mu \notin \Omega$), returning `(q_fc, hat_mu)`.
pub(crate) fn evaluate_fc_profile_with_hat(
    model: &Model,
    mu: f64,
    ctx: &str,
) -> Result<(f64, f64), String> {
    evaluate_fc_profile_with_hat_hint_and_metric(model, mu, ctx, None, None)
}

/// Internal variant of [`evaluate_fc_profile_with_hat`] accepting an optional warm-start hint
/// `gen_hint` and optional cached [`fit::Metric`] without cloning `Model`.
pub(crate) fn evaluate_fc_profile_with_hat_hint_and_metric(
    model: &Model,
    mu: f64,
    ctx: &str,
    gen_hint: Option<&[f64]>,
    metric: Option<&fit::Metric>,
) -> Result<(f64, f64), String> {
    if !mu.is_finite() {
        return Err(format!(
            "evaluate_test_stat({ctx}): mu must be finite, got {mu}"
        ));
    }
    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let (lo, hi) = model.bounds[poi_idx];
    let phys_lo = if lo < 0.0 { lo } else { 0.0 };
    if mu < phys_lo || mu > hi {
        return Err(format!(
            "evaluate_test_stat({ctx}): tested value {mu} for POI '{poi_name}' lies outside model bounds [{phys_lo}, {hi}]"
        ));
    }
    let ov = if phys_lo == lo {
        None
    } else {
        Some((poi_idx, (phys_lo, hi)))
    };
    let overrides = ov.as_slice();
    let (mut nll_best, mut best_pt) =
        unconstrained_best(model, poi_idx, mu, overrides, gen_hint, metric)?;
    let (nll_mu, pt_mu) = fast_minimize_best_with_bounds_and_metric(
        model,
        &[(poi_name, mu)],
        Some(&best_pt),
        overrides,
        Some(nll_best),
        metric,
    )?;
    if nll_mu < nll_best - 1e-7 {
        let (nll_re, pt_re, _) =
            fast_minimize_with_bounds_and_metric(model, &[], Some(&pt_mu), overrides, metric)?;
        if nll_re < nll_best {
            nll_best = nll_re;
            best_pt = pt_re;
        }
    }
    let q_mag = (2.0 * (nll_mu - nll_best)).max(0.0);
    Ok((q_mag, best_pt[poi_idx]))
}

/// Evaluate the non-negative 1D unified Feldman–Cousins profile likelihood ratio
/// $q_{\mathrm{FC}}(\mu) \ge 0$ on the model's physical domain (used by [`super::feldman_cousins`]).
pub(crate) fn evaluate_fc_profile(model: &Model, mu: f64) -> Result<f64, String> {
    evaluate_fc_profile_with_hat(model, mu, "FC").map(|(q, _)| q)
}

/// Warm-started variant of [`evaluate_fc_profile`] for toy ensembles (`PERF-05`, `TOY-14`).
#[allow(dead_code)]
pub(crate) fn evaluate_fc_profile_with_hint(
    model: &Model,
    mu: f64,
    gen_hint: Option<&[f64]>,
) -> Result<f64, String> {
    evaluate_fc_profile_with_hat_hint_and_metric(model, mu, "FC", gen_hint, None).map(|(q, _)| q)
}

/// Warm-started and Hessian-preconditioned variant of [`evaluate_fc_profile`] (`PERF-02`, `TOY-14`).
pub(crate) fn evaluate_fc_profile_with_hint_and_metric(
    model: &Model,
    mu: f64,
    gen_hint: Option<&[f64]>,
    metric: Option<&fit::Metric>,
) -> Result<f64, String> {
    evaluate_fc_profile_with_hat_hint_and_metric(model, mu, "FC", gen_hint, metric).map(|(q, _)| q)
}

/// Evaluate Combine's raw `BestFitSigmaTestStat` ($\hat\mu$, unconstrained MLE of the primary POI).
pub fn evaluate_best_fit_poi(model: &Model) -> Result<f64, String> {
    let poi_idx = model.primary_poi();
    let (_, pt) = unconstrained_best(model, poi_idx, model.initial[poi_idx], &[], None, None)?;
    Ok(pt[poi_idx])
}

/// Evaluate the general $K$-dimensional unified Feldman–Cousins profile likelihood ratio
/// $q_{\mathrm{FC}}(\vec{\mu}) = \max(0, 2[\mathrm{NLL}(\vec{\mu}, \hat{\hat{\nu}}(\vec{\mu})) - \mathrm{NLL}_\Omega(\hat{\vec{\mu}}, \hat\nu)])$
/// over arbitrary POIs `poi_vals`, respecting each POI's physical bounds in `model.bounds`.
pub fn evaluate_test_stat_multi_poi(
    model: &Model,
    poi_vals: &[(String, f64)],
) -> Result<f64, String> {
    evaluate_test_stat_multi_poi_with_hint_and_metric(model, poi_vals, None, None)
}

/// Warm-started variant of [`evaluate_test_stat_multi_poi`] with zero `Model::clone()` (`PERF-05`, `TOY-14`).
#[allow(dead_code)]
pub(crate) fn evaluate_test_stat_multi_poi_with_hint(
    model: &Model,
    poi_vals: &[(String, f64)],
    gen_hint: Option<&[f64]>,
) -> Result<f64, String> {
    evaluate_test_stat_multi_poi_with_hint_and_metric(model, poi_vals, gen_hint, None)
}

/// Warm-started and Hessian-preconditioned variant of [`evaluate_test_stat_multi_poi`] (`PERF-02`, `TOY-14`).
pub(crate) fn evaluate_test_stat_multi_poi_with_hint_and_metric(
    model: &Model,
    poi_vals: &[(String, f64)],
    gen_hint: Option<&[f64]>,
    metric: Option<&fit::Metric>,
) -> Result<f64, String> {
    if poi_vals.is_empty() {
        return Err("evaluate_test_stat_multi_poi: poi_vals must not be empty".into());
    }
    let mut fixed_indices = Vec::with_capacity(poi_vals.len());
    for (name, val) in poi_vals {
        if !val.is_finite() {
            return Err(format!(
                "evaluate_test_stat_multi_poi: POI '{name}' value {val} is not finite"
            ));
        }
        let idx = model
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("evaluate_test_stat_multi_poi: unknown POI '{name}'"))?;
        // Reject tested points outside the model's physical domain rather than silently widening
        // Ω per tested point (`REV-STAT-07.1`).
        let (lo, hi) = model.bounds[idx];
        if *val < lo || *val > hi {
            return Err(format!(
                "evaluate_test_stat_multi_poi: tested value {} for POI '{name}' lies outside model bounds [{lo}, {hi}]",
                *val
            ));
        }
        fixed_indices.push(idx);
    }

    // Unconstrained best fit over Ω: 1 fit warm-started from `gen_hint` (or `model.initial`),
    // only running fallback starts if the first fit failed, returned non-finite NLL, or did not converge.
    let valid_hint = gen_hint.filter(|h| h.len() == model.names.len());
    let first = fast_minimize_with_bounds_and_metric(model, &[], valid_hint, &[], metric);
    let (mut nll_best, best_pt) = match first {
        Ok((nll, pt, true)) if nll.is_finite() => (nll, pt),
        other => {
            let mut best: Option<(f64, Vec<f64>, bool)> = None;
            let mut first_err: Option<String> = None;
            let mut consider = |res: Result<(f64, Vec<f64>, bool), String>| match res {
                Ok((nll, pt, conv)) if nll.is_finite() => {
                    let replace = match &best {
                        None => true,
                        Some((bn, _, bc)) => {
                            (conv && !*bc && nll <= *bn + 1e-6)
                                || (conv == *bc && nll < *bn)
                                || (!conv && *bc && nll < *bn - 1e-6)
                        }
                    };
                    if replace {
                        best = Some((nll, pt, conv));
                    }
                }
                Ok(_) => {}
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            };
            consider(other);
            if valid_hint.is_some() {
                consider(fast_minimize_with_bounds_and_metric(
                    model,
                    &[],
                    None,
                    &[],
                    metric,
                ));
            }
            let mut alt_start = model.initial.clone();
            for (&idx, (_, val)) in fixed_indices.iter().zip(poi_vals) {
                alt_start[idx] = *val;
            }
            consider(fast_minimize_with_bounds_and_metric(
                model,
                &[],
                Some(&alt_start),
                &[],
                metric,
            ));
            match best {
                Some((nll, pt, _)) => (nll, pt),
                None => {
                    return Err(first_err.unwrap_or_else(|| {
                        "evaluate_test_stat_multi_poi: all unconstrained starts returned non-finite NLL"
                            .into()
                    }));
                }
            }
        }
    };

    // Conditional best fit with all tested POIs fixed (1 fit warm-started from `best_pt`).
    let (nll_cond, pt_cond) = fast_minimize_best_with_bounds_and_metric(
        model,
        poi_vals,
        Some(&best_pt),
        &[],
        Some(nll_best),
        metric,
    )?;
    if nll_cond < nll_best - 1e-7 {
        let (nll_re, _, _) =
            fast_minimize_with_bounds_and_metric(model, &[], Some(&pt_cond), &[], metric)?;
        if nll_re < nll_best {
            nll_best = nll_re;
        }
    }
    Ok((2.0 * (nll_cond - nll_best)).max(0.0))
}

fn poi_lower_bound_override(
    model: &Model,
    poi_idx: usize,
    min_lo: f64,
    mu: f64,
) -> Option<(usize, (f64, f64))> {
    let (lo, hi) = model.bounds[poi_idx];
    let new_lo = lo.max(min_lo);
    let new_hi = if hi < mu {
        (mu * 2.0).max(mu + 1.0)
    } else {
        hi
    };
    if new_lo == lo && new_hi == hi {
        None
    } else {
        Some((poi_idx, (new_lo, new_hi)))
    }
}

fn poi_span_override(model: &Model, poi_idx: usize, mu: f64) -> Option<(usize, (f64, f64))> {
    let (lo, hi) = model.bounds[poi_idx];
    let new_lo = if mu < lo { mu } else { lo };
    let new_hi = if mu > hi {
        (mu * 2.0).max(mu + 1.0)
    } else {
        hi
    };
    if new_lo == lo && new_hi == hi {
        None
    } else {
        Some((poi_idx, (new_lo, new_hi)))
    }
}

#[inline]
fn effective_bound(
    model: &Model,
    idx: usize,
    bound_overrides: &[(usize, (f64, f64))],
) -> (f64, f64) {
    bound_overrides
        .iter()
        .rev()
        .find(|&&(k, _)| k == idx)
        .map_or(model.bounds[idx], |&(_, b)| b)
}

/// Unconstrained best fit warm-started from `gen_hint` (or `model.initial` when `None`),
/// running 1 minimisation on the fast path and only trying fallback starts (`initial`, `r = 0`,
/// `r = mu`) if the first fit fails, returns non-finite NLL, or fails to converge (`PERF-05`, `TOY-14`).
fn unconstrained_best(
    model: &Model,
    poi_idx: usize,
    mu: f64,
    bound_overrides: &[(usize, (f64, f64))],
    gen_hint: Option<&[f64]>,
    metric: Option<&fit::Metric>,
) -> Result<(f64, Vec<f64>), String> {
    let valid_hint = gen_hint.filter(|h| h.len() == model.names.len());
    let first =
        fast_minimize_with_bounds_and_metric(model, &[], valid_hint, bound_overrides, metric);
    let mut best: Option<(f64, Vec<f64>, bool)> = None;
    let mut first_err: Option<String> = None;
    let mut consider = |res: Result<(f64, Vec<f64>, bool), String>| match res {
        Ok((nll, pt, conv)) => {
            if !nll.is_finite() {
                return;
            }
            let replace = match &best {
                None => true,
                Some((bn, _, bc)) => {
                    (conv && !*bc && nll <= *bn + 1e-6)
                        || (conv == *bc && nll < *bn)
                        || (!conv && *bc && nll < *bn - 1e-6)
                }
            };
            if replace {
                best = Some((nll, pt, conv));
            }
        }
        Err(e) => {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
    };

    match first {
        Ok((nll, pt, true)) if nll.is_finite() => return Ok((nll, pt)),
        other => consider(other),
    }

    if valid_hint.is_some() {
        consider(fast_minimize_with_bounds_and_metric(
            model,
            &[],
            None,
            bound_overrides,
            metric,
        ));
    }

    let (lo, hi) = effective_bound(model, poi_idx, bound_overrides);
    let s0_r = 0.0_f64.clamp(lo, hi);
    let mut start0 = model.nominal(s0_r);
    start0[poi_idx] = s0_r;
    consider(fast_minimize_with_bounds_and_metric(
        model,
        &[],
        Some(&start0),
        bound_overrides,
        metric,
    ));

    if (mu - s0_r).abs() > 1e-9 && mu.is_finite() {
        let sm_r = mu.clamp(lo, hi);
        let mut start_mu = model.nominal(sm_r);
        start_mu[poi_idx] = sm_r;
        consider(fast_minimize_with_bounds_and_metric(
            model,
            &[],
            Some(&start_mu),
            bound_overrides,
            metric,
        ));
    }

    match best {
        Some((nll, pt, _)) => Ok((nll, pt)),
        None => Err(first_err.unwrap_or_else(|| {
            "unconstrained_best: all minimisation starts returned non-finite NLL".into()
        })),
    }
}

/// Fast conditional fit warm-started from `start`, falling back to `model.initial` only if the
/// first minimisation fails, returns non-finite NLL, or does not converge (`PERF-05`, `TOY-14`).
pub(crate) fn fast_minimize_best(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(f64, Vec<f64>), String> {
    fast_minimize_best_with_bounds_and_metric(model, fixed, start, &[], None, None)
}

/// Fast conditional fit with optional parameter bound overrides, unconstrained reference NLL, and
/// cached curvature [`fit::Metric`]: runs 1 minimisation from `start`, falling back to `model.initial`
/// only on failure, non-finite NLL, non-convergence, or negative test statistic beyond tolerance
/// (`nll_cond - nll_best < -1e-5`).
pub(crate) fn fast_minimize_best_with_bounds_and_metric(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    bound_overrides: &[(usize, (f64, f64))],
    ref_unconstrained_nll: Option<f64>,
    metric: Option<&fit::Metric>,
) -> Result<(f64, Vec<f64>), String> {
    let first = fast_minimize_with_bounds_and_metric(model, fixed, start, bound_overrides, metric);
    let needs_fallback = match &first {
        Err(_) => true,
        Ok((nll, _, conv)) => {
            !nll.is_finite()
                || !*conv
                || ref_unconstrained_nll.is_some_and(|nll_best| *nll - nll_best < -1e-5)
        }
    };
    if !needs_fallback || start.is_none() {
        return first.map(|(nll, pt, _)| (nll, pt));
    }

    let fallback =
        fast_minimize_with_bounds_and_metric(model, fixed, None, bound_overrides, metric);
    match (first, fallback) {
        (Ok((n1, p1, c1)), Ok((n2, p2, c2))) => {
            let pick_second = if !n1.is_finite() {
                n2.is_finite()
            } else if !n2.is_finite() {
                false
            } else if c2 && !c1 && n2 <= n1 + 1e-6 {
                true
            } else if c1 && !c2 && n1 <= n2 + 1e-6 {
                false
            } else {
                n2 < n1
            };
            if pick_second {
                Ok((n2, p2))
            } else {
                Ok((n1, p1))
            }
        }
        (Ok((n1, p1, _)), Err(_)) => Ok((n1, p1)),
        (Err(_), Ok((n2, p2, _))) => Ok((n2, p2)),
        (Err(e1), Err(_)) => Err(e1),
    }
}

/// Inner box-constrained minimisation over `free` indices with precomputed `bounds`,
/// using Hessian-preconditioned active-set L-BFGS-B whenever `metric` provides an SPD sub-Hessian
/// (`PERF-02`, `PERF-05`).
fn minimize_free_subspace(
    model: &Model,
    full: &[f64],
    free: &[usize],
    x0: &[f64],
    bounds: &[(f64, f64)],
    metric: Option<&fit::Metric>,
) -> (f64, Vec<f64>, f64) {
    let mut work = full.to_vec();
    let mut scratch = model.new_scratch();
    let mut fg = |x: &[f64]| {
        for (k, &i) in free.iter().enumerate() {
            work[i] = x[k];
        }
        let (v, gr) = model.nll_and_grad_with_scratch(&work, &mut scratch);
        let g_free: Vec<f64> = free.iter().map(|&i| gr[i]).collect();
        if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
            (f64::INFINITY, vec![0.0; free.len()])
        } else {
            (v, g_free)
        }
    };
    let outcome = match metric.and_then(|m| m.sub_hessian(free)) {
        Some(h_sub) => {
            let pre_opts = lbfgs::Options {
                max_evaluations: 200,
                ..lbfgs::Options::default()
            };
            let first = lbfgs::minimize_preconditioned(&mut fg, x0, bounds, &pre_opts, &h_sub);
            if first.f.is_finite() && first.message.starts_with("CONVERGENCE") {
                first
            } else {
                // Fall back to standard L-BFGS-B from the best point reached so far.
                let alt = lbfgs::minimize(&mut fg, &first.x, bounds, &lbfgs::Options::default());
                if alt.f.is_finite() && (!first.f.is_finite() || alt.f <= first.f) {
                    alt
                } else {
                    first
                }
            }
        }
        None => lbfgs::minimize(&mut fg, x0, bounds, &lbfgs::Options::default()),
    };
    let pg_norm = outcome
        .x
        .iter()
        .zip(&outcome.gradient)
        .zip(bounds)
        .map(|((&x, &g), &(lo, hi))| ((x - g).clamp(lo, hi) - x).abs())
        .fold(0.0f64, f64::max);
    let mut pt = full.to_vec();
    for (k, &i) in free.iter().enumerate() {
        pt[i] = outcome.x[k];
    }
    (outcome.f, pt, pg_norm)
}

/// Lightweight L-BFGS-B NLL minimizer (no Hessian/eigendecomposition overhead), with automatic
/// Newton fallback via [`fit::fit`] if L-BFGS-B leaves a non-negligible projected gradient.
#[allow(dead_code)]
pub(crate) fn fast_minimize(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(f64, Vec<f64>), String> {
    fast_minimize_with_bounds_and_metric(model, fixed, start, &[], None)
        .map(|(nll, pt, _)| (nll, pt))
}

/// Lightweight box-constrained NLL minimizer supporting per-parameter `bound_overrides` and
/// Hessian-preconditioned active-set L-BFGS-B without cloning `Model` on the fast path, returning
/// `(nll, point, converged)` (`PERF-02`, `PERF-05`, `TOY-14`).
pub(crate) fn fast_minimize_with_bounds_and_metric(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    bound_overrides: &[(usize, (f64, f64))],
    metric: Option<&fit::Metric>,
) -> Result<(f64, Vec<f64>, bool), String> {
    let mut bb_overrides: Vec<(usize, f64)> = Vec::new();
    let mut held: Vec<(usize, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        if let Some(idx) = model.names.iter().position(|n| n == name) {
            held.push((idx, *val));
        } else if let Some(bin_idx) = model.bb_index(name) {
            bb_overrides.push((bin_idx, *val));
        } else {
            return Err(format!("cannot fix {name}: no such parameter"));
        }
    }
    let overridden;
    let model = if bb_overrides.is_empty() {
        model
    } else {
        let mut m = model.clone();
        for (bin_idx, val) in bb_overrides {
            m.bb_frozen[bin_idx] = Some(val);
        }
        overridden = m;
        &overridden
    };
    for &k in &model.constant {
        if !held.iter().any(|&(idx, _)| idx == k) {
            held.push((k, model.initial[k]));
        }
    }

    let raw_full = start
        .map(|s| s.to_vec())
        .unwrap_or_else(|| model.initial.clone());
    let fixed_updates: Vec<(usize, f64)> = if start.is_some() {
        held.iter()
            .copied()
            .filter(|&(idx, val)| (val - raw_full[idx]).abs() > 0.0)
            .collect()
    } else {
        Vec::new()
    };

    let mut full = raw_full;
    for &(idx, val) in &held {
        full[idx] = val;
    }

    let free: Vec<usize> = (0..model.names.len())
        .filter(|i| !held.iter().any(|&(idx, _)| idx == *i))
        .collect();
    if free.is_empty() {
        let v = model.nll(&full);
        return Ok((v, full, v.is_finite()));
    }

    let bounds: Vec<(f64, f64)> = free
        .iter()
        .map(|&i| effective_bound(model, i, bound_overrides))
        .collect();
    for (k, &idx) in free.iter().enumerate() {
        full[idx] = full[idx].clamp(bounds[k].0, bounds[k].1);
    }

    // First-order profile tangent warm-start when fixing parameters from an unconstrained point.
    if let (Some(start_pt), Some(m)) = (start, metric) {
        if !fixed_updates.is_empty() {
            if let Some(pred_full) = m.predict_warm_start(start_pt, &fixed_updates, &free, &bounds)
            {
                let nll_raw = model.nll(&full);
                let nll_pred = model.nll(&pred_full);
                if nll_pred.is_finite() && (!nll_raw.is_finite() || nll_pred < nll_raw) {
                    full = pred_full;
                }
            }
        }
    }

    let mut x0: Vec<f64> = free
        .iter()
        .zip(&bounds)
        .map(|(&i, &(lo, hi))| full[i].clamp(lo, hi))
        .collect();

    // Guard against non-finite initial NLL (e.g. zero background with n_obs > 0 starting at r = 0).
    let mut probe = full.clone();
    for (k, &i) in free.iter().enumerate() {
        probe[i] = x0[k];
    }
    if !model.nll(&probe).is_finite() {
        let poi_idx = model.primary_poi();
        if let Some(pos) = free.iter().position(|&i| i == poi_idx) {
            let (lo, hi) = bounds[pos];
            for candidate in [1.0_f64, 0.5, 2.0, 10.0, 0.1] {
                let r_try = candidate.clamp(lo, hi);
                x0[pos] = r_try;
                probe[poi_idx] = r_try;
                if model.nll(&probe).is_finite() {
                    break;
                }
            }
        }
    }

    let (f_val, pt, pg_norm) = minimize_free_subspace(model, &full, &free, &x0, &bounds, metric);

    // Check projected gradient norm; fall back to full Newton fit only if L-BFGS-B stalled.
    if !f_val.is_finite() || pg_norm > 1e-4 {
        let bounded_clone;
        let fit_model = if bound_overrides.is_empty() {
            model
        } else {
            let mut m = model.clone();
            for &(idx, b) in bound_overrides {
                m.bounds[idx] = b;
            }
            bounded_clone = m;
            &bounded_clone
        };
        if let Ok(res) = fit::fit(fit_model, fixed, Some(&pt), &crate::quiet) {
            if res.nll.is_finite() && (!f_val.is_finite() || res.nll <= f_val) {
                return Ok((res.nll, res.point, res.converged));
            }
        }
    }
    let converged = f_val.is_finite() && pg_norm <= 1e-4;
    Ok((f_val, pt, converged))
}
