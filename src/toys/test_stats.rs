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
    /// non-negative two-sided profile likelihood ratio) paired with [`HybridRule::Pmu`].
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
            "profile" | "profilelikelihood" | "pl" | "profilefc" | "fc" => Ok(TestStatKind::Profile),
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
    evaluate_test_stat_with_nuisances(model, kind, mu, None)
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
    if !mu.is_finite() {
        return Err(format!("evaluate_test_stat: mu must be finite, got {mu}"));
    }
    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();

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
            let start0 = model.nominal(0.0);
            let (nll0, pt0) =
                fast_minimize_best(model, &[(poi_name.clone(), 0.0)], Some(&start0))?;
            let mut start_mu = pt0;
            start_mu[poi_idx] = mu;
            let (nll_mu, _) = fast_minimize_best(model, &[(poi_name, mu)], Some(&start_mu))?;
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
            let m_phys = model_with_poi_lower_bound(model, poi_idx, 0.0, mu);
            let (mut nll_best, mut best_pt) = unconstrained_best(&m_phys, poi_idx, mu)?;
            let mut hat_mu = best_pt[poi_idx];
            if hat_mu > mu + 1e-12 {
                return Ok(0.0);
            }
            let mut start_mu = best_pt.clone();
            start_mu[poi_idx] = mu;
            let (nll_mu, pt_mu) = fast_minimize_best(&m_phys, &[(poi_name, mu)], Some(&start_mu))?;
            // Guard against numerical overshoot where constrained fit finds a deeper minimum:
            // re-run unconstrained from pt_mu so we never suffer Combine's discovery-zeroing bug.
            if nll_mu < nll_best - 1e-7 {
                let (nll_re, pt_re) = fast_minimize(&m_phys, &[], Some(&pt_mu))?;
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
            let (q_mag, hat_mu) = evaluate_fc_profile_with_hat(model, mu, "LHCFC")?;
            if hat_mu > mu + 1e-12 {
                Ok(-q_mag)
            } else {
                Ok(q_mag)
            }
        }
        TestStatKind::Profile => {
            // Two-sided profile likelihood ratio respecting model.bounds[poi_idx] (unconstrained
            // below when bounds[poi_idx].0 < 0).
            let m_prof = model_with_poi_span(model, poi_idx, mu);
            let (mut nll_best, best_pt) = unconstrained_best(&m_prof, poi_idx, mu)?;
            let mut start_mu = best_pt;
            start_mu[poi_idx] = mu;
            let (nll_mu, pt_mu) = fast_minimize_best(&m_prof, &[(poi_name, mu)], Some(&start_mu))?;
            if nll_mu < nll_best - 1e-7 {
                let (nll_re, _) = fast_minimize(&m_prof, &[], Some(&pt_mu))?;
                if nll_re < nll_best {
                    nll_best = nll_re;
                }
            }
            Ok((2.0 * (nll_mu - nll_best)).max(0.0))
        }
        TestStatKind::Mlz => {
            // One-sided discovery test statistic q_0:
            // 2 * [NLL(0, nu_hat0) - NLL(hat_mu, hat_nu)] for hat_mu >= 0, else 0.
            let (mut nll_best, mut best_pt) = unconstrained_best(model, poi_idx, 0.0)?;
            let mut hat_mu = best_pt[poi_idx];
            if hat_mu <= 0.0 {
                return Ok(0.0);
            }
            let mut start0 = best_pt.clone();
            start0[poi_idx] = 0.0;
            let (nll0, pt0) = fast_minimize_best(model, &[(poi_name, 0.0)], Some(&start0))?;
            if nll0 < nll_best - 1e-7 {
                let (nll_re, pt_re) = fast_minimize(model, &[], Some(&pt0))?;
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
    if !mu.is_finite() {
        return Err(format!("evaluate_test_stat({ctx}): mu must be finite, got {mu}"));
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
    let mut m_phys = model.clone();
    m_phys.bounds[poi_idx].0 = phys_lo;
    let (mut nll_best, mut best_pt) = unconstrained_best(&m_phys, poi_idx, mu)?;
    let mut start_mu = best_pt.clone();
    start_mu[poi_idx] = mu;
    let (nll_mu, pt_mu) = fast_minimize_best(&m_phys, &[(poi_name, mu)], Some(&start_mu))?;
    if nll_mu < nll_best - 1e-7 {
        let (nll_re, pt_re) = fast_minimize(&m_phys, &[], Some(&pt_mu))?;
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

/// Evaluate Combine's raw `BestFitSigmaTestStat` ($\hat\mu$, unconstrained MLE of the primary POI).
pub fn evaluate_best_fit_poi(model: &Model) -> Result<f64, String> {
    let poi_idx = model.primary_poi();
    let (_, pt) = unconstrained_best(model, poi_idx, model.initial[poi_idx])?;
    Ok(pt[poi_idx])
}

/// Evaluate the general $K$-dimensional unified Feldman–Cousins profile likelihood ratio
/// $q_{\mathrm{FC}}(\vec{\mu}) = \max(0, 2[\mathrm{NLL}(\vec{\mu}, \hat{\hat{\nu}}(\vec{\mu})) - \mathrm{NLL}_\Omega(\hat{\vec{\mu}}, \hat\nu)])$
/// over arbitrary POIs `poi_vals`, respecting each POI's physical bounds in `model.bounds`.
pub fn evaluate_test_stat_multi_poi(
    model: &Model,
    poi_vals: &[(String, f64)],
) -> Result<f64, String> {
    if poi_vals.is_empty() {
        return Err("evaluate_test_stat_multi_poi: poi_vals must not be empty".into());
    }
    let m_adj = model.clone();
    let mut fixed_indices = Vec::with_capacity(poi_vals.len());
    for (name, val) in poi_vals {
        if !val.is_finite() {
            return Err(format!(
                "evaluate_test_stat_multi_poi: POI '{name}' value {val} is not finite"
            ));
        }
        let idx = m_adj
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("evaluate_test_stat_multi_poi: unknown POI '{name}'"))?;
        // Reject tested points outside the model's physical domain rather than silently widening
        // Ω per tested point (`REV-STAT-07.1`).
        let (lo, hi) = m_adj.bounds[idx];
        if *val < lo || *val > hi {
            return Err(format!(
                "evaluate_test_stat_multi_poi: tested value {} for POI '{name}' lies outside model bounds [{lo}, {hi}]",
                *val
            ));
        }
        fixed_indices.push(idx);
    }

    // Unconstrained best fit over Ω (try both model.initial and the tested poi_vals point).
    let (mut nll_best, best_pt) = fast_minimize(&m_adj, &[], None)?;
    let mut alt_start = m_adj.initial.clone();
    for (&idx, (_, val)) in fixed_indices.iter().zip(poi_vals) {
        alt_start[idx] = *val;
    }
    let (nll_alt, alt_pt) = fast_minimize(&m_adj, &[], Some(&alt_start))?;
    let best_pt = if nll_alt < nll_best {
        nll_best = nll_alt;
        alt_pt
    } else {
        best_pt
    };

    // Conditional best fit with all tested POIs fixed.
    let mut start_cond = best_pt;
    for (&idx, (_, val)) in fixed_indices.iter().zip(poi_vals) {
        start_cond[idx] = *val;
    }
    let (nll_cond, pt_cond) = fast_minimize_best(&m_adj, poi_vals, Some(&start_cond))?;
    if nll_cond < nll_best - 1e-7 {
        let (nll_re, _) = fast_minimize(&m_adj, &[], Some(&pt_cond))?;
        if nll_re < nll_best {
            nll_best = nll_re;
        }
    }
    Ok((2.0 * (nll_cond - nll_best)).max(0.0))
}

fn model_with_poi_lower_bound(model: &Model, poi_idx: usize, min_lo: f64, mu: f64) -> Model {
    let mut m = model.clone();
    let (lo, hi) = m.bounds[poi_idx];
    let new_lo = lo.max(min_lo);
    let new_hi = if hi < mu {
        (mu * 2.0).max(mu + 1.0)
    } else {
        hi
    };
    m.bounds[poi_idx] = (new_lo, new_hi);
    m
}

fn model_with_poi_span(model: &Model, poi_idx: usize, mu: f64) -> Model {
    let (lo, hi) = model.bounds[poi_idx];
    if mu >= lo && mu <= hi {
        return model.clone();
    }
    let mut m = model.clone();
    if mu < lo {
        m.bounds[poi_idx].0 = mu;
    }
    if mu > hi {
        m.bounds[poi_idx].1 = (mu * 2.0).max(mu + 1.0);
    }
    m
}

/// Unconstrained best fit trying multiple starts (`initial`, `r = 0`, and `r = mu`) to avoid local minima.
fn unconstrained_best(model: &Model, poi_idx: usize, mu: f64) -> Result<(f64, Vec<f64>), String> {
    let (mut best_nll, mut best_pt) = fast_minimize(model, &[], None)?;

    let (lo, hi) = model.bounds[poi_idx];
    let s0_r = 0.0_f64.clamp(lo, hi);
    let mut start0 = model.nominal(s0_r);
    start0[poi_idx] = s0_r;
    if let Ok((nll0, pt0)) = fast_minimize(model, &[], Some(&start0)) {
        if nll0 < best_nll {
            best_nll = nll0;
            best_pt = pt0;
        }
    }

    if (mu - s0_r).abs() > 1e-9 && mu.is_finite() {
        let sm_r = mu.clamp(lo, hi);
        let mut start_mu = model.nominal(sm_r);
        start_mu[poi_idx] = sm_r;
        if let Ok((nll_m, pt_m)) = fast_minimize(model, &[], Some(&start_mu)) {
            if nll_m < best_nll {
                best_nll = nll_m;
                best_pt = pt_m;
            }
        }
    }

    Ok((best_nll, best_pt))
}

/// Fast conditional fit trying `start` and (if different) `model.initial`, keeping the deeper minimum.
pub(crate) fn fast_minimize_best(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(f64, Vec<f64>), String> {
    let (mut best_nll, mut best_pt) = fast_minimize(model, fixed, start)?;
    if start.is_some() {
        if let Ok((nll_init, pt_init)) = fast_minimize(model, fixed, None) {
            if nll_init < best_nll {
                best_nll = nll_init;
                best_pt = pt_init;
            }
        }
    }
    Ok((best_nll, best_pt))
}

/// Lightweight L-BFGS-B NLL minimizer (no Hessian/eigendecomposition overhead), with automatic
/// Newton fallback via [`fit::fit`] if L-BFGS-B leaves a non-negligible projected gradient.
pub(crate) fn fast_minimize(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(f64, Vec<f64>), String> {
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

    let mut full = start
        .map(|s| s.to_vec())
        .unwrap_or_else(|| model.initial.clone());
    for &(idx, val) in &held {
        full[idx] = val;
    }

    let free: Vec<usize> = (0..model.names.len())
        .filter(|i| !held.iter().any(|&(idx, _)| idx == *i))
        .collect();
    if free.is_empty() {
        return Ok((model.nll(&full), full));
    }

    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();
    let mut x0: Vec<f64> = free
        .iter()
        .zip(&bounds)
        .map(|(&i, &(lo, hi))| full[i].clamp(lo, hi))
        .collect();

    let expand = |x: &[f64]| {
        let mut p = full.clone();
        for (k, &i) in free.iter().enumerate() {
            p[i] = x[k];
        }
        p
    };

    // Guard against non-finite initial NLL (e.g. zero background with n_obs > 0 starting at r = 0).
    if !model.nll(&expand(&x0)).is_finite() {
        let poi_idx = model.primary_poi();
        if let Some(pos) = free.iter().position(|&i| i == poi_idx) {
            let (lo, hi) = bounds[pos];
            for candidate in [1.0_f64, 0.5, 2.0, 10.0, 0.1] {
                let r_try = candidate.clamp(lo, hi);
                x0[pos] = r_try;
                if model.nll(&expand(&x0)).is_finite() {
                    break;
                }
            }
        }
    }

    let mut fg = |x: &[f64]| {
        let (v, gr) = model.nll_and_grad(&expand(x));
        let g_free: Vec<f64> = free.iter().map(|&i| gr[i]).collect();
        if !v.is_finite() || g_free.iter().any(|c| !c.is_finite()) {
            (f64::INFINITY, vec![0.0; free.len()])
        } else {
            (v, g_free)
        }
    };
    let outcome = lbfgs::minimize(&mut fg, &x0, &bounds, &lbfgs::Options::default());
    let pt = expand(&outcome.x);

    // Check projected gradient norm; fall back to full Newton fit only if L-BFGS-B stalled.
    let pg_norm = outcome
        .x
        .iter()
        .zip(&outcome.gradient)
        .zip(&bounds)
        .map(|((&x, &g), &(lo, hi))| ((x - g).clamp(lo, hi) - x).abs())
        .fold(0.0f64, f64::max);

    if !outcome.f.is_finite() || pg_norm > 1e-4 {
        if let Ok(res) = fit::fit(model, fixed, Some(&pt), &crate::quiet) {
            if res.nll.is_finite() && (!outcome.f.is_finite() || res.nll <= outcome.f) {
                return Ok((res.nll, res.point));
            }
        }
    }
    Ok((outcome.f, pt))
}
