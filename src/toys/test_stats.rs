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

use nalgebra::DMatrix;

use crate::fit::problem::{FreeNll, Held};
use crate::fit::{self, Metric};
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
    test_statistic(model, kind, mu, WarmStart::default())
}

/// Evaluate Combine's raw `BestFitSigmaTestStat` ($\hat\mu$, unconstrained MLE of the primary POI).
pub fn evaluate_best_fit_poi(model: &Model) -> Result<f64, String> {
    let fits = Fits::new(model, WarmStart::default());
    let best = fits.best_fit(model.initial[fits.poi])?;
    Ok(best.point[fits.poi])
}

/// Evaluate the general $K$-dimensional unified Feldman–Cousins profile likelihood ratio
/// $q_{\mathrm{FC}}(\vec{\mu}) = \max(0, 2[\mathrm{NLL}(\vec{\mu}, \hat{\hat{\nu}}(\vec{\mu})) - \mathrm{NLL}_\Omega(\hat{\vec{\mu}}, \hat\nu)])$
/// over arbitrary POIs `poi_vals`, respecting each POI's physical bounds in `model.bounds`.
pub fn evaluate_test_stat_multi_poi(
    model: &Model,
    poi_vals: &[(String, f64)],
) -> Result<f64, String> {
    multi_poi_ratio(model, poi_vals, WarmStart::default())
}

/// What is known about the fits to a toy before they start, from the point the toy was generated at (`PERF-02`,
/// `PERF-05`, `TOY-14`).
#[derive(Clone, Copy, Default)]
pub(crate) struct WarmStart<'a> {
    /// All parameters at that point: the first start of the best fit.
    pub point: Option<&'a [f64]>,
    /// The curvature of the likelihood there.
    pub metric: Option<&'a Metric>,
}

/// [`evaluate_test_stat`] with a warm start.
pub(super) fn test_statistic(
    model: &Model,
    kind: TestStatKind,
    mu: f64,
    warm: WarmStart,
) -> Result<f64, String> {
    if !mu.is_finite() {
        return Err(format!("evaluate_test_stat: mu must be finite, got {mu}"));
    }
    let mut fits = Fits::new(model, warm);
    let poi = fits.poi;
    let (lo, hi) = model.bounds[poi];
    let hi_for_mu = if hi < mu {
        (mu * 2.0).max(mu + 1.0)
    } else {
        hi
    };
    match kind {
        TestStatKind::Lep => {
            // The nuisances (the MC-statistical ones too) stay at their nominal values.
            let mut at_zero = model.nominal(0.0);
            at_zero[poi] = 0.0;
            let mut at_mu = at_zero.clone();
            at_mu[poi] = mu;
            likelihood_ratio(kind, model.nll_prefit(&at_zero), model.nll_prefit(&at_mu))
        }
        TestStatKind::Tev => {
            let mut start = match fits.start {
                Some(point) => point.to_vec(),
                None => model.nominal(0.0),
            };
            start[poi] = 0.0;
            let at_zero = fits.conditional(&fits.poi_at(0.0), &start, None)?;
            let mut start = at_zero.point;
            start[poi] = mu;
            let at_mu = fits.conditional(&fits.poi_at(mu), &start, None)?;
            likelihood_ratio(kind, at_zero.nll, at_mu.nll)
        }
        TestStatKind::Lhc => {
            fits.poi_bounds = (lo.max(0.0), hi_for_mu);
            fits.one_sided_ratio(mu, |best| best > mu + 1e-12)
        }
        TestStatKind::LhcFc => {
            // `ProfiledLikelihoodTestStatOpt::signFlipDef = 2` (`TOY-07`)
            let (q, best) = physical_ratio(model, mu, "LHCFC", warm)?;
            Ok(if best > mu + 1e-12 { -q } else { q })
        }
        TestStatKind::Profile => {
            fits.poi_bounds = (if mu < lo { mu } else { lo }, hi_for_mu);
            fits.one_sided_ratio(mu, |_| false)
        }
        TestStatKind::Mlz => fits.one_sided_ratio(0.0, |best| best <= 0.0),
    }
}

/// The Feldman–Cousins profile likelihood ratio of `poi_vals`, with a warm start.
pub(super) fn feldman_cousins_ratio(
    model: &Model,
    poi_vals: &[(String, f64)],
    warm: WarmStart,
) -> Result<f64, String> {
    match poi_vals {
        [(name, mu)] if *name == model.names[model.primary_poi()] => {
            physical_ratio(model, *mu, "FC", warm).map(|(q, _)| q)
        }
        _ => multi_poi_ratio(model, poi_vals, warm),
    }
}

/// The point of the conditional fit with `fixed` held, from `start`.
pub(super) fn conditional_point(
    model: &Model,
    fixed: &[(String, f64)],
    start: &[f64],
) -> Result<Vec<f64>, String> {
    let fits = Fits::new(model, WarmStart::default());
    Ok(fits.conditional(fixed, start, None)?.point)
}

/// $-2\ln(\mathcal{L}(0)/\mathcal{L}(\mu))$ from the NLL at both.
fn likelihood_ratio(kind: TestStatKind, nll0: f64, nll_mu: f64) -> Result<f64, String> {
    if !nll0.is_finite() || !nll_mu.is_finite() {
        return Err(format!(
            "evaluate_test_stat({}): non-finite NLL (nll0={nll0}, nll_mu={nll_mu})",
            kind.as_str()
        ));
    }
    Ok(2.0 * (nll0 - nll_mu))
}

/// The unified Feldman–Cousins profile likelihood ratio
/// $q_{\mathrm{FC}}(\mu) = \max(0, 2[\mathrm{NLL}(\mu, \hat{\hat{\nu}}_\mu) - \mathrm{NLL}_\Omega(\hat\mu, \hat\nu)])$
/// over the model's physical domain $\Omega = [\min(0, \mathrm{lo}), \mathrm{hi}]$, and $\hat\mu$. A $\mu \notin \Omega$
/// is an error rather than a reason to widen $\Omega$ (`REV-STAT-07.1`); `ctx` names the statistic in it.
fn physical_ratio(
    model: &Model,
    mu: f64,
    ctx: &str,
    warm: WarmStart,
) -> Result<(f64, f64), String> {
    if !mu.is_finite() {
        return Err(format!(
            "evaluate_test_stat({ctx}): mu must be finite, got {mu}"
        ));
    }
    let mut fits = Fits::new(model, warm);
    let poi = fits.poi;
    let (lo, hi) = model.bounds[poi];
    let lo = if lo < 0.0 { lo } else { 0.0 };
    if mu < lo || mu > hi {
        return Err(format!(
            "evaluate_test_stat({ctx}): tested value {mu} for POI '{}' lies outside model bounds [{lo}, {hi}]",
            model.names[poi]
        ));
    }
    fits.poi_bounds = (lo, hi);
    let best = fits.best_fit(mu)?;
    let (q, best) = fits.profile_ratio(&fits.poi_at(mu), best)?;
    Ok((q, best.point[poi]))
}

/// [`evaluate_test_stat_multi_poi`] with a warm start.
fn multi_poi_ratio(
    model: &Model,
    poi_vals: &[(String, f64)],
    warm: WarmStart,
) -> Result<f64, String> {
    if poi_vals.is_empty() {
        return Err("evaluate_test_stat_multi_poi: poi_vals must not be empty".into());
    }
    let mut at_tested = model.initial.clone();
    for (name, val) in poi_vals {
        if !val.is_finite() {
            return Err(format!(
                "evaluate_test_stat_multi_poi: POI '{name}' value {val} is not finite"
            ));
        }
        let idx = model
            .index(name)
            .ok_or_else(|| format!("evaluate_test_stat_multi_poi: unknown POI '{name}'"))?;
        let (lo, hi) = model.bounds[idx];
        if *val < lo || *val > hi {
            return Err(format!(
                "evaluate_test_stat_multi_poi: tested value {val} for POI '{name}' lies outside model bounds [{lo}, {hi}]"
            ));
        }
        at_tested[idx] = *val;
    }
    let fits = Fits::new(model, warm);
    let best = fits.best_of(
        || vec![at_tested],
        "evaluate_test_stat_multi_poi: all unconstrained starts returned non-finite NLL",
    )?;
    Ok(fits.profile_ratio(poi_vals, best)?.0)
}

/// Where a minimisation ended.
struct Fitted {
    nll: f64,
    /// All parameters of the model.
    point: Vec<f64>,
    converged: bool,
}

impl Fitted {
    /// Whether this is the better minimum of the two: the lower one, unless only the other converged and is as low
    /// within the precision of an NLL.
    fn is_better_than(&self, other: &Fitted) -> bool {
        if !self.nll.is_finite() || !other.nll.is_finite() {
            return self.nll.is_finite();
        }
        match (self.converged, other.converged) {
            (true, false) => self.nll <= other.nll + 1e-6,
            (false, true) => self.nll < other.nll - 1e-6,
            _ => self.nll < other.nll,
        }
    }
}

/// The fits to one dataset. They need no uncertainties, and their number is that of the toys times that of the
/// points: each is one L-BFGS-B minimisation from a good start, and others follow only if it fails.
struct Fits<'a> {
    model: &'a Model,
    /// The primary POI.
    poi: usize,
    /// Its range, which some test statistics set apart from that of the model.
    poi_bounds: (f64, f64),
    /// The first start of the best fit, instead of the initial values.
    start: Option<&'a [f64]>,
    metric: Option<&'a Metric>,
}

impl<'a> Fits<'a> {
    fn new(model: &'a Model, warm: WarmStart<'a>) -> Self {
        let poi = model.primary_poi();
        Fits {
            model,
            poi,
            poi_bounds: model.bounds[poi],
            start: warm.point.filter(|p| p.len() == model.names.len()),
            metric: warm.metric,
        }
    }

    /// The primary POI and its value, for the fits that hold it.
    fn poi_at(&self, value: f64) -> [(String, f64); 1] {
        [(self.model.names[self.poi].clone(), value)]
    }

    /// The best fit with all parameters free, for the test of `mu`.
    fn best_fit(&self, mu: f64) -> Result<Fitted, String> {
        let nominal_at = |r: f64| {
            let mut start = self.model.nominal(r);
            start[self.poi] = r;
            start
        };
        let more_starts = || {
            let (lo, hi) = self.poi_bounds;
            let zero = 0.0_f64.clamp(lo, hi);
            let mut starts = vec![nominal_at(zero)];
            if (mu - zero).abs() > 1e-9 && mu.is_finite() {
                starts.push(nominal_at(mu.clamp(lo, hi)));
            }
            starts
        };
        self.best_of(
            more_starts,
            "unconstrained_best: all minimisation starts returned non-finite NLL",
        )
    }

    /// The best fit with all parameters free: from the warm start, and if that does not converge the best of the fits
    /// from there, from the initial values and from `more_starts`. `none_finite` is the error if no fit gives a
    /// likelihood.
    fn best_of(
        &self,
        more_starts: impl FnOnce() -> Vec<Vec<f64>>,
        none_finite: &str,
    ) -> Result<Fitted, String> {
        let first = self.minimize(&[], self.start);
        if matches!(&first, Ok(fitted) if fitted.converged && fitted.nll.is_finite()) {
            return first;
        }
        let mut tried = vec![first];
        if self.start.is_some() {
            tried.push(self.minimize(&[], None));
        }
        for start in more_starts() {
            tried.push(self.minimize(&[], Some(&start)));
        }
        let mut best: Option<Fitted> = None;
        let mut first_error = None;
        for outcome in tried {
            match outcome {
                Ok(fitted) => {
                    let is_best = match &best {
                        Some(best) => fitted.is_better_than(best),
                        None => fitted.nll.is_finite(),
                    };
                    if is_best {
                        best = Some(fitted);
                    }
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        best.ok_or_else(|| first_error.unwrap_or_else(|| none_finite.into()))
    }

    /// The fit with `fixed` held, from `start`; also from the initial values if that fails, does not converge or ends
    /// below the NLL `best` of the best fit.
    fn conditional(
        &self,
        fixed: &[(String, f64)],
        start: &[f64],
        best: Option<f64>,
    ) -> Result<Fitted, String> {
        let first = self.minimize(fixed, Some(start));
        let is_good = |fitted: &Fitted| {
            let is_below_best = best.is_some_and(|best| fitted.nll - best < -1e-5);
            fitted.nll.is_finite() && fitted.converged && !is_below_best
        };
        if matches!(&first, Ok(fitted) if is_good(fitted)) {
            return first;
        }
        match (first, self.minimize(fixed, None)) {
            (Ok(first), Ok(second)) if second.is_better_than(&first) => Ok(second),
            (Err(_), Ok(second)) => Ok(second),
            (first, _) => first,
        }
    }

    /// `2 [NLL(fixed) - NLL(best)]`, at least 0, and the best fit.
    fn profile_ratio(
        &self,
        fixed: &[(String, f64)],
        mut best: Fitted,
    ) -> Result<(f64, Fitted), String> {
        let conditional = self.conditional(fixed, &best.point, Some(best.nll))?;
        // If holding parameters gives a lower NLL, the best fit missed its minimum: once more from there, so that a
        // toy never gets Combine's spurious zero of a discovery.
        if conditional.nll < best.nll - 1e-7 {
            let again = self.minimize(&[], Some(&conditional.point))?;
            if again.nll < best.nll {
                best = again;
            }
        }
        Ok(((2.0 * (conditional.nll - best.nll)).max(0.0), best))
    }

    /// The profile likelihood ratio of `mu`, and 0 where `is_compatible` says that the best-fit POI does not speak
    /// against it.
    fn one_sided_ratio(&self, mu: f64, is_compatible: impl Fn(f64) -> bool) -> Result<f64, String> {
        let best = self.best_fit(mu)?;
        if is_compatible(best.point[self.poi]) {
            return Ok(0.0);
        }
        let (q, best) = self.profile_ratio(&self.poi_at(mu), best)?;
        Ok(if is_compatible(best.point[self.poi]) {
            0.0
        } else {
            q
        })
    }

    /// Minimize the NLL with `fixed` held, from `start` or the initial values: L-BFGS-B, with the metric's Hessian if
    /// there is one, and the full fit if that leaves a gradient.
    fn minimize(&self, fixed: &[(String, f64)], start: Option<&[f64]>) -> Result<Fitted, String> {
        let problem = Held::new(self.model, fixed)?;
        let model = problem.model.as_ref();
        let mut full = start.unwrap_or(&model.initial).to_vec();
        for &(k, value) in &problem.held {
            full[k] = value;
        }
        if problem.free.is_empty() {
            let nll = model.nll(&full);
            return Ok(Fitted {
                nll,
                point: full,
                converged: nll.is_finite(),
            });
        }
        let mut nll = FreeNll::new(model, &full, &problem.free);
        let poi = problem.free.iter().position(|&k| k == self.poi);
        if let Some(i) = poi {
            nll.bounds[i] = self.poi_bounds;
        }

        let mut x = nll.clamped(nll.free_part(&full));
        let mut at_x = nll.value(&x);
        // where the profile moves to when the held parameters move from `start` to their values
        let predicted = start.zip(self.metric).and_then(|(start, metric)| {
            metric.predict_warm_start(start, &problem.held, &problem.free, &nll.bounds)
        });
        if let Some(predicted) = predicted {
            let predicted = nll.free_part(&predicted);
            let at_predicted = nll.value(&predicted);
            if at_predicted.is_finite() && (!at_x.is_finite() || at_predicted < at_x) {
                x = predicted;
                at_x = at_predicted;
            }
        }
        if let (Some(i), false) = (poi, at_x.is_finite()) {
            // a bin without background that observes events needs a signal
            let (lo, hi) = nll.bounds[i];
            for r in [1.0_f64, 0.5, 2.0, 10.0, 0.1] {
                x[i] = r.clamp(lo, hi);
                if nll.value(&x).is_finite() {
                    break;
                }
            }
        }

        let hessian = self.metric.and_then(|m| m.sub_hessian(&problem.free));
        let end = descend(&mut nll, &x, hessian);
        let largest_slope = (end.x.iter().zip(&end.gradient).zip(&nll.bounds))
            .map(|((&x, &g), &(lo, hi))| ((x - g).clamp(lo, hi) - x).abs())
            .fold(0.0, f64::max);
        let converged = end.f.is_finite() && largest_slope <= 1e-4;
        let point = nll.expand(&end.x).to_vec();
        if !converged {
            let mut model = problem.model.clone();
            if model.bounds[self.poi] != self.poi_bounds {
                model.to_mut().bounds[self.poi] = self.poi_bounds;
            }
            if let Ok(full) = fit::fit(&model, fixed, Some(&point), &crate::quiet) {
                if full.nll.is_finite() && (!end.f.is_finite() || full.nll <= end.f) {
                    return Ok(Fitted {
                        nll: full.nll,
                        point: full.point,
                        converged: full.converged,
                    });
                }
            }
        }
        Ok(Fitted {
            nll: end.f,
            point,
            converged,
        })
    }
}

/// L-BFGS-B from `x0`: preconditioned with `hessian`, and without it if that does not converge.
fn descend(nll: &mut FreeNll, x0: &[f64], hessian: Option<DMatrix<f64>>) -> lbfgs::Outcome {
    let bounds = nll.bounds.clone();
    let mut objective = |x: &[f64]| nll.value_and_gradient(x);
    let options = lbfgs::Options::default();
    let Some(hessian) = hessian else {
        return lbfgs::minimize(&mut objective, x0, &bounds, &options);
    };
    let few = lbfgs::Options {
        max_evaluations: 200,
        ..lbfgs::Options::default()
    };
    let first = lbfgs::minimize_preconditioned(&mut objective, x0, &bounds, &few, &hessian);
    if first.f.is_finite() && first.message.starts_with("CONVERGENCE") {
        return first;
    }
    let second = lbfgs::minimize(&mut objective, &first.x, &bounds, &options);
    if second.f.is_finite() && (!first.f.is_finite() || second.f <= first.f) {
        second
    } else {
        first
    }
}
