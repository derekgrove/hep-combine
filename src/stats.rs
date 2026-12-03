//! Upper limits and significances, as Combine's AsymptoticLimits and Significance compute them (v10.3.1).
//!
//! Asymptotic CLs limits (`AsymptoticLimits.cc`; Cowan, Cranmer, Gross, Vitells, arXiv:1007.1727):
//! - the signal strength r is kept >= 0 (q-tilde), and the Asimov dataset is the background-only expectation after
//!   a background-only fit to the data, with every global observable moved to its fitted value ("a-posteriori";
//!   `prefit_asimov` gives Combine's `--run blind` / `--noFitAsimov` instead);
//! - q_mu = 2 (NLL_data(r = mu, others profiled) - NLL_data(best)), and q_A the same on the Asimov dataset;
//! - CLs+b = 1 - Phi(sqrt q_mu), CLb = Phi(sqrt q_A - sqrt q_mu), or for q_mu > q_A
//!   CLs+b = 1 - Phi((q_mu + q_A) / (2 sqrt q_A)), CLb = 1 - Phi((q_mu - q_A) / (2 sqrt q_A));
//! - the observed limit is the r where CLs = CLs+b / CLb = 1 - CL;
//! - expected limit at quantile p (2.5, 16, 50, 84, 97.5 %): the r where the Asimov profile likelihood reaches
//!   q_A(r) = (N + Phi^-1(1 - (1 - CL) p))^2, N = Phi^-1(p) (Combine's "new expected" crossing).
//!
//! Combine stops each search at 0.5 % relative accuracy on r; here every crossing is solved to 1e-7.
//!
//! Significance (`Significance.cc`, the default profile-likelihood method): Z = sqrt(2 (NLL(r = 0) - NLL(best))),
//! with r >= 0 (Z = 0 for a deficit). Expected: the same on the Asimov dataset with r = 1 and every nuisance at its
//! nominal value (Combine's `-t -1 --expectSignal 1`).

use serde_json::{json, Map, Value};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::pyfmt::g;
use crate::roots::brentq;

/// The expected-limit quantiles, in the order Combine (and the JSON) lists them.
pub const QUANTILES: [(&str, f64); 5] = [
    ("exp-2", 0.025),
    ("exp-1", 0.16),
    ("exp0", 0.5),
    ("exp+1", 0.84),
    ("exp+2", 0.975),
];

fn standard_normal() -> Normal {
    Normal::new(0.0, 1.0).expect("a valid normal distribution")
}

/// Phi(x), the standard normal CDF.
pub fn norm_cdf(x: f64) -> f64 {
    standard_normal().cdf(x)
}

/// 1 - Phi(x), accurate in the upper tail.
pub fn norm_sf(x: f64) -> f64 {
    standard_normal().sf(x)
}

/// Phi^-1(p).
pub fn norm_ppf(p: f64) -> f64 {
    standard_normal().inverse_cdf(p)
}

/// Phi^-1(1 - p), accurate for small p.
pub fn norm_isf(p: f64) -> f64 {
    -norm_ppf(p)
}

/// The profile NLL of one dataset as a function of r. Each point is fitted twice, from the nearest earlier solution
/// and from the global best fit, and the lower NLL is kept: the profile is the deepest minimum at that r, whatever
/// the order in which points were visited.
#[derive(Debug, Clone)]
pub struct Profile<'a> {
    /// The model holding the dataset.
    pub model: &'a Model,
    /// The best fit, r free (>= 0), the better of two starts.
    pub best: FitResult,
    /// Its r.
    pub best_r: f64,
    /// Its NLL.
    pub min_nll: f64,
    /// Every solution so far: r, and the full parameter vector there (in the order they were found).
    solutions: Vec<(f64, Vec<f64>)>,
}

impl<'a> Profile<'a> {
    /// The best fit of `model`, from the initial point and from r = 0 (the likelihood can have several minima).
    pub fn new(model: &'a Model) -> Self {
        let best = fit(model, &[], None, &crate::quiet).expect("a fit without fixed parameters");
        let start = model.with_value(&model.initial, &model.poi, 0.0);
        let alt =
            fit(model, &[], Some(&start), &crate::quiet).expect("a fit without fixed parameters");
        let best = if alt.nll < best.nll { alt } else { best };
        let best_r = best.point[model.index(&model.poi)];
        Profile {
            model,
            best_r,
            min_nll: best.nll,
            solutions: vec![(best_r, best.point.clone())],
            best,
        }
    }

    /// The NLL with r fixed at `r` and everything else profiled.
    pub fn nll(&mut self, r: f64) -> f64 {
        // the nearest solution so far (the first one found, on a tie)
        let mut near = 0;
        for (i, (x, _)) in self.solutions.iter().enumerate() {
            if (x - r).abs() < (self.solutions[near].0 - r).abs() {
                near = i;
            }
        }
        let fixed = [(self.model.poi.clone(), r)];
        let mut res = fit(
            self.model,
            &fixed,
            Some(&self.solutions[near].1),
            &crate::quiet,
        )
        .expect("the POI is a parameter");
        if self.solutions[near].0 != self.best_r {
            // also from the global best fit: the profile is the deepest minimum at r, whatever the visiting order
            let alt = fit(self.model, &fixed, Some(&self.best.point), &crate::quiet)
                .expect("the POI is a parameter");
            if alt.nll < res.nll {
                res = alt;
            }
        }
        match self.solutions.iter_mut().find(|(x, _)| *x == r) {
            Some(entry) => entry.1 = res.point,
            None => self.solutions.push((r, res.point)),
        }
        res.nll
    }

    /// q(r) = 2 (NLL(r) - NLL(best)), at least 0 (NaN if the fit failed, as Python's `max` keeps it).
    pub fn q(&mut self, r: f64) -> f64 {
        let q = 2.0 * (self.nll(r) - self.min_nll);
        if q.is_nan() {
            q
        } else {
            q.max(0.0)
        }
    }
}

/// Combine's Asimov dataset for limits: r = 0, the nuisances at a background-only fit to the data (or at their
/// nominal values with `prefit`), global observables moved to match. Returns a model holding that dataset.
pub fn asimov_background(model: &Model, prefit: bool, log: &dyn Fn(&str)) -> Model {
    if prefit {
        return model.with_data(
            Some(model.bin_yields(&model.nominal(0.0), true)),
            None,
            None,
        );
    }
    let (asimov, b) = asimov_fitted(model, 0.0).expect("the POI is a parameter");
    log(&format!(
        "  Asimov dataset: background-only fit to the data (NLL {:.4}, {})",
        b.nll, b.message
    ));
    asimov
}

/// The Asimov dataset of a fit to the data with r held at `r` (Combine's `asimovDatasetWithFit`, which makes the
/// dataset of `-t -1 --toysFrequentist --expectSignal r` and the one the expected limits are computed on): the
/// counts expected at the fitted nuisances, with the global observables moved to them. Returns the model holding
/// it, and the fit.
pub fn asimov_fitted(model: &Model, r: f64) -> Result<(Model, FitResult), String> {
    let fixed = [(model.poi.clone(), r)];
    let b = fit(model, &fixed, None, &crate::quiet)?;
    let (counts, x) = model.expected(&b.point);
    let mut gobs = model.gobs.clone();
    // In = theta-hat, as asimovDatasetWithFit, within the observable's range where it has one
    for k in model.constraints.iter().map(|c| c.index).chain(model.poisson.iter().copied()) {
        if !model.is_constraint_ignored(k) {
            gobs[k] = b.point[k].clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
        }
    }
    Ok((model.with_data(Some(counts), Some(gobs), Some(x)), b))
}

/// CLs, CLs+b and CLb at r (Combine's getCLs with q-tilde), from the data's and the Asimov dataset's profiles.
pub fn cls(data: &mut Profile, asimov: &mut Profile, r: f64) -> (f64, f64, f64) {
    let (qmu, qa) = (data.q(r), asimov.q(r));
    let mut pmu = norm_sf(qmu.sqrt());
    let mut one_minus_pb = norm_cdf(qa.sqrt() - qmu.sqrt());
    if qmu > qa && qa > 0.0 {
        let mos = qa.sqrt();
        pmu = norm_sf((qmu + qa) / (2.0 * mos));
        one_minus_pb = norm_sf((qmu - qa) / (2.0 * mos));
    }
    let cls = if one_minus_pb > 0.0 {
        pmu / one_minus_pb
    } else {
        0.0
    };
    (cls, pmu, one_minus_pb)
}

/// An r above the crossing of f (f > 0 below it, < 0 above), doubling from `start`.
fn bracket(f: &mut dyn FnMut(f64) -> f64, start: f64) -> Result<f64, String> {
    let mut hi = start;
    for _ in 0..60 {
        if f(hi) < 0.0 {
            return Ok(hi);
        }
        hi *= 2.0;
    }
    Err(format!("no upper limit below r = {}", g(hi, 6)))
}

/// Observed and expected upper limits on r.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// The expected limits, in the order of [`QUANTILES`] (exp-2, exp-1, exp0, exp+1, exp+2).
    pub expected: [f64; 5],
    /// The observed limit (`None` when blind).
    pub observed: Option<f64>,
}

impl Limits {
    /// The limit called `key` ("exp-2" .. "exp+2", "obs"), as in the JSON.
    pub fn get(&self, key: &str) -> Option<f64> {
        if key == "obs" {
            return self.observed;
        }
        QUANTILES
            .iter()
            .position(|(k, _)| *k == key)
            .map(|i| self.expected[i])
    }

    /// `{"exp-2": .., "exp-1": .., "exp0": .., "exp+1": .., "exp+2": .., "obs": ..}` (no "obs" when blind).
    pub fn to_json(&self) -> Value {
        let mut out = Map::new();
        for (i, (key, _)) in QUANTILES.iter().enumerate() {
            out.insert(key.to_string(), json!(self.expected[i]));
        }
        if let Some(obs) = self.observed {
            out.insert("obs".into(), json!(obs));
        }
        Value::Object(out)
    }
}

/// Observed and expected CLs upper limits on r at confidence level `cl`. `prefit_asimov`: the expected limits from
/// the pre-fit Asimov dataset (Combine's `--run blind`); `observed`: also the observed limit.
pub fn limits(
    model: &Model,
    cl: f64,
    prefit_asimov: bool,
    observed: bool,
    log: &dyn Fn(&str),
) -> Result<Limits, String> {
    // (no other level has a quantile)
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("a confidence level of {}: a limit has one above 0 and below 1", g(cl, 6)));
    }
    let alpha = 1.0 - cl;
    if alpha >= 1.0 {
        return Err(format!("a confidence level of {}: too near 0 for a limit (one minus the level is 1)", g(cl, 6)));
    }
    let asimov = asimov_background(model, prefit_asimov, log);
    let mut pa = Profile::new(&asimov);
    log(&format!(
        "  Asimov best fit r = {} (should be ~0)",
        g(pa.best_r, 4)
    ));
    let mut expected = [f64::NAN; 5];
    let best_r = pa.best_r;
    for (i, &(_, p)) in QUANTILES.iter().enumerate() {
        let target = (norm_ppf(p) + norm_isf(alpha * p)).powi(2);
        let mut f = |r: f64| target - pa.q(r);
        let start = if i > 2 { expected[2] } else { 1.0 }; // from the median once it is known
        let hi = bracket(&mut f, start.max(1e-3))?;
        expected[i] = match brentq(&mut f, 0.0, hi, 1e-9, 1e-7, 100) {
            Ok(limit) => limit,
            // The Asimov dataset's own best fit is above 0 and q at 0 is already past the target: its observables
            // could not follow the nuisances (Combine keeps them in a range). q falls from 0 to the best fit and
            // rises after it, and the limit is the crossing above, where Combine's search ends too.
            Err(_) if best_r > 0.0 => {
                let hi = if hi > best_r { hi } else { bracket(&mut f, 2.0 * best_r)? };
                brentq(&mut f, best_r, hi, 1e-9, 1e-7, 100)?
            }
            Err(e) => return Err(e),
        };
    }
    let text: Vec<String> = QUANTILES
        .iter()
        .zip(&expected)
        .map(|((k, _), v)| format!("{k} {}", g(*v, 5)))
        .collect();
    log(&format!("  expected: {}", text.join(", ")));
    let mut out = Limits {
        expected,
        observed: None,
    };
    if observed {
        let mut pd = Profile::new(model);
        log(&format!("  data best fit r = {}", g(pd.best_r, 4)));
        let exp0 = expected[2];
        let best = pd.best_r;
        let lo = best.max(0.0) + 1e-4 * exp0;
        let mut tails = |r: f64| cls(&mut pd, &mut pa, r);
        let mut f = |r: f64| tails(r).0 - alpha;
        let hi = bracket(&mut f, exp0.max(2.0 * lo).max(1e-3))?;
        let obs = match brentq(&mut f, lo, hi, 1e-9, 1e-7, 100) {
            Ok(obs) => obs,
            Err(e) => {
                let (just_above, _, one_minus_pb) = tails(lo);
                // Data some 38 standard deviations or more below the expectation at r = 0: both of the tail
                // probabilities that CLs is the ratio of are 0 in a double just above the best fit
                if one_minus_pb == 0.0 {
                    return Err(format!(
                        "no observed limit: the data are so far below the expectation that the tail probabilities CLs is the ratio of are both 0 to machine precision just above the best fit, {}",
                        g(best, 6)
                    ));
                }
                // CLs is a half or more at the best fit and falls from there: a level of a half or less can
                // exclude every r above it, and there is no crossing to find
                if just_above <= alpha {
                    // (one minus a level near 0 prints as 1, which any CLs is below)
                    let below = if g(alpha, 6) == "1" { format!("1 - {}", g(cl, 6)) } else { g(alpha, 6) };
                    return Err(format!(
                        "no observed limit at a confidence level of {}: every r above the best fit, {}, has a CLs below {below}",
                        g(cl, 6),
                        g(best, 6)
                    ));
                }
                return Err(e);
            }
        };
        log(&format!("  observed: {}", g(obs, 5)));
        out.observed = Some(obs);
    }
    Ok(out)
}

/// A significance: Z, q0, and the best-fit r.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Significance {
    /// Z = sqrt(q0), 0 for a deficit.
    pub significance: f64,
    /// q0 = 2 (NLL(r = 0) - NLL(best)).
    pub q0: f64,
    /// The best-fit r (>= 0).
    pub best_r: f64,
}

impl Significance {
    /// `{"significance": .., "q0": .., "best_r": ..}`.
    pub fn to_json(&self) -> Value {
        json!({"significance": self.significance, "q0": self.q0, "best_r": self.best_r})
    }
}

/// The pre-fit Asimov dataset with r = `r` and nominal nuisances (Combine's `-t -1 --expectSignal r`), as a model.
pub fn asimov_signal(model: &Model, r: f64) -> Model {
    model.with_data(Some(model.bin_yields(&model.nominal(r), true)), None, None)
}

/// Profile-likelihood significance of r > 0 (Z >= 0). `expected`: on the Asimov dataset with r = `expect_signal`
/// and nominal nuisances (Combine's `-t -1 --expectSignal`).
pub fn significance(
    model: &Model,
    expected: bool,
    expect_signal: f64,
    log: &dyn Fn(&str),
) -> Significance {
    let asimov;
    let m = if expected {
        asimov = asimov_signal(model, expect_signal);
        &asimov
    } else {
        model
    };
    let mut prof = Profile::new(m);
    let null = prof.nll(0.0);
    let q0 = 2.0 * (null - prof.min_nll);
    let z = if q0 > 0.0 && prof.best_r > 0.0 {
        q0.sqrt()
    } else {
        0.0
    };
    log(&format!(
        "  significance: best fit r = {}, q0 = {}, Z = {}",
        g(prof.best_r, 4),
        g(q0, 5),
        g(z, 5)
    ));
    Significance {
        significance: z,
        q0,
        best_r: prof.best_r,
    }
}
