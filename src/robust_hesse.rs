//! Combine's `--robustHesse`: the Hessian from finite differences of the NLL itself, with a step of its own for every
//! parameter, chosen so that moving it alone raises the NLL by about 0.1 (RobustHesse.cc). Such a step is about 0.45
//! conditional standard deviations, so on a likelihood that is not quadratic this is an average curvature over that
//! range, and the errors differ from the exact local ones (`fit`'s). Combine makes 2n² evaluations one after another;
//! here they run in parallel.
//!
//! The parameters are Combine's: those the fit floats and, with `autoMCStats`, each bin's Barlow-Beeston-lite
//! parameter. Combine profiles those in closed form while it minimises and switches that off once the fit is done
//! (`CascadeMinimizer`), so its RobustHesse finds them among the floating parameters (">> Found N floating
//! parameters" counts them) and steps each one with the others held. Stepping only the fitted parameters over a
//! likelihood profiled in the per-bin ones is the same thing on a parabola and nowhere else: the profiled likelihood
//! rises more slowly, a rise of 0.1 is reached further out, and the finite differences average the curvature over
//! another range. On a 148-bin control-region card with two almost degenerate scale factors (correlation -0.976)
//! that was 4% in their errors (0.806 and 0.924 against Combine's 0.772 and 0.887).
//!
//! How close to Combine this can be. Started at Combine's fitted point with Combine's first steps (both read from
//! `combine -v 2`), [`apply`] ends every one of that card's 200 stencils where Combine does and gives its Hessian to
//! 2.5e-8 and its errors to 1.3e-6. Started from this crate's own fit it differs by up to 1.4% (0.4% rms), which is
//! what the algorithm leaves open. A stencil may end anywhere between a rise of 0.095 and 0.105, and the first step
//! decides where: Combine's first steps are Minuit's errors (up to 23% from its robust ones on that card), not the
//! exact ones used here, and scaling these by 0.9 to 1.1 moves single errors by up to 2.2%. Combine's fit also stops
//! 5e-5 in NLL above the minimum, which moves the degenerate pair's errors by 0.9%. The Hessian's condition number
//! is 2e4 there, so a change of 1e-5 in its elements is up to 0.7% in an error; Combine's own two fits of the card,
//! with Minuit's strategy 0 and 1, are 3.5% apart. The CHANGELOG has the other cards.

use std::path::Path;

use nalgebra::DMatrix;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const TARGET: f64 = 0.1;
const LOW: f64 = 0.095;
const HIGH: f64 = 0.105;

/// What was computed.
#[derive(Debug, Clone)]
pub struct RobustHesse {
    pub covariance: DMatrix<f64>,
    pub errors: Vec<f64>,
    /// NLL evaluations, stencils included.
    pub evaluations: usize,
    /// Parameters with no usable step, and those removed to make the Hessian positive definite: error 0 in Combine.
    pub removed: Vec<usize>,
}

/// Complete serializable `--robustHesseSave` / `--robustHesseLoad` covariance snapshot (`INF-17`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RobustHesseResult {
    /// Floating parameter names in matrix row/column order.
    pub names: Vec<String>,
    /// Parameter values at which RobustHesse was evaluated (parallel to `names`).
    pub values: Vec<f64>,
    /// Standard errors `sqrt(diag(covariance))` (parallel to `names`).
    pub errors: Vec<f64>,
    /// Symmetric covariance matrix (`n x n`, row-major).
    pub covariance: Vec<Vec<f64>>,
    /// Correlation matrix (`n x n`, row-major).
    pub correlation: Vec<Vec<f64>>,
    /// Ascending eigenvalues of the saved symmetric covariance matrix (`n`).
    pub eigenvalues: Vec<f64>,
    /// Number of NLL evaluations performed by RobustHesse.
    pub evaluations: usize,
    /// Names of parameters removed during stencil search, active-bound exclusion, or eigenvalue pruning.
    pub removed: Vec<String>,
}

impl RobustHesseResult {
    /// Build a validated [`RobustHesseResult`] from parameter names, values, and covariance matrix.
    pub fn from_parts(
        names: Vec<String>,
        values: Vec<f64>,
        covariance: &DMatrix<f64>,
        evaluations: usize,
        removed: Vec<String>,
    ) -> Result<Self, String> {
        let n = names.len();
        if values.len() != n {
            return Err(format!(
                "robust_hesse: values length {} does not match names length {n}",
                values.len()
            ));
        }
        if covariance.nrows() != n || covariance.ncols() != n {
            return Err(format!(
                "robust_hesse: covariance shape {}x{} does not match {n} parameter(s)",
                covariance.nrows(),
                covariance.ncols()
            ));
        }
        if values.iter().any(|v| !v.is_finite()) || covariance.iter().any(|v| !v.is_finite()) {
            return Err(
                "robust_hesse: cannot build RobustHesseResult from non-finite values or covariance"
                    .into(),
            );
        }
        let errors: Vec<f64> = (0..n)
            .map(|i| {
                let v = covariance[(i, i)];
                if v < -1e-12 {
                    Err(format!(
                        "robust_hesse: negative diagonal variance cov[({i},{i})] = {v:.3e} for '{}'",
                        names[i]
                    ))
                } else if v <= 0.0 {
                    Ok(0.0)
                } else {
                    Ok(v.sqrt())
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let cov_rows: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|c| covariance[(r, c)]).collect())
            .collect();
        let corr_rows: Vec<Vec<f64>> = (0..n)
            .map(|r| {
                (0..n)
                    .map(|c| {
                        let dr = errors[r];
                        let dc = errors[c];
                        if r == c {
                            if dr > 0.0 { 1.0 } else { 0.0 }
                        } else if dr > 0.0 && dc > 0.0 {
                            (covariance[(r, c)] / (dr * dc)).clamp(-1.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let eigenvalues = if n == 0 {
            Vec::new()
        } else {
            let sym = (covariance + covariance.transpose()) * 0.5;
            let mut evs: Vec<f64> = sym.symmetric_eigen().eigenvalues.iter().copied().collect();
            evs.sort_by(f64::total_cmp);
            if evs.iter().any(|v| !v.is_finite()) {
                return Err("robust_hesse: non-finite covariance eigenvalues".into());
            }
            evs
        };
        Ok(RobustHesseResult {
            names,
            values,
            errors,
            covariance: cov_rows,
            correlation: corr_rows,
            eigenvalues,
            evaluations,
            removed,
        })
    }

    /// Validate matrix shapes, parameter counts, and finiteness.
    pub fn validate(&self) -> Result<(), String> {
        let n = self.names.len();
        if self.values.len() != n {
            return Err(format!(
                "robust_hesse: values length {} != names length {n}",
                self.values.len()
            ));
        }
        if self.errors.len() != n {
            return Err(format!(
                "robust_hesse: errors length {} != names length {n}",
                self.errors.len()
            ));
        }
        if self.eigenvalues.len() != n {
            return Err(format!(
                "robust_hesse: eigenvalues length {} != names length {n}",
                self.eigenvalues.len()
            ));
        }
        if self.covariance.len() != n || self.covariance.iter().any(|row| row.len() != n) {
            return Err(format!(
                "robust_hesse: covariance must be {n}x{n}, got {} rows",
                self.covariance.len()
            ));
        }
        if self.correlation.len() != n || self.correlation.iter().any(|row| row.len() != n) {
            return Err(format!(
                "robust_hesse: correlation must be {n}x{n}, got {} rows",
                self.correlation.len()
            ));
        }
        if self.values.iter().any(|v| !v.is_finite())
            || self.errors.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.eigenvalues.iter().any(|v| !v.is_finite())
            || self
                .covariance
                .iter()
                .flat_map(|r| r.iter())
                .any(|v| !v.is_finite())
            || self
                .correlation
                .iter()
                .flat_map(|r| r.iter())
                .any(|v| !v.is_finite())
        {
            return Err(
                "robust_hesse: saved RobustHesseResult contains non-finite or invalid entries"
                    .into(),
            );
        }
        Ok(())
    }

    /// Convert `self.covariance` into a `DMatrix<f64>`.
    pub fn covariance_matrix(&self) -> Result<DMatrix<f64>, String> {
        self.validate()?;
        let n = self.names.len();
        Ok(DMatrix::from_fn(n, n, |r, c| self.covariance[r][c]))
    }

    /// Convert `self.correlation` into a `DMatrix<f64>`.
    pub fn correlation_matrix(&self) -> Result<DMatrix<f64>, String> {
        self.validate()?;
        let n = self.names.len();
        Ok(DMatrix::from_fn(n, n, |r, c| self.correlation[r][c]))
    }

    /// Apply a loaded [`RobustHesseResult`] (`--robustHesseLoad`) onto `result`, matching
    /// parameters by name and updating `result.covariance` and `result.errors`.
    pub fn apply_to_fit(&self, result: &mut crate::fit::FitResult) -> Result<(), String> {
        self.validate()?;
        let m = result.names.len();
        let mut mapping = Vec::with_capacity(m);
        for name in &result.names {
            let pos = self
                .names
                .iter()
                .position(|n| n == name)
                .ok_or_else(|| {
                    format!(
                        "robust_hesse: loaded covariance is missing parameter '{name}'"
                    )
                })?;
            mapping.push(pos);
        }
        let mut cov = DMatrix::zeros(m, m);
        for (r, &sr) in mapping.iter().enumerate() {
            for (c, &sc) in mapping.iter().enumerate() {
                cov[(r, c)] = self.covariance[sr][sc];
            }
        }
        let errors: Vec<f64> = (0..m).map(|i| variance_to_error(cov[(i, i)])).collect();
        result.covariance = cov;
        result.errors = errors;
        Ok(())
    }
}

/// Save a [`RobustHesseResult`] to JSON (`--robustHesseSave`, `INF-17`).
pub fn save_robust_hesse_json(
    result: &RobustHesseResult,
    path: impl AsRef<Path>,
) -> Result<(), String> {
    result.validate()?;
    let path = path.as_ref();
    let payload = serde_json::to_string_pretty(result)
        .map_err(|e| format!("robust_hesse: failed to serialize JSON: {e}"))?;
    std::fs::write(path, payload)
        .map_err(|e| format!("robust_hesse: failed to write {}: {e}", path.display()))
}

/// Load and validate a [`RobustHesseResult`] from JSON (`--robustHesseLoad`, `INF-17`).
pub fn load_robust_hesse_json(path: impl AsRef<Path>) -> Result<RobustHesseResult, String> {
    let path = path.as_ref();
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("robust_hesse: failed to read {}: {e}", path.display()))?;
    let parsed: RobustHesseResult = serde_json::from_str(&raw)
        .map_err(|e| format!("robust_hesse: failed to parse {}: {e}", path.display()))?;
    parsed.validate()?;
    Ok(parsed)
}

/// A parameter's three stencil points in units of `scale`, and their finite-difference coefficients for the first and
/// second derivative; the middle one may be off centre when the two sides reached the band at different distances.
#[derive(Clone)]
struct Stencil {
    scale: f64,
    points: [f64; 3],
    d1: [f64; 3],
    d2: [f64; 3],
}

/// Vandermonde solution, as `getFdCoeffs`.
///
/// Returns `Err` if the stencil points are non-finite or collapsed (singular Vandermonde system)
/// instead of panicking (`INF-16`).
fn coefficients(s: [f64; 3], order: usize) -> Result<[f64; 3], String> {
    if !s.iter().all(|v| v.is_finite()) {
        return Err(format!("robust_hesse: non-finite stencil points {s:?}"));
    }
    let m = DMatrix::from_fn(3, 3, |r, c| s[c].powi(r as i32));
    let mut b = nalgebra::DVector::zeros(3);
    b[order] = if order == 2 { 2.0 } else { 1.0 };
    let x = m
        .lu()
        .solve(&b)
        .ok_or_else(|| format!("robust_hesse: collapsed or singular stencil points {s:?}"))?;
    if !x.iter().all(|v| v.is_finite()) {
        return Err(format!(
            "robust_hesse: non-finite finite-difference coefficients for stencil {s:?}"
        ));
    }
    Ok([x[0], x[1], x[2]])
}

/// Convert a covariance diagonal entry to a standard error without silently clamping `NaN` or
/// negative variances to `0.0` (`ARCH-05`).
fn variance_to_error(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v.sqrt()
    } else {
        f64::NAN
    }
}

/// One side of a parameter: the distance from `x` at which the NLL has risen into the band, if there is one before
/// the bound. `delta(point)` is the NLL rise with this parameter at `point`.
fn side(delta: &dyn Fn(f64) -> f64, x: f64, step: f64, bound: f64, count: &mut usize) -> Option<f64> {
    if !(x.is_finite() && step.is_finite() && step != 0.0) {
        return None;
    }
    let mut trial = if step > 0.0 { (x + step).min(bound) } else { (x + step).max(bound) };
    if !trial.is_finite() || trial == x {
        return None;
    }
    let close = (trial - bound).abs() < 1e-12;
    let mut d = delta(trial);
    *count += 1;
    if d.is_nan() {
        return None;
    }
    if d < LOW {
        if close {
            return None;
        }
        // findBound: double until past the target, or the bound
        let mut mult = 2.0;
        for _ in 0..100 {
            trial = if step > 0.0 { (x + step * mult).min(bound) } else { (x + step * mult).max(bound) };
            if !trial.is_finite() {
                return None;
            }
            d = delta(trial);
            *count += 1;
            if d.is_nan() {
                return None;
            }
            if d > TARGET || (trial - bound).abs() < 1e-12 {
                break;
            }
            mult *= 2.0;
        }
        if !d.is_finite() && d.is_sign_negative() {
            return None;
        }
        if d < LOW {
            return None;
        }
    }
    if d > HIGH {
        // improveWithBisect, between x and the point
        let (mut lo, mut hi) = (x, trial);
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            d = delta(mid);
            *count += 1;
            trial = mid;
            if d.is_nan() {
                hi = mid;
                continue;
            }
            if d < LOW {
                lo = mid;
            } else if d > HIGH {
                hi = mid;
            } else {
                break;
            }
        }
    }
    let dx = trial - x;
    if !dx.is_finite() || dx == 0.0 || !d.is_finite() {
        return None;
    }
    Some(dx)
}

/// The covariance as Combine's RobustHesse computes it at the minimum `x`. `start` holds each parameter's first trial
/// step (its error from the fit).
pub fn robust_hesse(
    nll: &(dyn Fn(&[f64]) -> f64 + Sync),
    x: &[f64],
    start: &[f64],
    bounds: &[(f64, f64)],
) -> RobustHesse {
    robust_hesse_with_protected(nll, x, start, bounds, &[])
}

/// Like [`robust_hesse`], protecting indices in `protected` (e.g. POIs, matching Combine's
/// `RobustHesse::ProtectArgSet`) so the non-positive-eigenvalue pruning loop never drops a POI (`INF-06`).
pub fn robust_hesse_with_protected(
    nll: &(dyn Fn(&[f64]) -> f64 + Sync),
    x: &[f64],
    start: &[f64],
    bounds: &[(f64, f64)],
    protected: &[usize],
) -> RobustHesse {
    robust_hesse_with_separate_pairs(nll, x, start, bounds, protected, &|_, _| false)
}

/// Like [`robust_hesse_with_protected`], for a likelihood in which some pairs of parameters share no term:
/// `separate(i, j)`, asked for i < j, says so. The mixed derivative of such a pair is zero and is not evaluated
/// (Combine evaluates it and finds rounding noise). Two bins' Barlow-Beeston-lite parameters are such a pair, and
/// there are bins² / 2 of them.
pub fn robust_hesse_with_separate_pairs(
    nll: &(dyn Fn(&[f64]) -> f64 + Sync),
    x: &[f64],
    start: &[f64],
    bounds: &[(f64, f64)],
    protected: &[usize],
    separate: &(dyn Fn(usize, usize) -> bool + Sync),
) -> RobustHesse {
    let n = x.len();
    let f0 = nll(x);
    if !f0.is_finite() {
        return RobustHesse {
            covariance: DMatrix::from_element(n, n, f64::NAN),
            errors: vec![f64::NAN; n],
            evaluations: 1,
            removed: Vec::new(),
        };
    }
    let found: Vec<(Option<Stencil>, usize)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let delta = |v: f64| {
                let mut p = x.to_vec();
                p[i] = v;
                nll(&p) - f0
            };
            let mut count = 0;
            let err = if start[i] > 0.0 && start[i].is_finite() { start[i] } else { 1e-3 };
            let hi = side(&delta, x[i], err, bounds[i].1, &mut count);
            let lo = side(&delta, x[i], -err, bounds[i].0, &mut count);
            let (scale, points) = match (lo, hi) {
                (Some(l), Some(h)) if l < 0.0 && h > 0.0 => {
                    let s = 0.5 * (h - l);
                    (s, [l / s, 0.0, h / s])
                }
                (_, Some(h)) if h > 0.0 => (h, [0.0, 0.5, 1.0]),
                (Some(l), _) if l < 0.0 => (-l, [-1.0, -0.5, 0.0]),
                _ => return (None, count),
            };
            if !(scale.is_finite() && scale > 0.0) {
                return (None, count);
            }
            let (Ok(d1), Ok(d2)) = (coefficients(points, 1), coefficients(points, 2)) else {
                return (None, count);
            };
            let st = Stencil { scale, points, d1, d2 };
            (Some(st), count)
        })
        .collect();
    let mut evaluations: usize = found.iter().map(|f| f.1).sum();
    let mut kept: Vec<usize> = Vec::with_capacity(n);
    let mut stencils: Vec<Stencil> = Vec::with_capacity(n);
    for (i, (st, _)) in found.iter().enumerate() {
        if let Some(st) = st {
            kept.push(i);
            stencils.push(st.clone());
        }
    }
    let m = kept.len();

    let value = |a: usize, sa: f64, b: Option<(usize, f64)>| -> f64 {
        let mut p = x.to_vec();
        p[kept[a]] = x[kept[a]] + sa * stencils[a].scale;
        if let Some((j, sb)) = b {
            p[kept[j]] = x[kept[j]] + sb * stencils[j].scale;
        }
        nll(&p) - f0
    };
    // the single-parameter values, once each
    let singles: Vec<[f64; 3]> = (0..m)
        .into_par_iter()
        .map(|a| {
            let mut out = [0.0; 3];
            for (slot, &pt) in out.iter_mut().zip(&stencils[a].points) {
                if pt != 0.0 {
                    *slot = value(a, pt, None);
                }
            }
            out
        })
        .collect();
    evaluations += 2 * m;
    let pairs: Vec<(usize, usize)> = (0..m)
        .flat_map(|a| (a + 1..m).map(move |b| (a, b)))
        .filter(|&(a, b)| !separate(kept[a], kept[b]))
        .collect();
    evaluations += 4 * pairs.len();
    let off: Vec<f64> = pairs
        .par_iter()
        .map(|&(a, b)| {
            let (sa, sb) = (&stencils[a], &stencils[b]);
            let mut h = 0.0;
            for k in 0..3 {
                for l in 0..3 {
                    let (pa, pb) = (sa.points[k], sb.points[l]);
                    let f = match (pa == 0.0, pb == 0.0) {
                        (true, true) => 0.0,
                        (false, true) => singles[a][k],
                        (true, false) => singles[b][l],
                        (false, false) => value(a, pa, Some((b, pb))),
                    };
                    h += sa.d1[k] * sb.d1[l] * f;
                }
            }
            h
        })
        .collect();
    let mut h = DMatrix::zeros(m, m);
    for a in 0..m {
        h[(a, a)] = (0..3).map(|k| stencils[a].d2[k] * singles[a][k]).sum::<f64>();
    }
    for (&(a, b), v) in pairs.iter().zip(off) {
        h[(a, b)] = v;
        h[(b, a)] = v;
    }

    // as Combine: a non-positive/singular eigenvalue removes the unprotected parameter most aligned
    // with it, up to 20 times, preserving all protected parameters (POIs, matching ProtectArgSet).
    let mut alive: Vec<usize> = (0..m).collect();
    let mut removed: Vec<usize> = (0..n).filter(|i| found[*i].0.is_none()).collect();
    for _ in 0..20 {
        // (nothing left: every parameter is held, or has been removed)
        if alive.is_empty() {
            break;
        }
        let sub = DMatrix::from_fn(alive.len(), alive.len(), |r, c| h[(alive[r], alive[c])]);
        if sub.iter().any(|v| !v.is_finite()) {
            let worst = (0..alive.len())
                .filter(|&p| !protected.contains(&kept[alive[p]]))
                .filter(|&p| {
                    (0..alive.len()).any(|q| !sub[(p, q)].is_finite() || !sub[(q, p)].is_finite())
                })
                .max_by_key(|&p| {
                    (0..alive.len())
                        .filter(|&q| !sub[(p, q)].is_finite() || !sub[(q, p)].is_finite())
                        .count()
                });
            let Some(worst) = worst else {
                break;
            };
            removed.push(kept[alive[worst]]);
            alive.remove(worst);
            continue;
        }
        let eig = sub.symmetric_eigen();
        let max_ev = eig
            .eigenvalues
            .iter()
            .copied()
            .fold(0.0_f64, |a, b| a.max(b.abs()));
        let (idx, val) = eig
            .eigenvalues
            .iter()
            .enumerate()
            .fold((0, f64::INFINITY), |b, (i, &v)| if v < b.1 { (i, v) } else { b });
        if val.is_finite() && val > 1e-12 * max_ev.max(1.0) {
            break;
        }
        let col = eig.eigenvectors.column(idx);
        let worst = (0..alive.len())
            .filter(|&p| !protected.contains(&kept[alive[p]]) && col[p].abs() > 1e-12)
            .max_by(|&p, &q| col[p].abs().total_cmp(&col[q].abs()));
        let Some(worst) = worst else {
            // Only protected parameters (or parameters orthogonal to the singular direction) remain.
            break;
        };
        removed.push(kept[alive[worst]]);
        alive.remove(worst);
    }
    let sub = DMatrix::from_fn(alive.len(), alive.len(), |r, c| h[(alive[r], alive[c])]);
    let inv = if sub.iter().all(|v| v.is_finite()) {
        sub.try_inverse()
            .unwrap_or_else(|| DMatrix::from_element(alive.len(), alive.len(), f64::NAN))
    } else {
        DMatrix::from_element(alive.len(), alive.len(), f64::NAN)
    };
    let mut covariance = DMatrix::zeros(n, n);
    for (r, &a) in alive.iter().enumerate() {
        for (c, &b) in alive.iter().enumerate() {
            covariance[(kept[a], kept[b])] = inv[(r, c)] * stencils[a].scale * stencils[b].scale;
        }
    }
    let errors = (0..n).map(|i| variance_to_error(covariance[(i, i)])).collect();
    RobustHesse { covariance, errors, evaluations, removed }
}

/// Replace a fit's covariance and errors by Combine's `--robustHesse` ones and return the
/// complete serializable [`RobustHesseResult`] (`--robustHesseSave`, `INF-17`).
pub fn apply_and_capture(
    model: &crate::model::Model,
    result: &mut crate::fit::FitResult,
    log: &dyn Fn(&str),
) -> Result<RobustHesseResult, String> {
    let (evals, removed_names) = apply_inner(model, result, log);
    RobustHesseResult::from_parts(
        result.names.clone(),
        result.values.clone(),
        &result.covariance,
        evals,
        removed_names,
    )
}

/// The first step tried for a bin's Barlow-Beeston-lite parameter. Combine's is the parameter's error when its
/// RobustHesse starts: `CascadeMinimizer::hesse` has by then minimised once more with these parameters floating and
/// run Minuit's Hesse, so it is their error from that fit, a little below the 1 the workspace gave them (0.88 to
/// 1.00 on the 148-bin card of the module's documentation, read from Combine's `-v 2` printout). The first step
/// only decides where in the band of 0.095 to 0.105 a stencil ends, and along its own axis such a parameter's
/// likelihood is close to a parabola: on that card 1 and Combine's own value give errors of the fitted parameters
/// that differ by 2e-6 of themselves at most.
const BB_FIRST_STEP: f64 = 1.0;
/// The range `CMSHistErrorPropagator` gives such a parameter (`RooRealVar(name, "", 0, -7, 7)`).
const BB_RANGE: f64 = 7.0;

/// Replace a fit's covariance and errors by Combine's `--robustHesse` ones: those of the parameters it floated,
/// from the Hessian over them and the bins' Barlow-Beeston-lite parameters (the module's documentation says why).
pub fn apply(model: &crate::model::Model, result: &mut crate::fit::FitResult, log: &dyn Fn(&str)) -> usize {
    apply_inner(model, result, log).0
}

fn apply_inner(
    model: &crate::model::Model,
    result: &mut crate::fit::FitResult,
    log: &dyn Fn(&str),
) -> (usize, Vec<String>) {
    // (a fit that floated nothing has no Hessian: the background-only fit of a card without a nuisance)
    if result.names.is_empty() {
        return (0, Vec::new());
    }
    let Some(free): Option<Vec<usize>> = result.names.iter().map(|n| model.index(n)).collect()
    else {
        return (0, Vec::new());
    };
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();
    // EXT-26: exclude non-POI parameters held at an active bound (matching fit()'s free-block
    // inverse and Combine Hesse on bound-held correlated nuisances like B1/B1b, while preserving
    // Combine's `--robustHesse 1` one-sided POI error when a POI itself sits on its bound).
    let active_idx: Vec<usize> = (0..result.names.len())
        .filter(|&k| {
            let name = &result.names[k];
            let model_idx = free[k];
            let is_poi = model.pois.contains(&model_idx) || name == &model.poi;
            is_poi || !result.at_bound.contains(name)
        })
        .collect();
    let mut removed_names: Vec<String> = (0..result.names.len())
        .filter(|k| !active_idx.contains(k))
        .map(|k| result.names[k].clone())
        .collect();
    let held_removed = removed_names.len();
    if active_idx.is_empty() {
        result.covariance = DMatrix::zeros(result.names.len(), result.names.len());
        result.errors = vec![0.0; result.names.len()];
        log(&format!(
            "  robust Hessian: 0 NLL evaluations, {held_removed} parameters removed"
        ));
        return (0, removed_names);
    }
    let active_model: Vec<usize> = active_idx.iter().map(|&k| free[k]).collect();
    let active_values: Vec<f64> = active_idx.iter().map(|&k| result.values[k]).collect();
    let diag_fallback = active_idx
        .iter()
        .any(|&k| !(result.errors[k] > 0.0 && result.errors[k].is_finite()))
        .then(|| crate::krylov::hessian_diag(model, &result.point));
    let active_errors: Vec<f64> = active_idx
        .iter()
        .map(|&k| {
            let e = result.errors[k];
            if e > 0.0 && e.is_finite() {
                e
            } else if let Some(ref d) = diag_fallback {
                let dk = d[free[k]];
                if dk > 0.0 && dk.is_finite() {
                    1.0 / dk.sqrt()
                } else {
                    1e-3
                }
            } else {
                1e-3
            }
        })
        .collect();
    let active_bounds: Vec<(f64, f64)> = active_idx.iter().map(|&k| bounds[k]).collect();
    let protected: Vec<usize> = active_idx
        .iter()
        .enumerate()
        .filter_map(|(pos, &k)| {
            let model_idx = free[k];
            let is_poi = model.pois.contains(&model_idx) || result.names[k] == model.poi;
            is_poi.then_some(pos)
        })
        .collect();
    // The bins' Barlow-Beeston-lite parameters, after the fitted ones: each at the value that is best at the
    // minimum, stepped like any other parameter with everything else held. (The multiplicative Gamma model is not
    // Combine's and keeps its parameters profiled.)
    let n_fitted = active_idx.len();
    let bb_bins: Vec<usize> = if model.mc_stat_model == crate::model::McStatModel::GaussianBbLite {
        (0..model.bb.len())
            .filter(|&j| model.bb[j] && model.bb_frozen[j].is_none() && !model.channel_mask[j])
            .collect()
    } else {
        Vec::new()
    };
    let bb_best = model.expected(&result.point).1;
    let mut values = active_values;
    let mut steps = active_errors;
    let mut all_bounds = active_bounds;
    for &j in &bb_bins {
        let v = bb_best[j];
        let (lo, hi) = model.bb_bounds[j]
            .or_else(|| model.bb_range.map(|top| (-top, top)))
            .unwrap_or((-BB_RANGE, BB_RANGE));
        values.push(v);
        steps.push(BB_FIRST_STEP);
        all_bounds.push((lo.min(v), hi.max(v)));
    }
    let mut held_at = model.bb_frozen.clone();
    for &j in &bb_bins {
        held_at[j] = Some(bb_best[j]);
    }
    let held = model.with_bb_frozen(held_at);
    let point = result.point.clone();
    let nll = |x: &[f64]| {
        let mut p = point.clone();
        for (k, &i) in active_model.iter().enumerate() {
            p[i] = x[k];
        }
        // (a stencil moves two parameters at most, so two bins' at most)
        let mut moved: Option<crate::model::Model> = None;
        for (k, &j) in bb_bins.iter().enumerate() {
            let v = x[n_fitted + k];
            if v != bb_best[j] {
                moved.get_or_insert_with(|| held.clone()).bb_frozen[j] = Some(v);
            }
        }
        moved.as_ref().unwrap_or(&held).nll(&p)
    };
    let r = robust_hesse_with_separate_pairs(&nll, &values, &steps, &all_bounds, &protected, &|a, b| {
        a >= n_fitted && b >= n_fitted
    });
    for &pos in &r.removed {
        if let Some(&orig) = active_idx.get(pos) {
            removed_names.push(result.names[orig].clone());
        } else if let Some(&j) = bb_bins.get(pos - n_fitted) {
            removed_names.push(model.bb_names[j].clone());
        }
    }
    if !bb_bins.is_empty() {
        log(&format!(
            "  robust Hessian: over {n_fitted} fitted parameters and the {} bins' MC-statistics parameters, as Combine's",
            bb_bins.len()
        ));
    }
    let mut full_cov = DMatrix::zeros(result.names.len(), result.names.len());
    for (ra, &ia) in active_idx.iter().enumerate() {
        for (rb, &ib) in active_idx.iter().enumerate() {
            full_cov[(ia, ib)] = r.covariance[(ra, rb)];
        }
    }
    let full_errors: Vec<f64> = (0..result.names.len())
        .map(|i| variance_to_error(full_cov[(i, i)]))
        .collect();
    log(&format!(
        "  robust Hessian: {} NLL evaluations, {} parameters removed",
        r.evaluations,
        r.removed.len() + held_removed
    ));
    result.covariance = full_cov;
    result.errors = full_errors;
    (r.evaluations, removed_names)
}
