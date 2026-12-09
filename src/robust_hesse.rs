//! Combine's `--robustHesse`: the Hessian from finite differences of the NLL itself, with a step of its own for every
//! parameter, chosen so that moving it alone raises the NLL by about 0.1 (RobustHesse.cc). Such a step is about 0.45
//! conditional standard deviations, so on a likelihood that is not quadratic this is an average curvature over that
//! range, and the errors differ from the exact local ones (`fit`'s). Combine makes 2n² evaluations one after another;
//! here they run in parallel, and only for the n parameters the fit floats.

use nalgebra::DMatrix;
use rayon::prelude::*;

const TARGET: f64 = 0.1;
const LOW: f64 = 0.095;
const HIGH: f64 = 0.105;

/// What was computed.
pub struct RobustHesse {
    pub covariance: DMatrix<f64>,
    pub errors: Vec<f64>,
    /// NLL evaluations, stencils included.
    pub evaluations: usize,
    /// Parameters with no usable step, and those removed to make the Hessian positive definite: error 0 in Combine.
    pub removed: Vec<usize>,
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
    let pairs: Vec<(usize, usize)> = (0..m).flat_map(|a| (a + 1..m).map(move |b| (a, b))).collect();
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

/// Replace a fit's covariance and errors by Combine's `--robustHesse` ones, over the parameters it floated.
pub fn apply(model: &crate::model::Model, result: &mut crate::fit::FitResult, log: &dyn Fn(&str)) -> usize {
    // (a fit that floated nothing has no Hessian: the background-only fit of a card without a nuisance)
    if result.names.is_empty() {
        return 0;
    }
    let free: Vec<usize> = result.names.iter().map(|n| model.index(n)).collect();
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
    let held_removed = result.names.len() - active_idx.len();
    if active_idx.is_empty() {
        result.covariance = DMatrix::zeros(result.names.len(), result.names.len());
        result.errors = vec![0.0; result.names.len()];
        log(&format!(
            "  robust Hessian: 0 NLL evaluations, {held_removed} parameters removed"
        ));
        return 0;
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
    let point = result.point.clone();
    let nll = move |x: &[f64]| {
        let mut p = point.clone();
        for (k, &i) in active_model.iter().enumerate() {
            p[i] = x[k];
        }
        model.nll(&p)
    };
    let r = robust_hesse_with_protected(&nll, &active_values, &active_errors, &active_bounds, &protected);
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
    r.evaluations
}
