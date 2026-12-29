//! `combine`-compatible CLI mode on `hep-combine`'s machinery: accepts Combine's `-M Method` flags and writes
//! `hepCombine*.root` / `hepFitDiagnostics*.root` files (distinct from official CMS Combine's `higgsCombine*.root` /
//! `fitDiagnostics*.root` so R&D outputs are never confused with official collaboration files) uncompressed with
//! `hep-root`'s writer ([`hep_root::write`]), without ROOT. Run it as `hep-combine combine ...`, or through a link
//! named `combine`. A flag it does not know stops the run: silently ignoring one could change the answer.
//!
//! Submodule layout (`REV-ARCH-09`):
//! - `options`: Boost-compatible option parser, typed selector error mapping, snapshot & card loading.
//! - `limits`: Unified `AsymptoticLimits` & `Significance` handlers over [`crate::likelihood::ProfileableLikelihood`].
//! - `multidim`: `MultiDimFit` handlers across binned, parametric, and discrete models.
//! - `diagnostics`: `FitDiagnostics`, pre/post-fit shapes, masked-channel tagging, and `tree_fit_s`/`tree_fit_b` trees.
//! - `toys_gof`: `HybridNew`, `FeldmanCousins`, `GenerateOnly`, and `GoodnessOfFit` (`saturated`, `KS`, `AD`).
//! - `wave4`: `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`, `ChannelCompatibilityCheck`, `--X-rtd`, and workspace dispatch.
//! - `root_out`: ROOT `limit` / `fitDiagnostics` writers and filename formatting.

mod diagnostics;
mod limits;
mod multidim;
mod options;
mod root_out;
mod toys_gof;
mod wave4;

use std::path::PathBuf;

use crate::fit::{fit, FitResult};
use crate::hs3;
use crate::model::Model;
use crate::pyfmt::g;
use crate::quirks::{self, COMBINE_OPTIONS};
use crate::roots::brentq;
use crate::stats;
use crate::toys::{self, OtherPoisPolicy, ToyDataset, ToyMode};

pub use diagnostics::runaway_scan;
pub use options::{SelectorFlag, SelectorFlagError};
pub use toys_gof::{hybrid_new_expected_search, saturated_gof, HybridExpectedResult};
pub use wave4::{
    detect_binned_json, ensure_primary_poi, has_floating_discrete, is_workspace_or_parametric_path,
    materialize_locked, BinnedJsonKind,
};

use options::{
    apply_fit_bounds, load_card_with_keywords, parse, prepared, resolve_snapshot_and_card,
    stranded, unknown_to_the_method, Options,
};
use root_out::mass_text;
use wave4::{classify_input, run_wave3_combine, InputKind};

/// What `--robustFit 1` leaves of r's interval where nothing but r is fitted. Combine's search for each end starts
/// with a minimisation at the best fit with r held, and its minimiser fails where it has nothing to minimise
/// ("Minimization failed at r = 2"): no end is found, and FitDiagnostics and MultiDimFit then give the distance to
/// each end of r's range, as they do for any interval that was not found.
const ROBUST_FIT_UNFOUND: &str = "combine: --robustFit: nothing but r is fitted, and Combine's search for the ends of r's interval fails then (its minimiser has nothing to minimise with r held): r's interval is the distance to each end of its range, as Combine's is; run without --robustFit for the 68% interval";

fn preamble(o: &Options) {
    println!(" <<< Combine >>> ");
    println!(
        " <<< hep-combine {}, Combine v10.3.1 / v11.1.0 command line >>>",
        env!("CARGO_PKG_VERSION")
    );
    println!(">>> Random number generator seed is {}", o.seed);
    println!(">>> Method used is {}", o.method);
}

/// Split comma- or whitespace-separated path specs into individual paths.
fn split_path_list(items: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for item in items {
        for part in item.split(|c: char| c == ',' || c.is_ascii_whitespace()) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

/// Whether a log message emitted by the optimizer/fitter carries a fit-quality warning (`EXT-15`, `EXT-39`).
fn is_fit_quality_warning(msg: &str) -> bool {
    msg.contains("LINE SEARCH FAILED")
        || msg.contains("ABNORMAL:")
        || msg.contains("EDM above tolerance")
        || msg.contains("Hessian not positive definite")
        || msg.contains("singular Hessian")
        || msg.contains("NLL is not finite")
        || msg.contains("did not converge")
        || msg.contains("deeper minimum")
        || msg.to_ascii_lowercase().contains("warning:")
}

thread_local! {
    /// Holds a transient L-BFGS-B line-search message until the subsequent Newton polish stage
    /// finishes: dropped if Newton rescues the fit (`converged; NLL ...`), flushed to `stderr` if
    /// the fit finishes unconverged or emits another warning.
    static PENDING_LBFGS_WARN: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Forward optimizer / fit-quality warnings emitted via `log` to `stderr`, staying completely
/// silent for normal converged fits (`EXT-15`).
fn combine_warn_log(msg: &str) {
    let trimmed = msg.trim();
    if trimmed.starts_with("fit:") {
        PENDING_LBFGS_WARN.with(|slot| *slot.borrow_mut() = None);
        return;
    }
    if trimmed.contains("LINE SEARCH FAILED") || trimmed.contains("ABNORMAL:") {
        PENDING_LBFGS_WARN.with(|slot| *slot.borrow_mut() = Some(trimmed.to_string()));
        return;
    }
    if trimmed.starts_with("converged") && trimmed.contains("; NLL ") {
        PENDING_LBFGS_WARN.with(|slot| *slot.borrow_mut() = None);
        return;
    }
    if is_fit_quality_warning(trimmed) {
        PENDING_LBFGS_WARN.with(|slot| {
            if let Some(prev) = slot.borrow_mut().take() {
                eprintln!("combine: warning: {prev}");
            }
        });
        let body = if trimmed.len() >= 8 && trimmed[..8].eq_ignore_ascii_case("warning:") {
            trimmed[8..].trim_start()
        } else {
            trimmed
        };
        eprintln!("combine: warning: {body}");
    }
}

/// Box span length $L_v$ along unit direction `v` through `x` inside `[lo, hi]` (in the free
/// subspace), capping every unbounded coordinate to `[x_k - 5, x_k + 5]` (`±5` prior sigma, so a
/// fully unbounded direction has $L_v = 10.0$, `REV-48`, Q7).
fn box_length_along_direction(x: &[f64], bounds: &[(f64, f64)], v: &[f64]) -> f64 {
    let mut t_lo = f64::NEG_INFINITY;
    let mut t_hi = f64::INFINITY;
    for ((&xk, &(lo, hi)), &vk) in x.iter().zip(bounds.iter()).zip(v.iter()) {
        if vk.abs() <= 1e-12 {
            continue;
        }
        let eff_lo = if lo.is_finite() { lo } else { xk - 5.0 };
        let eff_hi = if hi.is_finite() { hi } else { xk + 5.0 };
        let (a, b) = if vk > 0.0 {
            ((eff_lo - xk) / vk, (eff_hi - xk) / vk)
        } else {
            ((eff_hi - xk) / vk, (eff_lo - xk) / vk)
        };
        if a > t_lo {
            t_lo = a;
        }
        if b < t_hi {
            t_hi = b;
        }
    }
    let final_lo = if t_lo.is_finite() { t_lo } else { -5.0 };
    let final_hi = if t_hi.is_finite() { t_hi } else { 5.0 };
    (final_hi - final_lo).max(0.0)
}

/// Returns true only when `!res.converged` is caused solely by an exact rank-deficient flat
/// direction at a stationary KKT minimum (finite NLL, scale-invariant Q7 stationarity on the
/// free set, positive semidefinite Hessian with no negative curvature, and no model warnings —
/// e.g. two collinear unconstrained scale parameters in a 1-bin card, or decoupled signal shape
/// parameters at `nsig = 0` in a parametric workspace, matching Minuit2 status 2; `REV-48`).
fn is_stationary_flat_valley<L: crate::likelihood::Likelihood + ?Sized>(
    like: &L,
    res: &FitResult,
) -> bool {
    let has_domain_warning = res.warnings.iter().any(|w| {
        !(w.starts_with("weighted dataset fitted without")
            || w.starts_with("covariance matrix has negative diagonal")
            || w.starts_with("active-free Hessian is singular")
            || w.contains("unbinned event(s)"))
    });
    if !res.nll.is_finite() || has_domain_warning {
        return false;
    }
    if res.eigenvalues.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let (nll_eval, grad) = like.nll_and_grad(&res.point);
    if !nll_eval.is_finite() {
        return false;
    }
    let edm_tol = 1e-6_f64.max(4.0 * f64::EPSILON * nll_eval.abs().max(1.0));
    if res.edm.is_finite() && res.edm > edm_tol {
        return false;
    }

    let names = like.param_names();
    let bounds = like.param_bounds();
    let n_res = res.names.len();
    let mut free_pos: Vec<usize> = Vec::with_capacity(n_res);
    let mut free_x: Vec<f64> = Vec::with_capacity(n_res);
    let mut free_g: Vec<f64> = Vec::with_capacity(n_res);
    let mut free_bounds: Vec<(f64, f64)> = Vec::with_capacity(n_res);
    for (k, name) in res.names.iter().enumerate() {
        let Some(idx) = names.iter().position(|n| n == name) else {
            continue;
        };
        let g_i = grad[idx];
        if !g_i.is_finite() {
            return false;
        }
        let (lo, hi) = bounds[idx];
        let x_i = res.values[k];
        let span = if lo.is_finite() && hi.is_finite() {
            (hi - lo).abs().max(1.0)
        } else {
            x_i.abs().max(1.0)
        };
        let delta_k = 1e-9 * span;
        let held_lo = lo.is_finite() && x_i <= lo + delta_k && g_i >= 0.0;
        let held_hi = hi.is_finite() && x_i >= hi - delta_k && g_i <= 0.0;
        if !held_lo && !held_hi {
            free_pos.push(k);
            free_x.push(x_i);
            free_g.push(g_i);
            free_bounds.push((lo, hi));
        }
    }
    if free_pos.is_empty() {
        return true;
    }

    let has_evec = res.eigenvectors.nrows() == n_res
        && res.eigenvectors.ncols() == res.eigenvalues.len()
        && !res.eigenvalues.is_empty();

    if has_evec {
        let n_free = free_pos.len();
        let (eigs_f, evecs_f): (Vec<f64>, nalgebra::DMatrix<f64>) = if n_free == n_res {
            (res.eigenvalues.clone(), res.eigenvectors.clone())
        } else {
            // Restrict the symmetric Hessian H = V diag(lambda) V^T to the non-bound-held free block F.
            let mut h_ff = nalgebra::DMatrix::zeros(n_free, n_free);
            for a in 0..n_free {
                let ia = free_pos[a];
                for b in a..n_free {
                    let ib = free_pos[b];
                    let mut s = 0.0_f64;
                    for (m, &lam) in res.eigenvalues.iter().enumerate() {
                        s += lam * res.eigenvectors[(ia, m)] * res.eigenvectors[(ib, m)];
                    }
                    h_ff[(a, b)] = s;
                    h_ff[(b, a)] = s;
                }
            }
            let se = nalgebra::SymmetricEigen::new(h_ff);
            let mut order: Vec<usize> = (0..n_free).collect();
            order.sort_by(|&a, &b| se.eigenvalues[a].total_cmp(&se.eigenvalues[b]));
            let sorted_vals: Vec<f64> = order.iter().map(|&m| se.eigenvalues[m]).collect();
            let mut sorted_vecs = nalgebra::DMatrix::zeros(n_free, n_free);
            for (col_new, &col_old) in order.iter().enumerate() {
                for row in 0..n_free {
                    sorted_vecs[(row, col_new)] = se.eigenvectors[(row, col_old)];
                }
            }
            (sorted_vals, sorted_vecs)
        };

        if eigs_f.iter().any(|v| !v.is_finite()) {
            return false;
        }
        let max_eig = eigs_f.iter().copied().fold(0.0_f64, |a, b| a.max(b.abs()));
        if let Some(&min_eig) = eigs_f.first() {
            if min_eig < -1e-6 * max_eig.max(1.0) {
                return false;
            }
        }
        let flat_cut = 1e-8 * max_eig;
        let mut edm_stiff = 0.0_f64;
        let mut v_buf = vec![0.0_f64; n_free];
        for (m, &lam) in eigs_f.iter().enumerate() {
            let mut g_dot_v = 0.0_f64;
            for r in 0..n_free {
                let vr = evecs_f[(r, m)];
                v_buf[r] = vr;
                g_dot_v += free_g[r] * vr;
            }
            if lam > flat_cut && lam > 0.0 {
                edm_stiff += 0.5 * (g_dot_v * g_dot_v) / lam;
            } else {
                let l_v = box_length_along_direction(&free_x, &free_bounds, &v_buf);
                let box_drop = g_dot_v.abs() * l_v;
                let max_drop = if lam > 0.0 {
                    box_drop.min(0.5 * (g_dot_v * g_dot_v) / lam)
                } else {
                    box_drop
                };
                if max_drop > 5e-4 {
                    return false;
                }
            }
        }
        return edm_stiff.is_finite() && edm_stiff <= edm_tol;
    }

    // Fallback when no Hessian eigendecomposition is attached to `res`: use diagonal EDM from
    // finite positive `res.errors` where available, and box-length directional bound otherwise.
    let mut edm_diag = 0.0_f64;
    for (idx_f, &k) in free_pos.iter().enumerate() {
        let g_i = free_g[idx_f];
        let sigma = res.errors.get(k).copied().unwrap_or(f64::NAN);
        if sigma.is_finite() && sigma > 0.0 {
            edm_diag += 0.5 * (g_i * sigma) * (g_i * sigma);
        } else {
            let (lo, hi) = free_bounds[idx_f];
            let l_k = if lo.is_finite() && hi.is_finite() {
                (hi - lo).max(0.0)
            } else {
                10.0
            };
            if g_i.abs() * l_k > 5e-4 {
                return false;
            }
        }
    }
    edm_diag.is_finite() && edm_diag <= edm_tol
}

/// Emit fit-quality warnings from `res` to `stderr` and return `Err` if `res` did not converge
/// (unless `allow_unconverged` is true, or `res` reached an exact stationary flat valley on `like`).
fn check_likelihood_fit_quality<L: crate::likelihood::Likelihood + ?Sized>(
    context: &str,
    res: &FitResult,
    like: Option<&L>,
    allow_unconverged: bool,
) -> Result<(), String> {
    for w in &res.warnings {
        eprintln!("combine: warning ({context}): {w}");
    }
    if !res.converged {
        if like.is_some_and(|l| is_stationary_flat_valley(l, res)) {
            eprintln!(
                "combine: warning ({context}): flat/singular Hessian at stationary minimum ({}; EDM = {}, NLL = {})",
                res.message,
                g(res.edm, 4),
                g(res.nll, 6)
            );
            return Ok(());
        }
        eprintln!(
            "combine: warning ({context}): fit did not converge ({}; EDM = {}, NLL = {})",
            res.message,
            g(res.edm, 4),
            g(res.nll, 6)
        );
        if !allow_unconverged {
            return Err(format!(
                "{context}: fit did not converge ({}; EDM = {})",
                res.message,
                g(res.edm, 4)
            ));
        }
    }
    Ok(())
}

/// Emit fit-quality warnings from `res` to `stderr` and return `Err` if `res` did not converge
/// (unless `allow_unconverged` is true, or `res` reached an exact stationary flat valley).
fn check_fit_quality(
    context: &str,
    res: &FitResult,
    model: Option<&Model>,
    allow_unconverged: bool,
) -> Result<(), String> {
    check_likelihood_fit_quality(context, res, model, allow_unconverged)
}

/// Run `fit` capturing any optimizer warning lines so callers can flush warnings only when the
/// winning start fails to converge or emits post-fit warnings.
fn fit_capturing_warnings(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
) -> Result<(FitResult, Vec<String>), String> {
    let warnings = std::sync::Mutex::new(Vec::<String>::new());
    let res = fit(model, fixed, start, &|msg| {
        if is_fit_quality_warning(msg) {
            if let Ok(mut guard) = warnings.lock() {
                guard.push(msg.trim().to_string());
            }
        }
    })?;
    let captured = warnings.into_inner().unwrap_or_default();
    Ok((res, captured))
}

/// Check convergence and optimizer warnings for the best unconstrained fit of `model` (mirroring
/// `stats::Profile::new_with_hint`), flushing optimizer warnings to `stderr` only when the winning
/// fit did not converge or carries model warnings.
fn check_profile_best_fit(
    context: &str,
    model: &Model,
    hint_r: Option<f64>,
) -> Result<FitResult, String> {
    let poi_idx = model.primary_poi();
    let (lo, hi) = model.bounds[poi_idx];
    let (mut best, mut best_logs) = fit_capturing_warnings(model, &[], None)?;
    let start0 = model.with_value(&model.initial, &model.poi, 0.0_f64.clamp(lo, hi))?;
    let (alt0, alt0_logs) = fit_capturing_warnings(model, &[], Some(&start0))?;
    if alt0.nll.is_finite() && (!best.nll.is_finite() || alt0.nll < best.nll) {
        best = alt0;
        best_logs = alt0_logs;
    }
    if let Some(hr) = hint_r {
        let start_h = model.with_value(&model.initial, &model.poi, hr.clamp(lo, hi))?;
        let (alt_h, alt_h_logs) = fit_capturing_warnings(model, &[], Some(&start_h))?;
        if alt_h.nll.is_finite() && (!best.nll.is_finite() || alt_h.nll < best.nll) {
            best = alt_h;
            best_logs = alt_h_logs;
        }
    }
    if !best.converged || !best.warnings.is_empty() {
        for line in &best_logs {
            // Avoid duplicating `res.warnings` lines already emitted by `check_fit_quality`.
            if !line.to_ascii_lowercase().starts_with("warning:") {
                eprintln!("combine: warning ({context}): {line}");
            }
        }
    }
    check_fit_quality(context, &best, Some(model), false)?;
    Ok(best)
}

/// Safe parameter index lookup returning `Err` instead of panicking (`REV-ARCH-05(iii)`).
fn param_index(model: &Model, name: &str) -> Result<usize, String> {
    model
        .names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| format!("unknown parameter '{name}'"))
}

/// Validate that every parameter in `model` has non-NaN, non-inverted bounds (`lo <= hi`, `EXT-37`).
fn validate_model_bounds(model: &Model) -> Result<(), String> {
    for (idx, &(lo, hi)) in model.bounds.iter().enumerate() {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "parameter '{}' has invalid/inverted bounds [{}, {}]",
                model.names[idx],
                g(lo, 6),
                g(hi, 6)
            ));
        }
    }
    Ok(())
}

/// Ensure every active POI starts inside its effective range (`prepared` has already set `bounds`).
fn with_r_range(model: &mut Model, _o: &Options) {
    let pois = model.pois.clone();
    for poi_idx in pois {
        let (lo, hi) = model.bounds[poi_idx];
        if lo <= hi {
            model.initial[poi_idx] = model.initial[poi_idx].clamp(lo, hi);
        }
    }
}

/// Whether Combine's minimiser has nothing but the POI in a fit: there is no nuisance, or every one is held. The bins'
/// MC-statistics parameters are not the minimiser's, which Combine minimises analytically, unless that is switched
/// off (`--X-rtd MINIMIZER_no_analytic`). `fitted` are the names of the fit's free parameters.
fn only_r_floats(model: &Model, o: &Options, fitted: &[String]) -> Result<bool, String> {
    let bins =
        o.no_analytic && (0..model.bins.len()).any(|b| model.bb[b] && model.bb_frozen[b].is_none());
    if bins {
        return Ok(false);
    }
    for n in fitted {
        if *n != model.poi {
            let idx = param_index(model, n)?;
            if model.bounds[idx].0 < model.bounds[idx].1 {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// The error level `FitterAlgoBase::doFit` asks its minimiser for: half the quantile of a chi-square that leaves 0.32
/// above it, 0.494473. Its 68% is 0.68, where a rise of 0.5 has one standard deviation, 0.6827.
fn level_68() -> f64 {
    0.5 * stats::norm_isf(0.16).powi(2)
}

/// Minuit's error level in the fits of FitDiagnostics and MultiDimFit: the rise of the NLL its errors stand for,
/// and the one Minos looks for.
fn minuit_level(o: &Options) -> f64 {
    if o.no_analytic {
        f64::from(level_68() as f32)
    } else {
        0.5
    }
}

/// The rise of the NLL at the ends of r's 68% interval: Minuit's level where Minos looks for them, and `level_68`
/// where Combine looks itself (`--robustFit 1`; `FitterAlgoBase::doFit` adds it to the NLL of the best fit).
fn interval_rise(o: &Options) -> f64 {
    if o.robust_fit {
        level_68()
    } else {
        minuit_level(o)
    }
}

/// Effective profile-likelihood crossing tolerance honoring `--setRobustFitTolerance` and
/// `--setCrossingTolerance` (`CLI-13`).
fn effective_crossing_tol(o: &Options) -> f64 {
    let raw = if o.robust_fit {
        o.robust_fit_tolerance.or(o.crossing_tolerance)
    } else {
        o.crossing_tolerance
    };
    raw.unwrap_or(1e-6).clamp(1e-12, 1e-1)
}

/// Locate the profile-likelihood crossing on one side of `best` (`dir = -1.0` for lower bound,
/// `dir = +1.0` for upper bound) where `f(r) = q(r) - 2*rise` crosses `0.0` from below (`f(best) < 0`).
///
/// Treats non-finite evaluations (`q(r) = NaN` or `+Inf`, e.g. when a negative `--rMin` or wide
/// `--rMax` drives a bin expectation `<= 0`) as infeasible rather than below threshold, bisecting
/// toward the innermost finite point to bracket the true crossing (`REV-04`).
fn solve_profile_crossing_side(
    f: &mut dyn FnMut(f64) -> f64,
    best: f64,
    bound: f64,
    dir: f64,
    step_scale: f64,
    tol: f64,
) -> Result<f64, String> {
    if (dir < 0.0 && best <= bound) || (dir > 0.0 && best >= bound) {
        return Ok(bound);
    }
    let mut inner = best;
    let mut step = (best.abs().max(1.0) * step_scale).max(1e-4);
    for _ in 0..60 {
        let raw_cand = best + dir * step;
        let cand = if bound.is_finite() {
            if dir < 0.0 {
                raw_cand.max(bound)
            } else {
                raw_cand.min(bound)
            }
        } else {
            raw_cand
        };
        let fc = f(cand);
        if fc.is_finite() && fc > 0.0 {
            let (a, b) = if cand < best {
                (cand, best)
            } else {
                (best, cand)
            };
            return brentq(f, a, b, tol, tol, 100);
        }
        if !fc.is_finite() {
            // `cand` lies outside the feasible domain (e.g. negative bin expectation).
            // Bisect `(inner, cand)` to locate either a finite crossing bracket `fm > 0`
            // or the innermost finite feasible boundary.
            let mut good = inner;
            let mut bad = cand;
            let mut finite_above: Option<f64> = None;
            for _ in 0..60 {
                let mid = 0.5 * (good + bad);
                if (mid - good).abs() <= (tol * 0.1).max(1e-13 * good.abs().max(1.0))
                    || mid == good
                    || mid == bad
                {
                    break;
                }
                let fm = f(mid);
                if !fm.is_finite() {
                    bad = mid;
                } else if fm > 0.0 {
                    finite_above = Some(mid);
                    break;
                } else {
                    good = mid;
                }
            }
            if let Some(pos) = finite_above {
                let (a, b) = if pos < good { (pos, good) } else { (good, pos) };
                return brentq(f, a, b, tol, tol, 100);
            }
            return Ok(good);
        }
        if bound.is_finite() && cand == bound {
            return Ok(bound);
        }
        inner = cand;
        step *= 2.0;
    }
    Ok(if bound.is_finite() { bound } else { inner })
}

/// Where the profile likelihood in the primary POI rises by `rise` on either side of its minimum, as distances from
/// `r_hat`, the best fit they are quoted with. Supports both default `r >= 0` and arbitrary bounded/unbounded single
/// redefined POIs (`--redefineSignalPOIs`), honoring `--stepSize`, `--setRobustFitTolerance`, and
/// `--setCrossingTolerance` (`CLI-13`, `REV-04`).
fn r_interval_with_opts(
    model: &Model,
    r_hat: f64,
    rise: f64,
    o: &Options,
) -> Result<(f64, f64), String> {
    let mut p = stats::Profile::new(model)?;
    let best = p.best_r;
    let below = |x: f64| (r_hat - x).max(0.0);
    let above = |x: f64| (x - r_hat).max(0.0);
    let mut f = |r: f64| p.q(r) - 2.0 * rise;
    let tol = effective_crossing_tol(o);
    let step_scale = o.step_size.unwrap_or(0.5).clamp(1e-3, 10.0);
    let (bottom, top) = model.bounds[model.primary_poi()];
    let lo = solve_profile_crossing_side(&mut f, best, bottom, -1.0, step_scale, tol)?;
    let up = solve_profile_crossing_side(&mut f, best, top, 1.0, step_scale, tol)?;
    Ok((below(lo), above(up)))
}

/// The signal strength a dataset is generated at (`-t`): `--expectSignal`, without it the POI of `--setParameters`,
/// and 0 with neither. A value outside the POI's range is moved to the range's nearer end, as RooFit moves the value
/// Combine gives its variable: the dataset is then not the one asked for, and a line says so.
fn generated_signal(model: &Model, o: &Options) -> f64 {
    let set = o
        .set
        .iter()
        .rev()
        .find(|(k, _)| *k == model.poi)
        .map(|(_, v)| *v);
    let asked = o.expect_signal.or(set).unwrap_or(0.0);
    let (lo, top) = model.bounds[model.primary_poi()];
    let r = asked.clamp(lo, top);
    // (an end of the range is a float, and `--expectSignal 0.7` is at the top of `--rMax 0.7`, as it is in Combine,
    // which keeps both as floats)
    if r as f32 != asked as f32 {
        eprintln!(
            "combine: a signal strength of {} is outside {}'s range, {} to {}: the dataset is generated at {} = {}, as Combine's is (--rMax and --setParameterRanges r=lo,hi set the range)",
            // (the float Combine has, as short as it reads back: 20.000002 is outside a range that ends at 20)
            if (asked as f32).abs() < 1e9 {
                (asked as f32).to_string()
            } else {
                format!("{:e}", asked as f32)
            },
            model.poi,
            g(lo, 6),
            g(top, 6),
            model.poi,
            g(r, 6)
        );
    }
    r
}

fn validate_toy_dimensions(
    toy: &ToyDataset,
    model: &Model,
    src_label: &str,
    one_based: usize,
) -> Result<(), String> {
    if toy.n_obs.len() != model.bins.len() {
        return Err(format!(
            "--toysFile {src_label}: toy #{one_based} has {} bins, model expects {}",
            toy.n_obs.len(),
            model.bins.len()
        ));
    }
    if toy.gobs.len() != model.names.len() {
        return Err(format!(
            "--toysFile {src_label}: toy #{one_based} has {} parameters, model expects {}",
            toy.gobs.len(),
            model.names.len()
        ));
    }
    if toy.bb_gobs.len() != model.bins.len() {
        return Err(format!(
            "--toysFile {src_label}: toy #{one_based} has {} BB-lite entries, model expects {}",
            toy.bb_gobs.len(),
            model.bins.len()
        ));
    }
    Ok(())
}

/// Load a single saved toy from `--toysFile` (supporting `.toys.json`, hep-combine ROOT `toys/toy_N`,
/// and real CMS Combine ROOT `toys/toy_N` + `_snapshot`) and select 1-based `--pickToy`.
fn load_replayed_toy(model: &Model, o: &Options, raw_path: &str) -> Result<Model, String> {
    let path = PathBuf::from(raw_path);
    let ensemble = toys::load_toys_for_model(&path, model)?;
    let one_based = o.pick_toy.unwrap_or(1);
    let toy = toys::pick_toy_1based(&ensemble, one_based)?;
    validate_toy_dimensions(toy, model, &path.display().to_string(), one_based)?;
    Ok(toy.to_model(model))
}

/// Build an optional batch of `(ToyDataset, iToy)` pseudo-experiments for `-t N` (`N > 0`) or
/// `--toysFile` multi-toy replay across the six toy-loop methods (`CLI-14`, `CLI-22`).
fn prepare_toy_batch(
    ranged: &Model,
    o: &Options,
) -> Result<Option<Vec<(ToyDataset, i32)>>, String> {
    let supports_toy_loop = matches!(
        o.method.as_str(),
        "AsymptoticLimits"
            | "Significance"
            | "ProfileLikelihood"
            | "FitDiagnostics"
            | "MaxLikelihoodFit"
            | "MultiDimFit"
            | "HybridNew"
            | "FeldmanCousins"
            | "GoodnessOfFit"
    );
    if !supports_toy_loop {
        return Ok(None);
    }

    // Multi-toy replay from `--toysFile` when `-t N` is given without `--pickToy`.
    // For `GoodnessOfFit`, `-t N >= 1` replays the file's toys while keeping the real observed data;
    // for the other toy-loop methods, `-t N > 1` runs the multi-toy loop (`-t 1` runs via `dataset()`).
    if let Some(raw_path) = &o.toys_file {
        let min_toys = if o.method == "GoodnessOfFit" { 1 } else { 2 };
        if o.pick_toy.is_none() && o.toys >= min_toys {
            let path = PathBuf::from(raw_path);
            let ensemble = toys::load_toys_for_model(&path, ranged)?;
            let n = o.toys as usize;
            if ensemble.len() < n {
                return Err(format!(
                    "--toysFile {}: requested -t {n} toys, but file contains only {}",
                    path.display(),
                    ensemble.len()
                ));
            }
            let mut batch = Vec::with_capacity(n);
            for (idx, toy) in ensemble.into_iter().take(n).enumerate() {
                validate_toy_dimensions(&toy, ranged, &path.display().to_string(), idx + 1)?;
                batch.push((toy, idx as i32 + 1));
            }
            return Ok(Some(batch));
        }
        return Ok(None);
    }

    if o.method == "GoodnessOfFit" {
        return Ok(None);
    }

    if o.toys <= 0 {
        return Ok(None);
    }

    // Preserve `CLI-05` guard: `HybridNew` and `FeldmanCousins` with `-t N` require `-T/--toysH`
    // so users never accidentally mistake `-t` for toys-per-point.
    if matches!(o.method.as_str(), "HybridNew" | "FeldmanCousins") && o.toys_h.is_none() {
        return Ok(None);
    }

    let n = o.toys as usize;
    let r = generated_signal(ranged, o);
    let toy_mode = if o.toys_frequentist || o.frequentist {
        ToyMode::Frequentist
    } else if o.toys_no_systematics {
        ToyMode::NoSystematics
    } else {
        ToyMode::PriorPredictive
    };
    let generated = toys::generate_toys_at_pois_with_options(
        ranged,
        n,
        &[(ranged.poi.clone(), r)],
        toy_mode,
        o.seed as u64,
        OtherPoisPolicy::FixAllPois,
        o.bypass_frequentist_fit,
    )?;
    let batch = generated
        .into_iter()
        .enumerate()
        .map(|(idx, toy)| (toy, idx as i32 + 1))
        .collect();
    Ok(Some(batch))
}

/// Package an Asimov dataset (`-t -1`) as a single `ToyDataset` when `--saveToys` is requested.
fn asimov_saved_toy(model: &Model, o: &Options) -> Option<Vec<ToyDataset>> {
    if o.save_toys && o.toys == -1 && o.toys_file.is_none() {
        Some(vec![ToyDataset {
            seed: o.seed as u64,
            index: 0,
            n_obs: model.n_obs.clone(),
            gobs: model.gobs.clone(),
            bb_gobs: model.bb_gobs.clone(),
            signal_strength: generated_signal(model, o),
        }])
    } else {
        None
    }
}

/// The model holding the dataset of the run: the data, a replayed toy (`--toysFile` + `--pickToy`), or with `-t -1`
/// an Asimov dataset at `generated_signal`, made at the parameters' values as they stand, or with `--toysFrequentist`
/// at a fit of the nuisances to the data, whose values the global observables then take and the run starts from
/// (Combine's snapshot holds them); `--bypassFrequentistFit` leaves that fit out, and the observables take the values
/// the nuisances have.
fn dataset(model: &Model, o: &Options) -> Result<Model, String> {
    if let Some(toys_file) = &o.toys_file {
        // Combine ignores `--toysFile` when `-t 0` (no `-t` flag) unless `--pickToy` is explicitly
        // requested, leaving the datacard's observed data untouched (REV-37).
        if o.pick_toy.is_some() || o.toys != 0 {
            return load_replayed_toy(model, o, toys_file);
        }
    }
    match o.toys {
        0 => Ok(model.clone()),
        -1 => {
            let r = generated_signal(model, o);
            if !o.toys_frequentist || o.bypass_frequentist_fit {
                let at = model.with_value(&model.initial, &model.poi, r)?;
                // --toysFrequentist without its fit: the global observables still move to the nuisances' values,
                // which are the card's (a gmN parameter starts at N + 1, and its observable goes there from N)
                let gobs = o.toys_frequentist.then(|| {
                    let mut gobs = model.gobs.clone();
                    for k in model
                        .constraints
                        .iter()
                        .map(|c| c.index)
                        .chain(model.poisson.iter().copied())
                    {
                        if !model.is_constraint_ignored(k) {
                            gobs[k] = model.initial[k]
                                .clamp(model.gobs_bounds[k].0, model.gobs_bounds[k].1);
                        }
                    }
                    for ex in &model.exotic_constraints {
                        let k = ex.param_idx();
                        if !model.is_constraint_ignored(k) {
                            if let Some(g_val) =
                                ex.asimov_gobs_for_param(model.initial[k], model.gobs_bounds[k])
                            {
                                gobs[k] = g_val;
                            }
                        }
                    }
                    gobs
                });
                return Ok(model.with_data(Some(model.bin_yields(&at, true)), gobs, None));
            }
            let (mut asimov, fitted) = stats::asimov_fitted(model, r)?;
            check_fit_quality("Asimov frequentist fit", &fitted, Some(model), false)?;
            for k in 0..asimov.names.len() {
                if !asimov.pois.contains(&k) {
                    asimov.initial[k] = fitted.point[k];
                }
            }
            Ok(asimov)
        }
        _ => Err(format!(
            "{} with -t {}: not supported yet",
            o.method, o.toys
        )),
    }
}

/// Run a `combine` command line; returns the exit code.
pub fn run(args: &[String]) -> Result<u8, String> {
    let mut o = parse(args)?;
    if o.list_quirks {
        print!("{}", quirks::format_registry_table());
        return Ok(0);
    }
    if o.help {
        let method_opt = o.method_given.then_some(o.method.as_str());
        print!(
            "{}",
            quirks::format_combine_help(method_opt, COMBINE_OPTIONS)
        );
        return Ok(0);
    }
    preamble(&o);
    const METHODS: [&str; 14] = [
        "AsymptoticLimits",
        "Significance",
        "ProfileLikelihood",
        "FitDiagnostics",
        "MaxLikelihoodFit",
        "MultiDimFit",
        "GoodnessOfFit",
        "HybridNew",
        "FeldmanCousins",
        "GenerateOnly",
        "BayesianSimple",
        "BayesianToyMC",
        "MarkovChainMC",
        "ChannelCompatibilityCheck",
    ];
    if !METHODS.contains(&o.method.as_str()) {
        return Err(format!("-M {}: not supported yet", o.method));
    }
    let grid_only_ok = (o.method == "AsymptoticLimits"
        && (o.get_limit_from_grid_flag || !o.get_limit_from_grid.is_empty()))
        || (o.method == "HybridNew" && (o.read_hybrid_results || !o.grid_files.is_empty()));
    // Combine's stops, in its order: a line without a datacard, the names of its minimisers, what its method does
    // not have. Then what Combine reads and this tool refuses
    if o.card.is_empty() && !grid_only_ok {
        return Err("no datacard: combine -M <method> card.txt".into());
    }
    if let Some(said) = &o.unknown_minimizer {
        return Err(said.clone());
    }
    if let Some(said) = unknown_to_the_method(&o) {
        return Err(said);
    }
    if let Some(what) = &o.refused {
        return Err(what.clone());
    }
    for warn in &o.rtd_warnings {
        eprintln!("{warn}");
    }
    if !o.ignored_tuning_options.is_empty() {
        eprintln!(
            "combine: note: ignored Combine tuning/minimizer option(s) with no effect in hep-combine (fits run to full precision): {}",
            o.ignored_tuning_options.join(", ")
        );
    }

    // Pure grid interpolation runs (no datacard required)
    if o.card.is_empty() && grid_only_ok {
        match o.method.as_str() {
            "AsymptoticLimits" => limits::asymptotic_from_grid(&o, None)?,
            "HybridNew" => toys_gof::hybrid_new_from_grid(&o, None)?,
            _ => unreachable!(),
        }
        return Ok(0);
    }

    let mut unique_redefined = Vec::new();
    for item in &o.redefine_signal_pois {
        for raw in item.split(',') {
            let name = raw.trim();
            if !name.is_empty() && !unique_redefined.iter().any(|p| p == name) {
                unique_redefined.push(name.to_string());
            }
        }
    }

    let input_kind = classify_input(&o);
    if matches!(
        input_kind,
        InputKind::Workspace | InputKind::ParametricDatacard
    ) {
        run_wave3_combine(&o, input_kind, &unique_redefined)?;
        return Ok(0);
    }

    let (card_path, snapshot, raw_card, card, model) = match input_kind {
        InputKind::BinnedJson(json_kind) => {
            let (resolved_path, snap) = if o.snapshot_file.is_some() || !o.snapshot_name.is_empty()
            {
                resolve_snapshot_and_card(&o)?
            } else {
                (o.card.clone(), None)
            };
            if let Some(s) = &snap {
                o.snapshot_loaded = true;
                if !o.override_snapshot_mass {
                    if let Some(sm) = s.mass {
                        o.mass = sm as f32;
                    }
                }
            }
            let text = std::fs::read_to_string(&resolved_path)
                .map_err(|e| format!("{resolved_path}: {e}"))?;
            let model = match json_kind {
                BinnedJsonKind::Pyhf => {
                    let (m, warnings) = hs3::import_pyhf_json_with_warnings(&text)?;
                    for w in warnings {
                        eprintln!("combine: warning (pyhf import): {w}");
                    }
                    m
                }
                BinnedJsonKind::BinnedHs3 => hs3::import_model_from_hs3_json(&text)?,
            };
            (resolved_path, snap, None, None, model)
        }
        InputKind::Binned => {
            let (card_path, snapshot) = resolve_snapshot_and_card(&o)?;
            if let Some(snap) = &snapshot {
                o.snapshot_loaded = true;
                if !o.override_snapshot_mass {
                    if let Some(sm) = snap.mass {
                        o.mass = sm as f32;
                    }
                }
            }
            let (raw_card, card, model) =
                load_card_with_keywords(&card_path, &mass_text(&o), &o.keyword_values)?;
            (card_path, snapshot, Some(raw_card), Some(card), model)
        }
        InputKind::Workspace | InputKind::ParametricDatacard => unreachable!(),
    };

    let fits = matches!(
        o.method.as_str(),
        "FitDiagnostics" | "MaxLikelihoodFit" | "MultiDimFit"
    );
    let fitted_asimov =
        o.toys == -1 && o.toys_frequentist && !o.bypass_frequentist_fit && o.toys_file.is_none();
    let has_custom_model = o.physics_model.is_some()
        || o.physics_model_file.is_some()
        || !o.physics_options.is_empty()
        || card.is_none();
    // Combine sets --rMin before --rMax, and RooFit takes a lower end above the upper end of the time for that upper
    // end: `--rMin 30 --rMax 40` is the range 20 to 40 (and `--rMin 20 --rMax 30` the one asked for)
    if unique_redefined.is_empty() && !has_custom_model && !o.snapshot_loaded {
        let made = model.r_max.unwrap_or(20.0);
        if let Some(low) = o.r_min.filter(|low| *low > made) {
            return Err(format!(
                "--rMin {low}: above the top of r's range when Combine sets it, {made} (--rMax comes after): Combine's range then starts at {made}. --setParameterRanges r={low},<top> gives the range, and --setParameters r=<value> a start in it",
                low = g(low, 6)
            ));
        }
    }
    // Combine makes the dataset before the method runs, with the nuisances in the ranges they are made with; the
    // fits of FitDiagnostics and MultiDimFit then take the ranges away. The goodness of fit draws its own toys
    let ranged = prepared(card.as_ref(), &model, &o, snapshot.as_ref(), false)?;
    validate_model_bounds(&ranged)?;
    let (lo, hi) = ranged.bounds[ranged.primary_poi()];
    if lo == hi {
        return Err(format!(
            "{}'s range holds one value, {}: there is nothing to fit or to scan",
            ranged.poi,
            g(lo, 6)
        ));
    }
    // r from above 0: where a scan starts. A fit of r, and a dataset, with its range away from 0 are not Combine's
    // anywhere else yet (except Wave 2/4 methods that naturally take arbitrary positive rMin).
    let allow_pos_rmin = matches!(
        o.method.as_str(),
        "HybridNew"
            | "FeldmanCousins"
            | "GenerateOnly"
            | "BayesianSimple"
            | "BayesianToyMC"
            | "MarkovChainMC"
            | "ChannelCompatibilityCheck"
    ) || o.signal_for_significance_given
        || (o.method == "MultiDimFit"
            && matches!(
                o.algo.as_str(),
                "grid" | "cross" | "contour2d" | "random" | "fixed" | "fromfile"
            ));
    if unique_redefined.is_empty()
        && !has_custom_model
        && !o.snapshot_loaded
        && lo > 0.0
        && !allow_pos_rmin
    {
        return Err(format!(
            "a range of r from above 0 ({} to {}): not supported yet, but for the grid of MultiDimFit",
            g(lo, 6),
            g(hi, 6)
        ));
    }
    if !fits || fitted_asimov {
        stranded(&ranged)?;
    }
    let toy_batch = prepare_toy_batch(&ranged, &o)?;
    let keep_ranged = toy_batch.is_some()
        || (matches!(
            o.method.as_str(),
            "GoodnessOfFit" | "GenerateOnly" | "HybridNew" | "FeldmanCousins" | "BayesianToyMC"
        ) && o.toys_file.is_none()
            && o.toys != -1);
    let mut data = if keep_ranged {
        ranged
    } else {
        dataset(&ranged, &o)?
    };
    let model = if fits {
        apply_fit_bounds(&mut data, &o)?;
        stranded(&data)?;
        data
    } else {
        data
    };
    match o.method.as_str() {
        "AsymptoticLimits" => limits::asymptotic(&model, &o, &card_path, toy_batch.as_deref())?,
        "Significance" | "ProfileLikelihood" => {
            limits::significance(&model, &o, &card_path, toy_batch.as_deref())?
        }
        "FitDiagnostics" | "MaxLikelihoodFit" => diagnostics::fit_diagnostics(
            &model,
            raw_card.as_ref(),
            &o,
            &card_path,
            toy_batch.as_deref(),
        )?,
        "MultiDimFit" => multidim::multidimfit(&model, &o, &card_path, toy_batch.as_deref())?,
        "HybridNew" => toys_gof::hybrid_new(&model, &o, &card_path, toy_batch.as_deref())?,
        "FeldmanCousins" => {
            toys_gof::feldman_cousins(&model, &o, &card_path, toy_batch.as_deref())?
        }
        "GenerateOnly" => toys_gof::generate_only(&model, &o, &card_path)?,
        "BayesianSimple" => wave4::bayesian_simple_method(&model, &o, &card_path)?,
        "BayesianToyMC" => wave4::bayesian_toy_mc_method(&model, &o, &card_path)?,
        "MarkovChainMC" => wave4::markov_chain_mc_method(&model, &o, &card_path)?,
        "ChannelCompatibilityCheck" => {
            wave4::channel_compatibility_check_method(&model, &o, &card_path)?
        }
        _ => toys_gof::goodness_of_fit(&model, &o, &card_path, toy_batch.as_deref())?,
    }
    Ok(0)
}

/// Run a `combine` command line from any slice of string-like arguments; returns the exit code.
pub fn run_with_args<S: AsRef<str>>(args: &[S]) -> Result<u8, String> {
    let owned: Vec<String> = args.iter().map(|s| s.as_ref().to_string()).collect();
    run(&owned)
}

/// Run a `combine` command line; returns the exit code.
pub fn main(args: &[String]) -> Result<u8, String> {
    run(args)
}
