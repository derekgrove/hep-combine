//! The covariance and the best values of the parameters given that some of them are frozen: the exact Gaussian
//! conditional (the documentation of [`super`] has the formulas).

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector};

use crate::diagnostics::bb_conditional_variance;
use crate::model::Model;
use crate::selector::{all_params, resolve_selector, split_top_level, ParamRef, SelectorScope};

/// The parameters that are frozen, by index, and the value they are frozen at (`None`: where they are).
type Targets = BTreeMap<usize, Option<f64>>;

/// What the frozen parameter specifications name: parameters of the model (`Model::names`), and the MC-statistical
/// parameters of bins (`Model::bb_names`).
struct Frozen {
    params: Targets,
    bins: Targets,
}

/// Split `"selector"` or `"selector=value"`, but not inside the braces of `rgx{...}` or `var{...}`.
fn parse_frozen_spec(spec: &str) -> Result<(&str, Option<f64>), String> {
    let parts = split_top_level(spec, '=')?;
    let (name, values) = parts.split_first().ok_or("empty frozen parameter")?;
    let name = name.trim();
    if values.is_empty() {
        return Ok((name, None));
    }
    if name.is_empty() {
        return Err(format!("missing parameter selector before '=' in '{spec}'"));
    }
    let value: Option<f64> = match values {
        [value] => value.trim().parse().ok(),
        _ => None,
    };
    let value = value.ok_or_else(|| format!("invalid frozen parameter value in '{spec}'"))?;
    if !value.is_finite() {
        return Err(format!("non-finite frozen parameter value in '{spec}'"));
    }
    Ok((name, Some(value)))
}

/// Expand comma-separated / regex / wildcard / keyword freeze selectors (`rgx{...}`, `var{...}`,
/// `all`, `allConstrainedNuisances`, `prop_bin*`, literal names, and optional `=value` targets)
/// via [`crate::selector`] (`EXT-43.2`).
fn resolve_frozen_specs(model: &Model, specs: &[String]) -> Result<Frozen, String> {
    let mut frozen = Frozen {
        params: BTreeMap::new(),
        bins: BTreeMap::new(),
    };
    for spec in specs {
        for token in split_top_level(spec, ',')? {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let (selector, value) = parse_frozen_spec(token)?;
            let is_braced = selector.starts_with("rgx{") || selector.starts_with("var{");
            let matched = if !is_braced && selector.contains(['*', '?']) {
                let mut all = all_params(model);
                all.retain(|p| crate::datacard::matches(selector, p.name(model)));
                all
            } else {
                resolve_selector(model, selector, SelectorScope::Nuisances).map_err(|e| match e
                    .strip_prefix("unknown parameter ")
                {
                    Some(rest) => format!("unknown frozen parameter {rest}"),
                    None => e,
                })?
            };
            for param in matched {
                match param {
                    ParamRef::Param(k) => frozen.params.insert(k, value),
                    ParamRef::BbBin(b) => frozen.bins.insert(b, value),
                };
            }
        }
    }
    Ok(frozen)
}

/// Compute the Moore-Penrose pseudoinverse of a symmetric matrix `m`, keeping eigenvalues above
/// `1e-12 * max_ev`. Handles rank-deficient and all-zero blocks cleanly.
fn symmetric_pinv(m: &DMatrix<f64>) -> DMatrix<f64> {
    let eigen = ((m + m.transpose()) * 0.5).symmetric_eigen();
    let largest = eigen.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let mut inverse = DMatrix::zeros(m.nrows(), m.ncols());
    for (v, &eigenvalue) in eigen.eigenvectors.column_iter().zip(&eigen.eigenvalues) {
        if largest > 0.0 && eigenvalue > 1e-12 * largest {
            inverse += (v * v.transpose()) * (1.0 / eigenvalue);
        }
    }
    inverse
}

/// Project a symmetric matrix onto the positive semi-definite cone when tiny negative eigenvalues
/// appear from floating-point roundoff.
fn psd_symmetrize(m: &DMatrix<f64>) -> DMatrix<f64> {
    let symmetric = (m + m.transpose()) * 0.5;
    let eigen = symmetric.clone().symmetric_eigen();
    if eigen.eigenvalues.iter().all(|v| *v >= 0.0) {
        return symmetric;
    }
    let mut out = DMatrix::zeros(m.nrows(), m.ncols());
    for (v, &eigenvalue) in eigen.eigenvectors.column_iter().zip(&eigen.eigenvalues) {
        if eigenvalue > 0.0 {
            out += (v * v.transpose()) * eigenvalue;
        }
    }
    (&out + out.transpose()) * 0.5
}

/// Some Gaussian variables given the values of others.
struct Conditional {
    /// How much the mean of each free variable (row) shifts per shift of each frozen one (column).
    gain: DMatrix<f64>,
    /// The covariance of the free variables.
    cov: DMatrix<f64>,
}

impl Conditional {
    fn new(cov: &DMatrix<f64>, free: &[usize], frozen: &[usize]) -> Self {
        let cov = (cov + cov.transpose()) * 0.5;
        let block = |rows: &[usize], columns: &[usize]| {
            DMatrix::from_fn(rows.len(), columns.len(), |r, c| cov[(rows[r], columns[c])])
        };
        let between = block(free, frozen);
        let gain = &between * symmetric_pinv(&block(frozen, frozen));
        Conditional {
            cov: psd_symmetrize(&(block(free, free) - &gain * between.transpose())),
            gain,
        }
    }

    /// The covariance as one of `n` variables, zero but for the free ones.
    fn among(&self, n: usize, free: &[usize]) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(n, n);
        for (r, &i) in free.iter().enumerate() {
            for (c, &k) in free.iter().enumerate() {
                out[(i, k)] = self.cov[(r, c)];
            }
        }
        out
    }
}

/// Exact Schur-complement conditional covariance given frozen index set `frozen`:
///
/// $$\Sigma_{A \mid B} = \Sigma_{AA} - \Sigma_{AB} \Sigma_{BB}^{+} \Sigma_{BA}$$
///
/// Frozen rows and columns (`B`) are zeroed in the returned `n x n` matrix, and the remaining
/// block (`A`) holds the exact conditional covariance (with symmetrized Moore-Penrose pseudoinverse
/// on $\Sigma_{BB}$ so singular or zero-variance frozen blocks stay stable).
pub fn schur_complement(cov: &DMatrix<f64>, frozen: &[usize]) -> Result<DMatrix<f64>, String> {
    let n = cov.nrows();
    if n != cov.ncols() {
        return Err(format!(
            "schur_complement: covariance must be square, got {n}x{}",
            cov.ncols()
        ));
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(
            "schur_complement: covariance contains non-finite entries (Hessian not positive definite)"
                .into(),
        );
    }
    let mut frozen = frozen.to_vec();
    frozen.sort_unstable();
    frozen.dedup();
    if let Some(bad) = frozen.iter().find(|&&i| i >= n) {
        return Err(format!(
            "schur_complement: frozen index {bad} out of bounds for {n}x{n} covariance"
        ));
    }
    let free: Vec<usize> = (0..n).filter(|i| !frozen.contains(i)).collect();
    if frozen.is_empty() {
        Ok(cov.clone())
    } else if free.is_empty() {
        Ok(DMatrix::zeros(n, n))
    } else {
        Ok(Conditional::new(cov, &free, &frozen).among(n, &free))
    }
}

fn check_shape(
    function: &str,
    what: &str,
    model: &Model,
    cov: &DMatrix<f64>,
) -> Result<(), String> {
    let n = model.names.len();
    if cov.shape() == (n, n) {
        return Ok(());
    }
    Err(format!(
        "{function}: expected {n}x{n} {what}, got {}x{}",
        cov.nrows(),
        cov.ncols()
    ))
}

/// Condition a full-model parameter covariance matrix on `frozen_params` (`"name"`, `"name=val"`,
/// `rgx{...}`, `var{...}`, `all`, `allConstrainedNuisances`, `prop_bin*`, or comma-separated lists)
/// via exact Schur-complement conditioning ([`schur_complement`]).
pub fn condition_covariance(
    model: &Model,
    cov: &DMatrix<f64>,
    frozen_params: &[String],
) -> Result<DMatrix<f64>, String> {
    check_shape("condition_covariance", "matrix for model", model, cov)?;
    let frozen = resolve_frozen_specs(model, frozen_params)?;
    let indices: Vec<usize> = frozen.params.into_keys().collect();
    schur_complement(cov, &indices)
}

/// Condition both the parameter vector `point` and covariance `cov` on `frozen_params`:
///
/// - `"name"` (or a selector such as `rgx{...}`, `var{...}`, `allConstrainedNuisances`, comma-separated
///   lists) freezes matched parameters at their current `point` value and conditions `cov` via
///   [`schur_complement`].
/// - `"name=value"` freezes matched parameters at `value` (clamped to `model.bounds`), shifts the
///   remaining free parameters to the exact Gaussian conditional mean
///   $\mu_{A \mid B} = \hat\theta_A + \Sigma_{AB} \Sigma_{BB}^{+} (v_B - \hat\theta_B)$
///   (clamped to `model.bounds`), and conditions `cov` via [`schur_complement`].
pub fn condition_covariance_and_point(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    frozen_params: &[String],
) -> Result<(Vec<f64>, DMatrix<f64>), String> {
    let function = "condition_covariance_and_point";
    if point.len() != model.names.len() {
        return Err(format!(
            "{function}: expected {} parameter values, got {}",
            model.names.len(),
            point.len()
        ));
    }
    check_shape(function, "covariance", model, cov)?;
    if frozen_params.is_empty() {
        return Ok((point.to_vec(), cov.clone()));
    }
    let frozen = resolve_frozen_specs(model, frozen_params)?;
    if point.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "{function}: parameter point contains non-finite entries"
        ));
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "{function}: covariance contains non-finite entries (Hessian not positive definite)"
        ));
    }
    Ok(condition(model, point, cov, &frozen.params, &[]))
}

/// A bin's MC-statistical parameter that gets frozen after the fit.
struct FrozenBin {
    bin: usize,
    /// Its best value, and its variance at fixed other parameters.
    value: f64,
    variance: f64,
    target: Option<f64>,
}

/// The parameters and their covariance given the frozen ones and the frozen bins' MC-statistical parameters.
fn condition(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    params: &Targets,
    bins: &[FrozenBin],
) -> (Vec<f64>, DMatrix<f64>) {
    let n = model.names.len();
    if params.is_empty() && bins.is_empty() {
        return (point.to_vec(), cov.clone());
    }
    let mut new_point = point.to_vec();
    let mut shifts = Vec::with_capacity(params.len() + bins.len());
    for (&k, target) in params {
        let (lo, hi) = model.bounds[k];
        new_point[k] = target.map_or(point[k], |target| target.clamp(lo, hi));
        shifts.push(new_point[k] - point[k]);
    }
    for bin in bins {
        let (lo, hi) = model.bb_effective_bounds(bin.bin);
        let shift = |target: f64| target.clamp(lo, hi) - bin.value;
        shifts.push(bin.target.map_or(0.0, shift));
    }
    let free: Vec<usize> = (0..n).filter(|k| !params.contains_key(k)).collect();
    if free.is_empty() {
        return (new_point, DMatrix::zeros(n, n));
    }
    let frozen: Vec<usize> = params.keys().copied().chain(n..n + bins.len()).collect();
    let given = if bins.is_empty() {
        Conditional::new(cov, &free, &frozen)
    } else {
        Conditional::new(&joint_covariance(model, point, cov, bins), &free, &frozen)
    };
    if shifts.iter().any(|shift| *shift != 0.0) {
        let moved = &given.gain * DVector::from_vec(shifts);
        for (&k, by) in free.iter().zip(&moved) {
            let (lo, hi) = model.bounds[k];
            new_point[k] = (point[k] + by).clamp(lo, hi);
        }
    }
    (new_point, given.among(n, &free))
}

/// The covariance of the parameters followed by the MC-statistical parameters of `bins`. Each of these follows the
/// parameters (its best value is a function of them) and has a variance of its own.
fn joint_covariance(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    bins: &[FrozenBin],
) -> DMatrix<f64> {
    let n = model.names.len();
    let cov = (cov + cov.transpose()) * 0.5;
    let indices: Vec<usize> = bins.iter().map(|bin| bin.bin).collect();
    let slopes = mc_stat_jacobian(model, point, &cov, &indices);
    let between = &cov * slopes.transpose();
    let mut of_bins = &slopes * &between;
    for (r, bin) in bins.iter().enumerate() {
        of_bins[(r, r)] += bin.variance;
    }
    let mut joint = DMatrix::zeros(n + bins.len(), n + bins.len());
    joint.view_mut((0, 0), (n, n)).copy_from(&cov);
    joint.view_mut((0, n), between.shape()).copy_from(&between);
    let between = between.transpose();
    joint.view_mut((n, 0), between.shape()).copy_from(&between);
    joint.view_mut((n, n), of_bins.shape()).copy_from(&of_bins);
    joint
}

/// The derivatives of the best MC-statistical parameters of `bins` (rows) with respect to the parameters that have a
/// variance (`PROP-03`).
fn mc_stat_jacobian(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    bins: &[usize],
) -> DMatrix<f64> {
    let yields = model.sparse_yield_jacobian(point);
    let is_active = |k: usize| {
        let (lo, hi) = model.bounds[k];
        cov[(k, k)].is_finite() && cov[(k, k)] > 0.0 && lo < hi
    };
    let mut jacobian = DMatrix::zeros(bins.len(), model.names.len());
    for (r, &b) in bins.iter().enumerate() {
        let of_bin = model.bb_bin_sensitivity(b, yields.nu_b[b], yields.t_b[b], false);
        for (slope, by) in [
            (of_bin.dx_dv, &yields.bin_dv[b]),
            (of_bin.dx_dt, &yields.bin_dt[b]),
        ] {
            if slope != 0.0 {
                for &(k, by) in by.iter().filter(|(k, _)| is_active(*k)) {
                    jacobian[(r, k)] += slope * by;
                }
            }
        }
    }
    jacobian
}

/// A stage's parameters and covariance given the frozen parameters, and the model with the frozen bins, if any.
pub(super) struct ConditionedStage {
    pub model: Option<Model>,
    pub point: Vec<f64>,
    pub cov: DMatrix<f64>,
}

/// Condition `model`, `point`, and `cov` on both regular parameters and merged Barlow–Beeston-lite
/// bin parameters (`prop_bin*`). Post-fit, builds the exact joint `(theta, x_bb)` Schur covariance
/// before conditioning so freezing a BB-lite bin narrows correlated nuisances identically to a refit.
pub(super) fn condition_stage(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    prefit: bool,
    frozen_params: &[String],
) -> Result<ConditionedStage, String> {
    let frozen = resolve_frozen_specs(model, frozen_params)?;
    // where each bin's parameter is without its target, and what freezing it does to the others
    let mut value_of = model.bb_gobs.clone();
    let mut moving = Vec::new();
    if !prefit && !frozen.bins.is_empty() {
        let bin_yields = model.bin_yields(point, true);
        let (best, mc_error) = model.bb_profile(&model.cell_coeffs(point), &bin_yields);
        for (&bin, &target) in frozen.bins.iter().filter(|(&b, _)| !model.channel_mask[b]) {
            value_of[bin] = best[bin];
            if model.bb[bin] && model.bb_frozen[bin].is_none() {
                let (nu, t) = (bin_yields[bin], mc_error[bin]);
                moving.push(FrozenBin {
                    bin,
                    value: best[bin],
                    variance: bb_conditional_variance(model, bin, nu, t, false, 1.0),
                    target,
                });
            }
        }
    }
    let (point, cov) = condition(model, point, cov, &frozen.params, &moving);
    let model = (!frozen.bins.is_empty()).then(|| {
        let mut model = model.clone();
        for (&bin, target) in &frozen.bins {
            let (lo, hi) = model.bb_effective_bounds(bin);
            model.bb_frozen[bin] = Some(target.unwrap_or(value_of[bin]).clamp(lo, hi));
        }
        model
    });
    Ok(ConditionedStage { model, point, cov })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::full_covariance;
    use crate::fit::fit;
    use crate::model::McStatModel;

    #[test]
    fn exact_bb_pull_jacobian_matches_central_fd_gaussian_and_gamma() {
        let (_card, base_model) = crate::load("examples/quick_demo/card.txt", "125", &crate::quiet)
            .expect("load quick_demo");
        for mc_mode in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
            let mut model = base_model.clone();
            model.mc_stat_model = mc_mode;
            let res = fit(&model, &[], None, &crate::quiet).expect("fit quick_demo");
            assert!(res.converged);
            let cov = full_covariance(&model, &res);
            let sym = (&cov + cov.transpose()) * 0.5;
            let active_bb: Vec<usize> = (0..model.bins.len())
                .filter(|&b| model.bb[b] && model.bb_frozen[b].is_none() && !model.channel_mask[b])
                .collect();
            assert!(!active_bb.is_empty(), "quick_demo must have active BB bins");

            let exact = mc_stat_jacobian(&model, &res.point, &sym, &active_bb);

            let n = model.names.len();
            let mut p_work = res.point.clone();
            let mut max_err = 0.0_f64;
            let mut worst_info = String::new();
            let mut max_nonzero = 0.0_f64;
            for k in 0..n {
                if sym[(k, k)] <= 0.0 || !sym[(k, k)].is_finite() {
                    for r in 0..active_bb.len() {
                        assert_eq!(exact[(r, k)], 0.0);
                    }
                    continue;
                }
                let (lo, hi) = model.bounds[k];
                let step = 1e-4 * res.point[k].abs().max(1.0);
                let x_at = |val: f64, buf: &mut Vec<f64>| {
                    buf[k] = val;
                    let x = model
                        .bb_profile(&model.cell_coeffs(buf), &model.bin_yields(buf, true))
                        .0;
                    buf[k] = res.point[k];
                    x
                };
                // Use 4th-order central FD when `±2*step` lies inside bounds (eliminates both
                // O(h^2) truncation and O(eps/h) cancellation), falling back to 2-point central FD.
                let fd_col: Vec<f64> =
                    if res.point[k] + 2.0 * step <= hi && res.point[k] - 2.0 * step >= lo {
                        let xp1 = x_at(res.point[k] + step, &mut p_work);
                        let xm1 = x_at(res.point[k] - step, &mut p_work);
                        let xp2 = x_at(res.point[k] + 2.0 * step, &mut p_work);
                        let xm2 = x_at(res.point[k] - 2.0 * step, &mut p_work);
                        active_bb
                            .iter()
                            .map(|&b| (8.0 * (xp1[b] - xm1[b]) - (xp2[b] - xm2[b])) / (12.0 * step))
                            .collect()
                    } else {
                        let hi_pt = (res.point[k] + step).min(hi);
                        let lo_pt = (res.point[k] - step).max(lo);
                        let denom = hi_pt - lo_pt;
                        if denom <= 0.0 {
                            continue;
                        }
                        let x_hi = x_at(hi_pt, &mut p_work);
                        let x_lo = x_at(lo_pt, &mut p_work);
                        active_bb
                            .iter()
                            .map(|&b| (x_hi[b] - x_lo[b]) / denom)
                            .collect()
                    };
                for (r, &b) in active_bb.iter().enumerate() {
                    let fd = fd_col[r];
                    let diff = (exact[(r, k)] - fd).abs();
                    if diff > max_err {
                        max_err = diff;
                        worst_info = format!(
                            "bin={} param={} exact={:.12e} fd={:.12e} diff={:.3e}",
                            model.bins[b],
                            model.names[k],
                            exact[(r, k)],
                            fd,
                            diff
                        );
                    }
                    max_nonzero = max_nonzero.max(exact[(r, k)].abs());
                }
            }
            assert!(
                max_nonzero > 1e-3,
                "expected non-trivial BB pull Jacobian entries for {mc_mode:?}"
            );
            assert!(
                max_err < 1e-10,
                "exact BB pull Jacobian vs central FD max_err={max_err:.3e} >= 1e-10 for {mc_mode:?} ({worst_info})"
            );
        }
    }
}
