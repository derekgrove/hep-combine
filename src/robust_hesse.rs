//! Combine's `--robustHesse`: the Hessian from finite differences of the NLL itself, with a step of its own for every
//! parameter, chosen so that moving it alone raises the NLL by about 0.1 (RobustHesse.cc). Such a step is about 0.45
//! conditional standard deviations, so on a likelihood that is not quadratic this is an average curvature over that
//! range, and the errors differ from the exact local ones (`fit`'s). Combine makes 2n² evaluations one after another;
//! here they run in parallel.
//!
//! The parameters are Combine's: those the fit floats and, with `autoMCStats`, each bin's Barlow-Beeston-lite
//! parameter (using `Model::bb_effective_bounds`, which is unbounded under Combine's default `OPTIMIZE_BOUNDS=1`
//! and `[-7, 7]` under `OPTIMIZE_BOUNDS=0`). Combine profiles those in closed form while it minimises and switches
//! that off once the fit is done (`CascadeMinimizer`), so its RobustHesse finds them among the floating parameters
//! (`>> Found N floating parameters` counts them) and steps each one with the others held. Stepping only the fitted
//! parameters over a likelihood profiled in the per-bin ones is the same thing on a parabola and nowhere else: the
//! profiled likelihood rises more slowly, a rise of 0.1 is reached further out, and the finite differences average
//! the curvature over another range. On a 148-bin control-region card with two almost degenerate scale factors
//! (correlation -0.976) that was 4% in their errors (0.806 and 0.924 against Combine's 0.772 and 0.887).
//!
//! Because `NLL(theta, x) = C(theta) + sum_j l_j(V_j(theta), T_j(theta), x_j)` is strictly additive across bins,
//! [`apply`] computes the exact same full-space Hessian without O(n * bins) full NLL evaluations: fitted stencils
//! and fitted-fitted pairs reuse thread-local `NllScratch` (O(n²) full NLL evaluations), while per-bin stencils,
//! diagonals, and fitted-bin off-diagonals evaluate only bin `j`'s scalar term from the `(V_j, T_j)` captured during
//! the fitted single-parameter pass. When the diagonal per-bin block and Schur complement satisfy a rigorous
//! lower bound guaranteeing every eigenvalue of the full Hessian exceeds `1e-12 * max(||H||_F, 1)`, the fitted block
//! of the inverse is the Schur inverse directly; otherwise the full `(n + bins) x (n + bins)` matrix is assembled
//! and pruned with Combine's 20-step eigenvector loop.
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

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::fit::FitResult;
use crate::model::{McStatModel, Model, NllScratch};

mod differences;
mod result;

use differences::{FirstDifferences, Stencil, Surface, Variables};
pub use result::{load_robust_hesse_json, save_robust_hesse_json, RobustHesseResult};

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

/// Convert a covariance diagonal entry to a standard error without silently clamping `NaN` or
/// negative variances to `0.0` (`ARCH-05`).
fn variance_to_error(v: f64) -> f64 {
    if v.is_finite() && v >= 0.0 {
        v.sqrt()
    } else {
        f64::NAN
    }
}

fn errors_of(covariance: &DMatrix<f64>) -> Vec<f64> {
    let variances = covariance.diagonal();
    variances.iter().map(|v| variance_to_error(*v)).collect()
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
    let at_minimum = nll(x);
    if !at_minimum.is_finite() {
        return RobustHesse {
            covariance: DMatrix::from_element(n, n, f64::NAN),
            errors: vec![f64::NAN; n],
            evaluations: 1,
            removed: Vec::new(),
        };
    }
    let surface = Function { nll, x, at_minimum };
    let mut variables = Variables::new(&surface, x, start, bounds);
    let singles = variables.first_differences(&surface, |_| ());
    let hessian = variables.hessian(&surface, &singles, separate);
    let covariance = differences::prune_and_invert(&hessian, &mut variables, n, protected);
    RobustHesse {
        errors: errors_of(&covariance),
        covariance,
        evaluations: variables.evaluations,
        removed: variables.removed,
    }
}

/// Any function of its variables.
struct Function<'a> {
    nll: &'a (dyn Fn(&[f64]) -> f64 + Sync),
    x: &'a [f64],
    at_minimum: f64,
}

impl Surface for Function<'_> {
    type Buffers = Vec<f64>;

    fn buffers(&self) -> Vec<f64> {
        self.x.to_vec()
    }

    fn rise(&self, point: &mut Vec<f64>, moves: &[(usize, f64)]) -> f64 {
        for &(i, value) in moves {
            point[i] = value;
        }
        let rise = (self.nll)(point) - self.at_minimum;
        for &(i, _) in moves {
            point[i] = self.x[i];
        }
        rise
    }
}

/// The NLL of a model as a function of some of its parameters.
struct ModelNll<'a> {
    model: &'a Model,
    /// All parameters at the minimum.
    point: &'a [f64],
    at_minimum: f64,
    /// The parameters of the model that are variables here.
    parameters: &'a [usize],
}

impl Surface for ModelNll<'_> {
    type Buffers = (NllScratch, Vec<f64>);

    fn buffers(&self) -> Self::Buffers {
        (NllScratch::for_model(self.model), self.point.to_vec())
    }

    fn rise(&self, (scratch, point): &mut Self::Buffers, moves: &[(usize, f64)]) -> f64 {
        for &(i, value) in moves {
            point[self.parameters[i]] = value;
        }
        let rise = self.model.nll_with_scratch(point, scratch) - self.at_minimum;
        for &(i, _) in moves {
            let k = self.parameters[i];
            point[k] = self.point[k];
        }
        rise
    }
}

/// The part of the NLL (`GaussianBbLite`) that depends on the MC-statistical parameter of one bin.
#[derive(Clone, Copy)]
struct BinTerm {
    /// The expected yield, and its MC-statistical error.
    expected: f64,
    mc_error: f64,
    observed: f64,
    /// The global observable of the parameter.
    global: f64,
    /// The best value of the parameter.
    best: f64,
}

impl BinTerm {
    /// As `Model::eval_bb_bins_scalar_into` has it for `saturated = false`.
    #[inline]
    fn nll(&self, x: f64) -> f64 {
        let mu = self.expected + self.mc_error * x;
        if !mu.is_finite() {
            return f64::INFINITY;
        }
        let data = if self.observed == 0.0 {
            mu.max(0.0)
        } else if mu <= 0.0 {
            return f64::INFINITY;
        } else {
            mu - self.observed * mu.ln()
        };
        data + 0.5 * (x - self.global) * (x - self.global)
    }

    /// The finite difference of the term in the parameter.
    fn difference(&self, stencil: &Stencil, coefficients: &[f64; 3]) -> f64 {
        let at_best = self.nll(self.best);
        let mut sum = 0.0;
        for (coefficient, point) in coefficients.iter().zip(stencil.points) {
            if point != 0.0 {
                sum += coefficient * (self.nll(self.best + point * stencil.scale) - at_best);
            }
        }
        sum
    }

    fn with_yields(self, (expected, mc_error): (f64, f64)) -> Self {
        BinTerm {
            expected,
            mc_error,
            ..self
        }
    }
}

/// The first step tried for a bin's Barlow-Beeston-lite parameter. Combine's is the parameter's error when its
/// RobustHesse starts: `CascadeMinimizer::hesse` has by then minimised once more with these parameters floating and
/// run Minuit's Hesse, so it is their error from that fit, a little below the 1 the workspace gave them (0.88 to
/// 1.00 on the 148-bin card of the module's documentation, read from Combine's `-v 2` printout). The first step
/// only decides where in the band of 0.095 to 0.105 a stencil ends, and along its own axis such a parameter's
/// likelihood is close to a parabola: on that card 1 and Combine's own value give errors of the fitted parameters
/// that differ by 2e-6 of themselves at most.
const BB_FIRST_STEP: f64 = 1.0;

/// The Hessian over the fitted parameters A and the bins' MC-statistical parameters, whose block D is diagonal.
struct BlockHessian {
    fitted: DMatrix<f64>,
    /// The diagonal of D.
    bins: DVector<f64>,
    /// The mixed derivatives, a row for every fitted parameter.
    mixed: DMatrix<f64>,
}

impl BlockHessian {
    /// The inverse of the Schur complement S = A - B D^-1 B^T, which is the fitted block of the inverse Hessian, if
    /// there are bins and Combine would not remove any parameter. With H = L diag(S, D) L^T and L^-1 = [[I, -B D^-1], [0, I]],
    /// lambda_min(H) >= min(lambda_min(S), min(D)) / (1 + ||B D^-1||_F)^2: a proof if that is above
    /// 1e-12 max(||H||_F, 1).
    fn inverse_of_fitted(&self) -> Option<DMatrix<f64>> {
        let all = self.fitted.iter().chain(&self.mixed).chain(&self.bins);
        let has_bins = !self.bins.is_empty();
        if !has_bins || self.bins.min() <= 0.0 || all.into_iter().any(|v| !v.is_finite()) {
            return None;
        }
        let mut schur = self.fitted.clone();
        let (mut mixed_norm, mut ratio_norm) = (0.0, 0.0);
        for (column, d) in self.mixed.column_iter().zip(&self.bins) {
            let inverse = 1.0 / d;
            for (r, &element) in column.iter().enumerate().filter(|(_, v)| **v != 0.0) {
                mixed_norm += element * element;
                let ratio = element * inverse;
                ratio_norm += ratio * ratio;
                for (c, &other) in column.iter().enumerate().skip(r) {
                    if other != 0.0 {
                        schur[(r, c)] -= ratio * other;
                        if c != r {
                            schur[(c, r)] -= ratio * other;
                        }
                    }
                }
            }
        }
        let norm = self.fitted.norm_squared() + 2.0 * mixed_norm + self.bins.norm_squared();
        let smallest_schur = schur.clone().symmetric_eigen().eigenvalues.min();
        let bound = smallest_schur.min(self.bins.min()) / (1.0 + ratio_norm.sqrt()).powi(2);
        if !smallest_schur.is_finite() || bound <= 1e-12 * norm.sqrt().max(1.0) {
            return None;
        }
        schur.try_inverse()
    }

    /// The whole matrix, the bins after the fitted parameters.
    fn dense(&self) -> DMatrix<f64> {
        let (fitted, bins) = self.mixed.shape();
        let mut all = DMatrix::zeros(fitted + bins, fitted + bins);
        all.view_mut((0, 0), (fitted, fitted))
            .copy_from(&self.fitted);
        all.view_mut((0, fitted), (fitted, bins))
            .copy_from(&self.mixed);
        all.view_mut((fitted, 0), (bins, fitted))
            .copy_from(&self.mixed.transpose());
        all.view_mut((fitted, fitted), (bins, bins))
            .set_diagonal(&self.bins);
        all
    }
}

/// Where RobustHesse starts: the fitted parameters it varies, with their first steps, and the bins whose
/// MC-statistical parameters it varies.
struct Start<'a> {
    point: &'a [f64],
    parameters: &'a [usize],
    values: &'a [f64],
    steps: &'a [f64],
    protected: &'a [usize],
    bins: &'a [usize],
}

/// Exact full-space RobustHesse over the fitted parameters and the bins' MC-statistical ones, exploiting the exact
/// additive structure `NLL(theta, x) = C(theta) + sum_j l_j(V_j(theta), T_j(theta), x_j)`: whatever moves the
/// parameter of a bin is a finite difference of that bin's term alone (exact because `sum_l d1_l = 0` cancels every
/// other term identically), with the yields `(V_j, T_j)` kept from the evaluations for the fitted parameters.
///
/// Returns the covariance of the fitted parameters, the number of evaluations of the NLL, and the parameters removed
/// (the bins after the fitted ones).
fn model_covariance(model: &Model, start: &Start) -> (DMatrix<f64>, usize, Vec<usize>) {
    let n = start.parameters.len();
    let mut held = None;
    if !start.bins.is_empty() {
        let mut frozen = model.bb_frozen.clone();
        let best = model.expected(start.point).1;
        for &j in start.bins {
            frozen[j] = Some(best[j]);
        }
        held = Some(model.with_bb_frozen(frozen));
    }
    let held = held.as_ref().unwrap_or(model);
    let mut scratch = NllScratch::for_model(held);
    let at_minimum = held.nll_with_scratch(start.point, &mut scratch);
    if !at_minimum.is_finite() {
        return (DMatrix::from_element(n, n, f64::NAN), 1, Vec::new());
    }
    let yields_of = |scratch: &NllScratch, j: usize| {
        let (expected, mc_error) = scratch.last_bin_yields();
        (expected[j], mc_error[j])
    };
    let term = |&j: &usize| {
        let (expected, mc_error) = yields_of(&scratch, j);
        BinTerm {
            expected,
            mc_error,
            observed: held.n_obs[j],
            global: held.bb_gobs[j],
            best: held.bb_frozen[j].unwrap_or_default(),
        }
    };
    let terms: Vec<BinTerm> = start.bins.iter().map(term).collect();

    let surface = ModelNll {
        model: held,
        point: start.point,
        at_minimum,
        parameters: start.parameters,
    };
    let bounds: Vec<(f64, f64)> = start.parameters.iter().map(|&k| model.bounds[k]).collect();
    let mut variables = Variables::new(&surface, start.values, start.steps, &bounds);
    let of_bins = (start.bins.iter().zip(&terms)).map(|(&j, term)| {
        let (lo, hi) = model.bb_effective_bounds(j);
        let at_best = term.nll(term.best);
        let rise = |x: f64| term.nll(x) - at_best;
        let bounds = (lo.min(term.best), hi.max(term.best));
        Stencil::find(rise, term.best, BB_FIRST_STEP, bounds)
    });
    let bin_stencils: Vec<(Option<Stencil>, usize)> = of_bins.collect();
    let mut kept_bins = Vec::new();
    for (b, (stencil, _)) in bin_stencils.into_iter().enumerate() {
        match stencil {
            Some(stencil) => kept_bins.push((b, stencil)),
            None => variables.removed.push(n + b),
        }
    }
    if variables.kept.is_empty() {
        let covariance = DMatrix::zeros(n, n);
        return (covariance, variables.evaluations, variables.removed);
    }

    let singles = variables.first_differences(&surface, |(scratch, _)| {
        let yields = kept_bins
            .iter()
            .map(|(b, _)| yields_of(scratch, start.bins[*b]));
        yields.collect::<Vec<(f64, f64)>>()
    });
    let mixed_row = |(stencil, single): (&Stencil, &FirstDifferences<Vec<(f64, f64)>>)| {
        let of_bin = |(at, (b, of_bin)): (usize, &(usize, Stencil))| {
            let term = terms[*b];
            let central = (term.expected, term.mc_error);
            let yields = single
                .kept
                .each_ref()
                .map(|kept| kept.as_ref().map_or(central, |y| y[at]));
            if yields == [central; 3] {
                return 0.0;
            }
            let slopes = yields.map(|y| term.with_yields(y).difference(of_bin, &of_bin.first));
            let products = stencil.first.iter().zip(slopes);
            products.fold(0.0, |sum, (coefficient, slope)| sum + coefficient * slope)
        };
        kept_bins
            .iter()
            .enumerate()
            .map(of_bin)
            .collect::<Vec<f64>>()
    };
    let rows = variables.stencils.par_iter().zip(&singles).map(mixed_row);
    let rows: Vec<f64> = rows.flatten().collect();
    let of_bins = (kept_bins.iter())
        .map(|(b, stencil)| terms[*b].difference(stencil, &stencil.second))
        .collect();
    let hessian = BlockHessian {
        fitted: variables.hessian(&surface, &singles, &|_, _| false),
        bins: DVector::from_vec(of_bins),
        mixed: DMatrix::from_row_iterator(variables.kept.len(), kept_bins.len(), rows),
    };

    if let Some(inverse) = hessian.inverse_of_fitted() {
        let covariance = variables.unscaled(&inverse, n);
        return (covariance, variables.evaluations, variables.removed);
    }
    for (b, stencil) in kept_bins {
        variables.kept.push(n + b);
        variables.stencils.push(stencil);
    }
    let covariance =
        differences::prune_and_invert(&hessian.dense(), &mut variables, n, start.protected);
    (covariance, variables.evaluations, variables.removed)
}

/// Replace a fit's covariance and errors by Combine's `--robustHesse` ones and return the
/// complete serializable [`RobustHesseResult`] (`--robustHesseSave`, `INF-17`).
pub fn apply_and_capture(
    model: &Model,
    result: &mut FitResult,
    log: &dyn Fn(&str),
) -> Result<RobustHesseResult, String> {
    let (evaluations, removed) = apply_inner(model, result, log);
    RobustHesseResult::from_parts(
        result.names.clone(),
        result.values.clone(),
        &result.covariance,
        evaluations,
        removed,
    )
}

/// Replace a fit's covariance and errors by Combine's `--robustHesse` ones: those of the parameters it floated,
/// from the Hessian over them and the bins' Barlow-Beeston-lite parameters (the module's documentation says why).
pub fn apply(model: &Model, result: &mut FitResult, log: &dyn Fn(&str)) -> usize {
    apply_inner(model, result, log).0
}

/// The number of evaluations and the names of the parameters removed.
fn apply_inner(model: &Model, result: &mut FitResult, log: &dyn Fn(&str)) -> (usize, Vec<String>) {
    let n = result.names.len();
    let parameters: Option<Vec<usize>> = result.names.iter().map(|n| model.index(n)).collect();
    // (a fit that floated nothing has no Hessian: the background-only fit of a card without a nuisance)
    let Some(parameters) = parameters.filter(|_| n > 0) else {
        return (0, Vec::new());
    };
    let is_poi = |i: usize| model.pois.contains(&parameters[i]) || result.names[i] == model.poi;
    // EXT-26: exclude non-POI parameters held at an active bound (matching fit()'s free-block
    // inverse and Combine Hesse on bound-held correlated nuisances like B1/B1b, while preserving
    // Combine's `--robustHesse 1` one-sided POI error when a POI itself sits on its bound).
    let (active, on_bound): (Vec<usize>, Vec<usize>) =
        (0..n).partition(|&i| is_poi(i) || !result.at_bound.contains(&result.names[i]));
    let mut removed: Vec<String> = on_bound.iter().map(|&i| result.names[i].clone()).collect();
    if active.is_empty() {
        result.covariance = DMatrix::zeros(n, n);
        result.errors = vec![0.0; n];
        log(&format!(
            "  robust Hessian: 0 NLL evaluations, {} parameters removed",
            removed.len()
        ));
        return (0, removed);
    }

    // The bins' Barlow-Beeston-lite parameters, after the fitted ones: each at the value that is best at the
    // minimum, stepped like any other parameter with everything else held. (The multiplicative Gamma model is not
    // Combine's and keeps its parameters profiled.)
    let is_active_bin =
        |&j: &usize| model.bb[j] && model.bb_frozen[j].is_none() && !model.channel_mask[j];
    let bins: Vec<usize> = if model.mc_stat_model == McStatModel::GaussianBbLite {
        (0..model.bb.len()).filter(is_active_bin).collect()
    } else {
        Vec::new()
    };
    let of_active: Vec<usize> = active.iter().map(|&i| parameters[i]).collect();
    let values: Vec<f64> = active.iter().map(|&i| result.values[i]).collect();
    let mut point = result.point.clone();
    for (&k, value) in of_active.iter().zip(&values) {
        point[k] = *value;
    }
    let positive = |v: f64| Some(v).filter(|v| v.is_finite() && *v > 0.0);
    let has_errors = active.iter().all(|&i| positive(result.errors[i]).is_some());
    let curvature = if has_errors {
        Vec::new()
    } else {
        crate::krylov::hessian_diag(model, &result.point)
    };
    let step = |&i: &usize| {
        let from_curvature = || Some(1.0 / positive(curvature[parameters[i]])?.sqrt());
        positive(result.errors[i])
            .or_else(from_curvature)
            .unwrap_or(1e-3)
    };
    let (covariance, evaluations, positions) = model_covariance(
        model,
        &Start {
            point: &point,
            parameters: &of_active,
            values: &values,
            steps: &active.iter().map(step).collect::<Vec<f64>>(),
            protected: &(0..active.len())
                .filter(|&at| is_poi(active[at]))
                .collect::<Vec<usize>>(),
            bins: &bins,
        },
    );
    let name = |at: usize| match active.get(at) {
        Some(&i) => result.names[i].clone(),
        None => model.bb_names[bins[at - active.len()]].clone(),
    };
    removed.extend(positions.into_iter().map(name));
    if !bins.is_empty() {
        log(&format!(
            "  robust Hessian: over {} fitted parameters and the {} bins' MC-statistics parameters, as Combine's",
            active.len(),
            bins.len()
        ));
    }
    log(&format!(
        "  robust Hessian: {evaluations} NLL evaluations, {} parameters removed",
        removed.len()
    ));
    let mut full = DMatrix::zeros(n, n);
    for (r, &i) in active.iter().enumerate() {
        for (c, &k) in active.iter().enumerate() {
            full[(i, k)] = covariance[(r, c)];
        }
    }
    result.errors = errors_of(&full);
    result.covariance = full;
    (evaluations, removed)
}
