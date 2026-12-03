//! Maximum-likelihood fit of a `Model`: minimise the NLL over the free parameters, then the Hessian for errors.
//!
//! Steps, each reported:
//!   1. L-BFGS-B with the analytic gradient, from the initial values;
//!   2. Newton steps with the Hessian (finite differences of the analytic gradient) until the estimated distance
//!      to the minimum (EDM = g^T H^-1 g / 2) is below the tolerance;
//!   3. errors from the inverse Hessian; the Hessian's eigenvalues are kept, since a near-zero eigenvalue is a
//!      direction the data cannot constrain, and its eigenvector says which parameters make it up.
//!
//! Bounds: a parameter on its bound whose gradient points outwards is held there during the Newton steps (as in
//! L-BFGS-B's active set), and the Hessian is taken with one-sided differences next to a bound (the likelihood may
//! not exist beyond it, e.g. a negative signal strength). Such a parameter is named in the message and in
//! `at_bound`; its error is the Hessian's, as Hesse gives it. (Minuit, whose parameters with a range go through a
//! sine, gives a parameter at a limit no variance and no correlation: `diagnostics::full_covariance` is that
//! covariance, from which the yields' uncertainties are taken.)

use std::time::Instant;

use nalgebra::{DMatrix, DVector};

use crate::lbfgs;
use crate::model::Model;
use crate::pyfmt::g;

/// Where a fit ended.
#[derive(Debug, Clone)]
pub struct FitResult {
    /// The free parameters' names.
    pub names: Vec<String>,
    /// Best-fit value of each free parameter.
    pub values: Vec<f64>,
    /// Its error: the square root of the covariance's diagonal.
    pub errors: Vec<f64>,
    /// The inverse Hessian (NaN if the Hessian is singular).
    pub covariance: DMatrix<f64>,
    /// The NLL at the minimum (without the constant n log n terms).
    pub nll: f64,
    /// Estimated distance to the minimum, g^T H^-1 g / 2.
    pub edm: f64,
    /// EDM below the tolerance and a positive-definite Hessian.
    pub converged: bool,
    /// `converged`, or why not.
    pub message: String,
    /// Wall time of the fit.
    pub seconds: f64,
    /// The Hessian's eigenvalues, ascending.
    pub eigenvalues: Vec<f64>,
    /// Its eigenvectors, as columns, in the order of `eigenvalues`.
    pub eigenvectors: DMatrix<f64>,
    /// Conditions at the minimum that make the errors unreliable (`Model::warnings`).
    pub warnings: Vec<String>,
    /// Every parameter of the model at the result, fixed ones included (in the order of `Model::names`).
    pub point: Vec<f64>,
    /// The free parameters that ended on a bound, held there by their gradient.
    pub at_bound: Vec<String>,
}

impl FitResult {
    /// One line per parameter: name, value and error; with `top`, only the `top` largest values by size.
    pub fn table(&self, top: Option<usize>) -> String {
        let mut order: Vec<usize> = (0..self.names.len()).collect();
        if top.is_some() {
            order.sort_by(|&a, &b| self.values[b].abs().total_cmp(&self.values[a].abs()));
        }
        let rows: Vec<String> = order
            .iter()
            .map(|&i| {
                format!(
                    "{:40} {:+10.4} ± {:.4}",
                    self.names[i], self.values[i], self.errors[i]
                )
            })
            .collect();
        rows[..top.unwrap_or(rows.len()).min(rows.len())].join("\n")
    }

    /// The `n` least-constrained directions: eigenvalue, and the `show` parameters with the largest weights. Each
    /// eigenvector's sign is chosen so its largest weight is positive.
    pub fn weakest_directions(&self, n: usize, show: usize) -> String {
        let mut out = Vec::new();
        for j in 0..n.min(self.eigenvalues.len()) {
            let v: Vec<f64> = self.eigenvectors.column(j).iter().copied().collect();
            let mut order: Vec<usize> = (0..v.len()).collect();
            order.sort_by(|&a, &b| v[b].abs().total_cmp(&v[a].abs()));
            let sign = if v[order[0]] < 0.0 { -1.0 } else { 1.0 };
            let parts: Vec<String> = order
                .iter()
                .take(show)
                .map(|&i| format!("{:+.2} {}", sign * v[i], self.names[i]))
                .collect();
            out.push(format!(
                "eigenvalue {}: {}",
                g(self.eigenvalues[j], 3),
                parts.join(", ")
            ));
        }
        out.join("\n")
    }
}

/// A distinct minimum found by `find_minima`: the best fit that reached it, and how many starts did.
#[derive(Debug, Clone)]
pub struct Minimum {
    /// The fit, among those that reached this minimum, that came first.
    pub result: FitResult,
    /// How many starting points reached it.
    pub starts: usize,
}

/// A small seeded random number generator (SplitMix64), enough to draw starting points.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    /// A generator seeded with `seed`.
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }

    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Normal with mean `mean` and width `sigma` (Box-Muller).
    pub fn normal(&mut self, mean: f64, sigma: f64) -> f64 {
        let u1 = 1.0 - self.uniform(); // in (0, 1]
        let u2 = self.uniform();
        mean + sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// Gamma with shape `shape` > 0 and scale 1: mean and variance `shape` (Marsaglia and Tsang's method).
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            // a gamma of shape a is one of shape a + 1 times U^(1/a)
            let u = 1.0 - self.uniform();
            return self.gamma(shape + 1.0) * u.powf(1.0 / shape);
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal(0.0, 1.0);
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            let u = 1.0 - self.uniform(); // in (0, 1]
            if u.ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }

    /// Exact Poisson draw with mean `lambda >= 0` (Knuth for `lambda < 30`, Hormann PTRS for `lambda >= 30`).
    pub fn poisson(&mut self, lambda: f64) -> f64 {
        if lambda <= 0.0 || lambda.is_nan() {
            return 0.0;
        }
        if lambda < 30.0 {
            let l = (-lambda).exp();
            let mut k = 0.0;
            let mut p = 1.0;
            loop {
                k += 1.0;
                p *= 1.0 - self.uniform();
                if p <= l {
                    return k - 1.0;
                }
            }
        }
        // Hormann (1993) PTRS transformed rejection algorithm, exact for all lambda >= 10
        let b = 0.931 + 2.53 * lambda.sqrt();
        let a = -0.059 + 0.02483 * b;
        let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
        let v_r = 0.9277 - 3.6224 / (b - 2.0);
        let ln_lambda = lambda.ln();
        loop {
            let u = self.uniform() - 0.5;
            let v = self.uniform();
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if k < 0.0 {
                continue;
            }
            if us >= 0.07 && v <= v_r {
                return k;
            }
            if us < 0.013 && v > us {
                continue;
            }
            let rhs = k * ln_lambda - lambda - statrs::function::gamma::ln_gamma(k + 1.0);
            if (v * inv_alpha / (a / (us * us) + b)).ln() <= rhs {
                return k;
            }
        }
    }
}

/// The starting points `find_minima` uses: the model's initial values, then `starts` points with every lnN
/// nuisance drawn from N(0, spread) (rateParams and r at their initial values).
pub fn random_starts(model: &Model, starts: usize, seed: u64, spread: f64) -> Vec<Vec<f64>> {
    let mut rng = Rng::new(seed);
    (0..=starts)
        .map(|s| {
            let mut start = model.initial.clone();
            if s > 0 {
                for v in start.iter_mut().take(model.n_lnn) {
                    *v = rng.normal(0.0, spread);
                }
            }
            start
        })
        .collect()
}

/// Fit from the initial point and from `starts` random points (nuisances drawn from N(0, spread)); return the
/// distinct minima found, best first, each with how many starts reached it. More than one means the likelihood is
/// multimodal and a single fit may stop in the wrong one.
pub fn find_minima(
    model: &Model,
    fixed: &[(String, f64)],
    starts: usize,
    seed: u64,
    spread: f64,
    log: &dyn Fn(&str),
) -> Result<Vec<Minimum>, String> {
    find_minima_from(
        model,
        fixed,
        &random_starts(model, starts, seed, spread),
        log,
    )
}

/// `find_minima` from given starting points (full parameter vectors).
pub fn find_minima_from(
    model: &Model,
    fixed: &[(String, f64)],
    starts: &[Vec<f64>],
    log: &dyn Fn(&str),
) -> Result<Vec<Minimum>, String> {
    let mut found: Vec<Minimum> = Vec::new();
    for start in starts {
        let r = fit(model, fixed, Some(start), &crate::quiet)?;
        match found
            .iter_mut()
            .find(|m| (m.result.nll - r.nll).abs() < 1e-3)
        {
            Some(m) => m.starts += 1,
            None => found.push(Minimum {
                result: r,
                starts: 1,
            }),
        }
    }
    found.sort_by(|a, b| a.result.nll.total_cmp(&b.result.nll));
    let best = found[0].result.nll;
    log(&format!(
        "minima from {} starts: {}",
        starts.len(),
        found.len()
    ));
    for m in &found {
        let r = &m.result;
        log(&format!(
            "  NLL {:+10.4}  reached {:3}x  {}",
            r.nll - best,
            m.starts,
            if r.converged { "converged" } else { &r.message }
        ));
    }
    Ok(found)
}

/// The Hessian by finite differences of the gradient `grad` at `x` with `step` (the fit uses 1e-5), symmetrised:
/// central differences, or one-sided ones where a step would cross a bound in `bounds` (one (min, max) per
/// variable; `None` for no bounds).
pub fn hessian(
    grad: &(dyn Fn(&[f64]) -> Vec<f64> + Sync),
    x: &[f64],
    step: f64,
    bounds: Option<&[(f64, f64)]>,
) -> DMatrix<f64> {
    use rayon::prelude::*;
    let n = x.len();
    let at_bound = |i: usize| bounds.map_or((f64::NEG_INFINITY, f64::INFINITY), |b| b[i]);
    let needs_g0 = (0..n).any(|i| x[i] - step < at_bound(i).0 || x[i] + step > at_bound(i).1);
    let g0 = needs_g0.then(|| grad(x));
    // the columns are independent: one gradient pair each
    let columns: Vec<Vec<f64>> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (lo, hi) = at_bound(i);
            let mut up = x.to_vec();
            let mut down = x.to_vec();
            up[i] += step;
            down[i] -= step;
            if x[i] - step < lo {
                let gu = grad(&up);
                (0..n).map(|k| (gu[k] - g0.as_ref().unwrap()[k]) / step).collect()
            } else if x[i] + step > hi {
                let gd = grad(&down);
                (0..n).map(|k| (g0.as_ref().unwrap()[k] - gd[k]) / step).collect()
            } else {
                let (gu, gd) = (grad(&up), grad(&down));
                (0..n).map(|k| (gu[k] - gd[k]) / (2.0 * step)).collect()
            }
        })
        .collect();
    let mut h = DMatrix::zeros(n, n);
    for (i, column) in columns.iter().enumerate() {
        for k in 0..n {
            h[(k, i)] = column[k];
        }
    }
    (&h + h.transpose()) * 0.5
}

/// Which variables are held at a bound: on their lower bound with a positive gradient, or on their upper bound with
/// a negative one (the minimiser would push them out).
fn held_at_bound(x: &[f64], gradient: &[f64], bounds: &[(f64, f64)]) -> Vec<bool> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            (x[i] <= lo + 1e-12 && gradient[i] > 0.0) || (x[i] >= hi - 1e-12 && gradient[i] < 0.0)
        })
        .collect()
}

/// The submatrix of `h` on the rows and columns where `keep` is true.
fn submatrix(h: &DMatrix<f64>, keep: &[bool]) -> DMatrix<f64> {
    let idx: Vec<usize> = (0..keep.len()).filter(|&i| keep[i]).collect();
    DMatrix::from_fn(idx.len(), idx.len(), |r, c| h[(idx[r], idx[c])])
}

/// Fit `model` with the parameters in `fixed` held at their values, from `start` (a full parameter vector; the
/// model's initial values if `None`). Every step is reported through `log`.
pub fn fit(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    fit_with(model, fixed, start, 1e-6, 50, log)
}

/// `fit` with its EDM tolerance and the most Newton steps it takes.
pub fn fit_with(
    model: &Model,
    fixed: &[(String, f64)],
    start: Option<&[f64]>,
    tolerance: f64,
    max_newton: usize,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let t0 = Instant::now();
    let mut bb_overrides: Vec<(usize, f64)> = Vec::new();
    let mut held: Vec<(String, f64)> = Vec::with_capacity(fixed.len() + model.constant.len());
    for (name, val) in fixed {
        if model.names.contains(name) {
            held.push((name.clone(), *val));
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
    // what the card holds constant is held in every fit, where the model has it
    for &k in &model.constant {
        if !held.iter().any(|(name, _)| *name == model.names[k]) {
            held.push((model.names[k].clone(), model.initial[k]));
        }
    }
    let fixed = &held[..];
    let mut full = start
        .map(|s| s.to_vec())
        .unwrap_or_else(|| model.initial.clone());
    for (name, value) in fixed {
        full[model.names.iter().position(|n| n == name).unwrap()] = *value;
    }
    let free: Vec<usize> = (0..model.names.len())
        .filter(|&i| !fixed.iter().any(|(n, _)| *n == model.names[i]))
        .collect();
    let names: Vec<String> = free.iter().map(|&i| model.names[i].clone()).collect();
    let bounds: Vec<(f64, f64)> = free.iter().map(|&i| model.bounds[i]).collect();

    let expand = |x: &[f64]| {
        let mut p = full.clone();
        for (k, &i) in free.iter().enumerate() {
            p[i] = x[k];
        }
        p
    };
    let fg = |x: &[f64]| {
        let (v, gr) = model.nll_and_grad(&expand(x));
        (v, free.iter().map(|&i| gr[i]).collect::<Vec<f64>>())
    };
    let grad = |x: &[f64]| fg(x).1;

    let fixed_text: Vec<String> = fixed
        .iter()
        .map(|(k, v)| format!("{k}={}", g(*v, 6)))
        .collect();
    log(&format!(
        "fit: {} free parameters, {} fixed ({})",
        names.len(),
        fixed.len(),
        fixed_text.join(", ")
    ));
    let x0: Vec<f64> = free.iter().map(|&i| full[i]).collect();
    if x0.is_empty() {
        // nothing to fit: the NLL at the given point
        return Ok(FitResult {
            names,
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            nll: fg(&x0).0,
            edm: 0.0,
            converged: true,
            message: "converged (no free parameters)".into(),
            seconds: t0.elapsed().as_secs_f64(),
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: model.warnings(&full),
            point: full.clone(),
            at_bound: Vec::new(),
        });
    }
    let res = lbfgs::minimize(
        &mut |x: &[f64]| fg(x),
        &x0,
        &bounds,
        &lbfgs::Options::default(),
    );
    let mut x = res.x;
    log(&format!(
        "  L-BFGS-B: {} iterations, NLL {:.6}, {}",
        res.iterations, res.f, res.message
    ));

    let n = x.len();
    // NumPy's clip: a NaN stays NaN
    let clip = |v: Vec<f64>| -> Vec<f64> {
        v.iter()
            .zip(&bounds)
            .map(|(&v, &(lo, hi))| {
                if v < lo {
                    lo
                } else if v > hi {
                    hi
                } else {
                    v
                }
            })
            .collect()
    };
    let mut edm = f64::INFINITY;
    let mut h = DMatrix::zeros(n, n);
    let mut steps = 0;
    // Newton steps on the variables that are not held at a bound (a variable on its bound whose gradient points
    // outwards stays there, as in L-BFGS-B's active set)
    for it in 0..max_newton {
        steps = it + 1;
        let gr = grad(&x);
        h = hessian(&grad, &x, 1e-5, Some(&bounds));
        let held = held_at_bound(&x, &gr, &bounds);
        let moving: Vec<usize> = (0..n).filter(|&i| !held[i]).collect();
        let g_move = DVector::from_fn(moving.len(), |r, _| gr[moving[r]]);
        let h_move = submatrix(&h, &held.iter().map(|b| !b).collect::<Vec<_>>());
        let solved = if moving.is_empty() {
            Some(DVector::zeros(0))
        } else {
            h_move.lu().solve(&g_move)
        };
        let Some(step_move) = solved else {
            log("  Newton: singular Hessian, stopping");
            break;
        };
        let mut step = vec![0.0; n];
        for (r, &i) in moving.iter().enumerate() {
            step[i] = step_move[r];
        }
        edm = 0.5 * g_move.dot(&step_move);
        if edm < tolerance {
            break;
        }
        let f_old = fg(&x).0;
        let mut scale = 1.0;
        let mut new = clip((0..n).map(|i| x[i] - step[i]).collect());
        while fg(&new).0 > f_old && scale > 1e-4 {
            // backtrack if a full step goes uphill
            scale /= 2.0;
            new = clip((0..n).map(|i| x[i] - scale * step[i]).collect());
        }
        x = new;
    }
    log(&format!("  Newton: {steps} step(s), EDM {}", g(edm, 3)));

    // eigenvalues ascending, with their eigenvectors
    let eigen = h.clone().symmetric_eigen();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    let eigenvalues: Vec<f64> = order.iter().map(|&i| eigen.eigenvalues[i]).collect();
    let eigenvectors = DMatrix::from_fn(n, n, |r, c| eigen.eigenvectors[(r, order[c])]);
    let smallest = eigenvalues.first().copied().unwrap_or(f64::NAN);
    // positive definiteness is asked of the variables not held at a bound
    let held = held_at_bound(&x, &grad(&x), &bounds);
    let free_smallest = if held.iter().all(|&b| b) {
        1.0
    } else {
        submatrix(&h, &held.iter().map(|b| !b).collect::<Vec<_>>())
            .symmetric_eigen()
            .eigenvalues
            .iter()
            .fold(f64::INFINITY, |a, &b| {
                if a.is_nan() || b.is_nan() {
                    f64::NAN
                } else {
                    a.min(b)
                }
            })
    };
    let at_bound: Vec<String> = (0..n)
        .filter(|&i| held[i])
        .map(|i| names[i].clone())
        .collect();

    let converged = edm < tolerance && free_smallest > 0.0;
    let (covariance, errors) = match h.clone().try_inverse() {
        Some(cov) => {
            let errors = (0..n).map(|i| cov[(i, i)].max(0.0).sqrt()).collect();
            (cov, errors)
        }
        None => (DMatrix::from_element(n, n, f64::NAN), vec![f64::NAN; n]),
    };
    let mut message = if converged {
        "converged".to_string()
    } else if free_smallest <= 0.0 {
        "Hessian not positive definite".to_string()
    } else {
        "EDM above tolerance".to_string()
    };
    if !at_bound.is_empty() {
        message += &format!(" ({} at a bound)", at_bound.join(", "));
    }
    let seconds = t0.elapsed().as_secs_f64();
    let nll = fg(&x).0;
    log(&format!(
        "  {message}; NLL {nll:.6}; smallest Hessian eigenvalue {}; {seconds:.1} s",
        g(smallest, 3)
    ));
    let point = expand(&x);
    let warnings = model.warnings(&point);
    for w in &warnings {
        log(&format!("  WARNING: {w}"));
    }
    if !warnings.is_empty() && !converged && smallest <= 0.0 {
        message += " (at a likelihood kink, see warnings)";
    }
    Ok(FitResult {
        names,
        values: x,
        errors,
        covariance,
        nll,
        edm,
        converged,
        message,
        seconds,
        eigenvalues,
        eigenvectors,
        warnings,
        point,
        at_bound,
    })
}
