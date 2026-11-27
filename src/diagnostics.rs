//! What Combine's FitDiagnostics produces, from the card alone: the background-only and signal-plus-background
//! fits, every nuisance's pull, and the pre-fit and post-fit yield of every process in every bin with its
//! uncertainty.
//!
//! Uncertainties on yields, two ways:
//! - linear (default): J C J^T, with J the derivative of each yield with respect to the parameters and C their
//!   covariance (post-fit: the fit's; pre-fit: each constraint's width). Exact for small changes, deterministic.
//! - toys = N: Combine's way (FitDiagnostics `--saveWithUncertainties`, 200 toys by default): draw N parameter sets
//!   from a Gaussian with that covariance, and take the RMS of each yield around its central value. With extreme
//!   lnN factors this can be far larger than the linear value (one draw at theta = 3 of a x2920 factor dominates).
//!
//! Bin totals also carry the MC-statistical uncertainty when the card has autoMCStats (T_b times the width of the
//! bin's Barlow-Beeston parameter: 1 pre-fit, 1 / sqrt(1 + n T^2 / mu^2) post-fit).
//!
//! Data uncertainty in the CSV follows `CreatePrePostCSV.C`: `TGraphAsymmErrors::GetErrorY` of Combine's data
//! graph, i.e. sqrt((lo^2 + hi^2) / 2) of the 68% Garwood (Poisson) interval.

use std::path::{Path, PathBuf};

use nalgebra::DMatrix;
use serde_json::{json, Map, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::fit::{fit, FitResult, Rng};
use crate::model::{Coefficients, Model};
use crate::pyfmt::g;

/// d(yield of cell c) / d(parameter k): cells x parameters.
pub fn jacobian(model: &Model, params: &[f64]) -> DMatrix<f64> {
    if !model.templates.is_empty() || !model.formulas.is_empty() || !model.cell_stats.is_empty() {
        // central differences of the yields: the structure below covers lnN, rateParams and r only
        let mut j = DMatrix::zeros(model.cells.len(), model.names.len());
        for k in 0..model.names.len() {
            let h = 1e-5;
            let (mut up, mut dn) = (params.to_vec(), params.to_vec());
            up[k] += h;
            dn[k] -= h;
            let (a, b) = (model.cell_yields(&up), model.cell_yields(&dn));
            for c in 0..model.cells.len() {
                j[(c, k)] = (a[c] - b[c]) / (2.0 * h);
            }
        }
        return j;
    }
    let nu = model.cell_yields(params);
    let mut j = DMatrix::zeros(model.cells.len(), model.names.len());
    for (k, column) in model.lnn.iter().enumerate() {
        let c = Coefficients::at(params[k]);
        for (e, &cell) in column.cells.iter().enumerate() {
            let slope = column.avg[e] * c.da
                + column.halfdiff[e] * c.db
                + column.log_hi[e] * c.dc
                + column.log_lo[e] * c.dd;
            j[(cell as usize, k)] = nu[cell as usize] * slope;
        }
    }
    // d nu_c / d rp_j: the cell's yield with every rateParam at 1, times its other rateParams (right also at 0)
    let mut unscaled_params = params.to_vec();
    for v in &mut unscaled_params[model.n_lnn..model.n_lnn + model.n_rp] {
        *v = 1.0;
    }
    let unscaled = model.cell_yields(&unscaled_params);
    let rp = &params[model.n_lnn..model.n_lnn + model.n_rp];
    for (r, cells) in model.rate_param_cells.iter().enumerate() {
        for &i in cells {
            let others: f64 = model.cell_rate_params[i]
                .iter()
                .filter(|&&k| k != r)
                .map(|&k| rp[k])
                .product();
            j[(i, model.n_lnn + r)] = unscaled[i] * others;
        }
    }
    let last = params.len() - 1;
    let mut at_one = params.to_vec();
    at_one[last] = 1.0;
    let base = model.cell_yields(&at_one);
    for i in 0..model.cells.len() {
        if model.is_signal[i] {
            j[(i, last)] = base[i];
        }
    }
    j
}

/// The 68% Poisson (Garwood) interval of a count: (lower error, upper error).
pub fn garwood(n: f64) -> (f64, f64) {
    let lo = if n > 0.0 {
        n - ChiSquared::new(2.0 * n)
            .expect("positive degrees of freedom")
            .inverse_cdf(0.158655)
            / 2.0
    } else {
        0.0
    };
    let hi = ChiSquared::new(2.0 * n + 2.0)
        .expect("positive degrees of freedom")
        .inverse_cdf(0.841345)
        / 2.0
        - n;
    (lo, hi)
}

/// `CreatePrePostCSV.C`'s data error: sqrt((lo^2 + hi^2) / 2) of the Garwood interval.
pub fn data_error(n: f64) -> f64 {
    let (lo, hi) = garwood(n);
    (0.5 * (lo * lo + hi * hi)).sqrt()
}

/// A value and its uncertainty.
pub type Yield = [f64; 2];

/// The yields of one bin.
#[derive(Debug, Clone, PartialEq)]
pub struct BinYields {
    /// Each process in the bin (in the order of the rate line), with its yield.
    pub processes: Vec<(String, Yield)>,
    /// All background processes, with the MC-statistical shift and uncertainty.
    pub total_background: Yield,
    /// All signal processes.
    pub total_signal: Yield,
    /// Everything, with the MC-statistical shift and uncertainty.
    pub total: Yield,
}

/// One set of yields: per cell (value, error), and per bin.
#[derive(Debug, Clone, PartialEq)]
pub struct Yields {
    /// Each cell's yield and error, in the order of `Model::cells`.
    pub cells: Vec<Yield>,
    /// Each bin's yields, in the order of `Model::bins`.
    pub bins: Vec<BinYields>,
    /// The covariance of the bins' totals within each channel (Combine's `total_covar`): for each bin, in the order of
    /// `Model::bins`, its covariance with every bin of its channel (`Model::channel_of`), in the same order. Its
    /// diagonal is the square of `BinYields::total`'s error, computed the same way: from the same draws (deviations
    /// from the central value, averaged over the draws), or by linear propagation.
    pub total_covariance: Vec<Vec<f64>>,
}

/// Which of the three per-bin sums a cell enters.
#[derive(Clone, Copy, PartialEq)]
enum Sum {
    Background,
    Signal,
    Total,
}

impl Sum {
    const ALL: [Sum; 3] = [Sum::Background, Sum::Signal, Sum::Total];

    fn includes(self, is_signal: bool) -> bool {
        match self {
            Sum::Background => !is_signal,
            Sum::Signal => is_signal,
            Sum::Total => true,
        }
    }
}

/// Per cell and per bin (background, signal, total) yields with uncertainties at `params`, from `cov` (the full
/// parameter covariance, zero rows for fixed parameters). `toys` > 0: errors from that many parameter draws (seeded
/// with `seed`) instead of linear propagation. `prefit`: the MC-stat parameters at 0 with width 1, and with `toys`
/// each Poisson-constrained parameter drawn from the gamma density its constraint gives and each flat nuisance
/// uniformly over its range (`cov` holds their variances for linear propagation only). The draws are Combine's
/// (`FitDiagnostics`): post-fit one normal draw of all the fit's parameters, a bin's MC-stat parameter among them,
/// and in every draw the bin's MC error and each process's share of its shift taken from that draw's yields.
pub fn yields(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    toys: usize,
    seed: u64,
    prefit: bool,
) -> Result<Yields, String> {
    yields_scaled(model, params, cov, toys, seed, prefit, 1.0)
}

/// `yields`, post-fit with the variance of each bin's MC-stat parameter times `scale`, as `cov` is taken to be the
/// fit's covariance times it (`fit_diagnostics_scaled`).
fn yields_scaled(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    toys: usize,
    seed: u64,
    prefit: bool,
    scale: f64,
) -> Result<Yields, String> {
    let nb = model.bins.len();
    let nu = model.cell_yields(params);
    let nu_b = model.sum_by_bin(nu.iter().copied());
    let (x, t) = if prefit {
        (vec![0.0; nb], model.mc_error(&model.cell_coeffs(params)))
    } else {
        model.bb_profile(&model.cell_coeffs(params), &nu_b)
    };
    let shift: Vec<f64> = (0..nb).map(|b| t[b] * x[b]).collect();
    // each cell's share of its bin's MC-stat shift, as CMSHistFuncWrapper shares it: proportional to its squared error
    let coeffs = model.cell_coeffs(params);
    let share: Vec<f64> = (0..nu.len())
        .map(|i| {
            let b = model.cell_bin[i];
            if model.bb[b] && t[b] > 0.0 { (model.rel_err[i] * coeffs[i] / t[b]).powi(2) } else { 0.0 }
        })
        .collect();
    let share_of = |which: Sum| -> Vec<f64> {
        let mut out = vec![0.0; nb];
        for i in 0..nu.len() {
            if which.includes(model.is_signal[i]) {
                out[model.cell_bin[i]] += share[i];
            }
        }
        out
    };
    let shares: Vec<Vec<f64>> = Sum::ALL.iter().map(|&w| share_of(w)).collect();
    // the bins of each bin's channel, in order
    let mut of_channel: std::collections::HashMap<&str, Vec<usize>> = std::collections::HashMap::new();
    for (k, c) in model.channel_of.iter().enumerate() {
        of_channel.entry(c.as_str()).or_default().push(k);
    }
    let channel_bins: Vec<Vec<usize>> = model.channel_of.iter().map(|c| of_channel[c.as_str()].clone()).collect();
    // the width of each bin's MC-stat parameter
    let s_x: Vec<f64> = (0..nb)
        .map(|b| {
            if !model.bb[b] {
                0.0
            } else if prefit {
                1.0
            } else {
                let mu = (nu_b[b] + shift[b]).max(1e-12);
                // (the root of the scale apart: a scale of 1 leaves the width as it is, to the bit)
                scale.sqrt() / (1.0 + model.n_obs[b] * t[b] * t[b] / (mu * mu)).sqrt()
            }
        })
        .collect();
    // per-bin sums of per-cell values
    let sum = |which: Sum, per_cell: &dyn Fn(usize) -> f64| -> Vec<f64> {
        let mut out = vec![0.0; nb];
        for i in 0..model.cells.len() {
            if which.includes(model.is_signal[i]) {
                out[model.cell_bin[i]] += per_cell(i);
            }
        }
        out
    };

    let (cell_err, bin_err, total_covariance): (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) = if toys > 0 {
        let free: Vec<usize> = (0..cov.nrows()).filter(|&k| cov[(k, k)] > 0.0).collect();
        let sub = DMatrix::from_fn(free.len(), free.len(), |r, c| {
            cov[(free[r], free[c])] + if r == c { 1e-12 } else { 0.0 }
        });
        let l = sub
            .cholesky()
            .ok_or("toys: the covariance is not positive definite")?
            .l();
        // Every draw has its own stream, and the draws are added up in a fixed order: in runs of `RUN` draws, each
        // run summed in order (the runs in parallel), then the runs one after the other. So the result depends neither
        // on the number of threads nor on how the work happens to be split among them.
        use rayon::prelude::*;
        const RUN: usize = 64;
        // squared deviations per cell and per bin sum, and the products of the totals' deviations within each channel
        type Squares = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);
        let zero = || -> Squares { (vec![0.0; nu.len()], vec![vec![0.0; nb]; 3], channel_bins.iter().map(|c| vec![0.0; c.len()]).collect()) };
        let add = |a: &mut Squares, b: &Squares| {
            a.0.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
            for s in 0..3 {
                a.1[s].iter_mut().zip(&b.1[s]).for_each(|(x, y)| *x += y);
            }
            for (x, y) in a.2.iter_mut().zip(&b.2) {
                x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
            }
        };
        // Pre-fit, Combine draws each parameter from its constraint taken as a density of the parameter
        // (`FitDiagnostics::ToySampler`, the nuisance pdf's `generate`). For a Gaussian constraint that is the normal
        // draw below. For a Poisson constraint with `gobs` events (a gmN line, a per-process MC-statistics
        // parameter) it is a gamma density of shape `gobs + 1`: mean and variance `gobs + 1`, not a normal one
        // around `gobs`. A flat nuisance (lnU, shapeU) has a uniform density over its range. Post-fit, Combine draws
        // from the fit's covariance, as below.
        let gamma_drawn: Vec<usize> = if prefit { free.iter().copied().filter(|k| model.poisson.contains(k)).collect() } else { Vec::new() };
        // Post-fit, Combine's MC-statistics parameters are parameters of its fit like the others, and one normal draw
        // from the fit's covariance gives them all. Here each bin's parameter is at its best value for the other
        // parameters, so the same draw is: its best value at the fit, plus its slope in every free parameter times that
        // parameter's deviation (before the deviation is cut to the parameter's range, as the joint draw is cut after
        // it is made), plus a normal deviation of its own width `s_x`. The slopes, by central differences:
        let slopes: Vec<Vec<f64>> = if prefit {
            Vec::new()
        } else {
            free.iter()
                .map(|&k| {
                    let h = 1e-3 * cov[(k, k)].sqrt();
                    let (lo, hi) = model.bounds[k];
                    let best_at = |value: f64| {
                        let mut q = params.to_vec();
                        q[k] = value.clamp(lo, hi);
                        let x = model.bb_profile(&model.cell_coeffs(&q), &model.sum_by_bin(model.cell_yields(&q).into_iter())).0;
                        (q[k], x)
                    };
                    let ((a, xa), (b, xb)) = (best_at(params[k] - h), best_at(params[k] + h));
                    (0..nb).map(|bin| if b > a { (xb[bin] - xa[bin]) / (b - a) } else { 0.0 }).collect()
                })
                .collect()
        };
        let flat_drawn: Vec<usize> = if prefit { free.iter().copied().filter(|&k| model.is_flat(k)).collect() } else { Vec::new() };
        // What a draw is made around: the fit's point, and pre-fit, for a Gaussian constraint, its observable,
        // which is where the parameter starts unless it was set by hand
        let mut centre = params.to_vec();
        if prefit {
            for c in &model.constraints {
                centre[c.index] = model.gobs[c.index];
            }
        }
        let one_toy = |toy: usize| -> Squares {
            let stream = seed.wrapping_mul(1_000_003).wrapping_add(toy as u64 + 1);
            let mut rng = Rng::new(stream);
            let z: Vec<f64> = (0..free.len()).map(|_| rng.normal(0.0, 1.0)).collect();
            let mut p = params.to_vec();
            let mut deviation = vec![0.0; free.len()];
            for (r, &k) in free.iter().enumerate() {
                deviation[r] = (0..=r).map(|c| l[(r, c)] * z[c]).sum::<f64>();
                let (lo, hi) = model.bounds[k];
                p[k] = (centre[k] + deviation[r]).clamp(lo, hi);
            }
            if !gamma_drawn.is_empty() {
                // a stream of their own, so that the other parameters' draws are the same with or without them
                let mut rng = Rng::new(stream ^ 0x5851_F42D_4C95_7F2D);
                for &k in &gamma_drawn {
                    let (lo, hi) = model.bounds[k];
                    p[k] = rng.gamma(model.gobs[k] + 1.0).clamp(lo, hi);
                }
            }
            if !flat_drawn.is_empty() {
                let mut rng = Rng::new(stream ^ 0x2545_F491_4F6C_DD1D);
                for &k in &flat_drawn {
                    let (lo, hi) = model.bounds[k];
                    p[k] = lo + (hi - lo) * rng.uniform();
                }
            }
            let nt = model.cell_yields(&p);
            // the MC-stat parameters: at their constraint's centre pre-fit, post-fit following the other parameters
            // along their slopes; a normal deviation around that, without a range (Combine makes them in -7 to 7 and
            // takes the range away for the fit and its draws, as it does for every Gaussian-constrained nuisance:
            // FitterAlgoBase::optimizeBounds; a fit can end beyond 7). The bin's error is the one of this draw's
            // yields, and so is each process's share of the shift (CMSHistErrorPropagator computes both from the
            // processes' current normalisations).
            let coeff_t = model.cell_coeffs(&p);
            let t_t = model.mc_error(&coeff_t);
            let shift_t: Vec<f64> = (0..nb)
                .map(|b| {
                    let z = rng.normal(0.0, 1.0) * s_x[b];
                    let best = if prefit { 0.0 } else { x[b] + slopes.iter().zip(&deviation).map(|(s, d)| s[b] * d).sum::<f64>() };
                    t_t[b] * (best + z)
                })
                .collect();
            let share_t = |i: usize| {
                let b = model.cell_bin[i];
                if model.bb[b] && t_t[b] > 0.0 { (model.rel_err[i] * coeff_t[i] / t_t[b]).powi(2) } else { 0.0 }
            };
            let (mut one_cell, mut one, mut products) = zero();
            for i in 0..nu.len() {
                let b = model.cell_bin[i];
                one_cell[i] = (nt[i] + share_t(i) * shift_t[b] - nu[i] - share[i] * shift[b]).powi(2);
            }
            let mut total_dev = vec![0.0; nb];
            for (s, which) in Sum::ALL.iter().enumerate() {
                let (mut toy_sum, mut central, mut toy_share) = (vec![0.0; nb], vec![0.0; nb], vec![0.0; nb]);
                for i in 0..nu.len() {
                    if which.includes(model.is_signal[i]) {
                        toy_sum[model.cell_bin[i]] += nt[i];
                        central[model.cell_bin[i]] += nu[i];
                        toy_share[model.cell_bin[i]] += share_t(i);
                    }
                }
                for b in 0..nb {
                    let dev = toy_sum[b] + toy_share[b] * shift_t[b] - central[b] - shares[s][b] * shift[b];
                    one[s][b] = dev.powi(2);
                    if *which == Sum::Total {
                        total_dev[b] = dev;
                    }
                }
            }
            // as Combine's total_covar: products of the deviations from the central values (so the diagonal is the
            // square summed for the total's error, bit for bit)
            for b in 0..nb {
                for (k, &c) in channel_bins[b].iter().enumerate() {
                    products[b][k] = total_dev[b] * total_dev[c];
                }
            }
            (one_cell, one, products)
        };
        let runs: Vec<Squares> = (0..toys.div_ceil(RUN))
            .into_par_iter()
            .map(|run| {
                let mut sum = zero();
                for toy in run * RUN..((run + 1) * RUN).min(toys) {
                    add(&mut sum, &one_toy(toy));
                }
                sum
            })
            .collect();
        let mut sum = zero();
        runs.iter().for_each(|run| add(&mut sum, run));
        let (dev_cell, dev, products) = sum;
        let n = toys as f64;
        (
            dev_cell.iter().map(|d| (d / n).sqrt()).collect(),
            dev.iter()
                .map(|d| d.iter().map(|d| (d / n).sqrt()).collect())
                .collect(),
            products.iter().map(|row| row.iter().map(|d| d / n).collect()).collect(),
        )
    } else {
        let j = jacobian(model, params);
        let jc = &j * cov;
        let cell_err = (0..nu.len())
            .map(|i| {
                let b = model.cell_bin[i];
                (jc.row(i).dot(&j.row(i)) + (share[i] * t[b] * s_x[b]).powi(2)).sqrt()
            })
            .collect();
        let mut total_covariance = Vec::new();
        let bin_err = Sum::ALL
            .iter()
            .enumerate()
            .map(|(s, &which)| {
                // the Jacobian of each bin's sum, and its variance
                let mut jb = DMatrix::zeros(nb, model.names.len());
                for i in 0..nu.len() {
                    if which.includes(model.is_signal[i]) {
                        let mut row = jb.row_mut(model.cell_bin[i]);
                        row += j.row(i);
                    }
                }
                let jbc = &jb * cov;
                // the MC-statistical term, independent between bins
                let mc = |b: usize| (shares[s][b] * t[b] * s_x[b]).powi(2);
                if which == Sum::Total {
                    total_covariance = (0..nb)
                        .map(|b| channel_bins[b].iter().map(|&c| jbc.row(b).dot(&jb.row(c)) + if c == b { mc(b) } else { 0.0 }).collect())
                        .collect();
                }
                (0..nb)
                    .map(|b| {
                        let var = jbc.row(b).dot(&jb.row(b)) + mc(b);
                        var.sqrt()
                    })
                    .collect()
            })
            .collect();
        (cell_err, bin_err, total_covariance)
    };

    let values: Vec<Vec<f64>> = Sum::ALL
        .iter()
        .enumerate()
        .map(|(s, &which)| {
            let v = sum(which, &|i| nu[i]);
            (0..nb).map(|b| v[b] + shares[s][b] * shift[b]).collect()
        })
        .collect();
    let bins = (0..nb)
        .map(|b| BinYields {
            processes: (0..nu.len())
                .filter(|&i| model.cell_bin[i] == b)
                .map(|i| (model.cells[i].1.clone(), [nu[i] + share[i] * shift[b], cell_err[i]]))
                .collect(),
            total_background: [values[0][b], bin_err[0][b]],
            total_signal: [values[1][b], bin_err[1][b]],
            total: [values[2][b], bin_err[2][b]],
        })
        .collect();
    Ok(Yields {
        cells: nu.iter().zip(&cell_err).map(|(v, e)| [*v, *e]).collect(),
        bins,
        total_covariance,
    })
}

/// The covariance of all the model's parameters from a fit's, as the uncertainties of the yields take it: zero for the
/// fixed parameters and for those the fit ends on a bound, and for the others their covariance with those held where
/// they are. That is the covariance Minuit gives Combine, whose post-fit draws come from it: a parameter at a limit
/// has no variance in it and no correlation (`MnUserTransformation::Int2extCovariance`: the derivative of its
/// transformation is 0 there), and the others have the inverse of the Hessian over themselves alone. That inverse is
/// taken from the fit's covariance, or, where the whole Hessian has no inverse (a signal only in bins without events
/// and without a systematic of its own leaves r no curvature at 0), from the Hessian itself.
pub fn full_covariance(model: &Model, res: &FitResult) -> DMatrix<f64> {
    let n = model.names.len();
    let idx: Vec<usize> = res.names.iter().map(|name| model.index(name)).collect();
    let held: Vec<usize> = (0..res.names.len()).filter(|&a| res.at_bound.contains(&res.names[a])).collect();
    let cov = if held.is_empty() { None } else { given(&res.covariance, &held).or_else(|| without(res, &held)) };
    let cov = cov.as_ref().unwrap_or(&res.covariance);
    let mut c = DMatrix::zeros(n, n);
    for (a, &i) in idx.iter().enumerate() {
        for (b, &k) in idx.iter().enumerate() {
            c[(i, k)] = cov[(a, b)];
        }
    }
    c
}

/// `cov` given the variables `held`: their rows and columns zero, and for the others (A) their covariance with
/// those (B) fixed, `C_AA - C_AB C_BB^-1 C_BA`, which is the inverse of the Hessian over A when `cov` is the inverse
/// of the whole Hessian. `None` when `C_BB` cannot be inverted.
fn given(cov: &DMatrix<f64>, held: &[usize]) -> Option<DMatrix<f64>> {
    let n = cov.nrows();
    let rest: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
    let bb = DMatrix::from_fn(held.len(), held.len(), |r, c| cov[(held[r], held[c])]).try_inverse()?;
    let ab = DMatrix::from_fn(rest.len(), held.len(), |r, c| cov[(rest[r], held[c])]);
    let reduced = &ab * bb * ab.transpose();
    let mut out = DMatrix::zeros(n, n);
    for (r, &i) in rest.iter().enumerate() {
        for (c, &k) in rest.iter().enumerate() {
            out[(i, k)] = cov[(i, k)] - reduced[(r, c)];
        }
    }
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// The inverse of the fit's Hessian over the parameters that are not `held`, their rows and columns zero: the
/// Hessian is put together again from its eigenvalues and eigenvectors, which the fit keeps. `None` when that part
/// of the Hessian has no inverse either.
fn without(res: &FitResult, held: &[usize]) -> Option<DMatrix<f64>> {
    let n = res.names.len();
    if res.eigenvalues.len() != n || res.eigenvectors.shape() != (n, n) {
        return None;
    }
    let hessian = &res.eigenvectors * DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(&res.eigenvalues)) * res.eigenvectors.transpose();
    let rest: Vec<usize> = (0..n).filter(|i| !held.contains(i)).collect();
    let inverse = DMatrix::from_fn(rest.len(), rest.len(), |r, c| hessian[(rest[r], rest[c])]).try_inverse()?;
    let mut out = DMatrix::zeros(n, n);
    for (r, &i) in rest.iter().enumerate() {
        for (c, &k) in rest.iter().enumerate() {
            out[(i, k)] = inverse[(r, c)];
        }
    }
    (out.iter().all(|v| v.is_finite()) && rest.iter().all(|&i| out[(i, i)] > 0.0)).then_some(out)
}

/// One fit of the diagnostics, with its post-fit yields.
#[derive(Debug, Clone)]
pub struct FitEntry {
    /// The fit.
    pub result: FitResult,
    /// The yields at its minimum.
    pub yields: Yields,
}

/// Pre-fit, background-only and signal-plus-background results.
#[derive(Debug, Clone)]
pub struct Diagnostics {
    /// The bins, in the card's order.
    pub bins: Vec<String>,
    /// Observed count of each bin.
    pub data: Vec<f64>,
    /// The model's parameter names (the fits' fixed parameters are those not in their `names`).
    pub names: Vec<String>,
    /// Pre-fit yields (nuisances at their global observables, r = 1, the constraints' widths).
    pub prefit: Yields,
    /// The background-only fit (r = 0).
    pub fit_b: FitEntry,
    /// The signal-plus-background fit (r free, >= 0), unless skipped.
    pub fit_s: Option<FitEntry>,
}

impl Diagnostics {
    /// The yields of `which`: "prefit", "fit_b" or "fit_s".
    pub fn yields_of(&self, which: &str) -> Option<&Yields> {
        match which {
            "prefit" => Some(&self.prefit),
            "fit_b" => Some(&self.fit_b.yields),
            "fit_s" => self.fit_s.as_ref().map(|f| &f.yields),
            _ => None,
        }
    }

    /// The whole result as JSON, laid out as the Python reference writes `diagnostics.json`.
    pub fn to_json(&self) -> Value {
        let mut data = Map::new();
        for (b, n) in self.bins.iter().zip(&self.data) {
            data.insert(b.clone(), json!(n));
        }
        let mut out = Map::new();
        out.insert("bins".into(), json!(self.bins));
        out.insert("data".into(), Value::Object(data));
        out.insert(
            "prefit".into(),
            json!({"bins": self.bins_json(&self.prefit)}),
        );
        out.insert("fit_b".into(), self.entry_json(&self.fit_b));
        if let Some(fs) = &self.fit_s {
            out.insert("fit_s".into(), self.entry_json(fs));
        }
        Value::Object(out)
    }

    fn bins_json(&self, y: &Yields) -> Value {
        let mut bins = Map::new();
        for (name, b) in self.bins.iter().zip(&y.bins) {
            let mut processes = Map::new();
            for (p, v) in &b.processes {
                processes.insert(p.clone(), json!(v));
            }
            bins.insert(
                name.clone(),
                json!({
                    "processes": processes,
                    "total_background": b.total_background,
                    "total_signal": b.total_signal,
                    "total": b.total,
                }),
            );
        }
        Value::Object(bins)
    }

    fn entry_json(&self, entry: &FitEntry) -> Value {
        let res = &entry.result;
        let mut parameters = Map::new();
        for (i, n) in res.names.iter().enumerate() {
            parameters.insert(
                n.clone(),
                json!({"value": res.values[i], "error": res.errors[i]}),
            );
        }
        let mut fixed = Map::new();
        for (i, n) in self.names.iter().enumerate() {
            if !res.names.contains(n) {
                fixed.insert(n.clone(), json!(res.point[i]));
            }
        }
        json!({
            "nll": res.nll, "edm": res.edm, "converged": res.converged, "message": res.message,
            "warnings": res.warnings,
            "parameters": parameters,
            "fixed": fixed,
            "bins": self.bins_json(&entry.yields),
            "correlation": correlation(res),
        })
    }
}

/// The fit's correlation matrix, rounded to 6 decimals: `{"names": [..], "matrix": [[..], ..]}`.
fn correlation(res: &FitResult) -> Value {
    let n = res.names.len();
    let d: Vec<f64> = (0..n)
        .map(|i| res.covariance[(i, i)].max(1e-300).sqrt())
        .collect();
    let matrix: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    let v = res.covariance[(r, c)] / (d[r] * d[c]);
                    (v * 1e6).round_ties_even() / 1e6 // NumPy's round(6)
                })
                .collect()
        })
        .collect();
    json!({"names": res.names, "matrix": matrix})
}

fn fit_entry(model: &Model, result: FitResult, toys: usize, seed: u64, scale: f64) -> Result<FitEntry, String> {
    let cov = full_covariance(model, &result) * scale;
    let yields = yields_scaled(model, &result.point, &cov, toys, seed, false, scale)?;
    Ok(FitEntry { result, yields })
}

/// Pre-fit, background-only and (unless `skip_sb`) signal-plus-background results. `toys` > 0: yield errors from
/// that many draws, seeded with `seed`. The fits report their steps through `log`.
pub fn fit_diagnostics(
    model: &Model,
    toys: usize,
    seed: u64,
    skip_sb: bool,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    fit_diagnostics_with(model, toys, seed, skip_sb, false, log)
}

/// `fit_diagnostics`; `robust`: covariances as Combine's `--robustHesse` makes them.
pub fn fit_diagnostics_with(
    model: &Model,
    toys: usize,
    seed: u64,
    skip_sb: bool,
    robust: bool,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    fit_diagnostics_scaled(model, toys, seed, skip_sb, robust, 1.0, log)
}

/// `fit_diagnostics_with`, the uncertainties of the post-fit yields from each fit's covariance times `scale`. The
/// covariance Combine draws from is Minuit's, the inverse of the Hessian times twice Minuit's error level: that
/// level is 0.5 for a likelihood, and another where Combine's fit keeps the one `FitterAlgoBase` asks for
/// (`--X-rtd MINIMIZER_no_analytic`). The fits' results are not scaled.
pub(crate) fn fit_diagnostics_scaled(
    model: &Model,
    toys: usize,
    seed: u64,
    skip_sb: bool,
    robust: bool,
    scale: f64,
    log: &dyn Fn(&str),
) -> Result<Diagnostics, String> {
    let poi = model.poi.clone();
    let n = model.names.len();
    let mut prior = DMatrix::zeros(n, n);
    for c in &model.constraints {
        prior[(c.index, c.index)] = (0.5 * (c.sigma_down + c.sigma_up)).powi(2);
    }
    // a Poisson constraint's prior width: the square root of its mean
    for &k in &model.poisson {
        prior[(k, k)] = model.initial[k].max(1.0);
    }
    // a flat nuisance (lnU, shapeU) is uniform over its range: a twelfth of the range squared
    for k in (0..n).filter(|&k| model.is_flat(k)) {
        let (lo, hi) = model.bounds[k];
        prior[(k, k)] = (hi - lo).powi(2) / 12.0;
    }
    // pre-fit: the parameters where the model starts, r = 1 (Combine's `preFitValue`)
    let prefit = yields(model, &model.with_value(&model.initial, &poi, 1.0), &prior, toys, seed, true)?;
    log("background-only fit (r = 0):");
    let mut fb = fit(model, &[(poi.clone(), 0.0)], None, log)?;
    if robust {
        crate::robust_hesse::apply(model, &mut fb, log);
    }
    let fb_point = fb.point.clone();
    let fit_b = fit_entry(model, fb, toys, seed, scale)?;
    let fit_s = if skip_sb {
        None
    } else {
        log("signal-plus-background fit (r free, >= 0):");
        let fs = fit(model, &[], None, log)?;
        let alt = fit(model, &[], Some(&fb_point), &crate::quiet)?;
        let mut fs = if alt.nll < fs.nll { alt } else { fs };
        if robust {
            crate::robust_hesse::apply(model, &mut fs, log);
        }
        Some(fit_entry(model, fs, toys, seed, scale)?)
    };
    Ok(Diagnostics {
        bins: model.bins.clone(),
        data: model.n_obs.clone(),
        names: model.names.clone(),
        prefit,
        fit_b,
        fit_s,
    })
}

/// `CreatePrePostCSV.C`'s two files from the `which` fit ("fit_b" as the framework uses): `path`, and
/// `<path without .csv>_zscore.txt`, whose path is returned. Numbers are written as C's `%g`.
pub fn prepost_csv(diag: &Diagnostics, path: &Path, which: &str) -> Result<PathBuf, String> {
    let post = diag
        .yields_of(which)
        .ok_or_else(|| format!("no {which} in these diagnostics"))?;
    let mut rows = vec![
        "RegionName BinNumber bprefit bprefit_err bpostfit bpostfit_err data data_err".to_string(),
    ];
    let mut z = Vec::new();
    for (i, b) in diag.bins.iter().enumerate() {
        let pre = diag.prefit.bins[i].total_background;
        let post = post.bins[i].total_background;
        let n = diag.data[i];
        rows.push(format!(
            "{b} 1 {} {} {} {} {} {}",
            g(pre[0], 6),
            g(pre[1], 6),
            g(post[0], 6),
            g(post[1], 6),
            g(n, 6),
            g(data_error(n), 6)
        ));
        z.push(format!(
            "{} {b} {} {} {}",
            i + 1,
            g(post[0], 6),
            g(post[1], 6),
            g(n, 6)
        ));
    }
    std::fs::write(path, rows.join("\n") + "\n").map_err(|e| format!("{}: {e}", path.display()))?;
    let text = path.to_string_lossy();
    let zpath = PathBuf::from(match text.strip_suffix(".csv") {
        Some(stem) => format!("{stem}_zscore.txt"),
        None => format!("{text}_zscore.txt"),
    });
    std::fs::write(&zpath, z.join("\n") + "\n").map_err(|e| format!("{}: {e}", zpath.display()))?;
    Ok(zpath)
}
