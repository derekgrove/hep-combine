//! The yield of every process in every bin at a point of the model, with its uncertainty: linear in the parameters,
//! or from draws of them.

use std::collections::HashMap;
use std::ops::Range;

use nalgebra::DMatrix;
use rayon::prelude::*;
use serde_json::{json, Map, Value};

use crate::fit::Rng;
use crate::matrix::columns;
use crate::model::{refill, BbBinSens, Model, NllScratch};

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

impl Yields {
    /// Whether all propagated yield uncertainties are finite (`false` when linear propagation
    /// received a non-finite / non-PD parameter covariance).
    pub fn uncertainties_finite(&self) -> bool {
        self.cells.iter().all(|c| c[1].is_finite())
            && self.bins.iter().all(|b| {
                b.total_background[1].is_finite()
                    && b.total_signal[1].is_finite()
                    && b.total[1].is_finite()
            })
    }
}

/// One integrated normalization entry in `norm_prefit` / `norm_fit_b` / `norm_fit_s` (`--saveNormalizations`):
/// the sum of a process's expected yields across all bins of its original channel, with correlated uncertainty.
#[derive(Debug, Clone, PartialEq)]
pub struct NormEntry {
    /// Original channel name (from `Model::channel_of`).
    pub channel: String,
    /// Process name.
    pub process: String,
    /// Whether this process is a signal process.
    pub is_signal: bool,
    /// Integrated yield across all bins of `channel` (including MC-stat shift).
    pub value: f64,
    /// Correlated uncertainty on `value` (from linear propagation or toy resampling).
    pub error: f64,
}

impl NormEntry {
    /// Serialize as JSON matching Combine's per-(channel, process) norm summary.
    pub fn to_json(&self) -> Value {
        json!({
            "channel": self.channel,
            "process": self.process,
            "is_signal": self.is_signal,
            "value": self.value,
            "error": self.error,
        })
    }
}

/// Process-by-process integrated yield covariance and correlation matrices within one original channel.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelProcessCovariance {
    /// Original channel name.
    pub channel: String,
    /// Processes present in `channel`, in first-seen datacard order.
    pub processes: Vec<String>,
    /// Process-by-process integrated yield covariance matrix (`n_proc x n_proc`).
    pub covariance: Vec<Vec<f64>>,
    /// Process-by-process integrated yield correlation matrix (`n_proc x n_proc`).
    pub correlation: Vec<Vec<f64>>,
}

/// Predicted yields recorded for one toy draw (`--savePredictionsPerToy`).
#[derive(Debug, Clone, PartialEq)]
pub struct ToyPrediction {
    /// Zero-based toy index.
    pub toy: usize,
    /// Total expected yield in each bin (in `Model::bins` order) for this toy draw.
    pub bin_totals: Vec<f64>,
    /// Integrated yield per `(channel, process)` for this toy draw.
    pub process_norms: Vec<(String, String, f64)>,
}

impl ToyPrediction {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        let mut norms = Map::new();
        for (channel, process, value) in &self.process_norms {
            norms.insert(format!("{channel}/{process}"), json!(value));
        }
        json!({
            "toy": self.toy,
            "bin_totals": self.bin_totals,
            "process_norms": norms,
        })
    }
}

/// Per-toy prediction traces across prefit, background-only, and (optional) signal-plus-background fits.
#[derive(Debug, Clone, PartialEq)]
pub struct ToyPredictions {
    /// Per-toy traces around pre-fit parameters.
    pub prefit: Vec<ToyPrediction>,
    /// Per-toy traces around the B-only best fit.
    pub fit_b: Vec<ToyPrediction>,
    /// Per-toy traces around the S+B best fit (when S+B was not skipped).
    pub fit_s: Option<Vec<ToyPrediction>>,
}

impl ToyPredictions {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        let stages = [
            ("prefit", Some(&self.prefit)),
            ("fit_b", Some(&self.fit_b)),
            ("fit_s", self.fit_s.as_ref()),
        ];
        let mut out = Map::new();
        for (stage, toys) in stages {
            if let Some(toys) = toys {
                out.insert(
                    stage.into(),
                    toys.iter().map(ToyPrediction::to_json).collect(),
                );
            }
        }
        Value::Object(out)
    }
}

/// Detailed yield output shared between `diagnostics` and `postfit_shapes`.
#[derive(Debug, Clone)]
pub(crate) struct DetailedYields {
    pub yields: Yields,
    pub norms: Vec<NormEntry>,
    pub process_covariances: Vec<ChannelProcessCovariance>,
    pub toy_predictions: Vec<ToyPrediction>,
    /// Why the uncertainties are NaN, if they are.
    pub cov_warning: Option<String>,
}

/// What extra summaries [`yields_detailed`] should compute alongside `Yields`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct YieldExtras {
    pub norms: bool,
    pub process_covariances: bool,
    pub toy_predictions: bool,
    /// When `true` and `toys == 0`, a non-finite or non-PSD covariance propagates `f64::NAN`
    /// uncertainties (with `cov_warning = Some(...)`) instead of
    /// returning `Err` immediately, allowing callers like `FitDiagnostics` to surface
    /// `converged = false`, explicit warnings, and `NaN` errors without blocking stationary
    /// flat-valley profile intervals while never turning `NaN` into `0.0` (`INF-01`).
    pub allow_nan_covariance: bool,
    /// With `toys`, only the errors of the bins' sums (for the linearity check): those of the cells stay 0, and
    /// `total_covariance`, which grows with the square of the number of bins of a channel, is left out.
    pub bin_totals_only: bool,
}

impl YieldExtras {
    /// Whether anything asked for is made of the integrated yields.
    fn use_norms(&self) -> bool {
        self.norms || self.process_covariances || self.toy_predictions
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
    let extras = YieldExtras::default();
    Ok(yields_detailed(model, params, cov, toys, seed, prefit, 1.0, extras)?.yields)
}

/// Exact analytic Jacobian `d(yield of cell c) / d(parameter k)` (`cells x parameters`),
/// routed through [`Model`]'s shared generic-scalar yield kernel (`ARCH-02`, `INF-15`).
pub fn jacobian(model: &Model, params: &[f64]) -> DMatrix<f64> {
    let jac = model.sparse_yield_jacobian(params);
    jac.effective_cell_jacobian(model, &[], None, true)
}

/// Exact analytic effective Jacobian `d(yield_i) / d(theta_k)` for linear uncertainty propagation
/// given parameter covariance `cov`, routed through [`Model`]'s shared yield & Barlow–Beeston-lite
/// kernel for both `GaussianBbLite` and `GammaBbLite` (`ARCH-02`, `INF-08`, `INF-15`).
///
/// Skips fixed/zero-variance columns (`cov[(k, k)] <= 0`) and, for post-fit yields (`!prefit`),
/// includes each cell's share of the profiled Barlow–Beeston-lite shift and its exact implicit
/// derivative `dx_hat_b / dtheta`.
pub fn effective_jacobian(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    prefit: bool,
) -> DMatrix<f64> {
    let is_active = |(k, (lo, hi)): (usize, &(f64, f64))| {
        cov[(k, k)].is_finite() && cov[(k, k)] > 0.0 && lo != hi
    };
    let active: Vec<bool> = model.bounds.iter().enumerate().map(is_active).collect();
    let jac = model.sparse_yield_jacobian(params);
    let mc_stat = if prefit {
        Vec::new()
    } else {
        jac.mc_stat(model)
    };
    jac.effective_cell_jacobian(model, &mc_stat, Some(&active), prefit)
}

/// Validate that a parameter covariance matrix is square, finite, and has no negative diagonal
/// variance beyond floating-point roundoff (`INF-01` / `ARCH-05`).
pub(crate) fn validate_covariance(cov: &DMatrix<f64>, scale: f64) -> Result<(), String> {
    if !scale.is_finite() || scale < 0.0 {
        return Err(format!(
            "cannot propagate yield uncertainties: invalid covariance scale {scale}"
        ));
    }
    if cov.nrows() != cov.ncols() {
        return Err(format!(
            "cannot propagate yield uncertainties: parameter covariance must be square, got {}x{}",
            cov.nrows(),
            cov.ncols()
        ));
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(
            "cannot propagate yield uncertainties: parameter covariance contains non-finite entries (Hessian not positive definite); try --robust-hesse or fix degenerate parameters"
                .into(),
        );
    }
    let variances = cov.diagonal();
    let largest = variances.iter().fold(1.0_f64, |max, v| max.max(v.abs()));
    let tolerance = 1e-12 * largest * scale.max(1.0);
    match variances.iter().position(|v| *v < -tolerance) {
        Some(k) => Err(format!(
            "cannot propagate yield uncertainties: parameter covariance has negative variance cov[({k},{k})] = {:.3e} (Hessian not positive definite)",
            variances[k]
        )),
        None => Ok(()),
    }
}

/// Square root of a propagated variance that rejects non-finite values and negative variances
/// beyond floating-point roundoff (`-1e-11 * ref_scale.max(1.0)`), never silently turning `NaN`
/// or genuinely negative variance into `0.0` (`INF-01` / `ARCH-05`).
fn checked_variance_sqrt(var: f64, ref_scale: f64) -> Result<f64, String> {
    if !var.is_finite() {
        return Err(
            "cannot propagate yield uncertainties: non-finite propagated variance (Hessian not positive definite)"
                .into(),
        );
    }
    if var < -1e-11 * ref_scale.abs().max(1.0) {
        return Err(format!(
            "cannot propagate yield uncertainties: negative propagated variance {var:.3e} (parameter covariance is not positive semi-definite)"
        ));
    }
    Ok(if var <= 0.0 { 0.0 } else { var.sqrt() })
}

/// Conditional variance $s_{x,b}^2 = \mathrm{Var}(x_b \mid \theta)$ of bin `b`'s merged
/// Barlow–Beeston-lite parameter $x_b$ (scaled by `scale` post-fit), routed through [`Model`]'s
/// shared Barlow–Beeston-lite kernel for both [`crate::model::McStatModel::GaussianBbLite`]
/// and [`crate::model::McStatModel::GammaBbLite`] (`ARCH-02`, `INF-08`).
pub(crate) fn bb_conditional_variance(
    model: &Model,
    b: usize,
    nu_b: f64,
    t_b: f64,
    prefit: bool,
    scale: f64,
) -> f64 {
    let base = model.bb_bin_sensitivity(b, nu_b, t_b, prefit).cond_var;
    if prefit {
        base
    } else {
        scale * base
    }
}

/// Compute `Yields` together with optional correlated per-(channel, process) normalizations,
/// per-channel process-by-process covariance/correlation matrices, and per-toy predictions from
/// the exact same Jacobian or single shared toy resampling loop. `scale`: post-fit, the variance of each bin's
/// MC-stat parameter is taken times it, as `cov` is taken to be the fit's covariance times it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn yields_detailed(
    model: &Model,
    params: &[f64],
    cov: &DMatrix<f64>,
    toys: usize,
    seed: u64,
    prefit: bool,
    scale: f64,
    extras: YieldExtras,
) -> Result<DetailedYields, String> {
    let n = model.names.len();
    if cov.shape() != (n, n) {
        return Err(format!(
            "cannot propagate yield uncertainties: expected {n}x{n} covariance for model, got {}x{}",
            cov.nrows(),
            cov.ncols()
        ));
    }
    if params.iter().any(|v| !v.is_finite()) {
        return Err(
            "cannot propagate yield uncertainties: parameter vector contains non-finite entries"
                .into(),
        );
    }
    let cov_warning = validate_covariance(cov, scale).err();
    let around = Central::new(model, params, prefit, scale, extras);
    let (errors, toy_predictions) = match &cov_warning {
        Some(reason) if toys > 0 || !extras.allow_nan_covariance => return Err(reason.clone()),
        Some(_) => (Errors::filled(&around, f64::NAN), Vec::new()),
        None if toys > 0 => around.drawn_errors(cov, toys, seed)?,
        None => (around.linear_errors(cov)?, Vec::new()),
    };
    let named_norms = extras.norms || extras.process_covariances;
    Ok(DetailedYields {
        yields: around.yields(&errors),
        norms: if named_norms {
            around.norm_entries(&errors)
        } else {
            Vec::new()
        },
        process_covariances: around.process_covariances(&errors),
        toy_predictions,
        cov_warning,
    })
}

/// The sums over the cells of a bin: its background processes, its signal processes, and all of them.
const BACKGROUND: usize = 0;
const SIGNAL: usize = 1;
const TOTAL: usize = 2;

/// Which cells belong to which bins, channels and integrated yields ("norms": one process over all bins of a channel).
struct Layout {
    /// Whether any bin has a Barlow-Beeston-lite parameter.
    has_mc_stat: bool,
    bin_cells: Vec<Vec<usize>>,
    /// The channels in the order of their first bin, each with its bins.
    channels: Vec<(String, Vec<usize>)>,
    channel_of: Vec<usize>,
    /// Channel, process and whether it is a signal, in the order of the first cell.
    norms: Vec<(usize, String, bool)>,
    norm_of: Vec<usize>,
    channel_norms: Vec<Vec<usize>>,
}

impl Layout {
    fn new(model: &Model) -> Self {
        let mut bin_cells = vec![Vec::new(); model.bins.len()];
        for (i, &b) in model.cell_bin.iter().enumerate() {
            bin_cells[b].push(i);
        }
        let mut channels: Vec<(String, Vec<usize>)> = Vec::new();
        let mut channel_index: HashMap<&str, usize> = HashMap::new();
        let mut channel_of = Vec::with_capacity(model.bins.len());
        for (b, name) in model.channel_of.iter().enumerate() {
            let channel = *channel_index.entry(name).or_insert_with(|| {
                channels.push((name.clone(), Vec::new()));
                channels.len() - 1
            });
            channels[channel].1.push(b);
            channel_of.push(channel);
        }
        let mut norms: Vec<(usize, String, bool)> = Vec::new();
        let mut norm_index: HashMap<(usize, &str), usize> = HashMap::new();
        let mut channel_norms = vec![Vec::new(); channels.len()];
        let mut norm_of = Vec::with_capacity(model.cells.len());
        for (i, (_, process)) in model.cells.iter().enumerate() {
            let channel = channel_of[model.cell_bin[i]];
            norm_of.push(*norm_index.entry((channel, process)).or_insert_with(|| {
                norms.push((channel, process.clone(), model.is_signal[i]));
                channel_norms[channel].push(norms.len() - 1);
                norms.len() - 1
            }));
        }
        Layout {
            has_mc_stat: model.bb.contains(&true),
            bin_cells,
            channels,
            channel_of,
            norms,
            norm_of,
            channel_norms,
        }
    }
}

/// The yields of the cells at one point of the model, and how the bins' MC-statistical shifts add to them.
#[derive(Default)]
struct Prediction {
    cells: Vec<f64>,
    /// Each cell's share of its bin's shift, as CMSHistFuncWrapper shares it: proportional to its squared error.
    shares: Vec<f64>,
    /// T_b, the MC-statistical error of each bin (0 for bins without a Barlow-Beeston-lite parameter).
    mc_error: Vec<f64>,
    /// T_b x_b, once the MC-statistical parameters x_b are known.
    shift: Vec<f64>,
    /// The yields and the shares of [`BACKGROUND`], [`SIGNAL`] and [`TOTAL`], for each bin.
    sums: [Vec<(f64, f64)>; 3],
}

impl Prediction {
    /// Go to another point, without shifts.
    fn move_to(
        &mut self,
        model: &Model,
        layout: &Layout,
        params: &[f64],
        scratch: &mut NllScratch,
    ) {
        let yields = model.yields_with_scratch(params, scratch);
        let (n_cells, n_bins) = (yields.coeffs.len(), yields.bins.len());
        self.cells.clear();
        self.cells.extend((0..n_cells).map(|i| yields.cell(i)));
        self.mc_error.clear();
        self.mc_error.extend_from_slice(yields.mc_error);
        refill(&mut self.shift, n_bins, 0.0);
        refill(&mut self.shares, n_cells, 0.0);
        for sum in &mut self.sums {
            sum.clear();
        }
        for (in_bin, &mc_error) in layout.bin_cells.iter().zip(yields.mc_error) {
            let mut of_bin = [(0.0, 0.0); 3];
            for &i in in_bin {
                let share = if mc_error > 0.0 {
                    (model.rel_err[i] * yields.coeffs[i] / mc_error).powi(2)
                } else {
                    0.0
                };
                self.shares[i] = share;
                let kind = if model.is_signal[i] {
                    SIGNAL
                } else {
                    BACKGROUND
                };
                for sum in [kind, TOTAL] {
                    of_bin[sum].0 += self.cells[i];
                    of_bin[sum].1 += share;
                }
            }
            for (sum, value) in self.sums.iter_mut().zip(of_bin) {
                sum.push(value);
            }
        }
    }

    /// The yield of cell `i`, which is in bin `b`, with its part of the shift.
    fn cell(&self, i: usize, b: usize) -> f64 {
        self.cells[i] + self.shares[i] * self.shift[b]
    }

    /// One of the sums over the cells of bin `b`, with its part of the shift.
    fn sum(&self, sum: usize, b: usize) -> f64 {
        let (cells, shares) = self.sums[sum][b];
        cells + shares * self.shift[b]
    }

    /// The integrated yields.
    fn norms(&self, model: &Model, layout: &Layout) -> Vec<f64> {
        let mut norms = vec![0.0; layout.norms.len()];
        for (i, &b) in model.cell_bin.iter().enumerate() {
            norms[layout.norm_of[i]] += self.cell(i, b);
        }
        norms
    }
}

/// The uncertainty of everything made from a [`Prediction`]; while draws are added up, sums of squared deviations.
struct Errors {
    cells: Vec<f64>,
    /// Of [`BACKGROUND`], [`SIGNAL`] and [`TOTAL`], for each bin.
    sums: [Vec<f64>; 3],
    norms: Vec<f64>,
    /// `Yields::total_covariance`; empty with `YieldExtras::bin_totals_only`.
    total_covariance: Vec<Vec<f64>>,
    /// The covariance of the integrated yields of each channel; empty without `YieldExtras::process_covariances`.
    norm_covariance: Vec<Vec<Vec<f64>>>,
}

impl Errors {
    fn filled(around: &Central, value: f64) -> Self {
        let Layout {
            channels,
            channel_of,
            channel_norms,
            norms,
            ..
        } = &around.layout;
        let total_covariance = if around.extras.bin_totals_only {
            Vec::new()
        } else {
            let row = |&c: &usize| vec![value; channels[c].1.len()];
            channel_of.iter().map(row).collect()
        };
        let norm_covariance = if around.extras.process_covariances {
            let square = |norms: &Vec<usize>| vec![vec![value; norms.len()]; norms.len()];
            channel_norms.iter().map(square).collect()
        } else {
            Vec::new()
        };
        Errors {
            cells: vec![value; around.at.cells.len()],
            sums: [(); 3].map(|_| vec![value; channel_of.len()]),
            norms: vec![value; norms.len()],
            total_covariance,
            norm_covariance,
        }
    }

    fn add(&mut self, other: &Errors) {
        let add = |to: &mut Vec<f64>, from: &Vec<f64>| {
            to.iter_mut().zip(from).for_each(|(x, y)| *x += y);
        };
        add(&mut self.cells, &other.cells);
        add(&mut self.norms, &other.norms);
        for (to, from) in self.sums.iter_mut().zip(&other.sums) {
            add(to, from);
        }
        for (to, from) in self
            .total_covariance
            .iter_mut()
            .zip(&other.total_covariance)
        {
            add(to, from);
        }
        let from = other.norm_covariance.iter().flatten();
        for (to, from) in self.norm_covariance.iter_mut().flatten().zip(from) {
            add(to, from);
        }
    }

    /// From sums over `draws` to root mean squares and mean products.
    fn average(&mut self, draws: f64) {
        let squares = [&mut self.cells, &mut self.norms];
        for square in squares.into_iter().chain(&mut self.sums).flatten() {
            *square = (*square / draws).sqrt();
        }
        let products = self.norm_covariance.iter_mut().flatten();
        for product in products.chain(&mut self.total_covariance).flatten() {
            *product /= draws;
        }
    }
}

/// The yields at the point whose uncertainties are wanted.
struct Central<'a> {
    model: &'a Model,
    params: &'a [f64],
    prefit: bool,
    extras: YieldExtras,
    layout: Layout,
    at: Prediction,
    /// The integrated yields.
    norms: Vec<f64>,
    /// The value and the width of each bin's MC-statistical parameter at fixed other parameters.
    mc_value: Vec<f64>,
    mc_width: Vec<f64>,
}

impl<'a> Central<'a> {
    fn new(
        model: &'a Model,
        params: &'a [f64],
        prefit: bool,
        scale: f64,
        extras: YieldExtras,
    ) -> Self {
        let layout = Layout::new(model);
        let mut at = Prediction::default();
        at.move_to(model, &layout, params, &mut model.new_scratch());
        let (mut mc_value, mut mc_width) = (Vec::new(), Vec::new());
        for (b, &(nu, _)) in at.sums[TOTAL].iter().enumerate() {
            let t = at.mc_error[b];
            let value = model.bb_bin_sensitivity(b, nu, t, prefit).x;
            let variance = bb_conditional_variance(model, b, nu, t, prefit, scale);
            at.shift[b] = t * value;
            mc_value.push(value);
            mc_width.push(variance.sqrt());
        }
        Central {
            norms: at.norms(model, &layout),
            model,
            params,
            prefit,
            extras,
            layout,
            at,
            mc_value,
            mc_width,
        }
    }

    /// Linear propagation: J C J^T, and the MC-statistical part, independent between bins.
    fn linear_errors(&self, cov: &DMatrix<f64>) -> Result<Errors, String> {
        let (model, layout, at) = (self.model, &self.layout, &self.at);
        let n_bins = model.bins.len();
        let mut errors = Errors::filled(self, 0.0);
        let jacobian = effective_jacobian(model, self.params, cov, self.prefit);
        if jacobian.iter().any(|v| !v.is_finite()) {
            return Err("cannot propagate yield uncertainties: non-finite yield Jacobian".into());
        }
        let mc_variance =
            |share: f64, b: usize| (share * at.mc_error[b] * self.mc_width[b]).powi(2);
        let cells = LinearRows::new(jacobian, cov);
        for (i, &b) in model.cell_bin.iter().enumerate() {
            errors.cells[i] = cells.error(i, mc_variance(at.shares[i], b))?;
        }
        for sum in [BACKGROUND, SIGNAL, TOTAL] {
            let bins = cells.summed(n_bins, |i| {
                (sum == TOTAL || model.is_signal[i] == (sum == SIGNAL)).then(|| model.cell_bin[i])
            });
            if sum == TOTAL {
                for (b, row) in errors.total_covariance.iter_mut().enumerate() {
                    let (_, channel) = &layout.channels[layout.channel_of[b]];
                    for (covariance, &c) in row.iter_mut().zip(channel) {
                        let mc = if c == b {
                            mc_variance(at.sums[TOTAL][b].1, b)
                        } else {
                            0.0
                        };
                        *covariance = bins.covariance(b, c) + mc;
                    }
                }
            }
            for (b, &(_, share)) in at.sums[sum].iter().enumerate() {
                errors.sums[sum][b] = bins.error(b, mc_variance(share, b))?;
            }
        }
        if self.extras.norms || self.extras.process_covariances {
            let norms = cells.summed(layout.norms.len(), |i| Some(layout.norm_of[i]));
            self.linear_norm_errors(&norms, &mut errors)?;
        }
        Ok(errors)
    }

    fn linear_norm_errors(&self, norms: &LinearRows, errors: &mut Errors) -> Result<(), String> {
        let (layout, shares) = (&self.layout, &self.at.shares);
        let mc_variance = |b: usize| (self.at.mc_error[b] * self.mc_width[b]).powi(2);
        let mut mc = vec![0.0; layout.norms.len()];
        for (b, cells) in layout.bin_cells.iter().enumerate() {
            for &i in cells {
                mc[layout.norm_of[i]] += shares[i] * shares[i] * mc_variance(b);
            }
        }
        for (m, mc) in mc.into_iter().enumerate() {
            errors.norms[m] = norms.error(m, mc)?;
        }
        let mut position = vec![0; layout.norms.len()];
        for (channel, matrix) in errors.norm_covariance.iter_mut().enumerate() {
            let of_channel = &layout.channel_norms[channel];
            for (row, &m) in of_channel.iter().enumerate() {
                position[m] = row;
                for (column, &k) in of_channel.iter().enumerate() {
                    matrix[row][column] = norms.covariance(m, k);
                }
            }
            // the processes of a bin share its MC-statistical parameter
            for &b in &layout.channels[channel].1 {
                for &i in &layout.bin_cells[b] {
                    for &k in &layout.bin_cells[b] {
                        let (row, column) =
                            (position[layout.norm_of[i]], position[layout.norm_of[k]]);
                        matrix[row][column] += shares[i] * shares[k] * mc_variance(b);
                    }
                }
            }
        }
        Ok(())
    }

    /// Root mean square deviations of `toys` parameter draws from the central values.
    ///
    /// Every draw has its own stream, and the draws are added up in a fixed order: in runs of `RUN` draws, each
    /// run summed in order (the runs in parallel in bounded batches), then the runs one after the other. So the
    /// result depends neither on the number of threads nor on how the work happens to be split among them, while
    /// keeping peak memory independent of `toys`.
    fn drawn_errors(
        &self,
        cov: &DMatrix<f64>,
        toys: usize,
        seed: u64,
    ) -> Result<(Errors, Vec<ToyPrediction>), String> {
        const RUN: usize = 64;
        const BATCH_RUNS: usize = 32;
        let draws = Draws::new(self, cov, seed)?;
        let mut errors = Errors::filled(self, 0.0);
        let mut predictions = Vec::new();
        for batch in (0..toys).step_by(RUN * BATCH_RUNS) {
            let runs: Vec<_> = (batch..toys.min(batch + RUN * BATCH_RUNS))
                .into_par_iter()
                .step_by(RUN)
                .map(|first| self.squares_of(&draws, first..toys.min(first + RUN)))
                .collect();
            for (squares, recorded) in runs {
                errors.add(&squares);
                predictions.extend(recorded);
            }
        }
        errors.average(toys as f64);
        Ok((errors, predictions))
    }

    /// The squared deviations of some draws from the central values, added up, and the draws' predictions if wanted.
    fn squares_of(&self, draws: &Draws, toys: Range<usize>) -> (Errors, Vec<ToyPrediction>) {
        let (model, layout, at) = (self.model, &self.layout, &self.at);
        let mut squares = Errors::filled(self, 0.0);
        let mut predictions = Vec::new();
        let mut space = DrawSpace::default();
        for toy in toys {
            let drawn = draws.prediction(toy, &mut space);
            let deviation = |sum: usize, b: usize| {
                let (cells, shares) = at.sums[sum][b];
                drawn.sum(sum, b) - cells - shares * at.shift[b]
            };
            for (sum, squares) in squares.sums.iter_mut().enumerate() {
                for (b, square) in squares.iter_mut().enumerate() {
                    *square += deviation(sum, b).powi(2);
                }
            }
            if self.extras.bin_totals_only {
                continue;
            }
            for (i, &b) in model.cell_bin.iter().enumerate() {
                let deviation = drawn.cell(i, b) - at.cells[i] - at.shares[i] * at.shift[b];
                squares.cells[i] += deviation.powi(2);
            }
            // as Combine's total_covar: products of the deviations from the central values (so the diagonal is the
            // square summed for the total's error, bit for bit)
            for (_, bins) in &layout.channels {
                let deviations: Vec<f64> = bins.iter().map(|&b| deviation(TOTAL, b)).collect();
                for (&b, x) in bins.iter().zip(&deviations) {
                    let products = squares.total_covariance[b].iter_mut();
                    products.zip(&deviations).for_each(|(sum, y)| *sum += x * y);
                }
            }
            if !self.extras.use_norms() {
                continue;
            }
            let norms = drawn.norms(model, layout);
            let deviation = |m: usize| norms[m] - self.norms[m];
            for (m, square) in squares.norms.iter_mut().enumerate() {
                *square += deviation(m).powi(2);
            }
            for (products, of_channel) in squares
                .norm_covariance
                .iter_mut()
                .zip(&layout.channel_norms)
            {
                for (row, &m) in products.iter_mut().zip(of_channel) {
                    for (product, &k) in row.iter_mut().zip(of_channel) {
                        *product += deviation(m) * deviation(k);
                    }
                }
            }
            if self.extras.toy_predictions {
                let named = |((channel, process, _), value): (&(usize, String, bool), f64)| {
                    let (channel, _) = &layout.channels[*channel];
                    (channel.clone(), process.clone(), value)
                };
                predictions.push(ToyPrediction {
                    toy,
                    bin_totals: (0..model.bins.len()).map(|b| drawn.sum(TOTAL, b)).collect(),
                    process_norms: layout.norms.iter().zip(norms).map(named).collect(),
                });
            }
        }
        (squares, predictions)
    }

    fn yields(&self, errors: &Errors) -> Yields {
        let cell = |i: usize, b: usize| [self.at.cell(i, b), errors.cells[i]];
        let sum = |sum: usize, b: usize| [self.at.sum(sum, b), errors.sums[sum][b]];
        let bin = |(b, cells): (usize, &Vec<usize>)| BinYields {
            processes: cells
                .iter()
                .map(|&i| (self.model.cells[i].1.clone(), cell(i, b)))
                .collect(),
            total_background: sum(BACKGROUND, b),
            total_signal: sum(SIGNAL, b),
            total: sum(TOTAL, b),
        };
        let cells = self.at.cells.iter().zip(&errors.cells);
        Yields {
            cells: cells.map(|(&value, &error)| [value, error]).collect(),
            bins: self.layout.bin_cells.iter().enumerate().map(bin).collect(),
            total_covariance: errors.total_covariance.clone(),
        }
    }

    fn norm_entries(&self, errors: &Errors) -> Vec<NormEntry> {
        let entry =
            |(m, (channel, process, is_signal)): (usize, &(usize, String, bool))| NormEntry {
                channel: self.layout.channels[*channel].0.clone(),
                process: process.clone(),
                is_signal: *is_signal,
                value: self.norms[m],
                error: errors.norms[m],
            };
        self.layout.norms.iter().enumerate().map(entry).collect()
    }

    fn process_covariances(&self, errors: &Errors) -> Vec<ChannelProcessCovariance> {
        let layout = &self.layout;
        let named = errors.norm_covariance.iter().enumerate();
        named
            .map(|(channel, covariance)| ChannelProcessCovariance {
                channel: layout.channels[channel].0.clone(),
                processes: layout.channel_norms[channel]
                    .iter()
                    .map(|&m| layout.norms[m].1.clone())
                    .collect(),
                covariance: covariance.clone(),
                correlation: correlation_of(covariance),
            })
            .collect()
    }
}

/// The correlation matrix of a covariance matrix, 0 where a variance is.
fn correlation_of(covariance: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let element = |a: usize, b: usize| {
        let (var_a, var_b) = (covariance[a][a], covariance[b][b]);
        if var_a <= 0.0 || var_b <= 0.0 {
            return 0.0;
        }
        (covariance[a][b] / (var_a * var_b).sqrt()).clamp(-1.0, 1.0)
    };
    let n = covariance.len();
    let row = |a: usize| (0..n).map(|b| element(a, b)).collect();
    (0..n).map(row).collect()
}

/// Quantities linear in the parameters: a row of the Jacobian J for each, and J C.
struct LinearRows<'a> {
    jacobian: DMatrix<f64>,
    cov: &'a DMatrix<f64>,
    with_cov: DMatrix<f64>,
}

impl<'a> LinearRows<'a> {
    fn new(jacobian: DMatrix<f64>, cov: &'a DMatrix<f64>) -> Self {
        LinearRows {
            with_cov: &jacobian * cov,
            jacobian,
            cov,
        }
    }

    /// `n` sums of these quantities: quantity `i` is part of sum `into(i)`.
    fn summed(&self, n: usize, into: impl Fn(usize) -> Option<usize>) -> Self {
        let mut jacobian = DMatrix::zeros(n, self.jacobian.ncols());
        for (i, row) in self.jacobian.row_iter().enumerate() {
            if let Some(sum) = into(i) {
                let mut sum = jacobian.row_mut(sum);
                sum += row;
            }
        }
        LinearRows::new(jacobian, self.cov)
    }

    fn covariance(&self, a: usize, b: usize) -> f64 {
        self.with_cov.row(a).dot(&self.jacobian.row(b))
    }

    /// The error of quantity `a`, which has the variance `mc` of its own besides.
    fn error(&self, a: usize, mc: f64) -> Result<f64, String> {
        let term = |k: usize| self.jacobian[(a, k)].powi(2) * self.cov[(k, k)].abs();
        let ref_scale = (0..self.cov.nrows()).map(term).sum::<f64>() + mc;
        checked_variance_sqrt(self.covariance(a, a) + mc, ref_scale)
    }
}

/// Draws of the parameters, as Combine's FitDiagnostics makes them.
///
/// Post-fit it draws from the fit's covariance. Pre-fit it draws each parameter from its constraint taken as a
/// density of the parameter (`FitDiagnostics::ToySampler`, the nuisance pdf's `generate`). For a Gaussian constraint
/// that is the same normal draw. For a Poisson constraint with `gobs` events (a gmN line, a per-process MC-statistics
/// parameter) it is a gamma density of shape `gobs + 1`: mean and variance `gobs + 1`, not a normal one around
/// `gobs`. A flat nuisance (lnU, shapeU) has a uniform density over its range.
struct Draws<'a> {
    around: &'a Central<'a>,
    seed: u64,
    /// The parameters with a variance.
    free: Vec<usize>,
    /// F with F F^T their covariance.
    factor: DMatrix<f64>,
    /// What a normal draw is made around: the fit's point, and pre-fit, for a Gaussian constraint, its observable,
    /// which is where the parameter starts unless it was set by hand.
    centre: Vec<f64>,
    gamma: Vec<usize>,
    flat: Vec<usize>,
    /// For each bin, the slope of the best value of its MC-statistical parameter in every free parameter; empty if
    /// it has none.
    mc_slopes: Vec<Vec<f64>>,
}

/// The memory of one draw after the other.
#[derive(Default)]
struct DrawSpace {
    normal: Vec<f64>,
    deviation: Vec<f64>,
    point: Vec<f64>,
    drawn: Prediction,
    scratch: NllScratch,
}

impl<'a> Draws<'a> {
    fn new(around: &'a Central<'a>, cov: &DMatrix<f64>, seed: u64) -> Result<Self, String> {
        let (model, prefit) = (around.model, around.prefit);
        let free: Vec<usize> = (0..cov.nrows()).filter(|&k| cov[(k, k)] > 0.0).collect();
        let mut centre = around.params.to_vec();
        if prefit {
            for c in &model.constraints {
                centre[c.index] = model.gobs[c.index];
            }
        }
        let drawn_prefit = |is_kind: &dyn Fn(usize) -> bool| -> Vec<usize> {
            free.iter()
                .copied()
                .filter(|&k| prefit && is_kind(k))
                .collect()
        };
        Ok(Draws {
            around,
            seed,
            factor: covariance_factor(cov, &free)?,
            centre,
            gamma: drawn_prefit(&|k| model.poisson.contains(&k)),
            flat: drawn_prefit(&|k| model.is_flat(k)),
            mc_slopes: if prefit {
                vec![Vec::new(); model.bins.len()]
            } else {
                mc_slopes(model, around.params, &free)
            },
            free,
        })
    }

    /// The yields of draw number `toy`.
    fn prediction<'s>(&self, toy: usize, space: &'s mut DrawSpace) -> &'s Prediction {
        let Central {
            model,
            params,
            layout,
            mc_value,
            mc_width,
            ..
        } = self.around;
        let DrawSpace {
            normal,
            deviation,
            point,
            drawn,
            scratch,
        } = space;
        let stream = self
            .seed
            .wrapping_mul(1_000_003)
            .wrapping_add(toy as u64 + 1);
        let mut rng = Rng::new(stream);
        normal.clear();
        normal.extend(self.free.iter().map(|_| rng.normal(0.0, 1.0)));
        refill(deviation, self.free.len(), 0.0);
        for (column, z) in columns(&self.factor).zip(&*normal) {
            for (sum, f) in deviation.iter_mut().zip(column) {
                *sum += f * z;
            }
        }
        point.clear();
        point.extend_from_slice(params);
        let mut set = |k: usize, value: f64| {
            let (lo, hi) = model.bounds[k];
            point[k] = value.clamp(lo, hi);
        };
        for (&k, by) in self.free.iter().zip(&*deviation) {
            set(k, self.centre[k] + by);
        }
        // the gamma and flat draws have streams of their own, so that the others are the same with or without them
        let mut gamma_rng = Rng::new(stream ^ 0x5851_F42D_4C95_7F2D);
        for &k in &self.gamma {
            set(k, gamma_rng.gamma(model.gobs[k] + 1.0));
        }
        let mut flat_rng = Rng::new(stream ^ 0x2545_F491_4F6C_DD1D);
        for &k in &self.flat {
            let (lo, hi) = model.bounds[k];
            set(k, lo + (hi - lo) * flat_rng.uniform());
        }
        // The MC-stat parameters: at their constraint's centre pre-fit, post-fit following the other parameters along
        // their slopes; a normal deviation around that, without a range (Combine makes them in -7 to 7 and takes the
        // range away for the fit and its draws, as it does for every Gaussian-constrained nuisance:
        // FitterAlgoBase::optimizeBounds; a fit can end beyond 7). The bin's error is the one of this draw's yields,
        // and so is each process's share of the shift (CMSHistErrorPropagator computes both from the processes'
        // current normalisations).
        drawn.move_to(model, layout, point, scratch);
        if !layout.has_mc_stat {
            return drawn;
        }
        for (b, shift) in drawn.shift.iter_mut().enumerate() {
            let own = rng.normal(0.0, 1.0) * mc_width[b];
            let slopes = self.mc_slopes[b].iter().zip(&*deviation);
            let followed: f64 = slopes.map(|(slope, by)| slope * by).sum();
            *shift = drawn.mc_error[b] * (mc_value[b] + followed + own);
        }
        drawn
    }
}

/// F with F F^T the covariance of the parameters `free`: its Cholesky factor, or for a covariance without full rank
/// (one conditioned on a parameter, for example) its scaled eigenvectors.
fn covariance_factor(cov: &DMatrix<f64>, free: &[usize]) -> Result<DMatrix<f64>, String> {
    let n = free.len();
    let sub = DMatrix::from_fn(n, n, |r, c| {
        cov[(free[r], free[c])] + if r == c { 1e-12 } else { 0.0 }
    });
    if let Some(cholesky) = sub.clone().cholesky() {
        return Ok(cholesky.l());
    }
    let mut eigen = ((&sub + sub.transpose()) * 0.5).symmetric_eigen();
    let values = &eigen.eigenvalues;
    let tolerance = 1e-6 * values.iter().copied().fold(1.0, f64::max);
    if values.iter().any(|v| !v.is_finite() || *v < -tolerance) {
        return Err("toys: the covariance is not positive definite".into());
    }
    for (mut vector, value) in eigen.eigenvectors.column_iter_mut().zip(values.iter()) {
        vector *= if *value > 0.0 { value.sqrt() } else { 0.0 };
    }
    Ok(eigen.eigenvectors)
}

/// How the best value of each bin's MC-statistical parameter follows every parameter in `free` (none: no slopes).
///
/// Combine's MC-statistics parameters are parameters of its fit like the others, and one normal draw from the fit's
/// covariance gives them all. Here each bin's parameter is at its best value for the other parameters, so the same
/// draw is: its best value at the fit, plus its exact analytic slope in every free parameter times that parameter's
/// deviation, plus a normal deviation of its own width (ARCH-02 / INF-15).
fn mc_slopes(model: &Model, params: &[f64], free: &[usize]) -> Vec<Vec<f64>> {
    let jacobian = model.sparse_yield_jacobian(params);
    let mut position = vec![None; model.names.len()];
    for (at, &k) in free.iter().enumerate() {
        position[k] = Some(at);
    }
    let slopes_of = |(b, bin): (usize, BbBinSens)| {
        let mut slopes = vec![0.0; free.len()];
        for (by, derivatives) in [
            (bin.dx_dv, &jacobian.bin_dv[b]),
            (bin.dx_dt, &jacobian.bin_dt[b]),
        ] {
            for &(k, derivative) in derivatives.iter().filter(|_| by != 0.0) {
                if let Some(at) = position[k] {
                    slopes[at] += by * derivative;
                }
            }
        }
        if slopes.iter().all(|&slope| slope == 0.0) {
            slopes.clear();
        }
        slopes
    };
    let bins = jacobian.mc_stat(model);
    bins.into_iter().enumerate().map(slopes_of).collect()
}
