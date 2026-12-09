//! The likelihood of a counting datacard, as Combine builds it, with an analytic gradient.
//!
//! ```text
//! nu_c(theta) = rate_c * exp( sum_k f(theta_k; kappa_ck) ) * prod(rateParams on c) * (r if c is signal)
//! nu_b        = sum of nu_c over the cells c of bin b
//! NLL(theta)  = sum_b [ nu_b - n_b log nu_b ]  +  sum_k theta_k^2 / 2  +  param constraints
//! ```
//!
//! f is Combine's asymmetric log-normal (`CombineMathFuncs.h` `logKappaForX`, v10.3.1):
//!
//! ```text
//! |theta| >= 0.5:  f = theta * (log kappa_up if theta >= 0 else -log kappa_down)
//! |theta| <  0.5:  f = theta * (avg + halfdiff * h(2 theta)),  h(x) = (3x^5 - 10x^3 + 15x) / 8
//! ```
//!
//! with avg, halfdiff the mean and half-difference of log kappa_up and -log kappa_down. A symmetric kappa is
//! (1/kappa, kappa), for which f = theta * log kappa everywhere.
//!
//! Parameters are one vector: `[lnN nuisances..., rateParams..., r]`. Constants (the n_b log n_b terms) are left
//! out, so NLL values differ from Combine's by a constant; differences and minima do not.
//!
//! autoMCStats, "Barlow-Beeston lite" (`CMSHistErrorPropagator.cc`, v10.3.1): a bin b gets one parameter x_b,
//!
//! ```text
//! nu_b = sum_c nu_c + T_b x_b,   T_b = sqrt( sum_c (rel_c nu_c)^2 ),   constraint x_b^2 / 2,
//! ```
//!
//! where rel_c is the relative MC error of cell c (histogram error / content), so each process's MC error scales
//! with its current normalisation. x_b is profiled in closed form (Combine's analytic Barlow-Beeston): it solves
//! `x^2 + x (T + V/T) + (V - n) = 0` (the larger root), V = sum_c nu_c.
//! Which bins get one: Combine decides at setup, from the pre-fit yields with signal left out unless
//! include-signal: no parameter if the error is 0; per-process parameters if round(sum^2 / err^2) <= threshold
//! (not supported here yet: an error names the bins); otherwise x_b.
//!
//! A bin observing 0 events may reach expectation 0 (the MC-stat parameter's boundary); its term is then mu, with
//! no log.
//!
//! Global observables (Combine's name): each Gaussian constraint is centred on one, `gobs` (its mean for real data),
//! and each Barlow-Beeston-lite parameter on its own, `bb_gobs` (0 for real data). An Asimov dataset made after a fit
//! moves them to the fitted values; the constraints become (theta - g)^2 / 2 and (x - g_b)^2 / 2, and x_b then solves
//! `x^2 + x (T + V/T - g_b) + (V - n - g_b V/T) = 0`. [`Model::with_data`] makes such a dataset's model.

use crate::datacard::{matches, AutoMcStats, Datacard};

/// The smoothstep of Combine's interpolation, h(x) = (3x^5 - 10x^3 + 15x) / 8: h(±1) = ±1, h'(±1) = h''(±1) = 0.
pub fn h(x: f64) -> f64 {
    0.125 * x * (x * x * (3.0 * x * x - 10.0) + 15.0)
}

/// The derivative of `h`.
pub fn dh(x: f64) -> f64 {
    0.125 * (15.0 * x.powi(4) - 30.0 * x * x + 15.0)
}

/// NumPy's `maximum`: NaN if either is NaN (`f64::max` would drop it).
fn np_maximum(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Numerically stable computation of $\phi(u) = u - \ln(1 + u)$ for $u > -1$.
///
/// Uses a 12-term Horner Taylor series when $|u| < 0.05$ so small deviations $|u| \ll 1$
/// (large $m_b$ in Gamma Barlow–Beeston or $n_b \sim 10^8$ in saturated Poisson NLL) retain
/// full 53-bit precision with zero catastrophic cancellation.
pub(crate) fn phi_u(u: f64) -> f64 {
    if u.abs() < 0.05 {
        let p = 1.0 / 2.0
            + u * (-1.0 / 3.0
                + u * (1.0 / 4.0
                    + u * (-1.0 / 5.0
                        + u * (1.0 / 6.0
                            + u * (-1.0 / 7.0
                                + u * (1.0 / 8.0
                                    + u * (-1.0 / 9.0
                                        + u * (1.0 / 10.0
                                            + u * (-1.0 / 11.0
                                                + u * (1.0 / 12.0 - u / 13.0))))))))));
        u * u * p
    } else {
        u - u.ln_1p()
    }
}

/// Cancellation-free Gamma/Poisson KL term $\beta - \beta_g - \beta_g \ln(\beta / \beta_g)$
/// for $\beta > 0$, $\beta_g > 0$, given $\delta = \beta - \beta_g$.
#[inline]
pub(crate) fn gamma_kl(beta: f64, beta_g: f64, delta: f64) -> f64 {
    let u = delta / beta_g;
    if u.abs() < 0.05 {
        beta_g * phi_u(u)
    } else {
        delta - beta_g * (beta / beta_g).ln()
    }
}

/// Cancellation-free $\ln(\beta / \beta_g)$ for $\beta > 0$, $\beta_g > 0$, given $\delta = \beta - \beta_g$.
#[inline]
pub(crate) fn safe_ln_ratio(beta: f64, beta_g: f64, delta: f64) -> f64 {
    let u = delta / beta_g;
    if u.abs() < 0.05 {
        u.ln_1p()
    } else {
        (beta / beta_g).ln()
    }
}

/// Per-bin Poisson data NLL: raw $\mu - n \ln \mu$ when `saturated = false`, or exact
/// cancellation-free deviance $(\mu - n) - n \ln(\mu / n)$ when `saturated = true`.
#[inline]
fn data_bin_nll(mu: f64, n: f64, saturated: bool) -> f64 {
    if n == 0.0 {
        mu
    } else if saturated {
        let u = (mu - n) / n;
        if u.abs() < 0.05 {
            n * phi_u(u)
        } else {
            (mu - n) - n * (mu / n).ln()
        }
    } else {
        mu - n * mu.ln()
    }
}

/// One lnN nuisance's effects: the cells it touches and, for each, log kappa_up, -log kappa_down, and their mean
/// and half-difference (one array per quantity, so a pass over the cells reads only what it uses).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct LnNColumn {
    /// Indices into `Model::cells`, ascending (u32 keeps the arrays the evaluation streams through small).
    pub cells: Vec<u32>,
    /// log kappa_up.
    pub log_hi: Vec<f64>,
    /// -log kappa_down.
    pub log_lo: Vec<f64>,
    /// (log_hi + log_lo) / 2.
    pub avg: Vec<f64>,
    /// (log_hi - log_lo) / 2.
    pub halfdiff: Vec<f64>,
}

/// How one nuisance's value enters the exponent of every cell it touches: f = avg a + halfdiff b + log_hi c +
/// log_lo d, and df/dtheta = avg da + halfdiff db + log_hi dc + log_lo dd. Within |theta| < 0.5 only (a, b) are
/// non-zero, beyond it only c (theta >= 0) or d (theta < 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coefficients {
    /// Coefficient of avg in f: theta inside |theta| < 0.5.
    pub a: f64,
    /// Coefficient of halfdiff in f: theta h(2 theta) inside |theta| < 0.5.
    pub b: f64,
    /// Coefficient of log kappa_up in f: theta when theta >= 0.5.
    pub c: f64,
    /// Coefficient of -log kappa_down in f: theta when theta <= -0.5.
    pub d: f64,
    /// d a / d theta.
    pub da: f64,
    /// d b / d theta = h(2 theta) + 2 theta h'(2 theta).
    pub db: f64,
    /// d c / d theta.
    pub dc: f64,
    /// d d / d theta.
    pub dd: f64,
}

impl Coefficients {
    /// The coefficients at `theta`.
    pub fn at(theta: f64) -> Self {
        let zero = Coefficients {
            a: 0.0,
            b: 0.0,
            c: 0.0,
            d: 0.0,
            da: 0.0,
            db: 0.0,
            dc: 0.0,
            dd: 0.0,
        };
        if theta.abs() < 0.5 {
            let x = 2.0 * theta;
            Coefficients {
                a: theta,
                b: theta * h(x),
                da: 1.0,
                db: h(x) + x * dh(x),
                ..zero
            }
        } else if theta >= 0.0 {
            Coefficients {
                c: theta,
                dc: 1.0,
                ..zero
            }
        } else {
            Coefficients {
                d: theta,
                dd: 1.0,
                ..zero
            }
        }
    }
}

impl LnNColumn {
    /// Combine's `logKappaForX` at `theta` for the `i`-th cell of this nuisance: the exponent f(theta) it adds to
    /// the cell's yield, and df/dtheta.
    pub fn log_kappa(&self, i: usize, theta: f64) -> (f64, f64) {
        let k = Coefficients::at(theta);
        let f = self.avg[i] * k.a
            + self.halfdiff[i] * k.b
            + self.log_hi[i] * k.c
            + self.log_lo[i] * k.d;
        let df = self.avg[i] * k.da
            + self.halfdiff[i] * k.db
            + self.log_hi[i] * k.dc
            + self.log_lo[i] * k.dd;
        (f, df)
    }
}

/// Sample a bifurcated Gaussian with mode `mode`, left width `sigma_left` (`x < mode`),
/// and right width `sigma_right` (`x >= mode`).
///
/// Matches ROOT/Combine's `RooBifurGauss` density:
/// `p(x) ∝ exp(-(x - mode)^2 / (2 sigma_left^2))` for `x < mode`,
/// `p(x) ∝ exp(-(x - mode)^2 / (2 sigma_right^2))` for `x >= mode`,
/// which places probability mass `sigma_left / (sigma_left + sigma_right)` below `mode`
/// and `sigma_right / (sigma_left + sigma_right)` above `mode`.
pub fn sample_bifur_gauss(
    mode: f64,
    sigma_left: f64,
    sigma_right: f64,
    rng: &mut crate::fit::Rng,
) -> f64 {
    if (sigma_left - sigma_right).abs() <= 1e-12 * sigma_left.max(sigma_right).max(1.0) {
        return rng.normal(mode, sigma_right);
    }
    let p_left = sigma_left / (sigma_left + sigma_right);
    let z = rng.normal(0.0, 1.0).abs();
    if rng.uniform() < p_left {
        mode - sigma_left * z
    } else {
        mode + sigma_right * z
    }
}

/// A Gaussian (or asymmetric bifurcated Gaussian) constraint on parameter `index`:
/// mean, sigma below the mean, sigma above.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Constraint {
    /// The constrained parameter (index into `Model::names`).
    pub index: usize,
    /// Mean of the Gaussian.
    pub mean: f64,
    /// Its width below the mean.
    pub sigma_down: f64,
    /// Its width above the mean.
    pub sigma_up: f64,
}

impl Constraint {
    /// Whether this constraint has unequal downward and upward widths (asymmetric `param` / `RooBifurGauss`).
    pub fn is_asymmetric(&self) -> bool {
        (self.sigma_down - self.sigma_up).abs() > 1e-12 * self.sigma_down.max(self.sigma_up).max(1.0)
    }

    /// Constraint NLL contribution `0.5 * ((value - gobs) / sigma)^2` and derivative wrt `value`.
    pub fn nll_and_grad(&self, value: f64, gobs: f64) -> (f64, f64) {
        let d = value - gobs;
        let s = if d >= 0.0 { self.sigma_up } else { self.sigma_down };
        (0.5 * (d / s).powi(2), d / (s * s))
    }

    /// Draw a parameter value from this constraint PDF centered at global observable `centre`
    /// (left width `sigma_down`, right width `sigma_up`).
    pub fn sample_param(&self, centre: f64, rng: &mut crate::fit::Rng) -> f64 {
        sample_bifur_gauss(centre, self.sigma_down, self.sigma_up, rng)
    }

    /// Draw a frequentist toy global observable given fixed parameter value `param_val`.
    ///
    /// Matches Combine's `RooBifurGauss(n, n_In, sigma_down, sigma_up)` (`ModelTools.py:688-702`):
    /// because the kernel uses `sigma_down` when `n < n_In` (`n_In > n`) and `sigma_up` when
    /// `n >= n_In` (`n_In <= n`), fluctuating `n_In` at fixed `n = param_val` swaps left/right widths!
    pub fn sample_gobs(&self, param_val: f64, rng: &mut crate::fit::Rng) -> f64 {
        sample_bifur_gauss(param_val, self.sigma_up, self.sigma_down, rng)
    }
}

/// How a cell's expected yield is scaled by the physics model (POIs or derived expressions).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldScale {
    /// Unscaled (multiplier `1.0`, e.g. backgrounds in `defaultModel`).
    One,
    /// Multiplied directly by parameter `Model::names[k]` (e.g. `r` for signal in `defaultModel`).
    Param(usize),
    /// Multiplied by `Model::yield_exprs[e]` (arbitrary differentiable formula of model parameters).
    Expr(usize),
}

/// A differentiable expression referenced by [`YieldScale::Expr`].
#[derive(Debug, Clone)]
pub struct YieldExpr {
    pub name: String,
    pub expr: crate::formula::Expr,
    /// Parameter indices into `Model::names` for `@0`, `@1`, ...
    pub args: Vec<usize>,
}

/// A formula-based Gaussian constraint (`<name> constr <formula> <args> <sigma>`),
/// contributing `0.5 * (f(args) / sigma)^2` to the NLL with exact analytic gradient.
#[derive(Debug, Clone)]
pub struct FormulaConstraint {
    pub name: String,
    pub expr: crate::formula::Expr,
    /// Parameter indices into `Model::names` for `@0`, `@1`, ...
    pub args: Vec<usize>,
    /// Gaussian width `sigma > 0`.
    pub sigma: f64,
}

/// Merged per-bin MC statistical uncertainty model for `autoMCStats` (`REV-STAT-08`).
///
/// - [`McStatModel::GaussianBbLite`] (default): CMS Combine's exact Gaussian Barlow–Beeston-lite
///   (`CMSHistErrorPropagator`), with additive shift $\mu_b = V_b + T_b x_b$ and Gaussian
///   constraint $\tfrac{1}{2}(x_b - g_b)^2$.
/// - [`McStatModel::GammaBbLite`]: multiplicative Gamma/Poisson Barlow–Beeston-lite with
///   effective MC count $m_b = V_b^2 / T_b^2$, strictly positive expected yield
///   $\mu_b = V_b \beta_b$, and exact Poisson/Gamma constraint
///   $m_b(\beta_b - \beta_{g,b} - \beta_{g,b} \ln(\beta_b / \beta_{g,b}))$ (reducing to
///   $m_b(\beta_b - 1 - \ln \beta_b)$ at $g_b = 0$). Smooth everywhere (no kink at $n_b = 0$
///   or large $T_b / V_b$), converging asymptotically to `GaussianBbLite` as $m_b \to \infty$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
pub enum McStatModel {
    #[default]
    GaussianBbLite,
    GammaBbLite,
}

/// The likelihood of one datacard.
#[derive(Debug, Clone)]
pub struct Model {
    /// Channel names, as in the card.
    pub bins: Vec<String>,
    /// (bin, process) of each cell, in the order of the rate line.
    pub cells: Vec<(String, String)>,
    /// The bin of each cell (index into `bins`).
    pub cell_bin: Vec<usize>,
    /// The rate line.
    pub rate: Vec<f64>,
    /// Whether each cell is a signal process (scaled by r).
    pub is_signal: Vec<bool>,
    /// Observed count of each bin.
    pub n_obs: Vec<f64>,
    /// Names of the lnN nuisances (the first `n_lnn` parameters).
    pub lnn_names: Vec<String>,
    /// The effects of each lnN nuisance, in the order of `lnn_names`.
    pub lnn: Vec<LnNColumn>,
    /// Names of the rateParams (the next `n_rp` parameters).
    pub rp_names: Vec<String>,
    /// For each cell, the rateParams scaling it (indices into `rp_names`, ascending).
    pub cell_rate_params: Vec<Vec<usize>>,
    /// For each rateParam, the cells it scales (ascending).
    pub rate_param_cells: Vec<Vec<usize>>,
    /// The parameter of interest's name (`r`), always the last parameter.
    pub poi: String,
    /// All parameter names: lnN nuisances, rateParams, then the POI.
    pub names: Vec<String>,
    /// Number of lnN nuisances.
    pub n_lnn: usize,
    /// Number of rateParams.
    pub n_rp: usize,
    /// Starting values: 0 for nuisances, each rateParam's initial value, r = 1.
    pub initial: Vec<f64>,
    /// (min, max) of each parameter; infinite where unbounded. r is kept >= 0, as in Combine.
    pub bounds: Vec<(f64, f64)>,
    /// Gaussian constraints: every lnN nuisance (0, 1), then the param lines (on any parameter).
    pub constraints: Vec<Constraint>,
    /// The global observable of every parameter (the centre of its constraint; 0 for unconstrained ones).
    pub gobs: Vec<f64>,
    /// The range of every parameter's global observable: none as a model is built; `with_combine_ranges` sets
    /// Combine's. An observable moved to a fitted value stays in it, and one drawn for a toy is drawn within it.
    pub gobs_bounds: Vec<(f64, f64)>,
    /// Bins with a Barlow-Beeston-lite parameter.
    pub bb: Vec<bool>,
    /// The range of every bin's parameter, -top to top: `None` for no range, which is what the fits of
    /// FitDiagnostics and MultiDimFit have in Combine; `with_combine_ranges` sets Combine's 7.
    pub bb_range: Option<f64>,
    /// The global observable of each bin's Barlow-Beeston-lite parameter (0 for real data).
    pub bb_gobs: Vec<f64>,
    /// Relative MC error of each cell (histogram error / content; 0 without one).
    pub rel_err: Vec<f64>,
    /// The card's nuisance groups (name and members, in the order first defined).
    pub groups: Vec<(String, Vec<String>)>,
    /// The parameters no fit moves: those the card holds constant (an `extArg` with `[const]`) and those nothing
    /// depends on (an `extArg` no formula uses, a `rateParam` none of whose bins has its process), which are no
    /// parameters of Combine's likelihood. Every fit holds them at their initial values, and no draw moves them.
    pub constant: Vec<usize>,
    /// The top of the range a `param` line on `r` gives the signal strength: `hep-combine combine` keeps r below it in
    /// its fits, as Combine does (limits and significance widen r's range, there as here). `None` without the line.
    pub r_max: Option<f64>,
    /// Templates of channels with histograms; a cell in none has unit shape 1.
    pub templates: Vec<Template>,
    /// Parameters with a Poisson constraint (gmN, per-process MC statistics): In = gobs, as Combine's noRounding Poisson.
    pub poisson: Vec<usize>,
    /// Per-process MC-statistics parameters.
    pub cell_stats: Vec<CellStat>,
    /// rateParams defined by formulas.
    pub formulas: Vec<Formula>,
    /// The channel of each bin (differs from `bins` when a channel holds several histogram bins).
    pub channel_of: Vec<String>,
    /// Indices of the parameters of interest into `names` (default `[r_idx]`; `poi` stays synced with `names[pois[0]]`).
    pub pois: Vec<usize>,
    /// Per-cell physics-model yield multiplier (default `Param(r_idx)` for signal cells and `One` for backgrounds).
    pub cell_yield_scale: Vec<YieldScale>,
    /// Differentiable yield expressions referenced by [`YieldScale::Expr`].
    pub yield_exprs: Vec<YieldExpr>,
    /// Channel mask per expanded bin: when `true`, skips the bin's data Poisson NLL/gradient contribution while
    /// keeping constraints and yields active (`--channel-masks` / `mask_<ch>=1`).
    pub channel_mask: Vec<bool>,
    /// Combine's `CMSHistErrorPropagator` name for each bin's merged BB-lite parameter (`prop_bin<channel>_bin<idx>`).
    pub bb_names: Vec<String>,
    /// Initial / post-fit value for each bin's merged BB-lite parameter (default `0.0`; used when freezing a BB bin).
    pub bb_initial: Vec<f64>,
    /// Optional per-bin range override for merged BB-lite parameters (from `--setParameterRanges`); falls back to `bb_range`.
    pub bb_bounds: Vec<Option<(f64, f64)>>,
    /// Frozen value for each bin's merged BB-lite parameter: when `Some(val)`, bypasses analytic quadratic profiling
    /// and holds the BB shift at `val` (`CMSHistErrorPropagator.cc:234`).
    pub bb_frozen: Vec<Option<f64>>,
    /// Formula-based Gaussian constraints (`constr` directives), evaluated as `0.5 * (f(args) / sigma)^2`.
    pub formula_constraints: Vec<FormulaConstraint>,
    /// Parameter indices whose Gaussian or Poisson constraint is ignored (e.g. when promoted to a POI via
    /// `--redefineSignalPOIs`, matching Combine's `ignoreConstraint` attribute).
    pub ignored_constraints: Vec<usize>,
    /// Whether unconstrained bounded parameters (`rateParam`/`extArg`/`flatParam`) receive a uniform prior over their
    /// bounds (`--X-assign-flatParam-prior`).
    pub flat_param_prior: bool,
    /// Optional custom RooFit-style attributes per parameter (parallel to `names`), queried by `--freezeWithAttributes`
    /// in addition to built-in attributes (`group_*`, `flatParam`, `optimizeBounds`, etc.).
    pub param_attributes: Vec<Vec<String>>,
    /// Merged per-bin `autoMCStats` statistical model (`GaussianBbLite` by default for Combine parity;
    /// `GammaBbLite` for exact multiplicative Gamma/Poisson Barlow–Beeston, `REV-STAT-08`).
    pub mc_stat_model: McStatModel,
}

/// How a template's bins relate to its rate: Combine's binned evaluation paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateMode {
    /// Plain channels (`FastVerticalInterpHistPdf2`): morph the unit-normalised density, crop at 1e-9, renormalise.
    Density,
    /// Channels with autoMCStats `hist-mode=1` (`CMSHistFunc`): morph in events (Up/Down scaled to nominal integral,
    /// norm factored into `AsymPow`), crop at 1e-9, no renormalisation for additive morphing.
    Events,
    /// Channels with autoMCStats `hist-mode=2` (`CMSHistFunc` unnormalized): Up/Down templates carry their own
    /// normalization directly (no `AsymPow` extra norm), cropped at 1e-9, never renormalised.
    Unnormalized,
}

/// One shape systematic of a template.
#[derive(Debug, Clone)]
pub struct Morph {
    pub name: String,
    /// Index of its nuisance (resolved by `Model::build`).
    pub param: usize,
    pub scale: f64,
    /// The range of the smooth interpolation.
    pub region: f64,
    /// hi - lo and hi + lo per bin.
    pub diff: Vec<f64>,
    pub sum: Vec<f64>,
}

/// The bins of one (channel, process), with its shape systematics.
#[derive(Debug, Clone)]
pub struct Template {
    pub cells: Vec<usize>,
    pub h0: Vec<f64>,
    pub morphs: Vec<Morph>,
    pub mode: TemplateMode,
    /// `shapeN`: morph in log space.
    pub log: bool,
    /// The nominal integral.
    pub integral: f64,
    /// MC error per bin in the units of the coefficient.
    pub err: Vec<f64>,
}

/// Combine's smooth step S(x; R) and its derivative.
fn smooth(x: f64, r: f64) -> (f64, f64) {
    if x.abs() >= r {
        (x.signum(), 0.0)
    } else {
        let u = x / r;
        let u2 = u * u;
        (0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0), 1.875 * (1.0 - u2).powi(2) / r)
    }
}

/// Compact forward state of a [`Template`] cached during [`Model::nll_and_grad`] so all `M`
/// shape-morph gradients are computed in a single $O(M B)$ reverse-mode adjoint pass.
struct TemplateAdjoint {
    /// Unit shape per bin `f_b` (length `B`).
    f: Vec<f64>,
    /// Local derivative `dv_b / d(h_raw_b)` per bin (length `B`):
    /// - `log` (`shapeN`): `v_b` (`h0[b] * exp(h_raw[b])` when `h0[b] > 0`, else `0.0`)
    /// - vertical (`!log`): `0.0` when cropped (`h0[b] + h_raw[b] < 1e-9`), else `1.0`
    dv_dhraw: Vec<f64>,
    /// Effective smooth weight `s_k + x_k * ds_k` per morph `k` (length `M`), so
    /// `d(h_raw_b) / d(theta_{m_k}) = 0.5 * m_k.scale * (m_k.diff[b] + s_eff_k * m_k.sum[b])`.
    morph_s_eff: Vec<f64>,
    /// Normalization denominator (`sum_b v_b` when `renormalise`, else `self.integral`).
    denom: f64,
    /// Whether `f` is renormalized by `sum_b v_b`.
    renormalise: bool,
}

impl Template {
    /// The unit shape f per bin (ν = coefficient x f) at `params`, and with `seed` = Some(morph) its derivative in
    /// that morph's nuisance.
    pub fn shape(&self, params: &[f64], seed: Option<usize>) -> (Vec<f64>, Vec<f64>) {
        let n = self.h0.len();
        let mut h = vec![0.0; n];
        let mut dh = vec![0.0; n];
        // the sum of the morphs' terms, in events (or log events)
        for (k, m) in self.morphs.iter().enumerate() {
            let x = m.scale * params[m.param];
            let (s, ds) = smooth(x, m.region);
            for b in 0..n {
                h[b] += 0.5 * x * (m.diff[b] + s * m.sum[b]);
                if seed == Some(k) {
                    dh[b] = m.scale * 0.5 * (m.diff[b] + s * m.sum[b] + x * ds * m.sum[b]);
                }
            }
        }
        for b in 0..n {
            if self.log {
                let v = if self.h0[b] > 0.0 { self.h0[b] * h[b].exp() } else { 0.0 };
                dh[b] *= v;
                h[b] = v;
            } else {
                h[b] += self.h0[b];
            }
            if !self.log && h[b] < 1e-9 {
                h[b] = 1e-9;
                dh[b] = 0.0;
            }
        }
        let renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        if renormalise {
            let (total, dtotal): (f64, f64) = (h.iter().sum(), dh.iter().sum());
            let f: Vec<f64> = h.iter().map(|v| v / total).collect();
            let df = (0..n).map(|b| (dh[b] - f[b] * dtotal) / total).collect();
            (f, df)
        } else {
            let i = self.integral;
            (h.iter().map(|v| v / i).collect(), dh.iter().map(|v| v / i).collect())
        }
    }

    /// Evaluate the unit shape per bin directly into `out[c]` in one $O(M B)$ pass without
    /// allocating derivative buffers.
    fn eval_shape_into(&self, params: &[f64], out: &mut [f64]) {
        let n = self.h0.len();
        let mut h = vec![0.0; n];
        for m in &self.morphs {
            let x = m.scale * params[m.param];
            let (s, _) = smooth(x, m.region);
            let half_x = 0.5 * x;
            for ((hb, &d_b), &s_b) in h.iter_mut().zip(&m.diff).zip(&m.sum) {
                *hb += half_x * (d_b + s * s_b);
            }
        }
        if self.log {
            for (hb, &h0b) in h.iter_mut().zip(&self.h0) {
                *hb = if h0b > 0.0 { h0b * hb.exp() } else { 0.0 };
            }
        } else {
            for (hb, &h0b) in h.iter_mut().zip(&self.h0) {
                let v = *hb + h0b;
                *hb = if v < 1e-9 { 1e-9 } else { v };
            }
        }
        let renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        let denom = if renormalise {
            h.iter().sum()
        } else {
            self.integral
        };
        for (&c, &hb) in self.cells.iter().zip(&h) {
            out[c] = hb / denom;
        }
    }

    /// Single $O(M B)$ forward pass writing unit shapes into `out[c]` and returning the compact
    /// [`TemplateAdjoint`] state needed to accumulate all `M` morph gradients in one $O(M B)$ pass.
    fn forward_adjoint(&self, params: &[f64], out: &mut [f64]) -> TemplateAdjoint {
        let n = self.h0.len();
        let mut h = vec![0.0; n];
        let mut morph_s_eff = Vec::with_capacity(self.morphs.len());
        for m in &self.morphs {
            let x = m.scale * params[m.param];
            let (s, ds) = smooth(x, m.region);
            morph_s_eff.push(if ds == 0.0 { s } else { s + x * ds });
            let half_x = 0.5 * x;
            for ((hb, &d_b), &s_b) in h.iter_mut().zip(&m.diff).zip(&m.sum) {
                *hb += half_x * (d_b + s * s_b);
            }
        }
        let mut dv_dhraw = Vec::with_capacity(n);
        if self.log {
            for (hb, &h0b) in h.iter_mut().zip(&self.h0) {
                let v = if h0b > 0.0 { h0b * hb.exp() } else { 0.0 };
                *hb = v;
                dv_dhraw.push(v);
            }
        } else {
            for (hb, &h0b) in h.iter_mut().zip(&self.h0) {
                let v = *hb + h0b;
                if v < 1e-9 {
                    *hb = 1e-9;
                    dv_dhraw.push(0.0);
                } else {
                    *hb = v;
                    dv_dhraw.push(1.0);
                }
            }
        }
        let renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        let denom = if renormalise {
            h.iter().sum()
        } else {
            self.integral
        };
        for (&c, hb) in self.cells.iter().zip(h.iter_mut()) {
            let fb = *hb / denom;
            *hb = fb;
            out[c] = fb;
        }
        TemplateAdjoint {
            f: h,
            dv_dhraw,
            morph_s_eff,
            denom,
            renormalise,
        }
    }
}

/// A per-process MC-statistics parameter (autoMCStats below its threshold).
#[derive(Debug, Clone, Copy)]
pub struct CellStat {
    pub param: usize,
    pub cell: usize,
    /// `Some(n)`: Poisson, the yield scales by param / n. `None`: Gaussian, shift param x error.
    pub poisson: Option<f64>,
}

/// A rateParam that is a formula.
#[derive(Debug, Clone)]
pub struct Formula {
    pub name: String,
    pub expr: crate::formula::Expr,
    pub args: Vec<usize>,
    pub cells: Vec<usize>,
}

/// MC statistical content and error of each cell, in the order of `Datacard::cells` (`(0, 0)` for cells without a
/// histogram), from `shapes::read_cells`.
pub type McErrors = Vec<(f64, f64)>;

impl Model {
    /// Whether parameter `k` is a flat nuisance: an `lnU` or `shapeU` line, a nuisance without a constraint, which
    /// Combine keeps in [-1, 1] with a uniform density.
    pub fn is_flat(&self, k: usize) -> bool {
        k < self.n_lnn && !self.constraints.iter().any(|c| c.index == k)
    }

    /// Whether parameter `k` is a nuisance with a Gaussian constraint that Combine makes in a range and frees from it
    /// in the fits of FitDiagnostics and MultiDimFit: an lnN or shape line, or a process's Gaussian MC-statistics
    /// parameter. (A `param` line's parameter keeps its range everywhere.)
    pub fn is_gaussian_nuisance(&self, k: usize) -> bool {
        (k < self.n_lnn && !self.is_flat(k)) || self.cell_stats.iter().any(|s| s.param == k && s.poisson.is_none())
    }

    /// The model with the ranges Combine makes the Gaussian nuisances in: -4 to 4 for a `shape` line, -7 to 7 for an
    /// lnN line, the other shape kinds and the Gaussian MC-statistics parameters, those of the bins included
    /// (`ModelTools.py`, `ShapeTools.py`, `CMSHistErrorPropagator`). Combine's limits, significance and goodness of
    /// fit keep them, and Combine makes its Asimov datasets and toys with them; the fits of FitDiagnostics and
    /// MultiDimFit take them away (`FitterAlgoBase::optimizeBounds`), and a model has none as it is built. A fit
    /// differs between the two only where it would pull a nuisance past its range. The global observables get
    /// Combine's ranges too: the nuisance's own for a Gaussian one and for a `param` line, and for a Poisson
    /// constraint the counts whose probability is above 1e-12 (a gmN line) or above that of 7 standard deviations (a
    /// process's MC statistics). `card` is the card the model was built from.
    pub fn with_combine_ranges(&self, card: &Datacard) -> Model {
        let mut m = self.clone();
        for k in 0..m.names.len() {
            if m.is_gaussian_nuisance(k) {
                // the first line of a name makes the variable: `shape` there is -4 to 4, anything else -7 to 7,
                // whatever a later line of the name is
                let first = card.systematics.iter().position(|s| *s == m.names[k]).map(|i| card.first_kinds[i].as_str());
                let top = if first == Some("shape") { 4.0 } else { 7.0 };
                m.bounds[k] = (-top, top);
                m.gobs_bounds[k] = (-top, top);
            } else if m.constraints.iter().any(|c| c.index == k) {
                m.gobs_bounds[k] = m.bounds[k];
            }
        }
        for g in &card.gammas {
            if let Some(k) = m.names.iter().position(|n| *n == g.name) {
                m.gobs_bounds[k] = crate::root_math::poisson_observable_range(g.n, crate::root_math::GMN_TAIL);
            }
        }
        for s in &m.cell_stats {
            if let Some(n) = s.poisson {
                m.gobs_bounds[s.param] = crate::root_math::poisson_observable_range(n, crate::root_math::MC_STAT_TAIL);
            }
        }
        m.bb_range = Some(7.0);
        m
    }

    /// Build the model of `card`. `mc_errors` is needed when the card has `autoMCStats`.
    pub fn new(card: &Datacard, mc_errors: Option<&McErrors>) -> Result<Model, String> {
        Self::build(card, mc_errors, None)
    }

    /// `new`, for a card made by `shapes::expand`.
    pub fn build(card: &Datacard, mc_errors: Option<&McErrors>, expanded: Option<crate::shapes::Expanded>) -> Result<Model, String> {
        let bins = card.bins.clone();
        let cells = card.cells.clone();
        let cell_bin: Vec<usize> = cells
            .iter()
            .map(|(b, _)| {
                bins.iter()
                    .position(|x| x == b)
                    .ok_or_else(|| format!("cell references unknown bin '{b}'"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut rate = card.rates.clone();
        for g in &card.gammas {
            for &(c, alpha) in &g.alphas {
                rate[c] = alpha;
            }
        }
        let is_signal: Vec<bool> = cells
            .iter()
            .map(|(_, p)| card.signals.contains(p))
            .collect();
        let n_obs = card.observation.clone();

        // lnN effects as a list of (cell, nuisance, log kappa_up, -log kappa_down)
        let lnn_names: Vec<String> = card.lognormals.iter().map(|l| l.name.clone()).collect();
        let mut lnn = Vec::new();
        for ln in &card.lognormals {
            let mut column = LnNColumn::default();
            for e in &ln.effects {
                let (log_hi, log_lo) = (e.kappa_up.ln(), -e.kappa_down.ln());
                column.cells.push(e.cell as u32);
                column.log_hi.push(log_hi);
                column.log_lo.push(log_lo);
                column.avg.push(0.5 * (log_hi + log_lo));
                column.halfdiff.push(0.5 * (log_hi - log_lo));
            }
            lnn.push(column);
        }

        // One name is one variable in Combine, made by the first of its lines that Combine comes to: the systematics
        // and the param lines in the card's order (doNuisances), then the extArgs, then the rateParams with a number,
        // then the formulas (ModelTools.py), each leaving alone what is made already. What that gives for a
        // systematic of the rate table that is also a parameter depends on the order of the two lines, and is not
        // what either says: refused.
        let systematic = |name: &String| lnn_names.contains(name) || card.gammas.iter().any(|g| g.name == *name);
        let scaling = card.rate_params.iter().map(|r| &r.name).chain(card.ext_args.iter().map(|(n, ..)| n)).chain(card.formulas.iter().map(|f| &f.name));
        for name in scaling {
            if systematic(name) || name == "r" {
                let what = if name == "r" { "the signal strength" } else { "a systematic of the rate table" };
                return Err(format!("{name} is {what} and a rateParam or an extArg: one name is one variable in Combine"));
            }
        }
        if let Some(p) = card.params.iter().find(|p| systematic(&p.name)) {
            return Err(format!(
                "{} is a systematic of the rate table and a param line: Combine keeps the constraint of whichever line comes first",
                p.name
            ));
        }

        // rateParams: which cells each one scales
        // an extArg or gmN is a rateParam-like factor; gmN starts at N + 1 with a Poisson constraint
        let mut rate_params = card.rate_params.clone();
        for g in &card.gammas {
            rate_params.push(crate::datacard::RateParam {
                name: g.name.clone(),
                targets: Vec::new(),
                initial: g.n + 1.0,
                bounds: Some(crate::root_math::gamma_parameter_range(g.n)),
            });
        }
        // An extArg is made before the rateParam lines are read: its value and range are the parameter's, and a
        // rateParam line of its name only tells what it scales. A value outside the range is moved to its nearer end
        // (RooFit does that to the variable Combine makes, without a word).
        for (name, value, range) in &card.ext_args {
            let value = range.map_or(*value, |(lo, hi)| value.clamp(lo, hi));
            match rate_params.iter_mut().find(|r| r.name == *name) {
                Some(r) => (r.initial, r.bounds) = (value, *range),
                None => rate_params.push(crate::datacard::RateParam { name: name.clone(), targets: Vec::new(), initial: value, bounds: *range }),
            }
        }
        // A param line makes its parameter before either: it starts at the mean, in the line's own range or 4 sigma
        // either side of the mean, whatever an extArg or a rateParam line of its name says. A parameter named by a
        // param line alone can be the argument of a formula. On the signal strength a param line is its constraint
        // and nothing else here (Combine also starts r at the mean and gives it the line's range).
        for p in card.params.iter().filter(|p| p.name != "r") {
            match rate_params.iter_mut().find(|r| r.name == p.name) {
                Some(r) => (r.initial, r.bounds) = (p.mean, Some(p.bounds())),
                None => rate_params.push(crate::datacard::RateParam { name: p.name.clone(), targets: Vec::new(), initial: p.mean, bounds: Some(p.bounds()) }),
            }
        }
        // A formula of the name of a parameter is not made: the parameter scales the cells the formula's lines name.
        for f in &card.formulas {
            if let Some(r) = rate_params.iter_mut().find(|r| r.name == f.name) {
                r.targets.extend(f.targets.iter().cloned());
            }
        }
        let rp_names: Vec<String> = rate_params.iter().map(|rp| rp.name.clone()).collect();
        let mut cell_rate_params = vec![Vec::new(); cells.len()];
        let mut rate_param_cells = vec![Vec::new(); rp_names.len()];
        let channel_of: Vec<String> = expanded.as_ref().map(|e| e.channel_of.clone()).unwrap_or_else(|| bins.clone());
        let bin_index: std::collections::HashMap<&str, usize> = bins.iter().enumerate().map(|(j, b)| (b.as_str(), j)).collect();
        let channel = |b: &String| -> String { bin_index.get(b.as_str()).map_or(b.clone(), |&j| channel_of[j].clone()) };
        for g in &card.gammas {
            let j = rp_names
                .iter()
                .position(|n| *n == g.name)
                .ok_or_else(|| format!("gmN {}: internal parameter lookup failed", g.name))?;
            for &(c, _) in &g.alphas {
                cell_rate_params[c].push(j);
                rate_param_cells[j].push(c);
            }
        }
        // exact (channel, process) targets through a table: large cards have thousands of them
        let mut by_cell: std::collections::HashMap<(String, &str), Vec<usize>> = std::collections::HashMap::new();
        for (i, (b, p)) in cells.iter().enumerate() {
            by_cell.entry((channel(b), p.as_str())).or_default().push(i);
        }
        // Combine multiplies a rate by a parameter once for every line of the parameter that names the cell: a cell
        // named twice would be scaled by the square, which no card means. Refused.
        let twice = |name: &str, cell: usize| {
            format!(
                "rateParam {name}: two of its lines name {}/{}; Combine multiplies the rate by it once for each",
                channel(&cells[cell].0),
                cells[cell].1
            )
        };
        for (j, rp) in rate_params.iter().enumerate() {
            let mut hit: Vec<usize> = Vec::new();
            for (bpat, ppat) in &rp.targets {
                // patterns only with a `*` in one of the two, as the card is read
                if bpat.contains('*') || ppat.contains('*') {
                    for (i, (b, p)) in cells.iter().enumerate() {
                        if matches(bpat, &channel(b)) && matches(ppat, p) {
                            hit.push(i);
                        }
                    }
                } else if let Some(list) = by_cell.get(&(bpat.clone(), ppat.as_str())) {
                    hit.extend(list);
                }
            }
            hit.sort_unstable();
            if let Some(pair) = hit.windows(2).find(|pair| pair[0] == pair[1]) {
                return Err(twice(&rp.name, pair[0]));
            }
            for i in hit {
                cell_rate_params[i].push(j);
                rate_param_cells[j].push(i);
            }
        }

        let poi = "r".to_string();
        let n_lnn = lnn_names.len();
        let n_rp = rp_names.len();
        let mut names = lnn_names.clone();
        names.extend(rp_names.iter().cloned());
        names.push(poi.clone());
        if let Some((_, name)) = names.iter().enumerate().find(|(k, name)| names[..*k].contains(name)) {
            return Err(format!("{name}: two parameters of the model have this name"));
        }
        // an extArg with [const] is constant, unless a param line made the parameter: Combine does not look at the
        // extArg line then
        let made_by_param = |name: &String| card.params.iter().any(|p| p.name == *name);
        let mut constant: Vec<usize> =
            card.constants.iter().filter(|name| !made_by_param(name)).filter_map(|name| names.iter().position(|n| n == name)).collect();
        let mut initial = vec![0.0; n_lnn];
        initial.extend(rate_params.iter().map(|rp| rp.initial));
        initial.push(1.0);
        let unbounded = (f64::NEG_INFINITY, f64::INFINITY);
        let mut bounds: Vec<(f64, f64)> = card.lognormals.iter().map(|l| if l.flat { (-1.0, 1.0) } else { unbounded }).collect();
        bounds.extend(
            rate_params
                .iter()
                .map(|rp| rp.bounds.unwrap_or(unbounded)),
        );
        bounds.push((0.0, f64::INFINITY)); // r >= 0, as in Combine (its default range is [0, 20], widened as needed)

        // Gaussian constraints: every lnN nuisance (0, 1), plus param lines (on any parameter)
        let mut constraints: Vec<Constraint> = (0..n_lnn)
            .filter(|&k| !card.lognormals[k].flat)
            .map(|k| Constraint {
                index: k,
                mean: 0.0,
                sigma_down: 1.0,
                sigma_up: 1.0,
            })
            .collect();
        for p in &card.params {
            let Some(index) = names.iter().position(|n| *n == p.name) else {
                return Err(format!("param {}: no such parameter in the model", p.name));
            };
            let c = Constraint {
                index,
                mean: p.mean,
                sigma_down: p.sigma_down,
                sigma_up: p.sigma_up,
            };
            match constraints.iter_mut().find(|c| c.index == index) {
                Some(existing) => *existing = c,
                None => constraints.push(c),
            }
        }

        // global observables: the centre of each constraint; an Asimov dataset made after a fit moves them
        let mut gobs = vec![0.0; names.len()];
        for c in &constraints {
            gobs[c.index] = c.mean;
        }

        let mut poisson = Vec::new();
        for g in &card.gammas {
            let j = names
                .iter()
                .position(|n| *n == g.name)
                .ok_or_else(|| format!("gmN {}: internal parameter lookup failed", g.name))?;
            gobs[j] = g.n;
            poisson.push(j);
        }
        let mut formulas = Vec::new();
        for f in card.formulas.iter().filter(|f| !rp_names.contains(&f.name)) {
            let mut args = Vec::new();
            for a in &f.args {
                let Some(k) = names.iter().position(|n| n == a) else {
                    return Err(format!("rateParam {}: {a} is not a parameter of the model", f.name));
                };
                args.push(k);
            }
            let mut cells_of = Vec::new();
            for (i, (b, p)) in cells.iter().enumerate() {
                let b = channel(b);
                match f.targets.iter().filter(|(bp, pp)| matches(bp, &b) && matches(pp, p)).count() {
                    0 => {}
                    1 => cells_of.push(i),
                    _ => return Err(twice(&f.name, i)),
                }
            }
            formulas.push(Formula { name: f.name.clone(), expr: f.expr.clone(), args, cells: cells_of });
        }
        // A parameter nothing depends on (an extArg no formula uses, a rateParam none of whose bins has its process)
        // is not a parameter of Combine's likelihood, and no fit of it moves it. Here it would be a flat direction of
        // every fit: it is held as a constant is.
        for (j, cells) in rate_param_cells.iter().enumerate().take(n_rp) {
            let k = n_lnn + j;
            let used = !cells.is_empty()
                || formulas.iter().any(|f: &Formula| !f.cells.is_empty() && f.args.contains(&k))
                || constraints.iter().any(|c| c.index == k)
                || poisson.contains(&k);
            if !used && !constant.contains(&k) {
                constant.push(k);
            }
        }
        // the top of the range a param line gives r (the reader lets none through that does not start at 0)
        let r_max = card.params.iter().find(|p| p.name == "r").map(|p| p.bounds().1);
        let mut templates = expanded.map(|e| e.templates).unwrap_or_default();
        for t in &mut templates {
            for m in &mut t.morphs {
                m.param = names.iter().position(|n| *n == m.name).ok_or("a shape systematic has no parameter")?;
            }
        }

        let n_bins = bins.len();
        let n_cells = cells.len();
        let n_params = names.len();
        let r_idx = n_params - 1;
        let pois = vec![r_idx];
        let cell_yield_scale: Vec<YieldScale> = is_signal
            .iter()
            .map(|&sig| if sig { YieldScale::Param(r_idx) } else { YieldScale::One })
            .collect();
        let bb_names: Vec<String> = bins
            .iter()
            .zip(&channel_of)
            .map(|(b, ch)| {
                let k = if b == ch {
                    0
                } else {
                    b.rsplit("__b")
                        .next()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(1)
                        .saturating_sub(1)
                };
                format!("prop_bin{ch}_bin{k}")
            })
            .collect();
        let mut model = Model {
            templates,
            poisson,
            cell_stats: Vec::new(),
            formulas,
            channel_of,
            bins,
            cells,
            cell_bin,
            rate,
            is_signal,
            n_obs,
            lnn_names,
            lnn,
            rp_names,
            cell_rate_params,
            rate_param_cells,
            poi,
            names,
            n_lnn,
            n_rp,
            initial,
            bounds,
            constraints,
            gobs_bounds: vec![(f64::NEG_INFINITY, f64::INFINITY); gobs.len()],
            gobs,
            bb: vec![false; n_bins],
            bb_gobs: vec![0.0; n_bins],
            bb_range: None,
            rel_err: vec![0.0; n_cells],
            groups: card.groups.clone(),
            constant,
            r_max,
            pois,
            cell_yield_scale,
            yield_exprs: Vec::new(),
            channel_mask: vec![false; n_bins],
            bb_names,
            bb_initial: vec![0.0; n_bins],
            bb_bounds: vec![None; n_bins],
            bb_frozen: vec![None; n_bins],
            formula_constraints: Vec::new(),
            ignored_constraints: Vec::new(),
            flat_param_prior: false,
            param_attributes: vec![Vec::new(); n_params],
            mc_stat_model: McStatModel::GaussianBbLite,
        };
        model.setup_mc_stats(card, mc_errors)?;
        if !card.discretes.is_empty() {
            return Err(format!(
                "discrete parameter {:?}: discrete profiling (RooMultiPdf) is not supported yet",
                card.discretes[0].name
            ));
        }
        for name in &card.frozen_nuisances {
            if let Some(idx) = model.names.iter().position(|n| n == name) {
                if !model.constant.contains(&idx) {
                    model.constant.push(idx);
                }
            }
        }
        for c in &card.constrs {
            let rewritten = rewrite_named_formula(&c.formula, &c.args);
            let expr = crate::formula::parse(&rewritten)
                .map_err(|e| format!("constr {}: {e}", c.name))?;
            let mut arg_indices = Vec::with_capacity(c.args.len());
            for a in &c.args {
                let idx = model
                    .names
                    .iter()
                    .position(|n| n == a)
                    .ok_or_else(|| format!("constr {}: unknown parameter {a}", c.name))?;
                arg_indices.push(idx);
            }
            model.add_formula_constraint(&c.name, expr, arg_indices, c.delta)?;
        }
        Ok(model)
    }

    /// Decide which bins get a Barlow-Beeston-lite parameter, as Combine does at text2workspace time.
    fn setup_mc_stats(
        &mut self,
        card: &Datacard,
        mc_errors: Option<&McErrors>,
    ) -> Result<(), String> {
        // a card without a shapes line is a counting experiment to Combine, which then makes no MC-statistics
        // parameters whatever the card's autoMCStats lines say
        if card.auto_mc_stats.is_empty() || card.shapes.is_empty() {
            return Ok(());
        }
        // Combine stops at an autoMCStats line on a channel without histograms (`shapes ... FAKE`), whatever its
        // threshold: ShapeTools.py asks the channel's pdf for its observable, and that of such a channel has none
        for (bin, process) in &card.cells {
            let fake = crate::shapes::rule(card, process, bin).is_some_and(|l| l.file == "FAKE");
            if fake && card.auto_mc_stats.iter().any(|a| matches(&a.channel, bin)) {
                return Err(format!(
                    "autoMCStats on channel {bin}, which has no histograms (shapes FAKE): Combine stops there. Name the channels that have histograms, one autoMCStats line each"
                ));
            }
        }
        let Some(mc_errors) = mc_errors else {
            return Err("the card has autoMCStats: pass the MC errors (shapes::read_cells)".into());
        };
        // The last autoMCStats line matching a bin's channel decides for it (the pattern names the card's channel, not
        // the `<channel>__b<k>` bins a multi-bin template is split into).
        let mut flags: Vec<Option<&AutoMcStats>> = vec![None; self.bins.len()];
        for a in &card.auto_mc_stats {
            for (j, channel) in self.channel_of.iter().enumerate() {
                if matches(&a.channel, channel) {
                    flags[j] = Some(a);
                }
            }
        }
        // Support `hist-mode=2` unnormalized morphing (`ShapeTools.py:969-980, 1103-1106`):
        // Up/Down templates carry their own normalization directly inside the template (linear extrapolation
        // for QuadLinear) instead of splitting out an `AsymPow` lnN factor.
        for t in &mut self.templates {
            let Some(&first_cell) = t.cells.first() else { continue };
            let bin_j = self.cell_bin[first_cell];
            if flags[bin_j].is_some_and(|a| a.hist_mode == 2) && t.mode == TemplateMode::Events {
                for m in &mut t.morphs {
                    if m.param < self.lnn.len() {
                        let col = &mut self.lnn[m.param];
                        let mut ku = 1.0_f64;
                        let mut kd = 1.0_f64;
                        if let Some(pos) = col.cells.iter().position(|&c| c as usize == first_cell) {
                            if m.scale != 0.0 {
                                ku = (col.log_hi[pos] / m.scale).exp();
                                kd = (-col.log_lo[pos] / m.scale).exp();
                            }
                            // Remove the shape-normalization lnN entries for this template's cells
                            let mut keep = Vec::with_capacity(col.cells.len());
                            for idx in 0..col.cells.len() {
                                if !t.cells.contains(&(col.cells[idx] as usize)) {
                                    keep.push(idx);
                                }
                            }
                            col.cells = keep.iter().map(|&idx| col.cells[idx]).collect();
                            col.log_hi = keep.iter().map(|&idx| col.log_hi[idx]).collect();
                            col.log_lo = keep.iter().map(|&idx| col.log_lo[idx]).collect();
                            col.avg = keep.iter().map(|&idx| col.avg[idx]).collect();
                            col.halfdiff = keep.iter().map(|&idx| col.halfdiff[idx]).collect();
                        }
                        if (ku - 1.0).abs() > 1e-12 || (kd - 1.0).abs() > 1e-12 {
                            for b in 0..t.h0.len() {
                                if t.log {
                                    let hi = 0.5 * (m.sum[b] + m.diff[b]);
                                    let lo = 0.5 * (m.sum[b] - m.diff[b]);
                                    let hi_raw = if t.h0[b] > 0.0 { hi + ku.ln() } else { 0.0 };
                                    let lo_raw = if t.h0[b] > 0.0 { lo + kd.ln() } else { 0.0 };
                                    m.diff[b] = hi_raw - lo_raw;
                                    m.sum[b] = hi_raw + lo_raw;
                                } else {
                                    let u_norm = t.h0[b] + 0.5 * (m.sum[b] + m.diff[b]);
                                    let d_norm = t.h0[b] + 0.5 * (m.sum[b] - m.diff[b]);
                                    let hi_raw = u_norm * ku - t.h0[b];
                                    let lo_raw = d_norm * kd - t.h0[b];
                                    m.diff[b] = hi_raw - lo_raw;
                                    m.sum[b] = hi_raw + lo_raw;
                                }
                            }
                        }
                    }
                }
                t.mode = TemplateMode::Unnormalized;
            }
        }
        for (i, &(content, error)) in mc_errors.iter().enumerate() {
            self.rel_err[i] = if content > 0.0 { error / content } else { 0.0 };
        }
        // rel_err x coefficient is the bin's error, also for cells of a template (their coefficient is the integral)
        for t in &self.templates {
            for (b, &c) in t.cells.iter().enumerate() {
                self.rel_err[c] = t.err[b];
                if matches!(t.mode, TemplateMode::Events | TemplateMode::Unnormalized) && t.integral > 0.0 {
                    self.rel_err[c] = mc_errors[c].1 / t.integral;
                }
            }
        }
        let nu = self.cell_yields(&self.initial); // pre-fit, r = 1, as at text2workspace time
        let coeff = self.cell_coeffs(&self.initial);
        let mut stats: Vec<(usize, Option<f64>)> = Vec::new();
        for (j, flag) in flags.iter().enumerate().take(self.bins.len()) {
            let Some(a) = *flag else { continue };
            // a threshold below 0 turns the channel's parameters off (ShapeTools.py makes them from 0 up)
            if a.threshold < 0.0 {
                continue;
            }
            let (mut sub_sum, mut sub_err2) = (0.0, 0.0);
            for (i, &val) in nu.iter().enumerate() {
                if self.cell_bin[i] == j && (a.include_signal || !self.is_signal[i]) {
                    sub_sum += val;
                    sub_err2 += (self.rel_err[i] * coeff[i]).powi(2);
                }
            }
            let sub_err = sub_err2.sqrt();
            if sub_err <= 0.0 {
                continue;
            }
            if (0.5 + sub_sum * sub_sum / (sub_err * sub_err)).floor() <= a.threshold {
                // per process, for every process including signal; from the template's own content and error
                for (i, &(v, e)) in mc_errors.iter().enumerate().take(nu.len()) {
                    if self.cell_bin[i] != j {
                        continue;
                    }
                    if e <= 0.0 || v < 0.0 || self.rate[i] == 0.0 {
                        continue;
                    }
                    if v > 0.0 && v >= 0.999 * e {
                        let n = (0.5 + v * v / (e * e)).floor();
                        stats.push((i, if n <= a.threshold { Some(n) } else { None }));
                    } else {
                        stats.push((i, None));
                    }
                }
                continue;
            }
            self.bb[j] = true;
        }
        // the new parameters go before the POI, which stays last
        for (i, kind) in stats {
            let (b, p) = &self.cells[i];
            let param = self.names.len() - 1;
            let channel = self.channel_of[self.cell_bin[i]].clone();
            let k = if b == &channel {
                0
            } else {
                b.rsplit("__b")
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1)
                    .saturating_sub(1)
            };
            self.names.insert(param, format!("prop_bin{channel}_bin{k}_{p}"));
            self.initial.insert(param, kind.unwrap_or(0.0));
            self.bounds.insert(param, kind.map_or((f64::NEG_INFINITY, f64::INFINITY), crate::root_math::poisson_parameter_range));
            self.gobs.insert(param, kind.unwrap_or(0.0));
            self.gobs_bounds.insert(param, (f64::NEG_INFINITY, f64::INFINITY));
            self.param_attributes.insert(param, Vec::new());
            // Shift all existing parameter indices >= param (specifically the POI and any refs to it)
            for p_idx in &mut self.pois {
                if *p_idx >= param {
                    *p_idx += 1;
                }
            }
            for ys in &mut self.cell_yield_scale {
                if let YieldScale::Param(k_idx) = ys {
                    if *k_idx >= param {
                        *k_idx += 1;
                    }
                }
            }
            for ye in &mut self.yield_exprs {
                for a in &mut ye.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            for fc in &mut self.formula_constraints {
                for a in &mut fc.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            for ic in &mut self.ignored_constraints {
                if *ic >= param {
                    *ic += 1;
                }
            }
            for c_idx in &mut self.constant {
                if *c_idx >= param {
                    *c_idx += 1;
                }
            }
            for c in &mut self.constraints {
                if c.index >= param {
                    c.index += 1;
                }
            }
            for p_idx in &mut self.poisson {
                if *p_idx >= param {
                    *p_idx += 1;
                }
            }
            for f in &mut self.formulas {
                for a in &mut f.args {
                    if *a >= param {
                        *a += 1;
                    }
                }
            }
            for t in &mut self.templates {
                for m in &mut t.morphs {
                    if m.param >= param {
                        m.param += 1;
                    }
                }
            }
            match kind {
                Some(_) => self.poisson.push(param),
                None => self.constraints.push(Constraint { index: param, mean: 0.0, sigma_down: 1.0, sigma_up: 1.0 }),
            }
            self.cell_stats.push(CellStat { param, cell: i, poisson: kind });
        }
        Ok(())
    }

    /// The same model with other observed counts and/or global observables (e.g. an Asimov dataset).
    pub fn with_data(
        &self,
        n_obs: Option<Vec<f64>>,
        gobs: Option<Vec<f64>>,
        bb_gobs: Option<Vec<f64>>,
    ) -> Model {
        let mut m = self.clone();
        if let Some(n) = n_obs {
            m.n_obs = n;
        }
        if let Some(g) = gobs {
            m.gobs = g;
        }
        if let Some(g) = bb_gobs {
            m.bb_gobs = g;
        }
        m
    }

    /// The expected count of every bin at `params`, with each MC-stat parameter at its best value for the current
    /// data (counts below 0 raised to 0), and those values: (counts, x).
    pub fn expected(&self, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let nu_c = self.cell_coeffs(params);
        let nu_b = self.sum_by_bin(self.cell_yields(params).into_iter());
        let (x, t) = self.bb_profile(&nu_c, &nu_b);
        let counts = (0..self.bins.len())
            .map(|j| np_maximum(nu_b[j] + t[j] * x[j], 0.0))
            .collect();
        (counts, x)
    }

    /// The parameter vector with `name` set to `value`.
    pub fn with_value(&self, params: &[f64], name: &str, value: f64) -> Vec<f64> {
        let mut p = params.to_vec();
        p[self.index(name)] = value;
        p
    }

    /// The index of parameter `name` (panics if there is none).
    pub fn index(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("no parameter {name}"))
    }

    /// Index of the primary parameter of interest (`pois[0]`, synced with `self.poi`).
    pub fn primary_poi(&self) -> usize {
        self.pois
            .first()
            .copied()
            .unwrap_or_else(|| self.index(&self.poi))
    }

    /// Clone this model with the primary POI's bounds set to `(lo, hi)`.
    ///
    /// Panics if `lo` or `hi` is `NaN` or `lo > hi`.
    pub fn with_poi_bounds(&self, lo: f64, hi: f64) -> Model {
        assert!(
            !lo.is_nan() && !hi.is_nan() && lo <= hi,
            "with_poi_bounds: invalid bounds [{lo}, {hi}]"
        );
        let mut m = self.clone();
        let poi_idx = m.primary_poi();
        m.bounds[poi_idx] = (lo, hi);
        m
    }

    /// Clone this model with the primary POI's lower bound opened to `-infinity`
    /// (preserving its upper bound), enabling negative best-fit signal strengths.
    pub fn allow_negative_poi(&self) -> Model {
        let mut m = self.clone();
        let poi_idx = m.primary_poi();
        m.bounds[poi_idx].0 = f64::NEG_INFINITY;
        m
    }

    /// Clone this model with its merged MC-statistics likelihood model set to `mode` (`REV-STAT-08`).
    pub fn with_mc_stat_model(&self, mode: McStatModel) -> Self {
        let mut m = self.clone();
        m.mc_stat_model = mode;
        m
    }

    /// Set the `(lo, hi)` bounds of a named POI in `self.pois`.
    pub fn set_poi_bounds(&mut self, name: &str, lo: f64, hi: f64) -> Result<(), String> {
        if lo.is_nan() || hi.is_nan() || lo > hi {
            return Err(format!(
                "set_poi_bounds: invalid bounds [{lo}, {hi}] for '{name}'"
            ));
        }
        let idx = self
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| format!("set_poi_bounds: unknown parameter '{name}'"))?;
        if !self.pois.contains(&idx) {
            return Err(format!("set_poi_bounds: '{name}' is not a POI"));
        }
        self.bounds[idx] = (lo, hi);
        Ok(())
    }

    /// Add a new unconstrained parameter (e.g. an additional POI for multi-POI physics models) to the model,
    /// returning its index in `Model::names`. Existing parameter indices are not shifted.
    pub fn add_parameter(
        &mut self,
        name: impl Into<String>,
        initial: f64,
        bounds: (f64, f64),
    ) -> Result<usize, String> {
        let name = name.into();
        if self.names.iter().any(|n| n == &name) {
            return Err(format!("add_parameter: parameter '{name}' already exists"));
        }
        if bounds.0.is_nan() || bounds.1.is_nan() || bounds.0 > bounds.1 {
            return Err(format!(
                "add_parameter: invalid bounds [{}, {}] for '{name}'",
                bounds.0, bounds.1
            ));
        }
        let idx = self.names.len();
        self.names.push(name);
        self.initial.push(initial);
        self.bounds.push(bounds);
        self.gobs.push(0.0);
        self.gobs_bounds.push((f64::NEG_INFINITY, f64::INFINITY));
        self.param_attributes.push(Vec::new());
        Ok(idx)
    }

    /// Redefine the signal POIs (`--redefineSignalPOIs`): promotes `poi_indices` to POIs, keeps `poi` synced
    /// with `names[pois[0]]`, unfreezes them from `constant`, and marks any Gaussian/Poisson constraints on them
    /// as ignored (`Combine.cc:602-620`, `ignoreConstraint`).
    pub fn redefine_pois(&mut self, poi_indices: Vec<usize>) -> Result<(), String> {
        if poi_indices.is_empty() {
            return Err("redefine_pois: at least one POI is required".into());
        }
        let mut deduped = Vec::with_capacity(poi_indices.len());
        for idx in poi_indices {
            if idx >= self.names.len() {
                return Err(format!(
                    "redefine_pois: parameter index {idx} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
            if !deduped.contains(&idx) {
                deduped.push(idx);
            }
        }
        for &idx in &deduped {
            self.constant.retain(|&c| c != idx);
            if !self.ignored_constraints.contains(&idx) {
                self.ignored_constraints.push(idx);
            }
        }
        self.poi = self.names[deduped[0]].clone();
        self.pois = deduped;
        Ok(())
    }

    /// Add a differentiable yield-scaling expression (for [`YieldScale::Expr`]) and return its index.
    pub fn add_yield_expr(
        &mut self,
        name: impl Into<String>,
        expr: crate::formula::Expr,
        args: Vec<usize>,
    ) -> Result<usize, String> {
        expr.check()?;
        if let Some(max_arg) = expr.max_arg() {
            if max_arg >= args.len() {
                return Err(format!(
                    "yield expression references @{max_arg}, but only {} arguments were supplied",
                    args.len()
                ));
            }
        }
        for &k in &args {
            if k >= self.names.len() {
                return Err(format!(
                    "yield expression argument index {k} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
        }
        let idx = self.yield_exprs.len();
        self.yield_exprs.push(YieldExpr {
            name: name.into(),
            expr,
            args,
        });
        Ok(idx)
    }

    /// Add a formula-based Gaussian constraint (`constr`: `0.5 * (f(args) / sigma)^2`) and return its index.
    pub fn add_formula_constraint(
        &mut self,
        name: impl Into<String>,
        expr: crate::formula::Expr,
        args: Vec<usize>,
        sigma: f64,
    ) -> Result<usize, String> {
        if !(sigma > 0.0 && sigma.is_finite()) {
            return Err(format!("formula constraint sigma must be finite and > 0, got {sigma}"));
        }
        expr.check()?;
        if let Some(max_arg) = expr.max_arg() {
            if max_arg >= args.len() {
                return Err(format!(
                    "formula constraint references @{max_arg}, but only {} arguments were supplied",
                    args.len()
                ));
            }
        }
        for &k in &args {
            if k >= self.names.len() {
                return Err(format!(
                    "formula constraint argument index {k} out of range (model has {} parameters)",
                    self.names.len()
                ));
            }
        }
        let idx = self.formula_constraints.len();
        self.formula_constraints.push(FormulaConstraint {
            name: name.into(),
            expr,
            args,
            sigma,
        });
        Ok(idx)
    }

    /// Mask or unmask all expanded bins belonging to `channel` (matches `channel_of[j] == channel` or `bins[j] == channel`).
    /// Masked bins skip their data Poisson NLL/gradient contribution while keeping constraints and yields active.
    pub fn set_channel_masked(&mut self, channel: &str, masked: bool) {
        for j in 0..self.bins.len() {
            if self.channel_of[j] == channel || self.bins[j] == channel {
                self.channel_mask[j] = masked;
            }
        }
    }

    /// Whether every bin matching `channel` is currently masked (returns `false` if no bin matches).
    pub fn is_channel_masked(&self, channel: &str) -> bool {
        let mut matched = false;
        for j in 0..self.bins.len() {
            if self.channel_of[j] == channel || self.bins[j] == channel {
                matched = true;
                if !self.channel_mask[j] {
                    return false;
                }
            }
        }
        matched
    }

    /// Whether parameter `k`'s auxiliary constraint is ignored (Combine `ignoreConstraint` attribute).
    pub fn is_constraint_ignored(&self, k: usize) -> bool {
        self.ignored_constraints.contains(&k)
    }

    /// Whether parameter `k` has an active (non-ignored) Gaussian or Poisson constraint.
    pub fn is_constrained(&self, k: usize) -> bool {
        !self.is_constraint_ignored(k)
            && (self.constraints.iter().any(|c| c.index == k) || self.poisson.contains(&k))
    }

    /// Whether parameter `k` is an unconstrained `rateParam` / `extArg` / `flatParam` (not a POI, not constrained).
    pub fn is_flat_param(&self, k: usize) -> bool {
        k >= self.n_lnn
            && k < self.n_lnn + self.n_rp
            && !self.pois.contains(&k)
            && !self.constraints.iter().any(|c| c.index == k)
            && !self.poisson.contains(&k)
    }

    /// Whether parameter `k` has a uniform prior over its bounds: either an `lnU`/`shapeU` flat nuisance or,
    /// when `flat_param_prior` (`--X-assign-flatParam-prior`) is enabled, a bounded `flatParam`/`rateParam`/`extArg`.
    pub fn has_uniform_prior(&self, k: usize) -> bool {
        if self.is_flat(k) {
            return true;
        }
        if self.flat_param_prior && self.is_flat_param(k) {
            let (lo, hi) = self.bounds[k];
            return lo.is_finite() && hi.is_finite() && hi >= lo;
        }
        false
    }

    /// Validate that when `flat_param_prior` (`--X-assign-flatParam-prior`) is enabled, every active
    /// unconstrained `flatParam`/`rateParam`/`extArg` has finite bounds `[lo, hi]` (matching `ModelTools.py:322`).
    pub fn validate_flat_param_prior(&self) -> Result<(), String> {
        if !self.flat_param_prior {
            return Ok(());
        }
        for k in 0..self.names.len() {
            if self.is_flat_param(k) && !self.constant.contains(&k) {
                let (lo, hi) = self.bounds[k];
                if !lo.is_finite() || !hi.is_finite() || hi < lo {
                    return Err(format!(
                        "cannot assign flatParam prior to '{}': parameter must have finite range [lo,hi]",
                        self.names[k]
                    ));
                }
            }
        }
        Ok(())
    }

    /// Draw a prior-predictive sample of parameter `k` (for pre-fit / Hybrid-Bayesian toys):
    /// - Gaussian / asymmetric `param`: exact `Constraint::sample_param` around `gobs[k]`, rejection-sampled within `bounds[k]`.
    /// - Poisson (`gmN` / per-process MC stat): `Gamma(gobs[k] + 1)`, rejection-sampled within `bounds[k]`.
    /// - Flat (`lnU`/`shapeU`, or bounded `flatParam` when `flat_param_prior` is true): uniform on `bounds[k]`.
    ///
    /// Returns `None` for unconstrained parameters without a prior (or POIs / ignored constraints).
    pub fn sample_prior_param(&self, k: usize, rng: &mut crate::fit::Rng) -> Option<f64> {
        if self.constant.contains(&k) {
            return None;
        }
        let (lo, hi) = self.bounds[k];
        if !self.is_constraint_ignored(k) {
            if let Some(c) = self.constraints.iter().find(|c| c.index == k) {
                return Some(sample_within(lo, hi, || c.sample_param(self.gobs[k], rng)));
            }
            if self.poisson.contains(&k) {
                return Some(sample_within(lo, hi, || rng.gamma(self.gobs[k] + 1.0)));
            }
        }
        if self.has_uniform_prior(k) {
            return Some(lo + (hi - lo) * rng.uniform());
        }
        None
    }

    /// Draw frequentist toy global observables `(gobs, bb_gobs)` around parameter vector `params`:
    /// - Gaussian / asymmetric `param` constraints: exact `Constraint::sample_gobs` (handling Combine's
    ///   `RooBifurGauss` `sigma_down`/`sigma_up` swap when fluctuating `n_In` at fixed `n`), rejection-sampled within `gobs_bounds`.
    /// - Poisson (`gmN` / per-process MC stat): `Poisson(params[k])`, rejection-sampled within `gobs_bounds`.
    /// - Active unfrozen merged BB-lite bins: `Normal(x_hat[j], 1.0)` around profiled `x_hat[j]` (rejection-sampled within `bb_bounds`/`bb_range`).
    pub fn sample_gobs_for_toy(
        &self,
        params: &[f64],
        rng: &mut crate::fit::Rng,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut gobs = self.gobs.clone();
        for c in &self.constraints {
            if self.is_constraint_ignored(c.index) || self.constant.contains(&c.index) {
                continue;
            }
            let (lo, hi) = self.gobs_bounds[c.index];
            gobs[c.index] = sample_within(lo, hi, || c.sample_gobs(params[c.index], rng));
        }
        for &k in &self.poisson {
            if self.is_constraint_ignored(k) || self.constant.contains(&k) {
                continue;
            }
            let (lo, hi) = self.gobs_bounds[k];
            let mu = params[k].max(0.0);
            gobs[k] = if mu <= 0.0 {
                0.0_f64.clamp(lo, hi)
            } else {
                sample_within(lo, hi, || rng.poisson(mu))
            };
        }
        let nu_c = self.cell_coeffs(params);
        let nu_b = self.sum_by_bin(self.cell_yields(params).into_iter());
        let (x_hat, _) = self.bb_profile(&nu_c, &nu_b);
        let mut bb_gobs = self.bb_gobs.clone();
        for j in 0..self.bins.len() {
            if self.bb[j] && self.bb_frozen[j].is_none() {
                let (lo, hi) = self.bb_effective_bounds(j);
                bb_gobs[j] = sample_within(lo, hi, || rng.normal(x_hat[j], 1.0));
            }
        }
        (gobs, bb_gobs)
    }

    /// Bin index for an active merged BB-lite parameter name (`prop_bin<channel>_bin<k>`), if present and active.
    pub fn bb_index(&self, name: &str) -> Option<usize> {
        self.bb_names
            .iter()
            .enumerate()
            .find(|&(j, n)| self.bb[j] && n == name)
            .map(|(j, _)| j)
    }

    /// Effective `(min, max)` bounds for merged BB-lite bin `bin`: per-bin override if set, else `(-bb_range, +bb_range)`,
    /// else `(-inf, +inf)`.
    pub fn bb_effective_bounds(&self, bin: usize) -> (f64, f64) {
        self.bb_bounds[bin]
            .or_else(|| self.bb_range.map(|top| (-top, top)))
            .unwrap_or((f64::NEG_INFINITY, f64::INFINITY))
    }

    /// All active merged BB-lite parameters `(bin_index, param_name)`.
    pub fn active_bb_params(&self) -> Vec<(usize, &str)> {
        self.bb_names
            .iter()
            .enumerate()
            .filter(|&(j, _)| self.bb[j])
            .map(|(j, name)| (j, name.as_str()))
            .collect()
    }

    /// The nominal point with the primary POI at `r`: lnN nuisances at their global observables, rateParams at
    /// their initial values (the parameters of a pre-fit Asimov dataset, Combine's `-t -1 --expectSignal r`).
    pub fn nominal(&self, r: f64) -> Vec<f64> {
        let mut p = self.initial.clone();
        p[..self.n_lnn].copy_from_slice(&self.gobs[..self.n_lnn]);
        let poi_idx = self.primary_poi();
        p[poi_idx] = r;
        p
    }

    // ---- expected yields ----

    /// sum_k f(theta_k) for every cell (value only, without derivative coefficients).
    fn log_factor_values(&self, params: &[f64]) -> Vec<f64> {
        let mut f = vec![0.0; self.cells.len()];
        for (column, &theta) in self.lnn.iter().zip(&params[..self.n_lnn]) {
            if theta.abs() < 0.5 {
                let b = theta * h(2.0 * theta);
                for ((&cell, &avg), &halfdiff) in
                    column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                {
                    f[cell as usize] += avg * theta + halfdiff * b;
                }
            } else if theta >= 0.0 {
                for (&cell, &lk) in column.cells.iter().zip(&column.log_hi) {
                    f[cell as usize] += lk * theta;
                }
            } else {
                for (&cell, &lk) in column.cells.iter().zip(&column.log_lo) {
                    f[cell as usize] += lk * theta;
                }
            }
        }
        f
    }

    /// sum_k f(theta_k) for every cell, and each nuisance's interpolation coefficients.
    fn log_factor(&self, params: &[f64]) -> (Vec<f64>, Vec<Coefficients>) {
        let mut f = vec![0.0; self.cells.len()];
        let coefficients: Vec<Coefficients> = params[..self.n_lnn]
            .iter()
            .map(|&t| Coefficients::at(t))
            .collect();
        for (column, c) in self.lnn.iter().zip(&coefficients) {
            // one regime per nuisance: only its non-zero coefficients contribute
            if c.da != 0.0 {
                for ((&cell, avg), halfdiff) in
                    column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                {
                    f[cell as usize] += avg * c.a + halfdiff * c.b;
                }
            } else {
                let (log_kappa, theta) = if c.dc != 0.0 {
                    (&column.log_hi, c.c)
                } else {
                    (&column.log_lo, c.d)
                };
                for (&cell, lk) in column.cells.iter().zip(log_kappa) {
                    f[cell as usize] += lk * theta;
                }
            }
        }
        (f, coefficients)
    }

    /// The product of the rateParams (and formula rateParams) on each cell (1 without any).
    fn rate_param_factor_with_formulas(&self, params: &[f64], formula_vals: &[f64]) -> Vec<f64> {
        let rp = &params[self.n_lnn..self.n_lnn + self.n_rp];
        let mut out: Vec<f64> = self
            .cell_rate_params
            .iter()
            .map(|js| js.iter().fold(1.0, |product, &j| product * rp[j]))
            .collect();
        for (fi, f) in self.formulas.iter().enumerate() {
            let fv = formula_vals[fi];
            for &i in &f.cells {
                out[i] *= fv;
            }
        }
        out
    }

    fn rate_param_factor(&self, params: &[f64]) -> Vec<f64> {
        let formula_vals: Vec<f64> = self
            .formulas
            .iter()
            .map(|f| {
                let args: Vec<f64> = f.args.iter().map(|&k| params[k]).collect();
                f.expr.eval_value(&args)
            })
            .collect();
        self.rate_param_factor_with_formulas(params, &formula_vals)
    }

    /// Evaluate all `yield_exprs` values once.
    fn yield_expr_values(&self, params: &[f64]) -> Vec<f64> {
        self.yield_exprs
            .iter()
            .map(|ye| {
                let args: Vec<f64> = ye.args.iter().map(|&k| params[k]).collect();
                ye.expr.eval_value(&args)
            })
            .collect()
    }

    /// The unit shape of every cell at `params`: 1 unless the cell is in a template or has a per-process MC parameter.
    fn cell_shapes(&self, params: &[f64]) -> Vec<f64> {
        let mut f = vec![1.0; self.cells.len()];
        for t in &self.templates {
            t.eval_shape_into(params, &mut f);
        }
        for s in &self.cell_stats {
            match s.poisson {
                Some(n) => f[s.cell] *= params[s.param] / n,
                None => f[s.cell] += params[s.param] * self.rel_err[s.cell],
            }
        }
        f
    }

    /// Each cell's coefficient (its yield without the unit shape): what its MC error scales with.
    pub fn cell_coeffs(&self, params: &[f64]) -> Vec<f64> {
        let (f, _) = self.log_factor(params);
        let rp_factor = self.rate_param_factor(params);
        let ye_vals = self.yield_expr_values(params);
        (0..self.cells.len())
            .map(|i| {
                let scale = match self.cell_yield_scale[i] {
                    YieldScale::One => 1.0,
                    YieldScale::Param(k) => params[k],
                    YieldScale::Expr(e) => ye_vals[e],
                };
                self.rate[i] * f[i].exp() * rp_factor[i] * scale
            })
            .collect()
    }

    /// The expected yield of every cell at `params`.
    pub fn cell_yields(&self, params: &[f64]) -> Vec<f64> {
        let shapes = self.cell_shapes(params);
        self.cell_coeffs(params).iter().zip(shapes).map(|(c, f)| c * f).collect()
    }

    /// The expected yield of every bin at `params` (without signal if `signal` is false).
    pub fn bin_yields(&self, params: &[f64], signal: bool) -> Vec<f64> {
        let nu = self.cell_yields(params);
        let mut out = vec![0.0; self.bins.len()];
        for (i, v) in nu.iter().enumerate() {
            if signal || !self.is_signal[i] {
                out[self.cell_bin[i]] += v;
            }
        }
        out
    }

    /// Per-cell values summed into their bins.
    pub fn sum_by_bin(&self, per_cell: impl Iterator<Item = f64>) -> Vec<f64> {
        let mut out = vec![0.0; self.bins.len()];
        for (i, v) in per_cell.enumerate() {
            out[self.cell_bin[i]] += v;
        }
        out
    }

    /// T_b of every bin (0 for bins without a Barlow-Beeston-lite parameter), for cell yields `nu_c`.
    pub fn mc_error(&self, nu_c: &[f64]) -> Vec<f64> {
        let t2 = self.sum_by_bin(
            nu_c.iter()
                .zip(&self.rel_err)
                .map(|(nu, rel)| (rel * nu).powi(2)),
        );
        t2.iter()
            .zip(&self.bb)
            .map(|(t2, &bb)| if bb { t2.sqrt() } else { 0.0 })
            .collect()
    }

    /// The best x_b of each Barlow-Beeston-lite bin (0 elsewhere), and T_b, for cell yields `nu_c` and bin yields
    /// `nu_b`. Frozen BB bins (`bb_frozen[j] == Some(val)`) bypass analytic profiling and hold `val`; masked bins
    /// minimize only their constraint (`bb_gobs[j]` clamped to bounds).
    ///
    /// Under [`McStatModel::GammaBbLite`], returns the equivalent standardized pull
    /// $x_b = \sqrt{m_b}(\hat\beta_b - 1) = (V_b / T_b)(\hat\beta_b - 1)$ so
    /// $V_b + T_b x_b = V_b \hat\beta_b = \mu_b$ identically.
    pub fn bb_profile(&self, nu_c: &[f64], nu_b: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let t = self.mc_error(nu_c);
        let mut x = vec![0.0; self.bins.len()];
        for j in 0..self.bins.len() {
            if !self.bb[j] {
                continue;
            }
            if let Some(val) = self.bb_frozen[j] {
                x[j] = val;
                continue;
            }
            if self.channel_mask[j] {
                let (lo, hi) = self.bb_effective_bounds(j);
                x[j] = self.bb_gobs[j].clamp(lo, hi);
                continue;
            }
            if t[j] > 0.0 {
                let (v, tj, n, g) = (nu_b[j], t[j], self.n_obs[j], self.bb_gobs[j]);
                match self.mc_stat_model {
                    McStatModel::GaussianBbLite => {
                        let b = tj + v / tj - g;
                        let c = v - n - (v / tj) * g;
                        let disc = (b * b - 4.0 * c).max(0.0);
                        let tmp = -0.5 * (b + 1f64.copysign(b) * disc.sqrt());
                        x[j] = if tmp == 0.0 {
                            0.0
                        } else {
                            np_maximum(tmp, c / tmp)
                        };
                    }
                    McStatModel::GammaBbLite => {
                        if v > 0.0 {
                            let s = v / tj;
                            let m = s * s;
                            let beta_g = 1.0 + g / s;
                            x[j] = if beta_g > 0.0 {
                                let delta = (n - v * beta_g) / (v + m);
                                s * delta + g
                            } else {
                                let beta = n / (v + m);
                                s * (beta - 1.0)
                            };
                        } else {
                            x[j] = 0.0;
                        }
                    }
                }
                // the bin's term is convex in x: within a range, its minimum is the nearest point to the free one
                let (lo, hi) = self.bb_effective_bounds(j);
                if lo.is_finite() || hi.is_finite() {
                    x[j] = x[j].clamp(lo, hi);
                }
            }
        }
        (x, t)
    }

    /// Conditions at a point that make Hessian-based errors unreliable, as readable sentences.
    pub fn warnings(&self, params: &[f64]) -> Vec<String> {
        let mut out = Vec::new();
        if self.mc_stat_model == McStatModel::GaussianBbLite {
            let has_zero_obs_bb = (0..self.bins.len()).any(|j| {
                self.bb[j]
                    && self.bb_frozen[j].is_none()
                    && !self.channel_mask[j]
                    && self.n_obs[j] == 0.0
            });
            if !has_zero_obs_bb {
                return out;
            }
            let nu_c = self.cell_coeffs(params);
            let shapes = self.cell_shapes(params);
            let nu_b = self.sum_by_bin(nu_c.iter().zip(&shapes).map(|(c, f)| c * f));
            let t = self.mc_error(&nu_c);
            for j in 0..self.bins.len() {
                if self.bb[j]
                    && self.bb_frozen[j].is_none()
                    && !self.channel_mask[j]
                    && self.n_obs[j] == 0.0
                    && t[j] > 0.0
                {
                    let (lo, hi) = self.bb_effective_bounds(j);
                    let x_pin = -nu_b[j] / t[j];
                    let x_int = self.bb_gobs[j] - t[j];
                    if x_pin > x_int && x_pin >= lo && x_pin <= hi {
                        let sqrt_v = crate::pyfmt::g(nu_b[j].max(0.0).sqrt(), 3);
                        if self.bb_gobs[j] == 0.0 {
                            out.push(format!(
                                "bin {} observes 0 and its MC error ({}) exceeds sqrt(yield) ({}): its expectation is pinned at 0, a kink in the likelihood",
                                self.bins[j],
                                crate::pyfmt::g(t[j], 3),
                                sqrt_v
                            ));
                        } else {
                            out.push(format!(
                                "bin {} observes 0 and its MC error ({}) with g_obs={} pins its expectation at 0 (sqrt(yield) ({}), x_pin={} > x_int={}): a kink in the likelihood",
                                self.bins[j],
                                crate::pyfmt::g(t[j], 3),
                                crate::pyfmt::g(self.bb_gobs[j], 3),
                                sqrt_v,
                                crate::pyfmt::g(x_pin, 3),
                                crate::pyfmt::g(x_int, 3)
                            ));
                        }
                    }
                }
            }
        }
        out
    }

    // ---- NLL and gradient ----

    /// The NLL at `params` with every unfrozen merged MC-stat parameter at its global observable rather than profiled:
    /// the state a pre-fit point has in Combine, which its `nll_min` is measured from.
    pub fn nll_prefit(&self, params: &[f64]) -> f64 {
        let nu = self.bin_yields(params, true);
        let t = self.mc_error(&self.cell_coeffs(params));
        let mut mu_nll = 0.0;
        for j in 0..self.bins.len() {
            let x_j = self.bb_frozen[j].unwrap_or(self.bb_gobs[j]);
            if !self.channel_mask[j] {
                let mu = nu[j] + t[j] * x_j;
                let n = self.n_obs[j];
                mu_nll += if n > 0.0 {
                    mu - n * mu.max(1e-9).ln()
                } else {
                    mu.max(0.0)
                };
            }
            if self.bb[j] {
                match self.mc_stat_model {
                    McStatModel::GaussianBbLite => {
                        mu_nll += 0.5 * (x_j - self.bb_gobs[j]).powi(2);
                    }
                    McStatModel::GammaBbLite => {
                        if t[j] > 0.0 && nu[j] > 0.0 {
                            let s = nu[j] / t[j];
                            let m = s * s;
                            let g = self.bb_gobs[j];
                            let beta_g = 1.0 + g / s;
                            let beta = 1.0 + x_j / s;
                            if beta > 0.0 {
                                mu_nll += if beta_g > 0.0 {
                                    m * gamma_kl(beta, beta_g, (x_j - g) / s)
                                } else {
                                    m * beta
                                };
                            } else if !(beta == 0.0 && beta_g <= 0.0) {
                                mu_nll = f64::INFINITY;
                            }
                        }
                    }
                }
            }
        }
        let saved = self.with_mc_stats_off();
        let (with_constraints, no_constraints) = (saved.nll(params), saved.nll_without_constraints(params));
        mu_nll + with_constraints - no_constraints
    }

    fn with_mc_stats_off(&self) -> Model {
        let mut m = self.clone();
        m.bb = vec![false; self.bins.len()];
        m
    }

    fn nll_without_constraints(&self, params: &[f64]) -> f64 {
        let nu = self.bin_yields(params, true);
        (0..self.bins.len())
            .filter(|&j| !self.channel_mask[j])
            .map(|j| {
                nu[j]
                    - if self.n_obs[j] > 0.0 {
                        self.n_obs[j] * nu[j].max(1e-300).ln()
                    } else {
                        0.0
                    }
            })
            .sum()
    }

    /// Sum of per-bin saturated Poisson offsets $\sum_{b \text{ unmasked},\, n_b > 0} (n_b - n_b \ln n_b)$
    /// (`REV-NUM-01`).
    ///
    /// Subtracting this constant from raw Poisson NLL yields the exact Poisson deviance (minimum `0.0`
    /// at $\mu_b = n_b$). Use [`Model::nll_saturated`] to compute the deviance per bin directly without
    /// catastrophic floating-point cancellation at $n_b \sim 10^8$.
    pub fn saturated_nll_offset(&self) -> f64 {
        (0..self.bins.len())
            .filter(|&j| !self.channel_mask[j] && self.n_obs[j] > 0.0)
            .map(|j| {
                let n = self.n_obs[j];
                n - n * n.ln()
            })
            .sum()
    }

    /// Saturated Poisson NLL at `params` (`REV-NUM-01`): mathematically equal to
    /// `self.nll(params) - self.saturated_nll_offset()`, evaluated per bin via the cancellation-free
    /// deviance $n_b\,\phi((\mu_b - n_b)/n_b)$ so high-count bins ($n_b \sim 10^8$) retain full precision.
    pub fn nll_saturated(&self, params: &[f64]) -> f64 {
        self.nll_only_inner(params, true)
    }

    /// Saturated Poisson NLL and exact analytic gradient at `params` (`REV-NUM-01`).
    pub fn nll_and_grad_saturated(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.nll_and_grad_inner(params, true)
    }

    /// The negative log-likelihood at `params`.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.nll_only_inner(params, false)
    }

    /// The negative log-likelihood at `params` and its gradient. A point where an unmasked bin that observes events
    /// expects none (or fewer) gives an infinite NLL and a zero gradient.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.nll_and_grad_inner(params, false)
    }

    /// Value-only NLL path (`PERF-06`): shares the exact forward yield, BB-lite, and constraint math
    /// of [`Self::nll_and_grad_inner`] while skipping all gradient allocations and reverse-mode passes.
    fn nll_only_inner(&self, params: &[f64], saturated: bool) -> f64 {
        let n_cells = self.cells.len();
        let n_bins = self.bins.len();

        let mut nu_c = self.log_factor_values(params);
        let has_rp = self.n_rp > 0 || !self.formulas.is_empty();
        let rp_factor = if has_rp {
            self.rate_param_factor(params)
        } else {
            Vec::new()
        };
        let ye_vals = if self.yield_exprs.is_empty() {
            Vec::new()
        } else {
            self.yield_expr_values(params)
        };
        for i in 0..n_cells {
            let base = if self.rate[i] == 0.0 {
                0.0
            } else {
                self.rate[i] * nu_c[i].exp()
            };
            let rp_i = if has_rp { rp_factor[i] } else { 1.0 };
            let scale_i = match self.cell_yield_scale[i] {
                YieldScale::One => 1.0,
                YieldScale::Param(k) => params[k],
                YieldScale::Expr(e) => ye_vals[e],
            };
            nu_c[i] = base * rp_i * scale_i;
        }

        let has_shapes = !self.templates.is_empty() || !self.cell_stats.is_empty();
        let shape = if has_shapes {
            self.cell_shapes(params)
        } else {
            Vec::new()
        };

        let any_bb = self.bb.iter().any(|&b| b);
        let mut nu_b = vec![0.0; n_bins];
        let mut t2 = if any_bb { vec![0.0; n_bins] } else { Vec::new() };
        for i in 0..n_cells {
            let b = self.cell_bin[i];
            let c = nu_c[i];
            nu_b[b] += if has_shapes { c * shape[i] } else { c };
            if any_bb && self.bb[b] {
                let r = self.rel_err[i] * c;
                t2[b] += r * r;
            }
        }

        let mut nll = 0.0;
        match self.mc_stat_model {
            McStatModel::GaussianBbLite => {
                let mut bb_quad_sum = 0.0;
                for j in 0..n_bins {
                    let is_bb = self.bb[j];
                    let tj = if is_bb && any_bb { t2[j].sqrt() } else { 0.0 };
                    let xj = if !is_bb {
                        0.0
                    } else if let Some(val) = self.bb_frozen[j] {
                        val
                    } else if self.channel_mask[j] {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        self.bb_gobs[j].clamp(lo, hi)
                    } else if tj > 0.0 {
                        let (v, n, g) = (nu_b[j], self.n_obs[j], self.bb_gobs[j]);
                        let b = tj + v / tj - g;
                        let c = v - n - (v / tj) * g;
                        let disc = (b * b - 4.0 * c).max(0.0);
                        let tmp = -0.5 * (b + 1f64.copysign(b) * disc.sqrt());
                        let raw = if tmp == 0.0 {
                            0.0
                        } else {
                            np_maximum(tmp, c / tmp)
                        };
                        let (lo, hi) = self.bb_effective_bounds(j);
                        if lo.is_finite() || hi.is_finite() {
                            raw.clamp(lo, hi)
                        } else {
                            raw
                        }
                    } else {
                        0.0
                    };

                    if !self.channel_mask[j] {
                        let mut mu = nu_b[j] + tj * xj;
                        if !mu.is_finite() {
                            return f64::INFINITY;
                        }
                        let n = self.n_obs[j];
                        if n == 0.0 {
                            if is_bb && self.bb_frozen[j].is_none() && tj > 0.0 {
                                let (lo, hi) = self.bb_effective_bounds(j);
                                let x_pin = -nu_b[j] / tj;
                                let x_int = self.bb_gobs[j] - tj;
                                if x_pin > x_int && x_pin >= lo && x_pin <= hi {
                                    mu = 0.0;
                                } else {
                                    mu = np_maximum(mu, 0.0);
                                }
                            } else {
                                mu = np_maximum(mu, 0.0);
                            }
                        } else if mu <= 0.0 {
                            return f64::INFINITY;
                        }
                        nll += data_bin_nll(mu, n, saturated);
                    }
                    if is_bb {
                        bb_quad_sum += (xj - self.bb_gobs[j]).powi(2);
                    }
                }
                nll += 0.5 * bb_quad_sum;
            }
            McStatModel::GammaBbLite => {
                for j in 0..n_bins {
                    let v = nu_b[j];
                    let tj = if self.bb[j] && any_bb {
                        t2[j].sqrt()
                    } else {
                        0.0
                    };
                    let n = self.n_obs[j];
                    let masked = self.channel_mask[j];

                    if !self.bb[j] || tj <= 0.0 {
                        if masked {
                            continue;
                        }
                        if !v.is_finite() {
                            return f64::INFINITY;
                        }
                        if n == 0.0 {
                            if v > 0.0 {
                                nll += v;
                            }
                        } else if v <= 0.0 {
                            return f64::INFINITY;
                        } else {
                            nll += data_bin_nll(v, n, saturated);
                        }
                        continue;
                    }

                    if !v.is_finite() || !tj.is_finite() {
                        return f64::INFINITY;
                    }
                    if v <= 0.0 {
                        if !masked && n > 0.0 {
                            return f64::INFINITY;
                        }
                        continue;
                    }

                    let s = v / tj;
                    let m = s * s;
                    let g = self.bb_gobs[j];
                    let beta_g = 1.0 + g / s;

                    let (beta, delta) = if let Some(x_f) = self.bb_frozen[j] {
                        (1.0 + x_f / s, (x_f - g) / s)
                    } else if masked {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        let clamped = (lo.is_finite() && g < lo) || (hi.is_finite() && g > hi);
                        if clamped {
                            let x_c = g.clamp(lo, hi);
                            (1.0 + x_c / s, (x_c - g) / s)
                        } else {
                            continue;
                        }
                    } else {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        if beta_g > 0.0 {
                            let delta_free = (n - v * beta_g) / (v + m);
                            let x_free = s * delta_free + g;
                            let clamped = (lo.is_finite() && x_free < lo)
                                || (hi.is_finite() && x_free > hi);
                            if clamped {
                                let x_c = x_free.clamp(lo, hi);
                                (1.0 + x_c / s, (x_c - g) / s)
                            } else {
                                (beta_g + delta_free, delta_free)
                            }
                        } else {
                            let beta_free = n / (v + m);
                            let x_free = s * (beta_free - 1.0);
                            let clamped = (lo.is_finite() && x_free < lo)
                                || (hi.is_finite() && x_free > hi);
                            if clamped {
                                let x_c = x_free.clamp(lo, hi);
                                (1.0 + x_c / s, (x_c - g) / s)
                            } else {
                                (beta_free, 0.0)
                            }
                        }
                    };

                    if !beta.is_finite() {
                        return f64::INFINITY;
                    }
                    if beta <= 0.0 {
                        if (!masked && n > 0.0) || beta_g > 0.0 || beta < 0.0 {
                            return f64::INFINITY;
                        }
                        continue;
                    }

                    if !masked {
                        let mu = v * beta;
                        nll += data_bin_nll(mu, n, saturated);
                    }

                    if beta_g > 0.0 {
                        nll += m * gamma_kl(beta, beta_g, delta);
                    } else {
                        nll += m * beta;
                    }
                }
            }
        }

        for &k in &self.poisson {
            if self.ignored_constraints.contains(&k) {
                continue;
            }
            let (v, g) = (params[k], self.gobs[k]);
            if v <= 0.0 {
                if g > 0.0 {
                    return f64::INFINITY;
                }
                nll += v;
            } else {
                nll += v - g * v.ln();
            }
        }
        for c in &self.constraints {
            if self.ignored_constraints.contains(&c.index) {
                continue;
            }
            let d = params[c.index] - self.gobs[c.index];
            let s = if d >= 0.0 { c.sigma_up } else { c.sigma_down };
            nll += 0.5 * (d / s).powi(2);
        }
        for fc in &self.formula_constraints {
            let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
            let val = fc.expr.eval_value(&args);
            nll += 0.5 * (val / fc.sigma).powi(2);
        }
        if !nll.is_finite() {
            return f64::INFINITY;
        }
        nll
    }

    fn nll_and_grad_inner(&self, params: &[f64], saturated: bool) -> (f64, Vec<f64>) {
        let n_cells = self.cells.len();
        let (f, coefficients) = self.log_factor(params);
        let base: Vec<f64> = (0..n_cells)
            .map(|i| {
                if self.rate[i] == 0.0 {
                    0.0
                } else {
                    self.rate[i] * f[i].exp()
                }
            })
            .collect();

        // Evaluate formula rateParams once with reverse-mode gradients
        let formula_evals: Vec<(f64, Vec<f64>)> = self
            .formulas
            .iter()
            .map(|fm| {
                let args: Vec<f64> = fm.args.iter().map(|&k| params[k]).collect();
                fm.expr.eval_grad(&args)
            })
            .collect();
        let formula_vals: Vec<f64> = formula_evals.iter().map(|(v, _)| *v).collect();
        let rp_factor = self.rate_param_factor_with_formulas(params, &formula_vals);

        // Evaluate yield_exprs once with reverse-mode gradients
        let ye_evals: Vec<(f64, Vec<f64>)> = self
            .yield_exprs
            .iter()
            .map(|ye| {
                let args: Vec<f64> = ye.args.iter().map(|&k| params[k]).collect();
                ye.expr.eval_grad(&args)
            })
            .collect();
        let scale_vec: Vec<f64> = (0..n_cells)
            .map(|i| match self.cell_yield_scale[i] {
                YieldScale::One => 1.0,
                YieldScale::Param(k) => params[k],
                YieldScale::Expr(e) => ye_evals[e].0,
            })
            .collect();

        let nu_c: Vec<f64> = (0..n_cells)
            .map(|i| base[i] * rp_factor[i] * scale_vec[i])
            .collect();
        let mut shape = vec![1.0; n_cells];
        let mut tmpl_adjoints: Vec<Option<TemplateAdjoint>> =
            Vec::with_capacity(self.templates.len());
        for t in &self.templates {
            if t.morphs.is_empty() {
                t.eval_shape_into(params, &mut shape);
                tmpl_adjoints.push(None);
            } else {
                tmpl_adjoints.push(Some(t.forward_adjoint(params, &mut shape)));
            }
        }
        for s in &self.cell_stats {
            match s.poisson {
                Some(n) => shape[s.cell] *= params[s.param] / n,
                None => shape[s.cell] += params[s.param] * self.rel_err[s.cell],
            }
        }
        let nu_b = self.sum_by_bin(nu_c.iter().zip(&shape).map(|(c, f)| c * f));
        let n_bins = self.bins.len();
        let t: Vec<f64>;
        let mut nll = 0.0;
        let mut d_nll_dv = vec![0.0; n_bins];
        let mut d_nll_dt = vec![0.0; n_bins];

        match self.mc_stat_model {
            McStatModel::GaussianBbLite => {
                let (x, t_vec) = self.bb_profile(&nu_c, &nu_b);
                t = t_vec;

                // expected count with the MC-stat shift; a bin observing 0 may reach expectation 0: its term is mu, no log
                let mut mu_b: Vec<f64> = (0..n_bins).map(|j| nu_b[j] + t[j] * x[j]).collect();
                let empty: Vec<bool> = self.n_obs.iter().map(|&n| n == 0.0).collect();
                let mut clamped_zero = vec![false; n_bins];
                let mut bb_pinned_zero = vec![false; n_bins];
                for j in 0..n_bins {
                    if self.channel_mask[j] {
                        continue;
                    }
                    if !mu_b[j].is_finite() {
                        return (f64::INFINITY, vec![0.0; params.len()]);
                    }
                    if empty[j] {
                        // For any unfrozen BB-lite bin observing n_b = 0 where the pinned root
                        // x_pin = -V_b / T_b exceeds the interior root x_int = g_b - T_b (and stays
                        // within effective BB bounds), the profiled expectation is pinned at mu_b = 0
                        // and the bin NLL is 0.5 * (-V_b / T_b - g_b)^2. Its exact derivative with
                        // respect to V_b and T_b uses effective pull -(x_b - g_b) / T_b (= V_b / T_b^2
                        // when g_b = 0).
                        if self.bb[j] && self.bb_frozen[j].is_none() && t[j] > 0.0 {
                            let (lo, hi) = self.bb_effective_bounds(j);
                            let x_pin = -nu_b[j] / t[j];
                            let x_int = self.bb_gobs[j] - t[j];
                            if x_pin > x_int && x_pin >= lo && x_pin <= hi {
                                bb_pinned_zero[j] = true;
                                mu_b[j] = 0.0;
                                continue;
                            }
                        }
                        // Otherwise, if mu_b < 0 (e.g. negative r / interference or frozen/bound-clamped BB),
                        // floor the Poisson expectation at 0 with zero pull so NLL and gradient stay consistent.
                        let bb_unfrozen_roundoff = self.bb[j]
                            && self.bb_frozen[j].is_none()
                            && nu_b[j] >= 0.0
                            && mu_b[j] >= -1e-12 * (nu_b[j].abs() + t[j] * x[j].abs()).max(1.0);
                        if mu_b[j] < 0.0 && !bb_unfrozen_roundoff {
                            clamped_zero[j] = true;
                        }
                        mu_b[j] = np_maximum(mu_b[j], 0.0);
                    } else if mu_b[j] <= 0.0 {
                        return (f64::INFINITY, vec![0.0; params.len()]);
                    }
                }
                for (j, &mu) in mu_b.iter().enumerate() {
                    if self.channel_mask[j] {
                        continue;
                    }
                    nll += data_bin_nll(mu, self.n_obs[j], saturated);
                }
                nll += 0.5
                    * (0..n_bins)
                        .filter(|&j| self.bb[j])
                        .map(|j| (x[j] - self.bb_gobs[j]).powi(2))
                        .sum::<f64>();
                for j in 0..n_bins {
                    if empty[j] || self.channel_mask[j] {
                        mu_b[j] = 1.0; // only n/mu is used below; n = 0 or masked there
                    }
                }

                // dNLL/dnu_c: through V_b, and through T_b (x_b is at its optimum or frozen, so dx_b/dtheta drops out;
                // when an unfrozen zero-count BB bin is pinned at x_b = -V_b / T_b, the exact effective pull is -(x_b - g_b)/T_b)
                for j in 0..n_bins {
                    let p = if self.channel_mask[j] || clamped_zero[j] {
                        0.0
                    } else if bb_pinned_zero[j] {
                        -(x[j] - self.bb_gobs[j]) / t[j]
                    } else {
                        1.0 - self.n_obs[j] / mu_b[j]
                    };
                    d_nll_dv[j] = p;
                    d_nll_dt[j] = p * x[j];
                }
            }
            McStatModel::GammaBbLite => {
                t = self.mc_error(&nu_c);
                for j in 0..n_bins {
                    let v = nu_b[j];
                    let tj = t[j];
                    let n = self.n_obs[j];
                    let masked = self.channel_mask[j];

                    if !self.bb[j] || tj <= 0.0 {
                        if masked {
                            continue;
                        }
                        if !v.is_finite() {
                            return (f64::INFINITY, vec![0.0; params.len()]);
                        }
                        if n == 0.0 {
                            if v > 0.0 {
                                nll += v;
                                d_nll_dv[j] = 1.0;
                            }
                        } else if v <= 0.0 {
                            return (f64::INFINITY, vec![0.0; params.len()]);
                        } else {
                            nll += data_bin_nll(v, n, saturated);
                            d_nll_dv[j] = 1.0 - n / v;
                        }
                        continue;
                    }

                    if !v.is_finite() || !tj.is_finite() {
                        return (f64::INFINITY, vec![0.0; params.len()]);
                    }
                    if v <= 0.0 {
                        if !masked && n > 0.0 {
                            return (f64::INFINITY, vec![0.0; params.len()]);
                        }
                        continue;
                    }

                    let s = v / tj;
                    let m = s * s;
                    let g = self.bb_gobs[j];
                    let beta_g = 1.0 + g / s;

                    let (beta, delta, fixed_x_opt) = if let Some(x_f) = self.bb_frozen[j] {
                        (1.0 + x_f / s, (x_f - g) / s, Some(x_f))
                    } else if masked {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        let clamped = (lo.is_finite() && g < lo) || (hi.is_finite() && g > hi);
                        if clamped {
                            let x_c = g.clamp(lo, hi);
                            (1.0 + x_c / s, (x_c - g) / s, Some(x_c))
                        } else {
                            // Unconstrained masked optimum: beta = beta_g (or 0+ if beta_g <= 0) => NLL_MC = 0, ds = 0
                            continue;
                        }
                    } else {
                        let (lo, hi) = self.bb_effective_bounds(j);
                        if beta_g > 0.0 {
                            let delta_free = (n - v * beta_g) / (v + m);
                            let x_free = s * delta_free + g;
                            let clamped =
                                (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
                            if clamped {
                                let x_c = x_free.clamp(lo, hi);
                                (1.0 + x_c / s, (x_c - g) / s, Some(x_c))
                            } else {
                                (beta_g + delta_free, delta_free, None)
                            }
                        } else {
                            let beta_free = n / (v + m);
                            let x_free = s * (beta_free - 1.0);
                            let clamped =
                                (lo.is_finite() && x_free < lo) || (hi.is_finite() && x_free > hi);
                            if clamped {
                                let x_c = x_free.clamp(lo, hi);
                                (1.0 + x_c / s, (x_c - g) / s, Some(x_c))
                            } else {
                                (beta_free, 0.0, None)
                            }
                        }
                    };

                    if !beta.is_finite() {
                        return (f64::INFINITY, vec![0.0; params.len()]);
                    }
                    if beta <= 0.0 {
                        if (!masked && n > 0.0) || beta_g > 0.0 || beta < 0.0 {
                            return (f64::INFINITY, vec![0.0; params.len()]);
                        }
                        continue;
                    }

                    let d_data_dv = if masked {
                        0.0
                    } else {
                        let mu = v * beta;
                        nll += data_bin_nll(mu, n, saturated);
                        if n > 0.0 {
                            beta - n / v
                        } else {
                            beta
                        }
                    };

                    let ds_mc = if beta_g > 0.0 {
                        let kl = gamma_kl(beta, beta_g, delta);
                        nll += m * kl;
                        2.0 * s * kl + g * safe_ln_ratio(beta, beta_g, delta)
                    } else {
                        nll += m * beta;
                        2.0 * s * beta
                    };

                    let ds_tot = if let Some(x_fix) = fixed_x_opt {
                        let m_obs = if beta_g > 0.0 { m * beta_g } else { 0.0 };
                        let dl_dbeta = if masked {
                            m - m_obs / beta
                        } else {
                            (v + m) - (n + m_obs) / beta
                        };
                        ds_mc - dl_dbeta * (x_fix / m)
                    } else {
                        ds_mc
                    };

                    d_nll_dv[j] = d_data_dv + ds_tot / tj;
                    d_nll_dt[j] = -(s * ds_tot) / tj;
                }
            }
        }

        let g_nu: Vec<f64> = (0..n_cells)
            .map(|i| {
                let b = self.cell_bin[i];
                let dv = d_nll_dv[b];
                let dt = d_nll_dt[b];
                if dv == 0.0 && dt == 0.0 {
                    return 0.0;
                }
                let d_t = if dt != 0.0 && self.bb[b] && t[b] > 0.0 && self.rel_err[i] != 0.0 {
                    self.rel_err[i].powi(2) * nu_c[i] / t[b]
                } else {
                    0.0
                };
                dv * shape[i] + dt * d_t
            })
            .collect();
        // dNLL/dlog(nu_c)
        let w: Vec<f64> = (0..n_cells).map(|i| g_nu[i] * nu_c[i]).collect();

        let mut grad = vec![0.0; params.len()];
        for (k, (column, c)) in self.lnn.iter().zip(&coefficients).enumerate() {
            // (avg^T w) da + (halfdiff^T w) db + (log_hi^T w) dc + (log_lo^T w) dd, the non-zero terms only
            grad[k] += if c.da != 0.0 {
                let (mut avg_w, mut halfdiff_w) = (0.0, 0.0);
                for ((&cell, avg), halfdiff) in
                    column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
                {
                    avg_w += avg * w[cell as usize];
                    halfdiff_w += halfdiff * w[cell as usize];
                }
                avg_w * c.da + halfdiff_w * c.db
            } else {
                let (log_kappa, slope) = if c.dc != 0.0 {
                    (&column.log_hi, c.dc)
                } else {
                    (&column.log_lo, c.dd)
                };
                column
                    .cells
                    .iter()
                    .zip(log_kappa)
                    .map(|(&cell, lk)| lk * w[cell as usize])
                    .sum::<f64>()
                    * slope
            };
        }
        // d nu_c / d rp_j = nu_c without rp_j: the product of the cell's other rateParams, so it stays right when
        // rp_j = 0 (a normalisation on its lower bound)
        let rp = &params[self.n_lnn..self.n_lnn + self.n_rp];
        for (j, cells) in self.rate_param_cells.iter().enumerate() {
            grad[self.n_lnn + j] += cells
                .iter()
                .map(|&i| {
                    let others: f64 = self.cell_rate_params[i]
                        .iter()
                        .filter(|&&k| k != j)
                        .map(|&k| rp[k])
                        .product();
                    let formulas: f64 = self
                        .formulas
                        .iter()
                        .enumerate()
                        .filter(|(_, fm)| fm.cells.binary_search(&i).is_ok())
                        .map(|(fi, _)| formula_vals[fi])
                        .product();
                    g_nu[i] * base[i] * scale_vec[i] * others * formulas
                })
                .sum::<f64>();
        }
        // Physics-model yield scales (POIs and yield expressions)
        let mut ye_adjoint = vec![0.0; self.yield_exprs.len()];
        for i in 0..n_cells {
            match self.cell_yield_scale[i] {
                YieldScale::One => {}
                YieldScale::Param(k) => {
                    grad[k] += g_nu[i] * base[i] * rp_factor[i];
                }
                YieldScale::Expr(e) => {
                    ye_adjoint[e] += g_nu[i] * base[i] * rp_factor[i];
                }
            }
        }
        for (e, &adj) in ye_adjoint.iter().enumerate() {
            if adj == 0.0 {
                continue;
            }
            for (&k, &d) in self.yield_exprs[e].args.iter().zip(&ye_evals[e].1) {
                grad[k] += adj * d;
            }
        }
        // a formula rateParam's dependencies, by the chain rule
        for (fi, fm) in self.formulas.iter().enumerate() {
            let (value, ref df) = formula_evals[fi];
            let d_f: f64 = fm
                .cells
                .iter()
                .map(|&i| {
                    let others = if value != 0.0 {
                        rp_factor[i] / value
                    } else {
                        let rp_prod: f64 = self.cell_rate_params[i].iter().map(|&k| rp[k]).product();
                        let other_formulas: f64 = self
                            .formulas
                            .iter()
                            .enumerate()
                            .filter(|&(oj, ofm)| oj != fi && ofm.cells.binary_search(&i).is_ok())
                            .map(|(oj, _)| formula_vals[oj])
                            .product();
                        rp_prod * other_formulas
                    };
                    g_nu[i] * base[i] * scale_vec[i] * others
                })
                .sum();
            for (&k, &d) in fm.args.iter().zip(df) {
                grad[k] += d_f * d;
            }
        }
        // shape systematics: exact O(M B) reverse-mode adjoint through normalization, floor clamp/exp, and morphs
        let stat_factor: Vec<f64> = if self.cell_stats.is_empty() {
            Vec::new()
        } else {
            let mut v = vec![1.0; n_cells];
            for s in &self.cell_stats {
                if let Some(n) = s.poisson {
                    v[s.cell] *= params[s.param] / n;
                }
            }
            v
        };
        let mut hbar = Vec::new();
        for (t, state_opt) in self.templates.iter().zip(&tmpl_adjoints) {
            let Some(state) = state_opt else {
                continue;
            };
            hbar.clear();
            hbar.reserve(t.h0.len());
            let mut any_nonzero = false;
            for &c in &t.cells {
                let sf = if stat_factor.is_empty() {
                    1.0
                } else {
                    stat_factor[c]
                };
                let wb = d_nll_dv[self.cell_bin[c]] * nu_c[c] * sf;
                if wb != 0.0 {
                    any_nonzero = true;
                }
                hbar.push(wb);
            }
            if !any_nonzero {
                continue;
            }
            if state.renormalise {
                let wf: f64 = hbar.iter().zip(&state.f).map(|(&w, &f)| w * f).sum();
                for (ah, &dv) in hbar.iter_mut().zip(&state.dv_dhraw) {
                    *ah = ((*ah - wf) / state.denom) * dv;
                }
            } else {
                for (ah, &dv) in hbar.iter_mut().zip(&state.dv_dhraw) {
                    *ah = (*ah / state.denom) * dv;
                }
            }
            for (m, &s_eff) in t.morphs.iter().zip(&state.morph_s_eff) {
                let mut acc = 0.0;
                for ((&ah, &d_b), &s_b) in hbar.iter().zip(&m.diff).zip(&m.sum) {
                    acc += ah * (d_b + s_eff * s_b);
                }
                grad[m.param] += 0.5 * m.scale * acc;
            }
        }
        for s in &self.cell_stats {
            let (pb, c) = (d_nll_dv[self.cell_bin[s.cell]], nu_c[s.cell]);
            grad[s.param] += match s.poisson {
                Some(n) => pb * c * (shape[s.cell] / params[s.param].max(f64::MIN_POSITIVE)).max(0.0) * if n > 0.0 { 1.0 } else { 0.0 },
                None => pb * c * self.rel_err[s.cell],
            };
        }
        for &k in &self.poisson {
            if self.ignored_constraints.contains(&k) {
                continue;
            }
            let (v, g) = (params[k], self.gobs[k]);
            if v <= 0.0 {
                if g > 0.0 {
                    return (f64::INFINITY, vec![0.0; params.len()]);
                }
                nll += v;
                grad[k] += 1.0;
            } else {
                nll += v - g * v.ln();
                grad[k] += 1.0 - g / v;
            }
        }
        for c in &self.constraints {
            if self.ignored_constraints.contains(&c.index) {
                continue;
            }
            let (cnll, cgrad) = c.nll_and_grad(params[c.index], self.gobs[c.index]);
            nll += cnll;
            grad[c.index] += cgrad;
        }
        for fc in &self.formula_constraints {
            let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
            let (val, df) = fc.expr.eval_grad(&args);
            nll += 0.5 * (val / fc.sigma).powi(2);
            let scale = val / (fc.sigma * fc.sigma);
            for (&k, &d) in fc.args.iter().zip(&df) {
                grad[k] += scale * d;
            }
        }
        if !nll.is_finite() {
            return (f64::INFINITY, vec![0.0; params.len()]);
        }
        (nll, grad)
    }
}

/// Rejection-sample from `draw` until the sample falls inside `[lo, hi]`, avoiding a Dirac spike
/// from boundary clamping (matching RooFit's truncated sampling). Falls back to clamping after
/// 10,000 attempts (or immediately on degenerate bounds `lo >= hi`).
pub(crate) fn sample_within(lo: f64, hi: f64, mut draw: impl FnMut() -> f64) -> f64 {
    if lo >= hi || lo.is_nan() || hi.is_nan() {
        return draw().clamp(lo, hi);
    }
    let mut v = draw();
    for _ in 0..10_000 {
        if v >= lo && v <= hi {
            return v;
        }
        v = draw();
    }
    v.clamp(lo, hi)
}

/// Rewrite named parameter identifiers in a `constr` formula (e.g. `nu0-2*nu1+nu2` with
/// `args = ["nu0", "nu1", "nu2"]`) into `@0`, `@1`, `@2` for `formula::parse`, leaving
/// function calls (`exp(...)`, `TMath::Sqrt(...)`) and existing `@i` tokens untouched.
fn rewrite_named_formula(formula: &str, args: &[String]) -> String {
    if args.is_empty() || formula.contains('@') {
        return formula.to_string();
    }
    let bytes = formula.as_bytes();
    let mut out = String::with_capacity(formula.len());
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b':')
            {
                i += 1;
            }
            let ident = &formula[start..i];
            // Check whether next non-whitespace byte is '(' (a function call)
            let mut j = i;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            let is_call = j < bytes.len() && bytes[j] == b'(';
            if !is_call {
                if let Some(pos) = args.iter().position(|a| a == ident) {
                    out.push('@');
                    out.push_str(&pos.to_string());
                    continue;
                }
            }
            out.push_str(ident);
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    out
}
