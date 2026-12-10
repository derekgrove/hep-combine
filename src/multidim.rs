//! Multi-POI `MultiDimFit` profile-likelihood engine (CMS Combine `-M MultiDimFit`, `G2.02` & `G2.09`).
//!
//! Operates over arbitrary active Parameters of Interest (`model.pois`, 1D, 2D, ..., $K$-D, or an explicit
//! `-P` / `parameters` subset) and implements all ten `MultiDimFit` algorithms:
//! - [`MultiDimAlgo::None`]: global ML fit across active POIs.
//! - [`MultiDimAlgo::Singles`]: 1D profile-likelihood 68% (and optional 95%) intervals for every active POI,
//!   honoring `float_other_pois`, `robust_fit`, and Combine's `0.494473` vs `0.5` error-level split.
//! - [`MultiDimAlgo::Grid`]: 1D, 2D, and $N$-D Cartesian profile-likelihood grids with `points` / `grid_points`,
//!   `align_edges`, `square_dist_poi_step`, `first_point` / `last_point` slicing, `float_other_pois`, `fast_scan`,
//!   `auto_bounds_pois` / `auto_max_pois`, parallelized via `rayon`.
//! - [`MultiDimAlgo::Cross`]: exact axis-aligned (`doBox`) and diagonal boundary crossings where
//!   $2\Delta\mathrm{NLL} = F^{-1}_{\chi^2_K}(\mathrm{CL})$.
//! - [`MultiDimAlgo::Contour2D`]: smooth 2D confidence contours at requested CLs (default 68% [$2\Delta\mathrm{NLL} = 2.2957$]
//!   and 95% [$2\Delta\mathrm{NLL} = 5.9915$]) combining exact radial Brent root-finding with marching squares over
//!   a refined 2D profile grid.
//! - [`MultiDimAlgo::Random`]: deterministic seeded uniform or Latin Hypercube sampling inside the $K$-D POI box,
//!   parallelized via `rayon`.
//! - [`MultiDimAlgo::Fixed`]: profiled $2\Delta\mathrm{NLL}$, $\chi^2_K$ $p$-value, and conditional fit at a
//!   fixed POI point (e.g. SM `(1.0, 1.0)`).
//! - [`MultiDimAlgo::FromFile`]: parallel profiled evaluation across an arbitrary table of POI points parsed via
//!   [`parse_points_csv`] (`--fromfile pts.csv`).
//! - [`MultiDimAlgo::Impact`]: single-nuisance impact mode refitting active POIs at $\hat\theta \pm \sigma_\theta$.
//! - [`MultiDimAlgo::Mus`]: multi-signal strength summary mode across all active POIs.
//!
//! All NLL differences are strictly referenced to the global minimum (`delta_nll = nll - best_nll >= 0`). If any
//! scanned point uncovers a strictly deeper minimum than the initial fit, the global minimum is polished and updated,
//! a warning is recorded, and all `delta_nll` / `quantile_expected` entries are re-zeroed relative to the true minimum.

use std::collections::HashMap;
use std::fmt::Write as _;

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;
use serde_json::{json, Map, Value};
use statrs::distribution::{ChiSquared, ContinuousCDF};

use crate::error::{EngineError, EngineResult};
use crate::fit::{fit_with, minimize_typed as fit_minimize, FitResult, Metric, Rng};
use crate::krylov::{exact_hessian, FactoredHessian};
use crate::model::Model;
use crate::pyfmt::g;
use crate::roots::brentq;
use crate::stats::{norm_isf, norm_sf};

/// Exact $1\sigma$ (68.2689% CL) 1D profile-likelihood NLL rise ($\Delta\mathrm{NLL} = 0.5$).
pub const DELTA_NLL_1SIGMA: f64 = 0.5;

/// Combine's `FitterAlgoBase` 68.00% CL 1D NLL rise: $\frac{1}{2} F^{-1}_{\chi^2_1}(0.68) \approx 0.4944732407$.
/// Used by Combine's `--robustFit 1` and `--X-rtd MINIMIZER_no_analytic`.
pub const DELTA_NLL_68_COMBINE: f64 = 0.494_473_240_739_011_4;

/// 1D 95.00% CL NLL rise: $\frac{1}{2} F^{-1}_{\chi^2_1}(0.95) \approx 1.92072941$.
pub const DELTA_NLL_95_1D: f64 = 1.920_729_410_347_062;

/// Standard $1\sigma$ confidence level $\operatorname{erf}(1/\sqrt{2}) \approx 0.68268949$.
/// In 2D, $F^{-1}_{\chi^2_2}(\mathrm{CL}_{1\sigma}) = -2\ln(1 - \mathrm{CL}_{1\sigma}) \approx 2.2957489$.
pub const CL_1SIGMA: f64 = 0.682_689_492_137_085_9;

/// Standard 2D 68.27% CL ($1\sigma$) contour level in $2\Delta\mathrm{NLL}$: $2.2957489\ldots$
pub const TWO_DELTA_NLL_2D_68: f64 = 2.295_748_928_898_636;

/// Standard 2D 95.00% CL contour level in $2\Delta\mathrm{NLL}$: $F^{-1}_{\chi^2_2}(0.95) = 5.9914645\ldots$
pub const TWO_DELTA_NLL_2D_95: f64 = 5.991_464_547_107_982;

/// Relative NLL improvement threshold beyond which a scanned point triggers a deeper-minimum update.
const DEEPER_MIN_TOL: f64 = 1e-5;

/// Chi-squared upper-tail quantile $F^{-1}_{\chi^2_k}(\mathrm{cl})$ for $k \ge 1$ degrees of freedom and
/// $\mathrm{cl} \in (0, 1)$.
pub fn chi2_quantile(cl: f64, ndof: usize) -> Result<f64, String> {
    if ndof == 0 {
        return Err("chi2_quantile: degrees of freedom must be >= 1".into());
    }
    if !(cl > 0.0 && cl < 1.0 && cl.is_finite()) {
        return Err(format!("chi2_quantile: cl must lie in (0, 1), got {cl}"));
    }
    let q = match ndof {
        1 => {
            let z = norm_isf(0.5 * (1.0 - cl));
            z * z
        }
        2 => -2.0 * (1.0 - cl).ln(),
        k => {
            let dist = ChiSquared::new(k as f64).map_err(|e| format!("chi2_quantile: {e}"))?;
            dist.inverse_cdf(cl)
        }
    };
    Ok(q)
}

/// Chi-squared upper-tail probability $p = 1 - F_{\chi^2_k}(2\Delta\mathrm{NLL})$ (Combine's
/// `ROOT::Math::chisquared_cdf_c(q, k)`). Returns `1.0` for `two_delta_nll <= 0` and `0.0` for non-finite values.
pub fn chi2_pvalue(two_delta_nll: f64, ndof: usize) -> f64 {
    if ndof == 0 || !two_delta_nll.is_finite() {
        return 0.0;
    }
    if two_delta_nll <= 0.0 {
        return 1.0;
    }
    match ndof {
        1 => (2.0 * norm_sf(two_delta_nll.sqrt())).clamp(0.0, 1.0),
        2 => (-0.5 * two_delta_nll).exp().clamp(0.0, 1.0),
        k => ChiSquared::new(k as f64)
            .map(|d| d.sf(two_delta_nll).clamp(0.0, 1.0))
            .unwrap_or(0.0),
    }
}

/// Algorithm executed by [`multi_dim_fit`].
#[derive(Debug, Clone, PartialEq)]
pub enum MultiDimAlgo {
    /// Global best fit across all active POIs (`--algo none`).
    None,
    /// 1D 68% (and optional 95%) profile-likelihood interval for every active POI (`--algo singles`).
    Singles,
    /// 1D, 2D, or $N$-D Cartesian profile-likelihood grid (`--algo grid`).
    Grid,
    /// Exact axis-aligned (`doBox`) and diagonal confidence-region boundary points where
    /// $2\Delta\mathrm{NLL} = F^{-1}_{\chi^2_K}(\mathrm{cl})$ (`--algo cross`).
    Cross,
    /// Smooth 2D confidence contour curves at requested CLs via radial root-finding + marching squares
    /// over a refined 2D profile grid (`--algo contour2d`).
    Contour2D,
    /// Deterministic seeded uniform or Latin Hypercube sampling of `points` coordinates inside the $K$-D POI box
    /// (`--algo random`).
    Random,
    /// Evaluate profiled $2\Delta\mathrm{NLL}$, $\chi^2_K$ $p$-value, and conditional fit at `opts.fixed_point`
    /// (`--algo fixed`).
    Fixed,
    /// Evaluate profiled $2\Delta\mathrm{NLL}$ across an arbitrary list of `(name, value)` POI points
    /// (`--fromfile pts.csv`).
    FromFile(Vec<Vec<(String, f64)>>),
    /// Single-nuisance impact mode: find $\pm 1\sigma$ interval of the named nuisance and refit all active POIs
    /// (`--algo impact`).
    Impact(String),
    /// Multi-signal strength summary mode across all active POIs (`--algo mus`).
    Mus,
}

impl MultiDimAlgo {
    /// Short Combine-style algorithm name.
    pub fn name(&self) -> &'static str {
        match self {
            MultiDimAlgo::None => "none",
            MultiDimAlgo::Singles => "singles",
            MultiDimAlgo::Grid => "grid",
            MultiDimAlgo::Cross => "cross",
            MultiDimAlgo::Contour2D => "contour2d",
            MultiDimAlgo::Random => "random",
            MultiDimAlgo::Fixed => "fixed",
            MultiDimAlgo::FromFile(_) => "fromfile",
            MultiDimAlgo::Impact(_) => "impact",
            MultiDimAlgo::Mus => "mus",
        }
    }
}

/// Configuration for [`multi_dim_fit`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct MultiDimOptions {
    /// Algorithm to execute (default: [`MultiDimAlgo::None`]).
    pub algo: MultiDimAlgo,
    /// Explicit subset of parameters to scan/fit (`-P p1 -P p2`). Empty = all active `model.pois`.
    pub parameters: Vec<String>,
    /// Keep non-selected model POIs floating (`true`, `--floatOtherPOIs 1`) or frozen at initial values (`false`, default).
    pub float_other_pois: bool,
    /// Confidence level for `Cross` (and single-CL helpers); default `0.68268949...` ($1\sigma$).
    pub cl: f64,
    /// Use Combine's exact 68.00% CL threshold (`0.494473...`) instead of $1\sigma$ (`0.5`) in `Singles` / `Impact`.
    pub combine_exact_68: bool,
    /// Enable Combine's `--robustFit 1` mode (uses `DELTA_NLL_68_COMBINE` unless overridden by `delta_nll`).
    pub robust_fit: bool,
    /// Also compute 95% CL intervals in `Singles` and `Mus` (`--do95`).
    pub do_95: bool,
    /// Explicit $\Delta\mathrm{NLL}$ crossing level override for `Singles` / `Impact` (e.g. `Some(0.5)` or
    /// `Some(0.4944731145)`). When `None`, uses `0.494473...` if `robust_fit || combine_exact_68`, else `0.5`.
    pub delta_nll: Option<f64>,
    /// Target total point count for `Grid`, `Random`, and `Contour2D` (default: `50`).
    pub points: usize,
    /// Optional explicit per-axis point counts for `Grid` (`--gridPoints n1,n2,...`); overrides `points` if non-empty.
    pub grid_points: Vec<usize>,
    /// Align grid points onto exact `[min, max]` edges (`--alignEdges 1`; default `false` = cell-centered).
    pub align_edges: bool,
    /// Use Combine's `--squareDistPoiStep` spacing (denser near range midpoint).
    pub square_dist_poi_step: bool,
    /// Optional 0-based inclusive start index for splitting a grid scan (`--firstPoint`).
    pub first_point: Option<usize>,
    /// Optional 0-based inclusive end index for splitting a grid scan (`--lastPoint`).
    pub last_point: Option<usize>,
    /// Hold all non-scanned nuisances (including BB-lite bins) fixed at global best-fit values without profiling
    /// (`--fastScan`).
    pub fast_scan: bool,
    /// Skip the initial global fit and reference `delta_nll` to `model.initial` (`--skipInitialFit`).
    pub skip_initial_fit: bool,
    /// Auto-expand both lower and upper bounds of named POIs (or `"*"` for all active POIs) when fitted within
    /// 10% of a finite boundary (`--autoBoundsPOIs`).
    pub auto_bounds_pois: Vec<String>,
    /// Auto-expand upper bound of named POIs (or `"*"` for all active POIs) when fitted within 10% of a finite
    /// upper boundary (`--autoMaxPOIs`).
    pub auto_max_pois: Vec<String>,
    /// Fixed coordinates for [`MultiDimAlgo::Fixed`] (`--fixedPointPOIs k1=v1,k2=v2`).
    pub fixed_point: Vec<(String, f64)>,
    /// Confidence levels for [`MultiDimAlgo::Contour2D`]. Default: `[CL_1SIGMA, 0.95]`
    /// (giving $2\Delta\mathrm{NLL} = 2.2957$ and $5.9915$ in 2D).
    pub contour_cls: Vec<f64>,
    /// Per-axis resolution for `Contour2D`'s refined 2D profile grid (`None` => `21`, or `ceil(sqrt(points))` if larger).
    pub contour_grid_points: Option<usize>,
    /// Number of radial rays for `Contour2D`'s exact radial Brent root-finding (default: `72`).
    pub contour_radial_rays: usize,
    /// Deterministic RNG seed for [`MultiDimAlgo::Random`] (default: `123456`).
    pub seed: u64,
    /// Use stratified Latin Hypercube Sampling instead of uniform sampling in [`MultiDimAlgo::Random`].
    pub latin_hypercube: bool,
    /// Extra parameter names (including `prop_bin*`) to record at every evaluated point (`--trackParameters`).
    pub track_parameters: Vec<String>,
    /// Extra parameter names whose Hesse errors to record at every evaluated point (`--trackErrors`).
    pub track_errors: Vec<String>,
    /// EDM tolerance forwarded to [`fit_with`] (default: `1e-6`).
    pub tolerance: f64,
    /// Maximum Newton iterations forwarded to [`fit_with`] (default: `50`).
    pub max_newton: usize,
    /// Enable parallel two-phase continuation sweeps for 1D and 2D profile grid scans
    /// (`TOY-11`, `REV-STAT-14`, default: `true`): Phase 1 evaluates all grid points in parallel
    /// across all CPU cores; Phase 2 runs parallel neighbor-seeded wavefront sweeps only when
    /// non-convergence, concave NLL discontinuities, or nuisance branch jumps are detected,
    /// recovering the exact lower envelope on multimodal likelihoods with full multi-core scaling
    /// on smooth unimodal profiles. Set `false` (or use [`MultiDimOptions::with_continuation`])
    /// to disable Phase 2 continuation sweeps.
    pub continuation: bool,
    /// Include diagonal-ray boundary crossings in addition to the `2K` axis-aligned extrema in
    /// [`MultiDimAlgo::Cross`] (`TOY-19`; default `false` to match CMS Combine's `1 + 2K` row count).
    pub include_diagonal_rays: bool,
    /// When `true`, keep row 0 anchored to the initial global fit and emit unclamped negative
    /// `delta_nll` values (with a warning) if a grid scan discovers a deeper basin, matching
    /// CMS Combine `-M MultiDimFit --algo grid` (`EXT-28`). Default `false` (re-zeroes to the
    /// deeper minimum).
    pub preserve_initial_reference: bool,
    /// Enable exact second-order predictor-corrector tangent continuation for 1D and 2D
    /// [`MultiDimAlgo::Grid`] scans (`Wave 5 §2`, default `false`).
    ///
    /// Computes exact implicit profile tangents $d\theta / dr = -H_{\theta\theta}^{-1} H_{\theta r}$
    /// from [`crate::krylov::exact_hessian`], predicts $\theta_{\text{pred}}(r_{j+1}) = \theta^*(r_j) + \Delta r \, (d\theta / dr)$,
    /// polishes with 1–4 projected exact-Hessian Newton corrector steps, and falls back automatically
    /// to Wave 2 preconditioned L-BFGS-B across morphing kinks (`|\theta| = 1`), active bound switches,
    /// or non-decreasing steps.
    pub tangent_continuation: bool,
}

impl Default for MultiDimOptions {
    fn default() -> Self {
        MultiDimOptions {
            algo: MultiDimAlgo::None,
            parameters: Vec::new(),
            float_other_pois: false,
            cl: CL_1SIGMA,
            combine_exact_68: false,
            robust_fit: false,
            do_95: false,
            delta_nll: None,
            points: 50,
            grid_points: Vec::new(),
            align_edges: false,
            square_dist_poi_step: false,
            first_point: None,
            last_point: None,
            fast_scan: false,
            skip_initial_fit: false,
            auto_bounds_pois: Vec::new(),
            auto_max_pois: Vec::new(),
            fixed_point: Vec::new(),
            contour_cls: vec![CL_1SIGMA, 0.95],
            contour_grid_points: None,
            contour_radial_rays: 72,
            seed: 123_456,
            latin_hypercube: false,
            track_parameters: Vec::new(),
            track_errors: Vec::new(),
            tolerance: 1e-6,
            max_newton: 50,
            continuation: true,
            include_diagonal_rays: false,
            preserve_initial_reference: false,
            tangent_continuation: false,
        }
    }
}

impl MultiDimOptions {
    /// Set the algorithm to execute (`--algo`).
    pub fn with_algo(mut self, algo: MultiDimAlgo) -> Self {
        self.algo = algo;
        self
    }

    /// Set the explicit subset of parameters to scan/fit (`-P`).
    pub fn with_parameters(mut self, parameters: Vec<String>) -> Self {
        self.parameters = parameters;
        self
    }

    /// Keep non-selected model POIs floating (`--floatOtherPOIs 1`) or frozen (`false`).
    pub fn with_float_other_pois(mut self, float_other_pois: bool) -> Self {
        self.float_other_pois = float_other_pois;
        self
    }

    /// Set the confidence level for `Cross` and single-CL helpers.
    pub fn with_cl(mut self, cl: f64) -> Self {
        self.cl = cl;
        self
    }

    /// Use Combine's exact 68.00% CL threshold (`0.494473...`) instead of $1\sigma$ (`0.5`).
    pub fn with_combine_exact_68(mut self, combine_exact_68: bool) -> Self {
        self.combine_exact_68 = combine_exact_68;
        self
    }

    /// Enable or disable Combine's `--robustFit 1` mode.
    pub fn with_robust_fit(mut self, robust_fit: bool) -> Self {
        self.robust_fit = robust_fit;
        self
    }

    /// Also compute 95% CL intervals in `Singles` and `Mus` (`--do95`).
    pub fn with_do_95(mut self, do_95: bool) -> Self {
        self.do_95 = do_95;
        self
    }

    /// Override the $\Delta\mathrm{NLL}$ crossing level for `Singles` / `Impact`.
    pub fn with_delta_nll(mut self, delta_nll: Option<f64>) -> Self {
        self.delta_nll = delta_nll;
        self
    }

    /// Set the target total point count for `Grid`, `Random`, and `Contour2D`.
    pub fn with_points(mut self, points: usize) -> Self {
        self.points = points;
        self
    }

    /// Set explicit per-axis point counts for `Grid` (`--gridPoints`).
    pub fn with_grid_points(mut self, grid_points: Vec<usize>) -> Self {
        self.grid_points = grid_points;
        self
    }

    /// Align grid points onto exact `[min, max]` edges (`--alignEdges 1`).
    pub fn with_align_edges(mut self, align_edges: bool) -> Self {
        self.align_edges = align_edges;
        self
    }

    /// Use Combine's `--squareDistPoiStep` spacing.
    pub fn with_square_dist_poi_step(mut self, square_dist_poi_step: bool) -> Self {
        self.square_dist_poi_step = square_dist_poi_step;
        self
    }

    /// Set the 0-based inclusive start index for splitting a grid scan (`--firstPoint`).
    pub fn with_first_point(mut self, first_point: Option<usize>) -> Self {
        self.first_point = first_point;
        self
    }

    /// Set the 0-based inclusive end index for splitting a grid scan (`--lastPoint`).
    pub fn with_last_point(mut self, last_point: Option<usize>) -> Self {
        self.last_point = last_point;
        self
    }

    /// Hold all non-scanned nuisances fixed at global best-fit values (`--fastScan`).
    pub fn with_fast_scan(mut self, fast_scan: bool) -> Self {
        self.fast_scan = fast_scan;
        self
    }

    /// Skip the initial global fit (`--skipInitialFit`).
    pub fn with_skip_initial_fit(mut self, skip_initial_fit: bool) -> Self {
        self.skip_initial_fit = skip_initial_fit;
        self
    }

    /// Set auto-expanded POI bounds names (`--autoBoundsPOIs`).
    pub fn with_auto_bounds_pois(mut self, auto_bounds_pois: Vec<String>) -> Self {
        self.auto_bounds_pois = auto_bounds_pois;
        self
    }

    /// Set auto-expanded upper POI bounds names (`--autoMaxPOIs`).
    pub fn with_auto_max_pois(mut self, auto_max_pois: Vec<String>) -> Self {
        self.auto_max_pois = auto_max_pois;
        self
    }

    /// Set fixed POI coordinates for [`MultiDimAlgo::Fixed`].
    pub fn with_fixed_point(mut self, fixed_point: Vec<(String, f64)>) -> Self {
        self.fixed_point = fixed_point;
        self
    }

    /// Set confidence levels for [`MultiDimAlgo::Contour2D`].
    pub fn with_contour_cls(mut self, contour_cls: Vec<f64>) -> Self {
        self.contour_cls = contour_cls;
        self
    }

    /// Set per-axis resolution for `Contour2D`'s refined 2D profile grid.
    pub fn with_contour_grid_points(mut self, contour_grid_points: Option<usize>) -> Self {
        self.contour_grid_points = contour_grid_points;
        self
    }

    /// Set the number of radial rays for `Contour2D`.
    pub fn with_contour_radial_rays(mut self, contour_radial_rays: usize) -> Self {
        self.contour_radial_rays = contour_radial_rays;
        self
    }

    /// Set the deterministic RNG seed for [`MultiDimAlgo::Random`].
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Enable or disable Latin Hypercube Sampling in [`MultiDimAlgo::Random`].
    pub fn with_latin_hypercube(mut self, latin_hypercube: bool) -> Self {
        self.latin_hypercube = latin_hypercube;
        self
    }

    /// Set extra parameter names to record at every evaluated point (`--trackParameters`).
    pub fn with_track_parameters(mut self, track_parameters: Vec<String>) -> Self {
        self.track_parameters = track_parameters;
        self
    }

    /// Set extra parameter names whose Hesse errors to record (`--trackErrors`).
    pub fn with_track_errors(mut self, track_errors: Vec<String>) -> Self {
        self.track_errors = track_errors;
        self
    }

    /// Set EDM tolerance forwarded to [`fit_with`].
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    /// Set maximum Newton iterations forwarded to [`fit_with`].
    pub fn with_max_newton(mut self, max_newton: usize) -> Self {
        self.max_newton = max_newton;
        self
    }

    /// Enable or disable parallel two-phase continuation sweeps for 1D and 2D grid scans
    /// (`TOY-11`, `REV-STAT-14`).
    pub fn with_continuation(mut self, continuation: bool) -> Self {
        self.continuation = continuation;
        self
    }

    /// Include diagonal-ray boundary crossings in [`MultiDimAlgo::Cross`].
    pub fn with_include_diagonal_rays(mut self, include_diagonal_rays: bool) -> Self {
        self.include_diagonal_rays = include_diagonal_rays;
        self
    }

    /// Keep row 0 anchored to the initial global fit without re-zeroing on deeper basins.
    pub fn with_preserve_initial_reference(mut self, preserve_initial_reference: bool) -> Self {
        self.preserve_initial_reference = preserve_initial_reference;
        self
    }

    /// Enable or disable exact predictor-corrector tangent continuation for 1D and 2D grid scans
    /// (`Wave 5 §2`).
    pub fn with_tangent_continuation(mut self, tangent_continuation: bool) -> Self {
        self.tangent_continuation = tangent_continuation;
        self
    }

    /// Effective 68% $\Delta\mathrm{NLL}$ target for `Singles`, `Impact`, and `Mus`.
    pub fn effective_delta_nll_68(&self) -> f64 {
        self.delta_nll.unwrap_or(if self.robust_fit || self.combine_exact_68 {
            DELTA_NLL_68_COMBINE
        } else {
            DELTA_NLL_1SIGMA
        })
    }
}

/// One evaluated row of a `MultiDimFit` run (mirrors one entry of Combine's `limit` TTree).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiDimPoint {
    /// Values of the active POIs in the order of [`MultiDimResult::poi_names`].
    pub poi_values: Vec<f64>,
    /// $\Delta\mathrm{NLL} = \mathrm{NLL} - \mathrm{NLL}_{\mathrm{best}} \ge 0$ (no factor of 2).
    pub delta_nll: f64,
    /// Absolute NLL at this point (same convention as `FitResult::nll`).
    pub nll: f64,
    /// Combine `quantileExpected` value (`-1.0` best fit; `-0.32`/`+0.32` singles 68%; `-0.05`/`+0.05` singles 95%;
    /// `+0.32` impact; $1 - F_{\chi^2_K}(2\Delta\mathrm{NLL})$ for grid/fixed/random/fromfile; $1 - \mathrm{cl}$ for cross).
    pub quantile_expected: f64,
    /// Whether the underlying conditional fit converged (always `true` for finite `fast_scan` evaluations).
    pub converged: bool,
    /// Tracked parameter values (`--trackParameters`).
    pub tracked_params: Vec<(String, f64)>,
    /// Tracked parameter Hesse errors (`--trackErrors`).
    pub tracked_errors: Vec<(String, f64)>,
}

/// 1D profile-likelihood interval for one active POI (populated by `Singles` and `Mus`).
#[derive(Debug, Clone, PartialEq)]
pub struct SinglesInterval {
    /// Parameter name.
    pub name: String,
    /// Best-fit value $\hat\mu$.
    pub best: f64,
    /// Lower 68% endpoint.
    pub lo_68: f64,
    /// Upper 68% endpoint.
    pub hi_68: f64,
    /// Lower 68% uncertainty magnitude $\hat\mu - \mu_{\mathrm{lo}} \ge 0$.
    pub err_lo_68: f64,
    /// Upper 68% uncertainty magnitude $\mu_{\mathrm{hi}} - \hat\mu \ge 0$.
    pub err_hi_68: f64,
    /// Symmetric Hesse error from the global fit covariance matrix (NaN if singular).
    pub hesse_err: f64,
    /// Optional 95% CL interval `(lo_95, hi_95)` when `do_95` is enabled.
    pub interval_95: Option<(f64, f64)>,
    /// Whether the lower 68% search hit a parameter bound before reaching `delta_nll`.
    pub hit_lo_bound: bool,
    /// Whether the upper 68% search hit a parameter bound before reaching `delta_nll`.
    pub hit_hi_bound: bool,
}

/// One 2D confidence contour level computed by [`MultiDimAlgo::Contour2D`].
#[derive(Debug, Clone, PartialEq)]
pub struct Contour2DLevel {
    /// Confidence level (e.g. `CL_1SIGMA` or `0.95`).
    pub cl: f64,
    /// Target $2\Delta\mathrm{NLL}$ threshold $F^{-1}_{\chi^2_K}(\mathrm{cl})$ (e.g. `2.2957` or `5.9915`).
    pub level: f64,
    /// Display label (e.g. `"68% CL"`, `"95% CL"`).
    pub label: String,
    /// Smooth contour polylines `(x, y)` (closed loops repeat the first point at the end).
    pub loops: Vec<Vec<(f64, f64)>>,
    /// Exact radial Brent root-found boundary points `(x, y)` around the best fit.
    pub radial_points: Vec<(f64, f64)>,
}

/// Shift of one active POI induced by varying a nuisance parameter to its $\pm 1\sigma$ endpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct PoiImpact {
    pub poi: String,
    pub best: f64,
    pub at_lo: f64,
    pub at_hi: f64,
    pub shift_lo: f64,
    pub shift_hi: f64,
    pub impact: f64,
}

/// Single-nuisance impact summary populated by [`MultiDimAlgo::Impact`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImpactEntry {
    pub nuisance: String,
    /// 68% profile-likelihood interval `[lo, best, hi]` of the nuisance.
    pub nuisance_fit: [f64; 3],
    /// Per-POI shifts induced by holding the nuisance at `lo` and `hi`.
    pub poi_impacts: Vec<PoiImpact>,
}

/// Structured axis coordinates of a regular Cartesian grid scan (`Grid` or `Contour2D`).
#[derive(Debug, Clone, PartialEq)]
pub struct GridShape {
    /// Coordinate array along each active POI dimension (`axes.len() == poi_names.len()`).
    pub axes: Vec<Vec<f64>>,
    /// Whether every point in the full Cartesian product is present in `points[1..]` (no partial slice).
    pub complete: bool,
}

/// Performance, fallback, and lower-envelope telemetry for predictor-corrector tangent
/// continuation profile scans (`Wave 5 §2`, `REV-14`).
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TangentScanStats {
    /// Total scanned grid points evaluated.
    pub points_evaluated: usize,
    /// Number of grid points seeded by exact implicit profile tangent prediction
    /// $\theta_{\text{pred}}(r_{j+1}) = \theta^*(r_j) + \Delta r \, (-H_{\theta\theta}^{-1} H_{\theta r})$.
    pub predictor_steps: usize,
    /// Total `nll_and_grad` evaluations performed inside exact-Hessian Newton corrector steps.
    pub corrector_evals: usize,
    /// Total `nll_and_grad` evaluations performed inside Wave 2 L-BFGS-B fallback fits.
    pub fallback_evals: usize,
    /// Number of scanned points where a kink, bound switch, non-finite step, or slow Newton
    /// contraction triggered an automatic fallback to Wave 2 preconditioned L-BFGS-B.
    pub kink_fallbacks: usize,
    /// Number of full exact Hessian factorizations (`krylov::exact_hessian`) performed.
    pub hessian_refreshes: usize,
    /// Number of single-column `H_{\theta r}` exact HVP tangent refreshes performed between
    /// full Hessian factorizations.
    pub tangent_hvps: usize,
    /// Mean total NLL+grad evaluations per evaluated grid point during the tangent march
    /// (`(corrector_evals + fallback_evals) / points_evaluated`).
    pub mean_evals_per_point: f64,
    /// Mean NLL+grad evaluations per Newton-converged (non-fallback) grid point.
    pub mean_corrector_evals_per_point: f64,
    /// Whether post-march lower-envelope hysteresis checks (cold edge & periodic interior probes,
    /// jump/concavity detection, and bidirectional continuation wavefront propagation) ran on this
    /// scan (`REV-14`). Always `true` on 1D tangent scans with probes enabled; on 2D tangent
    /// scans, checks run along the anchor spine, every row, and cross-row 4-neighbors.
    pub envelope_checked: bool,
    /// Number of independent cold-start probe fits executed to guard against local-branch
    /// hysteresis (`REV-14`).
    pub cold_probes: usize,
    /// Number of scanned grid slots strictly improved (`> 1e-6` NLL) by cold probes or
    /// post-march continuation wavefront propagation (`REV-14`).
    pub envelope_replacements: usize,
}

impl TangentScanStats {
    fn merge(&mut self, other: &TangentScanStats) {
        self.points_evaluated += other.points_evaluated;
        self.predictor_steps += other.predictor_steps;
        self.corrector_evals += other.corrector_evals;
        self.fallback_evals += other.fallback_evals;
        self.kink_fallbacks += other.kink_fallbacks;
        self.hessian_refreshes += other.hessian_refreshes;
        self.tangent_hvps += other.tangent_hvps;
        self.envelope_checked |= other.envelope_checked;
        self.cold_probes += other.cold_probes;
        self.envelope_replacements += other.envelope_replacements;
        self.recompute_means();
    }

    fn recompute_means(&mut self) {
        self.mean_evals_per_point = if self.points_evaluated > 0 {
            (self.corrector_evals + self.fallback_evals) as f64 / self.points_evaluated as f64
        } else {
            0.0
        };
        let newton_points = self.points_evaluated.saturating_sub(self.kink_fallbacks);
        self.mean_corrector_evals_per_point = if newton_points > 0 {
            self.corrector_evals as f64 / newton_points as f64
        } else {
            0.0
        };
    }
}

/// Complete output of [`multi_dim_fit_tangent`] / [`scan_1d_predictor_corrector`]: standard
/// [`MultiDimResult`] paired with [`TangentScanStats`].
#[derive(Debug, Clone)]
pub struct TangentScanResult {
    /// Standard `MultiDimFit` scan result.
    pub result: MultiDimResult,
    /// Predictor-corrector evaluation counts, Hessian refresh counts, and kink fallback telemetry.
    pub stats: TangentScanStats,
}

/// Complete output of [`multi_dim_fit`].
#[derive(Debug, Clone)]
pub struct MultiDimResult {
    /// Algorithm that produced this result.
    pub algo: MultiDimAlgo,
    /// Unconditional global best fit (updated if a deeper minimum was discovered during scanning).
    pub best_fit: FitResult,
    /// Pre-fit NLL (`model.nll_prefit(&model.initial)`), matching Combine's `--saveNLL` `nll0`.
    pub nll0: f64,
    /// Global minimum NLL to which all `delta_nll` entries are referenced.
    pub best_nll: f64,
    /// Active scanned/fitted POI names (length $K$).
    pub poi_names: Vec<String>,
    /// Global best-fit coordinates of the active POIs (length $K$).
    pub best_poi_values: Vec<f64>,
    /// Number of extra floating POIs (`--floatOtherPOIs 1`), so $\mathrm{ndof} = K + n_{\text{other}}$.
    pub n_other_floating_pois: usize,
    /// All evaluated points; `points[0]` is always the global best-fit row (`quantile_expected == -1.0`, `delta_nll == 0.0`).
    pub points: Vec<MultiDimPoint>,
    /// 1D profile-likelihood intervals populated by `Singles` and `Mus`.
    pub singles_intervals: Vec<SinglesInterval>,
    /// 2D confidence contours populated by `Contour2D`.
    pub contours: Vec<Contour2DLevel>,
    /// Single-nuisance impact summary populated by `Impact`.
    pub impact: Option<ImpactEntry>,
    /// Structured grid metadata when `Grid` or `Contour2D` evaluated a regular grid.
    pub grid: Option<GridShape>,
    /// Number of non-converged (`NaN`) 2D grid cells remaining after neighbor retries in `Contour2D` (`TOY-18`).
    pub contour_nan_cells: usize,
    /// Diagnostic warnings (e.g. deeper minimum discovered, auto-expanded bounds, non-converged points).
    pub warnings: Vec<String>,
}

impl MultiDimResult {
    /// Effective $\chi^2$ degrees of freedom: $K + n_{\text{otherFloatingPOI}}$.
    pub fn ndof(&self) -> usize {
        self.poi_names.len() + self.n_other_floating_pois
    }

    /// Global best-fit `(x, y)` coordinates when at least 2 active POIs are present.
    pub fn best_point_2d(&self) -> Option<(f64, f64)> {
        if self.best_poi_values.len() >= 2 {
            Some((self.best_poi_values[0], self.best_poi_values[1]))
        } else {
            None
        }
    }

    /// Serialize the complete `MultiDimResult` as structured JSON.
    pub fn to_json(&self) -> Value {
        let mut root = Map::new();
        root.insert("algo".into(), json!(self.algo.name()));
        root.insert("poi_names".into(), json!(self.poi_names));
        root.insert("best_poi_values".into(), json!(self.best_poi_values));
        root.insert("nll0".into(), json!(self.nll0));
        root.insert("best_nll".into(), json!(self.best_nll));
        root.insert("ndof".into(), json!(self.ndof()));
        if self.contour_nan_cells > 0 {
            root.insert("contour_nan_cells".into(), json!(self.contour_nan_cells));
        }
        root.insert(
            "n_other_floating_pois".into(),
            json!(self.n_other_floating_pois),
        );
        root.insert("converged".into(), json!(self.best_fit.converged));
        root.insert("warnings".into(), json!(self.warnings));

        let pts: Vec<Value> = self
            .points
            .iter()
            .map(|p| {
                let mut m = Map::new();
                m.insert("poi_values".into(), json!(p.poi_values));
                for (name, &val) in self.poi_names.iter().zip(&p.poi_values) {
                    m.insert(name.clone(), json!(val));
                }
                m.insert("delta_nll".into(), json!(p.delta_nll));
                m.insert("two_delta_nll".into(), json!(2.0 * p.delta_nll));
                m.insert("nll".into(), json!(p.nll));
                m.insert("quantile_expected".into(), json!(p.quantile_expected));
                m.insert("converged".into(), json!(p.converged));
                if !p.tracked_params.is_empty() {
                    let tp: Map<String, Value> = p
                        .tracked_params
                        .iter()
                        .map(|(k, v)| (k.clone(), json!(v)))
                        .collect();
                    m.insert("tracked_params".into(), Value::Object(tp));
                }
                if !p.tracked_errors.is_empty() {
                    let te: Map<String, Value> = p
                        .tracked_errors
                        .iter()
                        .map(|(k, v)| (k.clone(), json!(v)))
                        .collect();
                    m.insert("tracked_errors".into(), Value::Object(te));
                }
                Value::Object(m)
            })
            .collect();
        root.insert("points".into(), Value::Array(pts));

        if !self.singles_intervals.is_empty() {
            let s: Vec<Value> = self
                .singles_intervals
                .iter()
                .map(|iv| {
                    let mut m = Map::new();
                    m.insert("name".into(), json!(iv.name));
                    m.insert("best".into(), json!(iv.best));
                    m.insert("lo_68".into(), json!(iv.lo_68));
                    m.insert("hi_68".into(), json!(iv.hi_68));
                    m.insert("err_lo_68".into(), json!(iv.err_lo_68));
                    m.insert("err_hi_68".into(), json!(iv.err_hi_68));
                    m.insert("hesse_err".into(), json!(iv.hesse_err));
                    if let Some((lo95, hi95)) = iv.interval_95 {
                        m.insert("lo_95".into(), json!(lo95));
                        m.insert("hi_95".into(), json!(hi95));
                    }
                    m.insert("hit_lo_bound".into(), json!(iv.hit_lo_bound));
                    m.insert("hit_hi_bound".into(), json!(iv.hit_hi_bound));
                    Value::Object(m)
                })
                .collect();
            root.insert("singles_intervals".into(), Value::Array(s));
        }

        if !self.contours.is_empty() {
            let c: Vec<Value> = self
                .contours
                .iter()
                .map(|lv| {
                    let loops: Vec<Value> = lv
                        .loops
                        .iter()
                        .map(|poly| {
                            Value::Array(poly.iter().map(|&(x, y)| json!([x, y])).collect())
                        })
                        .collect();
                    let rad: Vec<Value> = lv
                        .radial_points
                        .iter()
                        .map(|&(x, y)| json!([x, y]))
                        .collect();
                    json!({
                        "cl": lv.cl,
                        "level": lv.level,
                        "label": lv.label,
                        "loops": loops,
                        "radial_points": rad,
                    })
                })
                .collect();
            root.insert("contours".into(), Value::Array(c));
        }

        if let Some(imp) = &self.impact {
            let pis: Vec<Value> = imp
                .poi_impacts
                .iter()
                .map(|pi| {
                    json!({
                        "poi": pi.poi,
                        "best": pi.best,
                        "at_lo": pi.at_lo,
                        "at_hi": pi.at_hi,
                        "shift_lo": pi.shift_lo,
                        "shift_hi": pi.shift_hi,
                        "impact": pi.impact,
                    })
                })
                .collect();
            root.insert(
                "impact".into(),
                json!({
                    "nuisance": imp.nuisance,
                    "nuisance_fit": imp.nuisance_fit,
                    "poi_impacts": pis,
                }),
            );
        }

        if let Some(grid) = &self.grid {
            root.insert(
                "grid".into(),
                json!({
                    "axes": grid.axes,
                    "complete": grid.complete,
                }),
            );
        }

        Value::Object(root)
    }

    /// Format a concise human-readable summary table of this `MultiDimFit` run.
    pub fn table(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "MultiDimFit ({}, ndof={}, best_nll={:.6}, nll0={:.6}):",
            self.algo.name(),
            self.ndof(),
            self.best_nll,
            self.nll0
        );
        if !self.singles_intervals.is_empty() {
            for iv in &self.singles_intervals {
                let _ = write!(
                    out,
                    "  {:24} : {:+9.4}  -{:.4}/+{:.4} (68%)",
                    iv.name, iv.best, iv.err_lo_68, iv.err_hi_68
                );
                if let Some((lo95, hi95)) = iv.interval_95 {
                    let _ = write!(
                        out,
                        "   -{:.4}/+{:.4} (95%)",
                        (iv.best - lo95).max(0.0),
                        (hi95 - iv.best).max(0.0)
                    );
                }
                if iv.hesse_err.is_finite() {
                    let _ = write!(out, "   [Hesse +/-{:.4}]", iv.hesse_err);
                }
                let _ = writeln!(out);
            }
        } else {
            for (name, &val) in self.poi_names.iter().zip(&self.best_poi_values) {
                let _ = writeln!(out, "  {:24} : {:+9.4}", name, val);
            }
        }
        if let Some(imp) = &self.impact {
            let _ = writeln!(
                out,
                "  Impact of {} ({:+.4} [{:+.4}, {:+.4}]):",
                imp.nuisance, imp.nuisance_fit[1], imp.nuisance_fit[0], imp.nuisance_fit[2]
            );
            for pi in &imp.poi_impacts {
                let _ = writeln!(
                    out,
                    "    {:22} : {:+.4} / {:+.4}  (max {:.4})",
                    pi.poi, pi.shift_lo, pi.shift_hi, pi.impact
                );
            }
        }
        if !self.contours.is_empty() {
            for c in &self.contours {
                let _ = writeln!(
                    out,
                    "  Contour {:10} (2*dNLL={:.4}): {} loop(s), {} radial pts",
                    c.label,
                    c.level,
                    c.loops.len(),
                    c.radial_points.len()
                );
            }
        }
        if self.points.len() > 1 && self.singles_intervals.is_empty() && self.impact.is_none() {
            let n_conv = self.points.iter().filter(|p| p.converged).count();
            let _ = writeln!(
                out,
                "  Points evaluated: {} ({} converged)",
                self.points.len(),
                n_conv
            );
            let show = self.points.len().min(12);
            for (idx, pt) in self.points.iter().take(show).enumerate() {
                let coords: Vec<String> = self
                    .poi_names
                    .iter()
                    .zip(&pt.poi_values)
                    .map(|(n, &v)| format!("{n}={}", g(v, 5)))
                    .collect();
                let _ = writeln!(
                    out,
                    "    [{idx:3}] {}  2*dNLL={:.4}  q={:.4}{}",
                    coords.join(", "),
                    2.0 * pt.delta_nll,
                    pt.quantile_expected,
                    if pt.converged { "" } else { "  (not converged)" }
                );
            }
            if self.points.len() > show {
                let _ = writeln!(out, "    ... ({} more points)", self.points.len() - show);
            }
        }
        for w in &self.warnings {
            let _ = writeln!(out, "  WARNING: {w}");
        }
        out
    }
}

/// Parse a CSV table of POI coordinates (`--fromfile pts.csv`, `G2.09`).
///
/// The first non-empty, non-comment (`#`) line supplies comma-separated parameter names (e.g. `r_ggH,r_VBF`).
/// Each subsequent non-empty, non-comment line supplies comma-separated finite floating-point values for those
/// parameters.
pub fn parse_points_csv(text: &str) -> Result<Vec<Vec<(String, f64)>>, String> {
    let mut header: Option<Vec<String>> = None;
    let mut rows: Vec<Vec<(String, f64)>> = Vec::new();
    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        match &header {
            None => {
                if cols.is_empty() || cols.iter().any(|c| c.is_empty()) {
                    return Err(format!(
                        "parse_points_csv: line {}: invalid header '{line}'",
                        line_no + 1
                    ));
                }
                let names: Vec<String> = cols.into_iter().map(String::from).collect();
                for (i, n) in names.iter().enumerate() {
                    if names[..i].contains(n) {
                        return Err(format!(
                            "parse_points_csv: line {}: duplicate column '{n}'",
                            line_no + 1
                        ));
                    }
                }
                header = Some(names);
            }
            Some(names) => {
                if cols.len() != names.len() {
                    return Err(format!(
                        "parse_points_csv: line {}: expected {} columns ({:?}), got {}",
                        line_no + 1,
                        names.len(),
                        names,
                        cols.len()
                    ));
                }
                let mut row = Vec::with_capacity(names.len());
                for (name, field) in names.iter().zip(cols) {
                    let v: f64 = field.parse().map_err(|_| {
                        format!(
                            "parse_points_csv: line {}: column '{name}' is not a number: '{field}'",
                            line_no + 1
                        )
                    })?;
                    if !v.is_finite() {
                        return Err(format!(
                            "parse_points_csv: line {}: column '{name}' is not finite: '{field}'",
                            line_no + 1
                        ));
                    }
                    row.push((name.clone(), v));
                }
                rows.push(row);
            }
        }
    }
    if header.is_none() {
        return Err("parse_points_csv: empty CSV (no header line found)".into());
    }
    Ok(rows)
}

/// Count non-finite (`NaN` / `±inf`) cells in a 2D `two_delta_nll` grid before marching-squares
/// contour extraction (`TOY-18`).
pub fn count_nan_grid_cells(two_delta_nll: &[f64]) -> usize {
    two_delta_nll.iter().filter(|z| !z.is_finite()).count()
}

/// Extract marching-squares iso-contours where `two_delta_nll` (row-major `j * xs.len() + i`) equals `level`.
///
/// Works with zero plotting-feature dependencies so [`MultiDimAlgo::Contour2D`] runs identically with
/// `--no-default-features`. Cells with any non-finite corner are skipped; saddle cells are disambiguated
/// by the 4-corner mean. Closed contours repeat their starting vertex at the end.
pub fn extract_contours_from_grid(
    xs: &[f64],
    ys: &[f64],
    two_delta_nll: &[f64],
    level: f64,
) -> Vec<Vec<(f64, f64)>> {
    let nx = xs.len();
    let ny = ys.len();
    if nx < 2 || ny < 2 || two_delta_nll.len() != nx * ny || !level.is_finite() {
        return Vec::new();
    }
    let at = |i: usize, j: usize| two_delta_nll[j * nx + i];
    // (horizontal?, lower-left i, lower-left j)
    type Edge = (bool, usize, usize);
    let point = |e: Edge| -> (f64, f64) {
        let (horizontal, i, j) = e;
        let (i2, j2) = if horizontal { (i + 1, j) } else { (i, j + 1) };
        let (a, b) = (at(i, j), at(i2, j2));
        let denom = b - a;
        let t = if denom.abs() <= 1e-30 {
            0.5
        } else {
            ((level - a) / denom).clamp(0.0, 1.0)
        };
        (xs[i] + t * (xs[i2] - xs[i]), ys[j] + t * (ys[j2] - ys[j]))
    };

    let mut segments: Vec<(Edge, Edge)> = Vec::new();
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let v = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            if v.iter().any(|z| !z.is_finite()) {
                continue;
            }
            let above = [
                v[0] >= level,
                v[1] >= level,
                v[2] >= level,
                v[3] >= level,
            ];
            let edges: [Edge; 4] = [
                (true, i, j),
                (false, i + 1, j),
                (true, i, j + 1),
                (false, i, j),
            ];
            let mut crossed = [0usize; 4];
            let mut n_crossed = 0usize;
            for k in 0..4 {
                if above[k] != above[(k + 1) % 4] {
                    crossed[n_crossed] = k;
                    n_crossed += 1;
                }
            }
            match n_crossed {
                2 => segments.push((edges[crossed[0]], edges[crossed[1]])),
                4 => {
                    let centre_above = 0.25 * (v[0] + v[1] + v[2] + v[3]) >= level;
                    if centre_above == above[0] {
                        segments.push((edges[0], edges[1]));
                        segments.push((edges[2], edges[3]));
                    } else {
                        segments.push((edges[3], edges[0]));
                        segments.push((edges[1], edges[2]));
                    }
                }
                _ => {}
            }
        }
    }

    let mut by_edge: HashMap<Edge, Vec<usize>> = HashMap::new();
    for (k, &(a, b)) in segments.iter().enumerate() {
        by_edge.entry(a).or_default().push(k);
        by_edge.entry(b).or_default().push(k);
    }
    let mut used = vec![false; segments.len()];
    let mut lines = Vec::new();
    for start in 0..segments.len() {
        if used[start] {
            continue;
        }
        used[start] = true;
        let mut chain = vec![segments[start].0, segments[start].1];
        for forward in [true, false] {
            loop {
                let end = if forward {
                    chain[chain.len() - 1]
                } else {
                    chain[0]
                };
                let next = by_edge
                    .get(&end)
                    .and_then(|v| v.iter().copied().find(|&k| !used[k]));
                let Some(k) = next else { break };
                used[k] = true;
                let (a, b) = segments[k];
                let other = if a == end { b } else { a };
                if forward {
                    chain.push(other);
                } else {
                    chain.insert(0, other);
                }
            }
        }
        lines.push(chain.into_iter().map(point).collect());
    }
    lines
}

/// Run [`multi_dim_fit`] with bidirectional warm-started continuation explicitly enabled
/// (`opts.continuation = true`, `REV-STAT-14`).
pub fn multi_dim_fit_continuation(
    model: &Model,
    opts: &MultiDimOptions,
    log: &dyn Fn(&str),
) -> Result<MultiDimResult, String> {
    let mut cont_opts = opts.clone();
    cont_opts.continuation = true;
    multi_dim_fit(model, &cont_opts, log)
}

/// Run [`multi_dim_fit`] with exact second-order predictor-corrector tangent continuation enabled
/// (`opts.tangent_continuation = true`, `Wave 5 §2`), returning both the [`MultiDimResult`] and
/// [`TangentScanStats`] evaluation/fallback telemetry.
pub fn multi_dim_fit_tangent(
    model: &Model,
    opts: &MultiDimOptions,
    log: &dyn Fn(&str),
) -> Result<TangentScanResult, String> {
    let mut tan_opts = opts.clone();
    tan_opts.tangent_continuation = true;
    let (result, stats) =
        multi_dim_fit_inner(model, &tan_opts, log).map_err(String::from)?;
    Ok(TangentScanResult {
        result,
        stats: stats.unwrap_or_default(),
    })
}

/// Convenience 1D predictor-corrector tangent continuation scan over `poi_name` across
/// `[r_min, r_max]` with `points` grid points (`Wave 5 §2`).
pub fn scan_1d_predictor_corrector(
    model: &Model,
    poi_name: &str,
    r_min: f64,
    r_max: f64,
    points: usize,
    align_edges: bool,
    log: &dyn Fn(&str),
) -> Result<TangentScanResult, String> {
    if !(r_min.is_finite() && r_max.is_finite() && r_max > r_min) {
        return Err(format!(
            "scan_1d_predictor_corrector: require finite r_min < r_max, got [{r_min}, {r_max}]"
        ));
    }
    if points == 0 {
        return Err("scan_1d_predictor_corrector: points must be >= 1".into());
    }
    let poi_idx = model
        .names
        .iter()
        .position(|n| n == poi_name)
        .ok_or_else(|| format!("scan_1d_predictor_corrector: unknown parameter '{poi_name}'"))?;
    let mut work = model.clone();
    work.bounds[poi_idx] = (r_min, r_max);
    let opts = MultiDimOptions {
        algo: MultiDimAlgo::Grid,
        parameters: vec![poi_name.to_string()],
        points,
        align_edges,
        tangent_continuation: true,
        ..Default::default()
    };
    multi_dim_fit_tangent(&work, &opts, log)
}

/// Run the full multi-POI `MultiDimFit` engine on `model`, returning a typed [`EngineError`].
pub fn multi_dim_fit_typed(
    model: &Model,
    opts: &MultiDimOptions,
    log: &dyn Fn(&str),
) -> EngineResult<MultiDimResult> {
    Ok(multi_dim_fit_inner(model, opts, log)?.0)
}

/// Run the full multi-POI `MultiDimFit` engine on `model`.
pub fn multi_dim_fit(
    model: &Model,
    opts: &MultiDimOptions,
    log: &dyn Fn(&str),
) -> Result<MultiDimResult, String> {
    multi_dim_fit_typed(model, opts, log).map_err(String::from)
}

fn multi_dim_fit_inner(
    model: &Model,
    opts: &MultiDimOptions,
    log: &dyn Fn(&str),
) -> EngineResult<(MultiDimResult, Option<TangentScanStats>)> {
    // Validate basic numeric options
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(EngineError::invalid_argument(
            "multi_dim_fit",
            format!("tolerance must be finite and > 0, got {}", opts.tolerance),
        ));
    }
    if let Some(dnll) = opts.delta_nll {
        if !(dnll > 0.0 && dnll.is_finite()) {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!("delta_nll must be finite and > 0, got {dnll}"),
            ));
        }
    }
    if matches!(opts.algo, MultiDimAlgo::Cross) && !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(EngineError::invalid_argument(
            "multi_dim_fit",
            format!("cl must lie in (0, 1), got {}", opts.cl),
        ));
    }

    // Validate tracked parameter & error names upfront
    for name in opts
        .track_parameters
        .iter()
        .chain(opts.track_errors.iter())
    {
        if !model.names.iter().any(|n| n == name) && model.bb_index(name).is_none() {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!("unknown tracked parameter '{name}'"),
            ));
        }
    }

    // Resolve active POIs
    let poi_indices = resolve_active_pois(model, &opts.parameters)?;
    let poi_names: Vec<String> = poi_indices
        .iter()
        .map(|&k| model.names[k].clone())
        .collect();

    // Handle inactive model POIs according to --floatOtherPOIs
    let mut base_fixed: Vec<(String, f64)> = Vec::new();
    let mut n_other_floating_pois = 0usize;
    for &k in &model.pois {
        if !poi_indices.contains(&k) {
            if opts.float_other_pois {
                if !model.constant.contains(&k) {
                    n_other_floating_pois += 1;
                }
            } else {
                base_fixed.push((model.names[k].clone(), model.initial[k]));
            }
        }
    }

    let mut work_model = model.clone();
    let mut warnings: Vec<String> = Vec::new();
    let nll0 = work_model.nll_prefit(&work_model.initial);

    // Initial global fit (with optional --autoBoundsPOIs / --autoMaxPOIs expansion)
    let mut best_fit = initial_global_fit(
        &mut work_model,
        &poi_indices,
        &base_fixed,
        opts,
        &mut warnings,
        log,
    )?;

    // Build fast_scan model holding ALL nuisances (and BB bins) frozen at global best-fit values
    let fast_model = if opts.fast_scan {
        Some(build_fast_scan_model(&work_model, &best_fit))
    } else {
        None
    };

    let mut metric = if fast_model.is_none() && opts.track_errors.is_empty() {
        Metric::from_model(&work_model, &best_fit.point, &base_fixed)
    } else {
        None
    };

    let mut best_nll = best_fit.nll;
    let mut final_best_pois: Vec<f64> = poi_indices.iter().map(|&k| best_fit.point[k]).collect();
    let mut points = Vec::new();
    let mut singles_intervals = Vec::new();
    let mut contours = Vec::new();
    let mut impact = None;
    let mut grid_shape = None;
    let mut tangent_stats: Option<TangentScanStats> = None;
    let mut contour_nan_cells = 0usize;

    // TOY-13: allow up to 5 passes for the global minimum to stabilize, and never silently return
    // stale singles/cross/contour/impact results if a deeper minimum is still found on the last pass.
    const MAX_PASSES: usize = 5;
    for pass in 0..MAX_PASSES {
        let ctx = EvalContext {
            model: &work_model,
            fast_model: fast_model.as_ref(),
            poi_indices: &poi_indices,
            poi_names: &poi_names,
            base_fixed: &base_fixed,
            opts,
            n_other_floating_pois,
            metric: metric.as_ref(),
        };
        let best_point0 = make_point(
            &work_model,
            &best_fit,
            final_best_pois.clone(),
            0.0,
            -1.0,
            opts,
        );
        points = vec![best_point0];
        singles_intervals.clear();
        contours.clear();
        impact = None;
        grid_shape = None;
        contour_nan_cells = 0;
        let mut pass_warnings: Vec<String> = Vec::new();
        let mut candidate_deepest: Option<(f64, Vec<f64>)> = None;

        match &opts.algo {
            MultiDimAlgo::None => {}
            MultiDimAlgo::Singles | MultiDimAlgo::Mus => {
                let (ivs, extra_pts, deepest) = run_singles(&ctx, &best_fit, log)?;
                singles_intervals = ivs;
                points.extend(extra_pts);
                candidate_deepest = deepest;
            }
            MultiDimAlgo::Grid => {
                let (shape, extra_pts, deepest, t_stats) = run_grid(&ctx, &best_fit, log)?;
                grid_shape = Some(shape);
                points.extend(extra_pts);
                candidate_deepest = deepest;
                tangent_stats = t_stats;
            }
            MultiDimAlgo::Cross => {
                let (extra_pts, deepest) = run_cross(&ctx, &best_fit, log)?;
                points.extend(extra_pts);
                candidate_deepest = deepest;
            }
            MultiDimAlgo::Contour2D => {
                let (shape, lvls, extra_pts, deepest, nan_cells, c_warns) =
                    run_contour2d(&ctx, &best_fit, log)?;
                grid_shape = Some(shape);
                contours = lvls;
                points.extend(extra_pts);
                candidate_deepest = deepest;
                contour_nan_cells = nan_cells;
                pass_warnings.extend(c_warns);
            }
            MultiDimAlgo::Random => {
                let (extra_pts, deepest) = run_random(&ctx, &best_fit, log)?;
                points.extend(extra_pts);
                candidate_deepest = deepest;
            }
            MultiDimAlgo::Fixed => {
                let (pt, deepest) = run_fixed(&ctx, &best_fit, &opts.fixed_point)?;
                points.push(pt);
                candidate_deepest = deepest;
            }
            MultiDimAlgo::FromFile(rows) => {
                let (extra_pts, deepest) = run_from_file(&ctx, &best_fit, rows)?;
                points.extend(extra_pts);
                candidate_deepest = deepest;
            }
            MultiDimAlgo::Impact(nuis_name) => {
                let (imp_entry, extra_pts, deepest) =
                    run_impact(&ctx, &best_fit, nuis_name, pass == 0, log)?;
                impact = Some(imp_entry);
                points.extend(extra_pts);
                candidate_deepest = deepest;
            }
        }

        // Check whether any scanned point discovered a strictly deeper minimum than the current global fit
        if !opts.preserve_initial_reference {
            if let Some((deep_nll, deep_full_point)) = candidate_deepest {
                if deep_nll.is_finite() && deep_nll < best_nll - DEEPER_MIN_TOL {
                let init_nll = best_nll;
                let deep_pois: Vec<f64> = poi_indices.iter().map(|&k| deep_full_point[k]).collect();
                let mut updated_fit: Option<FitResult> = None;
                if !opts.skip_initial_fit && !opts.fast_scan {
                    if let Ok(polished) = fit_with(
                        &work_model,
                        &base_fixed,
                        Some(&deep_full_point),
                        opts.tolerance,
                        opts.max_newton,
                        &crate::quiet,
                    ) {
                        if polished.nll.is_finite() && polished.nll <= deep_nll {
                            updated_fit = Some(polished);
                        }
                    }
                }
                if let Some(polished) = updated_fit {
                    best_nll = polished.nll;
                    final_best_pois = poi_indices.iter().map(|&k| polished.point[k]).collect();
                    best_fit = polished;
                } else {
                    best_nll = deep_nll;
                    final_best_pois = deep_pois;
                    best_fit.nll = deep_nll;
                    best_fit.point = deep_full_point;
                }
                if fast_model.is_none() && opts.track_errors.is_empty() {
                    metric = Metric::from_model(&work_model, &best_fit.point, &base_fixed);
                }
                let msg = format!(
                    "deeper minimum found during {} scan (NLL {:.6} vs initial {:.6}, improvement {:.6}); updated global minimum and re-zeroed delta_nll",
                    opts.algo.name(),
                    best_nll,
                    init_nll,
                    init_nll - best_nll
                );
                log(&format!("WARNING: {msg}"));
                warnings.push(msg);

                // Recompute derived intervals/contours/crossings/impacts from the updated minimum
                // so singles_intervals / contours / impact are never stale (`REV-STAT-04`, `TOY-13`).
                let needs_rerun = matches!(
                    opts.algo,
                    MultiDimAlgo::Singles
                        | MultiDimAlgo::Mus
                        | MultiDimAlgo::Contour2D
                        | MultiDimAlgo::Cross
                        | MultiDimAlgo::Impact(_)
                );
                if needs_rerun {
                    if pass + 1 < MAX_PASSES {
                        continue;
                    }
                    return Err(EngineError::non_convergence(
                        "multi_dim_fit",
                        format!(
                            "multi_dim_fit ({}): global minimum failed to stabilize after {MAX_PASSES} passes (latest NLL {:.6}, improvement {:.6}); refusing to return stale derived results",
                            opts.algo.name(),
                            best_nll,
                            init_nll - best_nll
                        ),
                    ));
                }

                // Refresh row 0 and re-reference all subsequent delta_nll / quantile_expected values
                // without silently clamping negative delta_nll to zero (`EXT-15`).
                points[0] = make_point(
                    &work_model,
                    &best_fit,
                    final_best_pois.clone(),
                    0.0,
                    -1.0,
                    opts,
                );
                let ndof = poi_names.len() + n_other_floating_pois;
                let is_chi2_p_algo = matches!(
                    opts.algo,
                    MultiDimAlgo::Grid
                        | MultiDimAlgo::Random
                        | MultiDimAlgo::Fixed
                        | MultiDimAlgo::FromFile(_)
                        | MultiDimAlgo::Contour2D
                );
                for pt in points.iter_mut().skip(1) {
                    if pt.nll.is_finite() {
                        pt.delta_nll = pt.nll - best_nll;
                        if is_chi2_p_algo && pt.converged {
                            pt.quantile_expected = chi2_pvalue(2.0 * pt.delta_nll, ndof);
                        }
                    }
                }
                warnings.extend(pass_warnings);
                break;
                }
            }
        }
        warnings.extend(pass_warnings);
        break;
    }

    // Warn if any scanned point still lies strictly below the reported global minimum (`EXT-15`).
    let mut neg_count = 0usize;
    let mut min_dnll = 0.0_f64;
    for pt in points.iter().skip(1) {
        if pt.delta_nll.is_finite() && pt.delta_nll < -DEEPER_MIN_TOL {
            neg_count += 1;
            min_dnll = min_dnll.min(pt.delta_nll);
        }
    }
    if neg_count > 0 {
        let msg = format!(
            "{neg_count} scan point(s) dropped below the reported global minimum (min delta_nll = {:.6}); best fit may not be global",
            min_dnll
        );
        log(&format!("WARNING: {msg}"));
        warnings.push(msg);
    }

    Ok((
        MultiDimResult {
            algo: opts.algo.clone(),
            best_fit,
            nll0,
            best_nll,
            poi_names,
            best_poi_values: final_best_pois,
            n_other_floating_pois,
            points,
            singles_intervals,
            contours,
            impact,
            grid: grid_shape,
            contour_nan_cells,
            warnings,
        },
        tangent_stats,
    ))
}

/// Shared evaluation context passed to algorithm workers.
struct EvalContext<'a> {
    model: &'a Model,
    fast_model: Option<&'a Model>,
    poi_indices: &'a [usize],
    poi_names: &'a [String],
    base_fixed: &'a [(String, f64)],
    opts: &'a MultiDimOptions,
    n_other_floating_pois: usize,
    metric: Option<&'a Metric>,
}

impl<'a> EvalContext<'a> {
    fn ndof(&self) -> usize {
        self.poi_indices.len() + self.n_other_floating_pois
    }

    /// Evaluate the model with `extra_fixed` parameters fixed (either via `fast_scan`,
    /// covariance-free Hessian-preconditioned [`fit_minimize`], or full [`fit_with`] when
    /// per-point Hesse errors are requested via `track_errors`).
    /// Returns `(nll, converged, full_point, optional_fit_result)`.
    fn eval_fixed(
        &self,
        extra_fixed: &[(String, f64)],
        start: &[f64],
        best_point: &[f64],
    ) -> EngineResult<(f64, bool, Vec<f64>, Option<FitResult>)> {
        if let Some(fm) = self.fast_model {
            let mut p = best_point.to_vec();
            for (name, val) in self.base_fixed.iter().chain(extra_fixed.iter()) {
                let k = fm
                    .names
                    .iter()
                    .position(|n| n == name)
                    .ok_or_else(|| {
                        EngineError::invalid_argument(
                            "fast_scan",
                            format!("unknown parameter '{name}'"),
                        )
                    })?;
                p[k] = *val;
            }
            let nll = fm.nll(&p);
            return Ok((nll, nll.is_finite(), p, None));
        }

        let mut fixed: Vec<(String, f64)> =
            Vec::with_capacity(self.base_fixed.len() + extra_fixed.len());
        for (name, val) in self.base_fixed {
            if !extra_fixed.iter().any(|(en, _)| en == name) {
                fixed.push((name.clone(), *val));
            }
        }
        fixed.extend(extra_fixed.iter().cloned());

        if self.opts.track_errors.is_empty() {
            let mut res = fit_minimize(self.model, &fixed, Some(start), self.metric)?;
            if (!res.converged || !res.nll.is_finite()) && start != best_point {
                let alt = fit_minimize(self.model, &fixed, Some(best_point), self.metric)?;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
            if !res.converged || !res.nll.is_finite() {
                let alt =
                    fit_minimize(self.model, &fixed, Some(&self.model.initial), self.metric)?;
                if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                    res = alt;
                }
            }
            let nll = res.nll;
            let conv = res.converged && nll.is_finite();
            return Ok((nll, conv, res.point, None));
        }

        let mut res = fit_with(
            self.model,
            &fixed,
            Some(start),
            self.opts.tolerance,
            self.opts.max_newton,
            &crate::quiet,
        )?;
        // Fallback from global best fit (and model.initial) if warm start failed or diverged
        if (!res.converged || !res.nll.is_finite()) && start != best_point {
            let alt = fit_with(
                self.model,
                &fixed,
                Some(best_point),
                self.opts.tolerance,
                self.opts.max_newton,
                &crate::quiet,
            )?;
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                res = alt;
            }
        }
        if !res.converged || !res.nll.is_finite() {
            let alt = fit_with(
                self.model,
                &fixed,
                Some(&self.model.initial),
                self.opts.tolerance,
                self.opts.max_newton,
                &crate::quiet,
            )?;
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                res = alt;
            }
        }
        let nll = res.nll;
        let conv = res.converged && nll.is_finite();
        let point = res.point.clone();
        Ok((nll, conv, point, Some(res)))
    }
}

/// Resolve active POI indices from `parameters` (or `model.pois` when empty).
fn resolve_active_pois(model: &Model, parameters: &[String]) -> EngineResult<Vec<usize>> {
    if parameters.is_empty() {
        if model.pois.is_empty() {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                "model has no active POIs",
            ));
        }
        return Ok(model.pois.clone());
    }
    let mut out = Vec::with_capacity(parameters.len());
    for name in parameters {
        let idx = model
            .names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| {
                EngineError::invalid_argument(
                    "multi_dim_fit",
                    format!("unknown parameter '{name}'"),
                )
            })?;
        if !out.contains(&idx) {
            out.push(idx);
        }
    }
    Ok(out)
}

/// Check whether `name` is matched by an auto-bound list (`"*"` matches all active POIs).
fn matches_auto_list(list: &[String], name: &str) -> bool {
    list.iter().any(|pat| pat == "*" || pat == name)
}

/// Run the initial global fit, optionally expanding bounds for `--autoBoundsPOIs` / `--autoMaxPOIs`.
fn initial_global_fit(
    model: &mut Model,
    poi_indices: &[usize],
    base_fixed: &[(String, f64)],
    opts: &MultiDimOptions,
    warnings: &mut Vec<String>,
    log: &dyn Fn(&str),
) -> EngineResult<FitResult> {
    if opts.skip_initial_fit {
        let mut p = model.initial.clone();
        for (name, val) in base_fixed {
            if let Some(k) = model.names.iter().position(|n| n == name) {
                p[k] = *val;
            }
        }
        let nll = model.nll(&p);
        return Ok(FitResult {
            names: Vec::new(),
            values: Vec::new(),
            errors: Vec::new(),
            covariance: DMatrix::zeros(0, 0),
            nll,
            edm: 0.0,
            converged: nll.is_finite(),
            message: "skipped initial fit".into(),
            seconds: 0.0,
            eigenvalues: Vec::new(),
            eigenvectors: DMatrix::zeros(0, 0),
            warnings: model.warnings(&p),
            point: p,
            at_bound: Vec::new(),
        });
    }

    let mut best = fit_with(
        model,
        base_fixed,
        None,
        opts.tolerance,
        opts.max_newton,
        &crate::quiet,
    )?;

    // Also try starting all active POIs at 0.0 (when 0 lies inside their bounds) to guard against secondary minima
    let zero_valid = poi_indices
        .iter()
        .all(|&k| model.bounds[k].0 <= 0.0 && 0.0 <= model.bounds[k].1);
    let differs_from_zero = poi_indices
        .iter()
        .any(|&k| model.initial[k].abs() > 1e-12);
    if zero_valid && differs_from_zero {
        let mut start_zero = model.initial.clone();
        for &k in poi_indices {
            start_zero = model.with_value(&start_zero, &model.names[k], 0.0)?;
        }
        if let Ok(alt) = fit_with(
            model,
            base_fixed,
            Some(&start_zero),
            opts.tolerance,
            opts.max_newton,
            &crate::quiet,
        ) {
            if alt.nll.is_finite() && (!best.nll.is_finite() || alt.nll < best.nll - 1e-7) {
                best = alt;
            }
        }
    }

    // Auto-expand bounds when --autoBoundsPOIs / --autoMaxPOIs is configured
    if !opts.auto_bounds_pois.is_empty() || !opts.auto_max_pois.is_empty() {
        for _iter in 0..8 {
            let mut expanded = false;
            let saved_bounds = model.bounds.clone();
            let mut changes: Vec<String> = Vec::new();
            for &k in poi_indices {
                let name = &model.names[k];
                let can_both = matches_auto_list(&opts.auto_bounds_pois, name);
                let can_max = can_both || matches_auto_list(&opts.auto_max_pois, name);
                if !can_max {
                    continue;
                }
                let (mut lo, mut hi) = model.bounds[k];
                let val = best.point[k];
                let span = if lo.is_finite() && hi.is_finite() && hi > lo {
                    hi - lo
                } else {
                    val.abs().max(1.0)
                };
                if hi.is_finite() && (hi - val) < 0.1 * span {
                    let new_hi = hi + 0.5 * span.max(1.0);
                    changes.push(format!("{name} max {hi} -> {new_hi}"));
                    hi = new_hi;
                    expanded = true;
                }
                if can_both && lo.is_finite() && (val - lo) < 0.1 * span {
                    let new_lo = lo - 0.5 * span.max(1.0);
                    changes.push(format!("{name} min {lo} -> {new_lo}"));
                    lo = new_lo;
                    expanded = true;
                }
                model.bounds[k] = (lo, hi);
            }
            if !expanded {
                break;
            }
            let next = fit_with(
                model,
                base_fixed,
                Some(&best.point),
                opts.tolerance,
                opts.max_newton,
                &crate::quiet,
            )?;
            if next.nll.is_finite() && next.nll <= best.nll + 1e-6 {
                let msg = format!("auto-expanded POI bounds: {}", changes.join(", "));
                log(&msg);
                warnings.push(msg);
                best = next;
            } else {
                // Revert if expansion pushed into a non-finite likelihood domain
                model.bounds = saved_bounds;
                break;
            }
        }
    }

    Ok(best)
}

/// Build a model clone with all active analytic BB bins frozen at their global best-fit values (for `--fastScan`).
fn build_fast_scan_model(model: &Model, best: &FitResult) -> Model {
    let mut fm = model.clone();
    if fm.bb.iter().any(|&b| b) {
        let (_, bb_best) = fm.expected(&best.point);
        for ((&active, frozen), &val) in fm.bb.iter().zip(fm.bb_frozen.iter_mut()).zip(&bb_best) {
            if active && frozen.is_none() {
                *frozen = Some(val);
            }
        }
    }
    fm
}

type DeepestCandidate = Option<(f64, Vec<f64>)>;
type PointOutcome = (MultiDimPoint, DeepestCandidate);
type PointsOutcome = (Vec<MultiDimPoint>, DeepestCandidate);
type SinglesItemOutcome = (SinglesInterval, Vec<MultiDimPoint>, DeepestCandidate);
type SinglesOutcome = (Vec<SinglesInterval>, Vec<MultiDimPoint>, DeepestCandidate);
type GridOutcome = (
    GridShape,
    Vec<MultiDimPoint>,
    DeepestCandidate,
    Option<TangentScanStats>,
);
type Contour2DOutcome = (
    GridShape,
    Vec<Contour2DLevel>,
    Vec<MultiDimPoint>,
    DeepestCandidate,
    usize,
    Vec<String>,
);
type ImpactOutcome = (ImpactEntry, Vec<MultiDimPoint>, DeepestCandidate);

struct TrackedValues {
    params: Vec<(String, f64)>,
    errors: Vec<(String, f64)>,
}

/// Extract tracked parameter values and errors from a fit result or parameter vector.
fn extract_tracked(
    model: &Model,
    full_point: &[f64],
    fit_res: Option<&FitResult>,
    opts: &MultiDimOptions,
) -> TrackedValues {
    let mut tp = Vec::with_capacity(opts.track_parameters.len());
    let mut te = Vec::with_capacity(opts.track_errors.len());
    let bb_vals = if opts
        .track_parameters
        .iter()
        .any(|n| model.bb_index(n).is_some())
    {
        Some(model.expected(full_point).1)
    } else {
        None
    };
    for name in &opts.track_parameters {
        if let Some(k) = model.names.iter().position(|n| n == name) {
            tp.push((name.clone(), full_point[k]));
        } else if let Some(b) = model.bb_index(name) {
            let v = bb_vals.as_ref().map_or(0.0, |xs| xs[b]);
            tp.push((name.clone(), v));
        }
    }
    for name in &opts.track_errors {
        let err = fit_res
            .and_then(|r| {
                r.names
                    .iter()
                    .position(|n| n == name)
                    .map(|pos| r.errors[pos])
            })
            .unwrap_or(0.0);
        te.push((name.clone(), err));
    }
    TrackedValues {
        params: tp,
        errors: te,
    }
}

/// Construct a [`MultiDimPoint`] from a [`FitResult`].
fn make_point(
    model: &Model,
    fit_res: &FitResult,
    poi_values: Vec<f64>,
    delta_nll: f64,
    quantile_expected: f64,
    opts: &MultiDimOptions,
) -> MultiDimPoint {
    let tracked = extract_tracked(model, &fit_res.point, Some(fit_res), opts);
    MultiDimPoint {
        poi_values,
        delta_nll,
        nll: fit_res.nll,
        quantile_expected,
        converged: fit_res.converged,
        tracked_params: tracked.params,
        tracked_errors: tracked.errors,
    }
}

/// Bundled raw evaluation outcome passed to [`make_point_from_eval`].
struct PointEval<'a> {
    poi_values: Vec<f64>,
    nll: f64,
    best_nll: f64,
    converged: bool,
    quantile_expected: f64,
    full_point: &'a [f64],
    fit_res: Option<&'a FitResult>,
}

/// Construct a [`MultiDimPoint`] from a [`PointEval`].
fn make_point_from_eval(ctx: &EvalContext<'_>, ev: PointEval<'_>) -> MultiDimPoint {
    let tracked = extract_tracked(ctx.model, ev.full_point, ev.fit_res, ctx.opts);
    let delta_nll = if ev.nll.is_finite() {
        ev.nll - ev.best_nll
    } else {
        f64::NAN
    };
    MultiDimPoint {
        poi_values: ev.poi_values,
        delta_nll,
        nll: ev.nll,
        quantile_expected: ev.quantile_expected,
        converged: ev.converged,
        tracked_params: tracked.params,
        tracked_errors: tracked.errors,
    }
}

/// Record the deepest `(nll, full_point)` seen so far.
fn update_deepest(best_seen: &mut DeepestCandidate, nll: f64, converged: bool, pt: &[f64]) {
    if !converged || !nll.is_finite() {
        return;
    }
    let replace = match best_seen {
        None => true,
        Some((cur, _)) => nll < *cur,
    };
    if replace {
        *best_seen = Some((nll, pt.to_vec()));
    }
}

/// Initial outward step size for 1D crossing searches on parameter `k`.
fn initial_step_for(model: &Model, best: &FitResult, k: usize) -> f64 {
    let name = &model.names[k];
    if let Some(pos) = best.names.iter().position(|n| n == name) {
        let e = best.errors[pos];
        if e.is_finite() && e > 1e-9 {
            return e;
        }
    }
    let (lo, hi) = model.bounds[k];
    if lo.is_finite() && hi.is_finite() && hi > lo {
        0.1 * (hi - lo)
    } else {
        best.point[k].abs().max(1.0) * 0.25
    }
}

/// 1D profile-likelihood crossing search along parameter `param_idx` in `direction` (`-1.0` or `+1.0`)
/// targeting `NLL(val) - best.nll == target_delta_nll`.
///
/// Returns `(crossing_val, hit_bound, nll_at_crossing, converged, full_point, opt_fit_res, deepest_seen)`.
struct Crossing1D {
    value: f64,
    hit_bound: bool,
    nll: f64,
    converged: bool,
    point: Vec<f64>,
    fit_res: Option<FitResult>,
    deepest: Option<(f64, Vec<f64>)>,
}

fn find_crossing_1d(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    param_idx: usize,
    direction: f64,
    target_delta_nll: f64,
    extra_fixed: &[(String, f64)],
) -> EngineResult<Crossing1D> {
    let param_name = ctx.model.names[param_idx].clone();
    let x0 = best.point[param_idx];
    let min_nll = best.nll;
    let (lo_b, hi_b) = ctx.model.bounds[param_idx];

    // If already sitting on the boundary in this direction, return immediately
    if (direction < 0.0 && lo_b.is_finite() && x0 <= lo_b + 1e-12)
        || (direction > 0.0 && hi_b.is_finite() && x0 >= hi_b - 1e-12)
    {
        let bound_val = if direction < 0.0 { lo_b } else { hi_b };
        let mut fx = extra_fixed.to_vec();
        fx.push((param_name, bound_val));
        let (nll, conv, pt, fr) = ctx.eval_fixed(&fx, &best.point, &best.point)?;
        return Ok(Crossing1D {
            value: bound_val,
            hit_bound: true,
            nll,
            converged: conv,
            point: pt,
            fit_res: fr,
            deepest: None,
        });
    }

    let step = initial_step_for(ctx.model, best, param_idx)
        * (2.0 * target_delta_nll).sqrt().max(0.5);
    let mut cache: Vec<(f64, Vec<f64>)> = vec![(x0, best.point.clone())];
    let mut deepest: Option<(f64, Vec<f64>)> = None;

    let mut eval_at = |val: f64| -> EngineResult<(f64, bool, Vec<f64>, Option<FitResult>)> {
        let near = cache
            .iter()
            .enumerate()
            .min_by(|(_, (a, _)), (_, (b, _))| (a - val).abs().total_cmp(&(b - val).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let mut fx = extra_fixed.to_vec();
        fx.push((param_name.clone(), val));
        let (nll, conv, pt, fr) = ctx.eval_fixed(&fx, &cache[near].1, &best.point)?;
        update_deepest(&mut deepest, nll, conv, &pt);
        if nll.is_finite() {
            match cache.iter_mut().find(|(x, _)| (*x - val).abs() <= 1e-14) {
                Some(entry) => entry.1 = pt.clone(),
                None => cache.push((val, pt.clone())),
            }
        }
        Ok((nll, conv, pt, fr))
    };

    let mut a = x0;
    let mut b = x0 + direction * step;
    let mut bracket: Option<(f64, f64)> = None;
    let mut hit_bound = false;

    for _ in 0..48 {
        b = b.clamp(lo_b, hi_b);
        let (nll_b, _, _, _) = eval_at(b)?;
        if !nll_b.is_finite() || (nll_b - min_nll) >= target_delta_nll {
            if !nll_b.is_finite() {
                // Shrink toward `a` until finite before Brent
                let (mut fin_end, mut inf_end) = (a, b);
                let mut found_above = None;
                for _ in 0..48 {
                    let mid = 0.5 * (fin_end + inf_end);
                    let (nm, _, _, _) = eval_at(mid)?;
                    if nm.is_finite() {
                        if nm - min_nll >= target_delta_nll {
                            found_above = Some(mid);
                            break;
                        }
                        fin_end = mid;
                    } else {
                        inf_end = mid;
                    }
                }
                if let Some(hi_fin) = found_above {
                    bracket = Some((fin_end, hi_fin));
                } else {
                    // Domain wall reached below target_delta_nll
                    hit_bound = true;
                    b = fin_end;
                }
            } else {
                bracket = Some((a, b));
            }
            break;
        }
        if (direction < 0.0 && lo_b.is_finite() && b <= lo_b + 1e-12)
            || (direction > 0.0 && hi_b.is_finite() && b >= hi_b - 1e-12)
        {
            hit_bound = true;
            break;
        }
        a = b;
        b = x0 + 2.0 * (b - x0);
    }

    let crossing = if let Some((x_lo, x_hi)) = bracket {
        let mut err_holder: Option<EngineError> = None;
        let mut f = |v: f64| -> f64 {
            match eval_at(v) {
                Ok((nll, _, _, _)) => nll - min_nll - target_delta_nll,
                Err(e) => {
                    err_holder = Some(e);
                    f64::NAN
                }
            }
        };
        let root = brentq(&mut f, x_lo.min(x_hi), x_lo.max(x_hi), 1e-7, 1e-7, 100);
        if let Some(e) = err_holder {
            return Err(e);
        }
        root.unwrap_or(0.5 * (x_lo + x_hi))
    } else {
        b
    };

    let (nll, conv, pt, fr) = eval_at(crossing)?;
    Ok(Crossing1D {
        value: crossing,
        hit_bound,
        nll,
        converged: conv,
        point: pt,
        fit_res: fr,
        deepest,
    })
}

/// Ray crossing search in $K$-D POI space along `p(t) = p0 + t * dir` (`t >= 0`)
/// targeting `NLL(p(t)) - best.nll == target_delta_nll`.
struct RayCrossing {
    t: f64,
    coords: Vec<f64>,
    hit_bound: bool,
    nll: f64,
    converged: bool,
    point: Vec<f64>,
    fit_res: Option<FitResult>,
    deepest: Option<(f64, Vec<f64>)>,
}

fn find_ray_crossing(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    p0: &[f64],
    dir: &[f64],
    target_delta_nll: f64,
) -> EngineResult<RayCrossing> {
    let k_dim = ctx.poi_indices.len();
    let min_nll = best.nll;

    // Maximum t before the ray exits any active POI's [lo, hi] box
    let mut t_max = f64::INFINITY;
    for d in 0..k_dim {
        let (lo, hi) = ctx.model.bounds[ctx.poi_indices[d]];
        if dir[d] > 1e-15 && hi.is_finite() {
            t_max = t_max.min(((hi - p0[d]) / dir[d]).max(0.0));
        } else if dir[d] < -1e-15 && lo.is_finite() {
            t_max = t_max.min(((lo - p0[d]) / dir[d]).max(0.0));
        }
    }

    let coords_at = |t: f64| -> Vec<f64> {
        (0..k_dim)
            .map(|d| {
                let (lo, hi) = ctx.model.bounds[ctx.poi_indices[d]];
                (p0[d] + t * dir[d]).clamp(lo, hi)
            })
            .collect()
    };

    if t_max <= 1e-12 {
        let coords = coords_at(0.0);
        let fx: Vec<(String, f64)> = ctx
            .poi_names
            .iter()
            .cloned()
            .zip(coords.iter().copied())
            .collect();
        let (nll, conv, pt, fr) = ctx.eval_fixed(&fx, &best.point, &best.point)?;
        return Ok(RayCrossing {
            t: 0.0,
            coords,
            hit_bound: true,
            nll,
            converged: conv,
            point: pt,
            fit_res: fr,
            deepest: None,
        });
    }

    let mut cache: Vec<(f64, Vec<f64>)> = vec![(0.0, best.point.clone())];
    let mut deepest: Option<(f64, Vec<f64>)> = None;

    let mut eval_t = |t: f64| -> EngineResult<(f64, bool, Vec<f64>, Option<FitResult>)> {
        let near = cache
            .iter()
            .enumerate()
            .min_by(|(_, (a, _)), (_, (b, _))| (a - t).abs().total_cmp(&(b - t).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let coords = coords_at(t);
        let fx: Vec<(String, f64)> = ctx
            .poi_names
            .iter()
            .cloned()
            .zip(coords)
            .collect();
        let (nll, conv, pt, fr) = ctx.eval_fixed(&fx, &cache[near].1, &best.point)?;
        update_deepest(&mut deepest, nll, conv, &pt);
        if nll.is_finite() {
            match cache.iter_mut().find(|(x, _)| (*x - t).abs() <= 1e-14) {
                Some(entry) => entry.1 = pt.clone(),
                None => cache.push((t, pt.clone())),
            }
        }
        Ok((nll, conv, pt, fr))
    };

    // Since dir is already scaled by per-axis sigma, t ~ sqrt(2 * target_delta_nll) is near the crossing
    let mut a = 0.0;
    let mut b = (2.0 * target_delta_nll).sqrt().max(0.5);
    let mut bracket: Option<(f64, f64)> = None;
    let mut hit_bound = false;

    for _ in 0..48 {
        if b > t_max {
            b = t_max;
        }
        let (nll_b, _, _, _) = eval_t(b)?;
        if !nll_b.is_finite() || (nll_b - min_nll) >= target_delta_nll {
            if !nll_b.is_finite() {
                let (mut fin_end, mut inf_end) = (a, b);
                let mut found_above = None;
                for _ in 0..48 {
                    let mid = 0.5 * (fin_end + inf_end);
                    let (nm, _, _, _) = eval_t(mid)?;
                    if nm.is_finite() {
                        if nm - min_nll >= target_delta_nll {
                            found_above = Some(mid);
                            break;
                        }
                        fin_end = mid;
                    } else {
                        inf_end = mid;
                    }
                }
                if let Some(hi_fin) = found_above {
                    bracket = Some((fin_end, hi_fin));
                } else {
                    hit_bound = true;
                    b = fin_end;
                }
            } else {
                bracket = Some((a, b));
            }
            break;
        }
        if t_max.is_finite() && b >= t_max - 1e-12 {
            hit_bound = true;
            break;
        }
        a = b;
        b *= 2.0;
    }

    let t_star = if let Some((t_lo, t_hi)) = bracket {
        let mut err_holder: Option<EngineError> = None;
        let mut f = |t: f64| -> f64 {
            match eval_t(t) {
                Ok((nll, _, _, _)) => nll - min_nll - target_delta_nll,
                Err(e) => {
                    err_holder = Some(e);
                    f64::NAN
                }
            }
        };
        let root = brentq(&mut f, t_lo, t_hi, 1e-7, 1e-7, 100);
        if let Some(e) = err_holder {
            return Err(e);
        }
        root.unwrap_or(0.5 * (t_lo + t_hi))
    } else {
        b
    };

    let (nll, conv, pt, fr) = eval_t(t_star)?;
    Ok(RayCrossing {
        t: t_star,
        coords: coords_at(t_star),
        hit_bound,
        nll,
        converged: conv,
        point: pt,
        fit_res: fr,
        deepest,
    })
}

/// `--algo singles` & `--algo mus`: 1D 68% (and optional 95%) profile-likelihood intervals for every active POI.
fn run_singles(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    log: &dyn Fn(&str),
) -> EngineResult<SinglesOutcome> {
    let level_68 = ctx.opts.effective_delta_nll_68();
    let best_pois: Vec<f64> = ctx.poi_indices.iter().map(|&k| best.point[k]).collect();

    // Each POI's 1D interval search is independent -> run in parallel across active POIs
    let per_poi: Vec<EngineResult<SinglesItemOutcome>> = ctx
        .poi_indices
        .par_iter()
        .enumerate()
        .map(|(i, &k)| {
            let name = &ctx.model.names[k];
            let x0 = best.point[k];
            let hesse_err = best
                .names
                .iter()
                .position(|n| n == name)
                .map(|pos| best.errors[pos])
                .unwrap_or(f64::NAN);

            let lo = find_crossing_1d(ctx, best, k, -1.0, level_68, &[])?;
            let hi = find_crossing_1d(ctx, best, k, 1.0, level_68, &[])?;

            let mut deepest: DeepestCandidate = None;
            if let Some((dn, dp)) = &lo.deepest {
                update_deepest(&mut deepest, *dn, true, dp);
            }
            if let Some((dn, dp)) = &hi.deepest {
                update_deepest(&mut deepest, *dn, true, dp);
            }

            let mut pts = Vec::new();
            // Low 68% row (`quantileExpected = -0.32`)
            let mut pv_lo = best_pois.clone();
            pv_lo[i] = lo.value;
            pts.push(make_point_from_eval(
                ctx,
                PointEval {
                    poi_values: pv_lo,
                    nll: lo.nll,
                    best_nll: best.nll,
                    converged: lo.converged,
                    quantile_expected: -0.32,
                    full_point: &lo.point,
                    fit_res: lo.fit_res.as_ref(),
                },
            ));
            // High 68% row (`quantileExpected = +0.32`)
            let mut pv_hi = best_pois.clone();
            pv_hi[i] = hi.value;
            pts.push(make_point_from_eval(
                ctx,
                PointEval {
                    poi_values: pv_hi,
                    nll: hi.nll,
                    best_nll: best.nll,
                    converged: hi.converged,
                    quantile_expected: 0.32,
                    full_point: &hi.point,
                    fit_res: hi.fit_res.as_ref(),
                },
            ));

            let interval_95 = if ctx.opts.do_95 {
                let lo95 = find_crossing_1d(ctx, best, k, -1.0, DELTA_NLL_95_1D, &[])?;
                let hi95 = find_crossing_1d(ctx, best, k, 1.0, DELTA_NLL_95_1D, &[])?;
                if let Some((dn, dp)) = &lo95.deepest {
                    update_deepest(&mut deepest, *dn, true, dp);
                }
                if let Some((dn, dp)) = &hi95.deepest {
                    update_deepest(&mut deepest, *dn, true, dp);
                }
                let mut pv_lo95 = best_pois.clone();
                pv_lo95[i] = lo95.value;
                pts.push(make_point_from_eval(
                    ctx,
                    PointEval {
                        poi_values: pv_lo95,
                        nll: lo95.nll,
                        best_nll: best.nll,
                        converged: lo95.converged,
                        quantile_expected: -0.05,
                        full_point: &lo95.point,
                        fit_res: lo95.fit_res.as_ref(),
                    },
                ));
                let mut pv_hi95 = best_pois.clone();
                pv_hi95[i] = hi95.value;
                pts.push(make_point_from_eval(
                    ctx,
                    PointEval {
                        poi_values: pv_hi95,
                        nll: hi95.nll,
                        best_nll: best.nll,
                        converged: hi95.converged,
                        quantile_expected: 0.05,
                        full_point: &hi95.point,
                        fit_res: hi95.fit_res.as_ref(),
                    },
                ));
                Some((lo95.value, hi95.value))
            } else {
                None
            };

            let iv = SinglesInterval {
                name: name.clone(),
                best: x0,
                lo_68: lo.value,
                hi_68: hi.value,
                err_lo_68: (x0 - lo.value).max(0.0),
                err_hi_68: (hi.value - x0).max(0.0),
                hesse_err,
                interval_95,
                hit_lo_bound: lo.hit_bound,
                hit_hi_bound: hi.hit_bound,
            };
            Ok((iv, pts, deepest))
        })
        .collect();

    let mut intervals = Vec::with_capacity(ctx.poi_indices.len());
    let mut points = Vec::new();
    let mut deepest: DeepestCandidate = None;
    for item in per_poi {
        let (iv, pts, d) = item?;
        log(&format!(
            "  {} : {:+.4}  -{:.4}/+{:.4} (68%)",
            iv.name, iv.best, iv.err_lo_68, iv.err_hi_68
        ));
        if let Some((dn, dp)) = d {
            update_deepest(&mut deepest, dn, true, &dp);
        }
        intervals.push(iv);
        points.extend(pts);
    }
    Ok((intervals, points, deepest))
}

/// Generate one axis of grid coordinates honoring `align_edges` and Combine's `squareDistPoiStep`.
fn grid_axis_coords(
    lo: f64,
    hi: f64,
    n: usize,
    align_edges: bool,
    square_dist: bool,
) -> Vec<f64> {
    let mut coords = Vec::with_capacity(n);
    let half = 0.5 * (hi - lo);
    for i in 0..n {
        let mut x = if align_edges {
            if n <= 1 {
                lo
            } else if i + 1 == n {
                hi
            } else {
                lo + (hi - lo) * (i as f64 / (n - 1) as f64)
            }
        } else {
            lo + (hi - lo) * ((i as f64 + 0.5) / n as f64)
        };
        if square_dist && half > 0.0 {
            if x < lo + half {
                x = lo + ((x - lo) / half).max(0.0).sqrt() * half;
            } else {
                x = hi - ((hi - x) / half).max(0.0).sqrt() * half;
            }
        }
        coords.push(x);
    }
    coords
}

/// Best conditional fit recorded at a single grid cell during continuation sweeps.
#[derive(Clone)]
struct GridSlot {
    nll: f64,
    converged: bool,
    full_point: Vec<f64>,
    fit_res: Option<FitResult>,
}

/// Decide whether candidate `cand` improves on `cur` (preferring finite, converged, strictly lower NLL).
fn is_better_slot(cand: &GridSlot, cur: &GridSlot) -> bool {
    if !cand.nll.is_finite() {
        return false;
    }
    if !cur.nll.is_finite() {
        return true;
    }
    if cand.converged && !cur.converged && cand.nll <= cur.nll + 1e-6 {
        return true;
    }
    if !cand.converged && cur.converged && cand.nll >= cur.nll - 1e-6 {
        return false;
    }
    cand.nll < cur.nll - 1e-12
}

/// Evaluate one grid coordinate vector starting from `start`, keeping `best_point` as fallback.
fn eval_grid_slot(
    ctx: &EvalContext<'_>,
    coords: &[f64],
    start: &[f64],
    best_point: &[f64],
) -> EngineResult<GridSlot> {
    let fx: Vec<(String, f64)> = ctx
        .poi_names
        .iter()
        .cloned()
        .zip(coords.iter().copied())
        .collect();
    let (nll, converged, full_point, fit_res) = ctx.eval_fixed(&fx, start, best_point)?;
    Ok(GridSlot {
        nll,
        converged,
        full_point,
        fit_res,
    })
}

/// Convert a evaluated `GridSlot` into a `(MultiDimPoint, DeepestCandidate)` pair.
fn slot_to_point_outcome(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    coords: Vec<f64>,
    slot: GridSlot,
    ndof: usize,
) -> PointOutcome {
    let dnll = if slot.nll.is_finite() {
        (slot.nll - best.nll).max(0.0)
    } else {
        f64::NAN
    };
    let q = if slot.converged {
        chi2_pvalue(2.0 * dnll, ndof)
    } else {
        0.0
    };
    let pt = make_point_from_eval(
        ctx,
        PointEval {
            poi_values: coords,
            nll: slot.nll,
            best_nll: best.nll,
            converged: slot.converged,
            quantile_expected: q,
            full_point: &slot.full_point,
            fit_res: slot.fit_res.as_ref(),
        },
    );
    let deep = if slot.converged && slot.nll.is_finite() {
        Some((slot.nll, slot.full_point))
    } else {
        None
    };
    (pt, deep)
}

/// Maximum absolute shift across all non-POI coordinates between two full parameter vectors.
fn nuisance_linf_distance(a: &[f64], b: &[f64], poi_indices: &[usize]) -> f64 {
    a.iter()
        .zip(b)
        .enumerate()
        .filter(|(k, _)| !poi_indices.contains(k))
        .map(|(_, (&x, &y))| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

/// Median of a slice of finite values (`0.0` if empty).
fn median_f64(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Whether `cand` improves `cur` by more than `1e-6` NLL (or recovers a non-converged/non-finite
/// slot), justifying wavefront propagation to adjacent grid cells.
fn is_significant_slot_improvement(cand: &GridSlot, cur: &GridSlot) -> bool {
    if !cand.nll.is_finite() {
        return false;
    }
    if !cur.nll.is_finite() {
        return true;
    }
    if cand.converged && !cur.converged && cand.nll <= cur.nll + 1e-6 {
        return true;
    }
    cand.nll < cur.nll - 1e-6
}

/// Deduplicate `(target_idx, source_idx)` continuation candidates for one parallel wave, skipping
/// redundant seeds on the same branch and keeping up to 2 distinct lowest-NLL seeds per target.
fn dedup_wave_tasks(
    mut tasks: Vec<(usize, usize)>,
    slots: &[GridSlot],
    poi_indices: &[usize],
) -> Vec<(usize, usize)> {
    tasks.retain(|&(dst, src)| {
        if dst == src {
            return false;
        }
        let s = &slots[src];
        if !s.converged || !s.nll.is_finite() {
            return false;
        }
        let d = &slots[dst];
        if d.converged
            && d.nll.is_finite()
            && nuisance_linf_distance(&d.full_point, &s.full_point, poi_indices) <= 1e-4
        {
            return false;
        }
        true
    });
    tasks.sort_by(|&(d1, s1), &(d2, s2)| {
        d1.cmp(&d2)
            .then_with(|| slots[s1].nll.total_cmp(&slots[s2].nll))
            .then_with(|| s1.cmp(&s2))
    });

    let mut out: Vec<(usize, usize)> = Vec::with_capacity(tasks.len());
    let mut cur_dst: Option<usize> = None;
    let mut kept_sources: Vec<usize> = Vec::with_capacity(2);
    for (dst, src) in tasks {
        if cur_dst != Some(dst) {
            cur_dst = Some(dst);
            kept_sources.clear();
        }
        if kept_sources.len() >= 2 {
            continue;
        }
        let distinct = kept_sources.iter().all(|&prev_src| {
            nuisance_linf_distance(
                &slots[prev_src].full_point,
                &slots[src].full_point,
                poi_indices,
            ) > 0.05
        });
        if distinct {
            kept_sources.push(src);
            out.push((dst, src));
        }
    }
    out
}

/// Execute parallel neighbor-seeded continuation wavefront sweeps (`TOY-11`, `REV-STAT-14`,
/// `REV-14`): every wave evaluates all active `(target, source)` refits across all CPU cores via
/// `rayon`, merging strictly improved slots and propagating only along cells that improved by
/// `> 1e-6`. Returns the indices of all slots that received a significant (`> 1e-6` NLL or
/// convergence recovery) improvement during propagation.
fn propagate_continuation_waves(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    all_coords: &[Vec<f64>],
    slots: &mut [GridSlot],
    initial_tasks: Vec<(usize, usize)>,
    neighbors_of: impl Fn(usize) -> Vec<usize>,
    max_waves: usize,
) -> EngineResult<Vec<usize>> {
    let mut wave_tasks = dedup_wave_tasks(initial_tasks, slots, ctx.poi_indices);
    let mut significantly_improved = vec![false; slots.len()];
    for _wave in 0..max_waves {
        if wave_tasks.is_empty() {
            break;
        }
        let seeds: Vec<(usize, usize, Vec<f64>)> = wave_tasks
            .into_iter()
            .filter(|&(_, src)| slots[src].converged && slots[src].nll.is_finite())
            .map(|(dst, src)| (dst, src, slots[src].full_point.clone()))
            .collect();
        if seeds.is_empty() {
            break;
        }

        let evaluated: Vec<(usize, usize, GridSlot)> = seeds
            .into_par_iter()
            .map(|(dst, src, seed_pt)| {
                let cand = eval_grid_slot(ctx, &all_coords[dst], &seed_pt, &best.point)?;
                Ok((dst, src, cand))
            })
            .collect::<EngineResult<Vec<_>>>()?;

        let mut improved: Vec<(usize, usize)> = Vec::new();
        for (dst, src, cand) in evaluated {
            if is_better_slot(&cand, &slots[dst]) {
                let sig = is_significant_slot_improvement(&cand, &slots[dst]);
                slots[dst] = cand;
                if sig {
                    significantly_improved[dst] = true;
                    match improved.iter_mut().find(|(d, _)| *d == dst) {
                        Some(entry) => entry.1 = src,
                        None => improved.push((dst, src)),
                    }
                }
            }
        }

        if improved.is_empty() {
            break;
        }

        let mut next_tasks: Vec<(usize, usize)> = Vec::new();
        for (u, src_of_u) in improved {
            if !slots[u].converged || !slots[u].nll.is_finite() {
                continue;
            }
            for v in neighbors_of(u) {
                if v != src_of_u {
                    next_tasks.push((v, u));
                }
            }
        }
        wave_tasks = dedup_wave_tasks(next_tasks, slots, ctx.poi_indices);
    }
    Ok(significantly_improved
        .into_iter()
        .enumerate()
        .filter_map(|(idx, changed)| changed.then_some(idx))
        .collect())
}

/// Parallel two-phase 1D continuation scan (`TOY-11`, `REV-STAT-14`):
/// 1. **Phase 1 (Full Parallel Initial Pass):** Evaluates all `n` grid points (plus outer-edge
///    probes from `model.initial` when distinct from `best.point`) in one `rayon::par_iter` batch.
/// 2. **Phase 2 (Parallel Neighbor-Seeded Continuation Sweeps):** Inspects Phase 1 for unconverged
///    or non-finite points, concave NLL discontinuities, improved edge seeds, or nuisance branch
///    jumps. On smooth unimodal profiles, zero points are flagged (0 extra fits, 100% multi-core
///    scaling); on multimodal/bifurcation profiles, parallel wavefront propagation recovers the
///    exact lower envelope at every grid point.
fn run_grid_1d_continuation(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    slice_coords: &[Vec<f64>],
) -> EngineResult<Vec<GridSlot>> {
    let n = slice_coords.len();
    if n == 0 {
        return Ok(Vec::new());
    }

    let init_differs = n >= 2
        && ctx
            .model
            .initial
            .iter()
            .zip(&best.point)
            .any(|(a, b)| (a - b).abs() > 1e-6);

    // Phase 1: evaluate all grid points + optional outer-edge probes from `model.initial` in parallel.
    let mut jobs: Vec<(usize, bool)> = Vec::with_capacity(n + if init_differs { 2 } else { 0 });
    for i in 0..n {
        jobs.push((i, false));
    }
    if init_differs {
        jobs.push((0, true));
        jobs.push((n - 1, true));
    }

    let phase1: Vec<(usize, bool, GridSlot)> = jobs
        .into_par_iter()
        .map(|(i, use_init)| {
            let start = if use_init {
                ctx.model.initial.as_slice()
            } else {
                best.point.as_slice()
            };
            let slot = eval_grid_slot(ctx, &slice_coords[i], start, &best.point)?;
            Ok((i, use_init, slot))
        })
        .collect::<EngineResult<Vec<_>>>()?;

    let mut slots: Vec<GridSlot> = Vec::with_capacity(n);
    let mut improved_edges: Vec<usize> = Vec::new();
    for (i, use_init, slot) in phase1 {
        if !use_init {
            slots.push(slot);
        } else if is_better_slot(&slot, &slots[i]) {
            let sig = is_significant_slot_improvement(&slot, &slots[i]);
            slots[i] = slot;
            if sig {
                improved_edges.push(i);
            }
        }
    }

    if n <= 1 {
        return Ok(slots);
    }

    // Detect any points or adjacent pairs requiring Phase 2 neighbor-seeded continuation.
    let mut initial_tasks: Vec<(usize, usize)> = Vec::new();

    // 1. Unconverged or non-finite points seeded from converged neighbors.
    for (i, slot) in slots.iter().enumerate() {
        if !slot.converged || !slot.nll.is_finite() {
            if i > 0 {
                initial_tasks.push((i, i - 1));
            }
            if i + 1 < n {
                initial_tasks.push((i, i + 1));
            }
        }
    }

    // 2. Outer edges improved by `model.initial` probes.
    for edge in improved_edges {
        if edge == 0 {
            initial_tasks.push((1, 0));
        } else if edge + 1 == n {
            initial_tasks.push((n - 2, n - 1));
        }
    }

    // 3. Genuine non-smooth concave NLL kinks or local spikes (ignoring smooth concave flanks
    //    like lnN-dominated `(ln r)^2` tails where excess << 5% of local slope variation).
    for i in 1..(n - 1) {
        if slots[i - 1].converged
            && slots[i].converged
            && slots[i + 1].converged
            && slots[i - 1].nll.is_finite()
            && slots[i].nll.is_finite()
            && slots[i + 1].nll.is_finite()
        {
            let x_lo = slice_coords[i - 1][0];
            let x_mid = slice_coords[i][0];
            let x_hi = slice_coords[i + 1][0];
            let span = x_hi - x_lo;
            if span.abs() > 1e-15 {
                let t = ((x_mid - x_lo) / span).clamp(0.0, 1.0);
                let nll_interp = (1.0 - t) * slots[i - 1].nll + t * slots[i + 1].nll;
                let excess = slots[i].nll - nll_interp;
                let local_spike =
                    slots[i].nll > slots[i - 1].nll + 1e-3 && slots[i].nll > slots[i + 1].nll + 1e-3;
                let step_scale =
                    (slots[i].nll - slots[i - 1].nll).abs() + (slots[i + 1].nll - slots[i].nll).abs();
                if local_spike || (excess > 1e-3 && excess > 0.05 * step_scale) {
                    initial_tasks.push((i, i - 1));
                    initial_tasks.push((i, i + 1));
                }
            }
        }
    }

    // 4. Nuisance parameter branch jumps between adjacent converged points.
    let mut edge_dists: Vec<(usize, f64)> = Vec::with_capacity(n - 1);
    let mut raw_dists: Vec<f64> = Vec::with_capacity(n - 1);
    for i in 0..(n - 1) {
        if slots[i].converged
            && slots[i + 1].converged
            && slots[i].nll.is_finite()
            && slots[i + 1].nll.is_finite()
        {
            let d = nuisance_linf_distance(
                &slots[i].full_point,
                &slots[i + 1].full_point,
                ctx.poi_indices,
            );
            edge_dists.push((i, d));
            raw_dists.push(d);
        }
    }
    let med_d = median_f64(&mut raw_dists);
    let jump_thresh = (5.0 * med_d).max(0.25);
    for (i, d) in edge_dists {
        if d > jump_thresh {
            initial_tasks.push((i, i + 1));
            initial_tasks.push((i + 1, i));
        }
    }

    // Phase 2: parallel wavefront propagation (0 fits when `initial_tasks` is empty).
    let _ = propagate_continuation_waves(
        ctx,
        best,
        slice_coords,
        &mut slots,
        initial_tasks,
        |u| {
            let mut nb = Vec::with_capacity(2);
            if u > 0 {
                nb.push(u - 1);
            }
            if u + 1 < n {
                nb.push(u + 1);
            }
            nb
        },
        n,
    )?;

    Ok(slots)
}

/// Parallel two-phase 2D continuation scan (`TOY-11`, `REV-STAT-14`):
/// 1. **Phase 1 (Full Parallel Initial Pass):** Evaluates all `nx * ny` grid cells (plus the 4
///    outer corners from `model.initial` when distinct from `best.point`) in one `rayon::par_iter`.
/// 2. **Phase 2 (Parallel Neighbor-Seeded Wavefront Sweeps):** Detects unconverged/non-finite
///    cells, improved corner probes, concave NLL discontinuities along either axis, or nuisance
///    branch jumps across any 4-neighbor edge, then sweeps lower-envelope branches in parallel
///    waves across the 2D grid. Zero extra fits are performed on smooth unimodal grids.
fn run_grid_2d_continuation(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    xs: &[f64],
    ys: &[f64],
) -> EngineResult<Vec<GridSlot>> {
    let (nx, ny) = (xs.len(), ys.len());
    let total = nx * ny;
    if total == 0 {
        return Ok(Vec::new());
    }

    let all_coords: Vec<Vec<f64>> = xs
        .iter()
        .flat_map(|&x| ys.iter().map(move |&y| vec![x, y]))
        .collect();

    let init_differs = total >= 2
        && ctx
            .model
            .initial
            .iter()
            .zip(&best.point)
            .any(|(a, b)| (a - b).abs() > 1e-6);

    let mut jobs: Vec<(usize, bool)> = Vec::with_capacity(total + if init_differs { 4 } else { 0 });
    for idx in 0..total {
        jobs.push((idx, false));
    }
    if init_differs {
        let mut corners = vec![
            0usize,
            ny - 1,
            (nx - 1) * ny,
            (nx - 1) * ny + (ny - 1),
        ];
        corners.sort_unstable();
        corners.dedup();
        for c in corners {
            jobs.push((c, true));
        }
    }

    // Phase 1: full parallel evaluation of every 2D cell (+ outer corner probes).
    let phase1: Vec<(usize, bool, GridSlot)> = jobs
        .into_par_iter()
        .map(|(idx, use_init)| {
            let start = if use_init {
                ctx.model.initial.as_slice()
            } else {
                best.point.as_slice()
            };
            let slot = eval_grid_slot(ctx, &all_coords[idx], start, &best.point)?;
            Ok((idx, use_init, slot))
        })
        .collect::<EngineResult<Vec<_>>>()?;

    let mut slots: Vec<GridSlot> = Vec::with_capacity(total);
    let mut improved_corners: Vec<usize> = Vec::new();
    for (idx, use_init, slot) in phase1 {
        if !use_init {
            slots.push(slot);
        } else if is_better_slot(&slot, &slots[idx]) {
            let sig = is_significant_slot_improvement(&slot, &slots[idx]);
            slots[idx] = slot;
            if sig {
                improved_corners.push(idx);
            }
        }
    }

    if total <= 1 {
        return Ok(slots);
    }

    let neighbors_2d = |idx: usize| -> Vec<usize> {
        let ix = idx / ny;
        let iy = idx % ny;
        let mut nb = Vec::with_capacity(4);
        if ix > 0 {
            nb.push((ix - 1) * ny + iy);
        }
        if ix + 1 < nx {
            nb.push((ix + 1) * ny + iy);
        }
        if iy > 0 {
            nb.push(ix * ny + (iy - 1));
        }
        if iy + 1 < ny {
            nb.push(ix * ny + (iy + 1));
        }
        nb
    };

    let mut initial_tasks: Vec<(usize, usize)> = Vec::new();

    // 1. Unconverged or non-finite cells seeded from converged 4-neighbors.
    for (idx, slot) in slots.iter().enumerate() {
        if !slot.converged || !slot.nll.is_finite() {
            for nb in neighbors_2d(idx) {
                initial_tasks.push((idx, nb));
            }
        }
    }

    // 2. Outer corners improved by `model.initial` probes.
    for c in improved_corners {
        for nb in neighbors_2d(c) {
            initial_tasks.push((nb, c));
        }
    }

    // 3. Genuine non-smooth concave NLL kinks or local spikes along X and Y slices.
    for ix in 1..nx.saturating_sub(1) {
        let span = xs[ix + 1] - xs[ix - 1];
        if span.abs() <= 1e-15 {
            continue;
        }
        let t = ((xs[ix] - xs[ix - 1]) / span).clamp(0.0, 1.0);
        for iy in 0..ny {
            let lo = (ix - 1) * ny + iy;
            let mid = ix * ny + iy;
            let hi = (ix + 1) * ny + iy;
            if slots[lo].converged
                && slots[mid].converged
                && slots[hi].converged
                && slots[lo].nll.is_finite()
                && slots[mid].nll.is_finite()
                && slots[hi].nll.is_finite()
            {
                let nll_interp = (1.0 - t) * slots[lo].nll + t * slots[hi].nll;
                let excess = slots[mid].nll - nll_interp;
                let local_spike =
                    slots[mid].nll > slots[lo].nll + 1e-3 && slots[mid].nll > slots[hi].nll + 1e-3;
                let step_scale =
                    (slots[mid].nll - slots[lo].nll).abs() + (slots[hi].nll - slots[mid].nll).abs();
                if local_spike || (excess > 1e-3 && excess > 0.05 * step_scale) {
                    initial_tasks.push((mid, lo));
                    initial_tasks.push((mid, hi));
                }
            }
        }
    }
    for iy in 1..ny.saturating_sub(1) {
        let span = ys[iy + 1] - ys[iy - 1];
        if span.abs() <= 1e-15 {
            continue;
        }
        let t = ((ys[iy] - ys[iy - 1]) / span).clamp(0.0, 1.0);
        for ix in 0..nx {
            let lo = ix * ny + (iy - 1);
            let mid = ix * ny + iy;
            let hi = ix * ny + (iy + 1);
            if slots[lo].converged
                && slots[mid].converged
                && slots[hi].converged
                && slots[lo].nll.is_finite()
                && slots[mid].nll.is_finite()
                && slots[hi].nll.is_finite()
            {
                let nll_interp = (1.0 - t) * slots[lo].nll + t * slots[hi].nll;
                let excess = slots[mid].nll - nll_interp;
                let local_spike =
                    slots[mid].nll > slots[lo].nll + 1e-3 && slots[mid].nll > slots[hi].nll + 1e-3;
                let step_scale =
                    (slots[mid].nll - slots[lo].nll).abs() + (slots[hi].nll - slots[mid].nll).abs();
                if local_spike || (excess > 1e-3 && excess > 0.05 * step_scale) {
                    initial_tasks.push((mid, lo));
                    initial_tasks.push((mid, hi));
                }
            }
        }
    }

    // 4. Nuisance parameter branch jumps across all 4-neighbor edges.
    let mut edge_dists: Vec<(usize, usize, f64)> = Vec::with_capacity(2 * total);
    let mut raw_dists: Vec<f64> = Vec::with_capacity(2 * total);
    for ix in 0..nx {
        for iy in 0..ny {
            let u = ix * ny + iy;
            if !slots[u].converged || !slots[u].nll.is_finite() {
                continue;
            }
            if ix + 1 < nx {
                let v = (ix + 1) * ny + iy;
                if slots[v].converged && slots[v].nll.is_finite() {
                    let d = nuisance_linf_distance(
                        &slots[u].full_point,
                        &slots[v].full_point,
                        ctx.poi_indices,
                    );
                    edge_dists.push((u, v, d));
                    raw_dists.push(d);
                }
            }
            if iy + 1 < ny {
                let v = ix * ny + (iy + 1);
                if slots[v].converged && slots[v].nll.is_finite() {
                    let d = nuisance_linf_distance(
                        &slots[u].full_point,
                        &slots[v].full_point,
                        ctx.poi_indices,
                    );
                    edge_dists.push((u, v, d));
                    raw_dists.push(d);
                }
            }
        }
    }
    let med_d = median_f64(&mut raw_dists);
    let jump_thresh = (5.0 * med_d).max(0.25);
    for (u, v, d) in edge_dists {
        if d > jump_thresh {
            initial_tasks.push((u, v));
            initial_tasks.push((v, u));
        }
    }

    // Phase 2: parallel wavefront propagation across the 2D grid (0 fits on smooth unimodal grids).
    let _ = propagate_continuation_waves(
        ctx,
        best,
        &all_coords,
        &mut slots,
        initial_tasks,
        neighbors_2d,
        nx + ny,
    )?;

    Ok(slots)
}

// ============================================================================
// Exact Second-Order Predictor-Corrector Tangent Continuation (Wave 5 §2)
// ============================================================================

/// Check whether `param_k` is held at an active box bound by an outward-pointing gradient.
#[inline]
fn tangent_is_held_at_bound(model: &Model, pt: &[f64], grad: &[f64], k: usize) -> bool {
    let (lo, hi) = model.bounds[k];
    (pt[k] <= lo + 1e-11 && grad[k] > 0.0) || (pt[k] >= hi - 1e-11 && grad[k] < 0.0)
}

/// Projected gradient infinity norm over all parameters not in `fixed_mask`.
fn tangent_proj_grad_inf(model: &Model, pt: &[f64], grad: &[f64], fixed_mask: &[bool]) -> f64 {
    let mut pg = 0.0_f64;
    for k in 0..model.names.len() {
        if fixed_mask[k] {
            continue;
        }
        let (lo, hi) = model.bounds[k];
        let step_proj = ((pt[k] - grad[k]).clamp(lo, hi) - pt[k]).abs();
        if step_proj > pg {
            pg = step_proj;
        }
    }
    pg
}

/// Curvature-scaled projected gradient infinity norm over `active_nuis` using `diag(H_tt)`,
/// matching Minuit / Krylov scale-invariant KKT stopping (`|dx_k| * sqrt(H_kk)`).
fn tangent_scaled_proj_grad_inf(
    model: &Model,
    pt: &[f64],
    grad: &[f64],
    active_nuis: &[usize],
    h_tt: &DMatrix<f64>,
) -> f64 {
    let mut pg = 0.0_f64;
    for (i, &k) in active_nuis.iter().enumerate() {
        let (lo, hi) = model.bounds[k];
        let h_ii = h_tt[(i, i)];
        let (inv_h, sqrt_h) = if h_ii.is_finite() && h_ii > 1e-30 {
            (1.0 / h_ii, h_ii.sqrt())
        } else {
            (1.0, 1.0)
        };
        let step_scaled = (((pt[k] - grad[k] * inv_h).clamp(lo, hi) - pt[k]) * sqrt_h).abs();
        if step_scaled > pg {
            pg = step_scaled;
        }
    }
    pg
}

/// Detect whether moving from `pt_old` to `pt_new` crosses a non-smooth template morphing region
/// boundary (`|scale * theta| = region`, e.g., `|theta| = 1`) or an asymmetric bifurcated Gaussian
/// constraint kink (`theta == gobs`).
fn crossed_smoothness_kink(model: &Model, pt_old: &[f64], pt_new: &[f64]) -> bool {
    for t in &model.templates {
        for m in &t.morphs {
            if m.region > 0.0 {
                let x_old = m.scale * pt_old[m.param];
                let x_new = m.scale * pt_new[m.param];
                let reg_old = if x_old <= -m.region {
                    -1i8
                } else if x_old >= m.region {
                    1i8
                } else {
                    0i8
                };
                let reg_new = if x_new <= -m.region {
                    -1i8
                } else if x_new >= m.region {
                    1i8
                } else {
                    0i8
                };
                if reg_old != reg_new {
                    return true;
                }
            }
        }
    }
    for c in &model.constraints {
        if !c.is_asymmetric() || model.ignored_constraints.contains(&c.index) {
            continue;
        }
        let g = model.gobs[c.index];
        let d_old = pt_old[c.index] - g;
        let d_new = pt_new[c.index] - g;
        if (d_old < 0.0 && d_new >= 0.0) || (d_old >= 0.0 && d_new < 0.0) {
            return true;
        }
    }
    false
}

/// Per-bin Barlow–Beeston-lite regime code (`0` = off/frozen/masked, `1` = interior active,
/// `2` = pinned zero, `3` = clamped at bound) to spot BB-lite active-set transitions.
fn bb_regime_signature(model: &Model, pt: &[f64]) -> Vec<u8> {
    if !model.bb.iter().any(|&b| b) {
        return Vec::new();
    }
    let nu_c = model.cell_coeffs(pt);
    let shapes = model.cell_yields(pt);
    let nu_b = model.sum_by_bin(shapes.into_iter());
    let t_b = model.mc_error(&nu_c);
    (0..model.bins.len())
        .map(|j| {
            if !model.bb[j] || model.bb_frozen[j].is_some() || model.channel_mask[j] {
                0u8
            } else {
                let sens = model.bb_bin_sensitivity(j, nu_b[j], t_b[j], false);
                if sens.pinned_zero {
                    2u8
                } else if sens.active {
                    1u8
                } else {
                    3u8
                }
            }
        })
        .collect()
}

/// Mutable state carried along one 1D predictor-corrector tangent continuation branch.
#[derive(Clone)]
struct TangentBranchState {
    cur_r: f64,
    cur_pt: Vec<f64>,
    active_nuis: Vec<usize>,
    factored_h_tt: Option<FactoredHessian>,
    tangent: Vec<f64>,
    prev_r: Option<f64>,
    prev_tangent: Option<Vec<f64>>,
    bb_sig: Vec<u8>,
    steps_since_refresh: usize,
}

impl TangentBranchState {
    /// Build (or refresh) the exact nuisance Hessian block $H_{\theta\theta}$, its Cholesky/modified
    /// factorization, and the exact implicit profile tangent $d\theta / dr = -H_{\theta\theta}^{-1} H_{\theta r}$
    /// at the converged point `pt`.
    fn build_at(
        model: &Model,
        poi_idx: usize,
        fixed_mask: &[bool],
        pt: &[f64],
        grad: &[f64],
        stats: &mut TangentScanStats,
    ) -> Self {
        let n_all = model.names.len();
        let active_nuis: Vec<usize> = (0..n_all)
            .filter(|&k| !fixed_mask[k] && !tangent_is_held_at_bound(model, pt, grad, k))
            .collect();
        let mut tangent = vec![0.0_f64; n_all];
        tangent[poi_idx] = 1.0;

        let bb_sig = bb_regime_signature(model, pt);

        if active_nuis.is_empty() {
            return Self {
                cur_r: pt[poi_idx],
                cur_pt: pt.to_vec(),
                active_nuis,
                factored_h_tt: None,
                tangent,
                prev_r: None,
                prev_tangent: None,
                bb_sig,
                steps_since_refresh: 0,
            };
        }

        // Compute exact Hessian over `active_nuis` + `poi_idx` in one batch of exact HVPs
        let mut hess_fixed: Vec<usize> = Vec::with_capacity(n_all);
        for k in 0..n_all {
            if k != poi_idx && !active_nuis.contains(&k) {
                hess_fixed.push(k);
            }
        }
        let eh = exact_hessian(model, pt, &hess_fixed);
        stats.hessian_refreshes += 1;

        let m = active_nuis.len();
        let mut factored_opt: Option<FactoredHessian> = None;
        if eh.is_finite() {
            let nuis_pos: Option<Vec<usize>> =
                active_nuis.iter().map(|&k| eh.position(k)).collect();
            let poi_pos = eh.position(poi_idx);
            if let (Some(npos), Some(ppos)) = (nuis_pos, poi_pos) {
                let h_tt = DMatrix::from_fn(m, m, |r, c| eh.matrix[(npos[r], npos[c])]);
                let h_tr = DVector::from_fn(m, |r, _| eh.matrix[(npos[r], ppos)]);
                if let Ok(fact) = FactoredHessian::new(&h_tt) {
                    if let Ok(sol) = fact.solve_vec(&h_tr) {
                        for (i, &k) in active_nuis.iter().enumerate() {
                            if sol[i].is_finite() {
                                tangent[k] = -sol[i];
                            }
                        }
                    }
                    factored_opt = Some(fact);
                }
            }
        }

        Self {
            cur_r: pt[poi_idx],
            cur_pt: pt.to_vec(),
            active_nuis,
            factored_h_tt: factored_opt,
            tangent,
            prev_r: None,
            prev_tangent: None,
            bb_sig,
            steps_since_refresh: 0,
        }
    }

    /// Cheap single-HVP refresh of the profile tangent $d\theta / dr = -H_{\theta\theta}^{-1} H_{\theta r}$
    /// reusing the existing factored $H_{\theta\theta}$.
    fn refresh_tangent_only(
        &mut self,
        model: &Model,
        poi_idx: usize,
        stats: &mut TangentScanStats,
    ) {
        let Some(ref fact) = self.factored_h_tt else {
            return;
        };
        if self.active_nuis.is_empty() {
            return;
        }
        let n_all = model.names.len();
        let mut e_r = vec![0.0_f64; n_all];
        e_r[poi_idx] = 1.0;
        let (nll, _, hv) = model.eval_dual(&self.cur_pt, &e_r);
        stats.tangent_hvps += 1;
        if !nll.is_finite() {
            return;
        }
        let h_tr = DVector::from_fn(self.active_nuis.len(), |i, _| hv[self.active_nuis[i]]);
        if !h_tr.iter().all(|v| v.is_finite()) {
            return;
        }
        if let Ok(sol) = fact.solve_vec(&h_tr) {
            for v in &mut self.tangent {
                *v = 0.0;
            }
            self.tangent[poi_idx] = 1.0;
            for (i, &k) in self.active_nuis.iter().enumerate() {
                if sol[i].is_finite() {
                    self.tangent[k] = -sol[i];
                }
            }
        }
    }
}

/// Advance one step along a 1D tangent continuation branch from `state` to `next_r`.
#[allow(clippy::too_many_arguments)]
fn step_tangent_1d(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    poi_idx: usize,
    poi_name: &str,
    extra_fixed: &[(String, f64)],
    fixed_mask: &[bool],
    state: &mut TangentBranchState,
    next_r: f64,
    stats: &mut TangentScanStats,
) -> EngineResult<GridSlot> {
    let model = ctx.model;
    let n_all = model.names.len();
    stats.points_evaluated += 1;

    // Trivial case: zero free nuisances -> direct evaluation
    let any_free = (0..n_all).any(|k| !fixed_mask[k]);
    if !any_free {
        let mut pt = state.cur_pt.clone();
        pt[poi_idx] = next_r;
        let nll = model.nll(&pt);
        stats.corrector_evals += 1;
        state.cur_r = next_r;
        state.cur_pt = pt.clone();
        return Ok(GridSlot {
            nll,
            converged: nll.is_finite(),
            full_point: pt,
            fit_res: None,
        });
    }

    // 1. Exact tangent predictor (1st-order on first step, 2nd-order Hermite/Adams-Bashforth on
    //    consecutive smooth steps with unchanged active set), projected cleanly onto box bounds.
    let dr = next_r - state.cur_r;
    let mut pt_pred = state.cur_pt.clone();
    pt_pred[poi_idx] = next_r;
    let mut pred_clipped_bound = false;
    let quad_coeff = match (state.prev_r, &state.prev_tangent) {
        (Some(r_prev), Some(_)) => {
            let dr_prev = state.cur_r - r_prev;
            if dr_prev.abs() > 1e-12 && dr.signum() == dr_prev.signum() {
                let ratio = (dr / dr_prev).abs();
                if ratio <= 2.5 {
                    Some(0.5 * dr * dr / dr_prev)
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    };
    for &k in &state.active_nuis {
        let (lo, hi) = model.bounds[k];
        let mut step_k = dr * state.tangent[k];
        if let (Some(qc), Some(ref prev_tan)) = (quad_coeff, &state.prev_tangent) {
            step_k += qc * (state.tangent[k] - prev_tan[k]);
        }
        let raw = state.cur_pt[k] + step_k;
        let clamped = raw.clamp(lo, hi);
        if (clamped - raw).abs() > 1e-15 {
            pred_clipped_bound = true;
        }
        pt_pred[k] = clamped;
    }
    stats.predictor_steps += 1;

    let mut crossed_kink = crossed_smoothness_kink(model, &state.cur_pt, &pt_pred);

    // 2. Projected exact-Hessian Newton corrector (1–4 steps)
    let mut best_pt = pt_pred.clone();
    let mut best_f = f64::INFINITY;
    let mut converged_newton = false;
    let mut final_pt = pt_pred.clone();
    let mut final_nll = f64::INFINITY;
    let mut final_grad: Vec<f64> = Vec::new();
    let mut corrector_iters = 0usize;

    if let Some(ref fact) = state.factored_h_tt {
        if fact.is_positive_definite && !pred_clipped_bound {
            let m = state.active_nuis.len();
            let mut pt = pt_pred.clone();
            let (mut f_cur, mut g_cur) = model.nll_and_grad(&pt);
            stats.corrector_evals += 1;

            if f_cur.is_finite() && g_cur.iter().all(|v| v.is_finite()) {
                best_pt = pt.clone();
                best_f = f_cur;
                let mut pg_cur = tangent_proj_grad_inf(model, &pt, &g_cur, fixed_mask);

                // Ensure no previously bound-held nuisance wants to re-enter the interior
                let inactive_wants_move = (0..n_all).any(|k| {
                    !fixed_mask[k]
                        && !state.active_nuis.contains(&k)
                        && !tangent_is_held_at_bound(model, &pt, &g_cur, k)
                        && g_cur[k].abs() > 1e-8
                });

                if !inactive_wants_move {
                    let h_tt_mat = fact.hessian();
                    let mut g_vec = DVector::zeros(m);
                    for it in 0..4 {
                        for (i, &k) in state.active_nuis.iter().enumerate() {
                            g_vec[i] = g_cur[k];
                        }
                        let Ok(hinv_g) = fact.solve_vec(&g_vec) else {
                            break;
                        };
                        let edm_est = 0.5 * g_vec.dot(&hinv_g);
                        let pg_scaled = tangent_scaled_proj_grad_inf(
                            model,
                            &pt,
                            &g_cur,
                            &state.active_nuis,
                            h_tt_mat,
                        );
                        if pg_cur <= 1e-9
                            || ((0.0..=1e-10).contains(&edm_est) && pg_scaled <= 1e-5)
                        {
                            converged_newton = true;
                            break;
                        }
                        if !edm_est.is_finite() || edm_est < 0.0 {
                            break;
                        }

                        // Check whether the full Newton step hits a box bound
                        let mut step_hits_bound = false;
                        for (i, &k) in state.active_nuis.iter().enumerate() {
                            let (lo, hi) = model.bounds[k];
                            let raw = pt[k] - hinv_g[i];
                            if raw < lo - 1e-15 || raw > hi + 1e-15 {
                                step_hits_bound = true;
                                break;
                            }
                        }
                        if step_hits_bound {
                            break;
                        }

                        // Try full step alpha = 1.0 (and at most one damping backtrack 0.5)
                        let mut accepted = false;
                        let mut trial = pt.clone();
                        for &alpha in &[1.0_f64, 0.5] {
                            for (i, &k) in state.active_nuis.iter().enumerate() {
                                let (lo, hi) = model.bounds[k];
                                trial[k] = (pt[k] - alpha * hinv_g[i]).clamp(lo, hi);
                            }
                            let (f_try, g_try) = model.nll_and_grad(&trial);
                            stats.corrector_evals += 1;
                            if f_try.is_finite()
                                && g_try.iter().all(|v| v.is_finite())
                                && f_try <= f_cur + 1e-12 * f_cur.abs().max(1.0)
                            {
                                let pg_try =
                                    tangent_proj_grad_inf(model, &trial, &g_try, fixed_mask);
                                if f_try < f_cur || pg_try < pg_cur || pg_try <= 1e-9 {
                                    let prev_pg = pg_cur;
                                    if crossed_smoothness_kink(model, &pt, &trial) {
                                        crossed_kink = true;
                                    }
                                    pt = trial;
                                    f_cur = f_try;
                                    g_cur = g_try;
                                    pg_cur = pg_try;
                                    corrector_iters = it + 1;
                                    if f_cur < best_f {
                                        best_f = f_cur;
                                        best_pt = pt.clone();
                                    }
                                    accepted = true;
                                    // Check convergence immediately on the updated gradient
                                    let inactive_ok = !(0..n_all).any(|k| {
                                        !fixed_mask[k]
                                            && !state.active_nuis.contains(&k)
                                            && !tangent_is_held_at_bound(model, &pt, &g_cur, k)
                                            && g_cur[k].abs() > 1e-8
                                    });
                                    if !inactive_ok {
                                        accepted = false;
                                    } else if pg_cur <= 1e-9 {
                                        converged_newton = true;
                                    } else {
                                        for (i, &k) in state.active_nuis.iter().enumerate() {
                                            g_vec[i] = g_cur[k];
                                        }
                                        if let Ok(next_hinv_g) = fact.solve_vec(&g_vec) {
                                            let next_edm = 0.5 * g_vec.dot(&next_hinv_g);
                                            let next_pg_scaled = tangent_scaled_proj_grad_inf(
                                                model,
                                                &pt,
                                                &g_cur,
                                                &state.active_nuis,
                                                h_tt_mat,
                                            );
                                            if (0.0..=1e-10).contains(&next_edm)
                                                && next_pg_scaled <= 1e-5
                                            {
                                                converged_newton = true;
                                            }
                                        }
                                        if !converged_newton && it >= 1 && pg_cur > 0.65 * prev_pg {
                                            accepted = false;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                        if converged_newton || !accepted {
                            break;
                        }
                    }

                    if converged_newton {
                        let still_ok = !(0..n_all).any(|k| {
                            !fixed_mask[k]
                                && !state.active_nuis.contains(&k)
                                && !tangent_is_held_at_bound(model, &pt, &g_cur, k)
                                && g_cur[k].abs() > 1e-7
                        });
                        if still_ok {
                            final_pt = pt;
                            final_nll = f_cur;
                            final_grad = g_cur;
                        } else {
                            converged_newton = false;
                        }
                    }
                }
            }
        }
    }

    // 3. Automatic Wave 2 preconditioned L-BFGS-B fallback across kinks / bound switches / stalls
    let mut used_fallback = false;
    if !converged_newton {
        used_fallback = true;
        stats.kink_fallbacks += 1;

        let mut fixed: Vec<(String, f64)> =
            Vec::with_capacity(ctx.base_fixed.len() + extra_fixed.len() + 1);
        for (name, val) in ctx.base_fixed {
            if name != poi_name && !extra_fixed.iter().any(|(en, _)| en == name) {
                fixed.push((name.clone(), *val));
            }
        }
        for (name, val) in extra_fixed {
            if name != poi_name {
                fixed.push((name.clone(), *val));
            }
        }
        fixed.push((poi_name.to_string(), next_r));

        let fb_start = if best_f.is_finite() {
            best_pt.as_slice()
        } else {
            state.cur_pt.as_slice()
        };
        let mut res = fit_minimize(model, &fixed, Some(fb_start), ctx.metric)?;
        stats.fallback_evals += res.evaluations;
        if (!res.converged || !res.nll.is_finite()) && fb_start != best.point.as_slice() {
            let alt = fit_minimize(model, &fixed, Some(&best.point), ctx.metric)?;
            stats.fallback_evals += alt.evaluations;
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                res = alt;
            }
        }
        if !res.converged || !res.nll.is_finite() {
            let alt = fit_minimize(model, &fixed, Some(&model.initial), ctx.metric)?;
            stats.fallback_evals += alt.evaluations;
            if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                res = alt;
            }
        }
        final_pt = res.point;
        final_nll = res.nll;
        let converged_fb = res.converged && final_nll.is_finite();
        if converged_fb {
            let (_, g_fb) = model.nll_and_grad(&final_pt);
            final_grad = g_fb;
        } else {
            return Ok(GridSlot {
                nll: final_nll,
                converged: false,
                full_point: final_pt,
                fit_res: None,
            });
        }
    }

    // 4. Update state and decide between cheap 1-HVP tangent refresh vs full exact Hessian refresh
    let pred_shift: f64 = state
        .active_nuis
        .iter()
        .map(|&k| (final_pt[k] - pt_pred[k]).abs())
        .fold(0.0_f64, f64::max);
    let new_bb_sig = bb_regime_signature(model, &final_pt);
    let bb_switched = new_bb_sig != state.bb_sig;
    let new_active: Vec<usize> = (0..n_all)
        .filter(|&k| !fixed_mask[k] && !tangent_is_held_at_bound(model, &final_pt, &final_grad, k))
        .collect();
    let active_changed = new_active != state.active_nuis;

    let old_r = state.cur_r;
    let old_tangent = state.tangent.clone();
    let keep_quad_history = !used_fallback && !crossed_kink && !bb_switched && !active_changed;

    if used_fallback
        || crossed_kink
        || bb_switched
        || active_changed
        || corrector_iters >= 3
        || pred_shift > 0.05
        || state.steps_since_refresh >= 8
        || state.factored_h_tt.is_none()
    {
        let mut refreshed = TangentBranchState::build_at(
            model,
            poi_idx,
            fixed_mask,
            &final_pt,
            &final_grad,
            stats,
        );
        if keep_quad_history {
            refreshed.prev_r = Some(old_r);
            refreshed.prev_tangent = Some(old_tangent);
        }
        *state = refreshed;
    } else {
        state.prev_r = Some(old_r);
        state.prev_tangent = Some(old_tangent);
        state.cur_r = next_r;
        state.cur_pt = final_pt.clone();
        state.bb_sig = new_bb_sig;
        state.steps_since_refresh += 1;
        state.refresh_tangent_only(model, poi_idx, stats);
    }

    Ok(GridSlot {
        nll: final_nll,
        converged: final_nll.is_finite(),
        full_point: final_pt,
        fit_res: None,
    })
}

/// March a 1D scan along `axis_coords` for `poi_idx` (holding `extra_fixed` constant) outward
/// from the anchor point `anchor_pt`, returning `(slots, stats)`.
fn run_1d_tangent_line(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    poi_idx: usize,
    poi_name: &str,
    extra_fixed: &[(String, f64)],
    anchor_pt: &[f64],
    axis_coords: &[f64],
) -> EngineResult<(Vec<GridSlot>, TangentScanStats)> {
    let n = axis_coords.len();
    if n == 0 {
        return Ok((Vec::new(), TangentScanStats::default()));
    }
    let model = ctx.model;
    let n_all = model.names.len();

    // Build full mask of permanently fixed parameters during this 1D line scan
    let mut fixed_mask = vec![false; n_all];
    for &k in &model.constant {
        if k < n_all {
            fixed_mask[k] = true;
        }
    }
    for (name, _) in ctx.base_fixed.iter().chain(extra_fixed.iter()) {
        if let Some(k) = model.names.iter().position(|n| n == name) {
            fixed_mask[k] = true;
        }
    }
    fixed_mask[poi_idx] = true;

    let mut anchor_stats = TangentScanStats::default();
    let (_, anchor_grad) = model.nll_and_grad(anchor_pt);
    let anchor_state = TangentBranchState::build_at(
        model,
        poi_idx,
        &fixed_mask,
        anchor_pt,
        &anchor_grad,
        &mut anchor_stats,
    );

    let r_anchor = anchor_pt[poi_idx];
    let split = axis_coords.partition_point(|&r| r < r_anchor);
    let left_indices: Vec<usize> = (0..split).rev().collect();
    let right_indices: Vec<usize> = (split..n).collect();

    let run_branch = |indices: &[usize],
                      init_state: &TangentBranchState|
     -> EngineResult<(Vec<(usize, GridSlot)>, TangentScanStats)> {
        let mut st = init_state.clone();
        let mut b_stats = TangentScanStats::default();
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let slot = step_tangent_1d(
                ctx,
                best,
                poi_idx,
                poi_name,
                extra_fixed,
                &fixed_mask,
                &mut st,
                axis_coords[idx],
                &mut b_stats,
            )?;
            out.push((idx, slot));
        }
        Ok((out, b_stats))
    };

    let (left_res, right_res) = if !left_indices.is_empty() && !right_indices.is_empty() {
        rayon::join(
            || run_branch(&left_indices, &anchor_state),
            || run_branch(&right_indices, &anchor_state),
        )
    } else {
        (
            run_branch(&left_indices, &anchor_state),
            run_branch(&right_indices, &anchor_state),
        )
    };
    let (left_slots, left_stats) = left_res?;
    let (right_slots, right_stats) = right_res?;

    let mut slots: Vec<Option<GridSlot>> = vec![None; n];
    for (idx, slot) in left_slots.into_iter().chain(right_slots.into_iter()) {
        slots[idx] = Some(slot);
    }
    let mut final_slots: Vec<GridSlot> = slots
        .into_iter()
        .enumerate()
        .map(|(i, s)| {
            s.ok_or_else(|| {
                EngineError::internal(format!("tangent continuation: missing evaluated slot {i}"))
            })
        })
        .collect::<EngineResult<Vec<_>>>()?;

    let mut total_stats = anchor_stats;
    total_stats.merge(&left_stats);
    total_stats.merge(&right_stats);

    // Post-march lower-envelope hysteresis verification (`REV-14` / Q5):
    // 1. Run independent cold probes at both scan edges (from `model.initial`, `best.point`, and
    //    the constraint-centered point when distinct) AND every 8th interior point.
    // 2. Run the Phase-2 unconverged / concave-kink / nuisance-jump detectors from
    //    `run_grid_1d_continuation`.
    // 3. Propagate strictly deeper minima and branch jumps bidirectionally via
    //    `propagate_continuation_waves` so the returned curve is the true lower envelope.
    let any_free = (0..n_all).any(|k| !fixed_mask[k]);
    if any_free && n > 0 {
        let mut line_coords: Vec<Vec<f64>> = Vec::with_capacity(n);
        for &r_val in axis_coords {
            let mut coord = Vec::with_capacity(ctx.poi_names.len());
            for name in ctx.poi_names {
                if name == poi_name {
                    coord.push(r_val);
                } else if let Some((_, v)) = extra_fixed.iter().find(|(en, _)| en == name) {
                    coord.push(*v);
                } else if let Some(k) = model.names.iter().position(|nm| nm == name) {
                    coord.push(anchor_pt[k]);
                } else {
                    coord.push(0.0);
                }
            }
            line_coords.push(coord);
        }

        // Build constraint-centered start (catches anchor-shifted `model.initial` hysteresis).
        let mut center_pt = model.initial.clone();
        for c in &model.constraints {
            if !model.is_constraint_ignored(c.index) && !fixed_mask[c.index] {
                let (lo, hi) = model.bounds[c.index];
                center_pt[c.index] = model.gobs[c.index].clamp(lo, hi);
            }
        }
        for &k in &model.poisson {
            if !model.is_constraint_ignored(k) && !fixed_mask[k] {
                let (lo, hi) = model.bounds[k];
                center_pt[k] = model.gobs[k].clamp(lo, hi);
            }
        }
        let best_differs_init =
            nuisance_linf_distance(&best.point, &model.initial, ctx.poi_indices) > 1e-6;
        let center_is_distinct =
            nuisance_linf_distance(&center_pt, &model.initial, ctx.poi_indices) > 1e-6
                && nuisance_linf_distance(&center_pt, &best.point, ctx.poi_indices) > 1e-6;

        let mut probe_jobs: Vec<(usize, Vec<f64>)> = Vec::new();
        let edge_indices: Vec<usize> = if n == 1 { vec![0] } else { vec![0, n - 1] };
        for &edge in &edge_indices {
            probe_jobs.push((edge, model.initial.clone()));
            if best_differs_init {
                probe_jobs.push((edge, best.point.clone()));
            }
            if center_is_distinct {
                probe_jobs.push((edge, center_pt.clone()));
            }
        }
        // Every 8th interior point catches interior islands that rejoin before either scan edge.
        let mut interior = 8usize;
        while interior + 1 < n {
            probe_jobs.push((interior, model.initial.clone()));
            if center_is_distinct {
                probe_jobs.push((interior, center_pt.clone()));
            }
            interior += 8;
        }

        total_stats.cold_probes += probe_jobs.len();

        let probe_results: Vec<(usize, GridSlot)> = probe_jobs
            .into_par_iter()
            .map(|(idx, start_pt)| -> EngineResult<(usize, GridSlot)> {
                let mut fx: Vec<(String, f64)> =
                    Vec::with_capacity(ctx.base_fixed.len() + ctx.poi_names.len());
                for (name, val) in ctx.base_fixed {
                    if !ctx.poi_names.iter().any(|pn| pn == name) {
                        fx.push((name.clone(), *val));
                    }
                }
                for (name, &val) in ctx.poi_names.iter().zip(&line_coords[idx]) {
                    fx.push((name.clone(), val));
                }
                // Truly cold probe (no anchor Hessian preconditioning or anchor tangent shift)
                let res = fit_minimize(model, &fx, Some(&start_pt), None)?;
                let conv = res.converged && res.nll.is_finite();
                Ok((
                    idx,
                    GridSlot {
                        nll: res.nll,
                        converged: conv,
                        full_point: res.point,
                        fit_res: None,
                    },
                ))
            })
            .collect::<EngineResult<Vec<_>>>()?;

        let mut replaced_mask = vec![false; n];
        let mut initial_tasks: Vec<(usize, usize)> = Vec::new();
        for (idx, cand) in probe_results {
            if is_better_slot(&cand, &final_slots[idx]) {
                let sig = is_significant_slot_improvement(&cand, &final_slots[idx]);
                final_slots[idx] = cand;
                if sig {
                    replaced_mask[idx] = true;
                    if idx > 0 {
                        initial_tasks.push((idx - 1, idx));
                    }
                    if idx + 1 < n {
                        initial_tasks.push((idx + 1, idx));
                    }
                }
            }
        }

        if n > 1 {
            // Phase-2 detector 1: unconverged or non-finite points seeded from neighbors.
            for (i, slot) in final_slots.iter().enumerate() {
                if !slot.converged || !slot.nll.is_finite() {
                    if i > 0 {
                        initial_tasks.push((i, i - 1));
                    }
                    if i + 1 < n {
                        initial_tasks.push((i, i + 1));
                    }
                }
            }

            // Phase-2 detector 2: genuine non-smooth concave NLL kinks or local spikes.
            for i in 1..(n - 1) {
                if final_slots[i - 1].converged
                    && final_slots[i].converged
                    && final_slots[i + 1].converged
                    && final_slots[i - 1].nll.is_finite()
                    && final_slots[i].nll.is_finite()
                    && final_slots[i + 1].nll.is_finite()
                {
                    let x_lo = axis_coords[i - 1];
                    let x_mid = axis_coords[i];
                    let x_hi = axis_coords[i + 1];
                    let span = x_hi - x_lo;
                    if span.abs() > 1e-15 {
                        let t = ((x_mid - x_lo) / span).clamp(0.0, 1.0);
                        let nll_interp =
                            (1.0 - t) * final_slots[i - 1].nll + t * final_slots[i + 1].nll;
                        let excess = final_slots[i].nll - nll_interp;
                        let local_spike = final_slots[i].nll > final_slots[i - 1].nll + 1e-3
                            && final_slots[i].nll > final_slots[i + 1].nll + 1e-3;
                        let step_scale = (final_slots[i].nll - final_slots[i - 1].nll).abs()
                            + (final_slots[i + 1].nll - final_slots[i].nll).abs();
                        if local_spike || (excess > 1e-3 && excess > 0.05 * step_scale) {
                            initial_tasks.push((i, i - 1));
                            initial_tasks.push((i, i + 1));
                        }
                    }
                }
            }

            // Phase-2 detector 3: nuisance parameter branch jumps between adjacent converged points.
            let mut edge_dists: Vec<(usize, f64)> = Vec::with_capacity(n - 1);
            let mut raw_dists: Vec<f64> = Vec::with_capacity(n - 1);
            for i in 0..(n - 1) {
                if final_slots[i].converged
                    && final_slots[i + 1].converged
                    && final_slots[i].nll.is_finite()
                    && final_slots[i + 1].nll.is_finite()
                {
                    let d = nuisance_linf_distance(
                        &final_slots[i].full_point,
                        &final_slots[i + 1].full_point,
                        ctx.poi_indices,
                    );
                    edge_dists.push((i, d));
                    raw_dists.push(d);
                }
            }
            let med_d = median_f64(&mut raw_dists);
            let jump_thresh = (5.0 * med_d).max(0.25);
            for (i, d) in edge_dists {
                if d > jump_thresh {
                    initial_tasks.push((i, i + 1));
                    initial_tasks.push((i + 1, i));
                }
            }

            // Bidirectional parallel wavefront propagation when any probe/jump/kink fired.
            if !initial_tasks.is_empty() {
                let wave_improved = propagate_continuation_waves(
                    ctx,
                    best,
                    &line_coords,
                    &mut final_slots,
                    initial_tasks,
                    |u| {
                        let mut nb = Vec::with_capacity(2);
                        if u > 0 {
                            nb.push(u - 1);
                        }
                        if u + 1 < n {
                            nb.push(u + 1);
                        }
                        nb
                    },
                    n,
                )?;
                for idx in wave_improved {
                    replaced_mask[idx] = true;
                }
            }
        }

        total_stats.envelope_replacements += replaced_mask.iter().filter(|&&b| b).count();
    }
    total_stats.envelope_checked = true;
    total_stats.recompute_means();
    Ok((final_slots, total_stats))
}

/// Predictor-corrector tangent continuation 1D grid scan (`Wave 5 §2`).
fn run_grid_1d_tangent(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    slice_coords: &[Vec<f64>],
) -> EngineResult<(Vec<GridSlot>, TangentScanStats)> {
    let poi_idx = ctx.poi_indices[0];
    let poi_name = &ctx.poi_names[0];
    let axis: Vec<f64> = slice_coords.iter().map(|c| c[0]).collect();
    run_1d_tangent_line(ctx, best, poi_idx, poi_name, &[], &best.point, &axis)
}

/// Predictor-corrector tangent continuation 2D grid scan (`Wave 5 §2`): marches along the outer
/// axis `xs` at `y = best_y` to seed each row, then marches every `ys` row in parallel via `rayon`.
fn run_grid_2d_tangent(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    xs: &[f64],
    ys: &[f64],
) -> EngineResult<(Vec<GridSlot>, TangentScanStats)> {
    let (nx, ny) = (xs.len(), ys.len());
    if nx == 0 || ny == 0 {
        return Ok((Vec::new(), TangentScanStats::default()));
    }
    let poi_x = ctx.poi_indices[0];
    let poi_y = ctx.poi_indices[1];
    let name_x = &ctx.poi_names[0];
    let name_y = &ctx.poi_names[1];

    // Anchor spine along X at y = best_y
    let best_y = best.point[poi_y];
    let spine_fixed = [(name_y.clone(), best_y)];
    let (spine_slots, spine_stats) =
        run_1d_tangent_line(ctx, best, poi_x, name_x, &spine_fixed, &best.point, xs)?;

    // Parallel tangent continuation along Y for each X row
    let row_results: EngineResult<Vec<(Vec<GridSlot>, TangentScanStats)>> = xs
        .par_iter()
        .enumerate()
        .map(|(ix, &x_val)| {
            let row_fixed = [(name_x.clone(), x_val)];
            let anchor_pt = if spine_slots[ix].converged && spine_slots[ix].nll.is_finite() {
                spine_slots[ix].full_point.as_slice()
            } else {
                best.point.as_slice()
            };
            run_1d_tangent_line(ctx, best, poi_y, name_y, &row_fixed, anchor_pt, ys)
        })
        .collect();
    let rows = row_results?;

    let mut all_slots = Vec::with_capacity(nx * ny);
    let mut total_stats = TangentScanStats {
        hessian_refreshes: spine_stats.hessian_refreshes,
        tangent_hvps: spine_stats.tangent_hvps,
        envelope_checked: spine_stats.envelope_checked,
        cold_probes: spine_stats.cold_probes,
        envelope_replacements: spine_stats.envelope_replacements,
        ..TangentScanStats::default()
    };
    for (row_slots, row_stats) in rows {
        all_slots.extend(row_slots);
        total_stats.merge(&row_stats);
    }

    // Cross-row 4-neighbor jump/concavity check so a lower branch discovered on one row
    // propagates smoothly into adjacent rows (`REV-14`).
    if nx > 1 && ny > 0 {
        let all_coords: Vec<Vec<f64>> = xs
            .iter()
            .flat_map(|&x| ys.iter().map(move |&y| vec![x, y]))
            .collect();
        let mut cross_tasks: Vec<(usize, usize)> = Vec::new();
        let mut edge_dists: Vec<(usize, usize, f64)> = Vec::new();
        let mut raw_dists: Vec<f64> = Vec::new();
        for ix in 0..(nx - 1) {
            for iy in 0..ny {
                let u = ix * ny + iy;
                let v = (ix + 1) * ny + iy;
                if all_slots[u].converged
                    && all_slots[v].converged
                    && all_slots[u].nll.is_finite()
                    && all_slots[v].nll.is_finite()
                {
                    let d = nuisance_linf_distance(
                        &all_slots[u].full_point,
                        &all_slots[v].full_point,
                        ctx.poi_indices,
                    );
                    edge_dists.push((u, v, d));
                    raw_dists.push(d);
                } else if all_slots[u].converged && all_slots[u].nll.is_finite() {
                    cross_tasks.push((v, u));
                } else if all_slots[v].converged && all_slots[v].nll.is_finite() {
                    cross_tasks.push((u, v));
                }
            }
        }
        let med_d = median_f64(&mut raw_dists);
        let jump_thresh = (5.0 * med_d).max(0.25);
        for (u, v, d) in edge_dists {
            if d > jump_thresh {
                cross_tasks.push((u, v));
                cross_tasks.push((v, u));
            }
        }
        if !cross_tasks.is_empty() {
            let improved = propagate_continuation_waves(
                ctx,
                best,
                &all_coords,
                &mut all_slots,
                cross_tasks,
                |u| {
                    let ix = u / ny;
                    let iy = u % ny;
                    let mut nb = Vec::with_capacity(4);
                    if ix > 0 {
                        nb.push((ix - 1) * ny + iy);
                    }
                    if ix + 1 < nx {
                        nb.push((ix + 1) * ny + iy);
                    }
                    if iy > 0 {
                        nb.push(ix * ny + (iy - 1));
                    }
                    if iy + 1 < ny {
                        nb.push(ix * ny + (iy + 1));
                    }
                    nb
                },
                nx + ny,
            )?;
            total_stats.envelope_replacements += improved.len();
        }
    }

    total_stats.envelope_checked = true;
    total_stats.recompute_means();
    Ok((all_slots, total_stats))
}

/// `--algo grid`: 1D, 2D, and $N$-D Cartesian profile-likelihood grid scan (using exact
/// second-order predictor-corrector tangent continuation when `opts.tangent_continuation` is
/// enabled, bidirectional warm-started continuation when `opts.continuation` is enabled, or
/// parallel evaluation via `rayon` otherwise).
fn run_grid(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    log: &dyn Fn(&str),
) -> EngineResult<GridOutcome> {
    let k_dim = ctx.poi_indices.len();
    let mut bounds = Vec::with_capacity(k_dim);
    for &k in ctx.poi_indices {
        let (lo, hi) = ctx.model.bounds[k];
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!(
                    "MultiDimFit --algo grid requires finite bounds with lo < hi on POI '{}' (got [{lo}, {hi}])",
                    ctx.model.names[k]
                ),
            ));
        }
        bounds.push((lo, hi));
    }

    let axis_counts: Vec<usize> = if !ctx.opts.grid_points.is_empty() {
        if ctx.opts.grid_points.len() != k_dim {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!(
                    "MultiDimFit --algo grid: grid_points has {} entries but there are {} active POIs",
                    ctx.opts.grid_points.len(),
                    k_dim
                ),
            ));
        }
        if ctx.opts.grid_points.contains(&0) {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                "MultiDimFit --algo grid: every grid_points entry must be >= 1",
            ));
        }
        ctx.opts.grid_points.clone()
    } else {
        let n_total = ctx.opts.points.max(1);
        if k_dim == 1 {
            vec![n_total]
        } else {
            let n_per = (n_total as f64)
                .powf(1.0 / k_dim as f64)
                .ceil()
                .max(1.0) as usize;
            vec![n_per; k_dim]
        }
    };

    let axes: Vec<Vec<f64>> = (0..k_dim)
        .map(|d| {
            grid_axis_coords(
                bounds[d].0,
                bounds[d].1,
                axis_counts[d],
                ctx.opts.align_edges,
                ctx.opts.square_dist_poi_step,
            )
        })
        .collect();

    let total: usize = axis_counts.iter().product();
    let start = ctx.opts.first_point.unwrap_or(0);
    let end = ctx
        .opts
        .last_point
        .map_or(total.saturating_sub(1), |last| last.min(total.saturating_sub(1)));
    let complete = total > 0 && start == 0 && end + 1 == total;

    if total == 0 || start > end {
        return Ok((GridShape { axes, complete: false }, Vec::new(), None, None));
    }

    // Build flat coordinates in lexicographical order (dim 0 outer, dim K-1 inner), matching Combine
    let mut strides = vec![1usize; k_dim];
    for d in (0..k_dim.saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * axis_counts[d + 1];
    }
    let slice_coords: Vec<Vec<f64>> = (start..=end)
        .map(|flat| {
            (0..k_dim)
                .map(|d| axes[d][(flat / strides[d]) % axis_counts[d]])
                .collect()
        })
        .collect();

    let use_tangent_1d = k_dim == 1
        && ctx.opts.tangent_continuation
        && ctx.fast_model.is_none()
        && ctx.opts.track_errors.is_empty();
    let use_tangent_2d = k_dim == 2
        && complete
        && ctx.opts.tangent_continuation
        && ctx.fast_model.is_none()
        && ctx.opts.track_errors.is_empty();
    let use_cont_1d = !use_tangent_1d && k_dim == 1 && ctx.opts.continuation && ctx.fast_model.is_none();
    let use_cont_2d =
        !use_tangent_2d && k_dim == 2 && complete && ctx.opts.continuation && ctx.fast_model.is_none();

    log(&format!(
        "MultiDimFit grid: {}D ({:?}), evaluating {} of {} points{}",
        k_dim,
        axis_counts,
        slice_coords.len(),
        total,
        if use_tangent_1d || use_tangent_2d {
            " (predictor-corrector tangent continuation)"
        } else if use_cont_1d || use_cont_2d {
            " (parallel continuation)"
        } else {
            ""
        }
    ));

    let ndof = ctx.ndof();
    let mut tangent_stats: Option<TangentScanStats> = None;
    let evaluated: Vec<EngineResult<PointOutcome>> = if use_tangent_1d {
        let (slots, stats) = run_grid_1d_tangent(ctx, best, &slice_coords)?;
        log(&format!(
            "  tangent continuation: {} pts, mean {:.2} evals/pt ({} corrector, {} fallback, {} kink fallbacks, {} Hessian refreshes, {} cold probes, {} envelope replacements)",
            stats.points_evaluated,
            stats.mean_evals_per_point,
            stats.corrector_evals,
            stats.fallback_evals,
            stats.kink_fallbacks,
            stats.hessian_refreshes,
            stats.cold_probes,
            stats.envelope_replacements
        ));
        tangent_stats = Some(stats);
        slice_coords
            .into_iter()
            .zip(slots)
            .map(|(coords, slot)| Ok(slot_to_point_outcome(ctx, best, coords, slot, ndof)))
            .collect()
    } else if use_tangent_2d {
        let (slots, stats) = run_grid_2d_tangent(ctx, best, &axes[0], &axes[1])?;
        log(&format!(
            "  2D tangent continuation: {} pts, mean {:.2} evals/pt ({} corrector, {} fallback, {} kink fallbacks, {} Hessian refreshes, {} cold probes, {} envelope replacements)",
            stats.points_evaluated,
            stats.mean_evals_per_point,
            stats.corrector_evals,
            stats.fallback_evals,
            stats.kink_fallbacks,
            stats.hessian_refreshes,
            stats.cold_probes,
            stats.envelope_replacements
        ));
        tangent_stats = Some(stats);
        slice_coords
            .into_iter()
            .zip(slots)
            .map(|(coords, slot)| Ok(slot_to_point_outcome(ctx, best, coords, slot, ndof)))
            .collect()
    } else if use_cont_1d {
        let slots = run_grid_1d_continuation(ctx, best, &slice_coords)?;
        slice_coords
            .into_iter()
            .zip(slots)
            .map(|(coords, slot)| Ok(slot_to_point_outcome(ctx, best, coords, slot, ndof)))
            .collect()
    } else if use_cont_2d {
        let slots = run_grid_2d_continuation(ctx, best, &axes[0], &axes[1])?;
        slice_coords
            .into_iter()
            .zip(slots)
            .map(|(coords, slot)| Ok(slot_to_point_outcome(ctx, best, coords, slot, ndof)))
            .collect()
    } else {
        slice_coords
            .into_par_iter()
            .map(|coords| {
                let slot = eval_grid_slot(ctx, &coords, &best.point, &best.point)?;
                Ok(slot_to_point_outcome(ctx, best, coords, slot, ndof))
            })
            .collect()
    };

    let mut points = Vec::with_capacity(evaluated.len());
    let mut deepest: Option<(f64, Vec<f64>)> = None;
    for item in evaluated {
        let (pt, d) = item?;
        if let Some((dn, dp)) = d {
            update_deepest(&mut deepest, dn, true, &dp);
        }
        points.push(pt);
    }

    Ok((GridShape { axes, complete }, points, deepest, tangent_stats))
}

/// `--algo cross`: exact axis-aligned (`doBox`) and diagonal confidence-region boundary points where
/// $2\Delta\mathrm{NLL} = F^{-1}_{\chi^2_K}(\mathrm{cl})$.
fn run_cross(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    log: &dyn Fn(&str),
) -> EngineResult<PointsOutcome> {
    let k_dim = ctx.poi_indices.len();
    let ndof = ctx.ndof();
    let target_2dnll = chi2_quantile(ctx.opts.cl, ndof)
        .map_err(|e| EngineError::invalid_argument("multi_dim_fit", e))?;
    let target_dnll = 0.5 * target_2dnll;
    let p0: Vec<f64> = ctx.poi_indices.iter().map(|&k| best.point[k]).collect();
    let sigmas: Vec<f64> = ctx
        .poi_indices
        .iter()
        .map(|&k| initial_step_for(ctx.model, best, k))
        .collect();

    log(&format!(
        "MultiDimFit cross: {}D, cl={:.4}, ndof={}, target 2*dNLL={:.4}",
        k_dim, ctx.opts.cl, ndof, target_2dnll
    ));

    // Part A: Axis-aligned profiled extrema (Combine doBox: min/max of each POI with other POIs profiled)
    let axis_jobs: Vec<(usize, f64)> = (0..k_dim)
        .flat_map(|d| [(d, -1.0), (d, 1.0)])
        .collect();
    let axis_results: Vec<EngineResult<PointOutcome>> = axis_jobs
        .into_par_iter()
        .map(|(d, dir)| {
            let k = ctx.poi_indices[d];
            let cross = find_crossing_1d(ctx, best, k, dir, target_dnll, &[])?;
            let coords: Vec<f64> = ctx.poi_indices.iter().map(|&idx| cross.point[idx]).collect();
            let dnll = if cross.nll.is_finite() {
                (cross.nll - best.nll).max(0.0)
            } else {
                f64::NAN
            };
            let q = if cross.hit_bound {
                chi2_pvalue(2.0 * dnll, ndof)
            } else {
                1.0 - ctx.opts.cl
            };
            let pt = make_point_from_eval(
                ctx,
                PointEval {
                    poi_values: coords,
                    nll: cross.nll,
                    best_nll: best.nll,
                    converged: cross.converged,
                    quantile_expected: q,
                    full_point: &cross.point,
                    fit_res: cross.fit_res.as_ref(),
                },
            );
            Ok((pt, cross.deepest))
        })
        .collect();

    // Part B: Optional diagonal rays in every (a, b) pair plane (opt-in via `include_diagonal_rays`;
    // default `false` matches CMS Combine's `1 + 2K` axis-crossing row count — `TOY-19`).
    let diag_results: Vec<EngineResult<PointOutcome>> = if ctx.opts.include_diagonal_rays {
        let mut diag_dirs: Vec<Vec<f64>> = Vec::new();
        for a in 0..k_dim {
            for b in (a + 1)..k_dim {
                for &(sa, sb) in &[(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let mut dir = vec![0.0; k_dim];
                    dir[a] = sa * sigmas[a];
                    dir[b] = sb * sigmas[b];
                    diag_dirs.push(dir);
                }
            }
        }
        diag_dirs
            .into_par_iter()
            .map(|dir| {
                let rc = find_ray_crossing(ctx, best, &p0, &dir, target_dnll)?;
                let dnll = if rc.nll.is_finite() {
                    (rc.nll - best.nll).max(0.0)
                } else {
                    f64::NAN
                };
                let q = if rc.hit_bound {
                    chi2_pvalue(2.0 * dnll, ndof)
                } else {
                    1.0 - ctx.opts.cl
                };
                let pt = make_point_from_eval(
                    ctx,
                    PointEval {
                        poi_values: rc.coords,
                        nll: rc.nll,
                        best_nll: best.nll,
                        converged: rc.converged,
                        quantile_expected: q,
                        full_point: &rc.point,
                        fit_res: rc.fit_res.as_ref(),
                    },
                );
                Ok((pt, rc.deepest))
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut points = Vec::with_capacity(axis_results.len() + diag_results.len());
    let mut deepest: Option<(f64, Vec<f64>)> = None;
    for item in axis_results.into_iter().chain(diag_results) {
        let (pt, d) = item?;
        if let Some((dn, dp)) = d {
            update_deepest(&mut deepest, dn, true, &dp);
        }
        points.push(pt);
    }
    Ok((points, deepest))
}

/// Format a human-readable confidence-level label (e.g. `"68% CL"`, `"95% CL"`).
fn format_cl_label(cl: f64) -> String {
    let pct = cl * 100.0;
    if (cl - CL_1SIGMA).abs() < 5e-3 || (cl - 0.68).abs() < 1e-4 {
        "68% CL".to_string()
    } else if (cl - 0.95).abs() < 1e-4 {
        "95% CL".to_string()
    } else if (pct - pct.round()).abs() < 1e-2 {
        format!("{:.0}% CL", pct.round())
    } else {
        format!("{pct:.1}% CL")
    }
}

/// `--algo contour2d`: smooth 2D confidence contours at requested CLs via radial Brent root-finding +
/// marching squares over a refined 2D profile grid.
fn run_contour2d(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    log: &dyn Fn(&str),
) -> EngineResult<Contour2DOutcome> {
    if ctx.poi_indices.len() != 2 {
        return Err(EngineError::invalid_argument(
            "multi_dim_fit",
            format!(
                "MultiDimFit --algo contour2d requires exactly 2 active POIs, got {} ({:?})",
                ctx.poi_indices.len(),
                ctx.poi_names
            ),
        ));
    }
    let ndof = ctx.ndof();
    let cls: Vec<f64> = if ctx.opts.contour_cls.is_empty() {
        vec![CL_1SIGMA, 0.95]
    } else {
        ctx.opts.contour_cls.clone()
    };
    let mut levels: Vec<(f64, f64, String)> = Vec::with_capacity(cls.len());
    for cl in cls {
        let lvl = chi2_quantile(cl, ndof)
            .map_err(|e| EngineError::invalid_argument("multi_dim_fit", e))?;
        levels.push((cl, lvl, format_cl_label(cl)));
    }
    let max_level = levels
        .iter()
        .map(|&(_, lvl, _)| lvl)
        .fold(0.0_f64, f64::max);

    let (kx, ky) = (ctx.poi_indices[0], ctx.poi_indices[1]);
    let (x0, y0) = (best.point[kx], best.point[ky]);
    let (bx_lo, bx_hi) = ctx.model.bounds[kx];
    let (by_lo, by_hi) = ctx.model.bounds[ky];

    // Step 1: Bounding box via axis-aligned crossings at max_level (doBox)
    let x_lo_c = find_crossing_1d(ctx, best, kx, -1.0, 0.5 * max_level, &[])?;
    let x_hi_c = find_crossing_1d(ctx, best, kx, 1.0, 0.5 * max_level, &[])?;
    let y_lo_c = find_crossing_1d(ctx, best, ky, -1.0, 0.5 * max_level, &[])?;
    let y_hi_c = find_crossing_1d(ctx, best, ky, 1.0, 0.5 * max_level, &[])?;

    let mut deepest: Option<(f64, Vec<f64>)> = None;
    for c in [&x_lo_c, &x_hi_c, &y_lo_c, &y_hi_c] {
        if let Some((dn, dp)) = &c.deepest {
            update_deepest(&mut deepest, *dn, true, dp);
        }
    }

    let x_span = (x_hi_c.value - x_lo_c.value).abs().max(initial_step_for(ctx.model, best, kx));
    let y_span = (y_hi_c.value - y_lo_c.value).abs().max(initial_step_for(ctx.model, best, ky));
    let gx_lo = (x_lo_c.value - 0.25 * x_span).max(bx_lo);
    let gx_hi = (x_hi_c.value + 0.25 * x_span).min(bx_hi);
    let gy_lo = (y_lo_c.value - 0.25 * y_span).max(by_lo);
    let gy_hi = (y_hi_c.value + 0.25 * y_span).min(by_hi);

    // Step 2: Refined 2D profile grid (evaluated in parallel via rayon)
    let ng = ctx.opts.contour_grid_points.unwrap_or_else(|| {
        let from_pts = (ctx.opts.points as f64).sqrt().ceil() as usize;
        from_pts.max(21)
    });
    let xs = grid_axis_coords(gx_lo, gx_hi, ng, true, false);
    let ys = grid_axis_coords(gy_lo, gy_hi, ng, true, false);

    log(&format!(
        "MultiDimFit contour2d: {}x{} refined grid over [{:.3}, {:.3}] x [{:.3}, {:.3}]",
        ng, ng, gx_lo, gx_hi, gy_lo, gy_hi
    ));

    let grid_coords: Vec<(f64, f64)> = xs
        .iter()
        .flat_map(|&x| ys.iter().map(move |&y| (x, y)))
        .collect();

    let mut slots: Vec<GridSlot> = if ctx.opts.continuation && ctx.fast_model.is_none() {
        run_grid_2d_continuation(ctx, best, &xs, &ys)?
    } else {
        grid_coords
            .par_iter()
            .map(|&(x, y)| eval_grid_slot(ctx, &[x, y], &best.point, &best.point))
            .collect::<EngineResult<Vec<_>>>()?
    };

    // TOY-18: retry non-converged (`NaN`) cells from converged neighbors (up to 2 waves) before
    // running marching squares, then count and warn on any remaining NaN cells.
    if ctx.fast_model.is_none() {
        for _wave in 0..2 {
            let failed_indices: Vec<usize> = slots
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.converged || !s.nll.is_finite())
                .map(|(idx, _)| idx)
                .collect();
            if failed_indices.is_empty() {
                break;
            }
            let mut improved_any = false;
            for idx in failed_indices {
                let ix = idx / ng;
                let iy = idx % ng;
                let (x, y) = (xs[ix], ys[iy]);
                let mut nbr_candidates: Vec<(f64, Vec<f64>)> = Vec::new();
                for (dx, dy) in [
                    (-1isize, 0isize),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                    (-1, -1),
                    (-1, 1),
                    (1, -1),
                    (1, 1),
                ] {
                    let nx = ix as isize + dx;
                    let ny = iy as isize + dy;
                    if nx >= 0 && nx < ng as isize && ny >= 0 && ny < ng as isize {
                        let nidx = (nx as usize) * ng + (ny as usize);
                        let ns = &slots[nidx];
                        if ns.converged && ns.nll.is_finite() {
                            nbr_candidates.push((ns.nll, ns.full_point.clone()));
                        }
                    }
                }
                nbr_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
                for (_, start_pt) in nbr_candidates.into_iter().take(2) {
                    if let Ok(cand) = eval_grid_slot(ctx, &[x, y], &start_pt, &best.point) {
                        if is_better_slot(&cand, &slots[idx]) {
                            slots[idx] = cand;
                            improved_any = true;
                            if slots[idx].converged && slots[idx].nll.is_finite() {
                                break;
                            }
                        }
                    }
                }
            }
            if !improved_any {
                break;
            }
        }
    }

    let mut points = Vec::with_capacity(slots.len());
    // Marching squares expects row-major z[j * nx + i] (y outer, x inner)
    let mut z_row_major = vec![f64::NAN; ng * ng];
    for (idx, ((x, y), slot)) in grid_coords.into_iter().zip(slots).enumerate() {
        let (pt, d) = slot_to_point_outcome(ctx, best, vec![x, y], slot, ndof);
        if let Some((dn, dp)) = d {
            update_deepest(&mut deepest, dn, true, &dp);
        }
        let ix = idx / ng;
        let iy = idx % ng;
        if pt.converged && pt.delta_nll.is_finite() {
            z_row_major[iy * ng + ix] = 2.0 * pt.delta_nll;
        }
        points.push(pt);
    }

    let nan_cells = count_nan_grid_cells(&z_row_major);
    let mut contour_warnings = Vec::new();
    if nan_cells > 0 {
        let msg = format!(
            "contour2d: {nan_cells} of {} grid cell(s) failed to converge after neighbor retries and were skipped in marching squares",
            ng * ng
        );
        log(&format!("WARNING: {msg}"));
        contour_warnings.push(msg);
    }

    // Step 3: Exact radial Brent root-finding + marching-squares contour extraction per level
    let n_rays = ctx.opts.contour_radial_rays.max(8);
    let sx = (0.5 * x_span).max(1e-6);
    let sy = (0.5 * y_span).max(1e-6);
    let p0 = [x0, y0];

    let mut contour_levels = Vec::with_capacity(levels.len());
    for (cl, level, label) in levels {
        let ms_loops = extract_contours_from_grid(&xs, &ys, &z_row_major, level);
        let ray_results: Vec<EngineResult<RayCrossing>> = (0..n_rays)
            .into_par_iter()
            .map(|m| {
                let theta = 2.0 * std::f64::consts::PI * (m as f64) / (n_rays as f64);
                let dir = [sx * theta.cos(), sy * theta.sin()];
                find_ray_crossing(ctx, best, &p0, &dir, 0.5 * level)
            })
            .collect();

        let mut radial_points = Vec::with_capacity(n_rays);
        let mut all_rays_interior = true;
        for rr in ray_results {
            let rc = rr?;
            if let Some((dn, dp)) = &rc.deepest {
                update_deepest(&mut deepest, *dn, true, dp);
            }
            if rc.hit_bound || !rc.converged || rc.t <= 1e-12 {
                all_rays_interior = false;
            }
            if rc.converged && rc.t > 1e-12 && !rc.hit_bound {
                radial_points.push((rc.coords[0], rc.coords[1]));
            }
        }

        // For a single closed interior star-shaped contour, use the exact radial-root-found closed loop
        // (machine-accurate to < 1e-6 on smooth ellipses!); for multi-island, non-convex, or boundary-clipped
        // contours, keep the marching-squares polylines so topology and boundary intersections stay exact!
        let ms_single_closed = ms_loops.len() == 1
            && ms_loops[0].len() >= 4
            && ms_loops[0].last().copied().is_some_and(|last| {
                let first = ms_loops[0][0];
                (first.0 - last.0).hypot(first.1 - last.1) <= 1e-6 * x_span.hypot(y_span)
            });

        let loops = if all_rays_interior && ms_single_closed && radial_points.len() == n_rays {
            let mut closed = radial_points.clone();
            closed.push(radial_points[0]);
            vec![closed]
        } else if !ms_loops.is_empty() {
            ms_loops
        } else if radial_points.len() >= 3 {
            let mut closed = radial_points.clone();
            closed.push(radial_points[0]);
            vec![closed]
        } else {
            Vec::new()
        };

        contour_levels.push(Contour2DLevel {
            cl,
            level,
            label,
            loops,
            radial_points,
        });
    }

    Ok((
        GridShape {
            axes: vec![xs, ys],
            complete: true,
        },
        contour_levels,
        points,
        deepest,
        nan_cells,
        contour_warnings,
    ))
}

/// `--algo random`: deterministic seeded uniform or Latin Hypercube sampling inside the $K$-D POI box,
/// parallelized via `rayon`.
fn run_random(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    log: &dyn Fn(&str),
) -> EngineResult<PointsOutcome> {
    let k_dim = ctx.poi_indices.len();
    let mut bounds = Vec::with_capacity(k_dim);
    for &k in ctx.poi_indices {
        let (lo, hi) = ctx.model.bounds[k];
        if !lo.is_finite() || !hi.is_finite() || hi <= lo {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!(
                    "MultiDimFit --algo random requires finite bounds with lo < hi on POI '{}' (got [{lo}, {hi}])",
                    ctx.model.names[k]
                ),
            ));
        }
        bounds.push((lo, hi));
    }

    let n_pts = ctx.opts.points;
    let mut rng = Rng::new(ctx.opts.seed);
    let coords_list: Vec<Vec<f64>> = if ctx.opts.latin_hypercube && n_pts > 0 {
        let perms: Vec<Vec<usize>> = (0..k_dim)
            .map(|_| {
                let mut p: Vec<usize> = (0..n_pts).collect();
                // Fisher-Yates shuffle
                for i in (1..n_pts).rev() {
                    let j = (rng.uniform() * (i + 1) as f64).floor() as usize;
                    p.swap(i, j.min(i));
                }
                p
            })
            .collect();
        (0..n_pts)
            .map(|i| {
                bounds
                    .iter()
                    .zip(&perms)
                    .map(|(&(lo, hi), perm)| {
                        let u = (perm[i] as f64 + rng.uniform()) / n_pts as f64;
                        lo + u * (hi - lo)
                    })
                    .collect()
            })
            .collect()
    } else {
        (0..n_pts)
            .map(|_| {
                bounds
                    .iter()
                    .map(|&(lo, hi)| lo + rng.uniform() * (hi - lo))
                    .collect()
            })
            .collect()
    };

    log(&format!(
        "MultiDimFit random: {} {} points in {}D (seed={})",
        n_pts,
        if ctx.opts.latin_hypercube {
            "Latin-hypercube"
        } else {
            "uniform"
        },
        k_dim,
        ctx.opts.seed
    ));

    let ndof = ctx.ndof();
    let evaluated: Vec<EngineResult<PointOutcome>> = coords_list
        .into_par_iter()
        .map(|coords| {
            let fx: Vec<(String, f64)> = ctx
                .poi_names
                .iter()
                .cloned()
                .zip(coords.iter().copied())
                .collect();
            let (nll, conv, full_pt, fr) = ctx.eval_fixed(&fx, &best.point, &best.point)?;
            let dnll = if nll.is_finite() {
                (nll - best.nll).max(0.0)
            } else {
                f64::NAN
            };
            let q = if conv {
                chi2_pvalue(2.0 * dnll, ndof)
            } else {
                0.0
            };
            let pt = make_point_from_eval(
                ctx,
                PointEval {
                    poi_values: coords,
                    nll,
                    best_nll: best.nll,
                    converged: conv,
                    quantile_expected: q,
                    full_point: &full_pt,
                    fit_res: fr.as_ref(),
                },
            );
            let deep = if conv && nll.is_finite() {
                Some((nll, full_pt))
            } else {
                None
            };
            Ok((pt, deep))
        })
        .collect();

    let mut points = Vec::with_capacity(evaluated.len());
    let mut deepest: DeepestCandidate = None;
    for item in evaluated {
        let (pt, d) = item?;
        if let Some((dn, dp)) = d {
            update_deepest(&mut deepest, dn, true, &dp);
        }
        points.push(pt);
    }
    Ok((points, deepest))
}

/// Evaluate one fixed-point specification (used by both `Fixed` and `FromFile`).
fn eval_fixed_spec(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    spec: &[(String, f64)],
) -> EngineResult<PointOutcome> {
    let mut fx: Vec<(String, f64)> = Vec::new();
    for (name, val) in spec {
        if !ctx.model.names.iter().any(|n| n == name) {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!("MultiDimFit fixed point: unknown parameter '{name}'"),
            ));
        }
        if !val.is_finite() {
            return Err(EngineError::invalid_argument(
                "multi_dim_fit",
                format!("MultiDimFit fixed point: non-finite value {val} for '{name}'"),
            ));
        }
        fx.push((name.clone(), *val));
    }
    // Ensure every active POI is fixed (falling back to model.initial[k] when omitted, matching Combine)
    for (&k, name) in ctx.poi_indices.iter().zip(ctx.poi_names.iter()) {
        if !fx.iter().any(|(n, _)| n == name) {
            fx.push((name.clone(), ctx.model.initial[k]));
        }
    }

    let (nll, conv, full_pt, fr) = ctx.eval_fixed(&fx, &best.point, &best.point)?;
    let coords: Vec<f64> = ctx.poi_indices.iter().map(|&k| full_pt[k]).collect();
    let dnll = if nll.is_finite() {
        (nll - best.nll).max(0.0)
    } else {
        f64::NAN
    };
    let q = if conv {
        chi2_pvalue(2.0 * dnll, ctx.ndof())
    } else {
        0.0
    };
    let pt = make_point_from_eval(
        ctx,
        PointEval {
            poi_values: coords,
            nll,
            best_nll: best.nll,
            converged: conv,
            quantile_expected: q,
            full_point: &full_pt,
            fit_res: fr.as_ref(),
        },
    );
    let deep = if conv && nll.is_finite() {
        Some((nll, full_pt))
    } else {
        None
    };
    Ok((pt, deep))
}

/// `--algo fixed`: evaluate profiled $2\Delta\mathrm{NLL}$ and $\chi^2_K$ $p$-value at `fixed_point`.
fn run_fixed(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    fixed_point: &[(String, f64)],
) -> EngineResult<PointOutcome> {
    eval_fixed_spec(ctx, best, fixed_point)
}

/// `--fromfile`: parallel evaluation across an arbitrary list of fixed POI points.
fn run_from_file(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    rows: &[Vec<(String, f64)>],
) -> EngineResult<PointsOutcome> {
    let evaluated: Vec<EngineResult<PointOutcome>> = rows
        .par_iter()
        .map(|spec| eval_fixed_spec(ctx, best, spec))
        .collect();

    let mut points = Vec::with_capacity(evaluated.len());
    let mut deepest: DeepestCandidate = None;
    for item in evaluated {
        let (pt, d) = item?;
        if let Some((dn, dp)) = d {
            update_deepest(&mut deepest, dn, true, &dp);
        }
        points.push(pt);
    }
    Ok((points, deepest))
}

/// `--algo impact`: compute 68% profile-likelihood interval of `nuis_name` and refit all active POIs at
/// its lower and upper endpoints (`quantileExpected = +0.32`).
///
/// On the first pass (`probe_pois == true`), also probes active POIs across their finite bounds so
/// two-minimum likelihoods (e.g. `REV-STAT-04` / `EXT-43.11`) discover the deeper global minimum
/// and recompute impacts from it with a warning instead of staying at a stale local minimum.
fn run_impact(
    ctx: &EvalContext<'_>,
    best: &FitResult,
    nuis_name: &str,
    probe_pois: bool,
    log: &dyn Fn(&str),
) -> EngineResult<ImpactOutcome> {
    let nuis_idx = ctx
        .model
        .names
        .iter()
        .position(|n| n == nuis_name)
        .ok_or_else(|| {
            EngineError::invalid_argument(
                "multi_dim_fit",
                format!("MultiDimFit --algo impact: unknown parameter '{nuis_name}'"),
            )
        })?;
    if ctx.model.constant.contains(&nuis_idx) {
        return Err(EngineError::invalid_argument(
            "multi_dim_fit",
            format!("MultiDimFit --algo impact: parameter '{nuis_name}' is constant/frozen"),
        ));
    }

    let mut deepest: DeepestCandidate = None;
    if probe_pois && !ctx.opts.skip_initial_fit && !ctx.opts.fast_scan {
        for &poi_k in ctx.poi_indices {
            let (lo_b, hi_b) = ctx.model.bounds[poi_k];
            if !(lo_b.is_finite() && hi_b.is_finite() && hi_b > lo_b) {
                continue;
            }
            let span = hi_b - lo_b;
            let best_v = best.point[poi_k];
            let mut candidates: Vec<f64> = Vec::new();
            // Cheap 17-point slice to spot any lower-NLL or secondary-minimum region along this POI
            let mut slice_vals = [0.0_f64; 17];
            let mut slice_nlls = [f64::INFINITY; 17];
            let mut probe_pt = best.point.clone();
            for i in 0..17 {
                let v = lo_b + span * (i as f64 / 16.0);
                slice_vals[i] = v;
                probe_pt[poi_k] = v;
                slice_nlls[i] = ctx.model.nll(&probe_pt);
            }
            for i in 0..17 {
                let nll_i = slice_nlls[i];
                if !nll_i.is_finite() {
                    continue;
                }
                let is_lower = nll_i < best.nll - DEEPER_MIN_TOL;
                let is_local_min = i > 0
                    && i + 1 < 17
                    && slice_nlls[i - 1].is_finite()
                    && slice_nlls[i + 1].is_finite()
                    && nll_i < slice_nlls[i - 1]
                    && nll_i < slice_nlls[i + 1];
                if is_lower || is_local_min {
                    let v = slice_vals[i];
                    if (v - best_v).abs() > 0.10 * span
                        && candidates.iter().all(|&c| (c - v).abs() > 0.08 * span)
                    {
                        candidates.push(v);
                    }
                }
            }
            for frac in [0.2, 0.5, 0.8] {
                let v = lo_b + frac * span;
                if (v - best_v).abs() > 0.12 * span
                    && candidates.iter().all(|&c| (c - v).abs() > 0.08 * span)
                {
                    candidates.push(v);
                }
            }
            for r_try in candidates.into_iter().take(4) {
                let mut start = best.point.clone();
                start[poi_k] = r_try;
                if let Ok(alt) = fit_with(
                    ctx.model,
                    ctx.base_fixed,
                    Some(&start),
                    ctx.opts.tolerance,
                    ctx.opts.max_newton,
                    &crate::quiet,
                ) {
                    if alt.nll.is_finite() && alt.nll < best.nll - DEEPER_MIN_TOL {
                        update_deepest(&mut deepest, alt.nll, alt.converged, &alt.point);
                    }
                }
            }
        }
        if let Some((dn, _)) = deepest {
            if dn < best.nll - DEEPER_MIN_TOL {
                // MultiDimFit's outer pass loop will polish this deeper global minimum, emit the
                // deeper-minimum warning, and re-run `run_impact` from the true global minimum.
                return Ok((
                    ImpactEntry {
                        nuisance: nuis_name.to_string(),
                        nuisance_fit: [best.point[nuis_idx]; 3],
                        poi_impacts: Vec::new(),
                    },
                    Vec::new(),
                    deepest,
                ));
            }
        }
    }

    let level_68 = ctx.opts.effective_delta_nll_68();
    let lo = find_crossing_1d(ctx, best, nuis_idx, -1.0, level_68, &[])?;
    let hi = find_crossing_1d(ctx, best, nuis_idx, 1.0, level_68, &[])?;

    if let Some((dn, dp)) = &lo.deepest {
        update_deepest(&mut deepest, *dn, true, dp);
    }
    if let Some((dn, dp)) = &hi.deepest {
        update_deepest(&mut deepest, *dn, true, dp);
    }

    let nuis_best = best.point[nuis_idx];
    let pois_lo: Vec<f64> = ctx.poi_indices.iter().map(|&k| lo.point[k]).collect();
    let pois_hi: Vec<f64> = ctx.poi_indices.iter().map(|&k| hi.point[k]).collect();

    let pt_lo = make_point_from_eval(
        ctx,
        PointEval {
            poi_values: pois_lo.clone(),
            nll: lo.nll,
            best_nll: best.nll,
            converged: lo.converged,
            quantile_expected: 0.32,
            full_point: &lo.point,
            fit_res: lo.fit_res.as_ref(),
        },
    );
    let pt_hi = make_point_from_eval(
        ctx,
        PointEval {
            poi_values: pois_hi.clone(),
            nll: hi.nll,
            best_nll: best.nll,
            converged: hi.converged,
            quantile_expected: 0.32,
            full_point: &hi.point,
            fit_res: hi.fit_res.as_ref(),
        },
    );

    let poi_impacts: Vec<PoiImpact> = ctx
        .poi_indices
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            let best_v = best.point[k];
            let at_lo = pois_lo[i];
            let at_hi = pois_hi[i];
            let shift_lo = at_lo - best_v;
            let shift_hi = at_hi - best_v;
            PoiImpact {
                poi: ctx.model.names[k].clone(),
                best: best_v,
                at_lo,
                at_hi,
                shift_lo,
                shift_hi,
                impact: shift_lo.abs().max(shift_hi.abs()),
            }
        })
        .collect();

    log(&format!(
        "  impact of {} ({:+.4} [{:+.4}, {:+.4}]): {}",
        nuis_name,
        nuis_best,
        lo.value,
        hi.value,
        poi_impacts
            .iter()
            .map(|p| format!("d{}={:+.4}/{:+.4}", p.poi, p.shift_lo, p.shift_hi))
            .collect::<Vec<_>>()
            .join(", ")
    ));

    Ok((
        ImpactEntry {
            nuisance: nuis_name.to_string(),
            nuisance_fit: [lo.value, nuis_best, hi.value],
            poi_impacts,
        },
        vec![pt_lo, pt_hi],
        deepest,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_quantiles_and_pvalues_match_exact_values() {
        // 1D 68.00% CL (Combine) vs 1-sigma (68.27%) vs 95%
        assert!((0.5 * chi2_quantile(0.68, 1).unwrap() - DELTA_NLL_68_COMBINE).abs() < 1e-10);
        assert!((0.5 * chi2_quantile(CL_1SIGMA, 1).unwrap() - 0.5).abs() < 1e-10);
        assert!((0.5 * chi2_quantile(0.95, 1).unwrap() - DELTA_NLL_95_1D).abs() < 1e-10);

        // 2D 68.27% CL (2.2957) & 95% CL (5.9915)
        assert!((chi2_quantile(CL_1SIGMA, 2).unwrap() - TWO_DELTA_NLL_2D_68).abs() < 1e-10);
        assert!((chi2_quantile(0.95, 2).unwrap() - TWO_DELTA_NLL_2D_95).abs() < 1e-10);

        // Round-trip chi2_pvalue(chi2_quantile(cl, k), k) == 1 - cl for k = 1, 2, 3, 5
        for k in [1, 2, 3, 5] {
            for cl in [0.68, CL_1SIGMA, 0.90, 0.95, 0.99] {
                let q = chi2_quantile(cl, k).unwrap();
                let p = chi2_pvalue(q, k);
                assert!(
                    (p - (1.0 - cl)).abs() < 1e-10,
                    "k={k}, cl={cl}: q={q}, p={p}"
                );
            }
        }
    }

    #[test]
    fn parse_points_csv_handles_comments_whitespace_and_errors() {
        let csv = "\
# 2-POI test scan points
r_ggH, r_VBF

1.0, 1.0
0.5, 1.5
# another comment
0.0, 2.0
";
        let pts = parse_points_csv(csv).unwrap();
        assert_eq!(pts.len(), 3);
        assert_eq!(pts[0], vec![("r_ggH".into(), 1.0), ("r_VBF".into(), 1.0)]);
        assert_eq!(pts[1], vec![("r_ggH".into(), 0.5), ("r_VBF".into(), 1.5)]);
        assert_eq!(pts[2], vec![("r_ggH".into(), 0.0), ("r_VBF".into(), 2.0)]);

        assert!(parse_points_csv("").is_err());
        assert!(parse_points_csv("r1,r2\n1.0\n").is_err());
        assert!(parse_points_csv("r1,r2\n1.0,nan\n").is_err());
        assert!(parse_points_csv("r1,r1\n1.0,2.0\n").is_err());
    }

    #[test]
    fn marching_squares_recovers_circle() {
        let n = 41;
        let xs: Vec<f64> = (0..n).map(|i| -2.0 + 4.0 * i as f64 / (n - 1) as f64).collect();
        let ys = xs.clone();
        let mut z = vec![0.0; n * n];
        for j in 0..n {
            for i in 0..n {
                z[j * n + i] = xs[i] * xs[i] + ys[j] * ys[j];
            }
        }
        let loops = extract_contours_from_grid(&xs, &ys, &z, 1.0);
        assert_eq!(loops.len(), 1);
        assert!(loops[0].len() > 20);
        for &(x, y) in &loops[0] {
            let r = (x * x + y * y).sqrt();
            assert!((r - 1.0).abs() < 0.01, "expected unit circle, got r={r}");
        }
    }
}
