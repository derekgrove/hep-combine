//! What a multi-dimensional fit does, and its settings.

use super::chi2::{CL_1SIGMA, DELTA_NLL_1SIGMA, DELTA_NLL_68_COMBINE};
#[allow(unused_imports)] // named by the documentation
use crate::fit::fit_with;

/// Algorithm executed by [`multi_dim_fit`](super::multi_dim_fit).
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

/// Configuration for [`multi_dim_fit`](super::multi_dim_fit).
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
        self.delta_nll
            .unwrap_or(if self.robust_fit || self.combine_exact_68 {
                DELTA_NLL_68_COMBINE
            } else {
                DELTA_NLL_1SIGMA
            })
    }
}
