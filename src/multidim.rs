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

mod best_fit;
mod chi2;
mod contour;
mod contour_lines;
mod crossing;
mod envelope;
mod evaluate;
mod grid;
mod intervals;
mod options;
mod points;
mod result;
mod tangent;

use crate::error::{EngineError, EngineResult};
use crate::fit::Metric;
use crate::model::Model;

pub use chi2::{
    chi2_pvalue, chi2_quantile, CL_1SIGMA, DELTA_NLL_1SIGMA, DELTA_NLL_68_COMBINE, DELTA_NLL_95_1D,
    TWO_DELTA_NLL_2D_68, TWO_DELTA_NLL_2D_95,
};
pub use contour_lines::{count_nan_grid_cells, extract_contours_from_grid};
pub use options::{MultiDimAlgo, MultiDimOptions};
pub use points::parse_points_csv;
pub use result::{
    Contour2DLevel, GridShape, ImpactEntry, MultiDimPoint, MultiDimResult, PoiImpact,
    SinglesInterval, TangentScanResult, TangentScanStats,
};

use best_fit::{fit_from, global_fit, with_frozen_bins};
use evaluate::{best_row, invalid, Findings, Scan};

/// Relative NLL improvement threshold beyond which a scanned point triggers a deeper-minimum update.
const DEEPER_MIN_TOL: f64 = 1e-5;
/// How often an algorithm starts again because it found a deeper minimum (`TOY-13`).
const MAX_PASSES: usize = 5;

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
    let (result, stats) = multi_dim_fit_inner(model, &tan_opts, log).map_err(String::from)?;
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
    validate(model, opts)?;
    let pois = active_pois(model, &opts.parameters)?;
    let poi_names: Vec<String> = pois.iter().map(|&k| model.names[k].clone()).collect();
    let others = model.pois.iter().filter(|k| !pois.contains(k));
    let (held, n_other_floating_pois) = if opts.float_other_pois {
        let floating = others.filter(|k| !model.constant.contains(k));
        (Vec::new(), floating.count())
    } else {
        let held = others.map(|&k| (model.names[k].clone(), model.initial[k]));
        (held.collect(), 0)
    };

    let ndof = pois.len() + n_other_floating_pois;
    let nll0 = model.nll_prefit(&model.initial);
    let mut model = model.clone();
    let mut warnings = Vec::new();
    let mut best = global_fit(&mut model, &pois, &held, opts, &mut warnings, log)?;
    let frozen = opts.fast_scan.then(|| with_frozen_bins(&model, &best));

    let mut improvement = 0.0;
    for pass in 0..MAX_PASSES {
        let metric = match frozen {
            Some(_) => None,
            None => Metric::from_model(&model, &best.point, &held),
        };
        let scan = Scan {
            model: &model,
            frozen: frozen.as_ref(),
            pois: &pois,
            poi_names: &poi_names,
            held: &held,
            ndof,
            metric: metric.as_ref(),
            best: &best,
            opts,
        };
        let mut found = run(&scan, pass == 0, log)?;
        let deeper = found.deeper.take();
        if let Some(deeper) = deeper.filter(|_| !opts.preserve_initial_reference) {
            let before = best.nll;
            let polished = if opts.skip_initial_fit || opts.fast_scan {
                None
            } else {
                fit_from(&model, &held, Some(&deeper.point), opts).ok()
            };
            match polished.filter(|fit| fit.nll <= deeper.nll) {
                Some(fit) => best = fit,
                None => {
                    best.nll = deeper.nll;
                    best.point = deeper.point;
                }
            }
            improvement = before - best.nll;
            let message = format!(
                "deeper minimum found during {} scan (NLL {:.6} vs initial {before:.6}, improvement {improvement:.6}); updated global minimum and re-zeroed delta_nll",
                opts.algo.name(),
                best.nll
            );
            log(&format!("WARNING: {message}"));
            warnings.push(message);
            // the rows of a scan only need a new reference; intervals and contours have to be found again
            if !is_plain_scan(&opts.algo) {
                continue;
            }
            for row in found.rows.iter_mut().filter(|row| row.nll.is_finite()) {
                row.delta_nll = row.nll - best.nll;
                if row.converged {
                    row.quantile_expected = chi2_pvalue(2.0 * row.delta_nll, ndof);
                }
            }
        }

        warnings.append(&mut found.warnings);
        if let Some(message) = below_minimum(&found.rows) {
            log(&format!("WARNING: {message}"));
            warnings.push(message);
        }
        let best_poi_values: Vec<f64> = pois.iter().map(|&k| best.point[k]).collect();
        let first_row = best_row(&model, &best, best_poi_values.clone(), opts);
        found.rows.insert(0, first_row);
        let result = MultiDimResult {
            algo: opts.algo.clone(),
            nll0,
            best_nll: best.nll,
            best_poi_values,
            best_fit: best,
            poi_names,
            n_other_floating_pois,
            points: found.rows,
            singles_intervals: found.intervals,
            contours: found.contours,
            impact: found.impact,
            grid: found.grid,
            contour_nan_cells: found.contour_nan_cells,
            warnings,
        };
        return Ok((result, found.tangent));
    }
    Err(EngineError::non_convergence(
        "multi_dim_fit",
        format!(
            "multi_dim_fit ({}): global minimum failed to stabilize after {MAX_PASSES} passes (latest NLL {:.6}, improvement {improvement:.6}); refusing to return stale derived results",
            opts.algo.name(),
            best.nll
        ),
    ))
}

/// Whether the results of an algorithm are only fits at points that do not depend on the best fit.
fn is_plain_scan(algo: &MultiDimAlgo) -> bool {
    use MultiDimAlgo::{Fixed, FromFile, Grid, Random};
    matches!(algo, Grid | Random | Fixed | FromFile(_))
}

fn run(scan: &Scan, first_pass: bool, log: &dyn Fn(&str)) -> EngineResult<Findings> {
    match &scan.opts.algo {
        MultiDimAlgo::None => Ok(Findings::default()),
        MultiDimAlgo::Singles | MultiDimAlgo::Mus => intervals::run_singles(scan, log),
        MultiDimAlgo::Cross => intervals::run_cross(scan, log),
        MultiDimAlgo::Impact(nuisance) => intervals::run_impact(scan, nuisance, first_pass, log),
        MultiDimAlgo::Grid => grid::run_grid(scan, log),
        MultiDimAlgo::Contour2D => contour::run_contour2d(scan, log),
        MultiDimAlgo::Random => points::run_random(scan, log),
        MultiDimAlgo::Fixed => {
            points::run_given(scan, std::slice::from_ref(&scan.opts.fixed_point))
        }
        MultiDimAlgo::FromFile(points) => points::run_given(scan, points),
    }
}

fn validate(model: &Model, opts: &MultiDimOptions) -> EngineResult<()> {
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(invalid(format!(
            "tolerance must be finite and > 0, got {}",
            opts.tolerance
        )));
    }
    if let Some(rise) = opts.delta_nll {
        if !(rise > 0.0 && rise.is_finite()) {
            return Err(invalid(format!(
                "delta_nll must be finite and > 0, got {rise}"
            )));
        }
    }
    if opts.algo == MultiDimAlgo::Cross && !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(invalid(format!("cl must lie in (0, 1), got {}", opts.cl)));
    }
    let is_unknown = |name: &&String| !model.names.contains(name) && model.bb_index(name).is_none();
    let mut tracked = opts.track_parameters.iter().chain(&opts.track_errors);
    match tracked.find(is_unknown) {
        Some(name) => Err(invalid(format!("unknown tracked parameter '{name}'"))),
        None => Ok(()),
    }
}

/// The parameters to scan: `parameters`, or without any all parameters of interest.
fn active_pois(model: &Model, parameters: &[String]) -> EngineResult<Vec<usize>> {
    if parameters.is_empty() {
        if model.pois.is_empty() {
            return Err(invalid("model has no active POIs"));
        }
        return Ok(model.pois.clone());
    }
    let mut pois = Vec::with_capacity(parameters.len());
    for name in parameters {
        let known = model.names.iter().position(|n| n == name);
        let k = known.ok_or_else(|| invalid(format!("unknown parameter '{name}'")))?;
        if !pois.contains(&k) {
            pois.push(k);
        }
    }
    Ok(pois)
}

/// A warning if fits of a scan are below the best fit (`EXT-15`).
fn below_minimum(rows: &[MultiDimPoint]) -> Option<String> {
    let below: Vec<f64> = rows
        .iter()
        .map(|row| row.delta_nll)
        .filter(|&rise| rise < -DEEPER_MIN_TOL)
        .collect();
    let deepest = below.iter().copied().reduce(f64::min)?;
    Some(format!(
        "{} scan point(s) dropped below the reported global minimum (min delta_nll = {deepest:.6}); best fit may not be global",
        below.len()
    ))
}
