//! `MultiDimFit` CLI handlers across binned ([`Model`]), parametric
//! ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`]) models.

use hep_root::write::{Column, Tree};
use rayon::prelude::*;

use crate::discrete::{self, DiscreteFitResult, DiscreteModel, EnvelopeStrategy};
use crate::model::Model;
use crate::multidim::{
    self, MultiDimAlgo, MultiDimOptions, MultiDimPoint, MultiDimResult, DELTA_NLL_1SIGMA,
    DELTA_NLL_95_1D,
};
use crate::parametric::{self, ParametricFitOptions, ParametricPoiSpec};
use crate::pyfmt::g;
use crate::quirks::QuirkTracker;
use crate::roots::brentq;
use crate::selector::{split_top_level, ParamRef};
use crate::stats::{self, norm_sf};
use crate::toys::{self, ToyDataset};

use super::options::{
    eval_wave3_tracked, match_wave3_names, r_stranded, resolve_tracked, resolve_wave3_tracked,
    save_workspace_snapshot, Options, SelectorFlag, SelectorFlagError,
};
use super::root_out::{
    active_i_toy, append_extra_limit_branches, append_wave3_extra_branches_with_tracked, file_name,
    limit_tree, mdf_tree_multi, mh, set_limit_syst, write_result, write_result_with_toys,
};
use super::wave4::{has_floating_discrete, materialize_locked};
use super::{
    asimov_saved_toy, check_fit_quality, combine_warn_log, effective_crossing_tol, interval_rise,
    only_r_floats, with_r_range, ROBUST_FIT_UNFOUND,
};

/// Build the 1D grid scan coordinates on `[a, b]` honoring `--alignEdges`, `--squareDistPoiStep`,
/// `--firstPoint`, and `--lastPoint`.
fn build_1d_grid_points(a: f64, b: f64, best: f64, n_pts: usize, o: &Options) -> Vec<f64> {
    let start = o.first_point.unwrap_or(0);
    let end = o.last_point.map_or(n_pts.saturating_sub(1), |last| {
        last.min(n_pts.saturating_sub(1))
    });
    let mut xs = Vec::new();
    if n_pts > 0 && start <= end {
        let c = best.clamp(a, b);
        let s_lo = (c - a).sqrt();
        let s_hi = (b - c).sqrt();
        let s_total = s_lo + s_hi;
        for i in start..=end {
            let u = if o.align_edges {
                if n_pts <= 1 {
                    0.0
                } else {
                    i as f64 / (n_pts - 1) as f64
                }
            } else {
                (i as f64 + 0.5) / n_pts as f64
            };
            let x = if o.square_dist_poi_step {
                let s = -s_lo + u * s_total;
                if s < 0.0 {
                    c - s * s
                } else {
                    c + s * s
                }
            } else {
                a + u * (b - a)
            };
            xs.push(x);
        }
    }
    xs
}

/// Check for a disjoint lower 68% island on 1D `MultiDimFit --algo singles` (Quirk `Q006`):
/// - `Strict`: reports the nearest lower crossing to `best` (matching Combine) and emits `[quirk Q006]`.
/// - `Safe`: reports the outermost lower crossing with an explicit `[quirk Q006 (safe)]` notice.
fn apply_q006_disjoint_check(
    model: &Model,
    res: &mut MultiDimResult,
    rise: f64,
    quirks: &QuirkTracker,
) {
    let Some(iv) = res.singles_intervals.first_mut() else {
        return;
    };
    let (bottom, _) = model.bounds[model.primary_poi()];
    let Ok(mut p) = stats::Profile::new(model) else {
        return;
    };
    let best = p.best_r;
    let target = 2.0 * rise;
    let search_lo = if bottom.is_finite() {
        bottom
    } else {
        iv.lo_68.min(best - 1.0)
    };
    if best - search_lo <= 1e-4 {
        return;
    }
    const N_GRID: usize = 32;
    let mut xs = Vec::with_capacity(N_GRID + 1);
    let mut fs = Vec::with_capacity(N_GRID + 1);
    for k in 0..=N_GRID {
        let x = search_lo + (k as f64 / N_GRID as f64) * (best - search_lo);
        xs.push(x);
        fs.push(p.q(x) - target);
    }
    let mut downward_brackets: Vec<(f64, f64)> = Vec::new();
    for k in 0..N_GRID {
        if fs[k] > 1e-4 && fs[k + 1] <= 0.0 {
            downward_brackets.push((xs[k], xs[k + 1]));
        }
    }
    if downward_brackets.len() < 2 {
        return;
    }
    let (outer_a, outer_b) = downward_brackets[0];
    let Some(&(near_a, near_b)) = downward_brackets.last() else {
        return;
    };
    let mut f_root = |r: f64| p.q(r) - target;
    let lo_outer = brentq(&mut f_root, outer_a, outer_b, 1e-6, 1e-6, 100).unwrap_or(iv.lo_68);
    let lo_nearest = brentq(&mut f_root, near_a, near_b, 1e-6, 1e-6, 100).unwrap_or(iv.lo_68);
    if (lo_nearest - lo_outer).abs() <= 1e-4 {
        return;
    }
    let chosen_lo = if quirks.is_strict() {
        quirks.emit("Q006");
        lo_nearest
    } else {
        quirks.emit_with_detail(
            "Q006",
            &format!(
                "disjoint 68% set on {} (nearest lower crossing {}, outermost {}); reporting outermost",
                model.poi,
                g(lo_nearest, 5),
                g(lo_outer, 5)
            ),
        );
        lo_outer
    };
    iv.lo_68 = chosen_lo;
    iv.err_lo_68 = (iv.best - chosen_lo).max(0.0);
    if let Some(pt) = res
        .points
        .iter_mut()
        .skip(1)
        .find(|pt| (pt.quantile_expected + 0.32).abs() < 1e-3)
    {
        if let Some(first) = pt.poi_values.first_mut() {
            *first = chosen_lo;
        }
    }
}

#[derive(Debug, Clone)]
enum BinnedSpecifiedFunc {
    Formula {
        name: String,
        idx: usize,
    },
    YieldExpr {
        name: String,
        idx: usize,
    },
    FormulaConstraint {
        name: String,
        idx: usize,
    },
    ChannelProcYield {
        name: String,
        channel: String,
        process: String,
    },
    ChannelTotalYield {
        name: String,
        channel: String,
    },
}

impl BinnedSpecifiedFunc {
    fn name(&self) -> &str {
        match self {
            Self::Formula { name, .. }
            | Self::YieldExpr { name, .. }
            | Self::FormulaConstraint { name, .. }
            | Self::ChannelProcYield { name, .. }
            | Self::ChannelTotalYield { name, .. } => name,
        }
    }

    fn eval(&self, model: &Model, params: &[f64]) -> f64 {
        match self {
            Self::Formula { idx, .. } => {
                let f = &model.formulas[*idx];
                let args: Vec<f64> = f.args.iter().map(|&k| params[k]).collect();
                f.expr.eval(&args, None).0
            }
            Self::YieldExpr { idx, .. } => {
                let y = &model.yield_exprs[*idx];
                let args: Vec<f64> = y.args.iter().map(|&k| params[k]).collect();
                y.expr.eval(&args, None).0
            }
            Self::FormulaConstraint { idx, .. } => {
                let fc = &model.formula_constraints[*idx];
                let args: Vec<f64> = fc.args.iter().map(|&k| params[k]).collect();
                fc.expr.eval(&args, None).0
            }
            Self::ChannelProcYield {
                channel, process, ..
            } => {
                let yields = model.cell_yields(params);
                yields
                    .into_iter()
                    .enumerate()
                    .filter(|&(c, _)| {
                        model.channel_of[model.cell_bin[c]] == *channel
                            && model.cells[c].1 == *process
                    })
                    .map(|(_, y)| y)
                    .sum()
            }
            Self::ChannelTotalYield { channel, .. } => {
                let yields = model.cell_yields(params);
                yields
                    .into_iter()
                    .enumerate()
                    .filter(|&(c, _)| model.channel_of[model.cell_bin[c]] == *channel)
                    .map(|(_, y)| y)
                    .sum()
            }
        }
    }
}

fn catalog_binned_funcs(model: &Model) -> Vec<BinnedSpecifiedFunc> {
    let mut out = Vec::new();
    for (idx, f) in model.formulas.iter().enumerate() {
        out.push(BinnedSpecifiedFunc::Formula {
            name: f.name.clone(),
            idx,
        });
    }
    for (idx, y) in model.yield_exprs.iter().enumerate() {
        if !out.iter().any(|e| e.name() == y.name) {
            out.push(BinnedSpecifiedFunc::YieldExpr {
                name: y.name.clone(),
                idx,
            });
        }
    }
    for (idx, fc) in model.formula_constraints.iter().enumerate() {
        if !out.iter().any(|e| e.name() == fc.name) {
            out.push(BinnedSpecifiedFunc::FormulaConstraint {
                name: fc.name.clone(),
                idx,
            });
        }
    }
    let mut channels: Vec<String> = Vec::new();
    for ch in &model.channel_of {
        if !channels.contains(ch) {
            channels.push(ch.clone());
        }
    }
    for ch in &channels {
        let mut procs: Vec<String> = Vec::new();
        for (c, (_, proc_name)) in model.cells.iter().enumerate() {
            if model.channel_of[model.cell_bin[c]] == *ch && !procs.contains(proc_name) {
                procs.push(proc_name.clone());
            }
        }
        for proc_name in procs {
            let nm = format!("n_exp_bin{ch}_proc_{proc_name}");
            if !out.iter().any(|e| e.name() == nm) {
                out.push(BinnedSpecifiedFunc::ChannelProcYield {
                    name: nm,
                    channel: ch.clone(),
                    process: proc_name,
                });
            }
        }
        let tot_nm = format!("n_exp_bin{ch}");
        if !out.iter().any(|e| e.name() == tot_nm) {
            out.push(BinnedSpecifiedFunc::ChannelTotalYield {
                name: tot_nm,
                channel: ch.clone(),
            });
        }
    }
    out
}

fn resolve_binned_specified_funcs(
    model: &Model,
    exprs: &[String],
) -> Result<(Vec<BinnedSpecifiedFunc>, Vec<String>), String> {
    if exprs.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let catalog = catalog_binned_funcs(model);
    let cat_names: Vec<String> = catalog.iter().map(|f| f.name().to_string()).collect();
    let mut selected: Vec<BinnedSpecifiedFunc> = Vec::new();
    for expr in exprs {
        for raw in split_top_level(expr, ',')? {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let (hits, is_pat) = match_wave3_names(&cat_names, tok)
                .map_err(|e| format!("--saveSpecifiedFunc {tok}: {e}"))?;
            if !is_pat && hits.is_empty() {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::SaveSpecifiedFunc,
                    name: tok.to_string(),
                }
                .to_string());
            }
            for idx in hits {
                let candidate = &catalog[idx];
                if !selected.iter().any(|s| s.name() == candidate.name()) {
                    selected.push(candidate.clone());
                }
            }
        }
    }
    let mut deps: Vec<String> = Vec::new();
    let mut push_dep = |k: usize| {
        if let Some(nm) = model.names.get(k) {
            if !deps.iter().any(|d| d == nm) {
                deps.push(nm.clone());
            }
        }
    };
    let mut need_all_params = false;
    for func in &selected {
        match func {
            BinnedSpecifiedFunc::Formula { idx, .. } => {
                for &k in &model.formulas[*idx].args {
                    push_dep(k);
                }
            }
            BinnedSpecifiedFunc::YieldExpr { idx, .. } => {
                for &k in &model.yield_exprs[*idx].args {
                    push_dep(k);
                }
            }
            BinnedSpecifiedFunc::FormulaConstraint { idx, .. } => {
                for &k in &model.formula_constraints[*idx].args {
                    push_dep(k);
                }
            }
            BinnedSpecifiedFunc::ChannelProcYield { .. }
            | BinnedSpecifiedFunc::ChannelTotalYield { .. } => {
                need_all_params = true;
            }
        }
    }
    if need_all_params {
        for k in 0..model.names.len() {
            push_dep(k);
        }
    }
    Ok((selected, deps))
}

fn validate_binned_specified_indices(exprs: &[String]) -> Result<(), String> {
    for expr in exprs {
        for raw in split_top_level(expr, ',')? {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            let is_pat = tok == "all"
                || tok.starts_with("rgx{")
                || tok.starts_with("var{")
                || tok.contains('*')
                || tok.contains('?');
            if !is_pat {
                return Err(SelectorFlagError::UnknownParameter {
                    flag: SelectorFlag::SaveSpecifiedIndex,
                    name: tok.to_string(),
                }
                .to_string());
            }
        }
    }
    Ok(())
}

fn reconstruct_point_params(model: &Model, res: &MultiDimResult, pt: &MultiDimPoint) -> Vec<f64> {
    let mut params = res.best_fit.point.clone();
    for (pname, &val) in res.poi_names.iter().zip(&pt.poi_values) {
        if let Some(idx) = model.names.iter().position(|n| n == pname) {
            params[idx] = val;
        }
    }
    for (tname, val) in &pt.tracked_params {
        if let Some(idx) = model.names.iter().position(|n| n == tname) {
            params[idx] = *val;
        }
    }
    params
}

fn apply_minos_none_to_singles(model: &Model, res: &mut MultiDimResult) {
    if !matches!(res.algo, MultiDimAlgo::Singles | MultiDimAlgo::Mus) {
        return;
    }
    let mut updated_points: Vec<MultiDimPoint> = Vec::new();
    if let Some(best_pt) = res.points.first().cloned() {
        updated_points.push(best_pt);
    }
    for (k, iv) in res.singles_intervals.iter_mut().enumerate() {
        let Some(pidx) = model.names.iter().position(|n| n == &iv.name) else {
            continue;
        };
        let (lo_b, hi_b) = model.bounds[pidx];
        let err = res
            .best_fit
            .names
            .iter()
            .position(|n| n == &iv.name)
            .map(|pos| res.best_fit.errors[pos])
            .filter(|e| e.is_finite() && *e >= 0.0)
            .unwrap_or(0.0);
        let lo_68 = (iv.best - err).max(lo_b);
        let hi_68 = (iv.best + err).min(hi_b);
        iv.lo_68 = lo_68;
        iv.hi_68 = hi_68;
        iv.err_lo_68 = (iv.best - lo_68).max(0.0);
        iv.err_hi_68 = (hi_68 - iv.best).max(0.0);

        let mut lo_vals = res.best_poi_values.clone();
        if k < lo_vals.len() {
            lo_vals[k] = lo_68;
        }
        updated_points.push(MultiDimPoint {
            poi_values: lo_vals,
            nll: res.best_nll,
            delta_nll: 0.0,
            quantile_expected: -0.32,
            converged: true,
            tracked_params: res
                .points
                .first()
                .map(|p| p.tracked_params.clone())
                .unwrap_or_default(),
            tracked_errors: res
                .points
                .first()
                .map(|p| p.tracked_errors.clone())
                .unwrap_or_default(),
        });
        let mut hi_vals = res.best_poi_values.clone();
        if k < hi_vals.len() {
            hi_vals[k] = hi_68;
        }
        updated_points.push(MultiDimPoint {
            poi_values: hi_vals,
            nll: res.best_nll,
            delta_nll: 0.0,
            quantile_expected: 0.32,
            converged: true,
            tracked_params: res
                .points
                .first()
                .map(|p| p.tracked_params.clone())
                .unwrap_or_default(),
            tracked_errors: res
                .points
                .first()
                .map(|p| p.tracked_errors.clone())
                .unwrap_or_default(),
        });

        if let Some((lo95, hi95)) = iv.interval_95.as_mut() {
            let e95 = 1.959_963_984_540_054 * err;
            *lo95 = (iv.best - e95).max(lo_b);
            *hi95 = (iv.best + e95).min(hi_b);
            let mut lo95_vals = res.best_poi_values.clone();
            if k < lo95_vals.len() {
                lo95_vals[k] = *lo95;
            }
            updated_points.push(MultiDimPoint {
                poi_values: lo95_vals,
                nll: res.best_nll,
                delta_nll: 0.0,
                quantile_expected: -0.05,
                converged: true,
                tracked_params: res
                    .points
                    .first()
                    .map(|p| p.tracked_params.clone())
                    .unwrap_or_default(),
                tracked_errors: res
                    .points
                    .first()
                    .map(|p| p.tracked_errors.clone())
                    .unwrap_or_default(),
            });
            let mut hi95_vals = res.best_poi_values.clone();
            if k < hi95_vals.len() {
                hi95_vals[k] = *hi95;
            }
            updated_points.push(MultiDimPoint {
                poi_values: hi95_vals,
                nll: res.best_nll,
                delta_nll: 0.0,
                quantile_expected: 0.05,
                converged: true,
                tracked_params: res
                    .points
                    .first()
                    .map(|p| p.tracked_params.clone())
                    .unwrap_or_default(),
                tracked_errors: res
                    .points
                    .first()
                    .map(|p| p.tracked_errors.clone())
                    .unwrap_or_default(),
            });
        }
    }
    if !updated_points.is_empty() {
        res.points = updated_points;
    }
}

#[allow(clippy::too_many_arguments)]
fn append_specified_binned_branches(
    tree: &mut Tree,
    model: &Model,
    results: &[(MultiDimResult, i32)],
    inactive_pois: &[String],
    specified_nuis: &[ParamRef],
    specified_funcs: &[BinnedSpecifiedFunc],
) {
    for ipoi in inactive_pois {
        if tree.columns.iter().any(|(n, _)| n == ipoi) {
            continue;
        }
        let mut col = Vec::new();
        for (res, _) in results {
            let fallback = model
                .names
                .iter()
                .position(|n| n == ipoi)
                .and_then(|idx| res.best_fit.point.get(idx).copied())
                .unwrap_or(0.0);
            for pt in &res.points {
                let v = pt
                    .tracked_params
                    .iter()
                    .find(|(n, _)| n == ipoi)
                    .map_or(fallback, |(_, v)| *v);
                col.push(v as f32);
            }
        }
        tree.columns.push((ipoi.clone(), Column::F32(col)));
    }
    for &p in specified_nuis {
        let pname = p.name(model).to_string();
        if tree.columns.iter().any(|(n, _)| n == &pname) {
            continue;
        }
        let mut col = Vec::new();
        for (res, _) in results {
            let fallback = match p {
                ParamRef::Param(k) => res.best_fit.point.get(k).copied().unwrap_or(0.0),
                ParamRef::BbBin(_) => 0.0,
            };
            for pt in &res.points {
                let v = pt
                    .tracked_params
                    .iter()
                    .find(|(n, _)| n == &pname)
                    .map_or(fallback, |(_, v)| *v);
                col.push(v as f32);
            }
        }
        tree.columns.push((pname, Column::F32(col)));
    }
    for func in specified_funcs {
        let fname = func.name().to_string();
        if tree.columns.iter().any(|(n, _)| n == &fname) {
            continue;
        }
        let mut col = Vec::new();
        for (res, _) in results {
            for pt in &res.points {
                let params = reconstruct_point_params(model, res, pt);
                col.push(func.eval(model, &params) as f32);
            }
        }
        tree.columns.push((fname, Column::F32(col)));
    }
}

/// Unified binned `MultiDimFit` CLI entry point routing ALL algorithms (`none`, `singles`, `grid`,
/// `cross`, `contour2d`, `random`, `fixed`, `fromfile`, `impact`, `mus`) through [`crate::multidim`]
/// and one canonical ROOT tree builder [`mdf_tree_multi`] (`ARCH-03`, `CLI-09`), with full `-t N`
/// toy-loop support (`CLI-14`) and `--saveSpecifiedNuis` / `--saveSpecifiedFunc` / `--saveSpecifiedIndex`.
pub(super) fn multidimfit(
    model: &Model,
    o: &Options,
    card_path: &str,
    toy_batch: Option<&[(ToyDataset, i32)]>,
) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    r_stranded(model, o)?;
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let tracked_params = resolve_tracked(&m, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_tracked(&m, &o.track_errors, SelectorFlag::TrackErrors)?;
    let specified_nuis =
        resolve_tracked(&m, &o.save_specified_nuis, SelectorFlag::SaveSpecifiedNuis)?;
    let (specified_funcs, func_dep_names) =
        resolve_binned_specified_funcs(&m, &o.save_specified_func)?;
    validate_binned_specified_indices(&o.save_specified_index)?;
    let need_track = !tracked_params.is_empty() || !tracked_errors.is_empty();
    let toy = active_i_toy(o);
    let algo_str = if o.algo.is_empty() {
        if o.from_file.is_some() {
            "fromfile"
        } else {
            "none"
        }
    } else {
        o.algo.as_str()
    };

    let mut parameters = o.mdf_parameters.clone();
    // Combine `--algo grid --points 0` emits ONLY the best-fit row (after validating finite grid bounds).
    let zero_point_grid = algo_str == "grid" && o.points == 0 && o.grid_points.is_empty();
    let algo = match algo_str {
        "none" => MultiDimAlgo::None,
        "singles" => MultiDimAlgo::Singles,
        "grid" => {
            if zero_point_grid {
                let active_poi_indices: Vec<usize> = if parameters.is_empty() {
                    m.pois.clone()
                } else {
                    parameters
                        .iter()
                        .map(|name| {
                            m.names
                                .iter()
                                .position(|n| n == name)
                                .ok_or_else(|| format!("MultiDimFit: unknown parameter '{name}'"))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                };
                for idx in active_poi_indices {
                    let (a, b) = m.bounds[idx];
                    if !a.is_finite() || !b.is_finite() || b <= a {
                        return Err(format!(
                            "MultiDimFit --algo grid requires finite bounds on POI '{}' (use --setParameterRanges {}=lo,hi)",
                            m.names[idx], m.names[idx]
                        ));
                    }
                }
                MultiDimAlgo::None
            } else {
                MultiDimAlgo::Grid
            }
        }
        "cross" => MultiDimAlgo::Cross,
        "contour2d" => MultiDimAlgo::Contour2D,
        "random" => MultiDimAlgo::Random,
        "fixed" => MultiDimAlgo::Fixed,
        "fromfile" => {
            let path = o.from_file.as_deref().ok_or_else(|| {
                "MultiDimFit --algo fromfile requires --fromfile <points.csv>".to_string()
            })?;
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("--fromfile {path}: {e}"))?;
            let pts = multidim::parse_points_csv(&text)?;
            MultiDimAlgo::FromFile(pts)
        }
        "impact" => {
            if parameters.len() != 1 {
                return Err(format!(
                    "MultiDimFit --algo impact requires a single nuisance parameter via -P/--parameters <nuisance> (got {})",
                    parameters.len()
                ));
            }
            let nuis = parameters.remove(0);
            MultiDimAlgo::Impact(nuis)
        }
        "mus" => MultiDimAlgo::Mus,
        other => {
            return Err(format!(
                "MultiDimFit --algo {other}: not supported yet (none, singles, grid, cross, contour2d, random, fixed, fromfile, impact, mus)"
            ));
        }
    };

    let inactive_pois: Vec<String> = if o.save_inactive_poi && !parameters.is_empty() {
        m.pois
            .iter()
            .map(|&idx| m.names[idx].clone())
            .filter(|name| !parameters.iter().any(|p| p == name))
            .collect()
    } else {
        Vec::new()
    };
    let mut track_param_names: Vec<String> = tracked_params
        .iter()
        .map(|p| p.name(&m).to_string())
        .collect();
    for ipoi in &inactive_pois {
        if !track_param_names.iter().any(|n| n == ipoi) {
            track_param_names.push(ipoi.clone());
        }
    }
    for p in &specified_nuis {
        let nm = p.name(&m).to_string();
        if !track_param_names.iter().any(|n| n == &nm) {
            track_param_names.push(nm);
        }
    }
    for dep in &func_dep_names {
        if !track_param_names.iter().any(|n| n == dep) {
            track_param_names.push(dep.clone());
        }
    }

    let preserve_initial_reference = matches!(algo, MultiDimAlgo::Grid) && !o.skip_initial_fit;
    let mut opts = MultiDimOptions {
        algo,
        parameters,
        float_other_pois: o.float_other_pois,
        cl: if o.cl_given {
            o.cl
        } else {
            multidim::CL_1SIGMA
        },
        combine_exact_68: o.no_analytic,
        robust_fit: o.robust_fit,
        do_95: o.do95,
        points: o.points,
        grid_points: o.grid_points.clone(),
        align_edges: o.align_edges,
        square_dist_poi_step: o.square_dist_poi_step,
        first_point: o.first_point,
        last_point: o.last_point,
        fast_scan: o.fast_scan,
        skip_initial_fit: o.skip_initial_fit,
        auto_bounds_pois: o.auto_bounds_pois.clone(),
        auto_max_pois: o.auto_max_pois.clone(),
        fixed_point: o.fixed_point_pois.clone(),
        seed: o.seed as u64,
        track_parameters: track_param_names,
        track_errors: tracked_errors
            .iter()
            .map(|p| p.name(&m).to_string())
            .collect(),
        tolerance: effective_crossing_tol(o),
        continuation: o.continuation && !o.start_from_prefit,
        preserve_initial_reference,
        ..MultiDimOptions::default()
    };
    if o.cl_given && matches!(opts.algo, MultiDimAlgo::Contour2D) {
        opts.contour_cls = vec![o.cl];
    }

    // Quirk Q012 (`--quirks safe`): when `--floatOtherPOIs 1` is active with other floating POIs,
    // use statistically exact profile-likelihood degrees of freedom `K` instead of Combine's
    // `K + nOtherFloatingPOI` for `chi2_quantile` contour/cross levels and `chi2_pvalue` branches.
    let safe_exact_dof_ctx = if o.float_other_pois && o.quirks.is_safe() {
        let active_names: Vec<String> = if opts.parameters.is_empty() {
            m.pois.iter().map(|&idx| m.names[idx].clone()).collect()
        } else {
            opts.parameters.clone()
        };
        let k_dim = active_names.len();
        let n_other = m
            .pois
            .iter()
            .filter(|&&idx| {
                !m.constant.contains(&idx) && !active_names.iter().any(|n| n == &m.names[idx])
            })
            .count();
        if k_dim > 0 && n_other > 0 {
            let orig_cl = opts.cl;
            let orig_contour_cls = opts.contour_cls.clone();
            let map_cl = |cl: f64| -> f64 {
                multidim::chi2_quantile(cl, k_dim)
                    .map(|q_k| {
                        (1.0 - multidim::chi2_pvalue(q_k, k_dim + n_other))
                            .clamp(1e-12, 1.0 - 1e-12)
                    })
                    .unwrap_or(cl)
            };
            if matches!(opts.algo, MultiDimAlgo::Cross) {
                opts.cl = map_cl(orig_cl);
            } else if matches!(opts.algo, MultiDimAlgo::Contour2D) {
                opts.contour_cls = orig_contour_cls.iter().map(|&c| map_cl(c)).collect();
            }
            Some((k_dim, orig_contour_cls))
        } else {
            None
        }
    } else {
        None
    };

    if let Some(batch) = toy_batch {
        let minos_none = o.minos.eq_ignore_ascii_case("none");
        let per_toy: Vec<(MultiDimResult, i32)> = batch
            .par_iter()
            .map(|(t, i_toy)| -> Result<(MultiDimResult, i32), String> {
                let toy_m = t.to_model(&m);
                let mut toy_opts = opts.clone();
                toy_opts.seed =
                    toys::derive_toy_seed(o.seed as u64, 0x4D44_4654_0000_0001, *i_toy as usize);
                let mut res = multidim::multi_dim_fit(&toy_m, &toy_opts, &crate::quiet)?;
                if minos_none {
                    apply_minos_none_to_singles(&toy_m, &mut res);
                }
                if let Some((k_dim, ref orig_contour_cls)) = safe_exact_dof_ctx {
                    res.n_other_floating_pois = 0;
                    let is_chi2_p_algo = matches!(
                        res.algo,
                        MultiDimAlgo::Grid
                            | MultiDimAlgo::Random
                            | MultiDimAlgo::Fixed
                            | MultiDimAlgo::FromFile(_)
                            | MultiDimAlgo::Contour2D
                            | MultiDimAlgo::Cross
                    );
                    if is_chi2_p_algo {
                        for pt in res.points.iter_mut().skip(1) {
                            if pt.converged && pt.delta_nll.is_finite() {
                                pt.quantile_expected =
                                    multidim::chi2_pvalue(2.0 * pt.delta_nll.max(0.0), k_dim);
                            }
                        }
                    }
                    for (contour, orig_cl) in res.contours.iter_mut().zip(orig_contour_cls.iter()) {
                        contour.cl = *orig_cl;
                    }
                }
                Ok((res, *i_toy))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let mut base_rows: Vec<(f64, f64, i32, f32)> = Vec::new();
        let poi_names = per_toy
            .first()
            .map(|(r, _)| r.poi_names.clone())
            .unwrap_or_default();
        let mut poi_cols: Vec<Vec<f32>> = vec![Vec::new(); poi_names.len()];
        let impact_nuis: Option<String> = per_toy
            .first()
            .and_then(|(r, _)| r.impact.as_ref().map(|imp| imp.nuisance.clone()));
        let mut impact_col: Vec<f32> = Vec::new();
        let mut dnll_col: Vec<f32> = Vec::new();
        let mut nll_col: Vec<f32> = Vec::new();
        let mut nll0_col: Vec<f32> = Vec::new();
        let user_param_names: Vec<String> = tracked_params
            .iter()
            .map(|p| p.name(&m).to_string())
            .collect();
        let user_error_names: Vec<String> = tracked_errors
            .iter()
            .map(|p| p.name(&m).to_string())
            .collect();
        let mut param_rows: Vec<Vec<f32>> = Vec::new();
        let mut error_rows: Vec<Vec<f32>> = Vec::new();

        for (res, i_toy) in &per_toy {
            let nll0 = if o.rtd.remove_constant_zero_point {
                0.0
            } else {
                res.nll0
            };
            let nll_best = (res.best_nll - nll0) as f32;
            for (pt_idx, pt) in res.points.iter().enumerate() {
                base_rows.push((0.0, 0.0, *i_toy, pt.quantile_expected as f32));
                for (k, col) in poi_cols.iter_mut().enumerate() {
                    col.push(pt.poi_values.get(k).copied().unwrap_or(f64::NAN) as f32);
                }
                if let Some(imp) = &res.impact {
                    let canonical = [
                        imp.nuisance_fit[1] as f32,
                        imp.nuisance_fit[0] as f32,
                        imp.nuisance_fit[2] as f32,
                    ];
                    impact_col.push(
                        canonical
                            .get(pt_idx)
                            .copied()
                            .unwrap_or(imp.nuisance_fit[1] as f32),
                    );
                }
                dnll_col.push(pt.delta_nll as f32);
                if o.save_nll {
                    nll_col.push(nll_best);
                    nll0_col.push(nll0 as f32);
                }
                if need_track {
                    param_rows.push(
                        user_param_names
                            .iter()
                            .map(|name| {
                                pt.tracked_params
                                    .iter()
                                    .find(|(n, _)| n == name)
                                    .map_or(f32::NAN, |(_, v)| *v as f32)
                            })
                            .collect(),
                    );
                    error_rows.push(
                        user_error_names
                            .iter()
                            .map(|name| {
                                pt.tracked_errors
                                    .iter()
                                    .find(|(n, _)| n == name)
                                    .map_or(f32::NAN, |(_, e)| *e as f32)
                            })
                            .collect(),
                    );
                }
            }
        }

        println!("\n --- MultiDimFit ---");
        println!(
            "{} toys evaluated ({} total rows)",
            per_toy.len(),
            base_rows.len()
        );
        let mut tree = limit_tree(&base_rows, mh(o), o.seed);
        set_limit_syst(&mut tree, o.systematics);
        for (name, col) in poi_names.into_iter().zip(poi_cols) {
            tree.columns.push((name, Column::F32(col)));
        }
        if let Some(nuis_nm) = impact_nuis {
            if !tree.columns.iter().any(|(n, _)| n == &nuis_nm) {
                tree.columns.push((nuis_nm, Column::F32(impact_col)));
            }
        }
        tree.columns
            .push(("deltaNLL".into(), Column::F32(dnll_col)));
        if o.save_nll {
            tree.columns.push(("nll".into(), Column::F32(nll_col)));
            tree.columns.push(("nll0".into(), Column::F32(nll0_col)));
        }
        append_specified_binned_branches(
            &mut tree,
            &m,
            &per_toy,
            &inactive_pois,
            &specified_nuis,
            &specified_funcs,
        );
        append_extra_limit_branches(
            &mut tree,
            o,
            &m,
            &tracked_params,
            &tracked_errors,
            &param_rows,
            &error_rows,
        );
        let root_path = file_name(o, "MultiDimFit");
        let raw_toys: Vec<ToyDataset> = batch.iter().map(|(t, _)| t.clone()).collect();
        write_result_with_toys(&root_path, tree, &m, o, Some((&raw_toys, false)))?;
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, None, "MultiDimFit", mh(o))?;
        }
        return Ok(());
    }

    println!("Doing initial fit: ");
    let mut res = multidim::multi_dim_fit(&m, &opts, &combine_warn_log)?;
    if o.minos.eq_ignore_ascii_case("none") {
        apply_minos_none_to_singles(&m, &mut res);
    }
    // Preserve Combine's `--robustFit 1` unfound-interval behavior when only `r` floats, and
    // Quirk Q006 disjoint 68% lower-crossing detection on 1D `--algo singles`.
    if matches!(res.algo, MultiDimAlgo::Singles)
        && m.pois.len() == 1
        && res.poi_names.len() == 1
        && o.mdf_parameters.is_empty()
    {
        if o.robust_fit && only_r_floats(&m, o, &res.best_fit.names)? {
            eprintln!("{ROBUST_FIT_UNFOUND}");
            let (bottom, top) = m.bounds[m.primary_poi()];
            if let Some(iv) = res.singles_intervals.first_mut() {
                iv.lo_68 = bottom;
                iv.hi_68 = top;
                iv.err_lo_68 = (iv.best - bottom).max(0.0);
                iv.err_hi_68 = (top - iv.best).max(0.0);
            }
            for pt in res.points.iter_mut().skip(1) {
                if (pt.quantile_expected + 0.32).abs() < 1e-3 {
                    if let Some(first) = pt.poi_values.first_mut() {
                        *first = bottom;
                    }
                } else if (pt.quantile_expected - 0.32).abs() < 1e-3 {
                    if let Some(first) = pt.poi_values.first_mut() {
                        *first = top;
                    }
                }
            }
        } else if !o.fast_scan && !o.skip_initial_fit {
            apply_q006_disjoint_check(&m, &mut res, interval_rise(o), &o.quirks);
        }
    }
    if let Some((k_dim, orig_contour_cls)) = safe_exact_dof_ctx {
        res.n_other_floating_pois = 0;
        let is_chi2_p_algo = matches!(
            res.algo,
            MultiDimAlgo::Grid
                | MultiDimAlgo::Random
                | MultiDimAlgo::Fixed
                | MultiDimAlgo::FromFile(_)
                | MultiDimAlgo::Contour2D
                | MultiDimAlgo::Cross
        );
        if is_chi2_p_algo {
            for pt in res.points.iter_mut().skip(1) {
                if pt.converged && pt.delta_nll.is_finite() {
                    pt.quantile_expected =
                        multidim::chi2_pvalue(2.0 * pt.delta_nll.max(0.0), k_dim);
                }
            }
        }
        for (contour, orig_cl) in res.contours.iter_mut().zip(orig_contour_cls.iter()) {
            contour.cl = *orig_cl;
            let pct = orig_cl * 100.0;
            contour.label =
                if (orig_cl - multidim::CL_1SIGMA).abs() < 5e-3 || (orig_cl - 0.68).abs() < 1e-4 {
                    "68% CL".to_string()
                } else if (orig_cl - 0.95).abs() < 1e-4 {
                    "95% CL".to_string()
                } else if (pct - pct.round()).abs() < 1e-2 {
                    format!("{:.0}% CL", pct.round())
                } else {
                    format!("{pct:.1}% CL")
                };
        }
    }
    for w in &res.warnings {
        eprintln!("combine: warning (MultiDimFit): {w}");
    }
    if !o.skip_initial_fit {
        check_fit_quality("MultiDimFit", &res.best_fit, Some(&m), false)?;
    }
    if !zero_point_grid {
        println!("\n --- MultiDimFit ---");
        match &res.algo {
            MultiDimAlgo::None => {
                println!("best fit parameter values: ");
                for (name, &val) in res.poi_names.iter().zip(&res.best_poi_values) {
                    println!("   {name} :  {val:+8.3}");
                }
            }
            MultiDimAlgo::Singles | MultiDimAlgo::Mus => {
                println!("best fit parameter values and profile-likelihood uncertainties: ");
                for iv in &res.singles_intervals {
                    println!(
                        "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (68%)",
                        iv.name, iv.best, -iv.err_lo_68, iv.err_hi_68
                    );
                    if let Some((lo95, hi95)) = iv.interval_95 {
                        println!(
                            "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (95%)",
                            iv.name,
                            iv.best,
                            -(iv.best - lo95).max(0.0),
                            (hi95 - iv.best).max(0.0)
                        );
                    }
                }
            }
            _ => {
                print!("{}", res.table());
            }
        }
    }
    if o.save_nll {
        let nll0 = if o.rtd.remove_constant_zero_point {
            0.0
        } else {
            res.nll0
        };
        println!(
            "   nll0 = {}, nll = {}",
            g(nll0, 6),
            g(res.best_nll - nll0, 6)
        );
    }

    let mut tree = mdf_tree_multi(&res, o, toy);
    let single_slice = [(res.clone(), toy)];
    append_specified_binned_branches(
        &mut tree,
        &m,
        &single_slice,
        &inactive_pois,
        &specified_nuis,
        &specified_funcs,
    );
    let user_param_names: Vec<String> = tracked_params
        .iter()
        .map(|p| p.name(&m).to_string())
        .collect();
    let user_error_names: Vec<String> = tracked_errors
        .iter()
        .map(|p| p.name(&m).to_string())
        .collect();
    let param_rows: Vec<Vec<f32>> = if need_track {
        res.points
            .iter()
            .map(|pt| {
                user_param_names
                    .iter()
                    .map(|name| {
                        pt.tracked_params
                            .iter()
                            .find(|(n, _)| n == name)
                            .map_or(f32::NAN, |(_, v)| *v as f32)
                    })
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    let error_rows: Vec<Vec<f32>> = if need_track {
        res.points
            .iter()
            .map(|pt| {
                user_error_names
                    .iter()
                    .map(|name| {
                        pt.tracked_errors
                            .iter()
                            .find(|(n, _)| n == name)
                            .map_or(f32::NAN, |(_, e)| *e as f32)
                    })
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    append_extra_limit_branches(
        &mut tree,
        o,
        &m,
        &tracked_params,
        &tracked_errors,
        &param_rows,
        &error_rows,
    );
    let root_path = file_name(o, "MultiDimFit");
    let asimov_toys = asimov_saved_toy(&m, o);
    write_result_with_toys(
        &root_path,
        tree,
        &m,
        o,
        asimov_toys.as_deref().map(|ts| (ts, true)),
    )?;
    if o.save_workspace {
        save_workspace_snapshot(
            &root_path,
            card_path,
            &m,
            Some(&res.best_fit),
            "MultiDimFit",
            mh(o),
        )?;
    }
    Ok(())
}

/// Endpoints `(value, winning_combo)` for a 1D discrete-profiled likelihood interval.
pub(super) type DiscreteInterval = ((f64, Vec<usize>), (f64, Vec<usize>));

/// Find exact 1D discrete-profiled crossings (`penalized_nll(x) - best_pen_nll = target_dnll`)
/// on both sides of `best`, returning `((lo_x, lo_combo), (hi_x, hi_combo))`.
pub(super) fn discrete_poi_interval(
    dm: &DiscreteModel,
    poi_name: &str,
    best: &DiscreteFitResult,
    target_dnll: f64,
    strategy: EnvelopeStrategy,
) -> Result<DiscreteInterval, String> {
    let poi_idx = dm
        .base
        .index(poi_name)
        .ok_or_else(|| format!("discrete_poi_interval: unknown parameter '{poi_name}'"))?;
    let best_val = best.best_fit.point[poi_idx];
    let best_nll = best.penalized_nll;
    let (lo_b, hi_b) = dm.base.bounds[poi_idx];
    let hesse_err = best
        .best_fit
        .names
        .iter()
        .position(|n| n == poi_name)
        .map(|i| best.best_fit.errors[i])
        .filter(|e| e.is_finite() && *e > 1e-5)
        .unwrap_or_else(|| best_val.abs().max(1.0) * 0.25);
    let step_hint = hesse_err * (2.0 * target_dnll).sqrt().max(0.5);
    let fast_opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };

    let find_side = |dir: f64, bound: f64| -> (f64, Vec<usize>) {
        let eval_at = |x: f64| -> (f64, Vec<usize>) {
            match discrete::fit_discrete_with(
                dm,
                &[(poi_name.to_string(), x)],
                Some(&best.best_fit.point),
                &fast_opts,
                strategy,
                &crate::quiet,
            ) {
                Ok(res) if res.penalized_nll.is_finite() => (
                    (res.penalized_nll - best_nll).max(0.0) - target_dnll,
                    res.best_combo,
                ),
                _ => (f64::INFINITY, best.best_combo.clone()),
            }
        };

        if (dir < 0.0 && best_val <= bound) || (dir > 0.0 && best_val >= bound) {
            return (bound, best.best_combo.clone());
        }
        let mut step = step_hint.abs().max(1e-3);
        let mut prev_x = best_val;
        for _ in 0..28 {
            let raw = best_val + dir * step;
            let cand = if dir < 0.0 {
                raw.max(bound)
            } else {
                raw.min(bound)
            };
            let (val, combo) = eval_at(cand);
            if val >= 0.0 && val.is_finite() {
                let (a, b) = if dir < 0.0 {
                    (cand, prev_x)
                } else {
                    (prev_x, cand)
                };
                let mut f_root = |x: f64| eval_at(x).0;
                if let Ok(root) = brentq(&mut f_root, a, b, 1e-5, 1e-5, 40) {
                    let (_, root_combo) = eval_at(root);
                    return (root, root_combo);
                }
                return (cand, combo);
            }
            if (dir < 0.0 && cand <= bound) || (dir > 0.0 && cand >= bound) {
                return (bound, combo);
            }
            prev_x = cand;
            step *= 2.0;
        }
        (prev_x, best.best_combo.clone())
    };

    let lo = find_side(-1.0, lo_b);
    let hi = find_side(1.0, hi_b);
    Ok((lo, hi))
}

/// Parametric & discrete-profiling `MultiDimFit` CLI entry point.
pub(super) fn wave3_multidimfit(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    let algo_str = if o.algo.is_empty() {
        "none"
    } else {
        o.algo.as_str()
    };
    if !matches!(algo_str, "none" | "singles" | "grid" | "fixed" | "impact") {
        return Err(format!(
            "MultiDimFit --algo {algo_str} on parametric/RooWorkspace inputs: supported algorithms are none, singles, grid, fixed, impact"
        ));
    }

    let impact_nuis: Option<(String, usize)> = if algo_str == "impact" {
        if o.mdf_parameters.len() != 1 {
            return Err(format!(
                "MultiDimFit --algo impact requires a single nuisance parameter via -P/--parameters <nuisance> (got {})",
                o.mdf_parameters.len()
            ));
        }
        let nm = o.mdf_parameters[0].clone();
        let idx = dm
            .base
            .index(&nm)
            .ok_or_else(|| format!("MultiDimFit --algo impact: unknown parameter '{nm}'"))?;
        Some((nm, idx))
    } else {
        None
    };

    let active_pois: Vec<String> = if algo_str == "impact" {
        dm.base
            .pois
            .iter()
            .map(|&idx| dm.base.names[idx].clone())
            .collect()
    } else if !o.mdf_parameters.is_empty() {
        for p in &o.mdf_parameters {
            if dm.base.index(p).is_none() {
                return Err(format!(
                    "MultiDimFit -P/--parameters: unknown parameter '{p}'"
                ));
            }
        }
        o.mdf_parameters.clone()
    } else {
        dm.base
            .pois
            .iter()
            .map(|&idx| dm.base.names[idx].clone())
            .collect()
    };
    if active_pois.is_empty() {
        return Err("MultiDimFit: no active POIs found in workspace".into());
    }
    let poi_indices: Vec<usize> = active_pois
        .iter()
        .map(|p| {
            dm.base
                .index(p)
                .ok_or_else(|| format!("MultiDimFit: unknown POI '{p}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let tracked_params =
        resolve_wave3_tracked(dm, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_wave3_tracked(dm, &o.track_errors, SelectorFlag::TrackErrors)?;
    let specified_nuis =
        resolve_wave3_tracked(dm, &o.save_specified_nuis, SelectorFlag::SaveSpecifiedNuis)?;
    // Validate `--saveSpecifiedIndex` against workspace discrete slots.
    if !o.save_specified_index.is_empty() {
        let slot_names: Vec<String> = dm.slots.iter().map(|s| s.index_name.clone()).collect();
        for expr in &o.save_specified_index {
            for raw in split_top_level(expr, ',')? {
                let tok = raw.trim();
                if tok.is_empty() {
                    continue;
                }
                let (hits, is_pat) = match_wave3_names(&slot_names, tok)
                    .map_err(|e| format!("--saveSpecifiedIndex {tok}: {e}"))?;
                if !is_pat && hits.is_empty() {
                    return Err(SelectorFlagError::UnknownParameter {
                        flag: SelectorFlag::SaveSpecifiedIndex,
                        name: tok.to_string(),
                    }
                    .to_string());
                }
            }
        }
    }
    // Resolve `--saveSpecifiedFunc` against formula constraints and `n_exp_<channel>` totals.
    let mut wave3_func_specs: Vec<(String, Option<usize>)> = Vec::new();
    if !o.save_specified_func.is_empty() {
        let mut catalog: Vec<(String, Option<usize>)> = dm
            .base
            .formula_constraints
            .iter()
            .enumerate()
            .map(|(i, fc)| (fc.name.clone(), Some(i)))
            .collect();
        for ch in &dm.base.channels {
            let nm = format!("n_exp_{}", ch.name());
            if !catalog.iter().any(|(c, _)| c == &nm) {
                catalog.push((nm, None));
            }
        }
        let cat_names: Vec<String> = catalog.iter().map(|(n, _)| n.clone()).collect();
        for expr in &o.save_specified_func {
            for raw in split_top_level(expr, ',')? {
                let tok = raw.trim();
                if tok.is_empty() {
                    continue;
                }
                let (hits, is_pat) = match_wave3_names(&cat_names, tok)
                    .map_err(|e| format!("--saveSpecifiedFunc {tok}: {e}"))?;
                if !is_pat && hits.is_empty() {
                    return Err(SelectorFlagError::UnknownParameter {
                        flag: SelectorFlag::SaveSpecifiedFunc,
                        name: tok.to_string(),
                    }
                    .to_string());
                }
                for idx in hits {
                    let item = &catalog[idx];
                    if !wave3_func_specs.iter().any(|(n, _)| n == &item.0) {
                        wave3_func_specs.push(item.clone());
                    }
                }
            }
        }
    }
    let need_track = !tracked_params.is_empty() || !tracked_errors.is_empty();
    let mut inactive_poi_indices: Vec<usize> = if o.save_inactive_poi {
        dm.base
            .pois
            .iter()
            .copied()
            .filter(|idx| !poi_indices.contains(idx))
            .collect()
    } else {
        Vec::new()
    };
    for idx in specified_nuis {
        if !poi_indices.contains(&idx) && !inactive_poi_indices.contains(&idx) {
            inactive_poi_indices.push(idx);
        }
    }
    let need_per_row_fits =
        need_track || !inactive_poi_indices.is_empty() || !wave3_func_specs.is_empty();
    let need_per_row_cov = !tracked_errors.is_empty();

    let floating_discrete = has_floating_discrete(dm);
    let mat_default = materialize_locked(dm)?;
    let nll0 = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        mat_default.nll(&mat_default.initial)
    };
    let toy = active_i_toy(o);

    println!("Doing initial fit: ");
    let (best_fit, mut best_nll, best_combo) = if floating_discrete {
        let df = discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &combine_warn_log)?;
        (df.best_fit, df.penalized_nll, df.best_combo)
    } else {
        let f = parametric::fit_parametric(&mat_default, &[], None, &combine_warn_log)?;
        let nll = f.nll;
        (f, nll, dm.default_combo())
    };
    check_fit_quality("MultiDimFit", &best_fit, None, false)?;
    let best_poi_vals: Vec<f64> = poi_indices.iter().map(|&idx| best_fit.point[idx]).collect();

    let mut poi_rows: Vec<Vec<f32>> = vec![best_poi_vals.iter().map(|&v| v as f32).collect()];
    let mut dnll_rows: Vec<f32> = vec![0.0];
    let mut q_rows: Vec<f32> = vec![-1.0];
    let mut combo_rows: Vec<Vec<usize>> = vec![best_combo.clone()];
    let mut param_rows: Vec<Vec<f32>> = Vec::new();
    let mut error_rows: Vec<Vec<f32>> = Vec::new();
    let mut inactive_rows: Vec<Vec<f32>> = Vec::new();
    let mut func_rows: Vec<Vec<f32>> = Vec::new();
    let mut impact_nuis_rows: Vec<f32> = Vec::new();

    let eval_inactive = |fr: &crate::fit::FitResult| -> Vec<f32> {
        inactive_poi_indices
            .iter()
            .map(|&idx| fr.point.get(idx).copied().unwrap_or(dm.base.initial[idx]) as f32)
            .collect()
    };
    let eval_funcs = |fr: &crate::fit::FitResult, combo: &[usize]| -> Vec<f32> {
        if wave3_func_specs.is_empty() {
            return Vec::new();
        }
        let mat_for_row = if floating_discrete {
            dm.materialize(combo).ok().map(|(m, _, _)| m)
        } else {
            None
        };
        let model_ref = mat_for_row.as_ref().unwrap_or(&mat_default);
        let ch_yields: Option<Vec<(String, f64)>> = wave3_func_specs
            .iter()
            .any(|(_, fc_idx)| fc_idx.is_none())
            .then(|| {
                model_ref
                    .channels
                    .iter()
                    .enumerate()
                    .map(|(ch_idx, ch)| {
                        let total: f64 = model_ref
                            .channel_expected_yields(ch_idx, &fr.point)
                            .map(|comps| comps.into_iter().map(|(_, y)| y).sum())
                            .unwrap_or(f64::NAN);
                        (ch.name().to_string(), total)
                    })
                    .collect()
            });
        wave3_func_specs
            .iter()
            .map(|(fname, fc_idx)| match fc_idx {
                Some(i) => {
                    let fc = &dm.base.formula_constraints[*i];
                    let args: Vec<f64> = fc
                        .args
                        .iter()
                        .map(|&k| fr.point.get(k).copied().unwrap_or(dm.base.initial[k]))
                        .collect();
                    fc.expr.eval(&args, None).0 as f32
                }
                None => {
                    let target_ch = fname.strip_prefix("n_exp_").unwrap_or(fname);
                    ch_yields
                        .as_ref()
                        .and_then(|ys| ys.iter().find(|(c, _)| c == target_ch).map(|(_, y)| *y))
                        .unwrap_or(f64::NAN) as f32
                }
            })
            .collect()
    };
    if need_track {
        let (pv, ev) = eval_wave3_tracked(dm, &best_fit, &tracked_params, &tracked_errors);
        param_rows.push(pv);
        error_rows.push(ev);
    }
    if !inactive_poi_indices.is_empty() {
        inactive_rows.push(eval_inactive(&best_fit));
    }
    if !wave3_func_specs.is_empty() {
        func_rows.push(eval_funcs(&best_fit, &best_combo));
    }

    let warm_start = (!o.start_from_prefit).then_some(best_fit.point.as_slice());
    let fit_point_for_tracking =
        |fixed: &[(String, f64)]| -> Result<(crate::fit::FitResult, Vec<usize>), String> {
            let track_opts = ParametricFitOptions {
                compute_covariance: need_per_row_cov,
                ..ParametricFitOptions::default()
            };
            if floating_discrete {
                let r = discrete::fit_discrete_with(
                    dm,
                    fixed,
                    warm_start,
                    &track_opts,
                    EnvelopeStrategy::Auto,
                    &crate::quiet,
                )?;
                Ok((r.best_fit, r.best_combo))
            } else {
                let fr = parametric::fit_parametric_with(
                    &mat_default,
                    fixed,
                    warm_start,
                    &track_opts,
                    &crate::quiet,
                )?;
                Ok((fr, dm.default_combo()))
            }
        };

    println!("\n --- MultiDimFit ---");
    match algo_str {
        "none" => {
            println!("best fit parameter values: ");
            for (name, &val) in active_pois.iter().zip(&best_poi_vals) {
                println!("   {name} :  {val:+8.3}");
            }
        }
        "fixed" => {
            let fixed_spec: Vec<(String, f64)> = if !o.fixed_point_pois.is_empty() {
                o.fixed_point_pois.clone()
            } else {
                active_pois.iter().map(|p| (p.clone(), 0.0)).collect()
            };
            let (pt_nll, pt_vals, pt_combo, pt_fit) = if floating_discrete {
                let res =
                    discrete::fit_discrete(dm, &fixed_spec, EnvelopeStrategy::Auto, &crate::quiet)?;
                let vals: Vec<f32> = poi_indices
                    .iter()
                    .map(|&idx| res.best_fit.point[idx] as f32)
                    .collect();
                (res.penalized_nll, vals, res.best_combo, res.best_fit)
            } else {
                let res = parametric::fit_parametric(
                    &mat_default,
                    &fixed_spec,
                    Some(&best_fit.point),
                    &crate::quiet,
                )?;
                let vals: Vec<f32> = poi_indices
                    .iter()
                    .map(|&idx| res.point[idx] as f32)
                    .collect();
                let nll = res.nll;
                (nll, vals, dm.default_combo(), res)
            };
            let dnll = pt_nll - best_nll;
            if dnll.is_finite() && dnll < -1e-6 {
                eprintln!(
                    "combine: warning (MultiDimFit): fixed point dropped below the reported global minimum (deltaNLL = {:.6}); best fit may be a local minimum",
                    dnll
                );
            }
            let q = 2.0 * norm_sf((2.0 * dnll).max(0.0).sqrt());
            println!(
                "fixed point deltaNLL = {} (2*deltaNLL = {})",
                g(dnll, 6),
                g(2.0 * dnll, 6)
            );
            poi_rows.push(pt_vals);
            dnll_rows.push(dnll as f32);
            q_rows.push(q as f32);
            combo_rows.push(pt_combo.clone());
            if need_track {
                let (pv, ev) = eval_wave3_tracked(dm, &pt_fit, &tracked_params, &tracked_errors);
                param_rows.push(pv);
                error_rows.push(ev);
            }
            if !inactive_poi_indices.is_empty() {
                inactive_rows.push(eval_inactive(&pt_fit));
            }
            if !wave3_func_specs.is_empty() {
                func_rows.push(eval_funcs(&pt_fit, &pt_combo));
            }
        }
        "impact" => {
            let (nuis_name, nuis_idx) = impact_nuis.as_ref().ok_or_else(|| {
                "MultiDimFit --algo impact: missing nuisance parameter".to_string()
            })?;
            let nuis_best = best_fit.point[*nuis_idx];
            impact_nuis_rows.push(nuis_best as f32);
            let (nuis_lo, nuis_hi) = if floating_discrete {
                let df_best =
                    discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &crate::quiet)?;
                let ((lo_x, _), (hi_x, _)) = discrete_poi_interval(
                    dm,
                    nuis_name,
                    &df_best,
                    DELTA_NLL_1SIGMA,
                    EnvelopeStrategy::Auto,
                )?;
                (lo_x, hi_x)
            } else {
                let singles = parametric::singles_parametric(
                    &mat_default,
                    std::slice::from_ref(nuis_name),
                    &[],
                    &crate::quiet,
                )?;
                (singles[0].lo_68, singles[0].hi_68)
            };
            println!(
                "Impact of {nuis_name} ({:+.3} / {:+.3} / {:+.3}):",
                nuis_lo, nuis_best, nuis_hi
            );
            for &nval in &[nuis_lo, nuis_hi] {
                let (fr, combo, pt_nll) = if floating_discrete {
                    let r = discrete::fit_discrete_with(
                        dm,
                        &[(nuis_name.clone(), nval)],
                        warm_start,
                        &ParametricFitOptions::default(),
                        EnvelopeStrategy::Auto,
                        &crate::quiet,
                    )?;
                    (r.best_fit, r.best_combo, r.penalized_nll)
                } else {
                    let fr = parametric::fit_parametric(
                        &mat_default,
                        &[(nuis_name.clone(), nval)],
                        warm_start,
                        &crate::quiet,
                    )?;
                    let nll = fr.nll;
                    (fr, dm.default_combo(), nll)
                };
                let pvals: Vec<f32> = poi_indices
                    .iter()
                    .map(|&idx| fr.point[idx] as f32)
                    .collect();
                poi_rows.push(pvals);
                impact_nuis_rows.push(nval as f32);
                dnll_rows.push((pt_nll - best_nll).max(0.0) as f32);
                q_rows.push(0.32f32);
                combo_rows.push(combo.clone());
                if need_track {
                    let (pv, ev) = eval_wave3_tracked(dm, &fr, &tracked_params, &tracked_errors);
                    param_rows.push(pv);
                    error_rows.push(ev);
                }
                if !inactive_poi_indices.is_empty() {
                    inactive_rows.push(eval_inactive(&fr));
                }
                if !wave3_func_specs.is_empty() {
                    func_rows.push(eval_funcs(&fr, &combo));
                }
            }
        }
        "singles" => {
            println!("best fit parameter values and profile-likelihood uncertainties: ");
            let mut push_interval = |k: usize,
                                     pname: &str,
                                     lo_x: f64,
                                     hi_x: f64,
                                     lo_c: Vec<usize>,
                                     hi_c: Vec<usize>,
                                     q_abs: f32|
             -> Result<(), String> {
                let mut lo_row: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                lo_row[k] = lo_x as f32;
                poi_rows.push(lo_row);
                dnll_rows.push(0.0);
                q_rows.push(-q_abs);
                combo_rows.push(lo_c);

                let mut hi_row: Vec<f32> = best_poi_vals.iter().map(|&v| v as f32).collect();
                hi_row[k] = hi_x as f32;
                poi_rows.push(hi_row);
                dnll_rows.push(0.0);
                q_rows.push(q_abs);
                combo_rows.push(hi_c);

                if need_per_row_fits {
                    for &x in &[lo_x, hi_x] {
                        let (fr, rc) = fit_point_for_tracking(&[(pname.to_string(), x)])?;
                        if need_track {
                            let (pv, ev) =
                                eval_wave3_tracked(dm, &fr, &tracked_params, &tracked_errors);
                            param_rows.push(pv);
                            error_rows.push(ev);
                        }
                        if !inactive_poi_indices.is_empty() {
                            inactive_rows.push(eval_inactive(&fr));
                        }
                        if !wave3_func_specs.is_empty() {
                            func_rows.push(eval_funcs(&fr, &rc));
                        }
                    }
                }
                Ok(())
            };
            if o.minos.eq_ignore_ascii_case("none") {
                for (k, pname) in active_pois.iter().enumerate() {
                    let best_v = best_poi_vals[k];
                    let (lo_b, hi_b) = dm.base.bounds[poi_indices[k]];
                    let err = best_fit
                        .names
                        .iter()
                        .position(|n| n == pname)
                        .map(|pos| best_fit.errors[pos])
                        .filter(|e| e.is_finite() && *e >= 0.0)
                        .unwrap_or(0.0);
                    let lo68_x = (best_v - err).max(lo_b);
                    let hi68_x = (best_v + err).min(hi_b);
                    println!(
                        "   {pname} :  {best_v:+8.3}   {:+6.3}/{:+6.3} (68% Hesse)",
                        -(best_v - lo68_x).max(0.0),
                        (hi68_x - best_v).max(0.0)
                    );
                    push_interval(
                        k,
                        pname,
                        lo68_x,
                        hi68_x,
                        best_combo.clone(),
                        best_combo.clone(),
                        0.32,
                    )?;
                    if o.do95 {
                        let e95 = 1.959_963_984_540_054 * err;
                        let lo95_x = (best_v - e95).max(lo_b);
                        let hi95_x = (best_v + e95).min(hi_b);
                        push_interval(
                            k,
                            pname,
                            lo95_x,
                            hi95_x,
                            best_combo.clone(),
                            best_combo.clone(),
                            0.05,
                        )?;
                    }
                }
            } else if floating_discrete {
                let df_best =
                    discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &crate::quiet)?;
                for (k, pname) in active_pois.iter().enumerate() {
                    let best_v = best_poi_vals[k];
                    let ((lo68_x, lo68_c), (hi68_x, hi68_c)) = discrete_poi_interval(
                        dm,
                        pname,
                        &df_best,
                        DELTA_NLL_1SIGMA,
                        EnvelopeStrategy::Auto,
                    )?;
                    let err_lo = (best_v - lo68_x).max(0.0);
                    let err_hi = (hi68_x - best_v).max(0.0);
                    println!(
                        "   {pname} :  {best_v:+8.3}   {:+6.3}/{:+6.3} (68%)",
                        -err_lo, err_hi
                    );
                    push_interval(k, pname, lo68_x, hi68_x, lo68_c, hi68_c, 0.32)?;

                    if o.do95 {
                        let ((lo95_x, lo95_c), (hi95_x, hi95_c)) = discrete_poi_interval(
                            dm,
                            pname,
                            &df_best,
                            DELTA_NLL_95_1D,
                            EnvelopeStrategy::Auto,
                        )?;
                        let err_lo95 = (best_v - lo95_x).max(0.0);
                        let err_hi95 = (hi95_x - best_v).max(0.0);
                        println!(
                            "   {pname} :  {best_v:+8.3}   {:+6.3}/{:+6.3} (95%)",
                            -err_lo95, err_hi95
                        );
                        push_interval(k, pname, lo95_x, hi95_x, lo95_c, hi95_c, 0.05)?;
                    }
                }
            } else {
                let singles =
                    parametric::singles_parametric(&mat_default, &active_pois, &[], &crate::quiet)?;
                let def_c = dm.default_combo();
                for (k, iv) in singles.iter().enumerate() {
                    println!(
                        "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (68%)",
                        iv.name, iv.best, -iv.err_lo_68, iv.err_hi_68
                    );
                    push_interval(
                        k,
                        &iv.name,
                        iv.lo_68,
                        iv.hi_68,
                        def_c.clone(),
                        def_c.clone(),
                        0.32,
                    )?;
                    if o.do95 {
                        println!(
                            "   {} :  {:+8.3}   {:+6.3}/{:+6.3} (95%)",
                            iv.name,
                            iv.best,
                            -(iv.best - iv.lo_95).max(0.0),
                            (iv.hi_95 - iv.best).max(0.0)
                        );
                        push_interval(
                            k,
                            &iv.name,
                            iv.lo_95,
                            iv.hi_95,
                            def_c.clone(),
                            def_c.clone(),
                            0.05,
                        )?;
                    }
                }
            }
        }
        "grid" => {
            if active_pois.len() == 1 {
                let pname = &active_pois[0];
                let idx = poi_indices[0];
                let (a, b) = dm.base.bounds[idx];
                if !a.is_finite() || !b.is_finite() {
                    return Err(format!(
                        "MultiDimFit --algo grid requires finite bounds on POI '{pname}' (use --rMin/--rMax or --setParameterRanges {pname}=lo,hi)"
                    ));
                }
                let n_pts = o.grid_points.first().copied().unwrap_or(o.points);
                let xs = build_1d_grid_points(a, b, best_poi_vals[0], n_pts, o);
                if floating_discrete {
                    if need_per_row_fits {
                        let scan_opts = ParametricFitOptions {
                            compute_covariance: need_per_row_cov,
                            ..ParametricFitOptions::default()
                        };
                        let evals: Vec<(f64, DiscreteFitResult)> = xs
                            .par_iter()
                            .map(|&x| -> Result<(f64, DiscreteFitResult), String> {
                                let r = discrete::fit_discrete_with(
                                    dm,
                                    &[(pname.clone(), x)],
                                    Some(&best_fit.point),
                                    &scan_opts,
                                    EnvelopeStrategy::Auto,
                                    &crate::quiet,
                                )?;
                                Ok((x, r))
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let mut min_nll = best_nll;
                        for (_, r) in &evals {
                            if r.penalized_nll.is_finite() && r.penalized_nll < min_nll {
                                min_nll = r.penalized_nll;
                            }
                        }
                        best_nll = min_nll;
                        for (x, r) in &evals {
                            let dnll = (r.penalized_nll - best_nll).max(0.0);
                            let q = 2.0 * norm_sf((2.0 * dnll).sqrt());
                            poi_rows.push(vec![*x as f32]);
                            dnll_rows.push(dnll as f32);
                            q_rows.push(q as f32);
                            combo_rows.push(r.best_combo.clone());
                            if need_track {
                                let (pv, ev) = eval_wave3_tracked(
                                    dm,
                                    &r.best_fit,
                                    &tracked_params,
                                    &tracked_errors,
                                );
                                param_rows.push(pv);
                                error_rows.push(ev);
                            }
                            if !inactive_poi_indices.is_empty() {
                                inactive_rows.push(eval_inactive(&r.best_fit));
                            }
                            if !wave3_func_specs.is_empty() {
                                func_rows.push(eval_funcs(&r.best_fit, &r.best_combo));
                            }
                        }
                        println!(
                            "1D discrete envelope grid on {pname}: {} points, best = {}",
                            evals.len(),
                            g(best_poi_vals[0], 6)
                        );
                    } else {
                        let scan = discrete::profile_envelope_1d(
                            dm,
                            pname,
                            &xs,
                            &[],
                            EnvelopeStrategy::Auto,
                            &crate::quiet,
                        )?;
                        let updated_best_val = scan.best_fit.best_fit.point[idx];
                        poi_rows[0] = vec![updated_best_val as f32];
                        combo_rows[0] = scan.best_fit.best_combo.clone();
                        best_nll = scan.best_fit.penalized_nll;
                        for pt in &scan.points {
                            let dnll = 0.5 * pt.delta_2nll;
                            let q = 2.0 * norm_sf(pt.delta_2nll.max(0.0).sqrt());
                            poi_rows.push(vec![pt.poi_val as f32]);
                            dnll_rows.push(dnll as f32);
                            q_rows.push(q as f32);
                            combo_rows.push(pt.winning_combo.clone());
                        }
                        println!(
                            "1D discrete envelope grid on {pname}: {} points, best = {} (winner: {})",
                            scan.points.len(),
                            g(updated_best_val, 6),
                            scan.best_fit.best_labels.join(" / ")
                        );
                    }
                } else if need_per_row_fits {
                    let scan_opts = ParametricFitOptions {
                        compute_covariance: need_per_row_cov,
                        ..ParametricFitOptions::default()
                    };
                    let evals: Vec<(f64, crate::fit::FitResult)> = xs
                        .par_iter()
                        .map(|&x| -> Result<(f64, crate::fit::FitResult), String> {
                            let r = parametric::fit_parametric_with(
                                &mat_default,
                                &[(pname.clone(), x)],
                                Some(&best_fit.point),
                                &scan_opts,
                                &crate::quiet,
                            )?;
                            Ok((x, r))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let mut min_nll = best_nll;
                    for (_, r) in &evals {
                        if r.nll.is_finite() && r.nll < min_nll {
                            min_nll = r.nll;
                        }
                    }
                    best_nll = min_nll;
                    let def_c = dm.default_combo();
                    for (x, r) in &evals {
                        let dnll = if r.nll.is_finite() {
                            (r.nll - best_nll).max(0.0)
                        } else {
                            f64::NAN
                        };
                        let q = if dnll.is_finite() {
                            2.0 * norm_sf((2.0 * dnll).sqrt())
                        } else {
                            f64::NAN
                        };
                        poi_rows.push(vec![*x as f32]);
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(def_c.clone());
                        if need_track {
                            let (pv, ev) =
                                eval_wave3_tracked(dm, r, &tracked_params, &tracked_errors);
                            param_rows.push(pv);
                            error_rows.push(ev);
                        }
                        if !inactive_poi_indices.is_empty() {
                            inactive_rows.push(eval_inactive(r));
                        }
                        if !wave3_func_specs.is_empty() {
                            func_rows.push(eval_funcs(r, &def_c));
                        }
                    }
                    println!(
                        "1D parametric grid on {pname}: {} points, best = {}",
                        xs.len(),
                        g(best_poi_vals[0], 6)
                    );
                } else {
                    let pts = parametric::profile_nll_1d_parametric(
                        &mat_default,
                        pname,
                        &xs,
                        &[],
                        &crate::quiet,
                    )?;
                    let def_c = dm.default_combo();
                    for (x, two_dnll, _) in pts {
                        let dnll = 0.5 * two_dnll;
                        let q = 2.0 * norm_sf(two_dnll.max(0.0).sqrt());
                        poi_rows.push(vec![x as f32]);
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(def_c.clone());
                    }
                    println!(
                        "1D parametric grid on {pname}: {} points, best = {}",
                        xs.len(),
                        g(best_poi_vals[0], 6)
                    );
                }
            } else {
                // Multi-dimensional Cartesian grid
                let per_axis = if !o.grid_points.is_empty() {
                    if o.grid_points.len() == active_pois.len() {
                        o.grid_points.clone()
                    } else {
                        vec![o.grid_points[0]; active_pois.len()]
                    }
                } else {
                    let side = ((o.points as f64)
                        .powf(1.0 / active_pois.len() as f64)
                        .round() as usize)
                        .max(2);
                    vec![side; active_pois.len()]
                };
                let mut specs = Vec::with_capacity(active_pois.len());
                for (k, pname) in active_pois.iter().enumerate() {
                    let (a, b) = dm.base.bounds[poi_indices[k]];
                    if !a.is_finite() || !b.is_finite() {
                        return Err(format!(
                            "MultiDimFit --algo grid requires finite bounds on POI '{pname}' (use --setParameterRanges {pname}=lo,hi)"
                        ));
                    }
                    specs.push(ParametricPoiSpec {
                        name: pname.clone(),
                        min: a,
                        max: b,
                        n_points: per_axis[k],
                    });
                }
                let build_cartesian_coords = || -> Vec<Vec<f64>> {
                    let mut coords: Vec<Vec<f64>> = vec![Vec::new()];
                    for spec in &specs {
                        let axis: Vec<f64> = if spec.n_points <= 1 {
                            vec![0.5 * (spec.min + spec.max)]
                        } else {
                            (0..spec.n_points)
                                .map(|i| {
                                    spec.min
                                        + (spec.max - spec.min)
                                            * (i as f64 / (spec.n_points - 1) as f64)
                                })
                                .collect()
                        };
                        let mut next = Vec::with_capacity(coords.len() * axis.len());
                        for prefix in &coords {
                            for &v in &axis {
                                let mut row = prefix.clone();
                                row.push(v);
                                next.push(row);
                            }
                        }
                        coords = next;
                    }
                    coords
                };
                if !floating_discrete && !need_per_row_fits {
                    let grid = parametric::multidim_grid_parametric(
                        &mat_default,
                        &specs,
                        &[],
                        &crate::quiet,
                    )?;
                    best_nll = grid.best_fit.nll;
                    let def_c = dm.default_combo();
                    for pt in &grid.points {
                        poi_rows.push(pt.poi_values.iter().map(|&v| v as f32).collect());
                        dnll_rows.push(pt.delta_nll as f32);
                        q_rows.push(pt.quantile_expected as f32);
                        combo_rows.push(def_c.clone());
                    }
                    println!("Multi-POI parametric grid: {} points", grid.points.len());
                } else if !floating_discrete {
                    let coords = build_cartesian_coords();
                    let scan_opts = ParametricFitOptions {
                        compute_covariance: need_per_row_cov,
                        ..ParametricFitOptions::default()
                    };
                    let evals: Vec<(Vec<f64>, crate::fit::FitResult)> = coords
                        .par_iter()
                        .map(
                            |coord| -> Result<(Vec<f64>, crate::fit::FitResult), String> {
                                let fixed: Vec<(String, f64)> = active_pois
                                    .iter()
                                    .zip(coord)
                                    .map(|(n, &v)| (n.clone(), v))
                                    .collect();
                                let r = parametric::fit_parametric_with(
                                    &mat_default,
                                    &fixed,
                                    Some(&best_fit.point),
                                    &scan_opts,
                                    &crate::quiet,
                                )?;
                                Ok((coord.clone(), r))
                            },
                        )
                        .collect::<Result<Vec<_>, _>>()?;
                    let min_nll = evals
                        .iter()
                        .map(|(_, r)| r.nll)
                        .filter(|v| v.is_finite())
                        .fold(best_nll, f64::min);
                    best_nll = min_nll;
                    let def_c = dm.default_combo();
                    let ndof = active_pois.len();
                    for (coord, r) in evals {
                        let dnll = (r.nll - best_nll).max(0.0);
                        let q = multidim::chi2_pvalue(2.0 * dnll, ndof);
                        poi_rows.push(coord.iter().map(|&v| v as f32).collect());
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(def_c.clone());
                        if need_track {
                            let (pv, ev) =
                                eval_wave3_tracked(dm, &r, &tracked_params, &tracked_errors);
                            param_rows.push(pv);
                            error_rows.push(ev);
                        }
                        if !inactive_poi_indices.is_empty() {
                            inactive_rows.push(eval_inactive(&r));
                        }
                        if !wave3_func_specs.is_empty() {
                            func_rows.push(eval_funcs(&r, &def_c));
                        }
                    }
                    println!("Multi-POI parametric grid: {} points", coords.len());
                } else {
                    let coords = build_cartesian_coords();
                    let fast_opts = ParametricFitOptions {
                        compute_covariance: need_per_row_cov,
                        ..ParametricFitOptions::default()
                    };
                    let evals: Vec<(Vec<f64>, DiscreteFitResult)> = coords
                        .par_iter()
                        .map(|coord| -> Result<(Vec<f64>, DiscreteFitResult), String> {
                            let fixed: Vec<(String, f64)> = active_pois
                                .iter()
                                .zip(coord)
                                .map(|(n, &v)| (n.clone(), v))
                                .collect();
                            let r = discrete::fit_discrete_with(
                                dm,
                                &fixed,
                                Some(&best_fit.point),
                                &fast_opts,
                                EnvelopeStrategy::Auto,
                                &crate::quiet,
                            )?;
                            Ok((coord.clone(), r))
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let min_nll = evals
                        .iter()
                        .map(|(_, r)| r.penalized_nll)
                        .filter(|v| v.is_finite())
                        .fold(best_nll, f64::min);
                    best_nll = min_nll;
                    for (coord, r) in evals {
                        let dnll = (r.penalized_nll - best_nll).max(0.0);
                        let q = 2.0 * norm_sf((2.0 * dnll).sqrt());
                        poi_rows.push(coord.iter().map(|&v| v as f32).collect());
                        dnll_rows.push(dnll as f32);
                        q_rows.push(q as f32);
                        combo_rows.push(r.best_combo);
                        if need_track {
                            let (pv, ev) = eval_wave3_tracked(
                                dm,
                                &r.best_fit,
                                &tracked_params,
                                &tracked_errors,
                            );
                            param_rows.push(pv);
                            error_rows.push(ev);
                        }
                        if !inactive_poi_indices.is_empty() {
                            inactive_rows.push(eval_inactive(&r.best_fit));
                        }
                        if !wave3_func_specs.is_empty() {
                            let c_ref = combo_rows.last().map(Vec::as_slice).unwrap_or(&[]);
                            func_rows.push(eval_funcs(&r.best_fit, c_ref));
                        }
                    }
                    println!("Multi-POI discrete envelope grid: {} points", coords.len());
                }
            }
        }
        _ => unreachable!(),
    }

    if o.save_nll {
        println!("   nll0 = {}, nll = {}", g(nll0, 6), g(best_nll - nll0, 6));
    }
    let base: Vec<(f64, f64, i32, f32)> = q_rows.iter().map(|&q| (0.0, 0.0, toy, q)).collect();
    let mut tree = limit_tree(&base, mh(o), o.seed);
    for (k, pname) in active_pois.iter().enumerate() {
        tree.columns.push((
            pname.clone(),
            Column::F32(poi_rows.iter().map(|r| r[k]).collect()),
        ));
    }
    if let Some((nuis_name, _)) = &impact_nuis {
        if !tree.columns.iter().any(|(n, _)| n == nuis_name) {
            tree.columns
                .push((nuis_name.clone(), Column::F32(impact_nuis_rows)));
        }
    }
    for (col_i, &idx) in inactive_poi_indices.iter().enumerate() {
        let pname = &dm.base.names[idx];
        if !tree.columns.iter().any(|(n, _)| n == pname) {
            tree.columns.push((
                pname.clone(),
                Column::F32(
                    inactive_rows
                        .iter()
                        .map(|r| r.get(col_i).copied().unwrap_or(f32::NAN))
                        .collect(),
                ),
            ));
        }
    }
    for (col_i, (fname, _)) in wave3_func_specs.iter().enumerate() {
        if !tree.columns.iter().any(|(n, _)| n == fname) {
            tree.columns.push((
                fname.clone(),
                Column::F32(
                    func_rows
                        .iter()
                        .map(|r| r.get(col_i).copied().unwrap_or(f32::NAN))
                        .collect(),
                ),
            ));
        }
    }
    tree.columns
        .push(("deltaNLL".into(), Column::F32(dnll_rows)));
    if o.save_nll {
        // Combine v10.3.1 convention (`CLI-09`): constant `nll = best_nll - nll0`, `abs NLL = nll0 + nll + deltaNLL`.
        tree.columns.push((
            "nll".into(),
            Column::F32(vec![(best_nll - nll0) as f32; base.len()]),
        ));
        tree.columns
            .push(("nll0".into(), Column::F32(vec![nll0 as f32; base.len()])));
    }
    append_wave3_extra_branches_with_tracked(
        &mut tree,
        o,
        dm,
        (!dm.slots.is_empty()).then_some(&combo_rows),
        Some(&best_fit),
        need_track.then_some((param_rows.as_slice(), error_rows.as_slice())),
    )?;
    let root_path = file_name(o, "MultiDimFit");
    write_result(&root_path, tree)
}
