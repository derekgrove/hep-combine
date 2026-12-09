//! `MultiDimFit` CLI handlers across binned ([`Model`]), parametric
//! ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`]) models.

use hep_root::write::Column;
use rayon::prelude::*;

use crate::discrete::{self, DiscreteFitResult, DiscreteModel, EnvelopeStrategy};
use crate::fit::fit;
use crate::model::Model;
use crate::multidim::{self, MultiDimAlgo, MultiDimOptions, DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use crate::parametric::{self, ParametricFitOptions, ParametricPoiSpec};
use crate::pyfmt::g;
use crate::quirks::QuirkTracker;
use crate::roots::brentq;
use crate::stats::{self, norm_sf};

use super::options::{
    eval_tracked, eval_wave3_tracked, r_stranded, resolve_tracked, resolve_wave3_tracked,
    save_workspace_snapshot, Options, SelectorFlag,
};
use super::root_out::{
    active_i_toy, append_extra_limit_branches, append_wave3_extra_branches_with_tracked, file_name,
    limit_tree, mdf_tree, mdf_tree_multi, mh, write_result,
};
use super::wave4::{has_floating_discrete, materialize_locked};
use super::{
    check_fit_quality, check_profile_best_fit, combine_warn_log, interval_rise, only_r_floats,
    r_interval, with_r_range, ROBUST_FIT_UNFOUND,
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

/// Like [`r_interval`], with explicit `Q006` disjoint-68%-interval detection on the lower side for
/// `MultiDimFit --algo singles`:
/// - `Strict`: reports the nearest lower crossing to `best` (matching Combine) and emits `[quirk Q006]`.
/// - `Safe`: reports the outermost lower crossing with an explicit `[quirk Q006 (safe)]` notice.
fn r_interval_singles(
    model: &Model,
    r_hat: f64,
    rise: f64,
    quirks: &QuirkTracker,
) -> Result<(f64, f64), String> {
    let (lo_dist, hi_dist) = r_interval(model, r_hat, rise)?;
    let (bottom, _) = model.bounds[model.primary_poi()];
    let mut p = stats::Profile::new(model);
    let best = p.best_r;
    let target = 2.0 * rise;
    let search_lo = if bottom.is_finite() {
        bottom
    } else {
        (r_hat - lo_dist).min(best - 1.0)
    };
    if best - search_lo <= 1e-4 {
        return Ok((lo_dist, hi_dist));
    }
    // Sample a 32-segment grid on [search_lo, best] to detect any disjoint lower island where
    // `q(r) - target` crosses downward (> 0 -> <= 0) more than once.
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
    if downward_brackets.len() >= 2 {
        let (outer_a, outer_b) = downward_brackets[0];
        if let Some(&(near_a, near_b)) = downward_brackets.last() {
            let mut f_root = |r: f64| p.q(r) - target;
            let lo_outer =
                brentq(&mut f_root, outer_a, outer_b, 1e-6, 1e-6, 100).unwrap_or(r_hat - lo_dist);
            let lo_nearest =
                brentq(&mut f_root, near_a, near_b, 1e-6, 1e-6, 100).unwrap_or(r_hat - lo_dist);
            if (lo_nearest - lo_outer).abs() > 1e-4 {
                if quirks.is_strict() {
                    quirks.emit("Q006");
                    return Ok(((r_hat - lo_nearest).max(0.0), hi_dist));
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
                    return Ok(((r_hat - lo_outer).max(0.0), hi_dist));
                }
            }
        }
    }
    Ok((lo_dist, hi_dist))
}

/// Binned `MultiDimFit` CLI entry point (legacy 1D fast path + full 10-algorithm multi-POI engine).
pub(super) fn multidimfit(model: &Model, o: &Options, card_path: &str) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    r_stranded(model, o)?;
    let mut m = model.clone();
    with_r_range(&mut m, o);
    let tracked_params = resolve_tracked(&m, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_tracked(&m, &o.track_errors, SelectorFlag::TrackErrors)?;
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

    // Preserve exact Combine 1D `none`/`singles`/`grid` edge-case behavior (`--points 0`, `ROBUST_FIT_UNFOUND`,
    // `MINIMIZER_no_analytic` level split, `squareDistPoiStep` around `best`) on single-POI cards without Wave 2 flags.
    let use_legacy_1d = m.pois.len() == 1
        && o.mdf_parameters.is_empty()
        && !o.fast_scan
        && !o.float_other_pois
        && !o.save_inactive_poi
        && !o.skip_initial_fit
        && !o.do95
        && o.auto_bounds_pois.is_empty()
        && o.auto_max_pois.is_empty()
        && o.grid_points.is_empty()
        && matches!(algo_str, "none" | "singles" | "grid");

    if use_legacy_1d {
        let nll0 = o.rtd.nll_zero_point(&m);
        println!("Doing initial fit: ");
        let mut p = stats::Profile::new(&m);
        if !p.best.converged || !p.best.warnings.is_empty() {
            let _ = check_profile_best_fit("MultiDimFit", &m, None)?;
        }
        check_fit_quality("MultiDimFit", &p.best, Some(&m), false)?;
        let best = p.best_r;
        let nll_best = p.min_nll - nll0;
        let mut rows = vec![(best as f32, 0.0f32, -1.0f32)];
        let mut param_rows: Vec<Vec<f32>> = Vec::new();
        let mut error_rows: Vec<Vec<f32>> = Vec::new();
        if need_track {
            param_rows.push(
                eval_tracked(&m, &p.best, &tracked_params)
                    .into_iter()
                    .map(|(v, _)| v)
                    .collect(),
            );
            error_rows.push(
                eval_tracked(&m, &p.best, &tracked_errors)
                    .into_iter()
                    .map(|(_, e)| e)
                    .collect(),
            );
        }
        let poi_name = m.poi.clone();
        match algo_str {
            "none" => {
                println!("\n --- MultiDimFit ---\nbest fit parameter values: ");
                println!("   {poi_name} :  {best:+8.3}");
            }
            "singles" => {
                let (lo, hi) = if o.robust_fit && only_r_floats(&m, o, &p.best.names)? {
                    eprintln!("{ROBUST_FIT_UNFOUND}");
                    let (bottom, top) = m.bounds[m.primary_poi()];
                    (best - bottom, top - best)
                } else {
                    r_interval_singles(&m, best, interval_rise(o), &o.quirks)?
                };
                println!(
                    "\n --- MultiDimFit ---\nbest fit parameter values and profile-likelihood uncertainties: "
                );
                println!("   {poi_name} :  {:+8.3}   {:+6.3}/{:+6.3} (68%)", best, -lo, hi);
                rows.push(((best - lo) as f32, 0.0, -0.32));
                rows.push(((best + hi) as f32, 0.0, 0.32));
                if need_track {
                    for &x in &[best - lo, best + hi] {
                        let res = fit(&m, &[(poi_name.clone(), x)], Some(&p.best.point), &crate::quiet)?;
                        param_rows.push(
                            eval_tracked(&m, &res, &tracked_params)
                                .into_iter()
                                .map(|(v, _)| v)
                                .collect(),
                        );
                        error_rows.push(
                            eval_tracked(&m, &res, &tracked_errors)
                                .into_iter()
                                .map(|(_, e)| e)
                                .collect(),
                        );
                    }
                }
            }
            "grid" => {
                // the points are in the POI's range, and so is the best fit they are measured from
                let (a, b) = m.bounds[m.primary_poi()];
                if !a.is_finite() || !b.is_finite() {
                    return Err(format!(
                        "MultiDimFit --algo grid requires finite bounds on POI '{poi_name}' (use --setParameterRanges {poi_name}=lo,hi)"
                    ));
                }
                let xs = build_1d_grid_points(a, b, best, o.points, o);
                let mut prev_pt = p.best.point.clone();
                let mut neg_count = 0usize;
                let mut min_dnll = 0.0_f64;
                let mut min_dnll_x = best;
                for x in xs {
                    let d = if need_track {
                        let fixed = [(poi_name.clone(), x)];
                        let mut res = fit(&m, &fixed, Some(&prev_pt), &crate::quiet)?;
                        let alt = fit(&m, &fixed, Some(&p.best.point), &crate::quiet)?;
                        if alt.nll < res.nll {
                            res = alt;
                        }
                        let d = res.nll - p.min_nll;
                        param_rows.push(
                            eval_tracked(&m, &res, &tracked_params)
                                .into_iter()
                                .map(|(v, _)| v)
                                .collect(),
                        );
                        error_rows.push(
                            eval_tracked(&m, &res, &tracked_errors)
                                .into_iter()
                                .map(|(_, e)| e)
                                .collect(),
                        );
                        prev_pt = res.point;
                        d
                    } else {
                        p.nll(x) - p.min_nll
                    };
                    if d.is_finite() && d < -1e-6 {
                        neg_count += 1;
                        if d < min_dnll {
                            min_dnll = d;
                            min_dnll_x = x;
                        }
                    }
                    rows.push((
                        x as f32,
                        d as f32,
                        (2.0 * norm_sf((2.0 * d).max(0.0).sqrt())) as f32,
                    ));
                }
                if neg_count > 0 {
                    eprintln!(
                        "combine: warning (MultiDimFit): {neg_count} grid point(s) dropped below the reported global minimum (min deltaNLL = {:.6} at {poi_name} = {}); best fit at {poi_name} = {} may be a local minimum",
                        min_dnll,
                        g(min_dnll_x, 6),
                        g(best, 6)
                    );
                }
            }
            _ => unreachable!(),
        }
        if o.save_nll {
            println!("   nll0 = {}, nll = {}", g(nll0, 6), g(nll_best, 6));
        }
        let mut tree = mdf_tree(
            &rows,
            &poi_name,
            o,
            toy,
            o.save_nll.then_some((nll_best as f32, nll0 as f32)),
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
        write_result(&root_path, tree)?;
        if o.save_workspace {
            save_workspace_snapshot(&root_path, card_path, &m, Some(&p.best), "MultiDimFit", mh(o))?;
        }
        return Ok(());
    }

    // Full Wave 2 MultiDimFit engine across all 10 algorithms & arbitrary multi-POI dimensions.
    let mut parameters = o.mdf_parameters.clone();
    let algo = match algo_str {
        "none" => MultiDimAlgo::None,
        "singles" => MultiDimAlgo::Singles,
        "grid" => MultiDimAlgo::Grid,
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
    let mut track_param_names: Vec<String> =
        tracked_params.iter().map(|p| p.name(&m).to_string()).collect();
    for ipoi in &inactive_pois {
        if !track_param_names.iter().any(|n| n == ipoi) {
            track_param_names.push(ipoi.clone());
        }
    }

    let mut opts = MultiDimOptions {
        algo,
        parameters,
        float_other_pois: o.float_other_pois,
        cl: if o.cl_given { o.cl } else { multidim::CL_1SIGMA },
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
        track_errors: tracked_errors.iter().map(|p| p.name(&m).to_string()).collect(),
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

    println!("Doing initial fit: ");
    let mut res = multidim::multi_dim_fit(&m, &opts, &combine_warn_log)?;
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
            contour.label = if (orig_cl - multidim::CL_1SIGMA).abs() < 5e-3
                || (orig_cl - 0.68).abs() < 1e-4
            {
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
    if o.save_nll {
        let nll0 = if o.rtd.remove_constant_zero_point {
            0.0
        } else {
            res.nll0
        };
        println!("   nll0 = {}, nll = {}", g(nll0, 6), g(res.best_nll - nll0, 6));
    }

    let mut tree = mdf_tree_multi(&res, o, toy);
    for ipoi in &inactive_pois {
        if !tree.columns.iter().any(|(n, _)| n == ipoi) {
            let fallback = m
                .names
                .iter()
                .position(|n| n == ipoi)
                .and_then(|idx| res.best_fit.point.get(idx).copied())
                .unwrap_or(0.0);
            let col: Vec<f32> = res
                .points
                .iter()
                .map(|pt| {
                    pt.tracked_params
                        .iter()
                        .find(|(n, _)| n == ipoi)
                        .map_or(fallback, |(_, v)| *v) as f32
                })
                .collect();
            tree.columns.push((ipoi.clone(), Column::F32(col)));
        }
    }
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
    write_result(&root_path, tree)?;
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
    if !matches!(algo_str, "none" | "singles" | "grid" | "fixed") {
        return Err(format!(
            "MultiDimFit --algo {algo_str} on parametric/RooWorkspace inputs: supported algorithms are none, singles, grid, fixed"
        ));
    }

    let active_pois: Vec<String> = if !o.mdf_parameters.is_empty() {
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

    let tracked_params = resolve_wave3_tracked(dm, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_wave3_tracked(dm, &o.track_errors, SelectorFlag::TrackErrors)?;
    let need_track = !tracked_params.is_empty() || !tracked_errors.is_empty();
    let inactive_poi_indices: Vec<usize> = if o.save_inactive_poi {
        dm.base
            .pois
            .iter()
            .copied()
            .filter(|idx| !poi_indices.contains(idx))
            .collect()
    } else {
        Vec::new()
    };
    let need_per_row_fits = need_track || !inactive_poi_indices.is_empty();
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

    let eval_inactive = |fr: &crate::fit::FitResult| -> Vec<f32> {
        inactive_poi_indices
            .iter()
            .map(|&idx| {
                fr.point
                    .get(idx)
                    .copied()
                    .unwrap_or(dm.base.initial[idx]) as f32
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

    let fit_point_for_tracking =
        |fixed: &[(String, f64)]| -> Result<crate::fit::FitResult, String> {
            let track_opts = ParametricFitOptions {
                compute_covariance: need_per_row_cov,
                ..ParametricFitOptions::default()
            };
            if floating_discrete {
                let r = discrete::fit_discrete_with(
                    dm,
                    fixed,
                    Some(&best_fit.point),
                    &track_opts,
                    EnvelopeStrategy::Auto,
                    &crate::quiet,
                )?;
                Ok(r.best_fit)
            } else {
                parametric::fit_parametric_with(
                    &mat_default,
                    fixed,
                    Some(&best_fit.point),
                    &track_opts,
                    &crate::quiet,
                )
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
            combo_rows.push(pt_combo);
            if need_track {
                let (pv, ev) = eval_wave3_tracked(dm, &pt_fit, &tracked_params, &tracked_errors);
                param_rows.push(pv);
                error_rows.push(ev);
            }
            if !inactive_poi_indices.is_empty() {
                inactive_rows.push(eval_inactive(&pt_fit));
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
                        let fr = fit_point_for_tracking(&[(pname.to_string(), x)])?;
                        if need_track {
                            let (pv, ev) =
                                eval_wave3_tracked(dm, &fr, &tracked_params, &tracked_errors);
                            param_rows.push(pv);
                            error_rows.push(ev);
                        }
                        if !inactive_poi_indices.is_empty() {
                            inactive_rows.push(eval_inactive(&fr));
                        }
                    }
                }
                Ok(())
            };
            if floating_discrete {
                let df_best = discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &crate::quiet)?;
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
                    println!("   {pname} :  {best_v:+8.3}   {:+6.3}/{:+6.3} (68%)", -err_lo, err_hi);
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
                    let side =
                        ((o.points as f64).powf(1.0 / active_pois.len() as f64).round() as usize)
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
                        .map(|coord| -> Result<(Vec<f64>, crate::fit::FitResult), String> {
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
                        })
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
    tree.columns.push(("deltaNLL".into(), Column::F32(dnll_rows)));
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
