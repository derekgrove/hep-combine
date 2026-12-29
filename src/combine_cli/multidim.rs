//! `MultiDimFit` CLI handlers across binned ([`Model`]), parametric
//! ([`crate::parametric::ParametricModel`]), and discrete-profiling ([`DiscreteModel`]) models.

use hep_root::write::{Column, Tree};
use rayon::prelude::*;

use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::FitResult;
use crate::formula::Expr;
use crate::model::Model;
use crate::multidim::{
    self, MultiDimAlgo, MultiDimOptions, MultiDimPoint, MultiDimResult, DELTA_NLL_1SIGMA,
    DELTA_NLL_95_1D,
};
use crate::parametric::{self, ParametricFitOptions, ParametricPoiSpec};
use crate::pyfmt::g;
use crate::quirks::QuirkTracker;
use crate::roots::brentq;
use crate::selector::ParamRef;
use crate::stats;
use crate::toys::{self, ToyDataset};

use super::options::{
    eval_wave3_tracked, r_stranded, resolve_tracked, resolve_wave3_tracked, select_names,
    selector_tokens, Options, SelectorFlag,
};
use super::root_out::{
    active_i_toy, add_branch, add_index_branches, add_keyword_branches, add_nll_branches,
    limit_tree, LimitRow, Output, Source,
};
use super::wave4::{without_covariance, WorkspaceFit, WorkspaceFitter};
use super::{
    asimov_saved_toy, check_fit_quality, combine_warn_log, effective_crossing_tol, interval_rise,
    only_r_floats, with_r_range, ROBUST_FIT_UNFOUND, SIGMAS_95,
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

/// What `--saveSpecifiedFunc` can name in a binned model.
struct BinnedFunc<'a> {
    name: String,
    value: BinnedValue<'a>,
}

enum BinnedValue<'a> {
    /// An expression of the parameters `args`.
    Expression { expr: &'a Expr, args: &'a [usize] },
    /// The yield of a channel, or of one process in it.
    Yield {
        channel: &'a str,
        process: Option<&'a str>,
    },
}

impl BinnedFunc<'_> {
    fn eval(&self, model: &Model, params: &[f64]) -> f64 {
        match &self.value {
            BinnedValue::Expression { expr, args } => {
                let args: Vec<f64> = args.iter().map(|&k| params[k]).collect();
                expr.eval(&args, None).0
            }
            BinnedValue::Yield { channel, process } => {
                let yields = model.cell_yields(params);
                yields
                    .into_iter()
                    .enumerate()
                    .filter(|&(c, _)| {
                        model.channel_of[model.cell_bin[c]] == *channel
                            && process.is_none_or(|p| model.cells[c].1 == p)
                    })
                    .map(|(_, y)| y)
                    .sum()
            }
        }
    }
}

/// Everything `--saveSpecifiedFunc` can name: the card's formulas, yield expressions and formula constraints, and the
/// yields `n_exp_bin<channel>_proc_<process>` and `n_exp_bin<channel>`. A name taken by one is not given to a later one.
fn catalog_binned_funcs(model: &Model) -> Vec<BinnedFunc<'_>> {
    let expression = |name: &str, expr, args| BinnedFunc {
        name: name.to_string(),
        value: BinnedValue::Expression { expr, args },
    };
    let formulas = model.formulas.iter();
    let yields = model.yield_exprs.iter();
    let constraints = model.formula_constraints.iter();
    let mut all: Vec<BinnedFunc> = formulas
        .map(|f| expression(&f.name, &f.expr, &f.args[..]))
        .chain(yields.map(|y| expression(&y.name, &y.expr, &y.args[..])))
        .chain(constraints.map(|c| expression(&c.name, &c.expr, &c.args[..])))
        .collect();
    let mut channels: Vec<&str> = Vec::new();
    for channel in &model.channel_of {
        if !channels.contains(&channel.as_str()) {
            channels.push(channel);
        }
    }
    for channel in channels {
        let mut processes: Vec<&str> = Vec::new();
        for (c, (_, process)) in model.cells.iter().enumerate() {
            let here = model.channel_of[model.cell_bin[c]] == channel;
            if here && !processes.contains(&process.as_str()) {
                processes.push(process);
            }
        }
        all.extend(processes.into_iter().map(|process| BinnedFunc {
            name: format!("n_exp_bin{channel}_proc_{process}"),
            value: BinnedValue::Yield {
                channel,
                process: Some(process),
            },
        }));
        all.push(BinnedFunc {
            name: format!("n_exp_bin{channel}"),
            value: BinnedValue::Yield {
                channel,
                process: None,
            },
        });
    }
    let mut named = std::collections::HashSet::new();
    all.retain(|func| named.insert(func.name.clone()));
    all
}

fn select_binned_funcs<'a>(
    model: &'a Model,
    exprs: &[String],
) -> Result<Vec<BinnedFunc<'a>>, String> {
    if exprs.is_empty() {
        return Ok(Vec::new());
    }
    let catalog = catalog_binned_funcs(model);
    let names: Vec<String> = catalog.iter().map(|f| f.name.clone()).collect();
    let picked = select_names(&names, exprs, SelectorFlag::SaveSpecifiedFunc)?;
    let mut catalog: Vec<Option<BinnedFunc>> = catalog.into_iter().map(Some).collect();
    Ok(picked.iter().filter_map(|&k| catalog[k].take()).collect())
}

/// Refuse a discrete index named by `--saveSpecifiedIndex`: a binned model has none, which a pattern may find out.
fn validate_binned_specified_indices(exprs: &[String]) -> Result<(), String> {
    for token in selector_tokens(exprs) {
        let token = token?;
        let is_pattern = token == "all"
            || token.starts_with("rgx{")
            || token.starts_with("var{")
            || token.contains('*')
            || token.contains('?');
        if !is_pattern {
            return Err(SelectorFlag::SaveSpecifiedIndex.unknown(token));
        }
    }
    Ok(())
}

fn named(values: &[(String, f64)], name: &str) -> Option<f64> {
    values.iter().find(|(n, _)| n == name).map(|(_, v)| *v)
}

fn reconstruct_point_params(model: &Model, res: &MultiDimResult, pt: &MultiDimPoint) -> Vec<f64> {
    let mut params = res.best_fit.point.clone();
    let pois = res.poi_names.iter().zip(&pt.poi_values);
    let tracked = pt.tracked_params.iter().map(|(name, value)| (name, value));
    for (name, value) in pois.chain(tracked) {
        if let Some(idx) = model.names.iter().position(|n| n == name) {
            params[idx] = *value;
        }
    }
    params
}

/// `--minos none`: give the intervals of `--algo singles` and `mus` the errors of the fit's covariance.
fn apply_minos_none_to_singles(model: &Model, res: &mut MultiDimResult) {
    if !matches!(res.algo, MultiDimAlgo::Singles | MultiDimAlgo::Mus) {
        return;
    }
    let Some(best) = res.points.first().cloned() else {
        return;
    };
    let mut points = vec![best.clone()];
    for (k, iv) in res.singles_intervals.iter_mut().enumerate() {
        let Some(pidx) = model.names.iter().position(|n| n == &iv.name) else {
            continue;
        };
        let (lo_b, hi_b) = model.bounds[pidx];
        let err = hesse_error(&res.best_fit, &iv.name);
        let mut push_end = |value: f64, quantile_expected: f64| {
            let mut poi_values = res.best_poi_values.clone();
            if let Some(poi) = poi_values.get_mut(k) {
                *poi = value;
            }
            points.push(MultiDimPoint {
                poi_values,
                nll: res.best_nll,
                delta_nll: 0.0,
                quantile_expected,
                converged: true,
                ..best.clone()
            });
        };
        iv.lo_68 = (iv.best - err).max(lo_b);
        iv.hi_68 = (iv.best + err).min(hi_b);
        iv.err_lo_68 = (iv.best - iv.lo_68).max(0.0);
        iv.err_hi_68 = (iv.hi_68 - iv.best).max(0.0);
        push_end(iv.lo_68, -0.32);
        push_end(iv.hi_68, 0.32);
        if let Some((lo_95, hi_95)) = iv.interval_95.as_mut() {
            let err_95 = SIGMAS_95 * err;
            *lo_95 = (iv.best - err_95).max(lo_b);
            *hi_95 = (iv.best + err_95).min(hi_b);
            push_end(*lo_95, -0.05);
            push_end(*hi_95, 0.05);
        }
    }
    res.points = points;
}

/// The error of `name` in `fit`, 0 where the fit has none.
fn hesse_error(fit: &FitResult, name: &str) -> f64 {
    fit.names
        .iter()
        .position(|n| n == name)
        .map(|at| fit.errors[at])
        .filter(|e| e.is_finite() && *e >= 0.0)
        .unwrap_or(0.0)
}

/// The algorithm of a binned run, `--algo` or what `--fromfile` implies. `--algo impact` takes its nuisance out of
/// `parameters`.
fn binned_algo(
    m: &Model,
    o: &Options,
    parameters: &mut Vec<String>,
) -> Result<MultiDimAlgo, String> {
    let name = match (o.algo.as_str(), &o.from_file) {
        ("", Some(_)) => "fromfile",
        ("", None) => "none",
        (given, _) => given,
    };
    Ok(match name {
        "none" => MultiDimAlgo::None,
        "singles" => MultiDimAlgo::Singles,
        "grid" if is_zero_point_grid(o) => {
            let scanned: Vec<usize> = if parameters.is_empty() {
                m.pois.clone()
            } else {
                let index = |name: &String| {
                    let at = m.names.iter().position(|n| n == name);
                    at.ok_or_else(|| format!("MultiDimFit: unknown parameter '{name}'"))
                };
                parameters.iter().map(index).collect::<Result<_, _>>()?
            };
            for idx in scanned {
                let (a, b) = m.bounds[idx];
                if !a.is_finite() || !b.is_finite() || b <= a {
                    return Err(format!(
                        "MultiDimFit --algo grid requires finite bounds on POI '{}' (use --setParameterRanges {}=lo,hi)",
                        m.names[idx], m.names[idx]
                    ));
                }
            }
            MultiDimAlgo::None
        }
        "grid" => MultiDimAlgo::Grid,
        "cross" => MultiDimAlgo::Cross,
        "contour2d" => MultiDimAlgo::Contour2D,
        "random" => MultiDimAlgo::Random,
        "fixed" => MultiDimAlgo::Fixed,
        "fromfile" => {
            let path = o
                .from_file
                .as_deref()
                .ok_or("MultiDimFit --algo fromfile requires --fromfile <points.csv>")?;
            let text =
                std::fs::read_to_string(path).map_err(|e| format!("--fromfile {path}: {e}"))?;
            MultiDimAlgo::FromFile(multidim::parse_points_csv(&text)?)
        }
        "impact" => {
            check_impact_parameters(parameters)?;
            MultiDimAlgo::Impact(parameters.remove(0))
        }
        "mus" => MultiDimAlgo::Mus,
        other => {
            return Err(format!(
                "MultiDimFit --algo {other}: not supported yet (none, singles, grid, cross, contour2d, random, fixed, fromfile, impact, mus)"
            ));
        }
    })
}

/// Combine's `--algo grid --points 0` writes the best-fit row alone (once the grid's bounds are checked).
fn is_zero_point_grid(o: &Options) -> bool {
    o.algo == "grid" && o.points == 0 && o.grid_points.is_empty()
}

fn check_impact_parameters(parameters: &[String]) -> Result<(), String> {
    if parameters.len() == 1 {
        return Ok(());
    }
    Err(format!(
        "MultiDimFit --algo impact requires a single nuisance parameter via -P/--parameters <nuisance> (got {})",
        parameters.len()
    ))
}

/// Quirk Q012 (`--quirks safe`): when `--floatOtherPOIs 1` is active with other floating POIs,
/// use statistically exact profile-likelihood degrees of freedom `K` instead of Combine's
/// `K + nOtherFloatingPOI` for `chi2_quantile` contour/cross levels and `chi2_pvalue` branches.
struct ExactDof {
    n_pois: usize,
    /// The confidence levels asked for, in place of the ones that lead `multi_dim_fit` to them.
    contour_cls: Vec<f64>,
}

impl ExactDof {
    /// Moves the confidence levels of `opts` where the quirk applies.
    fn new(m: &Model, o: &Options, opts: &mut MultiDimOptions) -> Option<Self> {
        if !(o.float_other_pois && o.quirks.is_safe()) {
            return None;
        }
        let scanned = |idx: usize| {
            opts.parameters.is_empty() || opts.parameters.iter().any(|n| *n == m.names[idx])
        };
        let n_pois = if opts.parameters.is_empty() {
            m.pois.len()
        } else {
            opts.parameters.len()
        };
        let others = m.pois.iter();
        let n_other = others
            .filter(|&&idx| !m.constant.contains(&idx) && !scanned(idx))
            .count();
        if n_pois == 0 || n_other == 0 {
            return None;
        }
        let contour_cls = opts.contour_cls.clone();
        let moved = |cl: f64| {
            multidim::chi2_quantile(cl, n_pois).map_or(cl, |q| {
                (1.0 - multidim::chi2_pvalue(q, n_pois + n_other)).clamp(1e-12, 1.0 - 1e-12)
            })
        };
        match opts.algo {
            MultiDimAlgo::Cross => opts.cl = moved(opts.cl),
            MultiDimAlgo::Contour2D => {
                opts.contour_cls = contour_cls.iter().map(|&cl| moved(cl)).collect();
            }
            _ => {}
        }
        Some(Self {
            n_pois,
            contour_cls,
        })
    }

    fn apply(&self, res: &mut MultiDimResult) {
        res.n_other_floating_pois = 0;
        let has_pvalues = matches!(
            res.algo,
            MultiDimAlgo::Grid
                | MultiDimAlgo::Random
                | MultiDimAlgo::Fixed
                | MultiDimAlgo::FromFile(_)
                | MultiDimAlgo::Contour2D
                | MultiDimAlgo::Cross
        );
        if has_pvalues {
            for pt in res.points.iter_mut().skip(1) {
                if pt.converged && pt.delta_nll.is_finite() {
                    pt.quantile_expected =
                        multidim::chi2_pvalue(2.0 * pt.delta_nll.max(0.0), self.n_pois);
                }
            }
        }
        for (contour, &cl) in res.contours.iter_mut().zip(&self.contour_cls) {
            contour.cl = cl;
            let percent = cl * 100.0;
            contour.label = if (cl - multidim::CL_1SIGMA).abs() < 5e-3 || (cl - 0.68).abs() < 1e-4 {
                "68% CL".to_string()
            } else if (cl - 0.95).abs() < 1e-4 {
                "95% CL".to_string()
            } else if (percent - percent.round()).abs() < 1e-2 {
                format!("{:.0}% CL", percent.round())
            } else {
                format!("{percent:.1}% CL")
            };
        }
    }
}

/// The branches of a binned scan beyond the POIs and the NLL.
struct BinnedColumns<'a> {
    /// `--saveInactivePOI` and `--saveSpecifiedNuis`: the names, and which parameter of the model each is (the
    /// MC-statistics parameter of a bin is none).
    params: Vec<(String, Option<usize>)>,
    funcs: Vec<BinnedFunc<'a>>,
    tracked_params: Vec<String>,
    tracked_errors: Vec<String>,
}

impl BinnedColumns<'_> {
    /// The parameters whose values the branches need at every point.
    fn needed(&self, m: &Model) -> Vec<String> {
        let mut needed = self.tracked_params.clone();
        needed.extend(self.params.iter().map(|(name, _)| name.clone()));
        for func in &self.funcs {
            match func.value {
                BinnedValue::Expression { args, .. } => {
                    needed.extend(args.iter().map(|&k| m.names[k].clone()));
                }
                BinnedValue::Yield { .. } => needed.extend(m.names.iter().cloned()),
            }
        }
        let mut seen = std::collections::HashSet::new();
        needed.retain(|name| seen.insert(name.clone()));
        needed
    }
}

/// The `limit` tree of the scans `results`, each with its `iToy`: a branch for every scanned POI (and the nuisance of
/// `--algo impact`, `CLI-10`), `deltaNLL`, with `--saveNLL` constant `nll`/`nll0` matching CMS Combine v10.3.1
/// (`CLI-09`: `abs NLL = nll0 + nll + deltaNLL`), and the branches of `columns`.
fn scan_tree(
    results: &[(MultiDimResult, i32)],
    m: &Model,
    columns: &BinnedColumns,
    o: &Options,
) -> Tree {
    let column = |value: &dyn Fn(&MultiDimResult, &MultiDimPoint) -> f64| {
        let points = results
            .iter()
            .flat_map(|(res, _)| res.points.iter().map(move |pt| value(res, pt) as f32));
        Column::F32(points.collect())
    };
    let rows: Vec<LimitRow> = results
        .iter()
        .flat_map(|(res, i_toy)| {
            let points = res.points.iter();
            points.map(|pt| (0.0, 0.0, *i_toy, pt.quantile_expected as f32))
        })
        .collect();
    let mut tree = limit_tree(&rows, o);
    let Some((first, _)) = results.first() else {
        return tree;
    };
    for (k, name) in first.poi_names.iter().enumerate() {
        let values = column(&|_, pt| pt.poi_values.get(k).copied().unwrap_or(f64::NAN));
        tree.columns.push((name.clone(), values));
    }
    if let Some(impact) = &first.impact {
        // Row order for `--algo impact`: row 0 = best fit (-1.0), row 1 = lo (+0.32), row 2 = hi (+0.32).
        let mut values = Vec::with_capacity(rows.len());
        for (res, _) in results {
            let [lo, best, hi] = res.impact.as_ref().unwrap_or(impact).nuisance_fit;
            let in_order = [best, lo, hi];
            let points = 0..res.points.len();
            values.extend(points.map(|row| *in_order.get(row).unwrap_or(&best) as f32));
        }
        add_branch(&mut tree, &impact.nuisance, Column::F32(values));
    }
    let delta_nll = column(&|_, pt| pt.delta_nll);
    tree.columns.push(("deltaNLL".into(), delta_nll));
    if o.save_nll {
        let nll = column(&|res, _| res.best_nll - scan_nll0(res, o));
        add_branch(&mut tree, "nll", nll);
        add_branch(&mut tree, "nll0", column(&|res, _| scan_nll0(res, o)));
    }
    for (name, param) in &columns.params {
        let values = column(&|res, pt| {
            let best = param.and_then(|k| res.best_fit.point.get(k).copied());
            named(&pt.tracked_params, name).unwrap_or(best.unwrap_or(0.0))
        });
        add_branch(&mut tree, name, values);
    }
    for func in &columns.funcs {
        let values = column(&|res, pt| func.eval(m, &reconstruct_point_params(m, res, pt)));
        add_branch(&mut tree, &func.name, values);
    }
    add_keyword_branches(&mut tree, o);
    for name in &columns.tracked_params {
        let values = column(&|_, pt| named(&pt.tracked_params, name).unwrap_or(f64::NAN));
        add_branch(&mut tree, format!("trackedParam_{name}"), values);
    }
    for name in &columns.tracked_errors {
        let values = column(&|_, pt| named(&pt.tracked_errors, name).unwrap_or(f64::NAN));
        add_branch(&mut tree, format!("trackedError_{name}"), values);
    }
    tree
}

/// The NLL that a scan's `nll` is measured from.
fn scan_nll0(res: &MultiDimResult, o: &Options) -> f64 {
    if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        res.nll0
    }
}

/// Binned `MultiDimFit` CLI entry point: every algorithm (`none`, `singles`, `grid`, `cross`, `contour2d`, `random`,
/// `fixed`, `fromfile`, `impact`, `mus`) runs in [`crate::multidim`] and is written by `scan_tree` (`ARCH-03`,
/// `CLI-09`), for one dataset or for each of the `toys` (`CLI-14`).
pub(super) fn multidimfit(
    model: &Model,
    o: &Options,
    card_path: &str,
    toys: Option<&[ToyDataset]>,
) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    r_stranded(model, o)?;
    let m = with_r_range(model);
    let names = |params: Vec<ParamRef>| -> Vec<String> {
        params.iter().map(|p| p.name(&m).to_string()).collect()
    };
    let tracked_params = resolve_tracked(&m, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_tracked(&m, &o.track_errors, SelectorFlag::TrackErrors)?;
    let specified_nuis =
        resolve_tracked(&m, &o.save_specified_nuis, SelectorFlag::SaveSpecifiedNuis)?;
    let funcs = select_binned_funcs(&m, &o.save_specified_func)?;
    validate_binned_specified_indices(&o.save_specified_index)?;

    let mut parameters = o.mdf_parameters.clone();
    let algo = binned_algo(&m, o, &mut parameters)?;
    let mut params: Vec<(String, Option<usize>)> = Vec::new();
    if o.save_inactive_poi && !parameters.is_empty() {
        for &idx in m
            .pois
            .iter()
            .filter(|&&k| !parameters.contains(&m.names[k]))
        {
            params.push((m.names[idx].clone(), Some(idx)));
        }
    }
    params.extend(specified_nuis.into_iter().map(|p| {
        let idx = match p {
            ParamRef::Param(k) => Some(k),
            ParamRef::BbBin(_) => None,
        };
        (p.name(&m).to_string(), idx)
    }));
    let columns = BinnedColumns {
        params,
        funcs,
        tracked_params: names(tracked_params),
        tracked_errors: names(tracked_errors),
    };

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
        track_parameters: columns.needed(&m),
        track_errors: columns.tracked_errors.clone(),
        tolerance: effective_crossing_tol(o),
        continuation: o.continuation && !o.start_from_prefit,
        preserve_initial_reference,
        ..MultiDimOptions::default()
    };
    if o.cl_given && matches!(opts.algo, MultiDimAlgo::Contour2D) {
        opts.contour_cls = vec![o.cl];
    }
    let exact_dof = ExactDof::new(&m, o, &mut opts);
    let run = |m: &Model, opts: &MultiDimOptions, log: &dyn Fn(&str)| {
        let mut res = multidim::multi_dim_fit(m, opts, log)?;
        if o.minos.eq_ignore_ascii_case("none") {
            apply_minos_none_to_singles(m, &mut res);
        }
        if let Some(exact_dof) = &exact_dof {
            exact_dof.apply(&mut res);
        }
        Ok::<_, String>(res)
    };
    let output = Output::new("MultiDimFit", Source::Binned(&m, card_path), o);

    if let Some(toys) = toys {
        let results: Vec<(MultiDimResult, i32)> = toys
            .par_iter()
            .enumerate()
            .map(|(index, toy)| {
                let i_toy = index + 1;
                let toy_opts = MultiDimOptions {
                    seed: toys::derive_toy_seed(o.seed as u64, 0x4D44_4654_0000_0001, i_toy),
                    ..opts.clone()
                };
                Ok((
                    run(&toy.to_model(&m), &toy_opts, &crate::quiet)?,
                    i_toy as i32,
                ))
            })
            .collect::<Result<_, String>>()?;
        let tree = scan_tree(&results, &m, &columns, o);
        println!("\n --- MultiDimFit ---");
        println!(
            "{} toys evaluated ({} total rows)",
            results.len(),
            tree.entries()
        );
        output.write_tree(tree, toys)?;
        return output.save_snapshot(None);
    }

    println!("Doing initial fit: ");
    let mut res = run(&m, &opts, &combine_warn_log)?;
    // Preserve Combine's `--robustFit 1` unfound-interval behavior when only `r` floats, and
    // Quirk Q006 disjoint 68% lower-crossing detection on 1D `--algo singles`.
    if matches!(res.algo, MultiDimAlgo::Singles)
        && m.pois.len() == 1
        && res.poi_names.len() == 1
        && o.mdf_parameters.is_empty()
    {
        if o.robust_fit && only_r_floats(&m, o, &res.best_fit.names)? {
            eprintln!("{ROBUST_FIT_UNFOUND}");
            interval_to_range_ends(&m, &mut res);
        } else if !o.fast_scan && !o.skip_initial_fit {
            apply_q006_disjoint_check(&m, &mut res, interval_rise(o), &o.quirks);
        }
    }
    for w in &res.warnings {
        eprintln!("combine: warning (MultiDimFit): {w}");
    }
    if !o.skip_initial_fit {
        check_fit_quality("MultiDimFit", &res.best_fit, Some(&m))?;
    }
    if !is_zero_point_grid(o) {
        print_scan(&res);
    }
    if o.save_nll {
        let nll0 = scan_nll0(&res, o);
        println!(
            "   nll0 = {}, nll = {}",
            g(nll0, 6),
            g(res.best_nll - nll0, 6)
        );
    }
    let results = [(res, active_i_toy(o))];
    let tree = scan_tree(&results, &m, &columns, o);
    output.write_tree(tree, &asimov_saved_toy(&m, o))?;
    output.save_snapshot(Some(&results[0].0.best_fit))
}

/// Put the 68% interval of r at the ends of its range.
fn interval_to_range_ends(m: &Model, res: &mut MultiDimResult) {
    let (bottom, top) = m.bounds[m.primary_poi()];
    if let Some(iv) = res.singles_intervals.first_mut() {
        iv.lo_68 = bottom;
        iv.hi_68 = top;
        iv.err_lo_68 = (iv.best - bottom).max(0.0);
        iv.err_hi_68 = (top - iv.best).max(0.0);
    }
    for pt in res.points.iter_mut().skip(1) {
        let Some(r) = pt.poi_values.first_mut() else {
            continue;
        };
        if (pt.quantile_expected + 0.32).abs() < 1e-3 {
            *r = bottom;
        } else if (pt.quantile_expected - 0.32).abs() < 1e-3 {
            *r = top;
        }
    }
}

const BEST_FIT_VALUES: &str = "best fit parameter values: ";
const BEST_FIT_INTERVALS: &str = "best fit parameter values and profile-likelihood uncertainties: ";

fn print_best_values<'a>(values: impl Iterator<Item = (&'a String, &'a f64)>) {
    println!("{BEST_FIT_VALUES}");
    for (name, value) in values {
        println!("   {name} :  {value:+8.3}");
    }
}

fn print_interval(name: &str, best: f64, (lo, hi): (f64, f64), level: &str) {
    println!(
        "   {name} :  {best:+8.3}   {:+6.3}/{hi:+6.3} ({level})",
        -lo
    );
}

fn print_scan(res: &MultiDimResult) {
    println!("\n --- MultiDimFit ---");
    match &res.algo {
        MultiDimAlgo::None => print_best_values(res.poi_names.iter().zip(&res.best_poi_values)),
        MultiDimAlgo::Singles | MultiDimAlgo::Mus => {
            println!("{BEST_FIT_INTERVALS}");
            for iv in &res.singles_intervals {
                print_interval(&iv.name, iv.best, (iv.err_lo_68, iv.err_hi_68), "68%");
                if let Some((lo, hi)) = iv.interval_95 {
                    let errors = ((iv.best - lo).max(0.0), (hi - iv.best).max(0.0));
                    print_interval(&iv.name, iv.best, errors, "95%");
                }
            }
        }
        _ => print!("{}", res.table()),
    }
}

/// Endpoints `(value, winning_combo)` for a 1D discrete-profiled likelihood interval.
pub(super) type DiscreteInterval = ((f64, Vec<usize>), (f64, Vec<usize>));

/// Find exact 1D discrete-profiled crossings (`penalized_nll(x) - best_pen_nll = target_dnll`)
/// on both sides of `best`, returning `((lo_x, lo_combo), (hi_x, hi_combo))`.
pub(super) fn discrete_poi_interval(
    dm: &DiscreteModel,
    poi_name: &str,
    best: &WorkspaceFit,
    target_dnll: f64,
) -> Result<DiscreteInterval, String> {
    let poi_idx = dm
        .base
        .index(poi_name)
        .ok_or_else(|| format!("discrete_poi_interval: unknown parameter '{poi_name}'"))?;
    let best_val = best.fit.point[poi_idx];
    let (lo_b, hi_b) = dm.base.bounds[poi_idx];
    let hesse_err = best
        .fit
        .names
        .iter()
        .position(|n| n == poi_name)
        .map(|i| best.fit.errors[i])
        .filter(|e| e.is_finite() && *e > 1e-5)
        .unwrap_or_else(|| best_val.abs().max(1.0) * 0.25);
    let step_hint = hesse_err * (2.0 * target_dnll).sqrt().max(0.5);
    let fast_opts = without_covariance();

    let find_side = |dir: f64, bound: f64| -> (f64, Vec<usize>) {
        let eval_at = |x: f64| -> (f64, Vec<usize>) {
            match discrete::fit_discrete_with(
                dm,
                &[(poi_name.to_string(), x)],
                Some(&best.fit.point),
                &fast_opts,
                EnvelopeStrategy::Auto,
                &crate::quiet,
            ) {
                Ok(res) if res.penalized_nll.is_finite() => (
                    (res.penalized_nll - best.nll).max(0.0) - target_dnll,
                    res.best_combo,
                ),
                _ => (f64::INFINITY, best.combo.clone()),
            }
        };

        if (dir < 0.0 && best_val <= bound) || (dir > 0.0 && best_val >= bound) {
            return (bound, best.combo.clone());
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
        (prev_x, best.combo.clone())
    };

    let lo = find_side(-1.0, lo_b);
    let hi = find_side(1.0, hi_b);
    Ok((lo, hi))
}

/// The branches of a workspace scan that take a fit at every point.
struct WorkspaceColumns {
    /// `--saveInactivePOI` and `--saveSpecifiedNuis`.
    params: Vec<usize>,
    /// `--saveSpecifiedFunc`: a formula constraint, or (`None`) a channel's yield, `n_exp_<channel>`.
    funcs: Vec<(String, Option<usize>)>,
    tracked_params: Vec<usize>,
    tracked_errors: Vec<usize>,
}

impl WorkspaceColumns {
    /// The columns the command line asks for, `scanned` being the scanned POIs.
    fn new(dm: &DiscreteModel, o: &Options, scanned: &[usize]) -> Result<Self, String> {
        let resolve = |exprs: &[String], flag| resolve_wave3_tracked(dm, exprs, flag);
        let tracked_params = resolve(&o.track_parameters, SelectorFlag::TrackParameters)?;
        let tracked_errors = resolve(&o.track_errors, SelectorFlag::TrackErrors)?;
        let specified = resolve(&o.save_specified_nuis, SelectorFlag::SaveSpecifiedNuis)?;
        // (every discrete index has its branch, whether `--saveSpecifiedIndex` names it or not)
        let slots: Vec<String> = dm.slots.iter().map(|s| s.index_name.clone()).collect();
        let indices = &o.save_specified_index;
        select_names(&slots, indices, SelectorFlag::SaveSpecifiedIndex)?;

        let constraints = dm.base.formula_constraints.iter().enumerate();
        let mut catalog: Vec<(String, Option<usize>)> = constraints
            .map(|(i, c)| (c.name.clone(), Some(i)))
            .collect();
        for channel in &dm.base.channels {
            let name = format!("n_exp_{}", channel.name());
            if !catalog.iter().any(|(taken, _)| *taken == name) {
                catalog.push((name, None));
            }
        }
        let names: Vec<String> = catalog.iter().map(|(name, _)| name.clone()).collect();
        let exprs = &o.save_specified_func;
        let picked = select_names(&names, exprs, SelectorFlag::SaveSpecifiedFunc)?;

        let mut params: Vec<usize> = Vec::new();
        if o.save_inactive_poi {
            params.extend(dm.base.pois.iter().filter(|k| !scanned.contains(k)));
        }
        for k in specified {
            if !scanned.contains(&k) && !params.contains(&k) {
                params.push(k);
            }
        }
        Ok(Self {
            params,
            funcs: picked.iter().map(|&k| catalog[k].clone()).collect(),
            tracked_params,
            tracked_errors,
        })
    }

    /// The names of the branches before `deltaNLL`, and of those at the end of the tree.
    fn names(&self, dm: &DiscreteModel) -> (Vec<String>, Vec<String>) {
        let named = |indices: &[usize], prefix: &str| -> Vec<String> {
            let names = indices.iter().map(|&k| &dm.base.names[k]);
            names.map(|name| format!("{prefix}{name}")).collect()
        };
        let mut saved = named(&self.params, "");
        saved.extend(self.funcs.iter().map(|(name, _)| name.clone()));
        let mut tracked = named(&self.tracked_params, "trackedParam_");
        tracked.extend(named(&self.tracked_errors, "trackedError_"));
        (saved, tracked)
    }

    fn is_empty(&self) -> bool {
        self.params.is_empty()
            && self.funcs.is_empty()
            && self.tracked_params.is_empty()
            && self.tracked_errors.is_empty()
    }

    fn fit_options(&self) -> ParametricFitOptions {
        ParametricFitOptions {
            compute_covariance: !self.tracked_errors.is_empty(),
            ..ParametricFitOptions::default()
        }
    }

    /// The branches' values at a fit, in the order of `names`.
    fn values(&self, fitter: &WorkspaceFitter, at: &WorkspaceFit) -> Vec<f32> {
        let dm = fitter.dm;
        let (mut values, _) = eval_wave3_tracked(dm, &at.fit, &self.params, &[]);
        values.extend(self.func_values(fitter, at));
        let (params, errors) =
            eval_wave3_tracked(dm, &at.fit, &self.tracked_params, &self.tracked_errors);
        values.extend(params);
        values.extend(errors);
        values
    }

    fn func_values(&self, fitter: &WorkspaceFitter, at: &WorkspaceFit) -> Vec<f32> {
        if self.funcs.is_empty() {
            return Vec::new();
        }
        let dm = fitter.dm;
        let winner = if fitter.floating {
            dm.materialize(&at.combo).ok().map(|(model, _, _)| model)
        } else {
            None
        };
        let model = winner.as_ref().or_else(|| fitter.locked());
        let point = &at.fit.point;
        let value = |(name, constraint): &(String, Option<usize>)| match constraint {
            Some(i) => {
                let constraint = &dm.base.formula_constraints[*i];
                let args = constraint.args.iter();
                let args: Vec<f64> = args
                    .map(|&k| point.get(k).copied().unwrap_or(dm.base.initial[k]))
                    .collect();
                constraint.expr.eval(&args, None).0
            }
            None => {
                let channel = name.strip_prefix("n_exp_").unwrap_or(name);
                model
                    .and_then(|model| {
                        let at = model.channels.iter().position(|ch| ch.name() == channel)?;
                        model.channel_expected_yields(at, point).ok()
                    })
                    .map_or(f64::NAN, |yields| yields.into_iter().map(|(_, y)| y).sum())
            }
        };
        self.funcs.iter().map(|func| value(func) as f32).collect()
    }
}

/// A row of a workspace scan.
struct ScanRow {
    /// The scanned POIs.
    pois: Vec<f64>,
    delta_nll: f64,
    quantile: f32,
    combo: Vec<usize>,
    /// The values of the `WorkspaceColumns`.
    extras: Vec<f32>,
}

/// `MultiDimFit` on a workspace, from the initial fit.
struct WorkspaceScan<'a> {
    fitter: &'a WorkspaceFitter<'a>,
    o: &'a Options,
    /// The scanned POIs, and which parameters of the model they are.
    names: Vec<String>,
    indices: Vec<usize>,
    /// The degrees of freedom of the p-values.
    ndof: usize,
    columns: WorkspaceColumns,
    best: WorkspaceFit,
    /// The NLL `deltaNLL` is measured from: the initial fit's, or that of a deeper point of a grid.
    best_nll: f64,
    /// The best fit first.
    rows: Vec<ScanRow>,
}

impl WorkspaceScan<'_> {
    fn poi_values(&self, at: &WorkspaceFit) -> Vec<f64> {
        self.indices.iter().map(|&k| at.fit.point[k]).collect()
    }

    /// The p-value of a point; 0 where its fit has no NLL.
    fn quantile(&self, delta_nll: f64) -> f32 {
        multidim::chi2_pvalue(2.0 * delta_nll, self.ndof) as f32
    }

    fn push(&mut self, pois: Vec<f64>, delta_nll: f64, quantile: f32, at: &WorkspaceFit) {
        self.rows.push(ScanRow {
            pois,
            delta_nll,
            quantile,
            combo: at.combo.clone(),
            extras: self.columns.values(self.fitter, at),
        });
    }

    /// Where the fits at the ends of an interval start.
    fn warm_start(&self) -> Option<&[f64]> {
        (!self.o.start_from_prefit).then_some(&self.best.fit.point[..])
    }

    /// `--algo fixed`: the NLL at `--fixedPointPOIs`, or with every POI at 0.
    fn fixed(&mut self) -> Result<(), String> {
        let fixed = if self.o.fixed_point_pois.is_empty() {
            self.names.iter().map(|name| (name.clone(), 0.0)).collect()
        } else {
            self.o.fixed_point_pois.clone()
        };
        // the envelope has its own starts
        let start = (!self.fitter.floating).then_some(&self.best.fit.point[..]);
        let options = ParametricFitOptions::default();
        let at = self
            .fitter
            .fit_with(&fixed, start, &options, &crate::quiet)?;
        let delta_nll = at.nll - self.best_nll;
        if delta_nll.is_finite() && delta_nll < -1e-6 {
            eprintln!(
                "combine: warning (MultiDimFit): fixed point dropped below the reported global minimum (deltaNLL = {delta_nll:.6}); best fit may be a local minimum"
            );
        }
        println!(
            "fixed point deltaNLL = {} (2*deltaNLL = {})",
            g(delta_nll, 6),
            g(2.0 * delta_nll, 6)
        );
        let quantile = self.quantile(delta_nll);
        self.push(self.poi_values(&at), delta_nll, quantile, &at);
        Ok(())
    }

    /// `--algo impact`: the POIs with the nuisance `name` at either end of its 68% interval. Returns the nuisance's
    /// value in each row.
    fn impact(&mut self, name: &str, idx: usize) -> Result<Vec<f32>, String> {
        let best = self.best.fit.point[idx];
        let (lo, hi) = match self.fitter.locked() {
            Some(locked) => {
                let names = [name.to_string()];
                let intervals = parametric::singles_parametric(locked, &names, &[], &crate::quiet)?;
                (intervals[0].lo_68, intervals[0].hi_68)
            }
            None => {
                let (lo, hi) =
                    discrete_poi_interval(self.fitter.dm, name, &self.best, DELTA_NLL_1SIGMA)?;
                (lo.0, hi.0)
            }
        };
        println!("Impact of {name} ({lo:+.3} / {best:+.3} / {hi:+.3}):");
        for value in [lo, hi] {
            let fixed = [(name.to_string(), value)];
            let options = ParametricFitOptions::default();
            let start = self.warm_start();
            let at = self
                .fitter
                .fit_with(&fixed, start, &options, &crate::quiet)?;
            let delta_nll = (at.nll - self.best_nll).max(0.0);
            self.push(self.poi_values(&at), delta_nll, 0.32, &at);
        }
        Ok([best, lo, hi].iter().map(|&v| v as f32).collect())
    }

    /// `--algo singles`: the 68% and, with `--do95`, 95% interval of every POI.
    fn singles(&mut self) -> Result<(), String> {
        println!("{BEST_FIT_INTERVALS}");
        let (dm, o) = (self.fitter.dm, self.o);
        let hesse = o.minos.eq_ignore_ascii_case("none");
        let profiled = match self.fitter.locked() {
            Some(locked) if !hesse => {
                parametric::singles_parametric(locked, &self.names, &[], &crate::quiet)?
            }
            _ => Vec::new(),
        };
        let levels = if o.do95 { 2 } else { 1 };
        for k in 0..self.names.len() {
            let name = self.names[k].clone();
            let best = self.best.fit.point[self.indices[k]];
            for (level, quantile, rise, sigmas) in [
                ("68%", 0.32, DELTA_NLL_1SIGMA, 1.0),
                ("95%", 0.05, DELTA_NLL_95_1D, SIGMAS_95),
            ]
            .into_iter()
            .take(levels)
            {
                let is_68 = level == "68%";
                let at_best = |x: f64| (x, self.best.combo.clone());
                let distances = |lo: f64, hi: f64| ((best - lo).max(0.0), (hi - best).max(0.0));
                let ends = if hesse {
                    let (bottom, top) = dm.base.bounds[self.indices[k]];
                    let error = sigmas * hesse_error(&self.best.fit, &name);
                    let (lo, hi) = ((best - error).max(bottom), (best + error).min(top));
                    if is_68 {
                        print_interval(&name, best, distances(lo, hi), "68% Hesse");
                    }
                    (at_best(lo), at_best(hi))
                } else if let Some(iv) = profiled.get(k) {
                    let (lo, hi, errors) = if is_68 {
                        (iv.lo_68, iv.hi_68, (iv.err_lo_68, iv.err_hi_68))
                    } else {
                        let errors = ((iv.best - iv.lo_95).max(0.0), (iv.hi_95 - iv.best).max(0.0));
                        (iv.lo_95, iv.hi_95, errors)
                    };
                    print_interval(&iv.name, iv.best, errors, level);
                    (at_best(lo), at_best(hi))
                } else {
                    let (lo, hi) = discrete_poi_interval(dm, &name, &self.best, rise)?;
                    print_interval(&name, best, distances(lo.0, hi.0), level);
                    (lo, hi)
                };
                self.push_end(k, ends.0, -quantile)?;
                self.push_end(k, ends.1, quantile)?;
            }
        }
        Ok(())
    }

    /// The row of an end of the interval of POI `k`: the value there and the discrete indices.
    fn push_end(
        &mut self,
        k: usize,
        (value, combo): (f64, Vec<usize>),
        quantile: f32,
    ) -> Result<(), String> {
        let extras = if self.columns.is_empty() {
            Vec::new()
        } else {
            let fixed = [(self.names[k].clone(), value)];
            let options = self.columns.fit_options();
            let start = self.warm_start();
            let at = self
                .fitter
                .fit_with(&fixed, start, &options, &crate::quiet)?;
            self.columns.values(self.fitter, &at)
        };
        let mut pois = self.poi_values(&self.best);
        pois[k] = value;
        self.rows.push(ScanRow {
            pois,
            delta_nll: 0.0,
            quantile,
            combo,
            extras,
        });
        Ok(())
    }

    /// `--algo grid`.
    fn grid(&mut self) -> Result<(), String> {
        let single = self.names.len() == 1;
        for (name, &idx) in self.names.iter().zip(&self.indices) {
            let (a, b) = self.fitter.dm.base.bounds[idx];
            if !a.is_finite() || !b.is_finite() {
                let r_range = if single { "--rMin/--rMax or " } else { "" };
                return Err(format!(
                    "MultiDimFit --algo grid requires finite bounds on POI '{name}' (use {r_range}--setParameterRanges {name}=lo,hi)"
                ));
            }
        }
        if single {
            self.grid_1d()
        } else {
            self.grid_nd()
        }
    }

    fn grid_1d(&mut self) -> Result<(), String> {
        let (dm, o) = (self.fitter.dm, self.o);
        let name = self.names[0].clone();
        let idx = self.indices[0];
        let mut best = self.best.fit.point[idx];
        let (a, b) = dm.base.bounds[idx];
        let n_points = o.grid_points.first().copied().unwrap_or(o.points);
        let xs = build_1d_grid_points(a, b, best, n_points, o);
        let mut winner = String::new();
        if !self.columns.is_empty() {
            self.fit_points(xs.iter().map(|&x| vec![x]).collect())?;
        } else if let Some(locked) = self.fitter.locked() {
            let points =
                parametric::profile_nll_1d_parametric(locked, &name, &xs, &[], &crate::quiet)?;
            for (x, delta_2nll, _) in points {
                self.push_scanned(x, delta_2nll, dm.default_combo());
            }
        } else {
            let strategy = EnvelopeStrategy::Auto;
            let scan = discrete::profile_envelope_1d(dm, &name, &xs, &[], strategy, &crate::quiet)?;
            best = scan.best_fit.best_fit.point[idx];
            winner = format!(" (winner: {})", scan.best_fit.best_labels.join(" / "));
            self.best_nll = scan.best_fit.penalized_nll;
            self.rows[0].pois = vec![best];
            self.rows[0].combo = scan.best_fit.best_combo;
            for pt in scan.points {
                self.push_scanned(pt.poi_val, pt.delta_2nll, pt.winning_combo);
            }
        }
        println!(
            "1D {} grid on {name}: {} points, best = {}{winner}",
            self.kind(),
            xs.len(),
            g(best, 6)
        );
        Ok(())
    }

    fn kind(&self) -> &'static str {
        if self.fitter.floating {
            "discrete envelope"
        } else {
            "parametric"
        }
    }

    fn push_scanned(&mut self, x: f64, delta_2nll: f64, combo: Vec<usize>) {
        let delta_nll = 0.5 * delta_2nll;
        self.rows.push(ScanRow {
            pois: vec![x],
            delta_nll,
            quantile: self.quantile(delta_nll),
            combo,
            extras: Vec::new(),
        });
    }

    /// A Cartesian grid in several POIs.
    fn grid_nd(&mut self) -> Result<(), String> {
        let (dm, o) = (self.fitter.dm, self.o);
        let n_pois = self.names.len();
        let per_axis = match o.grid_points.first() {
            Some(_) if o.grid_points.len() == n_pois => o.grid_points.clone(),
            Some(&first) => vec![first; n_pois],
            None => {
                let side = (o.points as f64).powf(1.0 / n_pois as f64).round() as usize;
                vec![side.max(2); n_pois]
            }
        };
        let axes = self.names.iter().zip(&self.indices).zip(per_axis);
        let specs: Vec<ParametricPoiSpec> = axes
            .map(|((name, &idx), n_points)| ParametricPoiSpec {
                name: name.clone(),
                min: dm.base.bounds[idx].0,
                max: dm.base.bounds[idx].1,
                n_points,
            })
            .collect();
        let n_points = match self.fitter.locked() {
            Some(locked) if self.columns.is_empty() => {
                let grid =
                    parametric::multidim_grid_parametric(locked, &specs, &[], &crate::quiet)?;
                self.best_nll = grid.best_fit.nll;
                for pt in &grid.points {
                    self.rows.push(ScanRow {
                        pois: pt.poi_values.clone(),
                        delta_nll: pt.delta_nll,
                        quantile: self.quantile(pt.delta_nll),
                        combo: dm.default_combo(),
                        extras: Vec::new(),
                    });
                }
                grid.points.len()
            }
            _ => {
                let points = cartesian_points(&specs);
                let n_points = points.len();
                self.fit_points(points)?;
                n_points
            }
        };
        println!("Multi-POI {} grid: {n_points} points", self.kind());
        Ok(())
    }

    /// Fit with the POIs at every one of `points`, for the rows of a grid.
    fn fit_points(&mut self, points: Vec<Vec<f64>>) -> Result<(), String> {
        let options = self.columns.fit_options();
        let start = Some(&self.best.fit.point[..]);
        let fits: Vec<WorkspaceFit> = points
            .par_iter()
            .map(|point| {
                let pois = self.names.iter().cloned();
                let fixed: Vec<(String, f64)> = pois.zip(point.iter().copied()).collect();
                self.fitter.fit_with(&fixed, start, &options, &crate::quiet)
            })
            .collect::<Result<_, String>>()?;
        self.best_nll = fits
            .iter()
            .map(|at| at.nll)
            .filter(|nll| nll.is_finite())
            .fold(self.best_nll, f64::min);
        for (point, at) in points.into_iter().zip(&fits) {
            let delta_nll = if at.nll.is_finite() {
                at.nll - self.best_nll
            } else {
                f64::NAN
            };
            self.push(point, delta_nll, self.quantile(delta_nll), at);
        }
        Ok(())
    }
}

/// The points of a Cartesian grid, the last axis fastest: each axis from end to end, or at its middle with one point.
fn cartesian_points(axes: &[ParametricPoiSpec]) -> Vec<Vec<f64>> {
    let mut points: Vec<Vec<f64>> = vec![Vec::new()];
    for axis in axes {
        let values: Vec<f64> = if axis.n_points <= 1 {
            vec![0.5 * (axis.min + axis.max)]
        } else {
            let step = |i: usize| i as f64 / (axis.n_points - 1) as f64;
            (0..axis.n_points)
                .map(|i| axis.min + (axis.max - axis.min) * step(i))
                .collect()
        };
        points = points
            .iter()
            .flat_map(|prefix| values.iter().map(move |&v| [&prefix[..], &[v]].concat()))
            .collect();
    }
    points
}

/// Parametric & discrete-profiling `MultiDimFit` CLI entry point.
pub(super) fn wave3_multidimfit(dm: &DiscreteModel, o: &Options) -> Result<(), String> {
    if o.float_other_pois && o.quirks.is_strict() {
        o.quirks.emit("Q012");
    }
    let algo = if o.algo.is_empty() {
        "none"
    } else {
        o.algo.as_str()
    };
    if !matches!(algo, "none" | "singles" | "grid" | "fixed" | "impact") {
        return Err(format!(
            "MultiDimFit --algo {algo} on parametric/RooWorkspace inputs: supported algorithms are none, singles, grid, fixed, impact"
        ));
    }
    let impact = if algo == "impact" {
        check_impact_parameters(&o.mdf_parameters)?;
        let name = &o.mdf_parameters[0];
        let unknown = || format!("MultiDimFit --algo impact: unknown parameter '{name}'");
        Some((name, dm.base.index(name).ok_or_else(unknown)?))
    } else {
        None
    };
    let indices = if impact.is_some() || o.mdf_parameters.is_empty() {
        dm.base.pois.clone()
    } else {
        let mut unique = Vec::with_capacity(o.mdf_parameters.len());
        for name in &o.mdf_parameters {
            let k = dm.base.index(name).ok_or_else(|| {
                format!("MultiDimFit -P/--parameters: unknown parameter '{name}'")
            })?;
            if !unique.contains(&k) {
                unique.push(k);
            }
        }
        unique
    };
    if indices.is_empty() {
        return Err("MultiDimFit: no active POIs found in workspace".into());
    }
    let columns = WorkspaceColumns::new(dm, o, &indices)?;
    // Combine holds the POIs that are not scanned or, with `--floatOtherPOIs 1`, counts them as degrees of freedom
    // of the p-values (quirk Q012)
    let mut others = dm.base.pois.clone();
    others.retain(|k| !indices.contains(k) && !dm.base.constant.contains(k));
    let mut ndof = indices.len();
    let mut held = None;
    if o.float_other_pois {
        if o.quirks.is_strict() {
            ndof += others.len();
        }
    } else if !others.is_empty() {
        held.insert(dm.clone()).base.constant.extend(others);
    }
    let dm = held.as_ref().unwrap_or(dm);
    let fitter = WorkspaceFitter::new(dm)?;
    let nll0 = if o.rtd.remove_constant_zero_point {
        0.0
    } else {
        let model = fitter.default_model()?;
        model.nll(&model.initial)
    };

    println!("Doing initial fit: ");
    let best = fitter.fit(&[], &combine_warn_log)?;
    check_fit_quality("MultiDimFit", &best.fit, None)?;
    let mut scan = WorkspaceScan {
        names: indices.iter().map(|&k| dm.base.names[k].clone()).collect(),
        rows: vec![ScanRow {
            pois: indices.iter().map(|&k| best.fit.point[k]).collect(),
            delta_nll: 0.0,
            quantile: -1.0,
            combo: best.combo.clone(),
            extras: columns.values(&fitter, &best),
        }],
        best_nll: best.nll,
        fitter: &fitter,
        o,
        indices,
        ndof,
        columns,
        best,
    };

    println!("\n --- MultiDimFit ---");
    let mut impact_values = Vec::new();
    match (algo, impact) {
        ("fixed", _) => scan.fixed()?,
        (_, Some((name, idx))) => impact_values = scan.impact(name, idx)?,
        ("singles", _) => scan.singles()?,
        ("grid", _) => scan.grid()?,
        _ => print_best_values(scan.names.iter().zip(&scan.rows[0].pois)),
    }
    let best_nll = scan.best_nll - nll0;
    if o.save_nll {
        println!("   nll0 = {}, nll = {}", g(nll0, 6), g(best_nll, 6));
    }

    let rows = &scan.rows;
    let i_toy = active_i_toy(o);
    let limits: Vec<LimitRow> = rows.iter().map(|r| (0.0, 0.0, i_toy, r.quantile)).collect();
    let mut tree = limit_tree(&limits, o);
    for (k, name) in scan.names.iter().enumerate() {
        let values = rows.iter().map(|r| r.pois[k] as f32).collect();
        tree.columns.push((name.clone(), Column::F32(values)));
    }
    if let Some((name, _)) = impact {
        add_branch(&mut tree, name, Column::F32(impact_values));
    }
    let (saved, tracked) = scan.columns.names(dm);
    let extra = |k: usize| Column::F32(rows.iter().map(|r| r.extras[k]).collect());
    for (k, name) in saved.iter().enumerate() {
        add_branch(&mut tree, name, extra(k));
    }
    let delta_nll = rows.iter().map(|r| r.delta_nll as f32).collect();
    tree.columns
        .push(("deltaNLL".into(), Column::F32(delta_nll)));
    // Combine v10.3.1 convention (`CLI-09`): constant `nll = best_nll - nll0`, `abs NLL = nll0 + nll + deltaNLL`.
    add_nll_branches(&mut tree, o, vec![best_nll as f32; rows.len()], nll0);
    let combos: Vec<Vec<usize>> = rows.iter().map(|r| r.combo.clone()).collect();
    add_index_branches(&mut tree, dm, &combos);
    add_keyword_branches(&mut tree, o);
    for (k, name) in tracked.iter().enumerate() {
        add_branch(&mut tree, name, extra(saved.len() + k));
    }
    Output::new("MultiDimFit", Source::Workspace(dm), o).write_tree(tree, &[])
}
