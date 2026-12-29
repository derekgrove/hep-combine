//! ROOT output builders for `hep-combine combine`: `limit` TTrees, `hepFitDiagnostics` ROOT trees & shapes,
//! histogram/graph helpers, and output filename / companion-path formatting.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hep_root::write::{
    Axis, Column, Directory, Graph, Histogram, HistogramClass, Tree, WriteError,
};

use crate::discrete::{self, DiscreteModel, EnvelopeStrategy};
use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::multidim::MultiDimResult;
use crate::parametric;
use crate::pyfmt::g;
use crate::selector::ParamRef;
use crate::toys::{self, ToyDataset};

use super::options::{eval_tracked, resolve_tracked, resolve_wave3_tracked, Options, SelectorFlag};
use super::wave4::{has_floating_discrete, materialize_locked};

/// What `$MASS` stands for in the card's shapes lines: Combine hands the float to text2workspace.py as `%f`, which
/// writes a whole number without a point and anything else as Python writes the number it read back.
pub(super) fn mass_text(o: &Options) -> String {
    let m: f64 = format!("{:.6}", o.mass as f64).parse().unwrap_or(120.0);
    if m.fract() == 0.0 {
        format!("{m:.0}")
    } else {
        format!("{m}")
    }
}

/// Mass hypothesis `mh` as `f64` (widened from Combine's `float`).
pub(super) fn mh(o: &Options) -> f64 {
    o.mass as f64
}

/// Toy index written to the `iToy` branch of the `limit` TTree.
pub(super) fn active_i_toy(o: &Options) -> i32 {
    if let Some(k) = o.pick_toy {
        k as i32
    } else if o.toys == -1 && o.toys_file.is_none() {
        -1
    } else if o.toys_file.is_some() && o.toys != 0 {
        1
    } else {
        0
    }
}

/// Result ROOT file: prefixed with `hepCombine` by default (distinct from official CMS Combine's
/// `higgsCombine*.root` so R&D outputs are never confused with official collaboration files), or
/// `higgsCombine` when `--combine-filenames` is passed (`TEST-07`), followed by `mH` with the mass
/// as C's `%g` writes the float, any `--keyword-value` pairs, the seed when the run has toys, a
/// non-default seed, or `--saveToys` (`bin/combine.cpp:211`), and `quant%.3f.` when
/// `--expectedFromGrid` is set (`bin/combine.cpp:219-220`).
///
/// Per Combine (`FitDiagnostics.cc:148-153`, `MultiDimFit.cc:1184-1189`, `EXT-40`), `--X-rtd longName`
/// appends mass/extra tags ONLY to companion files (e.g. `hepFitDiagnostics<name>.mH<mass>.root`), never
/// renaming the main `hepCombine<name>.<Method>.mH<mass>.root` file.
pub(super) fn file_name(o: &Options, method: &str) -> PathBuf {
    let include_seed = o.toys > 0 || o.seed != 123456 || o.save_toys;
    let quant = o
        .expected_from_grid
        .map(|q| format!("quant{q:.3}."))
        .unwrap_or_default();
    let mut kws = String::new();
    for (k, v) in &o.keyword_values {
        kws.push_str(&format!("{k}{v}."));
    }
    let seed = if include_seed {
        format!("{}.", o.seed)
    } else {
        String::new()
    };
    let prefix = if o.combine_filenames {
        "higgsCombine"
    } else {
        "hepCombine"
    };
    PathBuf::from(format!(
        "{prefix}{}.{method}.mH{}.{kws}{seed}{quant}root",
        o.name,
        g(o.mass as f64, 6)
    ))
}

/// Companion `hepFitDiagnostics` file stem (without `.root` / `.norms.json`), prefixed with
/// `hepFitDiagnostics` by default (or `fitDiagnostics` with `--combine-filenames`, `TEST-07`).
/// Appends `.mH<mass>` (and any `--keyword-value` tags) when `--X-rtd longName` is enabled
/// (`FitDiagnostics.cc:148-153`, `EXT-40`).
pub(super) fn fit_diagnostics_stem(o: &Options) -> String {
    let prefix = if o.combine_filenames {
        "fitDiagnostics"
    } else {
        "hepFitDiagnostics"
    };
    if o.rtd.long_name {
        let mut kws = String::new();
        for (k, v) in &o.keyword_values {
            kws.push_str(&format!(".{k}{v}"));
        }
        format!("{prefix}{}.mH{}{kws}", o.name, g(o.mass as f64, 6))
    } else {
        format!("{prefix}{}", o.name)
    }
}

/// Companion workspace snapshot path for a `hepCombine*.root` output file.
pub(super) fn snapshot_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.snapshot.json", root_path.display()))
}

/// Companion grid JSON path for `--singlePoint` / `HybridNew` output ROOT files.
pub(super) fn grid_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.grid.json", root_path.display()))
}

/// Companion toys JSON path for `GenerateOnly` output ROOT files.
pub(super) fn toys_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.toys.json", root_path.display()))
}

/// Companion chain diagnostics JSON path for `MarkovChainMC --saveChain`.
pub(super) fn chains_companion_path(root_path: &Path) -> PathBuf {
    PathBuf::from(format!("{}.chains.json", root_path.display()))
}

/// Combine's `limit` tree from its rows: `(limit, limitErr, iToy, quantileExpected)`.
pub(super) fn limit_tree(rows: &[(f64, f64, i32, f32)], mh: f64, seed: i32) -> Tree {
    let n = rows.len();
    Tree::new(
        "limit",
        vec![
            (
                "limit".into(),
                Column::F64(rows.iter().map(|r| r.0).collect()),
            ),
            (
                "limitErr".into(),
                Column::F64(rows.iter().map(|r| r.1).collect()),
            ),
            ("mh".into(), Column::F64(vec![mh; n])),
            ("syst".into(), Column::I32(vec![1; n])),
            (
                "iToy".into(),
                Column::I32(rows.iter().map(|r| r.2).collect()),
            ),
            ("iSeed".into(), Column::I32(vec![seed; n])),
            ("iChannel".into(), Column::I32(vec![0; n])),
            ("t_cpu".into(), Column::F32(vec![0.0; n])),
            ("t_real".into(), Column::F32(vec![0.0; n])),
            (
                "quantileExpected".into(),
                Column::F32(rows.iter().map(|r| r.3).collect()),
            ),
        ],
    )
}

/// Append numeric `--keyword-value` branches and `trackedParam_*`/`trackedError_*` branches to a `limit` tree.
pub(super) fn append_extra_limit_branches(
    tree: &mut Tree,
    o: &Options,
    model: &Model,
    tracked_params: &[ParamRef],
    tracked_errors: &[ParamRef],
    param_rows: &[Vec<f32>],
    error_rows: &[Vec<f32>],
) {
    let n_rows = tree.columns.first().map_or(0, |(_, c)| match c {
        Column::F64(v) => v.len(),
        Column::F32(v) => v.len(),
        Column::I32(v) => v.len(),
        _ => 0,
    });
    for (k, v) in &o.keyword_values {
        if let Ok(num) = v.parse::<f32>() {
            if num.is_finite() && !tree.columns.iter().any(|(name, _)| name == k) {
                tree.columns
                    .push((k.clone(), Column::F32(vec![num; n_rows])));
            }
        }
    }
    for (idx, p) in tracked_params.iter().enumerate() {
        let col_name = format!("trackedParam_{}", p.name(model));
        if !tree.columns.iter().any(|(name, _)| name == &col_name) {
            let vals: Vec<f32> = param_rows.iter().map(|r| r[idx]).collect();
            tree.columns.push((col_name, Column::F32(vals)));
        }
    }
    for (idx, p) in tracked_errors.iter().enumerate() {
        let col_name = format!("trackedError_{}", p.name(model));
        if !tree.columns.iter().any(|(name, _)| name == &col_name) {
            let vals: Vec<f32> = error_rows.iter().map(|r| r[idx]).collect();
            tree.columns.push((col_name, Column::F32(vals)));
        }
    }
}

/// Update the `syst` branch in a `limit` TTree to reflect `-S 0` / `--systematics 0`.
pub(super) fn set_limit_syst(tree: &mut Tree, systematics: bool) {
    if systematics {
        return;
    }
    for (name, col) in &mut tree.columns {
        if name == "syst" {
            if let Column::I32(vals) = col {
                vals.fill(0);
            }
            break;
        }
    }
}

/// Helper to attach static (per-run) tracked parameter/error and keyword-value branches to a `limit` tree.
pub(super) fn finalize_limit_tree(
    mut tree: Tree,
    model: &Model,
    o: &Options,
    fit_result: Option<&FitResult>,
) -> Result<Tree, String> {
    set_limit_syst(&mut tree, o.systematics);
    let tracked_params =
        resolve_tracked(model, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_tracked(model, &o.track_errors, SelectorFlag::TrackErrors)?;
    let n_rows = tree.columns.first().map_or(0, |(_, c)| match c {
        Column::F64(v) => v.len(),
        Column::F32(v) => v.len(),
        Column::I32(v) => v.len(),
        _ => 0,
    });
    let mut param_rows = Vec::new();
    let mut error_rows = Vec::new();
    if !tracked_params.is_empty() || !tracked_errors.is_empty() {
        let owned;
        let fr = match fit_result {
            Some(r) => r,
            None => {
                owned = fit(model, &[], None, &crate::quiet)?;
                &owned
            }
        };
        let pv: Vec<f32> = eval_tracked(model, fr, &tracked_params)
            .into_iter()
            .map(|(v, _)| v)
            .collect();
        let ev: Vec<f32> = eval_tracked(model, fr, &tracked_errors)
            .into_iter()
            .map(|(_, e)| e)
            .collect();
        param_rows = vec![pv; n_rows];
        error_rows = vec![ev; n_rows];
    }
    append_extra_limit_branches(
        &mut tree,
        o,
        model,
        &tracked_params,
        &tracked_errors,
        &param_rows,
        &error_rows,
    );
    Ok(tree)
}

/// Append Wave 3 discrete-index, numeric `--keyword-value`, and tracked parameter/error branches to `tree`.
/// When `per_row_tracked` is `Some((param_rows, error_rows))`, writes the per-point profiled values/errors
/// collected during multi-point scans (`CLI-04`) instead of replicating the global best fit.
pub(super) fn append_wave3_extra_branches(
    tree: &mut Tree,
    o: &Options,
    dm: &DiscreteModel,
    discrete_rows: Option<&[Vec<usize>]>,
    fit_result: Option<&FitResult>,
) -> Result<(), String> {
    append_wave3_extra_branches_with_tracked(tree, o, dm, discrete_rows, fit_result, None)
}

/// Per-row tracked parameter values and errors `(params_per_branch, errors_per_branch)` (`CLI-04`).
pub(super) type PerRowTracked<'a> = (&'a [Vec<f32>], &'a [Vec<f32>]);

/// Variant of [`append_wave3_extra_branches`] accepting explicit per-row tracked parameter values
/// and errors (`CLI-04`).
pub(super) fn append_wave3_extra_branches_with_tracked(
    tree: &mut Tree,
    o: &Options,
    dm: &DiscreteModel,
    discrete_rows: Option<&[Vec<usize>]>,
    fit_result: Option<&FitResult>,
    per_row_tracked: Option<PerRowTracked<'_>>,
) -> Result<(), String> {
    set_limit_syst(tree, o.systematics);
    let n_rows = tree.columns.first().map_or(0, |(_, c)| match c {
        Column::F64(v) => v.len(),
        Column::F32(v) => v.len(),
        Column::I32(v) => v.len(),
        _ => 0,
    });
    if let Some(drows) = discrete_rows {
        for (s_idx, slot) in dm.slots.iter().enumerate() {
            if !tree.columns.iter().any(|(n, _)| n == &slot.index_name) {
                let col: Vec<i32> = drows
                    .iter()
                    .map(|row| row.get(s_idx).copied().unwrap_or(slot.default_index) as i32)
                    .collect();
                tree.columns
                    .push((slot.index_name.clone(), Column::I32(col)));
            }
        }
    }
    for (k, v) in &o.keyword_values {
        if let Ok(num) = v.parse::<f32>() {
            if num.is_finite() && !tree.columns.iter().any(|(name, _)| name == k) {
                tree.columns
                    .push((k.clone(), Column::F32(vec![num; n_rows])));
            }
        }
    }
    let tracked_params =
        resolve_wave3_tracked(dm, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let tracked_errors = resolve_wave3_tracked(dm, &o.track_errors, SelectorFlag::TrackErrors)?;
    if !tracked_params.is_empty() || !tracked_errors.is_empty() {
        if let Some((param_rows, error_rows)) = per_row_tracked {
            for (col_i, &idx) in tracked_params.iter().enumerate() {
                let name = &dm.base.names[idx];
                let col_name = format!("trackedParam_{name}");
                if !tree.columns.iter().any(|(n, _)| n == &col_name) {
                    let vals: Vec<f32> = param_rows
                        .iter()
                        .map(|row| row.get(col_i).copied().unwrap_or(f32::NAN))
                        .collect();
                    tree.columns.push((col_name, Column::F32(vals)));
                }
            }
            for (col_i, &idx) in tracked_errors.iter().enumerate() {
                let name = &dm.base.names[idx];
                let col_name = format!("trackedError_{name}");
                if !tree.columns.iter().any(|(n, _)| n == &col_name) {
                    let vals: Vec<f32> = error_rows
                        .iter()
                        .map(|row| row.get(col_i).copied().unwrap_or(f32::NAN))
                        .collect();
                    tree.columns.push((col_name, Column::F32(vals)));
                }
            }
            return Ok(());
        }
        let fallback_pt;
        let fr = match fit_result {
            Some(r) => Some(r),
            None => {
                fallback_pt = if has_floating_discrete(dm) {
                    discrete::fit_discrete(dm, &[], EnvelopeStrategy::Auto, &crate::quiet)
                        .ok()
                        .map(|d| d.best_fit)
                } else {
                    materialize_locked(dm)
                        .ok()
                        .and_then(|m| parametric::fit_parametric(&m, &[], None, &crate::quiet).ok())
                };
                fallback_pt.as_ref()
            }
        };
        for &idx in &tracked_params {
            let name = &dm.base.names[idx];
            let col_name = format!("trackedParam_{name}");
            let val = fr
                .and_then(|r| r.point.get(idx).copied())
                .unwrap_or(dm.base.initial[idx]) as f32;
            if !tree.columns.iter().any(|(n, _)| n == &col_name) {
                tree.columns
                    .push((col_name, Column::F32(vec![val; n_rows])));
            }
        }
        for &idx in &tracked_errors {
            let name = &dm.base.names[idx];
            let col_name = format!("trackedError_{name}");
            let err = fr
                .and_then(|r| {
                    r.names
                        .iter()
                        .position(|n| n == name)
                        .map(|pos| r.errors[pos])
                })
                .unwrap_or(0.0) as f32;
            if !tree.columns.iter().any(|(n, _)| n == &col_name) {
                tree.columns
                    .push((col_name, Column::F32(vec![err; n_rows])));
            }
        }
    }
    Ok(())
}

/// Build a `MultiDimFit` `limit` tree from a general (1D or multi-POI) [`MultiDimResult`], emitting one
/// `TLeafF` branch per active POI (plus the scanned nuisance branch for `--algo impact`, `CLI-10`),
/// `deltaNLL`, and optional constant `nll`/`nll0` matching CMS Combine v10.3.1 (`CLI-09`:
/// `abs NLL = nll0 + nll + deltaNLL`).
pub(super) fn mdf_tree_multi(res: &MultiDimResult, o: &Options, toy: i32) -> Tree {
    let base: Vec<(f64, f64, i32, f32)> = res
        .points
        .iter()
        .map(|pt| (0.0, 0.0, toy, pt.quantile_expected as f32))
        .collect();
    let mut t = limit_tree(&base, mh(o), o.seed);
    set_limit_syst(&mut t, o.systematics);
    for (k, name) in res.poi_names.iter().enumerate() {
        t.columns.push((
            name.clone(),
            Column::F32(
                res.points
                    .iter()
                    .map(|pt| pt.poi_values[k] as f32)
                    .collect(),
            ),
        ));
    }
    if let Some(imp) = &res.impact {
        if !t.columns.iter().any(|(n, _)| n == &imp.nuisance) {
            // Row order for `--algo impact`: row 0 = best fit (-1.0), row 1 = lo (+0.32), row 2 = hi (+0.32).
            let canonical = [
                imp.nuisance_fit[1] as f32,
                imp.nuisance_fit[0] as f32,
                imp.nuisance_fit[2] as f32,
            ];
            let col: Vec<f32> = (0..res.points.len())
                .map(|i| {
                    canonical
                        .get(i)
                        .copied()
                        .unwrap_or(imp.nuisance_fit[1] as f32)
                })
                .collect();
            t.columns.push((imp.nuisance.clone(), Column::F32(col)));
        }
    }
    t.columns.push((
        "deltaNLL".into(),
        Column::F32(res.points.iter().map(|pt| pt.delta_nll as f32).collect()),
    ));
    if o.save_nll {
        let nll0 = if o.rtd.remove_constant_zero_point {
            0.0
        } else {
            res.nll0
        };
        let nll_best = (res.best_nll - nll0) as f32;
        t.columns
            .push(("nll".into(), Column::F32(vec![nll_best; res.points.len()])));
        t.columns.push((
            "nll0".into(),
            Column::F32(vec![nll0 as f32; res.points.len()]),
        ));
    }
    t
}

/// The header of a fit tree: `fit_status`, `<poi>`, `<poi>Err`, `<poi>LoErr`, `<poi>HiErr`,
/// `numbadnll`, `nll_min` and (s+b) `nll_nll0`.
pub(super) fn fit_header(
    poi_name: &str,
    status: i32,
    poi: (f64, f64, f64, f64),
    numbadnll: i32,
    nll_min: f64,
    nll_ratio: Option<f64>,
) -> Vec<(String, Column)> {
    let mut b: Vec<(String, Column)> = vec![
        ("fit_status".into(), Column::I32(vec![status])),
        (poi_name.into(), Column::F64(vec![poi.0])),
        (format!("{poi_name}Err"), Column::F64(vec![poi.1])),
        (format!("{poi_name}LoErr"), Column::F64(vec![poi.2])),
        (format!("{poi_name}HiErr"), Column::F64(vec![poi.3])),
        ("numbadnll".into(), Column::I32(vec![numbadnll])),
        ("nll_min".into(), Column::F64(vec![nll_min])),
    ];
    if let Some(v) = nll_ratio {
        b.push(("nll_nll0".into(), Column::F64(vec![v])));
    }
    b
}

/// A fit tree's columns: its header, then the nuisances'. A nuisance of the name of a header column is left to the
/// header: with a `param` line on r Combine writes a second branch `r` of the same value, which a tree cannot be
/// asked for by name; `r_In` is written.
pub(super) fn with_header(
    mut header: Vec<(String, Column)>,
    nuisances: Vec<(String, Column)>,
) -> Vec<(String, Column)> {
    for column in nuisances {
        if !header.iter().any(|(name, _)| *name == column.0) {
            header.push(column);
        }
    }
    header
}

/// Build a Wave 3 `tree_fit_s` / `tree_fit_b` TTree with continuous nuisances and discrete indices.
#[allow(clippy::too_many_arguments)]
pub(super) fn wave3_fit_tree(
    tree_name: &str,
    dm: &DiscreteModel,
    poi_name: &str,
    res: Option<&FitResult>,
    combo: Option<&[usize]>,
    nll0: f64,
    poi_summary: (f64, f64, f64, f64),
    nll_ratio: Option<f64>,
) -> Tree {
    let (status, numbadnll, nll_min) = match res {
        Some(r) => (if r.converged { 0 } else { -1 }, 0, r.nll - nll0),
        None => (-1, -1, -1.0),
    };
    let mut cols = fit_header(poi_name, status, poi_summary, numbadnll, nll_min, nll_ratio);
    let mut seen_gobs = std::collections::HashSet::new();
    for c in &dm.base.constraints {
        if seen_gobs.insert(c.index) {
            let gname = format!("{}_In", dm.base.names[c.index]);
            let val = if res.is_some() {
                dm.base.gobs[c.index]
            } else {
                -999.0
            };
            if !cols.iter().any(|(n, _)| n == &gname) {
                cols.push((gname, Column::F64(vec![val])));
            }
        }
    }
    for (idx, pname) in dm.base.names.iter().enumerate() {
        if dm.base.constant.contains(&idx) || cols.iter().any(|(n, _)| n == pname) {
            continue;
        }
        let val = match res {
            Some(r) => r.point.get(idx).copied().unwrap_or(dm.base.initial[idx]),
            None => -999.0,
        };
        cols.push((pname.clone(), Column::F64(vec![val])));
    }
    for (s_idx, slot) in dm.slots.iter().enumerate() {
        if !cols.iter().any(|(n, _)| n == &slot.index_name) {
            let v = combo
                .and_then(|c| c.get(s_idx).copied())
                .unwrap_or(slot.default_index) as i32;
            cols.push((slot.index_name.clone(), Column::I32(vec![v])));
        }
    }
    Tree::new(tree_name, cols)
}

/// A TH1F with the bins `values` and errors `errors` on `[0, n]` (`CMS_th1x`, as Combine's shapes directories), its
/// entries the number of bins and its statistics summed from the values as given; titled as Combine titles it, with
/// its x axis named after the observable.
pub(super) fn th1f(
    name: &str,
    title: &str,
    x_title: &str,
    values: &[f64],
    errors: &[f64],
) -> Histogram {
    let n = values.len();
    let err2: Vec<f64> = errors.iter().map(|e| e * e).collect();
    let mut h = Histogram::new(
        HistogramClass::TH1F,
        name,
        title,
        Axis::Fixed {
            bins: n,
            min: 0.0,
            max: n as f64,
        },
    )
    .with_values(values)
    .with_variances(&err2);
    h.x_title = x_title.into();
    h.y_title = "Events / ( 1 )".into();
    let (mut sx, mut sx2) = (0.0, 0.0);
    for (k, v) in values.iter().enumerate() {
        let c = k as f64 + 0.5;
        sx += v * c;
        sx2 += v * c * c;
    }
    h.entries = Some(n as f64);
    h.stats = Some(vec![values.iter().sum(), err2.iter().sum(), sx, sx2]);
    h
}

/// Combine's data graph of a channel (`utils::makeDataGraph`): the observed counts (held in a TH1F, so rounded to
/// float) at the bin centres, x errors of half a bin, and ROOT's Poisson errors of the rounded counts.
pub(super) fn data_graph(title: &str, counts: &[f64]) -> Graph {
    let y: Vec<f64> = counts.iter().map(|&v| v as f32 as f64).collect();
    let (lo, hi): (Vec<f64>, Vec<f64>) = crate::root_math::poisson_errors(&y).into_iter().unzip();
    let x: Vec<f64> = (0..y.len()).map(|k| k as f64 + 0.5).collect();
    let half = vec![0.5; y.len()];
    Graph::with_asymmetric_errors("data", title, x, y, half.clone(), half, lo, hi)
}

/// Named directories to write into a ROOT output file.
pub(super) type Dirs<'a> = Vec<(&'a str, Result<Directory, WriteError>)>;

/// Write a file of the directories `dirs` and then the `trees`, in that order, uncompressed, with hep-root's writer.
pub(super) fn write(path: &Path, dirs: Dirs, trees: Vec<Tree>) -> Result<(), String> {
    let fail = |e: WriteError| match e {
        WriteError::Io(e) => e.to_string(), // already names the file
        e => format!("{}: {e}", path.display()),
    };
    let mut top = Directory::new();
    for (name, d) in dirs {
        top.add_directory(name, d.map_err(fail)?).map_err(fail)?;
    }
    for t in trees {
        top.add_tree(t).map_err(fail)?;
    }
    top.write_file(path, &hep_root::write::Options::default())
        .map_err(fail)
}

/// Build a Combine-compatible `toys` ROOT `Directory` storing `toys/toy_1..N` (or `toys/toy_asimov`)
/// plus `toys/toy_k_snapshot` trees for frequentist global observables (`CLI-14`, `CLI-22`).
pub(super) fn build_toys_directory(
    model: &Model,
    toys_slice: &[ToyDataset],
    is_asimov: bool,
) -> Result<Directory, WriteError> {
    let mut dir = Directory::new();
    let n_bins = model.bins.len();
    let bin_indices: Vec<i32> = (0..n_bins).map(|j| j as i32).collect();
    let mut per_ch: HashMap<&str, usize> = HashMap::new();
    let mut cms_th1x: Vec<f64> = Vec::with_capacity(n_bins);
    for ch in &model.channel_of {
        let local = per_ch.entry(ch.as_str()).or_insert(0);
        cms_th1x.push(*local as f64 + 0.5);
        *local += 1;
    }

    for (idx, toy) in toys_slice.iter().enumerate() {
        let toy_name = if is_asimov && toys_slice.len() == 1 {
            "toy_asimov".to_string()
        } else {
            format!("toy_{}", idx + 1)
        };
        let n_obs = if toy.n_obs.len() == n_bins {
            toy.n_obs.clone()
        } else {
            let mut v = vec![0.0; n_bins];
            let m = n_bins.min(toy.n_obs.len());
            v[..m].copy_from_slice(&toy.n_obs[..m]);
            v
        };
        let toy_tree = Tree::new(
            &toy_name,
            vec![
                ("bin_index".into(), Column::I32(bin_indices.clone())),
                (
                    "channel".into(),
                    Column::StdString(model.channel_of.clone()),
                ),
                ("bin".into(), Column::StdString(model.bins.clone())),
                ("CMS_th1x".into(), Column::F64(cms_th1x.clone())),
                ("n_obs".into(), Column::F64(n_obs)),
                ("seed".into(), Column::U64(vec![toy.seed; n_bins])),
                (
                    "signal_strength".into(),
                    Column::F64(vec![toy.signal_strength; n_bins]),
                ),
            ],
        );
        dir.add_tree(toy_tree)?;

        let mut snap_names: Vec<String> = Vec::new();
        let mut snap_vals: Vec<f64> = Vec::new();
        let mut snap_kinds: Vec<i32> = Vec::new();
        let mut snap_indices: Vec<i32> = Vec::new();
        for (k, &v) in toy.gobs.iter().enumerate() {
            if let Some(pname) = model.names.get(k) {
                snap_names.push(format!("{pname}_In"));
                snap_vals.push(v);
                snap_kinds.push(0);
                snap_indices.push(k as i32);
            }
        }
        for (j, &v) in toy.bb_gobs.iter().enumerate() {
            if model.bb.get(j).copied().unwrap_or(false) {
                let bb_nm = model
                    .bb_names
                    .get(j)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| format!("prop_bin{}_bin{j}", model.channel_of[j]));
                snap_names.push(format!("{bb_nm}_In"));
                snap_vals.push(v);
                snap_kinds.push(1);
                snap_indices.push(j as i32);
            }
        }
        if !snap_names.is_empty() {
            let snap_tree = Tree::new(
                format!("{toy_name}_snapshot"),
                vec![
                    ("name".into(), Column::StdString(snap_names)),
                    ("value".into(), Column::F64(snap_vals)),
                    ("kind".into(), Column::I32(snap_kinds)),
                    ("index".into(), Column::I32(snap_indices)),
                ],
            );
            dir.add_tree(snap_tree)?;
        }
    }
    Ok(dir)
}

/// A result file, laid out as Combine's: the `toys` directory, then the `limit` tree.
pub(super) fn write_result(path: &Path, limit: Tree) -> Result<(), String> {
    write(path, vec![("toys", Ok(Directory::new()))], vec![limit])
}

/// Write a result ROOT file with optional embedded `toys/toy_1..N` directory AND companion
/// `.toys.json` sidecar when `o.save_toys` is enabled (`CLI-14`, `CLI-22`).
pub(super) fn write_result_with_toys(
    path: &Path,
    limit: Tree,
    model: &Model,
    o: &Options,
    saved_toys: Option<(&[ToyDataset], bool)>,
) -> Result<(), String> {
    if o.save_toys {
        if let Some((toys_slice, is_asimov)) = saved_toys {
            let toys_dir = build_toys_directory(model, toys_slice, is_asimov);
            write(path, vec![("toys", toys_dir)], vec![limit])?;
            let sidecar = toys_companion_path(path);
            toys::save_toys(toys_slice, &sidecar)?;
            return Ok(());
        }
    }
    write_result(path, limit)
}
