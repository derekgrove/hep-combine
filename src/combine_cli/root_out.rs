//! ROOT output builders for `hep-combine combine`: `limit` TTrees, `hepFitDiagnostics` ROOT trees & shapes,
//! histogram/graph helpers, and output filename / companion-path formatting.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hep_root::write::{
    Axis, Column, Directory, Graph, Histogram, HistogramClass, Tree, WriteError,
};

use crate::discrete::DiscreteModel;
use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::pyfmt::g;
use crate::snapshot::Snapshot;
use crate::toys::{self, HybridNewGrid, ToyDataset};

use super::options::{
    eval_tracked, eval_wave3_tracked, resolve_tracked, resolve_wave3_tracked, Options, SelectorFlag,
};
use super::wave4::{WorkspaceFit, WorkspaceFitter};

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
    let mut stem = format!("{prefix}{}", o.name);
    if o.rtd.long_name {
        stem.push_str(&format!(".mH{}", g(o.mass as f64, 6)));
        for (k, v) in &o.keyword_values {
            stem.push_str(&format!(".{k}{v}"));
        }
    }
    stem
}

/// A JSON companion of a result file, named after it: `<root file>.<what>.json`.
fn companion_path(root_path: &Path, what: &str) -> PathBuf {
    PathBuf::from(format!("{}.{what}.json", root_path.display()))
}

/// Companion workspace snapshot path for a `hepCombine*.root` output file.
pub(super) fn snapshot_companion_path(root_path: &Path) -> PathBuf {
    companion_path(root_path, "snapshot")
}

/// Companion grid JSON path for `--singlePoint` / `HybridNew` output ROOT files.
pub(super) fn grid_companion_path(root_path: &Path) -> PathBuf {
    companion_path(root_path, "grid")
}

/// Write `value` indented, with a newline at the end.
pub(super) fn write_json(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let text =
        serde_json::to_string_pretty(value).map_err(|e| format!("{}: {e}", path.display()))?;
    std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
}

/// A row of the `limit` tree: `(limit, limitErr, iToy, quantileExpected)`.
pub(super) type LimitRow = (f64, f64, i32, f32);

/// Combine's `limit` tree of `rows`.
pub(super) fn limit_tree(rows: &[LimitRow], o: &Options) -> Tree {
    let n = rows.len();
    let limits = rows.iter().map(|r| r.0).collect();
    let errors = rows.iter().map(|r| r.1).collect();
    let toys = rows.iter().map(|r| r.2).collect();
    let quantiles = rows.iter().map(|r| r.3).collect();
    Tree::new(
        "limit",
        vec![
            ("limit".into(), Column::F64(limits)),
            ("limitErr".into(), Column::F64(errors)),
            ("mh".into(), Column::F64(vec![mh(o); n])),
            ("syst".into(), Column::I32(vec![o.systematics as i32; n])),
            ("iToy".into(), Column::I32(toys)),
            ("iSeed".into(), Column::I32(vec![o.seed; n])),
            ("iChannel".into(), Column::I32(vec![0; n])),
            ("t_cpu".into(), Column::F32(vec![0.0; n])),
            ("t_real".into(), Column::F32(vec![0.0; n])),
            ("quantileExpected".into(), Column::F32(quantiles)),
        ],
    )
}

/// Append a branch, unless the tree has one of that name.
pub(super) fn add_branch(tree: &mut Tree, name: impl Into<String>, column: Column) {
    let name = name.into();
    if !tree.columns.iter().any(|(n, _)| *n == name) {
        tree.columns.push((name, column));
    }
}

/// Append a branch of one value for all rows of a `limit` tree, unless the tree has one of that name.
fn add_constant_branch(tree: &mut Tree, name: impl Into<String>, value: f32) {
    let column = Column::F32(vec![value; tree.entries()]);
    add_branch(tree, name, column);
}

/// Append the branches of `--saveNLL`: the NLL of each row above `nll0`, and `nll0` itself.
pub(super) fn add_nll_branches(tree: &mut Tree, o: &Options, nll: Vec<f32>, nll0: f64) {
    if o.save_nll {
        add_branch(tree, "nll", Column::F32(nll));
        add_constant_branch(tree, "nll0", nll0 as f32);
    }
}

/// Append the numeric `--keyword-value` pairs as branches.
pub(super) fn add_keyword_branches(tree: &mut Tree, o: &Options) {
    for (key, value) in &o.keyword_values {
        if let Some(number) = value.parse::<f32>().ok().filter(|v| v.is_finite()) {
            add_constant_branch(tree, key, number);
        }
    }
}

/// Append the per-run branches of a binned model: the `--keyword-value` numbers and, at `fit_result` or else at the
/// best fit, the `--trackParameters` values and `--trackErrors` errors.
fn add_binned_branches(
    tree: &mut Tree,
    model: &Model,
    o: &Options,
    fit_result: Option<&FitResult>,
) -> Result<(), String> {
    let params = resolve_tracked(model, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let errors = resolve_tracked(model, &o.track_errors, SelectorFlag::TrackErrors)?;
    add_keyword_branches(tree, o);
    if params.is_empty() && errors.is_empty() {
        return Ok(());
    }
    let best_fit;
    let fit_result = match fit_result {
        Some(r) => r,
        None => {
            best_fit = fit(model, &[], None, &crate::quiet)?;
            &best_fit
        }
    };
    for (p, (value, _)) in params.iter().zip(eval_tracked(model, fit_result, &params)) {
        add_constant_branch(tree, format!("trackedParam_{}", p.name(model)), value);
    }
    for (p, (_, error)) in errors.iter().zip(eval_tracked(model, fit_result, &errors)) {
        add_constant_branch(tree, format!("trackedError_{}", p.name(model)), error);
    }
    Ok(())
}

/// Append a branch for every discrete index of a workspace: its value in each row's combination.
pub(super) fn add_index_branches(tree: &mut Tree, dm: &DiscreteModel, combos: &[Vec<usize>]) {
    for (s_idx, slot) in dm.slots.iter().enumerate() {
        let column = combos
            .iter()
            .map(|combo| combo.get(s_idx).copied().unwrap_or(slot.default_index) as i32)
            .collect();
        add_branch(tree, &slot.index_name, Column::I32(column));
    }
}

/// Append the per-run branches of a workspace: its discrete indices (`combos`, a combination per row), the
/// `--keyword-value` numbers and, at `fit_result` or else at the best fit, the tracked parameters and errors.
pub(super) fn add_workspace_branches(
    tree: &mut Tree,
    o: &Options,
    dm: &DiscreteModel,
    combos: &[Vec<usize>],
    fit_result: Option<&FitResult>,
) -> Result<(), String> {
    add_index_branches(tree, dm, combos);
    add_keyword_branches(tree, o);
    let params = resolve_wave3_tracked(dm, &o.track_parameters, SelectorFlag::TrackParameters)?;
    let errors = resolve_wave3_tracked(dm, &o.track_errors, SelectorFlag::TrackErrors)?;
    if params.is_empty() && errors.is_empty() {
        return Ok(());
    }
    let best_fit = match fit_result {
        Some(_) => None,
        None => WorkspaceFitter::new(dm)
            .and_then(|fitter| fitter.fit(&[], &crate::quiet))
            .ok(),
    };
    let (values, sigmas) = match fit_result.or(best_fit.as_ref().map(|best| &best.fit)) {
        Some(at) => eval_wave3_tracked(dm, at, &params, &errors),
        // no fit: the parameters where they start, without errors
        None => (
            params.iter().map(|&k| dm.base.initial[k] as f32).collect(),
            vec![0.0; errors.len()],
        ),
    };
    for (&k, value) in params.iter().zip(values) {
        add_constant_branch(tree, format!("trackedParam_{}", dm.base.names[k]), value);
    }
    for (&k, sigma) in errors.iter().zip(sigmas) {
        add_constant_branch(tree, format!("trackedError_{}", dm.base.names[k]), sigma);
    }
    Ok(())
}

/// What a method was run on, which its result file takes extra branches from.
pub(super) enum Source<'a> {
    /// A binned model, and the path of its card.
    Binned(&'a Model, &'a str),
    /// A workspace, its discrete indices at their defaults.
    Workspace(&'a DiscreteModel),
    /// Saved grid points alone, without a card.
    Grid,
}

/// The result file of a method, `hepCombine<name>.<method>.mH<mass>.root`, and its companions.
pub(super) struct Output<'a> {
    pub(super) path: PathBuf,
    /// What a saved workspace snapshot is called.
    pub(super) label: &'a str,
    source: Source<'a>,
    o: &'a Options,
}

impl<'a> Output<'a> {
    pub(super) fn new(method: &'a str, source: Source<'a>, o: &'a Options) -> Self {
        Self {
            path: file_name(o, method),
            label: method,
            source,
            o,
        }
    }

    /// Append the run's extra branches to `tree`, the tracked parameters at `fit_result` or else at the best fit.
    pub(super) fn add_run_branches(
        &self,
        tree: &mut Tree,
        fit_result: Option<&FitResult>,
    ) -> Result<(), String> {
        match self.source {
            Source::Binned(model, _) => add_binned_branches(tree, model, self.o, fit_result),
            Source::Workspace(dm) => {
                let combos = vec![dm.default_combo(); tree.entries()];
                add_workspace_branches(tree, self.o, dm, &combos, fit_result)
            }
            Source::Grid => Ok(()),
        }
    }

    /// Write the `limit` tree of `rows` with the run's extra branches (`add_run_branches`) and, with `--saveToys`,
    /// `toys` (`write_tree`).
    pub(super) fn write(
        &self,
        rows: &[LimitRow],
        fit_result: Option<&FitResult>,
        toys: &[ToyDataset],
    ) -> Result<(), String> {
        let mut tree = limit_tree(rows, self.o);
        self.add_run_branches(&mut tree, fit_result)?;
        self.write_tree(tree, toys)
    }

    /// Write a complete `tree`, and with `--saveToys` the `toys` (`CLI-14`, `CLI-22`).
    pub(super) fn write_tree(&self, tree: Tree, toys: &[ToyDataset]) -> Result<(), String> {
        if self.o.save_toys && !toys.is_empty() {
            self.write_tree_and_toys(tree, toys)
        } else {
            write_result(&self.path, tree)
        }
    }

    /// Write a complete `tree` and the `toys` of a binned model, both in the file and as its `.toys.json` companion.
    pub(super) fn write_tree_and_toys(
        &self,
        tree: Tree,
        toys: &[ToyDataset],
    ) -> Result<(), String> {
        let Source::Binned(model, _) = self.source else {
            return write_result(&self.path, tree);
        };
        let directory = build_toys_directory(model, toys, self.o.toys == -1);
        write(&self.path, vec![("toys", directory)], vec![tree])?;
        self.save_toys(toys)
    }

    /// Write `toys` as the result file's `.toys.json` companion alone.
    pub(super) fn save_toys(&self, toys: &[ToyDataset]) -> Result<(), String> {
        toys::save_toys(toys, &self.toys_path())
    }

    /// Write `value` as the result file's `.<what>.json` companion.
    pub(super) fn save_companion(
        &self,
        what: &str,
        value: &serde_json::Value,
    ) -> Result<PathBuf, String> {
        let path = companion_path(&self.path, what);
        write_json(&path, value)?;
        Ok(path)
    }

    pub(super) fn toys_path(&self) -> PathBuf {
        companion_path(&self.path, "toys")
    }

    /// Write a hypothesis-test grid next to the result file, and to `--saveGrid`.
    pub(super) fn save_grid(&self, grid: &HybridNewGrid) -> Result<(), String> {
        toys::save_grid(grid, &grid_companion_path(&self.path))?;
        match &self.o.save_grid {
            Some(path) => toys::save_grid(grid, Path::new(path)),
            None => Ok(()),
        }
    }

    /// `--saveWorkspace`: write the binned model at `fit_result`, or as it stands, as the result file's
    /// `.snapshot.json` companion (`hep_combine_snapshot_v1`).
    pub(super) fn save_snapshot(&self, fit_result: Option<&FitResult>) -> Result<(), String> {
        let Source::Binned(model, card_path) = self.source else {
            return Ok(());
        };
        if !self.o.save_workspace {
            return Ok(());
        }
        let mass = Some(mh(self.o));
        let snapshot = match fit_result {
            Some(at) => Snapshot::capture_with_mass(model, at, self.label, mass),
            None => Snapshot::capture_state(model, self.label, mass),
        };
        let mut value = snapshot.to_json();
        if let Some(object) = value.as_object_mut() {
            let card = std::fs::canonicalize(card_path)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| card_path.to_string());
            object.insert("datacard".into(), card.into());
        }
        let path = self.save_companion("snapshot", &value)?;
        println!(
            "Saved workspace snapshot '{}' to {}",
            snapshot.label,
            path.display()
        );
        Ok(())
    }

    /// `--saveWorkspace` at the best fit with `fixed` held (the model as it stands where that fit fails).
    pub(super) fn save_snapshot_of_fit(&self, fixed: &[(String, f64)]) -> Result<(), String> {
        match self.source {
            Source::Binned(model, _) if self.o.save_workspace => {
                self.save_snapshot(fit(model, fixed, None, &crate::quiet).ok().as_ref())
            }
            _ => Ok(()),
        }
    }
}

/// A fit as a row of a fit tree.
pub(super) struct FitRow {
    status: i32,
    /// The POI with its error, lower and upper error.
    pub(super) poi: (f64, f64, f64, f64),
    numbadnll: i32,
    nll_min: f64,
    /// `nll_nll0`, which the tree of a signal-plus-background fit has.
    nll_ratio: Option<f64>,
}

impl FitRow {
    /// The fit `res`, its NLL measured from `nll0`.
    pub(super) fn fitted(
        res: &FitResult,
        nll0: f64,
        poi: (f64, f64, f64, f64),
        nll_ratio: Option<f64>,
    ) -> Self {
        Self {
            status: if res.converged { 0 } else { -1 },
            poi,
            numbadnll: 0,
            nll_min: res.nll - nll0,
            nll_ratio,
        }
    }

    /// A fit that gave no result, filled as Combine fills it: status and numbadnll -1, the POI at its value `r` for
    /// that fit, its errors 0. `nll_min` is -1 for a fit skipped (`--skipBOnlyFit`, `--skipSBFit`), and where the NLL
    /// ended for a fit in which nothing floats.
    pub(super) fn unfitted(r: f64, nll_min: f64, nll_ratio: Option<f64>) -> Self {
        Self {
            status: -1,
            poi: (r, 0.0, 0.0, 0.0),
            numbadnll: -1,
            nll_min,
            nll_ratio,
        }
    }
}

/// A fit tree: `fit_status`, `<poi>`, `<poi>Err`, `<poi>LoErr`, `<poi>HiErr`, `numbadnll`, `nll_min` and (s+b)
/// `nll_nll0` of `rows`, then the nuisances' columns. A nuisance of the name of one of those is left to it: with a
/// `param` line on r Combine writes a second branch `r` of the same value, which a tree cannot be asked for by name;
/// `r_In` is written.
pub(super) fn fit_tree(
    name: &str,
    poi_name: &str,
    rows: &[&FitRow],
    nuisances: Vec<(String, Column)>,
) -> Tree {
    let ints = |pick: fn(&FitRow) -> i32| Column::I32(rows.iter().map(|r| pick(r)).collect());
    let floats = |pick: fn(&FitRow) -> f64| Column::F64(rows.iter().map(|r| pick(r)).collect());
    let mut header = vec![
        ("fit_status".into(), ints(|r| r.status)),
        (poi_name.into(), floats(|r| r.poi.0)),
        (format!("{poi_name}Err"), floats(|r| r.poi.1)),
        (format!("{poi_name}LoErr"), floats(|r| r.poi.2)),
        (format!("{poi_name}HiErr"), floats(|r| r.poi.3)),
        ("numbadnll".into(), ints(|r| r.numbadnll)),
        ("nll_min".into(), floats(|r| r.nll_min)),
    ];
    let ratios: Option<Vec<f64>> = rows.iter().map(|r| r.nll_ratio).collect();
    if let Some(ratios) = ratios {
        header.push(("nll_nll0".into(), Column::F64(ratios)));
    }
    let mut tree = Tree::new(name, header);
    for (nuisance, column) in nuisances {
        add_branch(&mut tree, nuisance, column);
    }
    tree
}

/// The fit tree of a workspace: the fit's `row`, and at `best` (-999 without it) the continuous nuisances and the
/// discrete indices.
pub(super) fn wave3_fit_tree(
    name: &str,
    dm: &DiscreteModel,
    poi_name: &str,
    best: Option<&WorkspaceFit>,
    row: &FitRow,
) -> Tree {
    let mut nuisances = Vec::new();
    for c in &dm.base.constraints {
        let observable = best.map_or(-999.0, |_| dm.base.gobs[c.index]);
        let name = format!("{}_In", dm.base.names[c.index]);
        nuisances.push((name, Column::F64(vec![observable])));
    }
    for (idx, name) in dm.base.names.iter().enumerate() {
        if !dm.base.constant.contains(&idx) {
            let value = best.map_or(-999.0, |best| {
                let fitted = best.fit.point.get(idx).copied();
                fitted.unwrap_or(dm.base.initial[idx])
            });
            nuisances.push((name.clone(), Column::F64(vec![value])));
        }
    }
    let mut tree = fit_tree(name, poi_name, &[row], nuisances);
    let combo = best.map_or(Vec::new(), |best| best.combo.clone());
    add_index_branches(&mut tree, dm, &[combo]);
    tree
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
fn build_toys_directory(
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
fn write_result(path: &Path, limit: Tree) -> Result<(), String> {
    write(path, vec![("toys", Ok(Directory::new()))], vec![limit])
}
