//! Physical-binning `PostFitShapes` engine and uncompressed ROOT writer (`PostFitShapesFromWorkspace`
//! equivalent), with exact Schur-complement covariance conditioning when freezing parameters.
//!
//! Unlike Combine's `FitDiagnostics --saveShapes` (which writes unit-binned `[0, n]` `CMS_th1x`
//! histograms), this module restores each channel's exact physical bin edges from
//! [`crate::shapes::Expanded::bin_edges`] (1D `TH1D` with exact variable/fixed x edges, 2D `TH2D`
//! with exact x and y edges, or `[0, 1, ..., n]` fallback for pure counting channels) and lays
//! out per-channel directories matching CombineHarvester's `PostFitShapesFromWorkspace`:
//!
//! - `<channel>_prefit/` (when `include_prefit`)
//! - `<channel>_postfit/` (from `fit_s` when available, else `fit_b`)
//! - `<channel>_fit_b/` (when `include_fit_b`)
//! - `<channel>_fit_s/` (when `include_fit_s` and S+B fit is available)
//!
//! Each directory contains `data_obs` (with `BinErrorOption::Poisson`), every process histogram,
//! `TotalBkg`, `TotalSig`, and `TotalProcs`. When `covariance: true`, each directory also stores
//! `total_covar` (bin-by-bin total covariance `TH2D`), `covar` (process-by-process integrated yield
//! covariance `TH2D` with process bin labels), and `correl` (process-by-process correlation `TH2D`),
//! and top-level `<channel>_cov` and `<channel>_cor` matrices are written once per channel (avoiding
//! CombineHarvester's duplicate-cycle bug).
//!
//! ## Fixed Schur-Complement Freeze Conditioning
//!
//! CombineHarvester's `PostFitShapesFromWorkspace --freeze` naively zeroes frozen parameter rows
//! and columns in the post-fit covariance matrix without conditioning the remaining free parameters.
//! That overestimates post-fit uncertainties whenever frozen parameters are correlated with free
//! parameters. Here, freezing parameter set $B$ computes the exact Gaussian conditional covariance
//! on the remaining free parameters $A$:
//!
//! $$\Sigma_{A \mid B} = \Sigma_{AA} - \Sigma_{AB} \Sigma_{BB}^{+} \Sigma_{BA}$$
//!
//! using a symmetrized Moore-Penrose pseudoinverse $\Sigma_{BB}^{+}$ (eigenvalue threshold
//! $10^{-12} \lambda_{\max}$) so rank-deficient or already-fixed frozen blocks remain numerically
//! stable, and PSD-clamping tiny floating-point roundoff eigenvalues. When a frozen entry specifies
//! `"name=value"`, the free parameters' central point is also shifted to the exact Gaussian
//! conditional mean $\mu_{A \mid B} = \hat\theta_A + \Sigma_{AB} \Sigma_{BB}^{+} (v_B - \hat\theta_B)$.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hep_root::histogram::BinErrorOption;
use hep_root::write::{
    Axis, Directory, Histogram, HistogramClass, Options as RootWriteOptions, WriteError,
};
use nalgebra::{DMatrix, DVector};
use serde_json::{json, Map, Value};

use crate::datacard::Datacard;
use crate::diagnostics::{
    background_only_fixed, bb_conditional_variance, full_covariance, prior_covariance,
    validate_covariance, yields_detailed, ChannelProcessCovariance, YieldExtras,
};
use crate::fit::{fit, FitResult};
use crate::model::Model;
use crate::shapes::{self, BinEdges};

/// Options controlling [`compute_postfit_shapes`] and [`write_postfit_shapes`].
#[derive(Debug, Clone)]
pub struct PostFitShapesOptions {
    /// Number of parameter draws for yield uncertainties (`0` = deterministic linear propagation).
    pub toys: usize,
    /// RNG seed for toy resampling when `toys > 0`.
    pub seed: u64,
    /// Whether to compute and write per-channel bin-by-bin (`total_covar`) and process-by-process
    /// (`covar`, `correl`, top-level `<ch>_cov`, `<ch>_cor`) covariance/correlation matrices.
    pub covariance: bool,
    /// Parameters to freeze during post-fit/pre-fit uncertainty propagation, each formatted as
    /// `"param"` (freeze at current value) or `"param=value"` (freeze at `value` and shift the
    /// conditional mean of correlated free parameters). Conditioned via exact Schur complement.
    pub frozen_params: Vec<String>,
    /// Include `<ch>_prefit/` shapes.
    pub include_prefit: bool,
    /// Include B-only fit (`<ch>_fit_b/`, and `<ch>_postfit/` when `include_fit_s` is false).
    pub include_fit_b: bool,
    /// Include S+B fit (`<ch>_fit_s/`, and `<ch>_postfit/`).
    pub include_fit_s: bool,
}

impl Default for PostFitShapesOptions {
    fn default() -> Self {
        Self {
            toys: 0,
            seed: 1,
            covariance: false,
            frozen_params: Vec::new(),
            include_prefit: true,
            include_fit_b: true,
            include_fit_s: true,
        }
    }
}

/// One histogram's bin contents and symmetric 1-sigma bin uncertainties.
///
/// For 1D channels, entries are ordered by increasing x bin `0..nx`.
/// For 2D channels, entries are in Combine's `FastHisto2D` order `ix * ny + iy`
/// (outer `ix` in `0..nx`, inner `iy` in `0..ny`); [`PostFitShapesSummary::write_root`]
/// transposes them into ROOT's x-fastest `TH2D` cell order on write.
#[derive(Debug, Clone, PartialEq)]
pub struct HistogramData {
    /// Histogram object name inside its channel directory (e.g. process name, `TotalBkg`).
    pub name: String,
    /// Bin contents.
    pub values: Vec<f64>,
    /// Symmetric 1-sigma bin errors.
    pub errors: Vec<f64>,
}

impl HistogramData {
    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "name": self.name,
            "values": self.values,
            "errors": self.errors,
        })
    }
}

/// All shapes and optional covariance matrices for one channel at one stage.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelShapes {
    /// Original channel name (from `Model::channel_of`).
    pub channel: String,
    /// ROOT directory name (e.g. `"ch1_prefit"`, `"ch1_postfit"`, `"ch1_fit_b"`, `"ch1_fit_s"`).
    pub directory: String,
    /// Physical bin edges (1D or 2D; unit-width `[0..=n]` fallback for counting channels).
    pub bin_edges: BinEdges,
    /// Observed data counts (`data_obs`) in channel bin order.
    pub data_obs: Vec<f64>,
    /// Individual process histograms in datacard order.
    pub processes: Vec<HistogramData>,
    /// Sum of background processes (`TotalBkg`).
    pub total_bkg: HistogramData,
    /// Sum of signal processes (`TotalSig`).
    pub total_sig: HistogramData,
    /// Sum of all processes (`TotalProcs`).
    pub total_procs: HistogramData,
    /// Per-bin total yield covariance matrix (`n_bins x n_bins`), when `options.covariance` is true.
    pub total_covar: Option<Vec<Vec<f64>>>,
    /// Process-by-process integrated yield covariance and correlation, when `options.covariance` is true.
    pub process_covariance: Option<ChannelProcessCovariance>,
}

impl ChannelShapes {
    /// Look up an individual process histogram by name.
    pub fn process(&self, name: &str) -> Option<&HistogramData> {
        self.processes.iter().find(|p| p.name == name)
    }

    /// Serialize as JSON.
    pub fn to_json(&self) -> Value {
        let edges_json = match &self.bin_edges {
            BinEdges::OneD(x) => json!({ "dim": 1, "x": x }),
            BinEdges::TwoD { x, y } => json!({ "dim": 2, "x": x, "y": y }),
        };
        let mut procs = Map::new();
        for p in &self.processes {
            procs.insert(p.name.clone(), p.to_json());
        }
        let mut out = Map::new();
        out.insert("channel".into(), json!(self.channel));
        out.insert("directory".into(), json!(self.directory));
        out.insert("bin_edges".into(), edges_json);
        out.insert("data_obs".into(), json!(self.data_obs));
        out.insert("processes".into(), Value::Object(procs));
        out.insert("TotalBkg".into(), self.total_bkg.to_json());
        out.insert("TotalSig".into(), self.total_sig.to_json());
        out.insert("TotalProcs".into(), self.total_procs.to_json());
        if let Some(tc) = &self.total_covar {
            out.insert("total_covar".into(), json!(tc));
        }
        if let Some(pc) = &self.process_covariance {
            out.insert(
                "process_covariance".into(),
                json!({
                    "processes": pc.processes,
                    "covariance": pc.covariance,
                    "correlation": pc.correlation,
                }),
            );
        }
        Value::Object(out)
    }
}

/// One stage (`prefit`, `postfit`, `fit_b`, or `fit_s`) across all channels.
#[derive(Debug, Clone, PartialEq)]
pub struct StageShapes {
    /// Stage label (`"prefit"`, `"postfit"`, `"fit_b"`, or `"fit_s"`).
    pub stage: String,
    /// Per-channel shapes in model channel order.
    pub channels: Vec<ChannelShapes>,
}

impl StageShapes {
    /// Look up one channel's shapes by original channel name.
    pub fn channel(&self, name: &str) -> Option<&ChannelShapes> {
        self.channels.iter().find(|c| c.channel == name)
    }
}

/// Structured summary returned by [`compute_postfit_shapes`] and [`write_postfit_shapes`].
#[derive(Debug, Clone)]
pub struct PostFitShapesSummary {
    /// Path of the written ROOT file, if written via [`write_postfit_shapes`].
    pub output_path: Option<PathBuf>,
    /// Stages computed (`prefit`, `postfit`, `fit_b`, `fit_s`, as enabled).
    pub stages: Vec<StageShapes>,
    /// Which fit (`"fit_s"` or `"fit_b"`) populates the `<ch>_postfit/` alias, if any.
    pub postfit_source: Option<String>,
    /// Frozen parameter specs applied via Schur-complement conditioning.
    pub frozen_params: Vec<String>,
    /// Number of toy draws (`0` = deterministic linear propagation).
    pub toys: usize,
    /// Toy RNG seed.
    pub seed: u64,
    /// Whether covariance/correlation matrices were computed.
    pub covariance: bool,
}

impl PostFitShapesSummary {
    /// Look up a stage (`"prefit"`, `"postfit"`, `"fit_b"`, `"fit_s"`).
    pub fn stage(&self, name: &str) -> Option<&StageShapes> {
        self.stages.iter().find(|s| s.stage == name)
    }

    /// Look up one channel inside a named stage.
    pub fn channel(&self, stage: &str, channel: &str) -> Option<&ChannelShapes> {
        self.stage(stage)?.channel(channel)
    }

    /// Serialize the full shapes, bin edges, uncertainties, and optional covariances to JSON.
    pub fn to_json(&self) -> Value {
        let mut stages_map = Map::new();
        for stage in &self.stages {
            let mut ch_map = Map::new();
            for ch in &stage.channels {
                ch_map.insert(ch.channel.clone(), ch.to_json());
            }
            stages_map.insert(stage.stage.clone(), Value::Object(ch_map));
        }
        let mut out = Map::new();
        if let Some(p) = &self.output_path {
            out.insert("output_path".into(), json!(p.to_string_lossy()));
        }
        if let Some(src) = &self.postfit_source {
            out.insert("postfit_source".into(), json!(src));
        }
        out.insert("frozen_params".into(), json!(self.frozen_params));
        out.insert("toys".into(), json!(self.toys));
        out.insert("seed".into(), json!(self.seed));
        out.insert("covariance".into(), json!(self.covariance));
        out.insert("stages".into(), Value::Object(stages_map));
        Value::Object(out)
    }

    /// Write this summary to an uncompressed ROOT file at `path` using `hep-root`'s writer.
    pub fn write_root(&self, path: &Path) -> Result<(), String> {
        let fail = |e: WriteError| match e {
            WriteError::Io(io) => format!("{}: {io}", path.display()),
            other => format!("{}: {other}", path.display()),
        };
        let mut top = Directory::new();
        for stage in &self.stages {
            for ch in &stage.channels {
                let mut dir = Directory::new();
                // Observed data (unweighted, Poisson error option matching PostFitShapesFromWorkspace)
                dir.add_histogram(make_data_hist(&ch.bin_edges, &ch.data_obs))
                    .map_err(fail)?;
                // Individual process shapes
                for p in &ch.processes {
                    dir.add_histogram(make_shape_hist(
                        &p.name,
                        &format!("{} in {}", p.name, ch.directory),
                        &ch.bin_edges,
                        &p.values,
                        &p.errors,
                    ))
                    .map_err(fail)?;
                }
                // Totals (always written, matching PostFitShapesFromWorkspace)
                dir.add_histogram(make_shape_hist(
                    "TotalBkg",
                    &format!("Total background in {}", ch.directory),
                    &ch.bin_edges,
                    &ch.total_bkg.values,
                    &ch.total_bkg.errors,
                ))
                .map_err(fail)?;
                dir.add_histogram(make_shape_hist(
                    "TotalSig",
                    &format!("Total signal in {}", ch.directory),
                    &ch.bin_edges,
                    &ch.total_sig.values,
                    &ch.total_sig.errors,
                ))
                .map_err(fail)?;
                dir.add_histogram(make_shape_hist(
                    "TotalProcs",
                    &format!("Total signal+background in {}", ch.directory),
                    &ch.bin_edges,
                    &ch.total_procs.values,
                    &ch.total_procs.errors,
                ))
                .map_err(fail)?;
                if let Some(tc) = &ch.total_covar {
                    dir.add_histogram(make_bin_covar_hist(
                        "total_covar",
                        &format!("Bin-by-bin total covariance in {}", ch.directory),
                        tc,
                    ))
                    .map_err(fail)?;
                }
                if let Some(pc) = &ch.process_covariance {
                    if !pc.processes.is_empty() {
                        dir.add_histogram(make_process_matrix_hist(
                            "covar",
                            &format!("Process yield covariance in {}", ch.directory),
                            &pc.processes,
                            &pc.covariance,
                        ))
                        .map_err(fail)?;
                        dir.add_histogram(make_process_matrix_hist(
                            "correl",
                            &format!("Process yield correlation in {}", ch.directory),
                            &pc.processes,
                            &pc.correlation,
                        ))
                        .map_err(fail)?;
                    }
                }
                top.add_directory(&ch.directory, dir).map_err(fail)?;
            }
        }
        // Top-level `<ch>_cov` and `<ch>_cor` once per channel (preferring postfit, else prefit),
        // matching PostFitShapesFromWorkspace without its duplicate-cycle write bug.
        if self.covariance {
            if let Some(stage) = self.stage("postfit").or_else(|| self.stage("prefit")) {
                for ch in &stage.channels {
                    if let Some(pc) = &ch.process_covariance {
                        if !pc.processes.is_empty() {
                            top.add_histogram(make_process_matrix_hist(
                                &format!("{}_cov", ch.channel),
                                &format!("Process yield covariance in {}", ch.channel),
                                &pc.processes,
                                &pc.covariance,
                            ))
                            .map_err(fail)?;
                            top.add_histogram(make_process_matrix_hist(
                                &format!("{}_cor", ch.channel),
                                &format!("Process yield correlation in {}", ch.channel),
                                &pc.processes,
                                &pc.correlation,
                            ))
                            .map_err(fail)?;
                        }
                    }
                }
            }
        }
        top.write_file(path, &RootWriteOptions::default())
            .map_err(fail)
    }
}

/// Parse a frozen parameter specification `"selector"` or `"selector=value"`, splitting on `=`
/// only at brace depth 0 so regex patterns inside `rgx{...}` / `var{...}` stay intact.
fn parse_frozen_spec(spec: &str) -> Result<(&str, Option<f64>), String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty frozen parameter specification".into());
    }
    let mut depth: usize = 0;
    let mut eq_pos = None;
    for (idx, ch) in trimmed.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            '=' if depth == 0 => {
                eq_pos = Some(idx);
                break;
            }
            _ => {}
        }
    }
    if let Some(pos) = eq_pos {
        let name = trimmed[..pos].trim();
        let val_str = trimmed[pos + 1..].trim();
        if name.is_empty() {
            return Err(format!("missing parameter selector before '=' in '{spec}'"));
        }
        let val: f64 = val_str
            .parse()
            .map_err(|_| format!("invalid frozen parameter value in '{spec}'"))?;
        if !val.is_finite() {
            return Err(format!("non-finite frozen parameter value in '{spec}'"));
        }
        Ok((name, Some(val)))
    } else {
        Ok((trimmed, None))
    }
}

/// Resolved freeze targets across regular model parameters (`Model::names`) and active
/// merged Barlow–Beeston-lite bin parameters (`Model::bb_names`).
struct ResolvedFreezes {
    params: HashMap<usize, Option<f64>>,
    bb_bins: HashMap<usize, Option<f64>>,
}

/// Expand comma-separated / regex / wildcard / keyword freeze selectors (`rgx{...}`, `var{...}`,
/// `all`, `allConstrainedNuisances`, `prop_bin*`, literal names, and optional `=value` targets)
/// via [`crate::selector`] (`EXT-43.2`).
fn resolve_frozen_specs(model: &Model, specs: &[String]) -> Result<ResolvedFreezes, String> {
    use crate::selector::{all_params, resolve_selector, split_top_level, ParamRef, SelectorScope};

    let mut params: HashMap<usize, Option<f64>> = HashMap::new();
    let mut bb_bins: HashMap<usize, Option<f64>> = HashMap::new();
    let all_pool = all_params(model);

    for raw_spec in specs {
        for raw_token in split_top_level(raw_spec, ',')? {
            let token = raw_token.trim();
            if token.is_empty() {
                continue;
            }
            let (sel, val) = parse_frozen_spec(token)?;
            let matched: Vec<ParamRef> = if !sel.starts_with("rgx{")
                && !sel.starts_with("var{")
                && (sel.contains('*') || sel.contains('?'))
            {
                all_pool
                    .iter()
                    .copied()
                    .filter(|p| crate::datacard::matches(sel, p.name(model)))
                    .collect()
            } else {
                resolve_selector(model, sel, SelectorScope::Nuisances).map_err(|e| {
                    if let Some(rest) = e.strip_prefix("unknown parameter ") {
                        format!("unknown frozen parameter {rest}")
                    } else {
                        e
                    }
                })?
            };
            for p in matched {
                match p {
                    ParamRef::Param(idx) => {
                        params.insert(idx, val);
                    }
                    ParamRef::BbBin(b) => {
                        bb_bins.insert(b, val);
                    }
                }
            }
        }
    }
    Ok(ResolvedFreezes { params, bb_bins })
}

/// Compute the Moore-Penrose pseudoinverse of a symmetric matrix `m`, keeping eigenvalues above
/// `1e-12 * max_ev`. Handles rank-deficient and all-zero blocks cleanly.
fn symmetric_pinv(m: &DMatrix<f64>) -> DMatrix<f64> {
    let k = m.nrows();
    if k == 0 {
        return DMatrix::zeros(0, 0);
    }
    let sym = (m + m.transpose()) * 0.5;
    let eig = sym.clone().symmetric_eigen();
    let max_ev = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    if max_ev <= 0.0 {
        return DMatrix::zeros(k, k);
    }
    let tol = 1e-12 * max_ev;
    let mut inv = DMatrix::zeros(k, k);
    for j in 0..k {
        let ev = eig.eigenvalues[j];
        if ev > tol {
            let v = eig.eigenvectors.column(j);
            inv += (v * v.transpose()) * (1.0 / ev);
        }
    }
    inv
}

/// Project a symmetric matrix onto the positive semi-definite cone when tiny negative eigenvalues
/// appear from floating-point roundoff.
fn psd_symmetrize(m: &DMatrix<f64>) -> DMatrix<f64> {
    let k = m.nrows();
    if k == 0 {
        return DMatrix::zeros(0, 0);
    }
    let sym = (m + m.transpose()) * 0.5;
    let eig = sym.clone().symmetric_eigen();
    let min_ev = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    if min_ev >= 0.0 {
        return sym;
    }
    let mut out = DMatrix::zeros(k, k);
    for j in 0..k {
        let ev = eig.eigenvalues[j].max(0.0);
        if ev > 0.0 {
            let v = eig.eigenvectors.column(j);
            out += (v * v.transpose()) * ev;
        }
    }
    (&out + out.transpose()) * 0.5
}

/// Exact Schur-complement conditional covariance given frozen index set `frozen`:
///
/// $$\Sigma_{A \mid B} = \Sigma_{AA} - \Sigma_{AB} \Sigma_{BB}^{+} \Sigma_{BA}$$
///
/// Frozen rows and columns (`B`) are zeroed in the returned `n x n` matrix, and the remaining
/// block (`A`) holds the exact conditional covariance (with symmetrized Moore-Penrose pseudoinverse
/// on $\Sigma_{BB}$ so singular or zero-variance frozen blocks stay stable).
pub fn schur_complement(cov: &DMatrix<f64>, frozen: &[usize]) -> Result<DMatrix<f64>, String> {
    let n = cov.nrows();
    if n != cov.ncols() {
        return Err(format!(
            "schur_complement: covariance must be square, got {}x{}",
            cov.nrows(),
            cov.ncols()
        ));
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(
            "schur_complement: covariance contains non-finite entries (Hessian not positive definite)"
                .into(),
        );
    }
    let mut b_idx: Vec<usize> = frozen.to_vec();
    b_idx.sort_unstable();
    b_idx.dedup();
    if let Some(&bad) = b_idx.iter().find(|&&i| i >= n) {
        return Err(format!(
            "schur_complement: frozen index {bad} out of bounds for {n}x{n} covariance"
        ));
    }
    if b_idx.is_empty() {
        return Ok(cov.clone());
    }
    let a_idx: Vec<usize> = (0..n).filter(|i| b_idx.binary_search(i).is_err()).collect();
    if a_idx.is_empty() {
        return Ok(DMatrix::zeros(n, n));
    }
    let sym = (cov + cov.transpose()) * 0.5;
    let s_aa = DMatrix::from_fn(a_idx.len(), a_idx.len(), |r, c| sym[(a_idx[r], a_idx[c])]);
    let s_ab = DMatrix::from_fn(a_idx.len(), b_idx.len(), |r, c| sym[(a_idx[r], b_idx[c])]);
    let s_bb = DMatrix::from_fn(b_idx.len(), b_idx.len(), |r, c| sym[(b_idx[r], b_idx[c])]);
    let s_bb_pinv = symmetric_pinv(&s_bb);
    let cond_aa = psd_symmetrize(&(&s_aa - &s_ab * &s_bb_pinv * s_ab.transpose()));
    let mut out = DMatrix::zeros(n, n);
    for (r, &i) in a_idx.iter().enumerate() {
        for (c, &j) in a_idx.iter().enumerate() {
            out[(i, j)] = cond_aa[(r, c)];
        }
    }
    Ok(out)
}

/// Condition a full-model parameter covariance matrix on `frozen_params` (`"name"`, `"name=val"`,
/// `rgx{...}`, `var{...}`, `all`, `allConstrainedNuisances`, `prop_bin*`, or comma-separated lists)
/// via exact Schur-complement conditioning ([`schur_complement`]).
pub fn condition_covariance(
    model: &Model,
    cov: &DMatrix<f64>,
    frozen_params: &[String],
) -> Result<DMatrix<f64>, String> {
    if cov.nrows() != model.names.len() || cov.ncols() != model.names.len() {
        return Err(format!(
            "condition_covariance: expected {}x{} matrix for model, got {}x{}",
            model.names.len(),
            model.names.len(),
            cov.nrows(),
            cov.ncols()
        ));
    }
    let resolved = resolve_frozen_specs(model, frozen_params)?;
    let indices: Vec<usize> = resolved.params.keys().copied().collect();
    schur_complement(cov, &indices)
}

/// Condition both the parameter vector `point` and covariance `cov` on `frozen_params`:
///
/// - `"name"` (or a selector such as `rgx{...}`, `var{...}`, `allConstrainedNuisances`, comma-separated
///   lists) freezes matched parameters at their current `point` value and conditions `cov` via
///   [`schur_complement`].
/// - `"name=value"` freezes matched parameters at `value` (clamped to `model.bounds`), shifts the
///   remaining free parameters to the exact Gaussian conditional mean
///   $\mu_{A \mid B} = \hat\theta_A + \Sigma_{AB} \Sigma_{BB}^{+} (v_B - \hat\theta_B)$
///   (clamped to `model.bounds`), and conditions `cov` via [`schur_complement`].
pub fn condition_covariance_and_point(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    frozen_params: &[String],
) -> Result<(Vec<f64>, DMatrix<f64>), String> {
    let n = model.names.len();
    if point.len() != n {
        return Err(format!(
            "condition_covariance_and_point: expected {n} parameter values, got {}",
            point.len()
        ));
    }
    if cov.nrows() != n || cov.ncols() != n {
        return Err(format!(
            "condition_covariance_and_point: expected {n}x{n} covariance, got {}x{}",
            cov.nrows(),
            cov.ncols()
        ));
    }
    if frozen_params.is_empty() {
        return Ok((point.to_vec(), cov.clone()));
    }
    let resolved = resolve_frozen_specs(model, frozen_params)?;
    condition_point_and_cov_map(model, point, cov, &resolved.params)
}

fn condition_point_and_cov_map(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    frozen_map: &HashMap<usize, Option<f64>>,
) -> Result<(Vec<f64>, DMatrix<f64>), String> {
    let n = model.names.len();
    if point.iter().any(|v| !v.is_finite()) {
        return Err(
            "condition_covariance_and_point: parameter point contains non-finite entries".into(),
        );
    }
    if cov.iter().any(|v| !v.is_finite()) {
        return Err(
            "condition_covariance_and_point: covariance contains non-finite entries (Hessian not positive definite)"
                .into(),
        );
    }
    if frozen_map.is_empty() {
        return Ok((point.to_vec(), cov.clone()));
    }
    let mut b_idx: Vec<usize> = frozen_map.keys().copied().collect();
    b_idx.sort_unstable();
    let a_idx: Vec<usize> = (0..n).filter(|i| b_idx.binary_search(i).is_err()).collect();

    let mut new_point = point.to_vec();
    let mut delta_b = DVector::zeros(b_idx.len());
    let mut has_shift = false;
    for (r, &idx) in b_idx.iter().enumerate() {
        if let Some(target) = frozen_map[&idx] {
            let (lo, hi) = model.bounds[idx];
            let clamped = target.clamp(lo, hi);
            delta_b[r] = clamped - point[idx];
            if delta_b[r] != 0.0 {
                has_shift = true;
            }
            new_point[idx] = clamped;
        }
    }

    if a_idx.is_empty() {
        return Ok((new_point, DMatrix::zeros(n, n)));
    }
    let sym = (cov + cov.transpose()) * 0.5;
    let s_aa = DMatrix::from_fn(a_idx.len(), a_idx.len(), |r, c| sym[(a_idx[r], a_idx[c])]);
    let s_ab = DMatrix::from_fn(a_idx.len(), b_idx.len(), |r, c| sym[(a_idx[r], b_idx[c])]);
    let s_bb = DMatrix::from_fn(b_idx.len(), b_idx.len(), |r, c| sym[(b_idx[r], b_idx[c])]);
    let s_bb_pinv = symmetric_pinv(&s_bb);

    if has_shift {
        let shift_a = &s_ab * &s_bb_pinv * delta_b;
        for (r, &idx) in a_idx.iter().enumerate() {
            let (lo, hi) = model.bounds[idx];
            new_point[idx] = (point[idx] + shift_a[r]).clamp(lo, hi);
        }
    }

    let cond_aa = psd_symmetrize(&(&s_aa - &s_ab * &s_bb_pinv * s_ab.transpose()));
    let mut cond_cov = DMatrix::zeros(n, n);
    for (r, &i) in a_idx.iter().enumerate() {
        for (c, &j) in a_idx.iter().enumerate() {
            cond_cov[(i, j)] = cond_aa[(r, c)];
        }
    }
    Ok((new_point, cond_cov))
}

/// Result of Schur-conditioning a stage's model, parameter point, and covariance.
struct ConditionedStage {
    model: Option<Model>,
    point: Vec<f64>,
    cov: DMatrix<f64>,
}

/// Condition `model`, `point`, and `cov` on both regular parameters and merged Barlow–Beeston-lite
/// bin parameters (`prop_bin*`). Post-fit, builds the exact joint `(theta, x_bb)` Schur covariance
/// before conditioning so freezing a BB-lite bin narrows correlated nuisances identically to a refit.
fn condition_model_point_and_cov(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    prefit: bool,
    frozen_params: &[String],
) -> Result<ConditionedStage, String> {
    validate_covariance(cov, 1.0)?;
    if point.iter().any(|v| !v.is_finite()) {
        return Err("postfit_shapes: parameter vector contains non-finite entries".into());
    }
    if frozen_params.is_empty() {
        return Ok(ConditionedStage {
            model: None,
            point: point.to_vec(),
            cov: cov.clone(),
        });
    }
    let resolved = resolve_frozen_specs(model, frozen_params)?;
    if resolved.bb_bins.is_empty() {
        let (pt, c) = condition_point_and_cov_map(model, point, cov, &resolved.params)?;
        return Ok(ConditionedStage {
            model: None,
            point: pt,
            cov: c,
        });
    }

    let n = model.names.len();
    let mut work_model = model.clone();
    let mut bb_list: Vec<(usize, Option<f64>)> =
        resolved.bb_bins.iter().map(|(&b, &v)| (b, v)).collect();
    bb_list.sort_by_key(|&(b, _)| b);

    if prefit {
        let (pt, c) = condition_point_and_cov_map(model, point, cov, &resolved.params)?;
        for &(b, val_opt) in &bb_list {
            let (lo, hi) = work_model.bb_effective_bounds(b);
            work_model.bb_frozen[b] = Some(val_opt.unwrap_or(work_model.bb_gobs[b]).clamp(lo, hi));
        }
        return Ok(ConditionedStage {
            model: Some(work_model),
            point: pt,
            cov: c,
        });
    }

    // Post-fit: compute profiled x_hat, conditional variances s_x^2, and exact dx_b/dtheta
    // sensitivities for active unfrozen unmasked BB-lite bins being frozen.
    let nu_c = model.cell_coeffs(point);
    let nu_b = model.bin_yields(point, true);
    let (x_hat, t_hat) = model.bb_profile(&nu_c, &nu_b);

    let active_bb: Vec<(usize, Option<f64>)> = bb_list
        .iter()
        .copied()
        .filter(|&(b, _)| model.bb[b] && model.bb_frozen[b].is_none() && !model.channel_mask[b])
        .collect();

    let (cond_point, cond_cov) = if active_bb.is_empty() {
        condition_point_and_cov_map(model, point, cov, &resolved.params)?
    } else {
        let k_bb = active_bb.len();
        let sym = (cov + cov.transpose()) * 0.5;
        let j_x = exact_bb_pull_jacobian(model, point, &sym, &active_bb);

        let s_x_sq: Vec<f64> = active_bb
            .iter()
            .map(|&(b, _)| {
                bb_conditional_variance(model, b, nu_b[b], x_hat[b], t_hat[b], false, 1.0)
            })
            .collect();

        let dim = n + k_bb;
        let mut joint_cov = DMatrix::zeros(dim, dim);
        for i in 0..n {
            for j in 0..n {
                joint_cov[(i, j)] = sym[(i, j)];
            }
        }
        let cov_jx_t = &sym * j_x.transpose();
        let jx_cov_jx_t = &j_x * &cov_jx_t;
        for i in 0..n {
            for r in 0..k_bb {
                let v = cov_jx_t[(i, r)];
                joint_cov[(i, n + r)] = v;
                joint_cov[(n + r, i)] = v;
            }
        }
        for r in 0..k_bb {
            for c in 0..k_bb {
                joint_cov[(n + r, n + c)] =
                    jx_cov_jx_t[(r, c)] + if r == c { s_x_sq[r] } else { 0.0 };
            }
        }

        let mut b_idx: Vec<usize> = resolved.params.keys().copied().collect();
        b_idx.sort_unstable();
        for r in 0..k_bb {
            b_idx.push(n + r);
        }
        let a_idx: Vec<usize> = (0..n)
            .filter(|i| !resolved.params.contains_key(i))
            .collect();

        let mut new_point = point.to_vec();
        let mut delta_b = DVector::zeros(b_idx.len());
        let mut has_shift = false;
        for (pos, &idx) in b_idx.iter().enumerate() {
            if idx < n {
                if let Some(target) = resolved.params[&idx] {
                    let (lo, hi) = model.bounds[idx];
                    let clamped = target.clamp(lo, hi);
                    delta_b[pos] = clamped - point[idx];
                    if delta_b[pos] != 0.0 {
                        has_shift = true;
                    }
                    new_point[idx] = clamped;
                }
            } else {
                let (b, val_opt) = active_bb[idx - n];
                if let Some(target) = val_opt {
                    let (lo, hi) = model.bb_effective_bounds(b);
                    let clamped = target.clamp(lo, hi);
                    delta_b[pos] = clamped - x_hat[b];
                    if delta_b[pos] != 0.0 {
                        has_shift = true;
                    }
                }
            }
        }

        if a_idx.is_empty() {
            (new_point, DMatrix::zeros(n, n))
        } else {
            let s_aa = DMatrix::from_fn(a_idx.len(), a_idx.len(), |r, c| {
                joint_cov[(a_idx[r], a_idx[c])]
            });
            let s_ab = DMatrix::from_fn(a_idx.len(), b_idx.len(), |r, c| {
                joint_cov[(a_idx[r], b_idx[c])]
            });
            let s_bb = DMatrix::from_fn(b_idx.len(), b_idx.len(), |r, c| {
                joint_cov[(b_idx[r], b_idx[c])]
            });
            let s_bb_pinv = symmetric_pinv(&s_bb);
            if has_shift {
                let shift_a = &s_ab * &s_bb_pinv * delta_b;
                for (r, &idx) in a_idx.iter().enumerate() {
                    let (lo, hi) = model.bounds[idx];
                    new_point[idx] = (point[idx] + shift_a[r]).clamp(lo, hi);
                }
            }
            let cond_aa = psd_symmetrize(&(&s_aa - &s_ab * &s_bb_pinv * s_ab.transpose()));
            let mut out_cov = DMatrix::zeros(n, n);
            for (r, &i) in a_idx.iter().enumerate() {
                for (c, &j) in a_idx.iter().enumerate() {
                    out_cov[(i, j)] = cond_aa[(r, c)];
                }
            }
            (new_point, out_cov)
        }
    };

    for &(b, val_opt) in &bb_list {
        let (lo, hi) = work_model.bb_effective_bounds(b);
        let default_x = if model.channel_mask[b] {
            model.bb_gobs[b]
        } else {
            x_hat[b]
        };
        work_model.bb_frozen[b] = Some(val_opt.unwrap_or(default_x).clamp(lo, hi));
    }

    Ok(ConditionedStage {
        model: Some(work_model),
        point: cond_point,
        cov: cond_cov,
    })
}

/// Loaded datacard, built [`Model`], and per-channel physical [`BinEdges`].
pub type LoadedWithBinEdges = (Datacard, Model, Vec<(String, BinEdges)>);

/// Load a datacard, build its [`Model`], and collect exact physical [`BinEdges`] for every channel
/// (from 1D/2D template histograms when present, falling back to `[0..=n]` for counting channels).
pub fn load_with_bin_edges(
    path: &str,
    mass: &str,
    log: &dyn Fn(&str),
) -> Result<LoadedWithBinEdges, String> {
    let card = crate::read(path).map_err(|e| e.to_string())?;
    if let Some((expanded, mc, extra)) = shapes::expand(&card, mass, log)? {
        let bin_edges = extra.bin_edges.clone();
        let model = Model::build(&expanded, Some(&mc), Some(extra))?;
        return Ok((expanded, model, bin_edges));
    }
    let bin_edges = shapes::read_bin_edges(&card, mass)?;
    let model = Model::new(&card, None)?;
    Ok((card, model, bin_edges))
}

/// Resolve physical bin edges for every original channel in `model`.
fn resolve_channel_edges(
    model: &Model,
    bin_edges: Option<&[(String, BinEdges)]>,
) -> Result<Vec<(String, Vec<usize>, BinEdges)>, String> {
    let mut order: Vec<String> = Vec::new();
    let mut by_ch: HashMap<&str, Vec<usize>> = HashMap::new();
    for (b, ch) in model.channel_of.iter().enumerate() {
        let entry = by_ch.entry(ch.as_str()).or_insert_with(|| {
            order.push(ch.clone());
            Vec::new()
        });
        entry.push(b);
    }
    let provided: HashMap<&str, &BinEdges> = bin_edges
        .unwrap_or(&[])
        .iter()
        .map(|(ch, e)| (ch.as_str(), e))
        .collect();
    let mut out = Vec::with_capacity(order.len());
    for ch in order {
        let bins = by_ch.remove(ch.as_str()).unwrap_or_default();
        let edges = match provided.get(ch.as_str()) {
            Some(&e) => {
                if e.nbins() != bins.len() {
                    return Err(format!(
                        "channel '{ch}': physical BinEdges has {} bins, but model has {} bins",
                        e.nbins(),
                        bins.len()
                    ));
                }
                e.clone()
            }
            None => BinEdges::counting(bins.len()),
        };
        out.push((ch, bins, edges));
    }
    Ok(out)
}

/// Build one [`StageShapes`] from a parameter point and covariance matrix.
fn build_stage_shapes(
    model: &Model,
    channels: &[(String, Vec<usize>, BinEdges)],
    stage: &str,
    params: &[f64],
    cov: &DMatrix<f64>,
    prefit: bool,
    options: &PostFitShapesOptions,
) -> Result<StageShapes, String> {
    validate_covariance(cov, 1.0).map_err(|e| format!("postfit_shapes ({stage}): {e}"))?;
    if params.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "postfit_shapes ({stage}): parameter vector contains non-finite entries"
        ));
    }
    let cond = condition_model_point_and_cov(model, params, cov, prefit, &options.frozen_params)
        .map_err(|e| format!("postfit_shapes ({stage}): {e}"))?;
    let eff_model = cond.model.as_ref().unwrap_or(model);
    let extras = YieldExtras {
        norms: false,
        process_covariances: options.covariance,
        toy_predictions: false,
        allow_nan_covariance: false,
        bin_totals_only: false,
    };
    let detail = yields_detailed(
        eff_model,
        &cond.point,
        &cond.cov,
        options.toys,
        options.seed,
        prefit,
        1.0,
        extras,
    )?;
    let y = &detail.yields;
    let proc_cov_map: HashMap<&str, &ChannelProcessCovariance> = detail
        .process_covariances
        .iter()
        .map(|pc| (pc.channel.as_str(), pc))
        .collect();

    let mut ch_shapes = Vec::with_capacity(channels.len());
    for (ch, bins, edges) in channels {
        // Processes appearing in this channel, in first-seen datacard order
        let mut proc_names: Vec<String> = Vec::new();
        for &b in bins {
            for (p, _) in &y.bins[b].processes {
                if !proc_names.contains(p) {
                    proc_names.push(p.clone());
                }
            }
        }
        let data_obs: Vec<f64> = bins.iter().map(|&b| model.n_obs[b]).collect();
        let processes: Vec<HistogramData> = proc_names
            .iter()
            .map(|p| {
                let mut values = Vec::with_capacity(bins.len());
                let mut errors = Vec::with_capacity(bins.len());
                for &b in bins {
                    let [v, e] = y.bins[b]
                        .processes
                        .iter()
                        .find(|(name, _)| name == p)
                        .map_or([0.0, 0.0], |(_, pair)| *pair);
                    values.push(v);
                    errors.push(e);
                }
                HistogramData {
                    name: p.clone(),
                    values,
                    errors,
                }
            })
            .collect();
        let total_bkg = HistogramData {
            name: "TotalBkg".into(),
            values: bins
                .iter()
                .map(|&b| y.bins[b].total_background[0])
                .collect(),
            errors: bins
                .iter()
                .map(|&b| y.bins[b].total_background[1])
                .collect(),
        };
        let total_sig = HistogramData {
            name: "TotalSig".into(),
            values: bins.iter().map(|&b| y.bins[b].total_signal[0]).collect(),
            errors: bins.iter().map(|&b| y.bins[b].total_signal[1]).collect(),
        };
        let total_procs = HistogramData {
            name: "TotalProcs".into(),
            values: bins.iter().map(|&b| y.bins[b].total[0]).collect(),
            errors: bins.iter().map(|&b| y.bins[b].total[1]).collect(),
        };
        let total_covar = if options.covariance {
            Some(
                bins.iter()
                    .map(|&b| y.total_covariance[b].clone())
                    .collect(),
            )
        } else {
            None
        };
        let process_covariance = if options.covariance {
            proc_cov_map.get(ch.as_str()).map(|&pc| pc.clone())
        } else {
            None
        };
        ch_shapes.push(ChannelShapes {
            channel: ch.clone(),
            directory: format!("{ch}_{stage}"),
            bin_edges: edges.clone(),
            data_obs,
            processes,
            total_bkg,
            total_sig,
            total_procs,
            total_covar,
            process_covariance,
        });
    }
    Ok(StageShapes {
        stage: stage.to_string(),
        channels: ch_shapes,
    })
}

/// Clone an existing [`StageShapes`] under a new stage label (e.g. `"postfit"` aliasing `"fit_s"`).
fn alias_stage(stage: &StageShapes, new_stage: &str) -> StageShapes {
    let channels = stage
        .channels
        .iter()
        .map(|c| {
            let mut cloned = c.clone();
            cloned.directory = format!("{}_{new_stage}", c.channel);
            cloned
        })
        .collect();
    StageShapes {
        stage: new_stage.to_string(),
        channels,
    }
}

/// Compute physical-binning pre/post-fit shapes from pre-computed `FitResult`s (avoiding redundant
/// minimization when fits have already been run).
pub fn compute_postfit_shapes_from_fits(
    model: &Model,
    bin_edges: Option<&[(String, BinEdges)]>,
    fit_b: Option<&FitResult>,
    fit_s: Option<&FitResult>,
    options: &PostFitShapesOptions,
) -> Result<PostFitShapesSummary, String> {
    if !options.include_prefit && !options.include_fit_b && !options.include_fit_s {
        return Err(
            "postfit_shapes: at least one of include_prefit, include_fit_b, include_fit_s must be true"
                .into(),
        );
    }
    if options.include_fit_b && fit_b.is_none() {
        return Err(
            "postfit_shapes: include_fit_b is true, but no B-only FitResult was provided".into(),
        );
    }
    if options.include_fit_s && fit_s.is_none() {
        return Err(
            "postfit_shapes: include_fit_s is true, but no S+B FitResult was provided".into(),
        );
    }
    let channels = resolve_channel_edges(model, bin_edges)?;
    let mut stages = Vec::new();
    if options.include_prefit {
        let prefit_point = model.initial.clone();
        let prior = prior_covariance(model);
        stages.push(build_stage_shapes(
            model,
            &channels,
            "prefit",
            &prefit_point,
            &prior,
            true,
            options,
        )?);
    }
    let stage_fit_b = if options.include_fit_b {
        let fb = fit_b.ok_or_else(|| {
            "postfit_shapes: include_fit_b is true, but no B-only FitResult was provided"
                .to_string()
        })?;
        let cov_b = full_covariance(model, fb);
        Some(
            build_stage_shapes(model, &channels, "fit_b", &fb.point, &cov_b, false, options)
                .map_err(|e| {
                    if !fb.converged {
                        format!("{e} (fit_b status: {})", fb.message)
                    } else {
                        e
                    }
                })?,
        )
    } else {
        None
    };
    let stage_fit_s = if options.include_fit_s {
        let fs = fit_s.ok_or_else(|| {
            "postfit_shapes: include_fit_s is true, but no S+B FitResult was provided".to_string()
        })?;
        let cov_s = full_covariance(model, fs);
        Some(
            build_stage_shapes(model, &channels, "fit_s", &fs.point, &cov_s, false, options)
                .map_err(|e| {
                    if !fs.converged {
                        format!("{e} (fit_s status: {})", fs.message)
                    } else {
                        e
                    }
                })?,
        )
    } else {
        None
    };

    // Canonical `<ch>_postfit` alias: S+B when included, else B-only.
    let postfit_source = if let Some(ref fs) = stage_fit_s {
        stages.push(alias_stage(fs, "postfit"));
        Some("fit_s".to_string())
    } else if let Some(ref fb) = stage_fit_b {
        stages.push(alias_stage(fb, "postfit"));
        Some("fit_b".to_string())
    } else {
        None
    };
    if let Some(fb) = stage_fit_b {
        stages.push(fb);
    }
    if let Some(fs) = stage_fit_s {
        stages.push(fs);
    }

    Ok(PostFitShapesSummary {
        output_path: None,
        stages,
        postfit_source,
        frozen_params: options.frozen_params.clone(),
        toys: options.toys,
        seed: options.seed,
        covariance: options.covariance,
    })
}

/// Run the requested fits (B-only and/or S+B) and compute physical-binning pre/post-fit shapes
/// with exact Schur-complement freeze conditioning.
pub fn compute_postfit_shapes(
    model: &Model,
    bin_edges: Option<&[(String, BinEdges)]>,
    options: &PostFitShapesOptions,
    log: &dyn Fn(&str),
) -> Result<PostFitShapesSummary, String> {
    if !options.include_prefit && !options.include_fit_b && !options.include_fit_s {
        return Err(
            "postfit_shapes: at least one of include_prefit, include_fit_b, include_fit_s must be true"
                .into(),
        );
    }
    let b_only_fixed = background_only_fixed(model);
    let fit_b = if options.include_fit_b || options.include_fit_s {
        if b_only_fixed.len() > 1 {
            let names: Vec<&str> = b_only_fixed.iter().map(|(n, _)| n.as_str()).collect();
            log(&format!(
                "note: postfit_shapes background-only fit fixes all POIs [{}] = 0 (note: CMS Combine FitDiagnostics fixes only primary POI '{}')",
                names.join(", "),
                model.poi
            ));
            log(&format!(
                "postfit_shapes: background-only fit (all POIs [{}] = 0):",
                names.join(", ")
            ));
        } else {
            log(&format!(
                "postfit_shapes: background-only fit ({} = 0):",
                model.poi
            ));
        }
        // Also run B-only when fit_s is requested so we can warm-start S+B from B-only (matching FitDiagnostics)
        Some(fit(model, &b_only_fixed, None, log)?)
    } else {
        None
    };
    let fit_s = if options.include_fit_s {
        log("postfit_shapes: signal-plus-background fit (r free):");
        let first = fit(model, &[], None, log)?;
        let fs = if let Some(ref fb) = fit_b {
            let alt = fit(model, &[], Some(&fb.point), &crate::quiet)?;
            if alt.nll < first.nll {
                alt
            } else {
                first
            }
        } else {
            first
        };
        Some(fs)
    } else {
        None
    };
    compute_postfit_shapes_from_fits(
        model,
        bin_edges,
        if options.include_fit_b {
            fit_b.as_ref()
        } else {
            None
        },
        fit_s.as_ref(),
        options,
    )
}

/// Run the requested fits, compute physical-binning pre/post-fit shapes with exact Schur-complement
/// freeze conditioning, and write an uncompressed ROOT file to `output`.
pub fn write_postfit_shapes(
    model: &Model,
    bin_edges: Option<&[(String, BinEdges)]>,
    output: &Path,
    options: &PostFitShapesOptions,
    log: &dyn Fn(&str),
) -> Result<PostFitShapesSummary, String> {
    let mut summary = compute_postfit_shapes(model, bin_edges, options, log)?;
    summary.write_root(output)?;
    summary.output_path = Some(output.to_path_buf());
    Ok(summary)
}

/// Write physical-binning pre/post-fit shapes from pre-computed `FitResult`s to an uncompressed
/// ROOT file at `output`.
pub fn write_postfit_shapes_from_fits(
    model: &Model,
    bin_edges: Option<&[(String, BinEdges)]>,
    fit_b: Option<&FitResult>,
    fit_s: Option<&FitResult>,
    output: &Path,
    options: &PostFitShapesOptions,
) -> Result<PostFitShapesSummary, String> {
    let mut summary = compute_postfit_shapes_from_fits(model, bin_edges, fit_b, fit_s, options)?;
    summary.write_root(output)?;
    summary.output_path = Some(output.to_path_buf());
    Ok(summary)
}

/// Transpose values from Combine's `FastHisto2D` flattening (`ix * ny + iy`, x-outer) into
/// `hep_root::write::Histogram::new_2d`'s x-fastest layout (`iy * nx + ix`, y-outer).
fn transpose_fast2d_to_root(flat: &[f64], nx: usize, ny: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(nx * ny);
    for iy in 0..ny {
        for ix in 0..nx {
            out.push(flat[ix * ny + iy]);
        }
    }
    out
}

/// Build `data_obs` (`TH1D` or `TH2D`) with physical bin edges and `BinErrorOption::Poisson`.
fn make_data_hist(edges: &BinEdges, counts: &[f64]) -> Histogram {
    let mut h = match edges {
        BinEdges::OneD(x) => Histogram::new(
            HistogramClass::TH1D,
            "data_obs",
            "Observed data",
            BinEdges::to_hep_axis(x),
        )
        .with_values(counts),
        BinEdges::TwoD { x, y } => {
            let nx = x.len() - 1;
            let ny = y.len() - 1;
            let vals_2d = transpose_fast2d_to_root(counts, nx, ny);
            Histogram::new_2d(
                HistogramClass::TH2D,
                "data_obs",
                "Observed data",
                BinEdges::to_hep_axis(x),
                BinEdges::to_hep_axis(y),
            )
            .with_values(&vals_2d)
        }
    };
    h.bin_error_option = BinErrorOption::Poisson;
    h
}

/// Build a 1D (`TH1D`) or 2D (`TH2D`) predicted shape histogram with physical bin edges and
/// stored bin variances (`errors^2`).
fn make_shape_hist(
    name: &str,
    title: &str,
    edges: &BinEdges,
    values: &[f64],
    errors: &[f64],
) -> Histogram {
    let vars: Vec<f64> = errors.iter().map(|e| e * e).collect();
    match edges {
        BinEdges::OneD(x) => {
            Histogram::new(HistogramClass::TH1D, name, title, BinEdges::to_hep_axis(x))
                .with_values(values)
                .with_variances(&vars)
        }
        BinEdges::TwoD { x, y } => {
            let nx = x.len() - 1;
            let ny = y.len() - 1;
            let vals_2d = transpose_fast2d_to_root(values, nx, ny);
            let vars_2d = transpose_fast2d_to_root(&vars, nx, ny);
            Histogram::new_2d(
                HistogramClass::TH2D,
                name,
                title,
                BinEdges::to_hep_axis(x),
                BinEdges::to_hep_axis(y),
            )
            .with_values(&vals_2d)
            .with_variances(&vars_2d)
        }
    }
}

/// Build a bin-by-bin `TH2D` covariance matrix (`total_covar`) on `[0, n] x [0, n]`.
fn make_bin_covar_hist(name: &str, title: &str, matrix: &[Vec<f64>]) -> Histogram {
    let n = matrix.len().max(1);
    let mut vals = vec![0.0; n * n];
    for (a, row) in matrix.iter().enumerate() {
        for (b, &v) in row.iter().enumerate() {
            // x-fastest: cell (a, b) is index b * n + a
            vals[b * n + a] = v;
        }
    }
    let axis = Axis::Fixed {
        bins: n,
        min: 0.0,
        max: n as f64,
    };
    let mut h =
        Histogram::new_2d(HistogramClass::TH2D, name, title, axis.clone(), axis).with_values(&vals);
    h.x_title = "Bin number".into();
    h.y_title = "Bin number".into();
    h
}

/// Build a labeled process-by-process `TH2D` covariance or correlation matrix (`covar`/`correl`).
fn make_process_matrix_hist(
    name: &str,
    title: &str,
    processes: &[String],
    matrix: &[Vec<f64>],
) -> Histogram {
    let n = processes.len();
    let mut vals = vec![0.0; n * n];
    for (a, row) in matrix.iter().enumerate() {
        for (b, &v) in row.iter().enumerate() {
            // x-fastest: bin (x = a+1, y = b+1) is index b * n + a
            vals[b * n + a] = v;
        }
    }
    let axis = Axis::Fixed {
        bins: n,
        min: 0.0,
        max: n as f64,
    };
    let labels: Vec<(usize, String)> = processes
        .iter()
        .enumerate()
        .map(|(i, p)| (i + 1, p.clone()))
        .collect();
    let mut h =
        Histogram::new_2d(HistogramClass::TH2D, name, title, axis.clone(), axis).with_values(&vals);
    h.labels = [labels.clone(), labels, Vec::new()];
    h
}

/// Exact analytic Jacobian `d x_hat_b / d theta_k` for active unfrozen unmasked BB-lite bins via
/// the chain rule `dx_b/dV_b * dV_b/dtheta_k + dx_b/dT_b * dT_b/dtheta_k`, using
/// `Model::bb_bin_sensitivity` and `Model::sparse_yield_jacobian` (`PROP-03`).
fn exact_bb_pull_jacobian(
    model: &Model,
    point: &[f64],
    sym_cov: &DMatrix<f64>,
    active_bb: &[(usize, Option<f64>)],
) -> DMatrix<f64> {
    let n = model.names.len();
    let k_bb = active_bb.len();
    let jac = model.sparse_yield_jacobian(point);
    let active_col: Vec<bool> = (0..n)
        .map(|k| {
            let (lo, hi) = model.bounds[k];
            sym_cov[(k, k)].is_finite() && sym_cov[(k, k)] > 0.0 && lo < hi
        })
        .collect();
    let mut j_x = DMatrix::zeros(k_bb, n);
    for (r, &(b, _)) in active_bb.iter().enumerate() {
        let bs = model.bb_bin_sensitivity(b, jac.nu_b[b], jac.t_b[b], false);
        if bs.dx_dv != 0.0 {
            for &(k, dv) in &jac.bin_dv[b] {
                if active_col[k] {
                    j_x[(r, k)] += bs.dx_dv * dv;
                }
            }
        }
        if bs.dx_dt != 0.0 {
            for &(k, dt) in &jac.bin_dt[b] {
                if active_col[k] {
                    j_x[(r, k)] += bs.dx_dt * dt;
                }
            }
        }
    }
    j_x
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::McStatModel;

    #[test]
    fn exact_bb_pull_jacobian_matches_central_fd_gaussian_and_gamma() {
        let (_card, base_model) = crate::load("examples/quick_demo/card.txt", "125", &crate::quiet)
            .expect("load quick_demo");
        for mc_mode in [McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
            let mut model = base_model.clone();
            model.mc_stat_model = mc_mode;
            let res = fit(&model, &[], None, &crate::quiet).expect("fit quick_demo");
            assert!(res.converged);
            let cov = full_covariance(&model, &res);
            let sym = (&cov + cov.transpose()) * 0.5;
            let active_bb: Vec<(usize, Option<f64>)> = (0..model.bins.len())
                .filter(|&b| model.bb[b] && model.bb_frozen[b].is_none() && !model.channel_mask[b])
                .map(|b| (b, None))
                .collect();
            assert!(!active_bb.is_empty(), "quick_demo must have active BB bins");

            let exact = exact_bb_pull_jacobian(&model, &res.point, &sym, &active_bb);

            let n = model.names.len();
            let mut p_work = res.point.clone();
            let mut max_err = 0.0_f64;
            let mut worst_info = String::new();
            let mut max_nonzero = 0.0_f64;
            for k in 0..n {
                if sym[(k, k)] <= 0.0 || !sym[(k, k)].is_finite() {
                    for r in 0..active_bb.len() {
                        assert_eq!(exact[(r, k)], 0.0);
                    }
                    continue;
                }
                let (lo, hi) = model.bounds[k];
                let step = 1e-4 * res.point[k].abs().max(1.0);
                let x_at = |val: f64, buf: &mut Vec<f64>| {
                    buf[k] = val;
                    let x = model
                        .bb_profile(&model.cell_coeffs(buf), &model.bin_yields(buf, true))
                        .0;
                    buf[k] = res.point[k];
                    x
                };
                // Use 4th-order central FD when `±2*step` lies inside bounds (eliminates both
                // O(h^2) truncation and O(eps/h) cancellation), falling back to 2-point central FD.
                let fd_col: Vec<f64> =
                    if res.point[k] + 2.0 * step <= hi && res.point[k] - 2.0 * step >= lo {
                        let xp1 = x_at(res.point[k] + step, &mut p_work);
                        let xm1 = x_at(res.point[k] - step, &mut p_work);
                        let xp2 = x_at(res.point[k] + 2.0 * step, &mut p_work);
                        let xm2 = x_at(res.point[k] - 2.0 * step, &mut p_work);
                        active_bb
                            .iter()
                            .map(|&(b, _)| {
                                (8.0 * (xp1[b] - xm1[b]) - (xp2[b] - xm2[b])) / (12.0 * step)
                            })
                            .collect()
                    } else {
                        let hi_pt = (res.point[k] + step).min(hi);
                        let lo_pt = (res.point[k] - step).max(lo);
                        let denom = hi_pt - lo_pt;
                        if denom <= 0.0 {
                            continue;
                        }
                        let x_hi = x_at(hi_pt, &mut p_work);
                        let x_lo = x_at(lo_pt, &mut p_work);
                        active_bb
                            .iter()
                            .map(|&(b, _)| (x_hi[b] - x_lo[b]) / denom)
                            .collect()
                    };
                for (r, &(b, _)) in active_bb.iter().enumerate() {
                    let fd = fd_col[r];
                    let diff = (exact[(r, k)] - fd).abs();
                    if diff > max_err {
                        max_err = diff;
                        worst_info = format!(
                            "bin={} param={} exact={:.12e} fd={:.12e} diff={:.3e}",
                            model.bins[b],
                            model.names[k],
                            exact[(r, k)],
                            fd,
                            diff
                        );
                    }
                    max_nonzero = max_nonzero.max(exact[(r, k)].abs());
                }
            }
            assert!(
                max_nonzero > 1e-3,
                "expected non-trivial BB pull Jacobian entries for {mc_mode:?}"
            );
            assert!(
                max_err < 1e-10,
                "exact BB pull Jacobian vs central FD max_err={max_err:.3e} >= 1e-10 for {mc_mode:?} ({worst_info})"
            );
        }
    }
}
