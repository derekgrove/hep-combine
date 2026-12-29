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

use nalgebra::DMatrix;
use serde_json::{json, Map, Value};

use crate::datacard::Datacard;
use crate::diagnostics::{
    background_only_fit, background_only_fixed, full_covariance, prior_covariance, signal_fit,
    validate_covariance, yields_detailed, BinYields, ChannelProcessCovariance, Yield, YieldExtras,
};
use crate::fit::FitResult;
use crate::model::Model;
use crate::shapes::{self, BinEdges};

mod conditioning;
mod root_file;

pub use conditioning::{condition_covariance, condition_covariance_and_point, schur_complement};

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
        let edges = match &self.bin_edges {
            BinEdges::OneD(x) => json!({ "dim": 1, "x": x }),
            BinEdges::TwoD { x, y } => json!({ "dim": 2, "x": x, "y": y }),
        };
        let processes = self.processes.iter();
        let processes: Map<String, Value> = processes
            .map(|process| (process.name.clone(), process.to_json()))
            .collect();
        let mut out = json!({
            "channel": self.channel,
            "directory": self.directory,
            "bin_edges": edges,
            "data_obs": self.data_obs,
            "processes": processes,
            "TotalBkg": self.total_bkg.to_json(),
            "TotalSig": self.total_sig.to_json(),
            "TotalProcs": self.total_procs.to_json(),
        });
        if let Some(covariance) = &self.total_covar {
            out["total_covar"] = json!(covariance);
        }
        if let Some(of_processes) = &self.process_covariance {
            out["process_covariance"] = json!({
                "processes": of_processes.processes,
                "covariance": of_processes.covariance,
                "correlation": of_processes.correlation,
            });
        }
        out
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
        let of_stage = |stage: &StageShapes| {
            let channels = stage.channels.iter();
            let channels: Map<String, Value> =
                channels.map(|c| (c.channel.clone(), c.to_json())).collect();
            (stage.stage.clone(), Value::Object(channels))
        };
        let mut out = Map::new();
        if let Some(path) = &self.output_path {
            out.insert("output_path".into(), json!(path.to_string_lossy()));
        }
        if let Some(source) = &self.postfit_source {
            out.insert("postfit_source".into(), json!(source));
        }
        out.insert("frozen_params".into(), json!(self.frozen_params));
        out.insert("toys".into(), json!(self.toys));
        out.insert("seed".into(), json!(self.seed));
        out.insert("covariance".into(), json!(self.covariance));
        let stages = self.stages.iter().map(of_stage).collect();
        out.insert("stages".into(), Value::Object(stages));
        Value::Object(out)
    }

    /// Write this summary to an uncompressed ROOT file at `path` using `hep-root`'s writer.
    pub fn write_root(&self, path: &Path) -> Result<(), String> {
        root_file::write(self, path)
    }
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

/// A channel of the model with its bins and their physical edges.
struct Channel {
    name: String,
    bins: Vec<usize>,
    edges: BinEdges,
}

/// Every channel of `model`, in the order of its bins, with the edges given for it.
fn channels_of(
    model: &Model,
    bin_edges: Option<&[(String, BinEdges)]>,
) -> Result<Vec<Channel>, String> {
    let mut channels: Vec<Channel> = Vec::new();
    let mut position: HashMap<&str, usize> = HashMap::new();
    for (b, name) in model.channel_of.iter().enumerate() {
        let at = *position.entry(name).or_insert(channels.len());
        if at == channels.len() {
            channels.push(Channel {
                name: name.clone(),
                bins: Vec::new(),
                edges: BinEdges::counting(0),
            });
        }
        channels[at].bins.push(b);
    }
    let given = bin_edges.unwrap_or_default().iter();
    let given: HashMap<&str, &BinEdges> = given.map(|(name, e)| (name.as_str(), e)).collect();
    for Channel { name, bins, edges } in &mut channels {
        *edges = match given.get(name.as_str()) {
            Some(edges) if edges.nbins() != bins.len() => {
                return Err(format!(
                    "channel '{name}': physical BinEdges has {} bins, but model has {} bins",
                    edges.nbins(),
                    bins.len()
                ));
            }
            Some(&edges) => edges.clone(),
            None => BinEdges::counting(bins.len()),
        };
    }
    Ok(channels)
}

/// Build one [`StageShapes`] from a parameter point and covariance matrix.
fn build_stage_shapes(
    model: &Model,
    channels: &[Channel],
    stage: &str,
    params: &[f64],
    cov: &DMatrix<f64>,
    options: &PostFitShapesOptions,
) -> Result<StageShapes, String> {
    let prefit = stage == "prefit";
    let in_stage = |e: String| format!("postfit_shapes ({stage}): {e}");
    validate_covariance(cov, 1.0).map_err(in_stage)?;
    if params.iter().any(|v| !v.is_finite()) {
        return Err(in_stage(
            "parameter vector contains non-finite entries".into(),
        ));
    }
    let given = conditioning::condition_stage(model, params, cov, prefit, &options.frozen_params)
        .map_err(in_stage)?;
    let detail = yields_detailed(
        given.model.as_ref().unwrap_or(model),
        &given.point,
        &given.cov,
        options.toys,
        options.seed,
        prefit,
        1.0,
        YieldExtras {
            process_covariances: options.covariance,
            ..YieldExtras::default()
        },
    )?;
    let of_channel = |channel: &Channel| {
        let Channel { name, bins, edges } = channel;
        let yields: Vec<&BinYields> = bins.iter().map(|&b| &detail.yields.bins[b]).collect();
        let histogram = |name: &str, of_bin: &dyn Fn(&BinYields) -> Yield| {
            let contents = yields.iter().map(|bin| of_bin(bin));
            let (values, errors) = contents.map(|[value, error]| (value, error)).unzip();
            HistogramData {
                name: name.to_string(),
                values,
                errors,
            }
        };
        // in the order in which they first appear
        let mut processes: Vec<&str> = Vec::new();
        for (process, _) in yields.iter().flat_map(|bin| &bin.processes) {
            if !processes.contains(&process.as_str()) {
                processes.push(process);
            }
        }
        let of_process = |process: &&str| {
            histogram(process, &|bin| {
                let mut cells = bin.processes.iter();
                let cell = cells.find(|(name, _)| name == process);
                cell.map_or([0.0, 0.0], |(_, contents)| *contents)
            })
        };
        let covariance = |&b: &usize| detail.yields.total_covariance[b].clone();
        let mut of_processes = detail.process_covariances.iter();
        ChannelShapes {
            channel: name.clone(),
            directory: format!("{name}_{stage}"),
            bin_edges: edges.clone(),
            data_obs: bins.iter().map(|&b| model.n_obs[b]).collect(),
            processes: processes.iter().map(of_process).collect(),
            total_bkg: histogram("TotalBkg", &|bin| bin.total_background),
            total_sig: histogram("TotalSig", &|bin| bin.total_signal),
            total_procs: histogram("TotalProcs", &|bin| bin.total),
            total_covar: options
                .covariance
                .then(|| bins.iter().map(covariance).collect()),
            process_covariance: of_processes.find(|c| &c.channel == name).cloned(),
        }
    };
    Ok(StageShapes {
        stage: stage.to_string(),
        channels: channels.iter().map(of_channel).collect(),
    })
}

/// Clone an existing [`StageShapes`] under a new stage label (e.g. `"postfit"` aliasing `"fit_s"`).
fn alias_stage(stage: &StageShapes, name: &str) -> StageShapes {
    let mut alias = stage.clone();
    alias.stage = name.to_string();
    for channel in &mut alias.channels {
        channel.directory = format!("{}_{name}", channel.channel);
    }
    alias
}

fn check_stages(options: &PostFitShapesOptions) -> Result<(), String> {
    if options.include_prefit || options.include_fit_b || options.include_fit_s {
        return Ok(());
    }
    Err(
        "postfit_shapes: at least one of include_prefit, include_fit_b, include_fit_s must be true"
            .into(),
    )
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
    check_stages(options)?;
    let mut fits = Vec::new();
    for (stage, is_included, fit, kind) in [
        ("fit_b", options.include_fit_b, fit_b, "B-only"),
        ("fit_s", options.include_fit_s, fit_s, "S+B"),
    ] {
        if is_included {
            let fit = fit.ok_or_else(|| {
                format!(
                    "postfit_shapes: include_{stage} is true, but no {kind} FitResult was provided"
                )
            })?;
            fits.push((stage, fit));
        }
    }
    let channels = channels_of(model, bin_edges)?;
    let mut stages = Vec::new();
    if options.include_prefit {
        let prior = prior_covariance(model);
        let point = &model.initial;
        stages.push(build_stage_shapes(
            model, &channels, "prefit", point, &prior, options,
        )?);
    }
    let mut fitted = Vec::new();
    for (stage, fit) in fits {
        let cov = full_covariance(model, fit);
        let shapes = build_stage_shapes(model, &channels, stage, &fit.point, &cov, options);
        fitted.push(shapes.map_err(|e| {
            if fit.converged {
                e
            } else {
                format!("{e} ({stage} status: {})", fit.message)
            }
        })?);
    }
    // Canonical `<ch>_postfit` alias: S+B when included, else B-only.
    let source = fitted.last().map(|shapes| shapes.stage.clone());
    stages.extend(fitted.last().map(|shapes| alias_stage(shapes, "postfit")));
    stages.extend(fitted);
    Ok(PostFitShapesSummary {
        output_path: None,
        stages,
        postfit_source: source,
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
    check_stages(options)?;
    let (mut fit_b, mut fit_s) = (None, None);
    if options.include_fit_b || options.include_fit_s {
        let title = "postfit_shapes: background-only fit";
        let background = background_only_fit(model, &background_only_fixed(model), title, log)?;
        if options.include_fit_s {
            log("postfit_shapes: signal-plus-background fit (r free):");
            fit_s = Some(signal_fit(model, &background.point, false, log)?);
        }
        fit_b = Some(background);
    }
    compute_postfit_shapes_from_fits(model, bin_edges, fit_b.as_ref(), fit_s.as_ref(), options)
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
    written(
        compute_postfit_shapes(model, bin_edges, options, log)?,
        output,
    )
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
    written(
        compute_postfit_shapes_from_fits(model, bin_edges, fit_b, fit_s, options)?,
        output,
    )
}

fn written(
    mut summary: PostFitShapesSummary,
    output: &Path,
) -> Result<PostFitShapesSummary, String> {
    summary.write_root(output)?;
    summary.output_path = Some(output.to_path_buf());
    Ok(summary)
}
