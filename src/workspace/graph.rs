//! Typed intermediate representation ([`RooWorkspaceGraph`]) and extractor for decoded
//! binary ROOT 6 / CMS Combine `RooWorkspace` object graphs.
//!
//! Translates the raw [`super::streamer::Object`] graph produced by [`super::streamer::Reader`] (plus any
//! companion out-of-line `TTree` keys for `RooTreeDataStore` datasets) into clean, self-contained,
//! strongly typed Rust structures ready for Stage 3B compilation into parametric likelihoods,
//! discrete-profiling `MultiPdf` envelopes, and binned models.

use std::collections::{BTreeMap, HashMap, HashSet};

use hep_root::bulk::Values;
use hep_root::columns::Kind;
use hep_root::file::RootFile;
use hep_root::source::ByteSource;

use crate::workspace::streamer::{DecodeResult, Object, Reader, Value};

/// Maximum allowed bin count for a single `RooBinning` axis (`EXT-06`).
pub const MAX_BINNING_BINS: usize = 1_000_000;

/// Maximum allowed entry count decoded for a single `RooDataSet` / inline `TTree` (`EXT-06`).
pub const MAX_DATASET_ENTRIES: usize = 50_000_000;

/// Maximum allowed knot count decoded for a single `RooSpline1D` (`EXT-06`).
pub const MAX_SPLINE_KNOTS: usize = 1_000_000;

/// Maximum allowed vertical morph / component count decoded for a single template object (`EXT-06`).
pub const MAX_MORPH_PARAMS: usize = 100_000;

/// Maximum allowed FFT grid size decoded for a single `RooFFTConvPdf` (`EXT-06`).
pub const MAX_FFT_BINS: usize = crate::pdfs::MAX_FFT_BINS;

/// Maximum allowed total 2D bin count (`nx * ny`) decoded for `FastVerticalInterpHistPdf2D` (`EXT-06`).
pub const MAX_2D_TEMPLATE_BINS: usize = 1_000_000;

/// Validate an unsigned count against a hard cap and an optional payload-capacity hint before
/// allocating or iterating (`EXT-06`).
fn checked_count_usize(
    n: usize,
    max_cap: usize,
    remaining_bytes_hint: Option<usize>,
    context: &str,
) -> DecodeResult<usize> {
    if n > max_cap {
        return Err(format!(
            "{context}: count {n} exceeds maximum allowed limit {max_cap}"
        ));
    }
    if let Some(hint) = remaining_bytes_hint {
        if n > hint {
            return Err(format!(
                "{context}: count {n} exceeds decoded payload capacity {hint}"
            ));
        }
    }
    Ok(n)
}

/// Validate a raw signed count read from a binary ROOT workspace against a hard cap and an optional
/// payload-capacity hint before sizing any allocation or loop (`EXT-06`).
fn checked_count(
    raw: i64,
    max_cap: usize,
    remaining_bytes_hint: Option<usize>,
    context: &str,
) -> DecodeResult<usize> {
    let n = usize::try_from(raw)
        .map_err(|_| format!("{context}: negative or out-of-range count {raw}"))?;
    checked_count_usize(n, max_cap, remaining_bytes_hint, context)
}

/// Binning specification attached to a [`RooVarDef`].
#[derive(Debug, Clone, PartialEq)]
pub enum RooBinning {
    /// Uniform binning of `nbins` bins spanning `[lo, hi]`.
    Uniform { nbins: usize, lo: f64, hi: f64 },
    /// Variable-width binning given by strictly increasing bin edges (`edges.len() == nbins + 1`).
    Variable { edges: Vec<f64> },
    /// Unsupported `RooAbsBinning` subclass (e.g. `RooParamBinning`) recorded lazily so unrelated
    /// variables do not abort loading the entire workspace; errors only if the binning is used (`WS-17`).
    Unsupported(String),
}

impl RooBinning {
    /// Number of bins.
    pub fn nbins(&self) -> usize {
        match self {
            RooBinning::Uniform { nbins, .. } => *nbins,
            RooBinning::Variable { edges } => edges.len().saturating_sub(1),
            RooBinning::Unsupported(_) => 0,
        }
    }

    /// Lower and upper domain bounds.
    pub fn bounds(&self) -> (f64, f64) {
        match self {
            RooBinning::Uniform { lo, hi, .. } => (*lo, *hi),
            RooBinning::Variable { edges } => {
                let lo = edges.first().copied().unwrap_or(0.0);
                let hi = edges.last().copied().unwrap_or(lo);
                (lo, hi)
            }
            RooBinning::Unsupported(_) => (-1e30, 1e30),
        }
    }

    /// Checked explicit vector of `nbins + 1` bin edges, rejecting oversized bin counts (`EXT-06`)
    /// or unsupported binning subclasses (`WS-17`).
    pub fn checked_edges(&self) -> DecodeResult<Vec<f64>> {
        match self {
            RooBinning::Uniform { nbins, lo, hi } => {
                if *nbins == 0 {
                    return Ok(Vec::new());
                }
                let n = checked_count_usize(*nbins, MAX_BINNING_BINS, None, "RooBinning::edges")?;
                let cap = n
                    .checked_add(1)
                    .ok_or_else(|| "RooBinning::edges: bin count overflow".to_string())?;
                let step = (*hi - *lo) / (n as f64);
                let mut out = Vec::with_capacity(cap);
                for i in 0..n {
                    out.push(*lo + (i as f64) * step);
                }
                out.push(*hi);
                Ok(out)
            }
            RooBinning::Variable { edges } => {
                checked_count_usize(
                    edges.len().saturating_sub(1),
                    MAX_BINNING_BINS,
                    None,
                    "RooBinning::edges",
                )?;
                Ok(edges.clone())
            }
            RooBinning::Unsupported(class_name) => {
                Err(format!("unsupported RooAbsBinning subclass {class_name}"))
            }
        }
    }

    /// Explicit vector of `nbins + 1` bin edges (guarded against oversized allocations; returns an
    /// empty vector if `nbins > MAX_BINNING_BINS` — prefer [`Self::checked_edges`] when decoding).
    pub fn edges(&self) -> Vec<f64> {
        self.checked_edges().unwrap_or_default()
    }
}

/// Decoded `RooRealVar` definition.
#[derive(Debug, Clone, PartialEq)]
pub struct RooVarDef {
    pub name: String,
    pub title: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub error: f64,
    pub constant: bool,
    pub bins: Option<RooBinning>,
}

/// Decoded `RooCategory` (or `RooAbsCategory`) definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RooCatDef {
    pub name: String,
    /// `(label, index)` pairs in insertion order.
    pub states: Vec<(String, i32)>,
    /// Current active state index.
    pub index: i32,
}

/// Decoded `RooFormulaVar` definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RooFormulaDef {
    pub name: String,
    /// Raw RooFit / `TFormula` expression string (e.g. `"@0 + 2.0*@1"`, `"x[0] + 2.0*x[1]"`, or `"mean + dm"`).
    pub expression: String,
    /// Exact ordered `_actualVars` names corresponding to `@0`/`x[0]`, `@1`/`x[1]`, ...
    pub dependents: Vec<String>,
}

/// Decoded `RooAbsPdf` node definition covering standard RooFit and CMS Combine PDFs,
/// with an explicit [`RooPdfDef::Unsupported`] fallback for custom/unrecognized C++ classes.
#[derive(Debug, Clone, PartialEq)]
pub enum RooPdfDef {
    Gaussian {
        x: String,
        mean: String,
        sigma: String,
    },
    CrystalBall {
        x: String,
        mean: String,
        sigma: String,
        alpha: String,
        n: String,
    },
    DoubleCrystalBall {
        x: String,
        mean: String,
        sigma: String,
        /// Present when `RooCrystalBall` uses distinct left (`sigma`) and right (`sigma_r`) widths.
        sigma_r: Option<String>,
        alpha_l: String,
        n_l: String,
        alpha_r: String,
        n_r: String,
    },
    Voigtian {
        x: String,
        mean: String,
        width: String,
        sigma: String,
    },
    BreitWigner {
        x: String,
        mean: String,
        width: String,
    },
    Landau {
        x: String,
        mean: String,
        sigma: String,
    },
    Argus {
        x: String,
        m0: String,
        c: String,
        p: String,
    },
    Exponential {
        x: String,
        lambda: String,
        /// `true` if ROOT 6.28+ `RooExponential::_negateCoefficient` is set (`exp(-lambda * x)`).
        negate: bool,
    },
    SumExp {
        x: String,
        /// `(coeff_name, lambda_name)` terms for $\sum_k c_k \exp(\lambda_k x)$.
        terms: Vec<(String, String)>,
    },
    PowerLaw {
        x: String,
        exponent: String,
    },
    Laurent {
        x: String,
        /// `(coeff_name, power)` terms for $\sum_k c_k x^{-p_k}$.
        terms: Vec<(String, f64)>,
    },
    Dijet {
        x: String,
        sqrt_s: f64,
        params: Vec<String>,
    },
    Bernstein {
        x: String,
        coeffs: Vec<String>,
        xmin: Option<f64>,
        xmax: Option<f64>,
        /// `true` if coefficients are squared before weighting Bernstein basis polynomials.
        squared: bool,
        /// `true` for `RooBernsteinFast<N>`, where `c_0 = 1.0` is implicit and `coeffs` holds `c_1..c_N`.
        implicit_c0: bool,
    },
    Chebychev {
        x: String,
        coeffs: Vec<String>,
    },
    Polynomial {
        x: String,
        coeffs: Vec<String>,
        lowest_order: i32,
    },
    GenericPdf {
        formula: String,
        dependents: Vec<String>,
    },
    HistPdf {
        observables: Vec<String>,
        data_hist: String,
        interpolation_order: i32,
    },
    ParametricShapeBinPdf {
        pdf: String,
        observable: String,
        bin_edges: Vec<f64>,
    },
    AddPdf {
        pdfs: Vec<String>,
        coeffs: Vec<String>,
        recursive: bool,
        /// `true` when operating in extended yield mode (either all PDFs are extended with empty
        /// `coeffs`, or `coeffs.len() == pdfs.len()` and non-recursive).
        extended: bool,
        /// Optional `RooAddPdf::_refCoefRangeName` (`WS-08` / `PDF-01`).
        ref_coef_range_name: Option<String>,
    },
    ExtendPdf {
        pdf: String,
        norm: String,
        /// Optional `RooExtendPdf::_rangeName` (`WS-08` / `PDF-01`).
        range_name: Option<String>,
    },
    ProdPdf {
        pdfs: Vec<String>,
        /// `(pdf_name, conditional_observables)` for factors carrying a conditional normalization set.
        conditional_obs: Vec<(String, Vec<String>)>,
    },
    Simultaneous {
        index_cat: String,
        /// `(channel_label, pdf_name)` pairs in workspace order.
        channel_pdfs: Vec<(String, String)>,
    },
    MultiPdf {
        cat: String,
        pdfs: Vec<String>,
        /// `cFactor` penalty multiplier (`0.5` for default PVAL / envelope, `1.0` for AIC).
        correction: f64,
        /// Per-PDF effective parameter counts stored in `RooMultiPdf::corr` (`RooConstVar`s).
        per_pdf_corrections: Vec<f64>,
    },
    /// RooFit `RooBifurGauss`: asymmetric bifurcated Gaussian PDF or constraint.
    BifurGauss {
        x: String,
        mean: String,
        sigma_l: String,
        sigma_r: String,
    },
    /// RooFit `RooUniform`: flat normalized PDF over one or more observables.
    Uniform {
        observables: Vec<String>,
    },
    /// RooFit `RooGamma`: shifted Gamma PDF or constraint (`TMath::GammaDist`).
    Gamma {
        x: String,
        gamma: String,
        beta: String,
        mu: String,
    },
    /// RooFit `RooPoisson` (and Combine `SimplePoissonConstraint`): Poisson observable PDF or constraint.
    Poisson {
        x: String,
        mean: String,
        no_rounding: bool,
        protect_negative: bool,
    },
    /// CMS Combine `RooParametricHist`: bin-parameterized histogram PDF with optional vertical morphs.
    ParametricHist {
        x: String,
        /// Ordered per-bin yield parameter/formula names (`pars`, length == `n_bins`).
        pars: Vec<String>,
        /// Strictly increasing bin edges (`bins`, length == `n_bins + 1`).
        bin_edges: Vec<f64>,
        /// Optional vertical morphing nuisance parameter names (`_coeffList`).
        morph_coeffs: Vec<String>,
        /// Smooth transition half-width (`_smoothRegion`).
        smooth_region: f64,
        /// Per-bin `(up - down)` morph arrays (`morph_diffs[bin][m]`) when `_hasMorphs` is true.
        morph_diffs: Vec<Vec<f64>>,
        /// Per-bin `(up + down - 2*nom)` morph arrays (`morph_sums[bin][m]`) when `_hasMorphs` is true.
        morph_sums: Vec<Vec<f64>>,
    },
    /// RooFit `RooRealSumPdf`: weighted sum of arbitrary `RooAbsReal` functions (binned templates,
    /// `CMSHistErrorPropagator`, `CMSHistFunc`, `CMSHistFuncWrapper`, `RooHistFunc`, or analytic funcs).
    RealSumPdf {
        funcs: Vec<String>,
        coeffs: Vec<String>,
        extended: bool,
        do_floor: bool,
    },
    /// RooFit `RooFFTConvPdf`: 1D numerical FFT convolution of `pdf1` (physics) with `pdf2` (resolution).
    FftConv {
        x: String,
        pdf1: String,
        pdf2: String,
        /// Per-side domain buffer fraction (`_bufFrac`, default `0.1`).
        buffer_fraction: f64,
        /// Buffer filling strategy (`_bufStrat`: `0 = Extend`, `1 = Mirror`, `2 = Flat`).
        buffer_strategy: i32,
        /// Optional explicit FFT bin count (e.g. from `_x`'s `"cache"` binning).
        n_bins: Option<usize>,
        /// Optional coordinate shift applied to `pdf1` (`_shift1`).
        shift1: f64,
        /// Optional coordinate shift applied to `pdf2` (`_shift2`).
        shift2: f64,
        /// Optional non-convolution cached observables (`_cacheObs`).
        cache_obs: Vec<String>,
    },
    /// CMS Combine `FastVerticalInterpHistPdf2D` / `FastVerticalInterpHistPdf2D2`: 2D binned
    /// vertically-morphed histogram PDF over `(x, y)`.
    FastVerticalInterpHistPdf2D {
        x: String,
        y: String,
        /// Ordered morphing nuisance parameter names (`_coefList`, length `M`).
        coefs: Vec<String>,
        /// Component 2D template PDF names (`_funcList`, length `1 + 2*M`: `[nom, up_0, dn_0, ...]`).
        /// Empty when inline 2D template arrays are embedded directly (`FastVerticalInterpHistPdf2D2`).
        funcs: Vec<String>,
        /// Smooth transition half-width (`_smoothRegion`, default `1.0`).
        smooth_region: f64,
        /// Morphing algorithm (`_smoothAlgo`: `>= 0` additive, `< 0` log-additive; default `1`).
        smooth_algo: i32,
        /// If `true`, normalize along `y` separately for each `x` bin (`_conditional`).
        conditional: bool,
        /// Optional inline 2D X bin edges (`FastVerticalInterpHistPdf2D2` or declarative).
        inline_x_edges: Vec<f64>,
        /// Optional inline 2D Y bin edges (`FastVerticalInterpHistPdf2D2` or declarative).
        inline_y_edges: Vec<f64>,
        /// Optional inline normalized nominal 2D densities (`nx * ny`, `ix * ny + iy`).
        inline_nominal: Vec<f64>,
        /// Optional inline per-morph `(diff, sum)` arrays (`M x (nx * ny)`).
        inline_morph_diffs: Vec<Vec<f64>>,
        inline_morph_sums: Vec<Vec<f64>>,
    },
    /// CMS Combine `RooModZPdf` (`HMuMuRooPdfs.h`): modified Breit–Wigner continuum shape
    /// (BWZ, BWZRedux, BWZ(Redux) x Bernstein).
    ModZ {
        x: String,
        a: String,
        b: Option<String>,
        c: Option<String>,
        m: Option<String>,
        w: Option<String>,
        bern_coeffs: Vec<String>,
        xmin: Option<f64>,
        xmax: Option<f64>,
    },
    /// CMS Combine `RooSumTwoExpPdf` (`HMuMuRooPdfs.h`): self-normalized mixture of two
    /// individually normalized exponentials on `[xmin, xmax]`.
    SumTwoExp {
        x: String,
        a1: String,
        a2: String,
        f: String,
        m: Option<String>,
        offset: bool,
    },
    /// RooFit `RooLognormal`: log-normal PDF or constraint (both RooFit `(m0, k)` and ROOT 6.26+
    /// standard `(mu, sigma)` parameterizations).
    Lognormal {
        x: String,
        m0: String,
        k: String,
        use_standard_parametrization: bool,
    },
    /// RooFit `RooNovosibirsk`: asymmetric Novosibirsk PDF with smooth Gaussian limit at `tail -> 0`.
    Novosibirsk {
        x: String,
        peak: String,
        width: String,
        tail: String,
    },
    /// RooFit `RooJohnson`: Johnson $S_U$ distribution with optional lower `mass_threshold`.
    Johnson {
        x: String,
        mu: String,
        lambda: String,
        gamma: String,
        delta: String,
        mass_threshold: Option<f64>,
    },
    /// CMS Combine `RooExpPdf` (`HMuMuRooPdfs.h`): shifted exponential PDF `exp(a1 * (x - m))`.
    ExpPdf {
        x: String,
        a1: String,
        m: Option<String>,
        offset: bool,
    },
    /// CMS Combine `RooPowerLawPdf` (`HMuMuRooPdfs.h`): shifted power-law PDF `(x - m)^exponent`.
    PowerLawPdf {
        x: String,
        exponent: String,
        m: Option<String>,
        offset: bool,
    },
    /// CMS Combine 1D vertically-morphed histogram PDF (`FastVerticalInterpHistPdf2`,
    /// `FastVerticalInterpHistPdf`, `VerticalInterpHistPdf`).
    FastVerticalInterpHistPdf {
        x: String,
        /// Ordered morphing nuisance parameter names (`_coefList`, length `M`).
        coefs: Vec<String>,
        /// Component 1D template PDF names (`_funcList`, length `1 + 2*M`: `[nom, up_0, dn_0, ...]`).
        /// Empty when inline 1D arrays are embedded directly (`FastVerticalInterpHistPdf2`).
        funcs: Vec<String>,
        /// Smooth transition half-width (`_smoothRegion`, default `1.0`).
        smooth_region: f64,
        /// Morphing algorithm (`_smoothAlgo`: `>= 0` additive, `< 0` log-additive; default `1`).
        smooth_algo: i32,
        /// Optional inline 1D bin edges (`FastVerticalInterpHistPdf2::_cacheNominal.binEdges_`).
        inline_edges: Vec<f64>,
        /// Optional inline normalized nominal bin densities (`_cacheNominal.values_`).
        inline_nominal: Vec<f64>,
        /// Optional inline per-morph `(diff, sum)` arrays (`M x n_bins`).
        inline_morph_diffs: Vec<Vec<f64>>,
        inline_morph_sums: Vec<Vec<f64>>,
    },
    /// CMS Combine `VerticalInterpPdf`: vertical interpolation across arbitrary child PDFs.
    VerticalInterpPdf {
        funcs: Vec<String>,
        coefs: Vec<String>,
        quadratic_region: f64,
        quadratic_algo: i32,
        pdf_floor: f64,
        integral_floor: f64,
    },
    /// RooFit `RooMultiVarGaussian`: correlated multivariate Gaussian PDF / constraint.
    MultiVarGaussian {
        x: Vec<String>,
        mu: Vec<String>,
        /// Flattened row-major $d \times d$ covariance matrix $\Sigma$ (empty if only `precision` given).
        cov: Vec<f64>,
        /// Flattened row-major $d \times d$ precision matrix $\Sigma^{-1}$ (empty if only `cov` given).
        precision: Vec<f64>,
    },
    Unsupported {
        class_name: String,
        servers: Vec<String>,
    },
}

impl RooPdfDef {
    /// Human-readable canonical ROOT/Combine class tag for diagnostics and `inspect-workspace --json`.
    pub fn kind_tag(&self) -> &str {
        match self {
            Self::Gaussian { .. } => "RooGaussian",
            Self::Exponential { .. } => "RooExponential",
            Self::Chebychev { .. } => "RooChebychev",
            Self::Bernstein { .. } => "RooBernstein",
            Self::Polynomial { .. } => "RooPolynomial",
            Self::CrystalBall { .. } => "RooCrystalBall",
            Self::DoubleCrystalBall { .. } => "RooDoubleCrystalBall",
            Self::Voigtian { .. } => "RooVoigtian",
            Self::BreitWigner { .. } => "RooBreitWigner",
            Self::Landau { .. } => "RooLandau",
            Self::Argus { .. } => "RooArgusBG",
            Self::PowerLaw { .. } => "PowerLaw",
            Self::Laurent { .. } => "Laurent",
            Self::Dijet { .. } => "Dijet",
            Self::SumExp { .. } => "SumExp",
            Self::GenericPdf { .. } => "RooGenericPdf",
            Self::HistPdf { .. } => "RooHistPdf",
            Self::ParametricShapeBinPdf { .. } => "RooParametricShapeBinPdf",
            Self::AddPdf { .. } => "RooAddPdf",
            Self::ProdPdf { .. } => "RooProdPdf",
            Self::ExtendPdf { .. } => "RooExtendPdf",
            Self::Simultaneous { .. } => "RooSimultaneous",
            Self::MultiPdf { .. } => "RooMultiPdf",
            Self::BifurGauss { .. } => "RooBifurGauss",
            Self::Uniform { .. } => "RooUniform",
            Self::Gamma { .. } => "RooGamma",
            Self::Poisson { .. } => "RooPoisson",
            Self::ParametricHist { .. } => "RooParametricHist",
            Self::RealSumPdf { .. } => "RooRealSumPdf",
            Self::FftConv { .. } => "RooFFTConvPdf",
            Self::FastVerticalInterpHistPdf2D { .. } => "FastVerticalInterpHistPdf2D",
            Self::ModZ { .. } => "RooModZPdf",
            Self::SumTwoExp { .. } => "RooSumTwoExpPdf",
            Self::Lognormal { .. } => "RooLognormal",
            Self::Novosibirsk { .. } => "RooNovosibirsk",
            Self::Johnson { .. } => "RooJohnson",
            Self::ExpPdf { .. } => "RooExpPdf",
            Self::PowerLawPdf { .. } => "RooPowerLawPdf",
            Self::FastVerticalInterpHistPdf { .. } => "FastVerticalInterpHistPdf2",
            Self::VerticalInterpPdf { .. } => "VerticalInterpPdf",
            Self::MultiVarGaussian { .. } => "RooMultiVarGaussian",
            Self::Unsupported { class_name, .. } => class_name.as_str(),
        }
    }
}

/// Decoded non-PDF `RooAbsReal` function node definition.
#[derive(Debug, Clone, PartialEq)]
pub enum RooFuncDef {
    Const(f64),
    Formula {
        expression: String,
        dependents: Vec<String>,
    },
    Product(Vec<String>),
    Addition(Vec<String>),
    LinearVar {
        var: String,
        slope: String,
        offset: String,
    },
    RecursiveFraction(Vec<String>),
    /// CMS Combine `ProcessNormalization`: `nominal * prod(exp(log_k * theta)) * prod(asym) * prod(others)`.
    ProcessNormalization {
        nominal: f64,
        sym_log_kappas: Vec<(String, f64)>,
        asym_log_kappas: Vec<(String, f64, f64)>,
        other_factors: Vec<String>,
    },
    /// CMS Combine `AsymPow`: smooth asymmetric log-normal response function.
    AsymPow {
        kappa_low: String,
        kappa_high: String,
        theta: String,
    },
    /// CMS Combine `RooSpline1D`: 1D smooth interpolation over `(xs, ys)` evaluated at `x`.
    Spline1D {
        x: String,
        xs: Vec<f64>,
        ys: Vec<f64>,
        /// Interpolation algorithm (`"CSPLINE"`, `"LINEAR"`, `"AKIMA"`, `"PCHIP"`, `"POLYNOMIAL"`, ...).
        interp_type: String,
    },
    /// RooFit `RooHistFunc`: histogram-backed real function over `RooDataHist`.
    HistFunc {
        observables: Vec<String>,
        data_hist: String,
        interpolation_order: i32,
        cdf_boundaries: bool,
    },
    /// CMS Combine `CMSHistFunc`: binned template function with vertical morphing (`QuadLinear` /
    /// `LogQuadLinear`) and per-bin MC-stat uncertainties (`binerrors_`).
    CmsHistFunc {
        x: String,
        /// Strictly increasing bin edges (`bin_edges.len() == nominal.len() + 1`).
        bin_edges: Vec<f64>,
        /// Per-bin widths (`bin_widths.len() == nominal.len()`).
        bin_widths: Vec<f64>,
        /// Nominal template bin values (densities if `divide_by_width`, else raw counts).
        nominal: Vec<f64>,
        /// Per-bin MC-stat errors (`binerrors_`, same units as `nominal`).
        bin_errors: Vec<f64>,
        /// Ordered vertical morphing nuisance parameter names (`vmorphs_`).
        vmorphs: Vec<String>,
        /// Per-nuisance `(down, up)` variation templates matching `vmorphs`.
        vmorph_templates: Vec<(Vec<f64>, Vec<f64>)>,
        /// Vertical morphing mode (`0 = QuadLinear`, `1 = LogQuadLinear`).
        vtype: i32,
        /// Smooth transition half-width (`vsmooth_par_`, default `1.0`).
        vsmooth_par: f64,
        /// Whether stored bin values & errors are already divided by bin width (`divide_by_width_`).
        divide_by_width: bool,
    },
    /// CMS Combine `CMSHistFuncWrapper`: process template wrapped with its share of MC-stat shifts
    /// from a sibling `CMSHistErrorPropagator`.
    CmsHistFuncWrapper {
        x: String,
        func: String,
        err: String,
        idx: usize,
    },
    /// CMS Combine `CMSHistErrorPropagator`: sums per-process `CMSHistFunc`s with coefficients and
    /// applies Barlow-Beeston-lite or per-process MC-stat error propagation (`bintypes_`, `binpars_`).
    CmsHistErrorPropagator {
        x: String,
        funcs: Vec<String>,
        coeffs: Vec<String>,
        binpars: Vec<String>,
        /// Per-bin mode codes (`0 = none`, `1 = BB-lite Gaussian`, `2 = per-process Poisson`,
        /// `3 = per-process Gaussian`, `4 = skip`).
        bintypes: Vec<Vec<u32>>,
    },
    /// CMS Combine `CMSHistSum`: fused multi-process vertically-morphed binned template sum with
    /// optional Barlow-Beeston-lite bin parameters.
    CmsHistSum {
        x: String,
        bin_edges: Vec<f64>,
        bin_widths: Vec<f64>,
        morphpars: Vec<String>,
        coeffpars: Vec<String>,
        binpars: Vec<String>,
        n_procs: usize,
        n_morphs: usize,
        /// All nominal and `(sum, diff)` vertical-morph templates (`storage_`).
        storage: Vec<Vec<f64>>,
        /// Index into `storage` for each process nominal template (`process_fields_`, length `n_procs`).
        process_fields: Vec<i32>,
        /// Flattened `n_procs * n_morphs` index into `storage` (`-1` if inactive; else `idx` = `sum`, `idx + 1` = `diff`).
        vmorph_fields: Vec<i32>,
        /// Per-process per-bin MC-stat errors (`binerrors_`).
        bin_errors: Vec<Vec<f64>>,
        /// Per-process vertical morphing type (`0 = QuadLinear`, `1 = LogQuadLinear`).
        vtype: Vec<i32>,
        /// Per-process vertical smooth half-width (`vsmooth_par_`).
        vsmooth_par: Vec<f64>,
        /// Per-bin MC-stat mode codes (`bintypes_`).
        bintypes: Vec<Vec<u32>>,
    },
    /// CMS Combine `CMSHistFunc` with 1D horizontal morphing (`hmorphs_` / `hpoints_`, `WS-04`)
    /// and optional vertical morphing layered at each horizontal grid point.
    CmsHistHorizontalMorph {
        x: String,
        bin_edges: Vec<f64>,
        bin_widths: Vec<f64>,
        bin_errors: Vec<f64>,
        /// Horizontal morphing parameter name (e.g. `"MH"`).
        hmorph: String,
        /// Strictly increasing horizontal parameter grid values (`hpoints.len() >= 2`).
        hpoints: Vec<f64>,
        /// Per-grid-point nominal bin templates (`templates[hp].len() == n_bins`).
        templates: Vec<Vec<f64>>,
        /// Optional vertical morphing nuisance parameter names (`vmorphs_`).
        vmorphs: Vec<String>,
        /// Per-grid-point per-vmorph `(down, up)` templates (`vmorph_templates[hp][vm]`).
        vmorph_templates: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
        /// Horizontal morph mode (`0 = Closest`, `1 = Integral`, `2 = Moment`).
        htype: i32,
        /// Moment morph mode (`0 = Linear`, `1 = NonLinear`, `2 = NonLinearPosFractions`,
        /// `3 = NonLinearLinFractions`, `4 = SineLinear`).
        mtype: i32,
        /// Vertical morph mode (`0 = QuadLinear`, `1 = LogQuadLinear`).
        vtype: i32,
        vsmooth_par: f64,
        divide_by_width: bool,
    },
    Unsupported {
        class_name: String,
        servers: Vec<String>,
    },
}

/// Decoded unbinned `RooDataSet` event table.
#[derive(Debug, Clone, PartialEq)]
pub struct RooDataSetDef {
    pub name: String,
    /// Real-valued observable names corresponding 1-to-1 with `columns`.
    pub observables: Vec<String>,
    /// Columnar event data (`columns[i].len() == num_entries`).
    pub columns: Vec<Vec<f64>>,
    /// Category columns `(category_name, state_indices)` (e.g. `CMS_channel`).
    pub cat_columns: Vec<(String, Vec<i32>)>,
    /// Optional per-event weights (`Some(w)` if dataset is weighted).
    pub weights: Option<Vec<f64>>,
    pub sum_weights: f64,
    pub num_entries: usize,
}

/// Decoded binned `RooDataHist` histogram (1D, 2D, 3D, ...).
#[derive(Debug, Clone, PartialEq)]
pub struct RooDataHistDef {
    pub name: String,
    pub observables: Vec<String>,
    /// Per-observable bin edges (`bin_edges[d].len() == nbins_d + 1`).
    pub bin_edges: Vec<Vec<f64>>,
    /// Flattened bin weights in RooFit row-major order (last observable varies fastest).
    pub weights: Vec<f64>,
    /// Flattened per-bin sum of squared weights (`sumw2`).
    pub sumw2: Vec<f64>,
    pub sum_entries: f64,
}

/// Decoded `RooStats::ModelConfig` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RooModelConfigDef {
    pub name: String,
    pub pdf: Option<String>,
    pub observables: Vec<String>,
    pub pois: Vec<String>,
    pub nuisances: Vec<String>,
    pub global_observables: Vec<String>,
}

/// Complete typed representation of a decoded binary `RooWorkspace`.
#[derive(Debug, Clone, PartialEq)]
pub struct RooWorkspaceGraph {
    pub name: String,
    pub title: String,
    pub variables: BTreeMap<String, RooVarDef>,
    pub categories: BTreeMap<String, RooCatDef>,
    pub formulas: BTreeMap<String, RooFormulaDef>,
    pub pdfs: BTreeMap<String, RooPdfDef>,
    pub functions: BTreeMap<String, RooFuncDef>,
    pub datasets: BTreeMap<String, RooDataSetDef>,
    pub data_hists: BTreeMap<String, RooDataHistDef>,
    pub model_configs: Vec<RooModelConfigDef>,
    pub snapshots: BTreeMap<String, Vec<RooVarDef>>,
    /// Decoded `RooCategory` states captured inside named snapshots (`WS-06`).
    pub snapshot_categories: BTreeMap<String, Vec<RooCatDef>>,
    pub named_sets: BTreeMap<String, Vec<String>>,
    /// Discrete parameter names (e.g. from Combine's `RooArgSet::discreteParams` generic object).
    pub discrete_params: Vec<String>,
}

impl RooWorkspaceGraph {
    pub fn var(&self, name: &str) -> Option<&RooVarDef> {
        self.variables.get(name)
    }

    pub fn cat(&self, name: &str) -> Option<&RooCatDef> {
        self.categories.get(name)
    }

    pub fn formula(&self, name: &str) -> Option<&RooFormulaDef> {
        self.formulas.get(name)
    }

    pub fn pdf(&self, name: &str) -> Option<&RooPdfDef> {
        self.pdfs.get(name)
    }

    pub fn func(&self, name: &str) -> Option<&RooFuncDef> {
        self.functions.get(name)
    }

    pub fn dataset(&self, name: &str) -> Option<&RooDataSetDef> {
        self.datasets.get(name)
    }

    pub fn datahist(&self, name: &str) -> Option<&RooDataHistDef> {
        self.data_hists.get(name)
    }

    pub fn model_config(&self, name: &str) -> Option<&RooModelConfigDef> {
        self.model_configs.iter().find(|mc| mc.name == name)
    }

    pub fn default_model_config(&self) -> Option<&RooModelConfigDef> {
        self.model_config("ModelConfig")
            .or_else(|| self.model_configs.first())
    }

    pub fn snapshot(&self, name: &str) -> Option<&[RooVarDef]> {
        self.snapshots.get(name).map(Vec::as_slice)
    }

    pub fn snapshot_cats(&self, name: &str) -> Option<&[RooCatDef]> {
        self.snapshot_categories.get(name).map(Vec::as_slice)
    }

    pub fn named_set(&self, name: &str) -> Option<&[String]> {
        self.named_sets.get(name).map(Vec::as_slice)
    }

    /// Reserved prefix in `named_sets` used to persist `RooRealVar` named ranges
    /// (`__range__:<var>:<range_name> -> [lo, hi]`) without breaking external struct literals.
    pub const NAMED_RANGE_PREFIX: &'static str = "__range__:";
    /// Reserved key in `named_sets` storing explicit numeric active fit ranges (`["lo,hi", ...]`).
    pub const FIT_RANGES_KEY: &'static str = "__fit_ranges__";
    /// Reserved key in `named_sets` storing named active fit ranges (`["low", "high", ...]`).
    pub const FIT_RANGE_NAMES_KEY: &'static str = "__fit_range_names__";
    /// Reserved prefix in `named_sets` storing active bin counts (`FastTemplate::size_`)
    /// for padded binned templates (`__active_bins__:<name> -> ["<n>"]`).
    pub const ACTIVE_BINS_PREFIX: &'static str = "__active_bins__:";

    /// Returns `true` if `key` is an internal metadata entry inside `named_sets`.
    pub fn is_internal_named_set(key: &str) -> bool {
        key.starts_with(Self::NAMED_RANGE_PREFIX)
            || key == Self::FIT_RANGES_KEY
            || key == Self::FIT_RANGE_NAMES_KEY
            || key.starts_with(Self::ACTIVE_BINS_PREFIX)
    }

    /// Record the active bin count (`FastTemplate::size_ < values_.len()`) for a padded template.
    pub fn set_active_bins(&mut self, name: &str, active_bins: usize) {
        if name.is_empty() {
            return;
        }
        let key = format!("{}{name}", Self::ACTIVE_BINS_PREFIX);
        self.named_sets.insert(key, vec![active_bins.to_string()]);
    }

    /// Look up the active bin count recorded for a padded template, if any.
    pub fn active_bins(&self, name: &str) -> Option<usize> {
        let key = format!("{}{name}", Self::ACTIVE_BINS_PREFIX);
        let vals = self.named_sets.get(&key)?;
        if vals.len() != 1 {
            return None;
        }
        vals[0].parse::<usize>().ok()
    }

    /// Record a named range `[lo, hi]` on variable `var_name` (`RooRealVar::setRange`).
    pub fn add_named_range(&mut self, var_name: &str, range_name: &str, lo: f64, hi: f64) {
        if !lo.is_finite()
            || !hi.is_finite()
            || hi <= lo
            || var_name.is_empty()
            || range_name.is_empty()
        {
            return;
        }
        let key = format!("{}{var_name}:{range_name}", Self::NAMED_RANGE_PREFIX);
        self.named_sets
            .insert(key, vec![format!("{lo:.17e}"), format!("{hi:.17e}")]);
    }

    /// Look up a named range `[lo, hi]` declared on variable `var_name`.
    pub fn named_range(&self, var_name: &str, range_name: &str) -> Option<(f64, f64)> {
        let key = format!("{}{var_name}:{range_name}", Self::NAMED_RANGE_PREFIX);
        let pair = self.named_sets.get(&key)?;
        if pair.len() != 2 {
            return None;
        }
        let lo: f64 = pair[0].parse().ok()?;
        let hi: f64 = pair[1].parse().ok()?;
        if lo.is_finite() && hi.is_finite() && hi > lo {
            Some((lo, hi))
        } else {
            None
        }
    }

    /// Return all named ranges declared on variable `var_name` (`range_name -> (lo, hi)`).
    pub fn var_named_ranges(&self, var_name: &str) -> BTreeMap<String, (f64, f64)> {
        let prefix = format!("{}{var_name}:", Self::NAMED_RANGE_PREFIX);
        let mut out = BTreeMap::new();
        for (k, v) in &self.named_sets {
            if let Some(rname) = k.strip_prefix(&prefix) {
                if v.len() == 2 {
                    if let (Ok(lo), Ok(hi)) = (v[0].parse::<f64>(), v[1].parse::<f64>()) {
                        if lo.is_finite() && hi.is_finite() && hi > lo {
                            out.insert(rname.to_string(), (lo, hi));
                        }
                    }
                }
            }
        }
        out
    }

    /// Return all named ranges across all variables (`(var_name, range_name) -> (lo, hi)`).
    pub fn all_named_ranges(&self) -> BTreeMap<(String, String), (f64, f64)> {
        let mut out = BTreeMap::new();
        for (k, v) in &self.named_sets {
            if let Some(rest) = k.strip_prefix(Self::NAMED_RANGE_PREFIX) {
                if let Some((var_name, rname)) = rest.split_once(':') {
                    if v.len() == 2 {
                        if let (Ok(lo), Ok(hi)) = (v[0].parse::<f64>(), v[1].parse::<f64>()) {
                            if lo.is_finite() && hi.is_finite() && hi > lo {
                                out.insert((var_name.to_string(), rname.to_string()), (lo, hi));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// Store explicit numeric fit ranges (e.g. sideband intervals `[(100.0, 120.0), (130.0, 160.0)]`).
    pub fn set_fit_ranges(&mut self, ranges: &[(f64, f64)]) {
        if ranges.is_empty() {
            self.named_sets.remove(Self::FIT_RANGES_KEY);
            return;
        }
        let encoded: Vec<String> = ranges
            .iter()
            .filter(|&&(lo, hi)| lo.is_finite() && hi.is_finite() && hi > lo)
            .map(|&(lo, hi)| format!("{lo:.17e},{hi:.17e}"))
            .collect();
        self.named_sets
            .insert(Self::FIT_RANGES_KEY.to_string(), encoded);
    }

    /// Retrieve explicit numeric fit ranges stored on this workspace.
    pub fn fit_ranges(&self) -> Vec<(f64, f64)> {
        let Some(entries) = self.named_sets.get(Self::FIT_RANGES_KEY) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(entries.len());
        for s in entries {
            if let Some((a, b)) = s.split_once(',') {
                if let (Ok(lo), Ok(hi)) = (a.parse::<f64>(), b.parse::<f64>()) {
                    if lo.is_finite() && hi.is_finite() && hi > lo {
                        out.push((lo, hi));
                    }
                }
            }
        }
        out
    }

    /// Store named active fit ranges (e.g. `["low", "high"]` matching `RooRealVar` named ranges).
    pub fn set_fit_range_names(&mut self, names: Vec<String>) {
        if names.is_empty() {
            self.named_sets.remove(Self::FIT_RANGE_NAMES_KEY);
        } else {
            self.named_sets
                .insert(Self::FIT_RANGE_NAMES_KEY.to_string(), names);
        }
    }

    /// Retrieve named active fit ranges stored on this workspace.
    pub fn fit_range_names(&self) -> Vec<String> {
        self.named_sets
            .get(Self::FIT_RANGE_NAMES_KEY)
            .cloned()
            .unwrap_or_default()
    }
}

/// Extract a [`RooWorkspaceGraph`] from a decoded top-level `RooWorkspace` object without a
/// backing `RootFile` (internal test helper; avoids exposing `hep_root` types publicly).
#[doc(hidden)]
pub fn extract_workspace_objects(
    r: &Reader,
    ws: &Object,
    dir: &str,
) -> DecodeResult<RooWorkspaceGraph> {
    extract_workspace::<hep_root::source::LocalFile>(r, ws, None, dir)
}

/// Extract a [`RooWorkspaceGraph`] from a decoded top-level `RooWorkspace` object.
///
/// `file` and `dir` are used only when a `RooDataSet` uses an out-of-line `RooTreeDataStore`
/// stored as a sibling `TTree` key in the same ROOT directory.
pub(crate) fn extract_workspace<S: ByteSource>(
    r: &Reader,
    ws: &Object,
    file: Option<&RootFile<S>>,
    dir: &str,
) -> DecodeResult<RooWorkspaceGraph> {
    let ws_name = req_str(ws, "fName")?;
    let ws_title = ws.get_str("fTitle").unwrap_or_default().to_string();

    let mut graph = RooWorkspaceGraph {
        name: ws_name,
        title: ws_title,
        variables: BTreeMap::new(),
        categories: BTreeMap::new(),
        formulas: BTreeMap::new(),
        pdfs: BTreeMap::new(),
        functions: BTreeMap::new(),
        datasets: BTreeMap::new(),
        data_hists: BTreeMap::new(),
        model_configs: Vec::new(),
        snapshots: BTreeMap::new(),
        snapshot_categories: BTreeMap::new(),
        named_sets: BTreeMap::new(),
        discrete_params: Vec::new(),
    };

    // 1. Named sets (extracted first so ModelConfig can resolve named set references).
    if let Some(val) = ws.get("_namedSets") {
        let pairs = match val {
            Value::Array(items) => items,
            other => {
                return Err(format!(
                    "RooWorkspace::_namedSets expected array, got {}",
                    other.kind_name()
                ))
            }
        };
        for pair in pairs {
            let Value::Object(p) = pair else {
                return Err(format!(
                    "RooWorkspace::_namedSets entry expected pair object, got {}",
                    pair.kind_name()
                ));
            };
            let set_name = req_str(p, "first")?;
            let set_obj = match p.get("second") {
                Some(Value::Object(s)) => s.as_ref(),
                other => {
                    return Err(format!(
                        "RooWorkspace::_namedSets[{set_name}] missing RooArgSet: {:?}",
                        other.map(Value::kind_name)
                    ))
                }
            };
            let members = collection_objects(r, set_obj)?
                .into_iter()
                .map(obj_name)
                .collect();
            graph.named_sets.insert(set_name, members);
        }
    }

    // 2. All owned RooAbsArg nodes (variables, categories, PDFs, functions, formulas).
    let owned = match ws.get("_allOwnedNodes") {
        Some(Value::Object(set)) => collection_objects(r, set)?,
        other => {
            return Err(format!(
                "RooWorkspace missing _allOwnedNodes: {:?}",
                other.map(Value::kind_name)
            ))
        }
    };

    // Track auxiliary RooConstVar / RooDataHist objects discovered while decoding proxies.
    let mut aux_consts: Vec<(String, f64)> = Vec::new();
    let mut aux_hists: Vec<&Object> = Vec::new();

    // Traverse _allOwnedNodes plus any RooAbsArg::_ownedComponents (e.g. RooProduct
    // Poisson multipliers owned by autoMCStats bin parameters in CMSHistErrorPropagator).
    let mut seen_ptrs: HashSet<usize> = HashSet::with_capacity(owned.len());
    let mut queue: Vec<&Object> = Vec::with_capacity(owned.len());
    for node in owned {
        let ptr = node as *const Object as usize;
        if seen_ptrs.insert(ptr) {
            queue.push(node);
        }
    }
    let mut qi = 0;
    while qi < queue.len() {
        let node = queue[qi];
        qi += 1;
        classify_node(r, node, &mut graph, &mut aux_consts, &mut aux_hists)?;
        if let Some(oc_val) = node.get("_ownedComponents") {
            if let Some(oc_set) = r.pointee(oc_val, "RooAbsArg::_ownedComponents")? {
                let children = collection_objects(r, oc_set)?;
                for child in children {
                    let ptr = child as *const Object as usize;
                    if seen_ptrs.insert(ptr) {
                        queue.push(child);
                    }
                }
            }
        }
    }

    // 3. Also scan all pointer-decoded objects in the buffer for any non-owned RooConstVars
    //    referenced by proxies (e.g., sigma="1" in SimpleGaussianConstraint or c_const in RooProduct).
    for (cname, cval) in aux_consts {
        if !graph.variables.contains_key(&cname) && !graph.functions.contains_key(&cname) {
            graph.functions.insert(cname, RooFuncDef::Const(cval));
        }
    }

    // 4. Datasets & embedded datasets (`_dataList`, `_embeddedDataList`, plus inline `RooHistPdf::_dataHist`).
    for list_name in ["_dataList", "_embeddedDataList"] {
        if ws.get(list_name).is_some() {
            for ds_obj in linked_list_objects(r, ws, list_name)? {
                extract_dataset_or_hist(r, ds_obj, file, dir, &mut graph)?;
            }
        }
    }
    for dh_obj in aux_hists {
        let name = obj_name(dh_obj);
        if !graph.data_hists.contains_key(&name) {
            let dh = extract_data_hist(r, dh_obj)?;
            graph.data_hists.insert(dh.name.clone(), dh);
        }
    }

    // 5. Parameter & category snapshots (`_snapshots`, WS-06).
    if ws.get("_snapshots").is_some() {
        for snap in linked_list_objects(r, ws, "_snapshots")? {
            let snap_name = obj_name(snap);
            let items = collection_objects(r, snap)?;
            let mut vars = Vec::new();
            let mut cats = Vec::new();
            for item in items {
                if item.class == "RooRealVar" {
                    vars.push(extract_var(r, item)?);
                } else if item.class == "RooCategory" || item.is("RooAbsCategory") {
                    cats.push(extract_cat(r, item)?);
                }
            }
            graph.snapshots.insert(snap_name.clone(), vars);
            if !cats.is_empty() {
                graph.snapshot_categories.insert(snap_name, cats);
            }
        }
    }

    // 6. Generic objects (`_genObjects`: ModelConfig, discreteParams RooArgSet, etc.).
    if ws.get("_genObjects").is_some() {
        for raw_gen in linked_list_objects(r, ws, "_genObjects")? {
            let wrap_name = obj_name(raw_gen);
            let payload = unwrap_generic(r, raw_gen)?;
            let gen_name = {
                let inner = obj_name(payload);
                if inner.is_empty() {
                    wrap_name
                } else {
                    inner
                }
            };
            if payload.is("RooStats::ModelConfig") {
                let mut mc = extract_model_config(payload, &graph.named_sets);
                if mc.name.is_empty() {
                    mc.name = gen_name;
                }
                graph.model_configs.push(mc);
            } else if payload.is("RooAbsCollection") && gen_name == "discreteParams" {
                for item in collection_objects(r, payload)? {
                    let name = obj_name(item);
                    if !graph.discrete_params.contains(&name) {
                        graph.discrete_params.push(name);
                    }
                }
            }
        }
    }

    Ok(graph)
}

fn classify_node<'r>(
    r: &'r Reader,
    node: &'r Object,
    graph: &mut RooWorkspaceGraph,
    aux_consts: &mut Vec<(String, f64)>,
    aux_hists: &mut Vec<&'r Object>,
) -> DecodeResult<()> {
    if node.class == "RooRealVar" {
        let var = extract_var(r, node)?;
        let var_name = var.name.clone();
        graph.variables.insert(var_name.clone(), var);
        for (rname, (lo, hi)) in extract_all_named_ranges(r, node)? {
            graph.add_named_range(&var_name, &rname, lo, hi);
        }
        return Ok(());
    }
    if node.class == "RooCategory" || node.is("RooAbsCategory") {
        let cat = extract_cat(r, node)?;
        graph.categories.insert(cat.name.clone(), cat);
        return Ok(());
    }
    if node.is("RooAbsPdf") {
        let name = obj_name(node);
        let mut active_bins = None;
        let pdf = extract_pdf(r, node, aux_consts, aux_hists, &mut active_bins)?;
        if let Some(ab) = active_bins {
            graph.set_active_bins(&name, ab);
        }
        graph.pdfs.insert(name, pdf);
        return Ok(());
    }
    if node.is("RooAbsReal") {
        let name = obj_name(node);
        let mut active_bins = None;
        let func = extract_func(r, node, aux_consts, aux_hists, &mut active_bins)?;
        if let Some(ab) = active_bins {
            graph.set_active_bins(&name, ab);
        }
        if let RooFuncDef::Formula {
            ref expression,
            ref dependents,
        } = func
        {
            graph.formulas.insert(
                name.clone(),
                RooFormulaDef {
                    name: name.clone(),
                    expression: expression.clone(),
                    dependents: dependents.clone(),
                },
            );
        }
        graph.functions.insert(name, func);
    }
    Ok(())
}

// =============================================================================
// Variables, Binnings & Categories
// =============================================================================

fn extract_var(r: &Reader, v: &Object) -> DecodeResult<RooVarDef> {
    let name = req_str(v, "fName")?;
    let title = v.get_str("fTitle").unwrap_or_default().to_string();
    let value = req_f64(v, "_value")?;
    let raw_err = v.get_f64("_error").unwrap_or(-1.0);
    let error = if raw_err >= 0.0 { raw_err } else { 0.0 };

    let constant = match v.get("_boolAttrib") {
        Some(Value::Array(attrs)) => attrs
            .iter()
            .any(|a| matches!(a, Value::Str(s) if s == "Constant")),
        _ => false,
    };

    let (min, max, bins) = match v.get("_binning") {
        None => {
            let lo = v.get_f64("fitMin").unwrap_or(-1e30);
            let hi = v.get_f64("fitMax").unwrap_or(1e30);
            let nb = match v.get_i64("fitBins") {
                Some(raw) if raw >= 0 => Some(checked_count(
                    raw,
                    MAX_BINNING_BINS,
                    None,
                    "RooRealVar::fitBins",
                )?),
                _ => None,
            };
            let b = nb.map(|nbins| RooBinning::Uniform { nbins, lo, hi });
            (lo, hi, b)
        }
        Some(bin_val) => match r.pointee(bin_val, "RooRealVar::_binning")? {
            None => (-1e30, 1e30, None),
            Some(b) => extract_binning(r, b)?,
        },
    };

    Ok(RooVarDef {
        name,
        title,
        value,
        min,
        max,
        error,
        constant,
        bins,
    })
}

fn extract_binning(r: &Reader, b: &Object) -> DecodeResult<(f64, f64, Option<RooBinning>)> {
    match b.class.as_str() {
        "RooUniformBinning" => {
            let lo = req_f64(b, "_xlo")?;
            let hi = req_f64(b, "_xhi")?;
            let nbins = checked_count(
                req_i64(b, "_nbins")?,
                MAX_BINNING_BINS,
                None,
                "RooUniformBinning::_nbins",
            )?;
            Ok((lo, hi, Some(RooBinning::Uniform { nbins, lo, hi })))
        }
        "RooBinning" => {
            let lo = req_f64(b, "_xlo")?;
            let hi = req_f64(b, "_xhi")?;
            let nbins = checked_count(
                req_i64(b, "_nbins")?,
                MAX_BINNING_BINS,
                None,
                "RooBinning::_nbins",
            )?;
            let mut edges = match b.get("_boundaries") {
                Some(Value::Doubles(vals)) => vals.clone(),
                Some(Value::Object(tlist)) if tlist.class == "TList" => {
                    let mut out = Vec::new();
                    if let Some(Value::Array(items)) = tlist.get("objects") {
                        for item in items {
                            if let Some(dbl) = r.pointee(item, "RooBinning::_boundaries")? {
                                if let Some(val) = dbl.get_f64("_value") {
                                    out.push(val);
                                }
                            }
                        }
                    }
                    out
                }
                _ => Vec::new(),
            };
            // ROOT's RooBinning stores all boundary points (including _xlo and _xhi when owned);
            // ensure _xlo and _xhi bracket the edges cleanly and filter to [lo, hi].
            if edges.is_empty() && nbins > 0 {
                return Ok((lo, hi, Some(RooBinning::Uniform { nbins, lo, hi })));
            }
            edges.sort_by(f64::total_cmp);
            edges.dedup();
            // Keep boundaries within [lo, hi] and ensure endpoints are present if finite.
            if lo.is_finite() && edges.first().is_none_or(|&e| (e - lo).abs() > 1e-12) {
                edges.insert(0, lo);
            }
            if hi.is_finite() && edges.last().is_none_or(|&e| (e - hi).abs() > 1e-12) {
                edges.push(hi);
            }
            Ok((lo, hi, Some(RooBinning::Variable { edges })))
        }
        "RooRangeBinning" => {
            let (lo, hi) = match b.get("_range") {
                Some(Value::Doubles(range)) if range.len() == 2 => (range[0], range[1]),
                _ => return Err("RooRangeBinning missing 2-element _range".into()),
            };
            Ok((lo, hi, None))
        }
        "RooLinTransBinning" => {
            let slope = b.get_f64("_slope").unwrap_or(1.0);
            let offset = b.get_f64("_offset").unwrap_or(0.0);
            if let Some(inp) = b
                .get("_input")
                .map(|v| r.pointee(v, "RooLinTransBinning::_input"))
                .transpose()?
                .flatten()
            {
                let (ilo, ihi, ibin) = extract_binning(r, inp)?;
                let lo = slope * ilo + offset;
                let hi = slope * ihi + offset;
                let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
                let transformed = ibin.map(|bin| match bin {
                    RooBinning::Uniform { nbins, .. } => RooBinning::Uniform { nbins, lo, hi },
                    RooBinning::Variable { edges } => {
                        let mut te: Vec<f64> =
                            edges.into_iter().map(|e| slope * e + offset).collect();
                        te.sort_by(f64::total_cmp);
                        RooBinning::Variable { edges: te }
                    }
                    RooBinning::Unsupported(cls) => RooBinning::Unsupported(cls),
                });
                Ok((lo, hi, transformed))
            } else {
                Ok((-1e30, 1e30, None))
            }
        }
        other => {
            let lo = b.get_f64("_xlo").unwrap_or(-1e30);
            let hi = b.get_f64("_xhi").unwrap_or(1e30);
            Ok((lo, hi, Some(RooBinning::Unsupported(other.to_string()))))
        }
    }
}

/// Look up a named alternative binning inside `RooRealVar::_sharedProp::_altBinning`,
/// supporting both ROOT >= 6.22 (`unordered_map<string, RooAbsBinning*>`, decoded as `Value::Array`
/// of `{first, second}` pairs) and legacy ROOT < 6.22 (`RooLinkedList` of named `RooAbsBinning`
/// objects) (`WS-13`).
fn find_alt_binning<'r>(
    r: &'r Reader,
    var: &'r Object,
    range_name: &str,
) -> DecodeResult<Option<&'r Object>> {
    if range_name.is_empty() {
        return Ok(None);
    }
    let Some(shared_val) = var.get("_sharedProp") else {
        return Ok(None);
    };
    let Some(shared) = r.pointee(shared_val, "RooRealVar::_sharedProp")? else {
        return Ok(None);
    };
    match shared.get("_altBinning") {
        Some(Value::Array(pairs)) => {
            for p in pairs {
                if let Value::Object(pair) = p {
                    if pair.get_str("first") == Some(range_name) {
                        if let Some(bin_val) = pair.get("second") {
                            if let Some(bin_obj) = r.pointee(bin_val, "_altBinning")? {
                                return Ok(Some(bin_obj));
                            }
                        }
                    }
                }
            }
        }
        Some(val) => {
            if let Some(ll) = r.pointee(val, "RooRealVar::_altBinning")? {
                if ll.class == "RooLinkedList" || ll.class == "TList" {
                    if let Some(Value::Array(items)) = ll.get("objects") {
                        for bin_obj in resolve_ptr_list(r, items, "_altBinning")? {
                            if obj_name(bin_obj) == range_name {
                                return Ok(Some(bin_obj));
                            }
                        }
                    }
                }
            }
        }
        None => {}
    }
    Ok(None)
}

fn extract_named_range(
    r: &Reader,
    var: &Object,
    range_name: &str,
) -> DecodeResult<Option<(f64, f64)>> {
    let Some(bin_obj) = find_alt_binning(r, var, range_name)? else {
        return Ok(None);
    };
    let (lo, hi, bin) = extract_binning(r, bin_obj)?;
    if let Some(RooBinning::Unsupported(cls)) = bin {
        return Err(format!(
            "unsupported RooAbsBinning subclass {cls} for named range '{range_name}'"
        ));
    }
    Ok(Some((lo, hi)))
}

/// Extract all named ranges `(range_name, (lo, hi))` attached to a `RooRealVar::_sharedProp::_altBinning`.
fn extract_all_named_ranges(r: &Reader, var: &Object) -> DecodeResult<Vec<(String, (f64, f64))>> {
    let Some(shared_val) = var.get("_sharedProp") else {
        return Ok(Vec::new());
    };
    let Some(shared) = r.pointee(shared_val, "RooRealVar::_sharedProp")? else {
        return Ok(Vec::new());
    };
    let mut out = Vec::new();
    let mut push_bin = |rname: String, bin_obj: &Object| {
        if rname.is_empty() || rname == "cache" {
            return;
        }
        if let Ok((lo, hi, bin)) = extract_binning(r, bin_obj) {
            if !matches!(bin, Some(RooBinning::Unsupported(_)))
                && lo.is_finite()
                && hi.is_finite()
                && hi > lo
            {
                out.push((rname, (lo, hi)));
            }
        }
    };
    match shared.get("_altBinning") {
        Some(Value::Array(pairs)) => {
            for p in pairs {
                if let Value::Object(pair) = p {
                    if let Some(rname) = pair.get_str("first") {
                        if let Some(bin_val) = pair.get("second") {
                            if let Some(bin_obj) = r.pointee(bin_val, "_altBinning")? {
                                push_bin(rname.to_string(), bin_obj);
                            }
                        }
                    }
                }
            }
        }
        Some(val) => {
            if let Some(ll) = r.pointee(val, "RooRealVar::_altBinning")? {
                if ll.class == "RooLinkedList" || ll.class == "TList" {
                    if let Some(Value::Array(items)) = ll.get("objects") {
                        for bin_obj in resolve_ptr_list(r, items, "_altBinning")? {
                            let rname = obj_name(bin_obj);
                            push_bin(rname, bin_obj);
                        }
                    }
                }
            }
        }
        None => {}
    }
    Ok(out)
}

fn extract_named_binning_nbins(
    r: &Reader,
    var: &Object,
    binning_name: &str,
    max_cap: usize,
    context: &str,
) -> DecodeResult<Option<usize>> {
    let Some(bin_obj) = find_alt_binning(r, var, binning_name)? else {
        return Ok(None);
    };
    if let Some(raw) = bin_obj.get_i64("_nbins") {
        let nb = checked_count(raw, max_cap, None, context)?;
        return Ok(Some(nb));
    }
    let (_, _, bin) = extract_binning(r, bin_obj)?;
    match bin {
        Some(RooBinning::Unsupported(cls)) => Err(format!(
            "unsupported RooAbsBinning subclass {cls} for named binning '{binning_name}'"
        )),
        Some(b) => {
            let nb = checked_count_usize(b.nbins(), max_cap, None, context)?;
            Ok(Some(nb))
        }
        None => Ok(None),
    }
}

fn extract_cat(r: &Reader, o: &Object) -> DecodeResult<RooCatDef> {
    let name = req_str(o, "fName")?;
    if let Some(Value::Array(pairs)) = o.get("_stateNames") {
        let mut states = Vec::with_capacity(pairs.len());
        for p in pairs {
            let Value::Object(pair) = p else {
                return Err(format!("RooAbsCategory {name}: non-pair state entry"));
            };
            let label = req_str(pair, "first")?;
            let idx = req_i64(pair, "second")? as i32;
            states.push((label, idx));
        }
        if let Some(Value::Array(order)) = o.get("_insertionOrder") {
            let labels_in_order: Vec<&str> = order
                .iter()
                .filter_map(|v| match v {
                    Value::Str(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect();
            let mut place: HashMap<&str, usize> = HashMap::with_capacity(labels_in_order.len());
            for (i, l) in labels_in_order.iter().enumerate() {
                place.entry(l).or_insert(i);
            }
            let existing: HashSet<&str> = states.iter().map(|(s, _)| s.as_str()).collect();
            if labels_in_order.len() == states.len()
                && labels_in_order.iter().all(|l| existing.contains(l))
            {
                let mut keyed: Vec<(usize, (String, i32))> = states
                    .into_iter()
                    .map(|s| (place.get(s.0.as_str()).copied().unwrap_or(usize::MAX), s))
                    .collect();
                keyed.sort_by_key(|(pos, _)| *pos);
                states = keyed.into_iter().map(|(_, s)| s).collect();
            }
        }
        let index = req_i64(o, "_currentIndex")? as i32;
        return Ok(RooCatDef {
            name,
            states,
            index,
        });
    }

    // Legacy RooAbsCategory (v1 / v2): `_types` holds `RooCatType`s and `_value` is active `RooCatType`.
    let parse_cat_type = |t: &Object| -> DecodeResult<(String, i32)> {
        let label_bytes: Vec<u8> = match t.get("_label") {
            Some(Value::Array(chars)) => chars
                .iter()
                .map_while(|c| match c {
                    Value::Int(b) if *b != 0 => Some(*b as u8),
                    _ => None,
                })
                .collect(),
            _ => return Err(format!("RooCatType in {name} missing _label")),
        };
        let label = String::from_utf8_lossy(&label_bytes).into_owned();
        let val = req_i64(t, "_value")? as i32;
        Ok((label, val))
    };

    let type_objs = match o.get("_types") {
        Some(Value::Object(arr)) => match arr.get("objects") {
            Some(Value::Array(items)) => resolve_ptr_list(r, items, "RooAbsCategory::_types")?,
            _ => return Err(format!("RooAbsCategory {name}: _types missing objects")),
        },
        Some(Value::Array(items)) => resolve_ptr_list(r, items, "RooAbsCategory::_types")?,
        _ => return Err(format!("RooAbsCategory {name}: missing _types")),
    };
    let mut states = Vec::with_capacity(type_objs.len());
    for t in type_objs {
        states.push(parse_cat_type(t)?);
    }
    let index = match o.get("_value") {
        Some(Value::Object(t)) => parse_cat_type(t)?.1,
        _ => 0,
    };
    Ok(RooCatDef {
        name,
        states,
        index,
    })
}

// =============================================================================
// PDFs & Functions
// =============================================================================

fn extract_pdf<'r>(
    r: &'r Reader,
    o: &'r Object,
    aux_consts: &mut Vec<(String, f64)>,
    aux_hists: &mut Vec<&'r Object>,
    active_bins_out: &mut Option<usize>,
) -> DecodeResult<RooPdfDef> {
    let cls = o.class.as_str();

    // Handle RooBernsteinFast<N> template instantiations first.
    if cls.starts_with("RooBernsteinFast<") {
        let x_obj = req_proxy_obj(r, o, "_x")?;
        let x = record_arg_name(x_obj, aux_consts);
        let coeffs = proxy_list_names(r, o, "_coefList", aux_consts)?;
        let (xmin, xmax) = if x_obj.class == "RooRealVar" {
            let var = extract_var(r, x_obj)?;
            (Some(var.min), Some(var.max))
        } else {
            (None, None)
        };
        return Ok(RooPdfDef::Bernstein {
            x,
            coeffs,
            xmin,
            xmax,
            squared: false,
            implicit_c0: true,
        });
    }

    // Handle RooSimultaneous and subclasses (e.g. Combine's RooSimultaneousOpt).
    if cls == "RooSimultaneous" || o.is("RooSimultaneous") {
        let index_cat = req_proxy_name(r, o, "_indexCat", aux_consts)?;
        let mut channel_pdfs = Vec::new();
        if let Some(Value::Object(tlist)) = o.get("_pdfProxyList") {
            if let Some(Value::Array(items)) = tlist.get("objects") {
                for item in items {
                    if let Some(proxy) = r.pointee(item, "RooSimultaneous::_pdfProxyList")? {
                        let ch_label = req_str(proxy, "fName")?;
                        if let Some(arg_val) = proxy.get("_arg") {
                            if let Some(pdf_obj) =
                                r.pointee(arg_val, "RooSimultaneous proxy::_arg")?
                            {
                                let pdf_name = record_arg_name(pdf_obj, aux_consts);
                                channel_pdfs.push((ch_label, pdf_name));
                            }
                        }
                    }
                }
            }
        }
        return Ok(RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        });
    }

    // Handle RooGaussian and subclasses (e.g. Combine's SimpleGaussianConstraint).
    if cls == "RooGaussian" || o.is("RooGaussian") {
        return Ok(RooPdfDef::Gaussian {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            sigma: req_proxy_name(r, o, "sigma", aux_consts)?,
        });
    }

    // Handle RooPoisson and subclasses (e.g. Combine's SimplePoissonConstraint).
    if cls == "RooPoisson" || o.is("RooPoisson") {
        return Ok(RooPdfDef::Poisson {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            no_rounding: o.get_bool("_noRounding").unwrap_or(false),
            protect_negative: o.get_bool("_protectNegative").unwrap_or(false),
        });
    }

    // Handle RooRealSumPdf and any subclasses.
    if cls == "RooRealSumPdf" || o.is("RooRealSumPdf") {
        let funcs = proxy_list_names(r, o, "_funcList", aux_consts)?;
        let coeffs = proxy_list_names(r, o, "_coefList", aux_consts)?;
        checked_count_usize(
            funcs.len(),
            MAX_MORPH_PARAMS,
            None,
            "RooRealSumPdf::_funcList",
        )?;
        checked_count_usize(
            coeffs.len(),
            MAX_MORPH_PARAMS,
            None,
            "RooRealSumPdf::_coefList",
        )?;
        let extended = o.get_bool("_extended").unwrap_or(false);
        let do_floor = o.get_bool("_doFloor").unwrap_or(false);
        return Ok(RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            do_floor,
        });
    }

    match cls {
        "RooCBShape" => Ok(RooPdfDef::CrystalBall {
            x: req_proxy_name(r, o, "m", aux_consts)?,
            mean: req_proxy_name(r, o, "m0", aux_consts)?,
            sigma: req_proxy_name(r, o, "sigma", aux_consts)?,
            alpha: req_proxy_name(r, o, "alpha", aux_consts)?,
            n: req_proxy_name(r, o, "n", aux_consts)?,
        }),
        "RooDoubleCBFast" | "RooDoubleCB" => Ok(RooPdfDef::DoubleCrystalBall {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            sigma: req_proxy_name(r, o, "width", aux_consts)?,
            sigma_r: None,
            alpha_l: req_proxy_name(r, o, "alpha1", aux_consts)?,
            n_l: req_proxy_name(r, o, "n1", aux_consts)?,
            alpha_r: req_proxy_name(r, o, "alpha2", aux_consts)?,
            n_r: req_proxy_name(r, o, "n2", aux_consts)?,
        }),
        "RooCrystalBall" => {
            let x = req_proxy_name(r, o, "x_", aux_consts)?;
            let mean = req_proxy_name(r, o, "x0_", aux_consts)?;
            let sigma_l = req_proxy_name(r, o, "sigmaL_", aux_consts)?;
            let sigma_r_name = opt_proxy_name(r, o, "sigmaR_", aux_consts)?;
            let alpha_l = req_proxy_name(r, o, "alphaL_", aux_consts)?;
            let n_l = req_proxy_name(r, o, "nL_", aux_consts)?;
            let alpha_r = opt_proxy_name(r, o, "alphaR_", aux_consts)?;
            let n_r = opt_proxy_name(r, o, "nR_", aux_consts)?;
            match (alpha_r, n_r) {
                (Some(ar), Some(nr)) => {
                    let sigma_r = sigma_r_name.filter(|sr| sr != &sigma_l);
                    Ok(RooPdfDef::DoubleCrystalBall {
                        x,
                        mean,
                        sigma: sigma_l,
                        sigma_r,
                        alpha_l,
                        n_l,
                        alpha_r: ar,
                        n_r: nr,
                    })
                }
                _ => Ok(RooPdfDef::CrystalBall {
                    x,
                    mean,
                    sigma: sigma_l,
                    alpha: alpha_l,
                    n: n_l,
                }),
            }
        }
        "RooVoigtian" => Ok(RooPdfDef::Voigtian {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            width: req_proxy_name(r, o, "width", aux_consts)?,
            sigma: req_proxy_name(r, o, "sigma", aux_consts)?,
        }),
        "RooBreitWigner" => Ok(RooPdfDef::BreitWigner {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            width: req_proxy_name(r, o, "width", aux_consts)?,
        }),
        "RooLandau" => Ok(RooPdfDef::Landau {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            sigma: req_proxy_name(r, o, "sigma", aux_consts)?,
        }),
        "RooArgusBG" => Ok(RooPdfDef::Argus {
            x: req_proxy_name(r, o, "m", aux_consts)?,
            m0: req_proxy_name(r, o, "m0", aux_consts)?,
            c: req_proxy_name(r, o, "c", aux_consts)?,
            p: req_proxy_name(r, o, "p", aux_consts)?,
        }),
        "RooExponential" => Ok(RooPdfDef::Exponential {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            lambda: req_proxy_name(r, o, "c", aux_consts)?,
            negate: o.get_bool("_negateCoefficient").unwrap_or(false),
        }),
        "RooPower" => Ok(RooPdfDef::PowerLaw {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            exponent: req_proxy_name(r, o, "c", aux_consts)?,
        }),
        "RooBernstein" => {
            let x_obj = req_proxy_obj(r, o, "_x")?;
            let x = record_arg_name(x_obj, aux_consts);
            let coeffs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            let ref_range = extract_named_or_str(r, o, "_refRangeName")?.unwrap_or_default();
            let (xmin, xmax) = if !ref_range.is_empty() {
                if x_obj.class != "RooRealVar" {
                    return Err(format!(
                        "RooBernstein '{}': requested reference range '{ref_range}' cannot be resolved on non-RooRealVar observable '{x}'",
                        obj_name(o)
                    ));
                }
                match extract_named_range(r, x_obj, &ref_range)? {
                    Some((lo, hi)) => (Some(lo), Some(hi)),
                    None => {
                        return Err(format!(
                            "RooBernstein '{}': requested reference range '{ref_range}' not found on observable '{x}'",
                            obj_name(o)
                        ));
                    }
                }
            } else {
                (None, None)
            };
            Ok(RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin,
                xmax,
                squared: false,
                implicit_c0: false,
            })
        }
        "RooChebychev" => {
            let x_obj = req_proxy_obj(r, o, "_x")?;
            let x = record_arg_name(x_obj, aux_consts);
            let ref_range = extract_named_or_str(r, o, "_refRangeName")?.unwrap_or_default();
            if !ref_range.is_empty() {
                // Validate resolution first, then fail closed because range-restricted Chebyshev
                // polynomial scaling is not yet supported (`WS-13`).
                if x_obj.class != "RooRealVar"
                    || extract_named_range(r, x_obj, &ref_range)?.is_none()
                {
                    return Err(format!(
                        "RooChebychev '{}': requested reference range '{ref_range}' not found on observable '{x}'",
                        obj_name(o)
                    ));
                }
                return Err(format!(
                    "RooChebychev '{}': non-empty _refRangeName '{ref_range}' is not supported yet",
                    obj_name(o)
                ));
            }
            Ok(RooPdfDef::Chebychev {
                x,
                coeffs: proxy_list_names(r, o, "_coefList", aux_consts)?,
            })
        }
        "RooPolynomial" => Ok(RooPdfDef::Polynomial {
            x: req_proxy_name(r, o, "_x", aux_consts)?,
            coeffs: proxy_list_names(r, o, "_coefList", aux_consts)?,
            lowest_order: o.get_i64("_lowestOrder").unwrap_or(1) as i32,
        }),
        "RooGenericPdf" => {
            let formula = o.get_str("_formExpr").unwrap_or_default().to_string();
            let dependents = proxy_list_names(r, o, "_actualVars", aux_consts)?;
            Ok(RooPdfDef::GenericPdf {
                formula,
                dependents,
            })
        }
        "RooHistPdf" => {
            let observables = proxy_list_names(r, o, "_pdfObsList", aux_consts)?;
            let data_hist = match o.get("_dataHist") {
                Some(v) => match r.pointee(v, "RooHistPdf::_dataHist")? {
                    Some(dh) => {
                        aux_hists.push(dh);
                        obj_name(dh)
                    }
                    None => String::new(),
                },
                None => String::new(),
            };
            let interpolation_order = o.get_i64("_intOrder").unwrap_or(0) as i32;
            Ok(RooPdfDef::HistPdf {
                observables,
                data_hist,
                interpolation_order,
            })
        }
        "RooParametricShapeBinPdf" => {
            let pdf = req_proxy_name(r, o, "mypdf", aux_consts)?;
            let observable = req_proxy_name(r, o, "x", aux_consts)?;
            let x_bins = match o.get_i64("xBins") {
                Some(raw) if raw >= 0 => checked_count(
                    raw,
                    MAX_BINNING_BINS,
                    None,
                    "RooParametricShapeBinPdf::xBins",
                )?,
                _ => 0,
            };
            let bin_edges = match o.get("xArray") {
                Some(Value::Doubles(arr)) if x_bins > 0 && arr.len() > x_bins => {
                    arr[..=x_bins].to_vec()
                }
                _ => {
                    // Fallback to observable's own binning if xArray wasn't populated.
                    let x_obj = req_proxy_obj(r, o, "x")?;
                    if x_obj.class == "RooRealVar" {
                        extract_var(r, x_obj)?
                            .bins
                            .as_ref()
                            .map(RooBinning::checked_edges)
                            .transpose()?
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    }
                }
            };
            Ok(RooPdfDef::ParametricShapeBinPdf {
                pdf,
                observable,
                bin_edges,
            })
        }
        "RooAddPdf" => {
            let pdfs = proxy_list_names(r, o, "_pdfList", aux_consts)?;
            let coeffs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            let all_ext = o.get_bool("_allExtendable").unwrap_or(false);
            let have_last = o.get_bool("_haveLastCoef").unwrap_or(false);
            // Keep `_recursive` defaulting to `false` when absent for older ROOT schemas (WS-12).
            let recursive_flag = o.get_bool("_recursive").unwrap_or(false);
            // ROOT 6 also represents recursive fractions by synthesizing RooRecursiveFraction
            // objects in `_coefList` even when `_recursive` is false on disk.
            let has_rec_frac_obj = match o.get("_coefList") {
                Some(Value::Object(coll)) => collection_objects(r, coll)?
                    .iter()
                    .any(|c| c.class == "RooRecursiveFraction"),
                _ => false,
            };
            let recursive = recursive_flag || has_rec_frac_obj;
            let extended = all_ext
                || (!recursive && !pdfs.is_empty() && coeffs.len() == pdfs.len() && have_last);
            let ref_coef_range_name = extract_named_or_str(r, o, "_refCoefRangeName")?;
            Ok(RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended,
                ref_coef_range_name,
            })
        }
        "RooExtendPdf" => {
            let range_name = extract_named_or_str(r, o, "_rangeName")?;
            Ok(RooPdfDef::ExtendPdf {
                pdf: req_proxy_name(r, o, "_pdf", aux_consts)?,
                norm: req_proxy_name(r, o, "_n", aux_consts)?,
                range_name,
            })
        }
        "RooProdPdf" => {
            let pdfs = proxy_list_names(r, o, "_pdfList", aux_consts)?;
            let mut conditional_obs = Vec::new();
            let nset_objs: Vec<Option<&Object>> = match o.get("_pdfNSetList") {
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|v| r.pointee(v, "RooProdPdf::_pdfNSetList"))
                    .collect::<DecodeResult<_>>()?,
                Some(Value::Object(ll)) if ll.class == "RooLinkedList" => match ll.get("objects") {
                    Some(Value::Array(items)) => items
                        .iter()
                        .map(|v| r.pointee(v, "RooProdPdf::_pdfNSetList"))
                        .collect::<DecodeResult<_>>()?,
                    _ => Vec::new(),
                },
                _ => Vec::new(),
            };
            for (pdf_name, maybe_set) in pdfs.iter().zip(nset_objs.into_iter()) {
                if let Some(nset) = maybe_set {
                    let set_name = obj_name(nset);
                    let obs: Vec<String> = collection_objects(r, nset)?
                        .into_iter()
                        .map(|ob| record_arg_name(ob, aux_consts))
                        .collect();
                    if !obs.is_empty() {
                        // RooProdPdf stores normalization sets under name "nset" and conditioning
                        // sets (`Conditional(pdf, obs, depsAreCond=true)`) under "cset" (`WS-07`).
                        if set_name == "cset" || set_name.starts_with("cset") {
                            return Err(format!(
                                "RooProdPdf '{}': factor '{pdf_name}' uses conditional 'cset' ({obs:?}, depsAreCond=true), which is not supported yet (specify normalization set 'nset' / depsAreCond=false instead)",
                                obj_name(o)
                            ));
                        }
                        if !set_name.is_empty()
                            && set_name != "nset"
                            && !set_name.starts_with("nset")
                        {
                            return Err(format!(
                                "RooProdPdf '{}': factor '{pdf_name}' has unrecognized _pdfNSetList set name '{set_name}' (expected 'nset')",
                                obj_name(o)
                            ));
                        }
                        conditional_obs.push((pdf_name.clone(), obs));
                    }
                }
            }
            Ok(RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs,
            })
        }
        "RooMultiPdf" => {
            let cat = req_proxy_name(r, o, "x", aux_consts)?;
            let pdfs = proxy_list_names(r, o, "c", aux_consts)?;
            let correction = o.get_f64("cFactor").unwrap_or(0.5);
            let mut per_pdf_corrections = Vec::new();
            if let Some(Value::Object(corr_list)) = o.get("corr") {
                for item in collection_objects(r, corr_list)? {
                    if let Some(val) = item.get_f64("_value") {
                        per_pdf_corrections.push(val);
                    }
                }
            }
            Ok(RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            })
        }
        "RooBifurGauss" => Ok(RooPdfDef::BifurGauss {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            mean: req_proxy_name(r, o, "mean", aux_consts)?,
            sigma_l: req_proxy_name(r, o, "sigmaL", aux_consts)?,
            sigma_r: req_proxy_name(r, o, "sigmaR", aux_consts)?,
        }),
        "RooUniform" => {
            let mut observables = proxy_list_names(r, o, "x", aux_consts)?;
            if observables.is_empty() {
                if let Some(single) = opt_proxy_name(r, o, "x", aux_consts)? {
                    observables.push(single);
                }
            }
            checked_count_usize(observables.len(), MAX_MORPH_PARAMS, None, "RooUniform::x")?;
            Ok(RooPdfDef::Uniform { observables })
        }
        "RooGamma" => Ok(RooPdfDef::Gamma {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            gamma: req_proxy_name(r, o, "gamma", aux_consts)?,
            beta: req_proxy_name(r, o, "beta", aux_consts)?,
            mu: req_proxy_name(r, o, "mu", aux_consts)?,
        }),
        "RooParametricHist" => {
            let x_obj = req_proxy_obj(r, o, "x")?;
            let x = record_arg_name(x_obj, aux_consts);
            let pars = proxy_list_names(r, o, "pars", aux_consts)?;
            let n_bins_decl = match o.get_i64("N_bins") {
                Some(raw) if raw >= 0 => Some(checked_count(
                    raw,
                    MAX_BINNING_BINS,
                    None,
                    "RooParametricHist::N_bins",
                )?),
                Some(raw) => {
                    return Err(format!(
                        "RooParametricHist {} has negative N_bins {raw}",
                        obj_name(o)
                    ))
                }
                None => None,
            };
            checked_count_usize(
                pars.len(),
                MAX_BINNING_BINS,
                None,
                "RooParametricHist::pars",
            )?;

            let mut bin_edges = extract_f64_vec(
                o.get("bins"),
                MAX_BINNING_BINS + 1,
                "RooParametricHist::bins",
            )?;
            if bin_edges.len() < 2 {
                let widths = extract_f64_vec(
                    o.get("widths"),
                    MAX_BINNING_BINS,
                    "RooParametricHist::widths",
                )?;
                if !widths.is_empty() {
                    let lo = if x_obj.class == "RooRealVar" {
                        extract_var(r, x_obj).map(|v| v.min).unwrap_or(0.0)
                    } else {
                        0.0
                    };
                    let mut acc = lo;
                    bin_edges = Vec::with_capacity(widths.len() + 1);
                    bin_edges.push(acc);
                    for w in widths {
                        acc += w;
                        bin_edges.push(acc);
                    }
                } else if x_obj.class == "RooRealVar" {
                    bin_edges = extract_var(r, x_obj)?
                        .bins
                        .as_ref()
                        .map(RooBinning::checked_edges)
                        .transpose()?
                        .unwrap_or_default();
                }
            }
            if let Some(nb) = n_bins_decl {
                if nb > 0 && bin_edges.len() > nb + 1 {
                    bin_edges.truncate(nb + 1);
                }
            }

            let has_morphs = o.get_bool("_hasMorphs").unwrap_or(false);
            let smooth_region = o.get_f64("_smoothRegion").unwrap_or(1.0);
            let (morph_coeffs, morph_diffs, morph_sums) = if has_morphs {
                let coeffs = proxy_list_names(r, o, "_coeffList", aux_consts)?;
                checked_count_usize(
                    coeffs.len(),
                    MAX_MORPH_PARAMS,
                    None,
                    "RooParametricHist::_coeffList",
                )?;
                let diffs = extract_vec_vec_f64(
                    o.get("_diffs"),
                    MAX_BINNING_BINS,
                    MAX_MORPH_PARAMS,
                    "RooParametricHist::_diffs",
                )?;
                let sums = extract_vec_vec_f64(
                    o.get("_sums"),
                    MAX_BINNING_BINS,
                    MAX_MORPH_PARAMS,
                    "RooParametricHist::_sums",
                )?;
                (coeffs, diffs, sums)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };

            Ok(RooPdfDef::ParametricHist {
                x,
                pars,
                bin_edges,
                morph_coeffs,
                smooth_region,
                morph_diffs,
                morph_sums,
            })
        }
        "RooFFTConvPdf" => {
            let x_obj = match opt_proxy_obj(r, o, "_x")? {
                Some(obj) => obj,
                None => req_proxy_obj(r, o, "_xprime")?,
            };
            let x = record_arg_name(x_obj, aux_consts);
            let pdf1 = req_proxy_name(r, o, "_pdf1", aux_consts)?;
            let pdf2 = req_proxy_name(r, o, "_pdf2", aux_consts)?;
            let buffer_fraction = o
                .get_f64("_bufFrac")
                .unwrap_or(crate::pdfs::DEFAULT_BUFFER_FRACTION);
            if !buffer_fraction.is_finite()
                || !(0.0..=crate::pdfs::MAX_BUFFER_FRACTION).contains(&buffer_fraction)
            {
                return Err(format!(
                    "RooFFTConvPdf {}: invalid _bufFrac {buffer_fraction}",
                    obj_name(o)
                ));
            }
            let buffer_strategy = o.get_i64("_bufStrat").unwrap_or(0) as i32;
            let shift1 = o.get_f64("_shift1").unwrap_or(0.0);
            // RooFit's RooFFTConvPdf constructor initializes `_shift2 = 0.5 * (x.min + x.max)`
            // to compensate for scanning `pdf2` on `[a_buf, b_buf]` centered at `x_mid` instead of
            // around 0. Convert ROOT's stored `_shift2` to a pure shift relative to zero:
            //   effective_shift2 = 2 * (_shift2_root - x_mid),
            // which is identically 0.0 for default RooFFTConvPdf instances and matches
            // `RooFFTConvPdf::setShift(s1, s2)` when overridden.
            let raw_shift2 = o.get_f64("_shift2");
            let shift2 = match raw_shift2 {
                None => 0.0,
                Some(s2_root) => {
                    if !s2_root.is_finite() {
                        s2_root
                    } else if x_obj.class == "RooRealVar" {
                        if let Ok(xv) = extract_var(r, x_obj) {
                            if xv.min.is_finite()
                                && xv.max.is_finite()
                                && xv.min > -1e29
                                && xv.max < 1e29
                            {
                                let x_mid = 0.5 * (xv.min + xv.max);
                                let eff = 2.0 * (s2_root - x_mid);
                                if eff.abs() < 1e-12 * x_mid.abs().max(1.0) {
                                    0.0
                                } else {
                                    eff
                                }
                            } else {
                                s2_root
                            }
                        } else {
                            s2_root
                        }
                    } else {
                        s2_root
                    }
                }
            };
            if !shift1.is_finite() || !shift2.is_finite() {
                return Err(format!(
                    "RooFFTConvPdf {}: non-finite shifts ({shift1}, {shift2})",
                    obj_name(o)
                ));
            }
            let cache_obs = proxy_list_names(r, o, "_cacheObs", aux_consts)?;
            checked_count_usize(
                cache_obs.len(),
                MAX_MORPH_PARAMS,
                None,
                "RooFFTConvPdf::_cacheObs",
            )?;
            let n_bins = if let Some(raw) = o.get_i64("_nBins") {
                Some(checked_count(
                    raw,
                    MAX_FFT_BINS,
                    None,
                    "RooFFTConvPdf::_nBins",
                )?)
            } else if x_obj.class == "RooRealVar" {
                extract_named_binning_nbins(
                    r,
                    x_obj,
                    "cache",
                    MAX_FFT_BINS,
                    "RooFFTConvPdf::cache_binning",
                )?
            } else {
                None
            };
            Ok(RooPdfDef::FftConv {
                x,
                pdf1,
                pdf2,
                buffer_fraction,
                buffer_strategy,
                n_bins,
                shift1,
                shift2,
                cache_obs,
            })
        }
        "FastVerticalInterpHistPdf2D" => {
            let x = req_proxy_name(r, o, "_x", aux_consts)?;
            let y = req_proxy_name(r, o, "_y", aux_consts)?;
            let coefs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            let funcs = proxy_list_names(r, o, "_funcList", aux_consts)?;
            checked_count_usize(
                coefs.len(),
                MAX_MORPH_PARAMS,
                None,
                "FastVerticalInterpHistPdf2D::_coefList",
            )?;
            let max_funcs = MAX_MORPH_PARAMS.saturating_mul(2).saturating_add(1);
            checked_count_usize(
                funcs.len(),
                max_funcs,
                None,
                "FastVerticalInterpHistPdf2D::_funcList",
            )?;
            let expected_funcs = coefs
                .len()
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    format!(
                        "FastVerticalInterpHistPdf2D {}: _funcList count overflow",
                        obj_name(o)
                    )
                })?;
            if funcs.len() != expected_funcs {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D {}: _funcList length ({}) != 1 + 2 * _coefList length ({})",
                    obj_name(o),
                    funcs.len(),
                    expected_funcs
                ));
            }
            let smooth_region = o.get_f64("_smoothRegion").unwrap_or(1.0);
            if !smooth_region.is_finite() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D {}: non-finite _smoothRegion {smooth_region}",
                    obj_name(o)
                ));
            }
            let smooth_algo = o.get_i64("_smoothAlgo").unwrap_or(1) as i32;
            let conditional = o.get_bool("_conditional").unwrap_or(false);
            Ok(RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs,
                smooth_region,
                smooth_algo,
                conditional,
                inline_x_edges: Vec::new(),
                inline_y_edges: Vec::new(),
                inline_nominal: Vec::new(),
                inline_morph_diffs: Vec::new(),
                inline_morph_sums: Vec::new(),
            })
        }
        "FastVerticalInterpHistPdf2D2" => {
            let x = req_proxy_name(r, o, "_x", aux_consts)?;
            let y = req_proxy_name(r, o, "_y", aux_consts)?;
            let coefs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            checked_count_usize(
                coefs.len(),
                MAX_MORPH_PARAMS,
                None,
                "FastVerticalInterpHistPdf2D2::_coefList",
            )?;
            let smooth_region = o.get_f64("_smoothRegion").unwrap_or(1.0);
            if !smooth_region.is_finite() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D2 {}: non-finite _smoothRegion {smooth_region}",
                    obj_name(o)
                ));
            }
            let smooth_algo = o.get_i64("_smoothAlgo").unwrap_or(1) as i32;
            let conditional = o.get_bool("_conditional").unwrap_or(false);
            let (inline_x_edges, inline_y_edges, inline_nominal) = extract_fast_histo_2d(
                r,
                o.get("_cacheNominal"),
                "FastVerticalInterpHistPdf2D2::_cacheNominal",
            )?;
            let (inline_morph_diffs, inline_morph_sums) =
                extract_fast_morphs(r, o.get("_morphs"), "FastVerticalInterpHistPdf2D2::_morphs")?;
            if inline_morph_diffs.len() != coefs.len() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2D2 {}: _morphs length ({}) != _coefList length ({})",
                    obj_name(o),
                    inline_morph_diffs.len(),
                    coefs.len()
                ));
            }
            Ok(RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs: Vec::new(),
                smooth_region,
                smooth_algo,
                conditional,
                inline_x_edges,
                inline_y_edges,
                inline_nominal,
                inline_morph_diffs,
                inline_morph_sums,
            })
        }
        "RooModZPdf" => {
            let x_obj = req_proxy_obj(r, o, "x")?;
            let x = record_arg_name(x_obj, aux_consts);
            let a = req_proxy_name(r, o, "a", aux_consts)?;
            let b = opt_proxy_name(r, o, "b", aux_consts)?;
            let c = opt_proxy_name(r, o, "c", aux_consts)?;
            let m = opt_proxy_name(r, o, "m", aux_consts)?;
            let w = opt_proxy_name(r, o, "w", aux_consts)?;
            let bern_coeffs = proxy_list_names(r, o, "bernCoef", aux_consts)?;
            checked_count_usize(
                bern_coeffs.len(),
                MAX_MORPH_PARAMS,
                None,
                "RooModZPdf::bernCoef",
            )?;
            let (xmin, xmax) = if x_obj.class == "RooRealVar" {
                let var = extract_var(r, x_obj)?;
                (Some(var.min), Some(var.max))
            } else {
                (None, None)
            };
            Ok(RooPdfDef::ModZ {
                x,
                a,
                b,
                c,
                m,
                w,
                bern_coeffs,
                xmin,
                xmax,
            })
        }
        "RooSumTwoExpPdf" => {
            let x = req_proxy_name(r, o, "x", aux_consts)?;
            let a1 = req_proxy_name(r, o, "a1", aux_consts)?;
            let a2 = req_proxy_name(r, o, "a2", aux_consts)?;
            let f = req_proxy_name(r, o, "f", aux_consts)?;
            let m = opt_proxy_name(r, o, "m", aux_consts)?;
            let offset = o.get_bool("offset").unwrap_or(true);
            Ok(RooPdfDef::SumTwoExp {
                x,
                a1,
                a2,
                f,
                m,
                offset,
            })
        }
        "RooLognormal" => {
            let x = req_proxy_name(r, o, "x", aux_consts)?;
            let m0 = req_proxy_name(r, o, "m0", aux_consts)?;
            let k = req_proxy_name(r, o, "k", aux_consts)?;
            let use_standard_parametrization =
                o.get_bool("_useStandardParametrization").unwrap_or(false);
            Ok(RooPdfDef::Lognormal {
                x,
                m0,
                k,
                use_standard_parametrization,
            })
        }
        "RooNovosibirsk" => Ok(RooPdfDef::Novosibirsk {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            peak: req_proxy_name(r, o, "peak", aux_consts)?,
            width: req_proxy_name(r, o, "width", aux_consts)?,
            tail: req_proxy_name(r, o, "tail", aux_consts)?,
        }),
        "RooJohnson" => {
            let x = req_proxy_name(r, o, "_mass", aux_consts)?;
            let mu = req_proxy_name(r, o, "_mu", aux_consts)?;
            let lambda = req_proxy_name(r, o, "_lambda", aux_consts)?;
            let gamma = req_proxy_name(r, o, "_gamma", aux_consts)?;
            let delta = req_proxy_name(r, o, "_delta", aux_consts)?;
            let mass_threshold = o
                .get_f64("_massThreshold")
                .filter(|v| v.is_finite() && *v > -1e200);
            Ok(RooPdfDef::Johnson {
                x,
                mu,
                lambda,
                gamma,
                delta,
                mass_threshold,
            })
        }
        "RooExpPdf" => {
            let x = req_proxy_name(r, o, "x", aux_consts)?;
            let a1 = req_proxy_name(r, o, "a1", aux_consts)?;
            let m = opt_proxy_name(r, o, "m", aux_consts)?;
            let offset = o.get_bool("offset").unwrap_or(true);
            Ok(RooPdfDef::ExpPdf { x, a1, m, offset })
        }
        "RooPowerLawPdf" => {
            let x = req_proxy_name(r, o, "x", aux_consts)?;
            let exponent = req_proxy_name(r, o, "a1", aux_consts)?;
            let m = opt_proxy_name(r, o, "m", aux_consts)?;
            let offset = o.get_bool("offset").unwrap_or(true);
            Ok(RooPdfDef::PowerLawPdf {
                x,
                exponent,
                m,
                offset,
            })
        }
        "RooPowerLaw" => Ok(RooPdfDef::PowerLaw {
            x: req_proxy_name(r, o, "x", aux_consts)?,
            exponent: req_proxy_name(r, o, "c", aux_consts)?,
        }),
        "FastVerticalInterpHistPdf2" => {
            let x = req_proxy_name(r, o, "_x", aux_consts)?;
            let coefs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            checked_count_usize(
                coefs.len(),
                MAX_MORPH_PARAMS,
                None,
                "FastVerticalInterpHistPdf2::_coefList",
            )?;
            let smooth_region = o.get_f64("_smoothRegion").unwrap_or(1.0);
            if !smooth_region.is_finite() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2 {}: non-finite _smoothRegion {smooth_region}",
                    obj_name(o)
                ));
            }
            let smooth_algo = o.get_i64("_smoothAlgo").unwrap_or(1) as i32;
            let nom = extract_fast_histo(
                r,
                o.get("_cacheNominal"),
                "FastVerticalInterpHistPdf2::_cacheNominal",
            )?;
            if nom.values.is_empty() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2 {}: empty _cacheNominal",
                    obj_name(o)
                ));
            }
            let (inline_morph_diffs, inline_morph_sums) =
                extract_fast_morphs(r, o.get("_morphs"), "FastVerticalInterpHistPdf2::_morphs")?;
            if inline_morph_diffs.len() != coefs.len() {
                return Err(format!(
                    "FastVerticalInterpHistPdf2 {}: _morphs length ({}) != _coefList length ({})",
                    obj_name(o),
                    inline_morph_diffs.len(),
                    coefs.len()
                ));
            }
            *active_bins_out = nom.active_bins;
            Ok(RooPdfDef::FastVerticalInterpHistPdf {
                x,
                coefs,
                funcs: Vec::new(),
                smooth_region,
                smooth_algo,
                inline_edges: nom.bin_edges,
                inline_nominal: nom.values,
                inline_morph_diffs,
                inline_morph_sums,
            })
        }
        "FastVerticalInterpHistPdf" | "VerticalInterpHistPdf" => {
            let x = req_proxy_name(r, o, "_x", aux_consts)?;
            let coefs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            let funcs = proxy_list_names(r, o, "_funcList", aux_consts)?;
            checked_count_usize(
                coefs.len(),
                MAX_MORPH_PARAMS,
                None,
                "FastVerticalInterpHistPdf::_coefList",
            )?;
            let expected_funcs = coefs
                .len()
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| format!("{cls} {}: _funcList count overflow", obj_name(o)))?;
            if funcs.len() != expected_funcs {
                return Err(format!(
                    "{cls} {}: _funcList length ({}) != 1 + 2 * _coefList length ({expected_funcs})",
                    obj_name(o),
                    funcs.len()
                ));
            }
            let smooth_region = o.get_f64("_smoothRegion").unwrap_or(1.0);
            if !smooth_region.is_finite() {
                return Err(format!(
                    "{cls} {}: non-finite _smoothRegion {smooth_region}",
                    obj_name(o)
                ));
            }
            let smooth_algo = o.get_i64("_smoothAlgo").unwrap_or(1) as i32;
            Ok(RooPdfDef::FastVerticalInterpHistPdf {
                x,
                coefs,
                funcs,
                smooth_region,
                smooth_algo,
                inline_edges: Vec::new(),
                inline_nominal: Vec::new(),
                inline_morph_diffs: Vec::new(),
                inline_morph_sums: Vec::new(),
            })
        }
        "VerticalInterpPdf" => {
            let funcs = proxy_list_names(r, o, "_funcList", aux_consts)?;
            let coefs = proxy_list_names(r, o, "_coefList", aux_consts)?;
            checked_count_usize(
                coefs.len(),
                MAX_MORPH_PARAMS,
                None,
                "VerticalInterpPdf::_coefList",
            )?;
            let expected_funcs = coefs
                .len()
                .checked_mul(2)
                .and_then(|v| v.checked_add(1))
                .ok_or_else(|| {
                    format!(
                        "VerticalInterpPdf {}: _funcList count overflow",
                        obj_name(o)
                    )
                })?;
            if funcs.len() != expected_funcs {
                return Err(format!(
                    "VerticalInterpPdf {}: _funcList length ({}) != 1 + 2 * _coefList length ({expected_funcs})",
                    obj_name(o),
                    funcs.len()
                ));
            }
            let quadratic_region = o.get_f64("_quadraticRegion").unwrap_or(0.0);
            let quadratic_algo = o.get_i64("_quadraticAlgo").unwrap_or(0) as i32;
            let pdf_floor = o.get_f64("_pdfFloorVal").unwrap_or(1e-15);
            let integral_floor = o.get_f64("_integralFloorVal").unwrap_or(1e-10);
            Ok(RooPdfDef::VerticalInterpPdf {
                funcs,
                coefs,
                quadratic_region,
                quadratic_algo,
                pdf_floor,
                integral_floor,
            })
        }
        "RooMultiVarGaussian" => {
            let x = proxy_list_names(r, o, "_x", aux_consts)?;
            let mu = proxy_list_names(r, o, "_mu", aux_consts)?;
            let d = x.len();
            if d == 0 || mu.len() != d {
                return Err(format!(
                    "RooMultiVarGaussian {}: _x len ({d}) != _mu len ({}) or empty",
                    obj_name(o),
                    mu.len()
                ));
            }
            let cov = extract_matrix_sym_f64(r, o.get("_cov"), d, "RooMultiVarGaussian::_cov")?;
            let precision =
                extract_matrix_sym_f64(r, o.get("_covI"), d, "RooMultiVarGaussian::_covI")?;
            if cov.is_empty() && precision.is_empty() {
                return Err(format!(
                    "RooMultiVarGaussian {}: missing both _cov and _covI matrices",
                    obj_name(o)
                ));
            }
            Ok(RooPdfDef::MultiVarGaussian {
                x,
                mu,
                cov,
                precision,
            })
        }
        _ => {
            let servers = extract_server_names(r, o, aux_consts)?;
            Ok(RooPdfDef::Unsupported {
                class_name: o.class.to_string(),
                servers,
            })
        }
    }
}

fn extract_func<'r>(
    r: &'r Reader,
    o: &'r Object,
    aux_consts: &mut Vec<(String, f64)>,
    aux_hists: &mut Vec<&'r Object>,
    active_bins_out: &mut Option<usize>,
) -> DecodeResult<RooFuncDef> {
    match o.class.as_str() {
        "RooConstVar" => Ok(RooFuncDef::Const(req_f64(o, "_value")?)),
        "RooFormulaVar" => {
            let expression = o.get_str("_formExpr").unwrap_or_default().to_string();
            let dependents = proxy_list_names(r, o, "_actualVars", aux_consts)?;
            Ok(RooFuncDef::Formula {
                expression,
                dependents,
            })
        }
        "RooProduct" => {
            let mut factors = proxy_list_names(r, o, "_compRSet", aux_consts)?;
            if o.get("_compCSet").is_some() {
                factors.extend(proxy_list_names(r, o, "_compCSet", aux_consts)?);
            }
            Ok(RooFuncDef::Product(factors))
        }
        "RooAddition" => {
            let terms = proxy_list_names(r, o, "_set", aux_consts)?;
            Ok(RooFuncDef::Addition(terms))
        }
        "RooLinearVar" => Ok(RooFuncDef::LinearVar {
            var: req_proxy_name(r, o, "_var", aux_consts)?,
            slope: req_proxy_name(r, o, "_slope", aux_consts)?,
            offset: req_proxy_name(r, o, "_offset", aux_consts)?,
        }),
        "RooRecursiveFraction" => {
            let items = proxy_list_names(r, o, "_list", aux_consts)?;
            Ok(RooFuncDef::RecursiveFraction(items))
        }
        "ProcessNormalization" => {
            let pname = obj_name(o);
            let nominal = req_f64(o, "nominalValue_")?;
            let sym_thetas = proxy_list_names(r, o, "thetaList_", aux_consts)?;
            let log_kappas = match o.get("logKappa_") {
                Some(Value::Doubles(v)) => v.clone(),
                None | Some(Value::Null) => Vec::new(),
                Some(other) => {
                    return Err(format!(
                        "ProcessNormalization '{pname}': logKappa_ expected doubles, got {}",
                        other.kind_name()
                    ))
                }
            };
            if sym_thetas.len() != log_kappas.len() {
                return Err(format!(
                    "ProcessNormalization '{pname}': thetaList_ length ({}) != logKappa_ length ({})",
                    sym_thetas.len(),
                    log_kappas.len()
                ));
            }
            let sym_log_kappas = sym_thetas.into_iter().zip(log_kappas).collect();

            let asym_thetas = proxy_list_names(r, o, "asymmThetaList_", aux_consts)?;
            let mut asym_pairs = Vec::new();
            match o.get("logAsymmKappa_") {
                Some(Value::Array(items)) => {
                    for (i, p) in items.iter().enumerate() {
                        let Value::Object(pair) = p else {
                            return Err(format!(
                                "ProcessNormalization '{pname}': logAsymmKappa_[{i}] expected pair object, got {}",
                                p.kind_name()
                            ));
                        };
                        let lo = req_f64(pair, "first")?;
                        let hi = req_f64(pair, "second")?;
                        asym_pairs.push((lo, hi));
                    }
                }
                None | Some(Value::Null) => {}
                Some(other) => {
                    return Err(format!(
                        "ProcessNormalization '{pname}': logAsymmKappa_ expected array, got {}",
                        other.kind_name()
                    ));
                }
            }
            if asym_thetas.len() != asym_pairs.len() {
                return Err(format!(
                    "ProcessNormalization '{pname}': asymmThetaList_ length ({}) != logAsymmKappa_ length ({})",
                    asym_thetas.len(),
                    asym_pairs.len()
                ));
            }
            let asym_log_kappas = asym_thetas
                .into_iter()
                .zip(asym_pairs)
                .map(|(t, (lo, hi))| (t, lo, hi))
                .collect();

            let other_factors = proxy_list_names(r, o, "otherFactorList_", aux_consts)?;
            Ok(RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            })
        }
        "AsymPow" => Ok(RooFuncDef::AsymPow {
            kappa_low: req_proxy_name(r, o, "kappaLow_", aux_consts)?,
            kappa_high: req_proxy_name(r, o, "kappaHigh_", aux_consts)?,
            theta: req_proxy_name(r, o, "theta_", aux_consts)?,
        }),
        "RooSpline1D" => {
            let x = req_proxy_name(r, o, "xvar_", aux_consts)?;
            let xs = extract_f64_vec(o.get("x_"), MAX_SPLINE_KNOTS, "RooSpline1D::x_")?;
            let ys = extract_f64_vec(o.get("y_"), MAX_SPLINE_KNOTS, "RooSpline1D::y_")?;
            if xs.len() != ys.len() {
                return Err(format!(
                    "RooSpline1D {}: x_ length ({}) != y_ length ({})",
                    obj_name(o),
                    xs.len(),
                    ys.len()
                ));
            }
            let interp_type = o
                .get_str("type_")
                .filter(|s| !s.is_empty())
                .unwrap_or("CSPLINE")
                .to_string();
            Ok(RooFuncDef::Spline1D {
                x,
                xs,
                ys,
                interp_type,
            })
        }
        "RooHistFunc" => {
            let mut observables = proxy_list_names(r, o, "_depList", aux_consts)?;
            if observables.is_empty() {
                observables = proxy_list_names(r, o, "_histObsList", aux_consts)?;
            }
            let data_hist = match o.get("_dataHist") {
                Some(v) => match r.pointee(v, "RooHistFunc::_dataHist")? {
                    Some(dh) => {
                        aux_hists.push(dh);
                        obj_name(dh)
                    }
                    None => String::new(),
                },
                None => String::new(),
            };
            let interpolation_order = o.get_i64("_intOrder").unwrap_or(0) as i32;
            let cdf_boundaries = o.get_bool("_cdfBoundaries").unwrap_or(false);
            Ok(RooFuncDef::HistFunc {
                observables,
                data_hist,
                interpolation_order,
                cdf_boundaries,
            })
        }
        "CMSHistFunc" => {
            let (def, ab) = extract_cms_hist_func(r, o, aux_consts)?;
            *active_bins_out = ab;
            Ok(def)
        }
        "CMSHistSum" => {
            let (def, ab) = extract_cms_hist_sum(r, o, aux_consts)?;
            *active_bins_out = ab;
            Ok(def)
        }
        "CMSHistFuncWrapper" => {
            let x = req_proxy_name(r, o, "x_", aux_consts)?;
            let func = req_proxy_name(r, o, "func_", aux_consts)?;
            let err = req_proxy_name(r, o, "err_", aux_consts)?;
            let idx_raw = o.get_i64("idx_").unwrap_or(0);
            let idx = checked_count(idx_raw, MAX_MORPH_PARAMS, None, "CMSHistFuncWrapper::idx_")?;
            Ok(RooFuncDef::CmsHistFuncWrapper { x, func, err, idx })
        }
        "CMSHistErrorPropagator" => {
            let x = req_proxy_name(r, o, "x_", aux_consts)?;
            let funcs = proxy_list_names(r, o, "funcs_", aux_consts)?;
            let coeffs = proxy_list_names(r, o, "coeffs_", aux_consts)?;
            let binpars = proxy_list_names(r, o, "binpars_", aux_consts)?;
            checked_count_usize(
                funcs.len(),
                MAX_MORPH_PARAMS,
                None,
                "CMSHistErrorPropagator::funcs_",
            )?;
            checked_count_usize(
                coeffs.len(),
                MAX_MORPH_PARAMS,
                None,
                "CMSHistErrorPropagator::coeffs_",
            )?;
            checked_count_usize(
                binpars.len(),
                MAX_BINNING_BINS,
                None,
                "CMSHistErrorPropagator::binpars_",
            )?;
            let bintypes = extract_vec_vec_u32(
                o.get("bintypes_"),
                MAX_BINNING_BINS,
                MAX_MORPH_PARAMS,
                "CMSHistErrorPropagator::bintypes_",
            )?;
            Ok(RooFuncDef::CmsHistErrorPropagator {
                x,
                funcs,
                coeffs,
                binpars,
                bintypes,
            })
        }
        _ => {
            let servers = extract_server_names(r, o, aux_consts)?;
            Ok(RooFuncDef::Unsupported {
                class_name: o.class.to_string(),
                servers,
            })
        }
    }
}

/// Decoded CMS Combine `FastTemplate` retaining full bin length with inactive bins zeroed.
struct DecodedFastTemplate {
    values: Vec<f64>,
    active_bins: Option<usize>,
}

/// Decoded CMS Combine `FastHisto` (inherits `FastTemplate`).
struct DecodedFastHisto {
    values: Vec<f64>,
    bin_edges: Vec<f64>,
    bin_widths: Vec<f64>,
    active_bins: Option<usize>,
}

fn extract_fast_template_with_active(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<DecodedFastTemplate> {
    let Some(v) = val else {
        return Ok(DecodedFastTemplate {
            values: Vec::new(),
            active_bins: None,
        });
    };
    let Some(obj) = r.pointee(v, context)? else {
        return Ok(DecodedFastTemplate {
            values: Vec::new(),
            active_bins: None,
        });
    };
    let mut vals = extract_f64_vec(obj.get("values_"), MAX_BINNING_BINS, context)?;
    let mut active_bins = None;
    if let Some(sz) = obj.get_i64("size_") {
        let n = checked_count(sz, MAX_BINNING_BINS, None, context)?;
        if n < vals.len() {
            // Preserve the full bin vector length matching `binEdges_.len() - 1` so padded
            // `text2workspace.py` channels (`setActiveBins(n)`) keep their true edges, while
            // zeroing inactive trailing bins (`idx >= size_`) to match Combine's `activebinsonly`.
            vals[n..].fill(0.0);
            active_bins = Some(n);
        }
    }
    Ok(DecodedFastTemplate {
        values: vals,
        active_bins,
    })
}

fn extract_fast_template(r: &Reader, val: Option<&Value>, context: &str) -> DecodeResult<Vec<f64>> {
    Ok(extract_fast_template_with_active(r, val, context)?.values)
}

fn extract_fast_histo(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<DecodedFastHisto> {
    let Some(v) = val else {
        return Ok(DecodedFastHisto {
            values: Vec::new(),
            bin_edges: Vec::new(),
            bin_widths: Vec::new(),
            active_bins: None,
        });
    };
    let Some(obj) = r.pointee(v, context)? else {
        return Ok(DecodedFastHisto {
            values: Vec::new(),
            bin_edges: Vec::new(),
            bin_widths: Vec::new(),
            active_bins: None,
        });
    };
    let tpl = extract_fast_template_with_active(r, Some(v), context)?;
    let bin_edges = extract_f64_vec(obj.get("binEdges_"), MAX_BINNING_BINS + 1, context)?;
    let mut bin_widths = extract_f64_vec(obj.get("binWidths_"), MAX_BINNING_BINS, context)?;
    if bin_widths.is_empty() && bin_edges.len() >= 2 {
        bin_widths = bin_edges.windows(2).map(|w| w[1] - w[0]).collect();
    }
    Ok(DecodedFastHisto {
        values: tpl.values,
        bin_edges,
        bin_widths,
        active_bins: tpl.active_bins,
    })
}

fn extract_fast_histo_2d(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let Some(v) = val else {
        return Err(format!("{context}: missing FastHisto2D"));
    };
    let Some(obj) = r.pointee(v, context)? else {
        return Err(format!("{context}: null FastHisto2D"));
    };
    let nx_decl = obj.get_i64("binX_");
    let ny_decl = obj.get_i64("binY_");
    let x_edges = extract_f64_vec(obj.get("binEdgesX_"), MAX_BINNING_BINS + 1, context)?;
    let y_edges = extract_f64_vec(obj.get("binEdgesY_"), MAX_BINNING_BINS + 1, context)?;
    let nx = match nx_decl {
        Some(raw) => checked_count(raw, MAX_BINNING_BINS, None, context)?,
        None => x_edges.len().saturating_sub(1),
    };
    let ny = match ny_decl {
        Some(raw) => checked_count(raw, MAX_BINNING_BINS, None, context)?,
        None => y_edges.len().saturating_sub(1),
    };
    let n_bins = nx
        .checked_mul(ny)
        .ok_or_else(|| format!("{context}: 2D bin count overflow ({nx} * {ny})"))?;
    checked_count_usize(n_bins, MAX_2D_TEMPLATE_BINS, None, context)?;
    let values = extract_fast_template(r, Some(v), context)?;
    checked_count_usize(values.len(), MAX_2D_TEMPLATE_BINS, None, context)?;
    if n_bins > 0 && values.len() != n_bins {
        return Err(format!(
            "{context}: values length ({}) != binX*binY ({nx}*{ny} = {n_bins})",
            values.len()
        ));
    }
    Ok((x_edges, y_edges, values))
}

type FastMorphDiffSum = (Vec<Vec<f64>>, Vec<Vec<f64>>);

fn extract_fast_morphs(
    r: &Reader,
    val: Option<&Value>,
    context: &str,
) -> DecodeResult<FastMorphDiffSum> {
    let Some(v) = val else {
        return Ok((Vec::new(), Vec::new()));
    };
    let Value::Array(items) = v else {
        return Ok((Vec::new(), Vec::new()));
    };
    checked_count_usize(items.len(), MAX_MORPH_PARAMS, None, context)?;
    let mut diffs = Vec::with_capacity(items.len());
    let mut sums = Vec::with_capacity(items.len());
    for item in items {
        let Some(m_obj) = r.pointee(item, context)? else {
            return Err(format!("{context}: null Morph element"));
        };
        let d = extract_fast_template(r, m_obj.get("diff"), context)?;
        let s = extract_fast_template(r, m_obj.get("sum"), context)?;
        checked_count_usize(d.len(), MAX_2D_TEMPLATE_BINS, None, context)?;
        checked_count_usize(s.len(), MAX_2D_TEMPLATE_BINS, None, context)?;
        diffs.push(d);
        sums.push(s);
    }
    Ok((diffs, sums))
}

fn apply_cms_rebin(
    raw: &[f64],
    raw_widths: &[f64],
    rebin_scheme: &[u32],
    rebin_widths: &[f64],
) -> DecodeResult<Vec<f64>> {
    let n_reb = rebin_widths.len();
    let mut out = vec![0.0_f64; n_reb];
    for (i, &dst_u32) in rebin_scheme.iter().enumerate() {
        let dst = dst_u32 as usize;
        if dst >= n_reb {
            return Err(format!(
                "CMSHistFunc::rebin_scheme_ index {dst} out of range (rebinned bins = {n_reb})"
            ));
        }
        let val = raw.get(i).copied().unwrap_or(0.0);
        let rw = raw_widths.get(i).copied().unwrap_or(1.0);
        out[dst] += val * rw;
    }
    for (o, &w) in out.iter_mut().zip(rebin_widths.iter()) {
        if w > 0.0 {
            *o /= w;
        }
    }
    Ok(out)
}

fn extract_cms_hist_func(
    r: &Reader,
    o: &Object,
    aux_consts: &mut Vec<(String, f64)>,
) -> DecodeResult<(RooFuncDef, Option<usize>)> {
    let fname = obj_name(o);
    let x_obj = req_proxy_obj(r, o, "x_")?;
    let x = record_arg_name(x_obj, aux_consts);

    let hmorphs = proxy_list_names(r, o, "hmorphs_", aux_consts)?;
    let hpoints_nested: Vec<Vec<f64>> = match o.get("hpoints_") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Doubles(v)) if !v.is_empty() => vec![v.clone()],
        Some(Value::Array(items)) => {
            if items
                .first()
                .is_some_and(|v| matches!(v, Value::Float(_) | Value::Int(_) | Value::UInt(_)))
            {
                vec![extract_f64_vec(
                    o.get("hpoints_"),
                    MAX_MORPH_PARAMS,
                    "CMSHistFunc::hpoints_",
                )?]
            } else {
                extract_vec_vec_f64(
                    o.get("hpoints_"),
                    MAX_MORPH_PARAMS,
                    MAX_MORPH_PARAMS,
                    "CMSHistFunc::hpoints_",
                )?
            }
        }
        Some(other) => {
            return Err(format!(
                "CMSHistFunc '{fname}': unexpected hpoints_ type {}",
                other.kind_name()
            ));
        }
    };
    let active_hpoints: Vec<Vec<f64>> = hpoints_nested
        .into_iter()
        .filter(|v| !v.is_empty())
        .collect();
    let is_hmorph = !hmorphs.is_empty() || active_hpoints.iter().any(|v| v.len() > 1);
    if is_hmorph && (hmorphs.len() != 1 || active_hpoints.len() != 1 || active_hpoints[0].len() < 2)
    {
        return Err(format!(
            "CMSHistFunc '{fname}': only 1D horizontal morphing (1 hmorph parameter, >= 2 hpoints) is supported (got hmorphs_={hmorphs:?}, hpoints_={active_hpoints:?})"
        ));
    }

    let vmorphs = proxy_list_names(r, o, "vmorphs_", aux_consts)?;
    checked_count_usize(
        vmorphs.len(),
        MAX_MORPH_PARAMS,
        None,
        "CMSHistFunc::vmorphs_",
    )?;

    let cache = extract_fast_histo(r, o.get("cache_"), "CMSHistFunc::cache_")?;
    let rebin_cache = extract_fast_histo(r, o.get("rebin_cache_"), "CMSHistFunc::rebin_cache_")?;
    let mut bin_errors = extract_fast_template(r, o.get("binerrors_"), "CMSHistFunc::binerrors_")?;

    let mut storage: Vec<Vec<f64>> = Vec::new();
    let mut storage_active_bins: Option<usize> = None;
    if let Some(Value::Array(items)) = o.get("storage_") {
        checked_count_usize(
            items.len(),
            MAX_MORPH_PARAMS.saturating_mul(4).saturating_add(1),
            None,
            "CMSHistFunc::storage_",
        )?;
        storage.reserve(items.len());
        for item in items {
            let tpl = extract_fast_template_with_active(r, Some(item), "CMSHistFunc::storage_[i]")?;
            if let Some(ab) = tpl.active_bins {
                storage_active_bins = Some(storage_active_bins.map_or(ab, |cur| cur.min(ab)));
            }
            storage.push(tpl.values);
        }
    }

    let rebin = o.get_bool("rebin_").unwrap_or(false);
    let rebin_scheme = extract_u32_vec(
        o.get("rebin_scheme_"),
        MAX_BINNING_BINS,
        "CMSHistFunc::rebin_scheme_",
    )?;
    let vtype = o.get_i64("vtype_").unwrap_or(0) as i32;
    let htype = o.get_i64("htype_").unwrap_or(1) as i32;
    let mtype = o.get_i64("mtype_").unwrap_or(0) as i32;
    let divide_by_width = o.get_bool("divide_by_width_").unwrap_or(true);
    let vsmooth_par = o.get_f64("vsmooth_par_").unwrap_or(1.0);

    let use_rebin = rebin
        && !rebin_scheme.is_empty()
        && rebin_cache.bin_edges.len() >= 2
        && !rebin_cache.bin_widths.is_empty();

    let active_bins = if use_rebin {
        rebin_cache.active_bins
    } else {
        storage_active_bins.or(cache.active_bins)
    };
    if let Some(ab) = active_bins {
        if ab < bin_errors.len() {
            bin_errors[ab..].fill(0.0);
        }
    }

    let (bin_edges, bin_widths) = if use_rebin {
        (rebin_cache.bin_edges, rebin_cache.bin_widths)
    } else if cache.bin_edges.len() >= 2 {
        (cache.bin_edges.clone(), cache.bin_widths.clone())
    } else if x_obj.class == "RooRealVar" {
        let edges = extract_var(r, x_obj)?
            .bins
            .as_ref()
            .map(RooBinning::checked_edges)
            .transpose()?
            .unwrap_or_default();
        let widths = edges.windows(2).map(|w| w[1] - w[0]).collect();
        (edges, widths)
    } else {
        (Vec::new(), Vec::new())
    };

    if is_hmorph {
        let hpoints = active_hpoints[0].clone();
        let n_hp = hpoints.len();
        let stride = vmorphs
            .len()
            .checked_mul(2)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| format!("CMSHistFunc '{fname}': vmorphs_ length overflow"))?;
        let expected_storage = n_hp
            .checked_mul(stride)
            .ok_or_else(|| format!("CMSHistFunc '{fname}': storage_ count overflow"))?;
        if storage.len() != expected_storage {
            return Err(format!(
                "CMSHistFunc '{fname}': horizontal-morph storage_ length ({}) != hpoints ({n_hp}) * (2 * vmorphs + 1) ({expected_storage})",
                storage.len()
            ));
        }
        let raw_nbins = storage[0].len();
        for (ti, tpl) in storage.iter().enumerate() {
            if tpl.len() != raw_nbins {
                return Err(format!(
                    "CMSHistFunc '{fname}': storage_[{ti}] has {} bins, expected {raw_nbins}",
                    tpl.len()
                ));
            }
        }
        let mut templates = Vec::with_capacity(n_hp);
        let mut vmorph_templates = Vec::with_capacity(n_hp);
        for hp in 0..n_hp {
            let base = hp * stride;
            let nom_hp = if use_rebin {
                apply_cms_rebin(
                    &storage[base],
                    &cache.bin_widths,
                    &rebin_scheme,
                    &bin_widths,
                )?
            } else {
                storage[base].clone()
            };
            templates.push(nom_hp);
            let mut vms_hp = Vec::with_capacity(vmorphs.len());
            for k in 0..vmorphs.len() {
                let dn_raw = &storage[base + 2 * k + 1];
                let up_raw = &storage[base + 2 * k + 2];
                let (dn, up) = if use_rebin {
                    (
                        apply_cms_rebin(dn_raw, &cache.bin_widths, &rebin_scheme, &bin_widths)?,
                        apply_cms_rebin(up_raw, &cache.bin_widths, &rebin_scheme, &bin_widths)?,
                    )
                } else {
                    (dn_raw.clone(), up_raw.clone())
                };
                vms_hp.push((dn, up));
            }
            vmorph_templates.push(vms_hp);
        }
        return Ok((
            RooFuncDef::CmsHistHorizontalMorph {
                x,
                bin_edges,
                bin_widths,
                bin_errors,
                hmorph: hmorphs[0].clone(),
                hpoints,
                templates,
                vmorphs,
                vmorph_templates,
                htype,
                mtype,
                vtype,
                vsmooth_par,
                divide_by_width,
            },
            active_bins,
        ));
    }

    // Enforce exact storage layout: `2 * V + 1` templates (or `0` when `V == 0` using `cache_`) (`WS-04`).
    let expected_storage = vmorphs
        .len()
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| format!("CMSHistFunc '{fname}': vmorphs_ length overflow"))?;
    let valid_storage_len = if vmorphs.is_empty() {
        storage.is_empty() || storage.len() == 1
    } else {
        storage.len() == expected_storage
    };
    if !valid_storage_len {
        return Err(format!(
            "CMSHistFunc '{fname}': storage_ length ({}) != expected 2 * vmorphs_.len() + 1 ({expected_storage})",
            storage.len()
        ));
    }

    let raw_nominal = if !storage.is_empty() {
        storage[0].clone()
    } else {
        cache.values
    };
    let raw_nbins = raw_nominal.len();
    for (ti, tpl) in storage.iter().enumerate() {
        if tpl.len() != raw_nbins {
            return Err(format!(
                "CMSHistFunc '{fname}': storage_[{ti}] has {} bins, expected {raw_nbins} to match nominal",
                tpl.len()
            ));
        }
    }
    let nominal = if use_rebin {
        apply_cms_rebin(&raw_nominal, &cache.bin_widths, &rebin_scheme, &bin_widths)?
    } else {
        raw_nominal
    };

    let mut vmorph_templates = Vec::with_capacity(vmorphs.len());
    for (k, vm) in vmorphs.iter().enumerate() {
        let idx_dn = 2 * k + 1;
        let idx_up = 2 * k + 2;
        let (dn, up) = if use_rebin {
            (
                apply_cms_rebin(
                    &storage[idx_dn],
                    &cache.bin_widths,
                    &rebin_scheme,
                    &bin_widths,
                )?,
                apply_cms_rebin(
                    &storage[idx_up],
                    &cache.bin_widths,
                    &rebin_scheme,
                    &bin_widths,
                )?,
            )
        } else {
            (storage[idx_dn].clone(), storage[idx_up].clone())
        };
        if dn.len() != nominal.len() || up.len() != nominal.len() {
            return Err(format!(
                "CMSHistFunc '{fname}': vmorph '{vm}' template lengths ({}, {}) != nominal bin count ({})",
                dn.len(),
                up.len(),
                nominal.len()
            ));
        }
        vmorph_templates.push((dn, up));
    }

    Ok((
        RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal,
            bin_errors,
            vmorphs,
            vmorph_templates,
            vtype,
            vsmooth_par,
            divide_by_width,
        },
        active_bins,
    ))
}

fn extract_cms_hist_sum(
    r: &Reader,
    o: &Object,
    aux_consts: &mut Vec<(String, f64)>,
) -> DecodeResult<(RooFuncDef, Option<usize>)> {
    let fname = obj_name(o);
    let x_obj = req_proxy_obj(r, o, "x_")?;
    let x = record_arg_name(x_obj, aux_consts);

    let morphpars = proxy_list_names(r, o, "morphpars_", aux_consts)?;
    let coeffpars = proxy_list_names(r, o, "coeffpars_", aux_consts)?;
    let binpars = proxy_list_names(r, o, "binpars_", aux_consts)?;
    checked_count_usize(
        morphpars.len(),
        MAX_MORPH_PARAMS,
        None,
        "CMSHistSum::morphpars_",
    )?;
    checked_count_usize(
        coeffpars.len(),
        MAX_MORPH_PARAMS,
        None,
        "CMSHistSum::coeffpars_",
    )?;
    checked_count_usize(
        binpars.len(),
        MAX_BINNING_BINS,
        None,
        "CMSHistSum::binpars_",
    )?;

    let n_procs = match o.get_i64("n_procs_") {
        Some(raw) => checked_count(raw, MAX_MORPH_PARAMS, None, "CMSHistSum::n_procs_")?,
        None => coeffpars.len(),
    };
    let n_morphs = match o.get_i64("n_morphs_") {
        Some(raw) => checked_count(raw, MAX_MORPH_PARAMS, None, "CMSHistSum::n_morphs_")?,
        None => morphpars.len(),
    };

    let cache = extract_fast_histo(r, o.get("cache_"), "CMSHistSum::cache_")?;
    let (bin_edges, bin_widths) = if cache.bin_edges.len() >= 2 {
        (cache.bin_edges, cache.bin_widths)
    } else if x_obj.class == "RooRealVar" {
        let edges = extract_var(r, x_obj)?
            .bins
            .as_ref()
            .map(RooBinning::checked_edges)
            .transpose()?
            .unwrap_or_default();
        let widths = edges.windows(2).map(|w| w[1] - w[0]).collect();
        (edges, widths)
    } else {
        (Vec::new(), Vec::new())
    };

    let mut storage = Vec::new();
    let mut storage_active_bins: Option<usize> = None;
    if let Some(Value::Array(items)) = o.get("storage_") {
        checked_count_usize(
            items.len(),
            MAX_MORPH_PARAMS.saturating_mul(4),
            None,
            "CMSHistSum::storage_",
        )?;
        for item in items {
            let tpl = extract_fast_template_with_active(r, Some(item), "CMSHistSum::storage_[i]")?;
            if let Some(ab) = tpl.active_bins {
                storage_active_bins = Some(storage_active_bins.map_or(ab, |cur| cur.min(ab)));
            }
            storage.push(tpl.values);
        }
    }
    let active_bins = storage_active_bins.or(cache.active_bins);
    let process_fields = extract_i32_vec(
        o.get("process_fields_"),
        MAX_MORPH_PARAMS,
        "CMSHistSum::process_fields_",
    )?;
    let vmorph_fields = extract_i32_vec(
        o.get("vmorph_fields_"),
        MAX_MORPH_PARAMS.saturating_mul(16),
        "CMSHistSum::vmorph_fields_",
    )?;
    let mut bin_errors = Vec::new();
    if let Some(Value::Array(items)) = o.get("binerrors_") {
        checked_count_usize(
            items.len(),
            MAX_MORPH_PARAMS,
            None,
            "CMSHistSum::binerrors_",
        )?;
        for item in items {
            let mut errs = extract_fast_template(r, Some(item), "CMSHistSum::binerrors_[i]")?;
            if let Some(ab) = active_bins {
                if ab < errs.len() {
                    errs[ab..].fill(0.0);
                }
            }
            bin_errors.push(errs);
        }
    }
    let vtype = extract_i32_vec(o.get("vtype_"), MAX_MORPH_PARAMS, "CMSHistSum::vtype_")?;
    let vsmooth_par = extract_f64_vec(
        o.get("vsmooth_par_"),
        MAX_MORPH_PARAMS,
        "CMSHistSum::vsmooth_par_",
    )?;
    let bintypes = extract_vec_vec_u32(
        o.get("bintypes_"),
        MAX_BINNING_BINS,
        MAX_MORPH_PARAMS,
        "CMSHistSum::bintypes_",
    )?;

    if process_fields.len() != n_procs {
        return Err(format!(
            "CMSHistSum '{fname}': process_fields_ length ({}) != n_procs_ ({n_procs})",
            process_fields.len()
        ));
    }

    Ok((
        RooFuncDef::CmsHistSum {
            x,
            bin_edges,
            bin_widths,
            morphpars,
            coeffpars,
            binpars,
            n_procs,
            n_morphs,
            storage,
            process_fields,
            vmorph_fields,
            bin_errors,
            vtype,
            vsmooth_par,
            bintypes,
        },
        active_bins,
    ))
}

fn extract_matrix_sym_f64(
    r: &Reader,
    val: Option<&Value>,
    expected_dim: usize,
    context: &str,
) -> DecodeResult<Vec<f64>> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    let Some(obj) = r.pointee(v, context)? else {
        return Ok(Vec::new());
    };
    let elems = extract_f64_vec(obj.get("fElements"), MAX_2D_TEMPLATE_BINS, context)?;
    if elems.is_empty() {
        return Ok(Vec::new());
    }
    let want = expected_dim
        .checked_mul(expected_dim)
        .ok_or_else(|| format!("{context}: matrix dimension overflow ({expected_dim})"))?;
    if elems.len() != want {
        return Err(format!(
            "{context}: matrix elements length ({}) != {expected_dim}*{expected_dim} ({want})",
            elems.len()
        ));
    }
    Ok(elems)
}

fn extract_i32_vec(val: Option<&Value>, max_cap: usize, context: &str) -> DecodeResult<Vec<i32>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            checked_count_usize(items.len(), max_cap, None, context)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Int(x) => {
                        let v = i32::try_from(*x)
                            .map_err(|_| format!("{context}: i32 value {x} out of range"))?;
                        out.push(v);
                    }
                    Value::UInt(x) => {
                        let v = i32::try_from(*x)
                            .map_err(|_| format!("{context}: i32 value {x} out of range"))?;
                        out.push(v);
                    }
                    other => {
                        return Err(format!(
                            "{context}: expected integer element, got {}",
                            other.kind_name()
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(format!(
            "{context}: expected integer array, got {}",
            other.kind_name()
        )),
    }
}

fn extract_f64_vec(val: Option<&Value>, max_cap: usize, context: &str) -> DecodeResult<Vec<f64>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Doubles(v)) => {
            checked_count_usize(v.len(), max_cap, None, context)?;
            Ok(v.clone())
        }
        Some(Value::Array(items)) => {
            checked_count_usize(items.len(), max_cap, None, context)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Float(x) => out.push(*x),
                    Value::Int(x) => out.push(*x as f64),
                    Value::UInt(x) => out.push(*x as f64),
                    other => {
                        return Err(format!(
                            "{context}: expected numeric element, got {}",
                            other.kind_name()
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(format!(
            "{context}: expected numeric array, got {}",
            other.kind_name()
        )),
    }
}

fn extract_u32_vec(val: Option<&Value>, max_cap: usize, context: &str) -> DecodeResult<Vec<u32>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            checked_count_usize(items.len(), max_cap, None, context)?;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::UInt(x) => {
                        let v = u32::try_from(*x)
                            .map_err(|_| format!("{context}: u32 value {x} out of range"))?;
                        out.push(v);
                    }
                    Value::Int(x) => {
                        let v = u32::try_from(*x)
                            .map_err(|_| format!("{context}: negative or out-of-range u32 {x}"))?;
                        out.push(v);
                    }
                    other => {
                        return Err(format!(
                            "{context}: expected integer element, got {}",
                            other.kind_name()
                        ))
                    }
                }
            }
            Ok(out)
        }
        Some(other) => Err(format!(
            "{context}: expected integer array, got {}",
            other.kind_name()
        )),
    }
}

fn extract_vec_vec_f64(
    val: Option<&Value>,
    max_outer: usize,
    max_inner: usize,
    context: &str,
) -> DecodeResult<Vec<Vec<f64>>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(rows)) => {
            checked_count_usize(rows.len(), max_outer, None, context)?;
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                out.push(extract_f64_vec(Some(row), max_inner, context)?);
            }
            Ok(out)
        }
        Some(other) => Err(format!(
            "{context}: expected nested float array, got {}",
            other.kind_name()
        )),
    }
}

fn extract_vec_vec_u32(
    val: Option<&Value>,
    max_outer: usize,
    max_inner: usize,
    context: &str,
) -> DecodeResult<Vec<Vec<u32>>> {
    match val {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(rows)) => {
            checked_count_usize(rows.len(), max_outer, None, context)?;
            let mut out = Vec::with_capacity(rows.len());
            for row in rows {
                out.push(extract_u32_vec(Some(row), max_inner, context)?);
            }
            Ok(out)
        }
        Some(other) => Err(format!(
            "{context}: expected nested integer array, got {}",
            other.kind_name()
        )),
    }
}

// =============================================================================
// Datasets (RooDataSet: VectorDataStore, TreeDataStore, CompositeDataStore)
// and Binned Histograms (RooDataHist)
// =============================================================================

fn extract_dataset_or_hist<S: ByteSource>(
    r: &Reader,
    obj: &Object,
    file: Option<&RootFile<S>>,
    dir: &str,
    graph: &mut RooWorkspaceGraph,
) -> DecodeResult<()> {
    if obj.class == "RooDataHist" || obj.is("RooDataHist") {
        let dh = extract_data_hist(r, obj)?;
        graph.data_hists.entry(dh.name.clone()).or_insert(dh);
        return Ok(());
    }
    if obj.class == "RooDataSet" || obj.is("RooDataSet") {
        let ds = extract_data_set(r, obj, file, dir)?;
        graph.datasets.entry(ds.name.clone()).or_insert(ds);
        return Ok(());
    }
    Ok(())
}

fn extract_data_set<S: ByteSource>(
    r: &Reader,
    ds: &Object,
    file: Option<&RootFile<S>>,
    dir: &str,
) -> DecodeResult<RooDataSetDef> {
    let name = obj_name(ds);
    let store = match ds.get("_dstore") {
        Some(v) => r.pointee(v, "RooAbsData::_dstore")?,
        None => return Err(format!("RooDataSet {name}: missing _dstore")),
    };

    // Determine desired observable order from RooAbsData::_vars (or _varsNoWgt).
    let vars_set = match ds.get("_varsNoWgt").or_else(|| ds.get("_vars")) {
        Some(Value::Object(set)) => collection_objects(r, set)?,
        _ => Vec::new(),
    };
    let weight_var_on_ds = ds
        .get("_wgtVar")
        .map(|v| r.pointee(v, "RooDataSet::_wgtVar"))
        .transpose()?
        .flatten()
        .map(obj_name);

    let Some(store) = store else {
        return Ok(RooDataSetDef {
            name,
            observables: Vec::new(),
            columns: Vec::new(),
            cat_columns: Vec::new(),
            weights: None,
            sum_weights: 0.0,
            num_entries: 0,
        });
    };

    extract_store_data(
        r,
        &name,
        store,
        &vars_set,
        weight_var_on_ds.as_deref(),
        file,
        dir,
        0,
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_store_data<S: ByteSource>(
    r: &Reader,
    ds_name: &str,
    store: &Object,
    vars_set: &[&Object],
    ds_wgt_var: Option<&str>,
    file: Option<&RootFile<S>>,
    dir: &str,
    depth: usize,
) -> DecodeResult<RooDataSetDef> {
    let store_wgt_var = store
        .get("_wgtVar")
        .map(|v| r.pointee(v, "_wgtVar"))
        .transpose()?
        .flatten()
        .map(obj_name);
    let wgt_name = store_wgt_var.as_deref().or(ds_wgt_var);

    match store.class.as_str() {
        "RooVectorDataStore" => {
            let mut real_map: HashMap<String, Vec<f64>> = HashMap::new();
            let mut real_order: Vec<String> = Vec::new();
            for list_field in ["_realStoreList", "_realfStoreList"] {
                if let Some(Value::Array(cols)) = store.get(list_field) {
                    for col_val in cols {
                        let Some(col) = r.pointee(col_val, list_field)? else {
                            continue;
                        };
                        let col_name = col
                            .get("_nativeReal")
                            .or_else(|| col.get("_real"))
                            .map(|v| r.pointee(v, "RealVector::_nativeReal"))
                            .transpose()?
                            .flatten()
                            .map(obj_name)
                            .ok_or_else(|| {
                                format!(
                                    "RooDataSet {ds_name}: RealVector missing variable reference"
                                )
                            })?;
                        let vec_data = match col.get("_vec") {
                            Some(Value::Doubles(d)) => d.clone(),
                            other => {
                                return Err(format!(
                                    "RooDataSet {ds_name}: RealVector({col_name})::_vec expected doubles, got {:?}",
                                    other.map(Value::kind_name)
                                ))
                            }
                        };
                        if !real_map.contains_key(&col_name) {
                            real_order.push(col_name.clone());
                        }
                        real_map.insert(col_name, vec_data);
                    }
                }
            }

            let mut cat_map: HashMap<String, Vec<i32>> = HashMap::new();
            let mut cat_order: Vec<String> = Vec::new();
            if let Some(Value::Array(cols)) = store.get("_catStoreList") {
                for col_val in cols {
                    let Some(col) = r.pointee(col_val, "_catStoreList")? else {
                        continue;
                    };
                    let cat_name = col
                        .get("_cat")
                        .map(|v| r.pointee(v, "CatVector::_cat"))
                        .transpose()?
                        .flatten()
                        .map(obj_name)
                        .ok_or_else(|| {
                            format!("RooDataSet {ds_name}: CatVector missing category reference")
                        })?;
                    let idx_data = match col.get("_vec") {
                        Some(Value::Array(items)) => items
                            .iter()
                            .map(|v| match v {
                                Value::Int(i) => Ok(*i as i32),
                                Value::UInt(u) => Ok(*u as i32),
                                Value::Object(ct) if ct.class == "RooCatType" => ct
                                    .get_i64("_value")
                                    .map(|i| i as i32)
                                    .ok_or_else(|| {
                                        format!(
                                            "RooDataSet {ds_name}: CatVector({cat_name}) RooCatType missing _value"
                                        )
                                    }),
                                other => Err(format!(
                                    "RooDataSet {ds_name}: CatVector({cat_name}) element is {}",
                                    other.kind_name()
                                )),
                            })
                            .collect::<DecodeResult<Vec<i32>>>()?,
                        other => {
                            return Err(format!(
                                "RooDataSet {ds_name}: CatVector({cat_name})::_vec expected array, got {:?}",
                                other.map(Value::kind_name)
                            ))
                        }
                    };
                    if !cat_map.contains_key(&cat_name) {
                        cat_order.push(cat_name.clone());
                    }
                    cat_map.insert(cat_name, idx_data);
                }
            }

            let weights = wgt_name.and_then(|wn| real_map.remove(wn));
            // Order real observables following `vars_set` first, then any remaining real columns.
            let mut observables = Vec::new();
            let mut columns = Vec::new();
            for v in vars_set {
                let vn = obj_name(v);
                if Some(vn.as_str()) == wgt_name {
                    continue;
                }
                if let Some(col) = real_map.remove(&vn) {
                    observables.push(vn);
                    columns.push(col);
                }
            }
            for vn in real_order {
                if Some(vn.as_str()) == wgt_name {
                    continue;
                }
                if let Some(col) = real_map.remove(&vn) {
                    observables.push(vn);
                    columns.push(col);
                }
            }

            let mut cat_columns = Vec::new();
            for v in vars_set {
                let cn = obj_name(v);
                if let Some(col) = cat_map.remove(&cn) {
                    cat_columns.push((cn, col));
                }
            }
            for cn in cat_order {
                if let Some(col) = cat_map.remove(&cn) {
                    cat_columns.push((cn, col));
                }
            }

            let num_entries = if let Some(n) = columns
                .first()
                .map(Vec::len)
                .or_else(|| cat_columns.first().map(|(_, c)| c.len()))
                .or_else(|| weights.as_ref().map(Vec::len))
            {
                checked_count_usize(
                    n,
                    MAX_DATASET_ENTRIES,
                    None,
                    &format!("RooDataSet {ds_name}: RooVectorDataStore entries"),
                )?
            } else if let Some(raw) = store.get_i64("_nEntries") {
                checked_count(
                    raw,
                    MAX_DATASET_ENTRIES,
                    Some(0),
                    &format!("RooDataSet {ds_name}: RooVectorDataStore _nEntries"),
                )?
            } else {
                0
            };

            // Cross-check every column, category column, and weight vector against num_entries (`WS-14`).
            for (oi, col) in columns.iter().enumerate() {
                if col.len() != num_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: real column '{}' length ({}) != num_entries ({num_entries})",
                        observables[oi],
                        col.len()
                    ));
                }
            }
            for (cn, col) in &cat_columns {
                if col.len() != num_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: category column '{cn}' length ({}) != num_entries ({num_entries})",
                        col.len()
                    ));
                }
            }
            if let Some(ref wv) = weights {
                if wv.len() != num_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: weight column length ({}) != num_entries ({num_entries})",
                        wv.len()
                    ));
                }
            }

            let sum_weights = if let Some(sw) = store.get_f64("_sumWeight") {
                sw + store.get_f64("_sumWeightCarry").unwrap_or(0.0)
            } else if let Some(ref wv) = weights {
                kahan_sum(wv)
            } else {
                num_entries as f64
            };

            Ok(RooDataSetDef {
                name: ds_name.to_string(),
                observables,
                columns,
                cat_columns,
                weights,
                sum_weights,
                num_entries,
            })
        }
        "RooTreeDataStore" => {
            // Gather expected vars from `vars_set` and `store::_varsww` / `store::_vars`.
            let mut all_vars: Vec<&Object> = vars_set.to_vec();
            for fld in ["_vars", "_varsww"] {
                if let Some(Value::Object(vs)) = store.get(fld) {
                    for v in collection_objects(r, vs)? {
                        let vn = obj_name(v);
                        if !all_vars.iter().any(|x| obj_name(x) == vn) {
                            all_vars.push(v);
                        }
                    }
                }
            }

            // Case 1: Inline TTree embedded inside the RooWorkspace buffer (ROOT 5 / legacy Combine).
            if let Some(inline_tree) = store
                .get("_tree")
                .map(|v| r.pointee(v, "RooTreeDataStore::_tree"))
                .transpose()?
                .flatten()
            {
                return extract_inline_tree_dataset(r, ds_name, inline_tree, &all_vars, wgt_name);
            }

            // Case 2: Out-of-line sibling TTree key (ROOT 6 standard: `_tree` is null in workspace buffer).
            let store_name = req_str(store, "fName")?;
            let store_title = store.get_str("fTitle").unwrap_or_default();
            let tree_key = format!(
                "RooTreeDataStore_{}_{}",
                store_name,
                store_title.replace([' ', '-'], "_")
            );
            let tree_path = if dir.is_empty() {
                tree_key.clone()
            } else {
                format!("{dir}/{tree_key}")
            };

            let Some(root_file) = file else {
                return Err(format!(
                    "RooDataSet {ds_name}: RooTreeDataStore requires RootFile handle to read tree {tree_path}"
                ));
            };

            let tree = root_file.tree_at(&tree_path).map_err(|e| {
                format!("RooDataSet {ds_name}: failed to read tree {tree_path}: {e}")
            })?;
            let n_entries = checked_count(
                tree.entries,
                MAX_DATASET_ENTRIES,
                None,
                &format!("RooDataSet {ds_name}: TTree entries"),
            )?;

            let mut observables = Vec::new();
            let mut columns = Vec::new();
            let mut cat_columns = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();

            for v in &all_vars {
                let vn = obj_name(v);
                if Some(vn.as_str()) == wgt_name || !seen.insert(vn.clone()) {
                    continue;
                }
                if v.is("RooAbsCategory") || v.class == "RooCategory" {
                    let branch_name = format!("{vn}_idx");
                    let branch = tree
                        .branch(&branch_name)
                        .or_else(|| tree.branch(&vn))
                        .ok_or_else(|| {
                            format!(
                                "RooDataSet {ds_name}: missing category branch {branch_name} in tree {tree_path}"
                            )
                        })?;
                    let vals = root_file
                        .read_range(branch, 0, tree.entries)
                        .map_err(|e| format!("RooDataSet {ds_name}: reading {branch_name}: {e}"))?;
                    cat_columns.push((vn, values_to_i32(&vals)?));
                } else {
                    let branch = tree.branch(&vn).ok_or_else(|| {
                        format!("RooDataSet {ds_name}: missing branch {vn} in tree {tree_path}")
                    })?;
                    let vals = root_file
                        .read_range(branch, 0, tree.entries)
                        .map_err(|e| format!("RooDataSet {ds_name}: reading {vn}: {e}"))?;
                    observables.push(vn);
                    columns.push(values_to_f64(&vals)?);
                }
            }

            let weights = if let Some(wn) = wgt_name {
                let branch = tree.branch(wn).ok_or_else(|| {
                    format!("RooDataSet {ds_name}: missing weight branch {wn} in tree {tree_path}")
                })?;
                let vals = root_file.read_range(branch, 0, tree.entries).map_err(|e| {
                    format!("RooDataSet {ds_name}: reading weight branch {wn}: {e}")
                })?;
                Some(values_to_f64(&vals)?)
            } else {
                None
            };

            for (oi, col) in columns.iter().enumerate() {
                if col.len() != n_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: TTree column '{}' length ({}) != fEntries ({n_entries})",
                        observables[oi],
                        col.len()
                    ));
                }
            }
            for (cn, col) in &cat_columns {
                if col.len() != n_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: TTree category column '{cn}' length ({}) != fEntries ({n_entries})",
                        col.len()
                    ));
                }
            }
            if let Some(ref wv) = weights {
                if wv.len() != n_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: TTree weight column length ({}) != fEntries ({n_entries})",
                        wv.len()
                    ));
                }
            }

            let sum_weights = match &weights {
                Some(w) => kahan_sum(w),
                None => n_entries as f64,
            };

            Ok(RooDataSetDef {
                name: ds_name.to_string(),
                observables,
                columns,
                cat_columns,
                weights,
                sum_weights,
                num_entries: n_entries,
            })
        }
        "RooCompositeDataStore" if depth < 8 => {
            let idx_cat_name = store
                .get("_indexCat")
                .map(|v| r.pointee(v, "RooCompositeDataStore::_indexCat"))
                .transpose()?
                .flatten()
                .map(obj_name);
            let pairs = match store.get("_dataMap") {
                Some(Value::Array(p)) => p,
                _ => {
                    return Err(format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore missing _dataMap"
                    ))
                }
            };
            let mut merged_obs: Vec<String> = Vec::new();
            let mut merged_cols: Vec<Vec<f64>> = Vec::new();
            let mut merged_cats: Vec<(String, Vec<i32>)> = Vec::new();
            let mut merged_wgts: Option<Vec<f64>> = None;
            let mut idx_col: Vec<i32> = Vec::new();
            let mut total_entries = 0usize;
            let mut total_sum_wgt = 0.0f64;

            for (pi, pair_val) in pairs.iter().enumerate() {
                let Value::Object(pair) = pair_val else {
                    return Err(format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore::_dataMap[{pi}] expected pair object, got {}",
                        pair_val.kind_name()
                    ));
                };
                let cat_idx_raw = req_i64(pair, "first")?;
                let cat_idx = i32::try_from(cat_idx_raw).map_err(|_| {
                    format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore::_dataMap[{pi}].first ({cat_idx_raw}) out of i32 range"
                    )
                })?;
                let comp_val = pair.get("second").ok_or_else(|| {
                    format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore::_dataMap[{pi}] missing second"
                    )
                })?;
                let Some(comp_store) = r.pointee(comp_val, "RooCompositeDataStore::_dataMap")?
                else {
                    return Err(format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore::_dataMap[{pi}] has null sub-store"
                    ));
                };
                let sub = extract_store_data(
                    r,
                    ds_name,
                    comp_store,
                    vars_set,
                    wgt_name,
                    file,
                    dir,
                    depth + 1,
                )?;
                // Cross-check each sub-store's entry count against its own columns and cap total
                // merged entries BEFORE allocating/extending (`EXT-06` site 3, `WS-14`).
                for (oi, col) in sub.columns.iter().enumerate() {
                    if col.len() != sub.num_entries {
                        return Err(format!(
                            "RooDataSet {ds_name}: RooCompositeDataStore sub-store observable {:?} length {} != num_entries {}",
                            sub.observables.get(oi),
                            col.len(),
                            sub.num_entries
                        ));
                    }
                }
                for (cn, col) in &sub.cat_columns {
                    if col.len() != sub.num_entries {
                        return Err(format!(
                            "RooDataSet {ds_name}: RooCompositeDataStore sub-store category '{cn}' length {} != num_entries {}",
                            col.len(),
                            sub.num_entries
                        ));
                    }
                }
                if let Some(ref sw) = sub.weights {
                    if sw.len() != sub.num_entries {
                        return Err(format!(
                            "RooDataSet {ds_name}: RooCompositeDataStore sub-store weights length {} != num_entries {}",
                            sw.len(),
                            sub.num_entries
                        ));
                    }
                }
                let next_total = total_entries.checked_add(sub.num_entries).ok_or_else(|| {
                    format!("RooDataSet {ds_name}: RooCompositeDataStore entry count overflow")
                })?;
                checked_count_usize(
                    next_total,
                    MAX_DATASET_ENTRIES,
                    None,
                    &format!("RooDataSet {ds_name}: RooCompositeDataStore merged entries"),
                )?;

                if merged_obs.is_empty() && !sub.observables.is_empty() {
                    merged_obs = sub.observables.clone();
                    merged_cols = vec![Vec::new(); merged_obs.len()];
                }
                if !sub.observables.is_empty() && sub.observables != merged_obs {
                    if sub.observables.len() != merged_obs.len() {
                        return Err(format!(
                            "RooDataSet {ds_name}: RooCompositeDataStore observable mismatch ({:?} vs {:?})",
                            sub.observables, merged_obs
                        ));
                    }
                    // Align by observable name when sub-stores carry the same observables in different order.
                    let mut sub_by_name: HashMap<String, Vec<f64>> =
                        sub.observables.into_iter().zip(sub.columns).collect();
                    for (name, dst) in merged_obs.iter().zip(merged_cols.iter_mut()) {
                        let Some(src) = sub_by_name.remove(name) else {
                            return Err(format!(
                                "RooDataSet {ds_name}: RooCompositeDataStore sub-store missing observable '{name}'"
                            ));
                        };
                        dst.extend(src);
                    }
                } else {
                    for (dst, src) in merged_cols.iter_mut().zip(sub.columns.into_iter()) {
                        dst.extend(src);
                    }
                }
                for (cname, cvals) in sub.cat_columns {
                    if let Some((_, existing)) = merged_cats.iter_mut().find(|(n, _)| *n == cname) {
                        existing.extend(cvals);
                    } else {
                        merged_cats.push((cname, cvals));
                    }
                }
                match (&mut merged_wgts, sub.weights) {
                    (Some(mw), Some(sw)) => mw.extend(sw),
                    (Some(mw), None) => mw.extend(std::iter::repeat_n(1.0, sub.num_entries)),
                    (None, Some(sw)) => {
                        let mut mw = vec![1.0; total_entries];
                        mw.extend(sw);
                        merged_wgts = Some(mw);
                    }
                    (None, None) => {}
                }
                idx_col.extend(std::iter::repeat_n(cat_idx, sub.num_entries));
                total_entries = next_total;
                total_sum_wgt += sub.sum_weights;
            }
            if let Some(cat_name) = idx_cat_name {
                if !merged_cats.iter().any(|(n, _)| *n == cat_name) {
                    merged_cats.push((cat_name, idx_col));
                }
            }
            for (oi, col) in merged_cols.iter().enumerate() {
                if col.len() != total_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore merged column '{}' length ({}) != total_entries ({total_entries})",
                        merged_obs[oi],
                        col.len()
                    ));
                }
            }
            for (cn, col) in &merged_cats {
                if col.len() != total_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore merged category '{cn}' length ({}) != total_entries ({total_entries})",
                        col.len()
                    ));
                }
            }
            if let Some(ref mw) = merged_wgts {
                if mw.len() != total_entries {
                    return Err(format!(
                        "RooDataSet {ds_name}: RooCompositeDataStore merged weights length ({}) != total_entries ({total_entries})",
                        mw.len()
                    ));
                }
            }
            Ok(RooDataSetDef {
                name: ds_name.to_string(),
                observables: merged_obs,
                columns: merged_cols,
                cat_columns: merged_cats,
                weights: merged_wgts,
                sum_weights: total_sum_wgt,
                num_entries: total_entries,
            })
        }
        other => Err(format!(
            "RooDataSet {ds_name}: unsupported data store class {other}"
        )),
    }
}

/// Decode an inline `TTree` stored inside `RooTreeDataStore::_tree` (common in ROOT 5 and
/// legacy CMS Combine workspaces) directly from each `TBranch`'s inline `TBasket` buffers.
fn extract_inline_tree_dataset(
    r: &Reader,
    ds_name: &str,
    tree: &Object,
    all_vars: &[&Object],
    wgt_name: Option<&str>,
) -> DecodeResult<RooDataSetDef> {
    let raw_entries = tree.get_i64("fEntries").unwrap_or(0);
    let n_entries = checked_count(
        raw_entries,
        MAX_DATASET_ENTRIES,
        None,
        &format!("RooDataSet {ds_name}: inline TTree fEntries"),
    )?;

    let mut branch_map: HashMap<String, &Object> = HashMap::new();
    if let Some(Value::Object(arr)) = tree.get("fBranches") {
        if let Some(Value::Array(items)) = arr.get("objects") {
            for item in items {
                if let Some(br) = r.pointee(item, "TTree::fBranches")? {
                    let bname = obj_name(br);
                    if !bname.is_empty() {
                        branch_map.insert(bname, br);
                    }
                }
            }
        }
    }

    let read_branch_f64 = |br: &Object, bname: &str| -> DecodeResult<Vec<f64>> {
        let leaf_class = first_leaf_class(r, br).unwrap_or_else(|| "TLeafD".to_string());
        let elem_width = match leaf_class.as_str() {
            "TLeafD" => 8usize,
            "TLeafF" | "TLeafI" => 4usize,
            other => {
                return Err(format!(
                    "inline branch {bname}: unsupported TLeaf class {other} for real observable"
                ));
            }
        };
        let baskets = inline_branch_baskets(r, br)?;
        let mut max_from_bytes = 0usize;
        for &(nev, buf) in &baskets {
            let cap_in_buf = (buf.len() / elem_width).min(nev);
            max_from_bytes = max_from_bytes.saturating_add(cap_in_buf);
        }
        let checked_n = checked_count_usize(
            n_entries,
            MAX_DATASET_ENTRIES,
            Some(max_from_bytes),
            &format!("RooDataSet {ds_name}: inline branch {bname}"),
        )?;
        let mut out = Vec::with_capacity(checked_n);
        for (nev, buf) in baskets {
            decode_be_f64_basket(&leaf_class, buf, nev, bname, &mut out)?;
        }
        if out.len() > checked_n {
            out.truncate(checked_n);
        }
        if out.len() != checked_n {
            return Err(format!(
                "RooDataSet {ds_name}: inline branch {bname} decoded {} entries, expected fEntries = {checked_n}",
                out.len()
            ));
        }
        Ok(out)
    };

    let read_branch_i32 = |br: &Object, bname: &str| -> DecodeResult<Vec<i32>> {
        let leaf_class = first_leaf_class(r, br).unwrap_or_else(|| "TLeafI".to_string());
        let elem_width = match leaf_class.as_str() {
            "TLeafI" => 4usize,
            "TLeafS" => 2usize,
            "TLeafB" | "TLeafO" => 1usize,
            other => {
                return Err(format!(
                    "inline branch {bname}: unsupported TLeaf class {other} for category observable"
                ));
            }
        };
        let baskets = inline_branch_baskets(r, br)?;
        let mut max_from_bytes = 0usize;
        for &(nev, buf) in &baskets {
            let cap_in_buf = (buf.len() / elem_width).min(nev);
            max_from_bytes = max_from_bytes.saturating_add(cap_in_buf);
        }
        let checked_n = checked_count_usize(
            n_entries,
            MAX_DATASET_ENTRIES,
            Some(max_from_bytes),
            &format!("RooDataSet {ds_name}: inline branch {bname}"),
        )?;
        let mut out = Vec::with_capacity(checked_n);
        for (nev, buf) in baskets {
            decode_be_i32_basket(&leaf_class, buf, nev, bname, &mut out)?;
        }
        if out.len() > checked_n {
            out.truncate(checked_n);
        }
        if out.len() != checked_n {
            return Err(format!(
                "RooDataSet {ds_name}: inline branch {bname} decoded {} entries, expected fEntries = {checked_n}",
                out.len()
            ));
        }
        Ok(out)
    };

    let mut observables = Vec::new();
    let mut columns = Vec::new();
    let mut cat_columns = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for v in all_vars {
        let vn = obj_name(v);
        if Some(vn.as_str()) == wgt_name || !seen.insert(vn.clone()) {
            continue;
        }
        if v.is("RooAbsCategory") || v.class == "RooCategory" {
            let idx_name = format!("{vn}_idx");
            if let Some(&br) = branch_map.get(&idx_name).or_else(|| branch_map.get(&vn)) {
                cat_columns.push((vn, read_branch_i32(br, &idx_name)?));
            }
        } else if let Some(&br) = branch_map.get(&vn) {
            observables.push(vn.clone());
            columns.push(read_branch_f64(br, &vn)?);
        }
    }

    let weights = if let Some(wn) = wgt_name {
        if let Some(&br) = branch_map.get(wn) {
            Some(read_branch_f64(br, wn)?)
        } else {
            None
        }
    } else {
        None
    };

    // Cross-check declared `fEntries` against actual decoded column lengths (`EXT-06`).
    if n_entries > 0 && columns.is_empty() && cat_columns.is_empty() && weights.is_none() {
        return Err(format!(
            "RooDataSet {ds_name}: inline TTree declares fEntries = {n_entries} but decoded no columns"
        ));
    }
    for (oi, col) in columns.iter().enumerate() {
        if col.len() != n_entries {
            return Err(format!(
                "RooDataSet {ds_name}: column '{}' length {} disagrees with inline TTree fEntries = {n_entries}",
                observables[oi],
                col.len()
            ));
        }
    }
    for (cn, col) in &cat_columns {
        if col.len() != n_entries {
            return Err(format!(
                "RooDataSet {ds_name}: category column '{cn}' length {} disagrees with inline TTree fEntries = {n_entries}",
                col.len()
            ));
        }
    }
    if let Some(ref w) = weights {
        if w.len() != n_entries {
            return Err(format!(
                "RooDataSet {ds_name}: weight column length {} disagrees with inline TTree fEntries = {n_entries}",
                w.len()
            ));
        }
    }

    let sum_weights = match &weights {
        Some(w) => kahan_sum(w),
        None => n_entries as f64,
    };

    Ok(RooDataSetDef {
        name: ds_name.to_string(),
        observables,
        columns,
        cat_columns,
        weights,
        sum_weights,
        num_entries: n_entries,
    })
}

fn first_leaf_class(r: &Reader, branch: &Object) -> Option<String> {
    let Value::Object(leaves) = branch.get("fLeaves")? else {
        return None;
    };
    let Value::Array(items) = leaves.get("objects")? else {
        return None;
    };
    for item in items {
        if let Ok(Some(leaf)) = r.pointee(item, "TBranch::fLeaves") {
            return Some(leaf.class.to_string());
        }
    }
    None
}

fn inline_branch_baskets<'r>(
    r: &'r Reader,
    branch: &'r Object,
) -> DecodeResult<Vec<(usize, &'r [u8])>> {
    let mut out = Vec::new();
    let Some(Value::Object(baskets)) = branch.get("fBaskets") else {
        return Ok(out);
    };
    let Some(Value::Array(items)) = baskets.get("objects") else {
        return Ok(out);
    };
    for item in items {
        if let Some(b) = r.pointee(item, "TBranch::fBaskets")? {
            let raw_nev = b.get_i64("fNevBuf").unwrap_or(0);
            if raw_nev == 0 {
                continue;
            }
            if let Some(Value::Bytes(buf)) = b.get("fBuffer") {
                let nev = checked_count(
                    raw_nev,
                    MAX_DATASET_ENTRIES,
                    Some(buf.len()),
                    "TBasket::fNevBuf",
                )?;
                out.push((nev, buf.as_slice()));
            }
        }
    }
    Ok(out)
}

fn decode_be_f64_basket(
    leaf_class: &str,
    buf: &[u8],
    nev: usize,
    bname: &str,
    out: &mut Vec<f64>,
) -> DecodeResult<()> {
    match leaf_class {
        "TLeafD" => {
            let need = nev.checked_mul(8).ok_or_else(|| {
                format!("inline branch {bname}: basket size overflow for {nev} doubles")
            })?;
            if buf.len() < need {
                return Err(format!(
                    "inline branch {bname}: basket shorter than {nev} doubles"
                ));
            }
            for chunk in buf[..need].chunks_exact(8) {
                let mut a = [0u8; 8];
                a.copy_from_slice(chunk);
                out.push(f64::from_be_bytes(a));
            }
        }
        "TLeafF" => {
            let need = nev.checked_mul(4).ok_or_else(|| {
                format!("inline branch {bname}: basket size overflow for {nev} floats")
            })?;
            if buf.len() < need {
                return Err(format!(
                    "inline branch {bname}: basket shorter than {nev} floats"
                ));
            }
            for chunk in buf[..need].chunks_exact(4) {
                let mut a = [0u8; 4];
                a.copy_from_slice(chunk);
                out.push(f32::from_be_bytes(a) as f64);
            }
        }
        "TLeafI" => {
            let need = nev.checked_mul(4).ok_or_else(|| {
                format!("inline branch {bname}: basket size overflow for {nev} i32s")
            })?;
            if buf.len() < need {
                return Err(format!(
                    "inline branch {bname}: basket shorter than {nev} i32s"
                ));
            }
            for chunk in buf[..need].chunks_exact(4) {
                let mut a = [0u8; 4];
                a.copy_from_slice(chunk);
                out.push(i32::from_be_bytes(a) as f64);
            }
        }
        other => {
            return Err(format!(
                "inline branch {bname}: unsupported TLeaf class {other} for real observable"
            ))
        }
    }
    Ok(())
}

fn decode_be_i32_basket(
    leaf_class: &str,
    buf: &[u8],
    nev: usize,
    bname: &str,
    out: &mut Vec<i32>,
) -> DecodeResult<()> {
    match leaf_class {
        "TLeafI" => {
            let need = nev.checked_mul(4).ok_or_else(|| {
                format!("inline branch {bname}: basket size overflow for {nev} i32s")
            })?;
            if buf.len() < need {
                return Err(format!(
                    "inline branch {bname}: basket shorter than {nev} i32s"
                ));
            }
            for chunk in buf[..need].chunks_exact(4) {
                let mut a = [0u8; 4];
                a.copy_from_slice(chunk);
                out.push(i32::from_be_bytes(a));
            }
        }
        "TLeafS" => {
            let need = nev.checked_mul(2).ok_or_else(|| {
                format!("inline branch {bname}: basket size overflow for {nev} i16s")
            })?;
            if buf.len() < need {
                return Err(format!(
                    "inline branch {bname}: basket shorter than {nev} i16s"
                ));
            }
            for chunk in buf[..need].chunks_exact(2) {
                let mut a = [0u8; 2];
                a.copy_from_slice(chunk);
                out.push(i16::from_be_bytes(a) as i32);
            }
        }
        "TLeafB" | "TLeafO" => {
            if buf.len() < nev {
                return Err(format!(
                    "inline branch {bname}: basket shorter than {nev} bytes"
                ));
            }
            for &b in &buf[..nev] {
                out.push(b as i8 as i32);
            }
        }
        other => {
            return Err(format!(
                "inline branch {bname}: unsupported TLeaf class {other} for category observable"
            ))
        }
    }
    Ok(())
}

fn extract_data_hist(r: &Reader, dh: &Object) -> DecodeResult<RooDataHistDef> {
    let name = obj_name(dh);
    let vars_obj = match dh.get("_vars") {
        Some(Value::Object(set)) => collection_objects(r, set)?,
        _ => return Err(format!("RooDataHist {name}: missing _vars")),
    };

    let weights = match dh.get("_wgt") {
        Some(Value::Doubles(w)) => w.clone(),
        _ => return Err(format!("RooDataHist {name}: missing _wgt array")),
    };

    let mut observables = Vec::with_capacity(vars_obj.len());
    let mut bin_edges = Vec::with_capacity(vars_obj.len());
    let mut expected_bins: usize = 1;

    for v in &vars_obj {
        let vn = obj_name(v);
        observables.push(vn.clone());
        if v.class == "RooRealVar" {
            let var = extract_var(r, v)?;
            let binning = var
                .bins
                .as_ref()
                .ok_or_else(|| format!("RooDataHist {name}: observable {vn} has no binning"))?;
            if !weights.is_empty() && binning.nbins() > weights.len() {
                return Err(format!(
                    "RooDataHist {name}: observable {vn} bin count {} exceeds _wgt length {}",
                    binning.nbins(),
                    weights.len()
                ));
            }
            let edges = binning.checked_edges()?;
            let nb = edges.len().saturating_sub(1);
            expected_bins = expected_bins
                .checked_mul(nb)
                .ok_or_else(|| format!("RooDataHist {name}: bin count overflow"))?;
            bin_edges.push(edges);
        } else if v.is("RooAbsCategory") || v.class == "RooCategory" {
            let cat = extract_cat(r, v)?;
            let nb = cat.states.len();
            expected_bins = expected_bins
                .checked_mul(nb)
                .ok_or_else(|| format!("RooDataHist {name}: bin count overflow"))?;
            bin_edges.push((0..=nb).map(|i| i as f64).collect());
        } else {
            return Err(format!(
                "RooDataHist {name}: unsupported observable class {} for {vn}",
                v.class
            ));
        }
    }

    if weights.len() != expected_bins {
        return Err(format!(
            "RooDataHist {name}: _wgt length {} does not match product of bin counts {expected_bins}",
            weights.len()
        ));
    }

    let sumw2 = match dh.get("_sumw2") {
        Some(Value::Doubles(s)) if s.len() == weights.len() => s.clone(),
        _ => weights.clone(),
    };

    let sum_entries = kahan_sum(&weights);

    Ok(RooDataHistDef {
        name,
        observables,
        bin_edges,
        weights,
        sumw2,
        sum_entries,
    })
}

// =============================================================================
// ModelConfig
// =============================================================================

fn extract_model_config(
    mc: &Object,
    named_sets: &BTreeMap<String, Vec<String>>,
) -> RooModelConfigDef {
    let name = obj_name(mc);
    let opt_nonempty = |field: &str| -> Option<String> {
        mc.get_str(field)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
    };
    let resolve_set = |field: &str| -> Vec<String> {
        let Some(set_name) = opt_nonempty(field) else {
            return Vec::new();
        };
        if let Some(members) = named_sets.get(&set_name) {
            members.clone()
        } else {
            // Fallback: treat comma-separated string or single name directly.
            set_name
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        }
    };

    RooModelConfigDef {
        name,
        pdf: opt_nonempty("fPdfName"),
        observables: resolve_set("fObservablesName"),
        pois: resolve_set("fPOIName"),
        nuisances: resolve_set("fNuisParamsName"),
        global_observables: resolve_set("fGlobalObsName"),
    }
}

// =============================================================================
// Helpers for proxies, collections, servers, and bulk TTree conversions
// =============================================================================

fn obj_name(o: &Object) -> String {
    o.get_str("fName")
        .or_else(|| o.get_str("_name"))
        .unwrap_or_default()
        .to_string()
}

fn req_str(o: &Object, field: &str) -> DecodeResult<String> {
    o.get_str(field)
        .map(ToString::to_string)
        .ok_or_else(|| format!("{} missing string member {field}", o.class))
}

fn req_f64(o: &Object, field: &str) -> DecodeResult<f64> {
    o.get_f64(field)
        .ok_or_else(|| format!("{} missing float member {field}", o.class))
}

fn req_i64(o: &Object, field: &str) -> DecodeResult<i64> {
    o.get_i64(field)
        .ok_or_else(|| format!("{} missing integer member {field}", o.class))
}

fn record_arg_name(o: &Object, aux_consts: &mut Vec<(String, f64)>) -> String {
    let name = obj_name(o);
    if o.class == "RooConstVar" {
        if let Some(val) = o.get_f64("_value") {
            aux_consts.push((name.clone(), val));
        }
    }
    name
}

fn extract_named_or_str(r: &Reader, o: &Object, field: &str) -> DecodeResult<Option<String>> {
    match o.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Str(s)) => Ok((!s.is_empty()).then(|| s.clone())),
        Some(v @ (Value::Pointer(_) | Value::Object(_))) => match r.pointee(v, field)? {
            Some(obj) => {
                let s = obj_name(obj);
                Ok((!s.is_empty()).then(|| s.to_string()))
            }
            None => Ok(None),
        },
        Some(other) => Err(format!(
            "{} '{}': unexpected {} for '{field}'",
            o.class,
            obj_name(o),
            other.kind_name()
        )),
    }
}

fn req_proxy_obj<'r>(r: &'r Reader, o: &'r Object, field: &str) -> DecodeResult<&'r Object> {
    opt_proxy_obj(r, o, field)?
        .ok_or_else(|| format!("{} {} missing proxy {field}", o.class, obj_name(o)))
}

fn opt_proxy_obj<'r>(
    r: &'r Reader,
    o: &'r Object,
    field: &str,
) -> DecodeResult<Option<&'r Object>> {
    let Some(val) = o.get(field) else {
        return Ok(None);
    };
    let Some(proxy) = r.pointee(val, field)? else {
        return Ok(None);
    };
    let Some(arg_val) = proxy.get("_arg") else {
        return Ok(None);
    };
    r.pointee(arg_val, field)
}

fn req_proxy_name(
    r: &Reader,
    o: &Object,
    field: &str,
    aux_consts: &mut Vec<(String, f64)>,
) -> DecodeResult<String> {
    let target = req_proxy_obj(r, o, field)?;
    Ok(record_arg_name(target, aux_consts))
}

fn opt_proxy_name(
    r: &Reader,
    o: &Object,
    field: &str,
    aux_consts: &mut Vec<(String, f64)>,
) -> DecodeResult<Option<String>> {
    Ok(opt_proxy_obj(r, o, field)?.map(|t| record_arg_name(t, aux_consts)))
}

fn proxy_list_names(
    r: &Reader,
    o: &Object,
    field: &str,
    aux_consts: &mut Vec<(String, f64)>,
) -> DecodeResult<Vec<String>> {
    let Some(val) = o.get(field) else {
        return Ok(Vec::new());
    };
    let Some(coll) = r.pointee(val, field)? else {
        return Ok(Vec::new());
    };
    Ok(collection_objects(r, coll)?
        .into_iter()
        .map(|item| record_arg_name(item, aux_consts))
        .collect())
}

fn collection_objects<'r>(r: &'r Reader, set: &'r Object) -> DecodeResult<Vec<&'r Object>> {
    let items = match set.get("_list") {
        Some(Value::Array(items)) => items,
        Some(Value::Object(ll)) if ll.class == "RooLinkedList" => match ll.get("objects") {
            Some(Value::Array(items)) => items,
            _ => return Err("RooLinkedList missing objects".into()),
        },
        other => {
            return Err(format!(
                "{} missing _list collection ({:?})",
                set.class,
                other.map(Value::kind_name)
            ))
        }
    };
    resolve_ptr_list(r, items, &set.class)
}

fn linked_list_objects<'r>(
    r: &'r Reader,
    o: &'r Object,
    field: &str,
) -> DecodeResult<Vec<&'r Object>> {
    match o.get(field) {
        Some(Value::Object(ll)) if ll.class == "RooLinkedList" => match ll.get("objects") {
            Some(Value::Array(items)) => resolve_ptr_list(r, items, field),
            _ => Err(format!("{field}: RooLinkedList missing objects")),
        },
        other => Err(format!(
            "{}::{field}: expected RooLinkedList, got {:?}",
            o.class,
            other.map(Value::kind_name)
        )),
    }
}

fn resolve_ptr_list<'r>(
    r: &'r Reader,
    items: &'r [Value],
    what: &str,
) -> DecodeResult<Vec<&'r Object>> {
    let mut out = Vec::with_capacity(items.len());
    for v in items {
        if let Some(obj) = r.pointee(v, what)? {
            out.push(obj);
        }
    }
    Ok(out)
}

fn unwrap_generic<'r>(r: &'r Reader, o: &'r Object) -> DecodeResult<&'r Object> {
    if o.class != "RooTObjWrap" {
        return Ok(o);
    }
    linked_list_objects(r, o, "_list")?
        .into_iter()
        .next()
        .ok_or_else(|| format!("RooTObjWrap {} wraps no object", obj_name(o)))
}

fn extract_server_names(
    r: &Reader,
    o: &Object,
    aux_consts: &mut Vec<(String, f64)>,
) -> DecodeResult<Vec<String>> {
    let mut servers = Vec::new();
    match o.get("_serverList") {
        Some(Value::Object(sl)) if sl.class.starts_with("RooSTLRefCountList<") => {
            if let Some(Value::Array(items)) = sl.get("_storage") {
                for item in resolve_ptr_list(r, items, "_serverList::_storage")? {
                    servers.push(record_arg_name(item, aux_consts));
                }
            }
        }
        Some(Value::Object(ll)) if ll.class == "RooLinkedList" => {
            if let Some(Value::Array(items)) = ll.get("objects") {
                for item in resolve_ptr_list(r, items, "_serverList")? {
                    servers.push(record_arg_name(item, aux_consts));
                }
            }
        }
        _ => {}
    }
    Ok(servers)
}

/// Compensated (Kahan) sum matching `ROOT::Math::KahanSum<double, 1>`.
fn kahan_sum(xs: &[f64]) -> f64 {
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &x in xs {
        let y = x - carry;
        let t = sum + y;
        carry = (t - sum) - y;
        sum = t;
    }
    0.0 + sum
}

fn values_to_f64(vals: &Values) -> DecodeResult<Vec<f64>> {
    let w = vals.kind.size();
    if w == 0 || !vals.bytes.len().is_multiple_of(w) {
        return Err("malformed bulk TTree column byte length".into());
    }
    let n = vals.bytes.len() / w;
    let mut out = Vec::with_capacity(n);
    match vals.kind {
        Kind::F64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(f64::from_le_bytes(arr));
            }
        }
        Kind::F32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(f32::from_le_bytes(arr) as f64);
            }
        }
        Kind::I32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(i32::from_le_bytes(arr) as f64);
            }
        }
        Kind::I64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(i64::from_le_bytes(arr) as f64);
            }
        }
        Kind::I16 => {
            for chunk in vals.bytes.chunks_exact(2) {
                let mut arr = [0u8; 2];
                arr.copy_from_slice(chunk);
                out.push(i16::from_le_bytes(arr) as f64);
            }
        }
        Kind::U32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(u32::from_le_bytes(arr) as f64);
            }
        }
        Kind::U64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(u64::from_le_bytes(arr) as f64);
            }
        }
        other => {
            return Err(format!(
                "unsupported TTree branch numeric kind {:?} for real observable",
                other
            ))
        }
    }
    Ok(out)
}

fn values_to_i32(vals: &Values) -> DecodeResult<Vec<i32>> {
    let w = vals.kind.size();
    if w == 0 || !vals.bytes.len().is_multiple_of(w) {
        return Err("malformed bulk TTree category column byte length".into());
    }
    let n = vals.bytes.len() / w;
    let mut out = Vec::with_capacity(n);
    match vals.kind {
        Kind::I32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(i32::from_le_bytes(arr));
            }
        }
        Kind::I16 => {
            for chunk in vals.bytes.chunks_exact(2) {
                let mut arr = [0u8; 2];
                arr.copy_from_slice(chunk);
                out.push(i16::from_le_bytes(arr) as i32);
            }
        }
        Kind::I64 => {
            for chunk in vals.bytes.chunks_exact(8) {
                let mut arr = [0u8; 8];
                arr.copy_from_slice(chunk);
                out.push(i64::from_le_bytes(arr) as i32);
            }
        }
        Kind::U32 => {
            for chunk in vals.bytes.chunks_exact(4) {
                let mut arr = [0u8; 4];
                arr.copy_from_slice(chunk);
                out.push(u32::from_le_bytes(arr) as i32);
            }
        }
        Kind::I8 => {
            for &b in &vals.bytes {
                out.push((b as i8) as i32);
            }
        }
        Kind::U8 | Kind::Bool => {
            for &b in &vals.bytes {
                out.push(b as i32);
            }
        }
        other => {
            return Err(format!(
                "unsupported TTree branch numeric kind {:?} for category observable",
                other
            ))
        }
    }
    Ok(out)
}
