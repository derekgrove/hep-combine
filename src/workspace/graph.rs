//! Typed intermediate representation ([`RooWorkspaceGraph`]) of a `RooWorkspace`: self-contained,
//! strongly typed structures ready for compilation into parametric likelihoods, discrete-profiling
//! `MultiPdf` envelopes, and binned models. The submodules read it out of the decoded objects of
//! binary ROOT 6 / CMS Combine workspaces.

mod datasets;
mod extract;
mod functions;
mod pdfs;
mod templates;

use std::collections::BTreeMap;

use crate::workspace::streamer::DecodeResult;

pub(crate) use datasets::category_states;
pub(crate) use extract::extract_workspace;
pub use extract::extract_workspace_objects;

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

/// Validate a count against a hard cap before allocating or iterating (`EXT-06`).
fn check_count(n: usize, max_cap: usize, context: &str) -> DecodeResult<usize> {
    if n > max_cap {
        return Err(format!(
            "{context}: count {n} exceeds maximum allowed limit {max_cap}"
        ));
    }
    Ok(n)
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
                let n = check_count(*nbins, MAX_BINNING_BINS, "RooBinning::edges")?;
                let step = (*hi - *lo) / (n as f64);
                let mut out = Vec::with_capacity(n + 1);
                out.extend((0..n).map(|i| *lo + (i as f64) * step));
                out.push(*hi);
                Ok(out)
            }
            RooBinning::Variable { edges } => {
                check_count(self.nbins(), MAX_BINNING_BINS, "RooBinning::edges")?;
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

/// Two texts as a range, unless it is empty or not finite.
fn parse_range(lo: &str, hi: &str) -> Option<(f64, f64)> {
    let (lo, hi) = (lo.parse().ok()?, hi.parse().ok()?);
    is_range(lo, hi).then_some((lo, hi))
}

fn is_range(lo: f64, hi: f64) -> bool {
    lo.is_finite() && hi.is_finite() && hi > lo
}

impl RooWorkspaceGraph {
    pub(crate) fn empty(name: String, title: String) -> Self {
        Self {
            name,
            title,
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
        }
    }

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
        match self.named_sets.get(&key)?.as_slice() {
            [n] => n.parse().ok(),
            _ => None,
        }
    }

    /// Record a named range `[lo, hi]` on variable `var_name` (`RooRealVar::setRange`).
    pub fn add_named_range(&mut self, var_name: &str, range_name: &str, lo: f64, hi: f64) {
        if !is_range(lo, hi) || var_name.is_empty() || range_name.is_empty() {
            return;
        }
        let key = format!("{}{var_name}:{range_name}", Self::NAMED_RANGE_PREFIX);
        self.named_sets
            .insert(key, vec![format!("{lo:.17e}"), format!("{hi:.17e}")]);
    }

    /// Look up a named range `[lo, hi]` declared on variable `var_name`.
    pub fn named_range(&self, var_name: &str, range_name: &str) -> Option<(f64, f64)> {
        let key = format!("{}{var_name}:{range_name}", Self::NAMED_RANGE_PREFIX);
        match self.named_sets.get(&key)?.as_slice() {
            [lo, hi] => parse_range(lo, hi),
            _ => None,
        }
    }

    /// Return all named ranges declared on variable `var_name` (`range_name -> (lo, hi)`).
    pub fn var_named_ranges(&self, var_name: &str) -> BTreeMap<String, (f64, f64)> {
        self.ranges_with_prefix(&format!("{}{var_name}:", Self::NAMED_RANGE_PREFIX))
            .map(|(range_name, range)| (range_name.to_string(), range))
            .collect()
    }

    /// Return all named ranges across all variables (`(var_name, range_name) -> (lo, hi)`).
    pub fn all_named_ranges(&self) -> BTreeMap<(String, String), (f64, f64)> {
        self.ranges_with_prefix(Self::NAMED_RANGE_PREFIX)
            .filter_map(|(key, range)| {
                let (var_name, range_name) = key.split_once(':')?;
                Some(((var_name.to_string(), range_name.to_string()), range))
            })
            .collect()
    }

    /// The valid ranges among the named sets whose key starts with `prefix`, with the rest of the key.
    fn ranges_with_prefix<'a>(
        &'a self,
        prefix: &'a str,
    ) -> impl Iterator<Item = (&'a str, (f64, f64))> {
        self.named_sets.iter().filter_map(move |(key, members)| {
            let rest = key.strip_prefix(prefix)?;
            let [lo, hi] = members.as_slice() else {
                return None;
            };
            Some((rest, parse_range(lo, hi)?))
        })
    }

    /// Store explicit numeric fit ranges (e.g. sideband intervals `[(100.0, 120.0), (130.0, 160.0)]`).
    pub fn set_fit_ranges(&mut self, ranges: &[(f64, f64)]) {
        if ranges.is_empty() {
            self.named_sets.remove(Self::FIT_RANGES_KEY);
            return;
        }
        let encoded: Vec<String> = ranges
            .iter()
            .filter(|&&(lo, hi)| is_range(lo, hi))
            .map(|&(lo, hi)| format!("{lo:.17e},{hi:.17e}"))
            .collect();
        self.named_sets
            .insert(Self::FIT_RANGES_KEY.to_string(), encoded);
    }

    /// Retrieve explicit numeric fit ranges stored on this workspace.
    pub fn fit_ranges(&self) -> Vec<(f64, f64)> {
        self.named_set(Self::FIT_RANGES_KEY)
            .unwrap_or_default()
            .iter()
            .filter_map(|range| range.split_once(','))
            .filter_map(|(lo, hi)| parse_range(lo, hi))
            .collect()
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
