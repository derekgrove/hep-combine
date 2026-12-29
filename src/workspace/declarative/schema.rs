//! Single canonical schema registry for `RooPdfDef`, `RooFuncDef`, and HS3 `v0.2` distributions.
//!
//! This module is the single source of truth (`PAR-14`, `ARCH-08`, `ARCH-09`) shared across:
//! - Declarative TOML / JSON parsing and export (`toml_io`)
//! - Parametric HS3 `v0.2` JSON import and export (`hs3_io`)
//! - Workspace reference & DAG validation (`validate`)
//! - Human-readable workspace inspection (`inspect`)
//! - Binned HistFactory HS3 `v0.2` import and export (`crate::hs3`)
//!
//! Every `RooPdfDef` and `RooFuncDef` dispatch uses `#[deny(clippy::wildcard_enum_match_arm)]`
//! so adding a new variant triggers a compile-time error in every consumer until registered and
//! explicitly handled.

use serde_json::Value as JsonValue;

use crate::workspace::graph::{RooFuncDef, RooPdfDef};

/// Canonical HS3 specification version emitted by both parametric and binned exporters.
pub const HS3_VERSION: &str = "0.2";

// =============================================================================
// Canonical HS3 Distribution Type Constants (Shared by `hs3.rs` & `declarative`)
// =============================================================================

/// Binned HistFactory channel distribution (`src/hs3.rs`).
pub const HS3_DIST_HISTFACTORY: &str = "histfactory_dist";
/// Standard HS3 log-normal constraint distribution.
pub const HS3_DIST_LOGNORMAL: &str = "lognormal_dist";

pub const HS3_DIST_GAUSSIAN: &str = "gaussian_dist";
pub const HS3_DIST_NORMAL: &str = "normal_dist";
pub const HS3_DIST_CRYSTALBALL: &str = "crystalball_dist";
pub const HS3_DIST_DOUBLE_CRYSTALBALL: &str = "double_crystalball_dist";
pub const HS3_DIST_CRYSTALBALL_DOUBLE_SIDED: &str = "crystalball_double_sided_dist";
pub const HS3_DIST_CRYSTALBALL_DOUBLESIDED: &str = "crystalball_doublesided_dist";
pub const HS3_DIST_VOIGTIAN: &str = "voigtian_dist";
pub const HS3_DIST_BREITWIGNER: &str = "breitwigner_dist";
pub const HS3_DIST_LANDAU: &str = "landau_dist";
pub const HS3_DIST_ARGUS: &str = "argus_dist";
pub const HS3_DIST_EXPONENTIAL: &str = "exponential_dist";
pub const HS3_DIST_SUM_EXP: &str = "sum_exp_dist";
pub const HS3_DIST_POWER_LAW: &str = "power_law_dist";
pub const HS3_DIST_POWER: &str = "power_dist";
pub const HS3_DIST_LAURENT: &str = "laurent_dist";
pub const HS3_DIST_DIJET: &str = "dijet_dist";
pub const HS3_DIST_BERNSTEIN: &str = "bernstein_poly_dist";
pub const HS3_DIST_CHEBYSHEV: &str = "chebyshev_poly_dist";
pub const HS3_DIST_CHEBYCHEV: &str = "chebychev_poly_dist";
pub const HS3_DIST_POLYNOMIAL: &str = "polynomial_dist";
pub const HS3_DIST_GENERIC: &str = "generic_dist";
pub const HS3_DIST_HIST: &str = "hist_dist";
pub const HS3_DIST_HISTOGRAM: &str = "histogram_dist";
pub const HS3_DIST_PARAMETRIC_SHAPE_BIN: &str = "parametric_shape_bin_dist";
pub const HS3_DIST_MIXTURE: &str = "mixture_dist";
pub const HS3_DIST_SUM: &str = "sum_dist";
pub const HS3_DIST_EXTENDED: &str = "extended_dist";
pub const HS3_DIST_EXTEND: &str = "extend_dist";
pub const HS3_DIST_PRODUCT: &str = "product_dist";
pub const HS3_DIST_SIMULTANEOUS: &str = "simultaneous_dist";
pub const HS3_DIST_MULTI_PDF: &str = "multi_pdf_dist";
pub const HS3_DIST_BIFURCATED_GAUSSIAN: &str = "bifurcated_gaussian_dist";
pub const HS3_DIST_BIFUR_GAUSS: &str = "bifur_gauss_dist";
pub const HS3_DIST_BIFURKATED_GAUSSIAN: &str = "bifurkated_gaussian_dist";
pub const HS3_DIST_UNIFORM: &str = "uniform_dist";
pub const HS3_DIST_GAMMA: &str = "gamma_dist";
pub const HS3_DIST_POISSON: &str = "poisson_dist";
pub const HS3_DIST_PARAMETRIC_HIST: &str = "parametric_hist_dist";
pub const HS3_DIST_REAL_SUM: &str = "real_sum_dist";
pub const HS3_DIST_FFT_CONV: &str = "fft_conv_dist";
pub const HS3_DIST_FAST_VERTICAL_INTERP_HIST_2D: &str = "fast_vertical_interp_hist_2d_dist";
pub const HS3_DIST_MOD_Z: &str = "mod_z_dist";
pub const HS3_DIST_SUM_TWO_EXP: &str = "sum_two_exp_dist";
pub const HS3_DIST_ROO_LOGNORMAL: &str = "roolognormal_dist";
pub const HS3_DIST_NOVOSIBIRSK: &str = "novosibirsk_dist";
pub const HS3_DIST_JOHNSON: &str = "johnson_dist";
pub const HS3_DIST_EXP_PDF: &str = "exp_pdf_dist";
pub const HS3_DIST_POWER_LAW_PDF: &str = "power_law_pdf_dist";
pub const HS3_DIST_FAST_VERTICAL_INTERP_HIST: &str = "fast_vertical_interp_hist_dist";
pub const HS3_DIST_VERTICAL_INTERP: &str = "vertical_interp_dist";
pub const HS3_DIST_MULTIVAR_GAUSSIAN: &str = "multivar_gaussian_dist";
pub const HS3_DIST_UNSUPPORTED: &str = "unsupported_dist";

// =============================================================================
// PDF Kind, Structural Category, & Single Canonical Schema Table
// =============================================================================

/// Structural classification of a [`RooPdfDef`] node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PdfCategory {
    /// Leaf analytic probability density function.
    Analytic,
    /// Binned or histogram-backed template PDF.
    BinnedTemplate,
    /// Composite DAG node wrapping child PDFs or functions.
    Composite,
    /// Unrecognized external C++ class preserved for diagnostics.
    Unsupported,
}

/// Tag enum 1-to-1 with every [`RooPdfDef`] variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PdfKind {
    Gaussian,
    CrystalBall,
    DoubleCrystalBall,
    Voigtian,
    BreitWigner,
    Landau,
    Argus,
    Exponential,
    SumExp,
    PowerLaw,
    Laurent,
    Dijet,
    Bernstein,
    Chebychev,
    Polynomial,
    GenericPdf,
    HistPdf,
    ParametricShapeBinPdf,
    AddPdf,
    ExtendPdf,
    ProdPdf,
    Simultaneous,
    MultiPdf,
    BifurGauss,
    Uniform,
    Gamma,
    Poisson,
    ParametricHist,
    RealSumPdf,
    FftConv,
    FastVerticalInterpHistPdf2D,
    ModZ,
    SumTwoExp,
    Lognormal,
    Novosibirsk,
    Johnson,
    ExpPdf,
    PowerLawPdf,
    FastVerticalInterpHistPdf,
    VerticalInterpPdf,
    MultiVarGaussian,
    Unsupported,
}

/// Canonical schema metadata for a single [`RooPdfDef`] variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdfSchemaSpec {
    pub kind: PdfKind,
    /// Human-readable display name (e.g. `"Gaussian"`, `"DoubleCrystalBall"`).
    pub display_name: &'static str,
    /// Structural classification (`Analytic`, `BinnedTemplate`, `Composite`, `Unsupported`).
    pub category: PdfCategory,
    /// Canonical declarative TOML / JSON `kind` identifier.
    pub toml_kind: &'static str,
    /// All accepted lowercase declarative TOML / JSON `kind` aliases (includes `toml_kind`).
    pub toml_aliases: &'static [&'static str],
    /// Strictly allowed keys in declarative TOML / JSON (`deny_unknown_fields`).
    pub toml_allowed_keys: &'static [&'static str],
    /// Canonical HS3 `v0.2` `type` emitted by `export_hs3_json`.
    pub hs3_type: &'static str,
    /// All accepted lowercase HS3 / ROOT `type` aliases (includes `hs3_type`).
    pub hs3_aliases: &'static [&'static str],
    /// Strictly allowed keys in HS3 JSON distributions (`deny_unknown_fields`).
    pub hs3_allowed_keys: &'static [&'static str],
    /// Primary canonical parameter / field names for schema inspection.
    pub canonical_fields: &'static [&'static str],
}

/// Single authoritative registry table for all 42 [`RooPdfDef`] variants.
pub const PDF_SCHEMAS: &[PdfSchemaSpec] = &[
    PdfSchemaSpec {
        kind: PdfKind::Gaussian,
        display_name: "Gaussian",
        category: PdfCategory::Analytic,
        toml_kind: "gaussian",
        toml_aliases: &["gaussian", "gauss", "normal"],
        toml_allowed_keys: &["name", "kind", "x", "mean", "mu", "sigma"],
        hs3_type: HS3_DIST_GAUSSIAN,
        hs3_aliases: &[HS3_DIST_GAUSSIAN, HS3_DIST_NORMAL],
        hs3_allowed_keys: &["name", "type", "x", "mean", "mu", "sigma"],
        canonical_fields: &["x", "mean", "sigma"],
    },
    PdfSchemaSpec {
        kind: PdfKind::CrystalBall,
        display_name: "CrystalBall",
        category: PdfCategory::Analytic,
        toml_kind: "crystal_ball",
        toml_aliases: &["crystal_ball", "cb"],
        toml_allowed_keys: &[
            "name", "kind", "x", "m", "mean", "mu", "m0", "sigma", "alpha", "n",
        ],
        hs3_type: HS3_DIST_CRYSTALBALL,
        hs3_aliases: &[HS3_DIST_CRYSTALBALL],
        hs3_allowed_keys: &[
            "name", "type", "x", "m", "mean", "m0", "mu", "sigma", "alpha", "n",
        ],
        canonical_fields: &["x", "mean", "sigma", "alpha", "n"],
    },
    PdfSchemaSpec {
        kind: PdfKind::DoubleCrystalBall,
        display_name: "DoubleCrystalBall",
        category: PdfCategory::Analytic,
        toml_kind: "double_crystal_ball",
        toml_aliases: &["double_crystal_ball", "dcb", "double_cb"],
        toml_allowed_keys: &[
            "name", "kind", "x", "m", "mean", "mu", "x0", "m0", "sigma", "sigma_l", "sigma_L",
            "width", "sigma_r", "sigma_R", "alpha_l", "alpha_L", "alpha1", "n_l", "n_L", "n1",
            "alpha_r", "alpha_R", "alpha2", "n_r", "n_R", "n2",
        ],
        hs3_type: HS3_DIST_DOUBLE_CRYSTALBALL,
        hs3_aliases: &[
            HS3_DIST_DOUBLE_CRYSTALBALL,
            HS3_DIST_CRYSTALBALL_DOUBLE_SIDED,
            HS3_DIST_CRYSTALBALL_DOUBLESIDED,
        ],
        hs3_allowed_keys: &[
            "name", "type", "x", "m", "mean", "m0", "x0", "mu", "sigma", "sigma_l", "sigma_L",
            "width", "sigma_r", "sigma_R", "alpha_l", "alpha_L", "alpha1", "n_l", "n_L", "n1",
            "alpha_r", "alpha_R", "alpha2", "n_r", "n_R", "n2",
        ],
        canonical_fields: &["x", "mean", "sigma", "alpha_l", "n_l", "alpha_r", "n_r"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Voigtian,
        display_name: "Voigtian",
        category: PdfCategory::Analytic,
        toml_kind: "voigtian",
        toml_aliases: &["voigtian", "voigt"],
        toml_allowed_keys: &["name", "kind", "x", "mean", "mu", "width", "gamma", "sigma"],
        hs3_type: HS3_DIST_VOIGTIAN,
        hs3_aliases: &[HS3_DIST_VOIGTIAN],
        hs3_allowed_keys: &["name", "type", "x", "mean", "mu", "width", "gamma", "sigma"],
        canonical_fields: &["x", "mean", "width", "sigma"],
    },
    PdfSchemaSpec {
        kind: PdfKind::BreitWigner,
        display_name: "BreitWigner",
        category: PdfCategory::Analytic,
        toml_kind: "breit_wigner",
        toml_aliases: &["breit_wigner", "bw", "cauchy"],
        toml_allowed_keys: &["name", "kind", "x", "mean", "mu", "width", "gamma"],
        hs3_type: HS3_DIST_BREITWIGNER,
        hs3_aliases: &[HS3_DIST_BREITWIGNER],
        hs3_allowed_keys: &["name", "type", "x", "mean", "mu", "width", "gamma"],
        canonical_fields: &["x", "mean", "width"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Landau,
        display_name: "Landau",
        category: PdfCategory::Analytic,
        toml_kind: "landau",
        toml_aliases: &["landau"],
        toml_allowed_keys: &["name", "kind", "x", "mean", "mu", "mpv", "sigma"],
        hs3_type: HS3_DIST_LANDAU,
        hs3_aliases: &[HS3_DIST_LANDAU],
        hs3_allowed_keys: &["name", "type", "x", "mean", "mu", "mpv", "sigma"],
        canonical_fields: &["x", "mean", "sigma"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Argus,
        display_name: "Argus",
        category: PdfCategory::Analytic,
        toml_kind: "argus",
        toml_aliases: &["argus"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "m",
            "mass",
            "m0",
            "resonance",
            "c",
            "slope",
            "p",
            "power",
        ],
        hs3_type: HS3_DIST_ARGUS,
        hs3_aliases: &[HS3_DIST_ARGUS],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "m",
            "mass",
            "m0",
            "resonance",
            "c",
            "slope",
            "p",
            "power",
        ],
        canonical_fields: &["x", "m0", "c", "p"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Exponential,
        display_name: "Exponential",
        category: PdfCategory::Analytic,
        toml_kind: "exponential",
        toml_aliases: &["exponential", "exp"],
        toml_allowed_keys: &["name", "kind", "x", "lambda", "c", "slope", "negate"],
        hs3_type: HS3_DIST_EXPONENTIAL,
        hs3_aliases: &[HS3_DIST_EXPONENTIAL],
        hs3_allowed_keys: &["name", "type", "x", "c", "lambda", "negate"],
        canonical_fields: &["x", "lambda"],
    },
    PdfSchemaSpec {
        kind: PdfKind::SumExp,
        display_name: "SumExp",
        category: PdfCategory::Analytic,
        toml_kind: "sum_exp",
        toml_aliases: &["sum_exp", "sum_exponential"],
        toml_allowed_keys: &["name", "kind", "x", "terms"],
        hs3_type: HS3_DIST_SUM_EXP,
        hs3_aliases: &[HS3_DIST_SUM_EXP],
        hs3_allowed_keys: &["name", "type", "x", "terms"],
        canonical_fields: &["x", "terms"],
    },
    PdfSchemaSpec {
        kind: PdfKind::PowerLaw,
        display_name: "PowerLaw",
        category: PdfCategory::Analytic,
        toml_kind: "power_law",
        toml_aliases: &["power_law", "power"],
        toml_allowed_keys: &["name", "kind", "x", "exponent", "c", "alpha"],
        hs3_type: HS3_DIST_POWER_LAW,
        hs3_aliases: &[HS3_DIST_POWER_LAW, HS3_DIST_POWER],
        hs3_allowed_keys: &["name", "type", "x", "exponent", "c", "alpha"],
        canonical_fields: &["x", "exponent"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Laurent,
        display_name: "Laurent",
        category: PdfCategory::Analytic,
        toml_kind: "laurent",
        toml_aliases: &["laurent"],
        toml_allowed_keys: &["name", "kind", "x", "terms"],
        hs3_type: HS3_DIST_LAURENT,
        hs3_aliases: &[HS3_DIST_LAURENT],
        hs3_allowed_keys: &["name", "type", "x", "terms"],
        canonical_fields: &["x", "terms"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Dijet,
        display_name: "Dijet",
        category: PdfCategory::Analytic,
        toml_kind: "dijet",
        toml_aliases: &["dijet"],
        toml_allowed_keys: &["name", "kind", "x", "sqrt_s", "params", "coeffs"],
        hs3_type: HS3_DIST_DIJET,
        hs3_aliases: &[HS3_DIST_DIJET],
        hs3_allowed_keys: &["name", "type", "x", "sqrt_s", "params", "coefficients"],
        canonical_fields: &["x", "sqrt_s", "params"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Bernstein,
        display_name: "Bernstein",
        category: PdfCategory::Analytic,
        toml_kind: "bernstein",
        toml_aliases: &["bernstein"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "coeffs",
            "coefficients",
            "xmin",
            "xmax",
            "squared",
            "implicit_c0",
        ],
        hs3_type: HS3_DIST_BERNSTEIN,
        hs3_aliases: &[HS3_DIST_BERNSTEIN],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "coefficients",
            "coeffs",
            "xmin",
            "xmax",
            "squared",
            "implicit_c0",
        ],
        canonical_fields: &["x", "coeffs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Chebychev,
        display_name: "Chebychev",
        category: PdfCategory::Analytic,
        toml_kind: "chebychev",
        toml_aliases: &["chebychev", "chebyshev"],
        toml_allowed_keys: &["name", "kind", "x", "coeffs", "coefficients"],
        hs3_type: HS3_DIST_CHEBYSHEV,
        hs3_aliases: &[HS3_DIST_CHEBYSHEV, HS3_DIST_CHEBYCHEV],
        hs3_allowed_keys: &["name", "type", "x", "coefficients", "coeffs"],
        canonical_fields: &["x", "coeffs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Polynomial,
        display_name: "Polynomial",
        category: PdfCategory::Analytic,
        toml_kind: "polynomial",
        toml_aliases: &["polynomial", "poly"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "coeffs",
            "coefficients",
            "lowest_order",
        ],
        hs3_type: HS3_DIST_POLYNOMIAL,
        hs3_aliases: &[HS3_DIST_POLYNOMIAL],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "coefficients",
            "coeffs",
            "lowest_order",
        ],
        canonical_fields: &["x", "coeffs", "lowest_order"],
    },
    PdfSchemaSpec {
        kind: PdfKind::GenericPdf,
        display_name: "GenericPdf",
        category: PdfCategory::Analytic,
        toml_kind: "generic",
        toml_aliases: &["generic", "generic_pdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "formula",
            "expr",
            "expression",
            "dependents",
            "args",
            "vars",
            "observables",
        ],
        hs3_type: HS3_DIST_GENERIC,
        hs3_aliases: &[
            HS3_DIST_GENERIC,
            "cms::ggzz_background_dist",
            "cms::qqzz_background_dist",
        ],
        hs3_allowed_keys: &[
            "name",
            "type",
            "expression",
            "formula",
            "dependents",
            "args",
            "parameters",
            "observables",
            "m4l",
            "a1",
            "a2",
            "a3",
            "a4",
        ],
        canonical_fields: &["formula", "dependents"],
    },
    PdfSchemaSpec {
        kind: PdfKind::HistPdf,
        display_name: "HistPdf",
        category: PdfCategory::BinnedTemplate,
        toml_kind: "hist",
        toml_aliases: &["hist", "hist_pdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "observables",
            "observable",
            "x",
            "data_hist",
            "hist",
            "data",
            "interpolation_order",
        ],
        hs3_type: HS3_DIST_HIST,
        hs3_aliases: &[HS3_DIST_HIST, HS3_DIST_HISTOGRAM],
        hs3_allowed_keys: &[
            "name",
            "type",
            "observables",
            "axes",
            "x",
            "data",
            "data_hist",
            "interpolation_order",
        ],
        canonical_fields: &["observables", "data_hist", "interpolation_order"],
    },
    PdfSchemaSpec {
        kind: PdfKind::ParametricShapeBinPdf,
        display_name: "ParametricShapeBinPdf",
        category: PdfCategory::Composite,
        toml_kind: "parametric_shape_bin",
        toml_aliases: &["parametric_shape_bin", "parametric_shape_bin_pdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "pdf",
            "observable",
            "x",
            "bin_edges",
            "edges",
        ],
        hs3_type: HS3_DIST_PARAMETRIC_SHAPE_BIN,
        hs3_aliases: &[HS3_DIST_PARAMETRIC_SHAPE_BIN],
        hs3_allowed_keys: &[
            "name",
            "type",
            "pdf",
            "observable",
            "x",
            "bin_edges",
            "edges",
        ],
        canonical_fields: &["pdf", "observable", "bin_edges"],
    },
    PdfSchemaSpec {
        kind: PdfKind::AddPdf,
        display_name: "AddPdf",
        category: PdfCategory::Composite,
        toml_kind: "add",
        toml_aliases: &["add", "add_pdf", "sum"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "pdfs",
            "summands",
            "coeffs",
            "coefficients",
            "yields",
            "fractions",
            "recursive",
            "extended",
            "ref_coef_range_name",
        ],
        hs3_type: HS3_DIST_MIXTURE,
        hs3_aliases: &[HS3_DIST_MIXTURE, HS3_DIST_SUM],
        hs3_allowed_keys: &[
            "name",
            "type",
            "summands",
            "pdfs",
            "coefficients",
            "coeffs",
            "recursive",
            "extended",
            "ref_coef_range_name",
        ],
        canonical_fields: &["pdfs", "coeffs", "recursive", "extended"],
    },
    PdfSchemaSpec {
        kind: PdfKind::ExtendPdf,
        display_name: "ExtendPdf",
        category: PdfCategory::Composite,
        toml_kind: "extend",
        toml_aliases: &["extend", "extend_pdf", "extended"],
        toml_allowed_keys: &["name", "kind", "pdf", "norm", "yield", "n", "range_name"],
        hs3_type: HS3_DIST_EXTENDED,
        hs3_aliases: &[HS3_DIST_EXTENDED, HS3_DIST_EXTEND],
        hs3_allowed_keys: &["name", "type", "pdf", "norm", "yield", "n", "range_name"],
        canonical_fields: &["pdf", "norm"],
    },
    PdfSchemaSpec {
        kind: PdfKind::ProdPdf,
        display_name: "ProdPdf",
        category: PdfCategory::Composite,
        toml_kind: "prod",
        toml_aliases: &["prod", "prod_pdf", "product"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "pdfs",
            "factors",
            "conditional_obs",
            "conditional_observables",
        ],
        hs3_type: HS3_DIST_PRODUCT,
        hs3_aliases: &[HS3_DIST_PRODUCT],
        hs3_allowed_keys: &[
            "name",
            "type",
            "factors",
            "pdfs",
            "conditional_observables",
            "conditional_obs",
        ],
        canonical_fields: &["pdfs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Simultaneous,
        display_name: "Simultaneous",
        category: PdfCategory::Composite,
        toml_kind: "simultaneous",
        toml_aliases: &["simultaneous", "simul"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "index_cat",
            "category",
            "cat",
            "channels",
            "channel_pdfs",
        ],
        hs3_type: HS3_DIST_SIMULTANEOUS,
        hs3_aliases: &[HS3_DIST_SIMULTANEOUS],
        hs3_allowed_keys: &[
            "name",
            "type",
            "index_cat",
            "category",
            "channels",
            "channel_pdfs",
        ],
        canonical_fields: &["index_cat", "channel_pdfs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::MultiPdf,
        display_name: "MultiPdf",
        category: PdfCategory::Composite,
        toml_kind: "multi_pdf",
        toml_aliases: &["multi_pdf", "multipdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "cat",
            "category",
            "index_cat",
            "pdfs",
            "correction",
            "c_factor",
            "penalty",
            "per_pdf_corrections",
            "corrections",
            "ndof",
        ],
        hs3_type: HS3_DIST_MULTI_PDF,
        hs3_aliases: &[HS3_DIST_MULTI_PDF],
        hs3_allowed_keys: &[
            "name",
            "type",
            "category",
            "cat",
            "index_cat",
            "pdfs",
            "summands",
            "correction",
            "c_factor",
            "per_pdf_corrections",
        ],
        canonical_fields: &["cat", "pdfs", "correction"],
    },
    PdfSchemaSpec {
        kind: PdfKind::BifurGauss,
        display_name: "BifurGauss",
        category: PdfCategory::Analytic,
        toml_kind: "bifur_gauss",
        toml_aliases: &["bifur_gauss", "bifurcated_gaussian"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "mean",
            "mu",
            "sigma_l",
            "sigma_L",
            "sigmaL",
            "sigma_down",
            "sigma_r",
            "sigma_R",
            "sigmaR",
            "sigma_up",
        ],
        hs3_type: HS3_DIST_BIFURCATED_GAUSSIAN,
        hs3_aliases: &[
            HS3_DIST_BIFURCATED_GAUSSIAN,
            HS3_DIST_BIFUR_GAUSS,
            HS3_DIST_BIFURKATED_GAUSSIAN,
        ],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "mean",
            "mu",
            "sigma_l",
            "sigma_L",
            "sigmaL",
            "sigma_down",
            "sigma_r",
            "sigma_R",
            "sigmaR",
            "sigma_up",
        ],
        canonical_fields: &["x", "mean", "sigma_l", "sigma_r"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Uniform,
        display_name: "Uniform",
        category: PdfCategory::Analytic,
        toml_kind: "uniform",
        toml_aliases: &["uniform"],
        toml_allowed_keys: &["name", "kind", "observables", "observable", "x"],
        hs3_type: HS3_DIST_UNIFORM,
        hs3_aliases: &[HS3_DIST_UNIFORM],
        hs3_allowed_keys: &["name", "type", "observables", "observable", "x"],
        canonical_fields: &["observables"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Gamma,
        display_name: "Gamma",
        category: PdfCategory::Analytic,
        toml_kind: "gamma",
        toml_aliases: &["gamma"],
        toml_allowed_keys: &["name", "kind", "x", "gamma", "beta", "mu", "mean"],
        hs3_type: HS3_DIST_GAMMA,
        hs3_aliases: &[HS3_DIST_GAMMA],
        hs3_allowed_keys: &["name", "type", "x", "gamma", "beta", "mu", "mean"],
        canonical_fields: &["x", "gamma", "beta", "mu"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Poisson,
        display_name: "Poisson",
        category: PdfCategory::Analytic,
        toml_kind: "poisson",
        toml_aliases: &["poisson"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "k",
            "n",
            "mean",
            "mu",
            "rate",
            "lambda",
            "no_rounding",
            "integer",
            "protect_negative",
        ],
        hs3_type: HS3_DIST_POISSON,
        hs3_aliases: &[HS3_DIST_POISSON],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "k",
            "n",
            "mean",
            "rate",
            "lambda",
            "mu",
            "no_rounding",
            "integer",
            "protect_negative",
        ],
        canonical_fields: &["x", "mean"],
    },
    PdfSchemaSpec {
        kind: PdfKind::ParametricHist,
        display_name: "ParametricHist",
        category: PdfCategory::BinnedTemplate,
        toml_kind: "parametric_hist",
        toml_aliases: &["parametric_hist", "parametric_hist_pdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "pars",
            "bin_edges",
            "edges",
            "morph_coeffs",
            "smooth_region",
            "morph_diffs",
            "morph_sums",
        ],
        hs3_type: HS3_DIST_PARAMETRIC_HIST,
        hs3_aliases: &[HS3_DIST_PARAMETRIC_HIST],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "pars",
            "bin_edges",
            "edges",
            "morph_coeffs",
            "smooth_region",
            "morph_diffs",
            "morph_sums",
        ],
        canonical_fields: &["x", "pars", "bin_edges"],
    },
    PdfSchemaSpec {
        kind: PdfKind::RealSumPdf,
        display_name: "RealSumPdf",
        category: PdfCategory::Composite,
        toml_kind: "real_sum",
        toml_aliases: &["real_sum", "real_sum_pdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "funcs",
            "samples",
            "coeffs",
            "coefficients",
            "extended",
            "do_floor",
        ],
        hs3_type: HS3_DIST_REAL_SUM,
        hs3_aliases: &[HS3_DIST_REAL_SUM],
        hs3_allowed_keys: &[
            "name",
            "type",
            "funcs",
            "samples",
            "coeffs",
            "coefficients",
            "extended",
            "do_floor",
        ],
        canonical_fields: &["funcs", "coeffs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::FftConv,
        display_name: "FftConv",
        category: PdfCategory::Composite,
        toml_kind: "fft_conv",
        toml_aliases: &["fft_conv", "fft_conv_pdf", "roofftconv"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "observable",
            "pdf1",
            "physics",
            "pdf2",
            "resolution",
            "buffer_fraction",
            "buf_frac",
            "buffer_strategy",
            "buf_strat",
            "n_bins",
            "bins",
            "shift1",
            "shift2",
            "cache_obs",
        ],
        hs3_type: HS3_DIST_FFT_CONV,
        hs3_aliases: &[HS3_DIST_FFT_CONV],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "observable",
            "pdf1",
            "physics",
            "pdf2",
            "resolution",
            "buffer_fraction",
            "buffer_strategy",
            "n_bins",
            "shift1",
            "shift2",
            "cache_obs",
        ],
        canonical_fields: &["x", "pdf1", "pdf2"],
    },
    PdfSchemaSpec {
        kind: PdfKind::FastVerticalInterpHistPdf2D,
        display_name: "FastVerticalInterpHistPdf2D",
        category: PdfCategory::BinnedTemplate,
        toml_kind: "fast_vertical_interp_hist_2d",
        toml_aliases: &[
            "fast_vertical_interp_hist_2d",
            "fast_vertical_interp_hist_pdf_2d",
            "morph_hist_2d",
        ],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "y",
            "coefs",
            "coeffs",
            "funcs",
            "pdfs",
            "smooth_region",
            "smooth_algo",
            "conditional",
            "x_edges",
            "y_edges",
            "nominal",
            "morph_diffs",
            "morph_sums",
        ],
        hs3_type: HS3_DIST_FAST_VERTICAL_INTERP_HIST_2D,
        hs3_aliases: &[
            HS3_DIST_FAST_VERTICAL_INTERP_HIST_2D,
            "cms::fastverticalinterphistpdf2d2",
        ],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "y",
            "coefs",
            "coefficients",
            "coefList",
            "funcs",
            "pdfs",
            "smooth_region",
            "smooth_algo",
            "conditional",
            "x_edges",
            "y_edges",
            "nominal",
            "morph_diffs",
            "morph_sums",
        ],
        canonical_fields: &["x", "y", "coefs", "funcs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::ModZ,
        display_name: "ModZ",
        category: PdfCategory::Analytic,
        toml_kind: "mod_z",
        toml_aliases: &["mod_z", "modz", "roomodz", "bwz", "bwz_redux"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "a",
            "b",
            "c",
            "m",
            "w",
            "bern_coeffs",
            "coefficients",
            "xmin",
            "xmax",
        ],
        hs3_type: HS3_DIST_MOD_Z,
        hs3_aliases: &[HS3_DIST_MOD_Z],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "a",
            "b",
            "c",
            "m",
            "w",
            "bern_coeffs",
            "coefficients",
            "xmin",
            "xmax",
        ],
        canonical_fields: &["x", "a"],
    },
    PdfSchemaSpec {
        kind: PdfKind::SumTwoExp,
        display_name: "SumTwoExp",
        category: PdfCategory::Analytic,
        toml_kind: "sum_two_exp",
        toml_aliases: &["sum_two_exp", "sum_two_exp_pdf", "roosumtwoexp"],
        toml_allowed_keys: &[
            "name", "kind", "x", "a1", "a2", "f", "frac", "fraction", "m", "offset",
        ],
        hs3_type: HS3_DIST_SUM_TWO_EXP,
        hs3_aliases: &[HS3_DIST_SUM_TWO_EXP],
        hs3_allowed_keys: &[
            "name", "type", "x", "a1", "a2", "f", "fraction", "m", "offset",
        ],
        canonical_fields: &["x", "a1", "a2", "f"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Lognormal,
        display_name: "Lognormal",
        category: PdfCategory::Analytic,
        toml_kind: "lognormal",
        toml_aliases: &["lognormal", "roolognormal", "log_normal"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "m0",
            "mu",
            "median",
            "k",
            "sigma",
            "use_standard_parametrization",
            "standard",
        ],
        hs3_type: HS3_DIST_ROO_LOGNORMAL,
        hs3_aliases: &[HS3_DIST_ROO_LOGNORMAL, "lognormal_pdf_dist"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "m0",
            "mu",
            "median",
            "k",
            "sigma",
            "use_standard_parametrization",
            "standard",
        ],
        canonical_fields: &["x", "m0", "k"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Novosibirsk,
        display_name: "Novosibirsk",
        category: PdfCategory::Analytic,
        toml_kind: "novosibirsk",
        toml_aliases: &["novosibirsk", "roonovosibirsk"],
        toml_allowed_keys: &[
            "name", "kind", "x", "peak", "mean", "mu", "width", "sigma", "tail",
        ],
        hs3_type: HS3_DIST_NOVOSIBIRSK,
        hs3_aliases: &[HS3_DIST_NOVOSIBIRSK],
        hs3_allowed_keys: &[
            "name", "type", "x", "peak", "mean", "mu", "width", "sigma", "tail",
        ],
        canonical_fields: &["x", "peak", "width", "tail"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Johnson,
        display_name: "Johnson",
        category: PdfCategory::Analytic,
        toml_kind: "johnson",
        toml_aliases: &["johnson", "roojohnson", "johnson_su"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "mass",
            "mu",
            "lambda",
            "gamma",
            "delta",
            "mass_threshold",
        ],
        hs3_type: HS3_DIST_JOHNSON,
        hs3_aliases: &[HS3_DIST_JOHNSON, "johnson_su_dist"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "mass",
            "mu",
            "lambda",
            "gamma",
            "delta",
            "mass_threshold",
        ],
        canonical_fields: &["x", "mu", "lambda", "gamma", "delta"],
    },
    PdfSchemaSpec {
        kind: PdfKind::ExpPdf,
        display_name: "ExpPdf",
        category: PdfCategory::Analytic,
        toml_kind: "exp_pdf",
        toml_aliases: &["exp_pdf", "rooexp", "roo_exp_pdf"],
        toml_allowed_keys: &["name", "kind", "x", "a1", "lambda", "c", "m", "offset"],
        hs3_type: HS3_DIST_EXP_PDF,
        hs3_aliases: &[HS3_DIST_EXP_PDF, "rooexp_dist"],
        hs3_allowed_keys: &["name", "type", "x", "a1", "lambda", "c", "m", "offset"],
        canonical_fields: &["x", "a1"],
    },
    PdfSchemaSpec {
        kind: PdfKind::PowerLawPdf,
        display_name: "PowerLawPdf",
        category: PdfCategory::Analytic,
        toml_kind: "power_law_pdf",
        toml_aliases: &["power_law_pdf", "roopowerlaw", "roo_power_law_pdf"],
        toml_allowed_keys: &[
            "name", "kind", "x", "exponent", "a1", "c", "alpha", "m", "offset",
        ],
        hs3_type: HS3_DIST_POWER_LAW_PDF,
        hs3_aliases: &[HS3_DIST_POWER_LAW_PDF, "roopowerlaw_dist"],
        hs3_allowed_keys: &[
            "name", "type", "x", "exponent", "a1", "c", "alpha", "m", "offset",
        ],
        canonical_fields: &["x", "exponent"],
    },
    PdfSchemaSpec {
        kind: PdfKind::FastVerticalInterpHistPdf,
        display_name: "FastVerticalInterpHistPdf",
        category: PdfCategory::BinnedTemplate,
        toml_kind: "fast_vertical_interp_hist",
        toml_aliases: &[
            "fast_vertical_interp_hist",
            "fast_vertical_interp_hist_pdf",
            "fast_vertical_interp_hist_pdf2",
            "vertical_interp_hist_pdf",
        ],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "coefs",
            "coeffs",
            "funcs",
            "pdfs",
            "smooth_region",
            "smooth_algo",
            "edges",
            "bin_edges",
            "nominal",
            "morph_diffs",
            "morph_sums",
        ],
        hs3_type: HS3_DIST_FAST_VERTICAL_INTERP_HIST,
        hs3_aliases: &[
            HS3_DIST_FAST_VERTICAL_INTERP_HIST,
            "fast_vertical_interp_hist_pdf2_dist",
            "cms::fastverticalinterphistpdf2",
        ],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "coefs",
            "coefficients",
            "coefList",
            "funcs",
            "pdfs",
            "smooth_region",
            "smooth_algo",
            "edges",
            "bin_edges",
            "nominal",
            "morph_diffs",
            "morph_sums",
        ],
        canonical_fields: &["x", "coefs", "funcs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::VerticalInterpPdf,
        display_name: "VerticalInterpPdf",
        category: PdfCategory::Composite,
        toml_kind: "vertical_interp",
        toml_aliases: &["vertical_interp", "vertical_interp_pdf"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "funcs",
            "pdfs",
            "coefs",
            "coeffs",
            "quadratic_region",
            "smooth_region",
            "quadratic_algo",
            "smooth_algo",
            "pdf_floor",
            "integral_floor",
        ],
        hs3_type: HS3_DIST_VERTICAL_INTERP,
        hs3_aliases: &[HS3_DIST_VERTICAL_INTERP, "vertical_interp_pdf_dist"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "funcs",
            "pdfs",
            "coefs",
            "coefficients",
            "quadratic_region",
            "smooth_region",
            "quadratic_algo",
            "smooth_algo",
            "pdf_floor",
            "integral_floor",
        ],
        canonical_fields: &["funcs", "coefs"],
    },
    PdfSchemaSpec {
        kind: PdfKind::MultiVarGaussian,
        display_name: "MultiVarGaussian",
        category: PdfCategory::Analytic,
        toml_kind: "multivar_gaussian",
        toml_aliases: &["multivar_gaussian", "multivariate_gaussian", "mvg"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "vars",
            "mu",
            "mean",
            "means",
            "cov",
            "covariance",
            "precision",
            "inv_cov",
        ],
        hs3_type: HS3_DIST_MULTIVAR_GAUSSIAN,
        hs3_aliases: &[HS3_DIST_MULTIVAR_GAUSSIAN, "multivariate_normal_dist"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "vars",
            "mu",
            "mean",
            "means",
            "cov",
            "covariance",
            "precision",
            "inv_cov",
        ],
        canonical_fields: &["x", "mu", "cov"],
    },
    PdfSchemaSpec {
        kind: PdfKind::Unsupported,
        display_name: "Unsupported",
        category: PdfCategory::Unsupported,
        toml_kind: "unsupported",
        toml_aliases: &["unsupported", "unsupported_pdf"],
        toml_allowed_keys: &["name", "kind", "class_name", "servers"],
        hs3_type: HS3_DIST_UNSUPPORTED,
        hs3_aliases: &[HS3_DIST_UNSUPPORTED],
        hs3_allowed_keys: &["name", "type", "class_name", "servers"],
        canonical_fields: &["class_name", "servers"],
    },
];

impl PdfKind {
    /// Classify a [`RooPdfDef`] into its canonical [`PdfKind`] (exhaustive — no wildcards).
    #[deny(clippy::wildcard_enum_match_arm)]
    pub fn of_def(pdef: &RooPdfDef) -> Self {
        match pdef {
            RooPdfDef::Gaussian { .. } => Self::Gaussian,
            RooPdfDef::CrystalBall { .. } => Self::CrystalBall,
            RooPdfDef::DoubleCrystalBall { .. } => Self::DoubleCrystalBall,
            RooPdfDef::Voigtian { .. } => Self::Voigtian,
            RooPdfDef::BreitWigner { .. } => Self::BreitWigner,
            RooPdfDef::Landau { .. } => Self::Landau,
            RooPdfDef::Argus { .. } => Self::Argus,
            RooPdfDef::Exponential { .. } => Self::Exponential,
            RooPdfDef::SumExp { .. } => Self::SumExp,
            RooPdfDef::PowerLaw { .. } => Self::PowerLaw,
            RooPdfDef::Laurent { .. } => Self::Laurent,
            RooPdfDef::Dijet { .. } => Self::Dijet,
            RooPdfDef::Bernstein { .. } => Self::Bernstein,
            RooPdfDef::Chebychev { .. } => Self::Chebychev,
            RooPdfDef::Polynomial { .. } => Self::Polynomial,
            RooPdfDef::GenericPdf { .. } => Self::GenericPdf,
            RooPdfDef::HistPdf { .. } => Self::HistPdf,
            RooPdfDef::ParametricShapeBinPdf { .. } => Self::ParametricShapeBinPdf,
            RooPdfDef::AddPdf { .. } => Self::AddPdf,
            RooPdfDef::ExtendPdf { .. } => Self::ExtendPdf,
            RooPdfDef::ProdPdf { .. } => Self::ProdPdf,
            RooPdfDef::Simultaneous { .. } => Self::Simultaneous,
            RooPdfDef::MultiPdf { .. } => Self::MultiPdf,
            RooPdfDef::BifurGauss { .. } => Self::BifurGauss,
            RooPdfDef::Uniform { .. } => Self::Uniform,
            RooPdfDef::Gamma { .. } => Self::Gamma,
            RooPdfDef::Poisson { .. } => Self::Poisson,
            RooPdfDef::ParametricHist { .. } => Self::ParametricHist,
            RooPdfDef::RealSumPdf { .. } => Self::RealSumPdf,
            RooPdfDef::FftConv { .. } => Self::FftConv,
            RooPdfDef::FastVerticalInterpHistPdf2D { .. } => Self::FastVerticalInterpHistPdf2D,
            RooPdfDef::ModZ { .. } => Self::ModZ,
            RooPdfDef::SumTwoExp { .. } => Self::SumTwoExp,
            RooPdfDef::Lognormal { .. } => Self::Lognormal,
            RooPdfDef::Novosibirsk { .. } => Self::Novosibirsk,
            RooPdfDef::Johnson { .. } => Self::Johnson,
            RooPdfDef::ExpPdf { .. } => Self::ExpPdf,
            RooPdfDef::PowerLawPdf { .. } => Self::PowerLawPdf,
            RooPdfDef::FastVerticalInterpHistPdf { .. } => Self::FastVerticalInterpHistPdf,
            RooPdfDef::VerticalInterpPdf { .. } => Self::VerticalInterpPdf,
            RooPdfDef::MultiVarGaussian { .. } => Self::MultiVarGaussian,
            RooPdfDef::Unsupported { .. } => Self::Unsupported,
        }
    }

    /// Look up the [`PdfSchemaSpec`] entry for this [`PdfKind`] (exhaustive — no wildcards).
    #[deny(clippy::wildcard_enum_match_arm)]
    pub const fn spec(self) -> &'static PdfSchemaSpec {
        let idx = match self {
            Self::Gaussian => 0,
            Self::CrystalBall => 1,
            Self::DoubleCrystalBall => 2,
            Self::Voigtian => 3,
            Self::BreitWigner => 4,
            Self::Landau => 5,
            Self::Argus => 6,
            Self::Exponential => 7,
            Self::SumExp => 8,
            Self::PowerLaw => 9,
            Self::Laurent => 10,
            Self::Dijet => 11,
            Self::Bernstein => 12,
            Self::Chebychev => 13,
            Self::Polynomial => 14,
            Self::GenericPdf => 15,
            Self::HistPdf => 16,
            Self::ParametricShapeBinPdf => 17,
            Self::AddPdf => 18,
            Self::ExtendPdf => 19,
            Self::ProdPdf => 20,
            Self::Simultaneous => 21,
            Self::MultiPdf => 22,
            Self::BifurGauss => 23,
            Self::Uniform => 24,
            Self::Gamma => 25,
            Self::Poisson => 26,
            Self::ParametricHist => 27,
            Self::RealSumPdf => 28,
            Self::FftConv => 29,
            Self::FastVerticalInterpHistPdf2D => 30,
            Self::ModZ => 31,
            Self::SumTwoExp => 32,
            Self::Lognormal => 33,
            Self::Novosibirsk => 34,
            Self::Johnson => 35,
            Self::ExpPdf => 36,
            Self::PowerLawPdf => 37,
            Self::FastVerticalInterpHistPdf => 38,
            Self::VerticalInterpPdf => 39,
            Self::MultiVarGaussian => 40,
            Self::Unsupported => 41,
        };
        &PDF_SCHEMAS[idx]
    }

    /// Resolve a declarative TOML / JSON `kind` string (case-insensitive) to a [`PdfKind`].
    pub fn from_toml_kind(raw: &str) -> Option<Self> {
        let lower = raw.to_ascii_lowercase();
        PDF_SCHEMAS
            .iter()
            .find(|spec| spec.toml_aliases.iter().any(|&a| a == lower))
            .map(|spec| spec.kind)
    }

    /// Resolve an HS3 `v0.2` / ROOT `type` string (case-insensitive) to a [`PdfKind`].
    pub fn from_hs3_type(raw: &str) -> Option<Self> {
        let lower = raw.to_ascii_lowercase();
        PDF_SCHEMAS
            .iter()
            .find(|spec| spec.hs3_aliases.iter().any(|&a| a == lower))
            .map(|spec| spec.kind)
    }

    /// All registered [`PdfSchemaSpec`] entries.
    pub const fn all() -> &'static [PdfSchemaSpec] {
        PDF_SCHEMAS
    }

    pub const fn display_name(self) -> &'static str {
        self.spec().display_name
    }

    pub const fn category(self) -> PdfCategory {
        self.spec().category
    }

    pub const fn toml_kind(self) -> &'static str {
        self.spec().toml_kind
    }

    pub const fn toml_allowed_keys(self) -> &'static [&'static str] {
        self.spec().toml_allowed_keys
    }

    pub const fn hs3_type(self) -> &'static str {
        self.spec().hs3_type
    }

    pub const fn hs3_allowed_keys(self) -> &'static [&'static str] {
        self.spec().hs3_allowed_keys
    }
}

/// Exhaustive child-node extractor for PDF DAG traversal and acyclicity validation.
///
/// Uses `#[deny(clippy::wildcard_enum_match_arm)]` so new composite `RooPdfDef` variants cannot be
/// silently skipped by reachability or cycle detection.
#[deny(clippy::wildcard_enum_match_arm)]
pub(crate) fn pdf_children(pdef: &RooPdfDef) -> Vec<&str> {
    match pdef {
        RooPdfDef::AddPdf { pdfs, .. }
        | RooPdfDef::ProdPdf { pdfs, .. }
        | RooPdfDef::MultiPdf { pdfs, .. } => pdfs.iter().map(String::as_str).collect(),
        RooPdfDef::ExtendPdf { pdf, .. } | RooPdfDef::ParametricShapeBinPdf { pdf, .. } => {
            vec![pdf.as_str()]
        }
        RooPdfDef::Simultaneous { channel_pdfs, .. } => {
            channel_pdfs.iter().map(|(_, p)| p.as_str()).collect()
        }
        RooPdfDef::RealSumPdf { funcs, .. } => funcs.iter().map(String::as_str).collect(),
        RooPdfDef::FftConv { pdf1, pdf2, .. } => vec![pdf1.as_str(), pdf2.as_str()],
        RooPdfDef::FastVerticalInterpHistPdf2D { funcs, .. }
        | RooPdfDef::FastVerticalInterpHistPdf { funcs, .. }
        | RooPdfDef::VerticalInterpPdf { funcs, .. } => funcs.iter().map(String::as_str).collect(),
        RooPdfDef::Gaussian { .. }
        | RooPdfDef::CrystalBall { .. }
        | RooPdfDef::DoubleCrystalBall { .. }
        | RooPdfDef::Voigtian { .. }
        | RooPdfDef::BreitWigner { .. }
        | RooPdfDef::Landau { .. }
        | RooPdfDef::Argus { .. }
        | RooPdfDef::Exponential { .. }
        | RooPdfDef::SumExp { .. }
        | RooPdfDef::PowerLaw { .. }
        | RooPdfDef::Laurent { .. }
        | RooPdfDef::Dijet { .. }
        | RooPdfDef::Bernstein { .. }
        | RooPdfDef::Chebychev { .. }
        | RooPdfDef::Polynomial { .. }
        | RooPdfDef::GenericPdf { .. }
        | RooPdfDef::HistPdf { .. }
        | RooPdfDef::BifurGauss { .. }
        | RooPdfDef::Uniform { .. }
        | RooPdfDef::Gamma { .. }
        | RooPdfDef::Poisson { .. }
        | RooPdfDef::ParametricHist { .. }
        | RooPdfDef::ModZ { .. }
        | RooPdfDef::SumTwoExp { .. }
        | RooPdfDef::Lognormal { .. }
        | RooPdfDef::Novosibirsk { .. }
        | RooPdfDef::Johnson { .. }
        | RooPdfDef::ExpPdf { .. }
        | RooPdfDef::PowerLawPdf { .. }
        | RooPdfDef::MultiVarGaussian { .. }
        | RooPdfDef::Unsupported { .. } => Vec::new(),
    }
}

// =============================================================================
// Function Kind & Canonical Schema Table (`RooFuncDef`)
// =============================================================================

/// Tag enum 1-to-1 with every [`RooFuncDef`] variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FuncKind {
    Const,
    Formula,
    Product,
    Addition,
    LinearVar,
    RecursiveFraction,
    ProcessNormalization,
    AsymPow,
    Spline1D,
    HistFunc,
    CmsHistFunc,
    CmsHistFuncWrapper,
    CmsHistErrorPropagator,
    CmsHistSum,
    CmsHistHorizontalMorph,
    Unsupported,
}

/// Canonical schema metadata for a single [`RooFuncDef`] variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncSchemaSpec {
    pub kind: FuncKind,
    pub display_name: &'static str,
    pub toml_kind: &'static str,
    pub toml_aliases: &'static [&'static str],
    pub toml_allowed_keys: &'static [&'static str],
    pub hs3_type: &'static str,
    pub hs3_aliases: &'static [&'static str],
    pub hs3_allowed_keys: &'static [&'static str],
}

/// Single authoritative registry table for all 16 [`RooFuncDef`] variants.
pub const FUNC_SCHEMAS: &[FuncSchemaSpec] = &[
    FuncSchemaSpec {
        kind: FuncKind::Const,
        display_name: "Const",
        toml_kind: "const",
        toml_aliases: &["const", "constant"],
        toml_allowed_keys: &["name", "kind", "value"],
        hs3_type: "constant",
        hs3_aliases: &["constant", "const"],
        hs3_allowed_keys: &["name", "type", "value"],
    },
    FuncSchemaSpec {
        kind: FuncKind::Formula,
        display_name: "Formula",
        toml_kind: "formula",
        toml_aliases: &["formula", "generic_function"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "expr",
            "expression",
            "formula",
            "args",
            "dependents",
            "vars",
        ],
        hs3_type: "generic_function",
        hs3_aliases: &["generic_function", "formula"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "expression",
            "formula",
            "dependents",
            "args",
            "parameters",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::Product,
        display_name: "Product",
        toml_kind: "product",
        toml_aliases: &["product"],
        toml_allowed_keys: &["name", "kind", "args", "factors"],
        hs3_type: "product",
        hs3_aliases: &["product"],
        hs3_allowed_keys: &["name", "type", "factors", "args"],
    },
    FuncSchemaSpec {
        kind: FuncKind::Addition,
        display_name: "Addition",
        toml_kind: "addition",
        toml_aliases: &["addition", "sum"],
        toml_allowed_keys: &["name", "kind", "args", "terms", "summands"],
        hs3_type: "sum",
        hs3_aliases: &["sum", "addition"],
        hs3_allowed_keys: &["name", "type", "summands", "terms", "args"],
    },
    FuncSchemaSpec {
        kind: FuncKind::LinearVar,
        display_name: "LinearVar",
        toml_kind: "linear",
        toml_aliases: &["linear", "linear_var"],
        toml_allowed_keys: &["name", "kind", "var", "x", "slope", "offset"],
        hs3_type: "linear",
        hs3_aliases: &["linear", "linear_var"],
        hs3_allowed_keys: &["name", "type", "x", "var", "slope", "offset"],
    },
    FuncSchemaSpec {
        kind: FuncKind::RecursiveFraction,
        display_name: "RecursiveFraction",
        toml_kind: "recursive_fraction",
        toml_aliases: &["recursive_fraction"],
        toml_allowed_keys: &["name", "kind", "args", "coeffs", "coefficients"],
        hs3_type: "recursive_fraction",
        hs3_aliases: &["recursive_fraction"],
        hs3_allowed_keys: &["name", "type", "coeffs", "coefficients", "args"],
    },
    FuncSchemaSpec {
        kind: FuncKind::ProcessNormalization,
        display_name: "ProcessNormalization",
        toml_kind: "process_norm",
        toml_aliases: &["process_norm", "process_normalization"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "nominal",
            "sym_log_kappas",
            "sym_kappas",
            "asym_log_kappas",
            "asym_kappas",
            "other_factors",
            "factors",
        ],
        hs3_type: "process_normalization",
        hs3_aliases: &[
            "process_normalization",
            "process_norm",
            "cms::process_normalization",
        ],
        hs3_allowed_keys: &[
            "name",
            "type",
            "nominal",
            "nominalValue",
            "sym_log_kappas",
            "thetaList",
            "logKappa",
            "asym_log_kappas",
            "asymmThetaList",
            "logAsymmKappa",
            "other_factors",
            "otherFactorList",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::AsymPow,
        display_name: "AsymPow",
        toml_kind: "asym_pow",
        toml_aliases: &["asym_pow"],
        toml_allowed_keys: &["name", "kind", "kappa_low", "kappa_high", "theta"],
        hs3_type: "asym_pow",
        hs3_aliases: &["asym_pow", "cms::asympow"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "kappa_low",
            "kappaLow",
            "kappa_high",
            "kappaHigh",
            "theta",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::Spline1D,
        display_name: "Spline1D",
        toml_kind: "spline_1d",
        toml_aliases: &["spline_1d", "spline"],
        toml_allowed_keys: &["name", "kind", "x", "xs", "ys", "interp_type"],
        hs3_type: "spline_1d",
        hs3_aliases: &["spline_1d"],
        hs3_allowed_keys: &["name", "type", "x", "xs", "ys", "interp_type"],
    },
    FuncSchemaSpec {
        kind: FuncKind::HistFunc,
        display_name: "HistFunc",
        toml_kind: "hist_func",
        toml_aliases: &["hist_func"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "observables",
            "observable",
            "x",
            "data_hist",
            "data",
            "interpolation_order",
            "cdf_boundaries",
        ],
        hs3_type: "hist_func",
        hs3_aliases: &["hist_func"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "observables",
            "x",
            "data_hist",
            "data",
            "interpolation_order",
            "cdf_boundaries",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::CmsHistFunc,
        display_name: "CMSHistFunc",
        toml_kind: "cms_hist_func",
        toml_aliases: &["cms_hist_func"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "bin_edges",
            "bin_widths",
            "nominal",
            "bin_errors",
            "vmorphs",
            "vmorph_templates",
            "vtype",
            "vsmooth_par",
            "divide_by_width",
        ],
        hs3_type: "cms_hist_func",
        hs3_aliases: &["cms_hist_func"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "bin_edges",
            "bin_widths",
            "nominal",
            "bin_errors",
            "vmorphs",
            "vmorph_templates",
            "vtype",
            "vsmooth_par",
            "divide_by_width",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::CmsHistFuncWrapper,
        display_name: "CMSHistFuncWrapper",
        toml_kind: "cms_hist_func_wrapper",
        toml_aliases: &["cms_hist_func_wrapper"],
        toml_allowed_keys: &["name", "kind", "x", "func", "err", "idx"],
        hs3_type: "cms_hist_func_wrapper",
        hs3_aliases: &["cms_hist_func_wrapper"],
        hs3_allowed_keys: &["name", "type", "x", "func", "err", "idx"],
    },
    FuncSchemaSpec {
        kind: FuncKind::CmsHistErrorPropagator,
        display_name: "CMSHistErrorPropagator",
        toml_kind: "cms_hist_error_propagator",
        toml_aliases: &["cms_hist_error_propagator"],
        toml_allowed_keys: &[
            "name", "kind", "x", "funcs", "coeffs", "binpars", "bintypes",
        ],
        hs3_type: "cms_hist_error_propagator",
        hs3_aliases: &["cms_hist_error_propagator"],
        hs3_allowed_keys: &[
            "name", "type", "x", "funcs", "coeffs", "binpars", "bintypes",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::CmsHistSum,
        display_name: "CMSHistSum",
        toml_kind: "cms_hist_sum",
        toml_aliases: &["cms_hist_sum"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "bin_edges",
            "bin_widths",
            "morphpars",
            "coeffpars",
            "binpars",
            "n_procs",
            "n_morphs",
            "storage",
            "process_fields",
            "vmorph_fields",
            "bin_errors",
            "vtype",
            "vsmooth_par",
            "bintypes",
        ],
        hs3_type: "cms_hist_sum",
        hs3_aliases: &["cms_hist_sum"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "bin_edges",
            "bin_widths",
            "morphpars",
            "coeffpars",
            "binpars",
            "n_procs",
            "n_morphs",
            "storage",
            "process_fields",
            "vmorph_fields",
            "bin_errors",
            "vtype",
            "vsmooth_par",
            "bintypes",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::CmsHistHorizontalMorph,
        display_name: "CMSHistHorizontalMorph",
        toml_kind: "cms_hist_horizontal_morph",
        toml_aliases: &["cms_hist_horizontal_morph", "cms_hist_hmorph"],
        toml_allowed_keys: &[
            "name",
            "kind",
            "x",
            "bin_edges",
            "bin_widths",
            "bin_errors",
            "hmorph",
            "hpoints",
            "templates",
            "vmorphs",
            "vmorph_templates",
            "htype",
            "mtype",
            "vtype",
            "vsmooth_par",
            "divide_by_width",
        ],
        hs3_type: "cms_hist_horizontal_morph",
        hs3_aliases: &["cms_hist_horizontal_morph", "cms_hist_hmorph"],
        hs3_allowed_keys: &[
            "name",
            "type",
            "x",
            "bin_edges",
            "bin_widths",
            "bin_errors",
            "hmorph",
            "hpoints",
            "templates",
            "vmorphs",
            "vmorph_templates",
            "htype",
            "mtype",
            "vtype",
            "vsmooth_par",
            "divide_by_width",
        ],
    },
    FuncSchemaSpec {
        kind: FuncKind::Unsupported,
        display_name: "Unsupported",
        toml_kind: "unsupported",
        toml_aliases: &["unsupported", "unsupported_func"],
        toml_allowed_keys: &["name", "kind", "class_name", "servers"],
        hs3_type: "unsupported",
        hs3_aliases: &["unsupported"],
        hs3_allowed_keys: &["name", "type", "class_name", "servers"],
    },
];

impl FuncKind {
    #[deny(clippy::wildcard_enum_match_arm)]
    pub fn of_def(fdef: &RooFuncDef) -> Self {
        match fdef {
            RooFuncDef::Const(_) => Self::Const,
            RooFuncDef::Formula { .. } => Self::Formula,
            RooFuncDef::Product(_) => Self::Product,
            RooFuncDef::Addition(_) => Self::Addition,
            RooFuncDef::LinearVar { .. } => Self::LinearVar,
            RooFuncDef::RecursiveFraction(_) => Self::RecursiveFraction,
            RooFuncDef::ProcessNormalization { .. } => Self::ProcessNormalization,
            RooFuncDef::AsymPow { .. } => Self::AsymPow,
            RooFuncDef::Spline1D { .. } => Self::Spline1D,
            RooFuncDef::HistFunc { .. } => Self::HistFunc,
            RooFuncDef::CmsHistFunc { .. } => Self::CmsHistFunc,
            RooFuncDef::CmsHistFuncWrapper { .. } => Self::CmsHistFuncWrapper,
            RooFuncDef::CmsHistErrorPropagator { .. } => Self::CmsHistErrorPropagator,
            RooFuncDef::CmsHistSum { .. } => Self::CmsHistSum,
            RooFuncDef::CmsHistHorizontalMorph { .. } => Self::CmsHistHorizontalMorph,
            RooFuncDef::Unsupported { .. } => Self::Unsupported,
        }
    }

    #[deny(clippy::wildcard_enum_match_arm)]
    pub const fn spec(self) -> &'static FuncSchemaSpec {
        let idx = match self {
            Self::Const => 0,
            Self::Formula => 1,
            Self::Product => 2,
            Self::Addition => 3,
            Self::LinearVar => 4,
            Self::RecursiveFraction => 5,
            Self::ProcessNormalization => 6,
            Self::AsymPow => 7,
            Self::Spline1D => 8,
            Self::HistFunc => 9,
            Self::CmsHistFunc => 10,
            Self::CmsHistFuncWrapper => 11,
            Self::CmsHistErrorPropagator => 12,
            Self::CmsHistSum => 13,
            Self::CmsHistHorizontalMorph => 14,
            Self::Unsupported => 15,
        };
        &FUNC_SCHEMAS[idx]
    }

    pub fn from_toml_kind(raw: &str) -> Option<Self> {
        let lower = raw.to_ascii_lowercase();
        FUNC_SCHEMAS
            .iter()
            .find(|spec| spec.toml_aliases.iter().any(|&a| a == lower))
            .map(|spec| spec.kind)
    }

    pub fn from_hs3_type(raw: &str) -> Option<Self> {
        let lower = raw.to_ascii_lowercase();
        FUNC_SCHEMAS
            .iter()
            .find(|spec| spec.hs3_aliases.iter().any(|&a| a == lower))
            .map(|spec| spec.kind)
    }

    pub const fn toml_kind(self) -> &'static str {
        self.spec().toml_kind
    }

    pub const fn toml_allowed_keys(self) -> &'static [&'static str] {
        self.spec().toml_allowed_keys
    }

    pub const fn hs3_type(self) -> &'static str {
        self.spec().hs3_type
    }

    pub const fn hs3_allowed_keys(self) -> &'static [&'static str] {
        self.spec().hs3_allowed_keys
    }
}

// =============================================================================
// Unified HS3 Distribution Resolver & Cross-Dialect Classification (`ARCH-09`)
// =============================================================================

/// Unified HS3 `v0.2` distribution classification shared by BOTH binned (`crate::hs3`) and
/// parametric (`crate::workspace::declarative`) HS3 frontends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Hs3DistKind {
    /// Binned HistFactory channel distribution (`histfactory_dist`).
    HistFactory,
    /// Standard HS3 log-normal distribution (`lognormal_dist`).
    LogNormal,
    /// Parametric or shared constraint distribution backed by [`PdfKind`].
    Parametric(PdfKind),
}

impl Hs3DistKind {
    /// Canonical HS3 `v0.2` `type` string for this distribution kind.
    #[deny(clippy::wildcard_enum_match_arm)]
    pub const fn canonical_hs3_type(self) -> &'static str {
        match self {
            Self::HistFactory => HS3_DIST_HISTFACTORY,
            Self::LogNormal => HS3_DIST_LOGNORMAL,
            Self::Parametric(kind) => kind.hs3_type(),
        }
    }

    /// Returns `true` when this distribution type is a standard HistFactory auxiliary constraint
    /// distribution that can accompany `histfactory_dist` channels in a binned HS3 file.
    #[deny(clippy::wildcard_enum_match_arm)]
    pub const fn is_binned_auxiliary(self) -> bool {
        match self {
            Self::HistFactory => false,
            Self::LogNormal => true,
            Self::Parametric(kind) => matches!(
                kind,
                PdfKind::Gaussian
                    | PdfKind::BifurGauss
                    | PdfKind::Poisson
                    | PdfKind::Gamma
                    | PdfKind::Uniform
            ),
        }
    }
}

/// Resolve any HS3 `v0.2` / ROOT `type` string (case-insensitive) into the unified [`Hs3DistKind`].
pub fn resolve_hs3_dist_kind(raw: &str) -> Option<Hs3DistKind> {
    let lower = raw.to_ascii_lowercase();
    if lower == HS3_DIST_HISTFACTORY {
        return Some(Hs3DistKind::HistFactory);
    }
    if lower == HS3_DIST_LOGNORMAL {
        return Some(Hs3DistKind::LogNormal);
    }
    PdfKind::from_hs3_type(&lower).map(Hs3DistKind::Parametric)
}

/// High-level dialect classification of an HS3 `v0.2` JSON document (`ARCH-09`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Hs3Dialect {
    /// Binned HistFactory model (`histfactory_dist` channels + optional auxiliary constraints).
    BinnedHistFactory,
    /// Parametric workspace (`gaussian_dist`, `exponential_dist`, `mixture_dist`, `multi_pdf_dist`, ...).
    ParametricWorkspace,
    /// Hybrid document mixing `histfactory_dist` with non-auxiliary parametric PDFs.
    Hybrid,
    /// No distributions present in the document.
    Empty,
}

/// Inspect an HS3 JSON root object and classify its dialect using [`resolve_hs3_dist_kind`].
pub fn classify_hs3_dialect(root: &JsonValue) -> Hs3Dialect {
    let Some(dists) = root.get("distributions").and_then(JsonValue::as_array) else {
        return Hs3Dialect::Empty;
    };
    if dists.is_empty() {
        return Hs3Dialect::Empty;
    }
    let mut main_dist_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
    let mut aux_dist_names: std::collections::HashSet<&str> = std::collections::HashSet::new();
    if let Some(lhs) = root.get("likelihoods").and_then(JsonValue::as_array) {
        for lh in lhs {
            if let Some(arr) = lh.get("distributions").and_then(JsonValue::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        main_dist_names.insert(s);
                    }
                }
            }
            if let Some(arr) = lh.get("aux_distributions").and_then(JsonValue::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        aux_dist_names.insert(s);
                    }
                }
            }
        }
    }
    let mut has_histfactory = false;
    let mut has_non_aux_parametric = false;
    for d in dists {
        let dtype = d.get("type").and_then(JsonValue::as_str).unwrap_or("");
        let dname = d.get("name").and_then(JsonValue::as_str).unwrap_or("");
        match resolve_hs3_dist_kind(dtype) {
            Some(Hs3DistKind::HistFactory) => has_histfactory = true,
            Some(kind) if kind.is_binned_auxiliary() => {}
            Some(Hs3DistKind::Parametric(PdfKind::GenericPdf))
                if aux_dist_names.contains(dname) && !main_dist_names.contains(dname) => {}
            _ => has_non_aux_parametric = true,
        }
    }
    match (has_histfactory, has_non_aux_parametric) {
        (true, false) => Hs3Dialect::BinnedHistFactory,
        (false, _) => Hs3Dialect::ParametricWorkspace,
        (true, true) => Hs3Dialect::Hybrid,
    }
}

// =============================================================================
// Shared Formula Identifier Scanner (`PHYS-26` deduplication)
// =============================================================================

/// Scan an identifier starting at `start` in `bytes`, allowing C++ `::` namespace separators
/// (e.g. `TMath::Power`) while NEVER swallowing a single ternary `:` operator.
///
/// Returns `(end_index, is_function_call)` where `is_function_call` is `true` when the identifier
/// is immediately followed (ignoring ASCII whitespace) by `'('`.
pub(crate) fn scan_formula_ident(bytes: &[u8], start: usize) -> (usize, bool) {
    let len = bytes.len();
    let mut i = start + 1;
    while i < len {
        let c = bytes[i];
        if c.is_ascii_alphanumeric() || c == b'_' {
            i += 1;
        } else if c == b':' && bytes.get(i + 1) == Some(&b':') {
            i += 2;
        } else {
            break;
        }
    }
    let mut look = i;
    while look < len && bytes[look].is_ascii_whitespace() {
        look += 1;
    }
    let is_call = look < len && bytes[look] == b'(';
    (i, is_call)
}
