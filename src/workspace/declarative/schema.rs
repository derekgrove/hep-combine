//! Single canonical schema registry for `RooPdfDef`, `RooFuncDef`, and HS3 `v0.2` distributions.
//!
//! This module is the single source of truth (`PAR-14`, `ARCH-08`, `ARCH-09`) shared across:
//! - Declarative TOML / JSON parsing and export (`toml_io`)
//! - Parametric HS3 `v0.2` JSON import and export (`hs3_io`)
//! - Workspace reference & DAG validation (`validate`)
//! - Human-readable workspace inspection (`inspect`)
//! - Binned HistFactory HS3 `v0.2` import and export (`crate::hs3`)
//!
//! The rows of [`PDF_SCHEMAS`] and [`FUNC_SCHEMAS`] hold the accepted spellings of every node field
//! in both dialects; readers and writers refer to a field by name and take its keys from here.
//!
//! Every `RooPdfDef` and `RooFuncDef` dispatch uses `#[deny(clippy::wildcard_enum_match_arm)]`
//! so adding a new variant triggers a compile-time error in every consumer until registered and
//! explicitly handled.

use std::collections::HashSet;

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

/// The two text formats that describe the same node kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// Declarative TOML / JSON (`toml_io`).
    Toml,
    /// Parametric HS3 `v0.2` JSON (`hs3_io`).
    Hs3,
}

/// One field of a node kind: the keys each dialect accepts for it, preferred key first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeField {
    toml: &'static [&'static str],
    hs3: &'static [&'static str],
}

/// A field with the same keys in both dialects.
const fn same(keys: &'static [&'static str]) -> NodeField {
    NodeField {
        toml: keys,
        hs3: keys,
    }
}

/// A field whose keys, or their order of preference, depend on the dialect.
const fn split(toml: &'static [&'static str], hs3: &'static [&'static str]) -> NodeField {
    NodeField { toml, hs3 }
}

impl NodeField {
    /// How readers and writers refer to this field: its preferred TOML key, or its preferred HS3
    /// key when declarative TOML has no such field.
    fn name(&self) -> &'static str {
        self.toml
            .first()
            .or(self.hs3.first())
            .copied()
            .unwrap_or("")
    }

    const fn keys(&self, dialect: Dialect) -> &'static [&'static str] {
        match dialect {
            Dialect::Toml => self.toml,
            Dialect::Hs3 => self.hs3,
        }
    }
}

/// The keys one dialect accepts for a node kind (`deny_unknown_fields`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeKeys {
    pub dialect: Dialect,
    fields: &'static [NodeField],
}

impl NodeKeys {
    /// The key holding the node kind.
    pub const fn kind_key(&self) -> &'static str {
        match self.dialect {
            Dialect::Toml => "kind",
            Dialect::Hs3 => "type",
        }
    }

    /// Every accepted key, in the order error texts list them.
    pub fn iter(&self) -> impl Iterator<Item = &'static str> + '_ {
        let field_keys = self.fields.iter().flat_map(|f| f.keys(self.dialect));
        ["name", self.kind_key()]
            .into_iter()
            .chain(field_keys.copied())
    }

    /// Whether the dialect accepts `key`, with the signature of `[&str]::contains`.
    pub fn contains(&self, key: &&str) -> bool {
        self.iter().any(|k| k == *key)
    }

    /// Accepted keys of the field called `name`, or `None` when the kind has no such field.
    pub fn of_field(&self, name: &str) -> Option<&'static [&'static str]> {
        let field = self.fields.iter().find(|f| f.name() == name)?;
        Some(field.keys(self.dialect))
    }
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
    pub toml_allowed_keys: NodeKeys,
    /// Canonical HS3 `v0.2` `type` emitted by `export_hs3_json`.
    pub hs3_type: &'static str,
    /// All accepted lowercase HS3 / ROOT `type` aliases (includes `hs3_type`).
    pub hs3_aliases: &'static [&'static str],
    pub hs3_allowed_keys: NodeKeys,
}

/// Build one [`PDF_SCHEMAS`] row; the first TOML kind and the first HS3 type are the canonical ones.
const fn pdf(
    kind: PdfKind,
    display_name: &'static str,
    category: PdfCategory,
    toml_kinds: &'static [&'static str],
    hs3_types: &'static [&'static str],
    fields: &'static [NodeField],
) -> PdfSchemaSpec {
    PdfSchemaSpec {
        kind,
        display_name,
        category,
        toml_kind: toml_kinds[0],
        toml_aliases: toml_kinds,
        toml_allowed_keys: NodeKeys {
            dialect: Dialect::Toml,
            fields,
        },
        hs3_type: hs3_types[0],
        hs3_aliases: hs3_types,
        hs3_allowed_keys: NodeKeys {
            dialect: Dialect::Hs3,
            fields,
        },
    }
}

/// Single authoritative registry table for all 42 [`RooPdfDef`] variants, in [`PdfKind`] order.
pub const PDF_SCHEMAS: &[PdfSchemaSpec] = &[
    pdf(
        PdfKind::Gaussian,
        "Gaussian",
        PdfCategory::Analytic,
        &["gaussian", "gauss", "normal"],
        &[HS3_DIST_GAUSSIAN, HS3_DIST_NORMAL],
        &[same(&["x"]), same(&["mean", "mu"]), same(&["sigma"])],
    ),
    pdf(
        PdfKind::CrystalBall,
        "CrystalBall",
        PdfCategory::Analytic,
        &["crystal_ball", "cb"],
        &[HS3_DIST_CRYSTALBALL],
        &[
            same(&["x", "m"]),
            split(&["mean", "mu", "m0"], &["mean", "m0", "mu"]),
            same(&["sigma"]),
            same(&["alpha"]),
            same(&["n"]),
        ],
    ),
    pdf(
        PdfKind::DoubleCrystalBall,
        "DoubleCrystalBall",
        PdfCategory::Analytic,
        &["double_crystal_ball", "dcb", "double_cb"],
        &[
            HS3_DIST_DOUBLE_CRYSTALBALL,
            HS3_DIST_CRYSTALBALL_DOUBLE_SIDED,
            HS3_DIST_CRYSTALBALL_DOUBLESIDED,
        ],
        &[
            same(&["x", "m"]),
            split(&["mean", "mu", "x0", "m0"], &["mean", "m0", "x0", "mu"]),
            same(&["sigma", "sigma_l", "sigma_L", "width"]),
            same(&["sigma_r", "sigma_R"]),
            same(&["alpha_l", "alpha_L", "alpha1"]),
            same(&["n_l", "n_L", "n1"]),
            same(&["alpha_r", "alpha_R", "alpha2"]),
            same(&["n_r", "n_R", "n2"]),
        ],
    ),
    pdf(
        PdfKind::Voigtian,
        "Voigtian",
        PdfCategory::Analytic,
        &["voigtian", "voigt"],
        &[HS3_DIST_VOIGTIAN],
        &[
            same(&["x"]),
            same(&["mean", "mu"]),
            same(&["width", "gamma"]),
            same(&["sigma"]),
        ],
    ),
    pdf(
        PdfKind::BreitWigner,
        "BreitWigner",
        PdfCategory::Analytic,
        &["breit_wigner", "bw", "cauchy"],
        &[HS3_DIST_BREITWIGNER],
        &[
            same(&["x"]),
            same(&["mean", "mu"]),
            same(&["width", "gamma"]),
        ],
    ),
    pdf(
        PdfKind::Landau,
        "Landau",
        PdfCategory::Analytic,
        &["landau"],
        &[HS3_DIST_LANDAU],
        &[same(&["x"]), same(&["mean", "mu", "mpv"]), same(&["sigma"])],
    ),
    pdf(
        PdfKind::Argus,
        "Argus",
        PdfCategory::Analytic,
        &["argus"],
        &[HS3_DIST_ARGUS],
        &[
            same(&["x", "m", "mass"]),
            same(&["m0", "resonance"]),
            same(&["c", "slope"]),
            same(&["p", "power"]),
        ],
    ),
    pdf(
        PdfKind::Exponential,
        "Exponential",
        PdfCategory::Analytic,
        &["exponential", "exp"],
        &[HS3_DIST_EXPONENTIAL],
        &[
            same(&["x"]),
            split(&["lambda", "c", "slope"], &["c", "lambda"]),
            same(&["negate"]),
        ],
    ),
    pdf(
        PdfKind::SumExp,
        "SumExp",
        PdfCategory::Analytic,
        &["sum_exp", "sum_exponential"],
        &[HS3_DIST_SUM_EXP],
        &[same(&["x"]), same(&["terms"])],
    ),
    pdf(
        PdfKind::PowerLaw,
        "PowerLaw",
        PdfCategory::Analytic,
        &["power_law", "power"],
        &[HS3_DIST_POWER_LAW, HS3_DIST_POWER],
        &[same(&["x"]), same(&["exponent", "c", "alpha"])],
    ),
    pdf(
        PdfKind::Laurent,
        "Laurent",
        PdfCategory::Analytic,
        &["laurent"],
        &[HS3_DIST_LAURENT],
        &[same(&["x"]), same(&["terms"])],
    ),
    pdf(
        PdfKind::Dijet,
        "Dijet",
        PdfCategory::Analytic,
        &["dijet"],
        &[HS3_DIST_DIJET],
        &[
            same(&["x"]),
            same(&["sqrt_s"]),
            split(&["params", "coeffs"], &["params", "coefficients"]),
        ],
    ),
    pdf(
        PdfKind::Bernstein,
        "Bernstein",
        PdfCategory::Analytic,
        &["bernstein"],
        &[HS3_DIST_BERNSTEIN],
        &[
            same(&["x"]),
            split(&["coeffs", "coefficients"], &["coefficients", "coeffs"]),
            same(&["xmin"]),
            same(&["xmax"]),
            same(&["squared"]),
            same(&["implicit_c0"]),
        ],
    ),
    pdf(
        PdfKind::Chebychev,
        "Chebychev",
        PdfCategory::Analytic,
        &["chebychev", "chebyshev"],
        &[HS3_DIST_CHEBYSHEV, HS3_DIST_CHEBYCHEV],
        &[
            same(&["x"]),
            split(&["coeffs", "coefficients"], &["coefficients", "coeffs"]),
        ],
    ),
    pdf(
        PdfKind::Polynomial,
        "Polynomial",
        PdfCategory::Analytic,
        &["polynomial", "poly"],
        &[HS3_DIST_POLYNOMIAL],
        &[
            same(&["x"]),
            split(&["coeffs", "coefficients"], &["coefficients", "coeffs"]),
            same(&["lowest_order"]),
        ],
    ),
    pdf(
        PdfKind::GenericPdf,
        "GenericPdf",
        PdfCategory::Analytic,
        &["generic", "generic_pdf"],
        &[
            HS3_DIST_GENERIC,
            "cms::ggzz_background_dist",
            "cms::qqzz_background_dist",
        ],
        &[
            split(
                &["formula", "expr", "expression"],
                &["expression", "formula"],
            ),
            split(
                &["dependents", "args", "vars"],
                &["dependents", "args", "parameters"],
            ),
            same(&["observables"]),
            split(&[], &["m4l"]),
            split(&[], &["a1"]),
            split(&[], &["a2"]),
            split(&[], &["a3"]),
            split(&[], &["a4"]),
        ],
    ),
    pdf(
        PdfKind::HistPdf,
        "HistPdf",
        PdfCategory::BinnedTemplate,
        &["hist", "hist_pdf"],
        &[HS3_DIST_HIST, HS3_DIST_HISTOGRAM],
        &[
            same(&["observables"]),
            split(&[], &["axes"]),
            split(&["observable", "x"], &["x"]),
            split(&["data_hist", "hist", "data"], &["data", "data_hist"]),
            same(&["interpolation_order"]),
        ],
    ),
    pdf(
        PdfKind::ParametricShapeBinPdf,
        "ParametricShapeBinPdf",
        PdfCategory::Composite,
        &["parametric_shape_bin", "parametric_shape_bin_pdf"],
        &[HS3_DIST_PARAMETRIC_SHAPE_BIN],
        &[
            same(&["pdf"]),
            same(&["observable", "x"]),
            same(&["bin_edges", "edges"]),
        ],
    ),
    pdf(
        PdfKind::AddPdf,
        "AddPdf",
        PdfCategory::Composite,
        &["add", "add_pdf", "sum"],
        &[HS3_DIST_MIXTURE, HS3_DIST_SUM],
        &[
            split(&["pdfs", "summands"], &["summands", "pdfs"]),
            split(
                &["coeffs", "coefficients", "yields", "fractions"],
                &["coefficients", "coeffs"],
            ),
            same(&["recursive"]),
            same(&["extended"]),
            same(&["ref_coef_range_name"]),
        ],
    ),
    pdf(
        PdfKind::ExtendPdf,
        "ExtendPdf",
        PdfCategory::Composite,
        &["extend", "extend_pdf", "extended"],
        &[HS3_DIST_EXTENDED, HS3_DIST_EXTEND],
        &[
            same(&["pdf"]),
            same(&["norm", "yield", "n"]),
            same(&["range_name"]),
        ],
    ),
    pdf(
        PdfKind::ProdPdf,
        "ProdPdf",
        PdfCategory::Composite,
        &["prod", "prod_pdf", "product"],
        &[HS3_DIST_PRODUCT],
        &[
            split(&["pdfs", "factors"], &["factors", "pdfs"]),
            split(
                &["conditional_obs", "conditional_observables"],
                &["conditional_observables", "conditional_obs"],
            ),
        ],
    ),
    pdf(
        PdfKind::Simultaneous,
        "Simultaneous",
        PdfCategory::Composite,
        &["simultaneous", "simul"],
        &[HS3_DIST_SIMULTANEOUS],
        &[
            split(
                &["index_cat", "category", "cat"],
                &["index_cat", "category"],
            ),
            same(&["channels", "channel_pdfs"]),
        ],
    ),
    pdf(
        PdfKind::MultiPdf,
        "MultiPdf",
        PdfCategory::Composite,
        &["multi_pdf", "multipdf"],
        &[HS3_DIST_MULTI_PDF],
        &[
            split(
                &["cat", "category", "index_cat"],
                &["category", "cat", "index_cat"],
            ),
            split(&["pdfs"], &["pdfs", "summands"]),
            split(
                &["correction", "c_factor", "penalty"],
                &["correction", "c_factor"],
            ),
            split(
                &["per_pdf_corrections", "corrections", "ndof"],
                &["per_pdf_corrections"],
            ),
        ],
    ),
    pdf(
        PdfKind::BifurGauss,
        "BifurGauss",
        PdfCategory::Analytic,
        &["bifur_gauss", "bifurcated_gaussian"],
        &[
            HS3_DIST_BIFURCATED_GAUSSIAN,
            HS3_DIST_BIFUR_GAUSS,
            HS3_DIST_BIFURKATED_GAUSSIAN,
        ],
        &[
            same(&["x"]),
            same(&["mean", "mu"]),
            same(&["sigma_l", "sigma_L", "sigmaL", "sigma_down"]),
            same(&["sigma_r", "sigma_R", "sigmaR", "sigma_up"]),
        ],
    ),
    pdf(
        PdfKind::Uniform,
        "Uniform",
        PdfCategory::Analytic,
        &["uniform"],
        &[HS3_DIST_UNIFORM],
        &[same(&["observables"]), same(&["observable"]), same(&["x"])],
    ),
    pdf(
        PdfKind::Gamma,
        "Gamma",
        PdfCategory::Analytic,
        &["gamma"],
        &[HS3_DIST_GAMMA],
        &[
            same(&["x"]),
            same(&["gamma"]),
            same(&["beta"]),
            same(&["mu", "mean"]),
        ],
    ),
    pdf(
        PdfKind::Poisson,
        "Poisson",
        PdfCategory::Analytic,
        &["poisson"],
        &[HS3_DIST_POISSON],
        &[
            same(&["x", "k", "n"]),
            split(
                &["mean", "mu", "rate", "lambda"],
                &["mean", "rate", "lambda", "mu"],
            ),
            same(&["no_rounding"]),
            same(&["integer"]),
            same(&["protect_negative"]),
        ],
    ),
    pdf(
        PdfKind::ParametricHist,
        "ParametricHist",
        PdfCategory::BinnedTemplate,
        &["parametric_hist", "parametric_hist_pdf"],
        &[HS3_DIST_PARAMETRIC_HIST],
        &[
            same(&["x"]),
            same(&["pars"]),
            same(&["bin_edges", "edges"]),
            same(&["morph_coeffs"]),
            same(&["smooth_region"]),
            same(&["morph_diffs"]),
            same(&["morph_sums"]),
        ],
    ),
    pdf(
        PdfKind::RealSumPdf,
        "RealSumPdf",
        PdfCategory::Composite,
        &["real_sum", "real_sum_pdf"],
        &[HS3_DIST_REAL_SUM],
        &[
            same(&["funcs", "samples"]),
            same(&["coeffs", "coefficients"]),
            same(&["extended"]),
            same(&["do_floor"]),
        ],
    ),
    pdf(
        PdfKind::FftConv,
        "FftConv",
        PdfCategory::Composite,
        &["fft_conv", "fft_conv_pdf", "roofftconv"],
        &[HS3_DIST_FFT_CONV],
        &[
            same(&["x", "observable"]),
            same(&["pdf1", "physics"]),
            same(&["pdf2", "resolution"]),
            split(&["buffer_fraction", "buf_frac"], &["buffer_fraction"]),
            split(&["buffer_strategy", "buf_strat"], &["buffer_strategy"]),
            split(&["n_bins", "bins"], &["n_bins"]),
            same(&["shift1"]),
            same(&["shift2"]),
            same(&["cache_obs"]),
        ],
    ),
    pdf(
        PdfKind::FastVerticalInterpHistPdf2D,
        "FastVerticalInterpHistPdf2D",
        PdfCategory::BinnedTemplate,
        &[
            "fast_vertical_interp_hist_2d",
            "fast_vertical_interp_hist_pdf_2d",
            "morph_hist_2d",
        ],
        &[
            HS3_DIST_FAST_VERTICAL_INTERP_HIST_2D,
            "cms::fastverticalinterphistpdf2d2",
        ],
        &[
            same(&["x"]),
            same(&["y"]),
            split(&["coefs", "coeffs"], &["coefs", "coefficients", "coefList"]),
            same(&["funcs", "pdfs"]),
            same(&["smooth_region"]),
            same(&["smooth_algo"]),
            same(&["conditional"]),
            same(&["x_edges"]),
            same(&["y_edges"]),
            same(&["nominal"]),
            same(&["morph_diffs"]),
            same(&["morph_sums"]),
        ],
    ),
    pdf(
        PdfKind::ModZ,
        "ModZ",
        PdfCategory::Analytic,
        &["mod_z", "modz", "roomodz", "bwz", "bwz_redux"],
        &[HS3_DIST_MOD_Z],
        &[
            same(&["x"]),
            same(&["a"]),
            same(&["b"]),
            same(&["c"]),
            same(&["m"]),
            same(&["w"]),
            same(&["bern_coeffs", "coefficients"]),
            same(&["xmin"]),
            same(&["xmax"]),
        ],
    ),
    pdf(
        PdfKind::SumTwoExp,
        "SumTwoExp",
        PdfCategory::Analytic,
        &["sum_two_exp", "sum_two_exp_pdf", "roosumtwoexp"],
        &[HS3_DIST_SUM_TWO_EXP],
        &[
            same(&["x"]),
            same(&["a1"]),
            same(&["a2"]),
            split(&["f", "frac", "fraction"], &["f", "fraction"]),
            same(&["m"]),
            same(&["offset"]),
        ],
    ),
    pdf(
        PdfKind::Lognormal,
        "Lognormal",
        PdfCategory::Analytic,
        &["lognormal", "roolognormal", "log_normal"],
        &[HS3_DIST_ROO_LOGNORMAL, "lognormal_pdf_dist"],
        &[
            same(&["x"]),
            same(&["m0", "mu", "median"]),
            same(&["k", "sigma"]),
            same(&["use_standard_parametrization", "standard"]),
        ],
    ),
    pdf(
        PdfKind::Novosibirsk,
        "Novosibirsk",
        PdfCategory::Analytic,
        &["novosibirsk", "roonovosibirsk"],
        &[HS3_DIST_NOVOSIBIRSK],
        &[
            same(&["x"]),
            same(&["peak", "mean", "mu"]),
            same(&["width", "sigma"]),
            same(&["tail"]),
        ],
    ),
    pdf(
        PdfKind::Johnson,
        "Johnson",
        PdfCategory::Analytic,
        &["johnson", "roojohnson", "johnson_su"],
        &[HS3_DIST_JOHNSON, "johnson_su_dist"],
        &[
            same(&["x", "mass"]),
            same(&["mu"]),
            same(&["lambda"]),
            same(&["gamma"]),
            same(&["delta"]),
            same(&["mass_threshold"]),
        ],
    ),
    pdf(
        PdfKind::ExpPdf,
        "ExpPdf",
        PdfCategory::Analytic,
        &["exp_pdf", "rooexp", "roo_exp_pdf"],
        &[HS3_DIST_EXP_PDF, "rooexp_dist"],
        &[
            same(&["x"]),
            same(&["a1", "lambda", "c"]),
            same(&["m"]),
            same(&["offset"]),
        ],
    ),
    pdf(
        PdfKind::PowerLawPdf,
        "PowerLawPdf",
        PdfCategory::Analytic,
        &["power_law_pdf", "roopowerlaw", "roo_power_law_pdf"],
        &[HS3_DIST_POWER_LAW_PDF, "roopowerlaw_dist"],
        &[
            same(&["x"]),
            same(&["exponent", "a1", "c", "alpha"]),
            same(&["m"]),
            same(&["offset"]),
        ],
    ),
    pdf(
        PdfKind::FastVerticalInterpHistPdf,
        "FastVerticalInterpHistPdf",
        PdfCategory::BinnedTemplate,
        &[
            "fast_vertical_interp_hist",
            "fast_vertical_interp_hist_pdf",
            "fast_vertical_interp_hist_pdf2",
            "vertical_interp_hist_pdf",
        ],
        &[
            HS3_DIST_FAST_VERTICAL_INTERP_HIST,
            "fast_vertical_interp_hist_pdf2_dist",
            "cms::fastverticalinterphistpdf2",
        ],
        &[
            same(&["x"]),
            split(&["coefs", "coeffs"], &["coefs", "coefficients", "coefList"]),
            same(&["funcs", "pdfs"]),
            same(&["smooth_region"]),
            same(&["smooth_algo"]),
            same(&["edges", "bin_edges"]),
            same(&["nominal"]),
            same(&["morph_diffs"]),
            same(&["morph_sums"]),
        ],
    ),
    pdf(
        PdfKind::VerticalInterpPdf,
        "VerticalInterpPdf",
        PdfCategory::Composite,
        &["vertical_interp", "vertical_interp_pdf"],
        &[HS3_DIST_VERTICAL_INTERP, "vertical_interp_pdf_dist"],
        &[
            same(&["funcs", "pdfs"]),
            split(&["coefs", "coeffs"], &["coefs", "coefficients"]),
            same(&["quadratic_region", "smooth_region"]),
            same(&["quadratic_algo", "smooth_algo"]),
            same(&["pdf_floor"]),
            same(&["integral_floor"]),
        ],
    ),
    pdf(
        PdfKind::MultiVarGaussian,
        "MultiVarGaussian",
        PdfCategory::Analytic,
        &["multivar_gaussian", "multivariate_gaussian", "mvg"],
        &[HS3_DIST_MULTIVAR_GAUSSIAN, "multivariate_normal_dist"],
        &[
            same(&["x", "vars"]),
            same(&["mu", "mean", "means"]),
            same(&["cov", "covariance"]),
            same(&["precision", "inv_cov"]),
        ],
    ),
    pdf(
        PdfKind::Unsupported,
        "Unsupported",
        PdfCategory::Unsupported,
        &["unsupported", "unsupported_pdf"],
        &[HS3_DIST_UNSUPPORTED],
        &[same(&["class_name"]), same(&["servers"])],
    ),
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

    /// The [`PDF_SCHEMAS`] row of this kind.
    pub const fn spec(self) -> &'static PdfSchemaSpec {
        &PDF_SCHEMAS[self as usize]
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

/// Canonical schema metadata for a single [`RooFuncDef`] variant (fields as in [`PdfSchemaSpec`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuncSchemaSpec {
    pub kind: FuncKind,
    pub display_name: &'static str,
    pub toml_kind: &'static str,
    pub toml_aliases: &'static [&'static str],
    pub toml_allowed_keys: NodeKeys,
    pub hs3_type: &'static str,
    pub hs3_aliases: &'static [&'static str],
    pub hs3_allowed_keys: NodeKeys,
}

/// Build one [`FUNC_SCHEMAS`] row; the first TOML kind and the first HS3 type are the canonical ones.
const fn func(
    kind: FuncKind,
    display_name: &'static str,
    toml_kinds: &'static [&'static str],
    hs3_types: &'static [&'static str],
    fields: &'static [NodeField],
) -> FuncSchemaSpec {
    FuncSchemaSpec {
        kind,
        display_name,
        toml_kind: toml_kinds[0],
        toml_aliases: toml_kinds,
        toml_allowed_keys: NodeKeys {
            dialect: Dialect::Toml,
            fields,
        },
        hs3_type: hs3_types[0],
        hs3_aliases: hs3_types,
        hs3_allowed_keys: NodeKeys {
            dialect: Dialect::Hs3,
            fields,
        },
    }
}

/// Single authoritative registry table for all 16 [`RooFuncDef`] variants, in [`FuncKind`] order.
pub const FUNC_SCHEMAS: &[FuncSchemaSpec] = &[
    func(
        FuncKind::Const,
        "Const",
        &["const", "constant"],
        &["constant", "const"],
        &[same(&["value"])],
    ),
    func(
        FuncKind::Formula,
        "Formula",
        &["formula", "generic_function"],
        &["generic_function", "formula"],
        &[
            split(
                &["expr", "expression", "formula"],
                &["expression", "formula"],
            ),
            split(
                &["args", "dependents", "vars"],
                &["dependents", "args", "parameters"],
            ),
        ],
    ),
    func(
        FuncKind::Product,
        "Product",
        &["product"],
        &["product"],
        &[split(&["args", "factors"], &["factors", "args"])],
    ),
    func(
        FuncKind::Addition,
        "Addition",
        &["addition", "sum"],
        &["sum", "addition"],
        &[split(
            &["args", "terms", "summands"],
            &["summands", "terms", "args"],
        )],
    ),
    func(
        FuncKind::LinearVar,
        "LinearVar",
        &["linear", "linear_var"],
        &["linear", "linear_var"],
        &[
            split(&["var", "x"], &["x", "var"]),
            same(&["slope"]),
            same(&["offset"]),
        ],
    ),
    func(
        FuncKind::RecursiveFraction,
        "RecursiveFraction",
        &["recursive_fraction"],
        &["recursive_fraction"],
        &[split(
            &["args", "coeffs", "coefficients"],
            &["coeffs", "coefficients", "args"],
        )],
    ),
    func(
        FuncKind::ProcessNormalization,
        "ProcessNormalization",
        &["process_norm", "process_normalization"],
        &[
            "process_normalization",
            "process_norm",
            "cms::process_normalization",
        ],
        &[
            split(&["nominal"], &["nominal", "nominalValue"]),
            split(&["sym_log_kappas", "sym_kappas"], &["sym_log_kappas"]),
            split(&[], &["thetaList"]),
            split(&[], &["logKappa"]),
            split(&["asym_log_kappas", "asym_kappas"], &["asym_log_kappas"]),
            split(&[], &["asymmThetaList"]),
            split(&[], &["logAsymmKappa"]),
            split(
                &["other_factors", "factors"],
                &["other_factors", "otherFactorList"],
            ),
        ],
    ),
    func(
        FuncKind::AsymPow,
        "AsymPow",
        &["asym_pow"],
        &["asym_pow", "cms::asympow"],
        &[
            split(&["kappa_low"], &["kappa_low", "kappaLow"]),
            split(&["kappa_high"], &["kappa_high", "kappaHigh"]),
            same(&["theta"]),
        ],
    ),
    func(
        FuncKind::Spline1D,
        "Spline1D",
        &["spline_1d", "spline"],
        &["spline_1d"],
        &[
            same(&["x"]),
            same(&["xs"]),
            same(&["ys"]),
            same(&["interp_type"]),
        ],
    ),
    func(
        FuncKind::HistFunc,
        "HistFunc",
        &["hist_func"],
        &["hist_func"],
        &[
            same(&["observables"]),
            split(&["observable", "x"], &["x"]),
            same(&["data_hist", "data"]),
            same(&["interpolation_order"]),
            same(&["cdf_boundaries"]),
        ],
    ),
    func(
        FuncKind::CmsHistFunc,
        "CMSHistFunc",
        &["cms_hist_func"],
        &["cms_hist_func"],
        &[
            same(&["x"]),
            same(&["bin_edges"]),
            same(&["bin_widths"]),
            same(&["nominal"]),
            same(&["bin_errors"]),
            same(&["vmorphs"]),
            same(&["vmorph_templates"]),
            same(&["vtype"]),
            same(&["vsmooth_par"]),
            same(&["divide_by_width"]),
        ],
    ),
    func(
        FuncKind::CmsHistFuncWrapper,
        "CMSHistFuncWrapper",
        &["cms_hist_func_wrapper"],
        &["cms_hist_func_wrapper"],
        &[
            same(&["x"]),
            same(&["func"]),
            same(&["err"]),
            same(&["idx"]),
        ],
    ),
    func(
        FuncKind::CmsHistErrorPropagator,
        "CMSHistErrorPropagator",
        &["cms_hist_error_propagator"],
        &["cms_hist_error_propagator"],
        &[
            same(&["x"]),
            same(&["funcs"]),
            same(&["coeffs"]),
            same(&["binpars"]),
            same(&["bintypes"]),
        ],
    ),
    func(
        FuncKind::CmsHistSum,
        "CMSHistSum",
        &["cms_hist_sum"],
        &["cms_hist_sum"],
        &[
            same(&["x"]),
            same(&["bin_edges"]),
            same(&["bin_widths"]),
            same(&["morphpars"]),
            same(&["coeffpars"]),
            same(&["binpars"]),
            same(&["n_procs"]),
            same(&["n_morphs"]),
            same(&["storage"]),
            same(&["process_fields"]),
            same(&["vmorph_fields"]),
            same(&["bin_errors"]),
            same(&["vtype"]),
            same(&["vsmooth_par"]),
            same(&["bintypes"]),
        ],
    ),
    func(
        FuncKind::CmsHistHorizontalMorph,
        "CMSHistHorizontalMorph",
        &["cms_hist_horizontal_morph", "cms_hist_hmorph"],
        &["cms_hist_horizontal_morph", "cms_hist_hmorph"],
        &[
            same(&["x"]),
            same(&["bin_edges"]),
            same(&["bin_widths"]),
            same(&["bin_errors"]),
            same(&["hmorph"]),
            same(&["hpoints"]),
            same(&["templates"]),
            same(&["vmorphs"]),
            same(&["vmorph_templates"]),
            same(&["htype"]),
            same(&["mtype"]),
            same(&["vtype"]),
            same(&["vsmooth_par"]),
            same(&["divide_by_width"]),
        ],
    ),
    func(
        FuncKind::Unsupported,
        "Unsupported",
        &["unsupported", "unsupported_func"],
        &["unsupported"],
        &[same(&["class_name"]), same(&["servers"])],
    ),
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

    /// The [`FUNC_SCHEMAS`] row of this kind.
    pub const fn spec(self) -> &'static FuncSchemaSpec {
        &FUNC_SCHEMAS[self as usize]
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
    // Names listed under `key` in any likelihood.
    let names_in_likelihoods = |key: &str| -> HashSet<&str> {
        let likelihoods = root.get("likelihoods").and_then(JsonValue::as_array);
        likelihoods
            .into_iter()
            .flatten()
            .filter_map(|lh| lh.get(key).and_then(JsonValue::as_array))
            .flatten()
            .filter_map(JsonValue::as_str)
            .collect()
    };
    let main_dist_names = names_in_likelihoods("distributions");
    let aux_dist_names = names_in_likelihoods("aux_distributions");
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
