//! Pure-Rust (`#![forbid(unsafe_code)]`) CMS Combine statistical analysis and combination engine.
//!
//! # v2.0.0 SemVer Stability Policy
//!
//! The SemVer-covered public Rust library surface of `hep-combine` consists exclusively of:
//!
//! - [`api`]: the narrow, `Serialize`/`Deserialize`-enabled top-level facade (`load_binned`,
//!   `load_workspace`, `fit`, `asymptotic_limits`, `significance`, `diagnostics`, `impacts`,
//!   `profile_scan`, `envelope_scan`, `goodness_of_fit`, `hybrid_limits`, `export_pyhf`,
//!   `signal_grid`, `expected_significance_gradient`, `fit_poi_gradient`,
//!   `assess_asymptotic_validity`, [`api::BinnedModel`], [`api::WorkspaceModel`], and their
//!   configuration/summary types).
//! - [`error`]: the structured [`error::CombineError`] and [`error::EngineError`] types and
//!   [`error::EngineResult`] alias.
//! - Crate-root kernel re-exports: [`load`], [`read`], [`Datacard`], [`DatacardError`],
//!   [`Model`], [`fit()`], [`find_minima`], [`FitResult`], [`Minimum`], [`print()`], and [`quiet`].
//!
//! All other submodules are marked `#[doc(hidden)]` and are **internal engine implementation
//! modules** (exposed only for CLI binaries, bindings, and white-box tests). They are **not**
//! covered by SemVer stability guarantees and may change in any minor or patch release.
#![forbid(unsafe_code)]

pub mod api;
#[doc(hidden)]
pub mod backend;
#[doc(hidden)]
pub mod bayesian;
#[doc(hidden)]
pub mod cards;
#[doc(hidden)]
pub mod ccc;
#[doc(hidden)]
pub mod combine_cli;
#[doc(hidden)]
pub mod datacard;
#[doc(hidden)]
pub mod diagnostics;
#[doc(hidden)]
pub mod differentiable;
#[doc(hidden)]
pub mod discrete;
#[cfg(feature = "gpu")]
#[doc(hidden)]
pub mod ensemble;
mod equilibrated;
pub mod error;
#[doc(hidden)]
pub mod exotic_pdfs;
#[doc(hidden)]
pub mod fast_scan;
#[doc(hidden)]
pub mod fit;
#[doc(hidden)]
pub mod formula;
#[doc(hidden)]
pub mod global_impacts;
#[doc(hidden)]
pub mod gof_extra;
#[doc(hidden)]
pub mod hs3;
#[doc(hidden)]
pub mod html_viewer;
#[doc(hidden)]
pub mod impacts;
#[doc(hidden)]
pub mod krylov;
#[doc(hidden)]
pub mod lbfgs;
#[doc(hidden)]
pub mod likelihood;
#[doc(hidden)]
pub mod lint;
mod matrix;
#[doc(hidden)]
pub mod model;
#[doc(hidden)]
pub mod morph;
#[doc(hidden)]
pub mod multidim;
#[doc(hidden)]
pub mod names;
#[doc(hidden)]
pub mod parametric;
#[doc(hidden)]
pub mod pdfs;
#[doc(hidden)]
pub mod physics_model;
#[cfg(feature = "plots")]
#[doc(hidden)]
pub mod plots;
#[doc(hidden)]
pub mod postfit_shapes;
mod profile_scan;
#[doc(hidden)]
pub mod provenance;
#[doc(hidden)]
pub mod pulls;
#[doc(hidden)]
pub mod pyfmt;
#[doc(hidden)]
pub mod quirks;
#[doc(hidden)]
pub mod robust_hesse;
#[doc(hidden)]
pub mod root_math;
#[doc(hidden)]
pub mod roots;
#[doc(hidden)]
pub mod selector;
#[doc(hidden)]
pub mod shapes;
#[doc(hidden)]
pub mod signal_grid;
#[doc(hidden)]
pub mod simplified;
#[doc(hidden)]
pub mod snapshot;
#[doc(hidden)]
pub mod stats;
#[doc(hidden)]
pub mod toys;
#[doc(hidden)]
pub mod transfer;
#[doc(hidden)]
pub mod unfolding;
#[doc(hidden)]
pub mod validate;
#[doc(hidden)]
pub mod workspace;
#[doc(hidden)]
pub mod zscore;

pub use datacard::{read, Datacard, DatacardError};
pub use fit::{find_minima, fit, FitResult, Minimum};
pub use model::Model;

/// A `log` that prints each line.
pub fn print(line: &str) {
    println!("{line}");
}

/// A `log` that drops each line.
pub fn quiet(_line: &str) {}

/// Read a card and build its model, reading the shapes files only if the model needs them (autoMCStats).
/// `mass` is the value of `$MASS` in shapes lines (Combine's default is 120).
pub fn load(path: &str, mass: &str, log: &dyn Fn(&str)) -> error::EngineResult<(Datacard, Model)> {
    let card = datacard::read_typed(path)?;
    if let Some((expanded, mc, extra)) = shapes::expand_typed(&card, mass, log)? {
        let model = Model::build(&expanded, Some(&mc), Some(extra))?;
        return Ok((expanded, model));
    }
    let model = Model::new(&card, None)?;
    Ok((card, model))
}

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
