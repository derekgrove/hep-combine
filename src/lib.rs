//! Read a CMS Combine datacard and fit it: the same likelihood Combine builds, with every step visible.
//!
//! - [`datacard`]: the text card (bins, processes, rates, `lnN`, `rateParam`, `param`, `autoMCStats`, `shapes`).
//! - [`model`]: the likelihood and its analytic gradient, with Combine's asymmetric log-normal interpolation and
//!   autoMCStats as Barlow-Beeston-lite, profiled in closed form.
//! - [`mod@fit`]: L-BFGS-B, Newton refinement with the Hessian, errors and the least-constrained directions;
//!   [`fit::find_minima`] fits from many starting points and lists the distinct minima.
//! - [`lint`]: checks that predict fit trouble before any fit runs.
//! - [`validate`]: CombineHarvester's ValidateDatacards checks, Combine's hard errors all at once, and checks on the
//!   model (flat directions, data without background, autoMCStats) that neither makes.
//! - [`shapes`]: the one-bin histograms of the shapes files (for autoMCStats), read with `hep-root`.
//! - [`stats`]: asymptotic CLs upper limits and significances, as Combine's AsymptoticLimits and Significance.
//! - [`diagnostics`]: Combine's FitDiagnostics (fits, pulls, pre/post-fit yields with uncertainties) and a
//!   pre/post-fit CSV.
//! - [`impacts`]: combineTool's Impacts, in its `impacts.json` format.
//! - [`zscore`]: per-bin z-scores against the post-fit prediction, and the saturated chi-square.
//! - `plots` (feature `plots`, on by default): the exclusion map, limit bands, stacks, pulls and impacts, as PNG,
//!   SVG or PDF.
//! - [`names`]: the masses a signal's name carries (`TChiWZ_300_292p5`).
//! - [`roots`]: Brent's root finder, as scipy's `brentq`.
//! - [`root_math`]: ROOT's Poisson errors of a histogram bin, as Combine's data graphs take them.
#![forbid(unsafe_code)]

pub mod api;
pub mod bayesian;
pub mod cards;
pub mod ccc;
pub mod combine_cli;
pub mod datacard;
pub mod diagnostics;
pub mod differentiable;
pub mod discrete;
pub mod error;
pub mod exotic_pdfs;
pub mod fast_scan;
pub mod fit;
pub mod formula;
pub mod global_impacts;
pub mod gof_extra;
pub mod hs3;
pub mod html_viewer;
pub mod impacts;
pub mod krylov;
pub mod lbfgs;
pub mod likelihood;
pub mod lint;
pub mod model;
pub mod morph;
pub mod multidim;
pub mod names;
pub mod parametric;
pub mod pdfs;
pub mod physics_model;
#[cfg(feature = "plots")]
pub mod plots;
pub mod postfit_shapes;
pub mod provenance;
pub mod pulls;
pub mod pyfmt;
pub mod quirks;
pub mod robust_hesse;
pub mod root_math;
pub mod roots;
pub mod selector;
pub mod shapes;
pub mod signal_grid;
pub mod simplified;
pub mod snapshot;
pub mod stats;
pub mod toys;
pub mod transfer;
pub mod unfolding;
pub mod validate;
pub mod workspace;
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
pub fn load(path: &str, mass: &str, log: &dyn Fn(&str)) -> Result<(Datacard, Model), String> {
    let card = read(path).map_err(|e| e.to_string())?;
    if let Some((expanded, mc, extra)) = shapes::expand(&card, mass, log)? {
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
