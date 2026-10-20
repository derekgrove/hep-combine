//! Read a CMS Combine datacard and fit it: the same likelihood Combine builds, with every step visible.
//!
//! - [`datacard`]: the text card (bins, processes, rates, `lnN`, `rateParam`, `param`, `autoMCStats`, `shapes`).
//! - [`model`]: the likelihood and its analytic gradient, with Combine's asymmetric log-normal interpolation and
//!   autoMCStats as Barlow-Beeston-lite, profiled in closed form.
//! - [`mod@fit`]: L-BFGS-B, Newton refinement with the Hessian, errors and the least-constrained directions;
//!   [`fit::find_minima`] fits from many starting points and lists the distinct minima.
//! - [`lint`]: checks that predict fit trouble before any fit runs.
//! - [`shapes`]: the one-bin histograms of the shapes files (for autoMCStats), read with `hep-root`.
#![forbid(unsafe_code)]

pub mod datacard;
pub mod fit;
pub mod lbfgs;
pub mod lint;
pub mod model;
pub mod pyfmt;
pub mod shapes;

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
    let mc_errors = if card.auto_mc_stats.is_empty() {
        None
    } else {
        Some(shapes::read_cells(&card, mass, log)?)
    };
    let model = Model::new(&card, mc_errors.as_ref())?;
    Ok((card, model))
}

/// The README's examples, compiled and run as tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
