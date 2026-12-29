//! Plots: the 2D exclusion map and 1D limit bands, pre/post-fit stacks per region group, pulls and impacts, each as
//! PNG, SVG or PDF (by the file's extension), drawn as the Python reference draws them with matplotlib.
//!
//! The exclusion map (dM against the parent mass) is a 700 x 600
//! canvas, viridis colour map of the 95% CL cross-section upper limit (r x sigma_theory, log scale, fb), the expected
//! exclusion (r = 1) in magenta with its +-1 sigma band dashed, the observed in black, a grid, "CMS Preliminary". The
//! limit is interpolated linearly in 1/r over a Delaunay triangulation of the mass points, as ROOT's `TGraph2D` does.

mod axes;
mod canvas;
pub mod contour;
pub mod discrete;
pub mod gof;
mod grid;
mod heatmap;
mod histogram;
mod legend;
mod limits;
mod parameters;
pub mod parametric;
pub mod scan;
mod spline;
mod stack;
pub mod toys;
mod viridis;

pub use contour::{plot_contour_2d, ContourPlotOptions, ContourPlotResult, PlottedContour};
pub use discrete::{
    plot_bias_study, plot_envelope_scan, BiasPlotMode, BiasPlotOptions, EnvelopePlotOptions,
};
pub use gof::{plot_gof, GofPlotOptions, GofPlotResult};
pub use limits::{
    limit_bands, limit_bands_with_options, limit_bands_with_process, limit_map,
    limit_map_with_options, read_limits, LimitPlotOptions, LimitPoint, XsecTable,
};
pub use parameters::{impacts_plot, pulls_plot};
pub use parametric::{plot_parametric_fit, ParametricPlotOptions};
pub use scan::{
    analyze_scan, plot_scan, BreakdownComponent, Crossing, LevelInterval, LineStyle, ScanCurve,
    ScanPlotOptions, ScanPlotResult, ScanSummary, LEVEL_1SIGMA, LEVEL_95,
};
pub use stack::{stack, stack_with_options, Group, StackPlotOptions};
pub use toys::{plot_hypo_test, ToyPlotOptions};

pub use crate::names::masses;

const CMS_TEXT: &str = r"$\mathbf{CMS}$ $\mathit{Preliminary}$";
const DELTA_NLL_TITLE: &str = r"$-2\Delta\mathrm{ln}\,L$";
