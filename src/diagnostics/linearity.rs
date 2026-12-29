//! Whether the linear uncertainties of the post-fit yields are what draws of the parameters would give.

use nalgebra::DMatrix;
use serde_json::{json, Value};

use super::yields::{yields_detailed, BinYields, YieldExtras, Yields};
use crate::model::Model;

/// Parameter draws of the linear-propagation check ([`LinearityCheck`]): each bin's draw-based error is then
/// known to 1 / sqrt(2 N) = 2.2%.
pub const LINEARITY_CHECK_DRAWS: usize = 1000;
/// The check fails when one bin's draw-based error is further than this (relative) from its linear error: 5.4
/// standard deviations of the check's own noise.
pub const LINEARITY_BIN_TOLERANCE: f64 = 0.12;
/// The check fails when the median over bins of that relative difference is beyond this (the check's own noise
/// gives 1.5%).
pub const LINEARITY_MEDIAN_TOLERANCE: f64 = 0.04;

/// Linear mode: how far the linear (J C J^T) uncertainty of each bin's total is from the one
/// [`LINEARITY_CHECK_DRAWS`] parameter draws of the same covariance give, which is how Combine's
/// `--saveWithUncertainties` and `--toys` compute it. `rel = sigma_draws / sigma_linear - 1`, over the bins with a
/// positive total and a positive, finite linear error.
#[derive(Debug, Clone, PartialEq)]
pub struct LinearityCheck {
    /// Number of parameter draws.
    pub draws: usize,
    /// Bins compared.
    pub n_bins: usize,
    /// Median of `rel` (positive: the linear error is the smaller one).
    pub median_rel_diff: f64,
    /// Median of `|rel|`.
    pub median_abs_rel_diff: f64,
    /// `rel` of the bin where it is largest in size.
    pub worst_rel_diff: f64,
    /// That bin.
    pub worst_bin: String,
    /// Bins with `|rel|` above [`LINEARITY_BIN_TOLERANCE`].
    pub n_bins_over: usize,
    /// Neither tolerance exceeded: the linear errors are what draws would give, to the precision of the check.
    pub adequate: bool,
}

/// Whether the linear error of a bin's total is worth comparing: a total or a relative error below 1e-12 is a
/// pinned-zero `autoMCStats` bin (`data = 0`) or cancellation noise around zero.
fn is_comparable(bin: &BinYields) -> bool {
    let [value, linear] = bin.total;
    value.is_finite() && value > 1e-12 && linear.is_finite() && linear > 1e-12 * value
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        values[middle]
    } else {
        0.5 * (values[middle - 1] + values[middle])
    }
}

impl LinearityCheck {
    /// Compare the per-bin total errors of a linear propagation with those of `draws` parameter draws.
    /// `None` when no bin yields a finite relative comparison.
    pub fn compare(bins: &[String], linear: &Yields, drawn: &Yields, draws: usize) -> Option<Self> {
        let pairs = linear.bins.iter().zip(&drawn.bins);
        let compared: Vec<(&String, f64)> = bins
            .iter()
            .zip(pairs)
            .filter(|(_, (linear, _))| is_comparable(linear))
            .map(|(name, (linear, drawn))| (name, drawn.total[1] / linear.total[1] - 1.0))
            .collect();
        let finite: Vec<(&String, f64)> = compared
            .iter()
            .copied()
            .filter(|(_, rel)| rel.is_finite())
            .collect();
        let mut worst = *finite.first()?;
        for &bin in &finite {
            if bin.1.abs() > worst.1.abs() {
                worst = bin;
            }
        }
        let is_over =
            |(_, rel): &&(&String, f64)| !rel.is_finite() || rel.abs() > LINEARITY_BIN_TOLERANCE;
        let n_bins_over = compared.iter().filter(is_over).count();
        let median_abs_rel_diff = median(finite.iter().map(|(_, rel)| rel.abs()).collect());
        Some(Self {
            draws,
            n_bins: compared.len(),
            median_rel_diff: median(finite.iter().map(|(_, rel)| *rel).collect()),
            median_abs_rel_diff,
            worst_rel_diff: worst.1,
            worst_bin: worst.0.clone(),
            n_bins_over,
            adequate: n_bins_over == 0 && median_abs_rel_diff <= LINEARITY_MEDIAN_TOLERANCE,
        })
    }

    /// One line with the numbers of the check.
    pub fn summary(&self) -> String {
        format!(
            "{} draws over {} bin(s): the draw-based error is {:+.1}% from the linear one in the median bin (|.| {:.1}%), {:+.1}% in '{}'; {} bin(s) beyond {:.0}%",
            self.draws,
            self.n_bins,
            100.0 * self.median_rel_diff,
            100.0 * self.median_abs_rel_diff,
            100.0 * self.worst_rel_diff,
            self.worst_bin,
            self.n_bins_over,
            100.0 * LINEARITY_BIN_TOLERANCE,
        )
    }

    /// The warning of a failed check.
    pub fn warning(&self) -> String {
        warning(&self.summary())
    }

    pub(super) fn to_json(&self) -> Value {
        json!({
            "draws": self.draws,
            "n_bins": self.n_bins,
            "median_rel_diff": self.median_rel_diff,
            "median_abs_rel_diff": self.median_abs_rel_diff,
            "worst_rel_diff": self.worst_rel_diff,
            "worst_bin": self.worst_bin,
            "n_bins_over": self.n_bins_over,
            "bin_tolerance": LINEARITY_BIN_TOLERANCE,
            "median_tolerance": LINEARITY_MEDIAN_TOLERANCE,
            "adequate": self.adequate,
        })
    }
}

fn warning(found: &str) -> String {
    format!(
        "yield uncertainties are linear (J C J^T) and not what parameter draws give ({found}). Combine's --saveWithUncertainties is draw-based: rerun with --toys 2000 before comparing these uncertainties, or Z-scores made from them, with Combine"
    )
}

/// Check the `linear` yields at the point of a fit against [`LINEARITY_CHECK_DRAWS`] draws of the covariance `cov`
/// they were made with (`seed` and `scale` as for [`yields_detailed`]). The comparison, if there is anything to
/// compare, and the warning if the two differ.
pub(super) fn check(
    model: &Model,
    point: &[f64],
    cov: &DMatrix<f64>,
    seed: u64,
    scale: f64,
    linear: &Yields,
) -> Result<(Option<LinearityCheck>, Option<String>), String> {
    let n_comparable = linear.bins.iter().filter(|bin| is_comparable(bin)).count();
    if n_comparable == 0 {
        return Ok((None, None));
    }
    let draws = LINEARITY_CHECK_DRAWS;
    let extras = YieldExtras {
        bin_totals_only: true,
        ..YieldExtras::default()
    };
    let drawn = yields_detailed(model, point, cov, draws, seed, false, scale, extras)?.yields;
    let check = LinearityCheck::compare(&model.bins, linear, &drawn, draws);
    let warning = match &check {
        Some(check) if check.adequate => None,
        Some(check) => Some(check.warning()),
        None => Some(warning(&format!(
            "{draws} draws produced non-finite draw-based errors in {n_comparable} bin(s)"
        ))),
    };
    Ok((check, warning))
}
