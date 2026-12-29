//! How the common random numbers of two points reduce the uncertainty of their difference (`REV-NUM-15`).

use serde::Serialize;

use super::{tail_indicators, HybridNewGrid, HybridRule, HypoTestPoint};
use crate::toys::test_stats::TailDirection;
use crate::toys::CrnSequence;

/// Paired Common-Random-Numbers comparison between two hypothesis-test points evaluated with the
/// same latent toy stream `(seed, toy_index)`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CrnPairSummary {
    /// Lower / first tested signal strength `r1`.
    pub r1: f64,
    /// Upper / second tested signal strength `r2`.
    pub r2: f64,
    /// Exclusion metric (`CLs` or `Pmu`) at `r1`.
    pub metric1: f64,
    /// Exclusion metric (`CLs` or `Pmu`) at `r2`.
    pub metric2: f64,
    /// Difference `metric2 - metric1`.
    pub delta_cls: f64,
    /// Exact paired CRN standard error on `metric2 - metric1` accounting for positive covariance
    /// between coupled toys (dramatically smaller than `unpaired_delta_err` when `r1 ≈ r2`).
    pub delta_cls_err: f64,
    /// Baseline unpaired standard error `hypot(err1, err2)` assuming independent toys at `r1`, `r2`.
    pub unpaired_delta_err: f64,
    /// Variance reduction factor `(unpaired_delta_err / delta_cls_err)^2` (capped at `1e12` for
    /// JSON finiteness when `delta_cls_err == 0`).
    pub variance_reduction: f64,
    /// Empirical paired correlation $\rho \in [-1, 1]$ between the toy exclusion estimators at
    /// `r1` and `r2`.
    pub correlation: f64,
    /// Number of paired S+B toys shared by `r1` and `r2`.
    pub paired_sb_toys: usize,
    /// Number of paired B-only toys shared by `r1` and `r2`.
    pub paired_b_toys: usize,
}

/// Summary diagnostics for a CRN-evaluated [`HybridNewGrid`] (`REV-NUM-15`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CrnSummary {
    /// Latent sequence family used (`Sobol` or `PseudoRandom`).
    pub sequence: CrnSequence,
    /// Number of adjacent sorted grid pairs `r_i < r_{i+1}` with an upward jump
    /// `metric(r_{i+1}) > metric(r_i) + 1e-12` (zero for a perfectly monotone curve).
    pub monotonicity_violations: usize,
    /// Largest upward inversion $\max_i \max(0, \mathrm{metric}(r_{i+1}) - \mathrm{metric}(r_i))$.
    pub max_inversion: f64,
    /// Total variation $\sum_i |\mathrm{metric}(r_{i+1}) - \mathrm{metric}(r_i)|$ along the sorted grid.
    pub total_variation: f64,
    /// Mean paired CRN difference error `delta_cls_err` across adjacent grid points.
    pub mean_paired_delta_err: f64,
    /// Mean unpaired difference error `hypot(err_i, err_{i+1})` across adjacent grid points.
    pub mean_unpaired_delta_err: f64,
    /// Mean variance reduction factor across adjacent grid points.
    pub mean_variance_reduction: f64,
    /// Detailed pairwise comparison for every adjacent grid pair `(points[i], points[i+1])`.
    pub adjacent_pairs: Vec<CrnPairSummary>,
}

/// Exact sample covariance $\widehat{\mathrm{Cov}}(\bar{x}, \bar{y})$ between two sample means
/// whose first `m = min(x.len(), y.len())` observations are paired on identical toy indices.
fn paired_cov_of_means(x: &[f64], y: &[f64]) -> f64 {
    let m = x.len().min(y.len());
    if m < 2 {
        return 0.0;
    }
    let mf = m as f64;
    let mx = x[..m].iter().sum::<f64>() / mf;
    let my = y[..m].iter().sum::<f64>() / mf;
    let products = x[..m].iter().zip(&y[..m]).map(|(a, b)| (a - mx) * (b - my));
    let sxy = products.sum::<f64>() / (mf - 1.0);
    sxy * (mf / ((x.len() as f64) * (y.len() as f64)))
}

/// What the S+B and the B-only toys of a point contribute to its metric, to first order.
struct Influence {
    sb: Vec<f64>,
    b: Vec<f64>,
}

impl Influence {
    /// `None` for a point without CLs.
    fn new(point: &HypoTestPoint, rule: HybridRule, tail: TailDirection) -> Option<Self> {
        let sb = tail_indicators(&point.q_sb, point.q_obs, tail);
        match rule {
            HybridRule::Pmu => Some(Influence { sb, b: Vec::new() }),
            HybridRule::Cls if point.clb > 0.0 => {
                let b = tail_indicators(&point.q_b, point.q_obs, tail);
                let slope = -(point.cls / point.clb);
                Some(Influence {
                    sb: sb.into_iter().map(|v| v / point.clb).collect(),
                    b: b.into_iter().map(|v| slope * v).collect(),
                })
            }
            HybridRule::Cls => None,
        }
    }

    fn variance(&self) -> f64 {
        let own = paired_cov_of_means(&self.sb, &self.sb) + paired_cov_of_means(&self.b, &self.b);
        (own + 2.0 * paired_cov_of_means(&self.sb, &self.b)).max(0.0)
    }

    fn covariance(&self, other: &Self) -> f64 {
        paired_cov_of_means(&self.sb, &other.sb)
            + paired_cov_of_means(&self.b, &other.b)
            + paired_cov_of_means(&self.sb, &other.b)
            + paired_cov_of_means(&self.b, &other.sb)
    }
}

/// Compute exact paired CRN uncertainty `delta_cls_err`, correlation, and variance-reduction factor
/// between two [`HypoTestPoint`]s evaluated on the same `(seed, toy_index)` latent stream.
pub fn compare_crn_pair(
    pt1: &HypoTestPoint,
    pt2: &HypoTestPoint,
    rule: HybridRule,
    tail: TailDirection,
) -> CrnPairSummary {
    let (metric1, err1) = pt1.metric(rule);
    let (metric2, err2) = pt2.metric(rule);
    let delta_cls = metric2 - metric1;
    let unpaired_delta_err = err1.hypot(err2);

    let influences = Influence::new(pt1, rule, tail).zip(Influence::new(pt2, rule, tail));
    let (delta_cls_err, correlation) = match influences {
        Some((i1, i2)) => {
            let (v1, v2) = (i1.variance(), i2.variance());
            let c12 = i1.covariance(&i2);
            let variance = (v1 + v2 - 2.0 * c12).max(0.0);
            let correlation = if v1 > 0.0 && v2 > 0.0 {
                (c12 / (v1 * v2).sqrt()).clamp(-1.0, 1.0)
            } else if delta_cls.abs() <= 1e-12 {
                1.0
            } else {
                0.0
            };
            (variance.sqrt(), correlation)
        }
        None => (unpaired_delta_err, 0.0),
    };
    let variance_reduction = if delta_cls_err > 1e-15 {
        ((unpaired_delta_err / delta_cls_err).powi(2)).min(1e12)
    } else if unpaired_delta_err > 0.0 {
        1e12
    } else {
        1.0
    };

    CrnPairSummary {
        r1: pt1.r,
        r2: pt2.r,
        metric1,
        metric2,
        delta_cls,
        delta_cls_err,
        unpaired_delta_err,
        variance_reduction,
        correlation,
        paired_sb_toys: pt1.q_sb.len().min(pt2.q_sb.len()),
        paired_b_toys: pt1.q_b.len().min(pt2.q_b.len()),
    }
}

/// Summarize monotonicity, total variation, and paired CRN variance reduction across a
/// [`HybridNewGrid`].
pub fn summarize_crn_grid(
    grid: &HybridNewGrid,
    rule: HybridRule,
    sequence: CrnSequence,
) -> CrnSummary {
    let tail = grid.test_stat.tail_direction();
    let adjacent_pairs: Vec<CrnPairSummary> = (grid.points.windows(2))
        .map(|w| compare_crn_pair(&w[0], &w[1], rule, tail))
        .collect();
    let steps = || adjacent_pairs.iter().map(|pair| pair.delta_cls);
    let inversions = || steps().filter(|&step| step > 1e-12);
    let mean = |value: fn(&CrnPairSummary) -> f64, without_pairs: f64| {
        if adjacent_pairs.is_empty() {
            without_pairs
        } else {
            adjacent_pairs.iter().map(value).sum::<f64>() / adjacent_pairs.len() as f64
        }
    };
    CrnSummary {
        sequence,
        monotonicity_violations: inversions().count(),
        max_inversion: inversions().fold(0.0, f64::max),
        total_variation: steps().fold(0.0, |sum, step| sum + step.abs()),
        mean_paired_delta_err: mean(|pair| pair.delta_cls_err, 0.0),
        mean_unpaired_delta_err: mean(|pair| pair.unpaired_delta_err, 0.0),
        mean_variance_reduction: mean(|pair| pair.variance_reduction, 1.0),
        adjacent_pairs,
    }
}
