//! Hypothesis tests at many signal strengths, their files, and the limits between them.

use std::path::Path;

use serde_json::{json, Value};

use super::{load_grid_from_root, HybridRule, HypoTestPoint};
use crate::pyfmt::g;
use crate::toys::test_stats::TestStatKind;
use crate::toys::{has_root_format, read_json, write_json, ToyMode};

/// Schema identifier stored in saved HybridNew grid JSON files.
const GRID_FORMAT: &str = "hep_combine_hybrid_grid_v1";
const LEGACY_GRID_FORMAT: &str = "combine_fit_hybrid_grid_v1";

/// Collection of [`HypoTestPoint`]s across a grid of signal-strength hypotheses, supporting
/// JSON persistence, race-free multi-job merging, and observed / `--expectedFromGrid` limits.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridNewGrid {
    /// Test statistic used to construct all points in this grid.
    pub test_stat: TestStatKind,
    /// Toy generation mode used to construct all points in this grid.
    pub toy_mode: ToyMode,
    /// Hypothesis-test points, kept sorted ascending by `r`.
    pub points: Vec<HypoTestPoint>,
}

impl HybridNewGrid {
    /// Create a new empty grid.
    pub fn new(test_stat: TestStatKind, toy_mode: ToyMode) -> Self {
        HybridNewGrid {
            test_stat,
            toy_mode,
            points: Vec::new(),
        }
    }

    /// Insert or merge a point into this grid (merging toy pools and importance weights if an
    /// existing point has matching `r`).
    pub fn insert(&mut self, point: HypoTestPoint) {
        let tol = 1e-9 * point.r.abs().max(1.0);
        let same_r = |p: &&mut HypoTestPoint| (p.r - point.r).abs() <= tol;
        if let Some(known) = self.points.iter_mut().find(same_r) {
            append_toys(&mut known.q_sb, &mut known.w_sb, point.q_sb, point.w_sb);
            append_toys(&mut known.q_b, &mut known.w_b, point.q_b, point.w_b);
            known.update(self.test_stat.tail_direction());
        } else {
            self.points.push(point);
            self.points.sort_by(|a, b| a.r.total_cmp(&b.r));
        }
    }

    /// Total number of S+B and B-only toys stored across all grid points.
    pub fn total_toys(&self) -> usize {
        self.points.iter().map(|p| p.q_sb.len() + p.q_b.len()).sum()
    }

    /// Serialize to a JSON value (`hep_combine_hybrid_grid_v1`).
    pub fn to_json(&self) -> Value {
        json!({
            "format": GRID_FORMAT,
            "test_stat": self.test_stat.as_str(),
            "toy_mode": self.toy_mode.as_str(),
            "points": self.points,
        })
    }

    /// Deserialize from a JSON value.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "HybridNewGrid: expected JSON object".to_string())?;
        if let Some(fmt) = obj.get("format").and_then(Value::as_str) {
            if fmt != GRID_FORMAT && fmt != LEGACY_GRID_FORMAT {
                return Err(format!(
                    "HybridNewGrid: unsupported format '{fmt}' (expected '{GRID_FORMAT}')"
                ));
            }
        }
        let name = |key: &str| {
            let text = obj.get(key).and_then(Value::as_str);
            text.ok_or_else(|| format!("HybridNewGrid: missing '{key}'"))
        };
        let test_stat = TestStatKind::parse(name("test_stat")?)?;
        let toy_mode = ToyMode::parse(name("toy_mode")?)?;
        let points = obj
            .get("points")
            .and_then(Value::as_array)
            .ok_or_else(|| "HybridNewGrid: missing 'points' array".to_string())?;
        let tail = test_stat.tail_direction();
        let mut points: Vec<HypoTestPoint> = points
            .iter()
            .map(|point| HypoTestPoint::from_json(point, tail))
            .collect::<Result<_, String>>()?;
        points.sort_by(|a, b| a.r.total_cmp(&b.r));
        Ok(HybridNewGrid {
            test_stat,
            toy_mode,
            points,
        })
    }
}

/// Add the toys of another job at the same `r`, with their weights if either job has some.
///
/// Each job's likelihood-ratio weights $w_i = p(x_i)/q_{\mathrm{job}}(x_i)$ satisfy
/// $\mathbb{E}[w_i \mathbf{1}_A(x_i)] = P(A)$, so concatenating raw weights across jobs of sizes
/// $N_1, N_2$ produces the exact unbiased pooled estimator
/// $\frac{1}{N_1+N_2}(\sum w^{(1)}\mathbf{1}_A + \sum w^{(2)}\mathbf{1}_A)$.
/// Toys without weights have the weight 1.
fn append_toys(
    q: &mut Vec<f64>,
    weights: &mut Option<Vec<f64>>,
    more_q: Vec<f64>,
    more_weights: Option<Vec<f64>>,
) {
    if weights.is_some() || more_weights.is_some() {
        let more_weights = more_weights.unwrap_or_else(|| vec![1.0; more_q.len()]);
        let weights = weights.get_or_insert_with(|| vec![1.0; q.len()]);
        weights.extend(more_weights);
    }
    q.extend(more_q);
}

/// Save a [`HybridNewGrid`] to `path` as JSON.
pub fn save_grid(grid: &HybridNewGrid, path: &Path) -> Result<(), String> {
    write_json(&grid.to_json(), path, "save_grid")
}

/// Load a [`HybridNewGrid`] from a JSON file written by [`save_grid`] OR a CMS Combine / RooStats
/// `HybridNew` ROOT file (`toys/HypoTestResult_*` or `HypoTestInverterResult`).
pub fn load_grid(path: &Path) -> Result<HybridNewGrid, String> {
    if has_root_format(path) {
        return load_grid_from_root(path, None);
    }
    HybridNewGrid::from_json(&read_json(path, "load_grid")?)
}

/// Race-free deterministic merging of multiple [`HybridNewGrid`]s (e.g. from parallel HTCondor /
/// Slurm array jobs).
///
/// Points with matching `r` (within relative tolerance `1e-9`) have their S+B and B-only toy pools
/// concatenated and their `CLs`, `CLs+b`, `CLb`, and binomial errors recomputed from the combined
/// ensemble.
pub fn merge_grids(grids: &[HybridNewGrid]) -> HybridNewGrid {
    let Some(first) = grids.first() else {
        return HybridNewGrid::new(TestStatKind::Lhc, ToyMode::Frequentist);
    };
    let mut merged = HybridNewGrid::new(first.test_stat, first.toy_mode);
    for point in grids.iter().flat_map(|grid| &grid.points) {
        merged.insert(point.clone());
    }
    merged
}

/// The exclusion metric at a signal strength.
#[derive(Debug, Clone, Copy)]
pub(super) struct CurvePoint {
    pub(super) r: f64,
    pub(super) value: f64,
    pub(super) err: f64,
}

/// Extract the observed (`quantile = None`) or expected (`quantile = Some(q)`, e.g. `0.025`, `0.16`,
/// `0.5`, `0.84`, `0.975`) upper limit and its estimated uncertainty `(limit, limit_err)` from a
/// [`HybridNewGrid`].
pub fn limit_from_grid(
    grid: &HybridNewGrid,
    cl: f64,
    rule: HybridRule,
    quantile: Option<f64>,
) -> Result<(f64, f64), String> {
    if !(cl > 0.0 && cl < 1.0) {
        return Err(format!("limit_from_grid: cl must be in (0, 1), got {cl}"));
    }
    if grid.points.is_empty() {
        return Err("limit_from_grid: grid contains no points".into());
    }
    let alpha = 1.0 - cl;
    let tail = grid.test_stat.tail_direction();

    let mut curve = Vec::with_capacity(grid.points.len());
    for point in &grid.points {
        let (value, err) = match quantile {
            None => point.metric(rule),
            Some(q) => point.expected_metric(q, rule, tail)?,
        };
        if value.is_finite() {
            let r = point.r;
            curve.push(CurvePoint { r, value, err });
        }
    }
    curve.sort_by(|a, b| a.r.total_cmp(&b.r));

    // Anchor r = 0 at CLs = 1.0 if CLs rule and grid starts above 0 with val < alpha.
    if rule == HybridRule::Cls && curve.first().is_some_and(|p| p.r > 0.0 && p.value < alpha) {
        let without_signal = CurvePoint {
            r: 0.0,
            value: 1.0,
            err: 0.0,
        };
        curve.insert(0, without_signal);
    }
    let (Some(first), Some(last), true) = (curve.first(), curve.last(), curve.len() > 1) else {
        return Err("limit_from_grid: need at least 2 grid points to interpolate a limit".into());
    };

    let crosses = |cell: &&[CurvePoint]| cell[0].value >= alpha && cell[1].value <= alpha;
    let Some(cell) = curve.windows(2).find(crosses) else {
        return Err(format!(
            "limit_from_grid: grid [{}, {}] does not bracket target {} = {} (values {} .. {})",
            g(first.r, 5),
            g(last.r, 5),
            rule.as_str(),
            g(alpha, 4),
            g(first.value, 4),
            g(last.value, 4)
        ));
    };
    Ok(Crossing::new(cell[0], cell[1], alpha).with_slope_of(&curve, alpha))
}

/// Where the metric crosses `alpha` between two neighbouring points.
pub(super) struct Crossing {
    lo: CurvePoint,
    hi: CurvePoint,
    /// Where between the points, from 0 to 1.
    fraction: f64,
}

impl Crossing {
    /// Log-linear between metrics that fall, and linear otherwise, e.g. if no toy is left in the tail at `hi`.
    pub(super) fn new(lo: CurvePoint, hi: CurvePoint, alpha: f64) -> Self {
        let (v0, v1) = (lo.value, hi.value);
        let fraction = if (v0 - alpha).abs() <= 1e-12 {
            0.0
        } else if (v1 - alpha).abs() <= 1e-12 {
            1.0
        } else if falls_log_linearly(v0, v1) {
            ((alpha.ln() - v0.ln()) / (v1.ln() - v0.ln())).clamp(0.0, 1.0)
        } else if (v1 - v0).abs() > 1e-15 {
            ((alpha - v0) / (v1 - v0)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        Crossing { lo, hi, fraction }
    }

    /// Half the distance of the points: the uncertainty if nothing better is known.
    fn half_width(&self) -> f64 {
        0.5 * (self.hi.r - self.lo.r).abs()
    }

    /// The uncertainty of the metric at the crossing.
    fn err(&self) -> f64 {
        ((1.0 - self.fraction) * self.lo.err).hypot(self.fraction * self.hi.err)
    }

    /// The uncertainty of the logarithm of the metric at the crossing.
    fn log_err(&self) -> f64 {
        let relative = |p: CurvePoint| p.err / p.value;
        ((1.0 - self.fraction) * relative(self.lo)).hypot(self.fraction * relative(self.hi))
    }

    /// The signal strength at the crossing, and its uncertainty with the slope between the two points.
    pub(super) fn between_neighbours(&self) -> (f64, f64) {
        let (lo, hi) = (self.lo, self.hi);
        let r = lo.r + (hi.r - lo.r) * self.fraction;
        let dr = (hi.r - lo.r).abs();
        let dv = (hi.value - lo.value).abs();
        let has_err = lo.err > 0.0 || hi.err > 0.0;
        let err = if falls_log_linearly(lo.value, hi.value) {
            let slope = (hi.value.ln() - lo.value.ln()).abs() / dr.max(1e-15);
            (has_err && slope > 1e-12).then(|| self.log_err() / slope)
        } else {
            (has_err && dv > 1e-15).then(|| self.err() * dr / dv)
        };
        (r, err.map_or(self.half_width(), |err| err.max(1e-12)))
    }

    /// The signal strength at the crossing, and its uncertainty `sigma_r = sigma_CLs / |dCLs/dr|` with the slope of
    /// `curve` around it. The two points alone may be too close to each other for a slope, and their distance is no
    /// uncertainty (`EXT-30`).
    fn with_slope_of(&self, curve: &[CurvePoint], alpha: f64) -> (f64, f64) {
        let (lo, hi) = (self.lo, self.hi);
        let r = if self.fraction == 1.0 {
            hi.r
        } else {
            lo.r + (hi.r - lo.r) * self.fraction
        };
        if lo.err <= 0.0 && hi.err <= 0.0 {
            // e.g. a noiseless synthetic curve
            return (r, self.half_width());
        }
        // An uncertainty of 0 is that of the anchor at r = 0, or of no toy; only the neighbours may have it.
        let is_measured = |p: &CurvePoint| {
            p.err > 0.0 || (p.r - lo.r).abs() <= 1e-12 || (p.r - hi.r).abs() <= 1e-12
        };
        let points = |wanted: &dyn Fn(&CurvePoint) -> bool| -> Vec<CurvePoint> {
            curve.iter().copied().filter(|p| wanted(p)).collect()
        };
        let far_above = (15.0 * alpha).min(0.98);

        if hi.value > 0.0 {
            let far_below = (0.02 * alpha).max(1e-6);
            let around =
                |p: &CurvePoint| p.value >= far_below && p.value <= far_above && is_measured(p);
            let mut near = points(&around);
            if !falls_significantly(&near) {
                near = points(&|p| p.value > 0.0 && p.value < 1.0 && p.err > 0.0);
            }
            if !falls_significantly(&near) {
                near = points(&|p| p.value > 0.0);
            }
            for p in &mut near {
                p.err = if p.err > 0.0 { p.err / p.value } else { 0.0 };
                p.value = p.value.ln();
            }
            if let Some(err) = err_from_slope(self.log_err(), &near) {
                return (r, err);
            }
        }
        let mut near = points(&|p| p.value <= far_above && is_measured(p));
        if !falls_significantly(&near) {
            near = curve.to_vec();
        }
        match err_from_slope(self.err(), &near) {
            Some(err) => (r, err),
            None => self.between_neighbours(),
        }
    }
}

fn falls_log_linearly(v0: f64, v1: f64) -> bool {
    v0 > 0.0 && v1 > 0.0 && v0 > v1
}

/// Whether the first point is above the last one by more than their uncertainties.
fn falls_significantly(points: &[CurvePoint]) -> bool {
    match points {
        [first, .., last] => {
            (last.r - first.r).abs() > 1e-12
                && (first.value - last.value) >= 2.0 * first.err.hypot(last.err).max(1e-6)
        }
        _ => false,
    }
}

/// The uncertainty in `r` of a metric with uncertainty `err` on a falling curve through `points`.
fn err_from_slope(err: f64, points: &[CurvePoint]) -> Option<f64> {
    let slope = weighted_slope(points).filter(|&slope| slope < -1e-12)?;
    let err = err / slope.abs();
    (err.is_finite() && err > 0.0).then_some(err.max(1e-12))
}

/// The slope of the straight line through `points` by weighted least squares, if there are 2 different ones.
fn weighted_slope(points: &[CurvePoint]) -> Option<f64> {
    if points.len() < 2 {
        return None;
    }
    let weighted: Vec<(f64, f64, f64)> = (points.iter())
        .filter(|p| p.r.is_finite() && p.value.is_finite())
        .map(|p| {
            let has_err = p.err.is_finite() && p.err > 0.0;
            let sigma = if has_err { p.err.max(1e-3) } else { 0.25 };
            (p.r, p.value, 1.0 / (sigma * sigma))
        })
        .collect();
    let sum = |term: &dyn Fn(&(f64, f64, f64)) -> f64| weighted.iter().map(term).sum::<f64>();
    let sum_w = sum(&|&(_, _, w)| w);
    if sum_w <= 0.0 {
        return None;
    }
    let mean_x = sum(&|&(x, _, w)| w * x) / sum_w;
    let mean_y = sum(&|&(_, y, w)| w * y) / sum_w;
    let s_xx = sum(&|&(x, _, w)| w * (x - mean_x) * (x - mean_x));
    let s_xy = sum(&|&(x, y, w)| w * (x - mean_x) * (y - mean_y));
    if s_xx <= 1e-24 {
        return None;
    }
    Some(s_xy / s_xx).filter(|slope| slope.is_finite())
}
