//! Results of a multi-dimensional fit, as JSON and as a table.

use serde_json::{json, Map, Value};

use super::options::MultiDimAlgo;
use crate::fit::FitResult;
use crate::pyfmt::g;

/// Points shown in the table.
const TABLE_POINTS: usize = 12;

/// One evaluated row of a `MultiDimFit` run (mirrors one entry of Combine's `limit` TTree).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiDimPoint {
    /// Values of the active POIs in the order of [`MultiDimResult::poi_names`].
    pub poi_values: Vec<f64>,
    /// $\Delta\mathrm{NLL} = \mathrm{NLL} - \mathrm{NLL}_{\mathrm{best}} \ge 0$ (no factor of 2).
    pub delta_nll: f64,
    /// Absolute NLL at this point (same convention as `FitResult::nll`).
    pub nll: f64,
    /// Combine `quantileExpected` value (`-1.0` best fit; `-0.32`/`+0.32` singles 68%; `-0.05`/`+0.05` singles 95%;
    /// `+0.32` impact; $1 - F_{\chi^2_K}(2\Delta\mathrm{NLL})$ for grid/fixed/random/fromfile; $1 - \mathrm{cl}$ for cross).
    pub quantile_expected: f64,
    /// Whether the underlying conditional fit converged (always `true` for finite `fast_scan` evaluations).
    pub converged: bool,
    /// Tracked parameter values (`--trackParameters`).
    pub tracked_params: Vec<(String, f64)>,
    /// Tracked parameter Hesse errors (`--trackErrors`).
    pub tracked_errors: Vec<(String, f64)>,
}

/// 1D profile-likelihood interval for one active POI (populated by `Singles` and `Mus`).
#[derive(Debug, Clone, PartialEq)]
pub struct SinglesInterval {
    /// Parameter name.
    pub name: String,
    /// Best-fit value $\hat\mu$.
    pub best: f64,
    /// Lower 68% endpoint.
    pub lo_68: f64,
    /// Upper 68% endpoint.
    pub hi_68: f64,
    /// Lower 68% uncertainty magnitude $\hat\mu - \mu_{\mathrm{lo}} \ge 0$.
    pub err_lo_68: f64,
    /// Upper 68% uncertainty magnitude $\mu_{\mathrm{hi}} - \hat\mu \ge 0$.
    pub err_hi_68: f64,
    /// Symmetric Hesse error from the global fit covariance matrix (NaN if singular).
    pub hesse_err: f64,
    /// Optional 95% CL interval `(lo_95, hi_95)` when `do_95` is enabled.
    pub interval_95: Option<(f64, f64)>,
    /// Whether the lower 68% search hit a parameter bound before reaching `delta_nll`.
    pub hit_lo_bound: bool,
    /// Whether the upper 68% search hit a parameter bound before reaching `delta_nll`.
    pub hit_hi_bound: bool,
}

/// One 2D confidence contour level computed by [`MultiDimAlgo::Contour2D`].
#[derive(Debug, Clone, PartialEq)]
pub struct Contour2DLevel {
    /// Confidence level (e.g. `CL_1SIGMA` or `0.95`).
    pub cl: f64,
    /// Target $2\Delta\mathrm{NLL}$ threshold $F^{-1}_{\chi^2_K}(\mathrm{cl})$ (e.g. `2.2957` or `5.9915`).
    pub level: f64,
    /// Display label (e.g. `"68% CL"`, `"95% CL"`).
    pub label: String,
    /// Smooth contour polylines `(x, y)` (closed loops repeat the first point at the end).
    pub loops: Vec<Vec<(f64, f64)>>,
    /// Exact radial Brent root-found boundary points `(x, y)` around the best fit.
    pub radial_points: Vec<(f64, f64)>,
}

/// Shift of one active POI induced by varying a nuisance parameter to its $\pm 1\sigma$ endpoints.
#[derive(Debug, Clone, PartialEq)]
pub struct PoiImpact {
    pub poi: String,
    pub best: f64,
    pub at_lo: f64,
    pub at_hi: f64,
    pub shift_lo: f64,
    pub shift_hi: f64,
    pub impact: f64,
}

/// Single-nuisance impact summary populated by [`MultiDimAlgo::Impact`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImpactEntry {
    pub nuisance: String,
    /// 68% profile-likelihood interval `[lo, best, hi]` of the nuisance.
    pub nuisance_fit: [f64; 3],
    /// Per-POI shifts induced by holding the nuisance at `lo` and `hi`.
    pub poi_impacts: Vec<PoiImpact>,
}

/// Structured axis coordinates of a regular Cartesian grid scan (`Grid` or `Contour2D`).
#[derive(Debug, Clone, PartialEq)]
pub struct GridShape {
    /// Coordinate array along each active POI dimension (`axes.len() == poi_names.len()`).
    pub axes: Vec<Vec<f64>>,
    /// Whether every point in the full Cartesian product is present in `points[1..]` (no partial slice).
    pub complete: bool,
}

/// Performance, fallback, and lower-envelope telemetry for predictor-corrector tangent
/// continuation profile scans (`Wave 5 §2`, `REV-14`).
#[non_exhaustive]
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TangentScanStats {
    /// Total scanned grid points evaluated.
    pub points_evaluated: usize,
    /// Number of grid points seeded by exact implicit profile tangent prediction
    /// $\theta_{\text{pred}}(r_{j+1}) = \theta^*(r_j) + \Delta r \, (-H_{\theta\theta}^{-1} H_{\theta r})$.
    pub predictor_steps: usize,
    /// Total `nll_and_grad` evaluations performed inside exact-Hessian Newton corrector steps.
    pub corrector_evals: usize,
    /// Total `nll_and_grad` evaluations performed inside Wave 2 L-BFGS-B fallback fits.
    pub fallback_evals: usize,
    /// Number of scanned points where a kink, bound switch, non-finite step, or slow Newton
    /// contraction triggered an automatic fallback to Wave 2 preconditioned L-BFGS-B.
    pub kink_fallbacks: usize,
    /// Number of full exact Hessian factorizations (`krylov::exact_hessian`) performed.
    pub hessian_refreshes: usize,
    /// Number of single-column `H_{\theta r}` exact HVP tangent refreshes performed between
    /// full Hessian factorizations.
    pub tangent_hvps: usize,
    /// Mean total NLL+grad evaluations per evaluated grid point during the tangent march
    /// (`(corrector_evals + fallback_evals) / points_evaluated`).
    pub mean_evals_per_point: f64,
    /// Mean NLL+grad evaluations per Newton-converged (non-fallback) grid point.
    pub mean_corrector_evals_per_point: f64,
    /// Whether post-march lower-envelope hysteresis checks (cold edge & periodic interior probes,
    /// jump/concavity detection, and bidirectional continuation wavefront propagation) ran on this
    /// scan (`REV-14`). Always `true` on 1D tangent scans with probes enabled; on 2D tangent
    /// scans, checks run along the anchor spine, every row, and cross-row 4-neighbors.
    pub envelope_checked: bool,
    /// Number of independent cold-start probe fits executed to guard against local-branch
    /// hysteresis (`REV-14`).
    pub cold_probes: usize,
    /// Number of scanned grid slots strictly improved (`> 1e-6` NLL) by cold probes or
    /// post-march continuation wavefront propagation (`REV-14`).
    pub envelope_replacements: usize,
}

impl TangentScanStats {
    /// Add the counts of another part of the scan.
    pub(super) fn merge(&mut self, other: &TangentScanStats) {
        self.points_evaluated += other.points_evaluated;
        self.predictor_steps += other.predictor_steps;
        self.corrector_evals += other.corrector_evals;
        self.fallback_evals += other.fallback_evals;
        self.kink_fallbacks += other.kink_fallbacks;
        self.hessian_refreshes += other.hessian_refreshes;
        self.tangent_hvps += other.tangent_hvps;
        self.envelope_checked |= other.envelope_checked;
        self.cold_probes += other.cold_probes;
        self.envelope_replacements += other.envelope_replacements;
        let mean = |evaluations: usize, points: usize| match points {
            0 => 0.0,
            _ => evaluations as f64 / points as f64,
        };
        let newton_points = self.points_evaluated.saturating_sub(self.kink_fallbacks);
        self.mean_evals_per_point = mean(
            self.corrector_evals + self.fallback_evals,
            self.points_evaluated,
        );
        self.mean_corrector_evals_per_point = mean(self.corrector_evals, newton_points);
    }
}

/// Complete output of [`multi_dim_fit_tangent`](super::multi_dim_fit_tangent) / [`scan_1d_predictor_corrector`](super::scan_1d_predictor_corrector): standard
/// [`MultiDimResult`] paired with [`TangentScanStats`].
#[derive(Debug, Clone)]
pub struct TangentScanResult {
    /// Standard `MultiDimFit` scan result.
    pub result: MultiDimResult,
    /// Predictor-corrector evaluation counts, Hessian refresh counts, and kink fallback telemetry.
    pub stats: TangentScanStats,
}

/// Complete output of [`multi_dim_fit`](super::multi_dim_fit).
#[derive(Debug, Clone)]
pub struct MultiDimResult {
    /// Algorithm that produced this result.
    pub algo: MultiDimAlgo,
    /// Unconditional global best fit (updated if a deeper minimum was discovered during scanning).
    pub best_fit: FitResult,
    /// Pre-fit NLL (`model.nll_prefit(&model.initial)`), matching Combine's `--saveNLL` `nll0`.
    pub nll0: f64,
    /// Global minimum NLL to which all `delta_nll` entries are referenced.
    pub best_nll: f64,
    /// Active scanned/fitted POI names (length $K$).
    pub poi_names: Vec<String>,
    /// Global best-fit coordinates of the active POIs (length $K$).
    pub best_poi_values: Vec<f64>,
    /// Number of extra floating POIs (`--floatOtherPOIs 1`), so $\mathrm{ndof} = K + n_{\text{other}}$.
    pub n_other_floating_pois: usize,
    /// All evaluated points; `points[0]` is always the global best-fit row (`quantile_expected == -1.0`, `delta_nll == 0.0`).
    pub points: Vec<MultiDimPoint>,
    /// 1D profile-likelihood intervals populated by `Singles` and `Mus`.
    pub singles_intervals: Vec<SinglesInterval>,
    /// 2D confidence contours populated by `Contour2D`.
    pub contours: Vec<Contour2DLevel>,
    /// Single-nuisance impact summary populated by `Impact`.
    pub impact: Option<ImpactEntry>,
    /// Structured grid metadata when `Grid` or `Contour2D` evaluated a regular grid.
    pub grid: Option<GridShape>,
    /// Number of non-converged (`NaN`) 2D grid cells remaining after neighbor retries in `Contour2D` (`TOY-18`).
    pub contour_nan_cells: usize,
    /// Diagnostic warnings (e.g. deeper minimum discovered, auto-expanded bounds, non-converged points).
    pub warnings: Vec<String>,
}

impl MultiDimResult {
    /// Effective $\chi^2$ degrees of freedom: $K + n_{\text{otherFloatingPOI}}$.
    pub fn ndof(&self) -> usize {
        self.poi_names.len() + self.n_other_floating_pois
    }

    /// Global best-fit `(x, y)` coordinates when at least 2 active POIs are present.
    pub fn best_point_2d(&self) -> Option<(f64, f64)> {
        if self.best_poi_values.len() >= 2 {
            Some((self.best_poi_values[0], self.best_poi_values[1]))
        } else {
            None
        }
    }

    /// Serialize the complete `MultiDimResult` as structured JSON.
    pub fn to_json(&self) -> Value {
        let mut out = object([
            ("algo", json!(self.algo.name())),
            ("poi_names", json!(self.poi_names)),
            ("best_poi_values", json!(self.best_poi_values)),
            ("nll0", json!(self.nll0)),
            ("best_nll", json!(self.best_nll)),
            ("ndof", json!(self.ndof())),
        ]);
        if self.contour_nan_cells > 0 {
            out.insert("contour_nan_cells".into(), json!(self.contour_nan_cells));
        }
        let points = self
            .points
            .iter()
            .map(|point| point.to_json(&self.poi_names));
        out.extend(object([
            ("n_other_floating_pois", json!(self.n_other_floating_pois)),
            ("converged", json!(self.best_fit.converged)),
            ("warnings", json!(self.warnings)),
            ("points", points.collect()),
        ]));
        if !self.singles_intervals.is_empty() {
            let intervals = self.singles_intervals.iter().map(SinglesInterval::to_json);
            out.insert("singles_intervals".into(), intervals.collect());
        }
        if !self.contours.is_empty() {
            let contours = self.contours.iter().map(Contour2DLevel::to_json);
            out.insert("contours".into(), contours.collect());
        }
        if let Some(impact) = &self.impact {
            out.insert("impact".into(), impact.to_json());
        }
        if let Some(GridShape { axes, complete }) = &self.grid {
            let grid = json!({ "axes": axes, "complete": complete });
            out.insert("grid".into(), grid);
        }
        Value::Object(out)
    }

    /// Format a concise human-readable summary table of this `MultiDimFit` run.
    pub fn table(&self) -> String {
        let mut out = format!(
            "MultiDimFit ({}, ndof={}, best_nll={:.6}, nll0={:.6}):\n",
            self.algo.name(),
            self.ndof(),
            self.best_nll,
            self.nll0
        );
        if self.singles_intervals.is_empty() {
            for (name, value) in self.poi_names.iter().zip(&self.best_poi_values) {
                out += &format!("  {name:24} : {value:+9.4}\n");
            }
        }
        for interval in &self.singles_intervals {
            out += &interval.table_line();
        }
        if let Some(impact) = &self.impact {
            let [lo, best, hi] = impact.nuisance_fit;
            out += &format!(
                "  Impact of {} ({best:+.4} [{lo:+.4}, {hi:+.4}]):\n",
                impact.nuisance
            );
            for poi in &impact.poi_impacts {
                out += &format!(
                    "    {:22} : {:+.4} / {:+.4}  (max {:.4})\n",
                    poi.poi, poi.shift_lo, poi.shift_hi, poi.impact
                );
            }
        }
        for contour in &self.contours {
            out += &format!(
                "  Contour {:10} (2*dNLL={:.4}): {} loop(s), {} radial pts\n",
                contour.label,
                contour.level,
                contour.loops.len(),
                contour.radial_points.len()
            );
        }
        if self.points.len() > 1 && self.singles_intervals.is_empty() && self.impact.is_none() {
            out += &self.points_table();
        }
        for warning in &self.warnings {
            out += &format!("  WARNING: {warning}\n");
        }
        out
    }

    fn points_table(&self) -> String {
        let converged = self.points.iter().filter(|p| p.converged).count();
        let total = self.points.len();
        let mut out = format!("  Points evaluated: {total} ({converged} converged)\n");
        for (i, point) in self.points.iter().take(TABLE_POINTS).enumerate() {
            let coordinates: Vec<String> = self
                .poi_names
                .iter()
                .zip(&point.poi_values)
                .map(|(name, &value)| format!("{name}={}", g(value, 5)))
                .collect();
            out += &format!(
                "    [{i:3}] {}  2*dNLL={:.4}  q={:.4}{}\n",
                coordinates.join(", "),
                2.0 * point.delta_nll,
                point.quantile_expected,
                if point.converged {
                    ""
                } else {
                    "  (not converged)"
                }
            );
        }
        if total > TABLE_POINTS {
            out += &format!("    ... ({} more points)\n", total - TABLE_POINTS);
        }
        out
    }
}

/// A JSON object with these entries, in this order.
fn object<const N: usize>(entries: [(&str, Value); N]) -> Map<String, Value> {
    entries
        .map(|(key, value)| (key.to_string(), value))
        .into_iter()
        .collect()
}

/// A JSON object of named numbers.
fn numbers(values: &[(String, f64)]) -> Value {
    values
        .iter()
        .map(|(name, value)| (name.clone(), json!(value)))
        .collect()
}

impl MultiDimPoint {
    fn to_json(&self, poi_names: &[String]) -> Value {
        let mut out = object([("poi_values", json!(self.poi_values))]);
        for (name, value) in poi_names.iter().zip(&self.poi_values) {
            out.insert(name.clone(), json!(value));
        }
        out.extend(object([
            ("delta_nll", json!(self.delta_nll)),
            ("two_delta_nll", json!(2.0 * self.delta_nll)),
            ("nll", json!(self.nll)),
            ("quantile_expected", json!(self.quantile_expected)),
            ("converged", json!(self.converged)),
        ]));
        if !self.tracked_params.is_empty() {
            out.insert("tracked_params".into(), numbers(&self.tracked_params));
        }
        if !self.tracked_errors.is_empty() {
            out.insert("tracked_errors".into(), numbers(&self.tracked_errors));
        }
        Value::Object(out)
    }
}

impl SinglesInterval {
    fn to_json(&self) -> Value {
        let mut out = object([
            ("name", json!(self.name)),
            ("best", json!(self.best)),
            ("lo_68", json!(self.lo_68)),
            ("hi_68", json!(self.hi_68)),
            ("err_lo_68", json!(self.err_lo_68)),
            ("err_hi_68", json!(self.err_hi_68)),
            ("hesse_err", json!(self.hesse_err)),
        ]);
        if let Some((lo, hi)) = self.interval_95 {
            out.extend(object([("lo_95", json!(lo)), ("hi_95", json!(hi))]));
        }
        out.extend(object([
            ("hit_lo_bound", json!(self.hit_lo_bound)),
            ("hit_hi_bound", json!(self.hit_hi_bound)),
        ]));
        Value::Object(out)
    }

    fn table_line(&self) -> String {
        let mut line = format!(
            "  {:24} : {:+9.4}  -{:.4}/+{:.4} (68%)",
            self.name, self.best, self.err_lo_68, self.err_hi_68
        );
        if let Some((lo, hi)) = self.interval_95 {
            line += &format!(
                "   -{:.4}/+{:.4} (95%)",
                (self.best - lo).max(0.0),
                (hi - self.best).max(0.0)
            );
        }
        if self.hesse_err.is_finite() {
            line += &format!("   [Hesse +/-{:.4}]", self.hesse_err);
        }
        line + "\n"
    }
}

impl Contour2DLevel {
    fn to_json(&self) -> Value {
        json!({
            "cl": self.cl,
            "level": self.level,
            "label": self.label,
            "loops": self.loops,
            "radial_points": self.radial_points,
        })
    }
}

impl ImpactEntry {
    fn to_json(&self) -> Value {
        let poi_impact = |poi: &PoiImpact| {
            json!({
                "poi": poi.poi,
                "best": poi.best,
                "at_lo": poi.at_lo,
                "at_hi": poi.at_hi,
                "shift_lo": poi.shift_lo,
                "shift_hi": poi.shift_hi,
                "impact": poi.impact,
            })
        };
        json!({
            "nuisance": self.nuisance,
            "nuisance_fit": self.nuisance_fit,
            "poi_impacts": self.poi_impacts.iter().map(poi_impact).collect::<Vec<_>>(),
        })
    }
}
