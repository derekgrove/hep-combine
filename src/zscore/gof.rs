//! Goodness-of-fit results in the JSON of `combineTool.py -M CollectGoodnessOfFit`.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::pyfmt::g;

/// Empirical quantiles of a Goodness-of-Fit toy test-statistic distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GofQuantiles {
    /// 2.5% quantile (-2 sigma).
    pub q025: f64,
    /// 16% quantile (-1 sigma).
    pub q16: f64,
    /// 50% quantile (median).
    pub q50: f64,
    /// 84% quantile (+1 sigma).
    pub q84: f64,
    /// 97.5% quantile (+2 sigma).
    pub q975: f64,
}

impl GofQuantiles {
    /// Compute linearly interpolated empirical quantiles from `samples`. Returns `None` if `samples` is empty.
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        let mut sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return None;
        }
        sorted.sort_by(f64::total_cmp);
        Some(GofQuantiles {
            q025: quantile_sorted(&sorted, 0.025),
            q16: quantile_sorted(&sorted, 0.16),
            q50: quantile_sorted(&sorted, 0.50),
            q84: quantile_sorted(&sorted, 0.84),
            q975: quantile_sorted(&sorted, 0.975),
        })
    }

    /// Serialize to JSON (`{"0.025": .., "0.16": .., "0.5": .., "0.84": .., "0.975": ..}`).
    pub fn to_json(&self) -> Value {
        json!({
            "0.025": self.q025,
            "0.16": self.q16,
            "0.5": self.q50,
            "0.84": self.q84,
            "0.975": self.q975,
        })
    }
}

/// Goodness-of-Fit summary compatible with `combineTool.py -M CollectGoodnessOfFit` (`gof.json`) and `plotGof.py`.
///
/// The emitted JSON preserves Combine's exact schema:
/// ```json
/// {
///   "125.0": {
///     "obs": [142.8],
///     "toy": [118.4, 131.2, 149.7],
///     "p": 0.3333333333333333,
///     "p_err": 0.2721655269759087,
///     "algo": "saturated",
///     "n_toys": 3,
///     "n_dropped": 0,
///     "quantiles": {"0.025": ..., "0.16": ..., "0.5": ..., "0.84": ..., "0.975": ...}
///   }
/// }
/// ```
/// while [`GofSummary::from_json`] seamlessly reads both Combine's minimal `gof.json` (containing only `"obs"`,
/// `"toy"`, and optionally `"p"`) and `hep-combine`'s enriched format.
#[derive(Debug, Clone, PartialEq)]
pub struct GofSummary {
    /// Mass hypothesis (`mh`, Combine's default `120.0`).
    pub mass: f64,
    /// Test-statistic algorithm name (`"saturated"`, `"KS"`, `"AD"`).
    pub algo: String,
    /// Observed test-statistic value $t_{\mathrm{obs}}$.
    pub obs: f64,
    /// Valid toy test-statistic values $\{t_k\}$ (excluding failed toys with $t_k < -0.5$ or non-finite values,
    /// matching `CollectGoodnessOfFit`).
    pub toys: Vec<f64>,
    /// Number of failed/unphysical toy entries filtered out ($t_k < -0.5$ or non-finite).
    pub n_dropped: usize,
    /// Empirical tail probability $p = N(t_k \ge t_{\mathrm{obs}}) / N_{\mathrm{toys}}$ (`None` when `toys` is empty,
    /// avoiding `CollectGoodnessOfFit`'s `ZeroDivisionError`).
    pub p_value: Option<f64>,
    /// Binomial standard error $\sqrt{p(1-p)/N_{\mathrm{toys}}}$ (`None` when `toys` is empty).
    pub p_value_err: Option<f64>,
    /// Empirical quantiles of `toys` (`None` when `toys` is empty).
    pub quantiles: Option<GofQuantiles>,
}

impl GofSummary {
    /// Construct a `GofSummary` from an observed test statistic and raw toy values, filtering failed toys
    /// (`t < -0.5` or non-finite, matching Combine's `CollectGoodnessOfFit`).
    pub fn new(mass: f64, algo: impl Into<String>, obs: f64, raw_toys: &[f64]) -> Self {
        let mut summary = GofSummary {
            mass,
            algo: algo.into(),
            obs,
            toys: Vec::with_capacity(raw_toys.len()),
            n_dropped: 0,
            p_value: None,
            p_value_err: None,
            quantiles: None,
        };
        summary.merge(raw_toys);
        summary
    }

    /// Append an additional batch of raw toy evaluations and recompute `p_value`, `p_value_err`, and `quantiles`.
    pub fn merge(&mut self, more_toys: &[f64]) {
        let before = self.toys.len();
        let is_valid = |t: &f64| t.is_finite() && *t >= -0.5;
        self.toys.extend(more_toys.iter().copied().filter(is_valid));
        self.n_dropped += more_toys.len() - (self.toys.len() - before);
        self.recompute();
    }

    /// Recompute `p_value`, `p_value_err`, and `quantiles` from `obs` and `toys`.
    pub fn recompute(&mut self) {
        if self.toys.is_empty() || !self.obs.is_finite() {
            self.p_value = None;
            self.p_value_err = None;
        } else {
            let n = self.toys.len() as f64;
            let tail = self.toys.iter().filter(|&&t| t >= self.obs).count() as f64;
            let p = tail / n;
            self.p_value = Some(p);
            self.p_value_err = Some((p * (1.0 - p) / n).max(0.0).sqrt());
        }
        self.quantiles = GofQuantiles::from_samples(&self.toys);
    }

    /// Aggregate `(mass, i_toy, limit)` rows as emitted by `GoodnessOfFit` `limit` trees:
    /// `i_toy <= 0` gives the observed value and `i_toy > 0` gives toys (filtering `limit < -0.5`).
    pub fn collect_from_rows(
        rows: &[(f64, i32, f64)],
        algo: impl Into<String>,
    ) -> Result<Vec<Self>, String> {
        let algo = algo.into();
        let mut by_mass: BTreeMap<u64, (Option<f64>, Vec<f64>)> = BTreeMap::new();
        for &(mass, i_toy, value) in rows {
            if !mass.is_finite() {
                return Err("CollectGoodnessOfFit: non-finite mass value".into());
            }
            let (observed, toys) = by_mass.entry(mass.to_bits()).or_default();
            if i_toy > 0 {
                toys.push(value);
            } else if value.is_finite() {
                *observed = Some(value);
            }
        }
        let summary = |(mass, (observed, toys)): (u64, (Option<f64>, Vec<f64>))| {
            let mass = f64::from_bits(mass);
            let observed = observed.ok_or_else(|| {
                format!(
                    "CollectGoodnessOfFit: missing observed entry (iToy <= 0) for mass {}",
                    format_mass_key(mass)
                )
            })?;
            Ok(GofSummary::new(mass, algo.clone(), observed, &toys))
        };
        let mut out = by_mass
            .into_iter()
            .map(summary)
            .collect::<Result<Vec<Self>, String>>()?;
        out.sort_by(|a, b| a.mass.total_cmp(&b.mass));
        Ok(out)
    }

    /// Stringified mass key matching Combine's `str(float(mh))` (`125.0` -> `"125.0"`).
    pub fn mass_key(&self) -> String {
        format_mass_key(self.mass)
    }

    /// Serialize this mass point's inner JSON object (suitable as a value inside `gof.json`).
    pub fn entry_to_json(&self) -> Value {
        let mut entry = json!({
            "obs": [self.obs],
            "toy": self.toys,
            "p": self.p_value,
            "p_err": self.p_value_err,
            "algo": self.algo,
            "n_toys": self.toys.len(),
            "n_dropped": self.n_dropped,
        });
        if let Some(quantiles) = &self.quantiles {
            entry["quantiles"] = quantiles.to_json();
        }
        entry
    }

    /// Serialize as a full top-level `gof.json` object keyed by `self.mass_key()`.
    pub fn to_json(&self) -> Value {
        all_to_json(std::slice::from_ref(self))
    }

    /// Parse a single mass point from a `gof.json` `Value` (either top-level `{mass: {...}}` or a bare entry object).
    /// When `mass` is `None`, selects the sole mass entry in the file (or errors if multiple exist).
    pub fn from_json(value: &Value, mass: Option<&str>) -> Result<Self, String> {
        let masses = top_level(value)?;
        if is_bare_entry(masses) {
            let mass = mass.and_then(|mass| mass.parse().ok());
            return parse_gof_entry(mass.unwrap_or(120.0), masses);
        }
        let available = || masses.keys().cloned().collect::<Vec<String>>().join(", ");
        let (key, entry) = match mass {
            Some(target) => {
                let is_target = |key: &str| match (key.parse::<f64>(), target.parse::<f64>()) {
                    (Ok(key), Ok(target)) => (key - target).abs() <= 1e-6 * target.abs().max(1.0),
                    _ => false,
                };
                let exact = masses.get_key_value(target);
                let found = exact.or_else(|| masses.iter().find(|(key, _)| is_target(key)));
                found.ok_or_else(|| {
                    format!(
                        "gof.json: mass '{target}' not found (available: {})",
                        available()
                    )
                })?
            }
            None if masses.len() > 1 => {
                return Err(format!(
                    "gof.json contains multiple masses ({}); specify which mass to read",
                    available()
                ))
            }
            None => masses.iter().next().ok_or("gof.json: empty JSON object")?,
        };
        parse_mass_point(key, entry)
    }

    /// Parse all mass points from a multi-mass `gof.json` `Value`.
    pub fn from_json_all(value: &Value) -> Result<Vec<Self>, String> {
        let masses = top_level(value)?;
        if is_bare_entry(masses) {
            return Ok(vec![parse_gof_entry(120.0, masses)?]);
        }
        let points = masses
            .iter()
            .map(|(key, entry)| parse_mass_point(key, entry));
        let mut out = points.collect::<Result<Vec<Self>, String>>()?;
        out.sort_by(|a, b| a.mass.total_cmp(&b.mass));
        Ok(out)
    }

    /// Read one mass point from a `gof.json` file on disk.
    pub fn read_json(path: &Path, mass: Option<&str>) -> Result<Self, String> {
        Self::from_json(&read_file(path)?, mass)
    }

    /// Write this `GofSummary` to `path` as pretty-printed `gof.json`.
    pub fn write_json(&self, path: &Path) -> Result<(), String> {
        write_file(path, &self.to_json())
    }

    /// Read all mass points from a `gof.json` file on disk.
    pub fn read_all_json(path: &Path) -> Result<Vec<Self>, String> {
        Self::from_json_all(&read_file(path)?)
    }

    /// Write multiple mass points into one combined `gof.json` file.
    pub fn write_all_json(summaries: &[Self], path: &Path) -> Result<(), String> {
        write_file(path, &all_to_json(summaries))
    }

    /// One-line human-readable summary.
    pub fn summary_line(&self) -> String {
        let p_value = match (self.p_value, self.p_value_err) {
            (Some(p), Some(error)) => format!(", p = {p:.4} +/- {error:.4}"),
            _ => " (no p-value)".to_string(),
        };
        format!(
            "GoF ({}, m={}): obs = {}, toys = {}{p_value}",
            self.algo,
            self.mass_key(),
            g(self.obs, 4),
            self.toys.len()
        )
    }
}

fn all_to_json(summaries: &[GofSummary]) -> Value {
    let entry = |summary: &GofSummary| (summary.mass_key(), summary.entry_to_json());
    Value::Object(summaries.iter().map(entry).collect())
}

fn read_file(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_file(path: &Path, value: &Value) -> Result<(), String> {
    std::fs::write(path, format!("{value:#}\n")).map_err(|e| format!("{}: {e}", path.display()))
}

fn top_level(value: &Value) -> Result<&Map<String, Value>, String> {
    let object = value.as_object();
    object.ok_or_else(|| "gof.json: top-level value must be a JSON object".to_string())
}

/// Whether a file has the entry of one mass without the mass.
fn is_bare_entry(object: &Map<String, Value>) -> bool {
    object
        .get("obs")
        .is_some_and(|observed| !observed.is_object())
}

fn parse_mass_point(key: &str, entry: &Value) -> Result<GofSummary, String> {
    let mass = key
        .parse::<f64>()
        .map_err(|_| format!("gof.json: mass key '{key}' is not a number"))?;
    let entry = entry
        .as_object()
        .ok_or_else(|| format!("gof.json: entry for mass '{key}' must be an object"))?;
    parse_gof_entry(mass, entry)
}

fn parse_gof_entry(mass: f64, entry: &Map<String, Value>) -> Result<GofSummary, String> {
    let observed = match entry.get("obs") {
        Some(Value::Array(values)) => values
            .first()
            .and_then(Value::as_f64)
            .ok_or("gof.json: 'obs' array is empty or non-numeric")?,
        Some(Value::Number(value)) => value.as_f64().ok_or("gof.json: 'obs' is not a valid f64")?,
        _ => return Err("gof.json: missing 'obs' field".into()),
    };
    let toys: Vec<f64> = match entry.get("toy").or_else(|| entry.get("toys")) {
        Some(Value::Array(values)) => values.iter().filter_map(Value::as_f64).collect(),
        Some(_) => return Err("gof.json: 'toy' must be a JSON array".into()),
        None => Vec::new(),
    };
    let algo = entry.get("algo").and_then(Value::as_str);
    let mut summary = GofSummary::new(mass, algo.unwrap_or("saturated"), observed, &toys);
    if let Some(dropped) = entry.get("n_dropped").and_then(Value::as_u64) {
        summary.n_dropped = summary.n_dropped.max(dropped as usize);
    }
    // If the input file had no toys but explicitly stored a precomputed p-value, preserve it.
    if summary.toys.is_empty() {
        summary.p_value = entry.get("p").and_then(Value::as_f64);
        summary.p_value_err = entry.get("p_err").and_then(Value::as_f64);
    }
    Ok(summary)
}

fn format_mass_key(mass: f64) -> String {
    if mass.is_finite() && mass.fract() == 0.0 {
        format!("{mass:.1}")
    } else {
        format!("{mass}")
    }
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}
