//! Workspace-free JSON snapshot persistence (`hep_combine_snapshot_v1`) and single-command
//! exact stat-vs-syst uncertainty breakdown (`G1.02`).
//!
//! Snapshots capture the complete fit/model parameter state — values, bounds (preserving `±inf`),
//! frozen flags, global observables, profiled/frozen `autoMCStats` Barlow-Beeston shifts, POIs,
//! ignored constraints, channel masks, mass, NLL, and label — so post-fit states can be saved,
//! reloaded (`--saveWorkspace` / `--snapshotName`), and conditioned without ROOT binary workspaces.
//!
//! [`breakdown`] automates Combine's multi-command snapshot + sequential `--freezeNuisanceGroups` /
//! `--freezeParameters allConstrainedNuisances` + `plot1DScan.py --breakdown` workflow in one call.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Map, Value};

use crate::fit::{fit, FitResult};
use crate::impacts::profile_interval;
use crate::model::Model;
use crate::pyfmt::g;
use crate::selector::{
    active_nuisances, resolve_group, resolve_selector_against, ParamRef, SelectorScope,
};

/// Schema identifier stored in `Snapshot::format`.
/// Format identifier written into every snapshot JSON document.
pub const SNAPSHOT_FORMAT: &str = "hep_combine_snapshot_v1";
/// Legacy format identifier accepted on read for backward compatibility.
const LEGACY_SNAPSHOT_FORMAT: &str = "combine_fit_snapshot_v1";

/// Serializable model & fit snapshot (`hep_combine_snapshot_v1`).
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    /// Schema tag (`"hep_combine_snapshot_v1"`).
    pub format: String,
    /// User/method label (e.g. `"MultiDimFit"`, `"clean"`, `"postfit"`).
    pub label: String,
    /// Optional mass hypothesis (`-m`).
    pub mass: Option<f64>,
    /// NLL at the captured point (if finite).
    pub nll: f64,
    /// Regular parameter names (`Model::names`).
    pub names: Vec<String>,
    /// Parameter values at the snapshot point.
    pub values: Vec<f64>,
    /// Parameter `(min, max)` bounds (`±inf` serialized as JSON `null`).
    pub bounds: Vec<(f64, f64)>,
    /// Whether each parameter is frozen/constant.
    pub frozen: Vec<bool>,
    /// Global observables (`Model::gobs`).
    pub gobs: Vec<f64>,
    /// Expanded bin names (`Model::bins`).
    pub bins: Vec<String>,
    /// Merged BB-lite parameter names (`Model::bb_names`).
    pub bb_names: Vec<String>,
    /// Profiled or frozen merged BB-lite shifts at the snapshot point.
    pub bb_values: Vec<f64>,
    /// Merged BB-lite global observables (`Model::bb_gobs`).
    pub bb_gobs: Vec<f64>,
    /// Per-bin BB-lite range overrides (`Model::bb_bounds`).
    pub bb_bounds: Vec<Option<(f64, f64)>>,
    /// Frozen state of each merged BB-lite bin (`Model::bb_frozen`).
    pub bb_frozen: Vec<Option<f64>>,
    /// POI names (in order; `pois[0]` is primary POI).
    pub pois: Vec<String>,
    /// Names of parameters whose Gaussian/Poisson constraints are ignored.
    pub ignored_constraints: Vec<String>,
    /// Channel mask per expanded bin (`Model::channel_mask`).
    pub channel_mask: Vec<bool>,
}

fn bound_end_to_json(v: f64) -> Value {
    if v.is_finite() { json!(v) } else { Value::Null }
}

fn bound_pair_to_json((lo, hi): (f64, f64)) -> Value {
    json!([bound_end_to_json(lo), bound_end_to_json(hi)])
}

fn parse_bound_end(v: &Value, default_inf: f64, field: &str) -> Result<f64, String> {
    match v {
        Value::Null => Ok(default_inf),
        Value::Number(n) => n
            .as_f64()
            .ok_or_else(|| format!("snapshot: invalid number in '{field}'")),
        Value::String(s) => match s.to_ascii_lowercase().as_str() {
            "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
            "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
            _ => s
                .parse::<f64>()
                .map_err(|_| format!("snapshot: invalid bound '{s}' in '{field}'")),
        },
        _ => Err(format!("snapshot: expected number or null in '{field}'")),
    }
}

fn parse_bound_pair(v: &Value, field: &str) -> Result<(f64, f64), String> {
    let arr = v
        .as_array()
        .filter(|a| a.len() == 2)
        .ok_or_else(|| format!("snapshot: expected [lo, hi] pair in '{field}'"))?;
    let lo = parse_bound_end(&arr[0], f64::NEG_INFINITY, field)?;
    let hi = parse_bound_end(&arr[1], f64::INFINITY, field)?;
    Ok((lo, hi))
}

fn req_array<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a Vec<Value>, String> {
    obj.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("snapshot: missing or invalid array '{key}'"))
}

fn parse_string_vec(obj: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    req_array(obj, key)?
        .iter()
        .map(|v| {
            v.as_str()
                .map(String::from)
                .ok_or_else(|| format!("snapshot: expected string in '{key}'"))
        })
        .collect()
}

fn parse_f64_vec(obj: &Map<String, Value>, key: &str) -> Result<Vec<f64>, String> {
    req_array(obj, key)?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| format!("snapshot: expected finite number in '{key}'"))
        })
        .collect()
}

fn parse_bool_vec(obj: &Map<String, Value>, key: &str) -> Result<Vec<bool>, String> {
    req_array(obj, key)?
        .iter()
        .map(|v| {
            v.as_bool()
                .ok_or_else(|| format!("snapshot: expected bool in '{key}'"))
        })
        .collect()
}

impl Snapshot {
    /// Capture a snapshot from `model` and a completed `fit_result` (with `mass = None`).
    pub fn capture(model: &Model, fit_result: &FitResult, label: impl Into<String>) -> Self {
        Self::capture_with_mass(model, fit_result, label, None)
    }

    /// Capture a snapshot from `model`, `fit_result`, `label`, and optional `mass`.
    pub fn capture_with_mass(
        model: &Model,
        fit_result: &FitResult,
        label: impl Into<String>,
        mass: Option<f64>,
    ) -> Self {
        let values = fit_result.point.clone();
        let free_set: HashSet<&str> = fit_result.names.iter().map(String::as_str).collect();
        let frozen: Vec<bool> = (0..model.names.len())
            .map(|k| model.constant.contains(&k) || !free_set.contains(model.names[k].as_str()))
            .collect();
        let nu_c = model.cell_coeffs(&values);
        let nu_b = model.sum_by_bin(model.cell_yields(&values).into_iter());
        let (bb_values, _) = model.bb_profile(&nu_c, &nu_b);
        Snapshot {
            format: SNAPSHOT_FORMAT.to_string(),
            label: label.into(),
            mass,
            nll: fit_result.nll,
            names: model.names.clone(),
            values,
            bounds: model.bounds.clone(),
            frozen,
            gobs: model.gobs.clone(),
            bins: model.bins.clone(),
            bb_names: model.bb_names.clone(),
            bb_values,
            bb_gobs: model.bb_gobs.clone(),
            bb_bounds: model.bb_bounds.clone(),
            bb_frozen: model.bb_frozen.clone(),
            pois: model
                .pois
                .iter()
                .map(|&k| model.names[k].clone())
                .collect(),
            ignored_constraints: model
                .ignored_constraints
                .iter()
                .map(|&k| model.names[k].clone())
                .collect(),
            channel_mask: model.channel_mask.clone(),
        }
    }

    /// Capture the current pre-fit / working state of `model` without running a fit (Combine's `"clean"` snapshot).
    pub fn capture_state(
        model: &Model,
        label: impl Into<String>,
        mass: Option<f64>,
    ) -> Self {
        let values = model.initial.clone();
        let frozen: Vec<bool> = (0..model.names.len())
            .map(|k| model.constant.contains(&k))
            .collect();
        let bb_values: Vec<f64> = (0..model.bins.len())
            .map(|b| model.bb_frozen[b].unwrap_or(model.bb_initial[b]))
            .collect();
        let nll = model.nll(&values);
        Snapshot {
            format: SNAPSHOT_FORMAT.to_string(),
            label: label.into(),
            mass,
            nll,
            names: model.names.clone(),
            values,
            bounds: model.bounds.clone(),
            frozen,
            gobs: model.gobs.clone(),
            bins: model.bins.clone(),
            bb_names: model.bb_names.clone(),
            bb_values,
            bb_gobs: model.bb_gobs.clone(),
            bb_bounds: model.bb_bounds.clone(),
            bb_frozen: model.bb_frozen.clone(),
            pois: model
                .pois
                .iter()
                .map(|&k| model.names[k].clone())
                .collect(),
            ignored_constraints: model
                .ignored_constraints
                .iter()
                .map(|&k| model.names[k].clone())
                .collect(),
            channel_mask: model.channel_mask.clone(),
        }
    }

    /// Capture a snapshot from `model` and `fit_result`, rejecting non-finite parameter or
    /// global-observable values (`CARD-16`).
    pub fn try_capture(
        model: &Model,
        fit_result: &FitResult,
        label: impl Into<String>,
    ) -> Result<Self, String> {
        Self::try_capture_with_mass(model, fit_result, label, None)
    }

    /// Capture a snapshot from `model`, `fit_result`, `label`, and optional `mass`, rejecting
    /// non-finite parameter or global-observable values (`CARD-16`).
    pub fn try_capture_with_mass(
        model: &Model,
        fit_result: &FitResult,
        label: impl Into<String>,
        mass: Option<f64>,
    ) -> Result<Self, String> {
        let snap = Self::capture_with_mass(model, fit_result, label, mass);
        snap.validate()?;
        Ok(snap)
    }

    /// Capture the current pre-fit / working state of `model` without running a fit, rejecting
    /// non-finite parameter or global-observable values (`CARD-16`).
    pub fn try_capture_state(
        model: &Model,
        label: impl Into<String>,
        mass: Option<f64>,
    ) -> Result<Self, String> {
        let snap = Self::capture_state(model, label, mass);
        snap.validate()?;
        Ok(snap)
    }

    /// Validate that all snapshot parameter values and global observables (`values`, `gobs`,
    /// `bb_values`, `bb_gobs`, `bb_frozen`, and `mass`) are finite (`CARD-16`).
    ///
    /// Note that `bounds` / `bb_bounds` may legitimately contain `±inf` (serialized as JSON `null`)
    /// and `nll` may be non-finite (serialized as `null` and reloaded as `NaN`).
    pub fn validate(&self) -> Result<(), String> {
        if let Some(m) = self.mass {
            if !m.is_finite() {
                return Err(format!("snapshot: non-finite 'mass' ({m})"));
            }
        }
        let check_vec = |field: &str, vals: &[f64], labels: &[String]| -> Result<(), String> {
            for (i, &v) in vals.iter().enumerate() {
                if !v.is_finite() {
                    let who = labels.get(i).map(String::as_str).unwrap_or("?");
                    return Err(format!(
                        "snapshot: non-finite value ({v}) in '{field}' for '{who}' (index {i})"
                    ));
                }
            }
            Ok(())
        };
        check_vec("values", &self.values, &self.names)?;
        check_vec("gobs", &self.gobs, &self.names)?;
        let bb_labels = if self.bb_names.len() == self.bb_values.len() {
            &self.bb_names
        } else {
            &self.bins
        };
        check_vec("bb_values", &self.bb_values, bb_labels)?;
        check_vec("bb_gobs", &self.bb_gobs, bb_labels)?;
        for (i, opt) in self.bb_frozen.iter().enumerate() {
            if let Some(v) = opt {
                if !v.is_finite() {
                    let who = bb_labels.get(i).map(String::as_str).unwrap_or("?");
                    return Err(format!(
                        "snapshot: non-finite value ({v}) in 'bb_frozen' for '{who}' (index {i})"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Validate and serialize to a structured `serde_json::Value` (`hep_combine_snapshot_v1`),
    /// returning `Err` if any entry in `values`, `gobs`, `bb_values`, `bb_gobs`, `bb_frozen`,
    /// or `mass` is non-finite (`CARD-16`).
    pub fn try_to_json(&self) -> Result<Value, String> {
        self.validate()?;
        Ok(self.to_json())
    }

    /// Serialize to a structured `serde_json::Value` (`hep_combine_snapshot_v1`).
    pub fn to_json(&self) -> Value {
        let bounds: Vec<Value> = self.bounds.iter().copied().map(bound_pair_to_json).collect();
        let bb_bounds: Vec<Value> = self
            .bb_bounds
            .iter()
            .map(|opt| match opt {
                Some(pair) => bound_pair_to_json(*pair),
                None => Value::Null,
            })
            .collect();
        let bb_frozen: Vec<Value> = self
            .bb_frozen
            .iter()
            .map(|opt| match opt {
                Some(v) => json!(v),
                None => Value::Null,
            })
            .collect();
        let nll = if self.nll.is_finite() {
            json!(self.nll)
        } else {
            Value::Null
        };
        json!({
            "format": self.format,
            "label": self.label,
            "mass": self.mass,
            "nll": nll,
            "names": self.names,
            "values": self.values,
            "bounds": bounds,
            "frozen": self.frozen,
            "gobs": self.gobs,
            "bins": self.bins,
            "bb_names": self.bb_names,
            "bb_values": self.bb_values,
            "bb_gobs": self.bb_gobs,
            "bb_bounds": bb_bounds,
            "bb_frozen": bb_frozen,
            "pois": self.pois,
            "ignored_constraints": self.ignored_constraints,
            "channel_mask": self.channel_mask,
        })
    }

    /// Deserialize and validate from a `serde_json::Value`.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "snapshot: root JSON value must be an object".to_string())?;
        let format = obj
            .get("format")
            .and_then(Value::as_str)
            .ok_or_else(|| "snapshot: missing 'format' field".to_string())?;
        if format != SNAPSHOT_FORMAT && format != LEGACY_SNAPSHOT_FORMAT {
            return Err(format!(
                "snapshot: unsupported format '{format}' (expected '{SNAPSHOT_FORMAT}')"
            ));
        }
        let label = obj
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mass = match obj.get("mass") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .ok_or_else(|| "snapshot: invalid 'mass'".to_string())?,
            ),
        };
        let nll = match obj.get("nll") {
            None | Some(Value::Null) => f64::NAN,
            Some(v) => v
                .as_f64()
                .ok_or_else(|| "snapshot: invalid 'nll'".to_string())?,
        };
        let names = parse_string_vec(obj, "names")?;
        let values = parse_f64_vec(obj, "values")?;
        let bounds: Vec<(f64, f64)> = req_array(obj, "bounds")?
            .iter()
            .map(|v| parse_bound_pair(v, "bounds"))
            .collect::<Result<_, _>>()?;
        let frozen = parse_bool_vec(obj, "frozen")?;
        let gobs = parse_f64_vec(obj, "gobs")?;
        let n_par = names.len();
        if values.len() != n_par
            || bounds.len() != n_par
            || frozen.len() != n_par
            || gobs.len() != n_par
        {
            return Err("snapshot: parameter arrays have mismatched lengths".into());
        }

        let bb_gobs = parse_f64_vec(obj, "bb_gobs")?;
        let n_bins = bb_gobs.len();
        let bins = if obj.contains_key("bins") {
            parse_string_vec(obj, "bins")?
        } else {
            Vec::new()
        };
        let bb_names = if obj.contains_key("bb_names") {
            parse_string_vec(obj, "bb_names")?
        } else {
            Vec::new()
        };
        let bb_values = if obj.contains_key("bb_values") {
            parse_f64_vec(obj, "bb_values")?
        } else {
            vec![0.0; n_bins]
        };
        let bb_bounds = if obj.contains_key("bb_bounds") {
            req_array(obj, "bb_bounds")?
                .iter()
                .map(|v| match v {
                    Value::Null => Ok(None),
                    other => parse_bound_pair(other, "bb_bounds").map(Some),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            vec![None; n_bins]
        };
        let bb_frozen = req_array(obj, "bb_frozen")?
            .iter()
            .map(|v| match v {
                Value::Null => Ok(None),
                other => other
                    .as_f64()
                    .map(Some)
                    .ok_or_else(|| "snapshot: invalid entry in 'bb_frozen'".to_string()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let channel_mask = parse_bool_vec(obj, "channel_mask")?;
        if bb_values.len() != n_bins
            || bb_bounds.len() != n_bins
            || bb_frozen.len() != n_bins
            || channel_mask.len() != n_bins
            || (!bins.is_empty() && bins.len() != n_bins)
            || (!bb_names.is_empty() && bb_names.len() != n_bins)
        {
            return Err("snapshot: bin arrays have mismatched lengths".into());
        }

        let pois = parse_string_vec(obj, "pois")?;
        let ignored_constraints = if obj.contains_key("ignored_constraints") {
            parse_string_vec(obj, "ignored_constraints")?
        } else {
            Vec::new()
        };

        Ok(Snapshot {
            format: format.to_string(),
            label,
            mass,
            nll,
            names,
            values,
            bounds,
            frozen,
            gobs,
            bins,
            bb_names,
            bb_values,
            bb_gobs,
            bb_bounds,
            bb_frozen,
            pois,
            ignored_constraints,
            channel_mask,
        })
    }

    /// Write this snapshot as pretty-printed JSON to `path`, rejecting non-finite parameter
    /// values (`CARD-16`) so saved snapshots are guaranteed to reload cleanly.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        let val = self
            .try_to_json()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let text =
            serde_json::to_string_pretty(&val).map_err(|e| format!("{}: {e}", path.display()))?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Read and validate a `hep_combine_snapshot_v1` JSON file from `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let val: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_json(&val).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Apply this snapshot onto `model` in place, restoring parameter values, bounds, frozen flags,
    /// global observables, profiled/frozen `autoMCStats` states, POIs, ignored constraints, and channel masks.
    ///
    /// Returns the snapshot's `mass` unless `override_mass` is `true` (in which case `Ok(None)` is returned,
    /// matching Combine's `--overrideSnapshotMass`).
    pub fn apply(&self, model: &mut Model, override_mass: bool) -> Result<Option<f64>, String> {
        if self.format != SNAPSHOT_FORMAT && self.format != LEGACY_SNAPSHOT_FORMAT {
            return Err(format!(
                "snapshot: unsupported format '{}' (expected '{SNAPSHOT_FORMAT}')",
                self.format
            ));
        }
        self.validate()?;
        let n_par = self.names.len();
        if self.values.len() != n_par
            || self.bounds.len() != n_par
            || self.frozen.len() != n_par
            || self.gobs.len() != n_par
        {
            return Err("snapshot: parameter arrays have mismatched lengths".into());
        }

        // Map regular parameters by name so reordered/equivalent models apply cleanly
        let mut new_constant = Vec::new();
        for (i, name) in self.names.iter().enumerate() {
            let Some(k) = model.names.iter().position(|n| n == name) else {
                return Err(format!("snapshot: unknown parameter '{name}' in target model"));
            };
            model.initial[k] = self.values[i];
            model.bounds[k] = self.bounds[i];
            model.gobs[k] = self.gobs[i];
            if self.frozen[i] && !new_constant.contains(&k) {
                new_constant.push(k);
            }
        }
        // Preserve constant state for any model parameter not mentioned in snapshot
        for &k in &model.constant {
            if !self.names.iter().any(|n| n == &model.names[k]) && !new_constant.contains(&k) {
                new_constant.push(k);
            }
        }
        model.constant = new_constant;

        // Restore bin-level state (`bb_gobs`, `bb_initial`, `bb_bounds`, `bb_frozen`, `channel_mask`)
        let n_bins = self.bb_gobs.len();
        if n_bins != model.bins.len() {
            return Err(format!(
                "snapshot: has {n_bins} bins, target model has {}",
                model.bins.len()
            ));
        }
        for i in 0..n_bins {
            let target_bin = if let Some(bname) = self.bins.get(i) {
                model
                    .bins
                    .iter()
                    .position(|b| b == bname)
                    .ok_or_else(|| format!("snapshot: unknown bin '{bname}' in target model"))?
            } else {
                i
            };
            model.bb_gobs[target_bin] = self.bb_gobs[i];
            model.bb_initial[target_bin] = self.bb_values[i];
            model.bb_bounds[target_bin] = self.bb_bounds[i];
            model.bb_frozen[target_bin] = self.bb_frozen[i];
            model.channel_mask[target_bin] = self.channel_mask[i];
        }

        // Restore POIs and ignored constraints
        if !self.pois.is_empty() {
            let mut poi_indices = Vec::with_capacity(self.pois.len());
            for name in &self.pois {
                let Some(k) = model.names.iter().position(|n| n == name) else {
                    return Err(format!("snapshot: unknown POI '{name}' in target model"));
                };
                if !poi_indices.contains(&k) {
                    poi_indices.push(k);
                }
            }
            model.poi = model.names[poi_indices[0]].clone();
            model.pois = poi_indices;
        }
        let mut ignored = Vec::with_capacity(self.ignored_constraints.len());
        for name in &self.ignored_constraints {
            let Some(k) = model.names.iter().position(|n| n == name) else {
                return Err(format!(
                    "snapshot: unknown ignored-constraint parameter '{name}' in target model"
                ));
            };
            if !ignored.contains(&k) {
                ignored.push(k);
            }
        }
        model.ignored_constraints = ignored;

        Ok(if override_mass { None } else { self.mass })
    }
}

impl Serialize for Snapshot {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let val = self.try_to_json().map_err(serde::ser::Error::custom)?;
        val.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Snapshot {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Snapshot::from_json(&value).map_err(serde::de::Error::custom)
    }
}

/// One sequential freezing step in a stat-vs-syst uncertainty [`Breakdown`].
#[derive(Debug, Clone, PartialEq)]
pub struct BreakdownComponent {
    /// Label of this component (requested group/selector name, or `"rest"` for remaining constrained nuisances).
    pub name: String,
    /// Names of parameters (including `prop_bin*`) frozen at this step.
    pub frozen: Vec<String>,
    /// Primary POI 68% profile-likelihood interval `[lo, best, hi]` *after* freezing through this step.
    pub interval_after: [f64; 3],
    /// Downward uncertainty attributed in quadrature: `sqrt(max(0, prev_down^2 - cur_down^2))`.
    pub down: f64,
    /// Upward uncertainty attributed in quadrature: `sqrt(max(0, prev_up^2 - cur_up^2))`.
    pub up: f64,
    /// True if the frozen interval was wider than the preceding interval (negative radicand clamped to `0`).
    pub clamped: bool,
}

/// Complete single-command stat-vs-syst uncertainty breakdown (`G1.02`).
#[derive(Debug, Clone, PartialEq)]
pub struct Breakdown {
    /// Primary POI name.
    pub poi: String,
    /// Best-fit primary POI value.
    pub best_fit: f64,
    /// Full-model 68% profile interval `[lo, best, hi]`.
    pub total: [f64; 3],
    /// Full-model downward and upward uncertainties `[down, up]`.
    pub total_err: [f64; 2],
    /// Stat-only 68% profile interval `[lo, best, hi]` (`allConstrainedNuisances` frozen at post-fit values).
    pub stat: [f64; 3],
    /// Stat-only downward and upward uncertainties `[down, up]`.
    pub stat_err: [f64; 2],
    /// Total systematic downward and upward uncertainties `[down, up]` (`sqrt(total_err^2 - stat_err^2)`).
    pub syst_err: [f64; 2],
    /// Sequential nuisance-group components (plus `"rest"` when ungrouped constrained nuisances remain).
    pub components: Vec<BreakdownComponent>,
    /// Post-fit snapshot used for freezing all groups at their best-fit values.
    pub snapshot: Snapshot,
    /// Profile NLL crossing threshold used (`0.5` for exact 1-sigma / 68.27% CL).
    pub delta_nll: f64,
}

impl Breakdown {
    /// Human-readable summary table showing total, stat, syst, and every group component.
    pub fn table(&self) -> String {
        let mut lines = vec![format!(
            "{} = {}  -{} / +{} (total)",
            self.poi,
            g(self.best_fit, 5),
            g(self.total_err[0], 4),
            g(self.total_err[1], 4),
        )];
        lines.push(format!(
            "  {:24} -{} / +{}",
            "stat",
            g(self.stat_err[0], 4),
            g(self.stat_err[1], 4),
        ));
        lines.push(format!(
            "  {:24} -{} / +{}",
            "syst (total)",
            g(self.syst_err[0], 4),
            g(self.syst_err[1], 4),
        ));
        for c in &self.components {
            let note = if c.clamped { " [clamped]" } else { "" };
            lines.push(format!(
                "  {:24} -{} / +{}  ({} frozen){note}",
                c.name,
                g(c.down, 4),
                g(c.up, 4),
                c.frozen.len(),
            ));
        }
        lines.join("\n")
    }

    /// Structured JSON representation of the uncertainty breakdown.
    pub fn to_json(&self) -> Value {
        let components: Vec<Value> = self
            .components
            .iter()
            .map(|c| {
                json!({
                    "name": c.name,
                    "frozen": c.frozen,
                    "interval_after": c.interval_after,
                    "down": c.down,
                    "up": c.up,
                    "clamped": c.clamped,
                })
            })
            .collect();
        json!({
            "poi": self.poi,
            "best_fit": self.best_fit,
            "delta_nll": self.delta_nll,
            "total": self.total,
            "total_err": self.total_err,
            "stat": self.stat,
            "stat_err": self.stat_err,
            "syst_err": self.syst_err,
            "components": components,
            "snapshot": self.snapshot.to_json(),
        })
    }
}

fn freeze_param_ref(model: &mut Model, p: ParamRef) -> bool {
    match p {
        ParamRef::Param(k) => {
            if !model.constant.contains(&k) {
                model.constant.push(k);
                true
            } else {
                false
            }
        }
        ParamRef::BbBin(b) => {
            if model.bb_frozen[b].is_none() {
                model.bb_frozen[b] = Some(model.bb_initial[b]);
                true
            } else {
                false
            }
        }
    }
}

/// Single-command exact stat-vs-syst uncertainty breakdown at exact 1-sigma (`delta_nll = 0.5`).
///
/// 1. Fits the full `model` and captures its post-fit [`Snapshot`] (including profiled `autoMCStats` shifts).
/// 2. Computes the full-model 68% profile-likelihood interval on `model.primary_poi()`.
/// 3. Sequentially freezes each entry in `groups` (group name from `Model::groups`, `"autoMCStats"`,
///    complement `"^grp"`, `"allConstrainedNuisances"`, or `"rgx{...}"`/`"var{...}"`) at post-fit values,
///    refits the 68% profile interval, and attributes each component in quadrature.
/// 4. Freezes any remaining constrained nuisances (`allConstrainedNuisances`, leaving unconstrained
///    `rateParam`/`flatParam` floating in `"stat"`) to obtain the exact statistical-only interval and
///    total systematic uncertainty.
pub fn breakdown(
    model: &Model,
    groups: &[String],
    log: &dyn Fn(&str),
) -> Result<Breakdown, String> {
    breakdown_with(model, groups, 0.5, log)
}

/// Like [`breakdown`], with a custom profile-likelihood rise `delta_nll` (e.g. `0.5` for exact 1-sigma /
/// 68.27% CL, `0.4944731145` for Combine's 68.00% CL, or `1.92072941` for 95% CL).
pub fn breakdown_with(
    model: &Model,
    groups: &[String],
    delta_nll: f64,
    log: &dyn Fn(&str),
) -> Result<Breakdown, String> {
    if !(delta_nll > 0.0 && delta_nll.is_finite()) {
        return Err(format!(
            "breakdown: delta_nll must be finite and > 0, got {delta_nll}"
        ));
    }
    let poi_idx = model.primary_poi();
    let poi = model.names[poi_idx].clone();
    if model.constant.contains(&poi_idx) {
        return Err(format!("breakdown: primary POI '{poi}' is frozen"));
    }

    // Step 0: global full-model fit (trying initial and primary_poi = 0 if in bounds, keeping deepest)
    let mut best = fit(model, &[], None, &crate::quiet)?;
    let (poi_lo_b, poi_hi_b) = model.bounds[poi_idx];
    if poi_lo_b <= 0.0 && 0.0 <= poi_hi_b {
        let start = model.with_value(&model.initial, &poi, 0.0)?;
        if let Ok(alt) = fit(model, &[], Some(&start), &crate::quiet) {
            if alt.nll < best.nll {
                best = alt;
            }
        }
    }
    let poi_hat = best.point[poi_idx];
    let snapshot = Snapshot::try_capture(model, &best, "postfit")?;

    let total = profile_interval(model, &poi, &best, delta_nll)?;
    let total_err = [(poi_hat - total[0]).max(0.0), (total[2] - poi_hat).max(0.0)];
    log(&format!(
        "breakdown {poi} = {}  -{} / +{} (total)",
        g(poi_hat, 5),
        g(total_err[0], 4),
        g(total_err[1], 4),
    ));

    // Prepare post-fit conditioned working model
    let mut m_step = model.clone();
    snapshot.apply(&mut m_step, false)?;
    for &p in &model.pois {
        m_step.constant.retain(|&c| c != p);
    }
    let mut remaining_nuis = active_nuisances(&m_step);

    let mut prev_interval = total;
    let mut prev_err = total_err;
    let mut components = Vec::new();

    for group_expr in groups {
        let targets = if group_expr == "allConstrainedNuisances"
            || group_expr == "all"
            || group_expr.starts_with("rgx{")
            || group_expr.starts_with("var{")
        {
            resolve_selector_against(
                &m_step,
                group_expr,
                &remaining_nuis,
                SelectorScope::Nuisances,
                true,
            )?
        } else {
            resolve_group(&m_step, group_expr, &remaining_nuis)?
        };
        let mut frozen_names = Vec::new();
        for p in &targets {
            if freeze_param_ref(&mut m_step, *p) {
                frozen_names.push(p.name(&m_step).to_string());
            }
        }
        let target_set: HashSet<ParamRef> = targets.into_iter().collect();
        remaining_nuis.retain(|p| !target_set.contains(p));

        let step_best = fit(&m_step, &[], Some(&best.point), &crate::quiet)?;
        let interval = profile_interval(&m_step, &poi, &step_best, delta_nll)?;
        let cur_err = [
            (interval[1] - interval[0]).max(0.0),
            (interval[2] - interval[1]).max(0.0),
        ];
        let diff_down = prev_err[0] * prev_err[0] - cur_err[0] * cur_err[0];
        let diff_up = prev_err[1] * prev_err[1] - cur_err[1] * cur_err[1];
        let clamped = diff_down < -1e-9 || diff_up < -1e-9;
        let comp_down = diff_down.max(0.0).sqrt();
        let comp_up = diff_up.max(0.0).sqrt();
        log(&format!(
            "  after freezing {group_expr} ({} params): -{} / +{}  => component -{} / +{}",
            frozen_names.len(),
            g(cur_err[0], 4),
            g(cur_err[1], 4),
            g(comp_down, 4),
            g(comp_up, 4),
        ));
        components.push(BreakdownComponent {
            name: group_expr.clone(),
            frozen: frozen_names,
            interval_after: interval,
            down: comp_down,
            up: comp_up,
            clamped,
        });
        prev_interval = interval;
        prev_err = cur_err;
    }

    // Final stat-only step: freeze all remaining constrained nuisances (incl. autoMCStats) at post-fit values
    let (stat, stat_err) = if !remaining_nuis.is_empty() {
        let mut rest_frozen = Vec::new();
        for p in &remaining_nuis {
            if freeze_param_ref(&mut m_step, *p) {
                rest_frozen.push(p.name(&m_step).to_string());
            }
        }
        let stat_best = fit(&m_step, &[], Some(&best.point), &crate::quiet)?;
        let stat_interval = profile_interval(&m_step, &poi, &stat_best, delta_nll)?;
        let stat_err = [
            (stat_interval[1] - stat_interval[0]).max(0.0),
            (stat_interval[2] - stat_interval[1]).max(0.0),
        ];
        if !groups.is_empty() {
            let diff_down = prev_err[0] * prev_err[0] - stat_err[0] * stat_err[0];
            let diff_up = prev_err[1] * prev_err[1] - stat_err[1] * stat_err[1];
            let clamped = diff_down < -1e-9 || diff_up < -1e-9;
            components.push(BreakdownComponent {
                name: "rest".into(),
                frozen: rest_frozen,
                interval_after: stat_interval,
                down: diff_down.max(0.0).sqrt(),
                up: diff_up.max(0.0).sqrt(),
                clamped,
            });
        }
        (stat_interval, stat_err)
    } else {
        (prev_interval, prev_err)
    };

    let syst_err = [
        (total_err[0] * total_err[0] - stat_err[0] * stat_err[0])
            .max(0.0)
            .sqrt(),
        (total_err[1] * total_err[1] - stat_err[1] * stat_err[1])
            .max(0.0)
            .sqrt(),
    ];
    log(&format!(
        "  stat-only: -{} / +{},  syst: -{} / +{}",
        g(stat_err[0], 4),
        g(stat_err[1], 4),
        g(syst_err[0], 4),
        g(syst_err[1], 4),
    ));

    Ok(Breakdown {
        poi,
        best_fit: poi_hat,
        total,
        total_err,
        stat,
        stat_err,
        syst_err,
        components,
        snapshot,
        delta_nll,
    })
}
