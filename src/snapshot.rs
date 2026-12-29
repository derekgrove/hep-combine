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
use std::sync::Arc;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Map, Value};

use crate::fit::{fit, FitResult};
use crate::impacts::profile_interval;
use crate::model::Model;
use crate::pyfmt::g;
use crate::selector::{
    active_nuisances, resolve_group, resolve_selector_against, ParamRef, SelectorScope,
};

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

fn check_format(format: &str) -> Result<(), String> {
    if format == SNAPSHOT_FORMAT || format == LEGACY_SNAPSHOT_FORMAT {
        return Ok(());
    }
    Err(format!(
        "snapshot: unsupported format '{format}' (expected '{SNAPSHOT_FORMAT}')"
    ))
}

/// `what` is what the arrays are of: a parameter or a bin.
fn check_lengths(what: &str, n: usize, lengths: &[usize]) -> Result<(), String> {
    if lengths.iter().all(|&length| length == n) {
        return Ok(());
    }
    Err(format!("snapshot: {what} arrays have mismatched lengths"))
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
    let ends = v.as_array().map(Vec::as_slice);
    let Some([lo, hi]) = ends else {
        return Err(format!("snapshot: expected [lo, hi] pair in '{field}'"));
    };
    let lo = parse_bound_end(lo, f64::NEG_INFINITY, field)?;
    Ok((lo, parse_bound_end(hi, f64::INFINITY, field)?))
}

/// `null` as `None`.
fn parse_optional<T>(
    v: &Value,
    parse: impl Fn(&Value) -> Result<T, String>,
) -> Result<Option<T>, String> {
    (!v.is_null()).then(|| parse(v)).transpose()
}

/// The fields of a snapshot's JSON object.
struct Fields<'a>(&'a Map<String, Value>);

impl Fields<'_> {
    /// `None` for a field that is `null` or not there.
    fn number(&self, key: &str) -> Result<Option<f64>, String> {
        let value = self.0.get(key).unwrap_or(&Value::Null);
        parse_optional(value, |v| {
            v.as_f64()
                .ok_or_else(|| format!("snapshot: invalid '{key}'"))
        })
    }

    fn array<T>(
        &self,
        key: &str,
        parse: impl Fn(&Value) -> Result<T, String>,
    ) -> Result<Vec<T>, String> {
        let entries = self.0.get(key).and_then(Value::as_array);
        let entries =
            entries.ok_or_else(|| format!("snapshot: missing or invalid array '{key}'"))?;
        entries.iter().map(parse).collect()
    }

    fn strings(&self, key: &str) -> Result<Vec<String>, String> {
        self.array(key, |v| {
            v.as_str()
                .map(String::from)
                .ok_or_else(|| format!("snapshot: expected string in '{key}'"))
        })
    }

    fn numbers(&self, key: &str) -> Result<Vec<f64>, String> {
        self.array(key, |v| {
            v.as_f64()
                .ok_or_else(|| format!("snapshot: expected finite number in '{key}'"))
        })
    }

    fn flags(&self, key: &str) -> Result<Vec<bool>, String> {
        self.array(key, |v| {
            v.as_bool()
                .ok_or_else(|| format!("snapshot: expected bool in '{key}'"))
        })
    }

    /// What `read` gives for `key`, or `default` without such a field.
    fn or<T>(
        &self,
        key: &str,
        default: Vec<T>,
        read: impl Fn(&Self, &str) -> Result<Vec<T>, String>,
    ) -> Result<Vec<T>, String> {
        if self.0.contains_key(key) {
            read(self, key)
        } else {
            Ok(default)
        }
    }
}

impl Snapshot {
    /// The settings of `model` with the point, the frozen parameters and the NLL of the caller.
    fn of_model(
        model: &Model,
        label: String,
        mass: Option<f64>,
        nll: f64,
        values: Vec<f64>,
        frozen: Vec<bool>,
        bb_values: Vec<f64>,
    ) -> Self {
        let names_of = |indices: &[usize]| {
            let names = indices.iter().map(|&k| model.names[k].clone());
            names.collect::<Vec<String>>()
        };
        Snapshot {
            format: SNAPSHOT_FORMAT.to_string(),
            label,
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
            pois: names_of(&model.pois),
            ignored_constraints: names_of(&model.ignored_constraints),
            channel_mask: model.channel_mask.clone(),
        }
    }

    /// Capture a snapshot from `model`, `fit_result`, `label`, and optional `mass`.
    pub fn capture_with_mass(
        model: &Model,
        fit_result: &FitResult,
        label: impl Into<String>,
        mass: Option<f64>,
    ) -> Self {
        let values = fit_result.point.clone();
        let free: HashSet<&str> = fit_result.names.iter().map(String::as_str).collect();
        let names = model.names.iter().enumerate();
        let frozen = names
            .map(|(k, name)| model.constant.contains(&k) || !free.contains(name.as_str()))
            .collect();
        let bin_yields = model.bin_yields(&values, true);
        let (bb_values, _) = model.bb_profile(&model.cell_coeffs(&values), &bin_yields);
        let nll = fit_result.nll;
        Self::of_model(model, label.into(), mass, nll, values, frozen, bb_values)
    }

    /// Capture the current pre-fit / working state of `model` without running a fit (Combine's `"clean"` snapshot).
    pub fn capture_state(model: &Model, label: impl Into<String>, mass: Option<f64>) -> Self {
        let values = model.initial.clone();
        let frozen = (0..model.names.len()).map(|k| model.constant.contains(&k));
        let frozen = frozen.collect();
        let shifts = model.bb_frozen.iter().zip(&model.bb_initial);
        let bb_values = shifts.map(|(frozen, &initial)| frozen.unwrap_or(initial));
        let bb_values = bb_values.collect();
        let nll = model.nll(&values);
        Self::of_model(model, label.into(), mass, nll, values, frozen, bb_values)
    }

    /// Capture a snapshot from `model` and `fit_result`, rejecting non-finite parameter or
    /// global-observable values (`CARD-16`).
    pub fn try_capture(
        model: &Model,
        fit_result: &FitResult,
        label: impl Into<String>,
    ) -> Result<Self, String> {
        let snap = Self::capture_with_mass(model, fit_result, label, None);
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
        if let Some(m) = self.mass.filter(|m| !m.is_finite()) {
            return Err(format!("snapshot: non-finite 'mass' ({m})"));
        }
        fn check(
            field: &str,
            values: impl Iterator<Item = Option<f64>>,
            labels: &[String],
        ) -> Result<(), String> {
            for (i, value) in values.enumerate() {
                if let Some(v) = value.filter(|v| !v.is_finite()) {
                    let who = labels.get(i).map_or("?", String::as_str);
                    return Err(format!(
                        "snapshot: non-finite value ({v}) in '{field}' for '{who}' (index {i})"
                    ));
                }
            }
            Ok(())
        }
        let some = |values: &[f64]| values.iter().copied().map(Some).collect::<Vec<_>>();
        check("values", some(&self.values).into_iter(), &self.names)?;
        check("gobs", some(&self.gobs).into_iter(), &self.names)?;
        let bb_labels = if self.bb_names.len() == self.bb_values.len() {
            &self.bb_names
        } else {
            &self.bins
        };
        check("bb_values", some(&self.bb_values).into_iter(), bb_labels)?;
        check("bb_gobs", some(&self.bb_gobs).into_iter(), bb_labels)?;
        check("bb_frozen", self.bb_frozen.iter().copied(), bb_labels)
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
        // a number that is not finite (an open bound, the NLL) is written as `null`
        json!({
            "format": self.format,
            "label": self.label,
            "mass": self.mass,
            "nll": self.nll,
            "names": self.names,
            "values": self.values,
            "bounds": self.bounds,
            "frozen": self.frozen,
            "gobs": self.gobs,
            "bins": self.bins,
            "bb_names": self.bb_names,
            "bb_values": self.bb_values,
            "bb_gobs": self.bb_gobs,
            "bb_bounds": self.bb_bounds,
            "bb_frozen": self.bb_frozen,
            "pois": self.pois,
            "ignored_constraints": self.ignored_constraints,
            "channel_mask": self.channel_mask,
        })
    }

    /// Deserialize and validate from a `serde_json::Value`.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or("snapshot: root JSON value must be an object")?;
        let text = |key: &str| obj.get(key).and_then(Value::as_str);
        let format = text("format").ok_or("snapshot: missing 'format' field")?;
        check_format(format)?;
        let label = text("label").unwrap_or("").to_string();
        let fields = Fields(obj);
        let mass = fields.number("mass")?;
        let nll = fields.number("nll")?.unwrap_or(f64::NAN);
        let names = fields.strings("names")?;
        let values = fields.numbers("values")?;
        let bounds = fields.array("bounds", |v| parse_bound_pair(v, "bounds"))?;
        let frozen = fields.flags("frozen")?;
        let gobs = fields.numbers("gobs")?;
        let lengths = [values.len(), bounds.len(), frozen.len(), gobs.len()];
        check_lengths("parameter", names.len(), &lengths)?;

        let bb_gobs = fields.numbers("bb_gobs")?;
        let n_bins = bb_gobs.len();
        let bins = fields.or("bins", Vec::new(), Fields::strings)?;
        let bb_names = fields.or("bb_names", Vec::new(), Fields::strings)?;
        let bb_values = fields.or("bb_values", vec![0.0; n_bins], Fields::numbers)?;
        let bb_bounds = fields.or("bb_bounds", vec![None; n_bins], |fields, key| {
            fields.array(key, |v| parse_optional(v, |v| parse_bound_pair(v, key)))
        })?;
        let bb_frozen = fields.array("bb_frozen", |v| {
            let number = |v: &Value| v.as_f64().ok_or("snapshot: invalid entry in 'bb_frozen'");
            parse_optional(v, |v| Ok(number(v)?))
        })?;
        let channel_mask = fields.flags("channel_mask")?;
        let mut lengths = vec![
            bb_values.len(),
            bb_bounds.len(),
            bb_frozen.len(),
            channel_mask.len(),
        ];
        // the names may be left out
        let names_given = [bins.len(), bb_names.len()].into_iter().filter(|&n| n > 0);
        lengths.extend(names_given);
        check_lengths("bin", n_bins, &lengths)?;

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
            pois: fields.strings("pois")?,
            ignored_constraints: fields.or("ignored_constraints", Vec::new(), Fields::strings)?,
            channel_mask,
        })
    }

    /// Write this snapshot as pretty-printed JSON to `path`, rejecting non-finite parameter
    /// values (`CARD-16`) so saved snapshots are guaranteed to reload cleanly.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let path = path.as_ref();
        let error = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let value = self.try_to_json().map_err(|e| error(&e))?;
        let text = serde_json::to_string_pretty(&value).map_err(|e| error(&e))?;
        std::fs::write(path, text + "\n").map_err(|e| error(&e))
    }

    /// Read and validate a `hep_combine_snapshot_v1` JSON file from `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        let error = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let text = std::fs::read_to_string(path).map_err(|e| error(&e))?;
        let value: Value = serde_json::from_str(&text).map_err(|e| error(&e))?;
        Self::from_json(&value).map_err(|e| error(&e))
    }

    /// Apply this snapshot onto `model` in place, restoring parameter values, bounds, frozen flags,
    /// global observables, profiled/frozen `autoMCStats` states, POIs, ignored constraints, and channel masks.
    ///
    /// Returns the snapshot's `mass` unless `override_mass` is `true` (in which case `Ok(None)` is returned,
    /// matching Combine's `--overrideSnapshotMass`).
    pub fn apply(&self, model: &mut Model, override_mass: bool) -> Result<Option<f64>, String> {
        check_format(&self.format)?;
        self.validate()?;
        let lengths = [
            self.values.len(),
            self.bounds.len(),
            self.frozen.len(),
            self.gobs.len(),
        ];
        check_lengths("parameter", self.names.len(), &lengths)?;
        let all_names = &model.names;
        let parameter = |what: &str, name: &String| {
            let index = all_names.iter().position(|n| n == name);
            index.ok_or_else(|| format!("snapshot: unknown {what} '{name}' in target model"))
        };
        // The indices of `names`, each once
        let parameters = |what: &str, names: &[String]| -> Result<Vec<usize>, String> {
            let mut indices = Vec::with_capacity(names.len());
            for name in names {
                let k = parameter(what, name)?;
                if !indices.contains(&k) {
                    indices.push(k);
                }
            }
            Ok(indices)
        };

        // Map regular parameters by name so reordered/equivalent models apply cleanly
        let mut new_constant = Vec::new();
        for (i, name) in self.names.iter().enumerate() {
            let k = parameter("parameter", name)?;
            model.initial[k] = self.values[i];
            model.bounds[k] = self.bounds[i];
            model.gobs[k] = self.gobs[i];
            if self.frozen[i] && !new_constant.contains(&k) {
                new_constant.push(k);
            }
        }
        // Preserve constant state for any model parameter not mentioned in snapshot
        for &k in &model.constant {
            if !self.names.contains(&all_names[k]) && !new_constant.contains(&k) {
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
        let lengths = [
            self.bb_values.len(),
            self.bb_bounds.len(),
            self.bb_frozen.len(),
            self.channel_mask.len(),
        ];
        check_lengths("bin", n_bins, &lengths)?;
        let structure = Arc::clone(&model.structure);
        for i in 0..n_bins {
            let target_bin = match self.bins.get(i) {
                None => i,
                Some(name) => {
                    let index = structure.bins.iter().position(|b| b == name);
                    index
                        .ok_or_else(|| format!("snapshot: unknown bin '{name}' in target model"))?
                }
            };
            model.bb_gobs[target_bin] = self.bb_gobs[i];
            model.bb_initial[target_bin] = self.bb_values[i];
            model.bb_bounds[target_bin] = self.bb_bounds[i];
            model.bb_frozen[target_bin] = self.bb_frozen[i];
            model.channel_mask[target_bin] = self.channel_mask[i];
        }

        // Restore POIs and ignored constraints
        if !self.pois.is_empty() {
            let pois = parameters("POI", &self.pois)?;
            model.poi = all_names[pois[0]].clone();
            model.pois = pois;
        }
        model.ignored_constraints =
            parameters("ignored-constraint parameter", &self.ignored_constraints)?;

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
#[derive(Debug, Clone, PartialEq, Serialize)]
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
        let mut lines = vec![
            format!(
                "{} = {}  {} (total)",
                self.poi,
                g(self.best_fit, 5),
                down_up(self.total_err)
            ),
            format!("  {:24} {}", "stat", down_up(self.stat_err)),
            format!("  {:24} {}", "syst (total)", down_up(self.syst_err)),
        ];
        for c in &self.components {
            let note = if c.clamped { " [clamped]" } else { "" };
            lines.push(format!(
                "  {:24} {}  ({} frozen){note}",
                c.name,
                down_up([c.down, c.up]),
                c.frozen.len(),
            ));
        }
        lines.join("\n")
    }

    /// Structured JSON representation of the uncertainty breakdown.
    pub fn to_json(&self) -> Value {
        json!({
            "poi": self.poi,
            "best_fit": self.best_fit,
            "delta_nll": self.delta_nll,
            "total": self.total,
            "total_err": self.total_err,
            "stat": self.stat,
            "stat_err": self.stat_err,
            "syst_err": self.syst_err,
            "components": self.components,
            "snapshot": self.snapshot.to_json(),
        })
    }
}

/// `-<down> / +<up>`
fn down_up([down, up]: [f64; 2]) -> String {
    format!("-{} / +{}", g(down, 4), g(up, 4))
}

/// The uncertainties down and up of an interval `[lo, best, hi]`.
fn errors([lo, best, hi]: [f64; 3]) -> [f64; 2] {
    [(best - lo).max(0.0), (hi - best).max(0.0)]
}

/// The part of the uncertainties `before` that is not in `after`, in quadrature, and whether one of `after` is larger.
fn quadrature(before: [f64; 2], after: [f64; 2]) -> ([f64; 2], bool) {
    let difference = [0, 1].map(|side| before[side] * before[side] - after[side] * after[side]);
    let clamped = difference.iter().any(|&d| d < -1e-9);
    (difference.map(|d| d.max(0.0).sqrt()), clamped)
}

/// Freeze `p` where it is; whether it was free.
fn freeze_param_ref(model: &mut Model, p: ParamRef) -> bool {
    match p {
        ParamRef::Param(k) => {
            let is_free = !model.constant.contains(&k);
            if is_free {
                model.constant.push(k);
            }
            is_free
        }
        ParamRef::BbBin(b) => {
            let is_free = model.bb_frozen[b].is_none();
            if is_free {
                model.bb_frozen[b] = Some(model.bb_initial[b]);
            }
            is_free
        }
    }
}

/// A model that is frozen step by step, at the values of its best fit.
struct Conditioned<'a> {
    model: Model,
    poi: &'a str,
    best: &'a FitResult,
    delta_nll: f64,
}

impl Conditioned<'_> {
    /// Freeze `targets`, fit again, and compare with the uncertainties `before`.
    fn freeze(
        &mut self,
        name: &str,
        targets: &[ParamRef],
        before: [f64; 2],
    ) -> Result<BreakdownComponent, String> {
        let mut frozen = Vec::new();
        for &p in targets {
            if freeze_param_ref(&mut self.model, p) {
                frozen.push(p.name(&self.model).to_string());
            }
        }
        let model = &self.model;
        let best = fit(model, &[], Some(&self.best.point), &crate::quiet)?;
        let interval_after = profile_interval(model, self.poi, &best, self.delta_nll)?;
        let ([down, up], clamped) = quadrature(before, errors(interval_after));
        Ok(BreakdownComponent {
            name: name.to_string(),
            frozen,
            interval_after,
            down,
            up,
            clamped,
        })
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
    let total_err = errors([total[0], poi_hat, total[2]]);
    log(&format!(
        "breakdown {poi} = {}  {} (total)",
        g(poi_hat, 5),
        down_up(total_err)
    ));

    let mut conditioned = Conditioned {
        model: model.clone(),
        poi: &poi,
        best: &best,
        delta_nll,
    };
    snapshot.apply(&mut conditioned.model, false)?;
    conditioned
        .model
        .constant
        .retain(|c| !model.pois.contains(c));
    let mut remaining = active_nuisances(&conditioned.model);

    let (mut interval, mut err) = (total, total_err);
    let mut components = Vec::new();
    for group in groups {
        let is_selector = group == "allConstrainedNuisances"
            || group == "all"
            || group.starts_with("rgx{")
            || group.starts_with("var{");
        let model = &conditioned.model;
        let targets = if is_selector {
            resolve_selector_against(model, group, &remaining, SelectorScope::Nuisances, true)?
        } else {
            resolve_group(model, group, &remaining)?
        };
        let component = conditioned.freeze(group, &targets, err)?;
        remaining.retain(|p| !targets.contains(p));
        interval = component.interval_after;
        err = errors(interval);
        log(&format!(
            "  after freezing {group} ({} params): {}  => component {}",
            component.frozen.len(),
            down_up(err),
            down_up([component.down, component.up]),
        ));
        components.push(component);
    }

    // Final stat-only step: freeze all remaining constrained nuisances (incl. autoMCStats) at post-fit values
    if !remaining.is_empty() {
        let rest = conditioned.freeze("rest", &remaining, err)?;
        interval = rest.interval_after;
        err = errors(interval);
        if !groups.is_empty() {
            components.push(rest);
        }
    }
    let (stat, stat_err) = (interval, err);
    let (syst_err, _) = quadrature(total_err, stat_err);
    log(&format!(
        "  stat-only: {},  syst: {}",
        down_up(stat_err),
        down_up(syst_err),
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
