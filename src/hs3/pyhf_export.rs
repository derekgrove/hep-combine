//! Export to pyhf workspaces.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use serde_json::{json, Value};

use crate::error::{EngineError, EngineResult};
use crate::formula::Expr;
use crate::model::{Model, YieldScale};

use super::{
    channels_of, errors_with_bb, expr_to_string, finite_json_bounds, morph_variations,
    nominal_denominator, own_normalisation, Channel, ExportContext, Sample, PYHF_VERSION,
};

/// Result of exporting a binned [`Model`] to a `pyhf` `v1.0.0` JSON workspace, including any
/// explicit likelihood-approximation warnings (`EXT-21`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PyhfExport {
    /// Pretty-printed, schema-valid `pyhf` `v1.0.0` JSON string.
    pub json: String,
    /// Human-readable warnings describing constructs exported with known `pyhf` approximations
    /// (e.g. asymmetric `lnN` `normsys` code4 vs Combine AsymPow, Gaussian `autoMCStats` -> `staterror`).
    pub warnings: Vec<String>,
}

/// Decompose a pure linear single-parameter scaling `Expr` (`c`, `@i`, `c * @i`, `@i * c`, `@i / c`)
/// into `(const_scale, Option<param_idx>)`.
///
/// Returns `None` for ANY general, non-linear, or multi-parameter formula (such as `(@0*@0)`,
/// `(@0*@1)`, or `0.8 + 0.2*@0`) that `pyhf` `v1.0.0` cannot represent faithfully (`EXT-21`).
fn extract_linear_single_param_formula(
    expr: &Expr,
    args: &[usize],
) -> Option<(f64, Option<usize>)> {
    match expr {
        Expr::Number(v) if v.is_finite() => Some((*v, None)),
        Expr::Arg(i) => args.get(*i).copied().map(|p| (1.0, Some(p))),
        Expr::Binary('*', a, b) => {
            let (ca, pa) = extract_linear_single_param_formula(a, args)?;
            let (cb, pb) = extract_linear_single_param_formula(b, args)?;
            match (pa, pb) {
                (None, p) | (p, None) => Some((ca * cb, p)),
                (Some(_), Some(_)) => None,
            }
        }
        Expr::Binary('/', a, b) => {
            let (ca, pa) = extract_linear_single_param_formula(a, args)?;
            let (cb, pb) = extract_linear_single_param_formula(b, args)?;
            if pb.is_none() && cb != 0.0 && cb.is_finite() {
                Some((ca / cb, pa))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extract a `pyhf` `shapesys` base name from an imported `pyhf` `shapesys` `CellStat` parameter name.
fn pyhf_shapesys_base_name(full: &str, ch_name: &str, proc_name: &str) -> String {
    if let Some((prefix, suffix)) = full.rsplit_once("_bin") {
        if !prefix.is_empty() && !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
            return prefix.to_string();
        }
    }
    format!("shapesys_{ch_name}_{proc_name}")
}

/// Export a binned [`Model`] to a standard, deterministic, schema-valid `pyhf` `v1.0.0` JSON
/// workspace together with explicit approximation warnings (`EXT-21`).
///
/// Refuses loudly (`Err`) naming the offending construct/parameter for anything `pyhf` `v1.0.0`
/// cannot represent faithfully:
/// - Non-trivial / non-linear / multi-parameter `rateParam` formulas (e.g. `(@0*@0)`),
///   `YieldScale::Expr` physics-model formulas, and `constr` formula constraints;
/// - Combine `gmN` Poisson systematics;
/// - Combine per-process `autoMCStats` (`CellStat` Poisson/Gaussian below threshold);
/// - Non-uniform flat `lnU` nuisances that cannot map to a bounded `normfactor`;
/// - Asymmetric (bifurcated Gaussian) `param` constraints and masked channels.
///
/// Records explicit warnings in [`PyhfExport::warnings`] whenever an exported construct uses an
/// approximate `pyhf` counterpart (asymmetric `lnN` `normsys`, Gaussian `autoMCStats` `staterror`,
/// or `shape` morphing with `scale != 1` / `log` morphing). All emitted bounds are strictly finite.
pub fn export_pyhf_json_with_warnings(model: &Model) -> Result<PyhfExport, String> {
    export_pyhf_json_with_warnings_typed(model).map_err(String::from)
}

/// An [`EngineError::Unsupported`] that points to the HS3 export.
fn not_in_pyhf(code: &'static str, message: fmt::Arguments<'_>) -> EngineError {
    EngineError::unsupported(
        code,
        format!("export_pyhf_json: {message}; use HS3 v0.2 (--to-hs3) for exact export"),
    )
}

fn name_or<'n>(names: &'n [String], index: usize, fallback: &'n str) -> &'n str {
    names.get(index).map_or(fallback, String::as_str)
}

/// Refuse constructs that pyhf cannot represent at all (`EXT-21`).
fn check_pyhf_can_represent(ctx: &ExportContext<'_>) -> EngineResult<()> {
    let model = ctx.model;
    if let Some(ye) = model.yield_exprs.first() {
        return Err(not_in_pyhf(
            "pyhf_yield_formula",
            format_args!(
                "cannot represent yield formula '{}' ({}) in pyhf v1.0.0 (pyhf has no formula modifier)",
                ye.name,
                expr_to_string(&ye.expr)
            ),
        ));
    }
    if let Some(fc) = model.formula_constraints.first() {
        return Err(not_in_pyhf(
            "pyhf_formula_constraint",
            format_args!(
                "cannot represent formula constraint '{}' ({}) in pyhf v1.0.0 (pyhf has no formula constraint)",
                fc.name,
                expr_to_string(&fc.expr)
            ),
        ));
    }
    if let Some(ex) = model.exotic_constraints.first() {
        return Err(not_in_pyhf(
            "pyhf_exotic_constraint",
            format_args!(
                "cannot represent exotic constraint '{}' in pyhf v1.0.0",
                ex.name()
            ),
        ));
    }
    if model.channel_mask.contains(&true) {
        let mut masked: Vec<&str> = Vec::new();
        for channel in channels_of(model) {
            if channel.bins.iter().any(|&b| model.channel_mask[b]) {
                masked.push(channel.name);
            }
        }
        return Err(not_in_pyhf(
            "pyhf_masked_channel",
            format_args!(
                "cannot represent masked channel(s) [{}] in pyhf v1.0.0",
                masked.join(", ")
            ),
        ));
    }
    if let Some(c) = model.constraints.iter().find(|c| c.is_asymmetric()) {
        return Err(not_in_pyhf(
            "pyhf_asymmetric_constraint",
            format_args!(
                "cannot represent asymmetric bifurcated Gaussian constraint on parameter '{}' (sigma_down={}, sigma_up={}) in pyhf v1.0.0",
                name_or(&model.names, c.index, "<unknown>"),
                c.sigma_down,
                c.sigma_up
            ),
        ));
    }
    if !model.ignored_constraints.is_empty() {
        return Err(not_in_pyhf(
            "pyhf_ignored_constraint",
            format_args!(
                "cannot represent ignored constraint(s) [{}] in pyhf v1.0.0",
                ctx.param_names(&model.ignored_constraints).join(", ")
            ),
        ));
    }
    let constraint_of = |k: usize| model.constraints.iter().find(|c| c.index == k);
    for rp in 0..model.n_rp {
        let k = model.n_lnn + rp;
        if ctx.is_gmn(rp) {
            return Err(not_in_pyhf(
                "pyhf_gmn",
                format_args!(
                    "cannot faithfully represent Combine 'gmN' systematic '{}' (N={}) in pyhf v1.0.0 (pyhf has no exact equivalent for Combine gmN event-count/cross-channel Poisson systematics)",
                    name_or(&model.rp_names, rp, "<gmN>"),
                    model.gobs.get(k).copied().unwrap_or(0.0)
                ),
            ));
        }
        // `PHYS-10`: Refuse Gaussian-constrained non-`lumi` `rateParam`s rather than silently
        // exporting them as unconstrained `normfactor`s (pyhf ignores `auxdata`/`sigmas` on `normfactor`).
        let name = name_or(&model.rp_names, rp, "<rateParam>");
        let is_active = !model.rate_param_cells[rp].is_empty()
            || model
                .formulas
                .iter()
                .any(|f| !f.cells.is_empty() && f.args.contains(&k));
        if let Some(c) = constraint_of(k).filter(|_| is_active && name != "lumi") {
            return Err(not_in_pyhf(
                "pyhf_constrained_rate_param",
                format_args!(
                    "cannot faithfully represent Gaussian-constrained rateParam '{name}' \
                     (mean={}, sigma={}) in pyhf v1.0.0 (pyhf 'normfactor' is unconstrained and ignores \
                     auxdata/sigmas; only 'lumi' supports a Gaussian constraint)",
                    c.mean, c.sigma_up
                ),
            ));
        }
    }
    // Also refuse Gaussian-constrained non-`lumi` POIs exported as `normfactor` (`PHYS-10`).
    for &poi in &model.pois {
        let name = name_or(&model.names, poi, "<poi>");
        if let Some(c) = constraint_of(poi).filter(|_| name != "lumi") {
            return Err(not_in_pyhf(
                "pyhf_constrained_poi",
                format_args!(
                    "cannot faithfully represent Gaussian-constrained POI '{name}' \
                     (mean={}, sigma={}) in pyhf v1.0.0 (pyhf 'normfactor' is unconstrained)",
                    c.mean, c.sigma_up
                ),
            ));
        }
    }
    // Combine per-process `autoMCStats`, Gaussian or Poisson (`prop_bin*`). Other Poisson `CellStat`s
    // come from an imported pyhf `shapesys`.
    for cs in &model.cell_stats {
        let name = name_or(&model.names, cs.param, "<cell_stat>");
        if cs.poisson.is_none() {
            return Err(not_in_pyhf(
                "pyhf_per_process_mc_stats",
                format_args!(
                    "cannot faithfully represent Combine per-process Gaussian autoMCStats parameter '{name}' in pyhf v1.0.0"
                ),
            ));
        }
        if name.starts_with("prop_bin") {
            return Err(not_in_pyhf(
                "pyhf_per_process_mc_stats",
                format_args!(
                    "cannot faithfully represent Combine Poisson-regime per-process autoMCStats parameter '{name}' in pyhf v1.0.0 (pyhf shapesys semantics differ and collide across processes)"
                ),
            ));
        }
    }
    Ok(())
}

/// Bounds of the uniform flat `lnU` nuisances, which map EXACTLY to a bounded `pyhf` `normfactor`
/// (`inits = [1.0]`, `bounds = [[lo, hi]]`) with zero likelihood distortion.
///
/// Refuses any non-uniform/morphed flat `lnU` rather than silently adding a Gaussian constraint.
fn uniform_lnu_bounds(model: &Model) -> EngineResult<HashMap<usize, (f64, f64)>> {
    let is_morph = |k: usize| {
        let mut morphs = model.templates.iter().flat_map(|t| &t.morphs);
        morphs.any(|m| m.param == k)
    };
    let mut bounds = HashMap::new();
    for (k, col) in model.lnn.iter().enumerate().take(model.n_lnn) {
        if col.cells.is_empty() || !model.is_flat(k) {
            continue;
        }
        let name = name_or(&model.lnn_names, k, "<lnU>");
        if is_morph(k) {
            return Err(not_in_pyhf(
                "pyhf_flat_shape",
                format_args!(
                    "cannot faithfully represent flat shape nuisance '{name}' (`shapeU`) in pyhf v1.0.0 (pyhf histosys always adds a unit Gaussian constraint)"
                ),
            ));
        }
        let (log_hi, log_lo) = (col.log_hi[0], col.log_lo[0]);
        if log_hi.abs() < 1e-15 && log_lo.abs() < 1e-15 {
            continue;
        }
        let is_uniform = col
            .log_hi
            .iter()
            .zip(&col.log_lo)
            .all(|(&a, &b)| (a - log_hi).abs() < 1e-14 && (b - log_lo).abs() < 1e-14);
        if !is_uniform {
            return Err(not_in_pyhf(
                "pyhf_nonuniform_lnu",
                format_args!(
                    "cannot faithfully represent non-uniform flat 'lnU' systematic '{name}' in pyhf v1.0.0 (pyhf normsys adds a unit Gaussian constraint)"
                ),
            ));
        }
        let (hi, lo) = (log_hi.exp(), (-log_lo).exp());
        bounds.insert(k, if lo <= hi { (lo, hi) } else { (hi, lo) });
    }
    Ok(bounds)
}

/// A constant times at most one parameter.
type LinearFormula = (f64, Option<usize>);

/// The `rateParam` formulas in the only form pyhf can represent, `c` or `c * @0` with `c > 0` and
/// a non-Poisson parameter (`EXT-21`). `None` for formulas without cells.
fn linear_rate_param_formulas(ctx: &ExportContext<'_>) -> EngineResult<Vec<Option<LinearFormula>>> {
    const CODE: &str = "pyhf_rate_param_formula";
    let model = ctx.model;
    let mut linear = Vec::with_capacity(model.formulas.len());
    for fm in &model.formulas {
        if fm.cells.is_empty() {
            linear.push(None);
            continue;
        }
        let Some((scale, param)) = extract_linear_single_param_formula(&fm.expr, &fm.args) else {
            return Err(not_in_pyhf(
                CODE,
                format_args!(
                    "cannot represent rateParam formula '{}' = '{}' (args: [{}]) in pyhf v1.0.0 (pyhf has no formula modifier)",
                    fm.name,
                    expr_to_string(&fm.expr),
                    ctx.param_names(&fm.args).join(", ")
                ),
            ));
        };
        if !(scale.is_finite() && scale > 0.0) {
            return Err(not_in_pyhf(
                CODE,
                format_args!(
                    "cannot represent rateParam formula '{}' = '{}' with non-positive scale {scale} in pyhf v1.0.0",
                    fm.name,
                    expr_to_string(&fm.expr)
                ),
            ));
        }
        if let Some(k) = param.filter(|k| ctx.poisson_set.contains(k)) {
            return Err(not_in_pyhf(
                CODE,
                format_args!(
                    "cannot represent rateParam formula '{}' referencing Poisson parameter '{}' in pyhf v1.0.0",
                    fm.name,
                    name_or(&model.names, k, "<param>")
                ),
            ));
        }
        linear.push(Some((scale, param)));
    }
    Ok(linear)
}

fn push_unique_name(names: &mut Vec<String>, name: &str) {
    if !names.iter().any(|known| known == name) {
        names.push(name.to_string());
    }
}

/// The state of a pyhf export while its samples are written.
struct PyhfExporter<'a> {
    ctx: &'a ExportContext<'a>,
    lnu_bounds: HashMap<usize, (f64, f64)>,
    linear_formulas: Vec<Option<LinearFormula>>,
    /// Names of all modifiers written so far.
    emitted_params: HashSet<String>,
    /// The channel and process of each `shapesys`, whose names must be unique.
    shapesys_owner: HashMap<String, (String, String)>,
    // Names for the approximation warnings, in the order of their first use.
    asymmetric_lnn: Vec<String>,
    staterror_channels: Vec<String>,
    interpolated_shapes: Vec<String>,
}

/// A shape variation: its parameter's index and name, and the yields at +1 and -1 sigma.
type Histosys = (usize, String, Vec<f64>, Vec<f64>);

impl PyhfExporter<'_> {
    fn push_modifier(&mut self, modifiers: &mut Vec<Value>, name: &str, kind: &str, data: Value) {
        self.emitted_params.insert(name.to_string());
        modifiers.push(json!({ "name": name, "type": kind, "data": data }));
    }

    fn push_normsys(
        &mut self,
        modifiers: &mut Vec<Value>,
        name: &str,
        (hi, lo): (f64, f64),
        is_asymmetric: bool,
    ) {
        if is_asymmetric {
            push_unique_name(&mut self.asymmetric_lnn, name);
        }
        self.push_modifier(modifiers, name, "normsys", json!({ "hi": hi, "lo": lo }));
    }

    /// The constant factors of the `rateParam` formulas per bin, and the parameters in them.
    fn formula_factors(
        &self,
        channel: &str,
        sample: &Sample<'_>,
    ) -> EngineResult<(Vec<f64>, Vec<usize>)> {
        let model = self.ctx.model;
        let n_present = sample.cells().count();
        let mut scales = vec![1.0; sample.slots.len()];
        let mut params: Vec<usize> = Vec::new();
        let mut formulas = sample.bins_by(|c| self.ctx.cell_formulas[c].iter().copied());
        formulas.sort_unstable();
        for (fi, bins) in formulas {
            let name = &model.formulas[fi].name;
            let process = sample.process;
            let Some((scale, param)) = self.linear_formulas[fi] else {
                continue;
            };
            if param.is_some() && bins.len() != n_present {
                return Err(not_in_pyhf(
                    "pyhf_partial_bin_formula",
                    format_args!(
                        "rateParam formula '{name}' applies to only {}/{n_present} bins of sample '{process}' in channel '{channel}' (pyhf normfactor scales all bins equally)",
                        bins.len()
                    ),
                ));
            }
            for loc in bins {
                scales[loc] *= scale;
            }
            let Some(k) = param else {
                continue;
            };
            let is_already_a_factor = params.contains(&k)
                || sample.cells().any(|(_, c)| {
                    model.cell_yield_scale[c] == YieldScale::Param(k)
                        || model.cell_rate_params[c]
                            .iter()
                            .any(|&rp| model.n_lnn + rp == k)
                });
            if is_already_a_factor {
                return Err(not_in_pyhf(
                    "pyhf_quadratic_formula",
                    format_args!(
                        "rateParam formula '{name}' multiplies sample '{process}' in '{channel}' by parameter '{}' which already scales that sample (quadratic scaling is not representable in pyhf v1.0.0)",
                        name_or(&model.names, k, "<param>")
                    ),
                ));
            }
            params.push(k);
        }
        Ok((scales, params))
    }

    /// Factors of all bins of a sample: POIs, then rateParams and the parameters of their formulas,
    /// then uniform flat `lnU` nuisances (exact likelihood parity).
    fn normfactors(
        &mut self,
        sample: &Sample<'_>,
        formula_params: Vec<usize>,
        modifiers: &mut Vec<Value>,
    ) {
        let ctx = self.ctx;
        let model = ctx.model;
        let pois: BTreeSet<usize> = sample
            .cells()
            .filter_map(|(_, c)| match model.cell_yield_scale[c] {
                YieldScale::Param(k) => Some(k),
                YieldScale::One | YieldScale::Expr(_) => None,
            })
            .collect();
        let mut rate_params: BTreeSet<usize> = formula_params.into_iter().collect();
        for (_, c) in sample.cells() {
            rate_params.extend(model.cell_rate_params[c].iter().map(|&rp| model.n_lnn + rp));
        }
        let lnu = (0..model.lnn_names.len()).filter(|k| {
            self.lnu_bounds.contains_key(k)
                && sample
                    .cells()
                    .any(|(_, c)| ctx.lnn_maps[*k].contains_key(&c))
        });
        let mut factors: Vec<(&String, &str)> = Vec::new();
        for k in pois {
            factors.extend(model.names.get(k).map(|name| (name, "normfactor")));
        }
        for k in rate_params {
            let is_constrained = model.constraints.iter().any(|c| c.index == k);
            factors.extend(model.names.get(k).map(|name| match name.as_str() {
                "lumi" if is_constrained => (name, "lumi"),
                _ => (name, "normfactor"),
            }));
        }
        factors.extend(lnu.map(|k| (&model.lnn_names[k], "normfactor")));
        let mut seen: HashSet<&String> = HashSet::new();
        for (name, kind) in factors {
            if seen.insert(name) {
                self.push_modifier(modifiers, name, kind, Value::Null);
            }
        }
    }

    /// lnN effects as `normsys`. Where they differ between bins, the rest goes to a `histosys`,
    /// unless the nuisance already morphs the template of the sample.
    fn lnn_modifiers(
        &mut self,
        sample: &Sample<'_>,
        yields: &[f64],
        modifiers: &mut Vec<Value>,
    ) -> Vec<Histosys> {
        let ctx = self.ctx;
        let model = ctx.model;
        let template_morphs = ctx.template_of(sample).map_or(&[][..], |t| &t.morphs);
        let differs_from_1 = |v: f64| (v - 1.0).abs() > 1e-14;
        let mut histosys = Vec::new();
        for (k, name) in model.lnn_names.iter().enumerate() {
            if self.lnu_bounds.contains_key(&k) {
                continue;
            }
            // (log_hi, log_lo) per bin, 0 in cells the nuisance does not act on
            let effects: Vec<Option<(f64, f64)>> = sample
                .slots
                .iter()
                .map(|cell| Some(ctx.lnn_maps[k].get(&(*cell)?).copied().unwrap_or_default()))
                .collect();
            let present = || effects.iter().flatten().copied();
            let Some((log_hi, log_lo)) =
                present().find(|(hi, lo)| hi.abs() > 1e-15 || lo.abs() > 1e-15)
            else {
                continue;
            };
            let (first_hi, first_lo) = present().next().unwrap_or_default();
            let is_uniform = !present()
                .any(|(hi, lo)| (hi - first_hi).abs() > 1e-14 || (lo - first_lo).abs() > 1e-14);
            if is_uniform {
                let (hi, lo) = (first_hi.exp(), (-first_lo).exp());
                if differs_from_1(hi) || differs_from_1(lo) {
                    let is_asymmetric = (first_hi - first_lo).abs() > 1e-9;
                    self.push_normsys(modifiers, name, (hi, lo), is_asymmetric);
                }
                continue;
            }

            let shifted = |factor: fn((f64, f64)) -> f64| -> Vec<f64> {
                (yields.iter().zip(&effects))
                    .map(|(y, effect)| y * factor(effect.unwrap_or_default()))
                    .collect()
            };
            let hi_yields = shifted(|(log_hi, _)| log_hi.exp());
            let lo_yields = shifted(|(_, log_lo)| (-log_lo).exp());
            let nominal: f64 = yields.iter().sum();
            let hi_sum: f64 = hi_yields.iter().sum();
            let lo_sum: f64 = lo_yields.iter().sum();
            if !(nominal > 0.0 && hi_sum > 0.0 && lo_sum > 0.0) {
                let is_asymmetric = (log_hi - log_lo).abs() > 1e-9;
                let sides = (log_hi.exp(), (-log_lo).exp());
                self.push_normsys(modifiers, name, sides, is_asymmetric);
                continue;
            }
            let (hi_norm, lo_norm) = (hi_sum / nominal, lo_sum / nominal);
            if differs_from_1(hi_norm) || differs_from_1(lo_norm) {
                let is_asymmetric = (hi_norm.ln() + lo_norm.ln()).abs() > 1e-9;
                self.push_normsys(modifiers, name, (hi_norm, lo_norm), is_asymmetric);
            }
            if template_morphs.iter().any(|m| m.param == k) {
                continue;
            }
            let hi_shape: Vec<f64> = hi_yields.iter().map(|v| v / hi_norm).collect();
            let lo_shape: Vec<f64> = lo_yields.iter().map(|v| v / lo_norm).collect();
            let differs_from_nominal =
                |shape: &[f64]| shape.iter().zip(yields).any(|(v, y)| (v - y).abs() > 1e-12);
            if differs_from_nominal(&hi_shape) || differs_from_nominal(&lo_shape) {
                histosys.push((k, name.clone(), hi_shape, lo_shape));
            }
        }
        histosys
    }

    /// The morphs of the template of a sample in events; `scales` are its constant factors.
    fn template_histosys(&mut self, sample: &Sample<'_>, scales: &[f64]) -> Vec<Histosys> {
        let model = self.ctx.model;
        let Some(t) = self.ctx.template_of(sample) else {
            return Vec::new();
        };
        let template_bin: HashMap<usize, usize> =
            t.cells.iter().enumerate().map(|(tb, &c)| (c, tb)).collect();
        let mut histosys = Vec::with_capacity(t.morphs.len());
        for m in &t.morphs {
            let (hi, lo) = morph_variations(t, m, true);
            let hi_denom = own_normalisation(t, &hi).unwrap_or_else(|| nominal_denominator(t));
            let lo_denom = own_normalisation(t, &lo).unwrap_or_else(|| nominal_denominator(t));
            let mut hi_data = vec![0.0; sample.slots.len()];
            let mut lo_data = vec![0.0; sample.slots.len()];
            for (loc, c) in sample.cells() {
                if let Some(&tb) = template_bin.get(&c) {
                    let coeff = model.rate[c] * scales[loc];
                    hi_data[loc] = hi[tb] * coeff / hi_denom;
                    lo_data[loc] = lo[tb] * coeff / lo_denom;
                }
            }
            let name = model.names.get(m.param).unwrap_or(&m.name);
            if (m.scale - 1.0).abs() > 1e-9 || t.log {
                push_unique_name(&mut self.interpolated_shapes, name);
            }
            histosys.push((m.param, name.clone(), hi_data, lo_data));
        }
        histosys
    }

    /// Poisson `CellStat`s, which come from the `shapesys` modifiers of an imported pyhf workspace.
    fn shapesys_modifiers(
        &mut self,
        channel: &str,
        sample: &Sample<'_>,
        yields: &[f64],
        modifiers: &mut Vec<Value>,
    ) -> EngineResult<()> {
        let process = sample.process;
        let mut uncertainties: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        for (cs, loc) in self.ctx.stats_of(sample) {
            let Some(n_eff) = cs.poisson.filter(|&n| n > 0.0 && yields[loc] > 0.0) else {
                continue;
            };
            let param = name_or(&self.ctx.model.names, cs.param, "");
            let name = pyhf_shapesys_base_name(param, channel, process);
            uncertainties
                .entry(name)
                .or_insert_with(|| vec![0.0; yields.len()])[loc] = yields[loc] / n_eff.sqrt();
        }
        for (name, data) in uncertainties {
            let owner = (channel.to_string(), process.to_string());
            if let Some((other_channel, other_process)) =
                self.shapesys_owner.insert(name.clone(), owner)
            {
                return Err(EngineError::unsupported(
                    "pyhf_duplicate_shapesys",
                    format!(
                        "export_pyhf_json: shapesys modifier '{name}' collides between ({other_channel}, {other_process}) and ({channel}, {process}); pyhf forbids duplicate shapesys names"
                    ),
                ));
            }
            self.push_modifier(modifiers, &name, "shapesys", json!(data));
        }
        Ok(())
    }

    fn sample_json(&mut self, channel: &Channel<'_>, sample: &Sample<'_>) -> EngineResult<Value> {
        let model = self.ctx.model;
        let (scales, formula_params) = self.formula_factors(channel.name, sample)?;
        let (yields, errors) = self.ctx.yields_and_errors(sample, |loc, _| scales[loc]);

        let mut modifiers: Vec<Value> = Vec::new();
        self.normfactors(sample, formula_params, &mut modifiers);
        let lnn_shapes = self.lnn_modifiers(sample, &yields, &mut modifiers);
        let mut histosys = self.template_histosys(sample, &scales);
        histosys.extend(lnn_shapes);
        histosys.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, name, hi, lo) in histosys {
            let data = json!({ "hi_data": hi, "lo_data": lo });
            self.push_modifier(&mut modifiers, &name, "histosys", data);
        }
        self.shapesys_modifiers(channel.name, sample, &yields, &mut modifiers)?;

        // Merged BB-lite (`autoMCStats` Gaussian regime — approximate in pyhf)
        let bb_errors = errors_with_bb(model, channel, &errors);
        if bb_errors.iter().any(|&error| error > 0.0) {
            push_unique_name(&mut self.staterror_channels, channel.name);
            let name = format!("staterror_{}", channel.name);
            self.push_modifier(&mut modifiers, &name, "staterror", json!(bb_errors));
        }
        Ok(json!({
            "name": sample.process,
            "data": yields,
            "modifiers": modifiers,
        }))
    }

    fn warnings(&self) -> Vec<String> {
        let mut warnings: Vec<String> = Vec::new();
        if !self.asymmetric_lnn.is_empty() {
            warnings.push(format!(
                "pyhf approximation: asymmetric lnN systematic(s) [{}] exported as 'normsys' (pyhf uses code4 polynomial interpolation in |alpha|<1 vs Combine's AsymPow log-normal smoothstep in |theta|<0.5)",
                self.asymmetric_lnn.join(", ")
            ));
        }
        if !self.staterror_channels.is_empty() {
            warnings.push(format!(
                "pyhf approximation: Gaussian autoMCStats (Barlow-Beeston-lite) in channel(s) [{}] exported as 'staterror' (pyhf fixes relative MC error at nominal yields whereas Combine recomputes T_b(r) dynamically)",
                self.staterror_channels.join(", ")
            ));
        }
        if !self.interpolated_shapes.is_empty() {
            warnings.push(format!(
                "pyhf approximation: shape systematic(s) [{}] with non-unit morph scale or log-morphing exported as standard 'histosys' (pyhf uses fixed interpcode region 1.0 and additive morphing)",
                self.interpolated_shapes.join(", ")
            ));
        }
        warnings
    }

    /// Parameter overrides of the measurement in the order of `model.names`: only for parameters
    /// present in the exported pyhf model, never for Poisson/shapesys parameters, and always with
    /// strictly finite JSON bounds.
    fn measurement_parameters(&self) -> Vec<Value> {
        let model = self.ctx.model;
        let mut params: Vec<Value> = Vec::new();
        for (k, name) in model.names.iter().enumerate() {
            if !self.emitted_params.contains(name) || self.ctx.poisson_set.contains(&k) {
                continue;
            }
            let is_factor =
                model.pois.contains(&k) || (model.n_lnn..model.n_lnn + model.n_rp).contains(&k);
            let is_const = self.ctx.const_set.contains(&k);
            let lnu_bounds = self.lnu_bounds.get(&k).copied();
            let is_lnn = k < model.n_lnn && lnu_bounds.is_none();
            let (min, max) = model.bounds[k];
            let has_bounds = min.is_finite() || max.is_finite();
            let is_default = !is_factor
                && !is_const
                && lnu_bounds.is_none()
                && !has_bounds
                && !(is_lnn && (model.gobs[k].abs() > 0.0 || model.initial[k].abs() > 0.0));
            if is_default {
                continue;
            }

            let mut param = json!({ "name": name });
            let mut init = model.initial[k];
            let mut bounds = (is_factor || has_bounds).then_some((min, max));
            if lnu_bounds.is_some() {
                // The parameter of the `normfactor` is the factor itself.
                bounds = lnu_bounds;
                init = match init {
                    _ if !is_const => 1.0,
                    t if t >= 0.0 => (t * model.lnn[k].log_hi[0]).exp(),
                    t => (t * model.lnn[k].log_lo[0]).exp(),
                };
            }
            param["inits"] = json!([init]);
            if let Some((min, max)) = bounds {
                let (min, max) = finite_json_bounds(min, max, init);
                param["bounds"] = json!([[min, max]]);
            }
            if is_const {
                param["fixed"] = json!(true);
            }
            let rate_param_constraint = model
                .constraints
                .iter()
                .find(|c| c.index == k && (model.n_lnn..model.n_lnn + model.n_rp).contains(&k));
            if let Some(c) = rate_param_constraint {
                if name == "lumi" {
                    param["auxdata"] = json!([model.gobs[k]]);
                    param["sigmas"] = json!([0.5 * (c.sigma_down + c.sigma_up)]);
                }
            } else if is_lnn && model.gobs[k].abs() > 0.0 {
                param["auxdata"] = json!([model.gobs[k]]);
            }
            params.push(param);
        }
        params
    }
}

/// Typed variant of [`export_pyhf_json_with_warnings`] returning [`EngineError::Unsupported`] for
/// unsupported Combine constructs (`gmN`, yield/constraint formulas, masked channels, asymmetric
/// constraints, per-process `autoMCStats`, non-uniform `lnU`, etc.) (`REV-41`).
pub fn export_pyhf_json_with_warnings_typed(model: &Model) -> EngineResult<PyhfExport> {
    if model.bins.is_empty() {
        return Err(EngineError::invalid_argument(
            "export_pyhf_json",
            "model has no bins",
        ));
    }
    let ctx = ExportContext::new(model);
    check_pyhf_can_represent(&ctx)?;
    let mut exporter = PyhfExporter {
        ctx: &ctx,
        lnu_bounds: uniform_lnu_bounds(model)?,
        linear_formulas: linear_rate_param_formulas(&ctx)?,
        emitted_params: HashSet::from([model.poi.clone()]),
        shapesys_owner: HashMap::new(),
        asymmetric_lnn: Vec::new(),
        staterror_channels: Vec::new(),
        interpolated_shapes: Vec::new(),
    };
    let mut channels: Vec<Value> = Vec::new();
    let mut observations: Vec<Value> = Vec::new();
    for channel in channels_of(model) {
        let samples: EngineResult<Vec<Value>> = channel
            .samples
            .iter()
            .map(|sample| exporter.sample_json(&channel, sample))
            .collect();
        channels.push(json!({ "name": channel.name, "samples": samples? }));
        let n_obs: Vec<f64> = channel.bins.iter().map(|&b| model.n_obs[b]).collect();
        observations.push(json!({ "name": channel.name, "data": n_obs }));
    }
    let doc = json!({
        "channels": channels,
        "observations": observations,
        "measurements": [{
            "name": "Measurement",
            "config": {
                "poi": model.poi,
                "parameters": exporter.measurement_parameters(),
            }
        }],
        "version": PYHF_VERSION,
    });

    let json_str = serde_json::to_string_pretty(&doc).map_err(|e| {
        EngineError::internal(format!("export_pyhf_json: failed to serialize JSON: {e}"))
    })?;
    Ok(PyhfExport {
        json: json_str,
        warnings: exporter.warnings(),
    })
}

/// Export a binned [`Model`] to a standard, deterministic, schema-valid `pyhf` `v1.0.0` JSON
/// workspace string.
///
/// Wraps [`export_pyhf_json_with_warnings`]; callers that also want explicit approximation
/// warnings (asymmetric `lnN`, Gaussian `autoMCStats` -> `staterror`) should call
/// [`export_pyhf_json_with_warnings`] directly.
pub fn export_pyhf_json(model: &Model) -> Result<String, String> {
    export_pyhf_json_with_warnings(model).map(|e| e.json)
}
