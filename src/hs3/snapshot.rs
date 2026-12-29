//! Import of the `misc.hep_combine` snapshot, which holds all fields of an exported [`Model`].

use std::fmt;

use serde_json::Value;

use crate::formula::Expr;
use crate::model::{
    CellStat, Constraint, Formula, FormulaConstraint, LnNColumn, McStatModel, Model, Morph,
    Template, YieldExpr, YieldScale,
};

use super::builder::{lnn_column, Bins, ModelBuilder, ParamNames};
use super::json::{
    as_index, check_len, items, parse_bound_pair, parse_f64_vec, parse_string_vec, parse_usize_vec,
    strings,
};
use super::parse_template_mode;

const SNAPSHOT: &str = "misc.hep_combine";

/// An object in the snapshot, with its path for errors.
struct SnapshotNode<'a> {
    value: &'a Value,
    path: String,
}

impl<'a> SnapshotNode<'a> {
    fn missing(&self, key: &str) -> String {
        format!("{}.{key} missing", self.path)
    }

    fn text(&self, key: &str) -> Result<&'a str, String> {
        let text = self.value[key].as_str();
        text.ok_or_else(|| self.missing(key))
    }

    /// An index below `limit`.
    fn index(&self, key: &str, limit: usize) -> Result<usize, String> {
        let index = as_index(&self.value[key]).ok_or_else(|| self.missing(key))?;
        check_indices(&[index], limit, format_args!("{}.{key}", self.path))?;
        Ok(index)
    }

    fn indices(&self, key: &str, limit: usize) -> Result<Vec<usize>, String> {
        let values = self.value.get(key).ok_or_else(|| self.missing(key))?;
        let ctx = format_args!("{}.{key}", self.path);
        let indices = parse_usize_vec(values, ctx)?;
        check_indices(&indices, limit, ctx)?;
        Ok(indices)
    }

    /// One number for each of `len` items.
    fn numbers(&self, key: &str, len: usize) -> Result<Vec<f64>, String> {
        let values = self.value.get(key).ok_or_else(|| self.missing(key))?;
        let ctx = format_args!("{}.{key}", self.path);
        let numbers = parse_f64_vec(values, ctx)?;
        check_len(numbers.len(), len, ctx)?;
        Ok(numbers)
    }

    /// The formula in `expr` with the parameters in `args`.
    fn formula(&self, n_params: usize) -> Result<(Expr, Vec<usize>), String> {
        let expr = crate::formula::parse(self.text("expr")?);
        let expr = expr.map_err(|e| format!("{}: {e}", self.path))?;
        let args = self.indices("args", n_params)?;
        let checked = expr.check().and_then(|()| expr.check_args(args.len()));
        checked.map_err(|e| format!("{}: {e}", self.path))?;
        Ok((expr, args))
    }

    fn number_or(&self, key: &str, default: f64) -> f64 {
        self.value[key].as_f64().unwrap_or(default)
    }

    fn text_or_empty(&self, key: &str) -> String {
        self.value[key].as_str().unwrap_or("").to_string()
    }
}

// The digest of a snapshot covers the rest of the document only, so the lists in an edited snapshot
// need not agree with each other.

fn check_indices(indices: &[usize], limit: usize, ctx: fmt::Arguments<'_>) -> Result<(), String> {
    match indices.iter().find(|&&index| index >= limit) {
        Some(index) => Err(format!("{ctx}: index {index} must be less than {limit}")),
        None => Ok(()),
    }
}

/// Read each object of a list in the snapshot.
fn read_snapshot_nodes<'a, T>(
    list: &'a [Value],
    path: &str,
    mut read: impl FnMut(SnapshotNode<'a>) -> Result<T, String>,
) -> Result<Vec<T>, String> {
    let mut nodes = Vec::with_capacity(list.len());
    for (i, value) in list.iter().enumerate() {
        let path = format!("{path}[{i}]");
        if !value.is_object() {
            return Err(format!("{path} must be object"));
        }
        nodes.push(read(SnapshotNode { value, path })?);
    }
    Ok(nodes)
}

fn read_snapshot_template(
    node: SnapshotNode<'_>,
    n_cells: usize,
    n_params: usize,
) -> Result<Template, String> {
    let cells = node.indices("cells", n_cells)?;
    let h0 = node.numbers("h0", cells.len())?;
    let err = node.numbers("err", cells.len())?;
    let morphs = items(&node.value["morphs"]);
    let morphs = read_snapshot_nodes(morphs, &format!("{}.morphs", node.path), |morph| {
        Ok(Morph {
            name: morph.text_or_empty("name"),
            param: morph.index("param", n_params)?,
            scale: morph.number_or("scale", 1.0),
            region: morph.number_or("region", 1.0),
            diff: morph.numbers("diff", cells.len())?,
            sum: morph.numbers("sum", cells.len())?,
        })
    })?;
    Ok(Template {
        cells,
        morphs,
        mode: parse_template_mode(node.value["mode"].as_str().unwrap_or("Events")),
        log: node.value["log"].as_bool().unwrap_or(false),
        integral: node.number_or("integral", h0.iter().sum()),
        h0,
        err,
    })
}

fn read_snapshot_lnn(node: SnapshotNode<'_>, n_cells: usize) -> Result<LnNColumn, String> {
    let cells = node.value["cells"]
        .as_array()
        .ok_or_else(|| node.missing("cells"))?;
    let is_valid = |&cell: &u32| (cell as usize) < n_cells;
    let cells: Option<Vec<u32>> = cells
        .iter()
        .map(|cell| u32::try_from(cell.as_u64()?).ok().filter(is_valid))
        .collect();
    let cells = cells.ok_or_else(|| format!("{}.cells element invalid", node.path))?;
    let log_hi = node.numbers("log_hi", cells.len())?;
    let log_lo = node.numbers("log_lo", cells.len())?;
    Ok(lnn_column(cells, log_hi, log_lo))
}

/// Losslessly reconstruct a [`Model`] from a SHA-256-verified `misc.hep_combine` snapshot.
pub(super) fn import_model_from_combine_snapshot(
    snapshot: &Value,
    poi_override: Option<&str>,
) -> Result<Model, String> {
    let required = |key: &str| {
        snapshot.get(key).ok_or_else(|| {
            format!("import_model_from_hs3_json: misc.hep_combine snapshot missing '{key}'")
        })
    };
    let wrong_type = |key: &str, is: &str| format!("{SNAPSHOT}.{key} must be {is}");
    let index = |key: &str| as_index(required(key)?).ok_or_else(|| wrong_type(key, "integer"));
    let list = |key: &str| {
        let list = required(key)?.as_array();
        list.ok_or_else(|| wrong_type(key, "array"))
    };
    let list_of = |key: &str, len: usize| {
        let list = list(key)?;
        check_len(list.len(), len, format_args!("{SNAPSHOT}.{key}"))?;
        Ok::<_, String>(list)
    };
    let numbers = |key: &str, len: usize| {
        let ctx = format_args!("{SNAPSHOT}.{key}");
        let numbers = parse_f64_vec(required(key)?, ctx)?;
        check_len(numbers.len(), len, ctx)?;
        Ok::<_, String>(numbers)
    };
    let indices = |key: &str, limit: usize| {
        let ctx = format_args!("{SNAPSHOT}.{key}");
        let indices = parse_usize_vec(required(key)?, ctx)?;
        check_indices(&indices, limit, ctx)?;
        Ok::<_, String>(indices)
    };
    let names = |key: &str| parse_string_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let bounds = |key: &str, len: usize| -> Result<Vec<(f64, f64)>, String> {
        let pairs = list_of(key, len)?.iter().enumerate();
        pairs
            .map(|(i, pair)| parse_bound_pair(pair, format_args!("{SNAPSHOT}.{key}[{i}]")))
            .collect()
    };

    let mut bins = Bins::default();
    read_snapshot_nodes(list("bin_meta")?, "misc.hep_combine.bin_meta", |node| {
        let bin = bins.names.len();
        let name = node.text("bin")?.to_string();
        let channel = node.text("channel")?;
        let n_obs = node.value["n_obs"].as_f64();
        let n_obs = n_obs.ok_or_else(|| node.missing("n_obs"))?;
        bins.push(name, channel, n_obs, node.text_or_empty("bb_name"));
        bins.read_meta(bin, node.value);
        let bounds = &node.value["bb_bounds"];
        if !bounds.is_null() {
            let ctx = format_args!("{}.bb_bounds", node.path);
            bins.bb_bounds[bin] = Some(parse_bound_pair(bounds, ctx)?);
        }
        Ok(())
    })?;
    let mut cells = Vec::new();
    for (i, pair) in list("cell_order")?.iter().enumerate() {
        let path = format!("{SNAPSHOT}.cell_order[{i}]");
        if !pair.is_array() {
            return Err(format!("{path} must be [bin, proc]"));
        }
        let name = |side: usize| {
            let name = pair[side].as_str().map(str::to_string);
            name.ok_or_else(|| format!("{path}[{side}] missing"))
        };
        cells.push((name(0)?, name(1)?));
    }

    let mut params = ParamNames::default();
    for name in names("param_names")? {
        params.others.push(&name);
    }
    let (n_bins, n_cells, n_params) = (bins.names.len(), cells.len(), params.others.names.len());
    let cell_bin = indices("cell_bin", n_bins)?;
    check_len(cell_bin.len(), n_cells, format_args!("{SNAPSHOT}.cell_bin"))?;
    let mut model = ModelBuilder::new(bins, cells, cell_bin, params);
    model.read_fit_settings(snapshot);

    let structure = &mut model.structure;
    let (n_lnn, n_rp) = (index("n_lnn")?, index("n_rp")?);
    if n_lnn.checked_add(n_rp).is_none_or(|n| n > n_params) {
        return Err(format!(
            "{SNAPSHOT}: {n_lnn} lnN and {n_rp} rate parameters among {n_params} parameters"
        ));
    }
    (structure.n_lnn, structure.n_rp) = (n_lnn, n_rp);
    structure.lnn_names = names("lnn_names")?;
    structure.rp_names = names("rp_names")?;
    for (key, names, len) in [
        ("lnn_names", &structure.lnn_names, n_lnn),
        ("rp_names", &structure.rp_names, n_rp),
    ] {
        check_len(names.len(), len, format_args!("{SNAPSHOT}.{key}"))?;
    }
    structure.rate = numbers("rate", n_cells)?;
    structure.rel_err = numbers("rel_err", n_cells)?;
    let is_signal = list_of("is_signal", n_cells)?.iter();
    structure.is_signal = is_signal.map(|v| v.as_bool().unwrap_or(false)).collect();
    let lnn = list_of("lnn", n_lnn)?;
    structure.lnn = read_snapshot_nodes(lnn, "misc.hep_combine.lnn", |node| {
        read_snapshot_lnn(node, n_cells)
    })?;
    structure.cell_rate_params.clear();
    structure.rate_param_cells = vec![Vec::new(); n_rp];
    let cell_rate_params = list_of("cell_rate_params", n_cells)?;
    for (cell, rate_params) in cell_rate_params.iter().enumerate() {
        let ctx = format_args!("{SNAPSHOT}.cell_rate_params[{cell}]");
        let rate_params = parse_usize_vec(rate_params, ctx)?;
        check_indices(&rate_params, n_rp, ctx)?;
        for &rp in &rate_params {
            structure.rate_param_cells[rp].push(cell);
        }
        structure.cell_rate_params.push(rate_params);
    }
    let formulas = list("formulas")?;
    structure.formulas = read_snapshot_nodes(formulas, "misc.hep_combine.formulas", |node| {
        let name = node.text("name")?.to_string();
        let (expr, args) = node.formula(n_params)?;
        Ok(Formula {
            name,
            expr,
            args,
            cells: node.indices("cells", n_cells)?,
        })
    })?;
    let yield_exprs = list("yield_exprs")?;
    structure.yield_exprs =
        read_snapshot_nodes(yield_exprs, "misc.hep_combine.yield_exprs", |node| {
            let name = node.text("name")?.to_string();
            let (expr, args) = node.formula(n_params)?;
            Ok(YieldExpr { name, expr, args })
        })?;
    let n_yield_exprs = structure.yield_exprs.len();
    structure.cell_yield_scale.clear();
    let cell_yield_scale = list_of("cell_yield_scale", n_cells)?;
    for (cell, scale) in cell_yield_scale.iter().enumerate() {
        let scale = if scale.as_str() == Some("one") {
            YieldScale::One
        } else if let Some(param) = as_index(&scale["param"]).filter(|&k| k < n_params) {
            YieldScale::Param(param)
        } else if let Some(expr) = as_index(&scale["expr"]).filter(|&e| e < n_yield_exprs) {
            YieldScale::Expr(expr)
        } else {
            return Err(format!("{SNAPSHOT}.cell_yield_scale[{cell}] invalid entry"));
        };
        structure.cell_yield_scale.push(scale);
    }
    let templates = list("templates")?;
    structure.templates = read_snapshot_nodes(templates, "misc.hep_combine.templates", |node| {
        read_snapshot_template(node, n_cells, n_params)
    })?;
    let cell_stats = list("cell_stats")?;
    structure.cell_stats =
        read_snapshot_nodes(cell_stats, "misc.hep_combine.cell_stats", |node| {
            Ok(CellStat {
                param: node.index("param", n_params)?,
                cell: node.index("cell", n_cells)?,
                poisson: node.value["poisson"].as_f64(),
            })
        })?;
    let constraints = list("formula_constraints")?;
    structure.formula_constraints = read_snapshot_nodes(
        constraints,
        "misc.hep_combine.formula_constraints",
        |node| {
            let (expr, args) = node.formula(n_params)?;
            Ok(FormulaConstraint {
                name: node.text_or_empty("name"),
                expr,
                args,
                sigma: node.number_or("sigma", 1.0),
            })
        },
    )?;

    let poi = required("poi")?.as_str();
    let poi = poi.ok_or_else(|| wrong_type("poi", "string"))?;
    let mut pois = indices("pois", n_params)?;
    if let Some(poi) = poi_override {
        pois = vec![model.param(poi).ok_or_else(|| {
            format!("import_model_from_hs3_json: requested --poi '{poi}' not found in model")
        })?];
    }
    let ignored = strings(&snapshot["ignored_constraints"]);
    let ignored = ignored.filter_map(|name| model.param(name)).collect();
    let overlay = &mut model.overlay;
    overlay.poi = poi_override.unwrap_or(poi).to_string();
    overlay.pois = pois;
    overlay.ignored_constraints = ignored;
    overlay.initial = numbers("initial", n_params)?;
    overlay.gobs = numbers("gobs", n_params)?;
    overlay.constant = indices("constant", n_params)?;
    overlay.bounds = bounds("bounds", n_params)?;
    overlay.gobs_bounds = bounds("gobs_bounds", n_params)?;
    overlay.poisson = indices("poisson", n_params)?;
    let constraints = list("constraints")?;
    overlay.constraints =
        read_snapshot_nodes(constraints, "misc.hep_combine.constraints", |node| {
            Ok(Constraint {
                index: node.index("index", n_params)?,
                mean: node.number_or("mean", 0.0),
                sigma_down: node.number_or("sigma_down", 1.0),
                sigma_up: node.number_or("sigma_up", 1.0),
            })
        })?;
    if snapshot["mc_stat_model"].as_str() == Some("GammaBbLite") {
        overlay.mc_stat_model = McStatModel::GammaBbLite;
    }
    Ok(Model::from_parts(model.structure, model.overlay))
}
