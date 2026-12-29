//! Import of the `misc.hep_combine` snapshot, which holds all fields of an exported [`Model`].

use serde_json::Value;

use crate::formula::Expr;
use crate::model::{
    CellStat, Constraint, Formula, FormulaConstraint, LnNColumn, McStatModel, Model, Morph,
    Template, YieldExpr, YieldScale,
};

use super::builder::{lnn_column, Bins, ModelBuilder, ParamNames};
use super::json::{
    as_index, items, parse_bound_pair, parse_f64_vec, parse_string_vec, parse_usize_vec, strings,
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

    fn index(&self, key: &str) -> Result<usize, String> {
        as_index(&self.value[key]).ok_or_else(|| self.missing(key))
    }

    fn numbers(&self, key: &str) -> Result<Vec<f64>, String> {
        let values = self.value.get(key).ok_or_else(|| self.missing(key))?;
        parse_f64_vec(values, format_args!("{}.{key}", self.path))
    }

    fn indices(&self, key: &str) -> Result<Vec<usize>, String> {
        let values = self.value.get(key).ok_or_else(|| self.missing(key))?;
        parse_usize_vec(values, format_args!("{}.{key}", self.path))
    }

    fn expr(&self) -> Result<Expr, String> {
        crate::formula::parse(self.text("expr")?).map_err(|e| format!("{}: {e}", self.path))
    }

    fn number_or(&self, key: &str, default: f64) -> f64 {
        self.value[key].as_f64().unwrap_or(default)
    }

    fn text_or_empty(&self, key: &str) -> String {
        self.value[key].as_str().unwrap_or("").to_string()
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

fn read_snapshot_template(node: SnapshotNode<'_>) -> Result<Template, String> {
    let cells = node.indices("cells")?;
    let h0 = node.numbers("h0")?;
    let err = node.numbers("err")?;
    let morphs = items(&node.value["morphs"]);
    let morphs = read_snapshot_nodes(morphs, &format!("{}.morphs", node.path), |morph| {
        Ok(Morph {
            name: morph.text_or_empty("name"),
            param: morph.index("param")?,
            scale: morph.number_or("scale", 1.0),
            region: morph.number_or("region", 1.0),
            diff: morph.numbers("diff")?,
            sum: morph.numbers("sum")?,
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

fn read_snapshot_lnn(node: SnapshotNode<'_>) -> Result<LnNColumn, String> {
    let cells = node.value["cells"]
        .as_array()
        .ok_or_else(|| node.missing("cells"))?;
    let cells: Option<Vec<u32>> = cells
        .iter()
        .map(|cell| cell.as_u64().map(|cell| cell as u32))
        .collect();
    let cells = cells.ok_or_else(|| format!("{}.cells element invalid", node.path))?;
    let log_hi = node.numbers("log_hi")?;
    let log_lo = node.numbers("log_lo")?;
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
    let numbers = |key: &str| parse_f64_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let indices = |key: &str| parse_usize_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let names = |key: &str| parse_string_vec(required(key)?, format_args!("{SNAPSHOT}.{key}"));
    let bounds = |key: &str| -> Result<Vec<(f64, f64)>, String> {
        let pairs = list(key)?.iter().enumerate();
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
    let mut model = ModelBuilder::new(bins, cells, indices("cell_bin")?, params);
    model.read_fit_settings(snapshot);

    let structure = &mut model.structure;
    structure.n_lnn = index("n_lnn")?;
    structure.n_rp = index("n_rp")?;
    structure.lnn_names = names("lnn_names")?;
    structure.rp_names = names("rp_names")?;
    structure.rate = numbers("rate")?;
    structure.rel_err = numbers("rel_err")?;
    let is_signal = list("is_signal")?.iter();
    structure.is_signal = is_signal.map(|v| v.as_bool().unwrap_or(false)).collect();
    structure.lnn = read_snapshot_nodes(list("lnn")?, "misc.hep_combine.lnn", read_snapshot_lnn)?;
    structure.cell_rate_params.clear();
    structure.rate_param_cells = vec![Vec::new(); structure.n_rp];
    for (cell, rate_params) in list("cell_rate_params")?.iter().enumerate() {
        let ctx = format_args!("{SNAPSHOT}.cell_rate_params[{cell}]");
        let rate_params = parse_usize_vec(rate_params, ctx)?;
        for &rp in &rate_params {
            if let Some(cells) = structure.rate_param_cells.get_mut(rp) {
                cells.push(cell);
            }
        }
        structure.cell_rate_params.push(rate_params);
    }
    let formulas = list("formulas")?;
    structure.formulas = read_snapshot_nodes(formulas, "misc.hep_combine.formulas", |node| {
        Ok(Formula {
            name: node.text("name")?.to_string(),
            expr: node.expr()?,
            args: node.indices("args")?,
            cells: node.indices("cells")?,
        })
    })?;
    let yield_exprs = list("yield_exprs")?;
    structure.yield_exprs =
        read_snapshot_nodes(yield_exprs, "misc.hep_combine.yield_exprs", |node| {
            Ok(YieldExpr {
                name: node.text("name")?.to_string(),
                expr: node.expr()?,
                args: node.indices("args")?,
            })
        })?;
    structure.cell_yield_scale.clear();
    for (cell, scale) in list("cell_yield_scale")?.iter().enumerate() {
        let scale = if scale.as_str() == Some("one") {
            YieldScale::One
        } else if let Some(param) = as_index(&scale["param"]) {
            YieldScale::Param(param)
        } else if let Some(expr) = as_index(&scale["expr"]) {
            YieldScale::Expr(expr)
        } else {
            return Err(format!("{SNAPSHOT}.cell_yield_scale[{cell}] invalid entry"));
        };
        structure.cell_yield_scale.push(scale);
    }
    let templates = list("templates")?;
    structure.templates = read_snapshot_nodes(
        templates,
        "misc.hep_combine.templates",
        read_snapshot_template,
    )?;
    let cell_stats = list("cell_stats")?;
    structure.cell_stats =
        read_snapshot_nodes(cell_stats, "misc.hep_combine.cell_stats", |node| {
            Ok(CellStat {
                param: node.index("param")?,
                cell: node.index("cell")?,
                poisson: node.value["poisson"].as_f64(),
            })
        })?;
    let constraints = list("formula_constraints")?;
    structure.formula_constraints = read_snapshot_nodes(
        constraints,
        "misc.hep_combine.formula_constraints",
        |node| {
            Ok(FormulaConstraint {
                name: node.text_or_empty("name"),
                expr: node.expr()?,
                args: node.indices("args")?,
                sigma: node.number_or("sigma", 1.0),
            })
        },
    )?;

    let poi = required("poi")?.as_str();
    let poi = poi.ok_or_else(|| wrong_type("poi", "string"))?;
    let mut pois = indices("pois")?;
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
    overlay.initial = numbers("initial")?;
    overlay.gobs = numbers("gobs")?;
    overlay.constant = indices("constant")?;
    overlay.bounds = bounds("bounds")?;
    overlay.gobs_bounds = bounds("gobs_bounds")?;
    overlay.poisson = indices("poisson")?;
    let constraints = list("constraints")?;
    overlay.constraints =
        read_snapshot_nodes(constraints, "misc.hep_combine.constraints", |node| {
            Ok(Constraint {
                index: node.index("index")?,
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
