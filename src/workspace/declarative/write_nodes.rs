//! Writes tables of a workspace file, above all function and PDF nodes, for declarative TOML and
//! HS3 alike.

use serde_json::{json, Map as JsonMap, Value as JsonValue};

use crate::workspace::graph::{RooFuncDef, RooPdfDef, RooVarDef, RooWorkspaceGraph};

use super::hs3_io::rewrite_positional_to_named_hs3;
use super::json_f64;
use super::schema::{Dialect, FuncKind, NodeKeys, PdfKind};

type JsonObject = JsonMap<String, JsonValue>;

/// One table (TOML) or object (HS3) of an exported file. Keys keep the order they are written in.
pub(super) struct TableWriter {
    dialect: Dialect,
    /// Set for nodes: fields of the schema are then written under the dialect's preferred key.
    node_keys: Option<NodeKeys>,
    map: JsonObject,
}

impl TableWriter {
    pub(super) fn new(dialect: Dialect) -> Self {
        Self {
            dialect,
            node_keys: None,
            map: JsonObject::new(),
        }
    }

    fn for_node(keys: NodeKeys, kind: &str, name: &str) -> Self {
        let mut node = Self::new(keys.dialect);
        node.put("name", name);
        node.put(keys.kind_key(), kind);
        node.node_keys = Some(keys);
        node
    }

    fn is_toml(&self) -> bool {
        self.dialect == Dialect::Toml
    }

    /// Write a value that holds no floating-point number (see [`Self::float`]).
    pub(super) fn put(&mut self, key: &str, value: impl Into<JsonValue>) {
        let node_key = self
            .node_keys
            .and_then(|keys| keys.of_field(key))
            .and_then(|keys| keys.first());
        let key = node_key.copied().unwrap_or(key);
        self.map.insert(key.to_string(), value.into());
    }

    pub(super) fn float(&mut self, key: &str, v: f64) -> Result<(), String> {
        self.put(key, float_value(self.dialect, v)?);
        Ok(())
    }

    pub(super) fn floats(&mut self, key: &str, xs: &[f64]) -> Result<(), String> {
        self.put(key, float_list(self.dialect, xs)?);
        Ok(())
    }

    pub(super) fn float_rows(&mut self, key: &str, rows: &[Vec<f64>]) -> Result<(), String> {
        let rows: Result<Vec<_>, _> = rows
            .iter()
            .map(|row| float_list(self.dialect, row))
            .collect();
        self.put(key, rows?);
        Ok(())
    }

    fn optional_float(&mut self, key: &str, v: &Option<f64>) -> Result<(), String> {
        v.map_or(Ok(()), |v| self.float(key, v))
    }

    fn args(&mut self, args: &[(&str, &String)]) {
        for (field, name) in args {
            self.put(field, name.as_str());
        }
    }

    pub(super) fn optional_string(&mut self, key: &str, s: &Option<String>) {
        if let Some(s) = s {
            self.put(key, s.as_str());
        }
    }

    pub(super) fn into_map(self) -> JsonObject {
        self.map
    }

    pub(super) fn into_value(self) -> JsonValue {
        JsonValue::Object(self.map)
    }
}

/// HS3 writes infinities as strings; declarative TOML only takes finite numbers here.
fn float_value(dialect: Dialect, v: f64) -> Result<JsonValue, String> {
    match dialect {
        Dialect::Toml if !v.is_finite() => Err(format!(
            "cannot encode non-finite float {v} in declarative TOML"
        )),
        Dialect::Toml | Dialect::Hs3 => json_f64(v),
    }
}

pub(super) fn float_list(dialect: Dialect, xs: &[f64]) -> Result<JsonValue, String> {
    let mut out = Vec::with_capacity(xs.len());
    for &x in xs {
        out.push(float_value(dialect, x)?);
    }
    Ok(JsonValue::Array(out))
}

fn template_pairs(dialect: Dialect, pairs: &[(Vec<f64>, Vec<f64>)]) -> Result<JsonValue, String> {
    pairs
        .iter()
        .map(|(down, up)| {
            let pair = vec![float_list(dialect, down)?, float_list(dialect, up)?];
            Ok(JsonValue::Array(pair))
        })
        .collect()
}

/// Named ranges of a variable as `ranges: {name: [lo, hi]}`, if it has any.
pub(super) fn put_named_ranges(
    table: &mut TableWriter,
    var: &RooVarDef,
    graph: &RooWorkspaceGraph,
) -> Result<(), String> {
    let mut ranges = TableWriter::new(table.dialect);
    for (name, (lo, hi)) in graph.var_named_ranges(&var.name) {
        ranges.floats(&name, &[lo, hi])?;
    }
    let ranges = ranges.into_map();
    if !ranges.is_empty() {
        table.put("ranges", ranges);
    }
    Ok(())
}

/// The fit ranges of the workspace, by name or as `[lo, hi]` intervals, if there are any.
pub(super) fn put_fit_ranges(
    table: &mut TableWriter,
    graph: &RooWorkspaceGraph,
) -> Result<(), String> {
    let names = graph.fit_range_names();
    let intervals = graph.fit_ranges();
    if !names.is_empty() {
        table.put("fit_ranges", names);
    } else if !intervals.is_empty() {
        let rows: Vec<_> = intervals.iter().map(|&(lo, hi)| vec![lo, hi]).collect();
        table.float_rows("fit_ranges", &rows)?;
    }
    Ok(())
}

/// Whether a named set holds the fit ranges that [`put_fit_ranges`] writes with the first model.
pub(super) fn is_written_with_model(key: &str, graph: &RooWorkspaceGraph) -> bool {
    !graph.model_configs.is_empty()
        && (key == RooWorkspaceGraph::FIT_RANGES_KEY
            || key == RooWorkspaceGraph::FIT_RANGE_NAMES_KEY)
}

/// Every function of the graph, and the formulas that are not also functions.
pub(super) fn write_functions(
    graph: &RooWorkspaceGraph,
    dialect: Dialect,
) -> Result<Vec<JsonValue>, String> {
    let mut out = Vec::with_capacity(graph.functions.len());
    for (name, func) in &graph.functions {
        out.push(write_function(name, func, dialect)?);
    }
    for (name, formula) in &graph.formulas {
        if !graph.functions.contains_key(name) {
            let func = RooFuncDef::Formula {
                expression: formula.expression.clone(),
                dependents: formula.dependents.clone(),
            };
            out.push(write_function(name, &func, dialect)?);
        }
    }
    Ok(out)
}

/// `expression` as this dialect stores it: HS3 names the dependents instead of numbering them.
fn formula_text(dialect: Dialect, expression: &str, dependents: &[String]) -> String {
    match dialect {
        Dialect::Toml => expression.to_string(),
        Dialect::Hs3 => rewrite_positional_to_named_hs3(expression, dependents),
    }
}

#[deny(clippy::wildcard_enum_match_arm)]
pub(super) fn write_function(
    name: &str,
    func: &RooFuncDef,
    dialect: Dialect,
) -> Result<JsonValue, String> {
    let spec = FuncKind::of_def(func).spec();
    let mut node = match dialect {
        Dialect::Toml => TableWriter::for_node(spec.toml_allowed_keys, spec.toml_kind, name),
        Dialect::Hs3 => TableWriter::for_node(spec.hs3_allowed_keys, spec.hs3_type, name),
    };
    let is_toml = node.is_toml();
    match func {
        RooFuncDef::Const(v) => node.float("value", *v)?,
        RooFuncDef::Formula {
            expression,
            dependents,
        } => {
            node.put("expression", formula_text(dialect, expression, dependents));
            node.put("dependents", dependents.as_slice());
        }
        RooFuncDef::Product(factors) => node.put("factors", factors.as_slice()),
        RooFuncDef::Addition(terms) => {
            let key = if is_toml { "terms" } else { "summands" };
            node.put(key, terms.as_slice());
        }
        RooFuncDef::LinearVar { var, slope, offset } => {
            node.args(&[("var", var), ("slope", slope), ("offset", offset)]);
        }
        RooFuncDef::RecursiveFraction(coeffs) => node.put("coeffs", coeffs.as_slice()),
        RooFuncDef::ProcessNormalization {
            nominal,
            sym_log_kappas,
            asym_log_kappas,
            other_factors,
        } => {
            node.float("nominal", *nominal)?;
            let mut sym = Vec::with_capacity(sym_log_kappas.len());
            for (param, log_kappa) in sym_log_kappas {
                sym.push(json!([param, float_value(dialect, *log_kappa)?]));
            }
            let mut asym = Vec::with_capacity(asym_log_kappas.len());
            for (param, low, high) in asym_log_kappas {
                let (low, high) = (float_value(dialect, *low)?, float_value(dialect, *high)?);
                asym.push(json!([param, low, high]));
            }
            if !(is_toml && sym.is_empty()) {
                node.put("sym_log_kappas", sym);
            }
            if !(is_toml && asym.is_empty()) {
                node.put("asym_log_kappas", asym);
            }
            if !(is_toml && other_factors.is_empty()) {
                node.put("other_factors", other_factors.as_slice());
            }
        }
        RooFuncDef::AsymPow {
            kappa_low,
            kappa_high,
            theta,
        } => node.args(&[
            ("kappa_low", kappa_low),
            ("kappa_high", kappa_high),
            ("theta", theta),
        ]),
        RooFuncDef::Spline1D {
            x,
            xs,
            ys,
            interp_type,
        } => {
            node.put("x", x.as_str());
            node.floats("xs", xs)?;
            node.floats("ys", ys)?;
            if !(is_toml && interp_type.is_empty()) {
                node.put("interp_type", interp_type.as_str());
            }
        }
        RooFuncDef::HistFunc {
            observables,
            data_hist,
            interpolation_order,
            cdf_boundaries,
        } => {
            node.put("observables", observables.as_slice());
            node.put("data_hist", data_hist.as_str());
            node.put("interpolation_order", *interpolation_order);
            node.put("cdf_boundaries", *cdf_boundaries);
        }
        RooFuncDef::CmsHistFunc {
            x,
            bin_edges,
            bin_widths,
            nominal,
            bin_errors,
            vmorphs,
            vmorph_templates,
            vtype,
            vsmooth_par,
            divide_by_width,
        } => {
            node.put("x", x.as_str());
            node.floats("bin_edges", bin_edges)?;
            node.floats("bin_widths", bin_widths)?;
            node.floats("nominal", nominal)?;
            node.floats("bin_errors", bin_errors)?;
            node.put("vmorphs", vmorphs.as_slice());
            if !vmorph_templates.is_empty() {
                node.put(
                    "vmorph_templates",
                    template_pairs(dialect, vmorph_templates)?,
                );
            }
            node.put("vtype", *vtype);
            node.float("vsmooth_par", *vsmooth_par)?;
            node.put("divide_by_width", *divide_by_width);
        }
        RooFuncDef::CmsHistFuncWrapper { x, func, err, idx } => {
            node.args(&[("x", x), ("func", func), ("err", err)]);
            node.put("idx", *idx);
        }
        RooFuncDef::CmsHistErrorPropagator {
            x,
            funcs,
            coeffs,
            binpars,
            bintypes,
        } => {
            node.put("x", x.as_str());
            node.put("funcs", funcs.as_slice());
            node.put("coeffs", coeffs.as_slice());
            node.put("binpars", binpars.as_slice());
            node.put("bintypes", bintypes.as_slice());
        }
        RooFuncDef::CmsHistSum {
            x,
            bin_edges,
            bin_widths,
            morphpars,
            coeffpars,
            binpars,
            n_procs,
            n_morphs,
            storage,
            process_fields,
            vmorph_fields,
            bin_errors,
            vtype,
            vsmooth_par,
            bintypes,
        } => {
            node.put("x", x.as_str());
            node.floats("bin_edges", bin_edges)?;
            node.floats("bin_widths", bin_widths)?;
            node.put("morphpars", morphpars.as_slice());
            node.put("coeffpars", coeffpars.as_slice());
            node.put("binpars", binpars.as_slice());
            node.put("n_procs", *n_procs);
            node.put("n_morphs", *n_morphs);
            node.float_rows("storage", storage)?;
            node.put("process_fields", process_fields.as_slice());
            node.put("vmorph_fields", vmorph_fields.as_slice());
            if !bin_errors.is_empty() {
                node.float_rows("bin_errors", bin_errors)?;
            }
            node.put("vtype", vtype.as_slice());
            node.floats("vsmooth_par", vsmooth_par)?;
            if !bintypes.is_empty() {
                node.put("bintypes", bintypes.as_slice());
            }
        }
        RooFuncDef::CmsHistHorizontalMorph {
            x,
            bin_edges,
            bin_widths,
            bin_errors,
            hmorph,
            hpoints,
            templates,
            vmorphs,
            vmorph_templates,
            htype,
            mtype,
            vtype,
            vsmooth_par,
            divide_by_width,
        } => {
            node.put("x", x.as_str());
            node.floats("bin_edges", bin_edges)?;
            node.floats("bin_widths", bin_widths)?;
            node.floats("bin_errors", bin_errors)?;
            node.put("hmorph", hmorph.as_str());
            node.floats("hpoints", hpoints)?;
            node.float_rows("templates", templates)?;
            if !vmorphs.is_empty() {
                node.put("vmorphs", vmorphs.as_slice());
            }
            if !vmorph_templates.is_empty() {
                let rows: Result<Vec<_>, _> = vmorph_templates
                    .iter()
                    .map(|pairs| template_pairs(dialect, pairs))
                    .collect();
                node.put("vmorph_templates", rows?);
            }
            node.put("htype", *htype);
            node.put("mtype", *mtype);
            node.put("vtype", *vtype);
            node.float("vsmooth_par", *vsmooth_par)?;
            node.put("divide_by_width", *divide_by_width);
        }
        RooFuncDef::Unsupported {
            class_name,
            servers,
        } => {
            node.put("class_name", class_name.as_str());
            node.put("servers", servers.as_slice());
        }
    }
    Ok(node.into_value())
}

#[deny(clippy::wildcard_enum_match_arm)]
pub(super) fn write_pdf(
    name: &str,
    pdf: &RooPdfDef,
    dialect: Dialect,
) -> Result<JsonValue, String> {
    let spec = PdfKind::of_def(pdf).spec();
    let mut node = match dialect {
        Dialect::Toml => TableWriter::for_node(spec.toml_allowed_keys, spec.toml_kind, name),
        Dialect::Hs3 => TableWriter::for_node(spec.hs3_allowed_keys, spec.hs3_type, name),
    };
    let is_toml = node.is_toml();
    match pdf {
        RooPdfDef::Gaussian { x, mean, sigma } | RooPdfDef::Landau { x, mean, sigma } => {
            node.args(&[("x", x), ("mean", mean), ("sigma", sigma)]);
        }
        RooPdfDef::CrystalBall {
            x,
            mean,
            sigma,
            alpha,
            n,
        } => node.args(&[
            ("x", x),
            ("mean", mean),
            ("sigma", sigma),
            ("alpha", alpha),
            ("n", n),
        ]),
        RooPdfDef::DoubleCrystalBall {
            x,
            mean,
            sigma,
            sigma_r,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        } => {
            node.args(&[("x", x), ("mean", mean), ("sigma", sigma)]);
            node.optional_string("sigma_r", sigma_r);
            node.args(&[
                ("alpha_l", alpha_l),
                ("n_l", n_l),
                ("alpha_r", alpha_r),
                ("n_r", n_r),
            ]);
        }
        RooPdfDef::Voigtian {
            x,
            mean,
            width,
            sigma,
        } => node.args(&[("x", x), ("mean", mean), ("width", width), ("sigma", sigma)]),
        RooPdfDef::BreitWigner { x, mean, width } => {
            node.args(&[("x", x), ("mean", mean), ("width", width)]);
        }
        RooPdfDef::Argus { x, m0, c, p } => {
            node.args(&[("x", x), ("m0", m0), ("c", c), ("p", p)]);
        }
        RooPdfDef::Exponential { x, lambda, negate } => {
            node.args(&[("x", x), ("lambda", lambda)]);
            let negate_by_default = !is_toml;
            if *negate != negate_by_default {
                node.put("negate", *negate);
            }
        }
        RooPdfDef::SumExp { x, terms } => {
            node.put("x", x.as_str());
            node.put("terms", json!(terms));
        }
        RooPdfDef::PowerLaw { x, exponent } => {
            node.args(&[("x", x), ("exponent", exponent)]);
        }
        RooPdfDef::Laurent { x, terms } => {
            node.put("x", x.as_str());
            let mut pairs = Vec::with_capacity(terms.len());
            for (coeff, power) in terms {
                pairs.push(json!([coeff, float_value(dialect, *power)?]));
            }
            node.put("terms", pairs);
        }
        RooPdfDef::Dijet { x, sqrt_s, params } => {
            node.put("x", x.as_str());
            node.float("sqrt_s", *sqrt_s)?;
            node.put("params", params.as_slice());
        }
        RooPdfDef::Bernstein {
            x,
            coeffs,
            xmin,
            xmax,
            squared,
            implicit_c0,
        } => {
            node.put("x", x.as_str());
            node.put("coeffs", coeffs.as_slice());
            node.optional_float("xmin", xmin)?;
            node.optional_float("xmax", xmax)?;
            if *squared {
                node.put("squared", true);
            }
            if *implicit_c0 {
                node.put("implicit_c0", true);
            }
        }
        RooPdfDef::Chebychev { x, coeffs } => {
            node.put("x", x.as_str());
            node.put("coeffs", coeffs.as_slice());
        }
        RooPdfDef::Polynomial {
            x,
            coeffs,
            lowest_order,
        } => {
            node.put("x", x.as_str());
            node.put("coeffs", coeffs.as_slice());
            node.put("lowest_order", *lowest_order);
        }
        RooPdfDef::GenericPdf {
            formula,
            dependents,
        } => {
            node.put("formula", formula_text(dialect, formula, dependents));
            node.put("dependents", dependents.as_slice());
        }
        RooPdfDef::HistPdf {
            observables,
            data_hist,
            interpolation_order,
        } => {
            node.put("observables", observables.as_slice());
            node.put("data_hist", data_hist.as_str());
            node.put("interpolation_order", *interpolation_order);
        }
        RooPdfDef::ParametricShapeBinPdf {
            pdf,
            observable,
            bin_edges,
        } => {
            node.args(&[("pdf", pdf), ("observable", observable)]);
            node.floats("bin_edges", bin_edges)?;
        }
        RooPdfDef::AddPdf {
            pdfs,
            coeffs,
            recursive,
            extended,
            ref_coef_range_name,
        } => {
            node.put("pdfs", pdfs.as_slice());
            node.put("coeffs", coeffs.as_slice());
            node.put("recursive", *recursive);
            node.put("extended", *extended);
            node.optional_string("ref_coef_range_name", ref_coef_range_name);
        }
        RooPdfDef::ExtendPdf {
            pdf,
            norm,
            range_name,
        } => {
            node.args(&[("pdf", pdf), ("norm", norm)]);
            node.optional_string("range_name", range_name);
        }
        RooPdfDef::ProdPdf {
            pdfs,
            conditional_obs,
        } => {
            node.put("pdfs", pdfs.as_slice());
            if !conditional_obs.is_empty() {
                let by_pdf = conditional_obs
                    .iter()
                    .map(|(pdf, obs)| (pdf.clone(), JsonValue::from(obs.as_slice())));
                node.put("conditional_obs", by_pdf.collect::<JsonObject>());
            }
        }
        RooPdfDef::Simultaneous {
            index_cat,
            channel_pdfs,
        } => {
            node.put("index_cat", index_cat.as_str());
            let by_channel = channel_pdfs
                .iter()
                .map(|(label, pdf)| (label.clone(), JsonValue::from(pdf.as_str())));
            node.put("channels", by_channel.collect::<JsonObject>());
        }
        RooPdfDef::MultiPdf {
            cat,
            pdfs,
            correction,
            per_pdf_corrections,
        } => {
            node.put("cat", cat.as_str());
            node.put("pdfs", pdfs.as_slice());
            node.float("correction", *correction)?;
            if !(is_toml && per_pdf_corrections.is_empty()) {
                node.floats("per_pdf_corrections", per_pdf_corrections)?;
            }
        }
        RooPdfDef::BifurGauss {
            x,
            mean,
            sigma_l,
            sigma_r,
        } => node.args(&[
            ("x", x),
            ("mean", mean),
            ("sigma_l", sigma_l),
            ("sigma_r", sigma_r),
        ]),
        RooPdfDef::Uniform { observables } => {
            let key = if is_toml { "observables" } else { "x" };
            node.put(key, observables.as_slice());
        }
        RooPdfDef::Gamma { x, gamma, beta, mu } => {
            node.args(&[("x", x), ("gamma", gamma), ("beta", beta), ("mu", mu)]);
        }
        RooPdfDef::Poisson {
            x,
            mean,
            no_rounding,
            protect_negative,
        } => {
            node.args(&[("x", x), ("mean", mean)]);
            node.put("no_rounding", *no_rounding);
            node.put("protect_negative", *protect_negative);
        }
        RooPdfDef::ParametricHist {
            x,
            pars,
            bin_edges,
            morph_coeffs,
            smooth_region,
            morph_diffs,
            morph_sums,
        } => {
            node.put("x", x.as_str());
            node.put("pars", pars.as_slice());
            if !(is_toml && bin_edges.is_empty()) {
                node.floats("bin_edges", bin_edges)?;
            }
            if !morph_coeffs.is_empty() {
                node.put("morph_coeffs", morph_coeffs.as_slice());
                node.float("smooth_region", *smooth_region)?;
            }
            if !morph_diffs.is_empty() {
                node.float_rows("morph_diffs", morph_diffs)?;
            }
            if !morph_sums.is_empty() {
                node.float_rows("morph_sums", morph_sums)?;
            }
        }
        RooPdfDef::RealSumPdf {
            funcs,
            coeffs,
            extended,
            do_floor,
        } => {
            node.put("funcs", funcs.as_slice());
            node.put("coeffs", coeffs.as_slice());
            node.put("extended", *extended);
            node.put("do_floor", *do_floor);
        }
        RooPdfDef::FftConv {
            x,
            pdf1,
            pdf2,
            buffer_fraction,
            buffer_strategy,
            n_bins,
            shift1,
            shift2,
            cache_obs,
        } => {
            node.args(&[("x", x), ("pdf1", pdf1), ("pdf2", pdf2)]);
            node.float("buffer_fraction", *buffer_fraction)?;
            if *buffer_strategy != 0 {
                node.put("buffer_strategy", *buffer_strategy);
            }
            if let Some(n) = n_bins {
                node.put("n_bins", *n);
            }
            if *shift1 != 0.0 {
                node.float("shift1", *shift1)?;
            }
            if *shift2 != 0.0 {
                node.float("shift2", *shift2)?;
            }
            if !cache_obs.is_empty() {
                node.put("cache_obs", cache_obs.as_slice());
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf2D {
            x,
            y,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            conditional,
            inline_x_edges,
            inline_y_edges,
            inline_nominal,
            inline_morph_diffs,
            inline_morph_sums,
        } => {
            node.args(&[("x", x), ("y", y)]);
            node.put("coefs", coefs.as_slice());
            if !funcs.is_empty() {
                node.put("funcs", funcs.as_slice());
            }
            node.float("smooth_region", *smooth_region)?;
            node.put("smooth_algo", *smooth_algo);
            node.put("conditional", *conditional);
            if !inline_nominal.is_empty() {
                node.floats("x_edges", inline_x_edges)?;
                node.floats("y_edges", inline_y_edges)?;
                node.floats("nominal", inline_nominal)?;
                node.float_rows("morph_diffs", inline_morph_diffs)?;
                node.float_rows("morph_sums", inline_morph_sums)?;
            }
        }
        RooPdfDef::ModZ {
            x,
            a,
            b,
            c,
            m,
            w,
            bern_coeffs,
            xmin,
            xmax,
        } => {
            node.args(&[("x", x), ("a", a)]);
            node.optional_string("b", b);
            node.optional_string("c", c);
            node.optional_string("m", m);
            node.optional_string("w", w);
            if !bern_coeffs.is_empty() {
                node.put("bern_coeffs", bern_coeffs.as_slice());
            }
            node.optional_float("xmin", xmin)?;
            node.optional_float("xmax", xmax)?;
        }
        RooPdfDef::SumTwoExp {
            x,
            a1,
            a2,
            f,
            m,
            offset,
        } => {
            node.args(&[("x", x), ("a1", a1), ("a2", a2), ("f", f)]);
            node.optional_string("m", m);
            node.put("offset", *offset);
        }
        RooPdfDef::Lognormal {
            x,
            m0,
            k,
            use_standard_parametrization,
        } => {
            node.args(&[("x", x), ("m0", m0), ("k", k)]);
            if *use_standard_parametrization {
                node.put("use_standard_parametrization", true);
            }
        }
        RooPdfDef::Novosibirsk {
            x,
            peak,
            width,
            tail,
        } => node.args(&[("x", x), ("peak", peak), ("width", width), ("tail", tail)]),
        RooPdfDef::Johnson {
            x,
            mu,
            lambda,
            gamma,
            delta,
            mass_threshold,
        } => {
            node.args(&[
                ("x", x),
                ("mu", mu),
                ("lambda", lambda),
                ("gamma", gamma),
                ("delta", delta),
            ]);
            node.optional_float("mass_threshold", mass_threshold)?;
        }
        RooPdfDef::ExpPdf { x, a1, m, offset } => {
            node.args(&[("x", x), ("a1", a1)]);
            node.optional_string("m", m);
            if *offset {
                node.put("offset", true);
            }
        }
        RooPdfDef::PowerLawPdf {
            x,
            exponent,
            m,
            offset,
        } => {
            node.args(&[("x", x), ("exponent", exponent)]);
            node.optional_string("m", m);
            if *offset {
                node.put("offset", true);
            }
        }
        RooPdfDef::FastVerticalInterpHistPdf {
            x,
            coefs,
            funcs,
            smooth_region,
            smooth_algo,
            inline_edges,
            inline_nominal,
            inline_morph_diffs,
            inline_morph_sums,
        } => {
            node.put("x", x.as_str());
            node.put("coefs", coefs.as_slice());
            if !funcs.is_empty() {
                node.put("funcs", funcs.as_slice());
            }
            node.float("smooth_region", *smooth_region)?;
            node.put("smooth_algo", *smooth_algo);
            if !inline_nominal.is_empty() {
                node.floats("edges", inline_edges)?;
                node.floats("nominal", inline_nominal)?;
                node.float_rows("morph_diffs", inline_morph_diffs)?;
                node.float_rows("morph_sums", inline_morph_sums)?;
            }
        }
        RooPdfDef::VerticalInterpPdf {
            funcs,
            coefs,
            quadratic_region,
            quadratic_algo,
            pdf_floor,
            integral_floor,
        } => {
            node.put("funcs", funcs.as_slice());
            node.put("coefs", coefs.as_slice());
            node.float("quadratic_region", *quadratic_region)?;
            node.put("quadratic_algo", *quadratic_algo);
            node.float("pdf_floor", *pdf_floor)?;
            node.float("integral_floor", *integral_floor)?;
        }
        RooPdfDef::MultiVarGaussian {
            x,
            mu,
            cov,
            precision,
        } => {
            node.put("x", x.as_slice());
            node.put("mu", mu.as_slice());
            if !cov.is_empty() {
                node.floats("cov", cov)?;
            }
            if !precision.is_empty() {
                node.floats("precision", precision)?;
            }
        }
        RooPdfDef::Unsupported {
            class_name,
            servers,
        } => {
            node.put("class_name", class_name.as_str());
            node.put("servers", servers.as_slice());
        }
    }
    Ok(node.into_value())
}
