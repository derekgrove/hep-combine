//! Reads function and PDF nodes, for declarative TOML / JSON and HS3 alike.
//!
//! Both dialects describe the same nodes. The keys they accept for a field come from
//! [`super::schema`]; what else differs (defaults, extra checks, wording of errors) is spelled out
//! in the arm of the node kind.

use std::collections::HashSet;
use std::fmt;

use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::workspace::graph::{
    RooCatDef, RooFormulaDef, RooFuncDef, RooPdfDef, RooWorkspaceGraph, MAX_MORPH_PARAMS,
};

use super::hs3_io::parse_hs3_binned_object;
use super::schema::{Dialect, FuncKind, NodeKeys, PdfKind};
use super::{
    alloc_const_ref, check_allowed_keys, first_of, opt_string, parse_bool, parse_each,
    parse_f64_list, parse_f64_rows, parse_finite_f64, parse_i32, parse_string_list, parse_usize,
    push_unique, req_f64_field, req_nonempty_string, resolve_real_ref, resolve_real_ref_list,
    rewrite_named_formula, validate_strictly_increasing,
};

type JsonObject = JsonMap<String, JsonValue>;

/// The fields of one node entry.
///
/// `Display` gives the start of an error text: the kind as this dialect calls it, and the name.
struct NodeReader<'a> {
    keys: NodeKeys,
    name: &'a str,
    obj: &'a JsonObject,
    graph: &'a mut RooWorkspaceGraph,
    label: &'static str,
}

impl fmt::Display for NodeReader<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} '{}'", self.label, self.name)
    }
}

impl<'a> NodeReader<'a> {
    fn is_toml(&self) -> bool {
        self.keys.dialect == Dialect::Toml
    }

    fn pick<T>(&self, toml: T, hs3: T) -> T {
        match self.keys.dialect {
            Dialect::Toml => toml,
            Dialect::Hs3 => hs3,
        }
    }

    /// Set what error texts call this node from here on.
    fn label(&mut self, toml: &'static str, hs3: &'static str) {
        self.label = self.pick(toml, hs3);
    }

    /// Accepted keys of a schema field, preferred one first; empty when the dialect has no such field.
    fn keys_of(&self, field: &str) -> &'static [&'static str] {
        let keys = self.keys.of_field(field);
        debug_assert!(keys.is_some(), "{self}: no field '{field}' in the schema");
        keys.unwrap_or(&[])
    }

    /// The key error texts use for a field.
    fn key(&self, field: &str) -> &'static str {
        self.keys_of(field).first().copied().unwrap_or("")
    }

    fn find(&self, field: &str) -> Option<&'a JsonValue> {
        first_of(self.obj, self.keys_of(field))
    }

    fn missing(&self, what: &str) -> String {
        format!("{self} missing {what}")
    }

    /// The value of a field, or an error naming its preferred key.
    fn value(&self, field: &str) -> Result<&'a JsonValue, String> {
        self.find(field)
            .ok_or_else(|| self.missing(&format!("'{}'", self.key(field))))
    }

    fn parse<T>(
        &self,
        field: &str,
        val: &JsonValue,
        parse: fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        parse(val, format_args!("{self}.{}", self.key(field)))
    }

    fn required<T>(
        &self,
        field: &str,
        parse: fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
    ) -> Result<T, String> {
        self.parse(field, self.value(field)?, parse)
    }

    fn optional<T>(
        &self,
        field: &str,
        parse: fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        self.find(field)
            .map(|v| self.parse(field, v, parse))
            .transpose()
    }

    /// Like [`Self::optional`], with `null` standing for an absent field.
    fn nullable<T>(
        &self,
        field: &str,
        parse: fn(&JsonValue, fmt::Arguments<'_>) -> Result<T, String>,
    ) -> Result<Option<T>, String> {
        self.find(field)
            .filter(|v| !v.is_null())
            .map(|v| self.parse(field, v, parse))
            .transpose()
    }

    fn flag(&self, field: &str, default: bool) -> Result<bool, String> {
        Ok(self.optional(field, parse_bool)?.unwrap_or(default))
    }

    fn strings(&self, field: &str) -> Result<Vec<String>, String> {
        Ok(self.optional(field, parse_string_list)?.unwrap_or_default())
    }

    fn floats(&self, field: &str) -> Result<Vec<f64>, String> {
        Ok(self.optional(field, parse_f64_list)?.unwrap_or_default())
    }

    fn float_rows(&self, field: &str) -> Result<Vec<Vec<f64>>, String> {
        Ok(self.optional(field, parse_f64_rows)?.unwrap_or_default())
    }

    /// A required number, with the wording of [`req_f64_field`].
    fn number(&self, field: &str) -> Result<f64, String> {
        req_f64_field(self.obj, self.key(field), format_args!("{self}"))
    }

    /// A required non-empty string, with the wording of [`req_nonempty_string`].
    fn nonempty_string(&self, field: &str) -> Result<String, String> {
        req_nonempty_string(self.obj, self.key(field), format_args!("{self}"))
    }

    /// An optional string. A value of the wrong type is an error only under the preferred key.
    fn string(&self, field: &str) -> Result<Option<String>, String> {
        let Some((preferred, aliases)) = self.keys_of(field).split_first() else {
            return Ok(None);
        };
        if let Some(s) = opt_string(self.obj, preferred)? {
            return Ok(Some(s));
        }
        Ok(aliases
            .iter()
            .find_map(|key| opt_string(self.obj, key).ok().flatten()))
    }

    /// A required reference to a variable or function; a number becomes a constant node.
    fn arg(&mut self, field: &str) -> Result<String, String> {
        self.arg_as(field, field)
    }

    /// [`Self::arg`] with `hint` instead of the field in the name of a constant node.
    fn arg_as(&mut self, field: &str, hint: &str) -> Result<String, String> {
        match self.find(field) {
            Some(v) => resolve_real_ref(v, format_args!("{}_{hint}", self.name), self.graph),
            None => Err(format!(
                "'{}' missing required field '{field}' (aliases: {})",
                self.name,
                self.keys_of(field).join("/")
            )),
        }
    }

    fn nullable_arg(&mut self, field: &str) -> Result<Option<String>, String> {
        match self.find(field) {
            Some(v) if !v.is_null() => self.arg(field).map(Some),
            _ => Ok(None),
        }
    }

    /// A list of references, constants among them named `<node>_<hint>_<index>`.
    fn resolve_args(&mut self, val: &JsonValue, hint: &str) -> Result<Vec<String>, String> {
        resolve_real_ref_list(val, format_args!("{}_{hint}", self.name), self.graph)
    }

    fn args(&mut self, field: &str, hint: &str) -> Result<Vec<String>, String> {
        let val = self.value(field)?;
        self.resolve_args(val, hint)
    }

    fn optional_args(&mut self, field: &str, hint: &str) -> Result<Option<Vec<String>>, String> {
        self.find(field)
            .map(|val| self.resolve_args(val, hint))
            .transpose()
    }

    /// Declarative TOML rejects empty lists that HS3 leaves to the workspace validation.
    fn reject_empty_in_toml<T>(&self, field: &str, items: &[T]) -> Result<(), String> {
        if self.is_toml() && items.is_empty() {
            return Err(format!("{self}: '{}' cannot be empty", self.key(field)));
        }
        Ok(())
    }

    /// A formula in `@k` form with its dependents.
    fn formula(
        &mut self,
        expr_field: &str,
        expr_keys_text: &str,
        args_field: &str,
        hint: &str,
    ) -> Result<(String, Vec<String>), String> {
        let raw = self
            .string(expr_field)?
            .ok_or_else(|| self.missing(expr_keys_text))?;
        let explicit_deps = self.optional_args(args_field, hint)?;
        rewrite_named_formula(self.name, &raw, explicit_deps)
    }

    fn bin_widths(&self, bin_edges: &[f64]) -> Result<Vec<f64>, String> {
        let widths = self.optional("bin_widths", parse_f64_list)?;
        Ok(widths.unwrap_or_else(|| bin_edges.windows(2).map(|w| w[1] - w[0]).collect()))
    }
}

// =============================================================================
// Functions
// =============================================================================

/// Read a function entry and add it to the graph.
pub(super) fn read_function(
    kind: FuncKind,
    dialect: Dialect,
    name: String,
    obj: &JsonObject,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let spec = kind.spec();
    let (keys, kind_text) = match dialect {
        Dialect::Toml => (
            spec.toml_allowed_keys,
            format!("{} function", spec.toml_kind),
        ),
        Dialect::Hs3 => (spec.hs3_allowed_keys, format!("HS3 {}", spec.hs3_type)),
    };
    let allowed: Vec<&str> = keys.iter().collect();
    check_allowed_keys(obj, &allowed, format_args!("{kind_text} '{name}'"))?;
    let func = parse_function(
        kind,
        NodeReader {
            keys,
            name: &name,
            obj,
            graph,
            label: "",
        },
    )?;
    if let RooFuncDef::Formula {
        expression,
        dependents,
    } = &func
    {
        graph.formulas.insert(
            name.clone(),
            RooFormulaDef {
                name: name.clone(),
                expression: expression.clone(),
                dependents: dependents.clone(),
            },
        );
    }
    graph.functions.insert(name, func);
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_function(kind: FuncKind, mut node: NodeReader<'_>) -> Result<RooFuncDef, String> {
    Ok(match kind {
        FuncKind::Const => {
            node.label("function", "HS3 constant");
            RooFuncDef::Const(node.number("value")?)
        }
        FuncKind::Formula => {
            node.label("formula", "HS3 generic_function");
            let expr_keys_text = node.pick("'expr' / 'expression'", "'expression'");
            let hint = node.pick("arg", "dep");
            let (expression, dependents) = node.formula("expr", expr_keys_text, "args", hint)?;
            RooFuncDef::Formula {
                expression,
                dependents,
            }
        }
        FuncKind::Product => {
            node.label("product function", "HS3 product function");
            if node.is_toml() && node.find("args").is_none() {
                return Err(node.missing("'args' / 'factors'"));
            }
            let factors = node.args("args", node.pick("factor", "f"))?;
            if node.is_toml() && factors.is_empty() {
                return Err(format!("{node} cannot have empty factors"));
            }
            RooFuncDef::Product(factors)
        }
        FuncKind::Addition => {
            node.label("addition function", "HS3 sum function");
            if node.is_toml() && node.find("args").is_none() {
                return Err(node.missing("'args' / 'terms'"));
            }
            let terms = node.args("args", node.pick("term", "s"))?;
            if node.is_toml() && terms.is_empty() {
                return Err(format!("{node} cannot have empty terms"));
            }
            RooFuncDef::Addition(terms)
        }
        FuncKind::LinearVar => {
            if node.is_toml() {
                node.label = "linear function";
                if node.find("var").is_none() {
                    return Err(node.missing("'var' (or 'x')"));
                }
                node.value("slope")?;
                node.value("offset")?;
            }
            RooFuncDef::LinearVar {
                var: node.arg("var")?,
                slope: node.arg("slope")?,
                offset: node.arg("offset")?,
            }
        }
        FuncKind::RecursiveFraction => {
            node.label("recursive_fraction function", "HS3 recursive_fraction");
            if node.is_toml() && node.find("args").is_none() {
                return Err(node.missing("'args' / 'coeffs'"));
            }
            RooFuncDef::RecursiveFraction(node.args("args", "rf")?)
        }
        FuncKind::ProcessNormalization => {
            node.label("process_norm", "HS3 process_normalization");
            let nominal = node.optional("nominal", parse_finite_f64)?.unwrap_or(1.0);
            let mut sym_log_kappas = match node.find("sym_log_kappas") {
                Some(v) => parse_sym_log_kappas(v, node.name)?,
                None => Vec::new(),
            };
            if let Some(thetas) = node.optional("thetaList", parse_string_list)? {
                let log_kappas = node
                    .optional("logKappa", parse_f64_list)?
                    .unwrap_or_else(|| vec![0.0; thetas.len()]);
                if log_kappas.len() != thetas.len() {
                    return Err(format!(
                        "{node}: thetaList length {} != logKappa length {}",
                        thetas.len(),
                        log_kappas.len()
                    ));
                }
                sym_log_kappas.extend(thetas.into_iter().zip(log_kappas));
            }
            let mut asym_log_kappas = match node.find("asym_log_kappas") {
                Some(v) => parse_asym_log_kappas(v, node.name)?,
                None => Vec::new(),
            };
            if let Some(thetas) = node.optional("asymmThetaList", parse_string_list)? {
                let log_kappas = node.float_rows("logAsymmKappa")?;
                if log_kappas.len() != thetas.len() {
                    return Err(format!(
                        "{node}: asymmThetaList length {} != logAsymmKappa length {}",
                        thetas.len(),
                        log_kappas.len()
                    ));
                }
                for (theta, pair) in thetas.into_iter().zip(log_kappas) {
                    let [low, high] = pair[..] else {
                        return Err(format!(
                            "{node}: logAsymmKappa entry for '{theta}' must have length 2"
                        ));
                    };
                    asym_log_kappas.push((theta, low, high));
                }
            }
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors: node
                    .optional_args("other_factors", "other")?
                    .unwrap_or_default(),
            }
        }
        FuncKind::AsymPow => {
            if node.is_toml() {
                node.label = "asym_pow";
                for field in ["kappa_low", "kappa_high", "theta"] {
                    node.value(field)?;
                }
            }
            RooFuncDef::AsymPow {
                kappa_low: node.arg_as("kappa_low", node.pick("klo", "kappa_low"))?,
                kappa_high: node.arg_as("kappa_high", node.pick("khi", "kappa_high"))?,
                theta: node.arg("theta")?,
            }
        }
        FuncKind::Spline1D => {
            node.label("spline_1d", "HS3 spline_1d");
            RooFuncDef::Spline1D {
                x: node.arg("x")?,
                xs: node.required("xs", parse_f64_list)?,
                ys: node.required("ys", parse_f64_list)?,
                interp_type: node.string("interp_type")?.unwrap_or_default(),
            }
        }
        FuncKind::HistFunc => {
            node.label("hist_func", "HS3 hist_func");
            let observables = match node.optional("observables", parse_string_list)? {
                Some(names) => names,
                None => match node.string("observable")? {
                    Some(x) => vec![x],
                    None => return Err(node.missing("'observables'")),
                },
            };
            RooFuncDef::HistFunc {
                observables,
                data_hist: node
                    .string("data_hist")?
                    .ok_or_else(|| node.missing("'data_hist'"))?,
                interpolation_order: node
                    .optional("interpolation_order", parse_i32)?
                    .unwrap_or(0),
                cdf_boundaries: node.flag("cdf_boundaries", false)?,
            }
        }
        FuncKind::CmsHistFunc => {
            node.label("cms_hist_func", "HS3 cms_hist_func");
            let x = node.arg("x")?;
            let bin_edges = node.required("bin_edges", parse_f64_list)?;
            let bin_widths = node.bin_widths(&bin_edges)?;
            let nominal = node.required("nominal", parse_f64_list)?;
            RooFuncDef::CmsHistFunc {
                x,
                bin_edges,
                bin_widths,
                bin_errors: node
                    .optional("bin_errors", parse_f64_list)?
                    .unwrap_or_else(|| vec![0.0; nominal.len()]),
                nominal,
                vmorphs: node.strings("vmorphs")?,
                vmorph_templates: node
                    .optional("vmorph_templates", parse_template_pairs)?
                    .unwrap_or_default(),
                vtype: node.optional("vtype", parse_i32)?.unwrap_or(0),
                vsmooth_par: node
                    .optional("vsmooth_par", parse_finite_f64)?
                    .unwrap_or(1.0),
                divide_by_width: node.flag("divide_by_width", false)?,
            }
        }
        FuncKind::CmsHistFuncWrapper => {
            node.label("cms_hist_func_wrapper", "HS3 cms_hist_func_wrapper");
            RooFuncDef::CmsHistFuncWrapper {
                x: node.arg("x")?,
                func: node.nonempty_string("func")?,
                err: node.nonempty_string("err")?,
                idx: node.required("idx", parse_usize)?,
            }
        }
        FuncKind::CmsHistErrorPropagator => {
            node.label("cms_hist_error_propagator", "HS3 cms_hist_error_propagator");
            RooFuncDef::CmsHistErrorPropagator {
                x: node.arg("x")?,
                funcs: node.required("funcs", parse_string_list)?,
                coeffs: node.required("coeffs", parse_string_list)?,
                binpars: node.strings("binpars")?,
                bintypes: node
                    .optional("bintypes", parse_u32_rows)?
                    .unwrap_or_default(),
            }
        }
        FuncKind::CmsHistSum => {
            node.label("cms_hist_sum", "HS3 cms_hist_sum");
            let x = node.arg("x")?;
            let bin_edges = node.required("bin_edges", parse_f64_list)?;
            let bin_widths = node.bin_widths(&bin_edges)?;
            let morphpars = node.strings("morphpars")?;
            let coeffpars = node.strings("coeffpars")?;
            let binpars = node.strings("binpars")?;
            let storage = node.float_rows("storage")?;
            let process_fields = node
                .optional("process_fields", parse_i32_list)?
                .unwrap_or_default();
            let vmorph_fields = node
                .optional("vmorph_fields", parse_i32_list)?
                .unwrap_or_default();
            let n_procs = node
                .optional("n_procs", parse_count)?
                .unwrap_or_else(|| process_fields.len().max(coeffpars.len()));
            RooFuncDef::CmsHistSum {
                x,
                bin_edges,
                bin_widths,
                n_procs,
                n_morphs: node
                    .optional("n_morphs", parse_count)?
                    .unwrap_or(morphpars.len()),
                morphpars,
                coeffpars,
                binpars,
                storage,
                process_fields,
                vmorph_fields,
                bin_errors: node.float_rows("bin_errors")?,
                vtype: node
                    .optional("vtype", parse_i32_list)?
                    .unwrap_or_else(|| vec![0; n_procs]),
                vsmooth_par: node
                    .optional("vsmooth_par", parse_f64_list)?
                    .unwrap_or_else(|| vec![1.0; n_procs]),
                bintypes: node
                    .optional("bintypes", parse_u32_rows)?
                    .unwrap_or_default(),
            }
        }
        FuncKind::CmsHistHorizontalMorph => {
            node.label("cms_hist_horizontal_morph", "HS3 cms_hist_horizontal_morph");
            let x = node.arg("x")?;
            let bin_edges = node.required("bin_edges", parse_f64_list)?;
            let bin_widths = node.bin_widths(&bin_edges)?;
            RooFuncDef::CmsHistHorizontalMorph {
                x,
                bin_edges,
                hmorph: node.arg("hmorph")?,
                hpoints: node.required("hpoints", parse_f64_list)?,
                templates: node.float_rows("templates")?,
                bin_errors: node
                    .optional("bin_errors", parse_f64_list)?
                    .unwrap_or_else(|| vec![0.0; bin_widths.len()]),
                bin_widths,
                vmorphs: node.strings("vmorphs")?,
                vmorph_templates: node
                    .optional("vmorph_templates", parse_template_pair_rows)?
                    .unwrap_or_default(),
                htype: node.optional("htype", parse_i32)?.unwrap_or(1),
                mtype: node.optional("mtype", parse_i32)?.unwrap_or(0),
                vtype: node.optional("vtype", parse_i32)?.unwrap_or(0),
                vsmooth_par: node
                    .optional("vsmooth_par", parse_finite_f64)?
                    .unwrap_or(1.0),
                divide_by_width: node.flag("divide_by_width", false)?,
            }
        }
        FuncKind::Unsupported => {
            node.label("unsupported function", "HS3 unsupported function");
            RooFuncDef::Unsupported {
                class_name: node.nonempty_string("class_name")?,
                servers: node.strings("servers")?,
            }
        }
    })
}

// =============================================================================
// PDFs
// =============================================================================

/// Read a PDF entry and add it to the graph. The category of a `MultiPdf` joins the discrete
/// parameters if `register_discrete` is set.
pub(super) fn read_pdf(
    kind: PdfKind,
    dialect: Dialect,
    name: String,
    obj: &JsonObject,
    register_discrete: bool,
    graph: &mut RooWorkspaceGraph,
) -> Result<(), String> {
    let spec = kind.spec();
    let (keys, kind_text) = match dialect {
        Dialect::Toml => (spec.toml_allowed_keys, format!("{} pdf", spec.toml_kind)),
        Dialect::Hs3 => (spec.hs3_allowed_keys, format!("HS3 {}", spec.hs3_type)),
    };
    let allowed: Vec<&str> = keys.iter().collect();
    check_allowed_keys(obj, &allowed, format_args!("{kind_text} '{name}'"))?;
    let pdf = parse_pdf(
        kind,
        NodeReader {
            keys,
            name: &name,
            obj,
            graph,
            label: "",
        },
    )?;
    if let RooPdfDef::MultiPdf { cat, .. } = &pdf {
        if register_discrete {
            push_unique(&mut graph.discrete_params, cat.clone());
        }
    }
    graph.pdfs.insert(name, pdf);
    Ok(())
}

#[deny(clippy::wildcard_enum_match_arm)]
fn parse_pdf(kind: PdfKind, mut node: NodeReader<'_>) -> Result<RooPdfDef, String> {
    Ok(match kind {
        PdfKind::Gaussian => RooPdfDef::Gaussian {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma: node.arg("sigma")?,
        },
        PdfKind::BifurGauss => RooPdfDef::BifurGauss {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma_l: node.arg("sigma_l")?,
            sigma_r: node.arg("sigma_r")?,
        },
        PdfKind::Poisson => {
            node.label("poisson pdf", "HS3 poisson_dist");
            let no_rounding = match node.optional("no_rounding", parse_bool)? {
                Some(no_rounding) => no_rounding,
                None => !node.flag("integer", true)?,
            };
            let protect_negative = node.flag("protect_negative", false)?;
            RooPdfDef::Poisson {
                x: node.arg("x")?,
                mean: node.arg("mean")?,
                no_rounding,
                protect_negative,
            }
        }
        PdfKind::Gamma => RooPdfDef::Gamma {
            x: node.arg("x")?,
            gamma: node.arg("gamma")?,
            beta: node.arg("beta")?,
            mu: node.arg("mu")?,
        },
        PdfKind::Uniform => {
            node.label("uniform pdf", "HS3 uniform_dist");
            let observables =
                if let Some(names) = node.optional("observables", parse_string_list)? {
                    names
                } else if let Some(v) = node.find("x") {
                    match v.as_str() {
                        Some(s) => vec![s.to_string()],
                        None => node.parse("x", v, parse_string_list)?,
                    }
                } else if let Some(s) = node.string("observable")? {
                    vec![s]
                } else {
                    return Err(node.missing("'observables' (or 'x')"));
                };
            RooPdfDef::Uniform { observables }
        }
        PdfKind::CrystalBall => RooPdfDef::CrystalBall {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma: node.arg("sigma")?,
            alpha: node.arg("alpha")?,
            n: node.arg("n")?,
        },
        PdfKind::DoubleCrystalBall => {
            let sigma_r = node.nullable_arg("sigma_r")?;
            RooPdfDef::DoubleCrystalBall {
                x: node.arg("x")?,
                mean: node.arg("mean")?,
                sigma: node.arg("sigma")?,
                sigma_r,
                alpha_l: node.arg("alpha_l")?,
                n_l: node.arg("n_l")?,
                alpha_r: node.arg("alpha_r")?,
                n_r: node.arg("n_r")?,
            }
        }
        PdfKind::Voigtian => RooPdfDef::Voigtian {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            width: node.arg("width")?,
            sigma: node.arg("sigma")?,
        },
        PdfKind::BreitWigner => RooPdfDef::BreitWigner {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            width: node.arg("width")?,
        },
        PdfKind::Landau => RooPdfDef::Landau {
            x: node.arg("x")?,
            mean: node.arg("mean")?,
            sigma: node.arg("sigma")?,
        },
        PdfKind::Argus => {
            let p = match node.find("p") {
                Some(_) => node.arg("p")?,
                None => alloc_const_ref(0.5, format_args!("{}_p", node.name), node.graph),
            };
            RooPdfDef::Argus {
                x: node.arg("x")?,
                m0: node.arg("m0")?,
                c: node.arg("c")?,
                p,
            }
        }
        PdfKind::Exponential => {
            node.label("pdf", "HS3 exponential_dist");
            // PAR-02: HS3 v0.2 & ROOT HS3 define exponential_dist as exp(-c * x).
            let negate = node.flag("negate", node.pick(false, true))?;
            RooPdfDef::Exponential {
                x: node.arg("x")?,
                lambda: node.arg("lambda")?,
                negate,
            }
        }
        PdfKind::SumExp => {
            node.label("sum_exp pdf", "HS3 sum_exp_dist");
            let x = node.arg("x")?;
            let terms = parse_sum_exp_terms(node.value("terms")?, node.name, node.graph)?;
            node.reject_empty_in_toml("terms", &terms)?;
            RooPdfDef::SumExp { x, terms }
        }
        PdfKind::PowerLaw => RooPdfDef::PowerLaw {
            x: node.arg("x")?,
            exponent: node.arg("exponent")?,
        },
        PdfKind::Laurent => {
            node.label("laurent pdf", "HS3 laurent_dist");
            let x = node.arg("x")?;
            let terms = parse_laurent_terms(node.value("terms")?, node.name, node.graph)?;
            node.reject_empty_in_toml("terms", &terms)?;
            RooPdfDef::Laurent { x, terms }
        }
        PdfKind::Dijet => {
            node.label("dijet pdf", "HS3 dijet_dist");
            let x = node.arg("x")?;
            let sqrt_s = node.number("sqrt_s")?;
            if node.is_toml() && sqrt_s <= 0.0 {
                return Err(format!("{node}: sqrt_s must be > 0 (got {sqrt_s})"));
            }
            let params = node.args("params", "p")?;
            node.reject_empty_in_toml("params", &params)?;
            RooPdfDef::Dijet { x, sqrt_s, params }
        }
        PdfKind::Bernstein => {
            node.label("bernstein pdf", "HS3 bernstein_poly_dist");
            let x = node.arg("x")?;
            let coeffs = node.args("coeffs", "c")?;
            node.reject_empty_in_toml("coeffs", &coeffs)?;
            node.label("pdf", "HS3");
            RooPdfDef::Bernstein {
                x,
                coeffs,
                xmin: node.nullable("xmin", parse_finite_f64)?,
                xmax: node.nullable("xmax", parse_finite_f64)?,
                squared: node.flag("squared", false)?,
                implicit_c0: node.flag("implicit_c0", false)?,
            }
        }
        PdfKind::Chebychev => {
            node.label("chebychev pdf", "HS3 chebyshev_poly_dist");
            RooPdfDef::Chebychev {
                x: node.arg("x")?,
                coeffs: node.args("coeffs", "c")?,
            }
        }
        PdfKind::Polynomial => {
            node.label("polynomial pdf", "HS3 polynomial_dist");
            let x = node.arg("x")?;
            let coeffs = node.args("coeffs", "c")?;
            node.label("pdf", "HS3 polynomial_dist");
            RooPdfDef::Polynomial {
                x,
                coeffs,
                lowest_order: node.optional("lowest_order", parse_i32)?.unwrap_or(1),
            }
        }
        PdfKind::GenericPdf => {
            node.label("generic pdf", "HS3 generic_dist");
            if !node.is_toml() {
                if let Some(zz_background) = parse_cms_zz_background(&mut node)? {
                    return Ok(zz_background);
                }
            }
            let expr_keys_text = node.pick("'formula' / 'expr'", "'expression'");
            let (formula, dependents) =
                node.formula("formula", expr_keys_text, "dependents", "dep")?;
            if node.is_toml() {
                for obs in node.strings("observables")? {
                    if !dependents.contains(&obs) {
                        return Err(format!(
                            "{node}: declared observable '{obs}' does not appear in dependents ({dependents:?})"
                        ));
                    }
                }
            }
            RooPdfDef::GenericPdf {
                formula,
                dependents,
            }
        }
        PdfKind::HistPdf => {
            node.label("hist pdf", "HS3 hist_dist");
            if node.is_toml() {
                let observables = match node.optional("observables", parse_string_list)? {
                    Some(names) => names,
                    None => match node.string("observable")? {
                        Some(x) => vec![x],
                        None => return Err(node.missing("'observables' (or 'x')")),
                    },
                };
                RooPdfDef::HistPdf {
                    observables,
                    data_hist: node
                        .string("data_hist")?
                        .ok_or_else(|| node.missing("'data_hist'"))?,
                    interpolation_order: node
                        .optional("interpolation_order", parse_i32)?
                        .unwrap_or(0),
                }
            } else {
                parse_hs3_hist_pdf(&mut node)?
            }
        }
        PdfKind::ParametricShapeBinPdf => {
            node.label("parametric_shape_bin", "HS3 parametric_shape_bin_dist");
            let pdf = node.nonempty_string("pdf")?;
            let observable = match node.string("observable")? {
                Some(observable) => observable,
                None if node.is_toml() => {
                    node.label = "parametric_shape_bin pdf";
                    return Err(node.missing("'observable' (or 'x')"));
                }
                None => return Err(node.missing("'observable'")),
            };
            let bin_edges = if !node.is_toml() {
                node.required("bin_edges", parse_f64_list)?
            } else if let Some(edges) = node.optional("bin_edges", parse_f64_list)? {
                validate_strictly_increasing(&edges, format_args!("{node}.bin_edges"))?;
                edges
            } else if let Some(var) = node.graph.variables.get(&observable) {
                let binning = var.bins.as_ref().ok_or_else(|| {
                    format!(
                        "{node}: 'bin_edges' omitted and observable '{observable}' has no binning"
                    )
                })?;
                binning.checked_edges()?
            } else {
                return Err(node.missing(&format!(
                    "'bin_edges' (and unknown observable '{observable}')"
                )));
            };
            RooPdfDef::ParametricShapeBinPdf {
                pdf,
                observable,
                bin_edges,
            }
        }
        PdfKind::AddPdf => {
            node.label("add pdf", "HS3 mixture_dist");
            let pdfs = node.required("pdfs", parse_string_list)?;
            node.reject_empty_in_toml("pdfs", &pdfs)?;
            let coeffs = node.optional_args("coeffs", "c")?.unwrap_or_default();
            let recursive = node.flag("recursive", false)?;
            // The TOML key `yields` says that the coefficients are yields.
            let extended_by_default = (node.is_toml() && node.obj.contains_key("yields"))
                || coeffs.is_empty()
                || (!recursive && coeffs.len() == pdfs.len());
            RooPdfDef::AddPdf {
                pdfs,
                coeffs,
                recursive,
                extended: node.flag("extended", extended_by_default)?,
                ref_coef_range_name: node
                    .string("ref_coef_range_name")?
                    .filter(|s| !s.is_empty()),
            }
        }
        PdfKind::ExtendPdf => {
            node.label("extend pdf", "HS3 extended_dist");
            RooPdfDef::ExtendPdf {
                pdf: node.nonempty_string("pdf")?,
                norm: node.arg("norm")?,
                range_name: node.string("range_name")?.filter(|s| !s.is_empty()),
            }
        }
        PdfKind::ProdPdf => {
            node.label("prod pdf", "HS3 product_dist");
            let pdfs = node.required("pdfs", parse_string_list)?;
            node.reject_empty_in_toml("pdfs", &pdfs)?;
            RooPdfDef::ProdPdf {
                pdfs,
                conditional_obs: match node.find("conditional_obs") {
                    Some(v) => parse_conditional_obs(v, node.name)?,
                    None => Vec::new(),
                },
            }
        }
        PdfKind::Simultaneous => {
            node.label("simultaneous pdf", "HS3 simultaneous_dist");
            let index_cat = match node.string("index_cat")? {
                Some(index_cat) => index_cat,
                None if node.is_toml() => return Err(node.missing("'index_cat'")),
                None => format!("{}_cat", node.name),
            };
            let channel_pdfs = parse_channel_pdfs(node.value("channels")?, node.name)?;
            if !node.is_toml() {
                let labels = channel_pdfs.iter().map(|(label, _)| label);
                add_missing_category(node.graph, &index_cat, labels);
            }
            RooPdfDef::Simultaneous {
                index_cat,
                channel_pdfs,
            }
        }
        PdfKind::MultiPdf => {
            node.label("multi_pdf", "HS3 multi_pdf_dist");
            let cat_keys_text = node.pick("'cat' / 'category'", "'category'");
            let cat = node
                .string("cat")?
                .ok_or_else(|| node.missing(cat_keys_text))?;
            let pdfs = node.required("pdfs", parse_string_list)?;
            node.reject_empty_in_toml("pdfs", &pdfs)?;
            let correction = node
                .optional("correction", parse_finite_f64)?
                .unwrap_or(0.5);
            let per_pdf_corrections = node.floats("per_pdf_corrections")?;
            if node.is_toml() {
                if !per_pdf_corrections.is_empty() && per_pdf_corrections.len() != pdfs.len() {
                    return Err(format!(
                        "{node}: per_pdf_corrections length {} != pdfs length {}",
                        per_pdf_corrections.len(),
                        pdfs.len()
                    ));
                }
            } else {
                add_missing_category(node.graph, &cat, pdfs.iter());
            }
            RooPdfDef::MultiPdf {
                cat,
                pdfs,
                correction,
                per_pdf_corrections,
            }
        }
        PdfKind::ParametricHist => {
            node.label("parametric_hist pdf", "HS3 parametric_hist_dist");
            let x = node.arg("x")?;
            let pars = node.args("pars", "par")?;
            node.label("parametric_hist", "HS3 parametric_hist_dist");
            RooPdfDef::ParametricHist {
                x,
                pars,
                bin_edges: node.floats("bin_edges")?,
                morph_coeffs: node
                    .optional_args("morph_coeffs", "mc")?
                    .unwrap_or_default(),
                smooth_region: node
                    .optional("smooth_region", parse_finite_f64)?
                    .unwrap_or(1.0),
                morph_diffs: node.float_rows("morph_diffs")?,
                morph_sums: node.float_rows("morph_sums")?,
            }
        }
        PdfKind::RealSumPdf => {
            node.label("real_sum pdf", "HS3 real_sum_dist");
            RooPdfDef::RealSumPdf {
                funcs: node.required("funcs", parse_string_list)?,
                coeffs: node.optional_args("coeffs", "c")?.unwrap_or_default(),
                extended: node.flag("extended", false)?,
                do_floor: node.flag("do_floor", false)?,
            }
        }
        PdfKind::FftConv => {
            node.label("fft_conv pdf", "HS3 fft_conv_dist");
            let x = node.arg("x")?;
            let pdf1_keys_text = node.pick("'pdf1' (or 'physics')", "'pdf1'");
            let pdf1 = node
                .string("pdf1")?
                .ok_or_else(|| node.missing(pdf1_keys_text))?;
            let pdf2_keys_text = node.pick("'pdf2' (or 'resolution')", "'pdf2'");
            let pdf2 = node
                .string("pdf2")?
                .ok_or_else(|| node.missing(pdf2_keys_text))?;
            node.label("fft_conv", "HS3 fft_conv_dist");
            let buffer_fraction = node.optional("buffer_fraction", parse_finite_f64)?;
            let buffer_strategy = node.optional("buffer_strategy", parse_i32)?;
            let n_bins = match node.nullable("n_bins", parse_i32)? {
                Some(raw) => {
                    let n =
                        usize::try_from(raw).map_err(|_| format!("{node}.n_bins must be >= 0"))?;
                    Some(crate::pdfs::normalize_fft_bins(n)?)
                }
                None => None,
            };
            RooPdfDef::FftConv {
                x,
                pdf1,
                pdf2,
                buffer_fraction: buffer_fraction.unwrap_or(crate::pdfs::DEFAULT_BUFFER_FRACTION),
                buffer_strategy: buffer_strategy.unwrap_or(0),
                n_bins,
                shift1: node.optional("shift1", parse_finite_f64)?.unwrap_or(0.0),
                shift2: node.optional("shift2", parse_finite_f64)?.unwrap_or(0.0),
                cache_obs: node.strings("cache_obs")?,
            }
        }
        PdfKind::FastVerticalInterpHistPdf2D => {
            node.label(
                "fast_vertical_interp_hist_2d",
                "HS3 fast_vertical_interp_hist_2d_dist",
            );
            let x = node.arg("x")?;
            let y = node.arg("y")?;
            let coefs = node.optional_args("coefs", "c")?.unwrap_or_default();
            let funcs = node.strings("funcs")?;
            let smooth_region = node.optional("smooth_region", parse_finite_f64)?;
            let smooth_algo = node.optional("smooth_algo", parse_i32)?;
            let conditional = node.flag("conditional", false)?;
            node.label("fast_vertical_interp_hist_2d", "HS3");
            RooPdfDef::FastVerticalInterpHistPdf2D {
                x,
                y,
                coefs,
                funcs,
                smooth_region: smooth_region.unwrap_or(1.0),
                smooth_algo: smooth_algo.unwrap_or(1),
                conditional,
                inline_x_edges: node.floats("x_edges")?,
                inline_y_edges: node.floats("y_edges")?,
                inline_nominal: node.floats("nominal")?,
                inline_morph_diffs: node.float_rows("morph_diffs")?,
                inline_morph_sums: node.float_rows("morph_sums")?,
            }
        }
        PdfKind::ModZ => {
            node.label("mod_z", "HS3 mod_z_dist");
            RooPdfDef::ModZ {
                x: node.arg("x")?,
                a: node.arg("a")?,
                b: node.nullable_arg("b")?,
                c: node.nullable_arg("c")?,
                m: node.nullable_arg("m")?,
                w: node.nullable_arg("w")?,
                bern_coeffs: node.optional_args("bern_coeffs", "bc")?.unwrap_or_default(),
                xmin: node.nullable("xmin", parse_finite_f64)?,
                xmax: node.nullable("xmax", parse_finite_f64)?,
            }
        }
        PdfKind::SumTwoExp => {
            node.label("sum_two_exp", "HS3 sum_two_exp_dist");
            RooPdfDef::SumTwoExp {
                x: node.arg("x")?,
                a1: node.arg("a1")?,
                a2: node.arg("a2")?,
                f: node.arg("f")?,
                m: node.nullable_arg("m")?,
                offset: node.flag("offset", true)?,
            }
        }
        PdfKind::Lognormal => {
            node.label("lognormal", "HS3 lognormal");
            RooPdfDef::Lognormal {
                x: node.arg("x")?,
                m0: node.arg("m0")?,
                k: node.arg("k")?,
                use_standard_parametrization: node.flag(
                    "use_standard_parametrization",
                    !node.is_toml() && hs3_lognormal_is_standard(node.obj),
                )?,
            }
        }
        PdfKind::Novosibirsk => RooPdfDef::Novosibirsk {
            x: node.arg("x")?,
            peak: node.arg("peak")?,
            width: node.arg("width")?,
            tail: node.arg("tail")?,
        },
        PdfKind::Johnson => {
            node.label("johnson", "HS3 johnson");
            let mass_threshold = node.nullable("mass_threshold", parse_finite_f64)?;
            RooPdfDef::Johnson {
                x: node.arg("x")?,
                mu: node.arg("mu")?,
                lambda: node.arg("lambda")?,
                gamma: node.arg("gamma")?,
                delta: node.arg("delta")?,
                mass_threshold,
            }
        }
        PdfKind::ExpPdf => {
            node.label("exp_pdf", "HS3 exp_pdf");
            RooPdfDef::ExpPdf {
                x: node.arg("x")?,
                a1: node.arg("a1")?,
                m: node.nullable_arg("m")?,
                offset: node.flag("offset", false)?,
            }
        }
        PdfKind::PowerLawPdf => {
            node.label("power_law_pdf", "HS3 power_law_pdf");
            RooPdfDef::PowerLawPdf {
                x: node.arg("x")?,
                exponent: node.arg("exponent")?,
                m: node.nullable_arg("m")?,
                offset: node.flag("offset", false)?,
            }
        }
        PdfKind::FastVerticalInterpHistPdf => {
            node.label("fast_vertical_interp_hist", "HS3 fast_vertical_interp_hist");
            RooPdfDef::FastVerticalInterpHistPdf {
                x: node.arg("x")?,
                coefs: node.optional_args("coefs", "c")?.unwrap_or_default(),
                funcs: node.strings("funcs")?,
                smooth_region: node
                    .optional("smooth_region", parse_finite_f64)?
                    .unwrap_or(1.0),
                smooth_algo: node.optional("smooth_algo", parse_i32)?.unwrap_or(1),
                inline_edges: node.floats("edges")?,
                inline_nominal: node.floats("nominal")?,
                inline_morph_diffs: node.float_rows("morph_diffs")?,
                inline_morph_sums: node.float_rows("morph_sums")?,
            }
        }
        PdfKind::VerticalInterpPdf => {
            node.label("vertical_interp", "HS3 vertical_interp");
            RooPdfDef::VerticalInterpPdf {
                funcs: node.required("funcs", parse_string_list)?,
                coefs: node.optional_args("coefs", "c")?.unwrap_or_default(),
                quadratic_region: node
                    .optional("quadratic_region", parse_finite_f64)?
                    .unwrap_or(1.0),
                quadratic_algo: node.optional("quadratic_algo", parse_i32)?.unwrap_or(0),
                pdf_floor: node
                    .optional("pdf_floor", parse_finite_f64)?
                    .unwrap_or(1e-10),
                integral_floor: node
                    .optional("integral_floor", parse_finite_f64)?
                    .unwrap_or(1e-10),
            }
        }
        PdfKind::MultiVarGaussian => {
            node.label("multivar_gaussian", "HS3 multivar_gaussian");
            RooPdfDef::MultiVarGaussian {
                x: node.args("x", "x")?,
                mu: node.args("mu", "mu")?,
                cov: node.optional("cov", parse_matrix)?.unwrap_or_default(),
                precision: node
                    .optional("precision", parse_matrix)?
                    .unwrap_or_default(),
            }
        }
        PdfKind::Unsupported => {
            node.label("unsupported pdf", "HS3 unsupported_dist");
            RooPdfDef::Unsupported {
                class_name: node.nonempty_string("class_name")?,
                servers: node.strings("servers")?,
            }
        }
    })
}

/// The two CMS `ZZ` background shapes of HS3 files, which become a [`RooPdfDef::GenericPdf`].
fn parse_cms_zz_background(node: &mut NodeReader<'_>) -> Result<Option<RooPdfDef>, String> {
    let hs3_type = node.obj.get("type").and_then(JsonValue::as_str);
    let hs3_type = hs3_type.unwrap_or("").to_ascii_lowercase();
    let (allowed_keys, label, formula): (&[&str], _, _) = match hs3_type.as_str() {
        "cms::ggzz_background_dist" => (
            &["name", "type", "m4l", "a1", "a2", "a3"],
            "CMS::ggZZ_background_dist",
            Some("@1 * pow(@0, @2) * exp(-@3 * @0)"),
        ),
        "cms::qqzz_background_dist" => (
            &["name", "type", "m4l", "a1", "a2", "a3", "a4"],
            "CMS::qqZZ_background_dist",
            Some("@1 * pow(@0 + @2, @3) * exp(-@4 * @0)"),
        ),
        _ => (
            &[
                "name",
                "type",
                "expression",
                "formula",
                "dependents",
                "args",
                "parameters",
                "observables",
            ],
            "generic_dist",
            None,
        ),
    };
    let name = node.name;
    check_allowed_keys(node.obj, allowed_keys, format_args!("HS3 {label} '{name}'"))?;
    let Some(formula) = formula else {
        return Ok(None);
    };
    let dependents = allowed_keys[2..]
        .iter()
        .map(|field| node.arg(field))
        .collect::<Result<_, _>>()?;
    Ok(Some(RooPdfDef::GenericPdf {
        formula: formula.to_string(),
        dependents,
    }))
}

/// An HS3 `hist_dist`: its data are the name of a binned dataset or an inline binned object.
fn parse_hs3_hist_pdf(node: &mut NodeReader<'_>) -> Result<RooPdfDef, String> {
    let interpolation_order = node
        .optional("interpolation_order", parse_i32)?
        .unwrap_or(0);
    let (observables, data_hist) = match node.find("data_hist") {
        Some(JsonValue::String(data_hist)) => {
            let observables =
                if let Some(names) = node.optional("observables", parse_string_list)? {
                    names
                } else if let Some(names) = node.optional("axes", parse_hs3_axis_names)? {
                    names
                } else if let Some(x) = node.string("observable")? {
                    vec![x]
                } else if let Some(hist) = node.graph.data_hists.get(data_hist) {
                    hist.observables.clone()
                } else {
                    return Err(node.missing("'observables' / 'axes'"));
                };
            (observables, data_hist.clone())
        }
        Some(JsonValue::Object(inline_hist)) => {
            let hist_name = format!("{}_hist", node.name);
            let hist = parse_hs3_binned_object(&hist_name, inline_hist)?;
            let observables = hist.observables.clone();
            node.graph.data_hists.insert(hist_name.clone(), hist);
            (observables, hist_name)
        }
        _ => return Err(node.missing("'data' (or 'data_hist')")),
    };
    Ok(RooPdfDef::HistPdf {
        observables,
        data_hist,
        interpolation_order,
    })
}

/// Whether an HS3 log-normal without explicit flag has the mean and width of `ln(x)` as parameters.
fn hs3_lognormal_is_standard(obj: &JsonObject) -> bool {
    let hs3_type = obj.get("type").and_then(JsonValue::as_str).unwrap_or("");
    hs3_type.eq_ignore_ascii_case("lognormal_dist")
        || (obj.contains_key("mu")
            && obj.contains_key("sigma")
            && !obj.contains_key("m0")
            && !obj.contains_key("k"))
}

/// HS3 files may leave out an index category; its states are then `labels`, numbered from 0.
fn add_missing_category<'l>(
    graph: &mut RooWorkspaceGraph,
    name: &str,
    labels: impl Iterator<Item = &'l String>,
) {
    if graph.categories.contains_key(name) {
        return;
    }
    let states = labels.cloned().zip(0i32..).collect();
    graph.categories.insert(
        name.to_string(),
        RooCatDef {
            name: name.to_string(),
            states,
            index: 0,
        },
    );
}

// =============================================================================
// Structured field values
// =============================================================================

type TemplatePair = (Vec<f64>, Vec<f64>);

fn parse_template_pairs(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<TemplatePair>, String> {
    parse_each(val, "an array", ctx, |item, ctx| {
        let pair = item
            .as_array()
            .ok_or_else(|| format!("{ctx} must be [down, up]"))?;
        let [down, up] = pair.as_slice() else {
            return Err(format!("{ctx} must have length 2"));
        };
        Ok((
            parse_f64_list(down, format_args!("{ctx}[0]"))?,
            parse_f64_list(up, format_args!("{ctx}[1]"))?,
        ))
    })
}

fn parse_template_pair_rows(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<Vec<TemplatePair>>, String> {
    parse_each(val, "an array", ctx, |pairs, ctx| {
        if !pairs.is_array() {
            return Err(format!("{ctx} must be an array of [down, up] pairs"));
        }
        parse_template_pairs(pairs, ctx)
    })
}

fn parse_u32_rows(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<Vec<u32>>, String> {
    parse_each(val, "an array", ctx, |row, ctx| {
        parse_each(row, "an array", ctx, |item, ctx| {
            let n = parse_usize(item, ctx)?;
            u32::try_from(n).map_err(|_| format!("{ctx}={n} out of u32 range"))
        })
    })
}

/// A count that sizes lists, limited like those of ROOT workspaces.
fn parse_count(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<usize, String> {
    let n = parse_usize(val, ctx)?;
    if n > MAX_MORPH_PARAMS {
        return Err(format!(
            "{ctx}: count {n} exceeds maximum allowed limit {MAX_MORPH_PARAMS}"
        ));
    }
    Ok(n)
}

fn parse_i32_list(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<i32>, String> {
    parse_each(val, "an array of integers", ctx, parse_i32)
}

/// A row-major matrix, given flat or as an array of rows.
fn parse_matrix(val: &JsonValue, ctx: fmt::Arguments<'_>) -> Result<Vec<f64>, String> {
    let items = val
        .as_array()
        .ok_or_else(|| format!("{ctx} must be a flat array or 2D matrix of numbers"))?;
    if items.first().is_some_and(JsonValue::is_array) {
        return Ok(parse_f64_rows(val, ctx)?.concat());
    }
    parse_f64_list(val, ctx)
}

pub(super) fn parse_hs3_axis_names(
    val: &JsonValue,
    ctx: fmt::Arguments<'_>,
) -> Result<Vec<String>, String> {
    parse_each(val, "an array", ctx, |item, ctx| {
        if let Some(name) = item.as_str() {
            Ok(name.to_string())
        } else if let Some(axis) = item.as_object() {
            req_nonempty_string(axis, "name", ctx)
        } else {
            Err(format!("{ctx} must be an axis object or name string"))
        }
    })
}

/// The two values of entry `i` of a `terms` list, given as a pair or under the keys
/// `coeff` / `c` and `second_keys`.
fn term_values<'v>(
    item: &'v JsonValue,
    i: usize,
    pdf: &str,
    second_keys: [&str; 2],
) -> Result<(&'v JsonValue, &'v JsonValue), String> {
    let second = second_keys[0];
    if let Some(pair) = item.as_array() {
        let [coeff, value] = pair.as_slice() else {
            return Err(format!("{pdf}: terms[{i}] must be [coeff, {second}]"));
        };
        return Ok((coeff, value));
    }
    let Some(obj) = item.as_object() else {
        return Err(format!("{pdf}: invalid terms[{i}] entry"));
    };
    check_allowed_keys(
        obj,
        &["coeff", "c", second_keys[0], second_keys[1]],
        format_args!("{pdf}.terms[{i}]"),
    )?;
    let coeff = first_of(obj, &["coeff", "c"])
        .ok_or_else(|| format!("{pdf}: terms[{i}] missing 'coeff' / 'c'"))?;
    let value = first_of(obj, &second_keys)
        .ok_or_else(|| format!("{pdf}: terms[{i}] missing '{second}'"))?;
    Ok((coeff, value))
}

fn parse_sum_exp_terms(
    val: &JsonValue,
    owner: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<Vec<(String, String)>, String> {
    let pdf = format!("sum_exp pdf '{owner}'");
    let items = val
        .as_array()
        .ok_or_else(|| format!("{pdf}: 'terms' must be an array"))?;
    let mut terms = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (coeff, lambda) = term_values(item, i, &pdf, ["lambda", "slope"])?;
        let coeff = resolve_real_ref(coeff, format_args!("{owner}_c{i}"), graph)?;
        let lambda = resolve_real_ref(lambda, format_args!("{owner}_l{i}"), graph)?;
        terms.push((coeff, lambda));
    }
    Ok(terms)
}

fn parse_laurent_terms(
    val: &JsonValue,
    owner: &str,
    graph: &mut RooWorkspaceGraph,
) -> Result<Vec<(String, f64)>, String> {
    let pdf = format!("laurent pdf '{owner}'");
    let items = val
        .as_array()
        .ok_or_else(|| format!("{pdf}: 'terms' must be an array"))?;
    let mut terms = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (coeff, power) = term_values(item, i, &pdf, ["power", "p"])?;
        let coeff = resolve_real_ref(coeff, format_args!("{owner}_c{i}"), graph)?;
        let place = if item.is_array() { "[1]" } else { ".power" };
        let power = parse_finite_f64(power, format_args!("laurent '{owner}'.terms[{i}]{place}"))?;
        terms.push((coeff, power));
    }
    Ok(terms)
}

/// `(pdf, conditional observables)` entries, given as a table or as an array of pairs or tables.
fn parse_conditional_obs(
    val: &JsonValue,
    owner: &str,
) -> Result<Vec<(String, Vec<String>)>, String> {
    let ctx = format!("prod pdf '{owner}'.conditional_obs");
    if let Some(map) = val.as_object() {
        return map
            .iter()
            .map(|(pdf, obs)| {
                let obs = parse_string_list(obs, format_args!("{ctx}.{pdf}"))?;
                Ok((pdf.clone(), obs))
            })
            .collect();
    }
    if !val.is_array() {
        return Err(format!(
            "prod pdf '{owner}': conditional_obs must be a map or array"
        ));
    }
    parse_each(val, "an array", format_args!("{ctx}"), |item, ctx| {
        if let Some(obj) = item.as_object() {
            check_allowed_keys(obj, &["pdf", "observables", "obs"], ctx)?;
            let pdf = req_nonempty_string(obj, "pdf", ctx)?;
            let obs = first_of(obj, &["observables", "obs"])
                .ok_or_else(|| format!("{ctx} missing 'observables'"))?;
            Ok((
                pdf,
                parse_string_list(obs, format_args!("{ctx}.observables"))?,
            ))
        } else if let Some(pair) = item.as_array() {
            let [pdf, obs] = pair.as_slice() else {
                return Err(format!("{ctx} must be [pdf, [obs...]]"));
            };
            let pdf = pdf
                .as_str()
                .ok_or_else(|| format!("{ctx}[0] must be a pdf name"))?;
            Ok((
                pdf.to_string(),
                parse_string_list(obs, format_args!("{ctx}[1]"))?,
            ))
        } else {
            Err(format!("{ctx} has invalid format"))
        }
    })
}

/// `(channel label, pdf)` entries, given as a table or as an array of pairs or tables.
fn parse_channel_pdfs(val: &JsonValue, owner: &str) -> Result<Vec<(String, String)>, String> {
    let sim = format!("simultaneous pdf '{owner}'");
    if let Some(map) = val.as_object() {
        return map
            .iter()
            .map(|(label, pdf)| {
                let pdf = pdf
                    .as_str()
                    .ok_or_else(|| format!("{sim}: channel '{label}' pdf must be a string"))?;
                Ok((label.clone(), pdf.to_string()))
            })
            .collect();
    }
    let items = val
        .as_array()
        .ok_or_else(|| format!("{sim}: channels must be a map or array"))?;
    let mut channels = Vec::with_capacity(items.len());
    let mut seen = HashSet::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let (label, pdf) = if let Some(pair) = item.as_array() {
            if pair.len() != 2 {
                return Err(format!("{sim}: channels[{i}] must be [label, pdf]"));
            }
            let string_at = |k: usize| {
                pair[k]
                    .as_str()
                    .map(str::to_string)
                    .ok_or_else(|| format!("{sim}: channels[{i}][{k}] must be string"))
            };
            (string_at(0)?, string_at(1)?)
        } else if let Some(obj) = item.as_object() {
            let ctx = format_args!("{sim}.channels[{i}]");
            check_allowed_keys(obj, &["channel", "label", "pdf"], ctx)?;
            let label = opt_string(obj, "channel")?
                .or_else(|| opt_string(obj, "label").ok().flatten())
                .ok_or_else(|| format!("{sim}: channels[{i}] missing 'channel' / 'label'"))?;
            (label, req_nonempty_string(obj, "pdf", ctx)?)
        } else {
            return Err(format!("{sim}: invalid channels[{i}] entry"));
        };
        if !seen.insert(label.clone()) {
            return Err(format!("{sim}: duplicate channel '{label}'"));
        }
        channels.push((label, pdf));
    }
    Ok(channels)
}

/// The nuisance parameter of a `sym_log_kappas` / `asym_log_kappas` table entry.
fn kappa_param(obj: &JsonObject, entry: fmt::Arguments<'_>) -> Result<String, String> {
    opt_string(obj, "param")?
        .or_else(|| opt_string(obj, "theta").ok().flatten())
        .ok_or_else(|| format!("{entry} missing 'param'/'theta'"))
}

/// `(parameter, log kappa)` entries, given as pairs or as tables that may hold `kappa` instead.
fn parse_sym_log_kappas(val: &JsonValue, owner: &str) -> Result<Vec<(String, f64)>, String> {
    let norm = format!("process_norm '{owner}'");
    let items = val
        .as_array()
        .ok_or_else(|| format!("{norm}: sym_log_kappas must be an array"))?;
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let field = format!("sym_log_kappas[{i}]");
        if let Some(pair) = item.as_array() {
            let [param, log_kappa] = pair.as_slice() else {
                return Err(format!("{norm}: {field} must be [param, log_kappa]"));
            };
            let param = param
                .as_str()
                .ok_or_else(|| format!("{norm}: {field}[0] must be string"))?;
            let log_kappa = parse_finite_f64(log_kappa, format_args!("{norm}.{field}[1]"))?;
            out.push((param.to_string(), log_kappa));
        } else if let Some(obj) = item.as_object() {
            check_allowed_keys(
                obj,
                &["param", "theta", "log_kappa", "kappa"],
                format_args!("{norm}.{field}"),
            )?;
            let param = kappa_param(obj, format_args!("{norm}: {field}"))?;
            let log_kappa = if let Some(v) = obj.get("log_kappa") {
                parse_finite_f64(v, format_args!("{norm}.{field}.log_kappa"))?
            } else if let Some(v) = obj.get("kappa") {
                let kappa = parse_finite_f64(v, format_args!("{norm}.{field}.kappa"))?;
                if kappa <= 0.0 {
                    return Err(format!("{norm}: kappa must be > 0 (got {kappa})"));
                }
                kappa.ln()
            } else {
                return Err(format!("{norm}: {field} missing 'log_kappa' or 'kappa'"));
            };
            out.push((param, log_kappa));
        } else {
            return Err(format!("{norm}: invalid {field} entry"));
        }
    }
    Ok(out)
}

/// `(parameter, log kappa low, log kappa high)` entries, given as triples or as tables that may
/// hold the kappas instead.
fn parse_asym_log_kappas(val: &JsonValue, owner: &str) -> Result<Vec<(String, f64, f64)>, String> {
    let norm = format!("process_norm '{owner}'");
    let items = val
        .as_array()
        .ok_or_else(|| format!("{norm}: asym_log_kappas must be an array"))?;
    let mut out = Vec::with_capacity(items.len());
    for (i, item) in items.iter().enumerate() {
        let field = format!("asym_log_kappas[{i}]");
        if let Some(triple) = item.as_array() {
            let [param, low, high] = triple.as_slice() else {
                return Err(format!(
                    "{norm}: {field} must be [param, log_kappa_low, log_kappa_high]"
                ));
            };
            let param = param
                .as_str()
                .ok_or_else(|| format!("{norm}: {field}[0] must be string"))?;
            let low = parse_finite_f64(low, format_args!("{norm}.{field}[1]"))?;
            let high = parse_finite_f64(high, format_args!("{norm}.{field}[2]"))?;
            out.push((param.to_string(), low, high));
        } else if let Some(obj) = item.as_object() {
            check_allowed_keys(
                obj,
                &[
                    "param",
                    "theta",
                    "log_kappa_low",
                    "log_kappa_high",
                    "kappa_low",
                    "kappa_high",
                ],
                format_args!("{norm}.{field}"),
            )?;
            let param = kappa_param(obj, format_args!("{norm}: {field}"))?;
            // Both ends of a range, or `None` unless both keys are present.
            let range = |low_key: &str, high_key: &str| -> Result<Option<(f64, f64)>, String> {
                let (Some(low), Some(high)) = (obj.get(low_key), obj.get(high_key)) else {
                    return Ok(None);
                };
                let low = parse_finite_f64(low, format_args!("{norm}.{low_key}"))?;
                let high = parse_finite_f64(high, format_args!("{norm}.{high_key}"))?;
                Ok(Some((low, high)))
            };
            let (low, high) = if let Some(log_kappas) = range("log_kappa_low", "log_kappa_high")? {
                log_kappas
            } else if let Some((low, high)) = range("kappa_low", "kappa_high")? {
                if low <= 0.0 || high <= 0.0 {
                    return Err(format!("{norm}: kappa_low and kappa_high must be > 0"));
                }
                (low.ln(), high.ln())
            } else {
                return Err(format!(
                    "{norm}: {field} missing log_kappa_low/high or kappa_low/high"
                ));
            };
            out.push((param, low, high));
        } else {
            return Err(format!("{norm}: invalid {field} entry"));
        }
    }
    Ok(out)
}
