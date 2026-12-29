//! Parameters and functions of the workspace as expressions of the model parameters.

use std::collections::{HashMap, HashSet};

use super::expr::{rewrite_roofit_formula, LoweredExpr};
use super::{CompileOptions, CompiledDiscreteSlot};
use crate::formula::{self, CmpOp, Expr, LogicOp};
use crate::parametric::ParametricModel;
use crate::pdfs::{HistInterpolation, HistPdf, ParamRef, Spline1DCurve};
use crate::workspace::graph::{
    RooCatDef, RooFuncDef, RooModelConfigDef, RooVarDef, RooWorkspaceGraph,
};

/// Beyond this a range is RooFit's "no limit" (`±1e30`).
pub(super) const UNBOUNDED_SENTINEL: f64 = 1e29;

/// Largest histogram that is written out as a formula.
const MAX_SCALAR_HIST_BINS: usize = 128;

/// The model under construction and what goes with it.
#[derive(Default)]
pub(super) struct Build {
    pub(super) model: ParametricModel,
    pub(super) discrete_slots: Vec<CompiledDiscreteSlot>,
    pub(super) warnings: Vec<String>,
    /// Parameters that the workspace or the card declares constant.
    pub(super) originally_constant: HashSet<usize>,
}

/// The observables of the channel that is being compiled, with their ranges.
#[derive(Debug, Clone, Default)]
pub(super) struct ChannelObservables {
    pub(super) names: Vec<String>,
    pub(super) bounds: Vec<(f64, f64)>,
    /// Number of bins that the workspace declares, 0 without a binning.
    pub(super) n_bins: Vec<usize>,
}

impl ChannelObservables {
    pub(super) fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().rposition(|known| known == name)
    }
}

/// Names with a special meaning in the workspace.
#[derive(Debug, Clone, Default)]
pub(super) struct DeclaredNames {
    pub(super) pois: Vec<String>,
    pub(super) nuisances: HashSet<String>,
    pub(super) global_observables: HashSet<String>,
    /// Everything that is an observable somewhere: what depends on it can differ by channel.
    pub(super) observables: HashSet<String>,
}

impl DeclaredNames {
    pub(super) fn new(
        graph: &RooWorkspaceGraph,
        vars: &HashMap<String, RooVarDef>,
        mc: Option<&RooModelConfigDef>,
        opts: &CompileOptions,
    ) -> Self {
        let named_sets = |names: [&str; 2]| {
            let sets = names.into_iter().filter_map(|name| graph.named_set(name));
            sets.flatten().cloned().collect::<Vec<_>>()
        };
        let mut declared = Self {
            pois: mc.map(|m| m.pois.clone()).unwrap_or_default(),
            nuisances: HashSet::from_iter(named_sets(["nuisances", "ModelConfig_NuisParams"])),
            global_observables: HashSet::from_iter(named_sets([
                "globalObservables",
                "ModelConfig_GlobalObservables",
            ])),
            observables: HashSet::from_iter(named_sets(["observables", "ModelConfig_Observables"])),
        };
        if let Some(m) = mc {
            declared.nuisances.extend(m.nuisances.iter().cloned());
            declared
                .global_observables
                .extend(m.global_observables.iter().cloned());
            declared.observables.extend(m.observables.iter().cloned());
        }
        if let Some(pois) = &opts.pois {
            declared.pois = pois.clone();
        } else if declared.pois.is_empty() && vars.contains_key("r") {
            declared.pois = vec!["r".to_string()];
        }
        // CMS Combine's convention: the constant `<nuis>_In` belongs to the nuisance `<nuis>`.
        for name in vars
            .iter()
            .filter_map(|(name, v)| v.constant.then_some(name))
        {
            let nuisance = name.strip_suffix("_In");
            if let Some(nuisance) = nuisance.filter(|n| vars.contains_key(*n)) {
                declared.global_observables.insert(name.clone());
                declared.nuisances.insert(nuisance.to_string());
            }
        }
        declared.add_data_observables(graph);
        declared
    }

    /// Declare the observables of all data of the workspace.
    pub(super) fn add_data_observables(&mut self, graph: &RooWorkspaceGraph) {
        let datasets = graph.datasets.values().flat_map(|ds| &ds.observables);
        let histograms = graph.data_hists.values().flat_map(|dh| &dh.observables);
        self.observables.extend(datasets.chain(histograms).cloned());
    }
}

/// Lowers the nodes of one workspace into the model of `build`.
pub(super) struct LowerCtx<'a> {
    pub(super) graph: &'a RooWorkspaceGraph,
    pub(super) vars: &'a HashMap<String, RooVarDef>,
    pub(super) cats: &'a HashMap<String, RooCatDef>,
    pub(super) build: &'a mut Build,
    pub(super) declared: DeclaredNames,
    /// Empty outside of channels.
    pub(super) obs: ChannelObservables,
    /// Constraints that are in the model already: PDFs can share them.
    pub(super) extracted_constraints: HashSet<String>,
    /// PDFs that are being lowered, from the outside in.
    pub(super) open_pdfs: Vec<String>,
    open_functions: Vec<String>,
    /// Functions of parameters only, which are the same in every channel (`WS-20`).
    lowered_functions: HashMap<String, LoweredExpr>,
    /// Whether an observable came up since this was last cleared.
    saw_observable: bool,
    /// Functions that are known to be no binned templates.
    pub(super) not_binned: HashSet<String>,
    /// Whether the data of the channel have bins.
    pub(super) is_binned: bool,
}

/// Maximum nesting depth for parameter functions (1000) and PDFs/templates (500).
/// Large graphs compile on a dedicated 16 MiB scoped stack so even 2 MiB worker threads never
/// overflow during lowering.
const MAX_NESTED_FUNCTIONS: usize = 1000;
pub(super) const MAX_NESTED_SHAPES: usize = 500;

/// Fail if `name` is already in `open` (a cycle) or if nesting depth reaches `most`.
pub(super) fn check_acyclic(
    open: &[String],
    name: &str,
    what: &str,
    most: usize,
) -> Result<(), String> {
    if open.iter().any(|node| node == name) {
        let chain = open.join(" -> ");
        return Err(format!("cyclic {what} detected: {chain} -> {name}"));
    }
    if open.len() >= most {
        return Err(format!(
            "{what} '{name}' is nested more than {most} levels deep"
        ));
    }
    Ok(())
}

pub(super) fn hist_interpolation(order: usize) -> HistInterpolation {
    match order {
        0 => HistInterpolation::PiecewiseConstant,
        1 => HistInterpolation::Linear,
        order => HistInterpolation::Polynomial(order),
    }
}

/// Contents of the bins of a histogram that stores densities.
pub(super) fn bin_contents(densities: &[f64], edges: &[f64]) -> Vec<f64> {
    let widths = edges.windows(2).map(|bin| bin[1] - bin[0]);
    densities.iter().zip(widths).map(|(d, w)| d * w).collect()
}

impl<'a> LowerCtx<'a> {
    pub(super) fn new(
        graph: &'a RooWorkspaceGraph,
        vars: &'a HashMap<String, RooVarDef>,
        cats: &'a HashMap<String, RooCatDef>,
        build: &'a mut Build,
        declared: DeclaredNames,
        obs: ChannelObservables,
    ) -> Self {
        Self {
            graph,
            vars,
            cats,
            build,
            declared,
            obs,
            extracted_constraints: HashSet::new(),
            open_pdfs: Vec::new(),
            open_functions: Vec::new(),
            lowered_functions: HashMap::new(),
            saw_observable: false,
            not_binned: HashSet::new(),
            is_binned: false,
        }
    }

    /// Index of the observable `x` of the PDF or function `owner`.
    pub(super) fn observable(&self, owner: &str, x: &str) -> Result<usize, String> {
        self.obs.index(x).ok_or_else(|| {
            format!(
                "PDF '{owner}' observable '{x}' is not present in channel observables {:?}",
                self.obs.names
            )
        })
    }

    pub(super) fn is_poi_name(&self, name: &str) -> bool {
        self.declared.pois.iter().any(|p| p == name)
    }

    /// Whether formulas can use `name` without listing it.
    pub(super) fn is_known_symbol(&self, name: &str) -> bool {
        self.vars.contains_key(name)
            || self.graph.functions.contains_key(name)
            || self.graph.formulas.contains_key(name)
    }

    /// The parameter `name` of the model, added with the value and range of the workspace.
    pub(super) fn ensure_param(&mut self, name: &str) -> Result<usize, String> {
        if let Some(index) = self.build.model.index(name) {
            return Ok(index);
        }
        let var = self.vars.get(name).ok_or_else(|| {
            format!(
                "parameter '{name}' not found in workspace '{}'",
                self.graph.name
            )
        })?;
        let lo = if var.min.is_finite() && var.min > -UNBOUNDED_SENTINEL {
            var.min
        } else {
            f64::NEG_INFINITY
        };
        let hi = if var.max.is_finite() && var.max < UNBOUNDED_SENTINEL {
            var.max
        } else {
            f64::INFINITY
        };
        let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
        let wanted = if var.value.is_finite() {
            var.value
        } else {
            0.0
        };
        let value = wanted.clamp(lo, hi);
        if var.value.is_finite() && (value - wanted).abs() > 1e-12 {
            self.build.warnings.push(format!(
                "variable '{}' initial value {} clamped to bounds [{lo}, {hi}] -> {value}",
                var.name, var.value
            ));
        }
        let index = self.build.model.add_param(name, value, (lo, hi))?;
        if var.constant && !self.is_poi_name(name) {
            self.build.originally_constant.insert(index);
            self.build.model.constant.push(index);
        }
        Ok(index)
    }

    /// Value of a constant: a variable, a function of variables or a number.
    pub(super) fn const_value(&self, name: &str) -> Result<f64, String> {
        self.const_value_below(name, &mut Vec::new(), &mut HashMap::new())
    }

    /// `known` are the functions that were evaluated already.
    fn const_value_below(
        &self,
        name: &str,
        open: &mut Vec<String>,
        known: &mut HashMap<String, f64>,
    ) -> Result<f64, String> {
        check_acyclic(open, name, "constant reference", MAX_NESTED_FUNCTIONS)?;
        if let Some(value) = known.get(name) {
            return Ok(*value);
        }
        if let Some(var) = self.vars.get(name) {
            return Ok(var.value);
        }
        let Some(def) = self.graph.func(name) else {
            return name.trim().parse().map_err(|_| {
                format!(
                    "cannot resolve constant '{name}' in workspace '{}'",
                    self.graph.name
                )
            });
        };
        open.push(name.to_string());
        let mut values = |names: &[&String]| -> Result<Vec<f64>, String> {
            names
                .iter()
                .map(|name| self.const_value_below(name, open, known))
                .collect()
        };
        let value = match def {
            RooFuncDef::Const(value) => *value,
            RooFuncDef::Product(items) => {
                let factors = values(&items.iter().collect::<Vec<_>>())?;
                factors.iter().fold(1.0, |product, v| product * v)
            }
            RooFuncDef::Addition(items) => {
                let terms = values(&items.iter().collect::<Vec<_>>())?;
                terms.iter().fold(0.0, |sum, v| sum + v)
            }
            RooFuncDef::LinearVar { var, slope, offset } => {
                let values = values(&[var, slope, offset])?;
                values[1] * values[0] + values[2]
            }
            RooFuncDef::Formula {
                expression,
                dependents,
            } => {
                let mut names = dependents.clone();
                let rewritten = rewrite_roofit_formula(expression, &mut names, |name| {
                    self.is_known_symbol(name)
                })?;
                let expr = formula::parse(&rewritten)?;
                expr.check()?;
                expr.eval_value(&values(&names.iter().collect::<Vec<_>>())?)
            }
            RooFuncDef::Spline1D {
                x,
                xs,
                ys,
                interp_type,
            } => {
                let x = values(&[x])?[0];
                Spline1DCurve::new(xs, ys, interp_type)?.eval(x)
            }
            RooFuncDef::Unsupported { class_name, .. } => {
                return Err(format!(
                    "unsupported RooFit function '{name}' of C++ class '{class_name}'"
                ));
            }
            _ => {
                return Err(format!(
                    "expected constant value for '{name}', got non-constant function"
                ));
            }
        };
        open.pop();
        known.insert(name.to_string(), value);
        Ok(value)
    }

    /// The observable, variable, function or number `name` as an expression.
    pub(super) fn expr(&mut self, name: &str) -> Result<LoweredExpr, String> {
        if let Some(index) = self.obs.index(name) {
            self.saw_observable = true;
            return Ok(ParamRef::Obs(index).into());
        }
        check_acyclic(
            &self.open_functions,
            name,
            "function/formula reference",
            MAX_NESTED_FUNCTIONS,
        )?;
        if let Some(var) = self.vars.get(name) {
            self.saw_observable |= self.declared.observables.contains(name);
            if var.constant && !self.is_poi_name(name) {
                return Ok(LoweredExpr::constant(var.value));
            }
            return Ok(LoweredExpr::param(self.ensure_param(name)?));
        }
        if let Some(lowered) = self.lowered_functions.get(name) {
            return Ok(lowered.clone());
        }
        let graph = self.graph;
        if !graph.functions.contains_key(name) && !graph.formulas.contains_key(name) {
            return name.trim().parse().map(LoweredExpr::constant).map_err(|_| {
                format!(
                    "unresolved variable or function '{name}' in workspace '{}'",
                    graph.name
                )
            });
        }

        let saw_observable = std::mem::take(&mut self.saw_observable);
        self.open_functions.push(name.to_string());
        let lowered = if let Some(def) = graph.func(name) {
            self.lower_function(name, def)?
        } else {
            let def = &graph.formulas[name];
            self.lower_formula(name, &def.expression, &def.dependents)?
        };
        self.open_functions.pop();
        if !self.saw_observable {
            self.lowered_functions
                .insert(name.to_string(), lowered.clone());
        }
        self.saw_observable |= saw_observable;
        Ok(lowered)
    }

    pub(super) fn exprs(&mut self, names: &[String]) -> Result<Vec<LoweredExpr>, String> {
        names.iter().map(|name| self.expr(name)).collect()
    }

    /// [`Self::expr`] as a parameter reference.
    pub(super) fn real(&mut self, name: &str) -> Result<ParamRef, String> {
        Ok(self.expr(name)?.into_param_ref())
    }

    pub(super) fn reals(&mut self, names: &[String]) -> Result<Vec<ParamRef>, String> {
        names.iter().map(|name| self.real(name)).collect()
    }

    fn lower_function(&mut self, name: &str, def: &RooFuncDef) -> Result<LoweredExpr, String> {
        Ok(match def {
            RooFuncDef::Const(value) => LoweredExpr::constant(*value),
            RooFuncDef::Formula {
                expression,
                dependents,
            } => self.lower_formula(name, expression, dependents)?,
            RooFuncDef::Product(factors) => LoweredExpr::product(self.exprs(factors)?),
            RooFuncDef::Addition(terms) => LoweredExpr::sum(self.exprs(terms)?),
            RooFuncDef::LinearVar { var, slope, offset } => {
                let (var, slope) = (self.expr(var)?, self.expr(slope)?);
                slope * var + self.expr(offset)?
            }
            RooFuncDef::RecursiveFraction(items) => {
                // items[0] * prod_{j >= 1} (1 - items[j])
                let mut factors = self.exprs(items)?;
                for factor in factors.iter_mut().skip(1) {
                    *factor = LoweredExpr::constant(1.0) - factor.clone();
                }
                LoweredExpr::product(factors)
            }
            RooFuncDef::ProcessNormalization {
                nominal,
                sym_log_kappas,
                asym_log_kappas,
                other_factors,
            } => {
                let mut exponents = Vec::new();
                for (theta, log_kappa) in sym_log_kappas.iter().filter(|(_, k)| *k != 0.0) {
                    exponents.push(LoweredExpr::constant(*log_kappa) * self.expr(theta)?);
                }
                // stored are ln(kappa_down) and ln(kappa_up)
                for (theta, log_down, log_up) in asym_log_kappas {
                    let log_lo = LoweredExpr::constant(-*log_down);
                    let log_hi = LoweredExpr::constant(*log_up);
                    let theta = self.expr(theta)?;
                    exponents.push(LoweredExpr::asym_log_kappa(theta, log_lo, log_hi));
                }
                let mut factors = vec![LoweredExpr::constant(*nominal)];
                if !exponents.is_empty() {
                    factors.push(LoweredExpr::sum(exponents).exp());
                }
                factors.extend(self.exprs(other_factors)?);
                LoweredExpr::product(factors)
            }
            RooFuncDef::AsymPow {
                kappa_low,
                kappa_high,
                theta,
            } => {
                let theta = self.expr(theta)?;
                let log_lo = -self.expr(kappa_low)?.ln();
                let log_hi = self.expr(kappa_high)?.ln();
                LoweredExpr::asym_log_kappa(theta, log_lo, log_hi).exp()
            }
            RooFuncDef::Spline1D {
                x,
                xs,
                ys,
                interp_type,
            } => {
                let curve = Spline1DCurve::new(xs, ys, interp_type)
                    .map_err(|e| format!("RooSpline1D '{name}': {e}"))?;
                spline_at(curve, self.real(x)?)
            }
            RooFuncDef::HistFunc {
                observables,
                data_hist,
                interpolation_order,
                ..
            } => {
                let (x, order) = hist_func_axis(name, observables, *interpolation_order, "scalar")?;
                self.lower_scalar_hist_func(name, x, data_hist, order)?
            }
            RooFuncDef::CmsHistFunc { .. }
            | RooFuncDef::CmsHistFuncWrapper { .. }
            | RooFuncDef::CmsHistErrorPropagator { .. }
            | RooFuncDef::CmsHistSum { .. }
            | RooFuncDef::CmsHistHorizontalMorph { .. } => {
                return Err(format!(
                    "binned template function '{name}' must be used inside a RooRealSumPdf"
                ));
            }
            RooFuncDef::Unsupported {
                class_name,
                servers,
            } => {
                return Err(format!(
                    "unsupported RooFit function '{name}' of C++ class '{class_name}' (servers: {servers:?})"
                ));
            }
        })
    }

    fn lower_formula(
        &mut self,
        name: &str,
        expression: &str,
        dependents: &[String],
    ) -> Result<LoweredExpr, String> {
        let mut names = dependents.to_vec();
        let rewritten = self
            .rewrite_formula(expression, &mut names)
            .map_err(|e| format!("formula '{name}': {e}"))?;
        let parsed = formula::parse(&rewritten)
            .map_err(|e| format!("formula '{name}' ('{expression}' -> '{rewritten}'): {e}"))?;
        parsed
            .check()
            .map_err(|e| format!("formula '{name}' ('{expression}'): {e}"))?;
        if let Some(highest) = parsed.max_arg().filter(|k| *k >= names.len()) {
            return Err(format!(
                "formula '{name}' references @{highest} but only {} dependents exist ({names:?})",
                names.len()
            ));
        }
        Ok(LoweredExpr::compose(parsed, self.exprs(&names)?))
    }

    /// [`rewrite_roofit_formula`] with the names of this workspace and channel.
    pub(super) fn rewrite_formula(
        &self,
        expression: &str,
        dependents: &mut Vec<String>,
    ) -> Result<String, String> {
        rewrite_roofit_formula(expression, dependents, |name| {
            self.is_known_symbol(name) || self.obs.index(name).is_some()
        })
    }

    /// A `RooHistFunc` of a parameter or observable, one that is not summed over its bins.
    fn lower_scalar_hist_func(
        &mut self,
        name: &str,
        x: &str,
        data_hist: &str,
        order: usize,
    ) -> Result<LoweredExpr, String> {
        let (edges, weights) = self.hist_func_bins(name, data_hist)?;
        if weights.is_empty() || edges.len() != weights.len() + 1 {
            return Err(format!(
                "RooHistFunc '{name}' has inconsistent bin_edges ({}) / weights ({})",
                edges.len(),
                weights.len()
            ));
        }
        let x = self.expr(x)?;
        if order == 0 {
            if weights.len() > MAX_SCALAR_HIST_BINS && !matches!(x.expr, Expr::Number(_)) {
                return Err(format!(
                    "scalar RooHistFunc '{name}' has {} bins (> {MAX_SCALAR_HIST_BINS}); wrap large histograms inside RooRealSumPdf or RooHistPdf",
                    weights.len()
                ));
            }
            return Ok(LoweredExpr::compose(bin_lookup(edges, weights), [x]));
        }
        if let Expr::Number(x) = x.expr {
            let interpolated = HistPdf {
                obs_idx: 0,
                bin_edges: edges.to_vec(),
                bin_contents: bin_contents(weights, edges),
                interpolation: hist_interpolation(order),
            };
            return Ok(LoweredExpr::constant(interpolated.eval_unnorm_scalar(x)));
        }
        let centers: Vec<f64> = edges.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
        let algorithm = if order == 1 { "LINEAR" } else { "CSPLINE" };
        let curve = Spline1DCurve::new(&centers, weights, algorithm)
            .map_err(|e| format!("RooHistFunc '{name}': {e}"))?;
        Ok(spline_at(curve, x.into_param_ref()))
    }

    /// Bin edges and contents of the histogram of the `RooHistFunc` called `name`.
    pub(super) fn hist_func_bins(
        &self,
        name: &str,
        data_hist: &str,
    ) -> Result<(&'a [f64], &'a [f64]), String> {
        let hist = self.graph.datahist(data_hist).ok_or_else(|| {
            format!("RooHistFunc '{name}' references missing RooDataHist '{data_hist}'")
        })?;
        let edges = hist.bin_edges.first().ok_or_else(|| {
            format!("RooHistFunc '{name}' RooDataHist '{data_hist}' has no bin edges")
        })?;
        Ok((edges, &hist.weights))
    }
}

/// The variable and the interpolation order of a `RooHistFunc`.
pub(super) fn hist_func_axis<'n>(
    name: &str,
    observables: &'n [String],
    order: i32,
    kind: &str,
) -> Result<(&'n str, usize), String> {
    let order = usize::try_from(order).map_err(|_| {
        format!("RooHistFunc '{name}' has invalid negative interpolation_order={order}")
    })?;
    match observables {
        [x] => Ok((x, order)),
        _ => Err(format!(
            "RooHistFunc '{name}' has {} observables; only 1D {kind} HistFunc is supported",
            observables.len()
        )),
    }
}

fn spline_at(curve: Spline1DCurve, x: ParamRef) -> LoweredExpr {
    match x {
        ParamRef::Const(x) => LoweredExpr::constant(curve.eval(x)),
        x => ParamRef::Spline1D(Box::new(curve), Box::new(x)).into(),
    }
}

/// The content of the bin that `@0` is in, 0 outside of the histogram.
fn bin_lookup(edges: &[f64], weights: &[f64]) -> Expr {
    let is_inside = Expr::Logic(
        LogicOp::And,
        Box::new(compare_with_edge(CmpOp::Ge, edges[0])),
        Box::new(compare_with_edge(CmpOp::Le, edges[weights.len()])),
    );
    Expr::Ternary(
        Box::new(is_inside),
        Box::new(bin_search(edges, weights)),
        Box::new(Expr::Number(0.0)),
    )
}

fn bin_search(edges: &[f64], weights: &[f64]) -> Expr {
    if let [content] = weights {
        return Expr::Number(*content);
    }
    let middle = weights.len() / 2;
    Expr::Ternary(
        Box::new(compare_with_edge(CmpOp::Lt, edges[middle])),
        Box::new(bin_search(&edges[..middle], &weights[..middle])),
        Box::new(bin_search(&edges[middle..], &weights[middle..])),
    )
}

fn compare_with_edge(op: CmpOp, edge: f64) -> Expr {
    Expr::Compare(op, Box::new(Expr::Arg(0)), Box::new(Expr::Number(edge)))
}
