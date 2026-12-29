//! What every physics model does around its own scaling rules: reading `--PO` options, declaring
//! parameters and POIs, registering scaling expressions, visiting the cells and writing the summary.

use std::collections::HashMap;
use std::fmt;

use regex::Regex;

use crate::formula::Expr;
use crate::model::{Model, YieldScale};
use crate::physics_model::{
    compile_named_expr_with_ast, count_cell_scales, ensure_constrained_nuisance, ensure_parameter,
    expr_to_yield_scale, freeze_unused_params, parse_range_pair, zero_yield_scale,
    PhysicsModelSummary,
};

/// Split a physics option at its first `=`: `rRange=0,5` is `("rRange", Some("0,5"))` and a bare `verbose` is
/// `("verbose", None)`.
pub(super) fn split_option(po: &str) -> (&str, Option<&str>) {
    match po.split_once('=') {
        Some((key, value)) => (key, Some(value)),
        None => (po, None),
    }
}

/// The non-empty, trimmed entries of a list such as `modes=hgg, hzz`.
pub(super) fn split_list(list: &str, separator: char) -> impl Iterator<Item = &str> {
    list.split(separator)
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
}

/// [`split_list`] at commas, as owned names.
pub(super) fn name_list(list: &str) -> Vec<String> {
    split_list(list, ',').map(str::to_string).collect()
}

/// The value of an on/off option: `1/true/yes`, `0/false/no`, or on when the option stands without a value.
pub(super) fn parse_flag(po: &str, value: Option<&str>) -> Result<bool, String> {
    match value {
        None | Some("1" | "true" | "True" | "yes" | "Yes") => Ok(true),
        Some("0" | "false" | "False" | "no" | "No") => Ok(false),
        Some(_) => Err(format!(
            "invalid boolean option '{po}' (expected 0|1|true|false|yes|no)"
        )),
    }
}

/// A regular expression that has to match a whole name.
pub(super) fn full_match(pattern: &str) -> Result<Regex, regex::Error> {
    Regex::new(&format!("^(?:{pattern})$"))
}

/// One cell (bin and process) as the scaling rules see it; displayed as `channel/process`.
pub(super) struct Cell {
    pub index: usize,
    pub bin: String,
    pub channel: String,
    pub process: String,
    pub is_signal: bool,
}

impl Cell {
    pub fn of(model: &Model, index: usize) -> Self {
        let (bin, process) = model.cells[index].clone();
        Self {
            index,
            bin,
            channel: model.channel_of[model.cell_bin[index]].clone(),
            process,
            is_signal: model.is_signal[index],
        }
    }
}

impl fmt::Display for Cell {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.channel, self.process)
    }
}

/// A physics model being applied: the datacard's model, and what its [`PhysicsModelSummary`] will report.
pub(super) struct ModelBuilder<'a> {
    pub model: &'a mut Model,
    /// The physics model's name, in messages and in the summary.
    pub label: String,
    /// `--PO verbose`: note what every cell is scaled by.
    pub verbose: bool,
    /// The range of a floating `MH` (`--PO higgsMassRange=lo,hi`).
    pub mass_range: Option<(f64, f64)>,
    pub pois: Vec<usize>,
    pub notes: Vec<String>,
    /// Parameters [`Self::finish`] holds constant if nothing depends on them any more: the POIs the model had
    /// before (the default `r`) and any auxiliary parameter a physics model adds here.
    pub freeze_if_unused: Vec<usize>,
    added_params: Vec<String>,
    yield_exprs_before: usize,
    formula_constraints_before: usize,
}

impl<'a> ModelBuilder<'a> {
    pub fn new(model: &'a mut Model, label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            verbose: false,
            mass_range: None,
            pois: Vec::new(),
            notes: Vec::new(),
            freeze_if_unused: model.pois.clone(),
            added_params: Vec::new(),
            yield_exprs_before: model.yield_exprs.len(),
            formula_constraints_before: model.formula_constraints.len(),
            model,
        }
    }

    // ---- options ----

    /// Read an option every Higgs model has (`verbose`, `higgsMassRange=lo,hi`); any other is unknown.
    pub fn common_option(&mut self, po: &str) -> Result<(), String> {
        match split_option(po) {
            ("verbose", None) => self.verbose = true,
            ("higgsMassRange", Some(v)) => self.mass_range = Some(parse_range_pair(v)?),
            _ => return Err(self.unknown_option(po)),
        }
        Ok(())
    }

    /// [`parse_flag`] with the model's name in the error.
    pub fn flag(&self, po: &str, value: Option<&str>) -> Result<bool, String> {
        parse_flag(po, value).map_err(|e| format!("{}: {e}", self.label))
    }

    pub fn unknown_option(&self, po: &str) -> String {
        format!("{}: unknown physics option '{po}'", self.label)
    }

    // ---- notes ----

    /// Note what `--PO verbose` asks for.
    pub fn trace(&mut self, note: impl FnOnce() -> String) {
        if self.verbose {
            self.notes.push(note());
        }
    }

    /// Note `warning` (and `echo` it on stderr) unless it is noted already.
    pub fn warn_once(&mut self, warning: String, echo: bool) {
        if self.notes.contains(&warning) {
            return;
        }
        if echo {
            eprintln!("{warning}");
        }
        self.notes.push(warning);
    }

    // ---- parameters ----

    /// Create parameter `name`, or set the existing one's value and range if `update`, and return its index.
    pub fn param(
        &mut self,
        name: &str,
        initial: f64,
        bounds: (f64, f64),
        constant: bool,
        update: bool,
    ) -> Result<usize, String> {
        let (idx, added) = ensure_parameter(self.model, name, initial, bounds, constant, update)?;
        if added {
            self.added_params.push(name.to_string());
        }
        Ok(idx)
    }

    /// A floating parameter that is no POI by itself.
    pub fn floating(
        &mut self,
        name: &str,
        initial: f64,
        bounds: (f64, f64),
    ) -> Result<usize, String> {
        self.param(name, initial, bounds, false, true)
    }

    /// A POI, declared at its first use: later calls with the same name return the same parameter.
    pub fn poi(&mut self, name: &str, initial: f64, bounds: (f64, f64)) -> Result<usize, String> {
        let declared = self.pois.iter().find(|&&k| self.model.names[k] == name);
        if let Some(&idx) = declared {
            return Ok(idx);
        }
        let idx = self.floating(name, initial, bounds)?;
        self.pois.push(idx);
        Ok(idx)
    }

    /// A nuisance parameter with a unit-Gaussian constraint, unless the datacard constrains it already.
    pub fn unit_gaussian(&mut self, name: &str) -> Result<(), String> {
        let (_, added) = ensure_constrained_nuisance(self.model, name, 0.0, (-7.0, 7.0), 0.0, 1.0)?;
        if added {
            self.added_params.push(name.to_string());
        }
        Ok(())
    }

    /// The parameters the user names as POIs (`--PO pois=a,b`).
    pub fn known_pois(&self, names: &[String]) -> Result<Vec<usize>, String> {
        names
            .iter()
            .map(|name| {
                self.model
                    .index(name)
                    .ok_or_else(|| format!("{}: unknown POI '{name}'", self.label))
            })
            .collect()
    }

    /// Declare `MH` as a POI starting at `reference` if `higgsMassRange=` asks for it.
    pub fn mass_poi(&mut self, reference: f64) -> Result<Option<usize>, String> {
        let Some(range) = self.mass_range else {
            return Ok(None);
        };
        let mh = self.floating("MH", reference, range)?;
        self.pois.push(mh);
        Ok(Some(mh))
    }

    /// [`Self::mass_poi`] for a model whose yields do not depend on `MH`, with the warning that says so.
    pub fn unused_mass_poi(&mut self, reference: f64) -> Result<(), String> {
        self.mass_poi(reference)?;
        self.warn_if_dead_mh();
        Ok(())
    }

    /// Emit a clear warning (in both `notes` and `stderr`) when `higgsMassRange=` requests `MH` as a
    /// floating POI while no active cell yield, formula, or constraint depends on `MH` (`REV-PHYS-05`).
    pub fn warn_if_dead_mh(&mut self) {
        let (Some((lo, hi)), Some(mh)) = (self.mass_range, self.model.index("MH")) else {
            return;
        };
        let model = &*self.model;
        let used_in_scale = model.cell_yield_scale.iter().any(|s| match *s {
            YieldScale::Param(k) => k == mh,
            YieldScale::Expr(e) => model.yield_exprs[e].args.contains(&mh),
            YieldScale::One => false,
        });
        let used_in_rate_param = model
            .cell_rate_params
            .iter()
            .any(|js| js.iter().any(|&j| model.n_lnn + j == mh));
        let used_in_formula = model
            .formulas
            .iter()
            .any(|f| !f.cells.is_empty() && f.args.contains(&mh));
        let constrained = model.constraints.iter().any(|c| c.index == mh)
            || model
                .formula_constraints
                .iter()
                .any(|fc| fc.args.contains(&mh));
        if used_in_scale || used_in_rate_param || used_in_formula || constrained {
            return;
        }
        let msg = format!(
            "{}: floating POI 'MH' in [{lo}, {hi}] has no yield or BR dependence \
             (dNLL/dMH == 0 identically; built-in SM Higgs tables are evaluated at fixed mass); \
             fits will report a flat interval over [{lo}, {hi}]",
            self.label
        );
        eprintln!("warning: {msg}");
        self.notes.push(format!("WARNING: {msg}"));
    }

    // ---- scaling expressions ----

    /// The scaling by `formula`, an expression in the model's parameter names, registered as `name`.
    pub fn scale(&mut self, name: impl Into<String>, formula: &str) -> Result<YieldScale, String> {
        self.scale_with(name, formula, &HashMap::new(), &HashMap::new())
    }

    /// [`Self::scale`] for a formula that also uses named `helpers` and prebuilt expressions in one parameter
    /// (`splines`), see [`compile_named_expr_with_ast`].
    pub fn scale_with(
        &mut self,
        name: impl Into<String>,
        formula: &str,
        helpers: &HashMap<String, String>,
        splines: &HashMap<String, (Expr, usize)>,
    ) -> Result<YieldScale, String> {
        let (expr, args) = compile_named_expr_with_ast(formula, helpers, splines, self.model)?;
        Ok(expr_to_yield_scale(self.model, name, expr, args)?.0)
    }

    /// The scaling that switches a cell off.
    pub fn zero(&mut self) -> Result<YieldScale, String> {
        Ok(zero_yield_scale(self.model)?.0)
    }

    // ---- cells ----

    /// Scale every cell by what `rule` gives for it.
    pub fn scale_cells(
        &mut self,
        mut rule: impl FnMut(&mut Self, &Cell) -> Result<YieldScale, String>,
    ) -> Result<(), String> {
        for index in 0..self.model.cells.len() {
            let cell = Cell::of(self.model, index);
            let scale = rule(self, &cell)?;
            self.model.structure_mut().cell_yield_scale[index] = scale;
        }
        Ok(())
    }

    /// Scale every signal cell by what `rule` gives for it; backgrounds keep their yields.
    pub fn scale_signals(
        &mut self,
        mut rule: impl FnMut(&mut Self, &Cell) -> Result<YieldScale, String>,
    ) -> Result<(), String> {
        self.scale_cells(|b, cell| {
            if cell.is_signal {
                rule(b, cell)
            } else {
                Ok(YieldScale::One)
            }
        })
    }

    /// Scale every cell by the first rule whose pattern matches its process (the text goes into the verbose
    /// notes); cells without a match keep their yields.
    pub fn scale_by_process(
        &mut self,
        rules: &[(Regex, YieldScale, String)],
    ) -> Result<(), String> {
        self.scale_cells(|b, cell| {
            let matched = rules.iter().find(|(re, ..)| re.is_match(&cell.process));
            Ok(match matched {
                Some((_, scale, text)) => {
                    b.trace(|| format!("{cell} -> {text}"));
                    *scale
                }
                None => YieldScale::One,
            })
        })
    }

    // ---- summary ----

    /// Make `pois` the model's POIs, hold unused leftovers constant and summarise what was done.
    pub fn finish(self) -> Result<PhysicsModelSummary, String> {
        self.model.redefine_pois(self.pois.clone())?;
        Ok(self.summary())
    }

    /// [`Self::finish`], except that a physics model that declared no POI leaves the model's POIs as they are.
    pub fn finish_or_keep_pois(self) -> Result<PhysicsModelSummary, String> {
        if self.pois.is_empty() {
            Ok(self.summary())
        } else {
            self.finish()
        }
    }

    fn summary(self) -> PhysicsModelSummary {
        let model = self.model;
        freeze_unused_params(model, &self.freeze_if_unused);
        let (scaled_cells, unity_cells, zero_cells) = count_cell_scales(model);
        PhysicsModelSummary {
            model_name: self.label,
            pois: model.pois.iter().map(|&k| model.names[k].clone()).collect(),
            added_params: self.added_params,
            scaled_cells,
            unity_cells,
            zero_cells,
            yield_exprs_added: model.yield_exprs.len() - self.yield_exprs_before,
            formula_constraints_added: model.formula_constraints.len()
                - self.formula_constraints_before,
            notes: self.notes,
        }
    }
}
