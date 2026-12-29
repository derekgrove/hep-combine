//! The [`Model`] of a datacard, as `text2workspace.py` makes it.

use std::collections::HashMap;
use std::sync::Arc;

use super::{
    CellStat, Constraint, Formula, LnNColumn, McErrors, McStatModel, Model, ModelOverlay,
    ModelStructure, Template, TemplateMode, YieldScale,
};
use crate::datacard::{matches, AutoMcStats, Datacard, ExoticSyst, ExoticSystKind, RateParam};
use crate::error::{EngineError, EngineResult};
use crate::exotic_pdfs::ExoticConstraint;
use crate::physics_model::replace_names;
use crate::root_math;

const UNBOUNDED: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

fn invalid(message: impl Into<String>) -> EngineError {
    EngineError::invalid_argument("", message)
}

fn position(names: &[String], name: &str) -> Option<usize> {
    names.iter().position(|n| n == name)
}

/// One name is one variable in Combine, made by the first of its lines that Combine comes to: the systematics
/// and the param lines in the card's order (doNuisances), then the extArgs, then the rateParams with a number,
/// then the formulas (ModelTools.py), each leaving alone what is made already. What that gives for a
/// systematic of the rate table that is also a parameter depends on the order of the two lines, and is not
/// what either says: refused.
fn check_names(card: &Datacard) -> EngineResult<()> {
    let is_systematic = |name: &String| {
        card.lognormals.iter().any(|l| l.name == *name)
            || card.gammas.iter().any(|g| g.name == *name)
    };
    let rate_params = card.rate_params.iter().map(|r| &r.name);
    let ext_args = card.ext_args.iter().map(|(name, ..)| name);
    let formulas = card.formulas.iter().map(|f| &f.name);
    for name in rate_params.chain(ext_args).chain(formulas) {
        let what = if name == "r" {
            "the signal strength"
        } else if is_systematic(name) {
            "a systematic of the rate table"
        } else {
            continue;
        };
        return Err(invalid(format!(
            "{name} is {what} and a rateParam or an extArg: one name is one variable in Combine"
        )));
    }
    match card.params.iter().find(|p| is_systematic(&p.name)) {
        None => Ok(()),
        Some(p) => Err(invalid(format!(
            "{} is a systematic of the rate table and a param line: Combine keeps the constraint of whichever line comes first",
            p.name
        ))),
    }
}

/// The parameters that scale rates or are arguments of formulas: the rateParam, gmN, extArg and param lines.
fn scaling_parameters(card: &Datacard) -> Vec<RateParam> {
    /// Give the parameter its start and range, whatever a rateParam line of its name says.
    fn make(all: &mut Vec<RateParam>, name: &str, initial: f64, bounds: Option<(f64, f64)>) {
        match all.iter_mut().find(|r| r.name == name) {
            Some(r) => (r.initial, r.bounds) = (initial, bounds),
            None => all.push(RateParam {
                name: name.to_string(),
                targets: Vec::new(),
                initial,
                bounds,
            }),
        }
    }
    let mut all = card.rate_params.clone();
    // gmN starts at N + 1 with a Poisson constraint
    for g in &card.gammas {
        all.push(RateParam {
            name: g.name.clone(),
            targets: Vec::new(),
            initial: g.n + 1.0,
            bounds: Some(root_math::gamma_parameter_range(g.n)),
        });
    }
    // An extArg is made before the rateParam lines are read: its value and range are the parameter's, and a
    // rateParam line of its name only tells what it scales. A value outside the range is moved to its nearer end
    // (RooFit does that to the variable Combine makes, without a word).
    for (name, value, range) in &card.ext_args {
        let value = range.map_or(*value, |(lo, hi)| value.clamp(lo, hi));
        make(&mut all, name, value, *range);
    }
    // A param line makes its parameter before either: it starts at the mean, in the line's own range or 4 sigma
    // either side of the mean, whatever an extArg or a rateParam line of its name says. A parameter named by a
    // param line alone can be the argument of a formula. On the signal strength a param line is its constraint
    // and nothing else here (Combine also starts r at the mean and gives it the line's range).
    for p in card.params.iter().filter(|p| p.name != "r") {
        make(&mut all, &p.name, p.mean, Some(p.bounds()));
    }
    // A formula of the name of a parameter is not made: the parameter scales the cells the formula's lines name.
    for f in &card.formulas {
        if let Some(r) = all.iter_mut().find(|r| r.name == f.name) {
            r.targets.extend(f.targets.iter().cloned());
        }
    }
    all
}

/// Which cells the `rateParam` lines name.
struct Targets<'a> {
    card: &'a Datacard,
    /// The channel of each cell.
    channels: Vec<&'a str>,
    /// Exact (channel, process) targets go through a table: large cards have thousands of them.
    by_name: HashMap<(&'a str, &'a str), Vec<usize>>,
}

impl<'a> Targets<'a> {
    fn new(card: &'a Datacard, channels: Vec<&'a str>) -> Self {
        let mut by_name: HashMap<_, Vec<usize>> = HashMap::new();
        for (i, (&channel, (_, process))) in channels.iter().zip(&card.cells).enumerate() {
            let cells = by_name.entry((channel, process.as_str())).or_default();
            cells.push(i);
        }
        Self {
            card,
            channels,
            by_name,
        }
    }

    /// The cells the lines of parameter `name` scale, ascending. Combine multiplies a rate by a parameter once for
    /// every line of the parameter that names the cell: a cell named twice would be scaled by the square, which no
    /// card means. Refused.
    fn cells(&self, name: &str, targets: &[(String, String)]) -> EngineResult<Vec<usize>> {
        let mut hit: Vec<usize> = Vec::new();
        for (bin, process) in targets {
            // patterns only with a `*` in one of the two, as the card is read
            if bin.contains('*') || process.contains('*') {
                let cells = self.channels.iter().zip(&self.card.cells).enumerate();
                let named =
                    cells.filter(|(_, (ch, (_, p)))| matches(bin, ch) && matches(process, p));
                hit.extend(named.map(|(i, _)| i));
            } else if let Some(cells) = self.by_name.get(&(bin.as_str(), process.as_str())) {
                hit.extend(cells);
            }
        }
        hit.sort_unstable();
        match hit.windows(2).find(|pair| pair[0] == pair[1]) {
            None => Ok(hit),
            Some(twice) => Err(invalid(format!(
                "rateParam {name}: two of its lines name {}/{}; Combine multiplies the rate by it once for each",
                self.channels[twice[0]], self.card.cells[twice[0]].1
            ))),
        }
    }
}

/// Write the names in a `constr` formula (e.g. `nu0-2*nu1+nu2` with `args = ["nu0", "nu1", "nu2"]`) as `@0`, `@1`,
/// `@2` for `formula::parse`, unless it has such numbered arguments already.
fn number_arguments(formula: &str, args: &[String]) -> Result<String, String> {
    if formula.contains('@') {
        return Ok(formula.to_string());
    }
    replace_names(formula, |name| {
        Ok(position(args, name).map(|k| format!("@{k}")))
    })
}

fn exotic_constraint(syst: ExoticSyst, param_idx: usize) -> Result<ExoticConstraint, String> {
    let name = syst.name;
    Ok(match syst.kind {
        ExoticSystKind::GammaMult { delta } => {
            ExoticConstraint::from_gmm_delta(name, param_idx, delta)?
        }
        ExoticSystKind::TruncatedGauss { lo, hi } => ExoticConstraint::TruncatedGauss {
            name,
            param_idx,
            mean: 0.0,
            sigma: 1.0,
            lo,
            hi,
        },
        ExoticSystKind::Uniform { lo, hi } => ExoticConstraint::Uniform {
            name,
            param_idx,
            lo,
            hi,
        },
        ExoticSystKind::FermiDirac { steepness_k } => {
            ExoticConstraint::from_combine_dfd(name, param_idx, 0.0, steepness_k)?
        }
        ExoticSystKind::DoubleFermiDirac { steepness_k } => {
            ExoticConstraint::from_combine_dfd2(name, param_idx, steepness_k)?
        }
    })
}

/// Let the Up/Down templates of `t` carry their own normalisation, taken out of the lnN effects of its cells
/// (`hist-mode=2`, `ShapeTools.py:969-980, 1103-1106`: linear extrapolation for QuadLinear instead of an `AsymPow`
/// factor). Returns whether an lnN column has changed.
fn make_unnormalised(t: &mut Template, lnn: &mut [LnNColumn]) -> bool {
    let mut changed = false;
    for m in &mut t.morphs {
        let Some(column) = lnn.get_mut(m.param) else {
            continue;
        };
        let mut cells = column.cells.iter();
        let Some(entry) = cells.position(|&c| c as usize == t.cells[0]) else {
            continue;
        };
        let (mut kappa_up, mut kappa_down) = (1.0_f64, 1.0_f64);
        if m.scale != 0.0 {
            kappa_up = (column.log_hi[entry] / m.scale).exp();
            kappa_down = (-column.log_lo[entry] / m.scale).exp();
        }
        *column = column.without(&t.cells);
        changed = true;
        let has_effect = (kappa_up - 1.0).abs() > 1e-12 || (kappa_down - 1.0).abs() > 1e-12;
        if !has_effect {
            continue;
        }
        for ((&h0, diff), sum) in t.h0.iter().zip(&mut m.diff).zip(&mut m.sum) {
            let (up, down) = (0.5 * (*sum + *diff), 0.5 * (*sum - *diff));
            let (up, down) = if !t.log {
                ((h0 + up) * kappa_up - h0, (h0 + down) * kappa_down - h0)
            } else if h0 > 0.0 {
                (up + kappa_up.ln(), down + kappa_down.ln())
            } else {
                (0.0, 0.0)
            };
            *diff = up - down;
            *sum = up + down;
        }
    }
    t.mode = TemplateMode::Unnormalized;
    changed
}

impl Model {
    /// Build the model of `card`. `mc_errors` is needed when the card has `autoMCStats`.
    pub fn new(card: &Datacard, mc_errors: Option<&McErrors>) -> EngineResult<Model> {
        Self::build(card, mc_errors, None)
    }

    /// `new`, for a card made by `shapes::expand`.
    pub fn build(
        card: &Datacard,
        mc_errors: Option<&McErrors>,
        expanded: Option<crate::shapes::Expanded>,
    ) -> EngineResult<Model> {
        let bins = card.bins.clone();
        let cells = card.cells.clone();
        let mut bin_index: HashMap<&str, usize> = HashMap::new();
        for (j, bin) in card.bins.iter().enumerate() {
            bin_index.entry(bin).or_insert(j);
        }
        let cell_bin: Vec<usize> = cells
            .iter()
            .map(|(b, _)| {
                let known = bin_index.get(b.as_str()).copied();
                known.ok_or_else(|| invalid(format!("cell references unknown bin '{b}'")))
            })
            .collect::<EngineResult<_>>()?;
        let mut rate = card.rates.clone();
        for g in &card.gammas {
            for &(c, alpha) in &g.alphas {
                rate[c] = alpha;
            }
        }

        let lnn_names: Vec<String> = card.lognormals.iter().map(|l| l.name.clone()).collect();
        let mut lnn = Vec::new();
        for ln in &card.lognormals {
            let mut column = LnNColumn::default();
            for e in &ln.effects {
                let (log_hi, log_lo) = (e.kappa_up.ln(), -e.kappa_down.ln());
                let (avg, halfdiff) = (0.5 * (log_hi + log_lo), 0.5 * (log_hi - log_lo));
                column.push(e.cell as u32, [log_hi, log_lo, avg, halfdiff]);
            }
            lnn.push(column);
        }

        check_names(card)?;
        let rate_params = scaling_parameters(card);
        let rp_names: Vec<String> = rate_params.iter().map(|rp| rp.name.clone()).collect();
        let (channel_of, mut templates) = expanded.map_or_else(
            || (bins.clone(), Vec::new()),
            |e| (e.channel_of, e.templates),
        );
        let channels = cell_bin.iter().map(|&j| channel_of[j].as_str()).collect();
        let targets = Targets::new(card, channels);

        // which cells each parameter scales: those of its gmN line, and those its lines name
        let mut cell_rate_params = vec![Vec::new(); cells.len()];
        let mut rate_param_cells = vec![Vec::new(); rp_names.len()];
        let mut scale = |j: usize, cell: usize| {
            cell_rate_params[cell].push(j);
            rate_param_cells[j].push(cell);
        };
        for g in &card.gammas {
            let j = position(&rp_names, &g.name).ok_or_else(|| {
                EngineError::internal(format!("gmN {}: internal parameter lookup failed", g.name))
            })?;
            g.alphas.iter().for_each(|&(cell, _)| scale(j, cell));
        }
        for (j, rp) in rate_params.iter().enumerate() {
            let cells = targets.cells(&rp.name, &rp.targets)?;
            cells.into_iter().for_each(|cell| scale(j, cell));
        }

        let poi = "r".to_string();
        let (n_lnn, n_rp) = (lnn_names.len(), rp_names.len());
        let r_idx = n_lnn + n_rp;
        let mut names = lnn_names.clone();
        names.extend(rp_names.iter().cloned());
        names.push(poi.clone());
        let mut named = names.iter().enumerate();
        if let Some((_, name)) = named.find(|(k, name)| names[..*k].contains(name)) {
            return Err(invalid(format!(
                "{name}: two parameters of the model have this name"
            )));
        }
        // an extArg with [const] is constant, unless a param line made the parameter: Combine does not look at the
        // extArg line then
        let made_by_param = |name: &String| card.params.iter().any(|p| p.name == *name);
        let constants = card.constants.iter().filter(|name| !made_by_param(name));
        let mut constant: Vec<usize> = constants
            .filter_map(|name| position(&names, name))
            .collect();
        let mut initial = vec![0.0; n_lnn];
        initial.extend(rate_params.iter().map(|rp| rp.initial));
        initial.push(1.0);
        let lnn_range = |flat: bool| if flat { (-1.0, 1.0) } else { UNBOUNDED };
        let mut bounds: Vec<(f64, f64)> =
            card.lognormals.iter().map(|l| lnn_range(l.flat)).collect();
        bounds.extend(rate_params.iter().map(|rp| rp.bounds.unwrap_or(UNBOUNDED)));
        bounds.push((0.0, f64::INFINITY)); // r >= 0, as in Combine (its default range is [0, 20], widened as needed)

        // Gaussian constraints: every lnN nuisance (0, 1), plus param lines (on any parameter)
        let mut constraints: Vec<Constraint> = (0..n_lnn)
            .filter(|&k| !card.lognormals[k].flat)
            .map(Constraint::standard)
            .collect();
        for p in &card.params {
            let Some(index) = position(&names, &p.name) else {
                return Err(invalid(format!(
                    "param {}: no such parameter in the model",
                    p.name
                )));
            };
            let c = Constraint {
                index,
                mean: p.mean,
                sigma_down: p.sigma_down,
                sigma_up: p.sigma_up,
            };
            match constraints.iter_mut().find(|c| c.index == index) {
                Some(existing) => *existing = c,
                None => constraints.push(c),
            }
        }

        // global observables: the centre of each constraint; an Asimov dataset made after a fit moves them
        let mut gobs = vec![0.0; names.len()];
        for c in &constraints {
            gobs[c.index] = c.mean;
        }
        let mut poisson = Vec::new();
        for g in &card.gammas {
            // a name of the rate parameters, looked up above
            if let Some(j) = position(&names, &g.name) {
                gobs[j] = g.n;
                poisson.push(j);
            }
        }

        let mut formulas = Vec::new();
        for f in card.formulas.iter().filter(|f| !rp_names.contains(&f.name)) {
            let argument = |a: &String| {
                position(&names, a).ok_or_else(|| {
                    invalid(format!(
                        "rateParam {}: {a} is not a parameter of the model",
                        f.name
                    ))
                })
            };
            formulas.push(Formula {
                name: f.name.clone(),
                expr: f.expr.clone(),
                args: f.args.iter().map(argument).collect::<EngineResult<_>>()?,
                cells: targets.cells(&f.name, &f.targets)?,
            });
        }

        // A parameter nothing depends on (an extArg no formula uses, a rateParam none of whose bins has its process)
        // is not a parameter of Combine's likelihood, and no fit of it moves it. Here it would be a flat direction of
        // every fit: it is held as a constant is.
        let exotic_systs = card.exotic_systematics();
        for (j, cells) in rate_param_cells.iter().enumerate() {
            let k = n_lnn + j;
            let mut formulas = formulas.iter().filter(|f: &&Formula| !f.cells.is_empty());
            let used = !cells.is_empty()
                || formulas.any(|f| f.args.contains(&k))
                || constraints.iter().any(|c| c.index == k)
                || poisson.contains(&k)
                || exotic_systs.iter().any(|e| e.name == names[k]);
            if !used && !constant.contains(&k) {
                constant.push(k);
            }
        }
        // the top of the range a param line gives r (the reader lets none through that does not start at 0)
        let r_line = card.params.iter().find(|p| p.name == "r");
        let r_max = r_line.map(|p| p.bounds().1);
        for m in templates.iter_mut().flat_map(|t| &mut t.morphs) {
            m.param = position(&names, &m.name)
                .ok_or_else(|| invalid("a shape systematic has no parameter"))?;
        }

        let (n_bins, n_cells, n_params) = (bins.len(), cells.len(), names.len());
        let is_signal: Vec<bool> = cells
            .iter()
            .map(|(_, p)| card.signals.contains(p))
            .collect();
        let scale_of = |&signal: &bool| match signal {
            true => YieldScale::Param(r_idx),
            false => YieldScale::One,
        };
        let bb_name = |(bin, channel): (&String, &String)| {
            let k = if bin == channel {
                0
            } else {
                let number = bin.rsplit("__b").next().and_then(|s| s.parse().ok());
                number.unwrap_or(1_usize).saturating_sub(1)
            };
            format!("prop_bin{channel}_bin{k}")
        };
        let mut model = Model::from_parts(
            ModelStructure {
                templates,
                cell_stats: Vec::new(),
                formulas,
                bb_names: bins.iter().zip(&channel_of).map(bb_name).collect(),
                channel_of,
                bins,
                cells,
                cell_bin,
                rate,
                cell_yield_scale: is_signal.iter().map(scale_of).collect(),
                is_signal,
                lnn_names,
                lnn,
                rp_names,
                cell_rate_params,
                rate_param_cells,
                n_lnn,
                n_rp,
                rel_err: vec![0.0; n_cells],
                groups: card.groups.clone(),
                yield_exprs: Vec::new(),
                formula_constraints: Vec::new(),
                exotic_constraints: Vec::new(),
                param_attributes: vec![Vec::new(); n_params],
            },
            ModelOverlay {
                n_obs: card.observation.clone(),
                poi,
                names,
                initial,
                bounds,
                constraints,
                poisson,
                gobs_bounds: vec![UNBOUNDED; n_params],
                gobs,
                bb: vec![false; n_bins],
                bb_gobs: vec![0.0; n_bins],
                bb_range: None,
                constant,
                r_max,
                pois: vec![r_idx],
                channel_mask: vec![false; n_bins],
                bb_initial: vec![0.0; n_bins],
                bb_bounds: vec![None; n_bins],
                bb_frozen: vec![None; n_bins],
                ignored_constraints: Vec::new(),
                flat_param_prior: false,
                mc_stat_model: McStatModel::GaussianBbLite,
            },
        );
        model.setup_mc_stats(card, mc_errors)?;
        if let Some(discrete) = card.discretes.first() {
            return Err(EngineError::unsupported(
                "discrete",
                format!(
                    "discrete parameter {:?}: discrete profiling (RooMultiPdf) is not supported yet",
                    discrete.name
                ),
            ));
        }
        for name in &card.frozen_nuisances {
            if let Some(k) = model.index(name).filter(|k| !model.constant.contains(k)) {
                model.constant.push(k);
            }
        }
        for c in &card.constrs {
            let expr = number_arguments(&c.formula, &c.args)
                .and_then(|text| crate::formula::parse(&text))
                .map_err(|e| invalid(format!("constr {}: {e}", c.name)))?;
            let argument = |a: &String| {
                let unknown = || invalid(format!("constr {}: unknown parameter {a}", c.name));
                model.index(a).ok_or_else(unknown)
            };
            let args = c.args.iter().map(argument).collect::<EngineResult<_>>()?;
            model
                .add_formula_constraint(&c.name, expr, args, c.delta)
                .map_err(invalid)?;
        }
        for syst in exotic_systs {
            let k = model.index(&syst.name).ok_or_else(|| {
                EngineError::internal(format!(
                    "exotic systematic '{}': internal parameter lookup failed",
                    syst.name
                ))
            })?;
            exotic_constraint(syst, k)
                .and_then(|constraint| model.add_exotic_constraint(constraint))
                .map_err(invalid)?;
        }
        Ok(model)
    }

    /// Decide which bins get a Barlow-Beeston-lite parameter, as Combine does at text2workspace time.
    fn setup_mc_stats(
        &mut self,
        card: &Datacard,
        mc_errors: Option<&McErrors>,
    ) -> EngineResult<()> {
        // a card without a shapes line is a counting experiment to Combine, which then makes no MC-statistics
        // parameters whatever the card's autoMCStats lines say
        if card.auto_mc_stats.is_empty() || card.shapes.is_empty() {
            return Ok(());
        }
        // Combine stops at an autoMCStats line on a channel without histograms (`shapes ... FAKE`), whatever its
        // threshold: ShapeTools.py asks the channel's pdf for its observable, and that of such a channel has none
        for (bin, process) in &card.cells {
            let fake = crate::shapes::rule(card, process, bin).is_some_and(|l| l.file == "FAKE");
            if fake && card.auto_mc_stats.iter().any(|a| matches(&a.channel, bin)) {
                return Err(invalid(format!(
                    "autoMCStats on channel {bin}, which has no histograms (shapes FAKE): Combine stops there. Name the channels that have histograms, one autoMCStats line each"
                )));
            }
        }
        let mc_errors = mc_errors.ok_or_else(|| {
            invalid("the card has autoMCStats: pass the MC errors (shapes::read_cells)")
        })?;
        // The last autoMCStats line matching a bin's channel decides for it (the pattern names the card's channel, not
        // the `<channel>__b<k>` bins a multi-bin template is split into).
        let line_of = |channel: &String| {
            let mut lines = card.auto_mc_stats.iter().rev();
            lines.find(|a| matches(&a.channel, channel))
        };
        let lines: Vec<Option<&AutoMcStats>> = self.channel_of.iter().map(line_of).collect();

        let st = Arc::make_mut(&mut self.structure);
        let mut lnn_changed = false;
        for t in &mut st.templates {
            let Some(&first_cell) = t.cells.first() else {
                continue;
            };
            let line = lines[st.cell_bin[first_cell]];
            if t.mode == TemplateMode::Events && line.is_some_and(|a| a.hist_mode == 2) {
                lnn_changed |= make_unnormalised(t, &mut st.lnn);
            }
        }
        for (rel_err, &(content, error)) in st.rel_err.iter_mut().zip(mc_errors) {
            *rel_err = if content > 0.0 { error / content } else { 0.0 };
        }
        // rel_err x coefficient is the bin's error, also for cells of a template (their coefficient is the integral)
        for t in &st.templates {
            let in_events = t.mode != TemplateMode::Density && t.integral > 0.0;
            for (&c, &err) in t.cells.iter().zip(&t.err) {
                st.rel_err[c] = if in_events {
                    mc_errors[c].1 / t.integral
                } else {
                    err
                };
            }
        }
        let mut cells_of_bin = vec![Vec::new(); st.bins.len()];
        for (i, &j) in st.cell_bin.iter().enumerate() {
            cells_of_bin[j].push(i);
        }
        if lnn_changed {
            self.rebuild_lnn_groups();
        }

        let nu = self.cell_yields(&self.initial); // pre-fit, r = 1, as at text2workspace time
        let coeff = self.cell_coeffs(&self.initial);
        let mut stats: Vec<(usize, Option<f64>)> = Vec::new();
        for (j, line) in lines.iter().enumerate() {
            let Some(a) = line else { continue };
            // a threshold below 0 turns the channel's parameters off (ShapeTools.py makes them from 0 up)
            if a.threshold < 0.0 {
                continue;
            }
            let (mut sub_sum, mut sub_err2) = (0.0, 0.0);
            for &i in &cells_of_bin[j] {
                if a.include_signal || !self.is_signal[i] {
                    sub_sum += nu[i];
                    sub_err2 += (self.rel_err[i] * coeff[i]).powi(2);
                }
            }
            let sub_err = sub_err2.sqrt();
            if sub_err <= 0.0 {
                continue;
            }
            let is_low = (0.5 + sub_sum * sub_sum / (sub_err * sub_err)).floor() <= a.threshold;
            if !is_low {
                self.bb[j] = true;
                continue;
            }
            // per process, for every process including signal; from the template's own content and error
            for &i in &cells_of_bin[j] {
                let (v, e) = mc_errors.get(i).copied().unwrap_or_default();
                if e <= 0.0 || v < 0.0 || self.rate[i] == 0.0 {
                    continue;
                }
                let n = (0.5 + v * v / (e * e)).floor();
                let is_poisson = v > 0.0 && v >= 0.999 * e && n <= a.threshold;
                stats.push((i, is_poisson.then_some(n)));
            }
        }
        self.add_cell_stats(&stats);
        Ok(())
    }

    /// Add the per-process MC-statistics parameters: the cell of each, and its count if it has a Poisson constraint.
    /// They go before the POI, which stays last.
    fn add_cell_stats(&mut self, stats: &[(usize, Option<f64>)]) {
        let st = Arc::make_mut(&mut self.structure);
        let old_poi = self.names.len() - 1;
        let new_poi = old_poi + stats.len();
        let scales = st.cell_yield_scale.iter_mut().filter_map(|s| match s {
            YieldScale::Param(k) => Some(k),
            _ => None,
        });
        let indices = scales
            .chain(st.formulas.iter_mut().flat_map(|f| &mut f.args))
            .chain(self.constraints.iter_mut().map(|c| &mut c.index))
            .chain(&mut self.constant)
            .chain(&mut self.pois);
        for k in indices.filter(|k| **k == old_poi) {
            *k = new_poi;
        }
        for (s, &(cell, poisson)) in stats.iter().enumerate() {
            let param = old_poi + s;
            let bin_name = &st.bb_names[st.cell_bin[cell]];
            let name = format!("{bin_name}_{}", st.cells[cell].1);
            let range = poisson.map_or(UNBOUNDED, root_math::poisson_parameter_range);
            self.names.insert(param, name);
            self.initial.insert(param, poisson.unwrap_or(0.0));
            self.bounds.insert(param, range);
            self.gobs.insert(param, poisson.unwrap_or(0.0));
            self.gobs_bounds.insert(param, UNBOUNDED);
            st.param_attributes.insert(param, Vec::new());
            match poisson {
                Some(_) => self.poisson.push(param),
                None => self.constraints.push(Constraint::standard(param)),
            }
            st.cell_stats.push(CellStat {
                param,
                cell,
                poisson,
            });
        }
    }
}
