//! Building a [`Model`] from the modifiers of HS3 and pyhf samples.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use serde_json::Value;

use crate::model::{
    CellStat, Constraint, LnNColumn, McStatModel, Model, ModelOverlay, ModelStructure, Morph,
    Template, TemplateMode, YieldScale,
};

use super::json::{items, owned_strings};
use super::{NON_NEGATIVE, UNBOUNDED};

/// Different names in the order in which they were added.
#[derive(Default)]
pub(super) struct NameList {
    pub(super) names: Vec<String>,
    pub(super) known: HashSet<String>,
}

impl NameList {
    pub(super) fn contains(&self, name: &str) -> bool {
        self.known.contains(name)
    }

    /// Append a name even if the list has it.
    pub(super) fn push(&mut self, name: &str) {
        self.known.insert(name.to_string());
        self.names.push(name.to_string());
    }

    pub(super) fn add(&mut self, name: &str) {
        if !self.contains(name) {
            self.push(name);
        }
    }
}

/// The parameters of a model in the order of their indices.
#[derive(Default)]
pub(super) struct ParamNames {
    pub(super) lnn: NameList,
    pub(super) rate_params: NameList,
    pub(super) others: NameList,
}

impl ParamNames {
    pub(super) fn contains(&self, name: &str) -> bool {
        self.lnn.contains(name) || self.rate_params.contains(name) || self.others.contains(name)
    }
}

/// The name of a parameter that acts on one bin of a sample.
pub(super) fn bin_param_name(modifier: &str, loc: usize) -> String {
    format!("{modifier}_bin{loc}")
}

/// The bins of a model with their Barlow-Beeston-lite parameters.
#[derive(Default)]
pub(super) struct Bins {
    pub(super) names: Vec<String>,
    pub(super) channel_of: Vec<String>,
    pub(super) n_obs: Vec<f64>,
    pub(super) masked: Vec<bool>,
    pub(super) bb: Vec<bool>,
    pub(super) bb_names: Vec<String>,
    pub(super) bb_gobs: Vec<f64>,
    pub(super) bb_initial: Vec<f64>,
    pub(super) bb_bounds: Vec<Option<(f64, f64)>>,
    pub(super) bb_frozen: Vec<Option<f64>>,
}

impl Bins {
    pub(super) fn push(&mut self, name: String, channel: &str, n_obs: f64, bb_name: String) {
        self.names.push(name);
        self.channel_of.push(channel.to_string());
        self.n_obs.push(n_obs);
        self.masked.push(false);
        self.bb.push(false);
        self.bb_names.push(bb_name);
        self.bb_gobs.push(0.0);
        self.bb_initial.push(0.0);
        self.bb_bounds.push(None);
        self.bb_frozen.push(None);
    }

    /// Append the bins of a channel and return their indices.
    pub(super) fn add_channel(&mut self, channel: &str, n_obs: &[f64]) -> Range<usize> {
        let first = self.names.len();
        for (loc, &count) in n_obs.iter().enumerate() {
            let name = if n_obs.len() == 1 {
                channel.to_string()
            } else {
                format!("{channel}__b{}", loc + 1)
            };
            let bb_name = format!("prop_bin{channel}_bin{loc}");
            self.push(name, channel, count, bb_name);
        }
        first..self.names.len()
    }

    /// Set what an entry of `bin_meta` says about a bin, except for names and bounds.
    pub(super) fn read_meta(&mut self, bin: usize, meta: &Value) {
        self.masked[bin] = meta["masked"].as_bool().unwrap_or(false);
        self.bb[bin] = meta["bb"].as_bool().unwrap_or(false);
        self.bb_gobs[bin] = meta["bb_gobs"].as_f64().unwrap_or(0.0);
        self.bb_initial[bin] = meta["bb_initial"].as_f64().unwrap_or(0.0);
        self.bb_frozen[bin] = meta["bb_frozen"].as_f64();
    }
}

pub(super) fn lnn_column(cells: Vec<u32>, log_hi: Vec<f64>, log_lo: Vec<f64>) -> LnNColumn {
    let half = |combine: fn(f64, f64) -> f64| {
        let sides = log_hi.iter().zip(&log_lo);
        sides.map(|(&hi, &lo)| 0.5 * combine(hi, lo)).collect()
    };
    LnNColumn {
        avg: half(|hi, lo| hi + lo),
        halfdiff: half(|hi, lo| hi - lo),
        cells,
        log_hi,
        log_lo,
    }
}

/// A vertical morph from the contents of a template at +1 and -1 sigma.
pub(super) fn morph_between(name: &str, param: usize, h0: &[f64], hi: &[f64], lo: &[f64]) -> Morph {
    let shifts = h0.iter().zip(hi).zip(lo);
    let (diff, sum) = shifts
        .map(|((&h0, &hi), &lo)| {
            let (hi, lo) = (hi - h0, lo - h0);
            (hi - lo, hi + lo)
        })
        .unzip();
    Morph {
        name: name.to_string(),
        param,
        scale: 1.0,
        region: 1.0,
        diff,
        sum,
    }
}

pub(super) fn unit_gaussian(index: usize) -> Constraint {
    Constraint {
        index,
        mean: 0.0,
        sigma_down: 1.0,
        sigma_up: 1.0,
    }
}

/// A template of contents in events, `integral` in total.
pub(super) fn unnormalized_template(
    cells: Vec<usize>,
    h0: Vec<f64>,
    integral: f64,
    err: Vec<f64>,
) -> Template {
    Template {
        cells,
        h0,
        morphs: Vec::new(),
        mode: TemplateMode::Unnormalized,
        log: false,
        integral,
        err,
    }
}

/// A [`Model`] to which the modifiers of an HS3 or pyhf document are added one by one.
pub(super) struct ModelBuilder {
    pub(super) structure: ModelStructure,
    pub(super) overlay: ModelOverlay,
    pub(super) param_index: HashMap<String, usize>,
    /// (cell, log kappa up, -log kappa down) for each lnN nuisance.
    pub(super) lnn_entries: Vec<Vec<(u32, f64, f64)>>,
}

impl ModelBuilder {
    pub(super) fn new(
        bins: Bins,
        cells: Vec<(String, String)>,
        cell_bin: Vec<usize>,
        params: ParamNames,
    ) -> Self {
        let ParamNames {
            lnn,
            rate_params,
            others,
        } = params;
        let (n_lnn, n_rp) = (lnn.names.len(), rate_params.names.len());
        let mut names = [lnn.names.clone(), rate_params.names.clone()].concat();
        names.extend(others.names);
        let param_index = names.iter().cloned().zip(0..).collect();
        let (n_cells, n_params) = (cells.len(), names.len());
        Self {
            param_index,
            lnn_entries: vec![Vec::new(); n_lnn],
            structure: ModelStructure {
                bins: bins.names,
                channel_of: bins.channel_of,
                bb_names: bins.bb_names,
                cells,
                cell_bin,
                rate: vec![0.0; n_cells],
                rel_err: vec![0.0; n_cells],
                is_signal: vec![false; n_cells],
                cell_yield_scale: vec![YieldScale::One; n_cells],
                cell_rate_params: vec![Vec::new(); n_cells],
                rate_param_cells: vec![Vec::new(); n_rp],
                lnn_names: lnn.names,
                rp_names: rate_params.names,
                n_lnn,
                n_rp,
                param_attributes: vec![Vec::new(); n_params],
                lnn: Vec::new(),
                groups: Vec::new(),
                templates: Vec::new(),
                cell_stats: Vec::new(),
                formulas: Vec::new(),
                yield_exprs: Vec::new(),
                formula_constraints: Vec::new(),
                exotic_constraints: Vec::new(),
            },
            overlay: ModelOverlay {
                n_obs: bins.n_obs,
                channel_mask: bins.masked,
                bb: bins.bb,
                bb_gobs: bins.bb_gobs,
                bb_initial: bins.bb_initial,
                bb_bounds: bins.bb_bounds,
                bb_frozen: bins.bb_frozen,
                bb_range: None,
                names,
                initial: vec![0.0; n_params],
                bounds: vec![UNBOUNDED; n_params],
                gobs: vec![0.0; n_params],
                gobs_bounds: vec![UNBOUNDED; n_params],
                poi: String::new(),
                pois: Vec::new(),
                constant: Vec::new(),
                constraints: Vec::new(),
                poisson: Vec::new(),
                ignored_constraints: Vec::new(),
                r_max: None,
                flat_param_prior: false,
                mc_stat_model: McStatModel::default(),
            },
        }
    }

    pub(super) fn param(&self, name: &str) -> Option<usize> {
        self.param_index.get(name).copied()
    }

    /// Set the Gaussian constraint of a parameter in place of any that it has.
    pub(super) fn set_constraint(
        &mut self,
        index: usize,
        mean: f64,
        (sigma_down, sigma_up): (f64, f64),
    ) {
        let constraint = Constraint {
            index,
            mean,
            sigma_down,
            sigma_up,
        };
        let constraints = &mut self.overlay.constraints;
        match constraints.iter_mut().find(|c| c.index == index) {
            Some(existing) => *existing = constraint,
            None => constraints.push(constraint),
        }
    }

    pub(super) fn add_poisson_constraint(&mut self, param: usize) {
        if !self.overlay.poisson.contains(&param) {
            self.overlay.poisson.push(param);
        }
    }

    pub(super) fn ignore_constraint(&mut self, param: usize) {
        if !self.overlay.ignored_constraints.contains(&param) {
            self.overlay.ignored_constraints.push(param);
        }
    }

    /// Let a parameter scale a cell, if it is a rateParam.
    pub(super) fn scale_by_rate_param(&mut self, cell: usize, param: usize) {
        let model = &mut self.structure;
        if let Some(rp) = param.checked_sub(model.n_lnn).filter(|&rp| rp < model.n_rp) {
            model.cell_rate_params[cell].push(rp);
            model.rate_param_cells[rp].push(cell);
        }
    }

    /// Let a parameter count the effective MC events of a cell, `n_eff` nominally.
    pub(super) fn add_poisson_stat(&mut self, param: usize, cell: usize, n_eff: f64) {
        self.overlay.initial[param] = n_eff;
        self.overlay.gobs[param] = n_eff;
        self.overlay.bounds[param] = NON_NEGATIVE;
        self.add_poisson_constraint(param);
        self.structure.cell_stats.push(CellStat {
            param,
            cell,
            poisson: Some(n_eff),
        });
    }

    pub(super) fn finish(mut self) -> Model {
        let model = &mut self.structure;
        for mut entries in self.lnn_entries {
            entries.sort_by_key(|&(c, _, _)| c);
            entries.dedup_by_key(|entry| entry.0);
            let cells = entries.iter().map(|entry| entry.0).collect();
            let (log_hi, log_lo) = entries.iter().map(|entry| (entry.1, entry.2)).unzip();
            model.lnn.push(lnn_column(cells, log_hi, log_lo));
        }
        let index_lists = (model.cell_rate_params.iter_mut())
            .chain(&mut model.rate_param_cells)
            .chain(model.formulas.iter_mut().map(|formula| &mut formula.cells));
        for indices in index_lists {
            indices.sort_unstable();
            indices.dedup();
        }
        Model::from_parts(self.structure, self.overlay)
    }

    /// Set what the metadata of an export says about the fit and the parameters.
    pub(super) fn read_fit_settings(&mut self, meta: &Value) {
        self.overlay.bb_range = meta["bb_range"].as_f64();
        self.overlay.r_max = meta["r_max"].as_f64();
        self.overlay.flat_param_prior = meta["flat_param_prior"].as_bool().unwrap_or(false);
        self.structure.groups = items(&meta["groups"])
            .iter()
            .filter(|group| group["members"].is_array())
            .filter_map(|group| {
                let name = group["name"].as_str()?.to_string();
                Some((name, owned_strings(&group["members"])))
            })
            .collect();
        let attributes = items(&meta["param_attributes"]);
        let n_params = self.overlay.names.len();
        self.structure.param_attributes = if attributes.len() == n_params {
            attributes.iter().map(owned_strings).collect()
        } else {
            vec![Vec::new(); n_params]
        };
    }
}
