//! A [`Model`] as the arrays that a device fits ([`FlatModel`]), or the reason why a device cannot.

use std::collections::HashMap;

use hep_combine_gpu::plan::{bin_flag, template_flag, FlatModel, NO_TEMPLATE};
use hep_combine_gpu::ToyData;
use rayon::prelude::*;

use crate::model::{
    DataOverlay, LnNColumn, McStatModel, Model, Template, TemplateMode, YieldScale,
};

/// The smooth region of an lnN effect: Combine interpolates between kappa down and kappa up for |theta| < 0.5.
const LNN_REGION: f64 = 0.5;

/// A model for a device.
#[derive(Debug)]
pub struct FlattenedModel {
    pub flat: FlatModel,
    /// The bin of the model that each bin of `flat` is: there, the bins of a channel follow each other.
    pub bin_order: Vec<usize>,
}

impl FlattenedModel {
    /// The data of `toys`, in the order of the bins of the device.
    pub fn pack_toys(&self, toys: &[&DataOverlay]) -> ToyData {
        let of_bins = |value_of: fn(&DataOverlay) -> &[f64]| -> Vec<f64> {
            let row = |&toy| self.bin_order.iter().map(move |&bin| value_of(toy)[bin]);
            toys.par_iter().flat_map_iter(row).collect()
        };
        ToyData {
            toys: toys.len(),
            observed: of_bins(|toy| &toy.n_obs),
            shift_observed: of_bins(|toy| &toy.bb_gobs),
            global_observed: toys
                .iter()
                .flat_map(|toy| toy.gobs.iter().copied())
                .collect(),
        }
    }
}

/// Convert `model`. The error names what it has that the batched fits cannot do.
pub fn flatten(model: &Model) -> Result<FlattenedModel, String> {
    check_supported(model)?;
    let channels = channels_of(model);
    let mut builder = Builder::new(model);
    for channel in &channels {
        builder.add_channel(channel)?;
    }
    builder.add_constraints();
    Ok(FlattenedModel {
        flat: builder.flat,
        bin_order: channels.concat(),
    })
}

/// An error for the parts of the likelihood that the kernels do not have.
fn check_supported(model: &Model) -> Result<(), String> {
    let unsupported: [(&str, Option<&str>); 6] = [
        (
            "rateParams that are formulas",
            model.formulas.first().map(|f| f.name.as_str()),
        ),
        (
            "yields scaled by expressions of a physics model",
            model.yield_exprs.first().map(|e| e.name.as_str()),
        ),
        (
            "constraints on formulas",
            model.formula_constraints.first().map(|c| c.name.as_str()),
        ),
        (
            "constraints other than Gaussian and Poisson ones",
            model
                .exotic_constraints
                .first()
                .map(|c| model.names[c.param_idx()].as_str()),
        ),
        (
            "MC-statistics parameters of single processes",
            model
                .cell_stats
                .first()
                .map(|s| model.names[s.param].as_str()),
        ),
        (
            "the multiplicative MC-statistics model",
            (model.mc_stat_model == McStatModel::GammaBbLite).then_some("GammaBbLite"),
        ),
    ];
    for (what, example) in unsupported {
        if let Some(example) = example {
            return Err(format!(
                "the GPU backends do not support {what} (here: {example}); use --backend cpu"
            ));
        }
    }
    Ok(())
}

/// The bins of every channel, the channels in the order of their first bins.
fn channels_of(model: &Model) -> Vec<Vec<usize>> {
    let mut channels: Vec<Vec<usize>> = Vec::new();
    let mut position: HashMap<&str, usize> = HashMap::new();
    for (bin, name) in model.channel_of.iter().enumerate() {
        let next = channels.len();
        let channel = *position.entry(name).or_insert(next);
        if channel == next {
            channels.push(Vec::new());
        }
        channels[channel].push(bin);
    }
    channels
}

/// An lnN effect on a cell or a group of cells: the nuisance, and its linear and smooth parts.
type LnNEffect = (usize, f64, f64);

/// What makes the normalisation factor of a cell: its lnN effects by their bits, and the parameters it is
/// multiplied by.
#[derive(PartialEq, Eq, Hash)]
struct GroupKey {
    effects: Vec<(usize, u64, u64)>,
    factors: Vec<usize>,
}

/// Fills a [`FlatModel`] channel by channel.
struct Builder<'a> {
    model: &'a Model,
    flat: FlatModel,
    /// The group of the lnN effects of every cell, if the model has any for it.
    effects_of_cell: Vec<Option<usize>>,
    effects: Vec<Vec<LnNEffect>>,
    groups: HashMap<GroupKey, u32>,
    /// The drives by parameter, scale and region.
    drives: HashMap<(usize, u64, u64), u32>,
    /// The cells of each bin that are in no template, and the templates by the bin of their first cell.
    plain_cells: Vec<Vec<usize>>,
    templates: Vec<Vec<&'a Template>>,
}

impl<'a> Builder<'a> {
    fn new(model: &'a Model) -> Self {
        let bins = model.bins.len();
        let mut templates = vec![Vec::new(); bins];
        let mut is_plain = vec![true; model.cells.len()];
        for template in &model.templates {
            if let Some(&first) = template.cells.first() {
                templates[model.cell_bin[first]].push(template);
            }
            for &cell in &template.cells {
                is_plain[cell] = false;
            }
        }
        let mut plain_cells = vec![Vec::new(); bins];
        for (cell, &bin) in model.cell_bin.iter().enumerate() {
            if is_plain[cell] {
                plain_cells[bin].push(cell);
            }
        }
        let (effects_of_cell, effects) = lnn_effects(model);
        let starts = || vec![0];
        Self {
            model,
            flat: FlatModel {
                parameters: model.names.len(),
                group_term_start: starts(),
                group_factor_start: starts(),
                channel_bin_start: starts(),
                channel_strip_start: starts(),
                template_base_start: starts(),
                template_morph_start: starts(),
                morph_effect_start: starts(),
                ..FlatModel::default()
            },
            effects_of_cell,
            effects,
            groups: HashMap::new(),
            drives: HashMap::new(),
            plain_cells,
            templates,
        }
    }

    /// The drive of parameter `parameter` with this scale and smooth region.
    fn drive(&mut self, parameter: usize, scale: f64, region: f64) -> u32 {
        let next = self.flat.drive_parameter.len() as u32;
        let key = (parameter, scale.to_bits(), region.to_bits());
        let drive = *self.drives.entry(key).or_insert(next);
        if drive == next {
            self.flat.drive_parameter.push(parameter as u32);
            self.flat.drive_scale.push(scale);
            self.flat.drive_region.push(region);
        }
        drive
    }

    /// The group of the cells that have the normalisation factor of `cell`.
    fn group(&mut self, cell: usize) -> u32 {
        let effects = match self.effects_of_cell[cell] {
            Some(group) => self.effects[group].clone(),
            None => Vec::new(),
        };
        let rate_params = self.model.cell_rate_params[cell].iter();
        let mut factors: Vec<usize> = rate_params.map(|&j| self.model.n_lnn + j).collect();
        if let YieldScale::Param(k) = self.model.cell_yield_scale[cell] {
            factors.push(k);
        }
        let bits = effects
            .iter()
            .map(|&(k, a, b)| (k, a.to_bits(), b.to_bits()));
        let key = GroupKey {
            effects: bits.collect(),
            factors,
        };
        if let Some(&group) = self.groups.get(&key) {
            return group;
        }
        for (nuisance, linear, smooth) in effects {
            let drive = self.drive(nuisance, 1.0, LNN_REGION);
            self.flat.term_drive.push(drive);
            self.flat.term_linear.push(linear);
            self.flat.term_smooth.push(smooth);
        }
        let factors = key.factors.iter().map(|&k| k as u32);
        self.flat.factor_parameter.extend(factors);
        self.flat
            .group_term_start
            .push(self.flat.term_drive.len() as u32);
        let end = self.flat.factor_parameter.len() as u32;
        self.flat.group_factor_start.push(end);
        let group = self.groups.len() as u32;
        self.groups.insert(key, group);
        group
    }

    /// Append the channel with the bins `bins`.
    fn add_channel(&mut self, bins: &[usize]) -> Result<(), String> {
        let position: HashMap<usize, usize> =
            bins.iter().enumerate().map(|(p, &bin)| (bin, p)).collect();
        let mut plain = PlainStrips::default();
        for &bin in bins {
            for template in self.templates[bin].clone() {
                if template
                    .cells
                    .iter()
                    .all(|&cell| self.model.rate[cell] == 0.0)
                {
                    continue;
                }
                if template.morphs.is_empty() {
                    self.add_constant_template(template, &position, &mut plain)?;
                } else {
                    self.add_morphed_template(template, &position)?;
                }
            }
            for cell in self.plain_cells[bin].clone() {
                self.add_plain_cell(cell, 1.0, &position, &mut plain)?;
            }
        }
        for (group, cells) in plain.strips {
            self.add_strip(group, NO_TEMPLATE, &cells);
        }
        self.add_bins(bins);
        self.flat
            .channel_bin_start
            .push(self.flat.bin_flags.len() as u32);
        self.flat
            .channel_strip_start
            .push(self.flat.strip_group.len() as u32);
        Ok(())
    }

    /// Append a strip with the yield and the MC variance of each cell for a factor of 1.
    fn add_strip(&mut self, group: u32, template: u32, cells: &[(f64, f64)]) {
        self.flat.strip_group.push(group);
        self.flat.strip_template.push(template);
        self.flat
            .strip_cell_start
            .push(self.flat.cell_yield.len() as u32);
        self.flat.cell_yield.extend(cells.iter().map(|cell| cell.0));
        self.flat
            .cell_variance
            .extend(cells.iter().map(|cell| cell.1));
    }

    /// The square of a cell's MC error for a factor of 1, if its bin has a parameter for it.
    fn variance(&self, cell: usize) -> f64 {
        if self.model.bb[self.model.cell_bin[cell]] {
            (self.model.rel_err[cell] * self.model.rate[cell]).powi(2)
        } else {
            0.0
        }
    }

    /// Add a cell of constant shape to the strip of its group. Cells with the same factor in the same bin become one.
    fn add_plain_cell(
        &mut self,
        cell: usize,
        shape: f64,
        position: &HashMap<usize, usize>,
        plain: &mut PlainStrips,
    ) -> Result<(), String> {
        let rate = self.model.rate[cell];
        if rate == 0.0 {
            return Ok(());
        }
        let at = self.position_of(cell, position)?;
        let group = self.group(cell);
        let variance = self.variance(cell);
        let (cell_yield, cell_variance) = &mut plain.of_group(group, position.len())[at];
        *cell_yield += rate * shape;
        *cell_variance += variance;
        Ok(())
    }

    fn add_constant_template(
        &mut self,
        template: &Template,
        position: &HashMap<usize, usize>,
        plain: &mut PlainStrips,
    ) -> Result<(), String> {
        let (shape, _) = template.shape(&self.model.initial, None);
        for (&cell, &shape) in template.cells.iter().zip(&shape) {
            self.add_plain_cell(cell, shape, position, plain)?;
        }
        Ok(())
    }

    /// The place of a cell's bin in the channel.
    fn position_of(&self, cell: usize, position: &HashMap<usize, usize>) -> Result<usize, String> {
        let bin = self.model.cell_bin[cell];
        position.get(&bin).copied().ok_or_else(|| {
            format!(
                "the GPU backends do not support a template over several channels (here: process {}); use --backend cpu",
                self.model.cells[cell].1
            )
        })
    }

    /// Append a template with morphs, and the strip of its cells.
    fn add_morphed_template(
        &mut self,
        template: &Template,
        position: &HashMap<usize, usize>,
    ) -> Result<(), String> {
        let bins = position.len();
        // for every bin of the channel, the bin of the template
        let mut bin_at: Vec<Option<usize>> = vec![None; bins];
        for (bin, &cell) in template.cells.iter().enumerate() {
            let at = self.position_of(cell, position)?;
            bin_at[at] = Some(bin);
        }
        let process = &self.model.cells[template.cells[0]].1;
        let collected_order: Option<Vec<usize>> = bin_at.into_iter().collect();
        let order = collected_order
            .filter(|ord| ord.len() == template.cells.len())
            .ok_or_else(|| {
                format!(
                    "the GPU backends do not support a template that lacks bins of its channel (here: process {process}); \
                     use --backend cpu"
                )
            })?;

        let is_density = template.mode == TemplateMode::Density
            || (template.log && template.mode != TemplateMode::Unnormalized);
        let norm = if is_density { 1.0 } else { template.integral };
        let mut group = None;
        let mut cells = Vec::with_capacity(bins);
        for &bin in &order {
            let cell = template.cells[bin];
            let rate = self.model.rate[cell];
            if rate != 0.0 {
                let cell_group = self.group(cell);
                if *group.get_or_insert(cell_group) != cell_group {
                    return Err(format!(
                        "the GPU backends do not support a template whose bins have different normalisation effects \
                         (here: process {process}); use --backend cpu"
                    ));
                }
            }
            cells.push((rate / norm, self.variance(cell)));
        }

        let index = self.flat.template_flags.len() as u32;
        let log_flag = if template.log {
            template_flag::IS_LOG
        } else {
            0
        };
        let density_flag = if is_density {
            template_flag::IS_DENSITY
        } else {
            0
        };
        self.flat.template_flags.push(log_flag | density_flag);
        self.flat
            .template_base
            .extend(order.iter().map(|&bin| template.h0[bin]));
        self.flat
            .template_base_start
            .push(self.flat.template_base.len() as u32);
        self.add_morphs(template, &order);
        self.add_strip(group.unwrap_or(0), index, &cells);
        Ok(())
    }

    /// Append the morphs of a template: x / 2 (diff + S(x) sum) is diff / 2 times x plus sum / 2 times the smooth |x|.
    fn add_morphs(&mut self, template: &Template, order: &[usize]) {
        for morph in &template.morphs {
            let drive = self.drive(morph.param, morph.scale, morph.region);
            self.flat.morph_drive.push(drive);
            self.flat
                .morph_linear
                .extend(order.iter().map(|&bin| 0.5 * morph.diff[bin]));
            self.flat
                .morph_smooth
                .extend(order.iter().map(|&bin| 0.5 * morph.sum[bin]));
            self.flat
                .morph_effect_start
                .push(self.flat.morph_linear.len() as u32);
        }
        self.flat
            .template_morph_start
            .push(self.flat.morph_drive.len() as u32);
    }

    /// Append what is known of the bins besides their cells.
    fn add_bins(&mut self, bins: &[usize]) {
        let model = self.model;
        for &bin in bins {
            let mut flags = 0;
            if model.channel_mask[bin] {
                flags |= bin_flag::IS_MASKED;
            }
            if model.bb[bin] {
                flags |= bin_flag::HAS_SHIFT;
            }
            if model.bb_frozen[bin].is_some() {
                flags |= bin_flag::SHIFT_IS_FROZEN;
            }
            let (lower, upper) = model.bb_effective_bounds(bin);
            self.flat.bin_flags.push(flags);
            self.flat.shift_lower.push(lower);
            self.flat.shift_upper.push(upper);
            self.flat
                .shift_frozen
                .push(model.bb_frozen[bin].unwrap_or(0.0));
        }
    }

    fn add_constraints(&mut self) {
        let model = self.model;
        let constraints = model.constraints.iter();
        for c in constraints.filter(|c| !model.is_constraint_ignored(c.index)) {
            self.flat.gaussian_parameter.push(c.index as u32);
            self.flat.gaussian_weight_down.push(c.sigma_down.powi(-2));
            self.flat.gaussian_weight_up.push(c.sigma_up.powi(-2));
        }
        let poisson = model.poisson.iter();
        let poisson = poisson.filter(|&&k| !model.is_constraint_ignored(k));
        self.flat.poisson_parameter = poisson.map(|&k| k as u32).collect();
    }
}

/// The strips of constant shape of a channel, one per group: the yield and the MC variance of each cell.
#[derive(Default)]
struct PlainStrips {
    strips: Vec<(u32, Vec<(f64, f64)>)>,
}

impl PlainStrips {
    /// The cells of the strip of `group`, a new one with `bins` empty cells if there is none.
    fn of_group(&mut self, group: u32, bins: usize) -> &mut Vec<(f64, f64)> {
        let known = self.strips.iter().position(|(other, _)| *other == group);
        let strip = known.unwrap_or_else(|| {
            self.strips.push((group, vec![(0.0, 0.0); bins]));
            self.strips.len() - 1
        });
        &mut self.strips[strip].1
    }
}

/// The lnN effects of the model's signature groups if it has them, else of every cell; and which of them each cell
/// has.
fn lnn_effects(model: &Model) -> (Vec<Option<usize>>, Vec<Vec<LnNEffect>>) {
    let cells = model.cells.len();
    let (columns, count, effects_of_cell): (&[LnNColumn], usize, Vec<Option<usize>>) =
        match model.lnn_groups() {
            Some(groups) => {
                let group = |&g: &u32| (g != u32::MAX).then_some(g as usize);
                let of_cell = groups.cell_group.iter().map(group).collect();
                (&groups.cols, groups.num_groups, of_cell)
            }
            None => (&model.lnn, cells, (0..cells).map(Some).collect()),
        };
    let mut effects = vec![Vec::new(); count];
    for (nuisance, column) in columns.iter().enumerate() {
        for ((&at, &linear), &smooth) in column.cells.iter().zip(&column.avg).zip(&column.halfdiff)
        {
            effects[at as usize].push((nuisance, linear, smooth));
        }
    }
    (effects_of_cell, effects)
}
