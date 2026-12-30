//! The plan as a device reads it: a few long arrays, and the table of where everything is in them.

use crate::plan::{range_of, FitSetting, FlatModel};
use crate::GpuError;

/// Steps the minimizer remembers (`HISTORY` in `kernels/nll.h`).
pub(crate) const HISTORY: usize = 5;

/// Toys that are interleaved (`TOYS_PER_GROUP` in `kernels/nll.h`).
pub(crate) const TOYS_PER_GROUP: usize = 32;

/// Numbers that a device reads at once (`LANES` in `kernels/nll.h`).
pub(crate) const LANES: usize = 4;

/// The precision of a device.
pub(crate) trait Real: Copy + Default + Send + Sync + 'static {
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Real for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Real for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }

    fn to_f64(self) -> f64 {
        self
    }
}

/// `values` in the precision of a device.
pub(crate) fn converted<R: Real>(values: &[f64]) -> impl Iterator<Item = R> + '_ {
    values.iter().map(|&value| R::from_f64(value))
}

macro_rules! define_layout {
    ($($field:ident)*) => {
        /// Sizes, and the first element of every array: `Layout` in `kernels/nll.h`.
        #[repr(C)]
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
        pub(crate) struct Layout {
            $(pub $field: u32,)*
        }

        impl Layout {
            /// The names of the fields, in order.
            #[cfg(test)]
            pub(crate) const FIELDS: &'static [&'static str] = &[$(stringify!($field)),*];

            /// The fields as the device reads them.
            pub(crate) fn words(&self) -> Vec<u32> {
                vec![$(self.$field),*]
            }
        }
    };
}

define_layout! {
    parameters drives groups channels gaussian_constraints poisson_constraints

    data_per_toy memory_per_toy counters_per_toy exchange_per_toy numbers_per_setting

    drive_parameter_at term_start_at term_drive_at group_factor_start_at factor_parameter_at
    channel_bin_start_at channel_strip_start_at channel_cell_start_at strip_group_at strip_template_at
    template_flags_at template_base_start_at template_morph_start_at template_effect_start_at morph_drive_at
    bin_flags_at gaussian_parameter_at poisson_parameter_at

    drive_scale_at drive_region_at term_linear_at term_smooth_at cell_yield_at cell_variance_at
    template_base_at effects_at shift_lower_at shift_upper_at shift_frozen_at
    gaussian_weight_down_at gaussian_weight_up_at

    lower_at upper_at is_poi_at metric_poi_free_at metric_poi_held_at

    observed_at shift_observed_at global_observed_at

    point_at gradient_at trial_at trial_gradient_at direction_at residual_at is_free_at steps_at changes_at
    inverse_curvature_at projection_at nll_at slope_at step_at distance_at

    drive_value_at drive_smooth_at drive_smooth_slope_at drive_adjoint_at
    group_high_at group_low_at group_exponential_at group_adjoint_at
    strip_high_at strip_low_at strip_inverse_total_at shape_at bin_slope_at bin_error_slope_at

    status_at setting_at evaluations_at iterations_at remembered_at newest_at shrinks_at stalls_at

    host_point_at host_step_at host_nll_at
}

/// `length` rounded up to a multiple of [`LANES`].
fn padded(length: usize) -> Result<usize, GpuError> {
    length
        .checked_next_multiple_of(LANES)
        .ok_or_else(|| GpuError::InvalidPlan("the model has more than 2^32 numbers".to_owned()))
}

/// `length` as a device counts.
fn position(length: usize) -> Result<u32, GpuError> {
    u32::try_from(length)
        .map_err(|_| GpuError::InvalidPlan("the model has more than 2^32 numbers".to_owned()))
}

/// Arrays one after the other, each from a multiple of [`LANES`] on.
#[derive(Default)]
struct Concatenation<T> {
    numbers: Vec<T>,
}

impl<T: Copy + Default> Concatenation<T> {
    /// Append `array` and return where it starts.
    fn append(&mut self, array: &[T]) -> Result<u32, GpuError> {
        let start = position(self.numbers.len())?;
        self.numbers.extend_from_slice(array);
        let padded_len = padded(self.numbers.len())?;
        self.numbers.resize(padded_len, T::default());
        Ok(start)
    }
}

/// Hands out consecutive parts of a toy's numbers in a buffer, each from a multiple of [`LANES`] on.
#[derive(Default)]
struct Allocation {
    size: usize,
}

impl Allocation {
    fn reserve(&mut self, numbers: usize) -> Result<u32, GpuError> {
        let start = position(self.size)?;
        let padded_numbers = padded(numbers)?;
        self.size = self.size.checked_add(padded_numbers).ok_or_else(|| {
            GpuError::InvalidPlan("the model has more than 2^32 numbers".to_owned())
        })?;
        Ok(start)
    }
}

/// A validated model in the arrays of a device.
#[derive(Debug, Clone)]
pub(crate) struct PackedModel {
    pub layout: Layout,
    pub indices: Vec<u32>,
    pub reals: Vec<f64>,
}

impl PackedModel {
    /// Check `model` and pack it.
    pub fn new(model: &FlatModel) -> Result<Self, GpuError> {
        model.validate()?;
        let mut layout = Layout {
            parameters: position(model.parameters)?,
            drives: position(model.drives())?,
            groups: position(model.groups())?,
            channels: position(model.channels())?,
            gaussian_constraints: position(model.gaussian_parameter.len())?,
            poisson_constraints: position(model.poisson_parameter.len())?,
            ..Layout::default()
        };
        let mut indices = Concatenation::default();
        let mut reals = Concatenation::default();
        pack_normalisations(model, &mut layout, &mut indices, &mut reals)?;
        pack_channels(model, &mut layout, &mut indices, &mut reals)?;
        pack_templates(model, &mut layout, &mut indices, &mut reals)?;
        pack_bins_and_constraints(model, &mut layout, &mut indices, &mut reals)?;
        layout.numbers_per_setting = place_setting(model, &mut layout)?;
        layout.data_per_toy = place_data(model, &mut layout)?;
        layout.memory_per_toy = place_memory(model, &mut layout)?;
        layout.counters_per_toy = place_counters(&mut layout)?;
        layout.exchange_per_toy = place_exchange(model, &mut layout)?;
        Ok(Self {
            layout,
            indices: indices.numbers,
            reals: reals.numbers,
        })
    }

    /// The settings of the fits of a batch: the ranges of the parameters and the metric of each.
    pub fn pack_settings(&self, settings: &[FitSetting]) -> Result<Vec<f64>, GpuError> {
        let mut packed = Concatenation::default();
        for setting in settings {
            let parameters = setting.lower.len();
            let mut is_poi = vec![0.0; parameters];
            for &poi in &setting.metric.pois {
                is_poi[poi as usize] = 1.0;
            }
            for array in [setting.lower, setting.upper, &is_poi] {
                packed.append(array)?;
            }
            if parameters > 0 {
                for inverse in [
                    &setting.metric.inverse_poi_free,
                    &setting.metric.inverse_poi_held,
                ] {
                    for row in inverse.chunks_exact(parameters) {
                        packed.append(row)?;
                    }
                }
            }
        }
        Ok(packed.numbers)
    }
}

/// The drives, the groups with their factors, and the lnN effects. An effect of a drive on [`LANES`] consecutive
/// groups is one term.
fn pack_normalisations(
    model: &FlatModel,
    layout: &mut Layout,
    indices: &mut Concatenation<u32>,
    reals: &mut Concatenation<f64>,
) -> Result<(), GpuError> {
    layout.drive_parameter_at = indices.append(&model.drive_parameter)?;
    layout.group_factor_start_at = indices.append(&model.group_factor_start)?;
    layout.factor_parameter_at = indices.append(&model.factor_parameter)?;
    layout.drive_scale_at = reals.append(&model.drive_scale)?;
    layout.drive_region_at = reals.append(&model.drive_region)?;

    let mut starts = vec![0];
    let mut drives: Vec<u32> = Vec::new();
    let mut linear: Vec<[f64; LANES]> = Vec::new();
    let mut smooth: Vec<[f64; LANES]> = Vec::new();
    for first_group in (0..model.groups()).step_by(LANES) {
        let first_term = drives.len();
        for lane in 0..LANES.min(model.groups() - first_group) {
            for effect in range_of(&model.group_term_start, first_group + lane) {
                let drive = model.term_drive[effect];
                let known = drives[first_term..]
                    .iter()
                    .position(|&other| other == drive);
                let term = known.map_or(drives.len(), |i| first_term + i);
                if term == drives.len() {
                    drives.push(drive);
                    linear.push([0.0; LANES]);
                    smooth.push([0.0; LANES]);
                }
                linear[term][lane] += model.term_linear[effect];
                smooth[term][lane] += model.term_smooth[effect];
            }
        }
        starts.push(position(drives.len())?);
    }
    layout.term_start_at = indices.append(&starts)?;
    layout.term_drive_at = indices.append(&drives)?;
    layout.term_linear_at = reals.append(linear.as_flattened())?;
    layout.term_smooth_at = reals.append(smooth.as_flattened())?;
    Ok(())
}

/// The channels. The cells of a channel are its strips one after the other, each padded.
fn pack_channels(
    model: &FlatModel,
    layout: &mut Layout,
    indices: &mut Concatenation<u32>,
    reals: &mut Concatenation<f64>,
) -> Result<(), GpuError> {
    let mut cell_starts = Vec::with_capacity(model.channels());
    let mut yields = Concatenation::default();
    let mut variances = Concatenation::default();
    for channel in 0..model.channels() {
        cell_starts.push(position(yields.numbers.len())?);
        let bins = model.channel_bins(channel).len();
        for strip in model.channel_strips(channel) {
            let first = model.strip_cell_start[strip] as usize;
            yields.append(&model.cell_yield[first..first + bins])?;
            variances.append(&model.cell_variance[first..first + bins])?;
        }
    }
    layout.channel_bin_start_at = indices.append(&model.channel_bin_start)?;
    layout.channel_strip_start_at = indices.append(&model.channel_strip_start)?;
    layout.channel_cell_start_at = indices.append(&cell_starts)?;
    layout.strip_group_at = indices.append(&model.strip_group)?;
    layout.strip_template_at = indices.append(&model.strip_template)?;
    layout.cell_yield_at = reals.append(&yields.numbers)?;
    layout.cell_variance_at = reals.append(&variances.numbers)?;
    Ok(())
}

/// The templates. The effects of a morph are the linear ones and then the smooth ones, both padded.
fn pack_templates(
    model: &FlatModel,
    layout: &mut Layout,
    indices: &mut Concatenation<u32>,
    reals: &mut Concatenation<f64>,
) -> Result<(), GpuError> {
    let mut base_starts = Vec::with_capacity(model.templates());
    let mut effect_starts = Vec::with_capacity(model.templates());
    let mut bases = Concatenation::default();
    let mut effects = Concatenation::default();
    for template in 0..model.templates() {
        base_starts.push(
            bases.append(&model.template_base[range_of(&model.template_base_start, template)])?,
        );
        effect_starts.push(position(effects.numbers.len())?);
        for morph in range_of(&model.template_morph_start, template) {
            let bins = range_of(&model.morph_effect_start, morph);
            effects.append(&model.morph_linear[bins.clone()])?;
            effects.append(&model.morph_smooth[bins])?;
        }
    }
    layout.template_flags_at = indices.append(&model.template_flags)?;
    layout.template_base_start_at = indices.append(&base_starts)?;
    layout.template_morph_start_at = indices.append(&model.template_morph_start)?;
    layout.template_effect_start_at = indices.append(&effect_starts)?;
    layout.morph_drive_at = indices.append(&model.morph_drive)?;
    layout.template_base_at = reals.append(&bases.numbers)?;
    layout.effects_at = reals.append(&effects.numbers)?;
    Ok(())
}

fn pack_bins_and_constraints(
    model: &FlatModel,
    layout: &mut Layout,
    indices: &mut Concatenation<u32>,
    reals: &mut Concatenation<f64>,
) -> Result<(), GpuError> {
    layout.bin_flags_at = indices.append(&model.bin_flags)?;
    layout.gaussian_parameter_at = indices.append(&model.gaussian_parameter)?;
    layout.poisson_parameter_at = indices.append(&model.poisson_parameter)?;
    layout.shift_lower_at = reals.append(&model.shift_lower)?;
    layout.shift_upper_at = reals.append(&model.shift_upper)?;
    layout.shift_frozen_at = reals.append(&model.shift_frozen)?;
    layout.gaussian_weight_down_at = reals.append(&model.gaussian_weight_down)?;
    layout.gaussian_weight_up_at = reals.append(&model.gaussian_weight_up)?;
    Ok(())
}

/// The arrays of a setting in [`PackedModel::pack_settings`].
fn place_setting(model: &FlatModel, layout: &mut Layout) -> Result<u32, GpuError> {
    let parameters = model.parameters;
    let stride = padded(parameters)?;
    let matrix = parameters
        .checked_mul(stride)
        .ok_or_else(|| GpuError::InvalidPlan("the model has more than 2^32 numbers".to_owned()))?;
    let mut setting = Allocation::default();
    layout.lower_at = setting.reserve(parameters)?;
    layout.upper_at = setting.reserve(parameters)?;
    layout.is_poi_at = setting.reserve(parameters)?;
    layout.metric_poi_free_at = setting.reserve(matrix)?;
    layout.metric_poi_held_at = setting.reserve(matrix)?;
    position(setting.size)
}

fn place_data(model: &FlatModel, layout: &mut Layout) -> Result<u32, GpuError> {
    let mut data = Allocation::default();
    layout.observed_at = data.reserve(model.bins())?;
    layout.shift_observed_at = data.reserve(model.bins())?;
    layout.global_observed_at = data.reserve(model.parameters)?;
    position(data.size)
}

fn place_memory(model: &FlatModel, layout: &mut Layout) -> Result<u32, GpuError> {
    let mut memory = Allocation::default();
    let parameters = model.parameters;
    let stride = padded(parameters)?;
    let history_block = HISTORY
        .checked_mul(stride)
        .ok_or_else(|| GpuError::InvalidPlan("the model has more than 2^32 numbers".to_owned()))?;
    layout.point_at = memory.reserve(parameters)?;
    layout.gradient_at = memory.reserve(parameters)?;
    layout.trial_at = memory.reserve(parameters)?;
    layout.trial_gradient_at = memory.reserve(parameters)?;
    layout.direction_at = memory.reserve(parameters)?;
    layout.residual_at = memory.reserve(parameters)?;
    layout.is_free_at = memory.reserve(parameters)?;
    layout.steps_at = memory.reserve(history_block)?;
    layout.changes_at = memory.reserve(history_block)?;
    layout.inverse_curvature_at = memory.reserve(HISTORY)?;
    layout.projection_at = memory.reserve(HISTORY)?;
    layout.nll_at = memory.reserve(1)?;
    layout.slope_at = memory.reserve(1)?;
    layout.step_at = memory.reserve(1)?;
    layout.distance_at = memory.reserve(1)?;

    layout.drive_value_at = memory.reserve(model.drives())?;
    layout.drive_smooth_at = memory.reserve(model.drives())?;
    layout.drive_smooth_slope_at = memory.reserve(model.drives())?;
    layout.drive_adjoint_at = memory.reserve(model.drives())?;
    layout.group_high_at = memory.reserve(model.groups())?;
    layout.group_low_at = memory.reserve(model.groups())?;
    layout.group_exponential_at = memory.reserve(model.groups())?;
    layout.group_adjoint_at = memory.reserve(model.groups())?;

    // the channels are evaluated one after the other, in the same memory
    let (most_bins, most_strips, most_cells) =
        model.largest_channel(|bins| bins.next_multiple_of(LANES));
    layout.strip_high_at = memory.reserve(most_strips)?;
    layout.strip_low_at = memory.reserve(most_strips)?;
    layout.strip_inverse_total_at = memory.reserve(most_strips)?;
    layout.shape_at = memory.reserve(most_cells)?;
    layout.bin_slope_at = memory.reserve(most_bins)?;
    layout.bin_error_slope_at = memory.reserve(most_bins)?;
    position(memory.size)
}

fn place_counters(layout: &mut Layout) -> Result<u32, GpuError> {
    let fields = [
        &mut layout.status_at,
        &mut layout.setting_at,
        &mut layout.evaluations_at,
        &mut layout.iterations_at,
        &mut layout.remembered_at,
        &mut layout.newest_at,
        &mut layout.shrinks_at,
        &mut layout.stalls_at,
    ];
    let count = fields.len();
    for (at, field) in (0..).zip(fields) {
        *field = at;
    }
    position(padded(count)?)
}

fn place_exchange(model: &FlatModel, layout: &mut Layout) -> Result<u32, GpuError> {
    let mut exchange = Allocation::default();
    layout.host_point_at = exchange.reserve(model.parameters)?;
    layout.host_step_at = exchange.reserve(model.parameters)?;
    layout.host_nll_at = exchange.reserve(1)?;
    position(exchange.size)
}

/// The length of a buffer with `per_toy` interleaved numbers of each of `toys` toys. The last group may have gaps.
pub(crate) fn interleaved_length(toys: usize, per_toy: u32) -> Result<usize, GpuError> {
    toys.checked_next_multiple_of(TOYS_PER_GROUP)
        .and_then(|padded_toys| padded_toys.checked_mul(per_toy as usize))
        .ok_or_else(|| GpuError::Execution("batch buffer size overflows address space".to_owned()))
}

/// The most toys up to `toys` that fill their groups, as the buffers have only whole ones. At least 1.
pub(crate) fn whole_groups(toys: usize) -> usize {
    (toys / TOYS_PER_GROUP * TOYS_PER_GROUP).max(1)
}

/// Where number `item` of toy `toy` is in a buffer with `per_toy` numbers of each (`first_number` and `interleaved` in
/// `kernels/nll.h`).
pub(crate) fn interleaved(toy: usize, item: usize, per_toy: u32) -> usize {
    let first =
        toy / TOYS_PER_GROUP * TOYS_PER_GROUP * per_toy as usize + toy % TOYS_PER_GROUP * LANES;
    first + item / LANES * LANES * TOYS_PER_GROUP + item % LANES
}

/// Write `rows`, one row of equal length per toy, into the interleaved `buffer`, from number `at` of each toy on.
pub(crate) fn write_rows<R: Real>(
    rows: &[f64],
    toys: usize,
    at: u32,
    per_toy: u32,
    buffer: &mut [R],
) {
    if toys == 0 {
        return;
    }
    let items = rows.len() / toys;
    if items == 0 {
        return;
    }
    in_parallel(
        buffer,
        per_toy as usize * TOYS_PER_GROUP,
        |group, interleaved_group| {
            let rows = rows.chunks_exact(items).skip(group * TOYS_PER_GROUP);
            for (toy, row) in rows.take(TOYS_PER_GROUP).enumerate() {
                for (item, &value) in row.iter().enumerate() {
                    interleaved_group[interleaved(toy, at as usize + item, per_toy)] =
                        R::from_f64(value);
                }
            }
        },
    );
}

/// Call `work(i, chunk)` for every chunk of `chunk_length` numbers, on all cores if there are many.
///
/// These are plain threads because the caller holds the lock of a device. A worker of a thread pool that waits here
/// could be given another task that waits for the same lock.
fn in_parallel<T: Send>(
    numbers: &mut [T],
    chunk_length: usize,
    work: impl Fn(usize, &mut [T]) + Sync,
) {
    const FEW: usize = 1 << 16;
    if numbers.is_empty() {
        return;
    }
    let chunks = numbers.len().div_ceil(chunk_length);
    let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    let chunks_per_part = if numbers.len() < FEW {
        chunks
    } else {
        chunks.div_ceil(cores)
    };
    let do_part = |part: usize, numbers: &mut [T]| {
        for (i, chunk) in numbers.chunks_mut(chunk_length).enumerate() {
            work(part * chunks_per_part + i, chunk);
        }
    };
    if chunks_per_part == chunks {
        return do_part(0, numbers);
    }
    std::thread::scope(|scope| {
        for (part, numbers) in numbers
            .chunks_mut(chunks_per_part * chunk_length)
            .enumerate()
        {
            let do_part = &do_part;
            scope.spawn(move || do_part(part, numbers));
        }
    });
}
