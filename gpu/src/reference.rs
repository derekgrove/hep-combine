//! The algorithm of `kernels/nll.h` in safe Rust and single precision, function by function.
//!
//! It is what a device is compared with, and it makes the batched fits run where there is no GPU. Its numbers are those
//! of a single-precision device up to rounding: it adds the same terms, but one at a time instead of four. It is not a
//! fast path: the double-precision fits of `hep-combine` are the ones for a CPU.

#![forbid(unsafe_code)]

use std::ops::Range;
use std::time::Instant;

use crate::packed::{PackedModel, HISTORY};
use crate::plan::{
    bin_flag, range_of, template_flag, validate_points, Evaluations, FitBatch, FitBatchEnd, FitEnd,
    FitSetting, FlatModel, ToyData, NO_TEMPLATE,
};
use crate::{Device, DeviceInfo, DeviceKind, EnsembleFitter, GpuError, Probe};

/// Combine's floor of a morphed template bin (`SMALLEST_SHAPE` in `kernels/nll.h`).
const SMALLEST_SHAPE: f32 = 1e-9;

// The constants of single precision in `kernels/nll.h`.
const MAX_EXPONENT_ARG: f32 = 88.722_83;
const MIN_EXPONENT_ARG: f32 = -104.0;
pub(crate) const EXPONENTIAL_TERMS: u32 = 9;
pub(crate) const DEVIANCE_TERMS: u32 = 8;
const SMALL_EDM: f32 = 1e-6;

/// The reference implementation as a device.
pub(crate) struct ReferenceDevice {
    info: DeviceInfo,
}

impl ReferenceDevice {
    pub fn new() -> Self {
        let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
        Self {
            info: DeviceInfo {
                kind: DeviceKind::Reference,
                name: format!("reference implementation on {cores} cores"),
                precision_bits: 32,
            },
        }
    }
}

impl Device for ReferenceDevice {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn prepare(
        &self,
        model: &FlatModel,
        probe: &Probe,
    ) -> Result<Box<dyn EnsembleFitter>, GpuError> {
        // packing checks the model, and finds the same limits on its size as for a device
        PackedModel::new(model)?;
        let fitter = ReferenceFitter {
            info: self.info.clone(),
            model: SingleModel::new(model),
            shape: model.clone(),
        };
        probe.check(&fitter)?;
        Ok(Box::new(fitter))
    }
}

struct ReferenceFitter {
    info: DeviceInfo,
    model: SingleModel,
    shape: FlatModel,
}

impl EnsembleFitter for ReferenceFitter {
    fn info(&self) -> &DeviceInfo {
        &self.info
    }

    fn evaluate(&self, data: &ToyData, points: &[f64]) -> Result<Evaluations, GpuError> {
        data.validate(&self.shape)?;
        validate_points(points, data.toys, &self.shape)?;
        let results = for_each_toy(data.toys, |toy| {
            let mut likelihood = ToyLikelihood::new(&self.model, SingleData::of_toy(data, toy));
            let mut gradient = vec![0.0; self.shape.parameters];
            let deviance = likelihood.evaluate(&row(points, data.toys, toy), &mut gradient);
            (deviance, gradient)
        });
        let mut evaluations = Evaluations::default();
        for (deviance, gradient) in results {
            evaluations.deviance.push(f64::from(deviance));
            evaluations
                .gradient
                .extend(gradient.into_iter().map(f64::from));
        }
        Ok(evaluations)
    }

    fn fit(&self, batch: &FitBatch) -> Result<FitBatchEnd, GpuError> {
        batch.validate(&self.shape)?;
        let start = Instant::now();
        let settings: Vec<SingleSetting> = batch.settings.iter().map(SingleSetting::new).collect();
        let toys = for_each_toy(batch.data.toys, |toy| self.fit_toy(batch, &settings, toy));
        Ok(FitBatchEnd {
            toys: toys.into_iter().collect::<Result<_, _>>()?,
            device_ms: start.elapsed().as_secs_f64() * 1e3,
        })
    }
}

impl ReferenceFitter {
    /// The fits of one toy, one after the other.
    fn fit_toy(
        &self,
        batch: &FitBatch,
        settings: &[SingleSetting],
        toy: usize,
    ) -> Result<Vec<FitEnd>, GpuError> {
        let mut likelihood = ToyLikelihood::new(&self.model, SingleData::of_toy(batch.data, toy));
        let mut ends = Vec::new();
        while let Some(next) = (batch.next_fit)(toy, &ends) {
            next.validate(settings.len(), self.shape.parameters)?;
            let mut fit = ToyFit::new(
                &mut likelihood,
                &settings[next.setting],
                &next.start,
                batch.tolerance,
            );
            fit.run(batch.max_evaluations);
            ends.push(fit.into_end(&batch.settings[next.setting], next.start));
        }
        Ok(ends)
    }
}

/// `work(toy)` for every toy, on all cores, in the order of the toys.
fn for_each_toy<T: Send>(toys: usize, work: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let cores = std::thread::available_parallelism().map_or(1, |cores| cores.get());
    let toys_per_part = toys.div_ceil(cores).max(1);
    let mut results: Vec<Option<T>> = Vec::new();
    results.resize_with(toys, || None);
    std::thread::scope(|scope| {
        for (part, slots) in results.chunks_mut(toys_per_part).enumerate() {
            let work = &work;
            scope.spawn(move || {
                for (i, slot) in slots.iter_mut().enumerate() {
                    *slot = Some(work(part * toys_per_part + i));
                }
            });
        }
    });
    results.into_iter().flatten().collect()
}

fn single(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&value| value as f32).collect()
}

/// The part of `values` of toy `toy`, if all of `toys` toys have as many.
fn row(values: &[f64], toys: usize, toy: usize) -> Vec<f32> {
    let items = values.len() / toys;
    single(&values[toy * items..(toy + 1) * items])
}

/// The numbers of a [`FlatModel`] in single precision, with its indices.
struct SingleModel {
    indices: FlatModel,
    drive_scale: Vec<f32>,
    drive_region: Vec<f32>,
    term_linear: Vec<f32>,
    term_smooth: Vec<f32>,
    cell_yield: Vec<f32>,
    cell_variance: Vec<f32>,
    template_base: Vec<f32>,
    morph_linear: Vec<f32>,
    morph_smooth: Vec<f32>,
    shift_lower: Vec<f32>,
    shift_upper: Vec<f32>,
    shift_frozen: Vec<f32>,
    gaussian_weight_down: Vec<f32>,
    gaussian_weight_up: Vec<f32>,
}

impl SingleModel {
    fn new(model: &FlatModel) -> Self {
        Self {
            indices: model.clone(),
            drive_scale: single(&model.drive_scale),
            drive_region: single(&model.drive_region),
            term_linear: single(&model.term_linear),
            term_smooth: single(&model.term_smooth),
            cell_yield: single(&model.cell_yield),
            cell_variance: single(&model.cell_variance),
            template_base: single(&model.template_base),
            morph_linear: single(&model.morph_linear),
            morph_smooth: single(&model.morph_smooth),
            shift_lower: single(&model.shift_lower),
            shift_upper: single(&model.shift_upper),
            shift_frozen: single(&model.shift_frozen),
            gaussian_weight_down: single(&model.gaussian_weight_down),
            gaussian_weight_up: single(&model.gaussian_weight_up),
        }
    }
}

/// A [`FitSetting`] in single precision.
struct SingleSetting {
    lower: Vec<f32>,
    upper: Vec<f32>,
    is_poi: Vec<bool>,
    inverse_poi_free: Vec<f32>,
    inverse_poi_held: Vec<f32>,
}

impl SingleSetting {
    fn new(setting: &FitSetting) -> Self {
        let mut is_poi = vec![false; setting.lower.len()];
        for &poi in &setting.metric.pois {
            is_poi[poi as usize] = true;
        }
        Self {
            lower: single(setting.lower),
            upper: single(setting.upper),
            is_poi,
            inverse_poi_free: single(&setting.metric.inverse_poi_free),
            inverse_poi_held: single(&setting.metric.inverse_poi_held),
        }
    }
}

// ---- arithmetic ----

/// The unevaluated sum high + low, with |low| much smaller than |high|: twice the precision of a number.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct Pair {
    high: f32,
    low: f32,
}

/// Knuth's error-free sum: high + low = a + b exactly.
fn two_sum(a: f32, b: f32) -> Pair {
    let high = a + b;
    let b_part = high - a;
    let low = (a - (high - b_part)) + (b - b_part);
    Pair { high, low }
}

impl Pair {
    fn value(self) -> f32 {
        self.high + self.low
    }

    /// `self + b`, for a running sum. A sum that is infinite stays so, where `two_sum` would subtract infinities.
    fn add(self, b: f32) -> Self {
        if !self.high.is_finite() || !b.is_finite() {
            return Self {
                high: self.high + b,
                low: 0.0,
            };
        }
        let sum = two_sum(self.high, b);
        Self {
            high: sum.high,
            low: sum.low + self.low,
        }
    }

    fn multiply(self, b: f32) -> Self {
        let high = self.high * b;
        if !high.is_finite() {
            return Self { high, low: 0.0 };
        }
        Self {
            high,
            low: self.high.mul_add(b, -high) + self.low * b,
        }
    }

    fn divide(self, divisor: Self) -> Self {
        let high = self.high / divisor.high;
        if !high.is_finite() {
            return Self { high, low: 0.0 };
        }
        let remainder = (-high).mul_add(divisor.high, self.high) + (self.low - high * divisor.low);
        Self {
            high,
            low: remainder / divisor.high,
        }
    }
}

/// exp(x) as 2^k (1 + expm1(rest)): a rounded exponential would scale all cells that share the factor in the same
/// direction.
fn exponential(x: f32) -> Pair {
    if x.is_nan() {
        return Pair { high: x, low: x };
    }
    if x > MAX_EXPONENT_ARG {
        return Pair {
            high: f32::INFINITY,
            low: 0.0,
        };
    }
    if x < MIN_EXPONENT_ARG {
        return Pair::default();
    }
    const LOG2_HIGH: f32 = 0.693_145_75; // few bits, so that power * LOG2_HIGH is exact
    const LOG2_LOW: f32 = 1.428_606_8e-6;
    let power = (x / (LOG2_HIGH + LOG2_LOW)).round_ties_even();
    let rest = (x - power * LOG2_HIGH) - power * LOG2_LOW;
    let mut series = 1.0;
    for term in (2..=EXPONENTIAL_TERMS).rev() {
        series = (rest * series).mul_add(1.0 / term as f32, 1.0);
    }
    // 2^k in two factors: just below the largest number, 2^k itself is infinite while 2^k (1 + expm1(rest)) is not
    let k = power as i32;
    let (first_scale, second_scale) = (power_of_two(k / 2), power_of_two(k - k / 2));
    let unscaled = two_sum(1.0, rest * series);
    let high = unscaled.high * first_scale * second_scale;
    let low = match high.is_finite() {
        true => unscaled.low * first_scale * second_scale,
        false => 0.0,
    };
    Pair { high, low }
}

/// 2^k, for |k| < 127.
fn power_of_two(k: i32) -> f32 {
    f32::from_bits(((127 + k) as u32) << 23)
}

// ---- bins ----

/// The likelihood of a bin at the best value of its Barlow-Beeston-lite parameter, and its slopes in the summed yield
/// of the cells and in their combined MC error.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct BinTerm {
    nll: f32,
    slope: f32,
    error_slope: f32,
}

/// n (u - log(1 + u)) for n = `observed` > 0 and mu > 0, with u = (mu - n) / n. The sum 1 + u = mu / n is only exact
/// enough for mu > n, so the caller also gives its inverse n / mu.
fn poisson_deviance(observed: f32, u: f32, inverse_ratio: f32) -> f32 {
    if u >= 0.05 {
        return observed * (u - (1.0 + u).ln());
    }
    if u <= -0.05 {
        return observed * (u + inverse_ratio.ln());
    }
    let terms = (2..=DEVIANCE_TERMS).rev();
    let series = terms.fold(0.0, |series: f32, power| {
        (-u).mul_add(series, 1.0 / power as f32)
    });
    observed * u * u * series
}

/// The Poisson term of a bin whose expected yield exceeds the observed count by `excess`.
fn data_term(excess: f32, observed: f32) -> BinTerm {
    let expected = observed + excess;
    if observed == 0.0 {
        // a sum below zero counts as zero, where nothing changes with the yield
        if expected < 0.0 {
            return BinTerm::default();
        }
        return BinTerm {
            nll: expected,
            slope: 1.0,
            error_slope: 0.0,
        };
    }
    if expected > 0.0 {
        return BinTerm {
            nll: poisson_deviance(observed, excess / observed, observed / expected),
            slope: excess / expected,
            error_slope: 0.0,
        };
    }
    BinTerm {
        nll: f32::INFINITY,
        ..BinTerm::default()
    }
}

/// What a bin's likelihood depends on besides its yields.
struct BinData {
    flags: u32,
    observed: f32,
    centre: f32,
    lower: f32,
    upper: f32,
    frozen: f32,
}

/// The likelihood of a bin with summed cell yield V (`total`) and MC variance T^2 (`variance`): see `profile_bin` in
/// `kernels/nll.h` for the equation it solves.
fn profile_bin(bin: &BinData, total: Pair, variance: f32) -> BinTerm {
    let observed = bin.observed;
    let is_masked = bin.flags & bin_flag::IS_MASKED != 0;
    let has_shift = bin.flags & bin_flag::HAS_SHIFT != 0;
    if !is_masked && !(total.high.is_finite() && (variance.is_finite() || !has_shift)) {
        return BinTerm {
            nll: f32::INFINITY,
            slope: 1.0,
            error_slope: 0.0,
        };
    }
    if !has_shift {
        if is_masked {
            return BinTerm::default();
        }
        return data_term(total.add(-observed).value(), observed);
    }

    let is_frozen = bin.flags & bin_flag::SHIFT_IS_FROZEN != 0;
    let error = variance.sqrt();
    let mut shift = if is_frozen {
        bin.frozen
    } else {
        bin.centre.clamp(bin.lower, bin.upper)
    };

    if !is_masked && !is_frozen && error > 0.0 {
        let difference = total.add(error * bin.centre).add(-observed).value(); // m - n
        let unshifted = observed + difference; // m
        let m_plus_t2 = unshifted + variance;
        let m_minus_t2 = unshifted - variance;
        let root = (m_minus_t2 * m_minus_t2 + 4.0 * variance * observed).sqrt();
        let mut slope = 0.0;
        let mut inverse_ratio = 1.0; // n / mu
        if m_plus_t2 < 0.0 {
            slope = (m_plus_t2 - root) / (2.0 * variance);
            inverse_ratio = 1.0 - slope;
        } else if m_plus_t2 + root != 0.0 {
            let root_minus_m = if m_minus_t2 > 0.0 {
                4.0 * variance * observed / (root + m_minus_t2)
            } else {
                root - m_minus_t2
            };
            slope = 2.0 * difference / (m_plus_t2 + root);
            inverse_ratio = (root_minus_m + 2.0 * observed) / (m_plus_t2 + root);
        }
        let free_shift = bin.centre - error * slope;
        if free_shift >= bin.lower && free_shift <= bin.upper {
            let deviance = if observed == 0.0 {
                (unshifted - variance * slope).max(0.0)
            } else {
                poisson_deviance(observed, slope / inverse_ratio, inverse_ratio)
            };
            return BinTerm {
                nll: deviance + 0.5 * variance * slope * slope,
                slope,
                error_slope: slope * free_shift / error,
            };
        }
        shift = free_shift.clamp(bin.lower, bin.upper);
    }

    let mut term = BinTerm::default();
    if !is_masked {
        term = data_term(total.add(error * shift).add(-observed).value(), observed);
        if error > 0.0 {
            term.error_slope = term.slope * shift / error;
        }
    }
    term.nll += 0.5 * (shift - bin.centre) * (shift - bin.centre);
    term
}

// ---- the likelihood ----

/// The working memory of the likelihood of one toy.
#[derive(Default)]
struct YieldMemory {
    drive_value: Vec<f32>,
    drive_smooth: Vec<f32>,
    drive_smooth_slope: Vec<f32>,
    drive_adjoint: Vec<f32>,
    group_factor: Vec<Pair>,
    group_exponential: Vec<f32>,
    group_adjoint: Vec<f32>,
    strip_factor: Vec<Pair>,
    strip_inverse_total: Vec<f32>,
    shape: Vec<f32>,
    bin_slope: Vec<f32>,
    bin_error_slope: Vec<f32>,
}

/// The data of one toy.
struct SingleData {
    observed: Vec<f32>,
    shift_observed: Vec<f32>,
    global_observed: Vec<f32>,
}

impl SingleData {
    fn of_toy(data: &ToyData, toy: usize) -> Self {
        Self {
            observed: row(&data.observed, data.toys, toy),
            shift_observed: row(&data.shift_observed, data.toys, toy),
            global_observed: row(&data.global_observed, data.toys, toy),
        }
    }
}

/// The bins and strips of a channel.
#[derive(Clone)]
struct ChannelRange {
    bins: Range<usize>,
    strips: Range<usize>,
}

/// The likelihood of one toy.
struct ToyLikelihood<'a> {
    model: &'a SingleModel,
    data: SingleData,
    memory: YieldMemory,
}

impl<'a> ToyLikelihood<'a> {
    fn new(model: &'a SingleModel, data: SingleData) -> Self {
        let (bins, strips, cells) = model.indices.largest_channel(|bins| bins);
        let memory = YieldMemory {
            strip_factor: vec![Pair::default(); strips],
            strip_inverse_total: vec![1.0; strips],
            shape: vec![0.0; cells],
            bin_slope: vec![0.0; bins],
            bin_error_slope: vec![0.0; bins],
            ..YieldMemory::default()
        };
        Self {
            model,
            data,
            memory,
        }
    }

    /// The interpolation of every systematic effect: x = scale * theta and the smooth |x|.
    fn compute_drives(&mut self, point: &[f32]) {
        let memory = &mut self.memory;
        memory.drive_value.clear();
        memory.drive_smooth.clear();
        memory.drive_smooth_slope.clear();
        for (drive, &parameter) in self.model.indices.drive_parameter.iter().enumerate() {
            let x = self.model.drive_scale[drive] * point[parameter as usize];
            let region = self.model.drive_region[drive];
            let (smooth, slope) = if x.abs() < region {
                let u = x / region;
                let u2 = u * u;
                let h = u * (15.0 + u2 * (3.0 * u2 - 10.0)) / 8.0;
                let u_times_h_slope = u * 1.875 * (1.0 - u2) * (1.0 - u2);
                (x * h, h + u_times_h_slope)
            } else {
                (x.abs(), 1.0f32.copysign(x))
            };
            memory.drive_value.push(x);
            memory.drive_smooth.push(smooth);
            memory.drive_smooth_slope.push(slope);
        }
        memory.drive_adjoint.clear();
        memory
            .drive_adjoint
            .resize(self.model.indices.drives(), 0.0);
    }

    /// The normalisation factor of every group of cells.
    fn compute_group_factors(&mut self, point: &[f32]) {
        let (model, indices, memory) = (self.model, &self.model.indices, &mut self.memory);
        memory.group_factor.clear();
        memory.group_exponential.clear();
        for group in 0..indices.groups() {
            let mut exponent = 0.0;
            for term in range_of(&indices.group_term_start, group) {
                let drive = indices.term_drive[term] as usize;
                exponent = memory.drive_value[drive].mul_add(model.term_linear[term], exponent);
                exponent = memory.drive_smooth[drive].mul_add(model.term_smooth[term], exponent);
            }
            let exponential = exponential(exponent);
            let factors = &indices.factor_parameter[range_of(&indices.group_factor_start, group)];
            let factor = factors.iter().fold(exponential, |product, &k| {
                product.multiply(point[k as usize])
            });
            memory.group_exponential.push(exponential.high);
            memory.group_factor.push(factor);
        }
        memory.group_adjoint.clear();
        memory.group_adjoint.resize(indices.groups(), 0.0);
    }

    /// The bins of a morphed template, before they are normalised, in `shape[first..]`. Returns their sum.
    fn compute_template(&mut self, template: usize, bins: usize, first: usize) -> Pair {
        let (model, indices) = (self.model, &self.model.indices);
        let is_log = indices.template_flags[template] & template_flag::IS_LOG != 0;
        let base = &model.template_base[range_of(&indices.template_base_start, template)];
        let shape = &mut self.memory.shape[first..first + bins];
        shape.fill(0.0);
        for morph in range_of(&indices.template_morph_start, template) {
            let drive = indices.morph_drive[morph] as usize;
            let (value, smooth) = (
                self.memory.drive_value[drive],
                self.memory.drive_smooth[drive],
            );
            let bins = range_of(&indices.morph_effect_start, morph);
            let effects = model.morph_linear[bins.clone()]
                .iter()
                .zip(&model.morph_smooth[bins]);
            for (shift, (&linear_effect, &smooth_effect)) in shape.iter_mut().zip(effects) {
                *shift = value.mul_add(linear_effect, *shift);
                *shift = smooth.mul_add(smooth_effect, *shift);
            }
        }
        let mut total = Pair::default();
        for (shift, &base) in shape.iter_mut().zip(base) {
            *shift = match is_log {
                true if base > 0.0 => base * shift.exp(),
                true => 0.0,
                // the sign says that the bin does not move with the shift: `morphed` in `kernels/nll.h`
                false if base + *shift < SMALLEST_SHAPE => -SMALLEST_SHAPE,
                false => base + *shift,
            };
            total = total.add(shift.abs());
        }
        total
    }

    /// The templates of a channel, and what the cells of every strip are multiplied by.
    fn compute_strips(&mut self, channel: &ChannelRange) {
        let bins = channel.bins.len();
        for (i, strip) in channel.strips.clone().enumerate() {
            let indices = &self.model.indices;
            let template = indices.strip_template[strip];
            let mut factor = self.memory.group_factor[indices.strip_group[strip] as usize];
            let mut inverse_total = 1.0;
            if template != NO_TEMPLATE {
                let total = self.compute_template(template as usize, bins, i * bins);
                if indices.template_flags[template as usize] & template_flag::IS_DENSITY != 0 {
                    factor = factor.divide(total);
                    inverse_total = 1.0 / total.high;
                }
            }
            self.memory.strip_factor[i] = factor;
            self.memory.strip_inverse_total[i] = inverse_total;
        }
    }

    /// The yield of a cell for a factor of 1.
    fn cell_yield(&self, channel: &ChannelRange, strip: usize, bin: usize) -> f32 {
        let indices = &self.model.indices;
        let cell_yield = self.model.cell_yield[indices.strip_cell_start[strip] as usize + bin];
        if indices.strip_template[strip] == NO_TEMPLATE {
            return cell_yield;
        }
        let position = (strip - channel.strips.start) * channel.bins.len() + bin;
        cell_yield * self.memory.shape[position].abs()
    }

    /// Sum the cells of every bin of a channel and add the bins to `nll`. Leaves the slopes of the bins in memory.
    fn compute_bins(&mut self, channel: &ChannelRange, mut nll: Pair) -> Pair {
        let (model, indices) = (self.model, &self.model.indices);
        for bin in 0..channel.bins.len() {
            let mut total = Pair::default();
            let mut variance = 0.0f32;
            for (i, strip) in channel.strips.clone().enumerate() {
                let cell_yield = self.cell_yield(channel, strip, bin);
                let factor = self.memory.strip_factor[i];
                total = total.add(cell_yield.mul_add(factor.high, cell_yield * factor.low));
                let group_factor =
                    self.memory.group_factor[indices.strip_group[strip] as usize].high;
                let cell = indices.strip_cell_start[strip] as usize + bin;
                // a cell without an MC error has none for any factor, but 0 times infinity is no number
                if model.cell_variance[cell] > 0.0 {
                    variance =
                        model.cell_variance[cell].mul_add(group_factor * group_factor, variance);
                }
            }
            let j = channel.bins.start + bin;
            let bin_data = BinData {
                flags: indices.bin_flags[j],
                observed: self.data.observed[j],
                centre: self.data.shift_observed[j],
                lower: model.shift_lower[j],
                upper: model.shift_upper[j],
                frozen: model.shift_frozen[j],
            };
            let term = profile_bin(&bin_data, total, variance);
            nll = nll.add(term.nll);
            self.memory.bin_slope[bin] = term.slope;
            self.memory.bin_error_slope[bin] = term.error_slope;
        }
        nll
    }

    /// The chain rule from the bins of a template to the drives of its morphs. `pull` is the slope of the likelihood
    /// in the logarithm of the template's normalisation, which a density does not have.
    fn pull_back_template(&mut self, channel: &ChannelRange, strip: usize, pull: f32) {
        let (model, indices) = (self.model, &self.model.indices);
        let i = strip - channel.strips.start;
        let bins = channel.bins.len();
        let template = indices.strip_template[strip] as usize;
        let flags = indices.template_flags[template];
        let factor = self.memory.strip_factor[i].high;
        let mean_slope = if flags & template_flag::IS_DENSITY != 0 {
            pull * self.memory.strip_inverse_total[i]
        } else {
            0.0
        };
        let first_cell = indices.strip_cell_start[strip] as usize;
        let slope_in_shift = |bin: usize| {
            let shape = self.memory.shape[i * bins + bin];
            let shape_slope = match flags & template_flag::IS_LOG != 0 {
                true => shape,
                false if shape > 0.0 => 1.0,
                false => 0.0, // at the floor (`compute_template`)
            };
            let slope = self.memory.bin_slope[bin] * model.cell_yield[first_cell + bin] * factor
                - mean_slope;
            slope * shape_slope
        };
        let slopes: Vec<f32> = (0..bins).map(slope_in_shift).collect();
        for morph in range_of(&indices.template_morph_start, template) {
            let effects = range_of(&indices.morph_effect_start, morph);
            let linear = inner_product(&slopes, &model.morph_linear[effects.clone()]);
            let smooth = inner_product(&slopes, &model.morph_smooth[effects]);
            let drive = indices.morph_drive[morph] as usize;
            self.memory.drive_adjoint[drive] +=
                linear + self.memory.drive_smooth_slope[drive] * smooth;
        }
    }

    /// The chain rule from the bins of a channel to the normalisation factors of its strips and to their templates.
    fn pull_back_strips(&mut self, channel: &ChannelRange) {
        let (model, indices) = (self.model, &self.model.indices);
        let slopes = &self.memory.bin_slope[..channel.bins.len()];
        if slopes.iter().all(|&slope| slope == 0.0) {
            return; // the factors of a masked channel may be infinite, and 0 times infinity is no number
        }
        for (i, strip) in channel.strips.clone().enumerate() {
            let mut yield_adjoint = 0.0;
            let mut variance_adjoint = 0.0;
            for bin in 0..channel.bins.len() {
                let cell = indices.strip_cell_start[strip] as usize + bin;
                yield_adjoint += self.memory.bin_slope[bin] * self.cell_yield(channel, strip, bin);
                variance_adjoint += self.memory.bin_error_slope[bin] * model.cell_variance[cell];
            }
            let group = indices.strip_group[strip] as usize;
            self.memory.group_adjoint[group] += yield_adjoint * self.memory.strip_inverse_total[i]
                + variance_adjoint * self.memory.group_factor[group].high;
            if indices.strip_template[strip] != NO_TEMPLATE {
                let pull = yield_adjoint * self.memory.strip_factor[i].high;
                self.pull_back_template(channel, strip, pull);
            }
        }
    }

    /// The chain rule from the normalisation factors and the drives to the parameters.
    fn pull_back_parameters(&mut self, point: &[f32], gradient: &mut [f32]) {
        let (model, indices, memory) = (self.model, &self.model.indices, &mut self.memory);
        for group in 0..indices.groups() {
            let adjoint = memory.group_adjoint[group];
            if adjoint == 0.0 {
                continue;
            }
            let log_adjoint = adjoint * memory.group_factor[group].high;
            for term in range_of(&indices.group_term_start, group) {
                let drive = indices.term_drive[term] as usize;
                memory.drive_adjoint[drive] += log_adjoint
                    * (model.term_linear[term]
                        + memory.drive_smooth_slope[drive] * model.term_smooth[term]);
            }
            // the slope in a factor is the product of the others, which also holds where a factor is 0
            let factors = &indices.factor_parameter[range_of(&indices.group_factor_start, group)];
            for (i, &parameter) in factors.iter().enumerate() {
                let others = factors.iter().enumerate().filter(|&(other, _)| other != i);
                let slope = others.fold(
                    adjoint * memory.group_exponential[group],
                    |product, (_, &k)| product * point[k as usize],
                );
                gradient[parameter as usize] += slope;
            }
        }
        for (drive, &parameter) in indices.drive_parameter.iter().enumerate() {
            gradient[parameter as usize] += model.drive_scale[drive] * memory.drive_adjoint[drive];
        }
    }

    /// Add the constraints of the nuisance parameters to `nll` and to the gradient.
    fn add_constraints(&self, point: &[f32], gradient: &mut [f32], mut nll: Pair) -> Pair {
        let model = self.model;
        for (c, &parameter) in model.indices.gaussian_parameter.iter().enumerate() {
            let k = parameter as usize;
            let pull = point[k] - self.data.global_observed[k];
            let weight = if pull >= 0.0 {
                model.gaussian_weight_up[c]
            } else {
                model.gaussian_weight_down[c]
            };
            nll = nll.add(0.5 * pull * pull * weight);
            gradient[k] += pull * weight;
        }
        for &parameter in &model.indices.poisson_parameter {
            let k = parameter as usize;
            let (expected, observed) = (point[k], self.data.global_observed[k]);
            let mut term = data_term(expected - observed, observed);
            if observed == 0.0 {
                // unlike a bin's yield, the parameter itself may go below zero
                term.nll = expected;
                term.slope = 1.0;
            }
            nll = nll.add(term.nll);
            gradient[k] += term.slope;
        }
        nll
    }

    /// The likelihood at `point`, as a deviance (0 for a perfect description of the data), and its gradient.
    fn evaluate(&mut self, point: &[f32], gradient: &mut [f32]) -> f32 {
        gradient.fill(0.0);
        self.compute_drives(point);
        self.compute_group_factors(point);
        let mut nll = Pair::default();
        for channel in 0..self.model.indices.channels() {
            let channel = ChannelRange {
                bins: self.model.indices.channel_bins(channel),
                strips: self.model.indices.channel_strips(channel),
            };
            self.compute_strips(&channel);
            nll = self.compute_bins(&channel, nll);
            self.pull_back_strips(&channel);
        }
        self.pull_back_parameters(point, gradient);
        self.add_constraints(point, gradient, nll).value()
    }
}

// ---- the minimizer ----

/// `FitStatus` in `kernels/nll.h`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FitStatus {
    Runs,
    Converged,
    Stalled,
    Failed,
}

/// A step of the minimizer and how it changed the gradient.
struct RememberedStep {
    step: Vec<f32>,
    change: Vec<f32>,
    inverse_curvature: f32,
}

/// One fit of a toy.
struct ToyFit<'a, 'm> {
    likelihood: &'a mut ToyLikelihood<'m>,
    setting: &'a SingleSetting,
    tolerance: f32,
    point: Vec<f32>,
    gradient: Vec<f32>,
    nll: f32,
    trial: Vec<f32>,
    trial_gradient: Vec<f32>,
    direction: Vec<f32>,
    is_held: Vec<bool>,
    /// The newest is the last.
    remembered: Vec<RememberedStep>,
    slope: f32,
    step: f32,
    /// The smallest estimated distance to the minimum so far.
    distance: f32,
    status: FitStatus,
    evaluations: u32,
    iterations: u32,
    shrinks: u32,
    stalls: u32,
}

impl<'a, 'm> ToyFit<'a, 'm> {
    fn new(
        likelihood: &'a mut ToyLikelihood<'m>,
        setting: &'a SingleSetting,
        start: &[f64],
        tolerance: f64,
    ) -> Self {
        let parameters = start.len();
        Self {
            likelihood,
            setting,
            tolerance: tolerance as f32,
            point: vec![0.0; parameters],
            gradient: vec![0.0; parameters],
            nll: 0.0,
            trial: single(start),
            trial_gradient: vec![0.0; parameters],
            direction: vec![0.0; parameters],
            is_held: vec![false; parameters],
            remembered: Vec::with_capacity(HISTORY),
            slope: 0.0,
            step: 0.0,
            distance: f32::INFINITY,
            status: FitStatus::Runs,
            evaluations: 0,
            iterations: 0,
            shrinks: 0,
            stalls: 0,
        }
    }

    /// Where the fit ended. `setting` is its setting in double precision.
    fn into_end(self, setting: &FitSetting, start: Vec<f64>) -> FitEnd {
        let counts = (self.evaluations, self.iterations);
        match self.status {
            FitStatus::Runs => FitEnd::unconverged(start, counts),
            FitStatus::Failed => {
                let point = self.point.iter().map(|&x| f64::from(x)).collect();
                FitEnd::unconverged(point, counts)
            }
            FitStatus::Converged | FitStatus::Stalled => {
                let double =
                    |values: &[f32]| values.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
                FitEnd::new(
                    setting,
                    &double(&self.point),
                    &double(&self.direction),
                    counts,
                )
            }
        }
    }

    fn evaluate_trial(&mut self) -> f32 {
        self.evaluations += 1;
        self.likelihood
            .evaluate(&self.trial, &mut self.trial_gradient)
    }

    /// Fit with up to `most_evaluations` evaluations.
    fn run(&mut self, most_evaluations: u32) {
        while self.status == FitStatus::Runs && self.evaluations < most_evaluations {
            let trial_nll = self.evaluate_trial();
            self.advance(trial_nll);
        }
    }

    /// Use the likelihood and the gradient at the trial point: accept it and choose the next one, or go back.
    fn advance(&mut self, trial_nll: f32) {
        if self.evaluations == 1 {
            // the start
            self.accept_trial(trial_nll);
            if trial_nll.is_finite() {
                self.begin_step();
            } else {
                self.end(FitStatus::Failed, false);
            }
            return;
        }
        let slope = self.slope_at_trial();
        // The rounding errors of hundreds of bins add up to as much as 1000 units in the last place. Near the minimum
        // the likelihood changes by less, and it is the slope that has to fall.
        let rounding = 1000.0 * f32::EPSILON * (1.0 + self.nll.abs());
        let is_lower =
            trial_nll.is_finite() && slope.is_finite() && trial_nll <= self.nll + rounding;
        let is_too_far = slope > 0.9 * self.slope.abs();
        if is_lower && !is_too_far {
            self.remember_step();
            self.accept_trial(trial_nll);
            self.begin_step();
        } else {
            self.shorten_step(slope);
        }
    }

    /// Make the trial point the accepted one.
    fn accept_trial(&mut self, trial_nll: f32) {
        self.point.copy_from_slice(&self.trial);
        self.gradient.copy_from_slice(&self.trial_gradient);
        self.nll = trial_nll;
        self.shrinks = 0;
    }

    /// End the fit: `end_fit` in `kernels/nll.h`.
    fn end(&mut self, status: FitStatus, has_last_step: bool) {
        self.status = status;
        if !has_last_step {
            self.direction.fill(0.0);
        }
    }

    /// Choose the next trial point from the accepted one, or end the fit: `begin_step` in `kernels/nll.h`.
    fn begin_step(&mut self) {
        let all_pois_held = self.update_held_parameters();
        let setting = self.setting;
        let metric = if all_pois_held {
            &setting.inverse_poi_held
        } else {
            &setting.inverse_poi_free
        };
        let mut slope = self.compute_direction(metric);
        if (slope >= 0.0 || slope.is_nan()) && !self.remembered.is_empty() {
            self.remembered.clear();
            slope = self.compute_direction(metric);
        }
        if slope.is_nan() || slope > 0.0 {
            self.end(FitStatus::Failed, false);
            return;
        }
        let distance = -0.5 * slope;
        if distance <= self.tolerance {
            self.end(FitStatus::Converged, true);
            return;
        }
        const MOST_STALLS: u32 = 6;
        if distance > SMALL_EDM || distance < 0.5 * self.distance {
            self.stalls = 0;
            self.distance = distance;
        } else {
            self.stalls += 1;
        }
        if self.stalls > MOST_STALLS {
            self.end(FitStatus::Stalled, true);
            return;
        }
        self.slope = slope;
        self.step = 1.0;
        self.trial = self.moved(1.0);
        self.iterations += 1;
    }

    /// Go back from a trial point that is too far: to where the slope would be 0 if it changed linearly, within
    /// limits.
    fn shorten_step(&mut self, slope_at_end: f32) {
        const MOST_SHRINKS: u32 = 20;
        self.shrinks += 1;
        if self.shrinks > MOST_SHRINKS {
            self.end(FitStatus::Failed, false);
            return;
        }
        let mut fraction = 0.1;
        if slope_at_end.is_finite() && slope_at_end > self.slope {
            fraction = (self.slope / (self.slope - slope_at_end)).clamp(0.1, 0.5);
        }
        self.step *= fraction;
        self.trial = self.moved(self.step);
    }

    /// The accepted point moved by `step` along the direction, kept in the ranges.
    fn moved(&self, step: f32) -> Vec<f32> {
        let targets = self.point.iter().zip(&self.direction);
        let ranges = self.setting.lower.iter().zip(&self.setting.upper);
        targets
            .zip(ranges)
            .map(|((x, d), (&lower, &upper))| (x + step * d).clamp(lower, upper))
            .collect()
    }

    /// Hold the parameters that are fixed, or at an end of their range with the likelihood falling outwards. True if
    /// all parameters of interest are held.
    fn update_held_parameters(&mut self) -> bool {
        let mut all_pois_held = true;
        for k in 0..self.point.len() {
            let (lower, upper) = (self.setting.lower[k], self.setting.upper[k]);
            let (value, slope) = (self.point[k], self.gradient[k]);
            let is_held = lower >= upper
                || (value <= lower && slope >= 0.0)
                || (value >= upper && slope <= 0.0);
            if is_held != self.is_held[k] {
                self.is_held[k] = is_held;
                self.remembered.clear();
            }
            all_pois_held &= is_held || !self.setting.is_poi[k];
        }
        all_pois_held
    }

    /// The step to the estimated minimum, -H^-1 g: the two-loop recursion of L-BFGS, which corrects the inverse
    /// curvature of the model (`metric`) by the remembered steps. Returns the slope of the likelihood along it.
    fn compute_direction(&mut self, metric: &[f32]) -> f32 {
        let parameters = self.point.len();
        let free = |k: &usize| !self.is_held[*k];
        let mut residual = vec![0.0; parameters];
        for k in (0..parameters).filter(free) {
            residual[k] = self.gradient[k];
        }
        let mut projections = Vec::with_capacity(HISTORY);
        for memory in self.remembered.iter().rev() {
            let projection = memory.inverse_curvature * inner_product(&memory.step, &residual);
            for (r, change) in residual.iter_mut().zip(&memory.change) {
                *r -= projection * change;
            }
            projections.push(projection);
        }
        let mut step = vec![0.0; parameters];
        for k in (0..parameters).filter(free) {
            step[k] = inner_product(&metric[k * parameters..(k + 1) * parameters], &residual);
        }
        for (memory, projection) in self.remembered.iter().zip(projections.iter().rev()) {
            let correction =
                projection - memory.inverse_curvature * inner_product(&memory.change, &step);
            for (s, remembered) in step.iter_mut().zip(&memory.step) {
                *s += correction * remembered;
            }
        }
        self.direction = step.iter().map(|s| -s).collect();
        (0..parameters)
            .filter(free)
            .map(|k| self.direction[k] * self.gradient[k])
            .sum()
    }

    /// The slope of the likelihood at the trial point along the direction, over the parameters inside their ranges.
    fn slope_at_trial(&self) -> f32 {
        let is_inside = |k: &usize| {
            self.trial[*k] > self.setting.lower[*k] && self.trial[*k] < self.setting.upper[*k]
        };
        let inside = (0..self.trial.len()).filter(is_inside);
        inside
            .map(|k| self.trial_gradient[k] * self.direction[k])
            .sum()
    }

    /// Remember the step from the last accepted point to the trial point, unless it is noise or crosses a kink:
    /// `remember_step` in `kernels/nll.h`.
    fn remember_step(&mut self) {
        let difference = |after: &[f32], before: &[f32]| -> Vec<f32> {
            after
                .iter()
                .zip(before)
                .zip(&self.is_held)
                .map(|((a, b), &held)| if held { 0.0 } else { a - b })
                .collect()
        };
        let step = difference(&self.trial, &self.point);
        let change = difference(&self.trial_gradient, &self.gradient);
        let curvature = inner_product(&step, &change);
        if curvature > 0.01 * self.step * self.step * self.slope.abs() {
            if self.remembered.len() == HISTORY {
                self.remembered.remove(0);
            }
            self.remembered.push(RememberedStep {
                step,
                change,
                inverse_curvature: 1.0 / curvature,
            });
        }
    }
}

fn inner_product(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
