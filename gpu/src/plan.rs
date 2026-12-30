//! What the host hands to a device and gets back: plain arrays, checked before any device sees them.
//!
//! A device does not check the indices it reads with. [`FlatModel::validate`] and [`FitBatch::validate`] do it here
//! instead: every index is below the length of the array it points into, every array has the length its neighbours
//! imply, and every number is finite where the likelihood needs it to be.

use crate::GpuError;

/// `strip_template` of cells whose shape is constant (`NO_TEMPLATE` in `kernels/nll.h`).
pub const NO_TEMPLATE: u32 = u32::MAX;

/// The bits of `FlatModel::bin_flags` (`BinFlag` in `kernels/nll.h`).
pub mod bin_flag {
    /// The bin's data are not in the likelihood.
    pub const IS_MASKED: u32 = 1;
    /// The bin has a Barlow-Beeston-lite parameter.
    pub const HAS_SHIFT: u32 = 2;
    /// The parameter is held at `shift_frozen`.
    pub const SHIFT_IS_FROZEN: u32 = 4;
}

/// The bits of `FlatModel::template_flags` (`TemplateFlag` in `kernels/nll.h`).
pub mod template_flag {
    /// The logarithm of the bins is morphed (`shapeN`).
    pub const IS_LOG: u32 = 1;
    /// The morphed bins are divided by their sum.
    pub const IS_DENSITY: u32 = 2;
}

/// A binned likelihood as arrays.
///
/// - A **drive** is a parameter with the scale and the smooth region of an interpolation. With `x = scale * theta`, an
///   effect that is `linear` and `smooth` adds `linear * x + smooth * w(x)`, where `w` is Combine's smooth version of
///   `|x|`. An lnN effect adds this to the logarithm of a yield, a morph to the bin of a template.
/// - A **group** of cells shares one normalisation factor: the exponential of its lnN effects (`group_term_start` into
///   the `term_*` arrays) times some parameters (`group_factor_start` into `factor_parameter`).
/// - A **channel** is a rectangle of consecutive bins and of **strips**. A strip is a cell in every bin of the channel;
///   its cells share a group and a template.
/// - A **template** has nominal bins and some **morphs**. A morph is a drive with its linear and its smooth effect on
///   every bin of the template.
///
/// Arrays named `*_start` have one element more than there are things to start, so that `[i]..[i + 1]` is the range of
/// the `i`-th.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatModel {
    /// Number of parameters.
    pub parameters: usize,

    /// The parameter of each drive.
    pub drive_parameter: Vec<u32>,
    /// What the parameter is multiplied by.
    pub drive_scale: Vec<f64>,
    /// Up to which |x| the interpolation is smooth.
    pub drive_region: Vec<f64>,

    /// Where each group's lnN effects start.
    pub group_term_start: Vec<u32>,
    /// The drive of each lnN effect.
    pub term_drive: Vec<u32>,
    /// Its linear part, the mean of log kappa up and -log kappa down.
    pub term_linear: Vec<f64>,
    /// Its smooth part, half their difference.
    pub term_smooth: Vec<f64>,
    /// Where each group's free factors start.
    pub group_factor_start: Vec<u32>,
    /// The parameter that is the factor.
    pub factor_parameter: Vec<u32>,

    /// Where each channel's bins start.
    pub channel_bin_start: Vec<u32>,
    /// Where each channel's strips start.
    pub channel_strip_start: Vec<u32>,
    /// The group of each strip.
    pub strip_group: Vec<u32>,
    /// The template of each strip, or [`NO_TEMPLATE`].
    pub strip_template: Vec<u32>,
    /// The cell of each strip in its channel's first bin.
    pub strip_cell_start: Vec<u32>,
    /// What the factor of the group and the bin of the template are multiplied by.
    pub cell_yield: Vec<f64>,
    /// The square of the cell's MC error, for a factor of 1.
    pub cell_variance: Vec<f64>,

    /// [`template_flag`] bits.
    pub template_flags: Vec<u32>,
    /// Where each template's nominal bins start.
    pub template_base_start: Vec<u32>,
    /// The nominal bins.
    pub template_base: Vec<f64>,
    /// Where each template's morphs start.
    pub template_morph_start: Vec<u32>,
    /// The drive of each morph.
    pub morph_drive: Vec<u32>,
    /// Where each morph's effects start.
    pub morph_effect_start: Vec<u32>,
    /// The linear and the smooth effects on the bins.
    pub morph_linear: Vec<f64>,
    pub morph_smooth: Vec<f64>,

    /// [`bin_flag`] bits.
    pub bin_flags: Vec<u32>,
    /// The range of each bin's Barlow-Beeston-lite parameter; it may be infinite.
    pub shift_lower: Vec<f64>,
    pub shift_upper: Vec<f64>,
    /// Its value if it is frozen.
    pub shift_frozen: Vec<f64>,

    /// The parameters with a Gaussian constraint, and its inverse variance below and above the observed value.
    pub gaussian_parameter: Vec<u32>,
    pub gaussian_weight_down: Vec<f64>,
    pub gaussian_weight_up: Vec<f64>,
    /// The parameters with a Poisson constraint.
    pub poisson_parameter: Vec<u32>,
}

impl FlatModel {
    pub fn bins(&self) -> usize {
        self.bin_flags.len()
    }

    pub fn drives(&self) -> usize {
        self.drive_parameter.len()
    }

    pub fn groups(&self) -> usize {
        self.group_term_start.len().saturating_sub(1)
    }

    pub fn channels(&self) -> usize {
        self.channel_bin_start.len().saturating_sub(1)
    }

    pub fn strips(&self) -> usize {
        self.strip_group.len()
    }

    pub fn templates(&self) -> usize {
        self.template_flags.len()
    }

    /// The bins of channel `channel`.
    pub fn channel_bins(&self, channel: usize) -> std::ops::Range<usize> {
        range_of(&self.channel_bin_start, channel)
    }

    /// The strips of channel `channel`.
    pub fn channel_strips(&self, channel: usize) -> std::ops::Range<usize> {
        range_of(&self.channel_strip_start, channel)
    }

    /// The most bins, strips and cells of any channel, if its bins are counted by `count`.
    pub(crate) fn largest_channel(&self, count: impl Fn(usize) -> usize) -> (usize, usize, usize) {
        let mut largest = (0, 0, 0);
        for channel in 0..self.channels() {
            let bins = count(self.channel_bins(channel).len());
            let strips = self.channel_strips(channel).len();
            largest = (
                largest.0.max(bins),
                largest.1.max(strips),
                largest.2.max(bins.saturating_mul(strips)),
            );
        }
        largest
    }

    /// Check every index, length and number.
    pub fn validate(&self) -> Result<(), GpuError> {
        self.validate_drives_and_groups()?;
        self.validate_channels()?;
        self.validate_templates()?;
        self.validate_bins_and_constraints()
    }

    fn validate_drives_and_groups(&self) -> Result<(), GpuError> {
        let drives = self.drives();
        indices_below("drive_parameter", &self.drive_parameter, self.parameters)?;
        finite("drive_scale", &self.drive_scale, drives)?;
        finite("drive_region", &self.drive_region, drives)?;

        let terms = self.term_drive.len();
        starts("group_term_start", &self.group_term_start, terms)?;
        indices_below("term_drive", &self.term_drive, drives)?;
        finite("term_linear", &self.term_linear, terms)?;
        finite("term_smooth", &self.term_smooth, terms)?;

        let factors = self.factor_parameter.len();
        starts("group_factor_start", &self.group_factor_start, factors)?;
        length(
            "group_factor_start",
            self.group_factor_start.len(),
            self.group_term_start.len(),
        )?;
        indices_below("factor_parameter", &self.factor_parameter, self.parameters)
    }

    fn validate_channels(&self) -> Result<(), GpuError> {
        let strips = self.strips();
        starts("channel_bin_start", &self.channel_bin_start, self.bins())?;
        starts("channel_strip_start", &self.channel_strip_start, strips)?;
        length(
            "channel_strip_start",
            self.channel_strip_start.len(),
            self.channel_bin_start.len(),
        )?;
        indices_below("strip_group", &self.strip_group, self.groups())?;
        length("strip_template", self.strip_template.len(), strips)?;
        length("strip_cell_start", self.strip_cell_start.len(), strips)?;
        let cells = self.cell_yield.len();
        finite("cell_yield", &self.cell_yield, cells)?;
        finite("cell_variance", &self.cell_variance, cells)?;
        if self.cell_variance.iter().any(|&variance| variance < 0.0) {
            return Err(invalid("cell_variance", "has a negative element"));
        }
        for channel in 0..self.channels() {
            let bins = self.channel_bins(channel).len();
            for strip in self.channel_strips(channel) {
                let end = (self.strip_cell_start[strip] as usize)
                    .checked_add(bins)
                    .ok_or_else(|| invalid("strip_cell_start", "overflows cell count"))?;
                if end > cells {
                    return Err(invalid(
                        "strip_cell_start",
                        &format!("strip {strip} ends at cell {end} of {cells}"),
                    ));
                }
                let template = self.strip_template[strip];
                if template == NO_TEMPLATE {
                    continue;
                }
                if template as usize >= self.templates() {
                    return Err(invalid(
                        "strip_template",
                        &format!("strip {strip} uses template {template}, which does not exist"),
                    ));
                }
                let base = self.template_base_start.windows(2).nth(template as usize);
                if base.is_none_or(|ends| ends[1].checked_sub(ends[0]) != Some(bins as u32)) {
                    return Err(invalid(
                        "strip_template",
                        &format!("template {template} has not the {bins} bins of strip {strip}"),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_templates(&self) -> Result<(), GpuError> {
        let templates = self.templates();
        let bases = self.template_base.len();
        let morphs = self.morph_drive.len();
        starts("template_base_start", &self.template_base_start, bases)?;
        length(
            "template_base_start",
            self.template_base_start.len(),
            templates + 1,
        )?;
        finite("template_base", &self.template_base, bases)?;
        starts("template_morph_start", &self.template_morph_start, morphs)?;
        length(
            "template_morph_start",
            self.template_morph_start.len(),
            templates + 1,
        )?;
        indices_below("morph_drive", &self.morph_drive, self.drives())?;
        let effects = self.morph_linear.len();
        starts("morph_effect_start", &self.morph_effect_start, effects)?;
        length(
            "morph_effect_start",
            self.morph_effect_start.len(),
            morphs + 1,
        )?;
        finite("morph_linear", &self.morph_linear, effects)?;
        finite("morph_smooth", &self.morph_smooth, effects)?;
        for template in 0..templates {
            let bins = range_of(&self.template_base_start, template).len();
            for morph in range_of(&self.template_morph_start, template) {
                let effects = range_of(&self.morph_effect_start, morph).len();
                if effects != bins {
                    return Err(invalid(
                        "morph_effect_start",
                        &format!("morph {morph} has effects on {effects} bins of the {bins} of its template"),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_bins_and_constraints(&self) -> Result<(), GpuError> {
        let bins = self.bins();
        ranges("shift", &self.shift_lower, &self.shift_upper, bins)?;
        finite("shift_frozen", &self.shift_frozen, bins)?;

        let constraints = self.gaussian_parameter.len();
        indices_below(
            "gaussian_parameter",
            &self.gaussian_parameter,
            self.parameters,
        )?;
        finite(
            "gaussian_weight_down",
            &self.gaussian_weight_down,
            constraints,
        )?;
        finite("gaussian_weight_up", &self.gaussian_weight_up, constraints)?;
        indices_below(
            "poisson_parameter",
            &self.poisson_parameter,
            self.parameters,
        )
    }
}

/// Two inverses of the curvature of the likelihood at a point near the minima: the steps of the fits.
///
/// Both are `parameters` x `parameters`, with zeros in the rows and columns of parameters that are held.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FlatMetric {
    /// The parameters of interest.
    pub pois: Vec<u32>,
    /// The inverse with the parameters of interest free.
    pub inverse_poi_free: Vec<f64>,
    /// The inverse with all of them held.
    pub inverse_poi_held: Vec<f64>,
}

/// The data of some toys, one toy after the other.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToyData {
    pub toys: usize,
    /// The observed counts: `bins` per toy.
    pub observed: Vec<f64>,
    /// The global observables of the Barlow-Beeston-lite parameters: `bins` per toy.
    pub shift_observed: Vec<f64>,
    /// The global observables of the parameters: `parameters` per toy.
    pub global_observed: Vec<f64>,
}

impl ToyData {
    /// Check the lengths and the numbers against the model that the data are for.
    pub fn validate(&self, model: &FlatModel) -> Result<(), GpuError> {
        if u32::try_from(self.toys).is_err() {
            return Err(invalid("toys", "are too many for one batch"));
        }
        let bins = checked_product("observed", self.toys, model.bins())?;
        finite("observed", &self.observed, bins)?;
        if self.observed.iter().any(|&count| count < 0.0) {
            return Err(invalid("observed", "has a negative element"));
        }
        finite("shift_observed", &self.shift_observed, bins)?;
        let parameters = checked_product("global_observed", self.toys, model.parameters)?;
        finite("global_observed", &self.global_observed, parameters)
    }
}

/// What fits of one kind have in common, whatever the toy.
#[derive(Debug, Clone, Copy)]
pub struct FitSetting<'a> {
    /// The range of each parameter. A parameter with an empty range is held.
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub metric: &'a FlatMetric,
}

impl FitSetting<'_> {
    fn validate(&self, parameters: usize) -> Result<(), GpuError> {
        ranges("parameter", self.lower, self.upper, parameters)?;
        indices_below("pois", &self.metric.pois, parameters)?;
        let elements = checked_product("metric", parameters, parameters)?;
        finite("inverse_poi_free", &self.metric.inverse_poi_free, elements)?;
        finite("inverse_poi_held", &self.metric.inverse_poi_held, elements)
    }
}

/// A fit of a toy to start.
#[derive(Debug, Clone, PartialEq)]
pub struct NextFit {
    /// Which of [`FitBatch::settings`] it has.
    pub setting: usize,
    /// The first point.
    pub start: Vec<f64>,
}

impl NextFit {
    pub(crate) fn validate(&self, settings: usize, parameters: usize) -> Result<(), GpuError> {
        if self.setting >= settings || u32::try_from(self.setting).is_err() {
            return Err(invalid(
                "setting",
                &format!(
                    "has the index {}, which is not below {settings}",
                    self.setting
                ),
            ));
        }
        finite("start", &self.start, parameters)
    }
}

/// Chooses the next fit of a toy, given its number and the ends of its fits so far. `None` if it needs no more.
///
/// It is called while the device is held, so it must not wait for other work on the device.
pub type ChooseFit<'a> = dyn Fn(usize, &[FitEnd]) -> Option<NextFit> + Sync + 'a;

/// The fits of a batch of toys. Those of one toy are done one after the other, those of different toys at once.
#[derive(Clone, Copy)]
pub struct FitBatch<'a> {
    pub data: &'a ToyData,
    pub settings: &'a [FitSetting<'a>],
    pub next_fit: &'a ChooseFit<'a>,
    /// The estimated vertical distance to the minimum at which a fit ends.
    pub tolerance: f64,
    /// The most evaluations of the likelihood per fit, at least 1.
    pub max_evaluations: u32,
}

impl FitBatch<'_> {
    /// Check the lengths and the numbers against the model of the fits.
    pub fn validate(&self, model: &FlatModel) -> Result<(), GpuError> {
        self.data.validate(model)?;
        if self.settings.is_empty() {
            return Err(invalid("settings", "is empty"));
        }
        for setting in self.settings {
            setting.validate(model.parameters)?;
        }
        if !(self.tolerance.is_finite() && self.tolerance > 0.0) {
            return Err(invalid("tolerance", "is not a positive number"));
        }
        if self.max_evaluations == 0 {
            return Err(invalid("max_evaluations", "is 0: no fit could start"));
        }
        Ok(())
    }
}

/// Where a fit ended.
///
/// There is no likelihood value here on purpose: a test statistic is the difference of two of them, and the host
/// computes both in double precision at these points.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FitEnd {
    /// All parameters, in double precision.
    pub point: Vec<f64>,
    /// Whether the fit reached the tolerance, or the precision of the device, within the allowed evaluations.
    pub converged: bool,
    /// Evaluations of the likelihood and its gradient.
    pub evaluations: u32,
    /// Steps of the minimizer.
    pub iterations: u32,
}

impl FitEnd {
    /// The end of a fit with `setting`: the point it accepted last, and the step it had left to take. The ranges are
    /// kept in double precision, so a held parameter has exactly its value.
    pub(crate) fn new(
        setting: &FitSetting,
        accepted: &[f64],
        last_step: &[f64],
        (evaluations, iterations): (u32, u32),
    ) -> Self {
        let mut point = Vec::with_capacity(accepted.len());
        for k in 0..accepted.len() {
            let clamped = (accepted[k] + last_step[k])
                .max(setting.lower[k])
                .min(setting.upper[k]);
            point.push(clamped);
        }
        Self {
            // `max` and `min` pass over a NaN
            converged: accepted.iter().chain(last_step).all(|x| x.is_finite()),
            point,
            evaluations,
            iterations,
        }
    }

    /// The end of a fit that failed or ran out of evaluations: nothing is known about the minimum.
    pub(crate) fn unconverged(point: Vec<f64>, (evaluations, iterations): (u32, u32)) -> Self {
        Self {
            point,
            converged: false,
            evaluations,
            iterations,
        }
    }
}

/// The ends of the fits of a batch.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FitBatchEnd {
    /// Per toy, those of its fits, in their order.
    pub toys: Vec<Vec<FitEnd>>,
    /// How long the device computed, in milliseconds.
    pub device_ms: f64,
}

/// Check that `points` are one point for each of `toys` toys.
pub(crate) fn validate_points(
    points: &[f64],
    toys: usize,
    model: &FlatModel,
) -> Result<(), GpuError> {
    let expected = checked_product("points", toys, model.parameters)?;
    finite("points", points, expected)
}

/// The likelihood and its gradient at one point of each toy, for tests of a device.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Evaluations {
    /// The likelihood as a deviance: 0 if every bin and every constraint is met exactly.
    pub deviance: Vec<f64>,
    /// `parameters` per toy.
    pub gradient: Vec<f64>,
}

/// The range of the `i`-th element of what `starts` delimits.
pub(crate) fn range_of(starts: &[u32], i: usize) -> std::ops::Range<usize> {
    starts[i] as usize..starts[i + 1] as usize
}

fn invalid(array: &str, problem: &str) -> GpuError {
    GpuError::InvalidPlan(format!("{array} {problem}"))
}

fn checked_product(array: &str, a: usize, b: usize) -> Result<usize, GpuError> {
    a.checked_mul(b)
        .ok_or_else(|| invalid(array, "overflows the size of an array"))
}

fn length(array: &str, found: usize, expected: usize) -> Result<(), GpuError> {
    if found == expected {
        return Ok(());
    }
    Err(invalid(
        array,
        &format!("has {found} elements instead of {expected}"),
    ))
}

fn finite(array: &str, values: &[f64], expected: usize) -> Result<(), GpuError> {
    length(array, values.len(), expected)?;
    match values.iter().position(|value| !value.is_finite()) {
        None => Ok(()),
        Some(i) => Err(invalid(array, &format!("has {} as element {i}", values[i]))),
    }
}

fn indices_below(array: &str, indices: &[u32], end: usize) -> Result<(), GpuError> {
    match indices.iter().find(|&&index| index as usize >= end) {
        None => Ok(()),
        Some(index) => Err(invalid(
            array,
            &format!("has the index {index}, which is not below {end}"),
        )),
    }
}

/// `starts` begins at 0, never decreases and ends at `end`.
fn starts(array: &str, starts: &[u32], end: usize) -> Result<(), GpuError> {
    let is_monotonic = starts.windows(2).all(|pair| pair[0] <= pair[1]);
    let has_ends =
        starts.first() == Some(&0) && starts.last().map(|&last| last as usize) == Some(end);
    if is_monotonic && has_ends {
        return Ok(());
    }
    Err(invalid(
        array,
        &format!("does not divide 0..{end} into consecutive ranges"),
    ))
}

/// Ranges may be infinite, but not NaN or reversed.
fn ranges(what: &str, lower: &[f64], upper: &[f64], expected: usize) -> Result<(), GpuError> {
    length(&format!("{what}_lower"), lower.len(), expected)?;
    length(&format!("{what}_upper"), upper.len(), expected)?;
    match lower
        .iter()
        .zip(upper)
        .position(|(lo, hi)| !matches!(lo.partial_cmp(hi), Some(order) if order.is_le()))
    {
        None => Ok(()),
        Some(i) => Err(invalid(
            &format!("{what}_lower"),
            &format!(
                "and its upper end give the range [{}, {}] for element {i}",
                lower[i], upper[i]
            ),
        )),
    }
}
