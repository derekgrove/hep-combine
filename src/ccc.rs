//! `ChannelCompatibilityCheck` per-channel / per-group signal-strength consistency test (`G4.04`).
//!
//! Splits the primary signal strength `r` into independent parameters `r_<channel>` (or
//! `r_<group>` for user-specified glob/regex channel groups) via [`YieldScale::Param`] while
//! keeping all nuisance parameters shared and correlated across channels. Compares the nominal
//! common-`r` (or fixed-`r`) fit against the alternate split-$r_c$ fit:
//!
//! $$\chi^2_{\mathrm{compat}} = 2\bigl(\mathrm{NLL}_{\mathrm{nom}} - \mathrm{NLL}_{\mathrm{alt}}\bigr),$$
//!
//! with exact degrees of freedom `ndof = n_groups - 1` (or `n_groups` when `fixed_signal_strength`
//! is specified), exact $\chi^2$ $p$-value, per-channel Hesse uncertainties $\sigma_c$, and exact
//! asymmetric Minos / profile-likelihood $1\sigma$ intervals ($\Delta\mathrm{NLL} = 0.5$) computed
//! in parallel via `rayon`.

use std::collections::HashMap;

use rayon::prelude::*;
use regex::Regex;
use serde_json::{json, Value};

use crate::datacard::matches as glob_matches;
use crate::fit::{fit_with, FitResult, Metric};
use crate::formula::Expr;
use crate::model::{Model, YieldExpr, YieldScale};
use crate::multidim::chi2_pvalue;
use crate::profile_scan::ProfileScan;

/// 1D $1\sigma$ profile-likelihood NLL rise ($\Delta\mathrm{NLL} = 0.5$, 68.2689% CL).
const PROFILE_RISE_1SIGMA: f64 = 0.5;

/// Configuration for [`channel_compatibility_check`].
#[derive(Debug, Clone, PartialEq)]
pub struct CccOptions {
    /// Optional explicit `(group_name, glob_or_regex)` channel groupings (matching Combine `--group`).
    ///
    /// When empty, every unique signal-bearing channel gets its own independent `r_<channel>`.
    /// When non-empty, channels matching a pattern share `r_<group_name>`, and unmatched
    /// signal-bearing channels retain their individual `r_<channel>`.
    pub groups: Vec<(String, String)>,
    /// Optional per-group `(group_name, r_min, r_max)` bounds overrides (`--group NAME=MIN,MAX`, `EXT-32b`).
    pub group_ranges: Vec<(String, f64, f64)>,
    /// Lower bound applied to nominal `r` and all per-channel/group signal strengths (default: `-20.0`).
    pub r_min: f64,
    /// Upper bound applied to nominal `r` and all per-channel/group signal strengths (default: `20.0`).
    pub r_max: f64,
    /// Optional fixed nominal signal strength (`--fixedSignalStrength`). When `None`, nominal `r` floats.
    pub fixed_signal_strength: Option<f64>,
    /// EDM convergence tolerance for nominal, alternate, and profile fits (default: `1e-6`).
    pub tolerance: f64,
}

impl Default for CccOptions {
    fn default() -> Self {
        Self {
            groups: Vec::new(),
            group_ranges: Vec::new(),
            r_min: -20.0,
            r_max: 20.0,
            fixed_signal_strength: None,
            tolerance: 1e-6,
        }
    }
}

/// Fitted signal strength and uncertainties for a single channel or channel group in the alternate fit.
#[derive(Debug, Clone, PartialEq)]
pub struct CccChannelResult {
    /// Group or channel label.
    pub group: String,
    /// Parameter name created in the alternate model (`r_<group>`).
    pub param_name: String,
    /// Unmasked channels belonging to this group.
    pub channels: Vec<String>,
    /// Best-fit signal strength $\hat r_c$ in the alternate fit.
    pub r_hat: f64,
    /// Symmetric Hesse uncertainty $\sigma_c$ from the inverse Hessian of the alternate fit.
    pub sigma: f64,
    /// Lower $1\sigma$ profile-likelihood / Minos uncertainty magnitude ($\hat r_c - r_{c,\mathrm{lo}} \ge 0$).
    pub err_lo: f64,
    /// Upper $1\sigma$ profile-likelihood / Minos uncertainty magnitude ($r_{c,\mathrm{hi}} - \hat r_c \ge 0$).
    pub err_hi: f64,
    /// Whether the lower profile crossing reached `r_min` (or the finite-likelihood domain boundary).
    pub lo_at_bound: bool,
    /// Whether the upper profile crossing reached `r_max`.
    pub hi_at_bound: bool,
    /// Standardized pull relative to the nominal signal strength: $(\hat r_c - r_{\mathrm{nom}}) / \sigma_c$.
    pub pull_vs_nominal: f64,
}

impl CccChannelResult {
    /// Serialize this channel/group result to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "group": self.group,
            "param_name": self.param_name,
            "channels": self.channels,
            "r_hat": self.r_hat,
            "sigma": self.sigma,
            "err_lo": self.err_lo,
            "err_hi": self.err_hi,
            "lo_at_bound": self.lo_at_bound,
            "hi_at_bound": self.hi_at_bound,
            "pull_vs_nominal": self.pull_vs_nominal,
        })
    }
}

/// Full result of [`channel_compatibility_check`].
#[derive(Debug, Clone)]
pub struct CccResult {
    /// Compatibility test statistic $\chi^2_{\mathrm{compat}} = 2(\mathrm{NLL}_{\mathrm{nom}} - \mathrm{NLL}_{\mathrm{alt}}) \ge 0$.
    pub chi2: f64,
    /// Degrees of freedom (`n_groups - 1` when nominal `r` floats; `n_groups` when fixed).
    pub ndof: usize,
    /// Asymptotic $\chi^2$ upper-tail compatibility $p$-value.
    pub p_value: f64,
    /// Nominal best-fit (or fixed) common signal strength.
    pub r_nominal: f64,
    /// Nominal symmetric Hesse uncertainty (`0.0` when `fixed_signal_strength.is_some()`).
    pub r_nominal_sigma: f64,
    /// Nominal lower $1\sigma$ profile uncertainty magnitude (`0.0` when fixed).
    pub r_nominal_err_lo: f64,
    /// Nominal upper $1\sigma$ profile uncertainty magnitude (`0.0` when fixed).
    pub r_nominal_err_hi: f64,
    /// Whether nominal `r` was held fixed via `CccOptions::fixed_signal_strength`.
    pub nominal_fixed: bool,
    /// Nominal fit NLL.
    pub nll_nominal: f64,
    /// Alternate split-$r_c$ fit NLL.
    pub nll_alternate: f64,
    /// Full nominal [`FitResult`].
    pub nominal_fit: FitResult,
    /// Full alternate [`FitResult`].
    pub alternate_fit: FitResult,
    /// Per-channel / per-group fitted signal strengths and uncertainties.
    pub channels: Vec<CccChannelResult>,
    /// Unmasked channels that contain no signal cells (kept in the likelihood as shared CRs).
    pub background_only_channels: Vec<String>,
}

impl CccResult {
    /// Human-readable CMS Combine-style summary table of nominal fit, per-channel $\hat r_c$,
    /// and the $\chi^2_{\mathrm{compat}}$ compatibility test.
    pub fn summary_table(&self) -> String {
        let mut lines = Vec::new();
        lines.push("--- ChannelCompatibilityCheck ---".to_string());
        if self.nominal_fixed {
            lines.push(format!("Nominal fit  : r fixed at {:+.4}", self.r_nominal));
        } else {
            lines.push(format!(
                "Nominal fit  : r = {:+.4}  +/- {:.4}  (-{:.4}/+{:.4} profile)",
                self.r_nominal, self.r_nominal_sigma, self.r_nominal_err_lo, self.r_nominal_err_hi
            ));
        }
        lines.push(format!(
            "{:<24} {:>10} {:>10} {:>18} {:>9}",
            "group/channel", "r_hat", "hesse", "profile (-/+)", "pull"
        ));
        for ch in &self.channels {
            let prof = format!("-{:.4}/+{:.4}", ch.err_lo, ch.err_hi);
            lines.push(format!(
                "{:<24} {:+10.4} {:10.4} {:>18} {:+9.2}",
                ch.group, ch.r_hat, ch.sigma, prof, ch.pull_vs_nominal
            ));
        }
        if !self.background_only_channels.is_empty() {
            lines.push(format!(
                "Background-only channels (no signal): {}",
                self.background_only_channels.join(", ")
            ));
        }
        lines.push(format!(
            "Chi2 compatibility = {:.4}  (ndof = {}, p-value = {:.6})",
            self.chi2, self.ndof, self.p_value
        ));
        lines.join("\n")
    }

    /// Serialize this compatibility check result to JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "chi2": self.chi2,
            "ndof": self.ndof,
            "p_value": self.p_value,
            "r_nominal": self.r_nominal,
            "r_nominal_sigma": self.r_nominal_sigma,
            "r_nominal_err_lo": self.r_nominal_err_lo,
            "r_nominal_err_hi": self.r_nominal_err_hi,
            "nominal_fixed": self.nominal_fixed,
            "nll_nominal": self.nll_nominal,
            "nll_alternate": self.nll_alternate,
            "nominal_converged": self.nominal_fit.converged,
            "alternate_converged": self.alternate_fit.converged,
            "channels": self.channels.iter().map(CccChannelResult::to_json).collect::<Vec<_>>(),
            "background_only_channels": self.background_only_channels,
        })
    }
}

/// Which channels a `--group` pattern takes: a regular expression, a glob, or any part of the name.
enum ChannelMatcher {
    Regex(Regex),
    Glob(String),
    Substring(String),
}

impl ChannelMatcher {
    fn compile(pattern: &str) -> Result<Self, String> {
        let trimmed = pattern.trim();
        if trimmed.is_empty() {
            return Err("ccc: empty group pattern".into());
        }
        let is_regex = trimmed.contains(['^', '$', '|', '(', ')', '[', ']', '+', '\\']);
        let marked = trimmed
            .strip_prefix("rgx{")
            .and_then(|rest| rest.strip_suffix('}'));
        if let Some(regex) = marked.or(is_regex.then_some(trimmed)) {
            return Regex::new(regex)
                .map(ChannelMatcher::Regex)
                .map_err(|e| format!("ccc: invalid regex pattern '{pattern}': {e}"));
        }
        Ok(if trimmed.contains(['*', '?']) {
            ChannelMatcher::Glob(trimmed.to_string())
        } else {
            ChannelMatcher::Substring(trimmed.to_string())
        })
    }

    fn is_match(&self, channel: &str) -> bool {
        match self {
            ChannelMatcher::Regex(regex) => regex.is_match(channel),
            ChannelMatcher::Glob(pattern) => glob_matches(pattern, channel),
            ChannelMatcher::Substring(part) => channel.contains(part.as_str()),
        }
    }
}

/// Channels that share one signal strength in the alternate fit.
struct Group {
    name: String,
    channels: Vec<String>,
    /// The range of the signal strength.
    range: (f64, f64),
}

fn check_options(opts: &CccOptions) -> Result<(), String> {
    let is_range = |lo: f64, hi: f64| lo.is_finite() && hi.is_finite() && lo < hi;
    if !is_range(opts.r_min, opts.r_max) {
        return Err(format!(
            "ccc: require finite r_min < r_max, got [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }
    if !(opts.tolerance > 0.0 && opts.tolerance.is_finite()) {
        return Err(format!(
            "ccc: tolerance must be finite and > 0, got {}",
            opts.tolerance
        ));
    }
    if let Some(r0) = opts.fixed_signal_strength.filter(|r0| !r0.is_finite()) {
        return Err(format!(
            "ccc: fixed_signal_strength must be finite, got {r0}"
        ));
    }
    for (name, lo, hi) in &opts.group_ranges {
        let name = name.trim();
        if name.is_empty() {
            return Err("ccc: empty group name in opts.group_ranges".into());
        }
        if !is_range(*lo, *hi) {
            return Err(format!(
                "ccc: invalid per-group range [{lo}, {hi}] for group '{name}' (require finite r_min < r_max)"
            ));
        }
    }
    if opts.groups.iter().any(|(name, _)| name.trim().is_empty()) {
        return Err("ccc: empty group name in opts.groups".into());
    }
    Ok(())
}

/// Whether the yield of a cell is scaled by a parameter, directly or in an expression.
fn scales_with(model: &Model, cell: usize, parameter: usize) -> bool {
    match model.cell_yield_scale[cell] {
        YieldScale::One => false,
        YieldScale::Param(k) => k == parameter,
        YieldScale::Expr(e) => model.yield_exprs[e].args.contains(&parameter),
    }
}

/// The unmasked channels with a signal yield, and those without, both in card order.
fn signal_channels(model: &Model) -> (Vec<String>, Vec<String>) {
    let r = model.primary_poi();
    let mut has_signal = vec![false; model.bins.len()];
    for (cell, &bin) in model.cell_bin.iter().enumerate() {
        let is_signal = model.is_signal[cell] || scales_with(model, cell, r);
        has_signal[bin] |= is_signal && model.rate[cell] != 0.0;
    }
    let (mut signal, mut background_only) = (Vec::new(), Vec::new());
    for (channel, bins) in model.bins_by_channel() {
        let channels = if bins.iter().any(|&bin| has_signal[bin]) {
            &mut signal
        } else {
            &mut background_only
        };
        channels.push(channel.to_string());
    }
    (signal, background_only)
}

/// The groups of the channels with signal, in the order of their first channels. A channel that no pattern takes is a
/// group of its own.
fn grouped(channels: &[String], opts: &CccOptions) -> Result<Vec<Group>, String> {
    let patterns = opts.groups.iter().map(|(_, pattern)| pattern);
    let matchers: Vec<ChannelMatcher> = patterns
        .map(|pattern| ChannelMatcher::compile(pattern))
        .collect::<Result<_, _>>()?;
    let mut is_used = vec![false; matchers.len()];
    let mut groups: Vec<Group> = Vec::new();
    for channel in channels {
        let matcher = matchers.iter().position(|m| m.is_match(channel));
        let name = matcher.map_or(channel.as_str(), |m| {
            is_used[m] = true;
            opts.groups[m].0.trim()
        });
        if let Some(group) = groups.iter_mut().find(|group| group.name == name) {
            group.channels.push(channel.clone());
            continue;
        }
        let ranges = opts.group_ranges.iter().rev();
        let own_range = ranges
            .filter(|(group, ..)| group.trim() == name)
            .map(|&(_, lo, hi)| (lo, hi))
            .next();
        groups.push(Group {
            name: name.to_string(),
            channels: vec![channel.clone()],
            range: own_range.unwrap_or((opts.r_min, opts.r_max)),
        });
    }
    // (a pattern without a channel is a mistake, which would leave channels ungrouped: EXT-32b)
    match is_used.iter().position(|is_used| !is_used) {
        None => Ok(groups),
        Some(m) => Err(format!(
            "ccc: --group '{}' (pattern '{}') matched no signal channels (available: {})",
            opts.groups[m].0.trim(),
            opts.groups[m].1.trim(),
            channels.join(", ")
        )),
    }
}

/// The best of the fits from several starting points.
fn best_fit_of(
    model: &Model,
    fixed: &[(String, f64)],
    starts: &[Vec<f64>],
    tolerance: f64,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let from = |start: &Vec<f64>, log: &dyn Fn(&str)| {
        fit_with(model, fixed, Some(start), tolerance, 50, log)
    };
    let mut best = from(&starts[0], log)?;
    for start in &starts[1..] {
        let fitted = from(start, &crate::quiet)?;
        if fitted.nll.is_finite() && (!best.nll.is_finite() || fitted.nll < best.nll) {
            best = fitted;
        }
    }
    Ok(best)
}

/// `point` with the signal strengths `parameters` at `value`, or at the end of their range that is nearer to it.
fn with_strengths(model: &Model, point: &[f64], parameters: &[usize], value: f64) -> Vec<f64> {
    let mut point = point.to_vec();
    for &k in parameters {
        let (lo, hi) = model.bounds[k];
        point[k] = value.clamp(lo, hi);
    }
    point
}

/// The fit with one signal strength for all channels, and the model with its range.
fn nominal_fit(
    model: &Model,
    opts: &CccOptions,
    log: &dyn Fn(&str),
) -> Result<(Model, FitResult), String> {
    let r = model.primary_poi();
    let mut model = model.clone();
    let mut fixed = Vec::new();
    model.bounds[r] = (opts.r_min, opts.r_max);
    if let Some(r0) = opts.fixed_signal_strength {
        model.bounds[r] = (opts.r_min.min(r0), opts.r_max.max(r0));
        fixed.push((model.names[r].clone(), r0));
    }
    model.initial = with_strengths(&model, &model.initial, &[r], model.initial[r]);

    let mut starts = vec![model.initial.clone()];
    if fixed.is_empty() {
        starts.extend([1.0, 0.0].map(|value| with_strengths(&model, &model.initial, &[r], value)));
    }
    let nominal = best_fit_of(&model, &fixed, &starts, opts.tolerance, log)?;
    if !nominal.nll.is_finite() {
        return Err("ccc: nominal fit produced non-finite NLL".into());
    }
    Ok((model, nominal))
}

/// The alternate model: a signal strength of its own for each group of channels, in place of the common one. All
/// nuisance parameters are still shared, and the nominal model is the case of equal signal strengths (`TOY-17`).
struct SplitModel {
    model: Model,
    /// The parameter of each group's signal strength.
    strengths: Vec<usize>,
    /// The nominal fit in terms of this model.
    nominal_point: Vec<f64>,
}

impl SplitModel {
    fn new(nominal: &Model, groups: &[Group], nominal_fit: &FitResult) -> Result<Self, String> {
        let r = nominal.primary_poi();
        let r_nominal = nominal_fit.point[r];
        let mut model = nominal.clone();
        let mut strengths = Vec::with_capacity(groups.len());
        for Group { name, range, .. } in groups {
            let base = format!("{}_{name}", nominal.names[r]);
            let mut name = base.clone();
            let mut suffix = 1;
            while model.names.contains(&name) {
                name = format!("{base}_{suffix}");
                suffix += 1;
            }
            let initial = r_nominal.clamp(range.0, range.1);
            strengths.push(model.add_parameter(name, initial, *range)?);
        }

        let mut group_of: HashMap<&str, usize> = HashMap::new();
        for (g, group) in groups.iter().enumerate() {
            group_of.extend(group.channels.iter().map(|channel| (channel.as_str(), g)));
        }
        // (a strength that only multiplies a scale without `r` is 1 in the nominal model)
        let mut nominal_strengths = vec![1.0; groups.len()];
        let mut scales: HashMap<(YieldScale, usize), YieldScale> = HashMap::new();
        for (cell, &bin) in nominal.cell_bin.iter().enumerate() {
            let scales_with_r = scales_with(nominal, cell, r);
            if !nominal.is_signal[cell] && !scales_with_r {
                continue;
            }
            let Some(&g) = group_of.get(nominal.channel_of[bin].as_str()) else {
                continue;
            };
            if scales_with_r {
                nominal_strengths[g] = r_nominal;
            }
            let scale = nominal.cell_yield_scale[cell];
            let split = match scales.get(&(scale, g)) {
                Some(&split) => split,
                None => {
                    let split = with_own_strength(&mut model, scale, r, strengths[g])?;
                    scales.insert((scale, g), split);
                    split
                }
            };
            model.structure_mut().cell_yield_scale[cell] = split;
        }

        let mut cells = 0..model.cells.len();
        let is_r_used = cells
            .any(|cell| !model.channel_mask[model.cell_bin[cell]] && scales_with(&model, cell, r));
        if !is_r_used && !model.constant.contains(&r) {
            model.constant.push(r);
        }
        model.redefine_pois(strengths.clone())?;

        let mut nominal_point = model.initial.clone();
        nominal_point[..nominal_fit.point.len()].copy_from_slice(&nominal_fit.point);
        for (&k, strength) in strengths.iter().zip(nominal_strengths) {
            nominal_point[k] = strength;
        }
        for (value, &(lo, hi)) in nominal_point.iter_mut().zip(&model.bounds) {
            *value = value.clamp(lo, hi);
        }
        Ok(SplitModel {
            model,
            strengths,
            nominal_point,
        })
    }

    /// The best fit, which is at least as good as the nominal one.
    fn fit(
        &self,
        nll_nominal: f64,
        tolerance: f64,
        log: &dyn Fn(&str),
    ) -> Result<FitResult, String> {
        let ones = with_strengths(&self.model, &self.model.initial, &self.strengths, 1.0);
        let starts = [self.nominal_point.clone(), ones];
        let best = best_fit_of(&self.model, &[], &starts, tolerance, log)?;
        if !best.nll.is_finite() {
            return Err("ccc: alternate split-r fit produced non-finite NLL".into());
        }
        // (worse than the nominal fit, where it started, only if the minimizer got stuck)
        if best.nll > nll_nominal + 1e-8 {
            let tolerance = (tolerance * 0.1).max(1e-10);
            let start = Some(self.nominal_point.as_slice());
            let again = fit_with(&self.model, &[], start, tolerance, 80, &crate::quiet);
            if let Ok(again) = again {
                if again.nll.is_finite() && again.nll < best.nll {
                    return Ok(again);
                }
            }
        }
        Ok(best)
    }

    /// How many of the signal strengths the channels can measure at all: those whose expected error, from the expected
    /// yields at nominal nuisance parameters and signal strengths of 1, is not larger than twice their range. This is a
    /// property of the model and never depends on the data (`TOY-17`, `EXT-32c`).
    fn n_measurable(&self) -> usize {
        let model = &self.model;
        let nominal = with_strengths(model, &model.nominal(1.0), &self.strengths, 1.0);
        let jacobian = model.sparse_yield_jacobian(&nominal);
        let slopes = jacobian.bin_slopes(model, &self.strengths);
        let information = |slopes: &Vec<f64>| -> f64 {
            let bins = slopes.iter().enumerate();
            let terms = bins
                .filter(|(_, slope)| slope.is_finite())
                .map(|(bin, slope)| {
                    let mc_stat = if model.bb[bin] {
                        jacobian.t_b[bin]
                    } else {
                        0.0
                    };
                    let variance = jacobian.nu_b[bin].max(0.0) + mc_stat * mc_stat;
                    slope * slope / variance.max(1e-12)
                });
            terms.sum()
        };
        let is_measurable = |&(&k, slopes): &(&usize, &Vec<f64>)| {
            let information = information(slopes);
            let (lo, hi) = model.bounds[k];
            information > 0.0
                && information.is_finite()
                && 1.0 / information.sqrt() <= 2.0 * (hi - lo)
        };
        self.strengths
            .iter()
            .zip(&slopes)
            .filter(is_measurable)
            .count()
    }
}

/// The scale of a cell with the signal strength `own` instead of `r`, or in addition to a scale without `r`.
fn with_own_strength(
    model: &mut Model,
    scale: YieldScale,
    r: usize,
    own: usize,
) -> Result<YieldScale, String> {
    let (name, expr, mut args) = match scale {
        YieldScale::One => return Ok(YieldScale::Param(own)),
        YieldScale::Param(k) if k == r => return Ok(YieldScale::Param(own)),
        YieldScale::Param(k) => (model.names[k].clone(), Expr::Arg(0), vec![k]),
        YieldScale::Expr(e) => {
            let YieldExpr { name, expr, args } = model.yield_exprs[e].clone();
            (name, expr, args)
        }
    };
    let expr = if args.contains(&r) {
        for k in args.iter_mut().filter(|k| **k == r) {
            *k = own;
        }
        expr
    } else {
        args.push(own);
        let own = Expr::Arg(args.len() - 1);
        Expr::Binary('*', Box::new(expr), Box::new(own))
    };
    let name = format!("{name}_{}", model.names[own]);
    model.add_yield_expr(name, expr, args).map(YieldScale::Expr)
}

/// How far a parameter can go from its best fit until the profile NLL has risen by 0.5, down and up; `true` with it if
/// the parameter's range, or the region with a finite likelihood, ends before.
fn one_sigma_interval(
    model: &Model,
    best: &FitResult,
    metric: Option<&Metric>,
    k: usize,
) -> Result<[(f64, bool); 2], String> {
    let sigma = best
        .error_of(&model.names[k])
        .filter(|e| e.is_finite() && *e > 1e-8);
    let step = sigma.unwrap_or(0.5).max(1e-3);
    let (lo, hi) = model.bounds[k];
    let mut scan = ProfileScan::new(model, k, best, metric);
    let mut side = |direction: f64, bound: f64| -> Result<(f64, bool), String> {
        let (value, ends) = scan.crossing_or_end(direction, step, PROFILE_RISE_1SIGMA)?;
        let distance = (value - best.point[k]).abs();
        Ok((distance, ends || (value - bound).abs() <= 1e-6))
    };
    Ok([side(-1.0, lo)?, side(1.0, hi)?])
}

/// Run CMS Combine's `ChannelCompatibilityCheck` on `model`.
///
/// 1. Runs the nominal common-`r` fit (or fixed `r = opts.fixed_signal_strength`) within
///    `[opts.r_min, opts.r_max]`.
/// 2. Splits signal cells across channels (or explicit `opts.groups`) using independent
///    `YieldScale::Param` parameters `r_<channel>` / `r_<group>` while keeping all nuisances
///    shared and correlated.
/// 3. Runs the alternate split-$r_c$ fit warm-started from the nominal fit.
/// 4. Computes $\chi^2_{\mathrm{compat}} = 2(\mathrm{NLL}_{\mathrm{nom}} - \mathrm{NLL}_{\mathrm{alt}})$,
///    `ndof`, $\chi^2$ $p$-value, Hesse $\sigma_c$, and parallel asymmetric $1\sigma$ profile
///    (Minos) intervals for every channel/group.
pub fn channel_compatibility_check(
    model: &Model,
    opts: &CccOptions,
    log: &dyn Fn(&str),
) -> Result<CccResult, String> {
    check_options(opts)?;
    let (signal_channels, background_only_channels) = signal_channels(model);
    if signal_channels.is_empty() {
        return Err("ccc: model has no unmasked channels with non-zero signal yield".into());
    }
    let groups = grouped(&signal_channels, opts)?;
    let nominal_fixed = opts.fixed_signal_strength.is_some();

    let r = model.primary_poi();
    let (nominal, nominal_fit) = nominal_fit(model, opts, log)?;
    let r_nominal = nominal_fit.point[r];
    let mut r_nominal_sigma = 0.0;
    let mut nominal_interval = [(0.0, false); 2];
    if !nominal_fixed {
        r_nominal_sigma = nominal_fit.error_of(&model.names[r]).unwrap_or(0.0);
        let metric = Metric::from_model(&nominal, &nominal_fit.point, &[]);
        nominal_interval = one_sigma_interval(&nominal, &nominal_fit, metric.as_ref(), r)?;
    }

    let split = SplitModel::new(model, &groups, &nominal_fit)?;
    let alternate_fit = split.fit(nominal_fit.nll, opts.tolerance, log)?;
    let metric = Metric::from_model(&split.model, &alternate_fit.point, &[]);
    let result_of = |(group, &k): (Group, &usize)| -> Result<CccChannelResult, String> {
        let param_name = split.model.names[k].clone();
        let r_hat = alternate_fit.point[k];
        let sigma = alternate_fit.error_of(&param_name).unwrap_or(f64::NAN);
        let [(err_lo, lo_at_bound), (err_hi, hi_at_bound)] =
            one_sigma_interval(&split.model, &alternate_fit, metric.as_ref(), k)?;
        Ok(CccChannelResult {
            group: group.name,
            param_name,
            channels: group.channels,
            r_hat,
            sigma,
            err_lo,
            err_hi,
            lo_at_bound,
            hi_at_bound,
            pull_vs_nominal: if sigma.is_finite() && sigma > 0.0 {
                (r_hat - r_nominal) / sigma
            } else {
                0.0
            },
        })
    };
    let channels: Vec<CccChannelResult> = groups
        .into_par_iter()
        .zip(&split.strengths)
        .map(result_of)
        .collect::<Result<_, _>>()?;

    let chi2 = (2.0 * (nominal_fit.nll - alternate_fit.nll)).max(0.0);
    let n_common = usize::from(!nominal_fixed);
    let ndof = split.n_measurable().saturating_sub(n_common);
    let p_value = if ndof == 0 {
        1.0
    } else {
        chi2_pvalue(chi2, ndof)
    };
    log(&format!(
        "ChannelCompatibilityCheck: chi2 = {chi2:.4} (ndof = {ndof}, p = {p_value:.6}) across {} group(s)",
        channels.len()
    ));

    let [(r_nominal_err_lo, _), (r_nominal_err_hi, _)] = nominal_interval;
    Ok(CccResult {
        chi2,
        ndof,
        p_value,
        r_nominal,
        r_nominal_sigma,
        r_nominal_err_lo,
        r_nominal_err_hi,
        nominal_fixed,
        nll_nominal: nominal_fit.nll,
        nll_alternate: alternate_fit.nll,
        nominal_fit,
        alternate_fit,
        channels,
        background_only_channels,
    })
}
