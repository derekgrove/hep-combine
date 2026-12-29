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
use crate::fit::{fit_with, minimize, FitResult, Metric};
use crate::likelihood::should_retry_from_best;
use crate::model::{Model, YieldScale};
use crate::multidim::chi2_pvalue;
use crate::roots::brentq;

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
            "r_hat": json_num(self.r_hat),
            "sigma": json_num(self.sigma),
            "err_lo": json_num(self.err_lo),
            "err_hi": json_num(self.err_hi),
            "lo_at_bound": self.lo_at_bound,
            "hi_at_bound": self.hi_at_bound,
            "pull_vs_nominal": json_num(self.pull_vs_nominal),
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
            "chi2": json_num(self.chi2),
            "ndof": self.ndof,
            "p_value": json_num(self.p_value),
            "r_nominal": json_num(self.r_nominal),
            "r_nominal_sigma": json_num(self.r_nominal_sigma),
            "r_nominal_err_lo": json_num(self.r_nominal_err_lo),
            "r_nominal_err_hi": json_num(self.r_nominal_err_hi),
            "nominal_fixed": self.nominal_fixed,
            "nll_nominal": json_num(self.nll_nominal),
            "nll_alternate": json_num(self.nll_alternate),
            "nominal_converged": self.nominal_fit.converged,
            "alternate_converged": self.alternate_fit.converged,
            "channels": self.channels.iter().map(CccChannelResult::to_json).collect::<Vec<_>>(),
            "background_only_channels": self.background_only_channels,
        })
    }
}

fn json_num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

/// Compiled matcher for a single `--group` channel specification.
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
        if let Some(inner) = trimmed
            .strip_prefix("rgx{")
            .and_then(|s| s.strip_suffix('}'))
        {
            let re = Regex::new(inner)
                .map_err(|e| format!("ccc: invalid regex pattern '{pattern}': {e}"))?;
            return Ok(ChannelMatcher::Regex(re));
        }
        // Check for explicit regex metacharacters (`^`, `$`, `|`, `(`, `[`, `+`, `\`).
        let has_regex_meta = trimmed
            .chars()
            .any(|c| matches!(c, '^' | '$' | '|' | '(' | ')' | '[' | ']' | '+' | '\\'));
        if has_regex_meta {
            let re = Regex::new(trimmed)
                .map_err(|e| format!("ccc: invalid regex pattern '{pattern}': {e}"))?;
            return Ok(ChannelMatcher::Regex(re));
        }
        if trimmed.contains('*') || trimmed.contains('?') {
            return Ok(ChannelMatcher::Glob(trimmed.to_string()));
        }
        Ok(ChannelMatcher::Substring(trimmed.to_string()))
    }

    fn is_match(&self, channel: &str) -> bool {
        match self {
            ChannelMatcher::Regex(re) => re.is_match(channel),
            ChannelMatcher::Glob(pat) => glob_matches(pat, channel),
            ChannelMatcher::Substring(sub) => channel == sub || channel.contains(sub.as_str()),
        }
    }
}

/// Profile NLL 1D crossing solver for parameter `param_name` (index `param_idx`) on `model`
/// starting from global minimum `best`, returning `((err_lo, lo_at_bound), (err_hi, hi_at_bound))`.
fn profile_param_interval(
    model: &Model,
    best: &FitResult,
    metric: Option<&Metric>,
    param_name: &str,
    param_idx: usize,
    rise: f64,
) -> ((f64, bool), (f64, bool)) {
    let x0 = best.point[param_idx];
    let (lo_bound, hi_bound) = model.bounds[param_idx];
    let sigma = best
        .names
        .iter()
        .position(|n| n == param_name)
        .map(|i| best.errors[i])
        .filter(|s| s.is_finite() && *s > 1e-8)
        .unwrap_or(0.5);

    let lo = find_one_sided_crossing(
        model, best, metric, param_name, x0, sigma, -1.0, rise, lo_bound, hi_bound,
    );
    let hi = find_one_sided_crossing(
        model, best, metric, param_name, x0, sigma, 1.0, rise, lo_bound, hi_bound,
    );
    (lo, hi)
}

#[allow(clippy::too_many_arguments)]
fn find_one_sided_crossing(
    model: &Model,
    best: &FitResult,
    metric: Option<&Metric>,
    param_name: &str,
    x0: f64,
    sigma: f64,
    direction: f64,
    rise: f64,
    lo_bound: f64,
    hi_bound: f64,
) -> (f64, bool) {
    if direction < 0.0 && x0 <= lo_bound + 1e-12 {
        return (0.0, true);
    }
    if direction > 0.0 && x0 >= hi_bound - 1e-12 {
        return (0.0, true);
    }

    let min_nll = best.nll;
    let mut cache: Vec<(f64, f64, Vec<f64>)> = vec![(x0, min_nll, best.point.clone())];

    let mut eval_delta = |val: f64| -> Option<f64> {
        if let Some(&(_, cached_nll, _)) = cache.iter().find(|(px, _, _)| *px == val) {
            return Some(cached_nll - min_nll - rise);
        }
        let mut near_idx = 0usize;
        let mut near_dist = f64::INFINITY;
        for (i, (px, _, _)) in cache.iter().enumerate() {
            let d = (px - val).abs();
            if d < near_dist {
                near_dist = d;
                near_idx = i;
            }
        }
        let fixed = [(param_name.to_string(), val)];
        let mut res = match minimize(model, &fixed, Some(&cache[near_idx].2), metric) {
            Ok(r) => r,
            Err(_) => return None,
        };
        if near_idx != 0 {
            let cached_pairs: Vec<(f64, f64)> = cache.iter().map(|&(px, pf, _)| (px, pf)).collect();
            if should_retry_from_best(
                val,
                Some(res.nll),
                res.converged,
                x0,
                min_nll,
                &cached_pairs,
            ) {
                if let Ok(alt) = minimize(model, &fixed, Some(&best.point), metric) {
                    if alt.nll.is_finite() && (!res.nll.is_finite() || alt.nll < res.nll) {
                        res = alt;
                    }
                }
            }
        }
        if !res.nll.is_finite() {
            return None;
        }
        cache.push((val, res.nll, res.point));
        Some(res.nll - min_nll - rise)
    };

    let bound = if direction < 0.0 { lo_bound } else { hi_bound };
    let mut step = sigma.max(1e-3);
    let mut inside_x = x0;
    let mut outside_x = x0;
    let mut found_bracket = false;

    for _ in 0..40 {
        let raw_cand = x0 + direction * step;
        let hit_bound =
            (direction < 0.0 && raw_cand <= bound) || (direction > 0.0 && raw_cand >= bound);
        let cand = if hit_bound { bound } else { raw_cand };

        match eval_delta(cand) {
            Some(f_val) if f_val >= 0.0 => {
                outside_x = cand;
                found_bracket = true;
                break;
            }
            Some(_) => {
                inside_x = cand;
                if hit_bound {
                    // Reached the box bound before DeltaNLL reached `rise`.
                    return ((cand - x0).abs(), true);
                }
                step *= 2.0;
            }
            None => {
                // Crossed a non-finite domain wall (e.g. negative expected bin yield).
                // Binary-search for the finite domain edge between `inside_x` and `cand`.
                let mut a = inside_x;
                let mut b = cand;
                for _ in 0..24 {
                    let mid = 0.5 * (a + b);
                    match eval_delta(mid) {
                        Some(f_mid) if f_mid >= 0.0 => {
                            outside_x = mid;
                            found_bracket = true;
                            break;
                        }
                        Some(_) => a = mid,
                        None => b = mid,
                    }
                }
                if found_bracket {
                    inside_x = a;
                    break;
                }
                return ((a - x0).abs(), true);
            }
        }
    }

    if !found_bracket {
        let edge = if bound.is_finite() { bound } else { inside_x };
        return ((edge - x0).abs(), true);
    }

    let (a, b) = if inside_x < outside_x {
        (inside_x, outside_x)
    } else {
        (outside_x, inside_x)
    };
    let root = brentq(&mut |v| eval_delta(v).unwrap_or(1e6), a, b, 1e-6, 1e-6, 60);
    match root {
        Ok(r) => {
            let at_b = bound.is_finite() && (r - bound).abs() <= 1e-6;
            ((r - x0).abs(), at_b)
        }
        Err(_) => ((outside_x - x0).abs(), false),
    }
}

/// Fit `model` from multiple candidate starts and return the lowest-NLL finite fit.
fn best_fit_multi_start(
    model: &Model,
    fixed: &[(String, f64)],
    starts: &[Vec<f64>],
    tolerance: f64,
    log: &dyn Fn(&str),
) -> Result<FitResult, String> {
    let mut best: Option<FitResult> = None;
    for (idx, start) in starts.iter().enumerate() {
        let cb: &dyn Fn(&str) = if idx == 0 { log } else { &crate::quiet };
        let candidate = fit_with(model, fixed, Some(start), tolerance, 50, cb)?;
        let replace = match &best {
            None => true,
            Some(prev) => {
                candidate.nll.is_finite() && (!prev.nll.is_finite() || candidate.nll < prev.nll)
            }
        };
        if replace {
            best = Some(candidate);
        }
    }
    best.ok_or_else(|| "ccc: no candidate starting points provided".to_string())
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
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_max > opts.r_min) {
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
    if let Some(r0) = opts.fixed_signal_strength {
        if !r0.is_finite() {
            return Err(format!(
                "ccc: fixed_signal_strength must be finite, got {r0}"
            ));
        }
    }

    // Validate optional per-group bounds overrides (`--group NAME=MIN,MAX`, `EXT-32b`).
    let mut group_range_map: HashMap<String, (f64, f64)> = HashMap::new();
    for (gname, lo, hi) in &opts.group_ranges {
        let trimmed = gname.trim();
        if trimmed.is_empty() {
            return Err("ccc: empty group name in opts.group_ranges".into());
        }
        if !(lo.is_finite() && hi.is_finite() && hi > lo) {
            return Err(format!(
                "ccc: invalid per-group range [{lo}, {hi}] for group '{trimmed}' (require finite r_min < r_max)"
            ));
        }
        group_range_map.insert(trimmed.to_string(), (*lo, *hi));
    }

    // Compile explicit group matchers (if any).
    let mut matchers: Vec<(String, String, ChannelMatcher)> = Vec::with_capacity(opts.groups.len());
    for (gname, pat) in &opts.groups {
        let trimmed = gname.trim();
        if trimmed.is_empty() {
            return Err("ccc: empty group name in opts.groups".into());
        }
        matchers.push((
            trimmed.to_string(),
            pat.trim().to_string(),
            ChannelMatcher::compile(pat)?,
        ));
    }

    let orig_poi_idx = model.primary_poi();
    let orig_poi_name = model.names[orig_poi_idx].clone();

    // Collect unique unmasked channels in card order and determine which carry signal.
    let mut channel_order: Vec<String> = Vec::new();
    let mut channel_has_sig: HashMap<String, bool> = HashMap::new();
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        let ch = model
            .channel_of
            .get(j)
            .cloned()
            .unwrap_or_else(|| model.bins[j].clone());
        channel_has_sig.entry(ch.clone()).or_insert_with(|| {
            channel_order.push(ch);
            false
        });
    }
    for i in 0..model.cells.len() {
        let b = model.cell_bin[i];
        if model.channel_mask[b] {
            continue;
        }
        let scales_by_poi = model.is_signal[i]
            || matches!(model.cell_yield_scale[i], YieldScale::Param(k) if k == orig_poi_idx)
            || matches!(model.cell_yield_scale[i], YieldScale::Expr(e) if model.yield_exprs[e].args.contains(&orig_poi_idx));
        if scales_by_poi && model.rate[i] != 0.0 {
            let ch = model
                .channel_of
                .get(b)
                .cloned()
                .unwrap_or_else(|| model.bins[b].clone());
            if let Some(flag) = channel_has_sig.get_mut(&ch) {
                *flag = true;
            }
        }
    }

    let mut signal_channels = Vec::new();
    let mut background_only_channels = Vec::new();
    for ch in channel_order {
        if channel_has_sig.get(&ch).copied().unwrap_or(false) {
            signal_channels.push(ch);
        } else {
            background_only_channels.push(ch);
        }
    }
    if signal_channels.is_empty() {
        return Err("ccc: model has no unmasked channels with non-zero signal yield".into());
    }

    // Assign each signal-bearing channel to a group (preserving first-seen group order).
    let mut group_order: Vec<String> = Vec::new();
    let mut group_channels: HashMap<String, Vec<String>> = HashMap::new();
    let mut channel_to_group: HashMap<String, usize> = HashMap::new();
    let mut matcher_hits: Vec<usize> = vec![0; matchers.len()];

    for ch in &signal_channels {
        let gname = match matchers
            .iter()
            .enumerate()
            .find(|(_, (_, _, m))| m.is_match(ch))
        {
            Some((m_idx, (name, _, _))) => {
                matcher_hits[m_idx] += 1;
                name.clone()
            }
            None => ch.clone(),
        };
        let g_idx = match group_order.iter().position(|g| g == &gname) {
            Some(pos) => pos,
            None => {
                let pos = group_order.len();
                group_order.push(gname.clone());
                pos
            }
        };
        group_channels.entry(gname).or_default().push(ch.clone());
        channel_to_group.insert(ch.clone(), g_idx);
    }

    // Refuse zero-match `--group` specs instead of silently leaving channels ungrouped (`EXT-32b`).
    for ((gname, pat, _), &hits) in matchers.iter().zip(&matcher_hits) {
        if hits == 0 {
            return Err(format!(
                "ccc: --group '{gname}' (pattern '{pat}') matched no signal channels (available: {})",
                signal_channels.join(", ")
            ));
        }
    }

    // 1. Nominal fit (common r or fixed r).
    let mut nom_model = model.clone();
    let nom_bounds = if let Some(r0) = opts.fixed_signal_strength {
        (opts.r_min.min(r0), opts.r_max.max(r0))
    } else {
        (opts.r_min, opts.r_max)
    };
    nom_model.bounds[orig_poi_idx] = nom_bounds;
    nom_model.initial[orig_poi_idx] =
        nom_model.initial[orig_poi_idx].clamp(nom_bounds.0, nom_bounds.1);

    let nom_fixed: Vec<(String, f64)> = match opts.fixed_signal_strength {
        Some(r0) => vec![(orig_poi_name.clone(), r0)],
        None => Vec::new(),
    };
    let mut nom_starts = vec![nom_model.initial.clone()];
    if opts.fixed_signal_strength.is_none() {
        let mut s1 = nom_model.initial.clone();
        s1[orig_poi_idx] = 1.0_f64.clamp(nom_bounds.0, nom_bounds.1);
        nom_starts.push(s1);
        let mut s0 = nom_model.initial.clone();
        s0[orig_poi_idx] = 0.0_f64.clamp(nom_bounds.0, nom_bounds.1);
        nom_starts.push(s0);
    }
    let nominal_fit =
        best_fit_multi_start(&nom_model, &nom_fixed, &nom_starts, opts.tolerance, log)?;
    if !nominal_fit.nll.is_finite() {
        return Err("ccc: nominal fit produced non-finite NLL".into());
    }
    let r_nominal = nominal_fit.point[orig_poi_idx];
    let (r_nominal_sigma, r_nominal_err_lo, r_nominal_err_hi) =
        if opts.fixed_signal_strength.is_some() {
            (0.0, 0.0, 0.0)
        } else {
            let sig = nominal_fit
                .names
                .iter()
                .position(|n| n == &orig_poi_name)
                .map(|i| nominal_fit.errors[i])
                .unwrap_or(0.0);
            let nom_metric = Metric::from_model(&nom_model, &nominal_fit.point, &nom_fixed);
            let ((elo, _), (ehi, _)) = profile_param_interval(
                &nom_model,
                &nominal_fit,
                nom_metric.as_ref(),
                &orig_poi_name,
                orig_poi_idx,
                PROFILE_RISE_1SIGMA,
            );
            (sig, elo, ehi)
        };

    // 2. Build alternate split-r_c model, preserving nesting by substituting `orig_poi_idx -> r_g`
    //    or composing multiplicatively with existing `YieldScale::Expr` / other-POI scales (`TOY-17`).
    let mut alt_model = model.clone();
    let mut group_param_names = Vec::with_capacity(group_order.len());
    let mut group_param_indices = Vec::with_capacity(group_order.len());
    let mut group_bounds: Vec<(f64, f64)> = Vec::with_capacity(group_order.len());
    let mut group_uses_orig_poi_sub = vec![false; group_order.len()];

    for gname in &group_order {
        let mut pname = format!("{orig_poi_name}_{gname}");
        let mut suffix = 1usize;
        while alt_model.names.iter().any(|n| n == &pname) {
            pname = format!("{orig_poi_name}_{gname}_{suffix}");
            suffix += 1;
        }
        let (g_lo, g_hi) = group_range_map
            .get(gname)
            .copied()
            .unwrap_or((opts.r_min, opts.r_max));
        let r_init = r_nominal.clamp(g_lo, g_hi);
        let pidx = alt_model.add_parameter(pname.clone(), r_init, (g_lo, g_hi))?;
        group_param_names.push(pname);
        group_param_indices.push(pidx);
        group_bounds.push((g_lo, g_hi));
    }

    for i in 0..alt_model.cells.len() {
        let b = alt_model.cell_bin[i];
        let refs_orig_poi = matches!(alt_model.cell_yield_scale[i], YieldScale::Param(k) if k == orig_poi_idx)
            || matches!(alt_model.cell_yield_scale[i], YieldScale::Expr(e) if alt_model.yield_exprs[e].args.contains(&orig_poi_idx));
        if !alt_model.is_signal[i] && !refs_orig_poi {
            continue;
        }
        let ch = alt_model
            .channel_of
            .get(b)
            .cloned()
            .unwrap_or_else(|| alt_model.bins[b].clone());
        let Some(&g_idx) = channel_to_group.get(&ch) else {
            continue;
        };
        let pidx = group_param_indices[g_idx];
        let gname = &group_order[g_idx];
        match alt_model.cell_yield_scale[i] {
            YieldScale::Param(k) if k == orig_poi_idx => {
                alt_model.structure_mut().cell_yield_scale[i] = YieldScale::Param(pidx);
                group_uses_orig_poi_sub[g_idx] = true;
            }
            YieldScale::One => {
                alt_model.structure_mut().cell_yield_scale[i] = YieldScale::Param(pidx);
            }
            YieldScale::Param(other_k) => {
                // Compose multiplicatively with the existing non-primary POI/parameter scale
                // (`other_k * r_g`) so the alternate model strictly nests the nominal model.
                let mul_expr = crate::formula::Expr::Binary(
                    '*',
                    Box::new(crate::formula::Expr::Arg(0)),
                    Box::new(crate::formula::Expr::Arg(1)),
                );
                let expr_name = format!("ccc_mul_{}_{}_{}", alt_model.names[other_k], gname, i);
                let new_e = alt_model.add_yield_expr(expr_name, mul_expr, vec![other_k, pidx])?;
                alt_model.structure_mut().cell_yield_scale[i] = YieldScale::Expr(new_e);
            }
            YieldScale::Expr(e) => {
                let ye = alt_model.yield_exprs[e].clone();
                if ye.args.contains(&orig_poi_idx) {
                    // Substitute `orig_poi_idx -> r_g` inside the existing expression while
                    // preserving all other parameters and functional form.
                    let new_args: Vec<usize> = ye
                        .args
                        .iter()
                        .map(|&a| if a == orig_poi_idx { pidx } else { a })
                        .collect();
                    let expr_name = format!("{}_ccc_{}_{}", ye.name, gname, i);
                    let new_e = alt_model.add_yield_expr(expr_name, ye.expr, new_args)?;
                    alt_model.structure_mut().cell_yield_scale[i] = YieldScale::Expr(new_e);
                    group_uses_orig_poi_sub[g_idx] = true;
                } else {
                    // Compose multiplicatively (`old_expr * r_g`) so the existing expression is
                    // never overwritten and the alternate model strictly nests the nominal model.
                    let slot = ye.args.len();
                    let mut new_args = ye.args;
                    new_args.push(pidx);
                    let mul_expr = crate::formula::Expr::Binary(
                        '*',
                        Box::new(ye.expr),
                        Box::new(crate::formula::Expr::Arg(slot)),
                    );
                    let expr_name = format!("{}_ccc_mul_{}_{}", ye.name, gname, i);
                    let new_e = alt_model.add_yield_expr(expr_name, mul_expr, new_args)?;
                    alt_model.structure_mut().cell_yield_scale[i] = YieldScale::Expr(new_e);
                }
            }
        }
    }

    // Freeze the replaced original primary POI only if no unmasked cell still depends on it.
    let orig_poi_still_used = (0..alt_model.cells.len()).any(|i| {
        !alt_model.channel_mask[alt_model.cell_bin[i]]
            && (matches!(alt_model.cell_yield_scale[i], YieldScale::Param(k) if k == orig_poi_idx)
                || matches!(alt_model.cell_yield_scale[i], YieldScale::Expr(e) if alt_model.yield_exprs[e].args.contains(&orig_poi_idx)))
    });
    if !orig_poi_still_used && !alt_model.constant.contains(&orig_poi_idx) {
        alt_model.constant.push(orig_poi_idx);
    }
    alt_model.redefine_pois(group_param_indices.clone())?;

    // 3. Alternate fit, warm-started from exact nested nominal point (`nll_alt <= nll_nom`).
    let mut warm_start = alt_model.initial.clone();
    for (k, &val) in nominal_fit.point.iter().enumerate() {
        if k < warm_start.len() {
            let (lo, hi) = alt_model.bounds[k];
            warm_start[k] = val.clamp(lo, hi);
        }
    }
    for (g_idx, (&pidx, &(g_lo, g_hi))) in group_param_indices.iter().zip(&group_bounds).enumerate()
    {
        let init_val = if group_uses_orig_poi_sub[g_idx] {
            r_nominal
        } else {
            1.0
        };
        warm_start[pidx] = init_val.clamp(g_lo, g_hi);
    }

    let mut alt_start_1 = alt_model.initial.clone();
    for (&pidx, &(g_lo, g_hi)) in group_param_indices.iter().zip(&group_bounds) {
        alt_start_1[pidx] = 1.0_f64.clamp(g_lo, g_hi);
    }
    let alt_starts = vec![warm_start.clone(), alt_start_1];
    let mut alternate_fit =
        best_fit_multi_start(&alt_model, &[], &alt_starts, opts.tolerance, log)?;
    if !alternate_fit.nll.is_finite() {
        return Err("ccc: alternate split-r fit produced non-finite NLL".into());
    }
    // If alternate fit ended slightly worse than nominal (only possible if optimizer stalled),
    // verify the warm-start point directly and retry from tight tolerance.
    if alternate_fit.nll > nominal_fit.nll + 1e-8 {
        if let Ok(refined) = fit_with(
            &alt_model,
            &[],
            Some(&warm_start),
            (opts.tolerance * 0.1).max(1e-10),
            80,
            &crate::quiet,
        ) {
            if refined.nll.is_finite() && refined.nll < alternate_fit.nll {
                alternate_fit = refined;
            }
        }
    }

    let nll_nominal = nominal_fit.nll;
    let nll_alternate = alternate_fit.nll;
    let chi2 = (2.0 * (nll_nominal - nll_alternate)).max(0.0);
    let n_groups = group_order.len();

    // 4. Parallel per-group asymmetric 1-sigma profile (Minos) intervals with shared curvature metric.
    let alt_metric = Metric::from_model(&alt_model, &alternate_fit.point, &[]);
    let profile_intervals: Vec<((f64, bool), (f64, bool))> = (0..n_groups)
        .into_par_iter()
        .map(|g_idx| {
            profile_param_interval(
                &alt_model,
                &alternate_fit,
                alt_metric.as_ref(),
                &group_param_names[g_idx],
                group_param_indices[g_idx],
                PROFILE_RISE_1SIGMA,
            )
        })
        .collect();

    // Model-structural (data-independent!) nominal sensitivity check for `ndof` (`TOY-17`, preserving
    // `EXT-32c` without letting `model.n_obs` change the chi-squared degrees of freedom!):
    // Evaluate each group's expected Fisher information I_g = sum_b (d nu_b / d r_g)^2 / (nu_b + T_b^2)
    // at nominal nuisances and r_g = 1.0 (strictly independent of observed data!).
    let mut nom_probe = alt_model.nominal(1.0);
    for (&pidx, &(g_lo, g_hi)) in group_param_indices.iter().zip(&group_bounds) {
        nom_probe[pidx] = 1.0_f64.clamp(g_lo, g_hi);
    }
    let jac_nom = alt_model.sparse_yield_jacobian(&nom_probe);
    let nu_nom = &jac_nom.nu_b;
    let mc_err_nom = &jac_nom.t_b;
    let mut param_to_group: Vec<Option<usize>> = vec![None; alt_model.names.len()];
    for (g_idx, &pidx) in group_param_indices.iter().enumerate() {
        param_to_group[pidx] = Some(g_idx);
    }
    let mut dnu_by_group: Vec<Vec<f64>> = vec![vec![0.0; alt_model.bins.len()]; n_groups];
    for i in 0..alt_model.cells.len() {
        let b = alt_model.cell_bin[i];
        if alt_model.channel_mask[b] {
            continue;
        }
        let shape_i = jac_nom.shape[i];
        let nu_c_i = jac_nom.nu_c[i];
        for &(k, dn) in &jac_nom.cell_dnuc[i] {
            if let Some(g_idx) = param_to_group[k] {
                dnu_by_group[g_idx][b] += dn * shape_i;
            }
        }
        for &(k, ds) in &jac_nom.cell_dshape[i] {
            if let Some(g_idx) = param_to_group[k] {
                dnu_by_group[g_idx][b] += nu_c_i * ds;
            }
        }
    }

    let mut channels = Vec::with_capacity(n_groups);
    let mut n_informative = 0usize;
    for g_idx in 0..n_groups {
        let gname = &group_order[g_idx];
        let pname = &group_param_names[g_idx];
        let pidx = group_param_indices[g_idx];
        let (g_lo, g_hi) = group_bounds[g_idx];
        let r_hat = alternate_fit.point[pidx];
        let sigma = alternate_fit
            .names
            .iter()
            .position(|n| n == pname)
            .map(|i| alternate_fit.errors[i])
            .unwrap_or(f64::NAN);
        let ((err_lo, lo_at_bound), (err_hi, hi_at_bound)) = profile_intervals[g_idx];
        let pull_vs_nominal = if sigma.is_finite() && sigma > 0.0 {
            (r_hat - r_nominal) / sigma
        } else {
            0.0
        };

        // Purely model-structural expected Fisher information for group `g_idx` (never reads `n_obs`),
        // computed analytically from `Model::sparse_yield_jacobian` (`PROP-03`):
        let mut fisher_exp = 0.0;
        for b in 0..alt_model.bins.len() {
            if alt_model.channel_mask[b] {
                continue;
            }
            let dnu = dnu_by_group[g_idx][b];
            if dnu == 0.0 || !dnu.is_finite() {
                continue;
            }
            let var_b = nu_nom[b].max(0.0)
                + if alt_model.bb[b] {
                    mc_err_nom[b] * mc_err_nom[b]
                } else {
                    0.0
                };
            fisher_exp += (dnu * dnu) / var_b.max(1e-12);
        }
        let sigma_exp = if fisher_exp > 0.0 && fisher_exp.is_finite() {
            1.0 / fisher_exp.sqrt()
        } else {
            f64::INFINITY
        };
        // Exclude only structurally zero-signal / insensitive groups (entire allowed range spans
        // < 0.5 expected Fisher sigma, purely determined by the model & bounds, never by data).
        let structurally_uninformative = !sigma_exp.is_finite()
            || (g_lo.is_finite() && g_hi.is_finite() && sigma_exp > 2.0 * (g_hi - g_lo));
        if !structurally_uninformative {
            n_informative += 1;
        }
        let ch_list = group_channels.get(gname).cloned().unwrap_or_default();
        channels.push(CccChannelResult {
            group: gname.clone(),
            param_name: pname.clone(),
            channels: ch_list,
            r_hat,
            sigma,
            err_lo,
            err_hi,
            lo_at_bound,
            hi_at_bound,
            pull_vs_nominal,
        });
    }

    let ndof = if opts.fixed_signal_strength.is_some() {
        n_informative
    } else {
        n_informative.saturating_sub(1)
    };
    let p_value = if ndof == 0 {
        1.0
    } else {
        chi2_pvalue(chi2, ndof)
    };

    log(&format!(
        "ChannelCompatibilityCheck: chi2 = {:.4} (ndof = {}, p = {:.6}) across {} group(s)",
        chi2, ndof, p_value, n_groups
    ));

    Ok(CccResult {
        chi2,
        ndof,
        p_value,
        r_nominal,
        r_nominal_sigma,
        r_nominal_err_lo,
        r_nominal_err_hi,
        nominal_fixed: opts.fixed_signal_strength.is_some(),
        nll_nominal,
        nll_alternate,
        nominal_fit,
        alternate_fit,
        channels,
        background_only_channels,
    })
}
