//! Unified 1D & multi-D Feldman–Cousins confidence belt construction (`G2.07`).
//!
//! Implements the profiled Feldman–Cousins unified ordering principle
//! (Feldman & Cousins, Phys. Rev. D 57 (1998) 3873; Combine `HybridNew --LHCmode LHC-feldman-cousins`):
//!
//! $$q_{\mathrm{FC}}(\vec{\mu}) = \max\!\left(0,\; 2\Bigl[\mathrm{NLL}\bigl(\vec{\mu}, \hat{\hat{\nu}}(\vec{\mu})\bigr) - \mathrm{NLL}_\Omega(\hat{\vec{\mu}}, \hat{\nu})\Bigr]\right),$$
//!
//! where $(\hat{\vec{\mu}}, \hat{\nu})$ maximizes $\mathcal{L}$ over the physical domain $\Omega$
//! (e.g. $\mu \ge 0$). A point $\vec{\mu} \in \Omega$ is accepted into the $100\,\mathrm{CL}\%$
//! confidence region iff
//!
//! $$p(\vec{\mu}) = P\!\left(q_{\mathrm{FC}}^{\mathrm{toy}}(\vec{\mu}) \ge q_{\mathrm{FC}}^{\mathrm{obs}}(\vec{\mu}) \;\middle|\; \vec{\mu}\right) \ge 1 - \mathrm{CL}.$$
//!
//! Automatically transitions smoothly between one-sided upper limits near the physical boundary
//! ($\mu = 0$) and two-sided intervals away from the boundary, eliminating flip-flopping bias.

use rayon::prelude::*;

use crate::model::Model;
use crate::pyfmt::g;

use super::test_stats::{
    evaluate_fc_profile, evaluate_fc_profile_with_hint_and_metric, evaluate_test_stat_multi_poi,
    evaluate_test_stat_multi_poi_with_hint_and_metric,
};
use super::{
    derive_toy_seed, CrnSequence, CrnShiftTable, CrnSlotMap, OtherPoisPolicy, ToyGeneratorState,
    ToyMode,
};

/// Cache of previously prepared 1D conditional fits `(r, cond_point)` so grid points,
/// auto-extensions, and bisection evaluations warm-start from the nearest evaluated `r` (`TOY-14`).
struct FcStartCache {
    entries: Vec<(f64, Vec<f64>)>,
}

impl FcStartCache {
    fn new() -> Self {
        FcStartCache {
            entries: Vec::new(),
        }
    }

    fn nearest(&self, r: f64) -> Option<&[f64]> {
        self.entries
            .iter()
            .min_by(|(ra, _), (rb, _)| (ra - r).abs().total_cmp(&(rb - r).abs()))
            .map(|(_, pt)| pt.as_slice())
    }

    fn record(&mut self, r: f64, pt: &[f64]) {
        if !self.entries.iter().any(|(rx, _)| (rx - r).abs() <= 1e-12) {
            self.entries.push((r, pt.to_vec()));
        }
    }
}

/// Prepare 1D `ToyGeneratorState`s for a sorted slice of `rs`, warm-starting each conditional fit
/// from the nearest previously prepared `r` (`TOY-14`).
fn prepare_fc_1d_states(
    model: &Model,
    poi_name: &str,
    rs: &[f64],
    mode: ToyMode,
    cache: &mut FcStartCache,
) -> Result<Vec<ToyGeneratorState>, String> {
    if rs.is_empty() {
        return Ok(Vec::new());
    }
    if mode != ToyMode::Frequentist {
        return rs
            .par_iter()
            .map(|&r| {
                ToyGeneratorState::prepare_with_policy(
                    model,
                    &[(poi_name.to_string(), r)],
                    mode,
                    OtherPoisPolicy::FixExplicitOnly,
                )
            })
            .collect();
    }

    // Choose anchor closest to any already-cached r (or model.initial[poi] if cache is empty).
    let anchor = if cache.entries.is_empty() {
        let r_init = model.initial[model.primary_poi()];
        rs.iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - r_init).abs().total_cmp(&(*b - r_init).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0)
    } else {
        rs.iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                let da = cache
                    .entries
                    .iter()
                    .map(|(rx, _)| (rx - *a).abs())
                    .fold(f64::INFINITY, f64::min);
                let db = cache
                    .entries
                    .iter()
                    .map(|(rx, _)| (rx - *b).abs())
                    .fold(f64::INFINITY, f64::min);
                da.total_cmp(&db)
            })
            .map(|(i, _)| i)
            .unwrap_or(0)
    };

    let anchor_state = ToyGeneratorState::prepare_with_start(
        model,
        &[(poi_name.to_string(), rs[anchor])],
        mode,
        OtherPoisPolicy::FixExplicitOnly,
        cache.nearest(rs[anchor]),
    )?;
    let anchor_pt = anchor_state.base_params().to_vec();

    // Sweep left and right from `anchor` in parallel, carrying each point's solved `cond_point`
    // to its immediate neighbor.
    let (left_res, right_res) = rayon::join(
        || -> Result<Vec<ToyGeneratorState>, String> {
            let mut out = Vec::with_capacity(anchor);
            let mut prev = anchor_pt.clone();
            for &r in rs[..anchor].iter().rev() {
                let st = ToyGeneratorState::prepare_with_start(
                    model,
                    &[(poi_name.to_string(), r)],
                    mode,
                    OtherPoisPolicy::FixExplicitOnly,
                    Some(&prev),
                )?;
                prev = st.base_params().to_vec();
                out.push(st);
            }
            out.reverse();
            Ok(out)
        },
        || -> Result<Vec<ToyGeneratorState>, String> {
            let mut out = Vec::with_capacity(rs.len() - anchor - 1);
            let mut prev = anchor_pt.clone();
            for &r in &rs[anchor + 1..] {
                let st = ToyGeneratorState::prepare_with_start(
                    model,
                    &[(poi_name.to_string(), r)],
                    mode,
                    OtherPoisPolicy::FixExplicitOnly,
                    Some(&prev),
                )?;
                prev = st.base_params().to_vec();
                out.push(st);
            }
            Ok(out)
        },
    );

    let mut states = Vec::with_capacity(rs.len());
    states.extend(left_res?);
    states.push(anchor_state);
    states.extend(right_res?);
    for (&r, st) in rs.iter().zip(&states) {
        cache.record(r, st.base_params());
    }
    Ok(states)
}

/// Prepare 2D `ToyGeneratorState`s in row-major `(ix, iy)` order, warm-starting each point from
/// its immediate grid neighbor (`TOY-14`).
fn prepare_fc_2d_states(
    model: &Model,
    poi_x: (&str, &[f64]),
    poi_y: (&str, &[f64]),
    mode: ToyMode,
) -> Result<Vec<ToyGeneratorState>, String> {
    let nx = poi_x.1.len();
    let ny = poi_y.1.len();
    if mode != ToyMode::Frequentist {
        let coords: Vec<(f64, f64)> = poi_x
            .1
            .iter()
            .flat_map(|&x| poi_y.1.iter().map(move |&y| (x, y)))
            .collect();
        return coords
            .into_par_iter()
            .map(|(x, y)| {
                ToyGeneratorState::prepare_with_policy(
                    model,
                    &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y)],
                    mode,
                    OtherPoisPolicy::FixExplicitOnly,
                )
            })
            .collect();
    }

    // Prepare the first column (iy = 0) along x, warm-starting each row from the previous row.
    let y0 = poi_y.1[0];
    let mut col0 = Vec::with_capacity(nx);
    let mut prev_x: Option<Vec<f64>> = None;
    for &x in poi_x.1 {
        let st = ToyGeneratorState::prepare_with_start(
            model,
            &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y0)],
            mode,
            OtherPoisPolicy::FixExplicitOnly,
            prev_x.as_deref(),
        )?;
        prev_x = Some(st.base_params().to_vec());
        col0.push(st);
    }

    // Sweep each row across y in parallel, warm-starting each cell from its left neighbor.
    let rows: Vec<Vec<ToyGeneratorState>> = col0
        .into_par_iter()
        .enumerate()
        .map(|(ix, first_st)| -> Result<Vec<ToyGeneratorState>, String> {
            let x = poi_x.1[ix];
            let mut row = Vec::with_capacity(ny);
            let mut prev = first_st.base_params().to_vec();
            row.push(first_st);
            for &y in &poi_y.1[1..] {
                let st = ToyGeneratorState::prepare_with_start(
                    model,
                    &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y)],
                    mode,
                    OtherPoisPolicy::FixExplicitOnly,
                    Some(&prev),
                )?;
                prev = st.base_params().to_vec();
                row.push(st);
            }
            Ok(row)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let mut flat = Vec::with_capacity(nx * ny);
    for row in rows {
        flat.extend(row);
    }
    Ok(flat)
}

const TAIL_EPS: f64 = 1e-9;

/// Refinement and scan-extension options for 1D Feldman–Cousins confidence belts (`TOY-06`, `TOY-10`).
#[derive(Debug, Clone, PartialEq)]
pub struct FeldmanCousinsRefineOptions {
    /// Automatically extend `r_max` geometrically (up to `model.bounds[poi].1` when finite)
    /// when the upper scan edge is still inside the acceptance region (`TOY-06`; default `true`).
    pub auto_extend_upper: bool,
    /// Maximum number of geometric upper-edge extension rounds (default `8`).
    pub max_extend_steps: usize,
    /// Bisect every crossing cell to target `r` accuracy rather than using coarse fixed-grid
    /// linear interpolation (`TOY-10`; default `true`).
    pub refine_bisection: bool,
    /// Absolute `r` accuracy target for crossing bisection (`0.0` disables; default `0.0`).
    pub r_abs_acc: f64,
    /// Relative `r` accuracy target for crossing bisection (default `0.01`).
    pub r_rel_acc: f64,
    /// Maximum bisection evaluations per crossing endpoint (default `8`).
    pub max_bisect_iters: usize,
}

impl Default for FeldmanCousinsRefineOptions {
    fn default() -> Self {
        FeldmanCousinsRefineOptions {
            auto_extend_upper: true,
            max_extend_steps: 8,
            refine_bisection: true,
            r_abs_acc: 0.0,
            r_rel_acc: 0.01,
            max_bisect_iters: 8,
        }
    }
}

/// Configuration for [`feldman_cousins_1d`], [`feldman_cousins_2d`], and [`feldman_cousins_point`].
#[derive(Debug, Clone)]
pub struct FeldmanCousinsOptions {
    /// Confidence level (default `0.95`; classic Feldman–Cousins Table IV uses `0.90`).
    pub cl: f64,
    /// Number of pseudo-experiments generated at each tested POI point (default `500`).
    pub toys_per_point: usize,
    /// Toy generation prescription (default [`ToyMode::Frequentist`]).
    pub toy_mode: ToyMode,
    /// Master RNG seed (default `123456`).
    pub seed: u64,
    /// Number of evenly spaced scan points in `[r_min, r_max]` for [`feldman_cousins_1d`] (default `21`).
    pub points: usize,
    /// Lower edge of the 1D scan (physical boundary, default `0.0`).
    pub r_min: f64,
    /// Upper edge of the 1D scan (default `5.0`).
    pub r_max: f64,
}

impl Default for FeldmanCousinsOptions {
    fn default() -> Self {
        FeldmanCousinsOptions {
            cl: 0.95,
            toys_per_point: 500,
            toy_mode: ToyMode::Frequentist,
            seed: 123456,
            points: 21,
            r_min: 0.0,
            r_max: 5.0,
        }
    }
}

/// Feldman–Cousins belt evaluation at a single $K$-dimensional POI point $\vec{\mu}$.
#[derive(Debug, Clone, PartialEq)]
pub struct FcPointResult {
    /// Tested POI coordinates `(name, value)`.
    pub poi_vals: Vec<(String, f64)>,
    /// Observed unified test statistic $q_{\mathrm{FC}}^{\mathrm{obs}}(\vec{\mu}) \ge 0$.
    pub q_obs: f64,
    /// Empirical `cl`-quantile critical value $q_{\mathrm{crit}}(\vec{\mu})$ of the toy distribution.
    pub q_crit: f64,
    /// Empirical $p$-value $P(q_{\mathrm{FC}}^{\mathrm{toy}} \ge q_{\mathrm{FC}}^{\mathrm{obs}} \mid \vec{\mu})$.
    pub p_value: f64,
    /// Binomial standard error on `p_value`.
    pub p_value_err: f64,
    /// Whether $\vec{\mu}$ is accepted into the `cl` confidence belt (`p_value >= 1 - cl`).
    pub in_belt: bool,
    /// Toy test-statistic values generated at $\vec{\mu}$.
    pub q_toys: Vec<f64>,
}

/// Result of a 1D unified Feldman–Cousins belt scan ([`feldman_cousins_1d`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FeldmanCousinsResult {
    /// Confidence level (`opts.cl`).
    pub cl: f64,
    /// Lower endpoint of the primary confidence interval (containing the peak `p_value`;
    /// equals `r_min` when the physical boundary is accepted).
    pub lower: f64,
    /// Estimated uncertainty on `lower`.
    pub lower_err: f64,
    /// Upper endpoint of the primary confidence interval.
    pub upper: f64,
    /// Estimated uncertainty on `upper`.
    pub upper_err: f64,
    /// `true` when `lower` sits on `r_min` (either the physical lower bound or an artificial scan edge).
    pub at_lower_boundary: bool,
    /// `true` when `upper` reached the final scan upper edge without dropping below $1 - \mathrm{CL}$.
    pub at_upper_boundary: bool,
    /// `true` when `lower` was truncated by an artificial lower scan edge (`r_min > physical_lo`)
    /// rather than the model's physical lower boundary (e.g. `r = 0`) (`TOY-06`).
    pub hit_lower_scan_edge: bool,
    /// `true` when `upper` was truncated by the scan/domain upper edge while still inside the
    /// acceptance region (`TOY-06`).
    pub hit_upper_scan_edge: bool,
    /// `true` when neither endpoint was artificially truncated by a scan edge (`TOY-06`).
    pub converged: bool,
    /// Diagnostic warnings (non-empty when a scan edge truncated the interval, `TOY-06`).
    pub warnings: Vec<String>,
    /// All disjoint accepted confidence intervals `(lo, hi)` where `p_value >= 1 - cl`,
    /// sorted ascending (`REV-STAT-07.1`). For unimodal likelihoods this contains a single
    /// entry `[(lower, upper)]`; for multimodal likelihoods secondary islands are preserved.
    pub intervals: Vec<(f64, f64)>,
    /// Full scan across the evaluated grid, sorted ascending by the primary POI value.
    pub scan: Vec<FcPointResult>,
}

/// Evaluate the unified Feldman–Cousins acceptance test at an arbitrary $K$-dimensional point
/// `poi_vals` (supporting 1D, 2D, and higher-dimensional confidence belts) in parallel with `rayon`.
pub fn feldman_cousins_point(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
) -> Result<FcPointResult, String> {
    feldman_cousins_point_with_start(model, poi_vals, opts, None)
}

fn feldman_cousins_point_with_start(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
    start_hint: Option<&[f64]>,
) -> Result<FcPointResult, String> {
    validate_fc_point_opts(poi_vals, opts, "feldman_cousins_point")?;
    let state = ToyGeneratorState::prepare_with_start(
        model,
        poi_vals,
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
        start_hint,
    )?;
    feldman_cousins_point_from_state(model, poi_vals, opts, &state)
}

fn validate_fc_point_opts(
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
    ctx: &str,
) -> Result<(), String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!("{ctx}: cl must be in (0, 1), got {}", opts.cl));
    }
    if opts.toys_per_point == 0 {
        return Err(format!("{ctx}: toys_per_point must be >= 1"));
    }
    if poi_vals.is_empty() {
        return Err(format!("{ctx}: poi_vals must not be empty"));
    }
    Ok(())
}

fn feldman_cousins_point_from_state(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
    state: &ToyGeneratorState,
) -> Result<FcPointResult, String> {
    validate_fc_point_opts(poi_vals, opts, "feldman_cousins_point")?;

    let primary_name = &model.names[model.primary_poi()];
    let is_1d_primary = poi_vals.len() == 1 && &poi_vals[0].0 == primary_name;

    let q_obs = if is_1d_primary {
        evaluate_fc_profile(model, poi_vals[0].1)?
    } else {
        evaluate_test_stat_multi_poi(model, poi_vals)?
    };

    let stream_tag = hash_fc_point(poi_vals);
    let hint = Some(state.base_params());
    let metric = state.metric(model);

    let q_toys: Vec<f64> = (0..opts.toys_per_point)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_tag, i);
            let toy = state.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(model);
            if is_1d_primary {
                evaluate_fc_profile_with_hint_and_metric(&toy_model, poi_vals[0].1, hint, metric)
            } else {
                evaluate_test_stat_multi_poi_with_hint_and_metric(
                    &toy_model, poi_vals, hint, metric,
                )
            }
        })
        .collect::<Result<Vec<f64>, String>>()?;

    let n_usize = q_toys.len();
    let k_usize = q_toys.iter().filter(|&&q| q >= q_obs - TAIL_EPS).count();
    let n = n_usize as f64;
    let p_value = k_usize as f64 / n;
    let (_, _, p_value_err) = super::hybrid_new::clopper_pearson_1sigma(k_usize, n_usize);

    let mut sorted = q_toys.clone();
    sorted.sort_by(f64::total_cmp);
    let q_idx = ((opts.cl * n).floor() as usize).min(sorted.len() - 1);
    let q_crit = sorted[q_idx];

    let alpha = 1.0 - opts.cl;
    let in_belt = p_value >= alpha;

    Ok(FcPointResult {
        poi_vals: poi_vals.to_vec(),
        q_obs,
        q_crit,
        p_value,
        p_value_err,
        in_belt,
        q_toys,
    })
}

/// Construct a 1D unified Feldman–Cousins confidence belt over `[opts.r_min, opts.r_max]` on the
/// primary POI (`model.poi`), respecting the physical boundary ($\mu \ge 0$), automatically
/// extending `r_max` geometrically within the model's bounds when the upper edge is still accepted
/// (`TOY-06`), and bisecting crossing cells (`TOY-10`).
pub fn feldman_cousins_1d(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    feldman_cousins_1d_with_refine(model, opts, &FeldmanCousinsRefineOptions::default(), log)
}

/// Construct a 1D unified Feldman–Cousins confidence belt with explicit [`FeldmanCousinsRefineOptions`]
/// (`TOY-06`, `TOY-10`).
pub fn feldman_cousins_1d_with_refine(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    refine: &FeldmanCousinsRefineOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!(
            "feldman_cousins_1d: cl must be in (0, 1), got {}",
            opts.cl
        ));
    }
    if opts.points < 2 {
        return Err(format!(
            "feldman_cousins_1d: points must be >= 2, got {}",
            opts.points
        ));
    }
    if opts.toys_per_point == 0 {
        return Err("feldman_cousins_1d: toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(format!(
            "feldman_cousins_1d: invalid range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let (model_lo, model_hi) = model.bounds[poi_idx];
    let phys_lo = if model_lo < 0.0 { model_lo } else { 0.0 };

    let step = (opts.r_max - opts.r_min) / (opts.points - 1) as f64;
    let mut r_grid: Vec<f64> = (0..opts.points)
        .map(|i| {
            if i + 1 == opts.points {
                opts.r_max
            } else {
                opts.r_min + step * i as f64
            }
        })
        .collect();

    log(&format!(
        "FeldmanCousins 1D ({:.1}% CL, {} points in [{}, {}], {} toys/point, {}):",
        100.0 * opts.cl,
        opts.points,
        g(opts.r_min, 5),
        g(opts.r_max, 5),
        opts.toys_per_point,
        opts.toy_mode.as_str()
    ));

    let mut start_cache = FcStartCache::new();
    let states = prepare_fc_1d_states(model, &poi_name, &r_grid, opts.toy_mode, &mut start_cache)?;

    let mut scan: Vec<FcPointResult> = r_grid
        .par_iter()
        .zip(states.par_iter())
        .enumerate()
        .map(|(p_idx, (&r, state))| {
            let mut pt_opts = opts.clone();
            pt_opts.seed = derive_toy_seed(opts.seed, 0xFC1D_0000_0000_0001, p_idx);
            feldman_cousins_point_from_state(model, &[(poi_name.clone(), r)], &pt_opts, state)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let alpha = 1.0 - opts.cl;

    // TOY-06: geometrically extend r_max (within model.bounds[poi].1) if the upper scan edge is
    // still inside the acceptance region (or holds the highest p_value so far).
    let mut current_r_max = opts.r_max;
    if refine.auto_extend_upper {
        let mut ext_round = 0usize;
        while ext_round < refine.max_extend_steps {
            let last_p = scan.last().map(|p| p.p_value).unwrap_or(0.0);
            let peak_is_last = scan
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.p_value.total_cmp(&b.p_value))
                .is_some_and(|(i, _)| i + 1 == scan.len());
            if last_p < alpha && !peak_is_last {
                break;
            }
            if model_hi.is_finite() && current_r_max >= model_hi - 1e-12 * model_hi.abs().max(1.0) {
                break;
            }
            let span = (current_r_max - opts.r_min).max(1.0);
            let next_r_max = (current_r_max + span).min(model_hi);
            if next_r_max <= current_r_max + 1e-12 * current_r_max.abs().max(1.0) {
                break;
            }
            let n_ext = (opts.points / 2).max(5);
            let ext_step = (next_r_max - current_r_max) / n_ext as f64;
            let ext_rs: Vec<f64> = (1..=n_ext)
                .map(|k| {
                    if k == n_ext {
                        next_r_max
                    } else {
                        current_r_max + ext_step * k as f64
                    }
                })
                .collect();
            let ext_states =
                prepare_fc_1d_states(model, &poi_name, &ext_rs, opts.toy_mode, &mut start_cache)?;
            let base_offset = scan.len();
            let ext_pts: Vec<FcPointResult> = ext_rs
                .par_iter()
                .zip(ext_states.par_iter())
                .enumerate()
                .map(|(k, (&r, state))| {
                    let mut pt_opts = opts.clone();
                    pt_opts.seed =
                        derive_toy_seed(opts.seed, 0xFC1D_0000_0000_0001, base_offset + k);
                    feldman_cousins_point_from_state(
                        model,
                        &[(poi_name.clone(), r)],
                        &pt_opts,
                        state,
                    )
                })
                .collect::<Result<Vec<_>, String>>()?;
            log(&format!(
                "  FeldmanCousins auto-extended scan upper edge: {} -> {} (+{} points)",
                g(current_r_max, 5),
                g(next_r_max, 5),
                ext_pts.len()
            ));
            r_grid.extend(ext_rs);
            scan.extend(ext_pts);
            current_r_max = next_r_max;
            ext_round += 1;
        }
    }

    let (peak_idx, peak_pt) = scan
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.p_value.total_cmp(&b.p_value))
        .ok_or_else(|| "feldman_cousins_1d: scan is empty".to_string())?;

    if peak_pt.p_value < alpha {
        return Err(format!(
            "feldman_cousins_1d: no scan point in [{}, {}] has p_value >= {:.4} (max p = {:.4} at r = {})",
            g(opts.r_min, 5),
            g(current_r_max, 5),
            alpha,
            peak_pt.p_value,
            g(peak_pt.poi_vals[0].1, 5)
        ));
    }

    let mut eval_bisect = |r: f64, tag_idx: usize| -> Result<FcPointResult, String> {
        let mut pt_opts = opts.clone();
        pt_opts.seed = derive_toy_seed(opts.seed, 0xFC1D_B15E_0000_0002, tag_idx);
        let state = ToyGeneratorState::prepare_with_start(
            model,
            &[(poi_name.clone(), r)],
            opts.toy_mode,
            OtherPoisPolicy::FixExplicitOnly,
            start_cache.nearest(r),
        )?;
        start_cache.record(r, state.base_params());
        feldman_cousins_point_from_state(model, &[(poi_name.clone(), r)], &pt_opts, &state)
    };

    build_fc_1d_result(
        opts.cl,
        alpha,
        phys_lo,
        &r_grid,
        scan,
        peak_idx,
        refine,
        &mut eval_bisect,
        "FeldmanCousins",
        log,
    )
}

/// Evaluate a 2D Feldman–Cousins confidence belt over the Cartesian product of `(poi_x, xs)` and
/// `(poi_y, ys)` in parallel with `rayon`, returning results in row-major `(ix, iy)` order.
pub fn feldman_cousins_2d(
    model: &Model,
    poi_x: (&str, &[f64]),
    poi_y: (&str, &[f64]),
    opts: &FeldmanCousinsOptions,
) -> Result<Vec<FcPointResult>, String> {
    if poi_x.1.is_empty() || poi_y.1.is_empty() {
        return Err("feldman_cousins_2d: grid axes must not be empty".into());
    }
    let states = prepare_fc_2d_states(model, poi_x, poi_y, opts.toy_mode)?;
    let coords: Vec<(usize, f64, f64)> = poi_x
        .1
        .iter()
        .flat_map(|&x| poi_y.1.iter().map(move |&y| (x, y)))
        .enumerate()
        .map(|(idx, (x, y))| (idx, x, y))
        .collect();
    coords
        .into_par_iter()
        .zip(states.par_iter())
        .map(|((idx, x, y), state)| {
            let mut pt_opts = opts.clone();
            pt_opts.seed = derive_toy_seed(opts.seed, 0xFC2D_0000_0000_0001, idx);
            feldman_cousins_point_from_state(
                model,
                &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y)],
                &pt_opts,
                state,
            )
        })
        .collect()
}

/// Evaluate a single $K$-dimensional Feldman–Cousins point using Common Random Numbers (CRN)
/// latent draws keyed strictly by `(opts.seed, toy_index)` (independent of `poi_vals`, `REV-NUM-15`).
pub fn feldman_cousins_point_crn(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
) -> Result<FcPointResult, String> {
    let slots = CrnSlotMap::from_model(model);
    let shifts = CrnShiftTable::new(opts.seed, slots.total_dims, CrnSequence::Sobol);
    validate_fc_point_opts(poi_vals, opts, "feldman_cousins_point_crn")?;
    let state = ToyGeneratorState::prepare_with_policy(
        model,
        poi_vals,
        opts.toy_mode,
        OtherPoisPolicy::FixExplicitOnly,
    )?;
    feldman_cousins_point_crn_from_state(model, poi_vals, opts, &state, &slots, &shifts)
}

fn feldman_cousins_point_crn_from_state(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
    state: &ToyGeneratorState,
    slots: &CrnSlotMap,
    shifts: &CrnShiftTable,
) -> Result<FcPointResult, String> {
    validate_fc_point_opts(poi_vals, opts, "feldman_cousins_point_crn")?;

    let primary_name = &model.names[model.primary_poi()];
    let is_1d_primary = poi_vals.len() == 1 && &poi_vals[0].0 == primary_name;

    let q_obs = if is_1d_primary {
        evaluate_fc_profile(model, poi_vals[0].1)?
    } else {
        evaluate_test_stat_multi_poi(model, poi_vals)?
    };

    let hint = Some(state.base_params());
    let metric = state.metric(model);
    let q_toys: Vec<f64> = (0..opts.toys_per_point)
        .into_par_iter()
        .map(|i| {
            let toy = state.sample_one_crn(model, i, shifts, slots);
            let toy_model = toy.to_model(model);
            if is_1d_primary {
                evaluate_fc_profile_with_hint_and_metric(&toy_model, poi_vals[0].1, hint, metric)
            } else {
                evaluate_test_stat_multi_poi_with_hint_and_metric(
                    &toy_model, poi_vals, hint, metric,
                )
            }
        })
        .collect::<Result<Vec<f64>, String>>()?;

    let n_usize = q_toys.len();
    let k_usize = q_toys.iter().filter(|&&q| q >= q_obs - TAIL_EPS).count();
    let n = n_usize as f64;
    let p_value = k_usize as f64 / n;
    let (_, _, p_value_err) = super::hybrid_new::clopper_pearson_1sigma(k_usize, n_usize);

    let mut sorted = q_toys.clone();
    sorted.sort_by(f64::total_cmp);
    let q_idx = ((opts.cl * n).floor() as usize).min(sorted.len() - 1);
    let q_crit = sorted[q_idx];

    let alpha = 1.0 - opts.cl;
    let in_belt = p_value >= alpha;

    Ok(FcPointResult {
        poi_vals: poi_vals.to_vec(),
        q_obs,
        q_crit,
        p_value,
        p_value_err,
        in_belt,
        q_toys,
    })
}

/// Construct a 1D unified Feldman–Cousins confidence belt over `[opts.r_min, opts.r_max]` reusing
/// Common Random Numbers (CRN) across all scan points (`REV-NUM-15`), eliminating Monte Carlo
/// belt-edge jitter and spurious noisy islands.
pub fn feldman_cousins_1d_crn(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    feldman_cousins_1d_crn_with_refine(model, opts, &FeldmanCousinsRefineOptions::default(), log)
}

/// Construct a 1D CRN Feldman–Cousins confidence belt with explicit [`FeldmanCousinsRefineOptions`].
pub fn feldman_cousins_1d_crn_with_refine(
    model: &Model,
    opts: &FeldmanCousinsOptions,
    refine: &FeldmanCousinsRefineOptions,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!(
            "feldman_cousins_1d_crn: cl must be in (0, 1), got {}",
            opts.cl
        ));
    }
    if opts.points < 2 {
        return Err(format!(
            "feldman_cousins_1d_crn: points must be >= 2, got {}",
            opts.points
        ));
    }
    if opts.toys_per_point == 0 {
        return Err("feldman_cousins_1d_crn: toys_per_point must be >= 1".into());
    }
    if !(opts.r_min.is_finite() && opts.r_max.is_finite() && opts.r_min < opts.r_max) {
        return Err(format!(
            "feldman_cousins_1d_crn: invalid range [{}, {}]",
            opts.r_min, opts.r_max
        ));
    }

    let poi_idx = model.primary_poi();
    let poi_name = model.names[poi_idx].clone();
    let (model_lo, model_hi) = model.bounds[poi_idx];
    let phys_lo = if model_lo < 0.0 { model_lo } else { 0.0 };

    let step = (opts.r_max - opts.r_min) / (opts.points - 1) as f64;
    let mut r_grid: Vec<f64> = (0..opts.points)
        .map(|i| {
            if i + 1 == opts.points {
                opts.r_max
            } else {
                opts.r_min + step * i as f64
            }
        })
        .collect();

    log(&format!(
        "FeldmanCousins-CRN 1D ({:.1}% CL, {} points in [{}, {}], {} toys/point, {}):",
        100.0 * opts.cl,
        opts.points,
        g(opts.r_min, 5),
        g(opts.r_max, 5),
        opts.toys_per_point,
        opts.toy_mode.as_str()
    ));

    let slots = CrnSlotMap::from_model(model);
    let shifts = CrnShiftTable::new(opts.seed, slots.total_dims, CrnSequence::Sobol);
    let mut start_cache = FcStartCache::new();
    let states = prepare_fc_1d_states(model, &poi_name, &r_grid, opts.toy_mode, &mut start_cache)?;

    let mut scan: Vec<FcPointResult> = r_grid
        .par_iter()
        .zip(states.par_iter())
        .map(|(&r, state)| {
            feldman_cousins_point_crn_from_state(
                model,
                &[(poi_name.clone(), r)],
                opts,
                state,
                &slots,
                &shifts,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;

    let alpha = 1.0 - opts.cl;

    let mut current_r_max = opts.r_max;
    if refine.auto_extend_upper {
        let mut ext_round = 0usize;
        while ext_round < refine.max_extend_steps {
            let last_p = scan.last().map(|p| p.p_value).unwrap_or(0.0);
            let peak_is_last = scan
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.p_value.total_cmp(&b.p_value))
                .is_some_and(|(i, _)| i + 1 == scan.len());
            if last_p < alpha && !peak_is_last {
                break;
            }
            if model_hi.is_finite() && current_r_max >= model_hi - 1e-12 * model_hi.abs().max(1.0) {
                break;
            }
            let span = (current_r_max - opts.r_min).max(1.0);
            let next_r_max = (current_r_max + span).min(model_hi);
            if next_r_max <= current_r_max + 1e-12 * current_r_max.abs().max(1.0) {
                break;
            }
            let n_ext = (opts.points / 2).max(5);
            let ext_step = (next_r_max - current_r_max) / n_ext as f64;
            let ext_rs: Vec<f64> = (1..=n_ext)
                .map(|k| {
                    if k == n_ext {
                        next_r_max
                    } else {
                        current_r_max + ext_step * k as f64
                    }
                })
                .collect();
            let ext_states =
                prepare_fc_1d_states(model, &poi_name, &ext_rs, opts.toy_mode, &mut start_cache)?;
            let ext_pts: Vec<FcPointResult> = ext_rs
                .par_iter()
                .zip(ext_states.par_iter())
                .map(|(&r, state)| {
                    feldman_cousins_point_crn_from_state(
                        model,
                        &[(poi_name.clone(), r)],
                        opts,
                        state,
                        &slots,
                        &shifts,
                    )
                })
                .collect::<Result<Vec<_>, String>>()?;
            r_grid.extend(ext_rs);
            scan.extend(ext_pts);
            current_r_max = next_r_max;
            ext_round += 1;
        }
    }

    let (peak_idx, peak_pt) = scan
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.p_value.total_cmp(&b.p_value))
        .ok_or_else(|| "feldman_cousins_1d_crn: scan is empty".to_string())?;

    if peak_pt.p_value < alpha {
        return Err(format!(
            "feldman_cousins_1d_crn: no scan point in [{}, {}] has p_value >= {:.4} (max p = {:.4} at r = {})",
            g(opts.r_min, 5),
            g(current_r_max, 5),
            alpha,
            peak_pt.p_value,
            g(peak_pt.poi_vals[0].1, 5)
        ));
    }

    let mut eval_bisect = |r: f64, _tag_idx: usize| -> Result<FcPointResult, String> {
        let state = ToyGeneratorState::prepare_with_start(
            model,
            &[(poi_name.clone(), r)],
            opts.toy_mode,
            OtherPoisPolicy::FixExplicitOnly,
            start_cache.nearest(r),
        )?;
        start_cache.record(r, state.base_params());
        feldman_cousins_point_crn_from_state(
            model,
            &[(poi_name.clone(), r)],
            opts,
            &state,
            &slots,
            &shifts,
        )
    };

    build_fc_1d_result(
        opts.cl,
        alpha,
        phys_lo,
        &r_grid,
        scan,
        peak_idx,
        refine,
        &mut eval_bisect,
        "FeldmanCousins-CRN",
        log,
    )
}

/// Evaluate a 2D Feldman–Cousins confidence belt over `(poi_x, xs) × (poi_y, ys)` reusing Common
/// Random Numbers across every 2D scan point (`REV-NUM-15`).
pub fn feldman_cousins_2d_crn(
    model: &Model,
    poi_x: (&str, &[f64]),
    poi_y: (&str, &[f64]),
    opts: &FeldmanCousinsOptions,
) -> Result<Vec<FcPointResult>, String> {
    if poi_x.1.is_empty() || poi_y.1.is_empty() {
        return Err("feldman_cousins_2d_crn: grid axes must not be empty".into());
    }
    let slots = CrnSlotMap::from_model(model);
    let shifts = CrnShiftTable::new(opts.seed, slots.total_dims, CrnSequence::Sobol);
    let states = prepare_fc_2d_states(model, poi_x, poi_y, opts.toy_mode)?;
    let coords: Vec<(f64, f64)> = poi_x
        .1
        .iter()
        .flat_map(|&x| poi_y.1.iter().map(move |&y| (x, y)))
        .collect();
    coords
        .into_par_iter()
        .zip(states.par_iter())
        .map(|((x, y), state)| {
            feldman_cousins_point_crn_from_state(
                model,
                &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y)],
                opts,
                state,
                &slots,
                &shifts,
            )
        })
        .collect()
}

/// Compute exact paired `(delta_p, paired_err, unpaired_err)` between two CRN-evaluated
/// [`FcPointResult`] scan points sharing the same `(seed, toy_index)` latent stream.
pub fn compare_fc_crn_pair(pt1: &FcPointResult, pt2: &FcPointResult) -> (f64, f64, f64) {
    let delta_p = pt2.p_value - pt1.p_value;
    let unpaired_err = pt1.p_value_err.hypot(pt2.p_value_err);
    let m = pt1.q_toys.len().min(pt2.q_toys.len());
    if m < 2 {
        return (delta_p, unpaired_err, unpaired_err);
    }
    let diffs: Vec<f64> = (0..m)
        .map(|i| {
            let h1 = if pt1.q_toys[i] >= pt1.q_obs - TAIL_EPS {
                1.0
            } else {
                0.0
            };
            let h2 = if pt2.q_toys[i] >= pt2.q_obs - TAIL_EPS {
                1.0
            } else {
                0.0
            };
            h2 - h1
        })
        .collect();
    let mf = m as f64;
    let mean_d = diffs.iter().sum::<f64>() / mf;
    let var_d = diffs.iter().map(|&d| (d - mean_d).powi(2)).sum::<f64>() / (mf * (mf - 1.0));
    (delta_p, var_d.max(0.0).sqrt(), unpaired_err)
}

/// Shared 1D interval extraction, bisection refinement (`TOY-10`), and scan-edge detection (`TOY-06`).
#[allow(clippy::too_many_arguments)]
fn build_fc_1d_result(
    cl: f64,
    alpha: f64,
    phys_lo: f64,
    r_grid: &[f64],
    scan: Vec<FcPointResult>,
    peak_idx: usize,
    refine: &FeldmanCousinsRefineOptions,
    eval_point: &mut dyn FnMut(f64, usize) -> Result<FcPointResult, String>,
    label: &str,
    log: &dyn Fn(&str),
) -> Result<FeldmanCousinsResult, String> {
    let m = scan.len();
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    let mut primary = None;
    let mut idx = 0;
    let mut bisect_counter = 0usize;

    let lower_is_physical = r_grid[0] <= phys_lo + 1e-12 * phys_lo.abs().max(1.0);

    while idx < m {
        if scan[idx].p_value < alpha {
            idx += 1;
            continue;
        }
        let start = idx;
        while idx + 1 < m && scan[idx + 1].p_value >= alpha {
            idx += 1;
        }
        let end = idx;
        let (lo_val, lo_err, at_lo, hit_lo_edge) = if start == 0 {
            if lower_is_physical {
                (r_grid[0], 0.0, true, false)
            } else {
                (r_grid[0], f64::NAN, true, true)
            }
        } else {
            let (v, e) = refine_fc_crossing(
                r_grid[start - 1],
                scan[start - 1].p_value,
                scan[start - 1].p_value_err,
                r_grid[start],
                scan[start].p_value,
                scan[start].p_value_err,
                alpha,
                refine,
                eval_point,
                &mut bisect_counter,
            )?;
            (v, e, false, false)
        };
        let (hi_val, hi_err, at_hi, hit_hi_edge) = if end + 1 == m {
            (r_grid[m - 1], f64::NAN, true, true)
        } else {
            let (v, e) = refine_fc_crossing(
                r_grid[end],
                scan[end].p_value,
                scan[end].p_value_err,
                r_grid[end + 1],
                scan[end + 1].p_value,
                scan[end + 1].p_value_err,
                alpha,
                refine,
                eval_point,
                &mut bisect_counter,
            )?;
            (v, e, false, false)
        };
        intervals.push((lo_val, hi_val));
        if peak_idx >= start && peak_idx <= end {
            primary = Some((
                lo_val,
                lo_err,
                hi_val,
                hi_err,
                at_lo,
                at_hi,
                hit_lo_edge,
                hit_hi_edge,
            ));
        }
        idx += 1;
    }

    let (
        lower,
        lower_err,
        upper,
        upper_err,
        at_lower_boundary,
        at_upper_boundary,
        hit_lower_scan_edge,
        hit_upper_scan_edge,
    ) = primary.unwrap_or((
        r_grid[0],
        f64::NAN,
        r_grid[m - 1],
        f64::NAN,
        true,
        true,
        !lower_is_physical,
        true,
    ));

    let mut warnings = Vec::new();
    if hit_lower_scan_edge {
        let msg = format!(
            "{label}: lower confidence interval endpoint hit artificial scan edge r_min = {} (physical lower bound is {}); widen r_min to resolve the lower crossing",
            g(lower, 5),
            g(phys_lo, 5)
        );
        log(&format!("WARNING: {msg}"));
        warnings.push(msg);
    }
    if hit_upper_scan_edge {
        let msg = format!(
            "{label}: upper confidence interval endpoint hit scan/domain edge r_max = {} while still accepted (p = {:.4} >= {:.4}); widen r_max / POI upper bound to resolve the upper crossing",
            g(upper, 5),
            scan[m - 1].p_value,
            alpha
        );
        log(&format!("WARNING: {msg}"));
        warnings.push(msg);
    }
    let converged = !hit_lower_scan_edge && !hit_upper_scan_edge;

    log(&format!(
        "  {label} {:.1}% CL interval: [{}, {}] (+/- {}, +/- {}){}",
        100.0 * cl,
        g(lower, 5),
        g(upper, 5),
        g(lower_err, 4),
        g(upper_err, 4),
        if converged {
            ""
        } else {
            " [TRUNCATED AT SCAN EDGE]"
        }
    ));

    Ok(FeldmanCousinsResult {
        cl,
        lower,
        lower_err,
        upper,
        upper_err,
        at_lower_boundary,
        at_upper_boundary,
        hit_lower_scan_edge,
        hit_upper_scan_edge,
        converged,
        warnings,
        intervals,
        scan,
    })
}

fn fc_target_r_acc(r: f64, r_abs_acc: f64, r_rel_acc: f64) -> f64 {
    let abs_req = if r_abs_acc > 0.0 && r_abs_acc.is_finite() {
        r_abs_acc
    } else {
        f64::INFINITY
    };
    let rel_req = if r_rel_acc > 0.0 && r_rel_acc.is_finite() {
        r_rel_acc * r.abs().max(1e-3)
    } else {
        f64::INFINITY
    };
    let req = abs_req.min(rel_req);
    if req.is_finite() {
        req
    } else {
        1e-2 * r.abs().max(1e-3)
    }
}

/// Refine a crossing cell `[r0, r1]` where `(p0 >= alpha) != (p1 >= alpha)` via bisection
/// to target `r` accuracy (`TOY-10`), flooring the final error at `0.5 * final_bracket`.
#[allow(clippy::too_many_arguments)]
fn refine_fc_crossing(
    mut r0: f64,
    mut p0: f64,
    mut e0: f64,
    mut r1: f64,
    mut p1: f64,
    mut e1: f64,
    alpha: f64,
    refine: &FeldmanCousinsRefineOptions,
    eval_point: &mut dyn FnMut(f64, usize) -> Result<FcPointResult, String>,
    bisect_counter: &mut usize,
) -> Result<(f64, f64), String> {
    if refine.refine_bisection && refine.max_bisect_iters > 0 {
        let lo_in = p0 >= alpha;
        for _ in 0..refine.max_bisect_iters {
            let mid = 0.5 * (r0 + r1);
            let half_dr = 0.5 * (r1 - r0).abs();
            let dr_req = fc_target_r_acc(mid, refine.r_abs_acc, refine.r_rel_acc);
            if half_dr <= dr_req {
                break;
            }
            let tag = *bisect_counter;
            *bisect_counter += 1;
            let pt = eval_point(mid, tag)?;
            let mid_in = pt.p_value >= alpha;
            if mid_in == lo_in {
                r0 = mid;
                p0 = pt.p_value;
                e0 = pt.p_value_err;
            } else {
                r1 = mid;
                p1 = pt.p_value;
                e1 = pt.p_value_err;
            }
        }
    }
    Ok(interp_fc_crossing(r0, p0, e0, r1, p1, e1, alpha))
}

fn interp_fc_crossing(
    r0: f64,
    p0: f64,
    e0: f64,
    r1: f64,
    p1: f64,
    e1: f64,
    alpha: f64,
) -> (f64, f64) {
    let dr = (r1 - r0).abs();
    let dp = p1 - p0;
    if dp.abs() <= 1e-15 {
        return (0.5 * (r0 + r1), 0.5 * dr);
    }
    let frac = ((alpha - p0) / dp).clamp(0.0, 1.0);
    let r_cross = r0 + frac * (r1 - r0);
    let p_err = ((1.0 - frac) * e0).hypot(frac * e1);
    // Floor endpoint uncertainty at half the final bracket width (`TOY-10`).
    let err = (p_err * dr / dp.abs()).max(0.5 * dr).min(dr);
    (r_cross, err)
}

fn hash_fc_point(poi_vals: &[(String, f64)]) -> u64 {
    let mut h = 0xFCFC_4242_1337_9001u64;
    for (name, val) in poi_vals {
        for &b in name.as_bytes() {
            h = h.wrapping_mul(0x1000_0000_01B3).wrapping_add(b as u64);
        }
        let bits = if *val == 0.0 { 0u64 } else { val.to_bits() };
        h = h.wrapping_mul(0x1000_0000_01B3) ^ bits;
    }
    h
}
