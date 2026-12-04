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

use super::test_stats::{evaluate_test_stat, evaluate_test_stat_multi_poi, TestStatKind};
use super::{
    derive_toy_seed, CrnSequence, CrnShiftTable, CrnSlotMap, ToyGeneratorState, ToyMode,
};

const TAIL_EPS: f64 = 1e-9;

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
    /// `true` when `lower` sits on the physical boundary `r_min` (one-sided upper limit regime).
    pub at_lower_boundary: bool,
    /// `true` when `upper` reached `r_max` without dropping below $1 - \mathrm{CL}$.
    pub at_upper_boundary: bool,
    /// All disjoint accepted confidence intervals `(lo, hi)` where `p_value >= 1 - cl`,
    /// sorted ascending (`REV-STAT-07.1`). For unimodal likelihoods this contains a single
    /// entry `[(lower, upper)]`; for multimodal likelihoods secondary islands are preserved.
    pub intervals: Vec<(f64, f64)>,
    /// Full scan across `[r_min, r_max]`, sorted ascending by the primary POI value.
    pub scan: Vec<FcPointResult>,
}

/// Evaluate the unified Feldman–Cousins acceptance test at an arbitrary $K$-dimensional point
/// `poi_vals` (supporting 1D, 2D, and higher-dimensional confidence belts) in parallel with `rayon`.
pub fn feldman_cousins_point(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
) -> Result<FcPointResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!(
            "feldman_cousins_point: cl must be in (0, 1), got {}",
            opts.cl
        ));
    }
    if opts.toys_per_point == 0 {
        return Err("feldman_cousins_point: toys_per_point must be >= 1".into());
    }
    if poi_vals.is_empty() {
        return Err("feldman_cousins_point: poi_vals must not be empty".into());
    }

    let primary_name = &model.names[model.primary_poi()];
    let is_1d_primary = poi_vals.len() == 1 && &poi_vals[0].0 == primary_name;

    let q_obs = if is_1d_primary {
        evaluate_test_stat(model, TestStatKind::LhcFc, poi_vals[0].1)?
    } else {
        evaluate_test_stat_multi_poi(model, poi_vals)?
    };

    let state = ToyGeneratorState::prepare(model, poi_vals, opts.toy_mode)?;
    let stream_tag = hash_fc_point(poi_vals);

    let q_toys: Vec<f64> = (0..opts.toys_per_point)
        .into_par_iter()
        .map(|i| {
            let toy_seed = derive_toy_seed(opts.seed, stream_tag, i);
            let toy = state.sample_one(model, i, toy_seed);
            let toy_model = toy.to_model(model);
            if is_1d_primary {
                evaluate_test_stat(&toy_model, TestStatKind::LhcFc, poi_vals[0].1)
            } else {
                evaluate_test_stat_multi_poi(&toy_model, poi_vals)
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
/// primary POI (`model.poi`), respecting the physical boundary ($\mu \ge 0$) and evaluating points
/// and toys in parallel with `rayon`.
pub fn feldman_cousins_1d(
    model: &Model,
    opts: &FeldmanCousinsOptions,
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

    let poi_name = model.names[model.primary_poi()].clone();
    let step = (opts.r_max - opts.r_min) / (opts.points - 1) as f64;
    let r_grid: Vec<f64> = (0..opts.points)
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

    let scan: Vec<FcPointResult> = r_grid
        .par_iter()
        .enumerate()
        .map(|(p_idx, &r)| {
            let mut pt_opts = opts.clone();
            pt_opts.seed = derive_toy_seed(opts.seed, 0xFC1D_0000_0000_0001, p_idx);
            feldman_cousins_point(model, &[(poi_name.clone(), r)], &pt_opts)
        })
        .collect::<Result<Vec<_>, String>>()?;

    let alpha = 1.0 - opts.cl;
    let (peak_idx, peak_pt) = scan
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.p_value.total_cmp(&b.p_value))
        .expect("points >= 2");

    if peak_pt.p_value < alpha {
        return Err(format!(
            "feldman_cousins_1d: no scan point in [{}, {}] has p_value >= {:.4} (max p = {:.4} at r = {})",
            g(opts.r_min, 5),
            g(opts.r_max, 5),
            alpha,
            peak_pt.p_value,
            g(peak_pt.poi_vals[0].1, 5)
        ));
    }

    // Extract ALL maximal contiguous accepted intervals (runs of points with p_value >= alpha)
    // so secondary islands in multimodal likelihoods are never dropped (`REV-STAT-07.1`).
    let m = scan.len();
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    let mut primary = None;
    let mut idx = 0;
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
        let (lo_val, lo_err, at_lo) = if start == 0 {
            (r_grid[0], 0.0, true)
        } else {
            let (v, e) = interp_fc_crossing(
                r_grid[start - 1],
                scan[start - 1].p_value,
                scan[start - 1].p_value_err,
                r_grid[start],
                scan[start].p_value,
                scan[start].p_value_err,
                alpha,
            );
            (v, e, false)
        };
        let (hi_val, hi_err, at_hi) = if end + 1 == m {
            (r_grid[m - 1], 0.0, true)
        } else {
            let (v, e) = interp_fc_crossing(
                r_grid[end],
                scan[end].p_value,
                scan[end].p_value_err,
                r_grid[end + 1],
                scan[end + 1].p_value,
                scan[end + 1].p_value_err,
                alpha,
            );
            (v, e, false)
        };
        intervals.push((lo_val, hi_val));
        if peak_idx >= start && peak_idx <= end {
            primary = Some((lo_val, lo_err, hi_val, hi_err, at_lo, at_hi));
        }
        idx += 1;
    }

    let (lower, lower_err, upper, upper_err, at_lower_boundary, at_upper_boundary) =
        primary.unwrap_or((r_grid[0], 0.5 * step, r_grid[m - 1], 0.5 * step, true, true));

    log(&format!(
        "  FeldmanCousins {:.1}% CL interval: [{}, {}] (+/- {}, +/- {})",
        100.0 * opts.cl,
        g(lower, 5),
        g(upper, 5),
        g(lower_err, 4),
        g(upper_err, 4)
    ));

    Ok(FeldmanCousinsResult {
        cl: opts.cl,
        lower,
        lower_err,
        upper,
        upper_err,
        at_lower_boundary,
        at_upper_boundary,
        intervals,
        scan,
    })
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
    let coords: Vec<(usize, f64, f64)> = poi_x
        .1
        .iter()
        .flat_map(|&x| poi_y.1.iter().map(move |&y| (x, y)))
        .enumerate()
        .map(|(idx, (x, y))| (idx, x, y))
        .collect();
    coords
        .into_par_iter()
        .map(|(idx, x, y)| {
            let mut pt_opts = opts.clone();
            pt_opts.seed = derive_toy_seed(opts.seed, 0xFC2D_0000_0000_0001, idx);
            feldman_cousins_point(
                model,
                &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y)],
                &pt_opts,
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
    feldman_cousins_point_crn_with_tables(model, poi_vals, opts, &slots, &shifts)
}

fn feldman_cousins_point_crn_with_tables(
    model: &Model,
    poi_vals: &[(String, f64)],
    opts: &FeldmanCousinsOptions,
    slots: &CrnSlotMap,
    shifts: &CrnShiftTable,
) -> Result<FcPointResult, String> {
    if !(opts.cl > 0.0 && opts.cl < 1.0) {
        return Err(format!(
            "feldman_cousins_point_crn: cl must be in (0, 1), got {}",
            opts.cl
        ));
    }
    if opts.toys_per_point == 0 {
        return Err("feldman_cousins_point_crn: toys_per_point must be >= 1".into());
    }
    if poi_vals.is_empty() {
        return Err("feldman_cousins_point_crn: poi_vals must not be empty".into());
    }

    let primary_name = &model.names[model.primary_poi()];
    let is_1d_primary = poi_vals.len() == 1 && &poi_vals[0].0 == primary_name;

    let q_obs = if is_1d_primary {
        evaluate_test_stat(model, TestStatKind::LhcFc, poi_vals[0].1)?
    } else {
        evaluate_test_stat_multi_poi(model, poi_vals)?
    };

    let state = ToyGeneratorState::prepare(model, poi_vals, opts.toy_mode)?;

    let q_toys: Vec<f64> = (0..opts.toys_per_point)
        .into_par_iter()
        .map(|i| {
            let toy = state.sample_one_crn(model, i, shifts, slots);
            let toy_model = toy.to_model(model);
            if is_1d_primary {
                evaluate_test_stat(&toy_model, TestStatKind::LhcFc, poi_vals[0].1)
            } else {
                evaluate_test_stat_multi_poi(&toy_model, poi_vals)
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

    let poi_name = model.names[model.primary_poi()].clone();
    let step = (opts.r_max - opts.r_min) / (opts.points - 1) as f64;
    let r_grid: Vec<f64> = (0..opts.points)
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

    let scan: Vec<FcPointResult> = r_grid
        .par_iter()
        .map(|&r| {
            feldman_cousins_point_crn_with_tables(
                model,
                &[(poi_name.clone(), r)],
                opts,
                &slots,
                &shifts,
            )
        })
        .collect::<Result<Vec<_>, String>>()?;

    let alpha = 1.0 - opts.cl;
    let (peak_idx, peak_pt) = scan
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.p_value.total_cmp(&b.p_value))
        .expect("points >= 2");

    if peak_pt.p_value < alpha {
        return Err(format!(
            "feldman_cousins_1d_crn: no scan point in [{}, {}] has p_value >= {:.4} (max p = {:.4} at r = {})",
            g(opts.r_min, 5),
            g(opts.r_max, 5),
            alpha,
            peak_pt.p_value,
            g(peak_pt.poi_vals[0].1, 5)
        ));
    }

    let m = scan.len();
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    let mut primary = None;
    let mut idx = 0;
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
        let (lo_val, lo_err, at_lo) = if start == 0 {
            (r_grid[0], 0.0, true)
        } else {
            let (v, e) = interp_fc_crossing(
                r_grid[start - 1],
                scan[start - 1].p_value,
                scan[start - 1].p_value_err,
                r_grid[start],
                scan[start].p_value,
                scan[start].p_value_err,
                alpha,
            );
            (v, e, false)
        };
        let (hi_val, hi_err, at_hi) = if end + 1 == m {
            (r_grid[m - 1], 0.0, true)
        } else {
            let (v, e) = interp_fc_crossing(
                r_grid[end],
                scan[end].p_value,
                scan[end].p_value_err,
                r_grid[end + 1],
                scan[end + 1].p_value,
                scan[end + 1].p_value_err,
                alpha,
            );
            (v, e, false)
        };
        intervals.push((lo_val, hi_val));
        if peak_idx >= start && peak_idx <= end {
            primary = Some((lo_val, lo_err, hi_val, hi_err, at_lo, at_hi));
        }
        idx += 1;
    }

    let (lower, lower_err, upper, upper_err, at_lower_boundary, at_upper_boundary) =
        primary.unwrap_or((r_grid[0], 0.5 * step, r_grid[m - 1], 0.5 * step, true, true));

    log(&format!(
        "  FeldmanCousins-CRN {:.1}% CL interval: [{}, {}] (+/- {}, +/- {})",
        100.0 * opts.cl,
        g(lower, 5),
        g(upper, 5),
        g(lower_err, 4),
        g(upper_err, 4)
    ));

    Ok(FeldmanCousinsResult {
        cl: opts.cl,
        lower,
        lower_err,
        upper,
        upper_err,
        at_lower_boundary,
        at_upper_boundary,
        intervals,
        scan,
    })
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
    let coords: Vec<(f64, f64)> = poi_x
        .1
        .iter()
        .flat_map(|&x| poi_y.1.iter().map(move |&y| (x, y)))
        .collect();
    coords
        .into_par_iter()
        .map(|(x, y)| {
            feldman_cousins_point_crn_with_tables(
                model,
                &[(poi_x.0.to_string(), x), (poi_y.0.to_string(), y)],
                opts,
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

fn interp_fc_crossing(
    r0: f64,
    p0: f64,
    e0: f64,
    r1: f64,
    p1: f64,
    e1: f64,
    alpha: f64,
) -> (f64, f64) {
    let dr = r1 - r0;
    let dp = p1 - p0;
    if dp.abs() <= 1e-15 {
        return (0.5 * (r0 + r1), 0.5 * dr);
    }
    let frac = ((alpha - p0) / dp).clamp(0.0, 1.0);
    let r_cross = r0 + frac * dr;
    let p_err = ((1.0 - frac) * e0).hypot(frac * e1);
    let err = (p_err * dr / dp.abs()).max(0.25 * dr).min(dr);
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
