//! What the score of [`assess_asymptotic_validity`](super::assess_asymptotic_validity) is made from.

use super::super::validity::{background_asimov, one_sigma_of_profile};
use super::super::{ProfileCache, ProfileableLikelihood};
use super::AsymptoticValidityOptions;
use crate::error::EngineResult;
use crate::model::Model;

/// A bin with signal.
#[derive(Clone, Copy)]
pub(super) struct SensitiveBin {
    pub(super) observed: f64,
    /// $S^2 / B$.
    sensitivity: f64,
    background: f64,
    with_signal: f64,
}

/// The bins that decide the limit, from the yields with and without signal at the background-only fit.
pub(super) struct SensitiveBins {
    /// The bins with at least the threshold's share of the sensitivity, or, where a fine binning leaves none with that
    /// much, the most sensitive ones that make up 90 % of it.
    pub(super) selected: Vec<SensitiveBin>,
    /// The sum of $S^2 / B$ over all bins.
    total_sensitivity: f64,
    /// $(\sum S^2/B)^3 / (\sum |S|^3/B^2)^2$: B for one bin, K B for K equal ones.
    pub(super) effective_count: f64,
    /// The lowest B/S of any bin: how far the signal strength can go below 0 before a yield does.
    room_below_zero: f64,
}

impl SensitiveBins {
    /// The bins of `model` at the parameters `background` of its background-only fit. Their yields with signal are those
    /// at its `best` fit, or at r = 1 where that has no signal.
    pub(super) fn new(
        model: &Model,
        background: &[f64],
        best: &[f64],
        opts: &AsymptoticValidityOptions,
    ) -> Self {
        let poi = model.primary_poi();
        let mut with_unit_signal = background.to_vec();
        with_unit_signal[poi] = 1.0;
        let (expected_b, _) = model.expected(background);
        let (expected_unit, _) = model.expected(&with_unit_signal);
        let expected_best = if best[poi].is_finite() && best[poi] > 1e-6 {
            model.expected(best).0
        } else {
            expected_unit.clone()
        };

        let mut bins = Vec::with_capacity(model.bins.len());
        let mut total_sensitivity = 0.0_f64;
        let mut cubic_sum = 0.0_f64;
        let mut room_below_zero = f64::INFINITY;
        for j in 0..model.bins.len() {
            if model.channel_mask[j] {
                continue;
            }
            let background = expected_b[j].max(0.0);
            let signal = (expected_unit[j] - expected_b[j]).abs();
            let divisor = background.max(1e-6);
            let sensitivity = (signal * signal) / divisor;
            if !(sensitivity > 0.0 && sensitivity.is_finite()) {
                continue;
            }
            total_sensitivity += sensitivity;
            cubic_sum += (signal * signal * signal) / (divisor * divisor);
            if background > 0.0 {
                room_below_zero = room_below_zero.min(background / signal);
            }
            bins.push(SensitiveBin {
                observed: model.n_obs[j],
                sensitivity,
                background,
                with_signal: expected_best[j].max(0.0),
            });
        }

        let threshold = opts.sensitivity_threshold * total_sensitivity;
        let mut selected: Vec<SensitiveBin> = bins
            .iter()
            .copied()
            .filter(|bin| bin.sensitivity >= threshold)
            .collect();
        if selected.is_empty() {
            bins.sort_by(|a, b| b.sensitivity.total_cmp(&a.sensitivity));
            let mut sum = 0.0;
            for bin in bins {
                selected.push(bin);
                sum += bin.sensitivity;
                if sum >= 0.90 * total_sensitivity {
                    break;
                }
            }
        }

        let cube = total_sensitivity * total_sensitivity * total_sensitivity;
        let square = cubic_sum * cubic_sum;
        let effective_count = if square > 0.0 && square.is_finite() && cube.is_finite() {
            cube / square
        } else {
            0.0
        };
        Self {
            selected,
            total_sensitivity,
            effective_count,
            room_below_zero,
        }
    }

    /// The lowest background among the selected bins, NaN without any.
    pub(super) fn min_background(&self) -> f64 {
        let backgrounds = self.selected.iter().map(|bin| bin.background);
        backgrounds.reduce(f64::min).unwrap_or(f64::NAN)
    }

    /// The lowest yield with signal among the selected bins, NaN without any.
    pub(super) fn min_with_signal(&self) -> f64 {
        let yields = self.selected.iter().map(|bin| bin.with_signal);
        yields.reduce(f64::min).unwrap_or(f64::NAN)
    }

    /// How many of the selected bins have no data or expect less than 5 events of background.
    pub(super) fn low_or_empty(&self) -> usize {
        self.selected
            .iter()
            .filter(|bin| bin.observed <= 0.0 || bin.background < 5.0)
            .count()
    }
}

/// Whether `value` is at one of its bounds, or outside, within the share `tolerance` of the range (of the bound itself
/// where the other one is infinite).
fn is_near_bound(value: f64, (lo, hi): (f64, f64), tolerance: f64) -> bool {
    let near = |bound: f64, distance: f64| {
        let span = if lo.is_finite() && hi.is_finite() {
            (hi - lo).abs().max(1e-12)
        } else {
            bound.abs().max(1.0)
        };
        bound.is_finite() && distance <= tolerance * span
    };
    value.is_finite() && (near(lo, value - lo) || near(hi, hi - value))
}

/// The nuisance parameters, with those of the MC statistics, that are at a bound in either of two `fits`.
pub(super) fn at_a_bound(model: &Model, fits: [&[f64]; 2], tolerance: f64) -> Vec<String> {
    let mc_stat = fits.map(|point| model.expected(point).1);
    let mut names = Vec::new();
    for (k, name) in model.names.iter().enumerate() {
        if !model.constant.contains(&k)
            && !model.pois.contains(&k)
            && fits
                .iter()
                .any(|point| is_near_bound(point[k], model.bounds[k], tolerance))
        {
            names.push(name.clone());
        }
    }
    for (j, name) in model.bb_names.iter().enumerate() {
        if model.bb[j] && model.bb_frozen[j].is_none() {
            let bounds = model.bb_effective_bounds(j);
            if mc_stat
                .iter()
                .any(|shifts| is_near_bound(shifts[j], bounds, tolerance))
            {
                names.push(name.clone());
            }
        }
    }
    names
}

/// The shape of the background-only Asimov profile: its curvature at the best fit, and the test statistic at one and two
/// uncertainties of that curvature above it (1 and 4 on a parabola).
pub(super) struct AsimovProfile {
    pub(super) sigma: f64,
    pub(super) q1: f64,
    pub(super) q2: f64,
}

impl AsimovProfile {
    /// The dataset of the profile, with room for two uncertainties above the best fit.
    pub(super) fn dataset(model: &Model) -> EngineResult<Model> {
        let upper = model.bounds[model.primary_poi()].1.max(1e6);
        background_asimov(model)?.try_with_poi_bounds(0.0, upper)
    }

    /// The shape of the `profile` of [`Self::dataset`]. `background` are the parameters of the background-only fit.
    pub(super) fn new(
        profile: &mut ProfileCache<'_, Model>,
        bins: &SensitiveBins,
        background: &[f64],
    ) -> Self {
        let best = profile.best_r();
        let sigma = Self::curvature_sigma(profile, bins, background);
        if !(sigma.is_finite() && sigma > 0.0) {
            return Self {
                sigma,
                q1: f64::NAN,
                q2: f64::NAN,
            };
        }
        Self {
            sigma,
            q1: profile.q(best + sigma),
            q2: profile.q(best + 2.0 * sigma),
        }
    }

    /// The uncertainty from the Hessian of a fit that may go a little below r = 0, but not so far that a yield becomes
    /// negative; or else from a small step along the profile.
    fn curvature_sigma(
        profile: &mut ProfileCache<'_, Model>,
        bins: &SensitiveBins,
        background: &[f64],
    ) -> f64 {
        let asimov = profile.backend();
        let expected_sigma = if bins.total_sensitivity > 1e-12 {
            1.0 / bins.total_sensitivity.sqrt()
        } else {
            1.0
        };
        let margin = if bins.room_below_zero.is_finite() {
            (0.05 * bins.room_below_zero).min(0.1 * expected_sigma)
        } else {
            0.05 * expected_sigma
        };
        let upper = asimov.bounds[asimov.primary_poi()].1;
        if margin > 1e-12 {
            let from_hessian = asimov
                .try_with_poi_bounds(-margin, upper)
                .and_then(|interior| interior.fit_free_typed(&[], Some(background)))
                .ok()
                .and_then(|fitted| fitted.hesse_error(profile.poi_name()));
            if let Some(sigma) = from_hessian.filter(|sigma| *sigma > 1e-12 && *sigma < 1e12) {
                return sigma;
            }
        }
        let best = profile.best_r();
        let step = (0.05 * expected_sigma).max(1e-4);
        let q = profile.q(best + step);
        if q > 1e-12 {
            return step / q.sqrt();
        }
        one_sigma_of_profile(profile, best, 0.0, upper).unwrap_or(f64::NAN)
    }

    /// The largest relative difference from a parabola, NaN where neither point has a value.
    pub(super) fn deviation(&self) -> f64 {
        [(self.q1 - 1.0).abs(), (self.q2 / 4.0 - 1.0).abs()]
            .into_iter()
            .filter(|deviation| deviation.is_finite())
            .reduce(f64::max)
            .unwrap_or(f64::NAN)
    }
}
