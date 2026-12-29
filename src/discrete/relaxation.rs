//! Bounds of the NLL from below: every channel fitted on its own, with its share of the constraints.

use std::collections::BTreeSet;

use statrs::function::gamma::ln_gamma;

use super::fit::Fitter;
use super::{merge_fixed, splitmix64, DiscreteModel};
use crate::fit::{FitResult, Rng};
use crate::parametric::{
    fit_parametric_with, CountConstraint, CountConstraintKind, ParametricChannel,
    ParametricFitOptions, ParametricModel,
};
use crate::pdfs::ParamRef;

/// The parameters that a channel depends on: those of its components or of its datacard. A masked datacard still has
/// its own constraints (`EXT-01`); other masked channels have nothing.
fn channel_params(channel: &ParametricChannel) -> BTreeSet<usize> {
    let mut used = Vec::new();
    if !channel.is_masked() {
        for component in channel.components() {
            used.extend(component.pdf.active_params());
            component.yield_ref.collect_params(&mut used);
        }
    }
    if let ParametricChannel::BinnedTemplate {
        model,
        param_map,
        skip_constraints,
        masked,
        ..
    } = channel
    {
        if *masked {
            let gaussian = model.constraints.iter().enumerate();
            let own = gaussian.filter(|(i, _)| !skip_constraints.contains(i));
            let single = own.map(|(_, c)| c.index).chain(model.poisson.clone());
            let single = single.filter(|&k| !model.is_constraint_ignored(k));
            let formulas = model.formula_constraints.iter();
            let in_formulas = formulas.flat_map(|c| c.args.iter().copied());
            used.extend(single.chain(in_formulas).map(|k| param_map[k]));
        } else {
            used.extend(param_map);
        }
    }
    used.into_iter().collect()
}

fn count_constraint_params(constraint: &CountConstraint) -> Vec<usize> {
    let mut used = Vec::new();
    constraint.collect_params(&mut used);
    used
}

/// The value a parameter is held at, by the caller or because it is constant.
fn held_value(base: &ParametricModel, fixed: &[(String, f64)], k: usize) -> Option<f64> {
    match fixed.iter().rfind(|(name, _)| *name == base.names[k]) {
        Some((_, value)) => Some(*value),
        None => base.constant.contains(&k).then(|| base.initial[k]),
    }
}

/// The range of an expression over the bounds of the parameters. None if it is not known, as for any formula of a
/// parameter that is not held.
fn range_of(
    expression: &ParamRef,
    base: &ParametricModel,
    fixed: &[(String, f64)],
) -> Option<(f64, f64)> {
    match expression {
        ParamRef::Obs(_) | ParamRef::MixedExpr(..) => None,
        ParamRef::Param(k) if held_value(base, fixed, *k).is_none() => {
            let (lo, hi) = base.bounds[*k];
            Some((lo.min(base.initial[*k]), hi.max(base.initial[*k])))
        }
        _ => {
            let mut used = Vec::new();
            expression.collect_params(&mut used);
            let mut point = base.initial.clone();
            for k in used {
                point[k] = held_value(base, fixed, k)?;
            }
            let value = expression.eval(&point);
            value.is_finite().then_some((value, value))
        }
    }
}

/// The lowest value that a count constraint of weight 1 can have (`REV-24`, `DISC-10`); minus infinity if there is no
/// lowest value, or if it is not known.
///
/// A Poisson constraint is a deviance, so 0 is a bound. A gamma constraint is minus the logarithm of a density, which
/// is negative where the density exceeds 1. In u = (obs - mu) / beta it is u - (gamma - 1) ln u + ln Gamma(gamma) +
/// ln beta, with the minimum at u = gamma - 1 for gamma > 1; both that minimum and ln beta grow with gamma and beta.
fn count_constraint_minimum(
    constraint: &CountConstraint,
    base: &ParametricModel,
    fixed: &[(String, f64)],
) -> f64 {
    let CountConstraintKind::Gamma {
        obs,
        gamma,
        beta,
        mu,
    } = &constraint.kind
    else {
        return 0.0;
    };
    let range = |expression| range_of(expression, base, fixed);
    let (Some((shape, max_shape)), Some((scale, max_scale))) = (range(gamma), range(beta)) else {
        return f64::NEG_INFINITY;
    };
    if !shape.is_finite() || !scale.is_finite() || shape <= 0.0 || scale <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let is_one_value = |lo: f64, hi: f64| hi - lo <= 1e-15 * lo.max(1.0);
    let mut u = (0.0, f64::INFINITY);
    if is_one_value(shape, max_shape) && is_one_value(scale, max_scale) {
        if let Some((lo, hi)) = range(mu).filter(|(lo, hi)| lo.is_finite() && hi.is_finite()) {
            let largest = obs - lo;
            if largest <= 0.0 {
                // no density anywhere (0 is as good a bound as any), or only at the edge of an exponential
                let at_edge = largest == 0.0 && shape == 1.0;
                return if at_edge { scale.ln() } else { 0.0 };
            }
            u = ((obs - hi).max(0.0) / scale, largest / scale);
        }
    }
    let value = |u: f64| u - (shape - 1.0) * u.ln() + ln_gamma(shape) + scale.ln();
    if shape > 1.0 {
        value((shape - 1.0).max(u.0).min(u.1))
    } else if shape == 1.0 {
        u.0 + scale.ln()
    } else if u.0 > 0.0 {
        value(u.0)
    } else {
        f64::NEG_INFINITY
    }
}

/// The parameters of `base`, without channels and constraints.
fn without_terms(base: &ParametricModel) -> ParametricModel {
    ParametricModel {
        names: base.names.clone(),
        initial: base.initial.clone(),
        bounds: base.bounds.clone(),
        pois: base.pois.clone(),
        constant: base.constant.clone(),
        gobs: base.gobs.clone(),
        channel_fit_ranges: base.channel_fit_ranges.clone(),
        ..ParametricModel::default()
    }
}

/// A part of the likelihood to be minimised on its own.
pub(super) struct Relaxation {
    pub model: ParametricModel,
    /// The parameters that it does not depend on, at their initial values.
    pub unused: Vec<(String, f64)>,
    /// To be added to its minimum: that of the count constraints which only other candidates of its channel depend on.
    pub offset: f64,
}

impl Relaxation {
    fn new(model: ParametricModel, used: &BTreeSet<usize>, offset: f64) -> Self {
        let unused = (0..model.names.len()).filter(|k| !used.contains(k));
        let unused = unused.map(|k| (model.names[k].clone(), model.initial[k]));
        Self {
            unused: unused.collect(),
            model,
            offset,
        }
    }

    /// Its lowest NLL from several starts, without the offset (`EXT-02`, `EXT-33`): as `fitter` starts, from the best
    /// point so far of the whole model (`incumbent`), at separate minima along the parameters that it shares with
    /// other channels, and from random points. None if the lowest NLL found is not a minimum, or without a bound on
    /// what was left out.
    pub fn minimum(
        &self,
        fitter: &Fitter,
        incumbent: Option<&[f64]>,
        shared_params: &BTreeSet<usize>,
        seed: u64,
    ) -> Result<Option<f64>, String> {
        let model = &self.model;
        let fixed = merge_fixed(fitter.fixed, &self.unused);
        let mut descent = Descent::new(model, &fixed, fitter)?;
        let is_held = |k| held_value(model, &fixed, k).is_some();
        let free: Vec<usize> = (0..model.names.len()).filter(|&k| !is_held(k)).collect();
        if !free.is_empty() {
            for start in fitter.start.iter().chain(&incumbent) {
                descent.try_from(start);
            }
            descent.screen(&free, shared_params);
            descent.try_random_starts(&free, seed);
        }
        let Descent { best, .. } = descent;
        let is_bound = best.converged && best.nll.is_finite() && self.offset.is_finite();
        Ok(is_bound.then_some(best.nll))
    }

    /// A count constraint alone.
    pub fn of_count_constraint(base: &ParametricModel, constraint: &CountConstraint) -> Self {
        let model = ParametricModel {
            count_constraints: vec![constraint.clone()],
            ..without_terms(base)
        };
        let used = count_constraint_params(constraint).into_iter().collect();
        Self::new(model, &used, 0.0)
    }
}

/// A search for the lowest minimum of a model.
struct Descent<'a> {
    model: &'a ParametricModel,
    fixed: &'a [(String, f64)],
    options: ParametricFitOptions,
    best: FitResult,
}

impl<'a> Descent<'a> {
    /// Starts with a fit from the initial values.
    fn new(
        model: &'a ParametricModel,
        fixed: &'a [(String, f64)],
        fitter: &Fitter,
    ) -> Result<Self, String> {
        let options = ParametricFitOptions {
            compute_covariance: false,
            ..fitter.options
        };
        Ok(Self {
            best: fit_parametric_with(model, fixed, None, &options, &crate::quiet)?,
            model,
            fixed,
            options,
        })
    }

    fn fit(&self, start: &[f64]) -> Result<FitResult, String> {
        fit_parametric_with(
            self.model,
            self.fixed,
            Some(start),
            &self.options,
            &crate::quiet,
        )
    }

    /// Fit from `start`, and take the result if it is lower.
    ///
    /// A point below the best minimum counts even if its fit did not converge: the minimum is then no bound. It is
    /// fitted once more, and if that does not converge either, the search ends without a bound unless there is
    /// something lower yet.
    fn try_from(&mut self, start: &[f64]) {
        let Ok(found) = self.fit(start) else {
            return;
        };
        let best = &self.best;
        if !best.nll.is_finite() {
            if found.nll.is_finite() {
                self.best = found;
            }
        } else if found.converged {
            if found.nll < best.nll || (!best.converged && found.nll <= best.nll + 1e-6) {
                self.best = found;
            }
        } else if found.nll < best.nll - 1e-6 {
            let again = self.fit(&found.point).ok().filter(|again| {
                again.nll < found.nll || (again.converged && again.nll <= found.nll + 1e-6)
            });
            self.best = again.unwrap_or(found);
        }
    }

    /// Look for separate minima along the shared parameters: a narrow signal at a floating mass has many. Each
    /// parameter moves on its own, with the others at the best point so far and the signal strength at that point, at
    /// its initial value and negative.
    fn screen(&mut self, free: &[usize], shared_params: &BTreeSet<usize>) {
        let model = self.model;
        let is_screened = |k: &&usize| shared_params.contains(k) && !model.pois.contains(k);
        let screened = free.iter().filter(is_screened);
        let ranges = screened.filter_map(|&k| Some((k, screened_range(model, k)?)));
        let ranges: Vec<(usize, (f64, f64))> = ranges.take(MAX_SCREENED).collect();

        let mut templates = vec![self.best.point.clone()];
        if let Some(&poi) = free.iter().find(|k| model.pois.contains(k)) {
            let (lo, hi) = model.bounds[poi];
            let initial = model.initial[poi];
            let positive = if initial > 0.0 { initial } else { 1.0 };
            let negative = (lo < 0.0).then_some(-1.0);
            for strength in std::iter::once(positive).chain(negative) {
                let strength = strength.clamp(lo, hi);
                if templates.iter().all(|t| (t[poi] - strength).abs() > 1e-3) {
                    let mut template = self.best.point.clone();
                    template[poi] = strength;
                    templates.push(template);
                }
            }
        }

        const N: usize = 33;
        for (k, (lo, hi)) in ranges {
            let probe = |j: usize, template: usize| {
                let mut point: Vec<f64> = templates[template].clone();
                point[k] = lo + (j as f64 + 0.5) / N as f64 * (hi - lo);
                point
            };
            // the lowest NLL at every position, and the template that has it
            let lowest_at = |j| {
                let nll = |t| (model.nll(&probe(j, t)), t);
                let finite = (0..templates.len())
                    .map(nll)
                    .filter(|(nll, _)| nll.is_finite());
                finite.min_by(|a, b| a.0.total_cmp(&b.0))
            };
            let lowest: Vec<(f64, usize)> = (0..N)
                .map(|j| lowest_at(j).unwrap_or((f64::INFINITY, 0)))
                .collect();
            let is_minimum = |j: usize| {
                let is_lower_than = |other: usize| lowest[j].0 <= lowest[other].0;
                (j == 0 || is_lower_than(j - 1)) && (j + 1 == N || is_lower_than(j + 1))
            };
            // minima first, so that points on the slope of the deepest do not take the place of the others
            let mut order: Vec<usize> = (0..N).filter(|&j| lowest[j].0.is_finite()).collect();
            order.sort_by(|&a, &b| {
                let minima_first = is_minimum(b).cmp(&is_minimum(a));
                minima_first.then(lowest[a].0.total_cmp(&lowest[b].0))
            });
            let mut tried: Vec<usize> = Vec::new();
            for j in order {
                if tried.len() < 4 && tried.iter().all(|other| other.abs_diff(j) >= 2) {
                    tried.push(j);
                    self.try_from(&probe(j, lowest[j].1));
                }
            }
        }
    }

    /// Three starts with all free parameters at random: with a constraint by it, others in one third of their range
    /// each time.
    fn try_random_starts(&mut self, free: &[usize], seed: u64) {
        let model = self.model;
        let mut rng = Rng::new(splitmix64(seed ^ 0xB2B2_57A2_7001));
        for (third, strength_offset) in [-2.0, 0.0, 2.5].into_iter().enumerate() {
            let mut point = model.initial.clone();
            for &k in free {
                let initial = model.initial[k];
                let (lo, hi) = model.bounds[k];
                let value = if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
                    let sigma = 0.5 * (c.sigma_down + c.sigma_up);
                    model.gobs[k] + rng.normal(0.0, sigma)
                } else if !(lo.is_finite() && hi.is_finite() && hi > lo) {
                    initial + rng.normal(0.0, 0.5 * initial.abs().max(1.0))
                } else if lo > 0.0 && initial > lo && hi / initial >= 5.0 && initial / lo >= 5.0 {
                    // a yield or a scale far from its bounds: about half to twice its initial value
                    let fraction = (third as f64 + rng.uniform()) / 3.0;
                    initial * ((fraction - 0.5) * 1.4).exp()
                } else if model.pois.contains(&k) && hi - lo > 20.0 {
                    initial + strength_offset + rng.normal(0.0, 0.75)
                } else {
                    let fraction = (third as f64 + rng.uniform()) / 3.0;
                    let inset = 0.02 * (hi - lo);
                    let (lo, hi) = (lo + inset, hi - inset);
                    lo + fraction * (hi - lo)
                };
                point[k] = value.clamp(lo, hi);
            }
            self.try_from(&point);
        }
    }
}

/// The largest number of parameters that a search for separate minima screens.
const MAX_SCREENED: usize = 8;

/// The bounds of a parameter, within five standard deviations of its constraint if it has one. None if they are not
/// finite.
fn screened_range(model: &ParametricModel, k: usize) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = model.bounds[k];
    if let Some(c) = model.constraints.iter().find(|c| c.index == k) {
        lo = lo.max(model.gobs[k] - 5.0 * c.sigma_down);
        hi = hi.min(model.gobs[k] + 5.0 * c.sigma_up);
    }
    (lo.is_finite() && hi.is_finite() && hi > lo).then_some((lo, hi))
}

/// How the constraints are divided among the channels.
///
/// Each part of a constraint goes with a channel that depends on all its parameters, whatever the candidates are, so
/// the parts add up to the constraint, and the minima of all channels to no more than the minimum of the model.
/// Correlated Gaussian constraints are left out, which can only lower the sum.
pub(super) struct Shares {
    /// The parameters of every channel, with those of all candidates.
    pub used_by: Vec<BTreeSet<usize>>,
    /// Parameters of more than one channel.
    pub shared_params: BTreeSet<usize>,
    /// The number of channels that take a part of each constraint.
    constraints: Vec<usize>,
    formulas: Vec<usize>,
    counts: Vec<usize>,
}

impl Shares {
    pub fn new(model: &DiscreteModel) -> Self {
        let base = &model.base;
        let mut used_by: Vec<BTreeSet<usize>> = base.channels.iter().map(channel_params).collect();
        for slot in &model.slots {
            if !base.channels[slot.channel_idx].is_masked() {
                for i in slot.active_indices() {
                    used_by[slot.channel_idx].extend(slot.candidates[i].referenced_params());
                }
            }
        }
        let n_channels = |params: &[usize]| {
            let takes_part = |used: &&BTreeSet<usize>| params.iter().all(|k| used.contains(k));
            used_by.iter().filter(takes_part).count()
        };
        let of_count = |constraint| match &count_constraint_params(constraint)[..] {
            [] => 0,
            params => n_channels(params),
        };
        Self {
            shared_params: (0..base.names.len())
                .filter(|&k| n_channels(&[k]) >= 2)
                .collect(),
            constraints: (base.constraints.iter())
                .map(|c| n_channels(&[c.index]))
                .collect(),
            formulas: (base.formula_constraints.iter())
                .map(|c| n_channels(&c.args))
                .collect(),
            counts: base.count_constraints.iter().map(of_count).collect(),
            used_by,
        }
    }

    /// Whether a channel adds nothing to the NLL.
    pub fn is_empty(&self, base: &ParametricModel, channel: usize) -> bool {
        base.channels[channel].is_masked() && self.used_by[channel].is_empty()
    }

    /// Channel `i` of `base` with its part of the constraints; `channel` is that channel with any candidates.
    pub fn relaxation(
        &self,
        base: &ParametricModel,
        i: usize,
        channel: ParametricChannel,
        fixed: &[(String, f64)],
    ) -> Relaxation {
        let used = channel_params(&channel);
        let mut model = ParametricModel {
            channels: vec![channel],
            ..without_terms(base)
        };
        for (constraint, &n) in base.constraints.iter().zip(&self.constraints) {
            if used.contains(&constraint.index) {
                let mut part = *constraint;
                part.sigma_down *= (n as f64).sqrt();
                part.sigma_up *= (n as f64).sqrt();
                model.constraints.push(part);
            }
        }
        let gobs = base.formula_constraint_gobs.iter().copied();
        let gobs = gobs.chain(std::iter::repeat(0.0));
        let formulas = base.formula_constraints.iter().zip(gobs);
        for ((constraint, gob), &n) in formulas.zip(&self.formulas) {
            if constraint.args.iter().all(|k| used.contains(k)) {
                let mut part = constraint.clone();
                part.sigma *= (n as f64).sqrt();
                model.formula_constraints.push(part);
                model.formula_constraint_gobs.push(gob);
            }
        }
        let mut offset = 0.0;
        for (constraint, &n) in base.count_constraints.iter().zip(&self.counts) {
            let params = count_constraint_params(constraint);
            let within = |used: &BTreeSet<usize>| params.iter().all(|k| used.contains(k));
            if n == 0 || !within(&self.used_by[i]) {
                continue;
            }
            let weight = constraint.weight / n as f64;
            if within(&used) {
                let mut part = constraint.clone();
                part.weight = weight;
                model.count_constraints.push(part);
            } else if weight != 0.0 {
                offset += weight * count_constraint_minimum(constraint, base, fixed);
            }
        }
        Relaxation::new(model, &used, offset)
    }

    /// The count constraints that no channel has a part of, with their index.
    pub fn remaining_count_constraints<'a>(
        &'a self,
        base: &'a ParametricModel,
    ) -> impl Iterator<Item = (usize, &'a CountConstraint)> {
        let constraints = base.count_constraints.iter().enumerate();
        constraints.filter(|(i, _)| self.counts[*i] == 0)
    }

    /// The lowest value of the Gaussian constraints that no channel has a part of (`EXT-01`).
    pub fn remaining_constraints(&self, base: &ParametricModel, fixed: &[(String, f64)]) -> f64 {
        let shares = base.constraints.iter().zip(&self.constraints);
        let remaining = shares.filter(|(_, n)| **n == 0).map(|(c, _)| c);
        let lowest = remaining.map(|constraint| {
            let k = constraint.index;
            let (lo, hi) = base.bounds[k];
            let best = held_value(base, fixed, k).unwrap_or_else(|| base.gobs[k].clamp(lo, hi));
            constraint.nll_and_grad(best, base.gobs[k]).0
        });
        lowest
            .filter(|nll| nll.is_finite())
            .fold(0.0, |sum, nll| sum + nll)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discrete::{DiscreteCandidate, DiscreteSlot};
    use crate::parametric::{BinnedParametricData, ParamComponent};
    use crate::pdfs::{Exponential, Gaussian, Pdf, PowerLaw};

    /// Verify the exact EXT-01 algebraic decomposition identity:
    ///   sum_of_relaxations(theta) == full_materialized_nll(theta)
    /// identically at arbitrary parameter vectors `theta`, across both unmasked and base-masked
    /// `BinnedTemplate` counting channels (`gmN 0, 1, 2, 3, 10` and `lnN`) + shared constraints.
    #[test]
    fn ext01_relaxation_sum_equals_full_objective_identically() {
        let edges: Vec<f64> = (0..=20).map(|i| 100.0 + 4.0 * i as f64).collect();

        for &(kind, mask_cnt, fix_lnn_pull) in &[
            ("gmn0", false, false),
            ("gmn1", false, false),
            ("gmn2", false, false),
            ("gmn3", false, false),
            ("gmn10", false, false),
            ("gmn0", true, false),
            ("gmn1", true, false),
            ("gmn2", true, false),
            ("gmn3", true, false),
            ("gmn10", true, false),
            ("lnn", false, false),
            ("lnn", true, false),
            ("lnn", true, true),
        ] {
            let mut base = ParametricModel::new();
            let r_idx = base.add_poi("r", 1.0, (-10.0, 10.0)).unwrap();
            let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
            base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

            let mut slots = Vec::new();
            for cat in 0..3 {
                let nb_idx = base
                    .add_param(format!("nb_{cat}"), 500.0, (1.0, 5000.0))
                    .unwrap();
                let lam_idx = base
                    .add_param(format!("lam_{cat}"), -0.03, (-0.5, -1e-4))
                    .unwrap();
                let alp_idx = base
                    .add_param(format!("alp_{cat}"), -4.0, (-20.0, -0.05))
                    .unwrap();
                let sig_pdf = Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(125.0),
                    sigma: ParamRef::Const(2.0),
                });
                let exp_pdf = Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(lam_idx),
                });
                let pow_pdf = Pdf::PowerLaw(PowerLaw {
                    obs_idx: 0,
                    alpha: ParamRef::Param(alp_idx),
                });
                let sig_yield =
                    ParamRef::from_expr_str("20.0 * @0 * exp(0.05 * @1)", vec![r_idx, lumi_idx])
                        .unwrap();
                let counts = vec![25.0; 20];
                let data =
                    BinnedParametricData::new(format!("m_{cat}"), edges.clone(), counts).unwrap();
                base.add_channel(ParametricChannel::BinnedParametric {
                    name: format!("cat{cat}"),
                    observable: format!("m_{cat}"),
                    bin_edges: edges.clone(),
                    components: vec![
                        ParamComponent {
                            name: "sig".into(),
                            pdf: sig_pdf,
                            yield_ref: sig_yield,
                            is_signal: true,
                        },
                        ParamComponent {
                            name: "bkg".into(),
                            pdf: exp_pdf.clone(),
                            yield_ref: ParamRef::Param(nb_idx),
                            is_signal: false,
                        },
                    ],
                    data,
                    masked: false,
                })
                .unwrap();
                slots.push(DiscreteSlot::new(
                    format!("pdfindex_{cat}"),
                    cat,
                    1,
                    vec![
                        DiscreteCandidate::new("exp", exp_pdf),
                        DiscreteCandidate::new("pow", pow_pdf),
                    ],
                ));
            }

            // Embedded counting channel with gmN or lnN nuisance.
            let gm: Option<u32> = kind.strip_prefix("gmn").map(|t| t.parse().unwrap());
            let alpha = 0.6_f64;
            let rate = gm.map_or(alpha, |k| alpha * k as f64);
            let nuis = match gm {
                Some(k) => format!("fake_stat0 gmN {k} - - {alpha}\n"),
                None => "fake_stat0 lnN - - 1.5\n".to_string(),
            };
            let card_text = format!(
                "imax 1\njmax 2\nkmax 1\nbin cnt\nobservation 4\nbin cnt cnt cnt\nprocess sig zz fake0\nprocess 0 1 2\nrate 0.5 3.0 {rate}\n{nuis}"
            );
            let card = crate::datacard::parse("unit_cnt.txt", &card_text).unwrap();
            let cnt = crate::model::Model::new(&card, None).unwrap();
            base.add_binned_template("cnt", cnt).unwrap();
            if mask_cnt {
                assert!(base.set_channel_masked("cnt", true));
            }
            let dm = DiscreteModel::new(base, slots).unwrap();
            let shares = Shares::new(&dm);

            let combo = vec![0, 1, 0];
            let (mat, _, _) = dm.materialize(&combo).unwrap();

            // Build a non-trivial arbitrary parameter vector `theta` (pulled lumi, non-nominal r & fake_stat0).
            let mut theta = mat.initial.clone();
            theta[mat.index("r").unwrap()] = 1.75;
            theta[mat.index("lumi").unwrap()] = -1.35;
            if let Some(fi) = mat.index("fake_stat0") {
                theta[fi] = if kind == "lnn" { 2.2 } else { 3.7 };
            }

            let fixed: Vec<(String, f64)> = if fix_lnn_pull {
                vec![("fake_stat0".to_string(), 2.2)]
            } else {
                Vec::new()
            };

            let full_nll = mat.nll(&theta);

            // Sum every channel relaxation evaluated at the EXACT same `theta`, plus orphan constraints.
            let mut sum_relax = 0.0_f64;
            for (ci, ch) in mat.channels.iter().enumerate() {
                if shares.is_empty(&mat, ci) {
                    continue;
                }
                let relaxed = shares.relaxation(&mat, ci, ch.clone(), &fixed);
                sum_relax += relaxed.model.nll(&theta) + relaxed.offset;
            }
            if fix_lnn_pull {
                sum_relax += shares.remaining_constraints(&mat, &fixed);
            } else if mask_cnt && kind == "lnn" {
                // Unreferenced free lnN constraint is >= 0, so sum_relax <= full_nll.
                assert!(
                    sum_relax <= full_nll + 1e-12,
                    "case ({kind}, mask={mask_cnt}, fix={fix_lnn_pull}): sum_relax={sum_relax} > full_nll={full_nll}"
                );
                // Adding its exact constraint value at theta gives exact equality!
                let fi = mat.index("fake_stat0").unwrap();
                let c = mat.constraints.iter().find(|c| c.index == fi).unwrap();
                sum_relax += c.nll_and_grad(theta[fi], mat.gobs[fi]).0;
            }

            assert!(
                (sum_relax - full_nll).abs() <= 1e-11 * full_nll.abs().max(1.0),
                "EXT-01 identity failed for ({kind}, mask={mask_cnt}, fix={fix_lnn_pull}): sum_relax={sum_relax:.12} vs full_nll={full_nll:.12} (diff={:.3e})",
                sum_relax - full_nll
            );
        }
    }

    #[test]
    fn rev24_gamma_count_constraint_analytic_infimum_exact() {
        let mut base = ParametricModel::new();
        let q = base.add_param("q", 0.998, (0.5, 0.9999)).unwrap();
        let cc = CountConstraint::gamma(
            "g",
            1.0,
            ParamRef::Const(3.0),
            ParamRef::Const(1e-3),
            ParamRef::Param(q),
        );
        let inf = count_constraint_minimum(&cc, &base, &[]);
        let exact = 2.0 - 2.0 * (2.0_f64).ln() + ln_gamma(3.0) + (1e-3_f64).ln();
        assert!((inf - exact).abs() < 1e-12, "inf={inf} vs exact={exact}");

        // Bounded away from global minimum (q <= 0.99 => y >= 0.01 => u >= 10 > g-1=2):
        let mut base_clipped = ParametricModel::new();
        let q2 = base_clipped.add_param("q2", 0.95, (0.5, 0.99)).unwrap();
        let cc2 = CountConstraint::gamma(
            "g2",
            1.0,
            ParamRef::Const(3.0),
            ParamRef::Const(1e-3),
            ParamRef::Param(q2),
        );
        let inf2 = count_constraint_minimum(&cc2, &base_clipped, &[]);
        let exact2 = 10.0 - 2.0 * (10.0_f64).ln() + ln_gamma(3.0) + (1e-3_f64).ln();
        assert!(
            (inf2 - exact2).abs() < 1e-12,
            "inf2={inf2} vs exact2={exact2}"
        );

        // 0 < gamma < 1 with u_lo = 0 => unbounded below => -inf (never falsely prunes).
        let mut base_sing = ParametricModel::new();
        let q3 = base_sing.add_param("q3", 0.5, (0.0, 1.0)).unwrap();
        let cc3 = CountConstraint::gamma(
            "g3",
            1.0,
            ParamRef::Const(0.5),
            ParamRef::Const(1.0),
            ParamRef::Param(q3),
        );
        assert_eq!(
            count_constraint_minimum(&cc3, &base_sing, &[]),
            f64::NEG_INFINITY
        );
    }
}
