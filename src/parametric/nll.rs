//! The negative log-likelihood of a [`ParametricModel`] and its gradient.

use std::cell::Cell;
use std::ops::Range;

use rayon::prelude::*;
use statrs::function::gamma::{digamma, ln_gamma};

use super::{
    BinnedParametricData, CountConstraint, CountConstraintKind, ParamComponent, ParametricChannel,
    ParametricModel, UnbinnedChannel,
};
use crate::model::{Constraint, FormulaConstraint, Model};
use crate::pdfs::{ParamRef, PreparedPdf, PreparedScratch};

/// Minimum event count in an unbinned channel to enable deterministic chunked `rayon` parallelization.
const PARALLEL_EVENT_THRESHOLD: usize = 2048;

/// Size of the chunks of events that are summed in parallel.
///
/// It depends strictly on `n_events` (never on `rayon::current_num_threads()`), guaranteeing bitwise-identical
/// reductions across thread counts while keeping chunks coarse enough to eliminate allocator and scheduling contention.
fn chunk_size(n_events: usize) -> usize {
    (n_events / 128).clamp(512, 8192)
}

/// Whether an event is in the domain, inclusive as RooFit's `CutRange`, and its first observable in one of `ranges`.
#[inline]
fn is_inside(x: &[f64], domain: &[(f64, f64)], ranges: Option<&[(f64, f64)]>) -> bool {
    let is_between = |x: f64, (lo, hi): (f64, f64)| x >= lo && x <= hi;
    x.iter()
        .zip(domain)
        .all(|(&x, &range)| is_between(x, range))
        && ranges.is_none_or(|ranges| ranges.iter().any(|&range| is_between(x[0], range)))
}

/// The components of an unbinned channel at one point, with everything that does not depend on the event evaluated
/// once (`PDF-07`, `PDF-15`, `PDF-17`, `PDF-18`).
pub(super) struct PreparedUnbinned<'a> {
    pub yields: Vec<f64>,
    pub pdfs: Vec<PreparedPdf<'a>>,
    /// The parameters that any shape depends on.
    shape_params: Vec<usize>,
    /// Where the fit is restricted to some ranges, the fraction of each component in them, and its gradient
    /// (`PAR-03`, `PAR-19`).
    fractions: Option<Vec<(f64, Vec<f64>)>>,
}

impl<'a> PreparedUnbinned<'a> {
    pub fn new(
        channel: UnbinnedChannel<'a>,
        ranges: Option<&[(f64, f64)]>,
        params: &'a [f64],
        want_grad: bool,
    ) -> Result<Self, String> {
        let UnbinnedChannel {
            domain, components, ..
        } = channel;
        let mut yields = Vec::with_capacity(components.len());
        let mut pdfs = Vec::with_capacity(components.len());
        let mut shape_params = Vec::new();
        for component in components {
            yields.push(component.finite_yield(params)?);
            let pdf = component.pdf.prepare(domain, params, want_grad)?;
            if want_grad {
                shape_params.extend_from_slice(pdf.active_params());
            }
            pdfs.push(pdf);
        }
        shape_params.sort_unstable();
        shape_params.dedup();

        let fraction_in = |ranges: &[(f64, f64)], component: &ParamComponent| {
            let pdf = &component.pdf;
            let (fraction, slopes) =
                pdf.range_fraction_and_grad(domain, ranges, params, want_grad)?;
            if fraction.is_finite() && fraction >= 0.0 {
                return Ok((fraction, slopes));
            }
            Err(format!(
                "component '{}' has invalid fit-range acceptance fraction {fraction}",
                component.name
            ))
        };
        let fractions = ranges.map(|ranges| {
            let fractions = components.iter().map(|c| fraction_in(ranges, c));
            fractions.collect::<Result<_, String>>()
        });
        Ok(PreparedUnbinned {
            yields,
            pdfs,
            shape_params,
            fractions: fractions.transpose()?,
        })
    }

    /// The fraction of component `c` that the fit sees, and its gradient.
    fn fraction(&self, c: usize) -> (f64, &[f64]) {
        match &self.fractions {
            Some(fractions) => (fractions[c].0, &fractions[c].1),
            None => (1.0, &[]),
        }
    }

    /// The expected events that the fit sees.
    fn total(&self) -> f64 {
        let yields = self.yields.iter().enumerate();
        yields.fold(0.0, |sum, (c, events)| sum + events * self.fraction(c).0)
    }
}

/// Zeros in place, on the heap only beyond `N`: chunks and threads then neither compete for the allocator nor share
/// cache lines.
enum SmallVec<const N: usize> {
    Inline { len: usize, buf: [f64; N] },
    Heap(Vec<f64>),
}

impl<const N: usize> SmallVec<N> {
    #[inline]
    fn zeros(len: usize) -> Self {
        if len <= N {
            let buf = [0.0; N];
            Self::Inline { len, buf }
        } else {
            Self::Heap(vec![0.0; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(v) => v,
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        match self {
            Self::Inline { len, buf } => &mut buf[..*len],
            Self::Heap(v) => v,
        }
    }
}

/// Sums over some events.
struct EventSums {
    /// Of w ln f(x), where f is the density of all components.
    log_density: f64,
    /// Of the weights w that the likelihood uses.
    weight: f64,
    /// Of the weights of the events, and of their squares.
    event_weight: f64,
    event_weight_squared: f64,
    /// Of w p_c(x) / f(x) for each component's density p_c.
    share: SmallVec<8>,
    /// Of -w / f(x) times the gradient of f in the shape parameters.
    gradient: SmallVec<16>,
}

/// Buffers for the events of one thread, aligned so that no two threads share a cache line.
#[repr(align(128))]
struct EventScratch {
    x: SmallVec<8>,
    densities: SmallVec<8>,
    gradient: SmallVec<32>,
    pdf: PreparedScratch,
}

/// An unbinned channel at one point.
struct EventLoop<'a> {
    channel: UnbinnedChannel<'a>,
    ranges: Option<&'a [(f64, f64)]>,
    prepared: PreparedUnbinned<'a>,
    /// Number of parameters, or 0 without a gradient.
    n_gradient: usize,
    n_params: usize,
    weight_squared: bool,
}

impl EventLoop<'_> {
    fn scratch(&self) -> EventScratch {
        EventScratch {
            x: SmallVec::zeros(self.channel.data.columns.len()),
            densities: SmallVec::zeros(self.prepared.pdfs.len()),
            gradient: SmallVec::zeros(self.n_gradient),
            pdf: PreparedScratch::new(self.n_params),
        }
    }

    /// The sums over the `events` within the domain and the fit ranges (`PAR-01`, `PAR-03`); `None` if the density is
    /// not positive for one of them.
    fn sums(&self, events: Range<usize>, scratch: &mut EventScratch) -> Option<EventSums> {
        let UnbinnedChannel { domain, data, .. } = self.channel;
        let PreparedUnbinned {
            yields,
            pdfs,
            shape_params,
            ..
        } = &self.prepared;
        let want_grad = self.n_gradient > 0;
        let (mut log_density, mut weight) = (0.0, 0.0);
        let (mut event_weight, mut event_weight_squared) = (0.0, 0.0);
        let mut share = SmallVec::zeros(pdfs.len());
        let mut gradient = SmallVec::zeros(self.n_gradient);
        let shares = share.as_mut_slice();
        let gradients = gradient.as_mut_slice();
        let x = scratch.x.as_mut_slice();
        let densities = scratch.densities.as_mut_slice();
        let slopes = scratch.gradient.as_mut_slice();

        for e in events {
            for (value, column) in x.iter_mut().zip(&data.columns) {
                *value = column[e];
            }
            if !is_inside(x, domain, self.ranges) {
                continue;
            }
            let of_event = data.weights.as_ref().map_or(1.0, |weights| weights[e]);
            let w = if self.weight_squared {
                of_event * of_event
            } else {
                of_event
            };
            let want_slopes = want_grad && w != 0.0 && !shape_params.is_empty();
            if want_slopes {
                for &k in shape_params {
                    slopes[k] = 0.0;
                }
            }
            let mut f = 0.0;
            for ((pdf, &events), density) in pdfs.iter().zip(yields).zip(densities.iter_mut()) {
                let scale = if want_slopes { events } else { 0.0 };
                let value = pdf.eval_scaled_and_accum_grad(x, scale, &mut scratch.pdf, slopes);
                *density = value.ok()?;
                f += events * *density;
            }
            if !f.is_finite() || f <= 0.0 {
                return None;
            }
            log_density += w * f.ln();
            weight += w;
            event_weight += of_event;
            event_weight_squared += of_event * of_event;
            if want_grad && w != 0.0 {
                let per_density = w / f;
                for (sum, density) in shares.iter_mut().zip(densities.iter()) {
                    *sum += per_density * density;
                }
                for &k in shape_params {
                    gradients[k] -= per_density * slopes[k];
                }
            }
        }
        Some(EventSums {
            log_density,
            weight,
            event_weight,
            event_weight_squared,
            share,
            gradient,
        })
    }

    /// The sums over all events, chunk by chunk.
    fn all_sums(&self) -> Option<Vec<EventSums>> {
        let n = self.channel.data.num_events();
        if n < PARALLEL_EVENT_THRESHOLD {
            return Some(vec![self.sums(0..n, &mut self.scratch())?]);
        }
        let size = chunk_size(n);
        (0..n.div_ceil(size))
            .into_par_iter()
            .map_init(
                || self.scratch(),
                |scratch, chunk| self.sums(chunk * size..((chunk + 1) * size).min(n), scratch),
            )
            .collect()
    }
}

/// Exact cancellation-free saturated Poisson half-deviance $\mu - n - n \ln(\mu / n)$ and
/// derivative $(\mu - n) / \mu$ with respect to $\mu$; `None` where the probability is 0 or not defined.
#[inline]
fn poisson_deviance_and_pull(mu: f64, n: f64) -> Option<(f64, f64)> {
    if !mu.is_finite() {
        return None;
    }
    if n == 0.0 {
        return (mu >= -1e-12).then_some((mu.max(0.0), 1.0));
    }
    if mu <= 0.0 {
        return None;
    }
    let delta = (mu - n) / n;
    let deviance = if delta.abs() < 1e-4 {
        // delta - ln(1 + delta) = delta^2 * (1/2 - delta/3 + delta^2/4 - delta^3/5 + delta^4/6)
        let d2 = delta * delta;
        n * d2
            * (0.5 + delta * (-1.0 / 3.0 + delta * (0.25 + delta * (-0.2 + delta * (1.0 / 6.0)))))
    } else if delta.abs() < 0.25 {
        n * (delta - delta.ln_1p())
    } else {
        mu - n - n * (mu / n).ln()
    };
    Some((deviance, (mu - n) / mu))
}

/// The expected events of the bins of a channel, and their gradients one after the other.
#[derive(Default)]
struct BinnedScratch {
    expected: Vec<f64>,
    gradients: Vec<f64>,
}

thread_local! {
    static BINNED_SCRATCH: Cell<BinnedScratch> = Cell::default();
}

/// The parameters of an embedded datacard model.
pub(super) fn template_params(params: &[f64], param_map: &[usize]) -> Result<Vec<f64>, String> {
    let value = |&k: &usize| {
        let value = params.get(k).copied();
        value.ok_or_else(|| format!("param_map index {k} out of range"))
    };
    param_map.iter().map(value).collect()
}

/// A point at which the parts of a model are evaluated. They return their NLL, or `None` where it is not finite, and
/// add to the gradient.
struct Evaluation<'a> {
    params: &'a [f64],
    /// Squared event weights, for RooFit's `SumW2Error(true)`.
    weight_squared: bool,
    /// Empty if there is none wanted.
    gradient: Vec<f64>,
}

impl Evaluation<'_> {
    fn want_grad(&self) -> bool {
        !self.gradient.is_empty()
    }

    /// Add `scale` times the gradient of `value`.
    fn add_gradient(&mut self, value: &ParamRef, scale: f64) {
        if self.want_grad() {
            value.accum_grad_at(&[], self.params, scale, &mut self.gradient);
        }
    }

    fn add_scaled(&mut self, scale: f64, slopes: &[f64]) {
        if scale != 0.0 {
            for (sum, slope) in self.gradient.iter_mut().zip(slopes) {
                *sum += scale * slope;
            }
        }
    }

    fn unbinned(&mut self, channel: UnbinnedChannel, ranges: Option<&[(f64, f64)]>) -> Option<f64> {
        let prepared = PreparedUnbinned::new(channel, ranges, self.params, self.want_grad());
        let event_loop = EventLoop {
            channel,
            ranges,
            prepared: prepared.ok()?,
            n_gradient: self.gradient.len(),
            n_params: self.params.len(),
            weight_squared: self.weight_squared,
        };
        let UnbinnedChannel {
            components,
            data,
            extended,
            ..
        } = channel;
        let expected = event_loop.prepared.total();
        if extended {
            if data.num_events() == 0 && expected < 0.0 {
                return None;
            }
        } else if !expected.is_finite() || expected <= 0.0 {
            return None;
        }

        let (mut log_density, mut weight) = (0.0, 0.0);
        let (mut event_weight, mut event_weight_squared) = (0.0, 0.0);
        let mut shares = vec![0.0; components.len()];
        for chunk in event_loop.all_sums()? {
            log_density += chunk.log_density;
            weight += chunk.weight;
            event_weight += chunk.event_weight;
            event_weight_squared += chunk.event_weight_squared;
            for (sum, share) in shares.iter_mut().zip(chunk.share.as_slice()) {
                *sum += share;
            }
            for (sum, slope) in self.gradient.iter_mut().zip(chunk.gradient.as_slice()) {
                *sum += slope;
            }
        }

        // With squared weights RooFit scales the extended term by the sum of w^2 over that of w.
        let is_scaled = self.weight_squared && data.weights.is_some() && event_weight.abs() > 0.0;
        let extended_scale = if is_scaled {
            event_weight_squared / event_weight
        } else {
            1.0
        };
        let (nll, per_expected) = if extended {
            (extended_scale * expected - log_density, extended_scale)
        } else {
            (weight * expected.ln() - log_density, weight / expected)
        };
        if self.want_grad() {
            for (c, component) in components.iter().enumerate() {
                let (fraction, slopes) = event_loop.prepared.fraction(c);
                self.add_gradient(&component.yield_ref, per_expected * fraction - shares[c]);
                self.add_scaled(per_expected * event_loop.prepared.yields[c], slopes);
            }
        }
        Some(nll)
    }

    fn binned(
        &mut self,
        components: &[ParamComponent],
        bin_edges: &[f64],
        data: &BinnedParametricData,
        ranges: Option<&[(f64, f64)]>,
    ) -> Option<f64> {
        // (taken out of its cell, as the evaluation of a density may start another one on this thread)
        let mut scratch = BINNED_SCRATCH.take();
        let nll = self.binned_with(&mut scratch, components, bin_edges, data, ranges);
        BINNED_SCRATCH.set(scratch);
        nll
    }

    fn binned_with(
        &mut self,
        scratch: &mut BinnedScratch,
        components: &[ParamComponent],
        bin_edges: &[f64],
        data: &BinnedParametricData,
        ranges: Option<&[(f64, f64)]>,
    ) -> Option<f64> {
        let want_grad = self.want_grad();
        let n_bins = data.counts.len();
        let n_params = self.params.len();
        let BinnedScratch {
            expected,
            gradients,
        } = scratch;
        expected.clear();
        expected.resize(n_bins, 0.0);
        if want_grad {
            gradients.clear();
            gradients.resize(n_bins * n_params, 0.0);
        }
        for component in components {
            let events = component.finite_yield(self.params).ok()?;
            let (fractions, slopes) = component
                .pdf
                .bin_integrals_opt_grad(bin_edges, self.params, want_grad)
                .ok()?;
            for (expected, fraction) in expected.iter_mut().zip(&fractions) {
                *expected += events * fraction;
            }
            if want_grad {
                let rows = gradients.chunks_exact_mut(n_params);
                for ((row, &fraction), slopes) in rows.zip(&fractions).zip(&slopes) {
                    component
                        .yield_ref
                        .accum_grad_at(&[], self.params, fraction, row);
                    if events != 0.0 {
                        for (sum, slope) in row.iter_mut().zip(slopes) {
                            *sum += events * slope;
                        }
                    }
                }
            }
        }

        let mut nll = 0.0;
        for (b, (&expected, &count)) in expected.iter().zip(&data.counts).enumerate() {
            let centre = [0.5 * (bin_edges[b] + bin_edges[b + 1])];
            if !is_inside(&centre, &[], ranges) {
                continue;
            }
            let (deviance, pull) = poisson_deviance_and_pull(expected, count)?;
            let scale = match &data.sumw2 {
                Some(sumw2) if self.weight_squared && count > 0.0 => sumw2[b] / count,
                _ => 1.0,
            };
            nll += scale * deviance;
            if want_grad {
                self.add_scaled(scale * pull, &gradients[b * n_params..(b + 1) * n_params]);
            }
        }
        Some(nll)
    }

    /// An embedded datacard, without the constraints number `skipped`. A masked one keeps its other constraints.
    fn template(
        &mut self,
        model: &Model,
        param_map: &[usize],
        skipped: &[usize],
        masked: bool,
    ) -> Option<f64> {
        let values = template_params(self.params, param_map).ok()?;
        let is_active = |k: usize| !model.ignored_constraints.contains(&k);
        if masked {
            let mut nll = 0.0;
            for (i, c) in model.constraints.iter().enumerate() {
                if is_active(c.index) && !skipped.contains(&i) {
                    nll += self.gaussian(c, param_map[c.index], model.gobs[c.index])?;
                }
            }
            for &k in model.poisson.iter().filter(|&&k| is_active(k)) {
                nll += self.poisson_parameter(param_map[k], model.gobs[k])?;
            }
            for constraint in &model.formula_constraints {
                nll += self.formula(constraint, 0.0, |k| param_map[k])?;
            }
            return Some(nll);
        }
        let (mut nll, mut gradient) = model.nll_and_grad(&values);
        if !nll.is_finite() {
            return None;
        }
        for c in skipped.iter().filter_map(|&i| model.constraints.get(i)) {
            if is_active(c.index) {
                let (skipped, slope) = c.nll_and_grad(values[c.index], model.gobs[c.index]);
                nll -= skipped;
                gradient[c.index] -= slope;
            }
        }
        if self.want_grad() {
            for (&k, slope) in param_map.iter().zip(gradient) {
                self.gradient[k] += slope;
            }
        }
        Some(nll)
    }

    /// The Gaussian constraint of parameter `k` with global observable `observed`.
    fn gaussian(&mut self, constraint: &Constraint, k: usize, observed: f64) -> Option<f64> {
        let (nll, slope) = constraint.nll_and_grad(*self.params.get(k)?, observed);
        if let Some(sum) = self.gradient.get_mut(k) {
            *sum += slope;
        }
        Some(nll)
    }

    /// The constraint of parameter `k`, the mean of a Poisson distribution, by the `observed` count.
    fn poisson_parameter(&mut self, k: usize, observed: f64) -> Option<f64> {
        let mean = self.params[k];
        let (nll, slope) = if mean > 0.0 {
            (mean - observed * mean.ln(), 1.0 - observed / mean)
        } else if observed > 0.0 {
            return None;
        } else {
            (mean, 1.0)
        };
        if let Some(sum) = self.gradient.get_mut(k) {
            *sum += slope;
        }
        Some(nll)
    }

    /// A Gaussian constraint of a formula, whose argument `k` is the parameter `parameter(k)`.
    fn formula(
        &mut self,
        constraint: &FormulaConstraint,
        observed: f64,
        parameter: impl Fn(usize) -> usize,
    ) -> Option<f64> {
        let FormulaConstraint {
            expr, args, sigma, ..
        } = constraint;
        let values = args.iter().map(|&k| self.params.get(parameter(k)).copied());
        let values: Vec<f64> = values.collect::<Option<_>>()?;
        let (value, slopes) = if self.want_grad() {
            expr.eval_grad(&values)
        } else {
            (expr.eval_value(&values), Vec::new())
        };
        let residual = value - observed;
        let scale = residual / (sigma * sigma);
        for (&k, slope) in args.iter().zip(&slopes) {
            self.gradient[parameter(k)] += scale * slope;
        }
        Some(0.5 * (residual / sigma).powi(2))
    }

    fn count_constraint(&mut self, constraint: &CountConstraint) -> Option<f64> {
        let weight = constraint.weight;
        if !weight.is_finite() || weight < 0.0 {
            return None;
        }
        if weight == 0.0 {
            return Some(0.0);
        }
        let (gamma, beta, mu, observed) = match &constraint.kind {
            CountConstraintKind::Poisson { mean, obs } => {
                let (deviance, pull) = poisson_deviance_and_pull(mean.eval(self.params), *obs)?;
                self.add_gradient(mean, weight * pull);
                return Some(weight * deviance);
            }
            CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            } => (gamma, beta, mu, *obs),
        };
        let shape = gamma.eval(self.params);
        let scale = beta.eval(self.params);
        let y = observed - mu.eval(self.params);
        let is_valid = [shape, scale, y].iter().all(|v| v.is_finite());
        if !is_valid || shape <= 0.0 || scale <= 0.0 || y < 0.0 {
            return None;
        }
        if y == 0.0 {
            // The end of the support, where only an exponential distribution has a finite, positive density.
            self.add_gradient(beta, weight / scale);
            return (shape == 1.0).then(|| weight * scale.ln());
        }
        let u = y / scale;
        let ln_u = u.ln();
        self.add_gradient(gamma, weight * (digamma(shape) - ln_u));
        self.add_gradient(beta, weight * (shape - u) / scale);
        self.add_gradient(mu, weight * ((shape - 1.0) / y - 1.0 / scale));
        Some(weight * (u - (shape - 1.0) * ln_u + ln_gamma(shape) + scale.ln()))
    }
}

impl ParametricModel {
    /// Evaluate the total negative log-likelihood $\mathrm{NLL}(\theta)$ without gradients.
    pub fn nll(&self, params: &[f64]) -> f64 {
        self.evaluate(params, false, false).0
    }

    /// Evaluate the total negative log-likelihood $\mathrm{NLL}(\theta)$ and its exact analytic gradient
    /// $\nabla_\theta \mathrm{NLL}(\theta)$.
    ///
    /// Returns `(f64::INFINITY, vec![0.0; params.len()])` if any active channel encounters a non-positive
    /// probability density or non-finite value.
    pub fn nll_and_grad(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.evaluate(params, true, false)
    }

    /// Evaluate the weight-squared negative log-likelihood $\mathrm{NLL}_{w^2}(\theta)$ and exact analytic
    /// gradient used by RooFit's `SumW2Error(true)` covariance matrix $\Sigma = H_1^{-1} H_2 H_1^{-1}$.
    ///
    /// - For weighted [`ParametricChannel::Unbinned`] channels: replaces event weights $w_e \mapsto w_e^2$ and
    ///   scales the extended yield term by $\sum w_e^2 / \sum w_e$ (matching `RooNLLVar::applyWeightSquared(true)`).
    /// - For weighted [`ParametricChannel::BinnedParametric`] channels with `sumw2`: scales each bin's Poisson
    ///   deviance term by $s_{2,b} / n_b$ when $n_b > 0$ (matching exact weighted Poisson score variance).
    /// - Auxiliary constraints keep unit weight (unscaled), matching RooFit `ExternalConstraints` + `SumW2Error(true)`.
    pub fn nll_and_grad_weight_squared(&self, params: &[f64]) -> (f64, Vec<f64>) {
        self.evaluate(params, true, true)
    }

    fn evaluate(&self, params: &[f64], want_grad: bool, weight_squared: bool) -> (f64, Vec<f64>) {
        let n = params.len();
        let mut at = Evaluation {
            params,
            weight_squared,
            gradient: vec![0.0; if want_grad { n } else { 0 }],
        };
        match self.sum_of_parts(&mut at) {
            Some(nll) if nll.is_finite() && at.gradient.iter().all(|g| g.is_finite()) => {
                (nll, at.gradient)
            }
            _ => (f64::INFINITY, vec![0.0; n]),
        }
    }

    fn sum_of_parts(&self, at: &mut Evaluation) -> Option<f64> {
        if at.params.len() != self.names.len() || at.params.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let mut nll = 0.0;
        for channel in &self.channels {
            let ranges = self.fit_ranges_for(channel.name());
            nll += match channel {
                ParametricChannel::BinnedTemplate {
                    model,
                    param_map,
                    skip_constraints,
                    masked,
                    ..
                } => at.template(model, param_map, skip_constraints, *masked)?,
                _ if channel.is_masked() => continue,
                ParametricChannel::Unbinned { .. } => {
                    at.unbinned(channel.as_unbinned()?, ranges)?
                }
                ParametricChannel::BinnedParametric {
                    bin_edges,
                    components,
                    data,
                    ..
                } => at.binned(components, bin_edges, data, ranges)?,
            };
        }
        for c in &self.constraints {
            nll += at.gaussian(c, c.index, *self.gobs.get(c.index)?)?;
        }
        for (i, constraint) in self.formula_constraints.iter().enumerate() {
            let observed = self.formula_constraint_gobs.get(i).copied().unwrap_or(0.0);
            nll += at.formula(constraint, observed, |k| k)?;
        }
        for constraint in &self.count_constraints {
            nll += at.count_constraint(constraint)?;
        }
        for constraint in &self.multivar_constraints {
            let want_grad = at.want_grad();
            let constrained = constraint.nll_and_grad(at.params, want_grad, &mut at.gradient);
            nll += constrained.ok()?;
        }
        Some(nll)
    }
}

impl ParametricChannel {
    /// Evaluate per-event `(w_e, grad_theta ln p_e)` for an [`ParametricChannel::Unbinned`] channel.
    ///
    /// - When `extended == true`, `p_e` is the rate density $f_e(\theta) = \sum_c \nu_c(\theta) p_c(x_e; \theta)$,
    ///   so $J = \sum_e w_e^2 (\nabla_\theta \ln f_e)(\nabla_\theta \ln f_e)^\top$ gives the exact extended
    ///   compound-Poisson Huber–White / Langenbruch sandwich information matrix.
    /// - When `extended == false`, `p_e = f_e(\theta) / N_{\text{tot}}(\theta)` is the normalized mixture density.
    ///
    /// Component normalizations $Z_c(\theta)$ and $\nabla_\theta Z_c(\theta)$ are computed once outside the
    /// event loop for all cacheable components.
    pub fn per_event_gradients(&self, params: &[f64]) -> Result<Vec<(f64, Vec<f64>)>, String> {
        self.per_event_gradients_in_ranges(params, None)
    }

    /// Evaluate per-event `(w_e, grad_theta ln p_e)` for an [`ParametricChannel::Unbinned`]
    /// channel restricted to optional multi-interval `fit_ranges` (`PAR-03`, `PAR-19`).
    pub fn per_event_gradients_in_ranges(
        &self,
        params: &[f64],
        fit_ranges: Option<&[(f64, f64)]>,
    ) -> Result<Vec<(f64, Vec<f64>)>, String> {
        let channel = self.as_unbinned().ok_or_else(|| {
            format!(
                "per_event_gradients is only defined for Unbinned channels (got '{}')",
                self.name()
            )
        })?;
        let UnbinnedChannel {
            name,
            domain,
            components,
            data,
            extended,
        } = channel;
        if components.is_empty() {
            return Err(format!("unbinned channel '{name}' has no components"));
        }
        let n_events = data.num_events();
        let n_params = params.len();
        if n_events == 0 {
            return Ok(Vec::new());
        }

        // Without the extended term the density is normalized by the total yield.
        let ranges = fit_ranges.filter(|_| !extended);
        let prepared = PreparedUnbinned::new(channel, ranges, params, true)?;
        let mut normalization = None;
        if !extended {
            let total = prepared.total();
            if !total.is_finite() || total <= 0.0 {
                return Err(format!(
                    "non-extended channel '{name}' has non-positive total yield {total}"
                ));
            }
            let mut gradient = vec![0.0; n_params];
            for (c, component) in components.iter().enumerate() {
                let (fraction, slopes) = prepared.fraction(c);
                let yield_ref = &component.yield_ref;
                yield_ref.accum_grad_at(&[], params, fraction, &mut gradient);
                for (sum, slope) in gradient.iter_mut().zip(slopes) {
                    *sum += prepared.yields[c] * slope;
                }
            }
            normalization = Some((1.0 / total, gradient));
        }

        type Scratch = (Vec<f64>, PreparedScratch);
        let of_event = |(x, scratch): &mut Scratch, e: usize| {
            for (value, column) in x.iter_mut().zip(&data.columns) {
                *value = column[e];
            }
            if !is_inside(x, domain, fit_ranges) {
                return Ok(None);
            }
            let mut density = 0.0;
            let mut gradient = vec![0.0; n_params];
            for (c, component) in components.iter().enumerate() {
                let events = prepared.yields[c];
                let pdf = &prepared.pdfs[c];
                let value = pdf.eval_scaled_and_accum_grad(x, events, scratch, &mut gradient)?;
                density += events * value;
                let yield_ref = &component.yield_ref;
                yield_ref.accum_grad_at(&[], params, value, &mut gradient);
            }
            if !density.is_finite() || density <= 0.0 {
                return Err(format!(
                    "channel '{name}' non-positive density {density} at event {e}"
                ));
            }
            let per_density = 1.0 / density;
            gradient.iter_mut().for_each(|slope| *slope *= per_density);
            if let Some((per_total, of_total)) = &normalization {
                for (slope, of_total) in gradient.iter_mut().zip(of_total) {
                    *slope -= of_total * per_total;
                }
            }
            let weight = data.weights.as_ref().map_or(1.0, |weights| weights[e]);
            Ok(Some((weight, gradient)))
        };
        let scratch = || {
            (
                vec![0.0; data.columns.len()],
                PreparedScratch::new(n_params),
            )
        };
        let events: Vec<Option<(f64, Vec<f64>)>> = if n_events >= PARALLEL_EVENT_THRESHOLD {
            let events = (0..n_events).into_par_iter();
            events
                .map_init(scratch, of_event)
                .collect::<Result<_, String>>()?
        } else {
            let mut scratch = scratch();
            let events = (0..n_events).map(|e| of_event(&mut scratch, e));
            events.collect::<Result<_, String>>()?
        };
        Ok(events.into_iter().flatten().collect())
    }
}
