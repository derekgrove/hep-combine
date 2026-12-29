//! Pseudo-data: Asimov data sets, which are what the model expects, and frequentist toys, which are drawn from it.

use nalgebra::DMatrix;

use super::quadrature::asimov_events;
use super::{
    fit_parametric_with, template_params, CountConstraintKind, MultiVarGaussianConstraint,
    ParamComponent, ParametricChannel, ParametricFitOptions, ParametricModel, UnbinnedChannel,
    UnbinnedDataset,
};
use crate::fit::Rng;

/// Set the global observables of `model` to what the constraints expect at `params`, or with `rng` to a draw from
/// them; those of constraints that act on constant parameters alone are not drawn. `caller` is for errors.
fn set_global_observables(
    model: &mut ParametricModel,
    params: &[f64],
    mut rng: Option<&mut Rng>,
    caller: &str,
) -> Result<(), String> {
    let constant = &model.constant;
    let is_drawn = rng.is_some();
    let is_kept = |parameters: &[usize]| {
        is_drawn && !parameters.is_empty() && parameters.iter().all(|k| constant.contains(k))
    };

    for c in &model.constraints {
        if !is_kept(&[c.index]) {
            let expected = params[c.index];
            model.gobs[c.index] = match &mut rng {
                Some(rng) => c.sample_gobs(expected, rng),
                None => expected,
            };
        }
    }

    // (`PAR-15`)
    let formulas = &model.formula_constraints;
    model.formula_constraint_gobs.resize(formulas.len(), 0.0);
    for (constraint, observed) in formulas.iter().zip(&mut model.formula_constraint_gobs) {
        if is_kept(&constraint.args) {
            continue;
        }
        let args: Vec<f64> = constraint.args.iter().map(|&k| params[k]).collect();
        let expected = constraint.expr.eval_value(&args);
        match &mut rng {
            Some(rng) if expected.is_finite() => {
                *observed = rng.normal(expected, constraint.sigma);
            }
            Some(_) => {
                return Err(format!(
                    "{caller}: formula constraint '{}' evaluated to non-finite {expected}",
                    constraint.name
                ));
            }
            None if expected.is_finite() => *observed = expected,
            None => {}
        }
    }

    // (`WS-18`)
    for constraint in &mut model.count_constraints {
        let mut parameters = Vec::new();
        constraint.collect_params(&mut parameters);
        if is_kept(&parameters) {
            continue;
        }
        let name = &constraint.name;
        match &mut constraint.kind {
            CountConstraintKind::Poisson { mean, obs } => {
                let mean = mean.eval(params);
                if !mean.is_finite() || mean < 0.0 {
                    return Err(format!(
                        "{caller}: Poisson count constraint '{name}' evaluated to invalid mean {mean}"
                    ));
                }
                *obs = match &mut rng {
                    Some(rng) => rng.poisson(mean),
                    None => mean,
                };
            }
            CountConstraintKind::Gamma {
                obs,
                gamma,
                beta,
                mu,
            } => {
                let (gamma, beta, mu) = (gamma.eval(params), beta.eval(params), mu.eval(params));
                let are_finite = [gamma, beta, mu].iter().all(|v| v.is_finite());
                if !are_finite || gamma <= 0.0 || beta <= 0.0 {
                    return Err(format!(
                        "{caller}: Gamma count constraint '{name}' has invalid parameters (gamma={gamma}, beta={beta}, mu={mu})"
                    ));
                }
                let standard = match &mut rng {
                    Some(rng) => rng.gamma(gamma).max(1e-300),
                    None => gamma,
                };
                *obs = mu + beta * standard;
            }
        }
    }

    for constraint in &mut model.multivar_constraints {
        let mut parameters = Vec::new();
        constraint.collect_params(&mut parameters);
        if is_kept(&parameters) {
            continue;
        }
        let shifts = rng
            .as_deref_mut()
            .map(|rng| correlated_shifts(constraint, rng));
        let shifts = shifts.transpose().map_err(|e| format!("{caller}: {e}"))?;
        for i in 0..constraint.dim {
            let expected = constraint.vars[i].eval(params);
            if !expected.is_finite() {
                return Err(format!(
                    "{caller}: multivar Gaussian constraint '{}' dim {i} evaluated to non-finite {expected}",
                    constraint.name
                ));
            }
            constraint.gobs[i] = shifts
                .as_ref()
                .map_or(expected, |shifts| expected + shifts[i]);
        }
    }
    Ok(())
}

/// Shifts of the global observables of a multivariate Gaussian constraint, drawn from it.
fn correlated_shifts(
    constraint: &MultiVarGaussianConstraint,
    rng: &mut Rng,
) -> Result<Vec<f64>, String> {
    let n = constraint.dim;
    let not_definite = |matrix: &str| {
        let name = &constraint.name;
        format!("multivar Gaussian '{name}' {matrix} is not SPD")
    };
    let precision = DMatrix::from_row_slice(n, n, &constraint.precision);
    let precision = precision
        .cholesky()
        .ok_or_else(|| not_definite("precision"))?;
    let covariance = precision.inverse();
    let covariance = (&covariance + covariance.transpose()) * 0.5;
    let factor = covariance
        .cholesky()
        .ok_or_else(|| not_definite("covariance"))?;
    let factor = factor.l();
    let standard: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 1.0)).collect();
    let shift = |i: usize| (0..=i).fold(0.0, |sum, k| sum + factor[(i, k)] * standard[k]);
    Ok((0..n).map(shift).collect())
}

/// The expected events in every bin, from the expected `yields` of the components.
fn expected_in_bins(
    components: &[ParamComponent],
    yields: &[f64],
    bin_edges: &[f64],
    params: &[f64],
) -> Result<Vec<f64>, String> {
    let mut expected = vec![0.0; bin_edges.len() - 1];
    for (component, events) in components.iter().zip(yields) {
        let (fractions, _) = component.pdf.bin_integrals_and_grad(bin_edges, params)?;
        for (expected, fraction) in expected.iter_mut().zip(fractions) {
            *expected += events * fraction;
        }
    }
    Ok(expected)
}

fn check_length(model: &ParametricModel, params: &[f64], caller: &str) -> Result<(), String> {
    model.validate()?;
    if params.len() == model.names.len() {
        return Ok(());
    }
    Err(format!(
        "{caller}: params length ({}) does not match model ({})",
        params.len(),
        model.names.len()
    ))
}

/// Build an Asimov dataset directly at parameter vector `params` (no fit).
///
/// - For [`ParametricChannel::Unbinned`] channels: weighted events at the nodes of a quadrature that integrates every
///   component to 1 within `1e-9`, at `params` and wherever the floating shape parameters can move it; an `Err`
///   names the channel and the component if no mesh within the node budget does. For conditional observables
///   (`domain.len() < observables.len()`), uses all events when `n <= 256` and strictly permutation-invariant sorted
///   quantile-spaced representative conditioning values when `n > 256`.
/// - For [`ParametricChannel::BinnedParametric`] channels: sets `counts[b]` to exact expected bin yields $\mu_b$.
/// - For [`ParametricChannel::BinnedTemplate`] channels: sets expected counts, global observables, and BB-lite shifts.
/// - Updates `gobs[c.index] = params[c.index]` for every constrained parameter.
pub fn generate_asimov_parametric_at(
    model: &ParametricModel,
    params: &[f64],
) -> Result<ParametricModel, String> {
    const CALLER: &str = "generate_asimov_parametric_at";
    check_length(model, params, CALLER)?;
    let mut asimov = model.clone();
    set_global_observables(&mut asimov, params, None, CALLER)?;
    for channel in &mut asimov.channels {
        match channel {
            ParametricChannel::Unbinned {
                name,
                observables,
                domain,
                components,
                data,
                extended,
                ..
            } => {
                let channel = UnbinnedChannel {
                    name,
                    domain,
                    components,
                    data,
                    extended: *extended,
                };
                let (columns, weights) = asimov_events(model, channel, params)?;
                *data = UnbinnedDataset::from_columns(observables.clone(), columns)?
                    .with_weights(weights)?;
            }
            ParametricChannel::BinnedParametric {
                bin_edges,
                components,
                data,
                ..
            } => {
                let yields = components.iter().map(|c| c.finite_yield(params));
                let yields = yields.collect::<Result<Vec<f64>, String>>()?;
                let expected = expected_in_bins(components, &yields, bin_edges, params)?;
                data.counts = expected.into_iter().map(|events| events.max(0.0)).collect();
                data.sumw2 = None;
            }
            ParametricChannel::BinnedTemplate {
                model: template,
                param_map,
                ..
            } => {
                let values = template_params(params, param_map)?;
                let (counts, bb_gobs) = template.expected(&values);
                let mut gobs = template.gobs.clone();
                let gaussian = template.constraints.iter().map(|c| c.index);
                for k in gaussian.chain(template.poisson.iter().copied()) {
                    if !template.is_constraint_ignored(k) {
                        let (lo, hi) = template.gobs_bounds[k];
                        gobs[k] = values[k].clamp(lo, hi);
                    }
                }
                **template = template.with_data(Some(counts), Some(gobs), Some(bb_gobs));
            }
        }
    }
    Ok(asimov)
}

/// Generate a post-fit conditional Asimov dataset (Combine's `asimovDatasetWithFit`):
/// fits `model` with `fixed` held at their requested values, moves global observables to the fitted
/// parameters, and replaces every channel's dataset with its exact expected Asimov dataset.
pub fn generate_asimov_parametric(
    model: &ParametricModel,
    fixed: &[(String, f64)],
    log: &dyn Fn(&str),
) -> Result<ParametricModel, String> {
    let options = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let fitted = fit_parametric_with(model, fixed, None, &options, log)?;
    if !fitted.nll.is_finite() {
        return Err(format!(
            "generate_asimov_parametric: conditional fit failed ({})",
            fitted.message
        ));
    }
    log(&format!(
        "  Asimov dataset: conditional fit NLL {:.6} ({})",
        fitted.nll, fitted.message
    ));
    for warning in model.asimov_binning_warnings(&fitted.point) {
        log(&warning);
    }
    generate_asimov_parametric_at(model, &fitted.point)
}

/// The place of one of `n` things, all equally probable.
fn pick(n: usize, rng: &mut Rng) -> usize {
    ((rng.uniform() * n as f64) as usize).min(n - 1)
}

/// How many events a toy has of every component: Poisson numbers around the `yields` over the mean event weight, or
/// for a channel that is not extended a fixed total `n_events` divided at random.
fn toy_event_numbers(
    yields: &[f64],
    mean_weight: f64,
    fixed_total: Option<usize>,
    rng: &mut Rng,
) -> Option<Vec<usize>> {
    let Some(n_events) = fixed_total else {
        let numbers = yields.iter().map(|y| rng.poisson(y / mean_weight));
        return Some(numbers.map(|n| n.max(0.0).round() as usize).collect());
    };
    let total: f64 = yields.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let mut sum = 0.0;
    let mut cumulative = Vec::with_capacity(yields.len());
    for y in yields {
        sum += y / total;
        cumulative.push(sum);
    }
    let mut numbers = vec![0; yields.len()];
    for _ in 0..n_events {
        let u = rng.uniform() * sum;
        let component = cumulative.partition_point(|&c| c < u);
        numbers[component.min(yields.len() - 1)] += 1;
    }
    Some(numbers)
}

/// The expected events of every component, which must not be negative.
fn toy_yields(
    components: &[ParamComponent],
    params: &[f64],
    context: &str,
) -> Result<Vec<f64>, String> {
    let yields = components.iter().map(|component| {
        let events = component.yield_ref.eval(params);
        if events.is_finite() && events >= 0.0 {
            return Ok(events);
        }
        let name = &component.name;
        Err(format!(
            "{context}component '{name}' has invalid yield {events}"
        ))
    });
    yields.collect()
}

/// Generate a deterministic frequentist pseudo-experiment (toy) dataset from `model` at `params`:
/// - Fluctuates global observables `gobs` for all non-constant Gaussian constraints;
/// - For extended [`ParametricChannel::Unbinned`] channels: draws $N_c \sim \mathrm{Poisson}(\nu_c(\theta))$
///   per component and samples event coordinates via [`Pdf::sample`](crate::pdfs::Pdf::sample) (for non-extended
///   channels, keeps total event count fixed and draws multinomial component counts);
/// - For [`ParametricChannel::BinnedParametric`] channels: draws $n_b \sim \mathrm{Poisson}(\mu_b(\theta))$ per bin;
/// - For [`ParametricChannel::BinnedTemplate`] channels: draws frequentist `gobs`/`bb_gobs` and Poisson bin counts.
pub fn generate_toy_parametric(
    model: &ParametricModel,
    params: &[f64],
    rng: &mut Rng,
) -> Result<ParametricModel, String> {
    const CALLER: &str = "generate_toy_parametric";
    check_length(model, params, CALLER)?;
    let mut toy = model.clone();
    set_global_observables(&mut toy, params, Some(rng), CALLER)?;
    for channel in &mut toy.channels {
        match channel {
            ParametricChannel::Unbinned {
                name,
                observables,
                domain,
                components,
                data,
                extended,
                ..
            } => {
                let channel = UnbinnedChannel {
                    name,
                    domain,
                    components,
                    data,
                    extended: *extended,
                };
                let (columns, weights) = toy_events(channel, params, rng)?;
                let events = UnbinnedDataset::from_columns(observables.clone(), columns)?;
                *data = match weights {
                    Some(weights) => events.with_weights(weights)?,
                    None => events,
                };
            }
            ParametricChannel::BinnedParametric {
                name,
                bin_edges,
                components,
                data,
                ..
            } => {
                let yields = toy_yields(components, params, &format!("{CALLER}: "))?;
                let expected = expected_in_bins(components, &yields, bin_edges, params)?;
                let is_weighted = |sumw2: &&Vec<f64>| {
                    let mut bins = sumw2.iter().zip(&data.counts);
                    bins.any(|(s, c)| (s - c).abs() > 1e-9 * (1.0 + c))
                };
                let Some(sumw2) = data.sumw2.as_ref().filter(is_weighted) else {
                    data.counts = expected
                        .iter()
                        .map(|&mu| rng.poisson(mu.max(0.0)))
                        .collect();
                    data.sumw2 = None;
                    continue;
                };
                let total: f64 = data.counts.iter().sum();
                let total_sumw2: f64 = sumw2.iter().sum();
                if total <= 0.0 || total_sumw2 <= 0.0 {
                    return Err(format!(
                        "{CALLER}: weighted binned channel '{name}' has non-positive prototype count/sumw2 totals"
                    ));
                }
                // Scaled Poisson numbers: every event of a bin has the mean weight of the bin.
                let bins = expected.iter().zip(&data.counts).zip(sumw2);
                let (counts, sumw2) = bins
                    .map(|((mu, &count), &sumw2)| {
                        let weight = if count > 0.0 && sumw2 > 0.0 {
                            sumw2 / count
                        } else {
                            total_sumw2 / total
                        };
                        let n = rng.poisson((mu / weight).max(0.0));
                        (weight * n, weight * weight * n)
                    })
                    .unzip();
                data.counts = counts;
                data.sumw2 = Some(sumw2);
            }
            ParametricChannel::BinnedTemplate {
                model: template,
                param_map,
                ..
            } => {
                let values = template_params(params, param_map)?;
                let (gobs, bb_gobs) = template.sample_gobs_for_toy(&values, rng);
                let cells = template.cell_coeffs(&values);
                let bins = template.bin_yields(&values, true);
                let (x, t) = template.bb_profile(&cells, &bins);
                let counts = (0..template.bins.len())
                    .map(|b| rng.poisson((bins[b] + t[b] * x[b]).max(0.0)))
                    .collect();
                **template = template.with_data(Some(counts), Some(gobs), Some(bb_gobs));
            }
        }
    }
    Ok(toy)
}

/// The events of a toy, by observable, and their weights if the events of `data` have any. Weights, and observables
/// outside the domain, are taken from randomly picked events of `data` (`PAR-15`), which preserves the expectation
/// and the variance of a compound Poisson process.
#[allow(clippy::type_complexity)]
fn toy_events(
    channel: UnbinnedChannel,
    params: &[f64],
    rng: &mut Rng,
) -> Result<(Vec<Vec<f64>>, Option<Vec<f64>>), String> {
    let UnbinnedChannel {
        name: channel,
        domain,
        components,
        data,
        extended,
    } = channel;
    let context = format!("generate_toy_parametric: channel '{channel}' ");
    let yields = toy_yields(components, params, &context)?;
    let error = |text: String| format!("generate_toy_parametric: {text}");
    let is_weighted = |weights: &&Vec<f64>| weights.iter().any(|w| (w - 1.0).abs() > 1e-12);
    let weights = data.weights.as_ref().filter(is_weighted);
    let mut mean_weight = 1.0;
    if let Some(weights) = weights {
        if weights.iter().any(|&w| !w.is_finite() || w <= 0.0) {
            return Err(error(format!(
                "weighted channel '{channel}' has non-positive event weights; compound-Poisson weighted toy generation requires strictly positive prototype weights"
            )));
        }
        mean_weight = weights.iter().sum::<f64>() / weights.len() as f64;
    }
    let fixed_total = (!extended).then(|| data.num_events());
    let numbers = toy_event_numbers(&yields, mean_weight, fixed_total, rng).ok_or_else(|| {
        error(format!(
            "non-extended channel '{channel}' has zero total yield"
        ))
    })?;

    let n_events: usize = numbers.iter().sum();
    let mut columns = vec![Vec::with_capacity(n_events); data.columns.len()];
    let mut toy_weights = weights.map(|_| Vec::with_capacity(n_events));
    for (component, &n) in components.iter().zip(&numbers).filter(|(_, n)| **n > 0) {
        if domain.len() == columns.len() {
            let sampled = component.pdf.sample(domain, params, n, rng)?;
            for (column, sampled) in columns.iter_mut().zip(sampled) {
                column.extend(sampled);
            }
            if let (Some(weights), Some(toy_weights)) = (weights, &mut toy_weights) {
                toy_weights.extend((0..n).map(|_| weights[pick(weights.len(), rng)]));
            }
            continue;
        }
        let n_prototypes = data.num_events();
        if n_prototypes == 0 {
            return Err(error(format!(
                "conditional channel '{channel}' has no prototype conditioning events"
            )));
        }
        let &[(lo, hi)] = domain else {
            return Err(error(format!(
                "conditional sampling supports 1D integrated domain, got {}",
                domain.len()
            )));
        };
        let mut x = vec![0.0; columns.len()];
        for _ in 0..n {
            let event = pick(n_prototypes, rng);
            for (value, column) in x.iter_mut().zip(&data.columns).skip(1) {
                *value = column[event];
            }
            columns[0].extend(component.pdf.sample_1d_at(&x, lo, hi, params, 1, rng)?);
            for (column, value) in columns.iter_mut().zip(&x).skip(1) {
                column.push(*value);
            }
            if let (Some(weights), Some(toy_weights)) = (weights, &mut toy_weights) {
                toy_weights.push(weights[event]);
            }
        }
    }
    Ok((columns, toy_weights))
}
