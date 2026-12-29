//! Asimov data of an unbinned channel: events at the nodes of a quadrature, weighted with the density the model expects
//! there, so that the likelihood of the data set is the integral over the density.
//!
//! The mesh has to integrate every component to 1, not only at the parameters of the data set but wherever a fit can
//! move the shapes (`EXT-23`): a peak that floats into a coarse part of the mesh would find a wrong likelihood.

use std::collections::BTreeSet;

use super::{ParametricModel, PreparedUnbinned, UnbinnedChannel, UnbinnedDataset};
use crate::pdfs::generic::dedup_features;
use crate::pdfs::special::graded_mesh_edges_params;
use crate::pdfs::{Pdf, PreparedScratch};
use crate::pyfmt::g;

/// Largest number of conditioning events that a conditional Asimov data set takes as they are; more are represented by
/// this many quantiles.
const MAX_CONDITIONING_EVENTS: usize = 256;
/// Largest error of the integral of a component.
const CLOSURE_TOLERANCE: f64 = 1e-9;
/// Largest difference of the integrals over a panel and over its two halves.
const ADAPTIVE_TOLERANCE: f64 = 1e-10;
/// Largest number of nodes of a mesh.
const MAX_NODES: usize = 250_000;
/// Largest number of nodes for all conditioning events together.
const MAX_CONDITIONAL_NODES: usize = 500_000;
/// Panels of the adaptive bisection for a conditional channel.
const MAX_CONDITIONAL_PANELS: usize = 4_096;

/// Positive half of the 8-point Gauss–Legendre rule `(node, weight)` on `[-1, 1]`.
#[allow(clippy::excessive_precision)]
const GL8_HALF: [(f64, f64); 4] = [
    (0.183_434_642_495_649_80, 0.362_683_783_378_361_98),
    (0.525_532_409_916_328_99, 0.313_706_645_877_887_29),
    (0.796_666_477_413_626_74, 0.222_381_034_453_374_47),
    (0.960_289_856_497_536_23, 0.101_228_536_290_376_26),
];

/// The nodes of the panels between `edges`, with their weights.
fn nodes_between(edges: &[f64]) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity(edges.len().saturating_sub(1) * 8);
    for panel in edges.windows(2) {
        let middle = 0.5 * (panel[0] + panel[1]);
        let half = 0.5 * (panel[1] - panel[0]);
        let left = GL8_HALF.iter().rev();
        nodes.extend(left.map(|&(x, w)| (middle - half * x, half * w)));
        nodes.extend(GL8_HALF.map(|(x, w)| (middle + half * x, half * w)));
    }
    nodes
}

/// A density along one axis.
type Density<'a> = Box<dyn FnMut(f64) -> f64 + 'a>;

/// The integral over one panel.
fn panel_integral(density: &mut Density<'_>, a: f64, b: f64) -> f64 {
    let middle = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    let mut sum = 0.0;
    for (x, w) in GL8_HALF {
        sum += w * (density(middle - half * x) + density(middle + half * x));
    }
    sum * half
}

/// Bisect the panels between `edges` until every density has the same integral over a panel and over its two halves.
fn adapted(
    edges: &[f64],
    densities: &mut [Density<'_>],
    tolerance: f64,
    max_depth: usize,
    max_panels: usize,
) -> Vec<f64> {
    let mut n_panels = edges.len() - 1;
    let mut out = Vec::with_capacity(edges.len() * 2);
    out.push(edges[0]);
    for panel in edges.windows(2) {
        let mut stack = vec![(panel[0], panel[1], 0)];
        while let Some((a, b, depth)) = stack.pop() {
            let middle = 0.5 * (a + b);
            let mut is_coarse = |density: &mut Density<'_>| {
                let whole = panel_integral(density, a, b);
                let halves =
                    panel_integral(density, a, middle) + panel_integral(density, middle, b);
                !whole.is_finite() || !halves.is_finite() || (whole - halves).abs() > tolerance
            };
            if depth < max_depth
                && n_panels < max_panels
                && (b - a) > 1e-13 * (1.0 + middle.abs())
                && densities.iter_mut().any(&mut is_coarse)
            {
                n_panels += 1;
                stack.push((middle, b, depth + 1));
                stack.push((a, middle, depth + 1));
            } else {
                out.push(b);
            }
        }
    }
    out
}

/// `edges` with the panels halved that `is_chosen`.
fn halved(edges: &[f64], mut is_chosen: impl FnMut(f64, f64) -> bool) -> Vec<f64> {
    let mut out = Vec::with_capacity(edges.len() * 2);
    out.push(edges[0]);
    for panel in edges.windows(2) {
        if is_chosen(panel[0], panel[1]) {
            out.push(0.5 * (panel[0] + panel[1]));
        }
        out.push(panel[1]);
    }
    out
}

/// Call `visit` with every point of the product of the quadratures along some axes, the last axis fastest, and with
/// its weight times `scale`. The point is written to the first elements of `x`.
fn for_each_node(
    axes: &[Vec<(f64, f64)>],
    x: &mut [f64],
    scale: f64,
    mut visit: impl FnMut(&[f64], f64) -> Result<(), String>,
) -> Result<(), String> {
    let n: usize = axes.iter().map(Vec::len).product();
    for index in 0..n {
        let mut stride = n;
        let mut weight = scale;
        for (axis, value) in axes.iter().zip(x.iter_mut()) {
            stride /= axis.len();
            let (at, w) = axis[index / stride % axis.len()];
            *value = at;
            weight *= w;
        }
        visit(x, weight)?;
    }
    Ok(())
}

/// Call `visit` with the parts of a density that are neither sums nor products.
fn for_each_leaf<'a>(pdf: &'a Pdf, visit: &mut dyn FnMut(&'a Pdf)) {
    match pdf {
        Pdf::Add(sum) => sum.pdfs.iter().for_each(|part| for_each_leaf(part, visit)),
        Pdf::Prod(product) => {
            for factor in &product.factors {
                for_each_leaf(&factor.pdf, visit);
            }
        }
        leaf => visit(leaf),
    }
}

/// The range that a fit can move the floating parameter `p` over from its value `nominal`: its bounds, but not beyond
/// 10 standard deviations of its constraint, or beyond its own magnitude where a bound is missing.
fn reachable_range(model: &ParametricModel, p: usize, nominal: f64) -> Option<(f64, f64)> {
    let (min, max) = model.bounds[p];
    if model.constant.contains(&p) || !nominal.is_finite() || min.is_nan() || max.is_nan() {
        return None;
    }
    let (lo, hi) = if let Some(c) = model.constraints.iter().find(|c| c.index == p) {
        let reach = |sigma: f64| match sigma.abs() {
            sigma if sigma.is_finite() && sigma > 0.0 => 10.0 * sigma,
            _ => f64::INFINITY,
        };
        let lo = min.max(nominal - reach(c.sigma_down));
        (lo, max.min(nominal + reach(c.sigma_up)))
    } else {
        const FAR: f64 = 1e12;
        let span = nominal.abs().max(1.0);
        let is_near = |distance: f64| distance <= FAR;
        let lo = if is_near(nominal - min) {
            min
        } else {
            min.max(nominal - span)
        };
        let hi = if is_near(max - nominal) {
            max
        } else {
            max.min(nominal + span)
        };
        (lo, hi)
    };
    (lo.is_finite() && hi.is_finite() && hi > lo + 1e-15).then_some((lo, hi))
}

/// The range over which a peak of at least the width `scale` can move.
struct Corridor {
    lo: f64,
    hi: f64,
    scale: f64,
}

/// What a mesh has to resolve along one axis.
#[derive(Default)]
struct Structure {
    /// Peaks, as (centre, width).
    features: Vec<(f64, f64)>,
    /// Points where a density is not smooth.
    breakpoints: Vec<f64>,
    corridors: Vec<Corridor>,
}

/// One peak while the parameters vary, each on its own.
struct Track {
    nominal: Option<f64>,
    lo: f64,
    hi: f64,
    /// The sums over the parameters of the largest shifts down and up.
    shift_down: f64,
    shift_up: f64,
    scale: f64,
}

impl Track {
    fn new(peak: Option<(f64, f64)>) -> Self {
        Track {
            nominal: peak.map(|(centre, _)| centre),
            lo: peak.map_or(f64::INFINITY, |(centre, _)| centre),
            hi: peak.map_or(f64::NEG_INFINITY, |(centre, _)| centre),
            shift_down: 0.0,
            shift_up: 0.0,
            scale: peak.map_or(f64::INFINITY, |(_, scale)| scale),
        }
    }
}

impl Structure {
    /// Deduplicate the peaks, but keep the narrowest and the widest of those with the same centre: the widths of a
    /// density conditional on another observable cover a wide range.
    fn merge_features(&mut self) {
        let features = &mut self.features;
        features.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
        let mut merged = Vec::with_capacity(features.len());
        let mut rest = &features[..];
        while let Some(&(centre, narrowest)) = rest.first() {
            let tolerance = 1e-9 * (1.0 + centre.abs());
            let is_same = |&&(other, _): &&(f64, f64)| (other - centre).abs() <= tolerance;
            let (same, others) = rest.split_at(rest.iter().take_while(is_same).count());
            let widest = same.iter().map(|f| f.1).fold(narrowest, f64::max);
            merged.push((centre, narrowest));
            if widest > 4.0 * narrowest {
                merged.push((centre, widest));
            }
            rest = others;
        }
        self.features = merged;
    }

    /// Add where the peaks of `leaf` along `axis` can go, and how narrow they can become, when the floating parameters
    /// move over their reachable ranges. `at` has the values of the other observables that the shape depends on.
    fn add_reachable(
        &mut self,
        model: &ParametricModel,
        leaf: &Pdf,
        axis: usize,
        at: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
    ) {
        const STEPS: usize = 8;
        let range = |p: usize| Some((p, reachable_range(model, p, params[p])?));
        let floating: Vec<_> = leaf.active_params().into_iter().filter_map(range).collect();
        if floating.is_empty() {
            return;
        }
        let (min, max) = domain[axis];
        let narrowest = |features: &[(f64, f64)]| {
            let scales = features.iter().map(|&(_, scale)| scale);
            scales.fold(f64::INFINITY, f64::min)
        };
        let nominal = leaf.features_at(axis, at, domain, params);
        let nominal_scale = narrowest(&nominal);
        let mut tracks: Vec<Track> = nominal.iter().map(|&f| Track::new(Some(f))).collect();
        if tracks.is_empty() {
            tracks.push(Track::new(None));
        }

        let mut varied = params.to_vec();
        for (p, (lo, hi)) in floating {
            let mut reach = vec![(f64::INFINITY, f64::NEG_INFINITY); tracks.len()];
            for step in 0..=STEPS {
                varied[p] = lo + step as f64 / STEPS as f64 * (hi - lo);
                let breakpoints = leaf.breakpoints_at(axis, at, domain, &varied);
                let inside = breakpoints.into_iter().filter(|&b| b > min && b < max);
                self.breakpoints.extend(inside);

                let features = leaf.features_at(axis, at, domain, &varied);
                // At the end of its range a parameter can take away the shape altogether, such as a width of 0.
                if nominal_scale.is_finite()
                    && narrowest(&features) < 1e-3 * nominal_scale
                    && !is_normalizable(leaf, at, domain, &varied)
                {
                    continue;
                }
                let are_same_peaks = features.len() == nominal.len();
                for (i, &(centre, scale)) in features.iter().enumerate() {
                    let i = if are_same_peaks { i } else { 0 };
                    reach[i] = (reach[i].0.min(centre), reach[i].1.max(centre));
                    tracks[i].scale = tracks[i].scale.min(scale);
                    tracks[i].nominal.get_or_insert(centre);
                }
            }
            varied[p] = params[p];
            for (track, (lo, hi)) in tracks.iter_mut().zip(reach) {
                if let (Some(nominal), true) = (track.nominal, lo <= hi) {
                    track.lo = track.lo.min(lo);
                    track.hi = track.hi.max(hi);
                    track.shift_down += (lo - nominal).min(0.0);
                    track.shift_up += (hi - nominal).max(0.0);
                }
            }
        }

        for track in tracks {
            let Some(nominal) = track.nominal else {
                continue;
            };
            let scale = track.scale;
            let lo = track.lo.min(nominal + track.shift_down);
            let hi = track.hi.max(nominal + track.shift_up);
            if hi < min - 6.0 * scale || lo > max + 6.0 * scale {
                continue;
            }
            if hi - lo > 0.25 * scale {
                let lo = (lo - 6.0 * scale).max(min);
                let hi = (hi + 6.0 * scale).min(max);
                if hi > lo {
                    self.corridors.push(Corridor { lo, hi, scale });
                    self.features.extend([(lo, scale), (hi, scale)]);
                }
            } else {
                self.features.push((0.5 * (lo + hi), scale));
            }
        }
    }

    /// `edges` with panels of `step` peak widths along the corridors.
    fn with_corridors(
        &self,
        mut edges: Vec<f64>,
        (lo, hi): (f64, f64),
        step: f64,
        max_panels: usize,
    ) -> Result<Vec<f64>, String> {
        if self.corridors.is_empty() {
            return Ok(edges);
        }
        let range = hi - lo;
        let mut narrowest = range;
        let mut n_panels = 0.0;
        for corridor in &self.corridors {
            let scale = corridor.scale.max(1e-12 * range);
            narrowest = narrowest.min(scale);
            let width = corridor.hi - corridor.lo;
            let n = (width / (step * scale).max(1e-12 * range)).ceil().max(1.0);
            n_panels += n;
            if n_panels > max_panels as f64 {
                return Err(format!(
                    "floating-shape corridor [{:.6}, {:.6}] (scale {scale:.3e}) requires {n_panels:.0} panels ({:.0} nodes), exceeding per-axis budget {max_panels}",
                    corridor.lo,
                    corridor.hi,
                    n_panels * 8.0
                ));
            }
            edges.extend((0..=n as usize).map(|k| corridor.lo + width * (k as f64 / n)));
        }
        edges.sort_by(f64::total_cmp);
        let tolerance = (1e-6 * narrowest)
            .min(1e-9 * range)
            .max(1e-14 * (1.0 + lo.abs().max(hi.abs())));
        let mut last = lo;
        edges.retain(|&edge| {
            let is_apart =
                edge > lo && edge < hi && edge - last >= tolerance && hi - edge >= tolerance;
            if is_apart {
                last = edge;
            }
            is_apart
        });
        edges.insert(0, lo);
        edges.push(hi);
        Ok(edges)
    }
}

/// Whether a density has a finite, positive integral.
fn is_normalizable(pdf: &Pdf, at: &[f64], domain: &[(f64, f64)], params: &[f64]) -> bool {
    pdf.integral_and_grad_at(at, domain, params, &mut [])
        .is_ok_and(|z| z.is_finite() && z > 0.0)
}

/// Parameters with one shape parameter moved within its reachable range, and the components that depend on it.
struct Variation {
    label: String,
    params: Vec<f64>,
    components: Vec<usize>,
}

/// Points over the reachable range of every floating shape parameter, where the mesh is checked too.
fn variations(
    model: &ParametricModel,
    channel: UnbinnedChannel,
    at: &[f64],
    params: &[f64],
) -> Vec<Variation> {
    let UnbinnedChannel {
        domain, components, ..
    } = channel;
    let active: Vec<Vec<usize>> = components.iter().map(|c| c.pdf.active_params()).collect();
    let mut out = Vec::new();
    for p in active.iter().flatten().copied().collect::<BTreeSet<_>>() {
        let nominal = params[p];
        let Some((lo, hi)) = reachable_range(model, p, nominal) else {
            continue;
        };
        let affected: Vec<usize> = (0..active.len())
            .filter(|&c| active[c].contains(&p))
            .collect();
        for fraction in [0.0, 0.23, 0.5, 0.77, 1.0] {
            let value = lo + fraction * (hi - lo);
            // At the end of the range the shape may not exist, such as one with a width of 0: go back a little.
            let nearer: &[f64] = match fraction {
                0.0 | 1.0 => &[0.9, 0.75, 0.5],
                _ => &[],
            };
            let nearer = nearer.iter().map(|part| nominal + part * (value - nominal));
            let variation = std::iter::once(value).chain(nearer).find_map(|value| {
                if (value - nominal).abs() <= 1e-12 * (1.0 + nominal.abs()) {
                    return None;
                }
                let mut params = params.to_vec();
                params[p] = value;
                let is_valid =
                    |&c: &usize| is_normalizable(&components[c].pdf, at, domain, &params);
                affected.iter().all(is_valid).then(|| Variation {
                    label: format!("{}={}", model.names[p], g(value, 6)),
                    params,
                    components: affected.clone(),
                })
            });
            out.extend(variation);
        }
    }
    out
}

/// The points that stand for the events of `data`, whose observables from number `n_dom` on are conditions: complete
/// points with these observables, and the share of the events each stands for. The order of the events does not matter
/// (`EXT-05`).
fn conditioning_points(
    data: &UnbinnedDataset,
    n_dom: usize,
) -> Result<Vec<(Vec<f64>, f64)>, String> {
    let n = data.num_events();
    if n == 0 {
        return Err("cannot build conditional Asimov dataset from empty empirical dataset".into());
    }
    let weight = |e: usize| data.weights.as_ref().map_or(1.0, |weights| weights[e]);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let mut conditions = data.columns[n_dom..].iter();
        conditions
            .find_map(|column| Some(column[a].total_cmp(&column[b])).filter(|o| o.is_ne()))
            .unwrap_or_else(|| weight(a).total_cmp(&weight(b)))
    });
    let total_weight = |events: &[usize], of: &str| -> Result<f64, String> {
        let total: f64 = events.iter().map(|&e| weight(e)).sum();
        if total.is_finite() && total > 0.0 {
            return Ok(total);
        }
        Err(format!(
            "{of} conditioning dataset has non-positive sum of weights"
        ))
    };
    let mut total = total_weight(&order, "empirical")?;

    const K: usize = MAX_CONDITIONING_EVENTS;
    let has_negative = order.iter().any(|&e| weight(e) < 0.0);
    let quantiles = (0..K).map(|q| (q as f64 + 0.5) / K as f64);
    let share: Box<dyn Fn(usize) -> f64> = if n > K && !has_negative {
        let mut sum = 0.0;
        let mut cumulative = Vec::with_capacity(n);
        for &e in &order {
            sum += weight(e);
            cumulative.push(sum);
        }
        let at = |q: f64| {
            cumulative
                .partition_point(|&sum| sum < q * total)
                .min(n - 1)
        };
        order = quantiles.map(|q| order[at(q)]).collect();
        Box::new(|_| 1.0 / K as f64)
    } else {
        if n > K {
            order = quantiles
                .map(|q| order[((q * n as f64) as usize).min(n - 1)])
                .collect();
            total = total_weight(&order, "selected quantile")?;
        }
        Box::new(move |e| weight(e) / total)
    };
    let point = |e: usize| {
        let columns = data.columns.iter().enumerate();
        let value = |(d, column): (usize, &Vec<f64>)| if d < n_dom { 0.0 } else { column[e] };
        (columns.map(value).collect(), share(e))
    };
    Ok(order.into_iter().map(point).collect())
}

/// How fine a mesh is before it is adapted to the densities.
struct Fineness {
    /// Equal panels over the whole range.
    uniform: usize,
    /// Width of the panels at a peak, and how far from it, in peak widths.
    step: f64,
    half_span: f64,
    /// Growth of the panels beyond that.
    growth: f64,
    max_panels: usize,
}

/// An integral over a mesh that should be 1.
struct Misfit {
    component: usize,
    /// The variation of the parameters, if it is not at the parameters of the data set.
    variation: Option<usize>,
    integral: f64,
    error: f64,
}

impl Misfit {
    fn new(component: usize, variation: Option<usize>, integral: f64) -> Option<Self> {
        let error = if integral.is_finite() {
            (integral - 1.0).abs()
        } else {
            f64::INFINITY
        };
        (error > CLOSURE_TOLERANCE).then_some(Misfit {
            component,
            variation,
            integral,
            error,
        })
    }
}

/// The data set on a mesh.
struct Mesh {
    columns: Vec<Vec<f64>>,
    weights: Vec<f64>,
    /// The component with the worst integral at the parameters of the data set.
    misfit: Option<Misfit>,
    /// The component and variation with the worst integral.
    varied_misfit: Option<Misfit>,
}

/// The densities of one unbinned channel, and what is needed to integrate them.
struct Quadrature<'a> {
    channel: UnbinnedChannel<'a>,
    params: &'a [f64],
    prepared: &'a PreparedUnbinned<'a>,
    axes: Vec<Structure>,
    variations: Vec<Variation>,
    /// Whether there are observables outside the domain.
    is_conditional: bool,
    /// Their values that the data set has, in complete points, and the share of the events with each.
    conditions: Vec<(Vec<f64>, f64)>,
    /// The first, middle and last of the conditions, where the mesh is adapted and checked.
    probes: Vec<Vec<f64>>,
}

impl<'a> Quadrature<'a> {
    fn new(
        model: &ParametricModel,
        channel: UnbinnedChannel<'a>,
        params: &'a [f64],
        prepared: &'a PreparedUnbinned<'a>,
    ) -> Result<Self, String> {
        let UnbinnedChannel { domain, data, .. } = channel;
        let (n_dom, n_obs) = (domain.len(), data.columns.len());
        let is_conditional = n_dom < n_obs;
        let conditions = if is_conditional {
            conditioning_points(data, n_dom)?
        } else {
            vec![(vec![0.0; n_obs], 1.0)]
        };
        let n = conditions.len();
        let probes: Vec<Vec<f64>> = if is_conditional {
            [0, n / 2, n - 1].map(|i| conditions[i].0.clone()).into()
        } else {
            vec![conditions[0].0.clone()]
        };

        // The width of a factor may depend on another observable: of the domain, or one of the conditions.
        let mut corners = vec![Vec::new()];
        if n_dom >= 2 {
            corners.push(domain.iter().map(|&(lo, _)| lo).collect());
            corners.push(domain.iter().map(|&(lo, hi)| 0.5 * (lo + hi)).collect());
            corners.push(domain.iter().map(|&(_, hi)| hi).collect());
        }
        let all: Vec<&Vec<f64>> = if is_conditional {
            conditions.iter().map(|(point, _)| point).collect()
        } else {
            corners.iter().collect()
        };
        let few = if is_conditional { &probes } else { &corners };
        let mut leaves = Vec::new();
        for component in channel.components {
            for_each_leaf(&component.pdf, &mut |leaf| leaves.push(leaf));
        }
        let structure_along = |axis: usize| {
            let mut structure = Structure::default();
            for leaf in leaves
                .iter()
                .filter(|leaf| leaf.observables().contains(&axis))
            {
                match leaf {
                    // The bins do not move with the parameters, and the densities are smooth in them.
                    Pdf::Hist(hist) => structure.breakpoints.extend(hist.breakpoints_at(axis)),
                    Pdf::ParametricShapeBin(bins) => {
                        structure.breakpoints.extend_from_slice(&bins.bin_edges);
                    }
                    leaf => {
                        for at in &all {
                            let features = leaf.features_at(axis, at, domain, params);
                            structure.features.extend(features);
                            let breakpoints = leaf.breakpoints_at(axis, at, domain, params);
                            structure.breakpoints.extend(breakpoints);
                        }
                        for at in few {
                            structure.add_reachable(model, leaf, axis, at, domain, params);
                        }
                    }
                }
            }
            if n_dom == 1 && !is_conditional {
                dedup_features(&mut structure.features);
            } else {
                structure.merge_features();
            }
            structure
        };
        let axes = (0..n_dom).map(structure_along).collect();
        let at: &[f64] = if is_conditional { &probes[1] } else { &[] };
        Ok(Quadrature {
            channel,
            params,
            prepared,
            axes,
            variations: variations(model, channel, at, params),
            is_conditional,
            conditions,
            probes,
        })
    }

    /// The densities of all components along the only axis, at every probe.
    fn component_densities(&self) -> Vec<Density<'_>> {
        let mut densities: Vec<Density<'_>> = Vec::new();
        for pdf in &self.prepared.pdfs {
            for probe in &self.probes {
                let mut x = probe.clone();
                let mut scratch = PreparedScratch::default();
                densities.push(Box::new(move |at| {
                    x[0] = at;
                    pdf.eval(&x, &mut scratch).unwrap_or(f64::NAN)
                }));
            }
        }
        densities
    }

    /// The densities that depend on the observable number `axis` alone.
    fn densities_along(&self, axis: usize) -> Vec<Density<'_>> {
        let (domain, params) = (self.channel.domain, self.params);
        let mut densities: Vec<Density<'_>> = Vec::new();
        let mut add = |leaf: &'a Pdf| {
            if leaf.observables() != [axis] {
                return;
            }
            let integral = leaf
                .has_constant_norm(domain.len())
                .then(|| leaf.integral(domain, params).ok())
                .flatten()
                .filter(|z| z.is_finite() && *z > 0.0);
            let mut x = vec![0.0; domain.len()];
            densities.push(Box::new(move |at| {
                x[axis] = at;
                match integral {
                    Some(integral) => leaf.eval_unnorm(&x, params) / integral,
                    None => leaf.eval_norm(&x, domain, params).unwrap_or(f64::NAN),
                }
            }));
        };
        for component in self.channel.components {
            for_each_leaf(&component.pdf, &mut add);
        }
        densities
    }

    /// The edges of the panels along every axis.
    fn edges(&self, fineness: &Fineness) -> Result<Vec<Vec<f64>>, String> {
        let edges_along = |(axis, structure): (usize, &Structure)| {
            let (lo, hi) = self.channel.domain[axis];
            let edges = graded_mesh_edges_params(
                lo,
                hi,
                fineness.uniform,
                &structure.features,
                &structure.breakpoints,
                fineness.step,
                fineness.half_span,
                fineness.growth,
            );
            let max_panels = fineness.max_panels;
            let edges = structure
                .with_corridors(edges, (lo, hi), fineness.step, max_panels)
                .map_err(|e| {
                    self.error(&format!("channel '{}' axis {axis} {e}", self.channel.name))
                })?;
            let (mut densities, depth, max_panels) =
                match (self.channel.domain.len(), self.is_conditional) {
                    (1, false) => (self.component_densities(), 30, max_panels),
                    (1, true) => {
                        let max_panels = max_panels.min(MAX_CONDITIONAL_PANELS);
                        (self.component_densities(), 24, max_panels)
                    }
                    (_, false) => (self.densities_along(axis), 20, max_panels),
                    (_, true) => return Ok(edges),
                };
            Ok(adapted(
                &edges,
                &mut densities,
                ADAPTIVE_TOLERANCE,
                depth,
                max_panels,
            ))
        };
        self.axes.iter().enumerate().map(edges_along).collect()
    }

    fn error(&self, text: &str) -> String {
        format!("generate_asimov_parametric_at: {text}")
    }

    fn first_edges(&self) -> Result<Vec<Vec<f64>>, String> {
        let fineness = |uniform, step, half_span, growth, max_panels| Fineness {
            uniform,
            step,
            half_span,
            growth,
            max_panels,
        };
        let n_dom = self.channel.domain.len();
        let edges = self.edges(&match (n_dom, self.is_conditional) {
            (1, false) => fineness(32, 0.5, 12.0, 1.4, MAX_NODES / 8),
            (1, true) => {
                let max_panels = MAX_CONDITIONAL_NODES / (8 * self.conditions.len());
                fineness(32, 0.5, 12.0, 1.4, max_panels.max(64))
            }
            (2, false) => fineness(12, 0.75, 10.0, 1.5, 512),
            (2, true) => fineness(10, 0.75, 10.0, 1.5, 512),
            (_, false) => fineness(4, 1.0, 8.0, 1.6, 64),
            (_, true) => fineness(4, 1.0, 8.0, 1.6, 512),
        });
        let is_final = match &edges {
            Ok(edges) => self.n_nodes(edges) <= MAX_NODES,
            Err(_) => false,
        };
        if n_dom == 1 || self.is_conditional || is_final {
            return edges;
        }
        // Once more with a coarser mesh; the integrals tell whether it still resolves every component.
        self.edges(&if n_dom == 2 {
            fineness(6, 1.25, 8.0, 1.7, 256)
        } else {
            fineness(3, 1.25, 8.0, 1.7, 32)
        })
    }

    /// Number of nodes of a mesh for one condition (saturating).
    fn n_nodes(&self, edges: &[Vec<f64>]) -> usize {
        let along = edges
            .iter()
            .map(|edges| (edges.len() - 1).saturating_mul(8));
        along.fold(1, usize::saturating_mul)
    }

    fn mesh(&self, edges: &[Vec<f64>]) -> Result<Mesh, String> {
        let n_nodes = self.n_nodes(edges).saturating_mul(self.conditions.len());
        let budget = if self.is_conditional {
            MAX_CONDITIONAL_NODES
        } else {
            MAX_NODES
        };
        if n_nodes > budget {
            let panels: Vec<usize> = edges.iter().map(|edges| edges.len() - 1).collect();
            return Err(self.error(&format!(
                "channel '{}' ({}D) requires {n_nodes} quadrature nodes ({panels:?} panels for {} condition(s)), exceeding node budget {budget}; cannot reach <= 1e-9 Asimov closure",
                self.channel.name,
                self.channel.domain.len(),
                self.conditions.len()
            )));
        }

        let axes: Vec<_> = edges.iter().map(|edges| nodes_between(edges)).collect();
        let mut columns = vec![Vec::with_capacity(n_nodes); self.conditions[0].0.len()];
        let mut weights = Vec::with_capacity(n_nodes);
        let mut integrals = vec![0.0; self.channel.components.len()];
        let mut scratch = PreparedScratch::default();
        for (point, share) in &self.conditions {
            for_each_node(&axes, &mut point.clone(), *share, |x, weight| {
                let mut density = 0.0;
                for (c, pdf) in self.prepared.pdfs.iter().enumerate() {
                    let value = pdf.eval(x, &mut scratch)?;
                    integrals[c] += weight * value;
                    let expected = self.prepared.yields[c];
                    if expected != 0.0 {
                        density += expected * value;
                    }
                }
                let weight = weight * density;
                if weight.is_finite() && weight > 0.0 {
                    for (column, value) in columns.iter_mut().zip(x) {
                        column.push(*value);
                    }
                    weights.push(weight);
                }
                Ok(())
            })?;
        }
        let misfits = integrals.iter().enumerate();
        Ok(Mesh {
            columns,
            weights,
            misfit: misfits
                .filter_map(|(c, &integral)| Misfit::new(c, None, integral))
                .max_by(|a, b| a.error.total_cmp(&b.error)),
            varied_misfit: self.varied_misfit(&axes)?,
        })
    }

    /// The worst integral over the variations of the shapes.
    fn varied_misfit(&self, axes: &[Vec<(f64, f64)>]) -> Result<Option<Misfit>, String> {
        let mut worst: Option<Misfit> = None;
        let mut scratch = PreparedScratch::default();
        for (v, variation) in self.variations.iter().enumerate() {
            for &c in &variation.components {
                let component = &self.channel.components[c];
                let pdf = component
                    .pdf
                    .prepare(self.channel.domain, &variation.params, false)
                    .map_err(|e| {
                        let label = &variation.label;
                        self.error(&format!(
                            "component '{}' failed at {label}: {e}",
                            component.name
                        ))
                    })?;
                let mut average = 0.0;
                let mut integrals = Vec::with_capacity(self.probes.len() + 1);
                for probe in &self.probes {
                    let mut integral = 0.0;
                    for_each_node(axes, &mut probe.clone(), 1.0, |x, weight| {
                        integral += weight * pdf.eval(x, &mut scratch)?;
                        Ok(())
                    })?;
                    average += integral / self.probes.len() as f64;
                    integrals.push(integral);
                }
                integrals.push(average);
                for integral in integrals {
                    let misfit = Misfit::new(c, Some(v), integral);
                    let least = worst.as_ref().map_or(0.0, |worst| worst.error);
                    worst = misfit.filter(|misfit| misfit.error > least).or(worst);
                }
            }
        }
        Ok(worst)
    }

    /// A finer mesh after `mesh` with these `edges` turned out too coarse; the same one if there is none within the
    /// budget.
    fn refined(&self, edges: &[Vec<f64>], mesh: &Mesh) -> Vec<Vec<f64>> {
        if self.channel.domain.len() == 1 {
            return vec![self.refined_axis(&edges[0], mesh.varied_misfit.as_ref())];
        }
        let n_halves = 1 << self.channel.domain.len();
        if self.n_nodes(edges).saturating_mul(n_halves) > MAX_NODES {
            return edges.to_vec();
        }
        edges
            .iter()
            .map(|edges| halved(edges, |_, _| true))
            .collect()
    }

    fn refined_axis(&self, edges: &[f64], misfit: Option<&Misfit>) -> Vec<f64> {
        let (depth, max_panels) = if self.is_conditional {
            let max_panels = MAX_CONDITIONAL_NODES / (8 * self.conditions.len());
            (32, max_panels.clamp(64, MAX_CONDITIONAL_PANELS))
        } else {
            (40, MAX_NODES / 8)
        };
        let failed = misfit.and_then(|misfit| {
            let params = &self.variations[misfit.variation?].params;
            Some((&self.channel.components[misfit.component].pdf, params))
        });
        let mut densities = self.component_densities();
        let mut start = edges.to_vec();
        if let Some((pdf, params)) = failed {
            let domain = self.channel.domain;
            let mut x = self.probes[self.probes.len() / 2].clone();
            densities.push(Box::new(move |at| {
                x[0] = at;
                pdf.eval_norm(&x, domain, params).unwrap_or(f64::NAN)
            }));
            // Parameter-dependent kinks (such as Crystal Ball transitions) require explicit panel edges.
            if !self.is_conditional {
                let kinks = pdf.breakpoints_at(0, &[], domain, params);
                start = with_edges(start, kinks, domain[0], max_panels);
            }
        }
        let has_new_edges = start.len() > edges.len();
        let refined = adapted(&start, &mut densities, 1e-12, depth, max_panels);
        if has_new_edges || refined.len() > start.len() {
            return refined;
        }

        // The densities look smooth on every panel, but their integrals are not good enough.
        let n_panels = edges.len() - 1;
        if self.is_conditional {
            let n_nodes = (start.len() - 1) * 2 * 8 * self.conditions.len();
            return halved(&start, |_, _| n_nodes <= MAX_CONDITIONAL_NODES);
        }
        let corridors = &self.axes[0].corridors;
        if failed.is_none() || corridors.is_empty() {
            return halved(&start, |_, _| n_panels * 2 <= max_panels);
        }
        let mut n_halved = 0;
        halved(&start, |a, b| {
            let is_chosen =
                n_panels + n_halved < max_panels && corridors.iter().any(|c| b > c.lo && a < c.hi);
            n_halved += usize::from(is_chosen);
            is_chosen
        })
    }

    /// The data set on the first mesh that integrates all densities to 1.
    fn data(&self) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
        let rounds = match (self.channel.domain.len(), self.is_conditional) {
            (1, false) => 12,
            (1, true) | (_, false) => 1,
            (_, true) => 0,
        };
        let mut edges = self.first_edges()?;
        let mut mesh = self.mesh(&edges)?;
        for _ in 0..rounds {
            if mesh.misfit.is_none() && mesh.varied_misfit.is_none() {
                break;
            }
            let refined = self.refined(&edges, &mesh);
            if refined == edges {
                break;
            }
            edges = refined;
            mesh = self.mesh(&edges)?;
        }
        let Some(misfit) = mesh.misfit.or(mesh.varied_misfit) else {
            return Ok((mesh.columns, mesh.weights));
        };
        let kind = if self.is_conditional {
            "conditional "
        } else {
            ""
        };
        let at = misfit.variation.map_or(String::new(), |v| {
            format!(" at floating shape point {}", self.variations[v].label)
        });
        Err(self.error(&format!(
            "{kind}Asimov quadrature closure check failed in channel '{}' for component '{}'{at} (|sum(w * f_c) - 1| = {:.3e} > {CLOSURE_TOLERANCE:.1e}, integral = {:.12})",
            self.channel.name, self.channel.components[misfit.component].name, misfit.error, misfit.integral
        )))
    }
}

/// `edges` and those of `more` that lie within the range, unless that makes too many panels.
fn with_edges(
    edges: Vec<f64>,
    more: Vec<f64>,
    (lo, hi): (f64, f64),
    max_panels: usize,
) -> Vec<f64> {
    if more.is_empty() {
        return edges;
    }
    let inside = more.into_iter().filter(|&x| x > lo && x < hi);
    let mut merged: Vec<f64> = edges.iter().copied().chain(inside).collect();
    merged.sort_by(f64::total_cmp);
    merged.dedup_by(|next, last| *next - *last <= (hi - lo) * 1e-12);
    if merged.len() - 1 <= max_panels {
        merged
    } else {
        edges
    }
}

/// The events of an Asimov data set for `channel`, by observable, and their weights. The values of the observables
/// outside the domain are those of its data.
pub(super) fn asimov_events(
    model: &ParametricModel,
    channel: UnbinnedChannel,
    params: &[f64],
) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    let prepared = PreparedUnbinned::new(channel, None, params, false)?;
    Quadrature::new(model, channel, params, &prepared)?.data()
}
