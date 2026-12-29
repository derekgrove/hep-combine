//! The posterior density of the POI on a grid: its normalization, quantiles, moments and credible intervals.

use rayon::prelude::*;

use super::prior::Prior;
use super::quadrature::{ln_integral, ln_sum_exp, nodes};
use super::{BayesianOptions, IntervalKind, PriorKind};
use crate::fit::{fit, FitResult};
use crate::model::Model;

/// Roughly where the likelihood is the largest for a POI in the range of its prior.
pub(super) struct Peak {
    /// All parameters there.
    pub point: Vec<f64>,
    pub poi: f64,
    /// The error of the POI, or a part of its range where there is none.
    pub sigma: f64,
    pub fit: Option<FitResult>,
}

impl Peak {
    pub fn find(model: &Model, (lo, hi): (f64, f64)) -> Self {
        let k = model.primary_poi();
        let mut model = model.clone();
        model.bounds[k] = (lo, hi);
        model.initial[k] = model.initial[k].clamp(lo, hi);
        let fit = fit(&model, &[], None, &crate::quiet).ok();
        let Some(fit) = fit.filter(|fit| fit.nll.is_finite()) else {
            return Peak {
                point: model.initial,
                poi: 0.5 * (lo + hi),
                sigma: (hi - lo) * 0.15,
                fit: None,
            };
        };
        let error = fit.error_of(&model.names[k]);
        let error = error.filter(|sigma| sigma.is_finite() && *sigma > 1e-6);
        let sigma = error.unwrap_or_else(|| {
            // For a best fit at a bound, mostly: a tenth of the range. If the likelihood falls by a factor of e within
            // a tenth of that, about a step of the grid, the distance over which it does.
            let rise = |distance: f64| {
                let mut point = fit.point.clone();
                point[k] += if point[k] + distance < hi {
                    distance
                } else {
                    -distance
                };
                model.nll(&point) - fit.nll
            };
            let mut width = 0.1 * (hi - lo);
            if rise(0.1 * width) > 1.0 {
                while width > 1e-9 * (hi - lo) && rise(width) > 1.0 {
                    width *= 0.5;
                }
            }
            width
        });
        Peak {
            point: fit.point.clone(),
            poi: fit.point[k].clamp(lo, hi),
            sigma,
            fit: Some(fit),
        }
    }

    /// Points for a posterior on the range of `prior`: some evenly over all of it, some within six errors of the peak,
    /// and more near the lower end for a prior that is steep there. If the peak is narrow, there are more at growing
    /// distances from it, for a smooth curve through them.
    pub fn grid(&self, prior: &Prior, points: usize) -> Vec<f64> {
        let (lo, hi) = prior.range;
        let evenly = |from: f64, to: f64, n: usize| {
            (0..=n).map(move |i| from + (to - from) * (i as f64 / n as f64))
        };
        let points = points.max(60);
        let below = (self.poi - 6.0 * self.sigma).max(lo);
        let above = (self.poi + 6.0 * self.sigma).min(hi);
        let mut grid: Vec<f64> = evenly(below, above, points - points / 2).collect();
        // Between two points that almost coincide, the slope of a huge likelihood would be that of its rounding errors.
        let nll = self.fit.as_ref().map_or(0.0, |fit| fit.nll.abs());
        let too_near = 1e-11 * nll * self.sigma;
        let is_new = |r: &f64| grid.iter().all(|other| (r - other).abs() >= too_near);
        let over_all: Vec<f64> = evenly(lo, hi, points / 2).filter(is_new).collect();
        grid.extend(over_all);
        if (hi - lo) / (points / 2) as f64 > 3.0 * self.sigma {
            let distances = (0..).map(|i| 6.0 * self.sigma * 1.5_f64.powi(i));
            for distance in distances.take_while(|distance| *distance < hi - lo) {
                let sides = [self.poi - distance, self.poi + distance];
                grid.extend(sides.into_iter().filter(|r| lo < *r && *r < hi));
            }
        }
        if matches!(prior.kind, PriorKind::Jeffreys | PriorKind::LogUniform) {
            if lo > 0.0 {
                grid.extend(evenly(0.0, (hi / lo).ln(), 96).map(|u| lo * u.exp()));
            } else {
                let width = (above - lo).max((hi - lo) * 0.05);
                grid.extend(evenly(0.0, 1.0, 16).map(|u| lo + width * u * u * u));
            }
        }
        grid.sort_by(f64::total_cmp);
        let resolution = 1e-12 * (hi - lo).max(1.0);
        grid.dedup_by(|a, b| (*a - *b).abs() <= resolution);
        let last = grid.len() - 1;
        (grid[0], grid[last]) = (lo, hi);
        grid
    }
}

/// A posterior density between the points of a grid.
struct Posterior<'a> {
    grid: &'a [f64],
    /// `ln` of the likelihood as a function of the POI.
    ln_likelihood: &'a (dyn Fn(f64) -> f64 + Sync),
    prior: &'a Prior<'a>,
    /// The relative error of the integral between two points of the grid.
    tolerance: f64,
    ln_evidence: f64,
    /// The probability below each point.
    cdf: Vec<f64>,
}

/// What a posterior says about the POI.
pub(super) struct Summary {
    pub lower: f64,
    pub upper: f64,
    pub mean: f64,
    pub median: f64,
    pub mode: f64,
    pub std: f64,
    pub ln_evidence: f64,
    pub density: Vec<f64>,
    pub cdf: Vec<f64>,
}

impl Posterior<'_> {
    /// Whether the integrals are over `ln r`. This takes up the prior `1/r`, which is too steep for a grid (`EXT-43.13`).
    fn is_in_ln_r(&self) -> bool {
        self.prior.kind == PriorKind::LogUniform
    }

    fn to_coordinate(&self, r: f64) -> f64 {
        if self.is_in_ln_r() {
            r.ln()
        } else {
            r
        }
    }

    /// The POI at a value of the integration variable, and `ln` of the density in that variable.
    fn at(&self, coordinate: f64) -> (f64, f64) {
        if self.is_in_ln_r() {
            let r = coordinate.exp();
            return (r, (self.ln_likelihood)(r));
        }
        let ln_prior = self.prior.ln(coordinate);
        let ln_density = if ln_prior.is_finite() {
            ln_prior + (self.ln_likelihood)(coordinate)
        } else {
            f64::NEG_INFINITY
        };
        (coordinate, ln_density)
    }

    /// `ln` of the integral of the density between two values of the integration variable.
    fn ln_integral(&self, from: f64, to: f64, tolerance: f64) -> f64 {
        ln_integral(&mut |x| self.at(x).1, (from, to), &[], tolerance, 32)
    }

    /// Normalize the density: set the evidence and the cumulative probabilities.
    fn normalize(&mut self) -> Result<(), String> {
        let of_cell = |cell: &[f64]| {
            let (from, to) = (self.to_coordinate(cell[0]), self.to_coordinate(cell[1]));
            self.ln_integral(from, to, self.tolerance)
        };
        let cells: Vec<f64> = self.grid.par_windows(2).map(of_cell).collect();
        self.ln_evidence = ln_sum_exp(cells.iter().copied());
        if !self.ln_evidence.is_finite() {
            return Err("bayesian: the posterior is zero everywhere on [r_min, r_max]".into());
        }
        let mut sum = 0.0;
        self.cdf = vec![0.0];
        for cell in cells {
            sum += (cell - self.ln_evidence).exp();
            self.cdf.push(sum);
        }
        for probability in &mut self.cdf {
            *probability = (*probability / sum).min(1.0);
        }
        Ok(())
    }

    /// The value of the POI with probability `q` below it.
    fn quantile(&self, q: f64) -> f64 {
        let last = self.grid.len() - 1;
        if q <= 0.0 {
            return self.grid[0];
        }
        if q >= 1.0 {
            return self.grid[last];
        }
        // (the first probability is 0 and the last one 1)
        let next = self.cdf.partition_point(|&probability| probability < q);
        let (a, b) = (self.grid[next - 1], self.grid[next]);
        let missing = q - self.cdf[next - 1];
        let in_cell = self.cdf[next] - self.cdf[next - 1];
        if in_cell <= 1e-15 || b - a <= 1e-14 {
            return 0.5 * (a + b);
        }

        // Newton's method, with bisection where it leaves the bracket. Each step integrates only what it moves over, as
        // precisely as the whole needs it.
        let start = self.to_coordinate(a);
        let (mut lo, mut hi) = (start, self.to_coordinate(b));
        let mut x = lo + (hi - lo) * missing / in_cell;
        let tolerance = self.tolerance;
        let mut excess = self.probability(start, x, tolerance) - missing;
        for _ in 0..60 {
            if excess > 0.0 {
                hi = x;
            } else {
                lo = x;
            }
            let density = (self.at(x).1 - self.ln_evidence).exp();
            let newton = Some(x - excess / density).filter(|x| lo <= *x && *x <= hi);
            let next = newton.unwrap_or(0.5 * (lo + hi));
            excess += self.probability(x, next, tolerance * in_cell / excess.abs());
            let step = (next - x).abs();
            x = next;
            if step <= 1e-10 * x.abs().max(1.0) {
                break;
            }
        }
        self.at(x).0.clamp(a, b)
    }

    /// The probability between two values of the integration variable, negative for `from > to`.
    fn probability(&self, from: f64, to: f64, tolerance: f64) -> f64 {
        let (lo, hi, sign) = if from <= to {
            (from, to, 1.0)
        } else {
            (to, from, -1.0)
        };
        sign * (self.ln_integral(lo, hi, tolerance) - self.ln_evidence).exp()
    }

    /// The mean and the standard deviation, from the distances to a value near the peak: the squares of large values
    /// would cancel all but for a few digits.
    fn moments(&self, near_peak: f64) -> (f64, f64) {
        let in_cell = |cell: &[f64]| {
            let (a, b) = (self.to_coordinate(cell[0]), self.to_coordinate(cell[1]));
            nodes(a, b).fold((0.0, 0.0), |(first, second), (x, weight, _)| {
                let (r, ln_density) = self.at(x);
                let probability = weight * (ln_density - self.ln_evidence).exp();
                let distance = r - near_peak;
                let first = first + distance * probability;
                (first, second + distance * distance * probability)
            })
        };
        let cells: Vec<(f64, f64)> = self.grid.par_windows(2).map(in_cell).collect();
        let first: f64 = cells.iter().map(|cell| cell.0).sum();
        let second: f64 = cells.iter().map(|cell| cell.1).sum();
        let variance = second - first * first;
        let std = if variance > 0.0 { variance.sqrt() } else { 0.0 };
        (near_peak + first, std)
    }
}

/// Summarize the posterior for a likelihood that is known at the points of `grid` (`at_grid`) and, by a function,
/// between them.
pub(super) fn summarize(
    grid: &[f64],
    at_grid: &[f64],
    ln_likelihood: &(dyn Fn(f64) -> f64 + Sync),
    prior: &Prior,
    opts: &BayesianOptions,
) -> Result<Summary, String> {
    let mut posterior = Posterior {
        grid,
        ln_likelihood,
        prior,
        tolerance: opts.tolerance.min(1e-8),
        ln_evidence: f64::NAN,
        cdf: Vec::new(),
    };
    posterior.normalize()?;
    let ln_evidence = posterior.ln_evidence;
    let density_at = |(&r, ln_likelihood): (&f64, &f64)| {
        let ln_density = prior.ln(r) + ln_likelihood - ln_evidence;
        ln_density.exp()
    };
    let density: Vec<f64> = grid.iter().zip(at_grid).map(density_at).collect();
    let highest = (1..grid.len()).fold(
        0,
        |best, i| if density[i] > density[best] { i } else { best },
    );
    let quantile = |q: f64| posterior.quantile(q);
    let (lower, upper) = credible_interval(opts.interval, opts.cl, opts.r_min, &quantile);
    let (mean, std) = posterior.moments(grid[highest]);
    Ok(Summary {
        lower,
        upper,
        mean,
        median: quantile(0.5),
        mode: grid[highest],
        std,
        ln_evidence,
        density,
        cdf: posterior.cdf,
    })
}

/// The credible interval of probability `cl`, from the quantiles of the posterior.
pub(super) fn credible_interval(
    kind: IntervalKind,
    cl: f64,
    r_min: f64,
    quantile: &dyn Fn(f64) -> f64,
) -> (f64, f64) {
    match kind {
        IntervalKind::UpperLimit => (r_min, quantile(cl)),
        IntervalKind::Central => {
            let tail = 0.5 * (1.0 - cl);
            (quantile(tail), quantile(1.0 - tail))
        }
        IntervalKind::ShortestHpd => shortest_interval(cl, quantile),
    }
}

/// The shortest interval of probability `cl`, which is the one of the highest density: the best of some probabilities
/// below it, improved by a golden-section search.
fn shortest_interval(cl: f64, quantile: &dyn Fn(f64) -> f64) -> (f64, f64) {
    const STEPS: usize = 200;
    let top = 1.0 - cl;
    let interval = |below: f64| (quantile(below), quantile((below + cl).min(1.0)));
    let width = |below: f64| {
        let (lower, upper) = interval(below);
        upper - lower
    };
    let step = |i: usize| top * (i as f64 / STEPS as f64);
    let widths: Vec<f64> = (0..=STEPS).map(|i| width(step(i))).collect();
    let best = (1..=STEPS).fold(0, |best, i| if widths[i] < widths[best] { i } else { best });

    let ratio = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut a, mut b) = (step(best.saturating_sub(1)), step((best + 1).min(STEPS)));
    let (mut c, mut d) = (b - ratio * (b - a), a + ratio * (b - a));
    let (mut width_c, mut width_d) = (width(c), width(d));
    for _ in 0..64 {
        if b - a <= 1e-13 {
            break;
        }
        if width_c <= width_d {
            (b, d, width_d) = (d, c, width_c);
            c = b - ratio * (b - a);
            width_c = width(c);
        } else {
            (a, c, width_c) = (c, d, width_d);
            d = a + ratio * (b - a);
            width_d = width(d);
        }
    }
    let candidates = [0.5 * (a + b), 0.0, top];
    let shortest = candidates
        .into_iter()
        .min_by(|x, y| width(*x).total_cmp(&width(*y)));
    interval(shortest.unwrap_or(0.0))
}
