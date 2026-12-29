//! Binned 1D PDFs matching RooFit / CMS Combine, and the bin arithmetic they share:
//! - [`HistPdf`] (`RooHistPdf`: piecewise-constant and interpolated templates)
//! - [`ParametricShapeBinPdf`] (`RooParametricShapeBinPdf`: exact per-bin integration on variable bin edges)
//! - [`ParametricHistPdf`] (`RooParametricHist` and relatives: differentiable per-bin yields)

use crate::fit::Rng;

use super::leaf::{domain_1d, Draws, LeafPdf};
use super::special::gauss_legendre_32;
use super::{
    add_scaled, normalized_value_and_grad, positive_norm, value_or_nan, zeros_if, ParamRef, Pdf,
};

// ============================================================================
// Bins, segments and bin probabilities
// ============================================================================

fn check_edge_count(owner: &str, edges: &[f64]) -> Result<(), String> {
    if edges.len() < 2 {
        return Err(format!("{owner} requires at least 2 bin edges"));
    }
    Ok(())
}

/// `what` names the edges in the error.
pub(super) fn check_increasing(what: &str, edges: &[f64]) -> Result<(), String> {
    for w in edges.windows(2) {
        if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
            return Err(format!(
                "{what} must be finite and strictly increasing, got {}..{}",
                w[0], w[1]
            ));
        }
    }
    Ok(())
}

/// The bin of the increasing `edges` that contains `x`, `None` outside or for a non-finite `x`.
/// The uppermost edge belongs to the last bin.
#[inline]
pub(super) fn find_bin(edges: &[f64], x: f64) -> Option<usize> {
    let last_bin = edges.len().checked_sub(2)?;
    if !x.is_finite() || x < edges[0] || x > edges[last_bin + 1] {
        return None;
    }
    let above = edges.partition_point(|&e| e <= x);
    Some(above.saturating_sub(1).min(last_bin))
}

/// `(bin, lo, hi)` of the part of every bin inside `[lo, hi]`, without empty parts.
pub(super) fn bins_within(
    edges: &[f64],
    lo: f64,
    hi: f64,
) -> impl Iterator<Item = (usize, f64, f64)> + '_ {
    edges.windows(2).enumerate().filter_map(move |(b, w)| {
        let (a, c) = (lo.max(w[0]), hi.min(w[1]));
        (c > a).then_some((b, a, c))
    })
}

/// Segments of the sampling domain, each drawn in proportion to its probability mass.
pub(super) struct WeightedSegments<S> {
    segments: Vec<S>,
    /// Mass up to and including each segment.
    cumulative: Vec<f64>,
}

impl<S> WeightedSegments<S> {
    /// Segments without mass are dropped; `no_mass` is the error when none is left.
    pub(super) fn new(
        weighted: impl IntoIterator<Item = (S, f64)>,
        no_mass: &str,
    ) -> Result<Self, String> {
        let mut segments = Vec::new();
        let mut cumulative = Vec::new();
        let mut total = 0.0_f64;
        for (segment, mass) in weighted {
            if mass > 0.0 {
                total += mass;
                segments.push(segment);
                cumulative.push(total);
            }
        }
        if total <= 0.0 {
            return Err(no_mass.into());
        }
        Ok(Self {
            segments,
            cumulative,
        })
    }

    pub(super) fn draw(&self, rng: &mut Rng) -> &S {
        let last = self.segments.len() - 1;
        let target = rng.uniform() * self.cumulative[last];
        let idx = self.cumulative.partition_point(|&c| c < target);
        &self.segments[idx.min(last)]
    }
}

impl WeightedSegments<(f64, f64)> {
    /// `n` draws of a density that is constant within each segment `(lo, hi)`.
    fn sample_uniform(&self, n: usize, rng: &mut Rng) -> Vec<f64> {
        (0..n)
            .map(|_| {
                let &(a, b) = self.draw(rng);
                a + rng.uniform() * (b - a)
            })
            .collect()
    }
}

/// Bin integrals divided by their sum, and with `want_grad` their gradients.
///
/// `integral(b, grad)` returns the integral over bin `b` and accumulates its gradient. The error
/// for a non-positive sum starts with `error`.
pub(super) fn normalized_bins(
    n_bins: usize,
    n_params: usize,
    want_grad: bool,
    error: &str,
    mut integral: impl FnMut(usize, &mut [f64]) -> Result<f64, String>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
    let mut probs = Vec::with_capacity(n_bins);
    let mut grads = Vec::with_capacity(if want_grad { n_bins } else { 0 });
    let mut total = 0.0_f64;
    let mut total_grad = zeros_if(want_grad, n_params);
    for b in 0..n_bins {
        let mut grad = zeros_if(want_grad, n_params);
        let bin_integral = integral(b, &mut grad)?;
        total += bin_integral;
        probs.push(bin_integral);
        if want_grad {
            add_scaled(&mut total_grad, 1.0, &grad);
            grads.push(grad);
        }
    }
    let inv_total = 1.0 / positive_norm(total, error)?;
    for prob in &mut probs {
        *prob *= inv_total;
    }
    for (grad, prob) in grads.iter_mut().zip(&probs) {
        for (d, d_total) in grad.iter_mut().zip(&total_grad) {
            *d = (*d - prob * d_total) * inv_total;
        }
    }
    Ok((probs, grads))
}

/// Peak features `(bin_center, bin_width)`: the local maxima of at least 10% of the highest
/// density, and with `narrow_bins` also the bins that high and narrower than 1/16 of the range.
pub(super) fn density_features(
    edges: &[f64],
    densities: &[f64],
    narrow_bins: bool,
) -> Vec<(f64, f64)> {
    let finite = densities.iter().copied().filter(|d| d.is_finite());
    let max_d = finite.fold(0.0_f64, f64::max);
    if max_d <= 0.0 {
        return Vec::new();
    }
    let n_bins = densities.len();
    let range = edges[n_bins] - edges[0];
    let mut features = Vec::new();
    for (b, &d) in densities.iter().enumerate() {
        let w = edges[b + 1] - edges[b];
        let is_local_peak =
            (b == 0 || d >= densities[b - 1]) && (b + 1 == n_bins || d >= densities[b + 1]);
        if d >= 0.1 * max_d && (is_local_peak || (narrow_bins && w < range / 16.0)) {
            features.push((0.5 * (edges[b] + edges[b + 1]), w));
        }
    }
    features
}

// ============================================================================
// HistPdf (RooHistPdf)
// ============================================================================

/// Interpolation mode for [`HistPdf`] (`RooHistPdf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistInterpolation {
    /// Order 0: piecewise-constant density $d_i = \text{content}_i / (e_{i+1} - e_i)$ within each bin.
    PiecewiseConstant,
    /// Order 1: continuous piecewise-linear interpolation between bin centers $(c_i, d_i)$,
    /// flat in $[e_0, c_0]$ and $[c_{B-1}, e_B]$.
    Linear,
    /// Order $k \ge 2$: RooFit `RooDataHist::interpolateDim` local Lagrange/Neville polynomial
    /// interpolation over neighboring bin centers with mirrored boundary ghost bins (`WS-11`).
    Polynomial(usize),
}

/// 1D histogram template PDF (`RooHistPdf`) with arbitrary variable bin edges and exact integration.
///
/// Supports 1D histograms with interpolation order 0 (piecewise-constant), 1 (piecewise-linear),
/// and higher-order polynomial interpolation `intOrder >= 2` (`WS-11`).
#[derive(Debug, Clone, PartialEq)]
pub struct HistPdf {
    pub obs_idx: usize,
    /// Strictly increasing bin edges (length $B + 1$).
    pub bin_edges: Vec<f64>,
    /// Non-negative bin contents (length $B$, matching `TH1` / `RooDataHist` counts per bin).
    pub bin_contents: Vec<f64>,
    pub interpolation: HistInterpolation,
}

/// Interval between two neighbouring interpolation knots, with the bin densities at its ends.
#[derive(Clone, Copy)]
struct KnotInterval {
    lo: f64,
    hi: f64,
    d_lo: f64,
    d_hi: f64,
}

impl KnotInterval {
    /// Linear interpolation between the ends.
    fn density(&self, x: f64) -> f64 {
        self.d_lo + ((x - self.lo) / (self.hi - self.lo)) * (self.d_hi - self.d_lo)
    }
}

impl HistPdf {
    pub fn validate(&self) -> Result<(), String> {
        check_edge_count("HistPdf", &self.bin_edges)?;
        if self.bin_contents.len() + 1 != self.bin_edges.len() {
            return Err(format!(
                "HistPdf bin_contents length ({}) must equal bin_edges.len() - 1 ({})",
                self.bin_contents.len(),
                self.bin_edges.len() - 1
            ));
        }
        check_increasing("HistPdf bin_edges", &self.bin_edges)?;
        for (i, &c) in self.bin_contents.iter().enumerate() {
            if !c.is_finite() || c < 0.0 {
                return Err(format!(
                    "HistPdf bin {i} content must be finite >= 0, got {c}"
                ));
            }
        }
        if let HistInterpolation::Polynomial(ord) = self.interpolation {
            if ord == 0 || ord > 16 {
                return Err(format!(
                    "HistPdf polynomial interpolation order must be in 1..=16, got {ord}"
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn bin_density(&self, i: usize) -> f64 {
        let w = self.bin_edges[i + 1] - self.bin_edges[i];
        self.bin_contents[i] / w
    }

    #[inline]
    fn bin_center(&self, i: usize) -> f64 {
        0.5 * (self.bin_edges[i] + self.bin_edges[i + 1])
    }

    /// Largest `i` with `bin_center(i) <= xv`, or `-1` if `xv < bin_center(0)`.
    #[inline]
    fn last_center_below(&self, xv: f64) -> isize {
        let above = self.bin_edges.partition_point(|&e| e <= xv);
        let bin = above.saturating_sub(1).min(self.bin_contents.len() - 1);
        if self.bin_center(bin) <= xv {
            bin as isize
        } else {
            bin as isize - 1
        }
    }

    /// Lookup stencil knot `(x_k, d_k)` for bin index `idx`, with RooFit-matching ghost bins
    /// for `idx < 0` and `idx >= nb`.
    #[inline]
    fn stencil_point(&self, idx: isize) -> (f64, f64) {
        let nb = self.bin_contents.len();
        if idx < 0 {
            let w0 = self.bin_edges[1] - self.bin_edges[0];
            (
                self.bin_edges[0] + (idx as f64 + 0.5) * w0,
                self.bin_density(0),
            )
        } else if idx >= nb as isize {
            let w_last = self.bin_edges[nb] - self.bin_edges[nb - 1];
            (
                self.bin_edges[nb] + ((idx - nb as isize) as f64 + 0.5) * w_last,
                self.bin_density(nb - 1),
            )
        } else {
            let u = idx as usize;
            (self.bin_center(u), self.bin_density(u))
        }
    }

    /// Evaluate RooFit `RooDataHist::interpolateDim` degree-`order` Neville polynomial at scalar `xv`.
    fn eval_polynomial_scalar(&self, xv: f64, order: usize) -> f64 {
        let nb = self.bin_contents.len();
        if nb == 1 {
            return self.bin_density(0);
        }
        let j = self.last_center_below(xv);
        let eff_order = order.min(16);
        let half_l = (eff_order / 2) as isize;
        let half_r = eff_order.div_ceil(2) as isize;
        let center = if eff_order.is_multiple_of(2) {
            j.clamp(0, nb as isize - 1)
        } else {
            j
        };
        let idx_lo = (center - half_l).max(-1);
        let idx_hi = (center + half_r).min(nb as isize);
        let m = (idx_hi - idx_lo + 1).max(1) as usize;
        let mut xs = [0.0_f64; 17];
        let mut p = [0.0_f64; 17];
        let n_pts = m.min(xs.len());
        for k in 0..n_pts {
            (xs[k], p[k]) = self.stencil_point(idx_lo + k as isize);
        }
        // Neville's table for exact degree-(n_pts - 1) polynomial evaluation.
        for level in 1..n_pts {
            for i in (level..n_pts).rev() {
                let denom = xs[i] - xs[i - level];
                if denom.abs() > 0.0 {
                    p[i] = ((xv - xs[i - level]) * p[i] - (xv - xs[i]) * p[i - 1]) / denom;
                }
            }
        }
        let val = p[n_pts - 1];
        if val.is_finite() {
            val.max(0.0)
        } else {
            0.0
        }
    }

    /// Evaluate unnormalized histogram density at scalar observable coordinate `xv`.
    pub fn eval_unnorm_scalar(&self, xv: f64) -> f64 {
        let nb = self.bin_contents.len();
        if nb == 0 || self.bin_edges.len() != nb + 1 {
            return 0.0;
        }
        if !xv.is_finite() || xv < self.bin_edges[0] || xv > self.bin_edges[nb] {
            return 0.0;
        }
        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                find_bin(&self.bin_edges, xv).map_or(0.0, |b| self.bin_density(b))
            }
            HistInterpolation::Linear => {
                let below = self.last_center_below(xv);
                if below < 0 {
                    return self.bin_density(0);
                }
                let i = below as usize;
                if i == nb - 1 {
                    return self.bin_density(i);
                }
                let (ci, cj) = (self.bin_center(i), self.bin_center(i + 1));
                let (di, dj) = (self.bin_density(i), self.bin_density(i + 1));
                let t = (xv - ci) / (cj - ci);
                di + t * (dj - di)
            }
            HistInterpolation::Polynomial(order) => self.eval_polynomial_scalar(xv, order),
        }
    }

    /// Evaluate unnormalized histogram density at `x`.
    pub fn eval_unnorm(&self, x: &[f64]) -> f64 {
        self.eval_unnorm_scalar(value_or_nan(x, self.obs_idx))
    }

    /// The parts inside `[lo, hi]` of the intervals between the bin centers (and out to the outer
    /// edges, where the density is flat in the `Linear` mode), as `(a, b, interval)`. `Linear` is
    /// linear on each, and `Polynomial` uses a single fixed stencil.
    fn knot_intervals_within(
        &self,
        lo: f64,
        hi: f64,
    ) -> impl Iterator<Item = (f64, f64, KnotInterval)> + '_ {
        let nb = self.bin_contents.len();
        (0..=nb).filter_map(move |k| {
            let interval = KnotInterval {
                lo: if k == 0 {
                    self.bin_edges[0]
                } else {
                    self.bin_center(k - 1)
                },
                hi: if k == nb {
                    self.bin_edges[nb]
                } else {
                    self.bin_center(k)
                },
                d_lo: self.bin_density(k.saturating_sub(1)),
                d_hi: self.bin_density(k.min(nb - 1)),
            };
            let (a, b) = (lo.max(interval.lo), hi.min(interval.hi));
            (b > a).then_some((a, b, interval))
        })
    }

    /// Exact integral over `domain[self.obs_idx]`.
    pub fn integral(&self, domain: &[(f64, f64)]) -> Result<f64, String> {
        self.validate()?;
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mut sum = 0.0_f64;
        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                for (i, a, b) in bins_within(&self.bin_edges, lo, hi) {
                    let (e0, e1) = (self.bin_edges[i], self.bin_edges[i + 1]);
                    sum += if a == e0 && b == e1 {
                        self.bin_contents[i]
                    } else {
                        self.bin_contents[i] * ((b - a) / (e1 - e0))
                    };
                }
            }
            HistInterpolation::Linear => {
                for (a, b, interval) in self.knot_intervals_within(lo, hi) {
                    sum += 0.5 * (interval.density(a) + interval.density(b)) * (b - a);
                }
            }
            HistInterpolation::Polynomial(order) => {
                for (a, b, _) in self.knot_intervals_within(lo, hi) {
                    // 32-pt Gauss-Legendre is exact to machine precision for any polynomial
                    // up to degree 63 on a fixed-stencil segment.
                    sum += gauss_legendre_32(a, b, |xv| self.eval_polynomial_scalar(xv, order));
                }
            }
        }
        Ok(sum)
    }

    /// Exact discontinuity / kink breakpoints (`bin_edges`, plus `bin_centers` for Linear/Polynomial).
    pub(crate) fn breakpoints_at(&self, obs_idx: usize) -> Vec<f64> {
        if self.obs_idx != obs_idx {
            return Vec::new();
        }
        let mut bps = self.bin_edges.clone();
        if self.interpolation != HistInterpolation::PiecewiseConstant {
            bps.extend((0..self.bin_contents.len()).map(|i| self.bin_center(i)));
        }
        bps
    }
}

impl LeafPdf for HistPdf {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }

    fn hints(&self, _cond_x: &[f64], _params: &[f64]) -> Vec<f64> {
        self.breakpoints_at(self.obs_idx)
    }

    fn features(
        &self,
        _cond_x: &[f64],
        _domain: &[(f64, f64)],
        _params: &[f64],
    ) -> Vec<(f64, f64)> {
        let n_bins = self.bin_contents.len();
        let densities: Vec<f64> = (0..n_bins).map(|i| self.bin_density(i)).collect();
        density_features(&self.bin_edges, &densities, true)
    }

    fn breakpoints(&self, _cond_x: &[f64], _domain: &[(f64, f64)], _params: &[f64]) -> Vec<f64> {
        self.breakpoints_at(self.obs_idx)
    }

    fn sample_1d(
        &self,
        _cond_x: &[f64],
        (lo, hi): (f64, f64),
        _params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Draws {
        self.validate()?;
        let no_mass = "HistPdf has zero probability mass on sampling domain";
        match self.interpolation {
            HistInterpolation::PiecewiseConstant => {
                let parts = bins_within(&self.bin_edges, lo, hi)
                    .map(|(i, a, b)| ((a, b), self.bin_density(i) * (b - a)));
                Ok(Some(
                    WeightedSegments::new(parts, no_mass)?.sample_uniform(n, rng),
                ))
            }
            HistInterpolation::Linear => {
                let parts = self.knot_intervals_within(lo, hi).map(|(a, b, interval)| {
                    let fa = interval.density(a).max(0.0);
                    let fb = interval.density(b).max(0.0);
                    ((a, b, fa, fb), 0.5 * (fa + fb) * (b - a))
                });
                let segments = WeightedSegments::new(parts, no_mass)?;
                let mut out = Vec::with_capacity(n);
                for _ in 0..n {
                    let &(a, b, fa, fb) = segments.draw(rng);
                    // Rationalized quadratic inverse CDF on linear segment (fa, fb)
                    let u = rng.uniform();
                    let disc = (fa * fa * (1.0 - u) + fb * fb * u).max(0.0).sqrt();
                    let denom = fa + disc;
                    let s = if denom > 0.0 {
                        (u * (fa + fb) / denom).clamp(0.0, 1.0)
                    } else {
                        u
                    };
                    out.push(a + s * (b - a));
                }
                Ok(Some(out))
            }
            HistInterpolation::Polynomial(order) => {
                // Piecewise-majorant rejection sampling over polynomial segments.
                let parts = self.knot_intervals_within(lo, hi).map(|(a, b, _)| {
                    let mut mx = 0.0_f64;
                    for k in 0..=16 {
                        let xv = a + (b - a) * (k as f64 / 16.0);
                        mx = mx.max(self.eval_polynomial_scalar(xv, order));
                    }
                    let cap = mx * 1.15;
                    ((a, b, cap), cap * (b - a))
                });
                let segments = WeightedSegments::new(parts, no_mass)?;
                let mut out = Vec::with_capacity(n);
                let max_iters = n.saturating_mul(200).max(50_000);
                let mut iters = 0usize;
                while out.len() < n {
                    iters += 1;
                    if iters > max_iters {
                        return Err(
                            "HistPdf polynomial rejection sampler exceeded iteration limit".into(),
                        );
                    }
                    let &(a, b, cap) = segments.draw(rng);
                    let xv = a + rng.uniform() * (b - a);
                    let fx = self.eval_polynomial_scalar(xv, order);
                    if rng.uniform() * cap <= fx {
                        out.push(xv);
                    }
                }
                Ok(Some(out))
            }
        }
    }
}

// ============================================================================
// ParametricShapeBinPdf (RooParametricShapeBinPdf)
// ============================================================================

/// Piecewise-constant binned wrapper around any 1D parametric [`Pdf`] (`RooParametricShapeBinPdf`),
/// computing exact per-bin integrals $I_b(\theta) = \int_{e_b}^{e_{b+1}} g(x;\theta)\,dx$, normalized
/// bin probabilities $p_b(\theta) = I_b / \sum_j I_j$, and their exact Jacobian $\partial p_b / \partial\theta$.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricShapeBinPdf {
    pub pdf: Box<Pdf>,
    /// Strictly increasing bin edges (length $B + 1$, arbitrary variable widths).
    pub bin_edges: Vec<f64>,
}

impl ParametricShapeBinPdf {
    /// Checks the bins and returns the observable.
    pub fn validate(&self) -> Result<usize, String> {
        check_edge_count("ParametricShapeBinPdf", &self.bin_edges)?;
        check_increasing("ParametricShapeBinPdf bin_edges", &self.bin_edges)?;
        let obs = self.pdf.observables();
        let [obs_idx] = *obs else {
            return Err(format!(
                "ParametricShapeBinPdf requires a 1D underlying PDF, got {} observables",
                obs.len()
            ));
        };
        Ok(obs_idx)
    }

    /// Compute normalized bin probabilities $p_b(\theta)$ and exact Jacobians $\partial p_b / \partial\theta$.
    pub fn bin_probs_and_grad(&self, params: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        self.pdf.bin_integrals_and_grad(&self.bin_edges, params)
    }

    /// Fallible piecewise-constant unnormalized bin density $I_b(\theta) / (e_{b+1} - e_b)$
    /// and its exact parameter gradient, propagating any inner integral error (PDF-15).
    pub fn try_eval_unnorm_and_grad(
        &self,
        x: &[f64],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let Some(b) = find_bin(&self.bin_edges, value_or_nan(x, oi)) else {
            return Ok(0.0);
        };
        let (e0, e1) = (self.bin_edges[b], self.bin_edges[b + 1]);
        let width = e1 - e0;
        let mut dom = vec![(0.0, 1.0); oi + 1];
        dom[oi] = (e0, e1);
        let mut g_bin = vec![0.0_f64; grad_out.len()];
        let ib = self.pdf.integral_and_grad_at(x, &dom, params, &mut g_bin)?;
        add_scaled(grad_out, 1.0 / width, &g_bin);
        Ok(ib / width)
    }

    /// Evaluate piecewise-constant unnormalized bin density $I_b(\theta) / (e_{b+1} - e_b)$
    /// and its exact parameter gradient (matching `RooParametricShapeBinPdf::evaluate()`).
    ///
    /// Returns `NaN` rather than silently returning `0.0` if the inner integral fails (use
    /// [`Self::try_eval_unnorm_and_grad`] or [`Self::eval_norm_and_grad`] to inspect the `Err`).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        self.try_eval_unnorm_and_grad(x, params, grad_out)
            .unwrap_or(f64::NAN)
    }

    /// Exact integral of [`ParametricShapeBinPdf::eval_unnorm_and_grad`] over `domain`.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let nb = self.bin_edges.len() - 1;
        let mut dom = vec![(0.0, 1.0); oi + 1];
        if lo <= self.bin_edges[0] && hi >= self.bin_edges[nb] {
            dom[oi] = (self.bin_edges[0], self.bin_edges[nb]);
            return self
                .pdf
                .integral_and_grad_at(cond_x, &dom, params, grad_out);
        }
        let mut total = 0.0_f64;
        let mut g_bin = vec![0.0_f64; grad_out.len()];
        for (b, a, c) in bins_within(&self.bin_edges, lo, hi) {
            let (e0, e1) = (self.bin_edges[b], self.bin_edges[b + 1]);
            let frac = (c - a) / (e1 - e0);
            dom[oi] = (e0, e1);
            g_bin.fill(0.0);
            total += frac
                * self
                    .pdf
                    .integral_and_grad_at(cond_x, &dom, params, &mut g_bin)?;
            add_scaled(grad_out, frac, &g_bin);
        }
        Ok(total)
    }

    /// Normalized evaluation on the full bin range: returns $p_b(\theta) / (e_{b+1} - e_b)$ and exact gradient.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let oi = self.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let Some(b) = find_bin(&self.bin_edges, value_or_nan(x, oi)) else {
            return Ok(0.0);
        };
        let nb = self.bin_edges.len() - 1;
        let full =
            (lo - self.bin_edges[0]).abs() <= 1e-12 && (hi - self.bin_edges[nb]).abs() <= 1e-12;
        if full {
            let (probs, grads) = self.bin_probs_and_grad(params)?;
            let width = self.bin_edges[b + 1] - self.bin_edges[b];
            add_scaled(grad_out, 1.0 / width, &grads[b]);
            return Ok(probs[b] / width);
        }
        // Subrange normalization fallback: eval_unnorm / integral(domain)
        normalized_value_and_grad(
            grad_out,
            "ParametricShapeBinPdf has non-positive integral",
            |g| self.try_eval_unnorm_and_grad(x, params, g),
            |g| self.integral_and_grad_at(x, domain, params, g),
        )
    }

    /// Exact sampling: draw bin $b$ from $p_b(\theta)$ and draw uniform $x \in [e_b, e_{b+1}]$.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let oi = self.validate()?;
        let (lo, hi) = domain_1d(domain, oi)?;
        let (probs, _) = self.bin_probs_and_grad(params)?;
        let parts = bins_within(&self.bin_edges, lo, hi).map(|(b, a, c)| {
            let width = self.bin_edges[b + 1] - self.bin_edges[b];
            ((a, c), probs[b] * ((c - a) / width))
        });
        let no_mass = "ParametricShapeBinPdf has zero probability mass on domain";
        let mut out = vec![vec![0.0; n]; domain.len()];
        out[oi] = WeightedSegments::new(parts, no_mass)?.sample_uniform(n, rng);
        Ok(out)
    }
}

// ============================================================================
// ParametricHistPdf (RooParametricHist / CMSHistFunc / CMSHistErrorPropagator / RooRealSumPdf)
// ============================================================================

/// Binned 1D histogram PDF with differentiable per-bin expected yields $Y_b(\theta)$
/// (`RooParametricHist`, `CMSHistFunc`, `CMSHistFuncWrapper`, `CMSHistErrorPropagator`,
/// and binned `RooRealSumPdf`).
///
/// For $x \in [e_b, e_{b+1})$, the unnormalized density is
/// $$g(x; \theta) = \frac{\max(Y_b(\theta), \text{min\_bin\_yield})}{e_{b+1} - e_b},$$
/// so the exact integral over bin $b$ is $\max(Y_b(\theta), \text{min\_bin\_yield})$ and the exact
/// normalized bin probability is $p_b(\theta) = \tilde{Y}_b(\theta) / \sum_j \tilde{Y}_j(\theta)$.
#[derive(Debug, Clone, PartialEq)]
pub struct ParametricHistPdf {
    pub obs_idx: usize,
    /// Strictly increasing bin edges (length $B + 1$).
    pub bin_edges: Vec<f64>,
    /// Per-bin expected yield (integral over bin $b$) parameter expressions (length $B$).
    pub bin_yields: Vec<ParamRef>,
    /// Per-bin lower floor applied to each bin yield (`>= 0.0`, e.g. `1e-9` for `CMSHistFunc`).
    pub min_bin_yield: f64,
}

impl ParametricHistPdf {
    pub fn validate(&self) -> Result<(), String> {
        check_edge_count("ParametricHistPdf", &self.bin_edges)?;
        if self.bin_yields.len() + 1 != self.bin_edges.len() {
            return Err(format!(
                "ParametricHistPdf bin_yields length ({}) must equal bin_edges.len() - 1 ({})",
                self.bin_yields.len(),
                self.bin_edges.len() - 1
            ));
        }
        check_increasing("ParametricHistPdf bin_edges", &self.bin_edges)?;
        if !self.min_bin_yield.is_finite() || self.min_bin_yield < 0.0 {
            return Err(format!(
                "ParametricHistPdf min_bin_yield must be finite >= 0, got {}",
                self.min_bin_yield
            ));
        }
        Ok(())
    }

    #[inline]
    fn eval_bin_yield_and_accum(
        &self,
        b: usize,
        x: &[f64],
        params: &[f64],
        scale: f64,
        grad_out: &mut [f64],
    ) -> f64 {
        let floor = self.min_bin_yield.max(0.0);
        let raw = self.bin_yields[b].eval_at(x, params);
        if !raw.is_finite() || raw <= floor {
            return floor * scale;
        }
        if scale != 0.0 {
            self.bin_yields[b].accum_grad_at(x, params, scale, grad_out);
        }
        raw * scale
    }

    #[inline]
    fn edges_match(&self, edges: &[f64]) -> bool {
        self.bin_edges.len() == edges.len()
            && self
                .bin_edges
                .iter()
                .zip(edges)
                .all(|(&a, &b)| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs())))
    }

    /// Evaluate unnormalized bin density $\tilde{Y}_b(\theta) / (e_{b+1} - e_b)$ and exact gradient.
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let nb = self.bin_yields.len();
        if nb == 0 || self.bin_edges.len() != nb + 1 {
            return 0.0;
        }
        let Some(b) = find_bin(&self.bin_edges, value_or_nan(x, self.obs_idx)) else {
            return 0.0;
        };
        let width = self.bin_edges[b + 1] - self.bin_edges[b];
        if width <= 0.0 || !width.is_finite() {
            return 0.0;
        }
        self.eval_bin_yield_and_accum(b, x, params, 1.0 / width, grad_out)
    }

    /// Exact integral of [`Self::eval_unnorm_and_grad`] over `domain[self.obs_idx]` and gradient.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mut total = 0.0_f64;
        for (b, a, c) in bins_within(&self.bin_edges, lo, hi) {
            // Exactly 1 for a bin that is not cut.
            let frac = (c - a) / (self.bin_edges[b + 1] - self.bin_edges[b]);
            total += self.eval_bin_yield_and_accum(b, cond_x, params, frac, grad_out);
        }
        Ok(total)
    }

    /// Exact normalized bin probabilities $p_b(\theta) = \tilde{Y}_b / \sum_j \tilde{Y}_j$ and
    /// their exact Jacobians $\partial p_b / \partial\theta$ on `self.bin_edges`.
    pub fn bin_probs_and_grad(&self, params: &[f64]) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        normalized_bins(
            self.bin_yields.len(),
            params.len(),
            true,
            "ParametricHistPdf total yield must be > 0, got",
            |b, grad| Ok(self.eval_bin_yield_and_accum(b, &[], params, 1.0, grad)),
        )
    }

    /// Exact normalized bin probabilities and Jacobians over arbitrary target `edges` (fast $O(B)$
    /// path when `edges` matches `self.bin_edges`).
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        if self.edges_match(edges) {
            return self.bin_probs_and_grad(params);
        }
        let mut dom = vec![(0.0, 1.0); self.obs_idx + 1];
        normalized_bins(
            edges.len().saturating_sub(1),
            params.len(),
            true,
            "ParametricHistPdf total integral over target edges must be > 0, got",
            |b, grad| {
                dom[self.obs_idx] = (edges[b], edges[b + 1]);
                self.integral_and_grad_at(&[], &dom, params, grad)
            },
        )
    }

    /// Normalized density evaluation and exact parameter gradient.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        normalized_value_and_grad(
            grad_out,
            "ParametricHistPdf has non-positive normalization integral",
            |g| Ok(self.eval_unnorm_and_grad(x, params, g)),
            |g| self.integral_and_grad_at(x, domain, params, g),
        )
    }

    /// Exact sampling on `domain[self.obs_idx]`: draw bin $b$ proportional to overlap yield, then
    /// uniform within `[a, c]`.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let range = domain_1d(domain, self.obs_idx)?;
        let mut out = vec![vec![0.0; n]; domain.len()];
        if let Some(draws) = self.sample_1d(&[], range, params, n, rng)? {
            out[self.obs_idx] = draws;
        }
        Ok(out)
    }
}

impl LeafPdf for ParametricHistPdf {
    fn obs_idx(&self) -> usize {
        self.obs_idx
    }

    fn hints(&self, _cond_x: &[f64], _params: &[f64]) -> Vec<f64> {
        self.bin_edges.clone()
    }

    fn features(&self, cond_x: &[f64], _domain: &[(f64, f64)], params: &[f64]) -> Vec<(f64, f64)> {
        let densities: Vec<f64> = (0..self.bin_yields.len())
            .map(|b| {
                let w = self.bin_edges[b + 1] - self.bin_edges[b];
                let yb = self.eval_bin_yield_and_accum(b, cond_x, params, 1.0, &mut []);
                if w > 0.0 {
                    yb / w
                } else {
                    0.0
                }
            })
            .collect();
        density_features(&self.bin_edges, &densities, true)
    }

    fn breakpoints(&self, _cond_x: &[f64], _domain: &[(f64, f64)], _params: &[f64]) -> Vec<f64> {
        self.bin_edges.clone()
    }

    fn sample_1d(
        &self,
        cond_x: &[f64],
        (lo, hi): (f64, f64),
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Draws {
        self.validate()?;
        let parts = bins_within(&self.bin_edges, lo, hi).map(|(b, a, c)| {
            let width = self.bin_edges[b + 1] - self.bin_edges[b];
            let yb = self.eval_bin_yield_and_accum(b, cond_x, params, 1.0, &mut []);
            ((a, c), yb * ((c - a) / width))
        });
        let no_mass = "ParametricHistPdf has zero probability mass on domain";
        Ok(Some(
            WeightedSegments::new(parts, no_mass)?.sample_uniform(n, rng),
        ))
    }
}
