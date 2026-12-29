//! [`FastVerticalInterpHist2DPdf`]: vertically morphed 2D histogram templates (CMS Combine
//! `FastVerticalInterpHistPdf2D` / `FastVerticalInterpHistPdf2D2`).

use std::ops::Range;

use super::binned::{
    bins_within, check_increasing, density_features, find_bin, normalized_bins, WeightedSegments,
};
use super::leaf::domain_1d;
use super::special::smooth_step_and_theta_deriv;
use super::{normalized_value_and_grad, value_or_nan, ParamRef};
use crate::fit::Rng;

/// 2D binned vertically-morphed histogram PDF matching CMS Combine
/// `FastVerticalInterpHistPdf2D` and `FastVerticalInterpHistPdf2D2`.
///
/// Bins are flattened in Combine's `FastHisto2D` row-major order `idx = ix * ny + iy`
/// (`ix in 0..nx`, `iy in 0..ny`), where `nx = x_edges.len() - 1` and `ny = y_edges.len() - 1`.
///
/// - `smooth_algo >= 0`: additive smooth-quadratic/linear morphing with floor `min_bin_density`
///   (default `1e-9`, matching `FastTemplate::CropUnderflows`).
/// - `smooth_algo < 0`: log-additive (multiplicative) smooth-quadratic/linear morphing.
/// - `conditional == false`: normalized jointly over `(x, y)` ($\sum_{ix,iy} p_{ix,iy}\,\Delta x_{ix}\Delta y_{iy} = 1$).
/// - `conditional == true`: normalized along `y` separately for each `x` bin ($\sum_{iy} p_{ix,iy}\,\Delta y_{iy} = 1$).
#[derive(Debug, Clone, PartialEq)]
pub struct FastVerticalInterpHist2DPdf {
    pub obs_x: usize,
    pub obs_y: usize,
    /// Strictly increasing X bin edges (`len == nx + 1`).
    pub x_edges: Vec<f64>,
    /// Strictly increasing Y bin edges (`len == ny + 1`).
    pub y_edges: Vec<f64>,
    /// Normalized nominal 2D bin densities (`len == nx * ny`, `idx = ix * ny + iy`).
    pub nominal: Vec<f64>,
    /// Morphing nuisance parameters $\theta_0, \dots, \theta_{M-1}$.
    pub morph_params: Vec<ParamRef>,
    /// Per-nuisance `(d_hi - d_lo)` arrays (`morph_diffs[m][idx]`).
    pub morph_diffs: Vec<Vec<f64>>,
    /// Per-nuisance `(d_hi + d_lo)` arrays (`morph_sums[m][idx]`).
    pub morph_sums: Vec<Vec<f64>>,
    /// Smooth transition half-width (`_smoothRegion`, default `1.0`).
    pub smooth_region: f64,
    /// Interpolation mode (`>= 0` additive, `< 0` multiplicative / log; default `1`).
    pub smooth_algo: i32,
    /// If `true`, normalize along `y` independently for each `x` bin ($p(y \mid x)$).
    pub conditional: bool,
    /// Lower crop floor for additive morphing (default `1e-9`, matching `CropUnderflows`).
    pub min_bin_density: f64,
}

#[inline]
fn width(edges: &[f64], bin: usize) -> f64 {
    edges[bin + 1] - edges[bin]
}

/// Ranges of `x` bins that are normalized together: each bin by itself, or all of them.
fn normalization_blocks(conditional: bool, nx: usize) -> impl Iterator<Item = Range<usize>> {
    let rows = if conditional { 1 } else { nx };
    (0..nx)
        .step_by(rows.max(1))
        .map(move |first| first..first + rows)
}

impl FastVerticalInterpHist2DPdf {
    /// Normalize a 2D density grid in place over `(x, y)` (when `!conditional`) or over `y`
    /// independently for each `x` slice (when `conditional`).
    fn normalize_density_grid(
        vals: &mut [f64],
        x_edges: &[f64],
        y_edges: &[f64],
        conditional: bool,
    ) -> Result<(), String> {
        let nx = x_edges.len().saturating_sub(1);
        let ny = y_edges.len().saturating_sub(1);
        if vals.len() != nx.saturating_mul(ny) {
            return Err(format!(
                "FastVerticalInterpHist2DPdf template length ({}) != nx*ny ({nx}*{ny})",
                vals.len()
            ));
        }
        if let Some(i) = vals.iter().position(|v| !v.is_finite()) {
            return Err(format!(
                "FastVerticalInterpHist2DPdf template bin {i} is non-finite: {}",
                vals[i]
            ));
        }
        for rows in normalization_blocks(conditional, nx) {
            let mut total = 0.0_f64;
            for ix in rows.clone() {
                let dx = if conditional { 1.0 } else { width(x_edges, ix) };
                for iy in 0..ny {
                    total += vals[ix * ny + iy].max(0.0) * dx * width(y_edges, iy);
                }
            }
            if total > 0.0 && total.is_finite() {
                let inv = 1.0 / total;
                for v in &mut vals[rows.start * ny..rows.end * ny] {
                    *v = v.max(0.0) * inv;
                }
            } else if !conditional {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf template has non-positive integral {total}"
                ));
            }
        }
        Ok(())
    }

    /// Construct from raw 2D bin **counts** (converting each bin count $w_{ix,iy}$ into bin
    /// density $w_{ix,iy} / (\Delta x_{ix}\Delta y_{iy})$ before normalizing and computing morph
    /// differences), matching `RooDataHist` / `RooHistPdf` inputs to `FastVerticalInterpHistPdf2D`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_counts(
        obs_x: usize,
        obs_y: usize,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        nominal_counts: &[f64],
        morph_params: Vec<ParamRef>,
        morph_up_down_counts: &[(Vec<f64>, Vec<f64>)],
        smooth_region: f64,
        smooth_algo: i32,
        conditional: bool,
    ) -> Result<Self, String> {
        Self::validate_axes(&x_edges, &y_edges)?;
        let nx = x_edges.len() - 1;
        let ny = y_edges.len() - 1;
        let to_densities = |counts: &[f64]| -> Result<Vec<f64>, String> {
            if counts.len() != nx * ny {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf counts length ({}) != nx*ny ({})",
                    counts.len(),
                    nx * ny
                ));
            }
            let density = |(bin, count): (usize, &f64)| {
                count / (width(&x_edges, bin / ny) * width(&y_edges, bin % ny))
            };
            Ok(counts.iter().enumerate().map(density).collect())
        };
        let nominal = to_densities(nominal_counts)?;
        let morphs = morph_up_down_counts
            .iter()
            .map(|(up, dn)| Ok((to_densities(up)?, to_densities(dn)?)))
            .collect::<Result<Vec<_>, String>>()?;
        Self::from_densities(
            obs_x,
            obs_y,
            x_edges,
            y_edges,
            nominal,
            morph_params,
            morphs,
            smooth_region,
            smooth_algo,
            conditional,
        )
    }

    /// Construct from 2D bin **densities** (normalizing nominal and each `(up, down)` pair and
    /// precomputing Combine's `diff` and `sum` morph templates).
    #[allow(clippy::too_many_arguments)]
    pub fn from_densities(
        obs_x: usize,
        obs_y: usize,
        x_edges: Vec<f64>,
        y_edges: Vec<f64>,
        mut nominal: Vec<f64>,
        morph_params: Vec<ParamRef>,
        morph_up_down: Vec<(Vec<f64>, Vec<f64>)>,
        smooth_region: f64,
        smooth_algo: i32,
        conditional: bool,
    ) -> Result<Self, String> {
        Self::validate_axes(&x_edges, &y_edges)?;
        if morph_params.len() != morph_up_down.len() {
            return Err(format!(
                "FastVerticalInterpHist2DPdf morph_params length ({}) != morph_up_down length ({})",
                morph_params.len(),
                morph_up_down.len()
            ));
        }
        let normalize =
            |grid: &mut [f64]| Self::normalize_density_grid(grid, &x_edges, &y_edges, conditional);
        normalize(&mut nominal)?;

        // Shift of a bin with respect to the nominal one, of its logarithm for `smooth_algo < 0`.
        let shift = |varied: f64, nominal: f64| {
            if smooth_algo >= 0 {
                varied - nominal
            } else if varied > 0.0 && nominal > 0.0 {
                (varied / nominal).ln()
            } else {
                0.0
            }
        };
        let mut morph_diffs = Vec::with_capacity(morph_up_down.len());
        let mut morph_sums = Vec::with_capacity(morph_up_down.len());
        for (mut up, mut dn) in morph_up_down {
            normalize(&mut up)?;
            normalize(&mut dn)?;
            let shifts = up.iter().zip(&dn).zip(&nominal);
            let (diff, sum) = shifts
                .map(|((&up, &dn), &nominal)| {
                    let (d_hi, d_lo) = (shift(up, nominal), shift(dn, nominal));
                    (d_hi - d_lo, d_hi + d_lo)
                })
                .unzip();
            morph_diffs.push(diff);
            morph_sums.push(sum);
        }

        let pdf = Self {
            obs_x,
            obs_y,
            x_edges,
            y_edges,
            nominal,
            morph_params,
            morph_diffs,
            morph_sums,
            smooth_region,
            smooth_algo,
            conditional,
            min_bin_density: 1e-9,
        };
        pdf.validate()?;
        Ok(pdf)
    }

    fn validate_axes(x_edges: &[f64], y_edges: &[f64]) -> Result<(), String> {
        if x_edges.len() < 2 || y_edges.len() < 2 {
            return Err(
                "FastVerticalInterpHist2DPdf requires at least 2 x_edges and 2 y_edges".into(),
            );
        }
        check_increasing("FastVerticalInterpHist2DPdf x_edges", x_edges)?;
        check_increasing("FastVerticalInterpHist2DPdf y_edges", y_edges)
    }

    /// Validate structural invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.obs_x == self.obs_y {
            return Err(format!(
                "FastVerticalInterpHist2DPdf obs_x and obs_y must be distinct (both {})",
                self.obs_x
            ));
        }
        Self::validate_axes(&self.x_edges, &self.y_edges)?;
        let n_bins = self
            .nx()
            .checked_mul(self.ny())
            .ok_or_else(|| "FastVerticalInterpHist2DPdf bin count overflow".to_string())?;
        if self.nominal.len() != n_bins {
            return Err(format!(
                "FastVerticalInterpHist2DPdf nominal length ({}) != nx*ny ({n_bins})",
                self.nominal.len()
            ));
        }
        let m = self.morph_params.len();
        if self.morph_diffs.len() != m || self.morph_sums.len() != m {
            return Err(format!(
                "FastVerticalInterpHist2DPdf morph array count mismatch (params={m}, diffs={}, sums={})",
                self.morph_diffs.len(),
                self.morph_sums.len()
            ));
        }
        for (k, (diffs, sums)) in self.morph_diffs.iter().zip(&self.morph_sums).enumerate() {
            if diffs.len() != n_bins || sums.len() != n_bins {
                return Err(format!(
                    "FastVerticalInterpHist2DPdf morph {k} bin length mismatch (expected {n_bins})"
                ));
            }
        }
        if !self.smooth_region.is_finite() {
            return Err(format!(
                "FastVerticalInterpHist2DPdf smooth_region must be finite, got {}",
                self.smooth_region
            ));
        }
        if !self.min_bin_density.is_finite() || self.min_bin_density < 0.0 {
            return Err(format!(
                "FastVerticalInterpHist2DPdf min_bin_density must be finite >= 0, got {}",
                self.min_bin_density
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn nx(&self) -> usize {
        self.x_edges.len().saturating_sub(1)
    }

    #[inline]
    pub fn ny(&self) -> usize {
        self.y_edges.len().saturating_sub(1)
    }

    /// `(ix, iy)` of the bin containing the event `x`, if any.
    #[inline]
    pub(crate) fn find_bin(&self, x: &[f64]) -> Option<(usize, usize)> {
        Some((
            find_bin(&self.x_edges, value_or_nan(x, self.obs_x))?,
            find_bin(&self.y_edges, value_or_nan(x, self.obs_y))?,
        ))
    }

    /// `(0.5 * th, h(th/s), 0.5 * d(th * h(th/s))/dth)` for one morph nuisance value.
    #[inline]
    fn morph_factor(&self, theta: f64) -> (f64, f64, f64) {
        let (h, d_th_h) = smooth_step_and_theta_deriv(theta, self.smooth_region);
        (0.5 * theta, h, d_th_h)
    }

    /// Bin `bin_idx` morphed from `nominal` (the nominal bin value or its logarithm).
    #[inline]
    pub(crate) fn morphed_bin(
        &self,
        nominal: f64,
        bin_idx: usize,
        factors: &[(f64, f64, f64)],
    ) -> f64 {
        let mut v = nominal;
        for (k, &(half_th, h, _)) in factors.iter().enumerate() {
            v += half_th * (self.morph_diffs[k][bin_idx] + h * self.morph_sums[k][bin_idx]);
        }
        v
    }

    /// Derivative of [`Self::morphed_bin`] with respect to nuisance `k`.
    #[inline]
    pub(crate) fn dbin_dtheta(
        &self,
        k: usize,
        bin_idx: usize,
        (_, _, d_th_h): (f64, f64, f64),
    ) -> f64 {
        0.5 * (self.morph_diffs[k][bin_idx] + d_th_h * self.morph_sums[k][bin_idx])
    }

    #[inline]
    pub(crate) fn eval_morph_factors(&self, x: &[f64], params: &[f64]) -> Vec<(f64, f64, f64)> {
        self.morph_params
            .iter()
            .map(|p| self.morph_factor(p.eval_at(x, params)))
            .collect()
    }

    /// Evaluate unnormalized morphed bin value `u_b(theta)` and accumulate
    /// `adjoint * grad_theta u_b(theta)` into `grad_out`.
    #[inline]
    pub(crate) fn eval_bin_unnorm_and_accum(
        &self,
        bin_idx: usize,
        x: &[f64],
        params: &[f64],
        factors: &[(f64, f64, f64)],
        adjoint: f64,
        grad_out: &mut [f64],
    ) -> f64 {
        let n0 = self.nominal[bin_idx];
        // `adjoint` with respect to the morphed bin (or its logarithm); zero where the value
        // does not react to the nuisances.
        let (val, adjoint) = if self.smooth_algo < 0 {
            let log_n0 = if n0 > 0.0 { n0.ln() } else { -999.0 };
            let log_v = self.morphed_bin(log_n0, bin_idx, factors);
            let val = if log_v < -745.0 {
                0.0
            } else {
                log_v.min(700.0).exp()
            };
            let differentiable = val > 0.0 && val.is_finite();
            (val, if differentiable { adjoint * val } else { 0.0 })
        } else {
            let raw = self.morphed_bin(n0, bin_idx, factors);
            let floor = self.min_bin_density;
            let val = if raw.is_finite() {
                raw.max(floor)
            } else {
                floor
            };
            let above_floor = raw.is_finite() && raw > floor;
            (val, if above_floor { adjoint } else { 0.0 })
        };
        if !grad_out.is_empty() && adjoint != 0.0 {
            for (k, &factor) in factors.iter().enumerate() {
                let deriv = self.dbin_dtheta(k, bin_idx, factor);
                if deriv != 0.0 && deriv.is_finite() {
                    self.morph_params[k].accum_grad_at(x, params, adjoint * deriv, grad_out);
                }
            }
        }
        val
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let Some((ix, iy)) = self.find_bin(x) else {
            return 0.0;
        };
        let nm = self.morph_params.len();
        let mut stack_f = [(0.0_f64, 0.0_f64, 0.0_f64); 16];
        let heap_f;
        let factors: &[(f64, f64, f64)] = if nm <= stack_f.len() {
            for (factor, p) in stack_f.iter_mut().zip(&self.morph_params) {
                *factor = self.morph_factor(p.eval_at(x, params));
            }
            &stack_f[..nm]
        } else {
            heap_f = self.eval_morph_factors(x, params);
            &heap_f
        };
        let bin_idx = ix * self.ny() + iy;
        self.eval_bin_unnorm_and_accum(bin_idx, x, params, factors, 1.0, grad_out)
    }

    /// Exact 2D normalization integral over `domain[obs_x] x domain[obs_y]` and exact analytic
    /// gradient wrt morphing parameters.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let (x_lo, x_hi) = domain_1d(domain, self.obs_x)?;
        let (y_lo, y_hi) = domain_1d(domain, self.obs_y)?;
        let factors = self.eval_morph_factors(cond_x, params);
        let mut total = 0.0_f64;
        for (ix, xa, xb) in bins_within(&self.x_edges, x_lo, x_hi) {
            for (iy, ya, yb) in bins_within(&self.y_edges, y_lo, y_hi) {
                let area = (xb - xa) * (yb - ya);
                let b = ix * self.ny() + iy;
                let u = self.eval_bin_unnorm_and_accum(b, cond_x, params, &factors, area, grad_out);
                total += u * area;
            }
        }
        Ok(total)
    }

    /// Exact normalized density $p(x, y; \theta)$ (or conditional $p(y \mid x; \theta)$ when
    /// `self.conditional == true`) and exact analytic gradient accumulated into `grad_out`.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        if self.conditional {
            return self.eval_x_slice_norm_and_grad(x, domain, params, grad_out);
        }
        normalized_value_and_grad(
            grad_out,
            "FastVerticalInterpHist2DPdf has non-positive 2D normalization integral",
            |g| Ok(self.eval_unnorm_and_grad(x, params, g)),
            |g| self.integral_and_grad_at(x, domain, params, g),
        )
    }

    /// Conditional $p(y \mid x; \theta)$ normalized along `y` over `domain[obs_y]` for the `x`-bin
    /// containing `x[obs_x]`, with exact analytic gradient.
    pub fn eval_x_slice_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.validate()?;
        let (y_lo, y_hi) = domain_1d(domain, self.obs_y)?;
        let Some((ix, iy)) = self.find_bin(x) else {
            return Ok(0.0);
        };
        let factors = self.eval_morph_factors(x, params);
        let bin = |iy: usize, adjoint: f64, g: &mut [f64]| {
            self.eval_bin_unnorm_and_accum(ix * self.ny() + iy, x, params, &factors, adjoint, g)
        };
        normalized_value_and_grad(
            grad_out,
            format_args!(
                "FastVerticalInterpHist2DPdf conditional x-slice {ix} has non-positive integral"
            ),
            |g| Ok(bin(iy, 1.0, g)),
            |g| {
                let mut total = 0.0_f64;
                for (jy, ya, yb) in bins_within(&self.y_edges, y_lo, y_hi) {
                    total += bin(jy, yb - ya, g) * (yb - ya);
                }
                Ok(total)
            },
        )
    }

    /// Exact normalized 2D per-bin probabilities $P_{ix,iy}(\theta)$ (in `ix * ny + iy` order)
    /// and their exact analytic parameter gradients $\partial P_{ix,iy} / \partial\theta_j$.
    ///
    /// When `conditional == false`, $\sum_{ix,iy} P_{ix,iy} = 1$.
    /// When `conditional == true`, $\sum_{iy} P_{ix,iy} = 1$ for every `ix`.
    pub fn bin_integrals_2d_and_grad(
        &self,
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        self.validate()?;
        let ny = self.ny();
        let factors = self.eval_morph_factors(&[], params);
        let mut probs = Vec::with_capacity(self.nominal.len());
        let mut grads = Vec::with_capacity(self.nominal.len());
        for rows in normalization_blocks(self.conditional, self.nx()) {
            let error = if self.conditional {
                let ix = rows.start;
                format!("FastVerticalInterpHist2DPdf conditional x-slice {ix} has non-positive integral")
            } else {
                "FastVerticalInterpHist2DPdf has non-positive 2D integral".into()
            };
            let n_bins = rows.len() * ny;
            let (block, block_grads) =
                normalized_bins(n_bins, params.len(), true, &error, |k, grad| {
                    let b = rows.start * ny + k;
                    let dy = width(&self.y_edges, b % ny);
                    let area = if self.conditional {
                        dy
                    } else {
                        width(&self.x_edges, b / ny) * dy
                    };
                    let u = self.eval_bin_unnorm_and_accum(b, &[], params, &factors, area, grad);
                    Ok(u * area)
                })?;
            probs.extend(block);
            grads.extend(block_grads);
        }
        Ok((probs, grads))
    }

    /// Exact deterministic 2D sampling on `domain`.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        self.validate()?;
        let (x_lo, x_hi) = domain_1d(domain, self.obs_x)?;
        let (y_lo, y_hi) = domain_1d(domain, self.obs_y)?;
        let factors = self.eval_morph_factors(&[], params);
        let mut cells = Vec::new();
        for (ix, xa, xb) in bins_within(&self.x_edges, x_lo, x_hi) {
            for (iy, ya, yb) in bins_within(&self.y_edges, y_lo, y_hi) {
                let b = ix * self.ny() + iy;
                let u = self.eval_bin_unnorm_and_accum(b, &[], params, &factors, 0.0, &mut []);
                let mass = u * (xb - xa) * (yb - ya);
                if mass.is_finite() {
                    cells.push(((xa, xb, ya, yb), mass));
                }
            }
        }
        let no_mass = "FastVerticalInterpHist2DPdf has zero probability mass on domain";
        let cells = WeightedSegments::new(cells, no_mass)?;
        let mut out = vec![vec![0.0_f64; n]; domain.len()];
        (out[self.obs_x], out[self.obs_y]) = (0..n)
            .map(|_| {
                let &(xa, xb, ya, yb) = cells.draw(rng);
                let x = xa + rng.uniform() * (xb - xa);
                (x, ya + rng.uniform() * (yb - ya))
            })
            .unzip();
        Ok(out)
    }

    /// Peak feature hints `(bin_center, bin_width)` along `obs_x` or `obs_y` for local peaks
    /// of the 1D marginal projection.
    pub fn features_at(&self, obs_idx: usize, cond_x: &[f64], params: &[f64]) -> Vec<(f64, f64)> {
        let along_x = obs_idx == self.obs_x;
        let edges = self.breakpoints_at(obs_idx);
        if edges.is_empty() {
            return Vec::new();
        }
        let factors = self.eval_morph_factors(cond_x, params);
        let mut profile = vec![0.0_f64; edges.len() - 1];
        for ix in 0..self.nx() {
            for iy in 0..self.ny() {
                let b = ix * self.ny() + iy;
                let u = self.eval_bin_unnorm_and_accum(b, cond_x, params, &factors, 0.0, &mut []);
                if along_x {
                    profile[ix] += u * width(&self.y_edges, iy);
                } else {
                    profile[iy] += u * width(&self.x_edges, ix);
                }
            }
        }
        density_features(&edges, &profile, false)
    }

    /// Bin edges along `obs_idx`; empty for other observables.
    pub fn breakpoints_at(&self, obs_idx: usize) -> Vec<f64> {
        if obs_idx == self.obs_x {
            self.x_edges.clone()
        } else if obs_idx == self.obs_y {
            self.y_edges.clone()
        } else {
            Vec::new()
        }
    }
}
