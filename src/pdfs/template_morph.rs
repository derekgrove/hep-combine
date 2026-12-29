//! Bin contents that depend on morphing parameters: [`VerticalMorphBin`] and
//! [`HorizontalMorphTable`].

use super::special::smooth_step_and_theta_deriv;
use super::{zeros_if, ParamRef};
use crate::formula::ExprScratch;
use crate::morph::{horizontal_morph_grid, moment_morph_1d_combine, MomentMorphMode};

/// Smooth $C^2$ vertical-morphing bin expression matching CMS Combine `CMSHistFunc` (`QuadLinear`)
/// and `RooParametricHist` morphing:
/// $$v(\theta) = \text{scale} \cdot \max\!\left(\text{floor},\; v_0 + \sum_k \frac{\theta_k}{2}\bigl(\Delta_k + h(\theta_k / s)\,\Sigma_k\bigr)\right)$$
/// where $h(u) = \frac{1}{8} u (3 u^4 - 10 u^2 + 15)$ for $|u| < 1$ and $\operatorname{sgn}(u)$ for $|u| \ge 1$.
#[derive(Debug, Clone, PartialEq)]
pub struct VerticalMorphBin {
    pub nominal: f64,
    /// `(theta_ref, diff = up - down, sum = up + down - 2*nominal)` per active morphing nuisance.
    pub morphs: Vec<(ParamRef, f64, f64)>,
    /// Smooth transition half-width (`vsmooth_par_`, typically `1.0`).
    pub smooth_region: f64,
    /// Lower crop floor before scaling (`1e-9` for `CMSHistFunc`, `0.0` or `-inf` for log-morph).
    pub floor: f64,
    /// Constant multiplier converting density to bin integral (e.g. bin width or `1.0`).
    pub scale: f64,
}

impl VerticalMorphBin {
    /// Bin density before the floor and the scale.
    #[inline]
    fn raw_at(&self, x: &[f64], params: &[f64]) -> f64 {
        let mut v = self.nominal;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (h, _) = smooth_step_and_theta_deriv(th, self.smooth_region);
            v += 0.5 * th * (diff + h * sum);
        }
        v
    }

    pub fn eval_at(&self, x: &[f64], params: &[f64]) -> f64 {
        self.raw_at(x, params).max(self.floor) * self.scale
    }

    pub fn accum_grad_at(&self, x: &[f64], params: &[f64], adjoint: f64, grad_out: &mut [f64]) {
        let mut scratch = ExprScratch::new();
        self.accum_grad_at_with_scratch(x, params, adjoint, grad_out, &mut scratch);
    }

    pub fn accum_grad_at_with_scratch(
        &self,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
        scratch: &mut ExprScratch,
    ) {
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        let v = self.raw_at(x, params);
        if !v.is_finite() || v <= self.floor {
            return;
        }
        let adj = adjoint * self.scale;
        for (theta_ref, diff, sum) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            let (_, d_th_h) = smooth_step_and_theta_deriv(th, self.smooth_region);
            let dv_dth = 0.5 * (diff + d_th_h * sum);
            if dv_dth != 0.0 && dv_dth.is_finite() {
                theta_ref.accum_grad_at_with_scratch(x, params, adj * dv_dth, grad_out, scratch);
            }
        }
    }
}

/// Shared 1D horizontal (+ optional vertical) template morphing table backing
/// [`ParamRef::HorizontalMorph`] (`CMSHistFunc` horizontal morphing, `WS-04`).
///
/// Reuses [`crate::morph::horizontal_morph_grid`] (`htype == 1`, CDF-quantile `th1fmorph`) and
/// [`crate::morph::moment_morph_1d`] (`htype == 2`, `RooMomentMorph`), plus nearest-point lookup
/// (`htype == 0`), with exact analytic implicit-function-theorem derivatives with respect to
/// `hmorph` and optional vertical morphing nuisances.
#[derive(Debug, Clone, PartialEq)]
pub struct HorizontalMorphTable {
    /// Strictly increasing bin edges (length `n_bins + 1`).
    pub bin_edges: Vec<f64>,
    /// Horizontal morphing parameter reference (e.g. `MH`).
    pub hmorph: ParamRef,
    /// Strictly increasing grid points matching `templates.len()` (`>= 2`).
    pub hpoints: Vec<f64>,
    /// Per-grid-point nominal bin counts (`templates[hp][b] >= 0`, integral-conserving count units).
    pub templates: Vec<Vec<f64>>,
    /// Optional vertical morphing nuisance parameters (`vmorphs_`).
    pub vmorphs: Vec<ParamRef>,
    /// Optional per-grid-point per-vmorph `(down_counts, up_counts)` templates.
    pub vmorph_templates: Vec<Vec<(Vec<f64>, Vec<f64>)>>,
    /// Horizontal morph mode (`0 = Closest`, `1 = Integral` CDF-quantile, `2 = Moment`).
    pub htype: i32,
    /// Moment morph mode (`0 = Linear`, `1 = NonLinear`, `2 = NonLinearPosFractions`,
    /// `3 = NonLinearLinFractions`, `4 = SineLinear`).
    pub mtype: i32,
    /// Vertical morph mode (`0 = QuadLinear`, `1 = LogQuadLinear`).
    pub vtype: i32,
    /// Vertical smooth half-width (`vsmooth_par_`).
    pub vsmooth_par: f64,
    /// Lower crop floor before scaling (`1e-9` for `CMSHistFunc`).
    pub floor: f64,
    /// Per-bin scale converting counts to output units (e.g. `1.0 / width[b]` or `1.0`).
    pub bin_scales: Vec<f64>,
}

impl HorizontalMorphTable {
    fn moment_mode(&self) -> MomentMorphMode {
        match self.mtype {
            1 => MomentMorphMode::NonLinear,
            2 => MomentMorphMode::NonLinearPosFractions,
            3 => MomentMorphMode::NonLinearLinFractions,
            4 => MomentMorphMode::SineLinear,
            _ => MomentMorphMode::Linear,
        }
    }

    /// Horizontally morph a single template family across `self.hpoints` at `hval`, returning
    /// `(counts, d_counts_dh)`.
    fn morph_horizontal_single(
        &self,
        tpls: &[Vec<f64>],
        hval: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n_hp = self.hpoints.len();
        if n_hp == 0 || tpls.len() != n_hp {
            return Err("HorizontalMorphTable has empty or mismatched templates".into());
        }
        let nb = self.bin_edges.len().saturating_sub(1);
        if n_hp == 1 || self.htype == 0 {
            // Closest grid point: Combine takes the upper grid point on an exact midpoint tie (`<=`).
            let mut best = 0usize;
            let mut best_dist = (hval - self.hpoints[0]).abs();
            for (k, &hp) in self.hpoints.iter().enumerate().skip(1) {
                let d = (hval - hp).abs();
                if d <= best_dist {
                    best_dist = d;
                    best = k;
                }
            }
            return Ok((tpls[best].clone(), vec![0.0; nb]));
        }
        match self.htype {
            2 => moment_morph_1d_combine(
                &self.bin_edges,
                tpls,
                &self.hpoints,
                hval,
                self.moment_mode(),
            ),
            _ => horizontal_morph_grid(&self.bin_edges, tpls, &self.hpoints, hval),
        }
    }

    /// Combine `CMSHistFunc::updateCache` order of operations:
    /// 1. Horizontally morph nominal and every `(down, up)` variation template in count space.
    /// 2. Convert to output density units (`bin_scales`).
    /// 3. Apply vertical morphing (`QuadLinear` or `LogQuadLinear`) to the horizontally morphed
    ///    `(N, D_k, U_k)` densities, propagating exact analytic derivatives w.r.t. `hval` and
    ///    every vertical nuisance `thetas[k]`.
    fn eval_densities_and_derivs(
        &self,
        hval: f64,
        thetas: &[f64],
        want_grad: bool,
    ) -> Result<MorphedDensities, String> {
        let n_hp = self.hpoints.len();
        if n_hp == 0 || self.templates.len() != n_hp {
            return Err("HorizontalMorphTable has empty or mismatched templates".into());
        }
        let nb = self.bin_edges.len().saturating_sub(1);
        // Horizontally morph a template family to `(density, d density / d hval)` per bin.
        let morph_to_density = |tpls: &[Vec<f64>]| -> Result<(Vec<f64>, Vec<f64>), String> {
            let (counts, dcounts_dh) = self.morph_horizontal_single(tpls, hval)?;
            let to_density = |per_bin: &[f64]| -> Vec<f64> {
                (0..nb)
                    .map(|b| {
                        let scale = self.bin_scales.get(b).copied().unwrap_or(1.0);
                        value_or_zero(per_bin, b) * scale
                    })
                    .collect()
            };
            Ok((to_density(&counts), to_density(&dcounts_dh)))
        };
        let (nom_d, dnom_dh) = morph_to_density(&self.templates)?;

        let n_vm = thetas
            .len()
            .min(self.vmorph_templates.first().map_or(0, Vec::len));
        if n_vm == 0 || self.vmorph_templates.len() != n_hp {
            return Ok((nom_d, dnom_dh, Vec::new()));
        }

        // Horizontally morph each vertical morph's down and up templates first.
        let mut dn_d: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut ddn_dh: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut up_d: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        let mut dup_dh: Vec<Vec<f64>> = Vec::with_capacity(n_vm);
        for k in 0..n_vm {
            let (dn_tpls, up_tpls): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (0..n_hp)
                .map(|hp| match self.vmorph_templates[hp].get(k) {
                    Some((dn, up)) => (dn.clone(), up.clone()),
                    None => (self.templates[hp].clone(), self.templates[hp].clone()),
                })
                .unzip();
            let (dn, ddn) = morph_to_density(&dn_tpls)?;
            let (up, dup) = morph_to_density(&up_tpls)?;
            dn_d.push(dn);
            ddn_dh.push(ddn);
            up_d.push(up);
            dup_dh.push(dup);
        }

        let smooth_pairs: Vec<(f64, f64)> = thetas[..n_vm]
            .iter()
            .map(|&th| smooth_step_and_theta_deriv(th, self.vsmooth_par))
            .collect();
        let zero_rows = || vec![zeros_if(want_grad, nb); if want_grad { n_vm } else { 0 }];
        let mut out = vec![0.0_f64; nb];
        let mut dout_dh = zeros_if(want_grad, nb);
        let mut dout_dth = zero_rows();

        if self.vtype == 1 {
            // LogQuadLinear in density units with sum-of-densities integral conservation
            // (matching Combine `CMSHistFunc::updateCache` `FastTemplate::Integral()`).
            let nom_sum: f64 = nom_d.iter().copied().sum();
            let dnom_sum_dh: f64 = if want_grad {
                dnom_dh.iter().copied().sum()
            } else {
                0.0
            };
            let mut raw = vec![0.0_f64; nb];
            let mut draw_dh = zeros_if(want_grad, nb);
            let mut draw_dth = zero_rows();
            let mut raw_sum = 0.0_f64;
            let mut draw_sum_dh = 0.0_f64;
            let mut draw_sum_dth = zeros_if(want_grad, n_vm);

            for b in 0..nb {
                let n0 = nom_d[b];
                if n0 <= 0.0 {
                    continue;
                }
                let dn0 = dnom_dh[b];
                let mut log_v = n0.ln();
                let mut dlog_dh = if want_grad { dn0 / n0 } else { 0.0 };
                for (k, (&th, &(h, d_th_h))) in thetas[..n_vm].iter().zip(&smooth_pairs).enumerate()
                {
                    let d0 = dn_d[k][b];
                    let u0 = up_d[k][b];
                    let hi = if u0 > 0.0 { (u0 / n0).ln() } else { 0.0 };
                    let lo = if d0 > 0.0 { (d0 / n0).ln() } else { 0.0 };
                    log_v += 0.5 * th * ((hi - lo) + h * (hi + lo));
                    if want_grad {
                        let w_u = 0.5 * th * (1.0 + h);
                        let w_d = 0.5 * th * (h - 1.0);
                        if u0 > 0.0 && w_u != 0.0 {
                            dlog_dh += w_u * (dup_dh[k][b] / u0 - dn0 / n0);
                        }
                        if d0 > 0.0 && w_d != 0.0 {
                            dlog_dh += w_d * (ddn_dh[k][b] / d0 - dn0 / n0);
                        }
                        draw_dth[k][b] = 0.5 * ((hi - lo) + d_th_h * (hi + lo));
                    }
                }
                let eb = log_v.clamp(-700.0, 700.0).exp();
                raw[b] = eb;
                raw_sum += eb;
                if want_grad {
                    let dr = eb * dlog_dh;
                    draw_dh[b] = dr;
                    draw_sum_dh += dr;
                    for k in 0..n_vm {
                        let dt = eb * draw_dth[k][b];
                        draw_dth[k][b] = dt;
                        draw_sum_dth[k] += dt;
                    }
                }
            }

            let scale = if raw_sum > 0.0 {
                nom_sum / raw_sum
            } else {
                1.0
            };
            for b in 0..nb {
                let vb = raw[b] * scale;
                out[b] = vb;
                if want_grad && raw_sum > 0.0 {
                    dout_dh[b] =
                        (draw_dh[b] * nom_sum + raw[b] * dnom_sum_dh - vb * draw_sum_dh) / raw_sum;
                    for k in 0..n_vm {
                        dout_dth[k][b] =
                            (draw_dth[k][b] * nom_sum - vb * draw_sum_dth[k]) / raw_sum;
                    }
                }
            }
        } else {
            // QuadLinear vertical morphing in density units.
            for b in 0..nb {
                let n0 = nom_d[b];
                let mut v = n0;
                let mut dv_dh = if want_grad { dnom_dh[b] } else { 0.0 };
                for (k, (&th, &(h, d_th_h))) in thetas[..n_vm].iter().zip(&smooth_pairs).enumerate()
                {
                    let d0 = dn_d[k][b];
                    let u0 = up_d[k][b];
                    let hi = u0 - n0;
                    let lo = d0 - n0;
                    v += 0.5 * th * ((hi - lo) + h * (hi + lo));
                    if want_grad {
                        let w_u = 0.5 * th * (1.0 + h);
                        let w_d = 0.5 * th * (h - 1.0);
                        dv_dh +=
                            w_u * (dup_dh[k][b] - dnom_dh[b]) + w_d * (ddn_dh[k][b] - dnom_dh[b]);
                        dout_dth[k][b] = 0.5 * ((hi - lo) + d_th_h * (hi + lo));
                    }
                }
                out[b] = v;
                if want_grad {
                    dout_dh[b] = dv_dh;
                }
            }
        }
        Ok((out, dout_dh, dout_dth))
    }

    /// [`Self::eval_densities_and_derivs`] for the values of the morphing parameters; `None` if
    /// they are not finite or the table is malformed.
    fn eval_at(&self, x: &[f64], params: &[f64], want_grad: bool) -> Option<MorphedDensities> {
        let hval = self.hmorph.eval_at(x, params);
        let thetas: Vec<f64> = self.vmorphs.iter().map(|r| r.eval_at(x, params)).collect();
        if !hval.is_finite() || thetas.iter().any(|v| !v.is_finite()) {
            return None;
        }
        self.eval_densities_and_derivs(hval, &thetas, want_grad)
            .ok()
    }

    /// Evaluate bin `bin_idx` value in scaled output units.
    pub fn eval_bin(&self, bin_idx: usize, x: &[f64], params: &[f64]) -> f64 {
        match self.eval_at(x, params, false) {
            Some((densities, _, _)) => value_or_zero(&densities, bin_idx).max(self.floor),
            None => f64::NAN,
        }
    }

    /// Accumulate `adjoint * d(bin_value)/d(params)` into `grad_out`.
    pub fn accum_grad_bin(
        &self,
        bin_idx: usize,
        x: &[f64],
        params: &[f64],
        adjoint: f64,
        grad_out: &mut [f64],
    ) {
        if adjoint == 0.0 || grad_out.is_empty() {
            return;
        }
        let Some((densities, d_dh, d_dtheta)) = self.eval_at(x, params, true) else {
            return;
        };
        let val = value_or_zero(&densities, bin_idx);
        if !val.is_finite() || val <= self.floor {
            return;
        }
        let rows = std::iter::once(&d_dh).chain(&d_dtheta);
        for (param, row) in std::iter::once(&self.hmorph).chain(&self.vmorphs).zip(rows) {
            let deriv = value_or_zero(row, bin_idx);
            if deriv != 0.0 && deriv.is_finite() {
                param.accum_grad_at(x, params, adjoint * deriv, grad_out);
            }
        }
    }
}

/// Bin densities with their derivatives by the horizontal parameter and by each vertical one.
type MorphedDensities = (Vec<f64>, Vec<f64>, Vec<Vec<f64>>);

fn value_or_zero(values: &[f64], idx: usize) -> f64 {
    values.get(idx).copied().unwrap_or(0.0)
}
