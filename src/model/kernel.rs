//! The evaluation of the likelihood: the expected yields, the bins with their Barlow-Beeston-lite parameters, the
//! constraints and the reverse pass of the gradient. One generic-scalar implementation (`f64` or [`Dual`]) serves the
//! NLL, its gradient, Hessian-vector products and Jacobians (`ARCH-02`).

use nalgebra::DMatrix;

use super::scalar::{phi_u, Coefficients};
use super::{
    eval_expr_grad_dual, np_maximum, DataOverlay, Dual, LnNColumn, McStatModel, Model,
    ModelStructure, Template, TemplateMode, YieldScalar, YieldScale,
};

/// Fill `values` with `n` copies of `value`, reusing its memory.
#[inline]
pub(crate) fn refill<T: Clone>(values: &mut Vec<T>, n: usize, value: T) {
    values.clear();
    values.resize(n, value);
}

/// Put the parameters `indices` (the arguments of a formula) in `args`.
#[inline]
fn gather<S: Copy>(indices: &[usize], params: &[S], args: &mut Vec<S>) {
    args.clear();
    args.extend(indices.iter().map(|&k| params[k]));
}

impl LnNColumn {
    /// Add the nuisance's exponent f(theta) to the sum of every cell (or group) it touches.
    #[inline]
    fn add_exponent<S: YieldScalar>(&self, c: &Coefficients<S>, sums: &mut [S]) {
        // one regime per nuisance: only its non-zero coefficients contribute
        if c.interior {
            for ((&cell, &avg), &halfdiff) in self.cells.iter().zip(&self.avg).zip(&self.halfdiff) {
                sums[cell as usize] += c.a.scale_f64(avg) + c.b.scale_f64(halfdiff);
            }
            return;
        }
        let (log_kappa, theta) = if c.upper {
            (&self.log_hi, c.c)
        } else {
            (&self.log_lo, c.d)
        };
        for (&cell, &lk) in self.cells.iter().zip(log_kappa) {
            sums[cell as usize] += theta.scale_f64(lk);
        }
    }

    /// The sum over the cells (or groups) it touches of their weights times df/dtheta.
    #[inline]
    fn weighted_slope<S: YieldScalar>(&self, c: &Coefficients<S>, weights: &[S]) -> S {
        if c.interior {
            let mut avg_sum = S::ZERO;
            let mut halfdiff_sum = S::ZERO;
            for ((&cell, &avg), &halfdiff) in self.cells.iter().zip(&self.avg).zip(&self.halfdiff) {
                let weight = weights[cell as usize];
                avg_sum += weight.scale_f64(avg);
                halfdiff_sum += weight.scale_f64(halfdiff);
            }
            return avg_sum * c.da + halfdiff_sum * c.db;
        }
        let (log_kappa, slope) = if c.upper {
            (&self.log_hi, c.dc)
        } else {
            (&self.log_lo, c.dd)
        };
        let mut sum = S::ZERO;
        for (&cell, &lk) in self.cells.iter().zip(log_kappa) {
            sum += weights[cell as usize].scale_f64(lk);
        }
        sum * slope
    }
}

impl YieldScale {
    /// The multiplier, given the value of every yield expression.
    #[inline]
    fn value<S: YieldScalar>(self, params: &[S], expression: impl Fn(usize) -> S) -> S {
        match self {
            YieldScale::One => S::ONE,
            YieldScale::Param(k) => params[k],
            YieldScale::Expr(e) => expression(e),
        }
    }
}

/// Compact forward state of a [`Template`] in generic scalar `S` (`f64` or [`Dual`]),
/// cached so all `M` shape-morph gradients/HVPs run in a single $O(M B)$ reverse pass (`ARCH-02`).
#[derive(Debug, Clone, Default)]
pub(crate) struct TemplateForwardState<S> {
    /// Unit shape per bin `f_b` (length `B`).
    pub f: Vec<S>,
    /// Local derivative `dv_b / d(h_raw_b)` per bin (length `B`).
    pub dh_dhraw: Vec<S>,
    /// Effective smooth weight `s_k + x_k * ds_k` per morph `k` (length `M`), evaluated in `S`.
    pub morph_s_eff: Vec<S>,
    /// Normalization denominator (`sum_b v_b` when `renormalise`, else `self.integral`).
    pub denom: S,
    /// Whether `f` is renormalized by `sum_b v_b`.
    pub renormalise: bool,
}

impl Template {
    /// Write the unit shape of every bin into `out[c]`. `state` is only working memory, unless `WITH_STATE`: then it
    /// is left with what the reverse-mode adjoints and the sparse forward Jacobians need.
    #[inline]
    fn eval_shape_into<S: YieldScalar, const WITH_STATE: bool>(
        &self,
        params: &[S],
        out: &mut [S],
        state: &mut TemplateForwardState<S>,
    ) {
        refill(&mut state.f, self.h0.len(), S::ZERO);
        state.morph_s_eff.clear();
        state.dh_dhraw.clear();
        if WITH_STATE {
            state.morph_s_eff.reserve(self.morphs.len());
            state.dh_dhraw.reserve(self.h0.len());
        }
        for m in &self.morphs {
            let x = params[m.param].scale_f64(m.scale);
            let (s, s_eff) = x.smooth_and_eff(m.region);
            if WITH_STATE {
                state.morph_s_eff.push(s_eff);
            }
            let half_x = x.scale_f64(0.5);
            let half_x_s = half_x * s;
            for ((hb, &d_b), &s_b) in state.f.iter_mut().zip(&m.diff).zip(&m.sum) {
                *hb += half_x.scale_f64(d_b) + half_x_s.scale_f64(s_b);
            }
        }
        for (hb, &h0b) in state.f.iter_mut().zip(&self.h0) {
            let slope;
            (*hb, slope) = if self.log {
                let v = if h0b > 0.0 {
                    hb.exp().scale_f64(h0b)
                } else {
                    S::ZERO
                };
                (v, v)
            } else {
                let v = *hb + S::from_f64(h0b);
                if v.primal() < 1e-9 {
                    (S::from_f64(1e-9), S::ZERO)
                } else {
                    (v, S::ONE)
                }
            };
            if WITH_STATE {
                state.dh_dhraw.push(slope);
            }
        }
        state.renormalise = self.mode == TemplateMode::Density
            || (self.log && self.mode != TemplateMode::Unnormalized);
        state.denom = if state.renormalise {
            state.f.iter().copied().fold(S::ZERO, |a, b| a + b)
        } else {
            S::from_f64(self.integral)
        };
        for (&c, hb) in self.cells.iter().zip(state.f.iter_mut()) {
            *hb = *hb / state.denom;
            out[c] = *hb;
        }
    }
}

/// Reusable forward-pass workspace in generic scalar `S` (`f64` or [`Dual`]).
#[derive(Debug, Clone, Default)]
pub(crate) struct YieldForward<S> {
    pub f_log: Vec<S>,
    pub group_buf: Vec<S>,
    pub coeffs: Vec<Coefficients<S>>,
    pub base: Vec<S>,
    pub formula_evals: Vec<(S, Vec<S>)>,
    pub cell_formulas: Vec<Vec<usize>>,
    pub rp_factor: Vec<S>,
    pub ye_evals: Vec<(S, Vec<S>)>,
    pub scale_vec: Vec<S>,
    pub nu_c: Vec<S>,
    pub shape_tmpl: Vec<S>,
    pub shape: Vec<S>,
    pub stat_factor: Vec<S>,
    pub tmpl_states: Vec<TemplateForwardState<S>>,
    pub tmpl_has_morphs: Vec<bool>,
    pub tmpl_buf: TemplateForwardState<S>,
    pub arg_buf: Vec<S>,
    pub nu_b: Vec<S>,
    pub t2_b: Vec<S>,
    pub t_b: Vec<S>,
}

impl<S: YieldScalar> YieldForward<S> {
    /// The product of cell `i`'s rateParams other than `param`, and that of its formulas other than `formula`.
    #[inline]
    fn other_factors(
        &self,
        st: &ModelStructure,
        rate_params: &[S],
        i: usize,
        param: Option<usize>,
        formula: Option<usize>,
    ) -> (S, S) {
        let numbers = st.cell_rate_params[i].iter();
        let numbers = numbers
            .filter(|&&j| Some(j) != param)
            .fold(S::ONE, |product, &j| product * rate_params[j]);
        if self.cell_formulas.is_empty() {
            return (numbers, S::ONE);
        }
        let formulas = self.cell_formulas[i].iter();
        let formulas = formulas
            .filter(|&&f| Some(f) != formula)
            .fold(S::ONE, |product, &f| product * self.formula_evals[f].0);
        (numbers, formulas)
    }

    /// What formula `f` is multiplied by in cell `i`'s `rp_factor`.
    #[inline]
    fn cofactor_of_formula(&self, st: &ModelStructure, rate_params: &[S], i: usize, f: usize) -> S {
        let value = self.formula_evals[f].0;
        if value.primal() != 0.0 {
            return self.rp_factor[i] / value;
        }
        let (numbers, formulas) = self.other_factors(st, rate_params, i, None, Some(f));
        numbers * formulas
    }

    /// The factor of cell `c`'s shape from its Poisson MC-statistics parameters.
    #[inline]
    fn stat_factor_of(&self, c: usize) -> S {
        self.stat_factor.get(c).copied().unwrap_or(S::ONE)
    }
}

/// Reusable reverse-mode workspace in generic scalar `S`.
#[derive(Debug, Clone, Default)]
pub(crate) struct YieldReverseScratch<S> {
    pub g_nu: Vec<S>,
    pub w_cell: Vec<S>,
    pub w_group: Vec<S>,
    pub ye_adjoint: Vec<S>,
    pub hbar: Vec<S>,
}

/// Per-bin Barlow–Beeston-lite evaluation output in generic scalar `S` (`ARCH-02`, `INF-08`).
#[derive(Debug, Clone, Default)]
pub(crate) struct BbBinEval<S> {
    pub nll: f64,
    pub data_fisher_var: f64,
    pub gamma_mc_quad: f64,
    pub x_b: Vec<S>,
    pub d_nll_dv: Vec<S>,
    pub d_nll_dt: Vec<S>,
    pub bb_active: Vec<bool>,
    pub bb_pinned_zero: Vec<bool>,
    pub bb_impact: Vec<f64>,
    pub bb_gobs_sigma: Vec<f64>,
}

impl<S: YieldScalar> BbBinEval<S> {
    fn reset(&mut self, n_bins: usize) {
        self.nll = 0.0;
        self.data_fisher_var = 0.0;
        self.gamma_mc_quad = 0.0;
        for values in [&mut self.x_b, &mut self.d_nll_dv, &mut self.d_nll_dt] {
            refill(values, n_bins, S::ZERO);
        }
        refill(&mut self.bb_active, n_bins, false);
        refill(&mut self.bb_pinned_zero, n_bins, false);
        refill(&mut self.bb_impact, n_bins, 0.0);
        refill(&mut self.bb_gobs_sigma, n_bins, 1.0);
    }

    /// Add the Poisson term of a bin that expects `mu` and observes `n`.
    #[inline]
    fn add_data_term(&mut self, mu: S, n: f64, saturated: bool) {
        self.nll += data_bin_nll(mu.primal(), n, saturated);
        let slope = mu.tangent();
        if slope != 0.0 && mu.primal() > 0.0 {
            self.data_fisher_var += (slope * slope) / mu.primal();
        }
    }
}

/// Per-bin Poisson data NLL: raw $\mu - n \ln \mu$ when `saturated = false`, or exact
/// cancellation-free deviance $(\mu - n) - n \ln(\mu / n)$ when `saturated = true`.
#[inline]
fn data_bin_nll(mu: f64, n: f64, saturated: bool) -> f64 {
    if n == 0.0 {
        mu
    } else if saturated {
        let u = (mu - n) / n;
        if u.abs() < 0.05 {
            n * phi_u(u)
        } else {
            (mu - n) - n * (mu / n).ln()
        }
    } else {
        mu - n * mu.ln()
    }
}

/// The workspaces of one evaluation.
#[derive(Debug, Clone, Default)]
pub(crate) struct EvalScratch<S> {
    pub(crate) fwd: YieldForward<S>,
    pub(crate) rev: YieldReverseScratch<S>,
    pub(crate) bb_eval: BbBinEval<S>,
}

impl<S: YieldScalar> EvalScratch<S> {
    fn for_model(model: &Model) -> Self {
        let n_cells = model.structure.cells.len();
        let n_bins = model.structure.bins.len();
        let mut s = Self::default();
        let (fwd, rev, bb_eval) = (&mut s.fwd, &mut s.rev, &mut s.bb_eval);
        if let Some(groups) = model.lnn_groups() {
            fwd.group_buf.reserve(groups.num_groups);
            rev.w_group.reserve(groups.num_groups);
        } else {
            fwd.f_log.reserve(n_cells);
        }
        fwd.coeffs.reserve(model.structure.n_lnn);
        for per_cell in [
            &mut fwd.base,
            &mut fwd.rp_factor,
            &mut fwd.scale_vec,
            &mut fwd.nu_c,
            &mut fwd.shape_tmpl,
            &mut fwd.shape,
            &mut rev.g_nu,
            &mut rev.w_cell,
        ] {
            per_cell.reserve(n_cells);
        }
        for per_bin in [&mut fwd.nu_b, &mut fwd.t2_b, &mut fwd.t_b] {
            per_bin.reserve(n_bins);
        }
        for per_bin in [
            &mut bb_eval.x_b,
            &mut bb_eval.d_nll_dv,
            &mut bb_eval.d_nll_dt,
        ] {
            per_bin.reserve(n_bins);
        }
        for per_bin in [&mut bb_eval.bb_impact, &mut bb_eval.bb_gobs_sigma] {
            per_bin.reserve(n_bins);
        }
        for per_bin in [&mut bb_eval.bb_active, &mut bb_eval.bb_pinned_zero] {
            per_bin.reserve(n_bins);
        }
        s
    }
}

/// Reusable scratch buffers for allocation-free repeated [`Model::nll_with_scratch`] and
/// [`Model::nll_and_grad_with_scratch`] evaluations (`ARCH-01`).
#[derive(Debug, Clone, Default)]
pub struct NllScratch {
    eval: EvalScratch<f64>,
    ye_vals: Vec<f64>,
}

/// The yields at one point, without the shifts of the bins' MC statistical parameters.
pub(crate) struct PointYields<'a> {
    /// Each cell's yield without its unit shape: what its MC error scales with.
    pub coeffs: &'a [f64],
    /// The unit shapes; None if all are 1.
    shapes: Option<&'a [f64]>,
    pub bins: &'a [f64],
    /// T_b of every bin (0 for bins without a Barlow-Beeston-lite parameter).
    pub mc_error: &'a [f64],
}

impl PointYields<'_> {
    pub fn cell(&self, i: usize) -> f64 {
        self.coeffs[i] * self.shapes.map_or(1.0, |shapes| shapes[i])
    }
}

impl NllScratch {
    /// Pre-allocate scratch buffers sized for `model`.
    pub fn for_model(model: &Model) -> Self {
        Self {
            eval: EvalScratch::for_model(model),
            ye_vals: Vec::with_capacity(model.structure.yield_exprs.len()),
        }
    }

    /// Per-bin expected yields `(nu_b, t_b)` populated by the most recent [`Model::nll_with_scratch`] call.
    pub(crate) fn last_bin_yields(&self) -> (&[f64], &[f64]) {
        (&self.eval.fwd.nu_b, &self.eval.fwd.t_b)
    }
}

/// Reusable scratch buffers for allocation-free repeated forward-over-reverse `Dual`
/// HVP evaluations ([`Model::eval_dual_with_scratch`] and
/// [`Model::eval_dual_with_data_and_scratch`]) (`PROP-07`).
#[derive(Debug, Clone, Default)]
pub struct DualScratch {
    /// The parameters, with their tangents.
    pub(crate) p_dual: Vec<Dual>,
    pub(crate) eval: EvalScratch<Dual>,
    pub(crate) grad_dual: Vec<Dual>,
}

impl DualScratch {
    /// Pre-allocate `Dual` scratch buffers sized for `model`.
    pub fn for_model(model: &Model) -> Self {
        Self {
            p_dual: Vec::with_capacity(model.names.len()),
            eval: EvalScratch::for_model(model),
            grad_dual: Vec::with_capacity(model.names.len()),
        }
    }

    /// Evaluate at `params`, with the derivatives along `v`.
    pub(crate) fn set_point(&mut self, params: &[f64], v: &[f64]) {
        self.p_dual.clear();
        let duals = params.iter().zip(v).map(|(&p, &d)| Dual::new(p, d));
        self.p_dual.extend(duals);
    }
}

/// The data a likelihood is evaluated against: observed counts and global observables.
#[derive(Clone, Copy)]
pub(crate) struct DataView<'a> {
    pub n_obs: &'a [f64],
    pub gobs: &'a [f64],
    pub bb_gobs: &'a [f64],
}

impl<'a> From<&'a DataOverlay> for DataView<'a> {
    fn from(data: &'a DataOverlay) -> Self {
        Self {
            n_obs: &data.n_obs,
            gobs: &data.gobs,
            bb_gobs: &data.bb_gobs,
        }
    }
}

impl DataView<'_> {
    pub fn fits(&self, model: &Model) -> bool {
        let n_bins = model.structure.bins.len();
        self.n_obs.len() == n_bins
            && self.gobs.len() == model.names.len()
            && self.bb_gobs.len() == n_bins
    }
}

impl Model {
    /// This model's own data.
    pub(crate) fn data(&self) -> DataView<'_> {
        DataView {
            n_obs: &self.n_obs,
            gobs: &self.gobs,
            bb_gobs: &self.bb_gobs,
        }
    }

    // ---- expected yields ----

    /// Single shared forward yield pass in generic scalar `S` (`f64` or [`Dual`]), populating `fwd`
    /// (including `fwd.f_log` for callers such as `differentiable.rs`) with zero per-call heap
    /// allocations once `fwd` has capacity.
    pub(crate) fn eval_yield_forward_into<S: YieldScalar>(
        &self,
        params: &[S],
        fwd: &mut YieldForward<S>,
    ) {
        self.eval_yield_forward_fast_into(params, fwd);
        if self.lnn_groups.is_some() {
            self.eval_log_factors(fwd);
        }
    }

    /// Hot-path variant of [`Self::eval_yield_forward_into`] that skips materializing `fwd.f_log`
    /// when `LnnGroups` compression is active (`PROP-02`).
    pub(crate) fn eval_yield_forward_fast_into<S: YieldScalar>(
        &self,
        params: &[S],
        fwd: &mut YieldForward<S>,
    ) {
        let st = &self.structure;
        let n_cells = st.cells.len();

        // 1. Asymmetric lnN factors
        self.eval_bases(params, fwd);

        // 2. Formula rateParams & plain rateParams
        fwd.formula_evals.clear();
        for fm in &st.formulas {
            gather(&fm.args, params, &mut fwd.arg_buf);
            fwd.formula_evals
                .push(S::eval_expr_grad(&fm.expr, &fwd.arg_buf));
        }
        if st.formulas.is_empty() {
            fwd.cell_formulas.clear();
        } else {
            fwd.cell_formulas.resize_with(n_cells, Vec::new);
            for cf in &mut fwd.cell_formulas {
                cf.clear();
            }
        }
        self.eval_rate_param_factors(params, &mut fwd.rp_factor);
        for (f, fm) in st.formulas.iter().enumerate() {
            let value = fwd.formula_evals[f].0;
            for &i in &fm.cells {
                fwd.cell_formulas[i].push(f);
                fwd.rp_factor[i] = fwd.rp_factor[i] * value;
            }
        }

        // 3. Yield expressions & physics-model yield scales
        fwd.ye_evals.clear();
        for ye in &st.yield_exprs {
            gather(&ye.args, params, &mut fwd.arg_buf);
            fwd.ye_evals.push(S::eval_expr_grad(&ye.expr, &fwd.arg_buf));
        }
        fwd.scale_vec.clear();
        let scales = st.cell_yield_scale.iter();
        fwd.scale_vec
            .extend(scales.map(|scale| scale.value(params, |e| fwd.ye_evals[e].0)));

        fwd.nu_c.clear();
        fwd.nu_c
            .extend((0..n_cells).map(|i| fwd.base[i] * fwd.rp_factor[i] * fwd.scale_vec[i]));

        // 4. Templates (vertical / shapeN morphing) & per-process cell_stats
        refill(&mut fwd.shape_tmpl, n_cells, S::ONE);
        fwd.tmpl_states
            .resize_with(st.templates.len(), TemplateForwardState::default);
        fwd.tmpl_has_morphs.clear();
        for (t, state) in st.templates.iter().zip(&mut fwd.tmpl_states) {
            let has_morphs = !t.morphs.is_empty();
            fwd.tmpl_has_morphs.push(has_morphs);
            if has_morphs {
                t.eval_shape_into::<S, true>(params, &mut fwd.shape_tmpl, state);
            } else {
                t.eval_shape_into::<S, false>(params, &mut fwd.shape_tmpl, state);
            }
        }

        fwd.shape.clear();
        fwd.shape.extend_from_slice(&fwd.shape_tmpl);
        fwd.stat_factor.clear();
        if !st.cell_stats.is_empty() {
            fwd.stat_factor.resize(n_cells, S::ONE);
        }
        for s in &st.cell_stats {
            match s.poisson {
                Some(n) if n > 0.0 => {
                    let factor = params[s.param].scale_f64(1.0 / n);
                    fwd.shape[s.cell] = fwd.shape[s.cell] * factor;
                    fwd.stat_factor[s.cell] = fwd.stat_factor[s.cell] * factor;
                }
                Some(_) => {
                    fwd.shape[s.cell] = S::ZERO;
                    fwd.stat_factor[s.cell] = S::ZERO;
                }
                None => fwd.shape[s.cell] += params[s.param].scale_f64(st.rel_err[s.cell]),
            }
        }

        // 5. Bin raw yields V_b and MC errors T_b
        self.sum_bins(fwd, true);
    }

    /// The exponent of every cell, sum_k f(theta_k), from the interpolation coefficients in `fwd`.
    fn eval_log_factors<S: YieldScalar>(&self, fwd: &mut YieldForward<S>) {
        refill(&mut fwd.f_log, self.structure.cells.len(), S::ZERO);
        for (column, c) in self.structure.lnn.iter().zip(&fwd.coeffs) {
            column.add_exponent(c, &mut fwd.f_log);
        }
    }

    /// Every cell's rate times its lnN factors, and the interpolation coefficients. The exponents are summed per
    /// signature group if there are groups (`PROP-02`), else per cell.
    #[inline]
    fn eval_bases<S: YieldScalar>(&self, params: &[S], fwd: &mut YieldForward<S>) {
        let st = &self.structure;
        fwd.coeffs.clear();
        let nuisances = params[..st.n_lnn].iter();
        fwd.coeffs.extend(nuisances.map(|theta| theta.lnn_coeffs()));
        fwd.base.clear();
        let Some(groups) = self.lnn_groups.as_deref() else {
            self.eval_log_factors(fwd);
            let cells = st.rate.iter().zip(&fwd.f_log);
            fwd.base.extend(cells.map(|(&rate, exponent)| {
                if rate == 0.0 {
                    S::ZERO
                } else {
                    exponent.exp().scale_f64(rate)
                }
            }));
            return;
        };
        refill(&mut fwd.group_buf, groups.num_groups, S::ZERO);
        for (column, c) in groups.cols.iter().zip(&fwd.coeffs) {
            column.add_exponent(c, &mut fwd.group_buf);
        }
        for value in &mut fwd.group_buf {
            *value = value.exp();
        }
        let cells = st.rate.iter().zip(&groups.cell_group);
        fwd.base.extend(cells.map(|(&rate, &group)| {
            if rate == 0.0 {
                S::ZERO
            } else if group == u32::MAX {
                S::from_f64(rate)
            } else {
                fwd.group_buf[group as usize].scale_f64(rate)
            }
        }));
    }

    /// The product of the rateParams that are numbers on each cell (1 without any).
    #[inline]
    fn eval_rate_param_factors<S: YieldScalar>(&self, params: &[S], factors: &mut Vec<S>) {
        let st = &self.structure;
        let rate_params = &params[st.n_lnn..st.n_lnn + st.n_rp];
        factors.clear();
        let cells = st.cell_rate_params.iter();
        factors.extend(cells.map(|js| {
            js.iter()
                .fold(S::ONE, |product, &j| product * rate_params[j])
        }));
    }

    /// Sum the cells of every bin: the yield, and the MC error of the Barlow-Beeston-lite bins. Without `has_shapes`
    /// every unit shape is 1.
    #[inline]
    fn sum_bins<S: YieldScalar>(&self, fwd: &mut YieldForward<S>, has_shapes: bool) {
        let st = &self.structure;
        let n_bins = st.bins.len();
        let any_bb = self.bb.iter().any(|&b| b);
        refill(&mut fwd.nu_b, n_bins, S::ZERO);
        refill(&mut fwd.t_b, n_bins, S::ZERO);
        refill(&mut fwd.t2_b, if any_bb { n_bins } else { 0 }, S::ZERO);
        for (i, &b) in st.cell_bin.iter().enumerate() {
            let coefficient = fwd.nu_c[i];
            fwd.nu_b[b] += if has_shapes {
                coefficient * fwd.shape[i]
            } else {
                coefficient
            };
            if any_bb && self.bb[b] && st.rel_err[i] != 0.0 {
                fwd.t2_b[b] += coefficient.scale_f64(st.rel_err[i]).sq();
            }
        }
        for (t, t2) in fwd.t_b.iter_mut().zip(&fwd.t2_b) {
            if t2.primal() > 0.0 {
                *t = t2.sqrt();
            }
        }
    }

    /// `fwd.nu_c`, each cell's yield without its unit shape, skipping what only a gradient needs.
    fn eval_coeffs(&self, params: &[f64], scratch: &mut NllScratch) {
        let st = &self.structure;
        let NllScratch { eval, ye_vals } = scratch;
        let fwd = &mut eval.fwd;
        self.eval_bases(params, fwd);

        let has_factors = st.n_rp > 0 || !st.formulas.is_empty();
        if has_factors {
            self.eval_rate_param_factors(params, &mut fwd.rp_factor);
            for fm in &st.formulas {
                gather(&fm.args, params, &mut fwd.arg_buf);
                let value = fm.expr.eval_value(&fwd.arg_buf);
                for &i in &fm.cells {
                    fwd.rp_factor[i] *= value;
                }
            }
        }
        ye_vals.clear();
        for ye in &st.yield_exprs {
            gather(&ye.args, params, &mut fwd.arg_buf);
            ye_vals.push(ye.expr.eval_value(&fwd.arg_buf));
        }
        fwd.nu_c.clear();
        let cells = fwd.base.iter().zip(&st.cell_yield_scale).enumerate();
        fwd.nu_c.extend(cells.map(|(i, (base, scale))| {
            let factor = if has_factors { fwd.rp_factor[i] } else { 1.0 };
            base * factor * scale.value(params, |e| ye_vals[e])
        }));
    }

    /// Each cell's coefficient (its yield without the unit shape): what its MC error scales with.
    pub fn cell_coeffs(&self, params: &[f64]) -> Vec<f64> {
        let mut scratch = NllScratch::default();
        self.eval_coeffs(params, &mut scratch);
        self.clear_empty_cells(&mut scratch);
        scratch.eval.fwd.nu_c
    }

    /// A cell without a rate has no yield, whatever a formula on it gives.
    fn clear_empty_cells(&self, scratch: &mut NllScratch) {
        for (coefficient, &rate) in scratch.eval.fwd.nu_c.iter_mut().zip(&self.rate) {
            if rate == 0.0 {
                *coefficient = 0.0;
            }
        }
    }

    /// The yields of the cells and the bins at `params`, in the memory of `scratch`.
    pub(crate) fn yields_with_scratch<'s>(
        &self,
        params: &[f64],
        scratch: &'s mut NllScratch,
    ) -> PointYields<'s> {
        self.eval_coeffs(params, scratch);
        self.clear_empty_cells(scratch);
        let has_shapes = self.eval_bins(params, scratch);
        let fwd = &scratch.eval.fwd;
        PointYields {
            coeffs: &fwd.nu_c,
            shapes: has_shapes.then_some(&fwd.shape),
            bins: &fwd.nu_b,
            mc_error: &fwd.t_b,
        }
    }

    /// The yields and MC errors of the bins from the cells' coefficients in `scratch`. True if there are unit shapes
    /// other than 1.
    #[inline]
    fn eval_bins(&self, params: &[f64], scratch: &mut NllScratch) -> bool {
        let fwd = &mut scratch.eval.fwd;
        let has_shapes = !self.templates.is_empty() || !self.cell_stats.is_empty();
        if has_shapes {
            self.eval_cell_shapes(params, &mut fwd.shape, &mut fwd.tmpl_buf);
        }
        self.sum_bins(fwd, has_shapes);
        has_shapes
    }

    /// The unit shape of every cell at `params`: 1 unless the cell is in a template or has a per-process MC parameter.
    fn eval_cell_shapes(
        &self,
        params: &[f64],
        shapes: &mut Vec<f64>,
        buffer: &mut TemplateForwardState<f64>,
    ) {
        let st = &self.structure;
        refill(shapes, st.cells.len(), 1.0);
        for t in &st.templates {
            t.eval_shape_into::<f64, false>(params, shapes, buffer);
        }
        for s in &st.cell_stats {
            match s.poisson {
                Some(n) if n > 0.0 => shapes[s.cell] *= params[s.param] / n,
                Some(_) => shapes[s.cell] = 0.0,
                None => shapes[s.cell] += params[s.param] * st.rel_err[s.cell],
            }
        }
    }

    // ---- Barlow-Beeston-lite bins ----

    /// Single-source-of-truth per-bin Barlow–Beeston-lite profile value, implicit derivatives
    /// $(\partial \hat x_b / \partial V_b, \partial \hat x_b / \partial T_b)$, conditional variance
    /// $\mathrm{Var}(x_b \mid \theta) = (\partial^2 L / \partial x_b^2)^{-1}$, and activity flags
    /// for both [`McStatModel::GaussianBbLite`] and [`McStatModel::GammaBbLite`] (`ARCH-02`, `INF-08`).
    pub(crate) fn bb_bin_sensitivity_with_data(
        &self,
        j: usize,
        v: f64,
        tj: f64,
        n: f64,
        g: f64,
        prefit: bool,
    ) -> BbBinSens {
        if !self.bb[j] {
            return BbBinSens::ZERO;
        }
        if let Some(val) = self.bb_frozen[j] {
            return BbBinSens::held_at(val, 0.0);
        }
        let is_gamma = self.mc_stat_model == McStatModel::GammaBbLite;
        let is_empty = v <= 0.0 || tj <= 0.0;
        if prefit {
            let cond_var = if !is_gamma {
                1.0
            } else if is_empty {
                0.0
            } else {
                (1.0 + g / (v / tj)).max(0.0)
            };
            return BbBinSens::held_at(0.0, cond_var);
        }
        let (lo, hi) = self.bb_effective_bounds(j);
        let gaussian_var = if (hi - lo) <= 0.0 { 0.0 } else { 1.0 };
        if self.channel_mask[j] {
            // STRICT BLINDING: masked bins never inspect `n`!
            let x = g.clamp(lo, hi);
            if !is_gamma {
                return BbBinSens::held_at(x, gaussian_var);
            }
            if is_empty || gaussian_var == 0.0 || is_outside(g, (lo, hi)) {
                return BbBinSens::held_at(x, 0.0);
            }
            let s = v / tj;
            let (beta_g, beta) = (1.0 + g / s, 1.0 + x / s);
            let cond_var = if beta_g <= 0.0 || beta <= 0.0 {
                0.0
            } else {
                (beta * beta) / beta_g
            };
            return BbBinSens::held_at(x, cond_var);
        }
        if is_gamma {
            if is_empty {
                return BbBinSens::ZERO;
            }
            return gamma_bb_sensitivity(v, tj, n, g, (lo, hi));
        }
        if tj <= 0.0 {
            let x = if lo <= hi { g.clamp(lo, hi) } else { g };
            return BbBinSens::held_at(x, gaussian_var);
        }
        gaussian_bb_sensitivity(v, tj, n, g, (lo, hi))
    }

    /// Per-bin Barlow–Beeston-lite sensitivity using `self.n_obs` and `self.bb_gobs`.
    #[inline]
    pub(crate) fn bb_bin_sensitivity(&self, j: usize, v: f64, tj: f64, prefit: bool) -> BbBinSens {
        self.bb_bin_sensitivity_with_data(j, v, tj, self.n_obs[j], self.bb_gobs[j], prefit)
    }

    /// Single shared per-bin Barlow–Beeston-lite & Poisson data NLL + adjoint evaluation in
    /// generic scalar `S` (`f64` for `model.rs`, [`Dual`] for `krylov.rs`) (`ARCH-02`, `INF-08`).
    /// `Err` for yields that cannot give the observation.
    pub(crate) fn eval_bb_bins_scalar_into<S: YieldScalar>(
        &self,
        nu_b: &[S],
        t_b: &[S],
        n_obs: &[f64],
        bb_gobs: &[f64],
        saturated: bool,
        out: &mut BbBinEval<S>,
    ) -> Result<(), ()> {
        let n_bins = self.structure.bins.len();
        out.reset(n_bins);
        for j in 0..n_bins {
            let (n, g) = (n_obs[j], bb_gobs[j]);
            match self.mc_stat_model {
                McStatModel::GaussianBbLite => {
                    self.eval_gaussian_bb_bin(j, nu_b[j], t_b[j], n, g, saturated, out)?
                }
                McStatModel::GammaBbLite => {
                    self.eval_gamma_bb_bin(j, nu_b[j], t_b[j], n, g, saturated, out)?
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_gaussian_bb_bin<S: YieldScalar>(
        &self,
        j: usize,
        v: S,
        t: S,
        n: f64,
        g: f64,
        saturated: bool,
        out: &mut BbBinEval<S>,
    ) -> Result<(), ()> {
        let masked = self.channel_mask[j];
        let mut x = S::ZERO;
        let mut is_pinned = false;
        if self.bb[j] {
            let sens = self.bb_bin_sensitivity_with_data(j, v.primal(), t.primal(), n, g, false);
            let x_tan = sens.dx_dv * v.tangent() + sens.dx_dt * t.tangent();
            x = S::from_primal_tangent(sens.x, x_tan);
            is_pinned = sens.pinned_zero;
            out.x_b[j] = x;
            out.bb_active[j] = sens.active;
            out.bb_pinned_zero[j] = is_pinned;
            if sens.active || is_pinned {
                out.bb_impact[j] = x.tangent();
            }
        }

        let mut mu = v + t * x;
        let mut clamped_zero = false;
        if !masked {
            if !mu.primal().is_finite() {
                return Err(());
            }
            if n == 0.0 {
                if is_pinned {
                    mu = S::ZERO;
                } else if mu.primal() < 0.0 {
                    // A free parameter brings the sum to 0 up to rounding: its derivatives hold there
                    let scale = v.primal().abs() + t.primal() * x.primal().abs();
                    let is_rounding = self.bb[j]
                        && self.bb_frozen[j].is_none()
                        && v.primal() >= 0.0
                        && mu.primal() >= -1e-12 * scale.max(1.0);
                    clamped_zero = !is_rounding;
                    mu = S::ZERO;
                }
            } else if mu.primal() <= 0.0 {
                return Err(());
            }
            out.add_data_term(mu, n, saturated);
        }
        if self.bb[j] {
            out.nll += 0.5 * (x.primal() - g).powi(2);
        }

        let slope = if masked || clamped_zero {
            S::ZERO
        } else if is_pinned {
            -(x - S::from_f64(g)) / t
        } else if n == 0.0 {
            S::ONE
        } else {
            S::ONE - S::from_f64(n) / mu
        };
        out.d_nll_dv[j] = slope;
        out.d_nll_dt[j] = slope * x;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval_gamma_bb_bin<S: YieldScalar>(
        &self,
        j: usize,
        v: S,
        t: S,
        n: f64,
        g: f64,
        saturated: bool,
        out: &mut BbBinEval<S>,
    ) -> Result<(), ()> {
        let masked = self.channel_mask[j];
        if !self.bb[j] || t.primal() <= 0.0 {
            if masked {
                return Ok(());
            }
            if !v.primal().is_finite() || (v.primal() <= 0.0 && n != 0.0) {
                return Err(());
            }
            if v.primal() > 0.0 {
                out.add_data_term(v, n, saturated);
                out.d_nll_dv[j] = if n == 0.0 {
                    S::ONE
                } else {
                    S::ONE - S::from_f64(n) / v
                };
            }
            return Ok(());
        }
        if !v.primal().is_finite() || !t.primal().is_finite() {
            return Err(());
        }
        if v.primal() <= 0.0 {
            return if !masked && n > 0.0 { Err(()) } else { Ok(()) };
        }

        let s = v / t;
        let m = s.sq();
        let beta_g = S::ONE + S::from_f64(g) / s;
        let has_constraint = beta_g.primal() > 0.0;
        let sigma_obs = if has_constraint {
            (m.primal() * beta_g.primal()).sqrt()
        } else {
            0.0
        };

        // beta, beta - beta_g and x at the minimum, unless x is frozen or beyond an end of its range
        let mut held_x = self.bb_frozen[j];
        let mut beta = S::ONE;
        let mut delta = S::ZERO;
        if held_x.is_none() {
            let x = if masked {
                S::from_f64(g)
            } else if has_constraint {
                delta = (S::from_f64(n) - v * beta_g) / (v + m);
                beta = beta_g + delta;
                s * delta + S::from_f64(g)
            } else {
                beta = S::from_f64(n) / (v + m);
                s * (beta - S::ONE)
            };
            let (lo, hi) = self.bb_effective_bounds(j);
            if is_outside(x.primal(), (lo, hi)) {
                held_x = Some(x.primal().clamp(lo, hi));
            } else {
                out.x_b[j] = x;
                if masked {
                    out.bb_gobs_sigma[j] = sigma_obs;
                    return Ok(());
                }
                out.bb_active[j] = has_constraint || n > 0.0;
            }
        }
        if let Some(x) = held_x {
            out.x_b[j] = S::from_f64(x);
            beta = S::ONE + S::from_f64(x) / s;
            delta = S::from_f64(x - g) / s;
        }

        if !beta.primal().is_finite() {
            return Err(());
        }
        if beta.primal() <= 0.0 {
            if (!masked && n > 0.0) || has_constraint || beta.primal() < 0.0 {
                return Err(());
            }
            return Ok(());
        }

        let d_data_dv = if masked {
            S::ZERO
        } else {
            out.add_data_term(v * beta, n, saturated);
            if n > 0.0 {
                beta - S::from_f64(n) / v
            } else {
                beta
            }
        };

        out.bb_gobs_sigma[j] = sigma_obs;
        let mut d_ds = if has_constraint {
            let kl = S::gamma_kl(beta, beta_g, delta);
            out.nll += m.primal() * kl.primal();
            if out.bb_active[j] {
                let d_log_ratio =
                    beta.tangent() / beta.primal() - beta_g.tangent() / beta_g.primal();
                let impact = sigma_obs * d_log_ratio;
                out.bb_impact[j] = impact;
                out.gamma_mc_quad += impact * impact;
            }
            (s * kl).scale_f64(2.0) + S::safe_ln_ratio(beta, beta_g, delta).scale_f64(g)
        } else {
            out.nll += m.primal() * beta.primal();
            (s * beta).scale_f64(2.0)
        };
        if let Some(x) = held_x {
            let m_obs = if has_constraint { m * beta_g } else { S::ZERO };
            let d_beta = if masked {
                m - m_obs / beta
            } else {
                (v + m) - (S::from_f64(n) + m_obs) / beta
            };
            d_ds -= d_beta * (S::from_f64(x) / m);
        }

        out.d_nll_dv[j] = d_data_dv + d_ds / t;
        out.d_nll_dt[j] = -(s * d_ds) / t;
        Ok(())
    }

    // ---- NLL and gradient ----

    /// Value-only NLL path (`PERF-06`, `ARCH-01`, `ARCH-02`): reuses all buffers in `scratch` and
    /// shares the exact forward yield, BB-lite, and constraint math while skipping gradient passes.
    pub(super) fn eval_nll(
        &self,
        params: &[f64],
        data: DataView<'_>,
        saturated: bool,
        scratch: &mut NllScratch,
    ) -> f64 {
        self.eval_coeffs(params, scratch);
        self.eval_bins(params, scratch);
        let EvalScratch { fwd, bb_eval, .. } = &mut scratch.eval;
        let (n_obs, bb_gobs) = (data.n_obs, data.bb_gobs);
        let bins =
            self.eval_bb_bins_scalar_into(&fwd.nu_b, &fwd.t_b, n_obs, bb_gobs, saturated, bb_eval);
        if bins.is_err() {
            return f64::INFINITY;
        }
        self.add_constraints(bb_eval.nll, params, data.gobs, &mut fwd.arg_buf, None)
            .unwrap_or(f64::INFINITY)
    }

    pub(super) fn eval_nll_and_grad(
        &self,
        params: &[f64],
        data: DataView<'_>,
        saturated: bool,
        scratch: &mut NllScratch,
    ) -> (f64, Vec<f64>) {
        let EvalScratch { fwd, rev, bb_eval } = &mut scratch.eval;
        let mut grad = vec![0.0; params.len()];
        self.eval_yield_forward_fast_into(params, fwd);
        let (n_obs, bb_gobs) = (data.n_obs, data.bb_gobs);
        let bins =
            self.eval_bb_bins_scalar_into(&fwd.nu_b, &fwd.t_b, n_obs, bb_gobs, saturated, bb_eval);
        if bins.is_err() {
            return (f64::INFINITY, grad);
        }
        let (d_v, d_t) = (&bb_eval.d_nll_dv, &bb_eval.d_nll_dt);
        self.yield_reverse_pass_into(fwd, params, d_v, d_t, rev, &mut grad);
        let args = &mut fwd.arg_buf;
        match self.add_constraints(bb_eval.nll, params, data.gobs, args, Some(&mut grad)) {
            Some(nll) => (nll, grad),
            None => {
                grad.fill(0.0);
                (f64::INFINITY, grad)
            }
        }
    }

    /// Add the constraints to `nll`, and their gradient to `grad`. None if the sum is not finite.
    #[inline]
    fn add_constraints(
        &self,
        mut nll: f64,
        params: &[f64],
        gobs: &[f64],
        args: &mut Vec<f64>,
        mut grad: Option<&mut [f64]>,
    ) -> Option<f64> {
        let is_ignored = |k: usize| self.ignored_constraints.contains(&k);
        for &k in self.poisson.iter().filter(|&&k| !is_ignored(k)) {
            let (v, g) = (params[k], gobs[k]);
            if v <= 0.0 && g > 0.0 {
                return None;
            }
            let (term, slope) = if v <= 0.0 {
                (v, 1.0)
            } else {
                (v - g * v.ln(), 1.0 - g / v)
            };
            nll += term;
            if let Some(grad) = grad.as_deref_mut() {
                grad[k] += slope;
            }
        }
        for c in self.constraints.iter().filter(|c| !is_ignored(c.index)) {
            let (term, slope) = c.nll_and_grad(params[c.index], gobs[c.index]);
            nll += term;
            if let Some(grad) = grad.as_deref_mut() {
                grad[c.index] += slope;
            }
        }
        for fc in &self.formula_constraints {
            gather(&fc.args, params, args);
            let value = match grad.as_deref_mut() {
                None => fc.expr.eval_value(args),
                Some(grad) => {
                    let (value, slopes) = fc.expr.eval_grad(args);
                    let scale = value / (fc.sigma * fc.sigma);
                    for (&k, &d) in fc.args.iter().zip(&slopes) {
                        grad[k] += scale * d;
                    }
                    value
                }
            };
            nll += 0.5 * (value / fc.sigma).powi(2);
        }
        for ex in &self.exotic_constraints {
            let k = ex.param_idx();
            if is_ignored(k) {
                continue;
            }
            let (term, slope) = ex.nll_and_grad_with_gobs(params[k], gobs[k]);
            if !term.is_finite() {
                return None;
            }
            nll += term;
            if let Some(grad) = grad.as_deref_mut() {
                if !slope.is_finite() {
                    return None;
                }
                grad[k] += slope;
            }
        }
        nll.is_finite().then_some(nll)
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation returning `(nll, grad, hvp)`
    /// (`H(params) * v`) through the shared `YieldScalar` kernel, covering all binned yields,
    /// templates, BB-lite Schur terms, Gaussian/Poisson/formula constraints, and exotic auxiliary
    /// constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`) (`PDF-09`, `ARCH-06`).
    pub fn eval_dual(&self, params: &[f64], v: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        self.eval_dual_with_scratch(params, v, &mut self.new_dual_scratch())
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation reusing `scratch` (`PROP-07`).
    pub fn eval_dual_with_scratch(
        &self,
        params: &[f64],
        v: &[f64],
        scratch: &mut DualScratch,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let (n_obs, gobs, bb_gobs) = (&self.n_obs, &self.gobs, &self.bb_gobs);
        self.eval_dual_with_data_and_scratch(params, v, n_obs, gobs, bb_gobs, scratch)
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation against explicit
    /// `(n_obs, gobs, bb_gobs)` data slices (e.g. a [`DataOverlay`] or toy dataset) (`PROP-07`).
    pub fn eval_dual_with_data(
        &self,
        params: &[f64],
        v: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let mut scratch = self.new_dual_scratch();
        self.eval_dual_with_data_and_scratch(params, v, n_obs, gobs, bb_gobs, &mut scratch)
    }

    /// Exact single-pass forward-over-reverse `Dual` evaluation against explicit
    /// `(n_obs, gobs, bb_gobs)` data slices reusing `scratch` (`PROP-07`).
    ///
    /// Bitwise identical to [`Self::eval_dual`] when passed `&self.n_obs`, `&self.gobs`,
    /// and `&self.bb_gobs`.
    pub fn eval_dual_with_data_and_scratch(
        &self,
        params: &[f64],
        v: &[f64],
        n_obs: &[f64],
        gobs: &[f64],
        bb_gobs: &[f64],
        scratch: &mut DualScratch,
    ) -> (f64, Vec<f64>, Vec<f64>) {
        let n_params = self.names.len();
        let zeros = || vec![0.0; n_params];
        let data = DataView {
            n_obs,
            gobs,
            bb_gobs,
        };
        if params.len() != n_params || v.len() != n_params || !data.fits(self) {
            return (f64::NAN, zeros(), zeros());
        }

        scratch.set_point(params, v);
        let nll = self
            .eval_dual_bins(data, scratch)
            .and_then(|nll| self.add_dual_constraints(nll, gobs, scratch));
        let Some(nll) = nll else {
            return (f64::INFINITY, zeros(), zeros());
        };
        let grad = scratch.grad_dual.iter().map(|g| g.v).collect();
        let hvp = scratch.grad_dual.iter().map(|g| g.d).collect();
        (nll, grad, hvp)
    }

    /// The part of the NLL from the bins at the point of `scratch`, and its gradient there. None where the bins have
    /// none.
    pub(crate) fn eval_dual_bins(
        &self,
        data: DataView<'_>,
        scratch: &mut DualScratch,
    ) -> Option<f64> {
        let DualScratch {
            p_dual,
            eval: EvalScratch { fwd, rev, bb_eval },
            grad_dual,
        } = scratch;
        self.eval_yield_forward_fast_into(p_dual, fwd);
        let (n_obs, bb_gobs) = (data.n_obs, data.bb_gobs);
        self.eval_bb_bins_scalar_into(&fwd.nu_b, &fwd.t_b, n_obs, bb_gobs, false, bb_eval)
            .ok()?;
        refill(grad_dual, p_dual.len(), Dual::ZERO);
        let (d_v, d_t) = (&bb_eval.d_nll_dv, &bb_eval.d_nll_dt);
        self.yield_reverse_pass_into(fwd, p_dual, d_v, d_t, rev, grad_dual);
        Some(bb_eval.nll)
    }

    /// Add the constraints at the point of `scratch` to `nll` and to the gradient there. None if the sum is not finite.
    pub(crate) fn add_dual_constraints(
        &self,
        mut nll: f64,
        gobs: &[f64],
        scratch: &mut DualScratch,
    ) -> Option<f64> {
        let DualScratch {
            p_dual,
            eval: EvalScratch { fwd, .. },
            grad_dual,
        } = scratch;
        let is_ignored = |k: usize| self.ignored_constraints.contains(&k);
        for &k in self.poisson.iter().filter(|&&k| !is_ignored(k)) {
            let (value, g) = (p_dual[k].v, gobs[k]);
            if value > 0.0 {
                nll += value - g * value.ln();
                grad_dual[k] += Dual::ONE - Dual::constant(g) / p_dual[k];
            } else if g > 0.0 {
                return None;
            } else {
                nll += value;
                grad_dual[k] += Dual::ONE;
            }
        }
        for c in self.constraints.iter().filter(|c| !is_ignored(c.index)) {
            let diff = p_dual[c.index] - Dual::constant(gobs[c.index]);
            let sigma = if diff.v >= 0.0 {
                c.sigma_up
            } else {
                c.sigma_down
            };
            nll += 0.5 * (diff.v / sigma).powi(2);
            grad_dual[c.index] += diff.scale_f64(1.0 / (sigma * sigma));
        }
        for fc in &self.formula_constraints {
            gather(&fc.args, p_dual, &mut fwd.arg_buf);
            let (value, slopes) = eval_expr_grad_dual(&fc.expr, &fwd.arg_buf);
            nll += 0.5 * (value.v / fc.sigma).powi(2);
            let scale = value.scale_f64(1.0 / (fc.sigma * fc.sigma));
            for (&k, &d) in fc.args.iter().zip(&slopes) {
                grad_dual[k] += scale * d;
            }
        }
        for ex in &self.exotic_constraints {
            let k = ex.param_idx();
            if is_ignored(k) {
                continue;
            }
            let (term, slope, curvature) = ex.nll_grad_hess_with_gobs(p_dual[k].v, gobs[k]);
            if !term.is_finite() || !slope.is_finite() || !curvature.is_finite() {
                return None;
            }
            nll += term;
            grad_dual[k] += Dual::new(slope, curvature * p_dual[k].d);
        }
        nll.is_finite().then_some(nll)
    }

    /// Single shared reverse-mode adjoint pass in generic scalar `S` (`f64` for `model.rs`,
    /// [`Dual`] for `krylov.rs`) accumulating per-parameter gradients/HVPs into `grad_out` (`ARCH-02`).
    pub(crate) fn yield_reverse_pass_into<S: YieldScalar>(
        &self,
        fwd: &YieldForward<S>,
        params: &[S],
        dv_bins: &[S],
        dt_bins: &[S],
        rev: &mut YieldReverseScratch<S>,
        grad_out: &mut [S],
    ) {
        let st = &self.structure;

        rev.g_nu.clear();
        rev.w_cell.clear();
        for (i, &b) in st.cell_bin.iter().enumerate() {
            let dv = dv_bins[b];
            let dt = dt_bins[b];
            let g_i = if dv.is_zero() && dt.is_zero() {
                S::ZERO
            } else {
                let d_t = if !dt.is_zero()
                    && self.bb[b]
                    && fwd.t_b[b].primal() > 0.0
                    && st.rel_err[i] != 0.0
                {
                    fwd.nu_c[i].scale_f64(st.rel_err[i] * st.rel_err[i]) / fwd.t_b[b]
                } else {
                    S::ZERO
                };
                dv * fwd.shape[i] + dt * d_t
            };
            rev.g_nu.push(g_i);
            rev.w_cell.push(g_i * fwd.nu_c[i]);
        }

        // lnN gradients / HVPs (using signature-group compression when active, PROP-02)
        let (columns, weights) = match self.lnn_groups.as_deref() {
            None => (&st.lnn, &rev.w_cell),
            Some(groups) => {
                refill(&mut rev.w_group, groups.num_groups, S::ZERO);
                // Deterministic ascending-cell summation into w_group[g]
                for (&g, &weight) in groups.cell_group.iter().zip(&rev.w_cell) {
                    if g != u32::MAX {
                        rev.w_group[g as usize] += weight;
                    }
                }
                (&groups.cols, &rev.w_group)
            }
        };
        for (k, (column, c)) in columns.iter().zip(&fwd.coeffs).enumerate() {
            grad_out[k] += column.weighted_slope(c, weights);
        }

        // rateParam gradients / HVPs (zero-safe when rp[j] == 0)
        let rate_params = &params[st.n_lnn..st.n_lnn + st.n_rp];
        for (j, cells) in st.rate_param_cells.iter().enumerate() {
            let mut sum = S::ZERO;
            for &i in cells {
                let (numbers, formulas) = fwd.other_factors(st, rate_params, i, Some(j), None);
                sum += rev.g_nu[i] * fwd.base[i] * fwd.scale_vec[i] * numbers * formulas;
            }
            grad_out[st.n_lnn + j] += sum;
        }

        // Physics-model yield scales (POIs and yield_exprs)
        refill(&mut rev.ye_adjoint, st.yield_exprs.len(), S::ZERO);
        for (i, scale) in st.cell_yield_scale.iter().enumerate() {
            let slope = match *scale {
                YieldScale::One => continue,
                YieldScale::Param(k) => &mut grad_out[k],
                YieldScale::Expr(e) => &mut rev.ye_adjoint[e],
            };
            *slope += rev.g_nu[i] * fwd.base[i] * fwd.rp_factor[i];
        }
        for (e, &adj) in rev.ye_adjoint.iter().enumerate() {
            if adj.is_zero() {
                continue;
            }
            for (&k, &d) in st.yield_exprs[e].args.iter().zip(&fwd.ye_evals[e].1) {
                grad_out[k] += adj * d;
            }
        }

        // Formula rateParam chain rule
        for (f, fm) in st.formulas.iter().enumerate() {
            let mut d_f = S::ZERO;
            for &i in &fm.cells {
                let others = fwd.cofactor_of_formula(st, rate_params, i, f);
                d_f += rev.g_nu[i] * fwd.base[i] * fwd.scale_vec[i] * others;
            }
            for (&k, &d) in fm.args.iter().zip(&fwd.formula_evals[f].1) {
                grad_out[k] += d_f * d;
            }
        }

        // Shape systematics: single O(M B) reverse-mode adjoint pass
        for (ti, t) in st.templates.iter().enumerate() {
            if !fwd.tmpl_has_morphs[ti] {
                continue;
            }
            let state = &fwd.tmpl_states[ti];
            rev.hbar.clear();
            let mut any_nonzero = false;
            for &c in &t.cells {
                let wb = dv_bins[st.cell_bin[c]] * fwd.nu_c[c] * fwd.stat_factor_of(c);
                any_nonzero |= !wb.is_zero();
                rev.hbar.push(wb);
            }
            if !any_nonzero {
                continue;
            }
            if state.renormalise {
                let shares = rev.hbar.iter().zip(&state.f);
                let wf = shares.fold(S::ZERO, |acc, (&w, &f)| acc + w * f);
                for (ah, &dv) in rev.hbar.iter_mut().zip(&state.dh_dhraw) {
                    *ah = ((*ah - wf) / state.denom) * dv;
                }
            } else {
                for (ah, &dv) in rev.hbar.iter_mut().zip(&state.dh_dhraw) {
                    *ah = (*ah / state.denom) * dv;
                }
            }
            for (m, &s_eff) in t.morphs.iter().zip(&state.morph_s_eff) {
                let mut acc = S::ZERO;
                for ((&ah, &d_b), &s_b) in rev.hbar.iter().zip(&m.diff).zip(&m.sum) {
                    acc += ah * (S::from_f64(d_b) + s_eff.scale_f64(s_b));
                }
                grad_out[m.param] += acc.scale_f64(0.5 * m.scale);
            }
        }

        // Per-process cell_stats reverse pass
        for s in &st.cell_stats {
            let pb = dv_bins[st.cell_bin[s.cell]];
            let nc = fwd.nu_c[s.cell];
            match s.poisson {
                Some(n) => {
                    if n > 0.0 && params[s.param].primal() > 0.0 {
                        grad_out[s.param] += pb * nc * fwd.shape_tmpl[s.cell].scale_f64(1.0 / n);
                    }
                }
                None => grad_out[s.param] += pb * nc.scale_f64(st.rel_err[s.cell]),
            }
        }
    }

    /// Build the shared sparse analytic yield Jacobian (`cell_dnuc`, `cell_dshape`, `bin_dv`, `bin_dt`)
    /// directly from the generic forward yield kernel (`ARCH-02`, `INF-08`, `INF-15`).
    pub(crate) fn sparse_yield_jacobian(&self, params: &[f64]) -> SparseYieldJacobian {
        type SparseRows = Vec<Vec<(usize, f64)>>;
        let st = &self.structure;
        let n_cells = st.cells.len();
        let n_bins = st.bins.len();
        let mut fwd = YieldForward::<f64>::default();
        self.eval_yield_forward_fast_into(params, &mut fwd);

        let mut cell_dnuc: SparseRows = vec![Vec::new(); n_cells];
        for (k, (column, c)) in st.lnn.iter().zip(&fwd.coeffs).enumerate() {
            for (entry, &cell) in column.cells.iter().enumerate() {
                let i = cell as usize;
                let slope = if c.interior {
                    fwd.nu_c[i] * (column.avg[entry] * c.da + column.halfdiff[entry] * c.db)
                } else if c.upper {
                    fwd.nu_c[i] * column.log_hi[entry] * c.dc
                } else {
                    fwd.nu_c[i] * column.log_lo[entry] * c.dd
                };
                cell_dnuc[i].push((k, slope));
            }
        }

        let rate_params = &params[st.n_lnn..st.n_lnn + st.n_rp];
        for (j, cells) in st.rate_param_cells.iter().enumerate() {
            for &i in cells {
                let (numbers, formulas) = fwd.other_factors(st, rate_params, i, Some(j), None);
                let slope = fwd.base[i] * fwd.scale_vec[i] * numbers * formulas;
                cell_dnuc[i].push((st.n_lnn + j, slope));
            }
        }

        for (i, row) in cell_dnuc.iter_mut().enumerate() {
            let slope = fwd.base[i] * fwd.rp_factor[i];
            match st.cell_yield_scale[i] {
                YieldScale::One => {}
                YieldScale::Param(k) => row.push((k, slope)),
                YieldScale::Expr(e) => {
                    push_chain(row, slope, &st.yield_exprs[e].args, &fwd.ye_evals[e].1)
                }
            }
        }

        for (f, fm) in st.formulas.iter().enumerate() {
            for &i in &fm.cells {
                let others = fwd.cofactor_of_formula(st, rate_params, i, f);
                let slope = fwd.base[i] * fwd.scale_vec[i] * others;
                push_chain(&mut cell_dnuc[i], slope, &fm.args, &fwd.formula_evals[f].1);
            }
        }

        let mut cell_dshape: SparseRows = vec![Vec::new(); n_cells];
        for (ti, t) in st.templates.iter().enumerate() {
            if !fwd.tmpl_has_morphs[ti] {
                continue;
            }
            let state = &fwd.tmpl_states[ti];
            for (m, &s_eff) in t.morphs.iter().zip(&state.morph_s_eff) {
                let half_scale = 0.5 * m.scale;
                let mut dtotal = 0.0;
                let dh: Vec<f64> = (0..t.h0.len())
                    .map(|b| {
                        let dh = half_scale * (m.diff[b] + s_eff * m.sum[b]) * state.dh_dhraw[b];
                        dtotal += dh;
                        dh
                    })
                    .collect();
                for (b, &c) in t.cells.iter().enumerate() {
                    let df = if state.renormalise {
                        (dh[b] - state.f[b] * dtotal) / state.denom
                    } else {
                        dh[b] / state.denom
                    };
                    if df != 0.0 {
                        cell_dshape[c].push((m.param, df * fwd.stat_factor_of(c)));
                    }
                }
            }
        }

        for s in &st.cell_stats {
            let slope = match s.poisson {
                Some(n) if n > 0.0 && params[s.param] > 0.0 => fwd.shape_tmpl[s.cell] / n,
                Some(_) => continue,
                None => st.rel_err[s.cell],
            };
            cell_dshape[s.cell].push((s.param, slope));
        }

        let y_raw = (0..n_cells).map(|i| fwd.nu_c[i] * fwd.shape[i]).collect();
        let mut share = vec![0.0; n_cells];
        let mut bin_dv: SparseRows = vec![Vec::new(); n_bins];
        let mut bin_dt: SparseRows = vec![Vec::new(); n_bins];
        for (i, &b) in st.cell_bin.iter().enumerate() {
            if !self.bb[b] || fwd.t_b[b] <= 0.0 {
                continue;
            }
            share[i] = (st.rel_err[i] * fwd.nu_c[i] / fwd.t_b[b]).powi(2);
            let dt_coeff = st.rel_err[i] * st.rel_err[i] * fwd.nu_c[i] / fwd.t_b[b];
            for &(k, dn) in &cell_dnuc[i] {
                bin_dv[b].push((k, dn * fwd.shape[i]));
                if dt_coeff != 0.0 {
                    bin_dt[b].push((k, dt_coeff * dn));
                }
            }
            for &(k, ds) in &cell_dshape[i] {
                bin_dv[b].push((k, fwd.nu_c[i] * ds));
            }
        }

        SparseYieldJacobian {
            nu_c: fwd.nu_c,
            shape: fwd.shape,
            y_raw,
            nu_b: fwd.nu_b,
            t_b: fwd.t_b,
            share,
            cell_dnuc,
            cell_dshape,
            bin_dv,
            bin_dt,
        }
    }
}

/// Append `slope` times the derivatives of a formula in its arguments, without zeros.
fn push_chain(row: &mut Vec<(usize, f64)>, slope: f64, args: &[usize], derivatives: &[f64]) {
    let nonzero = args.iter().zip(derivatives).filter(|(_, &d)| d != 0.0);
    row.extend(nonzero.map(|(&k, &d)| (k, slope * d)));
}

/// Per-bin Barlow–Beeston-lite sensitivity record returned by [`Model::bb_bin_sensitivity`]
/// (`ARCH-02`, `INF-08`, `INF-15`).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct BbBinSens {
    /// Profiled standardized pull $x_b$ (for `GammaBbLite`: $s(\hat\beta_b - 1)$ so $V_b + T_b x_b = \mu_b$).
    pub x: f64,
    /// Exact implicit derivative $\partial \hat x_b / \partial V_b$.
    pub dx_dv: f64,
    /// Exact implicit derivative $\partial \hat x_b / \partial T_b$.
    pub dx_dt: f64,
    /// Conditional variance $\mathrm{Var}(x_b \mid \theta) = (\partial^2 L / \partial x_b^2)^{-1}$ (unscaled).
    pub cond_var: f64,
    /// Whether this bin is an active interior unfrozen unmasked BB-lite bin.
    pub active: bool,
    /// Whether this bin is a zero-count Gaussian BB-lite bin pinned at $\mu_b = 0$.
    pub pinned_zero: bool,
}

impl BbBinSens {
    pub const ZERO: Self = Self {
        x: 0.0,
        dx_dv: 0.0,
        dx_dt: 0.0,
        cond_var: 0.0,
        active: false,
        pinned_zero: false,
    };

    /// A parameter that the yields do not move.
    fn held_at(x: f64, cond_var: f64) -> Self {
        Self {
            x,
            cond_var,
            ..Self::ZERO
        }
    }
}

/// Whether `x` lies beyond a finite end of the range.
#[inline]
fn is_outside(x: f64, (lo, hi): (f64, f64)) -> bool {
    (lo.is_finite() && x < lo) || (hi.is_finite() && x > hi)
}

/// The Gaussian Barlow-Beeston-lite parameter of a bin without its range: the larger root of
/// `x^2 + x (T + V/T - g) + (V - n - g V/T) = 0`.
#[inline]
pub(super) fn gaussian_bb_free_x(v: f64, t: f64, n: f64, g: f64) -> f64 {
    let b = t + v / t - g;
    let c = v - n - (v / t) * g;
    let disc = (b * b - 4.0 * c).max(0.0);
    let root = -0.5 * (b + 1.0_f64.copysign(b) * disc.sqrt());
    if root == 0.0 {
        0.0
    } else {
        np_maximum(root, c / root)
    }
}

fn gaussian_bb_sensitivity(v: f64, t: f64, n: f64, g: f64, range: (f64, f64)) -> BbBinSens {
    let x = gaussian_bb_free_x(v, t, n, g);
    if is_outside(x, range) {
        return BbBinSens::held_at(x.clamp(range.0, range.1), 0.0);
    }
    if !x.is_finite() {
        return BbBinSens::held_at(x, 0.0);
    }
    if n == 0.0 {
        let x_pin = -v / t;
        let x_int = g - t;
        return if x_pin > x_int {
            BbBinSens {
                x,
                dx_dv: -1.0 / t,
                dx_dt: -x / t,
                pinned_zero: true,
                ..BbBinSens::ZERO
            }
        } else {
            BbBinSens {
                x,
                dx_dt: -1.0,
                cond_var: 1.0,
                active: true,
                ..BbBinSens::ZERO
            }
        };
    }
    let mu = v + t * x;
    if mu > 0.0 {
        let w = n / (mu * mu);
        let h_xx = 1.0 + w * t * t;
        BbBinSens {
            x,
            dx_dv: -(w * t) / h_xx,
            dx_dt: -(1.0 - n / mu + w * t * x) / h_xx,
            cond_var: 1.0 / h_xx,
            active: true,
            pinned_zero: false,
        }
    } else {
        BbBinSens::held_at(x, 0.0)
    }
}

fn gamma_bb_sensitivity(v: f64, t: f64, n: f64, g: f64, range: (f64, f64)) -> BbBinSens {
    let s = v / t;
    let m = s * s;
    let beta_g = 1.0 + g / s;
    let has_constraint = beta_g > 0.0;
    // Exact cancellation-free implicit derivatives of x = s(beta - 1) = s*delta_free + g
    let (beta, x, slope, total_obs) = if has_constraint {
        let delta_free = (n - v * beta_g) / (v + m);
        (
            beta_g + delta_free,
            s * delta_free + g,
            ((v - m) * delta_free + t * g) / (v + m),
            n + m * beta_g,
        )
    } else {
        let beta = n / (v + m);
        let slope = (beta - 1.0) - (2.0 * m * beta) / (v + m);
        (beta, s * (beta - 1.0), slope, n)
    };
    if is_outside(x, range) {
        return BbBinSens::held_at(x.clamp(range.0, range.1), 0.0);
    }
    if !beta.is_finite() || beta <= 0.0 {
        return BbBinSens::held_at(x, 0.0);
    }
    BbBinSens {
        x,
        dx_dv: slope / t - (s * beta) / (v + m),
        dx_dt: -(s * slope) / t,
        cond_var: if total_obs > 0.0 {
            m * beta * beta / total_obs
        } else {
            0.0
        },
        active: has_constraint || n > 0.0,
        pinned_zero: false,
    }
}

/// Shared sparse analytic yield Jacobian built from the single yield kernel (`ARCH-02`, `INF-08`, `INF-15`).
///
/// Consumed by `krylov::hessian_diag`, `global_impacts::YieldSensitivity`, and
/// `diagnostics::{jacobian, effective_jacobian}` so all four copies of the yield model share
/// one exact analytic implementation for both `GaussianBbLite` and `GammaBbLite`.
#[derive(Debug, Clone)]
pub(crate) struct SparseYieldJacobian {
    pub nu_c: Vec<f64>,
    pub shape: Vec<f64>,
    pub y_raw: Vec<f64>,
    pub nu_b: Vec<f64>,
    pub t_b: Vec<f64>,
    pub share: Vec<f64>,
    pub cell_dnuc: Vec<Vec<(usize, f64)>>,
    pub cell_dshape: Vec<Vec<(usize, f64)>>,
    pub bin_dv: Vec<Vec<(usize, f64)>>,
    pub bin_dt: Vec<Vec<(usize, f64)>>,
}

impl SparseYieldJacobian {
    /// The derivatives of the expected yields of all bins in each of `parameters`; 0 for masked bins.
    pub(crate) fn bin_slopes(&self, model: &Model, parameters: &[usize]) -> Vec<Vec<f64>> {
        let mut column_of = vec![None; model.names.len()];
        for (column, &k) in parameters.iter().enumerate() {
            column_of[k] = Some(column);
        }
        let mut columns = vec![vec![0.0; model.bins.len()]; parameters.len()];
        for (cell, &bin) in model.structure.cell_bin.iter().enumerate() {
            if model.channel_mask[bin] {
                continue;
            }
            self.for_each_slope(model, None, cell, |k, slope| {
                if let Some(column) = column_of[k] {
                    columns[column][bin] += slope;
                }
            });
        }
        columns
    }

    /// Give `add` every term `(parameter, slope)` of the derivative of one cell's yield; with `sens`, of its
    /// post-fit yield, which includes its share of the profiled Barlow-Beeston-lite shift of its bin.
    #[inline]
    fn for_each_slope(
        &self,
        model: &Model,
        sens: Option<&[BbBinSens]>,
        cell: usize,
        mut add: impl FnMut(usize, f64),
    ) {
        let b = model.structure.cell_bin[cell];
        let mut add_scaled = |slopes: &[(usize, f64)], factor: f64| {
            for &(k, slope) in slopes {
                add(k, factor * slope);
            }
        };
        add_scaled(&self.cell_dnuc[cell], self.shape[cell]);
        add_scaled(&self.cell_dshape[cell], self.nu_c[cell]);
        let Some(sens) = sens else { return };
        let (t, share) = (self.t_b[b], self.share[cell]);
        if !(model.bb[b] && t > 0.0 && share > 0.0) {
            return;
        }
        let BbBinSens {
            x, dx_dv, dx_dt, ..
        } = sens[b];
        if x != 0.0 {
            let rel_err = model.structure.rel_err[cell];
            let d_share_t_dnuc = 2.0 * rel_err * rel_err * self.nu_c[cell] * x / t;
            add_scaled(&self.cell_dnuc[cell], d_share_t_dnuc);
            add_scaled(&self.bin_dt[b], -share * x);
        }
        if dx_dv != 0.0 {
            add_scaled(&self.bin_dv[b], share * t * dx_dv);
        }
        if dx_dt != 0.0 {
            add_scaled(&self.bin_dt[b], share * t * dx_dt);
        }
    }

    /// Accumulate one cell's effective post-fit yield (including its BB-lite share & exact
    /// $\theta$–$x_b$ Schur derivative for both `GaussianBbLite` and `GammaBbLite`) into
    /// `(val, grad_theta, grad_eps_bb)`.
    pub(crate) fn accumulate_cell_postfit(
        &self,
        model: &Model,
        bb_sens: &[BbBinSens],
        cell: usize,
        val: &mut f64,
        grad_theta: &mut [f64],
        grad_eps_bb: &mut [f64],
    ) {
        let b = model.structure.cell_bin[cell];
        let (t, share) = (self.t_b[b], self.share[cell]);
        *val += self.y_raw[cell] + share * t * bb_sens[b].x;
        self.for_each_slope(model, Some(bb_sens), cell, |k, slope| {
            grad_theta[k] += slope;
        });
        if model.bb[b] && t > 0.0 && share > 0.0 {
            grad_eps_bb[b] += share * t;
        }
    }

    /// The post-fit Barlow–Beeston-lite sensitivity of every bin, for the yields the Jacobian was made at.
    pub(crate) fn mc_stat(&self, model: &Model) -> Vec<BbBinSens> {
        let of_bin =
            |(b, (&nu, &t)): (usize, (&f64, &f64))| model.bb_bin_sensitivity(b, nu, t, false);
        self.nu_b
            .iter()
            .zip(&self.t_b)
            .enumerate()
            .map(of_bin)
            .collect()
    }

    /// Assemble the dense `(n_cells x n_params)` exact analytic Jacobian for `diagnostics::jacobian`
    /// (`prefit = true`) or `diagnostics::effective_jacobian` (`prefit = false`, including exact
    /// profiled BB-lite Schur derivatives for both `GaussianBbLite` and `GammaBbLite`).
    pub(crate) fn effective_cell_jacobian(
        &self,
        model: &Model,
        bb_sens: &[BbBinSens],
        active_col: Option<&[bool]>,
        prefit: bool,
    ) -> DMatrix<f64> {
        let n_cells = model.structure.cells.len();
        let mut jacobian = DMatrix::zeros(n_cells, model.names.len());
        let sens = (!prefit).then_some(bb_sens);
        for i in 0..n_cells {
            self.for_each_slope(model, sens, i, |k, slope| {
                if active_col.is_none_or(|mask| mask[k]) {
                    jacobian[(i, k)] += slope;
                }
            });
        }
        jacobian
    }
}
