//! PDFs built from other PDFs, matching RooFit / CMS Combine:
//! - [`AddPdf`] (`RooAddPdf`: non-recursive fractions, recursive fractions, and extended yield sums)
//! - [`ProdPdf`] (`RooProdPdf`: 2D/3D factorized products, conditional $p(x|y)q(y)$ products, and same-observable products)
//! - [`VerticalInterpPdf`] (Combine's vertical morphing between arbitrary PDFs)

use crate::error::EngineError;
use crate::fit::Rng;

use super::binned::WeightedSegments;
use super::generic::{dedup_features, quad_error_to_engine};
use super::leaf::domain_1d;
use super::special::{
    adaptive_integrate_vec_typed, graded_mesh_edges_params, smooth_step_and_theta_deriv, QuadConfig,
};
use super::{
    add_scaled, normalized_value_and_grad, sorted_unique, with_small_buf, ActiveGrad, ParamRef, Pdf,
};

// ============================================================================
// AddPdf (RooAddPdf)
// ============================================================================

/// Combination mode for [`AddPdf`] (`RooAddPdf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddMode {
    /// $N$ PDFs with $N - 1$ fraction coefficients $f_0, \dots, f_{N-2}$.
    /// - `recursive == false`: $w_k = f_k$ ($k < N-1$), $w_{N-1} = 1 - \sum_{j=0}^{N-2} f_j$.
    /// - `recursive == true`: $w_k = f_k \prod_{j < k} (1 - f_j)$ ($k < N-1$), $w_{N-1} = \prod_{j=0}^{N-2} (1 - f_j)$.
    Fractions { recursive: bool },
    /// $N$ PDFs with $N$ explicit yield coefficients $\nu_0, \dots, \nu_{N-1}$.
    /// Normalized PDF is $\frac{\sum_k \nu_k p_k(x)}{\sum_k \nu_k}$; total expected yield is $\sum_k \nu_k$.
    Extended,
}

/// Mixture / extended sum PDF (`RooAddPdf`).
///
/// Matches exact RooFit semantics: each component PDF $p_k(x)$ is individually normalized on the
/// integration domain before combining with component weights $w_k$ (for [`Pdf::eval_norm_and_grad`],
/// [`Pdf::eval_log_norm_batch`], [`Pdf::bin_integrals_and_grad`], and [`Pdf::sample`]).
#[derive(Debug, Clone, PartialEq)]
pub struct AddPdf {
    pub pdfs: Vec<Pdf>,
    pub coeffs: Vec<ParamRef>,
    pub mode: AddMode,
}

impl AddPdf {
    /// Validate lengths and compute normalized component weights $w_k$ ($\sum_k w_k = 1$),
    /// plus `Some(total_yield)` in [`AddMode::Extended`] mode.
    pub fn component_weights(
        &self,
        cond_x: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Option<f64>), String> {
        let n = self.pdfs.len();
        if n == 0 {
            return Err("AddPdf requires at least 1 component PDF".into());
        }
        match self.mode {
            AddMode::Fractions { recursive } => {
                if self.coeffs.len() + 1 != n {
                    return Err(format!(
                        "AddPdf fraction mode expects {} coefficients for {} PDFs, got {}",
                        n - 1,
                        n,
                        self.coeffs.len()
                    ));
                }
                let mut weights = Vec::with_capacity(n);
                // What is left for the last component (`recursive`: also for each next one).
                let mut rem = 1.0_f64;
                let mut sum = 0.0_f64;
                for (k, c) in self.coeffs.iter().enumerate() {
                    let fk = c.eval_at(cond_x, params);
                    if !fk.is_finite() {
                        return Err(format!("AddPdf fraction {k} is non-finite: {fk}"));
                    }
                    weights.push(if recursive { rem * fk } else { fk });
                    rem *= 1.0 - fk;
                    sum += fk;
                }
                if !recursive {
                    if sum > 1.0 + 1e-5 {
                        return Err(format!(
                            "AddPdf plain fractions sum to {sum} (> 1.0 + 1e-5), making implicit last fraction negative ({})",
                            1.0 - sum
                        ));
                    }
                    rem = 1.0 - sum;
                }
                weights.push(rem);
                Ok((weights, None))
            }
            AddMode::Extended => {
                if self.coeffs.len() != n {
                    return Err(format!(
                        "AddPdf extended mode expects {n} yields for {n} PDFs, got {}",
                        self.coeffs.len()
                    ));
                }
                let mut yields = Vec::with_capacity(n);
                let mut total = 0.0_f64;
                for (k, c) in self.coeffs.iter().enumerate() {
                    let y = c.eval_at(cond_x, params);
                    if !y.is_finite() {
                        return Err(format!("AddPdf yield {k} is non-finite: {y}"));
                    }
                    yields.push(y);
                    total += y;
                }
                if total <= 0.0 {
                    return Err(format!(
                        "AddPdf total expected yield must be > 0, got {total}"
                    ));
                }
                let inv_tot = 1.0 / total;
                for y in &mut yields {
                    *y *= inv_tot;
                }
                Ok((yields, Some(total)))
            }
        }
    }

    /// Backpropagate $\frac{\partial}{\partial c} \bigl(\sum_k w_k(c) v_k\bigr)$
    /// into `grad_out` for all three [`AddMode`] variants.
    ///
    /// `mix_val` must equal $\sum_k w_k v_k$.
    pub(crate) fn accum_coeff_grads(
        &self,
        cond_x: &[f64],
        params: &[f64],
        comp_vals: &[f64],
        mix_val: f64,
        total_yield: Option<f64>,
        grad_out: &mut [f64],
    ) {
        if grad_out.is_empty() {
            return;
        }
        let n = self.pdfs.len();
        match self.mode {
            AddMode::Fractions { recursive: false } => {
                let v_last = comp_vals[n - 1];
                for (c, &vk) in self.coeffs.iter().zip(comp_vals.iter().take(n - 1)) {
                    c.accum_grad_at(cond_x, params, vk - v_last, grad_out);
                }
            }
            AddMode::Fractions { recursive: true } => {
                // Every fraction with what the fractions before it have left over.
                let fractions = self.coeffs.len();
                with_small_buf::<16, _>(2 * fractions, |buf| {
                    let (f_vals, remainders) = buf.split_at_mut(fractions);
                    let mut rem = 1.0_f64;
                    for (k, c) in self.coeffs.iter().enumerate() {
                        f_vals[k] = c.eval_at(cond_x, params);
                        remainders[k] = rem;
                        rem *= 1.0 - f_vals[k];
                    }
                    let mut r_next = comp_vals[n - 1];
                    for k in (0..fractions).rev() {
                        let df = remainders[k] * (comp_vals[k] - r_next);
                        self.coeffs[k].accum_grad_at(cond_x, params, df, grad_out);
                        r_next = f_vals[k] * comp_vals[k] + (1.0 - f_vals[k]) * r_next;
                    }
                });
            }
            AddMode::Extended => {
                if let Some(n_tot) = total_yield {
                    let inv_tot = 1.0 / n_tot;
                    for (c, &vk) in self.coeffs.iter().zip(comp_vals) {
                        c.accum_grad_at(cond_x, params, inv_tot * (vk - mix_val), grad_out);
                    }
                }
            }
        }
    }

    /// $\sum_k w_k v_k$, where `eval(pdf_k, grad)` returns $v_k$ and accumulates its gradient into
    /// the zeroed `grad`. The gradient of the sum at fixed weights is accumulated into `grad_out`,
    /// and the $v_k$ are written to `comp_vals`.
    fn weighted_sum(
        &self,
        weights: &[f64],
        comp_vals: &mut [f64],
        grad_out: &mut [f64],
        mut eval: impl FnMut(&Pdf, &mut [f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        let mut total = 0.0_f64;
        let mut stack = [0.0_f64; 32];
        let mut heap;
        let comp_grad: &mut [f64] = if grad_out.len() <= stack.len() {
            &mut stack[..grad_out.len()]
        } else {
            heap = vec![0.0_f64; grad_out.len()];
            &mut heap
        };
        for ((pdf, &weight), comp_val) in self.pdfs.iter().zip(weights).zip(comp_vals) {
            comp_grad.fill(0.0);
            *comp_val = eval(pdf, comp_grad)?;
            total += weight * *comp_val;
            add_scaled(grad_out, weight, comp_grad);
        }
        Ok(total)
    }

    /// [`Self::weighted_sum`] with the weights $\tilde{w}_k$, which are the yields $\nu_k$ in
    /// extended mode, and with their gradient.
    fn raw_weighted_sum(
        &self,
        raw_weights: &[f64],
        cond_x: &[f64],
        params: &[f64],
        grad_out: &mut [f64],
        eval: impl FnMut(&Pdf, &mut [f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        let mut comp_vals = vec![0.0_f64; self.pdfs.len()];
        let total = self.weighted_sum(raw_weights, &mut comp_vals, grad_out, eval)?;
        if self.mode == AddMode::Extended {
            for (c, &v) in self.coeffs.iter().zip(&comp_vals) {
                c.accum_grad_at(cond_x, params, v, grad_out);
            }
        } else {
            self.accum_coeff_grads(cond_x, params, &comp_vals, total, None, grad_out);
        }
        Ok(total)
    }

    /// Raw unnormalized combination $\sum_k \tilde{w}_k g_k(x)$ (with $\tilde{w}_k = w_k$ in fraction
    /// mode or $\tilde{w}_k = \nu_k$ in extended mode). Note that for RooFit-consistent normalized
    /// evaluation where each component is individually normalized, use [`Pdf::eval_norm_and_grad`].
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        let extended = self.mode == AddMode::Extended;
        let n = self.pdfs.len();
        if n == 0 || self.coeffs.len() + usize::from(!extended) != n {
            return 0.0;
        }
        let raw_weights = if extended {
            self.coeffs.iter().map(|c| c.eval_at(x, params)).collect()
        } else {
            match self.component_weights(x, params) {
                Ok((weights, _)) => weights,
                Err(_) => return f64::NAN,
            }
        };
        self.raw_weighted_sum(&raw_weights, x, params, grad_out, |pdf, g| {
            Ok(pdf.eval_unnorm_and_grad(x, params, g))
        })
        .unwrap_or(f64::NAN)
    }

    /// Raw integral of [`AddPdf::eval_unnorm_and_grad`] over `domain`: $\sum_k \tilde{w}_k Z_k$.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (mut weights, total_yield) = self.component_weights(cond_x, params)?;
        if let Some(total_yield) = total_yield {
            for w in &mut weights {
                *w *= total_yield;
            }
        }
        self.raw_weighted_sum(&weights, cond_x, params, grad_out, |pdf, g| {
            pdf.integral_and_grad_at(cond_x, domain, params, g)
        })
    }

    /// Exact RooFit normalized mixture evaluation $p(x) = \sum_k w_k p_k(x)$ and $\nabla_\theta p(x)$.
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        self.mix_normalized(x, params, grad_out, |pdf, g| {
            pdf.eval_norm_and_grad(x, domain, params, g)
        })
    }

    /// Mixture of the normalized densities `eval(pdf_k, grad)`.
    pub(super) fn mix_normalized(
        &self,
        x: &[f64],
        params: &[f64],
        grad_out: &mut [f64],
        eval: impl FnMut(&Pdf, &mut [f64]) -> Result<f64, String>,
    ) -> Result<f64, String> {
        let (weights, total_yield) = self.component_weights(x, params)?;
        with_small_buf::<16, _>(self.pdfs.len(), |densities| {
            let total = self.weighted_sum(&weights, densities, grad_out, eval)?;
            self.accum_coeff_grads(x, params, densities, total, total_yield, grad_out);
            Ok(total)
        })
    }

    /// [`Pdf::eval_log_norm_batch`] for this mixture.
    pub fn eval_log_norm_batch(
        &self,
        columns: &[&[f64]],
        domain: &[(f64, f64)],
        params: &[f64],
        weights: Option<&[f64]>,
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        Pdf::Add(self.clone()).eval_log_norm_batch(columns, domain, params, weights, grad_out)
    }

    /// Exact normalized bin probabilities $P_b = \sum_k w_k P_{k,b}$ and Jacobians.
    pub fn bin_integrals_and_grad(
        &self,
        edges: &[f64],
        params: &[f64],
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), String> {
        let (weights, total_yield) = self.component_weights(&[], params)?;
        let n_comp = self.pdfs.len();
        let n_bins = edges.len().saturating_sub(1);
        let n_params = params.len();

        let mut comp_probs = Vec::with_capacity(n_comp);
        let mut comp_grads = Vec::with_capacity(n_comp);
        for pdf in &self.pdfs {
            let (p, g) = pdf.bin_integrals_and_grad(edges, params)?;
            comp_probs.push(p);
            comp_grads.push(g);
        }

        let mut probs = vec![0.0_f64; n_bins];
        let mut grads = vec![vec![0.0_f64; n_params]; n_bins];
        let mut comp_b = vec![0.0_f64; n_comp];

        for b in 0..n_bins {
            let mut pb = 0.0_f64;
            for k in 0..n_comp {
                comp_b[k] = comp_probs[k][b];
                pb += weights[k] * comp_b[k];
                add_scaled(&mut grads[b], weights[k], &comp_grads[k][b]);
            }
            probs[b] = pb;
            self.accum_coeff_grads(&[], params, &comp_b, pb, total_yield, &mut grads[b]);
        }
        Ok((probs, grads))
    }

    /// Expected total event yield $\sum_k \nu_k$ and gradient if [`AddMode::Extended`], else `None`.
    pub fn expected_events_and_grad(&self, params: &[f64], grad_out: &mut [f64]) -> Option<f64> {
        if self.mode != AddMode::Extended {
            return None;
        }
        let mut total = 0.0_f64;
        for c in &self.coeffs {
            total += c.eval_at(&[], params);
            if !grad_out.is_empty() {
                c.accum_grad_at(&[], params, 1.0, grad_out);
            }
        }
        Some(total)
    }

    /// Exact mixture sampling: draw component counts/assignments from $w_k$, then sample each component.
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let (weights, _) = self.component_weights(&[], params)?;
        for (k, &w) in weights.iter().enumerate() {
            if w < -1e-12 {
                return Err(format!(
                    "AddPdf component {k} has negative weight {w} for sampling"
                ));
            }
        }
        let components = WeightedSegments::new(
            weights.iter().copied().enumerate(),
            "AddPdf weights sum to zero for sampling",
        )?;

        // Draw component assignment per event so event order stays i.i.d.
        let mut counts = vec![0usize; weights.len()];
        let mut assign = Vec::with_capacity(n);
        for _ in 0..n {
            let k = *components.draw(rng);
            counts[k] += 1;
            assign.push(k);
        }

        let n_obs = domain.len();
        let mut comp_samples = Vec::with_capacity(weights.len());
        for (k, &cnt) in counts.iter().enumerate() {
            if cnt > 0 {
                comp_samples.push(self.pdfs[k].sample(domain, params, cnt, rng)?);
            } else {
                comp_samples.push(vec![Vec::new(); n_obs]);
            }
        }

        let mut cursors = vec![0usize; weights.len()];
        let mut out = vec![Vec::with_capacity(n); n_obs];
        for k in assign {
            let pos = cursors[k];
            cursors[k] += 1;
            for oi in 0..n_obs {
                out[oi].push(comp_samples[k][oi][pos]);
            }
        }
        Ok(out)
    }
}

// ============================================================================
// ProdPdf (RooProdPdf)
// ============================================================================

/// Single factor inside [`ProdPdf`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProdFactor {
    /// Component PDF.
    pub pdf: Pdf,
    /// If `Some(obs_indices)`, this factor is conditional (normalized ONLY over `obs_indices`,
    /// holding all other observables in `x` fixed, matching `RooFit::Conditional`).
    /// If `None`, normalized over all of its own observables (standard factorized product).
    pub conditional_obs: Option<Vec<usize>>,
}

impl ProdFactor {
    /// Density normalized over the factor's own (or only its conditional) observables.
    fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        match &self.conditional_obs {
            None => self.pdf.eval_norm_and_grad(x, domain, params, grad_out),
            Some(cobs) => self
                .pdf
                .eval_norm_conditional_and_grad(x, cobs, domain, params, grad_out),
        }
    }
}

/// Product PDF (`RooProdPdf`) supporting:
/// 1. Multi-dimensional factorized products $\prod_k p_k(\vec{x}_k)$ with exact factored normalization $\prod_k Z_k$,
/// 2. Conditional products $p(x \mid y; \theta) \cdot q(y; \theta)$ (e.g. $m_{4\ell} \mid \sigma_m$),
/// 3. Overlapping same-observable products $g_1(x) \cdot g_2(x)$ normalized via adaptive quadrature.
///
/// **Dimensional limits:** Overlapping same-observable factor groups and conditional sampling
/// support 1D shared/conditional observables only (multi-dimensional overlap returns `Err`).
#[derive(Debug, Clone, PartialEq)]
pub struct ProdPdf {
    pub factors: Vec<ProdFactor>,
}

/// Connected component of [`ProdFactor`]s sharing normalized observable indices.
pub(crate) struct ProdFactorGroup {
    pub(crate) factor_indices: Vec<usize>,
    /// Sorted, deduplicated union of normalized observable indices for this group.
    pub(crate) norm_obs: Vec<usize>,
    /// Whether any factor in this group depends on an observable outside `norm_obs`.
    pub(crate) depends_on_other_obs: bool,
}

impl ProdFactorGroup {
    /// The one observable shared by an overlapping group; `action` names what needs it.
    fn shared_obs(&self, action: &str) -> Result<usize, String> {
        match *self.norm_obs {
            [obs_idx] => Ok(obs_idx),
            _ => Err(format!(
                "overlapping ProdPdf {action} supports 1D shared normalized observable, got {} observables",
                self.norm_obs.len()
            )),
        }
    }
}

impl ProdPdf {
    /// Construct a purely factorized product (`conditional_obs: None` for all factors).
    pub fn factorized(pdfs: Vec<Pdf>) -> Self {
        Self {
            factors: pdfs
                .into_iter()
                .map(|pdf| ProdFactor {
                    pdf,
                    conditional_obs: None,
                })
                .collect(),
        }
    }

    /// Construct a general product with explicit conditional specifications.
    pub fn new(factors: Vec<ProdFactor>) -> Self {
        Self { factors }
    }

    /// Normalized observable indices for a single factor:
    /// - When `conditional_obs` is `None`: all observables referenced by the factor PDF.
    /// - When `conditional_obs` is `Some(cobs)`: for any 1D leaf PDF (whose `integral_and_grad_at`
    ///   always integrates exclusively over its own `obs_idx`), returns `[obs_idx]` regardless of
    ///   whether `cobs` listed the normalized observable (RooFit API) or the conditioning variable
    ///   (declarative TOML); for `GenericPdf`, uses `cobs`; for `AddPdf`/`ProdPdf`, recurses.
    fn factor_norm_obs(f: &ProdFactor) -> Vec<usize> {
        fn cond_norm_obs(pdf: &Pdf, cobs: &[usize]) -> Vec<usize> {
            if let Some(obs_idx) = pdf.own_obs() {
                return vec![obs_idx];
            }
            match pdf {
                Pdf::Uniform(p) => sorted_unique(p.obs_indices.clone()),
                Pdf::FastVerticalInterpHist2D(p) if p.conditional => vec![p.obs_y],
                Pdf::ParametricShapeBin(p) => cond_norm_obs(&p.pdf, cobs),
                Pdf::Add(a) => sorted_unique(
                    a.pdfs
                        .iter()
                        .flat_map(|child| cond_norm_obs(child, cobs))
                        .collect(),
                ),
                _ => sorted_unique(cobs.to_vec()),
            }
        }
        match &f.conditional_obs {
            Some(cobs) => cond_norm_obs(&f.pdf, cobs),
            None => match &f.pdf {
                Pdf::FastVerticalInterpHist2D(p) if p.conditional => vec![p.obs_y],
                _ => f.pdf.observables(),
            },
        }
    }

    /// Returns true if ALL factors (both unconditional and conditional) have pairwise-disjoint
    /// normalized observable sets.
    pub(crate) fn normalized_obs_disjoint(&self) -> bool {
        let mut seen = Vec::new();
        for f in &self.factors {
            for o in Self::factor_norm_obs(f) {
                if seen.contains(&o) {
                    return false;
                }
                seen.push(o);
            }
        }
        true
    }

    /// Partition `self.factors` into connected components sharing normalized observables,
    /// validating that cross-group conditional dependencies are acyclic.
    pub(crate) fn factor_groups(&self) -> Result<Vec<ProdFactorGroup>, String> {
        let n = self.factors.len();
        let norm_sets: Vec<Vec<usize>> = self.factors.iter().map(Self::factor_norm_obs).collect();
        let all_sets: Vec<Vec<usize>> = self.factors.iter().map(|f| f.pdf.observables()).collect();

        // Union-find over factor indices sharing any normalized observable.
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for i in 0..n {
            for j in (i + 1)..n {
                if norm_sets[i].iter().any(|o| norm_sets[j].contains(o)) {
                    let ri = find(&mut parent, i);
                    let rj = find(&mut parent, j);
                    if ri != rj {
                        if ri < rj {
                            parent[rj] = ri;
                        } else {
                            parent[ri] = rj;
                        }
                    }
                }
            }
        }

        let mut root_to_group: Vec<Option<usize>> = vec![None; n];
        let mut groups: Vec<ProdFactorGroup> = Vec::new();
        for (i, norm_i) in norm_sets.iter().enumerate() {
            let r = find(&mut parent, i);
            let g_idx = match root_to_group[r] {
                Some(idx) => idx,
                None => {
                    let idx = groups.len();
                    root_to_group[r] = Some(idx);
                    groups.push(ProdFactorGroup {
                        factor_indices: Vec::new(),
                        norm_obs: Vec::new(),
                        depends_on_other_obs: false,
                    });
                    idx
                }
            };
            groups[g_idx].factor_indices.push(i);
            groups[g_idx].norm_obs.extend_from_slice(norm_i);
        }

        for g in &mut groups {
            g.norm_obs = sorted_unique(std::mem::take(&mut g.norm_obs));
            g.depends_on_other_obs = g
                .factor_indices
                .iter()
                .any(|&fi| all_sets[fi].iter().any(|o| !g.norm_obs.contains(o)));
        }

        // Verify acyclic cross-group conditioning dependencies via Kahn's algorithm.
        let ng = groups.len();
        if ng > 1 {
            let mut indeg = vec![0usize; ng];
            let mut adj = vec![Vec::new(); ng];
            for a in 0..ng {
                for b in 0..ng {
                    if a == b {
                        continue;
                    }
                    // Group `a` depends on group `b` if a factor in `a` uses an observable normalized by `b`.
                    let a_uses_b = groups[a]
                        .factor_indices
                        .iter()
                        .any(|&fi| all_sets[fi].iter().any(|o| groups[b].norm_obs.contains(o)));
                    if a_uses_b {
                        adj[b].push(a);
                        indeg[a] += 1;
                    }
                }
            }
            let mut queue: Vec<usize> = (0..ng).filter(|&i| indeg[i] == 0).collect();
            let mut visited = 0usize;
            while let Some(u) = queue.pop() {
                visited += 1;
                for &v in &adj[u] {
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        queue.push(v);
                    }
                }
            }
            if visited < ng {
                return Err(
                    "cyclic observable dependency between conditional ProdPdf factors".into(),
                );
            }
        }

        Ok(groups)
    }

    /// Evaluate the unnormalized product of factors in an overlapping group `g` (using component-normalized
    /// evaluation for nested composite factors like `AddPdf` so RooFit mixture weights are respected).
    pub(crate) fn eval_group_unnorm_and_grad(
        &self,
        g: &ProdFactorGroup,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        product_and_grad(g.factor_indices.len(), grad_out, |k, grad| {
            let f = &self.factors[g.factor_indices[k]];
            match &f.pdf {
                Pdf::Add(_)
                | Pdf::Prod(_)
                | Pdf::ParametricShapeBin(_)
                | Pdf::FftConv(_)
                | Pdf::SumTwoExp(_)
                | Pdf::FastVerticalInterpHist2D(_) => f.eval_norm_and_grad(x, domain, params, grad),
                _ => Ok(f.pdf.eval_unnorm_and_grad(x, params, grad)),
            }
        })
    }

    /// Numerically integrate an overlapping 1D factor group `g` over its shared normalized
    /// observable `oi`, holding any conditioning observables in `cond_x` fixed, using graded
    /// recursive feature breakpoints and purely relative adaptive GK15 quadrature.
    pub(crate) fn integrate_group_1d(
        &self,
        g: &ProdFactorGroup,
        oi: usize,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, oi)?;
        let factors: Vec<&Pdf> = g
            .factor_indices
            .iter()
            .map(|&fi| &self.factors[fi].pdf)
            .collect();
        let mesh = feature_mesh((lo, hi), &factors, oi, cond_x, domain, params);
        let mut active = Vec::new();
        for pdf in factors {
            pdf.collect_params(&mut active);
        }
        let mut grad = ActiveGrad::new(active, grad_out.len());
        let mut x = vec![0.0_f64; domain.len().max(cond_x.len()).max(oi + 1)];
        x[..cond_x.len()].copy_from_slice(cond_x);

        let cfg = QuadConfig::relative(1e-10, 18);
        let mut eval_err: Option<String> = None;
        let integral = adaptive_integrate_vec_typed(lo, hi, grad.len(), cfg, &mesh, |xv, out| {
            x[oi] = xv;
            grad.gather(out, |full| {
                self.eval_group_unnorm_and_grad(g, &x, domain, params, full)
                    .unwrap_or_else(|e| {
                        eval_err.get_or_insert(e);
                        f64::NAN
                    })
            })
        });
        if let Some(e) = eval_err {
            return Err(e);
        }
        let (z, derivs) = integral.map_err(|e| EngineError::from(e).to_string())?;
        grad.scatter(&derivs, grad_out);
        Ok(z)
    }

    /// Exact product-rule evaluation of $\prod_k g_k(x)$ and its gradient (handles zero factors without 0/0).
    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        product_and_grad(self.factors.len(), grad_out, |k, grad| {
            Ok(self.factors[k].pdf.eval_unnorm_and_grad(x, params, grad))
        })
        .unwrap_or(f64::NAN)
    }

    /// Integral of [`ProdPdf`]:
    /// - Disjoint factors: exact product of unconditional $Z_k$ (conditional singletons integrate to 1).
    /// - Overlapping 1D groups: integrates $\prod_{k \in G} g_k(x)$ via graded adaptive GK15.
    /// - Overlapping conditional groups require conditioning observable values in `cond_x`; returns
    ///   an explicit error if conditioning values are missing or if overlap spans >1 observable.
    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let groups = self.factor_groups()?;
        product_and_grad(groups.len(), grad_out, |k, grad| {
            let g = &groups[k];
            if let [fi] = *g.factor_indices {
                let f = &self.factors[fi];
                return match f.conditional_obs {
                    None => f.pdf.integral_and_grad_at(cond_x, domain, params, grad),
                    Some(_) => Ok(1.0),
                };
            }
            let oi = g.shared_obs("integration")?;
            if g.depends_on_other_obs {
                // Verify all conditioning observables for this overlapping group are present and finite.
                for &fi in &g.factor_indices {
                    for o in self.factors[fi].pdf.observables() {
                        if o != oi && !cond_x.get(o).is_some_and(|v| v.is_finite()) {
                            return Err(format!(
                                "cannot compute x-independent integral of ProdPdf with overlapping conditional factors on observable {oi} (missing conditioning observable {o})"
                            ));
                        }
                    }
                }
            }
            self.integrate_group_1d(g, oi, cond_x, domain, params, grad)
        })
    }

    /// Exact normalized evaluation of `ProdPdf` (factorized, conditional, overlapping unconditional,
    /// or overlapping conditional + unconditional factors).
    pub fn eval_norm_and_grad(
        &self,
        x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        if self.normalized_obs_disjoint() {
            return product_and_grad(self.factors.len(), grad_out, |k, grad| {
                self.factors[k].eval_norm_and_grad(x, domain, params, grad)
            });
        }

        // Connected-component group normalization: each group sharing normalized observables is
        // normalized jointly (at fixed conditioning values x for conditional groups).
        let groups = self.factor_groups()?;
        product_and_grad(groups.len(), grad_out, |k, grad| {
            let g = &groups[k];
            if let [fi] = *g.factor_indices {
                return self.factors[fi].eval_norm_and_grad(x, domain, params, grad);
            }
            let oi = g.shared_obs("evaluation")?;
            normalized_value_and_grad(
                grad,
                "overlapping ProdPdf group has non-positive integral",
                |gx| self.eval_group_unnorm_and_grad(g, x, domain, params, gx),
                |gz| self.integrate_group_1d(g, oi, x, domain, params, gz),
            )
        })
    }

    /// Sample from `ProdPdf` (factorized, conditional in dependency order, or 1D overlapping).
    pub fn sample(
        &self,
        domain: &[(f64, f64)],
        params: &[f64],
        n: usize,
        rng: &mut Rng,
    ) -> Result<Vec<Vec<f64>>, String> {
        let n_obs = domain.len();
        if self.factors.is_empty() {
            return Ok(vec![vec![0.0; n]; n_obs]);
        }
        if !self.normalized_obs_disjoint() {
            // Overlapping 1D product: sample via `eval_group_unnorm_and_grad` so nested composite
            // factors (such as `AddPdf`) use component-normalized mixture weights matching the
            // likelihood (PDF-20).
            let groups = self.factor_groups()?;
            let mut obs = Vec::new();
            for f in &self.factors {
                f.pdf.collect_obs(&mut obs);
                obs.extend(f.conditional_obs.iter().flatten());
            }
            let obs = sorted_unique(obs);
            if obs.len() != 1 || groups.len() != 1 || groups[0].norm_obs.len() != 1 {
                return Err(
                    "overlapping ProdPdf sampling only supports 1D shared observable".into(),
                );
            }
            let group = &groups[0];
            let oi = group.norm_obs[0];
            let (lo, hi) = domain_1d(domain, oi)?;
            let mut bps = Vec::new();
            for f in &self.factors {
                bps.extend(f.pdf.sampling_hints(&[], params));
            }
            let mut x_buf = vec![0.0_f64; n_obs];
            let mut eval_err: Option<String> = None;
            let vals = super::sample_1d_rejection(lo, hi, &bps, n, rng, |xv| {
                if eval_err.is_some() {
                    return 0.0;
                }
                x_buf[oi] = xv;
                match self.eval_group_unnorm_and_grad(group, &x_buf, domain, params, &mut []) {
                    Ok(v) => v,
                    Err(e) => {
                        eval_err = Some(e);
                        0.0
                    }
                }
            })?;
            if let Some(e) = eval_err {
                return Err(e);
            }
            let mut out = vec![vec![0.0; n]; n_obs];
            out[oi] = vals;
            return Ok(out);
        }

        let mut out = vec![vec![0.0; n]; n_obs];
        let mut sampled_obs = vec![false; n_obs];

        // 1. Sample unconditional factors first.
        for f in &self.factors {
            if f.conditional_obs.is_none() {
                let cols = f.pdf.sample(domain, params, n, rng)?;
                for oi in f.pdf.observables() {
                    if oi < n_obs {
                        out[oi] = cols[oi].clone();
                        sampled_obs[oi] = true;
                    }
                }
            }
        }

        // 2. Sample conditional factors in topological dependency order.
        let mut pending: Vec<&ProdFactor> = self
            .factors
            .iter()
            .filter(|f| f.conditional_obs.is_some())
            .collect();
        let mut cond_x = vec![0.0_f64; n_obs];
        while !pending.is_empty() {
            let mut progressed = false;
            let mut next_pending = Vec::new();
            for f in pending {
                let cobs = f.conditional_obs.as_deref().unwrap_or(&[]);
                let all_obs = f.pdf.observables();
                let deps_ready = all_obs
                    .iter()
                    .all(|&oi| cobs.contains(&oi) || (oi < n_obs && sampled_obs[oi]));
                if !deps_ready {
                    next_pending.push(f);
                    continue;
                }
                progressed = true;
                if cobs.len() != 1 {
                    return Err(format!(
                        "conditional ProdPdf sampling supports 1D conditional observable, got {}",
                        cobs.len()
                    ));
                }
                let target_obs = cobs[0];
                let (lo, hi) = domain_1d(domain, target_obs)?;
                for e in 0..n {
                    for (dst, col) in cond_x.iter_mut().zip(&out) {
                        *dst = col[e];
                    }
                    let draws = f.pdf.sample_1d_at(&cond_x, lo, hi, params, 1, rng)?;
                    out[target_obs][e] = draws[0];
                }
                if target_obs < n_obs {
                    sampled_obs[target_obs] = true;
                }
            }
            if !progressed {
                return Err(
                    "cyclic or unresolved observable dependency in conditional ProdPdf".into(),
                );
            }
            pending = next_pending;
        }
        Ok(out)
    }
}

/// $\prod_k v_k$ over `n` factors, where `eval(k, grad)` returns $v_k$ and accumulates its gradient
/// into the zeroed `grad`. The gradient $\sum_k (\prod_{j \neq k} v_j) \nabla v_k$ is accumulated
/// into `grad_out` without division, so that factors may vanish.
fn product_and_grad(
    n: usize,
    grad_out: &mut [f64],
    mut eval: impl FnMut(usize, &mut [f64]) -> Result<f64, String>,
) -> Result<f64, String> {
    if grad_out.is_empty() {
        let mut product = 1.0_f64;
        for k in 0..n {
            product *= eval(k, &mut [])?;
        }
        return Ok(product);
    }
    let mut factors = Vec::with_capacity(n);
    let mut before = 1.0_f64;
    for k in 0..n {
        let mut grad = vec![0.0_f64; grad_out.len()];
        let val = eval(k, &mut grad)?;
        factors.push((before, val, grad));
        before *= val;
    }
    let mut after = 1.0_f64;
    for (before, val, grad) in factors.iter().rev() {
        let others = before * after;
        if others != 0.0 {
            add_scaled(grad_out, others, grad);
        }
        after *= val;
    }
    Ok(after)
}

/// Quadrature mesh for a density built from `parts`, graded around the features of every part so
/// that tails beyond ±3σ are resolved accurately.
fn feature_mesh(
    (lo, hi): (f64, f64),
    parts: &[&Pdf],
    obs_idx: usize,
    cond_x: &[f64],
    domain: &[(f64, f64)],
    params: &[f64],
) -> Vec<f64> {
    let mut features = Vec::new();
    let mut breakpoints = Vec::new();
    for pdf in parts {
        features.extend(pdf.features_at(obs_idx, cond_x, domain, params));
        breakpoints.extend(pdf.breakpoints_at(obs_idx, cond_x, domain, params));
    }
    dedup_features(&mut features);
    graded_mesh_edges_params(lo, hi, 32, &features, &breakpoints, 0.5, 12.0, 1.4)
}

// ============================================================================
// VerticalInterpPdf (Combine VerticalInterpPdf over arbitrary child PDFs)
// ============================================================================

/// General vertical interpolation combinator matching CMS Combine's `VerticalInterpPdf`:
/// morphs a nominal PDF $f_0(x)$ with pairs of $(f^+_k(x), f^-_k(x))$ variation PDFs controlled
/// by morphing nuisances $\theta_k$, with exact analytic gradients and adaptive quadrature.
#[derive(Debug, Clone, PartialEq)]
pub struct VerticalInterpPdf {
    pub obs_idx: usize,
    pub nominal: Box<Pdf>,
    /// `(theta, up_pdf, down_pdf)` per morphing nuisance parameter.
    pub morphs: Vec<(ParamRef, Pdf, Pdf)>,
    /// Quadratic/smooth transition half-width (`_quadraticRegion`, `0` = piecewise linear).
    pub quadratic_region: f64,
    /// Morphing mode (`>= 0`: additive; `< 0`: log-multiplicative).
    pub quadratic_algo: i32,
    /// Lower density floor (`_pdfFloorVal`, default `1e-15`).
    pub pdf_floor: f64,
}

impl VerticalInterpPdf {
    pub fn validate(&self) -> Result<(), String> {
        if !self.quadratic_region.is_finite() || self.quadratic_region < 0.0 {
            return Err(format!(
                "VerticalInterpPdf: quadratic_region must be finite and >= 0, got {}",
                self.quadratic_region
            ));
        }
        if !self.pdf_floor.is_finite() || self.pdf_floor < 0.0 {
            return Err(format!(
                "VerticalInterpPdf: pdf_floor must be finite and >= 0, got {}",
                self.pdf_floor
            ));
        }
        if !matches!(self.quadratic_algo, -1 | 0 | 1 | 2 | 6 | 100 | 101 | 102) {
            return Err(format!(
                "VerticalInterpPdf: unsupported quadratic_algo {} (supported: -1, 0, 1, 2, 6, 100, 101, 102)",
                self.quadratic_algo
            ));
        }
        Ok(())
    }

    /// Map Combine's `100+algo` (`_forceNumInt = true`) codes onto the base interpolation mode.
    #[inline]
    fn effective_algo(&self) -> i32 {
        match self.quadratic_algo {
            100 => 0,
            101 => 1,
            102 => 2,
            other => other,
        }
    }

    #[inline]
    fn smooth_step_and_deriv(theta: f64, region: f64, algo: i32) -> (f64, f64) {
        if algo == 0 && region > 0.0 && theta.abs() < region {
            let u = theta / region;
            (u, 2.0 * u)
        } else {
            smooth_step_and_theta_deriv(theta, region)
        }
    }

    pub fn eval_unnorm_and_grad(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> f64 {
        self.eval_above_floor(x, params, grad_out)
            .unwrap_or(self.pdf_floor)
    }

    /// The morphed density, or `None` (and no gradient) where the floor replaces it.
    fn eval_above_floor(&self, x: &[f64], params: &[f64], grad_out: &mut [f64]) -> Option<f64> {
        let ng = grad_out.len();
        let mut g0 = vec![0.0_f64; ng];
        let f0 = self.nominal.eval_unnorm_and_grad(x, params, &mut g0);
        if !f0.is_finite() {
            return None;
        }
        // The multiplicative morph is a sum in the logarithm of the density.
        let multiplicative = self.quadratic_algo == -1 && !self.morphs.is_empty();
        if multiplicative && f0 <= 0.0 {
            return None;
        }
        let (mut sum, mut dsum_df0) = if multiplicative {
            (f0.ln(), 1.0 / f0)
        } else {
            (f0, 1.0)
        };
        // Gradient of `sum` at fixed nominal density.
        let mut sum_grad = vec![0.0_f64; ng];
        let mut gu = vec![0.0_f64; ng];
        let mut gd = vec![0.0_f64; ng];
        for (theta_ref, up_pdf, dn_pdf) in &self.morphs {
            let th = theta_ref.eval_at(x, params);
            if multiplicative && !th.is_finite() {
                return None;
            }
            gu.fill(0.0);
            gd.fill(0.0);
            let term = if multiplicative {
                let up = |g: &mut [f64]| up_pdf.eval_unnorm_and_grad(x, params, g);
                let dn = |g: &mut [f64]| dn_pdf.eval_unnorm_and_grad(x, params, g);
                if th == 0.0 {
                    if ng == 0 {
                        continue;
                    }
                    MorphTerm::at_multiplicative_kink(f0, up(&mut []), dn(&mut []))
                } else if th > 0.0 {
                    let fu = up(&mut gu);
                    if !fu.is_finite() || fu <= 0.0 {
                        return None;
                    }
                    MorphTerm::multiplicative(th, f0, fu)
                } else {
                    let fd = dn(&mut gd);
                    if !fd.is_finite() || fd <= 0.0 {
                        continue;
                    }
                    MorphTerm::multiplicative(th, f0, fd)
                }
            } else {
                let fu = up_pdf.eval_unnorm_and_grad(x, params, &mut gu);
                let fd = dn_pdf.eval_unnorm_and_grad(x, params, &mut gd);
                self.additive_term(th, f0, fu, fd)
            };
            sum += term.value;
            if term.d_theta != 0.0 && term.d_theta.is_finite() {
                theta_ref.accum_grad_at(x, params, term.d_theta, &mut sum_grad);
            }
            match (term.w_up != 0.0, term.w_down != 0.0) {
                (true, true) => {
                    for ((dst, du), dd) in sum_grad.iter_mut().zip(&gu).zip(&gd) {
                        *dst += term.w_up * du + term.w_down * dd;
                    }
                }
                (true, false) => add_scaled(&mut sum_grad, term.w_up, &gu),
                (false, true) => add_scaled(&mut sum_grad, term.w_down, &gd),
                (false, false) => {}
            }
            dsum_df0 -= term.w_nominal;
        }
        let (val, dval_dsum) = if multiplicative {
            let val = sum.clamp(-700.0, 700.0).exp();
            (val, val)
        } else {
            (sum, 1.0)
        };
        if val <= self.pdf_floor || !val.is_finite() {
            return None;
        }
        for ((dst, d), d0) in grad_out.iter_mut().zip(&sum_grad).zip(&g0) {
            *dst += dval_dsum * (d + dsum_df0 * d0);
        }
        Some(val)
    }

    /// Contribution of one morph to the additive interpolation between the densities.
    fn additive_term(&self, th: f64, f0: f64, fu: f64, fd: f64) -> MorphTerm {
        let r = self.quadratic_region;
        let algo = self.effective_algo();
        let (value, d_theta, w_up, w_down) = if algo != 1 {
            let (h, d_th_h) = Self::smooth_step_and_deriv(th, r, algo);
            let hi = fu - f0;
            let lo = fd - f0;
            let diff = hi - lo;
            let sum = hi + lo;
            (
                0.5 * th * (diff + h * sum),
                0.5 * (diff + d_th_h * sum),
                0.5 * th * (1.0 + h),
                0.5 * th * (h - 1.0),
            )
        } else if r > 0.0 && th.abs() < r {
            // Exact CMS Combine v10.3.1 `VerticalInterpPdf::_quadraticAlgo == 1`:
            // for |th| < R, c_up = (R + th)^2 / (4 R), c_dn = (R - th)^2 / (4 R),
            // c_cen = -c_up - c_dn; outside |th| >= R, linear extrapolation.
            let rp = r + th;
            let rm = r - th;
            let c_up = (rp * rp) / (4.0 * r);
            let c_dn = (rm * rm) / (4.0 * r);
            let c_cen = -c_up - c_dn;
            (
                c_up * fu + c_dn * fd + c_cen * f0,
                (rp * (fu - f0) - rm * (fd - f0)) / (2.0 * r),
                c_up,
                c_dn,
            )
        } else if th > 0.0 {
            (th * (fu - f0), fu - f0, th, 0.0)
        } else if th < 0.0 {
            (th * (f0 - fd), f0 - fd, 0.0, -th)
        } else {
            (0.0, 0.5 * (fu - fd), 0.0, 0.0)
        };
        MorphTerm {
            value,
            d_theta,
            w_up,
            w_down,
            w_nominal: w_up + w_down,
        }
    }

    pub fn integral_and_grad_at(
        &self,
        cond_x: &[f64],
        domain: &[(f64, f64)],
        params: &[f64],
        grad_out: &mut [f64],
    ) -> Result<f64, String> {
        let (lo, hi) = domain_1d(domain, self.obs_idx)?;
        let mut parts: Vec<&Pdf> = vec![&self.nominal];
        let mut active = Vec::new();
        for (theta_ref, up_pdf, dn_pdf) in &self.morphs {
            parts.extend([up_pdf, dn_pdf]);
            theta_ref.collect_params(&mut active);
        }
        let mesh = feature_mesh((lo, hi), &parts, self.obs_idx, cond_x, domain, params);
        for pdf in parts {
            pdf.collect_params(&mut active);
        }
        let mut grad = ActiveGrad::new(active, grad_out.len());
        let mut x = vec![0.0_f64; cond_x.len().max(self.obs_idx + 1)];
        x[..cond_x.len()].copy_from_slice(cond_x);

        let cfg = QuadConfig::relative(1e-10, 18);
        let (z, derivs) =
            adaptive_integrate_vec_typed(lo, hi, grad.len(), cfg, &mesh, |xv, out| {
                x[self.obs_idx] = xv;
                grad.gather(out, |full| self.eval_unnorm_and_grad(&x, params, full))
            })
            .map_err(|e| {
                let context = format!("VerticalInterpPdf quadrature failed on [{lo}, {hi}]");
                quad_error_to_engine(e, context).to_string()
            })?;
        grad.scatter(&derivs, grad_out);
        Ok(z)
    }
}

/// Contribution of one morphing nuisance to a [`VerticalInterpPdf`], and its derivatives.
struct MorphTerm {
    value: f64,
    d_theta: f64,
    /// Derivatives in the densities of the up and down variations.
    w_up: f64,
    w_down: f64,
    /// Minus the derivative in the nominal density.
    w_nominal: f64,
}

impl MorphTerm {
    /// Exact CMS Combine v10.3.1 `VerticalInterpPdf::_quadraticAlgo == -1` (used by `shapeN`
    /// on `RooAbsPdf` shapes): multiplicative `f0 * prod_k (th > 0 ? fUp/f0 : f0/fDn)^|th|`
    /// with no smoothing region. `f` is the density on the side of `th`; note that
    /// `(f0 / fDn)^|th| = (fDn / f0)^th` for `th < 0`.
    fn multiplicative(th: f64, f0: f64, f: f64) -> Self {
        let log_r = (f / f0).ln();
        let weight = th / f;
        Self {
            value: th * log_r,
            d_theta: log_r,
            w_up: if th > 0.0 { weight } else { 0.0 },
            w_down: if th > 0.0 { 0.0 } else { weight },
            w_nominal: th / f0,
        }
    }

    /// The multiplicative morph at `th = 0`, with the mean of both one-sided derivatives.
    fn at_multiplicative_kink(f0: f64, fu: f64, fd: f64) -> Self {
        let log_ratio = |f: f64| {
            if f.is_finite() && f > 0.0 {
                (f / f0).ln()
            } else {
                0.0
            }
        };
        Self {
            value: 0.0,
            d_theta: 0.5 * (log_ratio(fu) + log_ratio(fd)),
            w_up: 0.0,
            w_down: 0.0,
            w_nominal: 0.0,
        }
    }
}
