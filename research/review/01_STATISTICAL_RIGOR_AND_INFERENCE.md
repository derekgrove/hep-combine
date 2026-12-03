# Independent Statistical Rigor & Inference Audit of `combine-fit v0.5.0`

**Reviewer Persona:** Independent External Reviewer — Mathematical Statistician & Inference Theorist  
**Target Codebase:** `combine-fit v0.5.0` (`/Users/derekgrove/Code/combine-fit`, `wave-2`)  
**Scope:** Core likelihood & constraints (`src/model.rs`, `src/fit.rs`, `src/lbfgs.rs`), asymptotics (`src/stats.rs`), exact toy engines (`src/toys/{mod,test_stats,hybrid_new,feldman_cousins,lee}.rs`), unfolding (`src/unfolding.rs`), transfer/ABCD (`src/transfer.rs`), diagnostics & shapes (`src/diagnostics.rs`, `src/postfit_shapes.rs`, `src/impacts.rs`, `src/pulls.rs`, `src/zscore.rs`, `src/robust_hesse.rs`), multi-POI profiling (`src/multidim.rs`), and CLI statistical wiring (`src/combine_cli.rs`).  
**Epistemic Standard:** Every defect is verified directly against line-numbered Rust source code and proved mathematically; every "beyond-Combine" upgrade explicitly preserves strict Vanilla CMS Combine `v11.1.0`/`main` parity under `combine-fit combine` / `--strict-combine`.

---

## Executive Summary

`combine-fit v0.5.0` is an impressive pure-Rust statistical engine: exact analytic gradients, damped Newton polishing, deterministic parallel `rayon` toy streams, fixed `compatAsym` / linear-impact formulas, and clean Schur-complement freeze conditioning already eliminate dozens of Combine's worst RooFit/Minuit defects.

However, a deep mathematical audit reveals **7 concrete, high-impact bugs and numerical/statistical flaws in `v0.5.0`** (including 5 `P0` defects that silently return mathematically wrong uncertainties, wrong gradients, wrong expected limits, wrong 2D confidence contours, or truncated MC error bars), alongside **9 major statistical frontiers** where Vanilla CMS Combine made dated 1990s–2010s physicist compromises that `combine-fit` is uniquely positioned to transcend decisively.

### Master Findings Table

| ID | Title | Category | Priority | Effort | Horizon | Primary Location(s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **[REV-STAT-01](#rev-stat-01)** | Broken Analytic Gradient on Zero-Count Pinned BB-Lite Bins & Zero-Boundary Poisson `cell_stats` | `BUG / HARDENING` | **P0** | `S` | `Pre-Wave-3` | `src/model.rs:1855-1914, 2049-2055` |
| **[REV-STAT-02](#rev-stat-02)** | Broken Linear Yield Uncertainty Propagation: Missing BB-Lite Cross-Covariance (+32% Error), Ignored `YieldScale` in `jacobian()`, and Blinded SR Data Leakage | `BUG / HARDENING` | **P0** | `M` | `Pre-Wave-3` | `src/diagnostics.rs:40-95, 638-650, 955-1055`; `src/postfit_shapes.rs:552-556` |
| **[REV-STAT-03](#rev-stat-03)** | Expected-Limit Wrong-Branch Squaring Bug (`s_q < 0`) in `AsymptoticLimits` (`--rule Pmu` & `--signalStrengthForExpected`) | `BUG / HARDENING` | **P0** | `S` | `Pre-Wave-3` | `src/stats.rs:219-235, 435-449, 472-547` |
| **[REV-STAT-04](#rev-stat-04)** | `MultiDimFit --floatOtherPOIs 1` Inflates Wilks $\chi^2$ DoF ($K + n_{\text{other}}$ vs. $K$) & Leaves `Singles`/`Contour2D`/`Impact` Stale on Deeper Minimum | `BUG / HARDENING` | **P0** | `S` | `Pre-Wave-3` | `src/multidim.rs:391-394, 881-891, 992-1058, 2268` |
| **[REV-STAT-05](#rev-stat-05)** | `HybridNew` MC Defects: Zero-Survival Error Collapse, Irreducible-Error Truncation (`.min(0.5*dr)`), Bracket Lock-In, `LEP` Contamination & `MLZ` Hijack | `BUG / HARDENING` | **P0** | `M` | `Pre-Wave-3` | `src/toys/hybrid_new.rs:260-270, 315-338, 752-777, 954-1010`; `src/toys/test_stats.rs:137-162`; `src/combine_cli.rs:3713` |
| **[REV-STAT-06](#rev-stat-06)** | Toy Boundary-Clamping Dirac Spikes, `GoodnessOfFit` Asymmetric-`param` & `constr` Regressions, and Newton Saddle-Point False Convergence (`edm < 0`) | `BUG / HARDENING` | **P1** | `S` | `Pre-Wave-3` | `src/model.rs:1441-1485`; `src/combine_cli.rs:3341-3432, 3538-3558`; `src/fit.rs:744-761` |
| **[REV-STAT-07](#rev-stat-07)** | Secondary-Module Statistical Edge-Case Bugs (`FeldmanCousins` Domain/Islands, `bias_test` Real-Data Leak, ABCD `CellStat` Degeneracy, `bin_z` Discontinuous Quadrature) | `BUG / HARDENING` | **P1** | `M` | `Pre-Wave-3` | `src/toys/feldman_cousins.rs:124, 233-304`; `src/unfolding.rs:427-436, 809-814`; `src/transfer.rs:653-687`; `src/zscore.rs:108-131, 175-188`; `src/impacts.rs:241-302`; `src/pulls.rs:433-443` |
| **[REV-STAT-08](#rev-stat-08)** | Exact Finite-MC-Statistics Inference: Multiplicative Gamma BB-Lite, Exact Full Barlow–Beeston (1993) with Implicit Gradients, and Marginalized $\mathcal{L}_{\mathrm{Eff}}$ | `BEYOND-COMBINE` | **P0** | `L` | `Wave-3` | `src/model.rs:995-1035, 1661-1712, 1833-1930` |
| **[REV-STAT-09](#rev-stat-09)** | Next-Generation Asymptotics: Double-Asimov CCGV ($\sigma_\mu \neq \sigma_0$), Power-Constrained Limits (PCL), Barndorff-Nielsen $r^*$ / Bartlett Corrections & Breakdown Score | `BEYOND-COMBINE` | **P1** | `M` | `Wave-3` | `src/stats.rs:215-240, 471-600, 1088-1176` |
| **[REV-STAT-10](#rev-stat-10)** | Orthogonal Global-Observable Impacts (`RABBIT` / `SMP-23-002` Exact Additive Variance Decomposition) & Group Shapley Impacts | `BEYOND-COMBINE` | **P1** | `M` | `Wave-3` | `src/impacts.rs:156-330`; `src/pulls.rs:369-376, 643-758` |
| **[REV-STAT-11](#rev-stat-11)** | Principled Statistical Unfolding: Empirical-Bayes Evidence & GCV/SURE Selection, Frequentist Sandwich vs. Bayesian Covariance, $\mathrm{df}_{\text{eff}}(\tau)$, and Folding Matrix $S_\tau$ | `BEYOND-COMBINE` | **P1** | `L` | `Wave-3` | `src/unfolding.rs:414-777, 783-865` |
| **[REV-STAT-12](#rev-stat-12)** | Non-Gaussian Asymmetric Yield Bands (Student-$t$ Self-Normalized Importance Sampling + ESS & Profile Yield Intervals) and Calibrated $Z_{\mathrm{Bi}}$ / LOO Residuals | `BEYOND-COMBINE` | **P1** | `M` | `Wave-3` | `src/postfit_shapes.rs:667-775`; `src/diagnostics.rs:557-1055`; `src/zscore.rs:107-199` |
| **[REV-STAT-13](#rev-stat-13)** | Discrete Profiling Done Right: Branch-and-Bound Exact Envelope, Smooth Laplace-BMA / Stacking, and Automated $M \times M$ Spurious-Signal Coverage Matrix | `BEYOND-COMBINE` | **P1** | `XL` | `Wave-3` | `src/model.rs:864-869` (new `src/discrete.rs`) |
| **[REV-STAT-14](#rev-stat-14)** | Exact Inference on Multimodal & Singular Surfaces (HH $\kappa_\lambda$, Quadratic SMEFT): Continuation Scans, Boundary-Focused FC, and Berger–Boos Coverage Auditing | `BEYOND-COMBINE` | **P1** | `L` | `Wave-4` | `src/multidim.rs:1983-2455`; `src/toys/feldman_cousins.rs:102-357`; `src/fit.rs:208-336` |
| **[REV-STAT-15](#rev-stat-15)** | Multi-Dimensional & Non-Stationary Look-Elsewhere Effect: Vitells–Gross Euler Characteristic, Multi-$c_0$ Scaling Diagnostic, and EVT Tail Extrapolation | `BEYOND-COMBINE` | **P2** | `M` | `Wave-4` | `src/toys/lee.rs:1-283` |
| **[REV-STAT-16](#rev-stat-16)** | Log-Linear Poisson GLM Parameterization for ABCD/Transfer Factors & Gradient-Based Bayesian Inference (Hessian-Preconditioned NUTS/HMC + Jeffreys Priors) | `BEYOND-COMBINE` | **P2** | `L` | `Wave-4` | `src/transfer.rs:839-930`; new `src/bayesian.rs` |

---

## Part I — Concrete Statistical & Numerical Bugs in `combine-fit v0.5.0`

---

### REV-STAT-01

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/model.rs:1693-1709`, `src/model.rs:1855-1914`, `src/model.rs:2049-2055`

#### Combine's Concession
Combine's `CMSHistErrorPropagator` analytically profiles each merged Gaussian Barlow–Beeston-lite shift $x_b$ by solving $x_b^2 + (T_b + V_b/T_b - g_b)x_b + (V_b - n_b - g_b V_b / T_b) = 0$ and relies on Minuit's finite-difference gradients of the resulting NLL, never exposing an analytic gradient. When $n_b = 0$ and $T_b^2 > V_b + g_b T_b$, the optimal root $x_b = -V_b / T_b$ pins the expected bin yield $\mu_b = V_b + T_b x_b = 0$ (floored at $10^{-9}$ in Combine), turning the bin's NLL contribution into a pure quadratic penalty $\frac{1}{2}(-V_b/T_b - g_b)^2$.

#### Current `v0.5.0` State
1. **Broken analytic gradient on zero-count pinned BB-lite bins (`src/model.rs:1855-1914`):**
   When `n_obs[j] == 0.0`, `bb_profile` (`src/model.rs:1694-1703`) computes the exact larger root of $x^2 + (T + V/T - g)x + (V - g V/T) = 0$, which factors identically as $(x + V/T)(x - (g - T)) = 0$. Whenever $T^2 > V + g T$ (common in signal-rich tails with low MC statistics, e.g. $V = 0.25, T = 1.0, g = 0$), the optimal root is $x_j = -V/T$ (assuming it lies inside `bb_effective_bounds(j)`), giving $\mu_j = 0$ and bin NLL:
   $$\mathrm{NLL}_j(V, T) = \frac{1}{2}\left(-\frac{V}{T} - g\right)^2.$$
   Its exact partial derivatives are:
   $$\frac{\partial \mathrm{NLL}_j}{\partial V} = -\frac{x_j - g}{T} = \frac{V/T + g}{T}, \qquad \frac{\partial \mathrm{NLL}_j}{\partial T} = x_j\left(-\frac{x_j - g}{T}\right).$$
   Notice that at the transition boundary $V + g T = T^2$, $-\frac{x_j - g}{T} = 1$, so the true profiled NLL is **$C^1$-smooth** everywhere across the pinning boundary!
   However, `src/model.rs:1855` restricts `bb_pinned_zero[j] = true` to `nu_b[j] < 0.0` (with comment at L1854 *"For V_b >= 0, keep Combine/Python-reference pull = 1.0 for backwards compatibility"*). Consequently, for **every** physical zero-count BB-lite bin with $V_b \ge 0$ and $T_b^2 > V_b + g_b T_b$, `pull[j]` evaluates to `1.0` instead of $\frac{V_b/T_b + g_b}{T_b}$. For $V = 0.25, T = 1.0, g = 0$, the code returns $\partial\mathrm{NLL}/\partial V = 1.0$ vs. exact $0.25$ — a **400% gradient error**! This corrupts L-BFGS-B's strong Wolfe line search (`"ABNORMAL: LINE SEARCH FAILED"`), breaks Newton step directions, and biases `fit::hessian_fg` (which differentiates `nll_and_grad`).
2. **Vanishing gradient at zero boundary for per-process Poisson `cell_stats` (`src/model.rs:2052`):**
   `cell_shapes` multiplies `f[s.cell]` by `params[s.param] / n` (`src/model.rs:1610`), and line 2052 divides back by `params[s.param].max(f64::MIN_POSITIVE)` to recover `template_shape / n`. When `params[s.param] == 0.0` (reachable for `gobs = 0`), `shape[s.cell] == 0.0`, producing `0.0 / MIN_POSITIVE = 0.0` instead of the exact non-zero derivative $\mathrm{pull}_b \cdot \nu_c \cdot f_{\text{template}, c} / n$.

#### Recommended Superior Implementation
1. In `src/model.rs:1855`, remove `&& nu_b[j] < 0.0` so `bb_pinned_zero[j]` triggers whenever `empty[j] && self.bb[j] && self.bb_frozen[j].is_none() && t[j] > 0.0` and `x_pin > x_int && x_pin >= lo && x_pin <= hi` (with `x_pin = -nu_b[j] / t[j]`, `x_int = self.bb_gobs[j] - t[j]`). Because the exact gradient matches `pull = 1.0` continuously at $T_b^2 = V_b + g_b T_b$, this fixes the gradient error globally while keeping the NLL identical to Combine to machine precision.
2. In `src/model.rs:1600-1615` and `2049-2055`, retain the pre-`cell_stats` base shape `base_shape[s.cell]` and compute the exact Poisson `cell_stats` derivative `pb * c * base_shape[s.cell] / n` without dividing by `params[s.param]`.

#### Verification Criteria
- Finite-difference gradient audit (`|g_analytic - g_fd| < 1e-7 * max(1, |g_fd|)`) across random points spanning $V_b \in [-1, 5]$, $T_b \in [0.1, 3]$, $g_b \in [-2, 2]$, $n_b = 0$ (both $T_b^2 < V_b + g_b T_b$ and $T_b^2 > V_b + g_b T_b$) and across `cell_stats` at `params[s.param] == 0.0`.
- Verify `lbfgs::minimize` achieves `CONVERGENCE` (zero `"LINE SEARCH FAILED"`) on zero-count high-MC-error tail cards where $V_b = 0.2, T_b = 0.8, n_b = 0$.

---

### REV-STAT-02

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/diagnostics.rs:40-95`, `src/diagnostics.rs:377-399`, `src/diagnostics.rs:407-502`, `src/diagnostics.rs:638-650`, `src/diagnostics.rs:955-1055`, `src/postfit_shapes.rs:552-556, 676-692`

#### Combine's Concession
Combine avoids linear yield propagation altogether by throwing 200 Gaussian toys (`--saveWithUncertainties`) from the full Minuit covariance including explicit BB-lite parameters. While slow and noisy, Combine's toy draw automatically captures parameter–BB-lite anti-correlations.

#### Current `v0.5.0` State
`combine-fit` uses deterministic linear propagation (`toys == 0`) as the **default** in both `FitDiagnostics` and `PostFitShapes`. Four verified defects severely corrupt its outputs:

1. **Omitted $\theta$–$x_b$ BB-lite cross-covariance in linear propagation (`src/diagnostics.rs:955-1055`):**
   Because `fit()` profiles merged BB-lite parameters $x_b(\theta)$ analytically, `cov` is the exact marginal covariance $\Sigma_{\theta\theta} = (H_{\theta\theta} - H_{\theta x} H_{xx}^{-1} H_{x\theta})^{-1}$ of the non-BB parameters $\theta$. Decomposing $x_b = \hat{x}_b(\theta) + \epsilon_b$ where $\epsilon_b \sim \mathcal{N}(0, H_{xx,b}^{-1})$ is **exact-uncorrelated** with $\theta$, the exact linear variance of $\mu_b = V_b(\theta) + T_b(\theta) x_b$ is:
   $$\operatorname{Var}(\mu_b) = \mathbf{J}_{\mathrm{eff},b}\,\Sigma_{\theta\theta}\,\mathbf{J}_{\mathrm{eff},b}^{\top} + (T_b s_{x,b})^2, \qquad \mathbf{J}_{\mathrm{eff},b} = \frac{\partial V_b}{\partial \theta} + \hat{x}_b\frac{\partial T_b}{\partial \theta} + T_b\frac{\partial \hat{x}_b}{\partial \theta}.$$
   While the `toys > 0` branch (`src/diagnostics.rs:771-788, 840`) explicitly includes `slopes` ($\partial\hat{x}_b/\partial\theta$), the default `toys == 0` branch (`src/diagnostics.rs:955-991`) uses only $\partial V_b/\partial\theta$ and **drops $T_b \frac{\partial\hat{x}_b}{\partial\theta} + \hat{x}_b\frac{\partial T_b}{\partial\theta}$ completely**.
   **Exact 1-bin counterexample:** $n = 100$, $V_0 = 100$, symmetric `lnN` $\kappa = e^{0.10}$ ($\partial V/\partial\theta = 10$), and BB-lite $T_0 = 10$. At the MLE $(\hat\theta, \hat x) = (0, 0)$:
   $$H = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}, \quad H^{-1} = \frac{1}{3}\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}, \quad \sigma_{\mu,\text{exact}} = \sqrt{\frac{200}{3}} = \mathbf{8.1650}.$$
   Because $\partial\hat{x}/\partial\theta = -0.5$ is dropped, `diagnostics.rs:988` computes $\sqrt{10^2(2/3) + 10^2(1/2)} = \sqrt{116.667} = \mathbf{10.8012}$ — a **+32.3% error on $\sigma_\mu$ (+75% on variance)** that even exceeds the raw Poisson error $\sqrt{100} = 10.0$! The same missing term corrupts `total_covar`, `norm_*`, `process_covariances`, and `zscore::bin_z`.

2. **`diagnostics::jacobian()` ignores `cell_yield_scale` and `yield_exprs` on counting cards (`src/diagnostics.rs:40-95`):**
   Line 41 only falls back to finite differences when `!model.templates.is_empty() || !model.formulas.is_empty() || !model.cell_stats.is_empty()`. On any counting card with Wave-1/2 `YieldScale::Expr` or multi-POI `YieldScale::Param` (i.e., **every** counting-card `apply_abcd`, `apply_transfer_factors`, `unfolding`, `multiSignalModel`, `HH`, or `SMEFT` model!), lines 85–93 hardcode `last = params.len() - 1` and only differentiate `is_signal[i]` w.r.t. `last`. Every floating ABCD/transfer bin parameter and extra POI receives **`j[(c, k)] == 0.0`**, silently emitting **zero post-fit background uncertainty**!

3. **Blinded SR data leakage & frozen-BB noise injection in `s_x[b]` (`src/diagnostics.rs:638-650`):**
   `s_x[b]` computes `scale.sqrt() / (1.0 + model.n_obs[b] * t[b]^2 / mu^2).sqrt()` without checking `model.bb_frozen[b]` or `model.channel_mask[b]`:
   - If `model.channel_mask[b] == true` (blinded SR fit on CRs only!), `s_x[b]` **uses the blinded SR observation `n_obs[b]`** to shrink the post-fit SR uncertainty (violating blinding and underestimating SR MC-stat uncertainty, whose true posterior width is `1.0`!).
   - If `model.bb_frozen[b].is_some()`, `s_x[b]` still injects non-zero BB variance into a frozen parameter.
   - Relatedly, `postfit_shapes::condition_covariance_and_point` (`src/postfit_shapes.rs:552-556`) rejects `prop_bin*` BB parameter names.

4. **Prior covariance & `nuisances_prefit_res` multi-POI / `ignored_constraints` leaks (`src/diagnostics.rs:377-399, 407-502`):**
   `prior_covariance` ignores `model.is_constraint_ignored(k)`, and `prefit_nuisance_summary` excludes only `model.index(&model.poi)` (the first POI) instead of all `model.pois`.

#### Recommended Superior Implementation
1. **Exact Analytic Total Jacobian (all models, zero FD):** Replace `diagnostics::jacobian` with an exact analytic pass over `lnn`, `rate_param_cells`, `formulas`, `cell_yield_scale` (`Param` and `Expr::eval_grad`), `templates` (`Template::shape(params, Some(k))`), and `cell_stats`.
2. **Exact Closed-Form BB-Lite Implicit Derivative:** For every unfrozen, unmasked, interior BB-lite bin $b$, differentiate the optimality equation $(1 - n_b/\mu_b)T_b + (x_b - g_b) = 0$ analytically:
   $$\frac{\partial \hat{x}_b}{\partial \theta} = -\frac{1}{1 + \frac{n_b T_b^2}{\mu_b^2}}\left[\frac{n_b T_b}{\mu_b^2}\frac{\partial V_b}{\partial \theta} + \left(1 - \frac{n_b}{\mu_b} + \frac{n_b T_b \hat{x}_b}{\mu_b^2}\right)\frac{\partial T_b}{\partial \theta}\right]$$
   (and on zero-count pinned bins $x_b = -V_b/T_b$: $\partial\hat{x}_b/\partial\theta = -\frac{1}{T_b}\frac{\partial V_b}{\partial\theta} + \frac{V_b}{T_b^2}\frac{\partial T_b}{\partial\theta}$, with $s_{x,b} = 0$; on clamped/frozen bins: $\partial\hat{x}_b/\partial\theta = 0, s_{x,b} = 0$; on masked bins: $\partial\hat{x}_b/\partial\theta = 0, s_{x,b} = 1$). Propagate $\mathbf{J}_{\mathrm{eff},b}$ (and per-cell $\mathbf{J}_{\mathrm{eff},c}$ including `share[c]` redistribution!) identically in `toys == 0`, and reuse the exact closed-form $\partial\hat{x}_b/\partial\theta$ in `toys > 0` (eliminating the $O(P)$ finite-difference `slopes` loop at `src/diagnostics.rs:771-788`).
3. Respect `model.is_constraint_ignored(k)` and all `model.pois` in `prior_covariance` and `prefit_nuisance_summary`, and support `prop_bin*` in `condition_covariance_and_point`.

#### Verification Criteria
- On the 1-bin analytical benchmark ($n=100, V_0=100, \kappa=e^{0.10}, T_0=10$), verify `toys == 0` yields $\sigma_\mu = \sqrt{200/3} = 8.1649658 \pm 10^{-10}$, matching both explicit non-analytic BB-lite (`MINIMIZER_no_analytic`) and `toys = 100_000` to within MC noise.
- On a counting-card 4-region ABCD model and a 2-POI `multiSignalModel`, verify `toys == 0` `TotalBkg`/`TotalSig` uncertainties match `toys = 50_000` and finite-difference propagation to $< 10^{-6}$ relative error.
- On a channel-masked SR with `autoMCStats`, verify mutating `model.n_obs[sr]` produces **bit-identical** post-fit yields and uncertainties in the SR.

---

### REV-STAT-03

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/stats.rs:219-235`, `src/stats.rs:435-449`, `src/stats.rs:472-547`

#### Combine's Concession
Combine's `AsymptoticLimits` solves expected bands via $\Delta\mathrm{NLL}_A(\mu_Q) = \frac{1}{2} s_Q^2$ where $s_Q = \Phi^{-1}(Q) + \Phi^{-1}(1 - \alpha w_Q)$. Under `--rule CLs`, $1 - \alpha Q > 1 - Q$ guarantees $s_Q > 0$ for all $\alpha, Q \in (0, 1)$, so squaring $s_Q$ is benign for `CLs` at $\mu_0 = 0$; Combine never properly handled the negative-$s_Q$ regime under `--rule Pmu` or `--signalStrengthForExpected` (where Combine's `--qtilde 0` bisection famously collapsed to `-19.9997`).

#### Current `v0.5.0` State
Two verified wrong-branch bugs corrupt expected limits in `compute_expected_limits` (`src/stats.rs:472-547`):
1. **Standard 95% CL `--rule Pmu` wrong-branch squaring (`src/stats.rs:495-538`):**
   At standard 95% CL ($\alpha = 0.05$) with `LimitRule::Pmu` ($w_Q = 1$) and `mu0 = 0.0`, the $-2\sigma$ band ($Q = 0.025$) has:
   $$s_{0.025} = \Phi^{-1}(0.025) + \Phi^{-1}(0.95) = -1.95996 + 1.64485 = \mathbf{-0.31511 < 0}.$$
   Because line 498 guards the negative-$s_Q$ search with `if mu0 != 0.0 && s_q < 0.0`, `mu0 == 0.0` skips it, squares $s_Q$ to `target = +0.0993`, and solves $q_A(r) = +0.0993$ on **`r > 0`**! At 90% CL ($\alpha = 0.10$), `exp-2` has $s_Q = -0.6784$ (`target = 0.460`) while `exp-1` has $s_Q = +0.2871$ (`target = 0.082`), returning **non-monotonic inverted bands (`exp-2 > exp-1`)**! Under `qtilde = true` ($r \ge 0$), a downward fluctuation with $s_Q \le 0$ excludes all $r \ge 0$ (`expected[i] = 0.0`); under `qtilde = false`, the exact crossing lies at $r < 0$ (currently blocked because `prepare_asimov_bounds` at line 440 forces `asimov.bounds[poi_idx].0 = 0.0` whenever `mu0 == 0.0`).
2. **Fall-through to right branch when `mu0 != 0.0` and `s_q < 0` (`src/stats.rs:498-546`):**
   When `mu0 > 0`, `qtilde = true`, and `s_q < 0`, if the left boundary `r = 0` already has `pa_exp.q(0.0) <= target` (`f(0.0) >= 0.0`), line 502 is `false` and execution **falls through to line 544**, calling `bracket_above(&mut f, best_r, ...)` and returning a bogus `exp-2` crossing **above `mu0`** instead of `0.0`!
3. **Zero-$q_\mu$ atom convention (`src/stats.rs:219-235`):**
   When `r < data.best_r`, `qmu = 0.0`, and `cls_with` computes `pmu = norm_sf(0.0) = 0.5` instead of the exact right-closed tail probability $P(\tilde{q}_\mu \ge 0 \mid \mu) = 1.0$. While matching Combine's `AsymptoticLimits.cc:332` quirk for $\alpha < 0.5$, it yields unphysical `CLs ≈ 0.50` in `single_point` at $r < \hat{r}$ and crashes `limits_with` for any $\mathrm{CL} \le 0.50$.

#### Recommended Superior Implementation
1. Handle `s_q <= 0.0` uniformly for **all** `mu0` (both `0.0` and non-zero):
   - Under `opts.qtilde == true`: if `mu0 == 0.0`, return `0.0` immediately (boundary saturation); if `mu0 > 0.0` and `f(left_anchor) >= 0.0`, return `left_anchor` (`0.0`) rather than falling through to `bracket_above`!
   - Under `opts.qtilde == false`: allow `asimov_bkg.bounds[poi_idx].0 = f64::NEG_INFINITY` when searching $s_q < 0$, and bracket strictly to the left of `best_r` via `bracket_below` (never falling through to the right!).
2. Keep `norm_sf(0.0) = 0.5` only under `--strict-combine`, and return the mathematically exact discrete-atom survival probability `(cls = 1.0, pmu = 1.0, clb = 1.0)` for `r < data.best_r` natively.

#### Verification Criteria
- Unit test `--rule Pmu` at 95% and 90% CL on a Gaussian/counting model with `qtilde = true` (`exp-2 == 0.0`, monotonic `exp-2 <= exp-1 <= exp0 <= exp+1 <= exp+2`) and `qtilde = false` (`exp-2 < 0.0` matching analytic $\sigma_A(n_q + \Phi^{-1}(1-\alpha))$ to $10^{-6}$).
- Unit test `--signalStrengthForExpected 0.5 --rule Pmu --qtilde 1` where $q_A(0) < s_{0.025}^2$, verifying `exp-2 == 0.0` (never $> 0.5$).

---

### REV-STAT-04

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/multidim.rs:391-394`, `src/multidim.rs:881-891`, `src/multidim.rs:992-1058`, `src/multidim.rs:2071, 2134, 2268-2278, 2526, 2613`

#### Combine's Concession
Combine's `MultiDimFit.cc:1130` passes `poi_.size()` (all floating POIs, including un-scanned POIs floated via `--floatOtherPOIs 1`) to `chisquared_cdf_c` and `chisquared_quantile` in `cross`, `contour2d`, and `random`. This is an infamous Combine implementation quirk (`04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md` §A.7.3) that violates Wilks' theorem.

#### Current `v0.5.0` State
1. **Violation of Wilks' theorem under `--floatOtherPOIs 1` (`src/multidim.rs:392-394, 2071, 2134, 2268`):**
   Suppose a model has $P$ POIs $(\vec{\mu}_S, \vec{\mu}_O)$, where $K = |\vec{\mu}_S|$ POIs are scanned/tested and $n_{\text{other}} = |\vec{\mu}_O|$ POIs are **profiled out** (`--floatOtherPOIs 1`). By Wilks' theorem, the profile likelihood ratio
   $$t(\vec{\mu}_S) = -2\ln\frac{\sup_{\vec{\mu}_O, \vec{\nu}} \mathcal{L}(\vec{\mu}_S, \vec{\mu}_O, \vec{\nu})}{\sup_{\vec{\mu}_S, \vec{\mu}_O, \vec{\nu}} \mathcal{L}(\vec{\mu}_S, \vec{\mu}_O, \vec{\nu})}$$
   converges under $H_0$ to $\chi^2_K$ — **with $K$ degrees of freedom**, because $\vec{\mu}_O$ is free in *both* numerator and denominator! Yet `MultiDimResult::ndof()` (`src/multidim.rs:393`) returns `K + n_other_floating_pois`. On a 10-bin STXS fit scanning 2 POIs `(r_ggH, r_VBF)` with 8 other floating POIs, `Contour2D` draws the 68% CL contour at $2\Delta\mathrm{NLL} = F^{-1}_{\chi^2_{10}}(0.6827) = \mathbf{11.54}$ instead of $F^{-1}_{\chi^2_2}(0.6827) = \mathbf{2.30}$ (a **500% inflation in $2\Delta\mathrm{NLL}$**, 2.24$\times$ wrong contour radius!), and every `Grid`/`Fixed`/`Random` point reports vastly inflated `quantile_expected` $p$-values!
2. **Stale `singles_intervals`, `contours`, and `impact` after deeper-minimum discovery (`src/multidim.rs:992-1058`):**
   When any scanned point discovers a strictly deeper minimum (`deep_nll < best_nll - 1e-5`), lines 992–1057 polish the new global minimum and re-zero `points[1..].delta_nll` — **but never recompute `singles_intervals`, `contours`, or `impact`**. Consequently, `result.best_poi_values` points to the new global minimum while `result.singles_intervals` still reports intervals centered on the old false minimum and `result.contours` were extracted from `z_row_major` referenced to the old `best.nll` (shifting contour levels by $+2(\mathrm{NLL}_{\text{old}} - \mathrm{NLL}_{\text{new}})$)!

#### Recommended Superior Implementation
1. Change native `ndof()` in `MultiDimFit` to `self.poi_names.len()` ($K$), matching exact Wilks' theorem; expose an explicit `combine_inflate_float_other_ndof: bool` (default `false`, enabled only under `--strict-combine` if bit-for-bit `quantileExpected` parity with `MultiDimFit.cc:1130` is explicitly requested).
2. When `candidate_deepest` updates `best_fit` (`src/multidim.rs:992-1058`):
   - For `Contour2D`: re-zero `z_row_major` using the updated `best_nll`, re-run `extract_contours_from_grid`, and re-shoot radial rays from the updated `(x0, y0)` (or trigger a bounded restart pass if the new minimum lies near the grid edge).
   - For `Singles`/`Mus`/`Impact`: automatically re-run the interval search from the polished global minimum (up to 2 restart passes) so `singles_intervals` and `impact` are guaranteed consistent with `best_fit`.

#### Verification Criteria
- On a 5-POI Gaussian model, run `MultiDimAlgo::Contour2D` on 2 POIs with `float_other_pois = true`; assert 68% and 95% contour thresholds equal `2.2957` and `5.9915` (and match the analytical 2D marginalized Hessian ellipse to $< 10^{-4}$).
- On a double-well multimodal model initialized in the higher local minimum, verify `MultiDimAlgo::Singles` and `Contour2D` discover the deeper minimum and return `singles_intervals` / `contours` centered on the true global minimum with `delta_nll == 0` at the center.

---

### REV-STAT-05

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/toys/hybrid_new.rs:260-270, 315-338, 494-510, 752-777, 954-1010, 1120-1140`; `src/toys/test_stats.rs:62-64, 137-162, 235-258`; `src/combine_cli.rs:3662, 3713`

#### Combine's Concession
Combine's `HybridNew` relies on RooStats' `HypoTestInverter`, using naive Wald binomial errors $\sqrt{\hat{p}(1-\hat{p})/N}$, heuristic bisection/interpolation, and `v11.1.0`'s broken OR-stopping. While `combine-fit v0.5.0` fixed OR-stopping (`main` `684754e`) and `HybridNew.cc:1235`'s OOB index bug, five concrete statistical defects remain in `src/toys/hybrid_new.rs` and `test_stats.rs`.

#### Current `v0.5.0` State
1. **Zero-survival Wald error collapse (`src/toys/hybrid_new.rs:325, 381, 501, 1122-1139`):**
   When $k = 0$ toys exceed $q_{\text{obs}}$, `p = 0.0` gives `err = sqrt(p*(1-p)/n) = 0.0` (`L325`), causing:
   - `eval_point_adaptive` (`L501`) to exit immediately (`err <= target_err` is `0.0 <= cls_acc`, true!) even with tiny $N$ where the 68% Clopper–Pearson upper bound is $1.15/N \gg \text{cls\_acc}$;
   - `is_converged` (`L381`) to report `cls_ok = true` with zero error;
   - `hybrid_new_significance` (`L1135`) to report `significance = inf, err = 0.0` at $k = 0$, and at $k = 1$ ($N=500$, $p = 0.002 \pm 0.002$) clamps `p - p_err` to `1e-16` (`z_hi = 8.21`), emitting a wildly bogus `significance_err = 5.33` for a $2.88\sigma$ excess!
2. **Irreducible Monte Carlo error silently truncated by `0.5 * (r_hi - r_lo)` (`src/toys/hybrid_new.rs:756, 772, 1010`):**
   Both `interpolate_crossing` (`prop.max(0.1 * dr).min(0.5 * dr)`) and `hybrid_new_limit` (`observed_err = observed_err.min(0.5 * (r_hi - r_lo))`) **cap the reported limit error at half the bracket width**. If `cls_err = 0.005` on a curve with slope $|\mathrm{d}\ln\mathrm{CL}_s/\mathrm{d}r| = 2$, the true irreducible MC error on $r^*$ is $\sigma_r = (0.005/0.05)/2 = 0.050$, yet once bisection shrinks `dr` to `0.004`, `v0.5.0` reports **`observed_err = 0.002` — a $25\times$ underestimate!**
3. **Hard bracket lock-in on MC noise (`src/toys/hybrid_new.rs:989-997`):**
   If a probe near $r^*$ has true $\mathrm{CL}_s = 0.051$ but MC draw `v_mid = 0.049 ± 0.005`, lines 993–997 permanently discard `[r_mid, r_hi]`. Subsequent iterations collapse `r_lo` against the noisy `r_hi`, converging to the wrong root with a tiny truncated error bar.
4. **Missing order-statistic variance in `expected_metric` (`src/toys/hybrid_new.rs:263-270`) & 2-point grid waste (`L703-726`):**
   `expected_metric` computes only fixed-threshold binomial error at `q_at_quantile`, ignoring the sampling variance of the $Q$-th order statistic of `q_b` itself (significant at $\pm 2\sigma$ where $Q = 0.025, 0.975$!). Meanwhile `limit_from_grid` throws away all grid points except the first adjacent pair straddling $\alpha$.
5. **`LEP` frequentist toy contamination & `MLZ` CLI hijack (`src/toys/test_stats.rs:147-155`, `src/combine_cli.rs:3662, 3713`):**
   In `evaluate_test_stat` for `TestStatKind::Lep`, passing `fixed_nuisances = None` sets `p0 = toy_model.nominal(0.0)`, which copies the toy's **fluctuated** `gobs` into `p0` instead of keeping nuisances fixed at the observed-data nominal/B-only fit! Separately, `TestStatKind::Mlz` implements $q_0$ instead of Combine's `BestFitSigmaTestStat` ($\hat\mu$), and `src/combine_cli.rs:3713` hijacks `--testStat MLZ` into discovery significance even without `--significance`.

#### Recommended Superior Implementation
1. **Exact Binomial / Clopper–Pearson & Jeffreys MC Uncertainties:** Replace zero-collapsing Wald errors with exact Clopper–Pearson 68.27% confidence intervals $(p_{\text{lo}}, p_{\text{hi}})$ (via Beta quantiles: at $k=0$, $p_{\text{hi}} = 1 - (0.3173)^{1/N} \approx 1.15/N$; never zero!) for both `eval_point_adaptive`, `is_converged`, and `hybrid_new_significance` (converting $(p_{\text{lo}}, p_{\text{hi}})$ monotonically to asymmetric $(Z_{\text{lo}}, Z_{\text{hi}})$!).
2. **Global Monotone Weighted Log-Linear Regression & Honest Error Propagation (`limit_from_grid` & `hybrid_new_limit`):**
   - Never clamp `observed_err` below the propagated MC uncertainty $\sigma_r^{\text{MC}}$! Report $\sigma_r = \sqrt{(\sigma_r^{\text{MC}})^2 + (\sigma_r^{\text{interp}})^2}$.
   - Replace brittle hard-bracket bisection with **Confidence-Bound / Weighted Log-Linear Regression** over all evaluated points in the grid neighborhood $0.2\alpha \le \widehat{\mathrm{CL}}_s(r_i) \le 5\alpha$ (fitting $\ln\mathrm{CL}_s(r) = a + b r$ with inverse-variance weights $w_i = (\hat{v}_i / \hat{e}_i)^2$, or isotonic-constrained PAVA + local exponential fit), proposing the next point where the regression crosses $\alpha$ and only shrinking the search window when $|v - \alpha| > 3 e$!
   - For `expected_metric`, include the bootstrap/order-statistic uncertainty of `q_b` (resampling `(q_sb, q_b)` pairs 200 times in microseconds since sorted vectors are already in memory!).
3. **Fix `LEP` & `MLZ`:** Pass observed-data fixed nuisances explicitly into `evaluate_test_stat_with_nuisances` for `LEP` toys; separate `TestStatKind::Q0` (discovery $q_0$) from `TestStatKind::Mlz` ($\hat\mu$, matching Combine's `BestFitSigmaTestStat`).

#### Verification Criteria
- Monte Carlo coverage test of `hybrid_new_limit`'s reported `observed_err`: run 50 independent seeds on a counting card; verify the empirical standard deviation of `res.observed` across seeds agrees with mean `res.observed_err` within 20% (not off by $10\text{--}25\times$!).
- Verify `hybrid_new_significance` with $k = 0$ and $k = 1$ out of $N = 500$ returns finite conservative Clopper–Pearson bounds ($p < 1.15/500$ at 68% CL, $Z > 2.83$, finite `z_err` at $k = 1$).
- Verify `LEP` frequentist toys keep `p0` nuisances invariant across toys, and `--testStat MLZ` without `--significance` computes an upper limit using $\hat\mu$.

---

### REV-STAT-06

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/model.rs:1441, 1444, 1469, 1476, 1485`; `src/toys/mod.rs:334`; `src/combine_cli.rs:3341-3432, 3538-3558`; `src/fit.rs:726-762`

#### Combine's Concession
RooFit's `RooGaussian::generate` uses rejection sampling inside `[lo, hi]` (correctly sampling the truncated distribution), whereas `GoodnessOfFit` defaults to generating toys at $r = 0$ unless the user remembers `--expectSignal` or `--fixedSignalStrength`.

#### Current `v0.5.0` State
Three verified hardening bugs span toy sampling, Goodness-of-Fit, and Newton polishing:
1. **Boundary-clamping Dirac spikes in toy generation (`src/model.rs:1441, 1444, 1469, 1476, 1485`; `src/toys/mod.rs:334`):**
   Unlike `src/combine_cli.rs:3436` (which uses rejection sampling `within()`), `Model::sample_prior_param`, `Model::sample_gobs_for_toy`, and `ToyGeneratorState::sample_one` all call `.clamp(lo, hi)` on Gaussian, bifurcated-Gaussian, Gamma, and Poisson draws! Whenever a nuisance sits within $\sim 2\sigma$ of a bound (e.g., a `shape` nuisance pulled to $+3.5$ in `[-4, 4]`, or a bounded `param` `[0, 10]` at $\hat\theta = 0.5, \sigma = 1$), `.clamp(lo, hi)` deposits up to a **30.85% Dirac delta spike at the boundary**, distorting both frequentist (`HybridNew`/`FeldmanCousins`) and prior-predictive toy distributions.
2. **Three regressions in `GoodnessOfFit` / `saturated_gof` (`src/combine_cli.rs:3341-3432, 3538-3558`):**
   - `saturated()` (`L3341-3388`) completely omits `m.formula_constraints` (`constr` directives), causing `f.nll - sat - constraints` to double-count regularization penalties in the saturated test statistic.
   - `saturated_gof` (`L3407`) and `goodness_of_fit` (`L3541`) still sample asymmetric `param` global observables with a symmetric Gaussian `0.5 * (sigma_down + sigma_up)` instead of Wave-1's exact `Constraint::sample_gobs` (missing Combine's `RooBifurGauss` left/right swap).
   - `saturated_gof` (`L3396`) generates toys at `r = 0.0` (fixing only `model.poi`, ignoring `pois[1..]` on multi-POI models!) while fitting `obs` and every toy with `r` **floating** — testing the wrong null whenever real signal is present!
3. **Newton saddle-point false convergence (`src/fit.rs:744-746`):**
   `edm = 0.5 * g_move.dot(&step_move); if edm.is_finite() && edm < tolerance { break; }` does **not** check `edm >= 0.0`! Whenever `h_move` is indefinite (has a negative eigenvalue at a saddle point or non-convex ridge), $g^{\top} H^{-1} g$ can be **strictly negative**, triggering an immediate `break` out of Newton with a large non-zero gradient instead of taking a modified-Newton descent step!

#### Recommended Superior Implementation
1. **Exact O(1) Truncated Sampling:** Replace `.clamp(lo, hi)` in `src/model.rs` and `src/toys/mod.rs` with:
   - Exact truncated Normal / bifurcated-Normal sampling via inverse-CDF $\Phi^{-1}(\Phi(a) + u(\Phi(b) - \Phi(a)))$ (switching to Robert 1995 exponential-tilted rejection in extreme tails $|a|, |b| > 5$ where $\Phi$ loses precision);
   - Exact rejection sampling (with inverse-incomplete-Gamma fallback for extreme truncation) for truncated Gamma and Poisson.
2. **Unify `GoodnessOfFit` onto `ToyGeneratorState`:** Route `goodness_of_fit` and `saturated_gof` through `Model::sample_gobs_for_toy`, add `formula_constraints` handling to `saturated()`, and add an explicit `signal_hypothesis: Option<f64>` (defaulting to the unconstrained MLE $\hat{\vec\mu}$ in native `saturated_gof`, while preserving Combine's `--expectSignal 0` default under `combine-fit combine`).
3. **Modified-Newton (Cholesky-with-Shift) in `src/fit.rs:726-762`:** Require `edm >= 0.0 && edm < tolerance` AND positive-definite `h_move` (checked via Cholesky $L L^\top$; if Cholesky fails, shift $H \leftarrow H + \lambda I$ with $\lambda = |\lambda_{\min}| + 10^{-3}$ so every Newton step is a guaranteed strict descent direction that escapes saddle points!).

#### Verification Criteria
- Kolmogorov–Smirnov test ($N = 20{,}000$ draws) verifying `sample_gobs_for_toy` and `sample_prior_param` match exact truncated Gaussian / bifurcated-Gaussian / Gamma / Poisson CDFs with zero boundary pile-up ($p > 0.05$).
- Unit test `fit()` initialized near a saddle point of a same-sided `lnN` / quadratic-SMEFT likelihood verifying Newton escapes the saddle (`converged == true`, `edm >= 0`, `free_smallest > 0`).
- Unit test `saturated_gof` with an asymmetric `param` constraint and a `constr` directive verifying exact `RooBifurGauss` parity and exact cancellation of constant penalties.

---

### REV-STAT-07

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/toys/feldman_cousins.rs:124, 233-304`; `src/toys/test_stats.rs:293-298, 331-342`; `src/unfolding.rs:427-436, 809-814`; `src/transfer.rs:653-687`; `src/impacts.rs:241-243, 296-302`; `src/pulls.rs:433-443, 645-706`; `src/zscore.rs:108-131, 175-188`

#### Combine's Concession
These six secondary-module defects arise either from inheriting Combine's single-POI non-negative-$r$ assumptions or from localized shortcuts taken during Wave 1–2 implementation.

#### Current `v0.5.0` State
1. **`FeldmanCousins` hardcodes $\hat\mu \ge 0$ in 1D, mutates $\Omega$ per point in multi-D, and drops disconnected islands (`src/toys/feldman_cousins.rs:124, 233-304`; `src/toys/test_stats.rs:293-298, 331-342`):**
   - `feldman_cousins_point` calls `TestStatKind::LhcFc` for 1D primary POIs, which forces `new_lo = lo.max(0.0)` — completely breaking FC intervals on any POI whose physical domain $\Omega$ includes negative values (e.g., $\kappa_\lambda \in [-10, 10]$ or SMEFT Wilson coefficients)!
   - Conversely, `evaluate_test_stat_multi_poi` (`test_stats.rs:293-298`) expands `m_adj.bounds` differently for each tested coordinate `poi_vals`, violating the fixed physical domain $\Omega$ required by the Feldman–Cousins ordering principle.
   - `feldman_cousins_1d` (`L233-304`) searches outward from a single `peak_idx`, silently discarding secondary confidence islands in multimodal/interference models!
2. **`unfolding::bias_test` leaks real observed data into its Asimov dataset (`src/unfolding.rs:809-814`), and `RegOrder::Zeroth` shrinks toward `0` instead of SM `1` (`L427-436`):**
   Line 809 calls `gen_model.expected(&truth_params)`, which runs `bb_profile` against **real observed data `gen_model.n_obs`** instead of generating a clean pre-fit Asimov (`bin_yields(&truth_params, true)` with `bb_gobs = 0`), contaminating synthetic closure tests whenever `autoMCStats` is present! Also, `RegOrder::Zeroth` penalizes $\sum w_i r_i^2$ (biasing SM $r_i = 1$ toward zero) instead of configurable $\sum w_i (r_i - r_{i,0})^2$.
3. **`transfer::prepare_parametric_cell` leaves stale `cell_stats` & `bb[b]` flags (`src/transfer.rs:653-687`):**
   Clearing `rel_err[cell] = 0.0` does **not** remove any per-process `CellStat` (`prop_bin<ch>_bin<k>_<proc>`) already created by `Model::build` on low-count CR bins (`n_eff <= threshold`), creating an exact flat-direction degeneracy between the floating CR yield parameter and the MC-stat nuisance; nor does it clear `model.bb[b]` if no other process in bin `b` carries MC error.
4. **`impacts()` misclassifies `gmN`/Poisson nuisances, skips `prop_bin*`, has inconsistent `r_min == 0` guard, and runs serially (`src/impacts.rs:241-243, 287-323`):**
   - `L296-302` checks only `m.constraints` (Gaussian), labeling every `gmN` and per-process Poisson MC-stat nuisance `"Unconstrained"` with degenerate `prefit = [init; 3]`.
   - `L241` skips applying `r_min` when `r_min == 0.0`, failing to re-clamp a model whose lower bound was opened negative.
   - `L287` loops serially instead of `par_iter()`.
5. **`pulls::prior_of` disagrees with `diagnostics::prefit_nuisance_summary` on `gmN` mean ($N$ vs $N+1$) and omits `prop_bin*` (`src/pulls.rs:433-443, 645-706`):**
   `prior_of` sets `value = gobs` ($N$) and `sigma = sqrt(max(N, 1))`, while `prefit_nuisance_summary` (`src/diagnostics.rs:433-437`) sets `mean = initial` ($N+1$) and `error = sqrt(N+1)`. Moreover, `PullTable::from_diagnostics` omits merged BB-lite `prop_bin*` parameters entirely.
6. **`zscore::bin_z` applies Gauss–Hermite quadrature to a discontinuous step truncation, and `zscores(diag, "fit_s")` ignores fitted signal (`src/zscore.rs:108-131, 175-188`):**
   - Zeroing weights for `b + s*x <= 0` applies smooth Gauss–Hermite quadrature to a discontinuous indicator $\mathbf{1}_{b+sx>0}$, causing jagged $O(1/64)$ jumps whenever $-b/s$ crosses a node (and `0.0 / 0.0 = NaN` if `b <= 0` and `s == 0`!).
   - In `zscores(diag, "fit_s")` (`L175, 187`), both `bin_z` and `sat_chi2` evaluate `total_background` instead of `total` (ignoring the fitted signal in S+B!).

#### Recommended Superior Implementation
1. Respect `model.bounds[poi]` directly in `feldman_cousins_point` (keeping $\Omega$ fixed across all points!), and return `intervals: Vec<(f64, f64)>` (all connected components where $p(\mu) \ge \alpha$) in `FeldmanCousinsResult`.
2. In `unfolding::bias_test`, generate clean pre-fit Asimov counts via `gen_model.bin_yields(&truth_params, true)` with `bb_gobs = vec![0.0; nb]` (and add `reference: Option<Vec<f64>>` to `UnfoldConfig` defaulting to `1.0` for `RegOrder::Zeroth`).
3. In `transfer::prepare_parametric_cell`, freeze/drop any `CellStat` targeting `cell` and unset `model.bb[b]` if all cells in bin `b` now have `rel_err == 0.0`.
4. Parallelize `impacts()` via `rayon`, populate `prefit` from `pulls::prior_of` (covering `gmN`/Poisson/`lnU`), and include merged `prop_bin*` in both `impacts` and `pulls::PullTable`.
5. Replace discontinuous Gauss–Hermite truncation in `zscore::bin_z` with **exact Gauss–Legendre / transformed-tanh-sinh quadrature on $[0, \infty)$** (or exact Beta-binomial/Gamma $Z_{\text{Bi}}$, see [REV-STAT-12](#rev-stat-12)), guard `s == 0.0`, and use `fit.bins[i].total` when `which == "fit_s"`.

#### Verification Criteria
- 1D FC test on a shifted Gaussian with `bounds = (-5.0, 5.0)` and `n_obs` favoring $\hat\mu = -1.5$ recovers symmetric interval around $-1.5$; multimodal double-well test returns 2 disjoint intervals.
- `unfolding::bias_test` on an `autoMCStats` card gives identical results regardless of arbitrary perturbations to `model.n_obs`.
- `apply_abcd` on a card with `autoMCStats 10` and low-count CR bins produces a full-rank, positive-definite Hessian.
- `bin_z(n, b, s)` is $C^\infty$-smooth as $b/s$ varies continuously across $[0.1, 3.0]$ and returns finite values at `b = 0, s = 0`.

---

## Part II — Decisively Surpassing Vanilla CMS Combine (`BEYOND-COMBINE`)

Every upgrade below preserves **100% Combine parity** under `combine-fit combine` / `--strict-combine`, while offering the mathematically superior estimator natively.

---

### REV-STAT-08

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/model.rs:995-1035, 1661-1712, 1833-1930`

#### Combine's Concession
Combine's `autoMCStats` (`CMSHistErrorPropagator`) collapses all MC errors in a bin into an **additive Gaussian** nuisance $\mu_b = V_b(\theta) + T_b(\theta) x_b$ with $x_b \sim \mathcal{N}(0, 1)$ whenever $n_{\text{eff}} > \text{threshold}$ (default `10`). This hack was chosen purely so `CMSHistErrorPropagator` could solve a single scalar quadratic per bin without adding $N_{\text{bins}} \times N_{\text{procs}}$ parameters to Minuit's $O(P^2)$ finite-difference Hessian. It suffers from three notorious pathologies:
1. **Unphysical negative bin expectations & $C^1$ zero-pinning kinks** whenever $T_b^2 > V_b$ ($n_{\text{eff}} \sim 1\text{--}25$);
2. **Spurious runaway secondary local minimum** at huge yields because $T_b(\theta)$ grows linearly with floating normalizations $r$ / `rateParam`;
3. **Wrong skewness and tail behavior for weighted MC events** (Gaussian symmetric tails underestimate the right-skewed uncertainty of finite MC weights).

#### Current `v0.5.0` State
`combine-fit v0.5.0` faithfully reproduces Combine's additive Gaussian BB-lite and per-process Poisson/Gaussian threshold split, and adds `warnings()` / `--deepest` to flag zero-pinning and secondary minima — **but provides no statistically superior MC-statistics likelihood model** to eliminate these pathologies at the root.

#### Recommended Superior Implementation
Add a native `McStatsModel` selector (defaulting to `CombineBbLite` under `--strict-combine`, and offering three strictly superior, strictly positive, convex-safe native modes):

1. **Multiplicative Gamma BB-Lite (`McStatsModel::GammaBbLite` — Conway 2011 Eq. 12–13 / `pyhf` `staterror`):**
   Model each bin's finite-MC factor multiplicatively as $\mu_b(\theta, \gamma_b) = \gamma_b V_b(\theta)$ ($\gamma_b > 0$) with effective unweighted count $m_b = V_{b,0}^2 / T_{b,0}^2 > 0$ and exact auxiliary Poisson/Gamma constraint $\mathrm{Pois}(m_b \mid \gamma_b m_b)$:
   $$-\ln\mathcal{L}_b(\theta, \gamma_b) = \gamma_b V_b(\theta) - n_b \ln\bigl(\gamma_b V_b(\theta)\bigr) + \gamma_b m_b - m_b \ln(\gamma_b m_b).$$
   Setting $\partial(-\ln\mathcal{L}_b)/\partial\gamma_b = 0$ yields the **exact, strictly positive closed-form optimum**:
   $$\hat{\gamma}_b(\theta) = \frac{n_b + m_b}{V_b(\theta) + m_b} > 0, \qquad \frac{\partial(-\ln\mathcal{L}_b^{\text{prof}})}{\partial V_b} = \frac{m_b - n_b \cdot \frac{m_b}{V_b}}{V_b + m_b} = \frac{m_b(V_b - n_b)}{V_b(V_b + m_b)} = \hat{\gamma}_b - \frac{n_b}{V_b}.$$
   **Properties:** Zero extra optimizer parameters, **strictly positive yields everywhere**, $C^\infty$-smooth (zero kinks even at $n_b = 0$!), **provably zero spurious runaway minimum**, and exact equivalence to full Barlow–Beeston for single-process bins!

2. **Exact Full Barlow–Beeston (1993) with Implicit-Function Analytic Gradients (`McStatsModel::ExactBarlowBeeston`):**
   Why did Conway (2011) abandon full Barlow–Beeston? *Solely* because solving per-process optimality iteratively inside Minuit caused finite-tolerance jitter that ruined MIGRAD's finite-difference gradients! `combine-fit` uses **exact analytic gradients**, completely eliminating Conway's objection!
   For bin $b$ with processes $p \in \mathcal{P}_b$, weights $w_{bp} = \sigma_{bp}^2 / \nu_{bp,0}$, and effective MC counts $m_{bp} = \nu_{bp,0}^2 / \sigma_{bp}^2$, the exact per-process Barlow–Beeston optimality equations reduce to a **1D monotonic scalar equation** in $t_b = 1 - n_b / \mu_b \in (-\infty, 1)$ (Barlow & Beeston CPC 77 (1993) Eq. 11):
   $$f(t_b) \equiv \sum_{p \in \mathcal{P}_b} \frac{s_{bp}(\theta)\, m_{bp}}{1 + s_{bp}(\theta)\, t_b} - \frac{n_b}{1 - t_b} = 0, \qquad s_{bp}(\theta) \equiv \frac{\nu_{bp}(\theta)}{m_{bp}}.$$
   Because $f'(t_b) < 0$ strictly on its bracket $(t_{\min}, 1)$, safeguarded Newton solves $t_b^*$ to machine precision ($10^{-15}$) in 4–6 scalar iterations per bin, and by the **envelope theorem**, the exact analytic gradient w.r.t. $\theta$ is simply $\frac{\partial \mathrm{NLL}_b}{\partial \nu_{bp}} = t_b^* \frac{\hat{\lambda}_{bp}}{m_{bp}} = \frac{t_b^*}{1 + s_{bp} t_b^*}$ — **exact to $10^{-15}$ with zero extra outer parameters!**

3. **Closed-Form Marginalized Weighted-MC Likelihood $\mathcal{L}_{\mathrm{Eff}}$ (`McStatsModel::SayMarginal`, Argüelles, Schneider & Yuan, *JHEP* 06 (2019) 030):**
   Analytically integrates out unknown true bin rates under weighted MC ($\sum w_i = V_b, \sum w_i^2 = T_b^2$, $\alpha_b = V_b^2/T_b^2 + 1$, $\beta_b = V_b/T_b^2$) into the exact negative-binomial marginal likelihood:
   $$-\ln\mathcal{L}_{\mathrm{Eff},b} = -\ln\frac{\Gamma(n_b + \alpha_b)}{\Gamma(n_b + 1)\Gamma(\alpha_b)} - \alpha_b \ln\frac{\beta_b}{\beta_b + 1} - n_b \ln\frac{1}{\beta_b + 1},$$
   providing exact Bayesian MC-uncertainty marginalization with zero extra parameters and exact closed-form gradients via the digamma function $\psi(\cdot)$!

#### Verification Criteria
- Compare `CombineBbLite` vs `GammaBbLite` vs `ExactBarlowBeeston` vs `SayMarginal` on a 10-bin card with mixed low/high MC weights ($n_{\text{eff}} \in [0.5, 100]$) and $n_{\text{obs}} = 0$ tail bins:
  - `ExactBarlowBeeston` matches an explicit $(N_{\text{bins}} \times N_{\text{procs}})$-parameter Poisson model to $< 10^{-12}$ in NLL, MLE, and covariance while running $50\times$ faster.
  - All three new modes exhibit zero spurious secondary minima under `--starts 50`, strictly positive yields, and $< 10^{-8}$ analytic-vs-FD gradient error.
  - Under `--strict-combine`, `CombineBbLite` reproduces Combine `v11.1.0` bit-for-bit.

---

### REV-STAT-09

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/stats.rs:215-240, 471-600, 1088-1176`

#### Combine's Concession
Combine's `AsymptoticLimits` makes three strong asymptotic compromises:
1. **Single-Asimov approximation ($\sigma_\mu \equiv \sigma_0$):** Uses only the background-only Asimov variance $\sigma_0^2 = \mu^2 / q_{\mu, A(0)}$ for both $H_\mu$ and $H_0$. In low-background or signal-dominated regimes ($b = 2, s = 5 \implies \sigma_\mu / \sigma_0 \approx \sqrt{3.5} = 1.87$), this biases $1 - p_b$ and $\mathrm{CL}_s$ by **20–40%**.
2. **No Power-Constrained Limits (PCL, `arXiv:1105.3166`):** Forces physicists to choose between conservative, non-frequentist $\mathrm{CL}_s$ and unguarded $p_\mu$ (which excludes $\mu = 0$ on downward fluctuations).
3. **First-order Wilks/Wald ($O(N^{-1/2})$) with zero validity diagnostics:** Silently emits asymptotic limits even at $b = 0.2, n = 0$ where asymptotics err by $> 50\%$.

#### Current `v0.5.0` State
`src/stats.rs` mirrors Combine's single-Asimov `cls_with` and `CLs`/`Pmu` rules, with tighter root-finding (`1e-7`) but the same underlying single-Asimov and first-order approximations and no breakdown diagnostics.

#### Recommended Superior Implementation
Preserve single-Asimov `CLs`/`Pmu` under `--strict-combine`, and add three native upgrades to `src/stats.rs`:

1. **Double-Asimov CCGV (`--asymptotic-mode double-asimov`, exact `arXiv:1007.1727` Eqs. 62–66):**
   At candidate signal strength $\mu$, construct the $\mu$-Asimov dataset $A(\mu)$ (at $(\mu, \hat{\hat{\nu}}(\mu))$ for a-posteriori or $(\mu, \nu_0)$ for blind) in addition to $A(0)$, extracting both $\sigma_0(\mu) = \mu / \sqrt{q_{\mu, A(0)}}$ and $\sigma_\mu(\mu) = \mu / \sqrt{q_{0, A(\mu)}}$ (where $q_{0, A(\mu)} = 2[\mathrm{NLL}_{A(\mu)}(0) - \mathrm{NLL}_{A(\mu)}(\mu)]$). Evaluate exact two-variance CCGV tails:
   $$p_\mu = \begin{cases} 1 - \Phi(\sqrt{\tilde{q}_\mu}), & \tilde{q}_\mu \le q_{0, A(\mu)}, \\ 1 - \Phi\!\left(\dfrac{\tilde{q}_\mu + q_{0, A(\mu)}}{2\sqrt{q_{0, A(\mu)}}}\right), & \tilde{q}_\mu > q_{0, A(\mu)}, \end{cases} \qquad 1 - p_b = \begin{cases} \Phi\!\left(\sqrt{q_{\mu, A(0)}} - \dfrac{\sigma_\mu}{\sigma_0}\sqrt{\tilde{q}_\mu}\right), & \tilde{q}_\mu \le q_{0, A(\mu)}, \\ \Phi\!\left(\dfrac{q_{0, A(\mu)} - \tilde{q}_\mu}{2\sqrt{q_{0, A(\mu)}}\cdot \sigma_0/\sigma_\mu}\right), & \tilde{q}_\mu > q_{0, A(\mu)}. \end{cases}$$
   Because `combine-fit` fits in milliseconds, this costs ~2 ms per limit and slashes asymptotic-vs-`HybridNew` discrepancy by $2\text{--}4\times$ when $s \gtrsim b$.

2. **Power-Constrained Limits (`LimitRule::Pcl { min_power: f64 }`, default $M_{\min} = \Phi(-1) = 0.158655$):**
   Compute the exact unguarded $p_\mu$ upper limit $\mu_{\mathrm{up}}$ and the minimum-power threshold $\mu_{\mathrm{crit}}$ solving $M_0(\mu_{\mathrm{crit}}) = \Phi\bigl(\sqrt{q_{\mu, A(0)}(\mu_{\mathrm{crit}})} - \Phi^{-1}(1 - \alpha)\bigr) = M_{\min}$, returning $\mu_{\mathrm{PCL}} = \max(\mu_{\mathrm{up}}, \mu_{\mathrm{crit}})$ along with both $\mu_{\mathrm{up}}$, $\mu_{\mathrm{crit}}$, and whether the power floor bound was active!

3. **Higher-Order Barndorff-Nielsen Modified Signed Root $r^*$ & Automatic Asymptotic Validity Diagnostic:**
   For 1D profiled likelihoods (limits and significance), compute the signed likelihood root $r(\mu) = \operatorname{sgn}(\hat\mu - \mu)\sqrt{2[\mathrm{NLL}(\mu, \hat{\hat\nu}_\mu) - \mathrm{NLL}(\hat\mu, \hat\nu)]}$ and score-adjusted Wald pivot $u(\mu) = \frac{\partial \mathrm{NLL}/\partial \mu}{\sqrt{I_{\mathrm{prof}}(\hat\mu)}}\, \sqrt{\frac{\det H_{\nu\nu}(\hat\mu, \hat\nu)}{\det H_{\nu\nu}(\mu, \hat{\hat\nu}_\mu)}}$, forming the Barndorff-Nielsen (1986) $O(N^{-3/2})$ modified root:
   $$r^*(\mu) = r(\mu) + \frac{1}{r(\mu)}\ln\frac{u(\mu)}{r(\mu)}, \qquad p^*(\mu) = 1 - \Phi\bigl(-r^*(\mu)\bigr)$$
   (incorporating both skewness and nuisance-curvature Lugannani–Rice/Skovgaard corrections!). Simultaneously compute an **Asymptotic Reliability Report** (`sigma_mu / sigma_0`, $\min_b \mu_b$, $|r^* - r|$, and profile skewness), automatically recommending `HybridNew` whenever $|r^* - r| > 0.10$ or $\min_b \mu_b < 5$ with high bin leverage!

#### Verification Criteria
- On low-background counting benchmarks ($b \in \{1, 2, 5, 10\}, n \in [0, 15]$), verify Double-Asimov + $r^*$ reduces the max discrepancy against $50{,}000$-toy `HybridNew` limits by $> 50\%$ compared to Combine's single-Asimov `AsymptoticLimits`.
- Verify `LimitRule::Pcl` achieves $\ge 95\%$ empirical frequentist coverage for all true $\mu \ge \mu_{\mathrm{crit}}$ in a $10{,}000$-toy coverage test, while never excluding $\mu = 0$.

---

### REV-STAT-10

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/impacts.rs:156-330`; `src/pulls.rs:369-376, 643-758`

#### Combine's Concession
Combine's `combineTool.py -M Impacts` runs $2N_{\text{nuis}}$ sequential conditional refits to compute $\Delta\hat{\mu}_k = \hat{\mu}(\theta_k = \hat\theta_k \pm \hat\sigma_k) - \hat\mu$. Because post-fit nuisances are correlated, these individual impacts **cannot be summed in quadrature** to recover total uncertainty $\hat\sigma_\mu^2$, cannot be aggregated cleanly into nuisance groups without slow `--freezeNuisanceGroups` quadrature subtraction (which often goes negative/imaginary on non-quadratic surfaces!), and confound data-driven constraints with auxiliary-measurement variance.

#### Current `v0.5.0` State
`src/impacts.rs` implements Combine's conditional impact definition accurately (fixing `diffNuisances.py:409`'s linear-impact formula in `src/pulls.rs:374`), but lacks orthogonal variance decomposition and group-impact tables.

#### Recommended Superior Implementation
Add **Orthogonal Global-Observable Impacts** (the CMS `SMP-23-002` / `RABBIT` standard; Pinto & Bendavid 2024) as a first-class mode alongside `--mode conditional` (exact `impacts.json` parity):

1. **Exact Hessian-Level Orthogonal Variance Decomposition (Zero Refits!):**
   Partition the full model Hessian at the global MLE $(\hat{\vec\mu}, \hat{\vec\nu}, \hat{\mathbf{x}})$ into data Fisher information and auxiliary-constraint precision:
   $$H = I_{\mathrm{data}} + P_{\mathrm{aux}}, \qquad P_{\mathrm{aux}} = \operatorname{diag}\!\left(\dots, \frac{1}{\sigma_{0,k}^2}, \dots, \frac{1}{g_m} \text{ (gmN)}, \dots, 1 \text{ (BB-lite)}\right).$$
   Multiplying on left and right by $\Sigma = H^{-1}$ yields the **exact algebraic identity**:
   $$\Sigma = \Sigma\, I_{\mathrm{data}}\, \Sigma + \Sigma\, P_{\mathrm{aux}}\, \Sigma \implies \operatorname{Var}(\hat{\mu}_a) = \underbrace{\bigl(\Sigma\, I_{\mathrm{data}}\, \Sigma\bigr)_{aa}}_{\sigma_{\mathrm{stat}}^2} + \sum_{k \in \text{Gauss}} \underbrace{\left(\frac{\Sigma_{ak}}{\sigma_{0,k}}\right)^2}_{(I_{a,k}^{\mathrm{gobs}})^2} + \sum_{m \in \text{Pois}} \underbrace{\frac{\Sigma_{am}^2}{g_m}}_{(I_{a,m}^{\mathrm{gobs}})^2} + \sum_{b \in \text{BB}} \underbrace{\left(\sum_j \Sigma_{aj} H_{j, x_b}\right)^2 / H_{x_b x_b}^2}_{\text{exact BB-lite } (I_{a,b}^{\mathrm{gobs}})^2}!$$
   *(For the BB-lite block: using $x_b = \hat{x}_b(\theta) + \epsilon_b$, the exact derivative of $\hat\mu_a$ w.r.t. global observable $g_b$ is $\partial\hat\mu_a/\partial g_b = \sum_j \Sigma_{aj} \frac{\partial}{\partial\theta_j}\big|_{\text{fixed } g}\frac{\partial \mathrm{NLL}_{\text{prof}}}{\partial g_b} = -\sum_j \Sigma_{aj} \frac{\partial \hat{x}_b}{\partial \theta_j}$, using the exact closed-form $\partial\hat{x}_b/\partial\theta$ from [REV-STAT-02](#rev-stat-02)!)*
2. **Exact Additive Group Uncertainty Breakdown:**
   For any partition of nuisances into datacard `group`s $\{G_1, \dots, G_M\}$ (plus `data_stat` and `mc_stats` and `unconstrained_rateParams`):
   $$I_{a, G_m}^{\mathrm{gobs}} = \sqrt{\sum_{k \in G_m} \bigl(I_{a,k}^{\mathrm{gobs}}\bigr)^2}, \qquad \sigma_{\mathrm{stat}}^2 + \sum_{m=1}^{M} \bigl(I_{a, G_m}^{\mathrm{gobs}}\bigr)^2 + \sigma_{\mathrm{MC}}^2 = \hat{\sigma}_{\mu_a}^2 \quad \text{EXACTLY!}$$
3. **Exact Non-Linear Global-Observable Impacts (`--mode global-obs-exact`):**
   For strongly non-Gaussian likelihoods, refit $\hat{\mu}(\tilde{\theta}_k = \tilde{\theta}_{k,0} \pm \sigma_{0,k})$ by shifting the **global observable** (not clamping the nuisance!), giving non-linear asymmetric global-observable impacts in parallel via `rayon`.

#### Verification Criteria
- On a multi-channel correlated-systematics card with `lnN`, `shape`, `gmN`, `rateParam`, and `autoMCStats`, verify $\sigma_{\text{stat}}^2 + \sum_k (I_k^{\text{gobs}})^2 + \sum_b (I_{\text{BB},b}^{\text{gobs}})^2 = \hat\sigma_r^2$ to $< 10^{-10}$ relative error!
- Verify non-linear `--mode global-obs-exact` agrees with analytic $I_k^{\text{gobs}}$ to $< 10^{-4}$ in the quadratic limit, and `--mode conditional` matches `combineTool.py -M Impacts` bit-for-bit.

---

### REV-STAT-11

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/unfolding.rs:414-777, 783-865`

#### Combine's Concession
Combine supports regularized unfolding only by manually injecting `constr` Gaussian penalties and relying on users to hand-scan $\delta$ via external scripts using the **L-curve corner** or **minimum mean global correlation $\bar\rho_{\text{global}}$**. Both heuristics are known in the statistical inverse-problems literature (Hansen 2001; Schmitt 2012; Kuusela & Panaretos 2015, *Ann. Appl. Stat.* `arXiv:1505.04768`) to fail unpredictably, and—far more seriously—Combine reports $C_{\text{Hesse}} = (H_{\text{data}} + \tau A^\top A)^{-1}$ as if it were a frequentist covariance, **silently undercovering true spectra whenever regularization introduces non-zero bias**!

#### Current `v0.5.0` State
`src/unfolding.rs` cleanly automates Combine's `constr` injection, $\bar\rho_{\text{global}}$ scan, discrete Menger L-curve corner, and Asimov `bias_test`, **but inherits all three foundational statistical weaknesses** (heuristic $\tau$ selection, no effective degrees of freedom, and unseparated bias/frequentist-sandwich/Bayesian covariance).

#### Recommended Superior Implementation
Upgrade `src/unfolding.rs` into a publication-grade statistical unfolding suite while preserving `constr`-equivalent regularized fits under `--strict-combine`:

1. **Principled Hyperparameter Selection (Computed in $O(K^3)$ at Every $\tau$):**
   Let $H_{\text{data}}$ be the marginalized $K \times K$ truth-POI precision matrix from the unregularized (or local data-only) fit, $R = A^\top A$ of rank $r_A = \operatorname{rank}(A)$, and $M_\tau = (H_{\text{data}} + \tau R)^{-1}$. Compute and expose:
   - **Effective Degrees of Freedom (resolved modes):** $\mathrm{df}_{\mathrm{eff}}(\tau) = \operatorname{tr}(M_\tau H_{\text{data}}) \in [K - r_A, K]$.
   - **Empirical-Bayes / Laplace Marginal Log-Likelihood (Type-II ML Evidence, MacKay 1992; Kuusela & Panaretos 2015):**
     $$\ell_{\mathrm{EB}}(\tau) = -\mathrm{NLL}_{\mathrm{tot}}(\hat{\mathbf{r}}_\tau) + \frac{r_A}{2}\ln\tau - \frac{1}{2}\ln\det(H_{\mathrm{data}}(\hat{\mathbf{r}}_\tau) + \tau R) + \text{const},$$
     selecting $\tau_{\mathrm{EB}}^* = \arg\max_\tau \ell_{\mathrm{EB}}(\tau)$ (data-driven, reparameterization-invariant, zero arbitrary L-curve log-axis distortion!).
   - **Generalized Cross-Validation (GCV, Craven & Wahba 1979)** & **SURE (Stein's Unbiased Risk Estimate)** in the whitened data metric:
     $$\mathrm{GCV}(\tau) = \frac{D_{\mathrm{data}}(\hat{\mathbf{r}}_\tau)}{\bigl(1 - \mathrm{df}_{\mathrm{eff}}(\tau) / N_{\mathrm{reco}}\bigr)^2}, \qquad \mathrm{SURE}(\tau) = (\hat{\mathbf{r}}_\tau - \hat{\mathbf{r}}_0)^\top H_{\mathrm{data}}(\hat{\mathbf{r}}_\tau - \hat{\mathbf{r}}_0) + 2\,\mathrm{df}_{\mathrm{eff}}(\tau) - K.$$
2. **Honest Covariance Decomposition & Bias-Free Folding Matrix $S_\tau$:**
   Emit all four essential statistical objects in `UnfoldResult`:
   - `unregularized_cov` $= H_{\text{data}}^{-1}$ (unbiased MLE baseline for HEPData & theory fits);
   - `bayesian_cov` $= M_\tau = (H_{\text{data}} + \tau R)^{-1}$ (what Combine's `MultiDimFit` returns);
   - `frequentist_sandwich_cov` $= M_\tau H_{\text{data}} M_\tau$ (exact frequentist sampling covariance of $\hat{\mathbf{r}}_\tau$);
   - **Regularization folding / smearing matrix** $S_\tau = M_\tau H_{\text{data}}$: because $\mathbb{E}[\hat{\mathbf{r}}_\tau] \approx S_\tau \mathbf{r}_{\text{true}}$, theorists comparing a prediction $\mathbf{r}_{\text{pred}}$ via $(\hat{\mathbf{r}}_\tau - S_\tau \mathbf{r}_{\text{pred}})^\top C_{\text{freq}}^{-1} (\hat{\mathbf{r}}_\tau - S_\tau \mathbf{r}_{\text{pred}})$ obtain an **exact, bias-free $\chi^2$ test** even under strong regularization!
3. **Bias-Aware Confidence Intervals (`bias_aware_intervals`):**
   Implement the **Kuusela–Stark / Armstrong–Kolesár bias-aware interval** $\hat{r}_{\tau, i} \pm \operatorname{cv}_\alpha(b_i / \sigma_{\text{freq}, i})\,\sigma_{\text{freq}, i}$ given a user-specified smoothness bound $\|A \mathbf{r}_{\text{true}}\|_2 \le B$, guaranteeing **valid frequentist coverage** despite regularization bias!

#### Verification Criteria
- On an ill-conditioned 12-bin Gaussian-smeared unfolding benchmark ($\kappa(M) \approx 50$) across 500 toy spectra from known truth (smooth exponential + localized bump):
  - Verify $\mathrm{SURE}(\tau)$ tracks true MSE $\mathbb{E}[(\hat{\mathbf{r}}_\tau - \mathbf{r}_{\text{true}})^\top H_{\text{data}} (\hat{\mathbf{r}}_\tau - \mathbf{r}_{\text{true}})]$ within MC noise, and $\tau_{\mathrm{EB}}^*$ outperforms $\bar\rho_{\text{global}}$ in MSE.
  - Verify empirical toy covariance of $\hat{\mathbf{r}}_\tau$ matches `frequentist_sandwich_cov` (NOT `bayesian_cov`!) to $< 3\%$.
  - Verify folded $\chi^2$ using $S_\tau$ follows $\chi^2_K$ ($p$-value uniform on $[0, 1]$) whereas naive unfolded $\chi^2$ rejects the true spectrum!

---

### REV-STAT-12

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/postfit_shapes.rs:667-775`; `src/diagnostics.rs:557-1055`; `src/zscore.rs:107-199`

#### Combine's Concession
1. **Gaussian-Hesse yield toys (`FitDiagnostics --saveWithUncertainties` / `PostFitShapesFromWorkspace`):** Draws $\theta^{(t)} \sim \mathcal{N}(\hat\theta, H^{-1})$ and computes a **symmetric** $1/N$ MLE-centered RMS. On cards with large `lnN` factors, skewed posteriors, physical boundaries ($\hat{r} = 0$ where Combine zeroes $\operatorname{Var}(\hat{r}) = 0$ so `TotalSig` shows zero uncertainty!), or curved ABCD/SMEFT ridges, Gaussian Hesse draws either explode exponentially (a single $\theta = +3\sigma$ draw dominates!) or ignore non-Gaussian asymmetry completely.
2. **Per-bin residuals (`zscore.rs`):** Models background uncertainty as a truncated Gaussian $\mathcal{N}_+(b, s^2)$ rather than Gamma/Log-Normal, and compares post-fit $b \pm s$ against the *same* data $n$ used to fit $b$ (post-fit data-reuse deflation).

#### Current `v0.5.0` State
`src/postfit_shapes.rs` adds exact Schur-complement conditioning (a great improvement over CombineHarvester!), and `src/zscore.rs` provides fast deterministic $Z_N$, **but both remain locked to symmetric Gaussian parameter propagation and truncated-Gaussian bin residuals**.

#### Recommended Superior Implementation
Keep Combine's linear and Gaussian-toy modes under `--strict-combine`, and add two native upgrades:

1. **Non-Gaussian Asymmetric Yield Propagation via Student-$t$ Self-Normalized Importance Sampling (SNIS) & Profile-Likelihood Bin Intervals:**
   - **SNIS mode (`--uncertainty-mode importance`, fast, $O(N_{\text{draws}})$ parallel NLL calls, zero extra fits):**
     Draw $\theta^{(s)} \sim t_\nu(\hat\theta, \Sigma)$ ($\nu = 5$ heavy-tailed multivariate Student-$t$ centered at the MLE, with free boundary-handling when $\hat{r} = 0$ so signal uncertainty is NOT artificially zeroed!), compute exact log-importance weights
     $$\ln w_s = -\bigl[\mathrm{NLL}(\theta^{(s)}) - \mathrm{NLL}(\hat\theta)\bigr] - \ln q_{t_\nu}(\theta^{(s)}), \qquad \tilde{w}_s = \frac{w_s}{\sum_m w_m},$$
     and compute:
     - **Kish Effective Sample Size** $\mathrm{ESS} = \left(\sum_s \tilde{w}_s^2\right)^{-1}$ (and Pareto-$k$ diagnostic $\hat{k}$, Vehtari et al. 2024): if $\mathrm{ESS} / N < 0.2$ or $\hat{k} > 0.7$, automatically warn the user that the Hesse quadratic approximation is invalid!
     - **Exact weighted asymmetric quantiles** $[y_{2.5\%}, y_{16\%}, y_{50\%}, y_{84\%}, y_{97.5\%}]$ for every bin and process! Because the true likelihood $\exp(-\mathrm{NLL}(\theta^{(s)}))$ down-weights unphysical tails, SNIS is **100% immune to `lnN` Gaussian-proposal explosions**!
   - **Profile-Likelihood Yield Intervals (`--uncertainty-mode profile-yield`):** For high-value bins / integrated yields $Y(\theta)$, solve $\min_{\theta} [\mathrm{NLL}(\theta) \text{ s.t. } Y(\theta) = y]$ via augmented Lagrangian / 1D Lagrange multiplier $\lambda$ to obtain exact frequentist asymmetric 68%/95% bands for $Y$.
2. **Calibrated Gamma/Beta-Binomial Per-Bin Residuals ($Z_{\mathrm{Bi}}$) & Leave-One-Bin-Out (LOO) Pulls (`src/zscore.rs`):**
   - Add Cousins–Linnemann–Tucker (NIM A 595 (2008) 480) exact Gamma/Beta-binomial $Z_{\mathrm{Bi}}$ (and Log-Normal Gauss–Hermite on $\ln \mu$ — strictly positive with zero truncation discontinuity!): for background $b \pm s$, matching Gamma shape $\alpha = b^2/s^2, \beta = b/s^2$ yields the **closed-form exact regularized incomplete beta tail** $p_{\mathrm{Bi}} = I_{1/(1+\beta)}(n, \alpha)$ with zero quadrature error!
   - Add optional **Leave-One-Bin-Out (LOO) post-fit residuals** (masking bin $b$, refitting — or approximating via 1-step Sherman–Morrison rank-1 Hessian downdate in $O(P^2)$ with ZERO refits! — to evaluate $n_b$ against an **out-of-sample** prediction $b_{(-b)} \pm s_{(-b)}$ that is free of post-fit data-reuse shrinkage!).

#### Verification Criteria
- On a card with a 50% `lnN` ($\kappa = 1.5$) and $n = 2$, verify SNIS yields finite, accurate asymmetric bands matching exact numerical quadrature to $< 1\%$ with $\mathrm{ESS}/N > 0.5$, while Gaussian toys overestimate RMS by $> 2\times$.
- Verify $Z_{\mathrm{Bi}}(n, b, s)$ matches Cousins–Linnemann–Tucker (2008) Table 1 benchmarks to $< 10^{-6}$, and LOO rank-1 downdate agrees with exact masked-bin refitting to $< 10^{-3}$ in Gaussian regimes.

---

### REV-STAT-13

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `XL`
- **Horizon:** `Wave-3`
- **Where:** `src/model.rs:864-869` (currently returns `"discrete profiling (RooMultiPdf) is not supported yet"`); new `src/discrete.rs`

#### Combine's Concession
Combine's `RooMultiPdf` (Dauncey et al., *JINST* 10 (2015) P04015) models background-shape uncertainty in $H \to \gamma\gamma$, $H \to \mu\mu$, and bump-hunt analyses by profiling a discrete family index $i \in \{1, \dots, M\}$ with penalized objective $-2\ln\mathcal{L}_i(\mu, \hat{\hat\psi}_i) + 2c\,N_{\text{par},i}$ (default $c = 0.5$, half of AIC). Combine's implementation suffers from four deep flaws:
1. **Frozen construction-time $N_{\text{par},i}$ bug (`CachingMultiPdf.cc:31-35`):** Counts free parameters once at workspace creation (accidentally including observable variables and ignoring subsequent `--freezeParameters`);
2. **$C^0$ envelope kinks:** Taking $\min_i [\dots]$ creates derivative discontinuities at every family switch, breaking Hesse and Minos;
3. **Greedy coordinate-descent local traps (`CascadeMinimizer::multipleMinimize`):** In $C$-category combinations, sweeps one category index at a time and gets trapped in suboptimal joint family configurations;
4. **Arbitrary $c = 0.5$ complexity penalty & manual bias studies:** The $c = 0.5$ penalty has no universal coverage guarantee — every CMS paper must spend weeks running external toy bias scripts checking every family pair $f_i \to f_j$.

#### Current `v0.5.0` State
`src/model.rs:864-869` explicitly refuses `discrete` directives; `RooMultiPdf` is unimplemented.

#### Recommended Superior Implementation
Build a native `src/discrete.rs` discrete-family engine with **two modes** plus an **automated bias-certification matrix**:

1. **Combine-Compatible Exact Envelope (`--discrete-mode envelope --penalty pval|aic|bic`):**
   - Dynamically count *actually floating* non-observable parameters $N_{\text{par},i}$ per family (fixing Combine's construction-time freeze bug, with optional `--strict-combine` offset parity).
   - **Exact Multi-Category Decomposition:** Notice that at fixed shared parameters $(\vec\mu, \vec\nu_{\text{shared}})$, per-category discrete choices $i_c \in \{1, \dots, M_c\}$ **factorize completely across categories!** Thus minimizing over all $\prod_{c=1}^C M_c$ combinations reduces from **exponential $O(\prod M_c)$ to linear $O(\sum_{c=1}^C M_c)$** via parallel exact inner-envelope minimization over each category's family list — **completely eliminating Combine's greedy coordinate-descent local minima!**
2. **Statistically Superior Smooth Laplace-BMA / Akaike Stacking (`--discrete-mode bma`):**
   Replace the kinked ad-hoc $c = 0.5$ envelope with **Laplace-approximated Bayesian Model Averaging (BMA)** (marginalizing out family-specific shape parameters $\psi_m$ with their exact local Occam determinant $\det H_{\psi_m}$):
   $$-\ln\mathcal{L}_{\mathrm{BMA}}(\vec\mu, \vec\nu) = -\ln \sum_{m=1}^{M} \pi_m \exp\!\left(-\mathrm{NLL}_m(\vec\mu, \vec\nu, \hat{\hat\psi}_m) - \frac{1}{2}\ln\det H_{\psi_m}(\hat{\hat\psi}_m) + \frac{d_m}{2}\ln(2\pi)\right).$$
   **Advantages:** (a) $C^\infty$-smooth in $(\vec\mu, \vec\nu)$ (Hesse, Newton, and L-BFGS-B work seamlessly with zero kinks!); (b) replaces arbitrary $c = 0.5$ with the true data-driven Occam volume factor (automatically penalizing weakly constrained high-order polynomials!); (c) naturally accounts for **model-selection uncertainty** across competing families rather than pretending only the winning family existed!
3. **Built-In $M \times M$ Spurious-Signal & Coverage Matrix (`combine-fit discrete-audit`):**
   Automatically inject truth signal $\mu_{\text{inj}} \in \{0, 1\}$ from every candidate family $f_i$, fit with both `envelope` and `bma` in parallel via `rayon`, and report the complete $M \times M$ table of spurious-signal pull $(\hat\mu - \mu_{\text{inj}})/\sigma_{\hat\mu}$ and actual 68%/95% coverage — automating CMS's weeks-long $H\to\gamma\gamma$ bias study into a single command!

#### Verification Criteria
- On a 4-category toy diphoton benchmark with 4 background families per category ($4^4 = 256$ combinations), verify exact per-category factorization matches brute-force 256-combination enumeration to $< 10^{-10}$ in $O(16)$ work, and beats greedy coordinate descent whenever categories pull shared $\mu$ in opposite directions.
- Verify `bma` produces $C^2$-smooth NLL curves across family transitions and matches or beats `envelope` ($c = 0.5$) coverage across the $4 \times 4$ family cross-injection matrix.

---

### REV-STAT-14

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-4`
- **Where:** `src/multidim.rs:1983-2455`; `src/toys/feldman_cousins.rs:102-357`; `src/fit.rs:208-336`

#### Combine's Concession
Combine's `MultiDimFit` warm-starts every grid point from a single global fit (or sequential neighbors) and relies strictly on Wilks' theorem ($2\Delta\mathrm{NLL} \sim \chi^2_K$). On **multimodal and singular-information surfaces** — specifically di-Higgs $gg\to HH$ ($\kappa_\lambda$ quadratic double-well with fold singularity $d\mu/d\kappa_\lambda = 0$ near $\kappa_\lambda \approx 2.45$), quadratic SMEFT ($\mu(c) = 1 + Ac + Bc^2$), and $c_V$–$c_F$ reflection-symmetric models — Combine suffers two catastrophic failures:
1. **Branch jumping & missed islands:** Local fits fall onto the wrong nuisance/POI branch, producing jagged non-minimal NLL scans and missing secondary confidence islands entirely;
2. **Asymptotic breakdown even as $N \to \infty$:** At fold singularities where the Jacobian rank drops ($I(\kappa_\lambda) = 0$), Wilks' $\chi^2_1$ is mathematically **FALSE** even in the infinite-statistics limit (Rotnitzky et al. 2000; Algeri et al. 2020 `arXiv:1911.10237`), causing severe under- or over-coverage! Meanwhile, Combine's `HybridNew --LHCmode LHC-feldman-cousins` evaluates only the plug-in conditional MLE $\hat{\hat\nu}(\mu)$, which can undercover across nuisance space!

#### Current `v0.5.0` State
`src/fit.rs:208-336` (`find_minima`) is already a strong improvement for global optimization, **but**:
- `multidim.rs:2081, 2331` warm-starts every parallel grid point only from `best.point` (missing secondary nuisance branches), and `run_contour2d` (`L2289-2307`) builds its bounding box around a single minimum (dropping disconnected islands!).
- `feldman_cousins_1d` (`src/toys/feldman_cousins.rs:201-305`) uses a wasteful uniform grid with linear interpolation and assumes a single connected interval, with zero nuisance-space coverage verification.

#### Recommended Superior Implementation
1. **Singularity & Multi-Modality Diagnostics + Continuation-Tracked Multi-Branch Scans (`src/multidim.rs`):**
   - At every scan point, compute the smallest singular value $\sigma_{\min}(\mathbf{J}_{\mathrm{POI}})$ of the expected-yield Jacobian w.r.t. active POIs; flag **Wilks-breakdown fold regions** where $\sigma_{\min} \approx 0$ automatically!
   - Seed `MultiDimFit` with Sobol / sign-flipped multi-start discovery (`find_minima`) to locate **all** basins of attraction *before* building the `Contour2D` bounding box (union of all basins within $2\Delta\mathrm{NLL} \le \text{max\_level} + 4$), and run **bidirectional/neighbor continuation + multi-branch minimization** on grid scans so no point lands on an excited branch.
2. **Adaptive Boundary-Focused Feldman–Cousins (`src/toys/feldman_cousins.rs`):**
   Instead of throwing equal toys on every point of a coarse 21-point uniform grid (or $40\times 40 = 1600$ 2D points), use a **2-stage contour-localized FC engine**:
   - Stage 1: Evaluate the exact profile-likelihood curve/surface $q_{\mathrm{FC}}^{\mathrm{obs}}(\vec\mu)$ (cheap — milliseconds!) to identify all candidate islands and bracket all approximate crossing regions ($0.25 F^{-1}_{\chi^2_K}(\mathrm{CL}) \le q_{\mathrm{FC}}^{\mathrm{obs}} \le 2.5 F^{-1}_{\chi^2_K}(\mathrm{CL})$).
   - Stage 2: Concentrate adaptive parallel FC toys **exclusively along the crossing neighborhoods** (using weighted log-linear / GP root-finding on $p(\vec\mu) - \alpha = 0$ with Clopper–Pearson error bars), achieving $10\times$ higher endpoint precision at $5\times$ lower toy cost AND capturing **arbitrary disconnected multi-island intervals**!
3. **Berger–Boos (`1994`) Nuisance-Space Coverage Audit (`--coverage-audit berger-boos`):**
   To transcend the plug-in profile-construction blind spot (where true $\nu \neq \hat{\hat\nu}(\mu)$ can cause undercoverage), construct a $(1 - \beta)$ confidence ellipsoid $C_\beta$ for the nuisances (e.g., $\beta = 0.005$ via $\chi^2$ contour along the top $k$ eigenvectors of $\Sigma_{\nu\nu}$ most correlated with $\mu$), evaluate $p(\mu, \nu_v)$ at the $2k$ adversarial ellipsoid vertices $\{\nu_v\} \subset C_\beta$ in parallel, and report the **provably conservative Berger–Boos $p$-value**
   $$p_{\mathrm{BB}}(\mu) = \sup_{\nu \in C_\beta} p(\mu, \nu) + \beta$$
   alongside the profile-construction $p(\mu, \hat{\hat\nu}(\mu))$ — immediately certifying whether plug-in FC is safe or undercovers!

#### Verification Criteria
- On a synthetic di-Higgs quadratic card $\mu(\kappa_\lambda) = 1 - 0.8(\kappa_\lambda - 1) + 0.25(\kappa_\lambda - 1)^2$ with true $\kappa_\lambda = 2.6$ (at the fold minimum!), verify:
  - `Contour2D` / `FeldmanCousins` detects both disconnected branches without missing the second island;
  - Boundary-focused FC achieves $95.0\% \pm 0.5\%$ empirical coverage across 1,000 pseudo-experiments where Wilks' $\chi^2_1$ severely miscovers!
- On a non-linear shape-kink card where plug-in FC undercovers at true $\theta = +2.5\sigma$, verify `berger-boos` detects the undercoverage and restores $\ge 95\%$ nominal coverage.

---

### REV-STAT-15

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-4`
- **Where:** `src/toys/lee.rs:1-283`

#### Combine's Concession
Combine's Look-Elsewhere Effect tool (`test/leeFromUpcrossings.py`) is a fragile 1D-only script applying Gross–Vitells (`arXiv:1005.1891`) to a **single observed mass scan**, assuming: (i) strictly 1D search space, (ii) asymptotic $\chi^2_1$ local null distribution at every mass, (iii) stationarity/no nuisance-induced non-$\chi^2_1$ distortion across the scan, and (iv) infinitely dense mass grid. It silently breaks for 2D mass-vs-width searches, low-count tails, or coarse grids.

#### Current `v0.5.0` State
`src/toys/lee.rs` fixes `leeFromUpcrossings.py`'s sorting and `999 GeV` bugs and adds `lee_from_toy_scans`, **but**:
1. Still strictly 1D (`masses: Vec<f64>`);
2. `count_upcrossings_in_range` (`L154-164`) has **no deadband guard at `c0 == 0.0`**, so optimizer numerical noise $q_0 \in \{0, 10^{-11}\}$ on deficit regions creates fake upcrossings whenever `c0 == 0.0` (despite `L12` recommending `c0 = 0`!);
3. Provides no verification of whether Gross–Vitells' $\chi^2_1$ exponential scaling $\langle N(c_0)\rangle e^{c_0/2} = \text{const}$ actually holds on the user's model (it breaks down whenever background shape nuisances shift significantly across the mass window or event counts are sparse!).

#### Recommended Superior Implementation
Preserve exact 1D Gross–Vitells under `--strict-combine`, and elevate `src/toys/lee.rs` with four native capabilities:
1. **Multi-Dimensional Vitells–Gross Euler Characteristic (`arXiv:1105.4355`):**
   For a $D$-dimensional scan (e.g., 2D mass $m$ $\times$ decay width $\Gamma$, or $(m_X, m_Y)$ cascade decays), compute the empirical excursion-set Euler characteristic $\varphi(A_u)$ on background-only toy grids at $D$ reference levels $u_1, \dots, u_D$, solve the linear system for the Lipschitz–Killing curvatures $\mathcal{N}_1, \dots, \mathcal{N}_D$:
   $$\mathbb{E}[\varphi(A_u)] = P(q_0 > u) + \sum_{j=1}^{D} \mathcal{N}_j \rho_j(u) \qquad \bigl(\text{for 2D } \chi^2_1:\; \mathbb{E}[\varphi(A_u)] = \tfrac{1}{2}P(\chi^2_1 > u) + \mathcal{N}_1 e^{-u/2} + \mathcal{N}_2 \sqrt{u}\,e^{-u/2}\bigr),$$
   and extrapolate $p_{\mathrm{global}}(Z_{\max}^2) \le \mathbb{E}[\varphi(A_{Z_{\max}^2})]$ with exact multi-toy covariance propagation!
2. **Automatic Multi-$c_0$ Scaling-Invariance Check & Safe `c0` Floor:**
   Enforce a numerical-noise floor `c0_eff = c0.max(1e-6)` in `count_upcrossings` (eliminating $10^{-12}$ jitter upcrossings at `c0 = 0`), and automatically evaluate $\hat{\mathcal{N}}_1(c_0) \equiv \langle N(c_0)\rangle e^{c_0/2}$ across $c_0 \in \{0.25, 0.5, 1.0, 2.0\}$ on `toy_scans`: run a $\chi^2$ constancy check and warn loudly if $\hat{\mathcal{N}}_1(c_0)$ drifts by $> 2\sigma$ (flagging non-$\chi^2_1$ / nuisance-shift breakdown!).
3. **Generalized-Pareto Extreme-Value Tail Extrapolation (EVT, Peaks-Over-Threshold):**
   When the multi-$c_0$ check detects non-$\chi^2_1$ breakdown (low counts or strong nuisance shifts), fit a Generalized Pareto Distribution (GPD) directly to the upper tail of the empirical toy maxima $\{M_t = \max_m q_0^{(t)}(m)\}_{t=1}^T$ above threshold $u_0$, providing a model-free global $p$-value extrapolation that does NOT assume $\chi^2_1$!
4. **Grid-Resolution Nyquist Check:** Estimate the empirical autocorrelation length $\ell_m$ of $Z(m)$ from the scan and warn if grid spacing $\Delta m > 0.5\,\ell_m$ (where discrete upcrossing counts systematically undercount true continuous excursions).

#### Verification Criteria
- On a 2D Gaussian random field ($m \times \Gamma$, $30 \times 15$ grid, $1{,}000$ toys), verify Vitells–Gross 2D Euler characteristic predicts $P(\max q_0 > 16)$ within 15% of brute-force $10^5$-toy tail probability, whereas 1D Gross–Vitells errs by $> 3\times$.
- Verify `count_upcrossings` at `c0 = 0.0` ignores $10^{-11}$ numerical noise on flat $q_0 = 0$ plateaus.
- Verify the multi-$c_0$ invariance test passes ($p > 0.05$) on asymptotic $\chi^2_1$ toys and reliably triggers a warning on a low-count Poisson bump-hunt ($b = 0.5$/bin).

---

### REV-STAT-16

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P2`
- **Effort:** `L`
- **Horizon:** `Wave-4`
- **Where:** `src/transfer.rs:839-930`; new `src/bayesian.rs`

#### Combine's Concession
1. **Naive `B * C / A` ABCD parameterization (`RooParametricHist`):** Parametrizing CR yields directly on linear scale $[10^{-6}, \infty)$ with rational expression `B * C / A` creates severe curvature, `1/1e-6` explosion when `n_A = 0`, and poor Hessian conditioning, while providing zero built-in signal-contamination or non-closure diagnostics.
2. **Broken 1990s Bayesian MCMC (`MarkovChainMC`):** Combine's `MarkovChainMC` uses naive random-walk Metropolis–Hastings (mixing time $O(d^2)$, collapsing completely above $d \sim 20$ nuisances — resulting in **0/25** recent CMS analyses using it!) and defaults to flat priors $\pi(\mu) = \text{const}$ that are not reparameterization-invariant (a flat prior on cross section $\sigma$ induces an informative prior on coupling $g \propto \sqrt{\sigma}$!).

#### Current `v0.5.0` State
- `src/transfer.rs:878-922` improves over Combine's `RooParametricHist` by eliminating `0/0` NaNs and `2*obs` truncation, but retains linear `cr1 * cr2 / crd` parameterization and offers no closure/signal-leakage audit.
- Bayesian inference (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`) is entirely absent in `v0.5.0`.

#### Recommended Superior Implementation
1. **Log-Linear Poisson GLM Parameterization & Closure Audit for ABCD (`src/transfer.rs`):**
   Add `AbcdParametrization::LogLinear` (while keeping `LinearRatio` under `--strict-combine`):
   $$\mu_{D,\text{bkg}} = e^{\eta_0}, \quad \mu_{B,\text{bkg}} = e^{\eta_0 + \eta_1}, \quad \mu_{C,\text{bkg}} = e^{\eta_0 + \eta_2}, \quad \mu_{A,\text{SR,bkg}} = e^{\eta_0 + \eta_1 + \eta_2}\,\kappa(\vec\theta)$$
   (analogously for $D = BC/A$). This satisfies $\mu_{\text{SR}} = \mu_{\text{cr1}}\mu_{\text{cr2}}/\mu_{\text{cr\_denom}} \cdot \kappa$ **identically**, is strictly positive everywhere with **zero lower boundary walls**, makes the background-only Poisson NLL **strictly convex** in $(\eta_0, \eta_1, \eta_2)$, eliminates `1/1e-6` denominator explosions when any CR observes $0$ events, and yields dramatically better Hessian conditioning! Pair it with an automated `abcd_audit(&model, &spec)` reporting:
   - Per-region signal contamination fraction $S_{\text{CR}}/B_{\text{CR}}$ and exact sensitivity Jacobian $\partial \hat{r}/\partial \kappa_k$;
   - CR-only masked prediction vs observed SR pull and exact non-closure significance.

2. **Gradient-Based Bayesian Inference via Hessian-Preconditioned NUTS / Dynamic HMC (`src/bayesian.rs`):**
   Leverage `combine-fit`'s microsecond exact analytic gradients `Model::nll_and_grad` to implement the **No-U-Turn Sampler (NUTS, Hoffman & Gelman 2014; Betancourt 2017)** in pure Rust with parallel `rayon` chains:
   - **Preconditioning:** Initialize the Euclidean kinetic-energy mass matrix directly from the regularized MLE Hessian $M = H(\hat\theta)$ (or diagonal/low-rank Cholesky during dual-averaging warmup), achieving $O(d^{5/4})$ mixing even with $d = 500+$ nuisances ($100\times\text{--}1000\times$ higher ESS/sec than Combine's `MarkovChainMC`!).
   - **Objective Reference / Jeffreys Priors:** Alongside Combine's flat prior `--prior flat`, offer **exact 1D profile-Fisher Jeffreys prior** $\pi_J(\mu) \propto \sqrt{I_{\mathrm{prof}}(\mu)}$ (invariant under arbitrary smooth reparameterizations $\mu \mapsto g(\mu)$, solving HEP's classic cross-section vs. coupling prior-dependence paradox; Bernardo 1979; Demortier, Jain & Prosper 2010 `arXiv:1002.1111`)!
   - **Publication-Grade MCMC Convergence Diagnostics:** Automatically compute rank-normalized **split-$\hat{R}$**, **bulk-ESS**, **tail-ESS** (Vehtari et al. 2021), **BFMI**, and **divergent-transition counts**, refusing to certify credible intervals if $\hat{R} > 1.01$ or divergent transitions $> 0$!

#### Verification Criteria
- On a 4-region ABCD card with $n_{\text{denom}} = 0$ and $n_{\text{num1}} = n_{\text{num2}} = 3$, verify `LogLinear` achieves `EDM < 1e-10` with condition number $< 50$ and exact likelihood equivalence to `LinearRatio` away from the `1e-6` boundary.
- On a 50-nuisance correlated counting/shape card, verify 4-chain NUTS achieves $\hat{R} < 1.005$ and bulk/tail $\mathrm{ESS} > 2{,}000$ in $< 2$ seconds, matches 1D Gauss–Legendre exact marginalization (`BayesianSimple` oracle) on a 1-nuisance card to $< 0.5\%$, and verify Jeffreys-prior 95% credible intervals are invariant to $< 0.2\%$ under the reparameterization $r \mapsto g = \sqrt{r}$!

---

## Summary Roadmap & Compatibility Matrix

| Horizon | IDs | Core Outcome | `--strict-combine` Guarantee |
| :--- | :--- | :--- | :--- |
| **`Pre-Wave-3` (Immediate Hardening)** | `REV-STAT-01` through `REV-STAT-07` | Eliminate all 5 `P0` and 2 `P1` statistical/numerical bugs in gradients, linear BB-lite propagation, `Pmu` expected limits, `MultiDimFit --floatOtherPOIs` $\mathrm{ndof}$, `HybridNew` MC errors/bracketing, truncated toy sampling, and secondary modules. | Fixes genuine bugs while preserving exact Combine parity flags (`norm_sf(0) = 0.5`, Combine `quantileExpected` if opted in, `MLZ` = $\hat\mu$). |
| **`Wave-3` (Surpassing Combine Core)** | `REV-STAT-08` through `REV-STAT-13` | Deliver strictly positive/convex MC-stats (`GammaBbLite`/`ExactBarlowBeeston`/`SayMarginal`), Double-Asimov + PCL + $r^*$, exact orthogonal Global-Observable Impacts, Empirical-Bayes/GCV/sandwich/folding Unfolding, SNIS asymmetric yield bands + $Z_{\mathrm{Bi}}$/LOO residuals, and exact factorized + Laplace-BMA Discrete Profiling with automated bias matrix. | Every Combine approximation (`CMSHistErrorPropagator` additive BB-lite, single-Asimov `CLs`, conditional `impacts.json`, `constr` unfolding, Gaussian shapes, `RooMultiPdf` $c=0.5$ envelope) remains 100% reproducible under `combine-fit combine` / `--strict-combine`. |
| **`Wave-4` (Frontier Inference)** | `REV-STAT-14` through `REV-STAT-16` | Conquer singular/multimodal HH & SMEFT likelihoods (continuation scans, boundary-focused multi-island FC, Berger–Boos coverage auditing), 2D/non-stationary LEE (Vitells–Gross Euler characteristic + GPD EVT), log-linear ABCD GLMs, and Hessian-preconditioned NUTS/HMC Bayesian inference with Jeffreys priors. | Pure additive capabilities with zero regression on Combine-compatible workflows. |
