# Independent Numerical Optimization & Scientific Computing Audit — `combine-fit v0.5.0`

> **Reviewer Role:** Independent External Reviewer — Numerical Optimization, Automatic Differentiation, Numerical Linear Algebra & High-Performance Scientific Rust  
> **Target Codebase:** `combine-fit v0.5.0` (`/Users/derekgrove/Code/combine-fit`, Rust edition 2021, `nalgebra 0.35` pure-Rust, `rayon 1`, `statrs 0.19`)  
> **Reference Baseline:** CMS Combine `v11.1.0` + `main` (`CachingSimNLL`, `CascadeMinimizer`/Minuit2, `RobustHesse`, ROOT/Clad `--nllbackend codegen`)  
> **Audit Scope:** `src/lbfgs.rs`, `src/fit.rs`, `src/model.rs`, `src/formula.rs`, `src/robust_hesse.rs`, `src/roots.rs`, `src/root_math.rs`, `src/multidim.rs`, `src/fast_scan.rs`, `src/stats.rs`, `src/impacts.rs`, `src/diagnostics.rs`, `src/unfolding.rs`, `src/transfer.rs`, `src/physics_model/{mod,builtin}.rs`, `src/toys/{mod,test_stats,hybrid_new,feldman_cousins}.rs`.

---

## Executive Summary

`combine-fit v0.5.0` already achieves a remarkable foundational advantage over CMS Combine: flat Rust data structures without RooFit object-graph bloat, exact analytic first derivatives for `lnN`, `rateParam`, `formula`, `shape`/`shapeN`, `autoMCStats`, and `PhysicsModel` expressions (where Combine's Clad `--nllbackend codegen` still marks `autoMCStats` as `ExpectFail` and lacks channel masks), and native `rayon` multi-threading.

However, a deep numerical, algorithmic, and performance audit of `v0.5.0` reveals **two sharply contrasting realities**:

1. **Concrete numerical bugs & precision hazards in `v0.5.0` that will silently break real LHC analyses at scale:**
   - **Catastrophic cancellation** in the unoffset raw Poisson NLL ($\mu_b - n_b \ln \mu_b$) destroys 10–12 of 16 `f64` digits at $N_{\text{events}} \sim 10^{9\text{–}11}$, breaking Armijo line searches, `ftol` termination, `RobustHesse`, and small $2\Delta\mathrm{NLL}$ statistics (**`REV-NUM-01`**).
   - **An actual analytic gradient bug** on zero-observation `autoMCStats` bins when $0 \le V_b < T_b^2 - T_b g_b$ (up to $25\times$–$\infty$ wrong gradient due to missing Lagrange multiplier), a zero-limit derivative bug on `cell_stats` Poisson parameters, and overflow/cancellation in `bb_profile`'s quadratic root (**`REV-NUM-02`**).
   - **Newton polish bugs**: negative `edm = 0.5 * g^T H^{-1} g < 0` at indefinite saddle points satisfies `edm < tolerance` and falsely exits; fixed absolute `step = 1e-5` in `hessian_fg` catastrophically cancels on $10^9$-scale `transfer`/`ABCD`/`gmN` parameters; failed Hessian columns silently return all zeros (**`REV-NUM-03`**).
   - **L-BFGS-B defects**: scale-dependent curvature test `sy > f64::EPSILON * y^T y` discards curvature on stiff models; unchecked `ftol` aborts immediately on any tiny bound-hit step with huge projected gradient; missing Generalized Cauchy Point causes $O(K_{\text{bound}})$ zig-zagging (**`REV-NUM-04`**).
   - **AD & root/RNG corner bugs**: `sqrt(0)` returns `dv = +inf` causing `interferenceModel` SBI to return `NLL = +inf` at $r = 0$; `pow` takes `ln(x<0) = NaN` on non-literal exponents; `0.0 * exp(800) = NaN`; `brentq` silently returns corrupted roots on `NaN`; `igam`/`igamc` infinite-loop on `NaN`; `Rng::poisson` PTRS accepts $k \sim 10^{16}$ when `v == 0.0` (**`REV-NUM-05`**); and `stats::cls_with` fails above $38\sigma$ downward fluctuations despite an exact `erfcx` cancellation identity (**`REV-NUM-06`**).

2. **Severe scaling cliffs at $N = 1{,}000\text{–}5{,}000$ nuisances — and a clear architectural path to crush both Minuit2 and `v0.5.0` by $50\text{–}1000\times$:**
   - `Model::nll_and_grad` runs an **$O(M_t^2 B_t)$ quadratic template-morphing gradient loop**, allocates **25–2,000+ heap `Vec`s per call**, and walks macro-expanded `Box<Expr>` trees (**`REV-NUM-07`**, **`REV-NUM-08`**).
   - `fit_with` runs $2N$ full gradient evaluations for a dense FD Hessian on **every** Newton step, followed by **two** redundant $O(N^3)$ single-threaded pure-Rust `nalgebra::symmetric_eigen()` calls (even when no parameter is at a bound!) plus a third $O(N^3)$ `try_inverse()` — AND `stats::Profile`, `impacts::impacts` (sequential!), and `multidim::multi_dim_fit` run this entire $O(N^3)$ machinery on **every single grid point and Brent probe**, throwing the covariance away!
   - By combining **exact analytic forward-over-reverse Hessian-Vector Products (`Model::hvp`)** with the **exact Barlow-Beeston-lite Schur complement** (**`REV-NUM-09`**), **matrix-free preconditioned Trust-Region Newton-CG / TRON** (**`REV-NUM-10`**), **sparse/arrowhead `faer` LDLT + graph-colored exact Hessians** (**`REV-NUM-11`**), **gradient-based $O(N)$ `RobustHesse`** (**`REV-NUM-12`**), **Envelope-Theorem predictor-corrector contour tracing** (**`REV-NUM-13`**), **QMC + symmetry + Deflated Newton global optimization** (**`REV-NUM-14`**), and **CRN + Importance Sampling `HybridNew`** (**`REV-NUM-15`**), `combine-fit` will deliver an order-of-magnitude numerical and runtime advantage over both Minuit2/Combine and ROOT/Clad AD across every Run 3 and HL-LHC regime.

### Master Findings Summary Table

| ID | Title | Category | Priority | Effort | Horizon | Primary Location(s) |
|---|---|---|---|---|---|---|
| **REV-NUM-01** | Catastrophic Cancellation in Unoffset Raw Poisson & `gmN` NLL | `BUG / HARDENING` | **P0** | M | Pre-Wave-3 | `src/model.rs:1879-1895, 2068` |
| **REV-NUM-02** | Analytic Gradient Bug on Zero-Count BB-Lite Bins, `cell_stats` Zero-Limit Bug & Division-Free `bb_profile` | `BUG / HARDENING` | **P0** | M | Pre-Wave-3 | `src/model.rs:1694-1709, 1855-1929, 2052` |
| **REV-NUM-03** | Newton Polish Saddle False-Convergence (`edm < 0`), Stale Hessian & Fixed `step = 1e-5` FD Cancellation | `BUG / HARDENING` | **P0** | M | Pre-Wave-3 | `src/fit.rs:344-527, 720-767` |
| **REV-NUM-04** | L-BFGS-B Scale-Dependent Curvature Drop, Premature `ftol` Exit on Bound Hits & Missing GCP | `BUG / HARDENING` | **P0** | M | Pre-Wave-3 | `src/lbfgs.rs:67-69, 155-263, 322-351` |
| **REV-NUM-05** | AD Domain Singularities (`sqrt(0)` SBI, `pow`, `0*inf`), `brentq`/`igam` `NaN` Traps & `Rng::poisson` Bug | `BUG / HARDENING` | **P1** | S | Pre-Wave-3 | `src/formula.rs:354-389`, `src/model.rs:435,1797`, `src/roots.rs:25-86`, `src/root_math.rs:84-163`, `src/fit.rs:182-200` |
| **REV-NUM-06** | Exact `erfcx` Asymptotic `CLs` Eliminating 38$\sigma$ Underflow & $C^1$/$C^0$ Kink Handling (`RooBifurGauss`, `1e-9` Crop) | `BUG / HARDENING` | **P1** | S | Pre-Wave-3 | `src/stats.rs:219-235, 710-717`, `src/model.rs:205-209, 441-445` |
| **REV-NUM-07** | Eliminate $O(M_t^2 B_t)$ Template Gradient Blowup, Double $O(N^3)$ Eigen & Wasted Hessians in Scans/Impacts | `PERFORMANCE` | **P0** | M | Pre-Wave-3 | `src/model.rs:418-457, 1972-1978, 2041-2048`, `src/fit.rs:769-819`, `src/stats.rs:123-154`, `src/impacts.rs:44-72, 287-323` |
| **REV-NUM-08** | Zero-Allocation Compiled SSA Bytecode Evaluator & Cache-Friendly SoA / SIMD Hot-Loop Architecture | `ARCHITECTURAL` | **P1** | L | Wave-3 | `src/formula.rs`, `src/model.rs:1530-2093`, `src/physics_model/{mod,builtin}.rs` |
| **REV-NUM-09** | Exact Analytic Forward-over-Reverse Hessian-Vector Products (`Model::hvp`) & Exact BB-Lite Schur Complement | `BEYOND-COMBINE` | **P0** | L | Wave-3 | `src/model.rs`, `src/formula.rs`, `src/fast_scan.rs:463-552`, `src/diagnostics.rs:40-55, 771-788` |
| **REV-NUM-10** | Matrix-Free Preconditioned Trust-Region Newton-CG (Steihaug-Toint / TRON) Replacing Naive L-BFGS + LU-Newton | `BEYOND-COMBINE` | **P0** | L | Wave-3 | `src/fit.rs:686-765`, `src/lbfgs.rs` |
| **REV-NUM-11** | Sparse & Arrowhead-Block Linear Algebra (`faer` LDLT, Graph-Colored Exact Hessians, Partial Lanczos) | `ARCHITECTURAL` | **P1** | L | Wave-3 | `Cargo.toml`, `src/fit.rs:769-819`, `src/diagnostics.rs:955-1191`, `src/unfolding.rs:482-506, 843-849` |
| **REV-NUM-12** | Gradient-Based $O(N)$ `RobustHesse`, `NaN`/`+inf` Hardening & Modified-Cholesky Covariance Repair | `BEYOND-COMBINE` | **P1** | M | Wave-3 | `src/robust_hesse.rs:45-234` |
| **REV-NUM-13** | Envelope-Theorem Tangent Continuation, Exact-Derivative 1D Crossings & Adaptive 2D/3D Contour Tracing | `BEYOND-COMBINE` | **P1** | L | Wave-3 | `src/multidim.rs:1496-2455`, `src/stats.rs:123-164`, `src/unfolding.rs:642-777` |
| **REV-NUM-14** | Parallel QMC Multi-Start, Physics-Symmetry Seeding, Homotopy Continuation & Deflated Newton Global Optimization | `BEYOND-COMBINE` | **P1** | M | Wave-3 | `src/fit.rs:208-336` |
| **REV-NUM-15** | Variance-Reduced `HybridNew` & `FeldmanCousins`: CRN, B-Only Reuse, Logistic Curve Fit & Tail Importance Sampling | `BEYOND-COMBINE` | **P1** | L | Wave-4 | `src/toys/hybrid_new.rs`, `src/toys/test_stats.rs`, `src/toys/mod.rs`, `src/toys/feldman_cousins.rs` |
| **REV-NUM-16** | Automatic Affine/Diagonal Parameter Scaling & Multi-Scale Numerical Pathology Benchmark Suite | `PERFORMANCE` | **P2** | M | Wave-4 | `src/fit.rs`, `src/lbfgs.rs`, `src/diagnostics.rs:679`, `benches/` |

---

## Detailed Technical Findings

---

### REV-NUM-01 — Catastrophic Cancellation in Unoffset Raw Poisson & `gmN` NLL

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/model.rs:1879-1895`, `src/model.rs:2056-2071`, `src/model.rs:1742-1785`, `src/lbfgs.rs:252-261, 327`, `src/robust_hesse.rs:105, 135`, `src/fast_scan.rs:535-539`, `src/unfolding.rs:519-523`

#### Combine's Concession
Combine's `CachingAddNLL::evaluate()` (`src/CachingNLL.cc:381, 394, 595–722`) and RooFit's default `--X-rtd MINIMIZER_rooFitOffset=1` subtract both a per-channel Stirling/total-rate shift ($W_c - W_c\ln W_c$) and dynamic `constantZeroPoint_` / `zeroPoint_` offsets specifically to avoid catastrophic cancellation in Minuit2. Even so, Combine's offsetting is notorious for FAQ #18 confusion (negative `nll_min`), per-channel `CachingAddNLL` vs `ChannelSumNLL` divergence, and `B5` (`CachingNLL.cc:1165` `isnormal || pdfval > 0` bug).

#### Current `v0.5.0` State
`Model::nll_and_grad` sums the **raw unoffset** Poisson and `gmN` negative log-likelihood directly (`src/model.rs:1879-1890, 2068`):
```rust
let log_term = if empty[j] { 0.0 } else { self.n_obs[j] * mu_b[j].ln() };
nll += mu_b[j] - log_term;
```
**Concrete Failure Scenario (High-Statistics CMS W/Z / Inclusive Jets / Drell-Yan / Top Card):**
Consider a 200-bin differential measurement with $n_b = 10^7$ events per bin ($\sum n_b = 2\times 10^9$):
1. Each bin contributes $\mu_b - n_b \ln \mu_b \approx -1.51 \times 10^8$; total `nll` is $\approx -3.02 \times 10^{10}$.
2. The IEEE-754 `f64` ULP at $3.02 \times 10^{10}$ is $3.02 \times 10^{10} \times 2^{-52} \approx 6.7 \times 10^{-6}$.
3. **Every downstream numerical algorithm degrades or fails:**
   - `lbfgs.rs:252`: `options.ftol * |f| = 1e-15 * 3.02e10 = 3.02e-5` triggers **premature false convergence** while the optimizer is still $\Delta\mathrm{NLL} \sim 10^{-3}$ away from the minimum and $\|\nabla_{\text{proj}}\|_\infty \gg 1$.
   - `lbfgs.rs:327`: Armijo check `f > f0 + C1 * a * slope0` becomes pure roundoff noise whenever $|a \cdot \text{slope}_0| \lesssim 10^{-4}$, causing line-search failures (`"ABNORMAL: LINE SEARCH FAILED"`).
   - `robust_hesse.rs:105, 135`: Second finite differences of `nll(&p) - f0` targeting $\Delta\mathrm{NLL} = 0.1$ lose **5–6 digits** before dividing by $h^2$, corrupting off-diagonal Hessian entries and creating spurious negative eigenvalues.
   - `stats.rs:158` / `multidim.rs:1436` / `test_stats.rs:202`: Computing $q = 2(\mathrm{NLL}(\mu) - \mathrm{NLL}(\hat\mu))$ near the minimum loses 10–11 digits; for small signals ($q_0 \sim 10^{-3}$), $Z = \sqrt{q_0}$ has $> 10\%$ rounding error!
4. Even `unfolding.rs:520` (`mu - n + n * (n / mu).ln()`) suffers severe intra-bin cancellation when $|\mu - n| / n \ll 1$ because $(n / \mu).\ln() \approx -\delta + \delta^2/2$ cancels against $\mu - n = n\delta$.

#### Recommended Superior Implementation
Compute the **exact non-negative saturated Poisson deviance** $D_b(\mu_b, n_b) = \mu_b - n_b - n_b \ln(\mu_b / n_b) \ge 0$ internally inside `Model::nll_and_grad`, using a cancellation-free `ln_1p` + Taylor/Horner evaluation and compensated (Neumaier) summation:
```rust
/// Exact half-deviance d(mu, n) = mu - n - n * ln(mu / n) >= 0 to ~52 bits for all mu > 0, n > 0.
#[inline]
fn poisson_half_deviance(mu: f64, n: f64) -> f64 {
    if n == 0.0 {
        return mu;
    }
    let delta = (mu - n) / n;
    if delta.abs() < 1e-2 {
        // delta - ln(1 + delta) = delta^2 * (1/2 - delta/3 + delta^2/4 - delta^3/5 + delta^4/6 - delta^5/7 + delta^6/8)
        // Truncation error at |delta| = 1e-2 is <= 1e-18 / 9 < f64::EPSILON / 20.
        let d = delta;
        let poly = (((((-1.0 / 9.0 * d + 1.0 / 8.0) * d - 1.0 / 7.0) * d + 1.0 / 6.0) * d
            - 1.0 / 5.0)
            * d
            + 0.25)
            * d
            - 1.0 / 3.0;
        n * (d * d * (0.5 + d * poly))
    } else if delta.abs() < 0.5 {
        n * (delta - delta.ln_1p())
    } else {
        mu - n - n * (mu / n).ln()
    }
}
```
- Apply the **exact same `poisson_half_deviance(v, g)`** to `self.poisson` (`gmN` and per-process MC-stat Poisson constraints at `src/model.rs:2068`).
- Store a precomputed `pub saturated_offset: f64` (`sum_b (n_b - n_b * ln(n_b)) + sum_p (g_p - g_p * ln(g_p))`) on `Model` (updated in `Model::with_data`).
- Expose `Model::deviance_and_grad(&self, params)` (strictly $\ge 0$, $O(1)$ near the minimum — used by **every** optimizer, Hessian, `RobustHesse`, `Profile`, `MultiDimFit`, `FastScan`, and `toys::test_stats`), while keeping `Model::nll_and_grad` returning `deviance + self.saturated_offset` only at external reporting boundaries (or returning `deviance` with a clearly documented offset accessor).
- Accumulate bin terms with Neumaier compensated summation (`sum`, `comp`) so even 10,000-bin models maintain full 53-bit sum accuracy.

#### Verification Criteria
1. On a synthetic 100-bin counting card with $n_b = 10^9$ and true signal $\mu = 1 + 10^{-5}$ ($2\Delta\mathrm{NLL} \approx 10^{-1}$): verify `deviance_and_grad` matches quadruple-precision (`f128`/arbitrary-precision Python `mpmath`) $2\Delta\mathrm{NLL}$ to `< 1e-13` relative error (vs `v0.5.0` failing at `~1e-3`).
2. Verify `poisson_half_deviance(n * (1.0 + d), n)` has relative error `< 5e-16` across $d \in [-0.999, 10^6]$ including $d = \pm 10^{-8}, \pm 10^{-4}, \pm 10^{-2}$.
3. Confirm existing `combine-fit` integration tests match `nll = deviance + saturated_offset` to within `< 1e-10` on standard cards while converging cleanly on $n_b = 10^{10}$ stress cards.

---

### REV-NUM-02 — Analytic Gradient Bug on Zero-Count BB-Lite Bins, `cell_stats` Zero-Limit Bug & Division-Free `bb_profile`

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/model.rs:1677-1712`, `src/model.rs:1855-1929`, `src/model.rs:2049-2055`

#### Combine's Concession
Combine (`CMSHistErrorPropagator.cc:192–261`) solves the Barlow-Beeston-lite quadratic via Citardauq's formula on $b = T + V/T - g$ and $c = V - n - (V/T)g$ (which still divides by $T$ and cancels in $b^2 - 4c$), floors $\mu_b$ at `1e-9` without analytic gradients, and relies on Minuit2 finite differences (which crash or wander near zero-count pinning kinks).

#### Current `v0.5.0` State
Three distinct mathematical/numerical bugs exist in `src/model.rs`:

1. **Wrong Analytic Gradient on Pinned Zero-Count BB-Lite Bins (`src/model.rs:1855-1864, 1904-1929`):**
   For an unfrozen BB-lite bin observing $n_b = 0$ with $T_b > 0$, minimizing $\mu_b + \frac{1}{2}(x_b - g_b)^2$ subject to $\mu_b = V_b + T_b x_b \ge 0$ pins $x_b = -V_b / T_b$ ($\mu_b = 0$) whenever $T_b^2 > V_b + T_b g_b$ — **which occurs for positive $V_b \ge 0$** (the exact regime flagged by `Model::warnings` at line 1725!). On this pinned branch, the bin's exact NLL is:
   $$\mathrm{NLL}_b(V_b, T_b) = \frac{1}{2}\left(-\frac{V_b}{T_b} - g_b\right)^2 \implies \frac{\partial \mathrm{NLL}_b}{\partial V_b} = -\frac{x_b - g_b}{T_b} = \frac{V_b}{T_b^2} + \frac{g_b}{T_b}, \quad \frac{\partial \mathrm{NLL}_b}{\partial T_b} = x_b\left(-\frac{x_b - g_b}{T_b}\right).$$
   Because `src/model.rs:1855` explicitly restricts `bb_pinned_zero[j] = true` to **`&& nu_b[j] < 0.0`**, any pinned bin with $0 \le V_b < T_b^2 - T_b g_b$ falls through to line 1911 and uses **`pull[j] = 1.0`**!
   - **Concrete Failure Scenario:** Take $n_b = 0$, $V_b = 0.02$, $T_b = 0.5$, $g_b = 0$. The true partial derivative $\partial\mathrm{NLL}_b/\partial V_b = 0.02 / 0.25 = \mathbf{0.08}$, whereas `nll_and_grad` reports $\mathbf{1.0}$ (**$12.5\times$ error**, diverging to $\infty\times$ relative error as $V_b \to 0^+$)! This causes the analytic gradient to disagree with the actual NLL slope, breaking L-BFGS-B's Wolfe line search (`"ABNORMAL: LINE SEARCH FAILED"`) and creating huge asymmetry in `hessian_fg`!

2. **Wrong `cell_stats` Poisson Gradient at `params[s.param] == 0.0` (`src/model.rs:2052`):**
   Line 1610 multiplies `shape[s.cell]` by `params[s.param] / n`. Then line 2052 computes the derivative with respect to `params[s.param]` as:
   ```rust
   Some(n) => pb * c * (shape[s.cell] / params[s.param].max(f64::MIN_POSITIVE)).max(0.0) * if n > 0.0 { 1.0 } else { 0.0 },
   ```
   When `params[s.param] == 0.0` (an attainable lower bound for low-$n$ Poisson MC-stat parameters), `shape[s.cell]` is `0.0`, so `0.0 / f64::MIN_POSITIVE = 0.0` instead of the true non-zero derivative `pb * c * raw_shape[s.cell] / n`! Furthermore, `.max(0.0)` silently clamps valid **negative** derivatives when `shape[s.cell] < 0` or `pb < 0`? Wait: `(shape / param).max(0.0)` only clamps `shape/param`, which is $\ge 0$ for non-negative shapes, but at `param == 0` it zeroes the gradient completely, trapping the optimizer at the lower bound!

3. **Overflow, Cancellation & Roundoff Negative Discriminant in `bb_profile` (`src/model.rs:1694-1709`):**
   ```rust
   let b = tj + v / tj - g;
   let c = v - n - (v / tj) * g;
   let disc = (b * b - 4.0 * c).max(0.0);
   ```
   - When $T_j \ll V_j$ (e.g., high-statistics MC bin or suppressed process where $V_j / T_j > 10^{154}$), `b * b` overflows to `+inf` -> `tmp = -inf` -> `c / tmp = 0.0` (wrong whenever $x_j \ne 0$).
   - When $g \ne 0$ (Asimov / frequentist toys), `c = v - n - (v / tj) * g` amplifies roundoff by $V_j / T_j$.
   - Near $n = 0$ and $V_j \approx T_j^2$, `b * b - 4.0 * c` subtracts nearly equal numbers of magnitude $4 T_j^2$, losing half its precision or flipping negative and clamping to `0.0`.

#### Recommended Superior Implementation
1. **Fix `bb_pinned_zero` uniformly for ALL $V_b$ (including $V_b \ge 0$):**
   Remove the `&& nu_b[j] < 0.0` restriction at `src/model.rs:1855`. Whenever `empty[j] && self.bb[j] && self.bb_frozen[j].is_none() && t[j] > 0.0`, compute `x_pin = -nu_b[j] / t[j]` and `x_int = self.bb_gobs[j] - t[j]`; if `x_pin > x_int && x_pin >= lo && x_pin <= hi`, set `bb_pinned_zero[j] = true`, `x[j] = x_pin`, `mu_b[j] = 0.0`, and `pull[j] = -(x[j] - self.bb_gobs[j]) / t[j]`. (Note: at the transition boundary $x_{\text{pin}} = x_{\text{int}}$, $-(x_{\text{int}} - g_b)/T_b = -(-T_b)/T_b = 1.0$, so the gradient is **strictly $C^0$-continuous across the transition**!)
2. **Fix `cell_stats` Poisson gradient without dividing by `params[s.param]`:**
   Save the pre-`cell_stats` raw template shape `raw_shape[s.cell]` for each `CellStat` (only `self.cell_stats.len()` floats, not all cells!), and compute `grad[s.param] += pb * c * raw_shape / n` directly.
3. **Replace `bb_profile` quadratic solver with the exact division-free shifted-variable `hypot` identity:**
   Substituting $u = x - g$ into $x^2 + (T + V/T - g)x + (V - n - gV/T) = 0$ yields the exact identity:
   $$u^2 + \left(T + \frac{V}{T} + g\right)u + (V + T g - n) = 0, \qquad \Delta = \left(\frac{V}{T} + g - T\right)^2 + 4n \ge 0.$$
   Multiplying through by $T > 0$ eliminates **all** divisions by $T$ on the normal branch ($V + T g + T^2 \ge 0$):
   ```rust
   // Exact shifted root u = x - g with zero V/T overflow and zero b^2 - 4c cancellation:
   let mu0 = v + tj * g;                  // expectation at x = g (so mu0 - n == 0 on Asimov!)
   let tb = mu0 + tj * tj;                // T * b_u
   let td = (mu0 - tj * tj).hypot(2.0 * tj * n.max(0.0).sqrt()); // T * sqrt(disc) >= 0, NEVER overflows/cancels!
   let u = if tb >= 0.0 {
       let denom = tb + td;
       if denom > 0.0 { -2.0 * tj * (mu0 - n) / denom } else { 0.0 }
   } else {
       (-tb + td) / (2.0 * tj)
   };
   x[j] = (g + u).clamp(lo, hi);
   ```
   Verify all regimes: (a) on Asimov ($n = \mu_0$), `mu0 - n == 0.0` gives **exact** $x = g$; (b) as $T \to 0^+$, $u \to -T(\mu_0 - n)/\mu_0$ smoothly without dividing by $T$; (c) at $n = 0, g = 0$, $u = -T$ for $V \ge T^2$ and $u = -V/T$ for $V < T^2$ **to the last bit**!

#### Verification Criteria
1. Finite-difference gradient check (`|grad_analytic - grad_fd| < 1e-8 * scale`) on a zero-observation BB-lite bin sweeping $V_b / T_b^2 \in \{0.01, 0.2, 0.8, 0.99, 1.01, 2.0\}$ and $g_b \in \{-1, 0, +1\}$.
2. Finite-difference gradient check for a `cell_stats` Poisson parameter evaluated **exactly at `params[s.param] = 0.0`** (one-sided FD `+1e-7`) verifying exact match instead of `0.0`.
3. Unit test of `bb_profile` across extreme scales ($T_j = 10^{-200}, V_j = 10^{10}$; $n = 0, V_j = T_j^2$; Asimov $n = V_j + T_j g_j$ with $g_j = 5.0$) verifying residual $|(V_j + T_j x_j - n_j)/(V_j + T_j x_j) \cdot T_j + (x_j - g_j)| < 10^{-14}$ with zero `NaN`/`Inf`.

---

### REV-NUM-03 — Newton Polish Saddle False-Convergence (`edm < 0`), Stale Final Hessian & Fixed `step = 1e-5` FD Cancellation

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/fit.rs:344-527`, `src/fit.rs:719-767`

#### Combine's Concession
Minuit2 MIGRAD uses DFP/BFGS rank-2 updates with line search and falls back to `CascadeMinimizer` strategy escalations (0 $\to$ 1 $\to$ 2) + SIMPLEX when encountering non-PD Hessians, while HESSE adapts per-parameter step sizes iteratively using `MnHesse` (still $O(N^2)$ scalar NLL evaluations, prone to failure at loose tolerance `0.1`).

#### Current `v0.5.0` State
Four concrete numerical bugs exist in `fit_with`'s Newton polish and `hessian_fg`:

1. **Indefinite Saddle-Point False Exit (`src/fit.rs:734-747`):**
   ```rust
   let solved = h_move.lu().solve(&g_move);
   ...
   edm = 0.5 * g_move.dot(&step_move);
   if edm.is_finite() && edm < tolerance {
       break;
   }
   ```
   When `x` lands near a saddle point or non-convex ridge (common in same-sided `lnN`, BB-lite secondary saddles, `interferenceModel`, or quadratic SMEFT), $H_{\text{move}}$ has negative eigenvalues and `edm = 0.5 * g^T H^{-1} g` can be **strictly negative** (e.g., `edm = -12.4`). Because line 745 checks `edm < tolerance` without `edm >= 0.0`, Newton **immediately breaks out of the loop**, never takes a descent step, and fails the fit with `"Hessian not positive definite"`. Even if `edm >= 0.0` were added, `h_move.lu().solve(&g_move)` on an indefinite Hessian moves **uphill** along negative-curvature eigenvectors, causing the backtracking loop (`lines 751-756`) to stall.

2. **Stale Hessian & Unsafeguarded Backtracking (`src/fit.rs:748-767`):**
   - Backtracking only checks `scale > 1e-4` (13 halvings) — near a domain wall (`mu_b <= 0` for $r < 0$), a Newton step can overshoot by $10^6\times$ the wall distance and immediately abort polish.
   - Accepting `f_new <= f_old` (line 757, no Armijo sufficient-decrease condition) allows zero-progress iterations (`f_new == f_old`) to burn all `max_newton = 50` full $2N$-eval FD Hessians at the same point!
   - If the loop completes `it == max_newton - 1` and updates `x = new` (line 758), `h` and `edm` used for `covariance`, `errors`, `eigenvalues`, and `converged` at lines 766–820 are **stale** (evaluated at the *previous* iterate!).

3. **Fixed Absolute `step = 1e-5` in `hessian_fg` (`src/fit.rs:344-527, 726`):**
   `fit.rs:726` passes a hardcoded absolute `step = 1e-5` for **every** parameter regardless of magnitude:
   - **Catastrophic cancellation on large parameters:** In `transfer.rs` / `ABCD` models (floating per-bin yields `tf_bin_k` initialized to `n_obs`) or high-count `gmN` parameters with $x_i = 10^9$, `x[i] + 1e-5` retains only ~20 ULPs ($\sim 5\%$ relative step error!), and for $x_i \ge 10^{11}$, `x[i] + 1e-5 == x[i]` identically in `f64`, producing an **all-zero Hessian column**!
   - **Domain/bound overshoot on small parameters:** For small Wilson coefficients ($|x_i| \sim 10^{-5}$) or `transfer` yields near `min_yield = 1e-6`, `step = 1e-5` is $10\times$ larger than the parameter itself, jumping across `0` or into non-finite walls on every probe.
   - **One-sided step mismatch:** Lines 408, 441, 481, 494 use $O(h)$ one-sided differences with `step = 1e-5` (optimal central step for gradient FD is $\epsilon_{\text{mach}}^{1/3} s_i \approx 6\times 10^{-6} s_i$, whereas optimal one-sided step is $\epsilon_{\text{mach}}^{1/2} s_i \approx 1.5\times 10^{-8} s_i$), while lines 386/419 shrink `safe_h` down to `1e-10`, amplifying gradient roundoff by $5\times 10^9$!

4. **Silent Zero Columns & Masked Asymmetry (`src/fit.rs:410, 443, 468, 473, 504-516, 526`):**
   If finite-difference probes fail, `hessian_fg` silently emits `vec![0.0; n]` (forcing singularity without diagnostics), and `(&h + h.transpose()) * 0.5` silently averages away huge asymmetries $\|H - H^T\|_\infty$ caused by kinks, domain walls, or wrong step sizes.

#### Recommended Superior Implementation
*(Pre-Wave-3 immediate hardening before `REV-NUM-09`/`REV-NUM-10` replace FD Newton entirely)*:
1. **Scale-aware adaptive FD step in `hessian_fg`:** Compute per-parameter characteristic scale $s_i = \max(|x_i|, \sigma_{\text{prior},i}, 10^{-3})$ (bounded by `0.25 * (hi - lo)` if finite) and use central step $h_i = 6\times 10^{-6} \cdot s_i$ with floating-point exact representation trick `let temp = x[i] + h_i; let h_exact = temp - x[i];` (guaranteeing exact denominator `(x + h) - (x - h)`!). For one-sided differences, use $h_{1,i} = 1.5\times 10^{-8} \cdot s_i$ (or 2nd-order 3-point one-sided formula $(-3 g_0 + 4 g_1 - g_2)/(2h)$ to keep $O(h^2)$ accuracy at bounds!).
2. **Track & report FD asymmetry + failed columns:** Compute `max_asym = max_{i<j} |H_{ij} - H_{ji}| / max(|H_{ii} H_{jj}|.sqrt(), 1.0)` and attach a structured warning if `max_asym > 1e-3` or any column failed.
3. **Modified-Newton (Levenberg-Marquardt / Modified Cholesky) polish:**
   - Replace `h_move.lu().solve(&g_move)` with **Cholesky `LL^T` on $H_{\text{move}} + \lambda I$** (starting at $\lambda = 0$; if Cholesky fails, add $\lambda = \max(10^{-6}\max_i |H_{ii}|, 10^{-8})$ and multiply by $10$ until SPD, guaranteeing a strict descent direction $g^T p < 0$!).
   - Require **`edm >= 0.0 && edm < tolerance && lambda == 0.0`** to declare Newton convergence.
   - Use Armijo backtracking (`f_new <= f_old - 1e-4 * scale * g_dot_p`) down to `scale > 1e-12` (40 halvings, not 13!), and break cleanly on stalled `f_new >= f_old`.
   - Re-evaluate `h` once after the loop if the final iteration updated `x`.

#### Verification Criteria
1. Synthetic saddle-point test $f(x, y) = x^2 - y^2 + 0.1 y^4$ started at $(10^{-3}, 10^{-4})$: verify modified Newton escapes the saddle (`y -> ±sqrt(5)`) instead of exiting with `edm < 0`.
2. High-scale `ABCD`/`gmN` test with $x_i = 10^{10}$: verify `hessian_fg` relative error against analytic Hessian is `< 1e-7` (vs `v0.5.0` failing with $> 10^{-1}$ error / zero columns).
3. Verify zero stale-Hessian discrepancy when `max_newton = 1` triggers a step update.

---

### REV-NUM-04 — L-BFGS-B Scale-Dependent Curvature Drop, Premature `ftol` Exit on Bound Hits & Missing Generalized Cauchy Point

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/lbfgs.rs:67-69`, `src/lbfgs.rs:155-263`, `src/lbfgs.rs:305-352`

#### Combine's Concession
Minuit2 does not use L-BFGS-B; it transforms bounded parameters via $\theta_{\text{ext}} = a + \frac{b-a}{2}(\sin\theta_{\text{int}} + 1)$ (`MnUserTransformation`), which introduces artificial periodicity, vanishing Jacobian $\cos\theta_{\text{int}} \to 0$ at bounds, and non-convexity even for linear/quadratic models.

#### Current `v0.5.0` State
`src/lbfgs.rs` provides a clean custom L-BFGS-B implementation, but carries four subtle, impactful algorithmic flaws:

1. **Scale-Dependent Curvature Pair Rejection (`src/lbfgs.rs:232`):**
   ```rust
   if sy > f64::EPSILON * dot(&y, &y) {
   ```
   Since $s^T y / y^T y \approx 1 / L_{\text{local}}$ has physical units of inverse curvature (`[x]/[g]`), this condition is **not scale-invariant**. On a stiff likelihood (e.g., high-statistics $10^8$-count bin with tight `constr` $\delta = 10^{-4}$, or poorly scaled multi-scale models where one coordinate has curvature $\kappa_1 = 10^{10}$ while another has $\kappa_2 = 1$), $y^T y = \sum \kappa_i^2 s_i^2$ dominates $s^T y = \sum \kappa_i s_i^2$ so $(s^T y)/(y^T y) < \epsilon_{\text{mach}}$ even for a **strictly convex quadratic** — silently rejecting curvature pairs and collapsing L-BFGS to unpreconditioned steepest descent!

2. **Premature `ftol` Termination on Any Tiny Bound-Hit Step (`src/lbfgs.rs:188-197, 252-261`):**
   Because line 188 clamps the search step to `a_max` (the **first** bound encountered along `d`), whenever any single variable is within $10^{-14}$ of a bound with $d_i$ pointing toward it:
   - `a_max` is $10^{-14}$,
   - `line_search` immediately returns `lo_point` at `a_max` (`line 345`),
   - `f_old - f` is $O(10^{-14}) \le \text{ftol} \cdot \max(|f|, 1)$,
   - Line 252 **immediately terminates L-BFGS-B with `"CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH"`** — even when the other 500 free variables have $\|\nabla_{\text{proj}}\|_\infty = 10^4$!
   In `toys::test_stats::fast_minimize` (`src/toys/test_stats.rs:502`), this triggers expensive fallbacks to `fit::fit` (full $O(N^3)$ Hessian/eigen!) on toys, and in `fit_with` hands an unconverged point far from the minimum to the FD-Hessian Newton loop!

3. **No Generalized Cauchy Point (GCP) / Subspace Minimization (`src/lbfgs.rs:155-197`):**
   As noted in `src/lbfgs.rs:13-14`, `minimize` stops along `d` at the first bound `a_max` instead of tracing the piecewise-linear projected gradient path $x(t) = \Pi_{[l,u]}(x - t g)$ across breakpoints $t_i$ (Byrd, Lu, Nocedal, Zhu 1995). On models with $K$ active box bounds (e.g., `lnU`/`shapeU` nuisances, `transfer` `min_yield` floors, or `with_combine_ranges()` pulling multiple nuisances to $\pm 7$), L-BFGS-B burns $O(K)$ iterations hitting one bound per iteration and corrupting the $(s, y)$ history with bound-truncated steps!

4. **Dangerous Unit-Norm First Step & 20-Evaluation Line-Search Cap (`src/lbfgs.rs:69, 198-202, 322`):**
   When `history.is_empty()`, line 199 sets `first = 1.0 / ||d||` (making $\| \text{first} \cdot d \|_2 = 1.0$ regardless of parameter scale or gradient norm!). Near a solution where $\|g\| = 10^{-5}$ on a parameter of scale $10^{-4}$, a step of length `1.0` jumps $10^4\times$ too far, often across a negative-yield domain wall (`+inf`); with only `LINE_SEARCH_EVALUATIONS = 20`, bisection only reaches $2^{-20} \approx 9.5 \times 10^{-7}$ and fails before reaching a feasible $10^{-8}$ step.

#### Recommended Superior Implementation
1. **Scale-invariant curvature condition:** Replace line 232 with the Cauchy-Schwarz angle test `sy > 1e-12 * dot(&s, &s).sqrt() * dot(&y, &y).sqrt()` (guaranteed scale-invariant, and safe whenever $s^T y > 0$ with angle $< 90^\circ - 10^{-12}$).
2. **Guard `ftol` termination against bound-hit & large-gradient false stops:**
   - Never trigger `ftol` termination on an iteration that hit `a_max` (active set changed — the next iteration frees the remaining variables!).
   - Require **2 consecutive** small relative reductions (or `pg_norm <= 1e-3 * options.gtol.sqrt()` alongside `ftol`) before accepting `ftol`-only convergence.
3. **Implement Byrd–Lu–Nocedal–Zhu Generalized Cauchy Point (GCP) + Projected Backtracking:**
   - Compute exact breakpoints $t_i = (x_i - l_i)/g_i$ (if $g_i > 0$) or $(x_i - u_i)/g_i$ (if $g_i < 0$), sort active breakpoints ($O(n \log n)$ via binary heap for early exit), and step along the piecewise-linear projected path using the compact L-BFGS matrix representation $B_k = \theta I - W M W^T$ ($W \in \mathbb{R}^{n \times 2m}$, $M \in \mathbb{R}^{2m \times 2m}$, $O(m^2)$ per breakpoint) to identify the exact active set in **one** iteration instead of $K$!
   - Alternatively (even simpler and zero-allocation), use **projected-arc line search** $x(\alpha) = \Pi_{[l, u]}(x + \alpha d)$ (Bertsekas two-metric projection / Moré–Toraldo) so multiple variables can enter bounds simultaneously on a single step!
4. **Adaptive first step & higher LS budget:** Replace `first = 1.0 / ||d||` with `first = (1.0 / ||d||).min(1.0).min(0.1 * x_scale / ||d||.max(1e-30))` (or quadratic trial step `min(1.0, 2.0 * (f - f_prev).abs() / (-slope0))`), increase `LINE_SEARCH_EVALUATIONS` to `40`, and pre-allocate `free`, `q`, `d`, `s`, `y`, `point` scratch buffers outside the main loop.

#### Verification Criteria
1. Bound-constrained quadratic $\min_{x \ge 0} \sum_{i=1}^{100} (x_i + 1)^2$ started at $x_i = 10^{-14} \cdot i$: verify `v0.5.0` prematurely terminates via `ftol` on iter 1, while fixed L-BFGS-B converges to $x^* = 0$ with `pg_norm < 1e-12` in $< 5$ iterations.
2. Stiff multi-scale quadratic $\frac{1}{2}(10^{12} x_1^2 + x_2^2)$: verify scale-invariant curvature check preserves full L-BFGS superlinear convergence (< 10 iterations vs steepest-descent collapse).
3. Regression test on all 320+ existing `combine-fit` tests confirming equal or lower iteration/evaluation counts.

---

### REV-NUM-05 — AD Domain Singularities (`sqrt(0)` SBI, `pow`, `0*inf`), `brentq`/`igam` `NaN` Traps & `Rng::poisson` Bug

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/formula.rs:354-389, 604, 640-649`, `src/physics_model/builtin.rs:1223-1225`, `src/model.rs:435, 450, 1797, 1829, 2089`, `src/roots.rs:25-86`, `src/root_math.rs:84-163`, `src/fit.rs:182-200`

#### Combine's Concession
Combine's `HiggsWidth` SBI model (`HiggsWidth.py`) works around `sqrt(r)` at $r=0$ only because Minuit2 uses finite differences at $r > 0$ (and RooFit silently ignores derivative infinities); Combine's `RooParametricHist` suffers `0 * inf = NaN` (`B9`), `CachingNLL.cc:1165` evaluates `log(pdfval < 0)` (`B5`), and `Cephes` in ROOT has identical `NaN` guards omitted.

#### Current `v0.5.0` State
Six concrete corner-case floating-point bugs across `formula.rs`, `model.rs`, `roots.rs`, `root_math.rs`, and `fit.rs`:

1. **`interferenceModel` SBI (`HiggsWidth`) Always Returns `NLL = +inf` at $r = 0$ (`src/formula.rs:354-357`, `src/physics_model/builtin.rs:1223-1225`, `src/model.rs:2089`):**
   SBI registers `sqrt(r)`, `r - sqrt(r)`, `1.0 - sqrt(r)` as `YieldExpr`s. At $r = 0.0$ (the physical background-only point needed by `Significance`, `AsymptoticLimits`, and `FitDiagnostics` `fit_b`!):
   - `unary_math("sqrt", 0.0)` returns `(0.0, 0.5 / 0.0) = (0.0, +inf)`.
   - `grad[r]` receives `+inf` (even when `r` is **fixed** at `0.0`!).
   - `Model::nll_and_grad:2089` checks `grad.iter().any(|g| !g.is_finite())` across **ALL** parameters (including fixed ones!) and returns **`(f64::INFINITY, vec![0.0; n])`**!
   Thus **every single background-only evaluation at $r = 0$ fails on SBI models!**

2. **`pow_partials` `NaN` Poisoning on Non-Literal Constant Exponents (`src/formula.rs:374-389, 605, 687`):**
   `pow_partials(x, y, matches!(b.as_ref(), Expr::Number(_)))` evaluates `v * x.ln()` whenever `b` is not literally `Expr::Number(_)` — including `x^-2` (`Expr::Neg(Number(2.0))`), `x^(1+1)`, or `x^c` where `c` is a constant `extArg`. If $x < 0$ (e.g., negative $\kappa_F$ or Wilson coefficient), `x.ln() = NaN`, and `if dc2 != 0.0` (`NaN != 0.0` is `true`!) propagates `NaN` into `adj` / `grad`, triggering `model.rs:2089` to reject valid points!

3. **`0.0 * inf = NaN` in `Model::nll_and_grad` & `inf / inf = NaN` in `shapeN` (`src/model.rs:435, 450, 1797, 1829`):**
   - `self.rate[i] * f[i].exp()` (line 1797) and `base[i] * rp_factor[i] * scale_vec[i]` (line 1829): if a line-search trial sends `f[i] > 709.78` on a cell with `rate[i] == 0.0` or `scale_vec[i] == 0.0` (`r == 0` for signal!), `0.0 * inf = NaN` poisons the entire bin!
   - In `Template::shape` (`src/model.rs:435, 450`): for `shapeN`, `h[b].exp()` without max-shift (`log-sum-exp`) overflows to `+inf` for large trial steps, turning `h[b] / total` into `inf / inf = NaN` even though the normalized density $\frac{h_{0,b} e^{\eta_b - \eta_{\max}}}{\sum_{b'} h_{0,b'} e^{\eta_{b'} - \eta_{\max}}}$ is perfectly finite in $[0, 1]$!

4. **`brentq` Silent Garbage Return on `NaN` Objective (`src/roots.rs:25-86`):**
   `brentq` never checks `fpre.is_finite()` / `fcur.is_finite()`. In Rust, `f64::NAN.is_sign_negative()` is `false` and `NaN != 0.0` is `true`; if `f(xcur)` evaluates to `NaN` mid-search, the bracket collapses blindly and returns `Ok(xcur)` with `f(xcur) = NaN`!

5. **Unbounded Loops on `NaN` in `root_math::{igam, igamc}` (`src/root_math.rs:84-163`):**
   Neither `igam` nor `igamc` guards `!a.is_finite() || !x.is_finite()`, and both use `loop { ... if t <= MACHEP { break; } }`. A `NaN` argument makes `t <= MACHEP` permanently `false`, hanging the thread forever.

6. **`Rng::poisson` PTRS `v == 0.0` Tail-Acceptance Bug (`src/fit.rs:182-200`):**
   In Hörmann's PTRS rejection loop (`lambda >= 30`), line 184 draws `let v = self.uniform();` in `[0, 1)`. Whenever `v == 0.0` (probability $2^{-53}$, deterministic on specific seeds), line 193 (`us < 0.013 && v > us`) fails to reject `0.0`, and line 197 evaluates `(0.0 * inv_alpha / ...).ln() = -inf <= rhs`, **unconditionally accepting any $k \ge 0$** — including $k \sim 10^{15}$ when `u` is near `0.5`!

#### Recommended Superior Implementation
1. **Fix SBI singularity + `model.rs:2089`:**
   - Guard `unary_math("sqrt", x)` at `x == 0.0` (`(0.0, if x == 0.0 { f64::INFINITY } else { 0.5 / s })`), AND in `fit_with` / `Model::nll_and_grad` check finiteness ONLY over **active/free parameters** (passing an optional `free_mask` or skipping `constant`/fixed gradient checks) — AND offer an internal smooth reparameterization $u = \sqrt{r}$ (`r = u^2`, transforming SBI into smooth polynomials `u`, `u^2 - u`, `1 - u`!) for `interferenceModel` SBI!
2. **Fix `pow_partials`:** Statically fold constant subtrees (`Expr::is_const()`) at parse/compile time (so `x^-2` has `y_is_const = true`, and integer powers use `powi`!), and for dynamic exponents check `if x > 0.0 { v * x.ln() } else { 0.0 }` when `dy` isn't needed or return `NaN` only on genuinely differentiable variable exponents with $x \le 0$. Also use `(-x / y) / y` in `Binary('/')` to avoid `y * y` overflow.
3. **Log-sum-exp in `shapeN` & safe zero-skip:** Skip cells with `rate[i] == 0.0 || scale_vec[i] == 0.0` before `exp()`; in `Template::shape` (`self.log && renormalise`), subtract `h_max = max_{b: h0[b] > 0} h[b]` before `exp()` so `f[b]` never overflows to `inf/inf`.
4. **Hardening `roots.rs`, `root_math.rs`, `fit.rs`:**
   - In `brentq`: immediately return `Err("brentq: non-finite function value")` if `!fpre.is_finite() || !fcur.is_finite()`.
   - In `igam`/`igamc`: return `f64::NAN` if `!a.is_finite() || !x.is_finite()` and cap loops at `10_000` iterations.
   - In `Rng::poisson`: use `let v = 1.0 - self.uniform();` (strictly in `(0, 1]`) and `let u = (self.uniform() + 0.5 * 2f64.powi(-53)) - 0.5;` so `us > 0.0` strictly; also cache the second Box-Muller deviate (or use Ziggurat) in `Rng::normal` for a 2× speedup!

#### Verification Criteria
1. Run `interferenceModel` SBI background-only fit (`r = 0`) and `Significance` — verify finite NLL and exact analytic convergence (currently crashes with `+inf`!).
2. Test `Expr::parse("@0^-2")` and `Expr::parse("(@0)^@1")` at `args = [-2.0, 2.0]` (with `@1` fixed) — verify exact finite gradient `0.25` instead of `NaN`.
3. Test `brentq` with a callback returning `f64::NAN` mid-search — verify `Err(...)` instead of bogus `Ok(...)`.
4. Test `igam(f64::NAN, 1.0)` and `igamc(1.0, f64::NAN)` — verify instant `NaN` return instead of hang.
5. Test `Rng::poisson` with mocked `uniform() -> 0.0` — verify no $k > 10^6$ outlier for $\lambda = 30$.

---

### REV-NUM-06 — Exact `erfcx` Asymptotic `CLs` Eliminating 38$\sigma$ Underflow & $C^1$/$C^0$ Kink Handling (`RooBifurGauss`, `1e-9` Crop)

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/stats.rs:219-235, 710-717`, `src/model.rs:205-209, 441-445`

#### Combine's Concession
Combine's `AsymptoticLimits.cc` evaluates `ROOT::Math::normal_cdf_c(z1) / ROOT::Math::normal_cdf_c(z2)` directly, which underflows `0.0 / 0.0` beyond $\sim 38\sigma$ downward fluctuations and aborts limit extraction; Combine's `RooBifurGauss` has a $C^1$ curvature jump at the mode, and `CropUnderflows(1e-9)` creates a $C^0$ kink.

#### Current `v0.5.0` State
1. **38$\sigma$ Underflow Breakdown in `stats::cls_with` (`src/stats.rs:219-235, 710-717`):**
   When $q_\mu > q_A$ (`qtilde = true`), lines 226–227 evaluate:
   ```rust
   pmu = norm_sf((qmu + qa) / (2.0 * mos));
   one_minus_pb = norm_sf((qmu - qa) / (2.0 * mos));
   ```
   When data has a strong downward fluctuation ($z_2 = \frac{q_\mu - q_A}{2\sqrt{q_A}} \gtrsim 38.5$), both `pmu` and `one_minus_pb` underflow IEEE-754 `f64` to `0.0`, forcing `cls = 0.0` and causing `limits_impl` (`src/stats.rs:712-717`) to abort with `"no observed limit: the data are so far below the expectation..."` — even though the **mathematical limit $\mathrm{CL}_s = p_\mu / (1 - p_b)$ is completely smooth, finite, and well-defined**!
2. **$C^1$ Curvature Jump Right at the Asimov Minimum for Asymmetric `param` (`src/model.rs:205-209`):**
   `Constraint::nll_and_grad` switches $\sigma$ discontinuously at `d = value - gobs == 0.0`. On an Asimov dataset (or whenever data agrees with nominal), the MLE lies **directly on the discontinuity `d = 0`**, where the left curvature is $1/\sigma_{\text{down}}^2$ and the right curvature is $1/\sigma_{\text{up}}^2$. Central FD `hessian_fg` mixes both sides into $\frac{1}{2}(\sigma_{\text{down}}^{-2} + \sigma_{\text{up}}^{-2})$ (neither physical width!), and Newton polish can oscillate back and forth across `d = 0`.
3. **$C^0$ Derivative Discontinuity at `Template` `1e-9` Crop (`src/model.rs:441-444`):**
   Hard clamping `if !self.log && h[b] < 1e-9 { h[b] = 1e-9; dh[b] = 0.0; }` creates a sharp $C^0$ kink where L-BFGS-B curvature pairs degrade and FD Hessians spike (`fast_scan.rs:832` explicitly notes this pathology!).

#### Recommended Superior Implementation
1. **Exact `erfcx` Log-Ratio Evaluation for `cls_with` (Zero Underflow to $\infty\sigma$!):**
   Using $\Phi(-z) = \frac{1}{2} e^{-z^2/2} \operatorname{erfcx}(z/\sqrt{2})$ for $z > 0$ (where $\operatorname{erfcx}(t) = e^{t^2}\operatorname{erfc}(t)$ is computed to 53-bit accuracy via Cody's rational Chebyshev approximation or asymptotic continued fraction $\frac{1}{\sqrt{\pi}(t + \frac{1/2}{t + \frac{1}{t + \dots}})}$ for $t > 26$):
   $$\text{For } q_\mu > q_A:\quad z_1 = \frac{q_\mu + q_A}{2\sqrt{q_A}},\; z_2 = \frac{q_\mu - q_A}{2\sqrt{q_A}} \implies \frac{z_1^2 - z_2^2}{2} = \frac{q_\mu}{2}\;\text{(EXACT!)}$$
   $$\mathrm{CL}_s = \exp\!\left(-\frac{q_\mu}{2}\right)\,\frac{\operatorname{erfcx}(z_1 / \sqrt{2})}{\operatorname{erfcx}(z_2 / \sqrt{2})}!$$
   And for $q_\mu \le q_A$ when $z_2 = \sqrt{q_\mu} - \sqrt{q_A} > 6$:
   $$\mathrm{CL}_s = \exp\!\left(\frac{q_A - 2\sqrt{q_\mu q_A}}{2}\right)\,\frac{\operatorname{erfcx}(\sqrt{q_\mu/2})}{\operatorname{erfcx}(z_2/\sqrt{2})}.$$
   This evaluates $\mathrm{CL}_s$ cleanly even for $10^4\sigma$ downward fluctuations (where $p_\mu \sim 10^{-10^7}$) with zero underflow and zero `0/0` failures!
2. **Directional Curvature Awareness at `RooBifurGauss` Mode:**
   In `fit_with` / `Model::hvp`, evaluate directional curvature $\partial^2/\partial \theta^2$ using the side matching the current step sign (projected-gradient sign for active steps), and expose asymmetric directional standard errors $(\sigma_-, \sigma_+)$ in `FitResult` warnings when an asymmetric `param` converges within $10^{-6}$ of `gobs`.
3. **Optional $C^2$ Soft-Floor Mode for Non-Compat Native Fits:**
   Keep exact hard `1e-9` crop in `combine-fit combine` compatibility mode, and provide an opt-in `--smooth-floor` mode replacing $\max(10^{-9}, h)$ with a $C^2$ quintic transition over $[0, 2\times 10^{-9}]$ (matching $h$ identically for $h \ge 2\times 10^{-9}$ and never dropping below $10^{-9}$).

#### Verification Criteria
1. Unit test `cls_with` on a $50\sigma$ and $200\sigma$ downward fluctuation ($q_A = 10$, $q_\mu = 2500$): verify `cls` matches `mpmath` arbitrary-precision $\Phi(-z_1)/\Phi(-z_2)$ to `< 1e-13` relative error and `limits_with` succeeds cleanly (vs `v0.5.0` failing with `"no observed limit"`).
2. Unit test `erfcx(t)` against `scipy.special.erfcx` across $t \in [0, 10^4]$ to `< 2e-15` relative error.
3. Verify an Asimov fit with strongly asymmetric `param` (`-0.2/+1.0`) converges in $< 5$ Newton steps without oscillation.

---

### REV-NUM-07 — Eliminate $O(M_t^2 B_t)$ Template Gradient Blowup, Double $O(N^3)$ Eigen & Wasted Hessians in Scans/Impacts

- **Category:** `PERFORMANCE`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/model.rs:418-457, 1788-1790, 1972-1978, 2041-2048`, `src/fit.rs:769-819`, `src/stats.rs:123-154`, `src/multidim.rs:1095-1163`, `src/impacts.rs:44-72, 287-323`

#### Combine's Concession
Combine runs single-threaded finite-difference MIGRAD + HESSE ($O(N^2)$ scalar evaluations) after every fit even inside `AsymptoticLimits` (`--cminDefaultMinimizerStrategy 1`, FAQ #8), and `combineTool.py -M Impacts` requires manual multi-process/cluster splitting across hundreds of `higgsCombine*.root` files.

#### Current `v0.5.0` State
Five massive, easily-remediated algorithmic scaling cliffs currently sit directly on the hot paths of `v0.5.0`:

1. **$O(M_t^2 B_t)$ Quadratic Template Morphing Gradient (`src/model.rs:2041-2048, 418-457`):**
   For every template $t$ with $M_t$ shape systematics and $B_t$ bins, `nll_and_grad` loops `for (k, m) in t.morphs.iter().enumerate()` and calls `t.shape(params, Some(k))` — which **re-loops over ALL $M_t$ morphs**, re-evaluates `smooth(x, m.region)`, re-runs `h[b].exp()` (`shapeN`), re-crops, and re-normalizes $M_t$ times per call!
   - On a CMS Higgs/top shape card with $M_t = 120$ shape systematics per template (JES split, b-tag, theory, lepton, trigger) across 50 templates of 20 bins: `v0.5.0` performs $50 \times 120^2 \times 20 = \mathbf{1.44 \times 10^7}$ inner morph ops per SINGLE `nll_and_grad` call instead of $50 \times 120 \times 20 = 1.2 \times 10^5$ (**$120\times$ wasted work!**).

2. **Redundant Second $O(N^3)$ Dense Eigendecomposition + Third $O(N^3)$ Matrix Inverse (`src/fit.rs:769-819`):**
   - Line 770 computes `h.clone().symmetric_eigen()` ($O(N^3)$, single-threaded pure-Rust `nalgebra`).
   - Lines 778–792 compute **`submatrix(&h, ...).symmetric_eigen()` a SECOND time** even when `held` is all `false` (99% of fits, where `submatrix(&h, ...)` is literally `h` itself!), wasting 100% of a second $O(N^3)$ decomposition!
   - Line 810 then runs a **THIRD** $O(N^3)$ dense LU inversion `h.clone().try_inverse()` instead of Cholesky `LL^T` ($O(N^3/3)$) or reusing the eigendecomposition!
   - At $N = 2000$ nuisances, pure-Rust `nalgebra::symmetric_eigen()` takes ~20–40 s each $\implies$ **50–100 s wasted per fit** in dense linear algebra alone!

3. **Full FD-Hessian + Double $O(N^3)$ Eigen Executed on EVERY Scan / Limit / Impact Point (`src/stats.rs:123-154`, `src/multidim.rs:1095-1163`, `src/impacts.rs:44-72`):**
   - `stats::Profile::nll(r)` runs **two** full `fit()` calls per Brent evaluation (even when warm-start converged cleanly!), computing $4N$ FD gradients + **four** $O(N^3)$ eigendecompositions + two $O(N^3)$ inversions — and **immediately discards everything except `res.nll`**!
   - `multidim::EvalContext::eval_fixed` runs full `fit_with()` (with FD Hessian + 2× eigendecomposition + inverse) at **every single point** of `grid`, `singles`, `cross`, `contour2d`, `random`, and `fromfile` — even when `opts.track_errors.is_empty()`!
   - `impacts::impacts` (`src/impacts.rs:287-323`) iterates **sequentially** (`for name in &names` — zero `rayon` parallelism!) over all $N$ nuisances, executing ~30–40 full $O(N^3)$ `fit()` calls per nuisance ($\implies O(N^4)$ total wall time!!).

4. **`Model::nll(&self, params)` Computes & Discards Full Analytic Gradients (`src/model.rs:1788-1790`):**
   Called $2m^2$ times inside `robust_hesse` (`src/robust_hesse.rs:227`) and on every `fast_scan` asymmetry probe and `EvalContext` `fast_scan` grid point!

5. **Linear Scan + Binary Search Over All Formulas Inside `rate_param_cells` Gradient (`src/model.rs:1972-1978`):**
   For every `(rate_param, cell)` pair, scans all `self.formulas` calling `fm.cells.binary_search(&i)` ($O(\text{nnz}_{\text{rp}} \cdot N_{\text{fm}} \log B)$ per gradient call).

#### Recommended Superior Implementation
1. **Single-Pass Reverse-Mode Adjoint for `Template` Gradients ($O(M_t B_t)$):**
   During the single forward pass in `nll_and_grad`, store per-template `(h_post, f, total, cropped)` (or evaluate directly in a single pass per template). In the reverse pass, compute the bin-level adjoint $\bar{h}_b$ once in $O(B_t)$:
   ```rust
   // Reverse pass for template t: O(B_t + M_t * B_t) instead of O(M_t^2 * B_t)!
   // 1. f_bar[b] = pull[bin] * nu_c[c] * stat_factor[c]
   // 2. If renormalise: dot_f = sum_b f_bar[b] * f[b]; h_bar[b] = (f_bar[b] - dot_f) / total
   //    Else:           h_bar[b] = f_bar[b] / t.integral
   // 3. If t.log: h_bar[b] *= h_post[b]; else if cropped[b]: h_bar[b] = 0.0;
   // 4. For each morph m:
   //      let dcoeff = 0.5 * m.scale;
   //      let (s, ds) = smooth(x, m.region);
   //      let s_eff = s + x * ds;
   //      grad[m.param] += dcoeff * sum_b h_bar[b] * (m.diff[b] + s_eff * m.sum[b]);
   ```
2. **Add `fit::minimize_nll` (Hessian-Free Value/Point Minimizer):**
   - Runs L-BFGS-B (and in Wave 3, matrix-free Newton-CG polish from `REV-NUM-10`) without computing a dense Hessian, eigendecomposition, or covariance!
   - Wire `stats::Profile::nll`, `multidim::EvalContext::eval_fixed` (whenever `opts.track_errors.is_empty()`), and `impacts::Scan::at` to `minimize_nll`!
   - Only run the second cold-start fit in `Profile::nll` / `Scan::at` when the warm-start fails to converge, hits a bound unexpectedly, or when `--deepest` / multimodal verification is enabled.
3. **Parallelize `impacts::impacts` with `rayon::par_iter()`** across nuisances (sorting by `impact` deterministically afterward preserves identical output!).
4. **Fix `fit.rs:778-816`:** Skip the second `symmetric_eigen()` whenever `!held.iter().any(|&b| b)` (reuse `smallest` directly!), and compute covariance via `h.cholesky().map(|c| c.inverse())` falling back to `try_inverse()` only when indefinite.
5. **Implement `Model::nll_only(&self, params)`** (skipping reverse-mode `eval_grad`, `g_nu`, `w`, and all gradient loops) and precompute `cell_formulas: Vec<Vec<usize>>` at `Model::build` time.

#### Verification Criteria
1. Benchmark on a synthetic 50-bin, 100-shape-nuisance template card: verify `nll_and_grad` speedup $\ge 30\times$ and exact bit-level agreement (`< 1e-13`) with old `nll_and_grad`.
2. Benchmark `impacts::impacts` on a 100-nuisance card (8 cores): verify $\ge 30\times$ wall-time speedup (from parallelization + Hessian-free conditional fits) with identical `impacts.json` to `< 1e-6`.
3. Benchmark `fit()` on a 500-nuisance card: verify removing redundant `symmetric_eigen()` + using Cholesky cuts post-polish linear algebra time by $\ge 65\%$.

---

### REV-NUM-08 — Zero-Allocation Compiled SSA Bytecode Evaluator & Cache-Friendly SoA / SIMD Hot-Loop Architecture

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/formula.rs:35-46, 540-694`, `src/model.rs:67-78, 1530-2093`, `src/physics_model/mod.rs:368-425`, `src/physics_model/builtin.rs:1665-1748, 2526-2635`

#### Combine's Concession
Combine's `CachingNLL` uses hand-written C++ array loops for `ProcessNormalization` and `FastTemplate`, but still suffers virtual dispatch, RooFit dirty-flag caches, and heap-allocated `RooFormulaVar` / `RooEFTScalingFunction` trees (`B12`); ROOT's `--nllbackend codegen` attempts to flatten the graph via Cling/Clad JIT compilation at the cost of massive cold-start latency, CVMFS issues, and total incompatibility with `autoMCStats`!

#### Current `v0.5.0` State
Every single call to `Model::nll_and_grad` currently incurs severe memory-allocation and pointer-chasing overhead:
1. **Heap allocation storm:** `nll_and_grad` performs **25+ baseline heap allocations** (`f`, `coefficients`, `base`, `rp_factor`, `scale_vec`, `nu_c`, `shape`, `nu_b`, `t2`, `t`, `x`, `mu_b`, `empty`, `clamped_zero`, `bb_pinned_zero`, `pull`, `g_nu`, `w`, `grad`, `ye_adjoint`, `stat_factor`, plus `expand(x)` in `fit.rs:621` cloning `full`!) **PLUS** `4 * (N_formulas + N_yield_exprs + N_formula_constraints)` allocations inside `Expr::eval_grad` (`args`, `tape`, `adj`, `grad`) and `4` allocations per `Template::shape`. On a 200-bin ABCD/SMEFT/unfolding card, that is **800–2,000+ `malloc`/`free` calls per NLL evaluation**, causing severe allocator contention under `rayon` parallelism (e.g., `HybridNew` or `MultiDimFit --algo grid`)!
2. **Macro-expanded AST bloat with zero CSE:** `physics_model/mod.rs:368-425` (`expand_helpers`) textually expands `kappa_H2` (containing 30+ quadratic terms across `pw_hgg`, `pw_hzg`, etc.) into **every single `(prod, decay)` `YieldExpr`** (`builtin.rs:1734`), duplicating hundreds of `Box<Expr>` nodes that are re-traversed recursively with runtime `String` comparisons (`match (name.as_str(), list.len())`) and slow libm `f64::powf(2.0)` calls instead of `x * x`!
3. **Random-access bin scatter & redundant `LnN` bandwidth:** `Model::cells` is kept in arbitrary datacard order, so `sum_by_bin`, `mc_error`, and `pull[self.cell_bin[i]]` scatter/gather randomly through memory; `LnNColumn` streams both `avg` and `halfdiff` even for symmetric `lnN` nuisances ($\sim 80\%$ of all LHC systematics where `halfdiff == 0` everywhere!).

#### Recommended Superior Implementation
Build a compiled, zero-allocation evaluation engine inside `Model` (zero JIT startup cost — compiles in $< 1\text{ ms}$ in pure Rust!):

1. **CSE-Deduplicated Flat SSA Bytecode (`CompiledExprBank`):**
   Compile all `formulas`, `yield_exprs`, and `formula_constraints` into **one shared flat instruction stream** with hash-consed common subexpression elimination (CSE) and constant folding:
   ```rust
   #[derive(Debug, Clone, Copy)]
   pub enum Op {
       Const(f64),
       Param(u32),
       Add(u32, u32), Sub(u32, u32), Mul(u32, u32), Div(u32, u32),
       Neg(u32), Square(u32), Cube(u32), PowI(u32, i32), PowF(u32, u32),
       Exp(u32), Ln(u32), Sqrt(u32), Sin(u32), Cos(u32), Tanh(u32), Erf(u32), Abs(u32),
       // Ternary / Cmp / Min / Max ...
   }
   pub struct CompiledExprBank {
       pub ops: Vec<Op>,                  // topologically ordered, CSE-deduplicated (kappa_H2 evaluated ONCE!)
       pub formula_outputs: Vec<u32>,     // SSA slot of each formula
       pub yield_expr_outputs: Vec<u32>,  // SSA slot of each yield_expr
       pub constr_outputs: Vec<u32>,      // SSA slot of each formula_constraint
   }
   ```
   - `kappa_H2` in `c5`/`c7`/`cVcF` is evaluated **once** instead of 40×!
   - `x^2`, `x^3`, `x^4` compile to `Square`, `Cube`, `Square(Square)` (20× faster than `powf` and exact for negative `x`!).
   - Zero `Box`, zero `String` matching, contiguous L1-cache-resident `ops: Vec<Op>`.
   - Supports forward value, reverse gradient, AND forward-over-reverse dual HVP (`REV-NUM-09`) on the exact same instruction stream!

2. **Cache-Friendly SoA Cell Layout & Split Symmetric/Asymmetric `LnN` Streams:**
   - Pre-index cells grouped by bin (`bin_cell_order` / `bin_cell_ranges: Vec<Range<u32>>`) so `nu_b` and `T_b` reduce over contiguous ranges (enabling LLVM AVX2/NEON auto-vectorization and eliminating `self.cell_bin[i]` indirection).
   - Split `LnNColumn` into `SymLnNColumn { cells: Vec<u32>, log_k: Vec<f64> }` (single `f64` per entry, branchless `f[c] += log_k * theta` everywhere!) vs `AsymLnNColumn` (only for cells with `|halfdiff| > 1e-14`), slashing `log_factor` memory traffic by $3\text{–}4\times$.

3. **Zero-Allocation `EvalScratch` Workspace:**
   ```rust
   pub struct EvalScratch {
       pub log_f: Vec<f64>, pub base: Vec<f64>, pub nu_c: Vec<f64>, pub shape: Vec<f64>,
       pub nu_b: Vec<f64>, pub t: Vec<f64>, pub x_bb: Vec<f64>, pub pull: Vec<f64>,
       pub g_nu: Vec<f64>, pub w: Vec<f64>, pub grad: Vec<f64>,
       pub expr_vals: Vec<f64>, pub expr_adj: Vec<f64>,
       pub full_params: Vec<f64>, // eliminates fit.rs expand() clone!
   }
   ```
   Provide `Model::deviance_and_grad_into(&self, params: &[f64], scratch: &mut EvalScratch) -> f64` (and `thread_local!` pool for `&self` callers) so hot loops execute with **zero heap allocations**.

#### Verification Criteria
1. Custom global-allocator counter test (`assert_eq!(allocs_during_eval, 0)`) proving `deviance_and_grad_into` performs **0 heap allocations** on cards containing `lnN`, `shape`, `autoMCStats`, `c7` (`K2`), `STXStoSMEFT`, and `unfolding` constraints.
2. Benchmark on a 500-bin / 500-nuisance `STXStoSMEFT` card under 8-thread `rayon` load: verify $\ge 5\text{–}10\times$ throughput gain in `nll_and_grad` evaluations/sec vs `v0.5.0`.

---

### REV-NUM-09 — Exact Analytic Forward-over-Reverse Hessian-Vector Products (`Model::hvp`) & Exact BB-Lite Schur Complement

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/model.rs`, `src/formula.rs`, `src/fast_scan.rs:463-552`, `src/diagnostics.rs:40-55, 771-788`

#### Combine's Concession
CMS Combine has **no Hessian-Vector Products and no analytic second derivatives anywhere** (not even on ROOT/Clad `--nllbackend codegen`, which only differentiates once and fails on `autoMCStats`!). Every Hessian in Combine requires $O(N^2)$ scalar NLL evaluations via Minuit2 HESSE or `RobustHesse`.

#### Current `v0.5.0` State
`combine-fit v0.5.0` computes analytic gradients, but still relies on **finite differences of the gradient** everywhere second derivatives are needed:
- `fit.rs:726`: $2N$ full `nll_and_grad` calls per Newton iteration to assemble a dense $N \times N$ Hessian with fixed `step = 1e-5`.
- `fast_scan.rs:463-552`: 2 extra full `nll_and_grad` calls per grid point ($153$ full gradient calls per parameter!) just to estimate scalar $\partial^2\mathrm{NLL}/\partial\theta_k^2$.
- `diagnostics.rs:40-55, 771-788`: $2N$ serial FD yield evaluations for `jacobian` and $2N$ serial FD evaluations for BB-lite slopes $\partial x_b/\partial \theta_k$!

#### Recommended Superior Implementation
Implement **exact analytic Forward-over-Reverse Hessian-Vector Products** `Model::hvp(&self, params: &[f64], v: &[f64], scratch: &mut HvpScratch) -> (f64, &[f64], &[f64])` computing $(f(\theta), \nabla f(\theta), H(\theta)\mathbf{v})$ to **full machine precision (~15 digits)** in **$O(\text{nnz})$** (~2× the cost of one `nll_and_grad`, independent of $N$!):

1. **Mathematical Mechanism (Pearlmutter Forward-over-Reverse Dual AD):**
   Define a lightweight `#[derive(Copy, Clone)] struct Dual { v: f64, d: f64 }` representing $a + \varepsilon \dot{a}$ with $\varepsilon^2 = 0$, seeded with $\dot{\boldsymbol{\theta}} = \mathbf{v}$. Running the exact same forward + reverse pass of `deviance_and_grad` in `Dual` arithmetic automatically produces `grad[k].d == (H * v)[k]`!
   - **`LnNColumn`:** `Coefficients::at_dual(Dual { v: theta, d: v_k })` uses exact analytical $h''(u) = \frac{15}{2} u (u^2 - 1)$ inside $|\theta| < 0.5$ and $0$ outside!
   - **`Template` morphing:** `smooth_dual(x, R)` uses exact $S''(x; R)$ in ONE $O(M_t B_t)$ pass!
   - **`CompiledExprBank`:** Every `Op` runs forward + reverse in `Dual` arithmetic (automatically handling `c7`, `STXStoSMEFT`, `interferenceModel`, `transfer`/`ABCD`, and `unfolding` constraints with exact 2nd derivatives!).
   - **Exact Analytic Barlow-Beeston-Lite Schur Complement (The Crown Jewel!):**
     Differentiating the first-order optimality condition $F_b(x_b; V_b, T_b) \equiv x_b - g_b + T_b(1 - n_b / (V_b + T_b x_b)) = 0$ with respect to the tangent $\varepsilon$ gives the **exact closed-form tangent $\dot{x}_b$** in 3 FLOPs:
     - **Unfrozen interior BB-lite bin** ($x_b \in (\text{lo}, \text{hi})$ and $\mu_b > 0$):
       $$\dot{x}_b = -\frac{\frac{n_b T_b}{\mu_b^2}\,\dot{V}_b + \left(1 - \frac{n_b}{\mu_b} + \frac{n_b T_b x_b}{\mu_b^2}\right)\dot{T}_b}{1 + \frac{n_b T_b^2}{\mu_b^2}}.$$
     - **Unfrozen zero-count pinned bin** ($n_b = 0$, $\mu_b = 0$, $x_b = -V_b / T_b$):
       $$\dot{x}_b = -\frac{\dot{V}_b + x_b \dot{T}_b}{T_b}.$$
     - **Frozen, masked, or bound-clamped bin:** $\dot{x}_b = 0$.
     Plugging `Dual { v: x_b, d: x_b_dot }` straight into the dual reverse pass **automatically computes the EXACT profiled Hessian-vector product** including the full implicit Schur complement $-H_{\theta x} H_{xx}^{-1} H_{x\theta} \mathbf{v}$!
   - **Gauss-Newton / Generalized Fisher Matrix-Vector Product `Model::gn_vp` (Always PSD!):**
     By zeroing the second-order residual terms ($\dot{\text{pull}}_b^{\text{GN}} = \frac{n_b}{\mu_b^2} \dot{\mu}_b$ only, dropping `pull_b * d^2(nu_c)` terms), the exact same dual pass produces a **guaranteed positive-semidefinite Gauss-Newton/Fisher HVP** $H_{\text{GN}}\mathbf{v}$ + exact diagonal `diag_gn()` in $O(\text{nnz})$ for preconditioning!

2. **Immediate Bonus Wins Across `fast_scan.rs` and `diagnostics.rs`:**
   - **`fast_scan.rs`**: Compute exact $\partial^2\mathrm{NLL}/\partial\theta_k^2$ directly via a **sparse 1-variable dual evaluation** touching only the cells/bins affected by parameter $k$ (zero FD step tuning, **50–200× faster** than 153 full `nll_and_grad` calls!).
   - **`diagnostics.rs`**: Compute exact analytic `jacobian` (supporting `templates`, `formulas`, `yield_exprs`, and `cell_stats`!) AND exact analytic BB-lite slopes $\partial x_b / \partial \theta_k$ via the exact $\dot{x}_b$ formula above in **$O(\text{nnz})$** instead of $4N$ serial FD passes!

#### Verification Criteria
1. Complex-step / high-precision central-FD check of `Model::hvp(x, v)` against `(grad(x + h*v) - grad(x - h*v)) / (2h)` for random unit vectors $\mathbf{v}$ across cards exercising ALL features (`lnN` asym, `shape`, `shapeN`, `autoMCStats` interior & pinned & bound-clamped, `cell_stats`, `gmN`, `c7`, `STXStoSMEFT`, `ABCD`, `unfolding`) — agreement `< 1e-10` relative error (matching exact analytic second derivatives to ~15 digits against arbitrary precision).
2. Verify `Model::hvp` runtime is $\le 2.5\times$ a single `deviance_and_grad` call independent of parameter dimension $N$.

---

### REV-NUM-10 — Matrix-Free Preconditioned Trust-Region Newton-CG (Steihaug-Toint / TRON) Replacing Naive L-BFGS + LU-Newton

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/fit.rs:686-765`, `src/lbfgs.rs`

#### Combine's Concession
Minuit2 MIGRAD is a dense quasi-Newton solver storing an explicit $N \times N$ covariance estimate (scaling $O(N^2)$ memory and $O(N^3)$ updates, struggling above $N \gtrsim 1{,}000$), has no true trust-region negative-curvature escape, and relies on fragile manual `--cminFallbackAlgo` / `--cminPreFit` strategy cascades.

#### Current `v0.5.0` State
`fit_with` runs L-BFGS-B (`memory = 10`, linear convergence on ill-conditioned correlated models) followed by **dense FD-Hessian LU-Newton** (`fit.rs:720-763`), which:
- Costs $O(N^2 \cdot \text{eval} + N^3)$ **per Newton step**,
- Cannot escape saddle points or negative-curvature ridges (`REV-NUM-03`),
- Backtracks poorly against negative-yield domain walls (`mu_b <= 0`), and
- Forces a hard choice between slow/imprecise L-BFGS-only (`toys/test_stats.rs`) and prohibitively expensive dense Newton (`fit.rs`).

#### Recommended Superior Implementation
Replace the second-stage dense FD-Newton polish (and optionally the entire solver for large/stiff problems) with **Matrix-Free Preconditioned Projected Trust-Region Newton-CG (Steihaug–Toint + Lin–Moré TRON, 1999)** powered by `Model::hvp` (`REV-NUM-09`):

1. **Two-Phase Hybrid Architecture:**
   - **Phase 1 (Fast Global Approach):** Hardened scaled L-BFGS-B (`REV-NUM-04`, `REV-NUM-16`) with `memory = 15–20` until $\|\nabla_{\text{proj}}\|_\infty \le 10^{-2}$ (typically 20–80 cheap $O(\text{nnz})$ evaluations).
   - **Phase 2 (Quadratic-Convergence Matrix-Free Polish — TRON / Steihaug-Toint Newton-CG):**
     At each outer trust-region iteration $k$ with trust radius $\Delta_k > 0$:
     1. Compute the **Generalized Cauchy Point** $x^c$ along the projected gradient arc $\Pi_{[l,u]}(x_k - t g_k)$ (automatically activating/deactivating arbitrarily many box bounds in one step!).
     2. Restrict to the free face $\mathcal{F}_k$ at $x^c$ and solve the trust-region subproblem:
        $$\min_{p_{\mathcal{F}}} \; m_k(p) = g_k^T p + \frac{1}{2} p^T H_k p \quad \text{s.t.}\quad \|D_k p\|_2 \le \Delta_k,\; l \le x_k + p \le u$$
        using **Preconditioned Steihaug–Toint Conjugate Gradient** calling ONLY `Model::hvp(x_k, d)` (forcing Eisenstat–Walker inexact tolerance $\|r\| \le \min(0.1, \sqrt{\|g\|}) \|g\|$ for superlinear/quadratic convergence!):
        - **Preconditioner $M^{-1}$:** Exact diagonal Gauss-Newton + prior curvature $M_{ii} = \max(H^{\text{GN}}_{ii} + H^{\text{prior}}_{ii}, 10^{-6})$ (or L-BFGS limited-memory inverse Hessian carried over from Phase 1!). Typically collapses CG iterations from ~150 to **5–15 HVPs**!
        - **Automatic Saddle-Point Escape:** If CG encounters **negative curvature** $d^T H_k d \le 0$, Steihaug–Toint immediately follows $d$ to the trust-region / box boundary — guaranteeing strict descent out of any saddle point!
     3. Evaluate actual vs predicted reduction $\rho_k = \frac{f(x_k) - f(x_k + p_k)}{m_k(0) - m_k(p_k)}$:
        - If $f(x_k + p_k) = +\infty$ (domain wall!) or $\rho_k < 0.01$: reject step and shrink $\Delta_{k+1} = 0.25 \Delta_k$ (zero line-search failure!).
        - If $\rho_k > 0.75$ and $\|D_k p_k\| \ge 0.9 \Delta_k$: expand $\Delta_{k+1} = \min(2\Delta_k, \Delta_{\max})$.
     4. **Exact Matrix-Free EDM:** When CG converges with zero negative curvature, $\text{EDM} = \frac{1}{2} (-g_{\mathcal{F}}^T p_{\mathcal{F}}) \ge 0$ is computed **at zero extra cost**! Stop when $\text{EDM} < \text{tol}$ (e.g., `1e-8`) AND $\|\nabla_{\text{proj}}\|_\infty < 10^{-7}$.

2. **Scaling Comparison ($N = 2{,}000$ nuisances, $M = 1{,}000$ bins):**

| Solver | Evaluations to `EDM < 1e-6` | Dense LA Cost | Escapes Saddles? | Wall Time (est., 8 cores) |
|---|---:|---:|:---:|---:|
| Combine Minuit2 MIGRAD + HESSE | $O(N^2) \sim 4\times 10^6$ NLL evals | $O(N^3)$ | No | 15–60 min |
| `combine-fit v0.5.0` L-BFGS + FD-Newton | ~200 + $2N\cdot k \sim 8{,}000$ grad evals | $3\times O(N^3)$ serial | No (`REV-NUM-03`) | 60–180 s |
| **`combine-fit` L-BFGS + TRON Newton-CG** | **~60 grad + ~40 HVP evals** | **$O(N)$** | **Yes (exact)** | **0.05–0.3 s** |

#### Verification Criteria
1. Benchmark on synthetic $N = 1{,}000$ and $N = 3{,}000$ nuisance multi-channel shape+BB-lite datacards: verify `minimize_nll` reaches `EDM < 1e-8` in $< 1\text{ s}$ (vs $> 100\text{ s}$ in `v0.5.0`).
2. Saddle-point & non-convex stress tests (same-sided `lnN`, BB-lite saddle, HH double-minimum): verify TRON Newton-CG escapes saddles and achieves strictly lower NLL with PD final Hessian where both Minuit2 and `v0.5.0` stall.

---

### REV-NUM-11 — Sparse & Arrowhead-Block Linear Algebra (`faer` LDLT, Graph-Colored Exact Hessians, Partial Lanczos)

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `Cargo.toml:21`, `src/fit.rs:769-819`, `src/diagnostics.rs:955-1055, 1140-1191`, `src/unfolding.rs:482-506, 843-849`

#### Combine's Concession
Minuit2 HESSE stores and inverts a **dense** $N \times N$ symmetric matrix (`MnInvertMatrix`, single-threaded) and computes no sparsity exploitation whatsoever; large CMS combinations (`HIG-21-018`, `SMP-23-002` with $N > 3{,}000$ nuisances) take hours in HESSE alone and hit 26+ GB RAM.

#### Current `v0.5.0` State
`combine-fit v0.5.0` depends on pure-Rust unblocked `nalgebra = "0.35"` (`Cargo.toml:21`) with zero BLAS/LAPACK and zero sparsity:
1. `fit.rs:770, 782, 810`: Executes **two** single-threaded dense $O(N^3)$ `symmetric_eigen()` decompositions plus dense LU `try_inverse()` on every fit.
2. `diagnostics.rs:956, 978, 1007`: Multiplies dense $C_{\text{cells}} \times N$ Jacobian by dense $N \times N$ covariance ($O(C_{\text{cells}} N^2)$ — $2 \times 10^{10}$ unblocked FLOPs for $C=5000, N=2000$!).
3. `diagnostics.rs:1158-1191` (`given`/`without`): Inverts subblocks via dense `try_inverse()` and reconstructs $H = V \Lambda V^T$ via a dense $O(N^3)$ triple product!
4. `unfolding.rs:490, 843`: Calls raw `cov.clone().try_inverse()` on notoriously ill-conditioned unfolding covariance matrices ($\kappa(C) \sim 10^6\text{–}10^{10}$) without correlation scaling or Cholesky solves!

#### Recommended Superior Implementation
1. **Exploit Exact Datacard Hessian Sparsity via Distance-2 Graph Coloring (`Curtis–Powell–Reid` / `Gebremedhin et al. 2005`):**
   Two parameters $(i, j)$ have $H_{ij} \ne 0$ **only if** they share at least one bin $b$ (or one `formula`/`yield_expr`/`formula_constraint`). Build the exact symbolic Hessian sparsity graph $G = (V, E)$ once at `Model::build` time!
   - In multi-channel LHC combinations (e.g. 20 channels $\times$ 100 channel-local nuisances + 80 global nuisances = $N = 2{,}080$), the chromatic number of $G$ is typically $\chi(G) \approx 100\text{–}200 \ll N = 2{,}080$!
   - Evaluating `Model::hvp(x, v_c)` in parallel with `rayon` for each color $c \in 1..\chi(G)$ assembles the **EXACT sparse Hessian $H$ to 15 digits** in $\chi(G)$ HVP calls instead of $2N = 4{,}160$ FD gradient calls (**20–50× faster** and zero FD error!).
2. **Adopt `faer` (Pure-Rust Cache-Blocked SIMD Dense + Sparse Simplicial/Supernodal `LL^T` / `LDL^T`):**
   Zero C/Fortran dependencies (preserves `combine-fit`'s single static binary!), automatic AVX2/AVX-512/NEON SIMD + `rayon` parallelism:
   - **Factorization:** Factor $H_{\text{free}}$ with sparse/dense **Cholesky `LL^T`** (or Bunch-Kaufman **`LDL^T`** if indefinite, directly revealing exact inertia $(n_+, n_0, n_-)$ — zero eigendecomposition needed to check positive definiteness!!).
   - **Selective Covariance / POI Errors on Demand:** If the caller only needs POI errors + correlations (e.g. `FitDiagnostics` summary, `MultiDimFit`, `Unfolding` $K \times K$ block), solve $H_{\text{free}} X = E_{\text{POI}}$ ($K$ back-substitutions, $O(K \cdot \text{nnz}(L))$!) instead of inverting the entire $N \times N$ matrix!
   - **Weakest Directions via Partial Shift-Invert Lanczos (`k = 10`):** Replace full $O(N^3)$ `symmetric_eigen()` (which computes all 2,000 eigenpairs when `FitResult::weakest_directions` only ever prints the smallest 3–10!) with a 30-line Lanczos / inverse-power iteration using the already-computed `LDL^T` factor ($O(k \cdot \text{nnz}(L))$ = milliseconds instead of 40 seconds!). Keep full `eigenvalues` lazy/opt-in for $N > 256$.
3. **Sparse $J C J^T$ in `diagnostics.rs` & Correlation-Scaled Cholesky in `unfolding.rs`:**
   - Store `jacobian` in CSR sparse format and compute `var_b = ||L^{-1} j_b^T||_2^2` via direct sparse triangular solves against the Hessian Cholesky factor $H = L L^T$ — **you never even need to form the dense covariance matrix $C = H^{-1}$ to compute exact linear yield uncertainties and bin-to-bin covariances!**
   - In `unfolding.rs:482-506` (`global_correlations_from_cov`): normalize $R_{ij} = C_{ij} / \sqrt{C_{ii} C_{jj}}$ first, factor $R = L L^T$, and compute $(R^{-1})_{ii} = \|L^{-1} e_i\|_2^2 \ge 1$ directly (immune to cross-section scale ill-conditioning!); in `bias_test` (`unfolding.rs:843`), solve $L y = b$ and compute $\chi^2_{\text{bias}} = \|y\|_2^2$ via Cholesky instead of `try_inverse()`.

#### Verification Criteria
1. Benchmark full fit + covariance + `weakest_directions(5)` on a $N = 2{,}000$-nuisance 20-channel combination: verify total linear-algebra time drops from $> 60\text{ s}$ (`nalgebra` 2× eigen + inverse) to $< 0.5\text{ s}$.
2. Verify `global_correlations_from_cov` on a Hilbert-like ill-conditioned covariance ($\kappa = 10^{11}$ with bin scales spanning $10^{-4}\text{–}10^{4}$) remains accurate to `< 1e-8` with every $\rho_i \in [0, 1]$.
3. Verify graph-colored sparse HVP Hessian matches exact full HVP column-by-column to `< 1e-14`.

---

### REV-NUM-12 — Gradient-Based $O(N)$ `RobustHesse`, `NaN`/`+inf` Hardening & Modified-Cholesky Covariance Repair

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/robust_hesse.rs:45-234`

#### Combine's Concession
Combine's `RobustHesse.cc` runs $2m^2$ sequential scalar NLL evaluations, crashes/steps out-of-bounds on upper boundaries (`B20`: `valHi = boundHi + 1E-7`), and greedily deletes up to 20 parameters to force positive-definiteness (silently setting their uncertainties and all correlations to `0.0`).

#### Current `v0.5.0` State
1. **Extreme $O(m^2)$ Cost Amplified by Wasted Gradients (`src/robust_hesse.rs:151-172, 227`):**
   `robust_hesse` performs $4 \cdot \frac{m(m-1)}{2} = 2m(m-1)$ calls to `model.nll(&p)` — which calls `model.nll_and_grad(&p).0` and **throws away the entire $m$-vector analytic gradient on every single call**! At $m = 1{,}000$, that is **$2{,}000{,}000$ full gradient evaluations**!
2. **`NaN`/`+inf`/Negative-`delta` Bugs in `side()` (`src/robust_hesse.rs:45-87, 192`):**
   - If `delta(trial)` returns `NaN` (e.g., domain wall), both `d < LOW` and `d > HIGH` evaluate `false`, so `side()` silently returns `Some(trial - x)` with `NaN`!
   - If `delta(trial)` returns `+inf` and 20 bisections don't enter the finite region, `side()` returns `Some(trial - x)` where `delta == +inf`!
   - If `x` is slightly off the minimum so `delta < 0`, the doubling loop multiplies `mult` up to $2^{100} \approx 1.26 \times 10^{30}$ (overflowing to `inf`/`NaN`).
   - At line 192, `if v < b.1` skips `NaN` eigenvalues, exiting the removal loop with an all-`NaN` covariance!
3. **Destructive Greedy Parameter Deletion (`src/robust_hesse.rs:183-200`):**
   Replicates Combine's up-to-20 dense $O(m^3)$ eigendecomposition deletion loop, silently zeroing out parameters' errors and correlations whenever a small negative eigenvalue appears.

#### Recommended Superior Implementation
1. **Hardening `side()`:** Immediately treat `!d.is_finite()` as `> HIGH` (bisecting strictly inside the finite domain and returning `None` if no finite point in `[LOW, HIGH]` is found after bisection), abort doubling if `mult > 1e12` or `d < -1e-6`, and use `Model::deviance_only` (`REV-NUM-01`/`REV-NUM-07`) so scalar `RobustHesse` neither suffers NLL cancellation nor computes wasted gradients!
2. **Gradient-Based Adaptive `RobustHesse` (Default Native Mode — $O(m)$ instead of $O(m^2)$!):**
   Keep Combine's exact calibrated step-size finding `side()` ($\Delta\mathrm{NLL} \approx 0.1$, ~0.45 conditional $\sigma$), which is what makes `RobustHesse` average over tiny local kinks — then compute column $j$ of the smoothed Hessian directly from **2 analytic gradient evaluations** at `x ± s_j e_j` (`(g(x + h_j e_j) - g(x - h_j e_j)) / (h_j - l_j)`) using the exact calibrated stencil `(l_j, 0, h_j)`!
   - Complexity drops from **$2m^2$ evaluations to $2m$ evaluations** — a **$1000\times$ speedup at $m = 1{,}000$**!
   - Eliminates $O(\epsilon/h^2)$ second-difference cancellation of scalar NLL differences!
   - Retain the exact $2m^2$ scalar-NLL mode (accelerated via `nll_only()`) strictly behind `--robust-hesse-mode combine-scalar` for bit-for-bit oracle comparison.
3. **Modified Cholesky (Schnabel–Eskow / Gill–Murray) & Spectral Floor Repair:**
   Offer `--cov-repair modified-cholesky|spectral-floor|combine-drop`: instead of zeroing entire parameters on small negative eigenvalues, project negative eigenvalues to $\max(\lambda_i, \epsilon_{\text{rel}} \lambda_{\max})$ (or compute Schnabel–Eskow $L D L^T = H + E$ with minimal diagonal perturbation $E \ge 0$), preserving all positive-definite correlations and explicitly reporting the perturbation norm $\|E\|_F / \|H\|_F$.

#### Verification Criteria
1. Benchmark gradient-based `RobustHesse` vs scalar `RobustHesse` at $m = 200$: verify $\ge 100\times$ speedup and agreement within `< 1e-3` on smooth cards and superior accuracy on $n_b = 10^9$ cards.
2. Domain-wall & non-finite unit test (`side()` hitting `+inf` and `NaN` at `x + 1e-3`): verify zero `NaN` covariance corruption.
3. Near-singular Hessian with $\lambda_{\min} = -10^{-8}$: verify modified Cholesky preserves non-zero uncertainties on all parameters instead of deleting a parameter.

---

### REV-NUM-13 — Envelope-Theorem Tangent Continuation, Exact-Derivative 1D Crossings & Adaptive 2D/3D Contour Tracing

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/multidim.rs:1496-1804, 2072-2124, 2256-2455`, `src/stats.rs:123-164, 472-555`, `src/impacts.rs:44-117`, `src/unfolding.rs:642-777`

#### Combine's Concession
Combine's `MultiDimFit` uses brute-force Cartesian grids (`--algo grid`, often 2,500–10,000 points submitted to HTCondor!) or Minuit2 MNCONTOUR (`--algo contour2d`, notoriously fragile on non-convex/boundary-clipped contours), performs 1D crossing searches (`--robustFit 1`, `AsymptoticLimits`) without profile derivatives (`B20`: broken step formula in `findCrossing()`), and never uses tangent predictors across scan points.

#### Current `v0.5.0` State
1. **Brute-Force + Redundant Work in `MultiDimAlgo::Contour2D` (`src/multidim.rs:2289-2455`):**
   `run_contour2d` executes: 4 axis-aligned `find_crossing_1d` calls (~50 fits) **+** a full $21 \times 21 = 441$-point Cartesian grid **+** `2 * 72 = 144` radial Brent root searches (~1,440 more fits) = **~1,950 full conditional fits** per 2D contour plot!
   - Worse: the bounding box `[gx_lo, gx_hi] × [gy_lo, gy_hi]` (lines 2302–2307) is built **only** from the 4 axis crossings around the single best fit `(x0, y0)`, so **disconnected 95% confidence islands** (e.g., $\kappa_F < 0$ in `cVcF`, or the second minimum in $HH$ $(\kappa_\lambda, \kappa_t)$ / quadratic SMEFT!) are **completely cropped out of the grid** and missed by radial rays!
   - And when `ms_single_closed` is false (banana/clipped/multi-island contour), all 1,440 radial-ray fits are **thrown away** at line 2427!
2. **No Envelope-Theorem Derivatives in 1D Crossings (`multidim.rs:1496`, `stats.rs:472`, `impacts.rs:76`):**
   Every 1D crossing uses derivative-free `brentq` (~10–15 conditional fits per crossing), ignoring the **exact derivative of the profile likelihood** that `Model::nll_and_grad` ALREADY gives for free!
3. **Cold Best-Fit Warm Starts in 2D/ND Grids & Regularization Scans (`multidim.rs:2081`, `unfolding.rs:667`):**
   Every point in `run_grid` warm-starts from the global `best.point` (even $5\sigma$ away along strongly correlated valleys), and every $\delta$ in `unfolding::scan_regularization` runs a cold fit from scratch!

#### Recommended Superior Implementation
1. **Exploit the Exact Envelope Theorem Everywhere (FREE Profile Gradient!):**
   At any conditional MLE $\hat{\hat{\nu}}(\vec\mu) = \arg\min_{\vec\nu} \mathrm{NLL}(\vec\mu, \vec\nu)$ (interior in $\vec\nu$, or with active box-bound multipliers on $\vec\nu$ decoupled from $\vec\mu$), the **exact gradient of the profiled NLL with respect to the POIs** is simply:
   $$\nabla_{\vec\mu} \mathrm{NLL}_{\text{prof}}(\vec\mu) = \left.\nabla_{\vec\mu} \mathrm{NLL}(\vec\mu, \vec\nu)\right|_{\vec\nu = \hat{\hat{\nu}}(\vec\mu)}!$$
   We ALREADY evaluated `Model::nll_and_grad` at $(\vec\mu, \hat{\hat{\nu}}(\vec\mu))$ — the exact profile gradient costs **ZERO extra evaluations**!
   - **1D Crossings (`Singles`, `AsymptoticLimits`, `Impacts`):** Replace pure `brentq` with **Safeguarded Cubic-Hermite / Newton–Bisection** (using both $f(\mu) = \Delta\mathrm{NLL}_{\text{prof}}(\mu) - L$ and $f'(\mu) = \partial\mathrm{NLL}/\partial\mu$!). Quadratic convergence reaches `1e-9` accuracy in **3–4 conditional fits instead of 10–15**!
   - **Tangent Warm-Start Predictor:** From the global fit covariance $C$ (or finite difference between the last two profile points), initialize nuisances at $\vec\mu + \Delta\vec\mu$ via $\vec\nu_{\text{init}} = \hat{\hat{\nu}}(\vec\mu) + C_{\nu\mu} C_{\mu\mu}^{-1} \Delta\vec\mu$ (cutting L-BFGS iterations by $3\text{–}5\times$!).

2. **Adaptive Predictor-Corrector 2D/3D Iso-Contour Tracing + Multi-Island Discovery (`Contour2D`):**
   Replace the 1,950-fit brute-force grid + 72-ray approach with a three-stage modern continuation engine (**30–50× fewer fits, handles bananas AND disconnected islands!**):
   - **Stage A (Global Island Seeding):** Run quick multi-start/symmetry search (`REV-NUM-14`) or a coarse $9 \times 9$ adaptive quadtree over the user's POI bounds to detect **all** local minima with $2\Delta\mathrm{NLL} < L_{\max}$ (automatically catching $\kappa_F < 0$ in `cVcF` and double-minima in $HH$/SMEFT!).
   - **Stage B (Tangent Predictor-Corrector Marching per Island & Level $L$):**
     1. Find one seed crossing $\vec\mu^{(0)}$ on level $2\Delta\mathrm{NLL} = L$ via safeguarded Hermite-Newton along a principal covariance eigenvector (3–4 fits).
     2. At point $\vec\mu^{(k)}$ with exact Envelope gradient $\mathbf{g}_k = \nabla_{\vec\mu} (2\Delta\mathrm{NLL}_{\text{prof}})$:
        - Tangent unit vector $\mathbf{t}_k = (-g_{k,y}, g_{k,x}) / \|\mathbf{g}_k\|_2$ (90° rotation of the exact profile gradient!).
        - **Curvature-adaptive step length** $h_k$ scaled by $\sqrt{\epsilon_{\text{chord}} / \kappa_k}$ (larger steps on flat sides, finer steps at sharp banana corners!).
        - **Predictor:** $\tilde{\vec\mu} = \vec\mu^{(k)} + h_k \mathbf{t}_k$.
        - **Corrector (1–2 normal Newton steps):** $\vec\mu \leftarrow \vec\mu - \frac{2\Delta\mathrm{NLL}_{\text{prof}}(\vec\mu) - L}{\|\mathbf{g}(\vec\mu)\|_2^2}\,\mathbf{g}(\vec\mu)$ (warm-started from $\hat{\hat{\nu}}(\vec\mu^{(k)})$!).
        - Handles box boundaries cleanly (walks boundary segments when exiting bounds, re-enters smoothly) and closes loops automatically when $\|\vec\mu^{(k)} - \vec\mu^{(0)}\| < h_k$!
     - Cost: **~35–60 conditional fits per contour loop** (to $10^{-6}$ precision on arbitrary non-convex/banana shapes!) vs **~1,950 fits** in `v0.5.0`!
   - **Stage C (Optional Adaptive Quadtree / RBF-GP Active Sampling for 2D Heatmaps & 3D Contours):**
     For `--algo grid --adaptive` (or 3D contours), iteratively subdivide only cells/voxels whose interpolated interval $[z_{\min}, z_{\max}]$ straddles target CL levels $\{2.30, 5.99, 11.83\}$ or has high RBF/GP surrogate uncertainty, concentrating 90% of evaluations on the contour boundary instead of wasting 80% of fits deep in the $2\Delta\mathrm{NLL} > 50$ excluded corners!

3. **Laplace-Schur Continuation & Native Quadratic Penalty in `unfolding.rs`:**
   - Replace AST `Expr` rows (`unfolding.rs:415-478`) with a native sparse matrix penalty `QuadraticConstraint { matrix_a: CsMat<f64>, delta: f64 }` (zero allocations, exact analytic gradient $A^T A r / \delta^2$, exact constant Hessian $A^T A / \delta^2$).
   - Warm-start every $\delta$ in `scan_regularization` from the exact Laplace-Schur predictor $\hat{r}(\delta) = (C_{\text{unreg}}^{-1} + \delta^{-2} A^T A)^{-1} C_{\text{unreg}}^{-1} \hat{r}_{\text{unreg}}$ (and sweep $\delta$ from large to small in parallel blocks with continuation warm-starts!).

#### Verification Criteria
1. Benchmark `Contour2D` on a curved Rosenbrock-like / `cVcF` (both $\kappa_F > 0$ and $\kappa_F < 0$ islands!) and $HH$ $(\kappa_\lambda, \kappa_t)$ banana model: verify total conditional fits drop from ~1,950 to `< 120`, contour accuracy $|2\Delta\mathrm{NLL}(\vec\mu) - L| < 10^{-5}$ at every vertex, AND **both disconnected islands** are recovered!
2. Benchmark `Singles` and `AsymptoticLimits` crossings with Envelope-Theorem Hermite-Newton vs `brentq`: verify $\ge 2.5\times$ reduction in conditional fit count with $< 10^{-8}$ crossing agreement.

---

### REV-NUM-14 — Parallel QMC Multi-Start, Physics-Symmetry Seeding, Homotopy Continuation & Deflated Newton Global Optimization

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/fit.rs:208-336`

#### Combine's Concession
Combine's `--cminRunAllDiscreteCombinations` / `--setParameterRandomInitialValues` only supports crude random restarts via external manual loops or single-threaded retries; it frequently lands silently in spurious BB-lite secondary minima, wrong $\kappa_F$ sign basins, or wrong $HH$ $\kappa_\lambda$ modes!

#### Current `v0.5.0` State
`find_minima` (`src/fit.rs:208-336`) is already a huge win over Combine, but has four concrete limitations:
1. **Strictly sequential execution (`src/fit.rs:304`):** `for start in starts { let r = fit(...)?; }` runs every start on 1 core (zero `rayon` parallelism!), even though starts are 100% embarrassingly parallel!
2. **Blind to non-`lnN` nuisances (`src/fit.rs:216`):** `start.iter_mut().enumerate().take(model.n_lnn)` ONLY perturbs `lnN` nuisances and POIs — completely skipping `rateParam`s, `gmN`s, `cell_stats`, and `transfer`/`ABCD` parameters!
3. **Misses joint sign-reflection symmetries (`src/fit.rs:235, 247`):** Only flips `-init` on ALL POIs simultaneously when `s % 4 == 2`, missing partial sign flips like $(\kappa_V, \kappa_F) \to (+\kappa_V, -\kappa_F)$ or multi-WC SMEFT $2^K$ quadratic basins!
4. **Full $O(N^3)$ fit wasted on redundant basin hits:** Every start runs a full fit + FD Hessian + 2× eigendecomposition even when 18 of 20 starts fall into the exact same basin within 10 L-BFGS iterations!

#### Recommended Superior Implementation
1. **Parallel Low-Discrepancy Sobol QMC + Automatic Symmetry-Orbit Seeding:**
   - Replace crude IID `rng.uniform` with a lightweight deterministic **Sobol sequence** (Joe–Kuo direction numbers, ~60 lines of zero-dependency Rust!) across the POI + key nuisance space, perturbing **all** free parameter classes (Gaussian `lnN`/`param` via inverse-normal Sobol, log-scale perturbations for positive `rateParam`/`gmN`/`transfer` yields, uniform over `[lo, hi]` for bounded POIs/`lnU`).
   - **Physics-aware symmetry seeding:** Automatically enumerate reflection vertices $\{(s_1 x_1, \dots, s_K x_K) : s_j \in \{+1, -1\}\}$ for up to $K \le 5$ signed POIs (e.g., `cVcF`, `HH` $(\kappa_\lambda, \kappa_t)$, 2–5 WC SMEFT) whenever `-init` lies inside bounds — guaranteeing deterministic discovery of opposite-sign physical minima!
2. **Two-Stage Parallel Screening & Basin Clustering (`rayon`):**
   - **Stage 1 (Cheap Screening):** Run $M_{\text{screen}}$ starts in parallel with `rayon` using **25–40 iterations of Hessian-free L-BFGS-B** (no Hessian, no eigen!).
   - **Stage 2 (Basin Clustering + Full Polish):** Cluster trajectories that are already within scaled distance $< 10^{-1}$ of each other, keep the best representative per cluster, and run full TRON Newton-CG + covariance ONLY on the $1\text{–}5$ distinct basins!
3. **Homotopy Continuation & Deflated Newton (Opt-in `--global-search` for Hard Multimodal Cards):**
   - **BB-Lite / Interference Homotopy:** When dynamic BB-lite or interference creates jagged local traps, solve a 3-step continuation $\tau \in \{0.0, 0.5, 1.0\}$ smoothly blending from frozen-error/linearized yields ($\tau=0$, globally convex!) to the full dynamic-BB/nonlinear likelihood ($\tau=1$).
   - **Deflated Newton (Farrell, Birkisson & Funke 2015):** Given already-found minima $\{\theta^{(1)}, \dots, \theta^{(m)}\}$, search for guaranteed *distinct* stationary points by modifying the residual via the deflation operator $\mathcal{M}(\theta) = \prod_{j=1}^m \left(1 + \frac{1}{\|\theta - \theta^{(j)}\|_2^2}\right)$, repelling iterates away from already-discovered basins without altering the locations of remaining minima!

#### Verification Criteria
1. Benchmark `find_minima(starts = 32)` on an 8-core machine: verify $\ge 15\times$ wall-time speedup (parallelism + cheap screening + deduplicated polish).
2. Multimodal `cVcF` (both $\kappa_F \approx +1$ and $\kappa_F \approx -1$ minima) and $HH$ $(\kappa_\lambda \approx 1, \kappa_\lambda \approx 5.2)$ test cards: verify 100% deterministic recovery of ALL distinct minima with `starts = 8` (even without lucky RNG seeds).
3. BB-lite dynamic-error bimodal stress card (`combine_fit_baseline.md:471`): verify both physical and spurious basins are found and accurately ranked.

---

### REV-NUM-15 — Variance-Reduced `HybridNew` & `FeldmanCousins`: CRN, B-Only Reuse, Logistic Curve Fit & Tail Importance Sampling

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-4`
- **Where:** `src/toys/hybrid_new.rs:309-339, 433-512, 803-1040, 1097-1150`, `src/toys/test_stats.rs:178-203, 360-405, 490-509`, `src/toys/mod.rs:288-375`, `src/toys/feldman_cousins.rs:102-357`

#### Combine's Concession
Combine's `HybridNew` uses crude independent Monte Carlo at every `r` grid point, requires manual cluster grid submission + `hadd` to avoid noise-induced bisection failures, cannot compute $5\sigma$ frequentist discovery significances (requiring $\gtrsim 10^8$ toys!), and runs single-threaded Minuit2 fits per toy.

#### Current `v0.5.0` State
While `v0.5.0`'s `rayon`-parallel `HybridNew` + deterministic SplitMix64 seeds + Combine `main` AND-convergence is already far cleaner than Combine, four major numerical/algorithmic weaknesses remain:

1. **Convergence & Zero-Count Uncertainty Bugs + Irreversible MC Bracket Lock-In (`src/toys/hybrid_new.rs:325, 499-509, 950-1006`):**
   - `compute_cls_stats` (`line 325`): when `k = 0` toys pass threshold, `err = sqrt(0 * 1 / n) = 0.0`! Adaptive refinement (`err <= target_err`) immediately stops on `0.0 <= 0.005`, treating a 0-of-500 observation as having **zero** statistical uncertainty (true 68% Clopper–Pearson upper bound is $1.15/500 = 0.0023$, and for $N = 50$ is $0.023$!).
   - `hybrid_new_limit` (`lines 952, 977, 1002`): `last_cls_err` is overwritten with `e_mid`, completely ignoring the error of the opposite bracket endpoint (`err_lo` or `err_hi`)!
   - Lines 989–997 strictly replace `r_lo` or `r_hi` based on a single noisy `v_mid > alpha` comparison: one $1.5\sigma$ MC fluctuation permanently traps the bracket on the wrong side of the true crossing without ever pooling information from the rest of `grid.points`!

2. **5 Redundant Minimizations per Toy & Complete B-Only Recomputation (`src/toys/test_stats.rs:178-203, 360-405`, `src/toys/hybrid_new.rs:399, 443-465`):**
   - `eval_toy_batch` hashes `r_bits` into `stream_b` and **re-generates and re-minimizes all B-only toys from scratch at every `r`**, even though B-only toys are generated at $r = 0$ and their unconstrained global fit $(\hat\mu_i, \mathrm{NLL}_{\text{best}, i})$ is **invariant with respect to $r$**!
   - For every single toy, `evaluate_test_stat(Lhc)` calls `unconstrained_best` (**3 full L-BFGS fits**: `initial`, `r=0`, `r=mu`) + `fast_minimize_best` (**2 conditional L-BFGS fits**) = **5 minimizations per toy** — ignoring the fact that `state.base_params` (the generating parameter vector!) is ALREADY close to the toy MLE! And if `lbfgs` triggers `REV-NUM-04`'s premature `ftol` exit (`pg_norm > 1e-4`), line 503 falls back to **`fit::fit` (full dense FD Hessian + 2× $O(N^3)$ eigen)** inside a toy!

3. **Zero Monte Carlo Variance Reduction:**
   Every `r` uses uncorrelated IID random streams, giving standard $O(1/\sqrt{N})$ error on both $\mathrm{CL}_s(r)$ and slope differences $\mathrm{CL}_s(r_2) - \mathrm{CL}_s(r_1)$.

4. **Crude MC Impossible for Rare-Tail Discovery (`hybrid_new_significance`, `src/toys/hybrid_new.rs:1097-1150`):**
   Estimating a $4\sigma$ ($p_0 = 3.2\times 10^{-5}$) or $5\sigma$ ($p_0 = 2.9\times 10^{-7}$) toy-based discovery significance requires $10^6\text{–}10^8$ toys with crude sampling.

#### Recommended Superior Implementation
1. **Fix Convergence, Zero-Count Error & Global Monotone Curve Fitting:**
   - Use **Wilson / Jeffreys stabilized error** $\hat\sigma_p = \sqrt{\frac{(k + 0.5)(n - k + 0.5)}{(n + 1)^2 (n + 2)}}$ for adaptive refinement stopping (never zero at $k = 0$ or $k = n$!).
   - Check `err_lo.max(err_hi) <= opts.cls_acc` (both endpoints!).
   - Fit a **weighted monotone exponential / logistic curve** $\ln \mathrm{CL}_s(r) \approx a + b r + c r^2$ (or weighted isotonic PAVA regression) across **all points in `grid.points`** near $\alpha$ to propose the next probe $r_{\text{next}}$ and estimate the final `(observed, observed_err)` — immune to single-point MC sign-flip lock-in and achieving $\sim 2\text{–}3\times$ tighter `observed_err` from the exact same toys!
2. **Cache B-Only Toy Ensemble & Single-Warm-Start Toy Fitting:**
   - Generate the B-only toy ensemble **once** per `hybrid_new_limit` call, cache each toy's unconstrained fit $(\hat\mu_i, \mathrm{NLL}_{\text{best},i}, \hat\theta_i)$, and at each new $r$:
     - Immediately return $q_{\text{LHC},i}(r) = 0$ for every B-only toy with $\hat\mu_i > r$ (ZERO fits!),
     - Only run 1 conditional fit warm-started from $\hat\theta_i$ (or previous $r$) for toys with $\hat\mu_i \le r$!
   - For S+B toys, warm-start the unconstrained fit directly from `state_sb.base_params` (only trying secondary start `r = 0` if `model` is flagged multimodal or `nll_cond < nll_best`), cutting toy fits from **5 per toy $\to$ 1.5–2 per toy** (a **3× immediate speedup**!).
   - Never fall back to dense `fit::fit` inside `fast_minimize` — fall back to matrix-free TRON Newton-CG (`REV-NUM-10`)!
3. **Variance Reduction Suite (CRN + Antithetic Variates + Likelihood-Ratio Reweighting):**
   - **Common Random Numbers (CRN):** Use the same per-toy uniform/normal random draws across adjacent $r$ probes (via inverse-CDF Poisson + shared standard-normal `z` for global observables), making $\mathrm{CL}_s(r)$ smooth and monotone across $r$ so root-finding converges in half the iterations!
   - **Antithetic Variates (opt-in `--variance-reduction antithetic`):** Pair Gaussian global-observable draws $(+z, -z)$ and Poisson inverse-CDF draws $(U, 1 - U)$, cutting `CLb` / `CLs` variance by $2\text{–}4\times$ on nuisance-dominated models!
   - **Exponential-Tilting Importance Sampling for `hybrid_new_significance` (`--importance-sampling`):**
     To estimate $p_0 = P(q_0 \ge q_0^{\text{obs}} \mid \mu = 0)$ at $3\sigma\text{–}6\sigma$:
     - Generate toys from the **tilted proposal** $\mu_{\text{IS}} = \hat\mu_{\text{obs}}$ (or $\alpha \hat\mu_{\text{obs}}$ tuned so $\mathbb{E}_{\mu_{\text{IS}}}[q_0] \approx q_0^{\text{obs}}$, putting ~50% of toys directly in the critical tail!),
     - Weight each toy by the **exact Radon–Nikodym likelihood ratio**:
       $$w_i = \exp\!\Bigl(\mathrm{NLL}_{\text{gen}}(\text{toy}_i \mid \mu_{\text{IS}}, \hat{\hat\nu}_{\text{IS}}) - \mathrm{NLL}_{\text{gen}}(\text{toy}_i \mid 0, \hat{\hat\nu}_0)\Bigr)$$
       (trivial to compute to machine precision since `Model` knows every Poisson bin rate and Gaussian/Poisson constraint PDF!),
     - Estimate $\hat p_0 = \frac{1}{N} \sum_{i=1}^N w_i \mathbf{1}[q_{0,i} \ge q_0^{\text{obs}}]$ with exact self-verified Effective Sample Size $\mathrm{ESS} = (\sum w_i)^2 / \sum w_i^2$!
     - **Result:** Exact $5\sigma$ frequentist toy $p_0$ to 5% relative precision in **$5{,}000$ toys instead of $10^8$** — a **$20{,}000\times$ speedup** that CMS Combine fundamentally cannot perform!

#### Verification Criteria
1. Toy-based $5\sigma$ discovery test on a 1-bin Poisson counting model (where exact analytical Poisson tail $p_0$ is known to 15 digits!): verify Importance-Sampling `hybrid_new_significance` with `5,000` toys matches exact $p_0 \approx 2.87 \times 10^{-7}$ within `< 5%` relative error and reports accurate `p_value_err` & `ESS`.
2. Benchmark `hybrid_new_limit` on a 20-nuisance card: verify B-only reuse + CRN + warm-start cuts wall time by $\ge 4\times$ and reduces run-to-run seed variance on `observed` by $\ge 2.5\times$.
3. Unit test `eval_point_adaptive` at $r \gg r_{\text{limit}}$ (`k = 0`): verify Wilson/Jeffreys error is strictly $> 0$ and never stops prematurely on tiny `N`.

---

### REV-NUM-16 — Automatic Affine/Diagonal Parameter Scaling & Multi-Scale Numerical Pathology Benchmark Suite

- **Category:** `PERFORMANCE`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-4`
- **Where:** `src/fit.rs:642-765`, `src/lbfgs.rs:76-82, 198-202, 242`, `src/diagnostics.rs:679`, `benches/` (new)

#### Combine's Concession
Minuit2 requires users to manually set step sizes / parameter rescalings (hence SMEFT's ugly `_x05` / `XE2` / `XEm2` parameter-name hacks in `STXStoSMEFTModel.py`!) and breaks down when mixing raw yield `RooParametricHist` parameters ($10^7$) with Gaussian nuisances ($O(1)$) and tiny EFT couplings ($10^{-3}$).

#### Current `v0.5.0` State
1. **Unscaled Optimizer & Stopping Criteria (`src/lbfgs.rs:76-82`, `src/fit.rs:686-765`):**
   - `projected_gradient_norm` (`lbfgs.rs:80`) computes `((x - g).clamp(lo, hi) - x).abs()` in **unscaled** coordinates: a parameter on scale $10^6$ (e.g., `transfer` bin yield or `gmN 1000000`) has gradient $O(10^{-6})$ even $1\sigma$ away from the minimum, while a Wilson coefficient on scale $10^{-4}$ has gradient $O(10^4)$ even $10^{-4}\sigma$ away!
   - `lbfgs.rs` initializes $H_0 = I$ (unscaled!) on step 0, causing extreme zig-zagging when parameter scales span $> 10^3$.
   - `diagnostics.rs:679` adds hardcoded absolute jitter `+ 1e-12` to `cov[(r, r)]` before Cholesky — inflating variances of $10^{-7}$-scale parameters by $100\times$ while doing nothing for $10^8$-scale parameters!
2. **No Automated Numerical-Scaling Benchmark or Pathology Stress Suite:**
   `Cargo.toml` has no `[[bench]]` targets tracking scaling across $N \in \{50, 500, 2000, 5000\}$ nuisances, high-count cancellation ($n_b = 10^{10}$), or non-convex pathologies.

#### Recommended Superior Implementation
1. **Automatic Diagonal Preconditioning / Coordinate Scaling Wrapper (`ScaledObjective`):**
   Before invoking L-BFGS-B or TRON Newton-CG, compute a positive scale vector $s_i > 0$ for every free parameter $i$:
   - Constrained Gaussian `lnN`/`param`: $s_i = \frac{1}{2}(\sigma_{\text{down},i} + \sigma_{\text{up},i})$,
   - Poisson `gmN` / `cell_stats`: $s_i = \sqrt{\max(g_i, 1.0)}$,
   - Bounded `lnU`/`shapeU`/POI: $s_i = \min(0.25(u_i - l_i), \max(|x_{0,i}|, 1.0))$,
   - Refined once via exact diagonal Gauss-Newton curvature (`REV-NUM-09`): $s_i \leftarrow 1 / \sqrt{\max(H^{\text{GN}}_{ii} + H^{\text{prior}}_{ii}, s_i^{-2})}$.
   Optimize in dimensionless coordinates $\tilde{x}_i = (x_i - x_{\text{ref},i}) / s_i$ where $\tilde{g}_i = s_i g_i$, $\tilde{H} = D H D$ has **unit diagonal**, `gtol = 1e-9` is physically dimensionless ($10^{-9}\sigma$!), and Cholesky jitter in `diagnostics.rs:679` scales relative to the diagonal (`1e-12 * cov[(r, r)].max(1e-30)` — or correlation-matrix Cholesky $C = D R D$!).
2. **Numerical Pathology & Scaling Regression Suite (`tests/numerics_stress.rs` + `benches/scaling.rs`):**
   Lock in permanent regression coverage against every hazard found in this audit:
   - **High-Count Cancellation:** 200 bins $\times$ $10^{10}$ counts (exact $2\Delta\mathrm{NLL}$ vs arbitrary precision),
   - **Zero-Count BB-Lite Kink:** $n_b = 0$, $0 \le V_b < T_b^2$ (analytic vs FD gradient check `< 1e-9`),
   - **SBI $r = 0$ Singularity:** `interferenceModel` SBI `fit_b`, `Significance`, `AsymptoticLimits`,
   - **Multi-Scale Stiffness:** Simultaneous $10^9$ `transfer` yields + $10^{-4}$ SMEFT WCs + $O(1)$ `lnN` nuisances,
   - **38$\sigma$–200$\sigma$ Downward `CLs`:** Extreme downward fluctuation asymptotic limit,
   - **Multimodal Landscapes:** `cVcF` $\kappa_F < 0$ reflection, $HH$ double minimum, BB-lite bimodal trap,
   - **Mega-Scale Throughput (`criterion`):** $N \in \{100, 500, 2000, 5000\}$ nuisances, $M_t = 150$ shape systematics/template, tracking wall time, allocations/eval, and peak RSS.

#### Verification Criteria
1. Multi-scale test rescaling one parameter by $10^6$ and another by $10^{-6}$: verify iteration count, final NLL, and dimensionless EDM are **invariant within 5%** under arbitrary unit rescalings!
2. Correlation-scaled Cholesky in `diagnostics.rs` passes exact yield-uncertainty tests across parameter scales spanning $[10^{-8}, 10^{+8}]$.
3. CI stress test `tests/numerics_stress.rs` runs in $< 5\text{ s}$ and blocks any future regression in cancellation, AD accuracy, saddle escape, or zero-allocation hot paths.

---

## Phased Implementation Roadmap & Synergy Map

| Phase | Target Horizon | Findings Included | Compounding Numerical & Speed Impact |
|---|---|---|---|
| **Phase 0 — Correctness & Zero-Cost Speedups** | `Pre-Wave-3` | `REV-NUM-01`, `02`, `03`, `04`, `05`, `06`, `07` | Eliminates **all P0/P1 numerical bugs** (cancellation, zero-bin BB gradient, saddle `edm<0`, `ftol` bound exit, SBI `sqrt(0)`, `38σ` CLs, `Rng::poisson` PTRS) AND delivers immediate **$30\text{–}300\times$ speedups** on shape cards, scans, and impacts without changing public APIs. |
| **Phase 1 — Second-Order & Sparse Architecture** | `Wave-3` | `REV-NUM-08`, `09`, `10`, `11`, `12` | Zero-allocation SSA bytecode + SoA/SIMD (`5–10×`), exact `Model::hvp` + BB-lite Schur complement, matrix-free TRON Newton-CG, graph-colored sparse `faer` LDLT, and $O(N)$ gradient `RobustHesse` — unlocking **sub-second fits at $N = 2{,}000\text{–}5{,}000$ nuisances** where Minuit2 takes an hour and Clad AD fails. |
| **Phase 2 — Frontier Inference Algorithms** | `Wave-3` / `Wave-4` | `REV-NUM-13`, `14`, `15`, `16` | Envelope-Theorem 30–50× faster adaptive 2D/3D contour tracing (capturing disconnected islands!), Sobol/symmetry/Deflated-Newton global optimization, CRN + Importance-Sampling $5\sigma$ `HybridNew` ($20{,}000\times$ fewer tail toys!), and scale-invariant preconditioning + permanent stress benchmarks. |
