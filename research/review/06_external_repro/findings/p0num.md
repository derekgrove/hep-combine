# p0num — external check of REV-NUM-07, REV-NUM-03 (open parts d, e), REV-NUM-04

Source: frozen v0.6.0 tree (`<scratch>/snap`, main@8c8e2ba). `src/model.rs`, `src/fit.rs` and `src/lbfgs.rs` are the same as in v0.5.0.
Harnesses: `06_external_repro/ext_p0num_*.rs` (build: `cargo build --release --no-default-features --offline --example <name>`).
Inputs: `p0num_inputs/`. Raw outputs: `outputs/p0num_*.txt`. All timings: `RAYON_NUM_THREADS=1`, minimum of 7 repeats (5 for fits and eigen), on a shared 10-core machine. Only ratios and exponents are reported.

---

## REV-NUM-07 — performance

### NUM-07(a): template-morphing gradient costs O(M² B) per template
**Verdict:** CONFIRMED that it scales as O(M² B). PARTLY on size: the speedup you can get is about M/4 to M/3 per `nll_and_grad`, not 30–300×.
**Level:** RUN
**Evidence:**
- Code: `src/model.rs:2041-2048` calls `t.shape(params, Some(k))` for each morph k. `Template::shape` (`src/model.rs:418-457`) loops over all M morphs and all B bins and allocates 4 Vecs each time. So the work per template is M·(M·B).
- Inputs: `p0num_inputs/mk_morph_cards.py` builds synthetic cards with 1 channel and 2 processes (sig, bkg), B ∈ {10, 100, 1000} and M ∈ {1, 4, 16, 64} `shape` nuisances on both processes. Each card has a control twin ("lnN") that swaps the M `shape` nuisances for M `lnN` nuisances, so the parameter count is the same but nothing is morphed.
- Harness: `ext_p0num_morph.rs <card>`. Output: `outputs/p0num_morph_grid.txt`.
- Scaling of `nll_and_grad` on the shape cards:
  - In M (B=1000, M 16→64): exponent **1.75**. The in-example replica of the library loop alone gives 1.87, consistent with M² once constant overheads are counted.
  - In B (M=64, B 10→1000): exponent **0.98**.
  - For comparison, the lnN twins scale as M^0.75 over the same range.
- Shape card vs. lnN twin, ratio of `nll_and_grad` time:

  | B \ M | 1 | 4 | 16 | 64 |
  |---|---|---|---|---|
  | 10 | 1.5× | 2.9× | 9.5× | 40× |
  | 100 | 1.6× | 3.0× | 10.5× | 44× |
  | 1000 | 1.7× | 3.3× | 10.1× | 41× |

  Ratio of full `fit` time at M=64: 19× (B=10), 40× (B=100), 47× (B=1000).
- Attribution with a timer in the example, not in the library. `ext_p0num_morph.rs` contains a copy of the library's quadratic loop and an O(M·B) single-pass adjoint. The adjoint matches the copy to ≤ 8e-14 relative on every card.
  - At B=1000, M=64 the quadratic loop copy takes **80%** of a library `nll_and_grad` call, and the adjoint takes **2.7%** of the copy's time.
  - Morph-related cost (shape-card time minus lnN-twin time) is 1.22× the copy's time. My estimate of the remaining O(M·B) cost is therefore 1.2–2.4× the adjoint copy.
- Speedup of `nll_and_grad` I expect from fixing (a) alone:

  | M | expected speedup |
  |---|---|
  | 4 | ~1.8–2.3× |
  | 16 | ~4–6× |
  | 64 | ~13–20× |

  Hard bounds at M=64: at least 4.6×, even if all unexplained time were unrelated to morphing; at most 21×, the shape card's time divided by (lnN twin time + adjoint time).
  The speedup grows about linearly in M. Extrapolating to the review's example of M=120 per template gives roughly 25–40×.
**Practical severity:** Moderate. It matters for cards with dozens or more `shape` systematics per template, such as JES splits and theory variations, where `nll_and_grad` dominates. It does not matter for M ≤ 4, where the gain is under 2.3×. The review's figure of "120× wasted work" counts inner operations. The wall-clock gain is about 3–4 times smaller, because the forward pass, the rest of the gradient and the O(M·B) floor remain.
**Smallest fix:** In `nll_and_grad`, run one forward pass per template that keeps (h, total, cropped), then one adjoint pass over the bins and one dot product per morph. This is the `linear()` function in `ext_p0num_morph.rs`, about 30 lines, and it matched the copy of the library loop to ≤ 8e-14.

### NUM-07(b): eigendecomposition computed twice, plus an LU inverse
**Verdict:** CONFIRMED in the code. The cost is REFUTED as a meaningful share of the fit for the model sizes tested (N ≤ 66 parameters). The review's absolute figure of 20–40 s per eigendecomposition at N=2000 is overstated.
**Level:** RUN (cost); READ (count)
**Evidence:**
- Count per fit:
  - `src/fit.rs:770` runs one full `symmetric_eigen`.
  - `:779-792` runs a second `symmetric_eigen` on `submatrix(&h, !held)` whenever any variable is free. That is every fit with a free parameter, and when nothing is held the submatrix equals `h`.
  - `:810` runs `try_inverse` (LU).
  - Total: 2 eigendecompositions and 1 inverse per fit. In every fit log I captured, these come after the `Newton:` line.
- Cost: `ext_p0num_eigen.rs` → `outputs/p0num_eigen.txt`.
  - Current code (2 eigen + LU inverse) vs. minimal (1 eigen + Cholesky inverse): **1.5–1.7×** for N = 50–800.
  - nalgebra `symmetric_eigen` scales as N^2.93 between N=400 and N=800. Extrapolated to N=2000 on this machine it takes about 3.6 s, not 20–40 s.
- Share of the fit: this tail after Newton (final gradient, 2 eigendecompositions, inverse, warnings) is 0.5–3% of fit time on the shape cards (`outputs/p0num_fit_phases.txt`). At N=66 it is negligible.
- Comparison with the Hessian: one finite-difference Hessian costs 2N gradient evaluations. At N=800 the duplicated eigendecomposition (~0.25 s) is comparable to one Hessian only if `nll_and_grad` takes ≲150 µs.
**Practical severity:** Low. Saves ≤ 40% of the post-fit linear algebra. That is only visible for N ≳ 500 with a cheap `nll_and_grad`.
**Smallest fix:** Reuse `smallest` when `!held.iter().any(|&b| b)`. Compute the covariance from the eigendecomposition already done, or with a Cholesky factorisation.

### NUM-07(c): Hessians computed and then discarded (scans, profiles, impacts)
**Verdict:** CONFIRMED (count). PARTLY (size): skipping them saves about 1.3–4.5× per profiled point, not 30×.
**Level:** READ (call sites) + RUN (time fractions)
**Evidence:**
- Every `fit` and `fit_with` computes one `hessian_fg` per Newton step (`src/fit.rs:726`, 2N gradient evaluations each), plus the dense linear algebra in (b). The log line `Newton: k step(s)` confirms k Hessians. In this grid k = 1 on all 24 fits. Elsewhere in this report k ranges from 1 to 26 (`outputs/p0num_scale_out.txt`, `p0num_stale_out.txt`).
- `stats::Profile::nll` (`src/stats.rs:123-154`) runs `fit` once, or twice when the nearest stored solution is not the global best, and uses only `res.nll` and `res.point`. Every Hessian and eigendecomposition in that path is discarded.
- I did not read the `multidim::EvalContext::eval_fixed` and `impacts` call sites in detail. I did see that they call `fit_with`, via `src/multidim.rs:1124-1152`.
- Measured share of fit time spent in the Newton phase (one Hessian per fit here): 0.19–0.78. It is largest for M=64 shape cards: 0.60–0.78 (`outputs/p0num_fit_phases.txt`).
  - A Hessian-free minimiser for profile points therefore saves at most 1/(1−0.78) ≈ 4.5×, and typically 1.3–2.5×.
  - Caveat: the Newton step also polishes the minimum after L-BFGS-B stops on `ftol`. Removing it changes the profiled NLL at the ~1e-9 level.
- Combined estimate, not measured end-to-end: on a profile or scan point of an M=64 shape card, (a) and (c) together could give about 13–20× × 1.7–4.5× ≈ **20–90×**.
**Practical severity:** Moderate for scans, limits and impacts on large shape cards. Small for single fits.
**Smallest fix:** Add a `minimize_nll` path, either `fit_with` without the post-processing or with an optional Newton polish, and use it in `Profile::nll`, `eval_fixed` (when `track_errors` is empty) and impacts scans.

### NUM-07 overall: is "30–300×" supported?
**Verdict:** PARTLY.
**Level:** RUN
**Evidence:**
- About 30× is plausible only for cards with ≳100 `shape` systematics per template, and only when (a) and (c) are combined in scan or impact workloads. For a single `fit` with M=64, the realistic gain is about 13–20×.
- 300× is not supported by anything I measured.
- The review's own benchmark (50 bins, 100 shape nuisances, ≥30× on `nll_and_grad`) sits at the edge of what the M-scaling predicts: ~M/4 to M/3 ≈ 25–33×.
- I did not test impact parallelisation.

---

## REV-NUM-03 — open parts

### NUM-03(d): the Hessian used for the final covariance is stale
**Verdict:** PARTLY. It is real, but only when the Newton loop uses up `max_newton` with the last step accepted. In that case `converged` is always false. It cannot happen on a fit reported as converged.
**Level:** RUN + READ
**Evidence:**
- `h` is computed at the start of each iteration (`src/fit.rs:726`). Every exit by `break` (`:745`, `:739`, `:761`, `:722`) leaves `h` evaluated at the final `x`. Only when the `for` loop runs out after `x = new` (`:758`) are both `h` and `edm` from the previous iterate. That `edm` was ≥ `tolerance`, or the loop would have exited. So `converged` (`:808`) is false.
- Run: `ext_p0num_stale.rs <card>` calls `fit_with(.., 1e-6, max_newton, ..)` and recomputes `hessian_fg` at `res.point` with the same step 1e-5. Output: `outputs/p0num_stale_out.txt`.
  - Card `small1e7` (needs 26 Newton steps), reported error ÷ fresh-Hessian error at the reported point:

    | max_newton | ratio | converged |
    |---|---|---|
    | 1 | 0.92 | false |
    | 2 | 1.05 | false |
    | 5 | 0.99 | false |
    | 50 | 1.0000 | true |

  - `small1e9` (15 steps): 0.94 at max_newton=1, 1.0000 once converged.
- With the default `max_newton = 50` (`fit`, `multidim` default `src/multidim.rs:252`, `parametric` default `src/parametric.rs:1981`), I could not produce a case that runs out of Newton steps. The slowest case took 26 steps.
**Practical severity:** Low. It affects only the errors and covariance printed for fits already flagged as not converged. The size is a few to 8% at the next-to-last iterate.
**Smallest fix:** After the loop, if the last iteration accepted a step, recompute `h` and `edm` at `x` (one more Hessian, only on that path).

### NUM-03(e): the fixed step 1e-5 in `hessian_fg` gives wrong curvature for very large or very small parameters
**Verdict:** CONFIRMED. Silent and large for small-scale parameters (|x| ≲ 1e-5). Mild for large ones up to 1e11. Fails loudly at ≥ 1e12.
**Level:** RUN
**Evidence:**
- Inputs: `p0num_inputs/mk_scale_cards.sh` builds 2-bin counting cards. Bin b has one process with rate s scaled by `R rateParam` and n observed events, so the exact answer is R̂ = n/s and σ_R = R̂/√n. Bin a pins r.
- Harness: `ext_p0num_scale.rs <card> <n>`. It compares `FitResult.errors` with the exact σ and with a Richardson-extrapolated central difference of the analytic gradient using a relative step. Richardson agrees with the exact value to ≤ 1e-5 in every case. Output: `outputs/p0num_scale_out.txt`.

  | card | R̂ | σ exact | reported err / σ | `converged` |
  |---|---|---|---|---|
  | big1e6 | 1e6 | 1e3 | 1.000000 | true |
  | big1e9 | 1e9 | 3.16e4 | 0.995 | true |
  | big1e10 | 1e10 | 1e5 | 1.061 | true |
  | big1e11 | 1e11 | 3.16e5 | 0.949 | true |
  | big1e12 | 1e12 | 1e6 | **NaN** (H column exactly 0, since x+1e-5 == x) | **false** ("Hessian not positive definite") |
  | ctrl1 | 1 | 1e-3 | 1.000000 | true |
  | small1e4 | 1e-4 | 1e-7 | 0.995 | true |
  | small1e5 | 1e-5 | 1e-8 | **0.0049** (200× too small; H_RR 4.1e20 vs exact 1.0e16) | **true** |
  | small1e6, range [0,1] | 1e-6 | 1e-9 | **3.32** | true |
  | small1e6, range [-1,1] | 1e-6 | 1e-9 | 0.9998 | true |
  | small1e7 | 1e-7 | 1e-10 | **10.05** | true |
  | small1e9 | 1e-9 | 1e-12 | **100.0** | true |

- Mechanism, consistent with the numbers:
  - If h=1e-5 > R and the lower bound is 0, `hessian_fg` takes the forward one-sided branch (`src/fit.rs:504-509`). The column becomes ≈ n/(R(R+h)), so err/σ ≈ √(h/R). That predicts 3.3, 10 and 100, as observed.
  - If R ≈ h, the backward probe lands about 1e-10 above the pole at 0. The central difference is then dominated by the 1/R² blow-up, and the error is under-estimated 200×.
  - Ranges that allow negative values switch to the adaptive domain-wall branch, which comes out right (small1e6, range [-1,1]).
- The review's claim of "~5% relative step error at 1e9" is roughly right: I see 0.5% at 1e9 and 5–6% at 1e10–1e11. "All-zero column at ≥1e11" happens at 1e12 in my test, where it is caught as not PD.
**Practical severity:**
- High for anyone with a parameter of order 1e-5 or smaller and a [0, x] range, such as a rateParam or POI in absolute units like a cross-section in pb, a branching fraction, or small Wilson coefficients. The fit reports `converged` with uncertainties off by 3–100× (too large) or 200× (too small), and nothing warns.
- Low for large-scale parameters below 1e11.
**Smallest fix:** Use a per-parameter step in `hessian_fg`, `h_i = 1e-5 · max(|x_i|, σ_i-estimate, tiny)` with the `temp = x+h; h = temp − x` trick. Alternatively, rescale parameters internally by a characteristic scale before the polish. Either way, add a check that h_i < (x_i − lo) before taking a one-sided difference over a pole.

---

## REV-NUM-04 — L-BFGS-B (testing your judgment that `sy > eps·yᵀy` and `ftol = 1e-15` are reference behaviour)

The oracle is scipy 1.13.1 L-BFGS-B (Fortran v3.0, with GCP) on the same problems with the same settings: `p0num_inputs/scipy_lbfgsb_oracle.py` → `outputs/p0num_lbfgs_scipy.txt`. The library minimiser is run by `ext_p0num_lbfgs.rs` → `outputs/p0num_lbfgs_rust.txt`. For attribution, `ext_p0num_lbfgsv.rs` uses a copy of `src/lbfgs.rs` (`ext_p0num_lbfgs_v_lib.rs`) with four switches → `outputs/p0num_lbfgs_variants.txt`:
- V_SY: the curvature test in the form I believe lbfgsb.f uses, `sᵀy > eps·(−g_oldᵀs)`.
- V_FTOL: skip the `ftol` test on an iteration that put a variable on a bound.
- V_NOMARGIN: no 10% safeguard margin in `interpolate`.
- V_LSE: 60 line-search evaluations instead of 20.

### NUM-04(i): `sy > f64::EPSILON * yᵀy` (`src/lbfgs.rs:232`) discards curvature on stiff problems
**Verdict:** NOT REPRODUCED as a harm.
**Level:** RUN (no effect); READ (form)
**Evidence:**
- For a convex quadratic, sᵀy/yᵀy ≥ 1/κ_max. Pairs are rejected only when the curvature exceeds 1/eps ≈ 4.5e15 in parameter units. The review's examples (1e10, 1e12) cannot trigger it.
- Toggling V_SY changed **no** result on any probe: P1 and P1b with κ up to 1e20, P2, P3.
- The form differs from what I recall of lbfgsb.f (`dr <= epsmch*ddum` with ddum = −gᵀs, which is scale-invariant). I could not check this against the Fortran source here, since only the compiled `.so` is installed. Treat that point as READ-from-memory.
**Practical severity:** None demonstrated.
**Smallest fix:** Optional. Use `sy > eps * (-dot(g_old, s))` for parity with the reference.

### NUM-04(ii): `ftol = 1e-15` stops early on a bound-truncated step
**Verdict:** PARTLY — this refutes your judgment in part. The `ftol` test itself is scipy's. But combined with the line search that stops at the first bound (no GCP), it ends L-BFGS-B at iteration 1 on problems where scipy converges. `combine_fit::fit` then **fails** ("Hessian not positive definite"), where scipy's projected method finds the minimum. The failure is flagged, not silent.
**Level:** RUN
**Evidence:**
- Inputs: `p0num_inputs/mk_bound_card.py <out> 5 list:2e-12,1e-3,1e-3,1e-3,1e-3` builds L1 and L2. Each has one signal bin (1e6 expected at r=1, 1000010 observed, so r̂ = 1.00001) and 5 empty bins, each with an unconstrained rateParam R_k ∈ [0,10]. The optimum is R_k = 0. R_0 starts 2e-12 above its bound.
- The library L-BFGS-B on the same function (P2 L1): `it=1, CONVERGENCE: RELATIVE REDUCTION OF F`, projected gradient **10**, r = 1.000000, R_1..4 = 1e-3.
- scipy: it=4, r = 1.00001, all R_k = 0, pg 1e-2.
- With V_FTOL only: r = 1.00001, all R_k = 0. The early stop is caused by the bound-truncation and `ftol` interaction.
- End-to-end (`ext_p0num_bound.rs`, `outputs/p0num_bound_out2.txt`): `L-BFGS-B: 1 iterations ... RELATIVE REDUCTION`, then `Newton: singular Hessian, stopping` (R_k on empty bins have zero curvature), giving `converged=false`, r = 1.000000 ± NaN, R_k = 1e-3.
- Without the 2e-12 near-bound start (L3, or all-equal starts K5_*), the fit converges correctly (`outputs/p0num_bound_out.txt`).
- I could not make `fit` report `converged=true` at a non-minimum. When Newton exits with edm<tol, the free variables are stationary and the held ones satisfy KKT. A non-PD Hessian is caught by `:808`.
**Practical severity:** Low to moderate. It needs a start point a hair (≳1e-12, ≲ the ftol-scaled distance) above a bound plus a direction with zero curvature. Warm starts from earlier fits, as in scans and toys, could produce such starts, but I did not observe one in the wild.
**Smallest fix:** Do not take the `ftol` exit on an iteration whose step was cut at `a_max` (V_FTOL, 1 line). Better, implement the GCP or a projected-arc search.

### NUM-04(iii, beyond your two items): line search fails at iteration 0 on stiff or badly scaled problems
**Verdict:** CONFIRMED (new evidence). The cause is the line search, not `sy` or `ftol`.
**Level:** RUN
**Evidence:**
- P1, 0.5(κx₁² + x₂²) from (1/√κ, 1): the library gives `ABNORMAL: LINE SEARCH FAILED` at **it=0** for κ ≥ 1e15. scipy converges for κ=1e15 (pg 4e-14).
- P1b, a rotated version: the library fails at it=0 for κ ≥ 1e16. scipy converges in 2 iterations.
- P3 (the review's test, 100 variables at 1e-14·i ≥ 0 plus 5 free variables and a 1e7 offset): the library fails at it=0 with pg 10. scipy converges with pg 4e-15.
- Attribution:
  - V_NOMARGIN together with V_LSE fixes P1b. The cubic step is clamped 10% inside the bracket (`src/lbfgs.rs:293`) and there is a 20-evaluation cap, so the step cannot shrink by the ≥1e7 needed.
  - P3 is only fixed by GCP-like behaviour. The first-bound step of 5e-15 lowers f by less than one ULP of f=1e7.
- End-to-end the Newton polish rescues these. The small-scale rateParam cards (small1e5 to small1e9) all log `L-BFGS-B: 0 iterations, ABNORMAL: LINE SEARCH FAILED` and then converge after 2–26 Newton steps, each a full finite-difference Hessian.
**Practical severity:** Low to moderate. Results stay correct through Newton, but at the cost of many Hessians, and with the wrong curvature from NUM-03(e) on small-scale parameters.
**Smallest fix:** Drop the 10% margin in favour of dcstep-style safeguarding (or allow ≥40 evaluations), and add GCP or projected search.

### Side observation (outside the claims): r error is NaN when a bound-held parameter has zero curvature
**Level:** RUN
In `outputs/p0num_bound_out.txt` (cards K5*), the fit is `converged=true` with r = 10.000000 **± NaN**. The covariance is `try_inverse` of the full `h` (`src/fit.rs:810`), and that matrix has zero rows for the R_k held at 0 in empty bins. Inverting the free submatrix would give r's error. This affects any card with a floating normalisation on empty bins that ends up at its bound.

---

## Not done
- I did not time impacts parallelisation or the `multidim` grid code paths, so (c) for impacts rests on reading only.
- I did not modify the library to measure an end-to-end speedup with the adjoint gradient. The 13–20× figure is an attribution estimate bounded by 4.6–21×, not a measured patched build.
- The N=2000 eigendecomposition time is extrapolated from N ≤ 800 (exponent 2.93), not measured.
- I did not reproduce a stale Hessian with the default `max_newton = 50`.
- I did not verify the exact form of lbfgsb.f's curvature test against its source (only the compiled scipy was available).
- I did not test the review's NUM-03 items 1, 2 and 4 (saddle edm<0, backtracking, silent zero columns) beyond what appears above. You said item 1 is already known.
