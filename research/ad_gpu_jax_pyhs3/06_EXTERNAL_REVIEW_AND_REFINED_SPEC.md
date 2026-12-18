# 06 — External Expert Review & Second-Pass Refined Implementation Spec

**Target snapshot:** `main` @ `10b986f` (`hep-combine v2.0.1`, `#![forbid(unsafe_code)]`, MSRV `1.91`)  
**Purpose:** Permanent record of the independent external expert review of `00`–`05` plus our source-verified second-pass review of `PROP-01` through `PROP-07`, ready to serve as the authoritative implementation brief for a follow-up `/swarm` session.

---

## Part A — Key Empirical Findings & Corrections from the External Review

Measured on Apple M5 (10 cores, 4P+6E), `rustc 1.91.0`, release build, on `examples/scale_500bin` (45 minimizer params, 500 bins, 3,000 cells, 56,000 `lnN` entries), `examples/quick_demo`, and `cms_combine_showcase/card1` (97 params, 1,786 bins, 28,824 cells, 826,023 `lnN` entries), plus live `pyhs3` (`0.4.2` PyPI and HEAD `372490f`, 2026-12-17):

1. **L-BFGS-B iteration count dominates binned fits (88–90% of `fit()`):**
   - `scale_500bin`: `36.8 ms` total; L-BFGS-B is `32.2 ms` (88%, 210 iters, 247 evals).
   - `card1`: `1,039 ms` total; L-BFGS-B is `937 ms` (90%, 486 iters, 552 evals).
   - Prototype two-phase coarse L-BFGS → guarded exact-Hessian Newton: **`scale_500bin` `36.8 → 10.2 ms` (3.6×)**, **`card1` `1,039 → 161 ms` (6.4×)**, reaching `1.3e-8` / `3.4e-7` lower NLL.
2. **`lnN` signature-group compression beats SIMD & disproves `halfdiff == 0.0`:**
   - `lnN` forward+reverse is **57.8% (`scale_500bin`) / 68.0% (`card1`)** of a gradient.
   - Exact `halfdiff == 0.0` is **0.0%** (`scale_500bin`), **6.2%** (`card1`), **4.9%** (`quick_demo`) due to `1/κ` rounding (~`1e-17`).
   - Collapsing cells sharing identical `(col, log_hi.to_bits(), log_lo.to_bits())` reduces `56,000 → 1,120` (`scale_500bin`, micro-kernel **6.2× faster**, `62.7 → 10.2 µs`) and `826,023 → 196,645` (`card1`, **3.7× faster**, `982 → 265 µs`). Forward is bitwise identical; reverse differs by `≤ 1.3e-14` relative.
3. **Kink hazard in exact Hessians (NEVER swap reported covariances):**
   - Reproducer: 1 bin, `alpha param 0.0 -0.5/+1.5`, fit lands at `α = 0.0` exactly.
   - Straddling FD `fit()`/`hesse()`: `H_αα = 2.4247`, `α_err = 0.6708`, `r_err = 1.0632`.
   - `exact_hessian` at `α = 0` or `+1e-9`: `H_αα = 0.6469`, `α_err = 1.5000`, `r_err = 1.2226` (at `-1e-9`: `α_err = 0.5000`).
   - **Rule:** Keep straddling FD (`hessian_fg`) for all reported covariances; use `exact_hessian` only for search directions.
4. **Saturated deviance hazard in L-BFGS-B:**
   - Directly switching `lbfgs` to `nll_and_grad_saturated` with `ftol = 1e-15` caused `scale_500bin` to take `+38%` more iterations (`210 → 291`) and caused `card1` and `quick_demo` to exit with `ABNORMAL: LINE SEARCH FAILED`.
   - `FitResult::nll` is read in 426 places across 22+ files and serialized in snapshots/JSON — **`FitResult::nll` MUST ALWAYS stay raw**.
5. **`NllScratch` is 1–5% on L-BFGS-B, but `krylov::hvp` allocates 7.2 MB/call on `card1`:**
   - `NllScratch` saves `3.7%` (`scale_500bin`) / `5.3%` (`card1`) of L-BFGS-B, while `exact_hessian` allocates `N_free × 7.2 MB` (~700 MB on `card1`), which becomes significant once `PROP-01` lands.
   - `hessian_fg` runs `fg` on `rayon` threads (`src/fit.rs:731-967`) — NEVER capture `RefCell<NllScratch>` in a closure passed to `hessian_fg`.
6. **Missed FD sites & stale `"exact"` comments:**
   - Missed FD sites: `src/validate/model_checks.rs:440`, `src/postfit_shapes.rs:768-788` (under an `"exact"` comment at L749), `src/bayesian.rs:739-753` (Jeffreys log-prior slope), `src/fast_scan.rs:721,802-824`.
   - Stale `"exact"` comments over FD code: `src/pdfs/fft_conv.rs:10`, `src/parametric.rs:1691,1744`, `src/bayesian.rs:1314,3620-3621`.
7. **Unbinned `ParamRef` hoisting confirmed 5× + unexplained 1.6× thread-scaling catch:**
   - Direct params `42 ns/event` vs. formula-derived `212 ns/event` (7.0 heap allocs/event = 701,236/call at 1e5 events).
   - `ParamRef::uses_obs()` (`src/pdfs/mod.rs:849`) unconditionally returns `false` for `PdfIntegralRatio` — latent soundness bug if it wraps a conditional PDF.
   - `1e6`-event unbinned `nll_and_grad` scaled only `42.1 ms` (1t) → `25.9 ms` (10t) — our second-pass inspection traced a likely cause to `src/parametric.rs:2567-2585` (`PARALLEL_CHUNK_SIZE = 512` → 1,954 tiny ~21 µs chunks allocating `ChunkAccum` and `PreparedScratch` per chunk across rayon threads).
8. **HS3 ↔ `pyhs3` live numerical findings:**
   - Naive `AsymPow → code4` shifts ΔNLL by up to `3.7e-2`; `pyhs3`'s own `CMS::process_normalization` smooths over `|θ| < 1` instead of Combine's `|θ| < 0.5` (`-4.1e-3` at `θ = 0.3`), and `CMS::asympow` is a hard switch at `0`.
   - Naive `autoMCStats → shared-γ staterror` shifts ΔNLL by `+0.085` (`r=0`) to `+30.8` (`r=10`) on `quick_demo` because Combine's BB variance scales per process (`Σ(rel_err·ν)²`), not as a fixed relative error of the sum.
   - **Verified exact standard HS3 encodings (≤ `9.6e-11` ΔNLL agreement in live `pyhs3` HEAD):**
     1. Branch-free `generic_function` for `lnN`: `c = 0.5*(abs(2*x+1)-abs(2*x-1))`, `s = 0.125*c*(c*c*(3*c*c-10)+15)`, `exp(x*(AVG + HD*s) + ...)` per signature group (`PROP-02`), attached as `normfactor`, with explicit `gaussian_dist` constraints.
     2. Per-sample Gaussian γ (`barlow_beeston_method: "full"`, explicit γ params declared in `domains` and `parameter_points`, `constraint: "Gauss"`, `data.uncertainties`).
     3. For shape-morphed processes carrying MC error: split into nominal sample (carries γ) + zero-nominal twin sample (carries `histosys` deltas + same multiplicative modifiers).
     4. Self-round-trip: full Combine structure in `misc.hep_combine` + SHA-256 hash of normative JSON; rebuild from `misc` iff hash matches.
   - Additional `pyhs3` blockers: `hs3.rs:2513-2558` silently defaults non-`generic_function` entries to `"1"` (P0 silent-wrong-physics import bug!); `pyhs3` rejects `x^y`, `&&`, `!`, ternary `?:` (use `pow(x,y)`, `abs`, `min`, `max`); `hs3_version: "0.3"` is tagged (2026-12-02) with breaking modifier schema (do NOT relax the `"0.2"` gate without a real v0.3 codec); exact `pyhs3` type strings are `CMS::process_normalization`, `CMS::asympow`, `CMS::fastverticalinterphistpdf2`, `CMS::FastVerticalInterpHistPdf2D2`, `CMS::ggZZ_background_dist`, `CMS::qqZZ_background_dist`, `crystalball_doublesided_dist`.
9. **Dossier errata to record (`00`–`05`):**
   - `02_GPU_MULTIGPU_FEASIBILITY.md`: `cubecl` safe launch exists (`#[cube(launch)]`) but MSRV is `1.95` (> 1.91); `echidna` MSRV `1.93`; `cranelift-jit 0.138` MSRV `1.97`; `wide` MSRV `1.90` & non-deterministic `exp`/`ln`; `num-dual` MSRV `1.89`; `card1` baseline is `1.04 s` (not ~4 s); RooFit CUDA vs vectorized CPU is 2.4×–2.8× (`arXiv:2505.12414` Table 2); binned GPU crossover is closer to `5e6–1e7` raw entries after grouping/threading.
   - `04_CMS_COMBINE_AND_JAX_ECOSYSTEM.md`: swap `arXiv:2609.19992` / `arXiv:2609.19761` attributions at L19/L24; drop `"5.5×"` (only ~10× on ATLAS WS); fix EPJ 295/337 arXiv pairings; `guitargeek/roofit` bridge is a gist; `~8 FTE` is DEMOS; `arXiv:2307.04007` is global impacts ref not HVP; CMS $m_W$ is *Nature* 652 (2026) 321; V100 OOM was on 100k-bin model; no SciPost paper found for `evermore`; no pure-JAX MIGRAD in `everwillow`/`optimistix`; `zfit2` is skeleton `0.0.1`; `jaxopt` unmaintained (not archived); Combine draft PR `#1297` exists for HS3 (no `autoMCStats`).

---

## Part B — Second-Pass Refined Specification for `PROP-01` through `PROP-07`

### `PROP-01` — Two-Phase Minimization in `fit_with`
- **Files:** `src/fit.rs` (`L2350-L2612`), `src/lbfgs.rs` (`L25-L47`), `src/model.rs` (`L4799-L4885` for `eval_dual_with_data`)
- **Required refinements over raw reviewer sketch:**
  1. Field name is `max_iterations` (NOT `max_iter`) in `lbfgs::Options`.
  2. Gate coarse Phase 1 (`ftol: 1e-7`, `max_iterations: 30`) on `max_newton >= 5 && free.len() <= 400`; when `max_newton < 5` or `free.len() > 400`, keep full `lbfgs::Options::default()`.
  3. Pass the same coarse options to the `REV-19` curvature-rescaling retry (`src/fit.rs:2387-2423`) and guard so Phase 1's `"STOP: TOTAL NO. of ITERATIONS REACHED LIMIT"` doesn't waste an unnecessary full-budget retry unless `max_ratio > 10.0`.
  4. Make Phase 1 `ftol` offset-independent by subtracting a fixed constant (`f_ref = model.saturated_nll_offset()`, or `fg(&x0).0`) *only* inside the L-BFGS closure while keeping `FitResult::nll` strictly raw (from one raw evaluation at the optimum).
  5. Use guarded exact search Hessian (`exact_hessian` when all finite and `max_asymmetry <= 1e-8 * max_diag`, with `debug_assert_eq!(ex.free_indices, free)`, else `hessian_fg`). Track `h_is_fd: bool` so `L2588` recomputes `hessian_fg` only when `h_stale || !h_is_fd` (avoiding duplicate FD Hessian when fallback already ran and `x` did not move). After recomputing final FD `h` at `L2589`, recompute `edm` from `(final_grad, h)` so `FitResult.edm` is always consistent with `FitResult.covariance`.
  6. If the guarded Newton loop exits without `edm < tolerance`, fall back to today's full-budget L-BFGS + Newton path from the best point found so far.
  7. Add `Model::eval_dual_with_data` (taking `&[f64]` `n_obs`/`gobs`/`bb_gobs`) so `DataOverlay` / toy fits don't misuse `self.n_obs` — or restrict exact search Hessian to non-overlay fits until wired.

### `PROP-02` — `lnN` Signature-Group Compression
- **Files:** `src/model.rs` (`ModelStructure`, `L968-L979`, `L1703-L1710`, `L2229-L2340`, `L2978`, `L3668-L3702`, `L4169-L4193`, `L4529-L4546`), `src/signal_grid.rs` (`L1516`)
- **Required refinements:**
  1. Keep `st.lnn` intact for external readers (`hs3.rs`, `lint.rs`, `signal_grid.rs`, `diagnostics.rs`, `physics_model/mod.rs`); store `lnn_groups: Option<LnnGroups>` as a derived cache inside `ModelStructure`.
  2. **Mutation safety:** Make `Model::structure_mut()` (`L1708`) automatically invalidate `st.lnn_groups = None` (or provide a `rebuild_lnn_groups()` called after construction and after `signal_grid.rs:1516` / `model.rs:2236` mutations) so silent stale caches are impossible.
  3. Wire `LnnGroups` into **all 4** evaluation paths: `eval_yield_forward_into` (`L3677`, both `f64` and `Dual`), `yield_reverse_pass_into` (`L4170`, both `f64` and `Dual`), `nll_with_data` (`L4529`), and `cell_coeffs` (`L2978`).
  4. Canonicalize `-0.0` → `+0.0` before `.to_bits()` in signature keys; exclude/sentinel zero-rate cells (`st.rate[i] == 0.0`); enable only when grouped entries `<= 0.7 * raw_entries`.
  5. Preserve deterministic ascending-cell summation order into `w_g[g]` (bitwise-identical forward, `≤ 1.3e-14` relative reverse).

### `PROP-03` — Kink-Safe Hessian Contract & Residual FD Cleanup
- **Files:** `src/fit.rs`, `src/model.rs`, `src/postfit_shapes.rs` (`L749-L790`), `src/validate/model_checks.rs` (`L440`), `src/bayesian.rs` (`L588-L636`, `L739-L753`, `L1277-L1358`, `L1314`, `L3620-L3621`), `src/ccc.rs` (`L854-L880`), `src/pdfs/fft_conv.rs` (`L10`), `src/parametric.rs` (`L1691,L1744`)
- **Required refinements:**
  1. Add `HessianMethod { FdStraddle, Exact }`, `KinkKind`, `KinkSite`, and `Model::kink_report(&self, params: &[f64], tol: f64) -> Vec<KinkSite>` covering: bifurcated constraints at `|θ - g_obs| <= tol`, active BB clamps & zero-count pin boundary, `SumClamped` floors, `ExoticConstraint` boundaries (`trG`/`unif`/`dFD`), template `1e-9` clamp floor, and active parameter bounds.
  2. `FitResult` is `#[non_exhaustive]` — add `hessian_method` and `kink_sites` cleanly (keeping `src/api.rs` / Python JSON additive-only) AND append a human-readable warning to `FitResult.warnings` whenever a kink lies within the FD step (`1e-5`).
  3. Reported covariances ALWAYS stay `FdStraddle`; `robust_hesse` stays macroscopic FD.
  4. Replace `postfit_shapes.rs:768-788` FD BB Jacobian with exact chain rule using `Model::bb_bin_sensitivity` + per-cell `Model::sparse_yield_jacobian` propagating into **both** `dnu_b/dtheta_k` and `dt_b/dtheta_k` (verified to `< 1e-10` vs. old FD!). Also clean up `bayesian.rs:588` (`sparse_yield_jacobian`), `ccc.rs:854` (`sparse_yield_jacobian`), `validate/model_checks.rs:440` (keep FD or document clearly), and fix all stale `"exact"` comments.
  5. Add the 1-bin bifurcated-constraint kink reproducer (`alpha param 0.0 -0.5/+1.5`) as a permanent regression test verifying `α_err ≈ 0.6708`, kink warning emitted, and `exact_hessian` at `±1e-9` giving `1.5` / `0.5`.

### `PROP-04` — Hoist Non-Observable `ParamRef`s + Unbinned Chunk Thread Scaling
- **Files:** `src/pdfs/mod.rs` (`L834-L892`, `L919-L1197`, `L3345-L3373`), `src/pdfs/analytic.rs` (`L50-L67`), `src/formula.rs` (`L741-L750`), `src/parametric.rs` (`L32-L35`, `L2564-L2607`)
- **Required refinements:**
  1. Fix `ParamRef::uses_obs()` at `src/pdfs/mod.rs:849` so `PdfIntegralRatio` checks whether its wrapped PDF is conditional/obs-dependent.
  2. Hoist only compound hoistable `ParamRef`s (`!uses_obs()` and not trivial `Const`/`Param`), skipping gradient storage when `!need_grad` and falling back to per-event evaluation if a hoisted value is non-finite.
  3. Add `Expr::eval_grad_into(&self, args: &[f64], scratch: &mut ExprScratch, out: &mut [f64]) -> f64` stored in `PreparedScratch` to eliminate the 3 per-event `Vec` allocations for observable-dependent `MixedExpr`/`GenericPdf`.
  4. Fix the unbinned 1M-event thread-scaling bottleneck at `src/parametric.rs:2567-2585`: switch from 1,954 tiny `512`-event chunks allocating fresh `PreparedScratch` per chunk to deterministic coarser chunking (e.g., `4096`–`8192` or fixed deterministic chunk count by `n_events`) + `rayon::map_init` for per-worker scratch buffers, preserving deterministic sequential chunk reduction order (bit-reproducible!).

### `PROP-05` — Portable Exact HS3 `v0.2` Export Profile & Live `pyhs3` Integration Test
- **Files:** `src/hs3.rs` (`L93`, `L155-L168`, `L400-L505`, `L606-L1190`, `L2196`, `L2505-L2565`, `L2848`), `src/workspace/declarative/hs3_io.rs`, `src/workspace/declarative/schema.rs`, `src/api.rs`, `tests/wave3a_arch_schema.rs`, `tests/wave4_hs3_sl_morph.rs`, plus new `tests/pyhs3_interop.rs`
- **Required refinements:**
  1. **Pin live `pyhs3` test FIRST** (skipping gracefully when Python/`pyhs3` absent, mirroring `live_root_roojsonfactorywstool_roundtrip_if_available`).
  2. **P0 import correctness fix:** Replace `.unwrap_or("1")` at `src/hs3.rs:2513-2558` — implement `product`/`sum`/`interpolation` or return a hard `Err` on unknown `functions` types instead of silently evaluating as `1.0`. Also support `lognormal_dist` auxiliary constraints (`hs3.rs:93`), optional `analyses` (`hs3.rs:2196`, fallback to `--poi` or first `normfactor`), and `CMS::` type aliases (`CMS::process_normalization`, `CMS::asympow`, `CMS::fastverticalinterphistpdf2`, `CMS::FastVerticalInterpHistPdf2D2`, `CMS::ggZZ_background_dist`, `CMS::qqZZ_background_dist`, `crystalball_doublesided_dist`).
  3. **Portable exact HS3 `v0.2` export (default, with legacy inline dialect behind an explicit flag for transition):**
     - Move ALL custom `combine_*` / `channel` / `nominal_mean` / `ignored` / `hi_bins` fields strictly out of normative nodes into `misc.hep_combine` alongside a FIPS 180-4 SHA-256 hash (`src/provenance.rs`) of the canonical normative JSON; self-import uses `misc.hep_combine` iff the hash matches.
     - Emit named variables and `pow(x, y)` (never `@k` or `^` or `?:`).
     - Emit Combine asymmetric `lnN` via the branch-free `generic_function` (`clamp(2θ,-1,1) = 0.5*(abs(2*θ+1)-abs(2*θ-1))`, quintic smoothstep, `exp(...)`) grouped by `LnnGroups` (`PROP-02`) as `normfactor`, with explicit `gaussian_dist` constraints.
     - Emit Gaussian `autoMCStats` BB-lite via per-sample Gaussian γ (`barlow_beeston_method: "full"`, γ declared in `domains` + `parameter_points`) + nominal/zero-nominal twin split for shape-morphed MC-stat processes. Emit a clear warning if γ count exceeds e.g. `2,000` (and optionally offer `--hs3-profile compact-approx` with an explicit approximation warning).
     - Refuse or emit `generic_dist` for bifurcated `param` constraints and refuse `RooMultiPdf` with clear diagnostics in portable mode.
     - Keep `hs3_version: "0.2"` (do NOT accept `"0.3"` without a dedicated v0.3 codec).
     - Expose `export_hs3` / `load_binned_hs3` cleanly in `src/api.rs`.
  4. **Mandatory live verification matrix:**
     - Live `pyhs3` (JAX `x64`): ΔNLL `< 1e-9` (`lnN`-only), `< 1e-8` (after profiling γ), **finite `jax.grad` & `jax.hessian` at `θ = -0.5, 0.0, +0.5`**, AND **negative shape pulls (`jes_shape = -1.0, -2.0`)** on the zero-nominal twin sample!
     - Live `ROOT 6.34` `RooJSONFactoryWSTool` round-trip (`tests/wave3a_arch_schema.rs`) MUST still pass without regressions!
     - Self-round-trip `< 1e-11` with matching hash + normative-only fallback test when hash is tampered.

### `PROP-06` — Warm `Metric` + `fit::minimize` in Minos & Tracked-Error Grids
- **Files:** `src/diagnostics.rs` (`L1841-L1960`, `L2179-L2195`), `src/multidim.rs` (`L1617-L1675`)
- **Required refinements:**
  - Verified all callers of `PoiProfile::at` read only `.nll` — build one `Metric::from_model` at `best.point`, use `fit::minimize` inside `PoiProfile::at`, and fall back to `fit()` only if `!res.converged || !res.nll.is_finite()`.
  - In `src/multidim.rs:1637-1675` (`!track_errors.is_empty()`), run `fit_minimize` across warm/best/initial starts to locate the best converged `point`, then compute `hesse_typed` once on the winning point instead of calling full `fit_with` up to 3 times.

### `PROP-07` — Scratch Reuse in Optimizer Closures & `Dual` HVPs
- **Files:** `src/fit.rs` (`L1961, L2285`), `src/toys/test_stats.rs` (`L802`), `src/signal_grid.rs` (`L631`), `src/krylov.rs` (`L451-L525, L1845`), `src/model.rs` (`L4799-L4885`)
- **Required refinements:**
  - Serial `mut scratch: NllScratch` + reusable `full_buf` inside `lbfgs::minimize` and backtracking closures ONLY.
  - Keep `hessian_fg` closure `Sync` (use `rayon::map_init(|| model.new_scratch(), ...)` inside `hessian_fg`).
  - Add `DualScratch` + `Model::eval_dual_with_scratch` (and `eval_dual_with_data_and_scratch`) and use `rayon::map_init` in `krylov::exact_hessian` / `exact_hessian_full` / `fit::Metric::from_model` to eliminate ~700 MB/Hessian allocation churn on `card1`.

---

## Part C — Explicit "Do Not Do" Guardrails

1. Do **NOT** swap `hessian_fg` for `exact_hessian` in reported covariances.
2. Do **NOT** change the meaning of `FitResult::nll` (always raw), and do **NOT** wire `nll_and_grad_saturated` into L-BFGS with `ftol = 1e-15`.
3. Do **NOT** export asymmetric `lnN` as `code4`, `CMS::asympow`, or `CMS::process_normalization`.
4. Do **NOT** export `autoMCStats` as shared-γ `staterror` and claim Combine parity.
5. Do **NOT** relax the `hs3_version: "0.2"` gate to accept `"0.3"` without a full v0.3 reader/writer.
6. Do **NOT** split symmetric/asymmetric `lnN` columns on `halfdiff == 0.0`.
7. Do **NOT** add `cranelift-jit`, `cubecl`, `wgpu`, `echidna`, `faer`, `wide` (non-deterministic `exp`/`ln`), or any `unsafe` code (preserve `#![forbid(unsafe_code)]` and MSRV `1.91`).
8. Do **NOT** build a bytecode VM before `PROP-04` hoisting is measured on an observable-dependent workload.
9. Do **NOT** take an unguarded bare Cholesky Newton step from a coarse L-BFGS start.
