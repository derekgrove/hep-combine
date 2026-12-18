# 03 — Device Vectorization (SIMD/SIMT/vmap) & JIT Compilation vs. AOT Rust

**Target snapshot:** `main` @ `10b986f` (`hep-combine v2.0.1`, `#![forbid(unsafe_code)]`, MSRV `1.91`)  
**Track source:** Internal preliminary study (`vec-jit-analyst`), packaged for independent external review.

---

Independent Analysis of **Device Vectorization** & **JIT Compilation** for `hep-combine` (`v2.0.1`, `#![forbid(unsafe_code)]`, MSRV 1.91).

---

## 1. Vectorization — Untangling the Three Distinct Concepts

People in HEP/JAX discussions routinely conflate three completely different layers under "vectorization on devices":

| Layer | Hardware / Mechanism | Width & Execution Model | What Breaks It |
|---|---|---|---|
| **1. CPU SIMD** | Single CPU core executes one vector instruction across wide registers: **NEON** (Apple Silicon, 128-bit = **2× `f64`**), **AVX2** (256-bit = **4× `f64`**), **AVX-512** (512-bit = **8× `f64`**). | Lockstep arithmetic over contiguous lanes; requires **Structure-of-Arrays (SoA)** unit-stride memory and branchless/masked ops. | Indirect gather/scatter (`a[idx[i]] += ...`), branches/early returns, scalar FP reductions (`sum += x` — IEEE-754 non-associativity blocks LLVM auto-vectorization without fast-math or explicit multi-lane accumulators), and missing hardware SIMD `exp`/`ln` instructions (must use SIMD polynomial approximations). |
| **2. GPU SIMT** | Thousands of scalar ALUs grouped into **warps (32 threads, NVIDIA)** or **wavefronts (64 threads, AMD)** sharing one PC/instruction fetch. | Massive throughput via latency hiding across $10^4\text{–}10^6$ concurrent threads + high HBM bandwidth (TB/s), but ~5–20 µs kernel launch latency and host↔device PCIe overhead. | **Warp divergence** (piecewise `if/else` or differing L-BFGS line-search/bound trajectories serialize threads inside a warp), small workloads ($< 10^4$ bins/events starve SMs), and **FP64 throughput collapse** on consumer/workstation GPUs (1/32–1/64 of FP32 vs 1/2 on H100/A100/MI300X). |
| **3. Functional Batch Vectorization (`jax.vmap`)** | **Compiler transformation**, not hardware: lifts a single-instance function $f(\theta)$ into a batched kernel $f(\Theta_{B\times P})$ over $B$ toys, $M$ signal masses, or $K$ scan points without Python loops. | Prepends a static batch axis so XLA can fuse loops and lower the batch axis to CPU SIMD/threads or GPU SIMT blocks. | Works cleanly for **lockstep evaluations** (gradients at $K$ points, $B$ events, $W$ Hessian-vector tangents), but **degrades on iterative optimizers**: different toys/masses take different numbers of L-BFGS iterations, Wolfe line-search halvings, and active-set bound projections, causing idle lanes/warps unless rewritten as masked fixed-step or re-packed solvers. |

---

## 2. JIT Compilation — Mechanics, Comparisons & Why Rust AOT Differs

### What JIT Actually Does (JAX / XLA Pipeline)
1. **Tracing**: Executes Python once with abstract `ShapedArray` tracers → records a static functional IR (`jaxpr` → StableHLO/HLO).
2. **Graph Optimization**:
   - **Operator Fusion**: Collapses chains of array ops (e.g., `rate * exp(f) * rp * scale` + Poisson NLL) into a single register-resident loop, eliminating intermediate heap allocations and DRAM round-trips.
   - **Constant Folding & Algebraic Simplification**: Pre-evaluates constant subtrees, turns `x**2` → `x*x`, cancels identities.
   - **Dead-Code Elimination (DCE) & Static Buffer Layout**: Drops unused outputs and plans in-place memory reuse once.
3. **Target Codegen**: Compiles fused HLO via LLVM (CPU AVX2/AVX-512/NEON) or NVPTX/AMDGPU into specialized machine code.

### Ecosystem Comparison
- **PyTensor** (`pyhs3` / PyMC): Explicit symbolic DAG (not traced) with symbolic graph rewrites (fusion, algebraic stabilization like `log1p`, CSE) lowered to pluggable backends (**C/gcc**, **Numba**, or **JAX/XLA**).
- **Numba**: Compiles a typed Python subset (`@njit`) directly to LLVM IR → native CPU machine code via LLVM ORC/MCJIT, bypassing CPython bytecode/boxing.
- **ROOT RooFit `EvalBackend("codegen")` + Clad**: Walks the runtime C++ `RooAbsArg` DAG, emits flat C++ source code (eliminating virtual dispatch & `RooArgSet` dirty-flag indirection), runs **Clad** (Clang source-to-source AD) to emit the analytic gradient C++, and JIT-compiles both via **Cling** (Clang/LLVM). Suffers heavy cold-start latency, CVMFS/header fragility, and Combine-class gaps (`autoMCStats` / `CMSHistErrorPropagator`).

### Why Python & C++ RooFit *Desperately Need* JIT — vs AOT Rust (`hep-combine`)
- **Python (JAX/`pyhf`/`pyhs3`)** suffers $100\text{–}1000\times$ interpreter overhead and eager NumPy temporary allocations per operation; JIT is mandatory to reach compiled-loop performance.
- **C++ RooFit** *is* AOT-compiled, yet still desperately needs JIT because its model is a runtime-assembled heap graph of polymorphic C++ `RooAbsArg` objects + `TFormula` strings — AOT Clang/GCC never sees the composed model across virtual `evaluate()` calls.
- **AOT Rust (`hep-combine`)** already runs **LLVM ahead-of-time** over concrete, flat, monomorphized kernels (`YieldScalar` for `f64` and `Dual`) with zero virtual dispatch, full inlining, and **0 ms JIT cold-start latency** in a single static binary. The **only** gap where AOT LLVM cannot see the full computation is **runtime-supplied symbolic expressions** (datacard `formula`s, `RooFormulaVar`, `RooGenericPdf`, HS3 expression graphs) parsed after startup.

---

## 3. Codebase Audit of `hep-combine` (`v2.0.1`)

> **Important delta vs `research/review/02_NUMERICS_OPTIMIZATION_AND_PERFORMANCE.md` (audited on `v0.5.0`)**: Several major v0.5.0 bottlenecks are **already fixed** in `v2.0.1` (`Arc<ModelStructure>` copy-on-write, $O(M_t B_t)$ single-pass template reverse mode, unified generic `YieldScalar` for `f64` and `Dual` HVP, saturated deviance `phi_u`, `rayon` in `impacts`/`hybrid_new`/`signal_grid`/`parametric`, and `NllScratch` struct definition). Below is the exact current `v2.0.1` state.

### A. Where AOT Rust + LLVM Already Matches JIT
- **Binned likelihood core (`src/model.rs`)**: `YieldScalar` (`L619–889`) monomorphizes one shared forward/BB-lite/reverse kernel (`eval_yield_forward_into` `L3660`, `eval_bb_bins_scalar_into` `L3842`, `yield_reverse_pass_into` `L4131`) for both primal NLL+grad (`f64`) and exact forward-over-reverse HVP (`Dual`, `src/krylov.rs:108`). `Template::forward_scalar_into` (`L1531–1591`) + reverse pass (`L4264–4308`) is now $O(M_t B_t)$ with zero quadratic blowup.
- **Workspace compilation (`src/workspace/compile.rs`)**: `compile_workspace` (`L207–331`) lowers `RooWorkspaceGraph` (`src/workspace/graph.rs`) **once at load time** with constant folding (`fold_expr` `L703–780`) into `ParametricModel` + concrete `Pdf` enum variants (19 analytic PDFs in `src/pdfs/analytic.rs`), NOT a runtime `RooWorkspaceGraph` interpreter.
- **Multi-core scaling**: `rayon` is already wired across toys (`src/toys/hybrid_new.rs:1176,1207`), signal points (`src/signal_grid.rs:3985`), unbinned 512-event chunks above `PARALLEL_EVENT_THRESHOLD = 2048` (`src/parametric.rs:32–35, 2569`), impacts (`src/impacts.rs:722`), and Krylov/Hesse columns (`src/krylov.rs:465`).

### B. Data Layout (AoS vs SoA), Branchiness & LLVM Auto-Vectorization
1. **`LnNColumn` (`src/model.rs:968–979, 3677–3691, 4170–4193`)**: Stored as SoA (`cells: Vec<u32>, log_hi, log_lo, avg, halfdiff`) with regime branching hoisted *outside* the cell loop — good! **Why LLVM still cannot auto-vectorize**:
   - Forward pass (`L3680,3684,3688`) performs **indirect scatter-add** (`fwd.f_log[cell as usize] += ...`); LLVM cannot prove `col.cells` elements are unique/non-aliasing.
   - Reverse pass (`L4175–4191`) combines **indirect gather** (`rev.w_cell[cell as usize]`) with a **scalar ordered FP reduction** (`avg_w += ...`).
   - Symmetric `lnN` nuisances (~80% of LHC systematics, `halfdiff == 0`) still load and compute both `avg` and `halfdiff` when $|\theta| < 0.5$.
2. **Template vertical morphing (`src/model.rs:1548–1550, 4301–4307`)**: `Morph` is SoA (`diff`, `sum`).
   - Forward inner loop (`*hb += half_x * d_b + half_x_s * s_b`) is unit-stride, branchless, non-aliasing → **LLVM CAN auto-vectorize**.
   - Reverse inner loop (`acc += ah * (d_b + s_eff * s_b)`) is unit-stride & branchless, **but** is a scalar `f64` reduction → LLVM refuses to vectorize/reassociate across lanes without explicit multi-accumulator unrolling or SIMD (`pulp`/`wide`).
3. **Bin reduction, `exp()`, & Poisson/BB-lite (`src/model.rs:3695–3702, 3821–3837, 3872–3946`)**:
   - Cells are in datacard order (`st.cell_bin[i]` scatter-add into `nu_b[b]` and `t2_b[b]`), preventing contiguous per-bin reduction vectorization.
   - `eval_bb_bins_scalar_into` (`L3872–3946`) is a heavily branchy per-bin state machine (`bb`, `bb_frozen`, `channel_mask`, `n == 0`, `bb_pinned_zero`, `clamped_zero`, `saturated`, `u.abs() < 0.05`) with scalar `libm` `ln`/`sqrt` → **not auto-vectorizable**.
4. **Horizontal/Moment morphing (`src/morph.rs:120–191, 265–333, 727–765`)**: Inherently scalar/branchy (two-pointer CDF merge, per-edge binary search, multiple per-call `Vec` allocations).
5. **Unbinned parametric event loops (`src/parametric.rs:54–63, 2431–2493`, `src/pdfs/mod.rs:4752–4861`)**:
   - `UnbinnedDataset` IS **SoA** (`columns: Vec<Vec<f64>>`), **but** `eval_unbinned_chunk` (`L2431–2456`) and `PreparedPdf::eval_log_norm_batch` (`L4778–4859`) immediately **transpose SoA back into per-event AoS** (`x_ev[d] = col[e]`), check `event_in_fit_ranges`, and dispatch **one scalar event at a time** through `PreparedPdf::eval_scaled_and_accum_grad` (enum match + scalar `exp`/`ln` + per-event `Result` early return) → **zero LLVM SIMD vectorization across events**!
6. **Major Unwired Performance Bug (`NllScratch`)**: `NllScratch` (`src/model.rs:5022`) and `nll_and_grad_with_scratch` exist, **but zero callers outside `model.rs` use them!** Every hot optimizer loop (`src/fit.rs:1961,2286`, `src/toys/test_stats.rs:802`, `src/signal_grid.rs:631`, `src/krylov.rs:1845`) calls `model.nll_and_grad(&expand(x))`, allocating ~20+ scratch `Vec`s + cloning `full` + allocating `grad` (`L4732`) on **every single L-BFGS evaluation**, and rebuilding `fwd.cell_formulas` (`L3716–3726`) on every call!

### C. Where `hep-combine` DOES Suffer Interpreter / Tree-Walking Overhead
1. **`formula::Expr` (`src/formula.rs:36–46, 462–779`) & `eval_expr_grad_dual` (`src/model.rs:418–597`)**: Recursive heap-allocated `Box<Expr>` AST with `Expr::Call(String, Vec<Expr>)` doing runtime `match (name.as_str(), list.len())` string comparisons (`L506`), `powf(2.0)` instead of `x*x`, zero CSE across macro-expanded physics models (`src/physics_model/mod.rs:529`, `builtin.rs:2808,2878` duplicating `kappa_H2` into every channel/process `YieldExpr`), and **3 heap `Vec` allocations (`tape`, `adj`, `grad`) per `eval_grad` call** (`L742–750`).
2. **`ParamRef` & `GenericPdf` (`src/pdfs/mod.rs:779–814, 919–1197`, `src/pdfs/combinators.rs:51–105`)**: Lowered `RooFormulaVar`s and `RooGenericPdf`s (plus fallback `RooPolynomial` / analytic sums at `compile.rs:5359,7950,8424,8474`) remain recursive `ParamRef` (`Expr`, `MixedExpr`, `CompositeExpr`, `Spline1D`, `VerticalMorph`, `SumClamped`, `QuadSum`) and `Box<Expr>` ASTs walked at runtime (including inside `GenericPdf`'s 4096-point peak scan and adaptive Gauss-Kronrod quadrature at `combinators.rs:213–219`).
3. **CRITICAL Hidden Event-Loop Interpreter Trap (`src/pdfs/mod.rs:3357–3372, 4012–4033`, `src/pdfs/analytic.rs:50–67`)**: `PreparedPdf::Leaf` caches **only** normalization `(z, inv_z, ln_z, z_grad)` — it does **NOT** hoist non-observable `ParamRef`s! In a 100k-event unbinned fit where e.g. `mean = MH + dm` or `sigma = s0 * (1 + unc)` (standard in CMS $H\to\gamma\gamma$ / $H\to 4\ell$ workspaces), `Gaussian::eval_unnorm_and_grad` calls `self.mean.eval_at(x, params)` and `self.mean.accum_grad_at(...)` **100,000 times per NLL evaluation**, walking the `Box<Expr>` AST and heap-allocating `(tape, adj, grad)` inside `Expr::eval_grad` **on every single event**!

### D. Usefulness of `vmap`-Style Batched Evaluation in `hep-combine`
- **High-ROI lockstep batching (no control-flow divergence)**:
  1. **Multi-tangent HVP (`Dual4` / `Dual8` in `src/krylov.rs`)**: Evaluating 4 or 8 Hessian-vector products simultaneously shares 100% of the expensive primal work (`exp`, `ln`, `sqrt`, BB-lite solve) across 4–8 columns in SIMD registers with zero divergence.
  2. **Event-batch SIMD in unbinned `ParametricModel`**: Evaluating 4/8 events simultaneously (`x: [f64; 4]`) against one parameter vector directly on `UnbinnedDataset::columns` SoA slices (with `Pdf` dispatch and `ParamRef` evaluation hoisted outside the loop).
  3. **Fixed-point screening**: Importance-sampling weight evaluation (`hybrid_new.rs`), Bayesian quadrature grids (`bayesian.rs`), and QMC initial-point screening.
- **Low-ROI divergent batching**:
  - **Per-toy L-BFGS-B (`hybrid_new.rs`)** and **per-mass Brent/L-BFGS scans (`signal_grid.rs`)**: Independent trajectories diverge in active bounds, line-search halvings, and iteration count. `rayon` across toys/points + `Arc<ModelStructure>` + `SharedBackgroundCache` (which *algorithmically* eliminates redundant $H_{\theta\theta}$ factorizations across masses, beating brute-force `vmap`!) + wiring `NllScratch` is far cleaner and faster on CPUs.

---

## 4. Verdict & Safe-Rust Recommendations (`#![forbid(unsafe_code)]`, MSRV 1.91)

| Sub-Capability | Classification | Safe-Rust (`#![forbid(unsafe_code)]`) Path & Rationale |
|---|---|---|
| **Wire `NllScratch` + hoist non-obs `ParamRef` in `PreparedPdf`** | **High-Value (Immediate Prerequisite)** | 100% pure safe Rust, zero new deps. Eliminates 20+ `Vec` allocs/eval in `fit.rs`/`test_stats.rs`/`signal_grid.rs`, stops rebuilding `cell_formulas`, and eliminates $O(N_{\text{ev}})$ repeated `Expr::eval_grad` AST walks + allocs inside unbinned fits. |
| **Flat CSE SSA Bytecode VM (`CompiledExprBank`, `REV-NUM-08`) for `formula::Expr` / `ParamRef` / `GenericPdf` / HS3** | **High-Value** | 100% `#![forbid(unsafe_code)]`, <1 ms compile time, zero W^X issues. Replaces `Box<Expr>` + runtime `String` matching + per-call `Vec` tapes with contiguous L1-resident `Vec<Op>`, global CSE (evaluates `kappa_H2` once instead of 40×), `Square`/`Cube`/`PowI` ops, and supports `f64`, `Dual`, and 4-wide SIMD event batches on one IR. |
| **Targeted CPU SIMD + SoA (`pulp` / `wide` + SoA refactors)** | **High-Value (Targeted)** | Both **`pulp`** (runtime AVX2/AVX-512/NEON dispatch; powers `faer`) and **`wide`** (compile-time fixed-width SIMD, MSRV `1.90`) expose **100% safe APIs** compatible with `#![forbid(unsafe_code)]` on stable MSRV 1.91 (unlike nightly-only `std::simd`). Target: (1) **Unbinned event blocks** (4–8 events/step directly over `UnbinnedDataset::columns`), (2) **Binned SoA**: bin-grouped cells (`bin_cell_ranges`), signature-grouped `lnN`, explicit 4-lane accumulators / `pulp` dot-products for template morph reverse pass & L-BFGS `dot`/`axpy`, (3) `faer` (`pulp`-backed SIMD Cholesky/LDLT). *(Caveat: `wide`'s `exp`/`ln` are non-deterministic approximations with ULP drift across targets, and neither crate gives bit-exact 53-bit `f64x4` `exp`/`ln` across all targets — reject `wide` `exp`/`ln` wherever bit-reproducibility is required.)* |
| **Lockstep `vmap` Batching (Multi-tangent `Dual4`/`Dual8` HVP, Unbinned Event Blocks, Grid/IS Eval)** | **High-Value (Targeted)** | Clean 2–4× speedup with zero divergence; shares primal `exp`/`ln`/BB-lite work across 4–8 Hessian columns or events. |
| **Cross-Toy / Cross-Mass `vmap` Inside Optimizers (`HybridNew`, `signal_grid`)** | **Situational / Low-ROI** | L-BFGS-B line searches & active bounds diverge across toys/masses. Keep `rayon` + `Arc<ModelStructure>` + `SharedBackgroundCache` + wired `NllScratch`. |
| **JIT Compilation for Fixed Binned Models (`Model`)** | **Not Needed** | AOT Rust + LLVM monomorphization already produces XLA-grade native loops with 0 ms cold start; remaining overhead is data layout & unwired scratch buffers, not lack of JIT. |
| **Cranelift JIT (`cranelift-jit`) for `RooFormulaVar` / `GenericPdf` / Runtime Graphs** | **Incompatible with `#![forbid(unsafe_code)]` & MSRV `1.91` (and Overkill)** | `cranelift-jit 0.138` requires MSRV `1.97` (> `1.91`) and directly requires `unsafe` (`W^X` executable page allocation + `transmute` to `extern "C" fn` + lifetime UB hazards), cannot live inside a `#![forbid(unsafe_code)]` crate (would force a separate unsafe sub-crate, ~10–15 MB binary bloat, and macOS `MAP_JIT` / hardened-runtime portability friction). A safe-Rust block-SIMD SSA bytecode VM captures ~80–90% of the gain cleanly; only an extreme $10^7$-event unbinned fit with a 200-op `RooGenericPdf` would ever notice the remaining ~1.5–2× gap. |
