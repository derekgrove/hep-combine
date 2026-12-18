# 00 — Preliminary Study Synthesis: AD, GPU/Multi-GPU, Vectorization, JIT, JAX & `pyhs3` for `hep-combine`

**Target snapshot:** `main` @ `10b986f` (`hep-combine v2.0.1`, pure safe Rust `#![forbid(unsafe_code)]`, MSRV `1.91`)  
**Dossier contents (this directory):**
- `00_STUDY_SYNTHESIS.md` — Executive synthesis, master verdicts, and prioritized roadmap (this file)
- `01_AD_CODEBASE_AUDIT.md` — First-principles AD primer, complete derivative & FD audit of `hep-combine`, 2025–2026 Rust AD landscape
- `02_GPU_MULTIGPU_FEASIBILITY.md` — First-principles GPU/multi-GPU mechanics, FP64 precision cliff, quantitative crossover analysis, 2025–2026 Rust GPU crate audit
- `03_VECTORIZATION_AND_JIT.md` — CPU SIMD vs. GPU SIMT vs. `vmap` batching, JIT vs. AOT Rust, hidden `v2.0.1` hot-loop bottlenecks
- `04_CMS_COMBINE_AND_JAX_ECOSYSTEM.md` — State of "the future of Combine in CMS" (2024–2026): Combine `v11`, RooFit `codegen`/Clad, `RABBIT`, `evermore`, `everwillow`, `zfit v2`, `pyhf`, `relaxed`/`neos`
- `05_HS3_AND_PYHS3_INTEROP.md` — HS3 `v0.2`/`v0.3` status, `scipp-atlas/pyhs3` architecture (Pydantic + PyTensor → C/Numba/JAX), audit of `src/hs3.rs` + `src/workspace/declarative/hs3_io.rs` with 10 concrete interop gaps
- `EXTERNAL_REVIEW_PROMPT.md` — Prompt and structured report template for independent external expert review

---

## Executive Takeaway

The CMS/HEP movement toward JAX is solving very real bottlenecks in **legacy C++ RooFit/Combine** ($O(N)$ finite-difference gradients, virtual-dispatch `RooAbsArg` AST traversal, CMSSW packaging friction, and coupling neural networks to profile likelihoods). Auditing `hep-combine v2.0.1` (`10b986f`) shows that **pure safe Rust has already solved roughly half of those problems natively** — with exact analytic/reverse-mode gradients everywhere, matrix-free forward-over-reverse `Dual` HVPs (`src/krylov.rs`), exact implicit adjoint differentiation (`src/differentiable.rs`), `rayon` parallelism, and **0 ms JIT overhead**.

Rather than breaking `#![forbid(unsafe_code)]` to maintain a custom native GPU backend (which fails FP64 on Apple Silicon Metal / WebGPU, loses to CPU on 95% of R&D fits, introduces dual-engine maintenance across 42 PDFs + Combine quirks, and breaks bit-reproducibility), our preliminary conclusion is that the highest-leverage path is:
1. **Surgical pure-safe-Rust CPU upgrades** inside `hep-combine` (wiring already-written `NllScratch`, `nll_and_grad_saturated`, `exact_hessian`/`eval_dual`/`sparse_yield_jacobian`, hoisting non-observable `ParamRef`s out of unbinned event loops, flat CSE bytecode DAG VM, targeted safe SIMD/`faer`).
2. **Tightening `hep-combine`'s existing HS3 `v0.2` codec for seamless bidirectional interoperability with `scipp-atlas/pyhs3`** (which compiles HS3 via PyTensor directly to C, Numba, and **JAX/XLA/GPU**) — positioning `hep-combine` as the missing zero-ROOT CMS datacard/`.root` → HS3 compiler while owning instant zero-JIT native CPU R&D.

---

## 1. Master Verdict Matrix (Every Technology Evaluated Independently)

| Technology | What It Solves in CMS / JAX | Current State in `hep-combine v2.0.1` | Preliminary Verdict | Proposed Action |
|---|---|---|---|---|
| **Automatic Differentiation (AD)** | Replaces Combine/Minuit2's $O(N)$ FD gradients with $O(1)$ exact gradients + exact HVPs | Already solved natively across binned `Model` (`YieldScalar`, `Dual` HVP in `src/krylov.rs`), all 34 parametric PDFs (41 `PdfKind`s), `src/formula.rs` (`TapeOp`/`DualTapeOp`), and `src/differentiable.rs` | **External AD Not Needed / Incompatible** (nightly `std::autodiff` breaks MSRV 1.91); **Internal Cleanup High-Value** | Wire existing `exact_hessian`/`eval_dual`/`sparse_yield_jacobian` into 6–7 residual binned-`Model` FD sites; upgrade `formula.rs` to a flat CSE bytecode DAG tape. |
| **Single-GPU Support** | Accelerates $10^5$–$10^7$-event unbinned fits, mega-binned combinations ($>10^5$–$10^6$ nnz), and large lockstep ensembles | CPU-only (`rayon`); `examples/scale_500bin` (500 bins, 545 eff. params) fits in **42.2 ms** on Apple Silicon CPU (`nll` 58.8 µs, `nll_and_grad` 139.7 µs) | **Not Useful for 95% of R&D Fits**; **Incompatible** with `#![forbid(unsafe_code)]` + Apple Metal/WebGPU/T4/L4/RTX FP64 cliffs | Reject `wgpu` in core; defer separate `hep-combine-gpu` (`cudarc`/`cubecl`); offload GPU runs via HS3 `v0.2` → `pyhs3`/JAX. Do pure-CPU `rayon`+`faer` upgrades first. |
| **Multi-GPU Support** | Shards $10^5$+ toys (`shard_map`) or VRAM-exceeding mega-fits across datacenter GPUs | CPU `rayon` + Condor/Slurm `batch-script` | **Not Needed in `hep-combine`** (model-parallel `AllReduce` hurts binned fits; data-parallel toys already scale linearly via `rayon`/Condor) | Delegate datacenter multi-GPU campaigns to JAX (`pyhs3`/`evermore`/`everwillow`) via HS3 export. |
| **Vectorization (CPU SIMD / GPU SIMT / `vmap`)** | Hardware parallel lanes (SIMD/SIMT) or compiler batch lifting (`vmap`) | `rayon` across tasks; partial LLVM auto-vectorization; unbinned SoA immediately transposes to AoS per event | **CPU SIMD + Lockstep Batching: High Value**; **Optimizer-Level `vmap`: Low ROI** (L-BFGS-B trajectories diverge) | Wire `NllScratch`, hoist non-obs `ParamRef`, add safe SIMD (`pulp`/`wide`) for unbinned event blocks & binned SoA, and `Dual4`/`Dual8` multi-tangent HVPs. |
| **JIT Compilation** | Eliminates Python interpreter & RooFit virtual-dispatch overhead via XLA/Cling | **AOT Rust + LLVM** already compiles fixed binned/PDF kernels with **0 ms cold start**; runtime `formula::Expr` still walks ASTs | **Not Needed for Binned Models**; **Cranelift JIT Incompatible** with `#![forbid(unsafe_code)]` (W^X/`unsafe`) | Replace `Box<Expr>` AST tree-walking with a pure-safe-Rust **flat CSE SSA bytecode VM** (`<1 ms` compile, ~80–90% of JIT speed, zero `unsafe`). |
| **HS3 Standard & `scipp-atlas/pyhs3`** | Backend-neutral JSON model exchange; `pyhs3` compiles HS3 via PyTensor to C, Numba, and **JAX/GPU** | Extensive bidirectional HS3 `v0.2` codecs already in `src/hs3.rs` + `src/workspace/declarative/hs3_io.rs` (live-tested vs. ROOT 6.34) — ahead of official Combine `v11` | **Highest-Leverage Strategic Bridge** | Close 10 documented P0/P1/P2 schema gaps (`@0`→named vars, strict `misc` hygiene, `code4`/`CMS::` types, non-generic `functions`, optional `analyses`), expose `export_hs3` in `src/api.rs`, add live `pyhs3` round-trip tests. |

---

## 2. Key Codebase Findings Highlighted for Verification

1. **Zero first-derivative FD sites; 6–7 residual binned-`Model` 2nd-order/Jacobian FD sites have exact in-house replacements ready** (`src/fit.rs:1804,2458,2589`, `src/bayesian.rs:588,1277`, `src/unfolding.rs:800`, `src/fast_scan.rs:463`, `src/ccc.rs:854`, `src/simplified.rs:3894`). `src/robust_hesse.rs:377` MUST remain macroscopic FD for Combine parity.
2. **Unwired `NllScratch`** (`src/model.rs:3544,5022`): `nll_and_grad_with_scratch` has **zero callers outside `src/model.rs`**; hot optimizer loops in `src/fit.rs`, `src/toys/test_stats.rs`, `src/signal_grid.rs`, and `src/krylov.rs` allocate ~20+ scratch `Vec`s and rebuild `fwd.cell_formulas` per evaluation.
3. **Unwired `nll_and_grad_saturated`** (`src/model.rs:3567`): cancellation-free Poisson deviance is implemented but unused in `src/fit.rs` and `src/krylov.rs` (only `src/differentiable.rs:316-317` calls `nll_saturated`).
4. **Hidden unbinned event-loop interpreter trap** (`src/pdfs/mod.rs:3357-3372`, `src/pdfs/analytic.rs:50-67`): `PreparedPdf::Leaf` caches normalization `(z, ln_z, z_grad)` but does not hoist non-observable `ParamRef` expressions, re-walking `Box<Expr>` ASTs and heap-allocating `Expr::eval_grad` tapes on every single event; `eval_unbinned_chunk` (`src/parametric.rs:2431-2456`) also transposes SoA `UnbinnedDataset::columns` back to per-event AoS.
5. **No internal `rayon` inside single binned eval** (`src/model.rs`), and dense $O(N^3)$ solves use unblocked `nalgebra` without `faer` SIMD/sparse LDLT or graph-colored sparse HVP Hessian assembly.
6. **10 concrete HS3 `v0.2` serialization gaps blocking `scipp-atlas/pyhs3` round-trip** (`05_HS3_AND_PYHS3_INTEROP.md` §3): `@0` positional formula export vs. SymPy named vars, `"interpolation": "AsymPow"` & per-bin arrays, inline `combine_*` keys outside `misc`, `sigma_down`/`sigma_up` vs. `sigma_l`/`sigma_r`, `functions` assuming `generic_function`, `LogNormal` marked `Unsupported`, mandatory `analyses`, `CMS::` & `crystalball_doublesided_dist` type naming, strict `0.2` version gate, and Poisson `staterror` constraint fidelity.

---

## 3. Proposed Three-Tier Roadmap (Subject to External Review)

- **Tier 1 (Immediate, High-ROI Pure Safe Rust):**
  1. Wire `NllScratch` into hot optimizer loops; evaluate wiring `nll_and_grad_saturated` internally (preserving external raw-NLL contracts); hoist non-observable `ParamRef`s in `PreparedPdf`; evaluate switching the 6–7 residual binned-`Model` FD sites to `exact_hessian`/`eval_dual`/`sparse_yield_jacobian`.
  2. Close P0/P1 HS3 `v0.2` gaps for `scipp-atlas/pyhs3` interoperability, expose `export_hs3` in `src/api.rs`, and add live `pyhs3` (CVM & JAX) round-trip integration tests.
- **Tier 2 (Pure Safe Rust CPU Scaling):**
  3. Flat CSE SSA bytecode VM (`CompiledExprBank`) for `formula::Expr`/`ParamRef`/`GenericPdf`/HS3 (`f64`, `Dual`, 4-wide SIMD).
  4. Safe SIMD (`pulp`/`wide`) for unbinned event blocks & binned SoA, `Dual4`/`Dual8` multi-tangent HVPs, internal `rayon` above ~100k nnz in `src/model.rs`, and graph-colored sparse HVP Hessians + `faer` LDLT.
- **Tier 3 (Defer / Reject):**
  - Reject `wgpu` in core, nightly `std::autodiff`, `cranelift-jit`, and external tape-AD crates.
  - Defer any separate `hep-combine-gpu` crate unless concrete $\ge 5\times 10^5$-event unbinned workloads forbid HS3 → `pyhs3`/JAX offload.
