# External Expert Review Prompt — Copy & Paste to Independent Reviewer

> Copy everything below the line and send it to an independent expert reviewer agent that has read/command access to `/Users/derekgrove/Software/crates/hep-combine`.

---

You are acting as an **independent, skeptical senior expert reviewer** with deep domain mastery in:
1. **LHC/CMS statistical inference & tooling** (CMS Combine, RooFit/Minuit2, `RooFit` `codegen`/Clad, `RABBIT`, `evermore`, `everwillow`, `pyhf`, `zfit`, HS3 `v0.2`/`v0.3`, and `scipp-atlas/pyhs3` with PyTensor/JAX), and
2. **High-performance numerical Rust, automatic differentiation, SIMD/JIT, and GPU/multi-GPU computing** (CUDA/ROCm/Metal/wgpu/CubeCL, FP64 numerical stability, active-set optimization, sparse/matrix-free linear algebra).

### Your Mission
An internal research team just completed a preliminary study for **`hep-combine`** (`main` @ `10b986f`, `v2.0.1`, pure safe Rust `#![forbid(unsafe_code)]`, MSRV `1.91`) investigating:
- **Automatic Differentiation (AD)**
- **GPU & Multi-GPU Support**
- **Device Vectorization (CPU SIMD, GPU SIMT, `vmap`) & JIT Compilation**
- **The CMS Combine / JAX movement**
- **The HS3 standard and `https://github.com/scipp-atlas/pyhs3`**

Their full packaged dossier is inside this repository at `research/ad_gpu_jax_pyhs3/`:
- `research/ad_gpu_jax_pyhs3/00_STUDY_SYNTHESIS.md`
- `research/ad_gpu_jax_pyhs3/01_AD_CODEBASE_AUDIT.md`
- `research/ad_gpu_jax_pyhs3/02_GPU_MULTIGPU_FEASIBILITY.md`
- `research/ad_gpu_jax_pyhs3/03_VECTORIZATION_AND_JIT.md`
- `research/ad_gpu_jax_pyhs3/04_CMS_COMBINE_AND_JAX_ECOSYSTEM.md`
- `research/ad_gpu_jax_pyhs3/05_HS3_AND_PYHS3_INTEROP.md`

### Ground Rules
1. **Be genuinely independent and adversarial where warranted.** Do NOT rubber-stamp the internal study. Verify codebase claims directly by reading `src/` and `tests/` (and running targeted benchmarks/profiles or `cargo test` if helpful), and verify external ecosystem claims (`pyhs3`, `evermore`, `RABBIT`, RooFit `codegen`/Clad, Rust GPU/AD/SIMD crates) using your own knowledge and/or web/tool checks if available.
2. **Do NOT edit or commit tracked repository files.** Keep the git working tree clean. Any code proposals should be presented as clean, reviewable design & patch sketches inside your final report (the original team will review your code suggestions before anything is implemented).
3. **Tag your evidence clearly** on every finding or correction:
   - `[RUN]` — directly measured, profiled, or executed against `10b986f`
   - `[READ]` — verified by inspecting exact source lines in `src/` / `tests/`
   - `[EXT]` — verified against external docs/repos/specs (`pyhs3`, HS3, Combine, crates)
   - `[EST]` — engineering estimate / judgment call

---

### Specific Questions the Internal Team Wants You to Challenge & Answer

Please read the full dossier in `research/ad_gpu_jax_pyhs3/`, do your own pass over `src/` and `tests/`, and directly answer these 6 questions:

#### Q1. Challenge the "No Native GPU in Core / Defer Separate GPU Crate" Conclusion
- Audit `02_GPU_MULTIGPU_FEASIBILITY.md`. Are our FP64 hardware claims, kernel-launch/sync floors, and CPU-vs-GPU crossover thresholds ($\gtrsim 5\times 10^5\text{–}10^6$ nnz binned; $\gtrsim 3\times 10^4\text{–}3\times 10^5$ unbinned events; $B \gtrsim 10^3\text{–}10^4$ lockstep toys) realistic, too conservative, or too optimistic?
- Did we overlook any realistic HEP/CMS workload where a native GPU backend (e.g., an optional `hep-combine-gpu` workspace crate via `cudarc` or `cubecl`, or a GPU-resident batched solver for `HybridNew`/GoF/`FeldmanCousins` toys or large unbinned $H\to\gamma\gamma$ / $H\to 4\ell$ fits) wins much earlier or is cleaner to maintain than we claimed?
- Conversely, if you agree that HS3 → `pyhs3`/JAX offload is the right GPU path for `hep-combine`, identify any **hard cases that HS3 → `pyhs3`/JAX CANNOT offload** (e.g., `RooMultiPdf`, analytic BB-lite, custom `CMSHistSum`, `HybridNew` test-stat workflows) and say whether any of those justify targeted GPU work in Rust.

#### Q2. Audit Our Derivative & Residual FD Inventory — AND Check for Subtle Semantic Hazards
- Audit `01_AD_CODEBASE_AUDIT.md` against `src/`. Did we miss any finite-difference sites, stale docstrings, or derivative edge cases (e.g., in `src/morph.rs`, `src/pdfs/fft_conv.rs`, `src/exotic_pdfs.rs`, `src/discrete.rs`, `src/krylov.rs` BB-lite Schur complement, or `src/differentiable.rs`)?
- **Hazard check #1 (`exact_hessian` vs. `hessian_fg` in `src/fit.rs`):** If we replace `hessian_fg` in `fit_with` / `hesse_typed` with `krylov::exact_hessian`, are there non-smooth points (BB-lite zero-count pinning kinks, `1e-9` template clamping, `abs`/`min`/`max` in `formula::Expr`, active bounds) where exact local 2nd derivatives behave worse or diverge from Combine's Hesse compared to `hessian_fg`? What fallback/guard contract is safest?
- **Hazard check #2 (`nll_and_grad_saturated` in `src/fit.rs` / `src/krylov.rs`):** If we optimize the shifted/saturated deviance internally for FP64 precision, what downstream callers in `hep-combine` rely on `FitResult::nll` being the **raw unshifted NLL** (e.g., comparing NLLs across different `DataOverlay` toys, `saturated` GoF, `HybridNew`, `RooMultiPdf` AIC/PVAL, snapshots, or ROOT output)? How should raw vs. saturated NLL be plumbed so nothing silently breaks?
- **Hazard check #3 (Wiring `NllScratch` & Hoisting `ParamRef`s):** Check `src/model.rs`, `src/fit.rs`, `src/toys/test_stats.rs`, `src/signal_grid.rs`, `src/krylov.rs`, and `src/pdfs/mod.rs` (`PreparedPdf::Leaf`). For hoisting non-observable `ParamRef`s out of unbinned event loops, which `ParamRef` variants (`MixedExpr`, observable-dependent `Spline1D`, conditional PDFs, `CompositeExpr`, etc.) could break if hoisted naively? What exact predicate guarantees soundness?

#### Q3. Reality-Check Vectorization, Bytecode VM (`CompiledExprBank`), SIMD (`pulp`/`wide`), and `faer`
- Audit `03_VECTORIZATION_AND_JIT.md`. If you can run a quick release-mode profile/benchmark (or inspect the hot loops closely) on representative cards (`examples/scale_500bin/card.txt`, unbinned/parametric fixtures, physics models with `YieldScale::Expr`), how much wall time is *actually* spent in:
  1. `NllScratch` allocations & `cell_formulas` rebuilds,
  2. `formula::Expr` AST walking,
  3. unbinned `ParamRef` re-evaluation & SoA→AoS transposition,
  4. `lnN` / morphing / BB-lite loops, and
  5. `nalgebra` dense Hessian / Cholesky?
- Do you agree that a pure-safe-Rust **flat CSE SSA bytecode VM** beats Cranelift JIT here, and that `Dual4`/`Dual8` multi-tangent HVP + 4-event unbinned SIMD blocks + `faer` are the best SIMD investments? Flag any dependency, MSRV `1.91`, `#![forbid(unsafe_code)]`, or **cross-platform bit-reproducibility** traps (e.g., FMA contraction, SIMD `exp`/`ln` ULP drift, `faer` unsafe internals vs. `hep-combine`'s crate-level `forbid`).

#### Q4. Fact-Check Our CMS Ecosystem & `scipp-atlas/pyhs3` Claims
- Audit `04_CMS_COMBINE_AND_JAX_ECOSYSTEM.md` and `05_HS3_AND_PYHS3_INTEROP.md`. Flag any claim about CMS Combine `v11`, RooFit `codegen`/Clad, `WMass/rabbit`, `evermore`, `everwillow`, `zfit v2`, HS3 `v0.2`/`v0.3`, or `scipp-atlas/pyhs3` that is factually inaccurate, outdated, overstated, or missing important context.

#### Q5. Stress-Test the `src/hs3.rs` & `hs3_io.rs` ↔ `pyhs3` Interop Gap List
- Inspect `src/hs3.rs`, `src/workspace/declarative/hs3_io.rs`, `src/workspace/declarative/schema.rs`, and `tests/wave3a_arch_schema.rs` directly.
- Are our 10 documented gaps (P0/P1/P2 in `05_HS3_AND_PYHS3_INTEROP.md` §3) accurate and complete, or did we miss critical schema mismatches with `pyhs3` / HS3 `v0.2` (e.g., `histfactory_dist` `axes`/`edges` format, `data` binned/unbinned schema, `domains`/`parameter_points` formatting, `exponential_dist` sign handling, `likelihoods` `aux_distributions` wiring)?
- **Key design question:** How should `hep-combine` handle **CMS asymmetric `lnN` (`AsymPow` smoothstep in $|\theta| < 0.5$)** and **analytic BB-lite (`autoMCStats`)** when exporting HS3 `v0.2` so that:
  1. `scipp-atlas/pyhs3` accepts the exported file cleanly and produces faithful physics, **AND**
  2. `hep-combine` self-round-trips retain `< 1e-11` Combine parity without polluting normative HS3 objects with inline `combine_*` fields?
  Should strict HS3 `v0.2` (moving custom metadata strictly to `misc.hep_combine`) be the **default** export format or behind a `--strict-hs3` / dialect flag?

#### Q6. Propose Concrete, Reviewable Code Suggestions
- Based on your independent pass over `src/` and our dossier, propose the **top 4–8 highest-ROI, cleanest code improvements** for `hep-combine` (keeping `#![forbid(unsafe_code)]`, MSRV `1.91`, zero-ROOT static binary, and Combine numerical parity intact).
- For each proposed improvement, provide concrete, reviewable code suggestions: target file(s) & line ranges, proposed data structures / function signatures / key diff sketches, edge-case & invariant guards, expected speedup or capability gain, and exact unit/integration/oracle tests to validate it.

---

### Required Output Format (Print This Report at the End So It Can Be Copy-Pasted Back)

End your response with a **single self-contained markdown report** between `=== BEGIN EXTERNAL REVIEW REPORT ===` and `=== END EXTERNAL REVIEW REPORT ===` using this exact structure:

```markdown
=== BEGIN EXTERNAL REVIEW REPORT ===
# External Expert Review: AD, GPU/Multi-GPU, Vectorization, JIT, JAX & pyhs3 Study (`hep-combine` @ `10b986f`)

## 1. Executive Verdict & Agreement Matrix
(Table auditing each of the 6 core verdicts in `00_STUDY_SYNTHESIS.md`: Confirm / Partially Disagree / Disagree / Needs Evidence, with 1–2 sentence rationale + evidence tags `[RUN]/[READ]/[EXT]/[EST]`.)

## 2. Factual Corrections, Blind Spots & Overstatements Found in the Dossier
(Numbered list referencing exact dossier file/section and exact `src/` lines or external facts. Explicitly say "None found" for any area that checked out cleanly.)

## 3. Direct Answers to Questions Q1–Q5
### Q1 (GPU & Multi-GPU Crossover / Architecture)
### Q2 (AD / Residual FD Sites & Semantic Hazards #1–#3)
### Q3 (Measured Hotspots / Bytecode VM vs. JIT / SIMD & `faer` Tradeoffs)
### Q4 (CMS / JAX / `pyhs3` Ecosystem Fact-Check)
### Q5 (HS3 `v0.2` ↔ `pyhs3` Gaps & `AsymPow`/BB-lite/Strict-Export Design)

## 4. Concrete Code Suggestions (Ranked by ROI & Safety)
(For each proposal `PROP-01`, `PROP-02`, ...:
- **Priority / Effort / Risk**
- **Target files & line ranges**
- **Exact design & code / diff sketch**
- **Edge cases & semantic invariants to preserve**
- **Verification & benchmark test plan**)

## 5. Recommended Implementation Sequence & Explicit "Do Not Do" List
(Concise phased order for the maintainers to review and execute, plus anything you specifically advise against implementing.)
=== END EXTERNAL REVIEW REPORT ===
```
