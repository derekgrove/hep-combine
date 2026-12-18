# 02 — GPU & Multi-GPU Feasibility Study for hep-combine

**Target snapshot:** `main` @ `10b986f` (`hep-combine v2.0.1`, `#![forbid(unsafe_code)]`, MSRV `1.91`)  
**Track source:** Internal preliminary study (`gpu-architect`), packaged for independent external review.

---

GPU & Multi-GPU Deep-Dive Report for `hep-combine` (`v2.0.1`, `#![forbid(unsafe_code)]`, MSRV 1.91)

---

### 1. First-Principles GPU & Multi-GPU Primer for HEP Statistical Inference

**Why GPUs are fast — and when they aren't:**
- **Throughput (SIMT) vs. Latency (CPU):** GPUs pack thousands of in-order threads executed in lockstep **warps (32, NVIDIA)** / **wavefronts (64, AMD)** / **SIMD-groups (32, Apple)** to hide memory latency by switching warps, backed by **2–8 TB/s HBM** (vs. 0.1–0.5 TB/s CPU DDR5/unified RAM). CPUs win serial latency by 3–10× via high clocks, out-of-order execution, branch prediction, and deep L1/L2/L3 caches.
- **Roofline split in HEP:**
  - *Binned likelihoods* (`lnN` gathers, template morphing, BB-lite, Poisson reductions) have low arithmetic intensity (~0.5–4 FLOP/byte) → **memory-bandwidth-bound** once working sets exceed CPU L3 cache (~30–100 MB), **latency/cache-bound** below it.
  - *Unbinned EML PDFs* (Voigtian/Faddeeva, DoubleCrystalBall, Landau, multi-component mixtures) do ~50–500 FLOPs/event → **compute-bound** and embarrassingly parallel across events.
- **Fixed overheads that kill small fits:**
  - Kernel launch latency: **~5–20 µs** per kernel (CUDA/HIP/Metal/wgpu); host-device sync to read back scalar `(nll, grad)` to a CPU optimizer: **~15–50 µs** per evaluation.
  - **PCIe vs. Apple Silicon unified memory:** PCIe Gen4/5 x16 (~25–50 GB/s, ~5–15 µs latency) forces host↔device transfers on every step unless the optimizer stays device-resident (CUDA graphs / XLA `while_loop`). Apple Silicon unified memory eliminates PCIe copies, *but* still pays ~30–100 µs Metal command-buffer submission + sync latency **and lacks hardware FP64**.
- **Branch divergence:** Divergent `if/else` paths inside a warp serialize both branches. In `hep-combine`, per-column `lnN` regime checks (`|theta| < 0.5`) are uniform across cells (low divergence), whereas BB-lite zero-count pinning (`src/model.rs:3872-3900`), `1e-9` template cropping, CrystalBall core-vs-tail per event, and **especially per-toy L-BFGS-B iteration counts / active-set bound hits** cause heavy warp divergence.

**Single-GPU vs. Multi-GPU (strictly distinct regimes):**
| Pattern | Mapping | Comm / Sync Overhead | When It Scales |
|---|---|---|---|
| **Single-GPU (fine-grained)** | Parallelize 1 huge NLL/grad/HVP across bins/cells or $10^5$–$10^7$ events, or batch $B$ toys on 1 GPU | Kernel launch + host sync (~20–80 µs/iter) | Single eval $\gtrsim 1$–$3$ ms on CPU, or batch $B \ge 10^3$ |
| **Multi-GPU Data-Parallel** | Replicate small `ModelStructure` (KB–tens of MB) on $G$ GPUs; shard toys (`HybridNew`/GoF), `signal-grid` mass points, 2D grids, or MCMC chains | **O(1)** at job start/end (identical to `rayon` / HTCondor) | Linear to $G$ GPUs whenever total tasks $\gg G \times B_{\text{sat}}$ |
| **Multi-GPU Model/Event-Parallel** | Shard 1 likelihood (channels/bins or $10^7+$ events) across $G$ GPUs; NCCL/RCCL `AllReduce` of `(nll, grad)` or `hvp` **every iteration** | **5–15 µs** (NVLink) / **20–100 µs** (PCIe/IB) *per eval* | **Almost never for binned HEP** (even CMS W-mass ~3k bins / 4k nuisances fits on 1 GPU); only when 1 eval takes $\gtrsim 5$–$10$ ms on 1 GPU (e.g., $\ge 10^7$ complex unbinned events or VRAM-exceeding $>10^5$-bin combinations) |

---

### 2. The FP64 Precision Cliff (Critical for HEP Likelihoods)

**Why naive FP32 breaks HEP minimization (grounded in `hep-combine`):**
- Even the modest 500-bin benchmark (`examples/scale_500bin/card.txt`) has raw `NLL = -190,360.639134` (`README.md:158`). High-stats LHC cards ($N_{\text{events}} \sim 10^7\text{–}10^{10}$) reach `NLL ~ -1e7` to `-1e10` (`research/review/02_NUMERICS_OPTIMIZATION_AND_PERFORMANCE.md` `REV-NUM-01`).
- `hep-combine`'s optimizers explicitly require IEEE-754 `f64` (~53 bits, $\epsilon_{\text{f64}} = 2.22\times 10^{-16}$): `fit_with` default `EDM < 1e-6` (`src/fit.rs:2217`), `lbfgs` `gtol = 1e-9` / `ftol = 1e-15` (`src/lbfgs.rs:43-44`), preconditioned EDM floor `1e-12.max(4 * f64::EPSILON * |f|)` (`src/lbfgs.rs:404, 614`; `src/fit.rs:2610`), and Cholesky pivot floors `1e-8`–`1e-12` (`src/lbfgs.rs:310`; `src/krylov.rs:612`; `src/fit.rs:2470`).
- In IEEE-754 `f32` (24-bit mantissa, $\epsilon_{\text{f32}} = 1.19\times 10^{-7}$):
  - At `NLL = -1.9e5` (`scale_500bin`), **1 ULP = `0.0156`** → $\Delta\mathrm{NLL} \sim 10^{-4}\text{–}10^{-2}$ is quantized to zero; Strong-Wolfe line search (`src/lbfgs.rs:69-70`) sees staircase noise and aborts (`ABNORMAL: LINE SEARCH FAILED`).
  - At `NLL = 1e7`, **1 ULP = `1.0`** → even a $1\sigma$ interval ($\Delta\mathrm{NLL} = 0.5$) is destroyed.
  - Ill-conditioned Hessians ($\kappa(H) \sim 10^6\text{–}10^{10}$ in unfolding, multi-scale `transfer`/ABCD, correlated shapes) lose all 7 `f32` digits ($\kappa \cdot \epsilon_{\text{f32}} \gtrsim 1$) and fail SPD Cholesky.
  - `f32` exponent range underflows `exp(-90)` to `0.0` (vs. `exp(-709)` in `f64`), breaking steep Gaussian/tail log-likelihoods and `lnN` trial steps.
- *Codebase note:* `Model::nll_saturated` / `nll_and_grad_saturated` (`phi_u` cancellation-free deviance) is implemented in `src/model.rs:950, 3556`, **but `src/fit.rs` and `src/krylov.rs` still call raw `model.nll_and_grad()`** (only `src/differentiable.rs:316-317` uses `nll_saturated`). Wiring saturated deviance into `fit`/`krylov` is a free CPU precision win.

**Hardware FP64 Landscape (2025–2026):**
| Platform / GPU | FP64 : FP32 Ratio | Peak FP64 (Vector / Matrix) | Memory BW | Viability for HEP FP64 |
|---|---:|---:|---:|---|
| **Apple Silicon Metal (M1–M5)** | **0 : 1 (none)** | **0** (no HW FP64 in MSL) | 0.12–0.55 TB/s | **No** (emulation only) |
| **WebGPU / WGSL (W3C std)** | **None** | **0** (`gpuweb #2805` excluded) | N/A | **No** (`wgpu` `SHADER_F64` is Vulkan-only) |
| **NVIDIA GeForce RTX 4090 / 5090** | **1 : 64** | ~1.3 / ~1.64 TFLOPS | 1.0 / 1.79 TB/s | **Poor** (~1–2× a fast CPU; bandwidth helps only huge BW-bound ops) |
| **CERN Inference GPUs: T4 / L4 / L40S** | **1 : 32 to 1 : 64** | ~0.25 / ~0.5 / ~1.4 TFLOPS | 0.3–0.86 TB/s | **Trap!** Common on CERN lxplus/HTCondor; slower than 16–32 core CPU in FP64 |
| **NVIDIA V100 / A100 (SXM)** | **1 : 2** | 7.8 / 9.7 (19.5 TF mat) | 0.9 / 2.04 TB/s | **Strong** (HPC FP64) |
| **NVIDIA H100 / B200 (SXM)** | **1 : 2** (H100); B200 AI-skewed | 34 (67 mat) / 37 TFLOPS | 3.35 / 8.0 TB/s | **Strong** (B200 keeps ~flat FP64 compute while 2.4×-ing BW) |
| **AMD MI250X / MI300X** | **1 : 2** | 47.9 / 81.7 (163.4 mat) | 3.2 / 5.3 TB/s | **Strongest** raw FP64 compute + BW |

**Evaluation of FP32 Mitigations:**
1. **NLL offsetting / saturated Poisson deviance** ($\mu_b - n_b - n_b\ln(\mu_b/n_b)$): Cuts NLL magnitude from $10^7$ to $O(N_{\text{bins}}) \sim 10^2\text{–}10^4$, **necessary even in FP64** for $n_b \gtrsim 10^8$, **but does NOT make FP32 viable** (at deviance = 500, `f32` ULP is still $6\times 10^{-5}$, 60× worse than `EDM < 1e-6`, and $(\mu_b - n_b)/n_b$ still cancels at $n_b \sim 10^7$).
2. **Double-double (`float2` Dekker–Knuth) / MSL `softfloat64`:** ~48 bits (~14.4 digits) at **10–20× FP32 ops/add-mul and 40–100× per `exp`/`ln`/`sqrt`**, plus heavy register pressure slashing GPU occupancy. On Apple Silicon / RTX 5090, net throughput often barely matches native CPU AVX2/NEON `f64`, while complicating 34+ special PDFs (Faddeeva, Landau, `igam`).
3. **Mixed precision (FP32 warm-start + FP64 polish):** Only accelerates coarse screening/first-phase L-BFGS and still requires a full FP64 backend for polish, `EDM`, `2ΔNLL`, and Hessian/covariance.
- **Verdict:** Serious HEP GPU inference **requires native hardware FP64** (A100/H100/B200 or MI250/MI300 — why JAX HEP stacks universally mandate `jax_enable_x64=True`).

---

### 3. `hep-combine` (`v2.0.1`) Workload Audit & Quantitative Crossover Analysis

**Current `v2.0.1` CPU architecture baseline (major advances since the `v0.5.0` audit in `02_NUMERICS_OPTIMIZATION_AND_PERFORMANCE.md`):**
- Already implemented: `Arc<ModelStructure>` + `DataOverlay` + `NllScratch` (`src/model.rs`), single-pass $O(M_t B_t)$ template reverse adjoint (`src/model.rs:4264-4308`), exact dual-number HVP + BB-lite Schur complement (`src/krylov.rs:76`), matrix-free Steihaug-Toint Trust-Region Newton-CG (`fit_krylov`, `src/krylov.rs:1619-1920`), Hessian-preconditioned active-set L-BFGS-B (`src/lbfgs.rs:366`), covariance-free `fit::minimize` (`src/fit.rs:1853`), value-only `Model::nll()` (2.38× faster), shared-background `signal-grid` (`src/signal_grid.rs:3954`), CRN + IS `HybridNew` (`src/toys/hybrid_new.rs`), SoA `UnbinnedDataset` with chunked `rayon` (`PARALLEL_EVENT_THRESHOLD = 2048`, `src/parametric.rs:32-35, 2397-2590`), and `rayon` parallelism across `impacts`, `MultiDimFit`, `HybridNew`, `signal-grid`, and HMC (`src/bayesian.rs:3665`).
- Remaining CPU bottlenecks *before* GPUs: `src/model.rs` has **0 `rayon` calls inside a single evaluation**; `fit_with` still uses dense FD `hessian_fg(..., 1e-5)` (`src/fit.rs:2458`) + unblocked pure-Rust `nalgebra` (no `faer` sparse/SIMD LDLT or graph-colored sparse Hessian yet; `exact_hessian` does $N_{\text{free}}$ full HVPs); `Expr` still walks ASTs.

**Workload-by-Workload Breakdown & Quantitative CPU (`rayon`, 10–32 cores) vs. Datacenter FP64 GPU (A100/H100) Crossover:**

| Workload | `hep-combine` Code & Measured CPU Baseline | GPU Bottleneck / Behavior | Quantitative Crossover (GPU beats 10–32c `rayon` CPU) | Verdict |
|---|---|---|---|---|
| **1. Small / Medium Binned Fits** (50–2k bins, 50–500 params) | `examples/scale_500bin` (500 bins, 3k cells, 545 eff. params): `nll` **58.8 µs**, `nll_and_grad` **139.7 µs**, full fit **36.8–42.2 ms** (`README.md:158-160`). `card1` (1,786 bins, 28.8k cells, 826k `lnN` entries): **1.04 s** in `v2.0.1` (~4 s in `v0.3.2`). Working set **150 KB–15 MB** fits in CPU L2/L3 cache! | 3–6 kernel launches + host sync (~30–80 µs) ≈ entire CPU eval time; zero GPU occupancy. | **Never** (GPU is typically **2–10× slower** end-to-end). | **CPU Wins Decisively** |
| **2. Massive Binned Combinations** (10k–100k bins, 2k–10k nuisances; e.g., CMS W-mass ~3k bins/4k nuisances, HComb) | `src/model.rs` (single-threaded eval), `src/krylov.rs` (`fit_krylov`), `src/fit.rs` (`nalgebra` $O(N^3)$). Working set **50 MB–2 GB** spills L3 → DRAM-bound (100–300 GB/s). Dense $N=5000$ Cholesky = $4.2\times 10^{10}$ FLOPs (seconds in `nalgebra` vs. ~2 ms on H100 `cuSOLVER`). | HBM bandwidth (2–8 TB/s) beats server DRAM by 10–30×; `cuSOLVER` crushes dense $O(N^3)$. *However*, CPU `lnN` signature grouping + `rayon` inside `model.rs` + sparse LDLT eliminates most of the gap first. | **$\gtrsim 5\times 10^6\text{–}10^7$ raw nonzero `(nuis, cell)` entries** after grouping/threading (working set $> 30$ MB, single CPU eval $\gtrsim 1$–$3$ ms); dense Hessian at **$N_{\text{free}} \gtrsim 1{,}000\text{–}2{,}000$**. | **GPU Wins Only at True Mega-Scale** (and `rabbit`/JAX already targets this) |
| **3. Unbinned EML Fits** ($10^5$–$10^7$ events) | `src/parametric.rs:2397-2590` (`UnbinnedDataset` SoA, `rayon` chunks of 512 above 2,048 events) + `src/pdfs/` (34–42 PDFs). Data uploaded *once* (8–32 MB for $10^6$ events); ~1 KB `params` sent/iter. | Ideal GPU workload (high FLOP/event, pure event parallelism). Confirmed by ROOT `RooFit::BatchMode("cuda")` benchmarks (**2.4×–2.8×** vs. vectorized CPU in `arXiv:2505.12414` Table 2; larger only vs. 1 unvectorized CPU core). | vs. 10–16c `rayon`: **$\gtrsim 1\text{–}3\times 10^5$ events** (simple Gaussian/Exp) or **$\gtrsim 3\times 10^4\text{–}10^5$ events** (Voigtian/Faddeeva, Landau, 2D/3D mixtures). | **Strongest Genuine GPU Fit** (but 42 PDFs = huge porting surface) |
| **4. Embarrassingly Parallel Campaigns** (`HybridNew`, GoF, `signal-grid`, 2D `MultiDimFit`, `impacts`, Bayesian/HMC) | `scale_500bin` (10c Apple Silicon): `AsymptoticLimits` **223 ms**, 44 `impacts` **262 ms**, 50-pt 1D grid **112 ms**, 500-toy `HybridNew` **2.11 s** (`README.md:161-164`). `src/toys/hybrid_new.rs`, `src/signal_grid.rs:3985`, `src/multidim.rs:4657`, `src/bayesian.rs:2626, 3665`. | **Critical trap:** Each toy/scan fit is an *adaptive iterative loop* with divergent iteration counts, active-set Cholesky refactors (`lbfgs.rs:452`), and `Metric`/`fit()` fallbacks (`fit.rs:2008-2177`). Lockstep SIMT wastes 2–5× work on stragglers and breaks on per-toy Cholesky. Exception: **`BayesianToyMC` & fixed-step HMC** (`bayesian.rs:2553, 3061`) have uniform control flow! | **Never** for `impacts` (50–300) or 1D/2D grids (50–500 pts, esp. tangent continuation). For `HybridNew`/GoF/HMC: only at **$B \gtrsim 1{,}000\text{–}10{,}000$ simultaneous identical tasks** (with a rewritten lockstep batched solver), where CPU clusters (`rayon`/HTCondor) also scale linearly. | **CPU `rayon`/Condor Wins Usually; GPU Only at $B \ge 10^3$–$10^4$ Lockstep** |
| **5. Sequential Active-Set L-BFGS-B / Newton / Krylov Control Flow** | `src/lbfgs.rs` (two-loop, Strong-Wolfe `a_max` clamping, active-set Cholesky), `src/fit.rs` (modified-eigen saddle escape, backtracking), `src/krylov.rs` (Steihaug-Toint CG trust-region). | Inherently sequential across iterations with tiny $O(N)$ scalar branches (`edm`, `rho`, `dhd <= 0`). CPU-driven loop calling GPU eval pays ~20–50 µs sync *per eval* → loses unless 1 eval $> 2$ ms. Device-resident optimizer requires porting entire active-set solver + LAPACK to GPU. | Only viable as **CPU optimizer + GPU eval oracle** when single eval $\ge 2$–$5$ ms, OR **XLA/CUDA-graph compiled batched solver** for homogeneous $B \ge 10^3$ ensembles. | **Fundamental Architectural Mismatch** |

---

### 4. Rust GPU Ecosystem (2025–2026) & Implementation Architectures

**2025–2026 Rust GPU Crate Audit:**
| Library / Stack | 2025–2026 Status | Native `f64`? | Safe Host API? | Multi-Vendor / CERN Fit | Key Dealbreakers for `hep-combine` |
|---|---|---|---|---|---|
| **`wgpu` (v31.x, MSRV 1.87)** | Mature, stable Rust, Naga/WGSL | **Vulkan-only** (`SHADER_F64` / `enable wgpu_f64`); **NO Metal, NO WebGPU** | **Yes** (`forbid(unsafe_code)` in caller; unsafe inside `wgpu`) | Vulkan/Metal/DX12/Web (no CUDA/cuSOLVER/NCCL) | Fails `f64` on macOS & web; poor headless CERN CUDA HPC story; ~100+ crate dep bloat; hand-written WGSL duplicates all physics. |
| **`cubecl` / `burn` (v0.10–0.12+)** | Active, stable Rust (`#[cube]` macro; MSRV `1.95` > `1.91`) | **CUDA & ROCm/HIP yes**; Vulkan if HW supports; **NO Metal `f64`** | **Yes for `#[cube(launch)]`** (safe launch exists; `launch_unchecked` is `unsafe`) | CUDA + ROCm/HIP + WGPU + CPU | Exceeds MSRV `1.91` (`1.95`); pre-1.0 churn; lacks mature FP64 `Cholesky`/`symmetric_eigen` & HEP special funcs; JIT/autotune startup cost. |
| **`cudarc`** | Mature, de facto standard (CUDA 11/12/13, NVRTC, cuBLAS, cuSOLVER, NCCL) | **Yes** (native CUDA FP64 + cuSOLVER) | **No** (`unsafe` kernel launches) | **NVIDIA only** (matches CERN A100/H100/B200) | Zero macOS/AMD support; requires CUDA toolkit/driver; kernels in CUDA C/PTX; separate crate needed. |
| **NVIDIA `cuda-oxide` / `cutile-rs`** | Official NVIDIA 2025–2026 Rust entry | `cuda-oxide`: PTX yes; `cutile-rs`: AI-focused (BF16/FP4) | **No** | NVIDIA only | `cuda-oxide` requires **pinned nightly `rustc`** (violates MSRV 1.91); `cutile-rs` targets Blackwell AI tiles, not FP64 HEP. |
| **`rust-cuda` / `rust-gpu`** | Community-maintained | Depends on target | **No** | PTX / SPIR-V | Both require **pinned nightly toolchains** — incompatible with stable MSRV 1.91. |
| **`objc2-metal` (replaces `metal`)** | Active Apple ecosystem standard | **NO HW `f64`** | **No** | Apple only | Dead end for FP64 HEP. |
| **`opencl3` (replaces dead `ocl`)** | Active OpenCL 3.0 wrapper | Where HW supports | **No** | Deprecated on macOS; stagnant in CERN/HPC | Inferior tooling/LAPACK vs. CUDA/ROCm/XLA. |

*Important Rust constraint:* In `rustc`, `#![forbid(unsafe_code)]` (`src/lib.rs:21`, `Cargo.toml:49`) **cannot be overridden by `#![allow(unsafe_code)]` in a submodule** — any crate calling `cudarc`, `cubecl::launch_unchecked`, `opencl3`, or `objc2-metal` **must** live in a separate workspace crate.

**Architectural Comparison (Options A vs. B vs. C):**

1. **Option A — Native Safe Rust (`wgpu`) in Core `hep-combine` → REJECT.**
   - *Fatal flaws:* No `f64` on Apple Silicon Metal (so local macOS dev/CI cannot run it!) or WebGPU; Vulkan-only `SHADER_F64` lacks cuSOLVER/NCCL and is painful on headless CERN HTCondor GPU nodes; forces maintaining parallel WGSL kernels for `Model` + 42 PDFs; balloons compile time and binary size for zero speedup on 95% of `hep-combine` workloads.

2. **Option B — Optional Separate Workspace Crate `hep-combine-gpu` (`cudarc` or `cubecl`) → DEFER (Narrow Surgical Use Only).**
   - *Pros:* Preserves `#![forbid(unsafe_code)]`, MSRV 1.91, static binary, and clean CI in core `hep-combine`. `cudarc` gives native FP64 + `cuSOLVER` + `NCCL` on CERN A100/H100/B200 (or `cubecl` adds AMD MI300X).
   - *Frank costs:*
     - **Dual-engine maintenance burden:** Every Combine quirk (asymmetric `lnN` smoothstep, vertical/horizontal morphing, Gaussian & Gamma BB-lite zero-count pinning, `Formula` ASTs, 42 PDFs + Faddeeva/Landau) must be re-implemented and parity-tested in CUDA/CubeCL.
     - **CI & macOS reality:** Current CI (`.gitlab-ci.yml:3` `rust:1.91` Docker + GitHub Actions macOS/Linux) has **zero GPUs**, and macOS Apple Silicon lacks both CUDA and FP64 Metal — guaranteeing silent GPU bit-rot without dedicated self-hosted NVIDIA CI runners.
     - **Bit-reproducibility:** `hep-combine` guarantees platform bit-reproducibility independent of thread count (`README.md:7`). GPU floating-point parallel reductions and `libdevice` transcendental ULPs break CPU↔GPU bit-identity unless costly deterministic fixed-tree reductions are engineered (still differing from host `libm` by 1–4 ULPs, shifting chaotic MCMC/borderline active-set paths).
   - *Only justified if:* Users specifically hit **unbinned EML fits $\ge 5\times 10^5$ events** or **mega-binned fits $\ge 10^6$ nnz** where Python/JAX offload is prohibited. Even then, keep it laser-scoped to a small `GpuUnbinnedEvaluator` / `GpuBinnedEvaluator` trait impl, never a full rewrite.

3. **Option C — Companion Offload via HS3 `v0.2` → JAX/XLA (`pyhs3` / `evermore` / `rabbit`) → STRONGLY RECOMMENDED.**
   - *Why it wins:* Directly leverages `hep-combine`'s **already-built bidirectional HS3 `v0.2` codec** (`src/hs3.rs`, tested against ROOT `6.34`) and PyO3 bindings (`bindings/python/`).
   - *Zero compromise on core tenets:* Core `hep-combine` stays `#![forbid(unsafe_code)]`, MSRV 1.91, zero-ROOT, zero-CUDA, single static binary, bit-reproducible on CPU, and **already 100–500× faster than Combine** on the R&D/small-to-medium regime where GPUs lose anyway.
   - *Free access to the best GPU stack in HEP:* When a physicist genuinely scales to a 5,000-nuisance W-mass combination, $10^7$-event unbinned fit, $10^5$-toy GPU campaign, or multi-GPU HPC / end-to-end differentiable ML pipeline, exporting HS3 JSON into `evermore` / `pyhs3` / JAX gives **battle-tested FP64 (`jax_enable_x64=True`), XLA kernel fusion, CUDA + ROCm + TPU portability, and multi-GPU `shard_map`/`pmap`** on CERN CVMFS/HPC GPU nodes with **zero GPU C++/CI maintenance** inside `hep-combine`.
   - *Gap to close:* Tighten HS3 `v0.2` round-trip fidelity (CMS `autoMCStats` BB-lite / asymmetric `lnN` / `CMSHistFunc` / exotic constraints) with `pyhs3`/`evermore` (coordinated with `05_HS3_AND_PYHS3_INTEROP.md`).

**High-ROI Pure-Safe-Rust CPU Upgrades Before Any GPU Work:**
Before ever considering Option B, three pure-CPU improvements inside `hep-combine` capture huge gains on large models with zero `unsafe`/GPU debt:
1. Wire existing `Model::nll_and_grad_saturated` into `src/fit.rs` and `src/krylov.rs` (eliminates FP64 cancellation on $10^8\text{–}10^{10}$-count cards).
2. Add internal `rayon` parallelism inside `Model::eval_yield_forward_into` / `yield_reverse_pass_into` above ~100k nonzeros (currently 0 threads inside single eval!).
3. Replace unblocked `nalgebra` dense $O(N^3)$ solves + full-$N$ HVP Hessian assembly with **graph-colored sparse HVP Hessians + pure-Rust SIMD/sparse LDLT (`faer`)** — pushing CPU fits cleanly into the $N = 2{,}000\text{–}5{,}000$ nuisance regime in sub-second wall times.
