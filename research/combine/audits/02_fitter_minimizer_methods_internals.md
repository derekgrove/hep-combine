# CMS Combine `v11.1.0` (and `main`) C++ Fitter, Minimizer, Statistical Methods & Runtime Defines Audit

**Auditor:** 3B — Fitter, Minimizer, Statistical Methods & `--X-rtd` Runtime Defines  
**Primary Audited Release:** CMS Combine `v11.1.0` (September 2026)  
**Upstream Delta Audited:** `v11.1.0..main` (110 commits through `4d199a0`, late October 2026)  
**Comparison Baseline:** `combine-fit` `v0.3.2` (read-only reference snapshot)  
**Methodology:** Complete verbatim C++ source audit across `bin/combine.cpp`, `src/`, and `interface/` in both `v11.1.0` and `main`, plus exhaustive repository-wide `runtimedef` scan.

---

## Executive Summary & Headline Findings

CMS Combine's runtime behavior is governed by an intricate, layered interaction between `boost::program_options`, a pointer-cached global runtime-define table (`--X-rtd`), a custom cached likelihood engine (`CachingSimNLL` / `CachingAddNLL`), a multi-stage minimization state machine (`CascadeMinimizer`), an optional bound-stripping base class (`FitterAlgoBase`), and twelve statistical `LimitAlgo` subclasses. In `v11.1.0`, ROOT 6.3x `EvalBackend` (`--nllbackend cpu|codegen|legacy`) and Clad automatic differentiation are partially integrated, while `main` introduces a major architectural refactor (`ChannelSumNLL` + `SimNLLBase`, commit `cf375fc`) to bridge gaps with `CachingSimNLL`.

Fifteen high-impact findings dominate this audit:

1. **Non-Existent `--X-rtd MINIMIZER_analytic` & Pointer-Cache Bug (`src/ProfilingTools.cc:54-71`):** The widely documented flag `--X-rtd MINIMIZER_analytic` **does not exist anywhere in `v11.1.0` or `main`** (zero occurrences; analytic Barlow-Beeston is enabled by default and disabled via `MINIMIZER_no_analytic`). Worse, `runtimedef::get(const char *)` caches values in an unordered map keyed by raw `const char *` pointer identity and `runtimedef::set()` never invalidates it—so `FitterAlgoBase.cc:319,325` permanently freezes `MINIMIZER_no_analytic` on first call, whereas `CascadeMinimizer.cc` uses `get(std::string(...))`.
2. **Exact Origin of the `0.494473` vs. `0.500000` Error-Level Split (`src/FitterAlgoBase.cc:242-246`, `src/CascadeMinimizer.cc:260-270`):** `FitterAlgoBase::doFit` explicitly sets Minuit's error level to $\frac{1}{2} F^{-1}_{\chi^2_1}(0.68) = 0.49447311$ (exact 68.00% CL) rather than $0.5$ (1$\sigma$ = 68.2689% CL). On the default `combine` backend with analytic BB enabled, `CascadeMinimizer::improve()`, `hesse()`, and `minos()` unconditionally call `remakeMinimizer()`, resetting the new `RooMinimizer` back to `0.5`. Passing `--X-rtd MINIMIZER_no_analytic` **or** any non-`combine` `--nllbackend` (`cpu`, `codegen`, `legacy`) skips `remakeMinimizer()`, silently making Hesse/Minos errors 0.55% narrower and covariance matrices 1.1% smaller. `--robustFit 1` always targets `0.494473`.
3. **Method-Dependent Bound Stripping (`FitterAlgoBase::optimizeBounds`):** Only the 3 `FitterAlgoBase` subclasses (**`FitDiagnostics`, `MultiDimFit`, `ChannelCompatibilityCheck`**) strip `[-7, 7]` / `[-4, 4]` bounds from Gaussian-constrained nuisances (when `OPTIMIZE_BOUNDS=1`, default). All 9 direct `LimitAlgo` subclasses (**`AsymptoticLimits`, `Significance`, `HybridNew`, `GoodnessOfFit`, `FeldmanCousins`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`, `GenerateOnly`**) and `Combine.cc`'s Asimov/toy pre-fits retain the bounds.
4. **Channel Masks Silently Dropped on RooFit Backends in Both `v11.1.0` and `main` (`src/Combine.cc:1349`, `main/src/ChannelSumNLL.cc`):** Neither `v11.1.0`'s `createNLLPassthrough` nor `main`'s new `ChannelSumNLL` reads `RooSimultaneousOpt::channelMasks()`. Running `--nllbackend cpu` or `codegen` with `--setParameters mask_<ch>=1` silently includes masked channels in the likelihood.
5. **Sign-Inverted `GENTLE_LEE` Penalty & Silent Constraint Dropping (`src/CachingNLL.cc:675, 906-930`):** Under `--X-rtd GENTLE_LEE`, `CachingAddNLL::evaluate()` executes `ret -= 25;` ("negative since we flip `ret` afterwards"), **never flips `ret`**, and actively *rewards* negative bin yields by subtracting 25 from NLL. Under `--X-rtd SIMNLL_FASTGAUSS`, `CachingSimNLL::setup_()` handles only `RooGaussian` and `RooPoisson` with no `else` branch, silently dropping `RooBifurGauss`, `RooGamma`, `RooUniform`, and `RooLognormal` constraints.
6. **Zero-Weight Bin & Zero-Constraint `CachingSimNLL` Traps (`src/CachingNLL.cc:963-971, 1124`):** Analytic Barlow-Beeston and `RooRealSumPdf` extended integrals require both `ADDNLL_ROOREALSUM_BASICINT=1` and `ADDNLL_ROOREALSUM_KEEPZEROS=1` (default ON). However, when a model has **zero constraints**, `CachingSimNLL::setup_()` releases `factorizedPdf_` to `nullptr`, forcing `includeZeroWeights = false` and silently dropping zero-weight bins even when both defines are ON.
7. **`CascadeMinimizer` Silent Bugs (`src/CascadeMinimizer.cc:115, 340, 779-832`):** `improve()` unconditionally overwrites `strategy_` with `DefaultStrategy()`, breaking `setStrategy()` and `--setRobustFitStrategy`; `--cminSetZeroPoint 0` is permanently ignored because `vm.count(...)` is always `1` for a `default_value(true)` option; `--cminPreScan` and `--cminSingleNuisFit` are dead options; invalid minimizer names call `exit(0)`; and `hesse()` returns `iret != 1`, treating error codes `-1, 2, 3, 4` as success.
8. **Critical Bugs in `ProfiledLikelihoodRatioTestStatExt` (`src/ProfiledLikelihoodRatioTestStatExt.cc:242, 462-464`):** When a constrained fit beats an unconstrained fit in discovery mode (`initialR == 0`), recovering a better global minimum at `bestFitR > 0` triggers `if (bestFitR > initialR && oneSided_ == oneSidedDef) thisNLL = nullNLL;` (missing `initialR != 0 &&`), **zeroing the significance**. Additionally, `nllutils::robustMinimize` dereferences `res->edm()` when `res` is `nullptr`, causing a segfault on retries when `do_debug == false`.
9. **Broken `AsymptoticLimits --minosAlgo minos` (`src/AsymptoticLimits.cc:507-509`):** `minim.setErrorLevel(errorlevel)` is called *before* `minim.minimize()`; on the default `combine` backend, `remakeMinimizer()` resets the error level back to `0.5`, causing `--minosAlgo minos` to compute 68.27% CL limits instead of 95% CL limits.
10. **Dead Burn-In Options in `MarkovChainMC` (`src/MarkovChainMC.cc:323-332`):** `runOnce()` constructs `newInterval`, applies `--adaptiveBurnIn` and `--burnInFraction` to the *old* `mcInt`, and immediately deletes `mcInt` via `mcInt.reset(newInterval)`. Only the fixed `--burnInSteps` (200) takes effect during live runs. Also `--updateProposalParams` and `--propHelperUniformFraction` are set *after* `ph.GetProposalFunction()` (`lines 275-278`), making them dead too.
11. **Broken `SimplePoissonConstraint` Gaussian Approximation (`interface/SimplePoissonConstraint.h:35`):** For $N_{\text{obs}} \ge 10^6$, `getLogValFast()` writes `log(sigma_square)/2 - diff^2/(2*sigma_square)`—**plus** instead of **minus** $\frac{1}{2}\ln\sigma^2$.
12. **Broken `CombineCodegenImpl` 2D Morphing & `RooParametricHist` (`src/CombineCodegenImpl.cxx:144, 268-270`, `interface/CombineMathFuncs.h:77-78, 456`):** `FastVerticalInterpHistPdf2D2` codegen emits `int numBins = numBinsY * numBinsY;` and indexes `morphsSum + iCoef * nBinsY` instead of `nBinsX * nBinsY`; `RooParametricHist` passes `code.str()` (with trailing `";\n"`) to both `addToCodeBody` and `addResult`; and `parametricHistIntegral` divides by `fullSum` solely in the single-bin sub-range branch while returning unnormalized `sum` everywhere else.
13. **`CMSHistFunc` / `CMSHistSum` Morphing Bugs (`src/CMSHistFunc.cc:563-574, 613`, `src/CMSHistSum.cc:396, 546, 675, 772`):** Under `--X-rtd FAST_VERTICAL_MORPH`, `CMSHistFunc` skips `external_morph_` (`CMSInterferenceFunc`) updates permanently after the first evaluation; `CMSHistSum::injectExternalMorph` indexes `external_morphs_[idx]` using the process index instead of the morph vector index (OOB); `CMSHistSum::getProcessNorms()` returns an empty map if `sentry_.good()`; and `v11.1.0` `CMSHistSum` multiplied Poisson `autoMCStats` shifts by log-space `compcache_` under `LogQuadLinear` and used 32-bit `int` for $N_{\text{eff}}$ (both fixed in `main`).
14. **Pre-fit `FitDiagnostics` Regressions Fixed in `main` (`1b40285`, `6983f28`, `34823b7`, `ea37fee`):** `v11.1.0` overrode `nuisances_prefit_res` to RooFit's default backend (breaking `extraConstraints` and failing on flat `RooUniform` `lnU`/`shapeU`), omitted `CMSHistSum` unpacking in `getShapesAndNorms`, and omitted `RooFit::Scaling(false)` in `createHistogram`. All four are fixed on `main`.
15. **HybridNew Convergence Change (`main` `684754e`) & Bounds Bugs (`src/HybridNew.cc:557, 1235, 1323, 1706`):** `main` flips `HybridNew` convergence from OR-logic (`max(rAbsAcc=0.1, rRelAcc*r)`) to AND-logic (`min(rAbsAcc=0.0, rRelAcc*r)`), while `v11.1.0` and `main` retain two OOB index caps (`size()` instead of `size()-1`), missing braces double-committing Feldman-Cousins upper endpoints, and a $\sqrt{50}$ error underestimate in FC spline interpolation.

---

## 1. Exhaustive `--X-rtd` Runtime Define Catalog (`v11.1.0` + `main`)

### 1.1 Engine Internals & Pointer-Caching Traps

Runtime defines are stored in `namespace runtimedef` (`interface/ProfilingTools.h:22-27`, `src/ProfilingTools.cc:43-72`):

```cpp
// src/ProfilingTools.cc:43-71
std::unordered_map<const char *, std::pair<int,int>> defines_;
std::unordered_map<std::string, int> definesByString_;

int get(const char *name) {
    std::pair<int,int> &ret = defines_[name];
    if (!ret.second) {
        ret.first = definesByString_[name];
        ret.second = 1;
    }
    return ret.first;
}
int get(const std::string &name) {
    return definesByString_[name];
}
void set(const std::string &name, int value) {
    definesByString_[name] = value;
}
```

**Three critical physicist-authored traps in this engine:**

1. **`set()` never invalidates `defines_`:** `runtimedef::get(const char *)` caches the integer value on its very first invocation, keyed by the raw pointer address `const char *` (relying on string-literal pointer identity). Subsequent calls to `runtimedef::set(name, val)` mutate `definesByString_` only, leaving `defines_` stale forever.
   - `CascadeMinimizer.cc` explicitly works around this by calling `runtimedef::get(std::string("MINIMIZER_no_analytic"))` (`lines 257, 309, 323, 355`).
   - **Bug:** `FitterAlgoBase.cc:319,325` calls `runtimedef::get("MINIMIZER_no_analytic")` (the `const char *` overload!). Any dynamic runtime toggle of `MINIMIZER_no_analytic` after the first `doFit` is ignored inside `FitterAlgoBase`.
2. **`static` local caching:** Several hot paths store `static int flag = runtimedef::get(...)` (e.g., `CachingNLL.cc:59, 646, 650, 765, 868, 875, 1141`, `CascadeMinimizer.cc:38, 179, 444, 577`, `FitterAlgoBase.cc:69, 319, 421, 560, 561`, `ToyMCSamplerOpt.cc:154, 155, 297`, `VectorizedCB.cc:63`), making those defines immutable for the process lifetime after first evaluation.
3. **CLI parsing via `atoi` (`bin/combine.cpp:337-349`):**
   - `--X-rtd NAME` sets `NAME = 1`.
   - `--X-rtd NAME=VAL` parses `VAL` with C's `atoi(svalue.c_str())`: `=1.5`, `=1x`, `= 1` become `1`; `=0.9`, `=x1`, `=`, and 32-bit overflow `=4294967296` silently become `0` (on glibc `atoi` = `(int)strtol`).
   - `--X-rtd` is repeatable (`composing()`); the **last** occurrence wins. Unknown names are silently stored without warning.

### 1.2 The 16 Default-ON "CMSDAS Defaults" (`bin/combine.cpp:316-333`)

Before processing user `--X-rtd` arguments, `bin/combine.cpp:316-333` initializes **16** defines to non-zero defaults:

| Define | Default | Category |
|---|---|---|
| `OPTIMIZE_BOUNDS` | `1` | Bounds |
| `ADDNLL_RECURSIVE` | `1` | NLL Caching |
| `ADDNLL_GAUSSNLL` | `1` | NLL Caching |
| `ADDNLL_HISTNLL` | `1` | NLL Caching |
| `ADDNLL_CBNLL` | `1` | NLL Caching |
| `TMCSO_AdaptivePseudoAsimov` | `1` | Toys / Asimov |
| `MINIMIZER_optimizeConst` | `2` | Minimizer |
| `MINIMIZER_rooFitOffset` | `1` | Minimizer |
| `ADDNLL_ROOREALSUM_FACTOR` | `1` | NLL Caching |
| `ADDNLL_ROOREALSUM_NONORM` | `1` | NLL Caching |
| `ADDNLL_ROOREALSUM_BASICINT` | `1` | NLL Caching |
| `ADDNLL_ROOREALSUM_KEEPZEROS` | `1` | NLL Caching |
| `ADDNLL_PRODNLL` | `1` | NLL Caching |
| `ADDNLL_HFNLL` | `1` | NLL Caching |
| `ADDNLL_HISTFUNCNLL` | `1` | NLL Caching |
| `ADDNLL_ROOREALSUM_CHEAPPROD` | `1` | NLL Caching |

### 1.3 Complete Master Catalog of Every Runtime Define (`v11.1.0` + `main`)

An exhaustive grep for `runtimedef` across `bin/`, `src/`, `interface/`, `python/`, `scripts/`, and `test/` yields **52** distinct runtime defines (50 active in `v11.1.0`, 1 commented-out in `v11.1.0`, 1 added in `main` commit `cf375fc`), plus 1 historically documented phantom define (`MINIMIZER_analytic`).

> **Impact Legend:** **Perf-only** = alters speed/memory/caching only on valid inputs (exact mathematical identity up to floating-point rounding); **Numerical** = alters convergence path, precision, error level, or numerical result; **Semantic** = changes statistical model, bounds, constraints, or output format; **Debug/Broken** = diagnostic logging, fatal exits, or buggy code paths.

#### Group A: Minimizer & Discrete Profiling (11 defines + 1 phantom)

| Runtime Define | Default | Where Read (`file:line`) | Exact Mechanism | Impact | Notes / Traps |
|---|---|---|---|---|---|
| `MINIMIZER_analytic` | **N/A** | **NOWHERE** (0 hits in `v11.1.0` and `main`) | **Silent no-op.** Analytic Barlow-Beeston is ON by default since Combine v8+. | None (Phantom) | Still widely pasted into user scripts and legacy tutorials; silently ignored. |
| `MINIMIZER_no_analytic` | `0` | `CascadeMinimizer.cc:257,309,323,355`; `FitterAlgoBase.cc:319,325` | When `!= 0`, disables `CachingSimNLL::setAnalyticBarlowBeeston(true)` so `autoMCStats` Gaussian bin parameters are profiled numerically by Minuit. | **Numerical** | **Side effect:** skips `remakeMinimizer()`, keeping `FitterAlgoBase`'s `0.494473` error level instead of resetting to `0.5`! Also skips the second minimization pass inside `improve()`. |
| `MINIMIZER_optimizeConst` | `2` | `CascadeMinimizer.cc:50` | Value passed to `RooMinimizer::optimizeConst(val)`. `2` = RooFit constant-term optimization level 2 (cache + value tracking). | Perf-only (Numerical on buggy custom PDFs) | Set to `0` to debug stale constant-term caches in custom RooFit classes. |
| `MINIMIZER_rooFitOffset` | `1` | `CascadeMinimizer.cc:38` (`static`) | When `!= 0`, calls `minimizer_->setOffsetting(true)` on `RooMinimizer` (`CachingSimNLL` also manages its own zero-point separately). | Numerical | `static` cached once; improves floating-point cancellation for large NLLs. |
| `MINIMIZER_MaxCalls` | `0` | `CascadeMinimizer.cc:58` | When `!= 0`, calls `minimizer_->setMaxFunctionCalls(maxcalls)`. Default `0` leaves Minuit2's internal default (`200 + 100*n + 5*n^2`). | Numerical | Low values terminate fits early without flagging failure in all methods (e.g., `Significance`). |
| `MINIMIZER_freezeDisassociatedParams` | `0` | `CascadeMinimizer.cc:179` (`static`) | During `iterativeMinimize()` and `multipleMinimize()` for `RooMultiPdf` discrete profiling, freezes nuisance/shape parameters that do not belong to the currently active PDF branch of any `RooMultiPdf`. | Numerical / Perf | Prevents flat directions from inactive envelope PDFs; `main` commit `f5895f9` fixes bug where previously-frozen params were accidentally unfrozen afterwards. |
| `MINIMIZER_freezeDisassociatedParams_verbose` | `0` | `CascadeMinimizer.cc:581` | Prints each parameter frozen/unfrozen by `freezeDisassociatedParams`. | Debug | Only active when `MINIMIZER_freezeDisassociatedParams=1`. |
| `MINIMIZER_multiMin_maskChannels` | `0` | `CascadeMinimizer.cc:444` (`static`) | Controls channel masking during `multipleMinimize()` discrete profiling: `0` = off; `1` = mask channels not containing the discrete PDF being profiled (requires `MINIMIZER_freezeDisassociatedParams=1`); `2` = additionally mask channels when `nDiscrete == 1` (`CascadeMinimizer.cc:524`). | Perf / Numerical | `v11.1.0`: `CachingSimNLL` only. `main` (`cf375fc`): generalized to `SimNLLBase`, so works on `ChannelSumNLL` (`--nllbackend cpu|codegen`) too. |
| `MINIMIZER_skipDiscreteIterations` | `0` | `CascadeMinimizer.cc:577` (`static`) | When `!= 0`, skips the discrete outer loop inside `iterativeMinimize()`, running only continuous minimization at the current category indices. | **Semantic** | Disables discrete profiling envelope switching. |
| `CMIN_CENSURE` | `0` | `CascadeMinimizer.cc:241` | Enables `CloseCoutSentry` silencing inside `improveOnce()` when `verbose < 3` (actually `verbose < 3` is checked alongside `CMIN_CENSURE`). | Debug | Suppresses Minuit stdout/stderr during `improveOnce`. |
| `DBG_QUICKEXIT` | `0` | `CascadeMinimizer.cc:295` | Inside `improveOnce()`, immediately calls **`exit(0)`** after the approximate pre-fit! | **Debug/Broken** | Developer trap left in production code. |
| `CMIN_REVIEW_NUIS` | `0` | `CascadeMinimizer.cc:150` (commented out) | Dead / commented-out code path. | None | Listed for completeness; inactive in `v11.1.0` and `main`. |

#### Group B: Fitter, Bounds & Crossing Search (7 defines)

| Runtime Define | Default | Where Read (`file:line`) | Exact Mechanism | Impact | Notes / Traps |
|---|---|---|---|---|---|
| `OPTIMIZE_BOUNDS` | `1` | `FitterAlgoBase.cc:700,714`; `MultiDimFit.cc:321` | In `FitterAlgoBase::optimizeBounds()`, saves each nuisance with attribute `"optimizeBounds"` into named range `"optimizeBoundRange"` and calls `removeMin(); removeMax();`. Restored via `restoreBounds()`. | **Semantic** | Only called by `FitDiagnostics`, `MultiDimFit`, `ChannelCompatibilityCheck`! `MultiDimFit` restores bounds for non-POI `-P` parameters. |
| `UNBOUND_GAUSSIANS` | `0` | `FitterAlgoBase.cc:688` | In `FitterAlgoBase::optimizeBounds()`, strips min/max from *any* nuisance whose workspace PDF `<name>_Pdf` passes `dynamic_cast<RooGaussian*>` (matches both `RooGaussian` and `SimpleGaussianConstraint`, even without `"optimizeBounds"` attribute). | **Semantic** | Unlike `OPTIMIZE_BOUNDS`, **`restoreBounds()` NEVER restores bounds stripped by `UNBOUND_GAUSSIANS`** (`FitterAlgoBase.cc:713-722`). |
| `SETPARAMETERS_AFTER_NLL` | `0` | `FitterAlgoBase.cc:239`; `MultiDimFit.cc:361` | Re-applies `--setParameters` *after* NLL creation (e.g., if NLL setup modified values). | Semantic | Useful only if custom PDFs mutate parameter values during `createNLL`. |
| `FITTER_NEW_CROSSING_ALGO` | `0` | `FitterAlgoBase.cc:318` | Switches `--robustFit 1` from `findCrossing()` to `findCrossingNew()`. | **Numerical** | Stops when `|nll - target| < minTol` (0.1 default!), producing endpoints up to $\sim 0.1$ away from true crossing at default tolerance unless `--setRobustFitTolerance` is tightened. |
| `FITTER_DYN_STEP` | `0` | `FitterAlgoBase.cc:421` (`static`) | In `findCrossing()`, dynamically scales step size using local parabolic estimate rather than fixed `stepSize_`. | Numerical | Slightly shifts crossing convergence ($\sim 10^{-3}$). |
| `FITTER_BOUND` | `0` | `FitterAlgoBase.cc:560` (`static`) | In `findCrossingNew()`, constrains search steps strictly inside parameter bounds instead of allowing bound-hitting probes. | Numerical | Only affects `findCrossingNew()` (`FITTER_NEW_CROSSING_ALGO=1`). |
| `FITTER_NEVER_GIVE_UP` | `0` | `FitterAlgoBase.cc:561` (`static`) | In `findCrossingNew()`, retries crossing search even when initial bracketing or fits report failure. | Numerical | Can increase runtime substantially on flat/broken likelihoods. |

#### Group C: NLL Construction, Caching & Vectorization (21 defines in `v11.1.0` + 1 new in `main`)

| Runtime Define | Default | Where Read (`file:line`) | Exact Mechanism | Impact | Notes / Traps |
|---|---|---|---|---|---|
| `ADDNLL_RECURSIVE` | `1` | `CachingNLL.cc:302` | Recursively flattens nested `RooAddPdf` inside `CachingAddNLL`. | Perf-only | Turning off (`=0`) disables nested flattening. |
| `ADDNLL_GAUSSNLL` | `1` | `CachingNLL.cc:58` | Replaces `RooGaussian` inside `makeCachingPdf` with vectorized `OptimizedCachingPdfT<SimpleGaussianConstraint>` (actually `CachingGaussPdf` / `FastGaussian`). | Perf-only | Disabled by `CachingSimNLL::forceUnoptimizedConstraints()` in `BayesianToyMC`. |
| `ADDNLL_HISTNLL` | `1` | `CachingNLL.cc:59` (`static`) | Uses `OptimizedCachingPdfT<FastVerticalInterpHistPdfBase, FastVerticalInterpHistPdfV>` for vertical hist PDFs. | Perf-only | `static` cached on first `makeCachingPdf`. |
| `ADDNLL_CBNLL` | `1` | `CachingNLL.cc:62` | Uses `VectorizedCBShape` (`src/VectorizedCB.cc`) for `RooCBShape`. | Perf / **Broken edge case** | Throws if `RooCBShape`'s `m` is not the 1D observable; broken for $\alpha < 0$ or events $> \mu + 10\sigma$ when sorted (`VectorizedCB.cc:19,93-106`). Set `=0` as workaround. |
| `ADDNLL_MULTINLL` | `0` | `CachingNLL.cc:67` | Uses `CachingMultiPdf` inside `makeCachingPdf` for `RooMultiPdf`. Wait: `CachingNLL.cc:67` checks `if (runtimedef::get("ADDNLL_MULTINLL"))` — **DEFAULT IS 0**! | Perf-only | Even though `ADDNLL_MULTINLL` defaults to `0`, `CachingAddNLL` still handles `RooMultiPdf` via `CachingPdf` wrapper unless enabled. |
| `ADDNLL_PRODNLL` | `1` | `CachingNLL.cc:65` | Uses `CachingProduct` for `RooProduct` inside `makeCachingPdf`. | Perf-only | CMSDAS default ON. |
| `ADDNLL_HFNLL` | `1` | `CachingNLL.cc:61` | Uses `OptimizedCachingPdfT<FastHistoFunc_f/d>` / `CMSHistFunc` fast path (`CachingHistFunc`). | Perf-only | CMSDAS default ON. |
| `ADDNLL_HISTFUNCNLL` | `1` | `CachingNLL.cc:60` | Uses `VectorizedHistFunc` for `RooHistFunc`. | Perf-only | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_FACTOR` | `1` | `CachingNLL.cc:329` | Factors out common multipliers in `RooRealSumPdf` inside `CachingAddNLL`. | Perf-only | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_NONORM` | `1` | `CachingNLL.cc:330` | Skips redundant RooFit normalization integral for `RooRealSumPdf` when analytic integrals are handled directly. | Perf-only | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_BASICINT` | `1` | `CachingNLL.cc:765` (`static`) | Computes `RooRealSumPdf` integral directly as $\sum_i f_i \Delta x_i$ over cached bin values instead of calling `createIntegral()`. | **Numerical / Critical** | **Must stay `1` together with `ADDNLL_ROOREALSUM_KEEPZEROS=1`**; setting `=0` breaks `autoMCStats` analytic BB alignment (`combine-fit` verified 2.79783 vs 2.06548 significance!). |
| `ADDNLL_ROOREALSUM_KEEPZEROS` | `1` | `CachingNLL.cc:989, 1124` | Retains zero-weight bins in `splitWithWeights()` for `RooRealSumPdf` channels so empty bins contribute to `basicIntegrals_` and `CMSHistErrorPropagator::setData()`. | **Numerical / Critical** | Setting `=0` drops empty bins from the extended term and corrupts `autoMCStats` (verified 2.7043 vs 2.06548!). Silently defeated when a model has 0 constraints (`line 971`). |
| `ADDNLL_ROOREALSUM_CHEAPPROD` | `1` | `CachingNLL.cc:72` | Uses lightweight product caching inside `RooRealSumPdf` terms. | Perf-only | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_PRUNECONST` | `0` | `CachingNLL.cc:349` | Prunes constant-zero terms from `RooRealSumPdf` during `CachingAddNLL` setup. | Perf-only | Off by default. |
| `ADDNLL_VERBOSE_CACHING` | `0` | `CachingNLL.cc:56, 369` | Logs every PDF caching wrapper selected by `makeCachingPdf` and `CachingAddNLL::setup_`. | Debug | Diagnostic output only. |
| `CACHINGPDF_NOCLONE` | `0` | `CachingNLL.cc:118` | Avoids cloning PDFs that also carry RooFit attribute `"CachingPdf_NoClone"`. | Perf / Unsafe | Requires per-PDF attribute; can alias state across channels. |
| `CACHINGPDF_NOCHEAPCLONE` | `0` | `CachingNLL.cc:115` | Disables `utils::fullClonePdf` cheap-cloning optimization, falling back to full RooFit `cloneTree`. | Perf / Debug | Useful when custom PDFs fail under `fullClonePdf`. |
| `CACHINGPDF_DIRECT` | `0` | `CachingNLL.cc:99` | Evaluates PDFs directly on original dataset without cloning (also triggered by PDF attribute `"CachingPdf_Direct"`). | Perf / Debug | Bypasses caching clone. |
| `DBG_GAUSS` | `0` | `CachingNLL.cc:880` | Prints Gaussian constraint caching diagnostics during `CachingSimNLL::setup_`. | Debug | Diagnostic output only. |
| `NO_ADDNLL_FASTEXIT` | `0` | `CachingNLL.cc:646` (`static`) | Disables early return (`return 1e9` / `logEvalError`) on first negative/zero PDF bin inside `CachingAddNLL::evaluate()`. | Numerical | Forces full loop evaluation over all bins even after an invalid bin. |
| `GENTLE_LEE` | `0` | `CachingNLL.cc:650` (`static`), `1053` | Intended to apply a soft penalty (`+25` per empty/small-weight negative bin with `|w| < 1e-2`) instead of a hard `logEvalError`. | **Broken** | **CRITICAL BUG (`CachingNLL.cc:675`):** `CachingAddNLL` writes `ret -= 25;` (wrong sign!), rewarding negative bins! `CachingSimNLL.cc:1057` correctly writes `ret += 25;`. |
| `REMOVE_CONSTANT_ZERO_POINT` | `0` | `CachingNLL.cc:380, 393` | Skips subtracting initial `constantZeroPoint_` in `CachingAddNLL::setup_()`. | Numerical | Shifts absolute NLL value; `deltaNLL` unaffected. |
| `SIMNLL_NO_LEE` | `0` | `CachingNLL.cc:1013` | Suppresses `RooAbsReal::logEvalError()` calls inside `CachingSimNLL::evaluate()`. | Debug / Perf | Silences eval error reporting. |
| `SIMNLL_FASTGAUSS` | `0` | `CachingNLL.cc:875` (`static`) | Replaces `RooGaussian`/`RooPoisson` constraint terms with `SimpleGaussianConstraint`/`SimplePoissonConstraint` inside `CachingSimNLL`. | **Broken** | **CRITICAL BUG (`CachingNLL.cc:906-930`):** `else if (FastConstraints)` lacks an `else` branch, **silently dropping** `RooBifurGauss`, `RooGamma`, `RooUniform`, `RooLognormal`, etc.! |
| `SIMNLL_GROUPCONSTRAINTS` | `0` | `CachingNLL.cc:868` (`static`) | Groups constraints into a single `RooProdPdf` block instead of iterating individually. | Perf | Off by default. |
| `SIMNLL_ROOFIT_MONOLITHIC` | `0` (**`main` only**) | `main/src/Combine.cc:1317` (commit `cf375fc`) | Forces non-`combine` `--nllbackend` to use legacy monolithic `createNLLPassthrough` instead of `main`'s new `ChannelSumNLL`. | **Semantic / Perf** | Added in `main`; disables `ChannelSumNLL` channel-splitting, `ignoreConstraint` support, and discrete channel masking on `cpu`/`codegen`. |
| `VECTCB_MODE` | `0` | `VectorizedCB.cc:63` (`static`) | Selects `VectorizedCBShape` evaluation kernel (`-1`: scalar fallback, `0`: default, `1..4`: SIMD/sorted variants). | Perf / Numerical | Sorting modes zero values $> \mu + 10\sigma$ and assume $\alpha > 0$. |
| `fullCloneFunc_VERBOSE` | `0` | `utils.cc:436` | Prints verbose clone graph diagnostics inside `utils::fullCloneFunc()`. | Debug | Diagnostic output only. |

#### Group D: Workspace, Morphing, Toys, Methods & Debug (12 defines)

| Runtime Define | Default | Where Read (`file:line`) | Exact Mechanism | Impact | Notes / Traps |
|---|---|---|---|---|---|
| `FAST_VERTICAL_MORPH` | `0` | `Combine.cc:508` | Calls `CMSHistFunc::EnableFastVertical()` and `CMSHistSum::EnableFastVertical()`, switching vertical morphing from full template recomputation to incremental `DiffMeld` on changed nuisances only. | Perf / **Broken edge case** | **BUG (`CMSHistFunc.cc:563-574,613`):** permanently skips `external_morph_` (`CMSInterferenceFunc`) after first eval! Safe in `CMSHistSum` (which checks `morph->hasChanged()`). |
| `NO_INITIAL_SNAP` | `0` | `Combine.cc:489` | Skips saving the `"initialSnapshot"` before CLI parameter overrides. | Semantic | Rarely used; breaks anything relying on `"initialSnapshot"`. |
| `ADD_DISCRETE_FALLBACK` | `0` | `Combine.cc:528` | Legacy Run-1 Hgg workaround scanning for discrete variables prefixed `"u_CMS_Hgg_env_pdf_"` when `discreteParams` set is absent. | Semantic (Legacy) | Hardcoded Run-1 CMS $H\to\gamma\gamma$ prefix. |
| `TMCSO_AdaptivePseudoAsimov` | `1` | `ToyMCSamplerOpt.cc:155` (`static`) | In `ToyMCSamplerOpt::Generate()`, for unbinned/non-binned channels with `nbins > 5000 && nev < 0.01 * nbins`, switches Asimov generation to MC-randomized pseudo-Asimov! | **Semantic / Numerical** | Default ON (`bin/combine.cpp:321`)! Makes high-bin-count unbinned Asimov datasets stochastic rather than deterministic! |
| `TMCSO_PseudoAsimov` | `0` | `ToyMCSamplerOpt.cc:154` (`static`) | Forces pseudo-Asimov MC sampling (`N = val * expectedEvents` or fixed) unconditionally for Asimov generation. | **Semantic** | Stochastic Asimov; off by default. |
| `TMCSO_GenBinned` | `0` | `ToyMCSamplerOpt.cc:297` (`static`) | Switches binned toy generation in `ToyMCSamplerOpt` from Combine's custom `generateWithHisto()` Poisson sampler to RooFit's `pdf.generateBinned()`. | Numerical | Off by default. |
| `TMCSO_GenBinnedWorkaround` | `0` | `ToyMCSamplerOpt.cc:298` (`static`) | Works around a historical RooFit `generateBinned` bug by sampling total yield separately. | Numerical | Only relevant when `TMCSO_GenBinned=1`. |
| `longName` | `0` | `FitDiagnostics.cc:148`; `MultiDimFit.cc:1184` | Changes output file/object naming conventions to include full/long tags (`fitDiagnostics<name>.root` / snapshot names). | Semantic (I/O) | Off by default. |
| `HybridNew_Timing` | `0` | `HybridNew.cc:49` | Prints per-point wall/CPU timing diagnostics inside `HybridNew`. | Debug | Diagnostic only. |
| `MCMC_STATIONARITY` | `0` | `MarkovChainMC.cc:451` | In `readChains()` only, runs an experimental 30-chunk `stationarityTest()` and rejects chains failing chunk-mean clustering (`10 * Q25` tolerance). | Semantic | Ignored during live MCMC (`runOnce`); only affects `--readChains`. |
| `DEBUG_PLTSO` | `0` | `ProfiledLikelihoodRatioTestStatExt.cc:40` | Enables verbose logging inside `ProfiledLikelihoodTestStatOpt`. | Debug | Diagnostic only. |
| `DEBUG_MINIM` | `0` | `ProfiledLikelihoodRatioTestStatExt.cc:461` | Controls whether `nllutils::robustMinimize` calls `minim.save()` to populate `RooFitResult *res`. | **Debug/Broken** | When `0` (default) and a retry succeeds (`tries > 0`), `res` is `nullptr` and `line 462` dereferences `res->edm()` -> **segfault**! |

---

## 2. CLI Pipeline, NLL Construction & Caching Internals

### 2.1 Execution Pipeline & Option Precedence (`bin/combine.cpp`, `src/Combine.cc`, `src/utils.cc`)

`bin/combine.cpp` parses options in **two passes**:
1. First pass parses common options (`-M`, `-d`, `-m`, `-n`, `-s`, `-t`, `-v`, `--X-rtd`, `--nllbackend`, etc.) with `allow_unregistered()`.
2. After instantiating the selected `LimitAlgo` (one of 12 registered methods, plus aliases `MaxLikelihoodFit` $\to$ `FitDiagnostics` and `ProfileLikelihood` $\to$ `Significance`), a second strict pass parses all common + `CascadeMinimizer` + method-specific options.

Inside `Combine::run()` (`src/Combine.cc:310-1240`), workspace setup executes in this **strict order**:

1. **Workspace & `ModelConfig` loading:** Loads `ModelConfig` (`mc_s`) and `ModelConfig_bonly` (`mc_b`). If `FAST_VERTICAL_MORPH=1` (`line 508`), enables fast vertical morphing globally. Saves `"initialSnapshot"` unless `NO_INITIAL_SNAP=1` (`line 489`).
2. **Optional `--redefineSignalPOIs` (`Combine.cc:575-620`):** Replaces POIs in `mc_s`, removes newly promoted POIs from `nuisances`, and sets RooFit attribute **`ignoreConstraint`** on any promoted parameter (`Combine.cc:609`) so its prior constraint is dropped from the likelihood.
3. **Optional `--loadSnapshot` (`Combine.cc:550`):** Loads a named workspace snapshot *before* CLI overrides (unless `--snapshotName` is deferred to toy generation).
4. **Parameter ranges (`Combine.cc:622-655`):**
   - `--rMin` / `--rMax` (`float`, default `0` / `20` from `text2workspace`) are applied to the first POI. **Trap:** if `--rMin` exceeds the current `rMax` (e.g. `--rMin 30 --rMax 40` when default max is 20), `r->setMin(30)` is called *before* `r->setMax(40)` in RooFit, clamping `rMin` to `20`!
   - `--setParameterRanges` is applied *after* `--rMin`/`--rMax` via `utils::setModelParameterRanges()`, leaving parameter values untouched (even outside the new range!).
   - **Bug (`v11.1.0` `utils.cc`, fixed in `main` commit `585471a`):** `-inf,inf` range removal worked only on literal names, not `rgx{...}` patterns.
5. **Parameter values (`--setParameters`, `Combine.cc:656`):** Applied via `utils::setModelParameters()`. In `v11.1.0` (PR #1209), setting a value outside `[min, max]` throws `std::runtime_error` (including `--fixedPointPOIs`), whereas `--expectSignal` (`Combine.cc:882`) and `utils::createSnapshotFromString` (`utils.cc:949,965`) still silently clamp! Note also `utils.cc:950` in `v11.1.0` omits the `throw` keyword before `std::invalid_argument(...)` (constructs and discards a temporary exception object!).
6. **Freezing / floating (`--freezeParameters`, `--floatParameters`, `--freezeNuisanceGroups`, `--floatNuisanceGroups`, `Combine.cc:630-750`):**
   - **Null-pointer crashes in `v11.1.0` (`Combine.cc:634, 668, 720`, fixed in `main` commit `585471a`):** When a workspace has zero constrained nuisances (`mc_s->GetNuisanceParameters() == nullptr`), `--floatParameters all`, `--freezeParameters allConstrainedNuisances`, or `--freezeNuisanceGroups ^grp` dereference `nullptr`.
7. **Systematics flag (`Combine.cc:783`):** If `mc_s->GetNuisanceParameters() == nullptr` or empty, `withSystematics` is forced `false`.
8. **Snapshots & Toy/Asimov loop (`Combine.cc:840-1180`):**
   - Saves `"clean"` snapshot of all parameters before toy/Asimov generation (`Combine.cc:849`), and `"toyGenSnapshot"` after setting `--expectSignal` (and optional `--toysFrequentist` fit to data via `AsimovUtils`).
   - For `-t -1`: generates Asimov dataset via `AsimovUtils::asimovDatasetNominal` or `asimovDatasetWithFit` (when `--toysFrequentist` is set, unless `--bypassFrequentistFit`).
   - For `-t N > 0`: runs `ToyMCSamplerOpt` to draw `N` datasets (and randomized global observables).
   - **Dead code & unimplemented branches:** `--hintStatOnly` (`Combine.cc:299-305`) has identical `if` and `else` branches (dead flag); `t_cpu` and `t_real` branches in the output `limit` `TTree` are always `0.0` because the stopwatch was commented out (`Combine.cc:325`).

### 2.2 `CachingSimNLL`, `CachingAddNLL`, `RooSimultaneousOpt`, and Constant-Offset Algebra

When `--nllbackend combine` (the default) is active and the top-level PDF is `RooSimultaneousOpt` (`src/RooSimultaneousOpt.cc`, `src/Combine.cc:1340`), `combineCreateNLL()` constructs `cacheutils::CachingSimNLL` (`src/CachingNLL.cc`).

#### Factorized Structure & Exact Likelihood Formulas

`CachingSimNLL::setup_()` (`CachingNLL.cc:840-1000`) splits the simultaneous model into per-channel observation PDFs and global constraint PDFs via `utils::factorizePdf()`:

$$\text{NLL}_{\text{CachingSimNLL}}(\boldsymbol{\mu}, \boldsymbol{\theta}) = \sum_{c \in \text{unmasked}} \text{NLL}_c(\boldsymbol{\mu}, \boldsymbol{\theta}) + \sum_{k \in \text{constraints}} \big(-\ln p_k(\theta_k \mid \tilde{\theta}_k)\big) + \sum_{m \in \text{MultiPdf}} c_m \, N_{\text{par},m}(i_m) - C_0$$

where:
1. **Per-channel `CachingAddNLL::evaluate()` (`CachingNLL.cc:593-720`):**
   - First runs `runAnalyticBarlowBeeston()` (`lines 603, 1023-1029` — note `CachingSimNLL::evaluate()` explicitly executes analytic BB across **all unmasked channels first** so that the constraint terms evaluated afterward see the analytically updated $\hat{\beta}_j$ values!).
   - Accumulates normalized bin probabilities via `vectorized::mul_add` and computes the data log-likelihood term via `vectorized::nll_reduce` (`src/vectorized.cc`, using VDT `fast_logv` unless compiled with `COMBINE_NO_VDT`):
     $$-\sum_{i} w_i \ln\!\left(\frac{p_i}{\sum_j c_j}\right)$$
   - Adds the **shifted extended Poisson term** (`CachingNLL.cc:704`) when `isExtended_`:
     $$\text{NLL}_{\text{ext}} = (\mu_{\text{tot}} - N_{\text{obs}}) - N_{\text{obs}}\big(\ln \mu_{\text{tot}} - \ln N_{\text{obs}}\big)$$
     Subtracting the data-only Stirling constant $-N_{\text{obs}} + N_{\text{obs}}\ln N_{\text{obs}}$ keeps $\text{NLL}_{\text{ext}} \ge 0$ and near zero at the minimum.
   - Adds `constantZeroPoint_` (initialized once at construction as `-evaluate()` at `CachingNLL.cc:381, 394`), unless `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` or cleared by `clearConstantZeroPoint()` (as required by `GoodnessOfFit --algo saturated` and `ChannelCompatibilityCheck`).
   - In addition, `CachingSimNLL::setZeroPoint()` (`CachingNLL.cc:1150-1180`, invoked inside `CascadeMinimizer::improveOnce()` by default) caches a second per-fit offset `zeroPoint_` so Minuit starts at `FCN = 0.0`.

2. **Constraint Terms & Fast Constraint Bug (`SimpleGaussianConstraint` & `SimplePoissonConstraint`):**
   - `SimpleGaussianConstraint::getLogValFast()` (`interface/SimpleGaussianConstraint.h:23-32`):
     $$\ln p_{\text{Gauss}}(x; \mu, \sigma) = -\frac{(x - \mu)^2}{2\sigma^2}, \qquad \texttt{selfNormalized()} = \texttt{true}$$
     (normalization $-\frac{1}{2}\ln(2\pi\sigma^2)$ omitted).
   - `SimplePoissonConstraint::getLogValFast()` (`interface/SimplePoissonConstraint.h:22-41`):
     - For $n < 10^{-10}$: $0$ if $\lambda < 10^{-10}$ else $-\lambda$.
     - For $10^{-10} \le n < 10^6$: $n\ln\lambda - \lambda - \ln\Gamma(n+1)$ (with `logGamma_` cached once at construction—stale constant offset if global obs $n$ changes across toys).
     - **CRITICAL SIGN BUG (`interface/SimplePoissonConstraint.h:35`):** For $n \ge 10^6$, switches to a Gaussian approximation with $\sigma^2 = \lambda$:
       $$\text{Code: } +\frac{1}{2}\ln(\lambda) - \frac{(n - \lambda)^2}{2\lambda} \qquad \text{instead of} \qquad -\frac{1}{2}\ln(\lambda) - \frac{(n - \lambda)^2}{2\lambda}$$
       The positive sign on $+\frac{1}{2}\ln\lambda$ biases any floating Poisson mean $\lambda$ (`gmN` with $N \ge 10^6$) upward!

3. **`RooMultiPdf` Discrete Penalty (`src/CachingMultiPdf.cc:19-63`, `interface/RooMultiPdfCombine.h:29-49`):**
   - For ROOT `< 6.37.00`, Combine provides `RooMultiPdf` with default `cFactor = 0.5` ($\Delta(2\text{NLL}) = +1$ per floating parameter, i.e., `PVAL` scheme; `AIC` sets `cFactor = 1.0`).
   - **Quirk (`CachingMultiPdf.cc:31-35`):** Counts `pdf->getVariables()->selectByAttrib("Constant", false)->size()`, which **includes the non-constant observable(s)**! This shifts absolute `getCorrection()` by $+0.5 \, n_{\text{obs}}$, canceling in differences between PDFs sharing the same observable.

#### Zero-Weight Bins & Critical `CachingNLL` Bugs

- **`ADDNLL_ROOREALSUM_BASICINT` & `ADDNLL_ROOREALSUM_KEEPZEROS` Contract (`CachingNLL.cc:765-793, 989, 1124`):**
  For `RooRealSumPdf` channels (`CMSHistErrorPropagator` / `CMSHistSum`), `basicIntegrals_` sums cached bin values $\times$ bin widths across the split dataset. Both flags must be `1` (default) so `splitWithWeights()` retains zero-weight bins; otherwise empty bins vanish from the extended integral $\mu_{\text{tot}}$ and corrupt `autoMCStats` fits.
- **Zero-Constraint Bug (`CachingNLL.cc:963-971, 1124`):** If `constraints.getSize() == 0`, `CachingSimNLL::setup_()` prints `"PDF didn't factorize!"` and calls `factorizedPdf_.release()` (setting it to `nullptr`). Then `setData()` (`line 1124`) evaluates `includeZeroWeights` against `factorizedPdf_` and forces it `false`, **dropping zero-weight bins even when both `ADDNLL_ROOREALSUM_*` defines are `1`**.
- **Sign-Inverted `GENTLE_LEE` Bug (`CachingNLL.cc:675`):** When `partialSum_[i] <= 0` and `|weights_[i]| < 1e-2`, `CachingAddNLL::evaluate()` executes `ret -= 25; // add a penalty (negative since we flip 'ret' afterwards)`, but `ret` is already $+\text{NLL}$ and is **never flipped** (contrast `CachingSimNLL.cc:1057` which correctly does `ret += 25;`).
- **`SIMNLL_FASTGAUSS` Silent Constraint Drop (`CachingNLL.cc:906-930`):** When `SIMNLL_FASTGAUSS=1`, `else if (FastConstraints)` checks `RooGaussian` and `RooPoisson` and has **no `else` branch**, silently deleting all `RooBifurGauss`, `RooGamma`, `RooUniform`, `RooLognormal`, and custom constraints from the NLL.
- **`setZeroPoint()` NaN Bug (`CachingNLL.cc:1165`):** Checks `if (std::isnormal(pdfval) || pdfval > 0)` instead of `&&`, evaluating `std::log(pdfval)` $\to$ `NaN` whenever `pdfval < 0`.
- **Hardcoded Channel Category Name (`CachingNLL.cc:1096`):** `CachingSimNLL::setData()` looks up `data.get()->find("CMS_channel")` literally instead of `pdfOriginal_->indexCat().GetName()`.
- **`VectorizedCBShape` Bugs (`src/VectorizedCB.cc:19, 93-106`):** Throws if `m` is not the 1D dataset observable; sorted evaluation zeroes all events above $\mu + 10\sigma$ (triggering `log(0)` underflows) and hardcodes the left-tail assumption $\alpha > 0$ (broken for right-hand Crystal Ball tails $\alpha < 0$).

#### Analytic Barlow-Beeston-Lite & Histogram Morphing (`CMSHistErrorPropagator`, `CMSHistSum`, `CMSHistFunc`)

- **`autoMCStats` Threshold & Bin-Parameter Classification (`CMSHistErrorPropagator.cc:264-431`, `CMSHistSum.cc:487-655`):**
  - Processes tagged `"skipForErrorSum"` (e.g., signal when `includeSignal=0` in `autoMCStats`) are excluded from `sub_sum`/`sub_err` used to compute effective unweighted count:
    $$N_{\text{eff}} = \left\lfloor \frac{1}{2} + \frac{(\sum w)^2}{\sum w^2} \right\rfloor$$
    (In `v11.1.0`, `CMSHistSum.cc:546,578` cast via 32-bit `int(...)`—overflowing negative for $\sum w / \sqrt{\sum w^2} > 46340$; fixed to `std::floor` in `main`.)
  - Exact split is **`<=`** (`if (n <= poissonThreshold)`):
    - **$N_{\text{eff}} > \text{threshold}$ (and total error $> 0$):** Creates 1 shared Gaussian Barlow-Beeston-lite nuisance (`bintypes_[j][0] = 1`, range `[-7, 7]`, attributes `createGaussianConstraint` and `forBarlowBeeston`).
    - **$N_{\text{eff}} \le \text{threshold}$:** Switches to per-process bin parameters (`bintypes_[j][i] = 2` Poisson if $v_p > 0, e_p > 0, v_p \ge 0.999 e_p$ and $N_{p,\text{eff}} \le \text{threshold}$, with 7$\sigma$ Garwood chi-squared bounds `[0.5*chi2_q(Phi_c(7), 2*n), 0.5*chi2_q(1-Phi_c(7), 2*n+2)]`; `bintypes_[j][i] = 3` additive Gaussian `[-7, 7]` if $N_{p,\text{eff}} > \text{threshold}$ or $e_p > v_p \ge 0$; `4` skipped if $e_p \le 0$ or $v_p < 0$). Only `bintypes_[j][0] == 1` uses analytic BB!
- **Exact Analytic Quadratic Solution (`CMSHistErrorPropagator.cc:192-214`, `CMSHistSum.cc:415-437`):**
  Minimizing $(v_j + \sigma_j \beta_j) - d_j \ln(v_j + \sigma_j \beta_j) + \frac{1}{2}(\beta_j - g_j)^2$ yields:
  $$\beta_j^2 + \underbrace{\left(\sigma_j + \frac{v_j}{\sigma_j} - g_j\right)}_{b}\beta_j + \underbrace{\left(v_j - d_j - \frac{v_j}{\sigma_j} g_j\right)}_{c} = 0, \qquad \hat{\beta}_j = \max\!\left(t,\; \frac{c}{t}\right), \quad t = -\frac{1}{2}\left(b + \operatorname{sgn}(b)\sqrt{b^2 - 4c}\right)$$
  where $v_j = \text{valsum}_j \Delta x_j$, $\sigma_j = \text{toterr}_j \Delta x_j$, $d_j = \text{data}_j$, and $g_j$ is the global observable `<binpar>_In`.
  - **Bound-clamping interaction:** `bb_.push_res[j]->setVal(bb_.res[j])` clamps $\hat{\beta}_j$ to `[-7, 7]` in methods that do **not** call `optimizeBounds` (`AsymptoticLimits`, `Significance`, `HybridNew`, `GoodnessOfFit`), while leaving it unclamped in `FitDiagnostics`/`MultiDimFit`/`ChannelCompatibilityCheck`.
  - **`SimpleGaussianConstraint` check (`CMSHistErrorPropagator.cc:242`, `CMSHistSum.cc:465`):** `dynamic_cast<RooGaussian*>(arg)` **succeeds** for `SimpleGaussianConstraint` because `class SimpleGaussianConstraint : public RooGaussian` (`interface/SimpleGaussianConstraint.h:6`).
  - **`bb_.gobs` caching lifecycle:** `setAnalyticBarlowBeeston(true)` caches $g_j$ into plain `double`s in `bb_.gobs` once and returns early if `bb_.init` is already `true` (`line 218`). During normal execution, `CascadeMinimizer::improve()` turns analytic BB OFF at exit (`line 323`), clearing `bb_.init = false` so the next toy/Asimov call refreshes `bb_.gobs`. However, if an exception unwinds `improve()`, `bb_.push_res` stays permanently constant and `bb_.gobs` stays stale.
  - **`setData()` behavior (`CMSHistErrorPropagator.cc:506-517`, `CMSHistSum.cc:744-755`):** Zero-initializes `data_.resize(cache_.fullsize(), 0.)` and overwrites `data_[idx] = data.weight()` per entry (safe for binned `RooDataHist`; overwrites rather than accumulates if unbinned).
- **Morphing Parity & `CMSHistFunc` / `CMSHistSum` Bugs:**
  - **`CropUnderflows(1e-9)` divergence (`FastTemplate.hpp:72-76`, `VerticalInterpHistPdf.cc:522-535`, `CMSHistFunc.cc:607-612`, `CMSHistSum.cc:361-366,410`):** `FastVerticalInterpHistPdf2` crops bin values $< 10^{-9}$ to $10^{-9}$ and then **renormalizes** (`_cache.Normalize()`). `CMSHistFunc` and `CMSHistSum` crop to $10^{-9}$ **without post-crop renormalization** (and apply a second `CropUnderflows()` after BB shifts).
  - **`FAST_VERTICAL_MORPH` + `external_morph_` bug (`CMSHistFunc.cc:563-574, 613`):** After the first call sets `fast_vertical_ = true`, `if (!fast_vertical_)` is skipped forever—silently freezing `external_morph_` (`CMSInterferenceFunc`)! (`CMSHistSum.cc:266-272` avoids this by checking `morph->hasChanged()`.)
  - **`CMSHistSum::injectExternalMorph` OOB bug (`CMSHistSum.cc:770-775`):** Calls `external_morphs_.replace(external_morphs_[idx], morph)` using the *process* index `idx` instead of the loop position inside `external_morphs_`.
  - **`CMSHistSum` `LogQuadLinear` Poisson BB bug (`v11.1.0` `CMSHistSum.cc:396`, fixed in `main`):** Multiplied `(beta - 1)` by `compcache_[i][j]` (still in log-space!) instead of exponentiated `finalcache_[i][j]`.
  - **`CMSHistSum::getProcessNorms()` bug (`CMSHistSum.cc:672-697`, unfixed in `main`):** Wraps the entire body inside `if (!sentry_.good())`, returning an **empty map** whenever `evaluate()` was already called, and omits bin widths `cache_.GetWidth(j)` and `LogQuadLinear` renormalization.

### 2.3 RooFit `EvalBackend`, `CombineCodegenImpl` AD & `main`'s `ChannelSumNLL`

`combineCreateNLL()` (`src/Combine.cc:1330-1364` in `v11.1.0`; `1240-1337` in `main`) dispatches based on `--nllbackend` (`combine` default, `cpu`, `codegen`, `legacy`, `codegen_no_grad`):

| Capability | `combine` (`CachingSimNLL`) | `v11.1.0` `cpu`/`codegen` (`createNLLPassthrough`) | `main` `cpu`/`codegen` (`ChannelSumNLL`, `cf375fc`) |
|---|---|---|---|
| **Channel splitting** | Per-channel `CachingAddNLL` | Monolithic `RooSimultaneous::createNLL` | Per-channel RooFit NLL + 1 dedicated constraint NLL (disabled if `SIMNLL_ROOFIT_MONOLITHIC=1`) |
| **User channel masks (`mask_<ch>`)** | **Supported** (`CachingNLL.cc:1025,1035`) | **Silently dropped** | **STILL silently dropped!** (`ChannelSumNLL.cc` never reads `simOpt->channelMasks()`) |
| **`extraConstraints()`** | Supported | **Silently dropped** | Supported (included in dedicated constraint NLL via `ExternalConstraints`) |
| **`ignoreConstraint` (`--redefineSignalPOIs`)** | Supported (`utils::factorizePdf`) | **Silently dropped** | Supported (`ChannelSumNLL` calls `utils::factorizePdf`) |
| **Discrete profiling (`RooMultiPdf`)** | Full (`getCorrection()` + channel masking) | Missing penalty/masking | Adds `RooMultiPdf::getCorrection()` + `SimNLLBase::setMaskNonDiscreteChannels` (`MINIMIZER_multiMin_maskChannels`); rejects ROOT `< 6.38` (`Combine.cc:1276-1294`) |
| **Analytic Barlow-Beeston** | Supported (`setAnalyticBarlowBeeston`) | Not supported (numeric only) | Not supported (`setAnalyticBarlowBeeston` is a no-op in `SimNLLBase`) |
| **Zero-point offsetting** | `constantZeroPoint_` + `setZeroPoint()` | RooFit `Offset(true)` only | Implements `SimNLLBase::setZeroPoint()` / `clearConstantZeroPoint()` |
| **Codegen AD gradients (`Clad`)** | None (Minuit finite diff) | Monolithic codegen | Sums per-channel + constraint codegen gradients (`ChannelSumNLL.cc`); preloads `libRooFitCodegen` (`6c543b6`) |
| **`FitterAlgoBase` error level** | `0.5` (via `remakeMinimizer`) | **`0.494473`** (no `remakeMinimizer`) | **`0.494473`** (no `remakeMinimizer`) |

**Custom Codegen & `CombineMathFuncs.h` Coverage and Bugs (`src/CombineCodegenImpl.cxx`, `interface/CombineMathFuncs.h`):**
- Registered codegen classes in `v11.1.0`: `AsymPow`, `ProcessNormalization`, `FastVerticalInterpHistPdf2`, `FastVerticalInterpHistPdf2D2`, `VerticalInterpPdf`, `RooParametricHist`, `CMSHistFunc` (no morphing/rebinning), `SimpleGaussianConstraint`. `main` (`0dd4f49`) adds `RooPower` with an analytic Clad custom pullback `powerIntegral_pullback` (`CombineMathFuncs.h:216-282`).
- **Bug 1 (`CombineCodegenImpl.cxx:144` & `CombineMathFuncs.h:77-78`):** `FastVerticalInterpHistPdf2D2` emits `int numBins = numBinsY * numBinsY;` instead of `numBinsX * numBinsY;` AND `fastVerticalInterpHistPdf2D2()` strides morph arrays by `iCoef * nBinsY` instead of `iCoef * nBins`—corrupting 2D codegen whenever $N_x \ne N_y$ or $N_{\text{morph}} > 1$.
- **Bug 2 (`CombineCodegenImpl.cxx:268-270`):** `RooParametricHist` codegen appends `";\n"` to `code` and passes `code.str()` to *both* `addToCodeBody` and `addResult` (emits a duplicate call with a stray semicolon in the result expression).
- **Bug 3 (`CombineMathFuncs.h:456` & `338, 392`):** `parametricHistIntegral()` divides by `fullSum` (`return sum / fullSum;`) solely when `[xmin, xmax]` lies inside a single bin (`bins[i-1] < xmin && bins[i] > xmax`), whereas every other branch returns the unnormalized `sum`. Also `parametricMorphFunction` / `parametricHistMorphScale` divide by `parVal` without checking `parVal == 0`.
- **Verified Exact `AsymPow` / `logKappaForX` Formula (`CombineMathFuncs.h:100-131`):**
  $$\operatorname{asymPow}(\theta; \kappa_{\text{lo}}, \kappa_{\text{hi}}) = \exp\!\big(\theta \cdot \ln\kappa(\theta)\big), \qquad \ln\kappa(\theta) = \begin{cases} \ln\kappa_{\text{hi}} & \theta \ge \tfrac{1}{2} \\ -\ln\kappa_{\text{lo}} & \theta \le -\tfrac{1}{2} \\ \tfrac{1}{2}(\ln\kappa_{\text{hi}} - \ln\kappa_{\text{lo}}) + \tfrac{1}{2}(\ln\kappa_{\text{hi}} + \ln\kappa_{\text{lo}})\, h(2\theta) & |\theta| < \tfrac{1}{2} \end{cases}$$
  where $h(u) = \frac{1}{8} u (3 u^4 - 10 u^2 + 15)$ satisfies $h(\pm 1)=\pm 1$, $h'(\pm 1)=h''(\pm 1)=0$.

---

## 3. Minimizer & Bound State Machine

### 3.1 `CascadeMinimizer` Control Flow, Fallbacks & Bugs (`src/CascadeMinimizer.cc`)

Defaults (`CascadeMinimizer.cc:740-776`):
- `--cminDefaultMinimizerType Minuit2` (allowed: `Minuit`, `Minuit2`, `GSLMultiMin`)
- `--cminDefaultMinimizerAlgo Migrad` (for Minuit/Minuit2: `Migrad`, `Simplex`, `Combined`, `Scan`)
- `--cminDefaultMinimizerStrategy 0`
- `--cminDefaultMinimizerTolerance 0.1`
- `--cminDefaultMinimizerPrecision -1.0` (ROOT default)
- `--cminFallbackAlgo` (repeatable, format `Type[,Algo],strategy[:tolerance]`; parsed at `lines 812-842`)
- `--cminPreFit 0`, `--cminApproxPreFitTolerance 0`, `--cminApproxPreFitStrategy 0`
- `--cminPoiOnlyFit 0`, `--cminOldFallbackAlgo 0`, `--cminSetZeroPoint 1`
- `--cminRunAllDiscreteCombinations 0`, `--cminDiscreteMinTol 0.001`, `--cminMntdx 0`

```mermaid
flowchart TD
    A["CascadeMinimizer::minimize()"] --> B{"Discrete params present?"}
    B -- "Yes & !skipDiscrete" --> C{"runAllDiscrete?"}
    C -- Yes --> D["multipleMinimize() (Cartesian product of indices)"]
    C -- No --> E["iterativeMinimize() (coordinate descent, tol=0.001)"]
    B -- No --> F["improve()"]
    D --> F
    E --> F
    F --> G{"CachingSimNLL & !MINIMIZER_no_analytic?"}
    G -- Yes --> H["setAnalyticBarlowBeeston(true) + remakeMinimizer() (resets errLevel=0.5!)"]
    G -- No --> I["Keep existing RooMinimizer (preserves errLevel=0.494473!)"]
    H --> J["Optional preFit / poiOnlyFit / approxPreFit"]
    I --> J
    J --> K["improveOnce(): setZeroPoint(), minimize(type, algo, strategy, tol)"]
    K --> L{"Converged (status==0)?"}
    L -- No --> M{"More strategies <= 2 or fallbackAlgos?"}
    M -- Yes --> N["Step strategy +1 or try --cminFallbackAlgo"]
    N --> K
    M -- No --> O["Return false"]
    L -- Yes --> P{"Analytic BB was active?"}
    P -- Yes --> Q["setAnalyticBarlowBeeston(false) + remakeMinimizer() (still 0.5!)"]
    P -- No --> R["Return true"]
    Q --> R
```

**Verified `CascadeMinimizer` Bugs & Traps (`v11.1.0` + `main` delta):**

1. **`strategy_` Clobbered Unconditionally (`CascadeMinimizer.cc:115`):** `improve()` begins with `strategy_ = ROOT::Math::MinimizerOptions::DefaultStrategy();`, completely discarding any prior `CascadeMinimizer::setStrategy(s)` call (including `--setRobustFitStrategy` in `FitterAlgoBase`!).
2. **`--cminSetZeroPoint 0` Is Ignored (`CascadeMinimizer.cc:782`):** `setZeroPoint_ = vm.count("cminSetZeroPoint");` — because the option is declared with `default_value(true)`, `vm.count()` is **always `1`**, making it impossible to disable `setZeroPoint_` from the CLI.
3. **Dead CLI Options (`CascadeMinimizer.cc:779, 781`):** `--cminPreScan` (`preScan_`) and `--cminSingleNuisFit` (`singleNuisFit_`) are parsed and never referenced anywhere in the codebase.
4. **Silent `exit(0)` on Invalid Minimizer (`CascadeMinimizer.cc:790, 823, 832`):** Passing an unknown `--cminDefaultMinimizerType`, `--cminDefaultMinimizerAlgo`, or malformed `--cminFallbackAlgo` prints an error and terminates with **exit status `0`** (success!).
5. **`hesse()` Treats Almost All Error Codes as Success (`CascadeMinimizer.cc:340`):** Returns `iret != 1` (Minuit2 Hesse returns `0` on success, `1` on call-limit, `2` on failed inversion, `3` on not positive-definite, `-1` on failure—all except `1` return `true`!).
6. **`v11.1.0 -> main` Fixes (`27dfdc1`, `3e5668a`, `f5895f9`, `c3a8df2`, `cf375fc`):**
   - `27dfdc1`: Fixes `CascadeMinimizer::save()` crash on ROOT $\ge$ 6.34 when analytic BB toggled parameter constancy.
   - `3e5668a`: Wraps minimization in `ConstantCategoriesGuard` so `RooCategory` discrete indices do not interfere with RooFit's continuous gradient/minimizer setup.
   - `f5895f9`: Fixes `freezeDisassociatedParams` so it restores constancy *only* for parameters it froze (not user-frozen parameters).
   - `c3a8df2`: Forces minimizer rebuild on the final pass of `iterativeMinimize` when discrete indices changed.
   - `cf375fc`: Generalizes `CachingSimNLL*` casts to `SimNLLBase*`.

### 3.2 The `0.494473` vs. `0.500000` Error-Level Interaction

`FitterAlgoBase::doFit()` (`src/FitterAlgoBase.cc:242-246`) computes:
$$\Delta_{68}(n) = \frac{1}{2}\, F^{-1}_{\chi^2_n}(0.68) \xrightarrow{n=1} 0.4944731145\ldots \neq 0.5 = \frac{1}{2}\, F^{-1}_{\chi^2_1}(0.68268949\ldots)$$
and calls `minim.setErrorLevel(delta68)`. However, `CascadeMinimizer::remakeMinimizer()` creates a fresh `RooMinimizer(nll_)` whose error level defaults to `nll_.defaultErrorLevel() == 0.5`—and in both `v11.1.0` and `main`, `remakeMinimizer()` is unconditionally triggered inside `improve()` / `minos()` / `hesse()` **if and only if** `dynamic_cast<CachingSimNLL*>(&nll_)` succeeds **and** `!runtimedef::get(std::string("MINIMIZER_no_analytic"))` (`v11.1.0` `CascadeMinimizer.cc:257,309,355`; `main` `CascadeMinimizer.cc:175,336`), regardless of whether the model actually contains any `autoMCStats` parameters! (Note: `main` generalizes `setZeroPoint()`/`clearZeroPoint()` to `SimNLLBase*`, while keeping `CachingSimNLL*` specifically for analytic BB; in `main`, `remakeMinimizer()` can also trigger on `ChannelSumNLL` if `MINIMIZER_freezeDisassociatedParams=1` froze parameters during `minos()` or `iterativeMinimize` forced a reset.)

| Configuration | `doFit` Minimizer `UP` | `Hesse` Covariance Scale | `Minos` Crossing $\Delta\text{NLL}$ | `--robustFit 1` Crossing $\Delta\text{NLL}$ |
|---|---|---|---|---|
| `--nllbackend combine` (default) | **`0.500000`** (reset by `remakeMinimizer`) | $1.0000\times$ (`0.5`) | **`0.500000`** (68.27% CL) | **`0.494473`** (68.00% CL) |
| `--nllbackend combine --X-rtd MINIMIZER_no_analytic` | **`0.494473`** | **$0.9889\times$** (−1.1% cov, −0.55% $\sigma$) | **`0.494473`** (68.00% CL) | **`0.494473`** (68.00% CL) |
| `--nllbackend cpu\|codegen\|legacy` (`v11.1.0` & `main`) | **`0.494473`** (no `CachingSimNLL` remake) | **$0.9889\times$** | **`0.494473`** (68.00% CL) | **`0.494473`** (68.00% CL) |

### 3.3 `optimizeBounds` Per-Method Inheritance Matrix

`text2workspace` creates `lnN` / `shapeN` / `autoMCStats` nuisances in `[-7, 7]` and `shape` nuisances in `[-4, 4]`, tagging Gaussian-constrained nuisances with attribute `"optimizeBounds"`. When `OPTIMIZE_BOUNDS=1` (default), `FitterAlgoBase::optimizeBounds()` (`FitterAlgoBase.cc:700-711`, updated by PR #1243 to save `"optimizeBoundRange"` and call `removeMin(); removeMax();`) removes those bounds; `restoreBounds()` (`lines 713-722`) restores them.

| Registered Method | C++ Class | Base Class | Calls `optimizeBounds()`? | Gaussian NP Bounds Active? |
|---|---|---|---|---|
| `FitDiagnostics` (`MaxLikelihoodFit`) | `FitDiagnostics` | `FitterAlgoBase` | **YES** (`FitterAlgoBase::run`) | **Stripped** (`[-inf, +inf]`) |
| `MultiDimFit` | `MultiDimFit` | `FitterAlgoBase` | **YES** (restores non-POI `-P` vars in `initOnce`!) | **Stripped** (except `-P` non-POIs) |
| `ChannelCompatibilityCheck` | `ChannelCompatibilityCheck` | `FitterAlgoBase` | **YES** (`FitterAlgoBase::run`) | **Stripped** |
| `AsymptoticLimits` | `AsymptoticLimits` | `LimitAlgo` | **NO** | **Kept (`[-7, 7]` / `[-4, 4]`)** |
| `Significance` (`ProfileLikelihood`) | `Significance` | `LimitAlgo` | **NO** | **Kept** |
| `HybridNew` | `HybridNew` | `LimitAlgo` | **NO** | **Kept** |
| `GoodnessOfFit` | `GoodnessOfFit` | `LimitAlgo` | **NO** | **Kept** |
| `FeldmanCousins` | `FeldmanCousins` | `LimitAlgo` | **NO** | **Kept** |
| `BayesianSimple` | `BayesianFlatPrior` | `LimitAlgo` | **NO** | **Kept** |
| `BayesianToyMC` | `BayesianToyMC` | `LimitAlgo` | **NO** | **Kept** |
| `MarkovChainMC` | `MarkovChainMC` | `LimitAlgo` | **NO** | **Kept** |
| `GenerateOnly` | `GenerateOnly` | `LimitAlgo` | **NO** | **Kept** |
| *Asimov / Frequentist Toy Pre-Fits* | `AsimovUtils` / `Combine` | *(helper)* | **NO** | **Kept** |

### 3.4 `--robustFit 1` Crossing Search (`FitterAlgoBase.cc:318-685`)

When `--robustFit 1` is passed to `FitDiagnostics` or `MultiDimFit --algo singles|impact`, `FitterAlgoBase::doFit()` replaces Minos with an explicit profile-likelihood root finder targeting `nll0 + delta68` (`0.494473`):
- **Default (`findCrossing`, `lines 405-555`):** Steps outward from $\hat{r}$ by `stepSize_ * rErr` (`--stepSize 0.1` default), minimizing nuisances with $r$ frozen at each probe, then refines with secant/bisection until `|r - r_prev| < crossingTolerance_` (`--setCrossingTolerance 0.0001`).
  - **Dimensionally Wrong Interpolation Bug (`FitterAlgoBase.cc:470`):** Computes `rStart + (level - here) * (level - there) / (here - there)` instead of multiplying by `rInc`!
  - **Copy-Paste Bug (`FitterAlgoBase.cc:371-372`):** Sets `setAutoBounds` and `setAutoMax` on `minim` instead of `minim2` during the constrained crossing minimizer setup.
  - **Zero-nuisance failure:** With zero floating nuisances (e.g., counting card with no systematics or all nuisances frozen, or only analytic BB parameters without `MINIMIZER_no_analytic`), freezing $r$ leaves 0 floating parameters; Minuit fails every constrained fit and `FitDiagnostics` falls back to distance-to-bounds (`[rMin - rHat, rMax - rHat]`).
- **`FITTER_NEW_CROSSING_ALGO=1` (`findCrossingNew`, `lines 557-685`):** Uses quadratic/secant bracketing and stops as soon as `|nll - target| < minTol` (where `minTol` defaults to `--cminDefaultMinimizerTolerance = 0.1` unless overridden by `--setRobustFitTolerance`). At default tolerance `0.1`, this stops up to $\sim 0.1$ away from the true crossing!
- **`v11.1.0` Unsafe C-Cast (`FitterAlgoBase.cc:231`, fixed in `main`):** On `reuseNLL=true`, cast `((CachingSimNLL&)(*nll)).setData(data)` directly without checking dynamic type (UB/crash on non-`combine` backends); `main` fixes this to `nll->setData(data, false)`.

### 3.5 `RobustHesse` Internals (`src/RobustHesse.cc`)

Enabled via `--robustHesse 1` in `FitDiagnostics` and `MultiDimFit` (with optional `--robustHesseLoad` / `--robustHesseSave`):
1. **Per-parameter step calibration (`findBound` + `improveWithBisect`, `RobustHesse.cc:90-245`):** For each floating parameter $p_i$, probes outward geometrically ($\times 2$, up to 100 iterations) then bisects (up to 20 iterations) to find $\Delta p_i^{\pm}$ where $\Delta\text{NLL} \in [0.095, 0.105]$ (target `0.1`).
   - **Boundary Sign Bug (`RobustHesse.cc:124`):** When `closeToHi` is triggered near an upper bound, sets `valHi = boundHi + 1E-7` (`+` instead of `-`), pushing the probe *outside* the upper bound!
2. **3-Point Vandermonde Stencils (`RobustHesse.cc:260-380`):** Evaluates symmetric $(p_i - \delta_-, p_i, p_i + \delta_+)$ or one-sided stencils for diagonal $H_{ii}$ and mixed second derivatives $H_{ij}$. Variables with failed stencils are dropped into `invalidStencilVars_`.
3. **Iterative Negative-Eigenvalue Pruning (`RobustHesse.cc:420-520`):** Diagonalizes the symmetric Hessian `H`. While the minimum eigenvalue $\lambda_{\min} \le 0$ and fewer than `maxRemovalsFromHessian_ = 20` variables have been dropped, removes the **unprotected** variable (POIs are registered via `ProtectArgSet`) with the largest squared component $|v_{\min, i}|^2$ in the most negative eigenvector.
4. **Reinsertion (`RobustHesse.cc:530-590`):** Inverts the reduced positive-definite Hessian to obtain the covariance matrix, then reinserts all dropped/invalid variables with `error = 0` and diagonal covariance `1e-100`.
5. **Interaction with Analytic BB:** Because `CascadeMinimizer::improve()` turns analytic BB OFF on exit (`CascadeMinimizer.cc:323`), `RobustHesse` evaluates finite differences with respect to **all** Barlow-Beeston parameters numerically (increasing $O(N^2)$ evaluations quadratically with the number of `autoMCStats` bins).

---

## 4. Method-by-Method Implementation Truth

### 4.1 `AsymptoticLimits` (`src/AsymptoticLimits.cc`)

- **Defaults:** `--rAbsAcc 0.0005`, `--rRelAcc 0.005`, `--run both` (`observed|expected|blind|both`), `--noFitAsimov 0`, `--qtilde 1`, `--picky 0`, `--strictBounds 0`, `--minosAlgo stepping` (`stepping|bisection|minos|new`), `--newExpected 1`, `--signalStrengthForExpected` (unset), `--cl 0.95`.
- **Asimov Construction (`lines 420-500`):**
  - Default (`--run both|expected`, `--noFitAsimov 0`): builds the **a-posteriori** background-only Asimov dataset by fitting data at $r = 0$ (moving global observables to $\hat{\theta}_0$, clamped to global-obs ranges).
  - `--run blind` or `--noFitAsimov 1`: builds the **pre-fit** nominal Asimov dataset ($\theta = 0$).
  - `--signalStrengthForExpected` $\mu_0$: computes $q_{\mu,A} = q_{\mu,A}(0) - q_{\mu,A}(\mu_0)$ (`lines 479-498`) **without clamping to $\ge 0$** (producing `NaN` in `sqrt` if negative!) and leaks the first `asimovDataset_` pointer when `--run both` (`line 161`).
- **Exact Piecewise Test Statistic & $\text{CL}_s$ Formulas (`lines 332-340`):**
  Let $q_\mu = 2\big[\text{NLL}(\mu, \hat{\hat{\theta}}_\mu) - \text{NLL}(\hat{\mu}, \hat{\theta})\big]$ (set to $0$ if $\hat{\mu} > \mu$), and $q_{\mu,A} = 2\big[\text{NLL}_A(\mu, \hat{\hat{\theta}}_{\mu,A}) - \text{NLL}_A(0, \hat{\theta}_{0,A})\big]$:
  - **When `--qtilde 1` (default, Cowan et al. $\tilde{q}_\mu$):**
    $$p_{\mu} = \begin{cases} 1 - \Phi(\sqrt{q_\mu}) & q_\mu \le q_{\mu,A} \\ 1 - \Phi\!\left(\dfrac{q_\mu + q_{\mu,A}}{2\sqrt{q_{\mu,A}}}\right) & q_\mu > q_{\mu,A} \end{cases}, \qquad 1 - p_b = \begin{cases} 1 - \Phi(\sqrt{q_{\mu,A}} - \sqrt{q_\mu}) & q_\mu \le q_{\mu,A} \\ 1 - \Phi\!\left(\dfrac{q_{\mu,A} - q_\mu}{2\sqrt{q_{\mu,A}}}\right) & q_\mu > q_{\mu,A} \end{cases}$$
  - **When `--qtilde 0` ($q_\mu$, unconstrained lower $\hat{\mu}$):** uses the first branch unconditionally for all $q_\mu \ge 0$.
  - $\text{CL}_s(\mu) = p_\mu / (1 - p_b)$, solving $\text{CL}_s(\mu) = 1 - \text{CL}$ (`0.05` default).
- **Exact Expected Band Quantiles (`lines 180-198`):** Hardcodes the 5 quantiles **`{0.025, 0.16, 0.50, 0.84, 0.975}`** (NOT exact $\Phi(\pm 1) = 0.158655/0.841345$ or $\Phi(\pm 2) = 0.02275/0.97725$!). Solves $q_{\mu,A} = \big[\Phi^{-1}(1 - \alpha_{\text{CL}} \cdot q_{\text{band}}) - \Phi^{-1}(q_{\text{band}})\big]^2$ (with `--newExpected 1` solving $\text{CL}_{s,\text{exp}} = \alpha$ directly: $\Phi(\Phi^{-1}(1 - q_{\text{band}}) - \sqrt{q_{\mu,A}}) / q_{\text{band}} = 1 - \text{CL}$).
- **Search Traps, `rMax` Mutation & Bugs:**
  1. **`rMax` persistent mutation (`lines 551, 572, 626`):** `runLimitExpected()` runs *before* `runLimit()` (in `--run both`) and dynamically expands `r->setMax(rCross * 1.1)` whenever a probe hits or approaches `rMax`; this mutated `rMax` persists into the observed data fit!
  2. **Observed search upper cap (`lines 231-249`):** Doubles step size at most 5 times up to **`32 * (rHat + 3 * rErr)`** (`2^5`). If initial `rMax` is far below the true limit, `rErr` is capped by the narrow range and the search terminates prematurely at the cap!
  3. **Early stopping tolerance (`lines 562, 586`):** Stops as soon as `|here - threshold| < 0.05 * minimizerTolerance` (`0.005` at default tol `0.1`), which grossly distorts low-CL limits (e.g., `--cl 0.2` where the target $\Delta\text{NLL}$ is itself $O(0.01)$).
  4. **BUG (`AsymptoticLimits.cc:507-509`):** Under `--minosAlgo minos`, calls `minim.setErrorLevel(errorlevel)` *before* `minim.minimize()`; `remakeMinimizer()` resets the error level back to `0.5` on the default `combine` backend, returning 68.27% CL instead of 95% CL!
  5. **`main` delta (`da79bd4`):** Removes `r` from `fitStartParams` saved inside `getCLs()` so subsequent `r` probes don't get pulled back, and adds `ConstantCategoriesGuard` + `utils::getAllParameters`.

### 4.2 `Significance` (`src/Significance.cc` & `src/ProfiledLikelihoodRatioTestStatExt.cc`)

- **Defaults:** `--bruteForce 0`, `--tries 1`, `--maxRelDeviation 0.05` (**BUG `Significance.cc:58`:** overwritten by `maxOutlierFraction_` = **`0.25`**!), `--uncapped 0`, `--signalForSignificance 0.0`, `--useMinos 0`, `--pvalue 0`.
- **Formula & Sign Convention (`Significance.cc:240-350`, `ProfiledLikelihoodRatioTestStatExt.cc`):**
  - Default (`--uncapped 0`): forces `r->setMin(signalForSignificance_)` (`0` default), uses `ProfiledLikelihoodTestStatOpt` in `oneSidedDef` mode:
    $$q_0 = \begin{cases} 2\big[\text{NLL}(\mu_0, \hat{\hat{\theta}}_{\mu_0}) - \text{NLL}(\hat{\mu}, \hat{\theta})\big] & \hat{\mu} \ge \mu_0 \\ 0 & \hat{\mu} < \mu_0 \end{cases}, \qquad Z = \sqrt{q_0}$$
  - `--uncapped 1`: leaves `rMin` unchanged (user **must** pass negative `--rMin` to allow $\hat{\mu} < \mu_0$) and switches to `signFlipDef` mode:
    $$q_0^{\text{signed}} = \operatorname{sgn}(\hat{\mu} - \mu_0)\, 2\big[\text{NLL}(\mu_0, \hat{\hat{\theta}}_{\mu_0}) - \text{NLL}(\hat{\mu}, \hat{\theta})\big], \qquad Z = \operatorname{sgn}(\hat{\mu} - \mu_0)\sqrt{|q_0^{\text{signed}}|}$$
  - `--pvalue 1`: stores $p = \Phi(-Z)$ (`normal_cdf_c(Z)`) instead of $Z$ in `limit`.
- **Critical Bugs:**
  1. **Discovery Zeroing Bug (`ProfiledLikelihoodRatioTestStatExt.cc:242`):** When the constrained fit achieves a lower NLL than the initial unconstrained fit (`thisNLL - nullNLL < -0.02`), Combine refits unconstrained from the constrained minimum, then executes:
     ```cpp
     if (bestFitR > initialR && oneSided_ == oneSidedDef) thisNLL = nullNLL;
     ```
     This check is valid only for upper-limit mode (`initialR > 0`), NOT discovery mode (`initialR == 0`, missing `initialR != 0 &&`)! Recovering a true positive signal minimum after a failed initial unconstrained fit **silently zeroes the discovery significance**.
  2. **Segfault in `nllutils::robustMinimize` (`ProfiledLikelihoodRatioTestStatExt.cc:462-464`):** When `DEBUG_MINIM == 0` (default), `res` is left `nullptr`, yet on retry (`tries > 0`) `line 462` dereferences `res->edm()`!
  3. **OOB Median Bug (`Significance.cc:158`):** With `--tries N > 1` and even `N`, computes `0.5 * (limits[n/2] + limits[n/2 + 1])` (out-of-bounds read for `N == 2`, biased high for all even `N`).
  4. **`main` delta (`ae2bfdb`):** Extracts shared `nllutils::createOrReuseNLL` / `minimizeNLL`, generalizes to `SimNLLBase`, adds `ConstantCategoriesGuard` to `upperLimitWithMinos`.

### 4.3 `HybridNew`, `ToyMCSamplerOpt` & `AsimovUtils`

#### `HybridNew` (`src/HybridNew.cc`, 1759 lines)

- **Test Statistics (`--testStat`, `HybridNew.cc:170-235`):**

| `--testStat` Value (Case-Insensitive Aliases) | Underlying Class | Mathematical Definition (as stored in `HypoTestResult`: **NO factor of 2!**) |
|---|---|---|
| `LEP` | `SimplerLikelihoodRatioTestStatOpt` | $\ln\frac{L(\mu=0, \theta_0)}{L(\mu, \theta_0)} = \text{NLL}(\mu, \theta_0) - \text{NLL}(0, \theta_0)$ (no profiling!) |
| `TEV` | `ProfiledLikelihoodTestStatOpt` (`twoSidedDef`, `r` fixed at $0$ vs $\mu$) | $\text{NLL}(\mu, \hat{\hat{\theta}}_\mu) - \text{NLL}(0, \hat{\hat{\theta}}_0)$ |
| `LHC` (alias: `Atlas`, `LHC-limits`) | `ProfiledLikelihoodTestStatOpt` (`oneSidedDef`, `r >= 0`) | $\begin{cases} \text{NLL}(\mu, \hat{\hat{\theta}}_\mu) - \text{NLL}(\hat{\mu}, \hat{\theta}) & 0 \le \hat{\mu} \le \mu \\ 0 & \hat{\mu} > \mu \end{cases}$ |
| `LHCFC` (alias: `ProfileFC`) | `ProfiledLikelihoodTestStatOpt` (`twoSidedDef`, `r >= 0`) | $\text{NLL}(\mu, \hat{\hat{\theta}}_\mu) - \text{NLL}(\hat{\mu}, \hat{\theta})$ with $\hat{\mu} \ge 0$ (two-sided Feldman-Cousins) |
| `Profile` (alias: `PL`, `LHC-significance`) | `ProfiledLikelihoodTestStatOpt` (`oneSidedDef` / `signFlipDef` if `--uncapped`) | $\text{NLL}(\mu_0, \hat{\hat{\theta}}_{\mu_0}) - \text{NLL}(\hat{\mu}, \hat{\theta})$ (discovery; 0 if $\hat{\mu} < \mu_0$) |
| `MLZ` | `BestFitSigmaTestStat` | $\hat{\mu}$ (unconstrained best-fit POI) |

> **Critical Factor-of-2 Convention:** `ProfiledLikelihoodTestStatOpt::Evaluate()` returns $\Delta\text{NLL} = \frac{1}{2} q_\mu$, **not** $q_\mu = 2\Delta\text{NLL}$! All `HypoTestResult` distributions saved in `--grid` files store $\frac{1}{2} q_\mu$ (consistent between data and toys, so $p$-values are unaffected, but external readers expecting $q_\mu$ must multiply by 2).

- **Rules & Frequentist/Hybrid Presets:** `--rule CLs` (default) or `CLsplusb`; `--LHCmode LHC-limits` sets `--testStat LHC --generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1 --rule CLs`; `--LHCmode LHC-significance` sets `--testStat Profile --rule CLsplusb --significance 1`.
- **Convergence Criterion (`v11.1.0` vs `main` commit `684754e`):**
  - `v11.1.0` (`line 65`): `--rAbsAcc 0.1`, `--rRelAcc 0.005`; converged if `err < std::max(rAbsAcc, rRelAcc * limit)` (**OR-logic**—whichever is looser!).
  - `main` (`684754e`): changes default `--rAbsAcc 0.0` and introduces `limitAccuracy(limit)` using **`std::min(absReq, relReq)`** (**AND-logic** when both $> 0$, breaking compatibility with scripts expecting the old loose `0.1` absolute floor!).
- **Confirmed `HybridNew` Bugs:**
  1. **OOB index caps (`HybridNew.cc:1235, 1323`):** Caps interpolation index at `grid_.size()` instead of `grid_.size() - 1`.
  2. **Missing braces double-committing FC upper endpoints (`HybridNew.cc:557`):** `else` branch lacks `{ ... }`, unconditionally committing upper endpoints twice.
  3. **FC spline uncertainty off by $\sqrt{50}$ (`HybridNew.cc:1706`):** Computes `TMath::Sqrt(rms) / 50` instead of `TMath::Sqrt(rms / 50)` (actually standard deviation of 50 spline toys should be `sqrt(rms)` — dividing by 50 underestimates by $50\times$ or $\sqrt{50}\times$!).
  4. **Misleading plot title (`HybridNew.cc:616`):** Prints `"target CLs = 95%"` instead of `5%` (`1 - cl`).
  5. **Shadowed `factorizedPdf_s/b` (`HybridNew.cc:932-933`):** Local `std::unique_ptr` shadows member variables, breaking cleanup/caching.
  6. **Broken `updateGridData` "smart" mode (`HybridNew.cc:1599, 1612, 1671`):** Still updates skipped grid points; `useGrid` bitmask ignores bit 1.

#### `ToyMCSamplerOpt` (`src/ToyMCSamplerOpt.cc`) & `AsimovUtils` (`src/AsimovUtils.cc`)

- **Binned Toy Generation (`ToyMCSamplerOpt.cc:297-380`):** By default (`TMCSO_GenBinned=0`), does **not** call RooFit's `generateBinned()`. Instead, `generateWithHisto()` creates a histogram of expected bin yields via `pdf->createHistogram(...)` and draws independent Poisson counts per bin. **Bug in `v11.1.0` (fixed in `main` commit `ea37fee`):** `createHistogram` omitted `RooFit::Scaling(false)`, distorting variable-width bin toy rates!
- **Stochastic Asimov Trap (`ToyMCSamplerOpt.cc:155, 420-450`):** With `TMCSO_AdaptivePseudoAsimov=1` (default ON!), unbinned/high-bin-count channels satisfying `nbins > 5000 && nev < 0.01 * nbins` silently switch to MC-randomized pseudo-Asimov datasets.
- **`AsimovUtils.cc` Quirks:**
  - `needsFit &= true;` (`AsimovUtils.cc:45, 51`): completely useless no-op (likely intended `|= true`).
  - `asimovDatasetWithFit` (`lines 60-140`): sets global observables via `rrv->setVal(nuis->getVal())`, which silently **clamps** to each global observable's `[min, max]` range (e.g., a `gmN` with $N=2$ clamps its global observable at `24` even if the fitted nuisance reached `38`, leaving the resulting Asimov dataset's own MLE away from $r=0$).

### 4.4 `FitDiagnostics` (`src/FitDiagnostics.cc`, 1436 lines)

- **Execution Sequence:**
  1. **Pre-fit (`lines 175-257`):** Loads `"toyGenSnapshot"`, sets `r = preFitValue_` (`1.0` default), runs `getNormalizations(..., ToySampler(nuisancePdf, nuis), ..., "_prefit")` (drawing `--numToysForShapes 200` pre-fit nuisance toys directly from `nuisancePdf`, **not** from `res_prefit`!), fills `tree_prefit`. Then reloads `"clean"`, builds `simNuisancePdf` from `nuisancePdf`, minimizes & runs Hesse to save `nuisances_prefit_res` (`RooFitResult`) and `nuisances_prefit` (`RooArgSet`).
     - **`v11.1.0` Pre-fit Regressions & `main` Fixes (`1b40285`, `6983f28`):** `v11.1.0` (`lines 212-222`) deliberately overrode `Combine::nllBackend()` to non-`"combine"`, dropping `extraConstraints` and failing on flat `RooUniform` (`lnU`/`shapeU`) constraints! `main` `1b40285` + `6983f28` restore the `"combine"` backend for `nuisances_prefit_res`, exclude `RooUniform` terms from the constraint list, and freeze any nuisance not constrained by the remaining terms. Note: if a `constr` line depends on a POI, `r` still floats during the pre-fit minimization!
     - **Why `autoMCStats` pre-fit shapes shift $\sim 2\times 10^{-5}$ (`combine_fit_baseline.md:430`):** Without `autoMCStats`, channels use `RooAddPdf` (`FitDiagnostics.cc:607-625`) where `ns.norm = coeff` directly. With `autoMCStats`, channels use `RooRealSumPdf` + `CMSHistErrorPropagator` (`lines 627-667`) where `ns.norm = RooProduct(CMSHistFuncWrapper::createIntegral, coeff)` and shapes are sampled via `TH1F` `createHistogram` (without `RooFit::Scaling(false)` in `v11.1.0`, fixed in `main` `ea37fee`), introducing `TH1F` float + `CropUnderflows(1e-9)` + bin-width rescaling drift of $O(10^{-5})$ relative to exact card rates.
  2. **Background-only fit (`fit_b`, `lines 265-391`):** Freezes first POI at `0.0` (or custom `--setParameters` value if `--customStartingPoint`). Creates NLL once (`currentToy_ < 1`), evaluates `nll0 = nll->getVal()`, runs `doFit(..., hesse=true, reuseNLL=true)`, optionally replaces `res_b` with `RobustHesse`, records `nll_bonly_ = nll->getVal() - nll0`.
     - If `covQual < 3` and `!robustHesse_` and `!ignoreCovWarning_`, silently disables `--saveWithUncertainties` (`line 320`)!
  3. **Signal+Background fit (`fit_s`, `lines 395-561`):** Reloads `"clean"` (unless `--reuseParams`), floats `r` starting at `preFitValue_`, runs `doFit(..., hesse=!noErrors_, reuseNLL=true)`, optionally runs `RobustHesse`, records `nll_sb_ = nll->getVal() - nll0`.
     - **Why minimized FCN / `nll_min` is slightly negative (e.g. `-2.92406e-05` on `shapes * * FAKE`):** Because `CachingSimNLL` subtracts `constantZeroPoint_` at construction and `CascadeMinimizer::improveOnce()` calls `setZeroPoint()` at the starting point (`FCN = 0.0`), **and** `nll_sb_ = nll->getVal() - nll0` subtracts the pre-fit `nll0`, *any* likelihood improvement from the initial point yields a negative FCN and negative `nll_min`!
     - **Boundary fallback for `loErr`/`hiErr` (`lines 511-512`):** Whenever `|loErr| < 0.001 * maxError` or `|hiErr| < 0.001 * maxError` (including **always** under `--robustHesse 1`, because `RobustHesse::GetRooFitResult` sets no asymmetric Minos errors!), `FitDiagnostics` overwrites the interval with the distance to parameter bounds (`r - rMin` / `rMax - r`).
- **Shape/Covariance Extraction Bugs (`getNormalizations`, `lines 670-1215`):**
  1. **`main` commit `34823b7` (`CMSHistSum`):** `v11.1.0` `getShapesAndNorms` only unpacks `CMSHistErrorPropagator`, completely missing `--use-histsum` (`CMSHistSum`) channels! Fixed in `main` via `CMSHistSum::wrapperList()`.
  2. **Biased variance & central-value MSD:** Divides toy sums by `ntoys` (not `ntoys - 1`), and accumulates squared deviations around the *central* (non-toy) bin value rather than the toy mean for per-bin shapes, `total_covar`, and `overall_total_covar` (causing positive bias when toy distributions are skewed, e.g., log-normal or Poisson `gmN`).
  3. **Signal-only channel segfault (`FitDiagnostics.cc:857`):** Dereferences `bkgByCh[h->first]->GetBinContent(...)` unconditionally when filling overall histograms, segfaulting if any channel has zero background processes!
  4. **Hardcoded `"CMS_channel"` (`line 692`)** when slicing data histograms.
  5. **Off-by-one toy guard (`line 167`):** `if (currentToy_ > 1 && saveShapes_)` asserts only on the *3rd* toy, permitting `-t 2 --saveShapes` (corrupting/overwriting shape directories).

### 4.5 `MultiDimFit` (`src/MultiDimFit.cc`, 1223 lines; `src/RandStartPt.cc`)

- **Algorithms (`--algo`):** `none` (default, best fit only), `singles`, `cross`, `contour2d`, `random`, `fixed`, `impact`, `grid`, `stitch2d` (**dead no-op—body completely commented out!**).
- **`quantileExpected` Sentinel Table (`limit` TTree):**

| `--algo` | Row Meaning | `quantileExpected` Value | `deltaNLL` / Notes |
|---|---|---|---|
| *(all)* | Best-fit row (row 0) | **`-1.0`** | `0.0` (reference NLL; all subsequent rows subtract this) |
| `singles` | 68% CL low / high endpoints | **`-0.32`** (low), **`+0.32`** (high) | Computed via Minos or `--robustFit 1` (`0.494473` vs `0.5`) |
| `singles` (`--cl` or 95%) | 95% CL low / high endpoints | **`-0.05`** (low), **`+0.05`** (high) | Optional secondary crossing if requested |
| `impact` | Both low and high NP shifts | **`+0.32`** (both!) | No boundary fallback (`0.0` if Minos/crossing fails) |
| `grid` / `fixed` / `random` | Converged scan point | $1 - F_{\chi^2_{n_{\text{dim}}}}(2\Delta\text{NLL})$ | $n_{\text{dim}} = n_{\text{POI}} + n_{\text{otherFloatingPOI}}$ |
| `grid` | Failed minimization / invalid NLL | **`0.0`** | `deltaNLL = 9990` (1D) or `9999` (2D/ND) |
| `fixed` | Failed toy fit | *(row omitted!)* | Keeps best-fit `-1` row, drops fixed-point row (misaligns toy trees!) |

- **Confirmed `MultiDimFit` Bugs & Quirks:**
  1. **`--algo impact` multi-`-P` bug (`MultiDimFit.cc:549`):** Freezes `poiVars_[i]` inside the loop over `-P` parameters and **never unfreezes it** at loop end, corrupting all subsequent parameters when multiple `-P` targets are passed in one invocation!
  2. **`--saveFitResult` silently ignored** for all `--algo` values except `none` and `singles`.
  3. **`--robustHesse 1` ignores `--out` (`line 264`)**, writing `robustHesse<name>.root` to the current working directory.
  4. **`-P` non-POI bound restoration (`MultiDimFit.cc:321`):** When scanning a nuisance via `-P <nuis>`, `initOnce()` clears its `"optimizeBounds"` attribute and restores `"optimizeBoundRange"` so the scan grid has finite bounds!
  5. **`RandStartPt.cc` (`--startFromPreFit` / `--randStart`):** Draws uniform random starting points inside `[min, max]` (skipping unbound parameters) to escape local minima.

### 4.6 `GoodnessOfFit` (`src/GoodnessOfFit.cc`, 458 lines)

- **`--algo saturated` (`lines 122-240`):**
  - Factorizes constraints out of `mc_s->GetPdf()` via `utils::factorizePdf()`.
  - For every channel $c$, constructs a saturated channel PDF `makeSaturatedPdf()` wrapping observed counts into a `RooDataHist` $\to$ `RooHistPdf` normalized by `RooConstVar(data.sumEntries())` inside a `RooAddPdf` (exact Baker-Cousins saturated Poisson likelihood $\hat{\mu}_{ci} = n_{ci}$).
  - Re-attaches all auxiliary `constraints` (`RooProdPdf`), transfers `channelMasks` (`line 172`), creates `nominal_nll` and `saturated_nll`, minimizes **both** (`minimn` and `minims`—so constrained nuisances that are frozen away from their global observables or capped by bounds contribute identically to both NLLs and cancel!), calls `clearConstantZeroPoint()` on both, and returns:
    $$q_{\text{sat}} = 2\big[\text{NLL}_{\text{nominal}}(\hat{\boldsymbol{\mu}}, \hat{\boldsymbol{\theta}}) - \text{NLL}_{\text{saturated}}(\hat{\boldsymbol{\theta}}_{\text{sat}})\big]$$
  - **Zero-nuisance failure mode:** When a model has 0 nuisances (`withSystematics = false`), `constraints` is empty: (a) `saturated_nll` has **zero floating parameters**, yet `GoodnessOfFit.cc:215` calls Minuit (`minims.minimize()`) on it; (b) `CachingSimNLL::setup_()` releases `factorizedPdf_` to `nullptr`, printing `"PDF didn't factorize!"` and dropping zero-weight bins from `nominal_nll` (`CachingNLL.cc:971,1124`).
- **`--algo KS` and `--algo AD` (`lines 245-458`):**
  - Fits nominal model first (unless `--fixedSignalStrength`), builds cumulative distribution functions from model histograms vs. empirical data CDF per channel.
  - **Quirk (`GoodnessOfFit.cc:305, 438`):** For multi-channel models, **sums** per-category KS statistics (`std::accumulate`) rather than taking the maximum (the `max_element` line is commented out at `line 438`!).
  - **`v11.1.0` Bugs Fixed on `main`:**
    - `53243d9`: `v11.1.0` indexed `datasets[i]` assuming `data.split()` preserves `binNames_` order (corrupting multi-channel KS/AD when ordering differs); `main` matches datasets by category name.
    - `5c37300`: `v11.1.0` `AD` produced `NaN` when `current_cdf_val == 0`; `main` returns `+inf` when `cdf <= 0 && edf > 0`.

### 4.7 `ChannelCompatibilityCheck` (`src/ChannelCompatibilityCheck.cc`)

- Inherits `FitterAlgoBase` (calls `optimizeBounds()`!).
- Clones `RooSimultaneous` into `newsim`, replacing POI `r` in each channel (or substring group `-g`) via `RooCustomizer` with `_ChannelCompatibilityCheck_<r>_<label>` (bounded by `--rMin`/`--rMax`).
- Runs `doFit()` on nominal (`sim`) and freeform (`newsim`), calls `clearConstantZeroPoint()` on both, and returns $q_{\text{compat}} = 2(\text{NLL}_{\text{nominal}} - \text{NLL}_{\text{freeform}})$.
- **Bug in `v11.1.0` (fixed in `main`):** Forgot to copy `extraConstraints()` and `channelMasks()` from `RooSimultaneousOpt` to `newsim`, silently dropping channel masks and `autoMCStats`/extra constraints in the freeform fit! `main` fixes both and generalizes `CachingSimNLL` $\to$ `SimNLLBase`.

### 4.8 `FeldmanCousins` (`src/FeldmanCousins.cc`), `BayesianSimple` (`src/BayesianFlatPrior.cc`), `BayesianToyMC` (`src/BayesianToyMC.cc`), `MarkovChainMC` (`src/MarkovChainMC.cc`), `GenerateOnly` (`src/GenerateOnly.cc`)

| Method | Key Implementation & Defaults | Verified Bugs / Traps |
|---|---|---|
| **`FeldmanCousins`** (`91` lines) | Thin wrapper around `RooStats::FeldmanCousins` (`--nPoints 10`, `--nToys 50`, `--rMin`/`--rMax`). Uses `ProfiledLikelihoodTestStatOpt` (`twoSidedDef`). | Very slow; superseded by `HybridNew --LHCmode LHC-feldman-cousins`. Never calls `optimizeBounds`. |
| **`BayesianSimple`** (`BayesianFlatPrior.cc`, `81` lines) | Wraps `RooStats::BayesianCalculator` (`SetLeftSideTailFraction(0)`). Default `--maxDim 4`. Auto-doubles `rMax` if `limit >= 0.5*rMax` (fails if `rMax/orig > 20`). | Throws if `dim >= maxDim_` (so default max is 3 params, not 4!). Leaves `limitErr = 0`. `verbose > 200` tries to write `plots/bc_plot.png`. |
| **`BayesianToyMC`** (`216` lines) | Defaults: `--integrationType toymc`, `--numIters 1000`, `--tries 1`, `--hintSafetyFactor 5.`. Calls `CachingSimNLL::forceUnoptimizedConstraints()` for `toymc`. Supports `--significance` Bayes Factor (and `--twoPoints`). | **Bug 1 (`line 107`):** `limitErr` divides by `tries_` *twice* (`sqrt((sum2/N - mean^2)/((N-1)*N))`), underestimating SEM by $\sqrt{N}$! **Bug 2 (`lines 212-213`):** Bayes-factor `err` divides by `numIters_` instead of `tries_ * numIters_`, inflating error by `tries_`! **Bug 3 (`line 185`):** Segfaults if `withSystematics` is true with 0 constraints (`nuisancePdf == nullptr`). |
| **`MarkovChainMC`** (`580` lines + `TestProposal.cc`) | Defaults: `--proposal ortho` (`TestProposal`: toroidal wrapped Gaussian step along 1 random param + all POIs with width `(max-min)/5`), `-i 10000`, `--tries 10`, `-b 200`, `--burnInFraction 0.25`, `--adaptiveBurnIn 0`, `--adaptiveTruncation 1`. | **Bug 1 (`lines 323-332`):** Applies `--adaptiveBurnIn` and `--burnInFraction` to `oldInterval`, then deletes it with `mcInt.reset(newInterval)`—both flags are **completely dead** in `runOnce()`! **Bug 2 (`lines 275-278`):** Sets `ph.SetUpdateProposalParameters` & `ph.SetUniformFraction` *after* `ph.GetProposalFunction()` (dead!). **Bug 3 (`lines 355, 383`):** OOB even-count median `limits[num/2 + 1]`. **Bug 4 (`lines 384-389`):** Outlier swap loop only checks `limits[0]`, corrupting `truncatedMeanFraction` for `noutl >= 2`. **Bug 5 (`line 526`):** `guessBurnInSteps` returns `-1` if no step exceeds `5*sqrt(2*NDF)`. |
| **`GenerateOnly`** (`21` lines) | No-op `run()` returning `true`; relies on `Combine.cc`'s `-t` / `--saveToys` toy/Asimov loop. | Zero computation of its own; never calls `optimizeBounds`. |

---

## 5. Doc-vs-Code Discrepancies & Phase 1–2 Verification Ticket Resolution

### 5.1 Major Doc-vs-Code Discrepancies

1. **`--X-rtd MINIMIZER_analytic` in CMS Combine docs/tutorials:** Documented everywhere as the flag to enable analytic Barlow-Beeston; **does not exist in C++**. Analytic BB is ON by default; only `MINIMIZER_no_analytic` exists.
2. **Minos / `--robustFit 1` 68% CL definition:** Docs describe Minos and `--robustFit 1` as interchangeable 1$\sigma$ ($\Delta\text{NLL} = 0.5$) intervals; in code, `--robustFit 1` targets `0.494473` (68.00% CL), while Minos targets `0.500000` (68.27% CL) on default `combine` backend and silently switches to `0.494473` under `MINIMIZER_no_analytic` or `v11.1.0` RooFit backends.
3. **`--cminSetZeroPoint 0`, `--cminPreScan`, `--cminSingleNuisFit`, `--hintStatOnly`, `--algo stitch2d`, MCMC `--burnInFraction`/`--adaptiveBurnIn`/`--updateProposalParams`/`--propHelperUniformFraction`:** All exposed in `--help` / docs, all silently ineffective or dead in `v11.1.0`.
4. **Expected band quantiles in `AsymptoticLimits`:** Commonly described as $\pm 1\sigma / \pm 2\sigma$ ($\Phi(\pm 1, \pm 2)$); hardcoded to `{0.025, 0.16, 0.50, 0.84, 0.975}`.
5. **RooFit `--nllbackend cpu|codegen` parity:** Marketed as drop-in replacements for `CachingSimNLL`; silently drop `--setParameters mask_<ch>=1` channel masks in **both** `v11.1.0` and `main`, and lack analytic BB.
6. **`GoodnessOfFit --algo KS` multi-channel combination:** Sums per-channel KS statistics rather than taking the maximum.
7. **`HybridNew` `HypoTestResult` scale:** Stores $\Delta\text{NLL} = \frac{1}{2}q_\mu$, missing the textbook factor of 2.

### 5.2 Resolution of Phase 1–2 Verification Tickets

| Ticket Origin | Question / Hypothesis | Verified Code Truth (`v11.1.0` & `main`) | Status |
|---|---|---|---|
| `[1A]` `AsymPow` / `logKappaForX` | Confirm exact piecewise formula & $\|\theta\| = 0.5$ boundary | Verified in `interface/CombineMathFuncs.h:100-131`: exact boundary `abs(theta) >= 0.5`, quintic smooth step $h(2\theta) = \frac{1}{8}(2\theta)(3(2\theta)^4 - 10(2\theta)^2 + 15)$. | **Resolved** |
| `[1A]` `AsymptoticLimits` formulas & bounds | Confirm $\tilde{q}_\mu$ vs $q_\mu$, band quantiles, `signalStrengthForExpected`, `rMax` mutation, `32*(rHat+3*err)` cap | All confirmed verbatim (`AsymptoticLimits.cc:180-198, 231-249, 332-340, 479-498, 551, 572, 626`). Bonus bugs: `--minosAlgo minos` resets `UP=0.5` (`507-509`), `signalStrengthForExpected` unclamped `sqrt` + memory leak (`161, 479-498`). | **Resolved** |
| `[1A]` `Significance` `--uncapped` | Verify sign/formula & `rMin` interaction | `--uncapped 0` forces `rMin = signalForSignificance_`; `--uncapped 1` leaves `rMin` untouched and uses `signFlipDef`. Bonus critical bugs: `ProfiledLikelihoodRatioTestStatExt.cc:242` discovery zeroing & `462` null deref. | **Resolved** |
| `[1A]` `HybridNew` `--testStat` & `684754e` | Enumerate all `--testStat`, factor-of-2, `main` AND-convergence | All 6 test statistics enumerated (`LEP`, `TEV`, `LHC`/`Atlas`, `LHCFC`, `Profile`/`PL`, `MLZ`); confirmed factor-of-2 absent in `HypoTestResult`; confirmed `684754e` switches to `rAbsAcc=0.0` + `std::min` AND-convergence. | **Resolved** |
| `[1A]` & `[worker_2c]` `GoodnessOfFit` saturated | Verify $L_S$ construction & zero-nuisance failure | `GoodnessOfFit.cc:122-240`: per-channel `RooHistPdf` + `RooConstVar(N)` + re-attached `constraints` + `channelMasks`, `clearConstantZeroPoint()`. Zero-nuisance fails via 0-param Minuit minimization + `CachingSimNLL` `factorizedPdf_=nullptr` dropping zero-weight bins. | **Resolved** |
| `[1A]` & `[worker_1b]` `0.494473` vs `0.5` & `optimizeBounds` | Confirm exact threshold switch & per-method `optimizeBounds` | Fully resolved (`FitterAlgoBase.cc:242-246`, `CascadeMinimizer.cc:257-325`; `main` `175,336`): `remakeMinimizer()` resets `0.494473` $\to$ `0.5` on `CachingSimNLL` (`!MINIMIZER_no_analytic`), while `MINIMIZER_no_analytic` and RooFit backends (`cpu`/`codegen`/`legacy` in both `v11.1.0` and `main`) preserve `0.494473`. Only `FitDiagnostics`, `MultiDimFit`, `ChannelCompatibilityCheck` call `optimizeBounds`. | **Resolved** |
| `[worker_1b]` Analytic BB & `SimpleGaussianConstraint` | Verify `bb_.gobs` caching, channel masks, `dynamic_cast<RooGaussian*>` | `CMSHistErrorPropagator.cc:216-261`: `SimpleGaussianConstraint : public RooGaussian` so `dynamic_cast` succeeds; `bb_.gobs` is refreshed between `improve()` calls because exit calls `setAnalyticBarlowBeeston(false)` (stale only on exception). `CachingSimNLL` skips masked channels before running BB (`CachingNLL.cc:1025`). | **Resolved** |
| `[worker_1b]` Zero-weight bins & `setData()` | Verify `ADDNLL_ROOREALSUM_BASICINT` / `KEEPZEROS` & `setData()` | Both must be `1` for `splitWithWeights` to retain empty bins for `basicIntegrals_` (`CachingNLL.cc:765,989,1124`). `CMSHistErrorPropagator::setData()` zero-fills all bins then assigns `data_[idx] = weight` (`lines 506-517`). | **Resolved** |
| `[worker_1b]` `CropUnderflows(1e-9)` & `960061b`/`8c96306` | Compare `FastVerticalInterpHistPdf2` vs `CMSHistFunc` & check sentry fixes | `FastVerticalInterpHistPdf2` renormalizes *after* `CropUnderflows(1e-9)` (`VerticalInterpHistPdf.cc:522-535`); `CMSHistFunc`/`CMSHistSum` do **not** (`CMSHistFunc.cc:612`). Commits `960061b`/`8c96306` on `main` fix morphing sentry tracking after workspace copy/redirection. | **Resolved** |
| `[worker_1b]` `--nllbackend` parity (`cf375fc`) | Verify channel masks, `CMSHistSum`, codegen | `main` `cf375fc` (`ChannelSumNLL`) adds `extraConstraints`, `ignoreConstraint`, `RooMultiPdf` penalty/masking, and summed codegen gradients, **but still silently drops user `channelMasks`!** `CMSHistSum` shape unpacking added in `main` `34823b7`. | **Resolved** |
| `[worker_1b]` `FitDiagnostics` `nuisances_prefit_res` | Verify `1b40285`/`6983f28` handling of flat/gmN/BifurGauss | Confirmed: `main` `1b40285` + `6983f28` restore `"combine"` backend, strip `RooUniform` (`lnU`/`shapeU`/`unif`) from prefit NLL, and freeze nuisances unconstrained by remaining terms; `gmN` & `RooBifurGauss` stay in prefit fit. | **Resolved** |
| `[1C]` `CMSHistFunc` `FAST_VERTICAL_MORPH` & `CMSHistSum::injectExternalMorph` | Verify skipped `external_morph_` & line 772 OOB bug | **Both bugs confirmed verbatim** (`CMSHistFunc.cc:563-574,613`; `CMSHistSum.cc:770-775`). | **Resolved** |
| `[1C]` `Combine.cc:609` `ignoreConstraint` | Verify across `CachingSimNLL` & `ChannelSumNLL` | Respected in `CachingSimNLL` and `main`'s `ChannelSumNLL` (both call `utils::factorizePdf`); **silently dropped** in `v11.1.0` non-`combine` backends and `main` with `SIMNLL_ROOFIT_MONOLITHIC=1`. | **Resolved** |
| `[worker_1d]` `585471a` regex/param parsing | Verify `Combine.cc`/`utils.cc` consolidation | Confirmed (`git show 585471a`): unifies `rgx{}`/`var{}`/`file{}` parsing, fixes null-derefs (`all`, `allConstrainedNuisances`, `^group`), enables `--setParameterRanges rgx{...}=-inf,inf`, fixes missing-brace infinite loop. | **Resolved** |
| `[2B]` Slightly negative FCN `-2.92406e-05` | Explain negative FCN on `shapes * * FAKE` in `FitDiagnostics` | Caused by `CachingAddNLL::constantZeroPoint_` + `CascadeMinimizer::setZeroPoint()` (starts Minuit at `FCN = 0.0`) and `nll_sb_ = nll->getVal() - nll0`; any NLL improvement from pre-fit yields negative FCN/`nll_min`. | **Resolved** |
| `[2D]` `CombineMathFuncs.h:442` `parametricHistIntegral` | Inspect empty morphs & integral bugs | Empty `nMorphs==0` is safe even when `morphCoeffs != nullptr`, **but** `line 456` erroneously divides by `fullSum` solely in the single-bin sub-range branch, `338/392` lack `parVal==0` guards, and `CombineCodegenImpl.cxx:268-270` double-emits `code.str()`. | **Resolved** |

---

## 6. Capability-Gap Table vs. `combine-fit` `v0.3.2`

Grounded directly in the read-only `combine-fit` `v0.3.2` baseline snapshot (`combine_fit_baseline.md`):

| Combine Feature / Method | Status in `combine-fit v0.3.2` | Grounded Comparison Notes |
|---|---|---|
| **Binned Poisson Likelihood + Constraints** (`lnN`, asym `AsymPow`, `lnU`, `gmN`, `param`, `rateParam`, `extArg`, `flatParam`) | **Covered** | Exact match to `CombineMathFuncs.h::logKappaForX`, Poisson extended NLL, and explicit global observables. |
| **Shape Morphing (`shape`, `shapeN`, `shapeU`, `shape?`)** | **Covered** | Vertical 1D histogram morphing implemented; **Intentionally Divergent** on empty bins (`0` instead of `CropUnderflows(1e-9)`). |
| **Analytic Barlow-Beeston-Lite (`autoMCStats`) + Per-Process Poisson/Gaussian** | **Covered** | Closed-form analytic profiling matching Combine; `combine-fit` keeps exact pre-fit rates rather than Combine's ~`2e-5` `CMSHistFuncWrapper` drift. |
| **Analytic Gradients / Hessians** | **Intentionally Divergent** (Superior) | Full exact analytic gradient & Hessian in Rust (`src/lbfgs.rs` + Newton), vs. Combine's Minuit2 finite-difference default or incomplete ROOT Clad `codegen` (which drops channel masks and has 2D/`RooParametricHist` bugs). |
| **Method-Dependent Bounds (`optimizeBounds` vs. Kept `[-7, 7]`/`[-4, 4]`)** | **Covered** | `combine-fit combine` matches Combine's per-method bound rules; native commands (`fit`, `limits`, `significance`) intentionally run unbound (`Intentionally Divergent`). |
| **`--X-rtd` Runtime Defines** | **Intentionally Divergent** (Partial emulation) | `combine-fit combine` parses `atoi` values identically, honors `MINIMIZER_no_analytic` (including the `0.494473` vs `0.5` split!), ignores perf-only defines, and explicitly errors on semantic-changing unknown/unsupported defines (`OPTIMIZE_BOUNDS=0`, `UNBOUND_GAUSSIANS=1`, `ADDNLL_ROOREALSUM_BASICINT=0`, `KEEPZEROS=0`). |
| **`CascadeMinimizer` / Minimizer Tolerance (`0.1`) & Fallbacks** | **Intentionally Divergent** | Validates Combine minimizer names/syntax, but runs L-BFGS-B + Newton (+ optional multi-start `--starts N`) to full precision rather than reproducing Minuit `tol=0.1` early stopping or `exit(0)` bugs. |
| **`RobustHesse` (`--robustHesse 1`)** | **Covered** | `src/robust_hesse.rs` implemented and matches Combine's `FitDiagnostics` behavior (including `rErr` and interval fallback behavior). |
| **`--robustFit 1` (`0.494473` Crossing)** | **Covered** | Matches `0.494473` crossing target (including 0-nuisance boundary fallback), solving to full precision rather than reproducing `FITTER_NEW_CROSSING_ALGO` `0.1` slop. |
| **`AsymptoticLimits`** | **Covered** | Exact $\tilde{q}_\mu$ CLs, a-posteriori/pre-fit Asimov, band quantiles, and `combine` mode's `rMax` mutation tracking; intentionally solves crossings to `1e-6` instead of stopping at `0.05*tol` or `32*(rHat+3*err)` cap. |
| **`Significance`** | **Covered** | Exact $\sqrt{2\Delta\text{NLL}}$ observed & expected (`-t -1 --expectSignal 1`). Missing: `--uncapped 1` (negative `r` currently refused), `--pvalue 1` / `--bruteForce`. |
| **`FitDiagnostics`** | **Partial** | Covers `fit_b`, `fit_s`, `tree_prefit`/`tree_fit_b`/`tree_fit_sb`, `shapes_*`, `total_covar`, pre/post-fit toys (`--numToysForShapes` defaults to `2000` vs Combine's `200`, **Intentionally Divergent**). Missing: `RooFitResult`/`RooArgSet` ROOT objects, `--saveOverallShapes`, `--saveToys`, `--savePredictionsPerToy`, `CMSHistSum` external morphs. |
| **`MultiDimFit`** | **Partial** | Covers `none`, `singles`, `grid` (1D `r`), plus native `impacts` command (`impacts.json`). Missing: multi-POI (`-P`), `cross`, `contour2d`, `random`, `fixed`, `--algo impact` via `combine` CLI, `--saveNLL`, `--saveSpecifiedNuis`. |
| **`GoodnessOfFit`** | **Partial** | Covers `--algo saturated` (including `-t N --toysFrequentist` and auxiliary constraint minimization). Missing: `--algo KS` and `--algo AD`. |
| **HybridNew / Toy-Based CLs & Frequentist Limits** | **Missing** | `-M HybridNew` (`LEP`/`TEV`/`LHC`/`LHCFC`/`Profile`/`MLZ`, `--grid`, `--readHybridResults`) not yet implemented. |
| **Discrete Profiling (`RooMultiPdf`, `iterativeMinimize`, `multipleMinimize`)** | **Missing** | No discrete category parameters or envelope profiling. |
| **Parametric / Unbinned PDFs & `RooWorkspace` Input** | **Missing** | Counting and binned histogram datacards only; no `RooWorkspace` input, no `RooParametricHist` / analytic PDFs, no `text2workspace` physics models (`-P`). |
| **`ChannelCompatibilityCheck`, `FeldmanCousins`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`, `GenerateOnly`** | **Missing** | Not implemented in `v0.3.2`. |
| **Advanced CLI Parameter Selectors (`rgx{...}`, `var{...}`, `file{...}`, `allConstrainedNuisances`, `autoMCStats` names in `--freezeParameters`)** | **Missing** | `combine-fit v0.3.2` refuses regex/group/autoMCStats names in `--setParameters` / `--setParameterRanges` / `--freezeParameters`. |
| **Constraint Types (`gmM`, `trG`, `unif`, `dFD`, `constr`, `nuisance edit`)** | **Missing** | Not yet implemented in datacard/model layer. |
| **Channel Masking (`mask_<ch>`)** | **Missing** | Not listed in `combine-fit v0.3.2` baseline (note: also silently broken on Combine's own RooFit `cpu`/`codegen` backends!). |
