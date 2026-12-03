# CMS Combine `v11.1.0` (+ `main`) — Quirks, Gotchas, Silent Footguns & Technical Debt

> **Document Role:** Master Synthesis 04 — Definitive Field Guide to Combine's Physicist-Authored Quirks, Legacy Baggage, Runtime Defines & Architectural Debt  
> **Primary Reference Target:** CMS Combine **`v11.1.0`** (2026-09-28; `CMSSW_16_0_0` / ROOT `6.36.07`) and the **`v11.1.0` $\to$ `main`** delta (through commit `4d199a0`, Nov 2026), alongside **`CombineHarvester v4.0.0`** (`54fbb7a`)  
> **Baseline Oracle Comparison:** `combine-fit` **`v0.3.2`** (validated against Combine `v10.3.1`, 2025-11-05; strictly read-only study phase)  
> **Synthesized Ground Truth:** Reconciled across [audits/01](file:///Users/derekgrove/Code/combine-fit/research/combine/audits/01_parser_model_morphing_internals.md), [audits/02](file:///Users/derekgrove/Code/combine-fit/research/combine/audits/02_fitter_minimizer_methods_internals.md), [audits/03](file:///Users/derekgrove/Code/combine-fit/research/combine/audits/03_combineharvester_ecosystem_audit.md), [modules/02](file:///Users/derekgrove/Code/combine-fit/research/combine/modules/02_datacards_systematics_mcstats.md), [modules/04](file:///Users/derekgrove/Code/combine-fit/research/combine/modules/04_core_methods_and_cli.md), [modules/05](file:///Users/derekgrove/Code/combine-fit/research/combine/modules/05_advanced_unfolding_simplified_lh.md), [modules/06](file:///Users/derekgrove/Code/combine-fit/research/combine/modules/06_evolution_performance_ad_faq.md), and all 18 mandatory Stage 5A errata in [audit_report.md](file:///Users/derekgrove/Code/combine-fit/research/combine/audit_report.md), plus direct `v11.1.0`/`main` source cross-checks (`runtimedef`, `ModelTools.py`, `CascadeMinimizer.cc`).

---

## Executive Summary

CMS Combine (`HiggsAnalysis/CombinedLimit`) is a 15-year-old, physicist-authored C++/Python/RooFit monolith carrying the accumulated geology of LHC Run 1, Run 2, and Run 3 Higgs, SUSY, and Exotica combinations. Modern Combine (`v11.1.0`, targeting `CMSSW_16_0_0` / ROOT `6.36.07`, and `main`, tracking ROOT `6.38–6.40`) delivers battle-tested frequentist and Bayesian inference, yet its day-to-day behavior is governed by an extraordinary density of hidden defaults, method-dependent parameter bounds, silent coercion rules, fragile `--X-rtd` runtime defines, unfixed C++ bugs, and half-migrated companion scripts split awkwardly across Combine and `CombineHarvester`.

This field guide separates every verified quirk into an operational three-way taxonomy:

1. **Category A — Compatibility-Critical Quirks (§1):** Behaviors that **numerically alter fit values, uncertainties, limits, significances, or Asimov datasets** and therefore *must* be understood—and selectively emulated in compatibility mode—when reproducing or auditing Combine outputs (e.g., `FitterAlgoBase::optimizeBounds` inheritance, the `0.494473` vs. `0.500000` error-level split under `remakeMinimizer()`, exact `logKappaForX` & `AsymPow` 6-decimal truncation, `q = \min(1, \min_s \varepsilon_s)` shape-morphing cross-talk, `CropUnderflows(1e-9)` renormalization asymmetry, `autoMCStats` threshold/analytic-profiling rules, `gmN` $N+1$ initialization and global-observable clamping, `AsymptoticLimits` `rMax` mutation, and CLI/parser precedence).
2. **Category B — Pure Bugs, Silent Footguns & Physicist Tech Debt (§2):** Confirmed C++/Python bugs, memory-corruption hazards, silent data drops, dead CLI flags, misleading legacy names, doc-vs-code contradictions, and `CombineHarvester` vs. Combine parser mismatches that represent genuine defects rather than intentional statistics.
3. **Category C — Architectural & Performance Bottlenecks (§3):** Structural causes behind Combine's slow workspace builds, stack-overflow segfaults, $O(N^2)$ minimization overhead, incomplete ROOT/Clad automatic differentiation (`--nllbackend codegen`), and single-threaded multi-job orchestration boilerplate.

Following the taxonomy, **§4** provides the **Master `--X-rtd` Runtime Define Reference Table** covering all **64** defines discovered across `v11.1.0`, `main`, and Combine documentation (**56 active** in `v11.1.0`, **57 active** on `main`, **4 commented-out dead**, and **3 phantom/ghost documented** defines—including the non-existent `--X-rtd MINIMIZER_analytic`). **§5** traces the **Evolution & Deprecation Debt (`v7/v8 -> v10.3.1 -> v11.1.0 -> main`)**, detailing both *why* Combine acquired its current awkward interfaces and the exact oracle drift since `combine-fit v0.3.2`'s `v10.3.1` validation baseline. **§6** maps every quirk category against **`combine-fit v0.3.2`** (`Covered`, `Partial`, `Missing`, `Intentionally Divergent`), and **§7** cross-indexes all **18 official Combine FAQs** to their root causes.

---

## 1. Category A — Compatibility-Critical Quirks

> **Definition:** Behaviors baked into Combine's datacard parser, model builder, likelihood evaluator, or statistical methods that **change numerical outputs** on real analyses. Any compatibility-oriented implementation (`combine-fit combine`) or cross-check against Combine *must* account for these exact mechanics.

### A.1 Parameter Bounds & the Per-Method `optimizeBounds` Split

Combine creates every parameter inside explicit bounds (`python/ModelTools.py`), tags a specific subset with the RooFit attribute `"optimizeBounds"`, and then **only strips those bounds in 3 of its 12 statistical methods** (`src/FitterAlgoBase.cc:688–722`).

#### Creation Bounds, Initial Values & `optimizeBounds` Tagging (`python/ModelTools.py`, `python/ShapeTools.py`)

| Directive / Source | Initial Value | Creation Bounds | Global Observable (`_In`) | `optimizeBounds` Tagged? | Code Citation |
|---|---|---|---|---|---|
| `lnN` | `0` (`err=1`) | `[-7, 7]` (scaled if `--X-rescale-nuisance`; dynamic `[-5σ, +5σ]` if func-scaled) | `<n>_In[0, -7, 7]` (const) | **Yes** (unless func-scaled or `--X-no-optimize-bound-nusances`) | `ModelTools.py:414, 424–451` |
| `shape` *(exact string `"shape"` only!)* | `0` (`err=1`) | **`[-4, 4]`** | `<n>_In[0, -4, 4]` (const) | **Yes** | `ModelTools.py:414` |
| `shapeN`, `shape2`, `shape2a`, `shapeN2`, `shape?`, `shape*` | `0` (`err=1`) | **`[-7, 7]`** *(changing `shape` $\to$ `shape?` widens range from $\pm 4$ to $\pm 7$!)* | `<n>_In[0, -7, 7]` (const) | **Yes** | `ModelTools.py:414` |
| `lnU`, `shapeU` | **`0`** (`err=0`) | **`[-1, 1]`** | **None** | **No** | `ModelTools.py:532–533` |
| `unif a b` | `(a+b)/2` | `[a, b]` | **None** | **No** | `ModelTools.py:534–535` |
| `gmN N` | **`N + 1`** *(not $N$!)* | `[minExp, maxExp]` via $0.8\times$/$1.2\times$ stepping until $\operatorname{Pois}(N, \theta) \le 10^{-12}$ (`minExp=0` if $N=0$) | `<n>_In[N, minObs, maxObs]` via $\pm\sqrt{N}$ ($N>10$) or $\pm 1/+2$ until $\operatorname{Pois}(\text{obs}, N+1) \le 10^{-12}$ | **No** | `ModelTools.py:494–517` |
| `gmM δ` | `1` | `[max(0.01, 1 - 5δ), 1 + 5δ]` | `<n>_In[1/δ², 1, 2/δ² + 4]` (const) | **No** | `ModelTools.py:462–482` |
| `trG v` | `0` | `[-7, 7]` clipped by $-1/v$ so $1 + v\theta \ge 0$ | `<n>_In[0, rmin, rmax]` (const) | **No** | `ModelTools.py:518–531` |
| `dFD`/`dFD2 α v` | `0` | `[-(1+8/α), +(1+8/α)]` clipped by $-1/v$ | `<n>_In[0, rmin, rmax]` (const) | **No** | `ModelTools.py:560–586` |
| `param μ σ` (sym) / `-σL/+σR` (asym) | `μ` (`err=σ` or $\frac{\sigma_L+\sigma_R}{2}$) | Explicit `[lo,hi]` or **`[μ - 4σ, μ + 4σ]`** (`[μ - 4σL, μ + 4σR]`) | `<n>_In[μ, min, max]` (const) | **No** *(L799 commented out!)* | `ModelTools.py:641–799` |
| `autoMCStats` Gauss (`bintype` 1, 3) | `0` (`err=1`) | `[-7, 7]` | `<p>_In[0, -7, 7]` (const) | **Yes** | `CMSHistErrorPropagator.cc:392–413` |
| `autoMCStats` Poisson (`bintype` 2) | **`n_p`** *(not $n_p+1$!)* | 7$\sigma$ Garwood $\chi^2$: $[\frac{1}{2}F^{-1}_{\chi^2_{2n_p}}(\Phi_c(7)),\; \frac{1}{2}F^{-1}_{\chi^2_{2n_p+2}}(1-\Phi_c(7))]$ | `<p>_In[n_p, minObs, maxObs]` ($\Phi_c(7) \approx 1.28\times 10^{-12}$ tail) | **No** | `CMSHistErrorPropagator.cc:359–365`, `ShapeTools.py:239–253` |
| `rateParam` (num) / `extArg` | Card value | Explicit `[lo,hi]` or unbounded (`removeMin/Max`); `[const]` for `extArg` | **None** | **No** | `ModelTools.py:249–355` |
| Default POI `r` | `1` | `[0, 20]` (or `param` line bounds if `r` has a `param` line) | **None** (unless `param` on `r`) | **No** | `PhysicsModel.py` |

#### Per-Method `optimizeBounds` Inheritance Matrix (`OPTIMIZE_BOUNDS=1` default)

When `OPTIMIZE_BOUNDS=1`, `FitterAlgoBase::optimizeBounds()` (`src/FitterAlgoBase.cc:700–711`; updated in `v10.6.1` PR `#1243` to save `"optimizeBoundRange"` and call `removeMin(); removeMax();`) removes bounds **exclusively** for methods inheriting from `FitterAlgoBase`:

| Statistical Method / Stage | Inherits `FitterAlgoBase`? | `optimizeBounds()` Called? | Effective Gaussian NP Bounds During Fit |
|---|---|---|---|
| **`FitDiagnostics`**, **`ChannelCompatibilityCheck`** | **Yes** | **Yes** | **Unbounded** $(-\infty, +\infty)$ for `lnN`, `shape*`, Gauss `autoMCStats` *(but `param`, `gmN`, `lnU`, `shapeU` stay bounded!)* |
| **`MultiDimFit`** | **Yes** | **Yes** *(except `-P <nuis>` restores `"optimizeBoundRange"` in `initOnce()`, `MultiDimFit.cc:321`!)* | **Unbounded** (except non-POI `-P` scan targets) |
| **`AsymptoticLimits`**, **`Significance`**, **`HybridNew`**, **`GoodnessOfFit`**, **`FeldmanCousins`**, **`BayesianSimple`**, **`BayesianToyMC`**, **`MarkovChainMC`**, **`GenerateOnly`** | **No** (`LimitAlgo`) | **No** | **Kept** at `[-7, 7]` / `[-4, 4]` (including analytic Barlow-Beeston `setVal()` clamping!) |
| **Asimov & Frequentist Toy Pre-Fits (`AsimovUtils`, `Combine.cc`)** | *(Helper)* | **No** | **Kept** at `[-7, 7]` / `[-4, 4]` |

- **Numerical consequence:** On any card where data pull a Gaussian nuisance beyond $\pm 7\sigma$ (or a `shape` nuisance beyond $\pm 4\sigma$), `FitDiagnostics`/`MultiDimFit` converge to the unconstrained MLE while `Significance`, `AsymptoticLimits`, and `GoodnessOfFit` pin the nuisance at the boundary (e.g., `combine_fit_baseline.md:281` measured a significance of `15.21` bounded vs. `14.90` unbounded on a test card). Passing `--setParameterRanges <nuis>=lo,hi` on a Gaussian nuisance is likewise **stripped away** by `FitDiagnostics`/`MultiDimFit` unless `--X-rtd OPTIMIZE_BOUNDS=0` is set!
- **`gmN` double quirk (`ModelTools.py:494–514`):** (1) Because `gmN` initializes $\theta = N + 1$ while the datacard nominal yield is $N\alpha$, pre-fit yields evaluated from the workspace initial state equal $(N+1)\alpha$ rather than $N\alpha$ (and `tree_prefit` stores $N+1$). (2) When $N > 10$, `minObs` decrements by $\sqrt{N}$ while `minObs > 0 && Poisson > 1e-12`, allowing `minObs` to step **strictly negative** on its final iteration.

---

### A.2 The `0.494473` vs. `0.500000` Error-Level Split & `MINIMIZER_no_analytic` Side Effect

**Source:** `src/FitterAlgoBase.cc:242–246`, `src/CascadeMinimizer.cc:108–112, 167, 260, 300–311` (`v11.1.0`), `combine_main/src/CascadeMinimizer.cc:175, 336`.

`FitterAlgoBase::doFit()` computes the 68% CL likelihood rise using **exact `0.68`** rather than $1\sigma = \operatorname{erf}(1/\sqrt{2}) \approx 0.68268949$:

$$\Delta\text{NLL}_{68}(d) = \frac{1}{2}\,F^{-1}_{\chi^2_d}(0.68) \xrightarrow{d=1} \mathbf{0.4944731145\ldots} \neq \mathbf{0.500000} = \frac{1}{2}\,F^{-1}_{\chi^2_1}(0.68268949\ldots)$$

It passes `delta68` to `minim.setErrorLevel(delta68)`. However, inside `CascadeMinimizer::improve()`, `hesse()`, and `minos()`, Combine checks `if (simnllbb && !runtimedef::get(std::string("MINIMIZER_no_analytic")))` (which triggers on **every** `CachingSimNLL` card—even cards with **zero** `autoMCStats` parameters!) and calls **`remakeMinimizer()`**, constructing a fresh `RooMinimizer(nll_)` whose error level resets to RooFit's default **`0.5`**!

| Runtime Configuration | Minimizer `UP` in `doFit` | `Hesse` Covariance / `rErr` Scale | `Minos` Crossing $\Delta\text{NLL}$ | `--robustFit 1` Crossing $\Delta\text{NLL}$ |
|---|---|---|---|---|
| `--nllbackend combine` *(default)* | **`0.500000`** *(reset by `remakeMinimizer()`)* | $1.0000\times$ (`0.5`) | **`0.500000`** (68.27% CL) | **`0.494473`** (68.00% CL; 0.55% narrower) |
| `--nllbackend combine --X-rtd MINIMIZER_no_analytic` | **`0.494473`** *(no `remakeMinimizer()`)* | **$0.9889\times$** ($-1.1\%$ cov, $-0.55\%$ $\sigma$) | **`0.494473`** (68.00% CL) | **`0.494473`** (68.00% CL) |
| `--nllbackend cpu\|codegen\|legacy` (`v11.1.0` & `main`) | **`0.494473`** *(no `CachingSimNLL` remake)* | **$0.9889\times$** | **`0.494473`** (68.00% CL) | **`0.494473`** (68.00% CL) |

- **Empirical impact (`combine_fit_baseline.md:214–225, 257–260`):** Simply passing `--X-rtd MINIMIZER_no_analytic` on a card *without any `autoMCStats`* shrinks `FitDiagnostics` / `MultiDimFit --algo singles` Minos intervals (`-1.221/+1.389` vs. `-1.228/+1.397`), shrinks `rErr` (`1.29256` vs. `1.2997`), shrinks the covariance drawn by `--saveWithUncertainties` by **1.1%**, and performs only one minimization pass instead of two (changing default-tolerance convergence from `4.40014` to `4.40457`).
- **Bounded `rErr` quirk (`combine_fit_baseline.md:402–403`):** Even when a fit ends on a boundary (e.g., $\hat{r} = 0$), `tree_fit_sb`'s `rErr` stores Minuit's nonlinear parameter-transformation error (`Int2extError`), which equals neither $\sqrt{(H^{-1})_{rr}}$ nor half the asymmetric interval.

---

### A.3 Asymmetric Log-Normal Math (`logKappaForX`) & Shape Normalization Quirks

**Source:** `interface/CombineMathFuncs.h:100–152`, `src/AsymPow.cc`, `src/ProcessNormalization.cc:35–125`, `python/ShapeTools.py:1149–1190`.

For nuisance $\theta$ and asymmetric factors $\kappa_{\text{lo}} > 0$ (yield multiplier at $\theta = -1$) and $\kappa_{\text{hi}} > 0$ (yield multiplier at $\theta = +1$), with $L_{\text{hi}} = \ln\kappa_{\text{hi}}$ and $L_{\text{lo}} = -\ln\kappa_{\text{lo}}$:

$$\ln\kappa(\theta) = \begin{cases} \ln\kappa_{\text{hi}}, & \theta \ge +\frac{1}{2}, \\[4pt] -\ln\kappa_{\text{lo}}, & \theta \le -\frac{1}{2}, \\[4pt] \frac{1}{2}\ln\!\left(\dfrac{\kappa_{\text{hi}}}{\kappa_{\text{lo}}}\right) + \frac{1}{2}\ln(\kappa_{\text{hi}}\kappa_{\text{lo}})\,h(2\theta), & |\theta| < \frac{1}{2}, \end{cases} \qquad h(u) = \frac{1}{8}\,u\bigl(3u^4 - 10u^2 + 15\bigr),$$

$$f(\theta;\, \kappa_{\text{lo}}, \kappa_{\text{hi}}) = \exp\!\bigl(\theta \cdot \ln\kappa(\theta)\bigr).$$

This formula is unchanged across `v10.3.1`, `v11.1.0`, and `main`, is $C^2$-continuous everywhere (degree-6 polynomial in the exponent on $|\theta| < 0.5$, with $h'''$ jumping at $|\theta| = 0.5$), and satisfies $f(0) = 1$, $f(+1) = \kappa_{\text{hi}}$, $f(-1) = \kappa_{\text{lo}}$.

Four subtle compatibility-critical behaviors surround it:

1. **`ProcessNormalization` vs. `AsymPow` symmetry collapse (`src/ProcessNormalization.cc:42–49`):** `ProcessNormalization::addAsymmLogNormal` silently collapses an asymmetric log-normal to a symmetric one (`addLogNormal(kappaHi, theta)`) whenever $|\kappa_{\text{lo}}\kappa_{\text{hi}} - 1| < 10^{-5}$. Standalone `AsymPow` does **not** perform this collapse.
2. **Default 6-decimal-place kappa truncation on shape normalizations (`python/ShapeTools.py:1168–1189`):** Without `--X-pack-asympows`, `ShapeBuilder::getExtraNorm()` creates standalone `AsymPow` objects whose constants are formatted via `ROOT.RooConstVar("%f" % k, "", float("%f" % k))`, silently truncating `kappaDown` and `kappaUp` to **6 decimal places**. With `--X-pack-asympows`, full `double` precision is passed to `ProcessNormalization`.
3. **Silent `1e-3` shape-normalization cutoff (`python/ShapeTools.py:1160–1161`):** If **both** $|\kappa_{\text{up}} - 1| < 10^{-3}$ and $|\kappa_{\text{down}} - 1| < 10^{-3}$, `getExtraNorm()` silently drops the normalization effect of a shape systematic completely (whereas `lnN` only drops exact `0.0` or `1.0`).
4. **Scaled shape systematic exponentiation vs. parameter scaling (`python/ShapeTools.py:926–932, 1164`):** When a `shape` datacard cell has scale $\varepsilon \ne 1$, `getExtraNorm()` raises the kappas to power $\varepsilon$ ($\kappa_{\text{scaled}} = \kappa^{\varepsilon}$) and passes unscaled $\theta$ into `AsymPow` (keeping the smoothstep transition at $|\theta| = 0.5$), whereas template morphing scales the parameter itself (`prod::<syst>_scaled_<ch>_<proc>(scale, syst)`, placing the template transition at $|\varepsilon\theta| = q$).

---

### A.4 Vertical & Horizontal Template Morphing Quirks

**Source:** `python/ShapeTools.py:852–1094`, `interface/CombineMathFuncs.h:16–98, 154–307`, `src/VerticalInterpHistPdf.cc`, `src/VerticalInterpPdf.cc`, `src/CMSHistFunc.cc`, `src/CMSHistSum.cc`, `src/FastTemplate_Old.cc`.

1. **Global transition-width cross-talk (`q = \min(1, \min_s \varepsilon_s)`, `ShapeTools.py:915–935`):**
   Every shape systematic $s$ on a `(channel, process)` shares a **single** scalar `qrange` (`smoothRegion`):
   $$q = \min\!\bigl(1,\; \min_s \varepsilon_s\bigr).$$
   Placing `0.5` in the datacard cell for **one** shape systematic silently shrinks the $C^2$ smoothstep transition window from $[-1, 1]$ to $[-0.5, 0.5]$ for **every other** `scale = 1` shape systematic on that `(channel, process)`! Conversely, $\varepsilon_s > 1$ leaves $q = 1$.

2. **Exact `CropUnderflows(1e-9)` & Post-Crop Renormalization Asymmetry:**
   Docs claim negative bins are "truncated at 0" and that `CMSHistFunc` matches `FastVerticalInterpHistPdf2`. In reality, C++ floors at **`1e-9`** (`FastTemplate.hpp:72–76`) and the classes diverge sharply:

   | Morphing Class | `QuadLinear` / `shape` Floor & Renorm | `LogQuadLinear` / `shapeN` Floor & Renorm | Inactive Padding Bins (`CMS_th1x`) |
   |---|---|---|---|
   | **`FastVerticalInterpHistPdf2`** *(default non-`autoMCStats` `TH1`)* | `CropUnderflows(1e-9)` $\to$ **renormalizes** to $\int h\,dx = 1$ (`_cache.Normalize()`) | `Exp()` ONLY (**NO** `CropUnderflows(1e-9)`; empty bins stay `0`) $\to$ **renormalizes** | `setActiveBins` calls `CropUnderflows(1e-9, false)` on **ALL** bins, leaking $10^{-9}\times\text{rate}$ into extra padded bins in `FitDiagnostics`! |
   | **`CMSHistFunc` / `CMSHistSum`** *(`autoMCStats` `TH1`)* | `CropUnderflows(1e-9)` $\to$ **NO renormalization!** (Cropped bins inflate total integral; `CMSHistSum` applies a second crop after BB shifts) | `Exp()` $\to$ `Scale(I_0 / I_curr)` (unweighted bin sum, ignoring widths!) $\to$ **`CropUnderflows(1e-9)`** (empty bins become `1e-9`!) | `setActiveBins` shrinks `size_` only; inactive padding bins stay `0`. |
   | **`VerticalInterpPdf`** *(parametric PDFs or `--use-HistPdf=always`)* | `ShapeTools.py:936` passes **`qalgo = 0`**: piecewise quadratic with a **$C^0$ derivative kink** at $|x_s| = q$! Floor `_pdfFloorVal = 1e-15`. | Unsmoothed $f_0 \prod_s \kappa_s^{|x_s|}$ (**derivative discontinuity at $x_s = 0$**, unprotected against $f_0 = 0$ or $f_s^- = 0$)! | N/A |

3. **`shapeN` zero-bin trap (`FastTemplate_Old.cc:306–310, 355`):** In `LogQuadLinear` (`shapeN`), nominal bins with $h_{0,b} \le 0$ store $\ell_{0,b} = -999$ and $\delta_{s,b}^\pm = 0$, pinning $h_b(\vec{x}) = e^{-999} = 0$ regardless of non-zero $h_{s,b}^\pm$. Equally subtly, if $h_{0,b} > 0$ and an Up/Down template has an empty bin $h_{s,b}^+ = 0$, Combine sets $\delta_{s,b}^+ = 0$—silently disabling that systematic's variation in that bin instead of pulling it toward zero!
4. **Horizontal morphing variance-vs-stddev divergence (`CMSHistFunc.cc:370, 667–680`):** In `HorizontalType::Moment` (ported from `RooMomentMorph`), `c.sigma` actually stores the **variance** $\langle x^2 \rangle - \langle x \rangle^2$ rather than standard deviation $\sigma$, so `slope = sigmas[hi] / C` scales coordinates by a ratio of variances instead of standard deviations.
5. **Unscaled `hist-mode=2` vs. `hist-mode=1` (`ShapeTools.py:969–980, 1103–1106`):** Under `autoMCStats` `hist-mode=1` (default), Up/Down templates are rescaled to nominal integral and normalization is moved into `AsymPow` (exponential extrapolation); under `hist-mode=2`, `getExtraNorm()` is bypassed and raw unnormalized templates morph directly inside `CMSHistFunc` (linear extrapolation in $\theta$ for `QuadLinear`).

---

### A.5 `autoMCStats` / Barlow-Beeston-Lite Subtle Semantics

**Source:** `python/DatacardParser.py:610–626`, `python/ShapeTools.py:177–287`, `src/CMSHistErrorPropagator.cc`, `src/CMSHistSum.cc`.

1. **Threshold split & `include-signal = 0` scope asymmetry (`CMSHistErrorPropagator.cc:118–120, 315–333`):**
   Let $n_{\text{sub},j} = \sum_{i \notin \text{skip}} c_i v_{ij}$ and $e_{\text{sub},j} = \sqrt{\sum_{i \notin \text{skip}} (c_i e_{ij})^2}$ exclude signal processes when `include-signal = 0` (default).
   - If $e_{\text{sub},j} \le 0$, bin $j$ is **skipped completely** (zero MC-stat parameters—even if signal has large MC error, contradicting `docs/part2/bin-wise-stats.md:18`!).
   - Otherwise, $n_{\text{eff}} = \lfloor 0.5 + (n_{\text{sub},j} / e_{\text{sub},j})^2 \rfloor$ is tested with **`<=`**:
     - $n_{\text{eff}} > \text{threshold}$: 1 shared merged BB-lite Gaussian (`bintype = 1`) whose total error $e_{\text{tot},j} = \sqrt{\sum_{\text{all } i} (c_i e_{ij,0})^2}$ **DOES include signal**!
     - $n_{\text{eff}} \le \text{threshold}$: per-process parameters for **every** process (including signal): Poisson (`bintype = 2`, init $n_p$, 7$\sigma$ Garwood $\chi^2$ bounds) if $v_p > 0, e_p > 0, v_p \ge 0.999 e_p, n_p \le \text{threshold}$; additive Gaussian (`bintype = 3`, `[-7, 7]`) if $n_p > \text{threshold}$ **OR** $v_p \ge 0$ and $e_p > v_p$ (including $v_p = 0, e_p > 0$, contradicting `bin-wise-stats.md:28`!).
   - Setting `threshold < 0` still builds `CMSHistFunc` + `CMSHistErrorPropagator` (changing `CropUnderflows` behavior!) but creates zero bin parameters.
2. **Closed-form analytic profiling (`CMSHistErrorPropagator.cc:192–261`):**
   Enabled by default on `CachingSimNLL` (disabled via `--X-rtd MINIMIZER_no_analytic`) **only** for unfrozen merged Gaussian bins (`bintype == 1`; per-process `bintype` 2 and 3 always stay in Minuit). With $N_j = n_{\text{tot},j}\Delta x_j$, $E_j = e_{\text{tot},j}\Delta x_j$, $d_j = \text{data}_j$, and global observable $g_j$:
   $$b_j = E_j + \frac{N_j}{E_j} - g_j, \qquad c_j = N_j - d_j - \frac{N_j}{E_j}g_j, \qquad t_j = -\frac{1}{2}\Bigl(b_j + \operatorname{copysign}(1, b_j)\sqrt{b_j^2 - 4c_j}\Bigr), \qquad \hat{\beta}_j = \max\!\left(t_j,\; \frac{c_j}{t_j}\right),$$
   clamped via `setVal()` to `[-7, 7]` in `Significance`/`AsymptoticLimits`/`GoodnessOfFit` and unclamped in `FitDiagnostics`/`MultiDimFit`.
3. **Zero-data pinning & dynamic-error second minimum (`combine_fit_baseline.md:471–473`):**
   - When $d_j = 0$ and $E_j^2 \ge N_j + E_j g_j$, $\hat{\beta}_j = -N_j/E_j$ pins the bin expectation to $0$ (floored to $10^{-9}$).
   - Because $E_j(\boldsymbol{\theta})$ scales linearly with process normalization multipliers $c_i(\boldsymbol{\theta})$ (while $e_{ij,0}$ does **not** morph under shape systematics), inflating a process's yield inflates $E_j$ and allows $\beta_j$ to absorb data fluctuations cheaply—generating a genuine **spurious second local minimum** far from the physical minimum. Combine can silently land in either basin!
4. **Variance-weighted per-process shift redistribution (`CMSHistErrorPropagator.cc:131–136, 166–168`):**
   In merged BB-lite bins, `CMSHistFuncWrapper` (and `main`'s `CMSHistSumWrapper`) attributes shifts back to process $i$ via $\Delta v_{ij} = \beta_j \frac{c_i e_{ij}^2}{e_{\text{tot},j}}$ (note: `CMSHistFuncWrapper.cc:63` comments out `CropUnderflows()`, so individual post-fit process bins can go negative even when the total is floored at $10^{-9}$).
5. **Pre-fit shape drift (`~2e-5`) & `ADDNLL_ROOREALSUM_*` contract:**
   - With `autoMCStats`, `FitDiagnostics` pre-fit bin yields drift by $\sim 1.8\text{–}3.8\times 10^{-5}$ relative to exact card rates due to `CMSHistFuncWrapper` + `TH1F` `createHistogram` + `CropUnderflows(1e-9)` (`combine_fit_baseline.md:430`; `main` commit `ea37fee` adds `RooFit::Scaling(false)`).
   - Analytic BB requires **both** `ADDNLL_ROOREALSUM_BASICINT=1` and `ADDNLL_ROOREALSUM_KEEPZEROS=1` (default ON); disabling either drops empty bins from the extended integral and severely corrupts results (e.g., significance `2.79783` / `2.7043` vs. `2.06548`, `combine_fit_baseline.md:210–211`).
6. **`bb_.gobs` single-snapshot caching (`CMSHistErrorPropagator.cc:218, 249`):** `setAnalyticBarlowBeeston(true)` copies `gobs->getVal()` by value once into `bb_.gobs` and early-returns if `bb_.init == true`. Normal runs stay safe only because `CascadeMinimizer::improve()` turns analytic BB off on exit (`CascadeMinimizer.cc:323`); any exception unwinding `improve()` leaves `bb_.push_res` permanently constant and `bb_.gobs` permanently stale.

---

### A.6 Global Observable Ranges, Asimov Construction & Blinding Traps

1. **A-posteriori default ("observed data changes expected limits", FAQ #3 & #11):**
   By default, `AsymptoticLimits` (`--run both|expected`, `--noFitAsimov 0`) and `HybridNew --LHCmode LHC-limits` fit nuisance parameters to **observed data** under $r = 0$ (`asimovDatasetWithFit`) before generating the Asimov dataset or toys. True pre-fit blinding requires `--run blind`, `--noFitAsimov`, or `-t -1` *without* `--toysFrequentist`.
2. **Global-observable range clamping breaks Asimov MLE (`src/AsimovUtils.cc:60–140`, `combine_fit_baseline.md:286–289`):**
   `asimovDatasetWithFit` moves each global observable via `gobs->setVal(nuis->getVal())`, which silently **clamps** at the global observable's bounds (e.g., a `gmN` with $N = 2$ clamps its global observable at `24` even if the conditional fit pulled the nuisance to `38`). Because the generated Asimov dataset corresponds to $\theta = 38$ while its constraint centers at $\tilde{\theta} = 24$, the Asimov dataset's own best fit is no longer at $r = 0$, shifting all expected limits!
3. **Asymmetric `param` (`RooBifurGauss`) frequentist toy sign flip (`ModelTools.py:688–702`):**
   Because `RooBifurGauss(x = n, mean = n_In, sigmaL, sigmaR)` applies $\sigma_L$ when $n - n_{\text{In}} < 0 \iff n_{\text{In}} > n$, fluctuating the global observable $n_{\text{In}}$ at fixed $n = n_0$ **swaps $\sigma_L$ and $\sigma_R$**!
4. **Stochastic Asimov via `TMCSO_AdaptivePseudoAsimov=1` (`src/ToyMCSamplerOpt.cc:141–155`, default ON!):**
   For any unbinned/non-binned channel with $N_{\text{bins}} > 5000$ and $N_{\text{ev}} / N_{\text{bins}} < 0.01$, `-t -1` silently abandons deterministic Asimov construction and generates a **Monte Carlo randomized** weighted pseudo-Asimov dataset ($\beta\cdot\max\{100 N_{\text{ev}}, 1000\}$ events), making `-t -1` depend on `-s <seed>`! Disable with `--X-rtd TMCSO_AdaptivePseudoAsimov=0 --X-rtd TMCSO_PseudoAsimov=0`.
5. **`--signalStrengthForExpected` $\mu_0$ anchoring (`v10.5.1+`, `AsymptoticLimits.cc:479–498`):**
   Generates the expected-limit Asimov at $\mu = \mu_0$ while keeping the $\mathrm{CL}_s$ denominator anchored to $\mu = 0$ (shifting $N_{\text{exp}} = N_q + \sqrt{q_{\mu,A}}$). Note: passing `--signalStrengthForExpected 0` gives identical physics to omitting it, yet runs slower because `doNonStandardAsimov_` forces regeneration.

---

### A.7 Method-Specific Search, Convergence, Uncertainty & Output Quirks

1. **`AsymptoticLimits` (`src/AsymptoticLimits.cc`):**
   - **Hardcoded band quantiles (`L180–198`):** Uses exact decimal quantiles **`{0.025, 0.16, 0.50, 0.84, 0.975}`** rather than Gaussian $\Phi(\pm 1) = 0.158655 / 0.841345$ or $\Phi(\pm 2) = 0.022750 / 0.977250$. Expected band crossing target:
     $$\Delta\text{NLL}_q = \frac{1}{2}\Bigl[\Phi^{-1}(q_{\text{band}}) + \Phi^{-1}(1 - w_q \alpha)\Bigr]^2, \qquad w_q = q_{\text{band}} \text{ (`CLs`) or } 1 \text{ (`Pmu`)}.$$
   - **Persistent `rMax` mutation across expected $\to$ observed (`L551, 572, 626`):** Under default `--run both`, `runLimitExpected()` executes *before* `runLimit()` and mutates `r->setMax(1.1 * rCross)` whenever a search probe approaches `rMax` (without `--strictBounds`). That expanded `rMax` persists into the observed data fit—changing observed limits whenever the unconstrained data $\hat{r}$ exceeds initial `--rMax` (e.g., `--rMax 3` silently widens to `6.09`, `combine_fit_baseline.md:308`).
   - **Observed search hard cap (`L231–249`):** Doubles step size at most 5 times up to **`32 * (max(0, rHat) + 3 * max(rErr, 0.02 * deltaR))`**. If initial `--rMax` is $\sim 50\times$ below the true limit, `rErr` is capped by the range and Combine silently prints the search cap as the observed limit (`6.2874` vs. true `11.8016`, `combine_fit_baseline.md:315`).
   - **Low-CL early stopping (`L562, 586`):** Stops expected-limit root finding as soon as `|NLL - target| < 0.05 * minimizerTolerance` (`0.005` at default `tol = 0.1`). For low `--cl` (e.g., `0.2`–`0.3`), where the target rise is itself $O(0.01)$, Combine's expected limits err by up to **46%** unless `--cminDefaultMinimizerTolerance` is tightened!
   - **Single-point / boundary `CLs` conventions:** For `--qtilde 1` and $q_\mu > q_{\mu,A}$, $p_\mu = 1 - \Phi\!\left(\frac{q_\mu + q_{\mu,A}}{2\sqrt{q_{\mu,A}}}\right)$ and $1 - p_b = 1 - \Phi\!\left(\frac{q_\mu - q_{\mu,A}}{2\sqrt{q_{\mu,A}}}\right)$; for $q_\mu \le q_{\mu,A}$ (or `--qtilde 0`), $p_\mu = 1 - \Phi(\sqrt{q_\mu})$ and $1 - p_b = \Phi(\sqrt{q_{\mu,A}} - \sqrt{q_\mu})$.
2. **`FitDiagnostics` (`src/FitDiagnostics.cc`):**
   - **Biased $1/N$ MLE-centered RMS vs. toy-mean moments (`L933–1082`):** `total_covar` and `overall_total_covar` divide by $N_{\text{toys}}$ (default `200`, not $N-1$) and center on the MLE $\hat{x}_i$ (introducing Jensen bias $+(\bar{X}_i - \hat{x}_i)^2$ for skewed log-normal/Gamma yields), whereas `overall_total_M1`/`M2`/`M3` (used for Simplified Likelihood v2) center on the toy mean $\bar{X}_i$ via the numerically unstable one-pass formula $m_3 - 3 m_1 m_2 + 2 m_1^3$.
   - **Bound-distance error fallback (`L511–512`):** Whenever `|loErr| < 0.001 * maxError` or `|hiErr| < 0.001 * maxError`—which happens **every time** under `--robustHesse 1` (since `RobustHesse` does not populate Minos asymmetric errors!) or when Minos fails at a boundary—Combine prints and writes distance to parameter bounds (`r - rMin` / `rMax - r`).
   - **0-nuisance failed `fit_b` (`combine_fit_baseline.md:404–408`):** With zero non-BB floating nuisances (or all nuisances frozen), fixing `r = 0` leaves Minuit with 0 parameters; `fit_b` fails (`fit_status = -1`, `-999` in nuisance branches, no `shapes_fit_b`), and with zero constrained nuisances no `shapes_prefit` block is written.
   - **`--robustFit 1` zero-nuisance fallback (`combine_fit_baseline.md:262–266`):** Same cause: crossing search fixes `r`, Minuit fails with 0 parameters, and `FitDiagnostics`/`MultiDimFit --algo singles` emit bound distances (`[rMin - rHat, rMax - rHat]`).
   - **Bin-content density convention (`nonstandard.md:208–210`):** For `TH1` cards, `shapes_*` hold absolute counts (since `CMS_th1x` has bin width `1`); for `RooDataHist`/`RooAbsPdf` cards, `shapes_*` hold **yield densities** ($y_b / \Delta x_b$).
   - **Histogram statistics (`fTsumw`) corruption (`combine_fit_baseline.md:427–429`):** Combine leaves raw fill-accumulation statistics (`fTsumw`, etc.) reflecting its internal toy/scaling fill sequence rather than the final histogram contents.
3. **`MultiDimFit` (`src/MultiDimFit.cc`):**
   - `--floatOtherPOIs 1` inflates the $\chi^2_k$ dimension ($k = n_P + n_{\text{other}}$) for `--algo cross`, `contour2d`, and `random` (`MultiDimFit.cc:1130`), whereas `--algo singles` always uses 1D $\chi^2_1$.
   - `--algo impact` commits `quantileExpected = +0.32` for **both** low and high endpoints (unlike `singles` which uses `-0.32` / `+0.32`), so downstream consumers (`utils.get_singles_results`) rely purely on positional ordering `[best, lo, hi]`.
   - Failed `--algo grid` points write `quantileExpected = 0.0` and sentinel `deltaNLL = 9990` (1D) or `9999` (2D/ND); failed `--algo fixed` toy points are omitted entirely, misaligning toy indices.
4. **`GoodnessOfFit` (`src/GoodnessOfFit.cc`):**
   - `--algo saturated` attaches the **same auxiliary constraint PDFs** to the saturated model and minimizes *both* nominal and saturated NLLs with identical bounds/freezes (`L159–184`), so any nuisance frozen away from its global observable cancels out.
   - `--algo KS` **sums** per-category Kolmogorov–Smirnov maxima across channels ($t_{\text{KS}} = \sum_c D_c$, `L305, 438`) rather than taking $\max_c D_c$, and evaluates empirical/model CDFs at bin upper edges (summing `-1` sentinels from empty channels into the total!).
5. **`HybridNew` (`src/HybridNew.cc`):**
   - **Missing factor of 2 in `HypoTestResult`:** `ProfiledLikelihoodTestStatOpt::Evaluate()` and `SimplerLikelihoodRatioTestStatExt::Evaluate()` return $\Delta\text{NLL} = \frac{1}{2}q$ (`nullNLL - altNLL`), **not** $q = 2\Delta\text{NLL}$. Plotting scripts (`test/plotTestStatCLs.py`) multiply by 2; external readers inspecting `toys/` must do the same.
   - **Convergence logic breaking change (`v11.1.0` vs. `main` commit `684754e`):** `v11.1.0` uses OR-logic (`rAbsAcc = 0.1`, `rRelAcc = 0.05`, $\Delta r < \max(0.1, 0.05 r)$ — stopping at 50%+ relative error when $r \ll 1$!); `main` switches to AND-logic (`rAbsAcc = 0.0`, `rRelAcc = 0.05`, $\min(\text{absReq}, \text{relReq})$).
   - Default `--fullBToys 0` throws only **$1/4$ as many** background-only toys as signal+background toys.
6. **`RooMultiPdf` discrete profiling (`src/CachingMultiPdf.cc:31–35`):**
   - Default `PenaltyScheme::PVAL` adds `cFactor = 0.5` per free parameter to NLL ($+1.0 \cdot N_{\text{par}}$ to $2\text{NLL}$); `AIC` uses `1.0` ($+2.0 \cdot N_{\text{par}}$).
   - Parameter count $n_i = \texttt{pdf->getVariables()->selectByAttrib("Constant", false)->size()}$ is frozen into `RooConstVar`s **at construction time** and **includes the non-constant observable(s)** (shifting absolute $2\text{NLL}$ by $+2c_{\text{factor}} n_{\text{obs}}$, and ignoring any subsequent `--freezeParameters` or `nuisance edit freeze`!).

---

### A.8 Datacard Parser, Model-Builder & CLI Precedence Rules

1. **`ModelBuilder::doModel()` variable creation precedence (`ModelTools.py:165–197`):**
   Variables are created once by the **first** stage that names them:
   $$\texttt{doObservables} \;\to\; \texttt{POI} \;\to\; \texttt{doNuisances (systs, param)} \;\to\; \texttt{doExtArgs} \;\to\; \texttt{doRateParams (ws} \to \texttt{num} \to \texttt{formula)}$$
   - Later stages skip creation if `self.out.arg(name)` already exists (except `lnN`/`shape*` in `doNuisances`, which overwrite `setVal(0); setError(1)`!).
   - When a `rateParam` name appears on multiple lines, the **first** `(bin, process)` key encountered in `parseCard` insertion order sets its initial value and range; if that first line omits `[min,max]`, the parameter stays unbounded regardless of ranges on later lines.
   - `nuisance edit` executes **eagerly inline** during `DatacardParser.py` when `evaluateEdits=True` (`text2workspace.py`), so an edit line can only see systematics declared **above** it in the datacard.
2. **Exact `Combine.cc` CLI parameter/range/freeze precedence (`src/Combine.cc:473–805`, Stage 5A IR-11 verified):**
   1. `--rMin` / `--rMax` (`float`) applied to first POI `r` (**trap:** `r->setMin(rMin)` runs *before* `r->setMax(rMax)`, so `--rMin 30 --rMax 40` on default `[0, 20]` clamps `rMin` to `20`!); if either is set, `r` is moved to midpoint $\frac{1}{2}(r_{\min} + r_{\max})$.
   2. `--snapshotName` loaded (`MH` overwritten by snapshot unless `--overrideSnapshotMass`).
   3. `--setParameterRanges` applied via RooFit `setRange()` (**does NOT move parameter values**, leaving values outside the new range!).
   4. `--setParameters` applied via `setVal()` (unless `--X-rtd SETPARAMETERS_AFTER_NLL=1`): in `v10.3.1`, silently clamped to `[min, max]`; in **`v10.5.1+` (PR #1209)**, throws `std::runtime_error` if out of range (while `--expectSignal`, `--singlePoint`, and `--fixedPointPOIs` still silently clamp!).
   5. `utils::check_inf_parameters` converts legacy `[-1e30, 1e30]` to unbounded (ROOT $\ge 6.30$).
   6. `--redefineSignalPOIs`: promotes listed variables to POIs, removes them from `nuisances`, and sets attribute **`ignoreConstraint`** on **`<name>_Pdf`** (`Combine.cc:609`).
   7. All POIs forced floating (`setConstant(false)`).
   8. `--floatParameters` $\to$ `--freezeParameters` $\to$ `--freezeNuisanceGroups` $\to$ `--freezeWithAttributes` (each freeze removes parameters from `mc->GetNuisanceParameters()`!).
   9. `--floatAllNuisances 1` (only floats remaining unremoved nuisances—**cannot** override `--freezeParameters` on the same CLI, contradicting `runningthetool.md:64`!).
   10. `--expectSignal` (when `-t != 0`): overrides POI literally named `r` (precedence: `--expectSignal` > `--setParameters r=` > snapshot > `0.0`).
3. **Unconstrained parameter left outside `--setParameterRanges` (`combine_fit_baseline.md:298–303, 318–326`):**
   If `--setParameterRanges` leaves a non-Gaussian parameter (`rateParam`, `extArg`, `gmN`, `lnU`, or `r` in `MultiDimFit`/`GoodnessOfFit`) outside its new range (e.g., `--rMax 20 --setParameterRanges r=0,8` leaves `r = 10`), Minuit computes a step of the wrong sign and **freezes the parameter at the midpoint of its range** (`r = 4`) through Combine's first fit!
4. **Degenerate 1-point range `[v, v]` (`combine_fit_baseline.md:328–333`):**
   Holds an unconstrained parameter at `v`; for a constrained `param` in `FitDiagnostics`/`MultiDimFit` (which keeps its range!), Minuit finds no second derivative and crashes the fit (`"Fit failed."`); for a constrained nuisance initialized elsewhere, Combine neither holds it at `v` nor fits it properly.
5. **`boost::program_options`, `float` rounding & `atoi` rules (`combine_fit_baseline.md:161–187, 212–213`):**
   - `-m`, `--rMin`, `--rMax`, `--cl`, `--expectSignal`, `--stepSize` are parsed directly as 32-bit `float` (not via `double`!): `--cl 0.99999998` rounds to `1.0`, `--rMax 0.3` becomes `0.30000001`, `-m 125.09` becomes `125.089996` in `$MASS` and `125.08999633789062` in `mh`. Linux glibc `strtof` accepts subnormals (`-m 1e-40`) and rejects hex floats (`-m 0x1p3`), whereas macOS boost behaves oppositely.
   - `text2workspace.py -m` defaults to **`0`**, whereas `combine -m` defaults to **`120.0`** (Stage 5A IR-13).
   - Running `combine` directly on a `.txt` datacard auto-injects **`--for-fits`** into `text2workspace.py` **only** for `FitDiagnostics` and `MultiDimFit` (`Combine.cc:361`), producing a different workspace (omitting `model_b`) than manual `text2workspace.py`.
   - `--X-rtd NAME=VAL` parses `VAL` via C's `atoi()`: `=1.5`, `=1x`, `= 1` $\to$ `1`; `=0.9`, `=x1`, `=`, `=4294967296` $\to$ `0`. Last occurrence wins.

---

### A.9 NLL Constant Offsets & Slightly Negative Minimized FCN

**Source:** `src/CachingNLL.cc:381, 394, 595–722, 1011–1180`, `interface/SimpleGaussianConstraint.h:23–32`.

Combine intentionally omits parameter-independent constants (`\ln n!`, $-\frac{1}{2}\ln(2\pi\sigma^2)$), subtracts the Stirling shift $W_c - W_c\ln W_c$ from the extended Poisson term, subtracts `constantZeroPoint_` (initialized once at pre-fit inside `CachingAddNLL`), and sets a second dynamic per-fit `zeroPoint_` inside `CascadeMinimizer::improveOnce()` so Minuit starts at `FCN = 0.0`. Consequently:
- Minimized FCN and `FitDiagnostics`'s `nll_min` (`nll->getVal() - nll0`) are **legitimately negative** whenever the fit improves over the initial point (e.g., `-2.92406e-05` on a `shapes * * FAKE` card, FAQ #18 / Stage 5A Ticket `[2B]`).
- Even with `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --saveNLL`, absolute `nll`/`nll0` values are comparable **only** across identical models and identical datasets.

---

## 2. Category B — Pure Bugs, Silent Footguns & Physicist Tech Debt

> **Definition:** Confirmed C++/Python software bugs, silent corruptions, memory-safety defects, dead options, misleading legacy terminology, and ecosystem seams in `v11.1.0` / `main` / `CombineHarvester v4.0.0`. These represent physicist-authored tech debt—**not** statistical semantics to replicate.

### B.1 Critical C++ Core Bugs (Silent Wrong Physics, Crashes & Memory Corruption)

| # | Location (`File:Line`) | Versions Affected | Exact Bug Mechanism | User / Analysis Impact |
|---:|---|---|---|---|
| **B1** | `combine_main/src/ChannelSumNLL.cc`, `Combine.cc:788–797, 1349` | `v11.1.0` & **`main`** | Neither `createNLLPassthrough` (`v11.1.0`) nor `ChannelSumNLL` (`main` `cf375fc`) reads `RooSimultaneousOpt::channelMasks()`. Worse, `Combine.cc:788–797` still logs `"Found N active channel masks"`! (Stage 5A IR-02) | **Silent wrong physics:** `--setParameters mask_<ch>=1` under `--nllbackend cpu\|codegen` silently includes masked SR channels in CR-only fits! |
| **B2** | `src/CachingNLL.cc:675` | `v11.1.0` & **`main`** | Under `--X-rtd GENTLE_LEE`, `CachingAddNLL::evaluate()` writes `ret -= 25; // negative since we flip 'ret' afterwards`—but `ret` is already $+\text{NLL}$ and is **never flipped** (`CachingSimNLL.cc:1057` correctly does `ret += 25;`). | **Sign-inverted penalty:** Actively *rewards* negative bin yields by subtracting 25 from NLL! |
| **B3** | `src/CachingNLL.cc:906–930` | `v11.1.0` & **`main`** | Under `--X-rtd SIMNLL_FASTGAUSS`, `else if (FastConstraints)` handles only `RooGaussian` and `RooPoisson` with **no `else` branch**. | **Silent constraint drop:** Silently deletes `RooBifurGauss`, `RooGamma`, `RooUniform`, `RooLognormal`, and `RooGenericPdf` (`dFD`) constraints! |
| **B4** | `src/CachingNLL.cc:963–971, 1124` | `v11.1.0` & **`main`** | When a model has **0 constraints**, `CachingSimNLL::setup_()` prints `"PDF didn't factorize!"` and calls `factorizedPdf_.release()` (`nullptr`), forcing `includeZeroWeights = false` in `setData()`. | **Silent empty-bin drop:** Drops zero-weight bins from `RooRealSumPdf` extended integrals even with `ADDNLL_ROOREALSUM_BASICINT=1` & `KEEPZEROS=1`! |
| **B5** | `src/CachingNLL.cc:1165` | `v11.1.0` & **`main`** | `setZeroPoint()` tests `if (std::isnormal(pdfval) \|\| pdfval > 0)` instead of `&&`. | Evaluates `std::log(pdfval)` $\to$ **`NaN`** whenever `pdfval < 0`. |
| **B6** | `interface/SimplePoissonConstraint.h:35` | `v11.1.0` & **`main`** | For $N_{\text{obs}} \ge 10^6$, Gaussian approximation writes `+log(sigma_square)/2 - diff*diff/(2*sigma_square)` (**`+`** instead of **`-`** $\frac{1}{2}\ln\lambda$); also caches `logGamma_` once at init. | Biases any floating Poisson mean (`gmN` with $N \ge 10^6$) upward; stale offset if global obs mutates across toys. |
| **B7** | `src/ProfiledLikelihoodRatioTestStatExt.cc:242, 462–464` | `v11.1.0` & **`main`** | (a) When a constrained fit beats the initial unconstrained fit in discovery mode (`initialR == 0`), recovery executes `if (bestFitR > initialR && oneSided_ == oneSidedDef) thisNLL = nullNLL;` (missing `initialR != 0 &&`); (b) `nllutils::robustMinimize` dereferences `res->edm()` on retry when `DEBUG_MINIM == 0` (`res == nullptr`). | (a) **Silently zeroes a real discovery significance!** (b) **Segfault** on minimizer retries. |
| **B8** | `src/AsymptoticLimits.cc:507–509, 161, 479–498` | `v11.1.0` & **`main`** | (a) Under `--minosAlgo minos`, `setErrorLevel(errorlevel)` is called *before* `minim.minimize()`, so `remakeMinimizer()` resets `UP` to `0.5`; (b) `--signalStrengthForExpected` computes `sqrt(q_muA)` without clamping $\ge 0$ and leaks `asimovDataset_` on `--run both`. | `--minosAlgo minos` silently computes **68.27% CL limits instead of 95% CL** on the default `combine` backend; potential `NaN` in `signalStrengthForExpected`. |
| **B9** | `src/CombineCodegenImpl.cxx:144, 268–270`, `interface/CombineMathFuncs.h:76–78, 450–456` | `v11.1.0` & **`main`** | (a) `FastVerticalInterpHistPdf2D2` codegen computes `numBins = numBinsY * numBinsY` and strides `morphsSum + iCoef * nBinsY`; (b) `RooParametricHist` emits `code.str()` (ending in `;\n`) to *both* `addToCodeBody` and `addResult`, and `getObs()` casts `RooRealProxy` to `(RooRealVar&)x` (UB!); (c) `parametricHistIntegral` divides by `fullSum` *only* in the single-bin sub-range branch; (d) `RooParametricHist` divides by `parVal` without zero check (`0 * inf = NaN`). | Broken non-square / multi-morph 2D codegen; broken `RooParametricHist` codegen & sub-bin integrals; `NaN` whenever a morphed `RooParametricHist` bin parameter hits `0`. |
| **B10** | `src/RooSplineND.cc:24, 31, 36, 221` | `v11.1.0` & **`main`** | `float *b_map = new float(ndim_);` allocates **1 single `float`** instead of `new float[ndim_]`; binds `float*` to `TTree` branches silently corrupting `Double_t` (`/D`); uses hardcoded `1e6/-1e6` bounds; leaves `w_rms` uninitialized. | **Guaranteed heap buffer overflow** for any $N \ge 2$ spline! |
| **B11** | `interface/RooParametricShapeBinPdf.h:47`, `.cc:95–97` | `v11.1.0` & **`main`** | Fixed `Double_t xArray[2000]` with zero bounds checking in `setTH1Binning()`. | **Silent heap corruption** for any histogram with $\ge 2000$ bins. |
| **B12** | `interface/RooEFTScalingFunction.h:25`, `.cc:27–28, 67` | `v11.1.0` & **`main`** | `vcomponents_` map of raw `RooAbsReal*` lacks `//!` transient marker and is shallow-copied verbatim in copy constructor without re-binding to redirected `terms_`; `Tokenize("_")` leaks 2 `TObjArray`s per term. | **Dangling/stale pointer dereference** on `RooCustomizer`, NLL cloning, or workspace deserialization. |
| **B13** | `src/CMSHistSum.cc:396, 546, 672–697, 770–775` | `v11.1.0` (partial fix `main`) | (a) `injectExternalMorph` indexes `external_morphs_[idx]` using *process* index instead of morph vector position (**OOB, unfixed on `main`!**); (b) `getProcessNorms()` wrapped in `if (!sentry_.good())`, returning an empty map after `evaluate()` (**unfixed on `main`!**); (c) `v11.1.0` only: Poisson `autoMCStats` used log-space `compcache_` under `shapeN` (fixed `main` `8a183a8`) and 32-bit `int` overflow for $N_{\text{eff}}$ (fixed `main` `69886fe`). | Memory corruption on external-morph replacement; broken `shapeN` + Poisson `autoMCStats` under `--use-histsum` in `v11.1.0`. |
| **B14** | `interface/FastTemplate.hpp:160, 234, 251`, `src/FastTemplate_Old.cc:105, 184, 203` | `v11.1.0` & **`main`** | `GetMax()`, `GetMaxOnXY()`, `GetMaxOnY()` call `*std::max(begin, end)` (comparing iterators and dereferencing `end()`!) instead of `std::max_element`. | **Undefined behavior / out-of-bounds read** whenever `FastVerticalInterpHistPdf2D2::maxVal()` runs. |
| **B15** | `src/VerticalInterpPdf.cc:121–130, 245–268` | `v11.1.0` & **`main`** | `checkObservables()` increments `ifunc` twice per loop and indexes `_coefList[ifunc]` OOB; `analyticalIntegralWN()` ignores `code` and always reads `_normIntMgr.getObjByIndex(0)`. | OOB read & wrong named-range analytical integrals on parametric morphed PDFs. |
| **B16** | `src/VectorizedCB.cc:16–20, 56, 93–106` | `v11.1.0` & **`main`** | Throws `invalid_argument` if `RooCBShape`'s 1st arg `m` isn't literally the dataset observable (FAQ #7 / issue #347); sorted mode hard-zeroes events $> \mu + 10\sigma$ ($\ln 0 = -\infty$) and hardcodes $\alpha > 0$ (broken for right-tail $\alpha < 0$). | Crashes or silently corrupts likelihoods unless `--X-rtd ADDNLL_CBNLL=0`. |
| **B17** | `src/MultiDimFit.cc:540–555` | `v11.1.0` & **`main`** | (a) `doImpact()` lacks `doSingles()`'s zero-error guard (`fabs(hiErr) < 0.001*maxError`), so silent Minos failure sets `doVals = {best, best}` and reports **0.0 impact**; (b) freezes `poiVars_[i]` inside the `-P` loop and **never unfreezes it** at loop end! | Silent zero impacts on failed Minos; corrupted multi-`-P` `--algo impact` runs. |
| **B18** | `src/HybridNew.cc:557, 616, 932–933, 1235, 1323, 1706` | `v11.1.0` & **`main`** | Two OOB caps at `grid_.size()` instead of `size() - 1`; missing `{}` braces double-committing FC upper endpoints; FC spline error divides `Sqrt(rms)` by `50` instead of `sqrt(50)` (underestimated); local `unique_ptr` shadows `factorizedPdf_s/b`; title says `"target CLs = 95%"` instead of `5%`. | OOB crashes at `quantile==0.0`; duplicated FC tree rows; underestimated FC spline uncertainty. |
| **B19** | `src/FitDiagnostics.cc:167, 361, 857` | `v11.1.0` & **`main`** | (a) `covQual < 3` on `fit_b` mutates member `saveWithUncertainties_ = false`, silently disabling uncertainties on a healthy `fit_s`; (b) unconditional `bkgByCh[h->first]->GetBinContent(...)` **segfaults on signal-only channels**; (c) `currentToy_ > 1` off-by-one allows `-t 2 --saveShapes` before asserting on toy #3. | Silent missing `fit_s` uncertainties; segfault on signal-only channels; corrupted `-t 2` shapes. |
| **B20** | `src/FitterAlgoBase.cc:371–372, 470`, `src/RobustHesse.cc:124` | `v11.1.0` & **`main`** | `findCrossing()` computes `(level - here)*(level - there)/(here - there)` (missing `rInc`, dimensionally wrong!) and sets `setAutoBounds`/`setAutoMax` on `minim` instead of `minim2`; `RobustHesse` sets `valHi = boundHi + 1E-7` (`+` instead of `-`, stepping outside upper bound!). | Degraded `--robustFit 1` convergence; broken `RobustHesse` upper-boundary probing. |
| **B21** | `src/Significance.cc:58, 158, 266`, `src/BayesianToyMC.cc:107, 185, 212–213` | `v11.1.0` & **`main`** | `Significance`: `maxRelDeviation` defaults to `maxOutlierFraction_` (`0.25`, not `0.05`); even-`N` `--tries` median indexes `limits[n/2 + 1]` (OOB for `N=2`!); `--bruteForce --uncapped` failure sentinel `-1` collides with valid $q_0 = -1$. `BayesianToyMC`: `limitErr` divides by `tries` twice (SEM underestimated by $\sqrt{N}$); Bayes factor error inflated by `tries`; segfaults if `nuisancePdf == nullptr`. | Wrong defaults, OOB reads, wrong MC error bars, null-deref crashes. |
| **B22** | `src/ProcessNormalization.cc:55–65`, `src/GoodnessOfFit.cc` (`v11.1.0`), `src/ChannelCompatibilityCheck.cc` (`v11.1.0`) | `v11.1.0` (some fixed `main`) | `ProcessNormalization::fillAsymmKappaVecs()` pushes without `clear()` (corrupting on post-eval adds). In `v11.1.0` (fixed `main`): `GoodnessOfFit` KS/AD mismatched `datasets[i]` vs. `binNames_[i]` (`53243d9`) and gave `NaN` on zero-CDF AD (`5c37300`); `ChannelCompatibilityCheck` dropped `extraConstraints` & `channelMasks`; `FitDiagnostics` `nuisances_prefit_res` crashed/zeroed errors on `lnU`/`shapeU`/`unif` (`6983f28`); `FitterAlgoBase:231` unsafe `(CachingSimNLL&)` cast. | Multi-channel KS/AD corruption and zeroed pre-fit uncertainties in `v11.1.0`. |

---

### B.2 Silent Parser, Model-Builder & `combineCards.py` Footguns

1. **`autoMCStats hist-mode = 0` silent morphing corruption (`ShapeTools.py:969–980`, `DatacardParser.py:612`):** The parser's own error string advertises `[hist-mode = 0]`, whereas the actual default is `1`. Passing `0` skips both `if hist_mode in [1]:` and `elif hist_mode in [2]:`, leaving `CMSHistFunc` morph storage empty so every shape systematic silently morphs as $h_0(1 + x)$ for $x \ge 1$!
2. **Phase-1 silent drops & unstripped `#` (`DatacardParser.py:370–466`):** Before the `rate` line, any line not starting with one of the 9 header keywords—including **misplaced systematic lines**—is dropped without a word. Simultaneously, inline `# comments` are *not* stripped before `rate` (breaking token counts on `shapes`/`observation`/`rate`), while extra trailing tokens past column `len(keyline)` *after* `rate` are silently ignored!
3. **Digit-prefix asymmetry & `process` swap prefix bug (`DatacardParser.py:409, 419, 502`):** Bin names starting with a digit raise `RuntimeError` (contradicting `settinguptheanalysis.md:31, 47, 237`!), while nuisance names starting with a digit are silently rewritten to `"theta" + name`. Auto-swapping the two `process` lines uses `re.match("-?[0-9]+", ...)` (prefix match!), breaking if a process name starts with a digit like `0jet_bkg`.
4. **`--X-exclude-nuisance` prefix-match misfire (`DatacardParser.py:496–501`):** Runs `re.match` *before* checking whether token 1 is `edit`, `group`, or `autoMCStats`—a veto pattern matching `"nuisance"` or a channel name silently deletes `nuisance edit` or `autoMCStats` directives!
5. **`rateParam` `"AND"` dictionary delimiter & double-scaling (`DatacardParser.py:335`, `combineCards.py:312`, `ModelTools.py`):** Keys `DC.rateParams` as `f"{bin}AND{proc}"` and splits back on `"AND"`—any channel or process containing substring `AND` (e.g., `BAND_SR`) corrupts `combineCards.py`! Two `rateParam` lines matching the same `(bin, proc)` silently multiply the process by the parameter **twice**; naming a `rateParam`/`extArg` `r` silently makes signal strength `r` scale backgrounds too; `k extArg 2 [5]` silently creates `k[2,5]` starting at `3.5` (`ModelTools.py:258–262`).
6. **`nuisance edit` traps (`NuisanceModifier.py`):**
   - `nuisance edit freeze <regex>` (`L388–397`) searches `flatParam`/`rateParam`/`discrete`/`extArg` first and only searches `DC.systs` inside `if not found:`—a regex matching even one `rateParam` silently skips every matching `lnN`/`shape`/`param`!
   - `nuisance edit add` (`L84`) omits `add_syst_id()`, breaking any subsequent `nuisance edit rename` on the added nuisance.
   - `changepdf` (`L298–308`) crashes on asymmetric `lnN` lists and zeroes `1.0` when converting `trG`/`unif`/`dFD` $\to$ `lnN`; `flip` (`L431–439`) on `[down, up]` only inspects `down` and inverts without swapping.
7. **`combineCards.py` silent bugs:**
   - `compareParamSystLines()` (`L167`) literally writes `if float(a[1]) != float(a[1]):`—comparing `a[1]` against **itself** and silently accepting conflicting symmetric `param` widths across cards! When a mismatch *is* caught, `L221` crashes with a `TypeError` (3 `%` placeholders, 1 argument).
   - `L263` writes `elif type in ("lnN", "gmM"):` checking Python's built-in `type` class instead of `pdf` (dead code); `-a/--asimov` is parsed and completely unimplemented.
   - **PR #1238 (`v10.6.0`) vs. deferred edits (`combineCards.py:107, 424–431`):** Runs with `evaluateEdits=False`, pruning all-`-` systematics *before* deferred `nuisance edit add`, while leaving lines emptied by `nuisance edit drop` to be pruned later by `DatacardParser.py` without removing them from `DC.groups` (crashing `doNuisancesGroups()`).
8. **`ShapeTools.py`, `ModelTools.py`, `Datacard.py` & `PhysicsModel.py` bugs:**
   - `ShapeTools.py:754–768` (`norm_rename_map`): When two channels reuse the same workspace PDF `oname` with `<oname>_norm`, Channel 1 renames `<oname>_norm` in place inside `self.wsp` and imports it; Channel 2 renames it *again* and imports a second independent copy—**silently decoupling their normalizations!**
   - `ShapeTools.py:404`: `--optimize-simpdf-constraints=cms` guards `addExtraConstraints` on `if len(self.DC.systs)`, silently dropping all `autoMCStats` constraints when explicit `systs` is empty! (`lhchcg` at `L327` also duplicates `nuisPdfs` in `model_b`.)
   - `ShapeTools.py:254–255` (`v11.1.0`, fixed `main` `0c1c611`): Blindly stripped `"_prod"` from any process name ending in `_prod`, crashing Poisson `autoMCStats`.
   - `ShapeTools.py:351` (`v11.1.0`, fixed `main`): `--use-histsum` without `--no-wrappers` passed `CMSHistSum` to `CMSHistFuncWrapper` (`TypeError`).
   - `ShapeTools.py:818, 833`: `TH1:xvar` syntax crashes with `NameError: _neverDelete`.
   - `ShapeTools.py:1041`: Scaled `shape` systematic on `RooParametricHist` passes `coeffs.find(syst)` instead of `<syst>_scaled_...` (`nullptr` crash!).
   - `ModelTools.py:1043`: Prints `"Missing variable %s declared as flatParam, will create one!"`—and does **not** create it! `ModelTools.py:124` (`doSet`) uses `extend=kFALSE`, dropping `"f"` in `FractionModel.py`; `ModelTools.py:607–615` (`constr` auto-dependency regex) breaks on scientific notation `1e-3`, `@0`, and functions other than `TMath::Exp` (and forces `verbose = 10`!).
   - `Datacard.py:165`: `print_structure()` ends with `self.binParFlags = {}`, destroying `autoMCStats` config! `Datacard.obs(bin)` is shadowed by `self.obs` dict.
   - `PhysicsModel.py:835, 919` & `LHCHCGModels.py:59`: `FloatingXSBRHiggs` crashes in `ModelTools.py:171` (`POI` set `None` until `done()`); `RatioBRSMHiggs` executes `list - set` (`TypeError`); `LHCHCGModels` `K1`/`K2`/`K3`/`L1` default `BRU=1` leaves 10 width/mass parameters **completely unconstrained** unless user cards include `BRU_rules` (`L59` also references undefined `bbH_pdf`).
   - `DataFrameWrapper.py:37–50`: `read_excel` passes `self.path` (with `:sheetname`) instead of `filepath`; `read_html` returns a `list` instead of a `DataFrame`.

---

### B.3 Dead CLI Options, Silent `exit(0)` & Broken Controls

| Component | Flag / Code (`File:Line`) | Broken / Silent Behavior |
|---|---|---|
| **`CascadeMinimizer`** | `improve()` (`CascadeMinimizer.cc:115`) | Unconditionally resets `strategy_ = DefaultStrategy()`, breaking `setStrategy()` and `--setRobustFitStrategy`! |
| **`CascadeMinimizer`** | `--cminSetZeroPoint 0` (`CascadeMinimizer.cc:737, 782`) | Declared with `default_value(true)` and read via `vm.count("cminSetZeroPoint")` (always `1`!)—**impossible to disable from CLI**. |
| **`CascadeMinimizer`** | `--cminPreScan`, `--cminSingleNuisFit` (`L779, 781`) | Parsed on CLI and **never referenced anywhere** in C++. |
| **`CascadeMinimizer`** | Invalid `--cminDefaultMinimizerType`/`Algo` or `--cminFallbackAlgo` (`L790, 823, 832`) | Prints error to stderr and calls **`exit(0)`** (faking success to Condor/Slurm/CI!). |
| **`CascadeMinimizer`** | `hesse()` (`CascadeMinimizer.cc:340`) | Returns `iret != 1`, treating Minuit2 error codes `-1, 2, 3, 4` (failed inversion, non-PD) as **success**. |
| **`MarkovChainMC`** | `--adaptiveBurnIn`, `--burnInFraction` (`MarkovChainMC.cc:323–332`) | Applied to `oldInterval`, which is immediately deleted by `mcInt.reset(newInterval)`—**completely dead** during `runOnce()`! |
| **`MarkovChainMC`** | `--updateProposalParams`, `--propHelperUniformFraction` (`L275–278`) | Set *after* `ph.GetProposalFunction()`—**completely dead**! |
| **`Combine.cc` / `utils.cc`** | `--hintStatOnly` (`L299–305`); `t_cpu`/`t_real` (`L325`); `-s -1` (`combine.cpp:199`); `--pickToy` (`combine.cpp:215`); `utils.cc:950` | `--hintStatOnly` has identical `if`/`else`; `t_cpu`/`t_real` permanently `0.0`; `-s -1` leaks `FILE*` from `popen("openssl rand 8")`; out-of-range `--pickToy` hits `assert(0)`; `utils.cc:950` omits `throw` before `std::invalid_argument(...)`! |
| **`Combine.cc`** | `-t N --toysFrequentist` (`Combine.cc:1020–1022`) | Bypasses `combineCreateNLL` and hardcodes `minim.setStrategy(1)`, ignoring `--cminDefaultMinimizerStrategy` and `--nllbackend`. |
| **`MultiDimFit`** | `--algo stitch2d` (`L144`); `--saveFitResult`; `--robustHesse 1` + `--out` (`L264`) | `doStitch2d` body is commented out (no-op); `--saveFitResult` silently ignored outside `none`/`singles`; `--robustHesse 1` ignores `--out` and writes to CWD. |
| **`Combine.cc` (`v11.1.0`)** | `--floatParameters all`, `--freezeParameters allConstrainedNuisances`, `--freezeNuisanceGroups ^grp` (`L634, 668, 720`) | Dereferences `nullptr` when a model has 0 constrained nuisances (fixed in `main` commit `585471a`; also fixed `rgx{...}=-inf,inf` and missing-brace infinite loop). |

---

### B.4 Environment, ROOT Interpreter & Platform Footguns

1. **Mandatory `ulimit -s unlimited` segfaults (FAQ #16):** Deep recursive RooFit object graphs inside `text2workspace.py` (and `RooHistPdf` AD runs) overflow Linux's default 8 MB thread stack and segfault without `ulimit -s unlimited`.
2. **CMake in-source infinite symlink cycle & stale version (`CMakeLists.txt:3, 77`):** `CMakeLists.txt` symlinks `build/HiggsAnalysis/CombinedLimit -> ${CMAKE_CURRENT_SOURCE_DIR}`. Following `docs/index.md:134` (`mkdir build; cd build; cmake ..`) creates an infinite directory cycle (requiring out-of-source `../build_combine`, as `pixi.toml` warns). `CMakeLists.txt:3` still hardcodes `VERSION 10.2.1` post-`v11.1.0`.
3. **Cling `LD_LIBRARY_PATH` cold-CVMFS crawl (`main` commit `6c543b6`):** Before `main` explicitly preloaded `gSystem->Load("libRooFitCodegen")`, `--nllbackend codegen` triggered Cling to scan every shared library on `LD_LIBRARY_PATH` across CVMFS.
4. **Private-member `reinterpret_cast` schema hacks (`RooBernsteinFast.h:43–50`, `classes_def.xml:225–245`):** To inherit ROOT's vectorized/AD base classes without breaking old workspaces, `RooBernsteinFast::ioStreamerPass2()` and `RooDoubleCBFast::migrateFromV1()` look up `TClass::GetDataMember(...)->GetOffset()` and mutate private base-class members via raw pointer arithmetic (`RooDoubleCBFast` only activates on **ROOT $\ge 6.38.02$**, staying standalone on `CMSSW_16_0_0`'s ROOT `6.36.07`!).
5. **Large-yield counting-card instability & the `combineCards.py -S` hack (FAQ #9, issue #498):** Pure counting experiments with large yields become slow/numerically unstable in Combine, forcing physicists to convert counting cards into fake 1-bin shape cards (`combineCards.py -S` $\to$ `shapes * * FAKE`) paired with `--robustHesse 1`.
6. **`GSLMultiMin` segfault & macOS/standalone breaks:** `--cminDefaultMinimizerType GSLMultiMin` segfaults in tested Combine runs (`combine_fit_baseline.md:462–463`); `test/plotTestStatCLs.py:14–15` hardcodes `$CMSSW_BASE` (crashing standalone CMake/Conda/Pixi installs); `combineTool.py` unconditionally executes `import pandas as pd` at startup via `EnhancedCombine.py:8`.

---

### B.5 Confusing Legacy Names, Misleading Labels & Doc-vs-Code Lies

| Misleading Name / Doc Claim | Exact Source Location | Ground-Truth Code Reality (`v11.1.0` / `main`) |
|---|---|---|
| **`CLs+b` / `CLb`** | Legacy RooStats / old tutorials | Modern LHC notation (`v9.1.0+`): `CLs+b` $= p_\mu$, `CLb` $= 1 - p_b$, $\mathrm{CL}_s = p_\mu / (1 - p_b)$ (not a $p$-value!). |
| **`--rule CLsplusb`** | `docs/part3/commonstatsmethods.md:42, 301` *(still unfixed in `main` diff L146!)* | **Throws `std::invalid_argument`!** Real flag is **`--rule Pmu`** (plus `CLs`, and `FC` in `HybridNew`). |
| **`shapes_fit_sb`** | `docs/part3/nonstandard.md:190` | Actual directory in `fitDiagnostics.root` is **`shapes_fit_s`** (while the tree is named `tree_fit_sb`). |
| **`covariance_fit_b` / `covariance_fit_s`** | `FitDiagnostics.cc:355, 484`; `nonstandard.md:30–31` | Calls `res->correlationHist()`—they are **correlation matrices**, NOT covariance matrices! |
| **`--X-no-optimize-bound-nusances`** | `DatacardParser.py` | Typo `"nusances"` is permanently baked into the CLI flag. |
| **`--algo` vs. `--algorithm`** | `MultiDimFit` vs. `GoodnessOfFit` | `MultiDimFit` defines `--algo` (default `none`); `GoodnessOfFit` requires `--algorithm` (no default; `--algo` works only via boost prefix matching!). |
| **`autoMCStats` bin numbering & `hist-mode`** | `bin-wise-stats.md`; `DatacardParser.py:612` | `prop_bin<ch>_bin<j>` is **0-based** (`0..N-1`), while `TH1`/`ValidateDatacards` are **1-based**; error message claims `[hist-mode = 0]` while real default is `1` and `0` corrupts morphing. |
| **`--pullDef compatAsym`** | `python/calculate_pulls.py:24–28`; `nonstandard.md:148` | **4 simultaneous algebra/precedence bugs:** `1.0 / sx0 * sx0 == 1.0`, missing `/ (sx*sx)` on `x`, variance `sxo` squared again in `(sx*sx + sxo*sxo)**0.5`, wrong numerator `x - xo`, and **zero CI tests**! |
| **`diffNuisances.py` approx impact & lower error** | `test/diffNuisances.py:160, 288, 409`; `nonstandard.md:84` | Computes $\hat\sigma_\theta \rho \hat\sigma_\mu = \operatorname{Cov}(\theta,\mu)$ instead of $\rho\hat\sigma_\mu$ (wrong units/scale!); `L288` checks `getErrorLo() > 0` (always false since RooFit stores negative `getErrorLo`—silently discarding asymmetric lower errors!); `L160` `",".join()[...]` raises `TypeError` on invalid `--sortBy`. |
| **`plot1DScan.py` $1\sigma$ interval** | `python/util/plotting.py:1039–1041`, `scripts/plot1DScan.py:67–69, 198` | When $2\Delta\text{NLL}$ never crosses `1.0`, ignores `valid_lo/hi = False` and **silently prints the scan boundaries `[x_min, x_max]` as the 68% CL uncertainty!** |
| **`leeFromUpcrossings.py`** | `test/leeFromUpcrossings.py` (`v11.1.0`) | Hardcoded `mhmin, mhmax = (0, 999)` (silently dropping $m > 999$ GeV!), never sorted graph, indexed `graphUp` with `range(n)` instead of `range(n2)` (all 3 fixed on `main`: `7252f69`, `e9af8b1`, `6426692`). |
| **Doc formula & example errors** | `CombineLikelihoodEqns.png`, `settinguptheanalysis.md:133–138`, `nonstandard.md:516, 551, 605`, `regularisation.md:124`, `simplifiedlikelihood.md:41, 127, 227` | `CombineLikelihoodEqns.png` has algebra typos in `logKappaForX`; `settinguptheanalysis.md` omits $+f(0)$ and flips the sign of $\delta^-$ for $\nu < -1$; `nonstandard.md` uses nonexistent `myIndex=-1` and writes $M^{1/N}$ instead of $M^{2/N}$ for `RooSplineND`; `regularisation.md:124` writes `@0-2*@2+@1` (wrong curvature stencil!); `Combine.cc:741–745` still contains a ghost error telling users to pass `-S 0` (removed in 2019). |

---

### B.6 `CombineHarvester` & `combineTool.py` Ecosystem Mismatches & Broken Seams

1. **Incomplete `v10.0.0` migration seam (`CombineToolBase.py:245, 380`, `crab.py:13–17`, `opts.py:3–12`):**
   - Migrating `combineTool.py` from `CombineHarvester` into Combine turned `/` into `.` (`$CMSSW_BASE/src/HiggsAnalysis.CombinedLimit/scripts/do_nothing_cfg.py`) and never copied `do_nothing_cfg.py`, `FrameworkJobReport.xml`, `copyRemoteWorkspace.sh`, or `input/job_prefixes/job_prefix_*.txt`—breaking **`--job-mode crab3`** and named **`--prefix-file`** with `FileNotFoundError` out of the box in `v11.1.0`!
   - `CombineHarvester v4.0.0` left behind a stale, diverged copy of `CombineTools/python/combine/*.py` (still using `six.moves`, legacy `--setPhysicsModelParameters`, and crashing `CovMatrix.py`).
   - All 8 `--opts` presets in `python/tool_base/opts.py` use Combine v6/v7 removed CLI flags (`--minimizerStrategy`, `--minimizerTolerance`, etc.) and crash `v11.1.0`.
   - Batch-backend footguns: `interactive` uses `os.system` and silently swallows non-zero exit codes; `slurm` indents `case` commands by 2 spaces so `startswith("combine")` fails and **silently drops `--pre-cmd`**; `condor` ignores `--job-dir`/`--prefix-file` and limits retries to `3` despite its comment claiming `5`; `T2W.py:88` uses bash-only `&>`, piping `combineCards.py` stderr warnings directly into the combined datacard!
2. **`CombineHarvester::ParseDatacard` vs. Combine `DatacardParser.py` mismatches (`CombineHarvester_Datacards.cc`):**
   - **Silently drops EVERY `gmN` line (`L495`):** Because `gmN` has an extra count column $N$, `words[i].size() - 1 == words[r].size()` evaluates false and skips the entire line!
   - **Ignores wildcard `autoMCStats` patterns other than literal `*` (`L475–483`):** `CR_* autoMCStats 10` is stored literally under key `"CR_*"` and never matched.
   - Blindly prepends the datacard directory to absolute shape paths starting with `/`.
   - `cb.deep()` (`CombineHarvester.cc:88–170`) omits copying `auto_stats_settings_`; `SplitSyst()` (`CopyTools.h:114–119`) forgets to scale `value_d` and omits `CreateParameterIfEmpty`; `AutoRebin.cc` leaks `TH1*` clones and divides by zero when `bin_threshold == 0`.
3. **`ValidateDatacards.py` / `ValidationTools.cc` silent blind spots:**
   - `CheckNormEff` (`L158–163`) checks ONLY `value_u()` for `lnN`—blind to a $-90\%$ downward asymmetric `lnN 0.1/1.05`!
   - Blind to `shapeN`/`shapeN2`/`shapeU` and same-sided asymmetric `lnN` (non-convex NLL!).
   - **All-or-nothing `is_shape_card` kill-switch (`L382–388`):** A single parametric or `FAKE` counting process anywhere in a multi-channel card sets `is_shape_card = 0`, silently skipping **all shape checks across the entire datacard!**
   - Always exits with status code **`0`**; `ValidateDatacards.py:133` passes 3-level `smallShapeEff1bin` to 2-level `print_process_info`; `HistErrorsAreSqrtN` leaks every cloned `TH1*` and false-positives on genuine unit-weight MC; `CheckEmptyBins` ignores signal presence (contradicting `validation.md:209`).
4. **`PostFitShapesFromWorkspace` subtle traps (`PostFitShapesFromWorkspace.cpp`, `CombineHarvester_Evaluate.cc`):**
   - **`--freeze PARAM=VAL` covariance flaw (`L155, 163`):** Freezes parameters during `fit.randomizePars()` without computing the **Schur-complement conditional covariance** $\Sigma_{AA|B} = \Sigma_{AA} - \Sigma_{AB}\Sigma_{BB}^{-1}\Sigma_{BA}$, systematically **overestimating** post-fit bands whenever frozen parameters correlate with floating nuisances!
   - **Internal estimator inconsistency:** 1D `GetShapeWithUncertainty` (`L177–184`) computes sample-mean-centered RMS ($\div N$, `float` accumulator), while 2D `Get2DShapeWithUncertainty` (`L261–269`), scalar `GetUncertainty` (`L96–100`), and `FitDiagnostics` compute nominal-centered RMS!
   - Runs **independent** 500-toy draw loops for each process, `TotalBkg`, `TotalSig`, and `TotalProcs` (introducing uncorrelated MC jitter between components and totals), calls `GetRateCovariance` twice via `GetRateCorrelation`, and writes `covar`/`correl` inside the channel loop ($O(N_{\text{bins}}^2)$ duplicate ROOT cycles!).
5. **Orchestration & Plotting script bugs:**
   - **`Impacts.py` (`L219, 247–276`):** Failed conditional refits skip `commitPoint`; `Impacts.py` **silently omits those (often highest-impact!) nuisances from `impacts.json` and exits `0`**; Stage 2 (`--doFits`) wastes minutes running Python `Minuit2/minos` pre-fit constraint fits on every NP only to discard the result.
   - **`AsymptoticGrid` (`LimitGrids.py:131–149`):** Appends `(xvals, yvals)` ONLY inside the `obs` branch—running with `--run blind` or `--run expected` outputs **empty/corrupted `TGraph2D`s**!
   - **`HybridNewGrid` (`LimitGrids.py:610–705`):** `--from-asymptotic --output` queues `hadd` and dependent `combine --grid` jobs into the **same `flush_queue()`** (guaranteed race condition under `--parallel > 1` or batch!); `FC: true` interpolates Python lists verbatim into shell commands (`--setParameters ['r=1.0']`).
   - **`plotting.py` & `plot*.py`:** `LimitBandTGraphFromJSON` (`plotting.py:768`) passes 1-element `array("d", [0])` for `exl`/`exh` to `TGraphAsymmErrors(n, ...)` (**C++ OOB read whenever $n > 1$**!); `DrawCMSLogo` (`L1362`) uses Python 3 float division `iPosX / 10`; `plotImpacts.py:478` ignores computed `min_pull/max_pull` and hardcodes `[-2.9, 2.9]` (clipping pulls $> 2.9\sigma$), crashes `--summary` if $< 10$ NPs, and mis-normalizes its Gaussian overlay by $50/49$; `plotLimitGrid.py` omits `type=float` on `--CL` and overwrites `--bin-method`; `plotLimits.py`/`plotGof.py` pass CLI `--pad-style` directly to raw Python **`eval()`**; `TaylorExpand.py` crashes in 3 places under Python 3; `CollectLimits --toys` crashes with `KeyError: 'obs'` when `iToy == 0` comes first.
   - **`test/simplifiedLikelihoods/` completely broken in Python 3:** `makeLHInputs.py` uses Python 2 `.iteritems()`, closes `outFile` *inside* the `for whichFit` loop (crashing after the first fit), never fills `aggregateM1/M2/M3` (outputs all zeros!), and declares `--config` as `store_true`; `convertSLRootToPython.py:80` crashes whenever `-t` is omitted.
   - **`docs/part6/view_datacard.html`:** Collects layout warnings in `this.warns` and **never renders them** in the DOM; breaks on `gmN` and `jmax *`; fetches Vue 2 / Less 3 from `cdn.jsdelivr.net` (dead offline).

---

## 3. Category C — Architectural & Performance Bottlenecks

> **Definition:** Structural design properties of Combine and RooFit that dominate runtime, memory consumption, developer ergonomics, and modern hardware utilization.

### C.1 RooFit Computation-Graph Overhead & `text2workspace.py` Serialization Bloat

- **Two-stage binary compilation tax:** Because `combine` cannot fit an ASCII datacard directly without shelling out to `text2workspace.py`, every run either pays a slow Python/PyROOT model-compilation startup (minutes on Run 2/3 combinations with hundreds of bins and thousands of nuisances, scaling $O(N_{\text{bins}} N_{\text{syst}})$ in Python loops) or manages fragile immutable `.root` `RooWorkspace` blobs.
- **Graph explosion & stack overflows:** Every process yield, `AsymPow`, `RooProduct`, morphing coefficient, and `autoMCStats` bin parameter becomes a heap-allocated `RooAbsArg` node wired with raw server/client pointer lists (`RenameDupObjs`, `fullClonePdf`, `RooCustomizer`). Large combinations exceed Linux's 8 MB stack during recursive RooFit serialization/traversal, forcing `ulimit -s unlimited` (FAQ #16).
- **Mitigation flags expose the pain:** Combine accumulated an entire tier of structural workarounds just to keep workspaces manageable—`--no-b-only` / `--for-fits` (halves workspace build time/size by dropping `model_b`), `--use-histsum` (`CMSHistSum`, fusing $N_{\text{proc}}$ separate `CMSHistFunc` graphs into contiguous bin arrays for $\sim 40\text{–}60\%$ RAM/CPU savings—though broken without `--no-wrappers` until `main`'s `CMSHistSumWrapper`), `--no-wrappers` (trades away post-fit per-process shapes for build speed), `--optimize-simpdf-constraints=cms|lhchcg` (avoids duplicating constraint trees onto every channel), `--X-pack-asympows` (packs `AsymPow` nodes into `ProcessNormalization`), and `FileCache` (250-file cap). Meanwhile, `RooParametricShapeBinPdf` still instantiates `xBins + 1` separate RooFit integral objects per channel.

### C.2 `CascadeMinimizer` Heuristics, Finite-Difference Gradients & Strategy Overhead

- **Finite-difference dominance:** On the production `"combine"` backend (`CachingSimNLL`), Minuit2 has **no analytic gradients**; every gradient evaluation requires $O(N_{\text{par}})$ full likelihood evaluations, and default **`--cminDefaultMinimizerStrategy 1`** runs **HESSE** ($O(N_{\text{par}}^2)$ second-derivative evaluations!) after every MIGRAD call—even inside `AsymptoticLimits` where no covariance matrix is ever used (FAQ #8).
- **Repeated `remakeMinimizer()` & `RobustHesse` quadratic blowup:** On `"combine"` with analytic BB enabled, `CascadeMinimizer` reconstructs `RooMinimizer` around `improve()`, `hesse()`, and `minos()`. Because `improve()` disables analytic BB on exit (`CascadeMinimizer.cc:323`), `hesse()` and `RobustHesse` evaluate finite differences over **every merged Barlow-Beeston bin parameter numerically**, scaling as $O((N_{\text{nuis}} + N_{\text{BB}})^2)$!
- **Loose `0.1` tolerance & heuristic cascades:** Default `--cminDefaultMinimizerTolerance 0.1` stops fits $\sim 5\times 10^{-4}$ away from the true minimum (producing noisy `deltaNLL` baselines and tolerance-sensitive Minos boundary failures, `combine_fit_baseline.md:437–450`). To survive ill-conditioned RooFit surfaces, analysts pile on cargo-cult `--cminFallbackAlgo` cascades, `--cminPreFit`, `--cminApproxPreFitTolerance`, and `--robustFit 1` manual 1D crossing scans.
- **Discrete profiling combinatorial cliff:** `RooMultiPdf` introduces piecewise-smooth cusps where HESSE/Minos fail; exhaustive scanning scales as $\prod_c M_c$, forcing greedy coordinate descent (`iterativeMinimize`, max 15 iterations) or 3-mode `multipleMinimize` with hardcoded `maxDeviation = 5` pruning and fragile channel-masking `--X-rtd` recipes.

### C.3 Automatic Differentiation (`--nllbackend codegen` / Clad) Blockers

Although Combine `v10.1–v11.1.0` + `main` invested heavily in ROOT 6.36+ `EvalBackend` (`cpu`, `codegen`) and Clad reverse-mode AD (`CombineCodegenImpl.cxx`, `ChannelSumNLL`), **AD remains non-production and blocked on the majority of real CMS binned analyses** (`Combine.cc:1271`: *"WARNING! ... This code path is not validated. Please don't use it for production!"*):

1. **Only 6 classes (`v11.1.0`) / 7 classes (`main`) have `codegenImpl` (Stage 5A IR-09):** `AsymPow`, `ProcessNormalization` (also the *only* Combine class implementing `doEval()` for `cpu`), `FastVerticalInterpHistPdf2`, `FastVerticalInterpHistPdf2D2` *(buggy for $N_x \ne N_y$ or $>1$ morph!)*, `VerticalInterpPdf`, `RooParametricHist` *(buggy double `code.str()` & UB `getObs()`!)*, plus `RooPower` on `main` (`0dd4f49`, with custom Clad pullback `powerIntegral_pullback`). `RooBernsteinFast` (`v11.1.0`) and `RooDoubleCBFast` (`main`, ROOT $\ge 6.38.02$ only) obtain AD via upstream ROOT inheritance.
2. **`autoMCStats` is completely blocked for `codegen`:** Zero `codegenImpl` or `doEval()` exists for `CMSHistFunc`, `CMSHistSum`, `CMSHistErrorPropagator`, `CMSHistFuncWrapper`, `CMSHistSumWrapper`, or `RooRealSumPdf` analytic integrals. `test/testCreateNLL.cxx:382–385` explicitly marks **`Codegen_AnalyticOn` and `Codegen_AnalyticOff` as `ExpectFail`**! Moreover, closed-form analytic Barlow-Beeston profiling only exists inside `CachingSimNLL`, never on `cpu`/`codegen`.
3. **Missing core CMS features on RooFit backends:** User channel masks (`mask_<ch>`) are silently ignored in both `v11.1.0` and `main` (`ChannelSumNLL`); `RooMultiPdf` discrete profiling throws on ROOT $< 6.38$; all specialized physics PDFs (`CMSInterferenceFunc`, `RooSplineND`, `RooEFTScalingFunction`, `RooParametricHist2D`, `HZZ4L_*`, etc.) lack `codegenImpl`; `FitDiagnostics` must revert its own pre-fit nuisance fit back to `"combine"`; and `--nllbackend` is only wired into `FitterAlgoBase` (unreachable from `AsymptoticLimits`, `Significance`, `GoodnessOfFit`, `HybridNew`).
4. **JIT compilation startup tax:** Cling/Clad JIT compilation adds substantial cold-start latency (aggravated on CVMFS before `main`'s `libRooFitCodegen` preload) and struggles with `TMath::LnGamma` (falling back to numerical differentiation in `SimplePoissonConstraint`).

### C.4 Single-Threaded Execution & Multi-Process Orchestration Tax

`combine` is **strictly single-threaded** (no internal OpenMP/TBB/thread-pool parallelism across toys, grid points, mass points, or nuisance impacts; `HybridNew --fork` uses POSIX `fork()`, silently divides `--toysH` by `fork`, and is discouraged on batch nodes). Consequently:
- Every real analysis requires external multi-process/cluster orchestration (`combineTool.py` with `--parallel`, HTCondor, Slurm, or CRAB3), exploding single statistical questions into 3–6 sequential CLI stages and hundreds to thousands of loose `higgsCombine*.root` files that must be `hadd`ed or zipped (`HybridNewGrid`) and post-processed.
- `PostFitShapesFromWorkspace` compounds this by running independent 500-toy resampling loops per process/total and recomputing covariance inside `GetRateCorrelation`; `Impacts.py` compounds it by running redundant Python constraint minimizations during Stage 2.

### C.5 `runtimedef` Pointer-Cache & `static`-Init Architecture (`src/ProfilingTools.cc:43–71`)

```cpp
std::unordered_map<const char *, std::pair<int,int>> defines_;
std::unordered_map<std::string, int> definesByString_;
```

`runtimedef::get(const char *name)` caches values permanently keyed by **raw pointer address** `const char *`, and `runtimedef::set(const std::string&, int)` **never invalidates `defines_`**! Combined with widespread `static int flag = runtimedef::get(...)` locals across `CachingNLL.cc`, `CascadeMinimizer.cc`, `FitterAlgoBase.cc`, `ToyMCSamplerOpt.cc`, and `VectorizedCB.cc`, runtime defines mutated dynamically (such as `CascadeMinimizer::multipleMinimize` toggling `MINIMIZER_no_analytic`) remain silently stale inside any caller using the `const char *` overload (notably `FitterAlgoBase.cc:319, 325`!).

---

## 4. Master `--X-rtd` Runtime Define Reference Table (`v11.1.0` + `main`)

### 4.1 Parsing & Initialization Contract (`bin/combine.cpp:316–349`)

- **Syntax:** `--X-rtd NAME` sets `NAME = 1`; `--X-rtd NAME=VAL` parses `VAL` with C `atoi(VAL.c_str())` (`=1.5` $\to$ `1`, `=0.9` $\to$ `0`, `=4294967296` $\to$ `0`). Repeatable (`composing()`); **last occurrence wins**. Unknown names are silently accepted and stored without warning.
- **16 Default-ON "CMSDAS Defaults" (`bin/combine.cpp:316–335`):** `OPTIMIZE_BOUNDS=1`, `ADDNLL_RECURSIVE=1`, `ADDNLL_GAUSSNLL=1`, `ADDNLL_HISTNLL=1`, `ADDNLL_CBNLL=1`, `TMCSO_AdaptivePseudoAsimov=1`, `MINIMIZER_optimizeConst=2`, `MINIMIZER_rooFitOffset=1`, `ADDNLL_ROOREALSUM_FACTOR=1`, `ADDNLL_ROOREALSUM_NONORM=1`, `ADDNLL_ROOREALSUM_BASICINT=1`, `ADDNLL_ROOREALSUM_KEEPZEROS=1`, `ADDNLL_PRODNLL=1`, `ADDNLL_HFNLL=1`, `ADDNLL_HISTFUNCNLL=1`, `ADDNLL_ROOREALSUM_CHEAPPROD=1`.
- **Exhaustive Repository Count:** Direct scan of `combine_v11_1_0` and `combine_main` yields **56 active** defines in `v11.1.0`, **57 active** on `main` (`+SIMNLL_ROOFIT_MONOLITHIC`), **4 commented-out dead** defines (`CMIN_REVIEW_NUIS` [removed on `main`], `PLTSO_FULL_RESCAN`, `SIMNLL_CLONE`, `TMCSO_NoPrepareMultiGen`), and **3 phantom/removed documented** defines (`MINIMIZER_analytic`, `MINIMIZER_multiMin_hideConstants`, `MINIMIZER_multiMin_maskConstraints`) = **64 total entries**.

---

### 4.2 Group 1 — Safe Performance Tuning (21 Active Defines)

> *Mathematically equivalent on valid, well-behaved inputs (up to floating-point rounding); edge-case bugs or caveats are explicitly flagged.*

| Runtime Define | Default | Where Read (`main` / `v11.1.0`) | Exact Mechanism | Caveats / Edge Cases |
|---|---:|---|---|---|
| `ADDNLL_RECURSIVE` | **`1`** | `CachingNLL.cc:519` | Recursively flattens nested `RooAddPdf` inside `CachingAddNLL`. | Must set `=0` for non-recursive `RooAddPdf`s (`settinguptheanalysis.md:230`). |
| `ADDNLL_GAUSSNLL` | **`1`** | `CachingNLL.cc:453` | Vectorized fast evaluator for `RooGaussian` inside `makeCachingPdf`. | Disabled by `forceUnoptimizedConstraints()` in `BayesianToyMC`. |
| `ADDNLL_HISTNLL` | **`1`** | `CachingNLL.cc:452` (`static`) | Vectorized `FastVerticalInterpHistPdfV` path for vertical hist PDFs. | `static` cached on first `makeCachingPdf`. |
| `ADDNLL_CBNLL` | **`1`** | `CachingNLL.cc:457` | Vectorized `VectorizedCBShape` for `RooCBShape`. | **Caveat (FAQ #7 / Bug B16):** Crashes if `m` isn't dataset obs; broken for $\alpha < 0$ or $x > \mu + 10\sigma$ sorted. Set `=0` to bypass. |
| `ADDNLL_MULTINLL` | `0` | `CachingNLL.cc:454` | Uses `CachingMultiPdf` inside `makeCachingPdf` for `RooMultiPdf`. | Off by default (`CachingAddNLL` wraps `RooMultiPdf` via generic `CachingPdf` otherwise). |
| `ADDNLL_PRODNLL` | **`1`** | `CachingNLL.cc:455` | Lightweight `CachingProduct` evaluator for `RooProduct`. | CMSDAS default ON. |
| `ADDNLL_HFNLL` | **`1`** | `CachingNLL.cc:458` | Fast path for HistFactory / `FastHistoFunc` PDFs. | CMSDAS default ON. |
| `ADDNLL_HISTFUNCNLL` | **`1`** | `CachingNLL.cc:456` | `VectorizedHistFunc` fast path for `RooHistFunc`. | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_FACTOR` | **`1`** | `CachingNLL.cc:530` | Factors out common multipliers in `RooRealSumPdf` inside `CachingAddNLL`. | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_NONORM` | **`1`** | `CachingNLL.cc:695` | Skips redundant RooFit normalization integral for `RooRealSumPdf`. | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_CHEAPPROD` | **`1`** | `CachingNLL.cc:531` | Lightweight product caching inside `RooRealSumPdf` terms. | CMSDAS default ON. |
| `ADDNLL_ROOREALSUM_PRUNECONST` | `0` | `CachingNLL.cc:538` | Prunes constant-zero terms from `RooRealSumPdf` during setup. | Safe perf optimization; off by default. |
| `FAST_VERTICAL_MORPH` | `0` | `Combine.cc:854` | Calls `CMSHistFunc::EnableFastVertical()` & `CMSHistSum::EnableFastVertical()` for incremental `DiffMeld` on changed nuisances only. | Slight floating-point drift over long fits; `hasChanged()` *does* reset properly for `CMSExternalMorph` (Stage 5A IR-01). |
| `MINIMIZER_optimizeConst` | **`2`** | `CascadeMinimizer.cc:243, 509` (`static`) | Passed to `RooMinimizer::optimizeConst(val)` (`2` = cache + value tracking). | Set `=0` to debug stale constant-term caches in custom RooFit PDFs. |
| `MINIMIZER_freezeDisassociatedParams` | `0` | `CascadeMinimizer.cc:148, 606, 632` (`static`) | Freezes shape parameters belonging to inactive `RooMultiPdf` branches during discrete profiling. | Eliminates flat directions; `main` `f5895f9` fixes bug that unfroze user-frozen params afterward. |
| `MINIMIZER_multiMin_maskChannels` | `0` | `CascadeMinimizer.cc:633` (`static`) | Masks channels during `multipleMinimize` discrete scans (`1`: keep all discrete channels; `2`: keep only active discrete channel). | **Silently ignored** unless `MINIMIZER_freezeDisassociatedParams=1`; `CachingSimNLL`-only in `v11.1.0`, generalized to `SimNLLBase*` (`ChannelSumNLL`) on `main` `cf375fc` (IR-17). |
| `SIMNLL_GROUPCONSTRAINTS` | `0` | `CachingNLL.cc:944` (`static`) | Groups constraints into a single `RooProdPdf` block inside `CachingSimNLL`. | Off by default. |
| `CACHINGPDF_NOCHEAPCLONE` | `0` | `CachingNLL.cc:251, 267` | Disables `utils::fullClonePdf` cheap-cloning, falling back to full RooFit `cloneTree`. | Safer fallback for custom PDFs incompatible with `fullClonePdf`. |
| `CACHINGPDF_DIRECT` | `0` | `CachingNLL.cc:255, 272` | Evaluates PDF directly on original dataset without cloning (also triggered by PDF attribute `"CachingPdf_Direct"`). | Bypasses caching clone; slower or alters dirty-flag caching. |
| `CACHINGPDF_NOCLONE` | `0` | `CachingNLL.cc:248, 264` | Avoids cloning PDFs carrying attribute `"CachingPdf_NoClone"`. | **Unsafe** (`PerfTest.cpp:39`: `"! THIS ONE IS NOT SAFE YET"`); can alias state across channels. |
| `VECTCB_MODE` | `0` | `VectorizedCB.cc:34` (`static`) | Selects `VectorizedCBShape` kernel (`-1`: scalar fallback; `0`: default; `1..4`: SIMD/sorted variants). | Sorted modes fail for $\alpha < 0$ or $x > \mu + 10\sigma$; `-1` is safest if `ADDNLL_CBNLL=1`. |

---

### 4.3 Group 2 — Alters Numerical or Statistical Behavior (23 Active Defines)

> *Changes parameter bounds, error levels, convergence targets, likelihood terms, toy/Asimov distributions, or I/O semantics. Never treat as pure speedups.*

| Runtime Define | Default | Where Read (`main` / `v11.1.0`) | Exact Effect on Numbers / Model | Compatibility / Safety Notes |
|---|---:|---|---|---|
| `OPTIMIZE_BOUNDS` | **`1`** | `FitterAlgoBase.cc:701, 715` | Strips min/max bounds from `"optimizeBounds"`-tagged nuisances in `FitDiagnostics`, `MultiDimFit`, `ChannelCompatibilityCheck` and restores them afterward. | Setting `=0` forces `[-7,7]`/`[-4,4]` in `FitDiagnostics`/`MultiDimFit` too. |
| `UNBOUND_GAUSSIANS` | `0` | `FitterAlgoBase.cc:689` | Strips bounds from *any* nuisance whose `<n>_Pdf` passes `dynamic_cast<RooGaussian*>` (even `param`, `trG`, or unattributed Gaussians). | **Asymmetry bug:** `restoreBounds()` **never restores** bounds stripped by `UNBOUND_GAUSSIANS`! |
| `MINIMIZER_no_analytic` | `0` | `CascadeMinimizer.cc:176, 235, 337, 379, 390, 647–648, 826`; `FitterAlgoBase.cc:320, 326` | Disables closed-form analytic Barlow-Beeston profiling (hands `autoMCStats` Gaussians to Minuit). | **Hidden side effects (§A.2):** Skips `remakeMinimizer()`, silently changing Hesse/Minos `UP` from `0.5` $\to$ **`0.494473`** ($-1.1\%$ cov, $-0.55\%$ $\sigma$ even with zero BB params!) and running 1 minimize pass instead of 2; `FitterAlgoBase` hits the `const char*` stale pointer cache! |
| `ADDNLL_ROOREALSUM_BASICINT` | **`1`** | `CachingNLL.cc:767, 774, 990, 1125` (`static`) | Evaluates `RooRealSumPdf` extended integral as $\sum_i f_i \Delta x_i$ over cached bins. | **Critical:** Setting `=0` breaks `autoMCStats` analytic BB alignment (huge significance shifts, §A.5). |
| `ADDNLL_ROOREALSUM_KEEPZEROS` | **`1`** | `CachingNLL.cc:990, 1125` | Keeps zero-weight bins in `splitWithWeights()` for `RooRealSumPdf`. | **Critical:** Setting `=0` drops empty bins from extended integrals & corrupts `autoMCStats` (silently defeated by 0-constraint Bug B4!). |
| `MINIMIZER_rooFitOffset` | **`1`** | `CascadeMinimizer.cc:244, 510` (`static`) | Calls `RooMinimizer::setOffsetting(true)`. | Reduces floating-point cancellation on large NLLs. |
| `MINIMIZER_MaxCalls` | `0` | `CascadeMinimizer.cc:250` | Passes non-zero value to `RooMinimizer::setMaxFunctionCalls()` & `setMaxIterations()`. | Low values abort fits silently without failing all methods (`Significance` returns wrong $Z$). |
| `MINIMIZER_skipDiscreteIterations` | `0` | `CascadeMinimizer.cc:521` | Completely bypasses discrete profiling loop (`doMultipleMini = false`). | **Freezes `RooMultiPdf` envelope** at current category index! |
| `FITTER_NEW_CROSSING_ALGO` | `0` | `FitterAlgoBase.cc:406` | Switches `--robustFit 1` from `findCrossing()` to `findCrossingNew()`. | Stops at `\|nll - target\| < minTol` (`0.1` default!), shifting intervals by up to $\pm 0.1$ unless `--setRobustFitTolerance` is tightened! |
| `FITTER_DYN_STEP` | `0` | `FitterAlgoBase.cc:478, 504` (`static`) | Uses parabolic dynamic step scaling in `findCrossing()`. | Shifts `--robustFit 1` crossings by $\sim 10^{-3}$. |
| `FITTER_BOUND` | `0` | `FitterAlgoBase.cc:552` (`static`) | Keeps `findCrossingNew()` probes strictly within parameter bounds. | Only active with `FITTER_NEW_CROSSING_ALGO=1`. |
| `FITTER_NEVER_GIVE_UP` | `0` | `FitterAlgoBase.cc:553` (`static`) | Retries failed probes/bracketing in `findCrossingNew()`. | Can sharply increase runtime on flat likelihoods. |
| `SETPARAMETERS_AFTER_NLL` | `0` | `Combine.cc:493`; `FitterAlgoBase.cc:139, 239` | Delays `--setParameters` until *after* NLL construction. | Workaround when custom PDFs mutate parameter values during `createNLL`. |
| `NO_ADDNLL_FASTEXIT` | `0` | `CachingNLL.cc:512` (`static`) | Disables early return (`9e9` / `logEvalError`) on first invalid/negative PDF bin in `CachingAddNLL`. | Forces full loop evaluation; changes landscape outside physical domain. |
| `REMOVE_CONSTANT_ZERO_POINT` | `0` | `CachingNLL.cc:654` | Disables subtracting pre-fit `constantZeroPoint_` in `CachingAddNLL`. | Required with `--saveNLL` to compare absolute NLLs across identical model/data runs (e.g., `RooMultiPdf` fixed-index envelopes). |
| `SIMNLL_ROOFIT_MONOLITHIC` | `0` *(**`main`** only)* | `combine_main/src/Combine.cc:1317` | Disables `ChannelSumNLL` on `--nllbackend cpu\|codegen\|legacy`, reverting to `v11.1.0`'s monolithic `createNLLPassthrough`. | Drops `extraConstraints`, `ignoreConstraint`, `RooMultiPdf` penalty, and discrete channel masking on RooFit backends. |
| `TMCSO_AdaptivePseudoAsimov` | **`1`** | `ToyMCSamplerOpt.cc:142` (`static`) | Switches Asimov (`-t -1`) on high-bin unbinned channels (`nbins > 5000 && nev < 0.01*nbins`) to **MC-randomized** weighted pseudo-Asimov! | **Default ON:** Makes `-t -1` stochastic and seed-dependent on sparse unbinned models! |
| `TMCSO_PseudoAsimov` | `0` | `ToyMCSamplerOpt.cc:141` (`static`) | Unconditionally forces stochastic pseudo-Asimov MC sampling (`N = val * max(100*nev, 1000)`). | Makes all Asimov datasets stochastic. |
| `TMCSO_GenBinned` | `0` | `ToyMCSamplerOpt.cc:80` | Switches binned toy gen from Combine's custom `Poisson` histogram sampler to `BinnedNoWorkaround` (`pdf.generateBinned()`). | Changes binned toy sampling RNG stream and variable-bin handling. |
| `TMCSO_GenBinnedWorkaround` | `0` | `ToyMCSamplerOpt.cc:81` | Switches binned toy gen to `Binned` workaround mode (draws total yield separately). | Alternative RooFit `generateBinned` path. |
| `NO_INITIAL_SNAP` | `0` | `Combine.cc:865` | Skips saving `"clean"` / initial workspace snapshot for `nToys <= 0`. | Breaks methods/workflows expecting `"clean"` snapshot restoration. |
| `MCMC_STATIONARITY` | `0` | `MarkovChainMC.cc:451` | In `--readChains` only, runs experimental 30-chunk `stationarityTest()` rejecting non-stationary chains (`10 * Q25` clustering). | Ignored during live MCMC (`runOnce`). |
| `longName` | `0` | `FitDiagnostics.cc:154`; `MultiDimFit.cc:1184` | Appends mass/toy tags to `fitDiagnostics*.root` / `multidimfit*.root` filenames and snapshots. | Changes output filenames (I/O contract). |

---

### 4.4 Group 3 — Legacy, Debug, Broken, Dead & Phantom Defines (20 Entries: 13 Active + 4 Commented-Out + 3 Phantom)

> *Diagnostic printers, Run-1 compatibility relics, confirmed-broken runtime flags, commented-out dead code, and ghost defines still copied from old scripts.*

| Runtime Define | Status | Default | Where Found (`File:Line`) | Exact Mechanism / Warning |
|---|---|---:|---|---|
| `GENTLE_LEE` | **Active / BROKEN** | `0` | `CachingNLL.cc:652, 1032` | **Bug B2:** Intended `+25` soft penalty on negative bins with `\|w\| < 1e-2`, but `CachingAddNLL` executes `ret -= 25;` (wrong sign!), rewarding negative bins! |
| `SIMNLL_FASTGAUSS` | **Active / BROKEN** | `0` | `CachingNLL.cc:894` (`static`) | **Bug B3:** Converts `RooGaussian`/`RooPoisson` to fast variants with **no `else` branch**, silently deleting `RooBifurGauss`, `RooGamma`, `RooUniform`, `RooLognormal`, `dFD` constraints! |
| `DEBUG_MINIM` | **Active / BROKEN** | `0` | `ProfiledLikelihoodRatioTestStatExt.cc:394` (`main`) / `:410` (`v11.1.0`) | Controls whether `nllutils::robustMinimize` populates `RooFitResult *res`; when **`0` (default)** and a retry succeeds, `res->edm()` **segfaults** (Bug B7)! |
| `DBG_QUICKEXIT` | **Active / Debug Trap** | `0` | `CascadeMinimizer.cc:198` (`main`) / `:130` (`v11.1.0`) | Immediately calls **`exit(0)`** right after the approximate pre-fit inside `improveOnce()`! |
| `ADD_DISCRETE_FALLBACK` | **Active / Legacy** | `0` | `Combine.cc:535, 1170, 1181` | Hardcoded Run-1 CMS $H\to\gamma\gamma$ fallback scanning for discrete vars prefixed `"u_CMS_Hgg_env_pdf_"` when `discreteParams` is absent. |
| `ADDNLL_VERBOSE_CACHING` | Active / Debug | `0` | `CachingNLL.cc:459, 886` | Logs every PDF caching wrapper selected in `makeCachingPdf` and `CachingSimNLL::setup_`. |
| `CMIN_CENSURE` | Active / Debug | `0` | `CascadeMinimizer.cc:511` | Silences Minuit stdout/stderr via `CloseCoutSentry` inside `CascadeMinimizer`. |
| `DBG_GAUSS` | Active / Debug | `0` | `CachingNLL.cc:466` | Prints Gaussian constraint caching diagnostics. |
| `DEBUG_PLTSO` | Active / Debug | `0` | `ProfiledLikelihoodRatioTestStatExt.cc:158, 255, 394` | Enables verbose logging inside `ProfiledLikelihoodTestStatOpt`. |
| `HybridNew_Timing` | Active / Debug | `0` | `HybridNew.cc:1437` (`main`) / `:1333` (`v11.1.0`) | Logs per-point wall/CPU timing inside `HybridNew`. |
| `MINIMIZER_freezeDisassociatedParams_verbose` | Active / Debug | `0` | `CascadeMinimizer.cc:149` (`v11.1.0`: also `utils.cc:1105`) | Prints every parameter frozen/unfrozen when `MINIMIZER_freezeDisassociatedParams=1`. |
| `SIMNLL_NO_LEE` | Active / Debug | `0` | `CachingNLL.cc:877` | Suppresses `RooAbsReal::logEvalError()` reporting inside `CachingSimNLL::evaluate()`. |
| `fullCloneFunc_VERBOSE` | Active / Debug | `0` | `utils.cc:307` (`main`) / `:305` (`v11.1.0`) | Prints verbose clone-graph diagnostics in `utils::fullCloneFunc()`. |
| `CMIN_REVIEW_NUIS` | **Dead (Commented Out)** | — | `v11.1.0` `CascadeMinimizer.cc:891` *(deleted on `main`)* | Commented-out `collectIrrelevantNuisances` diagnostic; silent no-op. |
| `PLTSO_FULL_RESCAN` | **Dead (Commented Out)** | — | `ProfiledLikelihoodRatioTestStatExt.cc:159` (`v11.1.0:170`) | Commented out in `ProfiledLikelihoodTestStatOpt::Evaluate`; silent no-op. |
| `SIMNLL_CLONE` | **Dead (Commented Out)** | — | `CachingNLL.cc:879` (`v11.1.0:878`) | Commented out (`// never clone`); silent no-op. |
| `TMCSO_NoPrepareMultiGen` | **Dead (Commented Out)** | — | `ToyMCSamplerOpt.cc:84` (`v11.1.0:83`) | Commented out unbinned `prepareMultiGen` block; silent no-op. |
| `MINIMIZER_analytic` | **PHANTOM (Non-Existent)** | — | **0 occurrences** in `v11.1.0` or `main` | **Widely copy-pasted myth!** Analytic Barlow-Beeston is ON by default since `v8.2.0`; passing `--X-rtd MINIMIZER_analytic` is a total silent no-op. |
| `MINIMIZER_multiMin_hideConstants` | **PHANTOM (Removed)** | — | **0 occurrences** in `v11.1.0` or `main` | Listed in `v8.1.0` (`HIG-19-005`) release notes; no longer read anywhere in C++. |
| `MINIMIZER_multiMin_maskConstraints` | **PHANTOM (Removed)** | — | **0 occurrences** in `v11.1.0` or `main` | Listed in `v8.1.0` (`HIG-19-005`) release notes; no longer read anywhere in C++. |

---

## 5. Evolution & Deprecation Debt (`v7/v8 -> v10.3.1 -> v11.1.0 -> main`)

### 5.1 Why Combine Ended Up With Today's Awkward Interfaces

Combine's modern friction is the direct result of five historical layers piled atop one another without ever breaking the underlying RooFit/CMSSW substrate:

1. **Run 1 / `v3–v7` CMSSW & RooStats Legacy (2013–2019):** Built originally as a thin CMSSW plugin wrapping ROOT 5 `RooStats` (`ProfileLikelihood`, `MaxLikelihoodFit`, `Asymptotic`, `-S 0`, `HLFactory`, `SequentialMinimizer`, PROOF). Because RooFit's scalar tree evaluator was too slow for Run 1 Higgs combinations, physicists bolted on a parallel hand-vectorized likelihood engine (`CachingSimNLL`/`CachingAddNLL`, `FastTemplate`, `SimpleGaussianConstraint`, `VectorizedCBShape`) controlled by an ad-hoc global `runtimedef` map (`--X-rtd`) rather than clean typed configuration.
2. **The `v8.0.0` Partial CLI Cleanup (2019–2020):** Removed `-S 0` (replacing it with `--freezeParameters allConstrainedNuisances`), deleted the legacy method names `MaxLikelihoodFit`, `Asymptotic`, and `ProfileLikelihood` (exiting `1003`), enabled analytic Barlow-Beeston by default (`v8.2.0`), and introduced mkdocs docs—yet left ghost error messages citing `-S 0` (`Combine.cc:741`), dead `ProfileLikelihood` code inside `Significance.cc`, legacy `v6/v7` flags inside `opts.py`, and abandoned `docs/releaseNotes.md` in April 2019.
3. **`v9.0.0–v9.2.1` SemVer & Python 3 Transition (2023–2024):** Adopted Semantic Versioning, moved development to `main`, renamed `CLs+b`/`CLb` $\to$ $p_\mu$/$1-p_b$ (while leaving `--rule CLsplusb` broken in docs), added pandas `DataFrameWrapper` and `What Combine Does`, and finally switched workspace nuisance collections to deterministic ordering in `v9.2.1`.
4. **The `v10.0.0` EL9 / ROOT 6.30 Shift & Incomplete `CombineHarvester` Split (2024–2025):** Merged `combineTool.py` and the 6 `plot*.py` scripts from `CombineHarvester` into Combine (PRs `#902`, `#970`), but left behind broken dot-paths (`HiggsAnalysis.CombinedLimit/...`) missing CRAB/job-prefix assets, kept `ValidateDatacards.py` and `PostFitShapesFromWorkspace` exclusively in `CombineHarvester`, and dropped Python 2 in `v10.3.0` (leaving unported Python 2 scripts like `test/simplifiedLikelihoods/makeLHInputs.py` broken in tree). Meanwhile, packaging fragmented across **7 installation recipes** (CMSSW SCRAM, Standalone CMake, LCG CVMFS, Conda, Pixi, Apptainer CVMFS, Docker, plus deprecated CernVM).
5. **The `v10.1–v11.1.0–main` ROOT 6.36–6.40 AD & AI-Agent Era (2025–2026):** Trying to retrofit ROOT's new `EvalBackend` (`cpu`/`codegen`) + Clad AD onto 15-year-old custom Combine PDFs required factoring math into `CombineMathFuncs.h`, rewriting `RooBernsteinFast` and `RooDoubleCBFast` via `TClass` `reinterpret_cast` private-member schema rules, building `ChannelSumNLL` to emulate `CachingSimNLL` (still missing user channel masks and analytic BB!), and—in the ultimate acknowledgement of Combine's accumulated complexity—shipping **`combagent`**, an LLM AI Assistant (`v10.6.1–v11.1.0`, promoted to top-level nav on `main`) backed by MCP servers indexing docs, source code, `cms-talk`, and archived HyperNews just to help physicists diagnose errors and choose flags.

---

### 5.2 Exact Oracle Drift Ledger: `v10.3.1` (`combine-fit v0.3.2` Baseline) $\to$ `v11.1.0` $\to$ `main`

Because `combine-fit v0.3.2` was validated against Combine **`v10.3.1`** (2025-11-05), every item below represents concrete behavioral, numerical, or CLI drift between `v10.3.1` and modern Combine (`v11.1.0` + `main` through Nov 2026):

| Version / Commit | Subsystem | Exact Change Since `v10.3.1` | Compatibility Impact |
|---|---|---|---|
| `v10.3.2` (PR #1166) | Parameter Utils | Added explicit `RooRealVar` clamping in utils. | Superseded by PR #1209 throw for `--setParameters`. |
| `v10.4.1` (PR #1137, #1188, #1192) | `CachingNLL`, Codegen, `ShapeTools` | **Moved `runAnalyticBarlowBeeston()` *before* PDF/constraint evaluation** in `CachingSimNLL`/`CachingAddNLL`; added non-uniform binning to `FastVerticalInterpHistPdf2` codegen; fixed default-mutable-dict cache bug in `ShapeBuilder`; added CVMFS Apptainer + `combine_env.sh`. | Fixes lagging analytic BB evaluation order (`combine-fit` already evaluated BB prior to NLL). |
| `v10.5.0` (PR #1200) | CLI / Toys | Added `--pickToy <N>` to run single toy index `1..N`. | New CLI flag (note: out-of-range hits `assert(0)`!). |
| **`v10.5.1` (PR #1209)** | **CLI / Ranges** | **BREAKING:** `--setParameters` out-of-range now **throws `std::runtime_error`** instead of silently clamping via `setVal()`! *(Does NOT apply to `--expectSignal`, `--singlePoint`, `--fixedPointPOIs`.)* | **Direct Oracle Drift:** `combine-fit v0.3.2` still matches `v10.3.1` clamping (`combine_fit_baseline.md:319`). |
| `v10.5.1` (PR #1128, #1215, #1217, #1221, #1226, #1236) | `AsymptoticLimits`, Codegen, Minimizer, MCMC | Added `AsymptoticLimits --signalStrengthForExpected <mu0>`; fixed `sqrt` bug in `AsymptoticLimits.cc`; added `ProcessNormalization::doEval()` & `RooParametricHist` codegen; fixed `CascadeMinimizer::minos()` return code (`iret != -1`); added `debugChains.py`. | New `AsymptoticLimits` feature + stricter Minos failure detection. |
| `v10.6.0` (PR #1238, #1240, #1245) | `combineCards.py`, `ShapeTools`, macOS | `combineCards.py` automatically drops unused all-`-` systematics & prunes them from `group` lines; added `combineCards.py --keyword-value`; fixed `rebinH1()` memory leak; added macOS `combineTool.py` `__main__` guard. | Cards combined via `combineCards.py` now drop dead lines (note deferred-edit caveat in §B.2). |
| `v10.6.1` (PR #1243, #1244, #1247) | Bounds, Bayesian, Packaging | Replaced deprecated `RooRealVar::removeRange()` with `removeMin()`/`removeMax()` (ROOT 6.36+); fixed Bayesian + discrete guard; fixed `--floatNuisances` split delimiter; added Pixi (`pixi.toml`) and `combagent`. | Internal ROOT 6.36 compatibility for `optimizeBounds`. |
| **`v11.0.0` (2026-07-24)** | Platform | Major baseline bump to **`CMSSW_16_0_0` / ROOT `6.36.07`**; added `pandas` to `pixi.toml`. | Toolchain shift; ROOT 6.36 codegen baseline. |
| **`v11.1.0` (2026-09-28)** | Physics Models, PDFs, Docs | **YR5** SM Higgs XS/BR tables (PR #1255); `RooBernsteinFast` schema-evolved to inherit `RooBernstein` (PR #1250); `RooDoubleCBFast` tail integral stabilized near $n_{1,2} \to 1$ (PR #1253); discrete profiling algorithm docs (PR #1268); CERN AI Gateway `aigw` docs; ROOT master cache fixes. | Improved numerical stability for DCB tails; YR5 Higgs predictions. |
| **`main` `684754e`** | **`HybridNew`** | **BREAKING:** Default `--rAbsAcc` changed `0.1` $\to$ **`0.0`**, and convergence flipped from **OR-logic** ($\max$) to **AND-logic** ($\min(\text{absReq}, \text{relReq})$), throwing on negative or both-zero tolerances! | Fixes massive 50%+ relative error bug when $r \ll 1$; breaks scripts relying on loose `0.1` floor. |
| **`main` `1b40285`, `6983f28`** | **`FitDiagnostics`** | Excludes `RooUniform` (`lnU`/`shapeU`/`unif`) from pre-fit constraint fit (fixing Issue #600 zero pre-fit errors on flat-constraint models), restores `"combine"` backend for `simNuisancePdf`, skips fit if no non-flat constraints remain, documents `nuisances_prefit_res`. | Major fix for `FitDiagnostics` pre-fit uncertainties on cards with `lnU`/`shapeU`. |
| **`main` `cf375fc`, `6c543b6`, `c3a8df2`, `3e5668a`, `f5895f9`** | **RooFit Backends & Minimizer** | Introduces **`ChannelSumNLL`** + `SimNLLBase` (per-channel NLLs, `extraConstraints`, `ignoreConstraint`, `RooMultiPdf` penalty & discrete masking, summed AD gradients; opt-out `SIMNLL_ROOFIT_MONOLITHIC=1`), preloads `libRooFitCodegen`, adds `ConstantCategoriesGuard`, fixes `freezeDisassociatedParams` unfreezing bug, rejects `RooMultiPdf` on ROOT $< 6.38$. *(User `mask_<ch>` STILL silently dropped!)* | Major progress on `--nllbackend cpu\|codegen`, though still non-production for `autoMCStats` and user masks. |
| **`main` `944bb51`, `34823b7`, `8a183a8`, `69886fe`, `0c1c611`, `ea37fee`** | **`CMSHistSum` & `ShapeTools`** | Adds `CMSHistSumWrapper` + analytic integrals (fixing `v11.1.0` `--use-histsum` crash & `FitDiagnostics` unpacking); fixes `CMSHistSum` `shapeN`+Poisson `finalcache_` bug & 32-bit `int` $N_{\text{eff}}$ overflow; stops stripping `_prod` process suffix; passes `RooFit::Scaling(false)` to `createHistogram`; checks empty data histogram norms (`4d199a0`). | Brings `--use-histsum` to parity with `CMSHistErrorPropagator`; fixes variable-bin density scaling. |
| **`main` `960061b`, `8c96306`, `0dd4f49`, `53243d9`, `5c37300`, `585471a`, `da79bd4`, `7252f69`…** | Morphing, PDFs, GoF, CLI, LEE, Docs | Fixes copied-workspace morphing sentries (`redirectServersHook`); adds `RooPower` `expm1` + Clad custom pullback (`0dd4f49`) and `RooDoubleCBFast` $\to$ `RooCrystalBall` (ROOT $\ge 6.38.02$); fixes GoF KS/AD channel-name matching & $+\infty$ AD on zero-CDF bins; fixes `Combine.cc` zero-nuisance null-derefs & `rgx{...}=-inf,inf` (`585471a`); fixes `AsymptoticLimits` `r` restore (`da79bd4`), `leeFromUpcrossings.py` `>999` GeV cutoff, and `plotGof.py` underflow edge; documents `shapeU` & `hstxsmodels.md` (STXS-to-HEL/SMEFT). | High-value correctness fixes across `v11.1.0` regressions and long-standing bugs. |

---

## 6. Compatibility & Divergence Summary vs. `combine-fit` `v0.3.2`

Grounded verbatim in [combine_fit_baseline.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md) (`combine-fit v0.3.2`, read-only study phase):

- **`Covered`:** Full mathematical/behavioral parity already implemented in `combine-fit v0.3.2`.
- **`Partial`:** Core behavior covered, but specific modes, directives, or post-`v10.3.1` changes are absent.
- **`Missing`:** Feature/construct not implemented in `combine-fit v0.3.2`.
- **`Intentionally Divergent`:** Deliberately departs from Combine's loose precision, silent footguns, or architectural workarounds.

| Quirk / Capability Area | Combine `v11.1.0` (+ `main`) Reality | `combine-fit v0.3.2` Status | Exact Grounded Comparison (`combine_fit_baseline.md`) |
|---|---|---|---|
| **Per-method `optimizeBounds` (`[-7,7]`/`[-4,4]` vs. unbounded) & `param`/`gmN`/`lnU`/`shapeU` bounds** | `FitDiagnostics`/`MultiDimFit`/`CCC` unbind Gaussian NPs; `AsymptoticLimits`/`Significance`/`GoF` keep bounds; `param`/`gmN`/`lnU`/`shapeU` always keep bounds. | **`Covered`** *(in `combine` mode)* / **`Intentionally Divergent`** *(native CLI)* | `combine-fit combine` matches every method's exact bounds (including `shape` `[-4,4]`, `gmN` $N+1$ & $10^{-12}$-tail bounds, global-obs clamping). Native `fit`/`limits`/`significance` intentionally fit Gaussian NPs unbounded. |
| **Error-level split (`0.494473` vs. `0.5`) & `--X-rtd MINIMIZER_no_analytic`** | Default `combine`: Minos/Hesse `0.5`, `--robustFit 1` `0.494473`; `MINIMIZER_no_analytic`: Minos/Hesse switch to **`0.494473`** ($-1.1\%$ cov) & BB handed to Minuit. | **`Covered`** | `combine-fit combine` explicitly parses `--X-rtd MINIMIZER_no_analytic`, switches to explicit per-bin $\beta$ nuisances and `0.494473` error level, and reproduces `--robustFit 1` `0.494473` crossings and 0-nuisance bound-distance fallbacks (`L214–225, 257–266`). |
| **`AsymPow` / `logKappaForX` exact $C^2$ quintic formula** | Exact degree-5 odd polynomial on $\|\theta\| < 0.5$; `ShapeTools` 6-digit `"%f"` & $10^{-3}$ cutoff. | **`Covered`** | Matches `CombineMathFuncs.h::logKappaForX` exactly (`L548–549`). |
| **`autoMCStats` analytic BB-lite, per-process Poisson/Gaussian & second-minimum pathology** | Closed-form Citardauq root (`bintype=1`), Garwood 7$\sigma$ Poisson (`2`), additive Gauss (`3`); dynamic-error spurious second minimum silently traps Combine; `~2e-5` pre-fit drift. | **`Covered`** *(core)* / **`Intentionally Divergent`** *(safety & pre-fit exactness)* | Covers merged analytic BB-lite, below-threshold per-process Poisson/Gaussian, and variance-weighted shift redistribution. Intentionally warns on the dynamic-error second minimum (`--deepest` / `--starts N`) and writes exact card pre-fit yields rather than `~2e-5` drift (`L430, 471–473`). `hist-mode=2` & `CMSHistSum` are `Missing`/`Intentionally Divergent`. |
| **Vertical `TH1` morphing & `CropUnderflows(1e-9)` padding bins** | `shape`/`shapeN`/`shapeU`/`shape?` P(6) morphing; `FastVerticalInterpHistPdf2` leaks $10^{-9}\times\text{rate}$ into empty/padded bins. | **`Partial`** / **`Intentionally Divergent`** | Covers 1D `shape`/`shapeN`/`shapeU`/`shape?` morphing; intentionally leaves empty/padded-bin errors at `0` rather than Combine's $10^{-9}$ `CropUnderflows` artifacts (`L423–426`). 2D/horizontal/external morphing & `VerticalInterpPdf` are `Missing`. |
| **Parser & parameter precedence (`param > extArg > rateParam val > formula`) vs. silent parser traps** | Silently drops pre-`rate` systematics, double-scales duplicate `rateParam`s, lets `rateParam` named `r` scale bkg, turns `extArg 2 [5]` into `[2,5]`. | **`Intentionally Divergent`** *(Strict safety)* | Matches Combine's valid creation precedence verbatim (`L522–536`), while refusing silent-corruption traps with clear line/column diagnostics (`L510–517, 538–547`). |
| **CLI `boost::program_options` & `--X-rtd` `atoi` parsing; `--setParameters` out-of-range** | Boost `float`/Linux `strtof` rules; `atoi` on `--X-rtd`; invalid minimizers `exit(0)`; `v10.5.1+` PR #1209 throws on out-of-range `--setParameters`. | **`Partial`** *(Oracle Drift on PR #1209)* / **`Intentionally Divergent`** | Matches boost `float`/Linux `strtof` & `atoi` verbatim, exits `1` (not `0`) on invalid minimizer names, stops on semantic-changing unknown `--X-rtd`s, and still clamps out-of-range `--setParameters` per `v10.3.1` (`L319`). Missing `rgx{}`/`var{}`/`allConstrainedNuisances`/`--keyword-value`. |
| **Minimizer engine, tolerance `0.1`, `AsymptoticLimits` low-CL & `32*(rHat+3*rErr)` cap** | Minuit2 finite-diff, `tol=0.1`, `0.05*tol` low-CL early stop, `32*(rHat+3*rErr)` cap, Minos boundary failures, `GSLMultiMin` segfault, `FITTER_NEW_CROSSING_ALGO` `0.1` slop. | **`Intentionally Divergent`** *(Full precision)* | Native Rust analytic gradients + L-BFGS-B + Newton + Hessian eigen-diagnostics + multi-start `--starts N`; solves crossings to `1e-6`, mirrors `rMax` stepping expansion in `combine` mode, and prints warnings wherever Combine's cap or Minos failure would diverge (`L190–242, 304–317, 435–463`). |
| **`FitDiagnostics`, `RobustHesse`, `MultiDimFit`, `GoodnessOfFit` & `Significance`** | 12 methods; `FitDiagnostics` writes `RooFitResult`s & `overall_total_M1/M2/M3`; `Significance` supports `--uncapped`; `GoF` has `saturated`/`KS`/`AD`; `MultiDimFit` supports multi-POI & `impact`. | **`Partial`** | Covers `AsymptoticLimits`, capped `Significance` (`--uncapped` `Missing`, Stage 5A IR-18), `FitDiagnostics` (`shapes_*`, `tree_*`, `total_covar`, `--robustFit`, `--robustHesse`, `--numToysForShapes` default `2000` vs `200` `Intentionally Divergent`; RooFit objects & `--saveOverallShapes` `Missing`), `MultiDimFit` (`none`/`singles`/1D `grid`), and `GoodnessOfFit --algo saturated` (`-t N --toysFrequentist`; `KS`/`AD` `Missing`). |
| **Legacy aliases (`MaxLikelihoodFit`, `ProfileLikelihood`)** | Removed in `v8.0.0` (exit `1003` in `v11.1.0`/`main`, Stage 5A IR-07). | **`Intentionally Divergent`** | `combine-fit combine` still accepts `MaxLikelihoodFit` and `ProfileLikelihood` for old script compatibility (`L269–270`). |
| **`ValidateDatacards.py` & `combineTool.py -M Impacts`** | Separate CH repo (`ValidationTools.cc`, blind to `value_d`/`gmN`, exit `0`); 3-stage `Impacts` with silent missing-NP drops & `[-2.9, 2.9]` pull clipping. | **`Covered`** *(Superior superset)* | `combine-fit validate --official-json` reproduces all 11 official checks + exact JSON plus stricter parser/histogram/`lint` checks with exit code `1`; `combine-fit impacts` runs single-command parallel impacts writing compatible `impacts.json` + vector `impacts.pdf` (`L479–486, 591–617`). |
| **Advanced Combine Features (`HybridNew`, `RooWorkspace`/parametric PDFs, `RooMultiPdf`, `-P` physics models, `constr`, `nuisance edit`, `gmM`/`trG`/`dFD`, channel masks, Bayesian/MCMC, `SLv2`, `CombineHarvester` API)** | Full workspace/parametric/discrete/toy/EFT/unfolding ecosystem (with bugs cataloged in §2). | **`Missing`** | Explicitly absent in `combine-fit v0.3.2` (`L158–159, 597–598`). |

---

## 7. Quick-Reference Index: All 18 Official Combine FAQs Mapped to Root Causes

Every entry in `docs/part4/usefullinks.md` reflects a recurring production failure mode rooted directly in Categories A, B, and C above:

| FAQ # | Physicist Symptom (`part4/usefullinks.md`) | Taxonomy Class & Root Cause | Official Combine Workaround |
|---:|---|---|---|
| **1** | Zero expected background bins fail fits | **A.5 / B1–B5:** $P(n>0 \mid 0) = 0 \implies -\ln\mathcal{L}=\infty$; `CachingAddNLL` logs eval errors / `9e9` (`AD` returns $+\infty$ on `main`). | Tiny floor *only* for upper limits when all $b_i=0$ bins have $n_i=0$; else rebin/smooth/data-driven bkg. |
| **2** | Uncertainty on zero yield | **A.1:** Multiplicative `lnN` on $0$ is identically $0$. | Use `gmN` with $N=0$ and extrapolation factor $\alpha$ (parser bumps rate to `1e-6`). |
| **3** | Observed data changes expected limits | **A.6:** Default `AsymptoticLimits` / `HybridNew` run a-posteriori `asimovDatasetWithFit` on real data. | Pass `--run blind` or `--noFitAsimov` (or pre-fit toys). |
| **4** | Negative signal–background interference | **A.4 / B13:** Standard processes must be non-negative (`CropUnderflows(1e-9)` clamps per-process before summing!). | Custom `PhysicsModel` (`InterferenceModel` / `CMSInterferenceFunc` on positive-total combined process). |
| **5** | *"How does Combine work?"* | **§5.1:** 15 years of dense undocumented C++/RooFit lore (now motivating `combagent`). | Read `What Combine Does` (`v9.2.0+`) / ask specific question. |
| **6** | Cryptic `fit_status` integers | **C.2:** Raw Minuit2 integer codes (`100*hesse + 10*minos + minuit`) dumped into `TTree`s. | Cross-reference ROOT `Minuit2Minimizer` docs. |
| **7** | Fit fails to converge (especially `RooCBShape`) | **B16:** `VectorizedCBShape` throws if `m` isn't literally the observable or fails on $\alpha < 0$ / $> \mu+10\sigma$. | Run `-v 3`, `combineTool.py -M FastScan`, or `--X-rtd ADDNLL_CBNLL=0`. |
| **8** | Fits are painfully slow | **C.2:** Default `--cminDefaultMinimizerStrategy 1` runs $O(N^2)$ HESSE on every fit. | `--cminDefaultMinimizerStrategy 0` for `AsymptoticLimits`/scans (**not** `FitDiagnostics`). |
| **9** | Counting experiment slow or unstable | **B.4:** Large-yield counting-card numerical instability (issue #498). | Convert via `combineCards.py -S` (`shapes * * FAKE`) + `--robustHesse 1`. |
| **10** | Post-fit nuisance uncertainty $> 1$ | **C.2 / B.3:** Non-quadratic NLL or inaccurate HESSE (`hesse()` accepts codes `-1,2,3,4`!). | Cross-check with `--minos all` or 1D `MultiDimFit --poi <nuis>`. |
| **11** | Blinding against real data | **A.6:** Silent data peeking in default `AsymptoticLimits`, `HybridNew`, and `--toysFrequentist`. | `--run blind`, `--noFitAsimov`, or `-t -1` without `--toysFrequentist`. |
| **12** | Partially correlated nuisances ($0 < |\rho| < 1$) | **A.1:** Combine only supports 0% (distinct names) or 100% (shared name) correlation. | Pre-diagonalize covariance matrix or split via `CombineHarvester` (`SplitSyst` — watch `value_d` bug!). |
| **13** | Artificially constrained shape nuisances | **A.4 / A.5:** MC statistical noise in Up/Down templates creates fake bin-by-bin shape leverage. | Run `ValidateDatacards.py`, replace with `lnN`, smooth, or rebin. |
| **14** | Meaning of `CLs`, `CLs+b`, `CLb` | **B.5:** Legacy RooStats names vs. modern LHC notation. | `CLs+b` $= p_\mu$, `CLb` $= 1 - p_b$, $\mathrm{CL}_s = p_\mu/(1-p_b)$. |
| **15** | One-sided nuisance impacts | **A.3 / B.6:** Legitimate at POI boundary (`r=0`) or symmetric width/mass NP; else same-sided Up/Down shapes. | Check physics & run `ValidateDatacards.py` (note: blind to same-sided `lnN`!). |
| **16** | Segfault during `text2workspace.py` | **B.4 / C.1:** Deep RooFit object graphs overflow default Linux 8 MB stack. | Run `ulimit -s unlimited` first. |
| **17** | `"no crossing found"` / fit fails | **A.7 / C.2:** Hardcoded step/range heuristics assume $\text{POI} \sim \mathcal{O}(1)$ and crossing within $\sim 10\times$. | Rescale signal yield via `rateParam` so $\hat{r} \sim 1$; narrow `--rMin`/`--rMax`. |
| **18** | Extracting absolute raw NLL | **A.9:** `constantZeroPoint_`, `zeroPoint_`, Stirling shifts, and dropped $\ln n!$/Gaussian norms. | `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --saveNLL` (valid only across identical model & data). |
