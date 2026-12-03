# Audit 3A: CMS Combine `v11.1.0` (+ `main`) C++/Python Parser, Model Builder & Morphing Internals

> **Auditor:** 3A (Parser, Model Builder & Morphing Internals)  
> **Primary Audit Target:** CMS Combine `v11.1.0` (2026-09-28) & `v11.1.0 -> main` HEAD (`4d199a0`)  
> **Comparison Baseline:** `combine-fit` `v0.3.2` (read-only snapshot `combine_fit_baseline.md`)  
> **Scope:** Datacard parsing (`Datacard.py`, `DatacardParser.py`, `NuisanceModifier.py`, `scripts/combineCards.py`, `scripts/text2workspace.py`), workspace/model construction (`ModelTools.py`, `ShapeTools.py`, `PhysicsModel.py`, `InterferenceModels.py`, `STXSModels.py`, `LHCHCGModels.py`, `SMHiggsBuilder.py`), normalization & asymmetric log-normal math (`AsymPow`, `ProcessNormalization`, `CombineMathFuncs.h`), vertical & horizontal template morphing (`VerticalInterpPdf`, `VerticalInterpHistPdf`, `FastVerticalInterpHistPdf*`, `CMSHistFunc`, `CMSHistSum`, `CMSExternalMorph`, `CMSInterferenceFunc`, `RooMorphingPdf`), `autoMCStats` (`CMSHistErrorPropagator`, `CMSHistSum`, `CMSHistFuncWrapper`, `CMSHistSumWrapper`), parametric & analytic PDFs (`RooParametricHist`, `RooParametricHist2D`, `RooParametricShapeBinPdf`, `RooMultiPdf`, `RooPower`, `RooDoubleCBFast`, `VectorizedCB`, `RooEFTScalingFunction`), constraint classes (`SimpleGaussianConstraint`, `SimplePoissonConstraint`), and RooFit codegen lowering (`CombineCodegenImpl.cxx`).

---

## 1. Audited Source Manifest

Every source file listed below was read verbatim (paginated in full for files >800 lines) from the local shallow clones of `combine_v11_1_0` and `combine_main`.

| File Path (relative to Combine repo) | Lines (`v11.1.0`) | `main` Delta Checked | Audit Role |
|---|---|---|---|
| `scripts/text2workspace.py` | 103 | Identical | Entry point, CLI options, `ShapeBuilder` vs. `CountingModelBuilder` dispatch |
| `python/Datacard.py` | 340 | Diffed (`systIDMap` / `renameNuisanceParameter` fix) | Datacard container, `barcode`, `print_structure`, `getAllVariables` |
| `python/DatacardParser.py` | 721 | Diffed (`syst2` mutable list fix) | CLI options, header/nuisance lexer, directive dispatch, dead-syst pruning |
| `python/NuisanceModifier.py` | 473 | Identical | All 8 `nuisance edit` commands (`add`, `drop`, `rename`, `changepdf`, `merge`, `split`, `freeze`, `flip`) |
| `python/ModelTools.py` | 1,171 | Diffed (removed >1000-char factory warning) | `ModelBuilderBase`, `ModelBuilder`, `CountingModelBuilder`, all constraints, `extArg`/`rateParam` |
| `python/ShapeTools.py` | 1,430 | Diffed (`_prod` assert, `CMSHistSumWrapper`, empty-data obs check) | `FileCache`, `ShapeBuilder`, template morphing dispatch, `autoMCStats`, `getExtraNorm`, `norm_rename_map` |
| `python/PhysicsModel.py` | 979 | Identical | `PhysicsModelBase`, `MultiSignalModel`, SM Higgs models, POI creation & yield scaling |
| `python/InterferenceModels.py` | 184 | Identical | `InterferenceModel` & `CMSInterferenceFunc` injection into `CMSHistFunc`/`CMSHistSum` |
| `python/STXSModels.py` | 202 | Identical | `STXSBaseModel`, `StageZero` |
| `python/LHCHCGModels.py` + `python/SMHiggsBuilder.py` | Targeted full sections | Identical | `K1`/`K2`/`K3`/`L1` `BRU=1` partial-width uncertainty variables & constraints |
| `scripts/combineCards.py` | Targeted full sections | Identical | PR #1238 unused-systematic pruning & `evaluateEdits=False` interaction |
| `interface/CombineMathFuncs.h` | 474 | Diffed (`RooPower` `expm1` + Clad pullback) | Shared scalar/codegen math: `smoothStepFunc`, `logKappaForX`, `asymPow`, `processNormalization`, `interpolate`, `parametricHist*` |
| `interface/AsymPow.h`, `src/AsymPow.cc` | 44 / 27 | Identical | Asymmetric log-normal wrapper |
| `interface/ProcessNormalization.h`, `src/ProcessNormalization.cc` | 63 / 149 | Identical | Packed process yield normalizer (`evaluate` + ROOT 6.32 `doEval`) |
| `interface/FastTemplate.h`, `FastTemplate.hpp`, `FastTemplateFunc.h`, `src/FastTemplate_Old.cc` | 398 / 367 / 306 / 369 | Identical | Template array ops (`Meld`, `DiffMeld`, `Log`, `LogRatio`, `CropUnderflows`, `Normalize`) |
| `interface/VerticalInterpHistPdf.h`, `src/VerticalInterpHistPdf.cc` | 463 / 1,176 | Diffed (`redirectServersHook`, `_morphParams.clear()`, `Scaling(false)`) | `VerticalInterpHistPdf`, `FastVerticalInterpHistPdf*`, `FastVerticalInterpHistPdf2*` |
| `interface/VerticalInterpPdf.h`, `src/VerticalInterpPdf.cc` | 70 / 321 | Diffed (include cleanup) | Parametric / RooHistPdf vertical interpolation + analytical integral + `compileForNormSet` |
| `interface/CMSHistFunc.h`, `src/CMSHistFunc.cc` | 226 / 1,232 | Identical | Modern 1D histogram function: horizontal (`Closest`/`Integral`/`Moment`) + vertical + external morphing |
| `interface/CMSHistFuncWrapper.h`, `src/CMSHistFuncWrapper.cc` | 53 / 109 | Diffed (`forceAnalyticalInt`, range check) | Per-process wrapper for `CMSHistErrorPropagator` |
| `interface/CMSHistErrorPropagator.h`, `src/CMSHistErrorPropagator.cc` | 112 / 569 | Identical | Default `autoMCStats` bin error propagation, `setupBinPars`, analytic Barlow-Beeston |
| `interface/CMSHistSum.h`, `src/CMSHistSum.cc` | 148 / 781 | Diffed (`finalcache_`, `std::floor`, `fillProcessShape`, `wrapperList`) | Memory-optimized `--use-histsum` propagator + `main`'s new `CMSHistSumWrapper.cc` (92 lines) |
| `interface/CMSExternalMorph.h`, `src/CMSExternalMorph.cc`, `interface/CMSInterferenceFunc.h`, `src/CMSInterferenceFunc.cxx` | 45 / 33 / 55 / 128 | Identical | External per-bin multiplicative scaling & Eigen quadratic interference matrix |
| `interface/SimpleGaussianConstraint.h`, `src/SimpleGaussianConstraint.cc`, `interface/SimplePoissonConstraint.h`, `src/SimplePoissonConstraint.cc` | 48 / 31 / 51 / 32 | Identical | Fast-log constraint subclasses (`RooGaussian`/`RooPoisson` inheritance & bugs) |
| `interface/SimpleCacheSentry.h`, `src/SimpleCacheSentry.cc` | 45 / 67 | Diffed (`utils::getAllParameters` bypass) | Dirty-tracking sentry for morph caches |
| `interface/RooParametricHist.h`, `src/RooParametricHist.cxx`, `src/RooParametricHist2D.cxx` | 100 / 229 / 200 | Diffed (include cleanup) | Parametric bin-by-bin histogram PDFs & `addMorphs` |
| `interface/RooParametricShapeBinPdf.h`, `src/RooParametricShapeBinPdf.cc` | 71 / 178 | Diffed (include cleanup) | Analytical-PDF bin-integrated template wrapper (`xArray[2000]`) |
| `interface/RooMultiPdfCombine.h`, `src/CachingMultiPdf.cc` | 57 / 244 | Identical | Discrete-profiling `RooMultiPdf` (ROOT `<6.37` shim & `>=6.37` upstream include) + `CachingMultiPdf` |
| `src/RooMorphingPdf.cc` | 598 | Identical | Legacy `th1fmorph` horizontal mass morphing over `FastVerticalInterpHistPdf2` |
| `src/CombineCodegenImpl.cxx` | 315 | Diffed (added `RooPower` codegen) | RooFit `codegen` backend lowering for Combine classes |
| `interface/RooEFTScalingFunction.h`, `src/RooEFTScalingFunction.cc` | 32 / 86 | Identical | Wilson-coefficient linear/quadratic scaling function |
| `src/HGGRooPdfs.cc`, `src/RooDoubleCBFast.cc`, `src/VectorizedCB.cc` | 92 / 220 / 265 | Diffed (`RooPower`, `RooDoubleCBFast` v2 `RooCrystalBall` subclass) | Specialized analytic PDFs & vectorized Crystal Ball |
| `src/FitDiagnostics.cc` (L195–305 on `main`), `src/CachingNLL.cc` / `ChannelSumNLL.cc` (callsites) | Targeted | Checked commits `1b40285`, `6983f28` | Pre-fit constraint fit (`nuisances_prefit_res`) & `RooMultiPdf::getCorrection()` callsites |

---

## 2. Exact Mathematical Implementations Verified Against Code

### 2.1 Asymmetric Log-Normal Interpolation (`AsymPow`, `ProcessNormalization`, `CombineMathFuncs::logKappaForX`)

**Source:** `interface/CombineMathFuncs.h:100–152`, `src/AsymPow.cc:23–25`, `src/ProcessNormalization.cc:35–125`, `python/ModelTools.py:951–993`, `python/ShapeTools.py:136–173, 1149–1190`.

Both `AsymPow` and `ProcessNormalization` delegate identically to `RooFit::Detail::MathFuncs::logKappaForX(theta, logKappaLow, logKappaHigh)`. Nothing in the mathematical formula changed between `v10.3.1`, `v11.1.0`, and `main`.

Given nuisance parameter $\theta$ and asymmetric factors $\kappa_{\text{low}} > 0$ (yield ratio at $\theta = -1$) and $\kappa_{\text{high}} > 0$ (yield ratio at $\theta = +1$), define:
$$\ln\kappa_{\text{hi}} = \ln\kappa_{\text{high}}, \qquad \ln\kappa_{\text{lo}} = -\ln\kappa_{\text{low}}, \qquad a = \frac{1}{2}(\ln\kappa_{\text{hi}} + \ln\kappa_{\text{lo}}) = \frac{1}{2}\ln\!\left(\frac{\kappa_{\text{high}}}{\kappa_{\text{low}}}\right), \qquad d = \frac{1}{2}(\ln\kappa_{\text{hi}} - \ln\kappa_{\text{lo}}) = \frac{1}{2}\ln(\kappa_{\text{high}}\kappa_{\text{low}})$$
Then `logKappaForX` (`interface/CombineMathFuncs.h:100–126`) computes:
$$\log\kappa(\theta) = \begin{cases} \ln\kappa_{\text{high}}, & \theta \ge 0.5 \\[4pt] -\ln\kappa_{\text{low}}, & \theta \le -0.5 \\[4pt] a + d \cdot h(2\theta), & |\theta| < 0.5 \end{cases}$$
where $h(u)$ is the odd quintic smoothstep polynomial (`CombineMathFuncs.h:121`; note the code comment at L109 erroneously calls it "3th order"):
$$h(u) = \frac{1}{8}\,u\bigl(u^2(3u^2 - 10) + 15\bigr) = \frac{1}{8}(3u^5 - 10u^3 + 15u), \qquad u = 2\theta$$
satisfying $h(\pm 1) = \pm 1$, $h'(\pm 1) = 0$, $h''(\pm 1) = 0$. The multiplicative yield factor returned by `asymPow` (`CombineMathFuncs.h:128–131`) and `processNormalization` (`CombineMathFuncs.h:133–152`) is:
$$f(\theta; \kappa_{\text{low}}, \kappa_{\text{high}}) = \exp\!\bigl(\theta \cdot \log\kappa(\theta)\bigr) = \begin{cases} (\kappa_{\text{high}})^{\theta}, & \theta \ge 0.5 \\ (\kappa_{\text{low}})^{-\theta}, & \theta \le -0.5 \\ \exp\!\Bigl(\theta\bigl[\tfrac{1}{2}\ln(\kappa_{\text{high}}/\kappa_{\text{low}}) + \tfrac{1}{2}\ln(\kappa_{\text{high}}\kappa_{\text{low}})(12\theta^5 - 10\theta^3 + \tfrac{15}{4}\theta)\bigr]\Bigr), & |\theta| < 0.5 \end{cases}$$
Because $\log\kappa(\theta)$ is $C^2$-smooth at $|\theta| = 0.5$, $\theta \cdot \log\kappa(\theta)$ is $C^2$-smooth everywhere (a degree-6 polynomial in $\theta$ inside $|\theta| < 0.5$), with $f(0) = 1$, $f(+1) = \kappa_{\text{high}}$, and $f(-1) = \kappa_{\text{low}}$.

#### Exact Process Normalization Assembly & Subtle Divergences
In `ProcessNormalization` (`CombineMathFuncs.h:133–152`):
$$N_{cp} = N_0 \cdot \exp\!\left(\sum_{i} \theta_i \ln\kappa_i + \sum_{j} \theta_j^{\text{asym}} \log\kappa(\theta_j^{\text{asym}}, \ln\kappa_{j,\text{low}}, \ln\kappa_{j,\text{high}})\right) \cdot \prod_{k} F_k$$
**Physicist-authored quirks and hidden precision differences discovered in code:**
1. **Symmetric collapse in `ProcessNormalization` vs. `AsymPow`:** `ProcessNormalization::addAsymmLogNormal()` (`src/ProcessNormalization.cc:42–49`) silently collapses an asymmetric log-normal to a symmetric one (`addLogNormal(kappaHi, theta)`) whenever $|\kappa_{\text{lo}}\kappa_{\text{hi}} - 1| < 10^{-5}$. `AsymPow` does **not** perform this collapse.
2. **Default `AsymPow` 6-decimal-place truncation on shape normalizations (`ShapeTools.py:1168–1189`):** Unless `--X-pack-asympows` (`options.packAsymPows`) is passed to `text2workspace.py`, `ShapeBuilder.getExtraNorm()` creates standalone `AsymPow` objects (`systeff_<ch>_<proc>_<syst>`) multiplied in a `RooProduct` (`n_exp_final_bin<ch>_proc_<proc>`), AND creates their kappa constants via `ROOT.RooConstVar("%f" % k, "", float("%f" % k))`—truncating `kappaDown` and `kappaUp` to **6 decimal places**! With `--X-pack-asympows`, full `double` precision is passed to `ProcessNormalization::addAsymmLogNormal`.
3. **Silent `1e-3` shape-normalization cutoff (`ShapeTools.py:1160–1161`):** In `getExtraNorm()`, if $|\kappa_{\text{up}} - 1| < 10^{-3}$ **and** $|\kappa_{\text{down}} - 1| < 10^{-3}$, the normalization effect of a shape systematic is **silently dropped** (for `hist-mode=1` and non-`autoMCStats` channels). Note that for `lnN`, `ProcessNormalization::addLogNormal` only skips exact `0.0` or `1.0`.
4. **Scaled shape systematic exponentiation (`ShapeTools.py:1164`):** When a `shape` datacard cell has scale $\varepsilon \ne 1$, `getExtraNorm` raises the kappas to power $\varepsilon$: $\kappa_{\text{scaled}} = \kappa^{\varepsilon}$ (instead of scaling $\theta$ inside `AsymPow`), which moves the smoothstep transition in $\theta$ to $|\theta| = 0.5$ rather than $|\varepsilon\theta| = 0.5$! Meanwhile, vertical template morphing scales the parameter itself (`prod::syst_scaled_ch_proc(scale, syst)` at `ShapeTools.py:926–932`), placing its transition at $|\varepsilon\theta| = q$.
5. **`ProcessNormalization::fillAsymmKappaVecs()` duplicate-push bug (`src/ProcessNormalization.cc:55–65`):** `fillAsymmKappaVecs()` checks `if (logAsymmKappaLow_.size() != logAsymmKappa_.size())` and pushes all elements of `logAsymmKappa_` **without calling `clear()` first**. If `addAsymmLogNormal()` is ever called after an `evaluate()`/`doEval()` call (e.g., programmatically), the cached vectors are corrupted with duplicated entries.

---

### 2.2 Vertical Template Morphing (`shape`, `shapeN`, `shape2`, `shapeN2`, `shape*`, `shapeU`, `FAST_VERTICAL_MORPH`)

**Source:** `python/ShapeTools.py:852–1094`, `interface/CombineMathFuncs.h:16–98, 154–307`, `src/VerticalInterpHistPdf.cc`, `src/VerticalInterpPdf.cc`, `src/CMSHistFunc.cc:500–625`, `src/CMSHistSum.cc:127–149, 262–413`, `src/FastTemplate_Old.cc`.

#### Dispatch Matrix (`ShapeTools.py:852–1094`)
Given `--use-HistPdf` (default `"never"`), `--default-morphing` (default `"shape"`), and whether the channel has an `autoMCStats` line (`channelBinParFlag`):

| Input Shape Type | `autoMCStats` on Channel? | `--use-HistPdf` | Resulting C++ Class | `qalgo` / Vertical Mode |
|---|---|---|---|---|
| `TH1` (with morphs) | **Yes** | `never` / `when-constant` | `CMSHistFunc` (inside `CMSHistErrorPropagator` or `CMSHistSum`) | `QuadLinear` (`qalgo >= 0`) or `LogQuadLinear` (`shapeN*`) |
| `TH1` (no morphs) | **Yes** | `never` | `CMSHistFunc` (0 vmorphs) | Static template |
| `TH1` (with morphs) | **No** | `never` / `when-constant` | `FastVerticalInterpHistPdf2` | Additive $C^2$ P(6) (`qalgo >= 0`) or Log-additive $C^2$ P(6) (`qalgo = -1`) |
| `TH1` (no morphs) | **No** | `never` | `FastVerticalInterpHistPdf2` (0 coefs) | Static template (note: `setActiveBins` NOT called here! `ShapeTools.py:1283–1289`) |
| `TH1` (with morphs) | Either | `always` | `VerticalInterpPdf` (`shape`/`shapeN`), `FastVerticalInterpHistPdf` (`shape2`/`shapeN2`), `VerticalInterpHistPdf` (`shape2a`/`shapeN2a`) | See exact formulas below! |
| `RooDataHist` / `RooHistPdf` (1D / 2D) | Either | `never` / `when-constant` | `FastVerticalInterpHistPdf2` (1D) or `FastVerticalInterpHistPdf2D2` (2D) | Additive or Log-additive $C^2$ P(6) |
| `RooParametricHist` | Either | `never` / `when-constant` | `RooParametricHist::addMorphs(...)` | Multiplicative frozen-$f_0$ P(6) (Sec. 2.5) |
| Parametric `RooAbsPdf` | Either | Any | `VerticalInterpPdf` | **`quadraticAlgo = 0` (non-$C^1$ quadratic!!)** or `-1` (`shapeN`) |

*Note:* `shapeL` raises `RuntimeError("No algorithm shapeL - this mode is deprecated")` (`ShapeTools.py:942–943`). Appending `*` (e.g., `shape*`) sets `qalgo = 100`, which only affects `VerticalInterpPdf` (forcing numerical integration `_forceNumInt = kTRUE` and resetting `_quadraticAlgo = 0`, `src/VerticalInterpPdf.cc:62–65`).

#### Exact Morphing Formulas & Smoothing Transition Coupling

1. **Transition-width coupling (`ShapeTools.py:915–935`, Ticket 1A verified):**
   For a given `(channel, process)`, let $\varepsilon_s$ be the datacard value for each active shape systematic $s$. Whenever $\varepsilon_s \ne 1$, Combine creates a scaled coefficient `prod::<syst>_scaled_<ch>_<proc>(scale, syst)` (so $x_s = \varepsilon_s \theta_s$) and updates:
   $$q = \min\!\bigl(1,\; \min_s \varepsilon_s\bigr) \qquad (\texttt{qrange = minscale})$$
   This single scalar `qrange` is passed to the morphing object (`CMSHistFunc::setVerticalSmoothRegion`, `FastVerticalInterpHistPdf2`, `VerticalInterpHistPdf`, `VerticalInterpPdf`, `RooParametricHist`). **Consequence:** Putting `0.5` on *one* shape systematic shrinks the quadratic/smoothstep transition window from $[-1, 1]$ to $[-0.5, 0.5]$ for **every** shape systematic on that `(channel, process)`! Conversely, putting $\varepsilon_s > 1$ (e.g., `2.0`) leaves $q = 1$.

2. **Degree-6 $C^2$ Smoothstep Morphing (`FastVerticalInterpHistPdf*`, `FastVerticalInterpHistPdf2*`, `VerticalInterpHistPdf`, `CMSHistFunc`, `CMSHistSum`):**
   Define the smoothstep function (`CombineMathFuncs.h:16–23`, `CMSHistFunc.cc:651–656`, `VerticalInterpHistPdf.h:64–68, 120–124, 295–299`):
   $$s(x; q) = \begin{cases} +1, & x \ge q \\ -1, & x \le -q \\ \dfrac{1}{8}\,u\bigl(u^2(3u^2 - 10) + 15\bigr), & |x| < q, \quad u = \dfrac{x}{q} \end{cases}$$
   For each systematic $s$ with effective parameter $x_s = \varepsilon_s \theta_s$:
   - **Additive (`shape` / `QuadLinear`, `smoothAlgo >= 0`):**
     Let $\Delta_{s,b}^+ = h_{s,b}^+ - h_{0,b}$, $\Delta_{s,b}^- = h_{s,b}^- - h_{0,b}$, $\text{sum}_{s,b} = \Delta_{s,b}^+ + \Delta_{s,b}^-$, $\text{diff}_{s,b} = \Delta_{s,b}^+ - \Delta_{s,b}^-$. Then:
     $$h_b(\vec{x}) = h_{0,b} + \sum_s \frac{x_s}{2}\Bigl(\text{diff}_{s,b} + s(x_s; q)\,\text{sum}_{s,b}\Bigr)$$
     Notice this satisfies $h_b(0) = h_{0,b}$, $h_b(+1) = h_{s,b}^+$, $h_b(-1) = h_{s,b}^-$, linear extrapolation $h_{0,b} + |x_s|\Delta_{s,b}^{\pm}$ for $|x_s| \ge q$, and $C^2$ continuity at $|x_s| = q$.
   - **Log-Additive (`shapeN` / `LogQuadLinear`, `smoothAlgo < 0`):**
     Precompute $\ell_{0,b} = \ln(h_{0,b})$ if $h_{0,b} > 0$ else $-999$ (`FastTemplate_Old.cc:355`), and log-ratios (`FastTemplate_Old.cc:306–310`):
     $$\delta_{s,b}^{\pm} = \begin{cases} \ln(h_{s,b}^{\pm} / h_{0,b}), & h_{s,b}^{\pm} > 0 \;\text{and}\; h_{0,b} > 0 \\ 0, & \text{otherwise} \end{cases}$$
     Form $\text{sum}_{s,b} = \delta_{s,b}^+ + \delta_{s,b}^-$, $\text{diff}_{s,b} = \delta_{s,b}^+ - \delta_{s,b}^-$, meld in log-space, and exponentiate:
     $$h_b(\vec{x}) = \exp\!\left(\ell_{0,b} + \sum_s \frac{x_s}{2}\Bigl(\text{diff}_{s,b} + s(x_s; q)\,\text{sum}_{s,b}\Bigr)\right)$$
     **Zero-bin trap in `shapeN` (Ticket 1A verified):** If $h_{0,b} \le 0$, then $\ell_{0,b} = -999$ and $\delta_{s,b}^{\pm} = 0$, so $h_b(\vec{x}) = e^{-999} = 0$ (IEEE-754 underflow) regardless of $h_{s,b}^{\pm}$. If $h_{0,b} > 0$ and $h_{s,b}^+ = 0$ (e.g., an empty bin in the Up template), $\delta_{s,b}^+ = 0$—the upward systematic variation is silently turned off for that bin rather than pulling it toward zero!

3. **`VerticalInterpPdf` Formulas (`CombineMathFuncs.h:154–307`, `src/VerticalInterpPdf.cc:59–95`):**
   Used for parametric `RooAbsPdf` shapes and when `--use-HistPdf=always` with `shape`/`shapeN`. **Crucial discovery:** `ShapeTools.py:936` passes `qalgo = 0` (or `100` for `shape*`, reduced to `0` by constructor), NEVER `qalgo >= 2`! Thus `VerticalInterpPdf` does **NOT** use the $C^2$ degree-6 smoothstep:
   - `quadraticAlgo == 0` (default `shape` on parametric PDFs / `--use-HistPdf=always`):
     $$\Delta_s(x_s) = \begin{cases} x_s (f_s^+ - f_0), & x_s \ge q \\ x_s (f_0 - f_s^-), & x_s \le -q \\ \dfrac{x_s(q + x_s)}{2q}\,f_s^+ - \dfrac{x_s(q - x_s)}{2q}\,f_s^- - \dfrac{x_s^2}{q}\,f_0, & |x_s| < q \end{cases}$$
     Continuous and null at $x_s = 0$, but **NOT differentiable ($C^0$ kink)** at $|x_s| = q$ (left/right slopes differ by $\frac{1}{2}(f_s^+ + f_s^- - 2f_0)$)!
   - `quadraticAlgo == 1` (never selected by `ShapeTools.py`, C++ default argument only):
     $c_{\text{up}} = \frac{(q+x_s)^2}{4q}$, $c_{\text{dn}} = \frac{(q-x_s)^2}{4q}$, $c_{\text{cen}} = -c_{\text{up}} - c_{\text{dn}}$: $C^1$ everywhere, but **non-zero at $x_s = 0$**!
   - `quadraticAlgo >= 2` (unreachable from `ShapeTools.py`!): $C^2$ degree-6 polynomial smoothstep.
   - `quadraticAlgo == -1` (`shapeN` in `VerticalInterpPdf`): multiplicative, **unsmoothed** at $x_s = 0$ and **unprotected against zero denominators** (`CombineMathFuncs.h:158–161`):
     $$f(\vec{x}) = f_0 \prod_s \kappa_s^{|x_s|}, \qquad \kappa_s = \begin{cases} f_s^+ / f_0, & x_s > 0 \\ f_0 / f_s^-, & x_s \le 0 \end{cases}$$
     Floor value: `value > 0. ? value : _pdfFloorVal` (default `_pdfFloorVal = 1e-15`, `_integralFloorVal = 1e-10`, `VerticalInterpPdf.h:61–62`).
   - **Two bugs in `VerticalInterpPdf.cc`:**
     1. `checkObservables()` (`VerticalInterpPdf.cc:121–130`) increments `ifunc` *twice* per iteration (`++ifunc` in `for` header + `ifunc++` at L129) and indexes `_coefList[ifunc]` out of bounds when `Ncoef >= 1` (`ifunc = 2` on a 3-element `_funcList` with 1-element `_coefList`!).
     2. `analyticalIntegralWN()` (`VerticalInterpPdf.cc:245–268`) ignores its `code` parameter and unconditionally reads `_normIntMgr.getObjByIndex(0)` (instead of `code - 1`)!

#### `CropUnderflows(1e-9)` & Renormalization Parity Matrix (Tickets 1A & 1B Verified)

| Behavior | `FastVerticalInterpHistPdf2` (`src/VerticalInterpHistPdf.cc:887–919, 1030–1060`) | `CMSHistFunc` (`src/CMSHistFunc.cc:53–64, 607–613`) | `CMSHistSum` (`src/CMSHistSum.cc:360–412`) | `VerticalInterpHistPdf` (`src/VerticalInterpHistPdf.cc:201–233`) |
|---|---|---|---|---|
| **Template normalization at init** | Normalized to $\int h\,dx = 1$ (`Normalize()`). | Raw bin densities $n_b / \Delta x_b$ (no unit norm; `selfNormBins`). | Same as `CMSHistFunc` (stolen from `storage_`). | Normalized to $\int h\,dx = 1$ (`Integral("width")`). |
| **`QuadLinear` / `shape` floor** | `CropUnderflows(1e-9, activebinsonly=true)` in `syncTotal`. | `CropUnderflows(1e-9)` in `updateCache` (L612). | `staging_.CropUnderflows(1e-9)` per process (L366), then `cache_.CropUnderflows(1e-9)` after bin shifts (L410). | `if (val <= 0) val = 1e-9` (L227). |
| **Renormalized after `CropUnderflows` in `shape`?** | **YES** (`_cache.Normalize()` at L1058). | **NO**! Cropped bins inflate total integral. | **NO**! Cropped bins inflate process and total integral. | **YES** (`_cacheTotal->Scale(1/norm)` at L231). |
| **`LogQuadLinear` / `shapeN` floor & scaling** | `Exp()` ONLY — **NO** `CropUnderflows(1e-9)` (empty bins stay `0`), then `_cache.Normalize()`. | `Exp()` $\to$ `Scale(step1.Integral() / cache_.Integral())` (unweighted bin sum, ignores widths!) $\to$ **`CropUnderflows(1e-9)`** (empty bins become `1e-9`!). | Same as `CMSHistFunc` (`storage_[idx].Integral() / shape.Integral()` $\to$ `CropUnderflows(1e-9)`). | `if (val <= 0) val = 1e-9` then `Scale(1/norm)`. |
| **Inactive padding bins (`setActiveBins`)** | `setActiveBins` calls `CropUnderflows(1e-9, false)` on **ALL** bins including inactive padding (`L890–891`), so padded bins carry $10^{-9}\times\text{rate}$ in `FitDiagnostics`! | `setActiveBins` only shrinks `size_` (`L188–195`); inactive padding bins remain `0`. | Inherits `CMSHistFunc` `cache_` active size; padding bins stay `0`. | N/A |
| **`hist-mode` interaction (`autoMCStats`)** | N/A | `hist-mode=1`: Up/Down TH1s rescaled to nominal integral in `ShapeTools.py:972–980`; norm effect in `getExtraNorm`. `hist-mode=2`: un-normalized Up/Down TH1s; `getExtraNorm` returns `None`. **`hist-mode=0`: SILENT BUG** (see Sec. 3.2!). | Same as `CMSHistFunc`. | N/A |

#### `--X-rtd FAST_VERTICAL_MORPH` & `CMSExternalMorph` / `CMSInterferenceFunc` (Tickets 1C & 1E Verified)
- **`--X-rtd FAST_VERTICAL_MORPH`** enables `CMSHistFunc::EnableFastVertical()` and `CMSHistSum::EnableFastVertical()` (`enable_fast_vertical_ = true`). After the first evaluation, `fast_vertical_ = true` (`CMSHistFunc.cc:613`) / `fast_mode_ = 1` (`CMSHistSum.cc:329`). Subsequent updates skip unchanged nuisances (`x == vertical_prev_vals_[v]`) and incrementally apply `DiffMeld(diff, sum, 0.5*x, s(x), 0.5*xold, s(xold))` (`FastTemplate_Old.cc:326–330`), accumulating tiny floating-point drift over long fits.
- **Ticket 1C (`CMSHistFunc` + `CMSExternalMorph` under `FAST_VERTICAL_MORPH`):**
  - Contrary to concern that `FAST_VERTICAL_MORPH` permanently skips `external_morph_` updates, `CMSHistFunc.cc:326–329` **explicitly checks**:
    ```cpp
    bool external_morph_updated = (external_morph_.getSize() && static_cast<CMSExternalMorph*>(external_morph_.at(0))->hasChanged());
    if (step1 || external_morph_updated) { fast_vertical_ = false; }
    ```
    and `CMSHistFunc::initialize()` (`L138–142`) registers `external_morph_->getParameters({*x_})` into `vmorph_sentry_`. On evaluation 1, `fast_vertical_` is `false`, so `batchGetBinValues()` runs `CMSInterferenceFunc::initialize()` (which registers `coefficients_` into `CMSInterferenceFunc::sentry_`) and calls `sentry_.reset()`. When any interference parameter subsequently changes, `vmorph_sentry_` goes dirty, `CMSInterferenceFunc::hasChanged()` returns `!sentry_.good() == true`, `fast_vertical_` resets to `false`, and `step2` cleanly recomputes `step1 * extdata` followed by full `Meld` over all vertical morphs. `CMSHistSum::updateMorphs()` (`L266–272`) has the exact same `morph->hasChanged() -> fast_mode_ = 0` reset.
  - **HOWEVER, two real bugs exist in `CMSExternalMorph` / `CMSInterferenceFunc`:**
    1. **Confirmed OOB index bug in `CMSHistSum::injectExternalMorph` (`src/CMSHistSum.cc:770–775`, Ticket 1C):**
       ```cpp
       for (auto other_idx : external_morph_indices_) {
         if ( idx == other_idx ) {
           external_morphs_.replace(external_morphs_[idx], morph); // BUG: idx is process index, NOT position in external_morphs_!
           return;
         }
       }
       ```
       Replacing an external morph on process `idx` indexes `external_morphs_[idx]` instead of the loop position `pos`, causing out-of-bounds memory access / wrong replacement whenever `idx >= external_morphs_.size()` (still unfixed on `main`!).
    2. **Negative-yield clamping in `InterferenceModel` (`CMSInterferenceFunc.cxx:25`, `CMSHistFunc.cc:612`, `CMSHistSum.cc:366`, Ticket 1E):** `CMSInterferenceFunc` computes the quadratic form $w_b(\vec{c}) = \vec{c}^T M_b \vec{c}$ (where `binscaling` packs the lower triangle of symmetric $M_b$). If a standalone interference process produces a negative bin weight, **both `CMSHistFunc` (`L612`) and `CMSHistSum` (`L366`) clamp each process's bin content to `1e-9` via `CropUnderflows()` *before* summing across processes!** Thus `InterferenceModel` only preserves exact physics when scaling a **positive-total** combined process ($|A_{\text{SM}} + A_{\text{BSM}}|^2 \ge 0$), never a standalone negative interference template.

---

### 2.3 Horizontal Morphing (`CMSHistFunc` & `RooMorphingPdf`)

**Source:** `src/CMSHistFunc.cc:155–186, 282–519, 658–1170`, `src/RooMorphingPdf.cc:1–598`.

Combine does **not** invoke ROOT's `RooMomentMorph` directly in `ShapeTools.py`; instead, horizontal (e.g., mass) morphing of binned templates is implemented inside two Combine C++ classes:

1. **`CMSHistFunc` (`src/CMSHistFunc.cc`, supports 1 horizontal parameter `hmorphs_.getSize() <= 1`, `L233`):**
   - **`HorizontalType::Closest` (`L308–315`):** Snaps to nearest template point (`fabs(*upper - val) <= fabs(val - *lower)`).
   - **`HorizontalType::Integral` (default, `L452–492, 658–665, 762–1164`):** Cached `th1fmorph` CDF-quantile interpolation (Alex Read 1999): builds normalized CDFs $F_1(x), F_2(x)$, merges CDF knots `(x1, x2, y)` once in `prepareInterpCache()`, linearly interpolates quantile edges $x_{\text{interp}}(y) = w_1 x_1(y) + w_2 x_2(y)$ with $w_2 = (m - m_1)/(m_2 - m_1)$, $w_1 = 1 - w_2$, re-projects onto bin edges, differentiates $h_b = (F_{\text{interp}}(x_{b+1}) - F_{\text{interp}}(x_b))/\Delta x_b$, calls `CropUnderflows(1e-9)`, and scales to linearly interpolated integral $y_m = y_1 + \frac{y_2 - y_1}{m_2 - m_1}(m - m_1)$. Clamps to endpoint template outside $[m_{\min}, m_{\max}]$.
   - **`HorizontalType::Moment` (`L155–186, 339–451, 667–760`):** Ported directly from `RooMomentMorph.cxx`. Pre-inverts the Vandermonde matrix $M_{ij} = (m_i - m_0)^j$ (`L166–176`), computes first/second moments $\mu_i, \sigma_i^2$ (`L667–680` — note `c.sigma` actually stores the **variance** $\langle x^2 \rangle - \langle x \rangle^2$, NOT the standard deviation $\sigma$!! Wait: in `L370`, `slope = sigmas[hi] / C` uses ratio of variances rather than ratio of standard deviations, whereas standard `RooMomentMorph` uses $\sigma_i / \sigma_{\text{interp}}$—a subtle squared-width scaling divergence from `RooMomentMorph`!), computes affine shift-and-scale $(x \mapsto \text{slope}_i x + \text{offset}_i)$ with 5 weight modes (`Linear`, `NonLinear`, `NonLinearPosFractions`, `NonLinearLinFractions`, `SineLinear`), and integrates each shifted template over target bin edges.
   - Note that horizontal morphing is applied **before** vertical morphing (`step1` -> `step2`, `morph_strategy_ == 0`), and `CMSHistSum` explicitly rejects horizontal morphing (`CMSHistSum.cc:62–64`).

2. **`RooMorphingPdf` (`src/RooMorphingPdf.cc`):** Legacy wrapper around a list of `FastVerticalInterpHistPdf2` objects at discrete mass points, performing uncached `th1fmorph` CDF interpolation (`L209–598`) and optional fine-to-coarse `rebin_` mapping, followed by `CropUnderflows(1e-9)` and `Normalize()`.

---

### 2.4 Automatic MC Statistical Uncertainties (`autoMCStats`)

**Source:** `python/DatacardParser.py:610–626`, `python/ShapeTools.py:118–120, 177–178, 191–287, 349–377, 956–984, 1103–1106`, `src/CMSHistErrorPropagator.cc`, `src/CMSHistSum.cc`, `src/CMSHistFuncWrapper.cc`, `combine_main/src/CMSHistSumWrapper.cc`.

#### Datacard Parsing & Defaults (`DatacardParser.py:610–626`)
Syntax: `<channel_or_glob> autoMCStats <threshold> [include-signal = 0] [hist-mode = 1]`
- `statThreshold = float(f[2])`: if `< 0`, `CMSHistFunc` + `CMSHistErrorPropagator`/`CMSHistSum` are still built (`channelBinParFlag = True`), but `setupBinPars()` is **not** called (`ShapeTools.py:212`).
- `statIncludeSig = bool(int(f[3])) if len(f) >= 4 else False` (default `0`).
- `statHistMode = int(f[4]) if len(f) >= 5 else 1` (default `1` — **contradicts the error string at `DatacardParser.py:612` which says `[hist-mode = 0]`!**).
- Note: `autoMCStats` only operates on `TH1` inputs (`ShapeTools.py:492–496`). On counting cards without `shapes`, `CountingModelBuilder` ignores `binParFlags`. On `shapes * * FAKE`, `pdfs.at(0)` is a `RooUniform` without `getXVar()`, crashing at `ShapeTools.py:197`/`207`.

#### Exact Per-Bin Parameter Assignment Algorithm (`CMSHistErrorPropagator.cc:264–431`, `CMSHistSum.cc:487–655`)
Let $v_i = h_{i,b}$ and $e_i = \sigma_{i,b}$ be process $i$'s bin content and bin error (both divided by bin width $\Delta x_b$), and $c_i$ be its nominal coefficient (`coeffvals_[i]`).

1. **Signal exclusion scope (`include-signal = 0`, Ticket 1A verified):**
   When `include-signal = 0`, signal processes receive attribute `skipForErrorSum` (`ShapeTools.py:177–178`). Inside `setupBinPars()`:
   $$\text{sub\_sum} = \sum_{i \notin \text{skip}} c_i v_i, \qquad \text{sub\_err} = \sqrt{\sum_{i \notin \text{skip}} (c_i e_i)^2}$$
   **Crucial subtlety:** `skip_idx` is **ONLY** used for the `sub_err <= 0` skip (`L315`) and the threshold count $n$ (`L322`). It is **NEVER** excluded from `toterr_[j]` (`L118–120`) or the per-process loop (`L333`)! Thus:
   - If `sub_err <= 0` (e.g., zero background error, even if signal has non-zero MC error): the entire bin gets **no** MC-stat parameter (`bintypes[j][0] = 0`).
   - Otherwise, once the bin qualifies, signal MC errors ARE included in `toterr_[j]` (merged Gaussian) AND signal gets its own per-process Poisson/Gaussian parameter when $n \le \tau$.

2. **Effective event count rounding & threshold comparison (Ticket 1A verified):**
   - `CMSHistErrorPropagator.cc:322`: $n = \lfloor 0.5 + (\text{sub\_sum} / \text{sub\_err})^2 \rfloor$ (`std::floor`).
   - `CMSHistSum.cc:546` (`v11.1.0`): `int(0.5 + (sub_sum/sub_err)^2)` — **32-bit signed integer overflow bug** when $(\text{sub\_sum}/\text{sub\_err})^2 > 2^{31}-1$ (wraps negative, falsely triggering `n <= poissonThreshold`!). **Fixed in `main` commit `69886fe`** to `std::floor`.
   - Exact split: **`n <= poissonThreshold`** (`<=` triggers per-process mode; strictly **`>`** triggers merged Barlow-Beeston-lite Gaussian!).

3. **Branch A — Merged Barlow-Beeston-Lite Gaussian ($n > \tau$ and $\text{toterr}_j > 0$, `bintypes[j][0] = 1`):**
   - Creates `prop_bin<ch>_bin<j>` $\in [-7, 7]$, initial value $0$, error $1$, attributes `createGaussianConstraint`, `forBarlowBeeston`, and `optimizeBounds` (unless `--X-no-optimize-bound-nusances`).
   - Constraint: `SimpleGaussianConstraint` (or `Gaussian` if `--no-optimize-pdfs`) with global observable `prop_bin<ch>_bin<j>_In[0,-7,7]` (constant) and $\sigma = 1$.
   - Bin prediction (`L162`):
     $$\mu_j(\beta_j) = \max\!\bigl(10^{-9},\; \text{valsum}_j + \text{toterr}_j \cdot \beta_j\bigr)$$
   - Per-process shift redistribution in `CMSHistFuncWrapper` (`CMSHistErrorPropagator.cc:131–136, 166–168, 440–443`) and `CMSHistSumWrapper` (`combine_main/src/CMSHistSum.cc:612–616`):
     $$\Delta h_{i,j} = \beta_j \cdot \frac{\text{toterr}_j \cdot (c_i e_{i,j})^2}{\text{err2sum}_j \cdot c_i} = \beta_j \cdot \frac{c_i e_{i,j}^2}{\text{toterr}_j}$$
     (Note: multiplying by $c_i$ and summing over $i$ yields $\sum_i c_i \Delta h_{i,j} = \beta_j \cdot \text{toterr}_j$.)

4. **Branch B — Per-Process Parameters ($n \le \tau$, `bintypes[j].resize(n_procs, 4)`):**
   For each process $i$ (using raw template density $v_p = v_i$ and $e_p = e_i$, independent of $c_i$):
   - $e_p \le 0$: skip (`bintype = 4`).
   - $v_p < 0$ and $e_p > 0$: skip (`bintype = 4`, prints `"Cannot handle negative content, ignore"`).
   - $v_p > 0$, $e_p > 0$, and $v_p \ge 0.999\,e_p$ (`0.999` rounding tolerance, `L353`):
     Compute $n_p = \lfloor 0.5 + (v_p / e_p)^2 \rfloor \ge 1$ (`std::floor`; `int` in `v11.1.0` `CMSHistSum.cc:578`).
     - **If $n_p \le \tau$ (Per-process Poisson, `bintype = 2`):**
       - Bounds via $\pm 7\sigma$ Garwood/chi-squared quantiles (`L360–362`):
         $$r_{\min} = \frac{1}{2}\,F_{\chi^2_{2 n_p}}^{-1}\!\bigl(\Phi(-7)\bigr), \qquad r_{\max} = \frac{1}{2}\,F_{\chi^2_{2 n_p + 2}}^{-1}\!\bigl(1 - \Phi(-7)\bigr)$$
         where $\Phi(-7) = \texttt{ROOT::Math::normal\_cdf\_c(7)} \approx 1.2798\times 10^{-12}$.
       - Creates `RooRealVar` $\nu_{p,j} = \texttt{prop\_bin<ch>\_bin<j>\_<proc>}$ with **initial value $n_p$** (NOT $n_p + 1$ as in `gmN`!), range $[r_{\min}, r_{\max}]$, and `RooProduct` $\gamma_{p,j} = \nu_{p,j} \cdot (1/n_p)$ in `binpars_`.
       - Constraint (`ShapeTools.py:239–253`): `RooPoisson("<name>_Pdf", "", <name>_In[n_p, minObs, maxObs], <name>, 1)` (with `noRounding = true`), where `minObs`/`maxObs` step outward until `TMath::Poisson(obs, n_p + 1) <= normal_cdf_c(7)`.
       - Bin prediction (`L174–176`): adds $(\nu_{p,j}/n_p - 1)\, v_{i,j} c_i$ to `cache_[j]`.
       - **CRITICAL `v11.1.0` `CMSHistSum` BUG (`src/CMSHistSum.cc:396–397`):** Used `compcache_[i][j]` instead of the exponentiated/cropped `finalcache_[i][j]`, so for `shapeN` (`LogQuadLinear`) it multiplied $(\gamma_{p,j} - 1)$ by $\ln(v_{i,j})$ instead of $v_{i,j}$! **Fixed in `main` commit `8a183a8`.**
       - **CRITICAL `v11.1.0` `ShapeTools.py:254–255` BUG:** Stripped `"_prod"` from any process name ending in `_prod`, crashing `self.out.var(parname)`. **Fixed in `main` commit `0c1c611`.**
     - **If $n_p > \tau$ (Per-process Additive Gaussian, `bintype = 3`):**
       - Creates `prop_bin<ch>_bin<j>_<proc>` $\in [-7, 7]$ (init $0$, err $1$, `SimpleGaussianConstraint`, `optimizeBounds`).
       - Bin prediction (`L179–180`): adds $\nu_{p,j} e_{i,j} c_i$ to `cache_[j]`.
   - $v_p \ge 0$ and $e_p > v_p$ (including $v_p = 0, e_p > 0$!): **Per-process Additive Gaussian (`bintype = 3`)**, same as above. (Notice this contradicts `docs/part2/bin-wise-stats.md:28` which falsely claims $n_i = 0$ is skipped!)

#### Closed-Form Analytic Barlow-Beeston Profiling (`CMSHistErrorPropagator.cc:192–261`, `CMSHistSum.cc:415–484`)
Active by default (`--X-rtd MINIMIZER_analytic`, disabled via `--X-rtd MINIMIZER_no_analytic`) **ONLY** for `bintype == 1` (merged Gaussian) bins whose parameter is not constant (`L234`). Per-process Poisson (`bintype == 2`) and Gaussian (`bintype == 3`) parameters are always left to Minuit.

For each active bin $j$, let $d_j = \text{data}_j$, $y_j = \text{valsum}_j \cdot \Delta x_j$, $\sigma_j = \text{toterr}_j \cdot \Delta x_j$, and $g_j = \tilde{\beta}_j$ (global observable). Minimizing the bin NLL
$$-\ln L_j(\beta_j) = (y_j + \sigma_j \beta_j) - d_j \ln(y_j + \sigma_j \beta_j) + \frac{1}{2}(\beta_j - g_j)^2$$
gives the quadratic equation $\beta_j^2 + b_j \beta_j + c_j = 0$ with (`L204–209`):
$$b_j = \sigma_j + \frac{y_j}{\sigma_j} - g_j, \qquad c_j = y_j - d_j - \frac{y_j}{\sigma_j}\,g_j$$
solved via the cancellation-safe Citardauq formula:
$$t_j = -\frac{1}{2}\Bigl(b_j + \operatorname{copysign}(1.0, b_j)\sqrt{b_j^2 - 4 c_j}\Bigr), \qquad \hat{\beta}_j = \max\!\left(t_j,\; \frac{c_j}{t_j}\right)$$
and pushed via `if (toterr_[j] > 0.) bb_.push_res[j]->setVal(bb_.res[j])` (`L212`), which respects the `RooRealVar` range (`[-7, 7]` in `Significance`/`AsymptoticLimits`/`GoodnessOfFit`; unbounded in `FitDiagnostics`/`MultiDimFit` after `optimizeBounds`).

**Verified Technical Subtleties (Ticket 1B):**
1. **`dynamic_cast<RooGaussian*>` (`CMSHistErrorPropagator.cc:242`, `CMSHistSum.cc:465`):** `SimpleGaussianConstraint` **publicly inherits from `RooGaussian`** (`interface/SimpleGaussianConstraint.h:6`), so `dynamic_cast<RooGaussian*>` succeeds for both `SimpleGaussianConstraint` and `RooGaussian`.
2. **Stale `bb_.gobs` caching trap (`CMSHistErrorPropagator.cc:218, 249`):** `setAnalyticBarlowBeeston(true)` reads `gobs->getVal()` **by value once** into `bb_.gobs` and sets `bb_.init = true`; subsequent calls with `flag = true` early-return at L218! If global observables are mutated (e.g., Asimov/toy generation) without first calling `setAnalyticBarlowBeeston(false)` (which clears `bb_` and resets `bb_.init = false`), `runBarlowBeeston()` solves against **stale global observables**!
3. **`setData()` behavior on empty/weighted/out-of-range bins (`CMSHistErrorPropagator.cc:506–517`, `CMSHistSum.cc:744–755`):** Allocates `data_.resize(cache_.fullsize(), 0.)`, so empty bins absent from `data` default to `0.0`. For each entry in `data`, writes `data_[idx] = data.weight()` (direct assignment, **not `+=`**, assuming 1 entry per bin; unbinned datasets with multiple events per bin would silently overwrite!). Out-of-range `x` yields `idx == -1` or `fullsize()`, causing an unchecked out-of-bounds write!
4. **`--use-histsum` crash in `v11.1.0` without `--no-wrappers`:** In `v11.1.0`, `ShapeTools.py:351` passed `CMSHistSum` to `CMSHistFuncWrapper` (which takes `CMSHistErrorPropagator&`), throwing a PyROOT `TypeError` unless `--no-wrappers` was also passed. Fixed on `main` by adding `CMSHistSumWrapper` (`ShapeTools.py:354–361`, `src/CMSHistSumWrapper.cc`).

---

### 2.5 Parametric Histograms, Discrete Profiling (`RooMultiPdf`) & Analytic/EFT PDFs

#### `RooParametricHist` & `RooParametricHist2D` (`src/RooParametricHist.cxx`, `src/RooParametricHist2D.cxx`, `interface/CombineMathFuncs.h:309–468`)
- **Evaluation (`parametricHistEvaluate`):** For $x \in [x_i, x_{i+1})$ ($0 \le i < N_{\text{bins}}$; returns `0.0` outside, including exact $x = x_{N_{\text{bins}}}$):
  - Without morphs: $f(x) = p_i / \Delta x_i$. **No negative-bin flooring** (if $p_i < 0$, returns negative density).
  - With morphs (`addMorphs(hpdfU, hpdfD, cVar, smoothRegion)`, `RooParametricHist.cxx:137–159`): snapshots the initial bin yield $f_{0,i} = p_i^{(\text{init})}$ at `addMorphs()` time, stores fixed absolute differences $\text{diff}_{i,k} = (w_{U,i} - f_{0,i}) - (w_{D,i} - f_{0,i})$ and $\text{sum}_{i,k} = (w_{U,i} - f_{0,i}) + (w_{D,i} - f_{0,i})$, and evaluates (`CombineMathFuncs.h:325–341`):
    $$f(x) = \frac{p_i}{\Delta x_i} \prod_{k=1}^{n_{\text{morphs}}} \left[ 1 + \frac{1}{p_i}\cdot\frac{\theta_k}{2}\Bigl(\text{diff}_{i,k} + s(\theta_k; q)\,\text{sum}_{i,k}\Bigr) \right]$$
  - **Four confirmed bugs in `RooParametricHist` & its codegen (Tickets 1E, 1F, 2D):**
    1. **Zero-division `NaN` trap:** When $p_i = 0$ (e.g., unconstrained bin parameter hitting lower bound `0`), `1.0 / parVal` is $\infty$, producing $0 \cdot \infty = \text{NaN}$ whenever morphs are attached!
    2. **Scaled shape systematic null-pointer crash (`ShapeTools.py:1041`):** `ShapeTools.py` calls `nominalPdf.addMorphs(shapeUp, shapeDown, coeffs.find(syst), qrange)`. If the datacard cell has scale $\ne 1$, `coeffs` contains `<syst>_scaled_<ch>_<proc>`, not `<syst>`, so `coeffs.find(syst)` returns `nullptr`!
    3. **Inconsistent single-bin named-range integral (`CombineMathFuncs.h:450–456`):** If a named integration range $[x_{\min}, x_{\max}]$ lies strictly inside a single bin (`bins[i-1] < xmin && bins[i] > xmax`), `parametricHistIntegral` returns `sum / fullSum` (normalized fraction), whereas every other branch returns raw unnormalized `sum`!
    4. **Broken `--nllbackend codegen` lowering (`src/CombineCodegenImpl.cxx:256–271, 297`, Tickets 1F & 2D):**
       - L268–270 appends `";\n"` to `code`, calls **both** `ctx.addToCodeBody(code.str())` (discarding the return value!) **and** `ctx.addResult(&arg, code.str())` (embedding a trailing semicolon inside downstream expressions!). **Still unfixed on `main`!** (Note: `test/CMakeLists.txt:333` only runs `combine -M MultiDimFit` on the default `"combine"` backend; `.github/workflows/development-tests-ci.yml:214` runs `--nllbackend codegen` on `datacard_RooParametricHist.txt` where it works only if the top-level RooFit codegen wraps `addResult` into a single statement or falls back.)
       - L297 calls `arg.getObs().getMin(rangeName)` when `rangeName != nullptr`, where `RooParametricHist::getObs()` (`RooParametricHist.h:33`) does a C-style cast `(RooRealVar&)x` on the **`RooRealProxy` member itself** instead of `x.arg()` — instant UB!
       - **Empty morphs check (Ticket 2D):** When `hasMorphs() == false`, `arg.getCoeffList().size() == 0`. Both `parametricHistEvaluate` (`CombineMathFuncs.h:356`: `nMorphs > 0`) and `parametricMorphFunction` (`L389`: `for (int i = 0; i < nMorphs; ++i)`) safely perform 0 iterations even if codegen lowers the empty `RooListProxy` to a non-null buffer.
- **`RooParametricHist2D` (`src/RooParametricHist2D.cxx`):** No morphing support; flat index `N_bins_x * bin_iy + bin_ix`, density `par / (dx * dy)`, unimplemented named-range integral (prints warning and returns `0`!).

#### `RooParametricShapeBinPdf` (`interface/RooParametricShapeBinPdf.h`, `src/RooParametricShapeBinPdf.cc`, Ticket 1E)
- Pre-creates `xBins + 1` RooFit integrals of an underlying analytical PDF `mypdf` over bin ranges `[xArray[i], xArray[i+1]]` plus full range.
- Evaluates `integral = getIntegral(iBin)->getVal() / (xHigh - xLow)`, floored at `0.0` (`integral > 0.0 ? integral : 0`).
- **Confirmed buffer overflow (`RooParametricShapeBinPdf.h:47`, `RooParametricShapeBinPdf.cc:95–97`):** Stores bin edges in fixed-size `Double_t xArray[2000];` with **zero bounds checking** in `setTH1Binning()`—any histogram with $\ge 2000$ bins silently corrupts memory (`xMax`, `xMin`, and adjacent heap objects)!

#### `RooMultiPdf` & `CachingMultiPdf` (`interface/RooMultiPdfCombine.h`, `src/CachingMultiPdf.cc`, Ticket 1E)
- **ROOT version split:** For `ROOT < 6.37.00`, Combine compiles its own `RooMultiPdf` (`RooMultiPdfCombine.h:20–53`, `CachingMultiPdf.cc:19–64`); for `ROOT >= 6.37.00`, it includes upstream `<RooMultiPdf.h>`.
- **Evaluation:** `evaluate()` returns `getCurrentPdf()->getVal(c.nset())`; `getLogVal(nset)` returns `getCurrentPdf()->getLogVal(nset)`; `selfNormalized()` returns `true`. Neither includes the discrete-profiling penalty!
- **Penalty term:** Computed by `getCorrection() = cFactor * corr[x]`, added directly to the NLL inside `CachingSimNLL::evaluatePartition()` (`src/CachingNLL.cc:710`, `combine_main/src/CachingNLL.cc:712`) and `ChannelSumNLL` (`combine_main/src/ChannelSumNLL.cc:278`):
  $$\text{NLL}_{\text{penalized}} = \text{NLL} + c_{\text{factor}} \cdot n_i \quad \Longleftrightarrow \quad 2\text{NLL}_{\text{penalized}} = 2\text{NLL} + (2 c_{\text{factor}}) \cdot n_i$$
  - Default `PenaltyScheme::PVAL`: `cFactor = 0.5` ($+0.5\,n_i$ to NLL, $+1.0\,n_i$ to $2\text{NLL}$).
  - `PenaltyScheme::AIC`: `cFactor = 1.0` ($+1.0\,n_i$ to NLL, $+2.0\,n_i$ to $2\text{NLL}$).
- **Critical parameter-counting quirk (`CachingMultiPdf.cc:31–35`):** In Combine's constructor (ROOT `< 6.37`), `n_i = pdf->getVariables()->selectByAttrib("Constant", false)->size()` is frozen into a `RooConstVar` **at construction time**. Because `getVariables()` includes the non-constant **observable(s)** (e.g., $m_{\gamma\gamma}$), `n_i` actually equals $N_{\text{free params}} + N_{\text{obs}}$ (canceling in $\Delta(2\text{NLL})$ only when all candidate PDFs depend on the same observables), AND freezing any shape parameter *after* constructing the `RooMultiPdf` (e.g., via `--freezeParameters` or `nuisance edit freeze`) **does not reduce its penalty!**

#### Specialized Analytic & EFT Classes
- **`RooEFTScalingFunction` (`interface/RooEFTScalingFunction.h:25`, `src/RooEFTScalingFunction.cc:22–86`, Ticket 1C verified):**
  Computes $1 + \sum_i a_i c_i + \sum_{i \le j} b_{ij} c_i c_j$. **Confirmed severe bug:** `std::map<std::vector<RooAbsReal*>, double> vcomponents_` has **no `//!` transient marker** and is **shallow-copied verbatim** in the copy constructor (`L67`: `vcomponents_(other.vcomponents_)`) instead of re-binding against redirected `terms_`! During `RooCustomizer`, NLL cloning, or workspace I/O deserialization, `evaluate()` dereferences stale/un-redirected raw pointers from `other`. Additionally, `term_name.Tokenize("_")` at L27–28 leaks two `TObjArray`s per quadratic term.
- **`RooPower` (`src/HGGRooPdfs.cc` + `combine_main` commit `0dd4f49`, Ticket 2C verified):**
  - `v11.1.0`: Direct `pow(x, c)` with analytical integral `(pow(xmax, c+1) - pow(xmin, c+1))/(c+1)` (catastrophic cancellation near $c = -1$, only guarded at exact `c == -1.0`!).
  - `main`: Factored into `CombineMathFuncs::powerEvaluate`/`powerIntegral` + codegen + Clad reverse-mode pullback. For $|t| = |c + 1| < 10^{-4}$, evaluates the cancellation-free form:
    $$I(x_{\min}, x_{\max}, c) = \exp(t \ln x_{\min}) \cdot \frac{\operatorname{expm1}\!\bigl(t\ln(x_{\max}/x_{\min})\bigr)}{t}$$
    and provides custom pullback `powerIntegral_pullback` with exact derivative $\frac{\partial I}{\partial c} = (\ln x_{\max})^2\phi(t\ln x_{\max}) - (\ln x_{\min})^2\phi(t\ln x_{\min})$, where $\phi(u) = (u e^u - \operatorname{expm1}(u))/u^2$ switches to the 4th-order Taylor polynomial $\frac{1}{2} + \frac{u}{3} + \frac{u^2}{8} + \frac{u^3}{30} + \frac{u^4}{144}$ for $|u| < 10^{-2}$.
- **`RooDoubleCBFast` (`interface/RooDoubleCBFast.h`, `src/RooDoubleCBFast.cc`, Ticket 2C verified):**
  - `v11.1.0`: Standalone VDT-accelerated symmetric-width double-sided Crystal Ball (`my_inv`, `my_exp`, `gbrmath::fast_pow`, heuristic `isfullrange = (tmin < -1000 && tmax > 1000)`, assumes $\alpha_1, \alpha_2 > 0$).
  - `main`: For `ROOT >= 6.38.02` (where ROOT removed `final` from `RooCrystalBall`), `RooDoubleCBFast` (ClassDef v2) inherits directly from `RooCrystalBall` with a `TClass`-reflection `migrateFromV1()` read rule in `classes_def.xml` so legacy v1 workspaces load seamlessly. For `ROOT < 6.38.02`, retains standalone v1.
- **`VectorizedCBShape` (`src/VectorizedCB.cc`, Ticket 1F verified):**
  - **Observable-name/role crash (`L16–20`, FAQ #7 / issue #347):** Checks `obs.contains(w.mvar())`; if `RooCBShape`'s first argument `m` is a `RooFormulaVar` or anything other than the dataset's raw `RooRealVar` observable, throws `std::invalid_argument("CBShape observable is not m: if this is intended, set --X-rtd ADDNLL_CBNLL=0 ...")`.
  - **Silent numerical failures:** In default sorted mode (`VECTCB_MODE=0`), hard-zeros all events with $x > m_0 + 10\sigma$ (`L94, L106` $\to \ln 0 = -\infty$), hardcodes left-tail only (completely wrong if $\alpha < 0$!), and checks `sigma < 0` only once at construction (`L56`).
- **2D Codegen Bugs (`src/CombineCodegenImpl.cxx:144`, `interface/CombineMathFuncs.h:76–78`):** `FastVerticalInterpHistPdf2D2` codegen computes `int numBins = numBinsY * numBinsY;` instead of `numBinsX * numBinsY`, AND `fastVerticalInterpHistPdf2D2` indexes `morphsSum + iCoef * nBinsY` instead of `iCoef * nBins`—doubly broken for non-square 2D histograms or $>1$ morph!

---

### 2.6 Complete Catalog of Constraint PDFs & Default Bounds

**Source:** `python/ModelTools.py:216–858, 933–1025`, `python/ShapeTools.py:220–260`, `src/CMSHistErrorPropagator.cc:359–413`.

| Directive | RooFit Constraint Class (`_Pdf`) | Yield / Shape Effect | Nuisance Var Init, Err & Default Bounds | Global Observable (`_In`) Init & Bounds | `optimizeBounds` Attr? | In `nuisances` / `globalObservables`? |
|---|---|---|---|---|---|---|
| `lnN` ($\kappa$ or $\kappa^-/\kappa^+$) | `SimpleGaussianConstraint` (or `Gaussian` if `--no-optimize-pdfs` or func-scaled) | $\kappa^\nu$ or `AsymPow` via `ProcessNormalization` | `val=0`, `err=1`, `[-7, 7]` (scaled by `sig` if `--X-rescale-nuisance`; dynamic `[-5*sig, +5*sig]` if func-scaled) | `<n>_In[0, -7, 7]` (const) | **Yes** (unless func-scaled or `--X-no-optimize-bound-nusances`) | Yes / Yes |
| `shape` (exact string `"shape"`) | `SimpleGaussianConstraint` (or `Gaussian`) | Template morph + `AsymPow` norm (or `CMSHistFunc` `hist-mode=2`) | `val=0`, `err=1`, **`[-4, 4]`** | `<n>_In[0, -4, 4]` (const) | **Yes** | Yes / Yes |
| `shapeN`, `shape2`, `shapeN2`, `shape?`, `shape*` | `SimpleGaussianConstraint` (or `Gaussian`) | Log/linear template morph + `AsymPow` norm | `val=0`, `err=1`, **`[-7, 7]`** (ONLY exact `"shape"` gets `[-4, 4]`!) | `<n>_In[0, -7, 7]` (const) | **Yes** | Yes / Yes |
| `lnU` ($\kappa$ or $\kappa^-/\kappa^+$), `shapeU` | `RooUniform` (`Uniform::n_Pdf(n[-1,1])`) | Same as `lnN` / `shape` | **`val=0`** (factory midpoint of `[-1,1]`), `err=0`, **`[-1, 1]`** | **NONE** (no `_In` created!) | No | Yes / **No** |
| `unif` ($a, b$) | `RooUniform` (`Uniform::n_Pdf(n[a,b])`) | Linear factor `1 + errline * n` | `val=(a+b)/2`, `[a, b]` | **NONE** | No | Yes / **No** |
| `gmN` ($N$, cell $\alpha$) | `RooPoisson` (`Poisson::n_Pdf(n_In, n, 1)`, `noRounding=true`) | `nominal=alpha`, factor `n` (or `1/N * n` in `selfNormBins`) | **`val = N + 1`**, `[minExp, maxExp]` where `Poisson(N, min/maxExp) <= 1e-12` (step `0.8x`/`1.2x`; `minExp=0` if $N=0$) | `<n>_In[N, minObs, maxObs]` (const; steps `sqrt(N)` if $N>10$ else `1`/`2` until `Poisson(obs, N+1) <= 1e-12`; **`minObs` can go negative for $N>10$!**) | No | Yes / Yes |
| `gmM` (rel. err $v$, uniform across cells) | `RooGamma` (`Gamma::n_Pdf(n, n_In, n_scaling, 0)`) | Multiplicative factor `n` | `val=1`, `[max(0.01, 1-5v), 1+5v]` | `<n>_In[1/v^2, 1, 2/v^2 + 4]` (const; clamped to 1 if $v > 1$!), `n_scaling[v^2]` | No | Yes / Yes |
| `trG` (cell $v$) | `RooGaussian` (NOT `SimpleGaussianConstraint`!) | Linear factor `1 + v * n` | `val=0`, `[trG_min, trG_max]` tightened from `[-7,7]` so `1 + v*n >= 0` | `<n>_In[0, trG_min, trG_max]` (const) | **No** | Yes / Yes |
| `dFD` ($a$, cell $v$) | `RooGenericPdf` (`EXPR`): $\frac{1}{2(1+e^{a((n - n_{\text{In}})-1)})(1+e^{-a((n - n_{\text{In}})+1)})}$ | Linear factor `1 + v * n` | `val=0`, `[-(1+8/a), +(1+8/a)]` tightened so `1 + v*n >= 0` | `<n>_In[0, r]` (const) | No | Yes / Yes |
| `dFD2` ($a$, cell $v$) | `RooGenericPdf` (`EXPR`): $\frac{1}{2(1+e^{a(n-1)})(1+e^{-a(n+1)})}$ | Linear factor `1 + v * n` | Same as `dFD` | `<n>_In[0, r]` (const, **BUG: `@1` absent from formula!**) | No | Yes / Yes |
| `param` (sym: $\mu, \sigma, [\text{lo,hi}]$) | `SimpleGaussianConstraint` (or `Gaussian`) | Direct dependency of parametric PDF / formula | `val=mean`, `err=sigma`, `[lo,hi]` or **`[mean - 4*sigma, mean + 4*sigma]`** | `<n>_In[mean, min, max]` (const) | **No** (L799 commented out!) | Yes / Yes |
| `param` (asym: $\mu, -\sigma_L/+\sigma_R, [\text{lo,hi}]$) | **`RooBifurGauss`** (`BifurGauss(n, n_In, sigmaL, sigmaR)`) | Direct dependency of parametric PDF / formula | `val=mean`, `err=0.5*(sigmaL+sigmaR)`, `[lo,hi]` or **`[mean - 4*sigmaL, mean + 4*sigmaR]`** | `<n>_In[mean, min, max]` (const) | **No** | Yes / Yes |
| `constr` (`formula [deps] sigma`) | `RooGaussian` (`Gaussian(n_In[0.], RooFormulaVar(formula, deps), sigma)`) | Regularization / penalty on formula | Does not create var `n`; constrains vars in `deps` | `<n>_In[0.]` (const, **NO range, NOT in `globalObservables`!**) | No | **No** / **No** |
| `flatParam` (default) | None (`setAttribute("flatParam")` in `doModelConfigs`) | Direct dependency | Pre-existing var (or warning if missing, L1043—despite message *"will create one!"*, it does **NOT** create it!) | None | No | No / No |
| `flatParam` (`--X-assign-flatParam-prior`) | `RooUniform` on `expr(n - n_In)` | Direct dependency | `n[v, x1, x2]` | `<n>_In[v, x1, x2]` (const) | No | Yes / Yes |
| `autoMCStats` Gauss (`bintype` 1 or 3) | `SimpleGaussianConstraint` (or `Gaussian`) | Additive `toterr * x` or `c_i * e_i * x` | `val=0`, `err=1`, `[-7, 7]` | `<n>_In[0, -7, 7]` (const) | **Yes** | Yes (`extraNuisances`) / Yes (`extraGlobalObservables`) |
| `autoMCStats` Poisson (`bintype` 2) | `RooPoisson` (`noRounding=true`) | Multiplicative `(n/n_p - 1) * v_i * c_i` | `val = n_p`, `[rmin, rmax]` ($\pm 7\sigma$ $\chi^2$ quantiles) | `<n>_In[n_p, minObs, maxObs]` (const; `normal_cdf_c(7)` tail) | No | Yes / Yes |
| `rateParam` (type 0: value `[lo,hi]`) | None (`setAttribute("flatParam")`) | Multiplicative factor in `ProcessNormalization` | `val=v`, `[lo,hi]` or unbounded (`removeMin/Max`) | None | No | No / No |
| `extArg` (value `[lo,hi]` or `[const]`) | None (`setAttribute("flatParam")`) | Referenced by formulas/PDFs | `val=v`, `[lo,hi]` or unbounded; const if `[const]` | None | No | No / No |

#### Critical Constraint Mathematical & Behavioral Verifications (Tickets 1A, 1B, 2A, 2D)
1. **Asymmetric `param` (`RooBifurGauss`) normalization & sign flip (Ticket 1A):**
   `ModelTools.py:688–702` creates `RooBifurGauss(x = n, mean = n_In, sigmaL, sigmaR)`. Its unnormalized kernel is $\exp\!\bigl(-\frac{(n - n_{\text{In}})^2}{2\sigma_L^2}\bigr)$ for $n < n_{\text{In}}$ and $\exp\!\bigl(-\frac{(n - n_{\text{In}})^2}{2\sigma_R^2}\bigr)$ for $n \ge n_{\text{In}}$, with exact dimidated Gaussian normalization $\int_{-\infty}^{\infty} = \sqrt{\frac{\pi}{2}}(\sigma_L + \sigma_R)$ (continuous at $n = n_{\text{In}}$). **Frequentist toy-sampling sign inversion:** When generating global observable toys for $n_{\text{In}}$ at fixed nuisance $n = n_0$, the condition $n - n_{\text{In}} < 0$ is equivalent to **$n_{\text{In}} > n_0$**, so `RooBifurGauss` swaps $\sigma_L$ and $\sigma_R$ when sampling $n_{\text{In}}$! (Meanwhile, `combine-fit` `v0.3.2` intentionally diverges by using a symmetric global-observable distribution in toys.)
2. **`SimpleGaussianConstraint` & `SimplePoissonConstraint` (`interface/Simple*.h`, `src/Simple*.cc`):**
   - `SimpleGaussianConstraint` inherits from `RooGaussian`, overrides `selfNormalized() = true`, and caches `scale_ = -0.5/(sig*sig)` so `getLogValFast()` returns $-\frac{(x-\mu)^2}{2\sigma^2}$ (requiring constant `RooRealVar`/`RooConstVar` `sigma`).
   - **Sign bug in `SimplePoissonConstraint::getLogValFast()` (`interface/SimplePoissonConstraint.h:35`):** For `observed >= 1,000,000`, the Gaussian approximation computes `_value = +log(sigma_square)/2 - (diff*diff)/(2*sigma_square)` instead of **`-log(sigma_square)/2`** (inverted sign on the $\ln\sigma$ normalization term!). Furthermore, `logGamma_ = TMath::LnGamma(observed + 1)` is cached once in `init()` and never updated if `x` changes.
3. **`FitDiagnostics` `nuisances_prefit_res` handling (`combine_main` commits `1b40285`, `6983f28`; Tickets 1A, 1B, 2A, 2D):**
   - In `v11.1.0`, `FitDiagnostics` fitted the full `nuisancePdf` including `RooUniform` terms (`lnU`/`shapeU`/`unif`), making the Hessian singular (`status=302, covQual=0`) and zeroing **all** pre-fit uncertainties in `nuisances_prefit` (issue #600).
   - On `main` (`6983f28`, `FitDiagnostics.cc:215–285`): strips all `typeid(*cterm) == typeid(RooUniform)` terms from `prefitConstraints`, temporarily freezes any nuisance in `nuis` not constrained by a remaining term (so `lnU`/`shapeU`/`unif` keep `err=0` while `lnN`/`gmN`/`BifurGauss` get valid Hesse/Minos pre-fit uncertainties!), skips the fit entirely if `prefitConstraints.empty()`, and forces `Combine::nllBackend() = "combine"` (`1b40285`) because `RooSimultaneousOpt::addExtraConstraints()` is ignored by the RooFit `cpu`/`codegen` backends.
   - **Behavior of `constr` in `simNuisancePdf` (Ticket 2D):** Because `ModelTools.py:819–824` adds `<name>_Pdf` (a `RooGaussian` around `RooFormulaVar` of POIs!) to `nuisancePdf` while excluding `<name>` from `nuisances` and excluding `<name>_In` from `globalObservables`, `simNuisancePdf` in `FitDiagnostics.cc` **DOES include `<name>_Pdf`** inside `prefitConstraints`! During the pre-fit nuisance fit:
     - `nuis` does not contain the POIs, and `RooFormulaVar` depends on POIs (which are **NOT** frozen by `nuisFrozenForPrefit` because `nuisFrozenForPrefit` only loops over `*nuis`!).
     - Therefore, the POIs inside `constr` remain **floating** in `nuisanceNLL` (at `preFitValue_`) and get pulled/minimized against the `constr` penalty during the pre-fit nuisance fit (and if a `constr` constrains a linear combination of 3 POIs like $r_0 - 2r_1 + r_2$ with 1 equation and 3 free POIs, the Hessian in the POI subspace is **rank-deficient**, potentially degrading `covQual` of `nuisances_prefit_res`!).

---

## 3. Parser, Model Builder & Precedence Internals

### 3.1 Exact Execution Pipeline & Precedence Order

When `text2workspace.py` runs (`scripts/text2workspace.py:78–103` $\to$ `DatacardParser.py:343–709` $\to$ `ModelTools.py:165–197`):

1. **Phase A — Header Loop (`DatacardParser.py:370–466`):**
   - Reads until first line with `f[0] == "rate"` (`break` at L466).
   - Recognizes ONLY lines whose first whitespace-delimited token is `imax`, `jmax`, `kmax`, `shapes`, `Observation`/`observation`, `bin`, `process`, or `rate`. All other lines (titles, dashes, comments, or **even misplaced systematic lines before `rate`**) are silently skipped!
   - **Critical quirk:** `strip(l)` is **NOT** called in the header loop! Inline `# comments` on `shapes`, `observation`, `bin`, `process`, or `rate` lines are tokenized as data (crashing `float()` or silently appending comments to `shapeMap`).
   - `bin` names starting with `[0-9]+` raise `RuntimeError` (`L409`).
   - Two `process` lines (names & IDs) may appear in either order; auto-swap at `L419` checks `re.match("-?[0-9]+", processline[0]) and not re.match("-?[0-9]+", sigline[0])` (**prefix match**, so a process named `0jet_bkg` fails swap detection if IDs come first!).
   - Process ID `<= 0` is signal; `> 0` is background. Inconsistent signal/background across bins raises `RuntimeError`.

2. **Phase B — Nuisance & Directive Loop (`DatacardParser.py:468–654`):**
   - Skips lines starting with `--` or `#` (`L469`), calls `strip(l)` (stripping inline `#` ONLY if `l.find("#") > 0`, `L291`), skips lines with `<= 1` token (`L474`).
   - `lsyst = f[0]`, `pdf = f[1]`.
   - **Check order (full of subtle traps!):**
     1. Mixed `shape`/`lnN` check (`L481–492`): checks ONLY `shape` vs `lnN` (NOT `shapeN` vs `lnN`!), BEFORE `[nofloat]` stripping and BEFORE `theta`-prefixing!
     2. `[nofloat]` suffix stripped (`L493–495`), sets `nofloat = True` (later sets RooFit attribute `globalConstrained`).
     3. `--X-exclude-nuisance` check (`L496–501`): uses `re.match` (prefix match, NOT fullmatch!) BEFORE `theta`-prefixing and BEFORE checking if `pdf` is `edit`/`group`/`autoMCStats`! A veto pattern matching `"nuisance"` or a channel name silently drops `nuisance edit` or `autoMCStats` lines!
     4. Digit-prefix rewrite (`L502–503`): if `re.match("[0-9]+", lsyst)`, prepends `"theta"`.
     5. Directive dispatch: `lnN`/`lnU`/`gmM`/`trG`/`shape*`, `gmN`, `unif`, `dFD`/`dFD2`, `constr`, `param`, `flatParam`, `extArg`, `rateParam` (`fnmatch` if `"*"` in bin or process, else exact match; checks `f[2] in ret.bins` and `f[3] in ret.processes`), `discrete`, **`edit` (`f[1] == "edit"`, ignoring `f[0]` completely! Executes `doEditNuisance` IMMEDIATELY inline when `options.evaluateEdits=True`, so edits ONLY see systematics declared *above* them!)**, `group` (`=` defines, `+=` appends; redefining raises error), `autoMCStats` (`fnmatch` if `"*"` in channel, else exact match).
     6. Table cell parsing (`L635–653`): `"/"` allowed for `lnN`, `lnU`, and any `pdf` containing `"?"` (so `shape?` accepts `a/b`!); `"-" * len(r)` (any run of dashes) becomes `0.0`; negative numbers forbidden except for `trG`, `dFD`, `dFD2`; **`gmN` silent coercion (`L651–652`):** if `ret.exp[b][p] == 0` and `alpha != 0`, silently overwrites `ret.exp[b][p] = 1e-6`!

3. **Phase C — Post-Parse Cleanup (`DatacardParser.py:668–709`):**
   - Verifies each bin has $\ge 1$ non-zero process, $\ge 1$ background (unless `--X-allow-no-background`), and warns if no signal (unless `--X-allow-no-signal`).
   - **Dead-systematic pruning (`L680–696`):** Drops any table systematic where every `(b, p)` has `ret.exp[b][p] == 0` or `r == 0.0` or `(pdf == "lnN" and r == 1.0)`.
     - **Quirks:** Does **not** treat `lnU` with `1.0` or asymmetric `lnN` `[1.0, 1.0]` as null; does **not** rebuild `ret.systIDMap`; does **not** prune removed names from `ret.groups` (causing `ModelTools.py:866` `doNuisancesGroups()` to crash later!); in `v11.1.0` converted list entries into immutable tuples (fixed on `main`).
   - `--stat` (`L698–700`): wipes `ret.systs = []` (including `gmN`, `param`, `constr`!), while leaving `rateParams`, `extArgs`, `flatParamNuisances`, `discretes`, and `autoMCStats` untouched!
   - `kmax` count check (`L702–705`); `ret.hasShapes = len(ret.shapeMap) > 0`.

4. **Phase D — `ModelBuilder.doModel()` Precedence (`ModelTools.py:165–197`):**
   1. `doObservables()` (`ShapeBuilder`: calls `prepareAllShapes()`, importing workspace PDFs/datasets and any `<pdf>_norm` objects into `self.out`! Also sets `DC.obs[b]`/`DC.exp[b][p]` where `-1` and validates norm consistency within `0.5%` for data / `max(1%, 0.01)` for MC).
   2. `physics.doParametersOfInterest()` + tags every var in `self.out.set("POI")` with `group_POI`.
   3. `physics.preProcessNuisances(self.DC.systs)`.
   4. `doNuisances()` — **first variable-creation pass for datacard parameters** (`systs` in card order; `lnN`/`shape*` overwrite `setVal(0); setError(1)` even if the variable already existed!).
   5. `doExtArgs()` — **second pass**; skips if `self.out.arg(rp)` already exists.
   6. `doRateParams()` — **third pass**, in three sub-passes: (a) type 2 (`file.root:ws` external import), (b) type 0 (free scalar parameters), (c) type 1 (iterative formula resolution). Each sub-pass skips if `self.out.arg(argu)` already exists! When a `rateParam` name appears on multiple lines, the **first** `(bin, process)` key encountered in `DC.rateParams` (insertion order from `parseCard`) sets its value and range; if that line has no `[min,max]`, the parameter is unbounded regardless of ranges on later lines.
   7. `doAutoFlatNuisancePriors()` (only for `--X-assign-flatParam-prior`).
   8. `doFillNuisPdfsAndSets()` (`nuisances`, `nuisancePdf`, `globalObservables`; deduplicates `<n>_Pdf` preserving order; excludes `constr` from `nuisances`).
   9. `doExpectedEvents()` (builds `ProcessNormalization` or constant `n_exp_bin<b>_proc_<p>`).
   10. `doIndividualModels()` (`ShapeBuilder`: `getPdf`, `getExtraNorm`, `CMSHistErrorPropagator`/`CMSHistSum` + `setupBinPars` + `RooRealSumPdf` OR `RooAddPdf`, channel constraint products, `CMSHistFuncWrapper`/`CMSHistSumWrapper`, `group_autoMCStats`).
   11. `doNuisancesGroups()` (validates every group member against `DC.getAllVariables()` and sets `group_<g>` attributes + `RooArgSet`s — note `L894` calls `self.out.var(nuisanceName)` instead of `var`/`cat`, so `discrete` `RooCategory` members pass L886 but add `nullptr` to `group_<g>`!).
   12. `doCombination()` (`RooSimultaneousOpt` / `RooSimultaneous`, `RenameDupObjs`, channel masks, `addExtraConstraints`, `RenameVariable` for renamed `param`s, `--fix-pars`).
   13. `runPostProcesses()` (freezes `DC.frozenNuisances`).
   14. `physics.done()` (e.g., `InterferenceModel` injects `CMSInterferenceFunc`, `FloatingXSBRHiggs` defines `POI`).
   15. `doModelConfigs()` (tags `flatParam`s, writes `ModelConfig`, `ModelConfig_bonly`, `discreteParams`, and saves ROOT file).

### 3.2 Catalog of Physicist-Authored Quirks, Silent Failures & Bugs

| # | Location | Severity | Exact Mechanism |
|---|---|---|---|
| 1 | `ShapeTools.py:969–980` + `CMSHistFunc.cc:546–548` | **Critical** | **`autoMCStats` `hist-mode = 0` silent corruption:** `ShapeTools.py` only handles `hist-mode in [1]` and `[2]`; passing `0` (advertised by `DatacardParser.py:612`!) leaves morph storage empty (`size=0`), so `SumDiff` executes 0 iterations and leaves `sum = diff = nominal`, morphing every shape systematic as $h_0(1+x)$ for $x \ge 1$! |
| 2 | `ShapeTools.py:754–768` | **High** | **`norm_rename_map` multi-channel decoupling (Ticket 2C):** When two channels reuse the same workspace PDF `oname` with a `RooRealVar` `<oname>_norm`, Channel 1 mutates `<oname>_norm` in place inside `self.wsp` to `shape*_proc_ch1__norm` and imports it; Channel 2 finds it via `norm_rename_map`, renames it *again* to `shape*_proc_ch2__norm`, and imports a second independent copy—silently decoupling their normalizations! |
| 3 | `ShapeTools.py:351` (`v11.1.0`) | **High** | **`--use-histsum` crashes without `--no-wrappers`:** Passes `CMSHistSum` to `CMSHistFuncWrapper` (expects `CMSHistErrorPropagator&`). Fixed on `main` via `CMSHistSumWrapper`. |
| 4 | `ShapeTools.py:404` | **High** | **`--optimize-simpdf-constraints=cms` drops `autoMCStats`-only constraints:** Guards `simPdf.addExtraConstraints(self.out.nuisPdfs)` with `if len(self.DC.systs)`, silently omitting `autoMCStats` bin constraints if the card has zero explicit `systs`! |
| 5 | `ShapeTools.py:327` | **Medium** | **`--optimize-simpdf-constraints=lhchcg` duplicates `nuisPdfs` in `model_b`:** `pdf_s` skips `nuisPdfs` for `i > 0` (`L317`), but `pdf_b` (`L327`) forgot the `not (... and i > 0)` check. |
| 6 | `ShapeTools.py:818, 833` | **Medium** | **Undefined `_neverDelete` `NameError`:** The `TH1:xvar` colon syntax immediately crashes because `_neverDelete` is never declared anywhere in `ShapeTools.py`. |
| 7 | `NuisanceModifier.py:388–397` | **High** | **`nuisance edit freeze` short-circuit:** Searches `flatParam`/`rateParam`/`discretes`/`extArgs` first and only searches `datacard.systs` `if not found:`—a regex matching both a `rateParam` and an `lnN` silently skips all matching `systs`! |
| 8 | `NuisanceModifier.py:84` | **Medium** | **`nuisance edit add` omits `add_syst_id()`:** A subsequent `nuisance edit rename` on an added nuisance fails with `"No nuisance parameter found"`. |
| 9 | `NuisanceModifier.py:298–308, 431–439` | **Medium** | **`changepdf` & `flip` asymmetric/value bugs:** `changepdf` crashes on asymmetric `lnN` lists and zeroes `1.0` when converting from `trG`/`unif`/`dFD` to `lnN`; `flip` on `[down, up]` only inspects `down < 1` / `> 1` and inverts without swapping. |
| 10 | `Datacard.py:165, 211–220, 267` | **Medium** | `print_structure()` resets `self.binParFlags = {}`; `barcode()` omits `shapeMap[bin]["*"]` fallback (unlike `ShapeTools.getShape`); `obs(self, bin)` method is shadowed by `self.obs` dict! |
| 11 | `ModelTools.py:122–124` + `FractionModel.py` | **Medium** | **Double `doSet("POI", ...)` bug (Ticket 2C):** `doSet` calls `RooWorkspace::defineSet(name, vars)` with default `extend=kFALSE`. Calling `doSet("POI", "f")` then `doSet("POI", "r")` causes ROOT's `defineSet` to either overwrite or reject redefining `"POI"` (with `RooWorkspace::defineSet` printing an error when `extend=kFALSE` and replacing/dropping `"f"`), so `ModelConfig::SetParametersOfInterest(out.set("POI"))` omits `"f"`. |
| 12 | `ModelTools.py:171–173` + `PhysicsModel.py:835` | **High** | **`FloatingXSBRHiggs` `POI` crash:** `FloatingXSBRHiggs` only calls `doSet("POI", ...)` in `done()`, not `doParametersOfInterest()`; `ModelTools.py:171` iterates `for poi in self.out.set("POI"):` immediately after `doParametersOfInterest()`, crashing on `None`! |
| 13 | `PhysicsModel.py:904, 919` | **High** | **`RatioBRSMHiggs` guaranteed `TypeError`:** `self.modes` is a `list` (`SM_HIGG_DECAYS`), and `L919` computes `self.modes - {self.denominator}` (`list - set`). |
| 14 | `LHCHCGModels.py:59` + `SMHiggsBuilder.py:262–304` | **High** | **Unconstrained `BRU=1` nuisances & `NameError` (Ticket 1C):** `K1`/`K2`/`K3`/`L1`/`L2` default to `BRU=True`, creating 10 floating `RooRealVar`s (`param_mB/mC/mt/alphaS`, `HiggsDecayWidthTHU_*` in `[-7,7]`) with **no** constraint PDFs unless user cards supply `param` lines (`BRU_rules`)! Also `LHCHCGModels.py:59` references undefined `bbH_pdf` instead of `self.bbH_pdf`. |
| 15 | `ModelTools.py:258–262` | **Low** | **`extArg` malformed bracket:** `k extArg 2 [5]` strips `[]` and emits `k[2,5]`, silently creating a variable in `[2, 5]` starting at `3.5`! |
| 16 | `scripts/combineCards.py:107, 424–431` | **Medium** | **PR #1238 vs. deferred `nuisance edit` (Ticket 1F):** `combineCards.py` runs with `evaluateEdits=False`, drops all-`"-"` lines and strips them from `groups` *before* deferred `nuisance edit add` runs, while leaving lines emptied by `nuisance edit drop` to be removed later by `DatacardParser.py` without updating `groups` (crashing `doNuisancesGroups()`). |
| 17 | `FastTemplate.hpp:160, 234, 251` & `FastTemplate_Old.cc:105, 184, 203` | **High** | **`*std::max(begin, end)` UB:** `GetMax()`, `GetMaxOnXY()`, `GetMaxOnY()` call `std::max` (which compares two iterators and returns `end()`!) instead of `std::max_element`, dereferencing one-past-the-end memory when `FastVerticalInterpHistPdf2D2::maxVal()` is invoked! |

---

## 4. Doc-vs-Code Discrepancies (`v11.1.0` & `main`)

| # | Documentation / Error-Message Claim | Exact Source Citation | Actual `v11.1.0` / `main` Code Behavior | Code Citation |
|---|---|---|---|---|
| 1 | `CombineLikelihoodEqns.png` writes $\kappa^{\mathrm{A}} = \kappa^-$ for $\nu \le -0.5$, and $\exp(\frac{1}{2}((\ln\kappa^+ + \ln\kappa^+) + \frac{1}{4}(\ln\kappa^+ - \ln\kappa^-)I(\nu)))$ for $|\nu|<0.5$. | `docs/what_combine_does/CombineLikelihoodEqns.png` | Purely diagram typos. Actual code uses $-\ln\kappa_{\text{low}}$ ($\Rightarrow (\kappa_{\text{low}})^{-\theta}$) for $\theta \le -0.5$ and $\frac{1}{2}(\ln\kappa_{\text{hi}} - \ln\kappa_{\text{lo}}) + \frac{1}{2}(\ln\kappa_{\text{hi}} + \ln\kappa_{\text{lo}}) h(2\theta)$ for $|\theta| < 0.5$. | `interface/CombineMathFuncs.h:100–131` |
| 2 | `lnU` / `shapeU` default nuisance value listed inconsistently in 2024 paper Table 0.4.1 vs. docs; pre-fit behavior undocumented in `v11.1.0`. | `arXiv:2404.06614` Table 0.4.1; `docs/part3/nonstandard.md` | `Uniform::n_Pdf(n[-1,1])`: range `[-1, 1]`, initial value **`0`** (factory midpoint), **no** global observable. On `main` (`6983f28`), excluded from `FitDiagnostics` pre-fit constraint fit so `err=0` without breaking Hesse. | `python/ModelTools.py:532–533`; `combine_main/src/FitDiagnostics.cc:226–240` |
| 3 | `autoMCStats` CLI error message says `[hist-mode = 0]`. | `python/DatacardParser.py:612` | Actual default is **`hist-mode = 1`** (`L615`); passing `0` causes silent phantom morphing corruption (`ShapeTools.py:969–980` skips `setShape`). | `python/DatacardParser.py:615`; `python/ShapeTools.py:969–980` |
| 4 | `autoMCStats` docs claim: *"Processes where $n_i = 0$ are skipped."* | `docs/part2/bin-wise-stats.md:28` | False! A process with $v_p = 0$ and $e_p > 0$ creates a per-process **additive Gaussian** nuisance (`bintype = 3`). Only $e_p \le 0$ or $v_p < 0$ is skipped. | `src/CMSHistErrorPropagator.cc:347–397` |
| 5 | `autoMCStats` docs claim: *"the Poisson is replaced by a Gaussian (with a width of $e_i / n_i$) if $n_i^{\text{eff}} \ge n^{\text{threshold}}$."* | `docs/part2/bin-wise-stats.md:28` | Two errors: (1) condition is strictly **`n_p_r > poissonThreshold`** (`<=` uses Poisson); (2) Gaussian parameter $\nu \sim \mathcal{N}(0,1)$ is **additive** $v_i + \nu e_i$, not multiplicative with width $e_i/n_i$. Also omits `v_p >= 0.999 * e_p` tolerance. | `src/CMSHistErrorPropagator.cc:179, 353, 359, 379–386` |
| 6 | `autoMCStats` doc example shows `prop_..._bin2_W[1.00, 0.00, 12.15] and const [3]`. | `docs/part2/bin-wise-stats.md:61, 65` | Outdated pre-refactor output! Code creates `var` initialized at `n_p_r` (e.g., `3.00`) multiplied by `const [1/n_p_r]` (`0.3333`). | `src/CMSHistErrorPropagator.cc:363–365` |
| 7 | `autoMCStats` docs say `CMSHistFunc` *"offers the same vertical template morphing algorithms offered by `FastVerticalInterpHistPdf2`."* | `docs/part2/bin-wise-stats.md:84` | Misleading: `FastVerticalInterpHistPdf2` renormalizes after `CropUnderflows(1e-9)` (and omits `CropUnderflows` in `shapeN`), whereas `CMSHistFunc::QuadLinear` does **not** renormalize after `CropUnderflows(1e-9)` (and `LogQuadLinear` *does* crop to `1e-9` after `Exp()+Scale()`). | `src/VerticalInterpHistPdf.cc:1043–1059`; `src/CMSHistFunc.cc:607–612` |
| 8 | Docs imply all `shape` morphing uses $C^2$ degree-6 polynomial smoothstep. | `docs/what_combine_does/model_and_likelihood.md` | True for `FastVerticalInterpHistPdf*`/`CMSHistFunc`/`CMSHistSum`, **FALSE** for `VerticalInterpPdf` (parametric PDFs or `--use-HistPdf=always`): `ShapeTools.py:936` passes `qalgo = 0`, selecting **non-differentiable ($C^0$) piecewise quadratic** interpolation, and `shapeN` uses unsmoothed $\kappa^{|x|}$! | `python/ShapeTools.py:936, 1085–1092`; `interface/CombineMathFuncs.h:158–181` |
| 9 | Docs state `lnN`/`shape` nuisances share `[-7, 7]` or omit the `[-4, 4]` special case. | `docs/part2/settinguptheanalysis.md` | Exact string `"shape"` gets **`[-4, 4]`**; `lnN`, `shapeN`, `shape2`, `shapeN2`, `shape?` all get **`[-7, 7]`**; `param` gets **`[mean - 4*sigma, mean + 4*sigma]`** (and does NOT get `optimizeBounds`!). | `python/ModelTools.py:414, 668–677, 743–745, 799` |
| 10 | `ModelTools.py:1043` prints `"Missing variable %s declared as flatParam, will create one!"` | `python/ModelTools.py:1043` | Does **not** create the variable—only prints the message and moves on! | `python/ModelTools.py:1039–1043` |
| 11 | `model_and_likelihood.md` L189, L299 writes $\mathrm{Poiss}(\nu; y)$ and L279 writes $(\nu_\alpha/\omega_\alpha - 1)$. | `docs/what_combine_does/model_and_likelihood.md:189, 279, 299` | Typos: code creates `RooPoisson(y_obs, nu_mean, 1)` (`gmN`, `autoMCStats`), and Poisson bin shift is $(\nu_\alpha / n_\alpha - 1)\,v_\alpha$. | `python/ModelTools.py:513`; `python/ShapeTools.py:252`; `src/CMSHistErrorPropagator.cc:174` |
| 12 | `CombineMathFuncs.h:109` comment says `h(x)` is a "3th order polynomial". | `interface/CombineMathFuncs.h:109` | It is a **5th-order** odd polynomial $\frac{1}{8}(3u^5 - 10u^3 + 15u)$ (making $\theta\log\kappa(\theta)$ 6th-order). | `interface/CombineMathFuncs.h:110, 121` |

---

## 5. Summary of `v11.1.0 -> main` Deltas (Parser, Model Builder & Morphing)

Between `v11.1.0` (2026-09-28) and `main` HEAD (`4d199a0`), the following parser, model-builder, and morphing changes landed:

1. **`DatacardParser.py` & `Datacard.py`:** Kept `ret.systs` entries as mutable `list`s after dead-syst cleanup (instead of immutable tuples) and fixed `Datacard.renameNuisanceParameter()` to rebuild entries and keep `systIDMap` consistent.
2. **`ModelTools.py`:** Removed obsolete `len(X) > 1000` factory warning (`test/test_model_tools.py` added to verify >1000-char expressions work on modern ROOT).
3. **`ShapeTools.py`:**
   - Commit `0c1c611`: Removed buggy `if n.endswith("_prod"): parname = n[:-5]` heuristic; replaced with `assert not isinstance(arg, ROOT.RooProduct)`.
   - Added `CMSHistSumWrapper` creation when `--use-histsum` is used without `--no-wrappers` (fixing `v11.1.0` `TypeError` crash).
   - Commit `4d199a0`: Added `hasNorm` tracking in `prepareAllShapes()` so empty (`norm == 0`) data histograms/datasets still trigger the datacard `observation` consistency check.
4. **`CMSHistSum` & `CMSHistSumWrapper` (`src/CMSHistSum.cc`, `src/CMSHistSumWrapper.cc`, `src/CMSHistFuncWrapper.cc`):**
   - Commit `8a183a8`: Added `finalcache_` to fix the `LogQuadLinear` (`shapeN`) + Poisson `bintype == 2` log-space bug.
   - Commit `69886fe`: Replaced `int(0.5 + ...)` with `std::floor(0.5 + ...)` in `setupBinPars()` (fixing 32-bit int overflow).
   - Commit `02a7540` / `c721f8e`: Shared `CombineMathFuncs::smoothStepFunc`; removed unused `binmods_`.
   - Added `fillProcessShape()`, `wrapperList()`, and `CMSHistSumWrapper`; commits `39f04b5` & `86f0af2` added `forceAnalyticalInt()` and partial-range guards to both `CMSHistFuncWrapper` and `CMSHistSumWrapper`.
5. **`VerticalInterpHistPdf` (`src/VerticalInterpHistPdf.cc`):**
   - Commits `960061b` & `8c96306`: Added `redirectServersHook()` to `FastVerticalInterpHistPdfBase` and `FastVerticalInterpHistPdf2Base` plus `_morphParams.clear()` in `initBase()`, fixing stale nuisance pointers and sentries after workspace copy (`test/test_morphing_copy.py`).
   - Commit `ea37fee`: Passed `RooFit::Scaling(false)` to all `pdf->createHistogram()` calls so non-uniformly binned PDFs cache densities instead of bin-width-scaled counts.
6. **`SimpleCacheSentry` (`src/SimpleCacheSentry.cc`):** `addFunc()` now calls `utils::getAllParameters()` to bypass `getParametersHook()` pruning.
7. **`RooPower` (`src/HGGRooPdfs.cc`, `interface/CombineMathFuncs.h`, `src/CombineCodegenImpl.cxx`, commit `0dd4f49`):** Added cancellation-free `std::expm1` integral near $c = -1$, RooFit codegen lowering, and custom Clad AD pullback `powerIntegral_pullback`.
8. **`RooDoubleCBFast` (`interface/RooDoubleCBFast.h`, `src/RooDoubleCBFast.cc`):** On `ROOT >= 6.38.02`, inherits from upstream `RooCrystalBall` (ClassDef v2) with `TClass`-reflection `migrateFromV1()` read rule.
9. **`FitDiagnostics` pre-fit constraints (`commits 1b40285, 6983f28`):** Excludes `RooUniform` (`lnU`/`shapeU`/`unif`) from `simNuisancePdf` pre-fit, forces `"combine"` backend, and skips fit if no non-flat constraints remain.

---

## 6. Resolution of Applicable Phase 1–2 Verification Tickets

Tickets outside Auditor 3A's scope (NLL evaluation, minimizer loops, statistical methods `AsymptoticLimits`/`Significance`/`HybridNew`/`MultiDimFit`/`GoodnessOfFit`, `diffNuisances.py`, `leeFromUpcrossings.py`, `RobustHesse`) belong to Auditors 3B/3C and are explicitly deferred.

| Ticket Origin | Ticket Summary | Resolution Status | Verified Finding (with Exact Code Citation) |
|---|---|---|---|
| `1A` | `AsymPow` / `logKappaForX` piecewise formula, $|\nu|=0.5$ boundary, `CombineLikelihoodEqns.png` errors | **Resolved** | Exact $C^2$ quintic $h(2\theta)$ in `CombineMathFuncs.h:100–131`; boundary `std::abs(theta) >= 0.5`; diagram errors are purely doc typos. Unchanged from `v10.3.1` to `main`. |
| `1A` | `lnU` / `shapeU` range, default value, `RooUniform`, `nuisances_prefit` after `6983f28` | **Resolved** | `ModelTools.py:532–533`: `Uniform(n[-1,1])` $\Rightarrow$ range `[-1,1]`, init `0`, no `_In` global obs. On `main` (`6983f28`), `FitDiagnostics.cc:226–240` strips `RooUniform` from `prefitConstraints`, leaving `err=0` while other NPs get valid Hesse errors. |
| `1A` | Asymmetric `param` (`-UDown/+UUp`) dimidated Gaussian, sign convention, global-obs toy symmetry | **Resolved** | `ModelTools.py:641–703`: `RooBifurGauss(n, n_In, sigmaL, sigmaR)` with normalization $\sqrt{\pi/2}(\sigma_L+\sigma_R)$. For fixed $n_0$, $n - n_{\text{In}} < 0 \Leftrightarrow n_{\text{In}} > n_0$, **flipping $\sigma_L \leftrightarrow \sigma_R$** during global-observable toy generation! |
| `1A` | `q = min_s(eps_s)` coupling, `shapeN` zero-bin handling, `CropUnderflows(1e-9)` trigger | **Resolved** | **All confirmed:** `ShapeTools.py:915–935` sets `qrange = min(1, min_s(scale_s))` coupling all shape systs on `(ch, proc)`; `FastTemplate_Old.cc:306–310, 355` sets `Log(<=0)=-999` & `LogRatio=0` when bin $\le 0$; `CropUnderflows(1e-9)` triggered in `FastVerticalInterpHistPdf2::setActiveBins`/`syncTotal` and `CMSHistFunc::updateCache`. |
| `1A` | `autoMCStats` `include-signal`, `w_eff` rounding, `<` vs `<=` split, defaults | **Resolved** | `DatacardParser.py:614–615`: defaults `include-signal=0`, `hist-mode=1` (contradicts L612 error msg). `CMSHistErrorPropagator.cc:322, 328, 359`: `std::floor(0.5 + (sum/err)^2)` (`int` overflow bug in `v11.1.0` `CMSHistSum.cc:546`, fixed `69886fe`); **`<=`** triggers per-process mode (`>` merged Gaussian). `include-signal=0` ONLY excludes signal from threshold/`sub_err==0`, NOT from `toterr_` or per-process parameters! |
| `1B` | `SimpleGaussianConstraint` `dynamic_cast<RooGaussian*>` at `CMSHistErrorPropagator.cc:242` & `bb_.gobs` caching | **Resolved** | `SimpleGaussianConstraint` publicly inherits from `RooGaussian` (`interface/SimpleGaussianConstraint.h:6`), so `dynamic_cast` succeeds. However, `bb_.gobs` snapshots `gobs->getVal()` once (`L218, 249`) and goes stale unless `setAnalyticBarlowBeeston(false)` is called first. (NLL/CascadeMinimizer caller trace $\to$ Auditor 3B.) |
| `1B` | `CMSHistErrorPropagator::setData()` empty/weighted bins | **Resolved** | `CMSHistErrorPropagator.cc:506–517`: initializes `data_` to `0.` over `fullsize()`, assigns `data_[idx] = data.weight()` (assumes 1 entry/bin; no bounds check on `idx`). (`CachingNLL` flags $\to$ Auditor 3B.) |
| `1B` | `FastVerticalInterpHistPdf2` vs. `CMSHistFunc` `CropUnderflows(1e-9)` parity & `main` sentry fixes (`960061b`, `8c96306`) | **Resolved** | **Divergent:** `FastVerticalInterpHistPdf2` renormalizes after `CropUnderflows(1e-9)` (and omits it for `shapeN`); `CMSHistFunc::QuadLinear` does **not** renormalize after `CropUnderflows(1e-9)` (and `LogQuadLinear` crops to `1e-9` after `Exp()+Scale()`). Commits `960061b`/`8c96306` add `redirectServersHook()` + `_morphParams.clear()` fixing copy-constructor stale pointers/sentries. |
| `1B` | `FitDiagnostics` `nuisances_prefit_res` (`1b40285`, `6983f28`) for flat, `gmN`, `BifurGauss` | **Resolved** | Verified verbatim from `combine_main/src/FitDiagnostics.cc:215–285` and `test/checkPrefitNuisances.py`: `RooUniform` stripped & frozen (`err=0`); `lnN`, `gmN`, and `BifurGauss` remain in `prefitConstraints` and receive Hesse/Minos uncertainties under forced `"combine"` backend. |
| `1C` | `RooEFTScalingFunction` raw pointers without `//!` and shallow copy | **Resolved** | **Confirmed bug:** `interface/RooEFTScalingFunction.h:25` lacks `//!`, `src/RooEFTScalingFunction.cc:67` shallow-copies `vcomponents_` raw pointers without re-binding to redirected `terms_`. |
| `1C` | `CMSHistFunc` `FAST_VERTICAL_MORPH` vs `external_morph_` & `CMSHistSum::injectExternalMorph` OOB | **Resolved** | `CMSHistFunc.cc:326–329` **does** reset `fast_vertical_ = false` when `external_morph_->hasChanged()` is true (no permanent skip). **Confirmed OOB bug** at `CMSHistSum.cc:772`: `external_morphs_[idx]` uses process index instead of `external_morphs_` position (unfixed on `main`). |
| `1C` | `LHCHCGModels:K1/K2/K3/L1` default `BRU=1` unconstrained nuisances | **Resolved** | **Confirmed structurally:** `LHCHCGModels.py:408, 606, 729, 891` default `BRU=True` $\to$ `SMHiggsBuilder.py:262–304` creates 10 floating `RooRealVar`s (`param_mB/mC/mt/alphaS`, `HiggsDecayWidthTHU_*` in `[-7,7]`) with zero constraints unless the datacard provides `param` lines. |
| `1E` | `RooParametricHist` & `RooParametricShapeBinPdf` `addMorphs`, negative bins, codegen, `xArray[2000]` | **Resolved** | `RooParametricHist`: frozen-$f_0$ multiplicative `1 + (1/parVal)*...` (`NaN` at `parVal==0`), no negative flooring, broken codegen `;\n` + UB `getObs()`. `RooParametricShapeBinPdf`: floors at `0.0`, unchecked `Double_t xArray[2000]` overflow (`RooParametricShapeBinPdf.h:47`, `.cc:95`). |
| `1E` | `InterferenceModel.py` negative yield handling | **Resolved** | `InterferenceModels.py` injects `CMSInterferenceFunc` into `CMSHistFunc`/`CMSHistSum`, both of which clamp each process's bin content to `1e-9` via `CropUnderflows()` **before** summing processes (`CMSHistFunc.cc:612`, `CMSHistSum.cc:366`). (`CachingNLL` negative total yield $\to$ Auditor 3B.) |
| `1E` | `RooMultiPdf` parameter-counting & penalty semantics | **Resolved** | `RooMultiPdfCombine.h:29–33, 49`, `CachingMultiPdf.cc:31–35`: default `cFactor=0.5` (`PVAL`, $+1.0\cdot n_i$ to $2\text{NLL}$), `AIC=1.0`, added in `CachingNLL.cc:710` / `ChannelSumNLL.cc:278`. `n_i` counted once at construction via `getVariables()` (includes observable; ignores later freezes!). |
| `1F` | `CombineCodegenImpl.cxx:269–270` (`RooParametricHist` trailing `;\n` double-emit) | **Resolved** | **Confirmed bug (still unfixed on `main`!):** Emits `code.str()` ending in `";\n"` to both `addToCodeBody` and `addResult`. Also found `numBinsY * numBinsY` (`L144`) + `iCoef * nBinsY` (`CombineMathFuncs.h:77`) bugs in `FastVerticalInterpHistPdf2D2` codegen. |
| `1F` | PR #1238 dropping unused systematics in `v10.6.0` | **Resolved** | Located in `scripts/combineCards.py:424–431` (NOT `ShapeTools.py`!). Runs with `evaluateEdits=False`, so deferred `nuisance edit add` loses pruned all-`"-"` lines and `nuisance edit drop` creates stale `groups` entries crashing `ModelTools.doNuisancesGroups()`. |
| `1F` | `VectorizedCB.cc:19` observable crash & numerical failure (FAQ #7 / #347) | **Resolved** | Throws if `RooCBShape`'s `m` is not in dataset `obs` (`L16–20`); default sorted mode zeros $x > m_0 + 10\sigma$ (`L94, L106`) and breaks on negative $\alpha$ (left-tail hardcoded). |
| `2C` | `ModelTools.py:doSet` on `FractionModel.py` | **Resolved** | `ModelTools.py:124` invokes `RooWorkspace::defineSet(name, vars)` with default `extend=kFALSE`; calling `doSet("POI", "f")` then `doSet("POI", "r")` fails/replaces rather than extending, dropping `"f"` from `ModelConfig::SetParametersOfInterest`. |
| `2C` | `ShapeTools.py` `norm_rename_map` reuse across channels | **Resolved** | **Confirmed bug (`ShapeTools.py:754–768`):** Mutates `<oname>_norm` in place in `self.wsp` on Channel 1, then re-fetches and renames it again on Channel 2, importing two independent copies (`shape*_ch1__norm`, `shape*_ch2__norm`) instead of sharing one correlated parameter! |
| `2C` | `RooPower` `main` `0dd4f49` `expm1` + Clad pullback; `RooDoubleCBFast` vs `RooCrystalBall` | **Resolved** | Verified verbatim: `CombineMathFuncs.h:471–545` (`|c+1|<1e-4` `expm1`, 4th-order Taylor $\phi(u)$ for $|u|<1e-2$, custom Clad pullback); `RooDoubleCBFast` subclasses `RooCrystalBall` on `ROOT >= 6.38.02` with `TClass` v1$\to$v2 migration. |
| `2D` | `CombineCodegenImpl.cxx` `RooParametricHist` with empty morphs | **Resolved** | Safe in `CombineMathFuncs.h:356, 389, 433, 442` (`nMorphs == 0` skips loop even if buffer non-null), **but** `L269–270` trailing `;\n` and `L297` UB `getObs()` are real codegen bugs. |
| `2D` | `FitDiagnostics` `simNuisancePdf` with `constr` depending on POIs & missing `_In` | **Resolved** | `ModelTools.py:633–638, 819–824` puts `<n>_Pdf` into `nuisancePdf` without adding `<n>` to `nuisances` or `<n>_In` to `globalObservables`; `FitDiagnostics.cc` includes `<n>_Pdf` in `prefitConstraints`, leaving POIs floating during the pre-fit nuisance fit! |
| *Others* | `AsymptoticLimits`, `Significance`, `HybridNew`, `GoodnessOfFit`, `CascadeMinimizer`, `FitterAlgoBase`, `MultiDimFit`, `RobustHesse`, `ChannelSumNLL`, `CachingNLL`, `utils.cc`, `diffNuisances.py`, `leeFromUpcrossings.py` | **Deferred to Auditors 3B/3C** | Outside Auditor 3A parser/model-builder/morphing scope. |

---

## 7. Capability-Gap Matrix vs. `combine-fit` `v0.3.2` Baseline

Status definitions relative to `combine_fit_baseline.md` (`v0.3.2`): `Covered` (full functional & mathematical parity), `Partial` (subset implemented or intentional boundary differences), `Missing` (not yet implemented), `Intentionally Divergent` (deliberately stricter/cleaner than Combine's buggy or loose behavior).

| Capability Area | Feature / Directive / Class | `combine-fit` `v0.3.2` Status | Notes vs. Combine `v11.1.0` / `main` |
|---|---|---|---|
| **Datacard Parsing** | `imax`/`jmax`/`kmax`, `bin`/`observation`, `process`/`rate`, `shapes` | `Covered` | Stricter on misplaced systematic lines before `rate` (`Intentionally Divergent` to prevent silent drops). |
| **Datacard Parsing** | `lnN` (sym & asym), `lnU`, `gmN` | `Covered` | Exact `CombineMathFuncs::logKappaForX`, `gmN` $N+1$ & bounds, `lnU` $[-1,1]$. |
| **Datacard Parsing** | `shape`, `shapeN`, `shapeU`, `shape?` | `Covered` | Multi-bin TH1 reading via `hep-root`, `[-4,4]` vs `[-7,7]` ranges. |
| **Datacard Parsing** | `rateParam` (value, range, formula, `*` globs), `extArg`, `flatParam`, `param` (sym & asym), `group` (`=`, `+=`) | `Partial` | `Covered` for parsing/precedence (`param > extArg > rateParam val > formula`); `Intentionally Divergent` on rejecting Combine's silent bugs (duplicate `rateParam` double-scaling, `rateParam` named `r`, malformed `extArg` `[5]`, mixed-type name clashes) and using symmetric toys for asym `param`. External `file.root:ws` import for `rateParam`/`extArg` is `Missing`. |
| **Datacard Parsing** | `gmM`, `trG`, `unif`, `dFD`/`dFD2`, `constr` | `Missing` | Explicitly listed as not yet implemented in `combine_fit_baseline.md:597`. |
| **Datacard Parsing** | `nuisance edit` (`add`, `drop`, `rename`, `changepdf`, `merge`, `split`, `freeze`, `flip`) | `Missing` | Not yet implemented (`combine_fit_baseline.md:597`). |
| **Datacard Parsing** | `discrete` & `RooMultiPdf` discrete profiling | `Missing` | Not yet implemented (`combine_fit_baseline.md:597`). |
| **Datacard Parsing** | `DataFrameWrapper` (`.csv`/`.parquet`/`.json`/`.xlsx`/`.h5` shapes), `--keyword-value`, `[nofloat]` | `Missing` | Only ROOT files via `hep-root` and `$MASS` supported. |
| **Morphing** | Vertical `shape` (P6 smoothstep) & `shapeN` (log P6) + `AsymPow` norm decoupling | `Partial` | Core 1D binned template morphing supported; `Intentionally Divergent` on `CropUnderflows(1e-9)` padding-bin artifacts (0 in `combine-fit`). `hist-mode=2`, 2D/3D morphing (`FastVerticalInterpHistPdf2D2/3D`), and `VerticalInterpPdf` (`quadraticAlgo=0`) are `Missing`. |
| **Morphing** | Horizontal morphing (`CMSHistFunc` `Integral`/`Moment`/`Closest`, `RooMorphingPdf`) | `Missing` | Not implemented. |
| **Morphing** | External / interference morphing (`CMSExternalMorph`, `CMSInterferenceFunc`, `InterferenceModels.py`) | `Missing` | Not implemented. |
| **`autoMCStats`** | Merged BB-lite Gaussian (`bintype=1`) + closed-form analytic profiling | `Covered` | Exact quadratic profiling, `CMSHistErrorPropagator` per-process shift redistribution, `optimizeBounds` matching per method. |
| **`autoMCStats`** | Below-threshold per-process Poisson (`bintype=2`) & Gaussian (`bintype=3`), `include-signal` | `Covered` | Exact threshold logic & Garwood/$\chi^2$ bounds (`combine_fit_baseline.md:595`). |
| **`autoMCStats`** | `--use-histsum` (`CMSHistSum`) / `--X-rtd FAST_VERTICAL_MORPH` | `Intentionally Divergent` | `combine-fit` uses native compiled Rust analytical likelihood + gradients directly; no need for `CMSHistSum` memory/caching workarounds. |
| **Parametric / Workspaces** | Input `RooWorkspace` (`file.root:ws:obj`), `RooAbsPdf`, `RooDataSet` (unbinned), `RooParametricHist`, `RooParametricShapeBinPdf`, `RooPower`, `RooDoubleCBFast`, `RooEFTScalingFunction` | `Missing` | Only `validate` inspects workspace norms via `hep-root`; fitting parametric/workspace models is `Missing`. |
| **Physics Models** | `-P` custom physics models (`MultiSignalModel`, `LHCHCGModels`, `STXSModels`, `EFT`) | `Missing` | Single POI `r >= 0` only (`combine_fit_baseline.md:159`). |
| **Diagnostics / Constraints** | Pre-fit constraint sampling (`lnN`, `gmN`, `lnU`/`shapeU`, `autoMCStats`) | `Covered` | `combine-fit` already avoids Combine `v11.1.0`'s flat-constraint Hesse crash (fixed on Combine `main` in `6983f28`) and avoids the `~2e-5` pre-fit shape shift (`combine_fit_baseline.md:430`). |
