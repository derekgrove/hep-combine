# CMS Combine (`v11.1.0` + `main`): Executive Synthesis & Strategic Brief

> **Target Study Baseline:** CMS Combine **`v11.1.0`** (2026-09-28; `CMSSW_16_0_0` / ROOT `6.36.07`) plus the **`v11.1.0` → `main`** delta (through commit `4d199a0`, Nov 2026), alongside **`CombineHarvester v4.0.0`** (`54fbb7a`) and the 2024–2026 citing literature (`arXiv:2404.06614`).  
> **Comparison Baseline:** `combine-fit` **`v0.3.2`** (validated against Combine `v10.3.1`, Nov 2025; strictly read-only study phase — **no implementation plans or new code designs**).  
> **Audit & Epistemic Standard:** Synthesizes the entire 23-document Knowledge Base ([00_MASTER_INDEX.md](00_MASTER_INDEX.md)), backed by **61 / 61 (100%)** source coverage, **74 / 76** closed verification tickets, and **18 / 18** inter-report errata (`IR-01`–`IR-18`) adjudicated directly against C++/Python source in [audit_report.md](audit_report.md).

---

## Executive Headline

In late 2026, **CMS Combine (`HiggsAnalysis/CombinedLimit`)** remains the universal statistical lingua franca of CMS—powering **~92% of all CMS physics analyses** (`arXiv:2609.19992`, `2609.19761`), adopted by external experiments (`NA64`, `FASER`, `LDMX`, `FCC-ee`), and bundled inside ATLAS's `StatAnalysis` stack for joint LHC combinations (`HIG-25-014`). Yet a verbatim audit of Combine's mathematics, C++/Python internals, official tutorials, `CombineHarvester v4.0.0`, and 408 deduplicated citing works reveals a defining structural paradox:

1. **Compact statistical core, sprawling legacy scaffolding:** Combine's mathematical engine reduces to seven clean statistical primitives—yet operating it requires navigating 15 years of ROOT/`RooFit`/`CMSSW` plumbing, **64** `--X-rtd` runtime defines, method-dependent parameter bounds, unfixed C++/Python bugs, and an incomplete `v10.0.0` migration split with `CombineHarvester`.
2. **Simultaneous scaling, AD, and serialization ceilings in late 2026:** Mega-scale fits (`HIG-21-018`: 26 GB RAM, ~50,000 CPU-h; `SMP-23-002` $m_W$ forced onto `RABBIT`) have outgrown Combine's workspace builder and finite-difference Minuit2 gradients; ROOT/Clad AD (`--nllbackend codegen`) still fails on **all `autoMCStats` cards** (`expectFailure=true`) and carries 4 live codegen bugs plus a silent channel-mask drop under `ChannelSumNLL`; and **HS3 `v0.2` JSON is not merged on `main`**.
3. **Sharp 80/20 demand split:** Across **105 audited capabilities**, `combine-fit v0.3.2` (**21 `Covered`**, **23 `Partial`**, **53 `Missing`**, **8 `Intentionally Divergent`**) already covers the **Tier 1** binned counting/template core (~75–85% of binned workflows, ready for ~35–45% of CMS papers with orders-of-magnitude better speed and guardrails), while **~45–55% of CMS analyses** require at least one of five well-defined **Tier 2** capabilities (negative/unbounded POIs, multi-POI/custom `PhysicsModel`s, parametric/unbinned `RooWorkspace` models, `RooMultiPdf` discrete profiling, and frequentist `HybridNew`/Feldman–Cousins/LEE toys).

---

## 1. What Combine Actually Is: Clean Statistical Core vs. Scaffolding

Separating Combine's mathematical core from its ROOT/physicist implementation clarifies what any next-generation inference engine must faithfully preserve versus what is accidental legacy baggage ([02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md), [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md)).

### 1.1 The Seven-Primitive Mathematical Core

Combine evaluates a single simultaneous factorized likelihood over mutually independent channels $c$, primary observables $\vec{x}_c$, auxiliary ("global") observables $\vec{y}$, parameters of interest (POIs) $\vec{\mu}$, and nuisance parameters (NPs) $\vec{\nu}$:

$$\mathcal{L}(\vec{\mu}, \vec{\nu} \mid \vec{x}, \vec{y}) = \left[\prod_{c=1}^{N_C} \mathcal{L}_c(\vec{\mu}, \vec{\nu} \mid \vec{x}_c)\right] \left[\prod_{k=1}^{N_E} p_k(y_k \mid \nu_k)\right].$$

Seven clean mathematical constructs generate virtually the entire production corpus:

1. **Hybrid Primary Likelihoods:** Binned Poisson templates $\prod_{c,b}\mathrm{Pois}(n_{cb} \mid n_{cb}^{\mathrm{exp}})$ and extended parametric/unbinned PDFs $\mathrm{Pois}(N_c^{\mathrm{obs}} \mid n_{c,\mathrm{tot}}^{\mathrm{exp}})\prod_i \sum_p f_{cp}\,\mathrm{pdf}_{cp}(\vec{x}_i)$, freely combined in one product.
2. **Smooth Normalization & Vertical Morphing:** Symmetric/asymmetric log-normals (`AsymPow`/`ProcessNormalization::logKappaForX`: $C^2$ quintic smoothstep $h(2\nu) = \frac{1}{16}(48\nu^5 - 40\nu^3 + 15\nu)$ on $|\nu| < \frac{1}{2}$), factored additive/log vertical template morphing (`QuadLinear`/`LogQuadLinear`, degree-6 $C^2$ on $|x_s| < q$), unconstrained `rateParam` scalars/formulas (`lnU`/`shapeU`), and `gmN`/`param`/Tikhonov `constr` constraints.
3. **Analytic Barlow–Beeston-Lite (`autoMCStats`):** Above `threshold` ($n_{\mathrm{sub}}^{\mathrm{eff}} > T$), merges per-bin MC statistical uncertainties into a single Gaussian $\beta_j$ profiled out analytically via the exact Citardauq quadratic root (`CMSHistErrorPropagator`), keeping $N_{\mathrm{bins}}$ parameters out of Minuit; for $n_{\mathrm{sub}}^{\mathrm{eff}} \le T$, switches to per-process Poisson (`bintype=2`, 7$\sigma$ Garwood bounds) or additive Gaussian (`bintype=3`).
4. **Explicit Global Observables ($y_k$ vs. $\nu_k$):** Decoupling auxiliary measurements $y_k$ from floating parameters $\nu_k$ enables rigorous frequentist parametric bootstrap toys (`--toysFrequentist`: fluctuate $y_k^{\mathrm{toy}} \sim p_k(\cdot \mid \hat{\hat{\nu}}_k)$) and exact post-fit Asimov datasets ($y_{k,A} = \hat{\hat{\nu}}_k(\mu')$).
5. **Canonical Profile-Likelihood Test Statistics:** Two-sided $t_\mu$, bounded unified Feldman–Cousins $\tilde{t}_\mu / q_{\mathrm{FC}}$, discovery $q_0$ (and signed $q_0^{\mathrm{signed}}$), LHC upper-limit $\tilde{q}_\mu$ (and ATLAS $q_\mu$), plus legacy `LEP`/`TEV` ratios ($q = -2\ln(\mathcal{L}_0/\mathcal{L}_\mu)$, opposite sign to CCGV Eq. 74).
6. **Asymptotic & Toy Inference:** CCGV (`arXiv:1007.1727`) piecewise $\mathrm{CL}_s = p_\mu/(1 - p_b)$ with exact Asimov expected-band crossings $\Delta\mathrm{NLL}_A(\mu_Q) = \frac{1}{2}[\Phi^{-1}(1 - \alpha w_Q) + \Phi^{-1}(Q)]^2$, exact toy-calibrated `HybridNew`, Baker–Cousins `saturated` Goodness-of-Fit (including minimized auxiliary constraints), and Gross–Vitells LEE upcrossings.
7. **Discrete Profiling (`RooMultiPdf`):** Penalized envelope $\widetilde{\mathrm{NLL}} = -\ln\mathcal{L} + \sum_c c_{\mathrm{factor}}^{(c)} K_c(j_c)$ (default `PVAL` $c_{\mathrm{factor}} = 0.5 \Rightarrow +1.0\cdot K_c$ in $2\Delta\mathrm{NLL}$), treating background functional-form choice as a discrete nuisance.

### 1.2 Architecture Contrast: Statistical Core vs. ROOT / Physicist Scaffolding

```mermaid
flowchart LR
    subgraph Core["Clean Statistical Core (Essential Math)"]
        direction TB
        M1["Simultaneous Factorized Likelihood\n(Binned Poisson + Parametric/Unbinned)"]
        M2["Smooth Modifiers & Analytic BB-Lite\n(logKappaForX, P(6) Morph, autoMCStats)"]
        M3["Explicit Global Observables (y_k vs nu_k)\n(Asimov & Frequentist Bootstrap Toys)"]
        M4["Profile LR Test Stats & Discrete Envelope\n(q_0, q_tilde_mu, t_mu, q_FC, sat GoF, MultiPdf)"]
        M1 --> M2 --> M3 --> M4
    end

    subgraph Scaffold["Accumulated ROOT / Physicist Scaffolding (v11.1.0 + main)"]
        direction TB
        S1["Two-Phase ASCII Lexer + Mandatory text2workspace.py\n(Binary RooWorkspace, ulimit -s unlimited, 300-line PyROOT)"]
        S2["CachingSimNLL + 64 --X-rtd Defines + Minuit2 FD\n(Strategy 1 Hesse, tol=0.1, 0.494473 vs 0.5 leak)"]
        S3["Method-Dependent Bounds & Silent Footguns\n(3 FitterAlgoBase vs 9 LimitAlgo, q=min(eps), exit(0))"]
        S4["Fragmented 5-Location Toolchain & Broken CH Seam\n(combineTool.py, test/, CombineHarvester v4, combagent)"]
        S1 --> S2 --> S3 --> S4
    end

    Core -. "entangled inside 15 yrs of C++/RooFit" .-> Scaffold
```

| Architectural Layer | Essential Statistical Semantics | Accidental Scaffolding & Technical Debt in Combine `v11.1.0` |
|---|---|---|
| **Model Authoring** | Declarative channels, yields, systematics, transfer formulas, POI maps | Pre-`rate` misplaced systematics silently dropped; mandatory `text2workspace.py` compiling binary `RooWorkspace`s (`ulimit -s unlimited`, FAQ #16); 260–420 lines of GC-guarded PyROOT for parametric/ABCD models |
| **Likelihood & Gradients** | Exact NLLs, analytic BB-lite, exact derivatives/Hessians | Hand-vectorized `CachingSimNLL` governed by **64** `--X-rtd` defines (16 default ON; 3 phantom including `MINIMIZER_analytic`); finite-difference Minuit2 gradients (~90% of fit time); `CropUnderflows(1e-9)` renormalization divergence across classes; global $q = \min(1, \min_s \varepsilon_s)$ shape-morphing cross-talk |
| **Bounds & Thresholds** | Consistent domains and exact $1\sigma$ / 95% CL crossings | `FitterAlgoBase::optimizeBounds()` unbinds `lnN`/`shape`/`autoMCStats` in **3** methods (`FitDiagnostics`, `MultiDimFit`, `CCC`) while keeping `[-7,7]`/`[-4,4]` in the other **9** (`AsymptoticLimits`, `Significance`, `HybridNew`, `GoF`, etc.); `param` stays bounded everywhere (`IR-14`); `0.494473` (68.0%) vs. `0.5` (68.27%) error-level leak under `--X-rtd MINIMIZER_no_analytic` via `remakeMinimizer()` |
| **Diagnostics & Ecosystem** | Validation, pulls, impacts, scans, physical post-fit shapes | Split across 5 codebases (`combine`, `scripts/`, `test/`, tutorial dirs, external `CombineHarvester v4.0.0`); broken `v10.0.0` dot-paths crashing `--job-mode crab3`; silent `exit(0)` on invalid minimizers, validation errors, and dropped impacts; confirmed bugs in `calculate_pulls.py::compatAsym`, `diffNuisances.py`, `plot1DScan.py`, `RooSplineND` (heap overflow), and `ValidationTools.cc` |

---

## 2. Late-2026 Trajectory: `v10.3.1` → `v11.1.0` → `main`

Because `combine-fit v0.3.2` was validated against **`v10.3.1`** (Nov 2025), the 12-month delta through **`v11.1.0`** (Sept 2026) and **`main`** (Nov 2026, `4d199a0`) defines both concrete **oracle drift** and the exact direction of upstream Combine R&D ([04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) §5, [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) Appendix).

### 2.1 Key Behavioral Changes & Oracle Drift Since `v10.3.1`

| Release / Commit | Subsystem | Concrete Change | Compatibility / Operational Significance |
|---|---|---|---|
| `v10.4.1` (PR `#1137`) | `CachingNLL`, Container | Runs `runAnalyticBarlowBeeston()` *before* PDF/constraint evaluation; adds CVMFS Apptainer (`combine_env.sh`) | Fixes lagging BB-lite eval order (already exact in `combine-fit`); decouples local runs from CMSSW |
| **`v10.5.1` (PR `#1209`)** | **CLI (`--setParameters`)** | **BREAKING:** Out-of-range `--setParameters` now **throws `std::runtime_error`** instead of clamping | **Direct oracle drift:** `combine-fit v0.3.2` still emulates `v10.3.1` clamping (`--expectSignal` & `--singlePoint` still clamp in Combine too!) |
| `v10.5.0–v10.6.1` | Limits, Cards, Packaging | Adds `--pickToy`, `AsymptoticLimits --signalStrengthForExpected`, `combineCards.py` unused-syst pruning (`#1238`) & `--keyword-value`, ROOT 6.36 `removeMin/Max`, **Pixi**, and **`combagent`** | Modernizes packaging (`conda-forge`/`pixi`), adds non-zero-null expected limits, and introduces LLM assistance |
| **`v11.0.0–v11.1.0`** | **Platform, Higgs, PDFs** | Bumps to **`CMSSW_16_0_0` / ROOT `6.36.07`**; **YR5** SM Higgs XS/BR tables (`#1255`); `RooBernsteinFast` inherits `RooBernstein` (`#1250`); `RooDoubleCBFast` tail fix near $n_{1,2} \to 1$ (`#1253`) | Stabilizes parametric signal tails and updates Higgs predictions; `RooBernsteinFast` gains ROOT AD |
| **`main` (`684754e`)** | **`HybridNew`** | **BREAKING:** `--rAbsAcc` default `0.1` → **`0.0`**, OR-logic (`max`) → **AND-logic** (`std::min`) | Cures catastrophic $>100\%$ relative error when $r \ll 1$ (`IR-06`) |
| **`main` (`1b40285`, `6983f28`)** | **`FitDiagnostics`** | Strips `RooUniform` (`lnU`/`shapeU`/`unif`) from pre-fit constraint fit (Issue `#600`); documents `nuisances_prefit_res` | Fixes zeroed pre-fit uncertainties on flat-constraint models |
| **`main` (`34823b7`, `8a183a8`, `ea37fee`)** | **`CMSHistSum`, Shapes** | Adds `CMSHistSumWrapper` (fixes `--use-histsum` crash); fixes `shapeN`+Poisson `finalcache_` & 32-bit `int` $N_{\text{eff}}$ overflow; adds `RooFit::Scaling(false)` | Brings `--use-histsum` (up to 60% RAM / 40% time savings) to `FitDiagnostics` parity; fixes ROOT 6.36 variable-bin double-width corruption |
| **`main` (`cf375fc`, `0dd4f49`, `53243d9`, `7252f69`)** | **AD, GoF, LEE, Docs** | Adds `ChannelSumNLL` + `RooPower` `expm1`/Clad pullback; fixes KS/AD channel matching & AD $+\infty$, `CCC` masks, `leeFromUpcrossings.py` `999 GeV` cap; adds `hstxsmodels.md` & `shapeU` docs | Major correctness wave, though AD/`autoMCStats` and user channel masks remain broken |

### 2.2 Reality Check: ROOT/Clad AD, HS3 `v0.2`, and 2026 Tutorials

- **ROOT/Clad Automatic Differentiation (`--nllbackend codegen`) Is Still Non-Production:** Combine `v11.1.0` registers **6** codegen classes (`AsymPow`, `ProcessNormalization`, `FastVerticalInterpHistPdf2[D2]`, `VerticalInterpPdf`, `RooParametricHist`); `main` adds a **7th** (`RooPower`), plus ROOT inheritance for `RooBernsteinFast` and `RooDoubleCBFast` (ROOT $\ge 6.38.02$). While Clad delivers **5.5×–10×** speedups on large multi-point scans once JIT compilation amortizes (`arXiv:2304.02650`, `2609.19992`), single fits are often *slower* than `CachingSimNLL`; **every `autoMCStats` model (`CMSHistFunc`/`CMSHistSum`/`CMSHistErrorPropagator`) explicitly fails (`expectFailure=true` in `testCreateNLL.cxx:382–385`)**; `RooMultiPdf` fails on ROOT $< 6.38$; **4 confirmed codegen bugs** corrupt 2D morphing (`numBinsY * numBinsY`, `iCoef * nBinsY`) and `RooParametricHist`; and **`ChannelSumNLL` silently drops all user `mask_<ch>` masks even while `Combine.cc:788–797` logs them as active (`IR-02`)**.
- **HS3 `v0.2` (`arXiv:2606.01760`) Is Gaining Momentum Outside Combine — Still Unmerged on `main`:** Funded by ~8 FTE (DFG/DEMOS) with 14+ ATLAS HEPData records, `pyhs3` (PyTensor/JAX), `HS3.jl`, and `spey-hs3`, HS3 is the emerging framework-neutral standard. Yet **Combine `v11.1.0` and `main` have zero native HS3 I/O** (`ShapeTools.py:45–49` parses `.json` only via pandas `DataFrameWrapper`, Ticket `[75]`); the AGC hybrid JSON-shapes prototype (`arXiv:2609.19753`) stays external, and CMS custom classes (`CMSHistSum`, `AsymPow`, `RooMultiPdf`) still lack normative HS3 schemas.
- **2026 Pedagogy & the `combagent` UX X-Ray:** `docs/tutorial2026/standardflow.md` modernized tutorials around CMS's three institutional review gates (**WG/L3/L2 Setup → GoingToPreApproval/Unblinding → ARC/Preapproval**) and earlier `--run blind`/`autoMCStats`, but introduced copy-paste bugs and omitted `ValidateDatacards.py`, `GoodnessOfFit`, and `PostFitShapesFromWorkspace` ([03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) §1). Most tellingly, CMS promoted **`combagent`** (an LLM RAG agent indexing 5 corpora including archived HyperNews + a CERN PaaS sandbox) to a top-level doc tab on `main`—at the exact moment MIT's autonomous HEP agent study (`arXiv:2603.20179`) **explicitly forbade** `RooFit`/`RooStats`/PyROOT in its execution stack (`pyhf`/`zfit`/`pixi`) while retaining Combine strictly as a mathematical validation oracle.

---

## 3. The Real 80/20 Production Landscape (2024–2026 Citation Census)

Merging OpenAlex (`seed_cited_by_count = 457`, `W4394905311`) and INSPIRE-HEP citations to `arXiv:2404.06614` produces **557 raw records** deduplicated to **408 unique works** (collapsing 113 CMS PAS-to-paper pairs + 36 mirrors): **336 (82.4%) CMS-affiliated** (**232 official CMS analyses** across 11 PAGs, **1 ATLAS+CMS joint HH combination `HIG-25-014`**, 95 theses, 8 proceedings) and **72 (17.6%) external** (24 non-CMS experiments/future colliders, 24 software/stats/ML/HS3 papers, 19 pheno/reinterpretation studies, 2 theses, 3 non-HEP) ([literature/02_recent_citing_analyses_census.md](literature/02_recent_citing_analyses_census.md)).

### 3.1 The "Abstract Blindspot" vs. Full-Text Reality

CMS abstracts report physics outputs (rates/couplings 78.5%, upper limits 64.4%, multi-channel 42.9%, ML classifiers 17.2%, EFT 14.2%, unfolding 17.2%) while systematically omitting Combine mechanics (`CLs`: 0.0%, `asymptotic`: 0.0%, `autoMCStats`: 0.0%, `discrete profiling`: 0.4%). Inspecting **25 representative full-text CMS papers** across all PAGs (`EXO` 23.6%, `HIG` 21.0%, `B2G` 14.6%, `SMP` 12.9%, `TOP` 11.2%, `SUS` 8.2%, `BPH` 3.9%) exposes actual usage: **100%** multi-channel profile likelihood, **92%** HEPData archival, **72%** binned templates, **64%** ML discriminants feeding fits, **60%** parametric/unbinned models, **60%** asymptotic limits/scans, **48%** toys (GoF, bias/coverage, LEE, FC, or low-count CLs), **40%** `saturated` GoF, **36%** data-driven CR/TF/`rateParam`, **32%** likelihood unfolding, **32%** EFT/STXS, **28%** `RooMultiPdf` discrete profiling, and **0%** Bayesian or KS/AD GoF.

### 3.2 Four-Tier Demand Profile vs. `combine-fit v0.3.2` Scorecard

Paired with our **105-item capability audit** ([05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md): **21 `Covered`**, **23 `Partial`**, **53 `Missing`**, **8 `Intentionally Divergent`**):

| Demand Tier | Empirical 2024–2026 Production Scope & Flagship Anchors | `combine-fit v0.3.2` Coverage Posture |
|---|---|---|
| **Tier 1 — Universal Core** (~75–100% of analyses) | Binned Poisson (`TH1`), `lnN`/`lnU`/`gmN`/`shape*`/`param`/`extArg`/`rateParam`, analytic BB-lite `autoMCStats`, `AsymptoticLimits` (95%/90% CLs), `Significance`, `FitDiagnostics`, 1D `MultiDimFit`, pulls/impacts, `GoodnessOfFit --algo saturated` + frequentist toys, per-bin $Z_N$, `ValidateDatacards`. *Anchors:* `SUS-23-003` (2,443 bins, 392 cats, 212 `rateParam`s), `TOP-24-007`, `EXO-24-033`, `HIN-24-021`, `NA64`. | **~80%+ of core primitives `Covered`/`Partial`/`Intentionally Divergent`** — ready today for **~35–45% of CMS papers** + external counting/shape searches. Remaining Tier 1 gaps are operational seams (`G1.01`–`G1.12`): `group`/`rgx{}`/`allConstrainedNuisances` freezing, snapshots, `prop_bin*` CLI naming, `combineCards`/`nuisance edit`, physical-binning `PostFitShapesFromWorkspace`, and `RooFitResult` / `overall_total_covar`. |
| **Tier 2 — Major PAG Workflows** (**~45–55%** of CMS papers need $\ge 1$) | Five distinct pillars: **(1)** negative/unbounded POIs (`--rMin < 0`, `--uncapped`, ~25–35%); **(2)** multi-POI + custom `PhysicsModel`s + 2D contours (STXS 97 POIs, HH interference, quadratic SMEFT, unregularized unfolding, ~25–35%); **(3)** parametric & unbinned `RooWorkspace` models (~30–40%); **(4)** `RooMultiPdf` discrete profiling (~15–25%); **(5)** frequentist toys (`HybridNew` CLs, FC, LEE, bias/coverage — 48% of deep-read papers!). *Anchors:* `HIG-21-018`, `HIG-21-019`, `HIG-24-007`, `HIG-24-014`, `SMP-24-003`, `EXO-24-016`, `B2G-25-003`, `FASER`. | **Entirely `Missing`** (`G2.01`–`G2.09`). Structurally splits into **binned-native Tier 2** (negative POIs, multi-POI/nonlinear scaling, `HybridNew`/FC/LEE toys, `--channel-masks`) vs. **analytic/workspace Tier 2** (parametric PDFs, unbinned `RooDataSet`, `RooMultiPdf`). |
| **Tier 3 — Frontier & HL-LHC Scaling** (~1–10%, rapidly growing) | Tikhonov regularized unfolding (`constr`, `SMP-24-012`), HS3 `v0.2` JSON & composite `SLv1`/`SLv2` (`overall_total_M3`, `SMP-24-003`, `Spey`), global-observable orthogonal impacts & masked-channel propagation (`RABBIT`), mega-scale ($N_{\text{bins}}, N_{\text{syst}} \gtrsim 10^3$–$10^5$, `SMP-23-002` $m_W$), ML/SBI (`SANNT`, `GOLLUM`, `SymbolFit`). | **`Missing` / `Partial`** (`G3.01`–`G3.07`) — and **Combine `v11.1.0`/`main` itself hits hard architectural ceilings here**. |
| **Tier 4 — Legacy / Rare** (<1–2%) | Bayesian inference (`0/25` deep-read papers), `GoodnessOfFit` `KS`/`AD` (`0/25`), exotic PDFs (`gmM`/`trG`/`unif`/`dFD`), `ChannelCompatibilityCheck`, standalone `FeldmanCousins`, `DataFrameWrapper`, legacy `BinByBinFactory`/CRAB3. | **`Missing`** (`G4.01`–`G4.05`); minimal real-world urgency. |

### 3.3 Quantitative Reality Check: Empirical Benchmarks & Production Breakdowns

| Production / Benchmark Anchor | Measured Scale or Numerical Phenomenon | Strategic Lesson |
|---|---|---|
| `CMS-HIG-21-018` (`2602.18611`) | 1,951 categories, $>10^4$ params, $\le 97$ POIs: **26 GB RAM** for `text2workspace.py`, **~50,000 CPU-h** (~2 weeks batch) | RooFit object graphs + finite-difference Minuit2 collapse on LHC mega-combinations |
| `CMS-SMP-23-002` / `RABBIT` (`2608.26376`) | $1{,}000$ bins / $1{,}024$ NPs: Combine & `pyhf` **>10 min timeout**, `RABBIT` **<10 s**; $10^4$ bins / $4{,}096$ NPs: `RABBIT` **<1 min** | Matrix-free AD + Krylov HVPs beat both Combine FD and explicit-BB `pyhf` by $>100\times$ |
| `combine-fit v0.3.2` (`baseline`) | 456-bin datacard with `autoMCStats` fits in **$<1\text{ s}$** (zero ROOT, zero JIT); crossings solved to `1e-6` | Exact analytic gradients/Hessians + analytic BB-lite eliminate startup and JIT penalties |
| `CMS-B2G-25-003` (`2601.12583`) | High-mass tails ($>4\text{ TeV}$): `AsymptoticLimits` overestimates exclusion sensitivity by **~15%** vs. toys | Low-count frequentist toys (`HybridNew`) remain strictly mandatory in search tails |
| `CMS-SMP-24-003` (`2504.02958`) | 10,000-toy audit of quadratic SMEFT: **29 / 55 WCs** deviate from exact Wilks coverage; `TOP-23-009` hit secondary local minima | Nonlinear POI models demand both multi-start minimization and toy coverage validation |
| `Spey` (`2307.06996`) & `FNF` (`2602.13184`) | Lossy `SLv1`/`SLv2` shift `SUS-20-004` contours by **40–80 GeV**; factorized $\pm 1\sigma$ morphing drops 68% coverage to **42%** under $\pm 0.5\sigma$ correlated pulls | Full declarative likelihoods (HS3) beat lossy covariance proxies; non-factorized systematics are an emerging HL-LHC frontier |

---

## 4. Where a Next-Generation Tool Can Decisively Beat Combine (While Staying Familiar)

Grounded in Combine's 10 severity-ranked UX pain points, 18 FAQs, and peer tools (`RABBIT`, `pyhf`/`cabinetry`, `evermore`/`everwillow`, `TRExFitter`, `zfit`, `Spey`), seven structural advantages allow a modern tool like `combine-fit` to decisively surpass Combine while remaining immediately intuitive to CMS analysts ([03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) §§3–4, [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) §4):

### 4.1 Competitive Positioning Snapshot (Late 2026 Ecosystem)

| Tool / Stack | Primary Strength | Core Limitation vs. Full CMS Production |
|---|---|---|
| **CMS Combine (`v11.1.0`+`main`)** | Universal CMS standard (~92%), unmatched breadth (`RooMultiPdf`, `-P`, `HybridNew`, analytic BB-lite) | Heavy ROOT/CMSSW stack, slow FD Minuit2 (>10 min at 1k bins/NPs), `codegen` broken on `autoMCStats`, no HS3 |
| **`RABBIT`** (`2608.26376`) | TF2 AD + Krylov HVPs (<1 min at 10k bins / 4k NPs); orthogonal global-observable impacts; masked unfolding | Binned-only; heavy TF2 runtime; no `RooMultiPdf`, no `HybridNew`, no native Combine datacard reader |
| **`pyhf` + `cabinetry`** | Trivial `pip install`, pure JSON/YAML, HS3-aligned, `Spey` ecosystem, favored by AI agents (`2603.20179`) | Binned HistFactory only; no analytic BB-lite (times out $\ge 10^3$ bins); no `RooMultiPdf` or formula `rateParam` |
| **`evermore` + `everwillow`** | Pure-JAX AD with CMS modifier parity; `jax.vmap` over hundreds of toys/scans; ML-differentiable | Code-first Python API (no datacard/CLI drop-in); binned-only; XLA JIT latency; no discrete profiling |
| **`TRExFitter` / `QuickFit`** | Turnkey single-config ATLAS UX (pruning/smoothing/plots) and large unbinned Higgs combinations | Fragmented across ~10 ATLAS tools; heavy ROOT/`StatAnalysis` footprint |
| **`zfit` (+ `hepstats`)** | Cleanest Pythonic unbinned/analytic PDF builder (moving TF2 → JAX in `v2`); native HS3 I/O | Binned multi-channel CMS template scaling lags `RABBIT`/`evermore`/`combine-fit`; no datacard parity |
| **`combine-fit v0.3.2`** | Single Rust binary, zero ROOT/JIT, `<1 s` on 456 bins, analytic grad/Hessian + BB-lite, 3-layer `validate`/`lint`, `--starts N`, native plots | Single POI `r >= 0` binned `TH1`/counting core only; Tier 2/3 capabilities (`RooWorkspace`, `RooMultiPdf`, `HybridNew`, multi-POI, HS3) not yet built |

### 4.2 Seven High-Leverage Structural Advantages

1. **Collapse Multi-Stage Ceremonies & Delete the `text2workspace` Wall:** ~70% of `combineTool.py` exists to work around slow workspace compilation, single-card execution, and single-threaded C++. Direct datacard ingestion + in-process parallelism (`rayon`) collapses 4-step `Impacts`, 2-step snapshot breakdowns, 4-step GoF, and mass-grid sweeps into single atomic commands—eliminating hundreds of loose `.root` files, `-m 0` vs. `120` filename drift, `ulimit -s unlimited` crashes, and the broken `Combine`/`CombineHarvester` split.
2. **Pair Exact Analytic Derivatives With Analytic Barlow–Beeston-Lite (Zero JIT Tax):** Every current peer forces a painful trade-off: slow finite-difference Minuit2 (`Combine`), slow JIT + broken `autoMCStats` (`Combine codegen`), exploding explicit bin NPs (`pyhf`), or multi-GB Python/TF2/XLA stacks (`RABBIT`/`evermore`). Native analytic gradients/Hessians with closed-form BB-lite deliver sub-second fits and zero dependency weight.
3. **Replace Silent Footguns and Cryptic Status Codes with Fail-Fast Diagnostics:** Combine exits `0` on invalid minimizers, `ValidateDatacards.py` errors, and silently dropped impact NPs; silently ignores misplaced pre-`rate` systematics, `gmN` in `CombineHarvester`, and user `mask_<ch>` in `ChannelSumNLL`; and prints opaque Minuit2 integer codes. All-at-once line/column validation, static numerical linting (same-sided `lnN`, empty-bin BB pinning), Hessian weakest-eigendirection reporting, and built-in multi-start global-minimum checks (`--starts N`, detecting the `autoMCStats` dynamic-error second minimum) directly cure the operational friction that forced CMS to deploy `combagent`.
4. **Make Blinding Unforgeable and Statistical Numerics Consistent:** Default `AsymptoticLimits` and `HybridNew` silently fit real data before computing expected limits (FAQ #3, #11); default `tol=0.1` drifts $\hat{r}$ by $\sim 5\times 10^{-4}$ and causes up to **46%** low-CL stopping error; and `--robustFit 1` / `MINIMIZER_no_analytic` split intervals between `0.494473` (68.0%) and `0.5` (68.27%). Making blinding explicit, unifying thresholds across methods, and isolating legacy quirks strictly behind an explicit compatibility mode (`combine-fit combine`) prevents invisible drift.
5. **Replace Imperative PyROOT Boilerplate with Declarative Specifications:** Physicists currently write 260–420 lines of fragile PyROOT (`getattr(w, "import")`, `RecycleConflictNodes()`, GC-guard lists, `@0/@1` strings, magic `{pdf}_norm` names) for basic parametric or ABCD models. Declarative model descriptions (as in `cabinetry`, `evermore`, and `HS3`) remove accidental ROOT complexity entirely.
6. **Ship Truthful, Self-Contained Visuals & Orthogonal Uncertainty Breakdowns:** Combine's plotting scripts silently clip pulls at `[-2.9, 2.9]` (`plotImpacts.py`), print scan edges as $1\sigma$ intervals when $2\Delta\mathrm{NLL} < 1$ (`plot1DScan.py`), carry live `TGraphAsymmErrors` OOB and `compatAsym` algebra bugs, and omit Schur-complement conditioning in `PostFitShapesFromWorkspace --freeze`. Native ROOT-free vector plots, physical bin edges, exact Poisson$\otimes$Gaussian $Z_N$ z-scores, correlated post-fit draws, and quadrature-additive global-observable impacts (`EPJC 84 (2024) 593`) deliver reviewer-ready truth out of the box.
7. **Honor CMS Muscle Memory *and* AI-Agent Ergonomics:** Preserving CMS CLI conventions (`-M`, `-m`, `-n`, `-t -1`, `--run blind`, `--freezeParameters`) and interchange schemas (`impacts.json`, `validation.json`, `limits.json`, `gof.json`, `higgsCombine*.root`, `fitDiagnostics*.root`) makes adoption effortless, while lightweight zero-ROOT packaging and structured JSON outputs answer the exact friction that caused MIT's autonomous HEP agents (`arXiv:2603.20179`) to ban `RooFit`/PyROOT.

---

## 5. The Six Hardest Technical Frontiers

Beyond the Tier 1 binned core, six genuinely demanding technical frontiers define the boundary between a fast counting/shape engine and a full-spectrum CMS statistical platform ([05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) Dimension 6):

| Frontier | Gap IDs & Census Share | Analytical Complexity | Combine `v11.1.0`/`main` Status |
|---|---|---|---|
| **1. Parametric / Unbinned Models & `RooMultiPdf`** | `G2.04`–`G2.06` (**30–40%** CMS; 15/25 deep-read) | **High → Very High** | Mature on `CachingSimNLL`; `RooMultiPdf` fails AD for ROOT `< 6.38`; 260–420 line PyROOT tax |
| **2. Frequentist Toy Inference (`HybridNew`, FC, LEE)** | `G2.07` (**20–48%** across tasks; 12/25 deep-read) | **High** | Mature but single-threaded; `main` `684754e` fixes `v11.1.0` OR-stopping bug; `HybridNewGrid` race bugs |
| **3. Multi-POI, Negative Domains & Nonlinear `PhysicsModel`s** | `G2.01`–`G2.03`, `G3.01` (**25–35%** CMS) | **Medium → High** | Extensive Python library (STXS, $\kappa$, SMEFT, `CMSInterferenceFunc`), prone to flat/multi-modal fits |
| **4. Mega-Scale HL-LHC Optimization ($10^3$–$10^5$ Bins/NPs)** | `G3.04` (HL-LHC frontier: `SMP-23-002`, `HIG-21-018`) | **High → Very High** | **Hits hard ceiling** (>10 min timeout at 1k bins/NPs; `autoMCStats` AD is `ExpectFail`) |
| **5. HS3 `v0.2` Interoperability & Reinterpretation** | `G3.02`–`G3.03` (Rapidly growing; 14+ ATLAS HEPData) | **Medium → High** | **Not merged on `main`**; `SLv2` helper scripts broken in Python 3 (`overall_total_M3` undocumented) |
| **6. Compatibility Parity vs. Clean-Slate Ergonomics** | `G1.01`–`G1.12` (Tier 1 operational seams) | **Low → High** | Moving target (`v10.3.1` → `v11.1.0` → `main` PR `#1209`, `CMSHistSumWrapper`, `RooFitResult` lock-in) |

### Why Each Frontier Is Technically Hard

- **Parametric / Unbinned & `RooMultiPdf` Bifurcation:** Implementing differentiable analytic PDFs (DCB, Voigtian, Bernstein, PowerLaw, Dijet, exact per-bin integrals, SIMD event-level unbinned EML) and mixed discrete-continuous envelope optimization (`RooMultiPdf` with construction-time parameter-count penalties and inactive-branch freezing) is a *High*-complexity statistical task—whereas deserializing arbitrary binary ROOT `RooWorkspace` C++ graphs with custom compiled classes and versioned `TStreamerInfo` streamers is a *Very High*-complexity ecosystem cliff that even ROOT's own HS3 exporter struggles to round-trip cleanly.
- **Frequentist Toy Throughput & Subtlety:** Toys are non-negotiable wherever asymptotics fail (~15% high-mass bias in `B2G-25-003`, 29/55 quadratic SMEFT WCs in `SMP-24-003`, $\Gamma_H \ge 0$ in `HIG-21-019`, zero-event `FASER`). Correctness demands all 6 test statistics (watching `LEP`/`TEV` sign inversions and `HypoTestResult`'s factor-of-2 convention), frequentist global-observable sampling with replay snapshots, adaptive root-finding with `main`'s AND-convergence, 1D/2D grid merging, and Gross–Vitells upcrossings—plus massive parallel throughput.
- **Multi-POI, Negative Domains & Nonlinear Yield DAGs:** Moving from scalar `r >= 0` to unbounded $\vec{\mu} \in \mathbb{R}^K$ requires safe negative-yield boundary handling, differentiable expression/matrix DAGs (quadratic interference $\vec{a}^\top M_b \vec{a}$ with signed intermediate coefficients whose bin sum stays positive, rational SMEFT $S_P S_D / S_{\mathrm{tot}}$, YR5 splines, Tikhonov `constr` unfolding penalties), 2D contour tracing, and multi-start search over multi-modal landscapes (`TOP-23-009`).
- **Breaking the $\mathcal{O}(N^3)$ Mega-Scale Ceiling:** Above $N_{\mathrm{param}} \sim 2{,}000$–$5{,}000$, both Combine's finite-difference Minuit2 and dense $\mathcal{O}(N^3)$ Newton/Hessian inversions (like `combine-fit`'s current dense `nalgebra` Hessian) hit a memory and compute wall; matching `RABBIT` (<1 min at $10^4$ bins / $4{,}096$ NPs) requires sparse/block Hessians or matrix-free Krylov Hessian-Vector Products (HVPs).
- **HS3 `v0.2` Schema Convergence:** Bridging CMS datacards losslessly into HS3 `v0.2` JSON (`histfactory_dist` + DAG) and `Spey`/`SLv2` (`overall_total_M3`) cures CMS's binary software lock-in and avoids 40–80 GeV simplified-covariance distortions—yet upstream HS3 schemas for CMS-specific `AsymPow`, analytic `autoMCStats`, and `RooMultiPdf` are still maturing.
- **Tier 1 Oracle & Binary-Artifact Boundaries:** Tracking Combine's evolving CLI/error rules (`v10.3.1` → `v11.1.0` → `main` PR `#1209`, `nuisance edit`, `combineCards.py`) is mostly localized, whereas reproducing binary ROOT-internal objects (`RooFitResult`, `RooArgSet` norms, `RooWorkspace` snapshots, `ProcessID0`) without `libRooFit` entails intricate ROOT streamer emulation.

> [!WARNING]
> **Six High-Impact Official Combine Traps Verified Directly in Source Code ([audit_report.md](audit_report.md), [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md)):**
> 1. **`--rule CLsplusb` crashes (`IR-06`):** Still recommended in `docs/part3/commonstatsmethods.md` (even on `main`), yet throws `std::invalid_argument` in both `AsymptoticLimits` and `HybridNew` (real flag: `--rule Pmu`).
> 2. **Phantom `--X-rtd MINIMIZER_analytic`:** Zero occurrences in `v11.1.0` or `main` C++—analytic BB is ON by default, disabled via `MINIMIZER_no_analytic` (which also silently shifts Minos/Hesse `UP` from `0.5` to `0.494473`!).
> 3. **Silent channel-mask drop on `main` (`IR-02`):** `ChannelSumNLL` (`cf375fc`) never reads user `mask_<ch>` under `--nllbackend cpu|codegen`, even while `Combine.cc:788–797` logs the masks as active.
> 4. **Broken official diagnostic formulas:** `calculate_pulls.py::compatAsym` has 4 simultaneous algebra bugs; `diffNuisances.py:409` multiplies approximate impacts by an extra $\hat{\sigma}_\theta$ and `L288` drops negative lower MINOS errors; `plot1DScan.py` silently prints scan bounds as $1\sigma$ intervals when $2\Delta\mathrm{NLL} < 1$.
> 5. **Published paper/doc formula errata:** `arXiv:2404.06614v2` Eq. (20) omits $\frac{1}{2}$ in Gaussian exponents and Eq. (40) omits $\sqrt{\cdot}$ on $H^{-1}_{kk}$; `regularisation.md:124` and `arXiv:2404.06614v2` L1559 write `@0-2*@2+@1` instead of `@0-2*@1+@2`; `CombineLikelihoodEqns.png` has 3 typos in `logKappaForX`.
> 6. **Silent C++/ecosystem corruption traps:** `RooSplineND.cc:24` allocates `new float(ndim_)` (heap overflow for $N \ge 2$); `RooParametricShapeBinPdf` overflows `xArray[2000]`; `CombineHarvester::ParseDatacard` silently drops every `gmN` line; and a single parametric channel disables all shape checks globally in `ValidateDatacards.py`.

---

## 6. What This Study Deliberately Does NOT Decide

This study is strictly a **read-only factual and analytical baseline**—no `combine-fit` code was modified and no implementation design was selected. Five pivotal strategic decisions are deliberately reserved for our next collaborative planning session:

1. **Tier Sequencing:** Whether to first polish remaining **Tier 1** operational seams (`group`/`rgx{}`/`allConstrainedNuisances` freezing, snapshots, `prop_bin*` CLI naming, `nuisance edit`, `combineCards`, physical-binning shape export) before building **Tier 2** binned pillars (negative `r`, multi-POI/nonlinear scaling, `HybridNew` toys, `--channel-masks`), or target specific physics-group workflows immediately.
2. **Binary `RooWorkspace` vs. Declarative Frontends:** Whether a next-generation engine should ever invest in deserializing arbitrary binary ROOT `RooWorkspace` C++ object graphs, or instead champion **declarative parametric/unbinned/discrete-profiling specifications** (native syntax and/or **HS3 `v0.2` JSON**) alongside `TH1` datacards.
3. **Compatibility Oracle Policy (`v10.3.1` vs. `v11.1.0` vs. `main`):** Whether `combine-fit combine` should track `v11.1.0`/`main` behavioral changes (e.g., PR `#1209` out-of-range `--setParameters` throws and `main`'s `HybridNew` AND-convergence), and where to draw the line on ROOT-internal binary objects (`RooFitResult`, `RooArgSet` norms, `RooWorkspace` snapshots).
4. **Solver & Differentiation Scaling Strategy:** Whether to pursue matrix-free Krylov HVPs / sparse Hessians (to compete directly with `RABBIT` at $10^4$ bins / $4{,}096$ NPs), reverse-mode or symbolic AD for general user-defined `PhysicsModel` DAGs and analytic PDFs, or GPU/SIMD toy parallelism.
5. **Product Boundary in the HEP Ecosystem:** Whether to stay laser-focused as a fast, zero-ROOT inference/validation/diagnostics engine, or expand into datacard combination/editing (`combineCards`/`nuisance edit`), `Spey` reinterpretation backends, or HS3 `v0.2` serialization bridges.

---

*Continue directly to: [00_MASTER_INDEX.md](00_MASTER_INDEX.md) (full Knowledge Base map & quick-lookup guide) · [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (all exact formulas & caveats) · [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (6 end-to-end CMS workflows & UX principles) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (64 `--X-rtd` defines, 22+ core bugs & 18 FAQs) · [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (105-capability gap scorecard) · [audit_report.md](audit_report.md) (Stage 5A errata & 76-ticket ledger).*
