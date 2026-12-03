# CMS Combine Knowledge Base (`v11.1.0` + `main`) — Master Index

> **Study Scope:** Complete, source-verified technical knowledge base for **CMS Combine `v11.1.0`** (2026-09-28; `CMSSW_16_0_0` / ROOT `6.36.07`) plus the **`v11.1.0` → `main`** delta (through commit `4d199a0`, Nov 2026), **`CombineHarvester v4.0.0`** (`54fbb7a`), the foundational statistics literature, and the 2024–2026 production citation corpus (`arXiv:2404.06614`).  
> **Comparison Baseline:** `combine-fit` **`v0.3.2`** (validated against Combine `v10.3.1`, Nov 2025; strictly read-only Study phase).  
> **Knowledge Base Footprint:** **23 Markdown documents** across 5 layers (~2.0 MB total, >11,000 lines), backed by **61 / 61 (100%)** manifest/cache source coverage, **74 / 76** closed verification tickets, and **18 / 18** inter-report errata adjudicated against C++/Python source code in [audit_report.md](audit_report.md).

> [!IMPORTANT]
> **Epistemic Hierarchy — Read Top-Down:**
> 1. **Start with the Top-Level Synthesis Compendia ([01](01_EXECUTIVE_SYNTHESIS.md)–[05](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md)).** Every formula, CLI default, `--X-rtd` define, codegen class list, and `combine-fit v0.3.2` status in `01`–`05` already enforces all **18 Stage 5A mandatory errata (`IR-01`–`IR-18`)** verified directly against C++/Python source.
> 2. **Drill into the Phase 1–4 Deep-Dive Reports** (`modules/`, `tutorials/`, `audits/`, `literature/`) for verbatim documentation walkthroughs, C++/Python line-level internals, tutorial scripts, and 23 full-text CMS paper case studies. Where a Phase 1–4 report carries a localized erratum flagged in the tables below, [audit_report.md](audit_report.md) (§2.1) and `01`–`05` are authoritative.

---

## Knowledge Base Architecture

```mermaid
flowchart TD
    subgraph P14["Evidence Gathering & Verification (Phases 1–4: 16 Reports)"]
        direction LR
        M["Phase 1: Docs Modules\nmodules/01–06 (6 files)"]
        T["Phase 2: Tutorials\ntutorials/01–04 (4 files)"]
        A["Phase 3: C++/Py Audits\naudits/01–03 (3 files)"]
        L["Phase 4: Literature & Census\nliterature/01–03 (3 files)"]
    end

    AUDIT["Stage 5A: Completeness & Consistency Audit\naudit_report.md\n(61/61 sources · 18 errata · 76 tickets)"]

    subgraph P5B["Stage 5B: Top-Level Master Synthesis Compendia (6 Entry Docs)"]
        direction LR
        S0["00_MASTER_INDEX.md\n(This Map)"]
        S1["01_EXECUTIVE_SYNTHESIS.md\n(Strategic Brief)"]
        S2["02_STATISTICAL_REFERENCE.md\n(Exact Math & Caveats)"]
        S3["03_UX_AND_WORKFLOW_ATLAS.md\n(Workflows & UX)"]
        S4["04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md\n(64 RTDs, Bugs & FAQs)"]
        S5["05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md\n(105-Item Gap Matrix)"]
    end

    M & T & A & L --> AUDIT
    AUDIT --> S0 & S1 & S2 & S3 & S4 & S5
```

---

## 1. Complete Document Catalog (All 23 Verified Files)

### 1.1 Top-Level Synthesis Compendia & Stage 5A Audit (7 Files)

| File | Size | Lines | Role & Concise Topic Summary |
|---|---:|---:|---|
| [00_MASTER_INDEX.md](00_MASTER_INDEX.md) | — | — | **Navigable Knowledge Base Map (this file):** Complete file catalog, epistemic hierarchy, "Start Here by Question" quick-lookup guide, and study quality ledger. |
| [01_EXECUTIVE_SYNTHESIS.md](01_EXECUTIVE_SYNTHESIS.md) | 37.9 KB (`37,938 B`) | 203 | **Strategic Executive Brief:** Clean statistical core vs. ROOT/physicist scaffolding; `v10.3.1 → v11.1.0 → main` trajectory (AD, HS3, 2026 tutorials, `combagent`); 80/20 production census; 7 UX differentiators vs. peers; 6 hardest technical frontiers; explicit scope boundaries deferred to planning. |
| [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) | 142.1 KB (`142,112 B`) | 871 | **Authoritative Mathematical Reference:** Separates textbook/paper definitions from exact `v11.1.0`/`main` code caveats across unified likelihood factorization, constant offsets, complete constraint/bounds catalog, `AsymPow`/`logKappaForX`, vertical & horizontal morphing, `RooSplineND`, analytic `autoMCStats`, `RooParametricHist`, all 9 test statistics, asymptotics/CCGV/$\mathrm{CL}_s$, `HybridNew`/FC, Bayesian/MCMC, minimization/`0.494473` vs `0.5`, LEE, `RooMultiPdf`, GoF (`saturated`/`KS`/`AD`), `CCC`, Tikhonov unfolding, `SLv1`/`SLv2`, and official errata. |
| [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) | 99.7 KB (`99,674 B`) | 428 | **End-to-End Workflows & Physicist UX Atlas:** All 6 canonical CMS production workflows (counting/template search, multi-POI/STXS/SMEFT, parametric + `RooMultiPdf` bump-hunt, likelihood unfolding, data-driven ABCD/CR-to-SR, mega-combinations); 2026 `standardflow.md` vs. legacy habits; vocabulary & CLI/file-schema muscle memory (`higgsCombine*.root`, `fitDiagnostics*.root`, `PostFitShapesFromWorkspace`, `impacts.json`, `validation.json`); 10 severity-ranked pain-point families (incl. `combagent`); 10 analytical UX principles. |
| [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) | 117.2 KB (`117,237 B`) | 620 | **Definitive Quirks, Bugs & `--X-rtd` Field Guide:** Three-way taxonomy separating **Category A** compatibility-critical quirks (9 areas), **Category B** pure C++/Python/ecosystem bugs (22 core bugs + parser/`CombineHarvester`/plotting defects + doc-vs-code lies), and **Category C** architectural/AD/scaling bottlenecks; **Master 64-entry `--X-rtd` Runtime Define Table** (56 active `v11.1.0`, 57 `main`, 4 dead, 3 phantom); `v7 → v10.3.1 → v11.1.0 → main` oracle drift ledger; all **18 official Combine FAQs** mapped to root causes. |
| [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) | 125.1 KB (`125,083 B`) | 352 | **105-Item Capability & Gap Scorecard:** Exhaustive matrix comparing Combine `v11.1.0` (+ `main`) & `CombineHarvester v4.0.0` against `combine-fit v0.3.2` (`21 Covered`, `23 Partial`, `53 Missing`, `8 Intentionally Divergent`) across 5 technical dimensions plus **Dimension 6** ranking all 76 `Partial`/`Missing` items (`G1.01`–`G4.05`) by 2024–2026 CMS demand tier and analytical technical complexity. |
| [audit_report.md](audit_report.md) | 84.9 KB (`84,899 B`) | 290 | **Stage 5A Completeness & Consistency Audit:** Mechanical coverage verification (**60/61** in Phases 1–4 + verbatim remediation of `docs/overrides/main.html` → **61/61**); authoritative adjudication of all **18 inter-report contradictions (`IR-01`–`IR-18`)**, **26 official Combine discrepancies**, and **14 newly confirmed C++/Python bugs**; closure ledger for all **76 verification tickets**; mathematical sanity audit (`M1`–`M10`); residual external/runtime gaps. |

---

### 1.2 Phase 1 — Official Documentation Deep-Dive Modules (`modules/`, 6 Files)

| File | Size | Lines | Primary Combine Docs Covered & Core Topics | Stage 5A Audit Notes |
|---|---:|---:|---|---|
| [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) | 88.2 KB (`88,190 B`) | 546 | `docs/what_combine_does/*` (`introduction`, `model_and_likelihood`, `fitting_concepts`, `statistical_tests`), `CombineLikelihoodEqns.pptx`: Simultaneous likelihood factorization, constraint PDFs, morphing theory, test statistics, Wilks/CCGV asymptotics, Asimov, $\mathrm{CL}_s$, LEE, Bayesian foundations. | `IR-06` (`--rule Pmu`, not `CLsplusb`). |
| [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md) | 104.0 KB (`103,982 B`) | 671 | `docs/part2/settinguptheanalysis.md` (+ `main` `shapeU`), `bin-wise-stats.md`, `runcard.py`, `part3/validation.md`, `part6/in_browser_tools.md`, `view_datacard.html`, `view_cov_json.html`: Two-phase datacard grammar, all systematic directives, `nuisance edit`, `autoMCStats` BB-lite, `combineCards.py`, `ValidateDatacards.py` (11 checks), browser viewers. | `IR-02` (`ChannelSumNLL` does not read user `mask_<ch>`). |
| [modules/03_physics_models_and_workspaces.md](modules/03_physics_models_and_workspaces.md) | 84.8 KB (`84,769 B`) | 523 | `docs/part2/physicsmodels.md`, `higgscouplings.md`, `bsm-higgs-models.md`, `main` `hstxsmodels.md`: `text2workspace.py`, `PhysicsModel` plugin lifecycle, `multiSignalModel`, `HiggsJPC`, `HiggsWidth`, `InterferenceModels`, `LHCHCGModels` (`K1`–`L2`, YR5), `STXStoEFTModel` / `STXStoSMEFTModel` (`RooEFTScalingFunction`), 2HDM/BSM models. | `IR-01` (`CMSHistFunc` `hasChanged()` resets `fast_vertical_`); `IR-02`. |
| [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) | 83.7 KB (`83,659 B`) | 525 | `docs/part3/runningthetool.md`, `commonstatsmethods.md` (+ `main` `HybridNew` diff), `debugging.md`: All 12 registered `-M` methods, Boost 2-pass CLI parser, `Combine.cc` option precedence, `CascadeMinimizer`, `FitterAlgoBase`, `--X-rtd` catalog, `limit` TTree & `fitDiagnostics` schemas, debugging with `FastScan`. | Clean (authoritative on `IR-03`–`IR-08`, `IR-11`, `IR-12`). |
| [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) | 82.9 KB (`82,947 B`) | 530 | `docs/part3/nonstandard.md` (+ `main` diff), `regularisation.md`, `simplifiedlikelihood.md`, `example_post.py`, `examplews.C`, `makeRooMultiPdfWorkspace.C`, `splinend.C`: `RooMultiPdf` discrete profiling, `RooParametricHist`, `RooSplineND`, `FitDiagnostics` shapes/pulls, Tikhonov `constr` unfolding, `SLv1`/`SLv2` third moments, LEE. | `IR-02`; `IR-17` (`v11.1.0` vs `main` `SimNLLBase*` scope). |
| [modules/06_evolution_performance_ad_faq.md](modules/06_evolution_performance_ad_faq.md) | 78.2 KB (`78,153 B`) | 435 | `docs/index.md`, `README.md`, `CernVM.md`, `releaseNotes.md`, `releases_v8_to_v11.md`, `root_ad_development_notes.md`, `part4/usefullinks.md`, `v11_to_main_docs.diff`: `v7 → v11.1.0 → main` evolution, 7 installation paths, ROOT/Clad AD (`--nllbackend codegen`), `CMSHistSum`, all 18 official FAQs, `combagent` emergence. | Clean (authoritative on `IR-02`, `IR-09`). |

---

### 1.3 Phase 2 — Official Tutorials & Pedagogy Audits (`tutorials/`, 4 Files)

| File | Size | Lines | Official Tutorials Audited & Key UX / Defect Takeaways | Stage 5A Audit Notes |
|---|---:|---:|---|---|
| [tutorials/01_standardflow_and_longexercise.md](tutorials/01_standardflow_and_longexercise.md) | 74.8 KB (`74,828 B`) | 387 | `docs/tutorial2026/standardflow.md`, `part5/longexercise.md`, `longexerciseanswers.md`: 2026 3-gate CMS approval workflow vs. 2018 MSSM $\phi\to\tau\tau$ long exercise; identifies copy-paste sequencing bugs, `&>` stderr datacard corruption, stale pre-`autoMCStats` tables, and missing `ValidateDatacards`/`GoF`/`PostFitShapesFromWorkspace`. | `IR-13` (`text2workspace.py -m` defaults to `0`, `combine -m` to `120.0`). |
| [tutorials/02_stat_routines_roofit_and_ai_tutorial.md](tutorials/02_stat_routines_roofit_and_ai_tutorial.md) | 61.6 KB (`61,635 B`) | 400 | `docs/tutorial_stat_routines/stat_routines.md`, `part5/roofit.md` & orphan `roofit_basics.md`, `tutorial_ai_agent/ai_agent_tutorial.md`: Counting/Neyman/$\mathrm{CL}_s$ pedagogy (exposes live `tol=0.1` drift & `HybridNew` OR-stopping error); RooFit/PyROOT boilerplate tax & doc math errors; 2026 `combagent` + 5-corpus `Combine-MCP` UX X-ray. | Clean. |
| [tutorials/03_model_building_and_parametric.md](tutorials/03_model_building_and_parametric.md) | 67.1 KB (`67,094 B`) | 408 | `docs/model_building_tutorial2024/model_building_exercise.md`, `tutorial2023/parametric_exercise.md`: Custom Python `PhysicsModel` authoring (`multiSignalModel`, `FractionModel` double-`doSet` bug, SMEFT, `extArg`, `rateParam`); 305-line PyROOT $H\to\gamma\gamma$ parametric + `RooMultiPdf` discrete profiling + bias toys + `systematics.py` live `SyntaxError`. | `IR-14` (`param` never gets `optimizeBounds`); `IR-16` (`RooSplineND` uses $D_i^2$ with $M^{2/N}$). |
| [tutorials/04_unfolding_and_abcd_parametric_hist.md](tutorials/04_unfolding_and_abcd_parametric_hist.md) | 78.2 KB (`78,245 B`) | 449 | `docs/tutorial2023_unfolding/unfolding_exercise.md`, `abcd_rooparametrichist_tutorial/rooparametrichist_exercise.md`: Multi-POI likelihood unfolding (`multiSignalModel`, 5 optimization flags, omitted `-t -1` blinding bug, broken `plot1DScan.py:312`, purity-vs-migration confusion); 420-line ABCD `RooParametricHist` vs. `rateParam`, guaranteed `autoMCStats` crash, and ROOT 6.36 `Scaling(false)` bug. | Clean. |

---

### 1.4 Phase 3 — C++/Python Source Code & Ecosystem Audits (`audits/`, 3 Files)

| File | Size | Lines | Audited Codebases & Core Technical Findings | Stage 5A Audit Notes |
|---|---:|---:|---|---|
| [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) | 92.7 KB (`92,672 B`) | 525 | `python/DatacardParser.py`, `ModelTools.py`, `ShapeTools.py`, `NuisanceModifier.py`, `PhysicsModel.py`, `LHCHCGModels.py`, `STXStoSMEFTModel.py`, `src/AsymPow.cc`, `ProcessNormalization.cc`, `VerticalInterp[Hist]Pdf.cc`, `CMSHistFunc.cc`, `CMSHistSum.cc`, `CMSHistErrorPropagator.cc`, `RooParametricHist.cc`, `RooSplineND.cc`, `CombineMathFuncs.h`: Verbatim parser, variable precedence, morphing/cropping divergence, `autoMCStats` Citardauq root, and confirmed memory/pointer bugs. | Clean (authoritative on `IR-01`, `IR-14`, `IR-15`). |
| [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) | 98.5 KB (`98,541 B`) | 631 | `bin/combine.cpp`, `src/Combine.cc`, `CachingNLL.cc`, `ChannelSumNLL.cc` (`main`), `CascadeMinimizer.cc`, `FitterAlgoBase.cc`, `RobustHesse.cc`, `AsymptoticLimits.cc`, `Significance.cc`, `HybridNew.cc`, `FitDiagnostics.cc`, `MultiDimFit.cc`, `GoodnessOfFit.cc`, `ChannelCompatibilityCheck.cc`, `Bayesian*.cc`, `MarkovChainMC.cc`, `CombineCodegenImpl.cxx`: Exhaustive `--X-rtd` code scan, `optimizeBounds` state machine, `0.494473` vs `0.5` `remakeMinimizer()`, method internals & live C++ bugs. | Apply **`IR-01`, `IR-03`–`IR-09`, `IR-11`** (use `02`/`04`/`audit_report.md` for `AsymptoticLimits` signs, CLI defaults, 12 methods, and 6/7 AD classes). |
| [audits/03_combineharvester_ecosystem_audit.md](audits/03_combineharvester_ecosystem_audit.md) | 92.1 KB (`92,091 B`) | 609 | `CombineHarvester v4.0.0` (`CombineTools/src/*`, `ValidationTools.cc`, `PostFitShapesFromWorkspace.cpp`, `AutoRebin.cc`, `BinByBinFactory.cc`) + Combine `scripts/combineTool.py`, `python/tool_base/*`, `scripts/plot*.py`: Full 14-method `combineTool.py` & 7 `--job-mode` audit, broken `v10.0.0` CRAB/dot-path seam, `Impacts.py`/`LimitGrids.py`/`plotting.py` bugs, exact JSON/ROOT contracts, and CH vs. Combine parser mismatches (`gmN` drop, `is_shape_card` bypass). | Apply **`IR-10`** (`ValidationTools.cc` exact thresholds `1e-7`/`0.001`/`2.0`) & **`IR-12`** (`--noMCbonly` active). |

---

### 1.5 Phase 4 — Foundational Literature, Production Census & Landscape (`literature/`, 3 Files)

| File | Size | Lines | Corpus Covered & Core Empirical Findings | Stage 5A Audit Notes |
|---|---:|---:|---|---|
| [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) | 93.9 KB (`93,934 B`) | 555 | `arXiv:2404.06614v2` (CMS Combine paper) + 7 foundational papers (`1007.1727` CCGV, `1103.0354` Conway, `1408.6865` discrete profiling, `1005.1891` Gross–Vitells LEE, `1809.05548` SLv2, `1412.8662` CMS Run 1 Higgs, `1606.02266` ATLAS+CMS Run 1 Higgs): Chapter-by-chapter distillation, statistical lineage & breakdown limits, `v9.2.0` paper vs. `v11.1.0`/`main` deltas, published paper errata. | Apply **`IR-02`**, **`IR-15`** (`lnN` `[-7,7]`, `gmN` $N+1$, `q_LEP/TEV` sign), & **`IR-18`** (`Significance --uncapped` is `Missing` in `combine-fit v0.3.2`). |
| [literature/02_recent_citing_analyses_census.md](literature/02_recent_citing_analyses_census.md) | 76.1 KB (`76,141 B`) | 459 | Complete quantitative census of all **557 citing records** (`408` deduplicated works, `233` CMS / ATLAS+CMS CADI analyses across 11 PAGs, `72` external works) + **23 deep-read full-text case studies** (covering 25 CMS analyses + `NA64`/`FASER`/`FCC-ee` + 2026 white papers): "Abstract Blindspot" proof, real 4-tier 80/20 production demand profile, empirical scaling & asymptotic-breakdown benchmarks. | Apply **`IR-18`** (`--X-rtd MINIMIZER_no_analytic` is `Covered` in `combine-fit v0.3.2`). |
| [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) | 81.7 KB (`81,700 B`) | 463 | 19 primary 2024–2026 software, reinterpretation & methodology papers (`HS3 v0.2` `2606.01760`, `IRIS-HEP Blueprint` `2609.19992`, `HEP Stats Ecosystem` `2609.19761`, `AGC+Combine+HS3` `2609.19753`, `RABBIT` `2608.26376`, `Spey`, `SModelS v3`, `MadAnalysis 5`, `Clad AD`, `PyHEP.dev`, `SANNT`, `GOLLUM`, `FNF`, `OOM`, `SymbolFit`, MIT AI agents `2603.20179`): Interoperability topology, cross-engine benchmarks, competitive differentiation matrix, 4 live Combine `main` AD codegen bugs. | Apply **`IR-02`** & **`IR-09`** (exact 6 `v11.1.0` / 7 `main` AD classes; `RooBernsteinFast`/`RooDoubleCBFast` via ROOT inheritance; no `CMSHistSumWrapper` codegen). |

---

## 2. "Start Here by Question" Quick-Lookup Guide

Use this index to jump directly to the exact file and section answering a specific question.

### A. Strategy, Production Demand & Competitive Landscape

| Question | Primary Entry Point | Deep-Dive Companion(s) |
|---|---|---|
| **I have 10 minutes — what is the complete big picture of Combine in late 2026?** | [01_EXECUTIVE_SYNTHESIS.md](01_EXECUTIVE_SYNTHESIS.md) | [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (Executive Summary) |
| **What changed between `combine-fit`'s `v10.3.1` oracle, `v11.1.0`, and `main`?** | [01_EXECUTIVE_SYNTHESIS.md](01_EXECUTIVE_SYNTHESIS.md) (§2) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§5.2) | [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (Appendix A.1) · [modules/06_evolution_performance_ad_faq.md](modules/06_evolution_performance_ad_faq.md) |
| **What features do real 2024–2026 CMS papers actually use (the 80/20 split)?** | [literature/02_recent_citing_analyses_census.md](literature/02_recent_citing_analyses_census.md) (§1, §3) | [01_EXECUTIVE_SYNTHESIS.md](01_EXECUTIVE_SYNTHESIS.md) (§3) · [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (Dimension 6) |
| **Exactly what does `combine-fit v0.3.2` cover, partially cover, miss, or intentionally diverge from?** | [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (Dimensions 1–6) | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§7) · [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§4.3) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§6) |
| **How does Combine compare to `RABBIT`, `pyhf`, `cabinetry`, `evermore`/`everwillow`, `TRExFitter`, `zfit`, and `Spey`?** | [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) (§3.3, §4.1) | [01_EXECUTIVE_SYNTHESIS.md](01_EXECUTIVE_SYNTHESIS.md) (§4.1) · [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§4.1) |
| **What is the real status of HS3 `v0.2` JSON and CMS public statistical model preservation?** | [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) (§1.1, §2) | [audit_report.md](audit_report.md) (Ticket `[75]`) · [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (`D1.08`, `G3.02`) |
| **Where does Combine hit its physical scaling ceiling on HL-LHC-scale fits?** | [literature/02_recent_citing_analyses_census.md](literature/02_recent_citing_analyses_census.md) (Cases 1, 17) · [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) (§1.3, §3.3) | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§3) |

### B. Exact Mathematics, Likelihoods & Statistical Methods

| Question | Primary Entry Point | Deep-Dive Companion(s) |
|---|---|---|
| **How does Combine factorize $\mathcal{L}(\vec{\mu},\vec{\nu}\mid\vec{x},\vec{y})$, global observables, and constant NLL offsets?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§1.1–1.4) | [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) · [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§2.2) |
| **What is the exact `AsymPow`/`logKappaForX` formula and vertical/horizontal template morphing math?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§2.1–2.3) | [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.1–2.3) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§1.A.3–A.4) |
| **How does `autoMCStats` (analytic Barlow–Beeston-lite + per-process Poisson/Gaussian) work down to edge cases?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§2.4) | [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.4) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§1.A.5) |
| **What are the exact piecewise formulas & tail signs for $t_\mu, \tilde{t}_\mu, q_{\mathrm{FC}}, q_0, q_\mu, \tilde{q}_\mu, q_{\mathrm{TEV}}, q_{\mathrm{LEP}}$ and $\mathrm{CL}_s$?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§3.1–3.2, §4.1) | [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.7) · [audit_report.md](audit_report.md) (`IR-03`, `IR-04`, `IR-15`) |
| **How do `HybridNew`, `FeldmanCousins`, and `Bayesian*`/`MarkovChainMC` work (including `main`'s AND-convergence fix)?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§4.2–4.3) | [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.3, §2.8–2.10) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§1.A.7, §5.2) |
| **How does `RooMultiPdf` discrete profiling penalize parameters and interact with `CascadeMinimizer`?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§5.1) | [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§1.3) · [tutorials/03_model_building_and_parametric.md](tutorials/03_model_building_and_parametric.md) |
| **How do `GoodnessOfFit` (`saturated`/`KS`/`AD`), `ChannelCompatibilityCheck`, Tikhonov `constr` unfolding, `SLv1`/`SLv2`, and LEE work?** | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§4.5, §5.2–5.5) | [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) · [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) |

### C. Workflows, Datacards, CLI Contracts & UX Ergonomics

| Question | Primary Entry Point | Deep-Dive Companion(s) |
|---|---|---|
| **What are the canonical end-to-end CMS workflows (counting, multi-POI/SMEFT, bump-hunt, unfolding, ABCD, mega-combos)?** | [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§1.0–1.6) | [tutorials/01](tutorials/01_standardflow_and_longexercise.md)–[04](tutorials/04_unfolding_and_abcd_parametric_hist.md) |
| **How do datacard parsing, variable creation precedence, `nuisance edit`, and `PhysicsModel` `-P` plugins work?** | [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md) · [modules/03_physics_models_and_workspaces.md](modules/03_physics_models_and_workspaces.md) | [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§3) · [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§2.2) |
| **What is the exact CLI option precedence in `Combine.cc` (`--rMin`, `--snapshotName`, `--setParameters`, `--freezeParameters`, etc.)?** | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§1.A.8) · [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§2.3) | [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) · [audit_report.md](audit_report.md) (`IR-11`) |
| **What are the exact ROOT/JSON schemas of `higgsCombine*.root`, `fitDiagnostics*.root`, `PostFitShapesFromWorkspace`, `impacts.json`, and `validation.json`?** | [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§2.4) | [audits/03_combineharvester_ecosystem_audit.md](audits/03_combineharvester_ecosystem_audit.md) (§3) · [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) |
| **How do `combineTool.py`, `CombineHarvester v4.0.0`, `ValidateDatacards.py`, and the 6 `plot*.py` scripts fit together (and where are they broken)?** | [audits/03_combineharvester_ecosystem_audit.md](audits/03_combineharvester_ecosystem_audit.md) | [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§3 Rank 1, 2, 5, 8) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§2.B.6) |
| **What did the 2026 `standardflow.md` and `ai_agent_tutorial.md` (`combagent`) reveal about Combine's UX?** | [03_UX_AND_WORKFLOW_ATLAS.md](03_UX_AND_WORKFLOW_ATLAS.md) (§1.0, §3 Rank 10) | [tutorials/01_standardflow_and_longexercise.md](tutorials/01_standardflow_and_longexercise.md) · [tutorials/02_stat_routines_roofit_and_ai_tutorial.md](tutorials/02_stat_routines_roofit_and_ai_tutorial.md) |

### D. Quirks, `--X-rtd` Defines, Bugs, AD Codegen & Errata

| Question | Primary Entry Point | Deep-Dive Companion(s) |
|---|---|---|
| **Where is the complete reference of all 64 `--X-rtd` runtime defines (defaults, effects, broken/phantom flags)?** | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§4.1–4.4) | [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§1) |
| **Why do parameter bounds (`optimizeBounds`) and `0.494473` vs. `0.5` error levels differ across methods and `--X-rtd MINIMIZER_no_analytic`?** | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§1.A.1–A.2) | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§1.4, §4.4) |
| **What is the real status (and exact bug list) of ROOT/Clad AD (`--nllbackend codegen`) and `main`'s `ChannelSumNLL`?** | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§2.B.1, §3.C.3) · [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) (§3.1–3.2) | [audit_report.md](audit_report.md) (`IR-02`, `IR-09`, §2.3 Bugs #1–5) · [modules/06_evolution_performance_ad_faq.md](modules/06_evolution_performance_ad_faq.md) |
| **What are all verified C++/Python bugs, silent footguns, and official Combine doc/paper errata?** | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§2.B.1–B.6) · [audit_report.md](audit_report.md) (§2.2–2.3) | [02_STATISTICAL_REFERENCE.md](02_STATISTICAL_REFERENCE.md) (§6.1) |
| **How do all 18 official Combine FAQs map to their true underlying C++/statistical root causes?** | [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§7) | [modules/06_evolution_performance_ad_faq.md](modules/06_evolution_performance_ad_faq.md) |
| **Which inter-report contradictions or verification tickets were adjudicated in Stage 5A (and what remains external)?** | [audit_report.md](audit_report.md) (§1–6) | [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) (Appendix A.2) |

---

## 3. Study Completeness & Verification Ledger

| Verification Metric | Verified Result | Authoritative Reference |
|---|---|---|
| **Manifest & cache source coverage** | **61 / 61 (100%)** (`34` `v11.1.0` docs, `8` code/HTML files [incl. `docs/overrides/main.html`], `5` `main`-changed docs, `releases_v8_to_v11.md`, `8` foundational papers, `5` citation/census files) | [audit_report.md](audit_report.md) (§1) |
| **Inter-report contradiction adjudication** | **18 / 18 (`IR-01`–`IR-18`)** resolved verbatim against `v11.1.0`, `main`, `CombineHarvester v4.0.0`, and `combine-fit v0.3.2` | [audit_report.md](audit_report.md) (§2.1) |
| **Official Combine discrepancies & source bugs** | **26** official doc/paper-vs-code discrepancies reconciled; **22+** core C++ bugs + **14** newly verified Stage 5A C++/Python bugs cataloged | [audit_report.md](audit_report.md) (§2.2–2.3) · [04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md](04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md) (§2) |
| **Verification ticket closure** | **74 / 76** closed (`56` in Phase 3 + `18` directly in Stage 5A); **2** external/runtime boundaries flagged (upstream ROOT $\ge 6.37$ `RooMultiPdf.cxx`; live Clad runtime logs) | [audit_report.md](audit_report.md) (§3, §6) |
| **Citation census & deep-read corpus** | **557** raw records (OpenAlex `457` + INSPIRE) → **408** unique works → **233** CMS / ATLAS+CMS CADI analyses + **23** deep-read case studies (**25** CMS papers) + **19** software/HS3/ML papers | [literature/02_recent_citing_analyses_census.md](literature/02_recent_citing_analyses_census.md) · [literature/03_methodology_hs3_and_landscape.md](literature/03_methodology_hs3_and_landscape.md) |
| **Capability audit vs. `combine-fit v0.3.2`** | **105** granular capabilities scored (`21 Covered`, `23 Partial`, `53 Missing`, `8 Intentionally Divergent`); **76** gap items ranked across Tiers 1–4 | [05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md](05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md) |
| **Read-only workspace integrity** | Zero edits to `src/`, `python/`, `tests/`, `README.md`, `Cargo.toml`, or `.gitignore`; all outputs strictly under `research/combine/` | Study Rule 1 |
