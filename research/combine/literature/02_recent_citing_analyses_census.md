# Quantitative Census of All Citing Papers & Real CMS Production Usage of Combine (2024–2026)

> **Study Scope & Provenance:** Complete quantitative census of all **557 citing records** (**408 deduplicated unique research works**, including **233 unique CMS / ATLAS+CMS CADI-indexed physics analyses**) citing the CMS Combine reference paper ([Hayrapetyan et al., *The CMS statistical analysis and combination tool: Combine*, Comput. Softw. Big Sci. 8 (2024) 19, `arXiv:2404.06614`, OpenAlex `W4394905311`](https://arxiv.org/abs/2404.06614)), paired with **23 full-text deep-read case studies** (from 33 parsed arXiv HTML full texts spanning 2024–2026) and a data-backed **80/20 production demand profile** mapped against the `combine-fit` v0.3.2 baseline.
>
> **Primary Local Sources:**
> - [`census_stats.json`](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/citations/census_stats.json)
> - [`citing_papers_summary.tsv`](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/citations/citing_papers_summary.tsv)
> - [`citing_papers_all.json`](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/citations/citing_papers_all.json)
> - [`combine_fit_baseline.md`](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md)

---

## Executive Summary

1. **Citation Scale & Entity Resolution (2024–2026):** Although OpenAlex reports `seed_cited_by_count = 457` for `arXiv:2404.06614` (`W4394905311`), merging INSPIRE-HEP and OpenAlex yields **557 total citing records** (269 in both indices, 253 INSPIRE-only, 35 OpenAlex-only; 542/557 = 97.3% with non-empty abstracts). Exact entity resolution—collapsing 113 CMS Preliminary Analysis Summary (PAS)-to-journal lifecycle pairs, 12 CDS/institutional repository mirrors, and 24 duplicate thesis/note records—yields **408 unique research works**, of which **336 (82.4%)** belong to the CMS ecosystem (**232 official CMS analyses**, **1 ATLAS+CMS joint combination**, **95 CMS-affiliated PhD/MSc theses**, and **8 CMS conference reports/reviews**) and **72 (17.6%)** are external (**24 non-CMS experiments & future colliders**, **24 HEP software/statistics/ML/HS3 works**, **19 external phenomenology/reinterpretation studies**, **2 non-CMS theses**, and **3 non-HEP/cross-disciplinary entries**).
2. **Near-Universal CMS Penetration & Broad External Spillover:** Internal CMS surveys reported in the September 2026 IRIS-HEP and HEP Statistical Ecosystem white papers (`arXiv:2609.19992`, `arXiv:2609.19761`, `arXiv:2609.19753`) confirm that **~92% of all CMS physics analyses** rely on Combine. Beyond CMS, Combine has become a de facto limit-setting and fitting engine for **NA64** (CERN SPS fixed-target dark matter), **FASER** (LHC forward physics), **LDMX**, **PKMu**, **ATLAS+CMS joint combinations** (Combine is even bundled inside the ATLAS `StatAnalysis` stack), and **FCC-ee** sensitivity studies (18+ future-collider works).
3. **The "Abstract Blindspot" Methodological Finding:** Keyword mining across all 542 abstracts reveals a critical methodological trap: CMS journal abstracts report physics outcomes (limits: 64.4%, cross-section/coupling measurements: 78.5%, multi-channel/combination: 42.9%, ML classifiers: 17.2%, EFT: 14.2%, differential/unfolding: 17.2%), yet **explicitly omit low-level Combine mechanics** (`CLs`: 0.0% of CMS abstracts; `asymptotic`: 0.0%; `Barlow-Beeston`/`autoMCStats`: 0.0%; `discrete profiling`: 0.4%; `Combine`: 0.0%). In contrast, full-text inspection of 25 representative CMS analyses shows **100% Combine usage**, **92% HEPData/model archival**, **60% parametric/unbinned modeling**, **60% asymptotic profile likelihood**, **48% binned templates**, **48% toys/pseudo-experiments** (for bias tests, GoF, LEE, or low-count limits), **40% saturated GoF**, **36% data-driven CR/transfer-factor/`rateParam`**, **32% likelihood unfolding**, **32% EFT/STXS**, and **28% discrete profiling (`RooMultiPdf`)**.
4. **The Real 80/20 Split & Two Structural Frontiers of Combine (`v11.1.0` + `main`):**
   - **What `combine-fit` v0.3.2 already nails:** Pure binned counting/shape template fits (`lnN`, `shape`, `autoMCStats`, `rateParam`, `AsymptoticLimits`, `Significance`, `FitDiagnostics`, `MultiDimFit`, saturated GoF, pulls/impacts, per-bin $Z_N$ z-scores) correspond directly to the **Tier 1 universal core** powering standard multi-bin searches (exemplified by `CMS-SUS-23-003` with 2,443 bins and 392 categories).
   - **What blocks full CMS coverage (~40–55% of analyses need at least one Tier 2 feature):** (i) **Parametric & unbinned `RooWorkspace` models + `RooMultiPdf` discrete profiling** (used across nearly all $H\to\gamma\gamma$, $H\to 4\ell$, $H\to\mu\mu$, $H\to Z\gamma$, dijet/dimuon scouting, low-mass bump-hunts, and BPH rare decays); (ii) **multi-POI / custom `PhysicsModel` yield parameterizations** (STXS, $\kappa$-framework, HH sample-interference morphing, quadratic SMEFT, response-matrix unfolding, and negative/unbounded POIs); and (iii) **frequentist toy-based `HybridNew` limits, Feldman–Cousins intervals, and LEE global significances** (mandatory in zero-/low-count LLP/FASER/high-mass tail regimes where asymptotics overestimate sensitivity by ~15%, and on physical boundaries like $\Gamma_H \ge 0$).
   - **Where Combine itself hits its physical scaling ceiling (2024–2026):** Mega-scale combinations (`CMS-HIG-21-018`: 1,951 categories, $>10^4$ parameters, 97 POIs) required **26 GB RAM** just to build the workspace and **$\mathcal{O}(50{,}000)$ CPU-hours** (~2 weeks on batch) for full scans, while CMS's flagship $m_W$ precision measurement (`CMS-SMP-23-002`: ~3,000 bins, >4,000 NPs) **left Combine entirely for TensorFlow automatic differentiation (`RABBIT`, `arXiv:2608.26376`)** after `text2workspace.py` and finite-difference Minuit2 gradients hit an intractable wall above $N_{\text{bins}} \sim 10^3, N_{\text{syst}} \sim 10^3$. Combine `v11.1.0`/`main` is actively responding via **RooFit Clad AD codegen** and **HS3 JSON interoperability**.

---

## 1. Full Quantitative Citation Census (All 557 Records / 408 Unique Works)

### 1.1 Dataset Provenance, Deduplication & Lifecycle Accounting

The local citation snapshot merges OpenAlex (`W4394905311`, `seed_cited_by_count = 457`) and INSPIRE-HEP citations to `arXiv:2404.06614` (`CMS-CAT-23-001`) up through late 2026. Because CMS analyses routinely appear first as a Preliminary Analysis Summary (`CMS-PAS-XXX-YY-NNN`), then as an arXiv submission and peer-reviewed journal paper (`CMS-XXX-YY-NNN`), and occasionally as an additional CERN Document Server (CDS) or institutional repository mirror (KITopen, HAL, Ghent, LA Referencia), reporting both **raw bibliographic records ($N = 557$)** and **canonical deduplicated works ($N = 408$)** is essential to avoid inflating domains with high PAS-to-paper turnover.

| Provenance / Deduplication Dimension | Count | Share | Notes |
|---|---:|---:|---|
| **Total raw citing records (`citing_papers_all.json`)** | **557** | **100.0%** | Union of INSPIRE-HEP + OpenAlex |
| — Indexed in both `inspire+openalex` | 269 | 48.3% | Core published articles & proceedings |
| — Indexed in `inspire` only | 253 | 45.4% | Mostly CMS PAS notes, PhD theses, late-2026 preprints |
| — Indexed in `openalex` only | 35 | 6.3% | Institutional/CDS mirrors, recent PLB/CSBS/Nature records, 3 non-HEP items |
| Records with non-empty abstract | 542 | 97.3% | 15 records lack abstracts (mostly older/non-English theses & proceedings) |
| Records with explicit arXiv identifier | 239 | 42.9% | Verified strictly against `arxiv_id` / `arxiv.org` URLs |
| **Canonical deduplicated unique works** | **408** | **100.0%** | Collapsing 149 duplicate/lifecycle records |
| — Merged CMS PAS + Final Paper lifecycle pairs | 113 | — | Same CMS CADI ID appearing as both PAS (`note`) and arXiv/journal paper |
| — Merged exact/mirror duplicate records (CDS, HAL, KITopen, duplicate PAS/theses) | 36 | — | E.g., duplicate `CMS-PAS-BPH-25-005`, `B2G-24-011`, `NPS-25-008`, CDS PDFs, `HIG-25-014` + `ATLAS-CONF-2025-012` + `2602.23991` |
| **Unique CMS / ATLAS+CMS CADI-indexed analyses** | **233** | **57.1%** | 142 journal-published + 39 arXiv-submitted + 52 PAS-only |

> **Data-hygiene audit note:** Three OpenAlex-only records (0.5% of raw, 0.7% of unique) are non-HEP or cross-disciplinary: one clear OpenAlex false/spurious citation (*Corporate Governance tools and their Impact on Innovation and Sustainability*, Social Science Review Archives, 2025), one bioRxiv WebAssembly genomics preprint (*Sparrowhawk*, 2026), and one distributed-systems workflow provenance paper (*Fidelis*, International Middleware Conference, 2026). All three are isolated in the `Non-HEP / Cross-Disciplinary` category below rather than silently dropped.

---

### 1.2 Temporal Distribution (Year & Quarter, 2018–2026)

`arXiv:2404.06614` was posted in April 2024 (published in *Comput. Softw. Big Sci.* in August 2024), triggering rapid replacement of legacy CMS Combine citations (`CMS-NOTE-2011-005` / RooStats) across all CMS PAGs from 2024-Q2 onward. Five pre-2024 works appear in the citation graph due to revised arXiv versions, retrospective INSPIRE bibliography linking, or proceedings published in 2024 (`CMS-TOP-22-008` `2312.11668` published in PLB 2024; `2311.18472` published in JHEP Aug 2024; `2002.09713` and `1807.05996` updated lecture/statistics preprints; and a 2021 Frascati proceeding retrospectively linked on INSPIRE).

| Year | Raw Records | Unique Works (Canonical Rep. Year) | Unique Works (First-Appearance Year) | Official CMS / ATLAS+CMS Analyses (Rep. Year) | Theses | Software / Stats / ML | Other Exp. / Pheno / Proc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 1 | 1 | 1 | 0 | 0 | 1 | 0 |
| 2020 | 1 | 1 | 1 | 0 | 0 | 1 | 0 |
| 2021 | 1 | 1 | 1 | 0 | 0 | 0 | 1 |
| 2023 | 2 | 2 | 2 | 1 | 0 | 0 | 1 |
| **2024** | **101** | **69** | **93** | **45** | **17** | **2** | **5** |
| **2025** | **225** | **147** | **163** | **68** | **48** | **7** | **24** |
| **2026** | **226** | **187** | **147** | **119** | **32** | **13** | **23** |
| **Total** | **557** | **408** | **408** | **233** | **97** | **24** | **54** |

Quarterly velocity across dated 2024–2026 records (entries carrying `YYYY-MM` dates; undated PAS/theses carry only `YYYY`):

| Quarter | 2024-Q1 | 2024-Q2 | 2024-Q3 | 2024-Q4 | 2025-Q1 | 2025-Q2 | 2025-Q3 | 2025-Q4 | 2026-Q1 | 2026-Q2 | 2026-Q3 | 2026-Q4* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw Records | 5 | 15 | 15 | 27 | 28 | 31 | 36 | 49 | 54 | 47 | 48 | 28 |
| Unique Works | 4 | 15 | 14 | 26 | 23 | 28 | 30 | 42 | 45 | 43 | 42 | 24 |

*\*2026-Q4 is partial (snapshot ends late November 2026). Steady-state Run 2 legacy + Run 3 citation rate has plateaued at **~42–45 unique works (~48–54 records) per quarter**, or **~180 unique citing works per year**.*

---

### 1.3 Ecosystem Affiliation & CMS vs. Non-CMS Breakdown

| Ecosystem Segment | Unique Works | Share (%) | Raw Records | Share (%) | Key Constituents |
|---|---:|---:|---:|---:|---|
| **Official CMS Collaboration Analysis** | **232** | **56.9%** | **366** | **65.7%** | 11 CMS PAGs/POGs (`EXO`, `HIG`, `B2G`, `SMP`, `TOP`, `SUS`, `BPH`, `HIN`, `NPS`, `MLG`, `TAU`) |
| **ATLAS+CMS Joint Combination** | **1** | **0.2%** | **3** | **0.5%** | `HIG-25-014` / `ATLAS-CONF-2025-012` / `2602.23991` (Run 2 HH combination) |
| **CMS-Affiliated PhD/MSc Thesis** | **95** | **23.3%** | **106** | **19.0%** | CERN-THESIS, ETHZ, DESY, ETP-KA, NTU, Fermilab, K-State, RWTH, UniTo, HAL |
| **CMS Conference Proceeding / Review** | **8** | **2.0%** | **8** | **1.4%** | PoS, EPJ Web Conf., JPCS, Springer, HiHEP SUSY Review, CMS-CR |
| *Subtotal: CMS-Affiliated Ecosystem* | ***336*** | ***82.4%*** | ***483*** | ***86.7%*** | *Dominant production user base* |
| **HEP Software, Statistics, ML & Preservation** | **24** | **5.9%** | **24** | **4.3%** | HS3 (`2606.01760`), RABBIT (`2608.26376`), IRIS-HEP Blueprint (`2609.19992`), AGC (`2609.19753`), SBI/Flows, SymbolFit, AI Agents (`2603.20179`), StatTestCalculator |
| **Other Experiments & Future Colliders** | **24** | **5.9%** | **26** | **4.7%** | FCC-ee/FCC-hh/ECFA (17), NA64 (2), LDMX (2), FASER (1), PKMu (1), SHIFT@LHC (1), HIAF (1) *(Note: FCC FSR counted once)* |
| **External Phenomenology / Reinterpretation** | **19** | **4.7%** | **19** | **3.4%** | CMS Open Data searches (`2504.12161`), MadAnalysis 5 (`2507.08927`), quirks/ALP/VBF-DM/toponium reinterpretation |
| **Non-CMS PhD/MSc Thesis (NA64 / FCC-ee)** | **2** | **0.5%** | **2** | **0.4%** | NA64 SPS light DM (ETHZ), FCC-ee CLD displaced vertices (`theses.fr`) |
| **Non-HEP / Cross-Disciplinary** | **3** | **0.7%** | **3** | **0.5%** | `Fidelis` middleware, `Sparrowhawk` bioRxiv, 1 spurious OpenAlex entry |
| *Subtotal: External / Community Ecosystem* | ***72*** | ***17.6%*** | ***74*** | ***13.3%*** | *Rapidly growing: 7 in 2024 → 31 in 2025 → 36 in 2026* |
| **Grand Total** | **408** | **100.0%** | **557** | **100.0%** | — |

---

### 1.4 Publication Venues & Document Types

| Venue / Document Class | Unique Works | Unique Share | Raw Records | Raw Share |
|---|---:|---:|---:|---:|
| PhD / MSc Thesis or Institutional Repo | 97 | 23.8% | 112 | 20.1% |
| **JHEP** | **82** | **20.1%** | **82** | **14.7%** |
| arXiv Preprint (submitted / in journal review) | 66 | 16.2% | 66 | 11.8% |
| CMS PAS / ATLAS-CONF Note (preliminary only for unique) | 52 | 12.7% | 171 | 30.7% |
| **Phys. Rev. D** | **26** | **6.4%** | **26** | **4.7%** |
| **Phys. Rev. Lett.** | **19** | **4.7%** | **19** | **3.4%** |
| **Phys. Lett. B** | **14** | **3.4%** | **16** | **2.9%** |
| **Eur. Phys. J. C** | **14** | **3.4%** | **14** | **2.5%** |
| Conference Proceedings / CERN Yellow Report | 14 | 3.4% | 14 | 2.5% |
| **Rep. Prog. Phys.** | **7** | **1.7%** | **7** | **1.3%** |
| **Nature** (`SMP-23-002` $m_W$, `BPH-24-002` tetraquarks) | **2** | **0.5%** | **2** | **0.4%** |
| **Phys. Rept.** (`EXO-23-006` VLQ/HNL, `EXO-23-005` Dark Sectors) | **2** | **0.5%** | **2** | **0.4%** |
| **Mach. Learn.: Sci. Technol.** (`MLG-23-002`, `2406.19076`) | **2** | **0.5%** | **2** | **0.4%** |
| **Comput. Softw. Big Sci. / EPJ RI** (`SymbolFit`, `SubMIT`) | **2** | **0.5%** | **2** | **0.4%** |
| Other Peer-Reviewed (`JINST`, `J.Phys.G`, `SciPost Phys.`, `JSPC`, `CSB`, `HiHEP`) | 6 | 1.5% | 6 | 1.1% |
| Non-HEP / Other (`bioRxiv`, `SRA`, Cambridge Open Engage) | 3 | 0.7% | 3 | 0.5% |
| Repository Mirrors (CDS PDFs, HAL — collapsed into canonical works) | 0 | 0.0% | 13 | 2.3% |
| **Total** | **408** | **100.0%** | **557** | **100.0%** |

---

### 1.5 Physics Domain Distribution & CMS PAG Breakdown

#### Official CMS Physics Analysis Group (PAG) Breakdown (233 Unique CADI Analyses)

| CMS PAG / POG | Full Group Name | Unique Analyses | Share of CMS | Published / arXiv | PAS-Only | Raw Records |
|---|---|---:|---:|---:|---:|---:|
| **`EXO`** | Exotica (LLPs, dark sectors, scouting, leptoquarks, HNL, dijets/dileptons) | **55** | **23.6%** | 43 | 12 | 77 |
| **`HIG`** | Higgs Boson Physics (SM couplings, STXS, HH, HHH, mass/width, BSM Higgs) | **49** | **21.0%** | 36 | 13 | 81 |
| **`B2G`** | Beyond-2-Generations (VLQs, $t\bar t$/diboson/VH resonances, HVT, $H^\pm$) | **34** | **14.6%** | 26 | 8 | 57 |
| **`SMP`** | Standard Model Physics (VBS, diboson/triboson, $m_W$, inclusive $W/Z$, SMEFT) | **30** | **12.9%** | 26 | 4 | 53 |
| **`TOP`** | Top Quark Physics ($t\bar t$, $t\bar t Z$, $tWZ$, $t\bar t W$, $4t/3t$, toponium, FCNC/EFT) | **26** | **11.2%** | 19 | 7 | 39 |
| **`SUS`** | Supersymmetry (compressed spectra, stops, higgsinos, mono-X, extended Higgs) | **19** | **8.2%** | 17 | 2 | 29 |
| **`BPH`** | B-Physics & Heavy Flavor ($R(J/\psi)$, $D^0\to\mu\mu$, $K_S^0\to\mu\mu$, $\eta\to 4\mu$, tetraquarks) | **9** | **3.9%** | 5 | 4 | 14 |
| **`HIN`** | Heavy-Ion Physics (UPC PbPb $\gamma\gamma\to\gamma\gamma$, $\gamma\gamma\to\tau\tau$, $\Upsilon$, PbPb $t\bar t$) | **4** | **1.7%** | 4 | 0 | 5 |
| **`NPS`** | New Physics Searches *(Run 3 consolidated BSM PAG: MET+jets, IDM, $H\to aa$)* | **4** | **1.7%** | 2 | 2 | 7 |
| **`MLG`** | Machine Learning Group (`MLG-23-002` dijet AD, `MLG-23-005` systematic-aware NN) | **2** | **0.9%** | 2 | 0 | 5 |
| **`TAU`** | Tau Physics Object Group (`TAU-24-001` DeepTau domain adaptation) | **1** | **0.4%** | 1 | 0 | 2 |
| **Total** | — | **233** | **100.0%** | **181** | **52** | **369** |

#### Mutually Exclusive Primary Physics Domain Classification (All 408 Unique Works)

> **Audit Note on `census_stats.json` Multi-Label Domains:** The pre-computed `domains` tags in `census_stats.json` are overlapping keyword tags (`top_ew_precision_sm: 241`, `higgs_stxs_couplings_hh: 226`, `exotica_bsm_resonance: 200`, `software_stats_reinterpretation_hs3: 99`, `eft_smeft: 80`, `susy: 48`, `unfolding: 15`, `heavy_ion: 12`), where generic mentions of "$W$/$Z$ bosons" or "top quark" inside Higgs and Exotica abstracts inflate `top_ew_precision_sm` to 241 raw records. Below is the **mutually exclusive primary physics domain** audited against CMS PAG identifiers and titles with **zero unclassified works**:

| Primary Physics Domain | Unique Works | Share (%) | Raw Records | Official CMS Analyses | Share of CMS (%) |
|---|---:|---:|---:|---:|---:|
| **Exotica, BSM Resonances, Dark Sector & BSM Higgs** *(LLP, DM, VLQ, LQ, HNL, $X\to HH/YH$, $H\to aa$, $Z'/W'$)* | **169** | **41.4%** | 231 | 105 | 45.1% |
| **SM Higgs, HH, STXS, Mass/Width & Couplings** *(incl. FCC-ee Higgs projections)* | **78** | **19.1%** | 109 | 45 | 19.3% |
| **Top Quark Physics (`TOP`)** *(incl. $t\bar t$, $t\bar t X$, $3t/4t$, toponium, $|V_{cb}|/|V_{ts}|$)* | **39** | **9.6%** | 49 | 21 | 9.0% |
| **SMEFT, EFT & Anomalous Couplings** *(dedicated EFT, aQGC/aTGC, FCNC, CLFV, CPV, LIV)* | **30** | **7.4%** | 46 | 18 | 7.7% |
| **Software, Statistics, ML & Data Preservation** *(HS3, RABBIT, SBI, AGC, MLG, SymbolFit)* | **29** | **7.1%** | 32 | 2 | 0.9% |
| **Electroweak & Precision SM (`SMP`)** *(VBS, $W/Z$, diboson/triboson, $m_W$, $\gamma\gamma\to\tau\tau$)* | **26** | **6.4%** | 41 | 19 | 8.2% |
| **Supersymmetry (`SUSY`)** *(compressed spectra, stops, higgsinos, RPV, staus, pMSSM)* | **14** | **3.4%** | 18 | 9 | 3.9% |
| **B-Physics & Heavy Flavor (`BPH`)** *(LFU $R(J/\psi)/R(D^*)$, rare decays, tetraquarks)* | **10** | **2.5%** | 15 | 9 | 3.9% |
| **Heavy-Ion & Ultraperipheral (`HIN`)** *(PbPb 5.02/5.36 TeV, UPC $\gamma\gamma$, HIAF)* | **5** | **1.2%** | 6 | 4 | 1.7% |
| **Detector, Trigger & Object Reconstruction (`POG`)** | **3** | **0.7%** | 4 | 1 | 0.4% |
| **Non-HEP / Cross-Disciplinary** | **3** | **0.7%** | 3 | 0 | 0.0% |
| **Future Collider Strategy / Multi-Domain Reports** *(FCC FSR Vol. 1, ECFA Study)* | **2** | **0.5%** | 3 | 0 | 0.0% |
| **Total** | **408** | **100.0%** | **557** | **233** | **100.0%** |

#### Dataset / Center-of-Mass Energy Era Breakdown

| Dataset / Collider Regime | All Unique Works | Share (%) | Official CMS Analyses | Share of CMS (%) |
|---|---:|---:|---:|---:|
| **LHC Run 2 ($\sqrt{s}=13\text{ TeV}$, $138\text{ fb}^{-1}$ legacy)** | 217 | 53.2% | 166 | 71.2% |
| **LHC Run 3 ($\sqrt{s}=13.6\text{ TeV}$, 2022–2024 data)** | 55 | 13.5% | 40 | 17.2% |
| **Combined Run 2 + Run 3 ($13 + 13.6\text{ TeV}$)** | 35 | 8.6% | 11 | 4.7% |
| **Heavy-Ion / $5.02$–$5.36\text{ TeV}$ (PbPb & pp ref)** | 6 | 1.5% | 6 | 2.6% |
| **Future Colliders (FCC-ee / FCC-hh / $e^+e^-$)** | 19 | 4.7% | 2* | 0.9% |
| **Non-LHC / Fixed-Target / Astroparticle (NA64, LDMX, PKMu, HIAF)** | 10 | 2.5% | 0 | 0.0% |
| **Unspecified / General LHC** | 39 | 9.6% | 8 | 3.4% |
| **Methods / Software / Non-HEP** | 27 | 6.6% | 0 | 0.0% |

*\*Two official CMS analyses (`HIG-20-011` and `SMP-24-012` / HL-LHC outlook mentions) matched future-collider keywords in their full abstract text.*

---

### 1.6 Keyword Frequency in Titles & Abstracts vs. Full-Text Reality

The table below measures explicit keyword occurrences across titles and abstracts of all **542 raw records with abstracts**, **408 deduplicated works**, and **233 unique CMS analyses**, juxtaposed against actual full-text prevalence measured across our **25 deep-read CMS analyses** (Section 2).

| Statistical Concept / Combine Feature Keyword Group | Raw Abstracts ($N=542$) | Unique Works ($N=408$) | Unique CMS Abstracts ($N=233$) | Deep-Read CMS Full Texts ($N=25$) | Abstract-to-Full-Text Ratio Insight |
|---|---:|---:|---:|---:|---|
| Cross-section / rate / coupling / mass / width measurement | 349 (64.4%) | 251 (61.5%) | 183 (78.5%) | — | Primary physics output stated in abstract |
| Upper limits / 95% CL exclusion | 278 (51.3%) | 203 (49.8%) | 150 (64.4%) | 13 (52.0%) | Many analyses quote both rates & limits |
| Multi-channel / simultaneous / CR+SR / combination | 220 (40.6%) | 174 (42.6%) | 100 (42.9%) | 25 (100.0%) | Essentially universal in full text |
| ML discriminant feeding fit (DNN, BDT, GNN, flows, AD) | 120 (22.1%) | 96 (23.5%) | 40 (17.2%) | 16 (64.0%) | ML classifiers are now standard binned fit observables |
| Significance / excess / observation / evidence / LEE | 87 (16.1%) | 66 (16.2%) | 43 (18.5%) | 11 (44.0%) | Local/global significance & discovery claims |
| Differential / fiducial / STXS / unfolding | 77 (14.2%) | 55 (13.5%) | 40 (17.2%) | 8 (32.0%) | Rapidly growing precision-era demand |
| EFT / SMEFT / Wilson coefficients / aQGC / $\kappa$-framework | 77 (14.2%) | 53 (13.0%) | 33 (14.2%) | 8 (32.0%) | Custom `PhysicsModel` driver #1 |
| Profile / maximum likelihood fit explicitly named | 41 (7.6%) | 37 (9.1%) | 19 (8.2%) | 25 (100.0%) | Omitted from >90% of CMS abstracts |
| Parametric / unbinned / mass spectrum / bump-hunt | 37 (6.8%) | 32 (7.8%) | 16 (6.9%) | 15 (60.0%) | Heavily under-reported in abstracts |
| Binned template / histogram fit explicitly named | 20 (3.7%) | 18 (4.4%) | 4 (1.7%) | 18 (72.0%) | Default assumption; rarely stated in abstract |
| Goodness-of-fit / saturated / pulls / impacts | 15 (2.8%) | 14 (3.4%) | 2 (0.9%) | 10 (40.0%) | Routine validation in body, absent in abstract |
| Data-driven background (ABCD, transfer factor, sideband) | 14 (2.6%) | 14 (3.4%) | 1 (0.4%) | 9 (36.0%) | Critical `rateParam` / formula driver |
| HS3 / simplified likelihood / reinterpretation / HEPData | 8 (1.5%) | 8 (2.0%) | 1 (0.4%) | 23 (92.0%) | HEPData archival is now near-mandatory in CMS |
| Combine / CombineHarvester explicitly named | 5 (0.9%) | 5 (1.2%) | 0 (0.0%) | 25 (100.0%) | Cited exclusively in Methodology/Results section |
| Bayesian / Feldman–Cousins explicitly named | 3 (0.6%) | 2 (0.5%) | 0 (0.0%) | 1 (4.0% FC; 0% Bayes) | Bayesian nearly absent; FC used on physical boundaries |
| $\text{CL}_s$ / modified frequentist explicitly named | 2 (0.4%) | 2 (0.5%) | 0 (0.0%) | 11 (44.0%) | Universal for CMS limits; never put in abstract |
| Toys / pseudo-experiments / `HybridNew` | 2 (0.4%) | 2 (0.5%) | 0 (0.0%) | 12 (48.0%) | Used for GoF, bias tests, LEE, low-count CLs, coverage |
| Asymptotic approximation explicitly named | 1 (0.2%) | 1 (0.2%) | 0 (0.0%) | 15 (60.0%) | Default limit/scan engine; never in abstract |
| Discrete profiling / envelope / `RooMultiPdf` / F-test | 1 (0.2%) | 1 (0.2%) | 1 (0.4%) | 7 (28.0%) | Universal across diphoton, dimuon, dijet, $D^0\to\mu\mu$ |
| Barlow–Beeston / `autoMCStats` explicitly named | 1 (0.2%) | 1 (0.2%) | 0 (0.0%) | 14+ (>55% binned)* | Standard in CMS binned cards even when left implicit in text |

*\*Explicitly named in 5–8 papers via "Barlow–Beeston" or "finite MC statistics", and implicitly active via `autoMCStats` across virtually all binned CMS template analyses (`HIG-21-018`, `HIG-20-011`, `TOP-23-009`, `TOP-23-004`, `SUS-23-003`, `HIN-21-015`, `HIN-24-021`, `SMP-23-002`, `MLG-23-005`).*

> **Key Census Takeaway:** Abstract-only keyword counting systematically understates technical Combine feature prevalence by **10×–100×** for implementation primitives (`autoMCStats`, `CLs`, `asymptotic`, `RooMultiPdf`, `GoodnessOfFit --algo saturated`, `HybridNew` toys). Assessing real production demand therefore requires pairing the full 408-work domain/PAG census with full-text methodology extraction.

---

## 2. Deep-Read Case Studies of 23 Recent Analyses (2024–2026)

Every case study below was read directly from its full arXiv HTML text (`https://arxiv.org/html/<id>`), preserving exact scale numbers, mathematical parameterizations, Combine workflows, workarounds, and numerical traps.

### 2.1 Archetype A: Mega-Scale Multi-Channel Higgs & HH Combinations

#### Case 1 — `CMS-HIG-21-018` ([`arXiv:2602.18611`](https://arxiv.org/abs/2602.18611), *Rep. Prog. Phys.* 2026, 54 cites): Legacy Run 2 CMS Higgs Boson Combination
- **Scale:** **1,951 event categories** (>1,000 histograms) across 13 distinct input analyses ($H\to\gamma\gamma$, $4\ell$, $WW$, $\tau\tau$, $bb$ [VH/boosted/VBF/$t(t)H$], $t(t)H\to\text{leptons}$, $\mu\mu$, $Z\gamma$, $H\to\text{inv}$, and off-shell $4\ell$ with $m_{4\ell}>220\text{ GeV}$); **$>10{,}000$ total fit parameters**; **up to 97 simultaneous POIs** (STXS stage 1.2 $\times$ branching fractions), plus 36-, 32-, 31-, 17-, 13-, 11-, 9-, 8-, 7-, 6-, 3-, 2-, and 1-POI models.
- **Hybrid Likelihood Architecture:** Simultaneously multiplies three distinct likelihood families inside one Combine `RooWorkspace`:
  1. **Binned histogram templates** with Barlow–Beeston-lite (`autoMCStats`) for $WW$, $\tau\tau$, $bb$, $t(t)H$ multilepton, $H\to\text{inv}$, and off-shell $4\ell$.
  2. **Binned parametric analytic PDFs** (integrated over bin width, with `RooMultiPdf` discrete profiling) for $H\to\gamma\gamma$, $H\to Z\gamma$, and $H\to\mu\mu$.
  3. **True unbinned extended likelihood** for on-shell $H\to ZZ\to 4\ell$.
- **Custom `PhysicsModel`s & Workarounds:**
  - *$\kappa$-framework:* Resolved-loop ($\kappa_g^2 = 1.04\kappa_t^2 + 0.002\kappa_b^2 - 0.038\kappa_t\kappa_b$, etc.), effective-loop, ratios ($\kappa_{gZ}, \lambda_{WZ}, \lambda_{tg}$ with signed domains), off-shell width constraint ($\Gamma_H(\vec\kappa)$, $\mathcal{B}_{\text{inv}}, \mathcal{B}_{\text{undet}}$), and NLO EW $\kappa_\lambda$ scaling.
  - *2HDM / hMSSM workaround:* Direct fits in $(\cos(\beta-\alpha), \tan\beta)$ fail due to flat directions and multiple local minima; CMS instead runs a **3D profile-likelihood grid scan** in $(\lambda_{du}, \lambda_{Vu}, \kappa_{uu})$, interpolates the 3D surface externally, and projects $\Delta q < 5.99$ onto the 2D planes.
  - *SMEFT PCA rotation:* Parameterizes 43 Wilson coefficients (`EFT2Obs` + `SMEFTsim 3.0` + `SMEFT@NLO` + analytic NLO $H\to\gamma\gamma/Z\gamma$) at STXS 1.2 granularity ($\mu^{if}(\vec c)$ linear and linear+quadratic). To avoid flat directions in simultaneous fits, CMS computes the numeric Asimov Hessian $\mathcal{H}_{\text{STXS}}$ of the 97-POI fit, projects $\widetilde{\mathcal{H}}_{\text{SMEFT}} = \mathcal{T}^T \widetilde{\mathcal{C}}_{\text{STXS}}^{-1} \mathcal{T}$, eigendecomposes $\mathcal{R}^T D \mathcal{R}$, freezes directions with $1/\sqrt{\lambda_j} > 10$, and fits **17 linear-only eigenvectors** (quadratic multi-POI abandoned due to non-orthogonality and local minima; residual correlations still reach 83%).
- **Computational Bottleneck & Simplified Likelihood Audit (Appendix .13 & `2609.19992` §5.1):** Building the workspace required **26 GB RAM**, and the full scan suite consumed **$\mathcal{O}(50{,}000)$ CPU-hours (~2 weeks on a batch cluster)**. By contrast, a 97-POI asymmetric dimidated-Gaussian simplified likelihood (`Spey` third-moment matching) ran in **~5 minutes on a single 8-core CPU**—but shifted best-fit values noticeably (e.g., $\text{EV}_2: +0.036 \to -0.024$) where truncated lower bounds and non-Gaussian profiles occur.
- **Physicist Quirk:** Uncertainty breakdown uses sequential NP-group freezing (`--freezeParameters`), explicitly noting that component sizes depend slightly on freezing order due to NP correlations, and correlation matrices rely on finite-difference stepping around the minimum of $q(\vec\alpha)$.

#### Case 2 — `CMS-HIG-20-011` ([`arXiv:2510.07527`](https://arxiv.org/abs/2510.07527), *J. Phys. G* 2025, 51 cites): Run 2 Nonresonant HH Combination
- **Scale:** 8 decay channels ($4b$ resolved/boosted/VHH, $bb\tau\tau$, $bb\gamma\gamma$, $bbWW$ lep/had, multilepton, $\tau\tau\gamma\gamma$, $bbZZ$, $WW\gamma\gamma$), hundreds of systematic NPs, Barlow–Beeston MC-stat NPs, mixing binned DNN/BDT/$m_{\text{reg}}$ templates with parametric $m_{\gamma\gamma}$ fits and data-driven polynomial transfer factors (QCD $4b$ $3b\to 4b$ BDT+TF; boosted $bbWW$ fail$\to$pass polynomial TFs).
- **Custom Interference `PhysicsModel`:** Exploits exact polynomial dependence $\sigma_{\text{ggF}}(\kappa_\lambda, \kappa_t) = \kappa_\lambda^2\kappa_t^2 t + \kappa_t^4 b + \kappa_\lambda\kappa_t^3 i$ via linear combinations of 3 generated ggF MC samples ($\kappa_\lambda = 0, 2.45, 5.0$), 7 VBF samples, and 8 VHH samples (including $\kappa_\lambda=20$ because VHH constrains large $\kappa_\lambda$). Event-level $(m_{HH}, \Delta\phi)$ HEFT reweighting broke down in boosted $4b$ due to sparse high-$m_{HH}$ MC statistics, forcing dedicated MC generation per HEFT benchmark.
- **Combine Methods:** Both asymptotic `MultiDimFit` 1D/2D $-2\Delta\ln L$ scans (explicitly warning that quadratic POI dependence violates Wilks coverage!) and `AsymptoticLimits` CLs scans on $\mu_{HH}(\kappa_\lambda, \kappa_{2V}, c_2)$, excluding $\kappa_{2V}=0$ at **$6.6\sigma$** ($>5\sigma$ for all $\kappa_\lambda$).

#### Case 3 — `CMS-HIG-25-014` / `ATLAS-CONF-2025-012` ([`arXiv:2602.23991`](https://arxiv.org/abs/2602.23991), *PRL* 2026, 53 cites): First ATLAS+CMS Run 2 HH Combination
- **Cross-Experiment Interoperability:** Directly combines ATLAS `HistFactory` workspaces and CMS `Combine` workspaces inside the shared `RooFit`/`RooStats` substrate, cross-checking every result independently in both tools (`AsymptoticLimits` $\tilde{q}_\mu$ CLs, `MultiDimFit` 1D/2D scans in $\mu_{HH}, \kappa_\lambda, \kappa_{2V}$, Asimov at both $\mu=0$ and $\mu=1$).
- **Pragmatic Complexity Pruning:** Five minor CMS channels ($\tau\tau\gamma\gamma$, $bbZZ$, $WW\gamma\gamma$, hadronic $bbWW$, VHH) were deliberately omitted solely *"to reduce the technical complexity of the combination"* (~1% impact on SM $\mu_{HH}$). Single-$H$ background $\kappa_\lambda$-dependence was patched into ATLAS $bb\gamma\gamma$ and $bbbb$ workspaces, but could not be added to ATLAS multilepton/$bb\ell\ell$ because those workspaces lacked per-process single-$H$ parameterization.

---

### 2.2 Archetype B: Precision Unbinned & Parametric Mass/Width Fits

#### Case 4 — `CMS-HIG-21-019` ([`arXiv:2409.13663`](https://arxiv.org/abs/2409.13663), *PRD* 2024, 88 cites): $H\to 4\ell$ Mass & Width
- **On-Shell Unbinned Conditional Model ($\mathcal{N}\text{–}2D'_{\text{BS}}$):** **108 unbinned categories** ($3\text{ years} \times 4\text{ lepton flavors} \times 9\text{ equal-signal }\delta m_{4\ell}/m_{4\ell}\text{ bins}$), fitting $(m_{4\ell}, \mathcal{D}_{\text{bkg}}^{\text{kin}})$ with a Double-Sided Crystal Ball (+ Landau for $VH/t\bar t H$) whose shape parameters vary linearly in $m_H$ across 5 simulated mass points (120–130 GeV), convolved with a Breit–Wigner for $\Gamma_H$. Achieves $m_H = 125.04 \pm 0.11(\text{stat}) \pm 0.05(\text{syst})\text{ GeV}$ (Run 1+2: $125.08 \pm 0.12\text{ GeV}$).
- **Physical-Boundary Feldman–Cousins Toys:** Because $\Gamma_H \ge 0$ lies right on the boundary, the on-shell width limit ($\Gamma_H < 330\text{ MeV}$ at 95% CL) uses **Feldman–Cousins pseudo-experiments** (`HybridNew --LHCmode LHC-feldman-cousins`), not asymptotics!
- **Off-Shell 3D Binned Interference Fit:** Extended binned likelihood over 3 jet categories + 3 observables (including MELA discriminants), building $\mathcal{P}^{\text{sig}}, \mathcal{P}^{\text{int}}, \mathcal{P}^{\text{bkg}}$ as weighted linear combinations scaling with $\mu\Gamma_H/\Gamma_0$ and $\sqrt{\mu\Gamma_H/\Gamma_0}$ (plus an EFT heavy-quark loop $\kappa_Q, \kappa_Q^2$ test), combined with off-shell $H\to ZZ\to 2\ell 2\nu$ to exclude $\mu_{\text{off-shell}}=0$ at $3.8\sigma$.

#### Case 5 — `CMS-HIG-24-007` ([`arXiv:2607.28396`](https://arxiv.org/abs/2607.28396), *PLB* 2026): Run 2 $H\to\gamma\gamma$ Precision Mass
- **Binned Parametric + `RooMultiPdf` Discrete Profiling:** Simultaneous finely binned parametric fit to $m_{\gamma\gamma}\in[100,180]\text{ GeV}$ across BDT+resolution categories. Signal uses sums of Voigtians parameterized polynomially across $m_H=120,125,130\text{ GeV}$. Background uses **discrete profiling** across exponentials, Bernstein polynomials, Laurent series, and power laws pruned by F-test + $\chi^2$ GoF ($p > 0.01$ on blinded sidebands excluding $[115,135]\text{ GeV}$).
- **Subtle Uncertainty-Splitting Semantics:** When freezing constrained NPs to extract the statistical uncertainty ($\pm 0.10\text{ GeV}$), **the discrete `pdf_index` and unconstrained background shape parameters MUST remain floating/profiled**, absorbing background-choice uncertainty into $\sigma_{\text{stat}}$. Combines Run 1 + Run 2 via uncorrelated likelihood product ($m_H = 125.06 \pm 0.14\text{ GeV}$).

---

### 2.3 Archetype C: Global & Channel-Level SMEFT Multi-POI Fits

#### Case 6 — `CMS-SMP-24-003` ([`arXiv:2504.02958`](https://arxiv.org/abs/2504.02958), *EPJC* 2025, 38 cites): Cross-PAG Global CMS SMEFT Combination
- **Hybrid Experimental + Simplified Likelihood (`Combine`):** Unifies full experimental Combine likelihoods ($H\to\gamma\gamma$ STXS, 2D $W\gamma$, $Z\to\nu\nu$, $WW$, direct detector-level $t(\bar t)X$ quadratic event-weight morphing) **with** block-diagonal multivariate-Gaussian simplified likelihoods ($t\bar t\ m_{t\bar t}$, inclusive jets, and 15 LEP/SLC EWPOs) in one composite likelihood $\mathcal{L} = \mathcal{L}^{\text{expt}} \times \mathcal{L}^{\text{simpl}}$.
- **Scale & PCA:** Constrains **64 individual WCs** (linear and linear+quadratic) and **43 simultaneous linear PCA eigenvectors** (retaining $1/\sqrt{\lambda} < 5$).
- **Quadratic-EFT Coverage Audit (Appendix .11):** Runs **10,000 pseudo-experiments per WC point** on the simplified likelihood to verify Wilks coverage under quadratic $\Lambda^{-4}$ terms: 26/55 WCs obey asymptotics, 9/55 slightly under-cover, 13/55 slightly over-cover, and 7/55 shift asymmetrically. Also flags an important frontier gap: simultaneous PDF + SMEFT fitting is not yet technically feasible in Combine.

#### Case 7 — `CMS-TOP-23-009` ([`arXiv:2507.17498`](https://arxiv.org/abs/2507.17498), *JHEP* 2025, 10 cites): Flavour-Specific Dimension-6 EFT in Top + Diboson Multileptons
- **Model:** Simultaneous binned Poisson fit to $p_T(Z)$ across 3 SRs ($\text{SR}_{t\bar t Z}, \text{SR}_{WZ}, \text{SR}_{ZZ}$) with quadratic WC morphing across all three processes simultaneously (capturing EFT effects on mutual backgrounds!), **100 NNPDF replica NPs**, 14 scale NPs, 15 nonprompt-lepton nonclosure NPs, Barlow–Beeston lite (`autoMCStats`), and **1,000-toy saturated GoF** ($p = 85\%$).
- **Numerical Trap Observed in Production:** Linear/quadratic interference cancellations between $c_{\varphi u}^{(33)}$ and $c_{\varphi q}^{(-)(33)}$ produce a **secondary local minimum** in the 2D `MultiDimFit` likelihood scan, requiring careful multi-start/grid scanning rather than single local Hesse errors.

---

### 2.4 Archetype D: Parametric Bump-Hunts, Discrete Profiling, Scouting & Anomaly Detection

#### Case 8 — `CMS-EXO-23-004` ([`arXiv:2510.21641`](https://arxiv.org/abs/2510.21641), *JHEP* 2026, 17 cites): Dijet Scouting Resonance Search
- **Classic High-Statistics Parametric Failure & Workaround:** Fitting the full $117\text{ fb}^{-1}$ scouting dijet spectrum ($0.6$–$1.8\text{ TeV}$) as one histogram failed unless high-order parameters were added—which then correlated with the signal peak and produced **discontinuous $\Delta\text{NLL}$ curves** in Combine! Analysts bypassed this by splitting the fit into **14 independent data-taking eras** (6 in 2016, 4 in 2017, 4 in 2018), each with its own freely floating 4-parameter modified exponential $p_0\exp(p_1 x^{p_2} + p_1(1-x)^{p_3})$ chosen by Fisher F-test, fit simultaneously in Combine (`AsymptoticLimits` CLs + Gaussian JES/JER peak-shift/width NPs + signal-injection bias toys).

#### Case 9 — `CMS-HIG-24-014` ([`arXiv:2603.03250`](https://arxiv.org/abs/2603.03250), *PRD* 2026, 7 cites): Low-Mass (10–70 GeV) Diphoton Resonance
- **Piecewise Windowed Discrete Profiling:** Trigger/isolation turn-ons at 12 GeV and 50 GeV broke global smooth functions; the spectrum was partitioned into **4 subranges (W1–W4)** with variable bin widths (0.1–0.5 GeV) and overlapping fit windows. Background uses `RooMultiPdf` discrete profiling (Bernstein 2–4, exp-poly $\le 3$, power-law $\le 3$) pruned via GoF ($p>0.05$) + F-test ($p<0.05$); signal uses DCB + Gaussian linearly interpolated every 5 GeV.
- **Look-Elsewhere Effect (LEE):** A local $3.5\sigma$ excess at 13.6 GeV was calibrated with **500 pseudo-experiments** across the full mass scan, yielding a global significance of $1.9 \pm 0.1\sigma$.

#### Case 10 — `CMS-EXO-24-016` ([`arXiv:2606.25840`](https://arxiv.org/abs/2606.25840), *JHEP* 2026): Run 3 Displaced Dimuon Scouting LLP
- **True Unbinned Sliding-Window Bump-Hunt:** Simultaneous **unbinned** maximum likelihood fits in sliding $\pm 5\sigma_{\text{mass}}$ windows (masking SM resonances) across 2022–2023 displacement/$p_T$ categories. Signal is Gaussian + DCB; background uses **`RooMultiPdf` discrete profiling** (Bernstein, power-law, exponential; F-test $2\Delta\text{NLL}$ at $p<0.05$; **toy-based $\chi^2$ GoF** pruning $p<0.01$; signal-injection bias toys), setting CLs upper limits in Combine.

#### Case 11 — `CMS-EXO-22-026` ([`arXiv:2412.03747`](https://arxiv.org/abs/2412.03747), *Rep. Prog. Phys.* 2024, 76 cites): Model-Agnostic Dijet Anomaly Detection
- **ML-in-the-Loop External Wrapper Around Combine:** Five ML anomaly-detection methods (VAE-QR, CWoLa Hunting, TNT, CATHODE normalizing flows, QUAK) select anomalous dijet spectra fit in Combine with standard F-test dijet functions, DCB signals, and `AsymptoticLimits` CLs (plus 0/2/5$\sigma$ injection bias toys). For weakly supervised methods (CWoLa/TNT/CATHODE), signal efficiency $\epsilon(\sigma_{\text{sig}})$ depends on the unknown cross section in data, so Combine can only return a raw yield limit $N_{\text{UL}}$; analysts then wrap Combine in an external **binary search** (5× signal-injection retraining loops per step) solving $\mathcal{L} A \epsilon(\sigma_{\text{UL}})\sigma_{\text{UL}} = N_{\text{UL}}$.

---

### 2.5 Archetype E: Profile-Likelihood Differential Unfolding (Unregularized, Regularized & Combined)

#### Case 12 — `CMS-TOP-23-004` ([`arXiv:2410.23475`](https://arxiv.org/abs/2410.23475), *JHEP* 2025, 22 cites): Simultaneous $t\bar t Z + tWZ$ and $tZq$ Unfolding
- **Unregularized Likelihood Unfolding in Combine:** Multiclass DNN splits events into 3 output nodes; truth-bin signal templates are folded through the response matrix directly into detector-level datacard bins, assigning **$2 \times N_{\text{bins}}$ simultaneous POIs** (two signal processes per differential bin) so full cross-process + bin-to-bin covariance matrices emerge directly from Combine. Purity/stability $>85\% \Rightarrow$ no regularization needed. Includes **100 PDF eigenvectors + 2 $\alpha_s$ NPs**, Barlow–Beeston lite, and group-freezing uncertainty breakdowns.

#### Case 13 — `CMS-HIG-23-014` ([`arXiv:2504.17755`](https://arxiv.org/abs/2504.17755), *JHEP* 2025, 15 cites): Run 3 13.6 TeV $H\to\gamma\gamma$ Differential Cross Sections
- **Parametric Discrete Profiling + Likelihood Unfolding Combined:** 320 mass bins (0.25 GeV) $\times$ 3 resolution categories $\times$ $N_{\text{reco}}$ differential bins; response matrix $K^{ij}_k(\vec\theta_S)$ folded directly inside the Combine likelihood (condition number $< 10 \Rightarrow$ unregularized), with out-of-acceptance (OOA) templates, sums of up to 5 Gaussians for signal, **`RooMultiPdf` discrete profiling with explicit complexity penalty $-2\ln\mathcal{L}_B + N_B$** (AIC-like penalty $c=0.5$ on NLL), and 100 compressed Hessian NNPDF3.1 eigenvector NPs.

#### Case 14 — `CMS-HIG-23-013` ([`arXiv:2504.13081`](https://arxiv.org/abs/2504.13081), *JHEP* 2026, 15 cites): Combined Differential Higgs Cross Sections
- **Heterogeneous Cross-Channel Unfolding & Negative POIs:** Combines parametric/unbinned ($H\to\gamma\gamma, 4\ell$) and template ($WW$, resolved & boosted $\tau\tau$) differential models across 7 observables despite **mismatched truth-level binnings**: coarser channels scale by SM-cross-section-weighted linear combinations of finer POIs ($\mu_{0\text{--}10}^{4\ell} = w_1\mu_{0\text{--}5} + w_2\mu_{5\text{--}10}$). Explicitly permits **unbounded/negative differential cross-section POIs** to prevent truncation bias in low-stat anticorrelated bins! Also performs PCA SMEFT and quadratic $(\kappa_b, \kappa_c)$ / $(\kappa_t, c_g)$ interpretations.

#### Case 15 — `CMS-SMP-24-012` ([`arXiv:2603.19963`](https://arxiv.org/abs/2603.19963), *JHEP* 2026): Boosted $W\to qq$ Soft-Drop Jet Mass Unfolding & All-Jets $m_W$
- **Tikhonov-Regularized Profile Likelihood Unfolding INSIDE Combine:** Simultaneous 2D ($p_T \times m_{\text{SD}}$) pass/fail binned template fit across 4 Run 2 eras with over-constrained detector binning (2× finer in $p_T$, 5 GeV steps in $m_{\text{SD}}$). QCD multijet background uses **2D Bernstein polynomial pass/fail transfer factors** $R(\hat p_T, \hat\rho_{\text{SD}})$ (orders $n_{p_T}=1\text{--}2$, $n_{\rho}=2\text{--}6$ selected by saturated GoF + F-test!), plus an unconstrained efficiency-conserving pass/fail NP. Adds an explicit **Tikhonov regularization penalty ($\tau = 0.59$)** directly to the NLL (tuned by minimizing average global correlation coefficient and validated for bias/coverage using **500 toy datasets**!), plus saturated GoF ($p > 0.13$).

---

### 2.6 Archetype F: Precision SM Discovery & Mega-Scale Fits (Combine's Scaling Wall)

#### Case 16 — `CMS-TOP-24-007` ([`arXiv:2503.22382`](https://arxiv.org/abs/2503.22382), *Rep. Prog. Phys.* 2025, 153 cites): Observation of Toponium Threshold Excess ($>5\sigma$)
- **3D Binned Template Fit (`m_ttbar × c_hel × c_han`):** High-profile 2025 $>5\sigma$ discovery in Combine ($\sigma(\eta_t) = 8.8^{+1.2}_{-1.4}\text{ pb}$). Heavily stresses **Combine diagnostic workflows**: comparing S+B vs B-only nuisance pulls & constraints (showing B-only strongly pulls EW/top-Yukawa NPs while S+B leaves all pulls within $1\sigma$), **splitting modeling NPs** across 3 $m_{t\bar t}$ regions and angular bins, and repeating fits with generator-difference NPs (`hvq` vs `bb4l`, `Pythia` vs `Herwig`) **completely unconstrained** to disprove over-constraining artifacts.

#### Case 17 — `CMS-SMP-23-002` ([`arXiv:2412.13872`](https://arxiv.org/abs/2412.13872), *Nature* 2026, 146 cites) + `RABBIT` ([`arXiv:2608.26376`](https://arxiv.org/abs/2608.26376), 2026): High-Precision $m_W$ & Why Mega-Scale Precision Left Combine
- **Scale:** 117M $W\to\mu\nu$ events in **$48(\eta)\times 30(p_T)\times 2(q) = 2{,}880$ primary bins** (>3,000 total with CRs) and **>4,000 nuisance parameters** (2,784 efficiency-SF stat + 343 SF syst + 581 veto SF + 384 ABCD polynomial smoothing + 314 muon calibration + 10 SCETlib TNPs; plus 864 helicity-amplitude NPs in the model-independent helicity fit). Yields $m_W = 80\,360.2 \pm 9.9\text{ MeV}$.
- **Why Combine Was Replaced by `RABBIT` (TensorFlow 2 AD):** `SMP-23-002` explicitly states that its statistical engine (`Rabbit`, successor to `CombineTF`) was *"extensively validated against the results of the CMS Combine statistical analysis tool"* (exact NLL/scan agreement), yet had to bypass Combine in production. Quantitative benchmarks in `arXiv:2608.26376` prove why:
  - At $N_{\text{bins}}=1{,}000, N_{\text{syst}}=1{,}024$: **Combine and `pyhf` both exceed the 10-minute timeout**, whereas `Rabbit` finishes in **<10 seconds**.
  - At $N_{\text{bins}}=10{,}000, N_{\text{syst}}=4{,}096$: **Combine and `pyhf` fail to complete**, whereas `Rabbit` finishes in **<1 minute** (and scales to $N_{\text{bins}}=100{,}000$).
  - **Root cause identified in `2608.26376` §5:** `pyhf` suffers from explicit bin-by-bin MC-stat parameters ($+N_{\text{bins}}$ parameters), while **Combine's `text2workspace.py` conversion step and numerical Minuit2 gradients become prohibitively expensive at high $N_{\text{bins}} \times N_{\text{syst}}$**.
- **Advanced Statistical Features Pioneered in `SMP-23-002` / `RABBIT`:** Barlow–Beeston-lite scaled by **1.25×** via bootstrap resampling to cover MC fluctuations in systematic variation templates; symmetric+antisymmetric decomposition of asymmetric templates; **masked channels** for exact post-fit unfolding/cross-section error propagation ($\hat\sigma = \hat\mu\sigma(\hat\theta)$); **global-observable impacts** (orthogonal, quadrature-additive breakdown compatible with ATLAS); and analytic single-step quadratic-likelihood cross-checks ($\hat{\mathbf{x}} = \mathbf{x} + \mathbf{H}^{-1}\mathbf{J}$).

---

### 2.7 Archetype G: High-Bin SUSY, Low-Count LLP ABCD & Multi-Channel BSM Combinations

#### Case 18 — `CMS-SUS-23-003` ([`arXiv:2508.13900`](https://arxiv.org/abs/2508.13900), *PRD* 2025, 16 cites): Compressed-Spectra SUSY Search
- **The Canonical High-Bin `combine-fit` Archetype:** **2,443 bins across 392 categories** (648 CR bins + 1,795 SR bins, 0L/1L/2L/3L across 2016–2018), **~87 externally constrained `lnN`/shape NPs** + **212 unconstrained data-driven `rateParam` normalization/kinematic/flavor scale factors** + **2,443 Barlow–Beeston-lite (`autoMCStats`) bin NPs** ($\approx 2{,}740$ total parameters).
- **Exact Diagnostics & Limits:** Computes per-bin **post-fit $Z_N$ z-scores** (continuity-corrected upper-tail Poisson probability integrated over post-fit Gaussian background uncertainty across all 2,443 bins—the exact diagnostic implemented in `combine-fit`), 8 model-independent "superbin" CLs limits via posterior-covariance toy propagation, and full 2D sparticle mass-plane scans via `AsymptoticLimits` CLs.

#### Case 19 — `CMS-EXO-24-033` ([`arXiv:2511.08212`](https://arxiv.org/abs/2511.08212), *JHEP* 2026, 8 cites): Soft Displaced-Vertex LLP Search
- **Low-Count Multi-Plane Data-Driven Transfer-Factor Counting Fit:** 4 track-multiplicity planes $\times$ 4 $(p_T^{\text{miss}}, S_{xy}^{\text{vtx}})$ regions (ABCD-like CR$\to$SR transfer factors $f_{i\to j}$ implemented cleanly via `rateParam` ratios), with **low observed counts (3 and 5 events in the tightest SRs vs 7.7 and 9.2 expected)**, log-normal signal systematics (10–11% displaced-vertex efficiency from $K_S^0$ sideband fits), background-only GoF $p=0.5$, and multi-year simultaneous CLs limits in Combine.

#### Case 20 — `CMS-B2G-25-003` ([`arXiv:2601.12583`](https://arxiv.org/abs/2601.12583), *JHEP* 2026, 8 cites): Heavy Vector Triplet ($W'/Z'$) Combination
- **Scale & Heterogeneity:** Combines **16 Run 2 resonance searches** spanning leptonic ($Z'\to\ell\ell, \tau\tau$, $W'\to\ell\nu, \tau\nu$), hadronic ($qq, tb, t\bar t$), and bosonic ($VV, VH$ 0/1/2$\ell$, 3D hadronic diboson) channels, mixing unconstrained parametric backgrounds (`U`) and binned MC templates (`B`). Saturated GoF $p \approx 34\%$.
- **Custom 7-POI Non-Universal Coupling `PhysicsModel`:** Parameterizes $(\mu, g_V, g_H, g_{q_{12}}, g_{q_3}, g_{\ell_{12}}, g_{\ell_3})$ for 2D exclusion contours across Models A/B/C and non-universal third-generation quark planes.
- **Critical Asymptotic-vs-Toys Quantitative Benchmark:** Validating the high-mass tails with MC pseudo-experiments (NPs fixed post-fit) reveals that **above 4 TeV in $Z'\to\ell^+\ell^-$ and $W'\to\ell\nu$, `AsymptoticLimits` overestimates exclusion sensitivity by ~15% compared to toys!**

---

### 2.8 Archetype H: B-Physics, Heavy-Ion & External Community / 2026 Ecosystem

#### Case 21 — `CMS-BPH-23-008` ([`arXiv:2506.06152`](https://arxiv.org/abs/2506.06152), *PRL* 2025, 12 cites) & `CMS-BPH-23-001` ([`arXiv:2510.21559`](https://arxiv.org/abs/2510.21559), *PRD* 2025, 11 cites)
- **`BPH-23-008` (Run 3 $D^0\to\mu^+\mu^-$):** Demonstrates that even B-physics rare-decay searches now run **2D unbinned maximum likelihood fits** ($m(D^0) \times \Delta m$) inside Combine with **`RooMultiPdf` discrete profiling** (1st-order Bernstein, power-law, exponential), **mixed `lnN` + Gaussian (`param`) constraints**, signal-injection bias toys (1% bias NP), and **both 90% and 95% CL** (`--cl 0.90` / `0.95`) asymptotic CLs limits cross-checked with background-only toys!
- **`BPH-23-001` ($R(J/\psi)$):** Simultaneous binned fit combining 6 unrolled 2D $(m(\rho_1), m(\rho_2))$ histograms + prior leptonic-$\tau$ distributions, using a shared unconstrained normalization `rateParam` $r_{B_c^+}$ across numerator+denominator while POI $r \propto \mathcal{R}_{J/\psi}$ scales only the signal numerator, plus a compatibility likelihood-ratio test $-2\ln[\mathcal{L}(r)/\mathcal{L}(r_{\text{lep}}, r_{\text{had}})] = 2.06$ ($p=0.15$).

#### Case 22 — `CMS-HIN-21-015` ([`arXiv:2412.15413`](https://arxiv.org/abs/2412.15413), *JHEP* 2025, 48 cites) & `CMS-HIN-24-021` ([`arXiv:2604.27091`](https://arxiv.org/abs/2604.27091), *JHEP* 2026)
- **`HIN-21-015` (UPC PbPb Light-by-Light + ALPs):** Low-count binned acoplanarity shape fit (26 observed vs 12.0 bkg) with `lnN` and `autoMCStats`, combining 2015 + 2018 PbPb runs in Combine to achieve **$6.2\sigma$ asymptotic significance**, plus ALP mass-template `AsymptoticLimits` CLs (while kinematic unfolding remains external in `RooUnfold`!).
- **`HIN-24-021` (Run 3 PbPb 5.36 TeV $t\bar t$):** Binned XGBoost BDT shape fit across $ee, \mu\mu, e\mu \times \{0,1,\ge 2\}\ b$-tags + 2 on-$Z$ CRs, freely floating DY normalization, Barlow–Beeston lite, GoF ($p=10\%$), **$>5\sigma$ significance validated with pseudo-experiments**, impacts, and ratio extraction $R_{t\bar t/\text{DY}}$.

#### Case 23 — External Experiments (`NA64`, `FASER`, `FCC-ee`) & 2026 Software/ML/HS3 Ecosystem
- **`NA64` ([`arXiv:2409.10128`](https://arxiv.org/abs/2409.10128), *PRD* 2024, 45 cites):** CERN SPS fixed-target muon dark-sector search using CMS Combine directly for 2-bin (2 trigger configs) low-background ($B<1$) **90% CL** asymptotic CLs limits.
- **`FASER` ([`arXiv:2607.26195`](https://arxiv.org/abs/2607.26195), *PRL* 2026):** LHC forward-detector first search for quirks with **zero observed events** ($B = 0.046 \pm 0.010$ in 2022–23, $0.082 \pm 0.014$ in 2024, ABCD $N_A = N_B N_C / N_D$), explicitly using **fully frequentist `CLs` (`HybridNew` toys)** inside CMS Combine!
- **`FCC-ee` ([`arXiv:2608.12071`](https://arxiv.org/abs/2608.12071), 2026):** Future $e^+e^-$ collider projection using CMS Combine for a 6-category **unbinned** recoil-mass fit (Crystal Ball + Bernstein) reaching $\sigma(m_H) = 4.0\text{ MeV}$.
- **`CMS-MLG-23-005` ([`arXiv:2502.13047`](https://arxiv.org/abs/2502.13047), *EPJC* 2025, 10 cites):** Trains multiclass neural networks directly against the Fisher-information inverse (Cramér–Rao bound) of a realistic 86-NP Combine binned likelihood (`H→ττ` $e\tau_h$), improving ggH/VBF signal-strength uncertainties by **12% and 16%** when subsequently evaluated in Combine!
- **2026 Statistical Ecosystem White Papers ([`HS3` `2606.01760`](https://arxiv.org/abs/2606.01760), [`AGC+Combine+HS3` `2609.19753`](https://arxiv.org/abs/2609.19753), [`HEP Stats Ecosystem` `2609.19761`](https://arxiv.org/abs/2609.19761), [`IRIS-HEP Blueprint` `2609.19992`](https://arxiv.org/abs/2609.19992)):** Document Combine's 2026 production architecture (`CachingNLL`, `CMSHistSum` giving up to 60% RAM / 40% time reduction, `CMSHistErrorPropagator`, `CascadeMinimizer`), its expansion to `conda-forge` and the ATLAS `StatAnalysis` stack, CMS's CI-enforced CDS/HEPData full-model publication pipeline, and the two main active Combine R&D tracks: **RooFit Clad AD codegen** (10× faster scans/toys once JIT overhead is amortized; analytic Hessians planned for 2026) and **hybrid HS3 JSON support** (allowing datacard `shapes` lines to point to HS3 JSON files, while noting that CMS custom RooFit classes like `CMSHistSum`/`RooMultiPdf` still require HS3 extensions).

---

### 2.9 Compact Cross-Analysis Feature Matrix (23 Deep-Read Case Studies)

| Case / Paper | Domain | Likelihood Type | Scale (Cats / Bins / NPs / POIs) | Primary Combine Methods | Key Advanced Features / Workarounds |
|---|---|---|---|---|---|
| `HIG-21-018` (`2602.18611`) | Higgs Legacy | Binned + Param + Unbinned | 1,951 cats / $>10^4$ params / $\le 97$ POIs | `MultiDimFit`, `AsymptoticLimits` | STXS/$\kappa$/SMEFT PCA, 26 GB RAM, 50k CPU-h, `autoMCStats`, 2HDM 3D grid |
| `HIG-20-011` (`2510.07527`) | HH Combo | Binned + Param | 8 analyses / hundreds NPs / 1–2 POIs | `MultiDimFit`, `AsymptoticLimits` | 3/7/8-sample interference morphing `PhysicsModel`, poly TFs, HEFT |
| `HIG-25-014` (`2602.23991`) | ATLAS+CMS HH | Binned + Param | 10 analyses / multi-k NPs / 1–2 POIs | `MultiDimFit`, `AsymptoticLimits` | Cross-tool ATLAS `HistFactory` + CMS `Combine` RooWorkspace merge |
| `HIG-21-019` (`2409.13663`) | $H\to 4\ell\ m_H,\Gamma_H$ | Unbinned 2D + Binned 3D | 108 unbinned cats + 3 off-shell cats | `MultiDimFit`, `HybridNew` (FC) | DCB⊗BW convolution, **Feldman–Cousins toys**, off-shell interference |
| `HIG-24-007` (`2607.28396`) | $H\to\gamma\gamma\ m_H$ | Binned Parametric | Multi-cat $m_{\gamma\gamma}$ / Voigtian | `MultiDimFit` | **`RooMultiPdf` discrete profiling** (F-test + GoF), Run 1+2 combo |
| `SMP-24-003` (`2504.02958`) | Global SMEFT | Hybrid (`Expt` $\times$ `Simpl`) | 7 CMS + EWPO / 64 ind, 43 PCA POIs | `MultiDimFit`, Toys (coverage) | Multivariate Gaussian block + full cards, **10k-toy Wilks audit** |
| `TOP-23-009` (`2507.17498`) | Top SMEFT | Binned Template | 3 SRs / 100 PDF + ~60 exp NPs / 1–8 POIs | `MultiDimFit`, `GoodnessOfFit` | Quadratic EFT morphing, `autoMCStats`, 1k-toy GoF, secondary minima |
| `EXO-23-004` (`2510.21641`) | Dijet Scouting | Binned Parametric | 14 data eras / 56 free bkg params / 1 POI | `AsymptoticLimits`, `Significance` | Era-splitting workaround for discontinuous $\Delta\text{NLL}$, F-test |
| `HIG-24-014` (`2603.03250`) | Low-Mass $\gamma\gamma$ | Binned Parametric | 4 mass windows W1–W4 / DCB+G / 1 POI | `AsymptoticLimits`, `Significance`, Toys | Piecewise windows, `RooMultiPdf`, **500-toy LEE global significance** |
| `EXO-24-016` (`2606.25840`) | Run 3 $\mu\mu$ LLP | **Unbinned** Parametric | Sliding $\pm 5\sigma$ windows $\times$ cats | `AsymptoticLimits`/CLs, Toys (GoF/bias) | True unbinned + `RooMultiPdf` + F-test + toy GoF + bias toys |
| `EXO-22-026` (`2412.03747`) | Dijet Anomaly | Binned Parametric | 1–3 AD cats / F-test dijet / 1 POI | `AsymptoticLimits`, `Significance` | External binary search inverting ML $\epsilon(\sigma_{\text{sig}})$, bias toys |
| `TOP-23-004` (`2410.23475`) | $t\bar t Z+tZq$ | Binned Template | 3 DNN nodes / 100 PDF NPs / $2N_{\text{bins}}$ POIs | `MultiDimFit`, `FitDiagnostics` | Unregularized response-matrix likelihood unfolding, `autoMCStats` |
| `HIG-23-014` (`2504.17755`) | Run 3 $H\to\gamma\gamma$ | Binned Param + Unfold | $320\times 3\times N_{\text{bin}}$ / 100 PDF NPs | `MultiDimFit` | Simultaneous `RooMultiPdf` ($-2\ln\mathcal{L}_B+N_B$) + unfolding |
| `HIG-23-013` (`2504.13081`) | Diff. Higgs Combo | Binned + Param + Unbinned | 5 analyses / 7 observables / $\le 19$ POIs | `MultiDimFit` | Mismatched-bin linear POI mapping, **negative POIs**, PCA SMEFT |
| `SMP-24-012` (`2603.19963`) | Boosted $W\ m_{\text{SD}}$ | Binned Template | 4 eras $\times$ pass/fail 2D $(p_T, m_{\text{SD}})$ | `MultiDimFit`, `GoodnessOfFit`, Toys | **Tikhonov regularization ($\tau=0.59$)** in NLL, 2D Bernstein TF, 500 toys |
| `TOP-24-007` (`2503.22382`) | Toponium ($>5\sigma$) | 3D Binned Template | $m_{t\bar t}\times 3\times 3$ angular bins | `FitDiagnostics`, `MultiDimFit`, `Sig.` | Pull/constraint audits, split NPs, unconstrained generator checks |
| `SMP-23-002` + `RABBIT` | $m_W$ (Nature) | Binned Template | **3,000+ bins / 4,000+ NPs** / 1 POI | Validated vs Combine; run in **`RABBIT`** | Exceeded Combine scaling wall; 1.25× BB-lite, masked channels, global impacts |
| `SUS-23-003` (`2508.13900`) | Compr. SUSY | Binned Template | **2,443 bins / 392 cats / ~2,740 params** | `AsymptoticLimits`, `FitDiagnostics` | 212 `rateParam`s, `autoMCStats`, per-bin $Z_N$ z-scores, 8 superbins |
| `EXO-24-033` (`2511.08212`) | Soft DV LLP | Multi-bin Counting | 4 planes $\times$ 4 regions (3–5 obs) | `AsymptoticLimits`/CLs, `FitDiagnostics` | Data-driven multi-plane transfer factors (`rateParam`), low counts |
| `B2G-25-003` (`2601.12583`) | HVT Combo | Binned + Parametric | 16 analyses / 7 POIs (non-univ. $g$) | `AsymptoticLimits`, `GoF`, Toys | Saturated GoF ($34\%$), **toys reveal ~15% asymptotic bias $>4\text{ TeV}$** |
| `BPH-23-008` / `23-001` | Rare $D^0$ / $R(J/\psi)$ | **Unbinned 2D** / Binned 2D | 2D $(m,\Delta m)$ / 6 unrolled 2D | `AsymptoticLimits` (90/95%), `MDF` | 2D unbinned + `RooMultiPdf` + `lnN`+Gaussian; shared $r_{B_c^+}$ ratio |
| `HIN-21-015` / `24-021` | PbPb LbL / $t\bar t$ | Binned Template | Low-count acoplanarity / 11 BDT cats | `Significance`, `AsymptoticLimits`, `GoF` | $6.2\sigma$ / $>5\sigma$ discovery (toy-verified), `autoMCStats`, floating DY |
| `NA64` / `FASER` / `FCC-ee` | External Exp. | Counting / ABCD / Unbinned | 2 bins / 0-obs ABCD / 6 unbinned cats | `AsymptoticLimits` (90%), **`HybridNew`** | 0-event **fully frequentist `HybridNew` toys** (FASER); 4 MeV $m_H$ (FCC-ee) |

---

## 3. The Real 80/20 Production Demand Profile (2024–2026) & `combine-fit` v0.3.2 Gap Table

Synthesizing the 408-work citation census (233 official CMS analyses), the 23 full-text case studies, and the 2026 IRIS-HEP/CMS white papers yields a four-tier hierarchy of Combine features ranked by **actual 2024–2026 production prevalence and physics-program criticality**, mapped strictly against the current capabilities of `combine-fit` v0.3.2 ([`combine_fit_baseline.md`](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md)).

### 3.1 Tiered Production Demand Ranking

#### Tier 1 — Universal Production Core (Used by ~75–100% of Analyses)
These primitives form the statistical backbone of CMS (and external counting/shape) workflows. Every production binned analysis depends on them daily:
1. **Binned Poisson template likelihood with multi-channel/multi-era combination** (`bin`/`observation`, `shapes` TH1 histograms, `combineCards.py` semantics): ~75–85% of all CMS analyses (100% of SUS, TOP, SMP, HIN, and most B2G/EXO/HIG).
2. **Normalization & vertical shape-morphing systematics** (`lnN` symmetric & asymmetric, `shape` / `shapeN` vertical template morphing, `gmN`, `lnU`, `param`, `extArg`, `group`): ~100% of analyses.
3. **Analytic Barlow–Beeston-lite MC statistical uncertainties** (`autoMCStats` via `CMSHistErrorPropagator`): Universal across binned template fits (essentially 100% of binned CMS cards; critical for scaling at $N_{\text{bins}} \ge 100$).
4. **Unconstrained normalization & transfer-factor scaling** (`rateParam` numeric & formula expressions for CR$\to$SR background anchoring, ABCD $N_A = N_B N_C / N_D$, pass/fail ratios): ~40–60% of analyses (`SUS-23-003` uses 212 `rateParam`s; `EXO-24-033`, `HIN-24-021`, `BPH-23-001`, `SMP-24-012`).
5. **Asymptotic Profile-Likelihood Inference** (`MultiDimFit` best-fit / `--algo singles` / 1D & 2D `--algo grid` scans; `AsymptoticLimits` $\tilde{q}_\mu$ CLs at 95% and 90% CL with a-posteriori Asimov; `Significance` asymptotic discovery $Z$): ~90%+ of all CMS limits and measurements.
6. **Fit Diagnostics, Pulls, Impacts & Saturated Goodness-of-Fit** (`FitDiagnostics --saveShapes --saveWithUncertainties`, `combineTool.py -M Impacts`, sequential NP-group freezing `--freezeParameters`, `GoodnessOfFit --algo saturated` with frequentist toys, per-bin post-fit $Z_N$ z-scores): Routine CMS review-committee ("pre-approval") checklist across virtually every paper.

#### Tier 2 — Major Physics-Group Workflows (~15–45% of Analyses; Mission-Critical for HIG, EXO, TOP, SMP, BPH)
Any tool aspiring to cover more than pure binned counting/shape searches immediately collides with these four pillars—which collectively span **~45–55% of all 2024–2026 CMS papers**:
1. **Parametric & Unbinned `RooWorkspace` Models** (DCB, Voigtian, Gaussian sums, Bernstein/Chebyshev/Exponential/PowerLaw/Dijet functions, binned-parametric & true unbinned `RooDataSet` likelihoods): Mandatory for **$H\to\gamma\gamma$, $H\to 4\ell$, $H\to\mu\mu$, $H\to Z\gamma$, dijet/dimuon scouting, diphoton/dilepton bump-hunts, BPH rare decays (`BPH-23-008`), and FCC-ee recoil-mass fits** (~30–40% of CMS analyses; 15/25 deep-read papers).
2. **Discrete Profiling / Background Envelope (`RooMultiPdf` + `CascadeMinimizer`)**: Standard CMS methodology for data-driven parametric bump-hunts and diphoton/dimuon/rare-decay fits (`HIG-24-007`, `HIG-23-014`, `HIG-24-014`, `EXO-24-016`, `BPH-23-008`, `HIG-21-018` inputs — ~15–25% of CMS analyses), always paired with penalty terms ($-2\ln\mathcal{L}_B + 2c N_B$, typically $c=0.5$), F-test / GoF selection, and unconstrained floating during statistical-uncertainty extraction.
3. **Multi-POI & Custom `PhysicsModel` Yield Parameterizations + Unbounded/Negative POIs**:
   - Multi-POI STXS & unregularized likelihood unfolding (`PhysicsModel` / `multiSignalModel`: `HIG-21-018` up to 97 POIs, `TOP-23-004`, `HIG-23-013`, `HIG-23-014`).
   - Non-linear / polynomial / quadratic coupling morphing (HH $\kappa_\lambda, \kappa_{2V}$ sample-interference morphing in `HIG-20-011`/`25-014`; $\kappa$-framework loops in `HIG-21-018`; quadratic SMEFT Wilson-coefficient bin scaling in `SMP-24-003`/`TOP-23-009`; HVT 7-POI in `B2G-25-003`; off-shell $\sqrt{\mu\Gamma_H}$ interference in `HIG-21-019`).
   - **Negative / unbounded POI support**: Required in virtually all differential unfolding (`HIG-23-013`), SMEFT Wilson-coefficient scans ($c_i \in (-\infty, \infty)$), and coupling-sign fits ($\kappa_\lambda < 0$, $\lambda_{WZ} < 0$).
4. **Frequentist Toy-Based Inference (`HybridNew` CLs, Feldman–Cousins, LEE Global Significance, Bias & Coverage Toys)**:
   - Low-count / zero-background limits where asymptotics fail (`FASER` 0-event ABCD, `B2G-25-003` high-mass tails $>4\text{ TeV}$ with ~15% asymptotic bias, rare LLP/EXO searches).
   - Physical-boundary Feldman–Cousins intervals (`HIG-21-019` on-shell $\Gamma_H \ge 0$).
   - Global significance / look-elsewhere trials (`HIG-24-014` 500 toys) and signal-injection / quadratic-EFT coverage verification (`SMP-24-003` 10,000 toys, `EXO-24-016`, `EXO-22-026`, `SMP-24-012` 500 toys).
   - *Note:* In our 25 deep-read CMS analyses, **12/25 (48%) ran toys** for at least one of GoF, bias/coverage, LEE, FC, or low-count limits!

#### Tier 3 — Specialized, Frontier & Scaling-Limit Workflows (~1–10% of Analyses; Growing Rapidly for HL-LHC)
1. **Regularized Profile-Likelihood Unfolding (Tikhonov penalty in NLL)**: Used where response-matrix condition numbers are poor (`SMP-24-012` $\tau=0.59$ in Combine; ~2–4% of CMS analyses, while some HIN/SMP/TOP analyses still use external `RooUnfold`/`TUnfold`).
2. **Mega-Scale Binned Fits ($N_{\text{bins}} \ge 10^3, N_{\text{syst}} \ge 10^3$) with AD / GPU Acceleration**: Already breached Combine's limits in `SMP-23-002` ($m_W$, moved to `RABBIT`) and stressed Combine to 26 GB RAM / 50,000 CPU-h in `HIG-21-018`; driving Combine `v11.1.0`/`main`'s Clad AD codegen integration.
3. **Hybrid Full + Multivariate-Gaussian Simplified Likelihoods & HS3 Interoperability**: Used in global EFT combinations (`SMP-24-003` $\mathcal{L}^{\text{expt}}\times\mathcal{L}^{\text{simpl}}$), simplified-likelihood benchmarking (`HIG-21-018` Appendix .13), and emerging HS3 JSON publication/combination pipelines (`2606.01760`, `2609.19753`, `2609.19992`).
4. **Post-Fit Derived-Quantity Propagation ("Masked Channels") & Global-Observable Impacts**: Pioneered by `SMP-23-002`/`RABBIT` for exact unfolding error propagation ($\hat\sigma = \hat\mu\sigma(\hat\theta)$) and quadrature-additive ATLAS-compatible uncertainty breakdowns.
5. **Cross-Experiment Workspace Combination & ML/SBI Integration**: ATLAS `HistFactory` + CMS `Combine` workspace merging (`HIG-25-014`), systematic-aware NN training against binned likelihood Fisher info (`MLG-23-005`), and `RooONNXFunc` / SBI likelihood summing (`2609.19761`).

#### Tier 4 — Legacy / Rarely Used in 2024–2026 Production (<1–2% of Analyses)
1. **Bayesian Methods (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`)**: **0 of 25** deep-read CMS analyses used Bayesian credible intervals (only 2/408 works in abstract search, primarily general/methodological). Frequentist profile likelihood + CLs has achieved near-100% hegemony in LHC Run 2/3.
2. **Non-Saturated Goodness-of-Fit (`--algo KS`, `--algo AD`)**: **0 of 25** deep-read CMS analyses reported KS or Anderson–Darling GoF, vs **10/25 (40%)** using `--algo saturated` (Baker–Cousins).
3. **Exotic Constraint PDFs (`gmM`, `trG`, `unif`, `dFD`, `constr`)**: Virtually absent from 2024–2026 production analyses (nearly all constraints are `lnN`, Gaussian `shape`/`param`, Poisson `gmN`/`autoMCStats`, or flat `rateParam`/`lnU`).
4. **Legacy Method Names & Auxiliary Commands (`MaxLikelihoodFit`, `ProfileLikelihood`, `ChannelCompatibilityCheck`, `HybridNew` Cousins–Highland)**: Superseded by `FitDiagnostics`, `Significance`, `MultiDimFit`, and LHC-style frequentist `HybridNew`.

---

### 3.2 Capability-Gap Table: Real 2024–2026 Production Demand vs. `combine-fit` v0.3.2

Status labels strictly follow the baseline snapshot in [`combine_fit_baseline.md`](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md): `Covered`, `Partial`, `Missing`, or `Intentionally Divergent`.

| Tier | Combine Feature / Production Workflow | 2024–2026 Prevalence & Representative Citations | `combine-fit` v0.3.2 Status | Exact Baseline Detail (`combine_fit_baseline.md`) |
|---|---|---|---|---|
| **T1** | Binned Poisson likelihood + `lnN` (sym/asym), `lnU`, `gmN`, `shape`/`shapeN`/`shapeU`/`shape?` | Universal (~80%+ CMS); `SUS-23-003`, `TOP-24-007`, `HIN-24-021` | **Covered** | Exact Combine v10.3.1 `logKappaForX` asymmetric lnN, multi-bin TH1 via `hep-root`, shape morphing. |
| **T1** | Analytic Barlow–Beeston-lite (`autoMCStats`) + low-threshold per-process Poisson/Gaussian | Universal in binned fits; `HIG-21-018`, `SUS-23-003`, `TOP-23-009` | **Partial** | Closed-form analytic BB-lite & below-threshold per-process params covered; naming `prop_bin*` in `--setParameters`/`--freezeParameters` and `--X-rtd MINIMIZER_no_analytic` differs/stopped. |
| **T1** | `rateParam` (numeric & formula), `extArg`, `flatParam`, `param`, `group` | Very high (~40–60%); `SUS-23-003` (212), `EXO-24-033`, `BPH-23-001` | **Partial** | Supported cleanly for standard cards; `rgx{...}`/`var{...}`/`allConstrainedNuisances` patterns & `nuisance edit` not yet supported. |
| **T1** | `AsymptoticLimits` (CLs $\tilde{q}_\mu$, a-posteriori Asimov, `--cl` 0.95/0.90) | ~65% of CMS analyses + NA64; `SUS-23-003`, `EXO-23-004`, `BPH-23-008` | **Covered** | Matches Combine v10.3.1; solves crossings to $10^{-6}$ (intentionally higher precision than Combine's 0.5% tolerance; refuses degenerate/low-CL edge cases). |
| **T1** | `Significance` (asymptotic $\sqrt{2\Delta\text{NLL}}$, expected Asimov) | ~40–45%; `TOP-24-007`, `HIN-21-015`, `HIN-24-021`, `HIG-25-014` | **Covered** | Matches Combine v10.3.1 (`r ≥ 0`); supports `-t -1 --expectSignal 1`. |
| **T1** | `FitDiagnostics` (B-only & S+B fits, pulls, pre/post-fit shapes & covariances, `--robustHesse`) | Universal pre-approval check; `TOP-24-007`, `SUS-23-003` | **Partial** | Writes `fitDiagnostics*.root` (`tree_fit_*`, `shapes_*`, `total_covar`) & JSON/CSV; omits RooFit objects (`RooFitResult`, `norm_*`, `overall_total_covar`) and `-t -1 --toysFrequentist`. |
| **T1** | Pulls, Nuisance Impacts, NP-group freezing & Per-bin $Z_N$ z-scores | Universal; `SUS-23-003` ($Z_N$), `HIG-21-018` (groups), `HIN-24-021` | **Covered** | Built-in `impacts` (JSON + PDF), `zscores.txt` (Poisson⊗Gaussian), `--freezeParameters`; lacks regex/group freezing via `combine` CLI. |
| **T1** | `GoodnessOfFit --algo saturated` (with `-t N --toysFrequentist`) | ~40% of CMS papers; `TOP-23-009`, `B2G-25-003`, `SMP-24-012` | **Covered** | Full saturated statistic + frequentist toys (`-t N --toysFrequentist`) matching Combine's constraint handling. |
| **T1** | `MultiDimFit` (`singles`, 1D `grid`, best-fit) | ~50%+; `HIG-21-018`, `TOP-23-009`, `HIG-20-011` | **Partial** | Supports 1-POI (`r ≥ 0`) best-fit, `singles`, 1D `grid`; **no multi-POI**, **no negative `r`**, no `--saveNLL`, no 2D grids. |
| **T1** | Multi-start global minimum verification & datacard linting (`ValidateDatacards.py`) | High-value pain point (`TOP-23-009` secondary minima, `SMP-23-002` 10 starts) | **Intentionally Divergent** | `combine-fit` *exceeds* Combine: built-in `--starts N` multi-start finder, autoMCStats secondary-minimum detector, `lint`, and strict `validate` catching silent Combine mis-parses. |
| **T2** | Negative / unbounded POIs (`--rMin < 0`, unbounded differential/EFT POIs) | ~25–35%; `HIG-23-013`, `HIG-20-011` ($\kappa_\lambda$), `SMP-24-003`, `TOP-23-009` | **Missing** | Explicitly refused (`r` kept $\ge 0$); listed in README "Not yet: negative r". |
| **T2** | Multi-POI simultaneous fits & 2D likelihood contours (`-P` / `PhysicsModel`) | ~25–35%; `HIG-21-018` (97 POIs), `TOP-23-004`, `B2G-25-003`, `HIG-20-011` | **Missing** | Single POI `r` only; no `-P` / `PhysicsModel` / `multiSignalModel` / EFT / $\kappa$ / HH interference / unfolding matrix support. |
| **T2** | Parametric shapes & `RooWorkspace` input (DCB, Voigtian, Bernstein, Exp, PowerLaw, Dijet) | ~35–40%; `HIG-24-007`, `EXO-23-004`, `HIG-24-014`, `EXO-22-026` | **Missing** | Only `validate` reads RooWorkspace process integrals via `hep-root`; fitting refuses `RooWorkspace` / parametric shapes. |
| **T2** | Unbinned extended maximum likelihood (`RooDataSet` event-by-event) | ~10–15%; `HIG-21-019`, `EXO-24-016`, `BPH-23-008`, `FCC-ee` | **Missing** | Binned histogram/counting likelihoods only. |
| **T2** | Discrete profiling / envelope method (`RooMultiPdf` + `CascadeMinimizer`) | ~15–25%; `HIG-24-007`, `HIG-23-014`, `HIG-24-014`, `EXO-24-016`, `BPH-23-008` | **Missing** | Explicitly listed as "Not yet: discrete profiling". |
| **T2** | Toy-based frequentist inference (`HybridNew` CLs, Feldman–Cousins, LEE, coverage/bias toys) | ~20–45% across tasks; `FASER`, `HIG-21-019` (FC), `HIG-24-014` (LEE), `B2G-25-003` | **Missing** | Toys supported only for `GoodnessOfFit --algo saturated` and `FitDiagnostics` yield uncertainties; `-M HybridNew` and `-t N` in other methods refused. |
| **T3** | Tikhonov regularization penalty in NLL (regularized unfolding) | ~2–4%; `SMP-24-012` ($\tau=0.59$) | **Missing** | No regularization penalty term in likelihood. |
| **T3** | Hybrid experimental + multivariate-Gaussian simplified likelihood & HS3 I/O | ~3–5% (growing rapidly); `SMP-24-003`, `HS3` (`2606.01760`), `AGC` (`2609.19753`) | **Missing** | Datacard + ROOT TH1 input only; no HS3 JSON or multivariate-Gaussian likelihood blocks. |
| **T3** | Mega-scale ($N_{\text{bins}}, N_{\text{syst}} \gtrsim 10^3$) Hessian-free / AD / GPU optimization | Frontier (`SMP-23-002` / `RABBIT`, `HIG-21-018`) | **Partial** | Rust L-BFGS-B + analytic gradient + dense Newton Hessian fits 456 bins in $<1\text{ s}$ (far faster than Combine), but dense Hessian/inverse scales as $\mathcal{O}(N_{\text{param}}^3)$ vs Krylov HVP in `RABBIT`. |
| **T3** | Global-observable impacts & masked-channel derived-observable propagation | Frontier (`SMP-23-002`, `RABBIT`) | **Missing** | Implements standard Combine profile impacts and post-fit yield propagation, not global-observable impacts or masked channels. |
| **T4** | `GoodnessOfFit --algo KS / AD`, `BayesianSimple` / `MarkovChainMC`, legacy PDFs (`gmM`, `trG`, `unif`, `dFD`, `constr`) | <1–2% in 2024–2026 (0/25 deep-read CMS papers) | **Missing** | Low practical priority; explicitly unimplemented in v0.3.2. |

---

## 4. Synthesis of Physicist-Authored Quirks & Operational Lessons from 2024–2026 Production

Across the 23 full-text case studies and 2026 ecosystem papers, six recurring real-world operational patterns stand out for understanding how Combine is *actually* used (and stressed) in modern HEP:

1. **Silent/Subtle Convergence & Local-Minima Hazards Are Real in Production:** `TOP-23-009` hit secondary local minima in 2D quadratic SMEFT scans; `HIG-21-018` abandoned simultaneous multi-POI quadratic SMEFT and direct 2HDM fits altogether because of local minima and flat directions; `EXO-23-004` had to split its scouting dijet dataset into 14 eras solely to eliminate discontinuous $\Delta\text{NLL}$ curves; and `SMP-23-002` verified every $m_W$ minimum from 10 random starting points.
2. **Asymptotic Breakdown Is Quantified and Non-Negligible:** In high-mass tails (`B2G-25-003` $>4\text{ TeV}$), asymptotics overestimate sensitivity by **~15%**; in quadratic SMEFT (`SMP-24-003`), **29 of 55 WCs** deviate from exact Wilks coverage under 10,000-toy audits; on physical boundaries (`HIG-21-019` $\Gamma_H \ge 0$) and zero-event searches (`FASER` `2607.26195`), toys (`HybridNew` / Feldman–Cousins) remain strictly mandatory.
3. **MC Statistical Uncertainties Are Subtle Beyond Standard `autoMCStats`:** While Barlow–Beeston-lite is universal, `SMP-23-002` discovered via bootstrap resampling that MC statistical fluctuations in *systematic variation templates* cause under-coverage unless BB-lite variances are inflated by **1.25×**, and `HIG-20-011` abandoned event-level HEFT reweighting in boosted $4b$ due to sparse high-$m_{HH}$ simulated events.
4. **Combine's Dominant Scaling Bottleneck Is Workspace Construction + Finite-Difference Gradients:** Both `RABBIT` (`2608.26376`) and the IRIS-HEP Blueprint (`2609.19992`) pinpoint the exact same two ceilings: `text2workspace.py` memory/time blowup (26 GB RAM on `HIG-21-018`; timeout at $N_{\text{bins}} \ge 10^3, N_{\text{syst}} \ge 10^3$) and Minuit2's $\mathcal{O}(N_{\text{param}})$ numerical gradients (~90% of fit time, 50,000 CPU-hours on `HIG-21-018`).
5. **Binned ML Discriminants Have Replaced Raw Kinematic Histograms, Keeping Combine Central:** Nearly two-thirds of recent CMS analyses feed XGBoost/DNN/GNN/ParticleNet/Normalizing-Flow/Anomaly-Detection outputs into standard Combine binned/parametric likelihoods (`SUS-23-003`, `TOP-23-004`, `HIN-24-021`, `EXO-22-026`, `HIG-20-011`, `MLG-23-005`), rather than replacing likelihood fits with end-to-end SBI—making fast, exact profile-likelihood engines even more central through Run 3 and HL-LHC.
6. **Model Publication Is Pivoting from Binary `RooWorkspace` to Declarative JSON (`HS3`) + HEPData:** 92% of deep-read CMS papers archive tabulated results on HEPData and CMS now enforces a CI-validated CDS statistical-model publication pipeline (`2609.19761` §5.1), but binary `RooWorkspace` version lock-in and CMS custom classes (`CMSHistSum`, `CMSHistErrorPropagator`, `RooMultiPdf`) remain the primary barrier motivating Combine's ongoing hybrid HS3 integration.
