# Statistical Software, Methodology, Reinterpretation, HS3 & Competitive Landscape (2024–2026)

> **Study Scope & Anchor:** Researcher 4C report for the CMS Combine Deep-Dive Study. Anchored on modern **CMS Combine** (`v11.1.0`, Sept 2026, and the `v11.1.0 -> main` delta through Nov 2026), surveyed across 2024–2026 literature citing the official Combine paper (`arXiv:2404.06614`, *Comput. Softw. Big Sci.* **8** (2024) 19) and core ecosystem white papers, with an explicit factual baseline comparison against **`combine-fit` v0.3.2**. Strictly Study-phase analysis; no implementation designs.

---

## Executive Summary

Between 2024 and late 2026, the High-Energy Physics (HEP) statistical inference landscape underwent five structural shifts that directly reshape how CMS Combine is benchmarked, serialized, reinterpreted, and challenged by newer software stacks:

1. **Public Statistical Models and the Rise of HS3 (`v0.2`):** Following CMS's December 2023 policy to publish full statistical models (`PoS(ICHEP2024)988`) and ATLAS's `pyhf` JSON + HS3 publications (41+ full models, including 14+ HS3 records on HEPData by mid-2026), the **HEP Statistics Serialization Standard (HS3)** reached formal publication (`arXiv:2606.01760`) with ~8 FTE of multi-year European funding (DFG/DEMOS). However, **Combine `v11.1.0` and `main` still lack a native production HS3 exporter/importer**, leaving published CMS models software-locked to Combine datacards, binary `RooWorkspace` files, and container tags.
2. **Automatic Differentiation (AD) vs. Compilation Latency:** Numerical finite-difference gradients consume up to ~90% of Minuit2 fit time in large RooFit/Combine workspaces (`arXiv:2304.02650`). Combine `v11.1.0`/`main` integrates ROOT's experimental `--nllbackend codegen` (Clad/Clang reverse-mode AD) and adds `ChannelSumNLL` + `RooPower` codegen, yielding up to **10× speedups** in large ATLAS Higgs fits (`arXiv:2609.19992`). Yet **single-fit wall time in Combine can be slower with AD** due to one-off C++ codegen/LLVM JIT compilation overhead, `autoMCStats` (`CMSHistFunc`/`CMSHistSum`/`CMSHistErrorPropagator`) and `RooMultiPdf` remain **broken/unsupported in `codegen`** (explicitly flagged `expectFailure=true` in [testCreateNLL.cxx](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/test/testCreateNLL.cxx#L382-L385)), and direct audit of Combine `main` reveals **four concrete physicist-authored bugs** in the new 2D morphing and parametric-histogram codegen routines.
3. **Binned Precision Fits Outgrowing ROOT/Minuit2:** Mega-combinations like the CMS Run 2 Higgs combination (`CMS-HIG-21-018`, >1,000 histograms, >10,000 parameters, >90 POIs) required **26 GB RAM** for workspace creation and **~2 weeks on a batch system** (`arXiv:2609.19992`), while CMS $m_W$ (>3,000 bins, >4,000 NPs) motivated **RABBIT** (`arXiv:2608.26376`), a TensorFlow 2 + SciPy Krylov-subspace HVP engine that fits $10{,}000$-bin / $4{,}096$-NP models in **<1 minute** and scales to $100{,}000$ bins where Combine, `pyhf` (NumPy/JAX), and 32 GB GPUs all time out or OOM.
4. **Consolidation of a Composable Python/JAX Stack & Reinterpretation Hub:** A unified JAX ecosystem—`pyhf`, `evermore`, `paramore`, `pyhs3`, `everwillow` (JIT-able Optimistix solvers enabling `jax.vmap` over hundreds of toys/scans), and the upcoming `zfit v2`—now competes directly with RooFit/Combine on differentiability, ergonomics, and end-to-end ML integration (`arXiv:2609.19992`, `arXiv:2609.19761`). Meanwhile, reinterpretation has standardized around **`Spey`** (`arXiv:2307.06996`), which powers MadAnalysis 5 v1.11 (`arXiv:2507.08927`) and unifies CMS Simplified Likelihoods (SLv1, SLv2 third-moment, `effective_sigma`), `pyhf`, `Simplify`, and `spey-hs3`.
5. **Unbinned ML/SBI, Systematic-Aware Training, and Autonomous Agents:** New methodology papers systematically expose Combine's structural boundaries—from systematic-aware neural network training (`SANNT`, `CMS-MLG-23-005`) and symbolic regression replacing manual `RooMultiPdf` envelopes (`SymbolFit`), to unbinned ML likelihoods (`GOLLUM`, `Proton Structure NSBI`, `Factorizable Normalizing Flows`) and **HistFactory v2** Gaussian-process systematic surrogates. Tellingly, the 2026 MIT autonomous HEP agent study (`arXiv:2603.20179`) **explicitly forbids** `RooFit`/`RooStats`/PyROOT in favor of `pyhf`/`zfit`/`pixi` for execution, while still using CMS Combine as the external ground-truth validation oracle.

---

## 1. Annotated Deep-Read of Key Software, Reinterpretation & Methodology Papers (2024–2026)

This section synthesizes 19 primary papers (all read verbatim from full-text arXiv HTML / proceedings, alongside Combine `v11.1.0`/`main` source code), organized across five thematic pillars.

### 1.1 HS3, Likelihood Serialization & Public CMS Statistical Models

#### 1. Burgard et al. (Aug 2026) — *HS3: A Descriptive, Interoperable Serialization Standard for Statistical Models in High-Energy Physics* (`arXiv:2606.01760`)
- **Core Contribution:** Defines the formal specification (current target `hs3_version: "0.2"`) of the **HEP Statistics Serialization Standard (HS3)**—a declarative, schema-validated JSON (YAML/TOML-compatible) domain-specific language representing statistical models as acyclic computational DAGs (loop-free, static-single-assignment mappable).
- **Schema Structure:** Eight normative top-level sections plus one strictly non-normative scratchpad: `metadata` (`hs3_version`), `distributions` (PDFs and composite models), `functions` (deterministic expressions/modifiers), `data` (binned, unbinned, point observations), `likelihoods` (bindings pairing distributions with datasets and auxiliary terms), `domains` (product domains / parameter bounds), `parameter_points` (initial, best-fit, and Asimov snapshots), `analyses` (explicit POI, nuisance, and constraint declarations), and `misc` (strictly non-normative metadata).
- **Hybrid Granularity:** Supports both low-level elementary nodes (e.g., `gaussian_dist`, `poisson_dist`, `generic_function`—which expand realistic LHC fits to $\mathcal{O}(10^5)$ lines of JSON) and high-level composite templates, notably `histfactory_dist`, whose syntax deliberately mirrors `pyhf` JSON (`samples`, `modifiers` such as `normfactor`, `normsys`, `histosys`, `staterror`, `shapesys`, `shapefactor`).
- **Implementations & Governance:**
  - **ROOT/RooFit (`RooJSONFactoryWSTool`):** Built into ROOT since `6.36`, ~100% spec coverage, acting as reference implementation.
  - **`pyhs3` (Stark, 2025):** Pure-Python parser transpiling HS3 DAGs via PyTensor to JAX/NumPy; validated numerically against ROOT on the ATLAS $VH \to WW$ statistical model (`arXiv:2503.19420`).
  - **`HS3.jl`:** Julia implementation targeting `BAT.jl` Bayesian inference.
  - **`spey-hs3`:** Reinterpretation plugin exposing HS3 models to `Spey`.
  - **Funding:** Backed by DFG grant 551818918 ("Public Likelihood Combination") and BMFTR ErUM-Data "DEMOS" (~8 FTE over 3 years, explicitly cross-domain beyond HEP).
- **Adoption & Open Gaps:** By mid-2026, ATLAS published **14+ analyses in HS3 format on HEPData** (supported by a dedicated HEPData HS3 badge). Conversely, §V.2 documents persistent interoperability friction: ROOT's exporter exhibits deviations and omissions during `RooFit -> HS3 -> pyhs3` round-trips; `generic_distribution` semantics and parameter naming conventions contain spec ambiguities; and standardized cross-experiment nuisance naming for automated combinations remains unresolved.

#### 2. Feickert & Galli (Mar/Sep 2026) — *IRIS-HEP 2026 Statistical Ecosystem Blueprint White Paper* (`arXiv:2609.19992`)
- **Core Contribution:** Strategic community roadmap surveying performance bottlenecks, AD backends, HS3 interoperability, and the emerging composable JAX statistical stack across ATLAS, CMS, and LHCb.
- **Concrete Combine Scaling Evidence (§5.1):** Documents the CMS Run 2 Higgs combination (`CMS-HIG-21-018`, `arXiv:2602.18611`) involving **>1,000 histograms**, **>10,000 total parameters**, and **>90 POIs**: `text2workspace.py` workspace creation consumed **26 GB RAM**, and the full profile-likelihood scan suite required **~2 weeks on a batch computing system**.
- **AD Reality Check (§3):** Confirms ROOT 6.40 + Clad AD delivers **~10× minimization speedup** on an ATLAS Higgs combination workspace (49 channels, 739 parameters), yet warns that on CMS Combine workspaces (including the 2012 Higgs observation: 102 channels, 672 parameters, mixed analytic + template), one-off C++ codegen/JIT compilation overhead makes a *single* fit slower than `CachingSimNLL`, paying off only when amortized across multi-point scans or toys. Analytic Hessian computation via Clad is targeted for the 2026 ROOT roadmap.
- **Emerging JAX Ecosystem (§4) & HistFactory v2 (§6):** Maps out the modular JAX pipeline (`pyhf`, `evermore`, `paramore`, `pyhs3`, `everwillow`, `statelib`) and introduces **HistFactory v2**, which replaces HistFactory's factorized 3-point ($\pm 1\sigma$) template morphing ansatz with a **Gaussian Process (GP) surrogate** over $\boldsymbol{\alpha} \in \mathbb{R}^{100\text{--}1000}$ (optionally derivative-enhanced) and uses the GP posterior covariance to define correlated MC-statistical nuisance parameters $\gamma_b$. Also highlights a prototype bidirectional `RooFit <-> JAX` NLL bridge (`guitargeek`) enabling JAX/Optax/Optimistix minimization directly on RooFit/Combine workspaces.

#### 3. Galli (Sep 2026) — *Status and Prospects of the HEP Statistical Inference Ecosystem* (`arXiv:2609.19761`)
- **Core Contribution:** Companion state-of-the-art technical review detailing concrete ROOT 6.36–6.40 improvements, CMS Combine packaging modernization, and the convergence of ML with statistical modeling.
- **Key Technical Signals:**
  - **Combine Optimization (`CMSHistSum`):** Replacing legacy `RooAddPdf` / `FastVerticalInterpHistPdf2` stacks with `CMSHistSum` in Combine cuts memory usage by up to **60%** and minimization wall time by up to **40%**.
  - **Distribution Modernization:** Combine broke out of its historical CMSSW-only prison and is now packaged natively on `conda-forge` (`conda install conda-forge::cms-combine`), `pixi` (v10.6.1 / v11.0.0), and remarkably included inside **ATLAS's `StatAnalysis` environment** (since Combine v10.0.0) to support LHC-wide combinations.
  - **`RooONNXFunc` (ROOT 6.40):** Embeds ONNX neural networks directly inside `RooFit` likelihoods with **Clad automatic differentiation** through the network graph—a direct answer to unbinned ML/SBI integration within the ROOT ecosystem.
  - **Ecosystem Fragmentation Contrast (§5):** Notes that ~92% of CMS analyses use Combine as a single unified standard, whereas ATLAS supports ~10 coexisting tools (`TRExFitter`, `quickFit`/`XmlAnaWSBuilder`/`quickStats`, `HistFitter`, `pyhf`, `xRooFit`, etc.) unified via `StatAnalysis`.

#### 4. Galli & Smith (Sep 2026) — *Recent benchmarks in the Analysis Grand Challenge and integration with Combine (and HS3)* (`arXiv:2609.19753`)
- **Core Contribution:** Demonstrates integrating CMS Combine into the IRIS-HEP Analysis Grand Challenge (AGC) columnar Python pipeline (`coffea`/`hist`/`uproot`), prototyping a hybrid HS3-datacard bridge.
- **Technical Mechanism:** Rather than waiting for full native Combine-to-HS3 workspace serialization, the authors extend datacard shape ingestion so standard Combine `shapes` directives point directly to an HS3-formatted JSON file of histograms:
  ```text
  shapes * * all_histograms_fps4_$CHANNEL.json $PROCESS $PROCESS_$SYSTEMATIC
  ```
- **Significance:** Eliminates intermediate `.root` `TH1` serialization between columnar Python analysis frameworks and Combine, while revealing that Combine's core `text2workspace.py` still translates those shapes back into binary `RooWorkspace` C++ objects for fitting.

#### 5. Sekmen / CMS Collaboration (`PoS(ICHEP2024)988`, Jan 2025) & Lange / CMS Collaboration (*EPJ Web Conf.* **337**, 01126 (2025))
- **Core Contribution:** Document CMS's organizational and technical infrastructure for statistical software and open likelihood publication.
- **CMS CAT Group (`EPJ Web Conf. 337, 01126`):** Formalizes the **Common Analysis Tools (CAT)** organization into three pillars: `DPROC` (data processing), `WFLOWS` (workflow orchestration & preservation), and `STATS` (statistical interpretation, centered on Combine).
- **Public Statistical Model Policy (`PoS(ICHEP2024)988`):** Following CMS's December 2023 mandate to publish full statistical models for new analyses, CMS released its landmark 2012 Higgs observation statistical model on CERN Open Data / CDS (`doi:10.17181/c2948-e8875`; 102 channels, 672 parameters) alongside subsequent Run 2/3 analyses on HEPData.
- **Preservation Reality:** Publications consist of CI-validated Combine datacards, binary `.root` workspaces/shapes, exact Combine version tags, and CLI commands executed inside standalone Combine containers. While scientifically faithful, this preserves the **software-locked binary `RooWorkspace` dependency**—external theorists must still run Combine (or parse datacards with tools like `combine-fit`) rather than loading a framework-neutral HS3 JSON.

---

### 1.2 Reinterpretation Ecosystems Consuming Combine & Simplified/Full Likelihoods

#### 6. LHC Reinterpretation Forum — Butterworth, Kraml, Prosper et al. (Apr 2025, `CERN-LPCC-2025-002`, `arXiv:2504.00256`)
- **Core Contribution:** Authoritative community white paper auditing the state of LHC analysis preservation, statistical model publication, and reinterpretation infrastructure.
- **Quantitative Impact & Adoption Gaps:**
  - Analyses publishing reusable recasting/statistical logic receive **+22% to +62% more citations** overall, rising to **+40% to +90% for BSM searches**.
  - Despite this incentive, only **~22% of LHC HEPData records** have corresponding Rivet, MadAnalysis 5, or CheckMATE implementations (245 ATLAS analyses vs. 142 CMS analyses).
  - ATLAS has published **41+ full statistical models** (primarily `pyhf` JSON since 2019, transitioning toward HS3; 14 of 16 SUSY `pyhf` models were directly reused in SModelS/CheckMATE). CMS historically published Simplified Likelihood covariance matrices (`SLv1`/`SLv2`) and began releasing full Combine datacards/workspaces post-2023.
- **Key Critique of Combine in Reinterpretation:** Highlights that full CMS Combine workspaces often embed custom C++ PDFs (`RooMultiPdf`, `FastVerticalInterpHistPdf2`, `CMSHistFunc`, custom splines) and binary ROOT serialization that non-CMS frameworks cannot natively parse without installing the full Combine C++/ROOT stack, creating a steep barrier compared to ATLAS's pure-JSON `pyhf` payloads.

#### 7. Araz (*SciPost Phys.* **16** (2024) 032, `arXiv:2307.06996`) — *Spey: smooth inference for reinterpretation studies* & Araz, Fuks, Goodsell, Murphy (EPJC 2026, `arXiv:2507.08927`) — *Deciphering compressed electroweakino excesses with MadAnalysis 5*
- **Core Contribution:** Establishes **`Spey`** as the de facto backend-agnostic Python inference hub for HEP reinterpretation (via Python `entry_points` plugin auto-discovery), and demonstrates its full production adoption inside **MadAnalysis 5 v1.11**.
- **Exact Likelihood Formulations Implemented in `Spey`:**
  - **Uncorrelated / Correlated Gaussian Background (CMS SLv1, `CMS-NOTE-2017-001`):**
    $$\mathcal{L}(\mu, \boldsymbol{\theta}) = \left[\prod_{i=1}^{N_{\text{bins}}} \mathrm{Poiss}\!\left(n^i \mid \mu n_s^i + n_b^i + \theta^i\right)\right] \mathcal{N}\!\left(\boldsymbol{\theta} \mid \mathbf{0}, \Sigma\right)$$
  - **Third-Moment Expansion (CMS SLv2, `arXiv:1809.05548`):** Incorporates asymmetric background uncertainties via a skew-normal/quadratic shift $n_b^i + A_i + B_i \theta_i + C_i \theta_i^2$ with covariance $\rho$ derived from third moments $m^{(3)}_i$.
  - **Effective Variance (`default_pdf.effective_sigma`):** Replaces the polynomial expansion with an asymmetric bin-wise variance $\sigma_{\text{eff},i}^2(\theta_i) = \sigma_i^+ \sigma_i^- + (\sigma_i^+ - \sigma_i^-)\theta_i$ (Barlow's variable-width Gaussian) inside the multivariate normal constraint, avoiding non-monotonic turn-overs of quadratic SLv2 at large $|\theta|$.
  - **Cross-Backend Combination (`UnCorrStatisticsCombiner`):** Multiplies independent statistical models across arbitrary backends ($\mathcal{L}'_{\text{indep.}}(\mu) = \prod_i \mathcal{L}_i(\mu, \boldsymbol{\theta}_i)$), optionally paired with the `pathfinder` overlap-removal algorithm weighted by $w_i = -\log[\mathcal{L}_i(1,\hat{\boldsymbol{\theta}}_1)/\mathcal{L}_i(0,\hat{\boldsymbol{\theta}}_0)]$.
- **Quantitative Accuracy Benchmarks (CMS-SUS-20-004 & CMS-SUS-19-006):**
  - On `CMS-SUS-20-004`, the symmetric correlated Gaussian (`SLv1`) overestimates the exclusion contour by **~80 GeV**; CMS's `SLv2` third-moment expansion halves the discrepancy to **~40 GeV**; `effective_sigma` reproduces the full Combine limit to within **a few GeV** across most of the plane—though `effective_sigma` is case-dependent and **underestimates $\mu_{95}^{\text{obs}}$ by 18%** at one skewed benchmark point where SLv2 is accurate to **3%**.
  - Combining full `pyhf` (`ATLAS-SUSY-2018-31`) with `effective_sigma` (`CMS-SUS-19-006`) extends MSSM squark mass reach by up to **100 GeV** and tightens the expected cross-section upper limit by **26%**.
- **MadAnalysis 5 v1.11 Integration (`arXiv:2507.08927`):** MA5 completely outsourced statistical limit-setting to `spey` and `spey-pyhf` (plus `pyhf.simplify` via `simplify-hep`), simultaneously switching from a-priori toy-based limits to **asymptotic a-posteriori** $CL_s$ calculations to match ATLAS/CMS Combine conventions.

#### 8. Altakach et al. (*JHEP* **11** (2024) 074, `arXiv:2409.12942`) — *SModelS v3: Going Beyond $\mathbb{Z}_2$ Topologies*
- **Core Contribution:** Rewrites SModelS around a general graph-based topology engine covering **125 ATLAS and CMS searches** (including 12 non-$\mathbb{Z}_2$ resonant/RPV/LLP searches), integrating full `pyhf` JSONs and CMS simplified covariance matrices for cross-experiment likelihood combinations.
- **Statistical Machinery & Runtime:**
  - Consumes ATLAS `pyhf` patchsets directly from HEPData, introducing `includeCRs = True` to model signal leakage into control regions and `signalUncertainty` (implemented as a `pyhf` correlated shape modifier—e.g., 22% required in `ATLAS-SUSY-2018-16` to match the official curve), plus explicit dictionary region-name mapping (`jsonFiles`) to fix mismatches between paper SR names and `pyhf` JSON channel names (Appendix A.2–A.3).
  - For CMS (`CMS-EXO-20-004` monojet), SModelS consumes the published simplified covariance matrix rather than a full Combine workspace.
  - **Compute Scaling (2MDM 18k-point scan, single CPU):** **~2 s/point** without SR combination, **~26 s/point** combining SRs, and **~5 min/point** when combining full `ATLAS-SUSY-2018-22` (`pyhf`) + `CMS-EXO-20-004` (covariance), extending expected $m_{Z'}$ reach by 100–200 GeV while leveling out $3\text{--}4\sigma$ CMS vs. $2.5\sigma$ ATLAS over-fluctuations.

#### 9. Vami (Nov 2026) — *Constraints on quirks from a Geant4-based reinterpretation of the CMS search for heavy stable charged particles* (`arXiv:2611.10273`)
- **Core Contribution:** One of the earliest external phenomenological reinterpretations directly consuming **CMS's newly published public Combine datacards** from HEPData (`CMS-EXO-18-002`) via a standalone Combine build.
- **Validation & UX Lesson:** Reproduces official CMS $\tau'$ HSCP limits to within **11%** across the mass plane by injecting newly simulated quirk signal templates into the published Combine datacard. Demonstrates that standalone CMS Combine releases (`conda`/container) *do* enable faithful external reinterpretation—but only when the user is willing to orchestrate a full ROOT/Combine environment rather than a lightweight Python/Rust tool.

---

### 1.3 Automatic Differentiation & High-Performance Likelihood Engines

#### 10. Singh, Rembser, Moneta, Lange, Vassilev (*EPJ Web Conf.* **295**, 06014 (2024), `arXiv:2304.02650`) — *Automatic Differentiation of Binned Likelihoods With RooFit and Clad*
- **Core Contribution:** Introduces the code-squashing + **Clad** (Clang compiler plugin) reverse-mode AD architecture inside ROOT/RooFit (`EvalBackend("codegen")`), forming the engine behind Combine's `--nllbackend codegen`.
- **Architecture:** Instead of traversing RooFit's virtual-dispatch `RooAbsArg` expression tree per function call (or differentiating via $2N_{\text{par}}$ finite differences, which accounts for **up to ~90%** of Minuit2 fit time), RooFit flattens the computation graph into a single loop-optimized C++ function (`RooFuncWrapper`), passes it to Clad to synthesize a reverse-mode gradient function at runtime via Cling/LLVM JIT, and passes exact analytic gradients directly to Minuit2.
- **Benchmark:** On synthetic HistFactory binned models scaling to **1,000 parameters**, RooFit + Clad achieves a **5.5× speedup** over numerical-gradient Minuit2, with gradient cost becoming nearly $\mathcal{O}(1)$ relative to a single forward NLL pass rather than $\mathcal{O}(N_{\text{par}})$.

#### 11. Walter & Long (Aug 2026) — *Efficient binned profile likelihood minimization for precision measurements with RABBIT* (`arXiv:2608.26376`)
- **Core Contribution:** Presents **RABBIT**, an open-source TensorFlow 2 + SciPy high-performance binned profile-likelihood minimizer born out of the CMS $W$-boson mass measurement (`CMS-SMP-23-002`, *Nature* **645** (2025) 60; >3,000 bins, >4,000 nuisance parameters).
- **Algorithmic Innovation:**
  - Combines exact reverse-mode AD gradients $\mathbf{J} = \nabla_{\mathbf{x}} \text{NLL}$ with **exact Hessian-Vector Products (HVPs)** $\mathbf{H}\mathbf{v} = \nabla_{\mathbf{x}}(\nabla_{\mathbf{x}}\text{NLL} \cdot \mathbf{v})$ inside a **Krylov-subspace Newton-CG trust-region** optimizer (`scipy.optimize.minimize(..., method="trust-ncg")`), avoiding both $\mathcal{O}(N^2)$ Hessian assembly per iteration and Minuit2's finite-difference bottlenecks.
  - Supports a deterministic **1-step linearized quadratic mode** ($\hat{\mathbf{x}} = \mathbf{x}_0 + \mathbf{H}^{-1}\mathbf{J}$ for rapid closure/impact scans) and implements **global observable impacts** following Pinto et al. (*EPJC* **84** (2024) 593, `arXiv:2307.04007`), yielding true orthogonal uncertainty components that add in quadrature—remedying the well-known non-additivity of Combine's standard profile-likelihood impacts.
- **Scaling Benchmarks (1 sig + 4 bkg, log-normal + BB-lite, 10-min timeout, dual AMD EPYC 9654/9965 1.5 TB RAM & Tesla V100 32 GB):**
  - **Small models ($N_{\text{bins}}, N_{\text{syst}}$ small):** All tools complete in <10 s, with **Combine fastest** (lowest framework startup overhead).
  - **$N_{\text{bins}} = 1{,}000,\; N_{\text{syst}} = 1{,}024$:** **RABBIT finishes in <10 s**; both Combine and `pyhf` (NumPy+Minuit and JAX+L-BFGS) **exceed the 10-minute timeout**.
  - **$N_{\text{bins}} = 10{,}000,\; N_{\text{syst}} = 4{,}096$:** **RABBIT finishes in <1 min**; standard tools fail to complete.
  - **$N_{\text{bins}} = 100{,}000$:** **Only RABBIT completes** (`text2workspace` prohibits Combine scaling; `pyhf` explodes with $N_{\text{bins}}$ explicit Barlow-Beeston parameters; V100 32 GB GPU OOMs beyond $N_{\text{syst}} = 2{,}048$).

#### 12. PyHEP.dev 2024 Workshop Report (`arXiv:2410.02112`) & Modern Differentiable Stack (`evermore`, `everwillow`, `cabinetry`, `relaxed`/`neos`, `zfit`)
- **Core Contribution:** Documents community consensus around Pythonic, composable, hardware-accelerated statistical libraries as alternatives to monolithic C++/ROOT fitters:
  - **`evermore` (Fackeldey et al.):** Pure-JAX + Equinox PyTree library for differentiable binned likelihoods explicitly offering **CMS Combine modifier parity** (`VerticalTemplateMorphing`, `AsymmetricExponential` matching Combine's piecewise exponential/linear interpolation, `evm.staterror.StatErrors` for Barlow-Beeston, and dedicated *"evermore for CMS"* guides).
  - **`everwillow` (Aly, 2026) & `statelib`:** Provides pure-JAX minimizers (`BFGS`, `L-BFGS`, `MIGRAD`, `SIMPLEX`) built on **Optimistix**, allowing the *entire minimization loop* to be `jax.jit`-compiled and vectorized via `jax.vmap` over hundreds of toys or profile-likelihood scan points simultaneously—eliminating Python-to-C++ `iminuit` callback overhead. `statelib` provides a unified PyTree state abstraction merging models across `evermore`, `pyhf`, `paramore`, and `pyhs3`.
  - **`cabinetry` (Held):** Declarative YAML steering layer over `pyhf`, `uproot`, `awkward`, and `hist` ("more library, less framework"), serving as the Pythonic counterpart to ATLAS's `TRExFitter` with automated pre-/post-fit templates, pull/impact plots, and blinding workflows.
  - **`gradhep/relaxed` & `neos` (Simpson & Heinrich, `arXiv:2203.05570`):** Differentiable relaxations of discrete HEP operations (KDE soft-binning, smooth cuts, differentiable asymptotic $CL_s$ via implicit differentiation through fixed-point profile fits) enabling end-to-end sensitivity optimization in JAX.
  - **`zfit` (Eschle et al.):** Scikit-HEP's modular unbinned/binned model-building library (paired with `iminuit`, `hepstats`, `mplhep`), supporting HS3 (`zfit.hs3.dumps`/`loads`) and currently executing a strategic rewrite from TensorFlow (`v0.2x`) to **JAX (`zfit v2`)** (`arXiv:2609.19992`).
  - **IR Serialization Debate (`arXiv:2410.02112`):** Considered serializing compiled likelihood graphs via MLIR/StableHLO or LLVM IR for zero-translation execution, concluding it is orthogonal to HS3 (which prioritizes human readability and physics semantics over opaque compiler IR).

#### 13. Abasov et al. (*Moscow Univ. Phys. Bull.*, Oct 2025, `arXiv:2510.11637`) — *StatTestCalculator: A New General Tool for Statistical Analysis in High Energy Physics*
- **Core Contribution:** Introduces `StatTestCalculator` (`STC`), a lightweight pure-Python package implementing asymptotic and toy-MC profile likelihood test statistics ($q_0, q_\mu, \tilde{q}_\mu$) for rapid sensitivity studies and neural-network hyperparameter sweeps.
- **Combine Validation & Critique:** Benchmarks both asymptotic and **non-asymptotic (toy MC) coverage** directly against CMS Combine, confirming numerical agreement while highlighting Combine's heavy workspace-building friction and slow startup when embedded inside fast Python ML optimization loops.

---

### 1.4 Recent Statistical Methodology Papers Citing Combine (2024–2026)

#### 14. CMS Collaboration (`CMS-MLG-23-005`, *EPJC* 2025, `arXiv:2502.13047`) — *Development of systematic uncertainty-aware neural network trainings for binned-likelihood analyses at the LHC* (SANNT)
- **Core Contribution:** First realistic LHC demonstration of **Systematic-Aware Neural Network Training (SANNT)** for both binary and **7-class multiclass** STXS measurements, validated directly through full **CMS Combine** fits with **86 systematic shape/normalization uncertainties** in $H \to \tau\tau$.
- **Exact Formulation:**
  - Minimizes the expected POI uncertainty derived from the inverse binned Fisher information matrix evaluated on an Asimov dataset:
    $$L_{\text{SANNT}} = \Delta r_s = \sqrt{\left(F^{-1}\right)_{r_s r_s}}$$
  - Replaces non-differentiable hard histogramming with a straight-through piecewise-linear bin-local backward pass $\mathcal{B}_i$ (exact hard counts in the forward pass, smooth gradients in the backward pass).
  - Solves multiclass label-permutation collapse via Cross-Entropy pre-training ($\mathrm{CE}'_{\min}$) plus a Lagrange-multiplier constraint with trainable multiplier $\omega_\lambda$:
    $$L_{\text{SANNT}}^{\text{mult.}} = \sum_s \Delta r_s + \omega_\lambda \left(\mathrm{CE}' - \mathrm{CE}'_{\min}\right)$$
- **Results Validated in Combine:** Unbiased across 100 random initializations; reduces total expected uncertainty by **25%** in binary classification, **15%** for inclusive $r_{\text{inc}}$ (${}^{+0.42}_{-0.40}$ vs. ${}^{+0.49}_{-0.47}$), **12%** for $r_{\text{ggH}}$ (${}^{+0.71}_{-0.68}$ vs. ${}^{+0.81}_{-0.77}$), and **16%** for $r_{\text{qqH}}$ (${}^{+0.73}_{-0.67}$ vs. ${}^{+0.85}_{-0.81}$). Demonstrates why modern analyses increasingly require differentiable likelihood surrogates coupled to Combine's downstream inference.

#### 15. Benato et al. (`HEPHY-ML-25-01`, *PRD* 2025, `arXiv:2505.05544`) — *GOLLUM* & Barrué et al. (`MBI-CMS-26-01`, *JHEP* 11 (2026) 072, `arXiv:2604.13157`) — *Proton Structure from Neural Simulation-Based Inference at the LHC*
- **Core Contribution:** Establish a "refinable" unbinned Neural Simulation-Based Inference (NSBI) formalism incorporating correlated non-factorizable systematic uncertainties, demonstrated on the FAIR-HUC $H \to \tau\tau$ benchmark (`GOLLUM`, tied 1st place) and gluon PDF extraction from detector-level $t\bar{t}$ events (`MBI-CMS-26-01`).
- **Exact Formulation (`GOLLUM`):**
  - Parameterizes per-process systematic differential cross-section ratios via a non-factorizable log-quadratic polynomial whose coefficients are neural networks $\hat{\Delta}_{p,A}(\boldsymbol{x})$:
    $$\log \frac{\mathrm{d}\sigma_p(\boldsymbol{x}\mid \boldsymbol{\nu}_{\text{calib}})}{\mathrm{d}\sigma_p(\boldsymbol{x}\mid \mathbf{0})} = \nu_A \hat{\Delta}_{p,A}(\boldsymbol{x}), \qquad \nu_A = \{\nu_{\text{tes}}, \nu_{\text{jes}}, \nu_{\text{met}}, \nu_{\text{tes}}^2, \nu_{\text{jes}}^2, \nu_{\text{met}}^2, \nu_{\text{tes}}\nu_{\text{jes}}, \nu_{\text{jes}}\nu_{\text{met}}, \nu_{\text{tes}}\nu_{\text{met}}\}$$
  - Solves the unbinned normalization-integral bottleneck and floating-point cancellation near $(\mu,\boldsymbol{\nu})=(1,\mathbf{0})$ via **Cross-Section Interpolation (CSI)**: separates analytically known terms using `numpy.expm1` and interpolates $\mathrm{CSI}_p(\boldsymbol{\nu}_{\text{calib}}) = \sum w_i \hat{g}_p(\boldsymbol{x}_i)(\hat{S}_p(\boldsymbol{x}_i|\boldsymbol{\nu}_{\text{calib}})-1)$ on a 6,561-point 3D quintic spline.
  - **Calibration & Coverage:** Removing isotonic regression calibration induces a massive **0.3–0.4 bias on $\hat{\mu}$**. With calibration, `GOLLUM` narrows the $1\sigma$ interval from $\mu = 1.00 \pm 0.21$ (binned) to **$1.00 \pm 0.17$** (**20% gain**, raising $\mu=0$ exclusion from **$3.6\sigma \to 4.8\sigma$**), tightens `jes` impact from **11.5% $\to$ 4%**, and validates nominal $1\sigma$/$2\sigma$ coverage across **$5\times 10^4$ toys**.
- **PDF NSBI (`arXiv:2604.13157`):** Represents the gluon PDF via $N=7$ Proper Orthogonal Decomposition (POD) modes (preserving DGLAP evolution and momentum sum rules to $\le 0.5\%$) and applies **PCA rotation + pruning of quasi-flat directions** ($N_{\text{eff}}$) to prevent numerical fit instability—achieving an average **~2× precision improvement** ($\delta g_{\text{unbin}}/\delta g_{\text{bin}} \in [0.3, 0.7]$) over binned fits. Explicitly calls for collaborations to release ML-parametrized unbinned likelihoods (which standard Combine datacards cannot natively encode).

#### 16. Valsecchi, Donegà, Wallny (Feb 2026) — *Profiling systematic uncertainties in Simulation-Based Inference with Factorizable Normalizing Flows* (`arXiv:2602.13184`)
- **Core Contribution:** Elevates unbinned profiling from scalar POIs to an entire **Distribution of Interest (DoI)**—an invertible neural transformation $T_\phi^{\hat{\nu}} \circ T_\psi(\nu)$ mapping reference simulation to data—with linearly scaling systematic profiling via **Factorizable Normalizing Flows (FNF)**.
- **Key Methodological Advances:**
  - **Amortized Profiling:** Step 1 fits nominal $(T_\phi, \hat{\nu})$ across $K$ Poisson-bootstrap ensembles combined via a **bagged ensemble-averaged likelihood** $L_{\text{ens}}(\nu)$ (folding training/finite-sample statistical uncertainty directly into the likelihood contour without ad-hoc Gaussian variance inflation). Step 2 freezes $T_\phi$ and trains a single shared residual flow $T_\psi(\nu)$ amortized across a Gauss-Legendre quadrature grid over $\nu$.
  - **Orthogonal Nuisance Decomposition:** Extracts the exact Hessian of $-\ln L_{\text{ens}}(\nu)$ via AD at $\hat{\nu}$; eigen-decomposition isolates orthogonal systematic deformation modes.
  - **Critical Empirical Coverage Finding (§4.3.4):** On independent toys at strong simultaneous nuisance pulls $(\nu_{\text{shift}}, \nu_{\text{squeeze}}) = (0.5, -0.5)$, the purely factorized systematic model suffered severe **under-coverage ($17/40 = 42\%$ at $\Delta\chi^2 \le 2.30$)**—traced *not* to variance miscalibration (bias-corrected coverage was 70%/95%), but to a **central-value bias** caused by omitting the bilinear cross-term $\nu_{\text{shift}}\nu_{\text{squeeze}}$. Enabling pairwise correlated cross-terms in the input flow eliminated the bias and restored **77/100 (77%) coverage** at the nominal Wilks threshold—a direct quantitative warning against factorized $\pm 1\sigma$ morphing approximations in standard HistFactory/Combine models when large correlated pulls occur!

#### 17. Mohr et al. (Jan 2026) — *An Optimal Observable Machine for reinterpretable measurements in high-energy physics* (`arXiv:2601.08813`)
- **Core Contribution:** Proposes the **Optimal Observable Machine (OOM)**, an end-to-end differentiable unfolding-aware and systematic-aware neural network pair $(\Phi_g, \Phi_d)$ learning a generator-level observable directly suitable for regularized unfolding and downstream reinterpretation.
- **Mechanism:** Penalizes systematic response-matrix variations directly in the loss via $\lambda \exp\!\left[\sum_\alpha \chi^2(x_{\mathcal{O},\alpha}, x_{\mathcal{O},0})\right]$, explicitly trading off raw detector-level discrimination against unfolding stability and systematic robustness (demonstrated on toponium $t\bar{t}$ threshold physics). Bridges the gap between detector-level Combine/ML fits (which are hard to reinterpret) and particle-level unfolded differential cross sections.

#### 18. Tsoi et al. (*Comput. Softw. Big Sci.* 2025, `arXiv:2411.09851`) — *SymbolFit: Automatic Parametric Modeling with Symbolic Regression*
- **Core Contribution:** Automates empirical background/signal functional-form discovery for bump hunts via genetic-programming symbolic regression (`PySR`) coupled with nonlinear least-squares re-optimization (`LMFIT` ROF), outputting ensembles of closed-form analytical expressions with full parameter covariance matrices.
- **Critique of Gaussian Process Regression (GPR) vs. Discrete Profiling:** Explicitly argues against GPR as a replacement for Combine's discrete profiling (`RooMultiPdf`), citing GPR's **$\mathcal{O}(n^3)$ computational complexity**, kernel-hyperparameter sensitivity, and Bayesian-to-frequentist integration friction with LHC profile-likelihood workflows. Because `SymbolFit` produces closed-form analytic functions with uncertainties, multiple random-seed candidates drop **directly into Combine's `RooMultiPdf` discrete profiling envelope** (demonstrated on five real CMS HEPData spectra: dijet, high-mass diphoton, trijet, paired-dijet, and high-mass dimuon, matching or beating CMS's hand-crafted 4-parameter dijet function $f(x) = p_0(1-x)^{p_1}/x^{p_2+p_3\ln x}$).

#### 19. Moreno et al. (MIT, Mar 2026) — *AI Agents Can Already Autonomously Perform Experimental High Energy Physics* (`arXiv:2603.20179`)
- **Core Contribution:** Demonstrates an autonomous multi-agent HEP analysis framework (`JFC`, driven by Claude Opus 4.8 / Codex / Fable) reproducing five LEP/ALEPH measurements and the CMS Run 1 Open Data $H \to \tau^+\tau^-$ ($\mu\tau_h$) measurement end-to-end with mandatory human unblinding gates.
- **Stark UX & Ecosystem Signal (Table 1 & §4.2):**
  - The agent environment specification **explicitly mandates** modern Python/Scikit-HEP tools (`uproot`, `hist`, `pyhf`, `zfit`, `pixi`) and **explicitly forbids** `RooFit`, `RooStats`, and PyROOT due to brittle C++/Python bindings, opaque failure modes, and environment friction.
  - Yet for scientific validation, the authors independently rebuilt the agent's CMS $H \to \tau^+\tau^-$ statistical model ($\hat{\mu} = 1.20 \pm 1.13$ on $11.5\text{ fb}^{-1}$ Open Data, matching published $\mu = 1.01 \pm 0.41$ within $0.16\sigma$) inside **CMS Combine**, confirming point-by-point numerical equivalence.
  - Also exposes a revealing statistical-tooling hazard: the agent's initial in-house goodness-of-fit code silently reported $p \approx 0.99$ for every fit until replaced with the standard saturated-model test ($p = 0.065$), underscoring why battle-tested, transparent diagnostics (like Combine's saturated GoF and `combine-fit`'s built-in `lint`/`validate`/`zscores`) remain indispensable.

---

## 2. Interoperability & Standards Map (2025–2026)

### 2.1 The Emerging HEP Statistical Serialization Topology

```mermaid
flowchart TD
    subgraph Producers["Analysis & Modeling Frontends"]
        direction LR
        AGC["Columnar Python / AGC\n(coffea, hist, cabinetry)"]
        CMSSW["CMS Analysis Frameworks\n(CombineHarvester, CMSSW)"]
        ATLAS["ATLAS Fitters\n(TRExFitter, XmlAnaWSBuilder)"]
        SBI["Unbinned ML / SBI\n(GOLLUM, FNF, ONNX)"]
    end

    subgraph Formats["Serialization & Exchange Standards (2025-2026)"]
        DC["CMS Combine Datacard (.txt)\n+ TH1 / RooWorkspace (.root)"]
        RW["Binary RooWorkspace (.root)\n[Software-Locked C++]"]
        PYHFJSON["pyhf JSON + Patchsets\n(HistFactory Pure JSON)"]
        HS3["HS3 v0.2 JSON / YAML\n(Descriptive DAG + histfactory_dist)"]
        SL["Simplified Likelihoods\n(SLv1 Cov, SLv2 3rd-Mom, eff_sigma)"]
    end

    subgraph Engines["Inference, Preservation & Reinterpretation Engines"]
        COMB["CMS Combine v11.1.0 / main\n(CachingSimNLL / RooFit Clad AD)"]
        CFIT["combine-fit v0.3.2 (Rust)\n(Zero-ROOT Datacard Engine)"]
        ROOTHS3["ROOT 6.36-6.40\n(RooJSONFactoryWSTool + RooONNXFunc)"]
        JAXSTACK["JAX Stack\n(pyhf, evermore, pyhs3, everwillow, zfit v2)"]
        RABBIT["RABBIT\n(TF2 AD + Krylov HVPs)"]
        REINT["Reinterpretation Hub\n(Spey, SModelS v3, MadAnalysis 5, Simplify)"]
    end

    CMSSW --> DC
    CMSSW --> RW
    AGC -->|"Hybrid shapes JSON (2609.19753)"| DC
    AGC --> PYHFJSON
    ATLAS --> RW
    ATLAS --> PYHFJSON
    ATLAS -->|"14+ HEPData records"| HS3
    SBI -->|"RooONNXFunc (ROOT 6.40)"| ROOTHS3

    DC -->|"text2workspace.py"| RW
    DC -->|"Native parse (hep-root)"| CFIT
    DC -->|"Custom Combine build (2611.10273)"| COMB
    RW --> COMB
    RW <-->|"RooJSONFactoryWSTool\n(partial custom-class coverage)"| HS3
    PYHFJSON <-->|"histfactory_dist parity"| HS3
    PYHFJSON -->|"Simplify / pyhf.simplify"| SL
    RW -->|"Manual covariance/3rd-mom export"| SL

    HS3 --> ROOTHS3
    HS3 -->|"pyhs3 -> PyTensor -> JAX"| JAXSTACK
    HS3 -->|"spey-hs3"| REINT
    PYHFJSON --> JAXSTACK
    PYHFJSON --> REINT
    SL --> REINT
    DC -->|"Conversion script"| RABBIT
```

### 2.2 Status of Core Standards & How Combine `v11.1.0`/`main` Interacts with Them

1. **HS3 (`v0.2`, `arXiv:2606.01760`):**
   - **Strengths:** Human-readable, schema-validated, decoupled from ROOT/C++ ABI drift, endorsed across ROOT, Scikit-HEP, ATLAS, Julia (`HS3.jl`), and `Spey`, with dedicated HEPData badge support and multi-year DFG/DEMOS funding.
   - **Combine Interaction (Critical Gap):** Neither Combine `v11.1.0` nor `main` provides a native production `text2hs3` or `workspace2hs3` workflow. While ROOT's `RooJSONFactoryWSTool` serializes standard `RooFit`/`HistFactory` objects, **Combine's core custom C++ classes (`CMSHistFunc`, `CMSHistSum`, `CMSHistErrorPropagator`, `AsymPow`, `ProcessNormalization`, `FastVerticalInterpHistPdf2`, `RooMultiPdf`, `RooParametricHist`) lack complete normative HS3 mappings**. The closest Combine integration to date is the **AGC hybrid prototype** (`arXiv:2609.19753`), which reads input histograms from an HS3 JSON inside a traditional Combine datacard rather than exporting the full Combine statistical model to HS3.
2. **CMS Public Statistical Models on HEPData / CDS (`PoS(ICHEP2024)988`):**
   - CMS publishes CI-verified Combine datacards + `.root` shape/workspace files + explicit Combine version tags and CLI scripts (starting with the 2012 Higgs observation `doi:10.17181/c2948-e8875`).
   - Packaging Combine on `conda-forge` (`cms-combine`), `pixi`, and ATLAS `StatAnalysis` lowers installation friction (`arXiv:2609.19761`), enabling real-world external reinterpretations (`arXiv:2611.10273`). However, models containing compiled `RooWorkspace` custom classes remain **binary-locked to ROOT/Combine C++ dictionaries**.
3. **Simplified Likelihoods (`SLv1`, `SLv2`, `effective_sigma`, `Simplify`):**
   - CMS pioneered `SLv1` (covariance matrix, `CMS-NOTE-2017-001`) and `SLv2` (third-moment skew expansion, `arXiv:1809.05548`) specifically because full Combine workspaces were too heavy and opaque for external BSM scans.
   - `simplify-hep` (`eschanet/simplify`) and `spey`'s `pyhf.simplify` plugin automate converting full `pyhf` JSON workspaces into simplified likelihoods (with pull validation plots), whereas CMS simplified likelihoods still require ad-hoc analysis-specific covariance extraction from `FitDiagnostics` (`total_covar`) or toy ensembles.
4. **`RooWorkspace` Binary Serialization:**
   - Remains the sole internal exchange format between `text2workspace.py` and `combine` (`FitDiagnostics`, `AsymptoticLimits`, `MultiDimFit`, `HybridNew`, `GoodnessOfFit`). Suffers from massive RAM/disk footprints on large combinations (26 GB RAM for CMS Run 2 Higgs) and cross-version ROOT streamer fragility.

### 2.3 Combine Construct Translation Fidelity Matrix

| Combine Datacard / C++ Construct | HS3 `v0.2` Spec | ROOT `RooJSONFactoryWSTool` | `pyhf` JSON (`HistFactory`) | `evermore` (JAX) | `Spey` / Simplified Likelihoods | `combine-fit` v0.3.2 (Rust) |
|---|---|---|---|---|---|---|
| Counting & Binned Poisson (`bin`/`observation`/`rate`) | Native (`histfactory_dist` / `poisson_dist`) | Full | Full | Full | Full (`SLv1`/`SLv2`/full `pyhf`) | **Covered** (native datacard + `hep-root`) |
| Symmetric & Asymmetric `lnN` (`AsymPow` / `ProcessNormalization`) | `normsys` (interp code 4 differs subtly from `AsymPow` polynomial region) | Partial (custom `AsymPow` requires extension/translation) | `normsys` (piecewise poly-exp, slightly different 6th-order spline vs `AsymPow` `logKappaForX`) | **Full** (`AsymmetricExponential` CMS mode) | Absorbed into $\Sigma$ / $m^{(3)}$ | **Covered** (exact `CombineMathFuncs.h` `logKappaForX` v10.3.1 parity) |
| Vertical Template Morphing (`shape`/`shapeN`/`FastVerticalInterpHistPdf2`) | `histosys` (code 4) | Partial (standard `PiecewiseInterpolation` yes; `FastVerticalInterpHistPdf2` custom) | `histosys` (standard HF codes 0–4) | **Full** (`VerticalTemplateMorphing`) | Absorbed into $\Sigma$ / $m^{(3)}$ | **Covered** (`shape`, `shapeN`, `shapeU`, `shape?`) |
| `autoMCStats` Analytic Barlow-Beeston-Lite (`CMSHistErrorPropagator`) | `staterror` (explicit per-bin NPs, **not** analytic profiling) | **Gap** (`CMSHistFunc`/`CMSHistSum`/`CMSHistErrorPropagator` unsupported) | `staterror` (explicit bin NPs; scales poorly at $N_{\text{bins}} \ge 10^4$) | Explicit BB (`evm.staterror.StatErrors`) | Absorbed into bin covariance | **Covered** (closed-form analytic BB-lite + below-threshold Poisson/Gaussian) |
| `gmN` Gamma/Poisson Control-Region Constraint | `poisson_dist` + scaling | Full (standard RooFit) | `shapesys` (approximate/exact Poisson) | Native Poisson constraint | Approximate | **Covered** (exact Combine range & global observable bounds) |
| `rateParam` / `extArg` / `flatParam` / `param` | `normfactor` + `generic_function` + `domains` | Partial (arbitrary `TFormula` expressions fragile) | `normfactor` only (no arbitrary formula `rateParam`) | Arbitrary JAX functions | Not supported | **Covered** (exact `ModelTools.py` precedence & formula evaluation) |
| Discrete Profiling (`RooMultiPdf`, `discrete` directive) | **Not standardized** (categorical index switching outside standard DAG) | **Unsupported** (rejected by `codegen` & standard HS3) | **Unsupported** | **Unsupported** (non-differentiable index) | **Unsupported** | **Missing** |
| Parametric Analytic Shapes (`RooCBShape`, `RooDoubleCBFast`, `RooBernsteinFast`, `RooParametricHist`) | Partial (`generic_distribution`, `polynomial_dist`, `crystalball_dist`) | Partial (custom CMS classes missing) | **Unsupported** (binned templates only) | **Unsupported** (handled by sibling `paramore`) | **Unsupported** | **Missing** (reads `RooWorkspace` rates only for `validate`) |
| `nuisance edit`, `gmM`, `trG`, `unif`, `dFD`, `constr` | Partial (`uniform_dist`, custom constraints) | Partial | **Unsupported** | Manual in Python | **Unsupported** | **Missing** |

---

## 3. Performance & Architecture Benchmark Landscape

### 3.1 Combine `v11.1.0` & `main` NLL Backend and ROOT/Clad AD Audit

Combine exposes four NLL backends via `--nllbackend` ([Combine.cc](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/Combine.cc#L1295-L1337)):
- `combine` (default): Combine's custom `CachingSimNLL` (CPU caching, analytic Barlow-Beeston-lite minimization in `CMSHistErrorPropagator`, channel masking in `CachingNLL.cc:1078`).
- `legacy`: Legacy RooFit tree-walk `createNLL`.
- `cpu`: Modern RooFit vectorized `BatchMode` CPU evaluator.
- `codegen`: RooFit code-squashing + **Clad/Clang reverse-mode AD** (requires `ROOT >= 6.36.0`, guarded by `#if ROOT_VERSION_CODE >= ROOT_VERSION(6, 36, 0)` in [CombineCodegenImpl.cxx](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/CombineCodegenImpl.cxx#L5)).

Between **`v11.1.0` (Sept 2026)** and **`main` (Nov 2026)**, Combine significantly expanded AD infrastructure:
1. **`ChannelSumNLL` (`cf375fc`, [ChannelSumNLL.cc](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/ChannelSumNLL.cc#L1-L409)):** Splits `RooSimultaneous` models into per-channel RooFit NLLs summed together, preserving Combine's **channel masking** and discrete-profiling compatibility while aggregating analytic gradients across channels (overridable back to a single monolithic NLL via `--X-rtd SIMNLL_ROOFIT_MONOLITHIC`).
2. **`RooPower` AD Support (`0dd4f49`):** Adds `codegenImpl` for `RooPower` along with a custom Clad pullback `powerIntegral_pullback` using a Taylor expansion around $c = -1$ and `std::expm1` to cure the $1/|c+1|^2$ numerical singularity.
3. **Cold CVMFS Startup Fix (`6c543b6`):** Explicitly calls `gSystem->Load("libRooFitCodegen")` to avoid slow Cling `LD_LIBRARY_PATH` directory scanning across CVMFS on cold cluster nodes.

#### Combine `v11.1.0 -> main` Codegen/AD Class Coverage Matrix

| Combine Custom Class | `v11.1.0` `codegen` | `main` (Nov 2026) `codegen` | Known Limitations / Verification Status |
|---|---|---|---|
| `AsymPow` | Supported | Supported | Uses `CombineMathFuncs.h::logKappaForX` |
| `ProcessNormalization` | Supported | Supported | Supported |
| `FastVerticalInterpHistPdf2` (1D) | Supported | Supported | Uniform & non-uniform binning (`rawBinNumber`) |
| `FastVerticalInterpHistPdf2D2` (2D) | Supported | Supported | **BROKEN — two severe indexing/buffer bugs** (see §3.2) |
| `VerticalInterpPdf` (+ integral) | Supported | Supported | Fixed after `docs/root_ad_development_notes.md` gap |
| `RooParametricHist` (+ integral) | Supported | Supported | **BUG in single-bin range integral** (see §3.2) |
| `RooPower` (+ integral & pullback) | Unsupported | **Added (`0dd4f49`)** | Custom Clad Taylor/expm1 pullback near $c = -1$ |
| `CMSHistSumWrapper` | Unsupported | **Added** | Partial wrapper; full `autoMCStats` still fails |
| `CMSHistFunc` / `CMSHistSum` / `CMSHistErrorPropagator` (`autoMCStats`) | **Fails** | **Fails** | [testCreateNLL.cxx:382-385](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/test/testCreateNLL.cxx#L382-L385) explicitly marks `expectFailure=true` for both `MINIMIZER_no_analytic=0` and `1` |
| `RooMultiPdf` (Discrete Profiling) | **Fails** | **Fails** | `RooCategory` index rejected (`input param expected to be of type RooAbsReal`, [root_ad_development_notes.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_v11_1_0/docs/root_ad_development_notes.md#L20-L35)) |
| `RooDoubleCBFast`, `RooBernsteinFast`, `RooSpline1D` | **Unsupported** | **Unsupported** | Not implemented in `CombineCodegenImpl.cxx` |
| Poisson `TMath::LnGamma` inside RooFit | Numerical fallback | Numerical fallback | Clad emits warning & falls back to numerical diff in `RooFit/Detail/MathFuncs.h:365` ([root_ad_development_notes.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_v11_1_0/docs/root_ad_development_notes.md#L71-L78)) |

### 3.2 Physicist-Authored Code Audit: Four Concrete Bugs in Combine `main` AD/Codegen

Verbatim inspection of Combine `main`'s newly authored C++ AD files reveals four unambiguous defects—illustrating the fragility of hand-rolled C++ string-emitted code generation:

1. **Buffer-Size Typo in 2D Template Codegen (`numBinsY * numBinsY` instead of `numBinsX * numBinsY`):**
   In [CombineCodegenImpl.cxx](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/CombineCodegenImpl.cxx#L145-L157), `FastVerticalInterpHistPdf2D2` computes:
   ```cpp
   int numBinsX = cacheNominal.binX();
   int numBinsY = cacheNominal.binY();
   int numBins = numBinsY * numBinsY; // BUG: should be numBinsX * numBinsY!
   ```
   Yet line 219 allocates the generated stack array as `double arr[numBinsX * numBinsY];` and passes both `numBinsX` and `numBinsY` into `fastVerticalInterpHistPdf2D2`. Any non-square 2D template (`numBinsX != numBinsY`) causes either silent truncation or **heap out-of-bounds reads** during `nominalVec`/`morphsVec` extraction and runtime evaluation.
2. **Wrong Stride in 2D Morph Pointer Arithmetic (`iCoef * nBinsY` instead of `iCoef * nBins`):**
   In [CombineMathFuncs.h](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/interface/CombineMathFuncs.h#L73-L84):
   ```cpp
   int iBin = iBinY + nBinsY * iBinX;
   for (int iCoef = 0; iCoef < nCoefs; ++iCoef) {
      double const *sum = morphsSum + iCoef * nBinsY;  // BUG: stride is nBins = nBinsX * nBinsY!
      double const *diff = morphsDiff + iCoef * nBinsY; // BUG: reads wrong morph / OOB for iCoef >= 1
      ...
      out[iBin] += a * (diff[iBin] + b * sum[iBin]);
   }
   ```
   Because `CombineCodegenImpl.cxx:164-169` packs `morphsVecSum` with outer loop `j < nCoefs` and inner loop `i < numBins`, striding by `nBinsY` instead of `nBins` silently corrupts every 2D shape systematic with index `iCoef >= 1` (even when `numBinsX == numBinsY`!).
3. **Inconsistent Normalization in `parametricHistIntegral` Single-Bin Sub-Range:**
   In [CombineMathFuncs.h](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/interface/CombineMathFuncs.h#L450-L467), when an integration range `[xmin, xmax]` falls strictly inside one bin (`bins[i-1] < xmin && bins[i] > xmax`), line 456 returns **`sum / fullSum`** (normalized fraction), whereas every multi-bin integration path (lines 464, 467) returns **`sum`** (unnormalized integral)—producing discontinuous, physically incorrect integrals and gradients for narrow sub-bin ranges.
4. **Dead Duplicate Initialization Loops:**
   In [CombineCodegenImpl.cxx](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/CombineCodegenImpl.cxx#L64-L83) and lines 154–173, copy-pasted loops populate `nominalVec[i] = cacheNominal.GetBinContent(i)` twice back-to-back in both the 1D and 2D codegen emitters.

### 3.3 Quantitative Cross-Engine Performance & Architecture Comparison

| Engine / Backend | Differentiation & Minimizer | Startup / Build Overhead | Memory Footprint | Fit Speed & Large-Scale Ceiling | Gradient / Hessian Precision & Stability |
|---|---|---|---|---|---|
| **CMS Combine `v11.1.0`/`main`** (`CachingSimNLL` + `CMSHistSum`, default) | Finite-diff gradients ($\mathcal{O}(N_{\text{par}})$ NLL calls) + Minuit2 `Migrad`; analytic per-bin BB-lite (`CMSHistErrorPropagator`) | Fast for small cards (<10 s); heavy `text2workspace.py` for mega-fits | Very high at scale (**26 GB RAM** for Run 2 Higgs >10k params; `CMSHistSum` cuts RAM up to **60%**, time **40%**) | Fastest on tiny models; **>10 min timeout** at $1{,}000$ bins / $1{,}024$ NPs (`2608.26376`); ~2 weeks batch for full Run 2 Higgs scan suite | Default Minuit2 tolerance `0.1` (~$5\times 10^{-4}$ shift on $\hat{r}$); numerical diff noise at high $N_{\text{par}}$; Minos failures on bounds; BB-lite double minima silently missed |
| **CMS Combine `v11.1.0`/`main`** (`--nllbackend codegen`, ROOT $\ge 6.36$) | Reverse-mode Clad AD ($\mathcal{O}(1)$ grad) + Minuit2; `ChannelSumNLL` | **Very high** one-off C++ codegen + Clang/Clad + LLVM JIT latency | High (RooWorkspace + JIT AST/object code) | **Slower on single fits** (JIT dominates); **5.5× speedup** on 1k-param HistFactory (`2304.02650`), **~10× speedup** on 739-param ATLAS Higgs (`2609.19992`) for scans/toys | Exact AD gradients (except `TMath::LnGamma` numerical fallback); analytic Hessian planned 2026; **broken** on `autoMCStats`, `RooMultiPdf`, 2D morphs |
| **RABBIT** (`arXiv:2608.26376`, TF2 + SciPy) | Exact TF2 reverse-mode AD gradients + exact **Hessian-Vector Products (HVPs)** in SciPy Krylov `trust-ncg` | Moderate TF graph trace; linearized 1-step quadratic mode | CPU scales to 1.5 TB RAM; V100 32 GB GPU **OOMs at $N_{\text{syst}} > 2{,}048$** | **<10 s** at $1{,}000$ bins / $1{,}024$ NPs; **<1 min** at $10{,}000$ bins / $4{,}096$ NPs; **only tool completing $100{,}000$ bins** | Machine-precision HVPs + exact global observable impacts (`EPJC 84 (2024) 593`); 1-step $\hat{\mathbf{x}} = \mathbf{x} + \mathbf{H}^{-1}\mathbf{J}$ deterministic mode |
| **`pyhf` (NumPy+Minuit / JAX+L-BFGS)** | NumPy finite-diff (`iminuit`) or JAX reverse-mode AD (`scipy`/`optax`) | Fast JSON parse; JAX XLA JIT on first eval | Explodes at large $N_{\text{bins}}$ due to explicit `staterror` NPs | Fast for typical SUSY/Exotics (<100 bins); **>10 min timeout** at $1{,}000$ bins / $1{,}024$ NPs (`2608.26376`) | Exact JAX gradients; no analytic BB-lite elimination hurts conditioning at high bin count |
| **`evermore` + `everwillow`** (JAX + Equinox + Optimistix) | Pure-JAX reverse-mode AD + JIT-able Optimistix (`BFGS`/`L-BFGS`/`MIGRAD`/`SIMPLEX`) | Moderate XLA compile; amortized massively via `jax.vmap` | Compact PyTrees; GPU/TPU accelerator-ready | Vectorizes hundreds of toys or profile scans in parallel via `jax.vmap` without Python-C++ callbacks (`2609.19761`) | Machine-precision `float64` AD + Hessian via `jax.hessian`; differentiable *through* fits via implicit differentiation |
| **`zfit`** (`v0.2x` TF2 $\to$ `v2` JAX) | TF2 AD (`v0.2x`) / JAX AD (`v2`) + `iminuit` / `scipy` / `nlopt` | Moderate TF/XLA trace | Moderate (optimized for unbinned event tensors) | Strongest for unbinned/analytic HEP fits (LHCb/flavour); binned multi-channel scaling lags `RABBIT`/`evermore` | Exact AD gradients; clean unbinned normalization & numerical integration; relies on `hepstats` for CLs/intervals |
| **`combine-fit` v0.3.2** (Rust, `hep-root` + `nalgebra`) | **Hand-coded exact analytic gradients + exact analytic Hessian** + closed-form BB-lite; **L-BFGS-B $\to$ Newton polish** | **Near-zero** (native binary, no ROOT/CMSSW/Python/JIT) | Minimal (reads datacards + `TH1` directly without `RooWorkspace`) | Fits **456-bin card in <1 s**; multi-threaded `rayon` across cards/toys/starts | Machine-precision convergence (`1e-6` root-finding vs Combine's `0.5%`); full Hessian eigensystem diagnostics; `--starts N` multi-start catches BB-lite double minima |

### 3.4 Numerical Traps & Silent Failure Modes Across Engines

Comparing Combine against modern engines highlights recurring numerical pathologies documented across 2024–2026 benchmarks and the `combine-fit` validation suite:

1. **Loose Default Minimizer & Crossing Tolerances:** Combine's default Minuit2 tolerance (`0.1`) leaves $\hat{r}$ up to ~$5\times 10^{-4}$ off the true minimum, and `AsymptoticLimits` terminates expected-limit searches within $0.05 \times \text{tol} = 0.005$ of the NLL threshold—causing **up to 46% relative error** at low confidence levels (`--cl 0.2`) and `0.5%` drift at 95% CL (whereas `combine-fit` solves crossings to `1e-6`).
2. **The `0.4945` vs. `0.5` `robustFit` Discrepancy:** With `--robustFit 1`, Combine searches for $\Delta\text{NLL} = 0.494473$ ($\frac{1}{2}\chi^2_{1}(0.68)$, literal "68%") rather than Minos's $0.5$ ($1\sigma = 68.27\%$), shrinking parabolic intervals by `0.55%`—and `--X-rtd MINIMIZER_no_analytic` leaks this `0.494473` error level into `Minos` and `Hesse` because Combine reuses a single minimizer instance instead of recreating it per step ([combine_fit_baseline.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md#L214-L225)).
3. **Barlow-Beeston-Lite Multi-Modality:** Because a process's MC statistical error scales with its fitted yield under `autoMCStats`, inflating a background rate lets per-bin MC-stat parameters absorb data fluctuations, creating **spurious deep secondary minima** far from nominal (`combine-fit` detects these via `--starts N` and warns in `-M FitDiagnostics`; single-start Minuit2 in Combine lands unpredictably in either minimum).
4. **Silent Factorized-Morphing Bias Under Large Correlated Pulls:** As proven quantitatively in `arXiv:2602.13184` (§4.3.4), summing independent $\pm 1\sigma$ variations while omitting pairwise bilinear cross-terms induces central-value bias that collapses $68\%$ coverage down to **42%** when multiple correlated nuisances are simultaneously pulled by $\pm 0.5\sigma$.
5. **Silent Unconstrained-Parameter Freezing & Hard Bounds:** In Combine, leaving a parameter without a Gaussian constraint (`rateParam`, `extArg`, `gmN`, `lnU`) outside `--setParameterRanges` causes Minuit to compute a wrong-sign step and silently freeze it at the midpoint (`combine_fit_baseline.md:318-327`); meanwhile, `Significance` and `AsymptoticLimits` silently clamp `lnN` nuisances at $[-7, 7]$ (`shape` at $[-4, 4]$) whereas `FitDiagnostics` and `MultiDimFit` unbind them via `optimizeBounds`.

---

## 4. Competitive & UX Differentiation Matrix and `combine-fit` v0.3.2 Capability-Gap Analysis

### 4.1 Side-by-Side Feature & UX Differentiation Matrix

| Dimension | **CMS Combine (`v11.1.0`+`main`)** | **`pyhf` + `cabinetry`** | **`evermore` + `everwillow`** | **RABBIT** | **`TRExFitter` / `QuickFit` (ATLAS)** | **`zfit` (+ `hepstats`)** | **`combine-fit` v0.3.2** |
|---|---|---|---|---|---|---|---|
| **Primary Domain & Users** | ~92% of CMS analyses; LHC-wide Higgs/top/EFT combinations | ATLAS SUSY/Exotics; PyHEP/AGC; theorists & AI agents | Next-gen CMS/LHC differentiable binned fits (HH, ML) | Ultra-large binned precision fits (CMS $m_W$, unfolding) | ATLAS daily binned fits (`TRExFitter`) & unbinned mega-combs (`QuickFit`) | Unbinned/analytic fits (LHCb, flavour, general HEP) | Fast zero-ROOT CMS counting/binned datacard fits, CI linting, scans |
| **Core Runtime Stack** | C++ / Python / ROOT 6.36+ / RooFit / RooStats / Minuit2 | Pure Python (`numpy`/`jax`/`torch`/`tf`) + `iminuit`/`scipy` | Pure Python / JAX / Equinox / Optimistix | Python / TensorFlow 2 / SciPy (`trust-ncg`) | C++ / ROOT / RooFit / HistFactory / `StatAnalysis` | Python / TF2 (`v0.2x`) $\to$ JAX (`v2`) + `iminuit` | **Single native Rust binary** (`hep-root`, `nalgebra`, `rayon`) |
| **Installation & Portability** | Heavy historically; improved via `conda-forge` & `pixi` (v10.6+/v11) | `pip install pyhf cabinetry` (trivial) | `pip install evermore everwillow` (trivial) | `pip install` + TF2 (heavy runtime, GPU optional) | Heavy (`StatAnalysis` / CVMFS / Docker) | `pip install zfit` (TF2 weight today; lighter in JAX v2) | `cargo install combine-fit` (zero external runtime deps) |
| **Model Input Format** | Datacard `.txt` + `TH1`/`RooWorkspace` `.root` (+ prototype HS3 shapes) | `pyhf` JSON + patchsets; YAML (`cabinetry`) | Code-first Python PyTrees (CMS modifier helpers) | HDF5 / converted Combine inputs | Text config + ROOT ntuples (`TRExFitter`); XML (`XmlAnaWSBuilder`) | Code-first Python API + HS3 JSON/YAML | **Native CMS Combine datacard `.txt`** + `.root` (read via `hep-root`) |
| **Binned Template Systematics** | Full (`lnN`, `lnU`, `gmN`, `shape*`, `rateParam`, `autoMCStats`, `nuisance edit`) | Full HistFactory (`normsys`, `histosys`, `staterror`, `shapesys`, `normfactor`) | Full CMS-style (`VerticalTemplateMorphing`, `AsymmetricExponential`, BB) | Full binned + analytic/explicit BB-lite + unfolding matrices | Full HistFactory + automated pruning/smoothing/symmetrization | Binned templates supported, secondary focus | Full counting/shape (`lnN`, `lnU`, `gmN`, `shape*`, `rateParam`, `extArg`, `param`, exact analytic `autoMCStats`) |
| **Unbinned / Parametric / Discrete Profiling** | **Full** (`RooAbsPdf`, custom splines, **`RooMultiPdf`** discrete profiling) | **None** (binned HistFactory only) | Binned only (`paramore` sibling for unbinned) | **None** (binned only) | `QuickFit`/`XmlAnaWSBuilder`: strong unbinned; `TRExFitter`: binned | **Best-in-class** Python unbinned/analytic PDFs | **None** (binned/counting only; no `RooMultiPdf` or parametric PDFs) |
| **Statistical Methods** | All: `AsymptoticLimits`, `HybridNew` (toys), `Significance`, `FitDiagnostics`, `MultiDimFit`, `GoodnessOfFit` (sat/KS/AD), Bayesian | Asymptotic & toy $CL_s$, hypothesis tests, fits, scans (`cabinetry`: pulls/impacts/ranking) | Building blocks; inference via `everwillow` / `jax.vmap` | Profile fits, scans, global observable impacts, unfolding, linearized fits | Full limits, pulls, ranking, unfolding, automated publication plots | Delegated to `hepstats` (asymptotic/toy CLs, Feldman-Cousins, sPlot) | `fit`, `limits` (Asymptotic), `significance`, `diagnostics`, `impacts`, `zscores`, `GoodnessOfFit` (saturated + frequentist toys), **Combine CLI emulation** |
| **HS3 Interoperability** | **Missing natively** (ROOT `RooJSONFactoryWSTool` partial; AGC hybrid shapes) | High (`histfactory_dist` aligns with `pyhf`; `pyhs3` interoperability) | Via `pyhs3` + `statelib` PyTree bridge | Not yet native | Via ROOT `RooJSONFactoryWSTool` (partial) | **Native** (`zfit.hs3.dumps`/`loads`) | **Missing** |
| **Pre-Fit Diagnostics & Guardrails** | Minimal built-in; relies on external `CombineHarvester/ValidateDatacards.py` | `cabinetry` templates/validation; schema validation in `pyhf` | Manual / JAX debugging | Strong post-fit Hessian/impact diagnostics | **Best-in-class** built-in pruning, smoothing, pull/ranking/prefit-postfit plots | Programmatic inspection | **Best-in-class datacard UX**: built-in `lint`, 3-layer `validate` (`ValidateDatacards.py` JSON parity + syntax + shape checks), `--starts N` multi-minima, Hessian weakest eigendirections, built-in PDF/SVG/PNG plots |

### 4.2 What Physicists Explicitly Praise vs. Criticize About Combine Relative to Peers

Synthesized directly from `arXiv:2609.19992`, `arXiv:2609.19761`, `arXiv:2608.26376`, `arXiv:2504.00256`, `arXiv:2410.02112`, `arXiv:2603.20179`, `arXiv:2510.11637`, and `combine_fit_baseline.md`:

#### What Physicists Praise About Combine
- **Single Unified Standard Across an Entire Experiment (~92% of CMS):** Unlike ATLAS's ~10 fragmented fitting tools, Combine provides one canonical command-line contract and statistical definition spanning cut-and-count searches, multi-bin template fits, unbinned resonant bump hunts, and 10,000-parameter LHC Higgs/EFT combinations (`arXiv:2609.19761`).
- **Battle-Tested Physics Modeling Expressiveness:** Unmatched native support for **discrete profiling (`RooMultiPdf`)**, arbitrary `rateParam` transfer-factor formulas, custom physics models (`-P` for STXS, $\kappa$-framework, SMEFT quadratic parameterizations, 2HDM), and hybrid frequentist-Bayesian toys (`HybridNew`).
- **Analytic Barlow-Beeston-Lite Elimination:** `CMSHistErrorPropagator` analytically profiles bin-by-bin MC statistical parameters out of the Minuit parameter vector—a major practical advantage over `pyhf`'s explicit `staterror` nuisance proliferation at large bin counts.
- **Zero-Overhead Performance on Small/Medium Models:** In `RABBIT`'s benchmarks (`arXiv:2608.26376`), Combine's compiled C++ `CachingSimNLL` remains the **fastest tool** on small workspaces where TensorFlow/JAX/Clad JIT compilation latency dominates.
- **Improved Accessibility (2025–2026):** Standalone `conda-forge` / `pixi` packages and inclusion in ATLAS `StatAnalysis` eliminated the historic requirement to check out a full CMSSW release (`arXiv:2609.19761`).

#### What Physicists Criticize About Combine Relative to Peers
- **Monolithic C++/ROOT/RooWorkspace Stack & Python/AI-Agent Friction:** Binary `RooWorkspace` files are opaque, memory-hungry (26 GB RAM on Run 2 Higgs), version-sensitive, and hostile to modern Python/ML/AI workflows—so much so that MIT's autonomous HEP agent framework (`arXiv:2603.20179`, Table 1) explicitly **forbids** `RooFit`/`RooStats`/PyROOT in favor of `pyhf`/`zfit`, and ML training pipelines (`SANNT`, `GOLLUM`, `StatTestCalculator`) must build parallel differentiable likelihoods outside Combine.
- **Severe Scaling Wall Beyond $\sim 10^3$ Bins / Nuisances:** Combine times out (>10 min) on $1{,}000$-bin / $1{,}024$-NP models where `RABBIT` finishes in <10 s (`arXiv:2608.26376`), and takes ~2 weeks on batch systems for full mega-combination scans (`arXiv:2609.19992`).
- **Immature AD (`--nllbackend codegen`):** Single-fit JIT compilation makes `codegen` slower than `CachingSimNLL` for quick interactive checks, while `autoMCStats` and `RooMultiPdf`—two flagship CMS features—still fail outright in `codegen` as of Nov 2026 (`main`), and 2D template morphing codegen contains critical indexing bugs (§3.2).
- **Lack of Native HS3 Serialization & Reinterpretation Barrier:** Unlike ATLAS's `pyhf` JSON and 14+ HS3 HEPData records (`arXiv:2606.01760`, `arXiv:2504.00256`), CMS's public Combine datacards/workspaces remain software-locked to Combine, forcing reinterpretation tools (`SModelS`, `MadAnalysis 5`, `Spey`) to rely on lossy simplified covariance approximations (which can distort exclusion contours by 40–80 GeV, `arXiv:2307.06996`).
- **Cryptic Failure Modes & Sparse Built-In Ergonomics Compared to `TRExFitter`/`cabinetry`/`combine-fit`:** Physicists routinely complain about silent quirks (datacard typos silently ignored, asymmetric `0.4945` vs. `0.5` crossings, Minuit silently freezing out-of-range unconstrained parameters, non-additive profile impacts vs. Pinto et al. global observable impacts, missing built-in pre-/post-fit plotting and nuisance-pruning pipelines that `TRExFitter` and `cabinetry` provide out of the box).

### 4.3 Unmet Physicist Needs Across the 2024–2026 Ecosystem

1. **Zero-Friction, Native-Speed, Transparent Datacard Fitting & Pre-Fit Linting:** Physicists want instant (<1 s) local feedback on datacards—catching malformed cards, non-convex same-sided `lnN` factors, empty-bin MC-stat traps, flat Hessian directions, and BB-lite secondary minima *before* submitting multi-hour batch jobs.
2. **Faithful Lossless Bridge Between CMS Datacards and HS3 / Reinterpretation Engines:** No production tool today converts real CMS Combine datacards (including `AsymPow`, `autoMCStats`, and `rateParam`) cleanly into validated HS3 `v0.2` JSON or `Spey` plugins without losing precision or requiring a full ROOT/Combine install.
3. **Analytic Gradients + Exact HVPs/Hessians *With* Analytic Barlow-Beeston-Lite and Zero JIT Penalty:** Currently, analysts must choose between slow finite-difference Minuit2 (`Combine`), slow JIT + broken `autoMCStats` (`Combine codegen`), exploding explicit BB parameters (`pyhf`), heavy TF2 runtime (`RABBIT`), or binned-only scope (`combine-fit`, `evermore`).
4. **True Orthogonal Uncertainty Decomposition & Global Observable Impacts:** Standard Combine impact plots (`combineTool.py -M Impacts`) do not sum in quadrature and cannot be propagated cleanly into external combinations (`EPJC 84 (2024) 593`); only `RABBIT` natively computes global observable impacts today.
5. **Non-Factorized / Correlated Systematic Modeling & Unbinned ML Integration:** Standard 3-point factorized template morphing under-covers severely under large correlated pulls (`arXiv:2602.13184`), driving demand for pairwise cross-terms, HistFactory v2 GP surrogates (`arXiv:2609.19992`), and ONNX/SBI likelihood nodes (`RooONNXFunc`).

---

### 4.4 Baseline Capability-Gap Table: `combine-fit` v0.3.2 vs. Combine `v11.1.0`/`main` & 2024–2026 Ecosystem

*Status Legend relative to `combine-fit` v0.3.2 ([combine_fit_baseline.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md)):*
- **`Covered`**: Fully implemented with verified parity in `combine-fit` v0.3.2.
- **`Partial`**: Core subset supported, with explicit documented boundaries or omissions.
- **`Missing`**: Not implemented in `combine-fit` v0.3.2.
- **`Intentionally Divergent`**: Deliberately differs from Combine's legacy behavior for superior numerical accuracy, safety, or diagnostics (with explicit warnings/stops).

| Capability Domain | Feature / Requirement (Combine `v11.1.0`/`main` & 2024–2026 Ecosystem) | `combine-fit` v0.3.2 Status | Concrete Baseline Evidence & Notes |
|---|---|---|---|
| **Datacard & Input Ingestion** | Standard counting & multi-bin histogram datacards (`bin`, `observation`, `rate`, `shapes` via `.root` `TH1`) | **Covered** | Native Rust parser + zero-ROOT `hep-root` reader; supports `$MASS`/`$CHANNEL`/`$PROCESS`/`$SYSTEMATIC` |
| | Core systematics: `lnN` (sym/asym), `lnU`, `gmN`, `shape`/`shapeN`/`shapeU`/`shape?` | **Covered** | Exact Combine `logKappaForX` (v10.3.1) and vertical morphing |
| | Parameters & modifiers: `rateParam` (numeric + formula + globs), `extArg` (incl. `[const]`), `flatParam`, `param`, `group` (`=`/`+=`) | **Covered** | Matches `ModelTools.py` declaration precedence and range semantics |
| | `autoMCStats` analytic Barlow-Beeston-lite + below-threshold per-process Poisson/Gaussian | **Covered** | Closed-form per-bin profiling matching `CMSHistErrorPropagator`; exact `FAKE`/threshold rules |
| | Advanced/legacy directives: `gmM`, `trG`, `unif`, `dFD`, `constr`, `nuisance edit` | **Missing** | Explicitly listed as unsupported in `README.md` (`combine_fit_baseline.md:597`) |
| | `RooWorkspace` model ingestion (parametric PDFs, `RooDataHist`, custom physics models `-P`) | **Partial** | Reads `RooWorkspace` rates **only** inside `combine-fit validate` (`hep-root`); cannot fit `RooWorkspace` inputs or `-P` physics models |
| | Discrete profiling (`RooMultiPdf` / `discrete` directive / `SymbolFit` ensembles) | **Missing** | Not implemented (`combine_fit_baseline.md:597`) |
| | Unbinned / ML / SBI likelihoods (`RooONNXFunc`, `GOLLUM`, FNF, HistFactory v2 GP) | **Missing** | Strictly binned/counting datacard architecture |
| **Interoperability & Standards** | Combine CLI drop-in emulation (`combine-fit combine`) & `.root` outputs (`higgsCombine*.root`, `fitDiagnostics*.root`) | **Partial** | Emulates `AsymptoticLimits`, `Significance`, `FitDiagnostics`, `MultiDimFit` (`singles`/`grid`), `GoodnessOfFit` (`saturated`) via Boost CLI rules; omits `RooFitResult`/`RooArgSet` objects, `--saveToys`, `--saveNLL`, `--saveOverallShapes` |
| | **HS3 `v0.2` JSON/YAML** import/export (`histfactory_dist` / full DAG) | **Missing** | Neither `combine-fit` v0.3.2 nor Combine `v11.1.0`/`main` provides production HS3 I/O |
| | `pyhf` JSON / `Spey` plugin / Simplified Likelihood (`SLv1`/`SLv2`) export | **Missing** | No JSON likelihood serialization beyond `diagnostics.json`, `impacts.json`, `limits.json`, `validation.json` |
| **Optimization & Numerics** | Exact analytic gradients + exact analytic Hessian + Newton polish | **Covered** | Hand-coded analytic gradient & exact Hessian (`L-BFGS-B -> Newton`, `nalgebra`)—avoids both finite-diff noise and Clad/JAX JIT latency |
| | Large-scale Hessian-Vector Product (HVP) / Krylov scaling ($N_{\text{bins}} \ge 10^4$, $N_{\text{syst}} \ge 4\times 10^3$, `RABBIT` regime) | **Missing** | Dense `nalgebra` Hessian limits mega-workspace scaling compared to `RABBIT`'s matrix-free Krylov HVPs |
| | Tight numerical tolerances (`1e-6` root finding, full-precision convergence) vs. Combine's loose defaults (`tol=0.1`, `0.5%` limit accuracy) | **Intentionally Divergent** | Deliberately converges to full precision; refuses low-CL / `MINIMIZER_MaxCalls` / `FITTER_NEW_CROSSING_ALGO` loose approximations (`combine_fit_baseline.md:190-235, 435-466`) |
| | Multi-start global minimization (`--starts N`, `--deepest`) & Hessian weakest-eigendirection reporting | **Intentionally Divergent** | Surpasses Combine by explicitly detecting Barlow-Beeston-lite double minima and poorly constrained eigendirections |
| | Strict rejection of silent Combine footguns (duplicate `rateParam` multiplication, out-of-range unconstrained params, `r` bounds `< 0`, bad `--cl`/`nan`/`inf`, unknown defines) | **Intentionally Divergent** | Fails fast with actionable error messages instead of silently producing biased numbers (`combine_fit_baseline.md:360-381, 538-547`) |
| **Statistical Methods** | Asymptotic $CL_s$ limits ($\tilde{q}_\mu$, a-posteriori + `--blind` pre-fit Asimov) & profile significance | **Covered** | Matches Combine's `AsymptoticLimits` & `Significance` (including `with_combine_ranges` mode) |
| | `FitDiagnostics` (b-only, s+b, pulls, correlations, pre/post-fit yields, linear & `--toys N` shape propagation, `--robustHesse`) | **Covered** | Defaults `--numToysForShapes` to `2000` vs. Combine's `200` (`Intentionally Divergent` higher precision) |
| | `MultiDimFit` (`singles`, `grid`, best-fit) & Profile-likelihood Impacts (`impacts.json` parity with `combineTool.py`) | **Partial** | Supports 1D `r` (`r >= 0`); multi-POI scans, negative `r`, and `MultiDimFit` `--algo contour2d`/`random`/`fixed` not supported |
| | Global Observable Impacts (`EPJC 84 (2024) 593` / `RABBIT` orthogonal uncertainty decomposition) | **Missing** | Computes standard Combine-style profile impacts (`impacts.json`) only |
| | `GoodnessOfFit` (`saturated` + frequentist toys) & per-bin Poisson$\otimes$Gaussian z-scores | **Partial** | `saturated` + `--toysFrequentist` covered (plus exact analytic z-scores surpassing Combine); `KS` and `AD` algorithms missing |
| | Frequentist toy-based limits & non-asymptotic coverage (`HybridNew`, `MarkovChainMC`, `FeldmanCousins`) | **Missing** | Explicitly unsupported (`combine_fit_baseline.md:158, 597-598`) |
| **Diagnostics, Validation & UX** | Pre-fit datacard validation (`combine-fit validate` + `ValidateDatacards.py` 11-check JSON parity + syntax/histogram checks) | **Covered** | Surpasses Combine (which requires external `CombineHarvester` Python scripts) |
| | Static pre-fit pathology linting (`combine-fit lint`: extreme/same-sided `lnN`, MC error > yield, empty-bin BB traps) | **Intentionally Divergent** | Unique diagnostic capability absent from Combine, `pyhf`, `RABBIT`, and `zfit` |
| | Native publication-ready plotting (2D exclusion maps, 1D limit bands, grouped/merged stacks, pulls, impacts to PDF/SVG/PNG) | **Covered** | Zero-dependency Rust rendering (`resvg`, `svg2pdf`, `delaunator`)—rivals `TRExFitter`/`cabinetry` ergonomics without ROOT/matplotlib |

---

## References & Primary Sources Audited

1. **CMS Collaboration**, *The CMS statistical analysis and combination tool: Combine*, *Comput. Softw. Big Sci.* **8** (2024) 19, `arXiv:2404.06614`.
2. **CMS Combine Cache (`v11.1.0` & `main` through Nov 2026):** [root_ad_development_notes.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_v11_1_0/docs/root_ad_development_notes.md), [CombineCodegenImpl.cxx](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/CombineCodegenImpl.cxx), [CombineMathFuncs.h](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/interface/CombineMathFuncs.h), [ChannelSumNLL.cc](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/ChannelSumNLL.cc), [Combine.cc](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/src/Combine.cc), [testCreateNLL.cxx](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_main/test/testCreateNLL.cxx).
3. **`combine-fit` v0.3.2 Baseline:** [combine_fit_baseline.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md).
4. **C. Burgard et al.**, *HS3: A Descriptive, Interoperable Serialization Standard for Statistical Models in High-Energy Physics* (Aug 2026), `arXiv:2606.01760`.
5. **M. Feickert, M. Galli**, *IRIS-HEP 2026 Statistical Ecosystem Blueprint White Paper* (Mar/Sep 2026), `arXiv:2609.19992`.
6. **M. Galli**, *Status and Prospects of the HEP Statistical Inference Ecosystem* (Sep 2026), `arXiv:2609.19761`.
7. **M. Galli, N. Smith**, *Recent benchmarks in the Analysis Grand Challenge and integration with Combine (and HS3)* (Sep 2026), `arXiv:2609.19753`.
8. **S. Sekmen (CMS Collaboration)**, *Publishing full statistical models of CMS physics analyses*, `PoS(ICHEP2024)988` (2025); **C. Lange (CMS Collaboration)**, *Common Analysis Tools in CMS*, *EPJ Web Conf.* **337**, 01126 (2025).
9. **LHC Reinterpretation Forum (J. Butterworth, S. Kraml, H. Prosper et al.)**, *Reinterpretation and preservation of data and analyses in HEP* (`CERN-LPCC-2025-002`, Apr 2025), `arXiv:2504.00256`.
10. **J. Y. Araz**, *Spey: smooth inference for reinterpretation studies*, *SciPost Phys.* **16** (2024) 032, `arXiv:2307.06996`.
11. **J. Y. Araz, B. Fuks, M. Goodsell, T. Murphy**, *Deciphering compressed electroweakino excesses with MadAnalysis 5*, *EPJC* (2026), `arXiv:2507.08927`.
12. **M. M. Altakach et al.**, *SModelS v3: Going Beyond $\mathbb{Z}_2$ Topologies*, *JHEP* **11** (2024) 074, `arXiv:2409.12942`.
13. **T. A. Vami**, *Constraints on quirks from a Geant4-based reinterpretation of the CMS search for heavy stable charged particles* (Nov 2026), `arXiv:2611.10273`.
14. **G. Singh, J. Rembser, L. Moneta, D. Lange, V. Vassilev**, *Automatic Differentiation of Binned Likelihoods With RooFit and Clad*, *EPJ Web Conf.* **295**, 06014 (2024), `arXiv:2304.02650`.
15. **D. Walter, K. Long**, *Efficient binned profile likelihood minimization for precision measurements with RABBIT* (Aug 2026), `arXiv:2608.26376`.
16. **A. Pinto et al.**, *Uncertainty components in profile likelihood fits*, *EPJC* **84** (2024) 593, `arXiv:2307.04007`.
17. **PyHEP.dev 2024 Organizing Committee**, *PyHEP.dev 2024 Workshop Summary Report* (Oct 2024), `arXiv:2410.02112`.
18. **N. Simpson, L. Heinrich**, *`neos`: End-to-End-Optimised Summary Statistics for High Energy Physics*, *J. Phys. Conf. Ser.* **2438** (2023) 012105, `arXiv:2203.05570` (+ `gradhep/relaxed`).
19. **E. Abasov et al.**, *StatTestCalculator: A New General Tool for Statistical Analysis in High Energy Physics*, *Moscow Univ. Phys. Bull.* (Oct 2025), `arXiv:2510.11637`.
20. **CMS Collaboration (`CMS-MLG-23-005`)**, *Development of systematic uncertainty-aware neural network trainings for binned-likelihood analyses at the LHC*, *EPJC* (2025), `arXiv:2502.13047`.
21. **L. Benato et al. (`HEPHY-ML-25-01`)**, *Unbinned inclusive cross-section measurements with machine-learned systematic uncertainties* (`GOLLUM`), *Phys. Rev. D* (2025), `arXiv:2505.05544`.
22. **R. Barrué et al. (`MBI-CMS-26-01`)**, *Proton Structure from Neural Simulation-Based Inference at the LHC*, *JHEP* **11** (2026) 072, `arXiv:2604.13157`.
23. **D. Valsecchi, M. Donegà, R. Wallny**, *Profiling systematic uncertainties in Simulation-Based Inference with Factorizable Normalizing Flows* (Feb 2026), `arXiv:2602.13184`.
24. **P. Mohr et al.**, *An Optimal Observable Machine for reinterpretable measurements in high-energy physics* (Jan 2026), `arXiv:2601.08813`.
25. **H. F. Tsoi et al.**, *SymbolFit: Automatic Parametric Modeling with Symbolic Regression*, *Comput. Softw. Big Sci.* (2025), `arXiv:2411.09851`.
26. **E. A. Moreno et al.**, *AI Agents Can Already Autonomously Perform Experimental High Energy Physics* (Mar 2026), `arXiv:2603.20179`.
