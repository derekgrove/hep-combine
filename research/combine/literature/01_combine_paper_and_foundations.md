# Official Combine Reference Paper (`arXiv:2404.06614`), Foundational Statistics Lineage, and Evolution to `v11.1.0` / `main`

> **Study Scope & Provenance:** Researcher 4A Deliverable for the CMS Combine Deep-Dive Study.
> **Primary Literature Read Verbatim:** CMS Collaboration (`arXiv:2404.06614v2`, CAT-23-001, *Comput. Softw. Big Sci.* 8, 19, 2024; all 60 references + 56 OpenAlex records), Cowan–Cranmer–Gross–Vitells (`arXiv:1007.1727v3`, EPJC 2011), Conway (`arXiv:1103.0354`, PHYSTAT 2011), Dauncey–Kenzie–Wardle–Davies (`arXiv:1408.6865v5`, JINST 2015), Gross–Vitells (`arXiv:1005.1891v3`, EPJC 2010), Buckley et al. (`arXiv:1809.05548v2`, JHEP 2019), CMS Run 1 Higgs (`arXiv:1412.8662v2`, EPJC 2015), ATLAS+CMS Run 1 Higgs (`arXiv:1606.02266`, JHEP 2016), plus cross-checks of `CMS-NOTE-2011-005` / `ATL-PHYS-PUB-2011-011`, Baker & Cousins (1984), Barlow & Beeston (1993), Feldman & Cousins (1998), Cousins & Highland (1992), Junk (1999), Read (2002), and CMS Statistics Committee recommendations.
> **Code & Evolution Verification:** Direct cross-check against Combine `v11.1.0` (2026-09-28), `main` (through 2026-11-11), full GitHub release history (`v3`–`v11.1.0`), and `combine-fit` `v0.3.2` baseline.

---

## Executive Summary

1. **What `arXiv:2404.06614` actually documents—and what it omits:** The official 2024 Combine paper documents **`v9.2.0`** (March 2024) as a self-contained textbook/user-manual for five small tutorial datacards (`data/tutorials/CAT23001`), covering counting, template shapes, parametric shapes, ABCD `rateParam`, and multi-signal `PhysicsModel` workflows. Notably, **the paper contains no multi-channel scaling benchmarks and no formal future-work roadmap section** (only tiny single-card runtimes of 0.00–5.95 CPU min and an abstract disclaimer that Combine continuously evolves).
2. **Nine verified paper errata and paper-vs-code discrepancies:** Direct verification against Combine `v11.1.0` C++/Python source caught concrete mathematical and syntactic errors in `arXiv:2404.06614v2`—including a **missing factor of $1/2$** in both Gaussian exponents of Eq. (20), a **missing square root** in Eq. (40) ($\Delta\nu_k = H^{-1}_{kk}$ instead of $\sqrt{(H^{-1})_{kk}}$), an **incorrect `lnU` domain and default** in Table 0.4.1 (code uses $\nu \in [-1,1]$, default $0$, NOT $\mathcal{U}(y, 1/\kappa, \kappa)$ with default $\frac{1}{2}(\kappa+1/\kappa)$), swapped `@1`/`@2` arguments plus a $r_{\tau\tau H}$ typo in the `constr` example, a factor-of-2 mismatch in Figure 6's caption vs. Eq. (36), and "85%" instead of "84%" quantiles twice in Section 0.6.4. Conversely, the seemingly bizarre Eq. (15) claim that vertical morphing's smooth region is $q = \min(\epsilon_s)$ across all systematics on a process is **confirmed verbatim** in `python/ShapeTools.py` (`minscale = 1` loop)—an actual physicist-code quirk where a single $\pm 2\sigma$ template ($\epsilon = 0.5$) shrinks the smooth polynomial domain for every other systematic on that `(channel, process)`!
3. **Statistical lineage reveals sharp validity boundaries:** Combine is an empirical accretion of LHC Run 1–3 statistical prescriptions built atop RooFit/RooStats. Every core approximation has well-defined, non-obvious breakdown thresholds: CCGV asymptotics break down for $b \lesssim 4\text{--}5$ (at $4\sigma$), discrete counts, and physical boundaries; Conway's BB-lite fails under non-uniform/negative MC weights and—combined with Combine's yield-proportional error scaling in `CMSHistErrorPropagator`—introduces spurious secondary minima at huge yields; discrete profiling (`RooMultiPdf`, default $c = 1$ on $2\Delta\text{NLL}$, `cFactor = 0.5` on NLL) has no sample-size-invariant penalty optimum and silently disables analytic BB profiling during its 15-iteration coordinate loop; Baker-Cousins saturated GoF silently includes nuisance pull $\chi^2$ terms, breaks $\chi^2$ asymptotics for weighted or low-count histograms, and silently auto-bins unbinned datasets; Simplified Likelihood v2 hits a hard mathematical existence wall at standardized skewness $|\gamma_1| = \sqrt{8} \approx 2.83$.
4. **Major post-paper evolution (`v9.2.0` $\to$ `v11.1.0` $\to$ `main`):** Since the 2024 paper, Combine underwent a major modernization wave: ROOT 6.36+ / CMSSW `16_0_0` migration, **experimental RooFit/Clad automatic differentiation** (`--nllbackend codegen`, `CombineMathFuncs.h`, custom Clad pullbacks for `RooPower` in `main`), standalone CMake + Conda + **Pixi** (`pixi.toml`) + Apple Silicon packaging, absorption of `combineTool.py` from CombineHarvester (`v10.0.0`), Python 2 / `PROOF` / `HLFactory` / `SequentialMinimizer` removal, new `shapeU` freely-floating shape uncertainties (`v10.1.0`), `--signalStrengthForExpected` (`v10.5.1`), STXS-to-SMEFT physics models, and critical post-`v11.1.0` bugfixes in `main` (notably fixing `HybridNew`'s `rAbsAcc`/`rRelAcc` OR-vs-AND premature termination trap and `GoodnessOfFit` AD $0/0$ singularity).
5. **Baseline comparison (`combine-fit` `v0.3.2`):** `combine-fit` cleanly covers core binned counting/template datacards (`lnN`, `lnU`, `gmN`, `shape`/`shapeN`/`shapeU`/`shape?`, `rateParam`, `extArg`, `flatParam`, `param`, `autoMCStats` analytic BB-lite + per-process, `AsymptoticLimits`, `Significance`, `FitDiagnostics`, `MultiDimFit` `none`/`singles`/`grid`, `GoodnessOfFit --algo saturated`, Impacts) with intentionally stricter validation and higher numerical precision; major missing pillars relative to Combine `v11.1.0` are `HybridNew` (toy-based CLs/significance/Feldman-Cousins), Bayesian inference (`BayesianSimple`/`MarkovChainMC`), parametric/unbinned `RooWorkspace` models, discrete profiling (`RooMultiPdf`), custom multi-POI `PhysicsModel`s, `ChannelCompatibilityCheck`, and KS/AD GoF.

---

## Part 1: Complete Chapter-by-Chapter Distillation of `arXiv:2404.06614v2`

**Full Citation:** CMS Collaboration (A. Hayrapetyan et al.), *"The CMS statistical analysis and combination tool: COMBINE"*, `CMS-CAT-23-001`, `CERN-EP-2024-078`, *Comput. Softw. Big Sci.* **8** (2024) 19, `arXiv:2404.06614v2` (11 Nov 2024; v1 April 2024).
**Pinned Software Version:** Combine **`v9.2.0`** (21 Mar 2024); all five worked examples live in `data/tutorials/CAT23001/`.
**Explicit Scope Disclaimer (Abstract & Section 0.1):** The paper explicitly warns that Combine is under active development, so command syntax and features may change in newer releases and users should consult the online documentation (`https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/`).

> **Notable Structural Omissions in `arXiv:2404.06614`:**
> 1. **No scaling benchmarks:** Despite describing Combine's motivation in large LHC combinations (citing Run 1 Higgs and Run 2 combinations), the paper reports *zero* systematic CPU/memory scaling curves vs. number of bins, channels, or nuisance parameters. The only timing numbers are single-run stdout lines on tiny tutorial cards (0.00–5.95 CPU min). (An analytic vs. numerical BB-lite timing plot exists only in the online docs `docs/part2/bin-wise-stats.md` -> `images/BB.png`, not in the paper.)
> 2. **No future-work / roadmap section:** Section 0.7 (*Summary*) is a brief retrospective paragraph; it does not discuss RooFit AD/Clad, GPU backends, Pixi/standalone packaging, or upcoming v10/v11 architectural shifts.

---

### Section 0.1 — Introduction & Historical Context
- Traces Combine's origin to the 2011–2012 LHC Higgs boson search and discovery (CMS Higgs PAG, built directly atop ROOT, RooFit, and RooStats to implement the joint ATLAS+CMS statistical prescription `CMS-NOTE-2011-005` / `ATL-PHYS-PUB-2011-011`).
- Expanded from Higgs searches into the CMS-wide statistical standard across Standard Model, top, exotica, SUSY, and B-physics analyses, as well as cross-experiment LHC combinations and public likelihood preservation (HEPData / CMS Open Data).
- Core design abstraction: a human-readable ASCII **datacard** converted by `text2workspace.py` into a serialized `RooWorkspace` (binary ROOT file), which is then consumed by the C++ `combine` executable implementing multiple statistical **methods** (`-M <Method>`).

### Section 0.2 — Installation and Dependencies (`v9.2.0` Snapshot)
- **Containerized reproduction pinned in paper:**
  ```sh
  docker run [--platform linux/amd64] --name combine -it \
      gitlab-registry.cern.ch/cms-cloud/combine-standalone:v9.2.0
  ```
- **Alternative installations mentioned:** CMSSW (`scramv1 b`), standalone compilation on Linux/macOS (without CMSSW), and CernVM.
- **Dependencies cited in paper:** ROOT (RooFit, RooStats), `vdt` (fast vectorized math), `gsl`, `eigen`, `boost`, and `gzip`. *(Note: by `v11.1.0`, `vdt` is optional and disabled on dev3, and `pixi`/CMake/Conda replaced legacy makefiles—see Part 3.)*

---

### Section 0.3 — Statistical Model (Equations 1–4)

Combine adopts a **frequentist likelihood formulation** (also usable as the likelihood factor inside Bayesian posterior integrals):

1. **Full Likelihood Factorization (Eq. 1):**
   $$\mathcal{L}(\text{data} \mid \vec{\mu}, \vec{\nu}) = \mathcal{L}_{\text{obs}}(\vec{n} \mid \vec{\mu}, \vec{\nu}) \cdot \mathcal{L}_{\text{aux}}(\vec{y} \mid \vec{\nu}) = \prod_{c=1}^{N_c} \mathcal{L}_c(\text{data}_c \mid \vec{\mu}, \vec{\nu}) \cdot \prod_{k=1}^{N_k} p_k(y_k \mid \nu_k)$$
   where $\vec{\mu}$ are **parameters of interest (POIs)**, $\vec{\nu}$ are **nuisance parameters (NPs)**, and $\vec{y}$ are **auxiliary measurements ("global observables")** treated as fixed to their nominal observations in data fits and randomized in frequentist pseudo-experiments (`--toysFrequentist`).
2. **Reparameterization Invariance:** Emphasizes that $p_k(y_k \mid \nu_k)$ is meaningless in isolation—only the joint pair $(p_k(y_k \mid \nu_k),\, f_k(\nu_k))$ matters, since any monotonic reparameterization $\nu_k \mapsto \tilde{\nu}_k(\nu_k)$ leaves $\mathcal{L}$ invariant. Combine standardizes most constrained NPs to unit-normal $\nu \sim \mathcal{N}(0, 1)$ with global observable $y = 0$, absorbing the physics response into $f_k(\nu)$.
3. **Unbinned Extended Likelihood per Channel (Eq. 2–3):**
   $$\mathcal{L}_{\text{unbinned}}(\vec{x} \mid \vec{\mu}, \vec{\nu}) = \text{Pois}\!\left(n_{\text{obs}} \;\middle|\; n_{\text{exp}}(\vec{\mu}, \vec{\nu})\right) \prod_{i=1}^{n_{\text{obs}}} \sum_{p=1}^{N_p} \frac{n_{p}(\vec{\mu}, \vec{\nu})}{n_{\text{exp}}(\vec{\mu}, \vec{\nu})}\, \text{pdf}_p(x_i \mid \vec{\mu}, \vec{\nu})$$
   where $n_{\text{exp}} = \sum_p n_p$ and $\text{Pois}(n \mid \lambda) = \lambda^n e^{-\lambda}/n!$.
4. **Binned Poisson Likelihood per Channel (Eq. 4):**
   $$\mathcal{L}_{\text{binned}}(\vec{n} \mid \vec{\mu}, \vec{\nu}) = \prod_{b=1}^{N_b} \text{Pois}\!\left(n_b \;\middle|\; n^{\text{exp}}_b(\vec{\mu}, \vec{\nu})\right)$$
   Combine supports mixing counting channels, binned template channels, and unbinned parametric channels inside a single `RooSimultaneousOpt` model by multiplying channel likelihoods (assuming mutually disjoint event selections).

---

### Section 0.4 — Supported Analysis Types (Equations 5–19)

#### 0.4.1 Counting Experiments (Datacard 1, Table 0.4.1, Eqs. 5–9)
- **Datacard 1 (`datacard-1-counting-experiment.txt`):** Single channel (`bin1`), `observation 0`, three processes: signal `ppX` (`process 0`, rate `1.47`), background `WW` (`process 1`, rate `0.64`), background `tt` (`process 2`, rate `0.22`).
  - Process convention: `process <= 0` denotes **signal** (scaled by default POI `r`); `process > 0` denotes **background** (unscaled by `r`).
  - Header counts (`imax`, `jmax`, `kmax`) may be replaced with `*` for automatic inference.
  - Three systematics in Datacard 1: `lumi lnN 1.11 - 1.11`, `xs lnN 1.20 - -`, `nWW gmN 4 - 0.16 -` (since $4 \times 0.16 = 0.64$).
- **Expected yield in counting channel $c$ (Eq. 5):**
  $$n^{\text{exp}}_c(\mu, \vec{\nu}) = \sum_{p} M_{cp}(\mu)\, n^0_{cp} \prod_k f_{cpk}(\nu_k)$$
  with default $M_{cp}(\mu) = \mu$ for signal and $1$ for background.
- **Constraint PDFs and Modifiers (Table 0.4.1 & Eqs. 6–9):**

| Directive | Modifier $f(\nu)$ on yield $n^0$ | Auxiliary PDF $p(y \mid \nu)$ | Nominal / Range (Code Reality in `v11.1.0`) | Paper Discrepancy? |
| :--- | :--- | :--- | :--- | :--- |
| `lnN` (sym $\kappa$) | $\kappa^{\nu}$ | $\mathcal{N}(y \mid \nu, 1)$ | $y=0$, $\nu=0 \in [-\infty,\infty]$ (actually `[-7,7]` or unbounded via `--X-rtd` / `ModelTools.py`) | None (note: in `ModelTools.py` `lnN` vars are unbounded by default unless bounded) |
| `lnN` (asym $\kappa^- / \kappa^+$) | $\exp\!\big(\nu \cdot K(\nu)\big)$ | $\mathcal{N}(y \mid \nu, 1)$ | $y=0$, $\nu=0$; $C^2$ quintic $K(\nu)$ on $\|\nu\| < 0.5$, constant $\ln\kappa^+$ for $\nu \ge 0.5$ and $-\ln\kappa^-$ for $\nu \le -0.5$ | Exact match to `CombineMathFuncs.h::logKappaForX` (Eq. 7 / footnote 1) |
| `lnU` ($\kappa$) | $\kappa^{\nu}$ | $\mathcal{U}(\nu; -1, 1)$ (flat on $[-1, 1]$) | $\nu = 0 \in [-1, 1]$ (no global observable $y$) | **YES — ERRATUM!** Table 0.4.1 erroneously writes $p(y;\nu)=\mathcal{U}(y, 1/\kappa, \kappa)$ and default $\nu=y=\frac{1}{2}(\kappa+1/\kappa)$! |
| `gmN` ($N$, $\alpha$) | $\nu / N$ (so $n^0 \cdot \nu/N = \alpha\,\nu$) | $\text{Pois}(N \mid \nu)$ (global obs $y = N$) | $y=N$, $\nu = N \ge 0$ (mode/mean $N$; note `gmN 0` gives $\text{Pois}(0\mid\nu) = e^{-\nu}$!) | Matches Eqs. (8)–(9) (paper writes $\text{Pois}(y\mid\nu)$) |
| `param` ($\bar\nu, \sigma$) | Arbitrary (inside PDF/formula) | $\mathcal{N}(y \mid \nu, \sigma)$ | $y = \bar\nu$, $\nu = \bar\nu$; supports asymmetric `param mean -errDown/+errUp` (bifurcated Gaussian) | Exact |
| `flatParam` | Arbitrary (inside PDF/formula) | None (improper flat; or `RooUniform` with `--flatParamPrior` added in `v9.1.0`) | User-defined range in workspace | Exact |

- **Exact Asymmetric Log-Normal $C^2$ Interpolation (Table 0.4.1 Footnote 1; `CombineMathFuncs.h:100–126`):**
  $$K(\nu; \kappa^{\text{Down}}, \kappa^{\text{Up}}) = \begin{cases} \ln\kappa^{\text{Up}} & \nu \ge 0.5, \\ -\ln\kappa^{\text{Down}} & \nu \le -0.5, \\ \frac{1}{2}(\ln\kappa^{\text{Up}} - \ln\kappa^{\text{Down}}) + \frac{1}{16}(\ln\kappa^{\text{Up}} + \ln\kappa^{\text{Down}})(48\nu^5 - 40\nu^3 + 15\nu) & |\nu| < 0.5. \end{cases}$$
  Note the algebraic equivalence to the shape morphing quintic: setting $u = 2\nu \in (-1, 1)$ gives $\frac{1}{8}(3u^5 - 10u^3 + 15u) = \frac{1}{16}(48\nu^5 - 40\nu^3 + 15\nu)$, which satisfies $h(\pm 1)=\pm 1$, $h'(\pm 1)=0$, $h''(\pm 1)=0$, guaranteeing $C^2$ continuity of $\ln\mathcal{L}$ across $\nu = \pm 0.5$.
- **Datacard combination & workspace build:**
  - `combineCards.py ch1=card1.txt ch2=card2.txt > combined.txt` merges channels; systematics sharing the same name are **100% correlated** across channels (renamed automatically only if explicitly edited or prefixed).
  - `text2workspace.py datacard.txt [-o workspace.root] [-m MASS]` converts ASCII datacards to binary `RooWorkspace` (also invoked implicitly when passing `.txt` directly to `combine`).

#### 0.4.2 Shape-Based Analyses (Datacards 2 & 3, Eqs. 10–19)

##### A. Template-Based Shapes (Datacard 2, Eqs. 10–17)
- **Datacard 2 (`datacard-2-template-analysis.txt`):** Single channel (`ch1`) with 1D MVA discriminant templates in `datacard-2-template-analysis.root` (`shapes * * $FILE $PROCESS $PROCESS_$SYSTEMATIC`), `observation 85` (or `-1` to read integral from `data_obs`), `sig` (`24`), `bkg` (`100`).
  - Uses `sigma shape 0.5 -` — the scale factor $\epsilon_s = 0.5$ tells Combine that the supplied `sig_sigmaUp` / `sig_sigmaDown` histograms represent $\pm 2\sigma$ variations, so a $1\sigma$ pull on `sigma` moves half-way to the template.
  - Ends with `* autoMCStats 0` (threshold 0 $\implies$ single BB-lite parameter per bin for all bins with $e_{\text{tot}} > 0$).
- **Factorization of Normalization and Shape (Eqs. 10–15):**
  For any template shape uncertainty $s$ with nominal histogram $w^0_b$ and up/down variations $w^{s,\pm}_b$:
  1. **Normalization part** is factored out as an **asymmetric log-normal** modifier $\kappa^{\text{A}}(\nu_s, \kappa_s^-, \kappa_s^+)^{\nu_s}$ with $\kappa_s^\pm = \big(\sum_b w^{s,\pm}_b\big) / \big(\sum_b w^0_b\big)$ (unless `hist-mode = 2` is specified in `autoMCStats`, which folds normalization directly into vertical morphing).
  2. **Pure shape part** operates on normalized bin fractions $f^0_b = w^0_b / \sum_{b'} w^0_{b'}$ and $f^{s,\pm}_b = w^{s,\pm}_b / \sum_{b'} w^{s,\pm}_{b'}$:
     - **Direct vertical morphing (`shape`, Eq. 13):**
       $$w_b(\vec\nu) = \max\!\left(0,\; w^0 \left[f^0_b + \sum_s F(\nu_s, \delta^{s,+}_b, \delta^{s,-}_b, \epsilon_s)\right]\right), \qquad \delta^{s,\pm}_b = f^{s,\pm}_b - f^0_b$$
       *(In `FastVerticalInterpHistPdf2` / `CombineMathFuncs.h:47`, the floor is actually `1e-9` before renormalizing, not `0`!)*
     - **Logarithmic vertical morphing (`shapeN`, Eq. 14):**
       $$w_b(\vec\nu) = \max\!\left(0,\; w^0 \exp\!\left[\ln f^0_b + \sum_s F(\nu_s, \Delta^{s,+}_b, \Delta^{s,-}_b, \epsilon_s)\right]\right), \qquad \Delta^{s,\pm}_b = \ln(f^{s,\pm}_b / f^0_b)$$
     - **Smooth $C^2$ vertical interpolation kernel $F$ (Eq. 15):**
       Let $\nu' = \epsilon_s \nu_s$, $q = \min(1, \min_{s'} \epsilon_{s'})$ over all shape systematics affecting the given `(channel, process)`, and $\bar\nu = \nu'/q$:
       $$F(\nu_s, \delta^+, \delta^-, \epsilon_s) = \begin{cases} \frac{1}{2}\nu'\!\left[(\delta^+ - \delta^-) + \frac{1}{8}(\delta^+ + \delta^-)\,(3\bar\nu^5 - 10\bar\nu^3 + 15\bar\nu)\right] & |\nu'| < q, \\ \nu'\,\delta^+ & \nu' \ge q, \\ -\nu'\,\delta^- & \nu' \le -q. \end{cases}$$
       > **Verified Physicist-Code Quirk (`ShapeTools.py:912–940`):** Because `CMSHistFunc` and `FastVerticalInterpHistPdf2` store only **one** scalar `smoothRegion` (`qrange = minscale`) per `(channel, process)`, putting `0.5` on *one* shape systematic shrinks $q$ to $0.5$ for **all other** `1.0`-scaled shape systematics on that same `(channel, process)`!
- **Automatic MC Statistical Uncertainties (`autoMCStats`, Eqs. 16–17):**
  - Full syntax (paper omits the last two optional arguments): `<channel> autoMCStats <threshold> [include-signal=0] [hist-mode=1]`.
  - Computes nominal background sum $n_{\text{tot}} = \sum_{p \in \text{bkg}} n_{bp}$ and quadrature error $e_{\text{tot}} = \sqrt{\sum_{p \in \text{bkg}} e_{bp}^2}$ (including nominal `rateParam`s), and effective unweighted count $n^{\text{eff}}_{\text{tot}} = \text{round}(n_{\text{tot}}^2 / e_{\text{tot}}^2)$.
  - **Above threshold ($n^{\text{eff}}_{\text{tot}} > \text{threshold}$, BB-lite, Eq. 16):** Single unit-Gaussian NP $\nu_b \in [-7, 7]$ per bin shifting the bin yield by:
    $$E_b(\vec\mu, \vec\nu, \nu_b) = \nu_b \left(\sum_p e_{bp}^2\, N_p(\vec\nu)^2\, M_p(\vec\mu)^2\right)^{1/2}$$
    *(Crucial: even when `include-signal=0` excludes signal from the threshold decision, `CMSHistErrorPropagator` ALWAYS includes signal bin errors in the actual $E_b$ sum!)*
    Profiled **analytically** by default since `v8.2.0` (disable via `--X-rtd MINIMIZER_no_analytic`).
  - **At/below threshold ($n^{\text{eff}}_{\text{tot}} \le \text{threshold}$, Eq. 17):** Separate per-process parameters $\nu_{bp}$—Poisson-constrained with mean $n^{\text{eff}}_{bp} = \text{round}(n_{bp}^2/e_{bp}^2)$ if $e_{bp} \le n_{bp}$ and $n^{\text{eff}}_{bp} < \text{threshold}$, otherwise Gaussian-constrained (fallback when $e_{bp} > n_{bp}$ or for speed when an individual process is well-populated):
    $$E_b = \sum_{\alpha \in \text{Pois}} \left(\frac{\nu_\alpha}{n^{\text{eff}}_\alpha} - 1\right) w_{\alpha b} N_\alpha M_\alpha + \sum_{\beta \in \text{Gauss}} \nu_\beta e_{\beta b} N_\beta M_\beta.$$
  - Setting `threshold = -1` builds the `CMSHistFunc`/`CMSHistErrorPropagator` (`RooRealSumPdf`) infrastructure without creating bin-by-bin NPs.

##### B. Parametric Shapes (Datacard 3, Eqs. 18–19)
- **Datacard 3 (`datacard-3-parametric-analysis.txt`):** Unbinned invariant mass $m \in [100, 180]$ GeV, `observation 567`, signal `RooGaussian` centered at `MH = 125` with `sigma param 1.0 0.1` ($\pm 0.1$ GeV Gaussian constraint), exponential background `RooExponential` with `alpha flatParam` and floating yield `bkg_norm flatParam` (referenced in `rate` as `1`, since RooFit multiplies datacard `rate` by `<process>_norm` if a variable of that name exists in the workspace!).
- **Unbinned extended likelihood (Eq. 18):** Equivalent to Eq. (2) with $n_p = n^0_p M_p(\vec\mu) N_p(\vec\nu)$.
- **Binned parametric evaluation (Eq. 19):** If `data_obs` is a `RooDataHist` instead of `RooDataSet`, RooFit evaluates the continuous PDF at bin centers (times bin width) by default—a well-known bias when bin width is non-negligible compared to PDF curvature (e.g., narrow resonance peaks), which requires enabling integration over bins (`--X-rtd` / `RooBinSamplingPdf` in modern ROOT).

#### 0.4.3 Rate Parameters (`rateParam`, Datacard 4)
- **Syntax:** `<name> rateParam <channel> <process> <initial_val_or_formula> [<args_or_range>]`.
- **Datacard 4 (`datacard-4-abcd.txt`):** Classic 4-region ABCD background estimation across channels `A, B, C, D` (signal region `A`, control regions `B, C, D`), declaring unconstrained floating yields `beta`, `gamma`, `delta` for `B, C, D` and linking signal region `A` algebraically via:
  ```
  alpha rateParam A bkg (@0*@1/@2) beta,gamma,delta
  ```
  Notice `rate` for `bkg` is set to `1` in all 4 channels so the `rateParam` directly equals the background yield; signal contamination in `B, C, D` is automatically handled in the simultaneous likelihood!
- Ranges `[min, max]` make a `rateParam` float freely without constraint; omitting a range fixes it constant (unless constrained externally by `param` or `constr`).

---

### Section 0.5 — Physics Models (Datacard 5, Eqs. 20–22)
- Decouples the signal-scaling function $M_{cp}(\vec\mu)$ from the datacard via Python subclasses of `PhysicsModel` passed to `text2workspace.py -P <module>:<instance> [--PO key=val ...]`.
- **Example (`HiggsAnalysis.CombinedLimit.PhysicsModel:floatingXSHiggs --PO modes=ggH,qqH`):** Replaces default single POI `r` with independent signal strengths `r_ggH` and `r_qqH` scaling `ggH` and `qqH` processes (Eqs. 21–22).
- **Datacard 5 (`datacard-5-multi-signal.txt`):** Two channels (`incl`, `dijet`) using `shapes * <ch> FAKE` (dummy shape line forcing counting-card compatibility inside shape workflows), two signal processes `ggH` and `qqH`, plus `bkg`.
- **Re-interpreting POIs at runtime:** `--redefineSignalPOIs <p1,p2>` promotes any workspace variable (even a nuisance parameter) to POI and demotes previous POIs to profiled nuisance parameters without rebuilding the workspace.
- **Arbitrary functional constraints (`constr`):**
  ```
  <name> constr <formula> <arg1,arg2,...> <delta>
  ```
  adds a Gaussian constraint $\mathcal{N}\!\big(y=0 \mid g(\vec\mu,\vec\nu),\, \delta\big)$ on any algebraic combination of parameters (used e.g. for Tikhonov unfolding regularization or theory sum-rule constraints).
  > **Verified Paper Errata in Section 0.5:**
  > 1. **Eq. (20) (`arXiv:2404.06614v2`, line 1347):** Omits the factor of $1/2$ in both Gaussian exponents, writing $\frac{1}{2\pi} e^{-(\nu_{\text{lumi}}-y_{\text{lumi}})^2} e^{-(\nu_{\text{xs}}-y_{\text{xs}})^2}$ instead of $\frac{1}{2\pi} e^{-\frac{1}{2}(\nu_{\text{lumi}}-y_{\text{lumi}})^2} e^{-\frac{1}{2}(\nu_{\text{xs}}-y_{\text{xs}})^2}$.
  > 2. **`constr` example (lines 1555–1559):** Prose states $g(\vec\mu) = r_{ggH} - 2r_{VH} + r_{\tau\tau H}$ (typo $r_{\tau\tau H}$ for $r_{ttH}$), while the datacard line `constraint_higgs constr @0-2*@2+@1 r_ggH,r_VH,r_ttH 0.03` actually evaluates $r_{ggH} - 2 r_{ttH} + r_{VH}$ (swapping `@1` and `@2`).

---

### Section 0.6 — How to Run Combine: Methods, Outputs & Benchmarks (Equations 23–42)

#### 0.6.1 Minimization (`CascadeMinimizer`, Table 0.6.1)
- Wraps ROOT's `RooMinimizer` (default **`Minuit2` / `Migrad`**, default **strategy `1`**, default **EDM tolerance `0.1`**—note how coarse `0.1` is compared to standard numerical optimization tolerances!).
- **Minuit2 strategies (Table 0.6.1):**
  - `Strategy 0`: Fast; omits full Hessian calculation at minimum (relies on BFGS/DFP updates); fewer function calls.
  - `Strategy 1` (default): Intermediate; computes full Hessian (`Hesse`) only if covariance matrix is poor.
  - `Strategy 2`: Thorough; computes exact second-derivative matrix at start and minimum; slowest, most robust.
- **Cascading fallback sequence:** Controlled via `--cminDefaultMinimizerType`, `--cminDefaultMinimizerAlgo`, `--cminDefaultMinimizerStrategy`, `--cminDefaultMinimizerTolerance`, `--cminFallbackAlgo <Type,Algo:strategy:tol>`, `--cminPreScan`, `--cminPreFit <n>`, `--cminInitialHesse`, `--cminFinalHesse`, `--robustFit 1` (turns on `Minos` / `MultiDimFit` bisection fallback for errors).
- **Analytic BB-lite profiling:** Active by default (from `v8.2.0`) inside `CachingSimNLL`; removes Gaussian BB-lite NPs from Minuit2's parameter vector by solving Conway's closed-form quadratic at every NLL evaluation (disabled with `--X-rtd MINIMIZER_no_analytic`).

#### 0.6.2 Output Conventions & Common Flags (Table 0.6.2)
- **Standard filename:** `higgsCombine$NAME.$METHOD.mH$MASS.[$WORD$VALUE].root` (default `$NAME = Test`, default `$MASS = 120`, seed suffix `$SEED` appended when toys `-t` are run).
- **Standard `limit` `TTree` branches (Table 0.6.2):** `limit` (Double), `limitErr` (Double), `mh` (Double), `syst` (Int), `iToy` (Int), `iSeed` (Int), `iChannel` (Int), `t_cpu` (Float), `t_real` (Float), `quantileExpected` (Float: `-1` = observed, `0.025 / 0.16 / 0.5 / 0.84 / 0.975` = expected bands, `-2` = pre-fit/unconstrained in some methods), plus `deltaNLL` (Float, in `MultiDimFit`), POI values, and any `--trackParameters` / `--trackErrors` branches.
- **Parameter control flags:** `--setParameters p1=v1,p2=v2`, `--setParameterRanges p1=lo,hi:p2=lo,hi`, `--freezeParameters p1,p2` (or `allConstrainedNuisances` or `rgx{...}`), `--freezeNuisanceGroups g1,g2`, `--floatParameters`, `--snapshotName` + `--saveWorkspace` (`-w`).

#### 0.6.3 Pseudo-Data (Toys) and Asimov Datasets
- `-t N` ($N > 0$): Generates $N$ random pseudo-datasets (`-s <seed>`, `-s -1` for random seed).
  - **Pre-fit (default):** Samples observables from nominal pre-fit NPs $\vec\nu_0$ (with POIs set by `--expectSignal <val>`).
  - **Frequentist post-fit (`--toysFrequentist`):** First fits the model to observed data with POIs fixed to `--expectSignal` to obtain conditional MLEs $\hat{\hat{\vec\nu}}(\mu)$, generates data toys from $(\mu, \hat{\hat{\vec\nu}})$, **and** randomizes auxiliary global observables $\vec{y} \sim p(\vec{y} \mid \hat{\hat{\vec\nu}})$. Add `--bypassFrequentistFit` to skip the initial fit and generate at user-supplied `--setParameters`.
- `-t -1`: Generates a single **Asimov dataset** (expected bin contents set identically to model expectation at `--expectSignal` and pre-fit or post-fit NPs with `--toysFrequentist`; global observables set to $\hat{\hat{\vec\nu}}$).
- `--saveToys` / `--toysFile <file>` / `-D <file>:<dataset>` allow decoupled toy generation (`-M GenerateOnly`) and reuse across methods.

#### 0.6.4 Upper Limits: `HybridNew` & `AsymptoticLimits` (Equations 23–30)
- **Supported Test Statistics in `HybridNew`:**
  1. **LEP (`--testStat LEP`, Eq. 23):** $q_{\text{LEP}} = -2\ln\frac{\mathcal{L}(\text{data}|\mu,\vec\nu_0)}{\mathcal{L}(\text{data}|0,\vec\nu_0)}$ (no profiling; NPs marginalized via toy sampling from constraint priors!).
  2. **Tevatron (`--testStat TEV`, Eq. 24):** $q_{\text{TEV}} = -2\ln\frac{\mathcal{L}(\text{data}|\mu,\hat{\hat{\vec\nu}}_\mu)}{\mathcal{L}(\text{data}|0,\hat{\hat{\vec\nu}}_0)}$.
  3. **LHC (`--LHCmode LHC-limits`, `--testStat LHC`, Eq. 25):** One-sided profile likelihood ratio with physical boundary $\hat\mu \ge 0$:
     $$\tilde{q}_\mu = \begin{cases} -2\ln\dfrac{\mathcal{L}(\text{data} \mid \mu, \hat{\hat{\vec\nu}}_\mu)}{\mathcal{L}(\text{data} \mid 0, \hat{\hat{\vec\nu}}_0)} & \hat\mu < 0, \\[10pt] -2\ln\dfrac{\mathcal{L}(\text{data} \mid \mu, \hat{\hat{\vec\nu}}_\mu)}{\mathcal{L}(\text{data} \mid \hat\mu, \hat{\vec\nu})} & 0 \le \hat\mu \le \mu, \\[8pt] 0 & \hat\mu > \mu. \end{cases}$$
- **$\text{CL}_s$ Exclusion Criterion (Eqs. 26–28):**
  $$p_\mu = P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid \mu), \qquad 1 - p_b = P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid 0), \qquad \text{CL}_s(\mu) = \frac{p_\mu}{1 - p_b} < \alpha \quad (\alpha = 0.05 \text{ for } 95\%\text{ CL}).$$
  *(Note: Combine renamed legacy `CLsb`/`CLb` notation to `p_mu`/`1 - p_b` in `v9.1.0` PR #832 to avoid confusion with $p_b = P(\tilde{q}_\mu \le \tilde{q}_\mu^{\text{obs}} \mid 0)$.)*
- **Asymptotic Formula (`-M AsymptoticLimits`, Eqs. 29–30):** Uses CCGV Wald approximation with Asimov variance $\sigma_A^2 = \mu^2 / \tilde{q}_{\mu,A}$ evaluated on the background-only ($\mu=0$) post-fit Asimov dataset (`--run expected`/`observed`/`blind`):
  $$\mu_{\text{up}, N} = \sigma_A\!\left[\Phi^{-1}\!\big(1 - \alpha\,\Phi(N)\big) + N\right] \qquad (N \in \{-2,-1,0,+1,+2\} \text{ for } 2.5, 16, 50, 84, 97.5\%\text{ quantiles}).$$
  *(Erratum in paper lines 1814 & 1869: prose twice prints "85%" instead of "84%", while the CLI flag right below says `0.84`.)*
- **Paper Validation Benchmark (Datacard 2, Template Analysis):**
  - `combine -M HybridNew datacard-2-template-analysis.txt --LHCmode LHC-limits --rMax 2.0 --clsAcc 0.01`:
    **Observed 95% CL upper limit:** `r < 0.346362 +/- 0.0134581` (`0.31 min` CPU, `0.33 min` real).
  - Grid workflow for large models: `--singlePoint r=X --saveToys --saveHybridResult -T N` $\to$ `hadd` $\to$ `--readHybridResults --grid=merged.root [--expectedFromGrid 0.5|0.16|0.84|0.025|0.975]`.

#### 0.6.5 Discovery Significance: `HybridNew` & `Significance` (Equations 31–32)
- **Discovery Test Statistic (Eq. 31):**
  $$q_0 = \begin{cases} -2\ln\dfrac{\mathcal{L}(\text{data} \mid 0, \hat{\hat{\vec\nu}}_0)}{\mathcal{L}(\text{data} \mid \hat\mu, \hat{\vec\nu})} & \hat\mu \ge 0, \\[8pt] 0 & \hat\mu < 0. \end{cases}$$
- **Null $p$-value & Gaussian Significance (Eq. 32):** $p_0 = P(q_0 \ge q_0^{\text{obs}} \mid \mu=0)$, $Z = \Phi^{-1}(1 - p_0)$. Under CCGV asymptotics ($q_0 \sim \frac{1}{2}\delta(0) + \frac{1}{2}\chi^2_1$), $Z \approx \sqrt{q_0}$ (and for `--uncapped 1`, signed $\pm\sqrt{q_0}$).
- **Paper Validation Benchmark (Datacard 3, Parametric Unbinned $m$):**
  - `-M HybridNew --LHCmode LHC-significance -T 100000 --mass 125`: **`Significance = 2.54397 -0.0146063/+0.0151701`**, `Null p-value = 0.00548 +/- 0.000233452` (`5.95 min` CPU, `7.57 min` real).
  - `-M Significance --mass 125` (asymptotic): **`Significance = 2.56729`** (`0.00 min` CPU). Excellent agreement (~0.9% difference) because $n_{\text{obs}} = 567$ is well within the asymptotic regime.

#### 0.6.6 Bayesian Limits & Credible Intervals: `BayesianSimple` & `MarkovChainMC` (Equations 33–35)
- **Posterior via Bayes' Theorem (Eqs. 33–35):**
  $$p(\mu \mid \text{data}) = \frac{\int \mathcal{L}(\text{data} \mid \mu, \vec\nu)\,\pi(\mu)\,\pi(\vec\nu)\,d\vec\nu}{\iint \mathcal{L}(\text{data} \mid \mu', \vec\nu)\,\pi(\mu')\,\pi(\vec\nu)\,d\mu'\,d\vec\nu}$$
  with default **uniform prior** $\pi(\mu) = \text{const}$ on $[0, \mu_{\max}]$ (optionally `--prior 1/sqrt(r)` for Jeffreys-like Poisson prior) and $\pi(\vec\nu)$ derived from the datacard constraint terms. Upper limit $\mu_{\text{up}}$ solves $\int_0^{\mu_{\text{up}}} p(\mu \mid \text{data})\,d\mu = 1 - \alpha$.
- **`BayesianSimple`:** Deterministic numerical quadrature (fast only for very few NPs; degrades rapidly in high dimensions).
- **`MarkovChainMC`:** Metropolis-Hastings MCMC via RooStats (`-i` iterations, default 10k; `-b` burn-in, default 200; `--tries` independent chains, default 10, reporting truncated mean & RMS; `--proposal` `uniform` / `gaus` / `ortho` / `fit`; `--saveChain`).
- **Paper Validation Benchmark (Datacard 1, Counting Experiment, $n_{\text{obs}}=0$):**
  - `-M MarkovChainMC --tries 100`: **`r < 2.21031 +/- 0.0133576 @ 95% CL`** (`0.05 min` CPU).

#### 0.6.7 Likelihood Scans & Confidence Intervals: `MultiDimFit` & Feldman-Cousins (Equations 36–37)
- **Profile Likelihood Ratio Scan Variable (Eq. 36):**
  $$q(\vec\mu) = -\ln\frac{\mathcal{L}(\text{data} \mid \vec\mu, \hat{\hat{\vec\nu}}(\vec\mu))}{\mathcal{L}(\text{data} \mid \hat{\vec\mu}, \hat{\vec\nu})}$$
  Stored in the output `limit` tree as `deltaNLL` (WITHOUT the factor of 2!). Under Wilks' theorem, $2\,q(\vec\mu) \sim \chi^2_d$, so the $1-\alpha$ confidence region in $d$ POIs is $q(\vec\mu) < c/2$ where $P(\chi^2_d < c) = 1-\alpha$ (e.g., $c = 1.00, 3.84$ for 1D 68%/95%; $c = 2.30, 5.99$ for 2D 68%/95%).
  > **Verified Erratum in Figure 6 Caption (line 2178):** While Eq. (36) and text (line 2108) correctly specify $q < c/2$ with $c=2.3$, Figure 6's caption labels the 68% contour as "$q(r_{ggH}, r_{qqH}) = 2.3$" instead of $2q = 2.3$ (i.e., $q = 1.15$).
- **Seven `--algo` modes in `MultiDimFit`:**
  1. `none` (default): Best-fit MLE only.
  2. `singles`: Best fit + individual 1D asymmetric $1\sigma$ (`--cl 0.68`) profile likelihood intervals for each POI (`--robustHesse` / `--saveFitResult` available).
  3. `cross`: 1D intervals plus $2\Delta\text{NLL}$ cross-points along coordinate axes.
  4. `contour2d`: Direct 2D contour tracing via `Minos`/`MnContours` (`--points N`).
  5. `random`: Uniform random sampling in POI box.
  6. `fixed`: Evaluate at a single fixed `--fixedPointPOIs` point (for compatibility $p$-value / likelihood ratio tests).
  7. `grid`: Regular grid scan (`--points N`, `--firstPoint`, `--lastPoint` for parallel batch splitting; `--alignEdges 1`, `--floatOtherPOIs 1`).
- **Paper Validation Benchmark (Datacard 5, Multi-Signal `floatingXSHiggs`):**
  - `-M MultiDimFit --algo singles`: **`r_ggH = +0.882 -0.749/+0.795`**, **`r_qqH = +4.683 -2.746/+3.464`**.
- **Toy-Based Unified Intervals (Feldman-Cousins):** `-M HybridNew --LHCmode LHC-feldman-cousins --singlePoint ... --clsAcc 0 --saveHybridResult` evaluates $p_{\vec\mu} = P(2q(\vec\mu) \ge 2q^{\text{obs}}(\vec\mu) \mid \vec\mu)$ using frequentist toys (`--toysFrequentist`), keeping points with $p_{\vec\mu} > \alpha$ (exact finite-sample replacement for Wilks contours).

#### 0.6.8 Fit Validation and Diagnostics (Table 0.6.8, Equations 38–42)
1. **`GoodnessOfFit`:**
   - `--algo saturated` (Eq. 38): Baker-Cousins likelihood ratio $q_{\text{GoF}} = -2\ln[\mathcal{L}(\text{data}|\hat{\vec\mu},\hat{\vec\nu}) / \mathcal{L}_{\text{sat}}(\text{data})]$. Evaluated against toy distribution (`-t N --toysFrequentist` strongly recommended so toys reflect post-fit nuisance values!).
   - `--algo KS` (Kolmogorov-Smirnov) and `--algo AD` (Anderson-Darling): Compare empirical CDF vs. post-fit model CDF per category (1D observables only).
   - **Paper Validation Benchmark (Datacard 2):** `saturated` with 10,000 toys gives $p = 0.73$ (plot shows observed $q$ well within toy distribution).
2. **`ChannelCompatibilityCheck` (Eq. 39):**
   - Tests whether per-channel signal strengths $\mu_c$ are mutually consistent with a single global $\mu$:
     $$q_{\text{CC}} = -2\ln\frac{\mathcal{L}(\text{data} \mid \hat\mu, \hat{\vec\nu})}{\mathcal{L}(\text{data} \mid \{\hat\mu_c\}, \hat{\vec\nu}')}$$
     Asymptotically $\chi^2_{N_c - 1}$ under Wilks' theorem.
   - **Paper Validation Benchmark (Datacard 5):** Nominal `r = 1.4812 -0.5987/+0.6644`; per-channel `dijet = 3.5554`, `incl = 1.1506`; $\chi^2$-like compatibility `q = 1.5417` ($p \approx 0.21$ for 1 dof).
3. **`FitDiagnostics` (Table 0.6.8, Eqs. 40–42):**
   - Performs both background-only (`fit_b`, $\mu=0$) and signal+background (`fit_s`, $\mu$ free) fits; saves `fitDiagnostics$NAME.root` containing `RooFitResult`s (`fit_s`, `fit_b`, `nuisances_prefit_res`), `RooArgSet` (`nuisances_prefit`), pre/post-fit `TTree`s (`tree_fit_sb`, `tree_fit_b`, `tree_prefit`), and optional per-channel/total shape histograms (`--saveShapes --saveWithUncertainties --saveOverallShapes`, using `--numToysForShape`, default 200!).
   - **Nuisance Pull & Constraint Diagnostic (Eqs. 40–41):**
     - Standard pull: $(\hat\nu_k - \nu_{0,k}) / \sigma_{0,k}$; post-fit uncertainty ratio $\Delta\nu_k / \sigma_{0,k}$ (constraint $< 1$ means data constrains NP tighter than external prior).
     - **Demortier–Lyons / Standardized Pull (Eq. 41):** When data significantly constrains a NP ($\Delta\nu_k < \sigma_{0,k}$), the variance of $\hat\nu_k - \nu_{0,k}$ is $\sigma_{0,k}^2 - (\Delta\nu_k)^2$, so the unit-variance pull is:
       $$p_k = \frac{\hat\nu_k - \nu_{0,k}}{\sqrt{\sigma_{0,k}^2 - (\Delta\nu_k)^2}}$$
       *(Undefined / diverges if $\Delta\nu_k \ge \sigma_{0,k}$, e.g. numerical noise or poorly constrained NPs—fixed with protection in `diffNuisances.py` in `v10.2.1` PR #1012!)*
     - **Verified Paper Erratum in Eq. (40) (line 2345):** Writes $\Delta\nu_k = H^{-1}_{kk}$ (missing square root—$H^{-1}_{kk}$ is the variance $(\Delta\nu_k)^2$, not $\Delta\nu_k = \sqrt{(H^{-1})_{kk}}$!).
   - **Nuisance Parameter Impacts (Eq. 42):**
     $$\Delta\hat\mu^{\pm}_k = \hat\mu(\hat\nu_k \pm \Delta\nu_k) - \hat\mu$$
     computed by fixing $\nu_k$ to $\hat\nu_k \pm \Delta\nu_k$ and re-profiling all other parameters (orchestrated via `combineTool.py -M Impacts` `--doInitialFit` / `--doFits` / `-o impacts.json` + `plotImpacts.py`, or fast Hessian approx impacts `--approx hesse` documented in `v10.0.2`).

---

### Section 0.7 & Bibliographic Landscape (All 60 Paper References / 56 OpenAlex Records)

The 60 references cited by `arXiv:2404.06614` (56 indexed in `referenced_works.json`) cleanly stratify into five intellectual pillars:
1. **Classical & HEP Statistical Foundations (17 refs):** Wilks (1938), Neyman (1937), Baker & Cousins (1984), Barlow & Beeston (1993), Feldman & Cousins (1998), Junk (1999), Read (2002), Conway (2011), CCGV (2011), `CMS-NOTE-2011-005`, Dauncey et al. (2015), Buckley et al. (2019), `CMS-NOTE-2017-001`, Cranmer et al. (SciPost Phys. 2022), PDG Review of Statistics, Metropolis et al. (1953) / Hastings (1970), Kolmogorov–Smirnov & Anderson–Darling / Demortier.
2. **Core Software & Numerical Infrastructure (14 refs):** ROOT (Brun & Rademakers 1997; Antcheva et al. 2009), RooFit (Verkerke & Kirkby 2003), RooStats (Moneta et al. 2010), HistFactory (Cranmer et al. 2012), Minuit / Minuit2 (James & Roos 1975; Hatlo et al. 2005), `CombineHarvester`, `vdt`, `GSL`, `Eigen`, `Boost`, `Docker`, `CernVM`.
3. **Landmark LHC/CMS Physics Applications Driving Combine Features (21 refs):** CMS & ATLAS 2012 Higgs discovery papers (`PLB 716 (2012) 30`), CMS Run 1 Higgs properties (`HIG-14-009`, `arXiv:1412.8662`), ATLAS+CMS Run 1 mass & couplings (`HIGG-2015-07`, `arXiv:1606.02266`), CMS Run 2 Higgs portrait (*Nature* 607, 2022), EFT/STXS combinations, top/SUSY/exotica analyses, unfolding regularization.
4. **Alternative / Complementary Ecosystem Tools (8 refs):** `pyhf` (Heinrich et al. 2021), `HistFitter`, `TRExFitter`, `Spey`, `SModelS`, `HEPData`, CERN Open Data.

---

### Consolidated Verified Errata & Paper-vs-Code Discrepancy Table (`arXiv:2404.06614v2` vs. `combine_v11_1_0`)

| # | Location in `arXiv:2404.06614v2` | What the Paper States | Verified Reality in Combine `v11.1.0` Source | Impact / Severity |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Eq. (20)** (Sec. 0.5, line 1347) | $\frac{1}{2\pi} e^{-(\nu_{\text{lumi}}-y_{\text{lumi}})^2} e^{-(\nu_{\text{xs}}-y_{\text{xs}})^2}$ | Missing factor of $\frac{1}{2}$ in both Gaussian exponents (`RooGaussian`: $e^{-\frac{1}{2}(\nu-y)^2/\sigma^2}$). | Typo in paper; would double constraint penalty if implemented literally. |
| 2 | **Eq. (40)** (Sec. 0.6.8, line 2345) | $\Delta\nu_k = H^{-1}_{kk}$ | Missing square root: $\Delta\nu_k = \sqrt{(H^{-1})_{kk}}$ (standard deviation, not variance). | Typo in paper; breaks unit consistency of Eq. (41). |
| 3 | **Table 0.4.1 `lnU`** (Sec. 0.4.1, lines 510–515) | $f(\nu)=\kappa^\nu$, $p(y;\nu)=\mathcal{U}(y, 1/\kappa, \kappa)$, default $\nu=y=\frac{1}{2}(\kappa+1/\kappa)$ | `python/ModelTools.py:532–533`: `self.doObj("%s_Pdf" % n, "Uniform", "%s[-1,1]" % n)`. Domain is $\nu \in [-1,1]$, default $\nu=0$ ($f(0)=1$), no global observable $y$. | **Substantive error** in paper table; mixing up $f(\nu)$ range with $\nu$ range! |
| 4 | **`constr` example** (Sec. 0.5, lines 1555–1559) | Prose: $g(\vec\mu) = r_{ggH} - 2r_{VH} + r_{\tau\tau H}$; Card: `@0-2*@2+@1 r_ggH,r_VH,r_ttH` | Card evaluates $r_{ggH} - 2 r_{ttH} + r_{VH}$ (swapped `@1`/`@2`), and prose has typo $r_{\tau\tau H}$ for $r_{ttH}$. | Misleading example in paper. |
| 5 | **Fig. 6 caption** (Sec. 0.6.7, line 2178) | Labels 68% 2D contour as "$q(r_{ggH}, r_{qqH}) = 2.3$" | Eq. (36) defines $q = -\ln(\mathcal{L}/\mathcal{L}_{\max})$ (`deltaNLL`), so 68% 2D contour is $2q = 2.30$ ($q = 1.15$), as text line 2108 correctly writes ($q < c/2$). | Factor-of-2 caption error (recurring source of user mistakes when plotting `deltaNLL` vs `2*deltaNLL`). |
| 6 | **Quantiles** (Sec. 0.6.4, lines 1814 & 1869) | Prose twice says "2.5, 16, **85**, or 97.5%" | Actual $+1\sigma$ Gaussian quantile is **84%** ($\Phi(1) = 0.8413$; CLI uses `0.84`). | Typo in paper prose. |
| 7 | **Eq. (15) smoothRegion $q$** (Sec. 0.4.2, line 686) | Claims $q = \min(\epsilon_s)$ for a given process/channel | **Confirmed true in code!** `python/ShapeTools.py:912–940` sets `qrange = min(1, min_s scale_s)` shared across *all* morphs on `(channel, process)`. | **True physicist-code quirk** accurately reflecting `ShapeTools.py` (often overlooked!). |
| 8 | **Eqs. (13)–(14) morph floor** (Sec. 0.4.2, lines 675–680) | Writes $\max(0, \dots)$ for morphed template yield | `interface/CombineMathFuncs.h:47` clamps to `std::max(1e-9, out[iBin])` before renormalizing (`FastVerticalInterpHistPdf2`). | Small numerical floor omitted in paper; affects empty bins. |
| 9 | **Eqs. (16)–(17) `autoMCStats`** (Sec. 0.4.2, lines 854–903) | Omits optional `[include-signal=0] [hist-mode=1]` args; writes $E_b$ summing only `bkg` on line 869 | `docs/part2/bin-wise-stats.md:18` & `CMSHistErrorPropagator`: `include-signal=0` affects ONLY the threshold decision; signal bin errors ARE always included in $E_b$! | Subtle omission that misleads readers about whether signal MC stats are propagated. |

---

## Part 2: Statistical Lineage Map — Foundations, Assumptions & Known Breakdowns

### Master Lineage Map

| Combine Feature / Method | Foundational Paper(s) | Exact Core Equation / Criterion | Critical Assumptions | Known Breakdowns & Failure Modes |
| :--- | :--- | :--- | :--- | :--- |
| **`AsymptoticLimits` / `Significance`** | Wilks (1938); Wald (1943); CCGV 2011 (`arXiv:1007.1727`); `CMS-NOTE-2011-005` | $\tilde{q}_\mu \approx (\mu-\hat\mu)^2/\sigma_A^2$ (piecewise); $\sigma_A^2 = \mu^2/\tilde{q}_{\mu,A}$; $Z \approx \sqrt{q_0}$ | Large-$N$ Wald expansion; $\hat\mu \sim \mathcal{N}(\mu', \sigma^2)$ with $\sigma$ weakly $\mu$-dependent; interior regular point | Fails for small counts ($b \lesssim 4\text{--}5$ at $4\sigma$); discrete count jumps; strong boundary/non-Gaussian curvature; multimodal NLLs |
| **`HybridNew` CLs (`LHC-limits`, `LEP`, `TEV`)** | Cousins & Highland (1992); Junk (1999); Read (2002); `CMS-NOTE-2011-005` | $\text{CL}_s = p_\mu / (1 - p_b) < \alpha$ via toys | Frequentist: parametric bootstrap at $\hat{\hat{\nu}}(\mu)$; Hybrid (`LEP`/`TEV`): Bayesian marginalization over $\pi(\nu)$ | $\text{CL}_s$ deliberately **overcovers** near $\mu \to 0$ (conservative); hybrid limits depend on nuisance priors (especially `lnU`/`shapeU`); `v11.1.0` `rAbsAcc`/`rRelAcc` OR-bug |
| **`HybridNew` Unified Intervals (`LHC-feldman-cousins`)** | Feldman & Cousins (1998, PRD 57); Profile Construction | Order sample space by $t_{\vec\mu} = -2\ln\lambda(\vec\mu)$ with $\hat{\vec\mu}$ in physical domain; keep $p_{\vec\mu} > \alpha$ | Exact frequentist coverage if no NPs; with NPs, relies on profile construction (conditional MLE $\hat{\hat\nu}(\vec\mu)$) | Profile construction does **not** strictly guarantee exact coverage for arbitrary true $\nu$ far from $\hat{\hat\nu}$; extreme CPU cost in $\ge 2$D |
| **`autoMCStats` (BB-lite & per-process)** | Barlow & Beeston (1993, CPC 77); Conway (2011, `arXiv:1103.0354`) | BB-lite: $\beta^2 + (\mu\sigma_\beta^2 - 1)\beta - n\sigma_\beta^2 = 0$; Combine shifts $n_{\text{tot}} + \nu e_{\text{tot}}$ | Well-populated Gaussian bin ($n_{\text{eff}} > \text{threshold}$); roughly uniform MC weights; no negative NLO weights | Breaks when $e_i > n_i$ or negative weights; single bin NP degrades if processes have wildly different weights; **yield-proportional error creates spurious secondary minimum at huge rate** |
| **Vertical Template Morphing (`shape`/`shapeN`)** | Conway (2011, `arXiv:1103.0354`); Combine `CMSHistFunc` / `FastVerticalInterpHistPdf2` | $C^2$ quintic $J(\bar\nu)=3\bar\nu^5-10\bar\nu^3+15\bar\nu$ for $\|\nu'\|<q$, linear extrapolation outside | Smooth bin-by-bin shape variations; small horizontal peak shifts relative to bin width | **Fails catastrophically for horizontal peak shifts** wider than ~1 bin width (creates double-peaked "batman" artifact!); empty-bin clamping (`1e-9`) biases tails; shared `q=min(epsilon_s)` cross-talk |
| **Discrete Profiling (`RooMultiPdf`)** | Dauncey, Kenzie, Wardle, Davies (2015, `arXiv:1408.6865`) | $\Lambda_{\text{corr}}(\mu) = \min_{f,\vec\theta_f} \big[-2\ln\mathcal{L}_f + c\,N_{\text{par},f}\big]$ (`c=1` default, `cFactor=0.5` on NLL) | Candidate family spans truth (or close proxy); penalty $c$ balances bias vs. variance | Optimal $c$ is sample-size dependent (not universal); `AIC` ($c=2$) undercovers complex truth; bimodal $\sigma_\mu$ in toys; $M^K$ combinatorial explosion forces 15-iter heuristic; disables analytic BB |
| **`GoodnessOfFit` (`saturated`, `KS`, `AD`)** | Baker & Cousins (1984, NIM 221); Demortier (CDF/3419) | $\chi^2_{\lambda,p} = 2\sum_i [y_i - n_i + n_i\ln(n_i/y_i)] + \sum_k \hat\nu_k^2$ (in Combine!) | Saturated $\chi^2_{\text{ndf}}$ requires unweighted integer Poisson counts and large $n_i$ | **Non-integer weighted data breaks $\chi^2$ asymptotics**; empty/low bins require `--toysFrequentist`; unbinned data silently auto-binned; multi-cat KS sums instead of max; AD $0/0$ bug fixed only in `main` |
| **Look-Elsewhere Effect (`leeFromUpcrossings.py`)** | Davies (1987); Gross & Vitells (2010, `arXiv:1005.1891`); Vitells & Gross (2011) | $p_{\text{glob}} \le p_{\text{loc}} + \langle N(c_0)\rangle (c/c_0)^{(s-1)/2} e^{-(c-c_0)/2}$ | Asymptotic $\chi^2_s$ random field across nuisance $\theta$ (e.g. mass); $\langle N(c_0)\rangle$ measured from background toys | Breaks at low counts (non-$\chi^2$ tails) and 2D+ searches (needs Euler characteristic); Combine's `test/leeFromUpcrossings.py` naively counts upcrossings on a **single observed graph** (biased by signal & high variance!) |
| **Simplified Likelihood (`test/simplifiedLikelihoods/`)** | `CMS-NOTE-2017-001`; Buckley et al. (2019, `arXiv:1809.05548`); SciPost Phys. 12, 037 (2022) | $n_{b,I}(\theta_I) = a_I + b_I\theta_I + c_I\theta_I^2$, $\vec\theta \sim \mathcal{N}(0,\bm\rho)$ matched to $(m_1, m_2, m_3)$ | $N_{\text{syst}} \ge N_{\text{bins}}$; moderate non-Gaussianity; negligible signal-bkg systematic correlations | **Hard existence bound** $8m_{2,II}^3 \ge m_{3,I}^2$ ($|\gamma_1| \le \sqrt{8} \approx 2.83$, log-normal $\sigma \lesssim 0.69$); artificial pileup wall at $n_{\min}=a-b^2/(4c)$; ignores $\gamma_{IJK}$ off-diagonal skew & sig-bkg correlations |
| **Multi-Parameter Coupling / Ratio Models & Uncertainty Breakdown** | CMS Run 1 (`arXiv:1412.8662`); ATLAS+CMS Run 1 (`arXiv:1606.02266`); LHCHXSWG YR3–YR5 | $\kappa$-framework, $\sigma\cdot\text{BR}$, STXS$\to$SMEFT; $\sigma_{\text{syst}}^2 = \sigma_{\text{tot}}^2 - \sigma_{\text{stat}}^2$; parametric bootstrap (Efron 1979) | Narrow-width factorization; SM kinematics within bin; Wilks for regular interior POIs | Boundary parameters ($\text{BR}_{\text{BSM}}\ge 0$, $|\kappa_V|\le 1$, degenerate-state matrix rank) violate Wilks; interference produces disconnected multi-sign minima requiring multi-quadrant scans |

---

### Deep Dive 2.1 — Asymptotic Profile Likelihood, Wald/Wilks, and Asimov Datasets
*Sources: CCGV (`arXiv:1007.1727v3`), `CMS-NOTE-2011-005` / `ATL-PHYS-PUB-2011-011`, Wilks (1938), Wald (1943).*

- **The Complete CCGV Test-Statistic Hierarchy:**
  - Two-sided $t_\mu = -2\ln\lambda(\mu)$ and physically bounded $\tilde{t}_\mu$ ($\hat\mu \ge 0$, asymptotic Feldman-Cousins).
  - Discovery $q_0 = \tilde{t}_0$ ($\hat\mu \ge 0$, else $0$): under $\mu'=0$, $f(q_0|0) = \frac{1}{2}\delta(q_0) + \frac{1}{2}\chi^2_1(q_0)$, yielding $p_0 = 1 - \Phi(\sqrt{q_0})$ and $Z_0 = \sqrt{q_0}$.
  - Upper limits $q_\mu$ (unconstrained $\hat\mu$) vs. $\tilde{q}_\mu$ ($\hat\mu \ge 0$): CCGV Sec. 3.6–3.7 proves both yield identical upper limits under the Wald approximation, while `CMS-NOTE-2011-005` standardized $\tilde{q}_\mu$ paired with **$\text{CL}_s = p_\mu / (1 - p_b)$** (which CCGV deliberately omitted as a convention choice outside pure Neyman intervals).
- **The Asimov Breakthrough (`arXiv:1007.1727` Sec. 3.2):**
  - Defined by setting all bin counts and auxiliary measurements to their exact expectation under $(\mu', \vec\nu')$: $n_{i,A} = \mu' s_i + b_i$, $m_{i,A} = u_i$.
  - While the covariance can be computed via the Asimov Fisher matrix $V^{-1}_{jk} = -\partial^2\ln\mathcal{L}_A / \partial\theta_j\partial\theta_k$, CCGV shows the **profiled Asimov variance** $\sigma_A^2 = (\mu - \mu')^2 / q_{\mu,A}$ is strictly superior: it yields the *exact* median significance/limit whenever $q_\mu$ is a monotonic function of $\hat\mu$ (a much weaker condition than full quadratic Wald!).
- **Exact Validity Regimes & Documented Breakdowns:**
  1. **Low background counts (CCGV Fig. 4 & Sec. 5.1, on-off counting problem):** For $Z = 4$ ($q_0 = 16$), asymptotics fail badly for $b \lesssim 4\text{--}5$ (underestimating true $p_0$, i.e. overstating significance, at $b=2$; slightly conservative around $b=5\text{--}10$); by $b = 20$, asymptotics remain accurate out past $q_0 = 25$ ($5\sigma$). **CMS StatCom rule of thumb:** always cross-check `AsymptoticLimits`/`Significance` with `HybridNew` toys whenever signal-region expected yields are $\mathcal{O}(1\text{--}10)$ events or observed counts are $\le 5$.
  2. **Discrete count oscillations (CCGV Fig. 5):** For small integer $n$, the exact $p$-value is a staircase function, causing sawtooth deviations of $\pm 0.5\sigma$ around the smooth asymptotic curve.
  3. **$\sigma(\mu)$ dependence:** When the width $\sigma(\mu)$ changes rapidly between $\mu=0$ and $\mu=\mu_{\text{up}}$ (e.g., signal-dominated Poisson variance $\propto \mu s + b$), `AsymptoticLimits` evaluates $\sigma_A$ at the $\mu=0$ Asimov for expected limits, causing drift relative to toys where variance grows with $\mu$.
  4. **Boundaries and non-nested / singular models:** At physical boundaries ($\mu \ge 0$, $\text{BR}_{\text{BSM}} \ge 0$, $|\kappa_V| \le 1$, matrix rank tests), the parameter space is not locally Euclidean, violating Wilks' regularity conditions (requiring Chernoff mixtures or toys, as done in ATLAS+CMS Run 1 Sec. 5.3 for the rank-1 vs. rank-5 test).
  5. **Multimodal likelihoods & sign flips:** Interference terms ($t$–$W$ in $H\to\gamma\gamma$, $gg\to ZH$, $tH$) produce disconnected local minima across sign quadrants; quadratic Wald completely fails globally, requiring full grid scans (`MultiDimFit --algo grid`) or multi-quadrant envelopes (ATLAS+CMS Run 1 Appendix A).

---

### Deep Dive 2.2 — $\text{CL}_s$, Hybrid Marginalization, and Parametric Bootstrap
*Sources: Cousins & Highland (1992), Junk (1999), Read (2002), `CMS-NOTE-2011-005`, Efron (1979 Remark K), Lee & Young (2005), CMS Run 1 (`arXiv:1412.8662`).*

- **Why $\text{CL}_s$ exists:** Pure frequentist upper limits ($p_\mu < 0.05$) exclude $\mu = 0$ (and arbitrarily tiny signals with zero experimental sensitivity) in 5% of downward background fluctuations. Junk (1999) and Read (2002) regularized this via $\text{CL}_s = p_\mu / (1 - p_b)$, where $1 - p_b$ shrinks when $H_1$ and $H_0$ overlap. **Trade-off:** $\text{CL}_s$ is *not* a true frequentist confidence interval—it systematically **overcovers** (conservative) when signal sensitivity is low.
- **Two fundamentally different toy prescriptions inside `HybridNew`:**
  1. **Bayesian-Frequentist Hybrid (Cousins–Highland 1992; `--testStat LEP` / `TEV` default):** Generates each toy by drawing nuisance parameters $\vec\nu \sim \pi(\vec\nu)$ from their prior/constraint PDF, then generating data $\vec{n} \sim P(\vec{n}|\mu,\vec\nu)$. Effectively integrates (marginalizes) over $\vec\nu$.
  2. **Frequentist Parametric Bootstrap (`--LHCmode LHC-limits`, `--toysFrequentist`, `CMS-NOTE-2011-005`):** Fixes nuisance parameters to their conditional MLEs $\hat{\hat{\vec\nu}}(\mu)$ fitted to the observed data, and generates BOTH data toys $\vec{n} \sim P(\vec{n}|\mu,\hat{\hat{\vec\nu}})$ AND auxiliary measurement toys $\vec{y} \sim p(\vec{y}|\hat{\hat{\vec\nu}})$. Justified theoretically by Efron (1979) and Lee & Young (2005) as reducing coverage error from $\mathcal{O}(N^{-1/2})$ to $\mathcal{O}(N^{-1})$ (or $\mathcal{O}(N^{-3/2})$ for pivotal statistics), while avoiding prior-volume effects.
- **Critical Breakdown — Uniform Constraints (`lnU`, `shapeU`, `unif`):** As Combine's own docs (`docs/part2/settinguptheanalysis.md:68`) warn, Gaussian constraints behave similarly under profiling and Bayesian marginalization, **but flat/uniform constraints do NOT**. Under profiling (`MultiDimFit`, `AsymptoticLimits`, `--toysFrequentist`), a `lnU 2.0` nuisance incurs zero penalty across $[0.5, 2.0]$; under Bayesian marginalization (`BayesianSimple`, `MarkovChainMC`, or hybrid toys), prior volume strongly weights the high-yield side of the interval!

---

### Deep Dive 2.3 — Unified Confidence Intervals (Feldman & Cousins 1998)
*Sources: Feldman & Cousins (1998, PRD 57, 3873), Profile Construction, Combine `HybridNew --LHCmode LHC-feldman-cousins`.*

- **Problem solved:** Eliminates **flip-flopping** (deciding post-hoc from the data whether to report an upper limit or a two-sided interval, which causes severe frequentist undercoverage—down to ~85% for a nominal 90% interval!) and eliminates **empty confidence intervals** on downward background fluctuations near a physical boundary ($\mu \ge 0$).
- **Mechanism:** Orders data outcomes by the likelihood ratio $R(x; \mu) = \mathcal{L}(x|\mu)/\mathcal{L}(x|\hat\mu_{\text{phys}})$ where $\hat\mu_{\text{phys}}$ is restricted to the physical domain (identical to CCGV's $\tilde{t}_\mu = -2\ln R$). Automatically transitions smoothly from one-sided upper limits (when $\hat\mu$ is near 0) to two-sided intervals (when a significant excess is present).
- **Nuance & Breakdown in Combine:** Original FC (1998) had no nuisance parameters. Combine implements **Profiled Feldman-Cousins** (`--LHCmode LHC-feldman-cousins` with `--toysFrequentist`), generating toys at the conditional MLE $\hat{\hat{\vec\nu}}(\vec\mu)$ for each grid point $\vec\mu$. While dramatically better than Wilks asymptotics near boundaries or low counts, profile construction only checks coverage along the 1D/kD manifold $\vec\nu = \hat{\hat{\vec\nu}}(\vec\mu)$—it is **not mathematically guaranteed** to satisfy exact Neyman coverage for all possible true $\vec\nu$ (especially under strong non-linear nuisances or multimodal profiles), and scales poorly computationally because each grid point requires $\mathcal{O}(10^3)$ full conditional+unconditional minimizations.

---

### Deep Dive 2.4 — Finite MC Statistics (Barlow–Beeston vs. BB-Lite) & Vertical Morphing
*Sources: Barlow & Beeston (1993, CPC 77, 219), Conway (2011, `arXiv:1103.0354`), Combine `ShapeTools.py` / `CMSHistErrorPropagator.cc` / `CombineMathFuncs.h`.*

- **Why Full Barlow-Beeston Broke Minuit (Conway 2011 Sec. 5):**
  - Barlow & Beeston (1993) introduced one true-mean nuisance parameter $A_{ji}$ per bin $i$ and per MC source $j$, showing that for unweighted MC the per-bin optimality conditions reduce to a single 1D transcendental equation per bin (`TFractionFitter`).
  - **Numerical trap identified by Conway:** When solving per-process $\beta_{ji}$ iteratively inside Minuit's objective function, finite iterative convergence tolerance causes tiny step-discontinuities in $-\ln\mathcal{L}$ as outer parameters $\vec\mu, \vec\nu$ move. MIGRAD's finite-difference gradient and Hessian calculations amplify those micro-jumps into huge derivative noise and non-positive-definite covariance matrices!
- **Conway's Barlow-Beeston Lite Solution (Conway 2011 Eq. 11):**
  - Collapses all sources in bin $i$ into a **single** Gaussian-constrained scaling factor $\beta_i \sim \mathcal{N}(1, \sigma_{\beta_i}^2)$ with $\sigma_{\beta_i} = e_{\text{tot},i} / \mu_i$. Setting $\partial\ln\mathcal{L}/\partial\beta_i = 0$ yields a **closed-form quadratic**:
    $$\beta_i^2 + (\mu_i\sigma_{\beta_i}^2 - 1)\beta_i - n_i\sigma_{\beta_i}^2 = 0 \implies \hat\beta_i = \frac{1 - \mu_i\sigma_{\beta_i}^2 + \sqrt{(1 - \mu_i\sigma_{\beta_i}^2)^2 + 4 n_i \sigma_{\beta_i}^2}}{2}$$
  - Smooth to IEEE-754 machine precision $\implies$ analytic profiling completely eliminates Minuit derivative noise and removes $N_{\text{bins}}$ parameters from the optimizer!
- **Combine's `autoMCStats` Formulation & Verified Breakdown Modes:**
  1. **Weighted / Negative-Weight MC Breakdown:** Combine defines $n^{\text{eff}} = \text{round}(n^2/e^2)$ (`docs/part2/bin-wise-stats.md:27`). When MC events carry large positive and negative weights (e.g., NLO aMC@NLO), a bin can have $e_i > n_i$ (so $n^{\text{eff}} < 1$) or even $n_i \le 0$ with $e_i > 0$. Combine silently falls back from Poisson to Gaussian when $e_i > n_i$, and **skips the bin entirely** if $e_{\text{tot}} = 0$ (even if $n_{\text{tot}} = 0$ due to finite MC missing a rare background—a classic "zero-MC-in-tail" underestimation bias!).
  2. **Spurious Secondary Minimum Trap (Yield-Proportional Error Scaling):** In Combine's `CMSHistErrorPropagator`, the bin shift scales proportionally to the dynamic process yield: $E_b = \nu_b \sqrt{\sum_p (e_{bp} N_p M_p)^2}$ (Eq. 16). Consequently, if a floating rate (`r` or `rateParam`) becomes very large ($M_p \gg 1$), the MC uncertainty $e_{\text{tot}}$ grows linearly with $M_p$, allowing a tiny pull $\nu_b \approx -1/\sigma_{\text{rel}}$ to cancel the entire excess at negligible Gaussian penalty $\frac{1}{2}\nu_b^2$! This creates an unphysical **secondary spurious minimum at huge signal/background yields** (explicitly checked by `combine-fit`'s multi-start diagnostics, whereas Combine's single-start `CascadeMinimizer` can silently fall into it if starting values or ranges are wide!).
  3. **Vertical Morphing (`shape` vs. `shapeN`) Breakdowns:**
     - Conway (2011) proposed quadratic Lagrange interpolation for $|f|<1$ + linear extrapolation for $|f|>1$ (Eq. 7), which is only $C^1$ (discontinuous second derivative at $|f|=1$, disturbing Hessian/Minos). Combine upgraded this to the $C^2$ quintic `smoothStepFunc` (`CombineMathFuncs.h:16–23`), also used for asymmetric `lnN` (`logKappaForX`).
     - **Horizontal shift failure ("Batman effect"):** Pure vertical bin-by-bin morphing interpolates bin heights linearly/quintically in place. If a systematic shifts a narrow peak horizontally by more than $\sim 1$ bin width (e.g., jet/lepton energy scale on a sharp $Z$/$H$ mass peak), vertical morphing produces a **unphysical bimodal (double-peaked) intermediate template** at $\nu = 0.5$ instead of a shifted unimodal peak! (This is why horizontal morphing `RooMomentMorph` or parametric PDFs are mandatory for peak-shift systematics.)
     - **Empty-bin singularities:** Conway used a $10^{-10}$ floor; Combine's `FastVerticalInterpHistPdf2` clamps morphed bins to `1e-9` (`CombineMathFuncs.h:47`), preventing $\ln 0$ but distorting ultra-low-background tails if bin widths vary widely.

---

### Deep Dive 2.5 — Discrete Profiling / Envelope Method
*Sources: Dauncey, Kenzie, Wardle & Davies (2015, `arXiv:1408.6865v5`, JINST 10 P04015), Combine `CachingMultiPdf.cc`, `RooMultiPdfCombine.h`, `CascadeMinimizer.cc`, `docs/part3/nonstandard.md`.*

- **Origin & Core Formulation:** Invented for CMS Run 1 $H\to\gamma\gamma$ (`HIG-13-001` / `HIG-14-009`) to replace ad-hoc "bias study" additive systematics when the true continuum background shape is unknown. Treats the background PDF family index $f \in \{1,\dots,M\}$ as a discrete nuisance parameter (`RooMultiPdf`), constructing the **minimum penalized NLL envelope**:
  $$\Lambda_{\text{corr}}(\mu) = \min_{f \in \{1,\dots,M\}} \min_{\vec\theta_f} \Big[-2\ln\mathcal{L}_f(\text{data} \mid \mu, \vec\theta_f) + c \cdot N_{\text{par},f}\Big]$$
- **Key Properties Proven in Dauncey et al. (2015):**
  - **No double-counting:** Adding redundant/nearly-identical functions (e.g., Laurent series closely mimicking a power law) does *not* artificially inflate the uncertainty, unlike Bayesian model averaging with equal prior weights.
  - **Automatic pruning of bad fits:** Poorly fitting families sit high above the minimum envelope and never affect the $1\sigma$/$2\sigma$ interval.
  - **Penalty Calibration ($c$):** For unequal $N_{\text{par}}$ ($2 \le N_{\text{par}} \le 6$), unpenalized profiling ($c=0$) always selects the highest-order polynomial, overfitting noise. Dauncey et al. benchmarked:
    - **$c = 1$ (approx $\chi^2$ $p$-value, Combine default `RooMultiPdf::PVAL`, `cFactor = 0.5` on NLL):** Best overall balance of low bias and proper 68%/95% coverage; works identically for binned and unbinned fits.
    - **$c = 2$ (Akaike Information Criterion, `RooMultiPdf::AIC`, `cFactor = 1.0` on NLL):** Over-penalizes higher-order functions, causing larger fit bias and noticeable undercoverage when the true background is complex.
    - **Exact $\chi^2$ $p$-value mapping:** Steepens envelope tails (artificially narrows $2\sigma$/$3\sigma$ intervals) and cannot be applied to unbinned fits.
- **Known Breakdowns & Combine Implementation Traps:**
  1. **No universal sample-size-invariant penalty $c$:** Dauncey et al. Sec. 4 explicitly show that as sample size $N \to \infty$, statistical error shrinks as $1/\sqrt{N}$ while functional-form bias stays fixed, so the optimal penalty $c$ decreases with $N$; analyzers must still validate coverage with pseudo-experiments generated from diverse truth families!
  2. **Bimodal uncertainty distribution in toys:** When toys jump between low-order and high-order functions at the envelope crossing, the fitted $\sigma_\mu$ distribution becomes bimodal, breaking naive pull Gaussianity.
  3. **Combinatorial explosion ($M^K$) & Heuristic Minimization (`CascadeMinimizer.cc:472–477`):** With $K$ categories each having $M$ candidate PDFs (e.g., 14 categories $\times$ 5 families $= 5^{14} \approx 6 \times 10^9$ combinations), exhaustive evaluation (`--cminRunAllDiscreteCombinations`) is impossible. Combine defaults to an **iterative coordinate-descent sweep** over discrete indices terminating at `--cminDiscreteMinTol` (default `0.001`) or **15 iterations**—which is not guaranteed to find the global discrete minimum when categories share strongly correlated continuous signal nuisances.
  4. **Hidden Interaction with Analytic BB-lite (`CascadeMinimizer.cc:534–535`):** During discrete minimization, Combine **silently forces `MINIMIZER_no_analytic = 1`** (turning off analytic Barlow-Beeston!) and restores it afterwards—a potential performance/consistency surprise in hybrid template+multipdf combinations.

---

### Deep Dive 2.6 — Goodness-of-Fit Tests (Baker–Cousins Saturated, KS, AD)
*Sources: Baker & Cousins (1984, NIM 221, 437), Demortier (CDF/ANAL/JET/CDFR/3419), Combine `src/GoodnessOfFit.cc`.*

- **Baker & Cousins (1984) Saturated Poisson Deviance:**
  $$\chi^2_{\lambda,p} = 2\sum_{i=1}^{N_{\text{bins}}} \left[ y_i(\hat\mu,\hat\nu) - n_i + n_i \ln\frac{n_i}{y_i(\hat\mu,\hat\nu)} \right] \qquad (0 \ln 0 \equiv 0)$$
  Asymptotically $\chi^2_{N_{\text{bins}} - N_{\text{free}}}$ *only* when $n_i$ are unweighted integer Poisson counts with sufficiently large expectations $y_i$.
- **Four Critical Breakdowns & Combine-Specific Quirks (verified in `src/GoodnessOfFit.cc`):**
  1. **Combine's saturated GoF INCLUDES nuisance pull $\chi^2$ (`GoodnessOfFit.cc:159–232`):** Because Combine attaches the original `constraints` PDFs to the saturated model and minimizes both `nominal_nll` and `saturated_nll`, at the saturated optimum $\hat\nu_{\text{sat}} = y$, so:
     $$q_{\text{sat}}^{\text{Combine}} = 2\sum_i \left[y_i(\hat\mu,\hat\nu) - n_i + n_i\ln\frac{n_i}{y_i(\hat\mu,\hat\nu)}\right] + \sum_{k \in \text{Gauss}} \hat\nu_k^2 + \dots$$
     Consequently, a model with large nuisance pulls gives a large $q_{\text{sat}}$ even if bin yields match data perfectly—and the effective number of degrees of freedom is *not* simply $N_{\text{bins}} - N_{\text{params}}$ (making toy calibration mandatory!).
  2. **Weighted data & empty/low bins break $\chi^2$ asymptotics:** If observed data has non-integer weights $w_i$ (e.g., background-subtracted or prescaled data), $\text{Var}(w_i) = \sum w^2 \ne \sum w$, so $\chi^2_{\lambda,p}$ is **not** $\chi^2$-distributed even at huge counts. Similarly, empty/sparse bins ($y_i \lesssim 5$) distort the $\chi^2$ tail. **CMS StatCom mandate:** NEVER compute saturated GoF $p$-values from a $\chi^2$ table; ALWAYS generate frequentist toys (`-t N --toysFrequentist`)!
  3. **Silent auto-binning of unbinned data (`GoodnessOfFit.cc:447`):** Calling `--algo saturated` on an unbinned `RooDataSet` silently creates a `RooDataHist` using whatever default binning happens to be attached to the observable (default 100 bins in RooFit), making the test statistic silently dependent on an invisible binning choice!
  4. **KS & AD Implementation Quirks (`GoodnessOfFit.cc:305, 405–408, 437–441`):**
     - Combine **sums** per-category KS distances across channels (`std::accumulate`) rather than taking the maximum (the `max` logic is literally commented out on lines 437–441!).
     - Both KS and AD ignore total normalization (pure shape tests) and are ill-defined for multi-dimensional observables.
     - In `v11.1.0`, `EvaluateADDistance` divided by `current_cdf_val` without guarding `current_cdf_val == 0` (data falling in a zero-prediction bin); fixed only in `main` (commit `5c37300`, setting AD to $+\infty$).

---

### Deep Dive 2.7 — Look-Elsewhere Effect (Gross & Vitells 2010)
*Sources: Davies (1987), Gross & Vitells (2010, `arXiv:1005.1891v3`), Vitells & Gross (2011), Combine `test/leeFromUpcrossings.py`.*

- **Why Wilks Breaks Down:** In a resonance search over unknown mass $m \in [m_{\min}, m_{\max}]$, the nuisance parameter $m$ is **unidentified under the null hypothesis** ($\mu = 0$); thus $q_0(\hat m) = \max_m q_0(m)$ does *not* follow $\frac{1}{2}\chi^2_1$ or $\chi^2_2$.
- **Gross–Vitells / Davies Bound (`arXiv:1005.1891` Eqs. 2–7):**
  For a $\chi^2_s$ process $q(\theta)$ over 1D range $\theta \in [\theta_{\min}, \theta_{\max}]$:
  $$P\!\left(\max_\theta q(\theta) > c\right) \le P(\chi^2_s > c) + \langle N(c) \rangle, \qquad \langle N(c) \rangle = \langle N(c_0) \rangle \left(\frac{c}{c_0}\right)^{(s-1)/2} e^{-(c - c_0)/2}$$
  where $\langle N(c_0) \rangle$ is the mean number of upcrossings above a low reference level $c_0$.
  - **Optimal $c_0$:** Minimizes variance at $c_0 = s - 1$; for $s = 1$ (one-sided $q_0$), $c_0 \to 0$ (practically $c_0 \approx 0.5$ or $Z_0 = 0$ via $\hat\mu$ zero-crossings), needing only $\sim 100$ background toys instead of $\mathcal{O}(10^7)$ for $5\sigma$!
  - **Trial factor scaling ($s = 1$):** $\text{trial}\# = p_{\text{glob}}/p_{\text{loc}} \approx 1 + \sqrt{\pi/2}\,\mathcal{N}\,Z_{\text{fix}}$, growing **linearly with $Z_{\text{fix}}$** (not constant $\mathcal{N}$, because scanning mass introduces an effective extra degree of freedom inside each independent resolution window!).
- **Breakdown Modes & Combine's `test/leeFromUpcrossings.py` Trap:**
  - Breaks when local $q_0(m)$ deviates from asymptotic $\chi^2_1$ (low counts) or in $\ge 2$D parameter scans (e.g., mass + width, requiring the 2D Euler characteristic generalization of Vitells & Gross 2011).
  - **Physicist-code caveat in `test/leeFromUpcrossings.py`:** Combine has **no native `-M` method for LEE**; the lone helper script `test/leeFromUpcrossings.py` reads a *single* `TGraph` (e.g., the observed mass scan) and estimates $\langle N(c_0)\rangle \approx N_{\text{obs}} \pm \sqrt{N_{\text{obs}}}$. Applying this directly to observed data at default $Z_0 = 1$ gives huge statistical uncertainty on $N_{\text{obs}}$ and is **biased upward if a real signal peak exists in the scan** (and prior to Nov 2026 commit `7252f69` in `main`, the script didn't even sort the mass points before counting upcrossings!). Proper CMS practice is to run `Significance` mass scans on $\sim 100$ background-only toys and average upcrossings at $c_0 \approx 0.5$.

---

### Deep Dive 2.8 — Simplified Likelihoods & Statistical Model Publication
*Sources: `CMS-NOTE-2017-001`, Buckley, Citron, Fichet, Kraml, Waltenberger & Wardle (2019, `arXiv:1809.05548v2`, JHEP 04 (2019) 064), Cranmer et al. (2022, SciPost Phys. 12, 037), Combine `docs/part3/simplifiedlikelihood.md` & `test/simplifiedLikelihoods/`.*

- **Symmetric SL (`CMS-NOTE-2017-001`):** Replaces hundreds of correlated nuisances with one multivariate normal shift $\vec\theta \sim \mathcal{N}(0, \Sigma)$ per bin: $n_{b,I} = \bar n_{b,I} + \theta_I$ (requires only mean vector $\vec m_1$ and covariance matrix $m_{2,IJ}$ from `FitDiagnostics --saveOverallShapes --numToysForShape 2000` with signal regions masked!).
  - **Failure mode:** Allows **unphysical negative background yields** (e.g., 11.6% negative-yield probability in skewed tails of Buckley et al. Fig. 8) and severely misestimates limits when systematics are log-normal or gamma-distributed (e.g., low-count control regions).
- **Asymmetric / Quadratic SL v2 (`arXiv:1809.05548`):** Extends the Central Limit Theorem to next-to-leading order (skewness) using diagonal quadratic shifts:
  $$n_{b,I}(\theta_I) = a_I + b_I \theta_I + c_I \theta_I^2, \qquad \vec\theta \sim \mathcal{N}(0, \bm\rho)$$
  with exact closed-form moment inversion from $(m_{1,I}, m_{2,IJ}, m_{3,I})$ (Eqs. 9–12 of `arXiv:1809.05548`). Combine natively exports `total_M1`, `total_M2`, `total_M3` via `test/simplifiedLikelihoods/makeLHInputs.py` (`--saveShapes --saveWithUnc`).
- **Five Exact Mathematical Breakdowns of Simplified Likelihood v2:**
  1. **Hard Skewness Existence Ceiling (`arXiv:1809.05548` Sec. 2.2):** Real solutions to the moment inversion exist **if and only if**:
     $$8\,m_{2,II}^3 \ge m_{3,I}^2 \iff |\gamma_{1,I}| \equiv \frac{|m_{3,I}|}{m_{2,II}^{3/2}} \le \sqrt{8} \approx 2.828$$
     For a single log-normal uncertainty $\text{LN}(0, \sigma^2)$, this ceiling is breached at $\sigma \approx 0.69$ (~100% relative uncertainty); for a Gamma/Poisson control region `gmN N`, at $N \le 0.5$. Beyond this bound, SL v2 has **no real solution**.
  2. **Artificial Cutoff / Pileup Wall:** Even below the ceiling (e.g., $\sigma \approx 0.45$, skew $\sim 100\text{--}150\%$, bin 86 of Buckley et al.'s LHC mockup), the parabola $a_I + b_I\theta_I + c_I\theta_I^2$ has a hard lower vertex $n_{\min,I} = a_I - b_I^2/(4c_I)$ that creates a non-physical spike/cutoff in the yield distribution.
  3. **Dimensionality Rank Condition ($N_{\text{syst}} \ge N_{\text{bins}}$):** If the original model has fewer independent systematic sources than bins, the covariance matrix $m_{2,IJ}$ is singular/rank-deficient (requiring aggregation via `aggregateCFG.py`).
  4. **Neglected Off-Diagonal Skewness ($\gamma_{IJK}$) & Signal-Background Correlations:** Drops mixed third moments ($I, J, K$ not all equal) and assumes signal and background systematic uncertainties are uncorrelated (otherwise $a, b, c, \bm\rho$ depend on the signal strength $\vec\alpha$, defeating fast external recasting).
  5. **Moment Estimation Noise:** Extracting $m_{3,I}$ via MC toys requires **5,000–10,000 toys** for small $c_I$ (2,500 toys for ~10% precision when skewness is strong); Combine's default `--numToysForShape 200` is grossly insufficient!
- **Modern Shift (SciPost Phys. 12, 037, 2022):** Because of these breakdowns, CMS and ATLAS increasingly publish **full statistical models** (Combine datacards/workspaces on HEPData alongside `pyhf` JSON workspaces) rather than relying solely on Simplified Likelihoods.

---

### Deep Dive 2.9 — Large-Scale LHC Combinations & CMS StatCom Practices
*Sources: CMS Run 1 Higgs (`arXiv:1412.8662v2`, HIG-14-009), ATLAS+CMS Run 1 Higgs (`arXiv:1606.02266`, HIGG-2015-07), CMS Statistics Committee public guidance.*

The Run 1 Higgs combinations were the engineering crucible that forced Combine to scale to **$\sim 600$ categories and $\sim 4,200$ nuisance parameters** (`arXiv:1606.02266` Sec. 3.2), codifying enduring Combine workflows:
1. **Four-Way Uncertainty Breakdown (`stat`, `expt`, `thbgd`, `thsig`):** Computed by sequentially freezing nuisance groups (`--freezeNuisanceGroups`) and subtracting variances in quadrature ($\sigma_{\text{group}}^2 = \sigma_{\text{with}}^2 - \sigma_{\text{without}}^2$). **Subtlety:** `stat` freezes *all constrained nuisances* (including MC stats, which belong in `expt`!), while **keeping unconstrained data-driven background shape/normalization parameters floating** so control-region statistical uncertainty stays in `stat` (`arXiv:1606.02266` lines 4437–4443).
2. **Post-Fit Asimov = Parametric Bootstrap:** Expected uncertainties are evaluated on the **post-fit Asimov** (nuisance parameters set to $\hat{\vec\nu}$ from data fit, POIs set to SM values) rather than pre-fit, following Efron (1979) / `arXiv:1412.8662` Sec. 2.2.
3. **Multi-Quadrant Envelopes for Interference Models:** In $\kappa$-framework models with negative interference ($H\to\gamma\gamma$ $t$–$W$ loop, $gg\to ZH$, $tH$), Minuit gets trapped in single sign quadrants. Both Run 1 papers explicitly run separate scans initialized in every sign quadrant ($\lambda_{WZ} \gtrless 0$, $\lambda_{tg} \gtrless 0$, $\kappa_F \gtrless 0$) and take the point-by-point minimum NLL envelope.
4. **Non-Wilks Hypothesis Tests via Toys:** For the degenerate-state test ($\text{rank}(\mathcal{M})=1$ vs. $\text{rank}(\mathcal{M})=5$ with all 23 POIs constrained $\ge 0$ for convergence, `arXiv:1606.02266` Sec. 5.3), Wilks' theorem is invalid due to positivity boundaries and rank constraints; the compatibility $p$-value $(29 \pm 2)\%$ was extracted strictly via pseudo-data generated at the rank-1 best fit.
5. **Summary of Public CMS StatCom Recommendations:**
   - Use `autoMCStats 10` (threshold 10 effective unweighted events) as the standard default for template analyses; verify with threshold 0 if bins hover near 10.
   - Always validate `AsymptoticLimits` / `Significance` with `HybridNew` toys in low-count or boundary-dominated regimes.
   - Always run `GoodnessOfFit --algo saturated` with `--toysFrequentist` (and check per-channel GoF + nuisance pulls/impacts) before unblinding.
   - Use `RooMultiPdf` discrete profiling (with bias/coverage toy validation) for parametric bump hunts rather than single-function additive bias systematics.

---

## Part 3: Paper (`v9.2.0`) vs. Current Combine (`v11.1.0` & `main`) Reality

Between the version documented in `arXiv:2404.06614` (**`v9.2.0`**, March 2024) and the current release (**`v11.1.0`**, Sept 28, 2026) plus recent **`main`** commits (through Nov 11, 2026), Combine underwent its largest architectural modernization since `v8`.

### Release Trajectory Matrix (`v9.2.0` $\to$ `v11.1.0` $\to$ `main`)

| Version | Release Date | Target Stack | Headline Architectural / Statistical Changes |
| :--- | :--- | :--- | :--- |
| **`v9.2.0`** | 2024-03-21 | CMSSW `11_3_4` (ROOT 6.22–6.26) | **Version documented in `arXiv:2404.06614`.** Added `CAT23001` cards, STXStoSMEFT model (#855), accelerated interference models (#842), new logger (#868), random start points (#713), `--floatNuisances` regex (#851). |
| **`v9.2.1`** | 2024-04-11 | CMSSW `11_3_4` | Ordered collections in `text2workspace.py` (#936) fixing nondeterministic nuisance parameter ordering! |
| **`v10.0.0`–`v10.0.2`** | 2024-06 to 2024-07 | CMSSW `14_1_0` (ROOT $\ge$ 6.30, EL9) | **Absorbed `combineTool.py`** from CombineHarvester (#902/#970); updated Feldman-Cousins logic (#966); `StatAnalysis` compat (#967); `shapeN` + `CMSHistFunc` bugfixes (#995); approximate impacts docs (#985). |
| **`v10.1.0`** | 2025-02-14 | ROOT 6.32.06 | **`shapeU` freely-floating shape nuisances** (#1040); global NLL backend selector `--nllbackend` (#1018/#1028); `--fromfile` CSV grid points (#937); **`PROOF` removed** from `HybridNew` (#1033); `RooMultiPdf` standardized (#1024); `CombineMathFuncs` free-function refactoring (#1017). |
| **`v10.2.0`–`v10.2.1`** | 2025-04 to 2025-05 | ROOT 6.32+ | **First RooFit Clad AD integration** (#1019, experimental); optional `vdt` (`-DUSE_VDT=FALSE`, #1046); **`HLFactory` removed** (#1055); `diffNuisances.py` pull protection (#1012/#1072); `CMSHistErrorPropagator` ROOT $\ge$ 6.32 fix (#1074). |
| **`v10.3.0`–`v10.3.3`** | 2025-10 to 2025-11 | ROOT 6.32–6.36 | **Python 2 dropped** (#1139); **`SequentialMinimizer` removed** (#1134); CMake-only standalone/Conda build + Apple Silicon M1/M2 fix (#1142/#1143); codegen restricted to ROOT 6.36+ (#1160); `VerticalInterpPdf` codegen (#1060); `scripts/fitRooFitAD.py` (#1170); `RooRealVar` clamping (#1166); `shapeN` bugfix (#1144); `combineCreateNLL` Python utility (#1183). |
| **`v10.4.1`–`v10.4.2`** | 2025-12 | ROOT 6.36 | **Analytical Barlow-Beeston moved before likelihood evaluation** (#1137); non-uniform binning codegen for `FastVerticalInterpHistPdf2` (#1188); CVMFS Apptainer precompiled image docs (#1190). |
| **`v10.5.0`–`v10.5.1`** | 2026-02 to 2026-03 | ROOT 6.36 / CMSSW 16 | **`--signalStrengthForExpected mu0`** in `AsymptoticLimits` (#1128); **`debugChains.py`** MCMC trace debugger (#1236); runtime error when `--setParameters` sets out-of-range value (#1209); `RooParametricHist` codegen (#1217); `ProcessNormalization::doEval()` (#1221); pick-a-toy option (#1200). |
| **`v10.6.0`–`v10.6.1`** | 2026-04 to 2026-07 | ROOT 6.36 | **`pixi` (`pixi.toml`) standalone installation** (#1257); macOS `combineTool.py` `__main__` guard (#1242); `ShapeTools` rebinned histogram memory leak fix (#1240/#1241); drop unused systematics (#1238); Combine AI Agent tutorial (#1256). |
| **`v11.0.0`** | 2026-07-24 | **CMSSW `16_0_0` (ROOT 6.36.07)** | Official major bump targeting CMSSW `16_0_0` + ROOT `6.36.07`; `pixi` CI & `pandas` fix (#1259/#1260). |
| **`v11.1.0`** | 2026-09-28 | CMSSW `16_0_0` / ROOT 6.36–6.40 | **Current recommended release.** LHC-HXSWG **YR5** cross-section/BR updates (#1255); discrete profiling algorithm docs (#1268); `RooDoubleCBFast` tail integral stability near $n_1, n_2 \approx 1$ (#1253); `RooBernsteinFast` schema evolution (#1250); ROOT master cache removal fixes (#1269); `USE_VDT` disabled for dev3 (#1265/#1281). |
| **`main` (post-`v11.1.0`)** | 2026-09 to 2026-11 | ROOT 6.36–6.40.04 | **`HybridNew` `rAbsAcc`/`rRelAcc` AND-fix** (`rAbsAcc=0`, `rRelAcc=0.05`, `684754e`); **`RooPower` Clad codegen + custom pullback** avoiding $1/\|c+1\|^2$ divergence at $c=-1$ (`0dd4f49`); channel masking + codegen gradients on RooFit backends (`cf375fc`); `CMSHistSumWrapper`/`CMSHistFuncWrapper` analytic integrals; flat-constraint prefit uncertainty fix (`6983f28`); **AD GoF $=\infty$** on zero-prediction bin (`5c37300`); vertical morphing sentry rebuild after workspace copy (`960061b`); `leeFromUpcrossings.py` mass sorting (`7252f69`); STXS$\to$EFT & `shapeU` docs (`2105aa3`, `170831c`). |

---

### Detailed Evolution Analysis Across Five Pillars

#### 1. ROOT/RooFit Automatic Differentiation (Clad) & NLL Backends
- **Completely absent from the 2024 paper**, AD is the biggest technical push of the `v10`/`v11` era.
- **Architecture:** Core math kernels were factored into header-only free functions in `interface/CombineMathFuncs.h` (`smoothStepFunc`, `fastVerticalInterpHistPdf2`, `logKappaForX`, `processNormalization`, `verticalInterpolate`, `parametricHistEvaluate`, etc.) so ROOT 6.36+'s RooFit code-squashing engine can emit a single C++ function and differentiate it via **Clad** (Clang reverse-mode AD plugin).
- **CLI invocation (still marked experimental!):** `src/FitterAlgoBase.cc:88` exposes:
  ```
  --nllbackend <combine|cpu|legacy|codegen>   # Help text literally: "DEBUG OPTION, DO NOT USE!"
  ```
  plus `codegen_no_grad` in `src/Combine.cc:1342` and standalone driver `scripts/fitRooFitAD.py`.
- **Current Coverage vs. Hard Blockers (`docs/root_ad_development_notes.md` & `main`):**
  - *Working / added by `v11.1.0` + `main`:* `FastVerticalInterpHistPdf2` (including non-uniform bins), `ProcessNormalization`, `VerticalInterpPdf`, `RooParametricHist`, `RooPower` (with custom Clad pullback using `std::expm1` + Taylor expansion around $c = -1$ in `main` commit `0dd4f49`), and channel masking (`main` commit `cf375fc`).
  - *Still broken / restricted in `v11.1.0`:*
    1. **`autoMCStats` (`RooRealSumPdf` / `CMSHistErrorPropagator`):** Lacks analytical integral hook for RooFit codegen (fails with `An analytical integral function for class "RooRealSumPdf" has not yet been implemented`).
    2. **Discrete profiling (`RooMultiPdf`):** Fails on ROOT $< 6.38$ because `RooCategory` discrete indices are not `RooAbsReal` (explicitly guarded in `src/Combine.cc`, throwing `runtime_error` telling users to fall back to `--nllbackend combine` unless ROOT $\ge 6.38$).
    3. **`LnGamma` differentiation:** Clad falls back to numerical differentiation for `TMath::LnGamma` with compiler warnings.

#### 2. Standalone Packaging & Ecosystem Cleanup
- **2024 Paper (`v9.2.0`):** Centered on `CMSSW_11_3_4` (SLC7 / Apptainer) and Docker `combine-standalone:v9.2.0`, requiring separate installation of `CombineHarvester` for `combineTool.py`.
- **`v11.1.0` Reality (`docs/index.md`):**
  - **CMSSW `16_0_0` (ROOT `6.36.07`, EL9)** is the primary CMS release.
  - **Zero-CMSSW standalone builds:** Pure **CMake** (legacy Conda makefiles deleted in `v10.3.0`), official **`conda-forge`** recipe (Linux + macOS Intel & Apple Silicon M1/M2!), and one-command **`pixi run install`** via repository-shipped `pixi.toml` (`v10.6.1`/`v11.0.0`).
  - **CVMFS one-liner:** `source /cvmfs/cms.cern.ch/cat/combine_env.sh` wraps the unpacked Apptainer container (note: no batch submission in this mode).
  - **`combineTool.py` built-in:** Integrated directly into Combine since `v10.0.0` (eliminating the CombineHarvester dependency for Impacts, job splitting, and plotting).
  - **Legacy removals:** Python 2 (`v10.3.0`), `PROOF` parallelization (`v10.1.0`), RooStats `HLFactory` (`v10.2.0`), `SequentialMinimizer` (`v10.3.0`); `vdt` made optional (`-DUSE_VDT=FALSE`).

#### 3. New Statistical & Modeling Features Post-`v9.2.0`
- **`shapeU` (`v10.1.0` #1040, documented in `main` `170831c`):** Shape analogue of `lnU`—vertical template interpolation with a flat uniform nuisance on $[-1, 1]$ instead of a unit Gaussian.
- **`--signalStrengthForExpected <mu0>` (`v10.5.1` #1128):** Computes `AsymptoticLimits` expected median/bands from an Asimov dataset generated at $\mu_0 \ne 0$ (while preserving the $\mu=0$ denominator in $\text{CL}_s$; *not* supported in toy-based `HybridNew`!).
- **`debugChains.py` (`v10.5.1` #1236):** Native MCMC chain diagnostics (trace plots, burn-in inspection, credible intervals & upper/lower limits from `--saveChain`).
- **`--fromfile <file.csv>` (`v10.1.0` #937):** Arbitrary user-supplied scan point lists from CSV.
- **Physics Models & Theory Inputs:** `STXStoEFTModel.py` (HEL stages 0/1/1.1) and `STXStoSMEFTModel.py` (Stage 1.2 SMEFT with 60+ Wilson coefficients, linear vs. linear+quadratic, eigenvalue pruning—documented in `main/docs/part2/hstxsmodels.md`), `InterferenceModels.py` (`CMSInterferenceFunc`), and **LHCHXSWG YR5** tables (`v11.1.0` #1255).

#### 4. High-Impact Bugfixes & Footgun Eliminations (`v10` $\to$ `v11.1.0` $\to$ `main`)
1. **`HybridNew` Premature Termination Trap (LIVE in `v11.1.0`, fixed in `main` `684754e`):** Up through `v11.1.0`, `HybridNew` defaulted to `rAbsAcc = 0.1` and `rRelAcc = 0.05` and stopped when `limitErr < std::max(rAbsAcc, rRelAcc * limit)` (i.e., **EITHER** criterion met!). For any analysis with limit $r \ll 1$ (e.g., $r = 0.05$), `rAbsAcc = 0.1` terminated the search immediately at $\sim 200\%$ relative error! In `main`, Combine changed the default to `rAbsAcc = 0` (off), `rRelAcc = 0.05`, and switched the logic to require **BOTH** enabled criteria.
2. **Nondeterministic Workspace Nuisance Ordering (fixed `v9.2.1` #936 & `v10.0.0` #940):** Python `set`/`dict` iteration in `text2workspace.py` previously produced non-reproducible parameter ordering in workspaces, subtly shifting Minuit2 convergence trajectories! Fixed via ordered collections.
3. **Silent Out-of-Range `--setParameters` (fixed `v10.5.1` #1209):** Setting a parameter outside its RooRealVar range via CLI previously silently clamped or ignored it; now throws a runtime error (after `v10.3.2` #1166 added explicit clamping checks).
4. **Workspace Copy Breaking Vertical Morphing (`main` `960061b` / `8c96306`):** Copying a workspace broke morphing parameter sentries so shape PDFs stopped tracking nuisance updates—silent wrong fits until patched in Oct 2026!
5. **Pre-fit Uncertainties for Flat Constraints (`main` `6983f28`):** `FitDiagnostics` pre-fit constraint fit misreported pre-fit uncertainties for models containing `lnU` / `shapeU` / `unif`; fixed in Oct 2026 so flat-constrained parameters have no pre-fit uncertainty.
6. **Analytical Barlow-Beeston Ordering (`v10.4.1` #1137):** Moved analytical BB-lite profiling strictly *before* likelihood evaluation, eliminating stale-cache edge cases.

#### 5. Persistent Physicist-Code Quirks & Legacy Baggage Still Present in `v11.1.0`
- **Coarse default Minuit2 tolerance (`0.1`):** `CascadeMinimizer::defaultMinimizerTolerance_ = 1e-1` (`src/CascadeMinimizer.cc:37`), meaning EDM stops at $10^{-4} \times 0.1 = 10^{-5}$ (or coarser in strategy 0), causing visible jitter in `deltaNLL` scans and impacts unless tightened via `--cminDefaultMinimizerTolerance 1e-3`.
- **Shared `smoothRegion` cross-talk (`ShapeTools.py:912–940`):** A single scaled shape systematic (`0.5`) shrinks $q$ for every shape systematic on that `(channel, process)`.
- **Silent `MINIMIZER_no_analytic = 1` override during discrete profiling (`CascadeMinimizer.cc:534–535`):** Temporarily disables analytic BB profiling while looping over `RooMultiPdf` indices.
- **Unphysical secondary minimum under `autoMCStats`:** Yield-proportional error scaling in `CMSHistErrorPropagator` remains by design.
- **Hidden `GoodnessOfFit` behaviors:** Saturated GoF includes nuisance pull $\chi^2$ terms and silently auto-bins unbinned data; multi-category KS sums distances instead of taking the max.
- **Documentation drift even inside `v11.1.0`:** `docs/index.md` claims "four required dependencies" then lists three (lines 119–124), states `LCG_106` has ROOT 6.32 "like CMSSW_16_0_0" (line 161, whereas CMSSW `16_0_0` ships ROOT `6.36.07`), says the latest Docker tag is `v10.6.0` (line 257), and misspells "ombineTool" (line 320).

---

## Part 4: Capability-Gap Comparison Against `combine-fit` `v0.3.2`

Status definitions relative to `combine-fit` `v0.3.2` (per `combine_fit_baseline.md`):
- **`Covered`**: Full mathematical & functional parity with Combine `v11.1.0` for the feature's documented scope.
- **`Partial`**: Core use cases supported, with specific sub-features, options, or edge regimes not yet implemented.
- **`Missing`**: Not present in `combine-fit` `v0.3.2`.
- **`Intentionally Divergent`**: Deliberately differs from Combine to avoid silent failures, numerical traps, or physicist-code footguns.

| Category | Combine Capability / Feature (`arXiv:2404.06614` & `v11.1.0`/`main`) | `combine-fit` `v0.3.2` Status | Detailed Gap & Baseline Notes |
| :--- | :--- | :---: | :--- |
| **Inputs & Model Primitives** | ASCII counting & binned template (`TH1`) datacards, `shapes ... FAKE`, `combineCards`-style multi-channel cards | **Covered** | Native Rust `hep-root` reader + parser; no ROOT/CMSSW dependency. |
| | `lnN` (symmetric & asymmetric $C^2$ quintic `logKappaForX`), `lnU`, `gmN` (incl. `gmN 0`) | **Covered** | Exact match to `CombineMathFuncs.h::logKappaForX` and `ModelTools.py` `lnU` $\in [-1,1]$. |
| | Template shape morphing: `shape`, `shapeN`, `shapeU`, `shape?` | **Covered** | Matches Combine `v10.1.0`+ `shapeU` and $C^2$ quintic vertical morphing (`smoothStepFunc`). |
| | `rateParam` (constants, bounded ranges, `@0` algebraic formulas), `extArg`, `flatParam`, `param` (sym & asym), `group` | **Covered** | Full formula parser and parameter constraint support. |
| | `autoMCStats` (BB-lite analytic profiling + below-threshold per-process Poisson/Gaussian) | **Partial** | Core math covered (plus secondary-minimum check in `FitDiagnostics`); **missing** `autoMCStats` NP naming in `--setParameters`/`--freezeParameters` and `rgx{...}` patterns. |
| | Legacy/rare constraint types: `gmM`, `trG`, `unif`, `dFD`/`dFD2`, `constr` (arbitrary formula constraints) | **Missing** | Not supported in `v0.3.2` (note `constr` is used for unfolding regularization and sum rules). |
| | `nuisance edit` directives (`add`/`drop`/`rename`/`changepdf`/`merge`/`freeze`/`split`) | **Missing** | Not supported in `v0.3.2`. |
| | `RooWorkspace` inputs, unbinned datasets, parametric PDFs (`RooAbsPdf`, `RooParametricHist`, `RooDoubleCBFast`, `RooBernsteinFast`) | **Missing** | `combine-fit` operates strictly on binned datacards + `TH1` templates. |
| | Discrete profiling (`RooMultiPdf` envelope, `cFactor=0.5`, iterative coordinate minimization) | **Missing** | Requires parametric multi-PDF workspaces. |
| | Custom `PhysicsModel`s (`-P`, `floatingXSHiggs`, multi-POI, $\kappa$-framework, `STXStoSMEFT`, `InterferenceModels`, negative `r` / custom scaling) | **Missing** | Single signal strength POI `r` ($\ge 0$ default); negative `--rMin` intentionally rejected or unsupported for multi-POI models. |
| **Statistical Methods** | `-M AsymptoticLimits` (observed + expected median/$\pm 1\sigma$/$\pm 2\sigma$ CLs via Asimov) | **Partial** | Core observed + expected bands covered; **missing** `--signalStrengthForExpected mu0` (`v10.5.1`). |
| | `-M Significance` (asymptotic $q_0$ observed & expected) | **Covered** | Full asymptotic $q_0$ and signed significance parity. |
| | `-M MultiDimFit` (`none`, `singles`, `grid`) | **Partial** | Single-POI `none`, `singles`, `grid` covered; **missing** multi-POI, `cross`, `contour2d`, `random`, `fixed`, `--fromfile`, `--saveNLL`, `--saveWorkspace`/`--snapshotName`. |
| | `-M FitDiagnostics` (`fit_s`, `fit_b`, pre/post-fit shapes, pulls, uncertainties) | **Partial** | Core fits, pulls, shapes, and `fitDiagnostics*.root` (without RooFit objects) covered; **missing** `--saveOverallShapes` (needed for Simplified Likelihood covariance export) and `RooFitResult` serialization. |
| | `-M GoodnessOfFit --algo saturated` (with `--toysFrequentist`) | **Covered** | Baker-Cousins saturated GoF + frequentist toys supported. |
| | `-M GoodnessOfFit --algo KS` & `--algo AD` | **Missing** | Not implemented in `v0.3.2`. |
| | `-M HybridNew` (toy-based CLs `LHC`/`LEP`/`TEV`, toy significance, Profiled Feldman-Cousins `LHC-feldman-cousins`, grid merge) | **Missing** | Major gap for low-count, boundary, and non-Wilks analyses. |
| | `-M BayesianSimple` & `-M MarkovChainMC` (`debugChains.py`) | **Missing** | No Bayesian posterior integration or MCMC sampler in `v0.3.2`. |
| | `-M ChannelCompatibilityCheck` | **Missing** | Not implemented in `v0.3.2`. |
| | Look-Elsewhere Effect (`leeFromUpcrossings.py`) & Simplified Likelihood export (`test/simplifiedLikelihoods/`) | **Missing** | Neither LEE upcrossing helper nor SL moment exporter (`M1/M2/M3`) is present. |
| **Diagnostics & Tooling** | Impacts (`combineTool.py -M Impacts` + `plotImpacts.py`), per-bin $z$-scores, `ValidateDatacards.py` | **Covered** | Built-in Impacts, per-bin $z$-scores, and `ValidateDatacards.py` parity + extra linting. |
| | Toy serialization & reuse (`-M GenerateOnly`, `--saveToys`, `--toysFile`, `-D`) | **Missing** | Toys are not saved/loaded across separate invocations. |
| **Optimization, Precision & Safety** | Analytic gradients & optimization engine (Combine `v11.1.0` Minuit2 FD / experimental Clad AD vs. `combine-fit` Rust exact analytic gradient + L-BFGS-B + Newton/Hessian) | **Intentionally Divergent** | `combine-fit` ships exact analytic gradients natively (incl. `autoMCStats`, where Combine's Clad AD still fails!) and fits to tight tolerance (`1e-6` vs. Combine's coarse `0.1`) with multi-start `--starts N` and 2,000 shape toys (vs. Combine's 200). |
| | Empty-bin floor (`CropUnderflows` / `1e-9` clamp in `FastVerticalInterpHistPdf2`) | **Intentionally Divergent** | `combine-fit` does not silently inject a `1e-9` floor into empty bins. |
| | Silent footguns (mixed/duplicate nuisances, `r` as `rateParam`, negative `--rMin`, out-of-range unconstrained params, `--cl 1`, `inf`/`nan`, single-point ranges, spurious `autoMCStats` secondary minima) | **Intentionally Divergent** | `combine-fit` fails loudly with explicit diagnostics and checks for secondary `autoMCStats` minima instead of silently clamping, freezing at midpoint, or accepting bad fits. |
