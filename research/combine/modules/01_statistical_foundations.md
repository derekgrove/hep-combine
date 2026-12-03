# Module 01: Foundations & Statistical Theory of CMS Combine (`v11.1.0` + `main`)

**Study Target:** CMS Combine `v11.1.0` (2026-09-28) and `v11.1.0 -> main` delta (through 2026-11-11), compared against `combine-fit v0.3.2`.  
**Worker:** Worker 1A — Foundations & Statistical Theory  
**Primary Sources Covered:** `docs/index.md`, `docs/what_combine_does/{introduction,model_and_likelihood,fitting_concepts,statistical_tests}.md`, `docs/what_combine_does/CombineLikelihoodEqns.{png,pptx}`, CMS Combine reference paper (`arXiv:2404.06614v2`), plus cited statistical theory foundations (`CCGV 2010/2011 arXiv:1007.1727v3`, `Gross & Vitells 2010 arXiv:1005.1891v3`, `Conway 2011 arXiv:1103.0354v1`), cross-referenced against `docs/part3/{commonstatsmethods,runningthetool,nonstandard}.md`, `docs/part4/usefullinks.md`, `releases_v8_to_v11.md`, `v11_to_main_docs.diff`, `main_recent_commits.txt`, and `combine_fit_baseline.md`.

---

## 1. Scope & Source Coverage Table

| Source File | Role in Study | Coverage Confirmation |
|---|---|---|
| `combine_v11_1_0/docs/index.md` (346 lines) | Assigned Primary | Read verbatim L1–L346: package overview, `v11.1.0` / CMSSW `16_0_0` & legacy install paths, standalone CMake/LCG/conda/pixi/Apptainer/Docker, CombineHarvester relationship, citation. |
| `combine_v11_1_0/docs/what_combine_does/introduction.md` (56 lines) | Assigned Primary | Read verbatim L1–L56: high-level capabilities (model building, statistical tests, validation/inspection, pandas tabular input, physics models). |
| `combine_v11_1_0/docs/what_combine_does/model_and_likelihood.md` (396 lines) | Assigned Primary | Read verbatim L1–L396: observation models, binned/unbinned primary & auxiliary likelihoods, normalization/asymmetric log-normal, vertical shape morphing, Barlow-Beeston MC stats, parametric & combined likelihoods. |
| `combine_v11_1_0/docs/what_combine_does/fitting_concepts.md` (158 lines) | Assigned Primary | Read verbatim L1–L158: MLE, Bayesian posterior, conditioning/profiling/marginalization, frequentist confidence vs. Bayesian credible regions, Neyman construction, Minos & Hessian approximations. |
| `combine_v11_1_0/docs/what_combine_does/statistical_tests.md` (278 lines) | Assigned Primary | Read verbatim L1–L278: hypothesis tests, p-value tails, likelihood-ratio test statistics ($t_\mu$, $\tilde{t}_\mu$, $q_0$, $\tilde{q}_\mu$), $\mathrm{CL}_s$, saturated/KS/AD GoF, channel compatibility. |
| `cleaned/CombineLikelihoodEqns_slides.txt` (18 lines) + `docs/what_combine_does/CombineLikelihoodEqns.png` | Assigned Primary | Read slide text verbatim L1–L18 and visually inspected the full rendered equation diagram PNG; cataloged exact formula discrepancies vs. `model_and_likelihood.md` and `arXiv:2404.06614`. |
| `papers/combine_paper_2024_2404.06614.md` (L1–L3006 + refs) | Assigned Primary | Read full scientific body & all 60 references verbatim (Sec. 0.1–0.7, Eqs. (1)–(42), Tables 0.4.1–0.6.8, Datacards 1–5; skipped author list L3007–L4141). |
| `papers/ccgv_asymptotics_2010_1007.1727.md` (2137 lines) | Cited Theory | Read verbatim L1–L2137: Wilks/Wald derivations, Asimov dataset & $\sigma_A$, exact asymptotic PDFs/CDFs/p-values/bands for $t_\mu$, $\tilde{t}_\mu$, $q_0$, $q_\mu$, $\tilde{q}_\mu$, and $-2\ln(L_{s+b}/L_b)$. |
| `papers/gross_vitells_lee_2010_1005.1891.md` (567 lines) | Cited Theory | Read verbatim L1–L567: Davies bound, upcrossings $\langle N(c_0)\rangle$, effective regions $\mathcal{N}$, and asymptotic linear trial-factor scaling for the Look-Elsewhere Effect (LEE). |
| `papers/conway_nuisances_morphing_2011_1103.0354.md` (553 lines) | Cited Theory | Read verbatim L1–L553: historical origin of vertical morphing, Barlow-Beeston iterative discontinuity pathology in Minuit, and Barlow-Beeston-lite quadratic closed form. |
| `combine_v11_1_0/docs/part3/{commonstatsmethods,runningthetool}.md`, `nonstandard.md` (LEE), `part4/usefullinks.md` | Cross-Reference | Read verbatim (`commonstatsmethods.md` L1–L1160, `runningthetool.md` L1–L359, `nonstandard.md` L1110–L1129, `usefullinks.md` L1–L107) to verify exact CLI flags, LEP/TEV/LHC/FC/Bayesian/GoF/LEE/Asimov mechanics. |
| `releases_v8_to_v11.md`, `v11_to_main_docs.diff`, `main_recent_commits.txt` | Version Delta | Read `v8.0.0 -> v11.1.0` release history (L1–L532), complete `v11.1.0 -> main` docs diff (L1–L245), and all 130 recent commits on `main`. |
| `combine_fit_baseline.md` (617 lines) | Baseline Reference | Read verbatim L1–L617 (two byte-paginated passes) for exact `combine-fit v0.3.2` capability-gap classification. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 Full Statistical Model & Observable/Parameter Factorization

Combine constructs a statistical model $p_{\mathcal{M}}(\text{data}; \vec{\Phi})$ parameterized by real parameters $\vec{\Phi} = (\vec{\mu}, \vec{\nu})$ partitioned into **parameters of interest (POIs)** $\vec{\mu}$ and **nuisance parameters (NPs)** $\vec{\nu}$, over observables partitioned into **primary observables** $\vec{x}$ and **auxiliary (global) observables** $\vec{y}$ (`combine_paper_2024` Sec. 0.3, Eq. (1)–(4); `model_and_likelihood.md` L5–L119):

$$p(\vec{x}, \vec{y}; \vec{\mu}, \vec{\nu}) = p(\vec{x}; \vec{\mu}, \vec{\nu}) \prod_{k=1}^{N_E} p_k(y_k; \nu_k), \qquad p(\vec{x}; \vec{\mu}, \vec{\nu}) = \prod_{c=1}^{N_C} p_c(x_c; \vec{\mu}, \vec{\nu})$$

For a dataset of independent observations $\{\vec{x}_d\}$, the full likelihood factorizes into primary and auxiliary terms:

$$\mathcal{L}(\vec{\mu}, \vec{\nu}) = \mathcal{L}_{\mathrm{primary}}(\vec{\mu}, \vec{\nu}) \cdot \mathcal{L}_{\mathrm{auxiliary}}(\vec{\nu}) = \left(\prod_{d} p(\vec{x}_d; \vec{\mu}, \vec{\nu})\right) \left(\prod_{k=1}^{N_E} p_k(y_k; \nu_k)\right)$$

**Structural assumptions:**
1. All channels $c \in \{1, \dots, N_C\}$ are statistically independent (enabling multi-analysis combination by multiplying channel likelihoods).
2. All auxiliary observables $y_k$ are mutually independent and independent of $\vec{x}$; each constrained NP $\nu_k$ is paired with a unique global observable $y_k$.
3. Multiple occurrences of the same NP name across channels/datacards share a **single** $\nu_k$ and **single** $p_k(y_k; \nu_k)$ (100% correlation), provided the constraint PDF type matches. Partial or arbitrary correlations must be diagonalized into orthogonal eigen-nuisances by the user (`combine_paper_2024` L1157; `usefullinks.md` L95).
4. **Coordinate invariance:** Only the coupled pair $(n^{\mathrm{exp}}(\nu),\, p(y;\nu))$ is physically meaningful; any smooth reparameterization of $\nu$ transforms both while leaving $\mathcal{L}$ invariant (`model_and_likelihood.md` L115–L118).

#### Why Combine Explicitly Separates Nuisance Parameters ($\nu$ / $\theta$) from Global Observables ($y$ / $\tilde{\theta}$)

In RooStats/Combine nomenclature, the parameter $\nu_k$ (often written $\theta_k$ in LHC Higgs notes and CCGV) is a **model parameter** varied during optimization, while $y_k$ (often written $\tilde{\theta}_k$ or `<name>_In` in `FitDiagnostics`) is an **auxiliary measurement datum** held constant during a given fit:

1. **Frequentist constraint interpretation:** $p_k(y_k; \nu_k)$ is the sampling PDF of an external calibration measurement $y_k$ given true underlying value $\nu_k$.
2. **Frequentist parametric bootstrap (`--toysFrequentist`, LHC/TEV toys):** To evaluate test-statistic sampling distributions under hypothesis $\vec{\mu}$, Combine fixes $\nu_k$ to its conditional MLE $\hat{\hat{\nu}}_k(\vec{\mu})$ from observed data, generates primary toy data $\vec{x}^{\mathrm{toy}} \sim p(\vec{x}; \vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))$, **and fluctuates each global observable** $y_k^{\mathrm{toy}} \sim p_k(y_k; \hat{\hat{\nu}}_k(\vec{\mu}))$ (`combine_paper_2024` L1717–L1718; `runningthetool.md` L199). During the fit to that toy, $\nu_k$ floats while $y_k^{\mathrm{toy}}$ is held fixed.
3. **Hybrid-Bayesian marginalization toys (default `-t N`, LEP style):** Global observables remain fixed at nominal $y_{k,0}$, while each toy draws $\nu_k^{\mathrm{toy}} \sim p_k(\nu_k | y_{k,0}) \propto p_k(y_{k,0}; \nu_k)\pi_k(\nu_k)$ (with flat prior $\pi_k = \text{const}$, `combine_paper_2024` Eq. (3), L180–L190) before generating $\vec{x}^{\mathrm{toy}} \sim p(\vec{x}; \vec{\mu}, \vec{\nu}^{\mathrm{toy}})$.
4. **Exact Asimov dataset construction (`-t -1`, `AsymptoticLimits`):** An Asimov dataset is defined so that its unconstrained MLE recovers the generating parameters $(\vec{\mu}', \vec{\nu}')$ (`CCGV 2011` Sec. 3.2, Eqs. (23)–(26)). For $\partial \ln\mathcal{L}_A / \partial \nu_k = 0$ to hold simultaneously at $(\vec{\mu}', \vec{\nu}')$, **both** the primary counts must equal their expectations $n_{cb,A} = n_{cb}^{\mathrm{exp}}(\vec{\mu}', \vec{\nu}')$ **and** every global observable must be shifted to $y_{k,A} = \nu'_k$ (so $\partial \ln p_k(y_{k,A}; \nu_k)/\partial \nu_k|_{\nu_k = \nu'_k} = 0$). Without separating $y_k$ from $\nu_k$, a post-fit (a-posteriori) Asimov dataset built at $\hat{\hat{\vec{\nu}}}(0) \neq \vec{\nu}_0$ would suffer a nonzero constraint pull at $\nu_k = \hat{\hat{\nu}}_k(0)$ and fail to peak at $\hat{\mu} = 0$.

---

### 2.2 Primary Observation Models

#### 2.2.1 Counting Experiment & Binned Template Likelihood

A counting analysis is the $N_B^c = 1$ special case of the binned template likelihood (`combine_paper_2024` Eqs. (5), (10); `model_and_likelihood.md` L76–L88, L133–L143):

$$\mathcal{L}_{\mathrm{primary}}^{\mathrm{binned}}(\vec{\mu}, \vec{\nu}) = \prod_{c=1}^{N_C} \prod_{b=1}^{N_B^c} \mathrm{Poiss}\!\left(n_{cb};\, n_{cb}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu})\right), \qquad \mathrm{Poiss}(n; \lambda) = \frac{\lambda^n e^{-\lambda}}{n!}$$

For non-integer Asimov bin counts $n_{cb} \in \mathbb{R}_{\ge 0}$, the $n!$ normalization constant cancels in all likelihood ratios and is omitted (`combine_paper_2024` L1710; `CCGV 2011` L742–L745). The expected event count in channel $c$, bin $b$ is (`model_and_likelihood.md` L142):

$$n_{cb}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu}) = \max\!\left(0,\; \sum_{p} M_{cp}(\vec{\mu})\, N_{cp}(\nu_G, \vec{\nu}_L, \vec{\nu}_S, \vec{\nu}_\rho)\, \omega_{cbp}(\vec{\nu}_S) + E_{cb}(\vec{\mu}, \vec{\nu}, \vec{\nu}_B)\right)$$

where:
- $M_{cp}(\vec{\mu})$ is the **physics model** scaling. In the default `PhysicsModel`, a single POI $\mu \equiv r$ scales all signal processes ($p \le 0$ in the datacard process-ID row) and leaves backgrounds ($p > 0$) unchanged:
  $$M_{cp}(\mu) = \begin{cases} \mu & \text{if } p \in \text{signal} \ (\text{id} \le 0) \\ 1 & \text{if } p \in \text{background} \ (\text{id} > 0) \end{cases}$$
  Custom Python physics models (e.g., `MultiSignalModel`, `floatingXSHiggs`, STXS-to-EFT/SMEFT, interference models) define arbitrary $M_{cp}(\vec{\mu})$ (which can also depend on $\vec{\nu}$ in `combine_paper_2024` Eq. (11)).
- $N_{cp}$ is the product of all overall process normalization modifiers (Sec. 2.3).
- $\omega_{cbp}(\vec{\nu}_S)$ is the vertically morphed bin template yield before overall normalization scaling (Sec. 2.4).
- $E_{cb}(\vec{\mu}, \vec{\nu}, \vec{\nu}_B)$ is the bin-wise MC statistical uncertainty term (Sec. 2.5).

#### 2.2.2 Unbinned / Parametric Extended Maximum Likelihood

For continuous observables $\vec{x}$ described by RooFit `RooAbsPdf` functions $\mathrm{pdf}_{cp}(\vec{x}; \vec{\mu}, \vec{\nu})$, Combine builds an **extended maximum likelihood** per channel (`model_and_likelihood.md` L90–L98, L328–L353; `combine_paper_2024` Eq. (18), L918–L938):

$$\mathcal{L}_{\mathrm{primary}}^{\mathrm{parametric}}(\vec{\mu}, \vec{\nu}) = \prod_{c} \left[ \mathrm{Poiss}\!\left(n_{c,\mathrm{tot}}^{\mathrm{obs}};\, n_{c,\mathrm{tot}}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu})\right) \prod_{i=1}^{n_{c,\mathrm{tot}}^{\mathrm{obs}}} \sum_{p} f_{cp}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu})\, \mathrm{pdf}_{cp}(\vec{x}_i; \vec{\mu}, \vec{\nu}) \right]$$

where:
$$n_{cp}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu}) = n_{0}^{cp}\, \eta_{cp}^{\mathrm{ws}}(\vec{\mu}, \vec{\nu})\, M_{cp}(\vec{\mu})\, N_{cp}(\nu_G, \vec{\nu}_L, \vec{\nu}_\rho), \qquad n_{c,\mathrm{tot}}^{\mathrm{exp}} = \max\!\left(0, \sum_p n_{cp}^{\mathrm{exp}}\right), \qquad f_{cp}^{\mathrm{exp}} = \frac{n_{cp}^{\mathrm{exp}}}{\sum_{p'} n_{cp'}^{\mathrm{exp}}}$$

Here $\eta_{cp}^{\mathrm{ws}}$ is an optional `RooAbsReal` named `<pdfname>_norm` automatically detected in the input `RooWorkspace` (`combine_paper_2024` L556, L929). Shape uncertainties enter directly through parameters of $\mathrm{pdf}_{cp}$ constrained by `param` or floating via `flatParam` (there are no template $\vec{\nu}_S$ terms).

**Parametric PDFs on binned data (`RooDataHist`):** Combine converts the primary likelihood to the binned Poisson product $\prod_c \prod_b \mathrm{Poiss}(n_{cb}^{\mathrm{obs}}; n_{cb}^{\mathrm{exp}})$. By default, RooFit evaluates $\mathrm{pdf}_{cp}$ at the **bin centers** $x_b$ (accurate only when bins are narrow compared to PDF curvature). For wide bins, Combine provides `RooParametricShapeBinPdf` to integrate exactly over each bin (`combine_paper_2024` Eq. (19)):

$$f_p(x_b; \vec{\mu}, \vec{\nu}) = \int_{\mathrm{bin}\, b} f_p(x; \vec{\mu}, \vec{\nu})\,\mathrm{d}x$$

#### 2.2.3 Hybrid Template + Parametric Multi-Channel Combination

Template channels and parametric channels combine directly by multiplying their primary likelihoods under a shared $\mathcal{L}_{\mathrm{auxiliary}}$ (`model_and_likelihood.md` L391):

$$\mathcal{L}_{\mathrm{combined}} = \left(\prod_{c \in \mathrm{template}} \mathcal{L}_{\mathrm{primary}}^{c}\right) \left(\prod_{c \in \mathrm{parametric}} \mathcal{L}_{\mathrm{primary}}^{c}\right) \cdot \mathcal{L}_{\mathrm{auxiliary}}$$

---

### 2.3 Normalization Modifiers & Nuisance Constraint PDFs

The overall process normalization factor is a product across all nuisance classes (`model_and_likelihood.md` L185; `combine_paper_2024` Table 0.4.1):

$$N_{cp} = N_0(\nu_G) \prod_{n} \kappa_n^{\nu_{L,n}} \prod_{a} \left[\kappa_a^{\mathrm{A}}\!\left(\nu_{L(S)}^a, \kappa_a^+, \kappa_a^-\right)\right]^{\nu_{L(S)}^a} \prod_{r} F_r(\vec{\nu}_\rho)$$

#### Asymmetric Log-Normal Interpolation (`AsymPow` / `CombineMathFuncs::logKappaForX`)

For an asymmetric `lnN` ($\kappa^-/\kappa^+$) or the factored normalization ratio $\kappa_s^{\pm} = \sum_b \omega_b^{s,\pm} / \sum_b \omega_b^0$ of a `shape`/`shapeN` template (`model_and_likelihood.md` L197–L210; `combine_paper_2024` Table 0.4.1 L496–L505):

$$f(\nu; \kappa^-, \kappa^+) = \left[\kappa^{\mathrm{A}}(\nu, \kappa^+, \kappa^-)\right]^{\nu} = \begin{cases} (\kappa^+)^{\nu}, & \nu \ge 0.5 \\ (\kappa^-)^{-\nu}, & \nu \le -0.5 \\ \exp\!\big(\nu\, K(\kappa^-, \kappa^+, \nu)\big), & -0.5 < \nu < 0.5 \end{cases}$$

where the smooth interpolating exponent is:

$$K(\kappa^-, \kappa^+, \nu) = \frac{1}{2}\left[ (\ln\kappa^+ - \ln\kappa^-) + \frac{1}{4}(\ln\kappa^+ + \ln\kappa^-)\, I(\nu) \right] = \frac{1}{8}\left[ 4\ln\!\left(\frac{\kappa^+}{\kappa^-}\right) + \ln(\kappa^+\kappa^-)\, I(\nu) \right]$$

with the odd quintic smoothstep polynomial:

$$I(\nu) = 48\nu^5 - 40\nu^3 + 15\nu$$

**Exact boundary & continuity properties:**
- $I(\pm 0.5) = \pm 4$, $I'(\pm 0.5) = 0$, $I''(\pm 0.5) = 0$, guaranteeing $f(\nu)$ is $C^2$-continuous everywhere on $\mathbb{R}$.
- Evaluation at $\nu = +1$ gives $\kappa^+$; at $\nu = -1$ gives $(\kappa^-)^{-(-1)} = \kappa^-$; at $\nu = 0$ gives $1$.
- Symmetric reduction: when $\kappa^- = 1/\kappa^+$, $\ln(\kappa^+\kappa^-) = 0$ and $K = \ln\kappa^+$, recovering $f(\nu) = (\kappa^+)^\nu$ identically.
- Notice $I(\nu) = \frac{1}{2} J(2\nu)$ where $J(u) = 3u^5 - 10u^3 + 15u$ is the exact same $C^2$ smoothstep used in vertical template morphing (Sec. 2.4).

#### Complete Auxiliary Constraint PDF Catalog

| Uncertainty Type | Datacard Directive | Multiplicative / Yield Effect $f(\nu)$ | Auxiliary Constraint PDF $p_k(y_k; \nu_k)$ | Default $(\nu_k, y_k)$ | Default Parameter Range |
|---|---|---|---|---|---|
| **Symmetric Log-Normal** | `lnN` ($\kappa$) | $\kappa^{\nu}$ ($\nu = \ln f / \ln\kappa$) | $\mathcal{N}(y; \nu, 1) = \frac{1}{\sqrt{2\pi}}e^{-\frac{1}{2}(\nu - y)^2}$ | $\nu = 0,\; y = 0$ | $[-7, 7]^\dagger$ |
| **Asymmetric Log-Normal** | `lnN` ($\kappa^-/\kappa^+$) | $[\kappa^{\mathrm{A}}(\nu, \kappa^+, \kappa^-)]^{\nu}$ | $\mathcal{N}(y; \nu, 1)$ | $\nu = 0,\; y = 0$ | $[-7, 7]^\dagger$ |
| **Gamma (CR / MC stats)** | `gmN N` ($\alpha$, rate $= N\alpha$) | $\nu / N$ (so rate $\to \alpha\nu$) | $\mathcal{P}(y; \nu) = \nu^y e^{-\nu} / y!$ ($\equiv \Gamma(\nu; y)$ as likelihood) | $\nu = N+1,\; y = N$ | Function of $N$ (kept in all methods) |
| **Log-Uniform** | `lnU` ($\kappa$) | $\kappa^{\nu}$ (scales in $[1/\kappa, \kappa]$) | $\mathcal{U}$ on $[-1, 1]$ (flat; no pull, no pre-fit err)$^*$ | $\nu = 0$ (no $y$ in frequentist fits)$^*$ | $[-1, 1]$ |
| **Template Shape (linear)** | `shape` ($\epsilon_s$) | Asym. log-normal norm + direct vertical morphing | $\mathcal{N}(y; \nu, 1)$ | $\nu = 0,\; y = 0$ | $[-4, 4]^\dagger$ |
| **Template Shape (log)** | `shapeN` ($\epsilon_s$) | Asym. log-normal norm + log vertical morphing | $\mathcal{N}(y; \nu, 1)$ | $\nu = 0,\; y = 0$ | $[-7, 7]^\dagger$ |
| **Freely-Floating Shape** | `shapeU` ($\epsilon_s$) | Same vertical morphing as `shape` | Flat on $[-1, 1]$ (no Gaussian penalty) | $\nu = 0$ | $[-1, 1]$ |
| **Parametric Gaussian** | `param V U` | Direct parameter of `RooAbsPdf` or formula | $\mathcal{N}(y; \nu, U)$ | $\nu = V,\; y = V$ | $[V-4U, V+4U]$ or `[min,max]` |
| **Asym. Parametric Gaussian** | `param V -U_-/+U_+` | Direct parameter of `RooAbsPdf` or formula | Dimidated (bifurcated) Gaussian (Barlow 2003) | $\nu = V,\; y = V$ | Explicit `[min,max]` or $\pm 4\sigma$ |
| **Rate Parameter** | `rateParam` | Direct multiplier $\nu_\rho$ or `TFormula` $F_r(\vec{\nu}_\rho)$ | None (or $\mathcal{U}$ if paired with `flatParam` + `--X-assign-flatParam-prior`) | `initial_value` | Unbounded or `[min,max]` |
| **Unconstrained Param** | `flatParam` / `extArg` | Direct parameter / formula argument | None (or $\mathcal{U}$ with `--X-assign-flatParam-prior` for Bayesian/Hybrid) | Workspace `getVal()` / `extArg` value | Workspace `[min,max]` / `[const]` |
| **Generic Model Constraint** | `constr formula args delta` | Multiplies primary likelihood directly (not a single NP) | $\frac{1}{\delta\sqrt{2\pi}} \exp\!\left(-\frac{1}{2}(g(\vec{\mu})/\delta)^2\right)$ (`combine_paper_2024` Eq. (22)) | N/A | N/A |

$^\dagger$ Ranges $[-7, 7]$ (`lnN`, `shapeN`, `autoMCStats`) and $[-4, 4]$ (`shape`) are applied at workspace construction (`ModelTools.py`), **kept** in `Significance`, `AsymptoticLimits`, `GoodnessOfFit`, and dataset generation, but **stripped** by `FitterAlgoBase::optimizeBounds` in `FitDiagnostics` and `MultiDimFit` (`combine_fit_baseline.md` L277–L282, L575–L577).  
$^*$ See Section 4.1 regarding the conflicting `lnU` formula in `combine_paper_2024` Table 0.4.1 vs. actual Combine behavior.

---

### 2.4 Template Shape Morphing (Vertical Interpolation)

For each channel $c$ and process $p$ (indices dropped), Combine strictly **factorizes** shape and normalization effects of each shape systematic $s$ with nominal histogram $\omega_b^0$ and variation histograms $\omega_b^{s,\pm}$ (`model_and_likelihood.md` L216–L258; `combine_paper_2024` Eqs. (12)–(15)):

1. **Normalization change** is factored into $N_{cp}$ as an asymmetric log-normal with $\kappa_s^{\pm} = \sum_b \omega_b^{s,\pm} / \sum_b \omega_b^0$.
2. **Fractional shape templates** are computed as $f_b^0 = \omega_b^0 / \omega^0$ (where $\omega^0 = \sum_{b'} \omega_{b'}^0$) and $f_b^{s,\pm} = \omega_b^{s,\pm} / \sum_{b'} \omega_{b'}^{s,\pm}$.
3. **Vertical morphing** constructs the morphed bin yield via either direct (`shape`) or logarithmic (`shapeN`) interpolation:

$$\omega_b(\vec{\nu}_S) = \begin{cases} \max\!\left(0,\; \omega^0\left(f_b^0 + \sum_{s} F(\nu_s, \delta_b^{s,+}, \delta_b^{s,-}, \epsilon_s)\right)\right) & \text{(direct: \texttt{shape})} \\ \max\!\left(0,\; \omega^0 \exp\!\left(\ln f_b^0 + \sum_{s} F(\nu_s, \Delta_b^{s,+}, \Delta_b^{s,-}, \epsilon_s)\right)\right) & \text{(logarithmic: \texttt{shapeN})} \end{cases}$$

where $\delta_b^{s,\pm} = f_b^{s,\pm} - f_b^0$ and $\Delta_b^{s,\pm} = \ln(f_b^{s,\pm} / f_b^0)$. The scaling factor $\epsilon_s$ comes from the datacard entry (default $1$; setting $\epsilon_s = 1/X$ tells Combine that the input Up/Down histograms correspond to $\nu_s = \pm X$). Defining $\nu' = \nu_s \epsilon_s$, $q = \min_{s'}(\epsilon_{s'})$ over all shape systematics affecting that process in that channel, and $\bar{\nu} = \nu' / q$, the $C^2$-smooth interpolation function is:

$$F(\nu, \delta^+, \delta^-, \epsilon) = \begin{cases} \frac{1}{2}\nu' \left((\delta^+ - \delta^-) + \frac{1}{8}(\delta^+ + \delta^-)\left(3\bar{\nu}^5 - 10\bar{\nu}^3 + 15\bar{\nu}\right)\right), & -q < \nu' < q \\ \nu' \delta^+, & \nu' \ge q \\ -\nu' \delta^-, & \nu' \le -q \end{cases}$$

**Properties & historical contrast:**
- Unlike Conway's (2011) original quadratic-in-$[-1,1]$ / linear-outside vertical morphing (`conway_nuisances_morphing_2011` Eq. (7)), which is only $C^1$-continuous at $|\nu| = 1$ (discontinuous second derivative causing Minuit Hessian jitter), Combine's degree-6 polynomial ($F$ has $\nu' \cdot \bar{\nu}^5$) achieves $C^2$ continuity across $|\nu'| = q$.
- `shapeN` avoids hard zero-clipping at small bin fractions and behaves smoothly near zero, but requires strictly positive $f_b^{s,\pm}, f_b^0 > 0$.
- **Subtle global coupling:** Because $q = \min_{s'} \epsilon_{s'}$ is shared across all shape systematics on a given $(c, p)$, adding one systematic with $\epsilon = 0.5$ shrinks the polynomial transition region $[-q, q]$ from $[-1, 1]$ to $[-0.5, 0.5]$ for *all* other shape systematics on that same process!

---

### 2.5 MC Statistical Uncertainties (`autoMCStats`: Barlow-Beeston & Barlow-Beeston-Lite)

Finite Monte Carlo template statistics are incorporated via `<channel> autoMCStats <threshold> [include-signal] [hist-mode]` (`combine_paper_2024` Sec. 0.4.2, Eqs. (16)–(17), L849–L904; `model_and_likelihood.md` L260–L284; `conway_nuisances_morphing_2011` Sec. 5). For each bin $b$ with $n^{\mathrm{threshold}} \ge 0$:

1. Compute total background yield $\omega_{b,\mathrm{tot}} = \sum_{p \in \mathrm{bkg}} \omega_{bp}^0$ and quadrature error $e_{b,\mathrm{tot}} = \sqrt{\sum_{p \in \mathrm{bkg}} e_{bp}^2}$ from `TH1::GetBinError` (including signal if enabled).
2. If $e_{b,\mathrm{tot}} = 0$, skip bin $b$ (no MC-stat NP created).
3. Compute the effective unweighted event count $\omega_{b,\mathrm{tot}}^{\mathrm{eff}} = \mathrm{round}(\omega_{b,\mathrm{tot}}^2 / e_{b,\mathrm{tot}}^2)$.

- **Case A — Barlow-Beeston-lite ($\omega_{b,\mathrm{tot}}^{\mathrm{eff}} > n^{\mathrm{threshold}}$):** A single unit-Gaussian NP $\nu$ with $p(y; \nu) = \mathcal{N}(y; \nu, 1)$ (default $\nu = y = 0$) represents the combined bin error:
  $$E_{cb}(\vec{\mu}, \vec{\nu}, \nu) = \nu \left(\sum_{p} \left(e_{cpb}\, N_{cp}\, M_{cp}(\vec{\mu}, \vec{\nu})\right)^2\right)^{1/2}$$
  **Analytic profiling (`MINIMIZER_analytic`, default):** Writing the bin prediction as $\beta \mu_{\mathrm{bin}}$ with relative error $\sigma_\beta$ and Gaussian penalty $\frac{(\beta-1)^2}{2\sigma_\beta^2}$ (`conway_nuisances_morphing_2011` Eqs. (10)–(11)), setting $\partial(-\ln\mathcal{L})/\partial\beta = 0$ yields the exact closed-form quadratic equation:
  $$\beta^2 + (\mu_{\mathrm{bin}}\sigma_\beta^2 - 1)\beta - n_{\mathrm{bin}}\sigma_\beta^2 = 0$$
  Eliminating $\beta$ analytically prevents the convergence-step discontinuities of iterative per-process Barlow-Beeston minimization from corrupting Minuit's finite-difference Hessian (`conway_nuisances_morphing_2011` L353–L371), and drastically reduces minimizer dimensionality.

- **Case B — Per-process full Barlow-Beeston ($\omega_{b,\mathrm{tot}}^{\mathrm{eff}} \le n^{\mathrm{threshold}}$):** One NP per process is created, split by per-process effective events $\omega_{bp}^2 / e_{bp}^2$ relative to $n^{\mathrm{threshold}}$:
  - Processes $\alpha$ with $\omega_{b\alpha}^2 / e_{b\alpha}^2 < n^{\mathrm{threshold}}$: **Poisson constraint** $p(y_\alpha; \nu_\alpha) = \mathcal{P}(y_\alpha; \nu_\alpha)$ with defaults $y_\alpha = \nu_\alpha = \omega_{b\alpha}^{\mathrm{eff}}$.
  - Processes $\beta$ with $\omega_{b\beta}^2 / e_{b\beta}^2 \ge n^{\mathrm{threshold}}$: **Gaussian constraint** $p(y_\beta; \nu_\beta) = \mathcal{N}(y_\beta; \nu_\beta, 1)$ with defaults $y_\beta = \nu_\beta = 0$.
  $$E_{cb}(\vec{\mu}, \vec{\nu}, \vec{\nu}_\alpha, \vec{\nu}_\beta) = \sum_{\alpha}^{\mathrm{Poisson}} \left(\frac{\nu_\alpha}{y_\alpha} - 1\right) \omega_{c\alpha b}\, N_{c\alpha}(\vec{\nu})\, M_{c\alpha}(\vec{\mu}, \vec{\nu}) + \sum_{\beta}^{\mathrm{Gaussian}} \nu_\beta\, e_{c\beta b}\, N_{c\beta}(\vec{\nu})\, M_{c\beta}(\vec{\mu}, \vec{\nu})$$

---

### 2.6 Likelihood-Based Fitting Concepts

#### Point Estimation & Sub-Model Reduction (`fitting_concepts.md` L13–L67)
- **Unconditional MLE (overall best fit):** $(\hat{\vec{\mu}}, \hat{\vec{\nu}}) = \arg\max_{\vec{\mu}, \vec{\nu}} \mathcal{L}(\vec{\mu}, \vec{\nu})$ (minimizing $-\ln\mathcal{L}$).
- **Conditional MLE:** For fixed POIs $\vec{\mu}$, $\hat{\hat{\vec{\nu}}}(\vec{\mu}) = \arg\max_{\vec{\nu}} \mathcal{L}(\vec{\mu}, \vec{\nu})$.
- **Three sub-model operations:**
  1. *Conditioning:* Fix $\vec{\nu} = \vec{\nu}_0 \implies \mathcal{L}_{\mathrm{cond}}(\vec{\mu}) = \mathcal{L}(\vec{\mu}, \vec{\nu}_0)$ (used by `--freezeParameters`, `--fastScan`).
  2. *Profiling:* Maximize over $\vec{\nu}$ at every $\vec{\mu} \implies \mathcal{L}_{\mathrm{prof}}(\vec{\mu}) = \mathcal{L}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))$ (standard frequentist treatment in LHC).
  3. *Marginalization:* Integrate over $\vec{\nu}$ weighted by prior $\implies \mathcal{L}_{\mathrm{int}}(\vec{\mu}) = \int \mathcal{L}(\vec{\mu}, \vec{\nu}) \prod_k \pi_k(\nu_k)\,\mathrm{d}\vec{\nu}$ (Bayesian posterior and Hybrid-Bayesian Cousins-Highland limits, `combine_paper_2024` Eq. (26)).
- **Profile Likelihood Ratio:**
  $$\lambda(\vec{\mu}) = \frac{\mathcal{L}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))}{\mathcal{L}(\hat{\vec{\mu}}, \hat{\vec{\nu}})} \in [0, 1], \qquad q(\vec{\mu}) = -\ln\lambda(\vec{\mu}) \equiv \texttt{deltaNLL}, \qquad t(\vec{\mu}) = -2\ln\lambda(\vec{\mu}) = 2\,\texttt{deltaNLL}$$

#### Uncertainties, Confidence Intervals & Nuisance Impacts
1. **Hesse (quadratic / Fisher approximation):** Compute the Hessian of the negative log-likelihood at the MLE (`combine_paper_2024` Eq. (40)):
   $$H_{ij} = \left.\frac{\partial^2 (-\ln\mathcal{L})}{\partial \Phi_i \partial \Phi_j}\right|_{\vec{\Phi} = \hat{\vec{\Phi}}}, \qquad V = H^{-1}, \qquad \Delta\Phi_k = \sqrt{V_{kk}}$$
   Always produces symmetric intervals; exact only when $-\ln\mathcal{L}$ is locally quadratic and away from parameter boundaries. (Minuit runs Hesse only at strategy $\ge 1$; `--robustHesse=1` computes a stabilized Hessian/covariance).
2. **Minos / Profile-Likelihood Intervals (`--algo singles`, `--minos all`, `--robustFit=1`):** For each parameter $\mu_i$ individually (profiling all other parameters, including other POIs if `--floatOtherPOIs=1`), solve for the lower and upper crossings $\mu_i^{\pm}$ where:
   $$-\ln\lambda(\mu_i^{\pm}) = \frac{1}{2} F^{-1}_{\chi^2_1}(1-\alpha) \quad \Longleftrightarrow \quad -2\ln\lambda(\mu_i^{\pm}) = F^{-1}_{\chi^2_1}(1-\alpha)$$
   For $1\sigma$ ($\mathrm{CL} = 68.27\%$), the crossing is $-\ln\lambda = 0.5$ ($-2\ln\lambda = 1.0$). For $n$-dimensional joint regions (`--algo cross`, `--algo contour2d`, `--algo grid`), the contour satisfies $-2\ln\lambda(\vec{\mu}) = F^{-1}_{\chi^2_n}(1-\alpha)$ (e.g., $2.30$ for 2D 68.27% CL, i.e., `deltaNLL` $= 1.15$; `combine_paper_2024` L2103–L2109).
3. **Nuisance Parameter Impacts (`combine_paper_2024` Eq. (42)):** For a POI $\mu$ and nuisance parameter $\nu_k$ with post-fit value $\hat{\nu}_k$ and 1D uncertainties $\Delta^{\pm}\nu_k$:
   $$\Delta\mu^{\pm} = \hat{\mu}\!\left(\hat{\nu}_k \pm \Delta^{\pm}\nu_k\right) - \hat{\mu}$$
   where $\hat{\mu}(\hat{\nu}_k \pm \Delta^\pm \nu_k)$ is the conditional MLE of $\mu$ with $\nu_k$ fixed at its $\pm 1\sigma$ post-fit bounds and all other nuisances profiled.

#### Wilks' Theorem, Wald Approximation, and Asimov Variance (`CCGV 2011` Sec. 3.1–3.2)

Under regularity conditions (large sample size $N$, true parameter in the interior of parameter space, identifiable parameters under $H_0$, nested models; `statistical_tests.md` L111 citing Algeri et al. `arXiv:1911.10237`), **Wald's theorem (1943)** gives for a 1D POI when data are generated under true strength $\mu'$:

$$-2\ln\lambda(\mu) = \frac{(\mu - \hat{\mu})^2}{\sigma^2} + \mathcal{O}(1/\sqrt{N}), \qquad \hat{\mu} \sim \mathcal{N}(\mu', \sigma^2)$$

Hence $t_\mu = -2\ln\lambda(\mu)$ follows a **noncentral chi-square distribution** with 1 degree of freedom and noncentrality parameter $\Lambda = (\mu - \mu')^2 / \sigma^2$ (for $r$ POIs: $\chi^2_r(\Lambda_r)$ with $\Lambda_r = (\vec{\mu} - \vec{\mu}')^T \tilde{V}^{-1} (\vec{\mu} - \vec{\mu}')$, `CCGV 2011` Eqs. (19)–(21)). In the null case $\mu' = \mu$ ($\Lambda = 0$), this reduces to **Wilks' theorem (1938)**: $-2\ln\lambda(\mu) \sim \chi^2_r$.

Two estimators of $\sigma$ exist (`CCGV 2011` Sec. 3.2, Eqs. (28)–(32)):
1. **Fisher information on Asimov dataset:** $V_{jk}^{-1} = -E[\partial_j \partial_k \ln\mathcal{L}] = -\partial_j \partial_k \ln\mathcal{L}_A$, yielding $\sigma^2 = (V)_{00}$.
2. **Asimov profile likelihood ratio (used by Combine):** Evaluate $q_{\mu, A} = -2\ln\lambda_A(\mu)$ on the Asimov dataset generated at $\mu'$ and invert Wald's formula:
   $$\sigma_A^2 = \frac{(\mu - \mu')^2}{q_{\mu, A}} \quad \Big(\text{for } \mu'=0:\; \sigma_A^2 = \frac{\mu^2}{q_{\mu,A}};\quad \text{for discovery } \mu=0:\; \sigma_A^2 = \frac{\mu'^2}{q_{0,A}}\Big)$$
   `CCGV 2011` (L836–L858) demonstrates that $\sigma_A$ outperforms the Fisher Hessian because it absorbs higher-order $\mathcal{O}(1/\sqrt{N})$ curvature terms and remains exact for the median whenever $q(\hat{\mu})$ is merely *monotonic* in $\hat{\mu}$ (a much weaker condition than global quadraticity).

#### Pre-fit (A-Priori) vs. Post-fit (A-Posteriori) Asimov Datasets

| Property | Pre-fit (A-Priori) Asimov | Post-fit (A-Posteriori) Asimov |
|---|---|---|
| **Generating NPs** | Nominal pre-fit values $\vec{\nu}_0$ (or `--setParameters` / snapshot) | Conditional MLE $\hat{\hat{\vec{\nu}}}(\mu')$ fitted to **observed data** at fixed $\mu'$ |
| **Global observables $y_k$** | Nominal $y_{k,0}$ (or shifted to $\vec{\nu}'$ if `--toysFrequentist --bypassFrequentistFit`) | Shifted to $y_{k,A} = \mathrm{clamp}(\hat{\hat{\nu}}_k(\mu'),\, y_k^{\min}, y_k^{\max})$ |
| **Blind to observed data?** | **Yes** (valid for pre-unblinding optimization) | **No** (depends on observed data!) |
| **Where it is Combine's default** | `Significance -t -1 --expectSignal 1`, `MultiDimFit -t -1`, `FitDiagnostics -t -1` | **`AsymptoticLimits`** (default!), **`HybridNew --LHCmode LHC-limits`** |
| **How to flip behavior** | Add `--toysFrequentist` (for post-fit) | Add `--run blind` or `--noFitAsimov` / `--bypassFrequentistFit` (for pre-fit) |

---

### 2.7 Complete Taxonomy of Statistical Test Statistics

#### 2.7.1 Two-Sided & Unified Confidence-Interval Test Statistics ($t_\mu$, $\tilde{t}_\mu$, $q_{\mathrm{FC}}$)

1. **Unconstrained two-sided profile likelihood ratio $t_\mu$** (`CCGV 2011` Sec. 2.1, 3.3; `HybridNew --testStat Profile`; `MultiDimFit`):
   $$t_\mu = -2\ln\lambda(\mu) = -2\ln\frac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}$$
   - Asymptotic null PDF/CDF: $f(t_\mu | \mu) = \chi^2_1(t_\mu) = \frac{1}{\sqrt{2\pi t_\mu}}e^{-t_\mu/2}$, $F(t_\mu | \mu) = 2\Phi(\sqrt{t_\mu}) - 1$.
   - Two-sided $p$-value: $p_\mu = 2\big(1 - \Phi(\sqrt{t_\mu})\big)$; Wald interval $\mu_{\mathrm{lo/up}} = \hat{\mu} \pm \sigma \Phi^{-1}(1 - \alpha/2)$.
   - Under $\mu' \neq \mu$: $F(t_\mu | \mu') = \Phi\!\left(\sqrt{t_\mu} + \frac{\mu-\mu'}{\sigma}\right) + \Phi\!\left(\sqrt{t_\mu} - \frac{\mu-\mu'}{\sigma}\right) - 1$.

2. **Physical-boundary ($\mu \ge 0$) unified / Feldman–Cousins test statistic $\tilde{t}_\mu$** (`CCGV 2011` Sec. 2.2, 3.4; `HybridNew --LHCmode LHC-feldman-cousins`):
   $$\tilde{t}_\mu = -2\ln\tilde{\lambda}(\mu) = \begin{cases} -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}, & \hat{\mu} < 0 \\[8pt] -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & \hat{\mu} \ge 0 \end{cases}$$
   - Asymptotic null CDF (`CCGV 2011` Eq. (47)):
     $$F(\tilde{t}_\mu | \mu) = \begin{cases} 2\Phi(\sqrt{\tilde{t}_\mu}) - 1, & \tilde{t}_\mu \le \mu^2/\sigma^2 \\ \Phi(\sqrt{\tilde{t}_\mu}) + \Phi\!\left(\dfrac{\tilde{t}_\mu + \mu^2/\sigma^2}{2\mu/\sigma}\right) - 1, & \tilde{t}_\mu > \mu^2/\sigma^2 \end{cases}, \qquad p_\mu = 1 - F(\tilde{t}_\mu | \mu)$$
   - **General multi-D bounded Feldman–Cousins in Combine** (`combine_paper_2024` Eqs. (29)–(30); `commonstatsmethods.md` L1003–L1026):
     $$q_{\mathrm{FC}}(\vec{\mu}) = -2\ln\frac{\mathcal{L}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))}{\mathcal{L}_{\Omega}(\hat{\vec{\mu}}, \hat{\vec{\nu}})}$$
     where $\mathcal{L}_\Omega$ is maximized strictly inside the physical domain $\Omega$ enforced via `--setParameterRanges`. A point $\vec{\mu}$ lies in the $100(1-\alpha)\%$ confidence region iff $p_{\vec{\mu}} = \int_{q_{\mathrm{FC}}^{\mathrm{obs}}(\vec{\mu})}^{\infty} f(q_{\mathrm{FC}}(\vec{\mu}) | \vec{\mu})\,\mathrm{d}q_{\mathrm{FC}} > \alpha$. Automatically transitions between one-sided and two-sided intervals without flip-flopping bias.

#### 2.7.2 Discovery Test Statistic ($q_0$)

Defined for testing the background-only hypothesis $\mu = 0$ against a strictly positive signal $\mu \ge 0$ (`CCGV 2011` Sec. 2.3, 3.5; `combine_paper_2024` Eqs. (31)–(32); `Significance`; `HybridNew --LHCmode LHC-significance`):

$$q_0 = \begin{cases} -2\ln\dfrac{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & \hat{\mu} \ge 0 \\[8pt] 0, & \hat{\mu} < 0 \end{cases}$$

- **Asymptotic distribution under $\mu'$ (`CCGV 2011` Eqs. (50)–(55)):**
  $$f(q_0 | \mu') = \left(1 - \Phi\!\left(\frac{\mu'}{\sigma}\right)\right)\delta(q_0) + \frac{1}{2}\frac{1}{\sqrt{2\pi q_0}} \exp\!\left[-\frac{1}{2}\left(\sqrt{q_0} - \frac{\mu'}{\sigma}\right)^2\right], \qquad F(q_0 | \mu') = \Phi\!\left(\sqrt{q_0} - \frac{\mu'}{\sigma}\right)$$
- **Null ($\mu' = 0$) half-chi-square ($\frac{1}{2}\chi^2_1$):**
  $$f(q_0 | 0) = \frac{1}{2}\delta(q_0) + \frac{1}{2}\chi^2_1(q_0), \qquad p_0 = \int_{q_0^{\mathrm{obs}}}^{\infty} f(q_0|0)\,\mathrm{d}q_0 = 1 - \Phi(\sqrt{q_0}), \qquad Z_0 = \Phi^{-1}(1 - p_0) = \sqrt{q_0}$$
- **One-sided $p$-value to $Z$ convention:** $Z = \Phi^{-1}(1 - p)$ so $p_0 = 0.5 \iff Z_0 = 0$, $p_0 = 0.05 \iff Z = 1.6449$, and discovery $Z = 5 \iff p_0 = 2.87 \times 10^{-7}$ (`CCGV 2011` Eq. (1) & footnote 2).
- **Expected discovery significance & error bands under $\mu'$:**
  $$\mathrm{med}[Z_0 | \mu'] = \sqrt{q_{0,A}}, \qquad Z_0(\mu' + N\sigma) = \mathrm{med}[Z_0 | \mu'] + N, \qquad Z_0(\mu' - N\sigma) = \max\!\big(\mathrm{med}[Z_0 | \mu'] - N,\, 0\big)$$
  For a single counting bin with known $b$ and Asimov $n = s+b$: $\mathrm{med}[Z_0 | 1] = \sqrt{2\big((s+b)\ln(1 + s/b) - s\big)}$, reducing to $s/\sqrt{b}$ only for $s \ll b$ (`CCGV 2011` Eqs. (101)–(102)).
- **Combine extensions:** `--signalForSignificance=X` tests $\mu = X$ instead of $0$; `--uncapped` allows negative significances for deficits ($\hat{\mu} < 0$) (`commonstatsmethods.md` L108–L111; exact sign convention flagged for Phase 3).

#### 2.7.3 Upper-Limit Test Statistics: LHC ($\tilde{q}_\mu$), ATLAS ($q_\mu$), Tevatron ($q_{\mathrm{TEV}}$), and LEP ($q_{\mathrm{LEP}}$)

| Variant | Combine CLI Prescription | Exact Test Statistic Definition | Nuisance Treatment in Toys | Tail Orientation for $p_\mu$ and $p_b$ |
|---|---|---|---|---|
| **LHC / CMS** ($\tilde{q}_\mu$, recommended default) | `-M AsymptoticLimits` or `-M HybridNew --LHCmode LHC-limits` (`--testStat LHC --generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1`) | $\tilde{q}_\mu = \begin{cases} -2\ln\frac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))} & \hat{\mu} < 0 \\ -2\ln\frac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})} & 0 \le \hat{\mu} \le \mu \\ 0 & \hat{\mu} > \mu \end{cases}$ | Frequentist parametric bootstrap: fix $\vec{\nu} = \hat{\hat{\vec{\nu}}}(\mu)$ (or $\hat{\hat{\vec{\nu}}}(0)$), randomize $\vec{y} \sim p(\vec{y}; \vec{\nu})$ | $p_\mu = \int_{\tilde{q}^{\mathrm{obs}}}^{\infty} f(\tilde{q}|\mu)\,\mathrm{d}\tilde{q}$ (right tail); $p_b = \int_{0}^{\tilde{q}^{\mathrm{obs}}} f(\tilde{q}|0)\,\mathrm{d}\tilde{q}$ (left tail); $1-p_b = \int_{\tilde{q}^{\mathrm{obs}}}^{\infty} f(\tilde{q}|0)\,\mathrm{d}\tilde{q}$ |
| **ATLAS / Unbounded-below** ($q_\mu$, CCGV Eq. (14)) | `--qtilde=0` (in `AsymptoticLimits`) / `--testStat ATLAS` (in `HybridNew` — *undocumented in v11.1.0 docs; verify in Phase 3*) | $q_\mu = \begin{cases} -2\ln\frac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})} & \hat{\mu} \le \mu \\ 0 & \hat{\mu} > \mu \end{cases}$ (allows $\hat{\mu} < 0$) | Same as LHC | Same as LHC ($p_\mu$ right tail, $p_b$ left tail) |
| **Tevatron** ($q_{\mathrm{TEV}}$) | `--testStat TEV --generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1` | $q_{\mathrm{TEV}}(\mu) = -2\ln\dfrac{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}$ (**Note sign!**) | Frequentist parametric bootstrap (or Hybrid-Bayesian with `--generateNuisances=1 --generateExternalMeasurements=0`) | **REVERSED vs. LHC & CCGV Eq. (79)–(80):** $p_\mu = \int_{-\infty}^{q^{\mathrm{obs}}} f(q|\mu)\,\mathrm{d}q$ (left tail); $p_b = \int_{q^{\mathrm{obs}}}^{\infty} f(q|0)\,\mathrm{d}q$ (right tail) (`combine_paper_2024` Eqs. (27)–(28)) |
| **LEP** ($q_{\mathrm{LEP}}$) | `--testStat LEP --generateNuisances=1 --fitNuisances=0` | $q_{\mathrm{LEP}}(\mu) = -2\ln\dfrac{\mathcal{L}(0, \vec{\nu}_0)}{\mathcal{L}(\mu, \vec{\nu}_0)}$ (**Note sign!**) | Hybrid-Bayesian: draw $\vec{\nu} \sim p(\vec{\nu}|\vec{y}_0)$ per toy; fix $\vec{\nu}=\vec{\nu}_0$ in test-stat evaluation | **REVERSED vs. LHC:** $p_\mu = \int_{-\infty}^{q^{\mathrm{obs}}} f(q|\mu)\,\mathrm{d}q$; $p_b = \int_{q^{\mathrm{obs}}}^{\infty} f(q|0)\,\mathrm{d}q$ |

#### Exact Asymptotic $\mathrm{CL}_s$ Formulas & Expected Bands (`CCGV 2011` Sec. 3.6–3.7, 4.3; `AsymptoticLimits`)

1. **The $\mathrm{CL}_s$ Exclusion Criterion (Junk 1999; Read 2002):**
   $$\mathrm{CL}_s(\mu) = \frac{p_\mu}{1 - p_b} < \alpha = 1 - \mathrm{CL} \qquad (\text{default } \mathrm{CL} = 0.95 \implies \alpha = 0.05)$$
   (In legacy RooStats / Combine stdout jargon: $p_\mu \equiv \mathrm{CL}_{s+b}$ and $1 - p_b \equiv \mathrm{CL}_b$; `usefullinks.md` L99.) By construction, $\mathrm{CL}_s$ is **not** a $p$-value and is conservative (actual false-exclusion rate $\le \alpha$): when sensitivity vanishes ($\mu/\sigma \to 0$), $p_\mu \to 1 - p_b$ and $\mathrm{CL}_s \to 1$, preventing exclusion of signals to which the experiment has no sensitivity. Pass `--rule CLsplusb` (or `--rule Pmu`) to exclude directly on $p_\mu < \alpha$.

2. **Asymptotic $p_\mu$ and $1 - p_b$ for $\tilde{q}_\mu$ (`CCGV 2011` Eqs. (69)–(71)):**
   With $\sigma_A = \mu / \sqrt{\tilde{q}_{\mu, A}}$ obtained from the background-only ($\mu' = 0$) Asimov dataset (so $\mu^2/\sigma_A^2 = \tilde{q}_{\mu, A}$):
   $$p_\mu = 1 - F(\tilde{q}_\mu | \mu) = \begin{cases} 1 - \Phi(\sqrt{\tilde{q}_\mu}), & 0 < \tilde{q}_\mu \le \tilde{q}_{\mu, A} \\[4pt] 1 - \Phi\!\left(\dfrac{\tilde{q}_\mu + \tilde{q}_{\mu, A}}{2\sqrt{\tilde{q}_{\mu, A}}}\right), & \tilde{q}_\mu > \tilde{q}_{\mu, A} \end{cases}$$
   $$1 - p_b = 1 - F(\tilde{q}_\mu | 0) = \begin{cases} 1 - \Phi\!\left(\sqrt{\tilde{q}_\mu} - \sqrt{\tilde{q}_{\mu, A}}\right), & 0 < \tilde{q}_\mu \le \tilde{q}_{\mu, A} \\[4pt] 1 - \Phi\!\left(\dfrac{\tilde{q}_\mu - \tilde{q}_{\mu, A}}{2\sqrt{\tilde{q}_{\mu, A}}}\right), & \tilde{q}_\mu > \tilde{q}_{\mu, A} \end{cases}$$
   (For $\hat{\mu} > \mu$, $\tilde{q}_\mu = 0$ and $p_\mu = 1$, $1 - p_b = 1$, $\mathrm{CL}_s = 1$. For ATLAS $q_\mu$ without the $\hat{\mu} < 0$ clamp, only the first branch applies everywhere: $p_\mu = 1 - \Phi(\sqrt{q_\mu})$ and $1 - p_b = 1 - \Phi(\sqrt{q_\mu} - \sqrt{q_{\mu,A}})$. Under exact Wald quadraticity both branches give the **same** $\mu_{\mathrm{up}}$ for $p_\mu = \alpha$, `CCGV 2011` Eq. (73), though they can diverge in $\mathrm{CL}_s$ or non-quadratic finite-sample regimes!)

3. **Asymptotic Expected Median & $\pm 1\sigma, \pm 2\sigma$ Limit Bands:**
   For background-only ($\mu' = 0$) quantile $Q \in \{0.025, 0.16, 0.50, 0.84, 0.975\}$ with $N = \Phi^{-1}(Q)$ (noting $N < 0$ is a downward background fluctuation giving a tighter limit, and $N > 0$ is an upward fluctuation giving a weaker limit):
   - Under `--rule CLs` (default), $1 - p_b = Q$ and $p_\mu = 1 - \Phi(\sqrt{\tilde{q}_{\mu, A}} - N)$, so solving $\mathrm{CL}_s = p_\mu / Q = \alpha$ gives the exact Asimov test-statistic crossing:
     $$\sqrt{\tilde{q}_{\mu, A}} = \Phi^{-1}(1 - \alpha Q) + \Phi^{-1}(Q) \quad \Longleftrightarrow \quad \Delta\mathrm{NLL}_A(\mu_Q) = \frac{1}{2}\Big[\Phi^{-1}(1 - \alpha Q) + \Phi^{-1}(Q)\Big]^2$$
     For $\mathrm{CL} = 95\%$ ($\alpha = 0.05$):
     - $Q = 0.50$ (median): $\sqrt{\tilde{q}_{\mu,A}} = \Phi^{-1}(0.975) = 1.9600$, $\Delta\mathrm{NLL}_A = 1.9207$.
     - $Q = 0.16$ ($-1\sigma$): $\sqrt{\tilde{q}_{\mu,A}} = \Phi^{-1}(0.992) + \Phi^{-1}(0.16) = 1.4145$, $\Delta\mathrm{NLL}_A = 1.0003$.
     - $Q = 0.84$ ($+1\sigma$): $\sqrt{\tilde{q}_{\mu,A}} = \Phi^{-1}(0.958) + \Phi^{-1}(0.84) = 2.7224$, $\Delta\mathrm{NLL}_A = 3.7057$.
     - $Q = 0.025$ ($-2\sigma$): $\sqrt{\tilde{q}_{\mu,A}} = \Phi^{-1}(0.99875) + \Phi^{-1}(0.025) = 1.0634$, $\Delta\mathrm{NLL}_A = 0.5654$ (matching `combine_fit_baseline.md` L227: "0.57").
     - $Q = 0.975$ ($+2\sigma$): $\sqrt{\tilde{q}_{\mu,A}} = \Phi^{-1}(0.95125) + \Phi^{-1}(0.975) = 3.6171$, $\Delta\mathrm{NLL}_A = 6.5416$.
     Because $1 - \alpha Q > 1 - Q$ for all $\alpha, Q \in (0, 1)$, $\Phi^{-1}(1-\alpha Q) + \Phi^{-1}(Q) > 0$ strictly everywhere—guaranteeing strictly positive expected $\mathrm{CL}_s$ bands even at $-2\sigma$.
   - Under `--rule CLsplusb` ($p_\mu$ only, `CCGV 2011` Eq. (93)): $\mu_Q = \sigma_A(\Phi^{-1}(1-\alpha) + N)$, which can become $\le 0$ for $N = -2$ at 95% CL ($1.645 - 1.960 < 0$).
   - **Non-zero signal expectation (`v10.5.1+`, `--signalStrengthForExpected mu0`):** Generates the Asimov dataset at $\mu' = \mu_0$ while keeping the $\mathrm{CL}_s$ denominator defined relative to $\mu = 0$ (`commonstatsmethods.md` L95–L101; exact formula flagged for Phase 3).

#### 2.7.4 Local vs. Global Significance: The Look-Elsewhere Effect (LEE)

When searching for a signal of unknown location (e.g., mass $m \in [L, U]$), $m$ is a nuisance parameter **unidentifiable under $H_0$ ($\mu = 0$)**, violating Wilks' theorem regularity conditions (`gross_vitells_lee_2010` Sec. 1–2). The global test statistic is $q(\hat{m}) = \max_{m \in [L, U]} q(m)$.

By Davies (1987) and Gross & Vitells (2010, Eqs. (1)–(3)), for a fixed-mass $\chi^2_s$ test statistic process $q(m)$, the global tail probability is bounded above (and asymptotically approached for large $c$) by:

$$P\!\left(q(\hat{m}) > c\right) \le P(\chi^2_s > c) + \langle N(c_0) \rangle \left(\frac{c}{c_0}\right)^{(s-1)/2} e^{-(c - c_0)/2}$$

where $\langle N(c_0) \rangle$ is the expected number of **upcrossings** of a low reference level $c_0$ (optimal choice $c_0 = s - 1$ for $s > 1$; for $s = 1$, $c_0$ is chosen as small as numerical/mass-grid resolution permits, e.g., $c_0 = 0.5$) estimated from a small ensemble ($\sim 100$) of background-only toys.

- **One-sided $q_0(m)$ adjustment ($s = 1$, Chernoff 1954 / `gross_vitells_lee_2010` footnote 2):** Extending $\mu$ to negative values and halving the tail gives $p_{\mathrm{local}} = 1 - \Phi(\sqrt{c}) = \frac{1}{2}P(\chi^2_1 > c)$, and when upcrossings $N_{q_0}(c_0)$ are counted directly on the one-sided $q_0(m)$ curve:
  $$p_{\mathrm{global}} \le p_{\mathrm{local}} + \langle N_{q_0}(c_0) \rangle\, e^{-(c - c_0)/2}$$
  (Verify exact prefactor in Combine's `test/leeFromUpcrossings.py` in Phase 3!)
- **Effective independent search regions & asymptotic trial factor (`gross_vitells_lee_2010` Eqs. (5)–(12)):**
  $$P(q(\hat{m}) > c) \approx P(\chi^2_s > c) + \mathcal{N}\, P(\chi^2_{s+1} > c), \qquad \mathrm{trial\#}_{s=1} = \frac{p_{\mathrm{global}}}{p_{\mathrm{local}}} \approx 1 + \sqrt{\frac{\pi}{2}}\,\mathcal{N}\, Z_{\mathrm{local}}$$
  Thus the trial factor grows **linearly** with both the effective number of independent mass regions $\mathcal{N}$ and the local significance $Z_{\mathrm{local}}$ (reflecting both multiple independent regions and the extra floating mass degree of freedom per region).

#### 2.7.5 Goodness-of-Fit & Channel Compatibility Test Statistics

1. **Saturated Goodness-of-Fit (`GoodnessOfFit --algo saturated`):** Baker-Cousins likelihood ratio (`combine_paper_2024` Eq. (38); `statistical_tests.md` L230–L245):
   $$t_{\mathrm{sat}} = -2\ln\frac{\mathcal{L}(\hat{\vec{\Phi}})}{\mathcal{L}_S}$$
   where the saturated model $\mathcal{L}_S$ sets the expected count in every bin equal to the observed count $n_{cb}$ (one free parameter per bin) while retaining and minimizing the same auxiliary constraint terms under the same parameter bounds/freezes (`combine_fit_baseline.md` L355–L358). Distribution is estimated with `--toysFrequentist` toys; p-value $p = \int_{t_{\mathrm{sat}}^{\mathrm{obs}}}^{\infty} f(t_{\mathrm{sat}})\,\mathrm{d}t_{\mathrm{sat}}$.
2. **Kolmogorov–Smirnov (`--algo KS`) & Anderson–Darling (`--algo AD`):**
   $$D = \max_x \left|F_{\mathcal{M}}(x) - F_{\mathrm{data}}(x)\right|, \qquad A^2 = \int_{x_{\min}}^{x_{\max}} \frac{\left(F_{\mathcal{M}}(x) - F_{\mathrm{data}}(x)\right)^2}{F_{\mathcal{M}}(x)\big(1 - F_{\mathcal{M}}(x)\big)}\,\mathrm{d}F_{\mathcal{M}}(x)$$
   Evaluated on binned distributions (100 uniform bins default for unbinned parametric models; `combine_paper_2024` L2201–L2202). Both suffer from channel-ordering ambiguity across multiple channels (`statistical_tests.md` L277–L278).
3. **Channel Compatibility (`ChannelCompatibilityCheck`):** Compares a single shared signal strength $r$ across $N_C$ channels against independent per-channel signal strengths $\{r_1, \dots, r_{N_C}\}$ (`combine_paper_2024` Eq. (39)):
   $$q_{\mathrm{CCC}} = -2\ln\frac{\mathcal{L}(\hat{r}, \hat{\vec{\nu}})}{\mathcal{L}(\hat{r}_1, \dots, \hat{r}_{N_C}, \hat{\vec{\nu}}')}$$
   Asymptotically $\chi^2_{N_C - 1}$ when $\hat{r}_i$ are unconstrained and Gaussian; boundary $r_i \ge 0$ distorts the null distribution under $r = 0$ (`commonstatsmethods.md` L762), requiring toys or negative `--rMin`.

#### 2.7.6 Bayesian Credibility Intervals & Priors (`combine_paper_2024` Sec. 0.6.6, Eqs. (33)–(35))

The marginalized posterior density over POIs $\vec{\mu}$ is:

$$p(\vec{\mu} | \mathrm{data}) = \frac{1}{p(\{\vec{x}\}_d)} \int \mathcal{L}(\vec{\mu}, \vec{\nu}) \left(\prod_{k} \pi_k(\nu_k)\right) \rho(\vec{\mu})\,\mathrm{d}\vec{\nu}$$

- **Nuisance priors $\pi_k(\nu_k)$:** Always assumed **uniform** (constant) in Combine (`combine_paper_2024` L189), so $p_k(\nu_k | y_k) \propto p_k(y_k; \nu_k)$. Unconstrained parameters (`rateParam`, `flatParam`, `_norm`) receive **no** prior unless declared `flatParam` AND built with `text2workspace.py --X-assign-flatParam-prior` (`runningthetool.md` L193; `commonstatsmethods.md` L325).
- **POI prior $\rho(\vec{\mu})$ (`--prior`):**
  - `flat` (default): $\rho(\vec{\mu}) \propto \prod_i \mathcal{U}(\mu_i; a_i, b_i)$ over the parameter range (`[0, 20]` default for $r$).
  - `1/sqrt(r)`: Jeffreys prior for a Poisson mean.
  - Arbitrary `TMath::Formula` string using `@0` for the POI (1D only).
  - Name of any `RooAbsPdf` inside an input workspace (supports multi-POI).
- **Upper credible limit:** $\int_{-\infty}^{\mu_{\mathrm{up}}} p(\mu | \mathrm{data})\,\mathrm{d}\mu = 1 - \alpha$ (default $1 - \alpha = 0.95$).
- **Multi-D credible regions:** Not unique without an ordering rule (e.g., highest posterior density, HPD); Combine saves raw MCMC chains via `--saveChain` for external post-processing (`debugChains.py`, `bayesContours.cxx`).

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Architecture, Build Stack & Dataflow (`v11.1.0`)

```
Datacard (.txt) + Inputs (TH1 / RooDataHist / RooDataSet / RooAbsPdf / pandas DataFrame)
       │
       ▼  text2workspace.py [-P PhysicsModel] [--PO ...] [--channel-masks] [--X-assign-flatParam-prior]
RooWorkspace (.root)   [ModelConfig: model_s, model_b, POIs, NPs, GlobalObservables, data_obs]
       │
       ▼  combine -M <Method> [Common + CascadeMinimizer + Method + --X-rtd options]
higgsCombine<NAME>.<Method>.mH<MASS>[.<WORD><VAL>][.<SEED>].root  (TTree `limit` + TDirectory `toys`)
  (+ method-specific sidecars: fitDiagnostics<NAME>.root, multidimfit.root)
```

- **Target stack (`v11.1.0`, `docs/index.md`):**
  - Recommended CMS setup: `CMSSW_16_0_0` (ROOT 6.36.07; LCG_106 ships ROOT 6.32; CI tests up to ROOT 6.40.04 / `master`). Legacy tags: `v9.2.1` (`CMSSW_11_3_4`, el7), `v8.2.0` (`CMSSW_10_2_13`, el7), `v7.0.13` (`CMSSW_8_1_0`, slc6/cc7). Semantic versioning 2.0.0 adopted from `v9.0.0`. Python 2 support was dropped in `v10.3.0`.
  - Standalone CMake required C++ dependencies: **ROOT** (RooFit/RooStats), **Boost** (`program_options`), **Eigen** (`CMSInterferenceFunc`, `RooSplineND`), plus GSL (`GSLMultiMin`) and optional **VDT** (`-DUSE_VDT=FALSE` on conda/pixi/ROOT-master) and **gtest**.
  - Distribution channels: CMSSW `scramv1`, standalone CMake, LCG on CVMFS, `conda-forge` (`python=3.12 root=6.34`), `pixi` (`pixi.toml` added in `v10.6.1`, `pixi run install`), CVMFS Apptainer image (`/cvmfs/cms.cern.ch/cat/combine_env.sh`, bundles CombineHarvester), and standalone Docker (`gitlab-registry.cern.ch/cms-cloud/combine-standalone:<tag>`).
  - From `v10.0.0`, core `combineTool.py` job-submission/parallelization and plotting scripts (`plotImpacts.py`, `plot1DScan.py`, `plotGof.py`, etc.) were integrated directly into Combine (no longer requiring CombineHarvester except for `ValidateDatacards.py` and workspace-building C++ APIs).

### 3.2 Core Statistical Methods & Key CLI Flags

| Method (`-M`) | Statistical Goal | Key Method Flags & Defaults | Primary Output (`limit` tree & sidecars) |
|---|---|---|---|
| `AsymptoticLimits` *(default)* | Asymptotic LHC $\tilde{q}_\mu$ $\mathrm{CL}_s$ upper limit (obs + 5 expected quantiles) | `--cl` (0.95), `--rule` (`CLs` / `CLsplusb` / `Pmu`), `--run` (`both`/`observed`/`expected`/`blind`), `--noFitAsimov`, `--bypassFrequentistFit`, `--singlePoint X`, `--getLimitFromGrid`, `--signalStrengthForExpected mu0` (`v10.5.1+`), `--qtilde` (`1`/`0`) | 6 rows in `limit`: `quantileExpected` $\in \{0.025, 0.16, 0.5, 0.84, 0.975, -1\}$. |
| `Significance` *(legacy alias: `ProfileLikelihood`)* | Asymptotic discovery $Z_0 = \sqrt{q_0}$ or $p_0$ | `--pval` / `--pvalue`, `--uncapped`, `--signalForSignificance X` (0), `--bruteForce`, `-t -1 --expectSignal 1` (a-priori exp.), `+ --toysFrequentist` (a-posteriori exp.) | `limit` = $Z_0$ (or $p_0$ with `--pval`). |
| `HybridNew` | Exact toy-based limits, significances, Feldman–Cousins intervals | `--LHCmode` (`LHC-limits`, `LHC-significance`, `LHC-feldman-cousins`), `--testStat` (`LHC`, `TEV`, `LEP`, `Profile`, `ATLAS`), `--rule` (`CLs`/`CLsplusb`/`Pmu`), `--generateNuisances`, `--generateExternalMeasurements`, `--fitNuisances`, `-T`/`--toysH` (500), `--iterations`, `--clsAcc` (0.005), `--rAbsAcc` (0.1 in `v11.1.0`; **0 in `main`**), `--rRelAcc` (0.05), `--singlePoint`, `--saveHybridResult`, `--readHybridResults --grid`, `--expectedFromGrid`, `--noUpdateGrid`, `--fullBToys`, `--plot` | `limit` = upper limit / $\mathrm{CL}_s$ / $Z_0$ / FC crossing; `limitErr`; `RooStats::HypoTestResult` objects (stored **without** factor of 2!). |
| `BayesianSimple` | Numerical-quadrature Bayesian upper limit (small models) | `--cl` (0.95), `--prior` (`flat`, `1/sqrt(r)`, formula, workspace PDF), `-t N` for expected | `limit` = credible upper bound $\mu_{\mathrm{up}}$. |
| `MarkovChainMC` | Metropolis–Hastings MCMC Bayesian limit & multi-D posterior | `--tries` (10), `-i` (10000), `-b` (200), `--burnInFraction`, `--proposal` (`ortho` [default], `gaus`, `uniform`, `fit`), `--propHelperWidthRangeDivisor` (5), `--runMinos`, `--saveChain`, `--debugProposal` | `limit` = truncated mean across tries; `limitErr` = RMS; chains in `toys/` (post-processed with `debugChains.py`). |
| `MultiDimFit` | Multi-POI MLE, 1D/N-D intervals, and profile-NLL scans | `--algo` (`none` [default], `singles`, `cross`, `contour2d`, `random`, `fixed`, `grid`), `--points`, `--firstPoint`/`--lastPoint`, `--alignEdges 1`, `-P`/`--parameters`, `--floatOtherPOIs` (0/1), `--fastScan`, `--robustFit 1`, `--robustHesse 1`, `--setCrossingTolerance` (1e-4), `--autoRange`, `--centeredRange`, `--squareDistPoiStep`, `--saveWorkspace`, `--saveFitResult` (`multidimfit.root`), `--saveNLL`, `--saveSpecifiedNuis/Func/Index` | POI branches + `deltaNLL` ($= -\ln\lambda$, **no factor of 2**), `quantileExpected` (`-1` best fit). |
| `FitDiagnostics` *(legacy: `MaxLikelihoodFit`)* | Unconditional ($S+B$) & conditional ($B$-only) fits, pulls, impacts, shapes | `--minos` (`none`/`poi`/`all`), `--robustFit 1`, `--robustHesse 1`, `--saveShapes`, `--saveWithUncertainties`, `--saveNormalizations`, `--saveOverallShapes`, `--numToysForShapes` (200), `--plots` | `fitDiagnostics<NAME>.root`: `fit_s`, `fit_b`, `nuisances_prefit`, `nuisances_prefit_res` (`main`), `tree_prefit`, `tree_fit_b`, `tree_fit_sb`, `shapes_{prefit,fit_b,fit_s}/`. |
| `GoodnessOfFit` | One-sample data/model compatibility | `--algo` (**required**: `saturated`, `KS`, `AD`), `--fixedSignalStrength`, `--setParametersForFit`, `--setParametersForEval`, `-t N --toysFrequentist` (recommended for `saturated`) | `limit` = GoF test statistic (`-1` for undefined KS/AD toys; $+\infty$ in `main` for AD with data in zero-exp bin). |
| `ChannelCompatibilityCheck` | Per-channel signal strength consistency | `--fixedSignalStrength`, `--rMin`, `-g <fragment>[=min,max]`, `--saveFitResult` (`fit_nominal`, `fit_alternate`) | `limit` = $q_{\mathrm{CCC}}$. |
| `GenerateOnly` | Standalone random / Asimov toy generation | `-t N` or `-t -1`, `--saveToys`, `--toysFrequentist`, `--bypassFrequentistFit`, `--toysNoSystematics`, `--expectSignal`, `--setParameters` | `toys/toy_<n>` (or `toy_asimov`) + snapshot; `quantileExpected = -2` row in `limit`. |

#### Common Options, Minimizer Defaults & Precedence Rules (`runningthetool.md`)
- **I/O & Identity:** `-d` datacard/workspace, `-n` name (default `Test`), `-m` mass (default `120`, float!), `-s` seed (default `123456`; `-1` random), `--keyword-value WORD=VAL`, `-D`/`--dataset`, `--toysFile`, `--pickToy N` (`v10.5.0+`), `--snapshotName`, `-H <HintMethod>`.
- **Parameter manipulation:** `--rMin`/`--rMax` (default `[0, 20]`), `--setParameters`, `--setParameterRanges` (applied after `--rMin`/`--rMax`), `--redefineSignalPOIs`, `--trackParameters`/`--trackErrors` (all accept `rgx{...}` / `var{...}`).
- **Freeze/float precedence (lowest $\to$ highest):**
  `--floatParameters` $<$ `--freezeParameters` $<$ `--freezeNuisanceGroups` $<$ `--floatAllNuisances` (`runningthetool.md` L64).
- **`CascadeMinimizer` defaults:** `--cminDefaultMinimizerType Minuit2`, `--cminDefaultMinimizerAlgo Migrad`, `--cminDefaultMinimizerStrategy 1` (0 = fast/no Hesse, 1 = balanced/runs Hesse, 2 = robust), `--cminDefaultMinimizerTolerance 0.1`, `--cminSetZeroPoint 1`, `--cminFallbackAlgo Type[,Algo],strategy[:tolerance]`, `--cminPoiOnlyFit`, `--cminPreScan`, `--cminPreFit`.
- **Output `limit` `TTree` schema:** `limit` (`Double_t`), `limitErr` (`Double_t`), `mh` (`Double_t`), `syst` (`Int_t`), `iToy` (`Int_t`), `iSeed` (`Int_t`), `iChannel` (`Int_t`), `t_cpu` (`Float_t`), `t_real` (`Float_t`), `quantileExpected` (`Float_t`), plus optional keyword/POI/tracked branches.

### 3.3 Key `--X-rtd` Runtime Defines & NLL Backends

| Runtime Define (`--X-rtd ...`) | Effect on Likelihood / Asimov / Minimizer |
|---|---|
| `TMCSO_AdaptivePseudoAsimov=<beta>` | If $\beta > 0$ and per-channel bins $N_b = \prod n_b > 5000$ and $N_{\mathrm{ev}}/N_b < 0.01$, creates weighted unbinned Pseudo-Asimov with $\beta \cdot \max(100 N_{\mathrm{ev}}, 1000)$ events instead of binned histogram (`runningthetool.md` L175–L181). |
| `TMCSO_PseudoAsimov=<X>` | Forces Pseudo-Asimov with $X$ weighted events; set both `TMCSO_AdaptivePseudoAsimov=0` and `TMCSO_PseudoAsimov=0` to force histogram Asimov. |
| `REMOVE_CONSTANT_ZERO_POINT=1` | Disables Combine's default zero-point subtraction so `nll`/`nll0` (with `--saveNLL`) can be compared across runs on the *same* model and data (`usefullinks.md` L107). |
| `MINIMIZER_analytic` / `MINIMIZER_no_analytic` | Toggles closed-form analytic profiling of Barlow-Beeston-lite MC-stat parameters (default on). `MINIMIZER_no_analytic` hands them to Minuit AND alters minimizer recreation / error-level persistence (`combine_fit_baseline.md` L214–L225). |
| `ADDNLL_CBNLL=0` | Disables a Crystal-Ball NLL caching optimization known to fail with `RooCBShape` (`usefullinks.md` L85). |
| `ADDNLL_ROOREALSUM_BASICINT=0`, `ADDNLL_ROOREALSUM_KEEPZEROS=0`, `ADDNLL_RECURSIVE=0` | Internal `CachingNLL` toggles; turning off the first two breaks analytic MC-stat minimization on some cards (`combine_fit_baseline.md` L210–L211). |
| `FITTER_NEW_CROSSING_ALGO`, `FITTER_DYN_STEP` | Modifies `--robustFit=1` crossing search; `FITTER_NEW_CROSSING_ALGO` stops at minimizer tolerance rather than crossing tolerance (`combine_fit_baseline.md` L204–L207). |
| `UNBOUND_GAUSSIANS`, `OPTIMIZE_BOUNDS=0` | Control stripping/retention of Gaussian NP bounds (`[-7, 7]` / `[-4, 4]`). |
| `MINIMIZER_freezeDisassociatedParams`, `MINIMIZER_multiMin_{hideConstants,maskConstraints,maskChannels}` | Discrete profiling (`RooMultiPdf`) optimization defines introduced in `v8.1.0`. |
| **NLL evaluation backends (`v10.1.0+`)** | Global NLL backend flag allows switching between Combine's custom `CachingSimNLL` and RooFit's modern CPU/codegen automatic-differentiation (`clad`) backend (ROOT $\ge 6.36$, active development across `v10.3 -> main`). |

### 3.4 Evolution Across `v10.3.1 -> v11.1.0 -> main`

1. **`v10.3.2 -> v10.6.1` (Nov 2025 – Jul 2026):**
   - `RooRealVar` parameter clamping (#1166) and runtime error when CLI sets a parameter outside its range (`v10.5.1` #1209).
   - **Analytical Barlow-Beeston executed *before* likelihood evaluation** (`v10.4.1` #1137), fixing stale-state NLL consistency issues; non-uniform binning added to `fastVerticalInterpHistPdf2` codegen (#1188).
   - **Non-zero signal expected asymptotic limits** via `--signalStrengthForExpected mu0` (`v10.5.1` #1128), plus `sqrt` bugfix in `AsymptoticLimits.cc` (#1215) and `CascadeMinimizer::minos()` return code fix (#1226).
   - `--pickToy` (`v10.5.0` #1200), MCMC `debugChains.py` (`v10.5.1` #1236), silent dropping of unused systematic lines (`v10.6.0` #1238), `RooRealVar::removeRange()` replacement (`v10.6.1` #1243), `pixi` support (`v10.6.1` #1257).
2. **`v11.0.0 -> v11.1.0` (Jul – Sep 2026):**
   - Target platform bumped to `CMSSW_16_0_0` / ROOT `6.36.07` (`v11.0.0` #1262).
   - Double Crystal Ball tail integral stabilized as $n_{1,2} \to 1$ (`v11.1.0` #1253), `model_and_likelihood.md` typo fix (#1264), discrete profiling documentation (#1268), ROOT master cache removal compatibility (#1269).
3. **`v11.1.0 -> main` Delta (Oct – Nov 2026):**
   - **Breaking statistical accuracy fix in `HybridNew` (`684754e`, `ed1b39f`):** Stopping criterion changed from `OR` ($\Delta r < \texttt{rAbsAcc}$ **or** $\Delta r / r < \texttt{rRelAcc}$) to **`AND`** (both must hold), and default `--rAbsAcc` changed from `0.1` to **`0`** (disabled), leaving `--rRelAcc 0.05` active alone. Up through `v11.1.0`, limits with $r \ll 1$ terminated prematurely because $\Delta r < 0.1$ was trivially satisfied!
   - **`shapeU` formally documented (`170831c`):** Clarifies freely-floating $[-1, 1]$ template morphing and warns it is *not* interchangeable with promoting a `shape` NP via `--redefineSignalPOIs` in methods that freeze or randomize NPs.
   - **Pre-fit nuisance uncertainty fix for flat constraints (`6983f28`, `1b40285`):** Pre-fit fit restored to Combine's NLL; `nuisances_prefit_res` documented; flat-constrained NPs (`lnU`, `shapeU`, `unif`) explicitly carry no pre-fit uncertainty.
   - **GoF fixes (`5c37300`, `53243d9`):** Anderson-Darling statistic set to $+\infty$ when observed data fall in zero-expectation bins; per-category KS/AD matched by name instead of fragile order.
   - **AsymptoticLimits, Morphing & Asimov bugfixes:** Stop loading stale `r` in `AsymptoticLimits` (`da79bd4`); fix vertical morphing PDFs losing NP tracking after workspace copy (`960061b`); fix `CMSHistSum` Poisson bin shifts to use final morphed template (`8a183a8`); unify `smoothStepFunc` (`02a7540`); use density mode in `createHistogram` for Asimov generation (`ea37fee`); `leeFromUpcrossings.py` sorting/graph-iteration/range fixes (`7252f69`, `e9af8b1`, `6426692`); channel masking + codegen gradients on RooFit NLL backends (`cf375fc`).

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 Mathematical Errors & Self-Contradictions in Official Combine Documentation & Paper

Even Combine's own flagship `v11.1.0` documentation and 2024 reference paper (`arXiv:2404.06614`) contain multiple mathematical errors that would mislead anyone implementing a cleanroom statistical engine from the prose alone:

1. **Three simultaneous bugs in `CombineLikelihoodEqns.png` (`docs/what_combine_does/CombineLikelihoodEqns.png`):**
   - For $\nu \le -0.5$, the diagram prints $\kappa^{\mathrm{A}} = \kappa^-$ instead of $1/\kappa^-$ (missing the reciprocal needed so $(\kappa^{\mathrm{A}})^\nu = (\kappa^-)^{-\nu}$ gives $\kappa^-$ at $\nu = -1$).
   - For $-0.5 < \nu < 0.5$, the diagram prints $\exp\!\big(\frac{1}{2}((\ln\kappa^+ + \ln\kappa^+) + \frac{1}{4}(\ln\kappa^+ - \ln\kappa^-)I(\nu))\big)$ — double-printing $\ln\kappa^+$ and swapping the $+$ and $-$ signs relative to the true `AsymPow` formula in `model_and_likelihood.md` L201 and `combine_paper_2024` Table 0.4.1!
2. **Swapped Poisson arguments & symbol typos in `model_and_likelihood.md`:**
   - L189 and L299 write the gamma/Poisson constraint as $\mathrm{Poiss}(\nu; y)$ instead of $\mathrm{Poiss}(y; \nu)$ (inverting the observed count $y$ and mean $\nu$, whereas `CombineLikelihoodEqns.png` and `combine_paper_2024` Eq. (7) write $\mathcal{P}(y; \nu)$ correctly).
   - L212 writes "when $\nu_S = \omega_S$" (typo for $\nu_S = 0$); L237–L238 use $y^0$ while L242 defines $\omega^0 = \sum \omega_b^0$; L242 mixes index $i$ with bin index $b$; L279 writes $(\nu_\alpha / \omega_\alpha - 1)$ instead of $(\nu_\alpha / y_\alpha - 1)$.
3. **Broken Hessian error formula in `fitting_concepts.md` L145:**
   - Writes $\mu_i^{\mathrm{crossing}} - \hat{\mu} \propto \left(\partial^2 \mathcal{L}(\hat{\vec{\mu}}) / \partial\mu_i^2\right)^{-2}$ — wrong function ($\mathcal{L}$ instead of $-\ln\mathcal{L}$), wrong exponent ($-2$ instead of $-1/2$), and ignores off-diagonal covariance terms (it is $\sqrt{(H^{-1})_{ii}}$, not $(H_{ii})^{-1/2}$). Similarly, `combine_paper_2024` L2345 writes $\Delta\nu_k = H^{-1}_{kk}$, omitting the square root!
4. **Inverted confidence-region inequality & test-statistic misnaming in `statistical_tests.md`:**
   - L137 defines the confidence region as $\{\vec{\mu} : p_{\vec{\mu}} < \mathrm{CL}\}$ — **backwards!** Valid points are *not* rejected, i.e., $p_{\vec{\mu}} \ge 1 - \mathrm{CL}$ (correctly written as $p_{\vec{\mu}} > \alpha$ in `combine_paper_2024` Eq. (30)).
   - L186 names CCGV's one-sided upper-limit statistic $q_\mu$ as $\tilde{t}_\mu$, colliding with CCGV's standard notation where $\tilde{t}_\mu$ is the *two-sided* $\mu \ge 0$ unified (Feldman–Cousins) statistic.
   - L168 quotes the $5\sigma$ discovery $p$-value threshold as $\sim 5 \times 10^{-7}$ (two-sided $5.7 \times 10^{-7}$) rather than the one-sided $2.87 \times 10^{-7}$ used by $q_0$ (`CCGV 2011` L207).
5. **Errors in `combine_paper_2024` (`arXiv:2404.06614v2`):**
   - Table 0.4.1 (L510–L515) states `lnU` has $f(\nu) = \kappa^\nu$, $p(y;\nu) = \mathcal{U}(y, 1/\kappa, \kappa)$, and default $\nu = y = \frac{1}{2}(\kappa + 1/\kappa)$, which is dimensionally inconsistent ($\nu = \frac{1}{2}(\kappa + 1/\kappa) > 1$ gives $f(\nu) = \kappa^{\frac{1}{2}(\kappa+1/\kappa)} \neq 1$; in Combine, $\nu \in [-1, 1]$ with default $0$).
   - Eq. (20) (L1347) omits the factor of $\frac{1}{2}$ in the exponents of both unit Gaussians: $e^{-(\nu - y)^2}$ instead of $e^{-\frac{1}{2}(\nu - y)^2}$.
   - Fig. 6 caption (L2178) writes "$q(r_{\mathrm{ggH}}, r_{\mathrm{qqH}}) = 2.3$" even though Eq. (36) defines $q = -\ln\lambda$ (without the factor of 2, so $q = 1.15$ and $2q = 2.3$).
   - L1814 & L1869 write "85%" instead of "84%" quantiles (and `commonstatsmethods.md` L52 writes "65% interval" for 68%).
   - L1555 vs. L1559: prose says $r_{\mathrm{ggH}} - 2r_{\mathrm{VH}} + r_{\mathrm{ttH}}$ while datacard snippet `@0-2*@2+@1 r_ggH,r_VH,r_ttH` swaps `r_VH` and `r_ttH`.
   - `index.md` L119 states "four required dependencies" and lists three; `index.md` L257 says latest Docker container is `v10.6.0` on the `v11.1.0` page; `runningthetool.md` L312 contains `comCombinebine`.

### 4.2 Sign, Factor-of-2, and Naming Conventions (High-Severity Gotchas)

- **Silent Factor-of-2 Split:** `MultiDimFit`'s `deltaNLL` branch stores $-\ln\lambda$ (requiring `2*deltaNLL` for $\chi^2$ thresholds), AND `HybridNew --saveHybridResult` stores test statistics inside `RooStats::HypoTestResult` **without the factor of 2** (`commonstatsmethods.md` L328), which Combine's own plotting scripts silently multiply back by 2.
- **Sign Inversion of `LEP` and `TEV` Test Statistics:** Combine defines $q_{\mathrm{LEP/TEV}} = -2\ln(\mathcal{L}_b / \mathcal{L}_{s+b})$ (`combine_paper_2024` Eqs. (23)–(24)), opposite to CCGV Eq. (74)'s $-2\ln(\mathcal{L}_{s+b}/\mathcal{L}_b)$. Consequently, $p_\mu$ is a **left-tail** integral and $p_b$ is a **right-tail** integral for LEP/TEV, opposite to LHC! Users plotting with `plotTestStatCLs.py` must remember `--doublesided`.
- **Legacy `CLs+b` / `CLb` Terminology:** Historical LEP/RooStats names `CLsplusb` ($p_\mu$) and `CLb` ($1 - p_b$) survive in `HybridNew` CLI flags (`--rule CLsplusb` alongside `--rule Pmu`) and terminal logs even after PR #832 (`v9.1.0`) attempted to standardize on $p_\mu, p_b$.
- **Higgs Historical Baggage:** Default mass `-m 120`, output prefix `higgsCombine...`, and reusing the `limit` `TTree`/`limit` branch name to store significances, GoF test statistics, and channel-compatibility $\chi^2$ values (`combine_paper_2024` L95, L1634).

### 4.3 Hidden Defaults, Numerical Pathologies & Silent Failure Modes

1. **Silent Unblinding in Limit Methods:** `AsymptoticLimits` and `HybridNew --LHCmode LHC-limits` fit the observed data first to compute a-posteriori expected limits (`commonstatsmethods.md` L71, L320; `usefullinks.md` L76, L93). Analysts assuming `-t -1` or expected limits are blind inadvertently peek at data unless passing `--run blind` / `--noFitAsimov` (or passing a pre-fit Asimov via `-D` to `HybridNew`).
2. **Method-Dependent Stripping of NP Bounds:** Gaussian/shape NPs are constructed in $[-7, 7]$ (`shape` in $[-4, 4]$). `FitDiagnostics` and `MultiDimFit` strip these bounds (`optimizeBounds`), whereas `Significance`, `AsymptoticLimits`, `GoodnessOfFit`, and dataset generation **keep** them—so a strongly pulled NP ($|\hat{\nu}| > 4$ or $7$) yields different likelihood minima across methods (`combine_fit_baseline.md` L277–L282).
3. **Global Observable Clipping Breaks Asimov Self-Consistency:** If a conditional fit pulls a `gmN` parameter beyond its global observable's finite RooRealVar upper bound (e.g., $N=2$ caps $y_G \le 24$ while $\hat{\hat{\nu}}_G = 38$), shifting $y_G \to \min(\hat{\hat{\nu}}_G, 24)$ yields an Asimov dataset whose best fit is **not** at $r = 0$, skewing expected limits (`combine_fit_baseline.md` L286–L289; `commonstatsmethods.md` L46–L49).
4. **0.68 vs. 0.6827 (`1σ`) Crossing Discrepancy:** Minos defines 1σ at $\Delta\mathrm{NLL} = 0.5$ ($\mathrm{CL} = 0.6827$), whereas `--robustFit=1` (and `--X-rtd MINIMIZER_no_analytic` via persistent error level) searches for $\Delta\mathrm{NLL} = \frac{1}{2} F^{-1}_{\chi^2_1}(0.68) = 0.494473$ ($\sim 0.55\%$ narrower intervals, `combine_fit_baseline.md` L218–L222, L257–L260).
5. **Default Minimizer Tolerance (`0.1`) & Low-CL Early Stopping:** Combine's default `0.1` EDM tolerance leaves $\hat{r}$ up to $\sim 5 \times 10^{-4}$ from the true minimum; `AsymptoticLimits` stops its expected-limit search once $\Delta\mathrm{NLL}$ is within $0.05 \times \text{tolerance} = 0.005$ of target, causing up to 46% error at low CL (e.g., `--cl 0.2`, `combine_fit_baseline.md` L226–L235). Furthermore, `AsymptoticLimits` mutates `rMax` upward to $1.1 r$ during the expected search and retains the enlarged range for the observed fit!
6. **Non-Convexity & False Second Minima with `autoMCStats`:** Because $E_{cb} \propto \nu \sqrt{\sum_p (e_{cpb} N_{cp} M_{cp})^2}$ scales proportionally to $N_{cp}$, inflating a background normalization also inflates its MC statistical uncertainty, creating a spurious secondary minimum where MC-stat parameters absorb data excess (`combine_fit_baseline.md` L471–L473).
7. **Large-Count Counting Instability & Zero-Expected-Event Bins:** Counting cards with large event counts are numerically unstable in Combine unless converted into 1-bin "fake" shape cards (`combineCards.py -S` inserting `shapes * * FAKE`, `usefullinks.md` L89). Bins with zero expected background and nonzero data give $\ln 0 = -\infty$; Combine uses `CropUnderflows` ($10^{-9}$ rate floor) inside shape templates (`combine_fit_baseline.md` L425; `conway_nuisances_morphing_2011` L456–L463; `usefullinks.md` L69–L71).
8. **Coupled Morphing Transition Width ($q = \min_s \epsilon_s$):** Mixing $\epsilon_s = 1$ and $\epsilon_s = 0.5$ shape systematics on one process alters the $C^2$ transition radius of *every* shape systematic on that process (`model_and_likelihood.md` L245).
9. **Toy Non-Reproducibility on `.txt` Inputs & `-D` Frequentist Trap:** Passing a `.txt` datacard directly to toy methods breaks seed reproducibility due to concurrent-execution protection (`runningthetool.md` L159)—users must pre-compile with `text2workspace.py`. Passing a saved frequentist toy via `-D` instead of `--toysFile` silently drops the randomized global observables (`runningthetool.md` L210).
10. **Bayesian `rMax` Prior Bias & `flatParam` Omission:** In `MarkovChainMC`, setting `rMax` too small truncates the posterior (low bias) while setting it too large degrades acceptance / biases upward (`runningthetool.md` L43). Forgetting `flatParam` + `--X-assign-flatParam-prior` silently omits uniform priors for `rateParam`/`_norm` parameters in Bayesian and Hybrid-Bayesian runs (`commonstatsmethods.md` L325).

### 4.4 Phase 3 Source Verification Requests (C++/Python Audit Queue)

The following equations, boundary rules, and defaults are vague, contradictory, or undocumented in `v11.1.0` docs and MUST be verified directly in Combine's C++/Python source code during Phase 3:

1. **`AsymPow` & `CombineMathFuncs::logKappaForX` (`src/AsymPow.cc`, `interface/CombineMathFuncs.h`):** Confirm exact piecewise formula and boundary $|\nu| = 0.5$ against `model_and_likelihood.md` L197–L204 (and confirm `CombineLikelihoodEqns.png` is purely a diagram typo).
2. **`lnU` and `shapeU` implementation (`python/ModelTools.py`, `python/ShapeTools.py`):** Verify exact parameter range ($[-1, 1]$ vs. $[1/\kappa, \kappa]$), default value ($0$ vs. $\frac{1}{2}(\kappa + 1/\kappa)$ in `combine_paper_2024` Table 0.4.1), whether a `RooUniform` constraint PDF is attached or omitted, and how global observables / `nuisances_prefit` behave post-commit `6983f28`.
3. **Asymmetric `param` dimidated Gaussian (`python/ModelTools.py`, `src/SimpleGaussianConstraint.cc` / `RooBifurGauss`):** Verify exact PDF normalization, sign convention of `-UDown/+UUp`, and whether toy global observable sampling is symmetric (as noted in `combine_fit_baseline.md` L466).
4. **Vertical morphing $q = \min_s(\epsilon_s)$ coupling (`src/FastTemplateFunc.cc`, `src/VerticalInterpHistPdf.cc`, `src/CMSHistFunc.cc`):** Confirm whether $q = \min_s(\epsilon_s)$ truly couples across all shape NPs on a process, verify `shapeN` handling of zero/negative bins, and check `CropUnderflows` ($10^{-9}$) exact trigger conditions.
5. **`autoMCStats` threshold & signal-inclusion logic (`src/CMSHistErrorPropagator.cc`, `src/CMSHistSum.cc`, `python/ShapeTools.py`):** Verify whether step 1 sums background-only vs. signal+background by default (`include-signal`), exact rounding rule for $\omega^{\mathrm{eff}}$, exact Poisson/Gaussian split threshold (`<` vs. `<=`), and exact `y_alpha`/`nu_alpha` defaults ($N$ vs. $N+1$ vs. $\omega^{\mathrm{eff}}$).
6. **`AsymptoticLimits` exact formulas (`src/AsymptoticLimits.cc`):** Verify: (a) exact piecewise $\tilde{q}_\mu$ vs. `--qtilde=0` ($q_\mu$) $p_\mu$ and $1 - p_b$ equations; (b) exact expected quantile values (`0.025/0.16/0.5/0.84/0.975` vs. $\Phi(\pm 1), \Phi(\pm 2)$); (c) exact formula for `--signalStrengthForExpected mu0 != 0` (PR #1128); (d) handling of $\hat{\mu} < 0$, $\hat{\mu} > \mu$, and `--rMin < 0`; (e) `rMax` mutation during expected search and $32(\hat{r} + 3\sigma)$ observed cap.
7. **`Significance` `--uncapped` and `--signalForSignificance` (`src/Significance.cc`):** Verify exact formula and sign when $\hat{\mu} < \mu_0$ under `--uncapped`, and whether `rMin` must be negative to allow negative significance.
8. **`HybridNew` `--testStat` variants (`src/HybridNew.cc`, `src/ProfiledLikelihoodRatioTestStatExt.cc`):** Enumerate every supported `--testStat` value (specifically `ATLAS`, `LHC`, `LHCFC`, `Profile`, `TEV`, `LEP`, `PL`), verify exact sign conventions and tail integrals for $p_\mu$ and $p_b$, confirm the missing factor of 2 in `RooStats::HypoTestResult`, and inspect the `v11.1.0 -> main` `rAbsAcc`/`rRelAcc` `AND`-convergence change (`684754e`).
9. **Saturated GoF constraint treatment (`src/GoodnessOfFit.cc`, `src/CachingNLL.cc`):** Verify exact definition of $\mathcal{L}_S$ for counting, template, `autoMCStats`, and parametric channels, especially how auxiliary constraints and frozen/bounded nuisances enter both numerator and denominator.
10. **Look-Elsewhere Effect upcrossing script (`test/leeFromUpcrossings.py`):** Verify exact formula used for one-sided $q_0$ vs. two-sided $\chi^2_1$ (factor of $1/2$ placement) and inspect the three `main` bugfixes (`7252f69`, `e9af8b1`, `6426692`).
11. **`--robustFit=1` & `CascadeMinimizer` error level (`src/FitterAlgoBase.cc`, `src/CascadeMinimizer.cc`):** Confirm why `0.494473` ($0.68$ quantile) vs. `0.5` ($0.6827$ quantile) occurs, and how `MINIMIZER_no_analytic` changes minimizer recreation.
12. **Gaussian NP bound ranges & `optimizeBounds` (`python/ModelTools.py`, `src/FitterAlgoBase.cc`):** Verify exact default ranges for every NP type (`lnN`, `shape`, `shapeN`, `gmN`, `param`, `autoMCStats`) and which methods strip vs. retain them.

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Think About Combine (Conventions to Preserve)

Physicists trained on CMS DAS tutorials and `arXiv:2404.06614` carry a clear 3-stage mental model:
1. **Declarative Model = Datacard:** A human-readable plain-text table of channels (`bin`), processes (`process`, with $\le 0$ = signal, $> 0$ = background), reference yields (`rate`), and correlated nuisance rows (`lnN`, `gmN`, `shape`, `rateParam`, `autoMCStats`). Shared nuisance names mean 100% correlation across channels and analyses (`combineCards.py` composability).
2. **Compiled Graph = Workspace:** `text2workspace.py` freezes the datacard, templates, and Python `PhysicsModel` into a binary `RooWorkspace` containing `ModelConfig` (`POIs`, `NPs`, `GlobalObservables`, `data_obs`).
3. **Statistical Query = `combine -M <Method>`:** One binary answers all questions—limits (`AsymptoticLimits`, `HybridNew`, `MarkovChainMC`), discovery (`Significance`), parameter measurements & scans (`MultiDimFit`), and model diagnostics (`FitDiagnostics`, `GoodnessOfFit`, `ChannelCompatibilityCheck`).
4. **Canonical Vocabulary & Muscle Memory:** Signal strength `r`; pre-fit vs. post-fit (`fit_b`, `fit_s`); pulls $(\hat{\nu} - \nu_0)/\sigma_0$ and constraints $\Delta\hat{\nu}/\sigma_0$; impacts $\Delta r^\pm$; 6-row `AsymptoticLimits` output (`Observed`, `2.5%`, `16.0%`, `50.0%`, `84.0%`, `97.5%`); `quantileExpected == -1` for observed/best-fit; `2*deltaNLL` plotted against $1.0$ ($1\sigma$) and $3.84$ ($2\sigma$) in 1D or $2.30$ / $5.99$ in 2D; Brazil-band limit plots.

### 5.2 Sources of Severe Ergonomic Pain & Boilerplate in Combine

1. **Installation & Environment Wall:** Requires either `CMSSW_16_0_0` (multi-GB CVMFS/Apptainer stack) or compiling C++ against tightly version-coupled ROOT/RooFit/Boost/Eigen/GSL (`pixi` and containers alleviate this only partially; `ulimit -s unlimited` is still needed to avoid workspace segfaults!).
2. **Blinding Footguns:** Defaults invert silently across methods (`AsymptoticLimits` and `HybridNew` unblind by default; `Significance -t -1` is blind by default). Remembered incantations (`--run blind` vs. `--noFitAsimov` vs. `--bypassFrequentistFit` vs. `--toysFrequentist` vs. `-D toy_asimov`) are a persistent source of accidental unblinding in CMS analyses.
3. **Multi-Step Toy & Grid Ceremonies:** Running `HybridNew` limits, toy significances, Feldman–Cousins contours, `GoodnessOfFit` p-values, or LEE scans requires manually orchestrating 3–5 separate commands (`GenerateOnly` / `--singlePoint` loops $\to$ `combineTool.py` batch submission $\to$ `hadd` $\to$ `--readHybridResults --grid` / external Python scripts), with subtle failure modes if `-m` mismatches, `--noUpdateGrid` is misused, or `-D` is passed instead of `--toysFile`.
4. **Inconsistent Scaling & Overloaded Output Schemas:** Remembering where to multiply by 2 (`MultiDimFit` `deltaNLL`, `HybridNew` `HypoTestResult`) vs. where it is already multiplied (`GoodnessOfFit`, `ChannelCompatibilityCheck`); decoding the overloaded `limit` branch and magic negative `quantileExpected` sentinels (`-1`, `-2`).
5. **Opaque Numerical Failures & Magic `--X-rtd` Incantations:** Minuit failures often manifest as silent wrong numbers (e.g., `FitDiagnostics` Minos falling back to full range bounds, `AsymptoticLimits` stopping early at low CL, `autoMCStats` falling into a false minimum, counting cards failing at high yields until converted to `FAKE` shapes) requiring tribal-knowledge flags (`--cminDefaultMinimizerStrategy 0`, `--robustFit 1`, `--robustHesse 1`, `--X-rtd ADDNLL_CBNLL=0`, `--X-rtd MINIMIZER_no_analytic`).
6. **Scattered Documentation & Stale Formulas:** Statistical theory (`what_combine_does/`), operational recipes (`part3/`), and troubleshooting (`FAQ`) contradict each other on formulas and flags (Sec. 4.1), while several features (`--testStat ATLAS`, `--qtilde=0`, exact `autoMCStats` internals) are only discoverable by reading `--help` or C++ source.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

| Feature / Method / Construct | Combine `v11.1.0` (+ `main`) Behavior | `combine-fit v0.3.2` Status | Nuances & Notes |
|---|---|---|---|
| **Counting experiment likelihood** | Poisson per channel; numerically unstable at very large counts without `FAKE` shapes | **Covered** | Stable natively across arbitrary counts; handles `shapes * * FAKE` too. |
| **Binned template likelihood** | Multi-channel, multi-bin Poisson product over `TH1` / `RooDataHist` / pandas | **Covered** *(Partial for input formats)* | Reads ROOT `TH1` via pure-Rust `hep-root` (no ROOT install); `RooDataHist` and pandas inputs not supported. |
| **Unbinned / parametric extended ML (`RooAbsPdf`, `RooDataSet`, `RooWorkspace`)** | Full RooFit extended ML, `pdfname_norm`, `RooParametricShapeBinPdf`, hybrid template+parametric combination | **Missing** | `combine-fit` reads text datacards + `TH1` files only (`validate` peeks workspace yields via `hep-root`, but fitting `RooWorkspace` / parametric PDFs is absent). |
| **Nuisance constraints: `lnN` (sym & asym)** | `AsymPow` ($C^2$ quintic on $|\nu|<0.5$) + $\mathcal{N}(y;\nu,1)$ | **Covered** | Matches Combine's exact `logKappaForX` (`v10.3.1`); analytic gradients. |
| **Nuisance constraints: `gmN`, `lnU`, `flatParam`, `extArg`, `rateParam` (value + `TFormula`)** | Poisson/Gamma (`gmN`), uniform $[-1,1]$ (`lnU`), unconstrained/formula rate modifiers | **Covered** | `combine-fit` also rejects several silent Combine parsing bugs (e.g., duplicate `rateParam` double-multiplication, `rateParam` named `r`). `rateParam` imported from `RooWorkspace` is Missing. |
| **Nuisance constraints: `param` (sym & asym)** | Normal $\mathcal{N}(y;\nu,U)$ or dimidated Gaussian `-U_-/+U_+` | **Partial** | Supports `param` lines including ranges and `r` constraint; asymmetric `param` uses symmetric constraint in toy observable draws (`combine_fit_baseline.md` L466). |
| **Legacy / specialized directives (`gmM`, `trG`, `unif`, `dFD`, `constr`, `nuisance edit`)** | Supported in datacard parser / `ModelTools.py`; `constr` adds Gaussian penalty on `TFormula` (unfolding regularization) | **Missing** | Explicitly listed as not yet implemented (`combine_fit_baseline.md` L597). |
| **Template shape morphing (`shape`, `shapeN`, `shapeU`, `shape?`)** | Factored asym. log-normal norm + $C^2$ vertical morphing (`direct` or `log`); `shapeU` flat in $[-1,1]$ | **Covered** | Reads `shape`, `shapeN`, `shapeU`, `shape?`. (Verify `q = min(eps)` coupling and `CropUnderflows` $10^{-9}$ edge case in Phase 3.) |
| **MC statistical uncertainties (`autoMCStats`)** | Barlow-Beeston-lite (1 Gaussian NP/bin, analytic quadratic profiling) above threshold; per-process Poisson/Gaussian below threshold | **Covered** | Implements both BB-lite closed-form analytic profiling and below-threshold per-process Poisson/Gaussian NPs. |
| **Discrete profiling (`RooMultiPdf`, `discrete`)** | Minimizes envelope over discrete PDF index via `CascadeMinimizer` | **Missing** | Not implemented in `combine-fit v0.3.2`. |
| **Custom `PhysicsModel` (`-P`) & Multi-POI models** | Arbitrary Python physics models (`MultiSignalModel`, `floatingXSHiggs`, STXS-to-EFT/SMEFT, interference) | **Missing** | Single signal strength `r >= 0` only; no `-P` physics models or multi-POI support. |
| **Global observables ($\nu$ vs. $y$) & Pre-/Post-fit Asimov datasets** | Explicit global observables; pre-fit (`--noFitAsimov`/`--run blind`) and post-fit (`--toysFrequentist` / `AsymptoticLimits` default); Pseudo-Asimov for unbinned | **Covered** *(binned)* | Explicit global observables, pre-fit & post-fit Asimov, `--bypassFrequentistFit`, and global-observable range clipping reproduced in `combine-fit combine`. Unbinned Pseudo-Asimov is Missing. |
| **MLE, Hesse, `robustHesse`, Minos & Profile Intervals** | `CascadeMinimizer` (Minuit2/Minuit/GSL), default tol `0.1`, Hesse, `robustHesse`, Minos (`0.5`), `--robustFit` (`0.4945`) | **Intentionally Divergent** *(Covered with higher precision)* | Pure-Rust L-BFGS-B + Newton with analytic gradients, full precision (no `0.1` EDM slop), Hessian eigenspectrum diagnostics, and multi-start global search (`--starts N`, `--deepest`) to catch `autoMCStats` false minima; `combine-fit combine` emulates Combine's range/error conventions where needed. |
| **Asymptotic $\mathrm{CL}_s$ Upper Limits (`AsymptoticLimits`, $\tilde{q}_\mu$)** | Observed + 5 expected quantiles, `--rule CLs`/`CLsplusb`, `--cl`, `--run blind`, `--signalStrengthForExpected` (`v10.5.1+`), `--qtilde=0` | **Partial** | Core observed + 5 expected $\mathrm{CL}_s$ bands with $\tilde{q}_\mu$ and a-posteriori/blind Asimov are **Covered** (solved to $10^{-6}$ precision, avoiding Combine's low-CL `0.005` early-stop bug); missing `--signalStrengthForExpected != 0`, `--qtilde=0` (ATLAS $q_\mu$), `--singlePoint`/`--getLimitFromGrid`, and negative `r`. |
| **Asymptotic Discovery Significance (`Significance`, $q_0$)** | Observed & expected ($-t\,-1$) $Z_0 = \sqrt{q_0}$, `--pval`, `--uncapped`, `--signalForSignificance` | **Partial** | Observed & expected $Z_0 = \sqrt{q_0}$ ($r \ge 0$) are **Covered**; `--uncapped` (negative $r$) and `--signalForSignificance != 0` are Missing. |
| **Toy-Based Limits, Significances & Feldman–Cousins (`HybridNew`)** | `LHC` ($\tilde{q}_\mu$), `ATLAS` ($q_\mu$), `TEV`, `LEP`, `Profile`, `LHC-significance`, `LHC-feldman-cousins`, Hybrid-Bayesian, grid interpolation | **Missing** | Explicitly refused in `combine-fit v0.3.2`. |
| **Bayesian Limits & Credible Regions (`BayesianSimple`, `MarkovChainMC`)** | Quadrature & MCMC (`ortho`/`gaus`/`uniform`/`fit`), custom `--prior`, multi-D chains, `debugChains.py` | **Missing** | Not implemented in `combine-fit v0.3.2`. |
| **Likelihood Scans & Multi-D Contours (`MultiDimFit`)** | `none`, `singles`, `cross`, `contour2d`, `random`, `fixed`, `grid`, `--fastScan`, `--saveWorkspace`, `--snapshotName` | **Partial** | Supports `none`, `singles`, and 1D `grid` (for $r \ge 0$) in `combine-fit combine`; missing `cross`, `contour2d`, `random`, `fixed`, `--fastScan`, `--saveNLL`, multi-POI, negative $r$, and snapshots. |
| **Fit Diagnostics, Pulls, Impacts & Post-fit Shapes** | `FitDiagnostics` (`fitDiagnostics.root`, 200 shape toys default) + `combineTool.py -M Impacts` | **Covered** *(Intentionally Divergent in UX)* | Native `diagnostics` (analytic linear propagation + `--toys`, 2000 toys default in `combine` shim, JSON/CSV/z-scores/stacks) and single-command `impacts` (JSON + PDF); `combine-fit combine` writes ROOT `fitDiagnostics*.root` (`TH1F`, `TH2F`, `TTree`) without RooFit `RooFitResult`/`RooArgSet` objects. |
| **Goodness-of-Fit (`GoodnessOfFit`)** | `saturated`, `KS`, `AD` with toys & channel masking (`--setParametersForFit`/`Eval`) | **Partial** | `saturated` with `--toysFrequentist` is **Covered** (plus analytic per-bin Poisson$\otimes$Gaussian z-scores); `KS`, `AD`, and channel masking are Missing. |
| **Channel Compatibility (`ChannelCompatibilityCheck`)** | Simultaneous vs. per-channel $r_i$ likelihood ratio $q_{\mathrm{CCC}}$ | **Missing** | Not implemented in `combine-fit v0.3.2`. |
| **Look-Elsewhere Effect (LEE / Global Significance)** | Gross–Vitells upcrossings (`leeFromUpcrossings.py`) and brute-force mass-scan toys | **Missing** | Not implemented in `combine-fit v0.3.2`. |
| **Datacard Validation & Linting** | CombineHarvester `ValidateDatacards.py` (11 checks) | **Covered** *(Superset)* | Reproduces all 11 official `ValidateDatacards.py` checks (`--official-json` byte-compatible) plus structural/pathology linting (`lint`: same-sided `lnN`, extreme factors, empty-bin MC-stat pinning). |
| **Parameter Ranges, Wildcards & Runtime Ergonomics** | `--freezeParameters` regexes (`rgx{}`, `var{}`), `allConstrainedNuisances`, `--freezeNuisanceGroups`, silent continuation on bad flags/params | **Intentionally Divergent** *(Partial for regexes)* | Deliberately stops with clear error messages on Combine silent-failure pathologies (out-of-range unconstrained params, invalid `--cl`, `nan`/`inf`, unknown param names); `rgx{}`/`var{}`/`allConstrainedNuisances` and naming `autoMCStats` params in CLI flags are Missing. |
