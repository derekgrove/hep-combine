# CMS Combine Statistical & Mathematical Reference Compendium (`v11.1.0` + `main`)

> **Target Baseline:** CMS Combine **`v11.1.0`** (2026-09-28; CMSSW `16_0_0` / ROOT `6.36.07`) plus the **`v11.1.0` → `main`** delta (through commit `4d199a0`, November 2026). Older releases (`v7`–`v10`) are cited strictly as historical context explaining persistent quirks or defaults.  
> **Comparison Baseline:** `combine-fit` **`v0.3.2`** (read-only capability-gap classification in Section 7).  
> **Epistemic Standard:** Every mathematical construct below separates **(A) Textbook / Paper Definition** from **(B) Exact Combine `v11.1.0` (+ `main`) Implementation Caveats**, with all 18 inter-report contradictions and 26 official doc/paper-vs-code discrepancies adjudicated against verbatim C++/Python source code per [audit_report.md](audit_report.md).

---

## Navigation & Source-Report Index

| Section | Core Mathematical Scope | Detailed Primary Reports |
| :--- | :--- | :--- |
| **§1** | Unified likelihood factorization, primary observation models, constant-offset algebra, full auxiliary constraint & bounds catalog | [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md), [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) |
| **§2** | `AsymPow` / `logKappaForX`, vertical & horizontal morphing, `RooSplineND`, `autoMCStats` (BB & analytic BB-lite), `RooParametricHist` | [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md), [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) |
| **§3** | Complete test-statistic taxonomy ($t_\mu$, $\tilde{t}_\mu$, $q_{\mathrm{FC}}$, $q_0$, $q_\mu$, $\tilde{q}_\mu$, $q_{\mathrm{TEV}}$, $q_{\mathrm{LEP}}$, `MLZ`) & piecewise boundaries | [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md), [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) |
| **§4** | Asymptotics (Wilks/Wald/CCGV/Asimov/$\mathrm{CL}_s$), exact toy-based frequentist/hybrid (`HybridNew`), Bayesian, `FeldmanCousins`, minimization & LEE | [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md), [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md), [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) |
| **§5** | Discrete profiling (`RooMultiPdf`), Goodness-of-Fit (`saturated`, `KS`, `AD`), `ChannelCompatibilityCheck`, Unfolding (`constr`), Simplified Likelihoods (SLv1/SLv2) | [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md), [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) |
| **§6** | Verified documentation/paper errata ledger, `v11.1.0` → `main` mathematical deltas, and external verification boundaries | [audit_report.md](audit_report.md), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) |
| **§7** | Capability-gap classification relative to `combine-fit` `v0.3.2` | [audit_report.md](audit_report.md), [modules/01](modules/01_statistical_foundations.md)–[05](modules/05_advanced_unfolding_simplified_lh.md), [audits/01](audits/01_parser_model_morphing_internals.md)–[02](audits/02_fitter_minimizer_methods_internals.md) |

### Master Notation & Scaling Conventions

| Symbol | Meaning | Combine / RooFit Symbol & Scaling Caveat |
| :--- | :--- | :--- |
| $\vec{\mu}$ (or $\mu$, $r$) | Parameters of interest (POIs) | Default single POI `r[1, 0, 20]` scaling signal processes (`process_id <= 0`). |
| $\vec{\nu}$ (or $\vec{\theta}$) | Nuisance parameters (NPs) | Varied during profiling; constrained NPs standardized to unit normal $\mathcal{N}(0,1)$ where possible. |
| $\vec{y}$ (or $\tilde{\vec{\theta}}$) | Auxiliary ("global") observables | Named `<name>_In` in workspace & `FitDiagnostics` trees; constant during a fit, fluctuated in `--toysFrequentist`, shifted in Asimov datasets. |
| $(\hat{\vec{\mu}}, \hat{\vec{\nu}})$ | Unconditional global MLE | Subject to active parameter bounds (which depend on whether the method calls `FitterAlgoBase::optimizeBounds()`!). |
| $\hat{\hat{\vec{\nu}}}(\vec{\mu})$ | Conditional MLE of NPs at fixed $\vec{\mu}$ | Maximizes $\mathcal{L}(\vec{\mu}, \vec{\nu})$ over $\vec{\nu}$ for fixed $\vec{\mu}$. |
| $\mathrm{NLL}$ | Negative log-likelihood $-\ln\mathcal{L}$ | Shifted by `constantZeroPoint_` and per-fit `zeroPoint_` in `CachingSimNLL`. |
| $\Delta\mathrm{NLL}$ (`deltaNLL`) | $-\ln\lambda(\vec{\mu}) = \mathrm{NLL}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu})) - \mathrm{NLL}(\hat{\vec{\mu}}, \hat{\vec{\nu}})$ | **No factor of 2** in `MultiDimFit` `deltaNLL` branch and in `HybridNew` `RooStats::HypoTestResult`! |
| $q$, $t_\mu$, $\tilde{q}_\mu$ | Profile likelihood ratio test statistics $-2\ln\lambda$ | **Factor of 2 included**: $q = 2\,\Delta\mathrm{NLL}$ ($\chi^2$ scale). |
| $\Phi(z)$, $\Phi^{-1}(p)$ | Standard normal CDF and inverse CDF (quantile) | `ROOT::Math::normal_cdf(z)`, `normal_cdf_c(z)` $= 1 - \Phi(z)$, `normal_quantile(p, 1.0)`. |
| $F^{-1}_{\chi^2_d}(p)$ | Chi-square quantile with $d$ degrees of freedom | `ROOT::Math::chisquared_quantile_c(1 - p, d)`. Note $\frac{1}{2} F^{-1}_{\chi^2_1}(0.68) = 0.494473 \neq 0.5 = \frac{1}{2} F^{-1}_{\chi^2_1}(0.682689)$. |

---

## 1. Unified Likelihood Factorization & Constant-Offset Algebra

### 1.1 Full Simultaneous Likelihood Factorization

#### Textbook / Paper Definition
Following CMS Combine's reference formulation (`arXiv:2404.06614v2` Sec. 0.3, Eqs. 1–4; `docs/what_combine_does/model_and_likelihood.md`), a combined statistical model over $N_C$ mutually independent channels, primary observables $\vec{x}$, auxiliary (global) observables $\vec{y}$, POIs $\vec{\mu}$, and nuisance parameters $\vec{\nu}$ factorizes as:

$$\mathcal{L}(\vec{\mu}, \vec{\nu} \mid \vec{x}, \vec{y}) = \mathcal{L}_{\mathrm{primary}}(\vec{\mu}, \vec{\nu} \mid \vec{x}) \cdot \mathcal{L}_{\mathrm{auxiliary}}(\vec{\nu} \mid \vec{y}) = \left[\prod_{c=1}^{N_C} \mathcal{L}_c(\vec{\mu}, \vec{\nu} \mid \vec{x}_c)\right] \left[\prod_{k=1}^{N_E} p_k(y_k \mid \nu_k)\right].$$

**Structural axioms:**
1. **Channel independence:** Channels $c \in \{1, \dots, N_C\}$ are statistically disjoint event selections; multi-analysis combinations multiply channel likelihoods directly.
2. **Global-observable factorization:** Each constrained NP $\nu_k$ is paired with a unique independent auxiliary measurement $y_k$ whose sampling PDF is $p_k(y_k \mid \nu_k)$. Multiple occurrences of the same NP name across channels share a **single** $\nu_k$ and **single** $p_k(y_k \mid \nu_k)$ (100% correlation). Partial correlations must be diagonalized by the user into orthogonal eigen-nuisances.
3. **Reparameterization invariance:** Only the coupled pair $(n^{\mathrm{exp}}(\nu_k),\, p_k(y_k \mid \nu_k))$ is physically meaningful; any smooth monotonic transformation of $\nu_k$ leaves $\mathcal{L}$ invariant.

**Why $\nu_k$ and $y_k$ MUST be separated explicitly:**
- **Frequentist parametric bootstrap (`--toysFrequentist`, `LHC-limits`):** Fix $\nu_k = \hat{\hat{\nu}}_k(\vec{\mu})$ from observed data, draw primary toy data $\vec{x}^{\mathrm{toy}} \sim p(\vec{x}; \vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))$, **and** fluctuate each auxiliary measurement $y_k^{\mathrm{toy}} \sim p_k(y_k \mid \hat{\hat{\nu}}_k(\vec{\mu}))$. During the fit to that toy, $\nu_k$ floats while $y_k^{\mathrm{toy}}$ is held constant.
- **Hybrid-Bayesian marginalization (default `-t N`, `LEP`):** Hold $y_k = y_{k,0}$ fixed at nominal, draw $\nu_k^{\mathrm{toy}} \sim p_k(\nu_k \mid y_{k,0}) \propto p_k(y_{k,0} \mid \nu_k)\pi_k(\nu_k)$ (with flat prior $\pi_k = \text{const}$), and generate $\vec{x}^{\mathrm{toy}} \sim p(\vec{x}; \vec{\mu}, \vec{\nu}^{\mathrm{toy}})$.
- **Exact post-fit Asimov construction (`AsymptoticLimits`, `-t -1 --toysFrequentist`):** For the Asimov dataset generated at $(\vec{\mu}', \vec{\nu}')$ to have its exact unconstrained MLE at $(\vec{\mu}', \vec{\nu}')$, **both** primary counts must equal $n_{cb}^{\mathrm{exp}}(\vec{\mu}', \vec{\nu}')$ **and** every global observable must be shifted to $y_{k,A} = \nu'_k$ so that $\partial\ln p_k(y_{k,A}\mid\nu_k)/\partial\nu_k|_{\nu_k=\nu'_k} = 0$.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
- **Factorization engine (`src/CachingNLL.cc:840–1000`, `src/Combine.cc:1330–1364`):** Under default `--nllbackend combine`, `text2workspace.py` builds a `RooSimultaneousOpt` (`--optimize-simpdf-constraints none|lhchcg|cms`) and `combineCreateNLL()` wraps it in `cacheutils::CachingSimNLL`, splitting channels from global constraints via `utils::factorizePdf()`.
  - **`--optimize-simpdf-constraints=cms` silent drop (`python/ShapeTools.py:404`):** Guards `simPdf.addExtraConstraints(self.out.nuisPdfs)` with `if len(self.DC.systs)`, silently dropping all `autoMCStats` constraints when a card has zero explicit systematic rows.
  - **`--optimize-simpdf-constraints=lhchcg` `model_b` duplication (`python/ShapeTools.py:327`):** Deduplicates `nuisPdfs` onto channel 0 for `model_s`, but forgets the `i > 0` guard in `model_b`.
- **Channel masking (`--channel-masks`, `mask_<ch>=1`):** Creates constant `mask_<bin>[0]` variables in `RooSimultaneousOpt::addChannelMasks()`. Masked channels drop out of $\mathcal{L}_{\mathrm{primary}}$ while keeping $\mathcal{L}_{\mathrm{auxiliary}}$ active.
  - **CRITICAL BUG (`v11.1.0` AND `main`, IR-02 in [audit_report.md](audit_report.md)):** Neither `v11.1.0`'s `createNLLPassthrough` nor `main`'s new `ChannelSumNLL` (`combine_main/src/ChannelSumNLL.cc`, commit `cf375fc`) ever reads `RooSimultaneousOpt::channelMasks()`. Even though `Combine.cc:788–797` logs `"Found N active channel masks"`, running `--nllbackend cpu` or `codegen` **silently includes masked channels in the NLL**. (`ChannelSumNLL::m_internalMasks` is driven solely by discrete profiling's `setMaskNonDiscreteChannels`.)
- **POI constraint dropping (`--redefineSignalPOIs`, `src/Combine.cc:609`, IR-11):** Promoting a constrained nuisance `<name>` to a POI sets RooFit attribute `ignoreConstraint` on the constraint PDF `<name>_Pdf` (not on the variable). Respected by `CachingSimNLL` and `main`'s `ChannelSumNLL`, but **silently ignored** in `v11.1.0` non-`combine` backends and `main` under `--X-rtd SIMNLL_ROOFIT_MONOLITHIC=1`.
- **Hardcoded `"CMS_channel"` (`src/CachingNLL.cc:1096`):** `CachingSimNLL::setData()` literally searches for `"CMS_channel"` rather than `pdfOriginal_->indexCat().GetName()`.

*Detailed sources:* [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.1), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§3.2), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§2.2–2.3), [audit_report.md](audit_report.md) (§2.1 IR-02, IR-11).

---

### 1.2 Primary Channel Observation Models

#### 1.2.1 Counting Experiment & Binned Template Likelihood

##### Textbook / Paper Definition
A counting experiment is the single-bin ($N_B^c = 1$) special case of the binned Poisson template likelihood (`arXiv:2404.06614v2` Eqs. 4–5, 10–11; `docs/what_combine_does/model_and_likelihood.md` L76–L143):

$$\mathcal{L}_{\mathrm{primary}}^{\mathrm{binned}}(\vec{\mu}, \vec{\nu}) = \prod_{c=1}^{N_C} \prod_{b=1}^{N_B^c} \mathrm{Pois}\!\left(n_{cb} \;\middle|\; n_{cb}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu})\right), \qquad \mathrm{Pois}(n \mid \lambda) = \frac{\lambda^n e^{-\lambda}}{\Gamma(n+1)}.$$

The expected yield in channel $c$, bin $b$ is:

$$n_{cb}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu}) = \max\!\left(0,\; \sum_{p} M_{cp}(\vec{\mu})\, N_{cp}(\vec{\nu})\, \omega_{cbp}(\vec{\nu}_S) + E_{cb}(\vec{\mu}, \vec{\nu}, \vec{\nu}_B)\right),$$

where:
- $M_{cp}(\vec{\mu})$ is the physics-model yield multiplier (default: $M_{cp}(\mu) = \mu \equiv r$ for signal processes with datacard `process_id <= 0`, and $1$ for backgrounds with `process_id > 0`; custom Python `-P` models define arbitrary $M_{cp}(\vec{\mu}, \vec{\nu})$);
- $N_{cp}(\vec{\nu})$ is the product of process normalization modifiers (§2.1);
- $\omega_{cbp}(\vec{\nu}_S)$ is the vertically/horizontally morphed template bin yield (§2.2–2.3);
- $E_{cb}(\vec{\mu}, \vec{\nu}, \vec{\nu}_B)$ is the finite MC-statistics shift (§2.4).

##### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **Counting channels (`CountingModelBuilder`, `python/ModelTools.py:1123`):** Built as `RooPoisson("pdf_bin<c>", ..., n_obs_bin<c>, n_exp_bin<c>, /*noRounding=*/true)`, using the continuous Gamma denominator $\Gamma(n+1)$ for non-integer Asimov/weighted counts. At very large counts, `RooPoisson` suffers numerical precision loss and `--saveNormalizations`/`--saveShapes` fail unless converted to a 1-bin dummy shape channel via `shapes * <ch> FAKE` (or `combineCards.py -S`).
2. **Two distinct binned-template graph architectures (`python/ShapeTools.py:191–287`):**
   - **Standard (`RooAddPdf`, no `autoMCStats`):** Each process has a unit-normalized template PDF (`FastVerticalInterpHistPdf2`, $\int f_{cp}\,dx = 1$) multiplied by its total rate `n_exp[_final]_bin<c>_proc_<p>`. Shorter channels are zero-padded to `maxbins` on a shared observable `CMS_th1x[0, maxbins]` (unless `--X-no-optimize-bins`), and `FastVerticalInterpHistPdf2::setActiveBins()` floors even inactive padded bins to $10^{-9}\times\text{rate}$ (`src/VerticalInterpHistPdf.cc:890–891`).
   - **`autoMCStats` (`RooRealSumPdf`):** Wraps a single `CMSHistErrorPropagator` (or `CMSHistSum` under `--use-histsum`) inside a 1-component extended `RooRealSumPdf` with coefficient `ONE = 1.0`. Underlying `CMSHistFunc` templates are **unnormalized bin densities** ($n_b / \Delta x_b$), `selfNormBins` sets base `nominal = 1.0` (or $1/N$ for `gmN`), and inactive padded bins stay exact `0`.
3. **Zero-rate pruning & `gmN 0` coercion (`python/DatacardParser.py:651–652`):** Processes with `rate == 0` are dropped during workspace creation—**except** if a `gmN 0` line gives a non-zero $\alpha_{cp}$, in which case the parser silently rewrites `DC.exp[b][p] = 1e-6` to prevent pruning.
4. **Actual yield floor (`interface/FastTemplate.hpp:72–76`):** Rather than $\max(0, \dots)$, template morphing and `CMSHistErrorPropagator` clamp bin densities at **`1e-9`** (`CropUnderflows(1e-9)`).

#### 1.2.2 Unbinned & Binned Parametric Extended Maximum Likelihood

##### Textbook / Paper Definition
For continuous observables $\vec{x}$ with normalized parametric PDFs $\mathrm{pdf}_{cp}(\vec{x}; \vec{\mu}, \vec{\nu})$ (`arXiv:2404.06614v2` Eqs. 2–3, 18–19; `docs/what_combine_does/model_and_likelihood.md` L90–98, L328–353):

$$\mathcal{L}_{\mathrm{primary}}^{\mathrm{parametric}}(\vec{\mu}, \vec{\nu}) = \prod_{c} \left[ \mathrm{Pois}\!\left(n_{c,\mathrm{tot}}^{\mathrm{obs}} \;\middle|\; n_{c,\mathrm{tot}}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu})\right) \prod_{i=1}^{n_{c,\mathrm{tot}}^{\mathrm{obs}}} \sum_{p} f_{cp}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu})\, \mathrm{pdf}_{cp}(\vec{x}_i; \vec{\mu}, \vec{\nu}) \right],$$

with:

$$n_{cp}^{\mathrm{exp}}(\vec{\mu}, \vec{\nu}) = n_0^{cp}\, \eta_{cp}^{\mathrm{ws}}(\vec{\mu}, \vec{\nu})\, M_{cp}(\vec{\mu})\, N_{cp}(\vec{\nu}), \qquad n_{c,\mathrm{tot}}^{\mathrm{exp}} = \max\!\left(0, \sum_p n_{cp}^{\mathrm{exp}}\right), \qquad f_{cp}^{\mathrm{exp}} = \frac{n_{cp}^{\mathrm{exp}}}{\sum_{p'} n_{cp'}^{\mathrm{exp}}},$$

where $\eta_{cp}^{\mathrm{ws}}$ is an optional `RooAbsReal` named `<pdfname>_norm` automatically detected in the input `RooWorkspace`.

When a continuous parametric PDF is evaluated against **binned** data (`RooDataHist`), midpoint evaluation $\mu_j^{\mathrm{naive}} = N_{\mathrm{tot}}\, p(x_j^{\mathrm{mid}})\,\Delta x_j$ incurs quadrature bias $\frac{\Delta x_j^3}{24} p''(\xi_j)$. Exact binned evaluation requires integrating over each bin (`arXiv:2404.06614v2` Eq. 19):

$$f_p(x_b; \vec{\mu}, \vec{\nu}) = \int_{\mathrm{bin}\, b} \mathrm{pdf}_p(x; \vec{\mu}, \vec{\nu})\,\mathrm{d}x.$$

##### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **`RooParametricShapeBinPdf` buffer overflow (`interface/RooParametricShapeBinPdf.h:47`, `src/RooParametricShapeBinPdf.cc:95–97`):** Implements exact 1D per-bin integration (floored at `0.0`), but stores bin edges in a fixed array `Double_t xArray[2000]` with **zero bounds checking**—histograms with $\ge 2000$ bins corrupt memory.
2. **`norm_rename_map` multi-channel decoupling bug (`python/ShapeTools.py:754–768`):** If two channels reference the same workspace PDF `oname` with a `RooRealVar` `<oname>_norm`, Channel 1 renames `<oname>_norm` in place to `shape*_ch1__norm` and imports it; Channel 2 finds it via `norm_rename_map`, renames it again to `shape*_ch2__norm`, and imports a **second independent variable**, silently decorrelating their normalizations.
3. **`VectorizedCBShape` (`--X-rtd ADDNLL_CBNLL=1`, default ON; `src/VectorizedCB.cc:16–20, 93–106`):** Throws `std::invalid_argument` if `RooCBShape`'s first argument `m` is a `RooFormulaVar` rather than the raw observable (workaround: `--X-rtd ADDNLL_CBNLL=0`). In default sorted mode (`VECTCB_MODE=0`), hard-zeros all events with $x > m_0 + 10\sigma$ and hardcodes $\alpha > 0$ (broken for right-hand tails $\alpha < 0$).
4. **`RooPower` (`src/HGGRooPdfs.cc` & `combine_main` commit `0dd4f49`):** In `v11.1.0`, the analytical integral $(x_{\max}^{c+1} - x_{\min}^{c+1})/(c+1)$ suffers catastrophic cancellation near $c = -1$ (guarded only at exact `c == -1.0`). On `main`, for $|t| = |c + 1| < 10^{-4}$ it evaluates $\exp(t\ln x_{\min})\,\operatorname{expm1}(t\ln(x_{\max}/x_{\min}))/t$ with a custom Clad reverse-mode AD pullback using a 4th-order Taylor polynomial of $\phi(u) = (u e^u - \operatorname{expm1}(u))/u^2$ for $|u| < 10^{-2}$.
5. **`RooDoubleCBFast` (`v11.1.0` vs. `main`):** `v11.1.0` stabilizes tail integrals near $n_{1,2} \to 1$ (#1253); on `main` (for ROOT $\ge 6.38.02$), `RooDoubleCBFast` (ClassDef v2) inherits directly from upstream `RooCrystalBall` with automatic `migrateFromV1()` schema evolution.
6. **Hybrid template + parametric combination:** Directly supported via $\mathcal{L}_{\mathrm{combined}} = \left(\prod_{c\in\mathrm{templ}} \mathcal{L}_c\right)\left(\prod_{c\in\mathrm{param}} \mathcal{L}_c\right)\mathcal{L}_{\mathrm{aux}}$.

---

### 1.3 Constant-Offset, Extended Poisson & Zero-Point Algebra

#### Textbook / Paper Definition
In likelihood-ratio inference, any additive constant $C$ independent of $(\vec{\mu}, \vec{\nu})$ cancels identically in $\Delta\mathrm{NLL} = \mathrm{NLL}(\vec{\mu}, \hat{\hat{\vec{\nu}}}) - \mathrm{NLL}(\hat{\vec{\mu}}, \hat{\vec{\nu}})$ and in $-2\ln\lambda$. Subtracting the data-only Stirling term $\sum_i (n_i - n_i\ln n_i)$ or the initial-point NLL keeps the objective near $O(1)$ for floating-point stability in gradient/Hessian minimization.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats (`src/CachingNLL.cc`)
Combine layers **three** distinct offset mechanisms inside `CachingAddNLL` and `CachingSimNLL`:

$$\mathrm{NLL}_{\mathrm{CachingSimNLL}}(\vec{\mu}, \vec{\nu}) = \sum_{c \in \mathrm{unmasked}} \left[ -\sum_{i} w_{ci}\ln\!\left(\frac{p_{ci}}{\sum_j c_{cj}}\right) + \mathrm{NLL}_{\mathrm{ext},c} - C_{0,c} \right] + \sum_{k} \bigl(-\ln p_k(y_k\mid\nu_k)\bigr) + \sum_{m \in \mathrm{MultiPdf}} c_m N_{\mathrm{par},m}(i_m) - Z_0,$$

where:
1. **Shifted extended Poisson term (`src/CachingNLL.cc:704`):**
   $$\mathrm{NLL}_{\mathrm{ext},c} = (\mu_{\mathrm{tot},c} - N_{\mathrm{obs},c}) - N_{\mathrm{obs},c}\bigl(\ln\mu_{\mathrm{tot},c} - \ln N_{\mathrm{obs},c}\bigr) \ge 0.$$
2. **Construction-time constant zero point $C_{0,c}$ (`CachingNLL.cc:380–394`):** Set once at NLL construction to initial `evaluate()` so initial NLL $\approx 0$. Disabled by `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` (required to compare absolute penalized `2*(deltaNLL + nll + nll0)` across separate fixed-index `RooMultiPdf` scans) or cleared via `clearConstantZeroPoint()` (called internally by `GoodnessOfFit --algo saturated` and `ChannelCompatibilityCheck`).
3. **Per-fit `setZeroPoint()` $Z_0$ (`CachingNLL.cc:1150–1180`, `CascadeMinimizer.cc`):** Called before each Minuit run so FCN starts at `0.0`.
   - **Why `FitDiagnostics` reports slightly negative FCN / `nll_min` (e.g., `-2.92406e-05`):** Because `nll_sb_ = nll->getVal() - nll0` and `setZeroPoint()` anchors the starting point at `0.0`, *any* likelihood improvement during minimization produces a negative FCN and negative `nll_min`.
   - **Broken CLI flag `--cminSetZeroPoint 0` (`CascadeMinimizer.cc:737, 782`):** Declared with `default_value(true)` and then assigned `setZeroPoint_ = vm.count("cminSetZeroPoint")`, which is **always `1`**; passing `--cminSetZeroPoint 0` is silently ignored.
   - **`setZeroPoint()` NaN bug (`CachingNLL.cc:1165`):** Uses `if (std::isnormal(pdfval) || pdfval > 0)` instead of `&&`, computing `std::log(pdfval)` → `NaN` when `pdfval < 0`.
4. **Zero-weight bin contract (`ADDNLL_ROOREALSUM_BASICINT=1` & `ADDNLL_ROOREALSUM_KEEPZEROS=1`, both default ON):** Both defines MUST stay `1` for `RooRealSumPdf` (`autoMCStats`) channels so `splitWithWeights()` retains empty bins for `basicIntegrals_` and `CMSHistErrorPropagator::setData()`. Setting either to `0` corrupts `autoMCStats` significances/limits (empirically verified: `2.79783` and `2.7043` vs. exact `2.06548`).
   - **Zero-constraint silent failure (`CachingNLL.cc:963–971, 1124`):** If a workspace has **zero** constrained nuisances (`constraints.getSize() == 0`), `CachingSimNLL::setup_()` releases `factorizedPdf_` to `nullptr`, forcing `includeZeroWeights = false` and silently dropping zero-weight bins even when both defines are `1`!
5. **Sign-inverted `--X-rtd GENTLE_LEE` bug (`CachingNLL.cc:675`):** When a bin has `partialSum_[i] <= 0` and `|weights_[i]| < 1e-2`, `CachingAddNLL::evaluate()` executes `ret -= 25;` (with comment *"negative since we flip 'ret' afterwards"*), never flips `ret`, and actively **rewards** negative bin yields by subtracting 25 from NLL! (`CachingSimNLL.cc:1057` uses the correct `ret += 25;`.)

*Detailed sources:* [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§1.3, §2.2), [audit_report.md](audit_report.md) (§2.2 #26).

---

### 1.4 Complete Auxiliary Constraint PDF & Parameter-Bounds Catalog

#### Textbook / Paper Definition vs. Exact Combine `v11.1.0` (+ `main`) Code Truth
The table below reconciles every datacard systematic and parameter directive against `python/ModelTools.py:216–858, 933–1025`, `python/ShapeTools.py:220–260`, and `src/CMSHistErrorPropagator.cc:359–413`:

| Directive | Exact Datacard Syntax | Yield / Shape Effect $f(\nu)$ | Auxiliary Constraint PDF $p_k(y_k\mid\nu_k)$ (RooFit Class) | Nuisance Init & Default Bounds | Global Obs `<n>_In` Init & Bounds | `optimizeBounds` Attr? |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`lnN`** (sym) | `<n> lnN <κ> ...` | $\kappa^{\nu}$ | $\mathcal{N}(y\mid\nu,1)$ (`SimpleGaussianConstraint` / `RooGaussian`) | $\nu=0,\; [-7, 7]$ | $y=0,\; [-7, 7]$ | **Yes**$^\dagger$ |
| **`lnN`** (asym) | `<n> lnN <κ_-/κ_+> ...` | $\exp(\nu\log\kappa(\nu))$ (`AsymPow` / `ProcessNormalization`, §2.1) | $\mathcal{N}(y\mid\nu,1)$ (`SimpleGaussianConstraint`) | $\nu=0,\; [-7, 7]$ | $y=0,\; [-7, 7]$ | **Yes**$^\dagger$ |
| **`lnU`** | `<n> lnU <κ\|κ_-/κ_+> ...` | Same as `lnN` (scales in $[1/\kappa, \kappa]$ for sym $\kappa$) | $\mathcal{U}(\nu; -1, 1)$ (`RooUniform`) | $\nu=0,\; [-1, 1]$ | **None** | No |
| **`gmN`** | `<n> gmN <N> <α> ...` ($N\in\mathbb{Z}_{\ge 0}$) | Replaces `rate` $N\alpha$ with $\alpha\nu$ (or $(N\alpha)(\nu/N)$ in `selfNormBins`) | $\mathrm{Pois}(y=N\mid\nu)$ (`RooPoisson(..., noRounding=true)`) | **$\nu = N+1$**, $10^{-12}$-tail `[minExp, maxExp]`$^\ddagger$ | $y=N$, $10^{-12}$-tail `[minObs, maxObs]`$^\ddagger$ | **No** |
| **`gmM`** *(undoc)* | `<n> gmM <δ> ...` (uniform $\delta$) | Multiplicative $\nu$ | $\mathrm{Gamma}(\nu;\, \kappa=1/\delta^2,\, \beta=\delta^2)$ (`RooGamma`) | $\nu=1,\; [\max(0.01,1-5\delta),\, 1+5\delta]$ | $y=1/\delta^2,\; [1, 2/\delta^2+4]$ | No |
| **`trG`** *(undoc)* | `<n> trG <v> ...` ($v\in\mathbb{R}$) | Linear $1 + v\nu$ | Truncated $\mathcal{N}(y\mid\nu,1)$ (`RooGaussian`) | $\nu=0$, `[-7,7]` clipped so $1+v\nu \ge 0$ | $y=0$, same clipped range | No |
| **`unif`** *(undoc)* | `<n> unif <a> <b> <v> ...` | Linear $1 + v\nu$ | $\mathcal{U}(\nu; a, b)$ (`RooUniform`) | $\nu=\frac{a+b}{2},\; [a, b]$ | **None** | No |
| **`dFD`** / **`dFD2`** *(undoc)* | `<n> dFD[2] <α> <v> ...` | Linear $1 + v\nu$ | $\propto \big[2(1+e^{\alpha((\nu-y)-1)})(1+e^{-\alpha((\nu-y)+1)})\big]^{-1}$ (`RooGenericPdf`; **`dFD2` drops $y$!**) | $\nu=0$, $[-(1+8/\alpha), +(1+8/\alpha)]$ clipped so $1+v\nu \ge 0$ | $y=0$, same clipped range | No |
| **`shape`** | `<n> shape <ε> ...` | Asym log-normal norm + direct P(6) vertical morph (§2.2) | $\mathcal{N}(y\mid\nu,1)$ (`SimpleGaussianConstraint`) | $\nu=0$, **`[-4, 4]`** | $y=0,\; [-4, 4]$ | **Yes**$^\dagger$ |
| **`shapeN`**, `shape2`, `shapeN2`, `shape?`, `shape*` | `<n> shapeN\|... <ε> ...` | Asym log-normal norm + log/direct vertical morph (§2.2) | $\mathcal{N}(y\mid\nu,1)$ (`SimpleGaussianConstraint`) | $\nu=0$, **`[-7, 7]`** *(even `shape?`!)* | $y=0,\; [-7, 7]$ | **Yes**$^\dagger$ |
| **`shapeU`** | `<n> shapeU <ε> ...` | Same vertical morphing as `shape` | $\mathcal{U}(\nu; -1, 1)$ (`RooUniform`) | $\nu=0,\; [-1, 1]$ | **None** | No |
| **`param`** (sym) | `<n> param <μ> <σ> [[lo,hi]]` | Direct parameter of PDF / formula | $\mathcal{N}(y\mid\nu,\sigma)$ (`SimpleGaussianConstraint`) | $\nu=\mu$, `[lo,hi]` or $[\mu-4\sigma, \mu+4\sigma]$ | $y=\mu$, same range | **No** (`ModelTools.py:799` commented out!) |
| **`param`** (asym) | `<n> param <μ> -<σ_L>/+<σ_R> [[lo,hi]]` | Direct parameter of PDF / formula | Dimidated Gaussian (`RooBifurGauss`, norm $\sqrt{\pi/2}(\sigma_L+\sigma_R)$) | $\nu=\mu$, `[lo,hi]` or $[\mu-4\sigma_L, \mu+4\sigma_R]$ | $y=\mu$, same range | **No** |
| **`constr`** *(undoc in part2)* | `<n> constr <formula> [<deps>] <δ>` | Penalty on formula $g(\vec{\mu},\vec{\nu})$ | $\mathcal{N}(0 \mid g(\vec{\mu},\vec{\nu}), \delta)$ (`RooGaussian`) | No var `<n>` created; not in `nuisances` | `<n>_In[0.]` (**not** in `globalObservables`!) | No |
| **`flatParam`** | `<n> flatParam [v [lo,hi]]` | Direct parameter of PDF / formula | None (or `RooUniform` on `n - n_In` under `--X-assign-flatParam-prior`) | Workspace var (`flatParam` attr) | None (or `<n>_In` with prior flag) | No |
| **`rateParam`** / **`extArg`** | `rateParam <ch> <p> <v\|expr\|ws>` / `extArg <v> [[lo,hi]\|[const]]` | Direct multiplier or `RooFormulaVar` / formula argument | None (unless paired with `param`) | `v`, `[lo,hi]` or unbounded (`[const]` fixed) | None | No |
| **`autoMCStats`** (Gauss / Pois) | `<ch> autoMCStats <T> [sig=0] [mode=1]` | Merged/per-proc additive Gauss or per-proc mult. Pois (§2.4) | `SimpleGaussianConstraint` (`bintype` 1, 3) or `RooPoisson(..., 1)` (`bintype` 2) | Gauss: `0, [-7, 7]`; Pois: **$n_p$**, 7$\sigma$ Garwood $\chi^2$ | Gauss: `0, [-7, 7]`; Pois: $n_p$, $\Phi_c(7)$-tail | **Yes** (Gauss only) / **No** (Pois) |

$^\dagger$ Disabled if `--X-no-optimize-bound-nusances` (note baked-in typo `nusances`!) or `--X-nuisance-function` is used.  
$^\ddagger$ `gmN` bounds (`ModelTools.py:494–514`): `minExp` starts at $N+1$ (or $0$ if $N=0$) multiplying by $0.8$, and `maxExp` multiplies by $1.2$, while $\mathrm{Pois}(N\mid\theta) > 10^{-12}$. `minObs` starts at $N$ decrementing by $\sqrt{N}$ ($N>10$) or $1$ (note: **`minObs` can go negative for $N>10$!**), and `maxObs` starts at $N+2$ incrementing by $\sqrt{N}$ ($N>10$) or $2$, while $\mathrm{Pois}(\mathrm{obs}\mid N+1) > 10^{-12}$.

#### Critical Combine `v11.1.0` (+ `main`) Constraint & Bounds Caveats
1. **Method-dependent `optimizeBounds` stripping (`src/FitterAlgoBase.cc:700–722`, `OPTIMIZE_BOUNDS=1` default):**
   - **Stripped to $(-\infty, +\infty)$** during fits in the **3 `FitterAlgoBase` subclasses**: `FitDiagnostics`, `MultiDimFit` (except non-POI `-P` scan targets, whose bounds are restored in `MultiDimFit::initOnce`), and `ChannelCompatibilityCheck`.
   - **Retained** (`[-7, 7]` / `[-4, 4]`) in all **9 direct `LimitAlgo` subclasses** (`AsymptoticLimits`, `Significance`, `HybridNew`, `GoodnessOfFit`, `FeldmanCousins`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`, `GenerateOnly`) AND in `AsimovUtils`/`Combine.cc` toy/Asimov pre-fits! Thus a nuisance pulled beyond $4\sigma$ (`shape`) or $7\sigma$ (`lnN`, `shapeN`, `autoMCStats`) produces **different likelihood minima** across methods (empirically verified: significance `15.21` bounded vs. `14.90` free).
   - Passing `--X-rtd UNBOUND_GAUSSIANS=1` strips bounds from *any* `RooGaussian`/`SimpleGaussianConstraint` nuisance inside `FitterAlgoBase`, and `restoreBounds()` **never restores them**.
2. **`gmN` pre-fit shift & global-observable clipping:** Because `gmN` initializes $\nu = N+1$ (`ModelTools.py:513`), the pre-fit expected yield at initial workspace values is $(N+1)\alpha$, **not** the datacard `rate` $N\alpha$. Moreover, during post-fit Asimov generation (`asimovDatasetWithFit`), setting $y_k = \hat{\hat{\nu}}_k$ silently **clamps** $y_k$ to `[minObs, maxObs]` (e.g., for `gmN 2`, `maxObs = 24`; if $\hat{\hat{\nu}} = 38$, $y_k$ clips to `24`, yielding an Asimov dataset whose own MLE is **not** at $r = 0$!).
3. **`SimplePoissonConstraint` sign bug (`interface/SimplePoissonConstraint.h:35`):** For $n \ge 10^6$, `getLogValFast()` switches to a Gaussian approximation and computes **`+log(lambda)/2 - (n - lambda)^2 / (2*lambda)`** (positive instead of negative $\frac{1}{2}\ln\lambda$), biasing high-count floating Poisson means upward; also caches `logGamma_` once at construction (stale if global obs changes).
4. **`--X-rtd SIMNLL_FASTGAUSS=1` silent constraint deletion (`src/CachingNLL.cc:906–930`):** Handles only `RooGaussian` and `RooPoisson` with **no `else` branch**, silently deleting all `RooBifurGauss`, `RooGamma`, `RooUniform`, and `RooLognormal` constraints from the NLL.
5. **`RooBifurGauss` toy global-observable inversion (`python/ModelTools.py:688–702`):** The kernel is $\exp(-(n - n_{\mathrm{In}})^2/(2\sigma_L^2))$ for $n < n_{\mathrm{In}}$ and $\sigma_R$ for $n \ge n_{\mathrm{In}}$. When sampling frequentist global-observable toys $n_{\mathrm{In}}$ at fixed $n = n_0$, $n_0 < n_{\mathrm{In}} \iff n_{\mathrm{In}} > n_0$, **swapping $\sigma_L \leftrightarrow \sigma_R$** on $n_{\mathrm{In}}$.
6. **Flat-constraint pre-fit crash (`v11.1.0` Issue #600, fixed on `main` commits `1b40285`, `6983f28`):** In `v11.1.0`, `FitDiagnostics` fitted the full `nuisancePdf` including `RooUniform` (`lnU`/`shapeU`/`unif`) terms, making Hesse singular and zeroing *all* pre-fit nuisance uncertainties. On `main`, `RooUniform` terms are stripped from `prefitConstraints`, unconstrained nuisances are frozen during the pre-fit fit (`err = 0`), and `Combine::nllBackend()` is forced to `"combine"`.
7. **Parameter creation precedence (`python/ModelTools.py:165–197`):** Variables are instantiated in strict order: `POI` → `doNuisances()` → `doExtArgs()` → `doRateParams()` (workspace → numeric → formula). First creator wins; reusing a name across types silently attaches the existing variable (e.g., a `rateParam` named `r` makes signal strength `r` scale that background too!).
8. **`arXiv:2404.06614v2` Errata:** Eq. (20) omits the factor of $\frac{1}{2}$ in both Gaussian exponents; Table 0.4.1 erroneously lists `lnU` with $p(y;\nu) = \mathcal{U}(y, 1/\kappa, \kappa)$ and default $\nu = y = \frac{1}{2}(\kappa + 1/\kappa)$ (code truth: $\nu \in [-1, 1]$, default $0$, no global observable $y$).

*Detailed sources:* [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md) (§2.2, §3.2), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.6, §3.1), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§2.2, §3.3), [audit_report.md](audit_report.md) (§2.1 IR-14, IR-15).

---

## 2. Exact Interpolation, Morphing & MC-Statistics Mathematics

### 2.1 Process Normalization & Asymmetric Log-Normal (`AsymPow` / `logKappaForX`)

#### Textbook / Paper Definition
The overall normalization multiplier $N_{cp}$ of process $p$ in channel $c$ is (`arXiv:2404.06614v2` Table 0.4.1; `interface/CombineMathFuncs.h:100–152`):

$$N_{cp}(\vec{\nu}) = N_{cp,0} \cdot \exp\!\left(\sum_{i \in \mathrm{sym}} \nu_i \ln\kappa_i + \sum_{j \in \mathrm{asym}} \nu_j \, \ell(\nu_j;\, \kappa_{j,\mathrm{lo}},\, \kappa_{j,\mathrm{hi}})\right) \cdot \prod_{m \in \mathrm{other}} F_m(\vec{\mu}, \vec{\nu}),$$

where $F_m$ collects physics-model scalings $M_{cp}(\vec{\mu})$, `rateParam` scalars/formulas, `gmN`/`gmM` parameters, linear factors $1 + v\nu$ (`trG`/`unif`/`dFD`), shape-normalization `AsymPow` objects, and workspace `<pdf>_norm` factors.

For an asymmetric log-normal ($\kappa_{\mathrm{lo}} / \kappa_{\mathrm{hi}}$, both $> 0$, representing yield multipliers at $\nu = -1$ and $\nu = +1$ respectively), define $L_{\mathrm{hi}} = \ln\kappa_{\mathrm{hi}}$ and $L_{\mathrm{lo}} = -\ln\kappa_{\mathrm{lo}}$ (note the minus sign so that at $\nu = -1$, $\nu L_{\mathrm{lo}} = +\ln\kappa_{\mathrm{lo}} \implies f(-1) = \kappa_{\mathrm{lo}}$):

$$f(\nu;\, \kappa_{\mathrm{lo}},\, \kappa_{\mathrm{hi}}) = \exp\!\big(\nu \, \ell(\nu;\, \kappa_{\mathrm{lo}},\, \kappa_{\mathrm{hi}})\big),$$

$$\ell(\nu;\, \kappa_{\mathrm{lo}},\, \kappa_{\mathrm{hi}}) = \begin{cases} \ln\kappa_{\mathrm{hi}}, & \nu \ge +\tfrac{1}{2}, \\[6pt] -\ln\kappa_{\mathrm{lo}}, & \nu \le -\tfrac{1}{2}, \\[6pt] \dfrac{1}{2}\ln\!\left(\dfrac{\kappa_{\mathrm{hi}}}{\kappa_{\mathrm{lo}}}\right) + \dfrac{1}{2}\ln(\kappa_{\mathrm{hi}}\kappa_{\mathrm{lo}})\, h(2\nu), & |\nu| < \tfrac{1}{2}, \end{cases}$$

with the odd quintic $C^2$ smoothstep polynomial:

$$h(u) = \frac{1}{8}\,u\bigl(3u^4 - 10u^2 + 15\bigr), \qquad h(2\nu) = \frac{1}{16}\bigl(48\nu^5 - 40\nu^3 + 15\nu\bigr).$$

**Exact analytical properties:**
- $h(\pm 1) = \pm 1$, $h'(\pm 1) = 0$, $h''(\pm 1) = 0 \implies \nu\,\ell(\nu)$ is a degree-6 polynomial on $|\nu| < \frac{1}{2}$ that is **$C^2$-continuous everywhere on $\mathbb{R}$** (with a third-derivative jump at $|\nu| = \frac{1}{2}$).
- Exact anchor points: $f(0) = 1$, $f(+1) = \kappa_{\mathrm{hi}}$, $f(-1) = \kappa_{\mathrm{lo}}$.
- Symmetric reduction: if $\kappa_{\mathrm{lo}} = 1/\kappa_{\mathrm{hi}}$, then $\ln(\kappa_{\mathrm{hi}}\kappa_{\mathrm{lo}}) = 0$ and $\ell(\nu) \equiv \ln\kappa_{\mathrm{hi}}$, recovering $f(\nu) = \kappa_{\mathrm{hi}}^\nu$ identically.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **Unchanged formula across `v10.3.1` → `v11.1.0` → `main`:** Both `AsymPow` (`src/AsymPow.cc`) and `ProcessNormalization` (`src/ProcessNormalization.cc`) call `RooFit::Detail::MathFuncs::logKappaForX()` (`interface/CombineMathFuncs.h:100–131`). (Ignore the code comment at L109 wrongly calling $h(u)$ a "3th order polynomial", and ignore the three algebraic typos in `docs/what_combine_does/CombineLikelihoodEqns.png`!)
2. **Silent symmetric collapse (`src/ProcessNormalization.cc:42–49`):** `ProcessNormalization::addAsymmLogNormal()` collapses to symmetric `addLogNormal(kappaHi, theta)` whenever $|\kappa_{\mathrm{lo}}\kappa_{\mathrm{hi}} - 1| < 10^{-5}$. Standalone `AsymPow` does **not** collapse.
3. **6-decimal truncation & `1e-3` drop on shape normalizations (`python/ShapeTools.py:1160–1189`):** In `getExtraNorm()`, if **both** $|\kappa_{\mathrm{up}} - 1| < 10^{-3}$ and $|\kappa_{\mathrm{down}} - 1| < 10^{-3}$, the shape normalization `AsymPow` is **silently dropped**. Otherwise, unless `--X-pack-asympows` is passed to `text2workspace.py`, kappas are formatted through `"%f"` (truncated to 6 decimal places!) into `RooConstVar`s.
4. **Scaled shape exponentiation mismatch (`ShapeTools.py:1164` vs. `926–932`):** For a shape datacard cell with scale $\varepsilon \neq 1$, `getExtraNorm()` raises $\kappa^{\pm} \mapsto (\kappa^{\pm})^\varepsilon$ inside `AsymPow` (keeping the smoothstep transition at $|\nu| = 0.5$), whereas vertical shape morphing scales the nuisance itself ($\nu' = \varepsilon\nu$), putting its transition at $|\varepsilon\nu| = q$.
5. **Same-sided asymmetric `lnN` non-convexity:** Datacards with both $\kappa_{\mathrm{lo}}, \kappa_{\mathrm{hi}} > 1$ or both $< 1$ are accepted without warning; $\nu\,\ell(\nu)$ becomes non-monotonic near $\nu = 0$, creating local extrema and multimodal likelihoods.
6. **Programmatic duplicate-push bug (`src/ProcessNormalization.cc:55–65`):** `fillAsymmKappaVecs()` appends without calling `clear()`, corrupting cached vectors if `addAsymmLogNormal()` is called after `evaluate()`/`doEval()`.

*Detailed sources:* [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.3, §4.1), [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md) (§2.2.1), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.1).

---

### 2.2 Vertical Template Morphing (`shape`, `shapeN`, `shape2`, `shapeN2`, `shapeU`, `shape?`)

#### Textbook / Paper Definition
For each `(channel, process)` and shape systematic $s$ with nominal histogram $h_{0,b}$, variation templates $h_{s,b}^{\pm}$, and datacard scale factor $\varepsilon_s$ (default $1$), Combine **factorizes** total normalization from shape (`arXiv:2404.06614v2` Eqs. 12–15; `docs/what_combine_does/model_and_likelihood.md` L216–258):
1. Overall normalization ratios $\kappa_s^{\pm} = \sum_b h_{s,b}^{\pm} / \sum_b h_{0,b}$ are factored into $N_{cp}$ via `AsymPow` (§2.1), except under `autoMCStats` `hist-mode = 2`.
2. Templates are rescaled to equal integral (unit fractions $f_{0,b}, f_{s,b}^{\pm}$ in `FastVerticalInterpHistPdf2`, or nominal integral in `CMSHistFunc` with `hist-mode = 1`).
3. With effective coordinate $x_s = \varepsilon_s \nu_s$, smoothing half-width $q$ (`smoothRegion`), and $C^2$ smoothstep:

$$S(x; q) = \begin{cases} +1, & x \ge +q, \\ -1, & x \le -q, \\ \dfrac{1}{8}\left(\dfrac{x}{q}\right)\!\left[3\left(\dfrac{x}{q}\right)^4 - 10\left(\dfrac{x}{q}\right)^2 + 15\right], & |x| < q, \end{cases}$$

vertical morphing computes either:
- **Direct / Additive (`QuadLinear`: `shape`, `shapeU`, `shape2`):** Letting $\Delta_{s,b}^{\pm} = h_{s,b}^{\pm} - h_{0,b}$, $\mathrm{diff}_{s,b} = \Delta_{s,b}^+ - \Delta_{s,b}^- = h_{s,b}^+ - h_{s,b}^-$, and $\mathrm{sum}_{s,b} = \Delta_{s,b}^+ + \Delta_{s,b}^- = h_{s,b}^+ + h_{s,b}^- - 2h_{0,b}$:
  $$h_b(\vec{x}) = h_{0,b} + \sum_{s} \frac{x_s}{2}\Bigl[\mathrm{diff}_{s,b} + S(x_s; q)\,\mathrm{sum}_{s,b}\Bigr],$$
  which expands to a degree-6 polynomial for $|x_s| < q$ and exact linear extrapolation $h_{0,b} + |x_s|\Delta_{s,b}^{\pm}$ for $|x_s| \ge q$ (upgrading Conway 2011's $C^1$ quadratic to $C^2$ continuity at $|x_s| = q$).
- **Logarithmic / Multiplicative (`LogQuadLinear`: `shapeN`, `shapeN2`):** Letting $\delta_{s,b}^{\pm} = \ln(h_{s,b}^{\pm} / h_{0,b})$, $\mathrm{diff}_{s,b}^{(\ln)} = \delta_{s,b}^+ - \delta_{s,b}^-$, and $\mathrm{sum}_{s,b}^{(\ln)} = \delta_{s,b}^+ + \delta_{s,b}^-$:
  $$h_b(\vec{x}) = \exp\!\left(\ln h_{0,b} + \sum_{s} \frac{x_s}{2}\Bigl[\mathrm{diff}_{s,b}^{(\ln)} + S(x_s; q)\,\mathrm{sum}_{s,b}^{(\ln)}\Bigr]\right).$$

**Physical breakdown — Horizontal shift ("Batman") artifact:** Vertical morphing interpolates bin heights in place. If a systematic shifts a narrow peak horizontally by more than $\sim 1$ bin width, vertical morphing at $|\nu| \approx 0.5$ produces an unphysical **bimodal (double-peaked)** template instead of a shifted peak; horizontal morphing (§2.3) or parametric PDFs are required instead.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **Verified global $q = \min(1, \min_s \varepsilon_s)$ cross-talk (`python/ShapeTools.py:915–935`):** Because each morphing object stores only a single scalar `smoothRegion`, putting scale `0.5` on **one** shape systematic shrinks the polynomial transition window from $[-1, 1]$ to $[-0.5, 0.5]$ for **every** `1.0`-scaled shape systematic on that same `(channel, process)`!
2. **Class dispatch & non-differentiable `VerticalInterpPdf` trap (`ShapeTools.py:852–1094`, `interface/CombineMathFuncs.h:154–307`):**
   - `TH1` + `autoMCStats` → `CMSHistFunc` (`QuadLinear` / `LogQuadLinear`).
   - `TH1`/`RooDataHist`/`RooHistPdf` + `--use-HistPdf=never` (default) → `FastVerticalInterpHistPdf2` (1D) / `FastVerticalInterpHistPdf2D2` (2D) ($C^2$ P(6); 3D raises `ValueError`).
   - **Parametric `RooAbsPdf` OR `--use-HistPdf=always` (`shape`/`shapeN`) → `VerticalInterpPdf`:** `ShapeTools.py:936` passes `quadraticAlgo = 0`, which is **NOT $C^2$**—it is a piecewise quadratic with a **$C^0$ slope kink** at $|x_s| = q$:
     $$\Delta_s(x_s) = \frac{x_s(q + x_s)}{2q}\,f_s^+ - \frac{x_s(q - x_s)}{2q}\,f_s^- - \frac{x_s^2}{q}\,f_0 \quad (|x_s| < q),$$
     and for `shapeN` (`quadraticAlgo = -1`), uses **unsmoothed** $f_0 \prod_s \kappa_s^{|x_s|}$ ($\kappa_s = f_s^+/f_0$ for $x_s > 0$, $f_0/f_s^-$ for $x_s \le 0$), which has a discontinuous first derivative at $x_s = 0$ and no zero-denominator protection! (`VerticalInterpPdf.cc` also has a double-increment loop bug in `checkObservables()` and ignores `code` in `analyticalIntegralWN()`.)
3. **`CropUnderflows(1e-9)` & renormalization divergence across classes:**

| Property | `FastVerticalInterpHistPdf2` | `CMSHistFunc` / `CMSHistSum` | `VerticalInterpHistPdf` |
| :--- | :--- | :--- | :--- |
| **`shape` (`QuadLinear`) floor** | `CropUnderflows(1e-9)` on active bins | `CropUnderflows(1e-9)` | `val <= 0 ? 1e-9 : val` |
| **Renormalized after `shape` crop?** | **Yes** (`_cache.Normalize()`) | **No!** Cropped bins inflate integral | **Yes** (`Scale(1/norm)`) |
| **`shapeN` (`LogQuadLinear`) floor & scaling** | `Exp()` only (**no `CropUnderflows`**), then `_cache.Normalize()` | `Exp()` → `Scale(I_0 / I)` (unweighted bin sum!) → **`CropUnderflows(1e-9)`** | `1e-9` floor, then `Scale(1/norm)` |
| **Inactive padding bins** | Floored to $10^{-9}\times\text{rate}$ by `setActiveBins` | Exact `0` | N/A |

4. **`shapeN` zero-bin trap (`src/FastTemplate_Old.cc:306–310, 355`):** Bins with $h_{0,b} \le 0$ get $\ell_{0,b} = -999$ and $\delta_{s,b}^{\pm} = 0$, pinning $h_b = e^{-999} = 0$ forever. Bins with $h_{0,b} > 0$ and $h_{s,b}^+ = 0$ get $\delta_{s,b}^+ = 0$, **silently disabling** the upward variation in that bin instead of pulling it toward zero!
5. **`hist-mode` traps (`ShapeTools.py:969–980, 1103–1106`, `DatacardParser.py:612–615`):** Default is `hist-mode = 1` (norm factored via `AsymPow`). `hist-mode = 2` skips `getExtraNorm()` and morphs unnormalized Up/Down templates directly inside `CMSHistFunc` (linear extrapolation in $\nu$ rather than exponential!). Passing `hist-mode = 0` (falsely advertised in `DatacardParser.py:612`'s error string!) **silently corrupts morphing** by leaving variation storage empty so $h_b(x) = h_{0,b}(1+x)$ for $x \ge 1$.
6. **`--X-rtd FAST_VERTICAL_MORPH` & `CMSInterferenceFunc` (IR-01 adjudicated in [audit_report.md](audit_report.md)):**
   - Enables incremental `DiffMeld` updates over only changed nuisances (`CMSHistFunc`/`CMSHistSum`). Contrary to an earlier claim in `audits/02`, `CMSHistFunc.cc:138–142, 326–329` **does** check `external_morph_->hasChanged()` and resets `fast_vertical_ = false` whenever an interference parameter changes.
   - **Confirmed live bugs:** (a) `CMSHistSum::injectExternalMorph` (`src/CMSHistSum.cc:772`) indexes `external_morphs_[idx]` using the *process* index rather than vector position (OOB memory corruption); (b) `CMSHistFunc.cc:612` and `CMSHistSum.cc:366` apply `CropUnderflows(1e-9)` **per process before summing**, so `InterferenceModel` ($w_b = \vec{c}^T M_b \vec{c}$) is valid only for a positive-total combined process, never a standalone negative interference template; (c) `FastTemplate::GetMax*` (`interface/FastTemplate.hpp:160, 234, 251`) calls `*std::max(begin, end)` instead of `std::max_element` (one-past-the-end UB!).
7. **`v11.1.0` → `main` & Codegen bugs:**
   - Commits `960061b`/`8c96306` on `main` fix a silent `v11.1.0` bug where copying a workspace broke `FastVerticalInterpHistPdf*` morphing sentries (`redirectServersHook`). Commit `ea37fee` adds `RooFit::Scaling(false)` to `createHistogram()`.
   - **Broken 2D codegen (`src/CombineCodegenImpl.cxx:144`, `interface/CombineMathFuncs.h:77–78`, unfixed on `main`):** `FastVerticalInterpHistPdf2D2` codegen emits `int numBins = numBinsY * numBinsY;` instead of `numBinsX * numBinsY` and strides morphs by `iCoef * nBinsY` instead of `iCoef * nBins` (corrupting non-square 2D templates or $>1$ morph under `--nllbackend codegen`).
8. **Three doc errors in `docs/part2/settinguptheanalysis.md:133–138`:** Omits baseline $+f(0)$, writes impossible $|\nu| < -1$ with wrong sign $+\delta^-$ instead of $-\delta^-$, and claims truncation at `0` instead of `1e-9`.

*Detailed sources:* [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md) (§2.3.1), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.2), [audit_report.md](audit_report.md) (§2.1 IR-01, §2.3 Bugs #1–2).

---

### 2.3 Horizontal Morphing (`CMSHistFunc`, `RooMorphingPdf`) & `RooSplineND`

#### Textbook / Paper Definition
1. **CDF-Quantile Horizontal Morphing (Alex Read, NIM A 425 (1999) 357; `th1fmorph`):** Given normalized CDFs $F_1(x), F_2(x)$ at parameter values $m_1 < m_2$ and target $m \in [m_1, m_2]$ with weight $w_2 = (m - m_1)/(m_2 - m_1)$, $w_1 = 1 - w_2$, invert both CDFs to quantile functions $x_1(y), x_2(y)$, interpolate horizontally $x_{\mathrm{interp}}(y) = w_1 x_1(y) + w_2 x_2(y)$, differentiate onto bin edges, and scale to linearly interpolated total yield $Y(m) = w_1 Y_1 + w_2 Y_2$.
2. **Moment Morphing (`RooMomentMorph`, Baak et al.):** Computes mean $\mu_i$ and width $\sigma_i$ of each template, solves Vandermonde weights across $\{m_i\}$, shifts and rescales each template via $x \mapsto \frac{\sigma_i}{\sigma_{\mathrm{interp}}}(x - \mu_{\mathrm{interp}}) + \mu_i$, and sums weighted templates.
3. **Multidimensional Gaussian RBF Spline (`RooSplineND`):** Given $M$ nodes $\{(\vec{x}_i, f_i)\}_{i=1}^M \subset \mathbb{R}^N$, builds:
   $$f(\vec{x}) = \sum_{i=1}^{M} w_i \exp\!\left(-\frac{d^2(\vec{x}, \vec{x}_i)}{\varepsilon^2}\right), \qquad \Phi\vec{w} = \vec{f}, \quad \Phi_{ji} = \exp\!\left(-\frac{d^2(\vec{x}_j, \vec{x}_i)}{\varepsilon^2}\right),$$
   with $d^2(\vec{x}, \vec{y}) = \sum_{k=1}^N (x_k - y_k)^2$ (`rescale = false`), or with coordinate normalization (`rescale = true`):
   $$d^2(\vec{x}, \vec{y}) = \sum_{k=1}^{N} M^{2/N}\left(\frac{x_k - y_k}{\max_i x_{i,k} - \min_i x_{i,k}}\right)^2.$$

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **`CMSHistFunc` horizontal modes (`src/CMSHistFunc.cc:155–186, 282–519, 658–1170`):** Supports at most **one** horizontal parameter (`hmorphs_.getSize() <= 1`), evaluated **before** vertical morphing (`step1` → `step2`). `CMSHistSum` rejects horizontal morphing outright (`CMSHistSum.cc:62–64`).
   - `HorizontalType::Closest`: snaps to nearest grid point.
   - `HorizontalType::Integral` (default): cached `th1fmorph` CDF-quantile interpolation, clamped at $[m_{\min}, m_{\max}]$, followed by `CropUnderflows(1e-9)`.
   - **`HorizontalType::Moment` variance-vs-sigma divergence (`CMSHistFunc.cc:370, 667–680`):** `c.sigma` stores the **variance** $\langle x^2 \rangle - \langle x \rangle^2$ rather than standard deviation $\sigma$, so `slope = sigmas[hi] / C` scales coordinates by the ratio of *variances* rather than widths—diverging from upstream `RooMomentMorph`!
2. **`RooMorphingPdf` (`src/RooMorphingPdf.cc`):** Legacy uncached `th1fmorph` over a list of `FastVerticalInterpHistPdf2` objects, followed by `CropUnderflows(1e-9)` and `Normalize()`.
3. **`RooSplineND` critical bugs & doc typo (`src/RooSplineND.cc:24, 31–36, 61, 221–265`, IR-16):**
   - **Heap buffer overflow (`L24`):** `float *b_map = new float(ndim_);` allocates a **single `float`** instead of `new float[ndim_]`, corrupting heap memory whenever $N \ge 2$!
   - **Doc erratum (`docs/part3/nonstandard.md:605`):** Writes $M^{1/N}$ instead of the code's $M^{2/N}$ (`axis_pts_ = M^(1/N)` is applied before squaring so $\varepsilon$ is in units of average grid spacing).
   - **Branch type & initialization traps:** Silently binds `float*` (`Double_t` `/D` TTree branches corrupt data), initializes min/max bounds to hardcoded `(1e6, -1e6)` instead of $\pm\infty$, leaves `w_rms` uninitialized, and decays exponentially to `0` outside the sample convex hull.

*Detailed sources:* [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.3.1, §4.3), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.3), [audit_report.md](audit_report.md) (§2.1 IR-16, §2.3 Bug #6).

---

### 2.4 Finite MC Statistics (`autoMCStats`: Barlow–Beeston & Barlow–Beeston-Lite)

#### Textbook / Paper Definition
- **Full Barlow–Beeston (Barlow & Beeston, CPC 77 (1993) 219):** Introduces one Poisson/Gamma true-mean nuisance parameter per bin $b$ and per MC process $p$. As demonstrated by Conway (`arXiv:1103.0354` Sec. 5), solving per-process optimality conditions iteratively inside Minuit causes finite-tolerance step discontinuities in $-\ln\mathcal{L}$ that corrupt MIGRAD's finite-difference gradients and Hessians.
- **Barlow–Beeston-Lite (Conway 2011, `arXiv:1103.0354` Eqs. 10–11):** Collapses all MC sources in bin $b$ into a single Gaussian scaling factor $\beta_b \sim \mathcal{N}(1, \sigma_{\beta_b}^2)$ with expected yield $\beta_b \mu_b$. Setting $\partial(-\ln\mathcal{L})/\partial\beta_b = 0$ yields the exact closed-form quadratic:
  $$\beta_b^2 + (\mu_b \sigma_{\beta_b}^2 - 1)\beta_b - n_b \sigma_{\beta_b}^2 = 0 \implies \hat{\beta}_b = \frac{1 - \mu_b \sigma_{\beta_b}^2 + \sqrt{(1 - \mu_b \sigma_{\beta_b}^2)^2 + 4 n_b \sigma_{\beta_b}^2}}{2},$$
  smooth to IEEE-754 machine precision and eliminating $N_{\mathrm{bins}}$ parameters from the optimizer.

#### Exact Combine `v11.1.0` (+ `main`) Implementation (`CMSHistErrorPropagator`, `CMSHistSum`)
Syntax: `<channel_or_glob> autoMCStats <threshold> [include-signal=0] [hist-mode=1]` (`python/DatacardParser.py:610–626`; `threshold < 0` builds the `CMSHistErrorPropagator`/`CMSHistSum` graph without creating bin NPs).

##### 1. Exact Per-Bin Parameter Assignment (`CMSHistErrorPropagator.cc:264–431`, `CMSHistSum.cc:487–655`)
Let $v_{ij}, e_{ij}$ be process $i$'s nominal bin density and bin error density (`TH1::GetBinError / width`), and $c_i$ its initial normalization multiplier. Compute subset sums over processes not tagged `skipForErrorSum` (background-only when `include-signal = 0`, all processes when `include-signal = 1`):

$$n_{\mathrm{sub},j} = \sum_{i \notin \mathrm{skip}} c_i v_{ij}, \qquad e_{\mathrm{sub},j} = \sqrt{\sum_{i \notin \mathrm{skip}} (c_i e_{ij})^2}, \qquad n_{\mathrm{sub},j}^{\mathrm{eff}} = \left\lfloor \frac{1}{2} + \frac{n_{\mathrm{sub},j}^2}{e_{\mathrm{sub},j}^2} \right\rfloor.$$

- **Step 0 (`e_sub <= 0`):** Skip bin $j$ completely (`bintypes_[j] = {0}` — no MC-stat NP created, **even if signal has $e_{ij} > 0$ when `include-signal = 0`**, contradicting `bin-wise-stats.md:18`!).
- **Branch A — Merged BB-Lite Gaussian (`n_sub_eff > threshold` and `e_tot > 0`, `bintypes_[j][0] = 1`):**
  Creates one unit-Gaussian NP $\beta_j \equiv \texttt{prop\_bin<ch>\_bin<j>} \in [-7, 7]$ (0-indexed bin $j$!, `optimizeBounds` tagged, global obs $g_j = 0$). Total bin density is:
  $$\mu_j(\vec{\mu}, \vec{\nu}, \beta_j) = \max\!\Bigl(10^{-9},\; n_{\mathrm{tot},j}(\vec{\mu}, \vec{\nu}) + \beta_j \, e_{\mathrm{tot},j}(\vec{\mu}, \vec{\nu})\Bigr), \qquad e_{\mathrm{tot},j}(\vec{\mu}, \vec{\nu}) = \sqrt{\sum_{\text{all } i} \bigl(c_i(\vec{\mu}, \vec{\nu})\, e_{ij,0}\bigr)^2}.$$
  *(Crucial: **all** processes—including signal—enter $e_{\mathrm{tot},j}$ regardless of `include-signal`; $e_{ij,0}$ scales dynamically with normalizations $c_i(\vec{\mu}, \vec{\nu})$, including `r`/`lnN`/`rateParam`, but does **not** morph under `shape` systematics!)*
- **Branch B — Per-Process Parameters (`n_sub_eff <= threshold`, strict `<=`):**
  Loops over **every** process $i$ (signal and background) using raw unscaled template $v_p = v_{ij}, e_p = e_{ij}$:
  - $e_p \le 0$ or $v_p < 0$: skip (`bintype = 4`).
  - $v_p > 0, e_p > 0$, and $v_p \ge 0.999\,e_p$: compute $n_p^{\mathrm{eff}} = \lfloor 0.5 + (v_p/e_p)^2 \rfloor \ge 1$.
    - **Sub-branch B1 ($n_p^{\mathrm{eff}} \le \text{threshold}$, `bintype = 2` — Per-process Poisson):** Creates $\nu_{ij} \equiv \texttt{prop\_bin<ch>\_bin<j>\_<proc>}$ initialized at **$n_p^{\mathrm{eff}}$** (NOT $n_p^{\mathrm{eff}} + 1$ as in `gmN`!) with $\pm 7\sigma$ Garwood $\chi^2$-quantile bounds:
      $$u_{\min} = \frac{1}{2} F^{-1}_{\chi^2}\!\bigl(\Phi(-7);\, 2 n_p^{\mathrm{eff}}\bigr), \qquad u_{\max} = \frac{1}{2} F^{-1}_{\chi^2}\!\bigl(1 - \Phi(-7);\, 2 n_p^{\mathrm{eff}} + 2\bigr),$$
      constrained by `RooPoisson`($\tilde{u}_{ij} = n_p^{\mathrm{eff}} \mid \nu_{ij}$, `noRounding=true`), shifting process $i$ multiplicatively by $\Delta\mu_{ij} = (\nu_{ij}/n_p^{\mathrm{eff}} - 1)\,c_i v_{ij}(\vec{\nu}_S)$.
    - **Sub-branch B2 ($n_p^{\mathrm{eff}} > \text{threshold}$, `bintype = 3` — Per-process Additive Gaussian):** Creates $z_{ij} \in [-7, 7]$ ($\mathcal{N}(0,1)$, `optimizeBounds`), shifting bin $j$ additively by $\Delta\mu_{ij} = c_i z_{ij} e_{ij,0}$.
  - **$v_p \ge 0$ and $e_p > v_p$ (including $v_p = 0, e_p > 0$!):** Falls back to **Per-process Additive Gaussian (`bintype = 3`)** (contradicting `bin-wise-stats.md:28`, which falsely states $n_i = 0$ is skipped!).

##### 2. Exact Closed-Form Analytic Barlow–Beeston Profiling (`CMSHistErrorPropagator.cc:192–261`)
Enabled by default (**note:** `--X-rtd MINIMIZER_analytic` is a **phantom flag** absent from C++; disable via `--X-rtd MINIMIZER_no_analytic`) **exclusively for `bintype == 1`** (merged Gaussian) bins that are not frozen. Per-process Poisson (`2`) and Gaussian (`3`) parameters are always optimized numerically by Minuit.

For bin $j$ with observed count $d_j$, total expected yield $N_j = n_{\mathrm{tot},j}\Delta x_j$, total error $E_j = e_{\mathrm{tot},j}\Delta x_j$, and global observable $g_j = \tilde{\beta}_j$, minimizing:

$$-\ln\mathcal{L}_j(\beta_j) = (N_j + E_j \beta_j) - d_j \ln(N_j + E_j \beta_j) + \frac{1}{2}(\beta_j - g_j)^2$$

gives the quadratic $\beta_j^2 + b_j \beta_j + c_j = 0$ with guaranteed non-negative discriminant $\Delta_j = b_j^2 - 4c_j = (E_j - N_j/E_j - g_j)^2 + 4d_j \ge 0$:

$$b_j = E_j + \frac{N_j}{E_j} - g_j, \qquad c_j = N_j - d_j - \frac{N_j}{E_j}\, g_j,$$

solved via the cancellation-safe Citardauq formula selecting the physical root ($N_j + E_j\hat{\beta}_j \ge 0$):

$$t_j = -\frac{1}{2}\left(b_j + \operatorname{copysign}(1.0,\, b_j)\sqrt{b_j^2 - 4c_j}\right), \qquad \hat{\beta}_j = \max\!\left(t_j,\; \frac{c_j}{t_j}\right),$$

and assigned via `vbinpars_[j][0]->setVal(hat_beta_j)` (which **clamps** $\hat{\beta}_j$ to `[-7, 7]` in `Significance`/`AsymptoticLimits`/`GoodnessOfFit`, and leaves it unclamped in `FitDiagnostics`/`MultiDimFit`!).

##### 3. Post-Fit Shift Redistribution (`CMSHistFuncWrapper` & `main`'s `CMSHistSumWrapper`)
To attribute a merged BB-lite shift $\beta_j e_{\mathrm{tot},j}$ back to individual processes in `FitDiagnostics --saveShapes` (`CMSHistErrorPropagator.cc:131–136, 166–168`):

$$\Delta v_{ij} = \beta_j \cdot \frac{c_i\, e_{ij}^2}{e_{\mathrm{tot},j}}, \qquad \text{satisfying } \sum_{i} c_i\,\Delta v_{ij} = \beta_j\, e_{\mathrm{tot},j}.$$

##### 4. Critical `autoMCStats` Pathologies & `v11.1.0` → `main` Bugs
1. **Dynamic-error spurious second minimum:** Because $E_j(\vec{\mu}, \vec{\nu}) = \sqrt{\sum_i (c_i e_{ij,0})^2}$ grows linearly with process normalizations $c_i$, inflating a floating rate (`r` or `rateParam`) inflates $E_j$ proportionally, allowing $\beta_j$ to cancel the excess at tiny Gaussian penalty $\frac{1}{2}\beta_j^2$—producing a genuine **spurious secondary local minimum** at huge yields!
2. **Zero-data pinning ($d_j = 0$):** Exact roots are $g_j - E_j$ and $-N_j/E_j$; whenever $E_j^2 \ge N_j + E_j g_j$, $\hat{\beta}_j = -N_j/E_j$ drives expected yield to `0` (floored to `1e-9`).
3. **Stale `bb_.gobs` risk & Hesse deactivation:** `setAnalyticBarlowBeeston(true)` snapshots $g_j$ by value once until `setAnalyticBarlowBeeston(false)` clears `bb_.init` (normal exit of `CascadeMinimizer::improve()` turns it off; an unwinding exception leaves `bb_.gobs` stale). `CascadeMinimizer::hesse()` and `multipleMinimize()` temporarily disable analytic BB so covariance matrices include BB parameters.
4. **Live `v11.1.0` bugs fixed on `main`:**
   - `CMSHistSum.cc:546, 578`: used 32-bit `int(0.5 + ...)` instead of `std::floor` (signed overflow for $n/e > 46340$; fixed in `69886fe`).
   - `CMSHistSum.cc:396`: multiplied Poisson `bintype=2` shift by log-space `compcache_` instead of exponentiated `finalcache_` under `shapeN` (fixed in `8a183a8`).
   - `ShapeTools.py:254`: blindly stripped `_prod` suffix from any Poisson BB parameter name (broke processes ending in `_prod`; fixed in `0c1c611`).
   - `ShapeTools.py:351`: `--use-histsum` crashed without `--no-wrappers` (fixed on `main` via `CMSHistSumWrapper`).
5. **Unfixed `CMSHistSum::getProcessNorms()` bug (`CMSHistSum.cc:672–697`):** Returns an empty map whenever `sentry_.good()` is true (after any `evaluate()` call) and omits bin widths.
6. **Incompatibility with RooFit AD (`--nllbackend codegen`):** Analytic BB is a no-op on `cpu`/`codegen`/`ChannelSumNLL`, and `RooRealSumPdf` lacks an analytical integral hook for RooFit codegen in `v11.1.0`.

*Detailed sources:* [modules/02_datacards_systematics_mcstats.md](modules/02_datacards_systematics_mcstats.md) (§2.4), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.4), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§2.2), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (Deep Dive 2.4).

---

### 2.5 Parametric Transfer-Factor Histograms (`RooParametricHist`, `RooParametricHist2D`)

#### Textbook / Paper Definition
For a 1D binned observable with $B$ bins of widths $\Delta_b = e_b - e_{b-1}$ and per-bin yield parameters $\{p_b(\vec{\eta})\}_{b=1}^B$ (e.g., freely floating SR bin yields $N_{\mathrm{SR},b}$ linked to CR bin yields via transfer factors $N_{\mathrm{CR},b} = \mathrm{TF}_b(\vec{\nu})\, N_{\mathrm{SR},b}$), `RooParametricHist` defines a piecewise-constant PDF $f(x) = p_b / \Delta_b$ for $x \in [e_{b-1}, e_b)$ paired with an extended normalization `RooAddition` `<pdf>_norm` $= \sum_{b=1}^B p_b$. Profiling out $\{N_{\mathrm{SR},b}\}$ across joint SR + CR Poisson likelihoods is the exact multi-bin generalization of `gmN` while supporting correlated transfer-factor systematics and CR signal contamination.

When optional `RooDataHist` Up/Down morph templates ($w_{U,b,k}, w_{D,b,k}$) are attached via `addMorphs()`, Combine snapshots initial bin yields $f_{0,b} = p_b^{(\mathrm{init})}$, forms $\mathrm{diff}_{b,k} = w_{U,b,k} - w_{D,b,k}$ and $\mathrm{sum}_{b,k} = w_{U,b,k} + w_{D,b,k} - 2f_{0,b}$, and evaluates (`interface/CombineMathFuncs.h:325–341`):

$$f(x) = \frac{p_b}{\Delta_b} \prod_{k=1}^{n_{\mathrm{morphs}}} \left[ 1 + \frac{1}{p_b}\cdot\frac{\theta_k}{2}\Bigl(\mathrm{diff}_{b,k} + S(\theta_k; q)\,\mathrm{sum}_{b,k}\Bigr) \right].$$

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **Zero-division `NaN` trap (`CombineMathFuncs.h:338, 392`):** When morphs are attached and $p_b = 0$ (e.g., an unconstrained bin hitting lower bound `0`), $1/p_b = \infty \implies 0 \cdot \infty = \mathrm{NaN}$! No negative-bin flooring is applied either.
2. **Scaled shape systematic `nullptr` crash (`python/ShapeTools.py:1041`):** Calls `coeffs.find(syst)` instead of `<syst>_scaled_<ch>_<proc>` when datacard scale $\varepsilon_s \neq 1$, passing `nullptr` to `addMorphs()`.
3. **Single-bin named-range integral bug (`interface/CombineMathFuncs.h:450–456`, unfixed on `main`):** When `[xmin, xmax]` lies strictly inside a single bin (`bins[i-1] < xmin && bins[i] > xmax`), `parametricHistIntegral()` returns the normalized fraction `sum / fullSum`, whereas every other branch returns the unnormalized `sum`.
4. **Broken `--nllbackend codegen` lowering (`src/CombineCodegenImpl.cxx:269–270, 297`, unfixed on `main`):** Passes `code.str()` (with trailing `";\n"`) to **both** `ctx.addToCodeBody()` and `ctx.addResult()`, and `RooParametricHist::getObs()` (`interface/RooParametricHist.h:33`) casts the `RooRealProxy` member itself via `(RooRealVar&)x` instead of `x.arg()` (undefined behavior!).
5. **`RooParametricHist2D` (`src/RooParametricHist2D.cxx`):** No morphing support; named-range integral prints a warning and returns `0`.

*Detailed sources:* [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.3.2), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.5), [audit_report.md](audit_report.md) (§2.3 Bugs #3–4).

---

## 3. Complete Taxonomy of Test Statistics & Exact Piecewise Boundary Definitions

### 3.1 Master Reference Table of All Combine Test Statistics

Throughout, let $\lambda(\vec{\mu}) = \dfrac{\mathcal{L}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))}{\mathcal{L}(\hat{\vec{\mu}}, \hat{\vec{\nu}})}$ denote the unconstrained profile likelihood ratio (with global MLE $\hat{\vec{\mu}}$) and $\tilde{\lambda}(\mu)$ the physically bounded ($\hat{\mu} \ge 0$) profile likelihood ratio.

| Test Statistic | Combine Method & CLI Selection | Exact Piecewise Mathematical Definition ($2\times$ stored `HypoTestResult` value) | Tail Direction for $p_\mu$ / $p_0$ and $p_b$ | Primary Statistical Role |
| :--- | :--- | :--- | :--- | :--- |
| **$t_\mu$** *(two-sided unconstrained)* | `MultiDimFit` (`2*deltaNLL`); `HybridNew --testStat Profile` (unbounded) | $$t_\mu = -2\ln\frac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}$$ | Right tail: $p_\mu = P(t_\mu \ge t_\mu^{\mathrm{obs}}\mid \mu)$ | Two-sided confidence intervals & multi-D likelihood scans ($\chi^2_d$). |
| **$\tilde{t}_\mu$ / $q_{\mathrm{FC}}(\vec{\mu})$** *(bounded unified / Feldman–Cousins)* | `HybridNew --LHCmode LHC-feldman-cousins` (`--testStat Profile` or `LHCFC`, `--rule FC`), `FeldmanCousins` | $$\tilde{t}_\mu = \begin{cases} -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}, & \hat{\mu} < 0 \\[8pt] -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & \hat{\mu} \ge 0 \end{cases}$$ General domain $\Omega$: $q_{\mathrm{FC}}(\vec{\mu}) = -2\ln\dfrac{\mathcal{L}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))}{\mathcal{L}_\Omega(\hat{\vec{\mu}}, \hat{\vec{\nu}})}$ | Right tail: accept $\vec{\mu}$ iff $p_{\vec{\mu}} = P(q_{\mathrm{FC}} \ge q_{\mathrm{FC}}^{\mathrm{obs}}\mid\vec{\mu}) > \alpha$ | Exact unified 1D/ND confidence regions without flip-flopping bias. |
| **$q_0$** *(one-sided discovery)* | `Significance` (default `--uncapped 0`); `HybridNew --LHCmode LHC-significance` (`--testStat LHC` or `Profile`, `--significance 1`) | $$q_0 = \begin{cases} -2\ln\dfrac{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & \hat{\mu} \ge 0 \\[8pt] 0, & \hat{\mu} < 0 \end{cases}$$ Generalized (`--signalForSignificance` $\mu_0$): replace $0 \to \mu_0$. | Right tail: $p_0 = P(q_0 \ge q_0^{\mathrm{obs}}\mid 0)$; $Z_0 = \Phi^{-1}(1 - p_0)$ | Testing background-only $H_0$ ($\mu = 0$) against positive signal ($\mu > 0$). |
| **$q_0^{\mathrm{signed}}$** *(uncapped signed discovery)* | `Significance --uncapped 1` (with negative `--rMin`) | $$q_0^{\mathrm{signed}} = \operatorname{sgn}(\hat{\mu} - \mu_0)\, 2\Bigl[\mathrm{NLL}(\mu_0, \hat{\hat{\vec{\nu}}}(\mu_0)) - \mathrm{NLL}(\hat{\mu}, \hat{\vec{\nu}})\Bigr]$$ | $Z_{\mathrm{uncapped}} = \operatorname{sgn}(\hat{\mu} - \mu_0)\sqrt{\lvert q_0^{\mathrm{signed}}\rvert}$; $p_0 = 1 - \Phi(Z_{\mathrm{uncapped}})$ | Signed local excess ($>0$) vs. deficit ($<0$) significance. |
| **$\tilde{q}_\mu$** *(LHC / CMS upper limit)* | `AsymptoticLimits` (default `--qtilde 1`); `HybridNew --LHCmode LHC-limits` (`--testStat LHC`) | $$\tilde{q}_\mu = \begin{cases} -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}, & \hat{\mu} < 0 \\[8pt] -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & 0 \le \hat{\mu} \le \mu \\[6pt] 0, & \hat{\mu} > \mu \end{cases}$$ | **Right tail for $p_\mu$:** $p_\mu = \int_{\tilde{q}^{\mathrm{obs}}}^{\infty} f(\tilde{q}\mid\mu)\,d\tilde{q}$; **Left tail for $p_b$:** $1 - p_b = \int_{\tilde{q}^{\mathrm{obs}}}^{\infty} f(\tilde{q}\mid 0)\,d\tilde{q}$ | Recommended LHC one-sided upper limit ($\mathrm{CL}_s$ or $p_\mu$). |
| **$q_\mu$** *(ATLAS / unbounded-below upper limit)* | `AsymptoticLimits --qtilde 0`; `HybridNew --testStat Atlas` *(with `--rMin < 0`)* | $$q_\mu = \begin{cases} -2\ln\dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & \hat{\mu} \le \mu \\[6pt] 0, & \hat{\mu} > \mu \end{cases}$$ | Same as LHC ($p_\mu$ right tail, $1 - p_b$ right tail) | One-sided upper limit allowing $\hat{\mu} < 0$. |
| **$q_{\mathrm{TEV}}$** *(Tevatron profiled ratio)* | `HybridNew --testStat TEV` (aliases: `RatioOfProfiledLikelihoods`, `ROPL`) | $$q_{\mathrm{TEV}}(\mu) = -2\ln\frac{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))} = 2\Bigl[\mathrm{NLL}(0, \hat{\hat{\vec{\nu}}}(0)) - \mathrm{NLL}(\mu, \hat{\hat{\vec{\nu}}}(\mu))\Bigr]$$ | **REVERSED vs. LHC & CCGV Eq. (74)!** **Left tail for $p_\mu$:** $p_\mu = \int_{-\infty}^{q^{\mathrm{obs}}} f(q\mid\mu)\,dq$; **Right tail for $p_b$:** $p_b = \int_{q^{\mathrm{obs}}}^{\infty} f(q\mid 0)\,dq$ | Two-sided profiled $\mu$ vs. $0$ ratio (Tevatron prescription). |
| **$q_{\mathrm{LEP}}$** *(LEP simple ratio)* | `HybridNew --testStat LEP` (default in `HybridNew`!; aliases: `SimpleLikelihoodRatio`, `SLR`) | $$q_{\mathrm{LEP}}(\mu) = -2\ln\frac{\mathcal{L}(0, \vec{\nu}_0)}{\mathcal{L}(\mu, \vec{\nu}_0)} = 2\Bigl[\mathrm{NLL}(0, \vec{\nu}_0) - \mathrm{NLL}(\mu, \vec{\nu}_0)\Bigr]$$ | **REVERSED vs. LHC!** Left tail for $p_\mu$; right tail for $p_b$ | Unprofiled likelihood ratio paired with Hybrid-Bayesian nuisance marginalization. |
| **`MLZ`** *(undocumented)* | `HybridNew --testStat MLZ` (`BestFitSigmaTestStat`) | $q_{\mathrm{MLZ}} = \hat{\mu}$ (unconstrained best-fit POI) | Ordered by $\hat{\mu}$ | Legacy MLE test statistic. |

### 3.2 Exact Combine `v11.1.0` (+ `main`) Test-Statistic Implementation Caveats

1. **Missing factor of 2 in `HybridNew` & `MultiDimFit`:**
   - `SimplerLikelihoodRatioTestStatExt.cc:83` and `ProfiledLikelihoodRatioTestStatExt.cc:90` (`ProfiledLikelihoodTestStatOpt::Evaluate`) return `nullNLL - altNLL` $= \frac{1}{2} q$ (**without the factor of 2!**). All `RooStats::HypoTestResult` objects written via `--saveHybridResult` / `--saveGrid` store $\frac{1}{2} q$; `HybridNew.cc:1040` multiplies by `2*` only when converting to $\chi^2$, and `test/plotTestStatCLs.py` multiplies by `2` when plotting.
   - `MultiDimFit`'s `deltaNLL` branch stores $-\ln\lambda = \frac{1}{2} t_\mu$ (multiply by `2` before comparing to $\chi^2_d$ thresholds `1.00`, `3.84`, `2.30`, `5.99`).
2. **Sign inversion of `LEP` and `TEV` vs. CCGV (2011) Eq. (74) (IR-15 in [audit_report.md](audit_report.md)):** Combine and `arXiv:2404.06614v2` Eqs. (23)–(24) define $q_{\mathrm{LEP/TEV}} = -2\ln(\mathcal{L}_0 / \mathcal{L}_\mu)$, so **signal-like data have positive $q$** and **background-like data have negative $q$**—exact opposite of CCGV Eq. (74)'s $-2\ln(\mathcal{L}_\mu / \mathcal{L}_0)$. Consequently $p_\mu$ is a **left-tail** integral and $p_b$ is a **right-tail** integral; `plotTestStatCLs.py` requires `--doublesided`.
3. **CRITICAL BUG — `ProfiledLikelihoodRatioTestStatExt.cc:242` discovery-zeroing bug:** When the constrained fit achieves a lower NLL than the initial unconstrained fit (`thisNLL - nullNLL < -0.02`), Combine refits unconstrained from the constrained minimum, then executes:
   `if (bestFitR > initialR && oneSided_ == oneSidedDef) thisNLL = nullNLL;`
   Missing `initialR != 0 &&`, this check is valid only for upper-limit mode (`initialR > 0`) and **silently zeroes a valid discovery significance** whenever recovery succeeds from a failed initial fit!
4. **CRITICAL BUG — `nllutils::robustMinimize` null dereference (`ProfiledLikelihoodRatioTestStatExt.cc:462–464`):** When `--X-rtd DEBUG_MINIM=0` (default) and a retry succeeds (`tries > 0`), `res` is `nullptr` and `res->edm()` segfaults.
5. **CLI crash on documented `--rule CLsplusb` (IR-06):** Despite `docs/part3/commonstatsmethods.md:42, 301` (even on `main`!) telling users to pass `--rule CLsplusb`, both `AsymptoticLimits.cc:78–80` and `HybridNew.cc:233–242` throw `std::invalid_argument("Rule must be either 'CLs' or 'Pmu'")` (`HybridNew` also accepts `FC`). The working flag is **`--rule Pmu`**.
6. **Lower-bound enforcement differences:**
   - `AsymptoticLimits --qtilde 0` explicitly resets $r_{\min} = -r_{\max}$ (`AsymptoticLimits.cc:167`) so $\hat{\mu} < 0$ is reachable.
   - `Significance --uncapped 0` forces `r->setMin(signalForSignificance_)`; `--uncapped 1` leaves `rMin` untouched, so users **must** pass negative `--rMin` to obtain negative $Z$ (`Significance.cc:252`).
   - `HybridNew --testStat Atlas` is an alias for `LHC` (`HybridNew.cc:244–258`), so $\hat{\mu} < 0$ requires explicitly setting negative `--rMin` via `--setParameterRanges` or `--rMin`.
7. **`Significance.cc` legacy bugs:** `--useMinos` defaults to **`true`** (`1`, IR-08) and actually runs `ProfiledLikelihoodTestStatOpt` (not Minos); `maxRelDeviation` is copy-paste-overwritten to **`0.25`** (`Significance.cc:58`); even-count `--tries` reads `limits[n/2 + 1]` out of bounds (`Significance.cc:158`); `--bruteForce --uncapped 1` collides with failure sentinel `q0 == -1` (`Significance.cc:266`).

*Detailed sources:* [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.7), [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.1–2.3, §4), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§4.1–4.3), [audit_report.md](audit_report.md) (§2.1 IR-06, IR-08, IR-15).

---

## 4. Inference Engines: Asymptotic, Toy-Based Frequentist, Bayesian, Feldman–Cousins & Minimization

### 4.1 Asymptotic Approximations (Wilks, Wald, CCGV 2011, Asimov & `AsymptoticLimits`)

#### Textbook / Paper Definition
Under regularity conditions (large sample size $N$, true $\vec{\mu}'$ in the interior of parameter space, identifiable parameters under $H_0$, nested hypotheses; Wilks 1938; Wald 1943; CCGV 2011 `arXiv:1007.1727v3` Sec. 3.1–3.7):

$$-2\ln\lambda(\mu) = \frac{(\mu - \hat{\mu})^2}{\sigma^2} + \mathcal{O}\!\left(\frac{1}{\sqrt{N}}\right), \qquad \hat{\mu} \sim \mathcal{N}(\mu', \sigma^2).$$

Hence $t_\mu \sim \chi^2_1(\Lambda)$ (noncentral chi-square with $\Lambda = (\mu - \mu')^2/\sigma^2$; for $r$ POIs: $\chi^2_r(\Lambda_r)$ with $\Lambda_r = (\vec{\mu} - \vec{\mu}')^T \tilde{V}^{-1}(\vec{\mu} - \vec{\mu}')$), reducing under $\mu' = \mu$ to central $\chi^2_r$ (Wilks' theorem).

**Asimov variance estimator (`arXiv:1007.1727v3` Sec. 3.2, Eqs. 28–32):** Evaluating $q_{\mu,A} = -2\ln\lambda_A(\mu)$ on the Asimov dataset generated at $(\mu', \vec{\nu}')$ yields:

$$\sigma_A^2 = \frac{(\mu - \mu')^2}{q_{\mu,A}} \qquad \Bigl(\text{for } \mu' = 0:\; \sigma_A^2 = \frac{\mu^2}{q_{\mu,A}};\quad \text{for discovery } \mu = 0:\; \sigma_A^2 = \frac{\mu'^2}{q_{0,A}}\Bigr).$$

CCGV proves $\sigma_A$ outperforms the Fisher Hessian inverse because it absorbs $\mathcal{O}(1/\sqrt{N})$ curvature and yields the exact median whenever $q(\hat{\mu})$ is merely *monotonic* in $\hat{\mu}$.

##### Exact Asymptotic Distributions & $p$-Values (`arXiv:1007.1727v3` Sec. 3.3–3.7)
1. **Two-sided $t_\mu$:**
   $$F(t_\mu \mid \mu') = \Phi\!\left(\sqrt{t_\mu} + \frac{\mu - \mu'}{\sigma}\right) + \Phi\!\left(\sqrt{t_\mu} - \frac{\mu - \mu'}{\sigma}\right) - 1, \qquad p_\mu = 2\bigl(1 - \Phi(\sqrt{t_\mu})\bigr).$$
2. **Bounded unified $\tilde{t}_\mu$ (null $\mu' = \mu$):**
   $$F(\tilde{t}_\mu \mid \mu) = \begin{cases} 2\Phi(\sqrt{\tilde{t}_\mu}) - 1, & \tilde{t}_\mu \le \mu^2/\sigma^2, \\[6pt] \Phi(\sqrt{\tilde{t}_\mu}) + \Phi\!\left(\dfrac{\tilde{t}_\mu + \mu^2/\sigma^2}{2\mu/\sigma}\right) - 1, & \tilde{t}_\mu > \mu^2/\sigma^2, \end{cases} \qquad p_\mu = 1 - F(\tilde{t}_\mu \mid \mu).$$
3. **Discovery $q_0$ (half-$\chi^2_1$ mixture under $\mu' = 0$):**
   $$f(q_0 \mid \mu') = \left(1 - \Phi\!\left(\frac{\mu'}{\sigma}\right)\right)\delta(q_0) + \frac{1}{2}\frac{1}{\sqrt{2\pi q_0}}\exp\!\left[-\frac{1}{2}\left(\sqrt{q_0} - \frac{\mu'}{\sigma}\right)^2\right], \qquad F(q_0 \mid \mu') = \Phi\!\left(\sqrt{q_0} - \frac{\mu'}{\sigma}\right),$$
   $$p_0 = 1 - \Phi(\sqrt{q_0}), \qquad Z_0 = \Phi^{-1}(1 - p_0) = \sqrt{q_0}, \qquad \mathrm{med}[Z_0 \mid \mu'] = \sqrt{q_{0,A}}.$$
   For a single counting bin with known background $b$ and $n_A = s + b$: $\mathrm{med}[Z_0 \mid 1] = \sqrt{2\bigl((s+b)\ln(1 + s/b) - s\bigr)}$ (reducing to $s/\sqrt{b}$ only for $s \ll b$). Discovery $Z_0 = 5$ corresponds to one-sided $p_0 = 2.87 \times 10^{-7}$ (not two-sided $5.7 \times 10^{-7}$ as misquoted in `statistical_tests.md:168`).
4. **Upper-limit $\tilde{q}_\mu$ and $\mathrm{CL}_s$ (Junk 1999; Read 2002; `arXiv:1007.1727v3` Eqs. 66–71; `AsymptoticLimits.cc:332–340`, adjudicated per IR-03 in [audit_report.md](audit_report.md)):**
   With $\mu^2 / \sigma_A^2 = \tilde{q}_{\mu,A}$ evaluated on the background-only ($\mu' = 0$) Asimov dataset:
   - **Standard regime** ($0 < \tilde{q}_\mu \le \tilde{q}_{\mu,A}$, or everywhere when `--qtilde 0`):
     $$p_\mu = 1 - \Phi(\sqrt{\tilde{q}_\mu}), \qquad 1 - p_b = \Phi\!\left(\sqrt{\tilde{q}_{\mu,A}} - \sqrt{\tilde{q}_\mu}\right) \equiv 1 - \Phi\!\left(\sqrt{\tilde{q}_\mu} - \sqrt{\tilde{q}_{\mu,A}}\right).$$
   - **Boundary-clamped regime** (`--qtilde 1` and $\tilde{q}_\mu > \tilde{q}_{\mu,A}$, i.e., unconstrained $\hat{\mu} < 0$):
     $$p_\mu = 1 - \Phi\!\left(\frac{\tilde{q}_\mu + \tilde{q}_{\mu,A}}{2\sqrt{\tilde{q}_{\mu,A}}}\right), \qquad 1 - p_b = 1 - \Phi\!\left(\frac{\tilde{q}_\mu - \tilde{q}_{\mu,A}}{2\sqrt{\tilde{q}_{\mu,A}}}\right) \equiv \Phi\!\left(\frac{\tilde{q}_{\mu,A} - \tilde{q}_\mu}{2\sqrt{\tilde{q}_{\mu,A}}}\right).$$
   - **Exclusion criterion ($\alpha = 1 - \mathrm{CL}$, default $\alpha = 0.05$):**
     $$\mathrm{CL}_s(\mu) = \begin{cases} \dfrac{p_\mu}{1 - p_b}, & 1 - p_b > 0, \\[6pt] 0, & 1 - p_b = 0 \end{cases} \quad < \alpha \quad (\text{or } p_\mu < \alpha \text{ under \texttt{--rule Pmu}}).$$
     *(Note: For $\hat{\mu} > \mu$, $\tilde{q}_\mu = 0 \implies p_\mu = 1, 1 - p_b = 1, \mathrm{CL}_s = 1$. By construction $\mathrm{CL}_s$ is conservative—never a true frequentist $p$-value—and prevents excluding signals to which the experiment has no sensitivity.)*

5. **Exact Expected Median & $\pm 1\sigma, \pm 2\sigma$ $\mathrm{CL}_s$ Bands (adjudicated per IR-04 in [audit_report.md](audit_report.md)):**
   For background-only quantile $Q \in \{0.025, 0.16, 0.50, 0.84, 0.975\}$ with $N_Q = \Phi^{-1}(Q)$ and rule weight $w_Q = Q$ (`CLs`) or $w_Q = 1$ (`Pmu`), both branches of $\tilde{q}_\mu$ yield identically $1 - p_b = Q$ and $p_\mu = 1 - \Phi(\sqrt{\tilde{q}_{\mu,A}} - N_Q)$. Solving $p_\mu / w_Q = \alpha$ gives the exact Asimov profile-likelihood crossing (`--newExpected 1`, default; `AsymptoticLimits.cc:452–500`):

   $$\sqrt{\tilde{q}_{\mu,A}(\mu_Q)} = \Phi^{-1}(1 - \alpha w_Q) + \Phi^{-1}(Q) \quad \Longleftrightarrow \quad \Delta\mathrm{NLL}_A(\mu_Q) = \frac{1}{2}\Bigl[\Phi^{-1}(1 - \alpha w_Q) + \Phi^{-1}(Q)\Bigr]^2.$$

   | Band Label | Hardcoded Quantile $Q$ | $N_Q = \Phi^{-1}(Q)$ | $\Phi^{-1}(1 - 0.05\,Q)$ | $\sqrt{\tilde{q}_{\mu,A}}$ (`CLs`, 95%) | Target $\Delta\mathrm{NLL}_A$ (`CLs`, 95%) |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | **$-2\sigma$** | `0.025` | $-1.95996$ | $+3.02334$ | `1.06338` | `0.56539` |
   | **$-1\sigma$** | `0.160` | $-0.99446$ | $+2.40892$ | `1.41446` | `1.00035` |
   | **Median** | `0.500` | $0.00000$ | $+1.95996$ | `1.95996` | `1.92073` |
   | **$+1\sigma$** | `0.840` | $+0.99446$ | $+1.72793$ | `2.72239` | `3.70570` |
   | **$+2\sigma$** | `0.975` | $+1.95996$ | $+1.65709$ | `3.61705` | `6.54153` |

   - Because $1 - \alpha Q > 1 - Q$ for all $\alpha, Q \in (0, 1)$, $\sqrt{\tilde{q}_{\mu,A}} > 0$ strictly everywhere (guaranteeing strictly positive expected $\mathrm{CL}_s$ bands even at $-2\sigma$, unlike `--rule Pmu` where $1.645 - 1.960 < 0$).
   - **Wald-linear mode (`--newExpected 0`):** Solves only the median $\mu_{0.50}$, extracts $\sigma = \mu_{0.50}/\Phi^{-1}(1 - w_{0.50}\alpha)$, and linearly extrapolates $\mu_Q = \sigma[\Phi^{-1}(1 - \alpha w_Q) + N_Q]$.
   - **Non-zero signal expectation (`v10.5.1+`, `--signalStrengthForExpected` $\mu_0$; `AsymptoticLimits.cc:479–498`):** Generates the Asimov dataset at $\mu' = \mu_0$ (keeping the $\mathrm{CL}_s$ denominator anchored at $\mu = 0$), evaluates $q_{0,A} = 2[\mathrm{NLL}_A(0) - \mathrm{NLL}_A(\mu_0)]$, computes $p_{b,\mathrm{exp}} = \Phi(N_Q + \sqrt{q_{0,A}})$, and solves:
     $$\Delta\mathrm{NLL}_A(\mu_Q;\, \mu_0) = \frac{1}{2}\Bigl[N_Q + \Phi^{-1}\!\bigl(1 - (p_{b,\mathrm{exp}}\text{ if }\mathrm{CL}_s\text{ else }1)\,\alpha\bigr)\Bigr]^2.$$

##### Pre-Fit (A-Priori) vs. Post-Fit (A-Posteriori) Asimov Datasets

| Property | Pre-Fit (A-Priori) Asimov (`asimovDatasetNominal`) | Post-Fit (A-Posteriori) Asimov (`asimovDatasetWithFit`) |
| :--- | :--- | :--- |
| **Generating NPs** | Nominal $\vec{\nu}_0$ (or `--setParameters` / snapshot) | Conditional MLE $\hat{\hat{\vec{\nu}}}(\mu')$ fitted to **observed data** at fixed $\mu'$ |
| **Global observables $y_k$** | Nominal $y_{k,0}$ (shifted to $\vec{\nu}'$ if `--toysFrequentist --bypassFrequentistFit`) | $y_{k,A} = \mathrm{clamp}\bigl(\hat{\hat{\nu}}_k(\mu'),\, y_k^{\min},\, y_k^{\max}\bigr)$ |
| **Blind to observed data?** | **Yes** (safe before unblinding) | **No** (depends on observed data!) |
| **Default in Combine** | `Significance -t -1 --expectSignal 1`, `MultiDimFit -t -1`, `FitDiagnostics -t -1` | **`AsymptoticLimits`** (default!), **`HybridNew --LHCmode LHC-limits`** |
| **How to flip** | Add `--toysFrequentist` | Add `--run blind`, `--noFitAsimov`, or `--bypassFrequentistFit` |

#### Exact Combine `v11.1.0` (+ `main`) Asymptotic Implementation Caveats
1. **Hardcoded approximate quantiles (`AsymptoticLimits.cc:180–198`):** Uses literal `{0.025, 0.16, 0.50, 0.84, 0.975}` rather than exact Gaussian $\Phi(\pm 1) = 0.158655/0.841345$ and $\Phi(\pm 2) = 0.022750/0.977250$.
2. **Low-CL early-stopping distortion (`AsymptoticLimits.cc:562, 586`):** Expected-limit stepping/bisection stops whenever `|deltaNLL - target| < 0.05 * minimizerTolerance` (`0.005` at default tol `0.1`). For low `--cl` (e.g., `0.2`–`0.3`), target $\Delta\mathrm{NLL}$ is itself $O(0.01)$, producing up to **46% error** unless `--cminDefaultMinimizerTolerance` is tightened!
3. **Persistent `rMax` mutation (`AsymptoticLimits.cc:284, 551, 572`):** In `--run both`, `runLimitExpected()` runs *before* `runLimit()` and expands `rMax` to `1.1 * rCross` whenever probed; without `--strictBounds`, that enlarged `rMax` persists into the observed data fit!
4. **Observed search hard cap (`AsymptoticLimits.cc:231–249`):** Starts at $\max(0, \hat{r}) + 3\max(\sigma_{\hat{r}}, 0.02\Delta r)$ and doubles at most 5 times ($32\times$). If initial `--rMax` is far below the true limit, Combine silently terminates and prints the cap (`32*(rHat + 3*rErr)`).
5. **Broken `--minosAlgo minos` (`AsymptoticLimits.cc:507–509`):** Calls `minim.setErrorLevel(errorlevel)` *before* `minim.minimize()`; on the default `combine` backend, `remakeMinimizer()` resets the error level back to `0.5`, returning **68.27% CL limits instead of 95% CL limits**!
6. **`--signalStrengthForExpected` bugs (`AsymptoticLimits.cc:161, 479–498`):** Does not clamp $q_{0,A} \ge 0$ before `sqrt` (risking `NaN`), and leaks the first `asimovDataset_` pointer in `--run both`.
7. **Stochastic Pseudo-Asimov default (`--X-rtd TMCSO_AdaptivePseudoAsimov=1`, `ToyMCSamplerOpt.cc:155`):** Default ON! For unbinned/parametric channels with $N_b = \prod n_b > 5000$ and $N_{\mathrm{ev}} / N_b < 0.01$, Combine silently switches from deterministic histogram Asimov to **random Monte Carlo pseudo-Asimov** ($\beta\cdot\max(100 N_{\mathrm{ev}}, 1000)$ weighted events). Disable via `--X-rtd TMCSO_AdaptivePseudoAsimov=0 --X-rtd TMCSO_PseudoAsimov=0`.
8. **Statistical validity breakdown (`arXiv:1007.1727v3` Sec. 5):** Breaks down for low expected background ($b \lesssim 4\text{--}5$ at $4\sigma$), discrete count staircases ($\pm 0.5\sigma$ sawtooth for small $n$), rapid $\sigma(\mu)$ variation between $\mu=0$ and $\mu_{\mathrm{up}}$, physical boundaries ($\text{BR}_{\mathrm{BSM}}\ge 0$, rank tests), and multimodal interference likelihoods. CMS StatCom mandates `HybridNew` validation whenever expected SR counts are $\mathcal{O}(1\text{--}10)$ or $n_{\mathrm{obs}} \le 5$.

*Detailed sources:* [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.6–2.7), [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.1, §4.8), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§4.1, §4.3), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (Deep Dive 2.1), [audit_report.md](audit_report.md) (§2.1 IR-03, IR-04).

---

### 4.2 Exact Toy-Based Frequentist & Hybrid-Bayesian Inference (`HybridNew` & `FeldmanCousins`)

#### Textbook / Paper Definition
When asymptotic approximations fail, sampling distributions $f(q \mid \mu)$ and $f(q \mid 0)$ are constructed via pseudo-experiments under two fundamentally distinct nuisance prescriptions (`CMS-NOTE-2011-005`; Cousins & Highland 1992; Efron 1979):
1. **Fully Frequentist Parametric Bootstrap (`--LHCmode LHC-limits`, `--frequentist`):**
   `--generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1`.
   - For $S+B$ toys under hypothesis $\mu$: fit observed data conditionally at $\mu$ to obtain $\hat{\hat{\vec{\nu}}}(\mu)$, generate primary toy data $\vec{x}^{(t)} \sim p(\vec{x}; \mu, \hat{\hat{\vec{\nu}}}(\mu))$, and fluctuate auxiliary observables $\vec{y}^{(t)} \sim p(\vec{y} \mid \hat{\hat{\vec{\nu}}}(\mu))$.
   - For $B$-only toys ($\mu = 0$): repeat using $\hat{\hat{\vec{\nu}}}(0)$.
   - For each toy $t$, evaluate the profiled test statistic $q^{(t)}(\vec{x}^{(t)}, \vec{y}^{(t)})$ with $\vec{\nu}$ floating and $\vec{y}^{(t)}$ held fixed.
2. **Hybrid-Bayesian Marginalization (Cousins–Highland; `LEP` default, optional `TEV`):**
   `--generateNuisances=1 --generateExternalMeasurements=0` (`--fitNuisances=0` for LEP, or `1` to re-center on data).
   - Draw $\vec{\nu}^{(t)} \sim \pi(\vec{\nu} \mid \vec{y}_0)$ from constraint priors while keeping $\vec{y}_0$ fixed; generate $\vec{x}^{(t)} \sim p(\vec{x}; \mu, \vec{\nu}^{(t)})$.
   - **Critical divergence on flat constraints (`lnU`, `shapeU`, `unif`, `flatParam`):** Profiling imposes zero penalty inside $[-1, 1]$, whereas Hybrid-Bayesian sampling introduces strong prior-volume weighting! Unconstrained `rateParam`/`flatParam` variables are **not** randomized unless built with `text2workspace.py --X-assign-flatParam-prior`.
3. **Profiled Feldman–Cousins Unified Intervals (`HybridNew --LHCmode LHC-feldman-cousins`, Feldman & Cousins PRD 57 (1998) 3873):**
   At each candidate point $\vec{\mu} \in \Omega$, generates frequentist toys at $(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))$ and accepts $\vec{\mu}$ into the $100(1-\alpha)\%$ confidence region iff $p_{\vec{\mu}} = P(q_{\mathrm{FC}}(\vec{\mu}) \ge q_{\mathrm{FC}}^{\mathrm{obs}}(\vec{\mu}) \mid \vec{\mu}) > \alpha$. Eliminates flip-flopping and empty intervals, though profile construction only verifies coverage along the conditional MLE manifold $\vec{\nu} = \hat{\hat{\vec{\nu}}}(\vec{\mu})$ (not globally over arbitrary true $\vec{\nu}$).

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **BREAKING CONVERGENCE FIX — `v11.1.0` vs. `main` (`HybridNew.cc:65`, commit `684754e`, IR-06):**
   - **In `v11.1.0`:** Default `--rAbsAcc 0.1`, `--rRelAcc 0.05` (`AsymptoticLimits` uses `0.0005`/`0.005`), stopping when `limitErr < std::max(rAbsAcc, rRelAcc * limit)` (**OR-logic**). Any analysis with $r \ll 1$ (e.g., $r = 0.05$) terminated immediately at $> 100\%$ relative error!
   - **On `main` (`684754e`, `ed1b39f`):** Default `--rAbsAcc` changed to **`0.0`** (disabled), `--rRelAcc` remains `0.05`, and convergence uses **`std::min(absReq, relReq)`** (**AND-logic** when both $> 0$, rejecting negative or both-zero values).
2. **Confirmed `HybridNew.cc` bugs (live in `v11.1.0` and `main`):**
   - **OOB grid interpolation caps (`L1235, 1323`):** Caps index at `grid_.size()` instead of `grid_.size() - 1` (OOB read when `quantile == 0.0`).
   - **Missing braces double-committing FC upper endpoints (`L557`):** Unconditionally writes upper FC endpoints twice.
   - **FC spline uncertainty underestimate (`L1706`):** Computes `TMath::Sqrt(rms) / 50` instead of `TMath::Sqrt(rms)` (off by $50\times$ / $\sqrt{50}\times$).
   - **Shadowed `factorizedPdf_s/b` (`L932–933`)**, broken `updateGridData` smart mode (`L1599, 1671`), `--fork N` silently dividing `--toysH` by `N` (`L231`), and misleading `"target CLs = 95%"` plot title (`L616`).
   - **`--fullBToys` default:** By default `HybridNew` throws only $1/4$ as many $B$-only toys as $S+B$ toys unless `--fullBToys` is passed.
3. **Standalone `-M FeldmanCousins` (`src/FeldmanCousins.cc`):** Wraps `RooStats::FeldmanCousins` directly (1D only, 10-point adaptive zoom, `--rAbsAcc 0.1`, `--rRelAcc 0.02`, `--toysFactor 1.0`, no grid merging). Largely superseded by `HybridNew --LHCmode LHC-feldman-cousins`.
4. **Toy generation traps (`ToyMCSamplerOpt.cc` & `Combine.cc`):**
   - Default binned toy generator (`TMCSO_GenBinned=0`) calls `generateWithHisto()` via `pdf->createHistogram(...)`; in `v11.1.0`, missing `RooFit::Scaling(false)` distorted variable-width bin rates (fixed in `main` `ea37fee`).
   - Passing a `.txt` datacard directly to toy methods breaks seed reproducibility; always pre-compile with `text2workspace.py`.
   - Passing a saved frequentist toy via `-D` instead of `--toysFile` **silently drops** the randomized global observables!
   - `-t N --toysFrequentist` in `Combine.cc:1020–1022` bypasses `combineCreateNLL` and hardcodes `minim.setStrategy(1)`, ignoring `--cminDefaultMinimizerStrategy` and `--nllbackend`.

*Detailed sources:* [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.3, §2.9–2.10, §4.9), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§4.3, §4.8), [audit_report.md](audit_report.md) (§2.1 IR-06, §2.2 #6–8).

---

### 4.3 Bayesian Inference (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`)

#### Textbook / Paper Definition
All three Bayesian methods compute the marginalized posterior over POI(s) $\vec{\mu}$ (`arXiv:2404.06614v2` Sec. 0.6.6, Eqs. 33–35):

$$p(\vec{\mu} \mid \vec{x}) = \frac{\rho(\vec{\mu}) \int \mathcal{L}_{\mathrm{primary}}(\vec{\mu}, \vec{\nu} \mid \vec{x}) \left[\prod_k p_k(y_{k,0} \mid \nu_k)\,\pi_k(\nu_k)\right] \mathrm{d}\vec{\nu}}{\iint \rho(\vec{\mu}') \mathcal{L}_{\mathrm{primary}}(\vec{\mu}', \vec{\nu} \mid \vec{x}) \left[\prod_k p_k(y_{k,0} \mid \nu_k)\,\pi_k(\nu_k)\right] \mathrm{d}\vec{\nu}\,\mathrm{d}\vec{\mu}'},$$

and for 1D upper credible limits solve $\int_{\mu_{\min}}^{\mu_{\mathrm{up}}} p(\mu \mid \vec{x})\,\mathrm{d}\mu = \mathrm{CL}$ (left-side tail fraction `0`). Nuisance hyper-priors $\pi_k(\nu_k)$ are implicitly constant; POI priors (`--prior`, `Combine.cc:758–781`) support `flat` (`RooUniform` on $[r_{\min}, r_{\max}]$, default), `1/sqrt(r)` (Poisson Jeffreys prior), any 1D `EXPR` using `@0`, or a workspace `RooAbsPdf` (multi-POI).

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **`BayesianSimple` (`src/BayesianFlatPrior.cc`):** Deterministic quadrature via `RooStats::BayesianCalculator`. Rejects models with `dim = n_POI + n_nuis >= maxDim_` (default `--maxDim 4`, so **at most 3 total parameters**!). Auto-doubles `rMax` up to $20\times$ if `limit >= 0.5 * rMax`.
2. **`BayesianToyMC` (`src/BayesianToyMC.cc`):** Monte Carlo integration over nuisance priors (`--numIters 1000`, `--tries 1`, optional `--twoPoints` Bayes factor). Calls `CachingSimNLL::forceUnoptimizedConstraints()`.
   - **Two confirmed error-bar bugs:** `L107` divides `limitErr` by `tries_` *twice* (underestimating SEM by $\sqrt{N_{\mathrm{tries}}}$); `L212–213` divides Bayes-factor error by `numIters_` instead of `tries_ * numIters_` (inflating by $N_{\mathrm{tries}}$); `L185` segfaults if `withSystematics` is true with `nuisancePdf == nullptr`.
3. **`MarkovChainMC` (`src/MarkovChainMC.cc`, `src/TestProposal.cc`):** Metropolis–Hastings via `RooStats::MCMCCalculator` (`-i 10000`, `--tries 10`, `-b 200`, proposals `ortho` [default: toroidal wrapped Gaussian along 1 random param + all POIs with width $\Delta_i / 5$], `gaus`, `uniform`, `fit`).
   - **CRITICAL DEAD-FLAG BUGS (`MarkovChainMC.cc:275–278, 323–332`):** `runOnce()` applies `--adaptiveBurnIn` and `--burnInFraction` (`0.25`) to the *old* `mcInt` and immediately deletes it via `mcInt.reset(newInterval)`, so **only fixed `--burnInSteps` (200) takes effect** during live runs! Similarly, `--updateProposalParams` and `--propHelperUniformFraction` are set *after* `ph.GetProposalFunction()` and are completely dead.
   - **Additional MCMC bugs:** Even-count median OOB read `limits[num/2 + 1]` (`L355, 383`); broken `truncatedMeanFraction` swap loop for $\ge 2$ outliers (`L384–389`); `--saveChain` writes raw **un-burned** chains; `--X-rtd MCMC_STATIONARITY` runs only inside `--readChains`; `docs/part3/example_post.py`'s `findSmallestInterval()` overwrites `val = integral` unconditionally, returning the wrong HPD coverage!
4. **Prior-bound sensitivity & `flatParam` omission:** Setting `rMax` too small truncates the posterior (low bias); too large degrades acceptance / biases upward. Omitting `flatParam` + `--X-assign-flatParam-prior` leaves `rateParam`/`_norm` without priors. Bayesian methods cannot handle `RooMultiPdf` discrete profiling (guarded since `v10.6.1` PR #1244).

*Detailed sources:* [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.7.6), [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.8, §3.4), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§4.8).

---

### 4.4 Point Estimation, Profile Intervals, Pulls, Impacts, Breakdowns & Minimization Mechanics

#### Textbook / Paper Definition
1. **Hessian / Fisher covariance (`arXiv:2404.06614v2` Eq. 40, corrected for missing square root!):**
   $$H_{ij} = \left.\frac{\partial^2 (-\ln\mathcal{L})}{\partial\Phi_i \partial\Phi_j}\right|_{\vec{\Phi}=\hat{\vec{\Phi}}}, \qquad V = H^{-1}, \qquad \Delta\Phi_k = \sqrt{V_{kk}}.$$
   *(Note: Both `arXiv:2404.06614v2` Eq. 40 writing $\Delta\nu_k = H^{-1}_{kk}$ and `docs/what_combine_does/fitting_concepts.md:145` writing $(\partial^2\mathcal{L}/\partial\mu_i^2)^{-2}$ are verified documentation errors!)*
2. **Profile-likelihood confidence intervals (Minos / `MultiDimFit --algo singles` / `--robustFit 1`):**
   Solve $-\ln\lambda(\mu_i^{\pm}) = \frac{1}{2} F^{-1}_{\chi^2_1}(1-\alpha)$ individually per parameter (profiling all other floating parameters), or $-2\ln\lambda(\vec{\mu}) = F^{-1}_{\chi^2_d}(1-\alpha)$ for $d$-dimensional joint contours (`cross`, `contour2d`, `grid`).
3. **Exact profile-likelihood nuisance impacts (`MultiDimFit --algo impact`, `arXiv:2404.06614v2` Eq. 42):**
   With 68% post-fit interval $[\hat{\nu}_k - \sigma_{\nu_k}^-,\, \hat{\nu}_k + \sigma_{\nu_k}^+]$:
   $$\Delta\mu_k^{\pm} = \hat{\mu}\bigl(\nu_k = \hat{\nu}_k \pm \sigma_{\nu_k}^{\pm}\bigr) - \hat{\mu}.$$
4. **Sequential uncertainty breakdown by nuisance groups (`plot1DScan.py --breakdown`):**
   Starting from a post-fit global-minimum snapshot (`--saveWorkspace` → `--snapshotName MultiDimFit`), sequentially freeze groups $\mathcal{G}_1, \dots, \mathcal{G}_K$, then `allConstrainedNuisances` (leaving unconstrained data-driven `rateParam`/`flatParam` in "stat"!):
   $$\sigma_{\mathcal{G}_m}^{\pm} = \sqrt{(\sigma_{m-1}^{\pm})^2 - (\sigma_m^{\pm})^2}, \qquad (\sigma_0^{\pm})^2 = \sum_{m=1}^{K}(\sigma_{\mathcal{G}_m}^{\pm})^2 + (\sigma_{\mathrm{rest}}^{\pm})^2 + (\sigma_{\mathrm{stat}}^{\pm})^2.$$
   **Caveat:** Not invariant under permutations of the freezing order whenever inter-group correlations exist in $V$; radicand turns negative if a frozen scan discovers a deeper local minimum than the snapshot.
5. **Standardized nuisance pulls (Demortier & Lyons, CDF Note 5776; `arXiv:2404.06614v2` Eq. 41):**
   For pre-fit $\nu_I \pm \sigma_I$ and post-fit $\hat{\nu} \pm \sigma$:
   $$p_{\mathrm{diff}} = \frac{\hat{\nu} - \nu_I}{\sqrt{\sigma_I^2 - \sigma^2}} \qquad \bigl(\sim \mathcal{N}(0, 1) \text{ in the Gaussian limit where } \sigma^{-2} = \sigma_D^{-2} + \sigma_I^{-2}\bigr).$$

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats

##### 1. Exact Origin of the `0.494473` vs. `0.500000` Error-Level Split (`FitterAlgoBase.cc:242–246`, `CascadeMinimizer.cc:257–355`)
`FitterAlgoBase::doFit()` explicitly sets Minuit's error level to exact **68.00% CL** rather than $1\sigma$ (**68.2689% CL**):

$$\Delta_{68}(1) = \frac{1}{2} F^{-1}_{\chi^2_1}(0.68) = 0.4944731145\ldots \quad \neq \quad 0.5000000000 = \frac{1}{2} F^{-1}_{\chi^2_1}\!\bigl(\operatorname{erf}(1/\sqrt{2})\bigr).$$

However, on the default `combine` backend (`CachingSimNLL`) with analytic BB active, `CascadeMinimizer::improve()`, `hesse()`, and `minos()` unconditionally call `remakeMinimizer()`, creating a fresh `RooMinimizer` whose error level **silently resets to RooFit's `0.5`**—even on datacards with *no* `autoMCStats`! Disabling analytic BB (`--X-rtd MINIMIZER_no_analytic`) or selecting any non-`combine` `--nllbackend` skips `remakeMinimizer()`, retaining `0.494473`:

| Runtime Configuration | `doFit` Minimizer `UP` | `Hesse` Covariance Scale | `Minos` Crossing $\Delta\mathrm{NLL}$ | `--robustFit 1` Crossing $\Delta\mathrm{NLL}$ |
| :--- | :---: | :---: | :---: | :---: |
| `--nllbackend combine` (default) | **`0.500000`** *(reset)* | $1.0000\times$ (`0.5`) | **`0.500000`** (68.27% CL) | **`0.494473`** (68.00% CL; $0.55\%$ narrower) |
| `--nllbackend combine --X-rtd MINIMIZER_no_analytic` | **`0.494473`** *(kept)* | **$0.9889\times$** (−1.1% cov, −0.55% $\sigma$) | **`0.494473`** (68.00% CL) | **`0.494473`** (68.00% CL) |
| `--nllbackend cpu\|codegen\|legacy` (`v11.1.0` & `main`) | **`0.494473`** *(kept)* | **$0.9889\times$** | **`0.494473`** (68.00% CL) | **`0.494473`** (68.00% CL) |

##### 2. `CascadeMinimizer`, `--robustFit 1` & `RobustHesse` Traps
- **Coarse defaults & bugs (`src/CascadeMinimizer.cc`):** Default `Minuit2`/`Migrad`, **`--cminDefaultMinimizerStrategy 1`** (IR-05), **`--cminDefaultMinimizerTolerance 0.1`** (leaving $\hat{r}$ up to $\sim 5\times 10^{-4}$ from the true minimum!). Bugs: `improve()` clobbers `strategy_` with `DefaultStrategy()` (`L115`), breaking `--setRobustFitStrategy`; `--cminSetZeroPoint 0` is permanently ignored (`L782`); `--cminPreScan` and `--cminSingleNuisFit` are dead options; unrecognized minimizer names call **`exit(0)`** (`L790, 823, 832`); `hesse()` returns `iret != 1`, treating error codes `-1, 2, 3, 4` as success (`L340`).
- **`runtimedef::get(const char*)` pointer-cache bug (`src/ProfilingTools.cc:43–71`):** `runtimedef::set()` never invalidates the pointer-keyed cache `defines_`; `FitterAlgoBase.cc:319, 325` uses the `const char*` overload for `MINIMIZER_no_analytic`, freezing its value after first call.
- **`--robustFit 1` crossing search (`FitterAlgoBase.cc:318–685`):** Default `findCrossing()` has a dimensionally wrong interpolation formula at `L470` (omitting `* rInc`) and fails completely when zero floating nuisances exist (falling back to bound distances `[rMin - rHat, rMax - rHat]`). `--X-rtd FITTER_NEW_CROSSING_ALGO=1` stops as soon as `|nll - target| < minTol` (`0.1` default!), producing endpoints up to `0.1` off the crossing!
- **`RobustHesse` (`src/RobustHesse.cc`):** Calibrates per-parameter finite-difference steps to $\Delta\mathrm{NLL} \in [0.095, 0.105]$, evaluates 3-point Vandermonde stencils (bug at `L124`: `closeToHi` adds `+1E-7` pushing probes outside upper bound!), iteratively removes up to `20` non-POI parameters with largest squared component in negative Hessian eigenvectors, reinserts dropped parameters with `error = 0` / variance `1e-100`, and forces `FitDiagnostics` to overwrite `loErr`/`hiErr` with distance-to-bounds (because `RobustHesse` leaves Minos `asymError == 0`).

##### 3. `FitDiagnostics`, `MultiDimFit` & `diffNuisances.py` Traps
- **Quadruple bug in `--pullDef compatAsym` (`python/calculate_pulls.py:24–28`):** Computes `1.0 / sx0 * sx0` ($= 1.0$ always!), squares variance `sxo` again inside `sqrt(sx^2 + sxo^2)`, omits `/ (sx*sx)` on `x`, and evaluates `x - xo` with zero CI tests—**never trust `compatAsym`!**
- **Wrong approximate impact & broken lower error in `test/diffNuisances.py`:** `L409` computes $\hat{\sigma}_\theta \cdot \rho(r,\theta) \cdot \hat{\sigma}_r = \mathrm{Cov}(r, \theta)$ instead of $\rho(r,\theta)\hat{\sigma}_r$ (double-counting constraint $\hat{\sigma}_\theta$ and giving wrong units for non-unit nuisances); `L288` checks `nuis_x.getErrorLo() > 0` (always false since RooFit stores negative lower errors, silently discarding asymmetric lower errors!); `L160` has a live `TypeError` on invalid `--sortBy`.
- **`FitDiagnostics` covariance/shape resampling (`src/FitDiagnostics.cc:361, 484, 511–512, 933–1073`):** Uses $1/N_{\mathrm{toys}}$ (default `200`) centered on MLE $\hat{x}_i$ (not toy mean $\bar{X}_i$) for `total_covar` and `overall_total_covar`; `covQual < 3` on `fit_b` mutates `saveWithUncertainties_ = false`, silently disabling uncertainties on `shapes_fit_s`; `covariance_fit_s/b` (`--plots`) are actually **correlation** histograms; directory is named `shapes_fit_s` (not `shapes_fit_sb` as docs state); signal-only channel segfaults at `L857`; `autoMCStats` pre-fit shapes shift $\sim 2\times 10^{-5}$ from card rates due to `TH1F` `createHistogram` + `CropUnderflows`.
- **`MultiDimFit` & `plot1DScan.py` traps:** `--algo impact` freezes `poiVars_[i]` and never unfreezes it across multiple `-P` targets (`MultiDimFit.cc:549`) and lacks the zero-error fallback (`L540–555`, emitting `0.000/0.000`); `--algo stitch2d` is a commented-out no-op; `plot1DScan.py:67–69, 198` silently prints scan edges `[x_min, x_max]` as the 68% error whenever $2\Delta\mathrm{NLL}$ never crosses `1.0`!

*Detailed sources:* [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.4–2.5, §4.4–4.6), [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.1, §4.1), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§3.1–3.5, §4.4–4.5), [audit_report.md](audit_report.md) (§2.1 IR-05, §2.3 Bugs #7–10, #12–13).

---

### 4.5 Look-Elsewhere Effect (Global Significance)

#### Textbook / Paper Definition
In a search over an unknown location parameter (e.g., resonance mass $m \in [L, U]$), $m$ is unidentifiable under $H_0$ ($\mu = 0$), violating Wilks' regularity conditions. For the global test statistic $q(\hat{m}) = \max_{m \in [L, U]} q(m)$ of a $\chi^2_s$ random process, Davies (1987) and Gross & Vitells (EPJC 70 (2010) 525, `arXiv:1005.1891v3` Eqs. 1–12) bound the global tail probability via expected upcrossings $\langle N(c_0)\rangle$ of a low reference level $c_0$:

$$P\bigl(q(\hat{m}) > c\bigr) \le P(\chi^2_s > c) + \langle N(c_0)\rangle \left(\frac{c}{c_0}\right)^{(s-1)/2} e^{-(c - c_0)/2}.$$

- **One-sided $q_0(m)$ resonance search ($s = 1$):** Counting upcrossings $N_{q_0}(c_0)$ directly on the one-sided curve $q_0(m)$ (or $Z_0(m) = \sqrt{q_0(m)}$ above $Z_0 = \sqrt{c_0}$, or $\hat{\mu}$ zero-upcrossings at $c_0 = 0$) already halves the two-sided $\chi^2_1$ upcrossing rate ($\langle N_{q_0}(c_0)\rangle = \frac{1}{2}\langle N_{\chi^2_1}(c_0)\rangle$), giving **without an extra factor of $1/2$**:
  $$p_{\mathrm{global}} \le p_{\mathrm{local}} + \langle N_{q_0}(c_0)\rangle\, e^{-(c - c_0)/2} = p_{\mathrm{local}} + \langle N_{Z_0}(Z_0)\rangle\, e^{-(Z_{\max}^2 - Z_0^2)/2}.$$
- **Asymptotic trial-factor scaling ($s = 1$):** In terms of the effective number of independent search windows $\mathcal{N}$,
  $$\mathrm{trial\#} = \frac{p_{\mathrm{global}}}{p_{\mathrm{local}}} \approx 1 + \sqrt{\frac{\pi}{2}}\,\mathcal{N}\, Z_{\mathrm{local}},$$
  growing **linearly** with both $\mathcal{N}$ and $Z_{\mathrm{local}}$.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
- Combine has **no native `-M` method** for LEE. Users must scan mass points externally with `Significance` on $\sim 100$ background-only toys (`--toysFrequentist`) or use `test/leeFromUpcrossings.py`.
- **`test/leeFromUpcrossings.py` traps:** Reads a *single* `TGraph` (if run on observed data, estimates $\langle N(c_0)\rangle \approx N_{\mathrm{obs}} \pm \sqrt{N_{\mathrm{obs}}}$ with huge variance and **upward signal bias**!). In `v11.1.0`, the script hardcoded mass window `(0, 999)` (silently dropping $m > 999$ GeV!), never called `graph.Sort()`, and indexed `graphUp` with `range(n)` instead of `range(n2)`—all three bugs fixed on **`main`** (`7252f69`, `e9af8b1`, `6426692`).
- Breaks at low counts (non-$\chi^2_1$ local tails) and in $\ge 2$D parameter scans (e.g., mass + width, requiring the 2D Euler characteristic of Vitells & Gross 2011).

*Detailed sources:* [modules/01_statistical_foundations.md](modules/01_statistical_foundations.md) (§2.7.4), [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.6), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (Deep Dive 2.7), [audit_report.md](audit_report.md) (§2.2 #18, §3 Ticket `[10]`).

---

## 5. Specialized Statistical Methods

### 5.1 Discrete Profiling (`RooMultiPdf` Envelope Method)

#### Textbook / Paper Definition
Formulated by Dauncey, Kenzie, Wardle, and Davies (JINST 10 (2015) P04015, `arXiv:1408.6865v5`), discrete profiling treats the choice of background functional family $k \in \{0, \dots, M-1\}$ (with $N_{\mathrm{par},k}$ free parameters $\vec{\beta}_k$) as a discrete nuisance parameter (`RooCategory`, declared `<cat> discrete`). To prevent higher-order nested functions from dominating unpenalized profiling, each branch receives a linear complexity penalty $c\, N_{\mathrm{par},k}$ on $-2\ln\mathcal{L}$ (i.e., $c_{\mathrm{NLL}} N_{\mathrm{par},k}$ on $\mathrm{NLL}$, where `cFactor` $= c_{\mathrm{NLL}} = c/2$):

$$\tilde{\Lambda}_{\mathrm{env}}(\mu) = \min_{k \in \{0, \dots, M-1\}} \left[\min_{\vec{\nu},\, \vec{\beta}_k} \bigl(-2\ln\mathcal{L}(\mu, \vec{\nu}, \vec{\beta}_k, k)\bigr) + 2 c_{\mathrm{NLL}}\, N_{\mathrm{par},k}\right], \qquad \Delta\tilde{\Lambda}(\mu) = \tilde{\Lambda}_{\mathrm{env}}(\mu) - \min_{\mu'} \tilde{\Lambda}_{\mathrm{env}}(\mu').$$

| Scheme (`RooMultiPdf::PenaltyScheme`) | `cFactor` ($c_{\mathrm{NLL}}$ on NLL) | $c = 2 c_{\mathrm{NLL}}$ (on $-2\ln\mathcal{L}$) | Statistical Behavior (`arXiv:1408.6865v5` §4) |
| :--- | :---: | :---: | :--- |
| **`RooMultiPdf::PVAL`** *(default)* | **`0.5`** | **`1.0`** | Approximate $\chi^2$ $p$-value equivalence; best bias/coverage balance; works identically for binned & unbinned fits. |
| **`RooMultiPdf::AIC`** | `1.0` | `2.0` | Akaike Information Criterion; tends to over-penalize complex truths and undercover. |
| Custom `setCorrectionFactor(p)` | $p$ | $2p$ | Stable for $p \ge 0.25$ ($c \ge 0.5$); optimal $c$ decreases as sample size $N \to \infty$ (no universal sample-size-invariant optimum!). |

**Key structural properties:**
- **Non-differentiable cusps:** $\tilde{\Lambda}_{\mathrm{env}}(\mu)$ has discontinuous first derivatives wherever the winning index $k^*(\mu)$ switches; local derivative estimators (`Hesse`, `Minos`) inspect only the winning branch $k^*(\hat{\mu})$ and **completely ignore** the discrete uncertainty! Intervals must come from full scans (`MultiDimFit --algo grid` or `--robustFit 1`).
- **No double-counting & automatic pruning:** Duplicate or poorly fitting families do not inflate uncertainties.
- **Multi-category factorization:** At fixed $(\mu, \vec{\nu}_{\mathrm{shared}})$, penalized NLL decouples additively across $C$ channels, reducing per-iteration discrete search from $\prod_c M_c$ to $\sum_c M_c$ via block coordinate descent.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **Penalty frozen at construction & includes observables (`src/CachingMultiPdf.cc:31–35`):** `RooMultiPdf` stores `n_i = pdf->getVariables()->selectByAttrib("Constant", false)->size()` as immutable `RooConstVar`s in its constructor. Consequently: (a) non-constant **observables** are counted in $n_i$ (shifting absolute $2\mathrm{NLL}$ by $+2 c_{\mathrm{NLL}} n_{\mathrm{obs}}$, canceling in differences only if all PDFs share observables); (b) freezing a shape parameter at runtime via `--freezeParameters` **does NOT reduce** that PDF's penalty! (Also leaves `fIndex` uninitialized before `_oldIndex = fIndex` at `L38`.)
2. **Coordinate descent vs. "all combinations" (`src/CascadeMinimizer.cc:472–714`):**
   - Default `iterativeMinimize()` runs at most **15** outer coordinate-descent iterations stopping at `--cminDiscreteMinTol` (`0.001`). Not guaranteed to reach the global discrete minimum under strong cross-channel nuisance correlations.
   - `--cminRunAllDiscreteCombinations` (`multipleMinimize()`) does **NOT** actually test all combinations when $C > 1$: Mode 1 prunes any index with $\mathrm{NLL} > \mathrm{minimumNLL} + 5$ ($\Delta(2\mathrm{NLL}) > 10$, hardcoded `maxDeviation = 5`) before Mode 2 enumerates the remaining Cartesian product!
3. **Hidden `MINIMIZER_no_analytic = 1` override (`CascadeMinimizer.cc:534–538`):** `multipleMinimize()` silently sets `MINIMIZER_no_analytic = 1` and `DefaultStrategy(0)` during sweeps (restoring them afterward).
4. **Coupled runtime defines:** `--X-rtd MINIMIZER_multiMin_maskChannels=<1|2>` is **silently ignored** unless `--X-rtd MINIMIZER_freezeDisassociatedParams=1` is also enabled (`CascadeMinimizer.cc:519`). In `v11.1.0` it works only on `CachingSimNLL`; on `main` (`cf375fc`) it extends to `SimNLLBase`/`ChannelSumNLL` (IR-17).
5. **Absolute envelope plotting:** Comparing fixed-`pdf_index` scans against the floating envelope requires `--saveNLL --X-rtd REMOVE_CONSTANT_ZERO_POINT=1`.
6. **ROOT $\ge 6.37$ transition & AD restriction (`interface/RooMultiPdfCombine.h`, `src/Combine.cc:1276–1294`):** For ROOT $\ge 6.37$, Combine delegates to upstream `<RooMultiPdf.h>` (external repo—see §6.3). `--nllbackend cpu|codegen` rejects `RooMultiPdf` on ROOT $< 6.38$. On `main`, `ConstantCategoriesGuard` (`3e5668a`) keeps `RooCategory` indices constant during continuous minimizer passes, and `f5895f9` stops `freezeDisassociatedParams` from unfreezing user-frozen parameters.

*Detailed sources:* [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.2, §3.3.2, §4.2), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.5), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (Deep Dive 2.5), [audit_report.md](audit_report.md) (§2.1 IR-17, §6).

---

### 5.2 Goodness-of-Fit (`saturated`, `KS`, `AD`)

#### Textbook / Paper Definition
All three algorithms in `-M GoodnessOfFit` are one-sample tests calibrated by Monte Carlo toys (`-t N`), yielding $p = \int_{t_{\mathrm{obs}}}^{\infty} f(t)\,\mathrm{d}t$:

1. **Baker–Cousins Saturated Likelihood Ratio (`--algorithm saturated`; Baker & Cousins NIM 221 (1984) 437; `arXiv:2404.06614v2` Eq. 38):**
   Constructs a saturated model $\mathcal{L}_S$ setting every bin's expected count equal to its observed count $n_{cb}$:
   $$t_{\mathrm{sat}}^{\mathrm{textbook}} = -2\ln\frac{\mathcal{L}(\hat{\vec{\mu}}, \hat{\vec{\nu}})}{\mathcal{L}_S} = 2\sum_{c,b} \left[ n_{cb}^{\mathrm{exp}}(\hat{\vec{\mu}}, \hat{\vec{\nu}}) - n_{cb} + n_{cb}\ln\frac{n_{cb}}{n_{cb}^{\mathrm{exp}}(\hat{\vec{\mu}}, \hat{\vec{\nu}})} \right] \qquad (0\ln 0 \equiv 0).$$
   Asymptotically $\chi^2_{N_{\mathrm{bins}} - N_{\mathrm{free}}}$ **only** for unweighted integer Poisson counts with large bin yields and no active external constraints.
2. **Kolmogorov–Smirnov (`--algorithm KS`):**
   $$D_c = \max_{i} \left\lvert F_{\mathrm{emp},c}(x_i^+) - F_{\mathcal{M},c}(x_i^+) \right\rvert.$$
3. **Anderson–Darling (`--algorithm AD`; Demortier, CDF/ANAL/JET/CDFR/3419):**
   $$A_c^2 = N_c \sum_{i:\, 0 < F_{\mathcal{M},c}(x_i^+) < 1} \frac{\left[F_{\mathrm{emp},c}(x_i^+) - F_{\mathcal{M},c}(x_i^+)\right]^2}{F_{\mathcal{M},c}(x_i^+)\bigl[1 - F_{\mathcal{M},c}(x_i^+)\bigr]} \Delta F_{\mathcal{M},c,i}, \qquad \Delta F_{\mathcal{M},c,i} = F_{\mathcal{M},c}(x_i^+) - F_{\mathcal{M},c}(x_{i-1}^+).$$

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats (`src/GoodnessOfFit.cc`)
1. **Combine's `saturated` statistic INCLUDES and minimizes auxiliary constraints (`GoodnessOfFit.cc:159–232`):**
   Combine attaches the original `constraints` PDFs to $\mathcal{L}_S$, minimizes **both** `nominal_nll` and `saturated_nll` under identical bounds/freezes, calls `clearConstantZeroPoint()` on both, and returns:
   $$t_{\mathrm{sat}}^{\mathrm{Combine}} = 2\Bigl[\mathrm{NLL}_{\mathrm{nominal}}(\hat{\vec{\mu}}, \hat{\vec{\nu}}) - \mathrm{NLL}_{\mathrm{saturated}}(\hat{\vec{\nu}}_{\mathrm{sat}})\Bigr] = 2\sum_{c,b}\left[n_{cb}^{\mathrm{exp}} - n_{cb} + n_{cb}\ln\frac{n_{cb}}{n_{cb}^{\mathrm{exp}}}\right] + \Delta\bigl(-2\ln\mathcal{L}_{\mathrm{aux}}\bigr).$$
   Consequence: (a) a nuisance frozen away from its global observable or capped by a bound contributes identically to both NLLs and **cancels**; (b) a floating nuisance pulled to $\hat{\nu}_k$ adds its pull $\chi^2$ ($\hat{\nu}_k^2$ for unit Gaussian) to $t_{\mathrm{sat}}$; (c) naive $\chi^2$ tables are invalid—**always** calibrate with `-t N --toysFrequentist`!
2. **Zero-nuisance model edge case (`GoodnessOfFit.cc:215`, `CachingNLL.cc:971, 1124`):** With zero constrained nuisances, `saturated_nll` has 0 floating parameters yet still invokes Minuit, and `CachingSimNLL` drops zero-weight bins (`factorizedPdf_ = nullptr`).
3. **Silent auto-binning of unbinned data (`GoodnessOfFit.cc:447`):** Calling `--algorithm saturated` on an unbinned `RooDataSet` silently quantizes it to a `RooDataHist` using RooFit's default binning (100 bins), making $t_{\mathrm{sat}}$ dependent on an invisible bin count.
4. **Multi-channel KS sums instead of taking max (`GoodnessOfFit.cc:305, 438`):** Computes $t_{\mathrm{KS}} = \sum_{c=1}^{N_{\mathrm{cat}}} D_c$ (`max_element` is literally commented out at `L438`!) and $t_{\mathrm{AD}} = \sum_{c} A_c^2$. Empty channels ($N_c = 0$) return `-1`, which gets summed directly into total `limit`!
5. **Two critical `v11.1.0` KS/AD bugs fixed on `main`:**
   - Commit `53243d9`: `v11.1.0` assumed `data.split()` preserves `binNames_` index order, corrupting multi-channel KS/AD branch assignment; `main` matches by category name.
   - Commit `5c37300`: `v11.1.0` AD divided by `0` (`NaN`) when observed data fell in a bin with $F_{\mathcal{M}} = 0$; `main` returns $+\infty$.
6. **Channel-masked GoF:** Supports `--setParametersForFit mask_SR=1 --setParametersForEval mask_SR=0` to fit parameters in CRs and evaluate GoF across all regions. Note CLI option is `--algorithm` (required, no default; `--algo` works only via Boost prefix matching).

*Detailed sources:* [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.6, §4.10), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§4.6), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (Deep Dive 2.6).

---

### 5.3 Channel Compatibility Check (`ChannelCompatibilityCheck`)

#### Textbook / Paper Definition
Tests whether $M$ individual channels (or channel groups specified by `-g`) share a common signal strength $r$ against an alternate model with independent per-channel/group signal strengths $\{r_1, \dots, r_M\}$ while keeping all nuisance parameters $\vec{\nu}$ shared and correlated (`arXiv:2404.06614v2` Eq. 39):

$$t_{\mathrm{CCC}} = -2\ln\frac{\mathcal{L}(\hat{r}, \hat{\vec{\nu}})}{\mathcal{L}(\hat{r}_1, \dots, \hat{r}_M, \hat{\vec{\nu}}')} = 2\Bigl(\mathrm{NLL}_{\mathrm{nominal}} - \mathrm{NLL}_{\mathrm{alternate}}\Bigr).$$

Under regularity conditions (unbounded $r_i$, large counts), $t_{\mathrm{CCC}} \sim \chi^2_{M-1}$ (or $\chi^2_M$ when nominal $r$ is fixed via `--fixedSignalStrength`).

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats (`src/ChannelCompatibilityCheck.cc`)
1. **Inherits `FitterAlgoBase`:** Strips `optimizeBounds` Gaussian bounds during both fits.
2. **Positivity boundary distortion:** Default $r_i \ge 0$ distorts the null distribution away from $\chi^2_{M-1}$ when true $r$ is near $0$; passing negative `--rMin` restores $\chi^2$-likeness at the risk of negative expected bin yields in low-background channels.
3. **`v11.1.0` channel-mask & extra-constraint drop bug (fixed on `main`):** When cloning `RooSimultaneous` via `RooCustomizer` into `newsim`, `v11.1.0` forgot to copy `RooSimultaneousOpt::extraConstraints()` and `channelMasks()`, silently dropping `autoMCStats`/extra constraints and channel masks in the alternate fit! Fixed on `main` alongside `SimNLLBase` generalization.

*Detailed sources:* [modules/04_core_methods_and_cli.md](modules/04_core_methods_and_cli.md) (§2.7, §4.10), [audits/02_fitter_minimizer_methods_internals.md](audits/02_fitter_minimizer_methods_internals.md) (§4.7).

---

### 5.4 Unfolding & Tikhonov Regularization (`multiSignalModel` + `constr`)

#### Textbook / Paper Definition
Forward-folding / likelihood unfolding models $N_R$ reconstructed bins from $N_G$ generator-level truth bins ($N_R \ge N_G$) via a response probability matrix $\tilde{R}_{ji} = P(\text{reco } j \mid \text{gen } i)\,\varepsilon_i$ and reference MC truth yields $x_{\mathrm{MC},i}$ (`docs/part3/regularisation.md`):

$$y_{\mathrm{exp},j}(\vec{\mu}, \vec{\nu}) = \sum_{i=1}^{N_G} R_{ji}(\vec{\nu})\,\mu_i + b_j(\vec{\nu}), \qquad R_{ji} = \tilde{R}_{ji}\, x_{\mathrm{MC},i}, \qquad \mu_i = \frac{x_{\mathrm{true},i}}{x_{\mathrm{MC},i}}.$$

Each truth bin $i$ is a separate signal process scaled by its own POI `r_Bin<i>` (`-P PhysicsModel:multiSignalModel`). To damp oscillatory anti-correlations when $\mathbf{R}$ is ill-conditioned, Tikhonov regularization appends a quadratic penalty to $-2\ln\mathcal{L}$:

$$-2\ln\mathcal{L}_{\mathrm{reg}}(\vec{\mu}, \vec{\nu}) = -2\ln\mathcal{L}(\vec{\mu}, \vec{\nu}) + \tau \|\mathbf{A}\mathbf{v}(\vec{\mu})\|_2^2, \qquad \tau = \frac{1}{\delta^2} \iff \delta = \frac{1}{\sqrt{\tau}},$$

implemented per row $k$ via the `constr` directive adding $\mathcal{N}(0 \mid f_k(\vec{\mu}), \delta) \implies -2\ln\mathcal{N} = f_k(\vec{\mu})^2 / \delta^2 + \mathrm{const}$:
1. **SVD-style curvature regularization (Höcker & Kartvelishvili, NIM A 372 (1996) 469):** Acts on signal-strength ratios $\mathbf{v}(\vec{\mu}) = \vec{\mu}$ with interior second-difference rows:
   $$P_{\mathrm{SVD}}(\vec{\mu}) = \frac{1}{\delta^2} \sum_{i=1}^{N_G - 2} \bigl(\mu_{i-1} - 2\mu_i + \mu_{i+1}\bigr)^2.$$
   Nullspace contains constants and linear tilts ($\mu_i = a + b\,i$), so overall normalization and slope relative to MC are unpenalized.
2. **TUnfold-style bias-difference regularization (Schmitt, JINST 7 (2012) T10003):** Acts on absolute yield differences from MC, $\mathbf{v}(\vec{\mu}) = (\vec{\mu} - \mathbf{1}) \odot \mathbf{N}_{\mathrm{MC}}$:
   $$P_{\mathrm{TUnfold}}(\vec{\mu}) = \frac{1}{\delta^2} \sum_{i=1}^{N_G - 2} \Bigl[(\mu_{i-1} - 1)N_{\mathrm{MC},i-1} - 2(\mu_i - 1)N_{\mathrm{MC},i} + (\mu_{i+1} - 1)N_{\mathrm{MC},i+1}\Bigr]^2.$$
3. **Regularization-strength ($\delta$) selection criteria (CMS Statistics Committee):**
   - **L-curve:** Plot $\log P(\hat{\vec{\mu}}(\tau))$ vs. $\log(-2\ln\mathcal{L}(\hat{\vec{\mu}}(\tau)))$ and select maximum curvature.
   - **Minimum average global correlation coefficient (GCC):** From the post-fit POI covariance matrix $\mathbf{V}$, minimize:
     $$\rho_{\mathrm{avg}}(\delta) = \frac{1}{N_G} \sum_{i=1}^{N_G} \rho_i, \qquad \rho_i = \sqrt{1 - \frac{1}{V_{ii}\, (V^{-1})_{ii}}}.$$
   - **Mandatory toy bias & coverage tests** across injected alternative truth spectra.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **`constr` workspace wiring (`python/ModelTools.py:587–638, 819–824`):** Creates `Gaussian::<n>_Pdf(<n>_In[0.], RooFormulaVar::<n>_Func(formula, deps), sigma)`. `<n>` is excluded from `nuisances` and `<n>_In` is **excluded from `globalObservables`**—which is **desirable** during frequentist toys (keeping the Tikhonov penalty anchored at `0`), **but** creates a subtle trap in `FitDiagnostics` pre-fit constraint fits (`simNuisancePdf`): because `<n>_Pdf` IS in `nuisancePdf` and depends on POIs (not frozen by `nuisFrozenForPrefit`), POIs float unconstrainedly in the rank-deficient nullspace of $\mathbf{A}$ during `nuisances_prefit_res`!
2. **Swapped-index erratum in BOTH `docs/part3/regularisation.md:124` and `arXiv:2404.06614v2` L1559:** Both write `@0-2*@2+@1 r_Bin0,r_Bin1,r_Bin2` (computing $r_0 + r_1 - 2r_2$ instead of $r_0 - 2r_1 + r_2$!). Always write `@0-2*@1+@2`.
3. **TUnfold yield-definition subtlety (`regularisation.md:152`):** Sums `shapeSig_GenBin<i>_RecoBin<j>__norm` over reco bins, giving the *efficiency-folded* reco yield $\varepsilon_i x_{\mathrm{MC},i}$ rather than pre-efficiency truth yield $x_{\mathrm{MC},i}$ (and depends on bin widths if bins are non-uniform).
4. **Fragile `constr` auto-dependency regex (`ModelTools.py:607–615`):** Omitting the explicit `{deps}` list breaks on scientific notation (`1e-3`), `@0` syntax, or any math function other than `TMath::Exp`.
5. **No built-in $\delta$ optimization:** Combine implements neither L-curve nor $\rho_{\mathrm{avg}}$; users must make $\delta$ a named `delta[0.03]` parameter and script external scans via `MultiDimFit --saveFitResult --setParameters delta=...`.

*Detailed sources:* [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.4, §3.4, §4.4), [audits/01_parser_model_morphing_internals.md](audits/01_parser_model_morphing_internals.md) (§2.6 #3), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (§0.5 Errata).

---

### 5.5 Simplified Likelihoods (SLv1 & SLv2)

#### Textbook / Paper Definition
Compresses a $P$-bin counting likelihood with $N \ge P$ correlated elementary nuisances into $P$ bin-level background nuisance parameters $\vec{\theta} = (\theta_1, \dots, \theta_P)^T$ for fast external reinterpretation (`CMS-NOTE-2017-001`; Buckley, Citron, Fichet, Kraml, Waltenberger, Wardle, JHEP 04 (2019) 064, `arXiv:1809.05548v2`):

1. **SLv1 — Leading-Order Gaussian Covariance (`CMS-NOTE-2017-001`):**
   $$\mathcal{L}_{\mathrm{SLv1}}(\vec{\alpha}, \vec{\theta}) = \prod_{I=1}^{P} \mathrm{Pois}\!\left(n_I^{\mathrm{obs}} \;\middle|\; n_{s,I}(\vec{\alpha}) + m_{1,I} + \theta_I\right) \cdot \frac{\exp\!\left(-\frac{1}{2}\vec{\theta}^T \mathbf{V}^{-1}\vec{\theta}\right)}{\sqrt{(2\pi)^P \det\mathbf{V}}},$$
   where $m_{1,I}$ is the expected background yield and $V_{IJ} = m_{2,IJ}$ is the $P \times P$ background covariance matrix. Fails in low-count skewed bins because Gaussian shifts allow **unphysical negative expected yields** and ignore positive log-normal/`gmN` skewness.

2. **SLv2 — Next-to-Leading-Order Skewed Quadratic Expansion (`arXiv:1809.05548v2` Eqs. 3–12):**
   Retaining diagonal central third moments $m_{3,I} = \mathbb{E}[(\hat{n}_I - m_{1,I})^3]$ (neglecting off-diagonal skewness tensor $m_{3,IJK}$), maps correlated unit-variance Gaussians $\vec{\theta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\rho})$ ($\rho_{II} = 1$) to bin yields via a **quadratic** expansion:
   $$\mathcal{L}_{\mathrm{SLv2}}(\vec{\alpha}, \vec{\theta}) = \prod_{I=1}^{P} \mathrm{Pois}\!\left(n_I^{\mathrm{obs}} \;\middle|\; n_{s,I}(\vec{\alpha}) + a_I + b_I \theta_I + c_I \theta_I^2\right) \cdot \frac{\exp\!\left(-\frac{1}{2}\vec{\theta}^T \boldsymbol{\rho}^{-1}\vec{\theta}\right)}{\sqrt{(2\pi)^P \det\boldsymbol{\rho}}}.$$
   - **Forward moment identities (Isserlis'/Wick's theorem):**
     $$m_{1,I} = a_I + c_I, \qquad m_{2,IJ} = b_I b_J \rho_{IJ} + 2 c_I c_J \rho_{IJ}^2, \qquad m_{3,I} = 6 b_I^2 c_I + 8 c_I^3 = 6 m_{2,II} c_I - 4 c_I^3.$$
   - **Exact closed-form cubic inversion from $(m_{1,I}, m_{2,IJ}, m_{3,I})$ to $(a_I, b_I, c_I, \rho_{IJ})$:**
     $$c_I = -\operatorname{sgn}(m_{3,I})\sqrt{2 m_{2,II}}\,\cos\!\left(\frac{4\pi}{3} + \frac{1}{3}\phi_I\right), \qquad \phi_I = \arccos\!\left(\frac{|m_{3,I}|}{\sqrt{8 m_{2,II}^3}}\right) \equiv \arctan\!\left(\sqrt{\frac{8 m_{2,II}^3}{m_{3,I}^2} - 1}\right),$$
     $$b_I = \sqrt{m_{2,II} - 2 c_I^2}, \qquad a_I = m_{1,I} - c_I, \qquad \rho_{IJ} = \frac{\sqrt{(b_I b_J)^2 + 8 c_I c_J m_{2,IJ}} - b_I b_J}{4 c_I c_J} \xrightarrow{c_I c_J \to 0} \frac{m_{2,IJ}}{b_I b_J}.$$
     *(The $\arccos$ expression is algebraically identical to Eq. (9)'s $\arctan$ form while remaining numerically finite as $m_{3,I} \to 0$, recovering SLv1 smoothly with $c_I \to 0$.)*

   - **Hard mathematical breakdown boundaries:**
     1. **Skewness existence ceiling:** Real roots exist **iff**
        $$8 m_{2,II}^3 \ge m_{3,I}^2 \iff |\gamma_{1,I}| \equiv \frac{|m_{3,I}|}{m_{2,II}^{3/2}} \le 2\sqrt{2} \approx 2.8284$$
        (breached by a single log-normal at $\sigma \approx 0.69$ or a `gmN N` control region at $N \le 0.5$).
     2. **Artificial lower vertex pileup:** For $c_I > 0$, the parabola $a_I + b_I\theta_I + c_I\theta_I^2$ has a hard minimum $n_{\min,I} = a_I - b_I^2/(4c_I)$, creating an unphysical probability spike near the vertex under strong skewness.
     3. **Rank condition ($N_{\mathrm{syst}} \ge P$):** Fewer independent systematic sources than bins makes $m_{2,IJ}$ and $\boldsymbol{\rho}$ singular, requiring bin aggregation.
     4. **Neglected cross-terms:** Drops off-diagonal skewness $m_{3,IJK}$ and assumes signal-background systematic correlations are negligible.

#### Exact Combine `v11.1.0` (+ `main`) Implementation Caveats
1. **Native moment export in `FitDiagnostics` (`src/FitDiagnostics.cc:812, 941–1082`):** Passing `--saveShapes --saveWithUncertainties --saveOverallShapes --numToysForShapes N` writes `overall_total_covar` (MLE-centered) **and** sample-mean-centered `overall_total_M1`, `overall_total_M2`, and `overall_total_M3`:
   $$M_{1,i} = \frac{1}{N}\sum_{t=1}^N X_i^{(t)}, \qquad M_{2,ij} = \frac{1}{N}\sum_{t=1}^N X_i^{(t)} X_j^{(t)} - M_{1,i} M_{1,j}, \qquad M_{3,i} = \frac{1}{N}\sum_{t=1}^N \bigl(X_i^{(t)}\bigr)^3 - 3 M_{1,i}\left(\frac{1}{N}\sum_{t=1}^N \bigl(X_i^{(t)}\bigr)^2\right) + 2 M_{1,i}^3.$$
   - **Catastrophic cancellation trap:** The naive one-pass raw-moment expansion for $M_{3,i}$ loses $\sim 3\log_{10}(\bar{X}_i / \sigma_i)$ significant digits in high-yield bins!
   - **Centering inconsistency:** `overall_total_covar` is centered on MLE $\hat{x}_i$, whereas `overall_total_M1/M2/M3` are centered on toy mean $\bar{X}_i$.
   - **Density vs. yield scaling:** For `RooAbsPdf`/`RooDataHist` inputs, `FitDiagnostics` stores bin *densities* $X_i = Y_i/\Delta_i$; converting back to counts multiplies by $\Delta_i, \Delta_i\Delta_j, \Delta_i^3$ (`total_bin_width`).
   - **Sample-size requirement:** Combine's default `--numToysForShapes 200` is grossly inadequate for $M_3$ (2,500–10,000 toys required).
   - **Type A vs. Type B extraction:** Type A (CRs in datacard) masks SRs (`mask_SR=1`) and extracts from `shapes_fit_b`; Type B (SR-only) runs `--preFitValue 0` for background moments (`shapes_prefit`) plus a second `--preFitValue 1` run for signal yields.
2. **Broken official helper scripts in `v11.1.0` (`test/simplifiedLikelihoods/`):** `makeLHInputs.py` crashes under Python 3 (`.iteritems()`), closes `outFile` inside the `for whichFit` loop (`L353`), outputs all-zero aggregated `M1/M2/M3` without bin-width un-normalization, and parses `--config` as `store_true` instead of a filename; `convertSLRootToPython.py:80` crashes with `AttributeError` whenever `-t` (`M3`) is omitted!

*Detailed sources:* [modules/05_advanced_unfolding_simplified_lh.md](modules/05_advanced_unfolding_simplified_lh.md) (§2.5, §3.5, §4.4), [literature/01_combine_paper_and_foundations.md](literature/01_combine_paper_and_foundations.md) (Deep Dive 2.8), [audit_report.md](audit_report.md) (§2.2 #10, §4 M8).

---

## 6. Master Ledger of Official Errata, `v11.1.0` → `main` Deltas & Verification Boundaries

### 6.1 High-Severity Official Documentation & `arXiv:2404.06614v2` Errata

| # | Official Source | Published / Documented Claim | Verified Combine `v11.1.0` (+ `main`) Ground Truth |
| :---: | :--- | :--- | :--- |
| 1 | `arXiv:2404.06614v2` Eq. (20) | $\frac{1}{2\pi} e^{-(\nu_1-y_1)^2} e^{-(\nu_2-y_2)^2}$ | Missing factor of $\frac{1}{2}$ in both Gaussian exponents ($e^{-\frac{1}{2}(\nu-y)^2}$). |
| 2 | `arXiv:2404.06614v2` Eq. (40) & `fitting_concepts.md:145` | $\Delta\nu_k = H^{-1}_{kk}$ / $(\partial^2\mathcal{L}/\partial\mu_i^2)^{-2}$ | Missing square root & wrong derivative: $\Delta\Phi_k = \sqrt{(H^{-1})_{kk}}$, $H = \nabla^2(-\ln\mathcal{L})$. |
| 3 | `arXiv:2404.06614v2` Table 0.4.1 (`lnU`) | $p(y;\nu) = \mathcal{U}(y, 1/\kappa, \kappa)$, default $\nu = y = \frac{1}{2}(\kappa + 1/\kappa)$ | `ModelTools.py:532`: `RooUniform` on $\nu \in [-1, 1]$, default $\nu = 0$, **no global observable**. |
| 4 | `CombineLikelihoodEqns.png` | $\kappa^{\mathrm{A}} = \kappa^-$ ($\nu \le -0.5$); double-printed $\ln\kappa^+$ & swapped signs on $|\nu| < 0.5$ | Pure diagram typos; `CombineMathFuncs.h:100–131` implements exact §2.1 formula. |
| 5 | `statistical_tests.md:137, 168, 186` | Confidence region $p_{\vec{\mu}} < \mathrm{CL}$; $5\sigma \sim 5\times 10^{-7}$; calls $q_\mu$ "$\tilde{t}_\mu$" | Inverted inequality ($p_{\vec{\mu}} \ge 1 - \mathrm{CL}$); one-sided $5\sigma = 2.87\times 10^{-7}$; $\tilde{t}_\mu$ is two-sided FC. |
| 6 | `settinguptheanalysis.md:133–138` | Omits $+f(0)$; writes $\|\nu\| < -1$ with gradient $+\delta^-$; floor at `0` | Baseline $+h_0$, gradient $-\delta^-$ for $\nu < -q$, floor at **`1e-9`**. |
| 7 | `bin-wise-stats.md:18, 28` | Signal always in model; $n_i = 0$ skipped; Gaussian if $n_i^{\mathrm{eff}} \ge T$ | `sub_err <= 0` drops bin (even with signal error); $v_p = 0, e_p > 0$ creates Gaussian NP; strict `n <= T` triggers Poisson. |
| 8 | `commonstatsmethods.md:42, 301` | Recommends `--rule CLsplusb` | Throws `std::invalid_argument` in both `AsymptoticLimits` & `HybridNew`; real flag is **`--rule Pmu`**. |
| 9 | `regularisation.md:124` & `arXiv:2404.06614v2` L1559 | `constr @0-2*@2+@1 r_0,r_1,r_2 0.03` | Swapped `@1`/`@2` (computes $r_0 + r_1 - 2r_2$); correct curvature is `@0-2*@1+@2`. |
| 10 | `nonstandard.md:84, 148, 190, 605` | Approx impact $\sigma_r\sigma_\nu\rho$; `compatAsym`; `shapes_fit_sb`; `RooSplineND` $M^{1/N}$ | `diffNuisances.py:409` literally has the $\sigma_\nu$ bug; `compatAsym` has 4 bugs; folder is `shapes_fit_s`; code uses $M^{2/N}$. |
| 11 | `arXiv:2404.06614v2` Fig. 6 caption & Sec. 0.6.4 | Labels 68% 2D contour "$q = 2.3$"; writes "85%" quantile twice | $q = -\ln\lambda \implies$ 68% 2D contour is $2q = 2.30$ ($q = 1.15$); $+1\sigma$ quantile is **84%**. |
| 12 | Tutorials / legacy docs (`--X-rtd MINIMIZER_analytic`) | Instructs users to pass `--X-rtd MINIMIZER_analytic` | **Phantom flag** (0 hits in C++); analytic BB is ON by default, disabled via `MINIMIZER_no_analytic`. |

### 6.2 Key Mathematical & Behavioral Deltas: `v11.1.0` → `main` (Oct–Nov 2026)

| Component | `v11.1.0` Behavior | `main` Behavior (through `4d199a0`) |
| :--- | :--- | :--- |
| **`HybridNew` convergence** (`684754e`) | `rAbsAcc = 0.1`, `rRelAcc = 0.05`, **OR-logic** (`max`) — premature stop for $r \ll 1$ | **`rAbsAcc = 0.0`**, `rRelAcc = 0.05`, **AND-logic** (`min`) |
| **RooFit AD / `ChannelSumNLL`** (`cf375fc`, `0dd4f49`) | 6 codegen classes (`AsymPow`, `ProcessNormalization`, `FastVerticalInterpHistPdf2[D2]`, `VerticalInterpPdf`, `RooParametricHist`); monolithic passthrough drops `extraConstraints` & `ignoreConstraint` | Adds **7th** class (`RooPower` with `expm1` + Clad pullback); per-channel `ChannelSumNLL` restores `extraConstraints`, `ignoreConstraint`, `RooMultiPdf` penalty/masking & summed AD gradients (**still silently drops user `mask_<ch>`!**) |
| **`FitDiagnostics` pre-fit** (`1b40285`, `6983f28`) | `RooUniform` (`lnU`/`shapeU`/`unif`) breaks pre-fit Hesse (zeroes all pre-fit errors); overrides `nllBackend` | Strips `RooUniform`, freezes unconstrained NPs (`err = 0`), forces `"combine"` backend, documents `nuisances_prefit_res` |
| **`CMSHistSum` / `autoMCStats`** (`8a183a8`, `69886fe`, `0c1c611`, `34823b7`) | 32-bit `int` overflow on $N_{\mathrm{eff}}$; `shapeN` + Poisson BB multiplied log-space `compcache_`; `_prod` suffix stripped; crashes without `--no-wrappers` | `std::floor` fix; `finalcache_` fix; `_prod` assert fix; adds `CMSHistSumWrapper` + analytic integrals |
| **Vertical morphing & toys** (`960061b`, `8c96306`, `ea37fee`) | Workspace copy breaks morphing sentries; `createHistogram` omits `Scaling(false)` | Adds `redirectServersHook()` + `_morphParams.clear()`; adds `RooFit::Scaling(false)` |
| **`GoodnessOfFit` KS/AD** (`53243d9`, `5c37300`) | Positional category mismatch in multi-channel KS/AD; AD produces `NaN` on $F_{\mathcal{M}} = 0$ | Matches split datasets by category name; AD returns $+\infty$ on $F_{\mathcal{M}} = 0$ with data |
| **`ChannelCompatibilityCheck` & `AsymptoticLimits`** (`da79bd4`) | `CCC` drops `extraConstraints` & `channelMasks` in `newsim`; `AsymptoticLimits` reloads stale `r` | `CCC` copies both; `AsymptoticLimits` removes `r` from `fitStartParams` |
| **LEE (`leeFromUpcrossings.py`)** (`7252f69`, `e9af8b1`, `6426692`) | Hardcoded `(0, 999)` GeV cutoff; unsorted graph; `range(n)` bug | Full mass range default; calls `graph.Sort()`; fixes `range(n2)` |

### 6.3 Residual External Verification Boundaries
As recorded in [audit_report.md](audit_report.md) (§6), two narrow items lie outside static inspection of Combine's repository:
1. **Upstream ROOT $\ge 6.37$ `RooMultiPdf.cxx`:** Combine delegates `RooMultiPdf` to ROOT's external source tree for `ROOT_VERSION_CODE >= ROOT_VERSION(6, 37, 0)`; Combine's bundled pre-6.37 implementation and `ChannelSumNLL` penalty callsites are verified 100%.
2. **Live Clad runtime compilation logs:** Static inspection conclusively confirmed the 4 bugs in `CombineCodegenImpl.cxx` / `CombineMathFuncs.h` (§2.2, §2.5), while live Cling/Clad compilation behavior requires a compiled ROOT 6.36+ runtime.

---

## 7. Mathematical Capability-Gap Matrix vs. `combine-fit` `v0.3.2`

Status classifications are grounded strictly in the read-only `combine-fit` `v0.3.2` baseline snapshot and verified against [audit_report.md](audit_report.md) (§5, applying IR-18 and verified `MINIMIZER_no_analytic` / `GoodnessOfFit --algo saturated` semantics):
- **`Covered`**: Full mathematical and functional parity for the construct's core scope.
- **`Partial`**: Core mathematical model/method implemented, with specific variants, flags, or regimes missing.
- **`Missing`**: Not implemented in `combine-fit` `v0.3.2`.
- **`Intentionally Divergent`**: Deliberate mathematical, numerical, or safety departure from Combine (e.g., tighter solver precision, refusing silent corruption traps, or exact analytic gradients/Hessians).

| Mathematical Pillar / Construct | Combine `v11.1.0` (+ `main`) Specification | `combine-fit` `v0.3.2` Status | Grounded Mathematical & Behavioral Notes |
| :--- | :--- | :---: | :--- |
| **Counting & binned template Poisson likelihood** | `RooPoisson(noRounding=true)` + `RooAddPdf` / `RooRealSumPdf` over `TH1` / `RooDataHist` / pandas | **Covered** *(TH1 / counting)* | Pure-Rust `hep-root` `TH1` reader (no ROOT install); handles `shapes * * FAKE`. `RooDataHist` and pandas inputs are `Missing`. |
| **Unbinned / parametric extended ML & `RooWorkspace`** | `RooAbsPdf`, `<pdf>_norm`, `RooParametricHist[2D]`, `RooParametricShapeBinPdf`, `RooDoubleCBFast`, `RooPower`, `RooSplineND` | **Missing** | `validate` peeks workspace rates via `hep-root`, but fitting `RooWorkspace` / parametric / unbinned models is absent. |
| **Normalization modifiers: `lnN` (sym & asym), `lnU`, `gmN`** | Exact `logKappaForX` $C^2$ quintic; `lnU` $\in [-1,1]$; `gmN` $\theta_0 = N+1$ & $10^{-12}$-tail bounds + global-obs bounds | **Covered** | Exact match to `CombineMathFuncs::logKappaForX`, `gmN` ranges/global-obs clipping, and `lnU` uniform pre-fit draws. |
| **Other constraints: `param` (sym/asym), `flatParam`, `rateParam`, `extArg`, `group`** | `SimpleGaussianConstraint` / `RooBifurGauss` (`param`), numeric/formula/ws `rateParam`, `[const]` `extArg`, `group =/+=` | **Partial** | Core directives & `ModelTools.py` precedence covered; asymmetric `param` uses symmetric global-obs draws in toys; ws-backed `rateParam`/`extArg` & `rgx{}`/`allConstrainedNuisances` CLI selectors are `Missing`. `Intentionally Divergent` in rejecting silent Combine bugs (duplicate `rateParam`, `rateParam` named `r`, malformed `extArg [5]`). |
| **Legacy / specialized directives (`gmM`, `trG`, `unif`, `dFD`/`dFD2`, `constr`, `nuisance edit`)** | Gamma/truncated-Gauss/uniform/Fermi-Dirac rate modifiers, regularization `constr`, 8 `nuisance edit` ops | **Missing** | Explicitly not yet implemented in `v0.3.2`. |
| **Vertical template morphing (`shape`, `shapeN`, `shapeU`, `shape?`)** | Factored `AsymPow` norm + $C^2$ P(6) `QuadLinear` / `LogQuadLinear`, `[-4,4]` vs `[-7,7]` vs `[-1,1]` | **Covered** *(1D binned)* | Core 1D morphing covered; `Intentionally Divergent` on empty/padded bins (`0` instead of `CropUnderflows(1e-9)`). `hist-mode=2`, 2D morphing, and `VerticalInterpPdf` (`qalgo=0`) are `Missing`. |
| **Horizontal & external/interference morphing** | `CMSHistFunc` (`Closest`/`Integral`/`Moment`), `RooMorphingPdf`, `CMSInterferenceFunc` | **Missing** | Not implemented in `v0.3.2`. |
| **`autoMCStats` (BB-lite analytic + below-threshold per-process)** | Merged Gaussian `bintype=1` Citardauq closed-form profiling (`MINIMIZER_no_analytic`), per-process Poisson (`bintype=2`, 7$\sigma$ Garwood) & Gaussian (`bintype=3`), shift redistribution | **Covered** *(core)* / **Partial** *(CLI naming & `hist-mode=2`)* | Exact analytic quadratic profiling, per-process Poisson/Gaussian, dynamic error scaling, `MINIMIZER_no_analytic` (including `0.494473` error-level parity!), and multi-start secondary-minimum warning (`--deepest`) are covered; naming `prop_bin*` params on CLI & `hist-mode=2` are `Missing`. |
| **Method-dependent bounds (`optimizeBounds`) & global observables** | 3 `FitterAlgoBase` methods strip Gaussian bounds; 9 `LimitAlgo` methods & Asimov keep `[-7,7]`/`[-4,4]`; explicit `<n>_In` | **Covered** | `combine-fit combine` matches Combine's per-method bound rules & global-obs clipping; native commands intentionally run unbound (`Intentionally Divergent`). |
| **Optimization, Gradients, `RobustHesse`, `--robustFit 1` (`0.494473` vs `0.5`)** | Minuit2 FD (tol `0.1`, strategy `1`) / experimental Clad AD (`codegen`); `CascadeMinimizer`; `0.494473` vs `0.5` split | **Intentionally Divergent** | Exact analytic gradients & Hessians in Rust (L-BFGS-B + damped Newton + eigenspectrum + multi-start `--starts N`), full precision (no `0.1` EDM slop or `FITTER_NEW_CROSSING_ALGO` drift); reproduces `0.494473` vs `0.5` split & `RobustHesse` in `combine-fit combine` mode. |
| **`AsymptoticLimits` ($\tilde{q}_\mu$, $\mathrm{CL}_s$, Asimov bands)** | Observed + 5 expected bands (`0.025..0.975`), a-posteriori/blind Asimov, `--rule CLs\|Pmu`, `--qtilde 0\|1`, `--signalStrengthForExpected` | **Partial** | Observed + 5 expected $\tilde{q}_\mu$ $\mathrm{CL}_s$ bands, a-posteriori/blind Asimov, and `rMax` stepping parity are `Covered` (solved to `1e-6`, avoiding Combine's `0.005` low-CL bug & `32x` cap). Missing: `--rule Pmu`, `--qtilde 0` / negative `r`, `--singlePoint`, `--getLimitFromGrid`, `--signalStrengthForExpected != 0`. |
| **`Significance` ($q_0$, expected & signed)** | Capped $Z_0 = \sqrt{q_0}$, observed & Asimov expected, `--pvalue`, `--uncapped 1`, `--signalForSignificance` | **Partial** | Capped observed & a-priori/a-posteriori Asimov expected $Z_0$ are `Covered`. `--uncapped 1` (negative `r`), `--pvalue`, and `--signalForSignificance != 0` are **`Missing`** (per IR-18). |
| **Exact toy-based inference (`HybridNew`, `FeldmanCousins`, `GenerateOnly`)** | `LEP`, `TEV`, `LHC`, `LHCFC`, `Profile`, `MLZ`; frequentist & hybrid toys; FC 1D/2D; grid merge | **Missing** | Explicitly refused in `combine-fit` `v0.3.2` (toys exist internally only for `GoodnessOfFit --algo saturated` and `FitDiagnostics` shape propagation). |
| **Bayesian inference (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`)** | Quadrature, ToyMC, Metropolis–Hastings MCMC, custom `--prior`, `--saveChain` | **Missing** | Not implemented in `v0.3.2`. |
| **Multi-POI models (`-P` `PhysicsModel`), `MultiDimFit` & Impacts** | Arbitrary multi-POI models, 10 `--algo` modes, `--floatOtherPOIs`, `--saveWorkspace`/`--snapshotName`, `combineTool.py -M Impacts` | **Partial** | Single-POI `MultiDimFit` (`none`, `singles`, 1D `grid`) and single-command `combine-fit impacts` (`impacts.json` + PDF) are `Covered`. Multi-POI (`-P`, `--redefineSignalPOIs`), negative `r`, `cross`, `contour2d`, `random`, `fixed`, `--fastScan`, `--saveNLL`, and snapshots are `Missing`. |
| **`FitDiagnostics` & Pulls** | `fit_b`/`fit_s`, `shapes_*`, `total_covar`, `tree_*`, `RooFitResult`, `norm_*`, `diffNuisances.py` | **Partial** | Core fits, pulls, z-scores, `tree_*`, `shapes_*`, `total_covar`, and `fitDiagnostics*.root` (`--numToysForShapes 2000` default, `Intentionally Divergent`) are `Covered`; RooFit `RooFitResult`/`RooArgSet`, `--saveOverallShapes`, `--plots`, `--savePredictionsPerToy` are `Missing`. |
| **Discrete profiling (`RooMultiPdf`, `discrete`)** | Penalized envelope (`cFactor = 0.5`), coordinate descent / `multipleMinimize` | **Missing** | Not implemented in `v0.3.2`. |
| **`GoodnessOfFit` (`saturated`, `KS`, `AD`)** | Baker–Cousins `saturated` (with constraints & channel masks), `KS`, `AD` | **Partial** | `--algo saturated` (with auxiliary constraint minimization & `-t N --toysFrequentist`) is **`Covered`** (plus analytic Poisson$\otimes$Gaussian per-bin z-scores); `KS`, `AD`, and channel masking are `Missing`. |
| **`ChannelCompatibilityCheck`, LEE, Unfolding (`constr`), Simplified Likelihoods (SLv1/SLv2)** | Per-channel $r_i$ test, Gross–Vitells upcrossings, `constr` Tikhonov penalties, `overall_total_M1/M2/M3` SLv1/SLv2 | **Missing** | None implemented in `v0.3.2` (`--saveOverallShapes` and `constr` explicitly unsupported). |
| **Channel masking (`--channel-masks`, `mask_<ch>`)** | Drops masked channels from NLL in `CachingSimNLL` (broken on RooFit `cpu`/`codegen` backends!) | **Missing** | Not implemented in `v0.3.2`. |
