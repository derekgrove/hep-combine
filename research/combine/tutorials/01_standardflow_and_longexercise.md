# CMS Combine v11.1.0 Deep-Dive: 2026 Standard Analysis Flow vs. Classic Long Exercise

**Study Worker:** Worker 2A (Tutorials: 2026 Standard Flow vs. Classic Long Exercise)  
**Target Combine Version:** `v11.1.0` (2026-09-28) + `v11.1.0 -> main` delta  
**Baseline Comparison Target:** `combine-fit` v0.3.2  
**Primary Sources:**
- `combine_v11_1_0/docs/tutorial2026/standardflow.md` (552 lines, added in `v10.5.1` via PR #1223, *CAT tutorial2026*, unchanged in `v11.1.0 -> main`)
- `combine_v11_1_0/docs/part5/longexercise.md` (700 lines, classic CMS DAS / MSSM $\phi \to \tau\tau$ long exercise, unchanged in `v11.1.0 -> main`)
- `combine_v11_1_0/docs/part5/longexerciseanswers.md` (251 lines, official answers companion, unchanged in `v11.1.0 -> main`)

---

## 1. Scope & Source Coverage Table

Every assigned primary source was read completely (paginated verbatim across byte limits), alongside the baseline snapshot, the tutorial's companion datacards/scripts in `data/tutorials/longexercise/`, and targeted C++/Python verification lookups in `combine_v11_1_0` and `combine_main`.

| Source File | Role | Lines / Size Read | Coverage Confirmation |
|---|---|---|---|
| `combine_v11_1_0/docs/tutorial2026/standardflow.md` | **Primary** — 2026 CAT "Analysis flow" tutorial | 552 / 552 lines (54,451 bytes, 2 paginated reads) | Completely read verbatim; diffed line-by-line against `longexercise.md` and `combine_main`. |
| `combine_v11_1_0/docs/part5/longexercise.md` | **Primary** — Classic 4-part CMS DAS Long Exercise | 700 / 700 lines (70,261 bytes, 2 paginated reads) | Completely read verbatim; diffed against `combine_main` (0 byte delta). |
| `combine_v11_1_0/docs/part5/longexerciseanswers.md` | **Primary** — Official solutions to `longexercise.md` | 251 / 251 lines (complete single read) | Completely read verbatim; cross-checked every formula and numerical answer against source docs and C++. |
| `cache/combine_fit_baseline.md` | **Baseline** — `combine-fit` v0.3.2 reference snapshot | 617 / 617 lines (52,606 bytes, 2 paginated reads) | Completely read verbatim for accurate Section 6 capability-gap classification. |
| `combine_v11_1_0/data/tutorials/longexercise/{datacard_part1,datacard_part2,datacard_part3,datacard_part3_DY_cr,datacard_part3_ttbar_cr,datacard_part3_nocrs}.txt` & `part4/200/combined.txt` | **Supporting** — Actual tutorial datacards referenced by both docs | All lines of Part 1–3 cards; header & `rateParam` tail of `part4/200/combined.txt` | Verified actual datacard content against prose claims (uncovered factual errors in `standardflow.md` and missing `DASModel.py`). |
| `combine_v11_1_0/data/tutorials/longexercise/{diffNuisances.py,plot1DScan.py,postFitPlot.py,printTestStatPlots.py}` vs. `test/diffNuisances.py` & `scripts/plot1DScan.py` | **Supporting** — Tutorial helper scripts | Full reads + unified diffs against canonical `test/` & `scripts/` versions | Verified stale-copy drift, CLI options, plotting math, and Python bugs. |
| `combine_v11_1_0/{python/tool_base/Impacts.py,scripts/plotImpacts.py,python/calculate_pulls.py,test/plotTestStatCLs.py}` | **Supporting** — Core scripts invoked by tutorials | Full/targeted reads | Verified exact impacts 3-step file contracts, pull definitions, and `$CMSSW_BASE` coupling. |
| `combine_v11_1_0/src/{Combine.cc,MultiDimFit.cc,HybridNew.cc,AsymptoticLimits.cc,Significance.cc,FitDiagnostics.cc,FitterAlgoBase.cc}`, `combine_main/src/HybridNew.cc`, `cache/v11_to_main_docs.diff`, `cache/releases_v8_to_v11.md`, `combine_v11_1_0/mkdocs.yml` | **Verification** — Ground-truth C++ defaults & release history | Targeted symbol/section verification | Confirmed exact CLI defaults, `v10.3.1 -> v11.1.0 -> main` deltas, and silent C++ overrides. |

### Top-Level Empirical Finding on the 2026 Tutorial vs. Classic Long Exercise

Before diving into equations and CLI syntax, one structural finding dominates this entire study:

> **The 2026 `docs/tutorial2026/standardflow.md` is NOT a newly authored modern Combine tutorial.** Introduced in Combine `v10.5.1` (PR #1223, March 2026, *"CAT tutorial2026"*), it is a **reordered, trimmed remix of `docs/part5/longexercise.md`** using the exact same 2018 MSSM $\phi \to \tau\tau$ dataset ([arXiv:1803.06553](https://arxiv.org/pdf/1803.06553.pdf)), the exact same directory (`$CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/data/tutorials/longexercise/`), and almost verbatim prose and shell commands—refactored from a pedagogical progression (counting $\to$ shapes $\to$ CRs $\to$ physics models) into a **3-phase CMS institutional review timeline** (Part 1: Setup for WG/L3/L2 $\to$ Part 2: Setup Validation for GoingToPreApproval/Unblinding $\to$ Part 3: Final Results for ARC/Preapproval).
>
> **Crucially, NEITHER `standardflow.md` NOR `longexercise.md` covers several tools often assumed to belong to the canonical CMS validation chain:** `ValidateDatacards.py`, `GoodnessOfFit` (`--algo saturated` + toys + `collectGoodnessOfFit`), `ChannelCompatibilityCheck`, `PostFitShapesFromWorkspace`, `--approx hesse`/`--approx robust` impacts, `--robustHesse 1`, `--parallel`, or any `--X-rtd` runtime defines appear **zero times** in either tutorial.

---

## 2. Exact Mathematics & Statistical Semantics

Both tutorials build progressively from a single-bin counting model to a multi-channel binned template likelihood with systematic shape morphing, Barlow-Beeston-lite MC statistical uncertainties, and freely floating control-region transfer factors. Below are the exact mathematical definitions encoded or invoked by every step in the tutorials.

### 2.1 Signal Strength Parameterization & Extended Binned Likelihood

In the default physics model (`PhysicsModel.defaultModel`), Combine introduces a single Parameter of Interest (POI), the signal strength modifier $r$ (`r[1,0,20]` by default; see `src/Combine.cc:121-122`), scaling every signal process (`process ID <= 0`) linearly while leaving background processes (`process ID > 0`) unscaled (`longexercise.md:62,83`):

$$
\nu_{c,b}(r, \vec{\theta}, \vec{\phi}) = \sum_{s \in \mathrm{sig}} r \cdot s_{c,b}(\vec{\theta}, \vec{\phi}) + \sum_{k \in \mathrm{bkg}} b_{c,b,k}(\vec{\theta}, \vec{\phi}),
$$

where $c$ indexes channels ("bins" in datacard terminology), $b$ indexes histogram bins along observable `CMS_th1x` ($b=1$ for a counting channel), $\vec{\theta}$ are constrained nuisance parameters (NPs) with prior/constraint PDFs $\pi_m(\tilde{\theta}_m \mid \theta_m)$ anchored at global observables $\tilde{\theta}_m$, and $\vec{\phi}$ are unconstrained parameters (such as `rateParam`s). For a binned template analysis (MSSM $M_{\mathrm{T}}^{\mathrm{tot}}$ distribution in `datacard_part2` / `part3_combined`), the full likelihood is:

$$
\mathcal{L}(\text{data}, \vec{\tilde{\theta}} \mid r, \vec{\theta}, \vec{\phi}) = \left[\prod_{c:\,\text{mask}_c=0} \prod_{b \in c} \operatorname{Pois}\!\left(n_{c,b} \;\middle|\; \nu_{c,b}(r, \vec{\theta}, \vec{\phi})\right)\right] \cdot \prod_{m} \pi_m(\tilde{\theta}_m \mid \theta_m).
$$

- **Normalization convention for $r$:** The tutorials emphasize (`longexercise.md:83,364`, `standardflow.md:142`) that $r$ is dimensionless and inherits physical meaning from the nominal signal rate written in the card: for SM measurements, nominal rate = SM prediction ($r = \mu = \sigma / \sigma_{\text{SM}}$); for BSM searches in this tutorial, nominal signal is normalized to $\sigma \times \mathcal{B} = 1\text{ fb}$ ($m_\phi = 800\text{ GeV}$, Parts 1–2) or $1\text{ pb}$ ($m_\phi = 200\text{ GeV}$, Part 3), so limits on $r$ read directly as cross-section limits.
- **Channel masking (`longexercise.md` Part 3F, lines 624–634):** Enabled at workspace build time via `text2workspace.py --channel-masks`, creating a constant indicator variable `mask_<channel>` (default `0`). Setting `--setParameters mask_<channel>=1` removes channel $c$'s data Poisson terms $\prod_{b \in c} \operatorname{Pois}(n_{c,b} \mid \nu_{c,b})$ from the likelihood while keeping its yields/shapes evaluable post-fit (e.g., fitting CRs only and projecting post-fit background predictions into a blinded SR).

### 2.2 Systematic Uncertainties: `lnN`, Template `shape` Morphing, `autoMCStats`, and `rateParam`

1. **Log-normal normalization (`lnN`):** A card entry $\kappa$ (e.g., `1.20` for $+20\%$, or asymmetric $\kappa_{\text{down}}/\kappa_{\text{up}}$ as in `part4/200/combined.txt:24`, e.g., `1.01/0.99`) scales the process yield by $\kappa^{\theta}$ for symmetric `lnN`, with Gaussian constraint $\theta \sim \mathcal{N}(\tilde{\theta}, 1)$ (nominal $\tilde{\theta} = \theta_I = 0$, $\sigma_I = 1$; `standardflow.md:269`, `longexercise.md:63,275`).
2. **Template shape uncertainties (`shape`):** Supplied as nominal $h_0$ and $\pm 1\sigma$ histograms $h_+, h_-$ (`$PROCESS_$SYSTEMATICUp`, `$PROCESS_$SYSTEMATICDown`), with card entry $s \in \mathbb{R}_{\ge 0}$ (usually `1`; if $s \ne 1$, Combine scales the unit Gaussian parameter $\theta \mapsto s\theta$ prior to morphing; `standardflow.md:69`, `longexercise.md:198`):
   - **Shape interpolation:** Smooth vertical polynomial interpolation within $|\theta| \le 1$ (Combine's default 6th-order polynomial spline in `CMSHistFunc` / `FastVerticalInterpHistPdf2`) and **linear extrapolation** for $|\theta| > 1$ (`standardflow.md:65`, `longexercise.md:192`).
   - **Normalization interpolation:** The integral ratio between nominal and Up/Down templates is interpolated **linearly in $\ln(\text{yield})$** (identical to asymmetric `lnN`; `standardflow.md:65`, `longexercise.md:192`).
3. **MC statistical uncertainties (`autoMCStats`, Barlow-Beeston-lite):** (`standardflow.md:103-125`, `longexercise.md:313-338`)
   - Without `autoMCStats`, Combine/RooFit accounts **only** for Poisson data fluctuations, never MC/template statistical errors.
   - Instead of $N_{\text{proc}}$ nuisance parameters per bin, Barlow-Beeston-lite sums the independent Gaussian template variances in bin $b$ of channel $c$, $\sigma_{c,b,\text{tot}}^2 = \sum_p \sigma_{c,b,p}^2$, into a **single** Gaussian-constrained nuisance parameter `prop_bin<channel>_bin<b>` per bin (when effective MC count exceeds the event threshold $\tau$).
   - Setting `[channel] autoMCStats 0` ($\tau = 0$) forces Barlow-Beeston-lite Gaussian treatment in every bin. Increasing $\tau$ (e.g., $\tau = 10$, recommended in `longexerciseanswers.md:138`) switches low-statistics bins ($N_{\text{eff}} \le \tau$) to per-process Poisson constraint PDFs (`Gamma` / `Poisson` terms).
   - In `combine` (by default via `--X-rtd MINIMIZER_analytic`, though never named in the tutorials), these Barlow-Beeston-lite bin parameters are profiled analytically during likelihood evaluation (`CMSHistErrorPropagator` / `CachingNLL`, improved in `v10.4.1` PR #1137).
4. **Unconstrained transfer-factor tying (`rateParam`):** (`standardflow.md:189-203`, `longexercise.md:411-425`)
   - Syntax: `[name] rateParam [channel] [process] [init] [min,max]`.
   - Multiplies each matched `(channel, process)` yield directly by an unconstrained free floating `RooRealVar` $\phi \in [\phi_{\min}, \phi_{\max}]$ with **no prior constraint term** $\pi(\tilde{\phi}\mid\phi)$ in $\mathcal{L}$.
   - Repeating the same `[name]` across channels/processes (e.g., `rate_Zll` multiplying `Ztautau` in SR and `Zmumu` in `DY_cr`, and `rate_ttbar` multiplying `ttbar` in SR, `ttbar_cr`, and `DY_cr`) creates a single shared variable, propagating CR Poisson statistics, CR impurity/cross-contamination, correlated systematics, and potential signal contamination simultaneously into the SR.
   - Cross-section and absolute SR acceptance uncertainties are replaced by smaller **CR-to-SR acceptance ratio** uncertainties (`acceptance_ttbar_cr = 1.01`, `acceptance_DY_cr = 1.005` vs. SR-only `xsec_ttbar = 1.06`, `xsec_Ztautau = 1.04`, `acceptance_Ztautau = 1.08`).

### 2.3 Hypothesis Tests: Limits (`AsymptoticLimits` & `HybridNew`) and `Significance`

1. **LHC modified profile likelihood ratio for upper limits ($\tilde{q}_\mu$):** Used by both `AsymptoticLimits` and `HybridNew --LHCmode LHC-limits` ([Cowan et al., arXiv:1007.1727](https://arxiv.org/abs/1007.1727); [Read, CLs criterion](https://inspirehep.net/literature/599622); `longexercise.md:75,104`):

$$
\tilde{q}_\mu = \begin{cases}
-2 \ln \dfrac{\mathcal{L}(\text{data} \mid \mu, \hat{\vec{\theta}}_\mu)}{\mathcal{L}(\text{data} \mid 0, \hat{\vec{\theta}}_0)} & \text{if } \hat{\mu} < 0, \\[10pt]
-2 \ln \dfrac{\mathcal{L}(\text{data} \mid \mu, \hat{\vec{\theta}}_\mu)}{\mathcal{L}(\text{data} \mid \hat{\mu}, \hat{\vec{\theta}})} & \text{if } 0 \le \hat{\mu} \le \mu, \\[8pt]
0 & \text{if } \hat{\mu} > \mu,
\end{cases}
$$

   where $(\hat{\mu}, \hat{\vec{\theta}})$ is the global MLE and $\hat{\vec{\theta}}_\mu$ is the conditional MLE at fixed $\mu$.
2. **$\mathrm{CL}_s$ criterion and expected quantiles:**

$$
p_\mu = P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid \mu), \qquad 1 - p_b = \mathrm{CL}_b = P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid 0), \qquad \mathrm{CL}_s(\mu) = \frac{p_\mu}{1 - p_b}.
$$

   The $95\%$ CL upper limit solves $\mathrm{CL}_s(\mu_{\text{up}}) = \alpha = 0.05$.
   - **Expected limit quantiles** (`0.025, 0.16, 0.50, 0.84, 0.975`, i.e., $-2\sigma, -1\sigma, \text{median}, +1\sigma, +2\sigma$):
     - In `AsymptoticLimits`, computed analytically from the variance $\sigma_A^2 = \mu^2 / \tilde{q}_{\mu,A}$ evaluated on a background-only Asimov dataset ($\mu'=0$).
     - **A-posteriori vs. a-priori blinding distinction (`standardflow.md:89`, `longexercise.md:223`, `src/AsymptoticLimits.cc:76-83,786`):**
       - Default / `--run expected`: **a-posteriori** Asimov — fits the model to **observed data** with $r=0$ to obtain $\hat{\vec{\theta}}_0^{\text{obs}}$, sets global observables $\vec{\tilde{\theta}} \leftarrow \hat{\vec{\theta}}_0^{\text{obs}}$, and builds the Asimov dataset at $(r=0, \hat{\vec{\theta}}_0^{\text{obs}})$. Therefore **changing observed data changes the expected limit!** (`longexercise.md:95`, `longexerciseanswers.md:22`).
       - `--run blind` or `--noFitAsimov` (or `--bypassFrequentistFit`): **a-priori** Asimov — skips the data fit and uses nominal pre-fit $\vec{\theta}_I$ (`asimovDatasetNominal`).
     - In `HybridNew --LHCmode LHC-limits --expectedFromGrid Q`, Combine throws frequentist toys (`--generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1`, `src/HybridNew.cc:144`) at candidate $\mu$ values and selects the $(1-Q)$-th quantile of the sorted background-only $\tilde{q}_\mu$ distribution (`src/HybridNew.cc:1235`). For $Q = 0.025$ ($-2\sigma$), $1 - p_b = 0.025$ (so $p_b = 0.975$), requiring $p_\mu = \mathrm{CL}_s \cdot (1 - p_b) = 0.05 \times 0.025 = 0.00125$ — only $1.25$ tail toys per $1000$ $S+B$ toys, vs. $25$ toys at the median ($Q = 0.50$), explaining the dramatic runtime blow-up for lower quantiles (`longexerciseanswers.md:48`, noting a `Pb` vs `1-Pb` typo detailed in Section 4.3).
   - **Asymptotic breakdown (`longexercise.md:136-144`, `longexerciseanswers.md:41,67`):** Breaks down around $0$–$5$ expected events, where discrete integer Poisson counts produce multi-peaked "bump" structures (delta functions smeared by systematics) in the toy $\tilde{q}_\mu$ distribution.
3. **Discovery significance (`Significance`):** (`standardflow.md:371-391`, `longexercise.md:479-500`, `src/Significance.cc:248-279`)
   - One-sided discovery test statistic (default `uncapped_ = false`, `signalForSignificance_ = 0`):

$$
q_0 = \begin{cases}
-2 \ln \dfrac{\mathcal{L}(\text{data} \mid 0, \hat{\vec{\theta}}_0)}{\mathcal{L}(\text{data} \mid \hat{\mu}, \hat{\vec{\theta}})} & \text{if } \hat{\mu} \ge 0, \\[8pt]
0 & \text{if } \hat{\mu} < 0,
\end{cases}
\qquad Z_0 = \sqrt{q_0} = \sqrt{2 \Delta\mathrm{NLL}}, \qquad p_0 = 1 - \Phi(Z_0).
$$

   - Expected significance uses `-t -1 --expectSignal <X>`: without `--toysFrequentist`, generates a **pre-fit** Asimov at $(r=X, \vec{\theta}_I)$; with `--toysFrequentist`, first fits the data at fixed $r=X$ to obtain $\hat{\vec{\theta}}_X^{\text{obs}}$, updates global observables, and generates a **post-fit** Asimov (`standardflow.md:382`, `longexercise.md:490`).
   - Toy-based significance (`HybridNew --LHCmode LHC-significance`): $5\sigma \iff p_0 \approx 2.87 \times 10^{-7}$ ($\sim 3 \times 10^{-7}$), requiring $\gtrsim 10^8$ toys to sample the tail (`longexerciseanswers.md:211`).

### 2.4 Parameter Estimation, Pulls, Impacts, Intervals & Uncertainty Breakdowns

1. **Fitted NP shift ("pull" misnomer) vs. true pull (`diffNuisances.py` & `python/calculate_pulls.py`):**
   - What `diffNuisances.py` prints by default (`standardflow.md:300`, `longexercise.md:304`, `diffNuisances.py:308-312`):
     - Relative shift: $\Delta\hat{\theta} / \sigma_I = (\hat{\theta} - \theta_I)/\sigma_I$ (for unit-Gaussian NPs, simply $\hat{\theta}$).
     - Constraint ratio: $\sigma / \sigma_I$ (post-fit HESSE error divided by pre-fit uncertainty; values $<1$ indicate data constrains the NP beyond its prior).
     - Correlation with POI: $\rho(\theta, \mu)$ from `fit_s`.
   - **True pull (`--pullDef diffPullAsym`, CDF note 5776, `python/calculate_pulls.py:31-59`):** Under the hypothesis that the external measurement and the data are independent Gaussian estimates of $\theta$, the variance of $(\hat{\theta} - \theta_I)$ is $\sigma_I^2 - \sigma^2$, giving a unit-normal pull:

$$
p_{\text{diff}} = \frac{\hat{\theta} - \theta_I}{\sqrt{\sigma_I^2 - \sigma^2}},
$$

     protected by returning `[0, 999]` whenever $|(\sigma^2 - \sigma_I^2)/\sigma_I^2| < 0.001$ or $\sigma > \sigma_I$ (`calculate_pulls.py:34-37`). In the asymmetric version `diffPullAsym`, $\sigma_d, \sigma_{d0}$ are chosen when $\hat{\theta} > \theta_I$ and $\sigma_u, \sigma_{u0}$ when $\hat{\theta} \le \theta_I$.
2. **Nuisance parameter impacts (`combineTool.py -M Impacts` & `MultiDimFit --algo impact`):** (`standardflow.md:315`, `longexercise.md:435`, `scripts/plotImpacts.py:89-90`)
   - For each floating parameter $\theta_i$ (constrained or unconstrained):
     1. Perform unconditional best fit $\hat{r}$ and find $\theta_i$'s post-fit $\pm 1\sigma$ interval $[\theta_i^-, \hat{\theta}_i, \theta_i^+]$ (via MINOS or `--robustFit 1`).
     2. Hold $\theta_i$ fixed at $\theta_i^+$ and $\theta_i^-$ respectively, refit $r$ and all remaining NPs to obtain $\hat{r}(\theta_i^+)$ and $\hat{r}(\theta_i^-)$.
     3. The signed $\pm 1\sigma$ impacts are:

$$
\Delta \hat{r}_i^+ = \hat{r}(\theta_i^+) - \hat{r}, \qquad \Delta \hat{r}_i^- = \hat{r}(\theta_i^-) - \hat{r},
$$

     and the ranking metric stored in `impacts.json` (`impact_<poi>`) is $\max(|\Delta\hat{r}_i^+|, |\Delta\hat{r}_i^-|)$ (`python/tool_base/Impacts.py:258`). For a Gaussian likelihood, $\Delta \hat{r}_i \approx \rho(r, \theta_i)\,\sigma_r$.
   - **Unconstrained parameters (`rateParam`s):** Have `"type": "Unconstrained"` in `impacts.json`; `plotImpacts.py` suppresses the pull point/error bar and renders the post-fit value $\hat{\phi} \pm \sigma_\phi$ numerically (`plotImpacts.py:31-32,135-139`, `longexerciseanswers.md:185`).
3. **Post-fit shape uncertainties (`FitDiagnostics --saveShapes --saveWithUncertainties`):** (`standardflow.md:354`, `longexerciseanswers.md:199`)
   - Computed by sampling toys (default `--numToysForShapes 200`) from the pre-fit constraints (`shapes_prefit`) or post-fit multivariate Gaussian covariance (`shapes_fit_b`, `shapes_fit_s`).
   - Post-fit uncertainties typically shrink dramatically due to **(a) NP constraints** ($\sigma < \sigma_I$) and **(b) anti-correlations** between NPs in the post-fit covariance matrix.
   - **Exception (`longexerciseanswers.md:199`):** Unconstrained `rateParam`s (and flat priors `lnU`/`shapeU`/`unif`) contribute **zero** uncertainty to `shapes_prefit` (they have no prior PDF), but contribute **nonzero** uncertainty to `shapes_fit_b`/`shapes_fit_s`, so post-fit bands can actually be *larger* than pre-fit bands in channels controlled by a `rateParam`.
4. **Four interval-estimation methods compared (`standardflow.md:394-402`, `longexercise.md:502-510`):**
   - **HESSE (`fit_s->Print()`):** Symmetric parabolic error from inverse Hessian $H^{-1}$ at the MLE.
   - **MINOS (`FitDiagnostics` default on POI):** Asymmetric crossing search for $2\Delta\mathrm{NLL} = 1.0$ ($1\sigma$, $68.27\%$ CL), prone to numerical failures on complex models.
   - **`--robustFit 1` (`FitterAlgoBase` custom crossing search):** Custom bisection/secant profile scan with configurable precision; note the **subtly different CL convention** (documented in `combine_fit_baseline.md:258`): searches for $\Delta\mathrm{NLL} = \frac{1}{2} F_{\chi^2_1}^{-1}(0.68) \approx 0.494473$ ($68.0\%$ CL), not $0.5$ ($68.27\%$ CL), giving intervals $\sim 0.55\%$ narrower on a pure parabola.
   - **Explicit profile likelihood scan (`MultiDimFit --algo grid` + `plot1DScan.py`):** Evaluates:

$$
q(\vec{\mu}) = -2\Delta\ln\mathcal{L}(\vec{\mu}) = 2\,\text{deltaNLL}(\vec{\mu}) = -2\ln\frac{\mathcal{L}(\text{data} \mid \vec{\mu}, \hat{\vec{\theta}}_{\vec{\mu}})}{\mathcal{L}(\text{data} \mid \hat{\vec{\mu}}, \hat{\vec{\theta}})}.
$$

     `plot1DScan.py` fits a cubic spline (`ROOT.TSpline3`) through `2*deltaNLL` and solves crossings at $q = 1.0$ ($1\sigma$, $68.27\%$ CL) and $q = 4.0$ ($2\sigma$, $95.45\%$ CL) (`plot1DScan.py:45,62,126`). For 2D scans (`longexercise.md` Part 4B), Wilks' theorem with 2 d.o.f. gives critical values $q = 2.30$ ($68.27\%$ CL) and $q = 5.99$ ($95\%$ CL) (`quantileExpected = ROOT::Math::chisquared_cdf_c(2*deltaNLL, n_POI)`, `src/MultiDimFit.cc:909`).
5. **Quadratic uncertainty breakdown (`plot1DScan.py --breakdown`):** (`standardflow.md:492-501`, `longexercise.md:600-609`, `plot1DScan.py:244-268`)
   - Given a nested sequence of scans freezing progressively larger NP subsets from the **same** unconstrained best-fit snapshot (`--saveWorkspace` $\to$ `--snapshotName MultiDimFit`), with upper/lower $1\sigma$ half-widths $\sigma_0^{\pm} = \sigma_{\text{tot}}^{\pm}, \sigma_1^{\pm}, \dots, \sigma_K^{\pm} = \sigma_{\text{stat}}^{\pm}$:

$$
\sigma_{\text{group } i}^{\pm} = \sqrt{\left(\sigma_{i-1}^{\pm}\right)^2 - \left(\sigma_i^{\pm}\right)^2}, \qquad \sigma_{\text{stat}}^{\pm} = \sigma_K^{\pm}.
$$

   - Example in tutorials (`TauID,OtherSyst,Stat`):
     - $\sigma_{\text{TauID}}^{\pm} = \sqrt{(\sigma_{\text{tot}}^{\pm})^2 - (\sigma_{\text{fr.TauID}}^{\pm})^2}$,
     - $\sigma_{\text{OtherSyst}}^{\pm} = \sqrt{(\sigma_{\text{fr.TauID}}^{\pm})^2 - (\sigma_{\text{fr.All}}^{\pm})^2}$,
     - $\sigma_{\text{Stat}}^{\pm} = \sigma_{\text{fr.All}}^{\pm}$ (note: with `--freezeParameters allConstrainedNuisances`, unconstrained `rateParam`s remain floating and are therefore absorbed into $\sigma_{\text{Stat}}$!).
   - Because freezing groups can slightly alter asymmetry/curvature in non-Gaussian likelihoods, it is possible for $|\sigma_i| > |\sigma_{i-1}|$ on one side; `plot1DScan.py:254-263` prints `"ERROR SUBTRACTION IS NEGATIVE"` and clamps that component to `0.0`.

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Side-by-Side Workflow Comparison: 2026 `standardflow.md` vs. Classic `longexercise.md`

The table below traces the **exact** end-to-end sequence of stages taught in both tutorials, highlighting every reorganization, addition, omission, and untouched command.

| Workflow Stage | Classic `longexercise.md` (+ `longexerciseanswers.md`) | 2026 `tutorial2026/standardflow.md` | Delta in 2026 (`standardflow.md` vs. `longexercise.md`) |
|---|---|---|---|
| **Setup** | `cd $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/data/tutorials/longexercise/` | Identical `cd $CMSSW_BASE/.../longexercise/` | **Unchanged** (still assumes `$CMSSW_BASE` despite v10.6.1+/v11 pixi/conda/container push). |
| **Counting card intro** | **Part 1A:** `datacard_part1.txt` (high-$M_{\mathrm{T}}^{\mathrm{tot}}$ 1-bin, $m_\phi=800$, 1 fb); `combine -M AsymptoticLimits datacard_part1.txt -n .part1A`; explains `r`, `--rMin`/`--rMax`, `-v X`, `higgsCombine*.root` naming | **DROPPED** | Cut completely; user starts directly with shape analysis on `datacard_part2.txt`. |
| **Toy limits + low-stats bumps** | **Part 1B (Advanced):** `HybridNew --LHCmode LHC-limits` on `datacard_part1.txt` + `plotTestStatCLs.py` + `printTestStatPlots.py` + 10× scaled-down bump study | **MOVED to Part 3C** (low-stats 10× bump subsection **DROPPED**) | Relocated to end of tutorial as Part 3C—**still runs on unintroduced `datacard_part1.txt` with `-n .part1B` and `mH120`**! |
| **CMS Review Framing** | None (purely technical Part 1–4 structure) | **ADDED:** Three `> [!TIP]` / `> [!INFO]` callout boxes mapping Part 1 $\to$ WG / L3 / L2 review, Part 2 $\to$ GoingToPreApproval / unblinding + CMS GitLab & CAT automatic CI, Part 3 $\to$ ARC / preapproval talk | **Main 2026 innovation:** anchors Combine commands to CMS institutional review gates and CAT GitLab CI. |
| **Shape datacard & workspace** | **Part 2A:** Edit `datacard_part2.txt` (add `shapes` + 5 `shape` NPs), `text2workspace.py datacard_part2.txt -m 800 -o workspace_part2.root`, then **unblinded** `combine -M AsymptoticLimits workspace_part2.root -m 800` | **Part 1A:** Same `datacard_part2.txt` edit + `text2workspace.py`, explains blinding *before* first `combine` call, runs **blinded** `combine -M AsymptoticLimits workspace_part2.root -m 800 --run blind` | **Good practice shift:** blinding (`--run blind`) moved ahead of first Combine run; warns against `rate -1` ("makes debugging and reading the card harder, use it at your own risk!"). |
| **Blinding deep-dive** | **Part 2B:** `--run expected` vs `--run blind` + hands-on `-t -1` and `--expectSignal [X]` Asimov tasks | Folded into **Part 1A** prose; hands-on `-t -1` / `--expectSignal` limit task **DROPPED** | Trimmed to one comparison question (`--run expected` vs `--run blind`). |
| **`ValidateDatacards.py`** | **ABSENT** | **ABSENT** | **Missing in BOTH** despite being standard pre-fit hygiene in `docs/part3/validation.md` and CAT CI. |
| **MC statistical uncertainties** | **Part 2D** (comes *after* `FitDiagnostics` in 2C): add `[channel] autoMCStats 0`, check `FitDiagnostics` shift on data & `r=10` Asimov, tune threshold ($\tau=10$) | **Part 1B** (moved *before* `FitDiagnostics`): add `[channel] autoMCStats 0`, inspect `text2workspace` bin report when raising threshold | **Reordered before validation**, so model is complete before Part 2—but Part 2A's printed outputs were NOT updated to include `autoMCStats`! |
| **Control regions & `rateParam`** | **Part 3A:** `combineCards.py signal_region=datacard_part3.txt ttbar_cr=... DY_cr=... &> part3_combined.txt`; add `rate_ttbar`, `rate_Zll` `[0,5]`; build `workspace_part3.root`, run `FitDiagnostics` on `r=1` Asimov, compare `datacard_part3_nocrs.txt` | **Part 1C:** Same `combineCards.py` + `rateParam` setup; `text2workspace.py` + `FitDiagnostics` task moved to Part 2A line 309, leaving `datacard_part3_nocrs.txt` comparison stranded in Part 1C line 205 | **Reordered into Part 1** so all model-building completes before validation, introducing a sequencing bug at line 205. |
| **`FitDiagnostics` & `diffNuisances.py`** | **Part 2C:** `combine -M FitDiagnostics workspace_part2.root -m 800 --rMin -20 --rMax 20`; `fit_s->Print()`; `python diffNuisances.py fitDiagnosticsTest.root --all`; Asimov closure check + toy-by-toy link | **Part 2A:** Identical commands & verbatim printed output; merges Part 2D (`r=10` Asimov) and Part 3A (`workspace_part3.root` `r=1` Asimov + `rateParam` check) tasks into one bullet list | **Consolidated** as the first step of "Part 2: Setup Validation". |
| **Impacts (3-step dance)** | **Part 3B:** 3× `combineTool.py -M Impacts -d workspace_part3.root -m 200 --rMin -1 --rMax 2 --robustFit 1` (`--doInitialFit`, `--doFits`, `--output impacts.json`) + `plotImpacts.py -i impacts.json -o impacts` | **Part 2B:** Identical 4 commands verbatim | **Unchanged** (neither `--approx hesse/robust` nor `--parallel` added in 2026!). |
| **Post-fit shapes** | **Part 3C:** `combine -M FitDiagnostics workspace_part3.root -m 200 --rMin -1 --rMax 2 --saveShapes --saveWithUncertainties -n .part3B` + `postFitPlot.py` | **Part 2C:** Identical command verbatim (retains `-n .part3B` and `fitDiagnosticsTest.root` mismatch!) | **Unchanged** (`PostFitShapesFromWorkspace` not mentioned in either). |
| **`GoodnessOfFit` & `ChannelCompatibilityCheck`** | **ABSENT** | **ABSENT** | **Missing in BOTH** despite being standard CMS unblinding/preapproval checks. |
| **`Significance`** | **Part 3D:** observed, pre-fit Asimov (`-t -1 --expectSignal 1.5`), and frequentist post-fit Asimov (`--toysFrequentist`) on `workspace_part3.root` | **Part 3A:** Identical 3 commands verbatim | **Unchanged** (retains no-op `--rMin -1` in all 3 commands). |
| **1D scan & stat/syst breakdown** | **Part 3E:** `MultiDimFit` default $\to$ `--algo grid --points 30` $\to$ `plot1DScan.py` $\to$ failed naive freeze $\to$ `--saveWorkspace` + `--snapshotName MultiDimFit` + `--freezeParameters allConstrainedNuisances` $\to$ `tauID group = ...` + `--freezeNuisanceGroups` + `--breakdown TauID,OtherSyst,Stat` | **Part 3B:** Identical commands & verbatim outputs (retains `-n .part3E`!) | **Unchanged**. |
| **Channel masking** | **Part 3F:** `text2workspace.py ... --channel-masks` + `FitDiagnostics --setParameters mask_signal_region=1` | **DROPPED** | Cut from `standardflow.md` despite being a core CMS blinding technique for CR-only post-fit plots! |
| **Physics models & 2D scans** | **Part 4A–B:** `DASModel.py` (`PhysicsModel` subclass, `doParametersOfInterest`, `getYieldScale`, `cp` to `$CMSSW_BASE/.../python/`), `-P HiggsAnalysis.CombinedLimit.DASModel:dasModel` on `part4/200/combined.txt`, 2-POI `r_ggH`/`r_bbH` + 2D `MultiDimFit --algo grid` (`--points 100`, `TTree::Draw`) | **DROPPED** | Cut completely from `standardflow.md` (no multi-POI or 2D scan coverage in 2026 standard flow). |

### 3.2 Datacard Directives & Syntax Taught

| Directive / Construct | Exact Syntax in Tutorials | Exact Semantics & Rules | Tutorial Citation |
|---|---|---|---|
| Header counts | `imax <N\|*>` / `jmax <N\|*>` / `kmax <N\|*>` | Number of channels ("bins"), processes minus 1 (`len(sig)+len(bkg)-1`), and systematic rows. `*` auto-deduces count. | `longexercise.md:34-36,60`; `standardflow.md:37-39,58` |
| Shape mapping | `shapes <process\|*> <channel\|*> <file.root> <nom_pattern> [<syst_pattern>]` | Placeholders: `$PROCESS`, `$CHANNEL`, `$MASS` (from `-m`), `$SYSTEMATIC` (appends `Up`/`Down` automatically). Observed data defaults to `data_obs`. More specific process/channel lines override wildcards. | `standardflow.md:41-42,59`; `longexercise.md:166-167,190` |
| Channel & observation | `bin <ch1> ...` / `observation <n1> ...` | Unique channel labels and observed event counts (`-1` auto-reads integral of `data_obs`, though tutorials write explicit counts e.g. `3416.0`). | `longexercise.md:39-40,61`; `standardflow.md:44-45` |
| Process table | `bin`, `process` (name), `process` (ID), `rate` | Column-aligned per `(channel, process)`. Process ID `<= 0` = signal (scaled by POI `r`), `> 0` = background. `rate -1` auto-substitutes `TH1::Integral()` (discouraged in `standardflow.md:63` for debuggability). | `standardflow.md:47-50,60,63`; `longexercise.md:42-45,62,183` |
| Normalization systematic | `<name> lnN <val\|-> ...` | Log-normal yield multiplier (`1.20` = 20%, or `down/up` asymmetric as in `part4/200/combined.txt:24`). `-` or `1.0` = no effect. | `longexercise.md:47-54,63`; `standardflow.md:52-53,61` |
| Shape systematic | `<name> shape <val\|-> ...` | Morphing template NP using `$SYSTEMATICUp`/`Down`. `-` or `0` = no effect; `1` = nominal; $s \neq 1$ scales the unit Gaussian input by $s$. | `standardflow.md:54,65,69`; `longexercise.md:179,192,198` |
| MC bin statistics | `<channel\|*> autoMCStats <threshold> [<includeSignal> [<histMode>]]` | Tutorials teach only the 1-argument form `[channel] autoMCStats 0` (and `* autoMCStats 0` in `datacard_part3*.txt`). Threshold `0` forces Barlow-Beeston-lite Gaussian everywhere; `10` recommended for hybrid Gaussian/Poisson (`longexerciseanswers.md:138`). | `standardflow.md:120`; `longexercise.md:331`; `datacard_part3.txt:27` |
| Unconstrained rate scale | `<name> rateParam <channel\|*> <process\|*> <init> [[min,max]]` | Creates a single unconstrained `RooRealVar` multiplying all matching `(channel, process)` yields. Repeating `<name>` on multiple lines shares the same parameter (`rate_Zll` on `Ztautau` + `Zmumu`). | `standardflow.md:191-202`; `longexercise.md:415-425` |
| Nuisance group | `<group_name> group = <np1> <np2> ...` | Named set stored in workspace (`group_<name>`) for freezing via `--freezeNuisanceGroups <group_name>` (e.g., `tauID group = CMS_eff_t CMS_eff_t_highpt CMS_scale_t_1prong0pi0_13TeV CMS_scale_t_1prong1pi0_13TeV CMS_scale_t_3prong0pi0_13TeV`). | `standardflow.md:506`; `longexercise.md:614`; `longexerciseanswers.md:227` |
| Comments | `# ...` | Leading `#` causes Combine to ignore the line. | `longexercise.md:64` |

### 3.3 Complete CLI, Flags, Defaults & Output Artifact Reference

| Tool / Method | Exact Tutorial Command(s) | Key Flags & Verified Defaults (`v11.1.0`) | Output Files & ROOT/JSON Schemas |
|---|---|---|---|
| **`combineCards.py`** | `combineCards.py signal_region=datacard_part3.txt ttbar_cr=datacard_part3_ttbar_cr.txt DY_cr=datacard_part3_DY_cr.txt &> part3_combined.txt` | Positional `[new_chan=]card.txt` (omitting prefix names channels `ch1`, `ch2`, ...). Writes combined card to **stdout**. | Plain-text combined datacard (auto-recomputes `imax`/`jmax`/`kmax`, merges `shapes`, renumbers process IDs, preserves `autoMCStats`, `rateParam`, `group`). |
| **`text2workspace.py`** | `text2workspace.py datacard_part2.txt -m 800 -o workspace_part2.root`<br>`text2workspace.py part3_combined.txt -m 200 -o workspace_part3_with_masks.root --channel-masks`<br>`text2workspace.py part4/200/combined.txt -P HiggsAnalysis.CombinedLimit.DASModel:dasModel -m 200 -o workspace_part4.root` | `-m` (default `120`, sets `$MASS` and `MH`), `-o` (output ROOT file), `--channel-masks` (creates `mask_<ch>` vars initialized to `0`), `-P <module>:<instance>` (default `HiggsAnalysis.CombinedLimit.PhysicsModel:defaultModel`). Prints per-channel `autoMCStats` summary (`ShapeTools.py:120`). | ROOT file containing `RooWorkspace w`, observable `CMS_th1x` for binned shapes, `ModelConfig` (`ModelConfig_POI`, `ModelConfig_NuisParams`), `group_autoMCStats` set (`ShapeTools.py:377`), and per-process PDFs (`w->pdf(...)`). |
| **`combine -M AsymptoticLimits`** | `combine -M AsymptoticLimits datacard_part1.txt -n .part1A`<br>`combine -M AsymptoticLimits workspace_part2.root -m 800 --run blind` | `-n`/`--name` (default `"Test"`), `-m`/`--mass` (default `120`), `--rMin`/`--rMax` (workspace default `[0, 20]`), `--run` (`both` default, `observed`, `expected`, `blind`), `--noFitAsimov`, `-t -1 --expectSignal <X>`, `-v <N>` (`0` default; `-v 3` prints Minuit logs). | `higgsCombine<name>.AsymptoticLimits.mH<mass>.root` with `TTree limit` (rows for quantiles `0.025, 0.16, 0.50, 0.84, 0.975` and observed `-1.0`; branches `limit`, `limitErr`, `mh`, `quantileExpected`, `iToy`, `iSeed`, `r` etc.). |
| **`combine -M FitDiagnostics`** | `combine -M FitDiagnostics workspace_part2.root -m 800 --rMin -20 --rMax 20`<br>`combine -M FitDiagnostics workspace_part3.root -m 200 --rMin -1 --rMax 2 --saveShapes --saveWithUncertainties -n .part3B`<br>`... --setParameters mask_signal_region=1` | `--rMin`/`--rMax`, `--robustFit 1` (default `0`; custom crossing search instead of MINOS), `--saveShapes`, `--saveWithUncertainties` (`--numToysForShapes` default `200`), `-t -1 --expectSignal <X>`, `--setParameters k=v,...`. Removes Gaussian NP bounds via `FitterAlgoBase::optimizeBounds` (`src/FitterAlgoBase.cc:193,687`). | 1) `higgsCombine<name>.FitDiagnostics.mH<mass>.root` (`limit` tree).<br>2) `fitDiagnostics<name>.root` (`fitDiagnosticsTest.root` when `-n` omitted): `RooFitResult` objects `fit_s` & `fit_b`, `RooArgSet` `nuisances_prefit`, `TTree`s `tree_fit_sb`/`tree_fit_b`/`tree_prefit`, and with `--saveShapes`: directories `shapes_prefit/`, `shapes_fit_b/`, `shapes_fit_s/` $\to$ `<channel>/` containing `TH1F`s per process, `total`, `total_background`, `total_signal`, `TH2F` `total_covar`, and `TGraphAsymmErrors` `data`. |
| **`diffNuisances.py`** | `python diffNuisances.py fitDiagnosticsTest.root --all` | Tutorial copy (`data/tutorials/longexercise/diffNuisances.py`): `--all`/`-a`, `--abs`/`-A`, `--poi`/`-p` (`r`), `--vtol` (`0.30`), `--stol` (`0.10`), `--vtol2` (`2.0`), `--stol2` (`0.50`), `--format` (`text`/`latex`/`twiki`/`html`), `-g`/`--histogram <file.root>`, `--pullDef` (`diffPullAsym`, `compatAsym`, `unconstPullAsym`, `relDiffAsymErrs`). Canonical `test/diffNuisances.py` adds `--skipFitS`, `--skipFitB`, `--sortBy` (`correlation`/`impact`), `--regex`, and impact column `I(mu, theta)`. | Formatted table highlighting moderate shifts (`*...*`) and severe shifts (`!...!`) plus optional ROOT file with `pulls`, `nuisances`, `post_fit_errs` canvases. |
| **`combineTool.py -M Impacts`** | **Step 1:** `combineTool.py -M Impacts -d workspace_part3.root -m 200 --rMin -1 --rMax 2 --robustFit 1 --doInitialFit`<br>**Step 2:** `... --doFits`<br>**Step 3:** `... --output impacts.json` | Intercepts `-m` (required), `-d` (required), `-n`/`--name` (default `"Test"`), `--redefineSignalPOIs`, `--setParameters`; forwards remaining flags verbatim to `combine -M MultiDimFit`. Step 1 runs `--algo singles`; Step 2 runs `--algo impact -P <param> --floatOtherPOIs 1 --saveInactivePOI 1` for every free `RooRealVar` (including `rateParam`s; `--allPars` is always enabled, `Impacts.py:88-89,178`); Step 3 reads all ROOT files and writes JSON. (Supports `--approx hesse\|robust`, `--parallel`, `--exclude`, `--named` — none taught in tutorials.) | Intermediate files: `higgsCombine_initialFit_<name>.MultiDimFit.mH<m>.root` and $N_{\text{par}}$ files `higgsCombine_paramFit_<name>_<param>.MultiDimFit.mH<m>.root`.<br>Final output: `impacts.json` with keys `POIs`, `params` (`name`, `type`, `prefit: [lo,val,hi]`, `fit: [lo,val,hi]`, `<poi>: [r_lo, r_bf, r_hi]`, `impact_<poi>`, `groups`), `method`. |
| **`plotImpacts.py`** | `plotImpacts.py -i impacts.json -o impacts` | `-i`/`--input`, `-o`/`--output`, `--per-page` (`30`), `--POI`, `--sort` (`impact` default, `constraint`, `pull`), `--pullDef`, `--blind`, `--translate`, `--relative`, `--summary`, `--checkboxes`, `--color-groups`. | Multi-page `<output>.pdf` (left panel: NP pulls for constrained NPs or numerical `val ± err` for `Unconstrained`; right panel: signed $\Delta\hat{r}$ bars sorted by descending `impact_<POI>`). |
| **`postFitPlot.py`** | `python3 postFitPlot.py --input_file fitDiagnostics.part3B.root --shape_type shapes_fit_s --region signal_region` | Tutorial-local 54-line script (`--input_file`, `--shape_type`, `--region`, all required). Plots `total_background`, `total_signal`, `data` (`TGraphAsymmErrors`). | `plot_<shape_type>_<region>.png` and `.pdf`. |
| **`combine -M Significance`** | `combine -M Significance workspace_part3.root -m 200 --rMin -1 --rMax 2`<br>`combine -M Significance workspace_part3.root -m 200 --rMin -1 --rMax 5 -t -1 --expectSignal 1.5 [--toysFrequentist]` | `-t -1 --expectSignal <X>`, `--toysFrequentist`, `--pvalue` (optional, default prints $Z$). Default `uncapped_=false` forces `r->setMin(0)` (`src/Significance.cc:252`). | `higgsCombine<name>.Significance.mH<mass>.root` (`limit` tree storing significance $Z_0$ in branch `limit`). |
| **`combine -M MultiDimFit`** | **Best fit:** `combine -M MultiDimFit workspace_part3.root -n .part3E -m 200 --rMin -1 --rMax 2`<br>**1D/2D Grid:** `... --algo grid --points 30` (or `100` in 2D)<br>**Snapshot:** `... --saveWorkspace`<br>**Frozen scan:** `combine -M MultiDimFit higgsCombine.part3E.snapshot.MultiDimFit.mH200.root -n .part3E.freezeAll -m 200 --rMin -1 --rMax 2 --algo grid --points 30 --freezeParameters allConstrainedNuisances --snapshotName MultiDimFit` | `--algo` (`none` default, `grid`, `singles`, `impact`, ...), `--points` (default `50`; total points across all POIs, evaluated at cell centers unless `--alignEdges 1`), `--saveWorkspace` (saves snapshot `"MultiDimFit"` inside output `higgsCombine*.root`), `--snapshotName MultiDimFit`, `--freezeParameters allConstrainedNuisances`, `--freezeNuisanceGroups <grp>`, `--rMin`/`--rMax`. Removes Gaussian NP bounds via `optimizeBounds`. | `higgsCombine<name>.MultiDimFit.mH<mass>.root`: `TTree limit` with Row 0 = best fit (`deltaNLL=0`, `quantileExpected=-1.0`) and Rows $1\dots N$ = grid points (`<poi>`, `deltaNLL`, `quantileExpected = p_chi2`; failed eval sets `deltaNLL=9999`, `quantileExpected=0`). With `--saveWorkspace`, also stores `RooWorkspace w` containing snapshot `MultiDimFit`. |
| **`plot1DScan.py`** | `python plot1DScan.py higgsCombine.part3E.MultiDimFit.mH200.root -o single_scan`<br>`python plot1DScan.py <main.root> --others '<file>:<label>:<color>' ... -o <out> --breakdown Syst,Stat` | `--POI` (`r`), `--y-cut` (`7.0`), `--y-max` (`8.0`), `--main-label` (`Observed`), `--main-color` (`1`), `--others FILE:LABEL:COLOR ...`, `--breakdown G1,G2,...,Stat`, `--translate`, `--logo` (`CMS`), `--logo-sub` (`Internal`). | `<output>.pdf`, `<output>.png`, and `<output>.root` (containing cloned `TGraph` with title encoding `r = bf -lo/+hi`). |
| **`combine -M HybridNew`** | `combine -M HybridNew datacard_part1.txt --LHCmode LHC-limits -n .part1B --saveHybridResult [--expectedFromGrid 0.500]` | `--LHCmode LHC-limits` expands to `--generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1 --testStat=LHC --rule CLs` (`src/HybridNew.cc:144`). Defaults (`v11.1.0`): `--toysH`/`-T 500`, `--clsAcc 0.005`, `--rAbsAcc 0.1`, `--rRelAcc 0.05`, `--searchAlgo logSecant`. `--expectedFromGrid <Q>` computes expected quantile $Q \in \{0.025, 0.16, 0.50, 0.84, 0.975\}$. | `higgsCombine<name>.HybridNew.mH<mass>.root`: `limit` tree (`limit` + statistical `limitErr`) and `toys/` directory containing `HypoTestResult` sampling distributions when `--saveHybridResult` is passed. |
| **`plotTestStatCLs.py` + `printTestStatPlots.py`** | `python3 $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/test/plotTestStatCLs.py --input higgsCombine.part1B.HybridNew.mH120.root --poi r --val all --mass 120`<br>`python3 printTestStatPlots.py test_stat_distributions.root` | `--input`/`-i`, `--output`/`-o` (`test_stat_distributions.root`), `--poi`/`-p` (`r`), `--val`/`-v` (`all`), `--mass`/`-m`, `--expected`/`-E`, `--quantileExpected`/`-q`, `--signif`, `--save-as-pdf` (note: tutorial ignores `--save-as-pdf` and runs a 2nd script `printTestStatPlots.py`!). | `test_stat_distributions.root` containing `TCanvas` objects; `printTestStatPlots.py` dumps each `TCanvas` to `.pdf` and `.png`. |

### 3.4 Runtime Defines (`--X-rtd`) & RooFit Architecture

- **Zero `--X-rtd` coverage in tutorials:** Neither `standardflow.md` nor `longexercise.md` mentions a single `--X-rtd` runtime define—not even `MINIMIZER_analytic` (default on for Barlow-Beeston-lite analytic profiling), `MINIMIZER_no_analytic`, `MINIMIZER_MaxCalls`, `FITTER_NEW_CROSSING_ALGO`, `FITTER_DYN_STEP`, or `OPTIMIZE_BOUNDS=0`. New users learn nothing about Combine's runtime-define architecture until their first complex production fit fails.
- **RooFit / Workspace internals exposed to users:** Both tutorials explicitly teach users to open workspaces and fit files interactively in the ROOT prompt (`w->Print()`, `w->var("X")->setVal(Y)`, `w->pdf("Z")->createHistogram("CMS_th1x")`, `fit_s->Print()`, `limit->Scan("r:deltaNLL")`, `TTree::Draw`), baking ROOT/RooFit object literacy into the user mental model.

### 3.5 Evolution: `v10.3.1 -> v11.1.0 -> main` Delta Affecting Tutorial Workflows

| Version / PR | Change | Impact on `standardflow.md` / `longexercise.md` Workflows |
|---|---|---|
| `v10.0.0` (PR #902, #970) | `combineTool.py` and `plotImpacts.py` / `plot1DScan.py` migrated from CombineHarvester into `HiggsAnalysis/CombinedLimit`. | `combineTool.py -M Impacts` and `plotImpacts.py` work out-of-the-box without installing CombineHarvester—yet `ValidateDatacards.py` and `PostFitShapesFromWorkspace` remain stranded in CombineHarvester! |
| `v10.0.2` (PR #985) | Approximate impacts (`--approx hesse`, `--approx robust`) documented and supported in `Impacts.py`. | **Not adopted** in 2026 `standardflow.md`, which still teaches only the slow 3-step `--robustFit 1` scan. |
| `v10.3.2` (PR #1170) | `scripts/plotImpacts.py` installed into CMSSW `PATH`. | Makes bare `plotImpacts.py -i impacts.json -o impacts` work reliably in CMSSW. |
| `v10.4.1` (PR #1137) | Analytic Barlow-Beeston profiling moved before likelihood evaluation. | Directly affects `autoMCStats` fits in Part 1B/2D and Part 3. |
| `v10.5.1` (PR #1223) | **Added `docs/tutorial2026/standardflow.md`** (*"CAT tutorial2026"* by `@giacomoortona`). | Added as `"Analysis flow"` under `Tutorials -> Main Features` in `mkdocs.yml:33`. |
| `v10.5.1` (PR #1128, #1209) | Added `--signalStrengthForExpected` to `AsymptoticLimits`; throws runtime error if CLI parameter value is outside range. | Tightens CLI parameter-range safety; no tutorial updates. |
| `v10.6.1` (PR #1243, #1257) | Replaced `RooRealVar::removeRange()` (ROOT 6.36+ compat); added `pixi` standalone install docs. | Tutorials still hardcode `$CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/...`, breaking pixi/conda/container users. |
| `v11.0.0` / `v11.1.0` | Targets `CMSSW_16_0_0` / ROOT `6.36.07`; drops Python 2 (`v10.3.0` PR #1139); forces SCRAM python3 (`v11.1.0` PR #1285). | Tutorials still mix `python` and `python3` invocations inconsistently. |
| **`v11.1.0 -> main`** (`src/HybridNew.cc:57`, `docs/part3/commonstatsmethods.md:526`) | **`HybridNew` `rAbsAcc` default changed from `0.1` to `0.0` (disabled)**, and termination logic changed from **OR** (`Δr < rAbsAcc \|\| Δr/r < rRelAcc`) to **AND** (`Δr < rAbsAcc && Δr/r < rRelAcc`, with `0` disabling a criterion). | Directly changes precision and runtime of `standardflow.md` Part 3C / `longexercise.md` Part 1B when limits are $< 2$ (previously stopped prematurely at `Δr < 0.1` even when relative error exceeded 5%!). |
| **`v11.1.0 -> main`** (`docs/part3/nonstandard.md:22`, `docs/part2/settinguptheanalysis.md:214`) | Documents `nuisances_prefit_res` in `fitDiagnostics*.root`, clarifies flat priors (`lnU`/`shapeU`/`unif`) have no pre-fit uncertainty, and documents `shapeU`. | Explains the `rateParam` / flat-prior pre-fit uncertainty omission noted in `longexerciseanswers.md:199`. |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

These tutorials are written by active CMS physicists and preserve an extraordinary concentration of copy-paste scars, silent CLI traps, numerical edge cases, and version-drift bugs.

### 4.1 Copy-Paste & Reordering Bugs Specific to 2026 `standardflow.md`

1. **False claim about `CMS_eff_t_highpt` (`standardflow.md:79`):** Claims *"Some, like `CMS_eff_t_highpt`, are already present in the datacard, as it has both a shape and normalisation effect."* Inspecting `data/tutorials/longexercise/datacard_part2.txt` (lines 1–23) proves `CMS_eff_t_highpt` is **NOT** in `datacard_part2.txt`—it existed in `datacard_part1.txt:16`, which `longexercise.md:204` called *"present before"*. Deleting Part 1 and rewriting "present before" to "already present in the datacard" introduced a direct contradiction.
2. **Dangling "Run the same fit" before any fit has been taught (`standardflow.md:205`):** Part 1C ends with *"Run the same fit on [`datacard_part3_nocrs.txt`] to verify the improvement of the SR+CR approach"*, even though the `text2workspace.py` + `FitDiagnostics` command on `part3_combined.txt` was moved forward into Part 2A (`standardflow.md:309`).
3. **Orphaned "how much ... change" questions (`standardflow.md:305-306`):** Part 2A asks *"Check how much the cross section measurement and uncertainties change using `FitDiagnostics`"* and *"how the expected uncertainty changes using an Asimov dataset, say with `r=10` injected."* Those bullets were copied verbatim from `longexercise.md:335-336` (Part 2D: before vs. after adding `autoMCStats`), losing their before/after referent.
4. **Stale pre-`autoMCStats` reference outputs shown AFTER adding `autoMCStats` (`standardflow.md:241-296`):** Because `autoMCStats` moved to Part 1B (before Part 2A `FitDiagnostics`), a student following `standardflow.md` sequentially gets `prop_binsignal_region_bin*` parameters and $r \approx -3.08$ (`longexerciseanswers.md:124`), NOT the printed $r = -2.722$ table copied from `longexercise.md` Part 2C!
5. **Unintroduced `datacard_part1.txt` and `mH120` in Part 3C (`standardflow.md:521-541`):** After never introducing `datacard_part1.txt` or default mass `120`, Part 3C abruptly runs `HybridNew` on `datacard_part1.txt -n .part1B` and plots `higgsCombine.part1B.HybridNew.mH120.root --mass 120`.
6. **Stale section-name tags (`-n .part3B`, `-n .part3E`, `-n .part1B`):** Carried over unchanged from `longexercise.md` into Parts 2C, 3B, and 3C of `standardflow.md`.
7. **Broken MkDocs admonition syntax (`standardflow.md:28,215,218,366`):** Uses GitHub alert syntax `> [!TIP]` and non-standard `> [!INFO]`, whereas `combine_v11_1_0/mkdocs.yml:90` enables MkDocs Material `admonition` (`!!! tip` / `!!! info`) without a GitHub-alerts extension.
8. **Imprecise `jmax` definition (`standardflow.md:58`):** Calls `jmax` *"the number of background processes"*, which fails whenever there are $\ge 2$ signal processes (as in `part4/200/combined.txt:3`: 2 signals + 10 backgrounds $\Rightarrow$ `jmax 11`, i.e., `number of processes minus 1`, `combineCards.py:435`).

### 4.2 Shared Bugs & Silent Failure Modes Across Both Tutorials

1. **Filename bug in Post-Fit Distributions (`standardflow.md:344-347`, `longexercise.md:464-467`):** The command passes `-n .part3B`, which causes `FitDiagnostics` (`src/FitDiagnostics.cc:149`) to write **`fitDiagnostics.part3B.root`**, yet the very next sentence tells the user the histograms are in **`fitDiagnosticsTest.root`** (the default when `-n` is omitted)! A student who ran Part 2A/2C earlier has a stale `fitDiagnosticsTest.root` sitting on disk from `workspace_part2.root` (`m=800`, WITHOUT `--saveShapes`) and gets immediate `AttributeError` / null-pointer crashes if they pass `fitDiagnosticsTest.root` to `postFitPlot.py`!
2. **`combineCards.py ... &> part3_combined.txt` stderr-corruption trap (`standardflow.md:155`, `longexercise.md:377`):** Using `&>` redirects **both stdout and stderr** into the datacard file. Any Python deprecation warning, ROOT message, or parser warning written to stderr is silently embedded inside `part3_combined.txt`, breaking `text2workspace.py`! Only stdout (`>`) should ever be redirected.
3. **Silent override of `--rMin -1` in `Significance` (`standardflow.md:375,380,385`, `longexercise.md:483,488,493`):** All three `Significance` commands pass `--rMin -1`, which `src/Significance.cc:252` (`if (!uncapped_) r->setMin(signalForSignificance_);`) **silently resets to `0`** unless `--uncapped 1` is passed. This teaches users a no-op flag that causes errors in stricter parsers (like `combine-fit`).
4. **Missing `DASModel.py` + broken `$CMSSW_BASE` copy hack (`longexercise.md:648,677`):** `DASModel.py` does **not exist** anywhere in the `combine_v11_1_0` repository (`find` returns 0 matches); users must manually copy-paste it from the collapsible `<details>` block before `cp DASModel.py $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/python/` can succeed. Worse, mutating `$CMSSW_BASE` fails completely in standalone CMake, Conda, Pixi, or read-only container/CVMFS setups. Similarly, `test/plotTestStatCLs.py:14-15` hardcodes `.L $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/test/plotting/...` inside ROOT!
5. **Stale, diverged script copies inside `data/tutorials/longexercise/`:**
   - `data/tutorials/longexercise/diffNuisances.py` has drifted severely behind `test/diffNuisances.py`: missing `--skipFitS`, `--skipFitB`, `--sortBy correlation|impact`, `--regex`, the `I(mu, theta)` impact column, the `< 1e-6` zero-division guard (`test/diffNuisances.py` line ~648), and still carries a bug in `--format latex` where underscores in `n` are escaped *before* checking `(n, "b") in isFlagged`, silently suppressing bold/red highlighting on every NP containing `_`!
   - Conversely, canonical `test/diffNuisances.py:160` contains a live Python `TypeError` bug: `",".join()["correlation", "impact"]` (misplaced parentheses) if an invalid `--sortBy` value is passed!
   - `data/tutorials/longexercise/plot1DScan.py` has drifted behind `scripts/plot1DScan.py` (missing the `graph.GetN() <= 1` guard and `axishist.SetMinimum(min(...))` fix for slightly negative `deltaNLL` when a scan point beats the initial fit!).
   - Both tutorials inconsistently invoke `python` (`diffNuisances.py`, `plot1DScan.py`) vs. `python3` (`plotTestStatCLs.py`, `printTestStatPlots.py`), despite Combine dropping Python 2 in `v10.3.0`.
6. **Silent `allConstrainedNuisances` semantics (`standardflow.md:470,484`, `longexercise.md:578,592`):** `src/Combine.cc:137,667-668` confirms `--freezeParameters allConstrainedNuisances` freezes `mc->GetNuisanceParameters()` (all `lnN`/`shape`/`autoMCStats` NPs) while **leaving unconstrained `rateParam`s (`rate_ttbar`, `rate_Zll`) floating**. Thus the tutorial's "Stat" uncertainty actually equals **SR + CR data statistics**, while MC template statistics (`autoMCStats`) are lumped into "Syst"—a crucial distinction never explained in either tutorial.
7. **Half-bin grid offset & 2D point-count convention in `MultiDimFit --algo grid`:**
   - `--rMin -1 --rMax 2 --points 30` evaluates bin centers `-0.95, -0.85, ..., +1.95`, NOT `-1.0` to `+2.0` (`src/MultiDimFit.cc:870-880`), unless `--alignEdges 1` is added.
   - In 2D (`longexercise.md:699`), `--points 100` specifies **total** grid points ($\approx 10 \times 10$), not points per axis.
   - `plot1DScan.py:53` (`assert bestfit is not None`) crashes with `AssertionError` if Row 0 (`deltaNLL == 0.0`, `quantileExpected == -1.0`) is absent (e.g., split jobs merged without the best-fit point) or if a grid point achieves a lower NLL than Row 0 (`deltaNLL < 0`).
8. **Channel masking crashes `FitDiagnostics` s+b fit (`longexercise.md:633`):** Masking the SR (`--setParameters mask_signal_region=1`) leaves zero signal-sensitive bins in the likelihood, so `r` becomes a completely flat direction and `FitDiagnostics`'s `fit_s` routinely fails (the tutorial explicitly tells users to shrug off the failed s+b fit and read `shapes_fit_b`!).
9. **Implicit POI range & midpoint reset (`src/Combine.cc:474-478`):** Setting either `--rMin` or `--rMax` resets `r` to the midpoint `0.5*(min + max)` before fitting; meanwhile `DASModel.py:659` initializes `r[0,0,10]` instead of `defaultModel`'s `[0, 20]`, silently changing the upper bound.

### 4.3 Errors & Gaps in `longexerciseanswers.md`

1. **Wrong systematic name (`longexerciseanswers.md:9`):** Writes `xsec_Ztautau` and `xsec_diboson` instead of `xsec_Ztautau` and `xsec_ttbar` (`xsec_diboson` is already present in `datacard_part1.txt:21`).
2. **Sign/notation error in CLs quantile derivation (`longexerciseanswers.md:48`):** States *"CLs = Pmu / (1-Pb). The 0.025 expected quantile is by definition where Pb = 0.025, so for a 95% CL limit we have CLs = 0.05, implying we are looking for the value of r where Pmu = 0.00125."* Substituting $p_b = 0.025$ into $p_\mu / (1 - p_b) = 0.05$ yields $p_\mu = 0.04875$, NOT $0.00125$! The $0.025$ quantile has **$1 - p_b = \mathrm{CL}_b = 0.025$** (i.e., $p_b = 0.975$), verified in `src/HybridNew.cc:1235` (`(1. - quantileForExpectedFromGrid_) * btoys.size()`). This is a clear legacy artifact of the `v9.1.0` PR #832 rename (`CLb -> Pb`).
3. **Version-drifted fit numbers:** `longexerciseanswers.md:124` gives `Best fit r: -2.73273 -2.13428/+3.38185`, whereas the printed `fit_s->Print()` in `longexercise.md:265` / `standardflow.md:258` gives `-2.7220 +/- 2.59`.
4. **Missing solutions:** Provides zero answers for Part 3F (channel masking), Part 4A–B (physics models & 2D scans), the CR purity/ratio task, or the `--toysFrequentist` significance question, and omits the `combine -M MultiDimFit ... --freezeNuisanceGroups tauID --snapshotName MultiDimFit` command required before its `plot1DScan.py` answer on line 238.

### 4.4 Concrete Source-Code Verification Requests (for Code-Audit Workers)

1. **`src/HybridNew.cc:1235` potential out-of-bounds vector read:** `btoys[std::min<int>(floor((1.-quantileForExpectedFromGrid_) * btoys.size()+0.5), btoys.size())]` caps the index at `btoys.size()` rather than `btoys.size() - 1`, causing UB/OOB read if `quantileForExpectedFromGrid_ == 0.0` (or near `0` with small `btoys.size()`). Verify whether upstream validation blocks `0.0`.
2. **`test/diffNuisances.py:160` live `TypeError`:** `",".join()["correlation", "impact"]` should be `",".join(["correlation", "impact"])`; verify whether any other `test/` scripts have similar broken error paths.
3. **`FitterAlgoBase::optimizeBounds` (`src/FitterAlgoBase.cc:687`) vs. `v10.6.1` PR #1243 (`removeRange()` removal):** Verify exact replacement bounds used in `v11.1.0` when `FitDiagnostics` / `MultiDimFit` unbind Gaussian NPs and whether `AsymptoticLimits` / `Significance` still retain the `[-7, 7]` / `[-4, 4]` bounds.
4. **`src/MultiDimFit.cc` (`--algo impact`) + `python/tool_base/Impacts.py` interaction with `--robustFit 1`:** Verify whether `MultiDimFit --algo impact --robustFit 1` uses the $0.68$ CL ($\Delta\mathrm{NLL} = 0.494473$) crossing on NPs while `--algo impact` without `--robustFit` uses MINOS ($0.5$), and how `--approx hesse` / `--approx robust` normalize impacts for `Unconstrained` `rateParam`s.
5. **`FitDiagnostics` with `--saveShapes --saveWithUncertainties` and `autoMCStats`:** Verify why pre-fit shapes in Combine differ by $\sim 2\times 10^{-5}$ from card rates (`combine_fit_baseline.md:430`) and whether `nuisances_prefit_res` (`v11.1.0 -> main`) changes pre-fit uncertainty propagation for `rateParam`s or `lnU`/`shapeU`.

---

## 5. User Mental Model & UX Friction

### 5.1 How CMS Physicists Think About the Workflow

The 2026 `standardflow.md` makes explicit a **3-gate institutional mental model** that every CMS analyst internalizes:

```
Gate 1: WG / L3 / L2 Review (Blinded Model Building)
  datacards (SR + CRs) -> combineCards.py -> add rateParams & autoMCStats
  -> text2workspace.py -> blinded AsymptoticLimits (--run blind)

Gate 2: GoingToPreApproval / Unblinding (Model Diagnostics & Trust)
  Asimov closure (r=0, r=1) -> FitDiagnostics + diffNuisances (pulls & constraints)
  -> Impacts (3-step dance + plotImpacts.py) -> Pre/Post-fit shape stacks (+ GoF, missing from tutorial!)
  -> Repeat unblinded on data

Gate 3: ARC Review / Preapproval (Publishable Inference)
  Significance (obs + exp pre/post-fit) -> MultiDimFit 1D/2D NLL scans
  -> Stat/Syst/Group quadratic breakdown (snapshot + frozen scans)
  -> HybridNew toy cross-check (if low stats)
```

Physicists conceptualize their statistical model around **four diagnostic questions**:
1. *"Does my model close on Asimov, and am I over-constraining external NPs like luminosity?"* (`FitDiagnostics` + `diffNuisances.py` on `-t -1`)
2. *"Which systematics actually drive my POI uncertainty, and how are they pulled?"* (`Impacts` two-panel plot: pull/constraint on left, signed $\Delta\hat{r}$ bars on right)
3. *"Does my post-fit background agree with data across bins, and why did the uncertainty band shrink?"* (Pre-fit vs. post-fit stacked distributions + data/MC ratio)
4. *"Is my likelihood smooth/parabolic, and what is my exact `stat ⊕ syst ⊕ group` error decomposition?"* (`MultiDimFit --algo grid` + `plot1DScan.py --breakdown`)

### 5.2 Deeply Ingrained Familiarity Anchors (Muscle Memory to Respect)

Any tool targeting CMS physicists will feel immediately natural if it respects these deeply entrenched conventions:

- **Core vocabulary:** `datacard`, `channel` (synonymous with datacard `bin`), `POI` (default `r`), `NP` (nuisance parameter), `b-only` vs `s+b` fit, `Asimov` (`-t -1`), `a-priori` (`--run blind` / pre-fit) vs `a-posteriori` (`--run expected` / `--toysFrequentist` / post-fit), `pull` (colloquially $(\hat{\theta}-\theta_I)/\sigma_I$, though experts distinguish `diffPullAsym`), `constraint` ($\sigma/\sigma_I$), `impact` ($\Delta\hat{r}_\pm$), `Brazil band` (`2.5% / 16% / 50% / 84% / 97.5%`), `2*deltaNLL` ($-2\Delta\ln L$), `autoMCStats` (Barlow-Beeston-lite), `rateParam`, `nuisance group`.
- **Canonical visual idioms:**
  - **Impacts 2-panel plot:** Sorted top-to-bottom by $|\Delta\hat{r}|$; left panel shows $(\hat{\theta}-\theta_I)/\sigma_I \pm \sigma/\sigma_I$ with shaded $\pm 1\sigma, \pm 2\sigma$ bands for constrained NPs and raw numerical `val ± err` text for unconstrained `rateParam`s; right panel shows horizontal signed $+1\sigma$/$-1\sigma$ impact bars (`#Delta r`).
  - **1D NLL scan with overlay:** $-2\Delta\ln L$ vs. `r` with horizontal guide lines at $1.0$ and $4.0$, solid total curve, dashed frozen curves, and inline $\hat{r} = x ^{+a}_{-b}(\text{syst}) ^{+c}_{-d}(\text{stat})$ readout.
  - **Pre-fit vs. post-fit stack:** Background stack + hatched/shaded total uncertainty band + signal overlay + data points with asymmetric Poisson error bars.
- **Canonical CLI flags:** `-M <Method>`, `-d <card/ws>`, `-m <mass>`, `-n <name>`, `--rMin` / `--rMax`, `-t -1 --expectSignal <X>`, `--run blind`, `--toysFrequentist`, `--saveShapes --saveWithUncertainties`, `--freezeParameters allConstrainedNuisances`, `--freezeNuisanceGroups`, `--setParameters`.

### 5.3 Severe Ergonomic Pain Points & Boilerplate in Combine

These tutorials expose **eight major UX failures** in Combine's day-to-day ergonomics:

1. **The 4-Command Impacts Ceremony:** Computing one impacts plot requires **three** separate `combineTool.py -M Impacts` invocations (`--doInitialFit` $\to$ `--doFits` $\to$ `--output impacts.json`) plus `plotImpacts.py`, manually repeating `-d workspace_part3.root -m 200 --rMin -1 --rMax 2 --robustFit 1` identically across all three commands. Changing `-m`, `-n`, or `--redefineSignalPOIs` ordering in one step silently breaks step 3 (`Missing inputs: ...`), and the working directory is polluted with dozens or hundreds of `higgsCombine_paramFit_*.root` files. Worse, tutorials run `--doFits` single-threaded without mentioning `--parallel` or `--approx hesse`.
2. **The 2-Step Snapshot Dance for Stat/Syst Breakdowns:** Because `--freezeParameters` executes *before* the initial fit, a naive frozen scan shifts $\hat{r}$ (`freeze_first_attempt.png`). Analysts must run an extra `--saveWorkspace` job, find the magic output filename `higgsCombine<name>.MultiDimFit.mH<mass>.root`, feed that output file back as input with the magic string `--snapshotName MultiDimFit`, repeat once per systematic group, and then hand-assemble colon-delimited strings `'higgsCombine.part3E.freezeTauID.MultiDimFit.mH200.root:FreezeTauID:4'` in the exact nested order matching `--breakdown TauID,OtherSyst,Stat`.
3. **Fragile, Implicit Output Filename Coupling:** Combine invents output filenames from four scattered sources (`higgsCombine` + `-n` + `-M` + `-m`, or `fitDiagnostics` + `-n`), defaulting `-n` to `"Test"` and `-m` to `120`. Even the official CMS tutorial authors themselves got tripped up by `-n .part3B` vs `fitDiagnosticsTest.root`!
4. **Fragmented, Drifting Multi-Repo Script Ecosystem:** To execute one workflow, users must stitch together binaries and scripts from **five** locations: `combine` (C++ binary), `scripts/` (`text2workspace.py`, `combineCards.py`, `combineTool.py`, `plotImpacts.py`, `plot1DScan.py`), `test/` (`diffNuisances.py`, `plotTestStatCLs.py`), `data/tutorials/longexercise/` (stale copies of `diffNuisances.py`/`plot1DScan.py` + ad-hoc `postFitPlot.py`/`printTestStatPlots.py`), and the external **CombineHarvester** repo (`ValidateDatacards.py`, `PostFitShapesFromWorkspace`). Hardcoded `$CMSSW_BASE` paths break modern standalone/container/pixi installs.
5. **Blinding Footguns & Workspace Recompilation:** `--run expected` silently fits the real data (leaking information into expected limits); keeping SR blinded while fitting CRs requires recompiling the workspace with `text2workspace.py --channel-masks` and tolerating a crashing s+b fit in `FitDiagnostics`. Adding a `group` line or tweaking an `autoMCStats` threshold also forces full workspace recompilation.
6. **Code-Injection Ergonomics for Custom Physics Models:** Changing from 1 POI (`r`) to 2 POIs (`r_ggH`, `r_bbH`) requires subclassing Python `PhysicsModel`, using opaque RooWorkspace factory strings (`self.modelBuilder.doVar("r[0,0,10]")`), and copying the `.py` file directly into `$CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/python/`.
7. **Interactive ROOT Archeology for Basic Inspection:** Checking fit convergence (`Status : MINIMIZE=0 HESSE=0`, covariance quality), reading unconstrained `rateParam` post-fit errors, inspecting morphed templates (`CMS_th1x`), or inspecting 2D scan trees requires dropping into interactive `root` sessions (`fit_s->Print()`, `w->Print()`, `limit->Scan("r:deltaNLL")`, `TTree::Draw`), and `HybridNew` test-stat plotting requires chaining `plotTestStatCLs.py` $\to$ `printTestStatPlots.py` just to emit PDFs/PNGs.
8. **Tutorial-to-Production Chasm (2026 Reality Check):** `standardflow.md` explicitly frames itself as the path through `GoingToPreApproval` and `ARC` review, yet omits `ValidateDatacards.py`, `GoodnessOfFit`, `ChannelCompatibilityCheck`, `PostFitShapesFromWorkspace`, `--approx hesse`, `--robustHesse`, and `--X-rtd`—forcing analysts to hunt across manual chapters, PAG Twikis, Mattermost, and CAT GitLab CI templates to assemble an actually complete preapproval package.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Classification key relative to `combine-fit` v0.3.2 (`cache/combine_fit_baseline.md`):
- **Covered:** Implemented with full parity (or superior single-command ergonomics) in `combine-fit` v0.3.2.
- **Partial:** Core functionality exists, but specific flags, sub-features, or output objects differ or are not yet implemented.
- **Missing:** Not yet implemented in `combine-fit` v0.3.2.
- **Intentionally Divergent:** Deliberately behaves differently from Combine for safety, clarity, or precision (documented in `combine_fit_baseline.md`).

| Feature / Method / Construct | Combine v11.1.0 (+ `main`) Behavior | `combine-fit` v0.3.2 Status | Nuances & Notes |
|---|---|---|---|
| **Datacard parsing (`lnN`, `shape`, `autoMCStats`, `rateParam`, `group`, `#` comments)** | Parsed by `DatacardParser.py` + `text2workspace.py`; silently drops some malformed lines before `rate` or double-applies duplicate `rateParam`s. | **Covered** | Directly reads datacards + ROOT TH1 shapes via `hep-root` without `text2workspace.py` or ROOT; stricter error reporting on silent Combine traps. |
| **Multi-card combination (`combineCards.py`)** | External Python script writing merged card to stdout (`&>` tutorial hazard). | **Missing** | `combine-fit` reads already-combined cards (or lists of cards for `limits`/`significance`), but has no `combineCards.py` card-merging subcommand. |
| **Workspace compilation (`text2workspace.py` / `RooWorkspace` input)** | Mandatory (explicit or internal) conversion to `RooWorkspace` `.root` file before running `combine`; supports `-P` PhysicsModels and `--channel-masks`. | **Intentionally Divergent / Missing** | Intentionally eliminates `text2workspace.py` overhead for text datacards (huge UX win), **but** cannot read pre-built `RooWorkspace` `.root` files (only extracts rates from them during `validate`) and does not support `-P` custom physics models. |
| **Datacard validation (`ValidateDatacards.py`)** | Separate CombineHarvester tool (absent from both tutorials!). | **Covered** | `combine-fit validate --official-json` implements all 11 CombineHarvester checks + full parser/histogram checks + `combine-fit lint` (far ahead of tutorials!). |
| **`AsymptoticLimits` (observed, expected, `--run blind`, `--noFitAsimov`, `-t -1 --expectSignal`)** | `combine -M AsymptoticLimits`; default `--run both` uses a-posteriori b-only fit Asimov; `--run blind` uses pre-fit Asimov; `main` / `v10.5.1` adds `--signalStrengthForExpected`. | **Covered** | Both `combine-fit limits [--blind]` and `combine-fit combine -M AsymptoticLimits` match Combine's $\tilde{q}_\mu$ CLs limits (with tighter crossing accuracy); `--signalStrengthForExpected` not yet supported. |
| **`FitDiagnostics` (b-only & s+b fits, pulls, covariance, `fitDiagnostics*.root`)** | Produces `fit_b`/`fit_s` (`RooFitResult`), `nuisances_prefit`, `tree_fit_*`, `shapes_*` (`--saveShapes --saveWithUncertainties`); allows negative `--rMin`. | **Partial** | `combine-fit diagnostics` and `combine-fit combine -M FitDiagnostics` cover b-only/s+b fits, pulls, correlations, pre/post-fit shapes & uncertainties, and `tree_fit_*`/`shapes_*` ROOT output; **missing:** negative `r` (`--rMin < 0` refused!), `RooFitResult` (`fit_s`/`fit_b`) & `nuisances_prefit` ROOT objects, `--saveOverallShapes`, `--saveToys`, `--saveNormalizations` RooArgSets. |
| **Nuisance pull/constraint table (`diffNuisances.py`)** | Separate script reading `fit_s`/`fit_b`/`nuisances_prefit` from `fitDiagnostics*.root` (`diffPullAsym`, `rho`, `I(mu, theta)`). | **Covered** | Built directly into `combine-fit diagnostics` (`diagnostics.json`, pulls plot, text tables), eliminating external script & ROOT `RooFitResult` dependency. (Verify if `diffPullAsym` specifically vs $(\hat{\theta}-\theta_I)/\sigma_I$ is reported.) |
| **Impacts (`combineTool.py -M Impacts` 3-step dance + `plotImpacts.py`)** | 3 sequential `combineTool.py` commands (`--doInitialFit`, `--doFits`, `--output`) + `plotImpacts.py`; optional `--approx hesse\|robust`. | **Covered** | `combine-fit impacts card.txt --out impacts/ [--expected]` collapses the entire 4-command dance into **1 command**, emitting Combine-compatible `impacts.json` AND `impacts.pdf`! (Single POI `r` only; no multi-POI impacts yet.) |
| **Post-fit distributions (`FitDiagnostics --saveShapes --saveWithUncertainties` + `postFitPlot.py` / `PostFitShapesFromWorkspace`)** | `FitDiagnostics` writes `shapes_prefit`/`fit_b`/`fit_s` TH1s (200 toys default); `postFitPlot.py` plots one channel; `PostFitShapesFromWorkspace` lives in CombineHarvester. | **Covered** | `combine-fit diagnostics --groups groups.toml` produces pre/post-fit CSV, z-scores, and stacked PDFs/PNGs/SVGs with data/bkg ratio panels; `combine-fit combine -M FitDiagnostics --saveShapes --saveWithUncertainties` defaults to 2000 toys (10× Combine's 200). |
| **`Significance` (observed, pre-fit Asimov, `--toysFrequentist`)** | `combine -M Significance [-t -1 --expectSignal X [--toysFrequentist]]`; silently overrides negative `--rMin` to `0` unless `--uncapped 1`. | **Covered** | `combine-fit significance [--expected]` and `combine-fit combine -M Significance` cover observed, pre-fit Asimov, and `--toysFrequentist` Asimov. Negative `--rMin` (which Combine silently ignores in `Significance`) is refused in `combine-fit`. |
| **`MultiDimFit` 1D likelihood scan (`--algo grid`, `--algo singles`, `plot1DScan.py`)** | `combine -M MultiDimFit --algo grid --points N` (cell centers; `--rMin < 0` allowed) + `plot1DScan.py` spline crossings (`2*deltaNLL = 1, 4`). | **Partial** | `combine-fit combine -M MultiDimFit --algo singles\|grid` writes `higgsCombine*.root` (`limit` tree with `r`, `deltaNLL`), **but:** negative `--rMin` is refused (both tutorials scan `r ∈ [-1, 2]`!), `--saveNLL` refused, and no built-in `plot1DScan.py` spline plotter / `--breakdown` command yet. |
| **Stat/Syst/Group uncertainty breakdown (`--saveWorkspace`, `--snapshotName MultiDimFit`, `--freezeParameters allConstrainedNuisances`, `--freezeNuisanceGroups`)** | 2-step snapshot + frozen `MultiDimFit` scans + `plot1DScan.py --others ... --breakdown ...`. | **Missing** | Neither `--saveWorkspace`/`--snapshotName`, nor `allConstrainedNuisances` / `rgx{...}` patterns, nor `--freezeNuisanceGroups` / quadratic uncertainty breakdown is supported yet in `combine-fit` v0.3.2 (`combine_fit_baseline.md:337-338`). |
| **Toy-based limits & significances (`HybridNew --LHCmode LHC-limits`, `plotTestStatCLs.py`)** | Frequentist toys for observed & `--expectedFromGrid` quantiles (`v11.1.0 -> main` changes `rAbsAcc` default `0.1 -> 0` and OR $\to$ AND). | **Missing** | Explicitly listed as "Not yet: `-M HybridNew` and the other toy-based methods" (`combine_fit_baseline.md:158-159,597-598`). |
| **Channel masking (`text2workspace.py --channel-masks`, `--setParameters mask_<ch>=1`)** | Masks specific channels out of likelihood while keeping them in post-fit shape evaluation (CR-only fit projected to blinded SR). | **Missing** | No channel-masking mechanism in `combine-fit` v0.3.2. |
| **Custom Physics Models (`-P`), Multi-POI fits, & 2D likelihood scans** | Python `PhysicsModel` subclass (`DASModel.py`), multiple POIs (`r_ggH`, `r_bbH`), 2D `MultiDimFit --algo grid`. | **Missing** | Explicitly listed as "Not yet: physics models (`-P`)" (`combine_fit_baseline.md:159`); `combine-fit` assumes single scalar POI `r ≥ 0`. |
| **`GoodnessOfFit` (`--algo saturated`, `-t N --toysFrequentist`)** | Absent from both tutorials, standard in CMS validation (`docs/part3/commonstatsmethods.md`). | **Covered** | `combine-fit combine -M GoodnessOfFit --algo saturated [-t N --toysFrequentist]` and saturated $\chi^2$ / per-bin z-scores in `combine-fit diagnostics` are already implemented! (KS and AD algorithms not yet implemented.) |
| **`ChannelCompatibilityCheck`** | Absent from both tutorials (`docs/part3/nonstandard.md`). | **Missing** | Not implemented in `combine-fit` v0.3.2. |
| **Negative signal strength ($r < 0$)** | Routinely used in `FitDiagnostics`, `Impacts`, and 1D `MultiDimFit` scans across both tutorials (`--rMin -20`, `--rMin -1`). | **Missing / Intentionally Divergent** | `combine-fit` v0.3.2 enforces $r \ge 0$ everywhere and refuses negative `--rMin` (`combine_fit_baseline.md:159,246,364,552`)—a **high-impact gap** for measurement/unblinding tutorials where best-fit $\hat{r}$ fluctuates negative (e.g., $\hat{r} = -2.72$ in Part 2A/2C) or 1D scans cross $r = 0$! |
| **Multiple local minima with `autoMCStats`** | Combine silently lands in whichever local minimum Minuit2 reaches first. | **Intentionally Divergent (Superior)** | `combine-fit fit --starts 40` and `FitDiagnostics` multi-start checks actively detect secondary `autoMCStats` minima and warn (`combine_fit_baseline.md:471-473`). |
