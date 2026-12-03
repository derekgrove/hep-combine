# Module 04: Core Statistical Methods & CLI Execution Engine (CMS Combine v11.1.0 + `main`)

**Worker:** 1D (Core Statistical Methods & CLI Execution Engine)  
**Target Baseline:** CMS Combine `v11.1.0` (2026-09-28; CMSSW `16_0_0` / ROOT `6.36.07`) plus `v11.1.0 -> main` commits through 2026-11-11  
**Comparison Target:** `combine-fit` `v0.3.2` (Rust + Python reference)

---

## 1. Scope & Source Coverage Table

All assigned primary sources, baseline documents, and cross-checked Combine C++/Python files were read completely and verified verbatim.

| Source File | Lines / Scope Read | Coverage Confirmation |
|---|---|---|
| `combine_v11_1_0/docs/part3/runningthetool.md` | Lines 1–359 (100%) | Complete: CLI overview, common options, `CascadeMinimizer` options, output naming & `limit` TTree, toys/Asimov/Pseudo-Asimov, snapshots, `combineTool.py` Condor/CRAB submission. |
| `combine_v11_1_0/docs/part3/commonstatsmethods.md` | Lines 1–1160 (100%) | Complete: `AsymptoticLimits`, `Significance`, `BayesianSimple`, `MarkovChainMC`, `HybridNew` (limits, significances, Feldman–Cousins 1D/2D), `GoodnessOfFit`, `ChannelCompatibilityCheck`, `MultiDimFit`. |
| `combine_v11_1_0/docs/part3/debugging.md` | Lines 1–24 (100%) | Complete: `combineTool.py -M FastScan` NLL/derivative diagnostics on data and Asimov datasets. |
| `v11_to_main_docs.diff` | Lines 1–245 (100%) | Complete: `HybridNew` `rAbsAcc`/`rRelAcc` convergence change, `nuisances_prefit_res` and flat-constraint documentation in `nonstandard.md`, `shapeU`, STXS/EFT docs. |
| `combine_fit_baseline.md` | Lines 1–617 (all 52,606 B, 100%) | Complete: `combine-fit` v0.3.2 architecture, `combine-fit combine` CLI emulation fidelity, known divergences, and supported/unsupported features. |
| `combine_v11_1_0/docs/part3/nonstandard.md` *(supporting)* | Lines 1–300 | Cross-checked `FitDiagnostics` (`fitDiagnostics*.root`, `diffNuisances.py`, pulls, shapes, normalizations) and `MultiDimFit --algo impact` / `combineTool.py -M Impacts`. |
| `releases_v8_to_v11.md` & `main_recent_commits.txt` *(supporting)* | Releases `v10.1.0`–`v11.1.0` + 130 `main` commits | Cross-checked exact `v10.3.1 -> v11.1.0 -> main` behavioral, CLI, and bugfix deltas. |
| `combine_v11_1_0` & `combine_main` C++/Python sources *(verbatim verification)* | `bin/combine.cpp`, `src/Combine.cc`, `src/CascadeMinimizer.cc`, `src/FitterAlgoBase.cc`, all 12 method `.cc` files, `test/diffNuisances.py` | Verified exact `boost::program_options` definitions, static defaults, `--X-rtd` runtime defines, mathematical formulas, edge cases, and `v11.1.0 -> main` diffs. |

---

## 2. Exact Mathematics & Statistical Semantics

Throughout Combine's core methods, the total likelihood for observed (or toy) data $x$, parameters of interest (POIs) $\vec{\mu}$ (with first POI denoted $r$ or $\mu$), nuisance parameters $\vec{\nu}$, and auxiliary global observables $\vec{\tilde{\nu}}$ is:

$$\mathcal{L}(\vec{\mu}, \vec{\nu}) = \mathcal{P}(x \mid \vec{\mu}, \vec{\nu}) \cdot \prod_{k} \pi_k(\tilde{\nu}_k \mid \nu_k)$$

where $\hat{\vec{\mu}}, \hat{\vec{\nu}}$ denote the unconditional global maximum-likelihood estimators (MLEs) subject to active parameter bounds, and $\hat{\hat{\vec{\nu}}}(\vec{\mu})$ denotes the conditional MLEs of the nuisance parameters for fixed $\vec{\mu}$.

### 2.1 Profile Likelihood Test Statistics & `AsymptoticLimits`

Combine follows the LHC Higgs Combination Group / Cowan–Cranmer–Gross–Vitells (CCGV, [arXiv:1007.1727](https://arxiv.org/abs/1007.1727); CMS NOTE-2011/005) asymptotic formalism.

#### One-Sided Upper-Limit Test Statistics ($\tilde{q}_\mu$ and $q_\mu$)
With `--qtilde 1` (default), the physical non-negativity constraint $\mu \ge 0$ is enforced in the unconditional fit, defining $\tilde{q}_\mu$:

$$\tilde{q}_\mu = \begin{cases} -2 \ln \dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}, & \hat{\mu} < 0, \\[10pt] -2 \ln \dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & 0 \le \hat{\mu} \le \mu, \\[8pt] 0, & \hat{\mu} > \mu. \end{cases}$$

With `--qtilde 0`, the lower bound on $r$ in the global fit is set to $-r_{\max}$ (`AsymptoticLimits.cc:167`), removing the $\hat{\mu} < 0$ clamping branch and yielding the standard one-sided profile likelihood ratio $q_\mu$ ($0$ for $\hat{\mu} > \mu$). Note that in `AsymptoticLimits::getCLs`, any negative numerical fluctuation in $2(\text{NLL}(\mu) - \text{NLL}_{\min})$ is clamped to $0$, and in `--singlePoint` mode $q_\mu$ is explicitly zeroed whenever $r_{\text{val}} < \hat{r}_{\text{data}}$ (`AsymptoticLimits.cc:305-311`).

#### Asymptotic $p$-Values and $\mathrm{CL}_s$
Let $q_{\mu,A} = 2[\text{NLL}_A(\mu, \hat{\hat{\vec{\nu}}}_A(\mu)) - \text{NLL}_A(\hat{\mu}_A, \hat{\vec{\nu}}_A)]$ be the test statistic evaluated on the background-only ($\mu=0$) Asimov dataset, so $\sigma_A = \mu / \sqrt{q_{\mu,A}}$ in the Wald approximation. Combine evaluates (`AsymptoticLimits.cc:332-340`):

- **Standard regime** ($q_\mu \le q_{\mu,A}$ or `--qtilde 0`):
  $$p_\mu = 1 - \Phi\!\left(\sqrt{q_\mu}\right), \qquad 1 - p_b = \Phi\!\left(\sqrt{q_{\mu,A}} - \sqrt{q_\mu}\right)$$
- **Boundary-clamped regime** (`--qtilde 1` and $q_\mu > q_{\mu,A}$, corresponding to downward fluctuations where unconstrained $\hat{\mu} < 0$):
  $$p_\mu = 1 - \Phi\!\left(\frac{q_\mu + q_{\mu,A}}{2\sqrt{q_{\mu,A}}}\right), \qquad 1 - p_b = 1 - \Phi\!\left(\frac{q_\mu - q_{\mu,A}}{2\sqrt{q_{\mu,A}}}\right)$$
- **Exclusion criterion**:
  $$\mathrm{CL}_s(\mu) = \begin{cases} 0, & 1 - p_b = 0, \\ \dfrac{p_\mu}{1 - p_b}, & 1 - p_b > 0. \end{cases}$$
  With `--rule CLs` (default), Combine solves $\mathrm{CL}_s(\mu) = \alpha \equiv 1 - \mathrm{CL}$ (default $\mathrm{CL} = 0.95$, $\alpha = 0.05$). With `--rule Pmu`, Combine solves $p_\mu(\mu) = \alpha$ directly.

#### Expected Limit Bands (`--newExpected` and `--signalStrengthForExpected`)
For each target quantile $q \in \{0.025, 0.16, 0.50, 0.84, 0.975\}$ with $N_q = \Phi^{-1}(q)$ and rule factor $w_q = q$ (for `CLs`) or $w_q = 1$ (for `Pmu`), let $\alpha = 1 - \mathrm{CL}$.

1. **Exact crossing formula (`--newExpected 1`, default; `AsymptoticLimits.cc:463-500`):** Rather than assuming $q_{\mu,A}(\mu)$ is strictly quadratic in $\mu$, Combine finds the value $\mu_q$ where the profiled Asimov NLL rises by:
   $$\Delta \text{NLL}_q = \frac{1}{2} \left[ N_q + \Phi^{-1}\!\left(1 - w_q \alpha\right) \right]^2$$
   At $\mathrm{CL} = 0.95$, $q = 0.50$ (`CLs`), $\Delta\text{NLL}_{0.50} = \frac{1}{2}[\Phi^{-1}(0.975)]^2 \approx 1.9207$.
2. **Wald-linear extrapolation (`--newExpected 0`; `AsymptoticLimits.cc:429, 452`):** Solves only the median crossing $\mu_{0.50}$, extracts $\sigma = \mu_{0.50} / \Phi^{-1}(1 - w_{0.50}\alpha)$, and computes:
   $$\mu_q = \sigma \left[\Phi^{-1}(1 - w_q \alpha) + N_q\right].$$
3. **Non-zero signal strength expectation (`--signalStrengthForExpected` $\mu_0$, added in `v10.5.1`; `AsymptoticLimits.cc:479-498`):** Generates the Asimov dataset at $\mu = \mu_0$ (keeping the $\mathrm{CL}_s$ denominator anchored to $\mu = 0$), evaluates $q_{\mu,A} = 2[\text{NLL}_A(0) - \text{NLL}_A(\mu_0)]$, shifts $N_{\text{exp}} = N_q + \sqrt{q_{\mu,A}}$ and $p_{b,\text{exp}} = \Phi(N_{\text{exp}})$, and solves:
   $$\Delta \text{NLL}_q(\mu_0) = \frac{1}{2} \left[ N_q + \Phi^{-1}\!\left(1 - (p_{b,\text{exp}}\text{ if CL}_s\text{ else } 1)\alpha\right) \right]^2.$$
4. **A-posteriori vs. a-priori Asimov:** By default, `AsymptoticLimits` follows the frequentist prescription (`asimovDatasetWithFit`): it first fits the observed data conditionally at $\mu = 0$ (or $\mu_0$), sets $\vec{\nu}$ and $\vec{\tilde{\nu}}$ to the conditional post-fit values $\hat{\hat{\vec{\nu}}}(0)$, and constructs the Asimov dataset from that post-fit state. Passing `--noFitAsimov`, `--bypassFrequentistFit`, or `--run blind` switches to the pre-fit (a-priori) Asimov dataset (`asimovDatasetNominal`).

### 2.2 `Significance` (Asymptotic Discovery Profile Likelihood)

For testing a null signal hypothesis $\mu_0$ (default $\mu_0 = 0$; generalized via `--signalForSignificance` $\mu_0$), the discovery test statistic is:

$$q_{\mu_0} = \begin{cases} -2 \ln \dfrac{\mathcal{L}(\mu_0, \hat{\hat{\vec{\nu}}}(\mu_0))}{\mathcal{L}(\hat{\mu}, \hat{\vec{\nu}})}, & \hat{\mu} \ge \mu_0, \\[8pt] 0, & \hat{\mu} < \mu_0 \quad (\text{capped, default}). \end{cases}$$

Under Wilks' theorem (half-$\chi^2_1$ mixture for one-sided capped $q_0$), the local significance and $p$-value are:

$$Z = \sqrt{q_{\mu_0}}, \qquad p_0 = 1 - \Phi(Z) = \texttt{RooStats::SignificanceToPValue}(Z).$$

With `--uncapped 1`, the lower bound $r \ge \mu_0$ is NOT enforced (`Significance.cc:252`), and `ProfiledLikelihoodTestStatOpt::signFlipDef` flips the sign of $q_{\mu_0}$ when $\hat{\mu} < \mu_0$, yielding signed significance:

$$Z_{\text{uncapped}} = \operatorname{sgn}(\hat{\mu} - \mu_0)\sqrt{\lvert q_{\mu_0} \rvert}, \qquad p_0 = 1 - \Phi(Z_{\text{uncapped}}) \in (0, 1).$$

Expected significance is computed via an Asimov dataset with injected signal (`-t -1 --expectSignal 1`): **a-priori** by default (pre-fit nuisances, blind) or **a-posteriori** with `--toysFrequentist` (conditional fit to observed data at the injected signal strength, re-centering global observables).

### 2.3 `HybridNew` (Frequentist & Hybrid Toy-Based Limits, Significances, and Feldman–Cousins)

`HybridNew` constructs full toy Monte Carlo sampling distributions of a chosen test statistic $q$ under null and alternative hypotheses (via `RooStats::HybridCalculator` + Combine's `ToyMCSamplerOpt`).

#### Implemented Test Statistics (`--testStat`, `HybridNew.cc:244-258`)
Note the **critical convention** (`commonstatsmethods.md:328`): the raw test statistic values stored inside `RooStats::HypoTestResult` objects (`--saveHybridResult`) are defined **without the factor of 2** (i.e., $\frac{1}{2}q$), while Combine's plotting scripts (`test/plotTestStatCLs.py`) multiply by 2 automatically.

| `--testStat` | Accepted Aliases | Mathematical Definition ($2 \times$ stored value) | Primary Use Case |
|---|---|---|---|
| `LEP` *(default)* | `SimpleLikelihoodRatio`, `SLR` | $q_{\mathrm{LEP}} = -2\ln\dfrac{\mathcal{L}(\mu=0, \vec{\nu}_0)}{\mathcal{L}(\mu, \vec{\nu}_0)}$ | LEP-style hybrid CLs (no profiling; nuisances fixed in evaluation, randomized in toys). |
| `TEV` | `RatioOfProfiledLikelihoods`, `ROPL` | $q_{\mathrm{TEV}} = -2\ln\dfrac{\mathcal{L}(0, \hat{\hat{\vec{\nu}}}(0))}{\mathcal{L}(\mu, \hat{\hat{\vec{\nu}}}(\mu))}$ | Tevatron-style two-sided profiled likelihood ratio. |
| `LHC` | `ModifiedProfileLikelihood`, `MPL`, `Atlas` | $\tilde{q}_\mu$ (limits, $\mu \ge 0$, zeroed for $\hat{\mu}>\mu$) or $q_0$ (discovery, zeroed for $\hat{\mu}<0$) | Recommended LHC frequentist limits (`--LHCmode LHC-limits`) and discovery (`--LHCmode LHC-significance`). |
| `LHCFC` | `SignFlipProfileLikelihood`, `SFPL` | Sign-flipped profile likelihood ratio | Modified LHC / FC transition (undocumented in user guide). |
| `Profile` | `ProfileLikelihood`, `PL` | $q(\vec{\mu}) = -2\ln\dfrac{\mathcal{L}(\vec{\mu}, \hat{\hat{\vec{\nu}}}(\vec{\mu}))}{\mathcal{L}(\hat{\vec{\mu}}_B, \hat{\hat{\vec{\nu}}}(\hat{\vec{\mu}}_B))}$ | Two-sided Feldman–Cousins (`--LHCmode LHC-feldman-cousins`), with physical boundaries enforced by restricting $\hat{\vec{\mu}}_B$ to parameter ranges. |
| `MLZ` | *(none)* | $\hat{\mu}$ (best-fit signal strength MLE) | Undocumented MLE-based test statistic (`BestFitSigmaTestStat`). |

#### Nuisance Treatment Regimes
- **Fully Frequentist (LHC / Tevatron):** `--generateNuisances=0 --generateExternalMeasurements=1 --fitNuisances=1` (shortcut `--frequentist` or `--LHCmode ...`). Before generating toys for hypothesis $\vec{\mu}$, nuisances are conditionally fitted to the observed data at $\vec{\mu}$ (yielding $\hat{\hat{\vec{\nu}}}(\vec{\mu})$ for $S+B$ toys and $\hat{\hat{\vec{\nu}}}(0)$ for $B$-only toys); data toys are drawn at those conditional MLEs while global observables $\vec{\tilde{\nu}}$ are fluctuated around $\hat{\hat{\vec{\nu}}}$ according to their constraint PDFs for each toy's likelihood evaluation.
- **Hybrid-Bayesian (Cousins–Highland marginalization):** `--generateNuisances=1 --generateExternalMeasurements=0` (with `--fitNuisances=0` for LEP-style or `--fitNuisances=1` to re-center on data). Nuisance parameters themselves are sampled from their prior PDFs before each toy, keeping global observables fixed. Unconstrained parameters (`rateParam`, `_norm`) must be declared as `flatParam` and built with `text2workspace.py --X-assign-flatParam-prior` so uniform priors exist.
- **Discrete-model tie-breaking & interpolation:** In `runSignificance`, Combine shifts the observed test statistic by `EPS` ($10^{-4}$ default, or `DefaultTolerance()` in `applyDefaultOptions`) to guard against `<` vs. `<=` boundary ties in discrete counting models (`HybridNew.cc:330`). In limit search, after bracketing/bisection (`logSecant` or `bisection`), Combine fits an exponential `TF1("expoFit", "[0]*exp([1]*(x-[2]))")` to points around the crossing to interpolate the limit and its MC uncertainty (`HybridNew.cc:366`).
- **Feldman–Cousins acceptance:** For each fixed point $\vec{\mu}$, a point belongs to the $(1-\alpha)$ confidence region iff $p_{\vec{\mu}} = P[q(\vec{\mu}) > q_{\text{obs}}(\vec{\mu}) \mid \vec{\mu}] > \alpha$. Physical boundaries (e.g., $\mu \ge 0$) are implemented via parameter ranges (`--setParameterRanges`), which forces the denominator MLE $\hat{\vec{\mu}}_B$ onto the boundary whenever the unconstrained minimum lies outside the physical region (`commonstatsmethods.md:1011-1026`).

### 2.4 `FitDiagnostics` (S+B / B-Only Maximum Likelihood Diagnostics)

`FitDiagnostics` performs up to three fits per run/toy:
1. **Pre-fit constraint-only fit (`nuisances_prefit_res`):** Constructs a dummy `RooSimultaneousOpt` holding only the product of external constraint PDFs, fits to a dummy dataset (`globalData`) via `CascadeMinimizer` + `hesse()` (and `minos` if `--minos all`) to obtain pre-fit central values and uncertainties. (In `v11.1.0` this erroneously includes `RooUniform` flat constraints and overrides `nllBackend`; fixed on `main`—see Section 3.7 & 4.)
2. **Background-only fit (`fit_b`):** Fixes the first POI $r = 0$ (or to its pre-set value if `--customStartingPoint`), minimizes NLL over all remaining floating parameters, runs `hesse()` (and `minos` on all nuisances if `--minos all`).
3. **Signal+Background fit (`fit_s`):** Floats the first POI starting from `--preFitValue` (default $1.0$), minimizes NLL, runs `hesse()` (unless `--noErrors`), and computes asymmetric intervals on the first POI (`--minos poi`, default), all nuisances + POIs (`--minos all`), or none (`--minos none`). Also records $\text{nll\_nll0} = \text{NLL}_{S+B} - \text{NLL}_{B\text{-only}} = -\frac{1}{2}q_0$ (`FitDiagnostics.cc:452`).

#### Error Levels, Robust Fit, Covariance Resampling, and Pulls
- **68% / 95% profile-likelihood crossings (`FitterAlgoBase.cc:242-243`):**
  $$\Delta\text{NLL}_{68} = \frac{1}{2} F^{-1}_{\chi^2_d}(0.68), \qquad \Delta\text{NLL}_{95} = \frac{1}{2} F^{-1}_{\chi^2_d}(0.95).$$
  For $d=1$, $\Delta\text{NLL}_{68} = 0.494473$ (corresponding to $68.00\%$ rather than $1\sigma = \operatorname{erf}(1/\sqrt{2}) \approx 68.2689\%$, which has $\Delta\text{NLL} = 0.5$!). With `--robustFit 1`, Combine explicitly searches for the $\Delta\text{NLL}_{68} = 0.494473$ crossings rather than invoking Minos.
- **Shape & normalization uncertainty propagation (`--saveWithUncertainties`):** Rather than linear Jacobian propagation, Combine draws $N = \texttt{--numToysForShapes}$ (default `200`) random parameter vectors:
  - *Post-fit (`fit_b`, `fit_s`):* Multivariate Gaussian draws from the fit covariance matrix (`CovarianceReSampler(res)`), disabled automatically if `res->covQual() < 3` (unless `--robustHesse 1` or `--ignoreCovWarning`).
  - *Pre-fit (`prefit`):* Independent draws from the constraint PDFs (`ToySampler(&nuisancePdf, nuis)`).
  - Bin errors are sample standard deviations and `total_covar` (`TH2F`) is the sample covariance matrix across bins.
- **Nuisance pull definitions (`test/diffNuisances.py` + `python/calculate_pulls.py`; `nonstandard.md:140-157`):** Let $\nu_I, \sigma_I$ be pre-fit value/uncertainty and $\nu, \sigma$ be post-fit value/uncertainty (using asymmetric errors based on $\operatorname{sgn}(\nu - \nu_I)$ where available):
  - Default / `relDiffAsymErrs`: shift $(\nu - \nu_I)/\sigma_I$ (or $\nu - \nu_I$ if unconstrained) and constraint ratio $\sigma / \sigma_I$; linear correlation $\rho(r, \nu)$; approximate impact $I(r,\nu) = \sigma_r \sigma_\nu \rho(r,\nu)$.
  - `unconstPullAsym`: $(\nu - \nu_I)/\sigma$ (defined for all parameters, including unconstrained ones).
  - `compatAsym`: $(\nu - \nu_D)/\sqrt{\sigma^2 + \sigma_D^2}$ where $\sigma_D^2 = (\sigma^{-2} - \sigma_I^{-2})^{-1}$ and $\nu_D = \sigma_D^2(\nu/\sigma^2 - \nu_I/\sigma_I^2)$ (note documentation typo omitting squares/$\sigma^2$ in `nonstandard.md:148`).
  - `diffPullAsym` (Demortier–Lyons CDF 5776): $(\nu - \nu_I)/\sqrt{\sigma_I^2 - \sigma^2}$ (reports `0 +/- 999` if $\sigma \ge \sigma_I$ or denominator vanishes).

### 2.5 `MultiDimFit` (Multi-POI Profile Likelihood Fits, Scans & Impacts)

For an active POI subset $\vec{\mu}_P$ of dimension $n = \lvert P \rvert$ (selected via `-P`, defaulting to all POIs in `ModelConfig`) and $n_{\text{other}}$ additional floating POIs (`--floatOtherPOIs 1`), `MultiDimFit` evaluates the profiled negative log-likelihood shift relative to the global minimum $\text{NLL}_0$:

$$\Delta\text{NLL}(\vec{\mu}_P) = \text{NLL}\!\left(\vec{\mu}_P, \hat{\hat{\vec{\nu}}}(\vec{\mu}_P)\right) - \text{NLL}_0, \qquad q(\vec{\mu}_P) = 2\,\Delta\text{NLL}(\vec{\mu}_P).$$

- **Degrees of freedom (`quantileExpected` conversion):**
  - `--algo singles`: 1D $\chi^2_1$ intervals for each parameter in $P$ independently, profiling all other floating POIs and nuisances (`ndim = 1`).
  - `--algo cross`, `--algo contour2d`, `--algo random`: $k$-dimensional $\chi^2_k$ where $k = n + n_{\text{other}}$ (`MultiDimFit.cc:1130`); thus `--floatOtherPOIs 1` *inflates* the $\chi^2$ dimension $k$ for `cross`/`contour2d` even if the extra POIs are uncorrelated.
- **`--algo impact`:** Performs an initial global fit to find the 68% profile-likelihood interval $[\hat{\theta}_i - \sigma^-_i, \hat{\theta}_i + \sigma^+_i]$ of each target nuisance parameter $\theta_i$ (passed via `-P`), then fixes $\theta_i$ to each endpoint $\hat{\theta}_i \pm \sigma^\pm_i$, re-minimizes over all other parameters (including POIs), and records the induced POI shift $\Delta \mu^\pm_i = \hat{\mu}(\hat{\theta}_i \pm \sigma^\pm_i) - \hat{\mu}$.
- **`--fastScan`:** Freezes all nuisance parameters at their best-fit values $\hat{\vec{\nu}}$ during grid/random/fixed evaluation instead of profiling.

### 2.6 `GoodnessOfFit` (`saturated`, `KS`, `AD`)

All three algorithms are **one-sample** tests whose reference distribution $f(t)$ is calibrated with toy MC (`-t N`), giving $p = \int_{t_0}^\infty f(t)\,dt$.

1. **Saturated model (`--algorithm saturated`; Baker–Cousins / [Cousins note](http://www.physics.ucla.edu/~cousins/stats/cousins_saturated.pdf)):**
   Constructs a saturated PDF in which every bin's expected yield equals its observed count $n_i$ (via `RooDataHist` $\to$ `RooHistPdf` scaled by `RooConstVar(sumEntries)` inside a `RooAddPdf`), then multiplies by the **same external constraint PDFs** as the nominal model (`GoodnessOfFit.cc:159-184`). Both the nominal and saturated NLLs are independently minimized (with the same bounds and frozen parameters), and:
   $$t_{\text{sat}} = 2 \left[ \text{NLL}_{\text{nominal}}(\hat{\theta}) - \text{NLL}_{\text{saturated}}(\hat{\theta}_{\text{sat}}) \right].$$
   For pure Poisson counts with no active constraints away from nominal, this reduces to the Baker–Cousins deviance:
   $$t_{\text{sat}} = 2 \sum_{i} \left[ \nu_i(\hat{\theta}) - n_i + n_i \ln \frac{n_i}{\nu_i(\hat{\theta})} \right] \quad (0 \ln 0 \equiv 0).$$
   Because constraints are minimized identically in both NLLs, any nuisance held away from its global observable cancels out. With channel masking (`--setParametersForFit mask_SR=1 --setParametersForEval mask_SR=0`), parameters are fitted on control regions only and then evaluated across all regions. Recommended toy mode: **`--toysFrequentist`**.
2. **Kolmogorov–Smirnov (`--algorithm KS`):**
   After a global ML fit, for each category $c$ with 1D observable $x$, evaluates the model CDF $F_c(x)$ via `pdf.createCdf(x, ScanAllCdf(), ScanParameters(10000, 2))` and the empirical CDF $F_{\text{emp},c}(x_i^+) = \frac{1}{N_c}\sum_{j \le i} w_j$ at each bin's **upper edge** $x_i^+$ (`GoodnessOfFit.cc:375-396`):
   $$D_c = \max_{i} \left\lvert F_{\text{emp},c}(x_i^+) - F_c(x_i^+) \right\rvert, \qquad t_{\text{KS}} = \sum_{c=1}^{N_{\text{cat}}} D_c.$$
3. **Anderson–Darling (`--algorithm AD`; L. Demortier, CDF/ANAL/JET/CDFR/3419):**
   Using the same binned CDF evaluation and bin probability $\Delta F_{c,i} = F_c(x_i^+) - F_c(x_{i-1}^+)$ (`GoodnessOfFit.cc:404-413`):
   $$A_c^2 = N_c \sum_{i:\, 0 < F_c(x_i^+) < 1} \frac{\left[F_{\text{emp},c}(x_i^+) - F_c(x_i^+)\right]^2}{F_c(x_i^+)\left[1 - F_c(x_i^+)\right]} \Delta F_{c,i}, \qquad t_{\text{AD}} = \sum_{c=1}^{N_{\text{cat}}} A_c^2.$$
   Both `KS` and `AD` set $q_c = -1$ if $N_c = 0$ (empty channel). Recommended toy mode in docs: default (non-frequentist) toys.

### 2.7 `ChannelCompatibilityCheck`

Clones the simultaneous PDF via `RooCustomizer` replacing the shared first POI $r$ with independent per-channel (or per-group via `-g`) parameters $r_1, \dots, r_M$ (`_ChannelCompatibilityCheck_<r>_<label>`), while keeping all nuisance parameters shared and correlated across channels. Performs both the nominal (common $r$, or fixed $r = \mu_0$ via `--fixedSignalStrength`) and alternate (free $\{r_i\}$) global fits, returning (`ChannelCompatibilityCheck.cc:113`):

$$t_{\text{CCC}} = -2 \ln \frac{\mathcal{L}(\text{data} \mid \hat{r}, \hat{\vec{\nu}})}{\mathcal{L}(\text{data} \mid \{\hat{r}_i\}_{i=1}^{M}, \hat{\vec{\nu}}')} = 2\left(\text{NLL}_{\text{nominal}} - \text{NLL}_{\text{alternate}}\right).$$

Under regularity conditions (unbounded $r_i$, large counts), $t_{\text{CCC}} \sim \chi^2_{M-1}$ (or $\chi^2_M$ if $r$ is fixed). When $r_i \ge 0$ is bounded below at 0, the distribution deviates from $\chi^2$ near $r=0$; allowing `--rMin < 0` improves $\chi^2$-likeness at the risk of negative total yields in low-background channels.

### 2.8 Bayesian Methods (`BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`)

All Bayesian methods compute the marginalized posterior density over POI(s) $\vec{\mu}$:

$$p(\vec{\mu} \mid x) = \frac{\pi(\vec{\mu}) \int \mathcal{L}(x \mid \vec{\mu}, \vec{\nu})\,\pi(\vec{\nu})\,d\vec{\nu}}{\iint \pi(\vec{\mu}') \mathcal{L}(x \mid \vec{\mu}', \vec{\nu})\,\pi(\vec{\nu})\,d\vec{\nu}\,d\vec{\mu}'}$$

and, for 1D upper limits, solve $\int_{\mu_{\min}}^{\mu_{\text{up}}} p(\mu \mid x)\,d\mu = \mathrm{CL}$ (left-side tail fraction $0$).

- **Priors (`--prior`, `Combine.cc:758-781`):** `flat` (`RooUniform`, default), `1/sqrt(r)` (Jeffreys-like for Poisson counting without background), any RooFit `EXPR` containing `@0` (substituted with first POI), or the name of an existing PDF in the workspace.
- **`BayesianSimple` (`BayesianFlatPrior.cc`):** Wraps `RooStats::BayesianCalculator` (deterministic adaptive numerical quadrature). Refuses models with `dim = n_POI + n_nuis >= maxDim` (default `maxDim = 4`). Automatically doubles `rMax` (up to $20\times$ initial `rMax`) if `limit >= 0.5 * rMax`.
- **`BayesianToyMC` (`BayesianToyMC.cc`):** Monte Carlo integration over nuisance priors (`--integrationType toymc`, default `1000` iterations, `tries = 1`), also supporting Bayes factors between two POI points via `--twoPoints`.
- **`MarkovChainMC` (`MarkovChainMC.cc`):** Metropolis–Hastings sampling (`RooStats::MCMCCalculator`) over the joint $(\vec{\mu}, \vec{\nu})$ space with 4 proposal kernels (`ortho` [default: single-coordinate Gaussian + always step POI], `gaus` [simultaneous multi-Gaussian with $\sigma_i = (\text{max}_i - \text{min}_i)/\text{divisor}$, default divisor 5], `uniform`, and `fit` [HESSE/MINOS covariance proposal, discouraged as potentially biased]). Runs `--tries` independent chains (default `10`), discarding $\max(\texttt{burnInSteps}, \texttt{burnInFraction} \times L_{\text{accepted}})$ steps (defaults: `200` and `0.25`) from each chain before reporting the (optionally IQR-truncated) mean and RMS.

### 2.9 Standalone `FeldmanCousins` vs. `HybridNew` FC

In addition to `HybridNew --LHCmode LHC-feldman-cousins`, Combine registers `-M FeldmanCousins` (`src/FeldmanCousins.cc`), which wraps `RooStats::FeldmanCousins` directly with `UseAdaptiveSampling(true)` and `SetNBins(10)`. It scans 10 points across `[rMin, rMax]`, identifies the transition between accepted and rejected points (`PointSetInterval::IsInInterval`), zooms into `[limit - 3*limitErr, limit + 3*limitErr]` (quadrupling `toysFactor` on the final zoom), and stops when `limitErr <= max(rAbsAcc, rRelAcc * limit)` (defaults `0.1`, `0.02`). Unlike `HybridNew`, it only supports 1D single-sided upper/lower (`--lowerLimit`) endpoints and lacks distributed grid merging.

### 2.10 Toy & Asimov Dataset Generation (`GenerateOnly` and `-t`)

- **Asimov datasets (`-t -1`):**
  - *Counting / template shape channels:* Expected yields per bin at current parameter values.
  - *Parametric / unbinned channels:* Binned histogram using `RooRealVar::setBins` (or guessed 100 bins), **unless** Pseudo-Asimov logic triggers (`ToyMCSamplerOpt.cc:140-141`, `runningthetool.md:175-188`): with `--X-rtd TMCSO_AdaptivePseudoAsimov=`$\beta$ (default $\beta = 1$), per channel, if $N_b = \prod_b n_b > 5000$ and $N_{\text{ev}} / N_b < 0.01$, Combine generates $\beta \cdot \max\{100 N_{\text{ev}}, 1000\}$ weighted unbinned events instead of a histogram. Force with `--X-rtd TMCSO_PseudoAsimov=X` (`X > 0`); disable completely with `--X-rtd TMCSO_AdaptivePseudoAsimov=0 --X-rtd TMCSO_PseudoAsimov=0`.
- **Random toys (`-t N`, $N > 0$):**
  - *Default (prior-randomized nuisances):* Samples $\vec{\nu}$ from constraint PDFs around nominal values before each toy; unconstrained parameters (`flatParam`, `rateParam`) are NOT randomized unless declared `flatParam x [xmin,xmax]` with `text2workspace.py --X-assign-flatParam-prior`.
  - *`--toysNoSystematics`:* Holds $\vec{\nu}$ at nominal during toy generation (nuisances still float during subsequent fits!).
  - *`--toysFrequentist`:* Fits observed data with POIs fixed to their generation values (skipped if `--bypassFrequentistFit`), holds $\vec{\nu}$ at those post-fit values for data generation, and randomizes global observables $\vec{\tilde{\nu}}$ from their constraint PDFs centered at the post-fit $\vec{\nu}$.

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 CLI Architecture, Two-Pass Parsing & Execution Lifecycle

`bin/combine.cpp` orchestrates execution through a **two-pass `boost::program_options` parser** and a single `Combine::run()` driver (`src/Combine.cc`):

1. **Method registration (`bin/combine.cpp:66-78`):** Exactly **12** `LimitAlgo` subclasses are registered in `std::map<string, LimitAlgo*>`:
   `AsymptoticLimits` *(default)*, `BayesianSimple` *(class `BayesianFlatPrior`)*, `BayesianToyMC`, `ChannelCompatibilityCheck`, `FeldmanCousins`, `FitDiagnostics`, `GenerateOnly`, `GoodnessOfFit`, `HybridNew`, `MarkovChainMC`, `MultiDimFit`, `Significance`.
   *(Legacy names `Asymptotic`, `ProfileLikelihood`, `MaxLikelihoodFit` are **not** registered in `v11.1.0` and exit with code `1003`.)*
2. **Pass 1 (`bin/combine.cpp:130`):** Parses common options (`Main`, `statOptions`, `ioOptions`, `CascadeMinimizer`, `miscOptions`) with `.allow_unregistered()` (no positional args). If `--help` (`-h`) is present, prints common options plus either the selected `-M` method's options (if `-M` was non-default) or all 12 methods' options, and exits `0`.
3. **Pass 2 (`bin/combine.cpp:168-195`):** Looks up `whichMethod` in `methods` (exit `1003` if unknown), appends `it_algo->second->options()`, re-parses strictly (disallowing unregistered options) with positional `datacard` (`-d`), and exits `999` (parse error), `1000` (unknown error), or `1002` (missing datacard).
4. **RNG seeding (`bin/combine.cpp:197-208`):** Default seed `123456`. With `-s -1`, spawns `popen("openssl rand 8", "r")` and reads 4 bytes into `int seed` (exit `2101`/`2102` on failure), then calls `RooRandom::randomGenerator()->SetSeed(seed)`.
5. **Option application & runtime defines (`bin/combine.cpp:247-349`):** Calls `combiner.applyOptions(vm)` and `CascadeMinimizer::applyOptions(vm)` (exit `2001` on exception), `algo->applyOptions(vm)` (exit `2002`), optional `-H` `hintAlgo->applyDefaultOptions()` (exit `1003`), loads `-L` shared libraries, sets `--X-fpeMask`, initializes 16 default `--X-rtd` flags, and applies user `--X-rtd name[=int]` via `atoi()` (last wins; default value `1` when `=` omitted).
6. **Workspace / Datacard loading (`Combine.cc:334-471`):**
   - If input does not end with `.root` or `.hlf`, shells out to `text2workspace.py -m <mass> [--compiled] [--verbose v-1] [--for-fits (if FitDiagnostics or MultiDimFit!)] [-L ...] [--keyword-value ...] '<txtFile>' -b -o roostats-XXXXXX.root <text2workspaceString>`.
   - Opens workspace `-w` (default `w`), loads `ModelConfig` (`--modelConfigName`, default `ModelConfig`) and background `ModelConfig` (`--modelConfigNameB`, default `%s_bonly`). If `mc_bonly` is missing and `--noMCbonly 0`, builds it automatically by replacing the first POI with `_zero_[0]` (or `--defineBackgroundOnlyModelParameters`).
   - Wraps `RooSimultaneous` into `RooSimultaneousOpt` when `--optimizeSimPdf 1` (default).
7. **Exact Parameter Initialization & Freezing Precedence (`Combine.cc:473-805`):**
   1. `--rMin` / `--rMax` applied to first POI `r`; if either is set, `r` is moved to midpoint $0.5(r_{\min} + r_{\max})$.
   2. `--snapshotName` loaded (`assert(loaded)`); `MH` takes snapshot value unless `--overrideSnapshotMass`.
   3. `--setParameterRanges name=lo,hi[:...]` applied (does **not** clamp existing values).
   4. `--setParameters name=val[,...]` applied (unless `--X-rtd SETPARAMETERS_AFTER_NLL`), clamping values into ranges and supporting `RooCategory` discrete indices; updates `mass_` if `MH` is set.
   5. `utils::check_inf_parameters` converts legacy `[-1e30, 1e30]` ranges to unbounded for ROOT $\ge 6.30$.
   6. `--redefineSignalPOIs`: sets named vars floating, sets `ignoreConstraint` attribute on `<name>_Pdf` (dropping constraint terms!), removes them from `nuisances`.
   7. All POIs forced floating (`setConstant(0)`).
   8. `--floatParameters` (`all`, `rgx{...}`, `var{...}`).
   9. `--freezeParameters` (`allConstrainedNuisances`, `rgx{...}`, `var{...}`) — sets constant **and removes from `mc->GetNuisanceParameters()`**.
   10. `--freezeNuisanceGroups` (`group`, `^group` complement) — sets constant **and removes from `mc->GetNuisanceParameters()`**.
   11. `--freezeWithAttributes` — sets constant **and removes from `mc->GetNuisanceParameters()`**.
   12. `--floatAllNuisances 1` — sets remaining `mc->GetNuisanceParameters()` floating; `--freezeAllGlobalObs 1` (default) freezes global observables.
   13. `--expectSignal` (when `-t != 0`): overrides `r` if `r` is a POI (precedence: `--expectSignal` > `--setParameters r=...` > snapshot > default `0.0`).
   14. Saves `"clean"` snapshot (`utils::returnAllVars(w)`), then executes observed/Asimov (`nToys <= 0`) or toy loop (`iToy = 1..nToys`), optionally saving workspace (`--saveWorkspace` after reloading `"clean"`!). Any uncaught exception in `combiner.run` exits `3001`.

### 3.2 Output File Naming & `limit` TTree Schema

#### File Naming Grammar (`bin/combine.cpp:210-277`)
```text
higgsCombine<name>.<Method>.mH<mass>.[<WORD><VALUE>.][<seed>.][quant<q>.]root
```
- `<name>`: `-n` / `--name` (default `Test`).
- `<mass>`: formatted via `%g` from `float` `-m` (default `120.`).
- `<WORD><VALUE>.`: appended in order for every `--keyword-value WORD=VALUE`.
- `<seed>.`: appended **whenever** `runToys > 0 || seed != 123456 || vm.count("saveToys")` (`bin/combine.cpp:211`).
- `quant<q>.`: formatted as `quant%.3f.` when `--expectedFromGrid` (or `--expected`) is explicitly passed.
- Secondary method outputs:
  - `FitDiagnostics`: `<out>/fitDiagnostics<name>.root` (or `.<massName><toyName>root` if `--X-rtd longName`).
  - `MultiDimFit --saveFitResult`: `<out>/multidimfit<name>.root` (contains `RooFitResult` named `fit_mdf`; supports `--X-rtd longName`).
  - `MultiDimFit --robustHesse 1`: `robustHesse<name>.root`.
  - Log file: `combine_logger.out` (printed to stdout if `-v > 0`).

#### Core `limit` TTree & `toys/` Directory Schema (`bin/combine.cpp:280-298`)
Every `higgsCombine*.root` file contains a `TDirectory` named `toys` (empty unless `--saveToys` / `--saveHybridResult` / `--saveChain`) and a `TTree` named `limit`:

| Branch | ROOT Type | Semantics & Method-Specific Overloads |
|---|---|---|
| `limit` | `Double_t` | Primary scalar result: upper limit (`AsymptoticLimits`, `HybridNew`, Bayesian, FC); $Z$ or $p$-value (`Significance`, `HybridNew --significance`); $\mathrm{CL}_s$/$p_\mu$ (`--singlePoint`); best-fit $r$ and interval endpoints (`FitDiagnostics`); GoF statistic (`GoodnessOfFit`); $t_{\text{CCC}}$ (`ChannelCompatibilityCheck`); $r$ in `HybridNew --saveGrid`. |
| `limitErr` | `Double_t` | Uncertainty on `limit`: search half-width (`AsymptoticLimits` observed only; `0` for expected), MC error (`HybridNew`, `MarkovChainMC`, `FeldmanCousins`), `maxError` (`FitDiagnostics`), $\mathrm{CL}_s$/$p$-value error (`HybridNew --saveGrid`). |
| `mh` | `Double_t` | Mass hypothesis (`-m`, promoted from `float`). |
| `syst` | `Int_t` | `withSystematics` flag (`1` if model has constrained nuisances, `0` if none; `-S` CLI option is removed). |
| `iToy` | `Int_t` | `0` for observed data, `-1` for Asimov (`-t -1`), `1..N` for random toys (`-t N`). |
| `iSeed` | `Int_t` | Effective RNG seed (resolved OpenSSL seed if `-s -1`). |
| `iChannel` | `Int_t` | Always `0` (legacy placeholder). |
| `t_cpu`, `t_real` | `Float_t` | CPU / wall time in minutes (currently zeroed in `Combine::mklimit` because timer printout was commented out for deterministic tests, `Combine.cc:325`). |
| `quantileExpected` | `Float_t` | `-1.0` = observed / best-fit; `-2.0` = toy generation truth row (when `--saveToys` is set); `0.025, 0.16, 0.5, 0.84, 0.975` = expected limit quantiles (`AsymptoticLimits`, `HybridNew --expectedFromGrid`) or 68%/95% endpoints (`FitDiagnostics`); `1 - CL` or boundary $p$-value (`MultiDimFit` `singles`/`cross`/`contour2d`/`random`/`impact` [`0.32`]); $\mathrm{CL}_s$/$p$-value (`HybridNew --saveGrid`). |
| `<WORD>` | `std::string` | One branch per `--keyword-value WORD=VALUE`. |
| `trackedParam_<name>` | `Float_t` | Added per parameter matched by `--trackParameters` (comma-separated names or `rgx{...}`). |
| `trackedError_<name>` | `Float_t` | Added per parameter matched by `--trackErrors` (comma-separated names or `rgx{...}`). |
| *Method-added branches* | varies | `MultiDimFit`: `<poi>/F`, `deltaNLL/F`, `nll/D`, `nll0/D` (`--saveNLL`), `trackedParam_*` / `<nuis>/F` (`--saveSpecifiedNuis`/`Func`/`Index`, `--saveInactivePOI`). `AsymptoticLimits --singlePoint`: `r/D`. `GoodnessOfFit` (`KS`/`AD`): `<categoryName>/F` per channel. `FitterAlgoBase --saveNLL`: `nll/D`, `nll0/D`. |

### 3.3 Common Options & Minimizer Tuning Reference

#### Key Common CLI Flags (`bin/combine.cpp` & `src/Combine.cc`)
| Flag | Default | Behavior & Notes |
|---|---|---|
| `-d, --datacard` | *(positional)* | Text datacard or binary `.root` workspace. |
| `-M, --method` | `AsymptoticLimits` | One of the 12 registered methods. |
| `-v, --verbose` | `0` | `-1` very quiet, `0` quiet, `1` verbose, `2+` debug (prints `data/splash.txt` if `> 1`). |
| `-m, --mass` | `120.0` (`float`) | Sets `MH` (unless snapshot loaded without `--overrideSnapshotMass`) and filename `mH<mass>`. |
| `-n, --name` | `Test` | Output filename tag. |
| `-C, --cl` | `0.95` (`float`) | Confidence / credibility level. |
| `--rMin`, `--rMax` | `NaN` (uses model `[0, 20]`) | Overrides first POI bounds and sets initial value to midpoint. |
| `-t, --toys` | `0` | `0` = observed data; `-1` = Asimov; `N > 0` = $N$ toys. |
| `--pickToy` | `0` | Run only toy index `1..N` (added in `v10.5.0`; crashes via `assert(0)` if out of bounds!). |
| `-s, --seed` | `123456` | RNG seed (`-1` draws random seed via `openssl rand 8`). |
| `-H, --hintMethod` | `""` | Pre-runs fast method (with its default options) to bracket `HybridNew`/`MarkovChainMC`/`FeldmanCousins`. |
| `-D, --dataset` | `data_obs` | Alternate dataset: `name`, `file:object`, or `file:workspace:object` (requires binary workspace). |
| `--toysFile` | `""` | Read toys (`toys/toy_i`, `toys/toy_i_snapshot`, `toys/toy_asimov`) or `HypoTestResult`s. |
| `--saveToys`, `--saveWorkspace` | off | Save toys to `toys/` (and `quantileExpected=-2` rows) / save workspace (`clean` snapshot!) to output file. |
| `--expectSignal`, `--expectSignalMass` | `0.0`, `-99.0` | Signal strength / mass for toy & Asimov generation (applies only to POI literally named `r`). |
| `--toysNoSystematics`, `--toysFrequentist` | off | Mutually exclusive toy nuisance modes (`logic_error` if both set). |
| `--bypassFrequentistFit` | off | Skips conditional fit to data in frequentist toys / `AsymptoticLimits`; keeps global-obs re-centering. |
| `--snapshotName`, `--overrideSnapshotMass` | `""`, off | Load workspace snapshot before parameter/range overrides; optionally override snapshot's `MH`. |
| `--setParameters`, `--setParameterRanges` | `""` | Comma-separated `k=v` / colon-separated `k=lo,hi`; both support `rgx{...}`. |
| `--redefineSignalPOIs` | `""` | Promotes vars to POIs; **drops constraint terms** (`ignoreConstraint`). |
| `--floatParameters`, `--freezeParameters` | `""` | Supports `all` (float), `allConstrainedNuisances` (freeze), `rgx{...}` (constrained nuisances), `var{...}` (any `RooRealVar`/`RooCategory`), chained regexes. |
| `--freezeNuisanceGroups`, `--freezeWithAttributes` | `""` | Freeze datacard groups (`^grp` freezes complement) or attributed nuisances. |
| `--floatAllNuisances`, `--freezeAllGlobalObs` | `0`, `1` | Bulk float/freeze flags. |
| `--trackParameters`, `--trackErrors` | `""` | Adds `trackedParam_*` / `trackedError_*` branches; supports `rgx{...}` (skips constants under `rgx{}`). |
| `--keyword-value` | *(repeatable)* | Replaces `$WORD` in datacards and appends `<WORD><VALUE>` to filename + branch to `limit`. |
| `--optimizeSimPdf`, `--rebuildSimPdf` | `1`, `0` | Wrap `RooSimultaneous` in `RooSimultaneousOpt`; rebuild constraints. |
| `--noMCbonly`, `--noDefaultPrior` | `0`, `0` | Silently defaulted to `1` for `MultiDimFit`, `MarkovChainMC`, and `FitDiagnostics --justFit`. |
| `--text2workspace` | `""` | Extra CLI string passed through when invoking `text2workspace.py` on text datacards. |
| `-U, --unbinned`, `--generateBinnedWorkaround`, `--guessGenMode`, `--genBinnedChannels`, `--genUnbinnedChannels` | off / `""` | Controls binned vs. unbinned toy generation per channel. |

#### `CascadeMinimizer` & `FitterAlgoBase` Minimizer Tuning
Supported `(Type, Algo)` pairs (`CascadeMinimizer.cc:41-45`):
- `Minuit`: `Migrad`, `Simplex`, `Combined`, `Scan`
- `Minuit2`: `Migrad`, `Simplex`, `Combined`, `Scan`
- `GSLMultiMin`: `ConjugateFR`, `ConjugatePR`, `BFGS`, `BFGS2`, `SteepestDescent`

| Option | Owner & Default | Purpose |
|---|---|---|
| `--cminDefaultMinimizerType` | `CascadeMinimizer`, `Minuit2` | Global default minimizer type. |
| `--cminDefaultMinimizerAlgo` | `CascadeMinimizer`, `Migrad` | Global default minimizer algorithm. |
| `--cminDefaultMinimizerStrategy` | `CascadeMinimizer`, `1` | `0` = fast (no Hesse), `1` = balanced (default, runs Hesse), `2` = thorough (accurate Hessian). |
| `--cminDefaultMinimizerTolerance` | `CascadeMinimizer`, `0.1` | Minuit EDM tolerance (convergence target is `0.001 * tol * UP` in Minuit2). |
| `--cminDefaultMinimizerPrecision` | `CascadeMinimizer`, `-1.0` | Internal precision (applied only if `> 0`). |
| `--cminFallbackAlgo` | `CascadeMinimizer`, *(repeatable)* | Fallback sequence on `status != 0 && status != 1`: `Type[,Algo],strategy[:tolerance]` (also accepts `;` delimiter). |
| `--cminPoiOnlyFit`, `--cminPreScan`, `--cminSingleNuisFit` | `CascadeMinimizer`, off | Pre-minimization stages: POI-only fit, initial parameter scan, 1D nuisance-by-nuisance fits. |
| `--cminPreFit` | `CascadeMinimizer`, `0` | If $N > 0$, pre-fit with strategy $N-1$ and constrained nuisances frozen. |
| `--cminApproxPreFitTolerance`, `--cminApproxPreFitStrategy` | `CascadeMinimizer`, `0`, `0` | Approximate pre-fit at $\max(\text{arg}, 10\times\text{tol})$ with given strategy. |
| `--cminSetZeroPoint` | `CascadeMinimizer`, `1` | Zero-reference `CachingSimNLL` during fit *(bug: `--cminSetZeroPoint 0` is broken—see §4)*. |
| `--cminInitialHesse`, `--cminFinalHesse`, `--cminOldRobustMinimize` | `CascadeMinimizer`, `0`, `0`, `0` | Call Hesse before/after minimize; legacy `nllutils::robustMinimize` fallback. |
| `--cminRunAllDiscreteCombinations`, `--cminDiscreteMinTol` | `CascadeMinimizer`, off (`runShortCombinations=1`), `0.001` | Exhaustive vs. greedy discrete (`RooMultiPdf`) profiling loop and convergence tolerance on $\Delta\text{NLL}$. |
| `--cminM2StorageLevel` | `CascadeMinimizer`, `0` | Minuit2 covariance history storage (`0` saves RAM). |
| `--robustFit`, `--do95` | `FitterAlgoBase`, `0`, `0` | Manual profile-likelihood crossing search instead of Minos; `--do95` requires `--robustFit 1`. |
| `--stepSize`, `--maxFailedSteps`, `--setCrossingTolerance` | `FitterAlgoBase`, `0.1`, `5`, `0.0001` | Step size (fraction of parameter range), retry cap, and crossing tolerance for `--robustFit 1`. |
| `--setRobustFitAlgo`, `--setRobustFitStrategy`, `--setRobustFitTolerance` | `FitterAlgoBase`, *(default cmin)*, `0`, *(default cmin)* | Minimizer overrides during `--robustFit 1` profiling. |
| `--profilingMode` | `FitterAlgoBase`, `all` | Parameters profiled during error evaluation: `all`, `unconstrained`, `poi`, `none`. |
| `--autoBoundsPOIs`, `--autoMaxPOIs` | `FitterAlgoBase`, `""` | Auto-expand POI range (or upper bound) if fitted within 10% of boundary (`"*"` for all POIs). |
| `--saveNLL`, `--keepFailures`, `--forceRecreateNLL`, `--protectUnbinnedChannels` | `FitterAlgoBase`, off | Save `nll`/`nll0` branches; keep failed fits; recreate NLL per toy; add epsilon dataset for unbinned protection. |
| `--nllbackend` | `FitterAlgoBase`, `combine` | Experimental ROOT 6.30+ NLL backend selector: `combine`, `cpu`, `legacy`, `codegen`. |

### 3.4 Complete Method-by-Method CLI & Output Specification

#### 1. `AsymptoticLimits` (default `-M`)
- **Options & defaults:** `--run` (`both` | `observed` | `expected` | `blind`), `--noFitAsimov` (off), `--rAbsAcc` (`0.0005`), `--rRelAcc` (`0.005`), `--qtilde` (`1`), `--rule` (`CLs` | `Pmu`), `--picky` (off; abort on fit failure), `--strictBounds` (off; treat `--rMax` as hard cap), `--newExpected` (`1`), `--minosAlgo` (`stepping` | `bisection` | `minos` | `new`), `--singlePoint <r>`, `--getLimitFromGrid <file.root>`, `--signalStrengthForExpected` (`0.0`, added `v10.5.1`).
- **Execution order:** Runs `runLimitExpected` first (unless `--run observed`), committing 5 rows (`quantileExpected` = `0.025, 0.16, 0.50, 0.84, 0.975`, `limitErr = 0`), then `runLimit` for observed (committing 1 row with `quantileExpected = -1`, `limitErr` = final bracket half-width). Observed search starts at $r_{\max} = \max(0, \hat{r}) + 3 \max(\sigma_{\hat{r}}, 0.02\Delta r)$, doubles up to 5 times ($32\times$), then refines via damped log-secant/bisection until `limitErr <= max(rRelAcc * limit, rAbsAcc)`.

#### 2. `HybridNew`
- **Shortcuts:** `--LHCmode` (`LHC-limits`, `LHC-significance`, `LHC-feldman-cousins`) and `--frequentist` (sets `generateNuisances=0, generateExternalMeasurements=1, fitNuisances=1`, defaults `testStat=LHC`).
- **Options & defaults:** `--testStat` (`LEP`), `--rule` (`CLs` | `Pmu` | `FC`), `--generateNuisances` (`1`), `--generateExternalMeasurements` (`0`), `--fitNuisances` (`0`), `-T, --toysH` (`500`), `-i, --iterations` (`1`), `--clsAcc` (`0.005`; set `0` to disable adaptive sampling), `--rAbsAcc` (`0.1` in `v11.1.0`; **`0.0` on `main`**), `--rRelAcc` (`0.05`), `--interpAcc` (`0.2`), `--searchAlgo` (`logSecant` | `bisection`), `--singlePoint <expr>`, `--onlyTestStat`, `--saveHybridResult`, `--readHybridResults`, `--grid <file.root>`, `--expectedFromGrid <q>` (default `0.5`), `--clsQuantiles` (`1`), `--fullGrid`, `--saveGrid`, `--noUpdateGrid`, `--fullBToys` (default runs $1/4$ as many $B$-only toys as $S+B$), `--pvalue`, `--signalForSignificance` (`"1"`), `--fork` (`0`; divides `toysH` by `fork`), `--adaptiveToys` (`-1`), `--importantContours` (`"0.68,0.95"`), `--maxProbability` (`0.999`), `--confidenceTolerance` (`0.2`), `--plot <file>`, `--optimizeTestStatistics` (`1`), `--optimizeProductPdf` (`1`), `--newToyMCSampler` (`1`).
- **Grid workflow:** Throw fixed-point jobs (`--singlePoint X --clsAcc 0 -T 500 --saveToys --saveHybridResult -s -1`), `hadd` into `merged.root`, then extract observed (`--readHybridResults --grid=merged.root`) and expected quantiles (`--expectedFromGrid 0.025|0.16|0.5|0.84|0.975`) with identical `-m`.

#### 3. `Significance`
- **Options & defaults:** `--pvalue` (off; report $p$-value instead of $Z$), `--uncapped` (`0`), `--signalForSignificance` (`0.0`), `--tries` (`1`), `--maxTries` (`1`), `--maxRelDeviation` (initialized `0.05`, **bug-overwritten to `0.25` by `maxOutlierFraction_`**), `--maxOutlierFraction` (`0.25`), `--maxOutliers` (`3`), `--preFit` (off; runs raw `RooAbsPdf::fitTo`), `--useMinos` (`1`, actually invokes `ProfiledLikelihoodTestStatOpt`), `--usePLC` (off; invokes `RooStats::ProfileLikelihoodCalculator`), `--bruteForce` (off), `--setBruteForceAlgo` (`scale` | `stepUp[Twice]` | `stepDown[Twice]`), `--scanPoints` (`20`), `--setBruteForceTypeAndAlgo` (`Minuit2,simplex`), `--setBruteForceTolerance` (`1e-4`), `--plot` (`""`, dead code from legacy `runLimit`).
- **Expected vs. toy-based:** Asymptotic expected uses `-t -1 --expectSignal 1 [--toysFrequentist]`. Toy-based significances use `-M HybridNew --LHCmode LHC-significance` (not `-M Significance`).

#### 4. `FitDiagnostics` (inherits `FitterAlgoBase`)
- **Options & defaults:** `--minos` (`poi` | `all` | `none`), `--noErrors` (off), `--out` (`"."`), `--plots` (off), `--rebinFactor` (`1.0`), `--signalPdfNames` (`"shapeSig*"`), `--backgroundPdfNames` (`"shapeBkg*"`), `--saveNormalizations` (off), `--savePredictionsPerToy` (off), `--oldNormNames` (off), `--saveShapes` (off), `--saveWithUncertainties` (off), `--saveOverallShapes` (off), `--numToysForShapes` (`200`), `--filterString` (`""`), `--justFit` (off; S+B only, no `fitDiagnostics*.root`), `--skipBOnlyFit` (off), `--skipSBFit` (off), `--initFromBonly` (off; disabled if `--minos != none`), `--customStartingPoint` (off), `--robustHesse` (`0`), `--ignoreCovWarning` (off), plus inherited `--preFitValue` (`1.0`), `--robustFit`, `--do95`, `--stepSize`, etc.
- **`fitDiagnostics<name>.root` structure:**
  - `RooFitResult`: `fit_b`, `fit_s`, `nuisances_prefit_res` (only for `currentToy_ < 1`, i.e., observed/Asimov/first toy).
  - `RooArgSet`: `nuisances_prefit`; with `--saveNormalizations`: `norm_prefit`, `norm_fit_b`, `norm_fit_s` (`RooConstVar` named `<ch>/<proc>` or raw name with `--oldNormNames`; extended/shape models only—for counting cards add `shapes * * FAKE`).
  - `TTree`: `tree_prefit`, `tree_fit_b`, `tree_fit_sb` containing `fit_status` (`= 100*hesse + 10*minos + minuit`; `-1` on failure), `<poi>`, `<poi>Err`, `<poi>LoErr`, `<poi>HiErr`, `numbadnll`, `nll_min`, `nll_nll0` (`tree_fit_sb` only), every global observable (`<nuis>_In`), every constrained nuisance (`<nuis>`), and (with `--savePredictionsPerToy`) `n_exp[_final]_bin<ch>_proc_<proc>[_<i>]`.
  - Directories (`--saveShapes`): `shapes_prefit/`, `shapes_fit_b/`, `shapes_fit_s/` *(note: `nonstandard.md:190` mistakenly writes `shapes_fit_sb`)*, each containing per-channel subdirectories with `data` (`TGraphAsymmErrors`, Garwood 68% Poisson bars), `<process>` (`TH1F`), `total_signal`, `total_background`, `total`, and `total_covar` (`TH2F`); plus concatenated cross-channel shapes & `overall_total_covar` when `--saveOverallShapes` is set.
  - With `--plots`: `TH2D` `covariance_fit_b`, `covariance_fit_s` *(actually correlation histograms!)* and per-category/observable `RooPlot`s `*_prefit`, `*_fit_b`, `*_fit_s` (+ linear & logy `.png`s).
- **Post-processing:** `test/diffNuisances.py` (`--vtol 0.30`, `--stol 0.10`, `--vtol2 2.0`, `--stol2 0.50`, `-a/--all`, `-A/--abs`, `-p/--poi r`, `-f text|latex|twiki|html`, `-g out.root`, `--pullDef`, `--skipFitS`, `--skipFitB`, `--sortBy correlation|impact`, `--regex`), `test/mlfitNormsToText.py`, `test/plotParametersFromToys.C`.

#### 5. `MultiDimFit` (inherits `FitterAlgoBase`)
- **All `--algo` values (`MultiDimFit.cc:128-150`):**
  1. `none` *(default)*: Global ML fit only; writes 1 row (`quantileExpected = -1`) to `limit`.
  2. `singles`: 1D profile-likelihood 68% (or `--cl`) intervals for each `-P` parameter independently (other POIs treated as unconstrained nuisances if `--floatOtherPOIs 1`).
  3. `cross`: Joint $k$-D $\chi^2_k$ bounding-box extrema along each active POI (`doBox`).
  4. `contour2d`: 2D $\chi^2_k$ contour via Minos-like boundary tracing (`--points`).
  5. `random`: Evaluates profiled NLL at `--points` random POI points, recording $p$-value in `quantileExpected`.
  6. `fixed`: Evaluates `deltaNLL` at a single fixed POI point `--fixedPointPOIs k1=v1,k2=v2,...` (batchable via `combineTool.py --fromfile points.csv`).
  7. `grid` & `grid3x3`: Scans fixed grid of `~points` total points (or exact per-POI counts via `--gridPoints n1,n2,...`), partitionable with `--firstPoint` / `--lastPoint` (0-indexed). By default points are cell-centered; `--alignEdges 1` places points on min/max endpoints. `grid3x3` uses a 3×3 neighborhood refinement (`G3x3`, undocumented).
  8. `impact`: Computes 1D nuisance impacts; silently defaults `--floatOtherPOIs 1` and `--saveInactivePOI 1`, committing `quantileExpected = 0.32` rows at $\hat{\theta}_i \pm \sigma_i$.
  9. `stitch2d`: **Registered in `applyOptions` (`MultiDimFit.cc:144`), but body of `doStitch2D` is completely commented out** (no-op after checking 2D)!
  *(Note: there is NO `--algo mus` in Combine `v11.1.0` or `main`.)*
- **Key options & defaults:** `-P, --parameters` (all POIs), `--floatOtherPOIs` (`0`), `--points` (`50`), `--gridPoints` (`""`), `--firstPoint` (`0`), `--lastPoint` (`UINT_MAX`), `--alignEdges` (`0`), `--squareDistPoiStep` (off; quadratic point spacing denser near midpoint/best-fit), `--autoRange` (`-1.0`; $\hat{p} \pm X\sigma$), `--centeredRange` (`-1.0`; $\hat{p} \pm X$), `--skipInitialFit` (off), `--fastScan` (off), `--maxDeltaNLLForProf` (`200.0`), `--startFromPreFit` (`0`), `--skipDefaultStart` (`0`), `--setParametersForGrid` (`""`), `--saveFitResult` (off; writes `multidimfit<name>.root`), `--out` (`"."`), `--saveInactivePOI` (`0`), `--saveSpecifiedNuis` (`""`; supports `all` for constrained nuisances), `--saveSpecifiedFunc` (`""`), `--saveSpecifiedIndex` (`""`), `--robustHesse` (`0`), `--robustHesseLoad`/`Save` (`""`), `--pointsRandProf` (`0`; forces `saveInactivePOI=1`), `--randPointsSeed` (`0`), `--setParameterRandomInitialValueRanges` (`""`).
- **Best-fit snapshots:** `--saveWorkspace` saves `"MultiDimFit"` snapshot into `higgsCombine*.root` (`MultiDimFit.cc:269`), reloadable via `-d higgsCombine...root -w w --snapshotName MultiDimFit`.

#### 6. `GoodnessOfFit`
- **Options & defaults:** `--algorithm` (**required, no default**; `saturated`, `KS`, `AD`; `--algo` works via boost prefix matching), `--fixedSignalStrength` (`0.0`, only fixed if explicitly passed), `--setParametersForFit` (`""`), `--setParametersForEval` (`""`), `--plots` (off; writes `GoodnessOfFit/<data>_cdf`, `_edf`, `_diff` for KS/AD).
- **Collection & plotting:** `combineTool.py -M CollectGoodnessOfFit --input data.root toys.root -m 125.0 -o gof.json` + `plotGof.py gof.json --statistic saturated` (automatically filters `-1` sentinel toys).

#### 7. `ChannelCompatibilityCheck` (inherits `FitterAlgoBase`)
- **Options & defaults:** `--fixedSignalStrength` (`0.0`, floating unless passed), `-g, --group` (repeatable; `<substring>` or `<substring>=<rMin>,<rMax>`), `--saveFitResult` (off; writes `fit_nominal` & `fit_alternate` into `higgsCombine*.root`), `--runMinos` (`1`). Requires `RooSimultaneous` PDF. Plotted with `test/plotting/cccPlot.cxx`.

#### 8. `BayesianSimple`, `BayesianToyMC`, & `MarkovChainMC`
- `BayesianSimple`: `--maxDim` (`4`).
- `BayesianToyMC`: `--integrationType` (`toymc`), `--tries` (`1`), `-i, --numIters` (`1000`), `--hintSafetyFactor` (`5.0`), `--twoPoints`.
- `MarkovChainMC`: `-i, --iteration` (`10000`), `--tries` (`10`), `-b, --burnInSteps` (`200`), `--burnInFraction` (`0.25`), `--adaptiveBurnIn` (`0`), `--proposal` (`ortho` | `gaus` | `uniform` | `fit`), `--runMinos`, `--noReset`, `--updateHint`, `--updateProposalParams` (`0`), `--propHelperWidthRangeDivisor` (`5.0`), `--alwaysStepPOI` (`1`), `--propHelperUniformFraction` (`0.0`), `--debugProposal` (`0`), `--cropNSigmas` (`0`), `--truncatedMeanFraction` (`0.0`), `--adaptiveTruncation` (`1`), `--hintSafetyFactor` (`5.0`), `--saveChain`, `--noSlimChain`, `--mergeChains`, `--readChains`, `--discreteModelPoints`. Debugged with `debugChains.py` (added `v10.5.1`).

#### 9. `FeldmanCousins` & 10. `GenerateOnly`
- `FeldmanCousins`: `--rAbsAcc` (`0.1`), `--rRelAcc` (`0.02`), `--toysFactor` (`1.0`).
- `GenerateOnly`: No method-specific options; turns off `limit` TTree fill (`toggleGlobalFillTree(false)`) and relies entirely on `Combine::run()`'s toy/Asimov loop (`-t -1` or `-t N`, `--saveToys`, `--toysFrequentist`, `--toysNoSystematics`, `--bypassFrequentistFit`, `--snapshotName`, `--expectSignal`).

### 3.5 Runtime Defines (`--X-rtd`) Inventory

`bin/combine.cpp:315-334` initializes 16 **"CMSDAS Defaults"** to `1` (or `2`) before parsing user `--X-rtd name[=int]` flags:

| Category | Runtime Define (`--X-rtd`) | Default | Effect |
|---|---|---|---|
| **Bounds** | `OPTIMIZE_BOUNDS` | `1` | `FitterAlgoBase` removes bounds on nuisances tagged `optimizeBounds` during fits (`FitDiagnostics`, `MultiDimFit`, `ChannelCompatibilityCheck`) and restores them afterward. |
| **Bounds** | `UNBOUND_GAUSSIANS` | `0` | Removes min/max bounds on all `RooGaussian`-constrained nuisances in `FitterAlgoBase`. |
| **Minimizer** | `MINIMIZER_no_analytic` | `0` | Disables analytic Barlow–Beeston profiling in `CachingSimNLL`; hands bin MC-stat nuisances to Minuit. |
| **Minimizer** | `MINIMIZER_optimizeConst` | `2` | Passed to `RooMinimizer::optimizeConst()` for non-`CachingSimNLL` NLLs. |
| **Minimizer** | `MINIMIZER_rooFitOffset` | `1` | Passed to `RooMinimizer::setOffsetting()` for non-`CachingSimNLL` NLLs. |
| **Minimizer** | `MINIMIZER_MaxCalls` | `0` (unlimited) | Sets `RooMinimizer::setMaxFunctionCalls` and `setMaxIterations`. |
| **Minimizer** | `MINIMIZER_freezeDisassociatedParams` / `MINIMIZER_multiMin_maskChannels` / `MINIMIZER_skipDiscreteIterations` | `0` | Discrete profiling (`RooMultiPdf`) parameter freezing, channel masking, and skipping discrete loops. |
| **Fitter** | `FITTER_NEW_CROSSING_ALGO`, `FITTER_DYN_STEP`, `FITTER_BOUND`, `FITTER_NEVER_GIVE_UP` | `0` | Tune `FitterAlgoBase` crossing search (`--robustFit 1`). |
| **Fitter** | `SETPARAMETERS_AFTER_NLL`, `NO_INITIAL_SNAP`, `longName` | `0` | Delay `--setParameters` until after NLL build; skip `"clean"` snapshot; include mass/toy tags in `fitDiagnostics`/`multidimfit` filenames. |
| **Asimov/Toys** | `TMCSO_AdaptivePseudoAsimov`, `TMCSO_PseudoAsimov`, `TMCSO_GenBinned`, `TMCSO_GenBinnedWorkaround` | `1`, `0`, `0`, `0` | Control Pseudo-Asimov heuristic and toy generation mode. |
| **CachingNLL** | `ADDNLL_RECURSIVE`, `ADDNLL_GAUSSNLL`, `ADDNLL_HISTNLL`, `ADDNLL_CBNLL`, `ADDNLL_PRODNLL`, `ADDNLL_HFNLL`, `ADDNLL_HISTFUNCNLL`, `ADDNLL_ROOREALSUM_FACTOR`, `ADDNLL_ROOREALSUM_NONORM`, `ADDNLL_ROOREALSUM_BASICINT`, `ADDNLL_ROOREALSUM_KEEPZEROS`, `ADDNLL_ROOREALSUM_CHEAPPROD` | all `1` | Combine's custom cached NLL specializations (plus `ADDNLL_MULTINLL`, `NO_ADDNLL_FASTEXIT`, `GENTLE_LEE`, `SIMNLL_NO_LEE`, `SIMNLL_FASTGAUSS`, `SIMNLL_GROUPCONSTRAINTS`, `REMOVE_CONSTANT_ZERO_POINT`, `FAST_VERTICAL_MORPH`, all default `0`). |

### 3.6 Debugging & `combineTool.py` Orchestration

- **Fit debugging (`docs/part3/debugging.md`):** `combineTool.py -M FastScan -w workspace.root:w [-d toys.root:toys/toy_asimov]` evaluates 1D NLL slices plus numerical 1st and 2nd derivatives for every parameter independently (holding others at nominal), diagnosing NLL kinks/discontinuities near the minimum.
- **Batch/Grid splitting (`docs/part3/runningthetool.md:232-359`):** `combineTool.py` wraps `combine` with `--job-mode condor|crab3|interactive`, `--sub-opts`, `--custom-crab`, `--task-name`, `--dry-run`, `--singlePoint MIN:MAX:STEP` (+ `--merge N`), `--split-points N` (for `MultiDimFit --algo grid`), `--fromfile points.csv` (for `--algo fixed`), `-M Impacts` (`--doInitialFit`, `--doFits`, `--parallel`, `-o impacts.json`), `-M CollectGoodnessOfFit`, and `-M HybridNewGrid` (JSON-driven 2D Feldman–Cousins).

### 3.7 Evolution from `v10.3.1` $\to$ `v11.1.0` $\to$ `main`

| Version / Commit | Core Method / CLI Change |
|---|---|
| `v10.3.2` (#1166) | Added value clamping for `RooRealVar` parameters. |
| `v10.4.1` (#1137) | Analytical Barlow–Beeston performed prior to likelihood evaluation. |
| `v10.4.2` (#1195) | Fixed `combineCreateNLL` arguments in `FitDiagnostics`. |
| `v10.5.0` (#1200, #1201) | Added `--pickToy` to run single toy index `1..N`; clarified `-D` vs. `--toysFile` for frequentist toys. |
| `v10.5.1` (#1128, #1209, #1215, #1226, #1236) | Added `AsymptoticLimits --signalStrengthForExpected`; throw runtime error when CLI sets parameter outside range; fixed `CascadeMinimizer::minos()` return code (`iret != -1`); added `debugChains.py`. |
| `v10.6.0` (#1238, #1245) | Drop inactive systematic lines; keyword expansion option. |
| `v10.6.1` (#1243, #1244, #1247) | Replaced `RooRealVar::removeRange()`; fixed Bayesian + discrete nuisance guard (`BayesianSimple \|\| MarkovChainMC`); fixed float-nuisance split delimiter; added `pixi` installation. |
| `v11.0.0`–`v11.1.0` | Targets CMSSW `16_0_0` / ROOT `6.36.07`; discrete profiling docs; RooFit cache/schema fixes; DCB numerical stability; CRAB doc updates. |
| `main` (`684754e`, `ed1b39f`) | **Breaking convergence fix in `HybridNew`:** default `rAbsAcc` changed from `0.1` $\to$ `0.0`, and convergence now requires **both** `rAbsAcc` and `rRelAcc` (`std::min`, with `0` disabling one criterion; rejecting negative or both-zero values). |
| `main` (`53243d9`, `5c37300`) | **Two `GoodnessOfFit` KS/AD bugfixes:** match split datasets to `binNames_` by name instead of index; set AD to `+infinity` (not NaN/0) when data falls where model CDF is `0`. |
| `main` (`1b40285`, `6983f28`) | **`FitDiagnostics` pre-fit fix:** run pre-fit nuisance fit with `"combine"` backend again; exclude `RooUniform` flat constraints (`lnU`, `shapeU`, `unif`) and freeze unconstrained parameters during pre-fit so Hesse doesn't collapse all pre-fit errors to `0` (issue #600); pass `RooFit::Scaling(false)` to `createHistogram` and support `CMSHistSum`. |
| `main` (`27dfdc1`, `f5895f9`, `cf375fc`, `da79bd4`, `17200e9`) | `CascadeMinimizer::save()` preserves constant BB params for ROOT 6.34+ `RooFitResult` safety; rebuild minimizer on final floating pass for non-`combine` backends; channel masks & codegen gradients on RooFit backends; `ChannelCompatibilityCheck` copies `extraConstraints` & `channelMasks` onto `newsim`; `FitterAlgoBase::doFit` replaces unsafe `CachingSimNLL&` cast with `nll->setData(data, false)`; `AsymptoticLimits::getCLs` avoids overwriting `r` when restoring previous fit params; initialize `mass`/`limit`/`limitErr` in `combine.cpp`. |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

Combine's C++ engine accumulated over 15 years of LHC Run 1–3 analyses carries severe legacy quirks, silent traps, and doc-vs-code divergences:

1. **Documentation vs. Code Contradiction — `--rule CLsplusb` Throws!**  
   Both `commonstatsmethods.md:42` (`AsymptoticLimits`) and `commonstatsmethods.md:301` (`HybridNew`) instruct users to pass `--rule CLsplusb`. In `AsymptoticLimits.cc:78-80` and `HybridNew.cc:233-242`, `--rule CLsplusb` throws `std::invalid_argument("Rule must be either 'CLs' or 'Pmu'")`! The real flag is `--rule Pmu`.
2. **`--cminSetZeroPoint 0` Is Completely Broken (`CascadeMinimizer.cc:737, 782`):**  
   Registered with `->default_value(true)`, then overwritten in `applyOptions()` by `setZeroPoint_ = vm.count("cminSetZeroPoint")`. Because `vm.count()` is always `1` for any defaulted or provided option, passing `--cminSetZeroPoint 0` silently leaves `setZeroPoint_ = true`!
3. **Invalid Minimizer Names Exit With Status `0` (Success!):**  
   In `CascadeMinimizer.cc:789-791, 822-824, 831-833`, unrecognized `--cminDefaultMinimizerType`/`Algo` or malformed `--cminFallbackAlgo` print an error to `stderr` and call `exit(0)`, tricking Condor/CRAB/CI scripts into treating failed jobs as succeeded.
4. **68% vs. $1\sigma$ Error-Level Split & `MINIMIZER_no_analytic` Side Effect (`FitterAlgoBase.cc:242`, `CascadeMinimizer.cc:108-112`):**  
   `FitterAlgoBase` sets `delta68 = 0.5 * chisquared_quantile_c(1 - 0.68, ndim) = 0.494473` (not `0.5`!). Under default analytic Barlow–Beeston, `CascadeMinimizer::improve()` and `minos()` call `remakeMinimizer()`, silently resetting RooMinimizer's error level back to RooFit's default `0.5`, so Minos and Hesse use `0.5` while `--robustFit 1` uses `0.494473` ($0.55\%$ narrower!). Passing `--X-rtd MINIMIZER_no_analytic` stops `remakeMinimizer()`, keeping `0.494473` through Minos and Hesse—shrinking `rErr` and covariance uncertainties by $\sim 1.1\%$ even on cards with *no* Barlow–Beeston parameters!
5. **`Significance.cc` Legacy Baggage & Bugs:**
   - **Default bug (`Significance.cc:58`):** `maxRelDeviation` uses `->default_value(maxOutlierFraction_)` (`0.25`) instead of `maxRelDeviation_` (`0.05`).
   - **Out-of-bounds median bug (`Significance.cc:158`):** For even `nresults` under `--tries > 1`, computes `0.5*(limits[nresults/2] + limits[nresults/2+1])`—off by +1 and reading past `limits.end()` when `nresults == 2`!
   - **Dead `ProfileLikelihood` code:** `runLimit()`, `upperLimitWithMinos()`, `upperLimitBruteForce()`, and `--plot` are unreachable (`Significance.cc:150` commented out `doSignificance_` dispatch). `--useMinos` (default `true`) actually calls `ProfiledLikelihoodTestStatOpt`, not Minos.
   - **Sentinel collision (`Significance.cc:266`):** In `--bruteForce --uncapped 1`, `q0 == -1` is the failure sentinel, colliding with a valid negative $q_0 = -1$.
6. **`FitDiagnostics` Hidden Traps:**
   - **`covariance_fit_b` / `covariance_fit_s` are actually CORRELATION matrices** (`res->correlationHist()`, `FitDiagnostics.cc:355, 484`), despite their object names and `nonstandard.md:30-31` calling them covariance matrices!
   - **Directory name typo in docs:** `nonstandard.md:190` lists `shapes_fit_sb`, whereas `FitDiagnostics.cc` creates `shapes_fit_s`.
   - **Bound-distance fallback on missing asymmetric errors (`FitDiagnostics.cc:511-512`):** Whenever `fabs(hiErr) < 0.001*maxError` (e.g., `--robustHesse 1` where `asymError` is unset, or failed Minos), Combine overwrites `hiErr`/`loErr` with distance to `rMax`/`rMin` (printing e.g. `4.40 -4.40/+15.60`).
   - **Crash on `--saveShapes -t N` ($N > 1$):** Hits `assert(0)` on toy #2 (`FitDiagnostics.cc:170`).
   - **Silent `--saveWithUncertainties` suppression:** If `covQual() < 3` (without `--robustHesse 1` or `--ignoreCovWarning`), uncertainties are silently zeroed.
   - **Empty-fit failure when no non-BB nuisances exist:** With analytic BB enabled and no other floating nuisances, the B-only fit has 0 floating parameters $\implies$ failed `fit_b` (`status = -1`, `-999` branches, no `shapes_fit_b`).
7. **`Combine.cc` Driver Traps:**
   - **Text datacard auto-injects `--for-fits`** (`Combine.cc:361`) ONLY for `FitDiagnostics` and `MultiDimFit`, causing subtle workspace differences compared to running `text2workspace.py` manually without `--for-fits`. Running toy methods directly on text datacards is also non-reproducible (`runningthetool.md:159`).
   - **`--hintStatOnly` is a commented-out no-op** (`Combine.cc:299-305`), and `-S 0` was removed while leaving the `syst` TTree branch hardcoded to `1` (`Combine.cc:119`).
   - **Freeze/float priority doc mismatch:** `runningthetool.md:64` claims `--floatAllNuisances` overrides `--freezeParameters` / `--freezeNuisanceGroups`, but `Combine.cc:694-755` removes frozen parameters from `mc->GetNuisanceParameters()` *before* line 801 executes `--floatAllNuisances`, so `--floatAllNuisances` cannot unfreeze parameters frozen on the same CLI!
   - **`--trackParameters rgx{...}` silently skips constant parameters** (`Combine.cc:1276`), whereas explicit names track constants.
   - **`-t N --toysFrequentist` bypasses `combineCreateNLL`** and hardcodes `minim.setStrategy(1)` (`Combine.cc:1020-1022`), ignoring `--cminDefaultMinimizerStrategy` and `--nllbackend`.
   - **Resource & crash bugs:** `-s -1` leaks `FILE *rpipe = popen("openssl rand 8", "r")` (`bin/combine.cpp:199`); invalid `--pickToy` crashes with `assert(0)` (`bin/combine.cpp:215`); stale docs still cite removed `-M ProfileLikelihood` and `-M Asymptotic` (`runningthetool.md:227, 296`).
8. **`AsymptoticLimits` Numerical Pathologies:**
   - **Low-CL expected limit failure (`AsymptoticLimits.cc:562, 586`):** Stepping/bisection stops early whenever `|NLL - threshold| < 0.05 * minim2.tolerance()` (`0.005` at default tol `0.1`). For low `--cl` (e.g. `0.2`–`0.3`), the target $\Delta\text{NLL}$ itself is $\mathcal{O}(0.01)$, producing errors up to 46% unless `--cminDefaultMinimizerTolerance` is tightened.
   - **State mutation between expected and observed fits (`AsymptoticLimits.cc:284, 551, 572`):** Without `--strictBounds`, expected limit stepping expands `rMax` to `1.1 * rCross` and leaves it expanded for the subsequent observed fit (affecting fits whose unconstrained $\hat{r}$ exceeds initial `--rMax`).
   - **Observed search hard cap (`AsymptoticLimits.cc:234-249`):** Doubles `rMax` at most 5 times from $\max(0, \hat{r}) + 3 r_{\text{err}}$, capping the search at $32(\hat{r} + 3 r_{\text{err}})$ and silently returning the cap if initial `--rMax` was far below the limit.
   - **Fragile `--getLimitFromGrid` (`AsymptoticLimits.cc:720-723`):** Indexes `6*rind + iq` blindly without checking `quantileExpected`!
   - **Hidden Asimov warning (`AsymptoticLimits.cc:419-422`):** The `Best fit of asimov dataset is at r = ...` warning only logs when `-v > 0` (off at default `-v 0`).
9. **`HybridNew` Gotchas:**
   - **Pre-`main` `rAbsAcc` bug (`v11.1.0`):** Stopping when *either* $\Delta r < 0.1$ or $\Delta r / r < 0.05$ meant limits with $r \ll 1$ (e.g. $r \approx 0.05$) stopped immediately with $> 100\%$ relative error! Fixed on `main` (`rAbsAcc = 0`, requiring both).
   - **`--noUpdateGrid` + `--expectedFromGrid` hazard:** Documented as producing wrong test statistic values unless the grid was created compatibly (`commonstatsmethods.md:567`).
   - **`--fork N`:** Silently divides `--toysH` by `N` (`HybridNew.cc:231`) and causes batch-system instability.
   - **`LHC-feldman-cousins` without `--singlePoint`:** Rejected in `applyOptions` unless `--readHybridResults` is set; 1D interpolation assumes cross-section-like unimodality.
10. **`MultiDimFit`, `GoodnessOfFit`, `ChannelCompatibilityCheck`, & `MarkovChainMC` Traps:**
    - `GoodnessOfFit` requires `--algorithm` (no default), while `MultiDimFit` uses `--algo` (default `none`); `commonstatsmethods.md:650` writes `--algo=saturated` only because `boost::program_options` accepts unambiguous prefixes!
    - In `GoodnessOfFit` `v11.1.0`: `KS`/`AD` mix up multi-channel branch assignment (`datasets[i]` vs. `binNames_[i]`, fixed on `main`), `AD` divides by zero on zero-CDF support (fixed to `+inf` on `main`), `KS` *sums* per-channel maxima instead of taking the global max, empty-channel `-1` values are summed into total `limit`, and unbinned datasets are quantized to observable bin upper edges.
    - `MultiDimFit --algo stitch2d` is a commented-out no-op; `--do95` throws unless `--robustFit 1`; `--algo impact` silently sets `floatOtherPOIs=1` & `saveInactivePOI=1`; `maxDeltaNLLForProf` has a copy-pasted help string.
    - `ChannelCompatibilityCheck` in `v11.1.0` drops `RooSimultaneousOpt` channel masks and extra constraints in `newsim` (fixed on `main`).
    - `MarkovChainMC` hides default `burnInFraction = 0.25`; `--saveChain` writes raw un-burned chains (burn-in flags have no effect on saved chains!).

### Phase 3 Source Verification Requests
To validate full algorithmic equivalence and edge-case semantics during Phase 3 C++ deep-dive audits, the following targeted source inspections are requested:
1. **Minimizer cascades & discrete profiling (`src/CascadeMinimizer.cc` lines 400–725, `src/FitterAlgoBase.cc` lines 335–685):** Trace `minimize()`, `multipleMinimize()`, `findCrossing()` (both default and `FITTER_NEW_CROSSING_ALGO` / `FITTER_DYN_STEP`), and `nllutils::robustMinimize()`, plus how `MINIMIZER_no_analytic` alters error levels and fit step counts across `improve`/`hesse`/`minos`.
2. **`HybridNew` test-statistic evaluation & RooStats integration (`src/HybridNew.cc` lines 550–1759, `src/ProfiledLikelihoodRatioTestStatExt.cc`, `src/SimplerLikelihoodRatioTestStatExt.cc`, `src/BestFitSigmaTestStat.cc`):** Verify exact definitions of `LEP`, `TEV`, `LHC`, `LHCFC`, `Profile`, `MLZ`, factor-of-2 handling, `eval()` adaptive toy loops, `clsQuantiles`, `applyExpectedQuantile()`, and `readGrid()`/`expoFit` interval extraction.
3. **`FitDiagnostics` covariance resampling, shapes, & `RobustHesse` (`src/FitDiagnostics.cc` lines 580–1280, `src/RobustHesse.cc`, `src/CMSHistErrorPropagator.cc`, `src/CMSHistSum.cc`):** Audit `getNormalizations()`, `CovarianceReSampler`, `ToySampler`, `CropUnderflows` ($10^{-9}$ empty-bin floor), `total_covar` / `overall_total_covar` accumulation, and `RobustHesse`'s parameter-dropping eigenvalue regularization.
4. **`GoodnessOfFit` & `AsimovUtils` internals (`src/AsimovUtils.cc`, `src/ToyMCSamplerOpt.cc`, `src/CachingNLL.cc` `clearConstantZeroPoint`):** Verify exact behavior of `asimovDatasetWithFit` vs. `asimovDatasetNominal` under global-observable bounds (e.g. `gmN` bounds) and `SimNLLBase` constant-zero-point semantics for `saturated` GoF and `ChannelCompatibilityCheck`.
5. **Parameter-range & regex utilities (`src/utils.cc` + `combine_main/src/CombineUtils.cc`):** Verify `setModelParameters`, `setModelParameterRanges`, `check_inf_parameters`, and `v10.5.1` out-of-range runtime error (#1209) vs. `v10.3.2` clamping (#1166).

---

## 5. User Mental Model & UX Friction

### Expected Physicist Mental Model & Familiar Conventions
CMS physicists are trained (via CMSDAS / Combine tutorials and HIG PAG pre-approval checklists) around a canonical, composable sequence of CLI calls sharing uniform vocabulary:
1. **Model build:** `combineCards.py` $\to$ `text2workspace.py [-P PhysicsModel] [--channel-masks]` $\to$ `workspace.root`.
2. **Fast blinded sensitivity:** `combine -M AsymptoticLimits card.root --run blind` and `combine -M Significance card.root -t -1 --expectSignal 1`.
3. **Fit validation & pulls:** `combine -M FitDiagnostics card.root --saveShapes --saveWithUncertainties [--robustFit 1] [--robustHesse 1]` $\to$ `diffNuisances.py` + pre/post-fit stack plots + `combineTool.py -M FastScan` when fits fail.
4. **Impacts & NLL scans:** `combineTool.py -M Impacts` (`MultiDimFit --algo impact`) $\to$ `plotImpacts.py`; `combine -M MultiDimFit --algo grid --points N` $\to$ `plot1DScan.py`; snapshot freezing (`--saveWorkspace` $\to$ `--snapshotName MultiDimFit --freezeParameters ...`) for stat-only vs. syst-breakdown scans.
5. **Model validation:** `combine -M GoodnessOfFit --algo saturated` (data + `-t 500 --toysFrequentist`) $\to$ `CollectGoodnessOfFit` + `plotGof.py`; `ChannelCompatibilityCheck` for multi-category consistency.
6. **Exact low-count / publication limits & FC contours:** `combineTool.py -M HybridNew --LHCmode LHC-limits --singlePoint a:b:step --clsAcc 0 -T 2000 --saveToys --saveHybridResult --job-mode condor` $\to$ `hadd` $\to$ `--readHybridResults --grid=merged.root [--expectedFromGrid q]`.

Conventions that feel deeply natural to users and should be respected for familiarity: the `-M <Method>` dispatch, `-m` / `-n` / `-s` / `-t -1` / `--expectSignal` / `--setParameters` / `--setParameterRanges` / `--freezeParameters` / `--redefineSignalPOIs` vocabulary, `higgsCombine*.root` + `limit` TTree (`limit`, `limitErr`, `quantileExpected`), and JSON formats (`impacts.json`, `gof.json`).

### Severe UX Pain Points & Ergonomic Friction in Combine
1. **Fragile multi-step boilerplate for everyday tasks:** Computing impacts requires 4 separate invocations (`text2workspace`, `--doInitialFit`, `--doFits` spawning 60–500 jobs, `-o impacts.json`, `plotImpacts.py`); GoF requires 4 commands; `HybridNew` expected limits require 6 separate invocations (grid generation + `hadd` + 1 observed + 5 `--expectedFromGrid` calls).
2. **Cryptic, silent, or misreported failures:** `exit(0)` on invalid minimizer names; `assert(0)` aborts on `--pickToy` or `--saveShapes -t 2`; silent suppression of `--saveWithUncertainties` unless you inspect `combine_logger.out`; `Best fit of asimov dataset` warning hidden at default `-v 0`; `--robustHesse 1` printing bound-distances as 68% errors; `--cminSetZeroPoint 0` silently ignored.
3. **Inconsistent CLI naming & hidden method interactions:** `--algo` (`MultiDimFit`) vs. `--algorithm` (`GoodnessOfFit`); `--pvalue` vs. docs saying `--pval`; `--rule Pmu` vs. docs saying `--rule CLsplusb`; `shapes_fit_s` vs. docs saying `shapes_fit_sb`; `covariance_fit_s` actually storing correlations; `-M FitDiagnostics` requiring `shapes * * FAKE` to save normalizations on counting cards; hidden `--for-fits` injection on text datacards; silent flipping of `--noMCbonly` / `--noDefaultPrior` per method.
4. **Black-box minimizer fragility & opaque `RooFit` stack:** Physicists routinely resort to cargo-cult flag strings (`--cminDefaultMinimizerStrategy 0 --cminDefaultMinimizerTolerance 0.01 --cminFallbackAlgo Minuit2,Migrad,0:0.1 --X-rtd MINIMIZER_analytic --X-rtd FITTER_NEW_CROSSING_ALGO --robustFit 1 --robustHesse 1`) without clear diagnostics of *which* nuisance or bin caused non-convergence, flat directions, or multiple minima.
5. **Painful boundary & range semantics:** `FitterAlgoBase` removes Gaussian nuisance bounds while `AsymptoticLimits`, `Significance`, and `GoodnessOfFit` keep `[-7, 7]` / `[-4, 4]`, causing subtle numerical discrepancies between methods on the same datacard. Leaving an unconstrained parameter outside `--setParameterRanges` silently freezes it at the midpoint inside Minuit.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Status taxonomy relative to `combine-fit` v0.3.2 (`combine_fit_baseline.md`): `Covered`, `Partial`, `Missing`, or `Intentionally Divergent`.

| Feature / Method / Construct | Combine v11.1.0 (+`main`) Behavior | `combine-fit` v0.3.2 Status | Nuances & Notes |
|---|---|---|---|
| **CLI parser & `combine` drop-in wrapper** | Two-pass `boost::program_options`; `higgsCombine*.root` (`limit` TTree + `toys/` dir); `fitDiagnostics*.root`; `--keyword-value`, `-m`, `-n`, `-s`, `-D`. | **Partial** | `combine-fit combine` emulates boost parsing rules, float precision, OpenSSL-equivalent `-s -1`, and uncompressed ROOT writing via `hep-root`. Missing: `-D` alternate dataset, `--keyword-value`, `--toysFile`, `--saveToys`, `--saveWorkspace`, `--snapshotName`, `--trackParameters`/`--trackErrors`, `RooWorkspace` input, `-P` physics models, `rgx{}`/`var{}`/`allConstrainedNuisances` patterns. |
| **Legacy method aliases** | `ProfileLikelihood`, `MaxLikelihoodFit`, `Asymptotic` removed (`exit 1003`). | **Intentionally Divergent** | `combine-fit combine` still accepts `ProfileLikelihood` ($\to$ `Significance`) and `MaxLikelihoodFit` ($\to$ `FitDiagnostics`) for legacy script compatibility; exits `1` (not `0`) on invalid minimizer names. |
| **`AsymptoticLimits`** | Observed & 5 expected quantiles (`CLs` & `Pmu`), `qtilde`, `--run both\|observed\|expected\|blind`, `--noFitAsimov`, `--strictBounds`, `--newExpected`, `--minosAlgo`, `--singlePoint`, `--getLimitFromGrid`, `--signalStrengthForExpected`. | **Partial** | `combine-fit limits` and `combine-fit combine -M AsymptoticLimits` cover observed + 5 expected quantiles (`CLs`), a-posteriori & `--run blind`/`--noFitAsimov`, `qtilde`, `--cl`, and faithfully replicate Combine's `rMax` stepping expansion. Missing: `--rule Pmu`, `--qtilde 0` / negative $r$, `--singlePoint`, `--getLimitFromGrid`, `--signalStrengthForExpected`, `--strictBounds`, `--picky`. **Intentionally Divergent** on precision: solves crossings to $10^{-6}$ instead of stopping at `0.05*tol` or `32*(rBest+3*rErr)` cap. |
| **`Significance`** | Asymptotic $q_0$ (`--pvalue`, `--uncapped`, `--signalForSignificance`, `--bruteForce`, `--tries`, `-t -1 --expectSignal [--toysFrequentist]`). | **Partial** | `combine-fit significance` & `combine-fit combine -M Significance` cover capped observed & a-priori/a-posteriori Asimov expected significance (`-t -1 --expectSignal`). Missing: `--pvalue`, `--uncapped` / negative $r$, `--signalForSignificance != 0`, `--tries` / `--bruteForce` (unneeded with multi-start/exact solver). |
| **`FitDiagnostics`** | B-only & S+B fits, `fitDiagnostics*.root` (`fit_b`, `fit_s`, `nuisances_prefit[_res]`, `norm_*`, `shapes_*`, `total_covar`, `overall_total_covar`, `tree_prefit/fit_b/fit_sb`), `--minos`, `--robustFit`, `--robustHesse`, `--saveShapes`, `--saveWithUncertainties`, `--plots`, `diffNuisances.py`. | **Partial** | Native `combine-fit diagnostics` outputs JSON/CSV/z-scores/stack PDFs + deterministic linear or `--toys N` uncertainty propagation. `combine-fit combine -M FitDiagnostics` writes `fitDiagnostics*.root` with `shapes_prefit/fit_b/fit_s` (`TH1F`, `TGraphAsymmErrors`, `total_covar`), `tree_prefit/fit_b/fit_sb`, `--robustFit`, `--robustHesse`, `--numToysForShapes` (default 2000 vs. 200), `--skipBOnlyFit`/`--justFit`. Missing: RooFit objects (`fit_b`, `fit_s`, `nuisances_prefit[_res]`, `norm_*`), `--saveOverallShapes`, `--plots` (`RooPlot`/corr hist), `--savePredictionsPerToy`, `--customStartingPoint`, `-t N` toy-by-toy diagnostics, `-t -1 --toysFrequentist` (refused). |
| **`MultiDimFit`** | 10 `--algo` strings (`none`, `singles`, `cross`, `contour2d`, `random`, `fixed`, `grid`, `grid3x3`, `impact`, `stitch2d` [dead]), multi-POI, `--floatOtherPOIs`, `--alignEdges`, `--squareDistPoiStep`, `--autoRange`, `--saveWorkspace`/`--saveFitResult`, `--saveNLL`, `--saveSpecifiedNuis`/`Func`/`Index`, `--fastScan`. | **Partial** | `combine-fit combine -M MultiDimFit` supports `--algo none`, `singles`, and 1D `grid` (including `--rMin > 0`, `--points`, `--alignEdges`), plus native `combine-fit impacts` producing Combine-compatible `impacts.json` & `impacts.pdf`. Missing: multi-POI (`-P`, `--floatOtherPOIs`, `--redefineSignalPOIs`), `cross`, `contour2d`, `random`, `fixed`, `grid3x3`, `impact` CLI algo, `--firstPoint`/`--lastPoint`, `--squareDistPoiStep`, `--autoBoundsPOIs`/`--autoMaxPOIs`/`--autoRange`, `--fastScan`, `--saveFitResult`, `--saveWorkspace`, `--saveNLL`, `--saveSpecified*`, `--pointsRandProf`. |
| **`GoodnessOfFit`** | `saturated` (with `--setParametersForFit`/`Eval` channel masking), `KS`, `AD` (with per-channel branches & `--plots`), `--fixedSignalStrength`, `-t N [--toysFrequentist]`. | **Partial** | `combine-fit combine -M GoodnessOfFit --algo saturated` supports observed & `-t N --toysFrequentist` + `--fixedSignalStrength` (with constraints minimized in both nominal & saturated NLLs); native `diagnostics` also reports saturated $\chi^2$ & exact Poisson$\otimes$Gaussian per-bin z-scores. Missing: `KS`, `AD`, non-frequentist GoF toys, `--setParametersForFit`/`Eval` & channel masks, `--plots`. |
| **`HybridNew`** | Full toy-based frequentist & hybrid-Bayesian limits, significances, and 1D/2D Feldman–Cousins; 6 test stats; grid splitting & merging; adaptive sampling. | **Missing** | Explicitly not yet implemented (`combine_fit_baseline.md:158, 598`). |
| **`ChannelCompatibilityCheck`** | Per-channel/group floating $r_i$ compatibility test (`-g`, `--fixedSignalStrength`, `--saveFitResult`, `fit_nominal`/`fit_alternate`). | **Missing** | Not implemented in `combine-fit` v0.3.2. |
| **`BayesianSimple` / `BayesianToyMC` / `MarkovChainMC`** | Quadrature, ToyMC, and Metropolis–Hastings Bayesian credible intervals & 2D posteriors; customizable priors (`--prior`). | **Missing** | Not implemented in `combine-fit` v0.3.2. |
| **`FeldmanCousins`** | Standalone RooStats adaptive FC belt construction (`--rAbsAcc`, `--rRelAcc`, `--toysFactor`, `--lowerLimit`). | **Missing** | Not implemented in `combine-fit` v0.3.2. |
| **`GenerateOnly` & Toy I/O** | Standalone toy/Asimov generation (`--saveToys`, `--toysFile`, `--pickToy`, `-D`, `--toysNoSystematics`, `--toysFrequentist`, `--bypassFrequentistFit`, Pseudo-Asimov). | **Missing** | In-memory Asimov (`-t -1`) and frequentist saturated-GoF toys (`-t N --toysFrequentist`) are supported internally; standalone `-M GenerateOnly`, `--saveToys`, `--toysFile`, `--pickToy`, unbinned/Pseudo-Asimov, and prior-randomized toys are missing. |
| **Minimizer Engine (`CascadeMinimizer` vs. L-BFGS-B + Newton)** | Minuit2/Minuit/GSLMultiMin via `RooMinimizer`; fallback cascades; discrete (`RooMultiPdf`) profiling; analytic BB via `CachingSimNLL`; default tol `0.1`; `nllbackend` (`combine`/`cpu`/`legacy`/`codegen`). | **Intentionally Divergent** | `combine-fit` uses analytic gradients + L-BFGS-B + damped Newton with full Hessian eigendecomposition + `--starts N` multi-start global-minimum discovery (solving to full precision, eliminating Minuit tolerance jitter and Minos boundary failures). `--cmin*` and compute-only `--X-rtd` flags are accepted for CLI compatibility without loosening precision; `RooMultiPdf` discrete profiling and `GSLMultiMin`/`codegen` are not applicable/missing. |
| **Parameter Ranges, Freezing & Pre-fit Diagnostics** | Method-dependent `optimizeBounds` (`FitDiagnostics`/`MultiDimFit` unbind Gaussian nuisances; `AsymptoticLimits`/`Significance`/`GoF` keep `[-7,7]`/`[-4,4]`); `FastScan` 1D NLL debugging. | **Covered** *(core)* / **Intentionally Divergent** *(UX)* | `combine-fit combine` faithfully mirrors Combine's per-method range rules and `MINIMIZER_no_analytic` semantics, while stopping with clear messages on silent Combine traps (e.g., unconstrained param outside range, degenerate 1-point range, `--cl` out of $(0,1)$). Native `combine-fit lint` + `validate` + `weakest_directions()` + `--starts N` replace `FastScan` and `ValidateDatacards.py` with upfront static/Hessian diagnostics. |
