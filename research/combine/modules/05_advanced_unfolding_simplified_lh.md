# Module 05: Advanced Use Cases, Unfolding & Regularization, and Simplified Likelihoods

**Study Target:** CMS Combine `v11.1.0` (2026-09-28, targeting CMSSW 16 / ROOT 6.36–6.40) and `v11.1.0 -> main` delta (through 2026-11-11)  
**Baseline Comparison Target:** `combine-fit` `v0.3.2`  
**Worker:** 1E (Advanced Use Cases, Unfolding & Simplified Likelihoods)

---

## 1. Scope & Source Coverage Table

All assigned primary sources (plus the `combine-fit` `v0.3.2` baseline) were read verbatim in full. Directly referenced Combine tutorials, utility scripts, C++/Python source implementations, release notes, and foundational papers cached alongside `combine_v11_1_0` and `combine_main` were cross-checked to verify exact equations, defaults, and discrepancies between documentation and code.

### 1.1 Assigned Primary Sources

| Source File | Lines Read | Coverage Confirmation |
|---|---|---|
| `combine_v11_1_0/docs/part3/nonstandard.md` | 1–1129 (all 82.7 KB) | Complete verbatim read: `FitDiagnostics` (fit options, covariance quality, `diffNuisances.py`, 4 pull definitions, normalizations, `--savePredictionsPerToy`, `--plots`/`--saveShapes`/`--saveOverallShapes`, toy-by-toy diagnostics), scaling constraints (`--X-rescale-nuisance`, `--X-nuisance-function`, `--X-nuisance-group-function`), nuisance parameter impacts (`combineTool.py -M Impacts`), uncertainty breakdowns (sequential group freezing), channel masking (`--channel-masks`), `RooMultiPdf` bias studies and discrete profiling (envelope, `CascadeMinimizer` loop, runtime defines), `RooSplineND`, `RooParametricHist` (`gmN` for shapes + `RooDataHist` morphs), and 1D look-elsewhere effect (LEE). |
| `combine_v11_1_0/docs/part3/regularisation.md` | 1–154 | Complete verbatim read: response-matrix unfolding formulation, likelihood-based multi-POI unfolding via `multiSignalModel`, bin-by-bin unfolding caveat, Tikhonov regularization via `constr`, SVD-type curvature penalties, and `TUnfold`-type MC-bias penalties. |
| `combine_v11_1_0/docs/part3/simplifiedlikelihood.md` | 1–280 | Complete verbatim read: SLv1/SLv2 requirements, Type A (CRs in datacard with channel masking) vs. Type B (SR-only with `--preFitValue 0/1`) covariance & moment generation, `makeLHInputs.py` (unaggregated and aggregated), `convertSLRootToPython.py`, `SLtools` likelihood scan validation, CMS-NOTE-2017-001 example, tutorial `datacard_part3.txt` walkthrough, and third-moment (`total_M3`) SLv2 extension. |
| `combine_v11_1_0/docs/part3/example_post.py` | 1–66 | Complete verbatim read: PyROOT post-processing script extracting smallest credible interval (HPD) from `MarkovChainMC` chains in `toys/` directory (and bugs in `findSmallestInterval`). |
| `combine_v11_1_0/docs/part3/examplews.C` | 1–108 | Complete verbatim read: standalone ROOT macro creating `param_ws.root` with `RooParametricHist` SR/CR transfer-factor model (differs from inline `nonstandard.md` macro: uniform `TH1F(4,200,1000)` binning and omits `JES`/`ISR` shape systematics). |
| `combine_v11_1_0/docs/part3/makeRooMultiPdfWorkspace.C` | 1–60 | Complete verbatim read: older standalone ROOT macro building `background_pdfs.root` from `toyhgg_in.root` (`exp1`, `bern2`, `pow1`) vs. self-contained inline macro in `nonstandard.md`. |
| `combine_v11_1_0/docs/part3/splinend.C` | 1–97 | Complete verbatim read: standalone ROOT macro demonstrating 2D `RooSplineND` RBF interpolation (contains stale `f/Float_t` leaf type and `spline.getVal()` pointer typo fixed in `nonstandard.md`). |
| `v11_to_main_docs.diff` | 1–245 | Complete verbatim read: focused on `docs/part3/nonstandard.md` hunk documenting `nuisances_prefit_res` and flat-constraint (`lnU`, `shapeU`, `unif`) pre-fit uncertainty exclusion, plus surrounding `shapeU`, `HybridNew` `rAbsAcc`/`rRelAcc`, and `hstxsmodels.md` context. |
| `combine_fit_baseline.md` | 1–617 (all 52.6 KB) | Complete verbatim read: `combine-fit` `v0.3.2` Rust/Python feature set, CLI parity, range/minimizer semantics, output ROOT schema, and explicit exclusions. |

### 1.2 Directly Referenced Scripts, Headers, Source Files & Literature Cross-Checked

| Secondary Reference | Purpose of Cross-Check |
|---|---|
| `data/tutorials/bias_studies/hgg_toy_datacard.txt` | Verified exact `discrete` line (`pdf_index discrete`) and exposed the stale `myIndex=-1` CLI typo in `nonstandard.md:551`. |
| `data/tutorials/regularization/{createWs.py,makeModel.py}` | Verified `constr` line generation, SVD vs. TUnfold formulas, and tutorial bugs (`TMath.Gaus`, `pdf_cont` used for background). |
| `test/simplifiedLikelihoods/{makeLHInputs.py,convertSLRootToPython.py,aggregateCFG.py}` | Verified exact `FitDiagnostics` histogram names (`overall_total_M1/M2/M3`, `total_bin_width`) and uncovered critical Python 2 / loop-close / empty-aggregation / mandatory-`-t` bugs. |
| `interface/{RooMultiPdfCombine.h,RooParametricHist.h,RooParametricShapeBinPdf.h,RooSplineND.h,RooSpline1D.h}` & `src/{CachingMultiPdf.cc,RooSplineND.cc}` | Verified `cFactor` default (`0.5`), ROOT 6.37+ upstreaming of `RooMultiPdf`, `RooSplineND` `new float(ndim_)` heap bug and $M^{2/N}$ rescaling discrepancy, and `RooParametricHist` quintic `smoothStepFunc`. |
| `src/{CascadeMinimizer.cc,FitDiagnostics.cc}` (`v11.1.0` + `main` diff), `python/{ModelTools.py,DatacardParser.py,calculate_pulls.py}`, `test/diffNuisances.py` | Verified exact discrete profiling loops (`maxIterations=15`, `discreteMinTol_=0.001`, hardcoded `maxDeviation=5` pruning), exact one-pass `overall_total_M1/M2/M3` formulas, `constr` RooFit factory expansion, triple mathematical bug in `compatAsym`, and `v11.1.0 -> main` pre-fit flat-constraint fix. |
| `releases_v8_to_v11.md`, `main_recent_commits.txt` | Verified exact `v10.3.1 -> v11.1.0 -> main` changelog for all covered components. |
| `papers/{discrete_profiling_2014_1408.6865.md,simplified_likelihood_v2_2018_1809.05548.md,gross_vitells_lee_2010_1005.1891.md}` | Verified publication-grade mathematical derivations for Dauncey et al. discrete profiling, Buckley et al. SLv2 NLO CLT inversion, and Gross-Vitells upcrossing LEE bound. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 Fit Diagnostics, Nuisance Pulls, Impacts & Uncertainty Breakdowns

#### 2.1.1 Fit Diagnostics (`FitDiagnostics`)
`FitDiagnostics` performs two maximum-likelihood fits to observed (or toy) data $\mathcal{D}$ using the extended binned/unbinned likelihood $L(\mu, \boldsymbol{\theta} \mid \mathcal{D})$:
1. **Background-only fit (`fit_b`)**: fixes the first POI $\mu = 0$ (or to `--preFitValue` only for pre-fit; with `--customStartingPoint --skipSBFit` the b-only slot can evaluate at a custom fixed $\mu$) and maximizes $L(0, \boldsymbol{\theta})$ over all floating nuisances $\boldsymbol{\theta}$.
2. **Signal+background fit (`fit_s`)**: floats $\mu$ (within `[rMin, rMax]`) and all floating nuisances $\boldsymbol{\theta}$, yielding $(\hat{\mu}, \hat{\boldsymbol{\theta}})$.

Pre-fit nuisance uncertainties (`nuisances_prefit`, and on `main` `nuisances_prefit_res`) are computed not analytically from datacard definitions, but by running `CascadeMinimizer` + HESSE on the product of external constraint PDFs alone (excluding `RooUniform` flat constraints on `main`).

Uncertainties on per-bin yields $y_i(\mu, \boldsymbol{\theta})$ and channel/overall bin covariances (`total_covar`, `overall_total_covar`) are evaluated via Monte Carlo resampling of the fit covariance matrix $\mathbf{V}$ (post-fit: multivariate Gaussian $\boldsymbol{\eta}^{(t)} \sim \mathcal{N}(\hat{\boldsymbol{\eta}}, \mathbf{V})$; pre-fit: sampling from `nuisances_prefit_res` / constraints) over $N_{\text{toys}} = \texttt{numToysForShapes}$ draws (default `200`). Let $X_i^{(t)}$ denote the expected bin content (or density) in bin $i$ for toy $t$ and $\hat{x}_i$ the reference MLE (or pre-fit nominal) value:
$$\mathrm{Cov}_{\text{FD}}(X_i, X_j) = \frac{1}{N_{\text{toys}}} \sum_{t=1}^{N_{\text{toys}}} \left(X_i^{(t)} - \hat{x}_i\right)\left(X_j^{(t)} - \hat{x}_j\right), \qquad \sigma_{X_i} = \sqrt{\mathrm{Cov}_{\text{FD}}(X_i, X_i)}.$$
Note the biased $1/N_{\text{toys}}$ denominator and centering on the MLE $\hat{x}_i$ rather than the toy mean $\bar{X}_i$ (`src/FitDiagnostics.cc:933-1073`). By contrast, the three raw-moment histograms written under `--saveOverallShapes` (`overall_total_M1`, `overall_total_M2`, `overall_total_M3`) are centered on the **toy mean** $m_{1,i}$ (see §2.5.3).

#### 2.1.2 Approximate Impact & Pull Definitions (`diffNuisances.py` / `calculate_pulls.py`)
For a constrained nuisance parameter $\nu$ with pre-fit value $\nu_I$, pre-fit uncertainty $\sigma_I$ (possibly asymmetric $\sigma_{I}^+, \sigma_{I}^-$), post-fit value $\hat{\nu}$, post-fit uncertainty $\sigma$ ($\sigma^+, \sigma^-$), and linear correlation $\rho(r, \nu)$ with POI $r$ (total symmetrized uncertainty $\sigma_r$):

- **Default relative shift & constraint ratio (`diffNuisances.py`)**:
  $$\text{shift} = \begin{cases} (\hat{\nu} - \nu_I)/\sigma_I & \text{if } \sigma_I \text{ defined}, \\ \hat{\nu} - \nu_I & \text{otherwise (e.g., }\texttt{flatParam}\text{)}, \end{cases} \qquad \text{ratio} = \frac{\sigma}{\sigma_I}.$$
- **Linearized approximate impact (`nonstandard.md:84`)**:
  $$I_{\text{approx}}(r, \nu) = \sigma_r \, \sigma_\nu \, \rho(r, \nu).$$
  *(Note: For a unit-pre-fit Gaussian nuisance, the Gaussian-approximation impact of shifting $\nu$ by $\pm\sigma_\nu$ is actually $\sigma_r \rho(r, \nu)$, NOT $\sigma_r \sigma_\nu \rho(r, \nu)$! Multiplying by $\sigma_\nu$ double-weights the constraint factor $\sigma_\nu/\sigma_I$ when $\sigma_\nu < 1$ — see §4.1.)*
- **Four pull definitions (`--pullDef X`, `python/calculate_pulls.py`)** (for asymmetric errors, the side facing $\nu_I$ is chosen: downward post-fit error $\sigma^-$ when $\hat{\nu} > \nu_I$, upward $\sigma^+$ when $\hat{\nu} < \nu_I$, except `relDiffAsymErrs` which normalizes by $\sigma_I^+$ or $\sigma_I^-$ per endpoint sign):
  1. `relDiffAsymErrs`:
     $$p = \frac{\hat{\nu} - \nu_I}{\sigma_I^{\pm}}, \qquad \text{with asymmetric error bars mapping } \hat{\nu} + \sigma^+ \text{ and } \hat{\nu} - \sigma^- \text{ through the piecewise } \sigma_I^{\pm} \text{ scale}.$$
  2. `unconstPullAsym` (defined even for unconstrained NPs):
     $$p = \frac{\hat{\nu} - \nu_I}{\sigma^{\mp}} \quad (\text{error bar } 0; \text{ returns } [0,1,0] \text{ if } \sigma = 0).$$
  3. `diffPullAsym` (Demortier & Lyons, CDF Note 5776):
     $$p = \frac{\hat{\nu} - \nu_I}{\sqrt{\sigma_I^2 - \sigma^2}}, \qquad \text{guarded: returns } 0 \pm 999 \text{ if } \left|\frac{\sigma^2 - \sigma_I^2}{\sigma_I^2}\right| < 10^{-3} \text{ or } \sigma > \sigma_I.$$
     In the Gaussian limit where the post-fit precision is the sum of data and prior precisions ($\sigma^{-2} = \sigma_D^{-2} + \sigma_I^{-2}$), $\mathrm{Var}(\hat{\nu} - \nu_I) = \sigma_I^2 - \sigma^2$, so $p \sim \mathcal{N}(0, 1)$ under the null hypothesis.
  4. `compatAsym` (intended to compare prior $\nu_I \pm \sigma_I$ with an inferred data-only measurement $\nu_D \pm \sigma_D$):
     - **Mathematically intended formula** (Gaussian precision subtraction):
       $$\sigma_D^2 = \left(\frac{1}{\sigma^2} - \frac{1}{\sigma_I^2}\right)^{-1}, \qquad \nu_D = \sigma_D^2 \left(\frac{\hat{\nu}}{\sigma^2} - \frac{\nu_I}{\sigma_I^2}\right), \qquad \frac{\nu_D - \nu_I}{\sqrt{\sigma_D^2 + \sigma_I^2}} \equiv \frac{\hat{\nu} - \nu_I}{\sqrt{\sigma_I^2 - \sigma^2}}.$$
     - **Actual formula documented in `nonstandard.md:148` AND implemented in `python/calculate_pulls.py:24-28`** (contains three bugs — see §4.1):
       $$s_D = \left(\frac{1}{\sigma^2} - \frac{1}{\sigma_I} \cdot \sigma_I\right)^{-1}, \qquad \nu_D = s_D \left(\hat{\nu} - \frac{\nu_I}{\sigma_I^2}\right), \qquad p_{\text{buggy}} = \frac{\hat{\nu} - \nu_D}{\sqrt{\sigma^2 + s_D^2}}.$$

#### 2.1.3 Profile-Likelihood Impacts (`MultiDimFit --algo impact`)
Following CMS Run 1 Higgs methodology (JHEP 01 (2015) 069), the exact profile-likelihood impact of a nuisance parameter $\theta_k$ on a POI $\mu$ is obtained in two steps:
1. Find the global MLE $(\hat{\mu}, \hat{\boldsymbol{\theta}})$ and compute the 68% profile-likelihood interval $[\hat{\theta}_k - \sigma_{\theta_k}^-, \, \hat{\theta}_k + \sigma_{\theta_k}^+]$ for $\theta_k$ (typically via `--robustFit 1`, crossing $\Delta\text{NLL} = \frac{1}{2} F_{\chi^2_1}^{-1}(0.68) \approx 0.494473$, or MINOS at $\Delta\text{NLL} = 0.5$).
2. Refit the likelihood profiling all other parameters $\boldsymbol{\theta}_{-k}$ with $\theta_k$ fixed to each endpoint:
   $$\Delta\mu_k^+ = \hat{\mu}\!\left(\theta_k = \hat{\theta}_k + \sigma_{\theta_k}^+\right) - \hat{\mu}, \qquad \Delta\mu_k^- = \hat{\mu}\!\left(\theta_k = \hat{\theta}_k - \sigma_{\theta_k}^-\right) - \hat{\mu}.$$
The sign of $\Delta\mu_k^+$ indicates positive vs. negative correlation with $\mu$. Unlike $I_{\text{approx}}$, this captures non-linearities and asymmetric bounds, provided $\mu$'s range is not truncated at $0$ (otherwise $\Delta\mu_k^\pm$ becomes one-sided).

#### 2.1.4 Uncertainty Breakdown by Sequential Group Freezing
Let $\mathcal{G}_1, \mathcal{G}_2, \dots, \mathcal{G}_K$ be disjoint nuisance groups and $\mathcal{C}$ the set of all constrained nuisances. Starting from the post-fit workspace snapshot at $(\hat{\mu}, \hat{\boldsymbol{\theta}})$, one performs nested 1D profile-likelihood scans $q_m(\mu) = -2\Delta\ln L(\mu)$ for $m = 0, 1, \dots, K, K+1$:
- $m = 0$: all parameters floating $\implies$ total 68% interval $[\hat{\mu} - \sigma_0^-, \, \hat{\mu} + \sigma_0^+]$.
- $m = 1 \dots K$: freeze $\bigcup_{j=1}^{m} \mathcal{G}_j$ at their post-fit values $\hat{\boldsymbol{\theta}}$ $\implies$ interval $[\hat{\mu} - \sigma_m^-, \, \hat{\mu} + \sigma_m^+]$.
- $m = K+1$: freeze `allConstrainedNuisances` $\mathcal{C}$ at $\hat{\boldsymbol{\theta}}$ $\implies$ statistical-only interval $[\hat{\mu} - \sigma_{\text{stat}}^-, \, \hat{\mu} + \sigma_{\text{stat}}^+]$ (note: unconstrained `rateParam`/`flatParam` remain floating and are absorbed into "stat").

Each group's asymmetric contribution is computed by sequential quadrature subtraction (`plot1DScan.py --breakdown`):
$$\sigma_{\mathcal{G}_m}^{\pm} = \sqrt{\left(\sigma_{m-1}^{\pm}\right)^2 - \left(\sigma_m^{\pm}\right)^2}, \qquad \sigma_{\text{rest}}^{\pm} = \sqrt{\left(\sigma_K^{\pm}\right)^2 - \left(\sigma_{\text{stat}}^{\pm}\right)^2}.$$
By telescoping construction,
$$\left(\sigma_0^{\pm}\right)^2 = \sum_{m=1}^{K} \left(\sigma_{\mathcal{G}_m}^{\pm}\right)^2 + \left(\sigma_{\text{rest}}^{\pm}\right)^2 + \left(\sigma_{\text{stat}}^{\pm}\right)^2.$$
**Statistical caveat**: Because freezing $\mathcal{G}_1$ removes its correlation with $\mathcal{G}_2$ (inducing a narrower conditional covariance for $\mathcal{G}_2$), the breakdown is **not invariant under permutations of the freezing order** whenever inter-group correlations exist in the post-fit covariance matrix. Furthermore, because the global minimum is fixed by the snapshot, the curves share the same minimum $\hat{\mu}$, ensuring $q_m(\mu) \ge q_{m-1}(\mu)$ everywhere and $\sigma_m^{\pm} \le \sigma_{m-1}^{\pm}$ — *only* if the snapshot is truly the global minimum (if a later scan finds a deeper minimum when parameters are frozen/re-minimized, the radicand can turn negative).

---

### 2.2 Discrete Profiling (Envelope Method)

Formulated by Dauncey, Kenzie, Wardle, and Davies (JINST 10 (2015) P04015, arXiv:1408.6865) for resonant bump-hunt searches (notably $H \to \gamma\gamma$) where the background functional form is unknown a priori.

#### 2.2.1 Penalized Profile Likelihood Envelope
Let $\{f_k(\mathbf{x}; \boldsymbol{\beta}_k)\}_{k=0}^{M-1}$ be a discrete family of $M$ candidate background PDFs, indexed by a discrete nuisance parameter $k \in \{0, \dots, M-1\}$ (`RooCategory`), where PDF $f_k$ has $N_{\text{par}, k}$ free parameters $\boldsymbol{\beta}_k$. Let $\Lambda(\mu, \boldsymbol{\theta}, \boldsymbol{\beta}_k, k) = -2\ln L(\mu, \boldsymbol{\theta}, \boldsymbol{\beta}_k, k)$ (with constant data terms omitted or retained via saturated ratio).

Because nested families (e.g., polynomials of increasing degree) always achieve monotonically lower $\Lambda$ with more parameters, raw unpenalized profiling causes the highest-order function to dominate the entire envelope. Each function is therefore assigned a complexity penalty proportional to its free parameter count:
$$\tilde{\Lambda}(\mu, \boldsymbol{\theta}, \boldsymbol{\beta}_k, k) = -2\ln L(\mu, \boldsymbol{\theta}, \boldsymbol{\beta}_k, k) + c \, N_{\text{par}, k} = 2\left[-\ln L(\mu, \boldsymbol{\theta}, \boldsymbol{\beta}_k, k) + c_{\text{NLL}} \, N_{\text{par}, k}\right],$$
where Combine's `RooMultiPdf::cFactor` is $c_{\text{NLL}} = c/2$:

| Scheme (`RooMultiPdf::PenaltyScheme`) | `cFactor` ($c_{\text{NLL}}$ added to NLL) | $c = 2 c_{\text{NLL}}$ added to $-2\ln L$ | Statistical Motivation (arXiv:1408.6865 §4.1) |
|---|---|---|---|
| `RooMultiPdf::PVAL` (**default**) | **`0.5`** | **`1.0`** | Approximate $\chi^2$ p-value equivalence: matching $F(\chi^2, N_{\text{bin}} - N_{\text{par}}) = F(\chi'^2, N_{\text{bin}})$ gives $\chi'^2 - \chi^2 \approx N_{\text{par}}$ over central p-values, while keeping individual profile curves rigid (shape-invariant). |
| `RooMultiPdf::AIC` | `1.0` | `2.0` | Asymptotic Akaike Information Criterion ($\text{AIC} = -2\ln L + 2 N_{\text{par}}$). Found in arXiv:1408.6865 §4.3 to over-penalize higher-order functions in $H \to \gamma\gamma$. |
| Custom (`setCorrectionFactor(double p)`) | $p$ | $2p$ | User-chosen tuning ($p = 0$ disables penalty; Dauncey et al. Fig. 12 found stability for $c \ge 0.5$, i.e. $p \ge 0.25$). |

Profiling over both continuous parameters $(\boldsymbol{\theta}, \boldsymbol{\beta}_k)$ and the discrete index $k$ yields the **minimum envelope**:
$$\tilde{\Lambda}_{\text{env}}(\mu) = \min_{k \in \{0,\dots,M-1\}} \left[ \min_{\boldsymbol{\theta}, \boldsymbol{\beta}_k} \left( -2\ln L(\mu, \boldsymbol{\theta}, \boldsymbol{\beta}_k, k) \right) + 2 c_{\text{NLL}} N_{\text{par}, k} \right],$$
and the profile likelihood test statistic is
$$\Delta\tilde{\Lambda}(\mu) = \tilde{\Lambda}_{\text{env}}(\mu) - \min_{\mu'} \tilde{\Lambda}_{\text{env}}(\mu').$$

**Boundary & asymptotic properties**:
- **Non-differentiability**: $\tilde{\Lambda}_{\text{env}}(\mu)$ is piecewise smooth with **cusps (discontinuous first derivatives)** at every $\mu$ where the winning index $k^*(\mu)$ switches. Consequently, local derivative-based error estimators (HESSE, MINOS) evaluate curvature on only the single winning branch $k^*(\hat{\mu})$ and **completely ignore** the discrete uncertainty (underestimating errors). Confidence intervals must come from full profile scans (`MultiDimFit --algo grid` or `--robustFit 1` crossings of $\Delta\tilde{\Lambda} = 1, 4, 9$).
- **No double-counting**: Including two nearly identical functions (e.g. power law and Laurent series) does not inflate the uncertainty because $\min_k$ takes the lower envelope, not a sum/average. Poorly fitting functions sit at much higher $\tilde{\Lambda}$ and drop out automatically.
- **Frequentist coverage vs. Bayesian incompatibility**: Toy ensembles in arXiv:1408.6865 §3.3 & §4.4 show $\Delta\tilde{\Lambda}(\mu_{\text{true}}) \sim \chi^2_1$ asymptotically with good coverage regardless of the generating truth function. Bayesian marginalization (`BayesianSimple`, `MarkovChainMC`) cannot treat `RooMultiPdf` correctly because no prior measure over heterogeneous parameter spaces of varying dimension $\dim(\boldsymbol{\beta}_k)$ is defined by `cFactor`.

#### 2.2.2 Multi-Category Combinatorics & Coordinate-Descent Approximation
With $C$ independent channels each having $M_c$ candidate PDFs, the full discrete state space has size $\prod_{c=1}^C M_c$. Holding global POIs $\mu$ and shared continuous nuisances $\boldsymbol{\theta}_{\text{shared}}$ fixed, the total penalized NLL decouples additively across channels:
$$-\ln \tilde{L}(\mu, \boldsymbol{\theta}_{\text{shared}}, \{\boldsymbol{\beta}_c, k_c\}) = \sum_{c=1}^C \left[ -\ln L_c(\mu, \boldsymbol{\theta}_{\text{shared}}, \boldsymbol{\beta}_c, k_c) + c_{\text{NLL}} N_{\text{par}, c, k_c} \right] - \ln \pi(\boldsymbol{\theta}_{\text{shared}}).$$
Minimizing each channel's index $k_c$ independently at fixed $(\mu, \boldsymbol{\theta}_{\text{shared}})$ reduces the per-iteration search cost from $\prod_c M_c$ to $\sum_c M_c$. Alternating between (a) per-channel discrete minimization with $(\mu, \boldsymbol{\theta}_{\text{shared}})$ frozen and (b) full continuous minimization over $(\mu, \boldsymbol{\theta}_{\text{shared}}, \{\boldsymbol{\beta}_c\})$ at the updated $\{k_c^*\}$ forms a **block coordinate-descent** loop (`CascadeMinimizer::iterativeMinimize`), guaranteed to decrease $\tilde{\Lambda}$ monotonically at each outer iteration, though not strictly guaranteed to find the global discrete optimum if strong cross-channel nuisance correlations create discrete local traps.

---

### 2.3 Multidimensional Splines (`RooSplineND`) & Parametric Histograms (`RooParametricHist`)

#### 2.3.1 `RooSplineND` Radial Basis Function (RBF) Interpolation
Given $M$ sample points $\{(\mathbf{x}_i, f_i)\}_{i=1}^M$ in $\mathbb{R}^N$, `RooSplineND` builds a Gaussian RBF interpolant:
$$f(\mathbf{x}) = \sum_{i=1}^{M} w_i \, \phi\!\left(d^2(\mathbf{x}, \mathbf{x}_i)\right), \qquad \phi(d^2) = \exp\!\left(-\frac{d^2}{\epsilon^2}\right).$$
The squared distance $d^2(\mathbf{x}, \mathbf{y})$ is:
- If `rescale = false`:
  $$d^2(\mathbf{x}, \mathbf{y}) = \sum_{j=1}^{N} (x_j - y_j)^2.$$
- If `rescale = true`:
  - **Documented formula (`nonstandard.md:605`)**:
    $$d^2_{\text{doc}}(\mathbf{x}, \mathbf{y}) = \sum_{j=1}^{N} M^{1/N} \left(\frac{x_j - y_j}{\max_i x_{i,j} - \min_i x_{i,j}}\right)^2.$$
  - **Actual C++ implementation (`src/RooSplineND.cc:61,233-236,249-251`)**: `axis_pts_ = M^(1/N)` is applied *before* squaring (`dk = axis_pts_ * (v_i - v_j) / range_j; D += dk * dk;`), giving:
    $$d^2_{\text{code}}(\mathbf{x}, \mathbf{y}) = \sum_{j=1}^{N} M^{2/N} \left(\frac{x_j - y_j}{\max_i x_{i,j} - \min_i x_{i,j}}\right)^2.$$
    Physically, `rescale = true` scales each coordinate so that an isotropic grid of $M$ points has inter-point spacing $\Delta \tilde{x}_j \approx 1$ (since $M^{1/N}$ points span the unit interval), so squaring `axis_pts_` makes $\epsilon$ naturally measured in units of grid spacings! Thus the C++ code is geometrically sensible and `nonstandard.md:605` has a missing exponent `2` on $M^{1/N}$.

The weights $\mathbf{w} = (w_1, \dots, w_M)^T$ satisfy the symmetric $M \times M$ linear system $\Phi \mathbf{w} = \mathbf{f}$ with $\Phi_{ji} = \phi(d^2(\mathbf{x}_j, \mathbf{x}_i))$ and $\Phi_{ii} = 1$, solved once in the constructor via Eigen's column-pivoting Householder QR decomposition (`fMatrix.colPivHouseholderQr().solve(weights)`). Note that Gaussian RBF matrices become exponentially ill-conditioned for large $\epsilon$ or near-coincident points ($d^2 < 10^{-4}$ triggers a stdout warning), and outside the convex hull of sample points $f(\mathbf{x}) \to 0$ exponentially (never extrapolate!).

#### 2.3.2 `RooParametricHist` Bin-by-Bin Transfer-Factor Model
For a binned observable $x$ with $B$ bins $[e_0, e_1], \dots, [e_{B-1}, e_B]$ of widths $\Delta_b = e_b - e_{b-1}$ and per-bin expected yields $\{N_b(\boldsymbol{\eta})\}_{b=1}^B$ (each either a freely floating `RooRealVar` in an SR or a `RooFormulaVar` $N_{\text{CR}, b} = \text{TF}_b(\boldsymbol{\theta}) \cdot N_{\text{SR}, b}$ in a CR):
- `RooParametricHist` defines a piecewise-constant PDF whose unnormalized value in bin $b$ is $N_b(\boldsymbol{\eta}) / \Delta_b$ (or density with morphing), with exact analytical integral $\sum_{b=1}^B N_b(\boldsymbol{\eta})$.
- An accompanying `RooAddition` named `<pdf>_norm` supplies the extended normalization $N_{\text{tot}} = \sum_{b=1}^B N_b(\boldsymbol{\eta})$, so that the expected count in bin $b$ is exactly $N_b(\boldsymbol{\eta})$ (with `rate 1` in the datacard).
- When optional `RooDataHist` Up/Down templates ($U_{b,k}, D_{b,k}$) are attached via `addMorphs()` (standard `shape` datacard lines), `RooParametricHist` applies Combine's vertical interpolation with the $C^2$-smooth quintic transition function over $|z| < \epsilon_s$ (`_smoothRegion`, default 1.0):
  $$S(z) = \begin{cases} \operatorname{sign}(z), & |z| \ge \epsilon_s, \\ \frac{1}{8}\frac{z}{\epsilon_s}\left(3\left(\frac{z}{\epsilon_s}\right)^4 - 10\left(\frac{z}{\epsilon_s}\right)^2 + 15\right), & |z| < \epsilon_s, \end{cases}$$
  modifying bin $b$ by $\sum_k \left[\frac{1}{2}(U_{b,k} - D_{b,k})\theta_k + \frac{1}{2}(U_{b,k} + D_{b,k} - 2 N_{b,0}) S(\theta_k)\theta_k\right]$ (verify exact normalization/floor behavior in Phase 2!).
- In a joint SR + CR fit with Poisson likelihoods $\prod_b \mathrm{Pois}(n^{\text{SR}}_b \mid \mu s_b + N_{\text{SR}, b}) \cdot \mathrm{Pois}(n^{\text{CR}}_b \mid \text{TF}_b(\boldsymbol{\theta}) N_{\text{SR}, b}) \cdot \pi(\boldsymbol{\theta})$, profiling out the freely floating $N_{\text{SR}, b}$ reproduces the exact multi-bin generalization of a counting `gmN` Gamma constraint, while additionally supporting correlated bin-to-bin systematics on $\text{TF}_b(\boldsymbol{\theta})$, signal contamination in CRs, and multiple simultaneous CRs.

---

### 2.4 Unfolding & Tikhonov Regularization

#### 2.4.1 Forward-Folding / Likelihood Unfolding Model
Let $\mathbf{x}_{\text{true}} \in \mathbb{R}^{N_G}$ be the true differential yield (or cross section) in $N_G$ generator-level (truth) bins, and $\mathbf{y}_{\text{obs}} \in \mathbb{N}^{N_R}$ the observed counts in $N_R$ reconstructed bins (typically $N_R \ge N_G$). Detector smearing, acceptance, and efficiency map truth bins to expected reco yields linearly:
$$\mathbf{y}_{\text{exp}} = \tilde{\mathbf{R}} \cdot \mathbf{x}_{\text{true}} + \mathbf{b}(\boldsymbol{\theta}),$$
where $\tilde{R}_{ji} = P(\text{reconstructed in bin } j \mid \text{generated in truth bin } i) \cdot \varepsilon_i$ is the response probability matrix (with column sum $\sum_j \tilde{R}_{ji} = \varepsilon_i \le 1$; out-of-acceptance events can be added as an extra column/background). Expressing truth yields as signal strengths $\mu_i = x_{\text{true}, i} / x_{\text{MC}, i}$ relative to a reference MC prediction $x_{\text{MC}, i}$ defines the folded yield matrix $R_{ji} = \tilde{R}_{ji} x_{\text{MC}, i}$:
$$y_{\text{exp}, j}(\boldsymbol{\mu}, \boldsymbol{\theta}) = \sum_{i=1}^{N_G} R_{ji}(\boldsymbol{\theta}) \, \mu_i + b_j(\boldsymbol{\theta}).$$
In Combine, each truth bin $i$ is declared as a separate signal process (`GenBin<i>`) whose template across reco bins $j$ is the $i$-th column of $\mathbf{R}$, scaled by its own POI `r_Bin<i>` via `PhysicsModel:multiSignalModel`. The full profiled likelihood is:
$$L(\boldsymbol{\mu}, \boldsymbol{\theta}) = \prod_{j=1}^{N_R} \mathrm{Pois}\!\left(y_{\text{obs}, j} \,\middle|\, \sum_{i=1}^{N_G} R_{ji}(\boldsymbol{\theta}) \mu_i + b_j(\boldsymbol{\theta})\right) \cdot \pi(\boldsymbol{\theta}).$$
Unregularized maximum-likelihood unfolding is asymptotically unbiased, handles background subtraction and systematic profiling simultaneously, and propagates response-matrix systematics as shape/rate nuisances on the `GenBin<i>` templates. However, when the response matrix $\mathbf{R}$ has significant off-diagonal migrations (large condition number $\kappa(\mathbf{R})$), $\hat{\boldsymbol{\mu}}$ suffers severe bin-to-bin anti-correlations and variance amplification (oscillatory solutions).

#### 2.4.2 Tikhonov Regularization via `constr`
Tikhonov regularization adds a quadratic penalty $P(\boldsymbol{\mu})$ to twice the negative log-likelihood:
$$-2\ln L_{\text{reg}}(\boldsymbol{\mu}, \boldsymbol{\theta}) = -2\ln L(\boldsymbol{\mu}, \boldsymbol{\theta}) + P(\boldsymbol{\mu}).$$
In Combine, each row $k$ of the penalty is implemented as a unit-offset Gaussian constraint PDF via the `constr` datacard directive (`python/ModelTools.py:633`):
$$\texttt{RooGaussian}\!\left(0 \,\middle|\, f_k(\boldsymbol{\mu}), \, \delta\right) \propto \exp\!\left(-\frac{f_k(\boldsymbol{\mu})^2}{2\delta^2}\right) \implies -2\ln \texttt{RooGaussian} = \frac{1}{\delta^2} f_k(\boldsymbol{\mu})^2 + \text{const}.$$
Thus the regularization strength parameter $\delta$ in the datacard is related to the standard Tikhonov weight $\tau$ by:
$$\tau = \frac{1}{\delta^2} \iff \delta = \frac{1}{\sqrt{\tau}}, \qquad P(\boldsymbol{\mu}) = \tau \sum_k f_k(\boldsymbol{\mu})^2 = \frac{1}{\delta^2} \| \mathbf{A} \cdot \mathbf{v}(\boldsymbol{\mu}) \|_2^2.$$
*(Limit check: $\delta \to \infty \implies \tau \to 0$ recovers unregularized unfolding; $\delta \to 0 \implies \tau \to \infty$ enforces $\mathbf{A}\mathbf{v}(\boldsymbol{\mu}) = \mathbf{0}$ rigidly.)*

Combine's `regularisation.md` documents two standard penalty constructions:

1. **SVD-style regularization** (Höcker & Kartvelishvili, NIM A 372 (1996) 469): penalizes deviations directly in the **signal-strength ratio** vector $\boldsymbol{\mu} = (\mu_1, \dots, \mu_{N_G})^T$ (i.e., $x_i / x_{\text{MC}, i}$):
   $$P_{\text{SVD}}(\boldsymbol{\mu}) = \tau \|\mathbf{A} \boldsymbol{\mu}\|_2^2 = \frac{1}{\delta^2} \|\mathbf{A} \boldsymbol{\mu}\|_2^2,$$
   where $\mathbf{A}$ is typically the discrete 2nd-derivative (curvature) operator (or 0th-derivative identity $\mathbf{I}$ / 1st-derivative finite difference):
   $$\mathbf{A}_{\text{curv}} = \begin{bmatrix} 1 & -1 & 0 & \cdots & 0 \\ 1 & -2 & 1 & \cdots & 0 \\ 0 & 1 & -2 & \ddots & \vdots \\ \vdots & \ddots & \ddots & \ddots & 1 \\ 0 & \cdots & 0 & -1 & 1 \end{bmatrix} \quad \text{or interior-only } (N_G - 2) \times N_G \text{ rows } (\mu_{i-1} - 2\mu_i + \mu_{i+1}).$$
   *(Note: both `createWs.py:161` and `makeModel.py:335` omit the boundary rows $i=0$ and $i=N_G-1$, applying only interior 2nd-difference constraints $\mu_{i-1} - 2\mu_i + \mu_{i+1}$. Because $\mathbf{A}_{\text{curv}} \mathbf{1} = \mathbf{0}$ and $\mathbf{A}_{\text{curv}} (a + b\, i) = \mathbf{0}$, curvature regularization on $\boldsymbol{\mu}$ does not penalize an overall normalization shift or linear tilt relative to MC.)*

2. **TUnfold-style regularization** (Schmitt, JINST 7 (2012) T10003): penalizes curvature of the **absolute yield difference** from the MC bias vector, $\mathbf{v}(\boldsymbol{\mu}) = \mathbf{x} - \mathbf{x}_{\text{MC}}$ where $x_i - x_{\text{MC}, i} = (\mu_i - 1) N_{\text{MC}, i}$ and $N_{\text{MC}, i} = \sum_{j=1}^{N_R} R_{ji}$:
   $$P_{\text{TUnfold}}(\boldsymbol{\mu}) = \frac{1}{\delta^2} \sum_{i=1}^{N_G-2} \left[ (\mu_{i-1} - 1) N_{\text{MC}, i-1} - 2(\mu_i - 1) N_{\text{MC}, i} + (\mu_{i+1} - 1) N_{\text{MC}, i+1} \right]^2.$$
   Note that in `regularisation.md:152` and `makeModel.py:361-379`, $N_{\text{MC}, i}$ is summed over reconstructed bins (`shapeSig_GenBin<i>_RecoBin<j>__norm`), which is the *reconstructed* (efficiency-folded) MC yield $\varepsilon_i x_{\text{MC}, i}$ rather than pre-efficiency truth yield $x_{\text{MC}, i}$ (also sensitive to any bin-width scaling if bins have unequal widths).

#### 2.4.3 Choosing $\delta$ & Bias-Variance Trade-off
Regularization introduces a **controlled bias** toward the kernel of $\mathbf{A}$ (e.g., MC shape or smooth ratio) in exchange for reduced variance and reduced bin-to-bin anti-correlations. Standard selection criteria referenced via the CMS Statistics Committee unfolding guidelines (`CMS/ScrecUnfolding`) and Marini (LHCXSWG 2015) are:
- **L-curve method**: plot $\log P(\hat{\boldsymbol{\mu}}(\tau))$ vs. $\log (-2\ln L(\hat{\boldsymbol{\mu}}(\tau)))$ as $\tau = 1/\delta^2$ varies and pick the point of maximum curvature ("corner").
- **Minimum average global correlation coefficient**: minimize
  $$\rho_{\text{avg}}(\delta) = \frac{1}{N_G} \sum_{i=1}^{N_G} \rho_i, \qquad \rho_i = \sqrt{1 - \frac{1}{V_{ii} (V^{-1})_{ii}}},$$
  where $\mathbf{V}$ is the post-fit covariance matrix of $\hat{\boldsymbol{\mu}}$.
- **Toy bias & coverage validation**: mandatory per CMS SC warning (`regularisation.md:90`); evaluate pulls and 68% interval coverage across alternative truth shapes (injected bias spectra) to verify bias remains well below statistical/systematic uncertainty. **Crucially, Combine itself does not implement L-curve or $\rho_{\text{avg}}$ optimization** — users must script scans over `--setParameters delta=...` externally using `MultiDimFit --saveFitResult` (or `FitDiagnostics`) to extract $\mathbf{V}$.

---

### 2.5 Simplified Likelihoods (SLv1 vs. SLv2)

The Simplified Likelihood (SL) framework (CMS-NOTE-2017-001; Buckley, Citron, Fichet, Kraml, Waltenberger, Wardle, JHEP 04 (2019) 064, arXiv:1809.05548) compresses an experimental counting/binned likelihood with $P$ signal-region bins and $N \ge P$ elementary nuisance parameters $\boldsymbol{\delta}$ into $P$ combined bin-level nuisance parameters $\boldsymbol{\theta} = (\theta_1, \dots, \theta_P)^T$, assuming systematic uncertainties on the tested BSM signal $n_{s,I}(\boldsymbol{\alpha})$ are negligible compared to background uncertainties (or separately profiled).

#### 2.5.1 SLv1 (Leading-Order Gaussian Covariance Approximation — CMS-NOTE-2017-001)
Retaining only the leading-order multivariate Central Limit Theorem (mean $m_{1,I}$ and $P \times P$ background covariance matrix $V_{IJ} = m_{2,IJ}$):
$$L_{\text{SLv1}}(\boldsymbol{\alpha}, \boldsymbol{\theta}) = \prod_{I=1}^{P} \mathrm{Pois}\!\left(n_I^{\text{obs}} \,\middle|\, n_{s,I}(\boldsymbol{\alpha}) + m_{1,I} + \theta_I\right) \cdot \frac{\exp\!\left(-\frac{1}{2} \boldsymbol{\theta}^T \mathbf{V}^{-1} \boldsymbol{\theta}\right)}{\sqrt{(2\pi)^P \det \mathbf{V}}}.$$
**Limitations of SLv1**:
1. Symmetric Gaussian shift $m_{1,I} + \theta_I$ has support on $(-\infty, +\infty)$, allowing unphysical **negative expected yields** ($n_I \le 0$) in low-count / high-uncertainty tail bins (truncating the Gaussian causes improper posteriors and non-smooth profile likelihoods).
2. Cannot capture positive skewness intrinsic to multiplicative (`lnN`) or control-region (`gmN`) background uncertainties.

#### 2.5.2 SLv2 (Next-to-Leading-Order Skewed Quadratic Expansion — JHEP 04 (2019) 064)
Keeping the next-to-leading $O(1/\sqrt{N})$ skewness term in the multivariate CLT characteristic function (retaining diagonal third moments $m_{3,I} \equiv \mathbf{E}[(\hat{n}_I - \mathbf{E}[\hat{n}_I])^3]$ and neglecting off-diagonal skewness tensor entries $m_{3,IJK}$), the deformed background yield distribution is mapped onto **unit-variance correlated standard Gaussians** $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\rho})$ via a **quadratic** bin-yield parameterization (Eqs. 3–5 of arXiv:1809.05548):
$$n_I(\boldsymbol{\alpha}, \theta_I) = n_{s,I}(\boldsymbol{\alpha}) + a_I + b_I \theta_I + c_I \theta_I^2,$$
$$L_{\text{SLv2}}(\boldsymbol{\alpha}, \boldsymbol{\theta}) = \prod_{I=1}^{P} \mathrm{Pois}\!\left(n_I^{\text{obs}} \,\middle|\, n_{s,I}(\boldsymbol{\alpha}) + a_I + b_I \theta_I + c_I \theta_I^2\right) \cdot \frac{\exp\!\left(-\frac{1}{2}\boldsymbol{\theta}^T \boldsymbol{\rho}^{-1} \boldsymbol{\theta}\right)}{\sqrt{(2\pi)^P \det\boldsymbol{\rho}}}.$$
*(Note: Because $a_I + b_I \theta_I + c_I \theta_I^2$ is a quadratic polynomial in $\theta_I$ with minimum $a_I - b_I^2 / (4 c_I)$ when $c_I > 0$, positive skewness naturally provides a lower bound on background yields without truncation! Note also that `a_I`, `b_I`, `c_I` are quadratic in $\theta_I$, whereas inverting $m_{3,I}$ requires solving a **cubic** equation for $c_I$.)*

**Forward moment relations** (Eqs. 6–8, using Isserlis'/Wick's theorem for $\boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\rho})$ with $\rho_{II} = 1$):
$$m_{1,I} = \mathbf{E}[\hat{n}_I] = a_I + c_I,$$
$$m_{2,IJ} = \mathbf{E}\!\left[(\hat{n}_I - m_{1,I})(\hat{n}_J - m_{1,J})\right] = b_I b_J \rho_{IJ} + 2 c_I c_J \rho_{IJ}^2,$$
$$m_{3,I} = \mathbf{E}\!\left[(\hat{n}_I - m_{1,I})^3\right] = 6 b_I^2 c_I + 8 c_I^3 = 6 m_{2,II} c_I - 4 c_I^3.$$

**Exact closed-form inversion** from $(m_{1,I}, m_{2,IJ}, m_{3,I})$ to $(a_I, b_I, c_I, \rho_{IJ})$ (Eqs. 9–12 of arXiv:1809.05548):
$$c_I = -\operatorname{sign}(m_{3,I}) \sqrt{2 m_{2,II}} \, \cos\!\left(\frac{4\pi}{3} + \frac{1}{3} \arctan\!\left(\sqrt{8 \frac{m_{2,II}^3}{m_{3,I}^2} - 1}\right)\right),$$
$$b_I = \sqrt{m_{2,II} - 2 c_I^2}, \qquad a_I = m_{1,I} - c_I,$$
$$\rho_{IJ} = \frac{1}{4 c_I c_J} \left(\sqrt{(b_I b_J)^2 + 8 c_I c_J m_{2,IJ}} - b_I b_J\right) \quad \xrightarrow{c_I c_J \to 0} \quad \frac{m_{2,IJ}}{b_I b_J}.$$

**Domain of validity & boundary breakdown**:
- The trigonometric cubic root exists (real radicand) iff
  $$8 m_{2,II}^3 \ge m_{3,I}^2 \iff \left|\gamma_I\right| \equiv \frac{|m_{3,I}|}{m_{2,II}^{3/2}} \le 2\sqrt{2} \approx 2.8284.$$
  When $|\gamma_I| > 2\sqrt{2}$ (extreme skewness, e.g. very small CR counts with `gmN`), the quadratic normal expansion breaks down and $O(\theta_I^3)$ terms would be required; `SLtools` must clamp or fall back.
- In the symmetric limit $m_{3,I} \to 0$, $c_I \to 0$, $b_I \to \sqrt{m_{2,II}}$, $a_I \to m_{1,I}$, and $\rho_{IJ} \to m_{2,IJ}/\sqrt{m_{2,II}m_{2,JJ}}$, smoothly recovering SLv1.
- If $N < P$ (fewer independent systematic nuisances than bins), $m_{2,IJ}$ and $\boldsymbol{\rho}$ are **singular** (rank $\le N$), breaking $\boldsymbol{\rho}^{-1}$.

#### 2.5.3 Moment Extraction in Combine's `FitDiagnostics`
When `FitDiagnostics` runs with `--saveShapes --saveWithUncertainties --saveOverallShapes --numToysForShapes N`, it draws $N$ parameter vectors from the multivariate Gaussian fit covariance (post-fit for `shapes_fit_b`/`shapes_fit_s`; constraint-fit covariance for `shapes_prefit`), evaluates the total bin yield (actually bin density $X_i^{(t)} = Y_i^{(t)} / \Delta_i$ for `RooAbsPdf`/`RooDataHist` inputs!) for each toy, and computes (`src/FitDiagnostics.cc:941-1082`):
- `overall_total_covar` (centered on MLE $\hat{x}_i$):
  $$C_{ij}^{\text{MLE}} = \frac{1}{N} \sum_{t=1}^{N} (X_i^{(t)} - \hat{x}_i)(X_j^{(t)} - \hat{x}_j).$$
- `overall_total_M1`, `overall_total_M2`, `overall_total_M3` (centered on toy sample mean $\bar{X}_i$, via one-pass raw-moment expansion):
  $$M_{1,i} = \frac{1}{N}\sum_{t=1}^N X_i^{(t)}, \qquad M_{2,ij} = \frac{1}{N}\sum_{t=1}^N X_i^{(t)} X_j^{(t)} - M_{1,i} M_{1,j},$$
  $$M_{3,i} = \frac{1}{N}\sum_{t=1}^N \left(X_i^{(t)}\right)^3 - 3 M_{1,i}\left(\frac{1}{N}\sum_{t=1}^N \left(X_i^{(t)}\right)^2\right) + 2 M_{1,i}^3.$$
When converting back from bin densities to absolute bin yields in `makeLHInputs.py:293-342`, moments scale as powers of bin width $\Delta_i$: $Y \propto \Delta_i$, $M_{1,i} \mapsto \Delta_i M_{1,i}$, $M_{2,ij} \mapsto \Delta_i \Delta_j M_{2,ij}$, and $M_{3,i} \mapsto \Delta_i^3 M_{3,i}$.

---

### 2.6 Look-Elsewhere Effect (LEE)

When scanning a nuisance parameter present only under the alternative hypothesis (e.g., resonance mass $m \in [L, U]$) with local test statistic $q_0(m)$ (asymptotically $\frac{1}{2}\delta(0) + \frac{1}{2}\chi^2_1$ for one-sided $\mu \ge 0$), the global test statistic is $q_0(\hat{m}) = \max_{m \in [L, U]} q_0(m)$, or equivalently $\sigma_{\max} = \max_m Z_{\text{local}}(m)$.

1. **Direct toy-based global p-value** (`nonstandard.md:1116-1129`): generate $N_{\text{toys}}$ background-only toys ($\mu=0$, `--toysFrequentist`), scan $Z_{\text{local}}^{(t)}(m_k)$ across grid points $m_k \in [L, U]$, record $\sigma_{\max}^{(t)} = \max_k Z_{\text{local}}^{(t)}(m_k)$, and compute:
   $$p_{\text{global}} = \frac{1}{N_{\text{toys}}} \sum_{t=1}^{N_{\text{toys}}} \mathbb{I}\!\left(\sigma_{\max}^{(t)} > \sigma_{\text{obs}}\right).$$
   Exact (including non-asymptotic effects), but computationally prohibitive for $5\sigma$ excesses ($\mathcal{O}(10^7)$ toys needed).
2. **Gross–Vitells asymptotic upcrossing bound** (EPJC 70 (2010) 525, arXiv:1005.1891 Eq. 3; implemented in Combine's `leeFromUpcrossings.py`, updated on `main` Nov 2026):
   $$P\!\left(q_0(\hat{m}) > c\right) \le P(\chi^2_s > c) + \langle N(c_0) \rangle \left(\frac{c}{c_0}\right)^{(s-1)/2} e^{-(c - c_0)/2},$$
   where for a 1D one-sided resonance search ($s = 1$, dividing by 2 for $\mu \ge 0$),
   $$p_{\text{global}} \le p_{\text{local}} + \langle N(c_0) \rangle e^{-(c - c_0)/2},$$
   and $\langle N(c_0) \rangle$ is the mean number of upcrossings of a low reference level $c_0$ (e.g. $c_0 = 0.5$) estimated from a small ensemble of background-only toys (only $\mathcal{O}(100)$ toys needed).

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 `FitDiagnostics` CLI, Output Schema & Companion Tools

#### 3.1.1 Key CLI Flags & Defaults
| Flag | Default | Semantics & Notes |
|---|---|---|
| `-M FitDiagnostics` | — | Runs pre-fit constraint fit (if constrained NPs exist), b-only fit ($\mu=0$), and s+b fit (floating $\mu$). Legacy alias: `MaxLikelihoodFit`. |
| `--justFit` | `false` | Runs only s+b fit; skips b-only fit and suppresses `fitDiagnostics*.root` creation. |
| `--skipBOnlyFit` / `--skipSBFit` | `false` | Skips b-only or s+b fit while still writing `fitDiagnostics*.root`. Combine `--customStartingPoint --skipSBFit --setParameters r=<val>` to save shapes at a fixed custom `r` inside `shapes_fit_b`. |
| `--minos <arg>` | POI only | `all`: run MINOS for all parameters; `none`: skip MINOS (HESSE only). Default runs MINOS for 1st POI, HESSE for all other params. |
| `--robustFit <0\|1>` | `0` | Likelihood-scan crossing finder for POI 68% interval (at $\Delta\text{NLL} \approx 0.494473$, i.e. exact 0.68 quantile, not 0.6827!). |
| `--stepSize <float>` | `0.1` | Relative step size (fraction of parameter range) for `--robustFit 1`. |
| `--setRobustFitAlgo` | `Minuit2,migrad` | Minimizer for robust fit; falls back to `cminDefaultMinimizer*` if unset. |
| `--setRobustFitStrategy` | `0` | Minimizer strategy for robust fit. |
| `--setRobustFitTolerance` | `0.1` | Minimizer tolerance for robust fit. |
| `--setCrossingTolerance` | `0.0001` | Target $\Delta\text{NLL}$ precision for crossing search. |
| `--robustHesse <0\|1>` | `0` | Custom numerical Hessian + inversion when Minuit HESSE forces covariance PD; drops problematic parameters if still non-PD (logged to stdout); reports `covQual` "Unknown, matrix was externally provided". |
| `--ignoreCovWarning` | `false` | Overrides Combine's automatic suppression of `--saveWithUncertainties` when `covQual() < 3`. |
| `--preFitValue <float>` | `1.0` | Value of `r` used to evaluate `shapes_prefit` and `norm_prefit` (MUST set `--preFitValue 0` for Type B SL!). |
| `--saveShapes` | `false` | Writes `shapes_prefit/`, `shapes_fit_s/`, `shapes_fit_b/` subfolders (`TH1F` per process + `total`, `total_signal`, `total_background`, `total_covar` `TH2F`, `data` `TGraphAsymmErrors` with Garwood 68% Poisson bars). |
| `--saveWithUncertainties` (`--saveWithUnc`) | `false` | Propagates fit covariance via resampling into bin errors and `total_covar` (and `overall_total_M1/M2/M3`). |
| `--numToysForShapes <int>` | `200` | Number of covariance-resampling draws for `--saveWithUncertainties` (docs recommend `2000`–`10000` for SL). |
| `--saveOverallShapes` (`--saveOverall`) | `false` | Concatenates all channels into `total_overall`, `total_background`, `total_signal`, `total_data`, `total_bin_width`, `overall_total_covar`, `overall_total_M1`, `overall_total_M2`, `overall_total_M3`. |
| `--saveNormalizations` | `false` | Writes `RooArgSet`s `norm_prefit`, `norm_fit_s`, `norm_fit_b` (`RooConstVar`s named `<ch>/<proc>`, extended/shape models only; for counting cards add `shapes * * FAKE` or convert via `combineCards.py card.txt -S`). |
| `--savePredictionsPerToy` | `false` | Adds branches `n_exp[_final]_bin<ch>_proc_<proc>` and per-bin `n_exp[_final]_bin<ch>_proc_<proc>_<i>` to `tree_prefit`, `tree_fit_sb`, `tree_fit_b`. |
| `--plots` | `false` | Saves `covariance_fit_s/b` (`TH2D`) and per-channel/per-observable `RooPlot` objects + `.png` files (linear + logy); filterable via `--signalPdfNames` / `--backgroundPdfNames`. |
| `--noErrors` | `false` | Disables error calculations (recommended alongside `--toysFrequentist --minos none` for fast toy-by-toy diagnostics). |

#### 3.1.2 `fitDiagnostics<Name>.root` Output Schema & Status Encoding
- **Fit status integer (`fit_status` branch in `tree_fit_sb`/`tree_fit_b`)**:
  $$\texttt{fit\_status} = 100 \times \texttt{hesse\_status} + 10 \times \texttt{minos\_status} + \texttt{minuit\_summary\_status},$$
  with `-1` signaling failed fit (`minuit_summary_status` not in `{0, 1}`). Branch `numbadnll` records invalid NLL evaluations.
- **Top-level objects**: `nuisances_prefit` (`RooArgSet`), `nuisances_prefit_res` (`RooFitResult`, documented on `main`!), `fit_b` (`RooFitResult`), `fit_s` (`RooFitResult`), `tree_prefit` / `tree_fit_sb` / `tree_fit_b` (`TTree` with nuisance values + `<nuis>_In` global observables), optional `norm_prefit`/`norm_fit_s`/`norm_fit_b`, optional `covariance_fit_s`/`covariance_fit_b`, optional `shapes_prefit`/`shapes_fit_s`/`shapes_fit_b`.
- **Bin content convention (`nonstandard.md:208-210`)**:
  - `TH1`-input shape datacards: x-axis = bin index; bin content = **absolute event yield**.
  - `RooAbsPdf`/`RooDataHist`-input datacards: x-axis = observable; bin content = **PDF density (events / bin width)**! Absolute bin count requires `h.GetBinContent(i) * h.GetBinWidth(i)` (which `FitDiagnostics` records in `total_bin_width` for `--saveOverallShapes`).
- **Companion scripts**:
  - `test/diffNuisances.py fitDiagnosticsTest.root [--all] [--abs] [--poi r] [--pullDef X] [--format text|html|latex|twiki] [--sortBy correlation|impact] [--regex '...'] [-g out.root] [--skipFitS] [--skipFitB]` (default thresholds: `vtol=0.3`, `stol=0.1`, `vtol2=2.0`, `stol2=0.5`).
  - `test/mlfitNormsToText.py fitDiagnostics.root [--uncertainties]`.
  - `test/plotParametersFromToys.C`: `plotParametersFromToys("fitDiagnosticsToys.root", "fitDiagnosticsData.root", "workspace.root", "cut")` $\to$ `tree_fit_(s)b.{pdf,root}` (CMS AN-2012/317).

---

### 3.2 Constraint Scaling, Impacts, Uncertainty Breakdowns & Channel Masking

#### 3.2.1 Constraint Scaling (`text2workspace.py`)
| Option | Syntax | Exact Workspace Effect (`python/ModelTools.py:401-451`) |
|---|---|---|
| Constant width scaling | `--X-rescale-nuisance '<regex>' <factor>` (repeatable) | Applies `re.match(regex, name)` (anchored at start!) to `lnN` and `shape*` (not `shapeU`). Sets Gaussian width $\sigma = \text{factor}$ and parameter bounds to `[-4*factor, +4*factor]` (`shape`) or `[-7*factor, +7*factor]` (`lnN`, other `shape*`). Last matching option overwrites earlier ones. |
| Functional width scaling | `--X-nuisance-function '<regex>' '<RooFit factory expr>'` | Replaces Gaussian width $\sigma$ with a RooFit expression, e.g. `'expr::lumisyst("1/sqrt(@0)",lumiscale[1])'`. Forces standard `Gaussian` (not `SimpleGaussianConstraint`), disables `optimizeBounds`, and sets dynamic bounds `[-5*sig, +5*sig]` via `prod` objects (`<n>_BoundLo`, `<n>_BoundHi`). |
| Group functional scaling | `--X-nuisance-group-function <group> '<RooFit factory expr>'` | Same as `--X-nuisance-function`, applied to all nuisances in datacard group `<group>`. Evaluated *after* `--X-nuisance-function` and silently overrides it if both match. |

**Order-of-creation trick (`nonstandard.md:260-261`)**: `doNuisances()` runs before `doRateParams()` in `ModelTools.py`. Passing `lumiscale[1]` inside the factory expression instantiates `lumiscale` early in the workspace; `rateParam` creation later reuses that existing `RooRealVar`.

#### 3.2.2 Nuisance Parameter Impacts (`combineTool.py -M Impacts`)
Standard 4-stage pipeline (invoking `combine -M MultiDimFit --algo impact -P <nuis>` under the hood):
1. `text2workspace.py card.txt -m 125`
2. `combineTool.py -M Impacts -d card.root -m 125 --doInitialFit --robustFit 1 [--redefineSignalPOIs ...]`
3. `combineTool.py -M Impacts -d card.root -m 125 --robustFit 1 --doFits [--parallel N | --job-mode ...]`
4. `combineTool.py -M Impacts -d card.root -m 125 -o impacts.json`
5. `plotImpacts.py -i impacts.json -o impacts [-t rename.json] [--POI X] [--pullDef ...]`

#### 3.2.3 Uncertainty Breakdown (`MultiDimFit` Snapshots + `plot1DScan.py`)
1. Declare groups in datacard: `<groupName> group = np1 np2 ...` (or `+=` to append).
2. `text2workspace.py card.txt -m 125`
3. Save post-fit snapshot: `combine card.root -M MultiDimFit --saveWorkspace -n .postfit` (writes snapshot named `MultiDimFit` inside `higgsCombine.postfit.MultiDimFit.mH120.root`; note default `-m 120` unless `-m 125` is passed!).
4. Run baseline total scan and progressively frozen scans from the snapshot:
   - Total: `combine <postfit.root> -M MultiDimFit --algo grid --snapshotName MultiDimFit --setParameterRanges r=0,4 -n .total`
   - Group freezes: add `--freezeNuisanceGroups g1`, then `--freezeNuisanceGroups g1,g2`, ...
   - Stat-only: add `--freezeParameters allConstrainedNuisances`
5. Combine scans: `plot1DScan.py <total.root> --main-label "Total Uncert." --others <f1.root>:"label":<color> ... --breakdown "g1,g2,...,rest,stat" --output breakdown`.

*(Note on post-fit toy generation from snapshots: the same `--saveWorkspace` + `--snapshotName MultiDimFit` mechanism is used across Combine to generate post-fit toys or Asimov datasets using `--toysFrequentist` or `--bypassFrequentistFit`, freezing/setting parameters from the saved post-fit state.)*

#### 3.2.4 Channel Masking (`--channel-masks`)
- Build workspace: `text2workspace.py datacard.txt --channel-masks` (recommended after naming channels cleanly via `combineCards.py chA=cardA.txt chB=cardB.txt > datacard.txt`).
- Creates a constant `RooRealVar` named `mask_<CHANNELNAME>` (default `0`, range `[0, 1]`) for every channel.
- Activate mask at Combine runtime: `--setParameters mask_<CHANNELNAME>=1`.
- Masked channels drop out of the NLL sum while retaining all PDFs, normalizations, and nuisance parameters in the workspace, enabling CR-only fits that still output extrapolated post-fit shapes and covariance matrices in the masked SR (`shapes_fit_b/<SR>/total_background`).

---

### 3.3 Discrete Profiling & Parametric / Unbinned / Spline Mechanics

#### 3.3.1 Datacard & Workspace Wiring for Parametric / Unbinned / `RooMultiPdf` Models
| Element | Convention / Syntax | Behavior |
|---|---|---|
| Shape line | `shapes <proc> <ch> <ws_file.root> <ws_name>:<pdf_name>` | Loads `RooAbsPdf` (or `RooDataHist`) from `RooWorkspace`. |
| Extended normalization | `<pdf_name>_norm` (`RooRealVar` or `RooAddition`/`RooFormulaVar`) in workspace + `rate 1` in datacard | Combine multiplies datacard `rate` by `<pdf_name>_norm`. For `RooParametricHist` and freely floating `RooMultiPdf` backgrounds, set datacard `rate` to `1` and put total yield in `<pdf>_norm`. |
| Discrete nuisance | `<cat_name> discrete` in datacard | Registers `RooCategory` `<cat_name>` in `CascadeMinimizerGlobalConfigs::O().pdfCategories`. |
| Flat parameter | `<param_name> flatParam` in datacard | Declares unconstrained workspace parameter (recommended for `RooParametricHist` SR bin yields, though non-constant linked `RooRealVar`s float automatically). |
| Parametric Gaussian NP | `<param_name> param <mean> <sigma> [min,max]` | Adds external Gaussian constraint; **MUST** use `<sigma> = 1` if shared with `lnN`/`shape` nuisances of the same name in other channels (`nonstandard.md:1114`). |
| Built-in / RooFit parametric PDFs | `RooExponential`, `RooChebychev`, `RooBernstein` / `RooBernsteinFast`, `RooGenericPdf`, `RooGaussian`, `RooDoubleCBFast` / `RooCrystalBall`, `RooPower`, `RooParametricHist`, `RooParametricHist2D`, `RooParametricShapeBinPdf`, `RooSpline1D`, `RooSplineND` | `RooParametricHist` (per-bin yield vector), `RooParametricShapeBinPdf` (integrates a continuous parametric PDF over `TH1` bin edges, max 2000 bins hardcoded via `Double_t xArray[2000]`), `RooSpline1D` (GSL `ROOT::Math::Interpolator`, default `"CSPLINE"`), `RooSplineND` (Eigen Gaussian RBF from `TTree`). |

#### 3.3.2 Discrete Profiling CLI & `--X-rtd` Runtime Defines (`src/CascadeMinimizer.cc`, `src/CachingNLL.cc`)
| Option / Runtime Define | Default | Exact Behavior |
|---|---|---|
| `--cminDiscreteMinTol <double>` | `0.001` | Stopping tolerance on $|\text{NLL}_{\text{prev}} - \text{NLL}_{\text{curr}}|$ in `iterativeMinimize` loop (max `15` outer iterations). |
| `--cminRunAllDiscreteCombinations` | `false` (`runShortCombinations=true`) | Switches from `iterativeMinimize` to 3-mode `multipleMinimize`: Mode 0 (orthogonal sweep), Mode 1 (if $>1$ discrete category: orthogonal sweep pruning indices with $\text{NLL} > \text{minimumNLL} + 5$), Mode 2 (Cartesian product of unpruned indices). |
| `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` | `0` | Disables constant data/saturated zero-point subtraction in `CachingNLL.cc:652` so absolute penalized $2(\Delta\text{NLL} + \text{nll} + \text{nll}_0)$ values can be compared across separate fixed-`pdf_index` scans and the floating envelope. Requires `--saveNLL`. |
| `--X-rtd MINIMIZER_freezeDisassociatedParams` | `0` | Freezes shape parameters belonging to inactive PDFs inside `RooMultiPdf` during minimization (eliminates flat directions in HESSE/Minuit and speeds up fits). Variant `_verbose` logs frozen/unfrozen sets. |
| `--X-rtd MINIMIZER_multiMin_maskChannels=<1\|2>` | `0` | Masks channels during discrete index scans (`1`: keep all channels with discrete indices unmasked; `2`: keep only the channel whose discrete index is currently changing unmasked). **Silently inactive** unless `MINIMIZER_freezeDisassociatedParams` is also set AND using the `combine` (`CachingSimNLL`) backend! |
| `--X-rtd MINIMIZER_skipDiscreteIterations` | `0` | Completely bypasses discrete profiling loop even if `pdfCategories` is non-empty (`CascadeMinimizer.cc:418`). |

---

### 3.4 Unfolding & `constr` Mechanics

#### 3.4.1 `multiSignalModel` Setup
```sh
text2workspace.py -m 125 --X-allow-no-background -o datacard.root datacard.txt \
  -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel \
  --PO map='.*GenBin0.*:r_Bin0[1,-1,20]' ...
```
- `--X-allow-no-background` is required whenever the datacard models only unfolded signal truth bins with no background processes.
- Fit and profile-scan with all other truth bins floating:
  ```sh
  combine -M MultiDimFit --setParameters r_Bin0=1,... -t -1 -m 125 \
    --algo grid --points 100 -P r_Bin1 --setParameterRanges r_Bin1=0.5,1.5 \
    --floatOtherPOIs=1 datacard.root
  ```

#### 3.4.2 `constr` Datacard Directive (`python/DatacardParser.py:515`, `python/ModelTools.py:587-638`)
Four accepted syntaxes:
```text
<name> constr <formula> <delta_number>
<name> constr <formula> <delta_var>[<init_val>]
<name> constr <formula> <dep1,dep2,...> <delta>
<name> constr <formula> {<dep1>,<dep2>,...} <delta>
```
Exact workspace objects generated by `ModelTools.py:633-637`:
```text
Gaussian::<name>_Pdf( <name>_In[0.], RooFormulaVar::<name>_Func("<formula>", {<deps>}), <name>_S[<delta>] | <delta_var>[<val>] )
```
- `<name>_Pdf` is multiplied into `nuisancePdf` (`ModelTools.py:824`), so it enters the NLL as a constraint term.
- `<name>` is explicitly excluded from the `nuisances` `RooArgSet` (`if p != "constr"`, `ModelTools.py:819`), and `<name>_In` is **NOT** added to `globalObservables` (so frequentist toys do NOT randomize `<name>_In` away from 0 — desirable for a fixed Tikhonov penalty!).
- `constr` is vetoed from `nuisance edit` (`python/NuisanceModifier.py:177`).
- Using a named parameter `delta[0.03]` allows scanning regularization strength at runtime via `--setParameters delta=...` without rebuilding the workspace!

---

### 3.5 Simplified Likelihood Workflow & Architecture

| Step | Type A (CRs in Datacard) | Type B (SR-Only Datacard) |
|---|---|---|
| 1. Workspace | `text2workspace.py --channel-masks --X-allow-no-signal --X-allow-no-background card.txt -o card.root` | `text2workspace.py --X-allow-no-signal --X-allow-no-background card.txt -o card.root` |
| 2. Moment extraction | `combine card.root -M FitDiagnostics --saveShapes --saveWithUnc --numToysForShape 2000 --setParameters mask_SR1=1,mask_SR2=1 --saveOverall -n Name` (use `shapes_fit_b`) | Run 1 (bkg moments): `... --saveOverall --preFitValue 0 --numToysForShape 2000 -n Name` (`shapes_prefit`). Run 2 (signal yield for validation): `... --saveOverall --preFitValue 1 --numToysForShape 1 -n Name2` (`shapes_prefit/total_signal`). |
| 3. Filter / Aggregate | `python test/simplifiedLikelihoods/makeLHInputs.py -i fitDiagnosticsName.root -o SLinput.root --filterStrings SR` (or `--config` with `aggregateCFG.py`, **buggy — see §4.4!**) | `python test/simplifiedLikelihoods/makeLHInputs.py -i fitDiagnosticsName.root -o SLinput.root` (and on `Name2`) |
| 4. Python export | `python test/simplifiedLikelihoods/convertSLRootToPython.py -O mymodel.py -s ... -b ...:shapes_fit_b/total_M1 -d ...:shapes_fit_b/total_data -c ...:shapes_fit_b/total_M2 -t ...:shapes_fit_b/total_M3` | Same, pointing to `shapes_prefit/total_M1`, `total_M2`, `total_M3`, `total_data` and `SLinput2.root:shapes_prefit/total_signal`. |
| 5. Validation | Compare `SLtools` (`simplike.SLParams(bkg, cov[, m3], obs=data, sig=sig).tmu(mu)`) vs. full Combine `MultiDimFit --algo grid` ($2\Delta\text{NLL}$). | Same. |
| 6. Publication | Publish bin data, expected background $m_1$, covariance $m_2$, (optional) third moments $m_3$ as HEPData YAML tables / covariance matrices (or error-source format per arXiv:1809.05548 §4.3; `SLtools` converts HEPData YAML to SL Python configs; Combine itself has no HEPData exporter). | Same. |

---

### 3.6 Evolution Across `v10.3.1 -> v11.1.0 -> main`

| Version / Commit | Affected Area | Exact Change |
|---|---|---|
| `v10.1.0` (PR #1024, #1040, #1002) | Discrete profiling, `shapeU`, `RooParametricHist` | Standardized `RooMultiPdf` implementation; added flat prior `shapeU` for shapes; added ABCD `RooParametricHist` tutorial. |
| `v10.3.0` (PR #1124, #1134, #1139) | Interference, Minimizer, Python 3 | Added `InterferenceModel` CI test; removed `SequentialMinimizer`; dropped Python 2 support (exposing legacy Python 2 scripts like `makeLHInputs.py`!). |
| `v10.3.2`–`v10.4.2` (PR #1166, #1187, #1195) | Ranges, Channel masks, `FitDiagnostics` | Added `RooRealVar` clamping; added CTest for channel masks; fixed `combineCreateNLL` arguments inside `FitDiagnostics`. |
| `v10.5.1` (PR #1217, #1226, #1227, #1236) | `RooParametricHist`, `RooMultiPdf`, MCMC | Added RooFit AD/codegen support to `RooParametricHist`; enabled `RooMultiPdf` CI on CMSSW 16; fixed `CascadeMinimizer::minos()` return code; added `debugChains.py` MCMC diagnostic tool. |
| `v10.6.1`–`v11.0.0` (PR #1243, #1262) | Bounds, CMSSW 16 / ROOT 6.36 | Replaced `RooRealVar::removeRange()` usage; moved baseline to CMSSW 16 / ROOT 6.36.07. |
| `v11.1.0` (2026-09-28; PR #1250, #1253, #1268) | Discrete profiling, Parametric PDFs | Documented multi-category discrete profiling algorithm flowchart (`AlgoFlowChart.png`, `cminDiscreteMinTol`, `cminRunAllDiscreteCombinations`) in `nonstandard.md`; schema evolution for `RooBernsteinFast`; numerically stable `RooDoubleCBFast` tail integrals near $n_1, n_2 \to 1$. |
| `v11.1.0 -> main` (Oct–Nov 2026) | `FitDiagnostics`, Channel masking, Discrete profiling, `RooPower`, `RooDoubleCBFast`, LEE | **(1) `FitDiagnostics` pre-fit fix (`1b40285`, `6983f28`)**: excludes `RooUniform` (`lnU`, `shapeU`, `unif`) from pre-fit constraint fit (fixing Issue #600 zero pre-fit uncertainties), restores `"combine"` backend for `simNuisancePdf`, documents `nuisances_prefit_res` in `nonstandard.md`. **(2) Channel masking on RooFit NLL backends (`cf375fc`)**: extends `--channel-masks` and codegen gradients beyond `CachingSimNLL`. **(3) Discrete profiling & NLL backends (`c3a8df2`, `3e5668a`, `f5895f9`)**: keeps `pdf_index` categories constant during `RooMinimizer` runs, improves freeze/unfreeze of disassociated params, forces minimizer rebuild for final floating pass on non-`combine` backends. **(4) Parametric AD (`0dd4f49`, `9e1dc32`, `6a51736`)**: `RooPower` codegen with Clad pullback using `std::expm1` / Taylor series at $c = -1$; `RooDoubleCBFast` schema evolution. **(5) LEE (`7252f69`, `e9af8b1`, `6426692`)**: `leeFromUpcrossings.py` sorts graphs by mass and defaults to full mass range. |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 `FitDiagnostics` & `diffNuisances.py` Traps
1. **Triple mathematical bug in `compatAsym` (`python/calculate_pulls.py:24-28` AND `nonstandard.md:148`)**:
   - **Operator precedence bug**: `1.0 / sx0 * sx0` evaluates in Python as `(1.0 / sx0) * sx0 == 1.0`, silently discarding any pre-fit uncertainty $\sigma_I \ne 1$.
   - **Variance vs. standard deviation confusion**: `sxo = 1.0 / (1/sx**2 - 1.0)` is a *variance* $\sigma_D^2$, yet the denominator computes `(sx * sx + sxo * sxo)**0.5 = sqrt(sigma^2 + sigma_D^4)` (dimensionally invalid!).
   - **Missing precision weight**: `xo = (x - (1/sx0^2)*x0) * sxo` omits dividing `x` by `sx*sx`, producing an incorrect data-only estimator $\nu_D$ (and even if fixed, comparing $\hat{\nu}$ with $\nu_D$ ignores their correlation; comparing independent $\nu_D$ and $\nu_I$ collapses identically to `diffPull`). **Never trust `--pullDef compatAsym`!**
2. **Approximate impact formula double-counts constraint (`nonstandard.md:84`)**: Documents $I(r,\nu) = \sigma_r \sigma_\nu \rho(r,\nu)$. Under a Gaussian approximation, shifting $\nu$ by $\pm\sigma_\nu$ shifts the conditional mean of $r$ by $\Delta r = \rho(r,\nu)\sigma_r$ (independent of $\sigma_\nu$'s scale once $\rho$ is dimensionless!). Multiplying by $\sigma_\nu$ gives units of $[r][\nu]$ and shrinks the apparent impact of strongly constrained nuisances by an extra factor of $\sigma_\nu$. (Verify `test/diffNuisances.py` exact line in Phase 2.)
3. **Silent contagion of `saveWithUncertainties_ = false` from `fit_b` to `fit_s` (`src/FitDiagnostics.cc:361`)**: When `fit_b` has `covQual() < 3` and `--ignoreCovWarning` is not set, `FitDiagnostics` mutates member flag `saveWithUncertainties_ = false`, silently disabling uncertainty propagation for `shapes_fit_s` even if `fit_s` converged cleanly with `covQual() == 3`!
4. **Directory name typo in `nonstandard.md:190`**: Documentation claims `--saveShapes` creates `shapes_fit_sb`, whereas Combine actually writes `shapes_fit_s` (while the `TTree` is named `tree_fit_sb` — classic inconsistent CMS naming!).
5. **Pre-fit flat-constraint crash/zero-error bug in `v11.1.0` (fixed on `main`)**: Prior to commit `6983f28`, any card with `lnU`, `shapeU`, or `unif` caused HESSE on `simNuisancePdf` to hit a singular Hessian, zeroing pre-fit uncertainties for *all* nuisances (Issue #600).
6. **Multi-toy `norm_fit_s/b` overwrite**: With `-t N`, `norm_fit_s`/`norm_fit_b`/`norm_prefit` silently hold only the **last** toy; per-toy yields require `--savePredictionsPerToy`.
7. **Counting-card failure**: `--saveNormalizations` and `--saveShapes` fail or write empty folders on pure counting cards unless converted with `shapes * * FAKE` or `combineCards.py -S`.

### 4.2 Discrete Profiling (`RooMultiPdf` & `CascadeMinimizer`) Traps
1. **Parameter-count penalty frozen at workspace creation & includes the observable (`src/CachingMultiPdf.cc:31-35`)**: `RooMultiPdf` computes `pdf->getVariables()->selectByAttrib("Constant", false)->size()` in its constructor and permanently stores it as `RooConstVar`s. Consequence: (a) the observable `x` is counted as $+1$ parameter on every PDF (cancels in $\Delta N_p$, but shifts absolute $2\text{NLL}$ by $+2c_{\text{NLL}}$); (b) freezing a shape parameter at Combine runtime via `--freezeParameters` does **not** reduce that PDF's penalty!
2. **`MINIMIZER_multiMin_maskChannels` silently ignored without `MINIMIZER_freezeDisassociatedParams` (`src/CascadeMinimizer.cc:519`)**: Line 519 literally evaluates `freezeDisassParams ? runtimedef::get("MINIMIZER_multiMin_maskChannels") : 0`. Furthermore, `dynamic_cast<CachingSimNLL*>(&nll_)` makes it a silent no-op on RooFit `cpu`/`codegen` backends!
3. **`--cminRunAllDiscreteCombinations` does NOT actually test all combinations (`src/CascadeMinimizer.cc:485-488,678-704`)**: For $>1$ discrete category, Mode 1 still prunes any index whose NLL exceeds `minimumNLL + 5` ($\Delta(2\text{NLL}) > 10$, hardcoded `double maxDeviation = 5; // FIXME this should be made configurable!`) before Mode 2 enumerates combinations.
4. **Temporary override of analytic Barlow-Beeston & strategy (`src/CascadeMinimizer.cc:534-538`)**: `multipleMinimize` silently sets `MINIMIZER_no_analytic = 1` and `DefaultStrategy(0)` during discrete sweeps.
5. **Documentation bugs in `nonstandard.md` & `makeRooMultiPdfWorkspace.C`**:
   - `nonstandard.md:551` passes `--setParameters myIndex=-1` (nonexistent parameter; `hgg_toy_datacard.txt:26` defines `pdf_index discrete`).
   - `nonstandard.md:516` says `pdf_index=1` selects the powerlaw, contradicting both the inline script (`0=exponential, 1=polynomial, 2=powerlaw`) and line 537 ("from choosing the polynomial").
   - `nonstandard.md:501` links to `interface/RooMultiPdf.h`, which no longer exists (`interface/RooMultiPdfCombine.h`, delegating to ROOT's `<RooMultiPdf.h>` for ROOT $\ge 6.37$).
   - `makeRooMultiPdfWorkspace.C:23-24` swaps index comments `1` and `2` vs. lines 42–44.
   - `RooMultiPdf` constructor leaves `fIndex` uninitialized before `_oldIndex = fIndex` (`src/CachingMultiPdf.cc:38`).

### 4.3 `RooSplineND`, `RooParametricHist` & `example_post.py` Traps
1. **Critical C++ heap-corruption bug in `RooSplineND` (`src/RooSplineND.cc:24,32,64`)**: `float *b_map = new float(ndim_);` allocates a **single** `float` instead of `new float[ndim_]`, causing out-of-bounds heap writes whenever $N \ge 2$!
2. **`RooSplineND` silent `float` vs `double` branch trap & hardcoded sentinel bounds**: `SetBranchAddress` binds `float*` (`src/RooSplineND.cc:24,36`); passing a `TTree` with `Double_t` (`/D`) branches silently corrupts coordinates/values. Coordinate min/max initialization uses hardcoded `(1e6, -1e6)` (`line 31`) instead of $\pm\infty$, and `w_rms` is accumulated without initializing to `0` (`line 221`).
3. **`RooSplineND` doc vs. code rescaling discrepancy & stale standalone script**: `nonstandard.md:605` writes $M^{1/N}$, whereas `src/RooSplineND.cc:233` squares `axis_pts_` to give $M^{2/N}$. Standalone `docs/part3/splinend.C` has invalid `f/Float_t` branch syntax, `yy=xmin` typo, and `spline.getVal()` compile error (fixed only in inline markdown).
4. **`RooParametricHist` floating-point bin-edge trap & markdown corruption**: Defining `TH1F(nbins, xmin, xmax)` instead of explicit edge array `double xbins[]` triggers ROOT bin-limit mismatch warnings (`nonstandard.md:764`). `nonstandard.md:1016-1018,1067-1068` has corrupted markdown escaping (`imax _`, `data*obs`, `bkg_CR*$SYSTEMATIC`). `RooParametricShapeBinPdf` hardcodes `Double_t xArray[2000]` (silent overflow above 1999 bins!).
5. **`example_post.py` bugs**: `findSmallestInterval` overwrites `val = integral` inside the inner loop even when `(i, j)` is wider than `bd`, returning the **wrong** coverage `trueCL`! It also prints `0.95 %` instead of `95 %` (`line 66`), has dead `obj = k.ReadObj` without `()` (`line 35`), and calls `mychain.get(i)` twice per loop (`lines 42-43`).

### 4.4 Unfolding (`constr`) & Simplified Likelihood Traps
1. **`regularisation.md:124` wrong formula index order**: `name constr @0-2*@2+@1 r_Bin0,r_Bin1,r_Bin2 0.03` actually computes `r_Bin0 + r_Bin1 - 2*r_Bin2` instead of `r_Bin0 - 2*r_Bin1 + r_Bin2`!
2. **Fragile `constr` auto-dependency regex parser (`python/ModelTools.py:607-615`)**: When the `{dependents}` argument is omitted, `ModelTools.py` splits the formula on `+ - * / ( )` and strips only `{"TMath", "Exp", "::", ""}` and floats. Scientific notation (`1e-3` splits into `1e` and `3`), commas, `@0`, or any math function other than `TMath::Exp` breaks workspace creation. Also forces `self.options.verbose = 10` around `doObj`.
3. **Broken unfolding tutorial scripts**: `data/tutorials/regularization/createWs.py:82` calls `TMath.Gaus(0.95, 0.02)` (deterministic PDF density $\approx 0.649$, not a random draw!) and sets `x[0, nbinsR+1]` while histograms span `[0, nbinsR]`; `makeModel.py:127` integrates `self.pdf_cont` instead of `self.bkg_cont` for background and imports `self.sigmaD` instead of `self.tau` (`line 251`).
4. **Catastrophic cancellation & centering mismatch in `FitDiagnostics` SL moments (`src/FitDiagnostics.cc:1076-1081`)**:
   - `overall_total_covar` is centered on the **MLE** $\hat{x}_i$, whereas `overall_total_M1/M2/M3` are centered on the **toy mean** $\bar{X}_i$ (contradicting `simplifiedlikelihood.md:28`'s blanket warning!).
   - `overall_total_M3` uses the numerically unstable one-pass identity $m_3 + 2m_1^3 - 3m_1 m_2$, which loses $\sim 3\log_{10}(\bar{X}/\sigma)$ digits of precision in high-yield bins!
5. **Broken `test/simplifiedLikelihoods/` pipeline in Combine v11.1.0**:
   - `makeLHInputs.py`: uses Python 2 `.iteritems()` (`lines 57,93,103,148` — crashes under Python 3!); calls `outFile.Close()` **inside** the `for whichFit` loop (`line 353` — crashes after the first fit!); in `makeAggregate()`, **never fills** `aggregateM1`, `aggregateM2`, `aggregateM3` (outputs all zeros!) and **omits bin-width un-normalization**; unconditionally executes `import aggregateCFG` at module import (`line 10`); and declares `--config` as `action="store_true"` (taking no filename), contradicting `simplifiedlikelihood.md:103` (`--config aggregateCFG.py`)!
   - `convertSLRootToPython.py:80`: unconditionally calls `getObject(options.thirdmoment)`, crashing with `AttributeError` whenever `-t` is omitted — even though `simplifiedlikelihood.md:127,227` omits `-t`!
   - Multiple CLI typos in `simplifiedlikelihood.md`: `-N Name` instead of `-n Name` (`line 41`), `test/simplifiedLikelihood` missing `s` (`line 9`), `-b ...:shapes_prefit/total_M2 d` (`line 127`), missing space `total_M1-d` (`line 227`).

### 4.5 Concrete Phase 2 Source-Code Verification Requests
1. **`test/diffNuisances.py` approximate impact & `python/calculate_pulls.py`**: Confirm exact line computing `approx impact` in `diffNuisances.py` (whether it literally computes `sigma_r * sigma_nu * rho` as documented in `nonstandard.md:84`) and verify whether `compatAsym` is tested anywhere in CI.
2. **`src/RooParametricHist.cc` & `src/RooParametricShapeBinPdf.cc`**: Verify exact morphing formula (`addMorphs`), negative-bin clamping/flooring, and analytical integral handling (especially under v10.5.1 codegen PR #1217 and `xArray[2000]` bounds check).
3. **Negative yields / negative PDFs / interference handling (`src/CachingNLL.cc`, `python/InterferenceModel.py`, `src/SimpleCacheSentry.cc`)**: `part3/nonstandard.md` does not cover signal–background interference or negative PDF/yield floors; audit exact `InterferenceModel` (v10.3.0 CI PR #1124) and `CachingNLL` negative-bin-expectation / `ADDNLL_PROHIBIT_NEGATIVE` / zero-yield behavior in source.
4. **High-dimensional scans, `--trackParameters` / `--trackFunctions`, and 2D upper limits (`src/MultiDimFit.cc`, `src/HybridNew.cc`)**: Not documented in `part3/nonstandard.md`; verify exact `MultiDimFit` tracking branch mechanics and `HybridNew` 2D limit/FC point-grid workflows in source/other docs.
5. **Channel masking on RooFit NLL backends (`combine_main` commit `cf375fc`)**: Verify how `mask_<ch>` interacts with `RooSimultaneous` under `cpu`/`codegen` backends vs. `CachingSimNLL`, and whether `MINIMIZER_multiMin_maskChannels` was updated on `main`.
6. **ROOT $\ge 6.37$ upstream `RooMultiPdf` (`ROOT`'s `RooMultiPdf.cxx`)**: Verify whether upstream ROOT fixed the `RooMultiPdf` constructor's inclusion of observables in `corr` and uninitialized `fIndex`, or kept exact Combine `v11.1.0` compatibility.
7. **`src/RobustHesse.cc`**: Verify the exact finite-difference step-size algorithm, eigenvalue/pivoting parameter-dropping criterion, and `RooFitResult` construction when `FitDiagnostics --robustHesse 1` runs.

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Think About These Workflows
CMS analysts treat `combine` as a **batch-driven statistical laboratory** split into three phases:
1. **Model compilation (`text2workspace.py`)**: bake physics models (`multiSignalModel`), channel masks (`--channel-masks`), constraint scalings (`--X-rescale-nuisance`), and custom RooFit objects (`RooMultiPdf`, `RooParametricHist`, `RooSplineND`) into an immutable `.root` workspace.
2. **Multi-step CLI orchestration (`combine` + `combineTool.py`)**: chain workspaces via `--saveWorkspace` / `--snapshotName MultiDimFit` or `--saveToys` / `--toysFile`, running dozens to thousands of independent jobs for impacts, uncertainty breakdowns, bias toys, unfolding scans, and LEE toys.
3. **Post-processing & plotting (`diffNuisances.py`, `plotImpacts.py`, `plot1DScan.py`, `makeLHInputs.py`, `SLtools`)**: parse output `TTree`s and `TH1`/`TH2` directories to produce approval-ready plots for CMS PAG pre-approval checks.

### 5.2 Severe Ergonomic Pain Points & Boilerplate
- **Multi-command choreography for single statistical questions**: Computing an uncertainty breakdown requires editing datacards for `group =`, building a workspace, running a post-fit snapshot fit, running $K+2$ separate `MultiDimFit --algo grid` scans (remembering `-m` so filenames match!), and manually passing color-coded colon-delimited strings to `plot1DScan.py`. Impacts require 4–5 separate commands and managing 60–500 intermediate ROOT files.
- **C++/PyROOT workspace construction boilerplate**: Building a simple 4-bin CR-to-SR transfer factor (`RooParametricHist`) or a 3-function discrete-profiling background (`RooMultiPdf`) requires 80–150 lines of brittle RooFit C++/PyROOT code (`RooArgList`, `RooAddition`, `RecycleConflictNodes()`, explicit `double xbins[]`, manual `param name 0 1` normalization discipline), where a single naming mismatch silently drops a normalization or constraint.
- **Hidden coupling of flags and expert `--X-rtd` incantations**: Analysts must memorize fragile flag recipes — e.g., `--cminDefaultMinimizerStrategy=0` for `RooMultiPdf` bias fits, `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --saveNLL` to plot envelopes, `--X-rtd MINIMIZER_freezeDisassociatedParams` before `MINIMIZER_multiMin_maskChannels` will even take effect, `--preFitValue 0` + a second 1-toy `--preFitValue 1` run for Type B Simplified Likelihoods, and `shapes * * FAKE` to unlock `--saveNormalizations` on counting cards.
- **Silent failures and stale official scripts**: Broken scripts shipped inside `test/simplifiedLikelihoods/` (Python 2 `.iteritems()`, closing `outFile` in a loop, all-zero aggregated moments), mathematically broken `--pullDef compatAsym`, silent `covQual < 3` disabling of `shapes_fit_s` uncertainties, and documentation typos (`shapes_fit_sb`, `myIndex=-1`, `@0-2*@2+@1`) force physicists to debug Combine's internals before trusting basic diagnostics.
- **No integrated unfolding diagnostics**: Unfolding requires manually encoding every row of the curvature matrix as verbose `constr` lines (up to 18-variable `shapeSig_...__norm` sums per row for TUnfold!), and Combine offers zero built-in L-curve, $\rho_{\text{avg}}$, or regularization-bias tooling.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Status legend relative to `combine-fit` `v0.3.2` (per `combine_fit_baseline.md`):  
- **Covered**: Native equivalent implemented and validated against Combine.  
- **Partial**: Core workflow exists, but specific Combine features, flags, or modes are missing.  
- **Missing**: Not implemented in `combine-fit` `v0.3.2`.  
- **Intentionally Divergent**: Deliberately differs from Combine (e.g., stricter validation, exact solver precision, or avoiding known Combine bugs).

| Feature / Method / Construct | Combine `v11.1.0` (+`main`) Behavior | `combine-fit` `v0.3.2` Status | Nuances & Notes |
|---|---|---|---|
| `FitDiagnostics` core (`fit_b`, `fit_s`, `tree_prefit/fit_b/fit_sb`, `shapes_*`, `total_covar`) | Runs b-only & s+b fits, saves `fitDiagnostics.root` with `TH1F`/`TGraphAsymmErrors`/`TH2F` shapes and `TTree`s; `main` excludes flat constraints from pre-fit fit and saves `nuisances_prefit_res`. | **Partial** | `combine-fit combine -M FitDiagnostics` writes ROOT `shapes_*` & `tree_*` and supports `--saveShapes`, `--saveWithUncertainties`, `--robustFit 1`, `--robustHesse 1`, `--numToysForShapes` (default 2000 vs. 200). Missing: RooFit `RooFitResult`/`RooArgSet` (`fit_b`, `fit_s`, `nuisances_prefit`, `norm_*`), `--plots`, `--savePredictionsPerToy`, `--saveOverallShapes`, `--skipSBFit`/`--customStartingPoint`. |
| Pre-/post-fit nuisance comparison & pulls (`diffNuisances.py`, `--pullDef`) | Text/HTML/LaTeX/TWiki tables, `relDiffAsymErrs`, `unconstPullAsym`, `diffPullAsym`, buggy `compatAsym`, linearized approx impact. | **Partial** | `combine-fit diagnostics` computes pulls, correlations, yields, and plots natively (without ROOT). Does not replicate Combine's `diffNuisances.py` `--pullDef` suite (and avoids `compatAsym` bugs). |
| Nuisance parameter impacts (`MultiDimFit --algo impact` + `combineTool.py -M Impacts`) | Multi-step CLI/batch workflow producing `impacts.json` + `plotImpacts.py` PDF; supports multi-POI via `--redefineSignalPOIs`. | **Covered** *(single POI)* / **Partial** *(multi-POI)* | `combine-fit impacts` natively computes 68% profile-likelihood intervals and refits `r` at both endpoints in one fast command, writing CombineHarvester-compatible `impacts.json` and `impacts.pdf`. Multi-POI (`-P` / `--redefineSignalPOIs`) and negative `r` are not yet supported. |
| Uncertainty breakdown by nuisance groups (sequential freezing + quadrature subtraction) | `group =` datacard lines + `--saveWorkspace`/`--snapshotName MultiDimFit` + repeated `--freezeNuisanceGroups` / `--freezeParameters allConstrainedNuisances` + `plot1DScan.py --breakdown`. | **Partial** | Datacard `group` (`=`, `+=`) is parsed, and `--freezeParameters` works on named parameters, but `--saveWorkspace`, `--snapshotName`, `--freezeNuisanceGroups`, `allConstrainedNuisances`, `rgx{...}`, and automated sequential breakdown scans are **Missing**. |
| Constraint scaling (`--X-rescale-nuisance`, `--X-nuisance-function`, `--X-nuisance-group-function`) | Rescales Gaussian widths/bounds by constants or RooFit factory expressions at `text2workspace.py` time. | **Missing** | No workspace compilation step or constraint-width rescaling flags in `combine-fit` `v0.3.2`. |
| Channel masking (`--channel-masks`, `mask_<ch>=1`) | Drops masked channels from NLL while preserving PDFs/nuisances for CR-only extrapolation, blinding, and Type A SL; extended to RooFit backends on `main`. | **Missing** | Not supported in `combine-fit` `v0.3.2`. |
| Post-fit snapshots & toy generation (`--saveWorkspace`, `--snapshotName`, `--saveToys`, `--toysFile`, `GenerateOnly`) | Saves post-fit states and toys (`RooDataSet` + snapshots) for bias studies, LEE, and sequential fits. | **Partial** | Supports `-t -1`, `--toysFrequentist`, `--bypassFrequentistFit`, and `-t N --toysFrequentist` inside `GoodnessOfFit --algo saturated`. Refuses `--saveToys`, `--toysFile`, `-t N` outside GoF, `GenerateOnly`, and `--saveWorkspace`/`--snapshotName`. |
| Discrete profiling / envelope method (`RooMultiPdf`, `discrete`, `cFactor`, `CascadeMinimizer` loop, `REMOVE_CONSTANT_ZERO_POINT`) | Profiles discrete `RooCategory` across candidate PDFs with $c_{\text{NLL}} N_p$ penalty (default `0.5`), iterative/3-mode discrete minimization, `MINIMIZER_freezeDisassociatedParams`, `MINIMIZER_multiMin_maskChannels`. | **Missing** | Explicitly listed as not yet implemented (`RooWorkspace` input & discrete profiling absent). |
| Parametric & unbinned models (`RooWorkspace` PDFs, `<proc>_norm`, `RooExponential`, `RooChebychev`, `RooBernsteinFast`, `RooDoubleCBFast`, `RooPower`) | Full unbinned & binned parametric extended likelihoods via `RooWorkspace`. | **Missing** | `combine-fit` `v0.3.2` only supports binned counting/histogram (`TH1`) datacards (`hep-root` reads `RooWorkspace` rates solely for `validate`, not fitting). |
| Multidimensional / 1D splines (`RooSplineND`, `RooSpline1D`) | Eigen Gaussian RBF interpolation from `TTree` (with `new float(ndim_)` heap bug!) and GSL 1D spline interpolation. | **Missing** | No spline/RBF parametric objects. |
| Parametric transfer-factor histograms (`RooParametricHist`, `RooParametricHist2D`, `RooParametricShapeBinPdf`) | Per-bin floating yields tied across SR/CR via arbitrary `RooFormulaVar` transfer factors + `RooDataHist` vertical morphing. | **Missing** | Single-bin `gmN` and `rateParam` formulas are **Covered**, but per-bin `RooParametricHist` / `RooParametricShapeBinPdf` workspace PDFs are **Missing**. |
| Multi-POI physics models (`-P multiSignalModel`, STXS/EFT, `InterferenceModel`) | Arbitrary yield-scaling Python physics models mapping processes to multiple POIs (including negative yields / interference). | **Missing** | Explicitly unsupported (`-P` physics models, multi-POI, negative `r`). |
| Unfolding & Tikhonov regularization (`multiSignalModel` + `constr` directive, SVD / TUnfold penalties) | Multi-POI truth-bin fitting + `constr` Gaussian penalty on `RooFormulaVar` ($\tau = 1/\delta^2$). | **Missing** | Neither multi-POI unfolding nor the `constr` directive is implemented (`constr` explicitly listed in baseline "Not yet"). |
| Simplified Likelihood extraction (SLv1 `--saveOverallShapes` `overall_total_covar` & SLv2 `overall_total_M1/M2/M3`, `makeLHInputs.py`, `SLtools`) | `FitDiagnostics --saveOverallShapes` writes cross-channel covariance and 1st/2nd/3rd moments (though `test/simplifiedLikelihoods/` scripts are broken in Python 3 / aggregation). | **Missing** | `--saveOverallShapes` is explicitly refused in `combine-fit` `v0.3.2`; per-channel `total_covar` is written, but cross-channel covariance, third moments (`M3`), SLv1/SLv2 evaluation, and HEPData export are absent. |
| Look-elsewhere effect (LEE) & Bayesian MCMC post-processing (`example_post.py`, `debugChains.py`, `leeFromUpcrossings.py`) | Toy-based 1D mass scans (`-D file:toys/toy_i`), Gross-Vitells upcrossing estimator, MCMC chain HPD intervals. | **Missing** | No `MarkovChainMC`, `GenerateOnly`, `-D` external dataset loading, or LEE tooling. |
| Parameter range / minimizer / numerical precision handling (`--robustFit 1`, `FitDiagnostics` Hessian, validation) | Loose default tolerance (`0.1`), `r` range auto-expansion quirks, Minos boundary failures, `compatAsym` bug, `RooSplineND` heap bug, silent `fit_b -> fit_s` `saveWithUncertainties_` mutation. | **Intentionally Divergent** | `combine-fit` fits to full precision (analytic gradient + L-BFGS-B + Newton + eigensystem diagnostics + multi-start `--starts N`), refuses malformed/ambiguous cards and silently broken CLI states, and cleanly flags Combine's edge-case pathologies. |
