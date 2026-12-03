# CMS Combine v11.1.0 Deep-Dive Study — Worker 2D: Likelihood-Based Unfolding & ABCD `RooParametricHist` Tutorials

- **Target Release:** CMS Combine `v11.1.0` (2026-09-28, CMSSW `16_0_0` / ROOT `6.36.07`) plus `v11.1.0 -> main` delta (through 2026-11-11)
- **Baseline Comparison:** `combine-fit` `v0.3.2`
- **Output Path:** `/Users/derekgrove/Code/combine-fit/research/combine/tutorials/04_unfolding_and_abcd_parametric_hist.md`

---

## 1. Scope & Source Coverage Table

Both assigned primary tutorial documents were read verbatim in full, alongside their directly linked Combine manual sections, bundled tutorial scripts/datacards, and underlying Combine `v11.1.0` / `main` C++ and Python implementations to verify exact mathematical behavior, silent failure modes, and `v10.3.1 -> v11.1.0 -> main` deltas.

| Category | Source File (relative to Combine study cache) | Lines Read | Coverage Confirmation |
|---|---|---|---|
| **Assigned Primary** | `combine_v11_1_0/docs/tutorial2023_unfolding/unfolding_exercise.md` | 1–254 (all) | Full verbatim read: 7-part VH($H \to b\bar{b}$) STXS likelihood-based unfolding tutorial (counting, migration matrix, shape+CR DNN model, batch scans, multi-POI impacts, unblinding, POI correlations). |
| **Assigned Primary** | `combine_v11_1_0/docs/abcd_rooparametrichist_tutorial/rooparametrichist_exercise.md` | 1–521 (all) | Full verbatim read: 5-part BSM $\Phi$ bin-by-bin ABCD tutorial (`produce_input_histograms_and_analyse.py`, `RooParametricHist` workspace construction, 4-region datacards, `FitDiagnostics`, `AsymptoticLimits`, CR signal contamination). |
| **Baseline Reference** | `combine_fit_baseline.md` | 1–617 (all) | Full verbatim read of `combine-fit` v0.3.2 features, CLI parity, likelihood/fit/diagnostics/impacts/limits implementation, and unsupported constructs. |
| **Linked Tutorial Companion** | `combine_v11_1_0/docs/part3/regularisation.md` | 1–154 (all) | Explicitly linked from `unfolding_exercise.md:L32`; full read of likelihood unfolding equations, bin-by-bin unfolding, `constr` SVD curvature and TUnfold bias-vector regularization. |
| **Linked Tutorial Companion** | `combine_v11_1_0/docs/part3/nonstandard.md` | 744–1125 | Explicitly linked from `rooparametrichist_exercise.md:L47`; full read of `RooParametricHist` `gammaN` for shapes (`examplews.C`), parametric transfer-factor systematics, `addMorphs` shape systematics, `flatParam` / `param` conventions. |
| **Tutorial Scripts (Unfolding)** | `combine_v11_1_0/data/tutorials/tutorial_unfolding_2023/scripts/{get_migration_matrix.py,plot1DScan.py,make_XSplot.py,plotCorrelations_pois.py,combine_scans.sh,plot.sh}` + `counting/combined_ratesOnly.txt`, `full_model_datacards/comb_full_model.txt` | All scripts full; datacard headers/directives inspected | Verified row-vs-column normalization bug in `get_migration_matrix.py`, JSON overwrite/`KeyError` bug in `plot1DScan.py`, error symmetrization in `make_XSplot.py`, and actual `THU_ggZH_*`/`rateParam`/`autoMCStats` directives. |
| **Tutorial Scripts (Regularization)** | `combine_v11_1_0/data/tutorials/regularization/{createWs.py,makeModel.py}` | 1–262, 1–443 (all) | Verified SVD and TUnfold `constr` datacard generation, bias injection, and `shapeSig_*__norm` wiring. |
| **Tutorial Scripts (ABCD)** | `combine_v11_1_0/data/tutorials/abcd_rooparametrichist_exercise/utils/{produce_input_histograms_and_analyse.py,create_workspace.py,create_datacards.py}` + `datacards/{sgn_CRs,no_sgn_CRs}/mPhi1500/combined_mPhi_1500_2018.txt` + `test/mlfitNormsToText.py`, `data/tutorials/longexercise/postFitPlot.py` | All full | Verified variable bin edges (`[200..14000]`), 99% (not 100%) CR signal depletion, `[0, 2*obs]` parameter bounds, PyROOT list retention, `rate 1` vs `-1`, and post-fit script behavior. |
| **Source & Delta Verification** | `combine_v11_1_0` & `combine_main`: `interface/RooParametricHist.h`, `interface/RooParametricHist2D.h`, `src/RooParametricHist.cxx`, `interface/CombineMathFuncs.h`, `src/CombineCodegenImpl.cxx`, `python/{PhysicsModel,DatacardParser,ModelTools,ShapeTools}.py`, `src/{FitDiagnostics,CMSHistErrorPropagator,CMSHistSum}.cc`, `docs/part2/bin-wise-stats.md`, `CombineHarvester/.../Impacts.py`, `data/ci/datacard_RooParametricHist.txt`, `releases_v8_to_v11.md`, `v11_to_main_docs.diff`, `main_recent_commits.txt`, `papers/combine_paper_2024_2404.06614.md` (excerpts) | Targeted full-function/section reads | Verified exact C++/Python mechanics, `v10.3.1 -> v11.1.0 -> main` changes (codegen AD, `CMSHistSumWrapper`, ROOT 6.36 `RooFit::Scaling(false)` bug fix), and hidden failure modes. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 Likelihood-Based Unfolding

#### Forward Response Model & Signal-Strength Parameterization
Let $\vec{x}_{\text{true}} \in \mathbb{R}^{N_g}$ denote the true generator-level (particle/fiducial/STXS) bin yields and $\vec{y}_{\text{obs}} \in \mathbb{R}^{N_r}$ denote the reconstructed detector-level bin counts (`docs/part3/regularisation.md:L10-L18`). Detector smearing, acceptance, and efficiency map truth bins linearly into reconstructed bins:

$$\vec{y}_{\text{exp}}(\vec{x}_{\text{true}}, \vec{\theta}) = \tilde{\mathbf{R}}(\vec{\theta}) \cdot \vec{x}_{\text{true}} + \vec{b}(\vec{\theta})$$

where $\tilde{R}_{ij}(\vec{\theta}) = P(\text{reco bin } i \mid \text{truth bin } j;\,\vec{\theta})$ encodes both migration probabilities and reconstruction efficiency $\epsilon_j = \sum_{i=1}^{N_r} \tilde{R}_{ij} \le 1$ (events falling outside all reconstructed categories are absorbed into $1 - \epsilon_j$).

In Combine, each truth bin $j \in \{1,\dots,N_g\}$ is parameterized relative to a nominal SM (or reference MC) prediction $x_j^{\text{SM}}$ via a multiplicative **signal strength** (POI) $\mu_j = x_j / x_j^{\text{SM}}$:

$$\vec{y}_{\text{exp}}(\vec{\mu}, \vec{\theta}) = \mathbf{R}(\vec{\theta}) \cdot \vec{\mu} + \vec{b}(\vec{\theta}), \qquad R_{ij}(\vec{\theta}) \equiv \tilde{R}_{ij}(\vec{\theta})\, x_j^{\text{SM}}$$

Crucially, **every column $j$ of the response matrix $\mathbf{R}$ is encoded in Combine as an independent signal process** in the datacard (with process ID $\le 0$), whose expected yield in detector-level bin $i$ (or bin $k$ of a shape template inside detector category $c$) is $R_{ck,j}(\vec{\theta})$. Out-of-acceptance truth bins (e.g., $p_T(Z) < 75\text{ GeV}$ in `unfolding_exercise.md:L57`) can either be included as additional fixed (`scale = 1`) or floating processes if they migrate into the reconstructed phase space, or omitted when negligible.

In the extended shape+CR formulation (`unfolding_exercise.md:L121-L152`), each detector-level bin $c$ is subdivided into $M_c$ discriminant bins (e.g. a VHbb DNN score), and additional background-enriched control regions $c \in \mathcal{C}_{\text{CR}}$ are fitted simultaneously with freely floating background scale factors (`rateParam` $\alpha_p \in [0, 5]$). The full binned profile likelihood is:

$$\mathcal{L}(\vec{\mu}, \vec{\alpha}, \vec{\theta}) = \prod_{c \in \mathcal{C}_{\text{SR}} \cup \mathcal{C}_{\text{CR}}} \prod_{k=1}^{M_c} \mathrm{Pois}\!\left(n_{ck} \,\middle|\, \sum_{j=1}^{N_g} \mu_j\, s_{ck,j}(\vec{\theta}) + \sum_{p \in \mathcal{B}} \alpha_p(\vec{\theta})\, b_{ck,p}(\vec{\theta}) + \beta_{ck}\, \sigma^{\text{MC}}_{ck}\right) \cdot \prod_{m} \pi_m(\tilde{\theta}_m \mid \theta_m)$$

where $\beta_{ck}$ are Barlow-Beeston-lite `autoMCStats` bin parameters (analytically profiled by default since v8.2.0 unless `--X-rtd MINIMIZER_no_analytic` is set) and $\pi_m$ are the nuisance constraint PDFs (`SimpleGaussianConstraint`, `Poisson`, etc.). Because multiple signal templates (e.g. `ZH_lep_PTV_75_150_hbb` and `ggZH_lep_PTV_75_150_hbb`) share one POI `r_zh_75_150`, Combine unfolds their combined fiducial/STXS cross section assuming their relative SM composition within that bin.

#### Migration Matrix vs. Purity Matrix Conventions
There are two distinct normalizations of the truth-to-reco count matrix $M_{ij} = R_{ij}(\vec{0})$ (with truth bin $j$ on the $x$-axis and reco bin $i$ on the $y$-axis):

1. **Migration / Response Matrix (column-normalized, conditioned on truth):**
   $$P(\text{reco } i \mid \text{gen } j, \text{ reconstructed}) = \frac{M_{ij}}{\sum_{i'=1}^{N_r} M_{i'j}}, \qquad \sum_{i=1}^{N_r} P(\text{reco } i \mid \text{gen } j) = 1$$
   (Or without conditioning on reconstruction, dividing by $x_j^{\text{SM}}$ gives $\tilde{R}_{ij}$ whose column sum equals the reconstruction efficiency $\epsilon_j$.) This is the convention **described in prose** in `unfolding_exercise.md:L90`.
2. **Purity / Composition Matrix (row-normalized, conditioned on reco):**
   $$P(\text{gen } j \mid \text{reco } i) = \frac{M_{ij}}{\sum_{j'=1}^{N_g} M_{ij'}}, \qquad \sum_{j=1}^{N_g} P(\text{gen } j \mid \text{reco } i) = 1$$
   This is what `scripts/get_migration_matrix.py:L34-L46` **actually computes** (see Section 4.1).

#### Theory Uncertainty Treatment When Unfolding to Cross Sections
When measuring an **unfolded cross section** $\sigma_j = \mu_j \sigma_j^{\text{SM}}$ rather than a signal strength relative to a theory prediction with uncertainty, nuisances that scale the inclusive truth-bin cross section $x_j^{\text{SM}}$ (renormalization/factorization scales, PDF+$\alpha_s$ normalization, STXS migration scale uncertainties `THU_ZH_inc`, `THU_ZH_mig*`, `THU_ggZH_inc`, `THU_ggZH_mig*`) **must be removed or frozen** (`unfolding_exercise.md:L138-L144, L219`). Mathematically:
- Keeping a rate uncertainty $\kappa_{j}$ on truth bin $j$ replaces $\mu_j s_{ck,j}$ with $\mu_j \kappa_j^{\theta} s_{ck,j}$, making $\mu_j$ and $\theta$ degenerate along $\mu_j \kappa_j^{\theta} = \text{const}$ (bounded only by the prior on $\theta$), which inflates the uncertainty on $\hat{\mu}_j$ by the theoretical cross-section uncertainty even though the experimental cross section $\sigma_j = \mu_j \sigma_j^{\text{SM}}$ should not depend on the uncertainty of the SM prediction.
- Only **acceptance/efficiency and within-bin shape** theory uncertainties (`THU_ZH_acc`, `THU_ggZH_acc`, normalized to preserve the inclusive truth-bin yield so they modify only $\tilde{R}_{ij}(\theta)$) remain profiled.

#### Multi-POI Profile Likelihood Scans, Uncertainty Breakdown, and Cross-Section Mapping
For each truth-bin POI $\mu_j$, the 1D profiled negative log-likelihood test statistic is:

$$q(\mu_j) = -2\Delta \ln \mathcal{L}(\mu_j) = -2 \ln \frac{\mathcal{L}\!\left(\mu_j,\, \hat{\hat{\vec{\mu}}}_{\setminus j}(\mu_j),\, \hat{\hat{\vec{\theta}}}(\mu_j)\right)}{\mathcal{L}\!\left(\hat{\vec{\mu}},\, \hat{\vec{\theta}}\right)}$$

Crucially, **all other truth-bin POIs $\vec{\mu}_{\setminus j}$ must be profiled (`--floatOtherPOIs=1`)**, otherwise fixing $\vec{\mu}_{\setminus j}$ artificially eliminates anti-correlations induced by off-diagonal migrations and underestimates the unfolded error bars. The asymptotic 68.3% and 95.4% CL intervals are read from $q(\mu_j) = 1$ and $q(\mu_j) = 4$ (cubic spline root-finding in `plot1DScan.py:L49, L72, L139`).

To decompose total uncertainty into systematic groups (e.g. stat vs. syst, or exp vs. theo vs. stat), sequential scans freeze nested subsets of nuisance groups and subtract errors in quadrature (`plot1DScan.py:L251-L282`):

$$\Delta^{\pm}_{\text{group } g} = \sqrt{\left(\Delta^{\pm}_{g-1}\right)^2 - \left(\Delta^{\pm}_{g}\right)^2}$$

where negative radicands (possible in non-quadratic likelihoods or with slight convergence noise) are clamped to `0.0` with a printed warning (`ERROR SUBTRACTION IS NEGATIVE`). Notice that **unfolding cross-section conversion** simply multiplies best-fit and interval bounds by the nominal SM fiducial/STXS cross section $\sigma_j^{\text{SM}}$ (`make_XSplot.py:L45-L47`):

$$\hat{\sigma}_j = \hat{\mu}_j \, \sigma_j^{\text{SM}}, \qquad \Delta\sigma_j^{\text{sym}} = \frac{\Delta\mu_j^{+} - \Delta\mu_j^{-}}{2}\,\sigma_j^{\text{SM}}$$

with $\Delta\mu_j^{-} < 0$, and the full unfolded cross-section covariance matrix is:

$$\left(\mathbf{\Sigma}_{\sigma}\right)_{jk} = \sigma_j^{\text{SM}}\,\sigma_k^{\text{SM}}\,\left(\mathbf{\Sigma}_{\mu}\right)_{jk} = \sigma_j^{\text{SM}}\,\sigma_k^{\text{SM}}\,\rho_{jk}\,\sigma_{\mu_j}\,\sigma_{\mu_k}$$

where $\rho_{jk}$ and $\mathbf{\Sigma}_{\mu}$ come from the Hessian inverse at the global minimum (`fitDiagnostics.*.root:fit_s` or `multidimfit*.root:fit_mdf` / `robustHesse*.root:h_correlation`), whereas the **folded** post-fit observable covariance matrix $\mathbf{\Sigma}_{y,\text{folded}}$ (`shapes_fit_s/<ch>/total_covar` and `overall_total_covar`) is evaluated by `FitDiagnostics` via Monte Carlo propagation of `numToysForShapes` (default `200`) multivariate normal draws from $\mathbf{\Sigma}_{\text{all}}$ (`FitDiagnostics.cc:L873-L997`).

#### Tikhonov Regularization (`constr` Directive)
When detector smearing is large (large condition number of $\mathbf{R}$, off-diagonal migrations approaching diagonal entries), unregularized MLE unfolding exhibits strong bin-to-bin negative correlations and amplified variance ("oscillations"). Combine implements **Tikhonov regularization** (`docs/part3/regularisation.md:L69-L154`, `combine_paper_2024_2404.06614.md:L1537-L1562`, `python/ModelTools.py:L587-L638`) by multiplying the likelihood by auxiliary Gaussian penalty terms:

$$\mathcal{L}_{\text{reg}}(\vec{\mu}, \vec{\theta}) = \mathcal{L}(\vec{\mu}, \vec{\theta}) \prod_{l=1}^{N_{\text{constr}}} \frac{1}{\sqrt{2\pi}\,\delta_l}\exp\!\left(-\frac{g_l(\vec{\mu}, \vec{\theta})^2}{2\delta_l^2}\right)$$

which adds a quadratic penalty term to $-2\ln\mathcal{L}$ (up to a constant when $\delta_l$ is constant):

$$-2\ln\mathcal{L}_{\text{reg}} = -2\ln\mathcal{L} + \sum_{l=1}^{N_{\text{constr}}} \frac{g_l(\vec{\mu}, \vec{\theta})^2}{\delta_l^2} = -2\ln\mathcal{L} + \tau \left\| \mathbf{L}\,\vec{v}(\vec{\mu}) \right\|_2^2, \qquad \tau \equiv \frac{1}{\delta^2} \iff \delta = \frac{1}{\sqrt{\tau}}$$

Two regularization operators are documented in `docs/part3/regularisation.md` and `data/tutorials/regularization/{createWs.py,makeModel.py}`:

1. **SVD-style signal-strength curvature penalty (`regularisation.md:L93-L135`):**
   Penalizes discrete derivatives directly on the signal strengths $\vec{\mu}$ (so flat shifts $\mu_j = c$ and linear tilts $\mu_j = a + bj$ incur zero curvature penalty; equivalent to pulling toward the MC shape up to an overall slope):
   $$P_{\text{SVD}}(\vec{\mu}) = \tau \left\|\mathbf{A}\vec{\mu}\right\|_2^2 = \frac{1}{\delta^2} \sum_{j=2}^{N_g-1} \left(\mu_{j-1} - 2\mu_j + \mu_{j+1}\right)^2$$
   with interior second-difference rows $(0,\dots,1,-2,1,\dots,0)$ (used in `createWs.py:L161-L168` and `makeModel.py:L334-L345`). Boundary first-difference rows $(1,-1,0,\dots)$ can optionally be added (shown in the matrix sketch in `regularisation.md:L103-L110`).
2. **TUnfold-style density/bias-vector curvature penalty (`regularisation.md:L144-L153`, `makeModel.py:L348-L382`):**
   Penalizes curvature of the *yield deviation* $\vec{x}_{\text{obs}} - \vec{x}_{\text{MC}} = \mathrm{diag}(\vec{x}_{\text{MC}})(\vec{\mu} - \vec{1})$:
   $$P_{\text{TUnfold}}(\vec{\mu}) = \frac{1}{\delta^2} \sum_{j=2}^{N_g-1} \left[(\mu_{j-1}-1)\Lambda_{j-1} - 2(\mu_j-1)\Lambda_j + (\mu_{j+1}-1)\Lambda_{j+1}\right]^2$$
   where $\Lambda_j = \sum_{i=1}^{N_r} \text{shapeSig\_GenBin}j\text{\_RecoBin}i\text{\_\_norm}$ is the total expected reconstructed MC yield originating from truth bin $j$ (requiring one datacard channel per reco bin so Combine exposes the per-cell `__norm` nodes!). Note that if bin widths $\Delta u_j$ vary, a physical curvature penalty requires dividing by bin widths (not shown in `makeModel.py`, which uses unit bin widths).

#### Regularization Strength Tuning ($\delta$ / $\tau$): L-Curve & Global Correlation Coefficient
**Important scope clarification:** Neither `unfolding_exercise.md` (which explicitly excludes regularization, `L32`) nor `docs/part3/regularisation.md` nor Combine's C++ core implements an automated regularization-strength tuner. Instead, Combine exposes `delta[0.03]` as a constant workspace parameter so physicists scan `--setParameters delta=...` externally and select $\delta$ following CMS Statistics Committee (`ScrecUnfolding`) and `TUnfold` (Schmitt, JINST 7 (2012) T10003) criteria:

1. **L-curve scan:** Plot $y(\tau) = \log\!\left(\left\|\mathbf{A}\hat{\vec{\mu}}(\tau)\right\|_2^2\right)$ against $x(\tau) = \log\!\left(-2\ln\mathcal{L}_{\text{data}}(\hat{\vec{\mu}}(\tau), \hat{\vec{\theta}}(\tau))\right)$ across a logarithmic grid of $\delta = 1/\sqrt{\tau}$ and choose the point of maximum curvature (the "corner" of the L), balancing bias ($x$) against oscillation norm ($y$).
2. **Minimum Mean Global Correlation Coefficient ($\bar{\rho}_{\text{global}}$):** From the $N_g \times N_g$ unfolded POI covariance matrix $\mathbf{V}(\delta) = \mathbf{\Sigma}_{\mu}(\delta)$ extracted via `FitDiagnostics` or `MultiDimFit --saveFitResult` / `--robustHesse 1`, the global correlation coefficient of truth bin $j$ (its maximum correlation with any linear combination of the other truth bins) is:
   $$\rho_{j,\text{global}}(\delta) = \sqrt{1 - \frac{1}{V_{jj}(\delta)\,\left[\mathbf{V}(\delta)^{-1}\right]_{jj}}}, \qquad \bar{\rho}_{\text{global}}(\delta) = \frac{1}{N_g}\sum_{j=1}^{N_g} \rho_{j,\text{global}}(\delta)$$
   Too little regularization ($\delta \to \infty$) yields strong negative nearest-neighbor correlations ($\rho_{j,\text{global}} \to 1$); too much regularization ($\delta \to 0$) yields strong positive correlations because neighboring bins are forced to move together ($\rho_{j,\text{global}} \to 1$). Minimizing $\bar{\rho}_{\text{global}}(\delta)$ (or the maximum $\max_j \rho_{j,\text{global}}(\delta)$) selects the optimal $\delta^*$.
3. **Bias & Coverage Validation (`regularisation.md:L89-L91`):** Because Tikhonov regularization strictly biases the MLE (shrinking curvature toward the prior/MC), CMS mandates toy-based bias and coverage checks—injecting alternative truth shapes (as illustrated trivially in `createWs.py:L109-L111` via a 2× bump in bin 2) and measuring pull means/widths and 68% CI coverage across toys at the chosen $\delta^*$.

#### Edge Cases & Boundaries in Unfolding
- **Negative POI bounds:** Unfolding workspaces explicitly allow negative signal strengths (`[1,-5,5]` in `unfolding_exercise.md:L94`, `[1,-1,20]` in `regularisation.md:L46`) so downward fluctuations and anti-correlated bin pulls do not clip at 0 and distort profile-likelihood intervals or Hessian covariance matrices.
- **Unregularized non-negativity vs. positivity:** If total expected yield in any reco bin goes $\le 0$ for negative $\mu_j$, Combine floors bin expectations (via `CropUnderflows` / `1e-9` floor or invalid-NLL penalty), creating sharp kinks or discontinuities in the 1D scan—precisely why `unfolding_exercise.md:L108` insists on plotting full 1D likelihood scans rather than trusting Hesse alone.
- **Asymptotic vs. Toy behavior:** `unfolding_exercise.md` relies entirely on asymptotic Wilks' theorem ($2\Delta\ln\mathcal{L} \sim \chi^2_1$) and Gaussian Hessian covariances (`--robustHesse 1`). For low-count tails (e.g., `vhbb_Zmm_gt400_13TeV` has only 12 observed events, `L68`), asymptotic intervals and Hessian correlations can deviate from frequentist Feldman-Cousins intervals (`HybridNew --LHCmode LHC-feldman-cousins`), though toys are not demonstrated in the unfolding tutorial.

---

### 2.2 Data-Driven ABCD & CR-to-SR Estimation with `RooParametricHist`

#### Statistical Model of Bin-by-Bin ABCD
Consider an observable $z$ partitioned into $N$ bins with edges $b_0 < b_1 < \dots < b_N$ and widths $w_i = b_i - b_{i-1}$ ($i = 1, \dots, N$), and four disjoint regions $R \in \{A, B, C, D\}$ defined by cuts on two discriminating variables $(x, y)$ that are assumed independent of each other and of $z$ for the background (`rooparametrichist_exercise.md:L17, L34`, `produce_input_histograms_and_analyse.py:L413-L416`):
- $A$ (Signal Region): $x \ge 0.5,\; y \ge 0.5$
- $B$ (CR): $x < 0.5,\; y \ge 0.5$
- $C$ (CR): $x > 0.5,\; y < 0.5$
- $D$ (CR): $x \le 0.5,\; y < 0.5$

For each bin $i \in \{1,\dots,N\}$, three unconstrained floating background yield parameters $\beta_i \equiv N_{B,i}$, $\gamma_i \equiv N_{C,i}$, $\delta_i \equiv N_{D,i}$ are introduced as `RooRealVar` objects. The signal-region background yield in bin $i$ is coupled deterministically via the per-bin transfer factor $\mathrm{TF}_i = \gamma_i / \delta_i$:

$$N_{A,i}^{\text{bkg}}(\beta_i, \gamma_i, \delta_i) = \beta_i \cdot \mathrm{TF}_i = \frac{\beta_i\,\gamma_i}{\delta_i}$$

The simultaneous 4-region extended binned Poisson likelihood (including signal contamination in CRs B, C, D, luminosity nuisance $\theta_{\text{lumi}}$ on signal, and a global 5% non-closure log-normal $\theta_{\text{nc}}$ on SR background) is:

$$\mathcal{L}(r, \vec{\beta}, \vec{\gamma}, \vec{\delta}, \vec{\theta}) = \prod_{i=1}^{N} \Bigg[ \mathrm{Pois}\!\left(n_{A,i} \,\middle|\, \kappa_{\text{nc}}^{\theta_{\text{nc}}}\,\frac{\beta_i \gamma_i}{\delta_i} + r\,\kappa_{\text{lumi}}^{\theta_{\text{lumi}}}\, s_{A,i}\right) \cdot \mathrm{Pois}\!\left(n_{B,i} \,\middle|\, \beta_i + r\,\kappa_{\text{lumi}}^{\theta_{\text{lumi}}}\, s_{B,i}\right) \cdot \mathrm{Pois}\!\left(n_{C,i} \,\middle|\, \gamma_i + r\,\kappa_{\text{lumi}}^{\theta_{\text{lumi}}}\, s_{C,i}\right) \cdot \mathrm{Pois}\!\left(n_{D,i} \,\middle|\, \delta_i + r\,\kappa_{\text{lumi}}^{\theta_{\text{lumi}}}\, s_{D,i}\right) \Bigg] \cdot \mathcal{N}(0 \mid \theta_{\text{lumi}}, 1)\,\mathcal{N}(0 \mid \theta_{\text{nc}}, 1)$$

where $\kappa_{\text{lumi}} = 1.016$ and $\kappa_{\text{nc}} = 1.05$. Because $r$ multiplies $s_{R,i}$ in **all four regions simultaneously**, the fit automatically corrects for signal contamination in CRs B, C, and D without iterative subtraction; conversely, if signal leaks significantly into B, C, or D, profiling $(\beta_i, \gamma_i, \delta_i)$ absorbs part of the signal and degrades the upper limit (demonstrated in `rooparametrichist_exercise.md:L515-L521`).

#### Generalized CR-to-SR Transfer (`docs/part3/nonstandard.md:L744-L1115`)
In the 2-region ("`gammaN` for shapes") formulation, the $N$ freely floating parameters live in the SR ($y_i = N_{\text{SR},i}$), and the CR bin yields are functions of $y_i$ and a parametric transfer factor $\mathrm{TF}_i(\vec{\theta})$:

$$N_{\text{CR},i}(y_i, \vec{\theta}) = y_i \cdot \mathrm{TF}_i(\vec{\theta}), \qquad \text{e.g., } \mathrm{TF}(\theta_{\text{eff}}, \theta_{\text{acc}}) = 2 \cdot (1.01)^{\theta_{\text{eff}}} \cdot (1.02)^{\theta_{\text{acc}}}$$

where $\theta_{\text{eff}}, \theta_{\text{acc}}$ are constrained via `param 0 1` lines in the datacard. More complex CMS analyses (such as `data/ci/datacard_RooParametricHist.txt`, the boosted $gg \to H(c\bar{c})$ analysis) couple pass and fail regions via 2D Bernstein/Chebyshev polynomial transfer factors in $(p_T, \rho)$ whose polynomial coefficients float freely alongside MC-derived decorrelated `param 0 1` transfer-factor nuisances.

#### Exact Mathematics of `RooParametricHist` (`src/RooParametricHist.cxx`, `interface/CombineMathFuncs.h`)
`RooParametricHist` inherits from `RooAbsPdf` (not `RooDataHist`) and represents a piecewise-constant probability density over fixed bin edges $\{b_0, \dots, b_N\}$ with bin widths $w_i = b_i - b_{i-1}$ (`RooParametricHist.cxx:L75-L82`):

1. **Without shape morphing (`_hasMorphs == false`):**
   - `evaluate()` (`CombineMathFuncs.h:L371`): for $x \in [b_i, b_{i+1})$ ($0$-indexed bin $i$),
     $$f(x;\,\vec{y}) = \frac{y_i}{w_i}, \qquad \text{and } 0 \text{ if } x < b_0 \text{ or } x \ge b_N$$
   - `analyticalIntegral(1, nullptr)` (`CombineMathFuncs.h:L397-L434`):
     $$I(\vec{y}) = \int_{b_0}^{b_N} f(x;\,\vec{y})\,dx = \sum_{i=0}^{N-1} w_i \cdot \frac{y_i}{w_i} = \sum_{i=0}^{N-1} y_i \equiv \texttt{quickSum()}$$
   - Combined with the mandatory companion `RooAddition` normalization object `<pdfName>_norm` $= \sum_{i=0}^{N-1} y_i$ and datacard `rate 1`, the expected count in bin $i$ inside a `RooAddPdf` is:
     $$\nu_i = \underbrace{1}_{\text{datacard rate}} \times \underbrace{\left(\sum_{k=0}^{N-1} y_k\right)}_{\texttt{<name>\_norm}} \times \underbrace{\int_{b_i}^{b_{i+1}} \frac{y_i / w_i}{\sum_{k=0}^{N-1} y_k}\,dx}_{y_i / \sum_k y_k} = y_i$$
   - Note that the factor $1/w_i$ cancels identically in the likelihood for any binning (uniform or non-uniform)—**provided** `createHistogram` / Asimov generation does not double-multiply by $w_i$ (see the critical ROOT 6.36 bug in Sections 3.5 & 4.2!).

2. **With vertical template morphing (`addMorphs`, `RooParametricHist.cxx:L137-L159`, `CombineMathFuncs.h:L325-L395`):**
   When `shape` systematics (alternative `RooDataHist` templates $h^{\text{Up}}_m, h^{\text{Down}}_m$) are attached to a `RooParametricHist`, `ShapeTools.py:L1038-L1043` calls `nominalPdf.addMorphs(shapeUp, shapeDown, var_m, qrange)`. At workspace-build time, `addMorphs` freezes the initial bin value $f_{i,0} = y_i(\text{init})$ and precomputes:
   $$d_{h,im} = h^{\text{Up}}_{im} - f_{i,0}, \quad d_{l,im} = h^{\text{Down}}_{im} - f_{i,0}, \quad D_{im} = d_{h,im} - d_{l,im}, \quad S_{im} = d_{h,im} + d_{l,im}$$
   At evaluation time (`parametricHistMorphScale`, `CombineMathFuncs.h:L325-L341`), each bin $i$ is scaled by:
   $$s_i(y_i, \vec{\theta}) = \prod_{m=1}^{M} \left[ 1 + \frac{1}{y_i} \cdot \frac{\theta_m}{2}\Big(D_{im} + \mathrm{smoothStep}(\theta_m;\, \sigma_s)\, S_{im}\Big) \right]$$
   where $\mathrm{smoothStep}(\theta;\,\sigma_s) = \frac{1}{8}\tilde{\theta}(3\tilde{\theta}^4 - 10\tilde{\theta}^2 + 15)$ for $|\theta| < \sigma_s$ ($\tilde{\theta} = \theta/\sigma_s$, default $\sigma_s = 1$) and $\mathrm{sgn}(\theta)$ for $|\theta| \ge \sigma_s$. Meanwhile `ShapeTools.py:L1125-L1190` (`getExtraNorm`) **also** computes overall integral ratios $\kappa^{\text{Up}}_m = (\sum_i h^{\text{Up}}_{im}) / \texttt{quickSum()}$ and $\kappa^{\text{Down}}_m = (\sum_i h^{\text{Down}}_{im}) / \texttt{quickSum()}$ and attaches an `AsymPow` multiplier to `<name>_norm` if either differs from 1 by $\ge 10^{-3}$.
   - **Mathematical consequence:** For $M=1$, $y_i \cdot s_i = y_i + \frac{\theta_1}{2}(D_{i1} + b S_{i1})$ is an **additive** shift frozen to $f_{i,0}$, NOT a relative shift scaling with the fitted $y_i$; and if $y_i \to 0$, $1/y_i$ produces `NaN`/`Inf`!

3. **Sub-bin range integral bug (`CombineMathFuncs.h:L450-L456`):**
   In `parametricHistIntegral`, when `rangeName != nullptr` and $[x_{\min}, x_{\max}]$ is strictly contained inside a single bin ($b_{i-1} < x_{\min}$ and $b_i > x_{\max}$), line 456 returns `sum / fullSum` (normalized probability), whereas all other branches (spanning multiple bins or touching a bin edge) return `sum` (unnormalized integral).

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Unfolding Workflow: Datacard Directives, `text2workspace.py`, and `combine` / `combineTool.py`

#### Step-by-Step Pipeline Summary (`unfolding_exercise.md` + `regularisation.md`)

| Stage | Exact Command / Directive | Purpose & Key Mechanics |
|---|---|---|
| 1. Check Migration | `python scripts/get_migration_matrix.py counting/combined_ratesOnly.txt` | Uses `CombineHarvester` (`cb.ParseDatacard`) to aggregate `ZH`+`ggZH` rates across `Zee`+`Zmm` channels into a 2D `TH2F` (note: row-normalized purity bug; see §4.1). |
| 2. Build Multi-POI Workspace (Counting) | `text2workspace.py -m 125 counting/combined_ratesOnly.txt -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel --PO verbose --PO 'map=.*/.*ZH_lep_PTV_75_150_hbb:r_zh_75_150[1,-5,5]' ... -o ws_counting.root` | Maps regex `bin/process` patterns to independent signal-strength POIs. Unmatched processes (backgrounds or unmapped signals) get fixed scale `1`. |
| 3. Build Optimized Workspace (Full Shape+CR) | `text2workspace.py -m 125 full_model_datacards/comb_full_model.txt -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel --PO verbose --PO 'map=...' ... --for-fits --no-wrappers --X-pack-asympows --optimize-simpdf-constraints=cms --use-histsum -o ws_full.root` | Adds 5 memory/speed optimization flags (`CMSHistSum`, `ProcessNormalization`, `RooSimultaneousOpt` constraints, no `model_b`, no `CMSHistFuncWrapper`). See flag table below! |
| 4. Initial Multi-POI Fit (Asimov) | `combineTool.py -M MultiDimFit --datacard ws_counting.root --setParameters r_zh_250_400=1,... --redefineSignalPOIs r_zh_75_150,... -t -1` | Performs global MLE on Asimov dataset generated at $\mu_j = 1$. |
| 5. 1D Profiled Scans (Single or Batch) | `combineTool.py -M MultiDimFit -d ws_full.root --setParameters ... --redefineSignalPOIs ... -t -1 --X-rtd FAST_VERTICAL_MORPH --algo=grid --points=50 --floatOtherPOIs=1 -n .scans_blinded --job-mode condor --task-name scans_zh --split-points 1 --generate P:n::r_zh_gt400,r_zh_gt400:...` | Profiles all other POIs (`--floatOtherPOIs=1`). `--generate P:n::val1,val2:...` fans out `-P <POI> -n <name>` across HTCondor (or `--job-mode slurm`), splitting each point into its own job (`--split-points 1`). |
| 6. Merge & Plot 1D Scans | `hadd -k -f scan_${p}_blinded.root higgsCombine.scans_blinded.${p}.POINTS.*.MultiDimFit.mH120.root`<br>`python scripts/plot1DScan.py scan_r_zh_75_150_blinded.root -o ... --POI r_zh_75_150 --json summary_zh_stxs_blinded.json` | Reads `limit` tree (`quantileExpected > -1.5`), plots $2\Delta\text{NLL}$ vs POI, fits `TSpline3`, extracts $1\sigma$/$2\sigma$ crossings, writes JSON (see §4.1 bug!). |
| 7. Multi-POI Impacts | `combineTool.py -M Impacts -d ws_full.root -m 125 --robustFit 1 --doInitialFit --redefineSignalPOIs ... --X-rtd FAST_VERTICAL_MORPH`<br>`combineTool.py -M Impacts ... --doFits --job-mode condor ...`<br>`combineTool.py -M Impacts ... --output impacts.json`<br>`plotImpacts.py -i impacts.json -o impacts_r_zh_75_150 --POI r_zh_75_150` | Runs `--algo singles` for initial POI crossings, then `--algo impact -P <nuis> --floatOtherPOIs 1 --saveInactivePOI 1` for every free non-POI `RooRealVar` in `ModelConfig`. |
| 8. Unfolded Cross-Section Extraction | Re-run Step 5 without `-t -1`, adding `--freezeNuisanceGroups <group_name>` (for `THU_ZH_inc`, `THU_ZH_mig*`, etc.), then `python scripts/make_XSplot.py summary_zh_stxs.json` | Multiplies best-fit $\hat{\mu}_j$ and symmetrized errors by `sm_xs.root:hist_ZH` ($\sigma \times \mathrm{BR}$ [fb]). |
| 9. Unfolded POI Correlations | `combineTool.py -M FitDiagnostics --datacard ws_full.root --setParameters ... --redefineSignalPOIs ... --robustHesse 1 -n .full_model --X-rtd FAST_VERTICAL_MORPH`<br>`python scripts/plotCorrelations_pois.py -i fitDiagnostics.full_model.root:fit_s -p r_zh_75_150,...` | Extracts $5 \times 5$ POI submatrix via `rfr.correlation(param1, param2)` from `fit_s` (`RooFitResult`) into `correlationMatrix.root` (`TH2F`) and plots `COLZTEXT`. |

#### `multiSignalModel` Physics Options (`python/PhysicsModel.py:L112-L190, L274-L275`)
`MultiSignalModel` inherits from `(MultiSignalModelBase, HiggsMassRangeModel)`:
- `--PO verbose`: prints regex mappings and created POIs/factories (sorted first in `processPhysicsOptions`).
- `--PO 'map=<bin_re>/<proc_re>:<poi>[init,min,max]'`: matches Python `re.match(pattern, f"{bin}/{process}")` (anchored at start, NOT end). Multiple comma-separated patterns can precede `:`. **Last matching `--PO` wins** (no `break` in `L177-L180`).
- `--PO 'map=<pattern>:0'` or `--PO 'map=<pattern>:1'`: disables or fixes yield scale to 0 or 1 (does not create a POI).
- `--PO 'map=<pattern>:<name>=<RooFitFactoryExpr>'`: creates arbitrary scaling expression (`;` is translated to `:` inside factory string, `L143`).
- `--PO 'turnoff=p1,p2'`: shorthand rewritten to `map=.*/(p1|p2):0`.
- `--PO 'higgsMassRange=lo,hi'`: floats `MH` and appends `MH` to the POI list; otherwise `MH` is fixed to `-m` (`options.mass`, default `120`).
- Unmatched `(bin, process)` pairs receive scale `1` (`L183-L187`), including unmatched signal processes!

#### Workspace Optimization Flags Used in Unfolding (`DatacardParser.py:L115-L157`, `ShapeTools.py`)

| Flag (`text2workspace.py`) | Default | Internal Mechanism | Caveats / Trade-offs |
|---|---|---|---|
| `--for-fits` (alias `--no-b-only`) | `False` | Skips building `model_b` (`pdf_bin*_bonly`) and `prop_bin*_bonly`. | Saves ~50% build time/memory; breaks methods explicitly requiring `model_b` (notably `FitDiagnostics --makePlots`, `L328`, which dereferences `mc_b->GetPdf()`, though `FitDiagnostics` itself uses `mc_s` with `r=0` for `fit_b`!). |
| `--no-wrappers` | `False` | Skips creating `CMSHistFuncWrapper` (or `CMSHistSumWrapper` in `main`) per process for `autoMCStats` channels (`ShapeTools.py:L349`). | Faster workspace build & smaller file, **but breaks per-process `--saveShapes` / `--saveNormalizations` in `FitDiagnostics`** because `wrapperList()` is empty! |
| `--X-pack-asympows` | `False` | Packs all `AsymPow` shape-normalization terms + `lnN`s into a single `ProcessNormalization` object (`ShapeTools.py:L138-L158`). | Reduces RooFit node count dramatically; raises `RuntimeError` if `coeff` is not `ProcessNormalization` or `RooRealVar`. |
| `--optimize-simpdf-constraints=cms` | `'none'` | Attaches all nuisance + `autoMCStats` constraint PDFs to `RooSimultaneousOpt::addExtraConstraints` instead of multiplying them onto every channel (`ShapeTools.py:L306-L309, L375-L376`). | Incompatible with `--no-optimize-pdfs`; required for optimal NLL speed in multi-channel models. |
| `--use-histsum` | `False` | Uses `CMSHistSum` instead of `CMSHistErrorPropagator` (`ShapeTools.py:L192-L201`, sets `CachingPdf_NoClone=True`). | Significantly lowers RAM for many-process/many-morph models; rejects horizontal morphing / on-the-fly rebinning (`CMSHistSum.cc:L62-L64`). **In `v11.1.0`, `FitDiagnostics::getShapesAndNorms` did NOT recognize `CMSHistSum`** (fixed in `main` Oct 2026!). |
| `--X-rtd FAST_VERTICAL_MORPH` (`combine` runtime) | `0` (off) | Calls `CMSHistFunc::EnableFastVertical()` and `CMSHistSum::EnableFastVertical()` (`Combine.cc:L899-L901`), enabling incremental/cached vertical morphing updates (`fast_mode_`). | Still labeled `[EXPERIMENTAL]` in release notes; only affects `autoMCStats` channels (`CMSHistFunc`/`CMSHistSum`), has no effect on `FastVerticalInterpHistPdf2` or `RooParametricHist`. |

#### `constr` Directive Syntax & Workspace Wiring (`DatacardParser.py:L515-L519`, `ModelTools.py:L587-L638, L817-L838`)
All four syntaxes are parsed into `args = f[2:]`:

```text
<name> constr <formula> <delta_or_var>                       # 2 args: auto-parsed dependents (NO @0/@1!)
<name> constr <formula> <dep1,dep2,...> <delta_or_var>       # 3 args: explicit comma-separated dependents
<name> constr <formula> {<dep1,dep2,...>} <delta_or_var>     # 3 args: explicit brace-wrapped dependents
```

- **Workspace objects created by `ModelTools.py:L595-L638`:**
  1. Constant target value `<name>_In[0.]` — **NOT added to `globalObservables`** (`ModelTools.py:L587-L638` never appends to `self.globalobs`!), so toys/Asimov generation NEVER randomizes `<name>_In` (regularization remains centered at 0 across toys!).
  2. `RooFormulaVar::<name>_Func("<formula>", {<dependents>})`.
  3. Width parameter: if `float(args[-1])` succeeds, creates constant `<name>_S[<val>]`; otherwise passes `args[-1]` directly to RooFit factory (e.g. `delta[0.03]` creates a shared constant `RooRealVar` named `delta` across all `constr` lines, adjustable at runtime with `--setParameters delta=...`).
  4. Constraint PDF `<name>_Pdf` via `doObj(..., "Gaussian", ..., True)` (`SimpleGaussianConstraint` by default, or `RooGaussian` under `--no-optimize-pdfs`), added to `nuisancePdf` (`L821-L824`), while **`<name>` is explicitly excluded from the `nuisances` `RooArgSet` when `options.bin` is true (`L819-L820`)** — note that the `else` branch (`--no-bin`, `L836`) forgets the `if p != "constr"` guard!

---

### 3.2 `RooParametricHist` ABCD & Transfer-Factor Mechanics

#### Workspace Construction & Datacard Contract (`rooparametrichist_exercise.md`, `create_workspace.py`, `create_datacards.py`, `docs/part3/nonstandard.md`)

1. **Observable & Data/Signal Templates:**
   - Define `RooRealVar("z", "z", 200, 14000, "GeV")` matching the input `TH1F` bin edges `[200, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 6000, 14000]` (12 variable-width bins).
   - Convert observed data and signal `TH1F`s into `RooDataHist`s (`weight=1.0`) and import into `RooWorkspace("wspace", "wspace")` saved in `param_ws.root`.
2. **Control-Region `RooParametricHist` Objects (B, C, D):**
   - For each region $R \in \{B, C, D\}$ and each bin $i \in \{1,\dots,12\}$, create a floating `RooRealVar`:
     ```python
     bin_R_i = RooRealVar(f"Bkg_{R}_region_bin_{i}", ..., obs_R_i, 0.0, 2.0 * obs_R_i)
     ```
   - Retain all Python references in a parallel Python list (`process_R_region_bins_list`) AND add them to a `RooArgList` (`process_R_region_bins`).
   - Instantiate `RooParametricHist("bkg_R", ..., variable_z, process_R_region_bins, histR_pr)` (5th argument `TH1` is used **only** to copy bin edges/widths; its bin contents are ignored!) and `RooAddition("bkg_R_norm", ..., process_R_region_bins)`.
   - Import both into `ws`: `getattr(ws, "import")(param_hist, RooFit.Rename("bkg_R"))` and `getattr(ws, "import")(param_norm, RooFit.Rename("bkg_R_norm"), RooFit.RecycleConflictNodes())`.
3. **Signal-Region `RooParametricHist` (Region A):**
   - Retrieve workspace-owned variables via `ws.obj("Bkg_{B,C,D}_region_bin_" + str(i))`.
   - For each bin $i$, construct `TF_i = RooFormulaVar(f"TF{i}", ..., "(@0/@1)", RooArgList(ws.obj(C_i), ws.obj(D_i)))` and `bin_AB_i = RooFormulaVar(f"Bkg_AB_region_bin_{i}", ..., "@0*@1", RooArgList(TF_i, ws.obj(B_i)))`.
   - Build `RooParametricHist("bkg_A", ..., variable_z, process_AB_region_bins, histB_pr)` and `RooAddition("bkg_A_norm", ..., process_AB_region_bins)`, and import both into `ws`.
4. **Datacard Lines & `rate` Convention (`ShapeTools.py:L476-L553, L754-L785, L1125-L1130`):**
   ```text
   shapes data_obs  A  param_ws.root wspace:data_obs_A
   shapes Bkg       A  param_ws.root wspace:bkg_A
   shapes mPhi_1500 A  param_ws.root wspace:mPhi_1500_A
   ...
   bin          A           A
   process      Bkg         mPhi_1500
   process      1           0
   rate         1           -1
   lumi   lnN   -           1.016
   BkgRate lnN  1.05        -
   ```
   - `observation -1` and `mPhi_1500 rate -1`: `ShapeTools.py:L510-L550` auto-populates yields from `RooDataHist::sumEntries()`.
   - `Bkg rate 1`: `RooParametricHist` inherits from `RooAbsPdf`, so `ShapeTools.py:L530-L531` leaves `norm = 0` (`hasNorm = False` in `main`); it NEVER overwrites `rate -1`! Instead, `ShapeTools.py:L754-L782` automatically looks up `<oname>_norm` in the workspace (`bkg_A_norm`), renames it to `shapeBkg_Bkg_ch4__norm`, and multiplies it into `n_exp_final_bin<ch>_proc_Bkg = rate * <lnNs> * shapeBkg_Bkg_<ch>__norm`. Thus `rate` **must be `1`** (any other positive number multiplies the `RooAddition` yield by that factor; `-1` produces a negative expected rate!).
   - Combining cards via `combineCards.py mPhi_1500_*2018*.txt > combined_mPhi_1500_2018.txt` assigns generic channel names `ch1`–`ch4` (`B`, `C`, `D`, `A`) unless explicit `A=cardA.txt B=cardB.txt ...` labels are passed.
5. **Running Diagnostics & Limits:**
   - `combine -M FitDiagnostics combined_mPhi_1500_2018.txt -m 1500 --saveShapes --saveWithUncertainties --saveNormalizations` -> `fitDiagnosticsTest.root` (`norm_prefit`, `norm_fit_b`, `norm_fit_s`, `shapes_prefit/ch4/...`, `shapes_fit_b/ch4/...`, `shapes_fit_s/ch4/...`, `fit_b`, `fit_s`).
   - `python3 $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/test/mlfitNormsToText.py fitDiagnosticsTest.root` (add `-u` for uncertainties) prints pre-fit / S+B / B-only total yields per channel and process.
   - `python3 $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/data/tutorials/longexercise/postFitPlot.py --input_file fitDiagnosticsTest.root --shape_type shapes_fit_s --region ch4` overlays `total_background`, uncertainty band (`E2SAME`), `total_signal`, and `data` (`TGraphAsymmErrors`).
   - `combine -M AsymptoticLimits combined_mPhi_1500_2018.txt -m 1500` computes observed and expected $\text{CL}_s$ limits.

#### How `RooParametricHist` Differs from Per-Bin `rateParam` (and `gmN` / `lnU`)

| Dimension | `RooParametricHist` (with `RooFormulaVar` TFs) | Per-Bin `rateParam` (1-bin counting card per bin, e.g. CAT-23-001 Datacard 4) | Single-Channel `rateParam` / `lnU` | `gmN` |
|---|---|---|---|---|
| **Channel granularity** | 1 channel per region (4 channels total for ABCD regardless of $N_{\text{bins}}$). | $4 \times N_{\text{bins}}$ separate 1-bin counting channels (or 1-bin `TH1` channels). | 1 channel per region, **1 single global scale factor** across all bins (shape fixed!). | Single bin/process rate multiplier; no multi-bin shape support (`nonstandard.md:L746`). |
| **Workspace boilerplate** | Heavy PyROOT/C++ script required (`RooWorkspace`, `RooDataHist`, `RooRealVar`, `RooFormulaVar`, `RooParametricHist`, `RooAddition`, `RecycleConflictNodes`). | **Zero** custom workspace code — pure text datacard (`alpha_i rateParam A_i bkg (@0*@1/@2) beta_i,gamma_i,delta_i`). | Zero custom workspace code. | Zero custom workspace code. |
| **CR signal contamination** | Handled naturally and simultaneously in all regions. | Handled naturally and simultaneously in all regions. | Handled, but rigid shape. | Cannot model CR signal contamination simultaneously. |
| **Compatibility with `autoMCStats`** | **FORBIDDEN** (hard crash / segfault at channel level; see §3.3 & §4.2). | **Fully compatible** (with 1-bin `TH1`s, or per-bin `gmN`/Gaussian nuisances on MC processes). | Fully compatible (`TH1`). | Compatible on counting cards; superseded by `autoMCStats` for shapes. |
| **2D parametric histograms** | Supported via `RooParametricHist2D` (`interface/RooParametricHist2D.h`, no morphing/codegen). | Requires $4 N_x N_y$ channels. | N/A (global rate only). | N/A. |
| **Transfer-factor systematics** | Arbitrary `RooFormulaVar` (`param 0 1`) or `RooDataHist` morphs (`addMorphs`, buggy; §4.2) or datacard `lnN`. | Arbitrary `TFormula` in `rateParam` referencing `param 0 1` or `extArg` or `lnN` per bin-channel. | `lnN` or `rateParam` formula. | Fixed extrapolation $\alpha$; only external `lnN` on $\alpha$. |
| **Parameter exposure in `ModelConfig` / `FitDiagnostics`** | Hidden from `nuisances` & `tree_fit_*` unless `flatParam` + `--flatParamPrior` (only in `fit_s->floatParsFinal()`). | Same (`rateParam` is unconstrained, not in `nuisances`), **except** `combine-fit` natively reads `rateParam` formulas! | Same. | Included in `nuisances` & `globalObservables`. |
| **RooFit Codegen / AD (v10.5.1+)** | Supported since v10.5.1 (PR #1217, `CombineCodegenImpl.cxx:L246-L315`). | Fully supported (standard `RooProduct`/`RooFormulaVar`). | Fully supported. | Fully supported. |

---

### 3.3 Interactions of `RooParametricHist` with `autoMCStats` and `FitDiagnostics`

1. **`autoMCStats` incompatibility (`ShapeTools.py:L191-L215`, `CMSHistErrorPropagator.cc:L64-L69`, `CMSHistSum.cc:L58-L64`):**
   - `docs/part2/bin-wise-stats.md:L4` explicitly notes `autoMCStats` only supports `TH1` inputs (`RooDataHist` and `RooAbsPdf` are unsupported).
   - At the code level, if a channel with `autoMCStats` contains a `RooParametricHist`:
     - If `RooParametricHist` is the first process (`pdfs.at(0)`), `ShapeTools.py:L197, L207` immediately throws Python `AttributeError: 'RooParametricHist' object has no attribute 'getXVar'`.
     - If a `TH1` process comes first and `RooParametricHist` comes later in the same channel, `CMSHistErrorPropagator::initialize()` (`L65-L67`) and `CMSHistSum::CMSHistSum()` (`L59-L62`) perform an **unchecked** `dynamic_cast<CMSHistFunc const*>(funcs.at(i))` and immediately dereference `->getSentryArgs()` or `->hmorphs_`, causing a **null-pointer segmentation fault**.
   - **Operational consequence:** In any channel containing a `RooParametricHist` (such as `data/ci/datacard_RooParametricHist.txt`, which has 18 processes per channel and zero `autoMCStats` lines), you **cannot** use `autoMCStats` for the signal or minor MC backgrounds in that channel; you must either add manual bin-by-bin `shape` nuisances or switch to 1-bin-per-channel `rateParam`.

2. **`FitDiagnostics` behavior (`src/FitDiagnostics.cc:L670-L1010`):**
   - **Pre-fit vs. post-fit uncertainties:** `Bkg_{B,C,D}_region_bin_i` have no constraint PDF, so `shapes_prefit` (`PriorSampler`) does **not** sample them: pre-fit uncertainties on `Bkg` in CRs B/C/D are `0` and in SR A reflect only the 5% `BkgRate` `lnN`. Post-fit (`shapes_fit_b` and `shapes_fit_s`) uses `CovarianceReSampler(res_b / res_s)`, which **does** draw all floating `RooRealVar` bin parameters with their full fitted covariance matrix (`numToysForShapes`, default `200`) and evaluates `RooParametricHist` + `bkg_*_norm` on every toy, correctly propagating correlated CR Poisson + non-closure uncertainties into SR A's `total_background` errors and `total_covar`.
   - **Trees vs. `RooFitResult`:** Because unconstrained `RooParametricHist` bin yields are not in `mc_s->GetNuisanceParameters()`, they are omitted from `tree_prefit`, `tree_fit_b`, `tree_fit_s`, and `nuisances_prefit`, appearing only in `fit_b` and `fit_s` (`RooFitResult::floatParsFinal()`).
   - **Density scaling & `width` histogram (`FitDiagnostics.cc:L693-L768`):** `FitDiagnostics --saveShapes` stores `data` as event density (`utils::makeDataGraph(dH, /*asDensity*/ true)`) and scales each process `TH1` by `vals[i] / hist->Integral("width")` (saving bin widths in `shapes_*/<ch>/width`). On variable-width histograms (like the ABCD tutorial's `[200..14000]` binning), this makes all saved shapes **events per unit observable** (events/GeV)—and in `v11.1.0` with ROOT 6.36, triggered a severe double-width distortion bug (see §3.4 & §4.2)!

---

### 3.4 Evolution Across `v10.3.1 -> v11.1.0 -> main`

| Version / Commit | Date | Area | Exact Change & Impact on Unfolding / `RooParametricHist` |
|---|---|---|---|
| **v9.x / v10.0** (PR #862, #1002, #1022) | 2023–2024 | Tutorials & Core | Added `tutorial_unfolding_2023` (PR #862) and `abcd_rooparametrichist_exercise` (PR #1002); declared `SimpleGaussianConstraint` self-normalized (PR #1022). |
| **v10.4.1** (PR #1137, #1188, #1192) | 2025-12-05 | AutoMCStats & Morphing | Analytic Barlow-Beeston moved before likelihood evaluation; non-uniform binning added to `FastVerticalInterpHistPdf2` codegen; `ShapeBuilder` caching fix. |
| **v10.4.2** (PR #1194, #1195) | 2025-12-19 | `CMSHistFuncWrapper` & `FitDiagnostics` | Immediate `safe_import` of `CMSHistFuncWrapper`; fixed `combineCreateNLL` args in `FitDiagnostics`. |
| **v10.5.1** (PR #1217, #1224, #1209) | 2026-03-04 | `RooParametricHist` Codegen | **PR #1217 added RooFit Codegen / AD support for `RooParametricHist`** (`CombineCodegenImpl.cxx:L246-L315`, `CombineMathFuncs.h:L309-L468`) for ROOT 6.36+ (`--evalBackend codegen`). PR #1224 fixed `RooListProxy` computation-graph tracking. PR #1209 throws runtime error when CLI `--setParameters` conflicts with a range. |
| **v10.6.0–v10.6.1** (PR #1238, #1240, #1242, #1243) | 2026-04 to 07 | Core & `combineTool.py` | Drop zero-effect systematics; `ShapeTools` rebinned-histogram memory-leak fix; `__main__` guard in `combineTool.py` for macOS; replaced deprecated `RooRealVar::removeRange()`. |
| **v11.0.0–v11.1.0** (PR #1262, #1269) | 2026-07 to 09 | CMSSW 16 / ROOT 6.36 | Targets CMSSW `16_0_0` / ROOT `6.36.07` (where ROOT's `createHistogram` default `Scaling(true)` changed behavior for extended PDFs on non-uniform grids!). |
| **`main` post-v11.1.0** (`290c340`) | 2026-10-12 | `ModelTools.py` | Removed spurious `len(X) > 1000` factory warning (previously spammed for large TUnfold `constr` expressions). |
| **`main` post-v11.1.0** (`fd678b2`) | 2026-10 (dated 02-19) | `RooParametricHist` CI | Migrated `datacard_RooParametricHist.txt` (`ggH(cc)`) test to CTest. |
| **`main` post-v11.1.0** (`944bb51`, `34823b7`, `86f0af2`, `8a183a8`, `fc0b9f9`) | 2026-10-13 to 11-11 | `CMSHistSum` + `FitDiagnostics` | **Added `CMSHistSumWrapper` and wired `CMSHistSum` into `FitDiagnostics.cc` and `ShapeTools.py`** (`FitDiagnostics.cc:L680-L686` in `main`), fixing `v11.1.0`'s inability to extract per-process shapes/norms from `--use-histsum` workspaces; fixed `CMSHistSum` Poisson bin shifts and analytic observable integral. |
| **`main` post-v11.1.0** (`1b40285`, `6983f28`) | 2026-10-14 to 16 | `FitDiagnostics` Pre-fit | Fixed pre-fit nuisance fit (`nuisances_prefit_res`) when models contain flat constraints (`lnU`/`shapeU`/`unif`) by excluding `RooUniform` terms and holding unconstrained nuisances constant during the pre-fit constraint-only fit (preventing zero pre-fit errors). |
| **`main` post-v11.1.0** (`ea37fee`, `38a1e40`) | 2026-11-06 | **CRITICAL: Variable-width `RooParametricHist`/`RooHistPdf`** | Passed explicit `RooFit::Scaling(false)` to `createHistogram` across `FitDiagnostics.cc`, `ToyMCSamplerOpt.cc`, and `VerticalInterpHistPdf.cc` — **fixing a silent double-bin-width distortion in `v11.1.0` (ROOT 6.36) affecting Asimov generation (`AsymptoticLimits`!) and `FitDiagnostics --saveShapes` on every non-uniform-binned `RooParametricHist`/`RooHistPdf` workspace** (including the ABCD tutorial!). |
| **`main` post-v11.1.0** (`585471a`, `9a9fdf2`, `c4dd2dc`, `27dfdc1`) | 2026-10-12 to 14 | Parameter collection & FitResult | Replaced `getParametersHook()` with `utils::getAllParameters()`; saved `RooFitResult` with exact minimizer parameter list; shared regex/parameter-list parser across Combine/utils. |
| **`main` post-v11.1.0** (`2105aa3`) | 2026-09-29 | STXS->EFT docs | Added `docs/part2/hstxsmodels.md` (`STXStoEFTModel` / `STXStoSMEFT`), the downstream physics-interpretation step of STXS unfolding. |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 Unfolding & Regularization Gotchas

1. **Tutorial Script Bug — `get_migration_matrix.py` Plots Purity (Row-Normalized), Contradicting the Prose (Column-Normalized):**
   `unfolding_exercise.md:L90` explicitly states: *"The entries are normalized such that the sum of all contributions for a given generator-level bin sum up to 1."* Yet `scripts/get_migration_matrix.py:L34-L46` loops `for i, b in enumerate(bins):` (detector-level $y$-axis), sums `total_signal` across all generator-level bins `j` ($x$-axis), and divides each bin in row `i` by `total_signal`. Thus **rows sum to 1** ($P(\text{gen}\mid\text{reco})$, purity), not columns ($P(\text{reco}\mid\text{gen})$, response/migration)!
2. **Tutorial Script Bug — `plot1DScan.py` Throws `KeyError` on First Run and Wipes Previous POIs on Subsequent Runs:**
   In `scripts/plot1DScan.py:L312-L314`:
   ```python
   if args.model in js:
       js[args.model] = {}
   js[args.model][args.POI] = { ... }
   ```
   Missing `not` (`if args.model not in js:`)! On a fresh file (`js = {}`), this immediately crashes with `KeyError: 'STXS'`; if `"STXS"` already exists, it overwrites the dict and deletes every previously recorded POI, breaking the multi-POI `summary_zh_stxs.json` workflow required by `make_XSplot.py`! Still unfixed in both `v11.1.0` and `main`.
3. **Tutorial Blinding Bug & Missing `-m 125` Consistency:**
   - `unfolding_exercise.md:L186-L199` introduces `Impacts` as a check *"before we move to the unblinding stage"*, yet invokes `combineTool.py -M Impacts` **without `-t -1` and without `--setParameters ...=1`** — immediately fitting real data!
   - Line 149 builds `ws_full.root` with `-m 125`, lines 111 & 158 run `MultiDimFit` without `-m 125` (so outputs are named `*.mH120.root`!), line 189 passes `-m 125` to `Impacts`, and line 244 omits `-m 125` in `FitDiagnostics`. Also `combine_scans.sh` writes `scan_blinded_${p}.root` while `unfolding_exercise.md:L173` writes `scan_${p}_blinded.root`.
4. **Incomplete Theory-Nuisance Freezing in the Tutorial:**
   `unfolding_exercise.md:L140` tells users to remove/freeze `THU_ZH_mig*` and `THU_ZH_inc`, but inspection of `comb_full_model.txt` and `combined_ratesOnly.txt` reveals **five additional `ggZH` rate nuisances**: `THU_ggZH_inc`, `THU_ggZH_mig01`, `THU_ggZH_mig75`, `THU_ggZH_mig150`, `THU_ggZH_mig250` (`lnN`), even though `ZH` and `ggZH` share the same POIs! Leaving `THU_ggZH_*` floating partially re-introduces theory rate uncertainties into the unfolded cross sections. Furthermore, the `FitDiagnostics` correlation command on `L244` omits `--freezeNuisanceGroups` entirely.
5. **Wasted & Misleading `fit_b` in Multi-POI `FitDiagnostics` (`src/FitDiagnostics.cc:L265-L298`):**
   `FitDiagnostics` hardcodes the "background-only" fit to fix **only the first POI** (`r = mc_s->GetParametersOfInterest()->first()`) to `0.0`, leaving all other 4 unfolding POIs floating! Running `FitDiagnostics --robustHesse 1` without `--skipBOnlyFit` executes a meaningless partial-signal fit AND a full `RobustHesse` matrix inversion on it before even starting `fit_s`. For multi-POI covariance extraction, `combine -M MultiDimFit --algo none --saveFitResult` (or `--robustHesse 1`, or `FitDiagnostics --skipBOnlyFit`) avoids doubling wall-clock time.
6. **`--use-histsum --no-wrappers --for-fits` Silently Breaks Post-Fit Shape Diagnostics in `v11.1.0`:**
   `unfolding_exercise.md:L149` recommends building `ws_full.root` with all five optimization flags. In `v11.1.0`, `FitDiagnostics::getShapesAndNorms` (`L632-L638`) only unwrapped `CMSHistErrorPropagator`, not `CMSHistSum`, and `--no-wrappers` omitted `CMSHistFuncWrapper` altogether. Users who try to run the folded post-fit checks mentioned on `L215` against `ws_full.root` cannot extract per-process shapes or normalizations without rebuilding a second workspace (partially resolved in `main` by `CMSHistSumWrapper`, provided `--no-wrappers` is NOT passed).
7. **Copied Typo in Both `docs/part3/regularisation.md:L124` AND Published CMS Combine Paper (`2404.06614`, `L1559`):**
   Both write:
   ```text
   name constr @0-2*@2+@1 r_Bin0,r_Bin1,r_Bin2 0.03
   ```
   Because positional indices map `@0 -> r_Bin0`, `@1 -> r_Bin1`, `@2 -> r_Bin2`, `@0-2*@2+@1` penalizes $r_{\text{Bin0}} + r_{\text{Bin1}} - 2 r_{\text{Bin2}}$ instead of the second difference $r_{\text{Bin0}} - 2 r_{\text{Bin1}} + r_{\text{Bin2}}$ (`@0-2*@1+@2`)!
8. **Brittle Auto-Parsing, Hardcoded `verbose=10`, and Missing `globalObservables` in `constr` (`ModelTools.py:L587-L638, L819, L836`):**
   - The 2-argument `constr` syntax splits on `[+\-*/()]`, removes only `{"TMath", "Exp", "::", ""}` and `float`-parseable tokens, and wraps the unordered `set` into `{...}` — silently breaking on `TMath::Power`, `sqrt`, spaces, scientific notation (`1e-3`), or positional `@0` references.
   - `ModelTools.py:L636` temporarily forces `self.options.verbose = 10`, spamming stdout for every `constr` line.
   - `<name>_In[0.]` is never added to `globalObservables`, which is intentional for fixed-prior Tikhonov regularization under toys, but diverges from every other constraint directive in Combine.
   - In `ModelTools.py:L836` (`--no-bin` legacy mode), `constr` names are mistakenly included in `nuisances` (unlike `--bin` mode at `L819`).
9. **`multiSignalModel` Silent Last-Match-Wins & Unmatched-Signal-Fixed-to-1 (`PhysicsModel.py:L174-L188`):**
   Overlapping regexes silently overwrite earlier POIs; any signal process not matched by a `--PO map=` (e.g. a typo in a process name) is silently frozen at scale `1` rather than raising an error, biasing other bins via migration! Always inspect `--PO verbose` stdout.
10. **Loss of Asymmetric Errors in `make_XSplot.py`:**
    `make_XSplot.py:L45` forces symmetric error bars `(ErrorHi - ErrorLo)/2` solely because `TH1` cannot store asymmetric errors (`TGraphAsymmErrors` should be used for low-count bins like `pT(Z) > 400 GeV`).

---

### 4.2 ABCD & `RooParametricHist` Gotchas

1. **CRITICAL `v11.1.0` + ROOT 6.36 Bug — Double Bin-Width Weighting on Variable-Width `RooParametricHist` / `RooHistPdf` (Fixed Post-`v11.1.0` in `main` commit `ea37fee`):**
   In ROOT 6.36 (`v11.1.0`'s target), `RooAbsReal::createHistogram` defaults to `Scaling(true)`, multiplying bin densities by bin widths $w_i$ even for extended PDFs. Because `FitDiagnostics.cc` (`L726, L732, L912, L914`), `ToyMCSamplerOpt.cc`, and `VerticalInterpHistPdf.cc` treat the returned `TH1` as a density and normalize by `Integral("width")`, every bin of a variable-width `RooParametricHist` or `RooHistPdf` (such as the ABCD tutorial's `[200, 500, ..., 6000, 14000]` grid with $w_i \in [300, 8000]\text{ GeV}$) was **corrupted by an extra factor of $w_i$** in both `FitDiagnostics --saveShapes` AND `AsymptoticLimits` Asimov dataset generation! Fixed only on `main` (`ea37fee`, Nov 6, 2026) via `RooFit::Scaling(false)`.
2. **Division-by-Zero & Truncated-Bound Traps in `create_workspace.py:L144-L179, L225-L235`:**
   - Every CR bin parameter is initialized with lower bound `0.0` and upper bound `2.0 * obs`.
   - When `Bkg_D_region_bin_i` approaches `0.0` during Minuit boundary probing, `TF_i = (@0/@1)` divides by zero (`Inf`/`NaN`), poisoning the NLL and Hessian.
   - If any CR bin has `obs == 0`, `RooRealVar(..., 0, 0, 0)` freezes it at `0`, making `TF_i = NaN` permanently!
   - If a high-$z$ tail bin has small count (e.g. $N = 3$), the hard upper bound `2 * N = 6` truncates the Poisson $+2\sigma$ tail ($\sim 8.5$), biasing upper limits and Hesse errors! Production analyses should use a positive floor (e.g. `1e-6` or `max(obs - 5*sqrt(obs), 1e-4)`) and generous upper bound (e.g. `obs + 10*sqrt(obs) + 20`, or log-parameterized $\exp(\theta_i)$).
3. **`--deplete_crs_from_signal` Actually Leaves 1% Signal Behind (`create_workspace.py:L102-L113`):**
   Instead of zeroing CR signal histograms (or omitting signal from CR datacards), the tutorial script subtracts `0.99 * hist`, leaving 1% of signal in B, C, D—an undisclosed hack to prevent `RooDataHist` zero-norm errors in `ShapeTools.py:L1133` (`Null norm for channel ...`) without regenerating the datacards!
4. **Severe Bugs in `RooParametricHist::addMorphs` (`RooParametricHist.cxx:L137-L159`, `CombineMathFuncs.h:L325-L395`, `ShapeTools.py:L1038-L1043`):**
   - **Additive shift frozen at initial $f_0$:** `addMorphs` computes `dh = hpdfU.weight() - f0` once at workspace creation; as floating bin yield $y_i$ moves in the fit, the systematic stays a fixed absolute event shift rather than scaling fractionally with $y_i$.
   - **Division by zero at $y_i = 0$:** `parametricHistMorphScale` evaluates `1 + (1.0 / parVal) * a * (...)`, producing `NaN` whenever `parVal == 0` (the tutorial's own lower bound!).
   - **Segfault when datacard `shape` scale $\ne 1$:** `ShapeTools.py:L1041` calls `coeffs.find(syst)`, which returns `nullptr` if `scale != 1` (because `L927` renamed the scaled arg `{syst}_scaled_{ch}_{proc}`), causing a null dereference inside `addMorphs`!
   - **Sub-bin ranged integral bug:** `CombineMathFuncs.h:L456` returns `sum / fullSum` only when `[xmin, xmax]` lies strictly inside one bin, while all other branches return unnormalized `sum`.
5. **Channel-Wide `autoMCStats` Crash with `RooParametricHist` (`ShapeTools.py:L197`, `CMSHistErrorPropagator.cc:L65`, `CMSHistSum.cc:L59`):**
   Guaranteed `AttributeError` or unchecked `dynamic_cast<CMSHistFunc const*>` segfault if `autoMCStats` is enabled on any channel containing `RooParametricHist` (or `RooDataHist`).
6. **`rate 1` vs `rate -1` & Missing `_norm` Silent Catastrophe:**
   Setting `rate -1` on a `RooParametricHist` does **not** trigger auto-normalization (unlike `TH1`/`RooDataHist`); it sets expected yield to `-1 * _norm`! Conversely, forgetting `<name>_norm` (`RooAddition`) with `rate 1` silently fixes the entire background yield to `1.0` event across the whole histogram without warning!
7. **Correlated Transfer-Factor Nuisance Normalization Trap (`docs/part3/nonstandard.md:L1113-L1114`):**
   If a nuisance parameter entering a `RooFormulaVar` transfer factor (`param name mean sigma`) shares a name with a `lnN` or `shape` nuisance in another channel, its `param` width **must be `1`** (`param name 0 1`, absorbing the physical scale factor into the `RooFormulaVar`), otherwise Combine builds inconsistent constraint widths/interpretations across channels.
8. **PyROOT Boilerplate, GC Segfaults, and `RooWorkspace::import` Traps (`create_workspace.py:L130-L248`):**
   - `import` is a Python keyword -> every PyROOT script must write `getattr(ws, "import")(...)` (until ROOT 6.26+ added `ws.Import(...)`, still rarely used in CMS tutorials).
   - `RooArgList` does not take ownership of Python objects -> omitting parallel Python lists (`process_B_region_bins_list`, `TF_list`) causes Python GC to destroy `RooRealVar`/`RooFormulaVar` before `ws.import`, crashing with segfaults.
   - Importing `bkg_B_norm` requires `RooFit.RecycleConflictNodes()` so `RooWorkspace` reuses the already-imported `Bkg_B_region_bin_i` variables instead of failing on name conflict; conversely, building `TF_i` must either look up `ws.obj(...)` or pass `RecycleConflictNodes()` when importing `bkg_A`—forgetting this creates *disconnected duplicate* `RooRealVar`s where CR and SR silently decouple!
   - Non-uniform `TH1F` bin edges vs `(nbins, min, max)` triggers spurious ROOT warnings (`examplews.C:L764-L765`, `nonstandard.md:L764`).
9. **Typos & Doc Drift in `rooparametrichist_exercise.md`:**
   - Misspelled class name `RooParamertricHist` (`L2`) and `RooParamtricHist` (`L51`), `RooWorskpace` (`L65`), `fFor` (`L71`), `fatching` (`L358`), background centroid written `(0,2,0.2)` (`L30`) instead of `(0.2, 0.2)` (`produce_input_histograms_and_analyse.py:L357`), and `combineCards.py` snippet showing `mPhi1500_Catany_2018_*` (`L383`) vs actual `mPhi_1500_Catany_2018_*` (`L375`, `create_datacards.py:L138`).
   - `postFitPlot.py` (`longexercise/postFitPlot.py:L31-L44`) plots linear y-axis without log scale (`rooparametrichist_exercise.md:L479`), even though the exponential $z$ distribution spans 5 orders of magnitude (the tutorial figure `post_fit_plots_A.png` was produced with modified plotting settings).

### 4.3 Concrete Items to Double-Check in Combine Source Code (For Follow-Up Source Workers)
1. **Verify `RooParametricHist` + `RooFit::EvalBackend("codegen")` behavior with `addMorphs`:** `CombineCodegenImpl.cxx:L264-L265` passes empty `std::vector<double>{}` when `!arg.hasMorphs()`, and `parametricHistIntegral` checks `morphCoeffs != nullptr` (not `nMorphs > 0`), whereas `codegenIntegralImpl` passes `arg.getCoeffList()` unconditionally — check whether an empty `RooListProxy` lowers to `nullptr` or a non-null empty buffer in `CodegenContext::buildCall` (if non-null with `diffs=nullptr`, `parametricMorphFunction` checks `if (!hasMorphs)`, wait: `L442` passes `hasMorphs = true` when `morphCoeffs != nullptr`, which would dereference `morphDiffs` if `nMorphs > 0`!).
2. **Verify `Combine` behavior when `constr` is combined with `--optimize-simpdf-constraints=cms`, `MultiDimFit --freezeParameters allConstrainedNuisances`, and `FitDiagnostics` pre-fit constraint fitting:** Because `constr` creates `<name>_Pdf` in `nuisancePdf` whose observable `<name>_In` is NOT in `globalObservables` and whose arguments are **POIs** (not in `nuisances`), check whether `FitDiagnostics`'s pre-fit nuisance fit (`simNuisancePdf`) inadvertently pulls POIs or sees zero floating parameters for `constr` terms!
3. **Verify `MultiDimFit --algo impact` when `RooParametricHist` parameters are unbounded/bounded:** `Impacts.py:L240-L249` sweeps every free non-POI `RooRealVar` (`Bkg_{B,C,D}_region_bin_i`) — verify how `MultiDimFit --algo impact` behaves when a free `RooRealVar` hits its hard `[0, 2*obs]` bound or has no Gaussian constraint (`prefit_from_workspace` reports `type: 'Unconstrained'`).
4. **Verify `FitDiagnostics` `RobustHesse` with `CMSHistSum` + `autoMCStats` analytic minimization:** Check whether `RobustHesse` disables or interacts cleanly with `CMSHistSum::setAnalyticBarlowBeeston(true)` in multi-POI unfolding workspaces.

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Think About These Workflows

- **Unfolding Mental Model:** Physicists conceptualize likelihood unfolding as "just a simultaneous multi-POI template fit where each truth bin is a separate signal process, and Combine implicitly inverts the response matrix during profiling." They expect:
  1. One-step construction from a standard datacard + `TH1` response templates (counting or DNN shapes + CRs).
  2. Smooth switching between "signal strengths relative to SM" (with theory rate nuisances floating) and "unfolded cross sections" (with theory rate nuisances frozen/removed), followed by multiplying $\hat{\mu}_j$ and $\mathbf{\Sigma}_\mu$ by $\sigma_j^{\text{SM}}$.
  3. Diagnostic workflow: migration matrix -> blinded Asimov scans -> multi-POI impacts -> GoF & folded post-fit plots -> unblinded 1D scans + systematic breakdown + POI correlation matrix (plus optional regularization scan in $\delta$ if correlations exceed ~70–80%).
- **ABCD / `RooParametricHist` Mental Model:** Physicists conceptualize bin-by-bin ABCD or CR-to-SR estimation as "tying background bin $i$ in the SR to bin $i$ in the CR(s) via a formula $A_i = B_i C_i / D_i$ (or $\mathrm{SR}_i = \mathrm{CR}_i / \mathrm{TF}_i$), so the CR Poisson counts automatically constrain SR bin $i$ in the simultaneous fit while accounting for signal contamination in the CRs."

### 5.2 Severe Ergonomic Pain & Boilerplate in Combine

1. **Multi-POI Command-Line Repetition & Blinding Fragility:** Every single `combine` / `combineTool.py` invocation in `unfolding_exercise.md` repeats a 300-character incantation of `--setParameters r_1=1,... --redefineSignalPOIs r_1,... --X-rtd FAST_VERTICAL_MORPH` plus `--freezeNuisanceGroups ...`. Omitting `--floatOtherPOIs=1` on a 1D scan silently produces drastically too-small uncertainties; omitting `-t -1` on `Impacts` silently unblinds; omitting `-m 125` silently changes filenames to `mH120`; omitting `--skipBOnlyFit` on `FitDiagnostics` wastes 50% runtime on a bogus partial-signal `fit_b`.
2. **External Scaffolding Required for Every Unfolding Deliverable:** Combine itself produces **none** of the actual unfolding outputs natively — migration matrices (`CombineHarvester` script), 1D interval extraction + quadrature breakdowns (`plot1DScan.py`), $\sigma_j = \mu_j \sigma_j^{\text{SM}}$ conversion (`make_XSplot.py`), POI correlation heatmaps (`plotCorrelations_pois.py`), and regularization L-curve / $\bar{\rho}_{\text{global}}$ scans all live in fragile, copy-pasted per-analysis Python scripts (two of which ship broken inside the official Combine tutorial itself!).
3. **Optimization-Flag Matrix Explosion:** Physicists must memorize five arcane `text2workspace.py` flags (`--for-fits --no-wrappers --X-pack-asympows --optimize-simpdf-constraints=cms --use-histsum`) plus `--X-rtd FAST_VERTICAL_MORPH` just to make a 28-channel unfolding fit run in reasonable time/RAM, and then maintain **two separate workspaces** if they also want `FitDiagnostics --saveShapes` (because `--no-wrappers` and `v11.1.0` `--use-histsum` break shape saving).
4. **Severe PyROOT `RooParametricHist` Boilerplate & Debugging Hell:** Writing a simple 12-bin ABCD model takes ~260 lines of error-prone PyROOT (`create_workspace.py`) + ~160 lines of card-generation code (`create_datacards.py`), navigating `getattr(ws, "import")`, non-owning `RooArgList` GC crashes, `RecycleConflictNodes()`, manual `RooAddition` `_norm` naming contracts, `rate 1` vs `-1`, and manual bounds tuning to avoid division-by-zero in `C/D`.
5. **The `autoMCStats` vs. `RooParametricHist` Architectural Cliff:** The moment a physicist adopts `RooParametricHist` for one data-driven background (e.g. QCD multijet) in a channel that also has 10 MC backgrounds and signal, they lose `autoMCStats` for the **entire channel** (with a segfault if attempted!), forcing either a painful rewrite into hundreds of 1-bin counting channels using `rateParam` or reverting to pre-2017 manual bin-by-bin `shape` nuisances.
6. **Silent Variable-Bin-Width Trap:** Physicists naturally use variable-width bins in falling $p_T$/$p_{T,\text{miss}}$ tails (`[200..14000]`), where `FitDiagnostics` silently outputs density (events/GeV) instead of counts—and in `v11.1.0` (ROOT 6.36) silently mis-scales every bin by an extra factor of $w_i$ in both `FitDiagnostics` and `AsymptoticLimits`!

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Status legend relative to `combine-fit` `v0.3.2` (`combine_fit_baseline.md`):
- **`Covered`**: Full mathematical and functional parity (native or via `combine-fit combine`).
- **`Partial`**: Core building blocks exist, but key workflow/multi-POI/parametric pieces are missing or constrained.
- **`Missing`**: Not implemented in `combine-fit` v0.3.2.
- **`Intentionally Divergent`**: Deliberately differs from Combine's legacy quirk/bug for correctness or ergonomics.

| Feature / Method / Construct | Combine v11.1.0 (+ `main`) Behavior | `combine-fit` v0.3.2 Status | Nuances & Notes |
|---|---|---|---|
| **Multi-POI Physics Models (`-P ...:multiSignalModel`, `--PO map=...`, `turnoff=`)** | Maps `bin/process` regexes to independent POIs (e.g. per truth bin) with custom ranges `[init,min,max]` or factory expressions; supports negative POI bounds (`[1,-5,5]`). | **Missing** | `combine-fit` v0.3.2 supports only single positive `r >= 0`; `-P` physics models and `RooWorkspace` input are explicitly unsupported (`baseline:L158-L159`). |
| **Negative POI Ranges (`--rMin < 0`, `[1,-5,5]`)** | Supported across `MultiDimFit` and `FitDiagnostics`; essential for unfolded bin fluctuations and unbiased Hessian errors. | **Missing** | `combine-fit` enforces `r >= 0` (`baseline:L159, L246, L552`) and refuses negative `--rMin`. |
| **Multi-POI `--redefineSignalPOIs` & `--floatOtherPOIs=1`** | Selects active POI set/order, promotes/demotes parameters, and profiles non-scanned POIs during 1D/ND `MultiDimFit --algo grid\|singles`. | **Missing** | `combine-fit` `MultiDimFit` scans/fits single `r` only (`baseline:L153, L290-L299`). |
| **1D Profile-Likelihood Scans (`MultiDimFit --algo grid --points N`)** | Evaluates $-2\Delta\ln\mathcal{L}$ on a grid; writes `limit` tree (`deltaNLL`, `quantileExpected`). External `plot1DScan.py` extracts $1\sigma$/$2\sigma$ crossings and quadrature breakdown. | **Partial** | `combine-fit combine -M MultiDimFit --algo grid` works for single `r >= 0` (`baseline:L153, L292`); lacks multi-POI `-P` selection, `--floatOtherPOIs=1`, `--saveNLL`, and multi-scan quadrature breakdown. |
| **Multi-POI Impacts (`combineTool.py -M Impacts`, `--algo impact`)** | Computes 68% nuisance intervals and refits all POIs at $\hat{\theta}\pm\Delta\theta$ (or fast `--approx hesse\|robust`); outputs `impacts.json` for `plotImpacts.py`. | **Partial** | `combine-fit impacts` computes exact 68% profile-likelihood impacts and writes the identical `impacts.json` schema + PDF (`baseline:L483, L583`), but only for single `r`, not multiple POIs. |
| **Nuisance Groups (`group = ...`, `+=`) & `--freezeNuisanceGroups`** | Datacard `group` defines named nuisance sets; `--freezeNuisanceGroups` freezes entire groups (used to freeze `THU_*_inc`/`mig*` when unfolding to cross sections and for stat/syst breakdowns). | **Partial** | `combine-fit` parses `group` (`=` and `+=`, `baseline:L509`), and supports `--freezeParameters` (single names), but lacks `--freezeNuisanceGroups`, `rgx{...}`, and `allConstrainedNuisances` (`baseline:L337-L338`). |
| **Tikhonov Regularization (`constr` Directive: SVD & TUnfold)** | `<name> constr <formula> [<deps>] <delta>` multiplies likelihood by $\mathcal{N}(0 \mid g(\vec{\mu}), \delta)$ (excluded from `globalObservables`). Supports modifiable `delta[val]`. | **Missing** | Explicitly listed as not yet implemented (`baseline:L597`: `Not yet: ... constr ...`). |
| **Regularization Tuning (L-Curve & Global Correlation $\bar{\rho}_{\text{global}}$)** | **Not built into Combine**; requires external script scanning `--setParameters delta=...` and inspecting `fit_s` / `fit_mdf` covariance matrices. | **Missing** | Neither tool automates L-curve / $\bar{\rho}_{\text{global}}$ tuning; note `combine-fit` already retains full exact Hessian + eigen-spectrum (`baseline:L553-L555`), making $\bar{\rho}_{\text{global}}$ trivial once `constr` + multi-POI exist. |
| **Unfolded POI Covariance / Correlation Matrix (`FitDiagnostics` `fit_s` / `MultiDimFit --saveFitResult` / `--robustHesse 1`)** | `fit_s` (`RooFitResult`) or `robustHesse*.root:h_correlation` stores full parameter covariance/correlation matrix; `FitDiagnostics` wastes `fit_b` on first POI only unless `--skipBOnlyFit`. | **Partial** | `combine-fit diagnostics` computes exact Hessian inverse, correlations, and pulls into `diagnostics.json` (`baseline:L479, L553, L567`), and supports `--robustHesse 1`; however `combine-fit combine` does **not** write `RooFitResult` (`fit_s`/`fit_b`, `baseline:L416`) and has only single `r`. |
| **Folded Post-Fit Shapes & Bin Covariance (`FitDiagnostics --saveShapes --saveWithUncertainties --saveOverallShapes`)** | Saves per-channel `TH1F` shapes, `total_covar` (`TH2F`), and `overall_total_covar` (`TH2D`) via 200 covariance toys; `v11.1.0` broke per-process shapes under `--use-histsum` (fixed in `main`). | **Partial** | `combine-fit combine -M FitDiagnostics` writes `shapes_*` and per-channel `total_covar` using 2000 toys by default (`baseline:L271, L386-L396`), plus deterministic linear propagation in `combine-fit diagnostics` (`baseline:L568`); `--saveOverallShapes` and `--saveNormalizations` RooArgSets are not written (`baseline:L416-L419`). |
| **Workspace Optimization Flags (`--for-fits`, `--no-wrappers`, `--X-pack-asympows`, `--optimize-simpdf-constraints=cms`, `--use-histsum`, `--X-rtd FAST_VERTICAL_MORPH`)** | Needed in Combine to curb RooFit memory/runtime for large unfolding models; `--no-wrappers`/`--use-histsum` (`v11.1.0`) break `FitDiagnostics` shapes. | **Intentionally Divergent** | `combine-fit` reads datacards + `TH1` shapes directly via `hep-root` with an analytic-gradient Rust likelihood (456-bin card fits in <1 s, `baseline:L103-L104`), eliminating RooFit workspace compilation and wrapper/histsum fragmentation entirely. |
| **`RooParametricHist` / `RooParametricHist2D` (Per-Bin Parametric Histogram PDFs + `_norm` `RooAddition`)** | Custom `RooAbsPdf` with per-bin `RooRealVar`/`RooFormulaVar` yields, `RooAddition` `_norm`, `rate 1`, `addMorphs` (buggy), and ROOT 6.36 codegen (`v10.5.1+`). | **Missing** | Explicitly unsupported (`baseline:L159, L597`: no `RooWorkspace` input for fitting, no parametric shapes; `validate` only inspects workspace norms for `ValidateDatacards.py` parity, `baseline:L605-L606`). |
| **Per-Bin ABCD / CR-to-SR via `rateParam` Formulas (Counting / 1-Bin-Per-Channel Alternative)** | Pure datacard `alpha rateParam A bkg (@0*@1/@2) beta,gamma,delta` (+ `param 0 1` TF nuisances, `extArg`, `lnN`, and full `autoMCStats` compatibility). | **Covered** | `combine-fit` v0.3.2 natively reads `rateParam` numbers, ranges, and `TFormula` expressions with arguments, `param`, `extArg`, `flatParam`, `lnN`, `gmN`, and `autoMCStats` (`baseline:L504-L537, L594-L595`) — so any bin-by-bin ABCD written as $4 N_{\text{bins}}$ counting/1-bin channels works end-to-end today! |
| **Floating CR Background Parameters + Signal Contamination in CRs (`AsymptoticLimits`, `FitDiagnostics`)** | Simultaneous fit across A, B, C, D profiles CR background parameters and signal leakage automatically; `FitDiagnostics` samples them post-fit via `CovarianceReSampler`. | **Covered (for `rateParam`) / Missing (for `RooParametricHist`)** | Works natively in `combine-fit` when parameterized with `rateParam` (including `AsymptoticLimits` with a-posteriori Asimov and `FitDiagnostics`); missing when encoded via `RooParametricHist` inside a `RooWorkspace`. |
| **`autoMCStats` + Data-Driven Transfer Factors in Same Channel** | **Crashes/segfaults** with `RooParametricHist` (`CMSHistErrorPropagator`/`CMSHistSum` require `TH1`/`CMSHistFunc`); works with `rateParam` on `TH1` channels. | **Covered (for `TH1` + `rateParam`) / Intentionally Divergent** | `combine-fit` implements full Barlow-Beeston-lite + below-threshold per-process Gaussian/Poisson `autoMCStats` (`baseline:L549, L595`) cleanly with `TH1` + `rateParam` (and never segfaults on unsupported combinations; it stops with clear diagnostics). |
| **Variable-Width Binning in `FitDiagnostics --saveShapes` & Asimov Generation** | `v11.1.0` (ROOT 6.36) suffers silent double-bin-width distortion on `RooParametricHist`/`RooHistPdf` (fixed in `main` commit `ea37fee` via `RooFit::Scaling(false)`). | **Intentionally Divergent** | `combine-fit` operates directly on bin counts (`TH1` contents without RooFit `createHistogram` density/volume round-trips) and avoids ROOT 6.36's `Scaling(true)` distortion altogether. |
| **Migration / Closure / Bias Diagnostic Scripts (`get_migration_matrix.py`, `make_XSplot.py`, `mlfitNormsToText.py`, `postFitPlot.py`)** | Fragmented external Python scripts (several with bugs in `v11.1.0`); `GoodnessOfFit` saturated toys for closure. | **Partial** | `combine-fit diagnostics` produces pre/post-fit yields, CSVs, z-scores, saturated $\chi^2$, and region-group stacks natively (`baseline:L479-L486`), and `combine-fit combine -M GoodnessOfFit --algo saturated -t N --toysFrequentist` works (`baseline:L154`); unfolding-specific migration matrix and SM cross-section plots are not present. |
| **Toy-Based Bias / Coverage / Feldman-Cousins Validation (`-t N` in `FitDiagnostics`/`MultiDimFit`/`HybridNew`)** | Supported in Combine (`MultiDimFit -t N`, `FitDiagnostics -t N --expectSignal ...`, `HybridNew --LHCmode LHC-feldman-cousins`). | **Missing** | `combine-fit combine` currently supports `-t N --toysFrequentist` only in `GoodnessOfFit` (`baseline:L363`), not toy-based bias/coverage loops in `MultiDimFit`/`FitDiagnostics` or `HybridNew`. |
