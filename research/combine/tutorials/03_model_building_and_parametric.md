# CMS Combine v11.1.0 Deep-Dive Study — Worker 2C: Model Building (2024) & Parametric Models (2023) Tutorials

**Study Target:** CMS Combine `v11.1.0` (2026-09-28) + `v11.1.0 -> main` delta (through 2026-11-11)  
**Baseline Comparison Target:** `combine-fit` `v0.3.2`  
**Primary Assigned Sources:**
- `docs/model_building_tutorial2024/model_building_exercise.md` (lines 1–470, complete)
- `docs/tutorial2023/parametric_exercise.md` (lines 1–1095, ~69 KB, complete)

**Companion Tutorial & Source Verification Files Read:**
- `data/tutorials/model_building_2024/` (`models/FractionModel.py`, `models/EFT_simple.py`, `PhysicsModels/htt_tt_125_8TeV.txt`, `keywords/htt_tt_9_13TeV.txt`, `simple_shape/datacard-2-template-analysis.txt`, `control_regions/htt_zmm_9_13TeV.txt`)
- `data/tutorials/parametric_exercise/` (`construct_models_part1.py`, `simple_fits.py`, `systematics.py`, `construct_models_bias_study_part4.py`, `construct_models_multipdf_part5.py`, `construct_models_part6.py`, `plot_bias_pull.py`, `plot_pdfindex.py`, `plot_2D_scan.py`, `datacard_part1_with_norm.txt`, `datacard_part3.txt`, `datacard_part4_exp.txt`, `datacard_part5.txt`, `datacard_part6_Tag0.txt`, `datacard_part6_Tag1.txt`)
- Combine `v11.1.0` / `main` verification sources (`docs/part3/nonstandard.md` L460–L620, `python/PhysicsModel.py` L1–L310, `python/ModelTools.py` L40–L135 & L215–L275, `python/ShapeTools.py` `_norm`/`getYieldScale`/`removeMultiPdf` hooks, `scripts/text2workspace.py`, `interface/RooMultiPdfCombine.h`, `src/CachingMultiPdf.cc` L1–L100, `src/CachingNLL.cc` L650–L715, `src/CascadeMinimizer.cc` L415–L715, `interface/RooDoubleCBFast.h`, `src/RooDoubleCBFast.cc`, `interface/RooBernsteinFast.h`, `interface/HGGRooPdfs.h`, `interface/RooSpline1D.h`, `src/RooSpline1D.cc`, `releases_v8_to_v11.md`, `v11_to_main_docs.diff`, `main_recent_commits.txt`)
- `combine_fit_baseline.md` (lines 1–617, complete)

---

## 1. Scope & Source Coverage Table

| Source File | Role | Coverage Confirmation |
|---|---|---|
| `combine_v11_1_0/docs/model_building_tutorial2024/model_building_exercise.md` | Primary assigned source (2024 model-building tutorial) | Read 100% verbatim (L1–L470): template shapes, keywords (`$MASS`, `--keyword-value`), multi-category `combineCards.py`, `rateParam` (free, `param`-constrained, formula), `extArg` (`RooSpline1D`), default/multi-signal/custom/SMEFT `PhysicsModel` classes. |
| `combine_v11_1_0/docs/tutorial2023/parametric_exercise.md` | Primary assigned source (2023 $H\to\gamma\gamma$ parametric tutorial) | Read 100% verbatim (L1–L1095 across byte chunks): Parts 1–6 covering parametric signal/background RooFit construction, `{model}_norm`, unbinned vs. binned likelihood, `MultiDimFit`, `GoodnessOfFit`, parametric scale/smear nuisances, uncertainty breakdowns, `Impacts`, `GenerateOnly` bias studies, `RooMultiPdf` discrete profiling, multi-signal 2D scans, and `robustHesse`. |
| `combine_v11_1_0/data/tutorials/model_building_2024/{models,PhysicsModels,keywords,simple_shape,control_regions}/*` | Companion scripts & datacards referenced by 2024 tutorial | Read 100% verbatim: verified `FractionModel.py` double-`doSet` bug, `EFT_simple.py`, `-1` rate usage with `$MASS`, `shapeU` and manual bin-by-bin shapes in `htt` cards. |
| `combine_v11_1_0/data/tutorials/parametric_exercise/*.{py,txt}` | Companion scripts & datacards referenced by 2023 tutorial | Read 100% verbatim: verified `RooGenericPdf` power law, `RooChebychev` bounds, `RooMultiPdf`/`RooCategory` construction, `plot_bias_pull.py` asymmetric pull & 3-entry indexing, `plot_2D_scan.py` cubic interpolation, `systematics.py` syntax bug. |
| `combine_v11_1_0/docs/part3/nonstandard.md` (L460–L620) | Directly linked discrete profiling & `RooSplineND` manual section | Verified discrete profiling CLI options (`--cminDiscreteMinTol`, `--cminRunAllDiscreteCombinations`), `--X-rtd` defines (`MINIMIZER_freezeDisassociatedParams`, `MINIMIZER_multiMin_maskChannels`, `REMOVE_CONSTANT_ZERO_POINT=1`), and `RooSplineND` RBF equations. |
| `combine_v11_1_0/{python,scripts,interface,src}/*` | Ground-truth C++/Python mechanics verification | Verified `PhysicsModel.py`, `ModelTools.py`, `ShapeTools.py`, `text2workspace.py`, `RooMultiPdfCombine.h`, `CachingMultiPdf.cc`, `CachingNLL.cc`, `CascadeMinimizer.cc`, `RooDoubleCBFast.{h,cc}`, `RooBernsteinFast.h`, `HGGRooPdfs.h`, `RooSpline1D.{h,cc}`. |
| `releases_v8_to_v11.md`, `v11_to_main_docs.diff`, `main_recent_commits.txt` | Version evolution (`v10.3.1 -> v11.1.0 -> main`) | Verified release PRs and post-`v11.1.0` `main` commits affecting parametric PDFs, `RooMultiPdf`, `RooDoubleCBFast`, `RooPower`, `RooBernsteinFast`, discrete minimization, and tutorial bugfixes. |
| `combine_fit_baseline.md` | Baseline reference for `combine-fit` `v0.3.2` | Read 100% verbatim (L1–L617) to ensure accurate capability-gap classification. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 General Binned Template Likelihood (`model_building_exercise.md`)

Combine's general template-based binned likelihood is factored into primary Poisson bin counts and auxiliary nuisance constraint densities (`model_building_exercise.md` L35–L41):

$$\mathcal{L}(\vec{\mu}, \vec{\nu}) = \mathcal{L}_{\text{primary}} \cdot \mathcal{L}_{\text{auxiliary}} = \prod_{c=1}^{N_c} \prod_{b=1}^{N_b^c} \mathrm{Poiss}\!\left(n_{cb};\, n^{\text{exp}}_{cb}(\vec{\mu}, \vec{\nu})\right) \cdot \prod_{e=1}^{N_E} p_e(y_e ; \nu_e)$$

where $c$ indexes channels/categories, $b$ indexes histogram bins, $e$ indexes constrained nuisance parameters with global observables $y_e$ and nuisance parameters $\nu_e$. The expected bin yield is:

$$n^{\text{exp}}_{cb}(\vec{\mu}, \vec{\nu}) = \max\!\left(0,\; \sum_{p} M_{cp}(\vec{\mu})\, N_{cp}(\nu_G, \vec{\nu}_L, \vec{\nu}_S, \vec{\nu}_\rho)\, \omega_{cbp}(\vec{\nu}_S) + E_{cb}(\vec{\nu}_B)\right)$$

- $M_{cp}(\vec{\mu})$: **PhysicsModel** yield scale factor (signal/background rate scaling as a function of POIs $\vec{\mu}$).
- $N_{cp}(\nu_G, \vec{\nu}_L, \vec{\nu}_S, \vec{\nu}_\rho)$: Total process normalization incorporating gamma (`gmN`, $\nu_G$), log-normal / log-uniform (`lnN`/`lnU`, $\vec{\nu}_L$), shape-induced rate effects ($\vec{\nu}_S$), and `rateParam` / `extArg` modifiers ($\vec{\nu}_\rho$).
- $\omega_{cbp}(\vec{\nu}_S)$: Normalized per-bin template morphing fraction (summing to 1 over bins $b$ for a process $p$, modulated by shape nuisances $\vec{\nu}_S$).
- $E_{cb}(\vec{\nu}_B)$: Additive bin-by-bin MC statistical fluctuation term (`autoMCStats` / Barlow-Beeston-lite).
- Floor at $0$: Hard clamp $\max(0, \cdot)$ guards against negative total bin expectations during morphing or BSM interference.

### 2.2 Parametric Unbinned vs. Binned Extended Maximum Likelihood (`parametric_exercise.md`)

In a parametric analysis (e.g., $H \to \gamma\gamma$ over diphoton invariant mass $m \equiv m_{\gamma\gamma} \in [100, 180]\text{ GeV}$), each channel $c$ models the observable $m$ with normalized continuous PDFs $f_{cp}(m \mid \vec{\mu}, \vec{\theta})$ and total expected process yields $N_{cp}(\vec{\mu}, \vec{\theta})$, giving total expected yield $N_c(\vec{\mu}, \vec{\theta}) = \sum_p N_{cp}(\vec{\mu}, \vec{\theta})$ and composite channel PDF:

$$P_c(m \mid \vec{\mu}, \vec{\theta}) = \frac{1}{N_c(\vec{\mu}, \vec{\theta})} \sum_{p} N_{cp}(\vec{\mu}, \vec{\theta})\, f_{cp}(m \mid \vec{\mu}, \vec{\theta})$$

Combine switches seamlessly between **unbinned** and **binned** extended maximum likelihood (EML) purely by whether `data_obs` in the workspace is a `RooDataSet` or a `RooDataHist` (`parametric_exercise.md` L363–L395):

1. **Unbinned EML (`RooDataSet`):**
   $$\mathcal{L}_{\text{unbinned}}(\vec{\mu}, \vec{\theta}) = \prod_{c=1}^{N_c} \left[ \frac{N_c^{n_c} e^{-N_c}}{n_c!} \prod_{i=1}^{n_c} P_c(m_{ci} \mid \vec{\mu}, \vec{\theta}) \right] \cdot \prod_{e=1}^{N_E} p_e(y_e; \nu_e)$$
2. **Binned EML (`RooDataHist`):**
   $$\mathcal{L}_{\text{binned}}(\vec{\mu}, \vec{\theta}) = \prod_{c=1}^{N_c} \prod_{b=1}^{N_b^c} \mathrm{Poiss}\!\left(n_{cb};\; N_c(\vec{\mu}, \vec{\theta}) \int_{m_b^{\text{lo}}}^{m_b^{\text{hi}}} P_c(m \mid \vec{\mu}, \vec{\theta})\,\mathrm{d}m \right) \cdot \prod_{e=1}^{N_E} p_e(y_e; \nu_e)$$
   *(Note: RooFit's default binned NLL evaluates the PDF density at bin centers multiplied by bin width $\Delta m_b$, or integrates if requested; in the tutorial, $N_b = 320$ bins over $[100, 180]\text{ GeV}$ gives $\Delta m = 0.25\text{ GeV} \ll \sigma_{\text{sig}} \approx 2.0\text{ GeV}$ so bin-center approximation loss is negligible while toy fitting speeds up dramatically.)*

**Exact Granularity Condition (`parametric_exercise.md` L379, L843):** Bin width $\Delta m$ must be sufficiently smaller than the narrowest physical feature (the signal mass resolution $\sigma_{\text{sig}}$); in the tutorial, $\Delta m / \sigma_{\text{sig}} \approx 0.25 / 2.0 = 0.125$.

### 2.3 Parametric Signal Modeling, Yield Factorization & Shape Nuisances

#### Yield Factorization (`parametric_exercise.md` L184, L331–L358, L968)
For signal process $i \in \{\text{ggH}, \text{VBF}\}$ in analysis category $j \in \{\text{Tag0}, \text{Tag1}\}$:

$$N_{ij}^{\text{SM}} = \sigma_i(m_H) \cdot \mathcal{B}^{\gamma\gamma}(m_H) \cdot \epsilon_{ij} \cdot \mathcal{L}$$

where the acceptance-times-efficiency $\epsilon_{ij}$ is extracted from MC events pre-normalized to $\sigma_i \cdot \mathcal{B}^{\gamma\gamma}$ (without luminosity):

$$\epsilon_{ij} = \frac{\sum_{k \in \text{MC}_{ij}} w_k}{\sigma_i \cdot \mathcal{B}^{\gamma\gamma}}$$

In the tutorial numbers (`construct_models_part1.py` L96–L109, `construct_models_part6.py` L133–L141):
- $\sigma_{\text{ggH}} = 48.58\text{ pb}$, $\sigma_{\text{VBF}} = 3.782\text{ pb}$, $\mathcal{B}^{\gamma\gamma} = 2.7 \times 10^{-3}$ (note: SM YR4 $\mathcal{B}(H\to\gamma\gamma) = 2.27 \times 10^{-3}$; the tutorial uses `2.7e-3`), $\mathcal{L} = 138{,}000\text{ pb}^{-1}$ ($138\text{ fb}^{-1}$).
- In `Tag0`, $\epsilon_{\text{ggH,Tag0}} = 1.00\% \implies N_{\text{ggH,Tag0}} = 181.01\text{ events}$.
- Combine multiplies the datacard `rate` column by any workspace object named `{pdf_name}_norm`:
  - **Pattern A (hardcoded yield):** no `{model}_norm` in workspace; datacard `rate = 181.01`.
  - **Pattern B (factorized `RooProduct`):** workspace contains `RooProduct("model_ggH_Tag0_norm", ..., {xs_ggH, BR_gamgam, eff_ggH_Tag0})` (in pb) and datacard sets `rate = 138000` (integrated luminosity in $\text{pb}^{-1}$). This cleanly separates theory ($\sigma \cdot \mathcal{B}$), detector ($\epsilon_{ij}$), and luminosity ($\mathcal{L}$), and allows `MH`-dependent cross-section/BR splines to be plugged directly into `{model}_norm`.

#### Signal Shape & Parametric Shape Nuisances (`parametric_exercise.md` L100–L174, L591–L717, `construct_models_part6.py` L64–L126)
1. **Tutorial Signal Model (Pedagogical Gaussian):**
   $$f_{ij}(m \mid m_H, \eta, \chi) = \mathcal{G}\!\left(m;\; \mu_{ij}(m_H, \eta),\; \sigma_{ij}(\chi)\right)$$
   with reconstruction shift $\delta_{ij} \equiv \texttt{dMH}_{ij}$ fitted on nominal MC and then frozen, and parametric photon energy scale ($\eta \equiv \texttt{nuisance\_scale}$) and smearing ($\chi \equiv \texttt{nuisance\_smear}$) nuisances embedded directly via `RooFormulaVar`:
   $$\mu_{ij}(m_H, \eta) = (m_H + \delta_{ij})\left(1 + \kappa^{\text{scale}}_{ij}\,\eta\right), \qquad \sigma_{ij}(\chi) = \sigma^{\text{nom}}_{ij}\left(1 + \kappa^{\text{smear}}_{ij}\,\chi\right)$$
   The fractional shifts $\kappa^{\text{scale}}_{ij}$ and $\kappa^{\text{smear}}_{ij}$ are extracted by fitting the nominal, `+1σ`, and `-1σ` shifted MC trees (`scaleUp01Sigma`, `scaleDown01Sigma`, `smearUp01Sigma`, `smearDown01Sigma`) and symmetrizing (`construct_models_part6.py` L72–L83):
   $$\kappa^{\text{scale}}_{ij} = \frac{1}{2}\left(\left|\frac{\hat{\mu}_{\text{Up}}}{\hat{\mu}_{\text{nom}}} - 1\right| + \left|\frac{\hat{\mu}_{\text{Down}}}{\hat{\mu}_{\text{nom}}} - 1\right|\right), \qquad \kappa^{\text{smear}}_{ij} = \frac{1}{2}\left(\left|\frac{\hat{\sigma}_{\text{Up}}}{\hat{\sigma}_{\text{nom}}} - 1\right| + \left|\frac{\hat{\sigma}_{\text{Down}}}{\hat{\sigma}_{\text{nom}}} - 1\right|\right)$$
   In Part 3 (`Tag0` ggH): $\hat{\mu}_{\text{nom}} = 125.001 \pm 0.009$, $\hat{\mu}_{\text{Up}} = 125.370$, $\hat{\mu}_{\text{Down}} = 124.609 \implies \kappa^{\text{scale}} \approx 0.003$; $\hat{\sigma}_{\text{nom}} = 1.996 \pm 0.006$, $\hat{\sigma}_{\text{Up}} = 2.097$, $\hat{\sigma}_{\text{Down}} = 1.912 \implies \kappa^{\text{smear}} \approx 0.045$.
   Each parametric shape nuisance is constrained in the datacard with a unit Gaussian auxiliary term:
   $$\nu_e \sim \mathcal{N}(0, 1) \quad\Longleftrightarrow\quad \texttt{nuisance\_scale param 0.0 1.0}, \quad \texttt{nuisance\_smear param 0.0 1.0}$$
   *(Note: If $\kappa^{\text{smear}} \chi \le -1$, $\sigma_{ij} \le 0$ is unphysical; constraining $\chi \in [-5, 5]$ keeps $1 + 0.045\chi \in [0.775, 1.225] > 0$, though in `MultiDimFit`/`FitDiagnostics`, `optimizeBounds` removes Gaussian bounds unless protected—a classic numerical trap if a large smearing uncertainty pulls strongly negative!)*

2. **Production CMS Parametric Signal PDFs in Combine `v11.1.0` (beyond the tutorial's single Gaussian):**
   Note that `parametric_exercise.md` uses a single `RooGaussian` for pedagogy and defers sums of Gaussians (`RooAddPdf`), mass fits, and 2D parametric models to "Advanced exercises (to be added)" (L1088–L1095). In real CMS $H\to\gamma\gamma$ / $H\to ZZ \to 4\ell$ workflows, Combine `v11.1.0` ships and optimizes:
   - **Double-Sided Crystal Ball (`RooDoubleCBFast`, `interface/RooDoubleCBFast.h`, `src/RooDoubleCBFast.cc`):** Gaussian core with independent power-law tails on left ($\alpha_1, n_1$) and right ($\alpha_2, n_2$). Defining $t = (x - \mu)/\sigma$:
     $$f_{\text{DCB}}(x) = \begin{cases} \exp\!\left(-\frac{1}{2}\alpha_1^2\right) \left[1 - \frac{\alpha_1}{n_1}(\alpha_1 + t)\right]^{-n_1}, & t \le -\alpha_1 \\[4pt] \exp\!\left(-\frac{1}{2} t^2\right), & -\alpha_1 < t < \alpha_2 \\[4pt] \exp\!\left(-\frac{1}{2}\alpha_2^2\right) \left[1 - \frac{\alpha_2}{n_2}(\alpha_2 - t)\right]^{-n_2}, & t \ge \alpha_2 \end{cases}$$
     Has an exact analytical integral (`analyticalIntegral`, code 1) combining `TMath::Erf` for the Gaussian core and closed-form power-law / logarithmic tail integrals (switching to $\ln$ when $|n_i - 1| \le 10^{-5}$; numerically stabilized in `v11.1.0` PR #1253 to prevent overflow/cancellation near $n_i \to 1$).
   - **Sums of Gaussians (`RooAddPdf`):** $f(m \mid m_H) = \sum_{k=1}^{K} c_k \mathcal{G}(m; m_H + \delta_k, \sigma_k)$ (typically $K \le 5$ in CMS Flashgg/FinalFit $H\to\gamma\gamma$, with polynomial/spline interpolation of $\{\delta_k(m_H), \sigma_k(m_H), c_k(m_H)\}$ across MC mass points $m_H \in \{120, 125, 130\}\text{ GeV}$).
   - **Mass-Interpolated Splines (`RooSpline1D` & `RooSplineND`):**
     - `RooSpline1D` (`interface/RooSpline1D.h`, `src/RooSpline1D.cc`, explicitly demonstrated in `model_building_exercise.md` L242–L295 for YR4 SM cross sections $\sigma_p(m_H)$): wraps GSL `ROOT::Math::Interpolator` supporting `CSPLINE` (default), `LINEAR`, `POLYNOMIAL`, `CSPLINE_PERIODIC`, `AKIMA`, `AKIMA_PERIODIC`.
     - `RooSplineND` (`docs/part3/nonstandard.md` L585–L620): $N\to 1$ radial basis function interpolator $f(\vec{x}) = \sum_{i=1}^M w_i \exp(-\|\vec{x} - \vec{x}_i\|/\epsilon^2)$ solved via Eigen, with optional axis rescaling by $M^{1/N}/(\max_i x_{ij} - \min_i x_{ij})^2$.

### 2.4 Parametric Background Families & Order Selection

In `parametric_exercise.md` (Parts 1, 4, 5, 6), background shapes are fitted to **blinded mass sidebands** `loSB` $= [100, 115]\text{ GeV}$ and `hiSB` $= [135, 180]\text{ GeV}$ (`fit_range = "loSB,hiSB"`) to obtain stable starting parameter values, while both shape parameters and extended yield `*_norm` float freely in the final unblinded fit over the full range $[100, 180]\text{ GeV}$.

| Family | Tutorial Implementation (`part4`/`part5`/`part6`) | Formula (unnormalized) | Combine `v11.1.0` Fast / Production Equivalent | Free Shape Params |
|---|---|---|---|---|
| **Exponential** | `RooExponential("model_exp_bkg_Tag0", ..., mass, alpha)` with $\alpha \in [-0.2, 0]$, init $-0.05$ | $e^{\alpha m}$ | `RooExponential` (exact analytical integral); sums via `RooAddPdf` | $1$ (or $2k-1$ for $k$-exp sum) |
| **Chebychev Polynomial** | `RooChebychev("model_poly_bkg_Tag0", ..., mass, {poly_1..poly_4})` with $c_k \in [-4, 4]$, init $0.01$ | $1 + \sum_{k=1}^{4} c_k T_k\!\left(\frac{2m - (m_{\max}+m_{\min})}{m_{\max}-m_{\min}}\right)$ | **Bernstein (`RooBernsteinFast<N>`)** preferred in real CMS $H\to\gamma\gamma$ because $c_k \ge 0$ guarantees $f(m) \ge 0$ everywhere: $\sum_{k=0}^{N} c_k \binom{N}{k} u^k (1-u)^{N-k}$ with $c_0 \equiv 1$, $u = \frac{m - m_{\min}}{m_{\max}-m_{\min}}$ | $N$ ($4$ in tutorial) |
| **Power Law** | `RooGenericPdf("model_pow_bkg_Tag0", "TMath::Power(@0,@1)", {mass, pow_1})` with $p_1 \in [-10, -10^{-4}]$, init $-3$ | $m^{p_1}$ | **`RooPower`** (`interface/HGGRooPdfs.h`, analytical integral $\frac{m_{\max}^{c+1}-m_{\min}^{c+1}}{c+1}$ and $\ln(m_{\max}/m_{\min})$ at $c=-1$; stabilized via `std::expm1` + Clad AD pullback on `main` commit `0dd4f49`) | $1$ (or $2k-1$ for sum of power laws) |
| **Laurent Series** | *(Not implemented in tutorial; standard CMS $H\to\gamma\gamma$ envelope member)* | $\sum_{k=1}^{N} c_k m^{-(4 + \text{step}_k)}$ | Built via `RooAddPdf` of fixed-exponent `RooPower` terms (e.g., $m^{-4}, m^{-5}, m^{-3}, \dots$) | $N-1$ |

**Order Selection & Family Pre-Filtering (`parametric_exercise.md` L481–L514, L898):**
- **Goodness-of-fit (GoF) rejection:** Candidate functions that fail to describe data sidebands/full spectrum (e.g., saturated GoF $p$-value $< 0.01$, evaluated on binned `RooDataHist`) are rejected before entering the bias study or `RooMultiPdf` envelope (`parametric_exercise.md` L898).
- **Nested-order F-test (standard CMS $H\to\gamma\gamma$ practice, implicit in choosing order $N$ per family):** Within each nested family (Bernstein, sum of exponentials, sum of power laws, Laurent), increment order $N \to N+1$ and compute $\Delta(2\text{NLL}) = 2\text{NLL}_N - 2\text{NLL}_{N+1} \sim \chi^2_{\Delta k}$ under the null hypothesis that the lower-order model is true; stop adding orders when $p(\chi^2_{\Delta k} > \Delta(2\text{NLL})) > 0.05$ (and require minimum order passing GoF).

### 2.5 Discrete Profiling Mathematics (`parametric_exercise.md` Part 5 & `src/CachingMultiPdf.cc` / `src/CachingNLL.cc`)

Based on Dauncey, Kenzie, Wardle & Davies (2015), *Handling uncertainties in background shapes: the discrete profiling method*, JINST 10 P04015 ([arXiv:1408.6865](https://arxiv.org/pdf/1408.6865.pdf)).

Let each channel $c$ have a discrete nuisance index $j_c \in \{0, \dots, M_c - 1\}$ (`RooCategory`) selecting PDF $f_{c, j_c}(m \mid \vec{\theta}_{c, j_c})$ inside a `RooMultiPdf`, with continuous background nuisance vector $\vec{\theta}_{c, j_c}$ of dimension $n_{c, j_c}$ (number of floating shape parameters).

1. **Penalized Negative Log-Likelihood (`src/CachingNLL.cc` L706–L714, `interface/RooMultiPdfCombine.h` L29, L49):**
   $$\widetilde{\text{NLL}}(\vec{\mu}, \vec{\nu}, \vec{\theta}, \vec{j}) = -\ln \mathcal{L}(\vec{\mu}, \vec{\nu}, \vec{\theta} \mid \vec{j}) + \sum_{c \in \text{MultiPdf}} c_{\text{factor}}^{(c)} \cdot K_c(j_c)$$
   where:
   - Default penalty factor `cFactor = 0.5` (`RooMultiPdf::PVAL`), adding $+0.5 \cdot K_c(j_c)$ to $\text{NLL}$ and therefore **$+1.0 \cdot K_c(j_c)$ to $2\text{NLL}$** (matching the $p$-value / Wilks correction $c = 1$ in $2\Delta\text{NLL}$ of Dauncey et al.).
   - Alternative `RooMultiPdf::AIC` sets `cFactor = 1.0`, adding $+1.0 \cdot K_c(j_c)$ to $\text{NLL}$ (**$+2.0 \cdot K_c(j_c)$ to $2\text{NLL}$**, matching the Akaike Information Criterion $\text{AIC} = 2k - 2\ln\hat{\mathcal{L}}$).
   - Arbitrary numeric values can be set via `multipdf.setCorrectionFactor(double penal)`.
   - **Critical Implementation Detail (`src/CachingMultiPdf.cc` L31–L35):** $K_c(j)$ is computed **once at `RooMultiPdf` construction time** as `pdf->getVariables()->selectByAttrib("Constant", false)->size()`. Because the observable $m$ is non-constant, $K_c(j) = n_{\text{free}}(j) + n_{\text{obs}}$ (cancels in relative $\Delta\widetilde{\text{NLL}}$ across PDFs sharing the same observable, but offsets absolute NLL when `REMOVE_CONSTANT_ZERO_POINT=1`).

2. **Envelope Profile Likelihood Ratio:**
   At each tested POI point $\vec{\mu}$, Combine profiles over both continuous nuisances $(\vec{\nu}, \vec{\theta})$ and discrete indices $\vec{j}$:
   $$\widetilde{\text{NLL}}_{\text{env}}(\vec{\mu}) = \min_{\vec{j}} \min_{\vec{\nu}, \vec{\theta}_{\vec{j}}} \widetilde{\text{NLL}}(\vec{\mu}, \vec{\nu}, \vec{\theta}_{\vec{j}}, \vec{j})$$
   $$2\Delta\widetilde{\text{NLL}}(\vec{\mu}) = 2\left[\widetilde{\text{NLL}}_{\text{env}}(\vec{\mu}) - \min_{\vec{\mu}'} \widetilde{\text{NLL}}_{\text{env}}(\vec{\mu}')\right]$$
   Graphically, $2\widetilde{\text{NLL}}_{\text{env}}(\vec{\mu})$ is the **lower envelope** of the penalized curves $2\widetilde{\text{NLL}}(\vec{\mu} \mid \vec{j})$ across all discrete PDF choices. This strictly widens (or leaves unchanged) confidence intervals whenever an alternative background function becomes competitive away from the global minimum (demonstrated in `parametric_exercise.md` L938–L950, where `pdfindex_Tag0` switches from `0` [exponential] to `1` [Chebychev] near the lower edge of `r`, flattening the scan).

### 2.6 Bias Studies, Pulls & Spurious Signal (`parametric_exercise.md` Part 4 & `plot_bias_pull.py`)

To quantify potential bias from background mis-specification, toys are thrown from truth PDF $g_{\text{truth}}$ at $r_{\text{truth}} \in \{0, 1\}$ (`-M GenerateOnly --expectSignal <r_truth> --saveToys`) and fitted back with test PDF $g_{\text{fit}}$ (or with the floating `RooMultiPdf` envelope for discrete-profiling closure).

- **Asymmetric Pull Formula (`parametric_exercise.md` L862, `plot_bias_pull.py` L38–L44):**
  $$P_k = \frac{r_{\text{truth}} - \hat{r}_k}{\sigma_{\text{fit}, k}}, \qquad \sigma_{\text{fit}, k} = \begin{cases} |r_{\text{hi}, k} - \hat{r}_k| & \text{if } r_{\text{truth}} > \hat{r}_k \\ |r_{\text{lo}, k} - \hat{r}_k| & \text{if } r_{\text{truth}} \le \hat{r}_k \end{cases}$$
  *(Contrast with `docs/part3/nonstandard.md` L531, which uses opposite sign and symmetrized error: $(\hat{r} - r_{\text{truth}}) / [0.5(\sigma_+ + \sigma_-)]$.)*
- **Bias Metric & Acceptance Threshold (`parametric_exercise.md` L885–L896):**
  The pull distribution $\{P_k\}$ is fitted with a Gaussian; its mean $b = \mu_P$ is the fractional bias relative to the total uncertainty $\sigma_{\text{fit}}$. Standard CMS acceptance thresholds (pre-specified before unblinding):
  - $|b| < 0.14 \implies \sqrt{1^2 + 0.14^2} = 1.0098$ ($< 1\%$ increase in total uncertainty if added in quadrature).
  - $|b| < 0.20 \implies \sqrt{1^2 + 0.20^2} = 1.0198$ ($< 2\%$ increase in total uncertainty).
  - If $|b|$ exceeds the threshold: either tune `RooMultiPdf::setCorrectionFactor(...)` (for discrete profiling) or add a **spurious signal** nuisance parameter (an unconstrained-at-generation, Gaussian-constrained-at-fit additive signal-shaped bias term $N_{\text{SS}} \cdot \theta_{\text{SS}}$ with $\theta_{\text{SS}} \sim \mathcal{N}(0,1)$).

### 2.7 Custom `PhysicsModel` Parameterizations, Uncertainty Breakdowns & 2D Contours

1. **Default PhysicsModel (`model_building_exercise.md` L336–L340):**
   $$M_{cp}(\mu) = \begin{cases} \mu & \text{if } p \in \text{signal (process ID } \le 0\text{)} \\ 1 & \text{if } p \in \text{background (process ID } > 0\text{)} \end{cases}$$
2. **Multi-Signal Model (`model_building_exercise.md` L360–L367; `parametric_exercise.md` L996–L1049):**
   Assigns independent POIs per process/channel regex (e.g., $M_{c,\text{ggH}} = r_{\text{ggH}}$, $M_{c,\text{VBF}} = r_{\text{VBF}}$, $M_{c,\text{bkg}} = 1$).
   - 1D profiled scan of $r_{\text{ggH}}$ treats $r_{\text{VBF}}$ as a profiled nuisance (`-P r_ggH --floatOtherPOIs 1`).
   - 2D scan (`-P r_ggH -P r_VBF`) evaluates $2\Delta\text{NLL}(r_{\text{ggH}}, r_{\text{VBF}})$ against Wilks $\chi^2_2$ quantiles: **$2.30$ for 68.27% CL ($1\sigma$)** and **$5.99$ for 95.0% CL ($2\sigma$)** (`parametric_exercise.md` L1046, `plot_2D_scan.py` L89, L93).
3. **Fraction Model (`model_building_exercise.md` L371–L400):**
   Stated physics parameterization:
   $$N_{qqH}(r, f) = r f\, N_{qqH}^0, \qquad N_{ggH}(r, f) = r(1-f)\, N_{ggH}^0$$
   *(Code actually implements `scale_qqH = (1-f)*r` and `scale_ggH = f*r`; see Section 4.)*
4. **Dimension-6 SMEFT Quadratic Model (`model_building_exercise.md` L433–L456):**
   $$\sigma(c_{Hg}) = \sigma_{\text{SM}} \left(1 + A\, c_{Hg} + B\, c_{Hg}^2\right), \qquad A = 39.54,\; B = 245.32$$
   with $M_{c, \text{ggH}}(c_{Hg}) = 1 + A c_{Hg} + B c_{Hg}^2$ and $M_{c, p} = 1$ for $p \neq \text{ggH}$.
5. **Uncertainty Breakdown via Snapshot-Frozen Scans (`parametric_exercise.md` L735–L799):**
   Freezing nuisances at **pre-fit** values shifts the best-fit $\hat{r}$ if any nuisance is pulled, invalidating quadrature subtraction. The mathematically consistent procedure freezes nuisances at their **global post-fit MLE values** $\hat{\vec{\theta}}$ (loaded via `--snapshotName MultiDimFit`):
   $$\sigma_{\text{syst}}^{\pm} = \sqrt{\left(\sigma_{\text{tot}}^{\pm}\right)^2 - \left(\sigma_{\text{stat}}^{\pm}\right)^2}, \qquad \sigma_{\text{theory}}^{\pm} = \sqrt{\left(\sigma_{\text{tot}}^{\pm}\right)^2 - \left(\sigma_{\text{freeze theory}}^{\pm}\right)^2}, \qquad \sigma_{\text{exp}}^{\pm} = \sqrt{\left(\sigma_{\text{freeze theory}}^{\pm}\right)^2 - \left(\sigma_{\text{stat}}^{\pm}\right)^2}$$
6. **Nuisance Parameter Impacts (`parametric_exercise.md` L801–L835, L1071–L1086):**
   For each nuisance $\theta_k$, find its profiled $\pm 1\sigma$ interval $[\hat{\theta}_k - \sigma_{\theta_k}^-, \hat{\theta}_k + \sigma_{\theta_k}^+]$ and compute the signed shift of the POI best fit when $\theta_k$ is fixed to each endpoint while profiling all remaining nuisances:
   $$\Delta \hat{r}_k^{\pm} = \hat{r}(\hat{\theta}_k \pm \sigma_{\theta_k}^{\pm}) - \hat{r}$$
7. **Saturated Goodness-of-Fit (`parametric_exercise.md` L481–L514):**
   Binned-only Baker-Cousins saturated likelihood ratio $q_{\text{sat}} = -2\ln\left(\mathcal{L}(\hat{\vec{\mu}}, \hat{\vec{\theta}}) / \mathcal{L}_{\text{sat}}\right)$, calibrated via frequentist/parametric toys (`-t 1000`).

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Datacard Directives & Keyword Substitution (`model_building_exercise.md`, `parametric_exercise.md`)

| Directive | Exact Syntax | Semantics & Defaults |
|---|---|---|
| **Template `shapes`** | `shapes <proc> <chan> <file.root> <nom_path> [<syst_path>]` | Supports `*` wildcards and `$PROCESS`, `$CHANNEL`, `$SYSTEMATIC`, `$MASS` (from `-m`), and arbitrary `$WORD` via `--keyword-value WORD=VALUE` (repeatable). More specific process lines override `*` lines (`htt_tt_9_13TeV.txt` L6–L8). |
| **Parametric `shapes`** | `shapes <proc> <chan> <file.root> <ws_name>:<obj_name>` | Colon separates `RooWorkspace` name and PDF/dataset name. `data_obs` maps to `RooDataSet` (unbinned) or `RooDataHist` (binned). No 5th column needed when shape systematics are parametric (`param`). |
| **`observation`** | `observation -1` (or numeric count) | `-1` instructs `text2workspace.py` to read observed yield from the `data_obs` histogram/dataset in the `shapes` file. |
| **`process` ID** | `<= 0` for signals, `> 0` for backgrounds | Multiple signals use `0, -1, -2, -3, ...` (`datacard_part6_Tag0.txt`: `ggH=0, VBF=-1, bkg_mass=1`). |
| **`rate`** | `<float>` or `-1` | `-1` reads integral from histogram template (`htt_tt_9_13TeV.txt` L16). For parametric PDFs with `{model}_norm`, total yield is `rate * {model}_norm` (so `rate = 1.0` for data-driven bkg, `rate = 138000` [$\text{pb}^{-1}$] when `{model}_norm` is $\sigma\cdot\mathcal{B}\cdot\epsilon$ in pb). |
| **`lnN`** | `<name> lnN <k> \| <k_dn>/<k_up> \| -` | Symmetric (`1.05`) or asymmetric (`0.951/1.056`) log-normal normalization uncertainty. |
| **`shape` / `shapeU`** | `<name> shape[U] <scale> \| -` | Template morphing (`<scale>` e.g. `1` or `0.5` scales nuisance width); `shape` has $\mathcal{N}(0,1)$ constraint (range `[-4,4]`), `shapeU` floats freely in `[-1,1]` without constraint. |
| **`rateParam` (free)** | `<name> rateParam <bin> <proc> <init> [<min>,<max>]` | Unconstrained linear rate multiplier; `*` wildcard allowed in `<bin>`/`<proc>`. Same `<name>` across multiple lines shares one parameter across channels/processes (e.g., `TT` + `TTT`). |
| **`rateParam` (formula)** | `<name> rateParam <bin> <proc> <formula> <arg1,arg2,...>` | Creates a `RooFormulaVar` (e.g., `@0/@1` over `WH_13TeV,WH_8TeV`). **Must be comma-separated arguments.** |
| **`param`** | `<name> param <mean> <sigma> [<min>,<max>]` | Adds a Gaussian constraint $\mathcal{N}(\text{mean}, \sigma^2)$ to an existing workspace variable (parametric shape nuisance like `nuisance_scale`) or `rateParam`. |
| **`extArg` (workspace)** | `<name> extArg <file.root>:<ws_name>[:RecycleConflictNodes]` | Imports any `RooAbsReal` (e.g., `RooSpline1D` or `RooFormulaVar`) named `<name>` from external `RooWorkspace` (`ModelTools.py` L216–L244). Supports env vars like `$CMSSW_BASE/...` via ROOT `TFile::Open`. |
| **`extArg` (literal)** | `<name> extArg <val> [[<min>,<max>] \| [const]]` | Creates a flat/constant `RooRealVar` (`ModelTools.py` L246–L269). |
| **`group`** | `<group_name> group = <np1> <np2> ...` (or `+=`) | Defines named nuisance set for `--freezeNuisanceGroups <group_name>`. |
| **`discrete`** | `<cat_name> discrete` | Registers a `RooCategory` from the input workspace into workspace `RooArgSet("discreteParams")` (`ModelTools.py` L390, L1073–L1076) so `CascadeMinimizer` profiles over it. |

### 3.2 `PhysicsModel` Architecture & API (`python/PhysicsModel.py`, `model_building_exercise.md`)

`text2workspace.py` loads `-P <module>:<instance_or_object>` (note: `text2workspace.py` L95–L99 requires an **instance** of `PhysicsModelBase`, not a class!). Custom modules outside `$CMSSW_BASE` are exposed via:
```shell
export PYTHON3PATH=${PYTHON3PATH}:${PWD}/models   # or PYTHONPATH outside CMSSW
text2workspace.py card.txt -P FractionModel:Fraction_2signals -m 125 -o ws_fraction.root
```

| Method on `PhysicsModelBase` | Contract & Behavior |
|---|---|
| `setModelBuilder(modelBuilder)` | Attaches `self.modelBuilder`, `self.DC` (`Datacard`), `self.options`. Do not override. |
| `setPhysicsOptions(physOptions)` | Receives list of strings from repeatable `--PO <opt>`. Subclassing `PhysicsModelBase_NiceSubclasses` instead lets you override `processPhysicsOptions` with strict unknown-option validation. |
| `preProcessNuisances(nuisances)` | Optional hook to edit `(name, nofloat, pdf, args, errline)` before workspace build. |
| `doParametersOfInterest()` | Creates POIs (`self.modelBuilder.doVar("name[init,min,max]")`), constants/formulas (`self.modelBuilder.factory_('expr::name("...", a, b)')`), and defines the `"POI"` set (`self.modelBuilder.doSet("POI", "p1,p2")`). |
| `getYieldScale(bin, process)` | Returns name of a `RooAbsReal` scaling `(bin, process)`, or integer `1` (unscaled) or `0` (drop process). **Called twice** during workspace build (`ModelTools.py:906` and `ShapeTools.py:124`). |
| `getChannelMask(bin)` | Returns name of `mask_<bin>` variable (default `0`, non-zero masks channel if `--channel-masks` is passed). |
| `done()` | Post-build hook executed right before `ModelConfig` serialization. |

**`multiSignalModel` (`HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel`) `--PO` Syntax (`PhysicsModel.py` L112–L189):**
- `--PO verbose`: prints factory and mapping diagnostics (sorted first automatically).
- `--PO 'map=<bin_regex>/<proc_regex>:<poi>[<init>,<min>,<max>]'`: uses Python `re.match` (anchored at start of `"<bin>/<process>"`), comma-separated patterns allowed on LHS; **last matching `map=` wins** (`PhysicsModel.py` L177–L180). Unmatched pairs default to `1`.
- `--PO 'map=...:0'` or `--PO 'turnoff=proc1,proc2'`: zeros out matching processes.
- `--PO 'map=...:exprName=expr::exprName("...",a,b)'`: inline factory expressions (colons inside expression written as `;`, replaced by `:` at L143).
- `--PO 'higgsMassRange=<lo>,<hi>'`: promotes `MH` to a floating POI in `[lo, hi]` (via `HiggsMassRangeModel` mixin).

### 3.3 RooFit / `RooWorkspace` Serialization & `{model}_norm` Mechanics

1. **Workspace Import & Naming Conventions (`ShapeTools.py` L754–L767):**
   - For every parametric PDF `oname` loaded from an input workspace, `ShapeBuilder.getPdf()` automatically searches the same workspace for `normname = f"{oname}_norm"`.
   - If found, Combine renames it internally to `shape{S|B}_{process}_{channel}__norm` and multiplies it into `ProcessNormalization` / `RooProduct` alongside the datacard `rate` and any `lnN`/`rateParam`/POI modifiers.
   - Any non-constant variable inside the imported signal PDF that is **not** declared constant via `.setConstant(True)` prior to `w.Write()` will **float freely** in the final data fit (`parametric_exercise.md` L168–L173).
   - Conversely, parametric shape nuisances (`nuisance_scale`, `nuisance_smear`) are set constant during the MC signal fit (`eta.setConstant(True)`), then **unfrozen and constrained** by `text2workspace.py` when it processes `nuisance_scale param 0.0 1.0`.
   - Background parameters (`alpha`, `poly_1..4`, `pow_1`) and `{bkg_model}_norm` are deliberately left **non-constant** (`setConstant(False)`) so they float freely in the data fit.
2. **`RooMultiPdf` Packaging (`construct_models_multipdf_part5.py` L66–L102):**
   - Instantiate `RooCategory("pdfindex_Tag0", ...)` (empty; `RooMultiPdf` constructor automatically defines category states `_pdf0`, `_pdf1`, ... matching the insertion order in `RooArgList`).
   - Instantiate `RooMultiPdf("multipdf_Tag0", ..., cat, models)` and `RooRealVar("multipdf_Tag0_norm", ..., N_init, 0, 3*N_init)`.
   - Import `data_hist`, `cat`, `norm`, `multipdf` into `workspace_bkg`. Declare `pdfindex_Tag0 discrete` in the datacard.
3. **`text2workspace.py` Debugging & Utility Flags (`scripts/text2workspace.py`, `DatacardParser.py`):**
   - `--dump-datacard`: prints parsed `Datacard` Python structure and exits.
   - `--just-check-physics-model`: validates `PhysicsModel` without writing workspace.
   - `--remove-multipdf`: replaces each `RooMultiPdf` with its currently active sub-PDF and drops `discreteParams` (useful for freezing an envelope into a single-PDF workspace for `FitDiagnostics` or debugging).
   - `--keyword-value WORD=VALUE`: substitutes `$WORD` across datacard paths/names.
   - `--channel-masks`: injects `mask_<bin>` variables for channel masking.
   - `-v <level>` (`>=3` enables RooFit `WARNING`; `>=7` prints every `RooWorkspace::factory(...)` statement).
   - Post-build inspection: `root -l ws.root` → `w->Print("v")`, `w->var("r")->Print("v")`, `w->pdf("model_s")->getPdf("Tag0")`, `w->loadSnapshot("MultiDimFit")`.

### 3.4 Combine CLI Flags, `--X-rtd` Runtime Defines & Output Schemas

| Workflow Step | Exact Command / Flag | Default / Behavior & Output Schema |
|---|---|---|
| **Best Fit + Snapshot** | `combine -M MultiDimFit ws.root -m 125 --freezeParameters MH --saveWorkspace -n .bestfit [--saveSpecifiedNuis np1,np2]` | Writes `higgsCombine<name>.MultiDimFit.mH<m>.root` containing `limit` TTree + `RooWorkspace w` with snapshot `"MultiDimFit"` (vs. pre-fit `"clean"`). |
| **68% CL Intervals** | `combine -M MultiDimFit ... --algo singles` | Writes 3 entries per fit/toy into `limit` TTree: `0` = best fit (`quantileExpected == -1`), `1` = lower bound, `2` = upper bound. |
| **1D / 2D Profile Scan** | `combine -M MultiDimFit ... --algo grid --points <N> -P <poi1> [-P <poi2>] [--floatOtherPOIs 1] [--saveInactivePOI 1] --setParameterRanges p1=lo,hi:p2=lo,hi` | Writes `limit` TTree with POI branches, `deltaNLL`, `quantileExpected`, and optional inactive POIs / `--saveSpecifiedIndex <cat>` / `--saveNLL` (`nll`, `nll0`). Note: multiple parameter ranges separated by `:`. |
| **Stat / Syst Breakdown** | Step 1: `--saveWorkspace`; Step 2: pass `higgsCombine*.root` with `--snapshotName MultiDimFit --freezeParameters MH,allConstrainedNuisances` (or `--freezeNuisanceGroups theory`, or `rgx{nuisance_.*}`) | Feed main + frozen scan files into `plot1DScan.py main.root --others frozen.root:"Label":color --breakdown theory,exp,stat`. |
| **Goodness of Fit** | `combine -M GoodnessOfFit binned.root --algo saturated -m 125 [-t 1000]` | Requires binned `RooDataHist` **and at least 1 nuisance parameter**. Collect via `combineTool.py -M CollectGoodnessOfFit` → `gof.json` → `plotGof.py`. |
| **Toy Bias Studies** | `combine -M GenerateOnly truth.root -m 125 -t 1000 --expectSignal <0\|1> --saveToys` then `combine -M MultiDimFit fit.root -t 1000 --toysFile <gen.root> --algo singles` | With `RooMultiPdf`: generate with `--setParameters pdfindex_Tag0=i --freezeParameters pdfindex_Tag0` (plus `--toysFrequentist` in real analyses); fit either fixed (`=j`, frozen) or floating (discrete profiling). Default seed `123456`. |
| **Discrete Profiling Fit** | `--cminDefaultMinimizerStrategy 0 --saveSpecifiedIndex pdfindex_Tag0` | Strategy `0` disables HESSE (which fails on discrete parameters / flat inactive-PDF parameters). |
| **Discrete Loop Controls** | `--cminDiscreteMinTol <tol>` (default `0.001`), `--cminRunAllDiscreteCombinations` (default off) | Default (`runShortCombinations=true`): iterative coordinate-descent up to `15` trips until `|ΔNLL| < discreteMinTol`. With `--cminRunAllDiscreteCombinations`: 3-mode orthogonal → prune (`ΔNLL > 5`) → Cartesian search (`CascadeMinimizer.cc` L464–L705). |
| **Discrete `--X-rtd` Defines** | `--X-rtd MINIMIZER_freezeDisassociatedParams` (default `0`)<br>`--X-rtd MINIMIZER_multiMin_maskChannels={1,2}` (default `0`)<br>`--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` (default `0`)<br>`--X-rtd MINIMIZER_skipDiscreteIterations` (default `0`) | `freezeDisassociatedParams`: freezes parameters of inactive PDFs during minimization (and runs a final full pass at L491). `maskChannels=1`: masks non-discrete channels during index scan; `=2`: masks all channels except the currently scanned index (**requires `freezeDisassociatedParams` to take effect**, L519!). `REMOVE_CONSTANT_ZERO_POINT=1`: disables zero-point subtraction in `CachingNLL` so absolute `2*(deltaNLL+nll+nll0)` across fixed PDFs aligns with the envelope. |
| **Correlations w/ MultiPdf** | `combine -M MultiDimFit ... --cminDefaultMinimizerStrategy 0 --robustHesse 1 --robustHesseSave 1 --saveFitResult` | Replaces `FitDiagnostics` (incompatible with `RooMultiPdf`). Writes `robustHesse<name>.root` containing `TH2` `h_correlation` with labeled bins for all floating parameters. |
| **Impacts** | `combineTool.py -M Impacts -d ws.root -m 125 --robustFit 1 [--cminDefaultMinimizerStrategy 0] [-P p1 -P p2] --doInitialFit` → `--doFits` → `-o impacts.json` → `plotImpacts.py -i impacts.json -o out [--POI p1] [--summary]` | 4-stage CombineHarvester workflow. `--summary` adds a summary page (`parametric_exercise.md` L834). |
| **Combining Cards** | `combineCards.py [alias1=]card1.txt [alias2=]card2.txt > combined.txt` | **Omitting `alias=` auto-renames channels to `ch1`, `ch2`, ...** (`parametric_exercise.md` L987 vs. L1002). |

### 3.5 Evolution: `v10.3.1 -> v11.1.0 -> main` Delta

| Version / Commit / PR | Change Affecting Model Building & Parametric Workflows |
|---|---|
| **`v10.3.2`–`v10.5.1`** (PRs #1166, #1192, #1209, #1217, #1221, #1224, #1227, #1234) | Clamping for `RooRealVar` values (#1166); `ShapeBuilder` caching fix (#1192); runtime error when CLI `--setParameters` puts a parameter outside its range (#1209); `doEval()` for `ProcessNormalization` (#1221) and `RooListProxy` fixes for RooFit computation graphs/AD (#1224); `RooParametricHist` codegen (#1217); `RooMultiPdf` CI test enabled on CMSSW 16 (#1227). |
| **`v10.6.0`–`v10.6.1`** (PRs #1238, #1243, #1245) | Drops unused systematic lines when combining cards (#1238); replaces deprecated `RooRealVar::removeRange()` with `removeMin()/removeMax()` (#1243, visible in `PhysicsModel.py:105-106`); adds `--expand-keywords` option (#1245). |
| **`v11.0.0`** (PR #1262, 2026-07-24) | Targets CMSSW 16_0_0 / ROOT 6.36.07; adds Pixi installation support. |
| **`v11.1.0`** (PRs #1250, #1253, #1268, #1269, 2026-09-28) | **`RooMultiPdf` upstreaming guard (`RooMultiPdfCombine.h`):** delegates to ROOT's built-in `<RooMultiPdf.h>` for `ROOT >= 6.37.00` (6.38 dev cycle), keeping Combine's copy only for older ROOT. **`RooBernsteinFast<N>` schema evolution (#1250):** inherits directly from `RooBernstein`, prepends explicit $c_0 = 1.0$, migrates v1 workspaces via `ioStreamerPass2()` reflection. **`RooDoubleCBFast` numerical fix (#1253):** rearranges left/right tail integrals for stability near $n_1, n_2 \to 1$. **Discrete profiling docs (#1268):** documents iterative coordinate-descent discrete profiling loop. |
| **`v11.1.0 -> main`** (Oct–Nov 2026) | **`be2bae8`:** fixes syntax error (extra closing `)`) in `data/tutorials/parametric_exercise/systematics.py` L29–L30. **`0dd4f49`, `5d2c0c1`, `9e1dc32`:** adds RooFit codegen/AD support for `RooPower` and fixes a pre-existing $1/|c|$ divergence at $c=-1$ in `RooPower::analyticalIntegral` via `std::expm1` + custom Clad pullback for $1/|c+1|^2$. **`6a51736`:** schema evolution for `RooDoubleCBFast`. **`c3a8df2`, `3e5668a`, `f5895f9`:** keeps `pdfindex` categories constant while `RooMinimizer` runs, fixes freeze/unfreeze logic for disassociated parameters, and forces minimizer rebuild on the final floating pass for non-default (RooFit/AD) NLL backends. **`2105aa3`:** documents `STXStoEFTModel` and `STXStoSMEFTModel` (`docs/part2/hstxsmodels.md`). **`170831c`:** documents `shapeU`. **`290c340`:** removes `>1000`-char factory warning in `ModelTools`. **`1f85345`:** fixes `Datacard.renameNuisanceParameter` crash on tuple entries. |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 Direct Bugs & Traps Inside the Official Tutorials Themselves

1. **Double `doSet("POI", ...)` Overwrite Bug (`model_building_exercise.md` L391–L392 & shipped `FractionModel.py` L11–L12):**
   ```python
   self.modelBuilder.doSet("POI", ",".join(["f"]))
   self.modelBuilder.doSet("POI", ",".join(["r"]))
   ```
   `ModelTools.py:124` calls `self.out.defineSet(name, vars)` on a raw `ROOT.RooWorkspace` with default `extend=kFALSE`. Calling `doSet("POI", ...)` twice **does not append**—it overwrites/replaces the `"POI"` set (or emits a RooWorkspace duplicate-set error), silently losing `f` from the POI set. It must be a single call: `self.modelBuilder.doSet("POI", "f,r")`.
2. **Inverted Formula vs. Implementation in `FractionModel` (`model_building_exercise.md` L374 vs. L386–L387):**
   The prose equation states $N_{qqH}(r,f) = rf N_{qqH},\; N_{ggH}(r,f) = r(1-f)N_{ggH}$, while the code writes `scale_qqH = "(1-@0)*@1"` and `scale_ggH = "@0*@1"` (swapping $f$ and $1-f$).
3. **Broken `rateParam` Formula Example (`model_building_exercise.md` L226–L228):**
   ```
   rate_A rateParam *  process_A
   ratio_BtoA param 1 1
   rate_B rateParam *  process_B  @0*@1 rate_A*ratio
   ```
   Three simultaneous syntax bugs: `rate_A` omits its initial value (`1`), arguments use `*` instead of comma (`rate_A,ratio_BtoA`), and `ratio` does not match the parameter name `ratio_BtoA`.
4. **Mixed Tabs/Spaces & Default `mH120` Mass Mismatch (`model_building_exercise.md` L445–L449, L463–L469):**
   `SMEFT_chg` in the markdown mixes tabs and spaces (Python 3 `TabError` if copy-pasted; fixed in `models/EFT_simple.py`). Then `text2workspace.py ... -m 125 -o ws_chg.root` is followed by `combine -M MultiDimFit ... -d ws_chg.root` **without `-m 125`**, causing Combine to silently default to `mH = 120` and write `higgsCombineTest.MultiDimFit.mH120.root` (L469)!
5. **`multiSignalModel` Documentation Typos in Both Tutorials:**
   - `model_building_exercise.md` L362 claims "wildcard `*` are allowed", whereas `multiSignalModel` uses Python **regular expressions** (`re.match`, requiring `.*`, as actually used on L365).
   - `parametric_exercise.md` L1000 writes `map=category/process/POI[default,min,max]` (slash before POI), whereas the actual parser (`PhysicsModel.py:136`) requires a **colon**: `map=.*/ggH:r_ggH[1,0,2]`.
6. **Shipped Syntax Error in `systematics.py` (`v11.1.0` L29–L30):**
   Uncommenting the exercise block in `data/tutorials/parametric_exercise/systematics.py` produces a `SyntaxError` from a stray extra `)` (`ROOT.RooArgSet(mass, weight), "", "weight" ) )`), only fixed post-`v11.1.0` on `main` (`be2bae8`).
7. **Silent Channel Renaming by `combineCards.py` (`parametric_exercise.md` L987 vs. L1002–L1013):**
   Running `combineCards.py datacard_part6_Tag0.txt datacard_part6_Tag1.txt` without explicit `Tag0=... Tag1=...` prefixes silently renames the categories to `ch1` and `ch2`! Any downstream `--PO 'map=Tag0/...'` or `--channel-masks` targeting `Tag0` silently fails to match. Also note `Will scale ch1/ggH by r_ggH` prints **twice** per `(bin, process)` because `getYieldScale` is invoked in both `ModelTools.py:906` and `ShapeTools.py:124`.

### 4.2 `RooMultiPdf` & Discrete Profiling Pitfalls

1. **Penalty Degree-of-Freedom Count Is Frozen at Construction Time AND Includes Observables (`src/CachingMultiPdf.cc` L31–L35):**
   `RooMultiPdf` computes `nonConstVariables->size()` once in its constructor and stores it in immutable `RooConstVar("const" + pdf->GetName())`. Consequence:
   - The observable (`CMS_hgg_mass`) is non-constant, so $K_c(j) = n_{\text{free}}(j) + n_{\text{obs}}$ (cancels across same-observable PDFs, but shifts absolute NLL under `REMOVE_CONSTANT_ZERO_POINT=1`).
   - Freezing/unfreezing a PDF's shape parameter *after* constructing `RooMultiPdf` (or at `combine` runtime via `--freezeParameters`) **never updates the penalty**.
2. **`MINIMIZER_multiMin_maskChannels` Silently Ignored Without `MINIMIZER_freezeDisassociatedParams` (`src/CascadeMinimizer.cc` L518–L519):**
   `maskChannels` is gated by `freezeDisassParams ? runtimedef::get(...) : 0`. Passing `--X-rtd MINIMIZER_multiMin_maskChannels=2` alone does **nothing** without warning.
3. **`--cminRunAllDiscreteCombinations` Does NOT Run All Combinations (`src/CascadeMinimizer.cc` L523–L528, L678–L704):**
   For $>1$ discrete index, Mode 1 silently prunes any index choice whose NLL exceeds `minimumNLL + 5` (hardcoded `double maxDeviation = 5; // FIXME this should be made configurable!`, i.e. $2\Delta\text{NLL} > 10$) before Mode 2 runs the Cartesian product. In strongly correlated multi-category fits, a globally optimal combination could theoretically be pruned prematurely.
4. **HESSE / MINOS / `FitDiagnostics` / Bayesian Incompatibilities:**
   - Default minimizer strategy `1` runs HESSE, which breaks on discrete indices and flat parameters of inactive PDFs (`parametric_exercise.md` L928; `nonstandard.md` L522). Users **must** pass `--cminDefaultMinimizerStrategy 0`.
   - `MINOS` is blind to discrete nuisances (`nonstandard.md` L544) and underestimates uncertainties whenever the envelope switches functions away from the minimum; only likelihood scans (`--algo grid`) and limits profile the discrete index across $\mu$.
   - `FitDiagnostics` is incompatible with `RooMultiPdf` (`parametric_exercise.md` L1051); users must switch to `MultiDimFit --robustHesse 1 --robustHesseSave 1` to extract covariance/correlation matrices.
   - Bayesian methods (`MarkovChainMC`, `BayesianSimple`) do **not** properly handle discrete nuisances (`nonstandard.md` L544).
   - Inside `multipleMinimize()` (`CascadeMinimizer.cc` L534–L538), Combine secretly overrides `MINIMIZER_no_analytic = 1` and `DefaultStrategy(0)` for the duration of the discrete loop, restoring them afterward.

### 4.3 RooFit, Parametric & Workspace Numerical Traps

1. **Five Power-Law Classes in Combine, Yet Tutorial Uses Slow `RooGenericPdf`:**
   Combine ships `RooPower` (`HGGRooPdfs.h`), `RooPowerLaw` (`HWWLVJJRooPdfs.h`), `RooPowerLawPdf` (`HMuMuRooPdfs.h`), `RooPowerExpPdf`, and `RooPowerFunction`—yet `parametric_exercise.md` (`part4`/`part5`/`part6`) builds its power law via `RooGenericPdf("TMath::Power(@0,@1)", ...)`, which lacks an analytical integral and forces numerical quadrature at every likelihood evaluation. Meanwhile, `RooPower` itself had a $1/|c|$ numerical divergence at $c=-1$ until `main` commit `0dd4f49` (Oct 2026)!
2. **Unconstrained `RooChebychev` Negativity Trap:**
   The tutorial initializes 4th-order `RooChebychev` coefficients in `[-4, 4]` (`construct_models_bias_study_part4.py` L44–L51). Unlike `RooBernstein` / `RooBernsteinFast<N>` with non-negative coefficients $c_k \ge 0$, Chebychev polynomials can dip negative inside $[100, 180]\text{ GeV}$ during minimization or toy generation, triggering RooFit negative-PDF penalties / fit failures.
3. **`RooSpline1D` Unclamped Out-of-Range Crash (`src/RooSpline1D.cc` L89, `model_building_exercise.md` L297):**
   `RooSpline1D::evaluate()` calls `interp_->Eval(xvar_)` with zero bounds check. Importing YR4 cross-section splines via `extArg` introduces `MH` into the workspace; if the user forgets `--freezeParameters MH` (or scans `MH` outside the spline knot domain), GSL interpolation fails/returns NaN.
4. **Silent Failure to Freeze Signal Shape Parameters:**
   Forgetting `dMH.setConstant(True); sigma.setConstant(True)` before `w_sig.Write()` causes signal peak position and width to float freely in the final data fit, completely destroying sensitivity without any Combine warning.
5. **Double-`fitTo` Idiom & `SumW2Error(True)` Warning (`parametric_exercise.md` L602–L604):**
   The tutorial literally runs `gaus.fitTo(...)` **twice in a row** ("second time from the best-fit of first run to obtain more reliable results")—a stark symptom of RooFit/Minuit convergence fragility. Furthermore, `SumW2Error(True)` corrects covariance matrices for weighted MC, *not* the MLE point estimates, and is unnecessarily passed even on unweighted data in `part4`/`part5`/`part6`.
6. **`GoodnessOfFit` Zero-Nuisance Crash & Unbinned Incompatibility (`parametric_exercise.md` L482–L490):**
   Combine's `GoodnessOfFit` cannot run on an unbinned `RooDataSet` and **fails if the model has zero nuisance parameters**, forcing the tutorial to append a fake `lumi_13TeV lnN 1.01 -` line just to make `GoodnessOfFit` execute.
7. **Brittle Toy Output Parsing in `plot_bias_pull.py` (L25–L51):**
   Reads `MultiDimFit --algo singles` entries via hardcoded `t.GetEntry(i_toy * 3 + {0,1,2})`. If any single toy fails to produce all 3 rows, every subsequent toy is misaligned. Worse, when `sigma == 0` (Minos boundary failure), it substitutes `sigma_values.mean()`, which evaluates to `NaN` if the failure occurs on `i_toy == 0`.
8. **`data.numEntries()` vs. `data.sumEntries()` (`construct_models_part1.py` L171):**
   Background `*_norm` is initialized to `data.numEntries()` (unweighted count) instead of `data.sumEntries()`; safe only when all data weights equal 1.
9. **Historical Context — Why `RooBernsteinFast` & `RooMultiPdf` Look Like This:**
   Both classes originated in Run 1 CMS $H\to\gamma\gamma$ (2012–2014) when RooFit's `RooBernstein` was too slow and had no discrete profiling mechanism. Decades later in `v11.1.0`, `RooBernsteinFast<N>` has been refactored into a thin schema-evolution wrapper around `RooBernstein` using private-member `TClass` offset reflection (`ioStreamerPass2`), and `RooMultiPdf` has finally been upstreamed into ROOT 6.38 (`ROOT_VERSION(6,37,00)`), leaving Combine with `#if ROOT_VERSION_CODE` dual maintenance.

### 4.4 Items Recommended for Source-Code Double-Checking (Cross-Worker Verification)

1. Verify `ModelTools.py:doSet` + `RooWorkspace::defineSet` exact runtime behavior on `FractionModel.py` (whether `f` is silently dropped or an error is printed while continuing, and how `ModelConfig::SetParametersOfInterest` behaves).
2. Verify `GoodnessOfFit.cc` exact crash/error path when `nuisances` is empty (why the tutorial had to add a dummy `lumi_13TeV lnN 1.01 -`).
3. Verify `CascadeMinimizer::iterativeMinimize()` (lines 720–850 of `src/CascadeMinimizer.cc`) for exact freezing/unfreezing order of POIs vs. shared nuisances and how `main` commits `c3a8df2`, `3e5668a`, `f5895f9` alter discrete profiling on RooFit codegen/AD backends.
4. Verify `ShapeTools.py` handling of `{model}_norm` when the same parametric PDF object is reused across multiple channels (the `norm_rename_map` cache at `ShapeTools.py:758–767`).
5. Verify `RooDoubleCBFast` vs. `RooCrystalBall` (ROOT's upstream class) and `RooPower` `main` commit `0dd4f49` `std::expm1` formula for $c \to -1$.

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Conceptualize & Execute These Workflows

1. **Template + PhysicsModel Workflow (2024 Tutorial):**
   - Start from per-category histograms (`TH1`) organized by `$CHANNEL/$PROCESS` + `$PROCESS_$SYSTEMATIC{Up,Down}`.
   - Combine signal regions (SRs) and control regions (CRs) via `combineCards.py alias=card.txt ...`.
   - Link CR and SR background normalizations with shared `rateParam`s (optionally constrained via `param` or linked by transfer-factor ratios `@0*@1`), and pull external mass-dependent theory splines via `extArg`.
   - Swap interpretations without regenerating datacards by compiling the same card with different `-P` `PhysicsModel`s (`defaultModel`, `multiSignalModel`, custom ratio/fraction models, quadratic SMEFT models).
2. **Parametric + Discrete Profiling Workflow (2023 $H\to\gamma\gamma$ Tutorial):**
   - **Stage 1 (Signal MC → Parametric Workspace):** Fit analytic peak shapes (Gaussian / `RooDoubleCBFast` / sum of Gaussians) to nominal and $\pm 1\sigma$ systematic MC trees; extract relative mean/width shifts $(\kappa_{\text{scale}}, \kappa_{\text{smear}})$ and $\ln\text{N}$ yield variations; bake scale/smear nuisances into `RooFormulaVar`s; compute $\epsilon_{ij}$; package `model_*` + `model_*_norm` (`RooProduct`) with all MC shape parameters frozen; write `workspace_sig.root`.
   - **Stage 2 (Data Sidebands → Background MultiPdf Workspace):** Fit candidate analytic families (`RooExponential`, `RooBernsteinFast`/`RooChebychev`, `RooPower`, Laurent) to blinded mass sidebands (`loSB,hiSB`); prune bad families via GoF and higher orders via F-test; wrap survivors into `RooMultiPdf` keyed by `RooCategory` `pdfindex_<cat>`, attach floating `*_norm`, convert data to fine `RooDataHist` (for speed & GoF) or keep `RooDataSet` (unbinned), write `workspace_bkg.root`.
   - **Stage 3 (Datacard Glue & Compilation):** Wire `workspace_sig.root` and `workspace_bkg.root` together via `shapes` lines, `rate = <lumi>` for signal and `1.0` for background, `lnN`, `param`, `group`, and `discrete` directives; combine categories with `combineCards.py`; compile via `text2workspace.py`.
   - **Stage 4 (Validation & Extraction):** Run binned saturated GoF, bias studies (`GenerateOnly` → `MultiDimFit --algo singles` across truth/fit pairs or floating envelope), likelihood scans (1D/2D), snapshot-frozen uncertainty breakdowns (`--breakdown`), `Impacts`, and `robustHesse` correlation matrices.

### 5.2 Conventions Physicists Expect to Feel Familiar

- Declarative datacard blocks (`shapes`, `bin`/`observation`, `process`/`rate`, `lnN`/`shape`/`rateParam`/`param`/`extArg`/`group`/`discrete`) with process ID $\le 0$ for signal and $> 0$ for background.
- Separation of signal expectation into $\sigma \cdot \mathcal{B} \cdot \epsilon \cdot \mathcal{L}$ and data-driven background with floating normalization.
- One-flag switching between Asimov (`-t -1`), toys (`-t N`), frozen groups (`--freezeNuisanceGroups`), regex freezing (`rgx{...}`, `allConstrainedNuisances`), and multi-POI profiling (`-P poi --floatOtherPOIs 1`).
- Standard diagnostic outputs: 1D/2D $-2\Delta\ln\mathcal{L}$ scans with stat/syst breakdowns, ranked pull+impact plots (`plotImpacts.py`), saturated GoF toy $p$-values, and Gaussian-fitted bias pull histograms with the $0.14$ / $0.20$ thresholds.

### 5.3 Severe Ergonomic Pain & Boilerplate in Combine + PyROOT + `RooWorkspace`

1. **Extreme Imperative PyROOT Boilerplate & Keyword Collisions:** Building a trivial 2-category, 2-signal, 3-background-PDF parametric model (`construct_models_part6.py`) requires **305 lines of repetitive imperative PyROOT** managing Python dicts solely to prevent ROOT garbage-collection segfaults, calling `getattr(w, "import")(obj)` everywhere because `import` is a Python reserved word, and manually writing out `RooArgList`, `RooArgSet`, `RooFormulaVar("@0*(1+0.045*@1)", ...)` with positional `@0/@1/@2` indices prone to silent off-by-one wiring errors.
2. **Fragmented Four-Layer State Machine:** A single model's truth is smeared across (a) Python builder scripts (initial values, bounds, `setConstant` flags, `cFactor`), (b) serialized binary input `RooWorkspace`s (invisible without launching ROOT), (c) text datacards (`rate`, `param`, `discrete`, `lnN`, `group`), and (d) runtime CLI flags (`--freezeParameters MH`, `--cminDefaultMinimizerStrategy 0`, `--X-rtd ...`). A single inconsistency—forgetting `setConstant(True)` in Python, forgetting `-m 125` on CLI, omitting `Tag0=` in `combineCards.py`, or forgetting `--snapshotName MultiDimFit` in a stat-only scan—**silently produces wrong physics results**.
3. **Magic String Suffix Contracts:** Combine discovers parametric normalizations strictly by matching `{pdf_name}_norm` inside the workspace, couples `param` datacard lines to workspace `RooRealVar`s strictly by exact string name, and binds `discrete` lines strictly to `RooCategory` names. Typos fail late or silently turn nuisances into disconnected variables.
4. **Opaque Expert-Only Incantations for Discrete Profiling:** Running a multi-category discrete-profiled fit cleanly requires memorizing a fragile combination of flags (`--cminDefaultMinimizerStrategy 0`, `--X-rtd MINIMIZER_freezeDisassociatedParams`, `--X-rtd MINIMIZER_multiMin_maskChannels=2`, `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1`, `--saveSpecifiedIndex`), abandoning `FitDiagnostics` in favor of `MultiDimFit --robustHesse 1 --robustHesseSave 1`, and avoiding `MINOS` and Bayesian methods altogether.
5. **Ad-Hoc Post-Processing & Fragile TTree Schemas:** Plotting a 2D likelihood contour requires 140 lines of custom `scipy.interpolate.griddata` + `TProfile2D` hacking (`plot_2D_scan.py`); plotting bias pulls requires brittle `i_toy * 3` TTree indexing (`plot_bias_pull.py`); plotting a prefit/postfit overlay over mass sidebands requires a bizarre invisible-marker dummy `plotOn(..., MarkerColor(0), LineColor(0))` trick just to get RooFit's `NormRange` scaling right (`construct_models_part1.py` L155–L161).
6. **Custom PhysicsModel Fragility:** Writing a 2-line quadratic scaling (`EFT_simple.py`) requires creating a standalone Python module, wiring `PYTHON3PATH`, subclassing `PhysicsModel`, manually invoking RooFit factory string mini-language (`expr::...`), remembering to pass an *instance* (not class) to `-P`, and avoiding `doSet("POI", ...)` overwrite traps.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

| Feature / Method / Construct | Combine `v11.1.0` (+`main`) Behavior | `combine-fit` `v0.3.2` Status | Nuances & Notes |
|---|---|---|---|
| **Template `shapes` (`TH1`, `$PROCESS`, `$CHANNEL`, `$SYSTEMATIC`)** | Full support including wildcard `*`, per-process overrides, `TDirectory` paths, and `FAKE` counting shapes. | **Covered** | Read natively without ROOT via `hep-root`; validates bin counts and missing nominal/Up/Down histograms. |
| **`$MASS` & Custom `$WORD` (`--keyword-value`)** | `-m <mass>` substitutes `$MASS`; `--keyword-value WORD=VALUE` substitutes custom `$WORD`; `v10.6.0` adds `--expand-keywords`. | **Partial** | `-m` / `$MASS` is covered (`combine-fit load` & `combine-fit combine -m`, matching float formatting). Custom `--keyword-value` is not implemented. |
| **Multi-channel combination (`combineCards.py` / multi-bin cards)** | `combineCards.py` merges cards into one multi-channel card (auto-renaming to `ch1, ch2` unless aliased). | **Partial** | Multi-channel datacards are fully read and fitted, but `combine-fit` has no card-merging CLI equivalent to `combineCards.py`. |
| **Rate systematics (`lnN`, `lnU`, `gmN`) & shape systematics (`shape`, `shapeN`, `shapeU`, `shape?`)** | Full template morphing + normalization uncertainties; `shapeU` documented on `main`. | **Covered** | All listed types (`lnN` sym/asym, `lnU`, `gmN`, `shape`, `shapeN`, `shapeU`, `shape?`) are parsed and modeled with Combine's exact interpolation. |
| **`rateParam` (free, bounded, shared across CR/SR, formulas)** | Free/bounded linear multipliers, shared across bins/processes, `RooFormulaVar` expressions (`@0*@1`, `@0/@1`), and `param`-constrained `rateParam`s. | **Covered** | Both numeric/ranged and formula `rateParam`s, shared names, and `param` constraints are implemented (with extra safety checks rejecting Combine's silent bugs like double-scaling or duplicate formulas). |
| **`extArg` (literal value / range / `[const]`)** | Creates flat/constant `RooRealVar` in workspace. | **Covered** | Floating, ranged, and `[const]` literal `extArg`s are implemented. |
| **`extArg` (external `RooWorkspace` import, e.g., `RooSpline1D`)** | Imports arbitrary `RooAbsReal` (splines, formulas, variables) from `file.root:wsname[:RecycleConflictNodes]`. | **Missing** | `combine-fit` does not read external `RooWorkspace` objects or evaluate `RooSpline1D`/`RooSplineND`. |
| **`group` & `--freezeNuisanceGroups` / `rgx{...}` / `allConstrainedNuisances`** | Datacard `group =`/`+=`; CLI freezing by group, regex, or `allConstrainedNuisances`. | **Partial** | `group` (`=`, `+=`) is parsed in datacards; `--freezeParameters` supports explicit parameter names only—`allConstrainedNuisances`, `rgx{...}`, `var{...}`, `autoMCStats` bin params, and `--freezeNuisanceGroups` are not supported yet. |
| **Custom `PhysicsModel` (`-P`, `--PO`, `multiSignalModel`, Fraction, SMEFT)** | Pluggable Python `PhysicsModelBase` subclasses defining multiple POIs and arbitrary `RooFormulaVar` yield scalings (`M_cp(μ)`). | **Missing** | Single signal strength `r >= 0` only; `-P` physics models, multi-POI models, and negative `r` are explicitly unsupported (`combine_fit_baseline.md` L159). |
| **Parametric signal & background PDFs (`RooGaussian`, `RooDoubleCBFast`, `RooAddPdf`, `RooExponential`, `RooChebychev`, `RooBernsteinFast`, `RooPower`, `RooGenericPdf`)** | Arbitrary analytic PDFs loaded from `RooWorkspace` with `{model}_norm` automatic discovery and parametric shape nuisances (`param` inside `RooFormulaVar`). | **Missing** | `combine-fit` is template/counting-only (though `validate` inspects `RooWorkspace` yields via `hep-root` for `ValidateDatacards.py` parity). No parametric PDF evaluation, no analytic/numerical PDF integration, no `{model}_norm` runtime model. |
| **Unbinned Extended Maximum Likelihood (`RooDataSet`)** | Automatic unbinned EML whenever `data_obs` is a `RooDataSet`; switches to binned EML for `RooDataHist`. | **Missing** | Binned Poisson / counting likelihood only; no unbinned event-by-event likelihood. |
| **Discrete Profiling (`RooMultiPdf`, `RooCategory`, `discrete` directive)** | Penalized NLL (`cFactor` default `0.5` = `+1.0` in `2ΔNLL`, or `AIC` `1.0`), iterative coordinate-descent / 3-mode pruning discrete minimization, `--saveSpecifiedIndex`, `--X-rtd MINIMIZER_freezeDisassociatedParams`, `maskChannels`, `REMOVE_CONSTANT_ZERO_POINT`. | **Missing** | Explicitly listed as "Not yet: discrete profiling" (`combine_fit_baseline.md` L597). |
| **`MultiDimFit` (`none`, `singles`, `grid` 1D & 2D)** | Best fit, 68% intervals, 1D/2D profile scans with `--floatOtherPOIs`, `--saveInactivePOI`, `--saveWorkspace`, `--snapshotName`, `--saveNLL`. | **Partial** | `none`, `singles`, and 1D `grid` on single POI `r >= 0` are covered (`combine-fit combine -M MultiDimFit`). 2D scans, multi-POI profiling, `--saveWorkspace`/`--snapshotName`, `--saveNLL`, and `--saveSpecifiedNuis`/`--saveSpecifiedIndex` are missing. |
| **Snapshot-based Uncertainty Breakdown (`--snapshotName` + `plot1DScan.py --breakdown`)** | Saves post-fit workspace snapshot, freezes nuisance subsets at post-fit MLE, subtracts 1D scan intervals in quadrature. | **Missing** | No workspace snapshot save/load or automated stat/syst/theory breakdown scan command. |
| **Goodness-of-Fit (`--algo saturated`, toys)** | Binned-only saturated GoF (+ KS/AD), requires $\ge 1$ nuisance in Combine, calibrated with `-t N [--toysFrequentist]`. | **Covered** *(with divergence)* | Saturated GoF with `-t N --toysFrequentist` is covered (`combine-fit combine -M GoodnessOfFit --algo saturated`, plus analytic saturated $\chi^2$ in `diagnostics`). KS/AD and non-frequentist `-t N` are missing; `combine-fit` does not require a dummy nuisance. |
| **Toy Generation & Bias Studies (`-M GenerateOnly`, `--saveToys`, `--toysFile`)** | Standalone toy generation (`GenerateOnly`), saved `RooDataSet`s in `toys/`, cross-model fitting for bias/pull studies. | **Missing** | `--saveToys`, `-M GenerateOnly`, and `--toysFile` are not implemented (`combine_fit_baseline.md` L381, L421). |
| **Impacts (`combineTool.py -M Impacts` + `plotImpacts.py`)** | 4-stage external `CombineHarvester` wrapper (`--doInitialFit`, `--doFits`, collect JSON, plot PDF). | **Covered** *(single-POI)* | Native single-command `combine-fit impacts` produces identical `impacts.json` schema and `impacts.pdf` (faster, no multi-step boilerplate), limited to single POI `r`. |
| **Robust Hesse / Parameter Correlations (`--robustHesse 1`, `h_correlation`)** | Finite-difference Hessian (`--robustHesseSave 1`) required as `FitDiagnostics` fallback for `RooMultiPdf`; `FitDiagnostics` writes `fit_s`/`fit_b` covariance. | **Covered** *(template models)* | `--robustHesse 1` supported in `combine-fit combine` (matching Combine's interval quirk); native `combine-fit diagnostics` computes exact analytic Hessian, eigenvalues/eigenvectors, and full correlation matrix without ROOT (for template/counting models only). |
| **Workspace Debugging & Pre-Fit Validation (`text2workspace --dump-datacard`, `ValidateDatacards.py`)** | Separate `text2workspace.py` compilation + `CombineHarvester`'s `ValidateDatacards.py` + manual ROOT `w->Print()` inspection. | **Intentionally Divergent** *(stronger UX)* | No intermediate `RooWorkspace` compilation step needed for template/counting cards; `combine-fit summary`, `lint`, and `validate` (3-layer checker including all 11 `ValidateDatacards.py` checks + exact `--official-json` parity + full card error reporting) catch errors before fitting. |
