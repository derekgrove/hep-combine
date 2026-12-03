# Module 03: Physics Models, Workspaces & Domain Models (CMS Combine v11.1.0 + `main`)

**Study Target:** CMS Combine `v11.1.0` (2026-09-28) and `v11.1.0 -> main` delta (through 2026-11-11)  
**Baseline Comparison:** `combine-fit` v0.3.2  
**Worker:** 1C — Physics Models, Workspaces & Domain Models

---

## 1. Scope & Source Coverage Table

All assigned primary documentation sources and baseline references were read verbatim in full, and every technical claim, CLI option, formula, default bound, and quirk was cross-verified directly against Combine's `v11.1.0` and `main` Python/C++ source trees.

| Source File / Artifact | Kind | Coverage Confirmation |
|---|---|---|
| `combine_v11_1_0/docs/part2/physicsmodels.md` (lines 1–365) | Assigned Doc | Read completely: `text2workspace.py` overview, counting PDF, `PhysicsModel`/`SMLikeHiggsModel`, `floatingXSHiggs`, `multiSignalModel`, `twoHypothesisHiggs`, signal-background interference, `interferenceModel`. |
| `combine_v11_1_0/docs/part2/higgscouplings.md` (lines 1–59) | Assigned Doc | Read completely: LHC HCG $\kappa$/$\lambda$ models (`K1`–`K3Inv`, `L1`), reduced ratio models (`lambdadu`, `lambdalq`, `lambdafv`), outdated ICHEP2012 models (`cWZ`, `c5udHiggs`, `c5qlHiggs`). |
| `combine_v11_1_0/docs/part2/bsm-higgs-models.md` (lines 1–51) | Assigned Doc | Read completely: `TwoHiggsModels` (`twoHiggsUnconstrained`, `singletMixing`, `singletMixingInvisible`, `twoHiggsCvCf`), 2HDM Types 1–4 (`twohdm`), Fermiophobic Higgs (`fp`). |
| `main_docs_delta/part2/hstxsmodels.md` (lines 1–57) | Assigned Doc (`main`) | Read completely: new post-v11.1.0 STXS-to-EFT (HEL Stages 0/1/1.1/AllStages) and Stage 1.2 SMEFT (`STXStoSMEFT`) documentation. |
| `v11_to_main_docs.diff` (lines 1–245) | Assigned Diff | Read completely: `mkdocs.yml` addition of `hstxsmodels.md`, `settinguptheanalysis.md` (`shapeU`), `nonstandard.md` (`nuisances_prefit_res`), `commonstatsmethods.md`. |
| `combine_fit_baseline.md` (lines 1–617) | Baseline Ref | Read completely (both byte chunks): `combine-fit` v0.3.2 capabilities, CLI parity, datacard/parameter/likelihood scope, and explicit omissions. |
| `scripts/text2workspace.py` & `python/DatacardParser.py` | Source Verification | Read completely: exact CLI flags, defaults, parser pipeline, and `v11.1.0 -> main` diffs. |
| `python/PhysicsModel.py`, `python/ModelTools.py`, `python/ShapeTools.py` | Source Verification | Read completely: base classes, `ModelBuilder`/`CountingModelBuilder`/`ShapeBuilder` lifecycles, `RooWorkspace` construction, and `v11.1.0 -> main` diffs (`CMSHistSumWrapper`, `hasNorm`, factory warning removal). |
| `python/InterferenceModels.py`, `src/CMSInterferenceFunc.cxx`, `src/CMSHistFunc.cc`, `src/CMSHistSum.cc` | Source Verification | Verified bilinear interference math, lower-triangular symmetrization, `injectExternalMorph`, and `fast_vertical_` interaction. |
| `python/LHCHCGModels.py`, `python/HiggsCouplings.py`, `python/SMHiggsBuilder.py`, `python/TwoHiggsModels.py`, `python/AdditionalModels.py`, `python/HiggsJPC.py`, `python/HiggsFermiophobic.py`, `python/ChargedHiggs.py`, `python/STXSModels.py`, `python/STXStoEFTModel.py`, `python/STXStoSMEFTModel.py`, `python/QuadraticScaling.py`, `python/HiggsWidth.py`, `python/TrilinearCouplingModels.py` | Source Verification | Verified all built-in model classes, POIs, options, formulas, hardcoded assumptions, and documentation-vs-code discrepancies; AST-inventoried all remaining `python/*.py` and `python/HiggsBenchmarkModels/*.py` modules. |
| `src/ProcessNormalization.cc`, `src/RooSimultaneousOpt.cc`, `src/RooEFTScalingFunction.cc`, `interface/RooEFTScalingFunction.h`, `src/Combine.cc`, `bin/combine.cpp` | Source Verification | Verified C++ evaluation, `ModelConfig`/snapshot/`--redefineSignalPOIs` mechanics, and `--X-rtd` runtime define defaults. |
| `docs/model_building_tutorial2024/model_building_exercise.md`, `releases_v8_to_v11.md`, `main_recent_commits.txt` | Contextual Ref | Verified current CMS tutorial teaching workflow, `v8 -> v11.1.0` history, and post-`v11.1.0` `main` commits. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 General Likelihood & Physics Model Factorization

A Combine workspace encodes a composite statistical model over channels $c \in \{1,\dots,N_c\}$, processes $p$, and auxiliary nuisance measurements $e \in \{1,\dots,N_E\}$ (`docs/part2/physicsmodels.md`, `docs/model_building_tutorial2024/model_building_exercise.md`):

- **Counting experiment** (one count $n_{\text{obs},c}$ per channel):
  $$p\bigl(\{n_{\text{obs},c}\}\,\big|\,\vec{\mu},\vec{\nu}\bigr) = \prod_{c=1}^{N_c} \mathrm{Poiss}\!\left(n_{\text{obs},c}\,\middle|\,\sum_p M_{cp}(\vec{\mu})\,N_{cp}(\vec{\nu})\right) \cdot \prod_{e=1}^{N_E} p_e(y_e\,;\,\nu_e)$$
  For the tutorial example (`simple-counting-experiment.txt`) with `lnN` uncertainties $1.20$ and $1.50$:
  $$p(n_{\text{obs}}\mid r,\nu_S,\nu_B) \propto \frac{[r\,n_S(\nu_S)+n_B(\nu_B)]^{n_{\text{obs}}}}{n_{\text{obs}}!} e^{-[r\,n_S(\nu_S)+n_B(\nu_B)]} \cdot e^{-\frac{1}{2}(\nu_S - y_S)^2} \cdot e^{-\frac{1}{2}(\nu_B - y_B)^2}$$
  with $n_S(\nu_S) = 4.76\,(1.20)^{\nu_S}$, $n_B(\nu_B) = 1.47\,(1.50)^{\nu_B}$, and auxiliary (global) observables $y_S, y_B$ named `<syst>_In` initialized to $0$ (constant).

- **Binned template / shape analysis** (histogram bin $b \in \{1,\dots,N_b^c\}$):
  $$\mathcal{L}(\vec{\mu},\vec{\nu}) = \prod_{c=1}^{N_c} \prod_{b=1}^{N_b^c} \mathrm{Poiss}\!\left(n_{cb}\,\middle|\,n^{\text{exp}}_{cb}(\vec{\mu},\vec{\nu})\right) \cdot \prod_{e=1}^{N_E} p_e(y_e\,;\,\nu_e)$$
  where the expected bin yield combines the **Physics Model yield modifier** $M_{cp}(\vec{\mu})$, the **process normalization** $N_{cp}$ (`ProcessNormalization`), the **morphed template shape** $\omega_{cbp}(\vec{\nu}_S)$, and optional **bin-by-bin MC statistical shifts** $E_{cb}(\vec{\nu}_B)$:
  $$n^{\text{exp}}_{cb}(\vec{\mu},\vec{\nu}) = \max\!\left(0,\;\sum_p M_{cp}(\vec{\mu})\,N_{cp}(\nu_G,\vec{\nu}_L,\vec{\nu}_S,\vec{\nu}_\rho)\,\omega_{cbp}(\vec{\nu}_S) + E_{cb}(\vec{\nu}_B)\right)$$

- **Parametric / unbinned analysis**: Each process provides a normalized PDF $f_{cp}(x\,;\,\vec{\mu},\vec{\nu})$ (and optional external normalization `*_norm`), entering an extended per-channel PDF $\sum_p [M_{cp}(\vec{\mu})\,N_{cp}(\vec{\nu})]\,f_{cp}(x\,;\,\vec{\mu},\vec{\nu})$, evaluated over event-by-event `RooDataSet` entries.

- **`ProcessNormalization` exact formula** (`src/ProcessNormalization.cc`, `python/ModelTools.py:988–1025`):
  $$N_{cp}^{\text{eff}}(\vec{\mu},\vec{\nu}) = \nu_{cp}^{(0)} \cdot \underbrace{M_{cp}(\vec{\mu})}_{\text{via }\texttt{otherFactorList}} \cdot \prod_{i \in \text{rateParam/gmM/gmN/trG}} F_i \cdot \prod_{j \in \text{sym lnN}} \kappa_j^{\theta_j} \cdot \prod_{k \in \text{asym lnN}} \exp\!\bigl(\theta_k\,\mathrm{logKappaForX}(\theta_k;\,\ln\kappa_{k,\text{lo}},\ln\kappa_{k,\text{hi}})\bigr)$$
  Notice that **`PhysicsModel.getYieldScale(bin, process)` injects $M_{cp}(\vec{\mu})$ directly into `ProcessNormalization::otherFactorList_`** (unless `scale == 0`, which sets `n_exp = 0` and omits the process PDF from `ShapeBuilder`, or `scale == 1`, which adds no factor). For `autoMCStats` channels (`selfNormBins` with `hist-mode = 1` or `2`), the nominal integral is carried by `CMSHistFunc`, so `ProcessNormalization` uses `nominal = 1.0` (or $1/N$ for `gmN N`).

### 2.2 Default & Generic Multi-Signal Models

1. **Default Physics Model (`PhysicsModel:defaultModel`)**:
   $$M_{cp}(r) = \begin{cases} r & \text{if } p \in \text{signal (process ID } \le 0\text{)} \\ 1 & \text{if } p \in \text{background (process ID } > 0\text{)} \end{cases}, \qquad r \in [0, 20],\; r_0 = 1$$
2. **Multi-Signal Model (`PhysicsModel:multiSignalModel`)**:
   Assigns arbitrary per-`(bin, process)` regex-matched modifiers $M_{cp}(\vec{\mu}) \in \{0, 1, \mu_k, f_k(\vec{\mu})\}$ to both signals and backgrounds (last matching `--PO map=...` wins; default $1$).
3. **Two-Hypothesis Testing (`HiggsJPC:twoHypothesisHiggs`)**:
   Separates null hypothesis ($H_0$, processes without `ALT`) from alternative hypothesis ($H_1$, processes containing `ALT`, e.g., $J^P = 0^+$ vs $0^-$) using a discrete-intent continuous mixing variable $x \in [0, 1]$ (`python/HiggsJPC.py:106–143`):
   - Fixed signal strength (default): $M_{cp}(x) = (1-x)$ for $H_0$, $M_{cp}(x) = x$ for $H_1$.
   - Floating $\mu$ (`--PO muFloating` or `--PO muAsPOI`): $M_{cp}(x, r) = r(1-x)$ for $H_0$, $r\,x$ for $H_1$ (with $r \in [0, 4]$).
   - Optional $q\bar{q}$ production fraction (`--PO fqqIncluded` / `fqqFloating`): splits $H_1$ into $r\,x\,f_{qq}$ (for `qqbarH` processes) and $r\,x\,(1-f_{qq})$ (otherwise).
   - Hypothesis test evaluates the LEP-style test statistic $q = -2\ln\bigl[\mathcal{L}(x=1,\hat{\vec{\nu}}_1)/\mathcal{L}(x=0,\hat{\vec{\nu}}_0)\bigr]$.

### 2.3 Signal–Background & Multi-Process Interference

#### 2.3.1 Three-Template Positive Decomposition (1-POI Interference)
Because RooFit PDFs must remain non-negative everywhere, a raw negative interference template $I$ cannot be added directly as a PDF (`docs/part2/physicsmodels.md:218–249`). Starting from coherent amplitudes $A_s, A_b$ with signal amplitude scaling $k = \sqrt{\mu}$:
$$\mathrm{Yield}(\mu) = |k\,A_s + A_b|^2 = k^2 |A_s|^2 + k\cdot 2\,\Re(A_s^* A_b) + |A_b|^2 = \mu\,S + \sqrt{\mu}\,I + B$$
Rewriting in terms of three strictly non-negative physical histograms $[S] = |A_s|^2$, $[B] = |A_b|^2$, and $[S+B+I] = |A_s + A_b|^2$:
$$\mathrm{Yield}(\mu) = \sqrt{\mu}\,[S+B+I] + (\mu - \sqrt{\mu})\,[S] + (1 - \sqrt{\mu})\,[B]$$
In `HiggsWidth` (`HIG-17-012` / `python/HiggsWidth.py`), the three positive templates (`ggH_sbi`, `ggH_s`, `ggH_b`) carry yield scale functions `sqrt(@0)`, `@0 - sqrt(@0)`, and `1 - sqrt(@0)` (and similarly for `qqH` / off-shell width $\Gamma_H/\Gamma_H^{\text{SM}}$). Although individual coefficients like $(\mu - \sqrt{\mu})$ or $(1 - \sqrt{\mu})$ become negative (for $0 < \mu < 1$ and $\mu > 1$, respectively), their weighted sum in every bin equals $|\sqrt{\mu} A_s + A_b|^2 \ge 0$ by construction.

#### 2.3.2 Accelerated Multi-Process Quadratic Interference (`CMSInterferenceFunc`)
Explicit template decomposition scales as $\mathcal{O}(N_{\text{POI}}^2)$ separate PDFs per channel, becoming prohibitively slow for $N_{\text{POI}} \ge 10$ (typical in SMEFT or multi-anomalous-coupling fits). `InterferenceModels:interferenceModel` (`python/InterferenceModels.py`, `src/CMSInterferenceFunc.cxx`) collapses all interference terms into a single nominal template $y_{b,0}$ per channel/process, scaled bin-by-bin by a quadratic form:
$$y_b(\vec{a}) = y_{b,0} \cdot \bigl(\vec{a}^\top M_b\,\vec{a}\bigr) = y_{b,0}\left(\sum_{i=0}^{n-1} M_{b,ii}\,a_i^2 + 2\sum_{0 \le j < i < n} M_{b,ij}\,a_i a_j\right)$$
where:
- $\vec{a} = (a_0, \dots, a_{n-1})^\top$ is a vector of `RooAbsReal` parameters **or RooFit expressions** (e.g., for VBF $HH$, $\vec{a} = (\kappa_V \kappa_\lambda,\; \kappa_V^2,\; \kappa_{2V})^\top$ giving a quartic dependence on $\kappa_V$ via a $3\times 3$ matrix $M_b$).
- Only the lower triangle $\frac{n(n+1)}{2}$ entries per bin are stored in `scaling.json` / `.json.gz` / `.pkl.gz` in row-major order `(i, j)` for `0 <= j <= i < n` (matching `numpy.tril_indices(n)`).
- **Exact Factor-of-2 Convention (Verified in C++):** `_InterferenceEval` (`src/CMSInterferenceFunc.cxx:12–16, 25`) explicitly constructs the **symmetric** matrix `mat(i, j) = mat(j, i) = bin[k++]` and evaluates `coefficients_.dot(binscaling_[i] * coefficients_)`. Therefore, off-diagonal input entries MUST be $\Re(A_i^* A_j) / y_{b,0}$ (i.e., **half** the cross-term coefficient $2\Re(A_i^* A_j)/y_{b,0}$).
- **Order of Operations with Shape Systematics (Verified in C++):** Inside `CMSHistFunc::updateCache()` (`src/CMSHistFunc.cc:564–612`), the external morph multiplies the bin contents `mcache_[idx].step2[i] *= extdata[i]` **after** horizontal morphing (`step1`) and **before** vertical shape morphing (`vmorphs_`) and `cache_.CropUnderflows()`. In `CMSHistSum::updateCache()` (`src/CMSHistSum.cc:283`), `compcache_[ip][ibin] *= extdata[ibin]` scales the process bin contents multiplicatively. Because shape systematics are evaluated relative to the nominal template $y_{b,0}$, the docs advise choosing $y_{b,0}$ near the expected best-fit POI point.

### 2.4 SM Higgs Coupling Models ($\kappa$-Framework & $\lambda$-Ratios)

Following LHC HXSWG YR3 ([arXiv:1307.1347](https://arxiv.org/abs/1307.1347)), YR4, and the Run 1 ATLAS+CMS combination ([arXiv:1606.02266](https://arxiv.org/abs/1606.02266)), implemented in `python/LHCHCGModels.py` and `python/SMHiggsBuilder.py`:

For production mode $i$ and decay channel $f$ at center-of-mass energy $\sqrt{s}$:
$$M_{i \to f}(\vec{\kappa}, \vec{\theta}_{\text{BRU}}) = \frac{\sigma_i(\vec{\kappa}; \sqrt{s})}{\sigma_i^{\text{SM}}(\sqrt{s})} \cdot \frac{\Gamma_f(\vec{\kappa})\,U_f(\vec{\theta}_{\text{BRU}})}{\Gamma_f^{\text{SM}}} \cdot \left(\frac{\Gamma_H(\vec{\kappa},\mathrm{BR}_{\text{inv}},\mathrm{BR}_{\text{undet}},\vec{\theta}_{\text{BRU}})}{\Gamma_H^{\text{SM}}}\right)^{-1}$$

#### 2.4.1 Loop & Interference Scaling Parameterizations (`SMHiggsBuilder.makeScaling`)
All coefficients are loaded as `RooSpline1D(MH)` cubic splines (`CSPLINE`) from `data/lhc-hxswg/couplings/` and `sm/br/BR4.txt` (except `tHq`/`tHW` which are hardcoded constants at $m_H = 125\text{ GeV}$):
- **Tree-level production:** $\text{WH} \propto \kappa_W^2$, $\text{ZH} \propto \kappa_Z^2$, $t\bar{t}H \propto \kappa_t^2$, $b\bar{b}H \propto \kappa_b^2$.
- **VBF (`qqH`):** $\frac{\kappa_W^2 + \kappa_Z^2 R_{\text{VBF}}(m_H,\sqrt{s})}{1 + R_{\text{VBF}}(m_H,\sqrt{s})}$.
- **Resolved $gg\to H$ (`ggH`, 6-term quadratic form):**
  $$\kappa_g^2(\kappa_t,\kappa_b,\kappa_c) = \frac{c_{t^2}\kappa_t^2 + c_{b^2}\kappa_b^2 + c_{tb}\kappa_t\kappa_b + c_{tc}\kappa_t\kappa_c + c_{bc}\kappa_b\kappa_c + c_{c^2}\kappa_c^2}{c_{t^2}+c_{b^2}+c_{tb}+c_{tc}+c_{bc}+c_{c^2}}$$
- **Resolved $H \to gg$ (`hgluglu`):** $\Gamma_{tt}\kappa_t^2 + \Gamma_{bb}\kappa_b^2 + \Gamma_{tb}\kappa_t\kappa_b$ (already normalized in table).
- **Resolved $H \to \gamma\gamma$ and $H \to Z\gamma$ (`hgg`, `hzg`, 10-term quadratic form):**
  $$\kappa_{\gamma/Z\gamma}^2(\kappa_t,\kappa_b,\kappa_W,\kappa_\tau) = \frac{\sum_{a \le b \in \{t,b,W,\tau\}} \Gamma_{ab}\,\kappa_a\kappa_b}{\sum_{a \le b} \Gamma_{ab}}$$
- **Loop-induced $gg \to ZH$ (`ggZH`):** normalized 6-term quadratic form in $(\kappa_t, \kappa_b, \kappa_Z)$.
- **Single-top $tHq$ and $tHW$** (strong destructive $t$–$W$ interference, hardcoded at $m_H=125\text{ GeV}$):
  - $tHq$ at 13 TeV: $(2.633\,\kappa_t^2 + 3.578\,\kappa_W^2 - 5.211\,\kappa_t\kappa_W)/1.000$
  - $tHW$ at 13 TeV: $(2.909\,\kappa_t^2 + 2.310\,\kappa_W^2 - 4.220\,\kappa_t\kappa_W)/0.999$
- **Total width closure (`K1`, `K2`, `K2Inv`, `K2Undet`, `K3`):**
  $$\kappa_H^2 \equiv \frac{\Gamma_H}{\Gamma_H^{\text{SM}}} = \frac{\sum_{f \in \text{SM}} \mathrm{BR}_f^{\text{SM}}(m_H)\,\kappa_f^2\,U_f}{\left(\sum_{f \in \text{SM}} \mathrm{BR}_f^{\text{SM}}(m_H)\right)(1 - \mathrm{BR}_{\text{inv}} - \mathrm{BR}_{\text{undet}})}$$
  where the SM sum runs over $\{ZZ, WW, \tau\tau, \mu\mu, cc, bb, ss, gg, \gamma\gamma, Z\gamma\}$ (dividing by `c7_SMBRs` corrects spline rounding), $ss$ scales with $\kappa_b^2$ (without $U_{hbb}$), $cc$ scales with $\kappa_t^2$ unless `addKappaC=True` (`K2InvC`), and `hinv` decays scale directly as $\mathrm{BR}_{\text{inv}}$ (`c7_BRscal_hinv = BRinv`, NOT divided by $\kappa_H^2$, because $\mathrm{BR}_{\text{inv}}$ is defined as a branching fraction!).
- **Floating Total Width (`K2Width`, `K2UndetWidth`):** Promotes `c7_Gscal_tot` ($\equiv \kappa_H^2$) to a POI in $[0.5, 2.0]$ and eliminates $\kappa_b$ algebraically via:
  $$\kappa_b = \sqrt{\frac{\kappa_H^2\,S_{\text{SM}}(1 - \mathrm{BR}_{\text{inv}} - \mathrm{BR}_{\text{undet}}) - \sum_{f \neq b,s} \mathrm{BR}_f^{\text{SM}}\kappa_f^2 U_f}{\mathrm{BR}_{bb}^{\text{SM}} U_{hbb} + \mathrm{BR}_{ss}^{\text{SM}}}}$$
- **Model-Independent Ratio Parameterizations (`L1`, `lambdadu`, `lambdalq`, `lambdafv`):**
  To eliminate the untestable total-width degeneracy $\kappa_H$, `L1` (`LHCHCGModels:L1`) factors out $\kappa_{gZ} = \kappa_g \kappa_Z / \kappa_H$ and measures ratios:
  $$\lambda_{WZ} = \frac{\kappa_W}{\kappa_Z},\quad \lambda_{Zg} = \frac{\kappa_Z}{\kappa_g},\quad \lambda_{bZ} = \frac{\kappa_b}{\kappa_Z},\quad \lambda_{\gamma Z} = \frac{\kappa_\gamma}{\kappa_Z},\quad \lambda_{\tau Z} = \frac{\kappa_\tau}{\kappa_Z},\quad \lambda_{\mu Z} = \frac{\kappa_\mu}{\kappa_Z},\quad \lambda_{tg} = \frac{\kappa_t}{\kappa_g}$$
  yielding e.g. $M_{ggH \to f} = \kappa_{gZ}^2 \lambda_{fZ}^2$, $M_{ZH \to f} = \kappa_{gZ}^2 \lambda_{Zg}^2 \lambda_{fZ}^2$, $M_{ttH \to f} = \kappa_{gZ}^2 \lambda_{tg}^2 \lambda_{fZ}^2$. With `BRU=1`, ratio scaling applies $U_f / U_{ZZ}$ (and $U_{ZZ}$ for $ZZ$ itself). Similarly, `lambdadu`, `lambdalq`, and `lambdafv` (`LambdasReduced`) parameterize $(\lambda_{du}=\kappa_d/\kappa_u,\;\lambda_{Vu}=\kappa_V/\kappa_u,\;\kappa_{uu}=\kappa_u^2/\kappa_H)$, $(\lambda_{lq}=\kappa_l/\kappa_q,\;\lambda_{Vq}=\kappa_V/\kappa_q,\;\kappa_{qq}=\kappa_q^2/\kappa_H)$, and $(\lambda_{fV}=\kappa_f/\kappa_V,\;\kappa_{VV}=\kappa_V^2/\kappa_H)$.
- **Partial Width Theory Uncertainties (`BRU=1`):** `SMHiggsBuilder.makePartialWidthUncertainties()` reads `WidthUncertainties_125GeV_YR4.txt` (parametric sources `alphaS`, `mB`, `mC`, `mt` + 6 per-group `thu` nuisances `HiggsDecayWidthTHU_{hvv,hqq,hll,hgg,hzg,hgluglu}`) and builds `ProcessNormalization` factors $U_d = \prod_k \exp(\delta_{dk}\,\theta_k)$.

### 2.5 Extended / BSM Higgs Models

1. **Two-Higgs Singlet Mixing (`TwoHiggsModels:singletMixing`, `singletMixingForExclusion`):**
   Models an SM-like boson (`_SM`, mass `MH_SM`, default `125.8`) plus an additional scalar (`MH`):
   - `singletMixing` default: $M_{\text{BSM}} = r$, $M_{\text{SM}} = 1 - r$ with $r \in [0, 1]$.
   - `singletMixing` + `--PO BSMDecays`: $M_{\text{BSM}} = r(1 - \mathrm{BR}_{\text{BSM}})$, $M_{\text{SM}} = 1 - r$.
   - `singletMixing` + `--PO BSMDecays --PO UseVisibleMu`: $M_{\text{BSM}} = r$, $M_{\text{SM}} = \max\!\bigl(0,\; 1 - \frac{r}{1 - \mathrm{BR}_{\text{BSM}}}\bigr)$ (note: **divided**, not multiplied, contrary to the docs!).
   - `singletMixingForExclusion` (documented incorrectly as `singletMixingInvisible`): $M_{\text{SM}} = r x$, $M_{\text{BSM}} = r\max(0, 1-x)$ (times $(1 - \mathrm{BR}_{\text{BSM}})$ if `--PO BSMDecays`), with $r \in [0,10], x \in [0,1]$.
2. **Two-Higgs Doublet Models (`AdditionalModels:twohdm`, `--PO thdmtype={1,2,3,4}`):**
   POIs: `cosbma` $\equiv \cos(\beta-\alpha) \in [-1, 1]$ and `tanbeta` $\equiv \tan\beta \in [0, 10]$. Intended physics mapping (with $\sin(\beta-\alpha) = \sqrt{1 - \cos^2(\beta-\alpha)} \ge 0$):
   $$\kappa_V = \sqrt{1 - \cos^2(\beta-\alpha)}, \qquad \kappa_u = \frac{\cos\alpha}{\sin\beta}$$
   - Type 1: $\kappa_d = \kappa_l = \kappa_u$
   - Type 2: $\kappa_d = \kappa_l = -\sin\alpha/\cos\beta$
   - Type 3 (lepton-specific): $\kappa_d = \kappa_u$, $\kappa_l = -\sin\alpha/\cos\beta$
   - Type 4 (flipped): $\kappa_d = -\sin\alpha/\cos\beta$, $\kappa_l = \kappa_u$
   Resolved loops (`ggH`, `hgg`, `hzg`, `hgluglu`) and total width are computed via `SMHiggsBuilder`. *(See Section 4 for the severe trigonometric sign bug in `tana` and `0/0` initial-value NaN in `AdditionalModels.py`!)*
3. **Fermiophobic Higgs (`HiggsFermiophobic:fp`):**
   Sets $M_{cp} = 0$ for all fermion-induced production (`ggH`, `ttH`, `bbH`, `tHq`, `tHW`) and all fermion/gluon decays; for `VH/WH/ZH/qqH` $\times$ `hww/hzz/hgg/hzg`, scales by $r \cdot \mathrm{BR}_d^{\text{FP}}(m_H)/\mathrm{BR}_d^{\text{SM}}(m_H)$ using `data/lhc-hxswg/fp/BR.txt`.
4. **Charged Higgs in $t\bar{t}$ (`ChargedHiggs:brChargedHiggs`):**
   Single POI `BR` $\equiv \mathcal{B}(t \to H^+ b) \in [0, 1]$. Scales `HH*` by $\mathrm{BR}^2$, `WH*`/`HW*` by $2\mathrm{BR}(1-\mathrm{BR})$, and SM $t\bar{t}$ background `tt*` by $1 - [\mathrm{BR}^2 + 2\mathrm{BR}(1-\mathrm{BR})] = (1-\mathrm{BR})^2$.
5. **Single-Higgs Trilinear Self-Coupling (`TrilinearCouplingModels.py`):**
   Follows [arXiv:1709.08649](https://arxiv.org/abs/1709.08649) Eq. (22): adds NLO electroweak $\kappa_\lambda$ corrections $\delta\Gamma_f/\Gamma_f^{\text{SM}} = c_{\Gamma,f}(\kappa_\lambda - 1)$ (e.g., $c_{\Gamma,hgg}=0.49\%$, $c_{\Gamma,hzz}=0.83\%$, $c_{\Gamma,hww}=0.73\%$, $c_{\Gamma,hgluglu}=0.66\%$) and cross-section corrections on top of $(\kappa_V, \kappa_F)$ or STXS Stage 1.2 bins.

### 2.6 STXS-to-EFT (HEL) and Stage 1.2 STXS-to-SMEFT Models (`main` Docs)

#### 2.6.1 Higgs Effective Lagrangian (`STXStoEFTModel.py`, Stages 0, 1, 1.1, AllStages)
Implements dimension-6 HEL parameterizations ([JHEP 1307 (2013) 035](https://link.springer.com/article/10.1007/JHEP07(2013)035), [JHEP 1404 (2014) 110](https://link.springer.com/article/10.1007/JHEP04(2014)110)) from `data/lhc-hxswg/eft/HEL/`:
- **POI Rescaling:** To keep Minuit step sizes $\mathcal{O}(1)$, Wilson coefficients carry suffixes `_x0k` encoding $10^{-k}$ (`_x01` = $10^{-1}$ through `_x05` = $10^{-5}$). Loop-suppressed operators `cG`, `tcG`, `cA`, `tcA` receive an additional factor of $16\pi^2 \approx 157.914$ (`STXStoEFTModel.py:234`).
- **Rotated Electroweak Basis:** `cWW` and `cB` are constructed from `cWWPluscB_x02` (frozen to 0 by default) and `cWWMinuscB_x02`:
  $$c_{WW} = 0.01 \cdot \tfrac{1}{2}(c_{WW+B,\text{x02}} + c_{WW-B,\text{x02}}), \qquad c_B = 0.01 \cdot \tfrac{1}{2}(c_{WW+B,\text{x02}} - c_{WW-B,\text{x02}})$$
- **Yield Scaling:**
  $$M_{P,D}(\vec{c}) = S_P(\vec{c}) \cdot \frac{S_{\text{partial},D}(\vec{c})}{S_{\text{tot}}(\vec{c})} \cdot U_{\text{STXS},P} \cdot U_{\text{BR},D}$$
  where each $S(\vec{c}) = 1 + \sum_i A_i c_i + \sum_{i \le j} B_{ij} c_i c_j$ (dropping quadratic terms when `--PO linearOnly=1`).

#### 2.6.2 Stage 1.2 SMEFT (`STXStoSMEFTModel.py` + `RooEFTScalingFunction`)
Implements Warsaw-basis SMEFT ([Phys. Rept. 793 (2019) 1–98](https://www.sciencedirect.com/science/article/abs/pii/S0370157318303223)) using `SMEFTsim` inputs (`pois.yaml`, `prod.json`, `decay.json`, default `CMS-prelim-SMEFT-topU3l_22_05_05_AccCorr_0p01`):
- **POI Exponent Rescaling:** Each parameter `c` with integer `exponent` $e$ in `pois.yaml` is named `cXE<e>` ($e \ge 1$), `cXEm<|e|>` ($e < 0$), or `c` ($e = 0$), representing physical coefficient $c_{\text{phys}} = 10^{-e}\,\tilde{c}$.
- **C++ Evaluation (`RooEFTScalingFunction`):** Evaluates the quadratic polynomial directly in C++ (`offset_ = 1.0`):
  $$S(\tilde{\vec{c}}) = 1 + \sum_j (10^{-e_j} A_j)\,\tilde{c}_j + \sum_j (10^{-2e_j} B_{jj})\,\tilde{c}_j^2 + \sum_{j < k} (10^{-e_j-e_k} B_{jk})\,\tilde{c}_j \tilde{c}_k$$
- **Full Rational vs. Taylor-Expanded Equations:**
  - Default (`expand_equations=0`): $M_{P,D}(\vec{c}) = S_P(\vec{c}) \cdot \frac{S_D(\vec{c})}{S_{\text{tot}}(\vec{c})}$.
  - Taylor-expanded (`expand_equations=1`): Expands $\frac{(1+\Delta_P)(1+\Delta_D)}{1+\Delta_T}$ consistently to $\mathcal{O}(1/\Lambda^4)$ (i.e., quadratic in $c_j$):
    $$A_j^{\text{exp}} = A_j^P + A_j^D - A_j^T$$
    $$B_{jj}^{\text{exp}} = B_{jj}^P + B_{jj}^D - B_{jj}^T + A_j^P A_j^D - A_j^P A_j^T - A_j^D A_j^T + (A_j^T)^2$$
    $$B_{jk}^{\text{exp}} = B_{jk}^P + B_{jk}^D - B_{jk}^T + A_j^P A_k^D + A_k^P A_j^D - A_j^P A_k^T - A_k^P A_j^T - A_j^D A_k^T - A_k^D A_j^T + 2 A_j^T A_k^T \quad (j < k)$$
    Note that the linear-only Taylor mode (`linear_only=1` + `expand_equations=1`) drops all $B$ and $A\cdot A$ terms, yielding $1 + \sum_j (A_j^P + A_j^D - A_j^T) c_j$.
- **Dual Workspace Modes:** By default (neither `linear_only=1` nor `linquad_only=1`), the model creates **both** regular POIs (in `POI`) and `l`-prefixed linear-only POIs (in `lPOI`), freezes all of them to `0`, and multiplies the two scaling functions together: $M_{P,D} = S_{P,D}^{\text{lin}}(\vec{c}_{\text{lin}}) \cdot S_{P,D}^{\text{linquad}}(\vec{c}_{\text{lq}})$.

### 2.7 Boundary & Edge-Case Semantics

- **Zero-yield & dropped processes:** If `DC.exp[b][p] == 0` OR `physics.getYieldScale(b, p) == 0`, `ModelTools.doExpectedEvents()` creates a constant `n_exp_bin<b>_proc_<p>[0]` and `ShapeBuilder.doIndividualModels()` completely omits that process from the channel sum (`pdfs`/`coeffs`) and `autoMCStats` error propagation.
- **Negative expected yields:** Linearized SMEFT (`1 + A*c`), quadratic EFT with noisy MC cross-terms, and `CMSInterferenceFunc` (when $M_b$ is not PSD) can produce negative scaling factors. Neither `RooEFTScalingFunction` nor `CMSInterferenceFunc` clamps outputs to $\ge 0$:
  - For `CMSHistFunc`, `cache_.CropUnderflows()` (`src/CMSHistFunc.cc:612`) replaces bin values $\le 0$ with $10^{-9} \times \text{integral}$ (or small floor), while `CachingAddNLL` penalizes negative total expected bin yields (or uses `--X-rtd GENTLE_LEE` when enabled).
  - For `ProcessNormalization`, negative values in `otherFactorList_` propagate directly through multiplication (which can produce negative total yields and NLL discontinuities/NaNs during Minuit stepping).
- **Division-by-zero / negative-square-root domain boundaries:** `K2Width` (`sqrt(c7_Gscal_bottom / ...)`), `TwoHiggsCvCf` (`CV_SM = sqrt(1 - CV^2)` for `CV > 1`, `CF_SM = .../CV_SM` at `CV = 1`), `singletMixing` (`1 - r/(1 - BR_BSM)` at `BR_BSM = 1`), and `TwoHDM` (`tanbeta = 0`) all have singular boundaries inside or on the edges of their default parameter boxes.

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 `text2workspace.py` Architecture & Complete CLI Reference

`scripts/text2workspace.py` is a thin 103-line Python driver that parses a datacard (plain text or `.gz`), instantiates either `ShapeBuilder` (`DC.hasShapes == True`) or `CountingModelBuilder`, dynamically imports a Python **instance** (not class!) of `PhysicsModelBase` via `-P module:instance`, passes `--PO` strings, and executes `MB.doModel()`.

#### Complete `text2workspace.py` CLI Options (`scripts/text2workspace.py` + `python/DatacardParser.py`)

| Option(s) | Default | Effect & Notes |
|---|---|---|
| `-P`, `--physics-model` | `HiggsAnalysis.CombinedLimit.PhysicsModel:defaultModel` | `module:object` path resolved on `PYTHONPATH` (`__import__` + `getattr`); object must satisfy `isinstance(obj, PhysicsModelBase)`. |
| `--PO`, `--physics-option` | `[]` (repeatable) | Appends string option to `physOpt` list passed to `physics.setPhysicsOptions(...)`. Always shell-quote patterns containing `*`. |
| `-o`, `--out` | `<card_without_.txt>.root` | Output `.root` file containing `RooWorkspace` `w`. |
| `-m`, `--mass` | `0` (float) | Substitutes `$MASS` in `shapes` lines (`%d` if integer else `str(float)`) and sets/creates `MH` in workspace. |
| `--channel-masks` | `False` | Calls `physics.getChannelMask(bin)` (`mask_<bin>[0]`) and registers `maskList` on `RooSimultaneousOpt` (ignored if `--no-optimize-pdfs`!). |
| `--no-wrappers` | `False` | Skips creating `CMSHistFuncWrapper` (v11.1.0) / `CMSHistSumWrapper` (`main`) objects for `autoMCStats` channels. Saves workspace build time and file size, but breaks `FitDiagnostics --saveShapes` per-process post-fit extraction. |
| `--use-histsum` | `False` | Uses memory-optimized `CMSHistSum` instead of `CMSHistErrorPropagator` for `autoMCStats` channels. |
| `--no-b-only`, `--for-fits` | `False` | Skips building `pdf_bin*_bonly`, `model_b`, and `ModelConfig_bonly`. Faster & smaller workspaces, but triggers `Combine.cc`'s `POI->first()=0` fallback if an algorithm asks for `ModelConfig_bonly`! |
| `--no-optimize-pdfs` | `False` | Uses vanilla `RooSimultaneous` and `RooGaussian` instead of `RooSimultaneousOpt` and `SimpleGaussianConstraint`. Incompatible with `--optimize-simpdf-constraints=cms` and silently disables `--channel-masks`! |
| `--optimize-simpdf-constraints` | `"none"` | Controls constraint attachment in `ShapeBuilder`: `"none"` (attach all `nuisPdfs` to every channel PDF), `"lhchcg"` (attach shared `nuisPdfs` only to channel 0; per-channel `autoMCStats` constraints stay on each channel), `"cms"` (attach all constraints once to `RooSimultaneousOpt::_extraConstraints`). |
| `--just-check-physics-model` | `False` | Skips `doObservables()`, runs `doParametersOfInterest()` through `doExpectedEvents()` and `done()`, prints `"Model is OK"`, and exits 0 without building shapes or saving a ROOT file. |
| `--dump-datacard` | `False` | Calls `DC.print_structure()` and exits without building a model. |
| `--remove-multipdf` | `False` | Replaces any `RooMultiPdf` with a clone of `getCurrentPdf()` and omits discrete index parameters from `discreteParams`. |
| `--no-data` | `False` | Skips importing `data_obs` into the workspace. |
| `--dataMapName` | `"data_obs"` | Name of the observed data histogram/dataset in shapes files and workspace. |
| `--keyword-value` | `[]` (repeatable) | `WORD=VALUE` substitution for `$WORD` in `shapes` paths. Protected names: `$PROCESS`, `$CHANNEL`, `$SYSTEMATIC`, `$MASS`. |
| `-L`, `--LoadLibrary` | `None` (repeatable) | Calls `ROOT.gSystem.Load(lib)` before loading shapes (for custom RooFit PDF C++ shared libraries). |
| `--default-morphing` | `"shape"` | Default morphing algorithm for `shape` lines (`shape`, `shape2`, `shape2a`, `shapeN`, `shapeN2`, `shape*`). |
| `--use-HistPdf` | `"never"` | Controls TH1 conversion: `"never"` (default: `FastVerticalInterpHistPdf2` or `CMSHistFunc`), `"always"` (`RooHistPdf` + `VerticalInterpPdf`/`FastVerticalInterpHistPdf`), `"when-constant"`. |
| `--poisson` | `0` | If `> 0` and observed data integral exceeds threshold, tags channel PDF with `forceGenPoisson` instead of `forceGenBinned`. |
| `-s`, `--stat` | `False` | Drops all systematics (`DC.systs = []`), keeping only statistical uncertainties. |
| `-f`, `--fix-pars` | `False` | Freezes every `RooRealVar` in `model_s` except the variable literally named `"r"` (breaks multi-POI models!). |
| `-c`, `--compiled` | `False` | Switches `ROOFIT_EXPR` from `"expr"` (`RooFormulaVar`) to `"cexpr"` (compiled C++ expressions; discouraged). |
| `-a`/`--ascii`, `-b`/`--binary` | `bin=True` | Legacy HLFactory ASCII mode (`-a`) is deprecated/unsupported (HLFactory support removed in v10.2.0). |
| `-v`, `--verbose` | `0` | `0`: RooFit ERROR+; `1–2`: WARNING+ & progress; `>1`: `w.Print("tv")`; `>2`: writes GraphViz `.dot` of `model_s` and verbose `ModelConfig`; `>=7`: logs every `RooWorkspace::factory()` call. |
| `--X-allow-no-signal` | `False` | Allows datacards with zero signal processes (`id <= 0`) and suppresses missing-signal bin warnings. |
| `--X-allow-no-background` | `False` | Allows channels with zero background processes (`id > 0`). |
| `--X-no-jmax` | `False` | Disables consistency check between `jmax` header and number of unique processes. |
| `--X-no-check-norm` | `False` | Disables tolerance checks between datacard `observation`/`rate` and shape integrals (`0.5%` for data, `1%` for MC). |
| `--X-force-no-simpdf` | `False` | For single-channel shape cards, skips wrapping in `RooSimultaneous[Opt]` and clones `pdf_bin<0>` as `model_s`. |
| `--X-exclude-nuisance` | `[]` (repeatable) | Drops systematics matching regex(es) at parse time (`re.match`). |
| `--X-rescale-nuisance` | `[]` (`pattern factor`) | Multiplies Gaussian constraint $\sigma$ and range by `factor` for matching nuisances. |
| `--X-nuisance-function` / `--X-nuisance-group-function` | `[]` (`pattern/group func`) | Replaces Gaussian $\sigma$ with a workspace function and sets dynamic bounds $\pm 5\sigma$ (forces `RooGaussian` instead of `SimpleGaussianConstraint`). |
| `--X-no-optimize-templates` | `True` (opt ON) | Disables converting `FastVerticalInterpHistPdf2D` to `FastVerticalInterpHistPdf2D2`. |
| `--X-no-optimize-bound-nusances` | `True` (opt ON) | Note the spelling typo **`nusances`**! Disables setting the `"optimizeBounds"` attribute on Gaussian nuisances (which lets `FitterAlgoBase` unbind them in `FitDiagnostics`/`MultiDimFit`). |
| `--X-no-optimize-bins` | `True` (opt ON) | Disables sharing a single padded `CMS_th1x[0, maxbins]` observable across all TH1 channels; instead creates per-channel `CMS_th1x_<bin>`. |
| `--X-pack-asympows` | `False` | Merges shape-normalization `AsymPow` objects into `ProcessNormalization` instead of wrapping in a `RooProduct` (`n_exp_final_*`). |
| `--X-optimizeMHDependency` | `None` | Simplifies `MH`-only workspace functions into `RooConstVar` (`fixed`) or `SimpleTaylorExpansion1D` (`pol0`..`pol4`). |
| `--X-assign-flatParam-prior` | `False` | Creates `RooUniform` constraint PDFs (`<p>_diff_expr`, `<p>_In`) for `flatParam` nuisances (requires explicit ranges on `rateParam`/`flatParam`). |

### 3.2 `PhysicsModel` Class Hierarchy & Exact Lifecycle

```mermaid
flowchart TD
    A["text2workspace.py: parseCard(file, options) -> DC"] --> B{"DC.hasShapes?"}
    B -- Yes --> C["MB = ShapeBuilder(DC, options)"]
    B -- No --> D["MB = CountingModelBuilder(DC, options)"]
    C --> E["Import -P module:instance; physics.setPhysicsOptions(physOpt)"]
    D --> E
    E --> F["MB.setPhysics(physics) -> physics.setModelBuilder(MB)"]
    F --> G["1. MB.doObservables()  [skipped if --just-check-physics-model]"]
    G --> H["2. physics.doParametersOfInterest() -> tag POI with group_POI"]
    H --> I["3. physics.preProcessNuisances(DC.systs)"]
    I --> J["4. doNuisances() -> doExtArgs() -> doRateParams() -> doAutoFlatNuisancePriors() -> doFillNuisPdfsAndSets()"]
    J --> K["5. doExpectedEvents()  [calls physics.getYieldScale(b, p)]"]
    K --> L{"--just-check-physics-model?"}
    L -- Yes --> M["physics.done(); exit(0)"]
    L -- No --> N["6. doIndividualModels()  [ShapeBuilder calls getYieldScale(b,p) AGAIN!]"]
    N --> O["7. doNuisancesGroups()"]
    O --> P["8. doCombination()  [calls physics.getChannelMask(b) if --channel-masks]"]
    P --> Q["9. runPostProcesses()  [freeze DC.frozenNuisances]"]
    Q --> R["10. physics.done()  [e.g., inject CMSInterferenceFunc / finalize POI set]"]
    R --> S["11. doModelConfigs() -> ModelConfig, ModelConfig_bonly, discreteParams -> writeToFile()"]
```

#### Base Classes & Lifecycle Hooks (`python/PhysicsModel.py`)

| Class / Hook | Purpose & Contract |
|---|---|
| **`PhysicsModelBase`** (ABC) | Root interface. Defines all 7 lifecycle hooks: |
| └ `setModelBuilder(modelBuilder)` | Attaches `self.modelBuilder`, `self.DC`, `self.options`. Docs say "Should not be overloaded", though `HiggsJPC` and `HiggsWidth` override it to set `self.modelBuilder.doModelBOnly = False`. |
| └ `setPhysicsOptions(physOptions)` | Receives list of `--PO` strings **before** `setModelBuilder()` is called (`text2workspace.py:100–102`), so `self.modelBuilder` and `self.DC` are **not yet available** inside `setPhysicsOptions()`! |
| └ `doParametersOfInterest()` *(abstract)* | Creates POIs, helper variables, `RooFormulaVar`/`RooSpline1D` expressions, and calls `self.modelBuilder.doSet("POI", ...)`. Runs **after** `doObservables()` (so `MH` from shape workspaces may already exist!) and **before** `doNuisances()`. |
| └ `preProcessNuisances(nuisances)` | Mutates `DC.systs` list in place `(name, nofloat, pdf, args, errline)`—used e.g. to drop cross-section theory uncertainties when measuring absolute cross sections, or to append `param` constraints. |
| └ `getYieldScale(bin, process)` | Returns `0` (drop process), `1` (keep unscaled), or `str` (name of a `RooAbsReal` in `self.modelBuilder.out`). Default: `"r"` if `DC.isSignal[process]` else `1`. |
| └ `getChannelMask(bin)` | Returns name of a `RooAbsReal` (`mask_<bin>[0]`, nonzero = channel masked). Called only when `--channel-masks` is passed. |
| └ `done()` | Runs after `model_s`/`model_b` are built, immediately before `doModelConfigs()`. Used by `InterferenceModel` to locate `CMSHistFunc`/`CMSHistSum` and call `injectExternalMorph()`, and by `FloatingXSBRHiggs` to finalize dynamically discovered POIs. |
| **`PhysicsModelBase_NiceSubclasses`** | Modern mixin-friendly subclass (`PhysicsModel.py:51–92`). Replaces `doParametersOfInterest()` with cooperative `getPOIList()` and replaces `setPhysicsOptions()` with `processPhysicsOptions()`, **raising `ValueError` on any unrecognized `--PO` option** (fixing the silent-typo hazard of `PhysicsModelBase`!). Inherited by `MultiSignalModelBase`, `CanTurnOffBkgModel`, `HiggsMassRangeModel`, `InterferenceModel`, `SpinZeroHiggsBase`, `Anomalous_Interference_JHU_rw`. |
| **`PhysicsModel`** | Default single-POI implementation: creates `r[1,0,20]`, `POI="r"`, and sets/creates `MH[mass]` if `options.mass != 0`. |
| **`SMLikeHiggsModel`** | Subclass of `PhysicsModel` that overrides `getYieldScale(bin, process)` to parse `(production, decay, energy)` via `getHiggsProdDecMode()` for signal processes and delegate to abstract `getHiggsSignalYieldScale(production, decay, energy)`. |
| **`MultiSignalModel`** | Combines `MultiSignalModelBase` + `HiggsMassRangeModel`. Supports `--PO map=bin/proc:poi`, `--PO turnoff=p1,p2`, `--PO verbose`, `--PO higgsMassRange=lo,hi`, inline factory syntax `map=b/p:name=expr;...` (`;` -> `:`), and `map=b/p:super`. |

### 3.3 Comprehensive Catalog of Built-in Physics Models (`v11.1.0` + `main`)

#### A. Core & Generic Models (`HiggsAnalysis.CombinedLimit.PhysicsModel`, `InterferenceModels`, `HiggsJPC`, `QuadraticScaling`)

| `-P` Specifier | Documented `--PO` Options | Default POIs (with bounds) | Behavior / Notes |
|---|---|---|---|
| `PhysicsModel:defaultModel` | *(none)* | `r[1,0,20]` | Default model when `-P` is omitted. Linearly scales all signals by `r`, backgrounds by `1`. |
| `PhysicsModel:multiSignalModel` | `map=<bin>/<proc>:<poi\|0\|1\|name=expr\|super>`, `turnoff=p1,p2`, `verbose`, `higgsMassRange=lo,hi` | User-defined via `map=` (+ `MH` if mass range given) | Regex-matched (`re.match`, start-anchored only!) scaling of signals AND backgrounds; last match wins. |
| `InterferenceModels:interferenceModel` | `scalingData=<path.(json\|json.gz\|pkl.gz)>`, `POIs=p1[v,lo,hi]:p2[...]`, `verbose` | Non-constant `RooRealVar`s in JSON or explicit `POIs=` | Bin-by-bin quadratic interference via `CMSInterferenceFunc` injected in `done()`. Works with `CMSHistFunc` and `CMSHistSum`. |
| `HiggsJPC:twoHypothesisHiggs` | `muFloating`, `muAsPOI`, `fqqIncluded`, `fqqFloating`, `fqqRange=lo,hi`, `altSignal=<str>` *(broken!)*, `map=...`, `higgsMassRange=lo,hi`, `verbose` | `x[0,0,1]` (+ `r[1,0,4]` if `muAsPOI`, + `MH`) | Separates nominal vs `ALT` signals (`1-x` vs `x`). Sets `doModelBOnly = False`. |
| `QuadraticScaling:quad` | `scaling=<file.npy>`, `process=<p>` (repeat), `coefficient=<c>` | `<c>[0,-inf,inf]` | Single-Wilson-coefficient quadratic scaling $a_0 + a_1 c + a_2 c^2$ from `.npy` pickle dict. |
| `PhysicsModel:strictSMLikeHiggs` | *(none)* | `r[1,0,20]` | Validates SM Higgs process naming (`getHiggsProdDecMode`); warns on deprecated `VH`. |
| `PhysicsModel:floatingHiggsMass` | `higgsMassRange=lo,hi` (def `115,135`), `signalStrengthMode=poi\|nuisance\|fixed,<val>` | `r[1,0,10], MH[115,135]` | Floats $m_H$ alongside SM signal strength. |
| `PhysicsModel:floatingXSHiggs` | `modes=ggH,qqH,...`, `ttH=ggH`, `poi=...`, `higgsMassRange=lo,hi`, `{ggH,qqH,VH,WH,ZH,ttH}Range=lo:hi` | `r_<mode>` (`ggH:[0,4]`, `qqH:[0,10]`, others `[0,20]`) | Independent per-production-mode signal strengths. **Bug:** `r_WH`/`r_ZH` are created but never returned in `getHiggsSignalYieldScale`! |
| `PhysicsModel:rVrFXSHiggs` | `higgsMassRange=lo,hi` | `RV[1,-5,15], RF[1,-4,8]` | Groups fermion-induced (`ggH,ttH,bbH,tHq,tHW` $\to$ `RF`) vs boson-induced (`qqH,WH,ZH,VH,ggZH` $\to$ `RV`). |
| `PhysicsModel:floatingBRHiggs` | `modes=...`, `map=from:to`, `higgsMassRange=lo,hi` | `r_<decay>[1,0,10]` | Independent per-decay-mode signal strengths. |
| `PhysicsModel:rVFBRHiggs` / `thetaVFBRHiggs` | `modes=...`, `higgsMassRange=lo,hi` | `Rvf[1,-5,20]` (or `thetaVF`) + `r_<decay>[1,0,5]` | Ratios of boson-to-fermion production profiling per-decay rates (Cartesian vs polar $\sin\theta/\cos\theta$). |
| `PhysicsModel:floatingXSBRHiggs` | `higgsMassRange=lo,hi` | Dynamically created `r_<prod>_<decay>[1,0,10]` | One POI per `(prod, decay)` present in card; sets `POI` in `done()`. |
| `PhysicsModel:doubleRatioHiggs` / `ratioBRSMHiggs` | `modes=d1,d2` / `denominator=hww`, `higgsMassRange=lo,hi` | `rho, Rvf, rf_<d1>` / `r_<num>_<den>` | BR ratios profiling $R_{VF}$. **Bug:** `ratioBRSMHiggs` crashes with `TypeError: list - set`! |

#### B. SM Higgs Coupling Models (`LHCHCGModels.py` & `HiggsCouplings.py`)

All `LHCHCGModels` inherit `LHCHCGBaseModel` options: `dohmm=0|1` (default `True`!), `dohzg=0|1` (default `False`), `dohccgluglu=0|1` (default `False`; docs misspell `dohcchgluglu`), `bbh=dec1,dec2`, `higgsMassRange=lo,hi`, plus `BRU=0|1` (default `True`!).

| `-P` Specifier | Aliases in `HiggsCouplings.py` | Actual POIs (Code-Verified) | Description |
|---|---|---|---|
| `LHCHCGModels:K1` | `HiggsCouplings:c5` | `kappa_W[1,0,2]`, `kappa_Z[1,0,2]`, `kappa_tau[1,0,3]`, `kappa_t[1,0,4]`, `kappa_b[1,0,3]` *(note: `kappa_mu[1,0,5]` created floating but omitted from `POI`!)* | Resolved loops (`ggH`, `hgluglu`, `hgg`, `hzg`, `ggZH`, `tHq`, `tHW`), SM total width closure. |
| `LHCHCGModels:K2` | `HiggsCouplings:c7` | `K1` POIs + `kappa_g[1,0,2]`, `kappa_gam[1,0,2.5]` (+ `kappa_Zgam[1,0,5]` if `dohzg=1`) | Effective loop couplings $\kappa_g^2$, $\kappa_\gamma^2$, $\kappa_{Z\gamma}^2$; SM total width closure. |
| `LHCHCGModels:K2Width` | — | `K2` with `kappa_b` replaced by `c7_Gscal_tot[1,0.5,2]` | Floats total width $\kappa_H^2$, solving algebraically for $\kappa_b$. |
| `LHCHCGModels:K2Inv` | `HiggsCouplings:c7inv` | `K2` POIs + `BRinv[0,0,1]` | Effective loops + floating $\mathrm{BR}_{\text{inv}}$ (scales `hinv` decays and widens $\Gamma_H$). |
| `LHCHCGModels:K2InvC` | — | `K2Inv` POIs + `kappa_c[1,0,10]` | Adds independent charm Yukawa modifier $\kappa_c$. |
| `LHCHCGModels:K2InvWidth` | — | `K2Width` POIs + `BRinv[0,0,1]` | Undocumented alias combining `K2Width` + `BRinv`. |
| `LHCHCGModels:K2Undet` | — | `K2Inv` POIs + `BRundet[0,0,1]` | Adds floating undetected BSM branching ratio $\mathrm{BR}_{\text{undet}}$. |
| `LHCHCGModels:K2UndetWidth` | — | `K2Width` POIs + `BRinv`, `BRundet` | Floating total width + invisible + undetected BRs. |
| `LHCHCGModels:K3` / `K3Inv` | `HiggsCouplings:cVcF` / `cVcFinv` | `kappa_V[1,0,2]`, `kappa_F[1,-2,2]` (+ `BRinv[0,0,1]`) | 2-parameter vector/fermion coupling model (resolved loops); also creates constant per-decay `kappa_{V,F}_<dec>` hooks. |
| `LHCHCGModels:L1` | `HiggsCouplings:lambda7` | `lambda_WZ[1,0,2]`, `lambda_Zg[1,0,4]`, `lambda_bZ[1,0,4]`, `lambda_gamZ[1,0,2]`, `lambda_tauZ[1,0,4]`, `lambda_muZ[1,0,4]`, `lambda_tg[1,0,4]`, `kappa_gZ[1,0,3]` | Generic model-independent coupling ratios eliminating $\kappa_H$ assumption. |
| `HiggsCouplings:lambdadu` / `lambdalq` / `lambdafv` | `LHCHCGModels:L2` / `L2flipped` | `lambda_du, lambda_Vu, kappa_uu` / `lambda_lq, lambda_Vq, kappa_qq` / `lambda_FV, kappa_VV` (all `[1,0,2]`) | Reduced ratio models for 2HDM-like coupling structures (`LambdasReduced`). |
| `LHCHCGModels:A1`, `A2`, `B1`, `B1ZZ`, `B2`, `D1` | *(undocumented in `higgscouplings.md`)* | `mu` / `mu_V_r_F` / `mu_XS_*` / `l_*` | LHC HCG Run 1 signal strength, ratio, and degenerate-state matrix rank models (`SignalStrengths`, `SignalStrengthRatios`, `XSBRratios`, `CommonMatrixModel`). |
| `HiggsCouplings:cWZ`, `cZW`, `rWZ`, `rZW`, `lambdaWZ`, `c5ud`, `c5ql`, `cSq`, `higgsMinimal`, `partialWidths` | *(legacy / ICHEP 2012 & YR3)* | e.g. `Cz, Cwz`; `Cg, Cv, Cglu, Cu, Cd` | Outdated early-discovery models from `HiggsBenchmarkModels/*` and `LOFullParametrization.py`. Note: `higgscouplings.md` erroneously writes `c5udHiggs`/`c5qlHiggs` instead of `c5ud`/`c5ql`, and links to nonexistent `HiggsCouplings_ICHEP2012.py` (actual: `HiggsCouplings_ICHEP12.py`). |

#### C. STXS & STXS-to-EFT / SMEFT Models (`STXStoEFTModel.py`, `STXStoSMEFTModel.py`, `STXSModels.py`)

| `-P` Specifier | `--PO` Options | POIs | Description |
|---|---|---|---|
| `STXStoEFTModel:Stage0toEFT`, `Stage1toEFT`, `Stage1_1toEFT` | `freezeOtherParameters=0\|1` (def `1`), `BRU=0\|1` (def `0`), `STXSU=0\|1` (def `0`, warns outdated), `fixProcesses=b1,b2`, `higgsMassRange=x,y` | Default 8 HEL POIs: `cG_x05`, `cA_x04`, `cu_x01`, `cd_x01`, `cl_x01`, `cHW_x02`, `cHB_x01`, `cWWMinuscB_x02` (+ `cWWPluscB_x02` erroneously kept in `POI` set even when frozen!) | HEL dimension-6 parameterization for STXS Stage 0, 1, or 1.1; builds RooProduct + chunked RooAddition trees. |
| `STXStoEFTModel:AllStagestoEFT` | Same + `linearOnly=0\|1`, `useExtendedVBFScheme=0\|1`, `useLHCHXSWGStage1=0\|1` | Same 8 (or all 39 from `data/lhc-hxswg/eft/HEL/pois.txt` if `freezeOtherParameters=0`) | Combined Stages 0 + 1 + 1.1; prioritizes most recent stage for shared bins; includes hardcoded `convert_to_STXS` HZZ renamings. |
| `STXStoSMEFTModel:STXStoSMEFT` | `parametrisation=<dir>` (def `CMS-prelim-SMEFT-topU3l_22_05_05_AccCorr_0p01`), `linear_only=0\|1`, `linquad_only=0\|1`, `expand_equations=0\|1`, `stage0=0\|1`, `eigenvalueThreshold=<val>` (def `-1`), `fixProcesses=b1,b2`, `higgsMassRange=x,y` | 60+ Wilson coefficients from `pois.yaml` (e.g. `chgXE3`, `chwXE2`, `chtXEm2`, `chbox`, ...) + `l`-prefixed linear copies in `lPOI`; **all created constant at 0** | Stage 1.2 SMEFT using C++ `RooEFTScalingFunction`; supports full rational vs Taylor-expanded scaling and ATLAS prod map when `"ATLAS"` is in `parametrisation`. |
| `STXSModels:stage0`, `stage0ZZ` | `higgsMassRange=lo,hi` | `mu_XS_<P>_x_BR_<den>`, `mu_BR_<D>_r_BR_<den>` | Undocumented Stage-0 STXS cross-section $\times$ BR ratio model (`WW` or `ZZ` denominator). |

#### D. Extended / BSM Higgs & Specialty Models (Complete Code Inventory)

| `-P` Specifier | `--PO` Options | POIs | Description |
|---|---|---|---|
| `TwoHiggsModels:twoHiggsUnconstrained` | `muSMFloating`, `muSMAsPOI`, `higgsMassSM=<val>` (def `125.8`), `higgsMassRange=lo,hi`, `higgsMassRangeSM=lo,hi`, `mHAsPOI`, `mHSMAsPOI` | `r[1,0,4]` (+ `r_SM[1,0,4]` only if `muSMAsPOI`; constant `1` by default!) | Independent scaling of searched scalar (`MH`) and SM Higgs (`_SM`, `MH_SM`). |
| `TwoHiggsModels:justOneHiggs` | Same mass options | `r[1,0,4]` | Drops `_SM` processes (`scale = 0`), keeps only second Higgs. |
| `TwoHiggsModels:singletMixing` | `BSMDecays`, `UseVisibleMu`, mass options | `r[1,0,1]` (+ `BR_BSM[0,0,1]` if `BSMDecays`) | Singlet portal mixing ($\sin^2\theta \to r$, $\cos^2\theta \to 1-r$). |
| `TwoHiggsModels:singletMixingForExclusion` | `BSMDecays`, mass options | `r[1,0,10], x[1,0,1]` (+ `BR_BSM`) | Documented under wrong name `singletMixingInvisible`; scales SM by $rx$, BSM by $r(1-x)[(1-\mathrm{BR}_{\text{BSM}})]$. |
| `TwoHiggsModels:twoHiggsCvCf` | `cVRange=lo:hi`, `cFRange=lo:hi`, mass options | `CV[1,0,2], CF[1,-2,2]` | Intended $(\kappa_V,\kappa_F)$ 2-Higgs model, but `CV_SM`/`CF_SM` are unused (both scalars scale identically!). |
| `AdditionalModels:twohdm` | `thdmtype=1\|2\|3\|4`, `higgsMassRange=lo,hi` *(no brackets!)* | `cosbma[0,-1,1], tanbeta[0,0,10]` (+ `MH`) | 2HDM Types I–IV coupling modification. |
| `AdditionalModels:c8`, `cwidth` | `doHZg`, `doHInv`, `doWidth` (`cwidth`), `higgsMassRange=lo,hi` | `kV[1,0,1], ktau, ktop, kbottom, kgluon, kgamma, BRInv/Gscale` | Legacy bounded-$\kappa_V$ ($\le 1$) and width models. |
| `HiggsFermiophobic:fp` | `higgsMassRange=lo,hi` (def `115,135`) | `r[1,0,20], MH[115,135]` (`MH` always POI!) | Fermiophobic Higgs scaling ($V$-only production & decays). |
| `ChargedHiggs:brChargedHiggs` | *(none)* | `BR[0,0,1]` | $t \to H^+ b$ branching ratio model scaling `HH*`, `WH*`/`HW*`, and `tt*` background. |
| *Other undocumented built-in modules in `python/`* | — | — | `HiggsWidth:higgswidth` (off-shell $\Gamma_H$ S/B/SBI), `FloatingHiggsWidth:floatingHiggsWidth`, `InvisibleWidth.py`, `TrilinearCouplingModels:{trilinearHiggskVkF,trilinearHiggsDifferential,TrilinearHiggsKappaVKappaFSTXS12}`, `SpinZeroStructure:{spinZeroHiggs,multiSignalSpinZeroHiggs}`, `SpinZeroHiggsCTau:spinZeroHiggsCTau`, `HTTAnomalousCouplings:*`, `SingleTopModels:{K4,K5,K6,K7}`, `VEVandEpsilon:{mEpsHiggs,resolvedC6}`, `QuasiDegenerate:quasiDegenerate`, `DegenerateMatrixRank:{allmuilambda,allmuilambdas}`, `TagAndProbeModel:tagAndProbe`, `HiggsCouplingsLOSM:{cVcF,cVcFxG,cFxG}`. |

*(Note: No built-in `MSSM` or `HiggsPlusBSM` module exists in Combine `v11.1.0`; CMS MSSM benchmark models such as $m_h^{125}$ / $h\text{MSSM}$ live outside Combine in `CombineHarvester/CombinePdfs` and analysis-specific repositories using custom `PhysicsModel` subclasses with `RooSplineND`/2D ROOT workspaces.)*

### 3.4 `RooWorkspace` Internal Anatomy Produced by `text2workspace.py`

A binary workspace saved to `<out>.root` contains a single `RooWorkspace` named **`w`**. Its object graph differs across four build regimes (`python/ModelTools.py`, `python/ShapeTools.py`):

| Component | Counting (`CountingModelBuilder`) | Shape without `autoMCStats` (`ShapeBuilder`) | Shape with `autoMCStats` (`ShapeBuilder`) | Parametric / Unbinned (`ShapeBuilder`) |
|---|---|---|---|---|
| **Observables** (`observables` set) | `n_obs_bin<b>` (min 0) | `CMS_th1x[0,maxbins]` (or `CMS_th1x_<b>` if `--X-no-optimize-bins`) + `CMS_channel` (`RooCategory`) | Same as Shape | Imported PDF/dataset observables + `CMS_channel` (`CMS_fakeObs` for `FAKE` counting bins) |
| **Observed Data** | `RooDataSet` `data_obs` (1 row containing all `n_obs_bin<b>`) | `RooDataSet` `data_obs` built via `CombDataSetFactory::doneUnbinned()` indexed by `CMS_channel` | Same as Shape | Same (`CombDataSetFactory::doneUnbinned()`) |
| **Per-Process Shape** | *(none)* | `FastVerticalInterpHistPdf2` (`shape{Sig,Bkg}_<b>_<p>_morph` or `<name>Pdf`); or `RooHistPdf` if `--use-HistPdf always` | `CMSHistFunc` (`shape{Sig,Bkg}_<b>_<p>_morph` or `<name>Pdf`), plus optional `CMSHistFuncWrapper` / `CMSHistSumWrapper` (`*_wrapper`, unless `--no-wrappers`) | Imported `RooAbsPdf` (cloned as `shape{Sig,Bkg}_<p>_<b>`), optionally wrapped in `VerticalInterpPdf` or `RooMultiPdf` |
| **Per-Process Rate** | `ProcessNormalization` `n_exp_bin<b>_proc_<p>` (or `RooRealVar` if constant) | `n_exp_bin<b>_proc_<p>` $\times$ `AsymPow` (`systeff_<b>_<p>_<syst>`) in `RooProduct` `n_exp_final_bin<b>_proc_<p>` (or merged into `ProcessNormalization` if `--X-pack-asympows`) | Same, except `nominal = 1.0` (`selfNormBins`) when shape carries integral; skipped entirely if `hist-mode = 2` | `n_exp_bin<b>_proc_<p>` $\times$ imported `shape{Sig,Bkg}_<p>_<b>__norm` (double underscore!) in `n_exp_final_*` |
| **Channel Signal+Bkg PDF** | `RooAddition` `n_exp_bin<b>` $\to$ `RooPoisson` `pdf_bin<b>` | `RooAddPdf` `pdf_bin<b>[_nuis]` | `CMSHistErrorPropagator` (default) or `CMSHistSum` (`--use-histsum`) `prop_bin<b>` wrapped in `RooRealSumPdf` `pdf_bin<b>[_nuis]` with `ONE[1.0]` | `RooAddPdf` `pdf_bin<b>[_nuis]` |
| **Channel Constraints** | Single global `RooProdPdf` `nuisancePdf` multiplied once onto `modelObs_s` | `RooProdPdf` `pdf_bin<b>` combining `nuisPdfs` + `pdfbins_bin<b>` (depending on `--optimize-simpdf-constraints`: `none`/`lhchcg`/`cms`) | Same; `autoMCStats` parameters (`prop_bin<b>_bin<k>`) get `SimpleGaussianConstraint` (`[-7,7]`) or `RooPoisson` constraints in `pdfbins_bin<b>` and `group_autoMCStats` | Same |
| **Combined PDF (`model_s`, `model_b`)** | `RooProdPdf` (hierarchically chunked in blocks of 10 if `nbins > 50`!) | `RooSimultaneousOpt` (or `RooSimultaneous` if `--no-optimize-pdfs`), holding optional `mask_<b>` list and `_extraConstraints` (`cms` mode) | Same (`prop_bin<b>_bonly` built via `RooCustomizer` replacing `sigcoeffs` with `ZERO[0.0]`) | Same |
| **Metadata & Sets** | `ModelConfig`, `ModelConfig_bonly`, `POI`, `observables`, `nuisances`, `globalObservables`, `group_<name>`, `discreteParams` | Same + `CMS_channel` + `combine.{process,channel,signal}` string/bool attributes on PDFs & coeffs | Same + `group_autoMCStats`, `CachingPdf_Direct` (and `CachingPdf_NoClone` on `CMSHistSum`) | Same + `discreteParams` (`RooArgSet` of `RooCategory` indices for `RooMultiPdf`) |

#### Runtime Workspace Consumption & Snapshot Mechanics (`src/Combine.cc`)
When `combine` loads a `.root` workspace:
1. Sets `MH` to `-m` (`mass_`).
2. Loads `ModelConfig` (and `ModelConfig_bonly`, synthesizing `_model_bonly_` via `RooCustomizer` setting `POI->first() = 0` if absent unless `--noMCbonly` or `--defineBackgroundOnlyModelParameters` is given).
3. Applies `--rMin`/`--rMax` to `POI->first()` (and moves its value to the midpoint!).
4. Loads `--snapshotName <name>` if provided (overwriting parameter values; keeps snapshot `MH` unless `--overrideSnapshotMass` is set).
5. Applies `--setParameterRanges`, then `--setParameters` (unless `--X-rtd SETPARAMETERS_AFTER_NLL`), then `utils::check_inf_parameters()` (ROOT $\ge 6.30$ compatibility: converts legacy `[-1e30, 1e30]` bounds into unbounded variables).
6. Applies `--redefineSignalPOIs`: unfreezes new POIs, sets `"ignoreConstraint"` on any `<name>_Pdf`, updates `ModelConfig`, and removes new POIs from `nuisances`. Then unconditionally unfreezes every POI in `POI` (`Combine.cc:626–628`).
7. Applies `--floatNuisances` / `--freezeParameters` / `--freezeNuisanceGroups`.
8. Saves an internal **`clean`** snapshot before running toys or statistical routines, reloading `w->loadSnapshot("clean")` between toys/fits and before writing `--saveWorkspace`.

### 3.5 Workspace & Model-Relevant Runtime Defines (`--X-rtd`)

Defaults verified in `bin/combine.cpp:316–333` and `src/`:

| `--X-rtd` Define | Default | Effect on Workspace / Model Evaluation |
|---|---|---|
| `OPTIMIZE_BOUNDS` | `1` | Unbinds nuisances tagged `"optimizeBounds"` (Gaussian `lnN`/`shape`/`autoMCStats` NPs) during `FitDiagnostics`/`MultiDimFit` (`FitterAlgoBase.cc:700`). |
| `UNBOUND_GAUSSIANS` | `0` | Unbinds all Gaussian nuisances regardless of `"optimizeBounds"` tag. |
| `ADDNLL_RECURSIVE` | `1` | Recursively flattens nested `RooAddPdf`/`RooRealSumPdf` inside `CachingAddNLL`. |
| `ADDNLL_ROOREALSUM_FACTOR` / `NONORM` / `BASICINT` / `KEEPZEROS` / `CHEAPPROD` | `1` (all 5) | Controls `RooRealSumPdf` (`CMSHistErrorPropagator`/`CMSHistSum`) optimization inside `CachingAddNLL`. Turning `BASICINT=0` or `KEEPZEROS=0` breaks analytic Barlow-Beeston on some cards. |
| `ADDNLL_HISTFUNCNLL`, `ADDNLL_HFNLL`, `ADDNLL_PRODNLL`, `ADDNLL_GAUSSNLL`, `ADDNLL_HISTNLL`, `ADDNLL_CBNLL` | `1` (all 6) | Enables specialized cached C++ NLL evaluators for `CMSHistFunc`, HistFactory, `RooProdPdf`, Gaussians, histograms, and Crystal Ball PDFs. |
| `CACHINGPDF_DIRECT`, `CACHINGPDF_NOCLONE`, `CACHINGPDF_NOCHEAPCLONE` | `0` | Overrides per-object `CachingPdf_Direct`/`CachingPdf_NoClone` workspace attributes (`CMSHistSum` sets `CachingPdf_NoClone` by default). |
| `FAST_VERTICAL_MORPH` | `0` | Calls `CMSHistFunc::EnableFastVertical()` / `CMSHistSum::EnableFastVertical()` for differential vertical morph updates. *(Dangerous with `CMSInterferenceFunc` — see Section 4!)* |
| `SETPARAMETERS_AFTER_NLL` | `0` | Defers `--setParameters` until after NLL construction. |
| `GENTLE_LEE` | `0` | Replaces hard penalty on negative bin expectations in `CachingAddNLL` with a softer penalty. |
| `MINIMIZER_no_analytic` | `0` | Disables closed-form analytic Barlow-Beeston profiling of `autoMCStats` parameters, handing them to Minuit. |

### 3.6 Evolution: `v10.3.1 -> v11.1.0 -> main`

- **`v10.3.1 -> v11.1.0` (2025-11 to 2026-09):**
  - **Vectorized / Codegen NLL Readiness:** `ProcessNormalization::doEval()` added for ROOT $\ge 6.32$ vectorized evaluation (v10.5.1, PR #1221); `RooParametricHist` codegen added (v10.5.1, PR #1217); `RooListProxy` computation-graph fixes (PR #1224); `RooRealVar::removeRange()` replaced for ROOT 6.36+ (v10.6.1, PR #1243); target moved to CMSSW 16_0_0 / ROOT 6.36.07 (v11.0.0) and YR5 / `RooBernsteinFast` schema evolution (v11.1.0).
  - **`ShapeTools` Hardening:** Fixed `ShapeBuilder` caching (v10.4.1, PR #1192), immediate `safe_import` of `CMSHistFuncWrapper` (v10.4.2, PR #1194), memory leak of rebinned `TH1`s fixed via `TList::SetOwner(True)` (v10.6.0, PR #1240–1241), `nullptr` / `!=` RooAbsReal comparison fixes for modern PyROOT (v10.3.2, v10.5.1).
  - **Earlier v10 Foundation (`v10.0`–`v10.3`):** Ordered nuisance collections in `text2workspace.py` (v9.2.1/v10.0.0), `shapeU` flat shape priors (v10.1.0), `HLFactory` removed (v10.2.0), `SMHiggsBuilder` `COMBINE_SRC` fallback & `makeXS` fix (v10.2.1), Python 2 dropped (v10.3.0), `CMSInterferenceFunc` CI test added (v10.3.0).
- **`v11.1.0 -> main` Delta (2026-09-29 to 2026-11-11):**
  - **New STXS-to-EFT/SMEFT Documentation (`docs/part2/hstxsmodels.md`, commit `2105aa3`):** Officially documents `STXStoEFTModel.py` (HEL Stages 0, 1, 1.1, AllStages) and `STXStoSMEFTModel.py` (Stage 1.2 SMEFT), wired into `mkdocs.yml` under *Physics Models*.
  - **`CMSHistSumWrapper` & Analytic Integrals (`ShapeTools.py`, `src/CMSHistSumWrapper.cc`, commits `944bb51`, `34823b7`, `39f04b5`, `86f0af2`):** Fixes the gap where `--use-histsum` previously constructed `CMSHistFuncWrapper` objects incompatible with `CMSHistSum`; adds `CMSHistSumWrapper` and analytic observable integrals on both wrappers so `FitDiagnostics --saveShapes` matches `CMSHistErrorPropagator`.
  - **Channel Masking & Codegen on RooFit NLL Backends (`src/ChannelSumNLL.cc`, commit `cf375fc`):** Brings `--channel-masks` and automatic differentiation (`codegen`) gradients to non-default RooFit NLL backends.
  - **`ShapeTools.py` & `ModelTools.py` Fixes:** Checks empty data histograms (`hasNorm` flag, commit `4d199a0`) so non-zero datacard `observation` is not silently ignored when a data histogram has integral 0; stops stripping `_prod` suffixes from `autoMCStats` process names (commit `0c1c611`); removes obsolete `len(X) > 1000` factory warning in `ModelTools.py` (commit `290c340`); fixes `DatacardParser.py` tuple-vs-list bug breaking `Datacard.renameNuisanceParameter` (commit `1f85345`); documents `shapeU` (`170831c`) and `nuisances_prefit_res` (`6983f28`).

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

Combine's Python model layer was written organically across 14+ years of LHC Run 1–3 Higgs combinations (notice `# not using 'super(x,self).__init__' since I don't understand it` copy-pasted verbatim across 16 classes in `PhysicsModel.py`, `LHCHCGModels.py`, `AdditionalModels.py`, `HiggsFermiophobic.py`, and `STXSModels.py`). Source inspection revealed numerous critical bugs, silent traps, and doc-vs-code mismatches:

### 4.1 Critical Bugs & Silent Physics Corruptions in Built-In Models

1. **Silent Unconstrained Floating Parameters under Default `BRU=1` (`SMHiggsBuilder.py:279–304`, `LHCHCGModels.py:408`):**
   `K1`–`K3Inv`, `L1`, `L2`, and `TrilinearHiggsKappaVKappaF` enable `BRU=True` by default, calling `SMHiggsBuilder.makePartialWidthUncertainties()`. That method creates 10 `RooRealVar`s (`param_alphaS`, `param_mB`, `param_mC`, `param_mt`, and 6 `HiggsDecayWidthTHU_*`, all in `[-7, 7]`) **without creating Gaussian constraint PDFs or adding them to `nuisances`/`globalObservables`!** They are only constrained if the datacard itself includes `param` / `lnN` lines with those exact names (e.g., via `data/lhc-hxswg/BRU_rules`). Running `K1`/`K2`/`K3`/`L1` on any standalone datacard without those lines silently introduces **10 unconstrained flat parameters** that can absorb coupling shifts!
2. **Trigonometric Sign Bug & `0/0` NaN Initialization in `TwoHDM` (`AdditionalModels.py:315–357`):**
   - Line 336 computes `expr::tana("(@0*@1-@2)/(@1-@0*@2)", tanbeta, cosbma, kV)`, i.e. $\frac{\tan\beta\cos(\beta-\alpha) - \sin(\beta-\alpha)}{\cos(\beta-\alpha) - \tan\beta\sin(\beta-\alpha)}$ with a **minus sign** in the denominator instead of the correct identity $\tan\alpha = \tan(\beta - (\beta-\alpha)) = \frac{\tan\beta\cos(\beta-\alpha) - \sin(\beta-\alpha)}{\cos(\beta-\alpha) + \tan\beta\sin(\beta-\alpha)}$. In the alignment limit ($\cos(\beta-\alpha)=0$, $\sin(\beta-\alpha)=1$), this yields $\tan\alpha = +\cot\beta$ instead of $-\cot\beta$, flipping the sign of $\kappa_d = -\sin\alpha/\cos\beta$ to **$-1$ instead of $+1$** in Type 2/4 and reversing $t$–$b$ loop interference!
   - Furthermore, lines 315–316 initialize `cosbma[0,-1,1]` and `tanbeta[0,0.0,10]` at `(0, 0)`, where `sinb = 0` and `ku = cosa/sinb = 1/0 = inf/NaN` on workspace creation!
3. **`TwoHiggsCvCf` Copy-Paste Bug (`TwoHiggsModels.py:322–323, 377–395`):**
   `doParametersOfInterest()` defines `CV_SM = sqrt(1 - CV^2)` and `CF_SM = (1 - CV*CF)/CV_SM`, then **never uses them**; `getHiggsYieldScaleSM()` and `getHiggsYieldScale()` are identical copy-pastes that scale both the SM and BSM Higgs bosons by the same `(CV, CF)` function!
4. **`FloatingXSHiggs` Dead `r_WH` / `r_ZH` POIs (`PhysicsModel.py:495–500, 544–545`):**
   `doParametersOfInterest()` creates `r_WH` and `r_ZH` when `WH`/`ZH` are in `--PO modes=...` (and `physicsmodels.md:77` advertises them), yet `getHiggsSignalYieldScale()` maps `["WPlusH","WMinusH","WH","ZH","VH","ggZH"]` strictly to `"r_VH" if "VH" in self.modes else 1`—so `r_WH` and `r_ZH` scale **nothing** (flat directions!).
5. **Hardcoded `os.environ["CMSSW_BASE"]` Crashes Standalone/Conda/Pixi Builds:**
   Both `STXStoSMEFTModel.py` (lines 521, 565, 568 — despite instantiating `self.SMH`!) and `HiggsFermiophobic.py` (line 40) access `os.environ["CMSSW_BASE"]` directly instead of `self.SMH.datadir`, crashing with `KeyError: 'CMSSW_BASE'` in Combine v11.1.0 standalone CMake/Conda/Pixi environments.
6. **Silent Broken Built-in Models & Options:**
   - `PhysicsModel:ratioBRSMHiggs` (`PhysicsModel.py:919`): executes `self.modes - {self.denominator}` where `self.modes` is a `list` (`SM_HIGG_DECAYS`) $\to$ guaranteed `TypeError`.
   - `HiggsJPC:twoHypothesisHiggs` (`HiggsJPC.py:82`): `--PO altSignal=foo` does `po.split(",")[1]` instead of `split("=")` $\to$ `IndexError`.
   - `LHCHCGModels` (`LHCHCGModels.py:59`): `--PO bbh=...` references undefined local `bbH_pdf` instead of `self.bbH_pdf` $\to$ `NameError`.
   - `LHCHCGModels` (`SignalStrengthRatios:285`, `XSBRratios:348`, `XSBRratiosAlternative:1107`): unconditionally overwrite `self.POIs` after `--PO poi=...` was parsed; `CommonMatrixModel:1197` turns `self.POIs` from `list` to `str` and crashes on `.append()`.
   - `STXStoEFTModel.py:616–619` (`Stage0/1/1_1toEFT`): forgets to strip frozen `cWWPluscB_x02` from the `POI` set (unlike `AllStagestoEFT`), and `STXStoSMEFTModel.py:198` catches nonexistent `yaml.YAMLERROR` (should be `yaml.YAMLError`).

### 4.2 Documentation-vs-Code Discrepancies (Confirmed in `v11.1.0` + `main`)

| Documentation Claim | Actual Code Reality |
|---|---|
| `higgscouplings.md`: `--PO dohmm`, `--PO dohzg`, `--PO dohcchgluglu`, `--PO BRU` | Code checks `dohmm=`, `dohzg=`, `dohccgluglu=` (no `h` after `cch`!), `BRU=` — **bare flags without `=1` are silently ignored!** Worse, `BRU` and `dohmm` default to **`True`**, opposite to what the doc states! |
| `higgscouplings.md`: `kappa_mu` and `kappa_Zg` in `K1`/`K2` POI tables; `kapppa_gam` typo | `kappa_mu` is created floating but **omitted from `POI` set**; `kappa_Zg` does not exist (only `kappa_Zgam` when `dohzg=1`); `MH` is never added to `POI` in `Kappas`/`Lambdas`. |
| `higgscouplings.md`: `c5udHiggs`, `c5qlHiggs` in `HiggsCouplings_ICHEP2012.py` | Actual instances are `HiggsCouplings:c5ud` and `HiggsCouplings:c5ql` (from `HiggsBenchmarkModels/FermionSectorModels.py`); ICHEP file is `HiggsCouplings_ICHEP12.py`. |
| `bsm-higgs-models.md`: `singletMixingInvisible` | Does not exist; actual instance is `TwoHiggsModels:singletMixingForExclusion`. |
| `bsm-higgs-models.md`: `singletMixing` scales SM by `r`, BSM by `1-r`; `UseVisibleMu` gives SM `1-r(1-BR_BSM)` | Backwards and wrong formula: BSM gets `r`, SM gets `1-r`; `UseVisibleMu` gives SM `max(0, 1 - r/(1 - BR_BSM))`. |
| `bsm-higgs-models.md`: `--PO higgsMassRange=[low,high]` for `twohdm` and `fp`; `fp` POI is only `r` | Square brackets crash `float("[120")`! Correct syntax is `higgsMassRange=120,130`. In `fp`, `MH` is **always** in `POI` (`r,MH`). |
| `bsm-higgs-models.md`: `twoHiggsUnconstrained` has POIs `r, r_SM` and `--PO N/A` | `r_SM` is constant `1` unless `--PO muSMFloating` or `--PO muSMAsPOI` is supplied. |
| `model_building_exercise.md:391–392`: calls `doSet("POI", "f")` then `doSet("POI", "r")` | Second `defineSet("POI", ...)` fails/overwrites instead of appending; tutorial also swaps `scale_qqH` and `scale_ggH` relative to its own equation. |

### 4.3 Subtle Architectural, Order-Dependence & Numerical Traps

1. **Silent Unknown `--PO` Options:** Every `PhysicsModel` subclass that inherits directly from `PhysicsModel` / `SMLikeHiggsModel` (instead of `PhysicsModelBase_NiceSubclasses`) loops `if po.startswith(...)` with **no `else` branch**—a single-character typo in `--PO` silently builds the wrong physics model with exit code 0!
2. **`MultiSignalModel` Unanchored Regex Suffix Matching (`PhysicsModel.py:179`):** `re.match(pattern, f"{bin}/{process}")` anchors at the start (`^`) but **not the end (`$`)**! Thus `--PO 'map=.*/ggH:r'` unexpectedly matches `bin1/ggH_hgg`, `bin1/ggH_bkg`, or `bin1/ggH_ALT` unless the user explicitly writes `ggH$`.
3. **Datacard Filename as Implicit Physics Input (`PhysicsModel.py:303, 335`):** `getHiggsProdDecMode()` inspects `options.fileName + ":" + bin` to guess decay mode and center-of-mass energy (`7TeV`/`8TeV`/`13TeV`/`14TeV`, defaulting to `13TeV` — no `13p6TeV` for Run 3!). Renaming a datacard file (e.g., `card_hgg_test.txt` vs `card.txt`, or putting a card in a directory whose path contains `hbb` or `8TeV`!) can **change the physics model scaling or cause a validation crash** (`contains multiple known decay names / energies`)!
4. **Double Invocation of `getYieldScale(bin, process)`:** In `ShapeBuilder`, `getYieldScale()` is called **twice** per `(bin, process)`—once in `ModelBuilder.doExpectedEvents()` (`ModelTools.py:906`) and again in `ShapeBuilder.doIndividualModels()` (`ShapeTools.py:124`) to check `== 0`. Any custom `PhysicsModel` that creates RooFit objects or mutates state inside `getYieldScale()` without checking `if not self.modelBuilder.out.function(name):` will fail or duplicate objects!
5. **`--rMin`/`--rMax` Order Trap with `--redefineSignalPOIs` (`src/Combine.cc:472–623`):** `--rMin`/`--rMax` modify `POI->first()` *before* `--redefineSignalPOIs` and *before* `--snapshotName`. In multi-POI models, `--rMin`/`--rMax` target the wrong POI and reset it to the range midpoint; users must use `--setParameterRanges`.
6. **Silent Unfreezing of All POIs on Load (`src/Combine.cc:626–628`):** `STXStoSMEFT` explicitly calls `setConstant(True)` on all ~60 Wilson coefficients during `text2workspace.py`, yet `Combine.cc` unconditionally calls `setConstant(0)` on every variable in `ModelConfig::GetParametersOfInterest()` on load! Running `combine` on a `STXStoSMEFT` workspace without `--redefineSignalPOIs` (or `--freezeParameters`) silently floats all ~60 correlated EFT coefficients at once!
7. **Workspace Bloat & Evaluation Bottlenecks:**
   - `STXStoEFTModel.py` constructs thousands of `RooProduct` + 15-term chunked `RooAddition` nodes via `RooWorkspace::factory()` (slow workspace creation, giant ROOT files, poor caching).
   - `ShapeBuilder` with `--optimize-simpdf-constraints=none` (the **default**!) attaches a full copy of `nuisancePdf` to **every single channel PDF**, blowing up graph size and `text2workspace.py` runtime quadratically in $N_{\text{channels}} \times N_{\text{nuisances}}$ for large combinations (hence why LHC combinations require `--optimize-simpdf-constraints=cms` or `lhchcg`).
   - `text2workspace.py --fix-pars` hardcodes `arg.GetName() != "r"` (`ShapeTools.py:440`), freezing every POI of any non-`r` physics model.
8. **Numerical Traps in `RooEFTScalingFunction` and `CMSHistFunc` External Morphs:**
   - **`RooEFTScalingFunction` Raw-Pointer Serialization & Copy-Constructor Bug (`interface/RooEFTScalingFunction.h:25`, `src/RooEFTScalingFunction.cc:63–70`):** `vcomponents_` stores raw `RooAbsReal*` pointers, is not marked transient (`//!`), and the copy constructor shallow-copies `vcomponents_(other.vcomponents_)` instead of re-binding pointers from the cloned `this->terms_` `RooListProxy`! Furthermore, `Tokenize("_")` leaks two `TObjArray`s per quadratic term and breaks if any POI name contains `_`.
   - **`CMSHistFunc` `FAST_VERTICAL_MORPH` vs `CMSInterferenceFunc` (`src/CMSHistFunc.cc:563–574, 613`):** Once `enable_fast_vertical_` sets `fast_vertical_ = true` after the first evaluation, `if (!fast_vertical_)` is skipped permanently, silently freezing `external_morph_` (`CMSInterferenceFunc`) at its initial POI evaluation!
   - **`CMSHistSum::injectExternalMorph` Index-Out-of-Bounds Bug (`src/CMSHistSum.cc:770–773`):** When replacing an existing external morph at process index `idx`, line 772 calls `external_morphs_.replace(external_morphs_[idx], morph)` using the *process* index `idx` to index into `external_morphs_` (which is indexed by insertion order `0..k-1`), causing out-of-bounds access if `idx >= external_morphs_.getSize()`.

### 4.4 Concrete Source-Verification Follow-Up Items (For C++ Deep-Dive Audits)

1. Verify how ROOT I/O streams `RooEFTScalingFunction::vcomponents_` (`std::map<std::vector<RooAbsReal*>, double>`) across `writeToFile()` $\to$ `combine` reload and `RooCustomizer` cloning (e.g., when `--no-b-only` triggers `_model_bonly_` synthesis or `CachingSimNLL` clones PDFs).
2. Verify whether `CMSHistFunc::EnableFastVertical()` (`--X-rtd FAST_VERTICAL_MORPH`) silently breaks `InterferenceModels:interferenceModel` in a real fit/scan, and check if `CMSHistSum::updateCache()` has the same fast-vertical bypass for `external_morphs_`.
3. Audit `CachingSimNLL` handling of the `"ignoreConstraint"` attribute set by `--redefineSignalPOIs` (`Combine.cc:609`) across both the default `combine` NLL backend and the new `main` `ChannelSumNLL` / `codegen` backends.
4. Confirm exact behavior when `BRU=1` (default in `K1`/`K2`/`K3`/`L1`) is run without `BRU_rules` in `combine -M MultiDimFit`: verify whether `param_mB`, `HiggsDecayWidthTHU_*` are indeed left floating unconstrained in `Minuit2`.

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Are Taught & Expected to Run the Workflow

CMS physicists follow a rigid, multi-stage **two-tool pipeline** (`docs/part2/physicsmodels.md`, `docs/model_building_tutorial2024/model_building_exercise.md`):

1. **Datacard assembly:** Produce per-category counting/shape cards with standardized process names (e.g., `ggH_hgg`, `qqH_GE2J_MJJ_350_700_hzz`), then merge them with `combineCards.py ch1=c1.txt ch2=c2.txt > combined.txt`.
2. **Workspace compilation (`text2workspace.py`):** Translate text + ROOT histograms into a compiled binary `RooWorkspace` (`w`) applying a `PhysicsModel`:
   ```sh
   text2workspace.py combined.txt -m 125 \
     -P HiggsAnalysis.CombinedLimit.PhysicsModel:multiSignalModel \
     --PO verbose \
     --PO 'map=.*/ggH.*:r_ggH[1,-5,5]' --PO 'map=.*/qqH.*:r_qqH[1,-5,5]' \
     --channel-masks -o ws.root
   ```
3. **Runtime POI slicing (`combine`):** Because building a large workspace takes minutes to hours, physicists compile **one "uber-workspace"** (e.g., with 60 SMEFT Wilson coefficients or 30 STXS bins) and then carve out 1D/2D fits at runtime using `combine` CLI overrides:
   ```sh
   combine -M MultiDimFit ws.root --algo grid --points 50 \
     --redefineSignalPOIs chgXE3 \
     --setParameters chgXE3=0,chwXE2=0,... \
     --setParameterRanges chgXE3=-0.2,0.2 \
     --freezeParameters allConstrainedNuisances  # or freeze non-scanned POIs
   ```
4. **Inspection & debugging:** Open `ws.root` interactively in ROOT (`w->Print()`, `w->pdf("model_s")->Print("t")`), run `--just-check-physics-model`, or pass `-v 3` to inspect GraphViz `.dot` graphs.

### 5.2 How Physicists Extend Combine in Practice

Because Combine's declarative datacard syntax (`rateParam`, `extArg`) only scales individual `(bin, process)` cells linearly or via simple RooFormulaVars without access to structured metadata (production/decay tables, interference matrices, theory spline libraries, conditional nuisance pruning), almost every major CMS physics interpretation requires writing a **custom Python `PhysicsModel` subclass** dropped onto `PYTHONPATH`:

- **SMEFT / Dimension-6 EFT quadratic scaling:** Either per-process/per-bin `RooFormulaVar` (`1 + A*c + B*c^2` as taught in `model_building_exercise.md` and `QuadraticScaling.py`), `RooEFTScalingFunction` (`STXStoSMEFTModel.py`), or `CMSInterferenceFunc` (`InterferenceModels:interferenceModel`) when kinematics change within a histogram.
- **Di-Higgs ($HH$) $\kappa_\lambda$ / $\kappa_{2V}$ / $c_2$ interference:** Decomposing $ggF \to HH$ (3 diagrams: box, triangle, interference $\propto \kappa_t^4, \kappa_t^2 \kappa_\lambda^2, \kappa_t^3 \kappa_\lambda$) or VBF $HH$ (6 terms in $\kappa_V^2, \kappa_V\kappa_\lambda, \kappa_{2V}$) via either positive-template linear combinations (e.g., 3 or 6 benchmark MC samples weighted by closed-form rational coefficients in `HiggsAnalysis.CombinedLimit`-style external `HHModel.py` repositories) or `interferenceModel` JSON matrices.
- **Differential & STXS cross sections / unfolding:** Mapping truth-level generator bins (process columns) to per-bin signal strengths `r_bin0..r_binN`, optionally adding Tikhonov regularization via `constr` lines or coupling to `LHCHCGModels`/`STXStoSMEFT`.
- **Resonant & dark-matter BSM models (MSSM, NMSSM, 2HDM+$a$, $Z'$):** Loading precomputed theory cross-section $\times$ BR splines (`RooSpline1D`/`RooSplineND`) from external ROOT workspaces as functions of $(m_A, \tan\beta)$ or $(m_{\text{med}}, m_{\text{DM}})$, summing multiple overlapping resonances ($h, H, A$), and turning off/recomputing SM theory uncertainties in `preProcessNuisances()`.

### 5.3 Conventions That Feel Familiar vs. Severe Ergonomic Pain

**Familiar conventions physicists expect:**
- Signal vs background partition (`process id <= 0` vs `> 0`) and default single-POI `r` without needing to write a model at all.
- Declarative mapping of `(channel, process)` patterns to named POIs with `[val, min, max]` bounds (`multiSignalModel` mental model) and special `0` (drop) / `1` (keep unscaled) semantics.
- Separation of **model compilation** (define all POIs and scaling algebra once) from **statistical query** (scan one POI while profiling or freezing others, masking control/signal channels on the fly).
- Standard SM Higgs naming conventions (`ggH`, `qqH`, `WH`, `ZH`, `ttH`, `_hgg`, `_hzz`, STXS bin names).

**Severe UX pain & boilerplate in Combine:**
1. **Imperative RooFit Factory String Programming:** Writing a custom `PhysicsModel` forces physicists to assemble C++/TFormula strings inside Python (`self.modelBuilder.factory_('expr::name("@0*@0*@1/@2", ...)')`) with positional `@0, @1, ...` indexing, fragile string quoting, zero static checking, and cryptic RooFit crashes on typos.
2. **Environment & Path Fragility:** Requiring `PYTHONPATH`/`PYTHON3PATH` hacks (and `CMSSW_BASE` hardcoded in shipped models!), non-obvious `module:instance` syntax (passing a class name instead of a pre-instantiated singleton raises an unhelpful runtime error), and silent absorption of misspelled `--PO` flags.
3. **Opaque, Slow Binary Workspaces:** A `RooWorkspace` is an opaque C++ serialization blob; inspecting which scaling expression landed on which `(bin, process)` requires launching ROOT C++ Cling and grepping `w->Print()` (even `--PO verbose` is inconsistent across models). Rebuilding a workspace after changing a single POI range or adding a process can take tens of minutes.
4. **Hazard-Prone Naming Heuristics:** Coupling/STXS models silently parse process names, bin names, **and the datacard filename** with brittle regexes (e.g., `STXStoEFTModel.py`'s `# hzz: NIGHTMARE` patch block, hardcoded 2016/2017/2018 year stripping, missing `13p6TeV`).
5. **CLI Impedance Mismatch Between `text2workspace.py` and `combine`:** Options like `--rMin`/`--rMax` vs `--setParameterRanges`, `--expectSignal` vs `--setParameters`, `--no-b-only` vs `ModelConfig_bonly` fallback, and automatic POI unfreezing on load constantly trip up even experienced analysts.
6. **No Built-in Declarative Scaling Schema:** Even simple quadratic EFT or $HH$ linear-combination scalings force physicists to maintain hundreds of lines of copy-pasted Python `PhysicsModel` scripts across CMS PAG GitLab repos—only `interferenceModel` (v9.2+) and `STXStoSMEFT` (v9.2+, YAML/JSON-driven) began moving toward data-driven JSON/YAML model specs.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Grounded directly against `combine_fit_baseline.md` (`combine-fit` v0.3.2):

| Feature / Method / Construct | Combine v11.1.0 (+`main`) Behavior | `combine-fit` v0.3.2 Status | Nuances & Notes |
|---|---|---|---|
| **Default single-POI model (`r`)** | `PhysicsModel:defaultModel`: linearly scales all `id <= 0` signals by `r[1,0,20]`, backgrounds by `1`; supports negative `r` via `--rMin`. | **Partial** | `combine-fit` implements single-POI `r >= 0` directly from datacards (matches Combine `r` bounds in `combine-fit combine`), but refuses negative `--rMin` and ranges starting above `0` (except `MultiDimFit --algo grid`). |
| **`text2workspace.py` / Binary `RooWorkspace` I/O** | Compiles datacards + shapes + `PhysicsModel` into binary `RooWorkspace` (`w`, `ModelConfig`, `ModelConfig_bonly`, snapshots); `combine` runs on `.root` workspaces directly. | **Intentionally Divergent / Missing** | `combine-fit` intentionally compiles and fits directly from text datacards + ROOT shape histograms via `hep-root` (no ROOT/RooFit runtime, sub-second fits). However, reading pre-built `.root` `RooWorkspace` inputs (e.g. from external parametric analyses or custom `PhysicsModel`s) is **Missing** (only reads shapes/norms inside `validate`). |
| **Custom Python `PhysicsModel` (`-P`, `--PO`)** | Arbitrary Python `PhysicsModelBase` subclasses (`doParametersOfInterest`, `preProcessNuisances`, `getYieldScale`, `getChannelMask`, `done`). | **Missing** | Explicitly listed as "Not yet: physics models (`-P`), RooWorkspace input" in `combine-fit` README. |
| **Multi-POI / `multiSignalModel` (`--PO map=...`)** | Assigns arbitrary independent POIs, `0` (drop), `1` (fixed), or RooFit expressions to regex-matched `(bin, process)` pairs; supports multi-POI `MultiDimFit` & `--redefineSignalPOIs`. | **Missing** | `combine-fit` has a single hardcoded POI `r` (`model.rs`); arbitrary multi-POI definitions, process dropping (`0`), and `--redefineSignalPOIs` are not yet supported. Note: `rateParam` formulas *do* allow arbitrary floating rate factors on `(bin, process)` pairs, partially overlapping simple scaling use cases, but cannot act as POIs in limits/scans/impacts. |
| **Channel masking (`--channel-masks`, `mask_<bin>`)** | `text2workspace.py --channel-masks` adds `mask_<b>[0]` vars to `RooSimultaneousOpt` (and `ChannelSumNLL` on `main`) to toggle channels at fit/Asimov time without rebuilding workspace. | **Missing** | No channel-masking mechanism exists yet in `combine-fit`. |
| **Signal–background & multi-process interference (`interferenceModel`, `CMSInterferenceFunc`, `HiggsWidth`)** | Both 3-template positive decomposition (`sqrt(r)`, `r-sqrt(r)`, `1-sqrt(r)`) and C++ `CMSInterferenceFunc` per-bin quadratic form $y_0(\vec{\mu}^\top M \vec{\mu})$ via JSON/pickle. | **Missing** | No per-bin quadratic interference morphing (`CMSInterferenceFunc`) and no POI-dependent formula expressions scaling signal/background templates (though `rateParam` formulas exist for non-POI parameters). |
| **Two-hypothesis testing (`HiggsJPC:twoHypothesisHiggs`)** | Continuous mixing POI `x` in `[0,1]` scaling nominal vs `ALT` signals by `(1-x)` vs `x`, with `doModelBOnly=False`. | **Missing** | No built-in two-hypothesis `x`/`1-x` model or LEP-style fixed-point hypothesis test routine. |
| **SM Higgs coupling $\kappa$/$\lambda$ models (`LHCHCGModels:K1..K3Inv, L1`, `HiggsCouplings:lambdadu/lq/fv`)** | Built-in YR3/YR4 spline-backed $\kappa$-framework and coupling-ratio models with resolved/effective loops, `BRinv`/`BRundet`, floating total width, and `BRU` partial-width uncertainties. | **Missing** | No built-in Higgs coupling physics models or LHC HXSWG YR4/YR5 spline tables. |
| **STXS & STXS-to-EFT / Stage 1.2 SMEFT (`STXStoEFTModel`, `STXStoSMEFTModel`, `RooEFTScalingFunction`)** | HEL Stages 0/1/1.1/AllStages and Stage 1.2 SMEFT (`pois.yaml`, `prod.json`, `decay.json`), linear vs linear+quadratic, full rational vs Taylor-expanded scaling. | **Missing** | No STXS/EFT/SMEFT parameterization loader or polynomial scaling engine. |
| **Extended / BSM Higgs models (`TwoHiggsModels`, `twohdm`, `fp`, `brChargedHiggs`, `TrilinearCouplingModels`)** | Built-in singlet mixing, 2-Higgs, 2HDM Types I–IV, fermiophobic, charged Higgs ($t\to H^+b$), and $\kappa_\lambda$ models. | **Missing** | None of these domain-specific BSM models are implemented. |
| **`ProcessNormalization` & `rateParam` / `extArg` / `param` / `flatParam`** | `ModelTools.py` creates `ProcessNormalization` combining nominal, POI scale, `rateParam` (number/formula/extWS), `extArg`, symmetric & asymmetric `lnN`/`lnU`, `gmN`, `gmM`, `trG`, `dFD`. | **Partial** | `combine-fit` **covers** `lnN` (sym/asym with exact v10.3.1 `logKappaForX`), `lnU`, `gmN`, `rateParam` (number/range/formula), `extArg` (number/range/`[const]`), `param`, `flatParam`, and `group` (`=`/`+=`), matching `ModelTools.py` precedence! **Missing:** external ROOT workspace `extArg`/`rateParam` imports (`file.root:ws`), `gmM`, `trG`, `unif`, `dFD`/`dFD2`, `constr`, `nuisance edit`, `discrete` (`RooMultiPdf`). |
| **Binned template engine (`CMSHistFunc`, `CMSHistErrorPropagator`, `CMSHistSum`, `FastVerticalInterpHistPdf2`)** | Supports `TH1` shapes, vertical quad-linear (`shape`) and log-quad-linear (`shapeN`) morphing, `shapeU` flat shape priors, `autoMCStats` (BB-lite + per-process Gaussian/Poisson below threshold), horizontal morphing, and `CMSHistFuncWrapper`/`CMSHistSumWrapper`. | **Partial** | `combine-fit` **covers** `TH1` binned templates, `shape`/`shapeN`/`shapeU`/`shape?` vertical morphing, `autoMCStats` (analytic BB-lite + below-threshold per-process Gaussian & Poisson), and `CMSHistErrorPropagator`-matching covariance propagation! **Missing:** horizontal morphing, 2D `FastVerticalInterpHistPdf2D2`, `RooDataHist`/`RooDataSet`/`TTree` shapes, `RooParametricHist`, parametric analytical PDFs, `DataFrameWrapper` shapes, `CropUnderflows` `1e-9` padding (intentionally omitted). |
| **Workspace snapshots & parameter overrides (`--snapshotName`, `--saveWorkspace`, `--setParameters`, `--setParameterRanges`, `--freezeParameters`)** | Full snapshot save/load (`clean`, `MultiDimFit`), regex/group parameter selection (`rgx{...}`, `var{...}`, `allConstrainedNuisances`), `--redefineSignalPOIs`, `--floatNuisances`. | **Partial** | `combine-fit combine` supports `--setParameters`, `--setParameterRanges`, `--freezeParameters` (for explicit named non-autoMCStats parameters, matching Combine's range/ordering semantics!). **Missing:** snapshots (`--snapshotName`/`--saveWorkspace`), `--redefineSignalPOIs`, regex/pattern matching (`rgx{...}`, `var{...}`, `allConstrainedNuisances`), freezing `autoMCStats` bin parameters, `--freezeNuisanceGroups`. |
| **`text2workspace.py` CLI validation & lint options (`--X-no-jmax`, `--X-allow-no-signal`, `--X-allow-no-background`, `--just-check-physics-model`)** | Basic parser toggles + `ValidateDatacards.py` (in CombineHarvester). | **Partial / Superior (for datacards)** | `combine-fit validate` implements all 11 CombineHarvester `ValidateDatacards.py` checks plus exhaustive datacard/shape syntax checking, and `combine-fit lint` predicts fit pathologies ahead of time; however, `text2workspace.py` itself and its `--X-allow-no-signal` / `--X-allow-no-background` / `--X-exclude-nuisance` / `--X-rescale-nuisance` / `--keyword-value` flags are not exposed as a separate CLI tool. |
| **Workspace/NLL `--X-rtd` defines** | 30+ runtime defines tuning NLL caching, bounds optimization, analytic BB-lite, and minimizer behavior. | **Partial (Intentionally Divergent on internal caches)** | `combine-fit combine` accepts compute-only defines (`ADDNLL_*`, `MINIMIZER_*`, `FITTER_*`) and faithfully reproduces `MINIMIZER_no_analytic` behavioral differences; refuses semantic-changing defines (`UNBOUND_GAUSSIANS=1`, `OPTIMIZE_BOUNDS=0`, `ADDNLL_ROOREALSUM_BASICINT=0`, unknown defines) rather than silently diverging. |
