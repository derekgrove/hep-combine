# CMS Combine v11.1.0 (+ `main`) Deep-Dive — Module 02: Datacards, Systematics, Validation & `autoMCStats`

- **Study Worker:** Worker 1B (Datacards, Systematics, Validation & `autoMCStats`)
- **Target Version:** CMS Combine `v11.1.0` (2026-09-28) + `v11.1.0 -> main` delta (through 2026-11-11)
- **Baseline Comparison:** `combine-fit` `v0.3.2` ([combine_fit_baseline.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md))
- **Scope:** Full ASCII datacard syntax and semantics, every systematic and directive type, template vertical morphing, `autoMCStats` / Barlow-Beeston-lite (construction, threshold switching, analytic minimization, and `CMSHistErrorPropagator` vs. `CMSHistSum`), channel masking, `combineCards.py`, `ValidateDatacards.py` / `ValidationTools.cc`, sanity-check scripts, and the `part6` in-browser viewers (`view_datacard.html`, `view_cov_json.html`).

---

## 1. Scope & Source Coverage Table

### 1.1 Assigned Primary Sources (Read Verbatim to EOF)

| Source File | Lines | Coverage Confirmation |
|---|---:|---|
| `combine_v11_1_0/docs/part2/settinguptheanalysis.md` | 738 | Read completely (paginated bytes 0–46080 and 46080–58386): counting cards, shapes, template morphing, parametric PDFs, `RooParametricShapeBinPdf`, `rateParam`, `extArg`, `nuisance edit`, `group`, `combineCards.py`, Python `Datacard` API, `systematicsAnalyzer.py`, `printWorkspaceNormalisations.py`. |
| `combine_v11_1_0/docs/part2/bin-wise-stats.md` | 90 | Read completely: `autoMCStats` syntax, `threshold`/`include-signal`/`hist-mode`, BB-lite algorithm, example `text2workspace.py` log, analytic minimization (`MINIMIZER_no_analytic`), `CMSHistFunc` / `CMSHistErrorPropagator` / `CMSHistFuncWrapper`. |
| `combine_v11_1_0/docs/part2/runcard.py` | 101 | Read completely: programmatic `Datacard()` construction template corresponding to `realistic-counting-experiment.txt` and `text2workspace.py --dump-datacard`. |
| `combine_v11_1_0/docs/part3/validation.md` | 254 | Read completely: `ValidateDatacards.py` CLI usage, `printLevel` 0–3, `--readOnly`, JSON schemas and prose for 8 checks, interpretation guidance. |
| `combine_v11_1_0/docs/part6/in_browser_tools.md` | 62 | Read completely: jsROOT link, Datacard Viewer feature list, Covariance Viewer feature list, and `.cov.json` schema (`labels`, `cov`/`cor`, `qual`). |
| `combine_v11_1_0/docs/part6/view_datacard.html` | 844 | Read completely (lines 1–800 and 801–844): Vue 2 + Less 3 client-side datacard parser, filter DSL, multi-column sorting, HSL color scales, blind-by-default observation toggle, `rateParam`/`autoMCStats`/`extArg`/`nuisance edit` rendering, and parser edge cases. |
| `combine_v11_1_0/docs/part6/view_cov_json.html` | 444 | Read completely: Vue 2 + Less 3 `.cov.json` validator, off-diagonal threshold filter, regex label replacement + collision detector, `_`-split token clustering, and heatmap rendering. |
| `v11_to_main_docs.diff` | 245 | Read completely: `settinguptheanalysis.md` additions documenting `shapeU` (and cross-link from `lnU`), `nonstandard.md` flat-constraint pre-fit uncertainty clarification, `commonstatsmethods.md` HybridNew accuracy fix, `hstxsmodels.md` addition, `mkdocs.yml` update. |
| `combine_fit_baseline.md` | 617 | Read completely (paginated bytes 0–46080 and 46080–52606): `combine-fit` v0.3.2 CLI, datacard parser, likelihood, ranges, `autoMCStats`, `validate` (3 layers), and known gaps. |

### 1.2 Supplementary Source-Code & Release Files Verified (Cache Inspection)

To eliminate ambiguity on systematic types absent from `settinguptheanalysis.md` (`gmM`, `trG`, `unif`, `dFD`, `dFD2`, `shapeN2`, `constr`, `discrete`, `nuisance edit flip`, channel masking, and the 3 checks missing from `validation.md`), the following cached `v11.1.0`, `main`, and `CombineHarvester` source files were also read directly:

| Source File | Scope Verified |
|---|---|
| `combine_v11_1_0/python/Datacard.py` (340 lines) & `DatacardParser.py` (721 lines) | Exact lexer/parser rules, all directive/PDF branches, `text2workspace` parser options, pruning logic, `binParFlags` bug in `print_structure()`. |
| `combine_v11_1_0/python/NuisanceModifier.py` (473 lines) | All 8 `nuisance edit` commands (`add`, `drop`, `rename`, `changepdf`, `merge`, `split`, `freeze`, `flip`), `fullmatch`, `quadratureAdd`, `checkRenameSafety`. |
| `combine_v11_1_0/python/ModelTools.py` (1171 lines) & `ShapeTools.py` (1430 lines) | Exact RooFit object creation for every PDF/directive, `doModel()` execution order, `prepareAllShapes()`, `getShape()`, `getPdf()`, `getExtraNorm()`, `rebinH1()`, `CMSHistFunc` / `CMSHistErrorPropagator` / `CMSHistSum` wiring. |
| `combine_v11_1_0/python/DataFrameWrapper.py` (109 lines) & `PhysicsModel.py` (L1–250) | Pandas DataFrame input loading (`.csv`/`.json`/`.html`/`.pkl`/`.xlsx`/`.h5`/`.parquet`), `getChannelMask()`, default POI `r[1,0,20]` & `MH`. |
| `combine_v11_1_0/scripts/combineCards.py` (560 lines) & `text2workspace.py` (103 lines) | Card merging rules, channel renaming, `FAKE` injection, `shape?` auto-promotion, `rateParam` sorting, `nuisance edit` rewriting, bugs in `compareParamSystLines` & `type` shadowing. |
| `combine_v11_1_0/interface/CombineMathFuncs.h` (474 lines), `FastTemplate.hpp` (L1–160), `src/ProcessNormalization.cc` (149 lines), `src/AsymPow.cc` (27 lines) | Exact C++ formulas for `smoothStepFunc`, `logKappaForX`, `asymPow`, `processNormalization`, `interpolate`, `CropUnderflows(1e-9)`, `Log()`/`LogRatio()`. |
| `combine_v11_1_0/src/CMSHistErrorPropagator.cc` (569 lines), `src/CMSHistSum.cc` (781 lines), `src/CMSHistFunc.cc` (L1–800), `src/VerticalInterpHistPdf.cc` (L480–550) | Exact `autoMCStats` threshold logic, 7σ Garwood $\chi^2$ bounds, closed-form analytic BB quadratic solver, `CMSHistSum` vs. `CMSHistErrorPropagator`, vertical morphing. |
| `CombineHarvester/CombineTools/scripts/ValidateDatacards.py` (135 lines) & `src/ValidationTools.cc` (404 lines) | All 11 official checks, exact thresholds, JSON schema, and implementation bugs. |
| `releases_v8_to_v11.md`, `main_recent_commits.txt`, and `v11.1.0 -> main` source diffs | Exact `v10.3.1 -> v11.1.0 -> main` changelog across Python/C++ datacard and `autoMCStats` code. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 Overall Likelihood Structure

A Combine workspace represents an extended (binned, unbinned, or counting) simultaneous likelihood over channels $c \in \{1, \dots, N_{\text{ch}}\}$ multiplied by external constraint PDFs $p_k(\tilde{\theta}_k \mid \theta_k)$ over nuisance parameters $\boldsymbol{\theta}$ and auxiliary ("global") observables $\tilde{\boldsymbol{\theta}}$:

$$\mathcal{L}(\text{data}, \tilde{\boldsymbol{\theta}} \mid \boldsymbol{\mu}, \boldsymbol{\theta}) = \left[\prod_{c=1}^{N_{\text{ch}}} \mathcal{L}_c(\text{data}_c \mid \boldsymbol{\mu}, \boldsymbol{\theta})\right] \cdot \prod_{k \in \mathcal{C}} p_k(\tilde{\theta}_k \mid \theta_k)$$

For each channel $c$:
- **Counting experiment** (`CountingModelBuilder`, no `shapes` block): a single Poisson PDF per channel,
  $$\mathcal{L}_c(n_{\text{obs}, c} \mid \boldsymbol{\mu}, \boldsymbol{\theta}) = \text{Pois}\!\left(n_{\text{obs},c} \;\Big|\; \sum_{p} \nu_{cp}(\boldsymbol{\mu}, \boldsymbol{\theta})\right)$$
  implemented via `RooPoisson("pdf_bin<c>", ..., n_obs_bin<c>, n_exp_bin<c>, /*noRounding=*/true)` (`ModelTools.py:1123`). Note the `1` (`noRounding=true`) argument allowing non-integer (e.g., Asimov or weighted) observations via the Gamma-function continuation $\lambda^n e^{-\lambda}/\Gamma(n+1)$.
- **Binned shape experiment (standard `RooAddPdf` mode, without `autoMCStats`)**: each channel is an extended PDF over observable $x_c$ with bin yields
  $$\nu_{cj}(\boldsymbol{\mu}, \boldsymbol{\theta}) = \sum_{p} \nu_{cp}(\boldsymbol{\mu}, \boldsymbol{\theta}) \, f_{cpj}(\boldsymbol{\theta}_{\text{shape}}), \qquad \sum_{j=1}^{N_{\text{bins},c}} f_{cpj} \, \Delta x_{cj} = 1,$$
  where $\nu_{cp}$ is the total process yield (`n_exp_bin<c>_proc_<p>` or `n_exp_final_bin<c>_proc_<p>`) and $f_{cp}$ is a normalized template PDF (`FastVerticalInterpHistPdf2` or `RooHistPdf`).
- **Binned shape experiment (`autoMCStats` / `RooRealSumPdf` mode)**: each channel wraps a `CMSHistErrorPropagator` (default) or `CMSHistSum` (`--use-histsum`) inside a single-component extended `RooRealSumPdf` with coefficient `ONE = 1.0` (`ShapeTools.py:262–269`). Unlike `RooAddPdf`, the underlying `CMSHistFunc` objects are *not* normalized to unit integral; instead they hold the unnormalized template densities (bin yield divided by bin width, `CMSHistFunc.cc:53–57`) and `selfNormBins` sets the base `nominal` inside `ProcessNormalization` to `1.0` (or `1/N` for `gmN`, `ModelTools.py:978,986`).
- **Unbinned / parametric shape experiment**: each process contributes a `RooAbsPdf` $p_{cp}(x_c \mid \boldsymbol{\theta})$ multiplied by its rate $\nu_{cp}$ (which automatically includes any `<pdfname>_norm` object found in the input workspace, `ShapeTools.py:755–767,1115–1119`), summed via extended `RooAddPdf`.

Each process yield $\nu_{cp}(\boldsymbol{\mu}, \boldsymbol{\theta})$ is constructed in `ProcessNormalization` (`ModelTools.py:988–1025`, `CombineMathFuncs.h:133–152`) as:

$$\nu_{cp}(\boldsymbol{\mu}, \boldsymbol{\theta}) = \nu_{cp,0} \cdot \exp\!\left[\sum_{a \in \text{sym}} \theta_a \ln \kappa_{cp,a} + \sum_{b \in \text{asym}} \theta_b \, \ell\!\left(\theta_b;\, \ln \kappa_{cp,b}^{\text{lo}},\, \ln \kappa_{cp,b}^{\text{hi}}\right)\right] \cdot \prod_{m \in \text{other}} F_m(\boldsymbol{\mu}, \boldsymbol{\theta})$$

where $F_m$ collects: the physics-model yield scale (default `r` for signals with `process_id <= 0`, `1` for backgrounds with `process_id > 0`), all matching `rateParam`s, `gmN`/`gmM` parameters, linear shift expressions for `trG`/`unif`/`dFD`/`dFD2`, and (when `--X-pack-asympows` is *not* set, wrapped in a `RooProduct` named `n_exp_final_bin<c>_proc_<p>`) shape-normalization `AsymPow` objects and parametric `<pdf>_norm` factors (`ShapeTools.py:136–173`).

---

### 2.2 Systematic Uncertainty Distributions & Yield Mappings

#### 2.2.1 Symmetric & Asymmetric Log-Normal (`lnN`)
- **Constraint PDF:** Unit Gaussian $\mathcal{N}(\theta \mid \tilde{\theta}, 1)$ with global observable $\tilde{\theta} \equiv \text{\texttt{<name>\_In}} = 0$ (constant). Created as `SimpleGaussianConstraint` by default (or `RooGaussian` under `--no-optimize-pdfs` or `--X-nuisance-function`).
- **Creation range:** $\theta, \tilde{\theta} \in [-7, 7]$ (or $[-7s, 7s]$ if rescaled by factor $s$ via `--X-rescale-nuisance`). Attribute `optimizeBounds` is set (so `FitDiagnostics` and `MultiDimFit` unbind $\theta$ unless `--X-rtd OPTIMIZE_BOUNDS=0`).
- **Symmetric yield factor** (single value $\kappa = 1 + \Delta x/x > 0$):
  $$F(\theta) = \kappa^{\theta} = e^{\theta \ln \kappa}$$
  At $\theta = +1$, $F = \kappa$; at $\theta = -1$, $F = 1/\kappa$ (e.g., $\kappa = 1.2 \implies F(-1) = 1/1.2 = 0.8333\dots$, *not* $0.80$; `settinguptheanalysis.md:67`). Values $\kappa = 1.0$ or `-` are omitted (`ModelTools.py:949`).
- **Asymmetric yield factor** (`κ_down/κ_up`, both $> 0$): Implemented identically in `ProcessNormalization::addAsymmLogNormal` and `AsymPow` via `RooFit::Detail::MathFuncs::logKappaForX` (`CombineMathFuncs.h:100–131`):
  $$F(\theta) = \exp\!\Big(\theta \, \ell(\theta;\, \ln\kappa_{\text{lo}},\, \ln\kappa_{\text{hi}})\Big)$$
  where with $L_{\text{hi}} = \ln \kappa_{\text{hi}}$ and $L_{\text{lo}} = -\ln \kappa_{\text{lo}}$ (note the minus sign so that at $\theta = -1$, $\theta L_{\text{lo}} = +\ln\kappa_{\text{lo}} \implies F(-1) = \kappa_{\text{lo}}$):
  $$\ell(\theta) = \begin{cases} L_{\text{hi}}, & \theta \ge +\frac{1}{2}, \\[6pt] L_{\text{lo}}, & \theta \le -\frac{1}{2}, \\[6pt] \dfrac{L_{\text{hi}} + L_{\text{lo}}}{2} + \dfrac{L_{\text{hi}} - L_{\text{lo}}}{2} \, h(2\theta), & |\theta| < \frac{1}{2}, \end{cases}$$
  with the $C^2$-smooth odd quintic polynomial
  $$h(u) = \frac{1}{8} u \left(3u^4 - 10u^2 + 15\right) = \frac{3u^5 - 10u^3 + 15u}{8},$$
  satisfying $h(\pm 1) = \pm 1$, $h'(\pm 1) = 0$, $h''(\pm 1) = 0$. Consequently, $\theta\,\ell(\theta)$ is a degree-6 polynomial on $|\theta| < \frac{1}{2}$ with continuous value, first derivative, and second derivative everywhere on $\mathbb{R}$.
- **Degenerate-symmetry collapse (`ProcessNormalization.cc:43–44`):** If $|\kappa_{\text{lo}}\kappa_{\text{hi}} - 1| < 10^{-5}$, `ProcessNormalization::addAsymmLogNormal` silently converts it to a symmetric log-normal with $\kappa = \kappa_{\text{hi}}$ (`AsymPow` does *not* perform this collapse).
- **Same-sided asymmetric `lnN`:** Nothing in `DatacardParser.py` forbids both $\kappa_{\text{lo}} > 1, \kappa_{\text{hi}} > 1$ or both $< 1$ (e.g., `1.05/1.10`). Because $L_{\text{lo}} < 0 < L_{\text{hi}}$ no longer holds, $\theta\,\ell(\theta)$ becomes non-monotonic near $\theta = 0$ (a local extremum / cusp-like fold in the likelihood), creating non-convexity and multi-modal fits.

#### 2.2.2 Log-Uniform (`lnU`)
- **Constraint PDF:** `RooUniform("<name>_Pdf", ..., <name>[-1, 1])` (`ModelTools.py:532–533`). No global observable is created, and `optimizeBounds` is *not* set (the $[-1, 1]$ range is always enforced).
- **Yield factor:** Identical to `lnN` (both symmetric $\kappa = 1+\varepsilon$ and asymmetric $\kappa_{\text{lo}}/\kappa_{\text{hi}}$ are parsed and passed into `ProcessNormalization`; `DatacardParser.py:637`, `ModelTools.py:951–956`). For symmetric $\kappa$, the yield floats freely between $\nu_0/\kappa$ and $\nu_0 \cdot \kappa$.
- **Statistical nuance (`settinguptheanalysis.md:71`):** Under profiling (frequentist), `lnU` acts as a hard box constraint with zero penalty inside $[-1, 1]$, whereas under Bayesian marginalization it imposes a flat prior in $\ln \nu$ (uniform on $[-1,1]$ in $\theta$); thus profiling and marginalization diverge strongly. Combine recommends `rateParam` over `lnU`.

#### 2.2.3 Gamma from Control-Region Count (`gmN`)
- **Syntax:** `<name> gmN <N> <alpha_1> <alpha_2> ...` where $N \in \mathbb{Z}_{\ge 0}$ is the integer count of events in the control region (or MC sample) and $\alpha_{cp}$ is the extrapolation factor.
- **Constraint PDF (`ModelTools.py:483–517`):** Implemented as a **Poisson** PDF (not `RooGamma`!) with `noRounding=true`:
  $$p(\tilde{n} \mid \theta) = \text{Pois}(\tilde{n} = N \mid \theta) = \frac{\theta^N e^{-\theta}}{\Gamma(N+1)},$$
  where the global observable is `<name>_In` fixed at $N$, and the floating nuisance parameter `<name>` represents the true control-region mean $\theta$. (In Bayesian inference with a flat prior on $\theta$, the posterior for $\theta$ given $N$ is $\text{Gamma}(N+1, 1)$, hence the historical name `gmN` and relative uncertainty $1/\sqrt{N+1}$ quoted in `settinguptheanalysis.md:78`.)
- **Initialization & dynamic $10^{-12}$-tail bounds (`ModelTools.py:494–514`):**
  - Initial value: $\theta_0 = N + 1$ (Note: *not* $N$, even though the nominal datacard yield is $N\alpha$! Wait: see Section 4 for the pre-fit shift implication).
  - $\theta_{\min}$: starts at $N + 1$ (or $0$ if $N = 0$) and multiplies by $0.8$ while $\text{Pois}(N \mid \theta_{\min}) > 10^{-12}$ and $\theta_{\min} > 0$.
  - $\theta_{\max}$: starts at $N + 1$ and multiplies by $1.2$ while $\text{Pois}(N \mid \theta_{\max}) > 10^{-12}$.
  - Global observable range `[minObs, maxObs]`: `minObs` starts at $N$ and decrements by $\sqrt{N}$ (if $N > 10$) or $1$ while $\text{Pois}(\text{minObs} \mid N+1) > 10^{-12}$; `maxObs` starts at $N + 2$ and increments by $\sqrt{N}$ (if $N > 10$) or $2$ while $\text{Pois}(\text{maxObs} \mid N+1) > 10^{-12}$.
- **Yield mapping (`ModelTools.py:964–978`):**
  - The datacard `rate` $R_{cp}$ is **replaced** by $\alpha_{cp} \cdot \theta$ (i.e., `nominal` is overwritten with $\alpha_{cp}$ and `theta` is appended to `otherFactorList_`).
  - Consistency check: raises `RuntimeError` if $|N\alpha_{cp} - R_{cp}| > \max(0.05 \cdot \max(R_{cp}, 1),\, \alpha_{cp})$.
  - At most **one** `gmN` systematic is permitted per `(bin, process)` pair.
  - **Zero-event sideband (`N = 0`) special case (`DatacardParser.py:651–652`):** If `pdf == "gmN"`, `rate == 0`, and $\alpha_{cp} \neq 0$, the parser secretly rewrites `DC.exp[b][p] = 1e-6` so the process is not pruned as a zero-rate process!
  - **Interaction with `autoMCStats` (`ModelTools.py:977–978, 986`):** For channels in `selfNormBins` (where `CMSHistFunc` already carries the histogram integral $\approx N\alpha$), `selfNormRate` is divided by $N$ (when $N > 0$), so the total rate is $(N\alpha) \cdot (\theta / N) = \alpha \theta$. When $N = 0$, the template itself would have zero integral, so `gmN 0` cannot be used with a self-normalized `autoMCStats` template.

#### 2.2.4 Multiplicative Gamma (`gmM`) — Undocumented in `part2` Docs
- **Syntax:** `<name> gmM <rel_err_1> ...` where all non-zero entries on the line **must be identical** ($\delta > 0$; `ModelTools.py:453–461`).
- **Constraint PDF (`ModelTools.py:462–482`):** `RooGamma("<name>_Pdf", ..., x=<name>, gamma=<name>_In, beta=<name>_scaling, mu=0)` with $\beta = \delta^2$, $\gamma = \kappa = 1/\delta^2$:
  $$p(\theta \mid \kappa, \beta) = \frac{\theta^{\kappa - 1} e^{-\theta/\beta}}{\Gamma(\kappa)\,\beta^\kappa}, \qquad \mathbb{E}[\theta] = \kappa\beta = 1, \quad \text{Var}(\theta) = \kappa\beta^2 = \delta^2.$$
  Bounds: $\theta \in [\max(0.01, 1 - 5\delta),\, 1 + 5\delta]$ initialized at $1$; global observable `<name>_In` at $\kappa$ in $[1, 2\kappa + 4]$ (constant).
- **Yield factor (`ModelTools.py:957–958`):** Directly multiplies the yield by $\theta$: $\nu_{cp} = \nu_{cp,0} \cdot \theta$.

#### 2.2.5 Truncated Gaussian (`trG`) — Undocumented in `part2` Docs
- **Syntax:** `<name> trG <v_1> ...` where $v_{cp} \in \mathbb{R}$ (negative values explicitly allowed for anti-correlation; `DatacardParser.py:648`).
- **Constraint PDF (`ModelTools.py:518–531`):** Standard `RooGaussian` (never `SimpleGaussianConstraint`) $\mathcal{N}(\theta \mid \tilde{\theta}=0, 1)$, truncated to $[r_{\min}, r_{\max}]$ where $r_{\min} = \max\big(-7, \max_{v>0}(-1/v)\big)$ and $r_{\max} = \min\big(+7, \min_{v<0}(-1/v)\big)$ so that $1 + v_{cp}\theta \ge 0$ for every affected cell. Both $\theta$ and $\tilde{\theta}$ share $[r_{\min}, r_{\max}]$.
- **Yield factor (`ModelTools.py:960–963`):** Linear shift via `RooFormulaVar`:
  $$F_{cp}(\theta) = 1 + v_{cp}\theta.$$

#### 2.2.6 Linear Uniform (`unif`) — Undocumented in `part2` Docs
- **Syntax:** `<name> unif <lo> <hi> <v_1> ...` (`DatacardParser.py:509–511`).
- **Constraint PDF (`ModelTools.py:534–535`):** `RooUniform("<name>_Pdf", ..., <name>[lo, hi])`. No global observable.
- **Yield factor (`ModelTools.py:960–963`):** Linear shift $F_{cp}(\theta) = 1 + v_{cp}\theta$.

#### 2.2.7 Double Fermi-Dirac (`dFD` and `dFD2`) — Undocumented in `part2` Docs
- **Syntax:** `<name> dFD <alpha> <v_1> ...` or `<name> dFD2 <alpha> <v_1> ...` with steepness parameter $\alpha > 0$ (`DatacardParser.py:512–514`, negative $v$ allowed).
- **Constraint PDF (`ModelTools.py:560–586`):** Smooth box ("double Fermi-Dirac") distribution via `RooGenericPdf` (`EXPR`):
  - `dFD`: $p(\theta \mid \tilde{\theta}) \propto \dfrac{1}{2\left(1 + e^{\alpha((\theta - \tilde{\theta}) - 1)}\right)\left(1 + e^{-\alpha((\theta - \tilde{\theta}) + 1)}\right)}$
  - `dFD2`: $p(\theta \mid \tilde{\theta}) \propto \dfrac{1}{2\left(1 + e^{\alpha(\theta - 1)}\right)\left(1 + e^{-\alpha(\theta + 1)}\right)}$ (global observable $\tilde{\theta}$ is passed to `EXPR` as `@1` but *never referenced in the formula*!)
  - Domain: $[-(1 + 8/\alpha),\, +(1 + 8/\alpha)]$, further clipped by $-1/v_{cp}$ (identical to `trG`) to preserve $1 + v_{cp}\theta \ge 0$.
- **Yield factor (`ModelTools.py:960–963`):** Linear shift $F_{cp}(\theta) = 1 + v_{cp}\theta$.

#### 2.2.8 Parametric Constraints (`param`, `flatParam`, `constr`, `discrete`)
- **`param`** (`<name> param <mean> <sigma> [[lo,hi]]` or `<name> param <mean> -<sigmaL>/+<sigmaR> [[lo,hi]]`):
  - **Symmetric:** `SimpleGaussianConstraint` (or `RooGaussian` if `--no-optimize-pdfs` or function-scaled) $\mathcal{N}(x \mid x_{\text{In}}, \sigma)$, with $x_{\text{In}} = \text{mean}$ (constant). Default range if `[lo,hi]` omitted: $[\text{mean} - 4\sigma,\, \text{mean} + 4\sigma]$ (`ModelTools.py:720–782`).
  - **Asymmetric (`-sigmaL/+sigmaR`):** `RooBifurGauss` with left width $\sigma_L$, right width $\sigma_R$, mean $x_{\text{In}} = \text{mean}$ (`ModelTools.py:641–703`):
    $$p(x \mid x_{\text{In}}, \sigma_L, \sigma_R) \propto \begin{cases} \exp\!\left(-\dfrac{(x - x_{\text{In}})^2}{2\sigma_L^2}\right), & x < x_{\text{In}}, \\[8pt] \exp\!\left(-\dfrac{(x - x_{\text{In}})^2}{2\sigma_R^2}\right), & x \ge x_{\text{In}}. \end{cases}$$
    Default range: $[\text{mean} - 4\sigma_L,\, \text{mean} + 4\sigma_R]$. Initial error set to $\frac{1}{2}(\sigma_L + \sigma_R)$.
  - **Critical difference from `lnN`:** Line 799 of `ModelTools.py` has `# if self.options.optimizeBoundNuisances: self.out.var(n).setAttribute("optimizeBounds")` **commented out**. Therefore, `param` variables **keep their ranges** in `FitDiagnostics` and `MultiDimFit`!
- **`flatParam`** (`<name> flatParam [v [x1,x2]]`):
  - By default, creates *no* constraint PDF and *no* global observable; simply tags the existing workspace variable with attribute `"flatParam"` (`ModelTools.py:1039–1043`).
  - Under `text2workspace.py --X-assign-flatParam-prior` (added in v9.1.0, extended to shape params in v10.1.0 PR #1040): creates a `RooFormulaVar` `<name>_diff_expr = <name> - <name>_In`, a `RooUniform("<name>_Pdf", ..., <name>_diff_expr)`, and adds `<name>_In` to `globalObservables` (`ModelTools.py:536–558, 840–857`).
- **`constr`** (`<name> constr <formula> [<depend>] <sigma>` — undocumented in `part2`, used for unfolding regularization):
  - Builds `RooGaussian("<name>_Pdf", ..., <name>_In[0.], RooFormulaVar("<name>_Func", formula, depend), sigma)` (`ModelTools.py:587–638`). Effectively adds a Tikhonov/curvature penalty $\frac{1}{2}\left(\frac{f(\vec{\mu})}{\sigma}\right)^2$ to the NLL. Note that `<name>` is *not* added to `nuisances` (`ModelTools.py:819`), and `<name>_In` is **never added to `globalObservables`** (and is not even marked constant explicitly, though `0.` with no range makes a constant `RooRealVar` in RooFit factory syntax).
- **`discrete`** (`<name> discrete`):
  - Registers a `RooCategory` index variable from a `RooMultiPdf` in the workspace's `discreteParams` `RooArgSet` (`ModelTools.py:390–391, 1073–1076`), triggering Combine's discrete profiling (envelope method: $\min_j \big[2\text{NLL}_j + c \cdot N_{\text{par},j}\big]$) during minimization.

---

### 2.3 Template Shape Morphing Mathematics

#### 2.3.1 Vertical Morphing Formula (and Corrections to `settinguptheanalysis.md`)

Let $h_0(b)$ be the nominal bin content (normalized bin fraction in `FastVerticalInterpHistPdf2`, or bin yield density in `CMSHistFunc`), and let $h_m^+(b), h_m^-(b)$ be the $+1\sigma$ and $-1\sigma$ variation templates for shape systematic $m$ with nuisance parameter $\nu_m$ (scaled by factor $s_m$ if the datacard entry is $s_m \neq 1$, so the effective morph coordinate is $x_m = s_m \nu_m$).

Define the smooth step function with smooth-region half-width $r_s$ (`smoothRegion`, default $r_s = 1.0$, or $\min_m s_m$ if any $s_m < 1$; see Section 4):

$$S(x; r_s) = \begin{cases} +1, & x \ge +r_s, \\ -1, & x \le -r_s, \\ \dfrac{1}{8}\left(\dfrac{x}{r_s}\right)\!\left[3\left(\dfrac{x}{r_s}\right)^4 - 10\left(\dfrac{x}{r_s}\right)^2 + 15\right], & |x| < r_s. \end{cases}$$

(`CombineMathFuncs.h:16–23`, `CMSHistFunc.cc:651–656`). Note that $S(\pm r_s; r_s) = \pm 1$, $S'(\pm r_s; r_s) = 0$, $S''(\pm r_s; r_s) = 0$.

1. **Additive (`QuadLinear` — `shape`, `shape2`, `shape2a`, `shapeU`, `shape*`):**
   Define $\delta_m^+(b) = h_m^+(b) - h_0(b)$ and $\delta_m^-(b) = h_m^-(b) - h_0(b)$, with $\text{diff}_m(b) = \delta_m^+(b) - \delta_m^-(b) = h_m^+(b) - h_m^-(b)$ and $\text{sum}_m(b) = \delta_m^+(b) + \delta_m^-(b) = h_m^+(b) + h_m^-(b) - 2h_0(b)$. Then (`CombineMathFuncs.h:25–57`, `VerticalInterpHistPdf.cc:486–528`, `CMSHistFunc.cc:505–612`):
   $$h(b; \mathbf{x}) = \max\!\left(10^{-9},\; h_0(b) + \sum_{m} \frac{x_m}{2}\Big[\text{diff}_m(b) + S(x_m; r_s)\,\text{sum}_m(b)\Big]\right)$$
   Expanding for $r_s = 1$ and $|x_m| \le 1$:
   $$\Delta h_m(b; x_m) = \frac{1}{2}\left[(\delta_m^+ - \delta_m^-)x_m + \frac{1}{8}(\delta_m^+ + \delta_m^-)\left(3x_m^6 - 10x_m^4 + 15x_m^2\right)\right]$$
   And outside the smooth region:
   $$\Delta h_m(b; x_m) = \begin{cases} +x_m\,\delta_m^+(b) = |x_m|\,\delta_m^+(b), & x_m \ge r_s, \\ -x_m\,\delta_m^-(b) = |x_m|\,\delta_m^-(b), & x_m \le -r_s. \end{cases}$$

   > **Three documentation errors in `settinguptheanalysis.md:133–138`:**
   > 1. Line 133 writes $f(\nu) = \frac{1}{2}(\dots)$ omitting the baseline $+ f(0)$ term (it writes $\Delta f(\nu)$ as $f(\nu)$).
   > 2. Line 135 writes "for $|\nu| > 1$ ($|\nu| < -1$), $f(\nu)$ is a straight line with gradient $\delta^+$ ($\delta^-$)" — both a typo ($|\nu| < -1$ is impossible; meant $\nu < -1$) and a **sign error**: for $\nu < -1$, $df/d\nu = -\delta^- = f(0) - f(-1)$, *not* $+\delta^-$.
   > 3. Line 138 states negative bins are "truncated at 0", whereas C++ `CropUnderflows()` (`FastTemplate.hpp:72–76`, `CombineMathFuncs.h:47`) actually floors at **`1e-9`**!

2. **Multiplicative / Log-space (`LogQuadLinear` — `shapeN`, `shapeN2` in `FastVerticalInterpHistPdf2`, `CMSHistFunc`, `CMSHistSum`):**
   Define $\delta_m^+(b) = \ln(h_m^+(b)/h_0(b))$ and $\delta_m^-(b) = \ln(h_m^-(b)/h_0(b))$ (set to $0$ whenever $h_m^\pm(b) \le 0$ or $h_0(b) \le 0$; `FastTemplate.hpp:21–25`), and $\ln h_0(b) = -999$ when $h_0(b) \le 0$ (`FastTemplate.hpp:59–64`). The exact same $P(6)$ melding is applied in log space, then exponentiated:
   $$h(b; \mathbf{x}) = \exp\!\left(\ln h_0(b) + \sum_{m} \frac{x_m}{2}\Big[\text{diff}_m^{(\ln)}(b) + S(x_m; r_s)\,\text{sum}_m^{(\ln)}(b)\Big]\right)$$
   - In `FastVerticalInterpHistPdf2`: normalized to unit integral after `Exp()` (and note: `CropUnderflows()` is *not* called in the `_smoothAlgo < 0` branch of `FastVerticalInterpHistPdfBase::syncTotal`, `VerticalInterpHistPdf.cc:518–523`!).
   - In `CMSHistFunc` / `CMSHistSum`: rescaled after `Exp()` by $I_0 / I(\mathbf{x})$ so the shape integral stays fixed at the nominal integral $I_0$, and *then* `CropUnderflows(1e-9)` is applied (`CMSHistFunc.cc:608–612`, `CMSHistSum.cc:362–366`).
   - **Legacy divergence in `VerticalInterpPdf` (`CombineMathFuncs.h:158–161`):** When `shapeN` is used on non-TH1/non-RooHistPdf shapes (or with `--use-HistPdf=always` and `shapeN` rather than `shapeN2`), `VerticalInterpPdf` does *not* use $P(6)$ in log space; it uses $h(b) = h_0(b) \prod_m \kappa_m^{|x_m|}$ where $\kappa_m = h_m^+/h_0$ for $x_m > 0$ and $h_0/h_m^-$ for $x_m < 0$ — which has a **discontinuous first derivative at $x_m = 0$** whenever $h_m^+ h_m^- \neq h_0^2$!

3. **Renormalization & Normalization Decoupling (`hist-mode = 1` vs. `hist-mode = 2`):**
   - **Standard (`FastVerticalInterpHistPdf2`) and `autoMCStats` with `hist-mode = 1` (default):**
     - Each `Up`/`Down` template is rescaled to match the nominal template integral before morphing (`FastVerticalInterpHistPdf2` normalizes all templates to 1; `CMSHistFunc` scales `Up`/`Down` to `nominal.Integral()`, `ShapeTools.py:972–980`).
     - The overall normalization ratios $\kappa_{\text{up}} = I_{\text{up}}/I_0$ and $\kappa_{\text{down}} = I_{\text{down}}/I_0$ are extracted in `getExtraNorm()` (`ShapeTools.py:1149–1189`). If **both** $|\kappa_{\text{up}} - 1| < 10^{-3}$ and $|\kappa_{\text{down}} - 1| < 10^{-3}$, the normalization effect is **silently dropped**. Otherwise, the kappas are raised to the datacard scale factor $s_m$ ($\kappa_{\text{lo}}' = \kappa_{\text{down}}^{s_m}$, $\kappa_{\text{hi}}' = \kappa_{\text{up}}^{s_m}$) and modeled via `AsymPow` (or packed into `ProcessNormalization` under `--X-pack-asympows`), truncated to 6 decimal places via `"%f"` when creating `RooConstVar` (`ShapeTools.py:1170–1179`)!
     - **Subtle discrepancy:** Under `FastVerticalInterpHistPdf2`, the morphed template is *re-normalized to unit integral* after `CropUnderflows(1e-9)` on every evaluation. Under `CMSHistFunc` with `QuadLinear` (`shape`) and `hist-mode = 1`, `CMSHistFunc` does **not** re-normalize after vertical morphing or `CropUnderflows`, so if bins hit the `1e-9` floor or morphing has non-zero integral change (from clipping), the integral of `CMSHistFunc` drifts slightly from nominal!
   - **`autoMCStats` with `hist-mode = 2`:**
     - `getExtraNorm()` is skipped entirely (`ShapeTools.py:1103–1106`), and unnormalized `Up`/`Down` templates are passed directly into `CMSHistFunc` (`ShapeTools.py:969–971`). Thus both shape and normalization are morphed directly in `CMSHistFunc` (linearly in $\nu$ outside $|\nu| \le 1$ for `QuadLinear`, rather than exponentially via `AsymPow`).

#### 2.3.2 Parametric PDFs on Binned Datasets (`RooParametricShapeBinPdf`)
In standard RooFit, evaluating a continuous parametric PDF $p(x;\boldsymbol{\theta})$ on a `RooDataHist` computes the expected count in bin $j = [a_j, b_j]$ of width $\Delta x_j = b_j - a_j$ as:
$$\mu_j^{\text{naive}} = N_{\text{tot}} \cdot \frac{p(x_j^{\text{mid}}; \boldsymbol{\theta})}{\int_{x_{\min}}^{x_{\max}} p(x; \boldsymbol{\theta})\,dx} \cdot \Delta x_j, \qquad x_j^{\text{mid}} = \frac{a_j + b_j}{2}.$$
By the midpoint quadrature error formula,
$$\int_{a_j}^{b_j} p(x)\,dx = p(x_j^{\text{mid}})\,\Delta x_j + \frac{\Delta x_j^3}{24} p''(\xi_j),$$
so whenever the curvature $p''$ integrated over the bin width is non-negligible (e.g., steeply falling exponentials in wide or irregular bins), $\sum_j \mu_j^{\text{naive}} \neq N_{\text{tot}}$ and the fitted parameters are biased (`settinguptheanalysis.md:296–327`). Wrapping the PDF in `RooParametricShapeBinPdf` (1D only) replaces midpoint evaluation with exact per-bin integrals $\int_{a_j}^{b_j} p(x;\boldsymbol{\theta})\,dx$ via RooFit named ranges and `createIntegral()`, using analytical integrals when available (at the cost of slower evaluation).

---

### 2.4 Automatic MC Statistical Uncertainties (`autoMCStats` / Barlow-Beeston-Lite)

Implemented in `CMSHistErrorPropagator` (`src/CMSHistErrorPropagator.cc`) and `CMSHistSum` (`src/CMSHistSum.cc`), invoked by `ShapeTools.py:191–287` when a channel matches a `<channel> autoMCStats <threshold> [include-signal=0] [hist-mode=1]` directive.

#### 2.4.1 Bin-by-Bin Parameter Creation Algorithm (`setupBinPars`)

For each active bin $j$ of a channel with threshold $n^{\text{threshold}} \ge 0$ (note: `threshold = -1` builds `CMSHistErrorPropagator` / `CMSHistSum` without calling `setupBinPars()`, creating *zero* MC-stat parameters):

1. **Nominal bin sums:** Let $v_{ij} = \text{CMSHistFunc}_i.\text{cache}[j]$ and $e_{ij} = \text{CMSHistFunc}_i.\text{errors}[j]$ be the nominal bin density and bin error density (`TH1::GetBinError(j+1) / width`), and $c_i = \text{coeff}_i(\boldsymbol{\mu}_0, \boldsymbol{\theta}_0)$ be the initial process normalization multiplier (including nominal `rateParam`s and initial POI values, e.g., $r = 1$).
   - Total sums over **all** processes:
     $$n_{\text{tot},j} = \sum_{i} c_i v_{ij}, \qquad e_{\text{tot},j} = \sqrt{\sum_{i} (c_i e_{ij})^2}.$$
   - Subset sums used for the threshold test (excluding signal processes marked `skipForErrorSum` when `include-signal = 0`, or all processes when `include-signal = 1`):
     $$n_{\text{sub},j} = \sum_{i \notin \text{skip}} c_i v_{ij}, \qquad e_{\text{sub},j} = \sqrt{\sum_{i \notin \text{skip}} (c_i e_{ij})^2}.$$

2. **Zero-error skip (`CMSHistErrorPropagator.cc:315–319`):**
   If $e_{\text{sub},j} \le 0$, bin $j$ is **skipped completely** (`bintypes_[j] = {0}`) and **no parameter is created** — even if signal has $e_{ij} > 0$ when `include-signal = 0`!

3. **Effective unweighted event count (`CMSHistErrorPropagator.cc:322`):**
   $$n_{\text{sub},j}^{\text{eff}} = \left\lfloor \frac{1}{2} + \frac{n_{\text{sub},j}^2}{e_{\text{sub},j}^2} \right\rfloor.$$
   (Note: `CMSHistSum.cc:546` in `v11.1.0` used `int(0.5 + ...)`, which could overflow 32-bit `int` for very tiny $e_{\text{sub},j}$; fixed to `std::floor` in `main` commit `69886fe`.)

4. **Branch A — Merged Barlow-Beeston-Lite Gaussian (`n_sub_eff > threshold` and `e_tot > 0`, `bintypes_[j] = {1}`):**
   - Creates a **single** Gaussian-constrained nuisance parameter `prop_bin<channel>_bin<j>` (0-indexed bin $j$! Wait: see Section 4 for 0-based vs 1-based bin numbering):
     $$x_j \in [-7, 7], \quad x_{j,0} = 0, \quad p(\tilde{x}_j \mid x_j) = \mathcal{N}(x_j \mid \tilde{x}_j = 0, 1).$$
   - Tagged with attributes `createGaussianConstraint`, `forBarlowBeeston`, and `optimizeBounds`.
   - Total predicted density in bin $j$:
     $$\mu_j(\boldsymbol{\mu}, \boldsymbol{\theta}, x_j) = \max\!\Big(10^{-9},\; n_{\text{tot},j}(\boldsymbol{\mu}, \boldsymbol{\theta}) + x_j \, e_{\text{tot},j}(\boldsymbol{\mu}, \boldsymbol{\theta})\Big),$$
     where $n_{\text{tot},j}(\boldsymbol{\mu}, \boldsymbol{\theta}) = \sum_i c_i(\boldsymbol{\mu}, \boldsymbol{\theta}) v_{ij}(\boldsymbol{\theta}_{\text{shape}})$ and
     $$e_{\text{tot},j}(\boldsymbol{\mu}, \boldsymbol{\theta}) = \sqrt{\sum_i \big(c_i(\boldsymbol{\mu}, \boldsymbol{\theta})\, e_{ij,0}\big)^2}.$$
     Notice two crucial facts: (i) **signal errors are always included** in $e_{\text{tot},j}$ regardless of `include-signal` (`bin-wise-stats.md:18`); (ii) $e_{ij,0}$ is stored statically from the nominal input `TH1::GetBinError`, so $e_{\text{tot},j}$ scales dynamically with process normalization coefficients $c_i(\boldsymbol{\mu}, \boldsymbol{\theta})$ (including `r`, `lnN`, `rateParam`), but does **not** morph under `shape` systematics (`CMSHistErrorPropagator.cc:118`).

5. **Branch B — Per-Process Parameters (`n_sub_eff <= threshold`):**
   Loops over **every** process $i$ in bin $j$ (both signal and background!), inspecting the *unscaled* template density $v_p = v_{ij}$ and error $e_p = e_{ij}$ (`CMSHistErrorPropagator.cc:333–402`):
   - **$e_p \le 0$:** skipped (`bintypes_[j][i] = 4`).
   - **$v_p < 0$ and $e_p > 0$:** skipped (`bintypes_[j][i] = 4`, prints `"Cannot handle negative content, ignore"`).
   - **$v_p > 0$, $e_p > 0$, and $v_p \ge 0.999\,e_p$** (the `0.999` tolerance accommodates floating-point rounding when $n_p^{\text{eff}} = 1$): compute
     $$n_{p}^{\text{eff}} = \left\lfloor \frac{1}{2} + \frac{v_p^2}{e_p^2} \right\rfloor.$$
     - **Sub-branch B1 (`n_p_eff <= threshold`, `bintypes_[j][i] = 2` — Per-process Poisson):**
       Creates `RooRealVar` $u_{ij} = \text{\texttt{prop\_bin<ch>\_bin<j>\_<proc>}}$ initialized at $u_{ij,0} = n_p^{\text{eff}}$ with 7σ Garwood $\chi^2$-quantile bounds:
       $$u_{\min} = \frac{1}{2} F^{-1}_{\chi^2}\!\left(\Phi_c(7);\, 2 n_p^{\text{eff}}\right), \qquad u_{\max} = \frac{1}{2} F^{-1}_{\chi^2}\!\left(1 - \Phi_c(7);\, 2 n_p^{\text{eff}} + 2\right),$$
       where $\Phi_c(7) = 1 - \Phi(7) \approx 1.280 \times 10^{-12}$ (`CMSHistErrorPropagator.cc:360–363`).
       Constraint PDF (`ShapeTools.py:239–253`):
       $$p(\tilde{u}_{ij} \mid u_{ij}) = \text{Pois}(\tilde{u}_{ij} = n_p^{\text{eff}} \mid u_{ij}),$$
       with `noRounding = 1`, and global observable bounds `[minObs, maxObs]` stepped out by $\sqrt{n_p^{\text{eff}}}$ (or $1$/$2$ if $\le 10$) until $\text{Pois}(\text{obs} \mid n_p^{\text{eff}} + 1) \le \Phi_c(7)$.
       Inside `binpars_`, $u_{ij}$ is wrapped in a `RooProduct` $w_{ij} = u_{ij} \cdot (1 / n_p^{\text{eff}})$ (nominal value $1$), shifting bin $j$ multiplicatively (`CMSHistErrorPropagator.cc:172–176`):
       $$\Delta \mu_{ij} = c_i \cdot (w_{ij} - 1) \cdot v_{ij}(\boldsymbol{\theta}_{\text{shape}}) \implies \text{process } i \text{ contribution becomes } c_i \, w_{ij} \, v_{ij}(\boldsymbol{\theta}_{\text{shape}}).$$
       (Note: in `CMSHistSum.cc` v11.1.0 line 396–397, a **bug** multiplied by `compcache_[i][j]` instead of the exponentiated/cropped `finalcache_[i][j]`, breaking `shapeN` + Poisson BB! Fixed in `main` commit `8a183a8`.)
     - **Sub-branch B2 (`n_p_eff > threshold`, `bintypes_[j][i] = 3` — Per-process Gaussian):**
       Creates `RooRealVar` $z_{ij} \in [-7, 7]$ initialized at $0$, with unit Gaussian constraint and `optimizeBounds`. Additive shift (`CMSHistErrorPropagator.cc:177–181`):
       $$\Delta \mu_{ij} = c_i \cdot z_{ij} \cdot e_{ij,0}.$$
   - **$v_p \ge 0$ and $e_p > v_p$ (`bintypes_[j][i] = 3` — Per-process Gaussian fallback):**
     Poisson is invalid when $e_p > v_p$ (which would give $n_p^{\text{eff}} < 1$), so an additive unit-Gaussian parameter $z_{ij} \in [-7, 7]$ is created with shift $c_i z_{ij} e_{ij,0}$. Note that this also creates a Gaussian parameter when $v_p = 0$ and $e_p > 0$! (Contradicting `bin-wise-stats.md:28`, which says "Processes where $n_i = 0$ are skipped" — in C++ it skips $e_p \le 0$, *not* $v_p = 0$!)

#### 2.4.2 Closed-Form Analytic Minimization (`runBarlowBeeston`)

For every bin $j$ with `bintypes_[j][0] == 1` (merged BB-lite Gaussian) whose parameter $x_j$ is **not** already frozen (`!vbinpars_[j][0]->isConstant()`), `setAnalyticBarlowBeeston(true)` (`CMSHistErrorPropagator.cc:216–261`) marks $x_j$ constant so Minuit does not optimize it, caches its Gaussian global observable $g_j = \tilde{x}_j$, and on every NLL evaluation `runBarlowBeeston()` (`CMSHistErrorPropagator.cc:192–214`) profiles $x_j$ analytically.

Let $N_j = n_{\text{tot},j} \Delta x_j$, $E_j = e_{\text{tot},j} \Delta x_j$, and $d_j$ be the observed (or toy/Asimov) bin count. The bin's negative log-likelihood contribution is:
$$-\ln \mathcal{L}_j(x_j) = (N_j + E_j x_j) - d_j \ln(N_j + E_j x_j) + \frac{1}{2}(x_j - g_j)^2.$$
Setting $\dfrac{\partial (-\ln \mathcal{L}_j)}{\partial x_j} = 0$:
$$E_j - \frac{d_j E_j}{N_j + E_j x_j} + (x_j - g_j) = 0 \iff x_j^2 + b_j x_j + c_j = 0,$$
where:
$$b_j = E_j + \frac{N_j}{E_j} - g_j, \qquad c_j = N_j - d_j - \frac{N_j}{E_j} g_j.$$
The discriminant is strictly non-negative for all $d_j \ge 0$:
$$\Delta_j = b_j^2 - 4c_j = \left(E_j - \frac{N_j}{E_j} - g_j\right)^2 + 4 d_j \ge 0.$$
Combine computes the two roots using the numerically stable Citardauq formula and selects the physical root ($\hat{x}_j = \max(x_1, x_2)$, which guarantees $N_j + E_j \hat{x}_j \ge 0$):
$$q_j = -\frac{1}{2}\left(b_j + \text{sgn}(b_j)\sqrt{b_j^2 - 4c_j}\right), \qquad \hat{x}_j = \max\!\left(q_j,\; \frac{c_j}{q_j}\right).$$
Finally, if $e_{\text{tot},j} > 0$, Combine calls `vbinpars_[j][0]->setVal(x_hat_j)`, which **clamps** $\hat{x}_j$ to the `RooRealVar`'s active bounds (`[-7, 7]` in `Significance`/`AsymptoticLimits`, unbounded in `FitDiagnostics`/`MultiDimFit` after `optimizeBounds`).

**Critical boundary and multi-minimum behaviors:**
1. **Zero-data pinning ($d_j = 0$):** When $d_j = 0$, the exact roots are $x = g_j - E_j$ and $x = -N_j / E_j$, so $\hat{x}_j = \max(g_j - E_j,\; -N_j / E_j)$. Whenever $E_j^2 \ge N_j + E_j g_j$ (for $g_j = 0$, relative MC uncertainty $E_j / N_j \ge 1/\sqrt{N_j}$, i.e., $n_{\text{tot},j}^{\text{eff}} \le N_j$), the root is $\hat{x}_j = -N_j / E_j$, driving the predicted bin yield $N_j + E_j\hat{x}_j = 0$ (floored to $10^{-9}$ by `CropUnderflows()`).
2. **Dynamic-error second minimum (`combine_fit_baseline.md:471–473`):** Because $E_j(\boldsymbol{\theta}) = \sqrt{\sum_i (c_i(\boldsymbol{\theta}) e_{ij,0})^2}$ grows proportionally with process normalizations $c_i$, a large upward pull on a normalization nuisance or `rateParam` inflates $E_j$, allowing $x_j$ to absorb data fluctuations at lower Gaussian penalty cost — creating a genuine **spurious second local minimum** far from the physical minimum.
3. **Per-process parameters are NOT analytically minimized:** Only `bintypes_[j][0] == 1` (merged BB-lite Gaussian) participates in `runBarlowBeeston()`. Below-threshold per-process Poisson (`bintype 2`) and Gaussian (`bintype 3`) parameters remain numerical Minuit parameters.
4. **Hesse / Covariance disables analytic BB:** Inside `CascadeMinimizer::hesse()` (`CascadeMinimizer.cc:534–535, 714`), Combine temporarily forces `MINIMIZER_no_analytic = 1`, restoring all BB-lite parameters as free variables so the Hessian and covariance matrix include them (required for `--saveWithUncertainties` toy propagation).

#### 2.4.3 Post-Fit Shift Redistribution (`CMSHistFuncWrapper` & `CMSHistSumWrapper`)
In merged BB-lite bins (`bintype == 1`), a single parameter $x_j$ shifts the *summed* bin yield by $\Delta \mu_j = x_j e_{\text{tot},j}$. To attribute this shift back to individual processes $i$ (e.g., for `FitDiagnostics --saveShapes`), `CMSHistErrorPropagator` (`CMSHistErrorPropagator.cc:131–133, 166–168`) and `CMSHistSum::fillProcessShape` (`main`, `CMSHistSum.cc:384–388`) distribute the total shift proportionally to each process's squared error contribution $e_{ij}^2 c_i^2 / e_{\text{tot},j}^2$:
$$\Delta v_{ij} = x_j \cdot \frac{e_{\text{tot},j} \, (c_i e_{ij})^2}{e_{\text{tot},j}^2 \, c_i} = x_j \cdot \frac{c_i e_{ij}^2}{e_{\text{tot},j}}, \qquad \text{so that } \sum_{i} c_i \Delta v_{ij} = x_j \frac{\sum_i c_i^2 e_{ij}^2}{e_{\text{tot},j}} = x_j e_{\text{tot},j}.$$
For per-process bins (`bintype 2` or `3`), each process directly receives its own `scaledbinmods_[i][j]`. Note that `CMSHistFuncWrapper.cc:63` has `// cache_.CropUnderflows();` commented out, so individual post-fit process shapes can technically take negative bin values even when the total is cropped at `1e-9`.

---

### 2.5 Exact Mathematics of `ValidateDatacards.py` Checks (`ValidationTools.cc`)

Let $h_0, h^+, h^-$ denote the **normalized** nominal, Up, and Down templates ($h / \int h$), and let $u = I^+/I_0$, $d = I^-/I_0$ denote `value_u()` and `value_d()` stored by CombineHarvester (for symmetric `lnN` with value $\kappa$, CombineHarvester sets $u = \kappa, d = 0$).

| # | JSON Key | Exact Mathematical Criterion (`ValidationTools.cc`) | Default Threshold |
|---:|---|---|---|
| 1 | `uncertVarySameDirect` | `type == "shape"` and $\big((u > 1 \land d > 1) \lor (u < 1 \land d < 1)\big)$ | — |
| 2 | `uncertTemplSame` | `type == "shape"` and $|u - d| < 10^{-7}$ and $\forall i \in [1, N_{\text{bins}}]$ with $|h_i^+| + |h_i^-| > 0$: $\dfrac{2|h_i^+ - h_i^-|}{|h_i^+| + |h_i^-|} \le 0.001$ | $10^{-7}$ norm, $10^{-3}$ bin |
| 3 | `emptySystematicShape` | Process rate $\neq 0$, `type == "shape"`, and $(u = 0 \lor d = 0)$ | $0$ |
| 4 | `largeNormEff` | Process rate $\neq 0$, and: for `shape`: $|u - 1| > c \lor |d - 1| > c$; for `lnN`: $|u - 1| > c$ (**bug: $d$ unchecked for asymmetric `lnN`!**) | `c = 0.1` (`--checkUncertOver`) |
| 5 | `smallShapeEff` | `type == "shape"`, $N_{\text{bins}} > 1$, and $\Delta^+ < 0.001 \land \Delta^- < 0.001$, where $\Delta^\pm = \sum_{i=1}^{N_{\text{bins}}} \dfrac{2|h_i^\pm - h_{0,i}|}{|h_i^\pm| + |h_{0,i}|}$ (skipping bins where denominator $= 0$) | `0.001` (hardcoded) |
| 6 | `smallShapeEff1bin` *(undocumented in `validation.md`)* | `type == "shape"` and $N_{\text{bins}} == 1$ (reports $\Delta^+, \Delta^-$ unconditionally) | $N_{\text{bins}} = 1$ |
| 7 | `emptyProcessShape` | Process `rate() == 0.0` | `0.0` |
| 8 | `emptyBkgBin` | Total background histogram bin $i$ satisfies $B_i \le 0$ (**note: does NOT check signal presence, contrary to `validation.md`!**) | $\le 0$ |
| 9 | `binErrorIsNotSumw2` *(undocumented in `validation.md`)* | In `autoMCStats` channels: flags if `GetBinErrorOption() != TH1::kNormal`, or `GetNcells() >= 3 && GetSumw2N() == 0`, or for all non-zero in-range bins $| |y_i| - e_i^2 | \le 10^{-6}\max(|y_i|, e_i^2)$ (`HistErrorsAreSqrtN`) | `1e-6` |
| 10 | `largeBinError` *(undocumented in `validation.md`)* | In `autoMCStats` channels, total background bin $i$ with $B_i \neq 0$ and $E_i / B_i > b$ (note: signed $B_i$, not $|B_i|$!) | `b = 2.0` (`--reportBinErrOver`) |
| 11 | `smallSignalProc` (INFO alert) | Signal process rate $S_p < s \cdot \sum_{q \in \text{sig}} S_q$ in channel | `s = 0.001` (`--reportSigUnder`) |

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Complete Datacard Grammar & Two-Phase Parser (`DatacardParser.py`)

`parseCard(file, options)` reads an ASCII (or `.gz` via `text2workspace.py`/`combineCards.py`) datacard in **two strictly distinct phases** separated by the `rate` line (`DatacardParser.py:370–654`):

#### Phase 1 — Header, Shapes, Observations & Yield Table (lines up to and including `rate`)
- **Ignored lines:** Blank lines and **any** line whose first whitespace-separated token `f[0]` is not one of `imax`, `jmax`, `kmax`, `shapes`, `Observation`, `observation`, `bin`, `process`, `rate` are **silently ignored** (which is why comment lines `# ...`, divider lines `----`, and `combineCards.py`'s `Combination of ...` title line are skipped). **Crucial quirk:** inline `#` comments are **not** stripped in Phase 1! That works for `imax 1 number of channels` because only `f[1]` is read, but appending `# comment` to a `shapes`, `observation`, `bin`, `process`, or `rate` line breaks token counts or `float()` parsing!
- **Counts header:**
  - `imax <N | *>` — number of channels (bins).
  - `jmax <M | *>` — number of **processes minus 1** (docs say "number of backgrounds", which is only true when there is exactly 1 signal; `DatacardParser.py:377` computes `nprocesses = int(f[1]) + 1`). Overridable with `--X-no-jmax`.
  - `kmax <K | *>` — number of systematic rows remaining *after* parser pruning (lines with zero effect on non-zero processes are subtracted from `nuisances`; `edit` lines reset `nuisances = -1`; `flatParam`, `rateParam`, `extArg`, `group`, `autoMCStats`, `discrete` are *not* counted in `kmax`, whereas `param` and `constr` *are*!).
- **`shapes` mapping lines:**
  ```
  shapes <process|*> <channel|*> <file|FAKE> [<obj_pattern> [<syst_obj_pattern>]]
  ```
  - Lookup precedence in `ShapeBuilder.getShape()` (`ShapeTools.py:677–693`):
    1. `(channel, process)`
    2. `(channel, *)`
    3. `(*, process)` *(only if `channel` was found in `shapeMap` without matching `process` or `*`, falling back to `shapeMap["*"]`!)*
    4. `(*, *)`
    (If `channel` is not in `shapeMap`, it searches `shapeMap["*"]` for `process` then `*`.)
  - **Special token `FAKE`:** `shapes * <chan> FAKE` (length 4 line, `names == ["FAKE"]`) turns a counting channel into a 1-bin dummy shape channel (`RooUniform` on `CMS_fakeObs[0,1]` with 1 bin, data in `RooDataHist` or `RooDataSet` with `CMS_fakeWeight`). Required for mixing counting and shape cards in `combineCards.py` (automated via `combineCards.py -S`).
  - **Built-in keyword substitutions** (`ShapeTools.py:704–713`):
    - `$PROCESS` → process name (or `--dataMapName`, default `data_obs`).
    - `$CHANNEL` → channel (bin) name.
    - `$SYSTEMATIC` → `<syst>Up` / `<syst>Down` (using original name from `systematicsShapeMap` if renamed via `nuisance edit rename`).
    - `$MASS` → `"%d" % mass` if `mass % 1 == 0` else `str(mass)`.
    - `$<WORD>` → `<VALUE>` via repeatable `--keyword-value WORD=VALUE` (cannot override protected keywords `PROCESS`, `CHANNEL`, `SYSTEMATIC`, `MASS`).
  - **File path resolution (`FileCache`, `ShapeTools.py:42–53`):** Checks `fname` relative to current working directory first; if absent and not absolute, checks `<datacard_dir>/<fname>`. Keeps an LRU-like cache of up to 250 open files (`maxsize=250`).
  - **Supported input backends (`ShapeTools.py:45–53, 720–847`):**
    1. **ROOT `TH1` (default):** `<file.root> <dir/hist>` (no `:` in object pattern).
    2. **ROOT `RooWorkspace`:** `<file.root> <ws_name>:<obj_name>` (note the **space** between file and `ws:obj`). Looks up `.data(oname)` → `.pdf(oname)` → `.function(oname)`. Automatically checks for `<oname>_norm` in the same workspace and imports/renames it to `shape{Sig|Bkg}_{proc}_{chan}__norm`. Rejects `RooExtendPdf`; verifies `RooAddPdf` has recursive coefficients (size $N-1$) or coefficients summing to $1 \pm 10^{-4}$.
    3. **ROOT `TTree`:** `<file.root> <tree_name>:<branch_name>` — builds a `RooDataSet` with hardcoded weight branch `__WEIGHT__[0.,1000.]` and builds `RooKeysPdf` if used as a template.
    4. **ROOT `TH1` with explicit observable name:** `<file.root> <th1_name>:<xvar_name>` — converts `TH1` to `RooDataHist` preserving physical x-axis `[xmin, xmax]`. *(Note: references undefined `_neverDelete` global in `ShapeTools.py:818,833` — broken in Python 3 unless defined!)*
    5. **Pandas DataFrame (`DataFrameWrapper.py`):** Triggered automatically if file extension is in `{.csv, .json, .html, .pkl, .xlsx, .h5, .parquet}` (added in Combine v9.0.0). Pattern `<idx1>:<idx2>:...[,<col_w>:<col_ww>]` (defaults to appending `:nominal` if `< 3` colon parts and `sum_w:sum_ww` columns), converted on the fly to `TH1F` with bin error $\sqrt{\text{sum\_ww}}$.
- **`bin` / `observation` block:**
  - `bin <b1> <b2> ...` — channel labels. **Must NOT start with a digit** (`re.match("[0-9]+", b)` raises `RuntimeError`, `DatacardParser.py:409–410`).
  - `observation <o1> <o2> ...` (or `Observation`). Value `-1` auto-fills from `TH1::Integral()` or `RooAbsData::sumEntries()`. Normalization consistency checks (`ShapeTools.py:539–546`, disabled via `--X-no-check-norm`): fails if `obs == 0 and norm > 0.01`, or `obs > 0 and abs(norm/obs - 1) > 0.005`.
- **`bin` / `process` / `process` / `rate` block:**
  - Four rows of equal length $N_{\text{cols}} = \sum_c N_{\text{proc},c}$.
  - The two `process` rows (names vs. integer IDs) may appear in **either order** (`DatacardParser.py:419–420` auto-swaps if row 1 token 0 matches `-?[0-9]+` and row 2 token 0 does not).
  - Process ID $\le 0 \implies$ **signal**; ID $> 0 \implies$ **background**. A process name must have identical signal/background classification across all channels. At least 1 signal is required unless `--X-allow-no-signal`; every bin must have $\ge 1$ non-zero background unless `--X-allow-no-background`.
  - `rate`: `-1` auto-fills from `TH1::Integral()` / `sumEntries()`. Consistency check: fails if `rate > 0` and $|I - \text{rate}| > 0.01 \cdot \max(1, \text{rate})$. Processes with `rate == 0` are dropped during workspace construction (except `gmN` with `N=0`, bumped to `1e-6`).

#### Phase 2 — Systematics & Directives (all lines after `rate`)
- Lines starting with `--` or `#` are skipped; inline `#` comments ARE stripped (`strip()`, `DatacardParser.py:288–293`, only when `idx > 0`); lines with $\le 1$ token after splitting are skipped (`DatacardParser.py:469–475`).
- Trailing `[nofloat]` on `lsyst` sets `nofloat = True` (marks the `RooRealVar` with attribute `globalConstrained=True`, `ModelTools.py:805–806`).
- If `lsyst` starts with a digit (`re.match("[0-9]+", lsyst)`), Combine **silently prefixes `"theta"`** (`123 -> theta123`, `DatacardParser.py:502–503`).
- For column-aligned systematics, `-` (or any string of dashes `---`) parses as `0.0` (no effect). Extra tokens past column `len(keyline)` are **silently ignored** (used for trailing inline prose comments in CMS cards!).
- Negative numeric entries raise `ValueError` for all types except `trG`, `dFD`, `dFD2`. Asymmetric `down/up` entries raise `RuntimeError` unless `pdf in ["lnN", "lnU"]` or `"?" in pdf`, and reject values $\le 0$.
- A systematic name cannot appear on both a `shape` line and an `lnN` line in the same datacard (`DatacardParser.py:481–492`); use `shape?` instead.

---

### 3.2 Exhaustive Directive & Systematic Reference Table

| Directive / PDF Type | Exact Syntax | Parameter Init & Bounds | Global Obs | RooFit Constraint Class | `optimizeBounds`? | Documented in `part2`? |
|---|---|---|---|---|---|---|
| `lnN` | `<n> lnN <κ\|κ_d/κ_u\|-> ...` | `0`, `[-7, 7]` | `<n>_In[0,-7,7]` | `SimpleGaussianConstraint` (or `RooGaussian`) | Yes | Yes |
| `lnU` | `<n> lnU <κ\|κ_d/κ_u\|-> ...` | `[-1, 1]` | None | `RooUniform` | No | Yes |
| `gmN` | `<n> gmN <N> <α\|-> ...` | `N+1`, $10^{-12}$-tail `[minExp,maxExp]` | `<n>_In[N,minObs,maxObs]` | `RooPoisson(..., 1)` | No | Yes |
| `gmM` | `<n> gmM <δ\|-> ...` (uniform $\delta$) | `1`, `[max(0.01,1-5δ), 1+5δ]` | `<n>_In[1/δ²,1,2/δ²+4]` | `RooGamma(..., δ², 0)` | No | **No** |
| `trG` | `<n> trG <v\|-> ...` ($v \in \mathbb{R}$) | `0`, `[max(-7,-1/v), min(7,-1/v)]` | `<n>_In[0,rmin,rmax]` | `RooGaussian` | No | **No** |
| `unif` | `<n> unif <lo> <hi> <v\|-> ...` | `[lo, hi]` | None | `RooUniform` | No | **No** |
| `dFD` / `dFD2` | `<n> dFD[2] <α> <v\|-> ...` | `0`, `[±(1+8/α)]` clipped at `-1/v` | `<n>_In[0,rmin,rmax]` | `RooGenericPdf` (`EXPR`) | No | **No** |
| `shape` | `<n> shape <s\|-> ...` | `0`, `[-4, 4]` | `<n>_In[0,-4,4]` | `SimpleGaussianConstraint` | Yes | Yes |
| `shapeN` | `<n> shapeN <s\|-> ...` | `0`, `[-7, 7]` | `<n>_In[0,-7,7]` | `SimpleGaussianConstraint` | Yes | Yes |
| `shape2` / `shape2a` / `shapeN2` / `shape*` | `<n> shape2[a]\|shapeN2\|shape* <s\|-> ...` | `0`, `[-7, 7]` | `<n>_In[0,-7,7]` | `SimpleGaussianConstraint` | Yes | **No** |
| `shapeU` | `<n> shapeU <s\|-> ...` | `[-1, 1]` | None | `RooUniform` | No | **`main` only** |
| `shape?` / `shapeN?` | `<n> shape[N]? <s\|κ\|κ_d/κ_u\|-> ...` | `0`, `[-7, 7]` *(even for `shape?`!)* | `<n>_In[0,-7,7]` | `SimpleGaussianConstraint` | Yes | Yes (`shape?`) |
| `shapeL` | *(deprecated)* | Raises `RuntimeError` | — | — | — | **No** |
| `param` (sym) | `<n> param <μ> <σ> [[lo,hi]]` | `μ`, `[lo,hi]` or `[μ-4σ, μ+4σ]` | `<n>_In[μ,lo,hi]` | `SimpleGaussianConstraint` | **No** | Yes |
| `param` (asym) | `<n> param <μ> -<σL>/+<σR> [[lo,hi]]` | `μ`, `[lo,hi]` or `[μ-4σL, μ+4σR]` | `<n>_In[μ,lo,hi]` | `RooBifurGauss` | **No** | Yes |
| `flatParam` | `<n> flatParam [v [x1,x2]]` | Existing var (`flatParam` attr) | None (or `<n>_In` with `--X-assign-flatParam-prior`) | None (or `RooUniform`) | No | Yes (basic) |
| `rateParam` (num) | `<n> rateParam <bin> <proc> <init> [[lo,hi]]` | `init`, `[lo,hi]` or unbounded (`flatParam` attr) | None | None (unless paired with `param`) | No | Yes |
| `rateParam` (expr) | `<n> rateParam <bin> <proc> <formula> <args>` | `RooFormulaVar` (`expr`) | None | None | — | Yes |
| `rateParam` (ws) | `<n> rateParam <bin> <proc> <file.root>:<ws>` | Imported `RooAbsReal` (`RecycleConflictNodes`) | None | None | — | Yes |
| `extArg` (num) | `<n> extArg <init> [[lo,hi]\|[const]]` | `init`, `[lo,hi]` or unbounded/const (`flatParam` attr) | None | None | No | Yes (not `[const]`) |
| `extArg` (ws) | `<n> extArg <file>:<ws>[:RecycleConflictNodes]` | Imported `RooAbsArg` | None | None | — | Yes |
| `constr` | `<n> constr <formula> [<deps>] <σ>` | Formula over existing vars | `<n>_In[0.]` *(not in `globalObservables`!)* | `RooGaussian` | No | **No** |
| `discrete` | `<n> discrete` | Existing `RooCategory` in `discreteParams` | None | Penalty inside `RooMultiPdf` | — | **No** |
| `group` | `<grp> group =\|+= <n1> <n2> ...` | Sets `group_<grp>` attr + `RooArgSet` | — | — | — | Yes |
| `nuisance edit` | `nuisance edit <cmd> ...` | Mutates `DC.systs`/`frozenNuisances` | — | — | — | Partial |
| `autoMCStats` | `<ch\|glob> autoMCStats <thr> [incSig=0] [mode=1]` | Gaussian `[-7,7]` or Poisson Garwood 7σ | `<p>_In` | `SimpleGaussianConstraint` / `RooPoisson` | Yes (Gauss only) | Yes (`bin-wise-stats.md`) |

**Morphing class selection matrix (`ShapeTools.py:852–1093`):**
- `TH1` + `autoMCStats` channel → `CMSHistFunc` (inside `CMSHistErrorPropagator` or `CMSHistSum`).
- `TH1` + `--use-HistPdf=never` (default) → `FastVerticalInterpHistPdf2` (`qalgo=0` for `shape`, `-1` for `shapeN`, `100` for `shape*`).
- `RooDataHist` / `RooHistPdf` + `--use-HistPdf=never` → `FastVerticalInterpHistPdf2` (1D) or `FastVerticalInterpHistPdf2D2` (2D); 3D raises `ValueError`.
- `RooParametricHist` → calls `nominalPdf.addMorphs(shapeUp, shapeDown, coeff, qrange)`.
- `--use-HistPdf=always` or parametric `RooAbsPdf` → `VerticalInterpHistPdf` (`shape2a`), `FastVerticalInterpHistPdf` (`shape2`/`shapeN2`), or `VerticalInterpPdf` (all others).

---

### 3.3 The `nuisance edit` Sub-Language (`NuisanceModifier.py`)

Executed **eagerly during parsing** in `text2workspace.py` (`options.evaluateEdits = True`), or **deferred and rewritten** in `combineCards.py` (`options.evaluateEdits = False`). Channel and process arguments support `*` (match all) or Python regex matched via `fullmatch()` (requiring full-string match; `+` in `channel` is auto-escaped to `\+`, `NuisanceModifier.py:73`).

| Command | Exact Syntax | Supported Options | Behavior & Caveats |
|---|---|---|---|
| `add` | `nuisance edit add <proc> <chan> <name> <pdf> <val> [opts]` | `addq`, `overwrite` | Adds or updates cells. Without `addq`/`overwrite`, raises `RuntimeError` if a cell already has non-null value. `addq` adds in log-quadrature ($\exp\sqrt{(\ln v_1)^2 + (\ln v_2)^2}$) for `lnN`/`lnU` only; rejects opposite signs. |
| `drop` | `nuisance edit drop <proc> <chan> <name> [opts]` | `ifexists` | Sets matching cells to `0`. Matches `<name>` by `fullmatch` regex. Raises if nothing matched (unless `channel == "*"` or `ifexists`). |
| `rename` (local) | `nuisance edit rename <proc> <chan> <old> <new> [opts]` | `ifexists` | Moves matching `(proc, chan)` entries from `old` to `new`, recording `systematicsShapeMap[new, b, p] = old` so original `Up`/`Down` histograms are still loaded! Vetoes `flatParam`, `constr`, `trG`, `gmN`; skips `param`. |
| `rename` (global) | `nuisance edit rename <old> <new>` | *(none)* | Renames `old -> new` across all `shape[N]`, `lnN`, and `param` lines (records `systematicsParamMap[old] = new` and uses `RooFit::RenameVariable` on workspace import, freezing the old name). Must come *after* local renames. |
| `changepdf` | `nuisance edit changepdf <name> <newpdf>` | *(none)* | Converts between `lnN`/`lnU` $\leftrightarrow$ `trG`/`unif`/`dFD`/`dFD2` (applying `log`/`exp` to values!) or between `shape*` variants. |
| `merge` | `nuisance edit merge <proc> <chan> <name1> <name2> [opts]` | `ifexists` | Calls `doAddNuisance(..., name1, pdf2, val2, "addq")` and zeroes `name2`. Only works for `lnN`/`lnU` going in the same direction. |
| `split` | `nuisance edit split <proc> <chan> <old> <n1> <n2> <v1> <v2> [opts]` | `ifexists` | Replaces non-null cells of `old` with two uncorrelated nuisances `n1=v1`, `n2=v2` (using `overwrite`) and zeroes `old`. |
| `freeze` | `nuisance edit freeze <regex> [opts]` | `ifexists` | Adds matching names to `DC.frozenNuisances` (set constant in `ModelBuilder.runPostProcesses()` and `doNuisances()`, overridable at runtime with `--floatNuisances`). **Has short-circuit bug across parameter containers (see Section 4).** |
| `flip` *(undocumented)* | `nuisance edit flip <proc> <chan> <name> <p2n\|n2p> [ifexists]` | `p2n`, `n2p`, `ifexists` | Inverts `lnN` values ($v \mapsto 1/v$) from positive-correlated to anti-correlated (`p2n`) or vice versa (`n2p`). Works on symmetric and asymmetric `lnN` only. |

---

### 3.4 `group`, `autoMCStats`, Channel Masking & `combineCards.py`

- **Nuisance groups (`DatacardParser.py:582–609`, `ModelTools.py:859–896`):**
  - `<grp> group = <n1> <n2> ...` creates a new group (redefining an existing group raises `RuntimeError`).
  - `<grp> group += <n1> <n2> ...` appends to an already-defined group (appending to an undefined group raises `RuntimeError`).
  - `doNuisancesGroups()` validates every member against `DC.getAllVariables()`, sets boolean attribute `group_<grp> = True` on each `RooRealVar`/`RooCategory`, and defines `RooArgSet("group_<grp>")` in the workspace.
  - `text2workspace.py` also auto-creates `group_POI` (attribute on POIs) and `group_autoMCStats` (`RooArgSet` containing all `autoMCStats` parameters, `ShapeTools.py:369–377`). Note: `group_autoMCStats` does **not** set the `group_autoMCStats` attribute on individual variables, only the named `RooArgSet`; subsets are frozen via `--freezeParameters 'rgx{prop_bin<channel>_bin.*}'`.
- **Channel masking (`--channel-masks`):**
  - Enabled at workspace creation with `text2workspace.py --channel-masks` (`DatacardParser.py:160–165`, `ShapeTools.py:388–403`).
  - Calls `PhysicsModelBase::getChannelMask(bin)` (`PhysicsModel.py:37–44`), which creates constant `RooRealVar`s `mask_<bin>[0]` (reusing an existing workspace variable if already defined in the card) and registers them via `RooSimultaneousOpt::addChannelMasks(maskList)`.
  - At runtime, passing `--setParameters mask_<bin>=1` masks channel `<bin>` out of the NLL (its likelihood term is skipped while its nuisance constraints remain active — useful for blind control-region-only fits or post-fit signal-region extrapolation).
  - Requires `RooSimultaneousOpt` (silently skipped if `--no-optimize-pdfs` is set!). In `v11.1.0 -> main` (commit `cf375fc`, 2026-10-15), channel masking was also extended to the new RooFit NLL backends and codegen gradients.
- **`combineCards.py` CLI & Mechanics (`scripts/combineCards.py`):**
  - Invocation: `combineCards.py [options] [Name1=card1.txt Name2=card2.txt ...] > combined.txt`. Without `Name=`, labels default to `ch1`, `ch2`, ...; special label `.` preserves original bin names (`combineCards.py:176–193`).
  - Single-bin cards get channel name `Name`; multi-bin cards get `Name_<oldbin>`.
  - Flags: `-s/--stat`, `-S/--force-shape` (injects `shapes * <bout> FAKE` for counting cards), `-a/--asimov` (parsed in `OptionParser`, **never actually implemented in the script body!**), `-P/--prefix`, `--xc/--exclude-channel <regex>`, `--ic/--include-channel <regex>`, `--X-no-jmax`, `--xn-file <file>`, `--en-file <file>`, `--drop_regularization_terms`, `--keyword-value KEY=VALUE` (added in v10.6.0 PR #1245).
  - Automatically promotes matching systematics across cards when one uses `shape*` and another uses `lnN` into `shape*?` (`combineCards.py:272–287`).
  - Prunes any systematic with all `-` across retained channels, and strips pruned names from `group` lines (`combineCards.py:424–431`, added in v10.6.0 PR #1238).
  - Emits non-formula `rateParam`s before `extArg`s and formula `rateParam`s after (PR #1047, v10.2.0), and rewrites `nuisance edit` lines with `label` prefixes and auto-appended `ifexists`, sorting them in descending token-count order (`combineCards.py:545–548`) so local 4-arg edits precede global 2-arg renames.

---

### 3.5 `text2workspace.py` Pipeline, Options & Runtime Defines (`--X-rtd`)

#### `ModelBuilder.doModel()` Execution Order (`ModelTools.py:165–196`)
1. `doObservables()` → loads shapes (`prepareAllShapes()`), defines `CMS_channel` & `CMS_th1x` (or per-channel `CMS_th1x_<bin>` under `--X-no-optimize-bins`), builds combined `data_obs` via `CombDataSetFactory::doneUnbinned()` (`ShapeTools.py:637–641`).
2. `physics.doParametersOfInterest()` → creates `r[1,0,20]` (default) and `MH` (if `-m != 0`), tags `group_POI`.
3. `physics.preProcessNuisances(DC.systs)` → physics-model hook.
4. `doNuisances()` → creates nuisance `RooRealVar`s, `_In` global observables, and `_Pdf` constraint PDFs for all entries in `DC.systs` (including `param`, `lnN`, `shape`, `gmN`, etc.).
5. `doExtArgs()` → imports external workspace args or creates `extArg` `RooRealVar`s (skips if `self.out.arg(rp)` already exists!).
6. `doRateParams()` → pass 1: workspace imports (type 2); pass 2: numeric free `rateParam`s (type 0); pass 3: iterative dependency resolution for formula `rateParam`s (type 1, fails on circular/missing dependencies). **Crucial precedence:** `param` > `extArg` > numeric `rateParam` > formula `rateParam` (the first creator wins; subsequent lines of the same name reuse the variable!).
7. `doAutoFlatNuisancePriors()` → creates `RooUniform` priors if `--X-assign-flatParam-prior`.
8. `doFillNuisPdfsAndSets()` → defines `nuisances`, `globalObservables`, `nuisancePdf`.
9. `doExpectedEvents()` → builds `n_exp_bin<b>_proc_<p>` (`RooRealVar` or `ProcessNormalization`).
10. `doIndividualModels()` → builds per-channel `pdf_bin<b>` (`RooAddPdf` or `RooRealSumPdf(CMSHistErrorPropagator|CMSHistSum)`), runs `setupBinPars()` for `autoMCStats`, creates `CMSHistFuncWrapper`s (or `CMSHistSumWrapper`s in `main`), defines `group_autoMCStats`.
11. `doNuisancesGroups()` → defines `group_<name>` sets/attributes.
12. `doCombination()` → builds `RooSimultaneousOpt` (`model_s`, `model_b`), applies channel masks, renames duplicate branch nodes (`RenameDupObjs`), applies `param` renamings.
13. `runPostProcesses()` → freezes `DC.frozenNuisances`.
14. `doModelConfigs()` → writes `ModelConfig`, `ModelConfig_bonly`, `discreteParams` into `RooWorkspace("w")` and saves to `.root`.

#### Key `text2workspace.py` CLI Options (`DatacardParser.py:12–285`, `text2workspace.py:23–61`)

| Flag | Default | Purpose |
|---|---|---|
| `-P / --physics-model` | `...:defaultModel` | Physics model `module:object` (`--PO` passes repeatable options). |
| `-m / --mass` | `0` | Mass value for `$MASS` substitution and `MH` variable. |
| `--keyword-value WORD=VAL` | `[]` | Custom `$WORD` substitution in `shapes` lines. |
| `--channel-masks` | `False` | Create `mask_<bin>` variables in `RooSimultaneousOpt`. |
| `--use-histsum` | `False` | Use memory-optimized `CMSHistSum` instead of `CMSHistErrorPropagator` for `autoMCStats`. |
| `--no-wrappers` | `False` | Skip `CMSHistFuncWrapper` / `CMSHistSumWrapper` creation (faster build, disables per-process BB-redistributed post-fit shapes). |
| `--no-b-only` / `--for-fits` | `False` | Omit `model_b` / `ModelConfig_bonly` to halve workspace build time and size. |
| `--no-optimize-pdfs` | `False` | Use standard `RooSimultaneous` & `RooGaussian` instead of `RooSimultaneousOpt` & `SimpleGaussianConstraint`. |
| `--optimize-simpdf-constraints` | `none` | `none` (constraints on every channel), `lhchcg` (normal constraints on channel 0 only; BB constraints per channel), `cms` (constraints attached to `RooSimultaneousOpt::addExtraConstraints`). |
| `--default-morphing` | `shape` | Morphing algorithm substituted when datacard writes `shape`. |
| `--use-HistPdf` | `never` | `never` (default: `FastVerticalInterpHistPdf2`), `always` (`RooHistPdf`), `when-constant`. |
| `--X-no-optimize-bins` | `optimize=True` | Per-channel `CMS_th1x_<bin>` observables instead of single padded `CMS_th1x[0, maxbins]`. |
| `--X-no-optimize-bound-nusances` | `optimize=True` | Disable `optimizeBounds` attribute on `lnN`/`shape`/BB-Gaussian nuisances. *(Typo `nusances` is baked into the CLI flag!)* |
| `--X-pack-asympows` | `False` | Pack shape normalization `AsymPow`s into `ProcessNormalization` instead of `RooProduct`. |
| `--X-exclude-nuisance <regex>` | `[]` | Drop matching nuisances during parsing. |
| `--X-rescale-nuisance <regex> <f>` | `[]` | Multiply Gaussian constraint $\sigma$ (and bounds) by $f$. |
| `--X-nuisance-function` / `--X-nuisance-group-function` | `[]` | Replace Gaussian constraint $\sigma$ with a RooFit function (and dynamic $\pm 5\sigma$ bounds). |
| `--X-assign-flatParam-prior` | `False` | Add `RooUniform` prior for `flatParam`s (for Bayesian/toys). |
| `--X-no-check-norm` / `--X-no-jmax` / `--X-allow-no-signal` / `--X-allow-no-background` | `False` | Disable parser/shape validation checks. |
| `--dump-datacard` | `False` | Emit standalone Python script (like `docs/part2/runcard.py`) and exit. |
| `--just-check-physics-model` | `False` | Validate physics model without building PDFs/workspaces. |
| `--remove-multipdf` | `False` | Replace `RooMultiPdf` with its active-index PDF. |

#### Key Runtime Defines (`--X-rtd`, Defaults from `bin/combine.cpp:316–333`)

| Runtime Define (`--X-rtd`) | Default | Effect Relevant to Datacards, Shapes & `autoMCStats` |
|---|---|---|
| `MINIMIZER_no_analytic` | `0` (analytic BB **ON** since v8.2.0) | Set `=1` (or bare name) to disable closed-form analytic Barlow-Beeston profiling and hand BB-lite parameters to Minuit. |
| `OPTIMIZE_BOUNDS` | `1` | Unbinds `optimizeBounds`-tagged nuisances (`lnN`, `shape`, Gaussian `autoMCStats`) in `FitDiagnostics`/`MultiDimFit`; `=0` keeps `[-7,7]`/`[-4,4]`. |
| `ADDNLL_RECURSIVE` | `1` | Assumes `RooAddPdf` coefficients are recursive; must pass `ADDNLL_RECURSIVE=0` for non-recursive `RooAddPdf`s (`settinguptheanalysis.md:230`). |
| `ADDNLL_ROOREALSUM_FACTOR` / `NONORM` / `BASICINT` / `KEEPZEROS` / `CHEAPPROD` | all `1` | Caching/factorization optimizations for `RooRealSumPdf` (`autoMCStats`). Disabling `BASICINT=0` or `KEEPZEROS=0` breaks analytic BB on zero-count bins (`combine_fit_baseline.md:210–211`). |
| `ADDNLL_HISTNLL` / `ADDNLL_HFNLL` / `ADDNLL_HISTFUNCNLL` / `ADDNLL_GAUSSNLL` / `ADDNLL_PRODNLL` / `ADDNLL_CBNLL` | all `1` | Enables Combine's fast caching PDF/constraint evaluators (`CachingNLL.cc`). |
| `MINIMIZER_freezeDisassociatedParams` + `MINIMIZER_multiMin_*` | `0` | Accelerates `discrete` (`RooMultiPdf`) profiling by freezing irrelevant parameters, hiding constants/constraints, or masking channels. |
| `MINIMIZER_skipDiscreteIterations` | `0` | Debug flag skipping discrete profiling loops. |

---

### 3.6 Sanity-Checking, Validation & In-Browser Tooling

1. **`test/systematicsAnalyzer.py` (`settinguptheanalysis.md:542–625`):**
   - Summarizes every systematic (type, min/max normalization effect range, affected processes & channels) in expandable HTML (`-f html`, default) or terminal text (`-f brief`).
   - Flags: `-a/--all` (default reports `lnN` only!), `--noshape` (required for counting cards), `-s/--grep <regex>`, `--t2w` (to evaluate `param` effects), `-m <mass>`, `-D <dataset>`.
2. **`test/printWorkspaceNormalisations.py` (`settinguptheanalysis.md:627–737`):**
   - Inspects a compiled `.root` workspace, walking each channel's `n_exp_*` / `ProcessNormalization` / `RooProduct` tree and dumping every log-normal $\kappa$, asymmetric $(\kappa_{\text{lo}}, \kappa_{\text{hi}})$, `rateParam`, and `default value`.
3. **`ValidateDatacards.py` (`CombineHarvester/CombineTools`, `docs/part3/validation.md`):**
   - Runs `ch.ValidateCards()` on a datacard and writes a 4-space-indented sorted JSON report (`validation.json` by default) plus summary stdout controlled by `--printLevel 0..3` and `--readOnly`.
   - CLI flags: `cards`, `-p/--printLevel` (default `1`), `--readOnly`, `-c/--checkUncertOver` (default `0.1`), `-s/--reportSigUnder` (default `0.001`), `-b/--reportBinErrOver` (default `2`, **undocumented in `validation.md`!**), `--jsonFile` (`validation.json`), `--mass` (`*`).
   - Runs via CombineHarvester's C++ datacard parser (`cb.SetFlag("check-negative-bins-on-import", 0)`, `cb.SetFlag("workspaces-use-clone", True)`).
4. **In-Browser Tools (`docs/part6/in_browser_tools.md`, added in v10.3.0 PR #1122):**
   - **jsROOT:** External link (`https://root.cern/js/latest/`) for browsing shape `.root` files.
   - **Datacard Viewer (`view_datacard.html`):** Single-file client-side Vue 2 + Less 3 app (drag-and-drop `.txt`). Exposes:
     - **Sticky-header / sticky-first-column matrix** of systematic strengths across `(bin, process)` columns (with a logarithmic slider capping rendered columns, default `max_bp = 20`, max `1000`, for browser responsiveness).
     - **Rich multi-line filter DSL** (`<+|-><~|^|$|"|/><pattern>`, `#` comments) independently for bins, processes, and systematics, plus process-type radio (`both`/`signal`/`background`), rate range `(min_rate, max_rate)`, systematic-type checkboxes, and systematic-group checkboxes (with tooltips listing group members).
     - **Multi-key sorting** on `(Bin, Process, PID, Rate)` and `(Systematic, Type)`.
     - **Configurable log-HSL color scales** for both systematic magnitudes (blue special color `hsl(240, 100%, 90%)` for `shape` with value `1`) and process rates.
     - **Overview counts table** comparing `Header ([ijk]max)` vs. `Total` vs. `Filtered`.
     - **Dedicated Rates + Observation + `autoMCStats` table**, with **Observation blinded by default** (`obs_show: false` displays `'blind'` until the user ticks the `Observation` checkbox!).
     - **Separate tables** for `extArg` and `nuisance edit` (with raw/tabular toggle), while `rateParam`s are expanded into the main systematic matrix!
     - **Parser warning collector** (`data.warns`, though notably **never rendered in the HTML template** — a silent UX omission; see Section 4!).
   - **Covariance Viewer (`view_cov_json.html`):** Single-file Vue 2 + Less 3 app (drag-and-drop `.cov.json`).
     - **Expected JSON schema:**
       ```json
       {
         "labels": ["param_1", "param_2", "..."],
         "cov": [[...]],
         "cor": [[...]],
         "qual": 3
       }
       ```
       Requires `labels` (non-empty `Array<string>`) and at least one of `cov` or `cor` ($N \times N$ numeric matrix, values expected in $[-1, 1]$ for color scale); optional `qual` (number or string, displayed as fit quality).
     - **UX features:** `cov`/`cor` dropdown toggle, configurable off-diagonal magnitude threshold slider (default `0.01`, hides any row/column whose off-diagonal entries within kept labels are all `< thresh`), multi-line include/exclude filter DSL, multi-line regex label-shortening rules with **automatic label-collision warning**, vertical rotated column headers, and **automatic `_`-token color clustering** (top `clusterNum` repeated underscore-delimited tokens across labels get distinct `hue-rotate` colors, dramatically improving readability of verbose CMS nuisance names like `CMS_scale_j_FlavorQCD_2018`).

---

### 3.7 Version Evolution: `v10.3.1 -> v11.1.0 -> main` Delta

| Version / Commit | Change Relevant to Datacards, Systematics, Validation & `autoMCStats` |
|---|---|
| `v10.3.0` (PR #1122, #1139, #1144) | Added `part6` in-browser tools (`view_datacard.html`, `view_cov_json.html`); dropped Python 2 support; fixed `shapeN` bug in `CMSHistFunc`. |
| `v10.3.2` (PR #1166, #1177) | Added value clamping for `RooRealVar` parameters; fixed `nullptr` check for `RooAbsArg` in `ShapeTools.py`. |
| `v10.4.1` (PR #1137, #1188, #1192) | **Ran analytic Barlow-Beeston *before* likelihood evaluation** (fixing lagging evaluation); added non-uniform binning codegen for `FastVerticalInterpHistPdf2`; fixed `_get_shape_cache` / `_get_pdf_cache` default-mutable-dict caching bug in `ShapeBuilder`! |
| `v10.4.2` (PR #1194) | Immediately `safe_import` `CMSHistFuncWrapper` inside `doIndividualModels()`. |
| `v10.5.1` (PR #1209, #1217, #1221, #1233) | Throw runtime error when CLI sets parameter outside range; implemented `ProcessNormalization::doEval()` for RooFit vectorized backend; added codegen to `RooParametricHist`; removed unneeded BB cache members. |
| `v10.6.0` (PR #1238, #1240, #1245) | `combineCards.py` now prunes systematics affecting no process/channel (and removes them from `group`s) and adds `--keyword-value`; fixed `rebinH1()` memory leak in `ShapeTools.py` (`rebins.SetOwner(True)`). |
| `v10.6.1` (PR #1243, #1247) | Replaced deprecated `RooRealVar::removeRange()` with `removeMin()`/`removeMax()`; fixed split delimiter for `--floatNuisances`. |
| `v11.0.0` (2026-07-24) | Targeted CMSSW 16 / ROOT 6.36.07; added `pandas` to `pixi.toml` (needed by `DataFrameWrapper` / `ShapeTools` import). |
| `v11.1.0` (2026-09-28) | Schema evolution for `RooBernsteinFast`, discrete profiling docs, numerical stability fix for Double Crystal Ball tail integrals, ROOT master cache-removal compatibility. |
| **`main` post-v11.1.0 (Oct–Nov 2026)** | **`170831c`:** Documented `shapeU` in `settinguptheanalysis.md`. **`290c340`:** Removed obsolete `len(X) > 1000` factory warning in `ModelTools.py`. **`1f85345`:** Fixed `Datacard.renameNuisanceParameter` crashing on immutable tuple entries in `DC.systs` (and made `DatacardParser.py` keep lists). **`944bb51`, `34823b7`, `86f0af2`, `39f04b5`:** Added `CMSHistSumWrapper` + analytic integral over observable for both `CMSHistFuncWrapper` and `CMSHistSumWrapper`, bringing `--use-histsum` to parity with `CMSHistErrorPropagator` in `FitDiagnostics --saveShapes`! **`8a183a8`, `69886fe`, `02a7540`:** Fixed `CMSHistSum` Poisson BB shifts to use `finalcache_` (fixing `shapeN` + Poisson BB), replaced `int(...)` with `std::floor(...)`, and unified `smoothStepFunc`. **`cf375fc`:** Supported channel masking and codegen gradients on RooFit NLL backends. **`6983f28`:** Fixed pre-fit uncertainties for flat constraints (`lnU`/`shapeU`/`unif` now have no pre-fit uncertainty in `nuisances_prefit`). **`0c1c611`:** Stopped stripping `_prod` suffix from process names in `ShapeTools.py:254` (previously broke any process whose name literally ended in `_prod`!). **`4d199a0`:** Fixed `ShapeTools.py` to check `observation` mismatch even when the data histogram is empty (`hasNorm` flag instead of `if norm != 0`). |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 Parser, `combineCards.py` & `nuisance edit` Bugs and Traps

1. **Stale documentation contradicts parser on numeric bin names:** `settinguptheanalysis.md:31, 47, 237` claims bins are labelled `1` through `imax` and shows `bin 1 1` in the `simple-shapes-parametric` snippet. In reality, `DatacardParser.py:409` raises `RuntimeError("Error: Bin 1 starts with a digit!")` (and the actual tutorial file `simple-shapes-parametric.txt` uses `bin1` and `vogian_sigma`, not `1` and `sigma`). Meanwhile, nuisance names starting with a digit are **silently mutated** to `"theta" + lsyst` (`DatacardParser.py:502–503`)!
2. **Broken `combineCards.py` symmetric `param` consistency check (`combineCards.py:167, 221`):**
   - `compareParamSystLines()` checks `if float(a[1]) != float(a[1]): return False` — comparing `a[1]` against **itself**! Thus `combineCards.py` silently accepts conflicting widths on symmetric `param` lines across cards and keeps whichever card came first.
   - When a mismatch *is* caught (different means or asymmetric widths), line 221 executes `"Parameter uncertainty %s mismatch between cards, %g != %g" % lsyst` (3 placeholders, 1 argument), crashing with a Python `TypeError` instead of a useful message.
3. **Broken `combineCards.py` `type` builtin shadowing (`combineCards.py:263`):** `elif type in ("lnN", "gmM"):` checks Python's built-in `type` class instead of the local variable `pdf`, so the branch is permanently dead code (and `combineCards.py -a/--asimov` is accepted on the CLI and silently does nothing!).
4. **`nuisance edit freeze` regex short-circuit bug (`NuisanceModifier.py:388–397`):** `doFreezeNuisance` searches `[flatParam, rateParam, discrete, extArg]` first, and only enters the `DC.systs` loop inside `if not found:`. A wildcard like `nuisance edit freeze .*` or `nuisance edit freeze bkg_.*` that matches even one `rateParam` will **silently fail to freeze any `lnN`/`shape`/`param` nuisances** matching that regex!
5. **`Datacard.print_structure()` mutates and destroys `binParFlags` (`Datacard.py:165`):** The last line of `print_structure()` executes `self.binParFlags = {}` (an accidental paste from `__init__`), wiping out `autoMCStats` configuration if a script calls `print_structure()` before building a model.
6. **`rateParam` `"AND"` dictionary key delimiter (`DatacardParser.py:335`, `combineCards.py:312`):** `DC.rateParams` keys on `f"{bin}AND{proc}"` and splits back via `K.split("AND")[0], K.split("AND")[1]`. Any channel or process name containing the substring `AND` (e.g., `BAND_SR`, `CR_CAND`) silently corrupts `combineCards.py`!
7. **Silent parameter collision & precedence rules (`ModelTools.py:175–180, 219, 285, 317, 355`):**
   - Parameter creation runs in order `POI -> doNuisances() -> doExtArgs() -> doRateParams(ws -> num -> formula)`. If a `rateParam` or `extArg` reuses a name already created as a POI (e.g., `r`) or `lnN`/`shape` nuisance, it silently attaches that existing variable as a multiplicative rate factor (e.g., `r` then scales the `rateParam`'s background too!).
   - If two `rateParam` lines define the same name on different bins/processes with different initial values or ranges, whichever `(bin, proc)` entry is iterated first wins and sets the initial value and range; subsequent lines ignore their `[min,max]` and init values.
   - If two `rateParam` lines of the same name match the *same* `(bin, proc)`, `doExpectedEvents()` appends the variable to `factors` twice, squaring its effect!
   - An `extArg` with malformed bracket like `k extArg 2 [5]` strips `[]` and passes `k[2,5]` to RooFit factory, creating a variable in `[2, 5]` initialized at `3.5` instead of erroring (`ModelTools.py:251–262`).
8. **Silent `constr` omissions (`ModelTools.py:587–638`):** `constr` forces `self.options.verbose = 10` during its factory call, never appends `<name>_In` to `globalObservables`, and its auto-dependency parser (`re.split("\\+|-|\\*|/|\\(|\\)", formula)`) breaks on scientific notation like `1e-3`, functions other than `TMath::Exp`, or `@0`-style formulas unless the explicit `{var1,var2}` dependency argument is passed.
9. **Phase-1 vs. Phase-2 comment asymmetry:** Inline `#` comments work after `rate` (`strip()`), fail before `rate`; trailing prose without `#` works on `imax`/`jmax`/`kmax` and column-aligned systematic rows, fails on `observation`/`rate`/`rateParam`/`autoMCStats`.
10. **Inconsistent `shape` vs. `shape?` / `shapeN` default ranges (`ModelTools.py:414`):** `r = "-4,4" if pdf == "shape" else "-7,7"`. Thus `shape` creates `[-4, 4]`, whereas `shape?`, `shapeN`, `shape2`, and `lnN` create `[-7, 7]`! In `Significance` and `AsymptoticLimits` (which do *not* call `optimizeBounds`), changing a line from `shape` to `shape?` silently widens its allowed pull range from $\pm 4\sigma$ to $\pm 7\sigma$.
11. **`DataFrameWrapper.py` bugs:** `pd.read_excel(self.path, sheetname, ...)` passes `self.path` (still containing `:sheetname`) instead of `filepath` (lines 43–50); `pd.read_html()` returns a `list` of DataFrames rather than a `DataFrame` (lines 37–39).

### 4.2 Shape Morphing & `autoMCStats` Numerical Traps

12. **`minscale` global `smoothRegion` shrinkage (`ShapeTools.py:915–935`):** If *one* shape systematic on a process has a scale factor $< 1$ (e.g., `sigma shape 0.5 -`), `qrange = minscale = 0.5` is passed to the entire `FastVerticalInterpHistPdf2` / `CMSHistFunc` — shrinking the smooth polynomial transition region from $[-1, 1]$ to $[-0.5, 0.5]$ for **every other** `scale = 1` shape systematic on that process!
13. **Silent `1e-3` normalization drop & `"%f"` 6-digit truncation (`ShapeTools.py:1160–1179`):** Shape systematics with both $|\kappa_{\text{up}} - 1| < 10^{-3}$ and $|\kappa_{\text{down}} - 1| < 10^{-3}$ have their normalization `AsymPow` silently dropped. Non-dropped kappas are formatted through `"%f"` (6 decimal places) into `RooConstVar` names and values unless `--X-pack-asympows` is enabled.
14. **Process-name `_prod` stripping bug (pre-`main`, fixed `0c1c611`):** In `v11.1.0` (`ShapeTools.py:254–255`), `if n.endswith("_prod"): parname = n[:-5]` blindly stripped `_prod` from any Poisson BB parameter name — corrupting workspace creation if any physics process name ended in `_prod`!
15. **Zero-based vs. one-based bin indexing in `autoMCStats`:** `CMSHistErrorPropagator::setupBinPars()` names parameters `prop_bin<channel>_bin<j>` using **0-based** `j` (`0 .. nbins-1`, `CMSHistErrorPropagator.cc:298,405`), whereas `TH1` bins (and `ValidateDatacards.py` `emptyBkgBin` / `largeBinError`) are **1-based** (`1 .. nbins`). Notice even `bin-wise-stats.md:43–50` shows `Bin 0` (content `0`, ignored) and `Bin 1` (`prop_bin..._bin1`)!
16. **`autoMCStats` `sub_err <= 0` drops signal MC stat errors:** When `include-signal = 0` (default) and a bin has zero background error ($e_{\text{sub},j} = 0$) but non-zero signal MC error, line 315 (`if (sub_err <= 0.) continue;`) skips the entire bin, contradicting `bin-wise-stats.md:18`'s claim that "the uncertainties on all signal processes are always included in the actual model".
17. **`autoMCStats` with `v_p = 0, e_p > 0` creates a Gaussian parameter:** Contrary to `bin-wise-stats.md:28` ("Processes where $n_i = 0$ are skipped"), `CMSHistErrorPropagator.cc:388` (`else if (v_p >= 0 && e_p > v_p)`) actually creates a Gaussian nuisance parameter when $v_p = 0$ and $e_p > 0$ (e.g., cancelled positive/negative NLO weights in a bin). Meanwhile, bins with $v_p < 0$ and $e_p > 0$ are silently ignored (`bintype = 4`).
18. **`autoMCStats` error message typo (`DatacardParser.py:612`):** The error string says `[hist-mode = 0]`, whereas the actual default on line 615 is `1`, and `hist-mode = 0` silently skips setting *any* `Up`/`Down` shapes in `ShapeTools.py:969–980` (leaving `storage_` zero-initialized!).
19. **Non-analytic vs. analytic BB subtly changes Minuit error level and convergence (`combine_fit_baseline.md:214–225`):** Turning on `--X-rtd MINIMIZER_no_analytic` not only hands BB parameters to Minuit, it also keeps a single `RooMinimizer` instance across fit/Hesse/Minos (retaining Combine's `0.494473` error level for `0.68` rather than RooFit's `0.5` for `0.6827`!) and minimizes once instead of twice.
20. **`gmN` pre-fit initialization at $N+1$ vs. datacard rate $N\alpha$:** Because `gmN` initializes $\theta = N + 1$ (`ModelTools.py:513`), the pre-fit expected yield evaluated at the workspace's initial parameter values is $(N+1)\alpha$, **not** the datacard's `rate` $N\alpha$!
21. **Multi-channel `TH1` padding (`--X-no-optimize-bins`):** By default (`optimizeTemplateBins=True`), all `TH1` channels share one observable `CMS_th1x[0, maxbins]`, and shorter channels are zero-padded to `maxbins` (cropped to `1e-9` without `autoMCStats`, or hidden via `setActiveBins(maxbins)`). This leaks padded extra bins into `FitDiagnostics --saveShapes` histograms (`combine_fit_baseline.md:391–393`).

### 4.3 `ValidateDatacards.py` & In-Browser Tool Gotchas

22. **Three `ValidationTools.cc` / `ValidateDatacards.py` bugs & doc mismatches:**
    - `CheckNormEff()` (`ValidationTools.cc:161`) only checks `value_u()` for `lnN`, completely blind to large downward asymmetric `lnN`s (e.g., `0.50/1.05`).
    - `CheckEmptyBins()` (`ValidationTools.cc:180–191`) flags *all* bins with total background $\le 0$, ignoring whether signal is present (contradicting `validation.md:209`).
    - `ValidateDatacards.py:133` prints `smallShapeEff1bin` using `print_process_info` (expects 2-level dict) on a 3-level dict `{uncert: {bin: {proc}}}`, corrupting counts and labels.
    - `ValidateCards()` (`ValidationTools.cc:384`) sets `is_shape_card = 0` if *any* process uses a PDF or lacks a `TH1` shape (e.g., a single `FAKE` counting control region in a shape combination), silently disabling 5 of the 11 checks for the entire card!
    - `HistErrorsAreSqrtN()` (`ValidationTools.cc:194`) leaks every cloned `TH1`.
    - `docs/part3/validation.md` is stale: documents only 8 of the 11 checks and omits `-b/--reportBinErrOver`.
23. **`view_datacard.html` parser limitations & invisible warnings:**
    - Collects parsing errors into `this.warns` (`view_datacard.html:223, 250`) and promises in `in_browser_tools.md:21` "can detect & report some layout/formatting issue", yet **`data.warns` is never rendered anywhere in the DOM template!**
    - Does not special-case `param`, `flatParam`, `gmN` (treats `N` as bin-0 value, triggering column-length mismatch warnings!), `unif`, `dFD`, `constr`, or `discrete`.
    - Computes `data.counts.jmax + 1` (`view_datacard.html:719`), which renders `NaN` or `"*1"` when `jmax *` is used!
    - Expands `rateParam` globs only for exact matches or literal `"*"` (`rp[b] ?? rp["*"]`), failing on partial globs like `QCD_*`.
    - Loads `less@3` and `vue@2` from `cdn.jsdelivr.net` (breaks offline / air-gapped CERN nodes).

### 4.4 Phase 3 Source Verification Requests

The following edge cases involve deeper C++ runtime / RooFit interactions outside Module 02's documentation scope and should be verified in Phase 3:
1. **`CachingNLL.cc` & `CascadeMinimizer.cc` analytic BB lifecycle:** Verify how `CachingSimNLL::setAnalyticBarlowBeeston` interacts with Asimov/toy global-observable updates (`bb_.gobs` caching), channel masks (`RooSimultaneousOpt`), and `SimpleGaussianConstraint` `dynamic_cast<RooGaussian*>` (`CMSHistErrorPropagator.cc:242`).
2. **`CachingNLL.cc` zero-weight bins & `ADDNLL_ROOREALSUM_BASICINT` / `KEEPZEROS`:** Verify why disabling either define produces wrong likelihoods with `autoMCStats` (`combine_fit_baseline.md:210–211`) and how `CMSHistErrorPropagator::setData()` handles empty bins and weighted data.
3. **`FastVerticalInterpHistPdf2` vs. `CMSHistFunc` morphing parity & codegen:** Verify exact bin-level differences when bins hit `CropUnderflows(1e-9)` (renormalization in `FastVerticalInterpHistPdf2` vs. none in `CMSHistFunc` `QuadLinear`), and verify `VerticalInterpHistPdf` copy-constructor sentry rebuilding fixed in `main` (`960061b`, `8c96306`).
4. **`FitterAlgoBase::optimizeBounds` & `CascadeMinimizer` error levels:** Verify which exact Combine methods call `optimizeBounds()` (unbinding `lnN`/`shape`/BB-Gaussian while keeping `param`/`gmN`/`lnU`/`shapeU` bounded), and verify the `0.494473` vs. `0.5` error-level discrepancy with `MINIMIZER_no_analytic`.
5. **RooFit NLL backend (`--nllBackend`) + `CMSHistSum` / `CMSHistErrorPropagator`:** Verify whether analytic Barlow-Beeston and `CMSHistSumWrapper` work identically under the `combine` legacy NLL backend vs. RooFit's vectorized/codegen NLL backends in `v11.1.0` and `main`.
6. **Pre-fit uncertainty fit (`nuisances_prefit_res`, `main` commits `1b40285`, `6983f28`):** Verify how Combine's constraint-only fit computes pre-fit nuisance uncertainties for `lnU`/`shapeU`/`unif`/`gmN`/`BifurGauss` (`param`) and how `FitDiagnostics --saveShapes` treats `CMSHistErrorPropagator` pre-fit yields (~`2e-5` discrepancy noted in `combine_fit_baseline.md:430`).

---

## 5. User Mental Model & UX Friction

### 5.1 How CMS Physicists Are Taught to Think About This Workflow
Physicists follow a five-stage mental model shaped by CMS DAS / CAT tutorials:
1. **Tabular channel-by-process thinking:** A datacard is conceptualized as a 2D spreadsheet (columns = `(channel, process)` pairs, rows = yields and systematics), where **name identity = 100% correlation** and distinct names = 0% correlation.
2. **External histogram/workspace files as ground truth:** Templates live in ROOT files (or increasingly pandas DataFrames) with `rate -1` / `observation -1` so yields are never hand-transcribed.
3. **Composable combination:** Independent sub-analyses or signal/control regions are authored as separate cards and stitched together via `combineCards.py Name1=c1.txt Name2=c2.txt`, with `nuisance edit` appended at the bottom as non-destructive "patch scripts" to decorrelate, drop, or freeze nuisances across combinations.
4. **Two-step compile-then-run:** `text2workspace.py` compiles the ASCII card + ROOT histograms into a binary `RooWorkspace` (slow, often minutes for large analyses with `autoMCStats`), and `combine` runs statistical methods against the workspace.
5. **Pre-fit sanity & validation ritual:** Before running fits or unblinding, analysts run `ValidateDatacards.py`, `systematicsAnalyzer.py`, and `printWorkspaceNormalisations.py` — and now drop `.txt` cards and `.cov.json` matrices into the `part6` in-browser viewers — to verify correlations, detect same-sided or empty systematic shapes, and inspect large matrices without unblinding `observation`.

### 5.2 High-Signal UX Patterns Exposed by `part6` & Validation Tools
The existence and design of `view_datacard.html`, `view_cov_json.html`, `ValidateDatacards.py`, `systematicsAnalyzer.py`, and `printWorkspaceNormalisations.py` directly reveal physicists' biggest everyday struggles:
- **Blinding by default is sacred:** `view_datacard.html` explicitly hides `observation` behind `'blind'` until toggled on (`obs_show: false`).
- **Large-card readability crisis:** Real CMS combinations have hundreds of bins and thousands of nuisances (`ValidateDatacards.py` example in `validation.md:26–33` literally shows **8,371** `smallShapeEff` and **7,800** `uncertVarySameDirect` warnings in a single card!). Analysts desperately need sticky headers, multi-line include/exclude regex filtering, group toggles, magnitude color-coding, and `_`-token highlighting (`clabel` in `view_cov_json.html`) to parse nuisance naming conventions.
- **Opaque effective normalizations:** `printWorkspaceNormalisations.py` exists solely because physicists cannot tell from a datacard + physics model what the effective normalization formula of a process actually is (`rate` × `pdf_norm` × `rateParam` × `AsymPow` × `ProcessNormalization`).
- **Silent-failure paranoia:** Every check in `ValidateDatacards.py` corresponds to a notorious real-world CMS analysis mistake (forgetting `TH1::Sumw2()` before `autoMCStats`, 1-bin shapes needlessly using morphing, zero-background bins with signal, empty Up/Down histograms, same-direction variations creating double minima).

### 5.3 Severe Ergonomic Pain Points in Combine
1. **Four incompatible ways to float a background normalization:** `lnU`, `rateParam`, `<pdf>_norm` + `flatParam`, or a custom `PhysicsModel` — each with different bounds, workspace naming, `nuisance edit` compatibility, and pre-fit/Bayesian behavior.
2. **Fail-on-first-error parser with late runtime crashes:** `DatacardParser.py` aborts on the first syntax error; shape/histogram errors only appear later inside `ShapeTools.py`; `nuisance edit` or `rateParam` typos only explode halfway through a slow `text2workspace.py` run; `RooAddPdf` non-recursive errors or `autoMCStats` parameter collisions may only manifest inside `combine`.
3. **Boilerplate & hidden syntax cliffs:** `kmax`/`jmax` manual counting (everyone resorts to `*`), `shapes * * FAKE` / `-S` hacks to mix counting and shape channels, `text2workspace.py` vs. `combine` flag split, obscure `--X-rtd` magic strings, and undocumented directives (`gmM`, `trG`, `dFD`, `constr`, `nuisance edit flip`, `--reportBinErrOver`).
4. **Separate toolchain fragmentation:** `ValidateDatacards.py` lives in an entirely separate C++/Python repository (`CombineHarvester`), `systematicsAnalyzer.py` and `printWorkspaceNormalisations.py` live under `test/` (not installed on `PATH` cleanly in all setups), and `.cov.json` has no built-in producer flag in `combine` itself.

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Status definitions relative to `combine-fit` v0.3.2 ([combine_fit_baseline.md](file:///Users/derekgrove/.gemini/antigravity/brain/ab170280-7e30-4cbb-bc18-25847d0777c3/scratch/combine_study/cache/combine_fit_baseline.md)):
- **`Covered`** — Supported with matching math/semantics.
- **`Partial`** — Core functionality present, but specific variants, directives, or edge cases are missing.
- **`Missing`** — Not yet implemented in `combine-fit` v0.3.2.
- **`Intentionally Divergent`** — Deliberate design departure (e.g., rejecting silent Combine footguns or improving precision/diagnostics).

| Feature / Method / Construct | Combine v11.1.0 (+ `main`) Behavior | `combine-fit` v0.3.2 Status | Nuances & Notes |
|---|---|---|---|
| **Datacard core (`imax`/`jmax`/`kmax`, `bin`/`observation`, `process`/`rate`)** | Two-phase parser; `-1` auto-integral; signal `<= 0`, bkg `> 0`; rate `0` omitted; `bin` cannot start with digit. | **Covered** | `combine-fit` also catches systematics placed before `rate` (which Combine silently drops) and rejects `nan`/`inf` numbers (`Intentionally Divergent` safety improvement). |
| **Binned `TH1` shapes (`shapes` patterns, `$PROCESS`/`$CHANNEL`/`$SYSTEMATIC`/`$MASS`, `FAKE`)** | Loaded via ROOT (`TH1`) with `FileCache`, CWD-then-card-dir resolution; `FAKE` 1-bin counting-as-shape; `--keyword-value`. | **Partial** | `combine-fit` reads ROOT `TH1` natively via `hep-root` (no ROOT install!) with `FAKE` and `-m` `$MASS`; `--keyword-value` custom `$WORD` substitutions and pandas `DataFrameWrapper` are not documented as supported. |
| **Parametric / Unbinned shapes (`RooWorkspace`, `RooAbsPdf`, `RooDataSet`, `RooDataHist`, `TTree`, `pdf_norm`, `RooParametricShapeBinPdf`)** | Full RooFit PDF/dataset/workspace loading (`ws:obj`), `<pdf>_norm` auto-scaling, 1D/2D `RooDataHist`, `RooParametricHist`. | **Missing** | `combine-fit` parses `RooWorkspace` shape files only for rate extraction inside `validate` (`--official-json`), not for fitting (`combine_fit_baseline.md:159, 597, 606`). |
| **`lnN` (symmetric & asymmetric `down/up`)** | `SimpleGaussianConstraint` `[-7,7]` (`optimizeBounds`); exact `logKappaForX` P(5)/P(6) interpolation on `[-0.5, 0.5]`. | **Covered** | Exact `logKappaForX` match; `combine-fit combine` matches per-method `[-7,7]` vs. unbounded ranges (`combine_fit_baseline.md:277–282, 548–549`). |
| **`lnU` (symmetric & asymmetric)** | `RooUniform[-1, 1]`, no global obs, multiplicative log-normal scaling. | **Covered** | Bounded `[-1, 1]`; pre-fit toy draws sample uniformly over `[-1, 1]`. |
| **`gmN`** | `RooPoisson(N_In, theta, 1)`, $\theta_0 = N+1$, $10^{-12}$-tail bounds on $\theta$ and `N_In`, rate replaced by $\alpha\theta$. | **Covered** | Matches Combine's `gmN` parameter and global-observable ranges, integer `N` parsing, and gamma pre-fit draws (`combine_fit_baseline.md:283–289, 517, 570`). |
| **`gmM`, `trG`, `unif`, `dFD`, `dFD2`** | Undocumented legacy/specialized rate systematics (Gamma, truncated Gaussian, linear Uniform, double Fermi-Dirac). | **Missing** | Explicitly listed as not yet implemented (`combine_fit_baseline.md:597`). |
| **Template morphing (`shape`, `shapeN`, `shapeU`, `shape?`)** | Vertical P(6) morphing (`QuadLinear` / `LogQuadLinear`) + `AsymPow` normalization (`[-4,4]` for `shape`, `[-7,7]` for `shapeN`/`shape?`, `[-1,1]` for `shapeU`). | **Covered** | `shape`, `shapeN`, `shapeU`, `shape?` all supported (`combine_fit_baseline.md:277–284, 594`); `shape2`/`shape2a`/`shapeN2`/`shape*` legacy aliases and 2D/horizontal morphing are not covered. |
| **`param` (symmetric & asymmetric `-σL/+σR`)** | `SimpleGaussianConstraint` or `RooBifurGauss`, default `±4σ` or `[lo,hi]`, bounds kept in all methods. | **Partial** | Supported (including `param` on `r` if starting at `0`), except asymmetric `param` uses a symmetric constraint for toy observables (`combine_fit_baseline.md:466, 531–533`). |
| **`flatParam`** | Marks workspace param unconstrained (`flatParam` attr); optional `--X-assign-flatParam-prior`. | **Partial** | Parsed and supported for card parameters (`combine_fit_baseline.md:509`); `--X-assign-flatParam-prior` / workspace-only PDF parameters are not applicable without RooWorkspace fitting. |
| **`rateParam` (numeric, formula, RooWorkspace, globs)** | Type 0 (numeric + optional range), Type 1 (formula + args), Type 2 (`file.root:ws`), `*` globs via `fnmatch`. | **Partial** | Numeric (with optional range), formula + args, and `*` globs are `Covered`; Type 2 `RooWorkspace`-backed `rateParam` is `Missing`. Also `Intentionally Divergent` in rejecting duplicate `(bin,proc)` multiplications and `rateParam` named `r` (`combine_fit_baseline.md:538–546`). |
| **`extArg` (numeric, `[const]`, RooWorkspace)** | Numeric with optional `[min,max]` or `[const]`, or external `file:ws[:RecycleConflictNodes]`. | **Partial** | Numeric, `[min,max]`, and `[const]` are `Covered`; external workspace import is `Missing`. `Intentionally Divergent` in rejecting malformed single-number brackets `[5]` and `extArg` named `r`. |
| **`constr` & `discrete` (`RooMultiPdf`)** | Regularization Gaussian on `RooFormulaVar`; discrete profiling over `RooCategory` indices. | **Missing** | Explicitly listed as not yet implemented (`combine_fit_baseline.md:597`). |
| **`group` (`=` and `+=`, auto `group_autoMCStats`)** | Named nuisance groups in datacard + automatic `autoMCStats` group; used with `--freezeNuisanceGroups`. | **Partial** | `group` (`=` / `+=`) is parsed (`combine_fit_baseline.md:509`), while CLI `--freezeParameters` does not yet support regex `rgx{...}`, `allConstrainedNuisances`, or `autoMCStats` parameter names (`combine_fit_baseline.md:337–338`). |
| **`nuisance edit` (`add`, `drop`, `rename`, `changepdf`, `merge`, `split`, `freeze`, `flip`)** | In-card post-parse mutations with regex matching and options (`ifexists`, `overwrite`, `addq`, `p2n`, `n2p`). | **Missing** | Explicitly listed as not yet implemented (`combine_fit_baseline.md:597`). |
| **`autoMCStats` (BB-lite + per-process Poisson/Gaussian + analytic minimization)** | `CMSHistErrorPropagator` / `CMSHistSum` (`--use-histsum`); threshold switching; 7σ Garwood Poisson + Gaussian; analytic quadratic BB (`MINIMIZER_no_analytic`); error-shift redistribution; `hist-mode=1,2`. | **Covered** (core) / **Partial** (`hist-mode=2`, `CMSHistSum`) | Merged BB-lite with closed-form analytic profiling, per-process Poisson & Gaussian below threshold, dynamic error propagation, wrapper-style per-process shift redistribution, `MINIMIZER_no_analytic`, and second-minimum detection (`--deepest` warning!) are all implemented (`combine_fit_baseline.md:214–225, 471–473, 549–550, 572–577, 595`). `combine-fit` also improves on Combine by warning on the dynamic-error second minimum and avoiding Combine's `2e-5` pre-fit yield drift. |
| **Channel masking (`--channel-masks`, `mask_<bin>`)** | Workspace flag creating `mask_<bin>[0]` variables in `RooSimultaneousOpt` (and RooFit NLL backends in `main`). | **Missing** | Not implemented in `combine-fit` v0.3.2. |
| **Datacard combination (`combineCards.py`)** | Standalone script merging cards with channel prefixing, `-S` `FAKE`, `shape?` promotion, pruning, `--keyword-value`. | **Missing** | `combine-fit` operates on single/already-combined datacards (multi-card CLI commands like `limits cards/*.txt` run each mass-point card independently rather than merging channels). |
| **Datacard validation (`ValidateDatacards.py` / `ValidationTools.cc`)** | 11 checks (8 documented in `validation.md` + 3 in `ValidationTools.cc`), `validation.json` output, `printLevel 0–3`. | **Covered** (+ superset) | `combine-fit validate --official-json` reproduces all 11 official CombineHarvester checks and exact `validation.json` format, **plus** Layer 2 (all-at-once syntax/file/histogram checks with line/column diagnostics) and Layer 3 (`lint` numerical pathology checks: same-sided `lnN`, extreme factors, `e > y`, empty-bin pinning) (`combine_fit_baseline.md:591–617`). |
| **Datacard & covariance inspection (`systematicsAnalyzer.py`, `printWorkspaceNormalisations.py`, `view_datacard.html`, `view_cov_json.html`)** | Separate Python scripts + static Vue 2 HTML viewers (`.txt` and `.cov.json`). | **Partial** (`Intentionally Divergent`) | `combine-fit summary`, `lint`, `diagnostics` (`diagnostics.json` + CSV + plots) provide fast native terminal/JSON/PDF summaries without ROOT or browser CDN dependencies, though no interactive HTML datacard table or `.cov.json` exporter/viewer exists. |
| **Physics Models (`-P`, `--PO`)** | Pluggable Python `PhysicsModelBase` subclasses (multi-signal, Higgs couplings, STXS/SMEFT, interference). | **Missing** | Fixed single signal strength `r` (`combine_fit_baseline.md:159`). |
| **Numerical tolerances, bounds & failure-mode handling** | Minuit default tol `0.1`; `CropUnderflows(1e-9)` on empty/padded bins; silent acceptance of many degenerate inputs (`r` outside range, duplicate `rateParam`, etc.). | **Intentionally Divergent** | `combine-fit` converges to full precision (`1e-6`), stops cleanly with actionable diagnostics on Combine's silent-corruption edge cases, and offers explicit `combine-fit combine` mode when exact method-specific bound parity is needed (`combine_fit_baseline.md:360–470`). |
