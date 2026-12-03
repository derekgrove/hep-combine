# CMS Combine v11.1.0 Deep-Dive Study — Worker 2B
## Tutorials: Statistical Routines, RooFit Basics & 2026 AI Assistant

- **Study Target:** CMS Combine `v11.1.0` (released 2026-09-28; targets `CMSSW_16_0_0` / `ROOT 6.36.07`) plus `v11.1.0 → main` delta (through 2026-11-11).
- **Baseline Comparison:** `combine-fit` `v0.3.2` (pure-Rust / Python-reference datacard likelihood & inference engine, zero ROOT dependency).
- **Primary Assigned Sources:**
  1. `docs/tutorial_stat_routines/stat_routines.md` (+ companion inputs in `data/tutorials/statistical_routines_tutorial/` and `test/plotTestStatCLs.py`)
  2. `docs/part5/roofit.md` (cleaned mirror: `roofit_clean.md`)
  3. `docs/part5/roofit.md` vs. `docs/part5/roofit_basics.md` (`roofit_vs_basics.diff`)
  4. `docs/tutorial_ai_agent/ai_agent_tutorial.md` (+ rendered diagrams `architecture.png`, `combagent_banner.png`)
- **Delta & Historical Context Sources:** `v11_to_main_docs.diff`, `main_recent_commits.txt`, `releases_v8_to_v11.md`, `combine_fit_baseline.md`.

---

## 1. Scope & Source Coverage Table

### 1.1 Assigned & Companion Sources Covered Verbatim

| Source File | Lines / Media | Coverage Confirmation |
|---|---|---|
| `combine_v11_1_0/docs/tutorial_stat_routines/stat_routines.md` | 428 lines + 6 PNGs | Read 100% verbatim (lines 1–428) plus all 6 embedded plots inspected (`llhood_scan.png`, `llhood_scan_for_significance.png`, `llhood_scan_obs12.png`, `limit_test_stat_distributions.png`, `limit_test_stat_distributions_few_events.png`, `r_scan.png`). |
| `cleaned/roofit_clean.md` | 1,243 lines | Read 100% verbatim (lines 1–800, 801–1243); covers C++ and PyROOT tabs, all embedded outputs, unbinned $H\to\gamma\gamma$ fit, workspace import/snapshots, and hand-built counting likelihoods. |
| `cleaned/roofit_vs_basics.diff` | 1,842 lines | Read 100% verbatim (lines 1–800, 801–1600, 1601–1842); full diff audit of `roofit.md` vs. orphan `roofit_basics.md` completed (see §1.3). |
| `combine_v11_1_0/docs/tutorial_ai_agent/ai_agent_tutorial.md` | 217 lines + 2 PNGs | Read 100% verbatim (lines 1–217) plus `architecture.png` and `combagent_banner.png` inspected visually. |
| `combine_v11_1_0/data/tutorials/statistical_routines_tutorial/*` | 4 cards + 2 scripts | Read 100% verbatim: `datacard.txt` (17L), `datacard_obs12.txt` (17L), `datacard_underfluctuation.txt` (17L), `datacard_lowbackground.txt` (17L), `get_quantile.py` (38L), `plot_scan_with_quantile_solution.py` (228L). |
| `combine_v11_1_0/test/plotTestStatCLs.py` | 195 lines (header/CLI) | Inspected CLI options and ROOT macro dependencies (`hypoTestResultTree.cxx`, `qmuPlot.cxx`) referenced by `stat_routines.md`. |
| `v11_to_main_docs.diff` & `main_recent_commits.txt` | 245L + 130L | Read 100% verbatim to verify all `v11.1.0 → main` changes affecting statistical routines, `HybridNew` accuracy, RooFit backends, and AI assistant docs. |
| `releases_v8_to_v11.md` & `combine_fit_baseline.md` | 180L (v10.3.2–v11.1.0) + 617L | Read baseline 100% verbatim (both byte chunks) and release log from `v10.3.2` through `v11.1.0`. |

### 1.2 Curriculum Coverage Audit of `stat_routines.md`

`stat_routines.md` (titled *"Understanding Statistical Routines in Combine"*, linked in `mkdocs.yml` as *"Statistical Tests Basics"*) is a focused, single-bin counting-experiment pedagogy. It **explicitly teaches**:
1. Point estimation via `MultiDimFit` (default best fit).
2. Asymptotic 68% intervals via `MultiDimFit --algo singles` (Minos), `FitDiagnostics` (Hesse + `RooFitResult` inspection), and explicit 1D scans (`MultiDimFit --algo grid` + `plot1DScan.py`).
3. First-principles Neyman Construction confidence intervals via frequentist toys (`GenerateOnly` + `MultiDimFit --algo fixed --toysFrequentist`, plus single-step execution, empirical quantile extraction via `get_quantile.py`, and full scan-vs-quantile crossing via `plot_scan_with_quantile_solution.py`).
4. Discovery significance via `Significance` (asymptotic $q_0$), visual cross-check via 1D scan at $r=0$, manual toys via `MultiDimFit --algo fixed`, and automated toys via `HybridNew --LHCmode LHC-significance`.
5. Pedagogical limit-setting progression: naive two-sided 95% intervals $\to$ unconstrained `Profile`/`Pmu` (negative limits) $\to$ LHC $\tilde{q}_\mu$ with `Pmu` (spurious exclusion paradox) $\to$ $\mathrm{CL}_s$ (`--rule CLs` / `--LHCmode LHC-limits`) $\to$ `AsymptoticLimits` $\to$ `HybridNew` single-point debugging (`--singlePoint`, `--saveHybridResult`, `plotTestStatCLs.py`, `--plot`), including low-statistics discrete-count multimodal $q_r$ distributions.

**Crucial Omissions (Explicitly NOT covered in `stat_routines.md`):**
- **Goodness-of-Fit (`-M GoodnessOfFit`)** is completely absent (deferred to Part 3 `commonstatsmethods.md` and the long exercise).
- **Nuisance Impacts (`combineTool.py -M Impacts`, `plotImpacts.py`)** and pulls (`diffNuisances.py`) are completely absent.
- **Blinding (`--run blind`, `--noFitAsimov`) and Asimov dataset workflows (`-t -1`, `--expectSignal`, pre-fit vs. post-fit / a-priori vs. a-posteriori Asimov pitfalls)** are completely absent (`-t -1` never appears anywhere in `stat_routines.md`; `AsymptoticLimits` expected bands are mentioned in two high-level sentences with no explanation of Asimov generation or blinding).

### 1.3 Verification Audit: `roofit.md` vs. `roofit_basics.md` (`roofit_vs_basics.diff`)

In `combine_v11_1_0/mkdocs.yml` (line 29), **only `part5/roofit.md`** is linked (`"RooFit Basics": part5/roofit.md`). `docs/part5/roofit_basics.md` is an **unlinked, redundant orphan file** generated directly via `jupyter nbconvert --to markdown` from a PyROOT-only Jupyter notebook (evidenced by `roofit_basics_files/roofit_basics_80_1.png`, raw indented stdout cells, `<cppyy.gbl.*>` object reprs, and hardcoded `https://raw.githubusercontent.com/...` image links).

**Does `roofit_basics.md` contain any unique instructional content beyond `roofit.md`?**
- **No unique sections, concepts, code exercises, or mathematical explanations exist.** Every paragraph and exercise in `roofit_basics.md` is the PyROOT-only subset of `roofit.md` (which adds `=== "C++"` / `=== "PyROOT"` MkDocs tabs and collapsible `<details>` blocks).
- **However, `roofit_basics.md` was executed under a substantially newer ROOT 6.3x build**, so its captured runtime output exposes **six concrete modern-ROOT diagnostic differences** missing from `roofit.md`:
  1. **`RooGaussian` safe-range warning** (`diff` lines 298, 1054): modern ROOT warns `[#0] WARNING:InputArguments -- The parameter 'resolution' with range [0, 20] of the RooGaussian 'gauss' exceeds the safe range of (0, inf). Advise to limit its range.` (silent in `roofit.md`).
  2. **New RooFit NLL evaluation backend (`RooEvaluatorWrapper`)** (`diff` lines 794–796, 955): `expo.createNLL(hgg_data)` no longer produces a plain `RooNLLVar`; it logs `using generic CPU library compiled with no vectorizations` and returns `RooAbsReal::RooEvaluatorWrapper[ topNode=nll_exp_over_exp_Int[CMS_hgg_mass]_dataset paramSet=(alpha) ] = 3589.52`.
  3. **Genuine `Minuit2Minimizer` output vs. legacy `TMinuit` output** (`diff` lines 878–901, 1216–1255, 1397–1488): `roofit.md` actually displays legacy Fortran-style Minuit1 logs (`SET PRINT`, `SET NOGRAD`, `EXTERNAL ERROR MATRIX. NDIM=25`) despite calling `Minuit2`, whereas `roofit_basics.md` shows actual `Minuit2Minimizer` (`MnSeedGenerator`, `VariableMetricBuilder`, `Minuit2Minimizer::Hesse`) logs—and includes the fixed-$M_H$ extended fit output (`norm_b = 967.647 ± 32.5523`, `norm_s = 32.2534 ± 11.636`, `FVAL = -2327.53`) omitted in `roofit.md`.
  4. **Manual-NLL `defaultErrorLevel` warning & fit output** (`diff` lines 1722–1745, 1837): running `RooMinimizer` on `w.factory('expr::NLL("-log(@0)",poisN)')` emits `[#1] INFO:Minimization -- RooFormulaVar::defaultErrorLevel(NLL) WARNING: Formula contains neither RooNLLVar nor RooChi2Var server, using default level of 1.0`, proving empirically why `minim.setErrorLevel(0.5)` is mandatory, and prints the counting fit result (`mu = 1.39338 +/- 0.755817`, `FVAL = 2.278667`) absent from `roofit.md`.
  5. **Botched typo "fix" in extended likelihood formula** (`diff` line 1157): `roofit.md` wrote `\dfrac{ N_s+N_b^n e^{N_s+N_b} }{n!}`; `roofit_basics.md` "fixed" it to `\dfrac{ (N_s+N_b^n) e^{N_s+N_b} }{n!}`—still placing `^n` inside the parentheses and still omitting the minus sign in $e^{-(N_s+N_b)}$.
  6. **Modern `RooFormula` introspection & null `fitTo` return** (`diff` lines 193–196, 1393): `func.Print("v")` adds `Interpretation: '[resolution]/[m]'` and `In use : (resolution,m)`; calling `model.fitTo(...)` without `Save()` explicitly returns `<cppyy.gbl.RooFitResult object at 0x0>` (null pointer).

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 Tutorial Statistical Models

#### A. Single-Bin Counting Model (`stat_routines.md`)
All four datacards in `data/tutorials/statistical_routines_tutorial/` define a 1-channel, 2-process (`ggH` signal, `WW` background), 3-nuisance (`lumi`, `xs_ggH`, `xs_WW`) counting experiment with `shapes * * FAKE`. With signal strength $r$ (or $\mu$) and standard-normal nuisance parameters $\vec{\theta} = (\theta_{\text{lumi}}, \theta_{\text{ggH}}, \theta_{\text{WW}})$ constrained by external global observables $\vec{\tilde{\theta}} = (\tilde{\theta}_1, \tilde{\theta}_2, \tilde{\theta}_3)$ (nominal $\vec{\tilde{\theta}} = \vec{0}$), the expected yield and full frequentist likelihood are:

$$\lambda(r, \vec{\theta}) = r \cdot s \cdot (1.01)^{\theta_{\text{lumi}}} (1.10)^{\theta_{\text{ggH}}} + b \cdot (1.01)^{\theta_{\text{lumi}}} (1.16)^{\theta_{\text{WW}}}$$

$$\mathcal{L}(r, \vec{\theta} \mid n_{\text{obs}}, \vec{\tilde{\theta}}) = \frac{\lambda(r,\vec{\theta})^{n_{\text{obs}}} e^{-\lambda(r,\vec{\theta})}}{n_{\text{obs}}!} \prod_{j=1}^{3} \frac{1}{\sqrt{2\pi}} \exp\!\left(-\frac{(\tilde{\theta}_j - \theta_j)^2}{2}\right)$$

| Datacard | $n_{\text{obs}}$ | $s$ (`ggH`) | $b$ (`WW`) | Exact Unconstrained MLE $\hat{r} = \frac{n_{\text{obs}}-b}{s}$ | Pedagogical Purpose |
|---|---:|---:|---:|---:|---|
| `datacard.txt` | 6 | 2.3 | 5.4 | $+0.260870$ | Core intervals, scans, toys, significance, `CLs` |
| `datacard_obs12.txt` | 12 | 2.3 | 5.4 | $+2.869565$ | Shows 2-sided 95% interval rejecting $r=0$ ($\sim 2\sigma$ excess) |
| `datacard_underfluctuation.txt` | 13 | 2.3 | 23.4 | $-4.521739$ | $\sim 2\sigma$ background deficit; negative `Profile` limit & spurious `Pmu` exclusion |
| `datacard_lowbackground.txt` | 0 | 2.3 | 1.0 | $-0.434783$ | Low-background benchmark; resolves `Pmu` paradox with `CLs`; discrete-count $q_r$ peaks |

Because there is only 1 bin and 3 Gaussian-constrained nuisances, whenever $n_{\text{obs}} \ge 0$ and $r$ is allowed to achieve $\lambda(r,\vec{0}) = n_{\text{obs}}$, the exact global MLE **always** satisfies $\hat{\theta}_1 = \hat{\theta}_2 = \hat{\theta}_3 = 0$ identically (any $\theta_j \ne 0$ strictly increases $-\ln\mathcal{L}$ via $\frac{1}{2}\theta_j^2$).

#### B. Unbinned Extended $H \to \gamma\gamma$ Model (`roofit_clean.md`)
On observable $m \equiv \text{CMS\_hgg\_mass} \in [110, 150]\text{ GeV}$ ($n \approx 1000$ unbinned events in `tutorial.root`):
- **Background PDF (`RooExponential`)**: Implemented in RooFit as
  $$f_b(m \mid \alpha) = \frac{e^{+\alpha m}}{\int_{110}^{150} e^{+\alpha m'}\,dm'}, \quad \alpha \in [-0.2, 0.01]$$
  *(Note: `roofit_clean.md` line 487 mistakenly writes $e^{-\alpha m}$; the fit finds $\hat{\alpha} = -0.040826 \pm 0.002920$, confirming RooFit's positive-sign convention $e^{+\alpha m}$.)*
- **Signal PDF (`RooGaussian`)**: $f_s(m \mid M_H, \sigma) = \frac{1}{N_G}\exp\!\left(-\frac{(m-M_H)^2}{2\sigma^2}\right)$, normalized over $m \in [110, 150]$, with $\sigma = 1.0\text{ GeV}$ fixed and $M_H \in [120, 130]\text{ GeV}$ (fixed at 125, then floated to $\hat{M}_H = 124.628 \pm 0.398\text{ GeV}$).
- **Extended S+B Likelihood (`RooAddPdf` with absolute yields $N_s, N_b$ + `RooFit::Extended()`)**:
  The mathematically correct extended likelihood (correcting two LaTeX errors in `roofit_clean.md` line 801) is:
  $$\mathcal{L}_{s+b}(N_s, N_b, \alpha, M_H) = \frac{(N_s + N_b)^n\, e^{-(N_s + N_b)}}{n!} \prod_{i=1}^{n} \left[ c\, f_s(m_i \mid M_H, \sigma) + (1 - c)\, f_b(m_i \mid \alpha) \right], \quad c = \frac{N_s}{N_s + N_b}$$
  RooFit's negative log-likelihood drops the constant $\ln(n!)$ term, evaluating:
  $$-\ln\mathcal{L}_{\text{ext}} = (N_s + N_b) - n\ln(N_s + N_b) - \sum_{i=1}^{n} \ln\!\left[ c\, f_s(m_i) + (1-c)\, f_b(m_i) \right]$$
  For $n = 1000$, $(N_s+N_b) - n\ln(N_s+N_b) \approx 1000 - 6907.76 = -5907.76$, explaining why the minimized FCN shifts from $+3584.68$ (non-extended background-only) to $-2327.53$ (extended fixed-$M_H$) and $-2327.96$ (extended floating-$M_H$).

#### C. Hand-Built Counting Likelihood via `RooWorkspace::factory` (`roofit_clean.md`)
Three incremental single-bin counting models at $N = 15$, $\mu \in [0, 4]$:
- **Model A (stat-only):** $n(\mu) = 5\mu + 8.1$, $\mathcal{L} = \text{Poisson}(15 \mid n(\mu))$, exact MLE $\hat{\mu} = (15 - 8.1)/5 = 1.38000$.
- **Model B (+ luminosity):** $n(\mu,\theta_{\text{lumi}}) = (5\mu + 8.1)\cdot 1.025^{\theta_{\text{lumi}}}$, $\theta_{\text{lumi}} \in [-4, 4]$, $\mathcal{L} = \text{Poisson}(15 \mid n)\cdot \mathcal{N}(\theta_{\text{lumi}} \mid 0, 1)$.
- **Model C (exercise: `s=5`, `ztt=3.7`, `tt=4.4`):** Intended $n = 5\mu\,(1.025)^{\theta_{\text{lumi}}}(1.05)^{\theta_{\text{sigth}}} + 3.7\,(1.025)^{\theta_{\text{lumi}}}(1.04)^{\theta_{\text{zttxs}}} + 4.4\,(1.025)^{\theta_{\text{lumi}}}(1.06)^{\theta_{\text{ttxs}}}$ times four unit Gaussians (prose states 4% for `zttxs`, but sample code line 1191 writes `pow(1.05, zttxs)`).
- **Critical Semantic Deficit vs. Combine:** `Gaussian::lumiconstr(lumi, 0, 1)` hardcodes mean `0` as a literal constant instead of an explicit global observable $\tilde{\theta}_{\text{lumi}}$. While mathematically identical for fitting observed data, this construction **cannot** support frequentist toys or post-fit Asimov datasets where $\tilde{\theta}_j$ must be shifted or randomized.

---

### 2.2 Likelihood Ratio, Confidence Intervals & Asymptotic vs. Toy Semantics

#### Profile Likelihood Ratio Test Statistic ($t_\mu$)
For a POI $\mu$ (in Combine, `r`) and nuisance vector $\vec{\theta}$:

$$\Lambda(\mu) = \frac{\mathcal{L}(\mu, \hat{\hat{\vec{\theta}}}_\mu)}{\mathcal{L}(\hat{\mu}, \hat{\vec{\theta}})}, \qquad t_\mu \equiv -2 \ln \Lambda(\mu) = 2\Big[\text{NLL}(\mu, \hat{\hat{\vec{\theta}}}_\mu) - \text{NLL}(\hat{\mu}, \hat{\vec{\theta}})\Big] = 2\,\Delta\text{NLL}(\mu)$$

where $(\hat{\mu}, \hat{\vec{\theta}})$ is the unconditional MLE and $\hat{\hat{\vec{\theta}}}_\mu$ is the conditional (profiled) MLE at fixed $\mu$.

#### Three Asymptotic Interval Estimators (Assuming Wilks' Theorem: $t_\mu \sim \chi^2_1$)
1. **Hesse (`FitDiagnostics` `fit_s->Print()`, `RooFit` default):** Inverts the second-derivative Hessian matrix $H_{ab} = \frac{\partial^2 (-\ln\mathcal{L})}{\partial \alpha_a \partial \alpha_b}\big|_{\hat{\alpha}}$ at the minimum, yielding symmetric Gaussian-approximation errors $\sigma_r = \sqrt{(H^{-1})_{rr}}$ (assumes exact parabolic NLL). On `datacard.txt`: $\hat{r} = 0.26039 \pm 1.12$.
2. **Minos (`MultiDimFit --algo singles`):** Explicitly finds the left/right crossings where $2\Delta\text{NLL}(r) = 1$ (equivalently $\Delta\text{NLL} = 0.5$ in Minuit's `SET ERR 0.5`) while profiling all nuisances. Captures non-parabolic asymmetry: on `datacard.txt`, $\hat{r} = +0.260\;_{-1.004}^{+1.265}$.
3. **Explicit Grid Scan (`MultiDimFit --algo grid` + `plot1DScan.py`):** Evaluates $2\Delta\text{NLL}(r_k)$ on $N$ discrete points and interpolates crossings at $2\Delta\text{NLL} = 1$ ($1\sigma$) and $4$ ($2\sigma$). On `datacard.txt`: $r = 0.262\;_{-1.006}^{+1.264}$ (`llhood_scan.png`).

#### The $1\sigma$ (`0.6827`) vs. Literal `68%` (`0.6800`) Threshold Discrepancy
A pervasive Combine/HEP inconsistency surfaces directly across these tutorials:
- **Exact $1\sigma$ (Gaussian $1\sigma$):** $\text{CL} = 1 - 2\Phi(-1) \approx 0.6826895 \implies F^{-1}_{\chi^2_1}(0.6826895) = 1.000000$ ($\Delta\text{NLL} = 0.500000$). Used by Minuit/Hesse/Minos (`SET ERR 0.5`), `plot1DScan.py`, `stat_routines.md` line 103, and `get_quantile.py` line 13 (`2 * st.norm().cdf(-1)`).
- **Literal 68%:** $\text{CL} = 0.6800 \implies F^{-1}_{\chi^2_1}(0.68) = 0.988946$ ($\Delta\text{NLL} = 0.494473$). Used by Combine's `--robustFit 1` crossing finder (`0.494473`, documented in `combine_fit_baseline.md` line 258) and crudely rounded to `ax.axhline(0.98)` in `roofit_clean.md` line 1233 (alongside `3.84` = $F^{-1}_{\chi^2_1}(0.95)$).

#### First-Principles Neyman Construction (Toys Beyond Wilks' Theorem)
When Wilks' regularity conditions fail (low counts, physical boundaries, quadratic POI dependence such as EFT models), the critical threshold $t'(\mu)$ is computed empirically at each hypothesis $\mu$ from pseudo-experiments:

$$\int_{t'(\mu)}^{\infty} p(t_\mu \mid \mu, \hat{\hat{\vec{\theta}}}_\mu^{\text{obs}})\,dt_\mu = 1 - \text{CL}$$

Under `--toysFrequentist` (the LHC frequentist construction):
1. First fit the observed data with POI fixed to $\mu$ to obtain conditional nuisance MLEs $\hat{\hat{\vec{\theta}}}_\mu^{\text{obs}}$.
2. For each toy $k$: generate Poisson counts from $\lambda(\mu, \hat{\hat{\vec{\theta}}}_\mu^{\text{obs}})$ **and** randomize each constrained global observable $\tilde{\theta}_{j}^{(k)} \sim \mathcal{N}(\hat{\hat{\theta}}_{\mu,j}^{\text{obs}}, 1)$ (auxiliary measurement fluctuations).
3. Compute $t_\mu^{(k)} = 2\,\Delta\text{NLL}^{(k)}$ by performing both an unconstrained fit ($\hat{\mu}^{(k)}$) and a fixed-$\mu$ fit on toy $k$.
4. The confidence interval consists of all $\mu$ where $t_\mu^{\text{obs}} \le t'(\mu) = \text{Quantile}_{1-\alpha}(\{t_\mu^{(k)}\})$, found by intersecting the observed $2\Delta\text{NLL}(\mu)$ curve with the interpolated toy-quantile curve $t'(\mu)$ (`plot_scan_with_quantile_solution.py`).

**Boundary Failure Mode for $r < -1$ on `datacard.txt` (`stat_routines.md` line 205):**
Because $\lambda(r, \vec{0}) = 2.3 r + 5.4$:
- At $r = -1$, $\lambda = 3.1$ ($P(N=0) = 4.5\%$); at $r = -2$, $\lambda = 0.8$ ($P(N=0) = 45\%$); at $r \le -5.4/2.3 \approx -2.3478$, expected yield becomes **non-positive ($\lambda \le 0$)**.
- Even for $-2.35 < r < -1$, Poisson zero-count discreteness plus nuisance shifts (`xs_WW` down, `xs_ggH` up) drive $\lambda \to 0$, breaking Wilks' $\chi^2_1$ asymptotics and invalidating toy generation once $\lambda \le 0$.

---

### 2.3 Discovery Significance ($q_0$)

To test compatibility with the background-only null hypothesis $\mu = 0$ while rejecting **only** excesses ($\hat{\mu} > 0$, never deficits):

$$q_0 = \begin{cases} -2 \ln \dfrac{\mathcal{L}(0, \hat{\hat{\vec{\theta}}}_0)}{\mathcal{L}(\hat{\mu}, \hat{\vec{\theta}})} & \text{if } \hat{\mu} \ge 0 \\[10pt] 0 & \text{if } \hat{\mu} < 0 \end{cases}$$

- **Asymptotic approximation (`-M Significance`, Cowan–Cranmer–Gross–Vitells [CCGV, EPJC 71 (2011) 1554]):** Under $\mu=0$, $p(q_0) = \frac{1}{2}\delta(q_0) + \frac{1}{2}f_{\chi^2_1}(q_0)$, yielding the one-sided p-value $p_0 = 1 - \Phi(\sqrt{q_0})$ and exact asymptotic significance:
  $$Z_0 = \Phi^{-1}(1 - p_0) = \sqrt{q_0}$$
  On `datacard.txt`: $Z_0^{\text{asymp}} \approx 0.24$, matching the 1D scan crossing at $r = 0$ where $2\Delta\text{NLL}(0) \approx 0.24^2 \approx 0.058$ (`llhood_scan_for_significance.png`).
- **Toy-based significance (`-M HybridNew --LHCmode LHC-significance` or `MultiDimFit --algo fixed` + `get_quantile.py --q0`):** Evaluates $p_0 = P(q_0 \ge q_0^{\text{obs}} \mid \mu=0, \hat{\hat{\vec{\theta}}}_0^{\text{obs}})$ from frequentist toys and converts $Z_0 = \Phi^{-1}(1 - p_0)$. On `datacard.txt` (low counts, $n=6$), asymptotics slightly underestimate $Z_0$: `HybridNew` yields $p_0 = 0.3798 \pm 0.0049$ and $Z_0 = 0.3060\;_{-0.0127}^{+0.0128}$.

---

### 2.4 Upper Limits: From $t_\mu$ to $\tilde{q}_\mu$ and $\mathrm{CL}_s$

`stat_routines.md` walks through four progressively refined limit-setting definitions to motivate LHC standard practice:

1. **Two-sided $t_\mu$ at 95% CL (not recommended):** Excludes any $\mu$ with $t_\mu > 3.84$. On `datacard_obs12.txt` ($n=12, b=5.4, \hat{r}=2.87$), this excludes $r > 6.7$ **and** $r < 0.3$, falsely rejecting the background-only hypothesis $r=0$ at 95% CL ($\sim 2\sigma$) far short of the $5\sigma$ discovery threshold.
2. **One-sided unconstrained profile test statistic (`--testStat=Profile --rule Pmu`):** Sets the test statistic to 0 for $\mu < \hat{\mu}$, yielding only an upper limit, **but** allows $\hat{\mu} < 0$. On `datacard_underfluctuation.txt` ($n=13, b=23.4, \hat{r}=-4.52$), this produces a **unphysical negative upper limit**.
3. **LHC modified test statistic $\tilde{q}_\mu$ with $p_\mu$ rule (`--testStat=LHC --rule Pmu`):** Enforces physical signal $\mu \ge 0$ by capping the denominator at $\mu = 0$ whenever $\hat{\mu} < 0$:
   $$\tilde{q}_\mu = \begin{cases} -2 \ln \dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\theta}}}_\mu)}{\mathcal{L}(0, \hat{\hat{\vec{\theta}}}_0)} & \text{if } \hat{\mu} < 0 \\[10pt] -2 \ln \dfrac{\mathcal{L}(\mu, \hat{\hat{\vec{\theta}}}_\mu)}{\mathcal{L}(\hat{\mu}, \hat{\vec{\theta}})} & \text{if } 0 \le \hat{\mu} \le \mu \\[6pt] 0 & \text{if } \hat{\mu} > \mu \end{cases}$$
   Guarantees positive limits, **but** under `--rule Pmu` (excluding when $p_\mu = P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid \mu) < \alpha = 0.05$) suffers the **spurious exclusion paradox**:
   - `datacard_underfluctuation.txt` ($b=23.4, n=13$): $r < 0.0736 \pm 0.0902$ @ 95% CL (tighter than experimental sensitivity due to downward background fluctuation!).
   - `datacard_lowbackground.txt` ($b=1.0, n=0$): $r < 0.5090 \pm 0.0189$ @ 95% CL (7× weaker limit despite a 23× cleaner background!).
4. **LHC $\mathrm{CL}_s$ Criterion (`--testStat=LHC --rule CLs`, shorthand `--LHCmode LHC-limits`):**
   $$\mathrm{CL}_s(\mu) \equiv \frac{p_\mu}{1 - p_b} = \frac{P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid S+B(\mu))}{P(\tilde{q}_\mu \ge \tilde{q}_\mu^{\text{obs}} \mid B(\mu=0))}$$
   Excludes $\mu$ when $\mathrm{CL}_s(\mu) < \alpha$ ($\alpha = 0.05$ for 95% CL). Dividing by $1 - p_b$ penalizes downward background fluctuations where data are unlikely under *both* $S+B$ and $B$-only:
   - `datacard_lowbackground.txt`: $r < 1.2$ @ 95% CL.
   - `datacard_underfluctuation.txt`: $r < 2.7$ @ 95% CL (restoring monotonic ordering with experimental sensitivity).

#### Asymptotic Limits vs. Toy-Based `HybridNew` & Low-Statistics Breakdown
- **`AsymptoticLimits`** uses closed-form CCGV asymptotic distributions of $\tilde{q}_\mu$ (with Asimov variance $\sigma_A^2 = \mu^2 / \tilde{q}_{\mu,A}$) to compute the observed limit plus the 5 expected quantiles (`2.5%`, `16.0%`, `50.0%`, `84.0%`, `97.5%`) in milliseconds.
- **`HybridNew`** generates ensembles of frequentist toys under both $S+B(\mu)$ and $B$-only hypotheses at candidate $\mu$ values, estimates $\mathrm{CL}_s(\mu) \pm \delta\mathrm{CL}_s(\mu)$ (binomial/ratio MC uncertainty scaling as $1/\sqrt{N_{\text{toys}}}$), fits an interpolation curve across candidate points near $\mathrm{CL}_s = 0.05$ (`r_scan.png`), and iteratively refines until stopping tolerances (`--rAbsAcc`, `--rRelAcc`, `--clsAcc`) are met.
- **Discrete-Count Multimodality (`limit_test_stat_distributions_few_events.png`):** On `datacard_lowbackground.txt` ($b=1, s=2.3, n_{\text{obs}}=0$) tested at $r=1$, integer Poisson counts $N_{\text{toy}} \in \{0, 1, 2, \ge 3\}$ split $p(\tilde{q}_1)$ into four distinct separated lobes ($\tilde{q}_1 = 0$ for $N \ge 3$, $\approx 0.5$ for $N=2$, $\approx 2.2$ for $N=1$, $\approx 4.6$ for $N=0$), broadened solely by nuisance fluctuations. Here $p_\mu = 0.0167$, $1 - p_b = 0.1917$, $\mathrm{CL}_s = 0.0871$: the observed arrow ($N=0$) sits directly inside the $N=0$ peak, invalidating smooth CCGV asymptotics and causing compressed expected quantile bands.

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Complete CLI Command & Flag Reference (`stat_routines.md`)

| Task | Exact Command from Tutorial | Key Flags & Defaults |
|---|---|---|
| Best fit (default range) | `combine -M MultiDimFit datacard.txt` | Default POI `r` range `[0, 20]`, default `-m 120`, default `-n Test`. |
| Profile-likelihood 68% errors | `combine -M MultiDimFit datacard.txt --algo singles --rMin -10 --rMax 10` | `--algo singles` runs Minos (`2*dNLL = 1`); `--rMin`/`--rMax` override `[0, 20]`. |
| Full fit + Hesse diagnostics | `combine -M FitDiagnostics datacard.txt --rMin -10 --rMax 10` | Writes `fitDiagnosticsTest.root` containing `fit_s`, `fit_b` (`RooFitResult`). |
| 1D likelihood scan | `combine -M MultiDimFit datacard.txt --algo grid --points 100 --rMin -2 --rMax 6` | Scans `N` evenly spaced points; writes `higgsCombineTest.MultiDimFit.mH120.root`. |
| Plot 1D scan | `plot1DScan.py --POI r higgsCombineTest.MultiDimFit.mH120.root [--y-max 0.5]` | CombineHarvester/Combine plotting helper; outputs `.pdf` and `.png`. |
| Step 1: Generate frequentist toys | `combine -M GenerateOnly datacard.txt -t 1000 --toysFrequentist --setParameters r=1.525 --saveToys` | Default seed `123456`; writes `higgsCombineTest.GenerateOnly.mH120.123456.root`. |
| Step 2: Fit fixed POI on toys | `combine -M MultiDimFit datacard.txt --rMin -10 --rMax 10 --algo fixed --fixedPointPOIs r=1.525 -t 500 --toysFrequentist --toysFile <file>` | Computes `deltaNLL` between best fit and `--fixedPointPOIs` on first 500 toys. |
| Single-step toys + fixed fit | `combine -M MultiDimFit datacard.txt --rMin -10 --rMax 10 --algo fixed --fixedPointPOIs r=<val> --setParameters r=<val> -t <N> --toysFrequentist` | Combines generation & fitting; `-n ".r_${r_val}"` used in batch loop. |
| Empirical test-stat quantile | `python3 get_quantile.py --input <rootfile> [--q0]` | Computes $1\sigma$ (`2*norm.cdf(-1)`) quantile of `2*deltaNLL` (or `q0` with `--q0`). |
| Full Neyman interval curve | `python3 plot_scan_with_quantile_solution.py` | Globs `higgsCombine.r_*.root`, cubic-interpolates scan & quantile curves, finds crossings. |
| Asymptotic significance | `combine -M Significance datacard.txt` | Asymptotic $Z_0 = \sqrt{q_0}$ using Wilks/CCGV. |
| Toy-based significance | `combine -M HybridNew --LHCmode LHC-significance datacard.txt` | Automates frequentist toys for $q_0$; prints `Significance` and `Null p-value`. |
| Unconstrained `Profile`/`Pmu` limit | `combine -M HybridNew --frequentist --testStat=Profile --rule Pmu --rMin -5 --rMax 10 datacard_underfluctuation.txt` | Non-standard: uses two-sided/unbounded profile ratio without `CLs`. |
| LHC $\tilde{q}_\mu$ with `Pmu` | `combine -M HybridNew --frequentist --testStat=LHC --rule Pmu <card>` | Positive test stat $\tilde{q}_\mu$ without $1/(1-p_b)$ protection. |
| Standard LHC $\mathrm{CL}_s$ toys | `combine -M HybridNew --LHCmode LHC-limits <card>` | Shorthand for `--frequentist --testStat LHC --rule CLs` (`--rule CLs` is default). |
| Asymptotic limits | `combine -M AsymptoticLimits <datacard>` | Observed + 5 expected quantiles (`2.5%`, `16.0%`, `50.0%`, `84.0%`, `97.5%`). |
| Single-point `HybridNew` debug | `combine -M HybridNew --LHCmode LHC-limits --singlePoint r=2 --saveHybridResult <card>` | Evaluates $S+B$ & $B$-only toy distributions at one `r` and saves `HypoTestResult`. |
| Plot `HybridNew` test stats | `python3 ../../../test/plotTestStatCLs.py --input <file> --poi r --val all --mass 120` | Loads C++ macros `hypoTestResultTree.cxx` & `qmuPlot.cxx`; outputs `.root` (+ `--save-as-pdf`). |
| Plot `HybridNew` adaptive scan | `combine -M HybridNew --LHCmode LHC-limits --plot r_scan.png datacard.txt` | Saves `CLs(r)` points, error bars, fitted interpolation line, and crossing vertical markers. |

### 3.2 Output File Schemas & TTree Sentinel Conventions

1. **Standard Output Naming:** `higgsCombine<name>.<Method>.mH<mass>[.<seed>].root` (default `<name>` = `Test`, `<mass>` = `120`, `<seed>` = `123456` when `-t > 0` or `HybridNew` with seed).
2. **`limit` `TTree` Semantics (critical for downstream scripts):**
   - `deltaNLL` stores $-\ln\Lambda = \text{NLL}(\text{point}) - \text{NLL}(\text{best fit})$; users must multiply by `2` (`2*deltaNLL`) to obtain $t_\mu = -2\ln\Lambda$.
   - `quantileExpected` doubles as a **magic sentinel flag** whose meaning varies by `--algo`:
     - In `MultiDimFit --algo fixed`: writes **two entries per toy** — entry 1 is the best-fit point with `quantileExpected == -1`, entry 2 is the fixed point with `quantileExpected >= 0`. Tutorial selection: `limit->Draw("2*deltaNLL","quantileExpected >= 0")`.
     - In `MultiDimFit --algo grid`: `quantileExpected == -1` is the best-fit point (kept in scans), `>= 0` are successful grid points, and `quantileExpected < -1.5` (typically `-2`) flags **failed scan points** (`plot_scan_with_quantile_solution.py` line 71).
3. **`fitDiagnosticsTest.root`:** Contains `RooFitResult` objects `fit_s` (S+B fit) and `fit_b` (B-only fit). `fit_s->Print()` prints minimized FCN, EDM, covariance matrix quality (`Full, accurate covariance matrix`), `Status : MINIMIZE=0 HESSE=0`, and floating parameter values with symmetric Hesse errors.
4. **`HybridNew --saveHybridResult`:** Stores `RooStats::HypoTestResult` objects inside a `toys/` TDirectory keyed by POI value and mass, consumed by `test/plotTestStatCLs.py` (which uses ROOT `.L` cling JIT compilation of two C++ macros!).

### 3.3 RooFit Object Model, Workspace Mechanics & Factory DSL (`roofit_clean.md`)

| RooFit Construct | Exact Syntax / Methods Shown | Role & Internal Mechanics |
|---|---|---|
| `RooRealVar` | `RooRealVar(name, title, val, min, max)` or `(name, title, min, max)`; `.setVal()`, `.getVal()`, `.setConstant(bool)`, `.frame()`, `.Print("v")` | Mutable scalar holding value, bounds, symmetric error, and constant bit. Serves as **both** observable and parameter; RooFit infers role purely by checking presence in dataset! |
| `RooFormulaVar` | `RooFormulaVar("R", "@0/@1", RooArgList(sigma, mass))` | Symbolic expression DAG node; positional `@0`, `@1` bind to ordered `RooArgList` servers; tracks `Value State: DIRTY/clean` and `Shape State: DIRTY/clean`. |
| `RooArgList` / `RooArgSet` | `RooArgList(a, b)` / `RooArgSet(mass)` | Non-owning reference collections (ordered list vs. unordered set) passed by value/reference into PDFs, datasets, and generators. |
| Analytic PDFs (`RooAbsPdf`) | `RooGaussian(name, title, x, mean, sigma)`, `RooExponential(name, title, x, alpha)`, `RooPoisson`, `RooGenericPdf` (linked) | Automatically normalized over observables ($\int f(x)\,dx = 1$) via cached `RooRealIntegral` clients whenever evaluated or plotted. |
| Composite PDFs | `RooAddPdf("model", "f_{s+b}", RooArgList(sig, bkg), RooArgList(ns, nb))`; `PROD::likelihood(poisN, lumiconstr)` | `RooAddPdf` supports either $N-1$ recursive fractions or $N$ absolute yield coefficients (enabling extended likelihood). `RooProdPdf` multiplies data PDF × constraint PDFs. |
| Datasets | `RooDataSet(name, title, RooArgSet(x))` (unbinned, `.add()`, or from `TTree`); `RooDataHist` (binned, from `TH1`); `pdf.generate(RooArgSet(x), N)` | `RooDataSet` stores event-by-event tuples; `RooDataHist` stores binned counts. `generate()` samples toy MC in one line. |
| `RooWorkspace` | `file.Get("workspace")`; `.var()`, `.pdf()`, `.function()`, `.data()`; C++ `w->import(model)` / PyROOT `getattr(w, "import")(model)`; `.saveSnapshot(name, params)`; `.factory("...")` | Persistent serialization container saved in `.root` alongside `TProcessID`. **Immutable names:** redefining an existing object name fails, forcing creation of a new workspace. |
| Workspace Factory DSL | `w.factory('expr::n("mu*s+b", mu[1.0,0,4], s[5], b[8.1])')`, `Poisson::poisN(N[15],n)`, `Gaussian::lumiconstr(lumi,0,1)`, `PROD::likelihood(...)`, `expr::NLL("-log(@0)",likelihood)` | Compact string parser constructing variables (`x[val,lo,hi]` floating, `c[val]` constant), formulas, and PDFs identically in C++ and PyROOT. |
| NLL & Minimization | `nll = pdf.createNLL(data)` + `RooMinimizer(nll)` + `.setErrorLevel(0.5)` + `.minimize("Minuit2", "migrad")`; or `res = pdf.fitTo(data, Extended(), Save())` | `createNLL` returns `RooNLLVar` (legacy ROOT) or `RooEvaluatorWrapper` (ROOT 6.32+). `fitTo` runs Migrad + Hesse and enables `optimizeConst` cache-and-track; returns `RooFitResult*` **only if `Save()` is passed**. |
| `RooFitResult` | `fit_res.correlationMatrix()` $\to$ `TMatrixDSym` | Matrix indices follow the exact order of `Floating Parameter` list (no named row/column lookup shown). |
| Plotting | `plot = var.frame()`; `data.plotOn(plot, Binning(160))`; `pdf.plotOn(plot, Components("exp"), LineColor(kGreen))`; `pdf.paramOn(plot)` | `RooPlot` couples PDF vertical normalization to the most recently plotted dataset; requires `TCanvas` + `Draw()` + `Update()`. |

### 3.4 2026 Combine AI Assistant Architecture (`ai_agent_tutorial.md`)

Introduced in `v10.6.1` (July 2026), updated for CERN AI Gateway in `v11.1.0` (Sept 2026), and promoted to a top-level `"AI Agent"` tab on `main` (Oct 2026), the Combine AI assistant (`github.com/maxgalli/combine-assistant`) consists of four components (confirmed via `architecture.png` and `combagent_banner.png`):

1. **Chat Clients (2 supported):**
   - **`combagent`** (main CERN workflow): CMS-maintained fork of `opencode`, pre-installed on CVMFS (`/cvmfs/cms-griddata.cern.ch/cat/sw/combine-assistant/latest/bin/setup.sh`) for zero-install use on `lxplus`.
   - **Claude Code** (local workflow): `git clone https://github.com/maxgalli/combine-assistant.git && cd combine-assistant && claude`; auto-discovers MCP server configs and skill files.
2. **Routing Skill & Config Layer:** Concise instructions telling the agent which retrieval source to query for which class of question, how to interpret Combine outputs, and enforcing mandatory source citations (refuse to guess if unfound).
3. **MCP Server 1 — `Combine-MCP` (Retrieval):** Exposes `Search docs` and `Fetch docs` over **five indexed corpora**:
   - Official Combine MkDocs documentation
   - The Combine paper (`arXiv:2404.06614`)
   - Combine C++/Python source code
   - `cms-talk` statistics forum (`cat-stats/279`)
   - Archived legacy HyperNews forums
4. **Dual Execution Path (Preference Order):**
   - **Path 1 (Recommended): Local Combine on `$PATH`** — detects `combine` from `cmsenv` (e.g. `CMSSW_16_0_0`), `conda`, or `pixi`; runs directly in the user's working directory on real datacards with no size/timeout caps.
   - **Path 2 (Fallback): `Combine-run-MCP` (Remote Execution Server)** — shared sandboxed server hosted on CERN PaaS (`paas.docs.cern.ch`) shipping Combine itself; size-capped inputs and shorter timeouts; requires CERN network (`lxplus`/SWAN/VPN).
5. **LLM Model Providers (`--model <provider>/<model>`):**

| Provider | Models | Access & Constraints |
|---|---|---|
| `aigw` (default) | `qwen3.8-27b-fp16` (default: CERN self-hosted, free, 64k context, vision); `gpt-5.6-sol/terra/luna-preview` (metered) | Per-user key via 4-step CERN onboarding (`cms-combine-agent-users` e-group $\to$ first login at `aigw.cern.ch` + wait for team sync $\to$ create key under `cms-combine-agent` team $\to$ `export AIGW_API_KEY=...`). Requires CERN network. |
| `anthropic` | Claude models | Own Anthropic API key (or built-in via Claude Code). |
| `nrp` | Open-weight models | Free token from National Research Platform (`nrp.ai/llms/`) for US university researchers. |
| `cern-vm` | Self-hosted | No key needed, **CPU-only and very slow** last-resort fallback; requires CERN network. |
| `litellm` *(removed)* | *(previous default)* | CERN LiteLLM gateway **decommissioned**; no longer answers. |

### 3.5 Evolution: `v10.3.1 → v11.1.0 → main` Deltas

| Release / Commit | Date | Exact Change Relevant to These Tutorials |
|---|---|---|
| `v10.3.2` (PR #1166) | 2025-11-11 | Added value clamping for `RooRealVar` parameters. |
| `v10.5.0` (PR #1198, #1200, #1201) | 2026-02-03 | Expanded `stat_routines.md`; added toy-picking option and clarified `-D` for loading toys. |
| `v10.5.1` (PR #1208, #1209, #1210, #1226) | 2026-03-04 | Added advanced Neyman scan-vs-quantile section (`plot_scan_with_quantile_solution.py`) and range-clipping warning to `stat_routines.md`; PR #1209 throws a runtime error when CLI `--setParameters` sets a value outside range; fixed `CascadeMinimizer::minos()` return code. |
| `v10.6.1` (PR #1243, #1256, #1257) | 2026-07-22 | Added `tutorial_ai_agent/ai_agent_tutorial.md`; added `pixi` installation support; replaced `RooRealVar::removeRange()`. |
| `v11.0.0` (PR #1259–#1262) | 2026-07-24 | Targeted `CMSSW_16_0_0` + `ROOT 6.36.07`; updated AI agent docs; fixed missing `pandas` in `pixi.toml` for `AsymptoticLimits`. |
| `v11.1.0` (PR #1271) | 2026-09-28 | Updated AI agent tutorial from decommissioned `litellm` to CERN `aigw` (`qwen3.8-27b-fp16` / `gpt-5.6-*`) and 4-step e-group onboarding. |
| `main` (`684754e`, `ed1b39f`) | 2026-08–10 | **Major `HybridNew` convergence fix:** changed `--rAbsAcc` default from `0.1` to `0` (disabled) while keeping `--rRelAcc = 0.05`, and changed stopping logic from **OR** ($\Delta r < \text{rAbsAcc} \lor \Delta r/r < \text{rRelAcc}$) to **AND** (both nonzero criteria must hold; cannot both be 0; negatives disallowed). Fixes imprecise small limits ($r \ll 1$). |
| `main` (`2eca31e`) | 2026-10-15 | Promoted `ai_agent_tutorial.md` out of Tutorials submenu to its own top-level `"AI Agent"` navigation tab in `mkdocs.yml`. |
| `main` (`cf375fc`, `6c543b6`, `f5895f9`, `da79bd4`, `6983f28`) | 2026-10 | RooFit codegen/AD NLL backend fixes (channel masking, `libRooFitCodegen` preload, minimizer rebuild on floating pass); stopped loading stale `r` in `AsymptoticLimits`; fixed pre-fit nuisance uncertainties for flat constraints (`lnU`, `shapeU`, `unif`) and documented `nuisances_prefit_res`. |

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 Numerical & Algorithmic Traps Visible Directly in Tutorial Outputs

1. **Minuit Default Tolerance Stopping Early on Trivial 1-Parameter Fits (Observed Twice!):**
   - **In `stat_routines.md`:** On `datacard.txt`, the exact analytical MLE is $\hat{r} = (6 - 5.4)/2.3 = 0.260870$ with $\hat{\vec{\theta}} = \vec{0}$ identically. Yet the official tutorial outputs display **four different values** for the exact same model: `+0.266` (`MultiDimFit` default `[0, 20]`, line 41 — **off by +0.0051, or 2%!**), `+0.260` (`MultiDimFit --algo singles --rMin -10 --rMax 10`, line 60), `0.26039` (`FitDiagnostics` `fit_s->Print()`, line 95, with spurious non-zero nuisance pulls `lumi = 3.14e-4`, `xs_WW = 8.70e-4`, `xs_ggH = 7.38e-4` and slightly negative minimized FCN `-2.92406e-05`), and `0.262` (`llhood_scan.png`). Cause: Combine's loose default Minuit tolerance (`0.1`) combined with Minuit's nonlinear $\arcsin$ bounded-parameter transformation near $r=0$ on `[0, 20]`.
   - **In `roofit_basics.md` (`diff` lines 1725–1745):** Even on the trivial 1-parameter convex Poisson problem $\text{Poisson}(15 \mid 5\mu + 8.1)$ (exact $\hat{\mu} = 1.38000$, $-\ln\mathcal{L} = 2.278519$), `Minuit2` default convergence (`EDM < 0.001`) terminates after 1 iteration with `Edm = 0.000149`, reporting **`mu = 1.39338` — off by +0.0134 (nearly 1%)!**

2. **`HybridNew` `rAbsAcc = 0.1` OR-Stopping Bug Caught Live in `stat_routines.md` Line 310:**
   - Running `combine -M HybridNew --frequentist --testStat=LHC --rule Pmu datacard_underfluctuation.txt` outputs:
     `Limit: r < 0.0736126 +/- 0.0902187 @ 95% CL` — a **123% relative uncertainty**!
   - Why? Up through `v11.1.0`, `HybridNew` defaulted to `--rAbsAcc 0.1 --rRelAcc 0.05` and stopped as soon as **either** $\Delta r < 0.1$ **or** $\Delta r/r < 0.05$. Because $0.0902 < 0.1$, the adaptive search terminated immediately! This exact pathology prompted the post-`v11.1.0` commit `684754e` on `main` (switching default `rAbsAcc` to `0` and requiring both criteria).

3. **`plot1DScan.py` Silently Reporting Clipped Scan Bounds as $1\sigma$ Uncertainties:**
   - In `llhood_scan_for_significance.png` (generated from `MultiDimFit --algo grid --points 100 --rMin -0.1 --rMax 1` + `plot1DScan.py --y-max 0.5`), the curve peaks at $2\Delta\text{NLL} \approx 0.11$ on the left and $0.31$ on the right—**never approaching `1.0`**.
   - Yet `plot1DScan.py` prints `r = 0.262 +0.733 / -0.356` in the upper-right corner (merely the distances to the scan range edges `0.995` and `-0.094`) with **no warning or truncation marker on the plot**!

4. **Silent RooFit Boundary Clipping in Split Toy Generation vs. Fitting (`stat_routines.md` lines 162, 170, 207):**
   - `GenerateOnly` defaults `r` to `[0, 20]`. Line 162 omits `--rMin -10 --rMax 10` (working by luck for `r=1.525`), while line 170 adds `--rMin -10 --rMax 10` for `MultiDimFit` (and also generates 1000 toys in Step 1 but only reads `-t 500` in Step 2!).
   - If a user tests negative `r` (e.g., `r = -1.5`) in `GenerateOnly` without `--rMin`, RooFit silently clips `r` to `0` (`stat_routines.md` line 207; Combine `v10.5.1` PR #1209 added a runtime error for some CLI out-of-range settings, warranting source verification of which code paths throw vs. clamp).

5. **Manual NLL `defaultErrorLevel = 1.0` Trap (`roofit_clean.md` lines 1109–1134, `diff` line 1722):**
   - Constructing an NLL via `w.factory('expr::NLL("-log(@0)", poisN)')` produces a `RooFormulaVar` rather than a `RooNLLVar`. RooFit prints a warning and defaults `ErrorDef = 1.0` ($\chi^2$ convention) instead of `0.5` (NLL convention). Forgetting `minim.setErrorLevel(0.5)` silently **inflates every Hesse uncertainty by $\sqrt{2}$**!

6. **`RooRealVar` Constructor Overload, Tight Bounds & Mutable State Leakage (`roofit_clean.md`):**
   - `RooRealVar("norm_s", "N_{s}", 10, 100)` (2 numeric args = `[min, max]`, NOT `(val, max)`) silently initializes `norm_s` to the midpoint `55`, and **forbids $N_s = 0$**, preventing a background-only hypothesis test on that model.
   - `RooRealVar("norm_b", "N_{b}", 0, 1000)` on a 1,000-event dataset places the upper bound $<1\sigma$ above $\hat{N}_b = 967.6 \pm 32.6$, actively tripping Minuit's `VARIABLE3 BROUGHT BACK INSIDE LIMITS` warning (`roofit_clean.md` line 884).
   - Running `fitTo()` mutates `RooRealVar` values in-place; calling `fitTo(..., Save())` immediately afterward (`diff` line 1451) warm-starts from the previous post-fit state and converges to slightly different digits (`norm_s: 33.9026 → 33.9096`). Similarly, the manual scan loop (`roofit_clean.md` lines 1223–1229) neither resets nuisances between scan points nor restores `mu.setConstant(False)` afterward.

7. **Fragile `limit` TTree Row Pairing & Magic Sentinel Values:**
   - `get_quantile.py` relies on exact alternating `(quantileExpected < 0, quantileExpected >= 0)` row pairs in `limit` to align `r_vals` with `m2nll_vals` for `--q0` (lines 22–34); any failed toy fit producing an unmatched row silently misaligns all subsequent toys! It also leaves an unused variable `last_toy_num = -1` (line 21).
   - Different `MultiDimFit` algorithms overload `quantileExpected` differently: `< 0` excludes best fit in `--algo fixed`, whereas `< -1.5` excludes failed points while *retaining* `-1` best fit in `--algo grid`.

8. **Cryptic Legacy Conventions & Misleading Labels:**
   - **`shapes * * FAKE`** appears in all four 1-bin counting datacards without explanation; historically required so Combine builds a 1-bin shape channel (allowing `FitDiagnostics --saveShapes`, etc.) rather than a pure counting workspace.
   - **`HybridNew --plot`** titles the canvas **`HybridNew -- target CLs = 95%`** (`r_scan.png`) even though the y-axis plots $\mathrm{CL}_s \in [0, 0.1]$ and the red dashed target line sits at $\mathrm{CL}_s = 0.05$ ($1 - \mathrm{CL} = 5\%$, not $95\%$!).
   - **`plotTestStatCLs.py`** invokes cling JIT compilation (`ROOT.gROOT.ProcessLine(".L $CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/test/plotting/hypoTestResultTree.cxx")`) hardcoded to `$CMSSW_BASE` — breaking standalone/conda/pixi environments if `$CMSSW_BASE` is unset!

### 4.2 Concrete Bugs & Typos Found Inside Official Tutorial Docs

| File & Line(s) | Defect | Impact |
|---|---|---|
| `stat_routines.md:6` | Copy-paste error: *"needed to run the **unfolding** fitting exercise"* | Misleads beginners (tutorial is a 1-bin counting model, not unfolding). |
| `stat_routines.md:69` | Truncated sentence: *"using the Neyman Construction, by finding, but in practice..."* | Incomplete pedagogical explanation. |
| `stat_routines.md:298` | Mangled formula prose: *"replaces $\hat{\mu}$ with 0 if $\min(\hat{\mu}, 0)$"* | Means $\hat{\mu} < 0$ (i.e. replacing $\hat{\mu}$ with $\max(\hat{\mu}, 0)$). |
| `roofit_clean.md:75, 80, 121` | Prose says relative resolution as a function of `MH`, code divides by `mass` (`@0/@1`), prose then says *"we want to plot $R(m,\sigma(m))$"* despite constant $\sigma=10$. | Confuses observable vs. parameter dependency for new RooFit users. |
| `roofit_clean.md:487` | Writes `RooExponential` as $\frac{1}{N}e^{-\alpha m}$ | **Sign error** (actual RooFit PDF is $e^{+\alpha m}$; fitted $\hat{\alpha} = -0.0408$). |
| `roofit_clean.md:801` & `diff:1157` | Writes $\frac{N_s+N_b^n e^{N_s+N_b}}{n!}$ (`roofit.md`) and $\frac{(N_s+N_b^n) e^{N_s+N_b}}{n!}$ (`roofit_basics.md`) | **Double math error**: wrong parenthesization of $(N_s+N_b)^n$ AND missing minus sign on $e^{-(N_s+N_b)}$. |
| `roofit_clean.md:1117–1121` | C++ tab: `RooNLLVar *nll = w.function("NLL");` + missing semicolons + undeclared `bestfitnll` | **Does not compile** (`w.function()` returns `RooAbsReal*`, runtime type is `RooFormulaVar`). |
| `roofit_clean.md:1178` vs `1191` | Exercise specifies 4% `zttxs`, solution code writes `pow(1.05, zttxs)` (5%) | Silent discrepancy between problem statement and solution. |
| `roofit_clean.md:1233` | Draws $1\sigma$ line at `ax.axhline(0.98)` instead of `1.0` (or `0.9889`) | Inconsistent with `stat_routines.md` (`1.0`) and `get_quantile.py` (`1.0`). |
| `docs/part5/roofit_basics.md` | Unlinked orphan duplicate of `roofit.md` kept in repo | Maintenance drift (`roofit.md` vs. `roofit_basics.md` outputs diverge). |
| `ai_agent_tutorial.md:23–24, 157–158` | Leftover `<!-- TODO(image): ... -->` HTML comments even though images exist | Minor sign of rapid 2026 iteration. |

### 4.3 Concrete Source-Code Verification Requests (For Downstream C++/Python Audit)

1. **`src/HybridNew.cc`**: Verify the exact `v11.1.0` vs. `main` (`684754e`) stopping logic (`rAbsAcc`, `rRelAcc`, `clsAcc`, `toysH`) and confirm the exact `TF1` interpolation model + `"target CLs = 95%"` plot title string (`--plot`).
2. **`src/Combine.cc` / `src/utils.cc`**: Verify PR #1209 (`v10.5.1`) vs. PR #1166 (`v10.3.2`) — under exactly which flags (`--setParameters`, `--expectSignal`, `--fixedPointPOIs`) does `v11.1.0` now throw a runtime error vs. silently clamp to `RooRealVar` bounds?
3. **`src/MultiDimFit.cc`**: Verify exact `quantileExpected` sentinel values emitted by `--algo fixed`, `--algo grid`, and `--algo singles`, and whether a failed toy fit in `--algo fixed` emits 0, 1, or 2 rows to the `limit` tree.
4. **`src/FitDiagnostics.cc` & `src/CascadeMinimizer.cc`**: Verify why `FitDiagnostics` reports slightly negative minimized FCN (`-2.92406e-05`) on `datacard.txt` (`shapes * * FAKE`), and verify the exact default `ErrorDef` (`0.5` vs `0.494473`) across Hesse, Minos, and `--robustFit 1`.
5. **`test/plotTestStatCLs.py` & `scripts/plot1DScan.py`**: Verify `$CMSSW_BASE` hardcoding in `plotTestStatCLs.py` (conda/pixi breakage) and verify how `plot1DScan.py` computes and prints interval bounds when $2\Delta\text{NLL}$ never crosses `1.0`.

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Are Taught to Run Combine

The tutorials establish a canonical **seven-step mental ladder** that physicists internalize and expect any Combine-compatible tool to mirror:
1. **Model formulation:** Express physics channels/processes/systematics in a datacard (or parametric `RooWorkspace`), with `r` as the universal signal strength POI (default `[0, 20]`).
2. **Sanity-check best fit & Hessian:** Run `MultiDimFit` / `FitDiagnostics`, inspect `Status: MINIMIZE=0 HESSE=0`, check `covariance matrix quality: Full, accurate covariance matrix`, and inspect nuisance pulls.
3. **Inspect profile likelihood geometry:** Run `MultiDimFit --algo singles` (asymptotic asymmetric errors) and `--algo grid` + `plot1DScan.py` to verify smooth, near-parabolic behavior and locate $1\sigma$/$2\sigma$ crossings.
4. **Test discovery significance:** Run `Significance` ($Z_0 = \sqrt{q_0}$), visually verify against $2\Delta\text{NLL}(r=0)$, and cross-check with `HybridNew --LHCmode LHC-significance` in low-count regimes.
5. **Compute upper limits:** Run `AsymptoticLimits` first (fast observed + $\pm 1\sigma$/$\pm 2\sigma$ expected bands), always using LHC $\tilde{q}_\mu + \mathrm{CL}_s$ to protect against downward background fluctuations.
6. **Validate asymptotics with toys:** When statistics are low or yields are nonlinear, escalate to `HybridNew --LHCmode LHC-limits` (or Neyman toys via `MultiDimFit --algo fixed --toysFrequentist`).
7. **Debug strange limits visually:** Inspect `--plot r_scan.png` (convergence & MC jitter of $\mathrm{CL}_s(r)$) and `--singlePoint --saveHybridResult` + `plotTestStatCLs.py` (discrete-count lobes, $S+B$ vs. $B$-only overlap, observed arrow placement).

### 5.2 RooFit Conceptual Overhead: Essential Physics vs. Accidental ROOT Boilerplate

`roofit_clean.md` reveals that **over half** of the cognitive load Combine imposes on physicists is accidental ROOT/RooFit machinery rather than statistical physics:

| Concept | Essential Statistical Physics (Needed by Any Tool) | Accidental ROOT / RooFit Overhead (Combine-Specific Tax) |
|---|---|---|
| **Variables & roles** | Distinguishing observables (data), POIs, nuisance parameters, and fixed constants; bounds/ranges. | Single `RooRealVar` class for all four roles; observable vs. parameter inferred *implicitly* from dataset presence; 2-arg `(min,max)` vs. 3-arg `(val,min,max)` trap; in-place mutation across fits. |
| **Expressions & scaling** | Yield formulas $\lambda(\mu, \vec{\theta})$, log-normal scaling $\kappa^\theta$, parametric PDFs. | `RooFormulaVar` positional `@0/@1` string DSL; `RooArgList` vs. `RooArgSet`; `DIRTY/clean` cache invalidation; server/client proxy graphs; `RooWorkspace` name immutability. |
| **Likelihood construction** | Poisson bin counts, unbinned extended likelihood $\frac{N^n e^{-N}}{n!}\prod f(x_i)$, Gaussian/Gamma constraints with explicit global observables $\tilde{\theta}$. | `Extended()` flag vs. `RooAddPdf` recursive vs. extended mode; manual `expr::NLL("-log(@0)")` silently resetting Minuit `ErrorDef` to `1.0`; `RooNLLVar` vs. `RooEvaluatorWrapper` backend shifts; `PROD::` missing global observables. |
| **Optimization & errors** | Convex/non-convex NLL minimization, exact Hessian inversion, profile-likelihood crossings, convergence diagnostics. | `RooMinimizer` vs. `fitTo(..., Save())` returning `nullptr` without `Save()`; loose default EDM tolerances giving 1–2% errors on 1D models; unnamed `TMatrixDSym` correlation indexing; `optimizeConst` log spam. |
| **Serialization & scripting** | Saving/sharing reproducible models and parameter snapshots. | `RooWorkspace` binary ROOT files with `TProcessID`; Python keyword hack `getattr(w, "import")`; `TTree` `limit` magic sentinel filtering (`quantileExpected < 0` vs `< -1.5`); cling `.L` C++ plotting macros tied to `$CMSSW_BASE`. |
| **Visualization** | Data vs. fit overlay, component breakdown, $2\Delta\text{NLL}$ scan, $\mathrm{CL}_s(r)$ curve. | `RooPlot` frame normalization coupling to previous `plotOn()` call; `TCanvas` `Draw()`/`Update()` ceremony; switching to `matplotlib` anyway for NLL scans (`roofit_clean.md` line 1231, `plot_scan_with_quantile_solution.py`). |

### 5.3 UX X-Ray from CMS's 2026 AI Assistant Tutorial (`ai_agent_tutorial.md`)

The fact that CMS Combine maintainers built, deployed on CVMFS, and promoted an AI Agent to a **top-level documentation tab** (`main`) is an unfiltered X-ray of Combine's five worst real-world UX pain points:

1. **Extreme Knowledge Fragmentation (5-Corpus RAG Requirement):** `Combine-MCP` must index **five separate sources**—MkDocs, the Combine paper, C++/Python source code, `cms-talk`, and **archived HyperNews forums**—because essential operational knowledge (why a fit failed, which `--X-rtd` or minimizer flag works around a bug, how a parameter range interacts with a method) is scattered across 15 years of forum folklore and C++ internals rather than self-evident from the tool.
2. **Cargo-Cult Flag Opacity:** Canonical prompt #1 (*"What does the `--robustFit` option do, and when should I use it?"*) exposes that Combine's dozens of minimizer/fitter flags lack clear, self-documenting defaults; users routinely copy-paste flags from old scripts without knowing their statistical side effects (e.g., `--robustFit 1` silently shifting intervals from $1\sigma = 0.6827$ to literal $0.68$!).
3. **Opaque Failure Diagnostics:** Canonical prompt #3 (*"I get `Error: ... covariance matrix ...` from FitDiagnostics — what's going on?"*) highlights Combine's single biggest daily pain point: when Minuit/Hesse fails, Combine dumps cryptic status codes without explaining *which* datacard nuisance, boundary hit, empty bin, flat direction, or degenerate correlation caused it. (Notice how `combine-fit` attacks this directly at the root via `lint`, `validate`, `weakest_directions()`, and multi-start `find_minima()`!)
4. **Heavyweight Installation & Environment Barrier:** Building a cloud-hosted CERN PaaS sandbox (`Combine-run-MCP`) solely as a fallback for users without `combine` on `$PATH`—and explicitly supporting `cmsenv`, `conda`, and `pixi`—proves that getting a working local Combine/ROOT/CMSSW installation remains a major friction wall, especially on laptops.
5. **CLI & Output Plumbing Boilerplate:** Canonical prompt #2 (*"Run an asymptotic upper limit on `datacard.txt` and report the expected limit"*) plus the need to instruct the AI skill on *"how to read the output"* reflects how painful it is for users to translate a simple statistical intent into exact Combine flags and decode `higgsCombine*.root` / `fitDiagnostics*.root` / stdout tables. Ironically, even the AI assistant introduces its own CERN bureaucratic UX friction (4-step e-group + `aigw.cern.ch` team-sync + API key export + CERN VPN + recently decommissioned `litellm`).

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Status definitions relative to `combine-fit` `v0.3.2` (verified against `combine_fit_baseline.md`):
- **`Covered`**: Functionally implemented with matching likelihood/statistics (often cleaner or higher precision).
- **`Partial`**: Core concept supported, but specific modes, options, or input formats from these tutorials are not yet implemented.
- **`Missing`**: Not implemented in `combine-fit` `v0.3.2`.
- **`Intentionally Divergent`**: Deliberately behaves differently by design (e.g., tighter numerical precision, refusing silent pathologies, eliminating ROOT/RooFit boilerplate).

| Feature / Method / Construct | Combine v11.1.0 (+`main`) Behavior | `combine-fit` v0.3.2 Status | Nuances & Notes |
|---|---|---|---|
| **Single-bin & multi-bin counting/template datacards (`lnN`, `shapes * * FAKE`)** | Standard Combine text datacard; `shapes * * FAKE` makes 1-bin shape channel. | **Covered** | `combine-fit` reads counting cards, `shapes * * FAKE`, and multi-bin `TH1` shapes via `hep-root` with no ROOT install. |
| **Best-fit POI (`MultiDimFit` default)** | Fits `r` in `[0, 20]` (default tol `0.1`, can drift ~0.5% on `datacard.txt`). | **Covered** | `combine-fit fit` and `combine -M MultiDimFit` converge to exact analytical/Newton minimum (matches Combine at tol `1e-5`). |
| **Negative POI bounds (`--rMin < 0`, e.g., `--rMin -10`)** | Allowed in `MultiDimFit`, `FitDiagnostics`, `HybridNew` (needed for 2-sided errors when $\hat{r}$ is near 0). | **Missing** | `combine-fit` currently enforces $r \ge 0$ and refuses negative `--rMin` (`combine_fit_baseline.md` lines 159, 246, 364, 552). Cannot reproduce `--rMin -10` scans on `datacard.txt` yet! |
| **Profile-likelihood asymmetric errors (`MultiDimFit --algo singles`)** | Minos crossing at $2\Delta\text{NLL} = 1$ (or `0.9889` with `--robustFit 1`). | **Covered** | Both `combine -M MultiDimFit --algo singles` and `--robustFit 1` (0.4945 crossing) supported for $r \ge 0$; avoids Combine's boundary Minos failures. |
| **Hesse symmetric errors & fit diagnostics (`FitDiagnostics`)** | Outputs `fitDiagnostics*.root` (`fit_s`, `fit_b`, `tree_fit_*`, `shapes_*`); prints `Status: MINIMIZE=0 HESSE=0`. | **Partial** | `combine-fit diagnostics` and `combine -M FitDiagnostics` write `tree_fit_*`, `shapes_*`, JSON/CSV, plus `weakest_directions()` & multi-start minima. Does **not** write `RooFitResult` (`fit_s`/`fit_b`) or `nuisances_prefit` RooFit objects. |
| **Explicit 1D likelihood scan (`MultiDimFit --algo grid`)** | Scans `--points N` across `[rMin, rMax]`, writes `limit` TTree (`deltaNLL`, `r`, `quantileExpected`). | **Partial** | `combine -M MultiDimFit --algo grid` supported (including `--rMin > 0`), writes `limit` TTree; refuses `--rMin < 0` and `--saveNLL`. No built-in `plot1DScan.py` equivalent yet (though Rust plotting exists for limits/stacks/pulls/impacts). |
| **Fixed-point likelihood evaluation (`MultiDimFit --algo fixed --fixedPointPOIs`)** | Evaluates $2\Delta\text{NLL}$ at fixed POI(s) on data or toys (`quantileExpected = -1` & `>= 0` row pairs). | **Missing** | `--algo fixed` and `--fixedPointPOIs` not implemented. |
| **Standalone toy generation (`-M GenerateOnly --toysFrequentist --saveToys`)** | Generates frequentist/bayesian toy `RooDataSet` + snapshot in `toys/` directory; reusable via `--toysFile`. | **Missing** | `-M GenerateOnly`, `--saveToys`, and `--toysFile` are not implemented (frequentist toys exist internally only for `GoodnessOfFit --algo saturated`). |
| **Neyman Construction intervals via toys (`MultiDimFit -t N`, `get_quantile.py`)** | Empirical quantile of $2\Delta\text{NLL}$ per $r$ point, intersecting observed scan curve. | **Missing** | `-t N` outside `GoodnessOfFit` is refused (`combine_fit_baseline.md` line 363). |
| **Asymptotic significance (`-M Significance`)** | Computes $Z_0 = \sqrt{q_0}$ under CCGV asymptotics (optional `-t -1 --expectSignal 1`). | **Covered** | Both `combine-fit significance [--expected]` and `combine -M Significance` implemented; exact match to Combine. |
| **Toy-based significance (`-M HybridNew --LHCmode LHC-significance`)** | Frequentist toy ensemble for $q_0$, empirical $p_0$ and $Z_0 \pm \delta Z_0$. | **Missing** | `-M HybridNew` not implemented yet. |
| **Asymptotic $\mathrm{CL}_s$ upper limits (`-M AsymptoticLimits`)** | Observed + 5 expected quantiles (`2.5%`–`97.5%`) using $\tilde{q}_\mu$ and a-posteriori Asimov (`--run blind` for pre-fit). | **Covered** | `combine-fit limits` and `combine -M AsymptoticLimits` match Combine's crossings to `1e-6` (and handle low `--cl` accurately where Combine's search breaks). |
| **Toy-based $\mathrm{CL}_s$ limits & single-point debugging (`-M HybridNew`, `--LHCmode LHC-limits`, `--singlePoint`, `--plot`, `plotTestStatCLs.py`)** | Full frequentist/hybrid toy limits, `--testStat` (`LHC`/`Profile`), `--rule` (`CLs`/`Pmu`), adaptive `rAbsAcc`/`rRelAcc` (`main` AND-fix), `HypoTestResult` grids & test-stat plots. | **Missing** | `-M HybridNew` (and low-count discrete-distribution diagnostics) not implemented yet. |
| **Unbinned datasets & parametric RooFit PDFs (`RooDataSet`, `RooGaussian`, `RooExponential`, `RooAddPdf`, `RooWorkspace` input)** | Full continuous unbinned/binned analytic PDF modeling via `RooFit` and `RooWorkspace` datacard inputs. | **Missing** | `combine-fit` supports binned counting/histogram templates (`TH1`) and validates `RooWorkspace` rate lookups in `validate`, but does **not** fit unbinned `RooDataSet` or parametric `RooWorkspace` PDFs. |
| **Workspace factory DSL & snapshots (`RooWorkspace::factory`, `saveSnapshot`)** | Programmatic C++/PyROOT object-graph construction and snapshot persistence. | **Intentionally Divergent** | `combine-fit` replaces opaque binary `RooWorkspace` / `RooFit` object graphs with direct datacard parsing + Rust/Python `Model` API (zero ROOT/RooFit dependency). |
| **Tight solver convergence & silent-trap prevention** | Loose default Minuit tolerance (`0.1`), silent `RooRealVar` clamping (pre-PR #1209), silent `plot1DScan` clipping, silent Minos failures at bounds. | **Intentionally Divergent** | `combine-fit` solves to full Newton/L-BFGS-B precision (`1e-6`), explicitly halts with diagnostic messages on ambiguous/out-of-range CLI inputs, and never fakes crossings. |
| **Pre-fit validation, diagnostics & failure explanation (`ai_agent_tutorial.md` pain points)** | Requires external RAG AI assistant (`combagent` + 5-corpus `Combine-MCP` + PaaS sandbox) to debug covariance errors, opaque flags, and broken cards. | **Intentionally Divergent (Superior UX)** | `combine-fit lint`, `combine-fit validate` (11 `ValidateDatacards.py` checks + full parse/histogram checks), `weakest_directions()` Hessian eigenanalysis, and multi-start `find_minima()` directly eliminate the core failure-diagnosis pain points that prompted CMS's AI assistant. |
