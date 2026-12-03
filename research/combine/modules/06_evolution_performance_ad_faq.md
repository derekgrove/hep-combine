# Module 06: Version Evolution, Performance, ROOT/Clad AD, FAQ & Ecosystem

**Study Target:** CMS Combine `v11.1.0` (released 2026-09-28) + `main` delta through 2026-11-11  
**Baseline Oracle Comparison:** `combine-fit` `v0.3.2` (previously validated against Combine `v10.3.1`, released 2025-11-05)  
**Worker:** 1F (Version Evolution, Performance, ROOT AD, FAQ & Ecosystem)  
**Primary Sources Analyzed:** All 8 assigned documentation/release files (verbatim) + `combine_fit_baseline.md` + targeted C++/Python verification in cached `combine_v11_1_0` and `combine_main` trees.

---

## 1. Scope & Source Coverage Table

Every assigned primary source was read completely (including paginated reads where byte truncation occurred), alongside the `combine-fit` v0.3.2 baseline and targeted C++/Python source verification in the cached `combine_v11_1_0` and `combine_main` repositories.

| Source File | Role | Coverage Confirmation |
|---|---|---|
| `cache/combine_v11_1_0/docs/releaseNotes.md` (18 lines) | Assigned Primary | Read verbatim (L1–L18): covers `v7.0.13` (`CMSSW_8_1_X`) and `v8.0.0` (`CMSSW_10_2_X`) only; abandoned after April 2019. |
| `cache/releases_v8_to_v11.md` (637 lines, 53.6 KB) | Assigned Primary | Read verbatim (paginated, L1–L637): full GitHub release history from `V03-04-01` (2013) through `v11.1.0` (2026-09-28), including every PR in `v8`–`v11.1.0`. |
| `cache/v11_to_main_docs.diff` (245 lines) | Assigned Primary | Read verbatim (L1–L245): full documentation diff from `v11.1.0` to `main` (`hstxsmodels.md`, `shapeU`, `HybridNew` `rAbsAcc`/`rRelAcc` rule, `nuisances_prefit_res`, `mkdocs.yml` AI Agent tab). |
| `cache/main_recent_commits.txt` (130 lines) | Assigned Primary | Read verbatim (L1–L130): all 130 commits through 2026-11-11 (`4d199a0`), including ~90 post-`v11.1.0` commits on `main`. |
| `cache/combine_v11_1_0/docs/root_ad_development_notes.md` (136 lines) | Assigned Primary | Read verbatim (L1–L136): Oct 2024 ROOT `6.32.06` (`roofit_ad_ichep_2024_63206_comp`) AD integration test log covering `RooMultiPdf`, `autoMCStats`, template shapes, `RooParametricHist`, `RooHistPdf`, channel masking. |
| `cache/combine_v11_1_0/docs/part4/usefullinks.md` (107 lines) | Assigned Primary | Read verbatim (L1–L107): all tutorials (2014–2024), Higgs combination conventions, citations, Combine-based packages, cmstalk/StatComm links, and all 18 FAQ entries. |
| `cache/combine_v11_1_0/docs/CernVM.md` (20 lines) | Assigned Primary | Read verbatim (L1–L20): legacy CernVM standalone CVMFS workflow, marketplace context (`Experimental/HiggsCombine`), VirtualBox pairing credentials. |
| `cache/combine_v11_1_0/docs/README.md` (85 lines) | Assigned Primary | Read verbatim (L1–L85): full mkdocs documentation TOC across `What Combine Does`, `part2`, `part3`, `part6` (In-Browser Tools), and `part4` (Useful Links & FAQ). |
| `cache/combine_fit_baseline.md` (617 lines, 52.6 KB) | Baseline Reference | Read verbatim (paginated, L1–L617): complete snapshot of `combine-fit` `v0.3.2` capabilities, CLI quirks, range semantics, and `v10.3.1` oracle notes. |
| `cache/combine_v11_1_0/docs/index.md`, `part6/in_browser_tools.md`, `tutorial_ai_agent/ai_agent_tutorial.md`, `pixi.toml` | Cross-Reference | Verified modern installation paths (`CMSSW_16_0_0`, CMake, LCG, Conda, Pixi, Apptainer CVMFS, Docker), in-browser tools, and `combagent` AI assistant. |
| `cache/combine_{v11_1_0,main}` C++/Python (`Combine.cc`, `FitterAlgoBase.cc`, `CachingNLL.cc`, `ChannelSumNLL.{h,cc}`, `CombineCodegenImpl.{h,cxx}`, `CombineMathFuncs.h`, `HybridNew.cc`, `FitDiagnostics.cc`, `utils.cc`, `RooBernsteinFast.h`, `RooDoubleCBFast.h`, `SimpleGaussianConstraint.h`, `classes_def.xml`, `bin/combine.cpp`, `CMakeLists.txt`, `scripts/fitRooFitAD.py`, `test/testCreateNLL.cxx`, `test/test_nll_backend_consistency.py`, `.github/workflows/development-tests-ci.yml`) | Source Verification | Verified exact `--nllbackend` CLI parsing, Clad codegen dispatch/pullbacks, `REMOVE_CONSTANT_ZERO_POINT`, `FAST_VERTICAL_MORPH`, `HybridNew` AND convergence, PR #1209 range exception, and discovered live bugs in `CombineCodegenImpl.cxx` / `CombineMathFuncs.h`. |

---

## 2. Exact Mathematics & Statistical Semantics

### 2.1 Omitted NLL Constants, `constantZeroPoint_`, and `REMOVE_CONSTANT_ZERO_POINT`

A perennial physicist question (FAQ #18, `docs/part4/usefullinks.md:106–107`) is whether Combine exposes the absolute value of $-\ln\mathcal{L}$ before or after a fit. Combine intentionally does **not** evaluate the full negative log-likelihood; instead, `CachingAddNLL::evaluate()` (`src/CachingNLL.cc:595–722`) and `CachingSimNLL::evaluate()` (`src/CachingNLL.cc:1011–1088`) compute a constant-shifted objective for numerical stability (preventing catastrophic cancellation when subtracting large numbers during minimization):

1. **Per-channel extended likelihood (`CachingAddNLL::evaluate()`):** Let $w_i$ be the observed event weights/counts in channel $c$ with total observed weight $W_c = \sum_i w_i$, normalized bin/event shape probabilities $\hat{p}_i(\boldsymbol{\theta}) = s_i(\boldsymbol{\theta}) / S_c(\boldsymbol{\theta})$ (where $s_i$ is the summed weighted PDF/template value and $S_c = \sum_p c_p I_p$ is the normalization sum), and total expected yield $\nu_c(\boldsymbol{\theta})$. Combine computes:
   $$
   \mathrm{NLL}_c^{\text{Combine}}(\boldsymbol{\theta}) = C_0^{(c)} + Z^{(c)} - \sum_{i:\, w_i \neq 0} w_i \ln\left(\frac{s_i(\boldsymbol{\theta})}{S_c(\boldsymbol{\theta})}\right) + \bigl(\nu_c(\boldsymbol{\theta}) - W_c\bigr) - W_c \bigl(\ln \nu_c(\boldsymbol{\theta}) - \ln W_c\bigr) + \sum_{m \in \text{MultiPdf}_c} \Delta_{\text{pen}, m}
   $$
   where $\ln W_c \equiv 0$ when $W_c = 0$ (`src/CachingNLL.cc:706`), $\Delta_{\text{pen},m} = \frac{1}{2} c_{\text{pen}} N_{\text{pars},m}$ is the `RooMultiPdf` discrete-profiling correction (`getCorrection()`), and:
   - $C_0^{(c)} \equiv \texttt{constantZeroPoint\_}$ is initialized inside the `CachingAddNLL` constructor (`src/CachingNLL.cc:383,396`) to $-\mathrm{NLL}_c(\boldsymbol{\theta}_{\text{init}})$ at the initial (pre-fit) workspace state so the initial NLL starts near $0$. Passing `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1` forces $C_0^{(c)} = 0$ (`src/CachingNLL.cc:654`).
   - $Z^{(c)} \equiv \texttt{zeroPoint\_}$ is dynamically set via `setZeroPoint()` (e.g., at the initial point or global minimum during scans to report `nll0` and `deltaNLL`) and reset via `clearZeroPoint()`.
   - Notice that **even with `REMOVE_CONSTANT_ZERO_POINT=1`**, the Stirling/factorial term $\sum_i \ln(w_i!)$ and the bin-wise saturated shift are *not* included identically to a textbook Poisson log-likelihood; the extended total-rate term subtracts $W_c - W_c\ln W_c$ directly (`CachingNLL.cc:706`).

2. **Constraint terms (`CachingSimNLL::evaluate()`):** Fast constraint evaluators strip all parameter-independent normalization constants:
   - `SimpleGaussianConstraint::getLogValFast()` (`interface/SimpleGaussianConstraint.h:23–32`) returns $-\frac{(x-\mu)^2}{2\sigma^2}$ (omitting $-\frac{1}{2}\ln(2\pi\sigma^2)$) and declares `selfNormalized() = true` (PR #1022 in `v10.1.0`) so RooFit's non-`combine` backends also skip normalization integrals.
   - `SimplePoissonConstraint::getLogValFast()` omits $-\ln(n!)$.
   - Consequently, `nll` and `nll0` written by `--saveNLL --X-rtd REMOVE_CONSTANT_ZERO_POINT=1` are comparable **if and only if** the runs share the exact same model structure and observed dataset (`part4/usefullinks.md:107`).
   - In `main`'s new `ChannelSumNLL` (`interface/ChannelSumNLL.h:101`), `clearConstantZeroPoint()` is a no-op because RooFit's native NLL objects do not carry Combine's `constantZeroPoint_` (they use `RooFit::Offset(offset)` instead).

### 2.2 $\mathrm{CL}_s$, $p_\mu$, $1 - p_b$, and Non-Zero Signal Expected Limits (`--signalStrengthForExpected`)

- **Modern LHC Terminology (FAQ #14, `part4/usefullinks.md:98–99`; PR #832 in `v9.1.0`):** Legacy RooStats code used `CLs+b` and `CLb`. Modern Combine documentation and code (since `v9.1.0`) align with PDG 2016 §39.4.2.4 and LHC-HCG (CDS 1379837):
  $$
  p_\mu \equiv P\!\left(q_\mu \ge q_\mu^{\text{obs}} \mid \mu, \hat{\boldsymbol{\theta}}_\mu\right) \quad (\text{legacy } \texttt{CLs+b}), \qquad
  1 - p_b \equiv P\!\left(q_\mu \ge q_\mu^{\text{obs}} \mid 0, \hat{\boldsymbol{\theta}}_0\right) \quad (\text{legacy } \texttt{CLb}),
  $$
  $$
  \mathrm{CL}_s(\mu) = \frac{p_\mu}{1 - p_b}.
  $$
  $\mathrm{CL}_s$ is a modified frequentist exclusion criterion (ratio of $p$-values), **not** a $p$-value itself, designed to prevent excluding signals to which the experiment has no sensitivity (e.g., downward background fluctuations).

- **A-posteriori vs. A-priori Expected Limits (FAQ #3 & #11, `part4/usefullinks.md:75–76, 92–93`):** By default, `-M AsymptoticLimits` and `-M HybridNew --LHCmode LHC-limits` fit the nuisance parameters to the **observed data** under the background-only hypothesis ($\hat{\boldsymbol{\theta}}_0^{\text{obs}}$) before generating the Asimov dataset or frequentist toys (`asimovDatasetWithFit`). Therefore, modifying the observed data *changes the expected limits*. True pre-fit blinding requires `--run blind` or `--noFitAsimov` (or `--bypassFrequentistFit` / pre-fit toys).

- **Expected Limits under $\mu \neq 0$ (`v10.5.1`, PR #1128; `docs/part3/commonstatsmethods.md:95–101`):** Passing `--signalStrengthForExpected mu0` to `-M AsymptoticLimits` generates the expected-limit Asimov dataset at $\mu = \mu_0$ instead of $\mu = 0$ (using $\hat{\boldsymbol{\theta}}_{\mu_0}^{\text{obs}}$ unless `--noFitAsimov` / `--bypassFrequentistFit` is set). Crucially, **the $\mathrm{CL}_s$ denominator remains anchored to the background-only ($\mu = 0$) hypothesis**, so the exclusion rule $\mathrm{CL}_s(\mu) = p_\mu / (1 - p_b) = \alpha$ itself is unchanged—only the distribution of $q_\mu$ under the alternative "expected data" hypothesis shifts to $\mu = \mu_0$. Note that `--signalStrengthForExpected 0` gives identical results to omitting the flag but is slower because `doNonStandardAsimov_` forces regeneration of the Asimov dataset (`src/AsymptoticLimits.cc:95, 793`). Toy-based (`HybridNew`) expected limits for $\mu \neq 0$ are explicitly unsupported (`commonstatsmethods.md:101`).

### 2.3 Zero-Expectation Bins & Gamma (`gmN`) Constraints

- **Why zero expected background breaks likelihoods (FAQ #1, `part4/usefullinks.md:69–72`):** For a Poisson bin with expected count $\nu_i = \mu s_i + b_i$, if $b_i = 0$ and observed data $n_i > 0$, then under the background-only hypothesis $\mu = 0$, $P(n_i \mid 0) = 0$ and $-\ln\mathcal{L} \to +\infty$, making discovery $p$-values and profile-likelihood ratios undefined.
  - Inside `CachingAddNLL::evaluate()` (`src/CachingNLL.cc:656–686`), when $s_i \le 0$ or non-normal: if $w_i = 0$ and $s_i = 0$, Combine silently substitutes `partialSum_[i] = 1.0` (so $0 \ln 1 = 0$); if $w_i > 0$, Combine logs an evaluation error and either returns `9e9` (`fastExit_`) or adds a penalty `-25` when `--X-rtd GENTLE_LEE` is set and $|w_i| < 10^{-2}$.
  - In `main` (commit `5c37300`, 2026-11-02), the Anderson-Darling Goodness-of-Fit statistic explicitly returns $+\infty$ whenever data falls in a bin where the model predicts zero events.
  - **Special regular case (FAQ #1):** When computing *only upper limits* and *all* zero-background bins also have $n_i = 0$, the Poisson likelihood $e^{-\nu_i}$ is completely regular as $b_i \to 0^+$, so replacing $b_i = 0$ by a tiny positive floor gives essentially the same observed and expected limits.
- **Placing an uncertainty on zero yield (FAQ #2, `part4/usefullinks.md:73–74`):** Unlike `lnN` (where $0 \cdot \kappa^\theta \equiv 0$), a Gamma (`gmN`) constraint models a control-region / MC count $N = 0$ with extrapolation factor $\alpha > 0$: the likelihood uses $\mathrm{Poisson}(N=0 \mid \gamma)$ with expected signal-region yield $\alpha \gamma$, which induces a Gamma/Exponential posterior density $\propto e^{-\gamma}$ on $\gamma \ge 0$ (mean $\alpha$, standard deviation $\alpha$ for $N=0$).

### 2.4 Smooth Morphing, Asymmetric Log-Normal, and AD/Clad Numerical Stabilization

1. **Sextic $C^2$ Transition Function (`interface/CombineMathFuncs.h:16–23, 100–131`):** Used uniformly across `AsymPow`, `ProcessNormalization`, `FastVerticalInterpHistPdf2(D2)`, `VerticalInterpPdf` (`quadraticAlgo > 1`), and (as of `main` commit `02a7540`) `CMSHistSum`:
   $$
   h(u) = \begin{cases}
   +1 & u \ge 1, \\
   -1 & u \le -1, \\
   \dfrac{1}{8}\, u \left(3u^4 - 10u^2 + 15\right) & |u| < 1,
   \end{cases}
   $$
   satisfying $h(\pm 1) = \pm 1$, $h'(\pm 1) = 0$, $h''(\pm 1) = 0$.
   - For asymmetric log-normal (`AsymPow` / `ProcessNormalization`), with $u = 2\theta$:
     $$
     \ln\kappa(\theta) = \frac{\ln\kappa_{\text{hi}} - \ln\kappa_{\text{lo}}}{2} + \frac{\ln\kappa_{\text{hi}} + \ln\kappa_{\text{lo}}}{2}\, h(2\theta), \qquad
     f(\theta) = \exp\!\bigl(\theta \ln\kappa(\theta)\bigr).
     $$
     *(Note the sign convention in `CombineMathFuncs.h:115–116`: `logKhi = log(kappaHigh)`, `logKlo = -log(kappaLow)`, so `avg = 0.5*(logKhi + logKlo) = 0.5*(log(kappaHigh) - log(kappaLow))` and `halfdiff = 0.5*(logKhi - logKlo) = 0.5*(log(kappaHigh) + log(kappaLow))`.)*
   - For vertical histogram morphing with $d_{\text{hi}} = h_{\text{up}} - h_0$, $d_{\text{lo}} = h_{\text{dn}} - h_0$, $\text{diff} = d_{\text{hi}} - d_{\text{lo}}$, $\text{sum} = d_{\text{hi}} + d_{\text{lo}}$, and $u = \theta / \text{smoothRegion}$:
     $$
     \Delta h(\theta) = \frac{\theta}{2}\Bigl(\text{diff} + h(u)\,\text{sum}\Bigr),
     $$
     clamped bin-by-bin to $\max(10^{-9}, h_0 + \sum_k \Delta h_k)$ before area renormalization (`CombineMathFuncs.h:44–47`).

2. **`RooPower` Analytical Integral & Clad Custom Reverse-Mode Pullback (`main`, commit `0dd4f49`, `interface/CombineMathFuncs.h:470–537`):**
   - For $f(x; c) = x^c$ on $[x_{\min}, x_{\max}]$, letting $t = c + 1$:
     $$
     I(x_{\min}, x_{\max}, c) = \int_{x_{\min}}^{x_{\max}} x^c\,dx =
     \begin{cases}
     x_{\max} - x_{\min} & c = 0, \\
     \ln x_{\max} - \ln x_{\min} & t = 0, \\
     x_{\max}^t / t & x_{\min} = 0,\; t > 0, \\
     e^{t \ln x_{\min}} \dfrac{\operatorname{expm1}\!\bigl(t \ln(x_{\max}/x_{\min})\bigr)}{t} & |t| < 10^{-4}, \\
     \dfrac{x_{\max}^t - x_{\min}^t}{t} & \text{otherwise.}
     \end{cases}
     $$
   - Differentiating $I$ directly via AD produces a catastrophic $1/t^2$ cancellation at $c = -1$ ($t \to 0$). Combine supplies a custom Clad pullback `clad::custom_derivatives::RooFit::Detail::MathFuncs::powerIntegral_pullback` using:
     $$
     \frac{\partial I}{\partial c} = (\ln x_{\max})^2\,\phi(t\ln x_{\max}) - (\ln x_{\min})^2\,\phi(t\ln x_{\min}),
     $$
     where $\phi(z) = \frac{d}{dz}\!\left(\frac{e^z - 1}{z}\right) = \frac{z e^z - \operatorname{expm1}(z)}{z^2}$, evaluated for $|z| < 10^{-2}$ by the 4th-order Taylor series:
     $$
     \phi(z) = \frac{1}{2} + \frac{z}{3} + \frac{z^2}{8} + \frac{z^3}{30} + \frac{z^4}{144},
     $$
     and $\frac{\partial I}{\partial x_{\min}} = -x_{\min}^c$, $\frac{\partial I}{\partial x_{\max}} = +x_{\max}^c$.

3. **`RooDoubleCBFast` Tail Integral Stabilization (`v11.1.0`, PR #1253):** Rearranged left/right power-law tail integral evaluation to eliminate numerical instability as tail exponents $n_1 \to 1$ or $n_2 \to 1$ (same logarithmic limit $\int y^{-n} dy \to \ln y$).

4. **Analytical Barlow-Beeston Evaluation Ordering (`v10.4.1`, PR #1137):** Previously, Barlow-Beeston analytic minimization could lag behind PDF/constraint evaluations inside `CachingAddNLL`/`CachingSimNLL`. Since `v10.4.1`, `runAnalyticBarlowBeeston()` executes **as the very first operation** in both `CachingSimNLL::evaluate()` (`src/CachingNLL.cc:1024–1030`, skipping masked channels) and `CachingAddNLL::evaluate()` (`src/CachingNLL.cc:602`), ensuring all per-bin $\beta_i$ nuisances are at their exact closed-form conditional minima before any PDF or constraint reads them.

### 2.5 `HybridNew` Convergence Semantics Change (`v11.1.0` vs. `main`)

Up to and including `v11.1.0` (`src/HybridNew.cc:56–57, 431, 488, 512, 518, 587`), `HybridNew` used **OR** termination with defaults `rAbsAcc = 0.1`, `rRelAcc = 0.05`:
$$
\text{Converged}_{\le \text{v11.1.0}} \iff \Delta r < \max\!\bigl(\texttt{rAbsAcc},\; \texttt{rRelAcc}\cdot r\bigr).
$$
For any limit $r \ll 1$ (e.g., $r = 0.2$), $\max(0.1, 0.05 \times 0.2) = 0.1$, causing `HybridNew` to stop at **50% relative error** instead of the intended 5%!

In `main` (commit `684754e`, 2026-08-31; docs `ed1b39f`, `v11_to_main_docs.diff:145`), Combine switches to **AND** termination with defaults `rAbsAcc = 0` (off), `rRelAcc = 0.05`:
$$
\text{Converged}_{\text{main}} \iff \bigl(\texttt{rAbsAcc} = 0 \lor \Delta r < \texttt{rAbsAcc}\bigr) \;\land\; \bigl(\texttt{rRelAcc} = 0 \lor \Delta r < \texttt{rRelAcc}\cdot |r|\bigr).
$$
Setting either tolerance to `0` disables that requirement; setting both to `0` or either $< 0$ throws `std::invalid_argument` (`src/HybridNew.cc:348–352`).

### 2.6 STXS-to-EFT Parameterisation Models (`main`, `docs/part2/hstxsmodels.md`)

- **HEL (Higgs Effective Lagrangian, Stages 0 / 1 / 1.1 / Combined):** Scales STXS production bins and partial decay widths ($\sigma_i / \sigma_i^{\text{SM}}$, $\Gamma_f / \Gamma_f^{\text{SM}}$, $\Gamma_{\text{tot}} / \Gamma_{\text{tot}}^{\text{SM}}$) as polynomials in dimension-6 Wilson coefficients rescaled by powers of 10 encoded in POI suffixes (e.g., `_x05` $= 10^{-5}$, `_x04` $= 10^{-4}$, `_x02` $= 10^{-2}$, `_x01` $= 10^{-1}$). `cWW` and `cB` are reparameterised via `cWWMinuscB_x02` (floating by default) and `cWWPluscB_x02` (fixed to 0 by default).
- **SMEFT Stage 1.2 (`STXStoSMEFTModel.py`):** Uses interference (linear) + quadratic scaling of production and decay:
  - By default builds separate production, partial-width, and total-width scaling functions ($\frac{\sigma_i(\mathbf{c})}{\sigma_i^{\text{SM}}}\cdot\frac{\Gamma_f(\mathbf{c})/\Gamma_f^{\text{SM}}}{\Gamma_{\text{tot}}(\mathbf{c})/\Gamma_{\text{tot}}^{\text{SM}}}$) along with *both* regular linear+quadratic POIs and `l`-prefixed linear-only POIs (`--PO linear_only=1` or `--PO linquad_only=1` builds only one set).
  - `--PO expand_equations=1` replaces the rational ratio with a Taylor expansion of $\sigma_i \cdot \mathrm{BR}_f$.
  - `--PO eigenvalueThreshold=value` (default `-1`, no filtering) filters out eigen-directions below the threshold.
  - Rescaling exponents in `pois.yaml` append `XE<k>` (positive exponent) or `XEm<k>` (negative exponent) to POI names. Both HEL and SMEFT parameterisations assume $m_H = 125\text{ GeV}$ (floating via `higgsMassRange=x,y` emits a warning).

### 2.7 Post-Fit Uncertainties $> 1$, One-Sided Impacts, and Correlated Nuisances

- **Post-fit $\sigma(\hat{\theta}) > 1$ (FAQ #10, `part4/usefullinks.md:90–91`):** Under a unit Gaussian prior $\mathcal{N}(0, 1)$, exact quadratic information adds positively ($I_{\text{post}} = I_{\text{data}} + 1 \ge 1 \implies \sigma_{\text{post}} \le 1$). Observing $\sigma_{\text{post}} > 1$ in `FitDiagnostics` indicates non-quadratic NLL curvature, a local saddle/boundary artifact, or inaccurate HESSE finite differences; physicists are directed to check `--minos all` (profile crossings at $-2\Delta\ln\mathcal{L} = 1$) or run a direct 1D `MultiDimFit` scan with `--poi <nuis>`.
- **One-sided impacts (FAQ #15, `part4/usefullinks.md:100–101`):** Legitimate when (a) evaluating impacts at a hard POI boundary (e.g., $\hat{r} = 0$ with $r \ge 0$), or (b) a nuisance controls a symmetric resolution/mass-peak parameter whose shift in either direction degrades fit quality in the same direction. Otherwise, one-sided impacts typically diagnose a malformed shape systematic where both `Up` and `Down` histograms shift the yield in the same direction (caught by `ValidateDatacards.py`).
- **Partially correlated nuisances (FAQ #12, `part4/usefullinks.md:94–95`):** Combine's likelihood assumes all named systematic sources are orthogonal (0% or 100% correlated). Known correlation matrices $\mathbf{C}$ must be pre-diagonalized by eigendecomposition outside Combine, or split into correlated + uncorrelated sub-components using `combineTool` (issue #503).

---

## 3. Mechanics, Syntax, CLI & Architecture

### 3.1 Evolutionary Arc of CMS Combine (`v3`–`v8` Context $\to$ `v9`–`v11.1.0`–`main`)

Combine adopted [Semantic Versioning 2.0.0](https://semver.org/) starting at **`v9.0.0`** (`docs/index.md:24`). Earlier tags (`V03`–`v8`) were coupled to specific CMSSW/OS release cycles and are summarized briefly for historical context, followed by the modern trajectory.

| Release | Date | Target CMSSW / ROOT / OS | Key Architectural, CLI, and Ecosystem Milestones |
|---|---|---|---|
| `V03-04-01` – `v6.0.0` | 2013–2015 | `CMSSW_6_1` / `7_1_5` / `7_4_X` (SLC5/SLC6, ROOT 5 $\to$ ROOT 6) | Early LHC Run 1 & Moriond 2016 combinations; ATLAS combination PDFs; first ROOT 6 port (`v6.0.0`). |
| `v7.0.13` | 2019-04-12 | `CMSSW_8_1_X` (SLC6/CC7, ROOT 6.06) | Full-string matching enforced for `nuisance edit`; `--freezeWithAttributes`; YR4 SM Higgs XS/BR tables (`HIG-17-031`); experimental **`--X-rtd FAST_VERTICAL_MORPH`** for `autoMCStats` (`CMSHistFunc`/`CMSHistSum`). |
| `v8.0.0` – `v8.2.0` | 2019-04 – 2020-04 | `CMSSW_10_2_X` (CC7, Py2) | **Major CLI cleanup:** Removed **`-S 0`** (replaced by `--freezeParameters allConstrainedNuisances`, superseding `--freezeParameters all`); removed old method aliases **`MaxLikelihoodFit`**, **`Asymptotic`**, **`ProfileLikelihood`** (must use `FitDiagnostics`, `AsymptoticLimits`, `Significance`); mkdocs documentation site; unfolding regularization constraints; `v8.1.0` (`HIG-19-005`) added discrete minimization speedups (`MINIMIZER_freezeDisassociatedParams`, `MINIMIZER_multiMin_hideConstants`, `MINIMIZER_multiMin_maskConstraints`, `MINIMIZER_multiMin_maskChannels=1|2`, `MINIMIZER_skipDiscreteIterations`) and `text2workspace.py --just-check-physics-model`. |
| `v9.0.0` – `v9.2.1` | 2023-01 – 2024-04 | `CMSSW_11_3_4` (SLC7, ROOT 6.22–6.26, Py2+Py3) | **SemVer adopted; `main` becomes primary dev branch.** Full Python 3 compatibility; `RooParametricHist2D`; pandas DataFrame shapes; simplified likelihood tools; `v9.1.0` renamed `CLs+b`/`CLb` $\to$ $p_\mu$/$p_b$, separated `combine --dataset` from `text2workspace`, added `RooUniform` option for `flatParam`; `v9.2.0` added `STXStoSMEFT`, accelerated interference models, new `CombineLogger`, regex `--floatNuisances`, random POI starts, Docker images, `What Combine Does` conceptual docs, `CAT-23-001` paper datacards; `v9.2.1` switched to **ordered collections** so workspace nuisance ordering became deterministic! |
| **`v10.0.0`** – `v10.0.2` | 2024-06 – 2024-07 | `CMSSW_14_1_0_pre4` (**EL9**, **ROOT $\ge$ 6.30/07**, Py3) | **EL9 + ROOT 6.30 transition.** Merged **`combineTool.py`** (job submission, impacts, plotting) from `CombineHarvester` directly into Combine (PR #902, #970); ATLAS `StatAnalysis` CMake support (`-DMODIFY_ROOTMAP`); updated Feldman-Cousins logic; approx impacts docs; `shapeN` + `CMSHistFunc`/`CMSHistSum` fixes; `check_inf_parameters` segfault fix (`v10.0.1`). |
| `v10.1.0` | 2025-02-14 | ROOT 6.32.06 CI | **First NLL backend infrastructure:** Global `Combine::nllBackend()` + `--nllbackend` CLI option in `FitterAlgoBase` (PR #1018, #1028); factored math into `CombineMathFuncs.h` (PR #1017); `SimpleGaussianConstraint::selfNormalized() = true`; flat priors for shape params (`shapeU`); `--fromfile <csv>` for `MultiDimFit`; removed PROOF from `HybridNew`; deprecated Py2; replaced Mambaforge with Miniforge3. |
| `v10.2.0` – `v10.2.1` | 2025-04 – 2025-05 | ROOT $\ge$ 6.32 | **First RooFit AD integration** (PR #1019, experimental); optional VDT (`-DUSE_VDT=FALSE`, PR #1046); removed deprecated RooStats `HLFactory`; reduced Boost usage; `CMSHistErrorPropagator` ROOT $\ge$ 6.32 fix; `pyupgrade --py38-plus`; `clang-format` & `clang-tidy` CI; PAGs FAQ additions & zero-event docs (`v10.2.1`). |
| `v10.3.0` – **`v10.3.1`** *(combine-fit v0.3.2 oracle)* | 2025-10-31 – 2025-11-05 | ROOT 6.32 / 6.36.02 / master (LCG CVMFS) | **Dropped Python 2 & ROOT 6.22**; removed `SequentialMinimizer`; migrated standalone/Conda builds to **CMake** (deleted old Conda Makefiles); Apple Silicon (M1/M2) SSE3 fix; codegen gated to **ROOT 6.36+** (PR #1160); added `VerticalInterpPdf` codegen (PR #1060); added in-browser Datacard/Covariance viewers (`part6`); `CMSHistFunc` `shapeN` fix; CTest + reference-comparison suite; CI comparing `--nllbackend codegen` vs default. |
| `v10.3.2` – `v10.6.1` | 2025-11 – 2026-07 | ROOT 6.34–6.36 / CMSSW 16 CI | `CombineUtils::combineCreateNLL` Python binding (`v10.3.3`); **pre-eval analytical Barlow-Beeston** (`v10.4.1`, PR #1137); non-uniform binning for `FastVerticalInterpHistPdf2` codegen (`v10.4.1`); CVMFS Apptainer container + `combine_env.sh` (`v10.4.1`); `--pickToy` (`v10.5.0`); **`--signalStrengthForExpected`** (`v10.5.1`, PR #1128); **out-of-range `--setParameters` throws `runtime_error`** (`v10.5.1`, PR #1209); `ProcessNormalization::doEval()` (`v10.5.1`); `RooParametricHist` codegen (`v10.5.1`); `CascadeMinimizer::minos()` return-code fix (`v10.5.1`); `debugChains.py` (`v10.5.1`); drop unused systematic lines (`v10.6.0`, PR #1238); `combineCards.py --keyword-value` (`v10.6.0`); macOS `combineTool.py` `__main__` guard (`v10.6.0`); replaced `RooRealVar::removeRange()` (`v10.6.1`, PR #1243); **Pixi (`pixi.toml`)** & **Combine AI Agent (`combagent`)** (`v10.6.1`). |
| **`v11.0.0`** | 2026-07-24 | **`CMSSW_16_0_0` (ROOT 6.36.07)** | **Major release bump to CMSSW 16 / ROOT 6.36.07** (PR #1262); added `pandas` to `pixi.toml` (fixing `AsymptoticLimits` crash under Pixi) + Pixi CI tests. |
| **`v11.1.0`** *(current release)* | 2026-09-28 | `CMSSW_16_0_0` (ROOT 6.36.07) | **YR5** SM Higgs XS/BR update (PR #1255); **`RooBernsteinFast` schema evolution** inheriting from `RooBernstein` (PR #1250); **`RooDoubleCBFast` tail integral stability near $n_1, n_2 \approx 1$** (PR #1253); discrete profiling algorithm docs (PR #1268); CERN AI Gateway (`aigw`) docs update; ROOT master cache-removal fixes (PR #1269); disable `USE_VDT` on `dev3/latest`; force SCRAM `python3`; CRAB docs update. |
| **`main`** *(post-`v11.1.0`, through 2026-11-11)* | 2026-09-29 – 2026-11-11 | ROOT 6.36–6.40 (`LCG_110`, ROOT 6.40.02/04) & master | **`ChannelSumNLL`** (channel masking + codegen gradients + per-channel NLLs on RooFit backends, opt-out `SIMNLL_ROOFIT_MONOLITHIC`); **`HybridNew` AND-convergence breaking change** (`rAbsAcc=0`, `rRelAcc=0.05`); **`RooPower` codegen + Clad pullback**; **`RooDoubleCBFast` schema evolution** deriving from `RooCrystalBall` (ROOT $\ge$ 6.38.02); `libRooFitCodegen` preloading; `FitDiagnostics` flat-constraint prefit fix + `nuisances_prefit_res` docs; **`hstxsmodels.md`** (STXS-to-EFT/SMEFT docs) & **`shapeU`** docs; `CMSHistSumWrapper` + analytic integrals + Poisson template fix; variable-binning density fix; KS/AD GoF named-branch & $\infty$ fixes; vertical-morphing workspace-copy sentry fix; stop stripping `_prod` in bin-by-bin names; `leeFromUpcrossings.py` fixes. |

### 3.2 Explicit Delta Summary: `v10.3.1` (Oracle) $\to$ `v11.1.0` $\to$ `main`

Because `combine-fit` `v0.3.2` was validated against Combine `v10.3.1` (2025-11-05), the following changes represent the **exact oracle drift** accumulated between `v10.3.1` and modern Combine (`v11.1.0` + `main`):

1. **Breaking / Behavioral CLI & Fit Changes:**
   - **Out-of-range `--setParameters` now aborts (`v10.5.1`, PR #1209):** Previously (`v10.3.1`), `RooRealVar::setVal()` silently clamped values outside `[min, max]`. Now `utils::setModelParameters()` (`src/utils.cc:805–810`) throws `std::runtime_error("Parameter <name> value <val> is outside its range [min, max]. Use --rMin/--rMax or --setParameterRanges to adjust the range.")`.
   - **`HybridNew` convergence rule & default (`main`, commit `684754e`):** Default `rAbsAcc` changed from `0.1` to `0.0` (disabled), and termination switched from OR ($\Delta r < \max$) to AND ($\Delta r < \text{rAbsAcc}$ AND $\Delta r / |r| < \text{rRelAcc}$), throwing if both are `0` or either is `< 0`.
   - **Unused systematics dropped automatically (`v10.6.0`, PR #1238):** Systematic lines affecting no channel/process are dropped.
   - **`FitDiagnostics` pre-fit nuisance fit on flat-constraint models (`main`, commits `1b40285`, `6983f28`):** Now explicitly forces the `"combine"` backend for the constraint-only pre-fit (even when `--nllbackend` is `cpu`/`codegen`), skips models with no non-flat constraints, leaves flat-constraint parameters (`lnU`, `shapeU`, `unif`) with no pre-fit uncertainty in `nuisances_prefit`, and officially documents `nuisances_prefit_res`.
   - **`RooRealVar::removeRange()` replaced (`v10.6.1`, PR #1243):** `FitterAlgoBase::optimizeBounds` and `utils::setModelParameterRanges` now call `removeMin()` + `removeMax()` (required for ROOT 6.36+ where `removeRange()` removes named ranges differently).
   - **`AsymptoticLimits` fixes (`v10.5.1` PR #1128, #1215; `main` `da79bd4`):** Added `--signalStrengthForExpected <mu0>`, fixed a `sqrt` call bug in `AsymptoticLimits.cc`, and stopped loading stale `r` values (`da79bd4`).
   - **`CascadeMinimizer::minos()` return code fixed (`v10.5.1`, PR #1226)** and minimizer forced to rebuild on final floating pass for non-`combine` backends (`main`, `f5895f9`).
   - **New CLI / script options:** `--pickToy <N>` in `Combine.cc` (`v10.5.0`, PR #1200); `combineCards.py --keyword-value KEY=VAL` (`v10.6.0`, PR #1245); `debugChains.py` for MCMC diagnostics (`v10.5.1`, PR #1236).
2. **Shape, `autoMCStats`, and GoF Numerical Fixes:**
   - **Analytical Barlow-Beeston moved *before* evaluation (`v10.4.1`, PR #1137)** in `CachingAddNLL`/`CachingSimNLL`.
   - **`CMSHistSum` / `CMSHistFunc` fixes (`main`):** Added `CMSHistSumWrapper`, analytic integrals for both `CMSHistFuncWrapper` and `CMSHistSumWrapper`, fixed `CMSHistSum` to use the final process template for Poisson bin shifts (`8a183a8`), stopped stripping `_prod` from process names in bin-by-bin uncertainties (`0c1c611`), and requested densities from `createHistogram` for variable binning in Asimov/template caches (`ea37fee`).
   - **Vertical morphing after workspace copy (`main`, `960061b`, `8c96306`):** Rebuilds morphing sentry after server redirection so copied workspaces still track nuisances.
   - **Goodness-of-Fit KS/AD (`main`, `53243d9`, `5c37300`, `f5ea81a`):** Categories matched by name rather than index order; AD returns $+\infty$ on data in zero-prediction bins; observed GoF printed to 3 significant digits.
   - **Empty data histograms checked in `ShapeTools.py` (`main`, `4d199a0`).**
   - **`RooDoubleCBFast` tail integral near $n_{1,2} \approx 1$ (`v11.1.0`, PR #1253)** and **`RooPower` integral near $c \approx -1$ (`main`, `0dd4f49`).**
3. **Platform, Packaging & Models:**
   - `CMSSW_16_0_0` / ROOT `6.36.07` (`v11.0.0`) + ROOT `6.40` CI (`main`); Pixi packaging (`v10.6.1`/`v11.0.0`); CVMFS Apptainer + `combine_env.sh` (`v10.4.1`); YR5 Higgs tables (`v11.1.0`); STXS-to-HEL/SMEFT & `shapeU` docs (`main`); `combagent` AI assistant (`v10.6.1`–`v11.1.0`).

### 3.3 ROOT/RooFit Evaluation Backends & Clad Automatic Differentiation Deep-Dive

#### Architecture of `combineCreateNLL()` and `--nllbackend`

Starting in `v10.1.0`–`v10.2.0` and maturing through `v11.1.0` and `main`, Combine funnels all NLL construction through `combineCreateNLL()` (`src/Combine.cc:1235–1328` on `main`, exposed to Python via `CombineUtils::combineCreateNLL` since `v10.3.3`):

- **CLI selection:** `--nllbackend <choice>` is registered **exclusively in `FitterAlgoBase`** (`src/FitterAlgoBase.cc:89, 108–112`, marked `"DEBUG OPTION, DO NOT USE!"`), making it available only to `FitDiagnostics`, `MultiDimFit`, and `ChannelCompatibilityCheck`—**not** `AsymptoticLimits`, `Significance`, `GoodnessOfFit`, or `HybridNew`.
- **Supported backend strings:**
  - `combine` *(default)*: Uses Combine's hand-optimized `RooSimultaneousOpt::createNLL()` $\to$ `CachingSimNLL` / `CachingAddNLL` (AVX/VDT vectorized loops, fast Gaussian/Poisson constraints, analytic Barlow-Beeston profiling, channel masking, discrete profiling).
  - `legacy`: RooFit's pre-6.30 scalar tree-walk NLL evaluator.
  - `cpu`: RooFit's vectorized CPU batch computation-graph evaluator (`RooFit::Evaluator`, ROOT $\ge$ 6.30, calling `doEval(RooFit::EvalContext&)` where implemented).
  - `codegen`: RooFit's code-squashing + JIT compilation + **Clad reverse-mode Automatic Differentiation** backend (`RooFit::Experimental::RooFuncWrapper`, gated to **ROOT $\ge$ 6.36** in `src/CombineCodegenImpl.cxx:5` per PR #1160). Generates a flattened C++ function for the NLL, compiles it via Cling, and invokes Clad to synthesize exact analytic gradients $\nabla_{\boldsymbol{\theta}}\mathrm{NLL}$ in a single reverse pass.
  - `codegen_no_grad`: Supported internally in `Combine.cc:1302` and `scripts/fitRooFitAD.py`, **rejected** by `FitterAlgoBase`'s CLI allowlist (`{"combine", "legacy", "cpu", "codegen"}`).
- **JIT / Cling Initialization (`src/Combine.cc:1302–1311`):** On first `codegen`/`codegen_no_grad` call, Combine injects `#include <HiggsAnalysis/CombinedLimit/interface/CombineMathFuncs.h>` into Cling and (on `main`, commit `6c543b6`, ROOT $\ge$ 6.36) preloads `gSystem->Load("libRooFitCodegen")` to prevent Cling from crawling every library on `LD_LIBRARY_PATH` (a severe latency cliff on cold CVMFS caches).
- **Per-Channel `ChannelSumNLL` Architecture (`main`, commit `cf375fc`, `interface/ChannelSumNLL.h`):** In `v11.1.0`, non-`combine` backends passed directly through `RooSimultaneousOpt::createNLLPassthrough(...)`, creating a single monolithic RooFit NLL that broke Combine's discrete-profiling channel masking and `RooSimultaneousOpt::extraConstraints`. On `main`, `combineCreateNLL()` now wraps non-`combine` `RooSimultaneousOpt` models in `cacheutils::ChannelSumNLL` by default (opt-out via `--X-rtd SIMNLL_ROOFIT_MONOLITHIC=1`), which:
  1. Factorizes and deduplicates constraints across channels (including `extraConstraints` and honoring `ignoreConstraint` attributes) into a dedicated never-masked constraint-only NLL using a dummy 1-entry `RooUniform` observable (`ChannelSumNLL.cc:143–160`).
  2. Creates one independent RooFit NLL per channel with private `RooCategory` clones synchronized before every `evaluate()`/`gradient()` call (working around `RooFit::Evaluator` storing per-node data tokens that forbid sharing a `RooCategory` across multiple evaluators).
  3. Adds `RooMultiPdf::getCorrection()` penalties per channel and sums analytic gradients across unmasked terms using Kahan summation (`ROOT::Math::KahanSum`) when **all** terms report `hasGradient() == true`.
  4. Explicitly throws `std::runtime_error` on any discrete `RooAbsCategory` parameter when `ROOT < 6.38` (`Combine.cc:1276–1294`), because earlier `RooFit::Evaluator` silently froze category indices.

#### Class-by-Class AD / Codegen Evolution: Oct 2024 Notes (`root_ad_development_notes.md`) vs. `v11.1.0` & `main`

`docs/root_ad_development_notes.md` is an **historical developer log from October 2024** (`CMSSW_14_2_0_pre2_ROOT632`, ROOT `6.32.06`, branch `roofit_ad_ichep_2024_63206_comp`, tested via `scripts/fitRooFitAD.py`). Cross-checking it against `CombineCodegenImpl.cxx`, `ProcessNormalization.cc`, `RooBernsteinFast.h`, `RooDoubleCBFast.h`, `ChannelSumNLL.cc`, `test/testCreateNLL.cxx`, and `.github/workflows/development-tests-ci.yml` reveals exactly what was solved and what still blocks AD today:

| Combine / RooFit Class or Feature | Oct 2024 Status (`root_ad_development_notes.md`, ROOT 6.32.06) | `v11.1.0` / `main` Status (ROOT 6.36–6.40) | Technical Mechanism & Remaining Limitations |
|---|---|---|---|
| `AsymPow` | Supported via early AD branch | **Supported (`codegen`)** | `codegenImpl` $\to$ `MathFuncs::asymPow` (`CombineCodegenImpl.cxx:19`). No `doEval()` override. |
| `ProcessNormalization` | Supported via early AD branch | **Supported (`cpu` + `codegen`)** | Only Combine class with `doEval(EvalContext&)` (`v10.5.1`, PR #1221) + `codegenImpl` (`CombineCodegenImpl.cxx:24`). |
| `FastVerticalInterpHistPdf2` | Worked only for uniform binning | **Supported (`codegen`, uniform & non-uniform)** | Non-uniform binary search `rawBinNumber` added in `v10.4.1` (PR #1188). Throws if `smoothAlgo() < 0` (`CombineCodegenImpl.cxx:49`). |
| `FastVerticalInterpHistPdf2D2` | Uniform only | **Partial / BUGGY (`codegen`)** | Throws if `smoothAlgo() < 0` or `!conditional()`. **Contains two live indexing bugs for non-square 2D grids** (`CombineCodegenImpl.cxx:147`, `CombineMathFuncs.h:77–78`; see §4.2). |
| `VerticalInterpPdf` (`RooHistPdf` cards) | **BLOCKED**: `"An analytical integral function for class 'VerticalInterpPdf' has not yet been implemented."` | **RESOLVED (`v10.3.0`, PR #1060)** | Implements both `codegenImpl` and `codegenIntegralImpl` (`CombineCodegenImpl.cxx:237, 280`). |
| `RooParametricHist` | **BLOCKED**: `RooHistPdf::weight` non-uniform binning error (`"Code Squashing currently only supports uniformly binned cases"`) | **RESOLVED (`v10.5.1`, PR #1217)** | Implements both `codegenImpl` and `codegenIntegralImpl` (`CombineCodegenImpl.cxx:249, 295`). `RooParametricHist2D` still lacks `codegenImpl`. |
| `RooPower` | Unsupported | **RESOLVED (`main`, `0dd4f49`)** | `codegenImpl`, `codegenIntegralImpl`, and custom Clad pullback `powerIntegral_pullback` avoiding $1/(c+1)^2$ divergence. |
| `RooBernsteinFast<N>` | Unsupported custom PDF | **RESOLVED (`v11.1.0`, PR #1250)** | Schema-evolved to inherit from `RooBernstein` (v1 $\to$ v2 via `ioStreamerPass2`), inheriting ROOT's `cpu` and `codegen` AD automatically. |
| `RooDoubleCBFast` | Unsupported custom PDF | **RESOLVED on ROOT $\ge$ 6.38.02 (`main`, PR #1235)** | Schema-evolved to inherit from `RooCrystalBall` once ROOT removed `final`; stays standalone (no AD) on ROOT $< 6.38.02$ (including `CMSSW_16_0_0` / ROOT `6.36.07`!). |
| `SimpleGaussianConstraint` / `SimplePoissonConstraint` | `TMath::LnGamma` Clad warning $\to$ numerical diff fallback | **Partial (`codegen`)** | `SimpleGaussianConstraint` inherits `RooGaussian` + `selfNormalized()=true` (`v10.1.0`). Poisson `LnGamma` triggered Clad fallback to numerical differentiation (`-DCLAD_NO_NUM_DIFF` note in `root_ad_development_notes.md:72–78`) on ROOT 6.32. |
| **`autoMCStats` (`RooRealSumPdf`, `CMSHistFunc`, `CMSHistSum`, `CMSHistErrorPropagator`)** | **BLOCKED**: `"An analytical integral function for class 'RooRealSumPdf' has not yet been implemented."` | **STILL BLOCKED for `codegen`!** (`cpu` passes) | Neither `CMSHistFunc`, `CMSHistSum`, `CMSHistErrorPropagator`, nor their wrappers implement `codegenImpl` or `doEval()`. Confirmed in `test/testCreateNLL.cxx:382–385`: `Cpu_AnalyticOn/Off` **ExpectPass**, while `Codegen_AnalyticOn` and `Codegen_AnalyticOff` are explicitly **`ExpectFail`**! Furthermore, analytical Barlow-Beeston profiling only exists in `CachingAddNLL`/`CachingSimNLL`. |
| **`RooMultiPdf` (Discrete Profiling)** | **BLOCKED**: `"input param expected to be of type RooAbsReal"` (`RooCategory` rejected) | **Gated to ROOT $\ge$ 6.38 (`main`)** | `Combine.cc:1276–1294` throws hard error for ROOT $< 6.38$ (`cpu` and `codegen`). On ROOT $\ge$ 6.38, `ChannelSumNLL` clones categories and adds `getCorrection()` penalties (`test_nll_backend_consistency.py:180–204`). |
| **Channel Masking** | **BLOCKED**: hardcoded inside `CachingNLL.cc` | **RESOLVED for discrete masking (`main`, `cf375fc`)** | `ChannelSumNLL` supports `setMaskNonDiscreteChannels()` and sums gradients of unmasked terms; `RooSimultaneousOpt` user channel masks (`mask_<ch>`) are still NOT handled inside `ChannelSumNLL` (verified: `ChannelSumNLL.h` has no `setChannelMasks`!). |
| **Other custom physics PDFs** (`CMSInterferenceFunc`, `RooSplineND`, `RooEFTScalingFunction`, `HZZ4L_*`, `RooCB`, `RooChebyshevPDF`, etc.) | Unsupported | **STILL BLOCKED for `codegen`** | None have `codegenImpl` overloads in `CombineCodegenImpl.h` (only 7 classes total are registered). |

**Speedups & Limitations Assessment:** No benchmark speedup numbers are reported inside the assigned docs (`root_ad_development_notes.md` is purely a pass/fail diagnostic log, and `development-tests-ci.yml` compares numerical agreement within `tol = 1e-3` on POI/deltaNLL via `test/codegen/compare_codegen.py`—skipping `fitDiagnosticsTest`!). Fundamentally, RooFit's `codegen` backend pays a nontrivial **Cling/Clad JIT compilation startup tax** (compounded on CVMFS before commit `6c543b6`'s `libRooFitCodegen` preload) and **cannot yet compile modern CMS binned shape analyses** that use `autoMCStats` / `CMSHistFunc` / `CMSHistSum`, which represent the vast majority of CMS Run 2/3 datacards. Even `FitDiagnostics`'s own pre-fit nuisance fit must forcibly revert to `"combine"` (`FitDiagnostics.cc:258–262`). Consequently, `Combine.cc:1271–1273` still emits: `"WARNING! You set the NLL evaluation backend to ... This code path is not validated. Please don't use it for production!"`

### 3.4 Performance Tuning & `--X-rtd` Runtime Defines Inventory

Combine defaults 16 runtime defines in `bin/combine.cpp:318–336` (overridable via `--X-rtd NAME=VAL`, parsed with C `atoi`, bare `--X-rtd NAME` sets `1`):

| Runtime Define (`--X-rtd`) | Default (`combine.cpp`) | Scope / Effect & Historical Context |
|---|---|---|
| `OPTIMIZE_BOUNDS` | `1` | Removes Gaussian nuisance parameter bounds (`[-7, 7]` / `[-4, 4]`) during `FitDiagnostics`/`MultiDimFit` fits (`FitterAlgoBase::optimizeBounds`). |
| `ADDNLL_RECURSIVE` | `1` | Recursive factorization of nested `RooAddPdf`/`RooProdPdf` inside `CachingAddNLL`. |
| `ADDNLL_GAUSSNLL`, `ADDNLL_HISTNLL`, `ADDNLL_PRODNLL`, `ADDNLL_HFNLL`, `ADDNLL_HISTFUNCNLL` | `1` | Enables specialized vectorized evaluators in `CachingNLL` for Gaussians, histograms, products, HistFactory, and `CMSHistFunc`. |
| `ADDNLL_CBNLL` | `1` | Vectorized `RooCBShape` evaluator (`VectorizedCB.cc`). **Gotcha (FAQ #7, issue #347):** throws if observable isn't named `m` or fails optimization—disable with `--X-rtd ADDNLL_CBNLL=0`. |
| `ADDNLL_ROOREALSUM_FACTOR`, `_NONORM`, `_BASICINT`, `_KEEPZEROS`, `_CHEAPPROD` | `1` | Optimizations for `RooRealSumPdf` (HistFactory & `autoMCStats` binned templates). Turning off `_BASICINT=0` or `_KEEPZEROS=0` breaks analytic Barlow-Beeston on cards with zero-weight bins. |
| `TMCSO_AdaptivePseudoAsimov` | `1` | Adaptive pseudo-Asimov dataset optimization in `ToyMCSamplerOpt`. |
| `MINIMIZER_optimizeConst` | `2` | RooFit constant-term optimization level for bare RooFit likelihoods (`--optimizeSimPdf=0`). |
| `MINIMIZER_rooFitOffset` | `1` | Enables RooFit NLL offsetting. |
| `FAST_VERTICAL_MORPH` | `0` | Added in `v7.0.13` (`releaseNotes.md:18`); calls `CMSHistFunc::EnableFastVertical()` and `CMSHistSum::EnableFastVertical()` (`Combine.cc:854–857`) for faster vertical template morphing with `autoMCStats`. Still opt-in (used in CI `development-tests-ci.yml:168`). |
| `REMOVE_CONSTANT_ZERO_POINT` | `0` | Disables `constantZeroPoint_` subtraction in `CachingAddNLL::evaluate()` (`CachingNLL.cc:654`). Required alongside `--saveNLL` to compare NLLs across identical-model/data runs (FAQ #18). |
| `MINIMIZER_freezeDisassociatedParams` | `0` | Added in `v8.1.0` (`HIG-19-005`). Freezes parameters unassociated with currently active `RooMultiPdf` sub-PDFs during discrete minimization. |
| `MINIMIZER_multiMin_hideConstants` | `0` | `v8.1.0`: Hides constant NLL terms when recreating minimizer during discrete profiling. |
| `MINIMIZER_multiMin_maskConstraints` | `0` | `v8.1.0`: Hides constraint terms during discrete profiling iterations. |
| `MINIMIZER_multiMin_maskChannels=<1\|2>` | `0` | `v8.1.0`: Requires `MINIMIZER_freezeDisassociatedParams`. `1` keeps all discrete-profiling channels unmasked; `2` keeps only the single channel currently being index-scanned unmasked (only works in `multipleMinimize` mode 0). |
| `MINIMIZER_skipDiscreteIterations` | `0` | `v8.1.0`: Debug-only flag completely skipping discrete minimization iterations (`CascadeMinimizer.cc:521`). |
| `MINIMIZER_no_analytic` | `0` | Disables closed-form analytical Barlow-Beeston profiling, passing bin-wise `autoMCStats` nuisances directly to Minuit (also alters `CascadeMinimizer` reuse/error-level behavior). |
| `SIMNLL_ROOFIT_MONOLITHIC` | `0` | Added in `main` (`cf375fc`, `Combine.cc:1317`): disables `ChannelSumNLL` for non-`combine` backends and reverts to monolithic `RooSimultaneousOpt::createNLLPassthrough()`. |
| `GENTLE_LEE` | `0` | Replaces hard log-eval errors on tiny-weight ($|w_i| < 10^{-2}$) underflow bins with a soft `+25` NLL penalty (`CachingNLL.cc:673–679, 1058`). |
| `NO_INITIAL_SNAP` | `0` | Skips saving the `"clean"` workspace snapshot for `nToys <= 0` (`Combine.cc:865`). |

**Key non-RTD Performance & Stability CLI Options:**
- `--cminDefaultMinimizerStrategy 0`: Skips HESSE after MIGRAD (large speedup in `AsymptoticLimits` / scans; **avoid** in `FitDiagnostics` where covariance/errors matter, FAQ #8).
- `combineCards.py -S mycountingcard.txt > myshapecard.txt`: Converts large-yield counting cards to 1-bin "fake shape" cards (`shapes * * FAKE`) to avoid severe counting-card numerical instability (FAQ #9, issue #498), paired with `--robustHesse 1`.
- `ulimit -s unlimited`: Required shell prefix on `lxplus`/Linux before `text2workspace.py` (or `RooHistPdf` AD runs) to prevent stack-overflow segfaults on large workspaces (FAQ #16).

### 3.5 Packaging, Deployment & Companion Ecosystem Catalog

#### Installation Pathways (`docs/index.md`, `docs/CernVM.md`, `pixi.toml`)

| Pathway | Target Environment | Command / Mechanism | Status & Caveats |
|---|---|---|---|
| **CMSSW SCRAM** *(official CMS recommended)* | `CMSSW_16_0_0` (EL9, ROOT `6.36.07`) | `cmsrel CMSSW_16_0_0` + `git clone --depth 1 --branch v11.1.0` + `scramv1 b -j$(nproc --ignore=2)` | Required for CMS batch/CRAB submission. Legacy recipes kept for `v9.2.1` (`CMSSW_11_3_4`), `v8.2.0` (`CMSSW_10_2_13`), `v7.0.13` (`CMSSW_8_1_0` via `cmssw-el7`/`el6` apptainer). |
| **Standalone CMake (+ LCG)** | Any Linux/macOS with ROOT, Boost, Eigen (+ optional VDT, GTest) | `cmake .. [-DUSE_VDT=FALSE] [-DBUILD_TESTS=TRUE] [-DMODIFY_ROOTMAP=TRUE]` | Supports ATLAS `StatAnalysis` (`-DMODIFY_ROOTMAP=TRUE` strips 6 conflicting classes from `.rootmap`). LCG stack on lxplus via `/cvmfs/sft.cern.ch/lcg/views/$LCG_RELEASE/...`. |
| **Conda (CMake-based)** | Linux + macOS (Intel & Apple Silicon) | `conda create -n combine python=3.12 root=6.34 gsl boost-cpp vdt eigen tbb cmake ninja` + CMake with `-DUSE_VDT=OFF` | Replaces removed Conda Makefiles (`v10.3.0`). Python 3.10 dropped in `main` (`35bb515`). |
| **Pixi (CMake-based)** *(new in `v10.6.1`/`v11.0.0`)* | `linux-64`, `linux-aarch64`, `osx-arm64`, `osx-64` | `pixi run install` / `pixi shell` (CVMFS binary at `/cvmfs/cms-griddata.cern.ch/cat/sw/pixi/latest/setup.sh`) | Workspace-local `.pixi/` env driven by `pixi.toml` (pins `python=3.12.*`, `root=6.34.*`, `pandas>=2,<3`, builds out-of-source in `../build_combine` with Ninja & `-DUSE_VDT=OFF`). |
| **Pre-compiled CVMFS Apptainer** *(new in `v10.4.1`)* | Any CVMFS host (`lxplus`) | `source /cvmfs/cms.cern.ch/cat/combine_env.sh` or `apptainer shell -B /cvmfs -B /eos -B /afs /cvmfs/unpacked.cern.ch/gitlab-registry.cern.ch/cms-analysis/general/combine-container:latest` | Bundles Combine + `CombineHarvester` in `CMSSW_16_0_0`. **Batch submission not supported.** |
| **CMS Cloud Docker** | Any Docker host | `docker run --name combine -it gitlab-registry.cern.ch/cms-cloud/combine-standalone:<tag>` | Tags from `v9.2.1` and `v10.0.1` onward (docs note `:latest` lagged at `v10.6.0` in `v11.1.0` docs!). |
| **CernVM** | VirtualBox VM (`cernvm4-micro-2020.07-1.ova`) | Marketplace `Experimental/HiggsCombine` (login `user`/`hcomb`), or `cernvm-launch` with `cms-opendata-2011.context` ($\ge 2\text{ GB}$ disk) | Explicitly deprecated / best-effort only (`docs/index.md:265, 279`, `docs/CernVM.md`). |

#### Companion Packages, Browser Tools, AI Agent & Reference Catalog (`docs/part4/usefullinks.md`, `part6`, `tutorial_ai_agent`)

1. **Companion Software Packages (`part4/usefullinks.md:51–58`, `index.md:306–321`):**
   - **[CombineHarvester / CombineTools](http://cms-analysis.github.io/CombineHarvester/):** C++/Python framework for programmatic datacard/workspace creation, manipulation, and **`ValidateDatacards.py`**. Starting with Combine `v10.0.0`, core **`combineTool.py`** job-submission, impact orchestration, and plotting routines were merged directly into Combine, reducing the need to install CombineHarvester separately unless using programmatic card building or `ValidateDatacards.py`.
   - **[ATGCRooStats](https://twiki.cern.ch/twiki/bin/view/CMS/ATGCRooStats):** Anomalous triple-gauge-coupling statistical framework built on Combine/RooStats.
   - **[SWGuideHiggs2TauLimits](https://twiki.cern.ch/twiki/bin/view/CMS/SWGuideHiggs2TauLimits):** Marked **Deprecated** (historical $H \to \tau\tau$ wrapper superseded by CombineHarvester).
   - **In-Browser Tools (`docs/part6/in_browser_tools.md`, added `v10.3.0` PR #1122):**
     - External **[jsROOT](https://root.cern/js/latest/)** for inspecting `.root` shape files.
     - **Datacard Viewer (`view_datacard.html`):** Interactive browser table for `.txt` datacards with filtering by bin, process, nuisance name/type/group, rate overview, `autoMCStats`/`nuisance edit`/`extArg`/`rateParam` display, and basic layout linting.
     - **Covariance Viewer (`view_cov_json.html`):** Interactive viewer for `.cov.json` files (`{"labels": [...], "cov"|"cor": [[...]], "qual": ...}`) with off-diagonal threshold filtering and prefix-based color highlighting.
   - **Combine AI Assistant (`docs/tutorial_ai_agent/ai_agent_tutorial.md`, added `v10.6.1`–`v11.1.0`, promoted to top-level nav tab in `main`):**
     - Experimental chat agent via **`combagent`** (CVMFS fork of `opencode` at `/cvmfs/cms-griddata.cern.ch/cat/sw/combine-assistant/latest/bin/setup.sh`) or local **Claude Code** (`github.com/maxgalli/combine-assistant`).
     - Exposes two MCP servers: a **retrieval MCP** indexing 5 corpora (Combine docs, the Combine paper, source code, [cms-talk `cat-stats` forum](https://cms-talk.web.cern.ch/c/physics/cat/cat-stats/279), and archived HyperNews) and an **execution MCP** (runs local `combine` on `PATH` or falls back to a sandboxed CERN PaaS execution server).
     - LLM backends: **`aigw`** (CERN AI Gateway, default `qwen3.8-27b-fp16` + metered `gpt-5.6-sol/terra/luna-preview`, replacing decommissioned `litellm`), `anthropic`, `nrp`, and CPU-only `cern-vm`.
2. **Official Citations, CMS Statistics Committee & Tutorials (`part4/usefullinks.md:6–66`, `index.md:323–346`):**
   - **Combine Paper:** CMS Collaboration, *"The CMS statistical analysis and combination tool: Combine"*, Comput. Softw. Big Sci. **8** (2024) 19, `CMS-CAT-23-001`, `CERN-EP-2024-078`, [arXiv:2404.06614](https://arxiv.org/abs/2404.06614), `doi:10.1007/s41781-024-00121-4`.
   - **Foundational Methodology Citations:**
     - [ATLAS+CMS LHC-HCG Summer 2011 Note (CDS 1379837)](https://cds.cern.ch/record/1379837) & [CMS AN-2011/298](http://cms.cern.ch/iCMS/jsp/db_notes/noteInfo.jsp?cmsnoteid=CMS%20AN-2011/298): Likelihood construction, `lnN`/`gmN` nuisances, frequentist toy & Bayesian limits, test statistics.
     - [Cowan, Cranmer, Gross, Vitells (CCGV, arXiv:1007.1727)](https://arxiv.org/abs/1007.1727): Asymptotic formulae for `AsymptoticLimits` and `Significance`.
     - [Barlow & Beeston (CPC 77 (1993) 219)](https://www.sciencedirect.com/science/article/pii/001046559390005W) & [J. Conway (arXiv:1103.0354)](https://arxiv.org/pdf/1103.0354.pdf): Barlow-Beeston / Barlow-Beeston-lite (`autoMCStats`) and vertical template `shape` morphing.
     - [ATLAS+CMS Run 1 Higgs (arXiv:1606.02266)](https://arxiv.org/abs/1606.02266) & [CMS Higgs (EPJC 75 (2015) 212)](https://link.springer.com/article/10.1140/epjc/s10052-015-3351-7): Profile-likelihood scans ($-2\Delta\ln L = 1$).
     - [2016 PDG Statistics Review §39.4.2.4](http://pdg.lbl.gov/2016/reviews/rpp2016-rev-statistics.pdf): $\mathrm{CL}_s$, $p_\mu$, $p_b$ definitions.
     - [Margaret Eminizer (Apr 2019 talk)](https://indico.cern.ch/event/788727/contributions/3401374/attachments/1831680/2999825/higgs_combine_4_17_2019_fitting_details.pdf): Diagnosing artificial shape constraints & template smoothing/rebinning.
   - **Governance & Support:** [CMS Statistics Committee Recommendations](https://twiki.cern.ch/twiki/bin/viewauth/CMS/StatisticsCommittee#Recommendations_from_the_Committ), [CMS Statistics References](https://twiki.cern.ch/twiki/bin/view/CMS/StatisticsReferences), [Higgs Combination Conventions](https://twiki.cern.ch/twiki/bin/view/CMS/HiggsWG/HiggsCombinationConventions), and [CMS-Talk `cat-stats` forum](https://cms-talk.web.cern.ch/c/physics/cat/cat-stats/279).
   - **Historical Tutorial Corpus:** 9 official Combine tutorials (Nov 2015, Nov 2016, Nov 2017, Oct 2018 [`81x`], Dec 2019, Dec 2020 [`102x`], Feb 2023 [`113x`], Sep 2023 [Unfolding], Jun 2024 [2-day basics + advanced]) plus CAT 2026 tutorial (`v10.5.1`) and CMS DAS 2014 (CERN) / 2018 (DESY) exercises.

---

## 4. Physicist Quirks, Gotchas, Failure Modes & Historical Context

### 4.1 Complete Distillation of All 18 Official FAQ Pain Points (`docs/part4/usefullinks.md`)

Every single FAQ entry in `docs/part4/usefullinks.md` maps to a real-world failure mode physicists repeatedly encounter in production CMS analyses:

| # | Official FAQ Question | Underlying Root Cause | Combine Prescribed Remedy / Caveat |
|---|---|---|---|
| 1 | *Trouble with zero expected bin contents* | $P(n>0 \mid 0) = 0 \implies -\ln\mathcal{L}=\infty$; `CachingAddNLL` logs eval errors or returns `9e9`. | If computing **only upper limits** and all zero-bkg bins have $n=0$, set $b$ to a tiny positive floor; otherwise rebin, smooth, generate more MC, or use data-driven bkg. |
| 2 | *Uncertainty on a zero quantity* | Multiplicative `lnN` on $0$ is identically $0$. | Use Gamma **`gmN`** with $N=0$ and extrapolation factor $\alpha$. |
| 3 | *Observed data changes expected limits* | `AsymptoticLimits` and `HybridNew --LHCmode LHC-limits` run an a-posteriori bkg-only fit to real data before building Asimov/toys. | Use `--run blind` / `--noFitAsimov` / pre-fit toy generation. |
| 4 | *Negative interference contribution* | Standard datacard process yields must be non-negative. | Write/use a custom `PhysicsModel` (`InterferenceModel` / `CMSInterferenceFunc`). |
| 5 | *"How does Combine work?"* | Historically sparse high-level conceptual onboarding (partially addressed only in `v9.2.0`'s `What Combine Does`). | Snarky refusal ("without someone's head exploding; please formulate something specific"). |
| 6 | *What does fit status XYZ mean?* | Combine forwards raw integer Minuit2 status codes directly into `TTree`s without human-readable diagnostics. | Look up integer codes in ROOT's `Minuit2Minimizer` docs. |
| 7 | *Why does my fit not converge?* | Unusual NLL landscape, OR **`RooCBShape` vectorization bug** (`VectorizedCB.cc:19` throws if observable is not literally named `m`!). | Inspect with `--verbose X` ($X>2$), profile slices with `combineTool.py -M FastScan -w ws.root`, or disable CB vectorization via **`--X-rtd ADDNLL_CBNLL=0`** (issue #347). |
| 8 | *Why do fits take so long?* | Default strategy `1` runs HESSE on every fit (costly $O(N_{\text{nuis}}^2)$ second derivatives). | Use `--cminDefaultMinimizerStrategy 0` for `AsymptoticLimits` (where HESSE is unneeded), **not** `FitDiagnostics` (where covariance/errors degrade). |
| 9 | *Counting experiment slow or unstable* | Known numerical pathology in counting-card likelihoods with **large event counts** (issue #498). | Convert to a 1-bin fake shape card via `combineCards.py -S card.txt > shapecard.txt`; fix bad uncertainties via `--robustHesse 1`. |
| 10 | *Post-fit nuisance uncertainties $> 1$* | Non-quadratic NLL / inaccurate HESSE curvature matrix in `FitDiagnostics`. | Cross-check with `--minos all` or explicit 1D scan via `-M MultiDimFit --poi <nuis>`. |
| 11 | *How to avoid using real data (blinding)* | Silent data peeking whenever `AsymptoticLimits`, `HybridNew --LHCmode LHC-limits`, or `--toysFrequentist` runs. | Explicitly pass `--run blind`, `--noFitAsimov`, or pre-fit Asimov `-t -1` without `--toysFrequentist`. |
| 12 | *Nuisances with partial correlations ($0 < |\rho| < 1$)* | Combine only supports independent (0%) or identical-name (100%) nuisances. | Pre-diagonalize covariance matrix into eigenvectors, or split into correlated/uncorrelated components via `combineTool` (issue #503). |
| 13 | *Artificially constrained nuisances / strange impacts with MC stats* | Statistical noise in Up/Down MC shape templates creates spurious bin-by-bin shape discrimination (over-constraining $\theta$). | Run `ValidateDatacards.py`, convert shape $\to$ `lnN` where redundant, smooth templates, or rebin (Eminizer 2019 talk). |
| 14 | *What do `CLs`, `CLs+b`, `CLb` mean?* | Legacy RooStats terminology clashes with modern LHC $p$-value notation. | `CLs+b` $= p_\mu$, `CLb` $= 1 - p_b$, $\mathrm{CL}_s = p_\mu/(1-p_b)$ (not a $p$-value). |
| 15 | *Why are impacts one-sided?* | Either legitimate (POI boundary, peak-position nuisance) or buggy (Up and Down shape templates shift yield in same direction). | Inspect model physics & run `ValidateDatacards.py`. |
| 16 | *Segfault during workspace creation* | Deep RooFit object graphs overflow default Linux 8 MB thread stack inside `text2workspace.py`. | Run `ulimit -s unlimited` before `text2workspace.py` (and before `RooHistPdf` AD scripts!). |
| 17 | *Fit fails / `"no crossing found"`* | Minimizer/crossing step sizes are hardcoded assuming $\text{POI} \sim \mathcal{O}(1)$ and crossing within $\sim 10\times$. | Rescale signal yield via `rateParam` so $\text{POI} \sim 1$, and narrow bounds with `--rMin`/`--rMax` or `--setParameterRanges`. |
| 18 | *Can I get the raw NLL value?* | Both Combine and RooFit drop data/prior constants + Combine subtracts `constantZeroPoint_` at pre-fit. | Only comparable across identical model & data via **`--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --saveNLL`** (`nll`, `nll0` branches). |

### 4.2 Physicist-Authored Codebase Quirks & Verified Bugs (`v11.1.0` & `main`)

Direct inspection of the cached `combine_v11_1_0` and `combine_main` sources uncovered concrete bugs, dead code, and documentation rot characteristic of long-lived physicist-authored C++:

1. **Double Indexing Bug in `FastVerticalInterpHistPdf2D2` Codegen (`v11.1.0` & `main`):**
   - In `src/CombineCodegenImpl.cxx:145–147`:
     ```cpp
     int numBinsX = cacheNominal.binX();
     int numBinsY = cacheNominal.binY();
     int numBins = numBinsY * numBinsY; // BUG: should be numBinsX * numBinsY!
     ```
     Meanwhile line 219 allocates `double arrName[numBinsX * numBinsY]`. For any non-square 2D template ($N_x \neq N_y$), `nominalVec`, `widthVec`, `morphsVecSum`, and `morphsVecDiff` either under-allocate (out-of-bounds reads in JIT code) or truncate bins!
   - Simultaneously, `interface/CombineMathFuncs.h:77–78` computes the systematic stride as `morphsSum + iCoef * nBinsY` instead of `morphsSum + iCoef * nBins`, corrupting morphing coefficients for every $x$-bin beyond index 0!
   - Minor codegen warts in the same file: duplicated `nominalVec` population loops (`CombineCodegenImpl.cxx:81–83, 171–173`), and `RooParametricHist` (`CombineCodegenImpl.cxx:272–273`) passes the same `code.str()` (containing a trailing `;\n`) to both `ctx.addToCodeBody(code.str())` and `ctx.addResult(&arg, code.str())`.
2. **Asymmetric & Dead Code in `--nllbackend` Dispatch (`Combine.cc`, `FitterAlgoBase.cc`):**
   - `--nllbackend` is only accepted by `FitterAlgoBase` methods (`FitDiagnostics`, `MultiDimFit`, `ChannelCompatibilityCheck`), leaving `AsymptoticLimits`/`Significance`/`GoodnessOfFit`/`HybridNew` unreachable via CLI.
   - `FitterAlgoBase.cc:109` rejects `"codegen_no_grad"` even though `Combine.cc:1302` explicitly supports it (accessible only from Python via `Combine::setNllBackend`).
   - `Combine.cc:1266–1267` (`if (!isSimultaneousOpt && evalBackend == "combine")`) is unreachable dead code because `Combine.cc:1255–1257` already returned early on `evalBackend == "combine"`.
3. **Private-Member Pointer-Arithmetic Schema Evolution (`RooBernsteinFast.h`, `RooDoubleCBFast.h`):**
   - To make legacy workspaces inherit ROOT's vectorized/AD base classes (`RooBernstein`, `RooCrystalBall`), `RooBernsteinFast::ioStreamerPass2()` (`interface/RooBernsteinFast.h:43–50`) uses `TClass::GetDataMember("_coefList")->GetOffset()` and `reinterpret_cast` pointer arithmetic to mutate private base-class members in place; `RooDoubleCBFast::migrateFromV1()` does the same via a `<read>` schema rule in `src/classes_def.xml:225–245`, and only activates for **ROOT $\ge$ 6.38.02** (because ROOT kept `RooCrystalBall` marked `final` through 6.38.00 and 6.36.x!).
4. **CMake In-Source Infinite Symlink Trap & Stale Version (`CMakeLists.txt`, `docs/index.md`, `pixi.toml`):**
   - `CMakeLists.txt:77` creates a symlink `build/HiggsAnalysis/CombinedLimit -> ${CMAKE_CURRENT_SOURCE_DIR}`. Building inside the repo as instructed in `docs/index.md:134` (`mkdir build; cd build; cmake ..`) creates an **infinite directory cycle**, which `pixi.toml:9–11` explicitly warns against by forcing out-of-source `../build_combine`.
   - `CMakeLists.txt:3` still hardcodes `VERSION 10.2.1` on `main` post-`v11.1.0`.
5. **Unreachable Ghost Error Telling Users to Pass `-S 0` (`src/Combine.cc:738–745`):**
   - Despite `-S 0` being commented out in `v8.0.0` (2019, `Combine.cc:142`), `Combine.cc:741–745` still contains a dead branch (`if (withSystematics && nuisances == 0)` immediately after line 738 sets `if (nuisances == 0) withSystematics = false;`) instructing users `"Please run the limit tool with no systematics (option -S 0)."`
6. **Documentation Drift & Typos:**
   - `docs/releaseNotes.md` stopped at `v8.0.0` (2019); `docs/root_ad_development_notes.md` stopped at Oct 2024 (ROOT `6.32.06`); `docs/index.md:119` announces "four required dependencies" then lists 3 (after VDT became optional in `v10.2.0`); `docs/index.md:161` says `LCG_106` (ROOT 6.32) matches `CMSSW_16_0_0` (actually ROOT `6.36.07`); `docs/index.md:257` claims Docker `:latest` is `v10.6.0`; `docs/part4/usefullinks.md:107` writes `"Both Combine and Combine neglect some terms"` (meant Combine and RooFit); `usefullinks.md:101` writes `"cathed"`; `index.md:320` writes `"ombineTool"`.

### 4.3 Concrete Items Warranting Follow-Up Source Verification (Phase 2)

1. **`CombineCodegenImpl.cxx:272–273` (`RooParametricHist`):** Verify whether emitting `parametricHistEvaluate(...)` to both `addToCodeBody` and `addResult` generates duplicate calls or invalid C++ with trailing `;\n` inside expressions, and inspect how `development-tests-ci.yml:214` behaves on `roo_parametric_hist_codegen`.
2. **`ChannelSumNLL` vs. User Channel Masks (`--setParameters mask_<ch>=1`):** Verify whether `RooSimultaneousOpt::channelMasks()` are ignored by `ChannelSumNLL` (unlike `CachingSimNLL::setChannelMasks`), which would silently break channel masking under `--nllbackend cpu|codegen`.
3. **`ShapeTools.py` PR #1238 (dropping unused systematics in `v10.6.0`):** Check whether unused-systematic dropping runs before or after `nuisance edit add`, and how it interacts with `group` definitions and `ValidateDatacards`.
4. **`AsymptoticLimits.cc` PR #1128 (`--signalStrengthForExpected`) + `da79bd4`:** Verify exact interaction with `rMax` dynamic expansion and `--run blind` / `--noFitAsimov` so oracle differences vs. `v10.3.1` are completely mapped.
5. **`FitterAlgoBase::optimizeBounds` after PR #1243 (`removeRange` $\to$ `removeMin`/`removeMax`):** Verify whether removing bounds via `removeMin()`/`removeMax()` preserves named ranges or alters `RooFitResult` serialization compared to `v10.3.1`.
6. **`VectorizedCB.cc` (`ADDNLL_CBNLL=1`):** Verify exact trigger conditions for the observable-name `m` crash and numerical optimization failures cited in FAQ #7 (issue #347).

---

## 5. User Mental Model & UX Friction

### 5.1 How Physicists Are Taught to Run Combine

The standard CMS physicist mental model (taught across the 9 Combine tutorials, DAS 2014/2018, and the 2024 Combine paper) is a **two-stage, workspace-centric pipeline**:

1. **Environment bootstrap:** `cmsenv` inside `CMSSW_16_0_0` (or `source /cvmfs/cms.cern.ch/cat/combine_env.sh` / `pixi shell` / Docker), plus `ulimit -s unlimited` by muscle memory.
2. **Datacard assembly & validation:** Build `.txt` datacards + ROOT shape files (often via `CombineHarvester`), merge with `combineCards.py` (using `-S` if counting yields are large), lint with `ValidateDatacards.py`, and compile into a binary RooFit `RooWorkspace` (`w`) via `text2workspace.py` with an optional `-P PhysicsModel`.
3. **Method execution (`combine -M <Method>`):** Run `AsymptoticLimits`, `Significance`, `FitDiagnostics`, `MultiDimFit`, `GoodnessOfFit`, or `HybridNew`, optionally orchestrating parallel batch/grid jobs and impacts via `combineTool.py`.
4. **Post-processing & diagnostics:** Inspect `higgsCombine*.root` (`limit` TTree) and `fitDiagnostics*.root`, run `diffNuisances.py`, `plotImpacts.py`, `debugChains.py`, or `combineTool.py -M FastScan` when fits fail.

### 5.2 Conventions That Must Feel Familiar

- **Method & CLI vocabulary:** `-M AsymptoticLimits`, `Significance`, `FitDiagnostics`, `MultiDimFit`, `GoodnessOfFit`, `HybridNew`; `--freezeParameters allConstrainedNuisances`; `-t -1 --expectSignal 1`; `--setParameters`, `--setParameterRanges`, `--rMin`/`--rMax`; `higgsCombine<name>.<Method>.mH<mass>.root` and `fitDiagnostics<name>.root`.
- **Statistical terminology:** Modern LHC $p_\mu$, $p_b$, $\mathrm{CL}_s = p_\mu/(1-p_b)$; explicit distinction between a-posteriori (fitted to data) and a-priori (pre-fit / blind) expectations; Barlow-Beeston-lite `autoMCStats`; `ValidateDatacards`-compatible diagnostics; impacts JSON schema.

### 5.3 Severe Ergonomic Pain & Boilerplate in Combine

1. **Environment & Compilation Friction:** Even after CMake, Conda, Pixi, and Apptainer containers arrived in `v10.3–v11.0`, physicists still juggle 7 different installation recipes (with incompatible caveats—e.g., CVMFS Apptainer breaks batch submission; Conda/Pixi pin ROOT `6.34` instead of CMSSW's `6.36.07`; in-source CMake creates an infinite symlink loop; macOS required an emergency `__main__` guard in `v10.6.0`).
2. **Tribal `--X-rtd` Incantations:** Achieving acceptable speed or avoiding crashes requires memorizing undocumented or buried runtime defines (`FAST_VERTICAL_MORPH`, `ADDNLL_CBNLL=0`, `REMOVE_CONSTANT_ZERO_POINT=1`, `MINIMIZER_freezeDisassociatedParams`, `MINIMIZER_multiMin_maskChannels=2`, `MINIMIZER_no_analytic`) parsed via silent C `atoi`.
3. **Silent Blinding & Accuracy Traps:** Default `AsymptoticLimits` / `HybridNew` silently touch observed data to compute "expected" limits; `HybridNew` up to `v11.1.0` silently returned 50%-erroneous limits for $r \ll 1$ due to OR-convergence; `RooFit` silently clamped out-of-range `--setParameters` until `v10.5.1`; POIs not scaled to $\mathcal{O}(1)$ produce cryptic `"no crossing found"` failures.
4. **Opaque Failures & Stack Overflows:** Segfaults during `text2workspace.py` without `ulimit -s unlimited`; raw integer Minuit2 failure codes with no explanation; HESSE reporting $\sigma_{\text{post}} > 1$ without warning; large counting cards requiring the absurd `combineCards.py -S` "fake shape" hack.
5. **The Ultimate UX Signal—`combagent`:** Combine's lore, edge cases, and error messages are so dense across docs, source code, cms-talk, and archived HyperNews that the Combine developers literally built an **LLM-powered AI Assistant (`combagent`, `v10.6.1–v11.1.0`) with dedicated MCP retrieval and sandboxed execution servers** just to help CMS physicists decode errors and pick flags!

---

## 6. Capability Gap Table vs. `combine-fit` v0.3.2

Status classification relative to `combine-fit` `v0.3.2` (baseline from `combine_fit_baseline.md`): **`Covered`**, **`Partial`**, **`Missing`**, or **`Intentionally Divergent`**.

| Feature / Method / Construct | Combine `v11.1.0` (+ `main`) Behavior | `combine-fit` `v0.3.2` Status | Nuances & Notes |
|---|---|---|---|
| **Core Likelihood & Analytic Gradients** | Default `"combine"` (`CachingSimNLL`) uses finite-difference gradients in Minuit2; experimental `--nllbackend codegen` (Clad AD, ROOT $\ge$ 6.36) fails on `autoMCStats` / `CMSHistFunc` / `CMSHistSum` (`testCreateNLL.cxx:383,385`). | **Intentionally Divergent** *(Superior for binned/counting)* | `combine-fit` computes exact native **analytic gradients + Hessian** (L-BFGS-B + Newton) directly in Rust, including closed-form Barlow-Beeston `autoMCStats`, with zero JIT tax and sub-second 456-bin fits. |
| **Zero-ROOT / Zero-CMSSW Portability** | Requires CMSSW 16 / ROOT 6.36+, Conda/Pixi (ROOT 6.34), or Docker/Apptainer containers; CMake in-source symlink trap; `ulimit -s unlimited` required for large workspaces. | **Intentionally Divergent** *(Superior)* | Single static Rust binary (`cargo install combine-fit`), reads `.root` shapes via `hep-root`, writes uncompressed ROOT files natively, no stack-limit segfaults. |
| **`--setParameters` Out-of-Range Behavior** | **`v10.5.1+` (PR #1209):** Throws `std::runtime_error` if value is outside `[min, max]`. *(In `v10.3.1`, silently clamped via `setVal`.)* | **Partial** *(Oracle Drift from `v10.3.1`)* | `combine-fit` `v0.3.2` currently matches `v10.3.1` (silently clamps to nearer end of range, `combine_fit_baseline.md:319`), diverging from `v10.5.1–v11.1.0`. |
| **`AsymptoticLimits --signalStrengthForExpected`** | **`v10.5.1+` (PR #1128):** Computes expected limits/bands from Asimov at $\mu = \mu_0$ while keeping $\mathrm{CL}_s$ denominator at $\mu = 0$. | **Missing** | Added after `v10.3.1`; `combine-fit` only builds expected-limit Asimov at $\mu = 0$. |
| **`HybridNew` & AND-Convergence (`rAbsAcc`/`rRelAcc`)** | Toy-based frequentist limits/FC; **`main` (`684754e`)** changes default `rAbsAcc` from `0.1` $\to$ `0` and switches OR $\to$ AND termination. | **Missing** | `-M HybridNew` is not implemented in `combine-fit` `v0.3.2` (explicitly stopped). |
| **Legacy Method Aliases (`MaxLikelihoodFit`, `ProfileLikelihood`, `Asymptotic`)** | **Removed in `v8.0.0`** (2019); only `FitDiagnostics`, `Significance`, `AsymptoticLimits` accepted. | **Intentionally Divergent** | `combine-fit` still aliases `ProfileLikelihood` $\to$ `Significance` and `MaxLikelihoodFit` $\to$ `FitDiagnostics` (`combine_fit_baseline.md:269–270`), not `Asymptotic`. |
| **`-S 0` Removal & `--freezeParameters allConstrainedNuisances`** | `-S 0` removed in `v8.0.0`; replaced by `--freezeParameters allConstrainedNuisances` (plus `rgx{...}` / `var{...}` / `--freezeWithAttributes`). | **Partial** | `combine-fit` supports `--freezeParameters <names>`, but currently **refuses** `allConstrainedNuisances`, `rgx{...}`, `var{...}`, autoMCStats names, and `--freezeWithAttributes` (`combine_fit_baseline.md:337–338`). |
| **`REMOVE_CONSTANT_ZERO_POINT` & `--saveNLL`** | `--X-rtd REMOVE_CONSTANT_ZERO_POINT=1 --saveNLL` writes `nll`/`nll0` branches without initial pre-fit `constantZeroPoint_` (still omitting $\ln n!$ & Gaussian norms). | **Missing** | `combine-fit` refuses `--saveNLL` (and unknown defines like `REMOVE_CONSTANT_ZERO_POINT=1`); writes `nll_min` in `FitDiagnostics` trees only. |
| **`--X-rtd` Performance / Debugging Defines (`FAST_VERTICAL_MORPH`, `ADDNLL_CBNLL`, `MINIMIZER_multiMin_*`, etc.)** | 16 default defines + opt-in defines for fast morphing, discrete profiling speedup, CB vectorization bypass, monolithic RooFit fallback (`SIMNLL_ROOFIT_MONOLITHIC`), etc. | **Partial** | `combine-fit` accepts pure compute defines (`MINIMIZER_analytic`, `ADDNLL_RECURSIVE`, `FITTER_*`, `MINIMIZER_no_analytic`) and stops on physics-altering or unknown defines (`combine_fit_baseline.md:198–225`). `FAST_VERTICAL_MORPH` / discrete-minimization defines are N/A or unsupported. |
| **`--nllbackend` (`combine` / `legacy` / `cpu` / `codegen`)** | Experimental `FitterAlgoBase` CLI option (`v10.1.0+`) + `ChannelSumNLL` (`main`) + 7 `CombineCodegenImpl` classes. | **Intentionally Divergent** | Not applicable to `combine-fit` (which has a single native Rust engine with exact analytic derivatives); `--nllbackend` is unrecognized on CLI. |
| **Analytical Barlow-Beeston Ordering (`autoMCStats`)** | **`v10.4.1` (PR #1137):** Runs closed-form BB profiling before every NLL evaluation; `main` adds `CMSHistSumWrapper` & fixes Poisson bin shifts + `_prod` naming. | **Covered** | `combine-fit` profiles Barlow-Beeston-lite analytically on every evaluation (and warns on multi-minimum `autoMCStats` pathologies via `--starts` / `--deepest`). |
| **Unused Systematic Line Dropping** | **`v10.6.0` (PR #1238):** Automatically drops systematic lines affecting no channel/process. | **Covered** | `combine-fit` omits zero-rate processes and systematics acting on nothing (`combine_fit_baseline.md:393–394`), and flags/holds disconnected `extArg`/`rateParam` parameters. |
| **`FitDiagnostics` Pre-Fit Nuisances & Flat Constraints (`nuisances_prefit_res`)** | **`main` (`6983f28`, `1b40285`):** Forces `"combine"` backend for constraint-only pre-fit, saves `nuisances_prefit_res` (`RooFitResult`), leaves `lnU`/`shapeU`/`unif` without pre-fit errors. | **Partial** | `combine-fit` handles flat nuisances (`lnU`, `shapeU`) with uniform pre-fit draws and skips pre-fit block when no constrained nuisance exists, but does not write RooFit objects (`nuisances_prefit`, `nuisances_prefit_res`, `fit_b`, `fit_s`). |
| **Freely-Floating Shape Uncertainties (`shapeU`)** | Newly documented in `main` (`v11_to_main_docs.diff:77–86`): shape analogue of `lnU`, floats freely in `[-1, 1]`. | **Covered** | `combine-fit` `v0.3.2` already implements `shapeU` with range `[-1, 1]` and uniform pre-fit draws (`combine_fit_baseline.md:284, 572, 594`). |
| **Large-Yield Counting Instability & `combineCards.py -S` Workaround** | Counting cards with large yields become slow/unstable (FAQ #9, issue #498); requires `combineCards.py -S` fake shapes + `--robustHesse 1`. | **Intentionally Divergent** *(Superior)* | `combine-fit` fits counting cards directly with full precision and exact analytic Hessian (`--robustHesse` also supported); no fake-shape workaround needed. |
| **POI Scaling / `"no crossing found"` & Low-CL Limit Precision** | Hardcoded stepping assumes $\text{POI} \sim \mathcal{O}(1)$ (FAQ #17); expected limits degrade at low `--cl` due to `0.05 * tol` stopping; observed search caps at $32(\hat{r} + 3\sigma_r)$. | **Intentionally Divergent** *(Superior)* | `combine-fit` solves crossings to `1e-6` without scale-dependent step failures (and warns explicitly when Combine's search cap would trigger early). |
| **Zero-Bin Diagnostics, Same-Sided Shapes & `ValidateDatacards.py`** | Separate `CombineHarvester/ValidateDatacards.py` (11 checks); zero-bin / artificial-constraint / one-sided-impact issues diagnosed ad-hoc (FAQ #1, #13, #15). | **Covered** *(Superior)* | Built-in `combine-fit validate` (exact 11 `ValidateDatacards` checks + `--official-json` + parser/histogram checks) AND `combine-fit lint` (extreme/same-sided `lnN`, MC error > yield, empty bins). |
| **Fit Failure Diagnostics & HESSE $> 1$ / Multi-Minima** | Raw Minuit2 integer status codes (FAQ #6); manual `--minos all` or `FastScan` debugging (FAQ #7, #10). | **Intentionally Divergent** *(Superior)* | `combine-fit` prints human-readable fit tables, Hessian eigenvalues/weakest directions (`weakest_directions`), multi-start basin discovery (`--starts N`), and per-bin $z$-scores. |
| **STXS-to-EFT / SMEFT Physics Models (`STXStoEFTModel`, `STXStoSMEFTModel`) & YR5 Tables** | Ships YR5 SM Higgs tables (`v11.1.0`), HEL Stage 0/1/1.1, and Stage 1.2 SMEFT (`main` `hstxsmodels.md`), plus `InterferenceModel` (FAQ #4). | **Missing** | Custom physics models (`-P`) and `RooWorkspace` input are not implemented in `combine-fit` `v0.3.2`. |
| **Bayesian / MCMC (`MarkovChainMC`, `BayesianSimple`, `debugChains.py`)** | Supported; `v10.5.1` added `debugChains.py` for trace plots & posterior intervals. | **Missing** | Not implemented in `combine-fit` `v0.3.2`. |
| **Goodness-of-Fit KS & AD Algorithms** | Saturated, KS, and AD (`main` fixes named-branch matching & $\infty$ on zero-prediction data bins). | **Partial** | `combine-fit` implements `--algo saturated` (including `-t N --toysFrequentist`); KS and AD are missing. |
| **Parametric / Unbinned PDFs & Schema-Evolved Fast PDFs (`RooBernsteinFast`, `RooDoubleCBFast`, `RooPower`, `RooParametricHist`, `RooMultiPdf`)** | Full parametric/unbinned PDF library + discrete profiling (`RooMultiPdf`), actively migrated toward ROOT-native inheritance for AD. | **Missing** | `combine-fit` `v0.3.2` targets counting and binned template/histogram analyses only (no parametric shapes, unbinned data, or discrete profiling). |
| **Workflow Automation, Batch/Grid Submission & Companion Tools (`combineTool.py`, `combineCards.py --keyword-value`, `In-Browser Viewers`, `combagent`)** | Integrated `combineTool.py` (`v10.0.0+`), `combineCards.py --keyword-value` (`v10.6.0`), `--pickToy` (`v10.5.0`), HTML Datacard/Covariance viewers (`v10.3.0`), `combagent` AI agent (`v10.6.1–v11.1.0`). | **Partial** | `combine-fit` natively replaces impacts, limit collection, diagnostics, and PDF/SVG/PNG plotting (`impacts`, `limits`, `diagnostics`, `plot-limits`, `groups.toml`) in one fast CLI, without HTCondor/CRAB job submission, `combineCards.py`, browser HTML viewers, or AI agent wrappers. |
