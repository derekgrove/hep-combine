# Statistical Methods & Architecture

> [Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · **Statistical Methods** · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)

This reference describes the statistical models, datacard semantics, optimization algorithms, and inference procedures implemented in `hep-combine`.

---

## 1. Datacard Parsing & Parameter Construction

`hep-combine` reads standard CMS Combine text datacards directly without `text2workspace.py`:

- **Supported directives:** `bin`/`observation`, process block (`bin`/`process`/`process`/`rate`), `lnN` (symmetric and asymmetric `down/up`), `lnU`, `gmN`, exotic constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`), multi-bin shape histograms (`shapes`, `shape`, `shapeN`, `shapeU`, `shape?`), `rateParam` (constant with optional `[min,max]` or mathematical formula with arguments; channel and process fields are glob patterns if either contains `*`, literal names otherwise — matching Combine, where a line targeting a `(bin, process)` cell absent from the card scales nothing), `extArg` (floating, ranged, or held via `[const]`), `flatParam`, `param` (symmetric or asymmetric `-down/+up`), `constr` (formula constraints), `discrete` (`RooMultiPdf` indices), `nuisance edit`, `autoMCStats`, and `group` (`=` defines, `+=` appends).
- **Header & systematic block rules:** Before `rate`, only lines starting with Combine keywords are parsed (so title banners like `Combination of ...` from `combineCards.py` are skipped, while a stray full systematic line placed before `rate` stops with an error rather than being silently dropped as in Combine). After `rate`, every multi-word non-`--` line is a systematic; duplicate card keywords (`bin`, `rate`, `shapes`) stop with line/column diagnostics. `nan` and `inf` are rejected as card numbers (an infinite range endpoint means unbounded), and `gmN` event counts must be non-negative integers without decimal points (matching Python's `int()`).
- **`autoMCStats` rules:** Accepts a channel name or `*`-pattern and up to three numeric arguments (`eventThreshold`, `includeSignal`, `histMode`). Counting cards without a `shapes` line generate no `autoMCStats` parameters, channels with threshold `< 0` generate none, and an `autoMCStats` line matching a `shapes ... FAKE` channel stops with an error naming the channel (matching Combine).
- **Parameter creation precedence (`ModelTools.py`):** Each parameter name maps to one variable created by the first directive kind in Combine's order:
  1. `param` (initial value at mean, range `[min, max]` or $\pm 4\sigma$ around mean),
  2. `extArg` (value clamped into range; `[const]` holds it fixed in every fit),
  3. numeric `rateParam` (value and range taken from the first `(bin, process)` pair in card order; no range on that line means unbounded),
  4. formula `rateParam` (ignored if an earlier directive already defined the name; formulas may reference `param`-created variables).
  - A `param` line on `r` constrains the signal strength and sets its fit range (`[0, max]` or $\pm 4\sigma$ when starting at `0`; ranges not starting at `0` are refused).
  - Unused parameters (an `extArg` referenced by no formula, or a `rateParam` matching no `(bin, process)` cell) are held fixed so flat directions do not destroy the covariance matrix.
  - `gmN` parameters and per-process Poisson MC-stat parameters carry Combine's exact count-derived ranges.
- **Ambiguous cards refused explicitly:** Unlike Combine (which silently parses these in unintended ways), `hep-combine` stops and explains: two lines of the same parameter name multiplying the same rate cell (Combine multiplies twice); a name appearing as both a rate-table systematic and a `param`/`rateParam`/`extArg`; two conflicting formulas with the same name; a `rateParam`/`extArg` named `r`; an `extArg` bracket that is neither `[min,max]` nor `[const]`; a `param` with width `0` or an empty range; a `rateParam` whose initial value lies outside its own range; or a formula missing its arguments. A nuisance name appearing on multiple rate-table lines is merged into one nuisance with the range of its first line's type.
- **Exotic datacard constraints (`gmM`, `trG`, `unif`, `dFD`, `dFD2`):** Wired end-to-end into text datacard parsing, `Model` likelihood/gradient/HVP evaluation, post-fit Asimov generation, frequentist toys, Krylov directional decomposition, and toy snapshots via Combine's `<name>_In` global observables (`unif` and `dFD2` have no fluctuating `_In`).

---

## 2. Binned Likelihood & Optimizers

### 2.1 Likelihood Formulation

For observed counts $n_i$ and expected yields $\mu_i(\vec{\theta})$ across unmasked bins $i$:

- **Poisson term:** $\sum_i \bigl[\mu_i - n_i + n_i \ln(n_i / \mu_i)\bigr]$ (Baker–Cousins saturated form), with analytic first and second derivatives.
- **Asymmetric `lnN` interpolation:** Exact CMS Combine `CombineMathFuncs.h::logKappaForX` (v10.3.1) smooth polynomial-to-asymptotic transition between $\kappa_{\text{down}}$ and $\kappa_{\text{up}}$.
- **Template morphing (`shape`, `shapeN`, `shapeU`, `shape?`):** Vertical quadratic-interpolation / linear-extrapolation (`FastVerticalInterpHistPdf2` / `shapeN` log-space morphing) with both normalization and bin-shape shifts, plus `FastVerticalInterpHist2DPdf` for 2D templates.
- **`autoMCStats` (Barlow–Beeston-lite & `GammaBbLite`):**
  - Above the event threshold, each bin receives a single Barlow–Beeston-lite parameter profiled analytically in closed form at every NLL/gradient evaluation (matching Combine's analytic minimizer). Both standard Gaussian BB-lite and exact multiplicative Gamma/Poisson `McStatModel::GammaBbLite` are supported.
  - Below threshold, per-process Gaussian and Poisson MC-statistics nuisance parameters are created automatically matching Combine's exact threshold rules and ranges.
- **Explicit global observables:** Every Gaussian, bifurcated-Gaussian, Poisson (`gmN` / per-process MC-stat), and exotic (`gmM`, `trG`, `dFD`) constraint stores its `<name>_In` global observable explicitly so Asimov datasets and frequentist toys match Combine's `asimovDatasetWithFit` construction.
- **Parameter ranges:** Native commands and `Model` leave Gaussian nuisances and global observables unbounded and `r >= 0` (matching `FitDiagnostics`), while `Model::with_combine_ranges` and `hep-combine combine` apply Combine's per-method bounds (`[-7, 7]` / `[-4, 4]` for `Significance`, `AsymptoticLimits`, `GoodnessOfFit`).

### 2.2 Dense & Multi-Start Optimizer (`fit`)

1. **Hessian-preconditioned active-set L-BFGS-B** warm-up with exact analytic gradients, value-only `Model::nll()` line-search evaluations, and box bounds. Repeated fixed-POI / fixed-nuisance profile fits (`limits`, `impacts`, `scan`, `MultiDimFit`, `HybridNew`) reuse a cached exact HVP `Metric` and covariance-free `fit::minimize`.
2. **Exact Newton-Raphson refinement** using the analytic/finite-difference Hessian (parameters active on a bound remain held on the active set).
3. **Covariance & eigenanalysis:** Post-fit covariance is obtained from the inverse Hessian; eigenvalues and eigenvectors are retained so `result.weakest_directions(...)` names the least-constrained parameter combinations.
4. **Boundary-active covariance:** When a fit terminates with a parameter on a bound (e.g., $\hat{r} = 0$ on a downward fluctuation), reported parameter pulls/errors keep the full Hessian while yield uncertainties are computed with the boundary parameter held fixed (matching Minuit's covariance: signal $0 \pm 0$, backgrounds retain B-only uncertainties, even when the full Hessian is singular).
5. **Multi-start minima discovery (`--starts N`):** Fits from $N$ randomized starting points plus the nominal point and groups every distinct minimum ordered deepest-first. Limit and impact profile scans start each point from both the nearest prior solution and the global best fit, keeping the deeper minimum so profile curves are order-independent even on multi-modal cards.

---

## 3. Asymptotic Limits, Significance, Diagnostics & Scans

- **Asymptotic upper limits (`limits`, `AsymptoticLimits`):**
  - Evaluates the bounded LHC test statistic $\tilde{q}_\mu$ (`--qtilde 1`, default) or unbounded ATLAS $q_\mu$ (`--qtilde 0`), with either modified frequentist $\mathrm{CL}_s = p_\mu / (1 - p_b)$ (`--rule CLs`, default) or pure frequentist $p_\mu$ (`--rule Pmu`; `CLsplusb` is rejected per Combine `IR-06`).
  - Observed limits use the a-posteriori Asimov dataset (background-only fit to data with shifted global observables); `--blind` uses the pre-fit Asimov dataset.
  - All crossings (`obs` and expected `-2σ`, `-1σ`, median, `+1σ`, `+2σ`) are solved via Brent's root finder (`brentq`) to `1e-6` precision (vs Combine's default `0.5%` relative search stopping).
- **Discovery significance (`significance`, `Significance`):**
  - Computes $q_0 = 2[\mathrm{NLL}(\mu_0) - \mathrm{NLL}(\hat{\mu})]$ and $Z = \sqrt{q_0}$ (capped at $0$ for $\hat{\mu} < \mu_0$, or signed with `--uncapped`), plus exact one-sided $p_0 = \Phi(-Z)$. Supports arbitrary null $\mu_0$ (`--null-signal`) and expected sensitivity on an Asimov dataset (`--expected --expect-signal R`).
- **Diagnostics (`diagnostics`, `FitDiagnostics`):**
  - Runs B-only and S+B fits, pulls, correlations, optional 68%/95% POI profile intervals (`--do95`), optional `RobustHesse` covariance repair (`--robust-hesse`), and pre/post-fit yields per process and bin.
  - `--robust-hesse` is Combine's `RobustHesse`: finite differences of the NLL with a step per parameter that raises it by about 0.1, over the fitted parameters and, with `autoMCStats`, every bin's Barlow–Beeston-lite parameter (Combine switches its analytic treatment off after the fit and steps them too). The reported covariance is the fitted parameters' block of the inverse. On a likelihood that is not a parabola these errors are an average curvature over about 0.45 conditional standard deviations and differ from the local ones of the plain fit.
  - Yield uncertainties use deterministic linear Jacobian propagation by default, or `--toys N` draws matching Combine: post-fit from the fit covariance; pre-fit from exact prior densities (Gaussian, Gamma for Poisson/`gmN`/per-process MC-stat constraints, uniform for `lnU`/`shapeU`). For `autoMCStats`, each draw updates every bin's MC error and process shift shares dynamically (`CMSHistErrorPropagator`).
- **Impacts & pulls (`impacts`, `pulls`, `breakdown`):**
  - `impacts` is parallelized across nuisances via `rayon` with a shared cached Hessian `Metric`, supporting single or multiple POIs (`--poi`) and `--approx profile|hesse|robust|linear-exact|linear-newton`. In `profile` mode it finds exact $\Delta\mathrm{NLL} = 0.5$ ($68.27\%$ CL) profile-likelihood endpoints for each nuisance and refits the POI at both ends (note: Combine's `--robustFit 1` uses $\Delta\mathrm{NLL} = 0.4945$, making native intervals `~0.55%` wider), emitting CombineHarvester-compatible `impacts.json` and vector `impacts.pdf`.
  - `pulls` implements all four CMS pull conventions (`relDiffAsymErrs`, `diffPullAsym`, `unconstPullAsym`, `compatAsym`) in text, Markdown, LaTeX, or JSON.
  - `breakdown` computes sequential group-freezing stat/syst uncertainty decompositions in one command.
- **Per-bin z-scores:** Integrates the exact Poisson $\otimes$ Gaussian predictive distribution per bin (no toys required) alongside the saturated $\chi^2$.
- **`MultiDimFit`, unfolding & ABCD (`scan`, `contour`, `unfold`, `abcd`):**
  - Supports `none`, `singles`, `grid`, `contour2d`, `cross`, `random`, `fixed`, `impact`, and `mus` algorithms, negative POI bounds, `--fast-scan`, `--float-other-pois`, and multi-group scan overlays.
  - `unfold` adds Tikhonov 0th/1st/2nd-order derivative regularization ($\tau = 1/\delta^2$), parallel L-curve scans, bin-width scaling, and Asimov bias closure tests.
  - `abcd` constructs correlated 4-region ABCD / transfer-factor models from declarative TOML/JSON specs.
- **Publication plots (`plots` feature, default on):** Vector PDF/SVG and raster PNG rendering (using bundled **DejaVu Sans** fonts — regular, bold, oblique; derived from Bitstream Vera with Arev glyphs, see `assets/fonts/LICENSE_DEJAVU`) for 2D exclusion maps (viridis cross-section limits with magenta expected $\pm 1\sigma$ and black observed contours), 1D limit bands, grouped data/background stack plots with ratio panels, pulls, impacts, 1D scans, 2D contours, GoF distributions, parametric fits, discrete envelopes, and bias studies.

---

## 4. Frequentist Toys, GoF, Bayesian/HMC & Channel Compatibility

- **Parallel toy engine (`toys`, `hybrid-limits`, `feldman-cousins`, `lee`):**
  - Per-platform bit-reproducible SplitMix64 per-toy seed derivation (`derive_toy_seed`) guarantees identical results regardless of `rayon` thread count (minor ULP differences across OS/architecture `libm` implementations can shift MCMC trajectories).
  - Supports frequentist parametric bootstrap (`--mode frequentist`), prior-predictive / Cousins–Highland (`--mode prior`), and stat-only (`--mode no-syst`) toys.
  - **`HybridNew`:** Implements all six test statistics (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`), Combine `main` (`684754e`) AND-convergence (`r_abs_acc = 0.0`, `r_rel_acc = 0.05`, fixing Combine `v11.1.0`'s premature OR-stopping at small $r$), race-free JSON grid persistence/merging (`--grid-out`, `--from-grid`), and `--expectedFromGrid` quantile extraction. In `combine -M HybridNew`, omitting `--LHCmode` defaults to `(LEP, prior-predictive, CLs)` matching CMS Combine `v10.3.1` (pass `--LHCmode LHC-limits` for LHC $\tilde{q}_\mu$ frequentist toys). *(Note: audited common random numbers `HybridNewOptions::with_crn` and weighted importance-sampling `HybridNewOptions::with_importance_sampling` — carrying `w_sb`/`w_b` weights on `HypoTestPoint` across `recompute_at_q`, `expected_metric`, JSON/ROOT I/O, and `merge_grids` — are exposed as Rust library APIs in `src/toys/hybrid_new.rs`.)*
  - **`FeldmanCousins`:** Parallel 1D/2D unified confidence belt construction.
  - **Gross–Vitells LEE (`lee`):** Exact trial-factor and global $p$-value calculation from 1D scan upcrossings at reference level $c_0$.
  - **Fits of toys on a GPU (`--backend gpu`, builds with `--features gpu`):** see [4.1](#41-fits-of-toys-on-a-gpu).
- **Goodness-of-Fit (`gof`, `GoodnessOfFit`):**
  - Toy-calibrated Baker–Cousins `saturated` likelihood ratio, discrete-bin Kolmogorov–Smirnov (`KS`), and Anderson–Darling (`AD`) statistics with empirical $p$-value, binomial error, and quantiles.
- **Bayesian inference (`bayesian`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`):**
  - Supports `flat`, `jeffreys` (also accepted under Combine's `1/sqrt(r)` alias), `log-uniform`, and truncated `gaussian` POI priors, and `upper`, `central`, and exact `hpd` credible intervals.
  - **`--prior jeffreys` / `1/sqrt(r)` behavior:** When no free nuisances are present, this is the exact reparameterization-invariant 1D Jeffreys prior $\pi(\mu) \propto \sqrt{I(\mu)}$ (reducing to Combine's $1/\sqrt{r}$ when $b = 0$). When free nuisances are present, it evaluates the **nominal-nuisance Schur-complement Fisher prior** $I_{\mathrm{eff}}(\mu) = F_{\mu\mu} - F_{\mu\nu} F_{\nu\nu}^{-1} F_{\nu\mu}$ at nominal nuisances — it is *not* the full multivariate $\sqrt{\det F}$ or a Bernardo reference prior.
  - `simple`: adaptive 15-point Gauss–Kronrod (G7/K15) quadrature for 0–3 free nuisances (log-sum-exp stabilized).
  - `toymc`: parallel prior marginalization with corrected batch SEM (fixing Combine `BayesianToyMC.cc:107`'s double-division bug).
  - `mcmc` / `hmc`: parallel multi-chain Metropolis–Hastings (Hessian-covariance proposal with Robbins–Monro adaptation) and **Hessian-preconditioned Hamiltonian Monte Carlo** using exact analytic gradients, unconstrained bijection transforms with exact log-Jacobians, Hoffman–Gelman dual averaging, split-$\hat{R}$, Geyer autocorrelation ESS, divergence counts, and `--chains-json` (`debugChains.py` replacement).
- **`ChannelCompatibilityCheck` (`ccc`):**
  - Splits the primary POI into per-channel or per-group `r_<group>` parameters with shared correlated nuisances, computing $\chi^2_{\text{compat}} = 2(\mathrm{NLL}_{\text{nom}} - \mathrm{NLL}_{\text{alt}})$, exact $\chi^2$ $p$-value, Hesse uncertainties, and parallel Minos $1\sigma$ intervals.

### 4.1 Fits of toys on a GPU

With `--backend gpu` (Metal on macOS, CUDA on Linux and Windows), `HybridNew`, `FeldmanCousins` and `GoodnessOfFit` fit
all toys of a point, or of a belt, at the same time. The CPU remains the judge of every number:

1. The CPU draws the toys, with the random numbers they always have.
2. The GPU minimizes: the L-BFGS of the CPU's fits, with the inverse Hessian of the Asimov dataset as its first metric,
   one toy per thread. CUDA computes in double precision on GPUs that have it at full rate (V100, A100, H100, B200).
   Metal, and CUDA on GPUs whose double precision is throttled (Tesla T4, L4, A10, GeForce RTX), compute in single
   precision, with error-free sums of the yields of a bin and a deviance without cancellations. The GPU returns end
   points, never a test statistic.
3. The CPU evaluates its own likelihood and gradient at each end point in double precision, and accepts it as a minimum
   if the estimated vertical distance is at most $d = 10^{-8}$ ($10^{-10}$ for expected limits, where toys are compared
   with each other; $10^{-15}$ for `KS` and `AD`, which depend on the fitted point itself) and no free slope is larger
   than $|g_k| = \sqrt{4 \, d \, H_{kk}}$. For an asymmetric constraint, $H_{kk}$ has the curvature of its wider side.
   Points that miss this narrowly get a few double-precision quasi-Newton steps that never go up. All test statistics
   are computed from these likelihoods.
4. The CPU repeats the whole fit of a toy whose end points cannot be made minima or contradict each other, whose $q$ is
   within $10^{-4}$ of the observed one, or whose $\hat{r}$ is within $10^{-4}$ of the value where a one-sided statistic
   becomes 0. For `KS` and `AD` the margin is relative, $10^{-4}$ of the observed value and at least $10^{-5}$, in total
   and in every channel. So tail counts, p-values and limits are the same as without a GPU.

One case is not covered: a likelihood with several minima, which strong one-sided uncertainties can make. A certificate
proves a minimum, not that it is the one that the CPU's fit would have found; the CPU's own answer then depends on where
its fit starts, too. On a counting card built to provoke this, 2 of 50,000 toys had another `Profile` statistic and 66 of
50,000 another `TEV` one, without a change of $\mathrm{CL}_s$; on the example cards of the repository, 0 of 110,000 toys
had.

**Models:** `lnN` (also asymmetric), `shape` and `shapeN` morphing, `rateParam`s that are plain numbers, `param`
constraints (also asymmetric), `gmN`, merged `autoMCStats`, masked channels, and frozen or constant parameters. A model
with `rateParam` formulas, `constr` lines, `gmM`/`trG`/`unif`/`dFD` constraints, per-process MC-statistics parameters or
yields scaled by expressions is refused with the reason, as is importance sampling: nothing falls back to the CPU in
silence. The `LEP` statistic, the default of `combine -M HybridNew`, has no fits, so a GPU gains nothing there.

---

## 5. Parametric Models, `RooWorkspace` & `RooMultiPdf` Discrete Profiling

- **Unified workspace front end:** **Reads** binary `.root` `RooWorkspace` files directly via `hep-root` `0.8.0` (no ROOT required) for the verified class subset — including 1D `FastVerticalInterpHistPdf2` (including unequal-bin `text2workspace.py` `optimizeTemplateBins` layouts with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf` (`_quadraticAlgo` `-1`/`0`/`1`/`2`), `CMSHistFunc` horizontal morphing, `RooMultiVarGaussian`, nested `RooMultiPdf`, `RooHistPdf` (`intOrder` `0`–`3`), `RooGaussian`, `RooBifurGauss`, `RooCBShape`, `RooDoubleCBFast`/`RooDoubleCB`, `RooCrystalBall`, `RooVoigtian`, `RooBreitWigner`, `RooLandau`, `RooArgusBG`, `RooExponential`, `RooExpPdf`, `RooPower`, `RooPowerLawPdf`, `RooLognormal`, `RooNovosibirsk`, `RooJohnson`, `RooBernstein`, `RooChebychev`, `RooPolynomial`, `RooGenericPdf`, `RooParametricShapeBinPdf`, `RooParametricHist`, `RooFFTConvPdf`, `RooAddPdf`, `RooExtendPdf`, `RooProdPdf`, `RooUniform`, `RooGamma`, `RooModZPdf`, `RooSumTwoExpPdf`, `FastVerticalInterpHistPdf2D`/`2D2`, `CMSHistFuncWrapper`/`CMSHistErrorPropagator`, `ProcessNormalization`, `AsymPow`, `RooSpline1D`, `RooHistFunc`, `RooFormulaVar`, `RooProduct`, `RooAddition`, `RooLinearVar`, `RooRecursiveFraction`, `RooConstVar` — as well as declarative `.toml`/`.json` and HS3 `v0.2` JSON workspaces, into a common `RooWorkspaceGraph` intermediate representation. Binary `.root` `RooWorkspace` files are read only (not written back as binary workspaces); workspaces export to HS3 `v0.2` JSON (`inspect-workspace --export-hs3`) or declarative TOML. The **text-datacard path carries the broadest live-Combine parity guarantee**, while binary `.root` `RooWorkspace` decoding is limited to the verified class subset and remains experimental for untested or custom C++ workspace classes.
- **Analytic & composite PDFs (`src/pdfs/`):** 34 pure-Rust differentiable PDF kernels (42 workspace PDF defs, including Faddeeva $w(z)/w'(z)$, Chebyshev-accelerated Landau, and Gauss–Legendre / adaptive Gauss–Kronrod quadrature): `Gaussian`, `BifurGauss`, `CrystalBall`, `DoubleCrystalBall`, `Voigtian`, `BreitWigner`, `Landau`, `Argus`, `Exponential`, `ExpPdf`, `SumExp`, `SumTwoExpPdf`, `PowerLaw`, `PowerLawPdf`, `Lognormal`, `Novosibirsk`, `Johnson`, `Bernstein`, `Chebychev`, `Laurent`, `Dijet`, `ModZPdf`, `Gamma`, `Poisson`, `Uniform`, `RooSpline1D` (`CSPLINE`, `LINEAR`, `AKIMA`, `PCHIP`, `NOTAKNOT`), FFT convolution (`FftConvPdf`), `VerticalInterpPdf`, `AddPdf`, `ProdPdf`, `GenericPdf`, `HistPdf`, `ParametricHistPdf`, `ParametricShapeBinPdf`, and `FastVerticalInterpHist2DPdf`.
  - **FFT convolution sampling convention (`FftConvPdf`):** Uses a power-of-two grid (default `1024`, minimum `256`, capped at $2^{20}$) over the buffered domain padded by `0.5 * buffer_fraction * span` on each side (`buffer_fraction = 0.1` default, matching RooFit `RooFFTConvPdf::_bufFrac`), with positivity-preserving cubic-spline interpolation and exact piecewise-quartic integration. Unlike RooFit's default 100-bin cache with half-bin offset, `FftConvPdf` sits closer to the exact continuous convolution (which can differ by `~1e-3` from RooFit's coarser cache discretization).
  - **Analytic PDF naming & sign conventions:** `Laurent` is a `hep-combine` native Laurent-series PDF ($g(x) = \sum_k c_k x^{-p_k}$; RooFit/Combine have no `RooLaurent` class — CMS flashgg builds Laurent backgrounds as a `RooAddPdf` of `RooPower` components with recursive fractions). `Dijet` uses numerator exponents $g(x) = (1 - u)^{p_1} \, u^{+(p_2 + p_3\ln u + p_4\ln^2 u + p_5\ln^3 u)}$ with $u = x/\sqrt{s}$ (so falling spectra have $p_2 < 0$, opposite in sign to the CMS EXO denominator form $(1 - u)^{p_1} / u^{p_2 + p_3\ln u + \dots}$; negate $p_2, \dots, p_5$ when converting). `Bernstein::squared_coeffs` is an optional `hep-combine` positivity parameterization (`false` by default, matching `RooBernstein` / `RooBernsteinFast`).
  - **Dimensional limits:** `HistPdf` (`RooHistPdf`) supports **1D** histograms only (interpolation orders `0`–`3`); overlapping same-observable `ProdPdf` factors and conditional `ProdPdf` factors support **1D** shared/conditional observables only (factorized `ProdPdf` supports multi-D); `GenericPdf` supports up to **2** observables (and 1D bin integrals). Exceeding these limits returns an error.
- **Unbinned & binned EML (`parametric-fit`) & sideband `fit_ranges`:** Exact analytic parameter gradients, weighted-event covariance via `--asymptotic-error` (asymptotically exact Huber–White / Langenbruch sandwich covariance $H^{-1} J H^{-1}$, matching RooFit `AsymptoticError`) or `--sumw2` (RooFit `SumW2Error` $H_1^{-1} H_2 H_1^{-1}$), snapshot loading, named/disjoint sideband `fit_ranges`, and fit+pull plots.
  - **Disjoint sideband `fit_ranges` convention for top-level `RooExtendPdf`:** On named/disjoint sideband fit ranges $U$, `hep-combine` evaluates the self-consistent truncated extended likelihood with effective expected yield $N_{\text{eff}} = \sum_c \nu_c f_c(U)$ (matching RooFit `fitTo(Range(...))` to `< 1e-12` across `RooAddPdf` models). For a **standalone top-level `RooExtendPdf`**, RooFit `fitTo(Range(...))` instead evaluates $\mathrm{NLL} = N - \sum_{e \in U} \ln(N \cdot p_D(e))$ without scaling $N$ to $U$ and keeps the wrapped PDF normalized over the full observable domain $D$; `hep-combine` retains the self-consistent truncated likelihood (matching RooFit's `RooAddPdf` result), so the fitted yield and shape slope on a standalone `RooExtendPdf` differ from RooFit's `Range()` convention.
- **`RooMultiPdf` discrete profiling (`envelope-scan`, `bias-study`):**
  - Automatically identifies candidate-exclusive shape parameters (`own_params`) so inactive parameters are frozen in each sub-fit, and applies Combine's `PVAL` complexity penalty $\Delta\mathrm{NLL}_{\text{pen}}(\vec{k}) = \sum_s c_s N_{\text{param}, s, k_s}$ (default $c_s = 0.5$, i.e. $+N_{\text{param}}$ on $2\mathrm{NLL}$, matching Combine's `PenaltyScheme::PVAL`; set $c_s = 1.0$ for true Akaike `PenaltyScheme::AIC`).
  - **Four envelope strategies:**
    - `exhaustive`: exact enumeration over all $\prod_s K_s$ discrete combinations;
    - `coord`: Combine `CascadeMinimizer`-compatible cyclic coordinate descent;
    - `bnb`: depth-first Branch-and-Bound pruning using per-channel relaxed lower bounds (including analytic infima for `Gamma` count constraints) with scale-adaptive safety margins. Single-slot models (`slots.len() <= 1`) degenerate to exhaustive evaluation, and `auto` never selects `bnb` automatically. In the Rust API, `discrete::fit_discrete_bnb_audited` audits pruned leaves and falls back to exhaustive evaluation whenever a false prune or bound violation is detected.
    - `auto`: `exhaustive` up to 2,048 combinations, else `coord` (explicitly flagged).
  - **Model-averaging schemes (`ModelAveragingMethod`):** `hep-combine` explicitly distinguishes three model-averaging diagnostics alongside the discrete lower envelope:
    - `ModelAveragingMethod::PenalizedProfile`: Combine's `PVAL` penalized profile-NLL weights $w_{\vec{k}} \propto \exp(-(\mathrm{NLL}_{\vec{k}} + \sum_s c_s N_{\text{param}, s, k_s}))$ (default $c = 0.5$, accessed via `DiscreteFitResult::penalized_weights()` / `penalized_free_energy()`), with smooth free-energy curve $2\Delta\mathrm{NLL}_{\text{pen}}(\mu) = 2(\mathrm{FE}(\mu) - \min_{\mu'}\mathrm{FE}(\mu'))$;
    - `ModelAveragingMethod::Aic`: true Akaike Information Criterion weights $w_{\vec{k}} \propto \exp(-(\mathrm{NLL}_{\vec{k}} + k_{\vec{k}}))$ (always $c = 1.0$, independent of slot `PVAL` correction);
    - `ModelAveragingMethod::LaplaceEvidence`: box-integrated Laplace marginal-likelihood evidence approximation $\ln Z_m \approx -\mathrm{NLL}_m^* + \tfrac{d}{2}\ln(2\pi) - \tfrac{1}{2}\ln\det H_m + \ln\pi_m + \ln P_{\text{box}}$ using explicit user-declared priors (`LaplacePriorSpec`), closed-form 1D / GHK multidimensional truncated-Gaussian box mass $P_{\text{box}}$, and active-bound / flat-direction diagnostics (`discrete::model_average_discrete`).
  - **`bias-study`:** Automated $M \times M$ signal-injection study generating frequentist toys from every truth PDF, fitting both the discrete envelope and optional fixed candidates (`--fit-fixed`), retaining all finite-envelope toys (including toys hitting a POI bound, with explicit bound/crossing counts), and reporting median pull (with SE), pull width, mean bias, 68% coverage, and a 3-valued verdict (`Pass` / `Inconclusive` / `Fail`; `all_passed` is `true` only when every cell is `Pass`) against `--threshold` (default `0.14`).

---

## 6. High-Dimensional Inference, Interoperability & Physics Models

- **Matrix-free Krylov Newton-CG & exact HVP (`krylov-fit`):**
  - Computes exact second-order Hessian-vector products $H(\theta)v$ in $O(\text{nnz})$ via forward-over-reverse dual-number AD (`Dual { v, d }`), including exact Implicit-Function-Theorem Schur complements for profiled `autoMCStats` bin parameters, with **zero $N \times N$ matrix allocations** (the same HVP kernel also powers the cached Hessian `Metric` used across profile scans, `limits`, and `impacts`).
  - Combines Jacobi-preconditioned Conjugate Gradient with a projected trust-region outer loop and matrix-free PCG POI error extraction, tested on synthetic 1,200-bin / 600-nuisance models. Note that `krylov-fit` returns POI errors without a dense covariance matrix (so yields, pulls, and post-fit shapes use dense `fit`), and on routine `< 200`-nuisance cards dense `fit` is comparable or faster.
- **Orthogonal global-observable impacts (`global-impacts`):**
  - Implements the RABBIT / `SMP-23-002` (*EPJC* 84 (2024) 593) exact variance decomposition via a single dense or `--krylov` adjoint solve $H_{\text{prof}}\mathbf{u}_p = \mathbf{e}_p$:
    $$\sigma_{p,\text{total}}^2 = \Delta_{p,\text{stat}}^2 + \sum_{k \in \text{nuis}} \Delta_{p,k}^2 + \sum_{b \in \text{BB}} \Delta_{p,\text{BB},b}^2 + \sum_{c \in \text{constr}} \Delta_{p,c}^2,$$
    so group impacts add strictly in quadrature ($\Delta_{p,G} = \sqrt{\sum_{k \in G} \Delta_{p,k}^2}$). Includes blind-safe masked-channel derived-observable propagation.
- **HS3 `v0.2` & `pyhf v1.0.0` interoperability (`hs3`):**
  - Unified schema registry across binned (`histfactory_dist` with auxiliary observables) and parametric HS3 `v0.2` JSON, achieving `< 1e-10` own round-trip likelihood parity and tested bidirectionally against live `ROOT 6.34` `RooJSONFactoryWSTool::importJSON` / `exportJSON` (`tests/wave3a_arch_schema.rs`, using Combine-specific extension keys where CMS Combine semantics extend core HistFactory).
  - Also supports `pyhf v1.0.0` JSON schema import/export and RFC 6902 JSON Patch / HEPData patchset application (`--patch`); see [Validation & Security §4](VALIDATION_AND_BENCHMARKS.md#4-security-and-trust-boundaries) for exact `pyhf` fidelity boundaries.
- **CMS Simplified Likelihoods (`simplified`):**
  - Extracts per-bin expected backgrounds (`overall_total_M1`), covariance (`overall_total_covar`, `SLv1`, `CMS-NOTE-2017-001`), and central third moments (`overall_total_M3`, `SLv2`, `arXiv:1809.05548`) via parallel Pébay moment accumulation from any fitted model into `hep-combine`'s `"cms-simplified-likelihood"` JSON layout (with analytic Hessians for `SLv1`/`SLv2` fits, asymptotic limits, significances, and composite likelihood blocks; note this JSON layout is `hep-combine`'s own schema rather than a native HEPData or `Spey` file format).
- **Built-in & declarative physics models (`--model` / `--po` / `--model-file`):**
  - Replaces `text2workspace.py -P ... --PO ...` directly on datacards in pure Rust using differentiable `YieldScale::Expr` expressions: `default`, `multiSignalModel`, `interferenceModel`, SM Higgs $\kappa$/XS/BR models with YR4 `[120, 130]` GeV splines and `BRU` theory nuisances (`cVcF`/`kVkF`/`K3`/`K3Inv`, `c5`/`K1` & `c7`/`K2`/`K2Inv` with automatic floating `kappa_mu` when an `hmm` signal is present, `L1`, `floatingXSHiggs`, `floatingHiggsMass`/`BR`/`XSBR`, `HiggsWidth`, `TrilinearCouplingModels`, `rVrF`, `rWZrZ`), STXS (`STXSModels:stage0` matching Combine's `StageZero(denominator="WW")`, `stage0ZZ`, `STXSModels:stage0PerProc` for per-production `r_*`, `STXSModels:stage1_2`) & STXS-to-EFT/SMEFT (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`), BSM Higgs (`twoHiggs`/`twohdm` Types I–IV, `HiggsPlusBSM`, `twoHiggsUnconstrained`, `singletMixing`), di-Higgs `HHModel` (implementing the ggF 3-sample / VBF 6-sample quadratic coupling-interference algebra per `(channel, final_state)` group without the external CMS HH tool's NNLO k-factor / $\kappa$-BR / single-H corrections), plus custom zero-Python declarative TOML/JSON models.
- **Beyond-Combine & library-only subsystems:** Shared-background `signal-grid` scans (CLI, Rust API, Python) reuse the cached $r = 0$ fit/Asimov/Hessian for counting cards, merged `autoMCStats 0`, and `signal_lnn_overrides`, failing closed on per-process signal MC stats, `include-signal = 1`, and signal shape morphs. Additional Rust library APIs include horizontal/moment morphing (`src/morph.rs`), audited CRN & weighted importance-sampling `HybridNew` drivers (`src/toys/hybrid_new.rs`), box-integrated Laplace evidence (`discrete::model_average_discrete`), audited BnB (`discrete::fit_discrete_bnb_audited`), lower-envelope-checked predictor-corrector tangent continuation (`multidim::multi_dim_fit_tangent`), adjoint implicit differentiation (`differentiable::expected_significance_gradient`, `fit_poi_gradient`), and `AsymptoticValidityScore` (`likelihood::assess_asymptotic_validity`).
- **Pure-Python validation reference (`python/`, `hep-combine-ref`):**
  - Retains the original pure-Python reference package `hep-combine-ref` (`cd python && pip install -e '.[shapes,plots]'`, `python -m hep_combine_ref`, with no shadowing `hep-combine` console script) used to cross-check the core Rust likelihood to `<= 1e-12` on the core reference card (`tests/hep_combine.rs`, `tests/stats.rs`). It is frozen at the `0.2` feature set (see [Validation §2.4](VALIDATION_AND_BENCHMARKS.md#24-rust-vs-python-reference-parity-and-multi-minima-behavior)); for full `2.0` features in Python, use the native PyO3 bindings in [`bindings/python/`](../bindings/python/README.md).

---

[Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)
