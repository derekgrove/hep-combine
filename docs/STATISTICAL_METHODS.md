# Statistical Methods & Architecture

> [Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · **Statistical Methods** · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)

This reference describes the statistical models, datacard semantics, optimization algorithms, and inference procedures implemented in `hep-combine`.

---

## 1. Datacard Parsing & Parameter Construction

`hep-combine` reads standard CMS Combine text datacards directly without `text2workspace.py`:

- **Supported directives:** `bin`/`observation`, process block (`bin`/`process`/`process`/`rate`), `lnN` (symmetric and asymmetric `down/up`), `lnU`, `gmN`, multi-bin shape histograms (`shapes`, `shape`, `shapeN`, `shapeU`, `shape?`), `rateParam` (constant with optional `[min,max]` or mathematical formula with arguments; channel and process fields are glob patterns if either contains `*`, literal names otherwise — matching Combine, where a line targeting a `(bin, process)` cell absent from the card scales nothing), `extArg` (floating, ranged, or held via `[const]`), `flatParam`, `param` (symmetric or asymmetric `-down/+up`), `constr` (formula constraints), `discrete` (`RooMultiPdf` indices), `nuisance edit`, `autoMCStats`, and `group` (`=` defines, `+=` appends).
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
- **Not yet supported in text datacards:** `gmM`, `trG`, `unif`, and `dFD`/`dFD2` legacy constraint types stop the parser cleanly (`hep-combine validate` reports them as `notSupportedByHepCombine`). *(Note: `src/exotic_pdfs.rs` implements experimental library APIs for these constraints, not wired to datacard parsing or CLI flags.)*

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
- **Explicit global observables:** Every Gaussian, bifurcated-Gaussian, and Poisson (`gmN` / per-process MC-stat) constraint stores its global observable explicitly so Asimov datasets and frequentist toys match Combine's `asimovDatasetWithFit` construction.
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
  - Yield uncertainties use deterministic linear Jacobian propagation by default, or `--toys N` draws matching Combine: post-fit from the fit covariance; pre-fit from exact prior densities (Gaussian, Gamma for Poisson/`gmN`/per-process MC-stat constraints, uniform for `lnU`/`shapeU`). For `autoMCStats`, each draw updates every bin's MC error and process shift shares dynamically (`CMSHistErrorPropagator`).
- **Impacts & pulls (`impacts`, `pulls`, `breakdown`):**
  - `impacts` is parallelized across nuisances via `rayon` with a shared cached Hessian `Metric`, finding exact $\Delta\mathrm{NLL} = 0.5$ profile-likelihood 68% endpoints for each nuisance and refitting the POI at both ends, emitting CombineHarvester-compatible `impacts.json` and vector `impacts.pdf`.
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
  - **`HybridNew`:** Implements all six test statistics (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`), Combine `main` (`684754e`) AND-convergence (`r_abs_acc = 0.0`, `r_rel_acc = 0.05`, fixing Combine `v11.1.0`'s premature OR-stopping at small $r$), race-free JSON grid persistence/merging (`--grid-out`, `--from-grid`), and `--expectedFromGrid` quantile extraction. In `combine -M HybridNew`, omitting `--LHCmode` defaults to `(LEP, prior-predictive, CLs)` matching CMS Combine `v10.3.1` (pass `--LHCmode LHC-limits` for LHC $\tilde{q}_\mu$ frequentist toys). *(Note: common random numbers `hybrid_new_limit_crn` and importance-sampling toy variance-reduction engines exist as library/experimental APIs in `src/toys/hybrid_new.rs`, not yet wired to CLI flags.)*
  - **`FeldmanCousins`:** Parallel 1D/2D unified confidence belt construction.
  - **Gross–Vitells LEE (`lee`):** Exact trial-factor and global $p$-value calculation from 1D scan upcrossings at reference level $c_0$.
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

---

## 5. Parametric Models, `RooWorkspace` & `RooMultiPdf` Discrete Profiling

- **Unified workspace front end:** **Reads** binary `.root` `RooWorkspace` files directly via `hep-root` `0.8.0` (no ROOT required) for the supported class subset (`RooGaussian`, `RooBifurGauss`, `RooCBShape`, `RooDoubleCBFast`/`RooDoubleCB`, `RooCrystalBall`, `RooVoigtian`, `RooBreitWigner`, `RooLandau`, `RooArgusBG`, `RooExponential`, `RooPower`, `RooBernstein`, `RooChebychev`, `RooPolynomial`, `RooGenericPdf`, `RooHistPdf`, `RooParametricShapeBinPdf`, `RooParametricHist`, `RooFFTConvPdf`, `RooAddPdf`, `RooExtendPdf`, `RooProdPdf`, `RooMultiPdf`, `RooUniform`, `RooGamma`, `RooModZPdf`, `RooSumTwoExpPdf`, `FastVerticalInterpHistPdf2D`/`2D2`, `CMSHistFunc`/`CMSHistFuncWrapper`/`CMSHistErrorPropagator`, `ProcessNormalization`, `AsymPow`, `RooSpline1D`, `RooHistFunc`, `RooFormulaVar`, `RooProduct`, `RooAddition`, `RooLinearVar`, `RooRecursiveFraction`, `RooConstVar`), as well as declarative `.toml`/`.json` and HS3 `v0.2` JSON workspaces, into a common `RooWorkspaceGraph` intermediate representation. Binary `.root` `RooWorkspace` files are read only (not written back as binary workspaces); workspaces export to HS3 `v0.2` JSON (`inspect-workspace --export-hs3`) or declarative TOML. Note that 1D `FastVerticalInterpHistPdf2` (non-`autoMCStats` `text2workspace.py` template PDFs) is not decoded from binary workspaces — pass the text datacard directly instead.
- **Analytic & composite PDFs (`src/pdfs/`):** Pure-Rust differentiable implementations (including Faddeeva $w(z)/w'(z)$, Chebyshev-accelerated Landau, and Gauss–Legendre / adaptive Gauss–Kronrod quadrature) of `Gaussian`, `BifurGauss`, `CrystalBall`, `DoubleCrystalBall`, `Voigtian`, `BreitWigner`, `Landau`, `Argus`, `Exponential`, `SumExp`, `SumTwoExpPdf`, `PowerLaw`, `Bernstein`, `Chebychev`, `Laurent`, `Dijet`, `ModZPdf`, `Gamma`, `Poisson`, `Uniform`, `RooSpline1D` (`CSPLINE`, `LINEAR`, `AKIMA`, `PCHIP`, `NOTAKNOT`), FFT convolution (`FftConvPdf`), `AddPdf`, `ProdPdf`, `GenericPdf`, `HistPdf`, `ParametricHistPdf`, and `ParametricShapeBinPdf`.
  - **FFT convolution sampling convention (`FftConvPdf`):** Uses a power-of-two grid (default `1024`, minimum `256`, capped at $2^{20}$) over the buffered domain padded by `0.5 * buffer_fraction * span` on each side (`buffer_fraction = 0.1` default, matching RooFit `RooFFTConvPdf::_bufFrac`), with positivity-preserving cubic-spline interpolation and exact piecewise-quartic integration. Unlike RooFit's default 100-bin cache with half-bin offset, `FftConvPdf` sits closer to the exact continuous convolution (which can differ by `~1e-3` from RooFit's coarser cache discretization).
  - **Analytic PDF naming & sign conventions:** `Laurent` is a `hep-combine` native Laurent-series PDF ($g(x) = \sum_k c_k x^{-p_k}$; RooFit/Combine have no `RooLaurent` class — CMS flashgg builds Laurent backgrounds as a `RooAddPdf` of `RooPower` components with recursive fractions). `Dijet` uses numerator exponents $g(x) = (1 - u)^{p_1} \, u^{+(p_2 + p_3\ln u + p_4\ln^2 u + p_5\ln^3 u)}$ with $u = x/\sqrt{s}$ (so falling spectra have $p_2 < 0$, opposite in sign to the CMS EXO denominator form $(1 - u)^{p_1} / u^{p_2 + p_3\ln u + \dots}$; negate $p_2, \dots, p_5$ when converting). `Bernstein::squared_coeffs` is an optional `hep-combine` positivity parameterization (`false` by default, matching `RooBernstein` / `RooBernsteinFast`).
  - **Dimensional limits:** `HistPdf` (`RooHistPdf`) supports **1D** histograms only (interpolation order 0 or 1); overlapping same-observable `ProdPdf` factors and conditional `ProdPdf` factors support **1D** shared/conditional observables only (factorized `ProdPdf` supports multi-D); `GenericPdf` supports up to **2** observables (and 1D bin integrals). Exceeding these limits returns an error.
- **Unbinned & binned EML (`parametric-fit`):** Exact analytic parameter gradients, weighted-event covariance via `--asymptotic-error` (asymptotically exact Huber–White / Langenbruch sandwich covariance $H^{-1} J H^{-1}$, matching RooFit `AsymptoticError`) or `--sumw2` (RooFit `SumW2Error` $H_1^{-1} H_2 H_1^{-1}$), snapshot loading, and fit+pull plots.
- **`RooMultiPdf` discrete profiling (`envelope-scan`, `bias-study`):**
  - Automatically identifies candidate-exclusive shape parameters (`own_params`) so inactive parameters are frozen in each sub-fit, and applies Combine's exact AIC-style complexity penalty $\Delta\mathrm{NLL}_{\text{pen}}(\vec{k}) = \sum_s c_s N_{\text{param}, s, k_s}$ (default $c_s = 0.5$, i.e. $+N_{\text{param}}$ on $2\mathrm{NLL}$).
  - **Four envelope strategies:**
    - `exhaustive`: exact enumeration over all $\prod_s K_s$ discrete combinations;
    - `coord`: Combine `CascadeMinimizer`-compatible cyclic coordinate descent;
    - `bnb`: depth-first Branch-and-Bound pruning using per-channel relaxed lower bounds with scale-adaptive safety margins. Pruning soundness requires each non-convex per-channel relaxation to reach its global minimum (multi-start heuristics are used; pruned subtrees are not exhaustively audited, and bounds loosen when a shared POI couples many channels). Single-slot models (`slots.len() <= 1`) degenerate to exhaustive evaluation, and `auto` never selects `bnb` automatically.
    - `auto`: `exhaustive` up to 2,048 combinations, else `coord` (explicitly flagged).
  - **AIC-weighted model average diagnostic:** Computes smooth Akaike-weighted penalized profile-NLL model-averaged $2\Delta\mathrm{NLL}_{\text{AIC}}(\mu) = 2\bigl(\mathrm{FE}(\mu) - \min_{\mu'}\mathrm{FE}(\mu')\bigr)$ with $\mathrm{FE}(\mu) = -\ln\sum_{\vec{k}} \exp(-\mathrm{NLL}_{\text{pen}}(\mu; \vec{k}))$ and weights $w_{\vec{k}} \propto \exp(-\Delta\mathrm{NLL}_{\text{pen}}(\vec{k}))$ alongside the exact discrete lower envelope (note: pure Akaike weights over penalized profile NLLs, without a Laplace Hessian-determinant or prior-volume Occam factor).
  - **`bias-study`:** Automated $M \times M$ signal-injection study generating frequentist toys from every truth PDF, fitting both the discrete envelope and optional fixed candidates (`--fit-fixed`), and reporting median pull, pull width, mean bias, 68% coverage, and pass/fail status against `--threshold` (default `0.14`).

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
  - Replaces `text2workspace.py -P ... --PO ...` directly on datacards in pure Rust using differentiable `YieldScale::Expr` expressions: `default`, `multiSignalModel`, `interferenceModel`, SM Higgs $\kappa$/XS/BR models (`cVcF`/`kVkF`/`K3`/`K3Inv`, `c5`/`K1`, `c7`/`K2`/`K2Inv`, `floatingXSHiggs`, `rVrF`, `rWZrZ`), STXS-to-EFT/SMEFT (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`), BSM Higgs (`twoHiggs`/`twohdm` Types I–IV, `HiggsPlusBSM`, `twoHiggsUnconstrained`, `singletMixing`), plus custom zero-Python declarative TOML/JSON models.
- **Library-only / experimental subsystems:** `exotic_pdfs` (`gmM`/`trG`/`unif`/`dFD` constraints), horizontal/moment morphing (`src/morph.rs`), and CRN / importance-sampling toy variance-reduction drivers (`src/toys/hybrid_new.rs`) are available as Rust library APIs and are not yet wired into datacard parsing or CLI flags.
- **Pure-Python validation reference (`python/`, `hep-combine-ref`):**
  - Retains the original pure-Python reference package `hep-combine-ref` (`cd python && pip install -e '.[shapes,plots]'`, `python -m hep_combine_ref`, with no shadowing `hep-combine` console script) used to cross-check the core Rust likelihood to `<= 1e-12` on the core reference card (`tests/hep_combine.rs`, `tests/stats.rs`). It is frozen at the `0.2` feature set (see [Validation §2.4](VALIDATION_AND_BENCHMARKS.md#24-rust-vs-python-reference-parity-and-multi-minima-behavior)); for full `1.x` features in Python, use the native PyO3 bindings in [`bindings/python/`](../bindings/python/README.md).

---

[Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)
