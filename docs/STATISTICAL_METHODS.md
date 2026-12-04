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
- **Not yet supported in text datacards:** `gmM`, `trG`, `unif`, and `dFD`/`dFD2` legacy constraint types stop the parser cleanly (`hep-combine validate` reports them as `notSupportedByHepCombine`).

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

1. **L-BFGS-B** warm-up with exact analytic gradients and box bounds.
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
  - `impacts` finds exact $\Delta\mathrm{NLL} = 0.5$ profile-likelihood 68% endpoints for each nuisance and refits the POI at both ends in parallel, emitting CombineHarvester-compatible `impacts.json` and vector `impacts.pdf`.
  - `pulls` implements all four CMS pull conventions (`relDiffAsymErrs`, `diffPullAsym`, `unconstPullAsym`, `compatAsym`) in text, Markdown, LaTeX, or JSON.
  - `breakdown` computes sequential group-freezing stat/syst uncertainty decompositions in one command.
- **Per-bin z-scores:** Integrates the exact Poisson $\otimes$ Gaussian predictive distribution per bin (no toys required) alongside the saturated $\chi^2$.
- **`MultiDimFit`, unfolding & ABCD (`scan`, `contour`, `unfold`, `abcd`):**
  - Supports `none`, `singles`, `grid`, `contour2d`, `cross`, `random`, `fixed`, `impact`, and `mus` algorithms, negative POI bounds, `--fast-scan`, `--float-other-pois`, and multi-group scan overlays.
  - `unfold` adds Tikhonov 0th/1st/2nd-order derivative regularization ($\tau = 1/\delta^2$), parallel L-curve scans, bin-width scaling, and Asimov bias closure tests.
  - `abcd` constructs correlated 4-region ABCD / transfer-factor models from declarative TOML/JSON specs.
- **Publication plots (`plots` feature, default on):** Vector PDF/SVG and raster PNG rendering (using bundled Bitstream Vera Sans font) for 2D exclusion maps (viridis cross-section limits with magenta expected $\pm 1\sigma$ and black observed contours), 1D limit bands, grouped data/background stack plots with ratio panels, pulls, impacts, 1D scans, 2D contours, GoF distributions, parametric fits, discrete envelopes, and bias studies.

---

## 4. Frequentist Toys, GoF, Bayesian/HMC & Channel Compatibility

- **Parallel toy engine (`toys`, `hybrid-limits`, `feldman-cousins`, `lee`):**
  - Bit-reproducible SplitMix64 per-toy seed derivation (`derive_toy_seed`) guarantees identical results regardless of `rayon` thread count.
  - Supports frequentist parametric bootstrap (`--mode frequentist`), prior-predictive / Cousins–Highland (`--mode prior`), and stat-only (`--mode no-syst`) toys.
  - **`HybridNew`:** Implements all six test statistics (`LHC`, `LHCFC`, `Profile`, `LEP`, `TEV`, `MLZ`), Combine `main` (`684754e`) AND-convergence (`r_abs_acc = 0.0`, `r_rel_acc = 0.05`, fixing Combine `v11.1.0`'s premature OR-stopping at small $r$), common random numbers (CRN) and importance-sampling variance reduction, race-free JSON grid persistence/merging (`--grid-out`, `--from-grid`), and bug-free `--expectedFromGrid` quantile extraction.
  - **`FeldmanCousins`:** Parallel 1D/2D unified confidence belt construction.
  - **Gross–Vitells LEE (`lee`):** Exact trial-factor and global $p$-value calculation from 1D scan upcrossings at reference level $c_0$.
- **Goodness-of-Fit (`gof`, `GoodnessOfFit`):**
  - Toy-calibrated Baker–Cousins `saturated` likelihood ratio, discrete-bin Kolmogorov–Smirnov (`KS`), and Anderson–Darling (`AD`) statistics with empirical $p$-value, binomial error, and quantiles.
- **Bayesian inference (`bayesian`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`):**
  - Supports `flat`, objective Fisher-information `jeffreys`, `log-uniform`, and truncated `gaussian` POI priors, and `upper`, `central`, and exact `hpd` credible intervals.
  - `simple`: adaptive 15-point Gauss–Kronrod (G7/K15) quadrature for 0–3 free nuisances (log-sum-exp stabilized).
  - `toymc`: parallel prior marginalization with corrected batch SEM (fixing Combine `BayesianToyMC.cc:107`'s double-division bug).
  - `mcmc` / `hmc`: parallel multi-chain Metropolis–Hastings (Hessian-covariance proposal with Robbins–Monro adaptation) and **Hessian-preconditioned Hamiltonian Monte Carlo** using exact analytic gradients, unconstrained bijection transforms with exact log-Jacobians, Hoffman–Gelman dual averaging, split-$\hat{R}$, Geyer autocorrelation ESS, divergence counts, and `--chains-json` (`debugChains.py` replacement).
- **`ChannelCompatibilityCheck` (`ccc`):**
  - Splits the primary POI into per-channel or per-group `r_<group>` parameters with shared correlated nuisances, computing $\chi^2_{\text{compat}} = 2(\mathrm{NLL}_{\text{nom}} - \mathrm{NLL}_{\text{alt}})$, exact $\chi^2$ $p$-value, Hesse uncertainties, and parallel Minos $1\sigma$ intervals.

---

## 5. Parametric Models, `RooWorkspace` & `RooMultiPdf` Discrete Profiling

- **Unified workspace front end:** Loads binary `.root` `RooWorkspace` files directly via `hep-root` (no ROOT required), physicist-friendly declarative `.toml`/`.json` workspaces, and HS3 `v0.2` JSON into a common `RooWorkspaceGraph` intermediate representation, with lossless HS3 `v0.2` export (`inspect-workspace --export-hs3`).
- **Analytic & composite PDFs (`src/pdfs/`):** Pure-Rust differentiable implementations (including Faddeeva $w(z)/w'(z)$, steepest-descent Landau, and Gauss–Legendre / adaptive Gauss–Kronrod quadrature) of `Gaussian`, `BifurGauss`, `CrystalBall`, `DoubleCrystalBall`, `Voigtian`, `BreitWigner`, `Landau`, `Argus`, `Exponential`, `SumExp`, `SumTwoExpPdf`, `PowerLaw`, `Bernstein`, `Chebychev`, `Laurent`, `Dijet`, `ModZPdf`, `Gamma`, `Poisson`, `Uniform`, `RooSpline1D` (`CSPLINE`, `LINEAR`, `AKIMA`, `PCHIP`, `NOTAKNOT`), FFT convolution (`FftConvPdf`), `AddPdf`, `ProdPdf`, `GenericPdf`, `HistPdf`, `ParametricHistPdf`, and `ParametricShapeBinPdf`.
- **Unbinned & binned EML (`parametric-fit`):** Exact analytic parameter gradients, weighted-event `SumW2Error` sandwich covariance (`--sumw2`), snapshot loading, and fit+pull plots.
- **`RooMultiPdf` discrete profiling (`envelope-scan`, `bias-study`):**
  - Automatically identifies candidate-exclusive shape parameters (`own_params`) so inactive parameters are frozen in each sub-fit, and applies Combine's exact AIC-style complexity penalty $\Delta\mathrm{NLL}_{\text{pen}}(\vec{k}) = \sum_s c_s N_{\text{param}, s, k_s}$ (default $c_s = 0.5$, i.e. $+N_{\text{param}}$ on $2\mathrm{NLL}$).
  - **Four envelope strategies:**
    - `exhaustive`: exact enumeration over all $\prod_s K_s$ discrete combinations;
    - `coord`: Combine `CascadeMinimizer`-compatible cyclic coordinate descent;
    - `bnb`: exact depth-first Branch-and-Bound pruning using provably sound per-channel lower bounds with scale-adaptive safety margins;
    - `auto`: `exhaustive` up to 2,048 combinations, else `coord` (explicitly flagged).
  - **Laplace-BMA diagnostic:** Computes smooth Akaike/Laplace model-averaged $2\Delta\mathrm{NLL}_{\text{BMA}}(\mu) = -2\ln\sum_{\vec{k}} \exp(-\mathrm{NLL}_{\text{pen}}(\mu; \vec{k}))$ alongside the exact discrete lower envelope.
  - **`bias-study`:** Automated $M \times M$ signal-injection study generating frequentist toys from every truth PDF, fitting both the discrete envelope and optional fixed candidates (`--fit-fixed`), and reporting median pull, pull width, mean bias, 68% coverage, and pass/fail status against `--threshold` (default `0.14`).

---

## 6. Mega-Scale Inference, Interoperability & Physics Models

- **Matrix-free Krylov Newton-CG (`krylov-fit`):**
  - Computes exact second-order Hessian-vector products $H(\theta)v$ in $O(\text{nnz})$ via forward-over-reverse dual-number AD (`Dual { v, d }`), including exact Implicit-Function-Theorem Schur complements for profiled `autoMCStats` bin parameters, with **zero $N \times N$ matrix allocations**.
  - Combines Jacobi-preconditioned Conjugate Gradient with a projected trust-region outer loop and matrix-free PCG POI covariance extraction, scaling cleanly to $1{,}000+$ nuisances.
- **Orthogonal global-observable impacts (`global-impacts`):**
  - Implements the RABBIT / `SMP-23-002` (*EPJC* 84 (2024) 593) exact variance decomposition via a single dense or `--krylov` adjoint solve $H_{\text{prof}}\mathbf{u}_p = \mathbf{e}_p$:
    $$\sigma_{p,\text{total}}^2 = \Delta_{p,\text{stat}}^2 + \sum_{k \in \text{nuis}} \Delta_{p,k}^2 + \sum_{b \in \text{BB}} \Delta_{p,\text{BB},b}^2 + \sum_{c \in \text{constr}} \Delta_{p,c}^2,$$
    so group impacts add strictly in quadrature ($\Delta_{p,G} = \sqrt{\sum_{k \in G} \Delta_{p,k}^2}$). Includes blind-safe masked-channel derived-observable propagation.
- **HS3 `v0.2` & `pyhf v1.0.0` interoperability (`hs3`):**
  - Bidirectional HS3 `v0.2` JSON (`histfactory_dist`, functions, domains, analyses) achieving `< 1e-10` round-trip likelihood parity, plus ATLAS/HEPData `pyhf v1.0.0` JSON import/export and RFC 6902 JSON Patch / HEPData patchset application (`--patch`).
  - See [Validation & Security §4](VALIDATION_AND_BENCHMARKS.md#4-security-and-trust-boundaries) for exact `pyhf` fidelity boundaries.
- **CMS Simplified Likelihoods (`simplified`):**
  - Extracts per-bin expected backgrounds (`overall_total_M1`), covariance (`overall_total_covar`, `SLv1`, `CMS-NOTE-2017-001`), and central third moments (`overall_total_M3`, `SLv2`, `arXiv:1809.05548`) via parallel Pébay moment accumulation from any fitted model.
  - Directly fits and computes asymptotic limits and significances from saved CMS HEPData / `Spey` `SLv1`/`SLv2` JSON files, and supports composite likelihood blocks combining full models with external simplified blocks.
- **Built-in & declarative physics models (`--model` / `--po` / `--model-file`):**
  - Replaces `text2workspace.py -P ... --PO ...` directly in pure Rust using differentiable `YieldScale::Expr` expressions: `default`, `multiSignalModel`, `interferenceModel`, SM Higgs $\kappa$/XS/BR models (`cVcF`/`kVkF`/`K3`/`K3Inv`, `c5`/`K1`, `c7`/`K2`/`K2Inv`, `floatingXSHiggs`, `rVrF`, `rWZrZ`), STXS-to-EFT/SMEFT (`stxs_eft`, `STXStoEFTModel`, `STXStoSMEFTModel`), BSM Higgs (`twoHiggs`/`twohdm` Types I–IV, `HiggsPlusBSM`, `twoHiggsUnconstrained`, `singletMixing`), plus custom zero-Python declarative TOML/JSON models.
- **Pure-Python validation reference (`python/`):**
  - Retains the original pure-Python reference (`cd python && pip install -e '.[shapes,plots]'`, `python -m hep_combine`) used to validate the core likelihood to `1e-15`. Note that the pure-Python reference reflects the `0.2` feature set (see [Validation §2.3](VALIDATION_AND_BENCHMARKS.md#23-rust-vs-python-reference-parity-and-multi-minima-behavior)); for full `1.x` features in Python, use the native PyO3 bindings in [`bindings/python/`](../bindings/python/README.md).

---

[Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)
