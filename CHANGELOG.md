# Changelog

All notable changes to `hep-combine` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) over its declared public API surface (`hep_combine::api`, `hep_combine::error`, and crate-root re-exports).

---

## [2.0.1] - 2026-12-10

### Changed

- **Cross-platform CI & MCMC test stabilization:** Increased HMC/MH sample budgets in Linux x86_64 / macOS arm64 integration tests (`tests/wave1a_toys.rs`, `tests/wave4_cli.rs`, `tests/wave4_tier4.rs`) and relaxed wall-clock timing thresholds in shared-runner performance tests (`tests/wave2_perf_pdfs.rs`, `tests/wave3a_arch_model.rs`, `tests/wave5_rnd_signal_grid.rs`) so both CERN GitLab CI and GitHub Actions (Linux x86_64/aarch64 & macOS universal2 Python `abi3` wheels + sdist) pass cleanly.
- Library, CLI, and Python API behavior is identical to `2.0.0`.

---

## [2.0.0] - 2026-12-10

### Breaking Changes (v2.0.0)

- **Declared SemVer stability boundary:** Only `hep_combine::api`, `hep_combine::error`, and the crate-root re-exports (`load`, `fit`, `find_minima`, `read`, `Datacard`, `DatacardError`, `FitResult`, `Minimum`, `Model`, `print`, `quiet`) are SemVer-stable. Internal engine modules are marked `#[doc(hidden)]` and third-party dependency types (`hep_root`, `regex`) are removed from stable public signatures.
- **`#[non_exhaustive]` on public enums and extensible structs:** Added `#[non_exhaustive]` across `EngineError`, `hep_combine::api` enums (`ModelRef`, `ApiLimitRule`, `ApiEnvelopeStrategy`, `ApiGofAlgorithm`, `ApiToyMode`, `ApiTestStat`), Wave-5 / signal-grid / differentiable / asymptotic-validity option and result types (`SignalRates`, `SignalPointSpec`, `SignalGridOptions`, `SignalGridPointResult`, `SignalGridResult`, `AsymptoticRegime`, `AsymptoticValidityOptions`, `AsymptoticValidityScore`, `ExpectedSignificanceSensitivity`, `FitSensitivity`), `FitResult`, `HypoTestPoint`, `HybridNewOptions`, `ImportanceSamplingConfig`, `MultiDimOptions`, `LimitsOptions`, `SignificanceOptions`, `ModelAveragingMethod`, `ParameterPrior`, and `BiasStudyConfig`.
- **Typed `EngineResult<T>` on crate-root kernel APIs & removal of panicking/stringly-typed entry points:**
  - Promoted `hep_combine::load`, `hep_combine::fit`, `hep_combine::find_minima`, `Model::new`, `Model::build`, `stats::asimov_fitted`, `stats::asimov_background`, and `stats::Profile::new` to return typed `EngineResult<T>` (`Result<T, EngineError>`) instead of `Result<_, String>` or panicking.
  - Changed `Model::index` to return `Option<usize>` (instead of panicking on unknown names) and `Model::with_value` to return `EngineResult<Vec<f64>>`.
  - Removed `Model::with_poi_bounds` (use `Model::try_with_poi_bounds`) and removed `impl DerefMut for Model` (use explicit `Model::structure_mut()` so clones cannot silently deep-copy `Arc<ModelStructure>`).
  - Removed `From<String>` and `From<&str>` for `CombineError`, and restricted `CombineError::classify` to `pub(crate)` so structured error kinds never depend on nuisance names interpolated into error messages.
- **Python bindings (`bindings/python/`):**
  - Made all optional arguments after the first positional argument keyword-only across the Python API.
  - Unified `significance` / `api_significance` argument ordering across `Model`, `Workspace`, and module-level helpers.
  - Dropped legacy `Py*` aliases (`PyModel`, `PyFitResult`, `PyWorkspace`) from `__all__`.
- **Discrete model-averaging separation:** Separated CMS Combine's `PVAL` penalized profile-NLL scheme (`c = 0.5`, `ModelAveragingMethod::PenalizedProfile`) from true Akaike Information Criterion weights (`c = 1.0`, `ModelAveragingMethod::Aic`), and renamed `DiscreteFitResult::aic_weights` / `aic_free_energy` to `penalized_weights` / `penalized_free_energy`.
- **Physics-model Combine default alignment:**
  - `K1`/`K2` (`c5`/`c7`) now automatically enable a floating `kappa_mu` when the datacard contains an `hmm` ($H \to \mu\mu$) signal process (matching Combine's `LHCHCGModels.py` `promote_hmm = True`), instead of tying $H \to \mu\mu$ to `kappa_tau` by default.
  - `STXSModels:stage0` now defaults to CMS Combine's `StageZero(denominator="WW")` ratio parameterization (`mu_XS_<P>_x_BR_WW`, `mu_BR_<D>_r_BR_WW`); the per-production-mode `r_*` signal-strength model moved to `STXSModels:stage0PerProc`.
- **ROOT I/O dependency upgrade:** Upgraded `hep-root` from `0.4` to `0.8.0` (updating `ruzstd` to `0.9.1`, clearing `RUSTSEC-2026-0344`).

### Performance (Wave 2)

- **10–85× end-to-end speedups on `examples/scale_500bin/card.txt`** (500 bins / 545 parameters, Apple Silicon, vs pre-Wave-2 `v1.2.2`): global ML fit in **42.2 ms**, `AsymptoticLimits` in **0.23 s** wall (down from `2.40 s`), parallel 44-nuisance `impacts` in **0.27 s** wall (down from `23.1 s`), 50-point 1D `MultiDimFit` grid in **112.4 ms**, and 500-toy `HybridNew` in **2.11 s**.
- Added Hessian-preconditioned active-set L-BFGS-B, value-only `Model::nll()` (**2.38×** faster than `nll_and_grad()`), covariance-free `fit::minimize` with shared exact HVP `Metric`, conditional multi-start retries, parallelized `impacts`, parallel `MultiDimFit` continuation, parallel discrete envelopes, hoisted BB-lite and 2-fit per-toy loops, `PreparedPdf` / Chebyshev Landau / analytic FFT convolution, and analytic Hessians for `SLv1`/`SLv2`.

### Architecture (Wave 3)

- Split `Model` into copy-on-write `Arc<ModelStructure>` plus lightweight overlays (`DataOverlay`) and reusable evaluation scratch buffers.
- Unified yield and Barlow–Beeston-lite evaluation into a generic `YieldScalar` kernel shared across value, analytic gradient, forward-over-reverse dual-number HVP, and exact `GammaBbLite` closure + analytic Jacobian.
- Added schema-driven declarative workspace compilation, a unified HS3 `v0.2` registry with live `ROOT 6.34` `RooJSONFactoryWSTool` bidirectional round-trip tests, a single authoritative `COMMANDS` CLI registry, and typed `EngineError` propagation throughout the core engine.

### Combine Parity (Wave 4 & RC2 Hardening)

- **Binary `RooWorkspace` & analytic PDFs:** Decoded and live-verified against CMS Combine `v10.3.1` (`ROOT 6.34.10`): 1D `FastVerticalInterpHistPdf2` (including unequal-bin `text2workspace.py` `optimizeTemplateBins` layouts with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf` (`_quadraticAlgo` `-1`/`0`/`1`/`2`), `CMSHistFunc` horizontal morphing (with horizontal-before-vertical ordering and midpoint tie parity), `RooMultiVarGaussian`, nested `RooMultiPdf`, `RooHistPdf` `intOrder >= 2`, analytic PDFs (`Lognormal`, `Novosibirsk`, `Johnson`, `ExpPdf`, `PowerLawPdf`), and named/disjoint sideband `fit_ranges`.
- **Physics models:** Added LHC Higgs XS WG YR4 `[120, 130]` GeV cross-section/BR splines, `BRU` theory nuisances, `HiggsWidth`, `STXSModels` (`stage0`, `stage0ZZ`, `stage0PerProc`, `stage1_2`), `TrilinearCouplingModels`, `floatingHiggsMass`/`BR`/`XSBR`, `K1`/`K2` `kappa_mu` auto-detection, and `HHModel` (ggF 3-sample / VBF 6-sample quadratic coupling-interference algebra per `(channel, final_state)` group without external CMS HH NNLO k-factor / $\kappa$-BR / single-H corrections).
- **Toys, Combine CLI & diagnostics:** Added `-t N` toy loops across `FitDiagnostics`, `AsymptoticLimits`, `Significance`, `MultiDimFit`, and `GoodnessOfFit` (including `--toysFile` replay), Combine ROOT toys/grid I/O (`--toysFile`, `--readHybridResults`), `FitDiagnostics` non-finite `--rMin` bracketing, multi-POI and `--approx profile|hesse|robust|linear-exact|linear-newton` `impacts`, `--profile-nuisances`, `--combine-bug-compat`, `--robustHesseSave`/`Load` JSON snapshots (`FitDiagnostics`), post-fit Asimov significance, and scale-invariant EDM stationarity across `fit::minimize` and flat-valley fits.
- **Datacard exotic constraints:** Wired `gmM`, `trG`, `unif`, `dFD`, and `dFD2` end-to-end into datacard parsing, `Model`, post-fit Asimov datasets, frequentist toys, Krylov directional decomposition, and snapshots via Combine's `<name>_In` global observables (and removed them from `validate`'s unsupported list).

### Beyond-Combine R&D (Wave 5 & RC2 Hardening)

- **Shared-background `signal-grid`:** Added `hep-combine signal-grid`, `hep_combine::api::signal_grid`, and Python `signal_grid` / `Model.signal_grid` for rapid multi-mass / multi-signal hypothesis scans reusing a cached background-only fit, Asimov dataset, and factored Hessian, with bimodal-safe global S+B minimization, clean `None` bound/singular `r_err`, and fail-closed structural invariance checks.
- **Exact second-order & implicit differentiation:** Added exact dual-number full Hessian & HVP, `LinearNewton` impacts, lower-envelope-checked predictor-corrector tangent continuation scans (`multidim::multi_dim_fit_tangent`), and adjoint implicit differentiation (`expected_significance_gradient` for $\partial Z_0 / \partial(\text{yield})$ and `fit_poi_gradient` for $\partial\hat{r} / \partial(\text{yield}, n_{\text{obs}})$).
- **Asymptotic validity, audited toys & rigorous discrete profiling:** Added `AsymptoticValidityScore` (`assess_asymptotic_validity`), audited CRN and weighted importance-sampling `HybridNew` grids (preserving `w_sb`/`w_b` weights across JSON/ROOT I/O, `recompute_at_q`, `expected_metric`, and `merge_grids`, with deadlock-free metric hoisting), box-integrated Laplace Hessian-determinant model averaging (`ModelAveragingMethod::LaplaceEvidence` with truncated Gaussian box mass and active-bound/flat-direction diagnostics), envelope-based `bias-study` (retaining bound-hitting toys in coverage and reporting 3-valued `Pass`/`Inconclusive`/`Fail` verdicts), and audited Branch-and-Bound discrete profiling (`discrete::fit_discrete_bnb_audited`).

---

## [1.2.2] - 2026-12-04

- Packaged PyO3 `abi3` Python bindings for PyPI with tests and release workflow.
- Prefixed default Combine-mode ROOT outputs as `hepCombine*.root` and `hepFitDiagnostics*.root` (opt-in `--combine-filenames` for `higgsCombine*.root` / `fitDiagnostics*.root`).
- Added self-contained synthetic benchmark datacards (`examples/quick_demo/` and `examples/scale_500bin/`).
- Added explicit unofficial R&D disclaimer, v10.3.1 validation parity summary, and stabilized cross-platform HMC/MH quantile tests.

## [1.2.1] - 2026-12-04

- Condensed crates.io `README.md` and added comprehensive guides under `docs/` (`CLI_REFERENCE.md`, `EXAMPLES.md`, `STATISTICAL_METHODS.md`, `MIGRATION_FROM_COMBINE.md`, `VALIDATION_AND_BENCHMARKS.md`).

## [1.2.0] - 2026-12-03

- Renamed crate, CLI binary, Python bindings, and docs from `combine-fit` to `hep-combine`.
- Introduced structured `CombineError`, FIPS 180-4 SHA-256 `RunProvenance`, `hep_combine::api` serialization facade, decomposed `combine_cli` submodule tree, `GammaBbLite`, CRN/IS `HybridNew` prototypes, `RooFFTConvPdf`, `FastVerticalInterpHistPdf2D`, `RooModZPdf`, `RooSumTwoExpPdf`, and Round 2 audit closure.

## [1.1.0] - 2026-12-03

- Unified statistical inference behind `Likelihood` and `ProfileableLikelihood` traits.
- Added centralized `--quirks strict|safe|list` compatibility registry, table-driven Boost `program_options` parser, CMS `RooWorkspace` C++ class coverage, $O(MB)$ reverse-mode morph adjoint, regenerable live Combine oracle tier, and static musl packaging.

## [1.0.1] - 2026-12-03

- Zero-feature hardening and trust release across BB-lite pinned gradients/HVP, masked channels, parametric Asimov quadrature, discrete profiling B&B soundness, workspace parser bounds, and Combine CLI honesty.

## [1.0.0] - 2026-12-03

- First `1.0` superset release (previously published as `cardfit` through `0.3.0` and `combine-fit` through `0.3.2`): multi-POI fits, physics models, Tikhonov unfolding, ABCD, `HybridNew` / `FeldmanCousins` / Gross–Vitells LEE, parametric & `RooMultiPdf` workspaces, matrix-free Krylov HVP, RABBIT global impacts, HS3/`pyhf`, `SLv1`/`SLv2`, Bayesian/HMC, `ChannelCompatibilityCheck`, KS/AD GoF, offline HTML5 dashboard, and PyO3 Python bindings.
