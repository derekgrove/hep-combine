# hep-combine

Pure safe Rust (`#![forbid(unsafe_code)]`) CMS Combine statistical analysis and combination engine: maximum-likelihood fits, pulls, pre/post-fit yields, parallel profile-likelihood impacts, `AsymptoticLimits`, parallel `HybridNew`, discovery significances, goodness-of-fit, Bayesian & HMC credible intervals, `RooMultiPdf` discrete profiling, HS3 `v0.2` / `pyhf` interoperability, CMS Simplified Likelihoods (`SLv1`/`SLv2`), and publication-ready plots — with **zero ROOT or CMSSW installation**. Binary ROOT shape histograms and supported `RooWorkspace` files are read directly (and ROOT limit/diagnostic output files are written directly) via [`hep-root`](https://crates.io/crates/hep-root) `0.8.0`; `RooWorkspace` inputs are read (not written back as binary `.root` workspaces) and exported to HS3 `v0.2` JSON or declarative TOML.

`hep-combine` implements the CMS Combine likelihood (CLI option surface tracks Combine `v10.3.1` / `v11.1.0`; stored numerical oracles are measured against live CMS Combine `v10.3.1`, ROOT `6.34.10`). On the tracked synthetic 500-bin / 545-parameter benchmark card (`examples/scale_500bin/card.txt`, Apple Silicon), a full global fit takes **15 ms** (**10.8 ms** warm), `AsymptoticLimits` takes **0.13 s**, and parallel 44-nuisance `impacts` takes **0.13 s**. Matrix-free exact Hessian-vector products (`krylov-fit`, `global-impacts --krylov`, exact full Hessian, `LinearNewton` impacts, lower-envelope-checked predictor-corrector tangent continuation scans, and adjoint implicit differentiation `dZ_0/d(yield)`) avoid finite-difference step tuning and dense $N \times N$ allocation on high-dimensional models. It provides a Combine-style `combine` CLI mode, 41 native single-step subcommands (including shared-background `signal-grid` mass scans), a SemVer-stable `2.x` Rust library facade (`hep_combine::api`) with portable exact HS3 `v0.2` (`pyhs3`/JAX + ROOT verified) and FIPS 180-4 SHA-256 run provenance, GIL-released Python bindings (`bindings/python/`), and a frozen v0.2 pure-Python reference package (`python/`, `hep-combine-ref`).

Minimum Rust version: `1.91`. The `plots` feature (vector PDF/SVG and PNG rendering via bundled DejaVu Sans fonts) is enabled by default; pass `--no-default-features` for a leaner headless build. Parallel runs are bit-reproducible per platform (independent of `rayon` thread count; minor ULP differences across OS/architecture `libm` implementations can shift MCMC trajectories). *(Previously published as `cardfit` through `0.3.0` and `combine-fit` through `0.3.2`.)*

> **Disclaimer — Unofficial Implementation (R&D Use Only):** `hep-combine` is an **independent, unofficial** implementation of CMS Combine and is not affiliated with or endorsed by the CMS Collaboration or the official Combine development team. **Results computed with `hep-combine` are not certified for published analyses** and should not be used directly as final collaboration results. Its intended role is as an ultra-fast R&D, iteration, and datacard-debugging tool — letting you explore fits, limits, pulls, impacts, and datacard health in a fraction of the time — before running your finalized datacards through official [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) to produce final published numbers.
>
> For confidence during R&D, `hep-combine` includes tracked numerical oracles against live **CMS Combine `v10.3.1`** (ROOT `6.34.10` / `6.30.07`) and live ROOT `6.34` `RooJSONFactoryWSTool` HS3 round-trip tests; see Section 5 below for both repo-reproducible measurements and clearly version-stamped historical sweeps. If you observe any unexpected behavior or discrepancy relative to official Combine, please report it to the developer by opening an issue on [GitLab](https://gitlab.cern.ch/dgrove/hep-combine/-/issues) or [GitHub](https://github.com/derekgrove/hep-combine/issues).

## 1. Quickstart & installation

Install the CLI binary (or add `hep-combine` as a Rust library dependency):

```sh
cargo install hep-combine                        # CLI with PDF/SVG/PNG plots (default)
cargo install hep-combine --no-default-features  # headless CLI without plotting deps
cargo install hep-combine --features gpu         # adds --backend gpu for toys (Metal on macOS, CUDA on Linux and Windows)
```

```toml
[dependencies]
hep-combine = "2.0"
```

Run native single-step subcommands directly on a text datacard, or symlink `combine` for a Combine-style CLI (writes safety-prefixed `hepCombine*.root` / `hepFitDiagnostics*.root` by default so official Combine files are never overwritten; pass `--combine-filenames` to write `higgsCombine*.root` / `fitDiagnostics*.root`):

```sh
hep-combine validate    card.txt --official-json validation.json   # ValidateDatacards.py + model checks
hep-combine fit         card.txt --fix r=0 --starts 40             # B-only fit across 41 starts
hep-combine limits      cards/*.txt --json limits.json --provenance
hep-combine diagnostics card.txt --out diag/ --toys 200 --do95

# Combine-style CLI (writes real uncompressed ROOT files without ROOT; add --combine-filenames for higgsCombine*.root)
ln -s "$(which hep-combine)" combine
./combine -M AsymptoticLimits card.txt -m 125 -n .demo
```

## 2. Commands & capabilities

### Native `hep-combine` subcommands

| Category | Commands | Highlights |
|---|---|---|
| Core fits & limits | `fit`, `limits`, `significance`, `signal-grid`, `scan`, `contour`, `unfold`, `abcd` | Hessian-preconditioned active-set L-BFGS-B + exact Newton, shared-background multi-signal grid scans (`signal-grid`), multi-start minima (`--starts`), CLs/`Pmu`, q̃μ/qμ, Tikhonov unfolding, 4-region ABCD, `--provenance` |
| Diagnostics & plots | `diagnostics`, `impacts`, `pulls`, `breakdown`, `postfit-shapes`, `fast-scan`, `html-report`, `plot-limits`, `plot-scan`, `plot-gof` | Pre/post-fit yields & `TH1`/`TH2` shapes, optional profiled nuisance intervals (`--profile-nuisances`), all 4 CMS pull definitions (+ opt-in `--combine-bug-compat`), parallel single/multi-POI impacts (`--approx profile\|hesse\|robust\|linear-exact\|linear-newton`), stat/syst breakdown, offline HTML5 dashboard, PDF/SVG/PNG plots |
| Toys, GoF, Bayesian & compatibility | `hybrid-limits`, `feldman-cousins`, `gof`, `toys`, `lee`, `bayesian`, `ccc`, `batch-script` | Parallel SplitMix64 `HybridNew` with race-free JSON grid merging, Feldman–Cousins bisection & range extension, `saturated`/`KS`/`AD` GoF, Gross–Vitells LEE, Gauss–Kronrod/ToyMC/MH/Preconditioned HMC, `ChannelCompatibilityCheck`, Condor/Slurm campaigns, optional fits of toys on a GPU (`--backend gpu`, `--features gpu`) |
| Parametric & `RooMultiPdf` | `inspect-workspace`, `parametric-fit`, `envelope-scan`, `bias-study` | Binary `.root` `RooWorkspace` reader (verified subset — experimental for untested/custom C++ classes: 1D `FastVerticalInterpHistPdf2` incl. unequal-bin `text2workspace.py`, `VerticalInterpPdf`, `CMSHistSum`, `CMSHistFunc` horizontal morphing, `RooMultiVarGaussian`, nested `RooMultiPdf`, `RooHistPdf` `intOrder >= 2`, named/sideband fit ranges) + declarative `.toml`/`.json` + HS3 `v0.2`; 34 analytic/composite PDF kernels (42 workspace PDF defs incl. `Lognormal`, `Novosibirsk`, `Johnson`, `ExpPdf`, `PowerLawPdf`, FFT conv); unbinned EML + `--sumw2` & `--asymptotic-error`; Branch-and-Bound envelopes, penalized-profile (`PVAL`) / AIC model average, envelope-based $M \times M$ bias studies with SEs |
| High-dimensional, interop & reinterpretation | `krylov-fit`, `global-impacts`, `hs3`, `simplified` | Matrix-free dual-number exact HVP & Newton-CG ($O(\text{nnz})$), RABBIT orthogonal global-observable impacts, bidirectional HS3 `v0.2` (ROOT `6.34` `RooJSONFactoryWSTool` round-trip tested) & `pyhf v1.0.0` JSON (with RFC 6902 patchsets), `hep-combine` `cms-simplified-likelihood` `SLv1`/`SLv2` JSON (`overall_total_M3`) |
| Validation & card tooling | `summary`, `lint`, `validate`, `combine-cards`, `prune-card`, `quirks`, `migrate`, `combine` | All 11 `ValidateDatacards.py` rules + full Combine/Hessian checks, datacard `gmM`/`trG`/`unif`/`dFD`/`dFD2` exotic constraints (with `<name>_In` global observables), YR4 `[120, 130]` GeV Higgs splines + `BRU` nuisances + Combine physics models (`STXSModels:stage0`/`stage0ZZ`/`stage0PerProc`/`stage1_2`, `HiggsWidth`, `TrilinearCouplingModels`, `floatingHiggsMass`/`BR`/`XSBR`, `K1`/`K2` with auto `kappa_mu`) + di-Higgs `HHModel` (ggF/VBF quadratic coupling-interference algebra per `(channel, final_state)` group without external CMS HH NNLO k-factor / $\kappa$-BR / single-H corrections), `combineCards.py` + PR #1238 pruning, `pruneUncerts`, quirk registry & migration cheat-sheet |

*Library-only / API features:* Exact full Hessian (`krylov::exact_hessian`), audited CRN and weighted importance-sampling toy modes (`HybridNewOptions::with_crn` / `with_importance_sampling`, preserving weights across grid merging and JSON/ROOT round-trips), box-integrated Laplace Hessian-determinant model averaging (with user-declared priors and active-bound/flat-direction diagnostics via `discrete::model_average_discrete`), Branch-and-Bound pruned-leaf certification (`discrete::fit_discrete_bnb_audited`), 1D/2D lower-envelope-checked predictor-corrector tangent continuation scans (`multidim::multi_dim_fit_tangent`), implicit differentiation (`differentiable::expected_significance_gradient`, `fit_poi_gradient`), and asymptotic validity scoring (`likelihood::assess_asymptotic_validity`) are exposed through the Rust library API (with `signal_grid`, `expected_significance_gradient`, `fit_poi_gradient`, and `asymptotic_validity` also exposed in the PyO3 Python bindings).

### Combine-style `combine -M <Method>` modes

All 14 methods below run via `hep-combine combine -M <Method>` (or a `combine` symlink) directly on binned text datacards without `text2workspace.py`; **the text-datacard path carries the broadest live-Combine parity guarantee**. On binary `.root` `RooWorkspace` inputs, decoding covers the verified class subset — including 1D `FastVerticalInterpHistPdf2` (including unequal-bin `text2workspace.py` workspaces with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf`, `RooMultiVarGaussian`, `CMSHistFunc` horizontal morphing, nested `RooMultiPdf`, and `RooHistPdf` `intOrder >= 2` (live-verified against Combine `v10.3.1`), while remaining experimental for untested or custom C++ classes — and declarative/HS3 parametric inputs; 5 methods (`FitDiagnostics`/`MaxLikelihoodFit`, `MultiDimFit`, `Significance`/`ProfileLikelihood`, `AsymptoticLimits`, `GenerateOnly`) are supported on workspaces. `--physicsModel`/`--PO` apply to datacards only (refused on already-compiled workspaces).

By default, output ROOT files are prefixed with `hepCombine` / `hepFitDiagnostics` so R&D runs never overwrite official CMS Combine files; pass `--combine-filenames` (or `--higgsCombineName`) to write `higgsCombine*.root` / `fitDiagnostics*.root`. `MultiDimFit --algo impact -P <nuis>` writes `combineTool.py`-compatible stage rows, and `--toysFile` / `--readHybridResults` decode real CMS Combine `toys/toy_N` and `HybridNew` `HypoTestResult` / `HypoTestInverterResult` ROOT files via `hep-root 0.8.0` (while `hep-combine`'s own `--saveToys` `TTree`s/`.toys.json` and `--saveGrid` `.grid.json` are native formats not read back by official Combine). Because `hep-combine` does not write RooFit C++ `RooFitResult` (`fit_s`/`fit_b`), `nuisances_prefit`, `norm_*` `RooArgSet`, or `RooWorkspace` objects, downstream Combine scripts that require those objects (`diffNuisances.py`, `PostFitShapesFromWorkspace`) cannot read `hepFitDiagnostics*.root` directly — use native `hep-combine pulls` and `postfit-shapes` instead.

| Method (`-M`) | Supported algorithms & key flags | Output files *(default / `--combine-filenames`)* |
|---|---|---|
| `FitDiagnostics` *(alias `MaxLikelihoodFit`)* | B-only + S+B fits, `-t N` toy loops (`iToy=1..N`), `-t -1 --toysFrequentist`, `--saveShapes`, `--saveWithUncertainties`, `--robustFit 1`, `--robustHesse 1`, `--robustHesseSave`/`Load` (native JSON snapshots), `--do95`, `-S 0`, `--minos`, `--startFromPreFit`, opt-in `--runawayScan` | `hepFitDiagnostics*.root` / `fitDiagnostics*.root`, `hepCombine*.root` |
| `AsymptoticLimits` | `--cl`, `--qtilde 0\|1`, `--rule CLs\|Pmu`, `--run blind\|observed\|expected`, `--noFitAsimov`, `-t N` toy loops, `-S 0`, `--rAbsAcc`/`--rRelAcc` | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `Significance` *(alias `ProfileLikelihood`)* | Observed, `-t -1 --expectSignal` (pre-fit & `--toysFrequentist` post-fit Asimov), `-t N` toy loops, `--uncapped 1`, `--pvalue`, `--signalForSignificance`, `-S 0` | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `MultiDimFit` | `--algo none\|singles\|grid\|contour2d\|cross\|random\|fixed\|impact\|mus`, `-t N` toy loops, `--saveNLL`, `--saveInactivePOI`, `--saveSpecifiedNuis`/`Func`/`Index`, `--fastScan`, `--floatOtherPOIs`, `--no-continuation` / `--continuation 0\|1`, `-S 0`, `--minos` | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `HybridNew` | Defaults to `LEP` + prior-predictive + `CLs` when `--LHCmode` is omitted (matching Combine); `--LHCmode LHC-limits\|LHC-significance\|LHC-feldman-cousins`, `--testStat LEP\|LHC\|LHCFC\|TEV`, `--frequentist`, `--generateNuisances`, `--fitNuisances`, `--fork`, `-T`, `-t N -T M`, `--saveGrid` (native `.grid.json`), `--readHybridResults` (reads native + Combine ROOT grids), `--expectedFromGrid` | `hepCombine*.root` / `higgsCombine*.root` (+ `.grid.json`) |
| `FeldmanCousins` | 1D/2D unified intervals with bisection & automatic range extension, `--cl`, `-T`, `-t N -T M`, `--points`, `--lowerLimit`, `--toysFrequentist` | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `GoodnessOfFit` | `--algo saturated\|KS\|AD`, `-t N --toysFrequentist`, `--toysFile` replay, `--fixedSignalStrength` | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC` | `--cl`, `--prior flat\|jeffreys\|1/sqrt(r)\|log-uniform`, `--proposal mh\|hmc`, parallel chains & diagnostics | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `ChannelCompatibilityCheck` | `--group NAME=PAT`, `--fixedSignalStrength`, shared correlated nuisances | `hepCombine*.root` / `higgsCombine*.root` (`limit` tree) |
| `GenerateOnly` | `-t N` / `-t -1`, `--saveToys` (native `TTree`s + `.toys.json`), `--toysFile` (reads native + Combine ROOT toys), `--pickToy`, `--toysFrequentist`, `--expectSignal`, `-s` | `hepCombine*.root` / `higgsCombine*.root` (+ `.toys.json`) |

## 3. Rust library API

**`v2.0.0` SemVer stability policy:** `hep_combine::api`, `hep_combine::error`, and the crate-root re-exports (`load`, `fit`, `find_minima`, `read`, `Datacard`, `DatacardError`, `FitResult`, `Minimum`, `Model`, `print`, `quiet`) are SemVer-stable (with `#[non_exhaustive]` on public enums and extensible option/result structs). Internal engine modules are marked `#[doc(hidden)]` and are not covered by SemVer guarantees; see [`CHANGELOG.md`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/CHANGELOG.md) for the full `2.0.0` breaking-changes list.

`hep_combine::api` provides a narrow, `#[derive(Serialize, Deserialize)]` facade over `BinnedModel` and `WorkspaceModel` (`load_binned`, `load_workspace`, `fit`, `asymptotic_limits`, `significance`, `diagnostics`, `impacts`, `profile_scan`, `envelope_scan`, `goodness_of_fit`, `hybrid_limits`, `export_pyhf`, `signal_grid`, `expected_significance_gradient`, `fit_poi_gradient`, `assess_asymptotic_validity`), returning structured `CombineError` variants and deterministic `RunProvenance` metadata:

```rust
use hep_combine::api::{
    asymptotic_limits, fit, significance, BinnedModel, FitOptions, LimitsConfig,
    SignificanceConfig,
};

const CARD: &str = "\
imax 1
jmax 1
kmax *
---
bin          sr
observation  20
---
bin          sr   sr
process      sig  bkg
process      0    1
rate         5.0  10.0
---
bkg_norm lnN -    1.15
";

let model = BinnedModel::from_text("sr.txt", CARD).unwrap();
let fit_res = fit(&model, &FitOptions::default()).unwrap();
let lim_res = asymptotic_limits(&model, &LimitsConfig::default()).unwrap();
let sig_res = significance(&model, &SignificanceConfig::default()).unwrap();

assert!(fit_res.converged);
assert!(lim_res.observed.unwrap() > 0.0);
assert!(sig_res.significance > 1.5);
assert_eq!(fit_res.provenance.input_sha256.as_deref().map(str::len), Some(64));
```

For datacards with ROOT shapes on disk, load with `hep_combine::api::load_binned("card.txt", "125")?`. Lower-level kernel access (`hep_combine::load`, `hep_combine::fit`, `hep_combine::find_minima`, and `Model`, returning typed `EngineResult<T>`) is also exported directly at the crate root.

## 4. Python bindings & reference

Native PyO3 `abi3` bindings (`hep-combine` on PyPI, built from `bindings/python/` with zero Python runtime dependencies; optional arguments after the first positional argument are keyword-only in `2.0`) expose GIL-released Rust fits, limits, impacts, shared-background `signal_grid` scans, `expected_significance_gradient` / `fit_poi_gradient` implicit differentiation, `asymptotic_validity` scoring, scans, `RooMultiPdf` envelopes, bias studies, HTML5 reports, and `auto_rebin`:

```sh
pip install hep-combine
```

```python
import hep_combine

fit = hep_combine.api_fit("card.txt", mass="125")           # dict with SHA-256 provenance
lim = hep_combine.api_limits("card.txt", blind=True)        # blinded asymptotic CLs limits
model = hep_combine.Model.load("card.txt", mass="125")
impacts = model.impacts()                                   # parallel profile-likelihood impacts
ws = hep_combine.load_workspace("workspace.root")           # .root (verified subset), .toml, .json, or .hs3
env = ws.envelope_scan(n_points=25, strategy="auto")        # RooMultiPdf envelope + penalized-profile model average
```

The repository also includes the pure-Python reference package `hep-combine-ref` (`python/`, module `hep_combine_ref`, frozen at `v0.2` rules with no shadowing `hep-combine` console script), against which the core Rust likelihood is cross-checked to `<= 1e-12` on the core reference card (`tests/hep_combine.rs`, `tests/stats.rs`).

## 5. Validation & benchmarks

CLI option semantics track CMS Combine `v10.3.1` / `v11.1.0`; all stored numerical oracles in this repository are measured against live **CMS Combine `v10.3.1`** (`ROOT 6.34.10` / `6.30.07`). The suite is verified in CI via `cargo test --locked --all-targets` and `cargo test --doc --locked` (over 930 tracked unit, integration, and live Combine/ROOT oracle tests across 86+ tracked test binaries; 0 failed, 4 wall-clock benchmark assertions marked `#[ignore]`).

### 5.1 Repo-reproducible validation (`hep-combine 2.1.0`, CI-verified)

Every row below is directly reproducible from this repository via `cargo test --locked`:

| Artifact / Suite | Live Reference & Scope | Measured Agreement / Result |
|---|---|---|
| `tests/vectors/scale_500bin_combine_oracle.json` (`examples/scale_500bin/card.txt`) | Live CMS Combine `v10.3.1` (`ROOT 6.34.10`, tightened `--rRelAcc 1e-5 --rAbsAcc 1e-6 --cminDefaultMinimizerTolerance 1e-4`), 10 channels / 500 bins / 545 params | `fit` `r_hat`: `3.95e-5` rel vs `FitDiagnostics` (`8.12e-6` vs `MultiDimFit`), `ΔNLL` `3.74e-8` rel, Hesse `r_err` `4.79e-4` rel; `AsymptoticLimits` obs `1.64e-6` rel (`1.088450` vs `1.088452`), exp max `2.97e-5` rel (`exp0 = 0.514589`); `Significance` obs `8.41e-8` rel / exp `7.90e-8` rel; 10-pt 1D grid max `ΔNLL` `1.17e-6` abs (`1.01e-5` rel); top-3 `Impacts` max `Δr` `1.62e-4` abs |
| `tests/vectors/combine_oracle_manifest.json` (`tests/v110_oracle_tiers.rs`) | 16 live CMS Combine `v10.3.1` (`CMSSW_14_1_0_pre4`, `ROOT 6.30.07`) entries (counting, shape, `autoMCStats`, pinned BB-lite, masked channels, unbinned Asimov, `HybridNew`, 2-POI `multiSignalModel`, `RooMultiPdf`) | All 16 entries pass in CI (`0.5%`–`5%` tolerances; `9%` on `-2σ` discrete expected limit; `0.025` abs on `HybridNew` `CLs`) |
| `tests/wave3a_arch_schema.rs`, `tests/pyhs3_interop.rs` | Live `ROOT 6.34`/`6.38` `RooJSONFactoryWSTool` & live `pyhs3` (`0.4.2` / HEAD, JAX `x64`) HS3 `v0.2` round-trip | Parametric & binned HistFactory HS3 parity (`|ΔNLL| ≤ 7.6e-12` vs `pyhs3` incl. 160-γ `autoMCStats` & negative pulls; `0.0` vs ROOT; auto-skips when absent) |
| `tests/validate.rs` | Hand-derived `tests/vectors/validate/official.json` (CombineHarvester `ValidationTools.cc` rules; not a stored `ValidateDatacards.py` transcript) | Exact match against committed `official.json` |
| `tests/hep_combine.rs`, `tests/stats.rs` | Pure-Python reference `hep-combine-ref` (`python/`, frozen at `v0.2` rules) | `<= 1e-12` on the core reference card |

### 5.2 Repo-reproducible benchmarks (`examples/scale_500bin/card.txt`)

Measured with `cargo run --release --example bench_scale` on `examples/scale_500bin/card.txt` (500 bins, 3,000 cells, 45 explicit parameters + 500 Barlow–Beeston-lite bins, Apple Silicon 10-thread `rayon` pool, `v2.1.0`):

| Benchmark (`bench_scale`) | Measured Time | Notes |
|---|---|---|
| Global ML `fit` | **15.0 ms** (**10.8 ms** warm) | `r = 0.609339 ± 0.273435`, `NLL = -190360.639134`, `EDM = 1.84e-24` |
| Kernel `Model::nll()` vs `Model::nll_and_grad()` | **24.5 µs** vs **69.2 µs** | **2.82×** value-only speedup (`LnnGroups` compression) |
| 8-pt fixed-`r` profile scan (`fit::minimize` + exact HVP `Metric`) | **15.8 ms** (**1.98 ms/pt**) | `27.1` mean evals/pt; metric build **1.2–1.6 ms** |
| `AsymptoticLimits` (obs + 5 expected quantiles) | **125 ms** | `obs = 1.088451`, `exp0 = 0.514590` (`1.6e-6`–`3.0e-5` rel vs Combine `v10.3.1`) |
| Full `Impacts` (44 nuisances, `rayon`-parallel with shared `Metric`) | **133 ms** | Exact $\Delta\mathrm{NLL} = 0.5$ profile intervals |
| 50-pt 1D `MultiDimFit` grid (`r in [0, 2]`) | **41.4 ms** (**0.83 ms/pt**) | `50/50` converged |
| 500-toy `HybridNew` single point (`r = 1.0`, seed `123456`) | **2.61 s** | `CLs = 0.11585 ± 0.01557` |

### 5.3 Historical measurements (external/private cards, not in repository)

The following earlier sweeps were measured externally against CMS Combine `v10.3.1` (`ROOT 6.34.10`) on private/unshipped card sets and are **not** executed by `cargo test` or CI:

- **Historical measurement (`combine-fit v0.3.2`, external 684-card corpus — 505 generated/synthetic/probe cards + 176 Combine `data/` cards + fixtures):** `ValidateDatacards.py` (`CombineHarvester` `54fbb7a`) matched **524 of 529 comparable cards** byte-for-byte (**5** documented gaps), plus **155** accurate `officialToolStops` matches (0 false positives).
- **Historical measurement (`combine-fit v0.3.2` and `v1.0.1`, external 144-bin / 456-bin / 1,786-bin cards):** Dense `fit` front end cross-checked against Combine `v10.3.1` (`456`-bin card fit in `< 1 s`; `1,786`-bin `MultiDimFit` endpoints within `4e-5` — `krylov-fit` was cross-checked against dense `fit` only, not separately against Combine).
- **Historical measurement (`combine-fit v0.3.2`, external probe suites):** Garwood Poisson errors across `2,213` counts, `196` invalid Boost option values, `528` `--X-rtd` runs, `20k`-toy `FitDiagnostics` shape errors (`<= 1.7%`), and `9` GoF two-sample KS comparisons (`p ∈ [0.09, 1.0]`).

See the full [Validation, Benchmarks & Security](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md) report for detailed numbers, edge cases, multi-minima behavior, and trust boundaries.

## 6. Documentation

Full guides, CLI flags, Boost compatibility details, validation numbers, and copy-pasteable cookbooks live in [`docs/`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md):

| Guide | Contents |
|---|---|
| [Documentation Hub](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md) | Overview, reading paths, build features, and version notes |
| [Examples & Cookbook](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/EXAMPLES.md) | End-to-end counting card, Combine-style `combine`, `RooMultiPdf` TOML/ROOT, Krylov/HS3/`pyhf`/SLv2, Rust & Python recipes |
| [Synthetic Benchmark Datacards (`examples/`)](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/examples/README.md) | Two ready-to-run synthetic shape datacards (`quick_demo` 40-bin parity check & `scale_500bin` 500-bin / 545-parameter benchmark) |
| [CLI Reference](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/CLI_REFERENCE.md) | All 41 native subcommands (incl. `signal-grid`), `groups.toml`, Boost `program_options` parsing rules, `--combine-filenames`, `--X-rtd`, ranges, and ROOT output schemas |
| [Statistical Methods](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/STATISTICAL_METHODS.md) | Likelihood math, `autoMCStats`/BB-lite, datacard precedence, `HybridNew`, HMC, `RooMultiPdf`, FFT/analytic PDF conventions & limits, Krylov/RABBIT, HS3/`pyhf`, physics models |
| [Migrating from Combine](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/MIGRATION_FROM_COMBINE.md) | Side-by-side command & flag translation, physics-model defaults, `--quirks strict\|safe\|list` registry, `--provenance`, and performance tips |
| [Validation, Benchmarks & Security](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md) | Repo-reproducible Combine `v10.3.1` oracles & `scale_500bin` benchmarks, version-stamped historical sweeps, `ValidateDatacards.py` checks, and ROOT/interchange trust boundaries |
| [Changelog](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/CHANGELOG.md) | Release history and complete `v2.0.0` SemVer breaking-changes guide |

## References

- CMS Collaboration, *The CMS statistical analysis and combination tool: COMBINE*, Comput. Softw. Big Sci. 8 (2024) 19 (`arXiv:2404.06614`). <https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/>
- G. Cowan, K. Cranmer, E. Gross, O. Vitells, *Asymptotic formulae for likelihood-based tests of new physics*, Eur. Phys. J. C 71 (2011) 1554 (`arXiv:1007.1727`).
- E. Gross, O. Vitells, *Trial factors for the look elsewhere effect in high energy physics*, Eur. Phys. J. C 70 (2010) 525 (`arXiv:1005.1891`).
- P. D. Dauncey, M. Kenzie, N. Wardle, G. J. Davies, *Handling uncertainties in background shapes: the discrete profiling method*, JINST 10 (2015) P04015 (`arXiv:1408.6865`).
- R. Barlow, C. Beeston, *Fitting using finite Monte Carlo samples*, Comput. Phys. Commun. 77 (1993) 219; J. S. Conway, *Incorporating Nuisance Parameters in Likelihoods for Multisource Spectra* (`arXiv:1103.0354`).
- L. Heinrich, M. Feickert, G. Stark, K. Cranmer, *pyhf: pure-Python implementation of HistFactory statistical models*, JOSS 6 (2021) 2823 (<https://pyhf.readthedocs.io>); HEP Statistics Serialization Standard (HS3).
- CMS Collaboration, *Simplified likelihood for the re-interpretation of public CMS results*, CMS-NOTE-2017-001; A. Buckley et al., *Testing new physics models with global comparisons to collider measurements* (`arXiv:1809.05548`, SLv2).
- Bundled **DejaVu Sans** font (regular, bold, oblique; derived from Bitstream Vera with glyphs from Arev) for plot rendering under the `plots` feature — see [`assets/fonts/LICENSE_DEJAVU`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/assets/fonts/LICENSE_DEJAVU) (Bitstream Vera and Arev license terms).

CMS Combine (HiggsAnalysis-CombinedLimit), CombineHarvester, RooFit/ROOT, and pyhf are independently developed open-source HEP tools; their behaviour was learned from their documentation, public sources, and by running them, with no source text copied here. Source: <https://gitlab.cern.ch/dgrove/hep-combine>. Licensed under MIT (code) with bundled DejaVu Sans fonts under Bitstream Vera and Arev terms (`Cargo.toml` SPDX: `MIT AND Bitstream-Vera`; full font license in `assets/fonts/LICENSE_DEJAVU`).
