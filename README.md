# hep-combine

`hep-combine` is a standalone Rust implementation of the [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) likelihood and statistical methods. It reads CMS text datacards, binary `.root` shape histograms, and supported `RooWorkspace`, HS3 `v0.2`, `pyhf`, and declarative TOML models directly — with no ROOT or CMSSW installation required.

The core crate forbids `unsafe` code (`#![forbid(unsafe_code)]`), reads and writes uncompressed `.root` files through [`hep-root`](https://crates.io/crates/hep-root), and ships as a single static binary, a Rust library (`hep_combine::api`), and a zero-dependency Python wheel (`pip install hep-combine`).

On the 500-bin, 545-parameter benchmark card in [`examples/scale_500bin/`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/examples/scale_500bin), a full maximum-likelihood fit takes **11–15 ms**, asymptotic CLs limits take **0.13 s**, and parallel profile-likelihood impacts across 44 nuisances take **0.13 s** on a laptop. With `--features gpu` and `--backend gpu`, 10,000-toy frequentist ensembles (`HybridNew`, `FeldmanCousins`, `GoodnessOfFit`) run **28×–89×** faster on an Apple M5 (Metal) and **54×–174×** faster on an NVIDIA Tesla T4 (CUDA); the GPU only proposes fit endpoints, while the CPU certifies every minimum and evaluates every test statistic in double precision.

> **Disclaimer — Unofficial R&D Tool:** `hep-combine` is an independent implementation and is not affiliated with or endorsed by the CMS Collaboration or the official Combine maintainers. **Do not use numbers from `hep-combine` directly as final collaboration results.** It is built for fast analysis iteration, sensitivity studies, and datacard debugging before running finalized cards through official [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/).
>
> Stored CI test vectors check `hep-combine` against live CMS Combine `v10.3.1` (`ROOT 6.34.10` / `6.30.07`), `ROOT` `RooJSONFactoryWSTool`, and `pyhs3`; if you hit any discrepancy against official Combine, please open an issue on [GitLab](https://gitlab.cern.ch/dgrove/hep-combine/-/issues) or [GitHub](https://github.com/derekgrove/hep-combine/issues).

---

## Installation

Requires Rust `1.91` or newer when building from source (PDF/SVG/PNG plotting is on by default):

```sh
cargo install hep-combine                        # default CLI (includes PDF/SVG/PNG plots)
cargo install hep-combine --features gpu         # adds --backend gpu (Metal on macOS, CUDA on Linux/Windows)
cargo install hep-combine --no-default-features  # headless CLI without plotting dependencies
```

Python wheels (`manylinux_2_28` `x86_64`/`aarch64` and macOS `universal2`, Python 3.9+):

```sh
pip install hep-combine
```

Rust library dependency:

```toml
[dependencies]
hep-combine = "2.4"
```

---

## Quickstart

Run native subcommands directly on a text datacard:

```sh
hep-combine validate    card.txt --official-json validation.json
hep-combine fit         card.txt --fix r=0 --starts 40
hep-combine limits      cards/*.txt --json limits.json --provenance
hep-combine impacts     card.txt --out impacts/
hep-combine diagnostics card.txt --out diag/ --toys 200 --do95

# Frequentist toy ensembles on a GPU (requires a build with --features gpu)
hep-combine hybrid-limits card.txt --toys 5000 --backend gpu
hep-combine gof           card.txt --toys 10000 --backend gpu
```

Or run in Combine-compatible CLI mode (`hep-combine combine` or via a `combine` symlink). Output ROOT files default to `hepCombine*.root` and `hepFitDiagnostics*.root` so official Combine outputs are never overwritten by accident; pass `--combine-filenames` for `higgsCombine*.root` / `fitDiagnostics*.root`:

```sh
ln -s "$(which hep-combine)" combine
./combine -M AsymptoticLimits card.txt -m 125 -n .demo
./combine -M HybridNew card.txt --LHCmode LHC-limits -T 5000 --backend gpu
```

---

## Capabilities

### Native subcommands

| Area | Subcommands | What they cover |
|---|---|---|
| Fits, limits & scans | `fit`, `limits`, `significance`, `signal-grid`, `scan`, `contour`, `unfold`, `abcd` | Hessian-preconditioned L-BFGS-B + Newton fits, multi-start search (`--starts`), CLs and `Pmu` limits, shared-background signal grids, 1D/2D profile scans, Tikhonov unfolding, 4-region ABCD |
| Diagnostics & plots | `diagnostics`, `impacts`, `pulls`, `breakdown`, `postfit-shapes`, `fast-scan`, `html-report`, `plot-limits`, `plot-scan`, `plot-gof` | Pre/post-fit yields and `TH1`/`TH2` shapes, all four CMS pull conventions, parallel single/multi-POI impacts, uncertainty group breakdowns, standalone HTML5 reports, vector PDF/SVG and PNG plots |
| Toys, GoF & Bayesian | `hybrid-limits`, `feldman-cousins`, `gof`, `toys`, `lee`, `bayesian`, `ccc`, `batch-script` | SplitMix64 parallel `HybridNew` with JSON grid merging, 1D/2D Feldman–Cousins belts, `saturated`/`KS`/`AD` GoF, Gross–Vitells LEE, Gauss–Kronrod/ToyMC/MH/HMC posteriors, `ChannelCompatibilityCheck`, optional `--backend gpu`, Condor/Slurm scripts |
| Workspaces & `RooMultiPdf` | `inspect-workspace`, `parametric-fit`, `envelope-scan`, `bias-study` | Verified binary `.root` `RooWorkspace` subset, declarative `.toml`/`.json`, and HS3 `v0.2`; 34 differentiable PDF kernels (including FFT convolution); unbinned/binned EML with `--sumw2` and `--asymptotic-error`; discrete envelope scans (exhaustive, coordinate descent, branch-and-bound) and signal-injection bias studies |
| High-D & interop | `krylov-fit`, `global-impacts`, `hs3`, `simplified` | Matrix-free dual-number Hessian-vector products and Newton-CG, RABBIT orthogonal global-observable impacts, bidirectional HS3 `v0.2` and `pyhf v1.0.0` (with RFC 6902 patchsets), CMS `SLv1`/`SLv2` simplified likelihoods |
| Card checks & migration | `summary`, `lint`, `validate`, `combine-cards`, `prune-card`, `quirks`, `migrate`, `combine` | `ValidateDatacards.py` rules + Hessian health checks, built-in Higgs/STXS/EFT/2HDM/HH physics models (`--model` / `--po`), card combination and pruning, Combine quirk listing, and flag translation |

### Combine-style `combine -M <Method>` modes

Text datacards run directly without `text2workspace.py` and carry the broadest parity guarantee against official Combine. Supported binary `.root` `RooWorkspace` files (verified class subset; experimental for custom C++ classes) and declarative/HS3 workspaces run `FitDiagnostics`, `MultiDimFit`, `Significance`, `AsymptoticLimits`, and `GenerateOnly`. Because `hep-combine` writes plain ROOT `TTree`s and histograms rather than serialized C++ `RooFitResult` or `RooWorkspace` objects, use `hep-combine pulls` and `postfit-shapes` instead of `diffNuisances.py` or `PostFitShapesFromWorkspace`.

| Method (`-M`) | Key supported options |
|---|---|
| `FitDiagnostics` (`MaxLikelihoodFit`) | B-only and S+B fits, `-t N` toys, `--toysFrequentist`, `--saveShapes`, `--saveWithUncertainties`, `--robustFit 1`, `--robustHesse 1`, `--do95`, `--minos`, `-S 0` |
| `AsymptoticLimits` | `--cl`, `--qtilde 0\|1`, `--rule CLs\|Pmu`, `--run blind\|observed\|expected`, `--noFitAsimov`, `-t N`, `-S 0`, `--rAbsAcc`, `--rRelAcc` |
| `Significance` (`ProfileLikelihood`) | Observed, `-t -1 --expectSignal` (pre-fit and `--toysFrequentist` post-fit Asimov), `-t N`, `--uncapped 1`, `--pvalue`, `-S 0` |
| `MultiDimFit` | `--algo none\|singles\|grid\|contour2d\|cross\|random\|fixed\|impact\|mus`, `--saveNLL`, `--fastScan`, `--floatOtherPOIs`, `--minos`, `-t N`, `-S 0` |
| `HybridNew` | `--LHCmode LHC-limits\|LHC-significance\|LHC-feldman-cousins`, `--testStat LEP\|LHC\|LHCFC\|Profile\|TEV\|MLZ`, `-T`, `--saveGrid`, `--readHybridResults`, `--expectedFromGrid`, `--backend gpu` |
| `FeldmanCousins` | 1D/2D unified belts, `--cl`, `-T`, `--points`, `--lowerLimit`, `--toysFrequentist`, `--backend gpu` |
| `GoodnessOfFit` | `--algo saturated\|KS\|AD`, `-t N`, `--toysFrequentist`, `--toysFile`, `--fixedSignalStrength`, `--backend gpu` |
| `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC` | `--cl`, `--prior flat\|jeffreys\|1/sqrt(r)\|log-uniform`, `--proposal mh\|hmc`, parallel chains |
| `ChannelCompatibilityCheck` | `--group NAME=PAT`, `--fixedSignalStrength`, shared correlated nuisances |
| `GenerateOnly` | `-t N` / `-t -1`, `--saveToys`, `--toysFile` (reads native and Combine ROOT toys), `--toysFrequentist`, `--expectSignal`, `-s` |

---

## Rust Library API

`hep_combine::api`, `hep_combine::error`, and the crate-root kernel exports (`load`, `read`, `fit`, `find_minima`, `Datacard`, `DatacardError`, `Model`, `FitResult`, `Minimum`, `print`, `quiet`) form the SemVer-stable `2.x` library surface:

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

---

## Python Bindings

The PyO3 `abi3` package (`bindings/python/`, published as `hep-combine` on PyPI) releases the Python GIL across multi-core Rust fits, limits, impacts, signal grids, HS3 exports, and `RooMultiPdf` workspace studies:

```python
import hep_combine

fit = hep_combine.api_fit("card.txt", mass="125")
lim = hep_combine.api_limits("card.txt", blind=True)

model = hep_combine.Model.load("card.txt", mass="125")
impacts = model.impacts()

ws = hep_combine.load_workspace("workspace.root")  # .root, .toml, .json, or .hs3
env = ws.envelope_scan(n_points=25, strategy="auto")
```

See [`bindings/python/README.md`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/bindings/python/README.md) for the full Python API, including `signal_grid`, implicit gradients (`expected_significance_gradient`, `fit_poi_gradient`), and `asymptotic_validity`.

---

## Validation & Benchmarks

Every CI run executes `cargo test --locked --all-targets` against tracked numerical oracles generated from live **CMS Combine `v10.3.1`** (`ROOT 6.34.10` / `6.30.07`):

- **500-bin / 545-parameter Combine oracle (`examples/scale_500bin/card.txt`):** Best-fit `r` agrees within `8.1e-6` relative (`MultiDimFit`) / `4.0e-5` (`FitDiagnostics`), `ΔNLL` within `3.7e-8` relative, observed `AsymptoticLimits` within `1.6e-6` relative (`1.088450` vs `1.088452`), all five expected limit quantiles within `3.0e-5` relative, and observed/expected significances within `8.4e-8` relative.
- **16-model Combine manifest (`tests/v110_oracle_tiers.rs`):** Covers counting, shapes, `autoMCStats`, pinned Barlow–Beeston-lite, masked channels, narrow unbinned Asimov fits, `HybridNew` toys, 2-POI `multiSignalModel`, and `RooMultiPdf` discrete profiling.
- **HS3 `v0.2` round-trips:** Cross-checked against live `ROOT` `RooJSONFactoryWSTool` and `pyhs3` (JAX `x64`, `abs(ΔNLL) ≤ 7.6e-12`).

### Benchmarks on `examples/scale_500bin/card.txt` (500 bins, 545 parameters)

CPU timings from `cargo run --release --example bench_scale` (Apple M5, 10 CPU threads):

| Workload | Wall Time | Notes |
|---|---|---|
| Global ML `fit` | **15.0 ms** (**10.8 ms** warm) | `EDM = 1.8e-24` |
| Single `Model::nll()` / `Model::nll_and_grad()` | **24.5 µs** / **69.2 µs** | Analytic reverse-mode gradient |
| `AsymptoticLimits` (observed + 5 quantiles) | **125 ms** | Matches Combine `v10.3.1` to `≤ 3e-5` rel |
| Full `Impacts` (44 nuisances, parallel) | **133 ms** | Exact ΔNLL = 0.5 profile intervals |
| 50-point 1D `MultiDimFit` grid | **41.4 ms** | `0.83 ms` per point |

GPU toy-ensemble speedups from `cargo run --release --features gpu --example bench_gpu` (10,000 toys of `scale_500bin`, comparing `--backend gpu` against all CPU cores on the same host; CLs and p-values bit-identical, `max abs(Δq) ≤ 1.2e-8`):

| 10,000-Toy Ensemble | Apple M5 (Metal 4) | NVIDIA Tesla T4 (CUDA) |
|---|---|---|
| `HybridNew` (LHC, r = 1) | **29×–32×** (`0.82–0.92 s`) | **67×–70×** (`2.8 s`, kernel `33×` vs Xeon) |
| `FeldmanCousins` (5 points) | **28×** (`0.93–0.96 s`) | **54×–55×** (`3.5 s`, kernel `45×` vs Xeon) |
| `GoodnessOfFit` (saturated) | **85×–89×** (`0.52 s`) | **172×–174×** (`1.9 s`, kernel `39×` vs Xeon) |

Full validation tables, historical external card sweeps, and security boundaries live in [`docs/VALIDATION_AND_BENCHMARKS.md`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md).

---

## Documentation

| Guide | Contents |
|---|---|
| [Documentation Hub](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md) | Reading paths, feature flags (`plots`, `gpu`), and compatibility notes |
| [Examples & Cookbook](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/EXAMPLES.md) | End-to-end datacard, `combine`, `RooMultiPdf`, Krylov/HS3/`pyhf`, Rust, and Python recipes |
| [Synthetic Benchmark Cards](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/examples/README.md) | Ready-to-run `quick_demo` (40 bins) and `scale_500bin` (500 bins / 545 parameters) cards |
| [CLI Reference](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/CLI_REFERENCE.md) | All 41 native subcommands, Boost `program_options` rules, ranges, and ROOT output schemas |
| [Statistical Methods](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/STATISTICAL_METHODS.md) | Likelihood formulation, `autoMCStats`, GPU certification, `RooMultiPdf`, Krylov/RABBIT, physics models |
| [Migrating from Combine](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/MIGRATION_FROM_COMBINE.md) | Command and flag mapping, `--quirks` registry, and `--provenance` |
| [Validation, Benchmarks & Security](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md) | Combine `v10.3.1` oracle tables, CPU and GPU benchmarks, and `.root`/HS3/`pyhf` boundaries |
| [Changelog](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/CHANGELOG.md) | Release notes through `v2.4.0` and `v2.0.0` SemVer guide |

---

## References & License

- CMS Collaboration, *The CMS statistical analysis and combination tool: COMBINE*, Comput. Softw. Big Sci. 8 (2024) 19 (`arXiv:2404.06614`).
- G. Cowan, K. Cranmer, E. Gross, O. Vitells, *Asymptotic formulae for likelihood-based tests of new physics*, Eur. Phys. J. C 71 (2011) 1554 (`arXiv:1007.1727`).
- E. Gross, O. Vitells, *Trial factors for the look elsewhere effect in high energy physics*, Eur. Phys. J. C 70 (2010) 525 (`arXiv:1005.1891`).
- P. D. Dauncey, M. Kenzie, N. Wardle, G. J. Davies, *Handling uncertainties in background shapes: the discrete profiling method*, JINST 10 (2015) P04015 (`arXiv:1408.6865`).
- R. Barlow, C. Beeston, *Fitting using finite Monte Carlo samples*, Comput. Phys. Commun. 77 (1993) 219; J. S. Conway (`arXiv:1103.0354`).
- L. Heinrich, M. Feickert, G. Stark, K. Cranmer, *pyhf: pure-Python implementation of HistFactory statistical models*, JOSS 6 (2021) 2823; HEP Statistics Serialization Standard (HS3).
- CMS Collaboration, *Simplified likelihood for the re-interpretation of public CMS results*, CMS-NOTE-2017-001; A. Buckley et al. (`arXiv:1809.05548`, SLv2).

CMS Combine (`HiggsAnalysis-CombinedLimit`), CombineHarvester, RooFit/ROOT, and `pyhf` are independent open-source HEP projects; `hep-combine` was written from their public documentation, papers, and observed behavior without copying source text.

Code is licensed under the **MIT** license. Plotting builds (`plots` feature) bundle **DejaVu Sans** fonts under the Bitstream Vera and Arev license terms (`MIT AND Bitstream-Vera`; see [`assets/fonts/LICENSE_DEJAVU`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/assets/fonts/LICENSE_DEJAVU)).
