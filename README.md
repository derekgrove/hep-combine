# hep-combine

Pure safe Rust (`#![forbid(unsafe_code)]`) CMS Combine statistical analysis and combination engine: maximum-likelihood fits, pulls, pre/post-fit yields, profile-likelihood impacts, `AsymptoticLimits`, parallel `HybridNew`, discovery significances, goodness-of-fit, Bayesian & HMC credible intervals, `RooMultiPdf` discrete profiling, HS3 `v0.2` / `pyhf` interoperability, CMS Simplified Likelihoods (`SLv1`/`SLv2`), and publication-ready plots — with **zero ROOT or CMSSW installation**. Binary ROOT shape histograms and `RooWorkspace` files are read and written directly via [`hep-root`](https://crates.io/crates/hep-root).

`hep-combine` implements the CMS Combine likelihood (validated directly against `v10.3.1`, with CLI and algorithmic behavior aligned through `v11.1.0`), fits a 456-bin analysis datacard in under a second, and scales to 1,000+ nuisances via matrix-free Krylov Newton-CG. It provides a drop-in `combine` CLI mode, 40 native single-step subcommands, a stable `1.x` Rust library facade (`hep_combine::api`) with FIPS 180-4 SHA-256 run provenance, GIL-released Python bindings (`bindings/python/`), and a pure-Python reference (`python/`).

Minimum Rust version: `1.91`. The `plots` feature (vector PDF/SVG and PNG rendering) is enabled by default; pass `--no-default-features` for a leaner headless build. *(Previously published as `cardfit` through `0.3.0` and `combine-fit` through `0.3.2`.)*

> **Disclaimer — Unofficial Implementation (R&D Use Only):** `hep-combine` is an **independent, unofficial** implementation of CMS Combine and is not affiliated with or endorsed by the CMS Collaboration or the official Combine development team. **Results computed with `hep-combine` are not certified for published analyses** and should not be used directly as final collaboration results. Its intended role is as an ultra-fast R&D, iteration, and datacard-debugging tool — letting you explore fits, limits, pulls, impacts, and datacard health in a fraction of the time — before running your finalized datacards through official [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) to produce final published numbers.
>
> For confidence during R&D, `hep-combine` has been extensively cross-checked directly against **CMS Combine `v10.3.1`** (and `CombineHarvester` `ValidateDatacards.py` on ROOT `6.34.10`); see Section 5 below for measured agreement across methods. If you observe any unexpected behavior or discrepancy relative to official Combine, please report it to the developer by opening an issue on [GitLab](https://gitlab.cern.ch/dgrove/hep-combine/-/issues) or [GitHub](https://github.com/derekgrove/hep-combine/issues).

## 1. Quickstart & installation

Install the CLI binary (or add `hep-combine` as a Rust library dependency):

```sh
cargo install hep-combine                        # CLI with PDF/SVG/PNG plots (default)
cargo install hep-combine --no-default-features  # headless CLI without plotting deps
```

```toml
[dependencies]
hep-combine = "1.2"
```

Run native single-step subcommands directly on a text datacard, or symlink `combine` to run existing CMS Combine scripts unchanged:

```sh
hep-combine validate    card.txt --official-json validation.json   # ValidateDatacards.py + model checks
hep-combine fit         card.txt --fix r=0 --starts 40             # B-only fit across 41 starts
hep-combine limits      cards/*.txt --json limits.json --provenance
hep-combine diagnostics card.txt --out diag/ --toys 200 --do95

# Drop-in CMS Combine CLI (writes real uncompressed ROOT files without ROOT)
ln -s "$(which hep-combine)" combine
./combine -M AsymptoticLimits card.txt -m 125 -n .demo
```

## 2. Commands & capabilities

### Native `hep-combine` subcommands

| Category | Commands | Highlights |
|---|---|---|
| Core fits & limits | `fit`, `limits`, `significance`, `scan`, `contour`, `unfold`, `abcd` | L-BFGS-B + exact Newton, multi-start minima (`--starts`), CLs/`Pmu`, q̃μ/qμ, 1D/2D scans, Tikhonov unfolding, 4-region ABCD, `--provenance` |
| Diagnostics & plots | `diagnostics`, `impacts`, `pulls`, `breakdown`, `postfit-shapes`, `fast-scan`, `html-report`, `plot-limits`, `plot-scan`, `plot-gof` | Pre/post-fit yields & `TH1`/`TH2` shapes, all 4 CMS pull definitions, CombineHarvester `impacts.json`, stat/syst breakdown, offline HTML5 dashboard, PDF/SVG/PNG plots |
| Toys, GoF, Bayesian & compatibility | `hybrid-limits`, `feldman-cousins`, `gof`, `toys`, `lee`, `bayesian`, `ccc`, `batch-script` | Parallel SplitMix64 `HybridNew` (with CRN/IS & grid merging), Feldman–Cousins, `saturated`/`KS`/`AD` GoF, Gross–Vitells LEE, Gauss–Kronrod/ToyMC/MH/Preconditioned HMC, `ChannelCompatibilityCheck`, Condor/Slurm campaigns |
| Parametric & `RooMultiPdf` | `inspect-workspace`, `parametric-fit`, `envelope-scan`, `bias-study` | Binary `.root` `RooWorkspace` + declarative `.toml`/`.json` + HS3 `v0.2`; 20+ analytic/FFT PDFs; unbinned EML + `SumW2Error`; exact Branch-and-Bound envelopes, Laplace-BMA & M × M bias studies |
| Mega-scale, interop & reinterpretation | `krylov-fit`, `global-impacts`, `hs3`, `simplified` | Matrix-free dual-number Newton-CG (`O(nnz)`), RABBIT orthogonal global-observable impacts, bidirectional HS3 `v0.2` & `pyhf v1.0.0` (with RFC 6902 patchsets), CMS `SLv1`/`SLv2` (`overall_total_M3`) |
| Validation & card tooling | `summary`, `lint`, `validate`, `combine-cards`, `prune-card`, `quirks`, `migrate`, `combine` | Byte-identical `ValidateDatacards.py` layer + full Combine/Hessian checks, `combineCards.py` + PR #1238 pruning, `pruneUncerts`, quirk registry & migration cheat-sheet |

### Drop-in `combine -M <Method>` modes

All methods below run via `hep-combine combine -M <Method>` (or a `combine` symlink), accept datacards or workspaces directly without `text2workspace.py`, support `--physicsModel`/`--PO`, `--channel-masks`, negative `--rMin`, semantic `--X-rtd`, and `--quirks strict|safe|list`, and write ROOT- and `uproot`-readable files prefixed with `hepCombine` / `hepFitDiagnostics` (distinct from official CMS Combine's `higgsCombine*.root` / `fitDiagnostics*.root`):

| Method (`-M`) | Supported algorithms & key flags | Output files |
|---|---|---|
| `FitDiagnostics` *(alias `MaxLikelihoodFit`)* | B-only + S+B fits, `--saveShapes`, `--saveWithUncertainties`, `--robustFit 1`, `--robustHesse 1`, `--do95` | `hepFitDiagnostics*.root`, `hepCombine*.root` |
| `AsymptoticLimits` | `--cl`, `--qtilde 0\|1`, `--rule CLs\|Pmu`, `--run blind\|observed\|expected`, `--noFitAsimov` | `hepCombine*.root` (`limit` tree) |
| `Significance` *(alias `ProfileLikelihood`)* | Observed & `-t -1 --expectSignal`, `--uncapped 1`, `--pvalue`, `--signalForSignificance` | `hepCombine*.root` (`limit` tree) |
| `MultiDimFit` | `--algo none\|singles\|grid\|contour2d\|cross\|random\|fixed\|impact\|mus`, `--saveNLL`, `--fastScan`, `--floatOtherPOIs` | `hepCombine*.root` (`limit` tree) |
| `HybridNew` | `--LHCmode LHC-limits\|LHC-significance\|LHC-feldman-cousins`, `--testStat`, `-T`, `--saveGrid`, `--readHybridResults`, `--expectedFromGrid` | `hepCombine*.root` (+ JSON grids) |
| `FeldmanCousins` | 1D/2D unified intervals, `--cl`, `-T`, `--points`, `--toysFrequentist` | `hepCombine*.root` (`limit` tree) |
| `GoodnessOfFit` | `--algo saturated\|KS\|AD`, `-t N --toysFrequentist`, `--fixedSignalStrength` | `hepCombine*.root` (`limit` tree) |
| `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC` | `--cl`, `--prior flat\|jeffreys\|log-uniform`, `--proposal mh\|hmc`, parallel chains & diagnostics | `hepCombine*.root` (`limit` tree) |
| `ChannelCompatibilityCheck` | `--group NAME=PAT`, `--fixedSignalStrength`, shared correlated nuisances | `hepCombine*.root` (`limit` tree) |
| `GenerateOnly` | `-t N` / `-t -1`, `--saveToys`, `--toysFrequentist`, `--expectSignal`, `-s` | `hepCombine*.root` (+ `.toys.json`) |

## 3. Rust library API

`hep_combine::api` provides a narrow, `#[derive(Serialize, Deserialize)]` 12-function facade over `BinnedModel` and `WorkspaceModel` (`load_binned`, `load_workspace`, `fit`, `asymptotic_limits`, `significance`, `diagnostics`, `impacts`, `profile_scan`, `envelope_scan`, `goodness_of_fit`, `hybrid_limits`, `export_pyhf`), returning structured `CombineError` variants and deterministic `RunProvenance` metadata:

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

For datacards with ROOT shapes on disk, load with `hep_combine::api::load_binned("card.txt", "125")?`. Lower-level kernel access (`hep_combine::load`, `hep_combine::fit`, `hep_combine::find_minima`, and `Model`) is also exported directly at the crate root.

## 4. Python bindings & reference

Native PyO3 `abi3` bindings (`hep-combine` on PyPI, built from `bindings/python/` with zero Python runtime dependencies) expose GIL-released Rust fits, limits, impacts, scans, `RooMultiPdf` envelopes, bias studies, HTML5 reports, and `auto_rebin`:

```sh
pip install hep-combine
```

```python
import hep_combine

fit = hep_combine.api_fit("card.txt", mass="125")           # dict with SHA-256 provenance
lim = hep_combine.api_limits("card.txt", blind=True)        # blinded asymptotic CLs limits
model = hep_combine.Model.load("card.txt", mass="125")
impacts = model.impacts()                                   # parallel profile-likelihood impacts
ws = hep_combine.load_workspace("workspace.root")           # .root, .toml, .json, or .hs3
env = ws.envelope_scan(n_points=25, strategy="auto")        # RooMultiPdf envelope + Laplace-BMA
```

The repository also includes the pure-Python validation reference (`python/`, `python -m hep_combine`) against which the core Rust likelihood was cross-checked to `1e-15`.

## 5. Validation & parity with CMS Combine `v10.3.1`

Cross-checked directly against standalone **CMS Combine `v10.3.1`** containers (and `CombineHarvester` `ValidateDatacards.py` commit `54fbb7a` on ROOT `6.34.10`) across synthetic probe suites, 144-bin, 456-bin, and 1,786-bin analysis cards, and 684 validation datacards:

| Quantity / Workflow | Measured Agreement vs CMS Combine `v10.3.1` | Notes |
|---|---|---|
| Pre- & post-fit yields (`FitDiagnostics`) | `<= 1e-7` (post-fit nuisance values & errors to `4` decimal places) | Counting, shape, `rateParam`, and `autoMCStats` cards |
| `AsymptoticLimits` (obs & all 5 expected quantiles) | `5` significant digits | Matched once Combine's search/minimizer tolerances are tightened |
| `Significance` (observed & Asimov expected) | `<= 1e-6` | Profile-likelihood `q0` / `Z` (capped and `--uncapped`) |
| `MultiDimFit` 1D scans & `1,786`-bin `singles` | `<= 4e-5` on `1,786`-bin endpoints; `<= 2e-5` on `deltaNLL` | Verified for both dense `fit` and matrix-free `krylov-fit` |
| `FitDiagnostics` ROOT shapes & `total_covar` | Garwood errors bit-for-bit (`2,213` counts); toy bin errors `<= 1.7%` | At `20k` toys; files read identically by ROOT `6.34`/`6.38` and `uproot` |
| Profile-likelihood `impacts` | `<= 1%` on intervals and Δr | `hep-combine` solves exact `ΔNLL = 0.5`; Combine stops near `~0.494` |
| `GoodnessOfFit` toys (`saturated` / `KS` / `AD`) | Two-sample KS `p ∈ [0.09, 1.0]` across 9 comparisons | Toy distributions statistically indistinguishable from Combine |
| `ValidateDatacards.py` (`--official-json`) | **524 / 684** cards byte-for-byte identical (`3,307` numbers) | `155` accurate tool-stop matches (0 false positives); `5` documented gaps |
| Pure-Python reference (`python/`) | `<= 1e-15` in the core likelihood | Independent cross-check without ROOT |

See the full [Validation, Benchmarks & Security](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md) report for detailed numbers, edge cases, multi-minima behavior, and trust boundaries.

## 6. Documentation

Full guides, CLI flags, Boost compatibility details, validation numbers, and copy-pasteable cookbooks live in [`docs/`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md):

| Guide | Contents |
|---|---|
| [Documentation Hub](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md) | Overview, reading paths, build features, and version notes |
| [Examples & Cookbook](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/EXAMPLES.md) | End-to-end counting card, drop-in `combine`, `RooMultiPdf` TOML/ROOT, Krylov/HS3/`pyhf`/SLv2, Rust & Python recipes |
| [Synthetic Benchmark Datacards (`examples/`)](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/examples/README.md) | Two ready-to-run synthetic shape datacards (`quick_demo` 40-bin parity check & `scale_500bin` 500-bin / 545-parameter benchmark) |
| [CLI Reference](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/CLI_REFERENCE.md) | All 40 native subcommands, `groups.toml`, Boost `program_options` parsing rules, `--X-rtd`, ranges, and ROOT output schemas |
| [Statistical Methods](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/STATISTICAL_METHODS.md) | Likelihood math, `autoMCStats`/BB-lite, datacard precedence, `HybridNew`, HMC, `RooMultiPdf`, Krylov/RABBIT, HS3/`pyhf`, physics models |
| [Migrating from Combine](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/MIGRATION_FROM_COMBINE.md) | Side-by-side command & flag translation, `--quirks strict\|safe\|list` registry, `--provenance`, and performance tips |
| [Validation, Benchmarks & Security](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/VALIDATION_AND_BENCHMARKS.md) | `ValidateDatacards.py` 684-card parity, Combine `v10.3.1` numerical comparisons, benchmarks, and ROOT/interchange trust boundaries |

## References

- CMS Collaboration, *The CMS statistical analysis and combination tool: COMBINE*, Comput. Softw. Big Sci. 8 (2024) 19 (`arXiv:2404.06614`). <https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/>
- G. Cowan, K. Cranmer, E. Gross, O. Vitells, *Asymptotic formulae for likelihood-based tests of new physics*, Eur. Phys. J. C 71 (2011) 1554 (`arXiv:1007.1727`).
- E. Gross, O. Vitells, *Trial factors for the look elsewhere effect in high energy physics*, Eur. Phys. J. C 70 (2010) 525 (`arXiv:1005.1891`).
- P. D. Dauncey, M. Kenzie, N. Wardle, G. J. Davies, *Handling uncertainties in background shapes: the discrete profiling method*, JINST 10 (2015) P04015 (`arXiv:1408.6865`).
- R. Barlow, C. Beeston, *Fitting using finite Monte Carlo samples*, Comput. Phys. Commun. 77 (1993) 219; J. S. Conway, *Incorporating Nuisance Parameters in Likelihoods for Multisource Spectra* (`arXiv:1103.0354`).
- L. Heinrich, M. Feickert, G. Stark, K. Cranmer, *pyhf: pure-Python implementation of HistFactory statistical models*, JOSS 6 (2021) 2823 (<https://pyhf.readthedocs.io>); HEP Statistics Serialization Standard (HS3).
- CMS Collaboration, *Simplified likelihood for the re-interpretation of public CMS results*, CMS-NOTE-2017-001; A. Buckley et al., *Testing new physics models with global comparisons to collider measurements* (`arXiv:1809.05548`, SLv2).
- Bundled Bitstream Vera Sans font for plot rendering under the `plots` feature (Bitstream Vera License).

CMS Combine (HiggsAnalysis-CombinedLimit), CombineHarvester, RooFit/ROOT, and pyhf are independently developed open-source HEP tools; their behaviour was learned from their documentation, public sources, and by running them, with no source text copied here. Source: <https://gitlab.cern.ch/dgrove/hep-combine>. Licensed under MIT AND Bitstream-Vera (MIT for the code; Bitstream Vera for the bundled plot font).
