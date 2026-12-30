# CLI Reference

> [Documentation Hub](README.md) · **CLI Reference** · [Examples](EXAMPLES.md) · [Statistical Methods](STATISTICAL_METHODS.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)

`hep-combine` provides two full command-line interfaces in one self-contained native binary with no ROOT or Python runtime (fully static Linux binaries via `scripts/build_static_musl.sh`; macOS links only system `libSystem`/`libiconv`):

1. **Native subcommands (`hep-combine <command> ...`)** — 41 single-step, multi-threaded commands with structured JSON outputs, optional FIPS 180-4 SHA-256 provenance stamping (`--provenance`), vector PDF/SVG/PNG plots, and statistically exact defaults.
2. **Combine-style `combine` mode (`hep-combine combine -M <Method> ...` or via a symlink named `combine`)** — accepts CMS Combine flags under Boost `program_options` parsing rules and writes real uncompressed ROOT files (`hepCombine*.root`, `hepFitDiagnostics*.root` by default so R&D outputs never overwrite official CMS Combine files; pass `--combine-filenames` to write `higgsCombine*.root` / `fitDiagnostics*.root`) readable by ROOT and `uproot` with zero ROOT installation.

---

## 1. Native `hep-combine` Subcommands

Run `hep-combine --help` for concise usage, `hep-combine --version` (`-V`) for the crate version, `hep-combine quirks` (`--quirks list`) for the compatibility quirk registry, and `hep-combine migrate` for a terminal migration cheat-sheet.

### 1.1 Card Inspection, Validation & Preparation

| Command | Synopsis & Key Options | Description |
|---|---|---|
| `summary` | `hep-combine summary <card> [--mass M]` | Print channels, processes, rates, systematics, and nuisance groups |
| `lint` | `hep-combine lint <card> [--max-kappa 3] [--mass M]` | Predict fit trouble before fitting (extreme/same-sided `lnN`, large MC errors, empty bins) |
| `validate` | `hep-combine validate <card> [--json FILE] [--official-json FILE] [--print-level 0..3] [--check-uncert-over 0.1] [--report-sig-under 0.001] [--report-bin-err-over 2] [--max-kappa 3] [--mass M]` | Three-layer validator: all 11 `ValidateDatacards.py` checks, all Combine hard errors at once, and model Hessian/Asimov diagnostics ([details](VALIDATION_AND_BENCHMARKS.md#1-hep-combine-validate)) |
| `combine-cards` | `hep-combine combine-cards [label=]card1.txt [label=]card2.txt ... [--out FILE] [--no-prune] [--xc REGEX] [--ic REGEX]` | Combine multiple datacards (`combineCards.py` + CMS PR #1238 zero-effect pruning and channel include/exclude regexes) |
| `prune-card` | `hep-combine prune-card <card> [--out pruned.txt] [--min-lnn 0.005] [--drop-zero-bkg] [--csv OUT] [--json OUT]` | Drop negligible `lnN` systematics (`pruneUncerts`) and optional zero-rate backgrounds; export tidy CSV/JSON |

### 1.2 Core Fits, Limits, Significance & Diagnostics

| Command | Synopsis & Key Options | Description |
|---|---|---|
| `fit` | `hep-combine fit <card> [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--r-min R] [--r-max R] [--fix p=v] [--freeze SEL] [--freeze-groups GRP] [--starts N] [--json FILE] [--provenance] [--mass M]` | Hessian-preconditioned active-set L-BFGS-B + exact Newton MLE fit, Hesse errors, weakest Hessian eigenvectors, and `--starts N` multi-start minima discovery |
| `limits` | `hep-combine limits <card> [...] [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--r-min R] [--qtilde 0\|1] [--rule CLs\|Pmu] [--signal-for-expected R] [--single-point R] [--cl 0.95] [--blind] [--ws NAME] [--data NAME] [--json limits.json] [--provenance] [--mass M]` | Asymptotic CLs or `Pmu` upper limits (`-2σ`, `-1σ`, median, `+1σ`, `+2σ`, observed) across one or many cards/workspaces |
| `significance` | `hep-combine significance <card> [...] [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--r-min R] [--uncapped] [--pvalue] [--null-signal R] [--expected [--expect-signal 1]] [--ws NAME] [--data NAME] [--json FILE] [--provenance] [--mass M]` | Profile-likelihood discovery significance $Z$ and one-sided $p$-value (observed or Asimov expected) |
| `signal-grid` | `hep-combine signal-grid <base-card> --grid <grid.json> [--out <results.json>] [--json <results.json>] [--blind] [--r-min X] [--r-max Y] [--no-limits] [--no-significance] [--cl 0.95] [--qtilde 0\|1] [--rule CLs\|Pmu] [--expect-signal R] [--uncapped] [--serial] [--mass M]` | Shared-background multi-signal / multi-mass hypothesis scan reusing a cached B-only fit, Asimov dataset, and factored Hessian across points ([details](#121-shared-background-signal-grid-scans--structural-invariance-contract)) |
| `diagnostics` | `hep-combine diagnostics <card> --out DIR [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--r-min R] [--toys N] [--seed S] [--groups groups.toml] [--skip-sb] [--robust-hesse] [--profile-nuisances] [--freeze SEL] [--freeze-groups GRP] [--do95] [--init-from-bonly] [--save-norms] [--no-plots] [--no-linearity-check] [--format pdf\|png\|svg] [--mass M]` | Full `FitDiagnostics`: B-only and S+B fits, pulls (optional `--profile-nuisances` profile-likelihood nuisance intervals), correlations, pre/post-fit yields, z-scores, CSVs, and optional stack/pull plots. Yield uncertainties are linear unless `--toys N` is given; `diagnostics.json` records which (`yield_uncertainty`) |
| `impacts` | `hep-combine impacts <card> --out DIR [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--poi P1[,P2,...]] [--approx profile\|hesse\|robust\|linear-exact\|linear-newton] [--r-min 0] [--expected [--expect-signal 1]] [--top 30] [--format pdf\|png\|svg] [--mass M]` | `rayon`-parallel single- or multi-POI nuisance impacts (`--poi`) with selectable approximation mode (`profile` exact $\Delta\mathrm{NLL} = 0.5$ intervals, `hesse`, `robust`, `linear-exact`, or exact-HVP `linear-newton`); writes `impacts.json` (CombineHarvester schema) and `impacts.pdf` |
| `pulls` | `hep-combine pulls <card> [--pull-def relDiffAsymErrs\|diffPullAsym\|unconstPullAsym\|compatAsym] [--combine-bug-compat] [--profile-nuisances] [--sort abs_pull\|constraint\|impact\|name] [--format text\|markdown\|latex\|json] [--top N] [--mass M]` | All four CMS nuisance pull definitions (`diffNuisances.py` replacement with corrected `compatAsym` by default; pass `--combine-bug-compat` to reproduce Combine's historical bug, and `--profile-nuisances` for profiled nuisance intervals) |
| `breakdown` | `hep-combine breakdown <card> [--groups g1,g2,...] [--mass M] [--json FILE]` | Single-command stat/syst uncertainty breakdown freezing nuisance groups sequentially |
| `postfit-shapes` | `hep-combine postfit-shapes <card> --out shapes.root [--toys N] [--covariance] [--freeze p1,p2] [--json summary.json] [--mass M]` | Physical-bin-edge pre/post-fit `TH1`/`TH2` shapes (`PostFitShapesFromWorkspace` replacement) with Schur-complement freezing |
| `html-report` | `hep-combine html-report <card> --out report.html [--mode report\|datacard\|covariance] [--blind] [--mask SPEC] [--title T] [--mass M]` | Zero-CDN, self-contained offline HTML5 interactive dashboard (datacard inspector, pulls, covariance heatmap) |

#### 1.2.1 Shared-Background `signal-grid` Scans & Structural Invariance Contract

`hep-combine signal-grid <base-card> --grid <grid.json>` scans tens to hundreds of signal hypotheses against a single shared background model by computing the background-only optimum $\hat{\theta}_b$, background-only Asimov dataset, and factored nuisance Hessian $H_{\theta\theta}(0, \hat{\theta}_b)$ **once**, then evaluating every signal point in parallel (or sequentially with `--serial`). Each entry in `--grid <grid.json>` (either a bare JSON array `[...]` or an object `{"points": [...]}`) specifies:

- `label`: point identifier (e.g., `"m300_250"`),
- `signal_rates`: per-signal-cell yields at $r = 1$ (either a positional JSON array in base signal-cell order or a `{"bin/proc": rate}` / `{"bin": rate}` map; omitted cells default to `0.0`),
- `signal_rel_errs` *(optional)*: per-signal-cell relative MC statistical uncertainties ($\sigma_i / s_i$) for merged `autoMCStats 0` Barlow–Beeston-lite models,
- `signal_lnn_overrides` *(optional)*: map of `lnN` systematic name to per-signal-cell `[kappa_down, kappa_up]` overrides (`null` retains the base card entry; `[1.0, 1.0]` removes the effect on that cell),
- `metadata` *(optional)*: numeric key-value map carried through to `--out` JSON.

**Structural invariance contract:** Results match independent cold per-point runs to **`< 1e-6` relative** for counting cards, shape cards using merged `autoMCStats 0` Barlow–Beeston-lite, and per-point `signal_lnn_overrides` (with bimodal-safe global S+B minimization and `r_err = null` whenever $\hat{r}$ sits on a bound or profiled $I_r$ is singular). Because model features whose parameter structure or morphing depends on the base signal hypothesis are not invariant under signal substitution, `signal-grid` **fails closed** with an explicit error on:

1. per-process `autoMCStats` (`CellStat`) parameters in signal bins (`autoMCStats N` with `N > 0`),
2. `autoMCStats` channels with `include-signal = 1` and `threshold > 0`, and
3. vertical shape morphing systematics on signal templates.

For cards using those features, switch to merged `autoMCStats 0` (plus `signal_lnn_overrides`) or evaluate each per-signal datacard independently with `hep-combine limits` / `significance`.

### 1.3 Likelihood Scans, Contours, Unfolding, ABCD & Plotting

| Command | Synopsis & Key Options | Description |
|---|---|---|
| `scan` | `hep-combine scan <card> [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--points 50] [--r-min X] [--r-max Y] [--breakdown g1,g2,...] [--out scan.pdf] [--json scan.json] [--mass M]` | Parallel 1D profiled $2\Delta\mathrm{NLL}$ scan with optional uncertainty breakdown and vector plot |
| `fast-scan` | `hep-combine fast-scan <card> [--points 51] [--n-sigma 3] [--match PAT] [--exclude PAT] [--fix p=v] [--mass M] [--json FILE]` | 1D NLL profile and analytic-derivative diagnostic scanner across matched parameters |
| `contour` | `hep-combine contour <card> [--pois p1,p2] [--model SPEC] [--po OPT] [--model-file FILE] [--algo contour2d\|grid\|cross\|fixed\|random\|none\|singles\|mus] [--points 50] [--sm X,Y] [--float-other-pois] [--fast-scan] [--cl CL] [--r-min X] [--r-max Y] [--seed S] [--title TEXT] [--out c2d.pdf] [--json FILE] [--mass M]` | 2D 68%/95% likelihood contours, heatmaps, and multi-POI `MultiDimFit` workflows |
| `unfold` | `hep-combine unfold <card> --pois p1,p2,... [--order 0\|1\|2] [--delta D] [--scan-deltas d1,d2,...] [--widths w1,w2,...] [--bias-truth v1,v2,...] [--no-negative\|--allow-negative] [--mass M] [--json FILE]` | Tikhonov-regularized multi-POI unfolding with parallel L-curve $\delta$ scan and Asimov bias closure |
| `abcd` | `hep-combine abcd <card> --spec abcd.toml [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--r-min X] [--mass M] [--json FILE]` | 4-region ABCD and transfer-factor background estimation |
| `plot-limits` | `hep-combine plot-limits <limits.json> --out FILE [--xsec xsec.csv] [--br 1] [--process TChiWZ\|TSlepSlep\|generic] [--bands] [--expected-only] [--lumi TEXT] [--note TEXT]` | 2D viridis exclusion map (expected $\pm 1\sigma$ + observed contours) or 1D limit bands (`--bands`) |
| `plot-scan` | `hep-combine plot-scan <scan.json> --out FILE [--breakdown label=file.json] [--title TEXT]` | Render standalone or overlaid 1D $2\Delta\mathrm{NLL}$ scan plots |
| `plot-gof` | `hep-combine plot-gof <gof.json> --out FILE [--mass M] [--title TEXT]` | Render Goodness-of-Fit toy histogram with observed vertical marker and $p$-value |

### 1.4 Toys, GoF, `HybridNew`, Feldman–Cousins, Bayesian & Compatibility

| Command | Synopsis & Key Options | Description |
|---|---|---|
| `gof` | `hep-combine gof <card> [--algo saturated\|ks\|ad] [--toys 200] [--seed 1] [--mass M] [--backend cpu\|gpu] [--json gof.json] [--plot gof.pdf]` | Toy-calibrated Goodness-of-Fit (saturated Baker–Cousins, discrete KS, or Anderson–Darling) |
| `hybrid-limits` | `hep-combine hybrid-limits <card> [--test-stat LHC\|LEP\|TEV\|LHCFC\|Profile\|MLZ] [--mode frequentist\|prior\|no-syst] [--rule CLs\|Pmu] [--toys 500] [--cl 0.95] [--expected] [--r-min X] [--r-max Y] [--seed S] [--grid-out FILE] [--from-grid FILE] [--plot FILE] [--backend cpu\|gpu] [--json FILE] [--mass M]` | Parallel toy-based `HybridNew` CLs/`Pmu` upper limits, adaptive grid search, and race-free JSON grid merging |
| `feldman-cousins` | `hep-combine feldman-cousins <card> [--cl 0.90] [--toys 500] [--points 25] [--r-min X] [--r-max Y] [--mode frequentist\|prior\|no-syst] [--seed S] [--backend cpu\|gpu] [--json FILE] [--mass M]` | Frequentist 1D/2D Feldman–Cousins unified confidence intervals |
| `toys` | `hep-combine toys <card> --toys N [--r 1.0] [--mode frequentist\|prior\|no-syst] [--seed S] [--model SPEC] [--po OPT] [--model-file FILE] [--mask SPEC] [--mass M] --out toys.json` | Bit-reproducible per-platform SplitMix64 toy dataset generation (independent of `rayon` thread count) |
| `lee` | `hep-combine lee <scan.json> [--c0 1.0] [--z-max Z] [--json FILE]` | Exact Gross–Vitells look-elsewhere-effect global $p$-value and trial factor from a mass/parameter scan |
| `batch-script` | `hep-combine batch-script --backend condor\|slurm --command CMD --grid-points r1,r2,... --out DIR [--name NAME] [--toys N] [--jobs-per-point N] [--seed S] [--test-stat STAT] [--mode MODE] [--rule RULE] [--cl CL] [--threads N] [--walltime T] [--partition P] [--memory-mb M]` | Generate HTCondor or Slurm batch submission campaigns for distributed `HybridNew` grids (emits `hybrid-limits --from-grid` merge command) |
| `bayesian` | `hep-combine bayesian <card> [--method simple\|toymc\|mcmc\|hmc] [--prior flat\|jeffreys\|1/sqrt(r)\|log-uniform] [--interval upper\|central\|hpd] [--cl 0.95] [--chains 4] [--samples 2000] [--burn-in 500] [--toys N] [--seed S] [--r-min X] [--r-max X] [--mass M] [--json OUT] [--chains-json OUT]` | Bayesian credible intervals via Gauss–Kronrod quadrature (`simple`), `toymc`, Metropolis–Hastings (`mcmc`), or Hessian-preconditioned HMC (`hmc`) with split-$\hat{R}$ / ESS diagnostics (`jeffreys`/`1/sqrt(r)` is exact 1D Jeffreys without nuisances and nominal-nuisance Schur-complement Fisher prior with nuisances) |
| `ccc` | `hep-combine ccc <card> [--group NAME=PAT] [--r-min X] [--r-max X] [--fixed-r X] [--mass M] [--json OUT]` | `ChannelCompatibilityCheck`: per-channel/group signal-strength consistency $\chi^2$, $p$-value, and Minos intervals |

`--backend cpu|gpu|metal|cuda|reference` (`gof`, `hybrid-limits`, `feldman-cousins`, and `combine -M GoodnessOfFit|HybridNew|FeldmanCousins`) selects where the fits of toys run. `cpu` is the default. `gpu` is Metal on macOS and CUDA on Linux and Windows; `reference` is the algorithm of the GPU on the CPU, for tests. All but `cpu` need a build with `--features gpu`, and refuse models they do not support ([Statistical Methods](STATISTICAL_METHODS.md#41-fits-of-toys-on-a-gpu)). What the device did is written to stderr, and to `backend` and `ensemble` in the `--json` file (except for `gof --algo saturated`, whose file has Combine's layout). In `combine` mode the prefix `--b` is now ambiguous for these methods; `--by` still means `--bypassFrequentistFit`.

### 1.5 Parametric Workspaces & `RooMultiPdf` Discrete Profiling

| Command | Synopsis & Key Options | Description |
|---|---|---|
| `inspect-workspace` | `hep-combine inspect-workspace <file> [--ws NAME] [--export-hs3 OUT.json] [--json]` | Inspect binary `.root` `RooWorkspace` (supported class subset), declarative `.toml`/`.json`, or HS3 `v0.2` files and optionally export HS3 |
| `parametric-fit` | `hep-combine parametric-fit <file> [--ws NAME] [--data NAME] [--pois LIST] [--fix p=v] [--r-min X] [--r-max X] [--mass M] [--snapshot NAME] [--sumw2] [--asymptotic-error] [--strategy auto\|exhaustive\|coord\|bnb] [--json OUT] [--plot OUT] [--channel CH] [--bins 40] [--log-y]` | Unbinned/binned extended ML fit with analytic gradients, optional `--sumw2` (RooFit `SumW2Error` $H_1^{-1} H_2 H_1^{-1}$) or `--asymptotic-error` (Huber–White/Langenbruch sandwich $H^{-1} J H^{-1}$), and fit+pull plot |
| `envelope-scan` | `hep-combine envelope-scan <file> [--ws NAME] [--data NAME] [--poi NAME] [--min LO] [--max HI] [--points N] [--strategy auto\|exhaustive\|coord\|bnb] [--fix p=v] [--stat-only] [--mass M] [--json OUT] [--plot OUT]` | 1D `RooMultiPdf` discrete-profiling envelope scan with switching points, Branch-and-Bound pruning (`bnb`, multi-slot), and smooth penalized-profile (`PVAL`) / AIC model average overlay |
| `bias-study` | `hep-combine bias-study <file> [--ws NAME] [--data NAME] [--poi NAME] [--toys N] [--inject 0,1] [--truth LIST] [--fit-fixed] [--fix p=v] [--strategy auto\|exhaustive\|coord\|bnb] [--seed S] [--threshold 0.14] [--mass M] [--json OUT] [--plot OUT]` | Single-command $M \times M$ discrete-profiling bias & coverage study across injected signals |

### 1.6 High-Dimensional Inference, Interoperability & Tooling

| Command | Synopsis & Key Options | Description |
|---|---|---|
| `krylov-fit` | `hep-combine krylov-fit <card> [--fix p=v] [--tol 1e-6] [--max-iter 100] [--r-min X] [--r-max X] [--mass M] [--json OUT]` | Matrix-free trust-region Newton-CG fit with exact dual-number Hessian-vector products ($O(\text{nnz})$, zero $N \times N$ allocation; returns POI errors without full covariance) |
| `global-impacts` | `hep-combine global-impacts <card> [--poi NAME] [--groups groups.toml] [--r-min X] [--r-max X] [--mask SPEC] [--krylov] [--mass M] [--json OUT]` | Exact orthogonal global-observable variance decomposition (RABBIT / `SMP-23-002`) via a single dense or `--krylov` adjoint solve |
| `hs3` | `hep-combine hs3 <input> [--to-hs3 OUT] [--to-pyhf OUT] [--patch FILE] [--name NAME] [--fit] [--limits] [--mass M] [--json OUT]` | Auto-detecting bidirectional HS3 `v0.2` (ROOT `6.34` `RooJSONFactoryWSTool` compatible) and `pyhf v1.0.0` JSON converter, RFC 6902 patchset applier, and direct fitter |
| `simplified` | `hep-combine simplified <input> [--toys N] [--seed S] [--mask SPEC] [--allow-clamp] [--json OUT] [--mode sl1\|sl2] [--fit] [--limits] [--significance] [--mass M]` | Extract or evaluate `hep-combine` `cms-simplified-likelihood` `SLv1` (`overall_total_covar`) and `SLv2` (`overall_total_M3`) JSON |
| `quirks` | `hep-combine quirks [--json]` | Print the full CMS Combine compatibility quirk registry |
| `migrate` | `hep-combine migrate [--json]` | Print the CMS Combine $\to$ `hep-combine` migration cheat-sheet |
| `combine` | `hep-combine combine -M <Method> <card\|ws> [flags...]` | Combine-style CMS Combine CLI (also triggered automatically when invoked via a symlink named `combine`) |

### 1.7 `groups.toml` Format & `--provenance`

`groups.toml` (used by `diagnostics --groups` and `global-impacts --groups`) lists plot groups and process merges using shell-style globs:

```toml
[[group]]
name = "SR_0J_low"
include = ["*SR_0J_A_*", "*SR_0J_B_*"]
exclude = ["*Btag*"]

[[merge]]                     # a process joins the first merge it matches
name = "Fakes_muHF"
include = ["*FAKES_HFMuon*"]
exclude = []
```

Passing `--provenance` to native `fit`, `limits`, or `significance` records deterministic FIPS 180-4 SHA-256 input digests, crate version, seed, and command metadata directly in stdout and `--json` outputs (see §5 of the [Migration Guide](MIGRATION_FROM_COMBINE.md)).

### 1.8 From a Combine Workflow to Native `hep-combine`

| Combine / CombineHarvester Step | Native `hep-combine` Equivalent |
|---|---|
| `combine -M FitDiagnostics --saveShapes --saveWithUncertainties` | `hep-combine diagnostics --toys 2000` → `diagnostics.json` (fits, pulls, correlations, yields per process and bin). `--toys N` is what makes the yield uncertainties Combine's: without it they are propagated linearly (§1.9) |
| Pre/post-fit CSV and z-score input | `hep-combine diagnostics` → `fitDiagnosticsCSV.csv`, `fitDiagnosticsCSV_zscore.txt` |
| Per-bin z-scores, saturated $\chi^2$ | `hep-combine diagnostics` → `zscores.txt` |
| Stacks per region group | `hep-combine diagnostics --groups groups.toml` → `stacks/prefit_*.pdf`, `stacks/fit_b_*.pdf` |
| `combineTool.py -M Impacts` + `plotImpacts.py` | `hep-combine impacts` → `impacts.json` (same schema) and `impacts.pdf` |
| `combine -M AsymptoticLimits` + `combineTool.py -M CollectLimits` | `hep-combine limits cards/*.txt --json limits.json` |
| `combine -M Significance [-t -1 --expectSignal 1]` | `hep-combine significance [--expected]` |
| Exclusion map | `hep-combine plot-limits limits.json --xsec xsec.csv` |

### 1.9 Yield Uncertainties: Linear or Draws

`hep-combine diagnostics` has two ways to put an uncertainty on a post-fit yield, and they are not interchangeable:

| | `--toys 0` (default) | `--toys N` |
|---|---|---|
| Method | linear propagation, `J C Jᵀ` | `N` draws of the parameters from the fit covariance (clamped to their ranges); RMS of each yield about its fitted value |
| Combine | none | `FitDiagnostics --saveWithUncertainties` (`--numToysForShapes`, 200 by default) |
| Result | deterministic, exact to first order | carries the Monte-Carlo noise of the draws: 1.6% per bin at `N = 2000` |

The two agree when every yield is close to linear in the parameters over their uncertainties. They do not when a fit
determines only a product of parameters: a fake-rate scale factor (`rateParam`) known to 20–40% and 90–99%
anti-correlated with a lepton-efficiency `lnN` nuisance leaves a first-order variance that is a few percent of its
terms, and the second-order terms, which the linear method drops, are then of the same size. On control-region fits
of that kind the linear uncertainty is 5–28% below Combine's in the median bin and up to 60% below in single bins.

In linear mode `diagnostics` therefore repeats the propagation with 1000 draws (seeded by `--seed`) for each
post-fit fit and compares the two uncertainties of every bin total. When one bin differs by more than 12%, or the
median bin by more than 4%, it prints a warning, adds it to that fit's `warnings` in `diagnostics.json`, and the
numbers of the comparison are written under `yield_uncertainty.linearity_check`. `--no-linearity-check` skips this.
To compare uncertainties, or Z-scores made from them, with Combine, run with `--toys 2000`.

The pre-fit uncertainties follow the same switch and are not part of the check. A log-normal of tens of percent is
not linear over its own width, so in linear mode the pre-fit uncertainty of a yield with a 30–50% `lnN` is 15–28%
below what Combine writes; with `--toys N` every constrained nuisance is drawn from its constraint, as Combine does.

`diagnostics.json` always says how its uncertainties were made:

```json
"yield_uncertainty": {"method": "toys", "toys": 2000, "seed": 1, "linearity_check": {}}
```

---

## 2. Combine-style `combine` CLI Compatibility

`hep-combine combine` implements a Combine-style CLI under Boost `program_options` parsing rules (also triggered automatically via a symlink named `combine`). By default, output files carry the safety prefixes `hepCombine*.root` / `hepFitDiagnostics*.root` so R&D runs never overwrite official CMS Combine files; pass `--combine-filenames` to write `higgsCombine*.root` / `fitDiagnostics*.root`.

```sh
ln -s "$(which hep-combine)" combine
./combine -M AsymptoticLimits card.txt -n .x -m 120 [--qtilde 0 --rule Pmu] [--combine-filenames]
./combine -M Significance -t -1 --expectSignal 1 [--uncapped 1 --pvalue] card.txt
./combine -M FitDiagnostics card.txt --saveShapes --saveWithUncertainties [--rMin -5 --robustHesse 1 --runawayScan]
./combine -M MultiDimFit --algo singles|grid|contour2d|cross|random|fixed|impact|mus [--no-continuation] card.txt
./combine -M HybridNew --LHCmode LHC-limits -T 2000 [--expectedFromGrid 0.5] card.txt
./combine -M FeldmanCousins --cl 0.90 -T 1000 card.txt        # -T is a hep-combine extension (Combine uses --toysFactor)
./combine -M GenerateOnly -t 500 --saveToys card.txt
./combine -M GoodnessOfFit --algo saturated|KS|AD card.txt [-t 500 --toysFrequentist]
./combine -M ChannelCompatibilityCheck card.txt [--group ee=ch_ee --fixedSignalStrength 1]
./combine -M BayesianSimple|BayesianToyMC|MarkovChainMC card.txt [--cl 0.95 --prior flat|jeffreys|1/sqrt(r) --proposal hmc]
```

**Scope & compatibility notes:**
- **ROOT outputs without ROOT:** Output files are real uncompressed ROOT files written via [`hep-root`](https://crates.io/crates/hep-root) `0.8.0` and readable by ROOT and `uproot`. However, `hep-combine` does **not** serialize RooFit C++ `RooFitResult` (`fit_s`/`fit_b`), `nuisances_prefit`, `norm_*` `RooArgSet`, or `RooWorkspace` objects (see [§2.6](#26-output-root-file-schema--intentional-differences)), so downstream Combine scripts that open those objects (`diffNuisances.py`, `PostFitShapesFromWorkspace`) cannot consume `hepFitDiagnostics*.root` directly — use native `hep-combine pulls`, `postfit-shapes`, and `impacts`. (`MultiDimFit --algo impact -P <nuis>` writes `combineTool.py`-compatible stage rows for model parameters; `prop_*` `autoMCStats` bin parameters are not yet supported via `--algo impact`.)
- **Datacard vs workspace inputs:** All 14 `-M` methods run on binned text datacards without `text2workspace.py`, including `-P`/`--physicsModel` + `--PO`, `--channel-masks`, negative `--rMin`, `--saveToys`, `--saveNLL`, and semantic `--X-rtd`; **the text-datacard path carries the broadest live-Combine parity guarantee**. On binary `.root` `RooWorkspace` inputs, decoding covers the verified class subset — including 1D `FastVerticalInterpHistPdf2` (including unequal-bin `text2workspace.py` workspaces with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf`, `RooMultiVarGaussian`, `CMSHistFunc` horizontal morphing, nested `RooMultiPdf`, and `RooHistPdf` `intOrder >= 2` (live-verified against Combine `v10.3.1`), while remaining experimental for untested or custom C++ classes — as well as declarative `.toml`/`.json`/HS3 workspace inputs; **5 methods** (`FitDiagnostics`/`MaxLikelihoodFit`, `MultiDimFit`, `Significance`/`ProfileLikelihood`, `AsymptoticLimits`, `GenerateOnly`) are supported on workspaces, and `--physicsModel`/`--PO` are refused (they apply to datacards only).
- **Method-specific defaults & opt-in flags:**
  - **`--combine-filenames`:** Writes `higgsCombine*.root` / `fitDiagnostics*.root` instead of the default `hepCombine*.root` / `hepFitDiagnostics*.root`.
  - **`HybridNew` default without `--LHCmode`:** Matches CMS Combine `v10.3.1` (`LEP` test statistic + prior-predictive / Cousins–Highland toys + `CLs` rule). Pass `--LHCmode LHC-limits` (or `LHC-significance`, `LHC-feldman-cousins`) for LHC frequentist toys.
  - **`FitDiagnostics` `--runawayScan`:** Opt-in (off by default, matching Combine). Pass `--runawayScan` (or `--deepest`) on binned datacards to scan for deeper `autoMCStats` minima.
  - **`FitDiagnostics` `--robustHesseSave` / `--robustHesseLoad`:** Writes and loads `hep-combine`'s JSON `RobustHesseResult` covariance snapshot format. Supported in **`FitDiagnostics`** only (not wired into `MultiDimFit`, and not ROOT `TMatrixTSym` format).
  - **`MultiDimFit` `--no-continuation` / `--continuation 0|1`:** 1D/2D grid scans run in parallel via `rayon` (with parallel continuation sweep by default); pass `--no-continuation` or `--continuation 0` to disable continuation.
- A flag `hep-combine combine` does not know stops the run, and `-h` prints the ones it takes.

To control the seven documented CMS Combine edge-case quirks (`Q003`–`Q012`), pass `--quirks strict` (default in `combine` mode), `--quirks safe` (statistically exact), or `--quirks list` (see §4 of the [Migration Guide](MIGRATION_FROM_COMBINE.md)).

### 2.1 Boost `program_options` Parsing Rules

The command line is read as Combine reads it, following Boost `program_options` semantics:

- **Repeatability & booleans:** Non-repeatable options may be given once (`--X-rtd`, `--cminFallbackAlgo`, `--PO`, `--group`, `--grid`, etc. are repeatable); a pure flag takes no value (`--toysFrequentist=0` is an error); `--robustHesse` and `--robustFit` take `1`, `0`, `true`, `false`, `yes`, `no`, `on`, or `off`, or an empty word, which evaluates to `true`.
- **Unambiguous long-option prefix matching:** Long options support Boost `allow_guessing` unambiguous prefix resolution (e.g., `--rMa` resolves to `--rMax`, `--toysFreq` to `--toysFrequentist`), while ambiguous prefixes such as `--rM` stop with an error listing all matching candidates. Exact matches always take precedence.
- **Short options:** A short option takes the rest of its word for its value, an `=` included: `-m125` and `-t-1` are `-m 125` and `-t -1`, `-n=x` names the file `hepCombine=x...`, and `-m=125` is the mass `"=125"` and `-vv` the verbosity `"v"`, which stop the run. Otherwise the next word is the value, whatever it looks like (`-n --rMax` names the file `hepCombine--rMax...`), unless it is one of Combine's short options by itself: `-n -m` stops with `"the required argument for option '--name' is missing"`. (`MultiDimFit` adds `-P`, and Combine learns of it after reading the numbers that every method takes: `--stepSize -P` is a missing value there, and `--rMin -P` is a value that is not a number.)
- **Trailing `=`:** A long option ending in `=` stops the run where it stands, as an option or as the word after one (`--name=`, `-n --x=`).
- **Exact numeric types & float precision:** Every numeric option is parsed into the C++ type Combine uses, failing with Boost's wording when out of range: `--cl x`, `--cl 1e39`, `-m 1e39`, and `--stepSize 1e39` are not `float`; `-t 1.5` and `-t 3000000000` are not `int`; `--points 5000000000` is not `unsigned int`. `float` options stay single-precision and are parsed directly from text (not via `double`, which rounds midpoint strings to the wrong float): `--cl 0.9999999` is `0.99999988`, `--cl 0.99999998` is `1`, `--rMax 0.3` is `0.30000001`, `--expectSignal 0.7` is `0.69999999`, and `--cl 0.9999999701976776123046874` is `0.99999994` (not `1`).
- **Linux vs macOS Boost float parsing:** `inf`, `infinity`, `nan`, and `nan(...)` are parsed as floats (in either case, with optional sign). Where Boost on Linux and macOS disagree, `hep-combine` follows Linux: subnormal numbers round to the nearest float (`-m 1e-40` → `9.99995e-41`, `-m 1e-46` → `0`, where macOS Boost stops on both), and hexadecimal floats (`-m 0x1p3`) are rejected as non-numbers (where macOS Boost reads `8`).
- **Positional datacard & `--`:** A bare `--` ends option parsing, and the datacard/workspace is `-d` wherever it appears, given once.
- **Mass (`-m`) & seed (`-s -1`):** `-m` is a `float`: `-m 125.0` writes `...mH125.root` and substitutes `125` for `$MASS` in `shapes` lines (`-m 125.09` substitutes `125.089996` and stores `125.08999633789062` in the tree's `mh`). `-s -1` draws a seed from the OS entropy source (as Combine draws from OpenSSL), prints it, names the output file, and fills `iSeed`.
- **Method names & aliases:** Method names match Combine `v10.3.1` / `v11.1.0`; legacy aliases `ProfileLikelihood` (`Significance`) and `MaxLikelihoodFit` (`FitDiagnostics`) are also accepted.
- **Cross-method options:** Harmless cross-method tuning options are accepted as no-ops where applicable, except `--algorithm` outside `GoodnessOfFit`, which is refused. Note that `--robustHesseSave` and `--robustHesseLoad` write/read `hep-combine` JSON snapshots under `FitDiagnostics` only (they are no-ops in `MultiDimFit` and do not read/write ROOT `TMatrixTSym` files).
- **`--numToysForShapes`:** Defaults to `2000` unless specified (Combine defaults to `200`), giving uncertainties from ten times as many draws.

### 2.2 Minimizer Tuning, `--X-rtd`, and Error Precedence

- **Minimizer & search tolerances:** Options that tune Combine's minimizer or search (`--cminDefaultMinimizerStrategy`, `--cminDefaultMinimizerTolerance`, `--rAbsAcc`, `--rRelAcc`, `--stepSize`, `--setCrossingTolerance`, `-v`) are validated under Boost's type rules (`--stepSize x` stops both tools), but `hep-combine` always optimizes to full precision and locates exact likelihood crossings. Note: in `AsymptoticLimits`, `--rAbsAcc`, `--rRelAcc`, and `--cminDefaultMinimizerTolerance` still determine where Combine's expected-limit search stops and thus what upper bound of `r` is left when fitting the data (see [§2.3](#23-parameter-ranges-and-what-each-method-fits)).
- **Runtime defines (`--X-rtd`):** Values are parsed via C's `atoi` rules (`=1.5`, `=1x`, `= 1` → `1`; `=x1`, `=0.9`, `=`, `=4294967296` → `0`; last occurrence wins).
  - Pure compute-tuning defines (`MINIMIZER_analytic`, `ADDNLL_RECURSIVE=0`, `MINIMIZER_MaxCalls=...`, `FITTER_...`) are accepted (with a warning if a `FITTER_*` flag is enabled, since `hep-combine` uses exact profile crossings).
  - Semantic defines supported natively are applied directly; unknown defines or defines that change Combine's objective (`UNBOUND_GAUSSIANS=1`, `OPTIMIZE_BOUNDS=0`, `ADDNLL_ROOREALSUM_BASICINT=0`, `ADDNLL_ROOREALSUM_KEEPZEROS=0`, `GENTLE_LEE=1`) stop the run rather than silently diverging (setting an off-by-default define explicitly to `=0`, such as `UNBOUND_GAUSSIANS=0`, is allowed).
  - **`--X-rtd MINIMIZER_no_analytic`** is modeled faithfully for both of its effects in Combine:
    1. It hands bin-wise `autoMCStats` parameters to the minimizer (giving Minuit parameters to fit when only `r` and `autoMCStats` exist).
    2. It preserves RooFit's single minimizer instance across fit, Hesse, and Minos at Combine's error level `0.494473` (the `--robustFit` rise) instead of recreating it at `0.5`: Minos intervals narrow (`-1.221/+1.389` vs `-1.228/+1.397`), `rErr` reflects that level (`1.29256` vs `1.2997`; `0.572765` vs `0.579118` when `r` hits `0`), and `--saveWithUncertainties` covariances scale by `0.989` (errors `~1.1%` smaller).
- **Expected-limit tolerance at low CL:** Combine's expected-limit search stops once NLL is within `0.05 * tolerance` (`0.005` by default) of the target rise. At 95% CL (smallest rise `0.57`), that keeps limits within `0.5%`; at low CL (`--cl 0.3`, rises `0.025`/`0.011`; `--cl 0.2`; `--cl 0.05`), Combine stops far from the exact crossings (`0.2490` vs `0.2734`; `0.0938` vs `0.0643`, 46% high; or raw initial steps `0.0625, 0.0938, 0.1250, ...`), whereas tightening `--cminDefaultMinimizerTolerance 0.001` makes Combine match `hep-combine`'s exact crossings (`0.1835`/`0.2734` vs `0.1833`/`0.2734`). Near zero (`--cl 1e-10`), `hep-combine` prints `0.0000` where Combine prints no expected limit.
- **Minimizer name validation & stop order:** `--cminDefaultMinimizerType` (`Minuit`, `Minuit2`, `GSLMultiMin`), `--cminDefaultMinimizerAlgo` (`Migrad`/`Simplex`/`Combined`/`Scan` for Minuit/Minuit2; `ConjugateFR`/`ConjugatePR`/`BFGS`/`BFGS2`/`SteepestDescent` for `GSLMultiMin`), and `--cminFallbackAlgo` (`Type[,Algo],strategy[:tolerance]`) are validated against Combine's table; invalid names stop with Combine's message and exit status `1` (note: Combine exits `0` without a result on bad minimizer names, and segfaults on `GSLMultiMin` in some builds). Validation stops follow Combine's precedence: Boost parse errors → unknown method → missing datacard → invalid minimizer names → invalid method sub-option (`--run`, `--algo`, missing GoF `--algo`) → semantic value refusals (`--cl nan`, `--points -1`, unsupported `--X-rtd`, unknown parameter names). Unrecognized options stop immediately where parsed; `-h` runs after Boost parse checks and before method validation.
- **`--robustFit 1`:** In `FitDiagnostics` and `MultiDimFit --algo singles`, Combine searches for the $\Delta\mathrm{NLL} = 0.4945$ crossing (half the $\chi^2_1(0.68)$ quantile rather than Minos's $\Delta\mathrm{NLL} = 0.5$, i.e. $0.6827$, making a parabolic interval `0.55%` narrower, e.g. `-1.221/+1.389` vs `-1.228/+1.397`). `hep-combine` finds those exact crossings (`--stepSize`, `--setCrossingTolerance`, `--setRobustFitTolerance` do not loosen them). When nothing except `r` is fitted (no free nuisances, and `autoMCStats` analytic without `MINIMIZER_no_analytic`), Combine's search fails to find an end and reports the distance to each end of `r`'s range (`2 -2/+18`); `hep-combine` matches this and prints a notice advising to omit `--robustFit` for the 68% interval.

### 2.3 Parameter Ranges and What Each Method Fits

Combine creates every parameter in a box range, and its methods differ in which ranges they strip before fitting. `hep-combine combine` matches each method's ranges:

- **Gaussian nuisances (`lnN`, `shape*`, `autoMCStats`):** Created in `[-7, 7]` (or `[-4, 4]` for `shape` itself; when one name appears on multiple lines, the first line determines its range). `FitDiagnostics` and `MultiDimFit` remove these bounds before fitting (`optimizeBounds`), whereas `Significance`, `AsymptoticLimits`, `GoodnessOfFit`, and dataset-generation fits keep them (so a strong pull caps at `±7` or `±4`, e.g., significance `15.21` vs `14.90` unbounded).
- **Non-Gaussian nuisances:** `gmN` and per-process Poisson MC-stat parameters always keep Combine's count-derived ranges (in both `combine` and native commands). `lnU` and `shapeU` stay in `[-1, 1]`; `param`, `rateParam`, and `extArg` keep their card ranges.
- **Global observable ranges:** Each constraint's global observable also carries Combine's range. When an Asimov dataset shifts the observable to a post-fit value (e.g., a `gmN` with `N = 2` caps its global observable at `24`), a fit pulling the parameter to `38` produces an Asimov dataset whose own best fit is not at `r = 0` — reproduced identically here.
- **Signal strength `r` range:** Default `[0, 20]` (or from a `param` line on `r`). `--rMin` and `--rMax` override it (negative `--rMin` is supported), and `--setParameterRanges r=lo,hi` applies after both regardless of flag order (last range for a given parameter wins). Because RooFit applies `--rMin` before `--rMax`, passing `--rMin 30 --rMax 40` when `r` starts in `[0, 20]` silently yields `[20, 40]` in Combine; `hep-combine` stops and reports this (use `--setParameterRanges r=30,40` or `--rMin 20 --rMax 30`). A degenerate single-point range (`--rMax 0`, `--rMin 20`, `r=5,5`) is also refused.
- **Starting `r` in `MultiDimFit` and `GoodnessOfFit`:** Both start `r` at `1`, or at the midpoint of `[rMin, rMax]` if either flag is given; `--setParameters r=...` and `-t` signal strength override it, whereas `--setParameterRanges` does not move the value. If `--setParameterRanges` leaves `r` outside its range (`--rMax 20 --setParameterRanges r=0,8`), Combine's first fit freezes `r` at the midpoint (`4`) regardless of data; `hep-combine` stops and recommends `--setParameters r=1`.
- **`AsymptoticLimits` dynamic `rMax`:** Before searching for the observed limit, Combine fits `r` in its current range. If the data's best `r` exceeds the top, the observed limit is measured from the boundary fit (and `hep-combine` prints a notice). When expected limits run first (not `--run observed`), Combine widens the upper bound to `1.1 * r` whenever its search probes at or above the top (e.g. `--rMax 3` becomes `[0, 6.09]` before fitting data with $\hat{r} = 4.4$). `hep-combine` replays that search step-for-step in single precision so the post-expected range matches Combine's. (`Significance` does not depend on `rMax`.)
- **Observed-limit search ceiling:** Combine caps its observed-limit search at `32 * (r_hat + 3 * r_err)`. From a very tight `--rMax` (~50× below the limit), Combine's search can terminate early (`6.2874` with `--run observed --rMax 0.05` when the true crossing is `11.8016`). `hep-combine` computes the exact crossing and prints where Combine's search ceiling lies whenever it falls short.
- **`--setParameterRanges`, `--setParameters`, `--freezeParameters`:**
  - `--setParameterRanges` sets bounds without moving the value (`setRange`); `--setParameters` runs afterward and clamps into bounds (`setVal`). A value left outside its range still governs dataset generation, `--freezeParameters`, `tree_prefit`, and `nll_min`.
  - A Gaussian nuisance left outside its range is still fitted inside the range (and loses the range in `FitDiagnostics`/`MultiDimFit`). An unconstrained/non-Gaussian parameter (`rateParam`, `extArg`, `gmN`, `lnU`) left outside its range confuses Minuit in Combine into holding it at the midpoint (`2.36` vs `3.91`); `hep-combine` stops and suggests `--setParameters` inside the range.
  - A zero-width range (`SF=2,2`) holds an unconstrained parameter at its prior value (or a constrained parameter if already at that value). A constrained nuisance or `param` parked elsewhere is neither properly held nor fitted by Combine (and fails in `FitDiagnostics`/`MultiDimFit`), so `hep-combine` stops and names the freezing flags.
  - `--freezeParameters` supports parameter names, `rgx{...}`, `var{...}`, `allConstrainedNuisances`, and `prop_bin*` selectors (and `--freezeNuisanceGroups` supports `^group` complements and `autoMCStats`). `Significance`, `AsymptoticLimits`, and `FitDiagnostics` float `r` automatically; `--freezeParameters r` is refused in `MultiDimFit` and `GoodnessOfFit` (use `--fixedSignalStrength`).
- **`MultiDimFit` without `--algo`:** Prints the best fit alone, as Combine does.

### 2.4 Datasets, Asimov Generation & Saturated GoF

- **`-t -1` (Asimov):** Generated at `--expectSignal` (or `--setParameters r=...`, or `0` if neither is given), with nuisances at `--setParameters`. If the requested signal strength lies outside `r`'s range, it is clamped to the nearest bound first (matching RooFit) and a notice is printed.
- **`--toysFrequentist` & `--bypassFrequentistFit`:** With `--toysFrequentist`, nuisances are fitted to data with `r` held at the target signal strength, expected yields are generated at the post-fit nuisances, and each global observable shifts to its nuisance's fitted value clipped to its range (`asimovDatasetWithFit`). `--bypassFrequentistFit` skips the fit while still shifting observables (and implies `--noFitAsimov` in `AsymptoticLimits`).
- **GoF toys (`-t N --toysFrequentist`):** Generated at `--expectSignal` (`0` if omitted; see quirk `Q008`), drawing each active nuisance's global observable around its post-fit value within its range (held or unused nuisances are not drawn), then refitting each toy with `r` free (or held at `--fixedSignalStrength`).
- **Saturated statistic:** Twice the NLL difference from the fit to the saturated model, where Combine's saturated model includes the constraint terms minimized under the exact same frozen parameters and bounds — so a nuisance held away from its global observable cancels cleanly between both models.

### 2.5 Conditions Stopped Explicitly Rather Than Diverging

To avoid silently producing misleading numbers where Combine itself prints broken/degenerate output, `hep-combine combine` stops with an explanatory message on:

- `-t -1 --toysFrequentist` in `FitDiagnostics` (Combine mixes nominal pre-fit shapes with post-fit likelihoods);
- `--run blind` or `--noFitAsimov` combined with `-t -1 --toysFrequentist` or `--setParameters` on a Gaussian nuisance;
- `-t N` with negative `N` (other than `-1`);
- Non-Gaussian parameters (or `r` in `MultiDimFit`/`GoodnessOfFit`) left outside `--setParameterRanges`;
- Zero-width range on a constrained nuisance positioned away from that value, or on a `param` in `FitDiagnostics`/`MultiDimFit`;
- `--rMin` above initial `rMax`, or single-point `r` range (Combine prints `0.0000` / `0 0/+0`);
- `AsymptoticLimits` `--cl` not strictly in `(0, 1)` (e.g., `--cl 1` or `--cl 0.99999998`, which rounds to `1.0f32`), so close to `0` that `1 - cl == 1` (`--cl 1e-30`), or so low that every `r` above $\hat{r}$ is already excluded;
- Data so far below background (~38$\sigma$) that both $\mathrm{CL}_{s+b}$ and $\mathrm{CL}_b$ underflow to `0.0` in IEEE-754 `f64`;
- `inf` or `nan` in any numerically active option (`-m`, `--rMin`, `--rMax`, `--cl`, `--expectSignal`, `--fixedSignalStrength`, `--rAbsAcc`, `--rRelAcc`, `--cminDefaultMinimizerTolerance`);
- Negative `--numToysForShapes` or negative `--points` (except `-0`, which Boost parses as `0`);
- Unknown parameter names or non-numeric values (`lumi=nan`) in `--setParameters`, `--setParameterRanges`, or `--freezeParameters`;
- `--saveOverallShapes` (overall cross-channel covariance histogram not written in `hepFitDiagnostics*.root`; use `hep-combine postfit-shapes --covariance` or `hep-combine simplified`).

### 2.6 Output ROOT File Schema & Intentional Differences

- **`hepCombine<name>.<Method>.mH<mass>[.<seed>].root`** *(or `higgsCombine...` with `--combine-filenames`)*: Prefixed with `hepCombine` by default (distinct from official CMS Combine's `higgsCombine*.root` so R&D outputs are never confused with official collaboration files). Contains the `toys` directory and the `limit` `TTree` (plus companion `.toys.json` when `--saveToys` is used in `GenerateOnly`, `.grid.json` when `--saveGrid` is used in `HybridNew`, and `nll`/`nll0` branches when `--saveNLL` is passed to `MultiDimFit`). `--toysFile` and `--readHybridResults` decode real CMS Combine ROOT files, while `hep-combine`'s own `--saveToys` (`TTree`s + `.toys.json`) and `--saveGrid` (`.grid.json`) are native formats not read back by official Combine.
- **`hepFitDiagnostics<name>.root`** *(or `fitDiagnostics<name>.root` with `--combine-filenames`)*: Prefixed with `hepFitDiagnostics` by default, laid out in Combine's directory and branch order:
  - With `--saveShapes`: `shapes_prefit`, `shapes_fit_b`, `shapes_fit_s` (omitted for skipped/failed fits), one directory per channel holding `data` (`TGraphAsymmErrors` with ROOT's exact Garwood Poisson errors, titled after the channel's first process), each non-zero-rate process (`TH1F` in Combine's normalization order), `total`, `total_signal`, `total_background` (when present), and `total_covar` (`TH2F`, zeroed unless `--saveWithUncertainties`). Multi-channel cards pad narrower channels to the widest bin count (`0`, or `1e-9 * rate` without `autoMCStats`). A card without a `shapes` line produces empty shape directories (like Combine with `--forceRecreateNLL`), with a note that `shapes * * FAKE` turns each channel into a 1-bin shape.
  - `tree_fit_sb`, `tree_fit_b`, `tree_prefit`: fit status, `r` and errors (`rErr` uses Minuit's bounded `Int2extError` transform even at `r = 0`), `nll_min` (and `nll_nll0`), every global observable (`<name>_In`, none for `lnU`/`shapeU`), then every free nuisance in card order followed by `autoMCStats` parameters. Frozen nuisances retain `<name>_In` only. Skipped/failed fits store Combine's placeholders (`status = -1`, `-999`). When Minuit has nothing to fit in the B-only fit (no free nuisances and `autoMCStats` handled analytically), `tree_fit_b` records `status = -1` and omits `shapes_fit_b` (and cards with no constrained nuisances omit `shapes_prefit` and empty `tree_prefit`).
  - With `--robustHesse 1`: `rErr` is the robust-covariance error and the printed/stored interval spans `r`'s full range (matching Combine's robust result, with an explanatory note). With `autoMCStats` the robust Hessian is over the fitted parameters and the bins' Barlow–Beeston-lite parameters, as Combine's is (it steps every floating parameter once its analytic treatment is off); the log says how many of each.

**Objects Combine writes that `hep-combine` omits (or differs on):**
- RooFit C++ serialization objects (`fit_b`/`fit_s` `RooFitResult`, `nuisances_prefit`, `norm_prefit`/`norm_fit_b`/`norm_fit_s` `RooArgSet` under `--saveNormalizations`, `ProcessID0`, and `RooDataSet` objects inside `toys/`).
- Extra-bin padding errors (`~1e-9` of rate error) and `CropUnderflows` (`1e-9 * rate` on empty template bins) are stored as `0`.
- Histogram running statistics (`fTsumw`, etc.) reflect the actual stored bin contents rather than Combine's fill-order artifacts (mean and RMS match).
- Pre-fit `autoMCStats` bin contents match the card's exact rates (avoiding Combine's `~2e-5` pre-fit drift).
- Observed-limit `limitErr` in `AsymptoticLimits` is `0` because the crossing is solved to full precision (`1e-6`).

**Known intentional numerical differences from Combine:**
- **Optimizer tolerance:** Combine stops at default tolerance `0.1` (`~5e-4` in `r`, `~5e-5` in `deltaNLL`); `hep-combine` converges to `EDM < 1e-6` (matching Combine with `--cminDefaultMinimizerTolerance 0.001` or `1e-5`).
- **Minos failures on boundaries:** When $\hat{r}$ sits at `rMin` or `rMax`, Combine's Minos occasionally fails and falls back to the range distance; `hep-combine` always finds the exact open-side crossing and `0` on the boundary side.
- **`--robustFit 1` and `FITTER_*` defines:** `hep-combine` finds exact $\Delta\mathrm{NLL} = 0.4945$ crossings without Combine's `FITTER_NEW_CROSSING_ALGO` (`±0.1` drift) or `FITTER_DYN_STEP` (`0.002` drift) approximation noise.
- **Unbounded likelihoods & asymmetric `param` toys:** A card with no lower/upper bound on `r` (e.g. an unconstrained `rateParam` on the sole background) has no meaningful limit in either tool; asymmetric `param` lines (`-0.5/+2`) use a symmetric toy observable constraint.
- **Native vs `combine` ranges:** Native `hep-combine` commands (`fit`, `limits`, `significance`, `diagnostics`, `impacts`) fit without `±7`/`±4` Gaussian nuisance bounds (like `FitDiagnostics`); use `hep-combine combine` when you want method-specific Combine bounds.
- **Multiple minima with `autoMCStats`:** Because a process's MC error scales with its rate, inflating a process can create a distant second minimum. `-M FitDiagnostics` does not run the `autoMCStats` runaway-minimum scan by default (matching Combine); pass `--runawayScan` (or `--deepest` to refit from a deeper minimum) on binned datacards, or use native `hep-combine fit --starts N` to enumerate all distinct minima.

---

[Documentation Hub](README.md) · [Examples](EXAMPLES.md) · [Statistical Methods](STATISTICAL_METHODS.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)
