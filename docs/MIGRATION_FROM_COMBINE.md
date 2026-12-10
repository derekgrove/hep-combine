# Migrating from CMS Combine to `hep-combine`

> [Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Statistical Methods](STATISTICAL_METHODS.md) · **Migration Guide** · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)

`hep-combine` is a standalone, zero-ROOT, zero-CMSSW statistical fitting engine written in pure Rust (`#![forbid(unsafe_code)]`) that implements the CMS Combine likelihood, statistical methods, and ROOT `TTree`/histogram output formats. You can adopt it incrementally: start with the Combine-style `combine` symlink (passing `--combine-filenames` if scripts expect `higgsCombine*.root` / `fitDiagnostics*.root`), or switch to the single-command native `hep-combine` workflows and Python/Rust API facade.

> Tip: Run `hep-combine migrate` (or `hep-combine migrate --json`) at any time in your terminal for a quick interactive cheat-sheet.

---

## 1. Two Ways to Run

### Option A: Combine-Style `combine` CLI

Create a symlink named `combine` pointing at `hep-combine` (or prefix commands with `hep-combine combine`):

```sh
ln -s "$(which hep-combine)" combine
./combine -M AsymptoticLimits card.txt -m 125 -n .demo [--combine-filenames]
./combine -M Significance -t -1 --expectSignal 1 card.txt
./combine -M FitDiagnostics card.txt --saveShapes --saveWithUncertainties
./combine -M MultiDimFit --algo singles --rMin -2 --rMax 5 card.txt
```

The Combine-style front end follows Combine's Boost `program_options` parsing rules (including unambiguous long-option prefix matching such as `--toysFreq` or `--rMa`) and accepts text datacards directly without a `text2workspace.py` step. Keep three practical differences in mind when adapting existing Combine scripts:

- **Output filenames:** By default, uncompressed ROOT outputs are prefixed with `hepCombine*.root` and `hepFitDiagnostics*.root` so R&D runs never overwrite official CMS Combine files. Pass `--combine-filenames` to write `higgsCombine*.root` and `fitDiagnostics*.root`.
- **Downstream RooFit-object tools:** `hepFitDiagnostics*.root` writes trees (`tree_fit_sb`, `tree_fit_b`, `tree_prefit`) and `shapes_*` directories readable by ROOT and `uproot`, but omits RooFit C++ `RooFitResult` (`fit_s`/`fit_b`), `nuisances_prefit`, `norm_*` `RooArgSet`, and `RooWorkspace` objects. Tools that read those objects (`diffNuisances.py`, `PostFitShapesFromWorkspace`, `combineTool.py -M Impacts`) will not work directly on `hepFitDiagnostics*.root` — use native `hep-combine pulls`, `postfit-shapes`, and `impacts` instead.
- **Workspace inputs & `--physicsModel`:** On binary `.root` `RooWorkspace` (supported class subset; 1D `FastVerticalInterpHistPdf2` from non-`autoMCStats` `text2workspace.py` is not decoded — pass the datacard instead) or declarative/HS3 workspaces, 5 `-M` methods are supported (`FitDiagnostics`/`MaxLikelihoodFit`, `MultiDimFit`, `Significance`/`ProfileLikelihood`, `AsymptoticLimits`, `GenerateOnly`), and `--physicsModel`/`--PO` apply to datacards only.

### Option B: Native `hep-combine` Subcommands (Recommended for New Workflows)

Native subcommands collapse multi-step Combine + `CombineHarvester` pipelines into single, multi-threaded commands with structured JSON outputs, optional SHA-256 provenance stamps, and statistically exact defaults:

```sh
hep-combine summary      card.txt
hep-combine lint         card.txt
hep-combine validate     card.txt --official-json validation.json
hep-combine fit          card.txt --json fit.json --provenance
hep-combine limits       card.txt --json limits.json --provenance
hep-combine significance card.txt --expected --expect-signal 1 --json sig.json --provenance
hep-combine diagnostics  card.txt --out diag/ --no-plots
hep-combine impacts      card.txt --out impacts/
hep-combine scan         card.txt --points 25 --json scan.json
hep-combine pulls        card.txt --pull-def compatAsym --format markdown
```

---

## 2. Side-by-Side Command Mapping

| Task | CMS Combine / `CombineHarvester` | Native `hep-combine` | Combine-style `hep-combine combine` |
|---|---|---|---|
| Inspect card structure | `head` / `ValidateDatacards.py` | `hep-combine summary card.txt` | — |
| Static fit-hazard check | *(none)* | `hep-combine lint card.txt` | — |
| Card validation (11 checks + model) | `ValidateDatacards.py card.txt --jsonFile v.json` | `hep-combine validate card.txt --official-json v.json` | — |
| Combine datacards | `combineCards.py ch1=a.txt ch2=b.txt > comb.txt` | `hep-combine combine-cards ch1=a.txt ch2=b.txt --out comb.txt` | — |
| Build workspace / physics model | `text2workspace.py card.txt -P ... --PO ... -o ws.root` | Not needed: pass `--model SPEC --po OPT` (or `--model-file`) directly | Pass `--physicsModel SPEC --PO OPT` directly |
| Maximum-likelihood fit | `combine -M MultiDimFit --algo none card.txt` | `hep-combine fit card.txt [--fix r=0] [--starts 40] [--json f.json] [--provenance]` | `hep-combine combine -M MultiDimFit --algo none card.txt` |
| Asymptotic CLs / Pmu limits | `combine -M AsymptoticLimits card.txt` + `CollectLimits` | `hep-combine limits cards/*.txt [--blind] [--cl 0.95] [--json limits.json] [--provenance]` | `hep-combine combine -M AsymptoticLimits card.txt` |
| Discovery significance | `combine -M Significance card.txt [-t -1 --expectSignal 1]` | `hep-combine significance card.txt [--expected --expect-signal 1] [--uncapped] [--provenance]` | `hep-combine combine -M Significance card.txt` |
| Pre/post-fit diagnostics & plots | `combine -M FitDiagnostics --saveShapes --saveWithUncertainties` + plot scripts | `hep-combine diagnostics card.txt --out diag/ [--toys 200] [--do95] [--groups g.toml]` | `hep-combine combine -M FitDiagnostics card.txt --saveShapes --saveWithUncertainties` |
| Nuisance impacts | `combineTool.py -M Impacts` (3 stages) + `plotImpacts.py` | `hep-combine impacts card.txt --out impacts/ [--expected]` | — |
| Nuisance pull table | `diffNuisances.py fitDiagnostics.root` | `hep-combine pulls card.txt [--pull-def compatAsym] [--format markdown\|latex\|json]` | — |
| 1D likelihood scan (+ breakdown) | `combine -M MultiDimFit --algo grid --points 50` + `plot1DScan.py` | `hep-combine scan card.txt --points 50 [--breakdown syst] [--json s.json] [--out s.pdf]` | `hep-combine combine -M MultiDimFit --algo grid --points 50 card.txt` |
| 2D likelihood contour | `combine -M MultiDimFit --algo contour2d` | `hep-combine contour card.txt --pois r1,r2 --out c2d.pdf` | `hep-combine combine -M MultiDimFit --algo contour2d card.txt` |
| Goodness-of-Fit (`saturated`/`KS`/`AD`) | `combine -M GoodnessOfFit --algo ... -t 500` + `CollectGoodnessOfFit` + `plotGof.py` | `hep-combine gof card.txt --algo saturated\|ks\|ad --toys 500 --json gof.json [--plot g.pdf]` | `hep-combine combine -M GoodnessOfFit --algo saturated -t 500 --toysFrequentist card.txt` |
| Toy-based `HybridNew` limits | `combine -M HybridNew --LHCmode LHC-limits -T 2000` | `hep-combine hybrid-limits card.txt --test-stat LHC --toys 2000 [--expected] --json hl.json` | `hep-combine combine -M HybridNew --LHCmode LHC-limits -T 2000 card.txt` |
| Feldman–Cousins intervals | `combine -M FeldmanCousins --cl 0.90 -T 1000` | `hep-combine feldman-cousins card.txt --cl 0.90 --toys 1000 --json fc.json` | `hep-combine combine -M FeldmanCousins --cl 0.90 -T 1000 card.txt` |
| Channel compatibility | `combine -M ChannelCompatibilityCheck` | `hep-combine ccc card.txt --json ccc.json` | `hep-combine combine -M ChannelCompatibilityCheck card.txt` |
| Bayesian limits & MCMC/HMC | `combine -M BayesianSimple\|BayesianToyMC\|MarkovChainMC` | `hep-combine bayesian card.txt --method hmc --prior flat --cl 0.95 --json b.json` | `hep-combine combine -M MarkovChainMC card.txt` |
| Post-fit physical shapes | `PostFitShapesFromWorkspace -w ws.root -f fd.root:fit_s -o out.root` | `hep-combine postfit-shapes card.txt --out out.root --covariance [--freeze p]` | — |
| Parametric / `RooMultiPdf` envelope | `combine -M MultiDimFit --setParameters pdfindex=...` | `hep-combine envelope-scan ws.root --poi r --points 41 --json env.json` | `hep-combine combine -M MultiDimFit --algo grid ws.root` |
| HS3 `v0.2` / `pyhf` export | *(external converters)* | `hep-combine hs3 card.txt --to-hs3 model.hs3.json --to-pyhf model.pyhf.json` | — |

---

## 3. Flag Translation Reference

| Combine Flag (`hep-combine combine`) | Native `hep-combine` Flag | Notes |
|---|---|---|
| `-m 125` / `--mass 125` | `--mass 125` | Substitutes `$MASS` in `shapes` lines (default `120`) |
| `--rMin -5 --rMax 10` | `--r-min -5 --r-max 10` | Negative lower bounds are supported everywhere |
| `-t -1 --expectSignal 1` | `--expected --expect-signal 1` | Pre-fit Asimov dataset |
| `--run blind` | `--blind` | Expected-only limits from pre-fit Asimov |
| `--qtilde 0\|1` | `--qtilde 0\|1` | `1` = bounded LHC $\tilde{q}_\mu$ (default); `0` = unbounded $q_\mu$ |
| `--rule CLs\|Pmu` | `--rule CLs\|Pmu` | `CLsplusb` is rejected (matching Combine `IR-06`) |
| `--uncapped 1 --pvalue` | `--uncapped --pvalue` | Signed discovery significance & one-sided $p$-value |
| `--signalForSignificance R` | `--null-signal R` | Non-zero null hypothesis $\mu_0$ |
| `--freezeParameters SPEC` | `--freeze SPEC` | Supports `rgx{}`, `var{}`, `allConstrainedNuisances`, `prop_bin*` |
| `--freezeNuisanceGroups G` | `--freeze-groups G` | Supports `^grp` complement and `autoMCStats` |
| `--setParameters r=0 --freezeParameters r` | `--fix r=0` | Sets value AND freezes it (repeatable in `fit`, `fast-scan`, `parametric-fit`; note `--setParameters` alone only sets a starting value without freezing) |
| `--physicsModel M --PO OPT` | `--model M --po OPT` | Datacards only (refused on compiled workspaces); built-in (`multiSignalModel`, `cVcF`, `interferenceModel`, `stxs_eft`, ...) or `--model-file` |
| `--channel-masks --setParameters mask_SR=1` | `--mask SR` (or `--mask mask_SR=1`) | Masked channels are excluded from fits, z-scores, and $\chi^2$ |
| `--combine-filenames` | *(native writes explicit `--out`)* | Writes `higgsCombine*.root` / `fitDiagnostics*.root` instead of default `hepCombine*.root` / `hepFitDiagnostics*.root` |
| `--runawayScan` | `fit --starts N` | Opt-in `FitDiagnostics` `autoMCStats` runaway-minimum scan (off by default matching Combine) |
| `--no-continuation` / `--continuation 0\|1` | *(parallel by default)* | Controls `MultiDimFit` grid continuation sweeps (`0` disables continuation) |
| *(parametric weighted data)* | `parametric-fit --asymptotic-error` / `--sumw2` | `--asymptotic-error` computes exact Huber–White/Langenbruch sandwich $H^{-1} J H^{-1}$; `--sumw2` matches RooFit `SumW2Error` $H_1^{-1} H_2 H_1^{-1}$ |
| `--quirks strict\|safe\|list` | *(native is always exact)* | Controls documented Combine compatibility quirks (Section 4) |
| *(new)* | `--provenance` | Stamps crate version + input SHA-256 (and shape file digests) into `fit`, `limits`, and `significance` outputs |

---

## 4. Compatibility Quirks (`--quirks strict|safe|list`)

CMS Combine `v10.3.1` / `v11.1.0` contains seven documented edge-case behaviors where exact Combine reproduction differs from statistically exact inference. `hep-combine` tracks every one in a centralized registry (`hep-combine quirks` or `hep-combine --quirks list`):

| ID | Area | `--quirks strict` (default in `hep-combine combine`) | `--quirks safe` & Native `hep-combine` |
|---|---|---|---|
| `Q003` | `AsymptoticLimits --rule Pmu` | Squares negative $s_q$ (`AsymptoticLimits.cc:467`), giving a positive $-2\sigma$ limit at 95% CL | Returns exact `0.0` (or left-side crossing when $\mu_0 \ne 0$) when $s_q \le 0$ |
| `Q004` | `[nofloat]` nuisance attribute | Floats `[nofloat]` nuisances in fits (pinned only in LHC `HybridNew`) | Freezes `[nofloat]` nuisances in fits and reports status |
| `Q005` | `allConstrainedNuisances` | Includes flat `lnU` / `shapeU` nuisances | Excludes flat unconstrained `lnU` / `shapeU` nuisances |
| `Q006` | `MultiDimFit --algo singles` | Reports nearest lower crossing on disjoint 68% sets | Reports outermost lower crossing with explicit disjoint notice |
| `Q007` | `RooMultiPdf` penalty count | Counts construction-time non-constant parameters even if frozen at fit time | Counts fit-time active free parameters and reports discrepancy |
| `Q008` | `GoodnessOfFit -t N` default | Generates toys at $r = 0$ when `--expectSignal` is omitted | Explicitly documents $r = 0$ default and honors `--expectSignal` |
| `Q012` | `MultiDimFit --floatOtherPOIs 1` | Uses $\mathrm{dof} = K + n_{\text{other}}$ (`MultiDimFit.cc:1130`) | Uses statistically exact profile-likelihood $\mathrm{dof} = K$ |

Whenever a quirk triggers under `hep-combine combine --quirks strict`, a single deduplicated `[quirk Qxxx]` notice is printed to `stderr` so results are never silently surprising.

---

## 5. Run Provenance & Reproducibility (`--provenance`)

Pass `--provenance` to native `fit`, `limits`, or `significance` to record deterministic FIPS 180-4 SHA-256 input hashes and software metadata directly in stdout and `--json` outputs:

```sh
hep-combine fit          card.txt --json fit.json --provenance
hep-combine limits       card.txt --json limits.json --provenance
hep-combine significance card.txt --expected --json sig.json --provenance
```

Each stamped JSON object carries a `provenance` block:

```json
{
  "crate_name": "hep-combine",
  "crate_version": "2.0.0",
  "command": "fit",
  "input_path": "card.txt",
  "input_sha256": "<64-char lowercase hex>",
  "quirk_mode": "native",
  "seed": null,
  "extra": { "mass": "120" }
}
```

In `limits` and `significance` (which accept multiple datacards), `provenance` is embedded inside each card's result object so `hep-combine plot-limits` continues to read `limits.json` without modification.

---

## 6. Rust & Python API Facade (`hep_combine::api`)

For programmatic workflows, `hep_combine::api` provides a narrow 12-function facade over `BinnedModel` and `WorkspaceModel` with typed `CombineError` variants (`Io`, `Datacard`, `RootData`, `Unsupported`, `UnknownName`, `Numerical`, `Schema`, `Cli`, `Other`) and `#[derive(Serialize)]` summaries carrying `RunProvenance`:

1. `load_binned(path, mass)`
2. `load_workspace(path, opts)`
3. `fit(model, opts)`
4. `asymptotic_limits(model, opts)`
5. `significance(model, opts)`
6. `diagnostics(model, opts)`
7. `impacts(model, opts)`
8. `profile_scan(model, opts)`
9. `envelope_scan(ws, opts)`
10. `goodness_of_fit(model, opts)`
11. `hybrid_limits(model, opts)`
12. `export_pyhf(model)`

The PyO3 Python bindings (`bindings/python/`) map `CombineError` kinds directly to Python exceptions (`OSError`, `ValueError`, `NotImplementedError`, `RuntimeError`), release the Python GIL during heavy Rust compute (`fit`, `limits`, `significance`, `impacts`, `profile_scan`, `envelope_scan`, `bias_study`), and expose `api_fit`, `api_limits`, `api_significance`, and `provenance_sha256` helpers:

```python
import hep_combine

res = hep_combine.api_fit("card.txt")
lim = hep_combine.api_limits("card.txt", blind=True)
sig = hep_combine.api_significance("card.txt", expected=True)
digest = hep_combine.provenance_sha256("card.txt")
```

---

## 7. Verified End-to-End CLI Recipes

Every command below is executed hermetically in CI (`tests/v120_api_facade.rs`):

```sh
hep-combine --version
hep-combine quirks
hep-combine migrate
hep-combine summary      card.txt
hep-combine lint         card.txt
hep-combine validate     card.txt
hep-combine fit          card.txt --json fit.json --provenance
hep-combine diagnostics  card.txt --out diag/ --no-plots
hep-combine impacts      card.txt --out impacts/
hep-combine limits       card.txt --json limits.json --provenance
hep-combine significance card.txt --expected --json sig.json --provenance
hep-combine scan         card.txt --points 10 --json scan.json
hep-combine pulls        card.txt
hep-combine hs3          card.txt --to-hs3 model.hs3.json --to-pyhf model.pyhf.json
```

---

## 8. Performance Tips for Large CMS Analyses

- **Skip `text2workspace.py`**: Passing text datacards (plus `--model` / `--po` / `--mask`) eliminates ROOT startup and workspace serialization overhead.
- **High-dimensional models (hundreds to thousands of nuisances):** Use `hep-combine krylov-fit` (matrix-free trust-region Newton-CG with exact dual-number HVP; returns POI errors without dense $N \times N$ covariance allocation, tested on synthetic 1,200-bin / 600-nuisance cards) and `hep-combine global-impacts --krylov`. On routine `< 200`-nuisance cards, dense `fit` is comparable or faster and produces the full covariance needed for yields, pulls, and post-fit shapes.
- **Parallel toys, impacts & scans:** `impacts`, `scan`, `contour`, `gof`, `hybrid-limits`, `feldman-cousins`, and `envelope-scan` parallelize automatically across CPU cores via `rayon` with bit-reproducible per-platform SplitMix64 per-toy seeds (independent of `rayon` thread count).
- **Catch bad cards in milliseconds**: Run `hep-combine lint card.txt` and `hep-combine validate card.txt` before launching multi-hour batch grids.

---

[Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Statistical Methods](STATISTICAL_METHODS.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)
