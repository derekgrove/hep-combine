# Validation, Benchmarks & Security

> [Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Statistical Methods](STATISTICAL_METHODS.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · **Validation & Benchmarks**

This guide documents `hep-combine validate`, repo-reproducible numerical oracles and benchmarks against live CMS Combine `v10.3.1` (`ROOT 6.34.10` / `6.30.07`), version-stamped historical validation sweeps (`combine-fit v0.3.2` / `v1.0.1`), and binary ROOT / interchange security boundaries. CLI option semantics track CMS Combine `v10.3.1` / `v11.1.0`; all stored numerical oracles in this repository are measured against live CMS Combine `v10.3.1`.

---

## 1. `hep-combine validate`

`hep-combine validate card.txt` checks a datacard in three layers and exits with status `1` if any finding is an error:

```sh
hep-combine validate card.txt [--print-level 0..3] [--json report.json] [--official-json validation.json] \
    [--check-uncert-over 0.1] [--report-sig-under 0.001] [--report-bin-err-over 2] [--max-kappa 3] [--mass 120]
```

### 1.1 Three Validation Layers

1. **The eleven checks of CombineHarvester's `ValidateDatacards.py`** — evaluated on the exact numbers CombineHarvester holds (`ValidationTools.cc`). CombineHarvester replaces a shape process's rate with its histogram's integral, and that of a process in a `RooWorkspace` with what the workspace reports (read by `hep-combine` via `hep-root`). Its `shape` systematics carry `Up/nominal` and `Down/nominal` integral ratios, and an `lnN` `k` has `value_d = 0`. Passing `--official-json FILE` writes the exact `validation.json`: identical keys and nesting, sorted keys, four-space indentation, numbers formatted as `nlohmann::json` prints them, and `null` when empty. The printed text block matches the Python tool's summary.
2. **Everything Combine would stop on, all at once** — each finding reported with line and column numbers:
   - bad numbers, header counts, column counts, unknown directives;
   - duplicate or mixed-type nuisances, and `rateParam` / `param` / `group` / `autoMCStats` lines that name nothing;
   - missing shapes files (with a hint for absolute paths), including the file of a `RooWorkspace` line, searched as Combine searches: the path as written first, then relative to the card;
   - missing nominal, `Up`, and `Down` histograms;
   - templates with different bin counts within one channel;
   - `rate` and `observation` mismatches against histogram integrals, at Combine's `1%` and `0.5%` tolerances;
   - `"Null norm"` and `"Bogus norm"`;
   - `Up`/`Down` templates of a different histogram class than the nominal, and two morphing algorithms on one process.

   Constructs that Combine accepts but `hep-combine` does not are reported as a separate `notSupportedByHepCombine` finding rather than an error. `hep_combine::datacard::read` remains strict; this validation pass uses a separate tolerant reader.
3. **Model-level checks that neither Combine nor `ValidateDatacards.py` performs**:
   - flat and weak directions of the NLL's Hessian on the pre-fit Asimov data (eigenvalue at most `1e-8` of the largest; below `1e-3`, corresponding to an uncertainty above roughly `32` natural units);
   - bins with data or signal but no background;
   - `autoMCStats` bins with zero MC error, plus a per-channel preview of the parameters `autoMCStats` adds;
   - negative rates, negative bins, and `NaN` or infinite numbers anywhere (a `NaN` error on a finite content is an error only where Combine reads it — a template in an `autoMCStats` channel — a warning on any other template, and a note on `data_obs`, whose errors Combine never reads);
   - non-integer observations, zero-effect nuisances, nuisances with identical effects, and near-miss parameter names;
   - all four `lint` findings (extreme `lnN` factors, same-sided `lnN` factors, cells with MC error exceeding yield, empty bins whose MC-stat parameter can pin them at zero) emitted as coded rules.

### 1.2 Official `ValidateDatacards.py` Rules & Defaults

| Rule | Fires when | Default threshold |
|---|---|---|
| `uncertVarySameDirect` | A `shape`'s `Up` and `Down` both raise, or both lower, the yield | — |
| `uncertTemplSame` | A `shape`'s `Up` and `Down` match (every bin within `0.1%`) | — |
| `emptySystematicShape` | A `shape`'s `Up` or `Down` is empty while its process is not | — |
| `largeNormEff` | A `shape` changes the yield by more than the threshold on either side, or an `lnN` does on its up side | `--check-uncert-over 0.1` |
| `smallShapeEff` | A `shape`'s normalized `Up` and `Down` are both within a summed `0.001` of the nominal | `0.001` (fixed) |
| `smallShapeEff1bin` | Any `shape` on a one-bin template | — |
| `emptyProcessShape` | A process with rate (integral) `0` | — |
| `emptyBkgBin` | A bin whose total background is at most `0` | — |
| `binErrorIsNotSumw2` | (`autoMCStats` channels) a histogram using Poisson intervals (`BinErrorOption=TH1::kPoisson`), lacking `Sumw2` (`NoSumw2Defined`), or having errors `sqrt(N)` (`BinErrorIsSqrtN`) | — |
| `largeBinError` | (`autoMCStats` channels) a background bin whose relative error exceeds the threshold | `--report-bin-err-over 2` |
| `smallSignalProc` | A signal below this fraction of its channel's total signal | `--report-sig-under 0.001` |

The template checks (the first three, `smallShapeEff*`, `emptyBkgBin`, `binErrorIsNotSumw2`, `largeBinError`) run only on shape cards where every process comes from a histogram, matching `ValidateCards`.

### 1.3 CombineHarvester Stops, Artefacts & `RooWorkspace` Reading

Where CombineHarvester throws or crashes, `ValidateDatacards.py` writes nothing; `hep-combine validate` emits an `officialToolStops` finding and omits that object. Specifically, `ValidateDatacards.py` stops:

- while reading the card: missing histogram or unparseable number;
- on `rateParam`, `extArg`, and `param` lines (tracked in an internal workspace from each line onward, or from the start for `extArg`): a formula whose argument is not yet defined (defined further down or an ordinary nuisance), `@k` past the argument list, a parameter referenced by name without being listed as an argument, a number sharing a formula's name, or a workspace file that cannot be opened from the working directory, lacks the workspace, or owns no `RooAbsArg` of that name (a dataset does not count) — under ROOT `6.34`, each causes an uncaught exception or null pointer even when Combine itself accepts some of these cards;
- on a `RooWorkspace`: a `shapes` line whose workspace (or systematics-pattern workspace; a pattern without `:` names `""`) is absent from the file, or a `data_obs` that is not a workspace dataset (embedded datasets and PDFs do not qualify);
- during a check: an integer histogram template (`TH1I`, `TH1S`, ...), which Combine accepts normally, is truncated to integers during CombineHarvester normalization, emptying it and throwing when summing channel shapes.

Three artefacts of `ValidateDatacards.py` are faithfully reproduced in `validation.json` alongside explanatory findings:

- CombineHarvester recognizes the `bin`/`process`/`process`/`rate` block only when all four lines have identical token counts (an inline comment after `rate` breaks this); otherwise it silently reads zero processes and zero nuisances (`officialToolReadsDifferently`), and a zero-process card passes as a shape card.
- A channel with no background process (only an observation, or only signals) is reported as `emptyBkgBin` bin `1` because the sum of zero histograms is an empty one-bin histogram.
- A `param` line has no channel, so a shape card containing one produces an `emptyBkgBin` entry for the empty channel name `""` (reported as info here).

**`RooWorkspace` reading in `validate`:** Processes in a `RooWorkspace` follow CombineHarvester (`LoadShapes`, `Process::rate()`) using `hep-root`'s RooFit reader without evaluating arbitrary expressions. A matching dataset supplies the rate via its sum of entries (`RooDataHist` / `RooDataSet` weights); otherwise the object is treated as a PDF (any `RooAbsReal`) and the card's rate value remains (including `-1`, even when absent, as CombineHarvester permits). Either is multiplied by a `RooRealVar` `<object>_norm` if present, evaluated at the last `param` or `rateParam` value (clipped to range; `extArg` does not set it). A PDF whose `shapes` line has a systematics pattern looks up its normalization under that pattern with `$SYSTEMATIC` left literal. A `shape` systematic on such a process uses the `Up`/`Down` `RooDataHist` sum-of-entries ratios to nominal from the systematics-pattern workspace; without a pattern, or with PDFs, the card's values remain (`1` → `value_u = 1`, `value_d = 0`, an empty Down side). Whenever evaluation would be required or `hep-root` cannot decode a workspace layout, `workspaceNotEvaluated` explains why and skips dependent checks rather than guessing.

### 1.4 In-Repository Validation Check & Historical 684-Card Sweep

- **In-repository CI test (`tests/validate.rs`):** Verifies `hep-combine validate --official-json` against [`tests/vectors/validate/official.json`](../tests/vectors/validate/official.json), whose expected JSON is hand-derived from CombineHarvester's `ValidationTools.cc` / `ValidateDatacards.py` rules (it is not a stored `ValidateDatacards.py` transcript).
- **Historical measurement (`combine-fit v0.3.2`, external 684-card corpus not shipped in this repository):** Compared against `ValidateDatacards.py` itself (`CombineHarvester` commit `54fbb7a`, built against Combine `v10.3.1` and ROOT `6.34.10`) across **684 datacards** — 505 generated/synthetic/probe cards (258 generated test cards, 149 synthetic cards, 98 single-behavior probe cards), 176 cards from Combine's `data/` directory, and test fixtures (reproduction requires an external CombineHarvester build and the unshipped corpus):
  - **524 of 529 comparable cards** (`validation.json` byte-for-byte identical with identical printed summaries; 3,307 numbers on Combine's own cards alone), plus **5** documented gaps below;
  - **155 cards** where `ValidateDatacards.py` crashed/stopped and `hep-combine validate` emitted an accurate `officialToolStops` finding (zero false positives — never reported a stop when the official tool succeeded). *(Occasional transient ROOT-interpreter crashes in `ValidateDatacards.py` on otherwise valid cards were re-run.)*

**Documented gaps between `hep-combine validate --official-json` and `ValidateDatacards.py`:**

1. Unevaluated `RooWorkspace` expressions (`RooFormulaVar` / `RooAddition` normalizations — present in 12 Combine cards without changing any finding there; non-PDF functions integrated over observables; tree-store weighted entry sums; unsupported workspace layouts) emit `workspaceNotEvaluated` and skip `emptyProcessShape` / `smallSignalProc` / systematic checks (3 probe cards), and cannot verify `rateParam`/`extArg` workspace object membership (1 probe card).
2. PDF parameters inside a workspace are not promoted into CombineHarvester parameter defaults for `GetRate` when sharing a nuisance name (nuisances default to `0` unless set by `param`).
3. `rateParam` formula syntax checks unbalanced brackets and bare parameter names; an unknown identifier terminates `ValidateDatacards.py` unannounced (1 card).
4. `$MASS` defaults to `120` in Combine and `hep-combine`, whereas `ValidateDatacards.py` defaults to `*`; pass the same `--mass` to both when comparing.
5. `rateParam`/`extArg` workspace file paths resolve relative to the current working directory, matching CombineHarvester; run `hep-combine validate` from the same directory.
6. `nlohmann::json` formats doubles with Grisu2 while Rust uses shortest round-trip decimal formatting (identical on all tested numbers; could theoretically differ by 1 ULP on rare boundary values).
7. CombineHarvester differs from Combine itself (no inline comment stripping, silent skipping of wrong-length nuisance lines, literal non-`*` `autoMCStats` channel matching). Layer 1 follows CombineHarvester; Layers 2–3 follow Combine and report those discrepancies.

---

## 2. Numerical Validation Against CMS Combine `v10.3.1`

This section separates **repo-reproducible CI oracles** (verified in CI via `cargo test --locked --all-targets` and `cargo test --doc --locked` on the current `hep-combine 2.0.0` codebase: over 930 tracked unit, integration, and live Combine/ROOT oracle tests across 86+ tracked test binaries, 0 failed, 4 wall-clock benchmark assertions marked `#[ignore]`) from **historical external measurements** recorded with earlier releases on external/private card sets.

### 2.1 Repo-Reproducible Oracles & Interop Tests (`hep-combine 2.0.0`, CI-Verified)

#### A. Synthetic 500-Bin / 545-Parameter Combine `v10.3.1` Oracle (`tests/vectors/scale_500bin_combine_oracle.json`)

Measured against live **CMS Combine `v10.3.1`** (`ROOT 6.34.10`, tightened `--rRelAcc 1e-5 --rAbsAcc 1e-6 --cminDefaultMinimizerTolerance 1e-4`) on the tracked synthetic shape datacard [`examples/scale_500bin/card.txt`](../examples/scale_500bin/card.txt) (10 channels, 500 bins, 3,000 cells, 45 explicit parameters + 500 Barlow–Beeston-lite bins):

| Observable / Method | Live Combine `v10.3.1` Reference | `hep-combine 2.0.0` Observed Delta |
|---|---|---|
| Global ML `fit` `r_hat` vs `FitDiagnostics` | `0.609353` | `3.95e-5` rel (`hep-combine`: `0.609329`) |
| Global ML `fit` `r_hat` vs `MultiDimFit` | `0.609334` | `8.12e-6` rel |
| Global ML `fit` Hesse `r_err` | `0.273303` | `4.79e-4` rel (`hep-combine`: `0.273434`) |
| Global ML `fit` `ΔNLL` from prefit | `-19.833548` | `3.74e-8` rel |
| `MultiDimFit --algo singles --robustFit 1` 68% endpoints | `-0.264690 / +0.281156` | `3.80e-4` / `6.07e-4` rel |
| `AsymptoticLimits` observed (`95%` CLs) | `1.088452` | `1.64e-6` rel (`hep-combine`: `1.088450`) |
| `AsymptoticLimits` all 5 expected quantiles (`-2σ`..`+2σ`) | `exp0 = 0.514603` (`0.2730..1.0045`) | `<= 2.97e-5` max rel (`hep-combine` `exp0 = 0.514589`) |
| `Significance` observed Z | `2.345674` | `8.41e-8` rel |
| `Significance` Asimov expected Z (`--expectSignal 1`) | `3.884011` | `7.90e-8` rel |
| `MultiDimFit` 10-pt 1D grid (`r in [0, 2]`) `ΔNLL` | `0.0..9.050661` | `1.17e-6` max abs (`1.01e-5` max rel) |
| Top-3 `Impacts` (`jer_res`, `sf_bkg4`, `sf_bkg3`) `Δr` shifts | `0.08229`, `0.06607`, `0.06360` | `1.62e-4` max abs |

#### B. 16-Entry Live Combine `v10.3.1` Manifest (`tests/vectors/combine_oracle_manifest.json`)

Exercised in CI by `tests/v110_oracle_tiers.rs` (generated by `scripts/refresh_combine_oracles.sh` against live CMS Combine `v10.3.1`, `CMSSW_14_1_0_pre4`, `ROOT 6.30.07`):

- **16 entries** spanning counting, `gmN`/`lnU`, shape, `autoMCStats`, pinned BB-lite, post-fit diagnostics, masked signal regions, narrow unbinned Asimov cards, `HybridNew` toys, 2-POI `multiSignalModel`, and `RooMultiPdf` discrete profiling (`tests/vectors/wave3/t2w_parametric_ws.root`).
- **CI assertion tolerances:** `0.5%`–`5%` relative across limits/errors/yields (`0.005` abs on significance, `9%` on the `-2σ` discrete expected limit, `0.025` abs on `HybridNew` `CLs`).

#### C. Live ROOT `6.34` `RooJSONFactoryWSTool` HS3 Round-Trip (`tests/wave3a_arch_schema.rs`)

- Verifies bidirectional HS3 `v0.2` JSON export/import directly against live `ROOT 6.34` `RooJSONFactoryWSTool::importJSON` and `exportJSON` for both parametric and binned HistFactory models (executes automatically whenever a Python environment with PyROOT is present; skips gracefully in headless containers without ROOT).

#### D. Live Combine `v10.3.1` Binary `RooWorkspace` Fixtures (`tests/wave6_rc2_ws_phys.rs`)

- Verifies tracked binary `.root` workspaces generated directly by live `text2workspace.py` (`tests/fixtures/ws_bb.root`, `ws_plain.root`, `ws_bb_histsum.root`, `ws_eq_bb_histsum.root`, `hmorph_ws.root`) covering unequal-bin 1D `FastVerticalInterpHistPdf2` (with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf`, and `CMSHistFunc` horizontal morphing.

---

### 2.2 Historical Measurements: Core Likelihood, Limits, Significance, Diagnostics & Shapes (`combine-fit v0.3.2` / `v1.0.1`, External Cards)

> **Version & reproducibility note:** The measurements in §§2.2–2.3 below are **historical records from `combine-fit v0.3.2`** (plus one `MultiDimFit` `1,786`-bin real-card check at `v1.0.1` comparing the **dense `fit`** front end against Combine; `krylov-fit` was cross-checked against dense `fit` only, not separately against Combine). They were measured against standalone CMS Combine `v10.3.1` containers on external/private analysis and probe cards (144-bin, 456-bin, 1,786-bin, and probe suites) that are **not shipped in this repository** and are **not** run by `cargo test` or CI. Generic comparison scripts live in `references/` (`extract_fitdiagnostics.py`, `compare_with_combine.py`, and `references/validate_datacards/`).

- **Likelihood:** At Combine's best-fit point, post-fit yields matched in every channel to the precision Combine stored.
- **Expected & observed limits:** Matched to **5 significant digits** across all five expected quantiles and the observed limit once Combine's search/minimizer tolerances (`--rRelAcc`, minimizer tolerance) were tightened.
- **Significance:** Expected significance agreed to **`1e-6`**.
- **`FitDiagnostics`:** Post-fit nuisances (values and errors) agreed to **4 decimal places**; pre/post-fit yields agreed to **`1e-7`**. With `--toys`, uncertainties matched within Combine's 200-draw Monte Carlo noise; with `20,000` draws on both sides, every bin error of a low-statistics card (`prefit`, `fit_b`, `fit_s`) agreed within **`1.7%`**.
- **`FitDiagnostics` ROOT files (`hep-combine combine -M FitDiagnostics --saveShapes --saveWithUncertainties`):** Verified across seven synthetic cards and probe cards (zero rates, `FAKE` and mixed channels, rate formulas, `-t -1`, `--skipBOnlyFit`, `--skipSBFit`). Object layout and tree branch order matched Combine (modulo omitted RooFit C++ objects). Data `TGraphAsymmErrors` and `tree_prefit` were identical; Garwood Poisson errors matched ROOT bit-for-bit across `2,213` counts (ROOT `6.34` and `6.38` on macOS arm64; Linux libm `exp`/`log` can shift the last bit by `2e-16`). `total_covar` diagonals matched squared total errors to `1e-7` (`TH2F` float precision); at `20,000` toys, every covariance element was within `0.029` of Combine in $\sqrt{\mathrm{var}_i \mathrm{var}_j}$ units (`shape_auto`; `0.024` on `lowstat`), variances within `2.6%`, correlations within `0.024`, and per-process bin errors within `1.5%` (`1.7%` on `lowstat`). Extra padding bins without `autoMCStats` matched pre-fit bit-for-bit. ROOT `6.34`, ROOT `6.38`, and `uproot` read every file identically.
- **Fits ending on a bound:** On a deficit card ($\hat{r} = 0$), Combine yielded signal $0 \pm 0$ and backgrounds `18.003 ± 1.943` and `41.854 ± 3.10` (`40,000` toys); `combine-fit` yielded `18.003 ± 1.949` and `41.854 ± 3.108` (`20,000` toys) — whereas using the unreduced full Hessian produced signal `0 ± 3.8` and almost double the total errors. Where the full Hessian is singular (signal only in a zero-event bin with no systematic of its own), holding `r = 0` gave `0.447 ± 0.103` and `43.22 ± 3.48` vs Combine's `0.447 ± 0.102` and `43.22 ± 3.46`. `rErr` was within `5e-4` of Combine in `20` of `23` runs (including three at `r = 0`; the other three were Combine's two `--forceRecreateNLL` runs at `6e-3`/`7e-3` and a flat-valley card).
- **Impacts:** At tight Combine tolerance, intervals and $\Delta r$ agreed within `1%` (`hep-combine` uses exact $\Delta\mathrm{NLL} = 0.5$ crossings; Combine's robust fit stops at `~0.494`).
- **Z-scores:** Identical saturated $\chi^2$ and per-bin z-scores within toy-based reference precision.

### 2.3 Historical Measurements: Card Rules, Ranges, CLI Edge Cases, Defines, Robust Fits & Toys (`combine-fit v0.3.2`, External Probe Suites)

- **Card rules (`combineCards.py -S`, `param`, `rateParam`, `extArg`):**
  - Cards produced by `combineCards.py -S` match Combine identically.
  - Four `param`/`rateParam` probe cards match B-only yields to 5 digits (`26.0771` & `190.9677`; `27.9176` & `120.6039` at $4\sigma$ bound; `39.000` & `156.000` vs `38.9997` & `155.9989`; `27.687` & `150.000` vs `27.6868` & `149.9999`), and a formula using a `param` variable matches significance `2.31591`.
  - Shared-name precedence matches B-only fits across `param`+formula (`20.893`, parameter `2.04454`), number+formula (`25` & `25`), `extArg`+`rateParam` (`60`), and `extArg [const]` (`20.314`, `lnN` `0.785893`, `r = 8`).
  - `param` on `r`: `0.819898` with matching interval and `rErr = 0.420986`; `2.73167` ending at upper bound. Unused parameter leaves `2 -1.11126/+1.23939`, `rErr = 1.16604`.
- **Parameter & global-observable ranges:**
  - Every range generated by `text2workspace.py` across seven test cards, `gmN` counts `0..40`, and Poisson MC-stat counts `1..10` matches Combine to the digit.
  - Boundary-hitting nuisances agree within Combine precision (`1e-5` significance, `0.5%` limit): significance `15.2075` (`lnN` at `7` vs `14.90` free), `10.2246` (`autoMCStats` bin at `7` vs `9.92`), `10.7743` (`gmN` at upper bound vs `10.76`), `10.2017` (Poisson MC-stat at upper bound vs `9.94`); limits `3.4311` obs / `2.9062` exp (`lnN` at `7` vs `2.52`/`3.24`) and `0.8543` / `1.8984` (`shape` at `4` vs `1.04`/`2.38`).
  - Capped `gmN` global observable matches all five expected limits (`2.5801, 2.9741, 3.6094, 4.5877, 5.8104` vs median `2.34` uncapped).
  - `--setParameterRanges`: `rateParam` significance `4.26616`; `lnN` in `[0.5, 1]` on 30 events on 5+8 gives Asimov significance `1.09981` (`1.09986`), `5.58788` frozen, `4.68406` fitted, `FitDiagnostics` `nll_min` `-10.1488`/`-17.6527`; `param` left outside gives `4.63735` (`4.63734`) and `4.08042 -1.13932/+1.34085` (`4.08 -1.1389/+1.34127`); `rateParam`/`gmN`/`lnU` left outside are refused cleanly (where Combine silently shifts to `2.36383`/`2.12522`/`3.43795`), and agree once set in range (`3.91337`, `2.69681` vs `2.69682`, `3.43795`).
  - Single-value range (`bk=0.5,0.5` with value set there): significance `5.10266` (`5.10267`), limit `6.4960` (`6.5021`); `SF=2,2` on `rateParam` at `1`: significance `3.11713`, saturated GoF `6.49982`, `MultiDimFit` `+2.800 -1.030/+1.163`, Asimov significance `0` (`1.19215` set & frozen); `gmN`/`lnU`/`extArg` `2.85822`, `4.27506`, `2.85822`; and `FitDiagnostics` with only `SF=2,2` beside `r` succeeds (`2.8 -1.02982/+1.1631` matching Combine frozen `2.8 -1.02967/+1.16321`) where Combine `10.3.1` segfaults.
  - Multi-line nuisance range precedence (`shapeN` then `shape` → `[-7, 7]` limits `0.7500`/`1.6484` Combine vs `0.7489`/`1.6501` `hep-combine`; reversed → `[-4, 4]` limits `0.6518`/`1.4453` vs `0.6510`/`1.4449`).
- **Range of `r`:**
  - 30 events on 5+8: `--rMax 2 --setParameterRanges r=0,10` (either order) and `r=0,3:r=0,10` match `4.40015 -1.22802/+1.39707` (`4.4 -1.22798/+1.397`); `r=0,10:r=0,3` caps at `3`.
  - `--expectSignal 6`: significance `4.73434` (unclamped) and `4.21661` with `--rMax 5`.
  - 4-point grid on `[1, 5]`: `deltaNLL` within `2e-5` (`0.285038, 1.55477, 3.42513, 5.64934`; `9e-5` on Asimov at `r = 1`).
  - Starting `r` outside range (`--rMax 20 --setParameterRanges r=0,8`): refused (Combine gets `r = 4` / GoF `6.37812`); with `--setParameters r=1`, both agree (`4.399 -1.227/+1.398` vs `4.400 -1.228/+1.397`, GoF `1.32139` vs `1.32136`, Asimov `+1.000 -0.832/+0.930`, grid on `[2, 6]` from `r = 3` within `4e-5`). `--rMin 20 --rMax 30` 5-point grid matches `deltaNLL` to `1e-5` (`1.99313, 5.97668, 9.94309, 13.8807, 17.7816`).
- **Command-line Boost parity:** Verified across **196 invalid Boost option values** (identical error wording), short/long option edge cases (`-m125`, `-t-1`, `-MSignificance`, `-v0`, `-n=x`, `-m=125`, `-vv`, `-n -m`, `-n --rMax`, `-P` before/after method detection, trailing `=`, empty strings, `inf`/`nan`/`-NaN(abc)`/`-INFINITY`, single-precision midpoint rounding, `--points -0`), **24 minimizer/fallback names** (13 invalid), **26 `--X-rtd` values**, and Linux Boost `1.83` subnormal/hex float rules (`-m 1e-40` → `9.99995e-41`, `-m 1e-46` → `0`, `-m 0x1p3` rejected).
- **45 runtime defines (`--X-rtd`, 528 runs):** All 43 compute-only defines + `MINIMIZER_analytic` tested at `0` and `1` in `Significance` and `FitDiagnostics` across three card families: Combine agrees to `2e-4` except `ADDNLL_ROOREALSUM_BASICINT=0` and `ADDNLL_ROOREALSUM_KEEPZEROS=0` (which stop `hep-combine` cleanly). `MINIMIZER_MaxCalls` behavior (`5`/`50`/`100`/`>=200`), `FITTER_NEW_CROSSING_ALGO`, `FITTER_DYN_STEP`, and repeated define precedence (`OPTIMIZE_BOUNDS=0` then `=1`) all verified.
- **`--robustFit 1` (9 cards):** Every endpoint within `1e-3` of Combine (`4.40014 -1.22111/+1.38856` vs `4.4 -1.22155/+1.38871`; `+0.893558` vs `+0.893639`; `+0.409004` vs `+0.40886`; 4-channel `1.47988 -1.37111/+1.4368` vs `1.47948 -1.37135/+1.43713`; `autoMCStats` `0.93704`/`2.92259` vs `0.93736`/`2.92272`; `--rMax 5`, `--rMax 3`, Asimov `r = 1`, frozen nuisance, `MultiDimFit singles`, and `r`-only range-distance fallback on all 6 `r`-only cards plus `MINIMIZER_no_analytic` recovery `1.9079 -0.77168/+0.853217` vs `1.90927 -0.77252/+0.851876`).
- **`--X-rtd MINIMIZER_no_analytic` (7 cards at `tol = 1e-5`):** Intervals match within `2e-4` and `rErr` within `5e-5` across counting, 4-channel, `autoMCStats` (+ nuisances and alone), no-nuisance, `gmN`, `r = 0`, `--rMax 3`, Poisson+Gaussian MC-stats, Asimov `r = 1`, frozen nuisance, frozen `rateParam`, `shapeU`, and `--skipSBFit`. Parameter errors scale by `0.9944–0.9946` and covariances by `0.989` ($\sqrt{2 \times 0.494473}$ and $2 \times 0.494473$), with post-fit shape errors scaling `0.9937–0.9944` vs Combine's `0.9942–0.9953`. `--robustHesse 1` agrees (`1.30743` vs `1.30737`/`1.30526`/`1.30521`; 4-channel `1.43392` vs `1.43113`/`1.43046`/`1.43103`).
- **Datasets & frequentist Asimov:** `--expectSignal 30` (`12.524` clamped to `20`, `16.9627` with `--rMax 40`), `--setParameters r=2` (`1.88739`), `-t -1 --toysFrequentist --expectSignal 1` (`1.00873` vs `1.05813` pre-fit, `1.00397` with `--bypassFrequentistFit`, limit `2.2611` / median `2.2578`, `MultiDimFit` `+1.000 -0.992/+1.173`, grid `deltaNLL` within `4e-6` at Combine `tol = 0.001`).
- **Goodness-of-Fit toys:** Out of `400` toys on 1 bin with free `r`, `206` have $t > 0$ vs Combine's `205` (`187–220` across 4 seeds), and `74` vs `68` with `--expectSignal 1`. Two-sample KS tests across counting, `shape`, and `autoMCStats` cards yield $p \in [0.09, 1.0]$ across 9 comparisons. Frozen nuisance away from observable gives `0` (Combine `1.1e-5`, mean over 500 toys `0.586` vs `0.590 ± 0.065`, KS $p = 0.98$); ranged nuisance gives `0.280677` in both (KS $p = 0.93$).
- **`FitDiagnostics` with set/frozen parameters & `--robustHesse 1`:** `nll_min` and `nll_nll0` match to 6 digits (`-0.126262, -0.61721, -0.490948`); `autoMCStats`-only B-only `nll_min = -0.586855` matches (and with `MINIMIZER_no_analytic` bin parameters agree within `5e-4`); 20,000-toy shape error with nuisance set to `3` gives `17.576 ± 9.559` vs `±9.545`; `--robustHesse 1` `rErr` gives `1.30743` vs `1.30737`, `0.7612` vs `0.7604` (`r = 0`), and `0.9969` vs `0.9978` (`autoMCStats`).
- **`autoMCStats` edge cases:** Threshold `-1` reproduces no-`autoMCStats` (`21.1489`; `11.0718` vs `11.0717` at threshold `0`), counting card (`1.88739`), mixed histogram+`FAKE` card (`2.19122`, both stop if `autoMCStats` covers `FAKE`).
- **Limits with $\hat{r}$ beyond range, range widening, search ceilings & float CLs:**
  - 150 events on 5+20 ($\hat{r} = 26$): Combine `34.366` (default) / `30.467` (`--rMax 40`) vs `hep-combine` `34.406` / `30.494`.
  - Expected-search widening on 30/60/100 events across `--rMax 1..6` and `--noFitAsimov` agrees within Combine tolerance (post-search `rMax` `9.49884` to 6 digits, and within `0.4%` on the second trace; zero-tolerance Combine matches exact crossings `6.8080` and `1.3134, 1.7578, 2.4732, 3.5432, 4.9347` to every printed digit).
  - Extreme tight `--rMax` (`0.5` down to `0.0001`) on 30, 100, and 6 events reproduces Combine's boundary limits and flags every case where Combine hits its `32 * (r_hat + 3 * r_err)` search ceiling.
  - High/low & single-precision CLs: `--cl 0.999999` (`13.2441` vs `13.2383`), `0.6` (`4.7401` vs `4.7370`), `0.5` (`4.4296` vs `4.4008`), `0.3` on 6 events (`0.1903` vs `0.1900`), float `--cl 0.9999999` (`14.3440` vs `14.3295`; `f64` would give `14.4188`), and `0.99999994` / `0.99999997` (`14.6662` vs `14.6811`).
- **Toy draws with `autoMCStats`:** On an extreme `lnN = 4.0/0.5` card with MC error exceeding bin content, pre-fit signal error is `0.193–0.196` (6 × 20k runs) vs Combine `0.195–0.198` (4 × 20k runs), and heavy-tailed post-fit total error is `6.7–10.6` vs Combine `6.0–9.9` (8 runs). Where a bin's `autoMCStats` parameter pulls past `7` (400 events on `105 ± 20`: `8.562` in both B-only fits), total error is `12.03–12.15` vs `12.04` (B-only), `20.02–20.22` vs `20.09` (pre-fit), and `13.55–13.69` vs `13.62` (S+B).

### 2.4 Rust vs Python Reference Parity and Multi-Minima Behavior

- **Rust vs pure-Python reference (`python/`, `hep-combine-ref`):** Verified in CI to **`<= 1e-12`** on the core reference card (`tests/hep_combine.rs`, `tests/stats.rs`). The package has been renamed to `hep-combine-ref` (module `hep_combine_ref`, no shadowing `hep-combine` console script) and is frozen at the `v0.2` specification: it does not skip card title banners, parses post-`rate` lines and parameters under the earlier rules, draws flat nuisances as Gaussian, uses the full Hessian on bounds, holds `autoMCStats` bin parameters fixed across toy draws, and omits Combine's per-method bounds.
- **Cards with multiple minima:** When `hep-combine fit --starts N` finds more than one minimum (commonly caused by same-sided `lnN` factors, flagged by `hep-combine lint`), Combine's Minuit follows whichever minimum its single start reaches. `hep-combine` fits every point of a limit or impact scan from both the nearest prior solution and the global best fit and keeps the deeper minimum, producing an order-independent profile likelihood. On multi-modal cards, the two tools can therefore differ by tens of percent unless started in the same basin — when initialized in the same minimum, they agree to **4–5 significant digits**.

---

## 3. Benchmarks & Performance

### 3.1 Repo-Reproducible Benchmarks (`cargo run --release --example bench_scale`)

Measured on this release (`hep-combine 2.1.0`) with `cargo run --release --example bench_scale` on the tracked synthetic card [`examples/scale_500bin/card.txt`](../examples/scale_500bin/card.txt) (10 channels, 500 bins, 3,000 cells, 45 explicit parameters + 500 Barlow–Beeston-lite bins; Apple Silicon, 10-thread `rayon` pool):

| Benchmark | Measured Time | Notes |
|---|---|---|
| Global ML `fit` | **15.0 ms** (**10.8 ms** warm) | `r = 0.609339 ± 0.273435`, `NLL = -190360.639134`, `EDM = 1.84e-24` |
| Kernel `Model::nll()` vs `Model::nll_and_grad()` | **24.5 µs** vs **69.2 µs** | **2.82×** value-only speedup (`LnnGroups` compression) |
| 8-pt fixed-`r` profile scan (`fit::minimize` + exact HVP `Metric` + Hessian-preconditioned active-set L-BFGS-B) | **15.8 ms** (**1.98 ms/pt**) | `27.1` mean evals/pt; metric build **1.2–1.6 ms** |
| `AsymptoticLimits` (obs + 5 expected quantiles) | **125 ms** | `obs = 1.088451`, `exp0 = 0.514590` (`1.6e-6`–`3.0e-5` rel vs Combine `v10.3.1`) |
| Full `Impacts` (44 nuisances, `rayon`-parallel with shared `Metric`) | **133 ms** | Exact ΔNLL = 0.5 profile intervals |
| 50-pt 1D `MultiDimFit` grid (`r in [0, 2]`) | **41.4 ms** (**0.83 ms/pt**) | `50/50` converged |
| 500-toy `HybridNew` single point (`r = 1.0`, seed `123456`) | **2.61 s** | `CLs = 0.11585 ± 0.01557` |

#### Fits of toys on a GPU

`cargo run --release --features gpu --example bench_gpu` times whole ensembles on the CPU and on a GPU, and compares every test statistic. $\mathrm{CL}_s$ and all p-values were bit-identical in every ensemble on both GPUs.

| Ensemble of 10,000 toys of `scale_500bin` (500 bins, 545 parameters) | Apple M5 (Metal 4), 32 bits | NVIDIA Tesla T4 (CUDA), 32 bits |
|---|---|---|
| HybridNew (LHC, r = 1) | **29×** to **32×** | **70×** |
| FeldmanCousins (5 points) | **28×** | **55×** |
| GoodnessOfFit (saturated) | **85×** to **89×** | **172×** |
| Largest Δq | ≤ `1.2e-8` | ≤ `1.2e-8` |

These are the speedups over the usual fits on all cores of the CPU next to the GPU: the 10 cores of the M5, and an Intel Xeon (AVX-512) for the T4. So they compare the two sides of one machine, not the two GPUs. The range on the M5 is that of three runs. The kernels alone, without the drawing of the toys and the checks, are 33× to 45× as fast on the T4 as the same algorithm on all cores of its Xeon (`--backend reference`).

The Apple M5 in detail, with 10 CPU cores (all used by the CPU columns) and 10 GPU cores, in wall-clock times. *Reference* is the algorithm of the GPU on the CPU (`--backend reference`): what it gains over the usual fits comes from the algorithm (one shared metric and flattened model for all toys), not from the GPU. *From the GPU* is the fraction of toys whose fits by the device were certified, directly or after a few double-precision steps; the CPU fitted the others.

| Card | Ensemble | Toys | CPU | GPU (Metal) | Speedup | Reference | From the GPU | Largest Δq |
|---|---|---|---|---|---|---|---|---|
| `scale_500bin` | HybridNew (LHC, r = 1) | 500 | 1.32 s | 236 ms | **5.6×** | 161 ms (8.2×) | 100.00% | `5.8e-09` |
| `scale_500bin` | HybridNew (LHC, r = 1) | 2,500 | 6.33 s | 380 ms | **16.7×** | 519 ms (12.2×) | 99.92% | `1.1e-08` |
| `scale_500bin` | HybridNew (LHC, r = 1) | 10,000 | 25.80 s | 822 ms | **31.4×** | 1.87 s (13.8×) | 99.91% | `1.1e-08` |
| `scale_500bin` | FeldmanCousins (5 points) | 500 | 1.41 s | 340 ms | **4.1×** | 226 ms (6.2×) | 100.00% | `3.8e-09` |
| `scale_500bin` | FeldmanCousins (5 points) | 2,500 | 6.67 s | 429 ms | **15.5×** | 607 ms (11.0×) | 100.00% | `1.1e-08` |
| `scale_500bin` | FeldmanCousins (5 points) | 10,000 | 26.33 s | 932 ms | **28.2×** | 2.08 s (12.6×) | 99.96% | `1.1e-08` |
| `scale_500bin` | GoodnessOfFit (saturated) | 500 | 2.32 s | 140 ms | **16.5×** | 87 ms (26.7×) | 100.00% | `4.6e-09` |
| `scale_500bin` | GoodnessOfFit (saturated) | 2,500 | 11.34 s | 231 ms | **49.0×** | 337 ms (33.7×) | 99.88% | `7.3e-09` |
| `scale_500bin` | GoodnessOfFit (saturated) | 10,000 | 46.67 s | 523 ms | **89.3×** | 1.22 s (38.1×) | 99.93% | `8.6e-09` |
| `quick_demo` | HybridNew (LHC, r = 1) | 500 | 6 ms | 6 ms | **1.1×** | 5 ms (1.2×) | 100.00% | `1.5e-10` |
| `quick_demo` | HybridNew (LHC, r = 1) | 2,500 | 24 ms | 10 ms | **2.4×** | 18 ms (1.3×) | 100.00% | `1.5e-10` |
| `quick_demo` | HybridNew (LHC, r = 1) | 10,000 | 86 ms | 22 ms | **4.0×** | 58 ms (1.5×) | 99.97% | `2.7e-10` |
| `quick_demo` | FeldmanCousins (5 points) | 500 | 6 ms | 7 ms | **0.9×** | 6 ms (1.1×) | 100.00% | `2.1e-10` |
| `quick_demo` | FeldmanCousins (5 points) | 2,500 | 26 ms | 11 ms | **2.3×** | 19 ms (1.4×) | 100.00% | `2.6e-10` |
| `quick_demo` | FeldmanCousins (5 points) | 10,000 | 100 ms | 28 ms | **3.6×** | 69 ms (1.5×) | 100.00% | `3.2e-10` |
| `quick_demo` | GoodnessOfFit (saturated) | 500 | 35 ms | 5 ms | **7.6×** | 4 ms (8.0×) | 100.00% | `1.1e-10` |
| `quick_demo` | GoodnessOfFit (saturated) | 2,500 | 168 ms | 8 ms | **21.0×** | 14 ms (12.3×) | 100.00% | `2.0e-10` |
| `quick_demo` | GoodnessOfFit (saturated) | 10,000 | 692 ms | 22 ms | **32.1×** | 48 ms (14.5×) | 100.00% | `2.0e-10` |

A GPU needs many toys: below about 1,000 toys of the large card, the reference is faster, and a small ensemble of a small card gains nothing. The first use in a process, which has the kernels compiled, takes up to 0.2 s longer on this Mac. That is not in the table.

### 3.2 Scaling, Parallelism & Historical Timings

- **Matrix-free Krylov HVP & high-dimensional models:** `krylov-fit` and `global-impacts --krylov` evaluate exact dual-number Hessian-vector products (`nll_grad_hvp`, which also powers the cached Hessian `Metric` used across profile scans and `impacts`) in $O(\text{nnz})$ memory and time with zero $N \times N$ allocation (tested on synthetic 1,200-bin / 600-nuisance cards). `krylov-fit` computes POI errors only (no dense covariance matrix for yields/pulls/shapes); on routine `< 200`-nuisance cards, dense `fit` is comparable or faster.
- **Multi-core parallelism & reproducibility:** `impacts`, `scan`, `contour`, `gof`, `hybrid-limits`, `feldman-cousins`, `bayesian`, `ccc`, `envelope-scan`, and `bias-study` parallelize automatically via `rayon` with SplitMix64 per-toy seeds. Results are **bit-reproducible per platform** (independent of `rayon` thread count; minor ULP differences across OS/architecture `libm` implementations can shift MCMC trajectories).
- **Historical measurement (`combine-fit v0.3.2`, external private card):** A real 456-bin, 21-process, 45-`lnN` analysis datacard fit in under 1 second end-to-end with zero ROOT startup overhead (card not shipped in this repository).

---

## 4. Security and Trust Boundaries

- **Binary ROOT files (`hep-root 0.8.0`):** `hep-combine` enforces `#![forbid(unsafe_code)]` across the entire core crate (the optional `gpu` feature adds the crate `hep-combine-gpu`, whose two driver modules, `metal/ffi.rs` and `cuda/ffi.rs`, need `unsafe`), depends on `hep-root 0.8.0` (with `ruzstd 0.9.1`, clearing `RUSTSEC-2026-0344`) for hardened hostile-input parsing, and validates ROOT file headers, directory/key byte counts (`fNbytesInfo`, `fNbytesKeys`, key `fNbytes`/`fObjlen`), and decoded `RooWorkspace` collection sizes before opening or allocating (**`256 MiB` header cap**). Untrusted or externally crafted `.root` files should still be validated or processed in an isolated, memory-bounded environment.
- **Binary `RooWorkspace` read-only scope:** The text-datacard path carries the broadest live-Combine parity guarantee. `hep-combine` reads binary `.root` `RooWorkspace` files directly (read-only; it does not write binary `.root` `RooWorkspace` files) for the verified class subset — including 1D `FastVerticalInterpHistPdf2` (including unequal-bin `text2workspace.py` workspaces with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf`, `RooMultiVarGaussian`, `CMSHistFunc` horizontal morphing, nested `RooMultiPdf`, and `RooHistPdf` `intOrder >= 2` (live-verified against Combine `v10.3.1`), while remaining experimental for untested or custom C++ classes.
- **Interchange formats (`HS3 v0.2`, `pyhf v1.0.0`, Simplified Likelihoods):**
  - `hs3 --to-hs3` emits HS3 `v0.2` JSON (`histfactory_dist` with auxiliary observables) validated bidirectionally against live `ROOT 6.34` `RooJSONFactoryWSTool::importJSON` / `exportJSON` in `tests/wave3a_arch_schema.rs`, plus Combine-specific extension keys where CMS Combine semantics extend core HistFactory.
  - `hs3 --to-pyhf` targets the `pyhf v1.0.0` JSON schema (validated structurally and via own-export/own-import round-trip in CI; default CI does not run against a live `pyhf` Python installation). It explicitly **refuses** constructs that `pyhf v1.0.0` cannot represent faithfully — nonlinear/general `rateParam` formulas, `gmN`, Combine per-process `autoMCStats`, masked channels, and bifurcated Gaussian `param` constraints — and prints explicit warnings to `stderr` for approximate mappings (asymmetric `lnN` → `normsys`, Gaussian `autoMCStats` → `staterror`).
  - `simplified` reads and writes `hep-combine`'s `"cms-simplified-likelihood"` JSON layout (`overall_total_M1`, `overall_total_covar`, `overall_total_M3`) implementing `SLv1`/`SLv2` per `CMS-NOTE-2017-001` / `arXiv:1809.05548` (its own schema, not native HEPData or `Spey` file identity).

---

[Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Examples](EXAMPLES.md) · [Statistical Methods](STATISTICAL_METHODS.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md)
