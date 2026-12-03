# CombineHarvester & `combineTool.py` Ecosystem Audit

**Auditor:** 3C (CombineHarvester / `combineTool.py` Ecosystem)
**Target Versions Audited:**
- **CMS Combine `v11.1.0`** (Sept 2026, `HiggsAnalysis/CombinedLimit`) and the **`v11.1.0` → `main` delta**
- **CombineHarvester `v4.0.0`** (commit `54fbb7a`, targeting `CMSSW_16_0_0`, `CombineHarvester/CombineTools`)
- **Comparison Baseline:** `combine-fit` `v0.3.2` (strictly read-only study phase)

---

## Executive Summary

CMS Combine (`combine`) is historically a single-invocation, single-process, single-card C++/RooFit executable whose outputs are raw ROOT `TTree`s (`higgsCombine*.root`) and `RooFitResult` / integer-indexed histogram dumps (`fitDiagnostics*.root`). Because real CMS analyses routinely span dozens of channels, tens of mass points, hundreds to thousands of nuisance parameters, and multi-stage batch/Grid toy grids, physicists built an entire second software ecosystem—**CombineHarvester** (`CombineHarvester/CombineTools`)—to paper over Combine's missing orchestration, datacard-authoring, validation, shape-extraction, and plotting layers.

Three structural facts define the **current (`v11.1.0` + `CombineHarvester v4.0.0`)** ecosystem:

1. **The `v10.0.0` Split Left an Incomplete, Buggy Seam:** In Combine `v10.0.0` (June 2024, PRs `#902` and `#970`), `combineTool.py`, its 14 sub-methods (`python/tool_base/*.py`), and the 6 official plotting scripts (`plotImpacts.py`, `plotLimits.py`, `plot1DScan.py`, `plotGof.py`, `plotLimitGrid.py`, `plotBSMxsBRLimit.py` + `python/util/plotting.py`) were migrated **out of** `CombineHarvester/CombineTools` **into** `HiggsAnalysis/CombinedLimit`. However, the migration was incomplete:
   - Combine `v11.1.0` rewrote path strings from `CombineHarvester/CombineTools` to `HiggsAnalysis.CombinedLimit` (with a literal `.` instead of `/`) and never copied the CRAB/batch support files (`do_nothing_cfg.py`, `FrameworkJobReport.xml`, `copyRemoteWorkspace.sh`, `input/job_prefixes/job_prefix_*.txt`), breaking `--job-mode crab3` and named `--prefix-file` out of the box (`CombineToolBase.py:245,380`, `crab.py:13-17`).
   - CombineHarvester `v4.0.0` deleted `combineTool.py` and the plotting scripts from `CombineTools/scripts/`, yet left behind a **stale, diverged copy** of `CombineTools/python/combine/*.py` and `CombineTools/python/plotting.py`.
   - Core pre-approval and post-fit tools **still live exclusively in CombineHarvester**: `ValidateDatacards.py` (`ValidationTools.cc`), `PostFitShapesFromWorkspace` / `PostFit2DShapesFromWorkspace`, the C++/`cppyy` programmatic datacard framework (`CombineHarvester`, `AutoRebin`, `BinByBinFactory`, `CardWriter`, `CopyTools`), and `maketable.py`.
2. **Non-Existent Tool Names Clarified:** Neither `SplitWorkspace` nor `PrintWorkspaceNormalisation` exists anywhere in CombineHarvester `v4.0.0` or Combine `v11.1.0`/`main`. The actual workspace methods registered in `combineTool.py` (`Workspace.py`) are **`PrintWorkspace`** (calls `ws.Print()`) and **`ModifyDataSet`** (renames or imports a `RooAbsData` into a `RooWorkspace`).
3. **Band-Aids vs. Enduring Contracts:** Most `combineTool.py` commands (`T2W`, `EnhancedCombine`, 3-stage `Impacts`, `CollectLimits`, `CollectGoodnessOfFit`, batch submission) exist *purely* to compensate for Combine's slow startup, single-card CLI, lack of multi-threading/parallelism, and unergonomic `TTree` outputs. Conversely, five artifact contracts have become de facto CMS-wide standards worth tracking for interoperability: **`impacts.json`**, **`limits.json`**, **`gof.json`**, **`validation.json`**, and the **`PostFitShapesFromWorkspace` physical-binning ROOT layout** (which CMS frequently prefers over `FitDiagnostics --saveShapes`).

---

## 1. Ecosystem Architecture & Version Evolution (`v7`–`v10` → `v11.1.0`/`main` + `CombineHarvester v4.0.0`)

### 1.1 Ownership Map Today

| Component | Lives in Combine `v11.1.0`/`main` | Lives in CombineHarvester `v4.0.0` | Notes / Divergences |
|---|---|---|---|
| `combineTool.py` + 14 sub-methods | `scripts/combineTool.py`, `python/tool_base/*.py` (**canonical**) | `CombineTools/python/combine/*.py` (**orphaned, stale**) | CH copy still uses `six.moves`, legacy `--setPhysicsModelParameters` (`Impacts.py`), broken `CovMatrix.py` (`NameError: args`), lacks `--fromfile`/`--limitPoints`/`--algo` in `EnhancedCombine`. |
| Plotting scripts (`plotImpacts.py`, `plotLimits.py`, `plot1DScan.py`, `plotGof.py`, `plotLimitGrid.py`, `plotBSMxsBRLimit.py`) | `scripts/plot*.py`, `python/util/plotting.py` (**canonical**) | `CombineTools/python/plotting.py` (**orphaned**), `python/maketable.py` (**still required by `plotBSMxsBRLimit.py`!**) | `plotBSMxsBRLimit.py` in `v11.1.0` imports `CombineHarvester.CombineTools.maketable` at module top level (deferred in `main`). |
| Pull formulas (`calculate_pulls.py`) | `python/calculate_pulls.py` (**canonical**) | None | Imported by both `plotImpacts.py` and `test/diffNuisances.py`. |
| CRAB & batch helper assets | **Missing** (referenced via broken dot-paths) | `CombineTools/scripts/{do_nothing_cfg.py, FrameworkJobReport.xml, copyRemoteWorkspace.sh, custom_crab.py}`, `input/job_prefixes/job_prefix_{naf,ic}.txt` | Migration oversight in PR `#902`/`#970`. |
| Datacard validation (`ValidateDatacards.py`) | Docs only (`docs/part3/validation.md` points to CH) | `CombineTools/scripts/ValidateDatacards.py`, `src/ValidationTools.cc` (**canonical**) | 11 JSON-emitting checks run via `cppyy` `ch.ValidateCards`. |
| Pre/post-fit physical shapes | `FitDiagnostics --saveShapes` (index-binned) | `CombineTools/bin/PostFitShapesFromWorkspace.cpp`, `PostFit2DShapesFromWorkspace.cpp` (**canonical**) | Compiled C++ binaries linking `libCombineHarvesterCombineTools` + `libHiggsAnalysisCombinedLimit`. |
| Programmatic datacard API | `scripts/{combineCards.py, text2workspace.py, pruneUncerts.py, commentUncerts.py}` | `CombineTools/interface/CombineHarvester.h`, `src/*.cc`, `python/ch.py` (`cppyy`) (**canonical**) | `v4.0.0` migrated Python bindings from `boost::python` to `cppyy` (note: `bin/BuildFile.xml:36` still declares `<use name="boost_python"/>`). |
| Legacy C++ table/plot binaries | None | `CombineTools/bin/{ImpactsTable, YieldTable, PrintPulls, NuisanceSummary, SOBPlot, ...}.cpp` | Mostly Run-1/Run-2 $H\to\tau\tau$ artifacts with hardcoded paths/systematics. |

### 1.2 Exact `v11.1.0` → `main` Delta (`scripts/` and `python/tool_base/`)

A full diff between `combine_v11_1_0` and `combine_main` across `scripts/` and `python/tool_base/` shows **exactly three modified files**:

1. **`python/tool_base/utils.py` (line 69, 98):** Changed `if pdf != None and gobs != None:` and `elif pdf == None ...` to `if pdf and gobs:` / `elif not pdf ...` because PyROOT in `ROOT >= 6.40` raises `TypeError` when comparing null/non-null C++ pointers directly against `None` via `!=` / `==`.
2. **`scripts/plotGof.py`:**
   - Added a `DrawText()` helper to render text annotations cleanly.
   - Fixed an off-by-one underflow-edge bug (`plotGof.py:270` in `v11.1.0` checked `obs.GetX()[0] < toy_hist.GetBinLowEdge(0)`, which is the underflow bin's `-inf`/left edge, changed to `GetBinLowEdge(1)` in `main`).
   - Uncommented `args.x_title` and `args.y_title` axis labels (previously commented out in `v11.1.0`).
   - Added underflow/overflow/out-of-range diagnostic warnings to the AD/KS plotting branch and printed `at {obs:.3g}` next to the p-value.
   - *Unfixed legacy baggage remaining in `main`:* `--mass` still defaults to `"160.0"` (`plotGof.py:16`), `--pad-style` still calls raw `eval()`, and lines 95–130 still hardcode Run-2 MSSM $H\to\tau\tau$ category names (`htt_em_8_13TeV`, etc.).
3. **`scripts/plotBSMxsBRLimit.py`:** Moved `import CombineHarvester.CombineTools.maketable as maketable` from module top level into the conditional `if`/`else` execution branches so `plotBSMxsBRLimit.py --help` succeeds when CombineHarvester is not installed.

### 1.3 Why Older `v7`–`v10` History Explains Modern Quirks

- **Legacy CLI flags fossilized in `opts.py`:** Combine `v7`/`v8` renamed minimizer options from `--minimizerStrategy` / `--minimizerTolerance` / `--minimizerAlgo` / `--minimizerAlgoForMinos` to `--cminDefaultMinimizer*` and removed `--noMCbonly`. `python/tool_base/opts.py` (lines 3–12) was never updated, so **every single `--opts` preset** (`vanilla`, `prefitAsimovSToy`, `prefitAsimovBToy`, `robust`, `robustL`, `robustLNoScan`, `robustNew`, `MLHesse`) crashes Combine `v11.1.0` with `unrecognised option`.
- **Two parallel impact/pull ecosystems:** Early Run-1/2 workflows used `FitDiagnostics` (`MaxLikelihoodFit`) + `test/diffNuisances.py` + `PrintPulls.cpp` (`TFile f("impact.root")` hardcoded on line 67). CombineHarvester introduced profile-likelihood `Impacts` via `MultiDimFit --algo impact` + `impacts.json` + `plotImpacts.py`, which then adopted `calculate_pulls.py` from `diffNuisances.py`—inheriting its pull formulas and bugs verbatim.
- **Pre-`autoMCStats` bin-by-bin factories:** Before Combine `v7`/`v8` introduced Barlow-Beeston-lite `autoMCStats` (`CMSHistErrorPropagator`), analysts materialized thousands of explicit bin-by-bin `shape` nuisances using `ch::BinByBinFactory`. Today, `BinByBinFactory` survives mainly for legacy cards and specialty analyses, while `PostFitShapesFromWorkspace` had to be retrofitted (`ParseCombineWorkspace.cc:87`) to unwrap `CMSHistErrorPropagator`.

---

## 2. Why `CombineHarvester` Exists: The Complete UX Gap Map

Combine's native CLI (`combine`, `text2workspace.py`, `combineCards.py`) has six structural UX gaps that forced physicists to build wrapper layers:

1. **No multi-point / multi-card fan-out:** `combine` executes one datacard, one mass `-m`, one seed `-s`, one `--singlePoint`, and one `--firstPoint`/`--lastPoint` slice per process.
2. **No built-in parallelism or cluster orchestration:** Fitting 300 nuisance parameters sequentially in single-threaded Minuit2 takes hours; `combine` has no process pool or batch job generator.
3. **No structured summary outputs:** `combine` writes `TTree`s (`limit` tree with magic `quantileExpected` sentinel floats) or `RooFitResult` binaries—no JSON summaries, no merged grids, no built-in p-value aggregation.
4. **No publication-grade plotting:** `FitDiagnostics --plots` writes ugly raw `RooPlot` PNGs; `combine` has no native impact plots, Brazil-band limit plots, 1D/2D NLL scan plots, or GoF plots.
5. **No pre-fit datacard linting/validation:** `text2workspace.py` silently accepts pathological templates (same-direction up/down variations, empty background bins, zero-width shapes, unweighted $\sqrt{N}$ errors) that only blow up hours later inside Minuit2.
6. **No programmatic datacard/shape authoring or physical-binning post-fit extraction:** Writing multi-channel cards by string templating is error-prone, and `FitDiagnostics --saveShapes` strips physical bin edges (`CMS_th1x`), pads unequal channels, divides by bin width, and drops 2D histograms.

### 2.1 Complete Catalog of `combineTool.py` Sub-Methods (`v11.1.0`)

`scripts/combineTool.py:32-45` registers **14 sub-methods** dispatched via `-M <Method>` (any unrecognized `-M`, such as `-M AsymptoticLimits`, falls through to `EnhancedCombine` on line 53). All inherit from `CombineToolBase` (`python/tool_base/CombineToolBase.py`), which supplies job-execution modes (`--job-mode`, `--parallel`, `--merge`, `--dry-run`, `--task-name`, `--job-dir`, `--prefix-file`, `--pre-cmd`, `--sub-opts`, `--crab-area`, `--custom-crab`, `--crab-extra-files`, `--custom-crab-post`, `--memory`).

| Method (`-M`) | Source File (`tool_base/`) | `requires_root` | Combine UX Gap It Patches | Key CLI Flags & Behavior |
|---|---|---|---|---|
| **`EnhancedCombine`** *(default fallback)* | `EnhancedCombine.py` | `False` | Multi-card, multi-mass, multi-seed, grid-slice fan-out + batch submission | Range expansion via `utils.split_vals` (`a:b:step`, `a:b\|step`, `val:count`, comma-separated) for `-m`, `--singlePoint`, `-s`, `-d`, `--generate`; `--split-points N` splits `--points` into `--firstPoint`/`--lastPoint`; `--boundlist bounds.json` injects mass-dependent `--setParameterRanges`; `--fromfile pts.csv [--limitPoints K]` drives `MultiDimFit --algo fixed --fixedPointPOIs` (requires `pandas`); `--there` wraps commands in `pushd`/`popd`; `--opts` injects broken legacy presets from `opts.py`. |
| **`T2W`** | `T2W.py` | `False` | Batch running `combineCards.py` + `text2workspace.py` across directories | `-i <dirs/cards>` (`nargs="+"`), `-m <mass>`, `-o <out.root>`, `--cc [name]` (runs `combineCards.py ... &> combined.txt.cmb` before `text2workspace.py`), `--channel-masks` (`--PO verbose` + channel mask options). Uses `pushd`/`popd`. |
| **`PrintWorkspace`** | `Workspace.py:11-26` | `True` | No CLI command to inspect a `RooWorkspace` | Positional `FILE:WORKSPACE`; loads `ws` and calls `ws.Print()`. *(Note: `PrintWorkspaceNormalisation` and `SplitWorkspace` do NOT exist.)* |
| **`ModifyDataSet`** | `Workspace.py:29-65` | `True` | Injecting/renaming a `RooAbsData` (e.g., toy/Asimov) inside an existing workspace | Positional `input` (`FILE:WS[:DATA]`), `output` (`FILE:WS[:DATA]`), optional `-d/--data` (`FILE:WS:DATA` or `FILE:DATA`). Renames or imports dataset and writes out new workspace file. |
| **`Impacts`** | `Impacts.py` | `True` | Orchestrating 3-stage profile-likelihood NP impacts (or single-fit Hesse/robustHesse approximation) into JSON | `-d <ws.root>`, `-m <mass>`, `--doInitialFit`, `--splitInitial`, `--doFits`, `-o/--output <impacts.json>`, `--approx {hesse,robust}`, `--named`, `--exclude` (supports `rgx{...}`), `--redefineSignalPOIs`, `--allPars` (always on now), `--setParameters`, `--autoBoundsPOIs`, `--autoMaxPOIs`, `--autoRange`. |
| **`ImpactsFromScans`** | `ImpactsFromScans.py` | `True` | Extracting multi-POI impacts & approximate correlation matrix from pre-computed `MultiDimFit --algo grid` scans (`--doFits` / `--input-json`) | Specialized Run-2 Higgs combination tool (`HIG-17-031`/STXS era). Reconstructs $\Delta\hat{\mu}_i$ and asymmetric correlations $c_{ij}$ from 1D profile scans; contains hardcoded Run-2 fudge factors (`0.89`, `1.2`, lines 135–137). |
| **`CollectLimits`** | `Output.py:81-214` | `True` | Merging per-mass `higgsCombine*.AsymptoticLimits/HybridNew*.root` files into one JSON | Positional `input` (`nargs="+"`), `-o/--output limits.json`, `--use-dirs` (groups by parent directory into `limits_<dir>.json`), `--toys` (collects toy-by-toy limit distributions). |
| **`CollectGoodnessOfFit`** | `Output.py:217-332` | `True` | Computing empirical GoF p-values from data + toy `GoodnessOfFit` ROOT files into JSON | `--input` (flag, NOT positional!), `-o/--output gof.json`, `--use-dirs`. Pairs observed (`iToy <= 0`) and toy (`iToy > 0`) entries by mass, filters `limit < -0.5`, computes $p = N(\text{toy} \ge \text{obs})/N$. |
| **`CovMatrix`** | `CovMatrix.py` | `True` | Converting a `RooFitResult` covariance/correlation sub-matrix for chosen POIs into labeled `TH2D`s | `-i/--input` (dead unused arg), `-o/--output file.root:prefix`, `--POIs` (`nargs="+"`), `--compare file.root:fit_s`. Singles-based covariance reconstruction was deleted in `v11`; only `--compare` does anything. |
| **`PrintFit`** | `Output.py:13-78` | `True` | Pretty-printing `RooFitResult` or `MultiDimFit` singles/grid results to console/JSON/LaTeX | Positional `input` (`nargs="+"`), `--algo {singles,grid,fitresult}`, `--POIs`, `--json`, `--latex`, `--precision`. Uses `rounding.py` (PDG/CMS significant-digit rounding). |
| **`AsymptoticGrid`** | `LimitGrids.py:18-181` | `True` | Running & collecting 2D POI `AsymptoticLimits` grids (e.g., MSSM $(m_A, \tan\beta)$) | Positional `config` JSON; freezes 2 POIs per point (`--setParameters P1=x,P2=y --freezeParameters P1,P2`), collects into `asymptotic_grid.root` containing 6 `TGraph2D`s (`exp-2..exp+2, obs`). |
| **`HybridNewGrid`** | `LimitGrids.py:184-777` | `True` | Adaptive distributed toy-grid generation, zip archiving, convergence monitoring, and contour extraction for `HybridNew` | Positional `config` JSON; `--cycles N`, `--output`, `--from-asymptotic limits.json`, `--contours`, `--CL`, `--plot`, `--read-limits`, `--verbose`. Manages `zipfile` + `statusfile` JSON and `RooStats::HypoTestResult::Append()`. |
| **`FastScan`** | `FastScan.py` | `True` | Debugging NLL shape/discontinuities without minimization | `-w/--workspace FILE:WS`, `-d/--data`, `-f/--fitresult`, `-o/--output`, `--points`, `--match`, `--no-match`. Freezes all other parameters and scans 1D NLL, $d\text{NLL}/d\theta$, $d^2\text{NLL}/d\theta^2$ via `CombineUtils::combineCreateNLL`. *(Copy-paste description says "Calculate nuisance parameter impacts".)* |
| **`TaylorExpand`** | `TaylorExpand.py` | `True` | Exporting multi-POI profile-likelihood surrogate as a multivariate Taylor polynomial (for reinterpretation/EFT) | `--config`, `--order`, `--do-fits`, `--collect`, `--workspace`, `--poi-list`, `--save`, `--load`, `--multiple`, `--test-mode`. Uses finite-difference stencils / Chebyshev nodes with pickle caching. *(Broken under Python 3 in 3 places; copy-paste description says "Calculate nuisance parameter impacts".)* |

### 2.2 Plotting, Validation, Shape Extraction, and Auxiliary Scripts

| Tool | Location | Purpose & Combine Gap Patched |
|---|---|---|
| **`plotImpacts.py`** | `combine/scripts/plotImpacts.py` | Renders multi-page CMS-style pull + signed impact bar charts (and optional `--summary` page) from `impacts.json`. Supports `--POI`, `--per-page`, `--max-pages`, `--translate`, `--blind`, `--units`, `--pullDef`, `--checkboxes`, `--color-groups`, `--height`, `--left-margin`, `--label-size`, `--cms-label`, `--show-bestfit`. |
| **`plotLimits.py`** | `combine/scripts/plotLimits.py` | Renders 1D Brazil-band ($\pm 1\sigma, \pm 2\sigma$, median expected, observed) plots from `CollectLimits` JSONs (`--show exp,obs`, `--y-title`, `--x-title`, `--auto-style`, `--ratio-to`, `--logy`, `--pad-style`). |
| **`plot1DScan.py`** | `combine/scripts/plot1DScan.py` | Plots $2\Delta\text{NLL}$ vs. POI from `MultiDimFit --algo grid` ROOT files, fits cubic spline (`TSpline3`), extracts $1\sigma$ ($2\Delta\text{NLL}=1$) and $2\sigma$ ($3.841$) crossings, supports `--others` overlays and `--breakdown` (quadrature uncertainty splitting by freezing NP groups). |
| **`plotGof.py`** | `combine/scripts/plotGof.py` | Plots GoF test-statistic histogram from `CollectGoodnessOfFit` JSON + observed arrow + p-value (`--statistic {saturated,KS,AD}`, `--mass`, `--bins`, `--range`, `--percentile`, `--title-left/right`, `--cms-sub`). |
| **`plotLimitGrid.py`** | `combine/scripts/plotLimitGrid.py` | Draws 2D exclusion contours ($\text{CL}_s = 1 - \text{CL}$) from `AsymptoticGrid` or `HybridNewGrid` ROOT `TGraph2D`s with optional filled bands and Z-axis heatmap (`--contours`, `--CL`, `--bin-method`, `--axis-hist`, `--logy`, `--logz`). |
| **`plotBSMxsBRLimit.py`** | `combine/scripts/plotBSMxsBRLimit.py` | BSM $\sigma \times \mathcal{B}$ 1D limit plotter (`--scenario-label`, `--table_vals`); depends on `CombineHarvester.CombineTools.maketable` to dump ASCII tables. |
| **`ValidateDatacards.py`** | `CombineHarvester/CombineTools/scripts/ValidateDatacards.py` | CLI wrapper around C++ `ch::ValidateCards` (`ValidationTools.cc`); runs 11 structural/numerical sanity checks and writes `validation.json` + stdout report. |
| **`PostFitShapesFromWorkspace`** | `CombineHarvester/CombineTools/bin/PostFitShapesFromWorkspace.cpp` | C++ executable that parses a Combine workspace (`ParseCombineWorkspace`) + optional original datacard (`-d`) + `RooFitResult` (`-f`) to produce physical-binning pre-fit and post-fit 1D `TH1F` shapes, data histograms, totals, and process yield covariance/correlation matrices. |
| **`PostFit2DShapesFromWorkspace`** | `CombineHarvester/CombineTools/bin/PostFit2DShapesFromWorkspace.cpp` | 2D counterpart producing `TH2F` pre/post-fit shapes (which `FitDiagnostics --saveShapes` skips entirely). |
| **`pruneUncerts.py` / `commentUncerts.py`** | `combine/scripts/` | Legacy pull-based uncertainty pruning (reads `diffNuisances.py` text output, writes `uncertainty-pruning-{keep,drop}.txt`, comments lines with `#`). |
| **`ImpactsTable` / `YieldTable` / `PrintPulls` / `NuisanceSummary`** | `CombineHarvester/CombineTools/bin/` | Legacy C++ LaTeX/plot generators. `ImpactsTable.cpp` converts `impacts.json` into a LaTeX table; `YieldTable.cpp` prints pre/post-fit yields; `PrintPulls.cpp` hardcodes `TFile f("impact.root")` (line 67); `NuisanceSummary.cpp` hardcodes Run-1 7/8 TeV $H\to\tau\tau$ systematics (lines 59–93). |

### 2.3 Job Submission Engine (`CombineToolBase.py`)

`CombineToolBase.flush_queue()` (`CombineToolBase.py:216-398`) dispatches queued shell strings across **7 `--job-mode` backends**:

| `--job-mode` | Mechanism | Notable Bugs & Limitations |
|---|---|---|
| `interactive` *(default)* | Serial loop or `multiprocessing.Pool(processes=N)` (`--parallel N`) calling `os.system(command)` (`CombineToolBase.py:86-90, 233-236`) | **Silently discards exit codes**; a crashing `combine` call still exits `combineTool.py` with status `0`. No live progress bar; interleaved stdout. |
| `script` | Writes `job_<task>_<i>.sh` (`chmod +x`), chunking `--merge M` commands per script (`lines 251-262`). | Ignores `--dry-run` only at submission; writes scripts anyway unless guarded. |
| `lxbatch` | Same scripts + `bsub -o <log> <sub_opts> <script>` (`lines 263-267`). | Obsolete CERN LSF batch system (decommissioned in favor of HTCondor). |
| `SGE` | Same scripts + `qsub -o <log> <sub_opts> <script>` (`lines 268-272`). | Legacy Sun Grid Engine. |
| `slurm` | Writes single array script dispatching on `$SLURM_ARRAY_TASK_ID`, submits `sbatch --array=1-N` (`lines 273-294`). | **Silent bug:** Commands inside the `case` block are indented with 2 spaces, so `create_job_script`'s check `if command.startswith("combine") or command.startswith("pushd"):` (`line 197`) evaluates **`False`**, silently dropping `--pre-cmd` on Slurm! |
| `condor` | Writes single wrapper `.sh` branching on `$1` (`ProcId`) + `.sub` file (`queue N`), runs `condor_submit` (`lines 295-324`). | **Three bugs:** (1) Comment on line 27 claims *"maximum of 5 retries"*, but `CONDOR_TEMPLATE` line 28 sets `periodic_release = (NumJobStarts < 3) && ...`; (2) completely ignores `--job-dir` and `--prefix-file`; (3) passes `self.bopts` verbatim into `.sub` (requires literal `\n` escaping). |
| `crab3` | Generates `crab_<task>.sh`, writes `do_nothing_cfg.py`, invokes `CRABAPI.RawCommand.crabCommand("submit", config=config)` (`lines 325-398`, `crab.py`). | **Broken out of the box in Combine `v11.1.0`:** Line 380 opens `$CMSSW_BASE/src/HiggsAnalysis.CombinedLimit/scripts/do_nothing_cfg.py` (dot instead of slash → `FileNotFoundError`), and `crab.py:13-17` references `FrameworkJobReport.xml` and `copyRemoteWorkspace.sh` under `HiggsAnalysis.CombinedLimit/scripts/` (never migrated from CombineHarvester!). |

Additional `CombineToolBase.py` quirks:
- **Broken `--prefix-file` lookup (`line 245`):** Opens `$CMSSW_BASE/src/HiggsAnalysis.CombinedLimit/input/job_prefixes/job_prefix_<name>.txt` (dot instead of slash, and directory not copied from CombineHarvester).
- **Off-by-one assertion in `extract_arg` (`line 183`):** Checks `assert idx < len(args)` before indexing `args[idx + 1]`, yielding an uncaught `IndexError` instead of an informative error when a flag is missing its value.
- **Unconditional `pandas` dependency:** `combineTool.py:6` imports `EnhancedCombine`, which executes `import pandas as pd` at line 8—making `pandas` a hard startup dependency for *every* `combineTool.py` subcommand, even `-M PrintWorkspace` or `-M CollectLimits`.

---

## 3. Exact Algorithms & JSON/ROOT Contracts

### 3.1 `combineTool.py -M Impacts` & `plotImpacts.py`

#### 3.1.1 Mathematical Definition of Nuisance Parameter Impacts

For a parameter of interest $\mu$ (best fit $\hat{\mu}$) and a nuisance parameter $\theta$ (best fit $\hat{\theta}$ with asymmetric 68% CL profile-likelihood interval $[\theta^-, \theta^+] = [\hat{\theta} - \sigma_\theta^-, \hat{\theta} + \sigma_\theta^+]$):

1. **Exact Profile-Likelihood Impact (`method: "default"`):** Fix $\theta$ to each endpoint of its 68% CL interval and re-minimize the negative log-likelihood over $\mu$ and all remaining nuisance parameters $\boldsymbol{\nu}'$:
   $$\hat{\mu}(\theta^\pm) = \arg\min_{\mu}\;\min_{\boldsymbol{\nu}'} \Big[-2\ln\mathcal{L}(\mu, \theta=\theta^\pm, \boldsymbol{\nu}')\Big]$$
   The signed upward and downward impacts are:
   $$\Delta\hat{\mu}^+ = \hat{\mu}(\theta^+) - \hat{\mu}, \qquad \Delta\hat{\mu}^- = \hat{\mu}(\theta^-) - \hat{\mu}$$
   Note that if $\theta$ and $\mu$ are **anti-correlated**, $\Delta\hat{\mu}^+ < 0$ and $\Delta\hat{\mu}^- > 0$. The scalar ranking metric stored in JSON is the maximum absolute shift:
   $$\text{impact}_\mu(\theta) = \max\Big(|\hat{\mu}(\theta^+) - \hat{\mu}|,\; |\hat{\mu}(\theta^-) - \hat{\mu}|\Big)$$
2. **Gaussian / Hesse Approximation (`--approx hesse` or `--approx robust`):** Under a quadratic NLL approximation with post-fit covariance $\mathbf{V}$ (marginal uncertainty $\sigma_\mu = \sqrt{V_{\mu\mu}}$ and linear correlation $\rho(\theta, \mu) = V_{\theta\mu} / (\sigma_\theta \sigma_\mu)$), conditioning on $\theta = \hat{\theta} \pm \sigma_\theta$ shifts the conditional mean of $\mu$ by:
   $$\hat{\mu}(\hat{\theta} \pm \sigma_\theta) = \hat{\mu} \pm \sigma_\mu \, \rho(\theta, \mu)$$
   Notice that **$\sigma_\theta$ cancels out** in the shift formula (`utils.py:136,151`: `[vj - ej * c, vj, vj + ej * c]`), whereas the `diffNuisances.py` documentation (`docs/part3/nonstandard.md:84`) erroneously writes $I(r, \nu) = \sigma_r \sigma_\nu \rho(r, \nu)$ (which differs by a factor of $\sigma_\nu$ when $\sigma_\nu \neq 1$, i.e., for constrained or unconstrained NPs!).

#### 3.1.2 The 3-Stage Execution Pipeline (`Impacts.py`)

Because Combine's `MultiDimFit` only evaluates one `-P <param>` impact pair cleanly per invocation (or requires explicit CLI commands), `Impacts.py` forces physicists through **three separate CLI invocations**:

- **Stage 1 (`--doInitialFit`):**
  - Default (`Impacts.py:134-149`): Runs a single job:
    ```sh
    combine -M MultiDimFit -n _initialFit_<name> --algo singles \
      --redefineSignalPOIs <poistr> [<passthru...>]
    ```
  - With `--splitInitial`: Spawns one job per POI:
    ```sh
    combine -M MultiDimFit -n _initialFit_<name>_POI_<poi> --algo singles \
      --redefineSignalPOIs <poistr> --floatOtherPOIs 1 --saveInactivePOI 1 -P <poi> [<passthru...>]
    ```
  - Produces `higgsCombine_initialFit_<name>[_POI_<poi>].MultiDimFit.mH<mh>.root`.
  - Under `--approx hesse|robust`, Stage 1 is skipped (`Impacts.py:130-131` prints a message and exits).

- **Stage 2 (`--doFits`):**
  - **Default mode (`Impacts.py:178-238`):**
    1. Discovers free parameters via `all_free_parameters(ws, "w", "ModelConfig", poiList)` (`Impacts.py:278-284`): calls `mc.GetPdf().getParameters(mc.GetObservables())`, iterates all variables, keeps every non-constant `RooRealVar` not in `poiList` (ignoring `ModelConfig::GetNuisanceParameters()`—meaning `rateParam`s and `flatParam`s are automatically included; `--allPars` is a deprecated no-op since line 89).
    2. Applies `--exclude` and `--named` filters, supporting `rgx{<pattern>}` via `re.search` (`Impacts.py:185-217`).
    3. **Severe performance bug (`Impacts.py:151-225`):** Even when ONLY `--doFits` is passed (and `--output` is `None`), `Impacts.py` STILL opens `higgsCombine_initialFit_*.root` **AND runs `utils.prefit_from_workspace(...)` on every single nuisance parameter**, constructing a `RooConstraintSum` and running `Minuit2/migrad` + `minos` in Python for every constrained NP (`utils.py:69-89`)—only to throw the entire dictionary away at the end of Stage 2! For analyses with 1,000+ NPs, this wastes minutes before queuing a single fit.
    4. Queues one Combine command per parameter `param`:
       ```sh
       combine -M MultiDimFit -n _paramFit_<name>_<param> --algo impact \
         --redefineSignalPOIs <poistr> -P <param> --floatOtherPOIs 1 \
         --saveInactivePOI 1 [<autoRange/autoBounds flags>] [<passthru...>]
       ```
       Note: `--autoRange X` dynamically computes `--setParameterRanges <param>=lo,hi` around the pre-fit central value $\pm X\sigma_{\text{pre}}$; `--autoBoundsPOIs` and `--autoMaxPOIs` pass through directly to `combine`.
  - **Approximate mode (`--approx hesse|robust` + `--doFits`, `Impacts.py:112-128`):**
    - `--approx hesse`: Runs a single `combine -M MultiDimFit -n _approxFit_<name> --algo none --redefineSignalPOIs <poistr> --floatOtherPOIs 1 --saveInactivePOI 1 --saveFitResult ...` → produces `multidimfit_approxFit_<name>.root` containing `RooFitResult` `fit_mdf`.
    - `--approx robust`: Replaces `--saveFitResult` with `--robustHesse 1` → produces `robustHesse_approxFit_<name>.root` containing `TH2` `h_correlation` and `RooArgList` `floatParsFinal`.

- **Stage 3 (`-o/--output impacts.json`):**
  - Re-runs `utils.prefit_from_workspace(...)` (`Impacts.py:219`).
  - Reads initial POI results (`utils.get_singles_results` or `get_roofitresult` / `get_robusthesse`).
  - For each parameter, reads `higgsCombine_paramFit_<name>_<param>.MultiDimFit.mH<mh>.root` via `utils.get_singles_results(file, [param], poiList + [param])` (`Impacts.py:247-249`).
  - Writes formatted JSON (`sort_keys=True, indent=2`). Missing/failed parameter files are appended to `missing` and printed to stdout (`Missing inputs: ...`, `Impacts.py:276`) while **exiting with status code `0`**.

#### 3.1.3 Inside Combine C++: `MultiDimFit::doSingles` vs. `MultiDimFit::doImpact`

Reading `combine_v11_1_0/src/MultiDimFit.cc:447-589` reveals critical behavioral asymmetries and failure modes:

| Aspect | `MultiDimFit::doSingles` (`lines 447-504`) | `MultiDimFit::doImpact` (`lines 506-589`) |
|---|---|---|
| Entry 0 committed in `limit` tree | Best fit (`quantileExpected = -1.0`, committed at `line 247`) | Best fit (`quantileExpected = -1.0`) |
| Interval determination for `-P <param>` | Minos (`getAsymErrorLo/Hi`) or `--robustFit 1` crossing (`err68` range, $\Delta\text{NLL} = \frac{1}{2}\chi^2_{1,0.68} \approx 0.494473$ vs Minos $0.5$) | Same (`rf->hasRange("err68") ? ... : rf->getAsymErrorHi/Lo()`, `lines 540-543`) |
| **Zero-error guard when Minos fails** | **Yes (`lines 465-473`):** If `fabs(hiErr) < 0.001 * maxError`, falls back to range boundary `rf->getMax() - bestFitVal` (and symmetrically for `loErr`). | **NONE!** If Minos fails silently and returns `loErr = hiErr = 0`, `doVals = {bestFitVal, bestFitVal}` (`line 555`) — `doImpact` refits twice at the nominal best fit and silently reports **zero impact**! |
| Conditional refit at $\theta^\pm$ | Does NOT refit other POIs (`poiVals_` merely sets the scanned param to $\hat{\theta}\mp\sigma^\mp$) | Fixes `rf` to `doVals[0] = bestFitVal - loErr`, then `doVals[1] = bestFitVal + hiErr`, runs `minim.minimize(verbose - 1)` (`line 560`) with all other POIs floating. |
| Failed conditional fit handling | N/A | If `!ok` (`line 560`), **`Combine::commitPoint` is skipped** → `limit` tree has 1 or 2 entries instead of 3 → `utils.get_singles_results` (`utils.py:123`) sees `len(allvals) < 3`, prints `"did not contain a sufficient number of entries, skipping"`, returns `None`, and `Impacts.py` **silently drops the NP** from `impacts.json`. |
| `quantileExpected` tag | `-0.32` (low), `+0.32` (high) (`lines 475-476`) | **`+0.32` for BOTH low and high entries!** (`line 574`). Because `utils.get_singles_results` (`utils.py:126`) uses purely positional indexing `[allvals[i*2+1], allvals[0], allvals[i*2+2]]` and **never checks `quantileExpected`**, this works only if the tree has exact entry ordering `[best, lo, hi]`. |

**Critical trap in `utils.get_roofitresult` (`utils.py:130-143`):** For `--approx hesse`, it strictly requires `rfr.covQual() == 3` (`line 132`) or returns `None` (crashing `Impacts.py` downstream with `TypeError: 'NoneType' object is not subscriptable`). For `--approx robust`, `get_robusthesse` (`utils.py:146-158`) does not check covariance status at all, and looks up correlation bins by string name via `corr.GetXaxis().FindBin(param)`—if `robustHesse` dropped a parameter during matrix inversion, `FindBin` returns `0` (underflow bin content `0.0`), silently recording zero impact.

#### 3.1.4 Exact `impacts.json` Schema Contract

```json
{
  "POIs": [
    {
      "fit": [0.8512, 1.0123, 1.1845],
      "name": "r"
    }
  ],
  "method": "default",
  "params": [
    {
      "fit": [-0.8210, 0.1420, 1.0980],
      "groups": ["theory", "jes"],
      "impact_r": 0.0412,
      "name": "CMS_scale_j_13TeV",
      "prefit": [-1.0, 0.0, 1.0],
      "r": [1.0535, 1.0123, 0.9741],
      "type": "Gaussian"
    }
  ]
}
```

Field semantics (exact contract verified in `Impacts.py:249-273` and `utils.py:61-108`):
- `"POIs"`: List of `{"name": str, "fit": [poi_lo, poi_best, poi_hi]}`.
- `"method"`: `"default"` (omitted or `"default"`—note: in `Impacts.py:224,264-267`, `res["method"]` is initialized to `"default"`, overwritten to `"hesse"` or `"robust"` when `--approx` is used).
- `"params"`: List of per-nuisance dicts:
  - `"name"`: Workspace `RooRealVar` name.
  - `"type"`: One of `"Gaussian"` (`RooGaussian`), `"Poisson"` (`RooPoisson`), `"AsymmetricGaussian"` (`RooBifurGauss`), `"Unconstrained"` (`pdf == None` or `RooUniform`), or `"Unrecognised"`.
  - `"prefit"`: $[\theta_I - \sigma_{I,-},\; \theta_I,\; \theta_I + \sigma_{I,+}]$ obtained from `Minuit2/migrad` + `minos` on `RooConstraintSum` for constrained parameters, or `[val, val, val]` for `"Unconstrained"`.
  - `"fit"`: $[\hat{\theta} - \sigma_-,\; \hat{\theta},\; \hat{\theta} + \sigma_+]$ from `MultiDimFit` (or $[\hat{\theta} - \sigma,\; \hat{\theta},\; \hat{\theta} + \sigma]$ under `--approx`).
  - `"groups"`: List of group names stripped of the `"group_"` attribute prefix on the workspace `RooRealVar` (`utils.py:101`).
  - `"<poi>"`: $[\hat{\mu}(\theta^-),\; \hat{\mu},\; \hat{\mu}(\theta^+)]$ — **index `0` is the POI value when $\theta$ is fixed to its LOWER $-1\sigma$ bound $\theta^-$, index `1` is $\hat{\mu}$, index `2` is the POI value when $\theta$ is fixed to its UPPER $+1\sigma$ bound $\theta^+$**.
  - `"impact_<poi>"`: $\max(|\text{poi}[2] - \text{poi}[1]|, |\text{poi}[0] - \text{poi}[1]|) \ge 0$.

#### 3.1.5 `plotImpacts.py` & `calculate_pulls.py` Expectations, Pull Formulas, and Bugs

`scripts/plotImpacts.py` consumes `impacts.json` as follows:
- **Sorting & pagination:** Sorts descending by `abs(ele["impact_" + POI])` (`plotImpacts.py:181`), paginates at `--per-page` (default `30`, capped by `--max-pages`), and optionally groups/annotates parameters via `--checkboxes`, `--color-groups`, and `--translate`.
- **Pull panel (left pad):**
  - Default mode (`--pullDef None`):
    - **Black dots + horizontal error bars (`sc_fit`):** Standardized shift and post/pre-fit uncertainty ratio:
      $$x_{\text{black}} = \frac{\hat{\theta} - \theta_I}{\sigma_{I,\text{side}}}, \qquad e^- = \frac{\hat{\theta} - \theta^-}{\sigma_{I,-}}, \qquad e^+ = \frac{\theta^+ - \hat{\theta}}{\sigma_{I,+}}$$
      where $\sigma_{I,\text{side}} = \sigma_{I,+}$ if $\hat{\theta} \ge \theta_I$ else $\sigma_{I,-}$. For `"Unconstrained"` parameters, no pull point is plotted; instead raw numeric text `val +hi / -lo` is drawn on the pull panel.
    - **Blue cross (`diffPullAsym` from `calculate_pulls.py:52-80`):** Demortier–Lyons (CDF 5776) pull:
      $$p_{\text{CDF}} = \frac{\hat{\theta} - \theta_I}{\sqrt{\sigma_{I,\text{side}}^2 - \sigma_{\text{side}}^2}}$$
      Hidden (returns `[0, 999]`) whenever $|\sigma^2 - \sigma_I^2| / \sigma_I^2 < 0.001$ or $\sigma > \sigma_I$.
  - Alternative `--pullDef` modes via `calculate_pulls.py`:
    - `relDiffAsymErrs`: Same standardized shift $(\hat{\theta} - \theta_I)/\sigma_{I,\text{side}}$ with ratio error bars.
    - `unconstPullAsym`: $(\hat{\theta} - \theta_I)/\sigma_{\text{side}}$ (normalized by *post-fit* error; works for unconstrained NPs).
    - `diffPullAsym`: CDF 5776 pull alone.
    - `compatAsym`: **Broken algebra!** Intended to compute compatibility with an unconstrained data-only measurement, but `calculate_pulls.py:24-28` contains **three simultaneous algebraic bugs**:
      ```python
      sxo = 1.0 / ((1.0 / (sx * sx)) - (1.0 / sx0 * sx0))   # BUG 1: (1.0/sx0)*sx0 == 1.0! Missing parens around (sx0*sx0)
      xo = (x - (1.0 / (sx0 * sx0)) * x0) * sxo              # BUG 2: Missing factor 1/(sx*sx) multiplying x!
      return [(x - xo) / (sx * sx + sxo * sxo) ** 0.5, 0]    # BUG 3: sxo is ALREADY a variance (sigma_D^2), then squared again!
      ```
      *(Note: Even the official Combine documentation `docs/part3/nonstandard.md:148` reproduces Bug 2 and the variance/std confusion verbatim!)*
- **Impact panel (right pad):**
  - Plots two filled horizontal bars (`g_impacts_hi` in light blue `#69B0EE`/`kAzure+6`, `g_impacts_lo` in red `#F57E64`/`kRed-7`) extending from $0$ to $\Delta\hat{\mu}^+ = \text{ele}[\text{POI}][2] - \text{ele}[\text{POI}][1]$ (`exhigh`) and from $0$ to $\Delta\hat{\mu}^- = \text{ele}[\text{POI}][0] - \text{ele}[\text{POI}][1]$ (`exlow = -impact_lo`). For anti-correlated nuisances, the two bars cross zero so red appears on the right and blue on the left—encoding the **sign** of correlation visually.
- **Additional bugs in `plotImpacts.py`:**
  1. **Hardcoded pull axis range (`line 478`):** Lines 402–436 carefully compute `min_pull` and `max_pull` across every page, and then line 478 completely ignores them and creates `ROOT.TH2F("pulls", "pulls", 6, -2.9, +2.9, n_params, 0, n_params)`—clipping any nuisance pulled beyond $\pm 2.9\sigma$ off the canvas!
  2. **`--summary` crashes with `< 10` NPs (`lines 266-360`):** Hardcodes `nDraw = 10` and iterates `for i in range(nDraw)` indexing `params[i]` with no bounds check (`IndexError`).
  3. **Normal curve mis-normalization on `--summary` (`lines 204, 220`):** Books `h_pulls = TH1F("pulls", "", 49, -5, 5)` (bin width $10/49 = 0.20408$), then normalizes the overlaid unit Gaussian `f_normal` with hardcoded bin width `0.2` (`0.2 * h_pulls.Integral() / sqrt(2*pi)`), off by $2\%$.

---

### 3.2 `AsymptoticGrid` & `HybridNewGrid` (`LimitGrids.py`)

Both tools manage 2D parameter-space scans (historically MSSM $(m_A, \tan\beta)$ or BSM $(m_X, m_Y)$) via a user-authored JSON configuration file, producing a ROOT file of `TGraph2D` surfaces consumed by `plotLimitGrid.py`.

#### 3.2.1 `AsymptoticGrid` (`LimitGrids.py:18-181`)

- **JSON Config Contract:**
  ```json
  {
    "POIs": ["mA", "tanb"],
    "opts": "-m 125 --rAbsAcc 0.0001 workspace.root",
    "grids": [
      ["100:500|50", "1:60|5", ""],
      ["500:1000|100", "10:60|10", "0.0"]
    ],
    "grids_to_remove": [
      ["100:200|50", "50:60|5", ""]
    ],
    "verbose": false
  }
  ```
  Each entry in `grids` is a 3-element list `[poi1_expr, poi2_expr, blacklist_val]` expanded via `utils.split_vals` into a Cartesian product. If `blacklist_val != ""` (e.g., `"0.0"`), the point is NOT run through `combine`, and instead is injected directly with `blacklist_val` as the limit value (used to force excluded/unphysical corners so contour interpolation closes).
- **Execution:** For each grid point $(x, y)$ not already present on disk (`higgsCombine.asymptoticGrid.POINTS.<x>.<y>.AsymptoticLimits.mH<mh>.root`), queues:
  ```sh
  combine -M AsymptoticLimits <opts> --setParameters <P1>=<x>,<P2>=<y> \
    --freezeParameters <P1>,<P2> -n .asymptoticGrid.POINTS.<x>.<y>
  ```
- **Merging & Output Contract (`asymptotic_grid.root`):** Reads each point's `limit` tree, matches `quantileExpected` within `±0.01` to `{-1.0, 0.025, 0.16, 0.5, 0.84, 0.975}`, and writes 6 `TGraph2D` objects named `obs`, `exp-2`, `exp-1`, `exp0`, `exp+1`, `exp+2`.
- **Critical Blind-Mode Bug (`LimitGrids.py:131-149`):** `xvals.append(float(key[0]))` and `yvals.append(float(key[1]))` are **ONLY executed inside `if abs(evt.quantileExpected + 1) < 0.01:` (the observed branch)!** If the user ran with `--run blind` or `--run expected`, `xvals` and `yvals` stay empty (or shorter than `exp0`), causing all expected `TGraph2D`s to be empty or misaligned!

#### 3.2.2 `HybridNewGrid` (`LimitGrids.py:184-777`)

`HybridNewGrid` is an iterative state machine designed to amortize expensive `HybridNew` toy throws across batch/Grid cycles without over-throwing toys far from the exclusion contour.

- **JSON Config Contract & Defaults (`LimitGrids.py:349-364`):**
  - `POIs`: `[P1, P2]` (or `[MH, r]` when auto-generated by `--from-asymptotic`)
  - `opts`: Base `combine -M HybridNew` flags (e.g., `--LHCmode LHC-limits --saveToys --saveHybridResult`)
  - `grids`: List of `[p1_expr, p2_expr, blacklist_val]`
  - `toys_per_cycle` (default `500`), `min_toys` (default `500`), `max_toys` (default `5000`), `signif` (default `3.0`), `CL` (default `0.95`), `contours` (e.g., `["obs", "exp-2", "exp-1", "exp0", "exp+1", "exp+2"]`)
  - `zipfile`: Optional `.zip` archive consolidating thousands of small ROOT outputs
  - `statusfile`: Optional JSON cache storing `{ "<P1>.<P2>": {"files": [...], "ntoys": N, "<contour>": [CLs, CLsErr, signif_sigma]} }`
  - `FC`: Boolean enabling Feldman–Cousins ($\text{CL}_{s+b}$ instead of $\text{CL}_s$) mode (`default: False`)
  - `make_plots`: Boolean controlling per-point test-statistic distribution plots
- **Zip Archive & Status Caching (`LimitGrids.py:454-567`):**
  - Discovers new `higgsCombine.hybridgrid.<P1>.<P2>.HybridNew.mH<mh>.<seed>.root` files on disk.
  - Validates each file has a readable `toys/` directory with `RooStats::HypoTestResult` objects; if `zipfile` is set, appends the ROOT file uncompressed into `zipname` (`zipfile.ZipFile(zipname, "a")`) and deletes the loose disk file, referencing it thereafter via ROOT's native virtual-filesystem syntax `zipfile.zip#higgsCombine....root` (`line 469`).
  - If `status_key` is already in `statusfile`, its file list hasn't changed, and `ntoys > 0`, it skips re-opening the ROOT files entirely (`line 543`).
- **Merging Toys (`MergeHypoTestResults`, `LimitGrids.py:210-224`):**
  - Opens all ROOT files for a grid point, collects every `RooStats::HypoTestResult` in `toys/`, and merges them in-place using `results[0].Append(r)` (`line 220`).
  - Counts completed toys as `ntoys = min(NullDist.GetSize(), AltDist.GetSize())` (or `AltDist.GetSize()` alone in `FC` mode, `lines 238-240`).
- **Expected-Contour Extraction & Adaptive Stopping (`ValidateHypoTest`, `LimitGrids.py:226-332`):**
  - Sorts the background-only (`NullDistribution`, note RooStats' reversed null=alt convention in LHC limits) sampling distribution `btoys`.
  - For each expected quantile $q \in \{0.025, 0.16, 0.50, 0.84, 0.975\}$, selects the discrete empirical quantile test statistic:
    $$t_q = \text{btoys}\Big[\min\big(\lfloor q \cdot N + 0.5 \rfloor,\; N - 1\big)\Big]$$
    (`line 286`), sets `hyp_res.SetTestStatisticData(t_q)`, and queries `CLs()` and `CLsError()` (or `CLsplusb()` / `CLsplusbError()` in `FC` mode).
  - Computes statistical distance (in $\sigma$) from the exclusion threshold $\alpha = 1 - \text{CL}$ (default $0.05$):
    $$d_c = \begin{cases} +\infty & \text{if } \sigma_{\text{CL}_s} = 0 \\ \dfrac{|\text{CL}_s - (1 - \text{CL})|}{\sigma_{\text{CL}_s}} & \text{otherwise} \end{cases}$$
  - **Stopping condition (`lines 328-331`):**
    $$\text{DONE} \iff \Big(n_{\text{toys}} \ge \text{min\_toys} \;\land\; \forall c \in \text{contours}:\; d_c \ge \text{signif}\Big) \;\lor\; \big(n_{\text{toys}} \ge \text{max\_toys}\big)$$
  - Any point marked `INCOMPLETE` gets `--cycles` new `combine -M HybridNew -s -1 -T <toys_per_cycle>` jobs queued (with `--singlePoint` / `--setParameters` freezing the grid coordinates).
- **Automated 1D Asymptotic-Seeded Mode (`--from-asymptotic limits.json`, `LimitGrids.py:201,375-420,668-710`):**
  - Reads a `CollectLimits` JSON file; for each mass point $m$, creates a 1D grid of signal-strength points $r$ spanning $[0.7 \cdot r_{\min}, 1.3 \cdot r_{\max}]$ around the asymptotic expected $\pm 2\sigma$ and observed limits.
  - With `--output`, queues `hadd -f higgsCombine.<m>.grid.root <point files...>` AND `combine -M HybridNew --grid=higgsCombine.<m>.grid.root --expectedFromGrid=<q>` for observed and expected quantiles.
- **Output Contract (`--output` in 2D mode, `lines 645-666`):** Writes `<out>.root` containing `TGraph2D` objects for every contour `c`: `c` ($\text{CL}_s$ surface), `err_<c>` ($\sigma_{\text{CL}_s}$), `signif_<c>` ($d_c$), plus `ntoys` (number of completed toys).
- **Bugs Found in `HybridNewGrid`:**
  1. **Batch/Parallel Race Condition in `--from-asymptotic --output` (`lines 677-705`):** Appends both `hadd -f <gridfile> ...` and the downstream `combine -M HybridNew --grid=<gridfile>` jobs into the **same `self.job_queue`**, then executes a single `flush_queue()`. Under `--parallel > 1` or any batch mode (`condor`, `slurm`, `lxbatch`), `combine` runs concurrently with (or before!) `hadd` finishes, failing to open the grid file.
  2. **Broken `FC: true` shell interpolation (`lines 610-635`):** Directly string-interpolates Python `list` objects (`to_set`, `to_freeze`) into the `combine` command string, producing invalid shell syntax like `--setParameters ['r=1.0']`.
  3. **Leftover loop variable in `ntoys` graph name (`line 664`):** Calls `graph.SetName("ntoys" + c)` (where `c` is the last contour from the preceding `for c in contours:` loop), then writes it under key `"ntoys"` (`fout.WriteTObject(graph, "ntoys")`), creating a key-vs-object-name mismatch.

---

### 3.3 `PostFitShapesFromWorkspace` vs. `FitDiagnostics --saveShapes --saveWithUncertainties`

A recurring question in CMS analyses is why the Statistics Committee and Higgs/SUSY/EXO PAGs routinely recommend `PostFitShapesFromWorkspace` (from CombineHarvester) over Combine's built-in `FitDiagnostics --saveShapes --saveWithUncertainties`—and where the two disagree mathematically.

#### 3.3.1 Side-by-Side Architecture & Mathematical Comparison

| Feature / Mechanism | `PostFitShapesFromWorkspace` (`PostFitShapesFromWorkspace.cpp` + `CombineHarvester_Evaluate.cc` + `ParseCombineWorkspace.cc`) | `FitDiagnostics --saveShapes --saveWithUncertainties` (`combine_v11_1_0/src/FitDiagnostics.cc`) |
|---|---|---|
| **Inputs Required** | Workspace (`-w ws.root`), optional original text datacard (`-d card.txt`) for binning restoration, optional `RooFitResult` (`-f file.root:fit_s`) | Datacard or workspace; runs both `b-only` and `s+b` fits internally (cannot consume an external `MultiDimFit` result without refitting) |
| **Physical Binning Preservation** | **Yes** (when `-d card.txt` is passed): `ch::RestoreBinning(h, ref)` (`PostFitShapesFromWorkspace.cpp:222,267,336,388`) copies exact physical x-axis bin edges and widths from the original datacard histograms. | **No** for `TH1`-based cards: uses Combine's internal integer index observable `CMS_th1x` ($[0, N_{\max}]$). Shorter channels are **zero-padded** (or padded with $10^{-9} \times \text{rate}$ without `autoMCStats`) to match the channel with the most bins (`combine_fit_baseline.md:391-393`). |
| **Bin Content Normalization** | Raw event yields per bin ($y_b$). | For `TH1` cards: raw event yields (since `CMS_th1x` bin width is $1$). For `RooDataHist`/`RooAbsPdf` cards: **yield density** ($y_b / \Delta x_b$, via `Integral("width")` and `utils::makeDataGraph(dH, /*asDensity*/ true)`, `FitDiagnostics.cc:694`, `docs/part3/nonstandard.md:208-210`). |
| **2D Shape Support** | **Yes** via `PostFit2DShapesFromWorkspace` (`TH2F` outputs). | **No:** `FitDiagnostics.cc:723,908,1236,1329,1391` explicitly gate all shape saving on `pair->second.obs.getSize() == 1`, silently skipping 2D channels. |
| **Data Representation** | `TH1F` named `data_obs` with `SetBinErrorOption(TH1::kPoisson)` (integer-valued histogram, directly compatible with plotting stacks). | `TGraphAsymmErrors` named `data` with Garwood 68% Poisson intervals (density-divided for parametric cards). |
| **Multi-POI / External `RooFitResult` Support** | **Yes:** Accepts ANY `RooFitResult` (e.g., `multidimfit.root:fit_mdf` from `MultiDimFit --saveFitResult` or `--robustHesse 1`). | **No:** Hardcoded to 1D signal strength (`fit_b` at $r=0$, `fit_s` with floating $r$). |
| **`autoMCStats` (`CMSHistErrorPropagator`) Handling** | **Unwrapped identically:** `ParseCombineWorkspace.cc:87` casts `CMSHistErrorPropagator*`, extracts underlying `RooAbsReal` process shapes/norms and bin-by-bin parameters. | **Unwrapped identically:** `FitDiagnostics.cc:632` casts `CMSHistErrorPropagator*` and evaluates each underlying component. |
| **Pre-Fit Uncertainty Algorithm** | **Deterministic 1-by-1 quadrature** (`GetShapeWithUncertainty()`, `CombineHarvester_Evaluate.cc:103-126`): For each unfrozen `ch::Parameter` $k$, shifts $\theta_k \to \theta_k + \sigma_k^+$ and $\theta_k \to \theta_k - \sigma_k^-$, takes half the difference $\frac{1}{2}|y_b(\theta_k^+) - y_b(\theta_k^-)|$, sums squares over $k$. | **Monte Carlo prior sampling** (`ToySampler`, `FitDiagnostics.cc:184,1414-1436`): Generates `numToysForShapes` (default **200**) draws from the exact `nuisancePdf` (Gaussian, Gamma for `gmN`/Poisson `autoMCStats`, Uniform for `lnU`/`shapeU`), computes RMS around nominal. |
| **Post-Fit Uncertainty Algorithm** | **Covariance sampling (default since CH v2+, `--samples` default 500; `--sampling` flag deprecated, `--no-sampling` falls back to uncorrelated quadrature):** Calls `fit.randomizePars()` `N` times (`CombineHarvester_Evaluate.cc:133-187`). | **Covariance sampling (`--numToysForShapes` default 200):** Calls `fitResult->randomizePars()` `N` times (`FitDiagnostics.cc:873-965`), **disabled automatically** if covariance matrix quality is poor unless `--ignoreCovWarning` is given (`lines 313-322, 436-447`). |
| **Post-Fit Variance Formula (CRITICAL DIFFERENCE)** | **1D `GetShapeWithUncertainty` (`CombineHarvester_Evaluate.cc:177-184`):** Central RMS around **sample mean** $\bar{y}_b = \frac{1}{N}\sum_{s=1}^N y_b^{(s)}$: $\sigma_b^{\text{PF1D}} = \sqrt{\frac{1}{N}\sum_{s=1}^{N}(y_b^{(s)} - \bar{y}_b)^2}$. *(Note: 2D `Get2DShapeWithUncertainty` (`line 261`) and scalar `GetUncertainty` (`line 96`) instead use nominal-centered RMS!)* | **Nominal-centered RMS (`FitDiagnostics.cc`):** Around best-fit yield $y_b^{\text{nom}} = y_b(\hat{\boldsymbol{\theta}})$: $\sigma_b^{\text{FD}} = \sqrt{\frac{1}{N}\sum_{t=1}^{N}(y_b^{(t)} - y_b^{\text{nom}})^2}$. By bias–variance decomposition: $(\sigma_b^{\text{FD}})^2 = (\sigma_b^{\text{PF1D}})^2 + (\bar{y}_b - y_b^{\text{nom}})^2$ (larger for nonlinear log-normal/exponential yields via Jensen's inequality!). |
| **Sampling Correlation Across Processes/Totals** | **Independent draw loops!** `PostFitShapesFromWorkspace.cpp:322-386` invokes `GetShapeWithUncertainty(res, samples)` separately for each process, `TotalBkg`, `TotalSig`, and `TotalProcs`—so MC sampling noise differs across histograms (and `TotalProcs` uncertainty can slightly disagree with correlated sum of components). | **Single shared toy loop:** One `randomizePars()` draw updates every channel, process, `total_signal`, `total_background`, `total`, and `total_covar` simultaneously (`FitDiagnostics.cc:880-965`). |
| **Covariance Matrices Exported** | `--covariance`: Process-vs-process total yield `TH2F` covariance/correlation per channel (`covar`, `correl`)—NOT bin-by-bin! | Always writes bin-by-bin `total_covar` (`TH2F`) per channel; `--saveOverallShapes` writes cross-channel all-bin `overall_total_covar` (`TH2F`). |
| **Post-Fit Parameter Freezing (`--freeze`)** | Supports `--freeze PARAM=VAL` without refitting (`PostFitShapesFromWorkspace.cpp:150-169`). **Subtle statistical flaw below!** | Requires re-running the entire fit with `--freezeParameters` (which *properly* re-evaluates the conditional covariance matrix). |

#### 3.3.2 ROOT Output Directory Contracts

- **`PostFitShapesFromWorkspace` (`-o shapes.root`):**
  - Directories per channel `<bin>`: `<bin>_prefit/` and `<bin>_postfit/` (unless `--skip-prefit` or no `--postfit`).
  - Optional combined-channel directories (with `--total-shapes`): `prefit/` and `postfit/`.
  - Objects inside each `<bin>_<stage>/`:
    - `data_obs` (`TH1F`, `kPoisson`)
    - `<process>` (`TH1F`) for every process in `<bin>`
    - `TotalBkg` (`TH1F`), `TotalSig` (`TH1F`), `TotalProcs` (`TH1F`)
    - With `--covariance` (post-fit only): `covar` (`TH2F`) and `correl` (`TH2F`) of integrated process yields.
- **`FitDiagnostics --saveShapes` (`fitDiagnostics<name>.root`):**
  - Top-level directories: `shapes_prefit/`, `shapes_fit_b/`, `shapes_fit_s/` (note: docs `nonstandard.md:190` erroneously write `shapes_fit_sb` while the actual code writes `shapes_fit_s`!).
  - Subdirectories per channel `<bin>`:
    - `data` (`TGraphAsymmErrors`)
    - `<process>` (`TH1F`, omitting rate-0 processes)
    - `total_signal`, `total_background`, `total` (`TH1F`)
    - `total_covar` (`TH2F`, bin-by-bin yield covariance of `total`)
  - With `--saveOverallShapes`: concatenated cross-channel `total_overall`, `total_signal`, `total_background`, `total_data`, `overall_total_covar`.

#### 3.3.3 Hidden Traps & Bugs Inside `PostFitShapesFromWorkspace`

1. **`--freeze` does NOT compute the conditional (Schur-complement) covariance:** In `PostFitShapesFromWorkspace.cpp:155,163`, freezing a parameter sets `par->set_frozen(true)`, which causes `ch::Parameter::set_val` (`Parameter.cc`) to ignore updates during `fit.randomizePars()`. Mathematically, clamping $\theta_B = c$ while drawing $\theta_A \sim \mathcal{N}(\hat{\theta}_A, \Sigma_{AA})$ uses the **marginal** covariance $\Sigma_{AA}$ instead of the **conditional** covariance $\Sigma_{AA|B} = \Sigma_{AA} - \Sigma_{AB}\Sigma_{BB}^{-1}\Sigma_{BA}$. If the frozen parameter (e.g., `r=0` or a luminosity/rateParam) was strongly correlated with other nuisances, the resulting uncertainty band is **systematically overestimated**.
2. **Pre-fit prior approximation errors:** `GetShapeWithUncertainty()` uses symmetric/asymmetric $\pm 1\sigma$ shifts from `ch::Parameter::err_d/err_u` (imported from `RooRealVar::getErrorLo/Hi`, which is `0` if `hasError()` is false—dropping uncertainties on parameters without stored pre-fit errors!). It also misses the non-Gaussian skew of Gamma (`gmN`, per-process `autoMCStats`) and Uniform (`lnU`, `shapeU`) priors that `FitDiagnostics`'s `ToySampler` draws faithfully.
3. **Internal estimator inconsistency:** Within the same file (`CombineHarvester_Evaluate.cc`), 1D `GetShapeWithUncertainty` (`lines 177-184`) computes sample-mean-centered variance ($\frac{1}{N}\sum (y-\bar{y})^2$, dividing by $N$, not $N-1$, accumulating squared residuals in a `TH1F`'s `float` bin error slot!), whereas 2D `Get2DShapeWithUncertainty` (`lines 261-269`) and scalar `GetUncertainty` (`lines 96-100`) compute nominal-centered RMS ($\frac{1}{N}\sum (y - y_{\text{nom}})^2$).
4. **Performance & ROOT-cycle bugs:**
   - `GetRateCorrelation` (`CombineHarvester_Evaluate.cc:348-360`) calls `GetRateCovariance(fit, n_samples)` internally, **doubling the sampling work** when `PostFitShapesFromWorkspace.cpp:366-367` calls both back-to-back.
   - `PostFitShapesFromWorkspace.cpp:408-415` writes `post_yield_cov` and `post_yield_cor` **inside the `for (auto bin : bins)` loop**, re-writing all previously computed channels on every iteration ($O(N_{\text{bins}}^2)$ duplicate ROOT cycles!).
   - `PostFit2DShapesFromWorkspace.cpp:15-31`: `ReverseBins(TH2F & h)` uses 1D linear index `GetNbinsX()` logic that corrupts 2D bin content/errors if `--reverse-bins` is passed.
   - Passing `--skip-prefit --postfit --print` prints bogus `1.00000` pre/post-fit scale factors because the `prefit` yield map is unpopulated.
   - `docs/PostFitShapesFromWorkspace.md` is stale: it still tells users to pass `--sampling` to enable covariance sampling, even though `--sampling` has been the default (and prints a deprecation warning at `line 128`) for years.

---

### 3.4 `CollectLimits`, `CollectGoodnessOfFit`, and Plotting Contracts

#### 3.4.1 `CollectLimits` (`Output.py:81-214`) & `plotLimits.py`

- **JSON Schema (`limits.json`):** Keyed by stringified mass (`str(evt.mh)`, e.g., `"125.0"`):
  ```json
  {
    "125.0": {
      "exp-2": 0.4394,
      "exp-1": 0.5971,
      "exp0":  0.8555,
      "exp+1": 1.2340,
      "exp+2": 1.7200,
      "obs":   1.7384
    }
  }
  ```
  *(Note: `maketable.py:43` instead expects legacy keys `"-2", "-1", "expected", "+1", "+2", "observed"`—an incompatible schema mismatch with `CollectLimits`!)*
- **Quantile Mapping:** Maps `evt.quantileExpected` via `abs(q - target) < 0.01` for `{-1.0 -> "obs", 0.025 -> "exp-2", 0.16 -> "exp-1", 0.5 -> "exp0", 0.84 -> "exp+1", 0.975 -> "exp+2"}`.
- **Bugs:**
  - `--toys` mode (`Output.py:146-165`): When `evt.iToy == 0`, writes `js_out[mh]["obs"]` inside a dict structure that only initializes `"toys"` when `iToy > 0`—crashing with `KeyError: 'obs'` or corrupting the schema if an entry with `iToy == 0` appears first.
  - `plotting.py:768` (`LimitBandTGraphFromJSON`): Constructs `TGraphAsymmErrors(n, x, y, array("d", [0]), array("d", [0]), eyl, eyh)` passing **1-element arrays** for `exl`/`exh` when `n > 1`—a **C++ out-of-bounds memory read** inside ROOT's `TGraphAsymmErrors` constructor!
  - `plotting.py:462` (`CreateAxisHist`): Compares `ctypes.c_double` directly against Python `float` (`TypeError` under Python 3 in certain `TGraph` branches).
  - `plotting.py:1362-1378` (`DrawCMSLogo`): Uses Python 3 true division `iPosX / 10` instead of floor division `iPosX // 10` (`11 / 10 == 1.1 != 1`), misaligning the CMS logo on every plot using `iPosX = 11, 22, 33`.
  - `plotLimits.py:69,140` & `plotGof.py:61`: Evaluate CLI `--pad-style` / source style expressions using raw Python `eval()`.

#### 3.4.2 `CollectGoodnessOfFit` (`Output.py:217-332`) & `plotGof.py`

- **CLI Inconsistency:** Unlike `CollectLimits` (which takes positional `input`), `CollectGoodnessOfFit` requires flag `--input` (`-i`).
- **Filtering & Empirical p-Value Formula (`Output.py:286-322`):**
  - Keys entries by `str(evt.mh)`.
  - Treats `evt.iToy <= 0` as the observed test statistic $t_{\text{obs}}$; `evt.iToy > 0` as toys $\{t_k\}$.
  - Filters out failed/unphysical toys via `if evt.iToy > 0 and evt.limit < -0.5: continue` (`line 291`).
  - Computes empirical p-value **without** a $+1$ pseudocount:
    $$p = \frac{\left|\{k : t_k \ge t_{\text{obs}}\}\right|}{N_{\text{toys}}}$$
    (Crashes with `ZeroDivisionError` if `0` valid toys exist.)
- **JSON Schema (`gof.json`):**
  ```json
  {
    "125.0": {
      "obs": [142.8],
      "p": 0.342,
      "toy": [118.4, 131.2, 149.7, "..."]
    }
  }
  ```
- **`plot1DScan.py` (`scripts/plot1DScan.py`):** Reads `limit` tree from `MultiDimFit --algo grid`, filters `quantileExpected > -0.5` and `deltaNLL` finite, constructs `TGraph` of $2\Delta\text{NLL}$ vs. POI, fits `TSpline3`, scans fine grid to find crossings at $1.0$ ($1\sigma$) and $3.841$ ($2\sigma$). With `--breakdown syst,stat`, takes differences in quadrature ($\sigma_{\text{syst}}^\pm = \sqrt{(\sigma_{\text{tot}}^\pm)^2 - (\sigma_{\text{stat}}^\pm)^2}$) from secondary frozen-nuisance scan files passed via `--others`.
- **`plotLimitGrid.py` Bugs:**
  - `line 41`: `--CL` lacks `type=float`, so passing `--CL 0.90` on the CLI leaves `args.CL` as a `str`, crashing arithmetic (`1 - args.CL`) with `TypeError`.
  - `lines 138-139`: Sets `h_axis = h_proto` (respecting `--bin-method`), then immediately overwrites it on the very next line with `h_axis = plot.TH2FromTGraph2D(graphs[types[0]])`, silently discarding `--bin-method`!

---

### 3.5 `ValidateDatacards.py` & `ValidationTools.cc`

`CombineHarvester/CombineTools/scripts/ValidateDatacards.py` loads a datacard via `cb.ParseDatacard(args.cards, "", "", mass=args.mass)` and calls `ch.ValidateCards(cb, args.jsonFile, args.checkUncertOver, args.reportSigUnder, args.reportBinErrOver)` (`ValidationTools.cc:379-404`).

#### 3.5.1 All 11 Official Validation Checks (`ValidationTools.cc`)

| # | JSON Key | Scope & Threshold Defaults | Exact Check Condition | JSON Nesting & Payload |
|---|---|---|---|---|
| 1 | `uncertVarySameDirect` | Shape cards only; `type == "shape"` | `(value_u > 1 && value_d > 1) || (value_u < 1 && value_d < 1)` (`lines 25-33`) | `[syst][bin][proc] = {"value_u", "value_d"}` |
| 2 | `uncertTemplSame` | Shape cards only; `type == "shape"` | All bins of `shape_u` and `shape_d` equal within `1e-5` AND `|value_u - value_d| < 1e-5` (`lines 42-61`) | `[syst][bin][proc] = {"value_u", "value_d"}` |
| 3 | `emptySystematicShape` | Shape cards only; `type == "shape"` | `shape_u->Integral() <= 0 || shape_d->Integral() <= 0` (`lines 96-104`) | `[syst][bin][proc] = {"value_u", "value_d"}` |
| 4 | `largeNormEff` | All cards (`CheckNormEff`, default `maxNormEff = 0.1` via `--checkUncertOver`) | `|value_u - 1.0| > maxNormEff` for `lnN` or `shape` (`lines 149-165`) | `[syst][bin][proc] = {"value_u", "value_d"}` |
| 5 | `smallShapeEff` | Shape cards only; `nbins > 1`; `diff_lim = 0.001` | Normalized shapes satisfy $\max_i |h_i^u - h_i^0| < 10^{-3}$ AND $\max_i |h_i^d - h_i^0| < 10^{-3}$ (sum of absolute bin diffs / 2 or `up_diff`/`down_diff` per `lines 310-350`) | `[syst][bin][proc] = {"diff_u", "diff_d"}` |
| 6 | `smallShapeEff1bin` | Shape cards only; `nbins == 1` | Any `shape` systematic on a 1-bin histogram (`line 346`: *"consider replacing with lnN"*) | `[syst][bin][proc] = {"diff_u", "diff_d"}` |
| 7 | `emptyProcessShape` | Shape cards only | `proc->rate() <= 0` or nominal shape integral $\le 0$ (`lines 86-94`) | `[bin] = [proc, ...]` |
| 8 | `emptyBkgBin` | Shape cards only | Total background shape bin content `<= 0` for bin `i` (`lines 176-190`) | `[bin] = [bin_idx, ...]` |
| 9 | `binErrorIsNotSumw2` | Shape cards only | `GetBinErrorOption() != kNormal`, OR `GetSumw2N() == 0`, OR `HistErrorsAreSqrtN(shape, rate)` (`lines 193-282`) | `[bin][proc] = "BinErrorOption=..." \| "NoSumw2Defined" \| "BinErrorIsSqrtN"` |
| 10 | `largeBinError` | Shape cards only; default `0.5` (`--reportBinErrOver`) | Total background bin has `content > 0 && error / content > thresh` (`lines 283-295`) | `[bin] = [bin_idx, ...]` |
| 11 | `smallSignalProc` | All cards; default `0.001` (`--reportSigUnder`) | Signal process contributes `< thresh` fraction of total signal yield in bin (`lines 360-377`) | `[bin][proc] = {"sigrate_tot", "procrate"}` |

#### 3.5.2 Bugs & Silent Gaps in `ValidateDatacards.py` / `ValidationTools.cc`

1. **3-level vs. 2-level printing bug (`ValidateDatacards.py:133`):** `smallShapeEff1bin` has a 3-level JSON schema (`[syst][bin][proc]`), identically to `smallShapeEff`, yet line 133 passes it to `print_process_info()` (which expects 2-level `[bin][proc]`, like `smallSignalProc`) instead of `print_uncertainty()`—reporting wrong counts and dumping raw nested dicts to stdout.
2. **`CheckNormEff` ignores `value_d` (`ValidationTools.cc:158-163`):** Only checks `value_u` (`> 1 + maxNormEff` or `< 1 - maxNormEff`) and **never inspects `value_d()`**—so an asymmetric `lnN 0.1/1.05` (a massive $-90\%$ downward effect) passes undetected!
3. **Blind to `shapeN`/`shapeN2`/`shapeU` and same-sided asymmetric `lnN`:** `ValidateShapeUncertaintyDirection` only checks `sys->type() == "shape"`—missing `shapeN`, `shapeN2`, `shapeU`, and asymmetric `lnN 1.10/1.20` (which makes the NLL non-convex!).
4. **All-or-nothing `is_shape_card` gate (`ValidationTools.cc:382-388`):** If *any single* process in a multi-channel card is parametric (`proc->pdf()` or `!proc->shape()`), `is_shape_card` flips to `0` and **skips all shape checks (checks 1, 2, 3, 5, 6, 7, 8, 9, 10) across every histogram channel in the entire datacard!**
5. **Memory leak & unit-weight false positive in `HistErrorsAreSqrtN` (`ValidationTools.cc:193-216`):** Clones `TH1*` on the heap (`hist_norm->Clone()`) and returns without `delete` (leaking memory on every process), AND flags genuine unweighted unit-weight MC (where $\sqrt{\sum w_i^2} = \sqrt{N}$ legitimately!) as `"BinErrorIsSqrtN"`.
6. **Always exits with code `0`:** `ValidateDatacards.py` never returns a non-zero exit code on errors, making CI integration require custom JSON parsing.
7. **Inherited `CombineHarvester::ParseDatacard` parser bugs (`CombineHarvester_Datacards.cc`):**
   - **Silently drops `gmN` lines (`line 495`):** Because a `gmN` row has an extra column (`name gmN N val1 val2 ...`), `words[i].size() - 1 == words[r].size()` is `false`, so every `gmN` nuisance is silently skipped!
   - **Ignores wildcard `autoMCStats` patterns other than literal `*` (`lines 475-483`):** Patterns like `CR_* autoMCStats 10` are stored literally under key `"CR_*"` and never matched to bins.
   - **Prepending card directory to absolute paths:** `ParseDatacard` blindly prepends the datacard's directory to shape file paths even when they start with `/`.

---

### 3.6 `CombineHarvester` C++ / `cppyy` Programmatic Datacard API

Beyond CLI wrappers, CombineHarvester's primary design goal (detailed in `docs/Main.md`, `docs/PythonInterface.md`, `interface/CombineHarvester.h`, `src/CombineHarvester*.cc`, and `python/ch.py`) is treating a statistical model as an **in-memory relational table** of four object collections:

- `obs_` (`std::vector<std::shared_ptr<Observation>>`): Observed data per category/bin (yield + `TH1` or `RooAbsData`).
- `procs_` (`std::vector<std::shared_ptr<Process>>`): Signal/background templates per `(bin, process)` with rich metadata tags (`analysis`, `era`, `channel`, `bin_id`, `bin`, `process`, `mass`, `signal`, plus free-form `attr` key-value map).
- `systs_` (`std::vector<std::shared_ptr<Systematic>>`): Individual `(bin, process, syst_name)` cells (`lnN`, `lnU`, `shape`, `shapeN`, `shapeU`, `gmN`) storing `value_u`, `value_d`, `scale`, `asymm`, and up/down `TH1` or `RooDataHist`.
- `params_` (`std::map<std::string, std::shared_ptr<Parameter>>`): Shared nuisance parameter state (`val`, `err_u`, `err_d`, `range_u`, `range_d`, `frozen`, linked `RooRealVar` pointers), plus `auto_stats_settings_`, `post_lines_` (verbatim directives like `rateParam`, `param`, `group`), and `wspaces_` (`RooWorkspace`s).

#### 3.6.1 Core Programmatic Workflows

1. **Shallow vs. Deep Views (`cp()` vs. `deep()`):**
   - `cb.cp()` copies the `std::vector<std::shared_ptr<...>>` containers while **sharing pointers** to the underlying `Observation`/`Process`/`Systematic`/`Parameter` objects. Chaining filters (`.bin(...)`, `.bin_id(...)`, `.process(...)`, `.process_rgx(...)`, `.era(...)`, `.channel(...)`, `.mass(...)`, `.signals()`, `.backgrounds()`, `.syst_name(...)`, `.syst_type(...)`, `.attr(...)`, `.FilterAll(...)`, `.FilterObs(...)`, `.FilterProcs(...)`, `.FilterSysts(...)`) narrows the view in-place; calling mutators like `.ForEachProc(...)` or `.ForEachSyst(...)` mutates the original objects in the parent `CombineHarvester`.
   - `cb.deep()` (`CombineHarvester.cc:88-170`) clones all objects and workspaces—**but has two latent bugs:** (a) it **omits copying `auto_stats_settings_`**, silently stripping all `autoMCStats` directives from deep copies; and (b) its parameter copy loop accesses `params_[name]` via `operator[]` on the source map in certain paths, inserting null `shared_ptr` entries.
2. **Card Construction & Systematic Mapping:**
   - `AddObservations(masses, analyses, eras, channels, bins)` + `AddProcesses(..., procs, is_signal)` populates the relational skeleton.
   - `AddSyst(target, name, type, SystMap<...>::init(...))` attaches systematics declaratively via multi-key lookup tables (`SystMap`, `SystMapAsymm`, `SystMapFunc` in `interface/Systematics.h`). In the `cppyy` Python wrapper (`python/ch.py`), `ch.SystMap` strictly enforces `float` values and rejects Python `int`s (raising a `TypeError` unless passed `1.0` instead of `1`), and carries explicit workarounds for ROOT issue `#10680` (`cppyy` template resolution quirks).
   - `ExtractShapes(rootfile, nominal_pattern, syst_pattern)` substitutes `$PROCESS`, `$CHANNEL`, `$BIN`, `$MASS`, `$SYSTEMATIC`, `$ERA`, `$ANALYSIS` to load `TH1` templates, computes integral ratios `value_u = integral(Up)/integral(Nom)` and `value_d = integral(Down)/integral(Nom)`, and normalizes stored shapes to unit integral (preserving total yield in `Process::rate()`). `ExtractPdfs` / `ExtractData` do the same for `RooWorkspace` parametric shapes.
3. **Histogram Operations (`VariableRebin`, `ZeroBins`, `AutoRebin`):**
   - `VariableRebin(edges)` rebins all shapes/data in a view; `ZeroBins(min_val)` clamps negative/zero bins.
   - **`AutoRebin` (`src/AutoRebin.cc:1-352`):** Iteratively merges adjacent bins of the total background histogram in each category until all bins satisfy `content > bin_threshold` (default `0.0`) and fractional MC uncertainty $\sigma_b / y_b \le \text{bin\_uncert\_fraction}$ (default `0.9`), operating in three modes:
     - **Mode 0:** Starts from the bin with maximum fractional uncertainty (`GetMaximumFracUncertBin`) and greedily merges left or right to minimize the resulting fractional uncertainty.
     - **Mode 1:** Scans monotonically from low-x to high-x (or high-x to low-x depending on direction), merging adjacent bins until threshold is satisfied.
     - **Mode 2:** Recursive search testing left/right merge branches.
     - *Bugs:* `AutoRebin.cc` leaks heap-allocated `TH1F*` clones inside `FindNewBinning` recursion (`Rebin(..., new_bins)` returns raw `TH1*` never deleted in several paths) and performs unchecked division by `content` (`err / content`) when `bin_threshold == 0` and a bin has zero yield.
4. **Bin-by-Bin MC Stat Uncertainties (`BinByBinFactory`, `src/BinByBin.cc:1-206`):**
   - Legacy precursor to `autoMCStats`, still used when fine-grained per-process control or variance merging is wanted:
   - `MergeBinErrors(cb)` (`lines 22-103`): In each bin $i$, sorts background processes by increasing bin error $\sigma_{p,i}$, sums variances of the smallest contributors up to fraction `merge_threshold` (default `0.5`) of the total bin variance $\sum_p \sigma_{p,i}^2$, zeroes those contributors' bin errors, and absorbs their variance in quadrature into the dominant kept process—conserving total bin MC variance while drastically reducing NP count.
   - `AddBinByBin(src, dest)` (`lines 105-200`): Creates one `shape` systematic per `(bin, process, bin_index)` where $\sigma_{p,i} / y_{p,i} > \text{bbb\_threshold}$ (or fixed `fix_norm`), optionally computing Garwood Poisson intervals (`SetPoissonErrors(true)`) for zero-content MC bins (`SetAddThreshold`).
5. **Category/Systematic Copying & Splitting (`CopyTools.h`, `CardWriter.cc`):**
   - `CloneObs`, `CloneProcs`, `CloneSysts`, `CloneProcsAndSysts` duplicate categories/processes with lambda transforms.
   - `SplitSyst(cb, syst_in, syst_out, val)` (`CopyTools.h:114-119`): Splits a systematic into a correlated and decorrelated part by scaling `value_u`—**but forgets to scale `value_d` for asymmetric systematics AND forgets to call `CreateParameterIfEmpty(syst_out)`!**
   - `CardWriter` (`src/CardWriter.cc:1-182`): Renders template paths (`$TAG/$MASS/$ANALYSIS_$CHANNEL_$BINID_$ERA.txt`) into datacards + shape ROOT files, supporting transparent gzip compression (`.txt.gz`) via `zstr` and `WriteDatacard(txt, root)`.
   - `SetAutoMCStats(cb, thresh, include_sig, hist_mode)` and `SetGroup(group_name, patterns)` emit `autoMCStats` and `group = ...` directives at the bottom of written datacards (`CombineHarvester_Datacards.cc:1357-1363`).

---

## 4. Consolidated Catalog of Physicist-Authored Bugs, Traps, and Numerical Pitfalls

| Severity | Location (File:Line) | Defect / Trap | Impact on Analysis Results or UX |
|---|---|---|---|
| **Critical (Silent Wrong Physics)** | `CombineHarvester/CombineTools/bin/PostFitShapesFromWorkspace.cpp:155,163` | `--freeze PARAM=VAL` clamps parameters during `fit.randomizePars()` without computing Schur-complement conditional covariance $\Sigma_{AA\|B}$. | Overestimates post-fit uncertainty bands whenever frozen parameters correlate with floating nuisances. |
| **Critical (Silent Wrong Physics)** | `combine_v11_1_0/src/MultiDimFit.cc:540-555` | `MultiDimFit::doImpact` lacks `doSingles`'s zero-error fallback (`0.001 * maxError`). | When Minos fails silently (`loErr=hiErr=0`), `doImpact` refits at $\{\hat{\theta},\hat{\theta}\}$ and reports **0.0 impact** with no error! |
| **Critical (Silent Wrong Math)** | `combine_v11_1_0/python/calculate_pulls.py:24-28` | `compat()` has 3 simultaneous algebraic bugs (`1.0 / sx0 * sx0 == 1.0`, missing $1/\sigma_x^2$ on $x$, squaring variance `sxo`). | `--pullDef compatAsym` in `plotImpacts.py` and `diffNuisances.py` produces mathematically nonsensical numbers. |
| **Critical (Silent Data Loss)** | `combine_v11_1_0/python/tool_base/Impacts.py:247-276` & `utils.py:123-126` | Failed conditional refit skips `commitPoint`; `get_singles_results` returns `None`; `Impacts.py` omits the NP from `impacts.json` and exits `0`. | Highest-impact (hardest-to-converge) nuisances can silently vanish from impact plots unless the user greps stdout for `"Missing inputs:"`. |
| **Critical (Silent Data Loss)** | `combine_v11_1_0/python/tool_base/LimitGrids.py:131-149` | `AsymptoticGrid` appends `xvals`/`yvals` ONLY inside the `obs` (`quantileExpected ≈ -1`) branch. | Running `AsymptoticGrid` with `--run blind` or `--run expected` yields empty or corrupted `TGraph2D`s. |
| **Critical (Silent Validation Bypass)** | `CombineHarvester/CombineTools/src/ValidationTools.cc:158-163, 382-388` | `CheckNormEff` never checks `value_d()`; a single parametric process sets `is_shape_card = 0`, skipping all 9 shape checks globally; `ParseDatacard` silently drops all `gmN` lines (`CombineHarvester_Datacards.cc:495`). | Severe datacard defects pass `ValidateDatacards.py` cleanly with exit code `0`. |
| **High (Estimator Mismatch)** | `CombineHarvester/CombineTools/src/CombineHarvester_Evaluate.cc:177-184` vs `261-269` & `FitDiagnostics.cc` | 1D `GetShapeWithUncertainty` uses sample-mean-centered RMS ($\div N$, `float` accumulator), while 2D `Get2DShapeWithUncertainty`, scalar `GetUncertainty`, and `FitDiagnostics` use nominal-centered RMS. | 1D post-fit errors disagree with `FitDiagnostics` and with `PostFitShapesFromWorkspace`'s own scalar/2D yields when distributions are skewed (Jensen bias). |
| **High (Broken Migration)** | `combine_v11_1_0/python/tool_base/CombineToolBase.py:245,380` & `crab.py:13-17` | Migration from CH turned `/` into `.` (`HiggsAnalysis.CombinedLimit/...`) and omitted CRAB/job-prefix assets. | `--job-mode crab3` and named `--prefix-file` crash immediately with `FileNotFoundError` in Combine `v11.1.0`. |
| **High (Hard Crash)** | `combine_v11_1_0/python/tool_base/opts.py:3-12` | All 8 `--opts` presets use Combine `v6`/`v7` removed CLI flags (`--minimizerStrategy`, `--noMCbonly`, etc.). | Every `--opts` preset crashes `combine v11.1.0`. |
| **High (Batch Race Condition)** | `combine_v11_1_0/python/tool_base/LimitGrids.py:677-705` | `HybridNewGrid --from-asymptotic --output` queues `hadd` and dependent `combine --grid` jobs in one `flush_queue()`. | Fails under `--parallel > 1` or any batch scheduler because `combine` starts before `hadd` finishes. |
| **High (Memory Safety)** | `combine_v11_1_0/python/util/plotting.py:768` | `LimitBandTGraphFromJSON` passes 1-element `array("d", [0])` for `exl`/`exh` to `TGraphAsymmErrors(n, ...)`. | C++ out-of-bounds read inside ROOT whenever `n > 1`. |
| **High (Silent Incorrect Output)** | `combine_v11_1_0/python/tool_base/ImpactsFromScans.py:135-137, 209` | Hardcoded Run-2 Higgs fudge factors (`* 0.89`, `* 1.2`) and bug testing `ci_21 < 0` in `cij_10`. | Silently corrupts covariance/impact extraction if reused on any analysis outside the specific Run-2 combination. |
| **High (Broken Code Paths)** | `combine_v11_1_0/python/tool_base/TaylorExpand.py`, `LimitGrids.py`, `Output.py` | `TaylorExpand`: 3 Python-3 crashes (float `/`, text-mode `pickle`, unencoded `str` in `sha1`); `HybridNewGrid FC: true`: interpolates Python lists into shell strings; `CollectLimits --toys`: `KeyError: 'obs'` on `iToy==0`. | Instant crashes on advertised modes. |
| **Medium (Plotting Defects)** | `plotImpacts.py:204,220,266,478`, `plotting.py:462,1362`, `plotLimitGrid.py:41,139` | `plotImpacts.py` ignores computed `min_pull/max_pull` (hardcodes `[-2.9, 2.9]`), crashes `--summary` for `<10` NPs, mis-normalizes Gaussian by $50/49$; `DrawCMSLogo` uses `/` instead of `//`; `plotLimitGrid.py` drops `--bin-method` and lacks `type=float` on `--CL`. | Clipped pulls, misaligned CMS logos, crashed plots on small cards or non-default CL. |
| **Medium (Performance Waste)** | `Impacts.py:219`, `PostFitShapesFromWorkspace.cpp:322-415`, `CombineHarvester_Evaluate.cc:350` | `Impacts --doFits` fits all constraints in Python then discards results; `PostFitShapesFromWorkspace` runs independent 500-toy loops per process+total, recomputes covariance inside `GetRateCorrelation`, and writes `covar/correl` $O(N_{\text{bins}}^2)$ times inside the bin loop. | 2×–10× unnecessary runtime and bloated ROOT files with duplicate cycles. |
| **Medium (Silent Flag Drop)** | `CombineToolBase.py:197,273-324`, `T2W.py:88`, `EnhancedCombine.py:164,217` | Slurm silently drops `--pre-cmd` (2-space indent); Condor ignores `--job-dir`/`--prefix-file` and limits retries to `3` despite comment saying `5`; `T2W` uses bash-only `&>` (piping stderr warnings into datacards!); `EnhancedCombine` drops non-numeric-dir cards if any numeric-dir card exists; `bisect_left` crashes on exact mass tie in Python 3. | Fragile automation and silently corrupted combined datacards. |
| **Medium (API Mutability Traps)** | `CombineHarvester.cc:88`, `CopyTools.h:114`, `AutoRebin.cc`, `ValidationTools.cc:193` | `deep()` drops `autoMCStats`; `SplitSyst()` ignores `value_d` and omits parameter creation; `AutoRebin` and `HistErrorsAreSqrtN` leak `TH1*` clones; `ValidateDatacards.py:133` formats `smallShapeEff1bin` with wrong printer. | Subtle bugs in programmatic datacard pipelines. |

---

## 5. UX Lessons for `combine-fit` & Baseline `v0.3.2` Capability-Gap Matrix

### 5.1 Band-Aids Over Combine vs. Interoperability Contracts Worth Keeping

A central takeaway from auditing both repositories is that **roughly 70% of `combineTool.py` exists strictly as a workaround for Combine's architectural constraints**, not because physicists *want* multi-step CLI choreography:

| Category | Combine / CombineHarvester Workflow | Verdict for Modern Architecture | Rationale |
|---|---|---|---|
| **Pure Band-Aids (Supersede Natively)** | 3-stage `combineTool.py -M Impacts` (`--doInitialFit` → `--doFits` → `-o impacts.json`) + separate `plotImpacts.py` | **Supersede with single-command native parallel execution** | The 3-stage split exists solely because `combine` is single-threaded and slow; running all NPs in-process via thread parallelism (`rayon`) eliminates hundreds of intermediate `higgsCombine_paramFit_*.root` files, eliminates the silent missing-NP failure mode, and avoids `prefit_from_workspace` recomputation. |
| **Pure Band-Aids (Supersede Natively)** | `combineTool.py -M T2W` + `text2workspace.py` | **Supersede (direct datacard consumption)** | `T2W` exists only because `combine` requires compiling text cards into slow `RooWorkspace` ROOT blobs before fitting. |
| **Pure Band-Aids (Supersede Natively)** | `EnhancedCombine` fan-out (`-m 100:200:10`, `-d cards/*.txt`) + `CollectLimits` / `CollectGoodnessOfFit` | **Supersede with native multi-card / multi-mass CLI & direct JSON emission** | Running `combine` $N$ times and scraping `limit` `TTree`s with `CollectLimits` is pure glue; native multi-card commands (like `combine-fit limits cards/*.txt --json limits.json`) avoid both the glue and the `AsymptoticGrid` blind-mode / `CollectLimits --toys` bugs. |
| **Pure Band-Aids (Supersede Natively)** | `CombineToolBase` batch templates (`lxbatch`, `SGE`, `crab3`, fragile `condor`/`slurm`) | **Do not replicate legacy Grid/CRAB wrappers** | Fast native asymptotic/likelihood fits rarely need batch splitting at all; for genuinely massive toy grids (`HybridNew` / multi-thousand GoF toys), clean composable CLI slicing (`--seed`, `--toys`, JSON/ROOT merge) beats fragile hardcoded HTCondor/CRAB templates. |
| **Pure Band-Aids (Supersede Natively)** | `plot*.py` + `plotting.py` (PyROOT canvas gymnastics, `eval()`, `DrawCMSLogo` bugs) | **Supersede with native vector rendering (SVG/PDF/PNG)** | Eliminates ROOT/PyROOT dependency, fixes clipped pull axes (`[-2.9, 2.9]`), C++ out-of-bounds `TGraphAsymmErrors` reads, and `compatAsym` algebraic bugs. |
| **Interoperability Contracts (Preserve / Match)** | **`impacts.json`** (`POIs`, `method`, `params` with `prefit`, `fit`, `<poi>`, `impact_<poi>`, `type`, `groups`) | **Preserve schema verbatim** | Widely consumed by CMS plotting/review scripts, `plotImpacts.py`, `ImpactsTable`, and PAG approval tools. Preserving exact `[lo, best, hi]` ordering (with `<poi>[0]` $= \hat{\mu}(\theta^-)$ and `<poi>[2]` $= \hat{\mu}(\theta^+)$) guarantees drop-in compatibility. |
| **Interoperability Contracts (Preserve / Match)** | **`validation.json`** (11 `ValidationTools.cc` keys & nesting) | **Preserve official JSON mode + augment with stricter checks** | CMS HIG/SUSY/EXO PAG pre-approval pipelines parse `validation.json` automatically. Supporting an `--official-json` compatibility output alongside stricter checks (catching `value_d`, same-sided `lnN`, `gmN`, non-zero exit codes) gives both drop-in compliance and real safety. |
| **Interoperability Contracts (Preserve / Match)** | **`limits.json`** (`{mass: {exp-2, exp-1, exp0, exp+1, exp+2, obs}}`) & **`gof.json`** (`{mass: {obs, toy, p}}`) | **High interoperability value** | Simple, self-contained JSON schemas already understood by CMS downstream scripts (`plotLimits.py`, `plotGof.py`, HEPData converters). |
| **Interoperability Contracts (Preserve / Match)** | **`PostFitShapesFromWorkspace` ROOT layout** (`<bin>_prefit`/`<bin>_postfit` with physical bin edges + `data_obs`, `<proc>`, `TotalBkg`, `TotalSig`, `TotalProcs`) | **High interoperability value (alongside `fitDiagnostics.root`)** | Almost every CMS analysis has existing matplotlib/mplhep/ROOT plotting macros that read either `fitDiagnostics.root` (`shapes_prefit/fit_b/fit_s`) OR `PostFitShapesFromWorkspace` (`<bin>_prefit/<bin>_postfit` with real physical x-axis binning). Crucially, computing post-fit uncertainties with **one shared correlated covariance draw** (or exact linear propagation) AND **exact Schur-complement conditioning** when freezing parameters fixes both `PostFitShapesFromWorkspace`'s and `FitDiagnostics`'s defects. |
| **High-Value Domain Capabilities (Not Band-Aids)** | **Programmatic datacard manipulation** (`CombineHarvester` filtering, pruning, `AutoRebin`, `BinByBinFactory`, merging/splitting systematics, card writing) | **Real ecosystem gap** | Analysts genuinely need clean programmatic tools to inspect, filter, rebin, merge, prune, and write datacards without hand-editing text files or fighting `cppyy`/CMSSW builds. |

### 5.2 Capability-Gap Matrix vs. `combine-fit` `v0.3.2`

Status definitions relative to `combine-fit` `v0.3.2` (verified against `combine_fit_baseline.md`):
- **`Covered`**: Full equivalent capability already exists natively in `combine-fit` `v0.3.2`.
- **`Partial`**: Core workflow exists, but specific sub-modes, options, or output contracts differ or are not yet present.
- **`Missing`**: Not present in `combine-fit` `v0.3.2`.
- **`Intentionally Divergent`**: Deliberately replaces a Combine/CombineHarvester quirk, bug, or architectural band-aid with a cleaner/sounder design.

| Ecosystem Capability (Combine `v11.1.0` / CH `v4.0.0`) | `combine-fit` `v0.3.2` Status | Concrete Baseline Comparison (`v0.3.2`) |
|---|---|---|
| **3-stage `combineTool.py -M Impacts` + `impacts.json` + `plotImpacts.py`** | **Covered** *(and Intentionally Divergent on UX)* | `combine-fit impacts card.txt --out impacts/ [--expected]` computes exact 68% profile-likelihood intervals and refitted `r` at both endpoints in a single parallel command, writing the compatible `impacts.json` schema and native vector `impacts.pdf` (no 3-stage choreography, no silent dropped NPs, no `[-2.9, 2.9]` clipping). *Minor gap:* multi-POI, `--approx hesse\|robust` fast mode, `--named`/`--exclude` regexes, `--translate`, `--checkboxes`, `--summary` page, `diffPullAsym` overlay. |
| **`ValidateDatacards.py` (`ValidationTools.cc` 11 checks + `validation.json`)** | **Covered** *(superset)* | `combine-fit validate card.txt --official-json validation.json` reproduces all 11 official checks and exact JSON formatting (`nlohmann::json` key order/indentation/`null`), plus layer-2 parser/structural error checking and layer-3 `lint` (same-sided `lnN`, extreme factors, empty/high-error MC bins) with proper exit code `1` on errors. |
| **`EnhancedCombine` multi-card AsymptoticLimits + `CollectLimits` (`limits.json`)** | **Partial** | `combine-fit limits cards/*.txt --json limits.json [--blind]` natively fans out across cards in parallel and writes JSON; `combine-fit combine -M AsymptoticLimits` writes exact `higgsCombine*.root`. *Gaps:* `CollectLimits` ROOT-merging CLI (`-M CollectLimits`), `--toys` collection, exact `CollectLimits` `{mass: {exp0, ...}}` key schema verification for `plotLimits.py`, `--boundlist`, `--fromfile`, `--split-points`. |
| **`plotLimits.py` (1D Brazil bands) & `plotLimitGrid.py` (2D exclusion map)** | **Covered** *(Intentionally Divergent on inputs)* | `combine-fit plot-limits limits.json --xsec xsec.csv --out limit_map.pdf` (2D viridis map + Delaunay contours) and `--bands --out bands.pdf` (1D bands) render native SVG/PDF/PNG without ROOT. *Gap:* reading `TGraph2D` ROOT grids from `AsymptoticGrid`/`HybridNewGrid`, `--ratio-to` multi-curve overlays. |
| **`FitDiagnostics --saveShapes --saveWithUncertainties` + pre/post-fit stacks** | **Covered** *(Partial on RooFit objects)* | `combine-fit diagnostics` computes both linear-propagated and `--toys N` pre/post-fit yields/uncertainties (including exact Gamma/Uniform prior sampling and `CMSHistErrorPropagator` analytic/toy propagation), per-bin z-scores, saturated $\chi^2$, CSV/JSON, and stacked plots via `groups.toml`. `combine-fit combine -M FitDiagnostics` writes `fitDiagnostics.root` (`shapes_*`, `tree_*`). *Gaps:* `RooFitResult` (`fit_b`/`fit_s`), `norm_*` `RooArgSet`s, `--saveOverallShapes` (`overall_total_covar`), parametric PDFs. |
| **`PostFitShapesFromWorkspace` (physical-binning ROOT export + external fit result + process covariance)** | **Partial** | `combine-fit diagnostics` preserves original physical binning internally and in stacks/JSON/CSV, and avoids `CMS_th1x` padding and `PostFitShapesFromWorkspace`'s independent-loop / `--freeze` covariance traps. *Gaps:* exporting a `PostFitShapesFromWorkspace`-layout ROOT file (`<bin>_prefit`/`<bin>_postfit` with `TH1F data_obs`, `TotalBkg`, `TotalSig`, `TotalProcs`, `covar`/`correl`), reading arbitrary external `RooWorkspace` + `RooFitResult` inputs, 2D shape export (`PostFit2DShapesFromWorkspace`). |
| **`GoodnessOfFit` + `CollectGoodnessOfFit` + `plotGof.py`** | **Partial** | `combine-fit combine -M GoodnessOfFit --algo saturated [-t N --toysFrequentist]` runs saturated GoF toys natively; `combine-fit diagnostics` computes saturated $\chi^2$ and analytical per-bin z-scores. *Gaps:* KS and AD statistics, `gof.json` export / `CollectGoodnessOfFit` aggregator, GoF toy-distribution histogram plotting (`plotGof.py`). |
| **`MultiDimFit --algo grid` + `plot1DScan.py` (with `--breakdown`)** | **Partial** | `combine-fit combine -M MultiDimFit --algo grid` runs 1D scans of `r` and writes `higgsCombine*.root`. *Gaps:* multi-POI scans (`-P`), `plot1DScan.py`-style $2\Delta\text{NLL}$ curve plotting with spline $1\sigma$/$2\sigma$ crossings and `--breakdown` uncertainty splitting. |
| **`AsymptoticGrid` & `HybridNewGrid` (2D POI grids & adaptive toy orchestration)** | **Missing** | Neither `-M HybridNew` (frequentist CLs toys / `RooStats::HypoTestResult`), nor multi-POI grid orchestration (`AsymptoticGrid`/`HybridNewGrid`), nor adaptive toy stopping / zip caching exists in `v0.3.2`. |
| **`combineTool.py -M T2W`, `PrintWorkspace`, `ModifyDataSet`** | **Intentionally Divergent / Missing** | Direct datacard loading makes `T2W` unnecessary for counting/histogram cards. `RooWorkspace` input reading (`-w ws.root`) is only partially used for validation (`hep-root` inspection) and not yet supported for fitting/inspection/editing. |
| **`CombineHarvester` C++/Python programmatic datacard authoring & manipulation (`AutoRebin`, `BinByBinFactory`, `CopyTools`, `CardWriter`, pruning, `combineCards.py`)** | **Missing** | `combine-fit` is currently a read-and-fit/validate/plot engine (`src/datacard.rs` reads cards; no card-writing, card-combining, programmatic systematic/process filtering/cloning, `AutoRebin`, or `BinByBinFactory` API). |
| **Diagnostics niche tools (`FastScan`, `TaylorExpand`, `ImpactsFromScans`, `CovMatrix`, `PrintFit`)** | **Partial / Intentionally Divergent** | `combine-fit fit` directly prints formatted fit tables, Hessian eigenvalues, weakest directions, and multi-start minima (`--starts N`), superseding much of `PrintFit` and `FastScan` for debugging. `TaylorExpand` (polynomial NLL surrogate export) and `ImpactsFromScans` are **Missing** (niche EFT/combination tools). |
| **Batch / Grid job submission (`--job-mode condor/slurm/lxbatch/SGE/crab3`)** | **Intentionally Divergent** | Fast compiled Rust execution (~sub-second for 456-bin cards) + `rayon` thread parallelism removes the need for batch submission on typical asymptotic/diagnostic/impact workloads. |

---

## Appendix: Source Files Audited Verbatim

- **CMS Combine `v11.1.0` & `main` (`HiggsAnalysis/CombinedLimit`):**
  - `scripts/combineTool.py`, `scripts/plotImpacts.py`, `scripts/plotLimits.py`, `scripts/plot1DScan.py`, `scripts/plotGof.py` (`v11.1.0` & `main`), `scripts/plotLimitGrid.py`, `scripts/plotBSMxsBRLimit.py` (`v11.1.0` & `main`), `scripts/pruneUncerts.py`, `scripts/commentUncerts.py`
  - `python/tool_base/{CombineToolBase, EnhancedCombine, Impacts, ImpactsFromScans, LimitGrids, Output, T2W, Workspace, CovMatrix, FastScan, TaylorExpand, crab, opts, rounding, utils}.py` (`v11.1.0` & `main` diff verified)
  - `python/calculate_pulls.py`, `python/util/plotting.py`
  - `src/MultiDimFit.cc` (`doSingles`, `doImpact`, `doGrid`), `src/FitDiagnostics.cc` (shape/norm/uncertainty/sampler implementation)
  - `docs/part3/{nonstandard.md, runningthetool.md, validation.md}`, `docs/tutorial2026/standardflow.md`, `releases_v8_to_v11.md`
- **CombineHarvester `v4.0.0` (`CombineHarvester/CombineTools`):**
  - `README.md`, `CombineTools/BuildFile.xml`, `CombineTools/bin/BuildFile.xml`
  - `CombineTools/python/combine/{Impacts.py, CovMatrix.py}` (plus full diff vs Combine `v11.1.0` `tool_base/`), `CombineTools/python/{ch.py, maketable.py}`
  - `CombineTools/scripts/ValidateDatacards.py`
  - `CombineTools/bin/{PostFitShapesFromWorkspace.cpp, PostFit2DShapesFromWorkspace.cpp, ImpactsTable.cpp, YieldTable.cpp, PrintPulls.cpp, NuisanceSummary.cpp}`
  - `CombineTools/interface/{CombineHarvester.h, Parameter.h, ValidationTools.h, CopyTools.h, Systematics.h}`
  - `CombineTools/src/{CombineHarvester.cc, CombineHarvester_Creation.cc, CombineHarvester_Datacards.cc, CombineHarvester_Evaluate.cc, CombineHarvester_Filters.cc, ParseCombineWorkspace.cc, Parameter.cc, Utilities.cc, ValidationTools.cc, AutoRebin.cc, BinByBin.cc, CardWriter.cc, CopyTools.cc}`
  - `docs/{Main.md, PythonInterface.md, Limits.md, HybridNewGrid.md, PostFitShapesFromWorkspace.md}`
- **Baseline Reference:** `combine_fit_baseline.md` (`combine-fit` `v0.3.2`)
