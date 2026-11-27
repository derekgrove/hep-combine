# cardfit

Read a CMS Combine datacard and get everything a counting analysis needs from it, with every step visible:
the fit, pulls, pre- and post-fit yields with uncertainties, impacts, per-bin z-scores, CLs upper limits,
significances, and the plots. It builds the same likelihood Combine builds, and its limits and significances
follow Combine's AsymptoticLimits and Significance. A 456-bin card fits in under a second. There is no ROOT or
Combine installation: the shapes files are read with [`hep-root`](https://crates.io/crates/hep-root). The
repository also holds the Python reference it was validated against (`python/`), with the same commands.

```sh
cargo install cardfit
cardfit summary      card.txt
cardfit lint         card.txt                          # predicts fit trouble before any fit runs
cardfit validate     card.txt --official-json validation.json   # ValidateDatacards.py, and more
cardfit fit          card.txt --fix r=0 --starts 40    # background-only, from 41 starting points
cardfit diagnostics  card.txt --out diag/ [--toys 200] [--groups groups.toml]
cardfit impacts      card.txt --out impacts/ [--expected]
cardfit limits       cards/*.txt --json limits.json [--blind]
cardfit significance cards/*.txt [--expected]
cardfit plot-limits  limits.json --xsec xsec.csv --out limit_map.pdf          # 2D exclusion map
cardfit plot-limits  limits.json --xsec xsec.csv --bands --out bands.pdf      # 1D bands against dM
```

As a library:

```rust,no_run
fn main() -> Result<(), String> {
    // The card, and its model (the shapes files are read only if the card has autoMCStats).
    let (card, model) = cardfit::load("card.txt", "120", &cardfit::print)?;
    println!("{}", card.summary());
    let background_only = [("r".to_string(), 0.0)];
    let result = cardfit::fit(&model, &background_only, None, &cardfit::print)?;
    println!("{}\n{}", result.table(None), result.weakest_directions(3, 4));
    // Every distinct minimum from 41 starting points, deepest first.
    let minima = cardfit::find_minima(&model, &background_only, 40, 1, 1.0, &cardfit::print)?;
    println!("{} minima; the deepest reached {} times", minima.len(), minima[0].starts);
    Ok(())
}
```

The Python reference: `cd python && pip install -e '.[shapes,plots]'`, then `python -m cardfit` with the same
arguments.

## Combine's own command line

`cardfit combine` takes Combine's flags and writes Combine's files, so scripts need no changes (make a link named
`combine` to the program and it answers to that name):

```sh
ln -s "$(which cardfit)" combine
./combine -M AsymptoticLimits card.txt -n .x -m 120          # higgsCombine.x.AsymptoticLimits.mH120.root
./combine -M Significance -t -1 --expectSignal 1 card.txt
./combine -M FitDiagnostics card.txt --saveShapes --saveWithUncertainties [--robustHesse 1]   # fitDiagnostics.root
./combine -M MultiDimFit --algo singles|grid card.txt
./combine -M GoodnessOfFit --algo saturated card.txt [-t 500 --toysFrequentist]
```

The files are real ROOT files, written uncompressed without ROOT by `hep-root`'s writer, and read by ROOT and uproot.
A flag it does not know stops the run. Not yet: `-M HybridNew` and the other toy-based methods, KS and AD, negative r,
physics models (`-P`), RooWorkspace input.

**What the files hold.** A `higgsCombine*.root` file holds an empty `toys` directory and the `limit` tree, as
Combine's does when it saves no toys. `fitDiagnostics<name>.root` is laid out as Combine's, in its order:

- with `--saveShapes`, `shapes_prefit`, `shapes_fit_b` and `shapes_fit_s` (a skipped fit has none), one directory
  per channel, in Combine's order, holding `data` (a `TGraphAsymmErrors`: the observed counts at the bin centres,
  with ROOT's Poisson errors, titled after the channel's first process as Combine's is), each process (`TH1F`, in
  the order of Combine's normalisation names), `total`, `total_signal` and `total_background` (each only when the
  channel has such a process) and `total_covar` (`TH2F`: the covariance of the total's bins). Without
  `--saveWithUncertainties` the errors and `total_covar` are 0, as Combine's. A channel of histograms has the bins
  of the widest channel; the extra bins hold 0, or, without autoMCStats, 1e-9 of each process's rate, as
  Combine's do. A process of rate 0 is not there (text2workspace leaves it out), and neither are the systematics
  that then act on nothing. A card without a `shapes` line has empty directories, as Combine's has with
  `--forceRecreateNLL` (without it Combine stops on such a card); the run says so, and that a line
  `shapes * * FAKE` makes each channel a shape of one bin;
- `tree_fit_sb`, `tree_fit_b` and `tree_prefit`: the fit's status, r and its errors, `nll_min` (and `nll_nll0`),
  then every global observable (`<name>_In`, none for `lnU` or `shapeU`), then every nuisance, the card's lines in order and
  then the autoMCStats parameters. `tree_prefit` holds the starting values (a gmN's N + 1). A skipped fit's tree
  holds Combine's placeholders: status -1, -999 in every nuisance. `rErr` is the error Minuit gives a parameter
  with a range (`Int2extError`), also where the fit ends on r = 0: it is neither the Hessian's error nor half the
  interval.

What Combine writes and cardfit does not:

- the RooFit objects: `fit_b` and `fit_s` (`RooFitResult`), `nuisances_prefit`, and with `--saveNormalizations`
  (accepted, and writes nothing) `norm_prefit`, `norm_fit_b` and `norm_fit_s` (`RooArgSet`), and the
  `ProcessID0` that comes with them;
- `shapes_*/overall_total_covar` (`--saveOverallShapes`, refused);
- the saved toys: Combine's `toys` directory holds `toy_asimov` (with `-t -1 --saveToys`) or `toy_<n>` and
  `toy_<n>_snapshot` (with `-t N --saveToys`), a `RooDataSet` and a `RooArgSet`; `--saveToys` is refused, so
  cardfit's `toys` directory is always the empty one Combine writes without it;
- in the extra bins of a channel without autoMCStats, Combine's errors (about 1e-9 of the rate's error, 7e-11 to
  3e-9 on the test cards) and their covariances (about 1e-17): cardfit writes 0 there. Inside a channel, a bin
  where a process's template is empty is raised by Combine to 1e-9 of its rate too (`CropUnderflows`), and is 0 in
  cardfit; no card checked has one;
- the statistics Combine leaves in each histogram (`fTsumw` and the three after it), which are those of how it
  filled the histogram, not of what it holds (20134.6 in one that sums to 141.9): cardfit stores those of the
  contents. The mean and RMS ROOT prints from them are the same;
- with autoMCStats, Combine's pre-fit contents are about 2e-5 off the card's rates (1.8e-5 to 3.8e-5 of a yield on
  the test cards, while its `tree_prefit` holds the starting values exactly): cardfit writes the card's.

With autoMCStats a process's MC error grows with its rate, so inflating a process can let the MC-stat parameters absorb
the data: a second minimum far from the first. `-M FitDiagnostics` looks for one and warns; `--deepest` fits from it.
Combine's fit can land in either.

## From a Combine workflow to cardfit

| Combine / framework step | cardfit |
|---|---|
| `combine -M FitDiagnostics --saveShapes --saveWithUncertainties` | `cardfit diagnostics` → `diagnostics.json` (fits, pulls, correlations, yields per process and bin) |
| `CreatePrePostCSV.C` (pre/post-fit CSV and z-score input) | `cardfit diagnostics` → `fitDiagnosticsCSV.csv`, `fitDiagnosticsCSV_zscore.txt` |
| `Zscore.x` (per-bin z-scores, saturated χ²) | `cardfit diagnostics` → `zscores.txt` |
| `PlotFitDiagnostics.x` with an FDpattern file (stacks per region group) | `cardfit diagnostics --groups groups.toml` → `stacks/prefit_*.pdf`, `stacks/fit_b_*.pdf` |
| `combineTool.py -M Impacts` + `plotImpacts.py` | `cardfit impacts` → `impacts.json` (the same format) and `impacts.pdf` |
| `combine -M AsymptoticLimits` + `combineTool.py -M CollectLimits` | `cardfit limits cards/*.txt --json limits.json` |
| `combine -M Significance [-t -1 --expectSignal 1]` | `cardfit significance [--expected]` |
| `PlotLimitJSON.C` (the exclusion map) | `cardfit plot-limits limits.json --xsec xsec.csv` |

`groups.toml` lists plot groups and process merges with the same globs as an FDpattern file:

```toml
[[group]]
name = "2L_Bronze_0J_low_RISR"
include = ["*2L_Bronze_0J_P250_R7_*", "*2L_Bronze_0J_P250_R75_*"]
exclude = ["*Btag*"]

[[merge]]                     # a process joins the first merge it matches
name = "Fakes_muHF"
include = ["*FAKES_HFMuon*"]
exclude = []
```

## What it implements

- **Datacard reading**: `bin`/`observation`, the process block, `lnN` (symmetric and asymmetric), `lnU`, `gmN`,
  shape systematics, `rateParam` (a number with an optional range, wildcards allowed, or a formula), `extArg`,
  `flatParam`, `param`, `autoMCStats`, `group`, and `shapes` lines. After the `rate` line anything else stops
  with a message naming the line, never a silent skip. Before it Combine reads only the lines that start with
  the card's own keywords and skips the rest, so a card may start with a title, as the cards `combineCards.py`
  writes do (`Combination of ...`); cardfit skips those too, but stops on a line that reads as a systematic
  there, which Combine would drop without a word.
- **Parameters** are made as Combine makes them (`ModelTools.py`). A `param` line makes its parameter, at its
  mean and within 4σ of it, or within the `[min,max]` the line gives; a `rateParam` line of the same name then
  only says what the parameter scales, and a formula can use a parameter that only a `param` line makes. Of
  several `rateParam` lines of one name, the line that sets the value and the range is the first in Combine's
  order, which goes through the (bin, process) pairs in the order the card first names them; without a range on
  that line the parameter has none.
- **The likelihood**: Poisson per bin × Gaussian constraints, with Combine's exact asymmetric log-normal
  interpolation (`CombineMathFuncs.h logKappaForX`, v10.3.1). `autoMCStats` is Barlow-Beeston-lite, with each
  bin's parameter profiled in closed form (as Combine's analytic minimiser does). Global observables are kept
  explicitly, so Asimov datasets are built as Combine builds them. The gradient is analytic. The signal
  strength `r` is kept ≥ 0, as in Combine.
- **The fit**: L-BFGS-B, then Newton steps with the Hessian (a parameter held at a bound stays there), then
  errors from its inverse. The Hessian's eigenvalues and eigenvectors are kept, so the least-constrained
  directions can be named. `--starts N` fits from N random points and lists every distinct minimum. Where a
  fit ends with a parameter on a bound (r = 0 when the data are below the background), the errors and pulls it
  prints are still the whole Hessian's, and the message says which parameter it is; the yields' uncertainties
  are computed with that parameter held there, as Minuit's covariance has it, with no variance and no
  correlation at a limit. So the signal is then 0 ± 0 and the backgrounds have the background-only fit's
  uncertainties, as in Combine.
- **Limits**: asymptotic CLs with q̃μ. The observed limit is where CLs = 0.05, using the a-posteriori Asimov
  dataset: a background-only fit to the data, with the global observables moved to it. The expected bands are
  where the Asimov profile likelihood crosses each quantile's threshold. `--blind` uses the pre-fit Asimov.
  Combine stops each search at 0.5% relative accuracy on r; cardfit solves every crossing to 1e-6.
- **Significance**: √(2ΔNLL) between r = 0 and the best fit (r ≥ 0). `--expected` uses the Asimov dataset with
  r = 1 and nominal nuisances.
- **Diagnostics**: the background-only and signal-plus-background fits, pulls, correlations, and pre/post-fit
  yields per process and bin. Uncertainties come from linear propagation (exact for small changes,
  deterministic), or from `--toys N` draws as Combine does them: post-fit from the fit's covariance, pre-fit each
  parameter from its constraint, which for a Poisson constraint (a `gmN` line, an autoMCStats parameter of one
  process) is a gamma density, wider and more skewed than the normal one linear propagation assumes, and for a
  flat nuisance (`lnU`, `shapeU`) is uniform over its range. A bin's autoMCStats parameter is drawn with the
  others, as in the one normal draw Combine makes of all its fit's parameters, and in every draw the bin's MC
  error and each process's share of the shift are those of that draw's yields (`CMSHistErrorPropagator`). Bin
  totals include the MC-statistical term.
- **Impacts**: each parameter's 68% profile-likelihood interval, and r refitted at both ends.
- **Z-scores**: each bin's observed count against its post-fit prediction (Poisson ⊗ Gaussian, integrated, no
  toys), and the saturated χ².
- **Plots**:
  - the 2D exclusion map in the style of the CascadesCombine macro `PlotLimitJSON.C`: viridis cross-section
    upper limit, magenta expected ±1σ, black observed;
  - 1D limit bands;
  - stacks per region group with a data/background panel;
  - pulls and impacts.
- **Lint**: extreme lnN factors, same-sided factors (which make the likelihood non-convex), cells with MC error
  above their yield, and empty bins whose MC-stat parameter can pin them at zero.

Also read: multi-bin histogram channels, `shape` / `shapeN` / `shapeU` / `shape?`, `lnU`, `gmN`, rateParam formulas,
`extArg`, and autoMCStats below its threshold (per-process Gaussian and Poisson parameters).

Not yet: `gmM`, `trG`, `unif`, `dFD`, `constr`, `nuisance edit`, discrete profiling, parametric shapes, toy-based
(HybridNew) limits.

## `cardfit validate`

`cardfit validate card.txt` checks a card in three layers and exits with 1 if any finding is an error.

1. **The eleven checks of CombineHarvester's `ValidateDatacards.py`**, made on the numbers CombineHarvester holds
   (`ValidationTools.cc`). CombineHarvester replaces a shape process's rate with its histogram's integral, and that
   of a process in a RooWorkspace with what the workspace says, which cardfit reads with hep-root (below). Its
   `shape` systematics carry Up/nominal and Down/nominal integral ratios, and an lnN `k` has `value_d = 0`.
   `--official-json FILE` writes the same `validation.json`: the same keys and nesting, keys sorted, four-space
   indent, numbers as nlohmann::json prints them, and `null` when there is nothing. The text block is the one
   the Python tool prints.
2. **Everything Combine would stop on, all at once**, each finding with its line and columns:
   - bad numbers, header counts, column counts, unknown directives;
   - duplicate or mixed-type nuisances, and `rateParam` / `param` / `group` / `autoMCStats` lines that name nothing;
   - missing shapes files (with a hint for absolute paths), also the file of a RooWorkspace line, looked for as
     Combine does: the name as given first, then next to the card;
   - missing nominal, Up and Down histograms;
   - templates with different bin counts in one channel;
   - rate and observation against the integrals, at Combine's 1% and 0.5% tolerances;
   - "Null norm" and "Bogus norm";
   - Up/Down templates of another class than the nominal, and two morphing algorithms on one process.

   Constructs that Combine accepts but cardfit does not are a separate `notSupportedByCardfit` finding, not an
   error. `cardfit::datacard::read` stays strict; this pass is a separate, tolerant reader.
3. **Checks on the model** that neither tool makes:
   - flat and weak directions of the NLL's Hessian on the pre-fit Asimov data (eigenvalue at most 1e-8 of the
     largest; below 1e-3, an uncertainty above about 32 natural units);
   - bins with data, or with signal, but no background;
   - autoMCStats bins with no MC error, and a per-channel preview of the parameters autoMCStats adds;
   - negative rates, negative bins, and NaN or infinite numbers anywhere. A NaN error on a finite content is an
     error only where Combine reads it (a template of an autoMCStats channel), a warning on any other template,
     and a note on `data_obs`, whose errors Combine never reads;
   - non-integer observations, nuisances with no effect, nuisances with identical effects, and near-miss names;
   - `lint`'s four findings, as coded rules.

```sh
cardfit validate card.txt [--print-level 0..3] [--json report.json] [--official-json validation.json]
                 [--check-uncert-over 0.1] [--report-sig-under 0.001] [--report-bin-err-over 2] [--mass 120]
```

The official rules, with `ValidateDatacards.py`'s defaults:

| rule | fires when | default |
| --- | --- | --- |
| `uncertVarySameDirect` | a `shape`'s Up and Down both raise, or both lower, the yield | |
| `uncertTemplSame` | a `shape`'s Up and Down are the same (each bin within 0.1%) | |
| `emptySystematicShape` | a `shape`'s Up or Down is empty, and its process is not | |
| `largeNormEff` | a `shape` changes the yield by more than the threshold on either side, or an lnN does on its up side | `--check-uncert-over 0.1` |
| `smallShapeEff` | a `shape`'s normalised Up and Down are both within a summed 0.001 of the nominal | 0.001 (fixed) |
| `smallShapeEff1bin` | any `shape` on a one-bin template | |
| `emptyProcessShape` | a process with rate (integral) 0 | |
| `emptyBkgBin` | a bin whose total background is at most 0 | |
| `binErrorIsNotSumw2` | (autoMCStats channels) a histogram set to give Poisson intervals as its errors (`BinErrorOption=TH1::kPoisson`), or without Sumw2 (`NoSumw2Defined`), or with errors sqrt(N) (`BinErrorIsSqrtN`) | |
| `largeBinError` | (autoMCStats channels) a background bin whose relative error is above the threshold | `--report-bin-err-over 2` |
| `smallSignalProc` | a signal below the fraction of its channel's total signal | `--report-sig-under 0.001` |

The template checks (the first three, `smallShapeEff*`, `emptyBkgBin`, `binErrorIsNotSumw2`, `largeBinError`) run
only on a shape card, where every process comes from a histogram, as in `ValidateCards`. Where CombineHarvester
would throw or crash, `ValidateDatacards.py` writes nothing. Here that is an `officialToolStops` finding, and the
object is left out. It stops

- while it reads the card: a histogram that is not there, a number that does not parse;
- on `rateParam`, `extArg` and `param` lines, which it keeps in a workspace of its own that holds only their names,
  each from its line on (an `extArg` from the start). A formula whose argument is not there yet (defined further
  down, or an ordinary nuisance), an `@k` past the arguments, a parameter used by name without being an argument, a
  number under the name of a formula, and an object of a workspace file that does not open from the working
  directory, holds no such workspace, or whose workspace owns no `RooAbsArg` of the line's name (a dataset of that
  name is not one): each ends the run (with ROOT 6.34, an exception nobody catches or a null pointer). Combine
  itself accepts some of these cards;
- on a RooWorkspace: a shapes line whose workspace, or the workspace of its systematics pattern, is not in the file
  (a pattern without `:` names the workspace ""), and a `data_obs` that is not a dataset of the workspace (an
  embedded dataset or a pdf is not one);
- in a check: a template of an integer class (`TH1I`, `TH1S`, ...) is one Combine takes like any other, but
  CombineHarvester cuts it to whole numbers when it normalises it, which empties it, and throws when a check sums
  the shapes of its channel.

Three things in `validation.json` are artefacts of the tool, and are reproduced with a finding that says so:

- CombineHarvester takes the `bin`, `process`, `process` and `rate` lines for the process block only when all four
  have the same number of words (a comment after the rates is enough to break that). Otherwise it reads no process
  and no nuisance, without a word (`officialToolReadsDifferently`), and a card without a process passes for a shape
  card.
- A channel without a background process (only an observation, or only signals) is reported as `emptyBkgBin` bin 1:
  the sum of no histogram is an empty one-bin histogram.
- A `param` line is a systematic without a channel, so a shape card with one gets an `emptyBkgBin` for a channel
  with an empty name (an info here).

Processes in a RooWorkspace are read as CombineHarvester reads them (`LoadShapes`, `Process::rate()`), with
hep-root's RooFit reader, which lists what a workspace holds without evaluating anything. A dataset of the object's
name gives the rate, its sum of entries (a `RooDataHist`'s weights, a `RooDataSet`'s); otherwise the object is the pdf
(any `RooAbsReal`) and the rate line's value stays, `-1` included, also when nothing of that name is there, which
CombineHarvester allows. Either is then multiplied by a `RooRealVar` `<object>_norm` if the workspace has one, at the
value the last `param` or `rateParam` line of its name sets (clipped to its range; an `extArg` does not set it). A
pdf whose shapes line has a systematics pattern looks for its normalisation under that pattern instead, with
`$SYSTEMATIC` left in it. A `shape` systematic on such a process takes the ratios of the Up and Down `RooDataHist`s'
sums of entries to the nominal's, all three from the workspace of the systematics pattern; without a pattern, or
with pdfs, the card's numbers stay (for a `1`, `value_u = 1` and `value_d = 0`: an empty Down side). Where a number
would need evaluating, or hep-root does not read the workspace (a class or layout it does not know), a
`workspaceNotEvaluated` info says what and why, and the checks that need that number are skipped rather than
guessed.

Compared with `ValidateDatacards.py` itself (CombineHarvester at its commit 54fbb7a, built against Combine v10.3.1
and ROOT 6.34.10) on 605 cards: the fixtures and the 179 cards the tests write, 149 synthetic cards, the 176 cards
in the `data` directory of Combine's repository, and 98 cards written to probe one behaviour each. On 457 the two
`validation.json` files are byte for byte the same, with the same printed summary (3,307 numbers on Combine's
cards alone); on 143 the tool stops and an `officialToolStops` finding says where; never does a finding say it
stops when it does not. The other 5 are the gaps below.

Gaps:
- What would have to be evaluated in a RooWorkspace, or what hep-root does not read, is not worked out: a
  normalisation that is a function (a `RooFormulaVar`, a `RooAddition`, ...; 12 of Combine's cards have one, and no
  finding of the tool depends on it there), a "pdf" that is a function and not a pdf (CombineHarvester multiplies its
  rate by the function's integral over the observable), a sum of entries hep-root does not reproduce (a tree store
  with weights), and a whole workspace it refuses. Each is a `workspaceNotEvaluated` finding, and
  `emptyProcessShape` for the process, `smallSignalProc` for its channel's signals, or the checks of the systematic
  are not made (3 cards, all written to show it). Whether such a workspace holds the object of a `rateParam` or
  `extArg` line is not known either, without which the tool crashes (1 card).
- A pdf's parameters become CombineHarvester parameters at their workspace values, which `GetRate` would use for a
  nuisance of the same name; that is not modelled (a nuisance is at 0 unless a `param` line sets it).
- Whether a `rateParam` formula compiles is checked only for brackets that do not close and for parameters used
  by name: an unknown identifier in it ends the run unannounced (1 card).
- `$MASS` defaults to 120, as in Combine and cardfit. `ValidateDatacards.py` defaults to `*`; pass the same
  `--mass` to both when comparing.
- A workspace file of a `rateParam` or `extArg` line is looked for from the working directory, as
  CombineHarvester does: run `cardfit validate` from where you would run `ValidateDatacards.py`.
- nlohmann::json prints doubles with Grisu2 and Rust prints the shortest round-trip digits. The two agree on the
  numbers here; they could differ in the last digit of a rare value.
- CombineHarvester reads a card differently from Combine, and the official layer follows CombineHarvester:
  - it does not strip inline comments;
  - it silently skips a nuisance line of the wrong length;
  - it takes an `autoMCStats` name other than `*` literally.

  The other layers follow Combine, and report these differences.

## Validation

Checked against Combine v10.3.1, run in its standalone container, on real analysis cards. The likelihood was
also compared against a 144-bin card with 4 lnN nuisances and a 456-bin, 21-process card with 45 lnN
nuisances.

- **Likelihood:** at Combine's best-fit point, the two give the same post-fit yields in every channel, to the
  precision Combine stores.
- **Expected limits:** identical to 5 significant digits, all five quantiles, with Combine's tolerances
  tightened (`--rRelAcc`, minimiser tolerance). The observed limit is identical to 5 digits too.
- **Significance:** the expected significance agrees to 1e-6.
- **FitDiagnostics:** the post-fit nuisances are identical to 4 decimals, values and errors. Pre/post-fit
  yields agree to 1e-7. With `--toys`, the uncertainties agree within the noise of Combine's 200 draws; with
  20,000 draws on both sides, every bin error of a low-statistics card (pre-fit, `fit_b` and `fit_s`) is within
  1.7% of Combine's.
- **FitDiagnostics files** (`cardfit combine -M FitDiagnostics --saveShapes --saveWithUncertainties`), on seven
  synthetic cards and on probe cards with zero rates, FAKE and mixed channels, rate formulas, `-t -1`,
  `--skipBOnlyFit`, `--skipSBFit`: the same objects in the same order but for the RooFit ones listed above, the
  same tree branches in the same order. The data graphs and `tree_prefit` are identical; the Poisson errors are
  ROOT's to the bit (2213 counts, ROOT 6.34 and 6.38 on arm64). `total_covar`'s diagonal is the total's squared
  error to 1e-7 (the float a `TH2F` holds); with 20,000 toys on both sides every element is within
  0.029 of Combine's in units of sqrt(var_i var_j) (shape_auto; 0.024 on lowstat), the variances within 2.6%
  and the correlations within 0.024, and every process's bin errors within 1.5% (1.7% on lowstat). In the extra
  bins of a channel without autoMCStats the pre-fit values are Combine's to the bit. ROOT 6.34, ROOT 6.38 and
  uproot read every object alike.
- **Fits that end on a bound**: on a card with fewer events than its background, Combine has r = 0, the signal
  0 ± 0 and the backgrounds 18.003 ± 1.943 and 41.854 ± 3.10 in both fits (40,000 toys); cardfit 18.003 ± 1.949
  and 41.854 ± 3.108 (20,000). From the inverse of the whole Hessian the signal was 0 ± 3.8 and the totals'
  errors almost twice Combine's. Where the whole Hessian has no inverse (a signal only in a bin without events,
  with no systematic of its own), the uncertainties are still those with r held at 0: 0.447 ± 0.103 and
  43.22 ± 3.48, Combine's 0.447 ± 0.102 and 43.22 ± 3.46. `rErr` is within 5e-4 of Combine's on 18 cards, three
  of them with r = 0.
- **Card rules**: a card written by `combineCards.py -S` gives Combine's numbers. On four probe cards for the
  `param` and `rateParam` rules the background-only yields are Combine's to 5 digits (26.0771 and 190.9677;
  27.9176 and 120.6039 with a parameter stopped at 4σ; 39.000 and 156.000 against Combine's 38.9997 and
  155.9989; 27.687 and 150.000 against 27.6868 and 149.9999), and a card whose formula uses a `param`-made
  parameter has Combine's significance, 2.31591.
- **Draws with autoMCStats**: on a card made to show them (an lnN of 4.0/0.5 on a background whose MC error is
  larger than its content), the pre-fit error of the signal in that bin is 0.193 to 0.196 in six runs of 20,000
  toys and 0.195 to 0.198 in Combine's four, and the post-fit error of the bin's total 6.7 to 10.6 against
  Combine's 6.0 to 9.9 in eight (a quantity with a heavy tail). With each process's share fixed at the card's,
  and the bin's parameter at its best value for every draw, they were 0.8 and 3.9 to 5.8.
- **Impacts:** at tight tolerance, the same intervals and Δr within 1%. cardfit's interval ends are the exact
  ΔNLL = 0.5 crossings; Combine's robust fit stops at about ΔNLL = 0.494.
- **Z-scores:** the same saturated χ² as the framework's `Zscore.x`, and per-bin z-scores within its toy
  precision.
- **Rust and Python** agree to 1e-15 in the likelihood. The Python reference stops at the rules of 0.2: it does
  not skip a card's title lines, makes parameters by its earlier rules, draws a flat nuisance as a normal one,
  takes the whole Hessian for a fit on a bound and keeps each bin's autoMCStats parameter at its best value in
  every draw.

**Cards with several minima.** If `cardfit fit --starts N` lists more than one minimum, a fit can stop in either
of them. Combine's Minuit follows the minimum it reaches from its starting point. cardfit fits every point of a
limit or impact scan from two starts, the nearest earlier solution and the best fit, and keeps the deeper
minimum. Its numbers are therefore the profile likelihood's, and they don't depend on the order in which points
are visited. On such a card the two tools can disagree, by tens of percent on an observed limit. Started in the
same minimum, they agree; this was checked on such a card to 4-5 digits. `cardfit lint` flags the usual cause,
same-sided lnN factors.

`references/` holds the generic comparison scripts: `extract_fitdiagnostics.py` turns a Combine
FitDiagnostics file into JSON, and `compare_with_combine.py` compares. `references/validate_datacards/` holds how
`ValidateDatacards.py` itself is built and run for the comparison above.

Licensed under the MIT license. Source: <https://gitlab.cern.ch/dgrove/cardfit>.
