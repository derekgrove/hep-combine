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

The `limit` tree, the fit trees and the `shapes_*` histograms are real ROOT files, written without ROOT and read back
with ROOT and uproot. A flag it does not know stops the run. Not yet: `-M HybridNew` and the other toy-based methods,
KS and AD, `fit_b` / `fit_s` as `RooFitResult`, negative r, physics models (`-P`), RooWorkspace input.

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
  `flatParam`, `param`, `autoMCStats`, `group`, and `shapes` lines. Anything else stops with a message naming the
  line, never a silent skip.
- **The likelihood**: Poisson per bin × Gaussian constraints, with Combine's exact asymmetric log-normal
  interpolation (`CombineMathFuncs.h logKappaForX`, v10.3.1). `autoMCStats` is Barlow-Beeston-lite, with each
  bin's parameter profiled in closed form (as Combine's analytic minimiser does). Global observables are kept
  explicitly, so Asimov datasets are built as Combine builds them. The gradient is analytic. The signal
  strength `r` is kept ≥ 0, as in Combine.
- **The fit**: L-BFGS-B, then Newton steps with the Hessian (a parameter held at a bound stays there), then
  errors from its inverse. The Hessian's eigenvalues and eigenvectors are kept, so the least-constrained
  directions can be named. `--starts N` fits from N random points and lists every distinct minimum.
- **Limits**: asymptotic CLs with q̃μ. The observed limit is where CLs = 0.05, using the a-posteriori Asimov
  dataset: a background-only fit to the data, with the global observables moved to it. The expected bands are
  where the Asimov profile likelihood crosses each quantile's threshold. `--blind` uses the pre-fit Asimov.
  Combine stops each search at 0.5% relative accuracy on r; cardfit solves every crossing to 1e-6.
- **Significance**: √(2ΔNLL) between r = 0 and the best fit (r ≥ 0). `--expected` uses the Asimov dataset with
  r = 1 and nominal nuisances.
- **Diagnostics**: the background-only and signal-plus-background fits, pulls, correlations, and pre/post-fit
  yields per process and bin. Uncertainties come from linear propagation (exact for small changes,
  deterministic), or from `--toys N` draws as Combine does them. Bin totals include the MC-statistical term.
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
  yields agree to 1e-7. With `--toys`, the uncertainties agree within the noise of Combine's 200 draws.
- **Impacts:** at tight tolerance, the same intervals and Δr within 1%. cardfit's interval ends are the exact
  ΔNLL = 0.5 crossings; Combine's robust fit stops at about ΔNLL = 0.494.
- **Z-scores:** the same saturated χ² as the framework's `Zscore.x`, and per-bin z-scores within its toy
  precision.
- **Rust and Python** agree to 1e-15 in the likelihood.

**Cards with several minima.** If `cardfit fit --starts N` lists more than one minimum, a fit can stop in either
of them. Combine's Minuit follows the minimum it reaches from its starting point. cardfit fits every point of a
limit or impact scan from two starts, the nearest earlier solution and the best fit, and keeps the deeper
minimum. Its numbers are therefore the profile likelihood's, and they don't depend on the order in which points
are visited. On such a card the two tools can disagree, by tens of percent on an observed limit. Started in the
same minimum, they agree; this was checked on such a card to 4-5 digits. `cardfit lint` flags the usual cause,
same-sided lnN factors.

`references/` holds the generic comparison scripts: `extract_fitdiagnostics.py` turns a Combine
FitDiagnostics file into JSON, and `compare_with_combine.py` compares.

Licensed under the MIT license. Source: <https://gitlab.cern.ch/dgrove/cardfit>.
