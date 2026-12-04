# hep-combine

Read a CMS Combine datacard and get everything a counting analysis needs from it, with every step visible:
the fit, pulls, pre- and post-fit yields with uncertainties, impacts, per-bin z-scores, CLs upper limits,
significances, and the plots. It builds the same likelihood Combine builds, and its limits and significances
follow Combine's AsymptoticLimits and Significance. A 456-bin card fits in under a second. There is no ROOT or
Combine installation: the shapes files are read with [`hep-root`](https://crates.io/crates/hep-root). The
repository also holds the Python reference it was validated against (`python/`), with the same commands.

Up to version 0.3.0 this crate was published as `cardfit`, and up to version 0.3.2 as `combine-fit`; it is now published as `hep-combine`.

```sh
cargo install hep-combine
hep-combine summary      card.txt
hep-combine lint         card.txt                          # predicts fit trouble before any fit runs
hep-combine validate     card.txt --official-json validation.json   # ValidateDatacards.py, and more
hep-combine fit          card.txt --fix r=0 --starts 40    # background-only, from 41 starting points
hep-combine diagnostics  card.txt --out diag/ [--toys 200] [--groups groups.toml]
hep-combine impacts      card.txt --out impacts/ [--expected]
hep-combine limits       cards/*.txt --json limits.json [--blind]
hep-combine significance cards/*.txt [--expected]
hep-combine plot-limits  limits.json --xsec xsec.csv --out limit_map.pdf          # 2D exclusion map
hep-combine plot-limits  limits.json --xsec xsec.csv --bands --out bands.pdf      # 1D bands against dM
hep-combine combine-cards ch1=card1.txt ch2=card2.txt --out combined.txt          # combineCards.py + PR #1238 pruning
hep-combine breakdown    card.txt --groups theory,exp [--json out.json]           # single-command stat/syst breakdown
hep-combine fast-scan    card.txt [--points 51] [--json scan.json]                # 1D NLL + analytic deriv profiler
hep-combine postfit-shapes card.txt --out shapes.root [--covariance] [--freeze p] # physical-edge TH1/TH2 + Schur freeze
hep-combine pulls        card.txt [--pull-def compatAsym] [--format markdown]     # all 4 pull definitions (fixed)
hep-combine scan         card.txt --points 50 [--breakdown syst] --out scan.pdf   # 1D 2ΔNLL scan + vector plot
hep-combine gof          card.txt --toys 500 --json gof.json --plot gof.pdf       # saturated GoF + gof.json + plot
hep-combine contour      card.txt --model multiSignalModel --pois r1,r2 --out c2d.pdf  # 2D 68%/95% contour + heatmap
hep-combine unfold       card.txt --pois r0,r1,r2 --order 2 --scan-deltas 0.1,0.5 --json unfold.json
hep-combine abcd         card.txt --spec abcd.toml --json abcd.json                    # 4-region ABCD + transfer factors
hep-combine hybrid-limits card.txt --test-stat LHC --toys 2000 --plot h.pdf            # parallel HybridNew CLs/Pmu + grid
hep-combine feldman-cousins card.txt --cl 0.90 --toys 1000 --json fc.json              # 1D/2D Feldman-Cousins intervals
hep-combine toys         card.txt --toys 500 --mode frequentist --out toys.json        # bit-reproducible toy generation
hep-combine lee          scan.json --c0 1.0 --json lee.json                            # exact Gross-Vitells global p-value
hep-combine batch-script card.txt --backend slurm --jobs-per-point 20 --grid-points 0.5,1.0,1.5 --out batch/
hep-combine inspect-workspace ws.root --export-hs3 ws.hs3.json                         # inspect RooWorkspace / TOML / HS3
hep-combine parametric-fit ws.root --sumw2 --json fit.json --plot fit.pdf              # unbinned/binned parametric EML fit
hep-combine envelope-scan ws.root --poi r --points 41 --strategy bnb --plot env.pdf    # RooMultiPdf discrete envelope scan
hep-combine bias-study   ws.root --toys 200 --inject 0,1 --fit-fixed --plot bias.pdf   # M×M discrete profiling bias study
hep-combine krylov-fit   card.txt --tol 1e-6 --json krylov.json                        # mega-scale matrix-free Newton-CG
hep-combine global-impacts card.txt --krylov --json gimpacts.json                      # orthogonal RABBIT global-obs impacts
hep-combine hs3          card.txt --to-hs3 model.hs3.json --to-pyhf model.pyhf.json    # bidirectional HS3 v0.2 & pyhf JSON
hep-combine simplified   card.txt --toys 500 --json sl.json                            # SLv1/SLv2 (overall_total_M3) export
hep-combine bayesian     card.txt --method hmc --prior flat --cl 0.95 --json bayes.json # BayesianSimple/ToyMC/MCMC/HMC
hep-combine ccc          card.txt --json ccc.json                                      # ChannelCompatibilityCheck
hep-combine html-report  card.txt --out report.html                                    # zero-CDN interactive HTML5 dashboard
hep-combine prune-card   card.txt --out pruned.txt --min-lnn 0.005                     # pruneUncerts + CSV/JSON export
```

As a library:

```rust,no_run
fn main() -> Result<(), String> {
    // The card, and its model (the shapes files are read only if the card has autoMCStats).
    let (card, model) = hep_combine::load("card.txt", "120", &hep_combine::print)?;
    println!("{}", card.summary());
    let background_only = [("r".to_string(), 0.0)];
    let result = hep_combine::fit(&model, &background_only, None, &hep_combine::print)?;
    println!("{}\n{}", result.table(None), result.weakest_directions(3, 4));
    // Every distinct minimum from 41 starting points, deepest first.
    let minima = hep_combine::find_minima(&model, &background_only, 40, 1, 1.0, &hep_combine::print)?;
    println!("{} minima; the deepest reached {} times", minima.len(), minima[0].starts);
    Ok(())
}
```

The Python reference: `cd python && pip install -e '.[shapes,plots]'`, then `python -m hep_combine` with the same
arguments.

## Combine's own command line

`hep-combine combine` takes Combine's flags and writes Combine's files, so scripts need no changes (make a link named
`combine` to the program and it answers to that name):

```sh
ln -s "$(which hep-combine)" combine
./combine -M AsymptoticLimits card.txt -n .x -m 120 [--qtilde 0 --rule Pmu]   # higgsCombine.x.AsymptoticLimits.mH120.root
./combine -M Significance -t -1 --expectSignal 1 [--uncapped 1 --pvalue] card.txt
./combine -M FitDiagnostics card.txt --saveShapes --saveWithUncertainties [--rMin -5 --robustHesse 1]
./combine -M MultiDimFit --algo singles|grid|contour2d|cross|random|fixed|impact|mus card.txt
./combine -M HybridNew --LHCmode LHC-limits -T 2000 [--expectedFromGrid 0.5] card.txt
./combine -M FeldmanCousins --cl 0.90 -T 1000 card.txt
./combine -M GenerateOnly -t 500 --saveToys card.txt
./combine -M GoodnessOfFit --algo saturated|KS|AD card.txt [-t 500 --toysFrequentist]
./combine -M ChannelCompatibilityCheck card.txt [--group ee=ch_ee --fixedSignalStrength 1]
./combine -M BayesianSimple|BayesianToyMC|MarkovChainMC card.txt [--cl 0.95 --proposal hmc]
```

The files are real ROOT files, written uncompressed without ROOT by `hep-root`'s writer, and read by ROOT and uproot.
Built-in and declarative TOML/JSON physics models (`--physics-model` / `--PO`), `--channel-masks`, negative `--rMin`,
multi-POI workflows, binary `.root` `RooWorkspace` / declarative TOML / HS3 `v0.2` / `pyhf` inputs, unbinned EML,
`RooMultiPdf` discrete profiling, `Bayesian*`/MCMC+HMC, `ChannelCompatibilityCheck`, `KS`/`AD` GoF, and semantic
`--X-rtd` controls all work end-to-end without ROOT or `text2workspace.py`. Standalone PyO3 Python bindings live in
`bindings/python/`. A flag it does not know stops the run, and `-h` prints the ones it takes.

**The command line** is read as Combine's is, by the rules of boost's parser: an option is given once (`--X-rtd`
and `--cminFallbackAlgo` any number of times), a flag takes no value (`--toysFrequentist=0` is an error), and
`--robustHesse` and `--robustFit` take `1`, `0`, `true`, `false`, `yes`, `no`, `on` or `off`, or an empty word,
which is true. A short option takes the rest of its word for its value, an `=` included: `-m125` and `-t-1` are
`-m 125` and `-t -1`, `-n=x` names the file `higgsCombine=x...`, and `-m=125` is the mass "=125" and `-vv` the
verbosity "v", which stop the run. Otherwise the next word is the value, whatever it looks like (`-n --rMax` names
the file `higgsCombine--rMax...`), unless it is one of Combine's short options by itself: `-n -m` stops with "the
required argument for option '--name' is missing". (MultiDimFit has one more, `-P`, and Combine learns of it after
it has read the numbers that every method takes: `--stepSize -P` is a missing value there, and `--rMin -P` a value
that is no number.) A long option that ends in its `=` stops the run where it stands, as an option or as the word
after one (`--name=`, `-n --x=`). A number is read into the type Combine keeps it in, and what that type cannot
hold stops the run as it stops boost, under boost's words: `--cl x`, `--cl 1e39`, `-m 1e39` and `--stepSize 1e39`
are no `float`, `-t 1.5` and `-t 3000000000` no `int`, and `--points 5000000000` no `unsigned int`. A float it
stays: `--cl 0.9999999` is the level 0.99999988 and `--cl 0.99999998` is 1, as `--rMax 0.3` is 0.30000001 and
`--expectSignal 0.7` the signal strength 0.69999999. It is read straight from its text, as boost reads it, and
not by way of a double, which puts a text near the middle between two floats on the wrong one of them
(`--cl 0.9999999701976776123046874` is 0.99999994, and not 1). (`inf`, `infinity`, `nan` and `nan(...)` are
floats to boost, in either case and with a sign. Where boost on Linux and on macOS read a text differently, it
is read here as on Linux: a number below the smallest normal float is the float nearest to it, `-m 1e-40` the
mass 9.99995e-41 and `-m 1e-46` the mass 0, where boost on macOS stops at both; and a hexadecimal float,
`-m 0x1p3`, is no number, where boost on macOS reads 8.) A name of an option cut short, which boost completes
where one option alone starts with it (`--rMa 10`), is not taken: the name is written out. A bare `--` ends the
options, and the datacard is the option `-d` wherever it stands, given once. Beyond that:

- `-m` is a number: `-m 125.0` writes `...mH125.root` and puts `125` for `$MASS` in the card's shapes lines, as
  Combine does (it keeps the mass as a float, so `-m 125.09` is 125.089996 in `$MASS` and 125.08999633789062 in the
  tree's `mh`).
- `-s -1` draws a seed from the system's random numbers, as Combine draws one from OpenSSL; it is printed, names
  the file and fills `iSeed`.
- The options that tune Combine's minimiser and its searches (`--cminDefaultMinimizerStrategy`,
  `--cminDefaultMinimizerTolerance` and the like, `--rAbsAcc`, `--rRelAcc`, `--stepSize`, `--setCrossingTolerance`)
  and `-v` are taken, with a value that Combine can read (`--stepSize x` stops both), and make no number here
  looser: the fits run to full precision, and a limit is where the likelihood crosses. Combine's numbers follow
  them. With `--rAbsAcc 0.1` its expected limits are up to 4% from the crossings on a card where its defaults
  leave them within 0.2%, and with an accuracy that no search can miss (`--rAbsAcc 100`) it prints an observed
  limit alone, 7% below the crossing. (`--rAbsAcc`, `--rRelAcc` and `--cminDefaultMinimizerTolerance` have one use
  here, in AsymptoticLimits: they say where Combine's search for the expected limits stops, and so in which range
  it then fits the data; see the range of r below.) So are the runtime defines that only choose how Combine computes
  (`--X-rtd MINIMIZER_analytic`, `ADDNLL_RECURSIVE=0`, `MINIMIZER_MaxCalls=9999999`, `FITTER_...` and the like), and
  Combine's numbers follow some of them as they follow those options, where the numbers here stay as they are. A limit
  on the minimiser's calls that a fit reaches ends the fit there: with `MINIMIZER_MaxCalls=5` FitDiagnostics says "Fit
  failed." and a significance of 2.06548 is 2.7086, with `=50` FitDiagnostics still says "Fit failed." and an observed
  limit of 4.0114 is 4.0449, with `=100` it says so on one card of three, and on the cards tried Combine has the
  numbers it has without the define from 200 up. With `FITTER_NEW_CROSSING_ALGO` the robust fit, in FitDiagnostics and
  in the `singles`, looks for the ends of its interval to within the minimiser's tolerance of the rise, and an end is
  up to 0.1 from where it is without the define (`-1.12003/+1.38168` at the default tolerance and `-1.22156/+1.3887`
  at 1e-5, for the `-1.22155/+1.38871` here); with `FITTER_DYN_STEP` one moves by 0.002. A define that may change what
  Combine computes stops the run (`UNBOUND_GAUSSIANS`, `OPTIMIZE_BOUNDS=0`, any name that is not known here), unless
  it is set to 0 and is off in Combine without the option (`UNBOUND_GAUSSIANS=0`). Two of those are on in Combine,
  whose analytic minimisation of the bins' MC-statistics parameters goes wrong on some cards without them:
  `ADDNLL_ROOREALSUM_BASICINT=0` and `ADDNLL_ROOREALSUM_KEEPZEROS=0` (2.79783 and 2.7043 for that 2.06548). The value
  of a define is read as Combine reads it, by C's `atoi`, for which `=1.5`, `=1x` and `= 1` are 1 and `=x1`, `=0.9`,
  `=` and `=4294967296` are 0; the last one given counts.
- `--X-rtd MINIMIZER_no_analytic` is read, for the two things it changes in Combine's numbers. It gives the bins'
  MC-statistics parameters to Combine's minimiser, which then has something to fit where r and those parameters
  are all there is (the two cases below). And on any card, with such parameters or without, Combine then keeps
  one minimiser through a fit: with its analytic minimisation it makes the minimiser anew for every step (the
  fit, Hesse, Minos), which takes RooFit's error level for a likelihood, 0.5, and without it the minimiser keeps
  the level Combine's fitter asks for, 0.494473 (the rise `--robustFit` looks for, below). In FitDiagnostics and
  in the `singles` of MultiDimFit Minos then looks for that rise (`-1.221/+1.389` for `-1.228/+1.397` on one
  card), `rErr` is Minuit's error at that level (1.29256 for 1.2997, and 0.572765 for 0.579118 where r ends on 0)
  and the covariance that the uncertainties of `--saveWithUncertainties` are drawn from is 1.1% smaller. Combine
  also minimises once then, where it minimises twice with the analytic minimisation, and stops further from the
  minimum at its default tolerance (4.40457 for 4.40014, where the minimum is at 4.4): the numbers here are
  those of the minimum, which are Combine's at a tolerance of 1e-5.
- Combine's search for an expected limit also stops once the likelihood is within 0.05 times the minimiser's
  tolerance, 0.005, of the rise it looks for. At 95% the smallest of the five rises is 0.57, and that leaves the
  limits within half a percent of the crossings. At a low confidence level the rises of the lower limits are of
  that size themselves (0.025 and 0.011 for the 16% and 2.5% limits at `--cl 0.3`), and Combine's numbers are
  far from the crossings printed here: 0.2490 for 0.2734 there, and at `--cl 0.2` 0.1719 for 0.1270 on another
  card and 0.0938 for 0.0643 on a third, 46% above it. With `--cminDefaultMinimizerTolerance 0.001` Combine has
  the crossings (0.1835 and 0.2734 for 0.1833 and 0.2734). Lower still they are the first steps of its search:
  0.0625, 0.0938, 0.1250, 0.1873, 0.6199 at `--cl 0.05`, where the crossings are 0.0271, 0.0414, 0.0776, 0.1976,
  0.6300, and a median of 0.1250 again at 0.001, for 0.0016. Near 0 the crossings are of the size of the level
  and print as 0.0000 (`--cl 1e-10`), where Combine prints no expected limit.
- The names of Combine's minimisers are checked as Combine checks them: `--cminDefaultMinimizerType` is `Minuit`,
  `Minuit2` or `GSLMultiMin` with a `--cminDefaultMinimizerAlgo` that type has (`Migrad`, `Simplex`, `Combined`
  or `Scan` for the first two), and a `--cminFallbackAlgo` is `Type[,Algo],strategy[:tolerance]`. Any other
  stops Combine before it fits, without a result and with an exit status of 0 (`--cminDefaultMinimizerAlgo
  migrad`, `--cminFallbackAlgo Migrad`), and stops the run here under Combine's words, with the exit status of
  any stop, 1. Which minimiser it is changes nothing here. Combine's number follows it: a significance of 3.66687
  with `Scan`, which minimises nothing, and 3.87282 with Minuit's `Simplex`, where the minimum has 3.87398.
  Combine's own stops come in an order: what boost cannot read, a method it does not know, a line without a datacard,
  the names of the minimisers, and then what its method does not have (a `--run` of AsymptoticLimits, an `--algo` of
  MultiDimFit or of GoodnessOfFit, which has none of its own: `-M GoodnessOfFit` alone stops). A value that Combine
  reads and this tool refuses (a negative `--rMin`, `--cl nan`, `--points -1`, a define that changes Combine's
  numbers, a name that is no parameter) stops the run after all of those: beside a name of a minimiser that Combine
  does not know the run stops under Combine's words for the name, and beside an unknown method, or a `--run` or an
  `--algo` that its own method does not have, on that. Not so an option that is not taken here (`--saveNLL`), which
  stops the run where it stands on the line, or a method (`-M HybridNew`), which stops it before the names of the
  minimisers are looked at. And Combine reads the options that only some methods have once it has found its method:
  beside a method it does not know it names the method, where the line read here stops at such an option's value that
  boost cannot read (`-M Foo --points x`). `-h` comes where Combine's help does, before the method is looked at and
  after what boost cannot read. Combine prints its help also beside what stops the run here: an option it does not
  have or one that is not taken here (`-h --saveNLL`), a value of a method's own option that boost cannot read (`-h
  --points x`), and short options written as one word (`-hv1`, which is its `-h -v 1`).
- `--robustFit 1` moves the ends of r's interval, in FitDiagnostics and in the `singles` of MultiDimFit. Combine
  then looks for the ends itself, where the likelihood has risen by 0.4945, half the chi-square quantile of a "68%"
  that is 0.68, and no longer where Minos does, at 0.5, which is one standard deviation, 0.6827: `-1.221/+1.389`
  for `-1.228/+1.397` on one card, and 0.55% narrower for a parabola. The ends here are those crossings, and the
  options of Combine's search for them (`--stepSize`, `--setCrossingTolerance`, `--setRobustFitTolerance`) change
  nothing. Where nothing but r is fitted (a card without a nuisance, or with every one held; the bins'
  MC-statistics parameters are not the minimiser's without `--X-rtd MINIMIZER_no_analytic`) Combine's search
  finds no end: it starts by minimising with r held, and its minimiser fails with nothing to minimise. Combine's
  interval is then the distance to each end of r's range (`2 -2/+18`), and so is the one here; the run says so,
  and that the interval is found without the option.
- An option that belongs to another method than the one run is taken and does nothing, where Combine stops with
  "unrecognised option" (only `--algorithm` outside GoodnessOfFit is refused here).
- The names are those of Combine v10.3.1, which every number here was checked against; `ProfileLikelihood` and
  `MaxLikelihoodFit`, the methods' names in older versions, are taken for Significance and FitDiagnostics.
- `--numToysForShapes` is 2000 unless given, where Combine's is 200: the uncertainties of `--saveWithUncertainties`
  are those of ten times the toys.

**What each method fits.** Combine makes every parameter in a range, and its methods differ in the ranges they
keep. `hep-combine combine` gives each method Combine's:

- The nuisance of an `lnN` line or of a shape line is made in -7 to 7 (of a line of the kind `shape` itself in -4
  to 4; where a name is on several lines, the first of them decides), and so is a bin's autoMCStats parameter.
  FitDiagnostics and MultiDimFit take these ranges away before they fit. Significance, AsymptoticLimits,
  GoodnessOfFit and the fits that make a dataset keep them: where the data pull such a nuisance further, it stops
  at the end of its range, and the number is that fit's (a significance of 15.21 where the free fit has 14.90, on
  a card made to show it).
- A `gmN` parameter and the Poisson parameter of one process's MC statistics have the range Combine works out
  from their count, in every method and in hep-combine's own commands. An `lnU` or `shapeU` nuisance is in -1 to 1,
  and `param`, `rateParam` and `extArg` parameters are in the ranges of their lines.
- Each constraint's global observable has a range too, which counts where an Asimov dataset moves the observable
  to a fitted value: that of a `gmN` line with 2 events goes no further than 24, so a fit that ends with the
  parameter at 38 leaves a dataset whose own best fit is not at r = 0, in Combine and here, and the expected
  limits are those of that dataset.
- r is fitted in 0 to 20, or in the range of a `param` line on r; `--rMin` and `--rMax` change that, and
  `--setParameterRanges r=lo,hi` is applied after both, whatever the order on the command line (of two ranges of
  one parameter the last counts). The grid of MultiDimFit scans a range that starts above 0 (`--rMin 1`, or
  `r=1,5`), with the best fit at its lower end where the likelihood falls from there; the other fits are not made
  from above 0 yet. `--rMin` above the top r's range has when Combine sets it (20, or its `param` line's) is that
  top for RooFit, and `--rMin 30 --rMax 40` the range 20 to 40: the run stops and says so (`--rMin 20 --rMax 30`
  is the range asked for). So does a run whose range of r holds one value (`--rMax 0`, `--rMin 20`, `r=5,5`),
  which leaves nothing to fit.
- MultiDimFit and GoodnessOfFit fit r from where it is: at 1, or in the middle of the range of `--rMin` and
  `--rMax` once either is given; `--setParameters r=` and a dataset's signal strength (`-t`) move it, and a range of
  `--setParameterRanges` does not. Combine's first fit holds an r that is left outside its range at the middle of
  the range, like any parameter without a constraint (below): `--rMax 20 --setParameterRanges r=0,8` gives r = 4
  whatever the data. The run stops and says so; `--setParameters r=1` is the way out. The other methods set r
  themselves before they fit.
- AsymptoticLimits fits r in its range before it searches for the observed limit: where the data's best r is
  above the range, the limit is measured from the fit at its top and is further out, in Combine and here, and the
  run says so. The range is the one Combine has by then. Its search for
  the expected limits runs first (not with `--run observed`), takes the top of r's range to 1.1 times any r it
  tries at or beyond it, and leaves it there: with 30 events on 5 + 8, `--rMax 3` has become 0 to 6.09 when the
  data are fitted, which holds their best r, 4.4. That search is repeated here step for step, for the top it
  leaves, with `--rMin` and `--rMax` as the floats Combine keeps them in (`--rMax 0.3` is 0.30000001), since the
  steps are a twentieth of the top and are compared with it. Significance does not depend on the range.
- Combine's search for the observed limit has an end of its own: 32 times the sum of the best r and three of the
  errors its fit has for r. A limit is far inside that from a range that holds the best fit. From a range whose
  top is some fifty times below the limit it need not be: the error is then no more than the range, the search
  ends before the limit, and Combine prints where it ended (6.2874 with `--run observed --rMax 0.05` on a card
  whose limit from that top is 11.8016). The limit here is the crossing, and a line says where Combine's search
  ends whenever that can be before it.
- `--setParameterRanges` gives any parameter a range and leaves its value where it is, inside the range or not
  (RooFit's `setRange`); `--setParameters`, which comes after it, moves a value to the nearer end of a range it is
  outside of (`setVal`). A value left outside its range is still where a dataset is generated, where
  `--freezeParameters` holds the parameter, and what the pre-fit tree and `nll_min` are counted from. A nuisance
  with a Gaussian constraint is fitted in the range all the same. A parameter without one (a `rateParam`, an
  `extArg`, a `gmN` or `lnU` nuisance) is not: Minuit gets a step of the wrong sign for it, takes it for a constant
  at the middle of the range through Combine's first fit, and Combine's number is that fit's (a significance of
  2.36 for 3.91, on a card made to show it). The run stops and says so; `--setParameters` with a value in the range
  is the way out. A Gaussian nuisance loses a range given this way in FitDiagnostics and MultiDimFit, as it loses
  its own.
- A range of one value (`SF=2,2`) holds a parameter, as `--freezeParameters` does: one without a constraint
  wherever it was (a dataset is still generated where it was), one with a constraint if it is at that value. A
  nuisance or `param` parameter that is elsewhere Combine neither holds there nor fits (a significance of 4.56
  where 5.10 is that of the nuisance held and 3.87 that of the nuisance fitted), and a `param` parameter keeps
  its range in FitDiagnostics and MultiDimFit, where Minuit then finds no second derivative for it and Combine's
  fit fails ("Fit failed."). The run stops in both cases and names the options that hold the parameter.
- `--freezeParameters` holds a parameter where the two options before it left it. Combine's Significance,
  AsymptoticLimits and FitDiagnostics float r themselves whatever the command line holds, and so do these;
  `--freezeParameters r` is refused in MultiDimFit and GoodnessOfFit (`--fixedSignalStrength` is the test's own
  option). A bin's autoMCStats parameter cannot be named in the three options yet, and neither can a pattern of
  names (`rgx{...}`, `var{...}`) or `allConstrainedNuisances`: the run stops and says so.
- MultiDimFit without `--algo` prints the best fit alone, as Combine does.

**Datasets.** With `-t -1` the data are the Asimov dataset at `--expectSignal`; without that flag at the r of
`--setParameters`, and at 0 with neither. The nuisances are where `--setParameters` leaves them. A signal strength
outside r's range is moved to the range's end first, as RooFit moves it (`--expectSignal 30` generates at 20
unless `--rMax` or `--setParameterRanges r=` puts the top above it, and a scan from r = 1 has the dataset of r = 1),
and the run says so. With `--toysFrequentist` the nuisances are fitted to the data
with r held there, the dataset is what is expected at the fitted values, and each global observable moves to its
nuisance's fitted value, as far as its range goes (Combine's `asimovDatasetWithFit`); `--bypassFrequentistFit`
leaves the fit out and still moves the observables. In AsymptoticLimits `--bypassFrequentistFit` also counts as
`--noFitAsimov`, as in Combine. The toys of the saturated test (`-t N --toysFrequentist`) are made the same way:
at `--expectSignal` (background only without it), from the nuisances fitted to the data at that r, with each
global observable drawn around its fitted value inside its range. Every toy is then fitted like the data, with r
free in its range (`--fixedSignalStrength` holds it). The observable of a nuisance that is held (by
`--freezeParameters`, or because nothing in the card depends on it) is not drawn.

The saturated statistic is twice the distance from the fit to the best any model of the counts could do, and
Combine's saturated model has the constraints in it, minimised with the same parameters held and in the same
ranges: a nuisance that is held away from its observable, or kept from it by a range, costs the same in both and
adds nothing to the statistic.

Stopped with a message, rather than answered differently from Combine: `-t -1 --toysFrequentist` in
FitDiagnostics (Combine's file then holds pre-fit shapes at the nominal values beside a likelihood measured from
another state); `--run blind` or `--noFitAsimov` with `-t -1 --toysFrequentist` or with `--setParameters` of a
Gaussian nuisance; `-t N` in a method other than GoodnessOfFit, and there without `--toysFrequentist` or with N
below 0; a range of r that starts above 0 outside the grid of MultiDimFit, and one that starts below it; a
parameter without a Gaussian constraint, and r in MultiDimFit and GoodnessOfFit, that `--setParameterRanges` leaves
outside its range (Combine's first fit holds it at the middle of the range); a range of one value on a parameter
with a constraint that is elsewhere, and on a `param` parameter in FitDiagnostics and MultiDimFit; `--rMin` above
the top of r's range, and a range of r that holds one value (Combine goes on with r held: a limit of 0.0000, a
fit of `0 0/+0`); a confidence level of AsymptoticLimits that is not above 0 and below 1 (Combine prints the end
of a search that has found nothing, 315.4442 for `--cl 1` and for `--cl 0.99999998`, which is 1 as a float), one
so near 0 that one minus it is 1 (`--cl 1e-30`: Combine prints the best fit and no expected limit), and one so
low that every r above the best fit is excluded (`--cl 0.3` on an excess, where Combine prints 4.4215, about the
best fit, at which its search starts); data so far below the background that the two tail probabilities CLs is
the ratio of are both 0 in a double (some 38 standard deviations: Combine prints 0.0003 on 2000 events where
5000 are expected, and no limit is made up here); `inf` or `nan` for a number that is used here (`-m`, `--rMin`,
`--rMax`, `--cl`, `--expectSignal`, `--fixedSignalStrength`, `--rAbsAcc`, `--rRelAcc`,
`--cminDefaultMinimizerTolerance`), which boost reads and Combine goes on with;
a negative `--numToysForShapes` (Combine makes no toy) or `--points` (4294967295 to boost; `-0` is 0); a name in
`--setParameters`, `--setParameterRanges` or `--freezeParameters` that is no parameter of the card (Combine warns
and goes on), and a value there that is no number (`lumi=nan`, which Combine reads); `--saveNLL` (the `nll` and
`nll0` columns of MultiDimFit are not written), `--saveToys`, `--saveOverallShapes`.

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
  then the autoMCStats parameters. `tree_prefit` holds the starting values (a gmN's N + 1, and what
  `--setParameters` set), and `nll_min` is measured from the likelihood at that point. A nuisance held by
  `--freezeParameters` keeps its `_In` branch and has none of its own. A skipped fit's tree holds Combine's
  placeholders: status -1, -999 in every nuisance. `rErr` is the error Minuit gives a parameter with a range
  (`Int2extError`), also where the fit ends on r = 0: it is neither the Hessian's error nor half the interval.
- Where Minuit has nothing to fit without the signal (no nuisance, every nuisance held, or the bins' autoMCStats
  parameters alone, which are minimised analytically unless `--X-rtd MINIMIZER_no_analytic` gives them to Minuit),
  Combine's background-only fit is a failed one, and the file is as Combine's: `tree_fit_b` with a status of -1 and
  -999 in the nuisances, no `shapes_fit_b`. Without a nuisance that has a constraint Combine has no pre-fit block
  either: no `shapes_prefit`, and a `tree_prefit` without a branch, which is not written here (the run says so).
- With `--robustHesse 1` `rErr` is the error of the robust covariance as it is, and the interval is the distance
  from r to each end of its range ("Best fit r: 4.40014  -4.40014/+15.5999" where the range is 0 to 20): Combine's
  robust result has no interval, and that is what it prints and writes then. The run says so; without the option
  the interval is the 68% one.

What Combine writes and hep-combine does not:

- the RooFit objects: `fit_b` and `fit_s` (`RooFitResult`), `nuisances_prefit`, and with `--saveNormalizations`
  (taken, with a line saying they are not written) `norm_prefit`, `norm_fit_b` and `norm_fit_s` (`RooArgSet`), and
  the `ProcessID0` that comes with them;
- `shapes_*/overall_total_covar` (`--saveOverallShapes`, refused);
- the saved toys: Combine's `toys` directory holds `toy_asimov` (with `-t -1 --saveToys`) or `toy_<n>` and
  `toy_<n>_snapshot` (with `-t N --saveToys`), a `RooDataSet` and a `RooArgSet`; `--saveToys` is refused, so
  hep-combine's `toys` directory is always the empty one Combine writes without it;
- in the extra bins of a channel without autoMCStats, Combine's errors (about 1e-9 of the rate's error, 7e-11 to
  3e-9 on the test cards) and their covariances (about 1e-17): hep-combine writes 0 there. Inside a channel, a bin
  where a process's template is empty is raised by Combine to 1e-9 of its rate too (`CropUnderflows`), and is 0 in
  hep-combine; no card checked has one;
- the statistics Combine leaves in each histogram (`fTsumw` and the three after it), which are those of how it
  filled the histogram, not of what it holds (20134.6 in one that sums to 141.9): hep-combine stores those of the
  contents. The mean and RMS ROOT prints from them are the same;
- with autoMCStats, Combine's pre-fit contents are about 2e-5 off the card's rates (1.8e-5 to 3.8e-5 of a yield on
  the test cards, while its `tree_prefit` holds the starting values exactly): hep-combine writes the card's;
- the error of the observed limit: Combine's `limitErr` in that row of AsymptoticLimits is the precision its
  search stopped at (0.0025 on a limit of 0.58), and 0 here, where the search runs to full precision.

Where a number is not Combine's, knowingly:

- Combine stops its fits at a tolerance of 0.1 by default: its best r is within about 5e-4 of the minimum (1.47988
  on a card where it has 1.47948 at a tolerance of 0.001, which is the number here; 4.39599 for 4.4 on one card
  with a nuisance held, the furthest seen), and a scan's deltaNLL is measured from its own best fit, some 5e-5
  above the minimum.
- With the best fit on an end of r's range Combine's Minos fails in some runs ("Minos error calculation failed
  for all the selected parameters"), in FitDiagnostics and in the `singles` of MultiDimFit, with `--X-rtd
  MINIMIZER_no_analytic` and without, and not in the same runs at every tolerance. With r at the top of its
  range FitDiagnostics fails in three of seven runs at Combine's default tolerance, one of which works at 1e-5,
  and the `singles` work in three at the default tolerance and fail in three at 1e-5; with the define
  FitDiagnostics fails in one run with r at 0 at the default tolerance, which works at 0.001. Combine's interval
  is then its failed one: the distance to the lower end of the range below, and Minuit's error above (`3
  -3/+0.469949` with `--rMax 3` on one card, where it has `3 -0.420158/+0` at 1e-5). Here the interval is the
  likelihood's crossing on the open side and 0 on the other, which is Combine's where its Minos works (-0.420154
  there, and -0.246073 against -0.246081 with `--rMax 2`).
- From a range of r far below the observed limit Combine prints the end of its search for it (above), and hep-combine
  the limit, with a line that says so.
- With `--robustFit 1` the ends of Combine's interval are as near the crossings as its search for them goes
  (`--setCrossingTolerance`): within 1e-3 in the runs compared, and within 1e-5 at a tolerance of 1e-6. With `--X-rtd
  FITTER_NEW_CROSSING_ALGO` its search stops within the minimiser's tolerance of the rise instead, and at the default
  tolerance an end is up to 0.1 from the crossing, in FitDiagnostics and in the `singles` (`-1.127/+1.377` for the
  `-1.222/+1.389` here on one card, `+1.419` for `+1.437` on another, `-1.11961/+0.600125` for `-1.22155/+0.6` with
  the upper end at the top of r's range); with `FITTER_DYN_STEP` one is 1.7e-3 from it. Both defines are taken here
  and change nothing.
- Combine's expected limits at a low confidence level, its numbers with a minimiser that does not minimise or with a
  limit on its calls that a fit reaches (`--X-rtd MINIMIZER_MaxCalls=50`), and its best fit with `--X-rtd
  MINIMIZER_no_analytic` at its default tolerance (all above). With `GSLMultiMin` the Combine compared ends in a
  segmentation fault; the run here is the same as with any minimiser.
- A card whose likelihood does not bound r (a `rateParam` without a range on the only background of the only
  channel) has no limit, and each tool prints a number that means nothing: 92.05 and 476619 on one such card.
- A `param` line with different errors up and down (`-0.5/+2`) has a symmetric constraint in the toys' observable.
- hep-combine's other commands (`fit`, `limits`, `significance`, `diagnostics`, `impacts`) fit without the ranges of
  the Gaussian nuisances, as FitDiagnostics does: they differ from Combine's limits and significance where a
  nuisance would end beyond 7 (or 4), and `hep-combine combine` is the one that follows each method.

With autoMCStats a process's MC error grows with its rate, so inflating a process can let the MC-stat parameters absorb
the data: a second minimum far from the first. `-M FitDiagnostics` looks for one and warns; `--deepest` fits from it.
Combine's fit can land in either.

## From a Combine workflow to hep-combine

| Step | hep-combine |
|---|---|
| `combine -M FitDiagnostics --saveShapes --saveWithUncertainties` | `hep-combine diagnostics` → `diagnostics.json` (fits, pulls, correlations, yields per process and bin) |
| pre/post-fit CSV and z-score input | `hep-combine diagnostics` → `fitDiagnosticsCSV.csv`, `fitDiagnosticsCSV_zscore.txt` |
| per-bin z-scores, saturated χ² | `hep-combine diagnostics` → `zscores.txt` |
| stacks per region group | `hep-combine diagnostics --groups groups.toml` → `stacks/prefit_*.pdf`, `stacks/fit_b_*.pdf` |
| `combineTool.py -M Impacts` + `plotImpacts.py` | `hep-combine impacts` → `impacts.json` (the same format) and `impacts.pdf` |
| `combine -M AsymptoticLimits` + `combineTool.py -M CollectLimits` | `hep-combine limits cards/*.txt --json limits.json` |
| `combine -M Significance [-t -1 --expectSignal 1]` | `hep-combine significance [--expected]` |
| the exclusion map | `hep-combine plot-limits limits.json --xsec xsec.csv` |

`groups.toml` lists plot groups and process merges with shell-style globs:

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

## What it implements

- **Datacard reading**: `bin`/`observation`, the process block, `lnN` (symmetric and asymmetric), `lnU`, `gmN`,
  shape systematics, `rateParam` (a number with an optional range, or a formula with its arguments; its bin and
  process are patterns when one of them has a `*`, and names as they stand otherwise, as in Combine: a bin and
  a process of the card, though not every bin has every process, and a line for a bin without the process, as
  `combineCards.py` writes them, scales nothing), `extArg` (floating, in a range, or held with `[const]`),
  `flatParam`, `param`, `autoMCStats`, `group` (`=` names one, `+=` adds to it), and `shapes` lines. After the
  `rate` line every line is a systematic, as in Combine, which skips there only a line of one word and a line
  that starts with `--`: one of the card's own keywords (a second `rate` line, a `bin` or a `shapes` line)
  stops with a message naming the line. Before it Combine reads only the lines that start with the card's own
  keywords and skips the rest, so a card may start with a title, as the cards `combineCards.py` writes do
  (`Combination of ...`); hep-combine skips those too, but stops on a line that reads as a whole systematic there
  (a name, a type and what the type takes), which Combine would drop without a word. `nan` and `inf` are no
  numbers of a card (an infinite end of a range is an open end), and the count of a `gmN` line is a whole
  number, 0 or more, written without a point (Combine reads it with Python's `int()`, and stops at `2.0`).
- **autoMCStats**: a line names a channel of the card, or a pattern with a `*` (one that matches nothing is
  read), and has up to three numbers. Combine makes no parameters on a card without a `shapes` line, which is a
  counting experiment to it, and none in a channel whose threshold is below 0; it stops where a line covers a
  channel that has a `shapes` line saying `FAKE`, and so does hep-combine, naming the channel.
- **Parameters** are made as Combine makes them (`ModelTools.py`): one variable for each name, by the first of
  its lines Combine comes to, which are the `param` lines, then the `extArg` lines, then the `rateParam` lines
  with a number, then the formulas. A `param` line makes its parameter at its mean and within 4σ of it, or
  within the `[min,max]` the line gives. An `extArg` line makes its own at its value (moved into its range if
  it is outside), and `[const]` holds it there in every fit. A `rateParam` line of a name made before it only
  says what the parameter scales; a formula of such a name is not made, and the parameter scales the rates its
  lines name; a formula can use a parameter that only a `param` line makes. Of several `rateParam` lines of one
  name, the line that sets the value and the range is the first in Combine's order, which goes through the
  (bin, process) pairs in the order the card first names them; without a range on that line the parameter has
  none. A `param` line on `r` is the signal strength's constraint and gives r its range in the fits, as in
  Combine: the line's own `[0,max]`, or 4σ around its mean where that starts at 0 (a range that does not start
  at 0 is refused: Combine then fits r below 0, or holds the background-only fit above it). A parameter that
  nothing depends on (an `extArg` that no formula uses, a `rateParam` none of whose bins has its process) is
  held: it is no parameter of Combine's fit, and as a flat direction it would leave the fit without errors. A
  `gmN` parameter and the Poisson parameter of one process's MC statistics have Combine's ranges.

  Some cards Combine reads without a word in a way that no card means, and hep-combine stops on them and says why:
  a rate that two lines of one parameter name (Combine multiplies it by the parameter twice), a name that is
  both a systematic of the rate table and a `param`, `rateParam` or `extArg` line (one variable in Combine,
  with the constraint of whichever line comes first), two different formulas of one name (Combine keeps the
  first), a `rateParam` or `extArg` named `r` (Combine's signal strength then scales what the line names too:
  r = 1.2 for 30 events on 5 + 20), an `extArg` whose bracket is neither `[min,max]` nor `[const]` (Combine
  makes `k extArg 2 [5]` a parameter in 2 to 5 that starts at 3.5), and a `param` line with a width of 0 or a
  range that holds nothing (RooFit says so and Combine goes on). A `rateParam` whose value is outside its own
  range stops both, and so does a formula without its arguments. A name on several lines of the rate table is
  one nuisance, in both, with the range of its first line's kind.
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
  Combine stops each search at 0.5% relative accuracy on r; hep-combine solves every crossing to 1e-6.
- **Significance**: √(2ΔNLL) between r = 0 and the best fit (r ≥ 0). `--expected` uses the Asimov dataset with
  r = 1 and nominal nuisances.
- **Diagnostics**: the background-only and signal-plus-background fits, pulls, correlations, and pre/post-fit
  yields per process and bin. Uncertainties come from linear propagation (exact for small changes,
  deterministic), or from `--toys N` draws as Combine does them: post-fit from the fit's covariance, pre-fit each
  parameter from its constraint, which for a Poisson constraint (a `gmN` line, an autoMCStats parameter of one
  process) is a gamma density, wider and more skewed than the normal one linear propagation assumes, and for a
  flat nuisance (`lnU`, `shapeU`) is uniform over its range. A bin's autoMCStats parameter is drawn with the
  others, as in the one normal draw Combine makes of all its fit's parameters, and in every draw the bin's MC
  error and each process's share of the shift are those of that draw's yields (`CMSHistErrorPropagator`). It
  has no range, in the fit or in the draws: Combine makes it in -7 to 7 and takes the range away for the fit,
  as it does for every Gaussian-constrained nuisance (`FitterAlgoBase::optimizeBounds`, in FitDiagnostics and
  MultiDimFit). Bin totals include the MC-statistical term.
- **Ranges**: these commands and the library's `Model` give a Gaussian nuisance and a global observable no
  range, and r no upper end, where Combine's limits and significances keep the ranges its parameters are made
  in. `hep-combine combine` has Combine's for each method (above), and `Model::with_combine_ranges` is the model
  of its limits and significances. The numbers are the same unless a fit pulls a nuisance beyond 7 standard
  deviations (4 for a `shape` line) or r beyond Combine's range.
- **Impacts**: each parameter's 68% profile-likelihood interval, and r refitted at both ends.
- **Z-scores**: each bin's observed count against its post-fit prediction (Poisson ⊗ Gaussian, integrated, no
  toys), and the saturated χ².
- **Plots**:
  - the 2D exclusion map: viridis cross-section upper limit, magenta expected ±1σ, black observed;
  - 1D limit bands;
  - stacks per region group with a data/background panel;
  - pulls and impacts.
- **Lint**: extreme lnN factors, same-sided factors (which make the likelihood non-convex), cells with MC error
  above their yield, and empty bins whose MC-stat parameter can pin them at zero.

Also read: multi-bin histogram channels, `shape` / `shapeN` / `shapeU` / `shape?`, `lnU`, `gmN`, rateParam formulas,
`extArg`, and autoMCStats below its threshold (per-process Gaussian and Poisson parameters).

Not yet: `gmM`, `trG`, `unif`, `dFD`, `constr`, `nuisance edit`, discrete profiling, parametric shapes, toy-based
(HybridNew) limits.

## `hep-combine validate`

`hep-combine validate card.txt` checks a card in three layers and exits with 1 if any finding is an error.

1. **The eleven checks of CombineHarvester's `ValidateDatacards.py`**, made on the numbers CombineHarvester holds
   (`ValidationTools.cc`). CombineHarvester replaces a shape process's rate with its histogram's integral, and that
   of a process in a RooWorkspace with what the workspace says, which hep-combine reads with hep-root (below). Its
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

   Constructs that Combine accepts but hep-combine does not are a separate `notSupportedByHepCombine` finding, not an
   error. `hep_combine::datacard::read` stays strict; this pass is a separate, tolerant reader.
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
hep-combine validate card.txt [--print-level 0..3] [--json report.json] [--official-json validation.json]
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
and ROOT 6.34.10) on 684 cards: the fixtures and the 258 cards the tests write, 149 synthetic cards, the 176 cards
in the `data` directory of Combine's repository, and 98 cards written to probe one behaviour each. On 524 the two
`validation.json` files are byte for byte the same, with the same printed summary (3,307 numbers on Combine's
cards alone); on 155 the tool stops and an `officialToolStops` finding says where; never does a finding say it
stops when it does not. The other 5 are the gaps below. (Now and then the tool crashes in ROOT's interpreter on
a card it reads when run again, a few times in these runs and on a different card each time; those were run
again.)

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
- `$MASS` defaults to 120, as in Combine and hep-combine. `ValidateDatacards.py` defaults to `*`; pass the same
  `--mass` to both when comparing.
- A workspace file of a `rateParam` or `extArg` line is looked for from the working directory, as
  CombineHarvester does: run `hep-combine validate` from where you would run `ValidateDatacards.py`.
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
- **FitDiagnostics files** (`hep-combine combine -M FitDiagnostics --saveShapes --saveWithUncertainties`), on seven
  synthetic cards and on probe cards with zero rates, FAKE and mixed channels, rate formulas, `-t -1`,
  `--skipBOnlyFit`, `--skipSBFit`: the same objects in the same order but for the RooFit ones listed above, the
  same tree branches in the same order. The data graphs and `tree_prefit` are identical; the Poisson errors are
  ROOT's to the bit (2213 counts, ROOT 6.34 and 6.38 on macOS arm64; on Linux the system's `exp` and `log` move
  the last bit of some, 2e-16). `total_covar`'s diagonal is the total's squared error to 1e-7 (the float a
  `TH2F` holds); with 20,000 toys on both sides every element is within
  0.029 of Combine's in units of sqrt(var_i var_j) (shape_auto; 0.024 on lowstat), the variances within 2.6%
  and the correlations within 0.024, and every process's bin errors within 1.5% (1.7% on lowstat). In the extra
  bins of a channel without autoMCStats the pre-fit values are Combine's to the bit. ROOT 6.34, ROOT 6.38 and
  uproot read every object alike.
- **Fits that end on a bound**: on a card with fewer events than its background, Combine has r = 0, the signal
  0 ± 0 and the backgrounds 18.003 ± 1.943 and 41.854 ± 3.10 in both fits (40,000 toys); hep-combine 18.003 ± 1.949
  and 41.854 ± 3.108 (20,000). From the inverse of the whole Hessian the signal was 0 ± 3.8 and the totals'
  errors almost twice Combine's. Where the whole Hessian has no inverse (a signal only in a bin without events,
  with no systematic of its own), the uncertainties are still those with r held at 0: 0.447 ± 0.103 and
  43.22 ± 3.48, Combine's 0.447 ± 0.102 and 43.22 ± 3.46. `rErr` is within 5e-4 of Combine's in 20 of 23 runs,
  three of them with r = 0; the others are Combine's two runs with `--forceRecreateNLL` (6e-3 and 7e-3 there,
  as its other numbers move with that flag) and a card whose likelihood is flat along a valley.
- **Card rules**: a card written by `combineCards.py -S` gives Combine's numbers. On four probe cards for the
  `param` and `rateParam` rules the background-only yields are Combine's to 5 digits (26.0771 and 190.9677;
  27.9176 and 120.6039 with a parameter stopped at 4σ; 39.000 and 156.000 against Combine's 38.9997 and
  155.9989; 27.687 and 150.000 against 27.6868 and 149.9999), and a card whose formula uses a `param`-made
  parameter has Combine's significance, 2.31591. Where one name has lines of two kinds the background-only
  fits are Combine's too: a `param` line and a formula (20.893, the parameter at 2.04454), a number and a
  formula (25 and 25), an `extArg` and a `rateParam` (60), an `extArg` held with `[const]` (20.314, the lnN at
  0.785893, and r = 8 with it). With a `param` line on r the fit is Combine's in the range the line gives:
  0.819898 with its interval and `rErr` (0.420986), and 2.73167 with the interval ending at the top of the
  range. A parameter that nothing depends on leaves Combine's r and errors (2 -1.11126/+1.23939, `rErr`
  1.16604).
- **Ranges**: the ranges of every parameter and global observable in the workspaces `text2workspace.py` makes of
  the seven test cards, of `gmN` lines with 0 to 40 events and of Poisson MC-statistics parameters with 1 to
  10, are Combine's to the digit. With a nuisance at the end of its range the numbers are Combine's, in its
  precision (1e-5 for a significance, 0.5% for a limit), on cards made to show each: a significance of 15.2075
  with an `lnN` nuisance at 7 (14.90 without the range), 10.2246 with a bin's autoMCStats parameter at 7
  (9.92), 10.7743 with a `gmN` parameter at the top of its range (10.76) and 10.2017 with a Poisson
  MC-statistics parameter at its top (9.94); limits of 3.4311 observed and 2.9062 expected where a control
  channel holds an `lnN` nuisance at 7 (2.52 and 3.24) and of 0.8543 and 1.8984 with a `shape` nuisance at 4
  (1.04 and 2.38). Where a `gmN` observable cannot follow its parameter, all five expected limits are those of
  Combine's dataset (2.5801, 2.9741, 3.6094, 4.5877, 5.8104; the median is 2.34 where the observable follows
  all the way). With `--setParameterRanges` on a `rateParam` the significance is Combine's 4.26616. A value that
  the option leaves outside its range: with the background's `lnN` nuisance in 0.5 to 1 on 30 events on 5 + 8,
  the significance on the Asimov dataset of r = 1 is Combine's 1.09981 (1.09986), 5.58788 in both with the
  nuisance held and 4.68406 in both with it fitted, and FitDiagnostics has the trees it has without the range in
  both (`nll_min` -10.1488 and -17.6527). A `param` parameter left outside gives Combine's 4.63735 (4.63734) and
  its 4.08042 -1.13932/+1.34085 (4.08 -1.1389/+1.34127). A `rateParam`, a `gmN` and an `lnU` parameter left
  outside are refused, where Combine has 2.36383, 2.12522 and 3.43795, and with a value in the range the numbers
  are Combine's (3.91337, 2.69681 against 2.69682, 3.43795). A range of one value: with `bk=0.5,0.5` and the
  nuisance set there the significance is Combine's 5.10266 (5.10267), the same as with it frozen, and the limit
  6.4960 (6.5021); with `SF=2,2` on a `rateParam` at 1 the significance (3.11713), the saturated statistic
  (6.49982), MultiDimFit's `+2.800 -1.030/+1.163` and the significance on the Asimov dataset (0, and 1.19215 with
  the parameter set and frozen) are Combine's, and so are those of a `gmN`, an `lnU` and an `extArg` parameter
  (2.85822, 4.27506, 2.85822) and FitDiagnostics with each. Refused, where Combine has 4.55754 (a nuisance that is
  elsewhere), 3.70505 (a `param` parameter that is) and a failed fit (a `param` parameter in FitDiagnostics and
  MultiDimFit, 3.60036 -1.13925/+1.34091 once it is frozen, 3.6 -1.1389/+1.34127 here). One case runs here where
  Combine does not: FitDiagnostics on a card whose only parameter beside r has such a range, where Combine
  10.3.1 ends in a segmentation fault and hep-combine has the fit with the parameter held (2.8 -1.02982/+1.1631,
  Combine's 2.8 -1.02967/+1.16321 with it frozen). Where a name
  is on a `shapeN` line and then on a `shape` line the limits are those of a nuisance in -7 to 7 (Combine: 0.7500
  observed and 1.6484 expected; hep-combine 0.7489 and 1.6501), and of one in -4 to 4 with the lines exchanged
  (0.6518 and 1.4453; 0.6510 and 1.4449).
- **The range of r**: with 30 events on 5 + 8, `--rMax 2 --setParameterRanges r=0,10` in either order, and
  `r=0,3:r=0,10`, give Combine's 4.40015 -1.22802/+1.39707 (4.4 -1.22798/+1.397), and `r=0,10:r=0,3` ends at 3 in
  both. `--expectSignal 6` makes the dataset of r = 6 where the range reaches it (a significance of 4.73434 in
  both) and that of r = 5 with `--rMax 5` (4.21661 in both). A grid of four points in 1 to 5 has Combine's
  deltaNLL to 2e-5 (0.285038, 1.55477, 3.42513, 5.64934), by `--setParameterRanges r=1,5` and by `--rMin 1
  --rMax 5`, and to 9e-5 on the Asimov dataset, which both make at r = 1 there. Where r starts: with `--rMax 20
  --setParameterRanges r=0,8` Combine's MultiDimFit has r = 4 and its interval from there, and 6.37812 for the
  saturated statistic with `r=0,3`; both are refused here, and with `--setParameters r=1` the two agree (4.399
  -1.227/+1.398 against 4.400 -1.228/+1.397, and 1.32139 against 1.32136), as they do on the Asimov dataset of
  `--expectSignal 1` (1.000 -0.832/+0.930 in both) and on a grid from 2 to 6 started at r = 3 (deltaNLL to 4e-5).
  `--rMin 20 --rMax 30` is the range asked for in both: a grid of five points has Combine's deltaNLL to 1e-5
  (1.99313, 5.97668, 9.94309, 13.8807, 17.7816 above r = 20).
- **The command line**: where Combine refuses a command line or reads it its own way (an option given twice, a
  value on a flag, `--robustHesse` with each kind of word, `--algorithm` in GoodnessOfFit and in MultiDimFit,
  `-m 125.0`, `125.5` and `125.09`, `-s -1`, the runtime defines that change no number, a comma at the end of
  `--setParameters`, `-m125`, `-t-1`, `-MSignificance`, `-v0`, `-n=x`, `-m=125`, a bare `--`, a datacard given
  twice, `-vv`, `-v 1.5`, `--robustFit 2`, `--stepSize x`, a short option where a value is due as in `-n -m`,
  `-n -t -1`, `--setParameters -t` and MultiDimFit's `-n -P`, and the words that are values there: `-n --rMax`,
  `-n -m125`, `-n -1`, and `-n -P` outside MultiDimFit; in MultiDimFit a `-P` after `--stepSize`, `--robustFit`,
  `--robustHesse`, `--points`, `--algo` and `--setParameters`, which is a missing value, and after `--rMin`, `-t`,
  `--cl`, `-m` and `--cminDefaultMinimizerStrategy`, which is no number; `--name=`, `--rMax=`, `--bogus=`, `--=`,
  `-n --x=` and `--name --rMax=`; an empty word for `-v`, `--stepSize` and `--cl`, and for `--robustFit` and
  `--robustHesse`, where it is true; `--stepSize inf` and `nan`; 1e39 for `--stepSize`, `--cl`, `--expectSignal`,
  `-m` and `--fixedSignalStrength`, 3000000000 for `-t` and `--numToysForShapes`, 5000000000 for `--points`;
  `-NaN(abc)` and `-INFINITY` for `--stepSize`, and `nan(`; twenty-four names of minimisers and fallbacks, of
  which thirteen stop Combine; twenty-six values of a define, among them `1.5`, `1x`, `x1`, ` 1`, `+-1`,
  `4294967296` and `99999999999999999999`; a text a hair to either side of the middle between two floats for
  `--cl` and `--rMax`, and to one side of it for `-m` and `--rMin`; `--points -0`) the two stop or run alike,
  with boost's message, or Combine's, where there is one, and their files have the same names and the same
  `mh`: for 196 values that boost cannot read, of every kind of option, the words are the same in both. Where
  Combine goes on without a word and hep-combine stops (a value that is no number, a pattern of names, `--saveNLL`,
  `-t -3` in GoodnessOfFit) the message says what was not done. With a name of a minimiser that Combine does not
  know on the same line, Combine's words for the name come first in both where what is refused is a value
  (eighteen lines), as its words for an unknown method do, and boost's for a value it cannot read; an option that
  is not taken stops the run first here (`--saveNLL`, `--saveToys`, `--saveOverallShapes`), and so does a method
  (`-M HybridNew`). What Combine's method does not have (`--run bogus`, `--algo bogus`, an empty `--algo`,
  GoodnessOfFit without one) stops both, after the name of a minimiser and before a value that is refused here
  (fifteen lines). `-m 1e-40`, `-m 1e-46` and `-m 0x1p3` are read as boost 1.83 reads them on Linux (in a
  container: 9.99995e-41, 0, and no number), where the Combine compared, on macOS, stops at the first two and
  reads 8.
- **The runtime defines**: Combine 10.3.1 reads 45 defines under the names taken here. `MINIMIZER_no_analytic` is the
  one that is read here too (above), and `MINIMIZER_MaxCalls` is a number. Each of the other 43, and
  `MINIMIZER_analytic`, which it no longer reads, was set to 0 and to 1 in Significance and in FitDiagnostics on three
  kinds of card (histograms with bin-wise statistics, histograms without, and counts in four channels with `lnN`,
  `gmN`, `lnU`, `rateParam` and `param` lines), 528 runs of each tool. Combine's numbers are those of the run without
  the define to 2e-4, but for `ADDNLL_ROOREALSUM_BASICINT=0` and `ADDNLL_ROOREALSUM_KEEPZEROS=0` on the first card,
  which stop the run here (so does `ADDNLL_ROOREALSUM_BASICINT=-1`, which Combine reads as off, and `=0x1`, which is 0
  to `atoi`; `=2` and `=1x` are on in both). The numbers here are the same in every other run. With `--robustFit 1`
  two of them move the ends of Combine's interval, `FITTER_NEW_CROSSING_ALGO` and `FITTER_DYN_STEP` (above; run in
  FitDiagnostics and in the `singles`, with the upper end at the top of r's range and with `MINIMIZER_no_analytic`).
  With `MINIMIZER_MaxCalls=5` Combine's fits end early in all five methods (an observed limit of 3.4000 for 3.6532, a
  goodness of fit of 1.47342 for 0.225063, "MultiDimFit failed"), with 50 in some ("Fit failed." on each of the three
  cards, a significance of 1.02899 for 1.07474), with 100 in FitDiagnostics on one of them, and from 200 to 9999999
  they are the ones without. Seven defines that are off in Combine, set to 0, and a define given twice
  (`OPTIMIZE_BOUNDS=0` and then `=1`, and the other way round) leave Combine's numbers, or change them, as they are
  taken or refused here.
- **The robust fit**: with `--robustFit 1` FitDiagnostics has Combine's interval on nine cards, each end within
  1e-3 of Combine's: 4.40014 -1.22111/+1.38856 against 4.4 -1.22155/+1.38871 with 30 events on 5 + 8 (Combine has
  -1.2217/+1.38858 with `--setCrossingTolerance 0.000001 --stepSize 0.01`, -1.22156/+1.3887 with its other search,
  `--X-rtd FITTER_NEW_CROSSING_ALGO`, at a tolerance of 1e-5, and Minos -1.22798/+1.39704); +0.893558 against
  +0.893639 with 12 events and +0.409004 against +0.40886 with 6, where r is 0; on four channels 1.47988
  -1.37111/+1.4368 against 1.47948 -1.37135/+1.43713 (which are the digits of Combine's other search at 1e-5), and on
  histograms with autoMCStats the ends 0.93704 and 2.92259 against 0.93736 and 2.92272 (the best fits are 1.5e-3 apart
  there, by Combine's tolerance).
  With `--rMax 5` the upper end is the range's in both (-1.22126/+0.600125 against -1.22155/+0.6), and with
  `--rMax 3`, where r ends, the lower one is the crossing in both (-0.415825 against -0.416138). The two agree as
  well on the Asimov dataset of r = 1 (-0.827844/+0.924649 against -0.827783/+0.924797), with a nuisance held
  (-1.13324/+1.33264 against -1.1331/+1.33323), and with `--robustHesse 1`, where the interval is the range.
  MultiDimFit's `singles` have the same ends (`+4.405 -1.227/+1.384` around Combine's own best fit, `+4.400
  -1.222/+1.389` here), and its grid is not changed by the option in either (deltaNLL to 5e-5). With nothing but
  r to fit Combine has `2 -2/+18` on a card without a nuisance (`2 -2/+3` with `--rMax 5`, `1 -1/+19` on the
  Asimov dataset of r = 1), `4.4 -4.4/+15.6` with both nuisances held, `1.90926 -1.90926/+18.0907` with
  autoMCStats alone, `4 -4/+16` with an lnN and a gmN nuisance held and `4.4 -4.4/+15.6` with a rateParam held,
  the same in `singles`, and rErr for limitErr: hep-combine the same in each. With autoMCStats alone and
  `--X-rtd MINIMIZER_no_analytic` Combine's search works, 1.9079 -0.77168/+0.853217, and the ends here are within
  6e-4 of those (1.90927 -0.77252/+0.851876; Combine's fit of r and eight bin parameters stops 1.4e-3 short of
  the best r). `--robustHesse 1` on those cards has Combine's `2 -2/+18` with rErr 1.09566 against 1.09567, and
  within 1e-3 on the others.
- **The error level without the analytic minimisation**: with `--X-rtd MINIMIZER_no_analytic` and Combine at a
  tolerance of 1e-5, FitDiagnostics has Combine's interval and `rErr` on seven cards, the ends within 2e-4 and `rErr`
  within 5e-5 (Combine's numbers first): 4.40001 -1.22142/+1.38889 and 1.29256 against 4.4 -1.22155/+1.38871 and
  1.29255 with 30 events on 5 + 8 (without the define 4.4 -1.22784/+1.39718 and 1.2997 against -1.22798/+1.397 and
  1.29969); on four channels 1.47949 -1.37135/+1.43711 and 1.38585 against 1.47948 -1.37135/+1.43713 and 1.38587; on
  histograms with autoMCStats and four nuisances 1.8963 -0.958924/+1.02644 and 0.989069 against 1.89632
  -0.958965/+1.0264 and 0.989078, and with autoMCStats alone 1.90929 -0.772483/+0.851896 and 0.809945 against 1.90927
  -0.77252/+0.851876 and 0.809943; without a nuisance 2.00001 -1.02434/+1.15638 and 1.0834 against 2 -1.02447/+1.15628
  and 1.0834; with a gmN nuisance 4.4 -1.45273/+1.51238 and 1.45628 against -1.4527/+1.51234 and 1.45632; where r ends
  on 0, +0.40886 and 0.572765 against +0.40886 and 0.572766. At the top of `--rMax 3` Combine has 2.99998 -0.416124 at
  its default tolerance, against 3 -0.416138, and at 1e-5, where its Minos fails, an `rErr` of 0.465063 against
  0.465062. On a card with Poisson and Gaussian MC-statistics parameters Combine has 2.31899 -1.46687/+1.65447 at a
  tolerance of 0.001 and hep-combine 2.31912 -1.46706/+1.65406. The two agree as well on the Asimov dataset of r = 1
  (-0.827763/+0.924925 against -0.827783/+0.924797), with a nuisance held (-1.12047/+1.22056 against -1.1205/+1.2205),
  with a constrained `rateParam` held (-1.01796/+1.12086 and 1.06032 against -1.018/+1.12079 and 1.06032) and with a
  `shapeU` nuisance (-0.931318/+0.994824 and 0.960435 against -0.931331/+0.994819 and 0.960438); the background-only
  fit of `--skipSBFit` is the one without the define in both. The `singles` of MultiDimFit have the same ends on five
  cards, to the three digits they print or one off in the last (1.22142 prints as 1.221, and 1.22155 as 1.222). In the
  fit results Combine saves, on five cards, the errors of the parameters off their bounds are 0.9944 to 0.9946 times
  those without the define, and their covariances 0.989 times where they are not 0: the square root of twice the
  level, and twice the level. The errors of the saved shapes follow: with the same seed Combine's post-fit errors are
  0.9942 to 0.9953 times those without the define on one card (where its two fits stop 0.004 apart in r, at its
  default tolerance), and 0.9937 to 0.9944 times here. With `--robustFit 1` beside the define the two agree as without
  it. `--robustHesse 1` has its own error, which the define does not scale, and Combine's moves with where its fit
  stops, as the points it measures the likelihood at do: 1.30737 at its default tolerance, 1.30526 at 1e-5 and 1.30521
  with the define, for 1.30743 here; on four channels 1.43113, 1.43046 and 1.43103, for 1.43392.
- **Datasets**: on the Asimov dataset of `--expectSignal 30` the significance is Combine's 12.524 (r's range ends
  at 20) and 16.9627 with `--rMax 40`; 1.88739 with `--setParameters r=2`. On the frequentist Asimov dataset
  (`-t -1 --toysFrequentist --expectSignal 1`) 1.00873 against 1.05813 on the pre-fit one, 1.00397 with
  `--bypassFrequentistFit`, a limit of 2.2611 with its median at 2.2578, and MultiDimFit's
  `+1.000 -0.992/+1.173`. A grid scan's deltaNLL on that dataset is within 0.0014 of Combine's, and within
  4e-6 once Combine runs at a minimiser tolerance of 0.001 (its fit makes the dataset), on a card with
  autoMCStats and on one with Poisson MC-statistics parameters.
- **Goodness-of-fit toys**: of 400 toys on one bin with a free signal, 206 have a statistic above 0 where
  Combine has 205 (187 to 220 in four seeds), and 74 against 68 with `--expectSignal 1`: generated at the best
  fit of r, as they were, 4 had. The toys' distributions agree with Combine's in two-sample Kolmogorov-Smirnov
  tests on a counting card, a card with a `shape` nuisance and one with autoMCStats (p from 0.09 to 1.0 in nine
  comparisons). With a nuisance held away from its observable the statistic on the data is Combine's (0, where
  Combine has 1.1e-05 and the constraint was counted before: 1), and with one kept from it by a range (0.280677
  in both, Combine at a tolerance of 0.001). The toys with a held nuisance have a mean of 0.586 over 500 where
  Combine's have 0.590 ± 0.065 (KS p = 0.98; 1.59 before), and with a nuisance in a range p = 0.93.
- **FitDiagnostics with parameters set or held**: `nll_min` and `nll_nll0` are Combine's to its six digits with
  `--setParameters` of a nuisance (-0.126262, -0.61721, -0.490948) and with the nuisance held as well, and the pre-fit
  shapes are those of the values set; the trees have Combine's branches with one nuisance held and with all of them,
  where its background-only fit is its failed one; so they do on cards with no nuisance, with a `rateParam` alone and
  with autoMCStats alone (there `nll_min` is -0.586855 in both; with `--X-rtd MINIMIZER_no_analytic` both have a fit
  instead, with the bins' parameters within 5e-4 of each other, and a `shapes_fit_b`). The uncertainties of the shapes
  with a nuisance set to 3 agree in 20,000 toys (a background of 17.576 ± 9.559 against ± 9.545). With `--robustHesse
  1` `rErr` is 1.30743 against Combine's 1.30737, 0.7612 against 0.7604 with r at 0, and 0.9969 against 0.9978 on the
  card with autoMCStats, with the same interval to each end of the range.
- **autoMCStats lines**: a threshold of -1 gives the significance of the card without the line in both (21.1489,
  and 11.0718 against 11.0717 with a threshold of 0); a counting card with the line has Combine's 1.88739; with
  the line on the channels of histograms only, a card that mixes them with a `FAKE` channel has Combine's
  2.19122, and both stop where the line covers the `FAKE` channel.
- **Limits with the best r beyond its range**: 150 events on 5 + 20 have r = 26, and Combine's observed limit is
  34.366 in its default range and 30.467 with `--rMax 40`; hep-combine's 34.406 and 30.494. Where the search for the
  expected limits has widened the range first: on 30 events on 5 + 8 with `--rMax 3` Combine has 6.8030 (6.8040 in
  its default range) and 7.4214 with `--run observed`; hep-combine 6.8080 and 7.4162. On 60 events with `--rMax 6`,
  14.1744 and 17.8096 against 14.1674 and 17.8285; with `--rMax 1`, 14.1483 against 14.1698; on 100 events with
  `--rMax 2`, 27.2233 against 27.2602, and with `--rMax 5 --noFitAsimov`, where the search stays below 5, 47.3382
  against 47.3636. The top the search leaves is Combine's to its six digits in one of two traces compared
  (9.49884) and 0.4% from it in the other (9.506 for 9.468: a step of Combine's ends 0.0051 from the level there,
  and its search stops within 0.005). With nothing to stop the searches (`--rAbsAcc 0 --rRelAcc 0
  --cminDefaultMinimizerTolerance 0`) Combine's limits are the crossings to the digits it prints, and the same
  here: 6.8080, and 1.3134, 1.7578, 2.4732, 3.5432, 4.9347 expected. From a top far below the limits Combine's
  steps meet their relative accuracy before they reach the median: with `--rMax 0.01` its median is 2.0000 (for
  2.4732) and its observed limit 6.8029 (6.8080 here), and with `--rMax 0.001` the steps end at 0.2, no expected
  limit is printed, the range stays at 0.21 and the observed limit is 11.5069 (11.5123 here, which prints the
  expected limits as they are). Where Combine's search for the observed limit ends: with 30 events and `--run
  observed`, from `--rMax 0.5`, `0.3`, `0.2` and `0.1` Combine has the limits measured from those tops (10.9768,
  11.3352, 11.5201, 11.7214, against 10.9881, 11.3481, 11.5291, 11.7107), and from `--rMax 0.05` and `0.007` the
  ends of its search, 6.2874 and 0.8925, for 11.8016 and 11.8798; with 100 events 53.3052 and 56.2969 from `--rMax
  3` and `2` (53.2599, 55.9466), and its ends 46.0422 and 47.1049 from `1.3` and `0.5` (57.7307, 59.7309). With 6
  events, whose best r is 0, 1.2658, 1.2665, 1.2682 and 1.2661 from `--rMax 1`, `0.3`, `0.05` and `0.02` (1.2671),
  and the ends 0.7180, 0.9371 and 0.0791 from `0.015`, `0.01` and `0.001`. Every end is in the range the run's
  line gives for it, and every run of Combine that ended before the limit has the line. With the expected limits
  first, `--rMax 0.0001` leaves both ranges where they are: Combine prints 0.0123 (30 events) and 0.0084 (6
  events) and no expected limit. A confidence level: 13.2441 against 13.2383 for `--cl 0.999999`, 4.7401 against
  4.7370 for 0.6 and 4.4296 against 4.4008 for 0.5, just above the best r of 4.4; with 6 events 0.1903 against
  0.1900 for 0.3. As a float: 14.3440 against 14.3295 for `--cl 0.9999999` (the double's limit is 14.4188), and
  14.6662 against 14.6811 for 0.99999994 and for 0.99999997, which are one float.
- **Draws with autoMCStats**: on a card made to show them (an lnN of 4.0/0.5 on a background whose MC error is
  larger than its content), the pre-fit error of the signal in that bin is 0.193 to 0.196 in six runs of 20,000
  toys and 0.195 to 0.198 in Combine's four, and the post-fit error of the bin's total 6.7 to 10.6 against
  Combine's 6.0 to 9.9 in eight (a quantity with a heavy tail). With each process's share fixed at the card's,
  and the bin's parameter at its best value for every draw, they were 0.8 and 3.9 to 5.8. Where a bin's
  parameter ends beyond 7 (400 events on 105 ± 20: 8.562 in the background-only fit, as Combine's), the error
  of the total is 12.03 to 12.15 in four runs of 20,000 toys and Combine's 12.04; before the fit 20.02 to 20.22
  against 20.09, and in the signal-plus-background fit 13.55 to 13.69 against 13.62.
- **Impacts:** at tight tolerance, the same intervals and Δr within 1%. hep-combine's interval ends are the exact
  ΔNLL = 0.5 crossings; Combine's robust fit stops at about ΔNLL = 0.494.
- **Z-scores:** the same saturated χ² as a toy-based z-score tool, and per-bin z-scores within its toy precision.
- **Rust and Python** agree to 1e-15 in the likelihood. The Python reference stops at the rules of 0.2: it does
  not skip a card's title lines, reads the lines after the `rate` line and makes parameters by its earlier
  rules, draws a flat nuisance as a normal one, takes the whole Hessian for a fit on a bound, keeps each bin's
  autoMCStats parameter at its best value in every draw, and has none of Combine's ranges.

**Cards with several minima.** If `hep-combine fit --starts N` lists more than one minimum, a fit can stop in either
of them. Combine's Minuit follows the minimum it reaches from its starting point. hep-combine fits every point of a
limit or impact scan from two starts, the nearest earlier solution and the best fit, and keeps the deeper
minimum. Its numbers are therefore the profile likelihood's, and they don't depend on the order in which points
are visited. On such a card the two tools can disagree, by tens of percent on an observed limit. Started in the
same minimum, they agree; this was checked on such a card to 4-5 digits. `hep-combine lint` flags the usual cause,
same-sided lnN factors.

`references/` holds the generic comparison scripts: `extract_fitdiagnostics.py` turns a Combine
FitDiagnostics file into JSON, and `compare_with_combine.py` compares. `references/validate_datacards/` holds how
`ValidateDatacards.py` itself is built and run for the comparison above.

## Security and trust boundaries

- **Binary ROOT files (`hep-root 0.4.0`):** `hep-combine` is `#![forbid(unsafe_code)]` and validates ROOT file headers, directory/key byte counts (`fNbytesInfo`, `fNbytesKeys`, key `fNbytes`/`fObjlen`), and decoded `RooWorkspace` collection sizes before opening or allocating (`256 MiB` header cap). Because `hep-root 0.4.0` parses binary ROOT streams directly, untrusted or crafted `.root` files should still be validated or processed in an isolated/memory-bounded environment.
- **Interchange formats (`pyhf` vs HS3 `v0.2`):** `hs3 --to-hs3` preserves full Combine semantics losslessly (with finite numeric bounds for ROOT `RooJSONFactoryWSTool`). `hs3 --to-pyhf` refuses constructs `pyhf v1.0.0` cannot represent faithfully (nonlinear/general `rateParam` formulas, `gmN`, Combine per-process `autoMCStats`, masked channels, bifurcated Gaussian `param`s) and prints explicit warnings to `stderr` for approximate mappings (asymmetric `lnN` `normsys`, Gaussian `autoMCStats` `staterror`).

Licensed under the MIT license. Source: <https://gitlab.cern.ch/dgrove/hep-combine>.
