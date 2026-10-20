# cardfit

Read a CMS Combine datacard and fit it: the same likelihood Combine builds, with every step visible, in under
a second for a 456-bin counting card. No ROOT or Combine installation: the shapes files are read with
[`hep-root`](https://crates.io/crates/hep-root). The repository also holds the Python reference it was validated
against (`python/`), with the same commands.

```sh
cargo install cardfit
cardfit summary card.txt
cardfit lint    card.txt                         # predicts fit trouble before any fit runs
cardfit fit     card.txt --fix r=0 --starts 40   # background-only, from 41 starting points
cardfit fit     card.txt --fix r=0 --json fit.json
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

The Python reference: `cd python && pip install -e '.[shapes]'`, then `python -m cardfit` with the same
arguments.

## What it implements

- **Datacard reading**: `bin`/`observation`, the process block, `lnN` (symmetric and asymmetric), `rateParam`
  (a number with an optional range, wildcards allowed), `param`, `autoMCStats`, `group`, and `shapes` for
  one-bin channels. Anything else stops with a message naming the line, never a silent skip.
- **The likelihood**: Poisson per bin × Gaussian constraints, with Combine's exact asymmetric log-normal
  interpolation (`CombineMathFuncs.h logKappaForX`, v10.3.1). `autoMCStats` as Barlow-Beeston-lite, with each
  bin's parameter profiled in closed form (as Combine's analytic minimiser does). The gradient is analytic.
- **The fit**: L-BFGS-B, then Newton steps with the Hessian, then errors from its inverse. The Hessian's
  eigenvalues and eigenvectors are kept, so the least-constrained directions can be named. `--starts N`
  fits from N random points and lists every distinct minimum.
- **Lint**: extreme lnN factors, same-sided factors (which make the likelihood non-convex), cells with MC
  error above their yield, and empty bins whose MC-stat parameter can pin them at zero.

Not yet: multi-bin shapes and shape systematics, autoMCStats below its threshold (per-process parameters),
`gmN`, `lnU`, rateParam formulas, discrete profiling, limits and significances.

## Validation

Checked against Combine v10.3.1 on a real 456-bin, 21-process analysis card: at Combine's best-fit point the
two give the same post-fit yields in every channel to the precision Combine stores, and the Rust and Python
implementations agree to 1e-15 in the likelihood. `references/` holds the generic comparison scripts
(`extract_fitdiagnostics.py` turns a Combine FitDiagnostics file into JSON; `compare_with_combine.py` compares).

Licensed under the MIT license. Source: <https://gitlab.cern.ch/dgrove/cardfit>.
