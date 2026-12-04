# hep-combine (Python)

Native Python bindings (`hep_combine`) for the pure safe Rust [`hep-combine`](https://gitlab.cern.ch/dgrove/hep-combine) CMS Combine statistical analysis and combination engine — with **zero ROOT, CMSSW, or third-party Python runtime dependencies**.

> **Disclaimer — Unofficial Implementation (R&D Use Only):** `hep-combine` is an **independent, unofficial** implementation of CMS Combine and is not affiliated with or endorsed by the CMS Collaboration or the official Combine development team. **Results computed with `hep-combine` are not certified for published analyses** and should not be used directly as final collaboration results. Use `hep-combine` as an ultra-fast R&D, iteration, and datacard-debugging engine to get your datacards and studies in order in a fraction of the time, then run your finalized datacards through official [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) for final published numbers.
>
> The underlying Rust engine has been extensively cross-checked directly against **CMS Combine `v10.3.1`** (and `CombineHarvester` `ValidateDatacards.py` on ROOT `6.34.10`); see the parity summary below. If you observe any unexpected behavior or discrepancy relative to official Combine, please report it to the developer by opening an issue on [GitLab](https://gitlab.cern.ch/dgrove/hep-combine/-/issues) or [GitHub](https://github.com/derekgrove/hep-combine/issues).

- **Exact CMS Combine likelihood:** Reads text datacards, ROOT shape histograms, and binary `RooWorkspace` files directly via [`hep-root`](https://crates.io/crates/hep-root) (validated against `v10.3.1`, aligned through `v11.1.0`).
- **GIL-free multi-core Rust:** Every compute-heavy method (`fit`, `limits`, `significance`, `impacts`, `profile_scan`, `multidim_singles`, `parametric_fit`, `envelope_scan`, `bias_study`) releases the Python GIL while Rayon optimizes across CPU cores.
- **Typed API & provenance:** One-shot `api_fit`, `api_limits`, and `api_significance` helpers stamp FIPS 180-4 SHA-256 input digests and crate versions into returned dicts, and structured Rust errors map directly to Python `OSError`, `ValueError`, `NotImplementedError`, and `RuntimeError`.
- **Full PEP 561 type annotations:** Ships `py.typed` and `__init__.pyi` stubs for IDE autocompletion and `mypy` / `pyright`.

## Installation

```bash
pip install hep-combine
```

Requires Python 3.9 or later with zero external Python dependencies. Pre-built `abi3` wheels are published for Linux (`manylinux_2_28` `x86_64` and `aarch64`) and macOS (`universal2`).

To build from source (requires Rust `>= 1.91` and `maturin`):

```bash
cd bindings/python
pip install maturin
maturin develop --release
```

## Quick Start

### Datacards (`Model`, `FitResult`, and Provenance Helpers)

```python
import hep_combine

# One-shot helpers returning structured dicts with SHA-256 provenance
fit_summary = hep_combine.api_fit("card.txt", mass="125")
lim_summary = hep_combine.api_limits("card.txt", mass="125", blind=True)
sig_summary = hep_combine.api_significance("card.txt", mass="125", expected=True)

# Reusable compiled model (or load from a string with Model.from_text(...))
model = hep_combine.Model.load("card.txt", mass="125")
print(model.summary())

fit = model.fit()
print(fit.converged, fit.nll, fit.edm)
print(fit.table())

lim = model.limits(cl=0.95, qtilde=True, rule="CLs", blind=True)
sig = model.significance(expected=True)
imp = model.impacts()
scan = model.profile_scan(points=25)
singles = model.multidim_singles(do_95=True)

# Standalone offline HTML5 reports & uncertainty pruning
with open("datacard.html", "w") as f:
    f.write(model.datacard_html("Analysis Datacard"))
with open("covariance.html", "w") as f:
    f.write(fit.covariance_html("Post-Fit Covariance"))

pruned_model, report = model.prune(min_lnn_effect=0.005)
```

### Parametric & `RooMultiPdf` Workspaces (`Workspace`)

```python
import hep_combine

# Reads binary .root RooWorkspace, declarative .toml/.json, or HS3 v0.2 JSON
ws = hep_combine.load_workspace("workspace.root")
print(ws.summarize())

hs3_json = ws.export_hs3_json()
fit = ws.parametric_fit()
print(fit.table())

# RooMultiPdf discrete-profiling envelope scan (+ Laplace-BMA) & M x M bias study
env = ws.envelope_scan(n_points=25, strategy="auto")
print("68% envelope interval:", env["interval_68"])

bias = ws.bias_study(n_toys=100, injected_signals=[0.0, 1.0])
print(bias["summary_table"])
```

### Histogram `AutoRebin`

```python
import hep_combine

edges = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
bkg = [50.0, 40.0, 20.0, 4.0, 1.0]
bkg_w2 = [50.0, 40.0, 20.0, 4.0, 1.0]

rebinned = hep_combine.auto_rebin(edges, bkg, bkg_w2, min_yield=5.0, max_rel_err=0.25)
sig_rebinned = hep_combine.apply_rebin_map(
    edges,
    [2.0, 3.0, 5.0, 6.0, 4.0],
    [0.4, 0.6, 1.0, 1.2, 0.8],
    rebinned["merge_map"],
)
```

## Validation & Parity with CMS Combine `v10.3.1`

Cross-checked directly against standalone **CMS Combine `v10.3.1`** containers (and `CombineHarvester` `ValidateDatacards.py` on ROOT `6.34.10`):

| Quantity / Workflow | Measured Agreement vs CMS Combine `v10.3.1` |
|---|---|
| Pre- & post-fit yields (`FitDiagnostics`) | `<= 1e-7` (post-fit nuisance values & errors to `4` decimal places) |
| `AsymptoticLimits` (obs & all 5 expected quantiles) | `5` significant digits (at tightened Combine tolerances) |
| `Significance` (observed & Asimov expected) | `<= 1e-6` |
| `MultiDimFit` 1D scans & `1,786`-bin `singles` | `<= 4e-5` on `1,786`-bin endpoints; `<= 2e-5` on `deltaNLL` |
| Profile-likelihood `impacts` | `<= 1%` on intervals and Δr (`hep-combine` solves exact `ΔNLL = 0.5`) |
| `ValidateDatacards.py` (`--official-json`) | **524 / 684** cards byte-for-byte identical (`3,307` numbers; `155` stop matches) |

## Documentation & CLI

Full documentation, statistical method notes, validation comparisons, and CLI workflows (including the drop-in `combine` binary on [`crates.io`](https://crates.io/crates/hep-combine)) live in the repository [`docs/`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md).

## References

- CMS Collaboration, *The CMS statistical analysis and combination tool: COMBINE*, Comput. Softw. Big Sci. 8 (2024) 19 (`arXiv:2404.06614`). <https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/>
- G. Cowan, K. Cranmer, E. Gross, O. Vitells, *Asymptotic formulae for likelihood-based tests of new physics*, Eur. Phys. J. C 71 (2011) 1554 (`arXiv:1007.1727`).
- P. D. Dauncey, M. Kenzie, N. Wardle, G. J. Davies, *Handling uncertainties in background shapes: the discrete profiling method*, JINST 10 (2015) P04015 (`arXiv:1408.6865`).
- R. Barlow, C. Beeston, *Fitting using finite Monte Carlo samples*, Comput. Phys. Commun. 77 (1993) 219; J. S. Conway (`arXiv:1103.0354`).
- L. Heinrich, M. Feickert, G. Stark, K. Cranmer, *pyhf*, JOSS 6 (2021) 2823; HEP Statistics Serialization Standard (HS3).

CMS Combine (HiggsAnalysis-CombinedLimit), CombineHarvester, RooFit/ROOT, and pyhf are independently developed open-source HEP tools; their behaviour was learned from their documentation, public sources, and by running them, with no source text copied here. Source: <https://gitlab.cern.ch/dgrove/hep-combine>. Licensed under the MIT license.
