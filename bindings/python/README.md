# hep-combine (Python)

Native Python bindings (`hep_combine`) for the pure safe Rust [`hep-combine`](https://gitlab.cern.ch/dgrove/hep-combine) CMS Combine statistical analysis and combination engine — with **zero ROOT, CMSSW, or third-party Python runtime dependencies**.

> **Disclaimer — Unofficial Implementation (R&D Use Only):** `hep-combine` is an **independent, unofficial** implementation of CMS Combine and is not affiliated with or endorsed by the CMS Collaboration or the official Combine development team. **Results computed with `hep-combine` are not certified for published analyses** and should not be used directly as final collaboration results. Use `hep-combine` as an ultra-fast R&D, iteration, and datacard-debugging engine to get your datacards and studies in order in a fraction of the time, then run your finalized datacards through official [CMS Combine](https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/) for final published numbers.
>
> The underlying Rust engine includes tracked CI oracles against live **CMS Combine `v10.3.1`** (`ROOT 6.34.10` / `6.30.07`) and live `ROOT 6.34` `RooJSONFactoryWSTool` HS3 round-trip tests; see the parity summary below. If you observe any unexpected behavior or discrepancy relative to official Combine, please report it to the developer by opening an issue on [GitLab](https://gitlab.cern.ch/dgrove/hep-combine/-/issues) or [GitHub](https://github.com/derekgrove/hep-combine/issues).

- **CMS Combine likelihood without ROOT:** Reads text datacards (broadest live-Combine parity guarantee), ROOT shape histograms, and the verified binary `RooWorkspace` class subset (including 1D `FastVerticalInterpHistPdf2` from unequal-bin `text2workspace.py` with/without `autoMCStats`, binary `CMSHistSum`, `VerticalInterpPdf`, `CMSHistFunc` horizontal morphing, `RooMultiVarGaussian`, and nested `RooMultiPdf`; experimental for untested/custom C++ classes) directly via [`hep-root`](https://crates.io/crates/hep-root) `0.8.0` (CLI option surface tracks `v10.3.1` / `v11.1.0`; stored numerical oracles are measured against live Combine `v10.3.1`). `RooWorkspace` files are read (not written back as binary `.root` workspaces) and exported to HS3 `v0.2` JSON or declarative TOML.
- **GIL-free multi-core Rust:** Every compute-heavy method (`fit`, `limits`, `significance`, `impacts`, `profile_scan`, `multidim_singles`, `signal_grid`, `expected_significance_gradient`, `fit_poi_gradient`, `asymptotic_validity`, `export_hs3`, `kink_report`, `parametric_fit`, `envelope_scan`, `bias_study`) releases the Python GIL while Rayon optimizes across CPU cores (bit-reproducible per platform, independent of `rayon` thread count).
- **Typed `v2.1` API, kink diagnostics & portable HS3 `v0.2`:** Optional arguments after the first positional argument are **keyword-only** (unified `significance` / `api_significance` option ordering; legacy `Py*` aliases dropped from `__all__`). `FitResult` exposes `hessian_method` (`"FdStraddle"`) and `kink_sites`, `Model.kink_report(...)` inspects non-smooth likelihood boundaries at any parameter point, and `Model.export_hs3(...)` / `load_binned_hs3(...)` round-trip portable exact HS3 `v0.2` JSON compatible with live `pyhs3` (JAX `x64`) and ROOT `RooJSONFactoryWSTool`. One-shot helpers stamp FIPS 180-4 SHA-256 input digests and crate versions into returned dicts, and structured Rust errors map directly to Python `OSError`, `ValueError`, `NotImplementedError`, and `RuntimeError`.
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
print(fit.converged, fit.nll, fit.edm, fit.hessian_method, fit.kink_sites)
print(fit.table())

# Portable exact HS3 v0.2 export (pyhs3/JAX & ROOT compatible) and reload
hs3_json, hs3_warnings = model.export_hs3_with_warnings(name="analysis", profile="portable_exact")
model_rt = hep_combine.load_binned_hs3_json(hs3_json)

# Inspect non-smooth likelihood kinks (bifurcated constraints, BB clamps, active bounds)
kinks = model.kink_report(dict(zip(fit.names, fit.values)), tol=1e-5)

lim = model.limits(cl=0.95, qtilde=True, rule="CLs", blind=True)
sig = model.significance(expected=True)
imp = model.impacts()
scan = model.profile_scan(points=25)
singles = model.multidim_singles(do_95=True)

# Standalone offline HTML5 reports & uncertainty pruning
with open("datacard.html", "w") as f:
    f.write(model.datacard_html(title="Analysis Datacard"))
with open("covariance.html", "w") as f:
    f.write(fit.covariance_html(title="Post-Fit Covariance"))

pruned_model, report = model.prune(min_lnn_effect=0.005)
```

### Beyond-Combine R&D: Signal Grids, Gradients & Asymptotic Validity

All seven Wave-5 R&D entry points are exposed on `Model` (`model.signal_grid`, `model.expected_significance_gradient`, `model.fit_poi_gradient`, `model.asymptotic_validity`) and as one-shot module-level helpers (`hep_combine.signal_grid`, `hep_combine.expected_significance_gradient`, `hep_combine.asymptotic_validity`). In `v2.0.0`, pass optional arguments after the first positional argument by keyword:

```python
import hep_combine

model = hep_combine.Model.load("card.txt", mass="125")

# 1. Shared-background multi-signal / multi-mass grid scan
# Exact (< 1e-6) for counting cards, merged `autoMCStats 0` BB-lite, and `signal_lnn_overrides`;
# fails closed on per-process signal MC stats, `include-signal=1`, and signal shape morphs.
points = [
    {"label": "m300", "signal_rates": {"sr1/sig": 12.0, "sr2/sig": 6.0}},
    {"label": "m400", "signal_rates": {"sr1/sig": 7.5, "sr2/sig": 4.2}},
]
grid = model.signal_grid(
    points,
    compute_limits=True,
    compute_significance=True,
    blind=True,
    r_min=0.0,
    cl=0.95,
    parallel=True,
)
# One-shot module-level helper (accepts list[dict], {"points": [...]}, JSON string, or file path)
grid_oneshot = hep_combine.signal_grid(
    "card.txt",
    points_json_or_list=points,
    mass="125",
    blind=True,
)

# 2. Adjoint implicit differentiation: exact d(Z_0)/d(yield) and d(r_hat)/d(yield, n_obs)
sig_grad = model.expected_significance_gradient(expect_signal=1.0)
sig_grad_oneshot = hep_combine.expected_significance_gradient(
    "card.txt", expect_signal=1.0, mass="125"
)
poi_grad = model.fit_poi_gradient(poi_name="r")

# 3. Asymptotic Wilks/Wald validity scoring (with optional adaptive toy calibration check)
validity = model.asymptotic_validity(
    toy_check_count=200, always_run_toy_check=False, seed=42
)
validity_oneshot = hep_combine.asymptotic_validity(
    "card.txt", toy_check_count=200, always_run_toy_check=False, seed=42, mass="125"
)
```

### Parametric & `RooMultiPdf` Workspaces (`Workspace`)

```python
import hep_combine

# Reads verified binary .root RooWorkspace classes, declarative .toml/.json, or HS3 v0.2 JSON
ws = hep_combine.load_workspace("workspace.root")
print(ws.summarize())

hs3_json = ws.export_hs3_json()
fit = ws.parametric_fit()
print(fit.table())

# RooMultiPdf discrete-profiling envelope scan (+ penalized-profile / AIC model average) & M x M bias study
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

rebinned = hep_combine.auto_rebin(
    edges, counts=bkg, sumw2=bkg_w2, min_yield=5.0, max_rel_err=0.25
)
sig_rebinned = hep_combine.apply_rebin_map(
    edges,
    counts=[2.0, 3.0, 5.0, 6.0, 4.0],
    sumw2=[0.4, 0.6, 1.0, 1.2, 0.8],
    merge_map=rebinned["merge_map"],
)
```

## Validation & Parity with CMS Combine `v10.3.1`

CLI option semantics track CMS Combine `v10.3.1` / `v11.1.0`; stored numerical oracles in the repository are measured against live **CMS Combine `v10.3.1`** (`ROOT 6.34.10` / `6.30.07`):

### Repo-Reproducible Oracles (`hep-combine 2.0.0`, CI-Verified)

| Artifact / Workflow | Measured Agreement vs Live CMS Combine `v10.3.1` |
|---|---|
| `scale_500bin` global `fit` (`r_hat`, `ΔNLL`, `r_err`) | `r_hat` `3.95e-5` rel vs `FitDiagnostics` (`8.12e-6` vs `MultiDimFit`), `ΔNLL` `3.74e-8` rel, `r_err` `4.79e-4` rel |
| `scale_500bin` `AsymptoticLimits` (obs & 5 quantiles) | Observed `1.64e-6` rel (`1.088450` vs `1.088452`), expected max `2.97e-5` rel (`exp0 = 0.514589`) |
| `scale_500bin` `Significance` (obs & Asimov exp) | `8.41e-8` rel (obs) / `7.90e-8` rel (exp) |
| `scale_500bin` 10-pt `MultiDimFit` grid & top-3 `Impacts` | Grid `ΔNLL` `1.17e-6` max abs (`1.01e-5` rel); top-3 `Δr` shifts `1.62e-4` max abs |
| 16-entry `combine_oracle_manifest.json` (CI suite) | All 16 entries pass (`0.5%`–`5%` tolerances; `9%` on `-2σ` discrete limit; `0.025` abs on `HybridNew` `CLs`) |
| Live `ROOT 6.34` `RooJSONFactoryWSTool` HS3 round-trip | Parametric & binned HistFactory bidirectional round-trip verified when PyROOT is installed |

*Historical external sweep (`combine-fit v0.3.2`, unshipped 684-card corpus):* `ValidateDatacards.py` (`CombineHarvester` `54fbb7a`) matched **524 of 529 comparable cards** byte-for-byte (**5** documented gaps) plus **155** accurate `officialToolStops` matches.

## Documentation & CLI

Full documentation, statistical method notes, validation comparisons, and CLI workflows (including the native and Combine-style CLI binary on [`crates.io`](https://crates.io/crates/hep-combine)) live in the repository [`docs/`](https://gitlab.cern.ch/dgrove/hep-combine/-/blob/main/docs/README.md).

## References

- CMS Collaboration, *The CMS statistical analysis and combination tool: COMBINE*, Comput. Softw. Big Sci. 8 (2024) 19 (`arXiv:2404.06614`). <https://cms-analysis.github.io/HiggsAnalysis-CombinedLimit/>
- G. Cowan, K. Cranmer, E. Gross, O. Vitells, *Asymptotic formulae for likelihood-based tests of new physics*, Eur. Phys. J. C 71 (2011) 1554 (`arXiv:1007.1727`).
- P. D. Dauncey, M. Kenzie, N. Wardle, G. J. Davies, *Handling uncertainties in background shapes: the discrete profiling method*, JINST 10 (2015) P04015 (`arXiv:1408.6865`).
- R. Barlow, C. Beeston, *Fitting using finite Monte Carlo samples*, Comput. Phys. Commun. 77 (1993) 219; J. S. Conway (`arXiv:1103.0354`).
- L. Heinrich, M. Feickert, G. Stark, K. Cranmer, *pyhf*, JOSS 6 (2021) 2823; HEP Statistics Serialization Standard (HS3).

CMS Combine (HiggsAnalysis-CombinedLimit), CombineHarvester, RooFit/ROOT, and pyhf are independently developed open-source HEP tools; their behaviour was learned from their documentation, public sources, and by running them, with no source text copied here. Source: <https://gitlab.cern.ch/dgrove/hep-combine>. Licensed under the MIT license.
