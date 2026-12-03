# `combine-fit` Python Bindings

Native Python bindings (`combine_fit`) for the pure-Rust [`combine-fit`](../../README.md) statistical fitting engine, built with [PyO3](https://pyo3.rs/) and [maturin](https://www.maturin.rs/).

Keeping these bindings in `bindings/python/` preserves `#![forbid(unsafe_code)]` across the entire core Rust crate while giving Python/Jupyter/CMS analysis workflows direct, GIL-released access to Rust likelihoods, asymptotic limits, impacts, `MultiDimFit`, parametric/unbinned fits, `RooMultiPdf` discrete envelopes, bias studies, `AutoRebin`, and zero-CDN offline HTML5 reports.

## Build & Install

Requires Rust `>= 1.91`, Python `>= 3.9`, and `maturin`:

```bash
cd bindings/python
python3 -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release
```

To build a wheel for distribution:

```bash
cd bindings/python
maturin build --release
```

## Quickstart

### Datacards (`Model` & `FitResult`)

```python
import combine_fit

model = combine_fit.Model.load("card.txt", mass="125")
print(model.summary())
print("POIs:", model.pois, "Bins:", model.bins)

# Maximum-likelihood fit (releases the GIL while Rust optimizes)
fit = model.fit()
print(fit.converged, fit.nll, fit.edm)
print(fit.to_dict()["params"])

# Asymptotic CLs upper limits (blinded pre-fit Asimov)
lim = model.limits(cl=0.95, qtilde=True, rule="CLs", blind=True)
print("Median expected limit:", lim["exp0"])

# Discovery significance & exact profile-likelihood impacts
sig = model.significance(uncapped=False, expected=True)
imp = model.impacts()
singles = model.multidim_singles(do_95=True)

# Offline zero-CDN HTML5 inspection & tidy DataFrame export
with open("datacard.html", "w") as f:
    f.write(model.datacard_html("My Analysis Datacard"))
with open("covariance.html", "w") as f:
    f.write(fit.covariance_html("Post-Fit Covariance"))

# Prune negligible (<0.5%) lnN systematics
pruned_model, report = model.prune(min_lnn_effect=0.005)
print(report)
```

### Parametric & `RooMultiPdf` Workspaces (`Workspace`)

```python
import combine_fit

ws = combine_fit.load_workspace("workspace.root")  # also supports .toml, .json, .hs3
print(ws.summarize())

# Lossless HS3 v0.2 JSON export
hs3_json = ws.export_hs3_json()

# Unbinned / binned parametric fit
fit = ws.parametric_fit()
print(fit.table())

# Discrete-profiling envelope scan & bias study (for RooMultiPdf workspaces)
env = ws.envelope_scan(n_points=25, strategy="auto")
print("68% envelope interval:", env["interval_68"])

bias = ws.bias_study(n_toys=100, injected_signals=[0.0, 1.0])
print(bias["summary_table"])
```

### Histogram `AutoRebin`

```python
import combine_fit

edges = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
bkg = [50.0, 40.0, 20.0, 4.0, 1.0]
bkg_w2 = [50.0, 40.0, 20.0, 4.0, 1.0]

rebinned = combine_fit.auto_rebin(edges, bkg, bkg_w2, min_yield=5.0, max_rel_err=0.25)
sig_rebinned = combine_fit.apply_rebin_map(edges, [2.0, 3.0, 5.0, 6.0, 4.0], [0.4, 0.6, 1.0, 1.2, 0.8], rebinned["merge_map"])
```
