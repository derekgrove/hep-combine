# Examples & Cookbook

> [Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · **Examples** · [Statistical Methods](STATISTICAL_METHODS.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)

Practical, self-contained recipes covering every major `hep-combine` workflow: native CLI, Combine-style `combine` CLI, parametric & `RooMultiPdf` discrete profiling, high-dimensional & reinterpretation formats, Rust library API, and Python bindings.

> **Ready-to-run synthetic datacards:** The repository also includes two 100% synthetic shape datacards in [`examples/`](../examples/README.md) — `examples/quick_demo/` (40 bins, fast in both `hep-combine` and official Combine for quick parity checks) and `examples/scale_500bin/` (500 bins / 545 parameters, demonstrating sub-second fits and impacts).

---

## 1. Counting Datacard: End-to-End Workflow

Save the following two-channel counting datacard as `card.txt`:

```text
imax 2  number of channels
jmax 1  number of backgrounds
kmax *  number of nuisance parameters
---
bin          sr1   sr2
observation  42    18
---
bin          sr1   sr1   sr2   sr2
process      sig   bkg   sig   bkg
process      0     1     0     1
rate         12.0  25.0  6.0   11.0
---
lumi         lnN   1.025     1.025     1.025     1.025
jes          lnN   0.95/1.06 0.96/1.05 0.94/1.07 0.97/1.04
bkg_norm     lnN   -         1.12      -         1.10
syst group = lumi jes bkg_norm
```

### Inspect, lint, and validate before fitting

```sh
hep-combine summary  card.txt
hep-combine lint     card.txt
hep-combine validate card.txt --official-json validation.json
```

### Fit, asymptotic limits, and discovery significance (with SHA-256 provenance)

```sh
# Signal+background fit with SHA-256 provenance stamped into fit.json
hep-combine fit card.txt --json fit.json --provenance

# Background-only fit checked from 41 starting points for secondary minima
hep-combine fit card.txt --fix r=0 --starts 40

# Observed + expected 95% CLs upper limits (add --blind for expected-only pre-fit Asimov)
hep-combine limits card.txt --json limits.json --provenance

# Observed and expected discovery significance (add --uncapped for signed Z)
hep-combine significance card.txt --json sig_obs.json --provenance
hep-combine significance card.txt --expected --expect-signal 1 --json sig_exp.json --provenance
```

### Impacts, pulls, 1D scan, diagnostics & plots

```sh
# Exact profile-likelihood nuisance impacts -> impacts/impacts.json + impacts/impacts.pdf
hep-combine impacts card.txt --out impacts/

# Nuisance pull table in Markdown or LaTeX (all four CMS pull definitions supported)
hep-combine pulls card.txt --pull-def compatAsym --format markdown

# 1D profiled 2*DeltaNLL scan with systematic breakdown overlay
hep-combine scan card.txt --points 50 --r-min 0 --r-max 3 --breakdown syst \
    --json scan.json --out scan.pdf

# Full FitDiagnostics: pre/post-fit yields, pulls, z-scores, CSVs, and plots
hep-combine diagnostics card.txt --out diag/ --toys 200 --do95

# Optional: group regions and merge processes in stack plots using groups.toml
cat <<'EOF' > groups.toml
[[group]]
name = "SignalRegions"
include = ["sr*"]
exclude = []
EOF
hep-combine diagnostics card.txt --out diag_grouped/ --groups groups.toml

# Zero-CDN standalone interactive HTML5 report (datacard, pulls, covariance heatmap)
hep-combine html-report card.txt --out report.html --title "Two-Channel Search"
```

---

## 2. Combine-Style `combine` Symlink Workflow

Symlink `combine` to `hep-combine` (or prefix commands with `hep-combine combine`) to run Combine-style commands directly on text datacards without `text2workspace.py`. By default, output files are prefixed with `hepCombine*.root` / `hepFitDiagnostics*.root` so official Combine outputs are never overwritten; pass `--combine-filenames` if downstream scripts expect `higgsCombine*.root` / `fitDiagnostics*.root` (note that downstream scripts requiring RooFit C++ `RooFitResult`/`RooWorkspace` objects — such as `diffNuisances.py`, `PostFitShapesFromWorkspace`, or `combineTool.py -M Impacts` — should use native `hep-combine pulls`, `postfit-shapes`, and `impacts` instead):

```sh
ln -s "$(which hep-combine)" combine

# Asymptotic CLs upper limits -> hepCombine.demo.AsymptoticLimits.mH125.root (or higgsCombine... with --combine-filenames)
./combine -M AsymptoticLimits card.txt -m 125 -n .demo

# Pre-fit Asimov expected discovery significance
./combine -M Significance card.txt -m 125 -t -1 --expectSignal 1 --pvalue

# FitDiagnostics with shapes & uncertainties -> hepFitDiagnostics.demo.root (add --runawayScan for opt-in BB-lite scan)
./combine -M FitDiagnostics card.txt -m 125 -n .demo --saveShapes --saveWithUncertainties

# MultiDimFit 1D profile-likelihood 68% intervals & 2D grid/contour (add --no-continuation to disable continuation)
./combine -M MultiDimFit card.txt --algo singles --rMin -2 --rMax 5 --do95 1
./combine -M MultiDimFit card.txt --algo grid --points 40 --rMin 0 --rMax 4 --saveNLL

# Frequentist toy-based HybridNew CLs limit (omitting --LHCmode defaults to LEP + prior-predictive, matching Combine)
./combine -M HybridNew card.txt --LHCmode LHC-limits -T 500 -s 42
./combine -M GoodnessOfFit card.txt --algo saturated -t 200 --toysFrequentist -s 42

# Channel compatibility & Bayesian HMC credible interval
./combine -M ChannelCompatibilityCheck card.txt --rMin -5 --rMax 10
./combine -M MarkovChainMC card.txt --cl 0.95 --proposal hmc
```

Inspect or toggle the seven documented CMS Combine edge-case quirks at any time:

```sh
hep-combine quirks                                         # list all 7 quirks (Q003-Q012)
./combine -M AsymptoticLimits card.txt --quirks safe       # statistically exact mode
./combine -M AsymptoticLimits card.txt --quirks strict     # exact Combine reproduction (default)
```

---

## 3. Parametric Fits & `RooMultiPdf` Discrete Profiling

`hep-combine` fits binary `.root` `RooWorkspace` files directly without ROOT, and also supports human-readable declarative `.toml` workspaces. Save this diphoton `RooMultiPdf` workspace as `hgg_multipdf.toml`:

```toml
[workspace]
name = "hgg_demo"
title = "Diphoton RooMultiPdf Discrete Profiling Demo"

[[observable]]
name = "mgg"
min = 105.0
max = 160.0
bins = 22

[[parameter]]
name = "r"
initial = 1.0
bounds = [-2.0, 6.0]
poi = true

[[parameter]]
name = "mu_h"
initial = 125.0
bounds = [120.0, 130.0]
const = true

[[parameter]]
name = "sigma_h"
initial = 2.0
bounds = [0.5, 5.0]
const = true

[[parameter]]
name = "nsig_unit"
initial = 25.0
bounds = [0.0, 1000.0]
const = true

[[parameter]]
name = "nbkg"
initial = 400.0
bounds = [10.0, 5000.0]

[[parameter]]
name = "lam_exp"
initial = -0.03
bounds = [-0.2, -0.001]

[[parameter]]
name = "c0"
initial = 1.0
bounds = [0.001, 10.0]
const = true

[[parameter]]
name = "c1"
initial = 0.4
bounds = [0.001, 10.0]

[[parameter]]
name = "c2"
initial = 0.15
bounds = [0.001, 10.0]

[[parameter]]
name = "alpha_pow"
initial = -3.5
bounds = [-12.0, -0.1]

[[formula]]
name = "nsig"
expr = "r * nsig_unit"

[[category]]
name = "pdf_index"
states = ["exp", "bern2", "pow"]
index = 0

[[pdf]]
name = "sig_gaus"
kind = "gaussian"
x = "mgg"
mean = "mu_h"
sigma = "sigma_h"

[[pdf]]
name = "bkg_exp"
kind = "exponential"
x = "mgg"
lambda = "lam_exp"

[[pdf]]
name = "bkg_bern2"
kind = "bernstein"
x = "mgg"
coeffs = ["c0", "c1", "c2"]

[[pdf]]
name = "bkg_pow"
kind = "power_law"
x = "mgg"
alpha = "alpha_pow"

[[pdf]]
name = "bkg_multipdf"
kind = "multi_pdf"
cat = "pdf_index"
pdfs = ["bkg_exp", "bkg_bern2", "bkg_pow"]
correction = 0.5

[[pdf]]
name = "sig_ext"
kind = "extend"
pdf = "sig_gaus"
norm = "nsig"

[[pdf]]
name = "bkg_ext"
kind = "extend"
pdf = "bkg_multipdf"
norm = "nbkg"

[[pdf]]
name = "model_s"
kind = "add"
pdfs = ["sig_ext", "bkg_ext"]

[[data_hist]]
name = "data_obs"
observables = ["mgg"]
edges = [105.0, 110.0, 115.0, 120.0, 122.5, 125.0, 127.5, 130.0, 135.0, 140.0, 145.0, 150.0, 155.0, 160.0]
counts = [58.0, 49.0, 42.0, 21.0, 26.0, 29.0, 22.0, 27.0, 24.0, 20.0, 17.0, 14.0, 12.0]

[model]
pdf = "model_s"
data = "data_obs"
pois = ["r"]
```

Run inspection, HS3 export, parametric fitting, envelope scanning, and a bias study (all commands accept supported binary `.root` `RooWorkspace`, `.toml`, `.json`, or HS3 `.hs3` workspaces):

```sh
# Inspect workspace structure and export HS3 v0.2 JSON
hep-combine inspect-workspace hgg_multipdf.toml --export-hs3 hgg_multipdf.hs3.json

# Extended ML fit with discrete profiling + vector fit/pull plot
# (For weighted datasets, pass --asymptotic-error for exact Huber-White/Langenbruch sandwich
# covariance H^-1 J H^-1, or --sumw2 for RooFit SumW2Error H1^-1 H2 H1^-1.)
hep-combine parametric-fit hgg_multipdf.toml --strategy auto \
    --json pfit.json --plot pfit.pdf

# 1D discrete-profiling envelope scan + penalized-profile / AIC model average overlay
# (Single-slot models run exhaustively; use --strategy bnb on multi-slot / multi-channel RooMultiPdf models.)
hep-combine envelope-scan hgg_multipdf.toml --poi r --min -1 --max 3 --points 41 \
    --strategy auto --json envelope.json --plot envelope.pdf

# Single-command M x M discrete-profiling bias & 68% coverage study
hep-combine bias-study hgg_multipdf.toml --poi r --toys 100 --inject 0,1 \
    --fit-fixed --seed 42 --json bias.json --plot bias.pdf

# Works on binary CMS ROOT RooWorkspaces for the verified class subset (zero ROOT installation;
# includes 1D FastVerticalInterpHistPdf2 incl. unequal-bin text2workspace.py with/without autoMCStats,
# binary CMSHistSum, VerticalInterpPdf, CMSHistFunc horizontal morphing, RooMultiVarGaussian, and nested
# RooMultiPdf; experimental for untested/custom C++ classes — text datacards carry the broadest parity guarantee):
# hep-combine envelope-scan workspace.root --ws w --poi r --points 41 --plot env.pdf
```

---

## 4. Large-Scale Inference & Reinterpretation Formats

### High-dimensional matrix-free Krylov Newton-CG & RABBIT global impacts

For high-dimensional cards where dense $O(N^3)$ Hessian factorizations become memory- or compute-bound (tested on synthetic 1,200-bin / 600-nuisance cards), `krylov-fit` computes POI errors without dense $N \times N$ allocation (on routine `< 200`-nuisance cards, dense `fit` is comparable or faster and supplies full covariance for yields, pulls, and post-fit shapes):

```sh
# Matrix-free trust-region Newton-CG fit (exact dual-number HVP, zero N x N allocation)
hep-combine krylov-fit card.txt --tol 1e-6 --json krylov.json

# Exact orthogonal global-observable variance decomposition (RABBIT / SMP-23-002)
# Group impacts sum strictly in quadrature: sigma_total^2 = sigma_stat^2 + sum(Delta_k^2)
hep-combine global-impacts card.txt --krylov --json gimpacts.json
```

### Bidirectional HS3 `v0.2` and ATLAS/HEPData `pyhf v1.0.0`

```sh
# Export a CMS datacard to HS3 v0.2 JSON (ROOT 6.34 RooJSONFactoryWSTool compatible) and pyhf v1.0.0 JSON
hep-combine hs3 card.txt --to-hs3 model.hs3.json --to-pyhf model.pyhf.json

# Re-import HS3 or pyhf JSON directly and run fit + asymptotic limits
hep-combine hs3 model.hs3.json --fit --limits --json hs3_results.json
hep-combine hs3 model.pyhf.json --fit --limits --json pyhf_results.json

# Apply an ATLAS/HEPData RFC 6902 patchset to a background-only pyhf workspace
# hep-combine hs3 BkgOnly.json --patch patchset.json --name signal_point_1 --limits
```

### CMS Simplified Likelihoods (`SLv1` & `SLv2`)

```sh
# Extract hep-combine cms-simplified-likelihood SLv1/SLv2 JSON (overall_total_M1, overall_total_covar, overall_total_M3)
hep-combine simplified card.txt --toys 500 --seed 42 --json sl_model.json

# Evaluate SLv1 (Gaussian covariance) or SLv2 (cubic skewness) fit, limits, and significance
hep-combine simplified sl_model.json --mode sl1 --fit --limits --significance
hep-combine simplified sl_model.json --mode sl2 --fit --limits --significance
```

---

## 5. Rust Library API

### Typed SemVer-stable facade (`hep_combine::api`)

As of `v2.0.0`, `hep_combine::api`, `hep_combine::error`, and the crate-root re-exports are SemVer-stable (internal modules are `#[doc(hidden)]`, and public enums / extensible option & result structs are `#[non_exhaustive]`). Every function in `hep_combine::api` returns structured `CombineError` variants and `#[derive(Serialize, Deserialize)]` summary structs automatically stamped with deterministic `RunProvenance` (crate version, command, and FIPS 180-4 SHA-256 input digest):

```rust,no_run
use hep_combine::api::{
    asymptotic_limits, fit, load_binned, significance, to_json_pretty,
    FitOptions, LimitsConfig, SignificanceConfig,
};
use hep_combine::error::CombineError;

fn main() -> Result<(), CombineError> {
    let model = load_binned("card.txt", "125")?;
    println!("{}", model.summary());

    let fit_res = fit(&model, &FitOptions::default())?;
    let lim_res = asymptotic_limits(&model, &LimitsConfig::default())?;
    let sig_res = significance(&model, &SignificanceConfig::default().with_expected(true))?;

    println!("Best-fit NLL = {:.4}, converged = {}", fit_res.nll, fit_res.converged);
    println!("Observed 95% CLs limit = {:?}", lim_res.observed);
    println!("Expected significance  = {:.3} sigma", sig_res.significance);

    // Pretty-printed JSON with embedded SHA-256 RunProvenance
    println!("{}", to_json_pretty(&lim_res)?);
    Ok(())
}
```

### Lower-level kernel API (`hep_combine::load`, `fit`, `find_minima`)

For direct access to `Datacard`, `Model`, Hessian eigenanalysis (`weakest_directions`), and multi-start minima enumeration (returning typed `EngineResult<T>` as of `v2.0.0`):

```rust,no_run
use hep_combine::error::EngineResult;

fn main() -> EngineResult<()> {
    let (card, model) = hep_combine::load("card.txt", "120", &hep_combine::print)?;
    println!("{}", card.summary());

    let background_only = [("r".to_string(), 0.0)];
    let result = hep_combine::fit(&model, &background_only, None, &hep_combine::print)?;
    println!("{}\n{}", result.table(None), result.weakest_directions(3, 4));

    // Enumerate every distinct minimum from 41 starting points, deepest first
    let minima = hep_combine::find_minima(&model, &background_only, 40, 1, 1.0, &hep_combine::print)?;
    println!("{} minima; deepest reached {} times", minima.len(), minima[0].starts);
    Ok(())
}
```

---

## 6. Python Bindings and Reference

### Native PyO3 Python bindings (`bindings/python/`)

Install pre-built `abi3` wheels from PyPI (Python `>= 3.9`, zero Python runtime dependencies):

```sh
pip install hep-combine
```

Or build from source in `bindings/python/` using `maturin`:

```sh
cd bindings/python
pip install maturin
maturin develop --release
```

Every compute-heavy method releases the Python GIL while Rust optimizes in parallel, and maps `CombineError` variants to native Python exceptions (`OSError`, `ValueError`, `NotImplementedError`, `RuntimeError`):

```python
import hep_combine

# 1. One-shot typed facade helpers with SHA-256 provenance
fit_summary = hep_combine.api_fit("card.txt", mass="125")
lim_summary = hep_combine.api_limits("card.txt", mass="125", blind=True)
sig_summary = hep_combine.api_significance("card.txt", mass="125", expected=True)
digest = hep_combine.provenance_sha256("card.txt")

# 2. Reusable Model object (datacard -> fits, limits, impacts, scans, HTML reports, pruning)
model = hep_combine.Model.load("card.txt", mass="125")
fit = model.fit()
print(fit.table())
impacts = model.impacts()
scan = model.profile_scan(points=25)
pruned_model, report = model.prune(min_lnn_effect=0.005)

with open("datacard.html", "w") as f:
    f.write(model.datacard_html(title="Datacard Inspector"))

# 3. Parametric & RooMultiPdf workspaces (.root, .toml, .json, .hs3)
ws = hep_combine.load_workspace("hgg_multipdf.toml")
env = ws.envelope_scan(n_points=25, strategy="auto")
bias = ws.bias_study(n_toys=100, injected_signals=[0.0, 1.0])
print("68% envelope interval:", env["interval_68"])
print(bias["summary_table"])

# 4. Histogram AutoRebin
rebinned = hep_combine.auto_rebin(
    edges=[0.0, 10.0, 20.0, 30.0, 40.0],
    counts=[50.0, 35.0, 6.0, 2.0],
    sumw2=[50.0, 35.0, 6.0, 2.0],
    min_yield=5.0,
    max_rel_err=0.25,
)
```

See [`bindings/python/README.md`](../bindings/python/README.md) for wheel-building and full API details.

### Pure-Python validation reference (`python/`, `hep-combine-ref`)

The repository also retains the original pure-Python reference package (`hep-combine-ref`, frozen at `v0.2` rules with no shadowing `hep-combine` console script) used to cross-check the core Rust likelihood to `<= 1e-12` on the core reference card (`tests/hep_combine.rs`, `tests/stats.rs`):

```sh
cd python && pip install -e '.[shapes,plots]'
python -m hep_combine_ref fit card.txt
```

---

[Documentation Hub](README.md) · [CLI Reference](CLI_REFERENCE.md) · [Statistical Methods](STATISTICAL_METHODS.md) · [Migration Guide](MIGRATION_FROM_COMBINE.md) · [Validation & Benchmarks](VALIDATION_AND_BENCHMARKS.md)
