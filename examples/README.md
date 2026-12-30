# Synthetic Example & Benchmark Datacards

This directory contains **two 100% synthetic, made-up shape datacards** (no private or real experiment analysis data) designed for two purposes:

1. **`quick_demo/`** — A compact **4-channel, 40-bin** shape datacard that runs quickly in both `hep-combine` and official CMS Combine, making it easy to verify numerical agreement side by side.
2. **`scale_500bin/`** — A large **10-channel, 500-bin** LHC-scale shape datacard (**545 total parameters** including 35 correlated `lnN` systematics, 5 `shape` template systematics, 4 floating `rateParam` background normalizations, and 500 `autoMCStats` Barlow–Beeston-lite parameters) demonstrating `hep-combine`'s speed for rapid R&D iteration.

> **Reminder:** `hep-combine` is an unofficial R&D tool. Use these datacards to explore performance and verify parity; for published collaboration analyses, always run your finalized datacards through official CMS Combine.

---

## 1. `quick_demo/` — Fast Parity Check (40 Bins, 4 Channels)

**Model structure:**
- **Channels:** `sr_low`, `sr_high`, `cr_bkg1`, `cr_bkg2` (10 bins each = 40 bins, `shapes.root` `TH1D` templates)
- **Processes:** `sig`, `bkg1`, `bkg2`, `bkg3` (synthetic toy observations generated at true $\mu = 0.8$)
- **Systematics:** 6 symmetric/asymmetric `lnN`, 1 correlated `shape` morphing (`jes_shape`), 2 floating `rateParam`s (`sf_bkg1`, `sf_bkg2`), `* autoMCStats 10 0 1` (40 BB-lite parameters), and `exp` / `theory` nuisance groups.

### Run with `hep-combine`

```sh
hep-combine validate     examples/quick_demo/card.txt
hep-combine fit          examples/quick_demo/card.txt
hep-combine limits       examples/quick_demo/card.txt
hep-combine significance examples/quick_demo/card.txt --expected
hep-combine impacts      examples/quick_demo/card.txt --out /tmp/quick_impacts
hep-combine diagnostics  examples/quick_demo/card.txt --out /tmp/quick_diag

# Combine-style CLI mode (writes hepCombine*.root by default; pass --combine-filenames for higgsCombine*.root)
hep-combine combine -M AsymptoticLimits examples/quick_demo/card.txt -m 125 -n .demo
```

### Compare Side by Side with Official CMS Combine

If you have official CMS Combine installed (e.g., inside a CMSSW or standalone Combine container), run the exact same datacard directly:

```sh
cd examples/quick_demo
text2workspace.py card.txt -o ws.root
combine -M FitDiagnostics   ws.root -m 125 -n .official
combine -M AsymptoticLimits ws.root -m 125 -n .official
combine -M Significance     ws.root -m 125 -t -1 --expectSignal 1 -n .official
```

### Reference Outputs & Timings (`hep-combine 2.0.0`, Apple Silicon Release Build)

| Command | Wall-Clock Time | Key Result |
|---|---|---|
| `hep-combine fit` | **< 0.01 s** | `r = 0.4523 ± 0.2805`, `NLL = -14821.8931`, `EDM = 1.72e-12` |
| `hep-combine limits` | **< 0.01 s** | `exp0 = 0.5323` (`[0.2782, 0.3753, 0.5323, 0.7657, 1.0644]`), `obs = 0.9576` |
| `hep-combine significance --expected` | **< 0.01 s** | `q0 = 13.509`, `Z = 3.6755σ`, `p = 1.19e-4` |
| `hep-combine impacts` (full profile + PDF) | **< 0.01 s** | `r = 0.4523 -0.2696 / +0.2931`, writes `impacts.json` + `impacts.pdf` |

---

## 2. `scale_500bin/` — Large-Scale Performance Benchmark (500 Bins, 545 Parameters)

**Model structure:**
- **Channels:** `cat01`–`cat10` (6 signal-enriched + 4 background-enriched categories × 50 bins = **500 bins**, 670 `TH1D` histograms in `shapes.root`)
- **Processes:** `sig`, `bkg1`–`bkg5` (synthetic toy observations generated at true $\mu = 0.5$)
- **Systematics:** 35 correlated symmetric/asymmetric `lnN` nuisances, 5 correlated `shape` template nuisances (`jes_scale`, `jer_res`, `btag_hf`, `met_uncl`, `theory_shape`), 4 floating `rateParam`s (`sf_bkg1`–`sf_bkg4`), and `* autoMCStats 10 0 1` (**500 Barlow–Beeston-lite parameters**), organized into `exp`, `theory`, and `bkg_mod` groups.

### Run with `hep-combine` (or the `bench_scale` harness)

```sh
# Reproduce the full tracked benchmark suite in one command:
cargo run --release --example bench_scale

# The fits of toys on the GPU and on the CPU, timed and compared
cargo run --release --features gpu --example bench_gpu

# Or run individual CLI subcommands directly:
hep-combine validate       examples/scale_500bin/card.txt
hep-combine fit            examples/scale_500bin/card.txt
hep-combine krylov-fit     examples/scale_500bin/card.txt
hep-combine global-impacts examples/scale_500bin/card.txt --krylov
hep-combine significance   examples/scale_500bin/card.txt --expected
hep-combine limits         examples/scale_500bin/card.txt
hep-combine impacts        examples/scale_500bin/card.txt --out /tmp/scale_impacts
```

### Reference Outputs & Timings (`hep-combine 2.0.0`, Apple Silicon Release Build, 10-Thread `rayon` Pool)

Numerical agreement against live CMS Combine `v10.3.1` (`ROOT 6.34.10`, tightened tolerances) is checked continuously in CI via [`tests/vectors/scale_500bin_combine_oracle.json`](../tests/vectors/scale_500bin_combine_oracle.json) (timings below are medians across 8 runs on an idle machine):

| Benchmark / Command | Measured Time | Key Result & Combine `v10.3.1` Parity |
|---|---|---|
| Global ML `fit` (`bench_scale`) | **42.2 ms** | `r = 0.609329 ± 0.273434`, `NLL = -190360.639134` (`r_hat` within `3.95e-5` rel vs `FitDiagnostics` / `8.12e-6` vs `MultiDimFit`) |
| Kernel `Model::nll()` vs `Model::nll_and_grad()` | **58.8 µs** vs **139.7 µs** | **2.38×** value-only evaluation speedup |
| 8-pt fixed-`r` profile scan (`fit::minimize` + exact HVP `Metric`) | **32.0 ms** (**4.00 ms/pt**) | **24.88** mean evals/pt; `Metric` build **1.99 ms** |
| `AsymptoticLimits` (obs + 5 expected quantiles) | **223 ms** (`0.23 s` CLI wall / `0.28 s` user) | `exp0 = 0.514589`, `obs = 1.088450` (`1.64e-6`–`2.97e-5` rel vs Combine `v10.3.1`) |
| Full `Impacts` (44 nuisances, `rayon`-parallel with shared `Metric`) | **262 ms** (`0.27 s` CLI wall / `1.61 s` user) | Exact `ΔNLL = 0.5` intervals; top-3 `Δr` shifts within `1.62e-4` abs vs Combine `v10.3.1` |
| 50-pt 1D `MultiDimFit` grid (`r in [0, 2]`) | **112.4 ms** (**2.25 ms/pt**) | `50/50` converged; 10-pt grid `ΔNLL` within `1.17e-6` abs vs Combine `v10.3.1` |
| 500-toy `HybridNew` single point (`r = 1.0`, seed `123456`) | **2.11 s** | `CLs = 0.11585 ± 0.01557` |
| `hep-combine significance --expected` | **0.02 s** | `q0 = 15.086`, `Z = 3.884011σ`, `p = 5.14e-5` (`7.90e-8` rel vs Combine `v10.3.1`) |

### Python API Quick Check on Either Card

```python
import hep_combine

model = hep_combine.Model.load("examples/scale_500bin/card.txt")
fit = model.fit()
print(fit.table(top=10))
print(model.limits(blind=True))
```
