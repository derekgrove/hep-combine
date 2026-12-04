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

# Drop-in Combine CLI mode (writes hepCombine*.root, distinct from official Combine)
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

### Reference Outputs & Timings (`hep-combine 1.2.2`, Apple Silicon Release Build)

| Command | Wall-Clock Time | Key Result |
|---|---|---|
| `hep-combine fit` | **< 0.01 s** | `r = 0.4523 ± 0.2805`, `NLL = -14821.8931`, `EDM = 1.72e-12` |
| `hep-combine limits` | **0.04 s** | `exp0 = 0.5323` (`[0.2782, 0.3753, 0.5323, 0.7657, 1.0644]`), `obs = 0.9576` |
| `hep-combine significance --expected` | **< 0.01 s** | `q0 = 13.509`, `Z = 3.6755σ`, `p = 1.19e-4` |
| `hep-combine impacts` (full profile + PDF) | **0.10 s** | `r = 0.4523 -0.2696 / +0.2931`, writes `impacts.json` + `impacts.pdf` |

---

## 2. `scale_500bin/` — Large-Scale Performance Benchmark (500 Bins, 545 Parameters)

**Model structure:**
- **Channels:** `cat01`–`cat10` (6 signal-enriched + 4 background-enriched categories × 50 bins = **500 bins**, 670 `TH1D` histograms in `shapes.root`)
- **Processes:** `sig`, `bkg1`–`bkg5` (synthetic toy observations generated at true $\mu = 0.5$)
- **Systematics:** 35 correlated symmetric/asymmetric `lnN` nuisances, 5 correlated `shape` template nuisances (`jes_scale`, `jer_res`, `btag_hf`, `met_uncl`, `theory_shape`), 4 floating `rateParam`s (`sf_bkg1`–`sf_bkg4`), and `* autoMCStats 10 0 1` (**500 Barlow–Beeston-lite parameters**), organized into `exp`, `theory`, and `bkg_mod` groups.

### Run with `hep-combine`

```sh
hep-combine validate       examples/scale_500bin/card.txt
hep-combine fit            examples/scale_500bin/card.txt
hep-combine krylov-fit     examples/scale_500bin/card.txt
hep-combine global-impacts examples/scale_500bin/card.txt --krylov
hep-combine significance   examples/scale_500bin/card.txt --expected
hep-combine limits         examples/scale_500bin/card.txt
hep-combine impacts        examples/scale_500bin/card.txt --out /tmp/scale_impacts
```

### Reference Outputs & Timings (`hep-combine 1.2.2`, Apple Silicon Release Build)

| Command | Wall-Clock Time | Key Result |
|---|---|---|
| `hep-combine fit` (dense L-BFGS-B + Newton) | **0.04 s** | `r = 0.6093 ± 0.2734`, `NLL = -190360.6391` |
| `hep-combine krylov-fit` (matrix-free TRON) | **0.04 s** | `r = 0.609339 ± 0.273435`, `EDM = 4.16e-13` (matches dense) |
| `hep-combine global-impacts --krylov` | **0.05 s** | Full 1,040-term orthogonal variance decomposition (`closure = 1.98e-13`) |
| `hep-combine significance --expected` | **0.07 s** | `q0 = 15.086`, `Z = 3.884σ`, `p = 5.14e-5` |
| `hep-combine limits` (obs + 5 quantiles) | **2.40 s** | `exp0 = 0.5146` (`[0.2730, 0.3661, 0.5146, 0.7319, 1.0045]`), `obs = 1.0885` |
| `hep-combine impacts` (44 nuisances + PDF) | **23.1 s** | `r = 0.6093 -0.2660 / +0.2829`, exact `ΔNLL = 0.5` intervals |

### Python API Quick Check on Either Card

```python
import hep_combine

model = hep_combine.Model.load("examples/scale_500bin/card.txt")
fit = model.fit()
print(fit.table(top=10))
print(model.limits(blind=True))
```
