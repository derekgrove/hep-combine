# External Review 05: HEP Physics Modeling, Real-World LHC Edge Cases & Ecosystem Interoperability

> **Reviewer Role:** Independent External Reviewer — HEP Physics Modeling, Real-World LHC Edge Cases & Interoperability (CMS/ATLAS Run 2 & Run 3 Higgs, $HH$, SMEFT, STXS, SUSY, Exotica & Global Combinations)  
> **Target Codebase:** `combine-fit v0.5.0` (`/Users/derekgrove/Code/combine-fit`)  
> **Reference Oracles:** CMS Combine `v11.1.0` (+ `main`), `CombineHarvester v4.0.0`, LHCHWG YR4/YR5 (13 & 13.6 TeV), HS3 `v0.2` (`arXiv:2606.01760`), `pyhf`, `Spey` (`SLv1`/`SLv2`/`effective_sigma`)  
> **Audit Scope:** `src/physics_model/{mod,builtin,declarative}.rs`, `src/datacard.rs`, `src/cards/{combine_cards,nuisance_edit}.rs`, `src/shapes.rs`, `src/model.rs`, `src/transfer.rs`, `src/unfolding.rs`, `src/selector.rs`, `src/snapshot.rs`, `src/postfit_shapes.rs`, `src/formula.rs`, `src/main.rs`, `src/combine_cli.rs`

---

## Executive Summary

`combine-fit v0.5.0` is an impressive zero-ROOT, reverse-mode differentiable foundation that already eliminates several notorious CMS Combine bugs (e.g., Combine's `TwoHDM` sign bug, `FloatingXSHiggs` dead `r_WH`/`r_ZH` POIs, `combineCards.py`'s self-comparing `param` check, `NuisanceModifier.py`'s `freeze` short-circuit bug, and `PostFitShapesFromWorkspace`'s missing Schur-complement conditioning).

However, a deep physics-first audit against real CMS/ATLAS Run 2 and Run 3 production workflows uncovered **5 P0 silent physics / crash defects**, **4 P1 datacard/shape/transfer/unfolding hardening bugs**, and **7 strategic `BEYOND-COMBINE` / `ARCHITECTURAL` opportunities** where `combine-fit` can leapfrog Combine's Python-`eval` and binary-`RooWorkspace` fragility.

### Findings Summary Table

| ID | Title | Category | Priority | Effort | Horizon | Primary Location |
|---|---|---|---|---|---|---|
| **REV-PHYS-01** | Negative-Integral Interference Templates Silently Annihilated in Shape Expansion & Morphing | `BUG / HARDENING` | `P0` | `M` | `Pre-Wave-3` | `src/shapes.rs:489-504,616`, `src/model.rs:441-445` |
| **REV-PHYS-02** | `STXStoSMEFT` Per-Bin Rules Drop Decay & Total-Width Scaling; `STXStoEFTModel` Silently Uses Warsaw Instead of HEL | `BUG / HARDENING` | `P0` | `M` | `Pre-Wave-3` | `src/physics_model/builtin.rs:65-67,2638-2822,3143-3177` |
| **REV-PHYS-03** | `gmN` Triple Failure on Real Shape Cards (`rate = -1` Rejection, `N = 0` $N_{\text{bins}}$-Fold Yield Inflation, `lnN` Pruning) | `BUG / HARDENING` | `P0` | `S` | `Pre-Wave-3` | `src/datacard.rs:907`, `src/shapes.rs:482,497,634-640,659`, `src/cards/combine_cards.rs:969` |
| **REV-PHYS-04** | `[nofloat]` Silently Floats, `flatParam` Unwired, and `allConstrainedNuisances` Falsely Freezes Unconstrained `lnU`/`shapeU` | `BUG / HARDENING` | `P0` | `S` | `Pre-Wave-3` | `src/datacard.rs:639,951`, `src/model.rs:698,870,1387`, `src/selector.rs:92-97,275-279`, `src/snapshot.rs:734` |
| **REV-PHYS-05** | SM Higgs Coupling Model Defects: Wrong `xs_VH` Weighting (`r_vbf`), Dead Flat `MH` POI, `BRinv+BRundet` Singularity, Fragile Process/Decay Parsing | `BUG / HARDENING` | `P0` | `M` | `Pre-Wave-3` | `src/physics_model/builtin.rs:1331-1524,1557-1563,1682-1691,1895-2019,2449` |
| **REV-PHYS-06** | Missing `$CHANNEL`/`$MASS`/`$PROCESS` Substitution in `shapes` File Paths, Plus NLO Negative-Bin & Zero-Yield Systematic Template Crashes | `BUG / HARDENING` | `P1` | `M` | `Pre-Wave-3` | `src/shapes.rs:194,297,491,571-573,600-608`, `src/model.rs:441-456,983-985,1021` |
| **REV-PHYS-07** | `nuisance edit` & `combine-cards` Semantic Corruptions (`split` Missing `shape_rename_map`, Global-Rename Reordering, Stale `constr` Names, Asymmetric `flip`, Unanchored `turnoff=`) | `BUG / HARDENING` | `P1` | `M` | `Pre-Wave-3` | `src/cards/nuisance_edit.rs:600-608,1966-2034,2138-2178`, `src/cards/combine_cards.rs:818-831,936-954,1056-1058`, `src/physics_model/builtin.rs:198`, `src/datacard.rs:701,819` |
| **REV-PHYS-08** | `transfer.rs` `prepare_parametric_cell` Multi-Bin Normalization Drift, Stale `CellStat` Degeneracy & `postfit_shapes` Multi-POI/SMEFT Prefit Hazard | `BUG / HARDENING` | `P1` | `M` | `Pre-Wave-3` | `src/transfer.rs:653-711,773-785,878-922`, `src/postfit_shapes.rs:818,907` |
| **REV-PHYS-09** | `unfolding.rs` 0th-Order Ridge Shrinks Toward Zero Instead of SM (`1.0`), Response Matrix Loses Efficiency/OOF & Flattened L-Curve Coordinates | `BUG / HARDENING` | `P1` | `M` | `Pre-Wave-3` | `src/unfolding.rs:426-437,679-680,869-931`, `src/main.rs:1714` |
| **REV-PHYS-10** | $HH$ & Off-Shell Interference: `sqrt(0)` Boundary Gradient Singularity, 6-Template VBF `qqHH`/HEFT, Single-Higgs $\kappa_\lambda$ Coupling & Automatic PSD Positivity Audits | `BEYOND-COMBINE` | `P1` | `L` | `Wave-3` | `src/physics_model/builtin.rs:630,769-800,1045-1262`, `src/formula.rs:354-357` |
| **REV-PHYS-11** | Publication-Grade LHC Unfolding: Physical/Normalized $d\sigma/dx$ (`pb/GeV`), TUnfold Mode, Out-of-Fiducial/Fakes, 2D Double-Differential Regularization & Toy Coverage | `BEYOND-COMBINE` | `P1` | `L` | `Wave-3` | `src/unfolding.rs:25-90,415-478,783-931` |
| **REV-PHYS-12** | Real-World ABCD & Transfer-Factor Machinery: Ratio Reparameterization, 6/9-Region VR Non-Closure, Smooth `TF(x)` Polynomials, Multi-CR DAGs & 4-Region Signal Contamination Audits | `BEYOND-COMBINE` | `P1` | `L` | `Wave-3` | `src/transfer.rs:247-627,752-940`, `src/main.rs:2374-2430` |
| **REV-PHYS-13** | Versioned Data-Driven Physics Model Library: External LHCHWG YR4/YR5 (13 & 13.6 TeV) `MH` Spline Packs, `L1`/`K2Width`/`HiggsJPC`, 2HDM Alignment Initialization & `SMEFTsim` Validity/Truncation Diagnostics | `BEYOND-COMBINE` | `P1` | `L` | `Wave-3` | `src/physics_model/builtin.rs:1296-1461,1529-2070,2638-3390` |
| **REV-PHYS-14** | Composable Declarative Physics Models: Multiplicative `[[scale]]` Layers, `[[drop_nuisance]]` (`preProcessNuisances`), Parameterized `--PO` Templates & Ternary `:` Lexer Fix | `ARCHITECTURAL` | `P2` | `M` | `Wave-3` | `src/physics_model/declarative.rs:62-95,217-288`, `src/physics_model/mod.rs:91-107,392,451`, `src/main.rs:840-847` |
| **REV-PHYS-15** | Shape Ecosystem Expansion & Phased Wave 3 `RooWorkspace` Bridge: `TH3*` 3D MELA Templates, Immediate `RooDataHist` Ingestion & Clean IR Compilation | `ARCHITECTURAL` | `P1` | `L` | `Wave-3` | `src/shapes.rs:23-31,107-142,304-308`, `src/validate/official.rs:412-490`, `src/datacard.rs:693,1001` |
| **REV-PHYS-16** | Beyond-Combine HEP Interoperability Hub: Native HS3 `v0.2` Import/Export, `pyhf` JSON+Patchsets & `SLv1`/`SLv2`/`effective_sigma` HEPData/Spey Export | `BEYOND-COMBINE` | `P1` | `XL` | `Wave-4` | `src/model.rs`, `src/diagnostics.rs`, `src/postfit_shapes.rs`, `src/snapshot.rs` |

---

## Detailed Findings

### REV-PHYS-01 — Negative-Integral Interference Templates Silently Annihilated in Shape Expansion & Morphing

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/shapes.rs:489-504, 571-573, 616`, `src/model.rs:441-445`, `src/physics_model/builtin.rs:1045-1115`
- **Combine's Concession:** Because RooFit requires every standalone `RooAbsPdf` to be non-negative bin-by-bin (`CropUnderflows(1e-9)` inside `FastVerticalInterpHistPdf2` / `CMSHistFunc`), Combine *cannot* directly load a raw signed $gg \to HH$ box-triangle interference template (`hh_int`, whose integral and bins are negative due to destructive SM interference at $\kappa_\lambda = \kappa_t = 1$). Physicists had to invent the awkward 3-sample/6-sample positive Lagrange-basis workaround (`HHModel.py`) or collapse everything into `CMSInterferenceFunc`.
- **Current `v0.5.0` State:** `src/physics_model/builtin.rs:1045-1115` advertises Mode B1 (`mode=hh` / `diagrams`) specifically for the classic 3-template $gg \to HH$ diagram decomposition (`box -> kt^4`, `tri -> kt^2*kl^2`, `int -> kt^3*kl`). However, in any shape datacard where `hh_int` has a negative histogram integral (`integral < 0.0`, which is the physical sign of SM $gg \to HH$ box-triangle interference!), `src/shapes.rs:499` executes:
  ```rust
  let scale_shape = if integral > 0.0 { 1.0 / integral } else { 0.0 };
  ```
  This sets `scale_shape = 0.0`, multiplying **every bin** of `hh_int` to **`0.0`** at `src/shapes.rs:502` (`rates.push(c0 * h0[k] * scale_shape)`), and `src/shapes.rs:616` drops its `Template` (`else if integral > 0.0 { Some(t) } else { None }`) — **silently annihilating the entire interference term with zero warning or error!** Even if a signed interference histogram has a net-positive integral with negative bins (e.g., an $s$-channel resonance interference changing sign across $m_{HH}$ or $m_{t\bar{t}}$), `src/model.rs:441-444` clamps every morphed template bin `h[b] < 1e-9` to `1e-9`, silently destroying every destructive-interference bin before summing processes in the channel! Furthermore, `src/shapes.rs:571` rejects shape systematics on any template with `iu <= 0.0 || id <= 0.0`.
- **Recommended Superior Implementation:**
  1. Separate **signed-template handling** from ordinary positive MC templates via an explicit per-template flag `allow_negative_bins: bool` (enabled automatically for signed interference templates or via `shapes.rs` when `integral < 0.0` or marked by `interferenceModel`).
  2. In `src/shapes.rs:499, 616`, normalize non-zero signed templates by `integral.abs()` (preserving the sign of each bin `h0[k] / integral.abs()` while keeping `c0 = rate.abs()` or keeping `scale_shape = 1.0 / integral` when `integral.abs() > 0.0` and `c0 = rate`), and never silently zero out a negative-integral histogram!
  3. In `Template::shape` (`src/model.rs:441-445`), skip the per-process `1e-9` floor for signed/interference templates (or defer positivity flooring to the **coherent process group sum** $\sum_{p \in \text{group}} w_p(\vec\mu) h_{p,b}(\vec\theta) \ge 0$ before summing with backgrounds). This makes `combine-fit` strictly superior to RooFit/Combine: physicists can feed raw signed interference histograms directly without losing negative bins, while non-interference MC templates preserve exact Combine `1e-9` compatibility.
  4. For shape systematics on negative-integral templates (`src/shapes.rs:571-583`), compute `ku = iu / integral` and `kd = id / integral` using `integral.abs() > 0.0` whenever `iu` and `id` share the sign of `integral`, and emit a clear diagnostic if a systematic flips the overall integral sign.
- **Verification Criteria:**
  - Unit + integration test: multi-bin shape card for $gg \to HH$ with `hh_box > 0`, `hh_tri > 0`, and `hh_int < 0` (both `rate = -1` and explicit negative `rate`) under `-P interferenceModel --PO mode=hh`. Verify total bin yields at `(kl=1, kt=1)` equal `box + tri + int` to `< 1e-12`, and verify exact equivalence to Mode B2 Lagrange interpolation across `kl in [-10, 20]`.
  - Test a sign-changing $Z'/A \to t\bar{t}$ interference histogram (positive below $m_A$, negative above $m_A$) with a `shape` systematic: verify neither negative bins nor morph derivatives are zeroed out before process summation.

---

### REV-PHYS-02 — `STXStoSMEFT` Per-Bin Rules Drop Decay & Total-Width Scaling; `STXStoEFTModel` Silently Uses Warsaw Instead of HEL

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/physics_model/builtin.rs:55-68, 2638-2822, 3143-3177`
- **Combine's Concession:** Combine splits HEL (`STXStoEFTModel.py`) and Warsaw SMEFT (`STXStoSMEFTModel.py`) into two separate ~800-line Python scripts that hardcode `os.environ["CMSSW_BASE"]` (crashing standalone installs), build thousands of slow `RooAddition` nodes, and silently unfreeze all ~60 Wilson coefficients at `combine` load time.
- **Current `v0.5.0` State:** `apply_stxs_eft` has **three severe physics bugs**:
  1. **Per-bin STXS overrides silently drop decay and total-width scaling (`builtin.rs:3143-3177`):** In `stage1_2_smeft` (and any user JSON/TOML providing `bins` alongside `decay` and `total_width`), lines `3145-3149` match `.*/ggH_0J.*` and set `matched_formula = Some(form)` (containing **production scaling $S_P(\vec c)$ ONLY**). Line `3152` then checks `if matched_formula.is_none()`, **completely bypassing** `S_D(\vec c)` and `1 / S_tot(\vec c)` (and `expand_equations=1` Taylor expansion)! Consequently, `ggH_0J_hgg` ignores `cHW`/`cHB` in $H \to \gamma\gamma$ decay and ignores $\Gamma_{\text{tot}}(\vec c)$ renormalization — producing completely wrong EFT constraints for every Stage 1.2 fit!
  2. **`STXStoEFTModel` (HEL basis) silently runs Warsaw SMEFT (`builtin.rs:65-67, 2770`):** Dispatching `STXStoEFTModel` / `Stage0toEFT` / `AllStagestoEFT` sets `preset_name = "hel_stage0"`, which at line `2770` falls through to the **exact same Warsaw-basis POIs (`cHG, cHW, cHB, cHbox, cuH, cdH`)** as `stage0_smeft`! None of the actual HEL operators (`cG_x05`, `cA_x04`, `cWWPluscB_x02`, `cWWMinuscB_x02`, `cHW_x02`, `cHB_x01`, `cu_x01`, `cd_x01`, `cl_x01`) or the $16\pi^2$ loop rescaling exist.
  3. **Internal inconsistencies & unguarded negative yields in `builtin_eft_preset` (`builtin.rs:2638-2767`):** `total_width` omits `cuH` (present in `hgluglu`), `cHbox^2`, `cHW^2`, and `cHB^2`; decays `hcc`, `hmm`, `hzg`, `hss` are missing and silently default to `1.0` (`unwrap_or_default()` at line `3156`); and in `linear_only=1` mode, `ggH_PTH_GT200` (`1 + 24.5 * 10^-2 * cHG`) crosses **zero at `cHG = -4.08`** — strictly inside the default POI range `[-5, 5]` — triggering hard `NLL = +inf` walls with no warning or diagnostic.
- **Recommended Superior Implementation:**
  1. Refactor `EftParametrization` so per-bin STXS entries (`bins`) explicitly declare a `scope: "production" | "full"` field (defaulting to `"production"` when `decay`/`total_width` are present!). When `scope == "production"`, compose the matched STXS production polynomial $S_{P,\text{bin}}(\vec c)$ with the cell's parsed decay polynomial $S_D(\vec c)$ and total width $S_{\text{tot}}(\vec c)$ via **either** exact rational $S_{P,\text{bin}} S_D / S_{\text{tot}}$ or consistent $\mathcal{O}(1/\Lambda^4)$ Taylor expansion (`EftPoly::taylor_expand`), and error (instead of silently using `1.0`) if a signal decay mode is absent from `param.decay`.
  2. Automatically derive `total_width` from $\sum_f \text{BR}_f^{\text{SM}} S_f(\vec c)$ whenever `total_width` is omitted (guaranteeing exact algebraic consistency between partial widths and total width across all 10 SM decay channels!).
  3. Implement a true HEL preset (`cG`, `cA`, `cWWPluscB`, `cWWMinuscB`, `cHW`, `cHB`, `cu`, `cd`, `cl` with exact `STXStoEFTModel` $16\pi^2$ and $c_{WW} \pm c_B$ rotation) OR explicitly refuse `STXStoEFTModel` until the official `data/lhc-hxswg/eft/HEL/` table is loaded, rather than silently returning Warsaw coefficients.
  4. Add a direct native loader for CMS's official `SMEFTsim` / `EFT2Obs` directory format (`pois.yaml` + `prod.json` + `decay.json`, matching `STXStoSMEFTModel` without requiring `CMSSW_BASE` or Python).
- **Verification Criteria:**
  - Verify `stage1_2_smeft` on `ggH_0J_hgg`: partial derivatives wrt `cHW`, `cHB`, `cdH` (through `hgg` and `total_width`) match exact rational and Taylor-expanded analytic formulas to `< 1e-12`.
  - Verify `total_width` auto-closure: at any $\vec c$, $\sum_f \text{BR}_f^{\text{SM}} \mu_{P\to f} / \mu_P \equiv 1$ in rational mode.
  - Verify `STXStoEFTModel` creates genuine HEL POIs (never silent Warsaw substitution).

---

### REV-PHYS-03 — `gmN` Triple Failure on Real Shape Cards (`rate = -1` Rejection, `N = 0` $N_{\text{bins}}$-Fold Yield Inflation, `lnN` Pruning)

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/datacard.rs:907-913`, `src/shapes.rs:482, 497, 616, 634-640, 659`, `src/cards/combine_cards.rs:968-975`
- **Combine's Concession:** Combine defers the `alpha * N ≈ rate` consistency check from `DatacardParser.py` to `ModelTools.py` (after `TH1` integrals replace `rate = -1`), and hacks `gmN 0` by rewriting `rate = 0` to `1e-6` (`DatacardParser.py:651`) so downstream shape normalization does not divide by zero.
- **Current `v0.5.0` State:** Real CMS SUSY, Exotica, and rare-background shape cards using `gmN` hit **three distinct failures**:
  1. **Hard parser rejection of `gmN` with `rate = -1` (`src/datacard.rs:907`):**
     ```rust
     if (alpha * n - rates[cell]).abs() > (0.05 * rates[cell].max(1.0)).max(alpha) {
         return Err(...);
     }
     ```
     In shape datacards, `rate = -1` is the universal Combine convention meaning "take the rate from the histogram integral". Because `datacard.rs` runs *before* reading ROOT histograms, `(alpha * n - (-1.0)).abs()` fails on virtually every shape card that combines `rate = -1` with `gmN`!
  2. **`gmN 0` (zero observed CR events) inflates multi-bin shape yield by $N_{\text{bins}}$ and destroys the template shape (`src/shapes.rs:497, 616, 635-638`):** For a 0-event control region (`gmN 0 0.5`, `rate = 0.0`) with a multi-bin template shape of $B$ bins (integral `I > 0`), `shapes.rs:497` sets `c0 = 0.0`, `coefficient[c] = 0.0`, and `rates[k] = 0.0`. If that process has no shape systematic and no `autoMCStats`, line `616` sets `templates[c] = None`. Then line `637`:
     ```rust
     let weights = span(c).map(|k| (k, if total > 0.0 { alpha * rates[k] / total } else { alpha })).collect();
     ```
     assigns the **full undivided `alpha = 0.5` to EVERY bin $k = 0, \dots, B-1$**, flattening the histogram shape and inflating the expected background yield by a factor of **$B$** (`10×` for a 10-bin histogram)!
  3. **`combine-cards` prunes transfer-factor `lnN` systematics on `gmN 0` cells (`src/cards/combine_cards.rs:969`):** Because a `gmN 0` cell has `out_rates[cell] == 0.0` in the datacard (its actual expectation is $\alpha \theta$ with $\theta \sim \text{Gamma}(1)$, $\mathbb{E}[\theta] = 1$), `effects.iter().all(|e| out_rates[e.cell] == 0.0)` falsely treats any `lnN` or `shape` systematic affecting only `gmN 0` cells (such as the transfer-factor uncertainty on $\alpha$!) as unused and **silently deletes it**!
- **Recommended Superior Implementation:**
  1. In `src/datacard.rs:907`, skip the `alpha * n ≈ rate` check whenever `rates[cell] < 0.0` (a `rate = -1` sentinel on a shape card), and run the exact check inside `src/shapes.rs:490-493` *after* resolving `rate = integral`.
  2. In `src/shapes.rs:633-640`, compute per-bin `gmN` alphas directly from the normalized template shape `h0[k] / integral` whenever `nominal[c]` has `integral > 0.0` (regardless of whether `total == 0.0` because `N == 0`!), and preserve the unit shape in `Template` or per-bin `alphas` so $\sum_{k=0}^{B-1} \alpha_k = \alpha$ identically for both `N = 0` and `N > 0`.
  3. In `src/cards/combine_cards.rs:965-975`, define a cell as active if `out_rates[c] != 0.0` **OR** `c` appears in any `gmN` line with `alpha > 0.0`, preventing transfer-factor systematics on `gmN 0` cells from ever being pruned.
  4. In `src/model.rs:1004-1034`, emit a `lint` warning if a `gmN` cell also carries non-zero histogram MC errors under `autoMCStats` (double-counting CR statistics).
- **Verification Criteria:**
  - Parse + fit a 5-bin shape card with `rate = -1` and `cr gmN 10 0.5` -> matches Combine `NLL`, best-fit $\hat r$, and $\hat\theta_{\text{cr}}$ to `< 1e-6`.
  - Parse + fit a 10-bin shape card with non-uniform template shape, `rate = 0`, `cr gmN 0 0.5`, and transfer-factor `tf_unc lnN 1.20` (both with and without `autoMCStats`, and after `combine-cards`): verify $\sum_k \nu_k(\theta=1) = 0.5$ with exact template shape and `tf_unc` retained.

---

### REV-PHYS-04 — `[nofloat]` Silently Floats, `flatParam` Unwired, and `allConstrainedNuisances` Falsely Freezes Unconstrained `lnU`/`shapeU`

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/datacard.rs:639-644, 951-955`, `src/model.rs:698-700, 870-876, 1387-1393`, `src/selector.rs:92-97, 275-279`, `src/snapshot.rs:734, 797`
- **Combine's Concession:** Combine separates `mc->GetNuisanceParameters()` (all nuisances) from constrained nuisances (`allConstrainedNuisances` in `Combine.cc:668-675`, which checks constraint PDFs so unconstrained `lnU`, `shapeU`, `rateParam`, and `flatParam` stay floating in stat-only breakdowns), freezes `[nofloat]` nuisances in `ModelTools.py`, and tags `flatParam` variables with the `"flatParam"` RooFit attribute.
- **Current `v0.5.0` State:** Three interconnected parameter-semantics bugs silently alter real fits and stat/syst breakdowns:
  1. **`[nofloat]` nuisances silently float free (`src/datacard.rs:639`, `src/model.rs:698, 870`):** `datacard.rs` carefully strips `[nofloat]` and records the name in `card.nofloat`, and `combine_cards.rs` / `nuisance_edit.rs` propagate it — yet **`src/model.rs` never reads `card.nofloat` at all!** Every nuisance declared `syst[nofloat] lnN 1.10 -` silently floats unconstrained by the `[nofloat]` directive in every fit.
  2. **`allConstrainedNuisances` and `breakdown` falsely freeze unconstrained `lnU` and `shapeU` (`src/selector.rs:92-97, 275-279`, `src/snapshot.rs:734, 797`):**
     ```rust
     // src/selector.rs:92-97
     pub fn is_model_nuisance(model: &Model, k: usize) -> bool {
         if model.pois.contains(&k) || model.is_constraint_ignored(k) { return false; }
         model.is_constrained(k) || model.is_flat(k) // <-- includes lnU and shapeU!
     }
     // src/selector.rs:275-279
     if token == "allConstrainedNuisances" {
         for &p in nuisances { push_unique(&mut out, &mut seen, p); } // <-- freezes lnU/shapeU too!
     }
     ```
     In real CMS CR+SR fits, analysts frequently encode freely floating background normalizations as `lnU` (e.g., `norm_Wjets lnU 2.0` or `10.0`, mathematically equivalent on its interior to a `rateParam` / `flatParam`). Because `allConstrainedNuisances` freezes `lnU`/`shapeU` alongside Gaussian/Poisson nuisances, `combine-fit breakdown` and `--freezeParameters allConstrainedNuisances` **misclassify data-driven CR statistical normalization uncertainty as systematic uncertainty** instead of statistical uncertainty!
  3. **`card.flat_params` never wired into `Model::build`, and `Model::is_flat_param` misses dynamically added parameters (`src/model.rs:1387-1393`):** `card.flat_params` is parsed in `datacard.rs:951` and never read in `model.rs`. Meanwhile `Model::is_flat_param(k)` restricts `k < self.n_lnn + self.n_rp`, returning `false` for all freely floating CR/ABCD bin parameters added via `model.add_parameter` in `src/transfer.rs` and auxiliary floating parameters added in `src/physics_model/`! Consequently `--freezeWithAttributes flatParam` and `--X-assign-flatParam-prior` silently miss them.
- **Recommended Superior Implementation:**
  1. In `Model::build` (`src/model.rs:870-876`), add all indices matching `card.nofloat` into `model.constant`.
  2. In `src/selector.rs:275-279`, restrict `token == "allConstrainedNuisances"` to `p` satisfying `ParamRef::Param(k) => model.is_constrained(k)` or `ParamRef::BbBin(_)` (excluding `lnU`/`shapeU` flat nuisances!). Keep `all` selecting all nuisances (matching Combine's distinction between `all` and `allConstrainedNuisances`). Update `snapshot.rs:797` (`breakdown`) to freeze `allConstrainedNuisances` (not `lnU`/`shapeU`) for the `"stat"` step, and emit a clear note listing any remaining floating unconstrained parameters (`rateParam`, `lnU`, `flatParam`).
  3. Wire `card.flat_params` into `Model::param_attributes` (`"flatParam"`) in `Model::build`, and redefine `Model::is_flat_param(k)` as `!self.pois.contains(&k) && !self.is_constrained(k) && !self.is_flat(k) && (k >= self.n_lnn || has_flat_attr)` so dynamically added floating background parameters in `transfer.rs` and declarative/physics models behave consistently with datacard `rateParam`/`flatParam`.
- **Verification Criteria:**
  - Fit a card with `s[nofloat] lnN 1.30 -`: verify `s` stays fixed at `0.0` and does not appear in `FitResult::names`.
  - Run `breakdown` and `--freezeParameters allConstrainedNuisances` on two mathematically equivalent CR+SR cards — one using `bkg_sf rateParam * bkg 1 [0.1,10]` and one using `bkg_sf lnU 10.0`: verify both yield the exact same `stat` and `syst` uncertainties to `< 1e-6`!
  - Verify `--freezeWithAttributes flatParam` freezes both datacard `flatParam`s and `transfer.rs` floating CR bin parameters.

---

### REV-PHYS-05 — SM Higgs Coupling Model Defects: Wrong `xs_VH` Weighting (`r_vbf`), Dead Flat `MH` POI, `BRinv+BRundet` Singularity & Fragile Process/Decay Parsing

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/physics_model/builtin.rs:1331-1461, 1463-1524, 1557-1563, 1628, 1682-1691, 1727-1735, 1895-2019, 2449`
- **Combine's Concession:** Combine's `LHCHCGModels.py` and `SMHiggsBuilder.py` load `MH`-dependent cubic splines from `data/lhc-hxswg/` for 7/8/13/14 TeV (and YR5 13.6 TeV in `v11.1.0` PR #1255), compute `VH = WH + ZH` from actual $\sigma_{WH}(m_H, \sqrt{s})$ and $\sigma_{ZH}(m_H, \sqrt{s})$ tables, and support `L1` coupling ratios and `K2Width` — though plagued by silent `BRU=1` unconstrained variables and filename-sniffing in `getHiggsProdDecMode`.
- **Current `v0.5.0` State:** `src/physics_model/builtin.rs` contains **six concrete physics/domain bugs** in the SM Higgs coupling family:
  1. **`xs_VH` uses `tbl.r_vbf` instead of $\sigma_{ZH}/\sigma_{WH}$ (`builtin.rs:1557-1563`, `2449`):**
     ```rust
     h.insert("xs_VH".into(), format!("(({kw})^2 + ({:.15e})*({kz})^2) / ({:.15e})", tbl.r_vbf, vbf_den));
     ```
     `tbl.r_vbf = 0.364` is the **VBF** $ZZ$-to-$WW$ fusion ratio ($\sigma_{ZZH}^{\text{VBF}} / \sigma_{WWH}^{\text{VBF}}$)! For associated production `VH = WH + ZH` at 13 TeV (YR4, $m_H = 125\text{ GeV}$), $\sigma_{WH} = 1.373\text{ pb}$ and $\sigma_{ZH} = 0.8839\text{ pb}$ ($\sigma_{qqZH} = 0.7612\text{ pb}$, $\sigma_{ggZH} = 0.1227\text{ pb}$), so the $Z/W$ ratio is **`0.644`** (nearly **2× larger** than `0.364`), plus `ggZH` brings a $t$–$Z$ box-triangle interference contribution! The exact same wrong `r_vbf` formula is reused for `VH` in `rWZrZ` (`builtin.rs:2449`).
  2. **`--PO higgsMassRange=lo,hi` creates a 100% dead flat POI `MH` (`builtin.rs:126, 1789, 1917, 2118, 2269, 2367, 3063, 3292`):** Every Higgs model accepts `higgsMassRange=120,130`, adds `MH` to `model.pois`, and **never wires `MH` into a single BR, XS, or loop-scaling formula** (all coefficients are frozen numbers at `mass = 125.0`, and `SmHiggsParams::for_mass_energy` clamps `mass` to `[125.00, 125.38]` at line `1333`). Any fit with `higgsMassRange=` immediately hits a **singular Hessian (`dNLL/dMH ≡ 0`)**!
  3. **`13.6 TeV` Run 3 is a 60% linear hack, not LHCHWG YR5 (`builtin.rs:1369-1394`):** Instead of official LHCHWG Run 3 13.6 TeV tables (added in Combine `v11.1.0` PR #1255), `13p6TeV` linearly mixes YR4 13 TeV and 14 TeV (`w = 0.6`), which deviates from real NNLO+N$^3$LO 13.6 TeV $tHq$/$tHW$/$ggZH$ scaling and PDF updates.
  4. **`BRinv + BRundet >= 1.0` causes division by zero and negative yields (`builtin.rs:1682-1691, 1992, 2003`):** Both `BRinv` and `BRundet` have independent bounds `(0.0, 1.0)`. At `BRinv = 1.0` (boundary of `c7inv`/`cVcFinv`) or `BRinv + BRundet = 1.0` (`K2Undet`), `kappa_H2 = num / (br_sum * 0.0) = +inf`, producing `NaN` gradients in `pw_decay / kappa_H2`, and for `BRinv + BRundet > 1.0`, `kappa_H2 < 0` turns **all visible Higgs yields negative**!
  5. **Positive-only `c5`/`c7` kappa bounds forbid wrong-sign Yukawas & `hgluglu` omits `kappa_c` (`builtin.rs:1628, 1895, 1919, 1928-1933`):** All five core kappas are locked to `[0.0, ...]` with no `--PO k*Range=` overrides, blocking standard LHC tests of negative $\kappa_t$ (in $tHq$, $H\to\gamma\gamma$) and wrong-sign $\kappa_b < 0$; `hgluglu` ignores `kappa_c` even when `addKappaC=1`; and `dohcc=1` / `BRU=1` are silently no-ops instead of either implementing `kappa_c` / partial-width uncertainties or warning clearly.
  6. **Brittle process/decay parser (`builtin.rs:1463-1524`):** `KNOWN_PROD` rejects standard CMS Run 2/3 names `qqZH`, `ggF`, `VBF`, `tH`, `WplusH`, `WminusH`, `ggH125`, `VHlep`, `VHhad`. Decay parsing uses `process.rsplit_once('_')` (checking ONLY the final underscore token!), failing on ubiquitous CMS names like `ggH_hgg_2018`, `qqH_hzz_13TeV`, `ggH_htt_0J_PTH_0_10`, `WH_hbb_13p6TeV`, `ggH_hmumu`, `ggH_htautau`, `ggH_hgamgam`.
- **Recommended Superior Implementation:**
  1. Fix `xs_VH` immediately using actual YR4/YR5 cross sections: `xs_VH = (sigma_WH * xs_WH + sigma_qqZH * xs_ZH + sigma_ggZH * xs_ggZH) / (sigma_WH + sigma_qqZH + sigma_ggZH)` (and fix `rWZrZ` `VH` accordingly).
  2. Replace the 2-point clamped `SmHiggsParams` with true piecewise-cubic `MH` splines (see **REV-PHYS-13**), and until symbolic `MH` splines are wired into `Expr`, **return a clear error** when `--PO higgsMassRange=...` is passed on a binned-template model whose templates do not depend on `MH`, rather than silently creating a singular flat POI!
  3. Reparameterize `K2Undet` cleanly as `BR_BSM in [0, 1 - eps]` with `BRinv = BR_BSM * f_inv` (or enforce upper bound `1.0 - 1e-6` and smooth barrier/constraint on `BRinv + BRundet <= 1 - 1e-6`), and rewrite visible scaling algebraically as `xs_prod * pw_decay * (1.0 - BRinv - BRundet) / kappa_H2_vis` — **completely eliminating the `0/0` and `1/inf` boundary singularity at `BRinv = 1.0`!**
  4. Tokenize `(process, channel)` across **all** `_`-separated tokens with canonical synonym maps (`qqZH -> ZH`, `ggF -> ggH`, `VBF -> qqH`, `WplusH/WminusH -> WH`, strip mass suffix `125`, decay aliases `hmumu -> hmm`, `htautau -> htt`, `hgamgam/hgammagamma -> hgg`, `hzz4l -> hzz`, `hww2l2nu -> hww`), and support `--PO k{W,Z,t,b,tau,mu,c,g,gam}Range=lo,hi` + optional signed Yukawa bounds in `c5`/`c7`.
- **Verification Criteria:**
  - Verify `xs_VH` at `(kW=1, kZ=2, kt=1, kb=1)` matches Combine `SMHiggsBuilder` 13 TeV YR4 within `< 1e-4` (fixing the current ~2× error in `kZ^2` weight).
  - Verify `cVcFinv` and `K2Undet` evaluate finite NLL and exact finite-difference-verified gradient at `BRinv = 1.0` (`(1 - BRinv) / kappa_H2_vis` yields `0.0` with finite derivative!).
  - Unit-test `parse_higgs_prod_dec` on 20 real Run 2/3 CMS process/channel names (`ggH_0J_PTH_0_10_hgg_2018`, `qqZH_had_hbb_13p6TeV`, `WminusH_lep_hww2l2nu`, `ggF_hmumu`, `VBF_htautau`, `ggH125_hzz4l`).

---

### REV-PHYS-06 — Missing `$CHANNEL`/`$MASS`/`$PROCESS` Substitution in `shapes` File Paths, Plus NLO Negative-Bin & Zero-Yield Systematic Template Crashes

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/shapes.rs:194, 297, 489-504, 570-583, 600-608`, `src/model.rs:441-456, 983-985, 1021`
- **Combine's Concession:** Combine substitutes `$CHANNEL`, `$PROCESS`, `$MASS`, and custom `$WORD` into **both** the ROOT file path (`shapes * * inputs/$CHANNEL_M$MASS.root ...`) and histogram key (`ShapeTools.py`), accepts `--X-no-check-norm`, handles zero-integral systematic templates without hard-aborting the entire card, and floors negative NLO MC bin contents consistently inside `FastVerticalInterpHistPdf2`/`CMSHistFunc` — while silently swallowing zero-bin `shapeN` variations and leaking `1e-9` into inactive bins.
- **Current `v0.5.0` State:** Five real-world CMS shape-card pitfalls trip up `src/shapes.rs` and `src/model.rs`:
  1. **`shapes` file path never expands `$CHANNEL`, `$PROCESS`, or `$MASS` (`src/shapes.rs:194, 297`):** Both `read_cells` and `Reader::get` compute `let path = self.base.join(&line.file);` verbatim without calling `shapes::name(&line.file, p, b, mass)`! Any real CMS datacard using per-channel or per-mass ROOT files (`shapes * * templates/$CHANNEL.root $PROCESS $PROCESS_$SYSTEMATIC` or `shapes * * hists_M$MASS.root ...`) immediately fails with `No such file or directory`.
  2. **Zero-yield systematic templates hard-crash card loading (`src/shapes.rs:571-573`):**
     ```rust
     if integral > 0.0 && (iu <= 0.0 || id <= 0.0) {
         return Err(format!("{}: non-positive integral for {p} in {ch}", syst.name));
     }
     ```
     In high-$p_T$ / high-$m_{jj}$ / boosted signal regions with sparse MC (e.g., 1–2 events in nominal), a `JESDown` or `btagDown` shift routinely migrates all events out of the region (`id == 0.0`). `combine-fit` aborts the entire fit instead of treating the vanished template gracefully (clamping $\kappa_{\text{down}}$ to a configurable floor like `1e-3` with a diagnostic warning, or falling back to zero-variation shape + norm).
  3. **Inconsistent handling of negative NLO `aMC@NLO` bin contents (`src/shapes.rs:489-504`, `src/model.rs:441-445, 983-985, 1021`):**
     - If a process has a negative tail bin (`h0[k] = -0.3`, `e0[k] = 0.8`) and **no** shape systematics / `autoMCStats`, `shapes.rs:616` creates no `Template`, leaving `model.rate[k] = -0.3` **unclamped** (diverging from Combine, which floors per-process positive templates at `0`/`1e-9`).
     - With `autoMCStats`, `model.rs:984` (`if content > 0.0`) and `model.rs:1021` (`v < 0.0`) silently set `rel_err = 0.0` and skip per-process MC stats for negative bins, **underestimating MC statistical uncertainty** precisely in the NLO-weight cancellation bins where MC error is largest!
  4. **Shape morphing extrapolation past $|\theta| > 1$ & `shapeN` zero-bin trap (`src/shapes.rs:600-608`, `src/model.rs:441-456`):**
     - In `shapeN` (`shapes.rs:601`), if `h0[k] > 0` and `Down[k] == 0`, `ratio(0.0)` returns `0.0` ($\ln 1 = 0$), silently disabling the downward systematic in that bin (Combine's `FastTemplate_Old.cc` bug).
     - In `shape` (`model.rs:441-444`), linear extrapolation past $|\theta| > 1$ hits the hard piecewise kink `h[b] < 1e-9 -> dh[b] = 0.0`; in `TemplateMode::Events` (`autoMCStats` `hist-mode = 1`), `renormalise` is `false`, so cropped bins silently inflate total process yield.
  5. **No `--X-no-check-norm` and unchecked `data_obs` mismatch (`src/shapes.rs:430-455, 491-493`):** MC rate vs integral is hard-enforced at 1% with no `--X-no-check-norm` escape hatch (needed for cards with intentional scaling factors), while `data_obs` integral vs datacard `observation` is never checked at all (Combine checks 0.5%).
- **Recommended Superior Implementation:**
  1. Expand `shapes::name(&line.file, p, b, mass)` at `src/shapes.rs:194` and `src/shapes.rs:297` (and apply `--keyword-value` substitution consistently across native and Combine CLI loaders).
  2. Add a configurable `ShapePolicy` (`CombineCompat` vs `StrictPhysics`):
     - For non-interference templates with isolated negative NLO bins: floor negative MC bins to `0.0` (or `1e-9` in `CombineCompat`) consistently whether or not a `Template` object exists, while **retaining `e0[k]`** as an additive Gaussian MC error in `autoMCStats` so NLO cancellation bins never lose their statistical uncertainty!
     - For zero-integral systematic templates (`iu <= 0` or `id <= 0` when `integral > 0`): emit a structured warning, drop the undefined shape morph component (`u = h0` or `d = h0`), and cap the normalization variation at `kappa_floor` (default `1e-3`, matching CMS practice) rather than crashing.
     - For `shapeN` empty variation bins (`v <= 0`, `h0 > 0`): offer a `SafeLogMorph` mode flooring `v` to `1e-6 * h0[k]` instead of silently setting $\ln(v/h_0) = 0$.
     - Support `--X-no-check-norm` and add Combine's `0.5%` `data_obs` integral consistency check when `observation >= 0`.
- **Verification Criteria:**
  - Load a datacard with `shapes * * dir/$CHANNEL_M$MASS.root $PROCESS $PROCESS_$SYSTEMATIC` -> resolves files cleanly in both `combine-fit fit` and `combine-fit combine`.
  - Load a card where `JESDown` has 0 integral in one tail channel -> succeeds with explicit warning and finite post-fit NLL/gradient.
  - Test an `aMC@NLO` template containing one bin with `content = -0.2, error = 0.9` under `autoMCStats`: verify its `0.9` MC error is preserved in `T_b` instead of zeroed out.

---

### REV-PHYS-07 — `nuisance edit` & `combine-cards` Semantic Corruptions (`split` Missing `shape_rename_map`, Global-Rename Reordering, Stale `constr` Names, Asymmetric `flip`, Unanchored `turnoff=`)

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/cards/nuisance_edit.rs:600-608, 1966-2034, 2138-2178`, `src/cards/combine_cards.rs:818-831, 936-954, 1056-1058`, `src/physics_model/builtin.rs:198, 236`, `src/datacard.rs:701, 819`
- **Combine's Concession:** Combine's `NuisanceModifier.py` and `combineCards.py` are notoriously order-sensitive and bug-ridden (`compareParamSystLines` compares `a[1] != a[1]`, `freeze` short-circuits, `flip` inverts `[kd, ku]` instead of swapping). `combine-fit` already fixed several of these, but introduced or inherited subtle regressions in production CMS card-editing workflows.
- **Current `v0.5.0` State:** Direct source audit revealed **seven concrete bugs** across card parsing, editing, and combination:
  1. **`nuisance edit split` on `ShapeSyst` never populates `shape_rename_map` (`nuisance_edit.rs:1966-2034`):** Splitting a shape systematic (the standard CMS Run 2/3 decorrelation idiom, e.g. `nuisance edit split * * CMS_scale_j CMS_scale_j_corr CMS_scale_j_uncorr 0.7`) creates `ShapeSyst` entries for `CMS_scale_j_corr` and `CMS_scale_j_uncorr` **without recording `old_name` (`CMS_scale_j`) in `card.shape_rename_map`** (nor transferring `shape_opt_asym` or `flipped_shapes`)! When `shapes::expand` runs, it searches the ROOT file for `*_CMS_scale_j_corrUp` instead of `*_CMS_scale_jUp` — **guaranteed crash on every shape split!**
  2. **`combine_cards` reorders all `global_renames` after all `local_edits` (`combine_cards.rs:919-937`):** Collecting `global_renames` into a separate vector appended *after* `local_edits` breaks valid sequential edit chains such as `nuisance edit rename old new` followed by `nuisance edit drop * ch1 new` or `nuisance edit freeze new` (the local edit runs before `new` exists and errors out!).
  3. **`combine_cards` PR #1238 pruning check fails on regex `nuisance edit` names (`combine_cards.rs:940-954, 976`):** `edit_referenced` inserts raw regex patterns (e.g. `CMS_eff_.*`) into a `HashSet<String>` and checks literal `!edit_referenced.contains(&name)` — so a systematic matched by a regex `nuisance edit` can still be erroneously pruned before the edit runs!
  4. **`combine_cards` silently discards conflicting `rateParam` initial/bounds (`combine_cards.rs:818-831`) and wipes edit metadata (`combine_cards.rs:1056-1058`):** Unlike `param`/`extArg`, merging two cards with the same `rateParam` name but conflicting `[lo,hi]` or initial values silently drops the second card's definition; and combining already-edited in-memory cards resets `shape_rename_map`, `param_rename_map`, and `flipped_shapes` to empty!
  5. **`nuisance edit rename` never updates `card.constrs` (`nuisance_edit.rs:600-608`):** `rename_in_formula_args` updates `card.formulas` (`rateParam` formulas) but ignores `card.constrs`, breaking Tikhonov or custom `constr` formulas referencing a renamed parameter!
  6. **`nuisance edit flip` inverts asymmetric `lnN` instead of swapping and ignores `p2n`/`n2p` on shapes (`nuisance_edit.rs:2138-2178`):** Inverting `(1/kd, 1/ku)` on `0.90/1.20` changes the $\pm 1\sigma$ variations from $(-10\%, +20\%)$ to $(+11.1\%, -16.7\%)$ (contradicting the module doc at line `12` which says *"swaps `kappa_down`/`kappa_up`"*!), and `p2n`/`n2p` flags are completely ignored for `ShapeSyst` (always flipping unconditionally).
  7. **Three minor parser/multiSignalModel edge bugs:**
     - `src/physics_model/builtin.rs:198`: `turnoff=ggH` expands to `map=.*/(ggH):0` without `$` anchor, turning off `ggH_hgg`, `ggH_bkg`, `ggH_ALT` too! And line `236` `rest.split_once(':')` breaks if the regex in `map=` uses non-capturing `(?:a|b)`!
     - `src/datacard.rs:701` (and `combine_cards.rs:1119`): `rateParam` wildcard detection checks only `.contains('*')`, ignoring `?` and `[...]` even though `datacard::matches()` supports full shell globs.
     - `src/datacard.rs:816-824`: legacy v0.1 check still hard-rejects `r param 1.0 0.2 [-2, 4]` (`lo != 0.0`) even though `v0.5.0` supports negative `r`!
- **Recommended Superior Implementation:**
  1. In `apply_split` (`nuisance_edit.rs:1967-2034`), propagate the resolved original histogram name from `card.shape_rename_map` (falling back to `src_name`) to both `new_name1` and `new_name2`, along with `flipped_shapes` and `shape_opt_asym`.
  2. Preserve per-card sequential edit ordering in `combine_cards.rs` (only hoisting cross-card global renames when explicitly flagged, or tracking a sequential per-card edit stream), match `edit_referenced` using compiled regexes, validate `rateParam` range conflicts (or warn cleanly), and merge `shape_rename_map`/`flipped_shapes` when combining pre-edited cards.
  3. Update `rename_in_formula_args` to rewrite both `card.constrs[i].args` and identifier tokens inside `card.constrs[i].formula`.
  4. On `flip` for asymmetric `lnN`: swap `(kd, ku)` by default in native mode (matching $\theta \mapsto -\theta$), with explicit `CombineCompat` option if replicating Combine's `1/x` bug; for `ShapeSyst` with `p2n`/`n2p`, inspect nominal vs Up/Down integral sign or emit a clear error instead of silently ignoring `p2n`/`n2p`.
  5. Anchor `turnoff=` with `$` (`map=.*/(p1|p2)$:0`), parse `map=` splitting on `:` outside parentheses/brackets, check `['*', '?', '[']` in `datacard.rs:701`, and remove the obsolete `lo != 0.0` ban on `r param` at `datacard.rs:819`.
- **Verification Criteria:**
  - End-to-end test: shape card + `nuisance edit split * * JES JES_corr JES_uncorr 0.6` -> loads ROOT histograms `*_JESUp`/`*_JESDown` for both split nuisances and reproduces identical quadrature variance at nominal.
  - Test `combine-cards` on a card with `nuisance edit rename old new` followed by `nuisance edit freeze new` -> succeeds with `new` frozen.
  - Test `multiSignalModel --PO turnoff=ggH` on a card containing `ggH` and `ggH_ALT` -> zeroes `ggH` while leaving `ggH_ALT` intact.

---

### REV-PHYS-08 — `transfer.rs` `prepare_parametric_cell` Multi-Bin Normalization Drift, Stale `CellStat` Degeneracy & `postfit_shapes` Multi-POI/SMEFT Prefit Hazard

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/transfer.rs:653-711, 773-785, 878-922`, `src/postfit_shapes.rs:818, 907`
- **Combine's Concession:** Combine requires physicists to build separate `RooParametricHist` C++ objects in PyROOT before `text2workspace.py` so `autoMCStats` knows not to attach MC statistical errors to those processes (`CMSHistErrorPropagator` skips non-`CMSHistFunc` PDFs) — and `PostFitShapesFromWorkspace` requires manually passing `--freeze` or `--setParameters` for multi-POI / SMEFT prefit plots.
- **Current `v0.5.0` State:** Because `apply_transfer_factors` and `apply_abcd` mutate an already-built `Model` in place, three concrete numerical bugs occur:
  1. **Multi-bin normalization drift when replacing zero placeholder bins (`src/transfer.rs:653-687`):** In `prepare_parametric_cell`, each bin `k` is processed in a loop. Inside `TemplateMode::Density`, if bin `pos` has `t.h0[pos] <= 0.0`, line `663` mutates `t.h0[pos]` in place and computes `new_denom = t.h0.iter().sum()`, then sets `model.rate[cell] = 1.0 / (t.h0[pos] / new_denom)`. When a *subsequent* bin `pos' > pos` also has `t.h0[pos'] <= 0.0`, mutating `t.h0[pos']` **increases `t.h0.iter().sum()` retroactively**, breaking `rate[cell_pos] * (t.h0[pos] / sum(t.h0)) == 1.0`! For example, on a 2-bin template `h0 = [1.0, 0.0]`, bin 0's effective yield silently drops to **`0.6667 * param_0` (a 33% normalization bias!!)**.
  2. **Stale below-threshold `autoMCStats` `CellStat` parameters create a degenerate flat direction (`src/transfer.rs:686`, `src/model.rs:1015-1030, 1608-1613`):** `prepare_parametric_cell` sets `model.rel_err[cell] = 0.0` and `t.err[pos] = 0.0`, which clears merged BB-lite errors — **but it never removes or freezes `model.cell_stats` entries already created by `Model::build::setup_mc_stats`!** In any CR bin with low placeholder MC counts ($n_{\text{eff}} \le \text{threshold}$), `cell_stats` already created a floating per-process Poisson parameter `prop_binCR_bin0_qcd` that multiplies the exact same cell as `abcd_cr1_bin_0` (`f[cell] *= params[s.param] / n` at `model.rs:1610`), producing a **perfectly collinear flat direction** that breaks Hessian inversion and biases CR uncertainties!
  3. **Naive CR initialization ignores other MC backgrounds (`src/transfer.rs:690-711`), and `postfit_shapes.rs:818, 907` hardcodes `r = 1.0` / `r = 0.0` for multi-POI & SMEFT models:**
     - When a CR has `obs = 100`, minor MC `ttbar = 90`, and placeholder `qcd = 1.0`, `initial_and_bounds_for_bin` initializes `qcd = 100` instead of `max(min_yield, obs - other_bkg) = 10`.
     - In `src/postfit_shapes.rs:818`, prefit shapes unconditionally force `model.with_value(&model.initial, &model.poi, 1.0)`. On SMEFT (`cHG`, where SM is `0.0`!) or 2HDM (`cosbma`, where alignment SM is `0.0`!), forcing `pois[0] = 1.0` plots prefit shapes at an extreme BSM distortion (`cHG = 1.0` or `sin(beta-alpha) = 0`)! And at `postfit_shapes.rs:907`, `fit_b` fixes only `pois[0] = 0.0`, leaving `pois[1..]` floating in multi-POI models!
- **Recommended Superior Implementation:**
  1. In `src/transfer.rs`, replace per-cell in-place `t.h0[pos]` mutation with a **two-pass** update over all affected cells (or detach parametric cells cleanly from `TemplateMode::Density` when no morphs exist, setting `rate[cell] = 1.0` and `shape = 1.0` directly). If morphs *do* exist on a parametric template, update all zero entries of `t.h0` first, recompute `t.integral`, and then set `model.rate[cell] = 1.0 / shape_nominal` in pass 2.
  2. In `prepare_parametric_cell`, prune any `model.cell_stats` entry whose `s.cell == cell` (and freeze/mark unused its `prop_bin...` parameter in `model.constant` and `model.ignored_constraints`), and recompute `model.bb[bin]` cleanly if `qcd` was the sole contributor to `bb[bin]`.
  3. In `initial_and_bounds_for_bin`, subtract the pre-fit sum of non-parametric backgrounds in `bin_idx` from `obs` (`(obs - other_bkg_yield).max(min_yield)`).
  4. In `src/postfit_shapes.rs:818, 907`, respect `model.initial` (SM reference point) for prefit unless explicitly overridden via `PostFitShapesOptions::prefit_poi_values`, and define B-only via an explicit `bonly_poi_values` map (defaulting to `0.0` for signal-strength POIs, and warning/requiring explicit config on non-linear coupling/SMEFT/2HDM models where `pois = 0` is NOT background-only!).
- **Verification Criteria:**
  - Multi-bin `apply_abcd` / `apply_transfer_factors` on a 4-bin `TemplateMode::Density` card where `h0 = [1.0, 0.0, 2.0, 0.0]`: verify `cell_yields` at nominal equals `[p_0, p_1, p_2, p_3]` to `< 1e-12` in every bin!
  - Apply `apply_abcd` on a card with `autoMCStats 10` where `qcd` had `n_eff = 3 <= 10`: verify `cell_stats` has zero entries referencing the ABCD cells and the full Hessian is strictly positive definite.
  - Run `compute_postfit_shapes` on a `STXStoSMEFT` model: verify prefit shapes evaluate at SM (`c_i = 0.0`), not `cHG = 1.0`.

---

### REV-PHYS-09 — `unfolding.rs` 0th-Order Ridge Shrinks Toward Zero Instead of SM (`1.0`), Response Matrix Loses Efficiency/OOF & Flattened L-Curve Coordinates

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/unfolding.rs:426-437, 679-680, 869-931`, `src/main.rs:1714`
- **Combine's Concession:** Combine provides no built-in unfolding engine at all (`regularisation.md` merely tells users to hand-write `constr` lines in Python — with a famous stencil typo `@0-2*@2+@1` in `regularisation.md:124` — and script external $\delta$ scans).
- **Current `v0.5.0` State:** `src/unfolding.rs` is a major step beyond Combine, but has **four concrete physics/numerical flaws**:
  1. **`RegOrder::Zeroth` shrinks unfolded signal strengths toward `0.0` instead of `1.0` (`src/unfolding.rs:427-436`):**
     ```rust
     RegOrder::Zeroth => {
         // penalizes sum_i w_i * r_i^2 !
         let expr = Expr::Binary('*', Box::new(Expr::Number(sw)), Box::new(Expr::Arg(0)));
     }
     ```
     Because truth POIs $r_i = \sigma_i / \sigma_i^{\text{MC}}$ are normalized to **`1.0`** at the SM/MC truth, penalizing $r_i^2$ actively pulls every unfolded bin toward **zero cross section**! Running `bias_test` on an exact SM Asimov dataset (`injected = [1, 1, ..., 1]`) with `RegOrder::Zeroth` produces a severe systematic negative bias in every bin! (Standard Tikhonov 0th-order regularization in HEP unfolding penalizes $\|( \vec r - \vec r_{\text{ref}} )\|_2^2$ with default $\vec r_{\text{ref}} = \vec 1$.)
  2. **`migration_matrix` destroys acceptance $\times$ efficiency and miscomputes purity (`src/unfolding.rs:890-908`):** Line `892` divides each column of `yields` by `sum_reco yields[(r, col)]`, forcing every column of `response` to sum to **`1.0`**. That yields $P(\text{reco } i \mid \text{gen } j, \text{reconstructed})$ rather than the physical detector response $R_{ij} = P(\text{reco } i \mid \text{gen } j)$ whose column sum equals the reconstruction efficiency $\varepsilon_j \in (0, 1]$. Likewise, line `902` divides each row by `sum_truth yields[(row, c)]`, omitting out-of-fiducial signal migrations and non-signal backgrounds from the purity denominator!
  3. **L-curve horizontal axis is flattened by the irreducible unregularized deviance (`src/unfolding.rs:679-680`):** Setting `l_curve_x = u.data_deviance.max(1e-30).ln()` includes the unregularized noise floor $D_{\text{unreg}} \sim N_{\text{reco}} - N_{\text{truth}}$ (typically $20\text{–}100$ on real data). Varying $\delta$ changes $D(\delta)$ by $\Delta D \sim 0.1\text{–}5$, so $\ln(50 + \Delta D)$ barely moves horizontally, degrading Menger curvature corner detection compared to $\Delta D(\delta) = \max(0, 2[\text{NLL}_{\text{data}}(\delta) - \text{NLL}_{\text{data}}(\infty)])$.
  4. **CLI default clips negative truth bins (`src/main.rs:1714`):** `UnfoldConfig::new` correctly defaults `allow_negative: true` (essential to avoid asymmetric truncation bias in low-count tail bins!), yet `unfold_cmd` in `src/main.rs:1714` sets `allow_negative: args.flag("--allow-negative")`, which defaults to **`false`** unless the user remembers to pass `--allow-negative`!
- **Recommended Superior Implementation:**
  1. Change `RegOrder::Zeroth` to penalize `sqrt(w_i) * (r_i - ref_i)` where `ref_i` defaults to `1.0` (configurable via `UnfoldConfig::reference_truth: Option<Vec<f64>>`), so SM truth incurs zero penalty.
  2. Extend `UnfoldConfig` and `migration_matrix` to accept optional `gen_truth_yields: Option<Vec<f64>>` (or `fiducial_xsec` + `luminosity`) so `MigrationMatrix` reports: true efficiency-folded response $R_{ij} = M_{ij} / N_{\text{gen}, j}$, per-bin efficiency $\varepsilon_j = \sum_i R_{ij}$, stability $S_j = M_{jj} / \sum_i M_{ij}$, fiducial purity $P_i = M_{ii} / \sum_j M_{ij}$, total-signal purity including out-of-fiducial (`OOF`) templates, and signal-over-total purity including backgrounds.
  3. Compute the L-curve x-coordinate from the **excess data deviance** $\Delta D(\delta) = (2(\text{NLL}_{\text{data}}(\delta) - \text{NLL}_{\text{data}}^{\text{unreg}})).\max(10^{-30})$ (while still reporting raw `data_deviance` in JSON for GoF diagnostics), and normalize non-uniform `bin_widths` by their geometric mean $\bar w$ so $\delta$ remains dimensionless and invariant to `GeV` vs `TeV` unit choices!
  4. Flip `unfold_cmd` CLI to allow negative truth POIs by default (with `--non-negative` opt-in), matching `UnfoldConfig::new`.
- **Verification Criteria:**
  - `bias_test` with `RegOrder::Zeroth` on SM Asimov (`injected = [1, 1, 1, 1]`) gives `max_abs_bias < 1e-7` and `chi2_bias < 1e-10`.
  - Test `scan_regularization` on a noisy toy dataset with $D_{\text{unreg}} \approx 40$: verify $\ln(\Delta D)$ produces a clean, sharp L-curve corner matching `min_mean_global_corr` within 1–2 grid points.
  - Test `migration_matrix` with known `gen_truth_yields` and an `out_of_fiducial` process: verify `efficiency[j] < 1.0`, `sum_i response[i, j] == efficiency[j]`, and `oof_fraction[i]` is accurately reported.

---

### REV-PHYS-10 — $HH$ & Off-Shell Interference: `sqrt(0)` Boundary Gradient Singularity, 6-Template VBF `qqHH`/HEFT, Single-Higgs $\kappa_\lambda$ Coupling & Automatic PSD Positivity Audits

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/physics_model/builtin.rs:619-636, 769-800, 1045-1262`, `src/formula.rs:354-357`
- **Combine's Concession:** Real CMS Run 2/3 di-Higgs combinations (`CMS-HIG-22-001` / *Nature* **607** (2022) 60, `CMS-HIG-23-012`) cannot use Combine's built-in `InterferenceModels` directly for standard datacards; CMS maintains a huge external Python package (`cms-hh/inference` `HHModel.py`, >2,500 lines of fragile RooFit factory strings!) just to combine 3-sample `ggHH` ($\kappa_\lambda, \kappa_t$) + 6-sample VBF `qqHH` ($C_V, C_{2V}, \kappa_\lambda$) + single-Higgs NLO EW $\kappa_\lambda$ backgrounds + $\kappa_\lambda$-modified Higgs branching ratios. Meanwhile, Combine's `HiggsWidth` off-shell S/B/SBI model hits infinite derivative $\frac{d}{dr}\sqrt{r} = \infty$ at $r = 0$.
- **Current `v0.5.0` State:**
  1. **`sqrt(0)` infinite derivative crash in `sbi` / `HiggsWidth` (`builtin.rs:1210-1228`, `formula.rs:354-357`):** `apply_interference_sbi` sets default bounds `r[1, 0, 20]` and builds `sqrt(r)`, `r - sqrt(r)`, `1 - sqrt(r)`. Whenever a fit or upper-limit scan touches `r = 0.0`, `formula.rs:356` evaluates `0.5 / 0.0 = +inf`, returning `NLL = +inf` at `model.rs:2089` and stalling gradient-based minimizers! Furthermore, `HiggsWidth` is hardcoded as a single-POI `r` model instead of the physical 2-POI `(mu_onshell, Gamma_H / Gamma_SM)` coupling on-shell ($\propto \mu$) and off-shell ($S \propto \mu \Gamma_H$, $I \propto \sqrt{\mu \Gamma_H}$).
  2. **Hardcoded 3-sample cap (`builtin.rs:630`):** `samples=` rejects anything other than 3 samples, blocking:
     - **VBF $qq \to HHqq$ (6-template Lagrange / linear-system basis)** spanning $(\kappa_V^2 \kappa_\lambda,\; \kappa_V^3,\; \kappa_{2V} \kappa_V)$ — 6 monomials $(C_V^4, C_{2V}^2, C_V^2\kappa_\lambda^2, C_V^2 C_{2V}, C_V^3\kappa_\lambda, C_V C_{2V}\kappa_\lambda)$ solved from 6 MC benchmark points `(CV, C2V, kl)`;
     - **HEFT $gg \to HH$ (5-parameter $(\kappa_\lambda, \kappa_t, c_2, c_g, c_{2g})$)** spanning 15 quadratic monomials from benchmark samples;
     - **Overdetermined $N > 3$ `ggHH` combinations** (CMS Run 2/3 cards routinely carry 4 samples `kl = 0, 1, 2.45, 5` with optimal minimum-variance / inverse-variance combination weights!).
  3. **Missing single-Higgs $\kappa_\lambda$ NLO EW scaling & decay BR coupling:** In real $HH \to b\bar b \gamma\gamma / b\bar b \tau\tau / b\bar b b\bar b$ fits, single-Higgs backgrounds (`ggH`, `ttH`, `VH`, `qqH`) and $H$ decay BRs (`hbb`, `hgg`, `htt`, `hww`, `hzz`) depend on $(\kappa_\lambda, \kappa_t, \kappa_V)$ via NLO electroweak corrections (Degrassi et al. `arXiv:1607.04251`, `arXiv:1709.08649`). Leaving single-Higgs yields at `1.0` biases $\kappa_\lambda$ constraints at large $|\kappa_\lambda|$.
  4. **Zero PSD / physical positivity checking on quadratic interference matrices (`builtin.rs:769-800, 958`):** `apply_interference_json` and `apply_interference_inline` accept arbitrary lower-triangular matrices $M_b$ without checking whether $M_b \succeq 0$ (all eigenvalues $\ge 0$). Statistical fluctuations in MC-fitted off-diagonal entries frequently produce tiny negative eigenvalues $\lambda_{\min}(M_b) < 0$, causing $\vec a^\top M_b \vec a < 0$ inside the fit box and throwing sudden `NLL = +inf` cliffs!
- **Recommended Superior Implementation:**
  1. **Eliminate the `sqrt(0)` singularity cleanly:** Parameterize 1-POI SBI internally via amplitude $\alpha = \sqrt{r} \ge 0$ (or `HiggsWidth` via `mu_onshell` + `gamma_ratio`, with analytic derivative regularization or exact amplitude reparameterization $\mu = \alpha^2$ for boundary fits/scans so all polynomials $\alpha^2, \alpha, 1-\alpha$ are $C^\infty$ smooth at $\alpha = 0$!), AND support full 2-POI `(mu, GammaH)` off-shell + on-shell `HiggsWidth` scaling.
  2. **Native First-Class `hhModel` (General Linear-System Basis Solver):** Replace the hardcoded 3-sample Lagrange formula with a general $M$-monomial basis solver using `nalgebra` SVD/LU inversion:
     - Built-in presets for `ggHH` (3-monomial $(\kappa_\lambda, \kappa_t)$ and 6/15-monomial HEFT $(\kappa_\lambda, \kappa_t, c_2, c_g, c_{2g})$), `qqHH` (6-monomial $(C_V, C_{2V}, \kappa_\lambda)$), and `vhHH`, automatically supporting overdetermined $N > M$ benchmark samples via variance-weighted generalized least squares!
     - Optional `--PO coupleSingleHiggs=1` and `--PO coupleHiggsBR=1` applying exact NLO EW $\kappa_\lambda$ production & BR corrections (LHCHWG / `arXiv:1709.08649`) to single-Higgs backgrounds and $HH$ decay channels (`bbgg`, `bbtt`, `bbbb`, `bbWW`, `bbZZ`).
  3. **Automatic PSD Positivity Audit & Optional Nearest-PSD Projection (`Higham`):** At load time in `apply_interference_json` / `apply_interference_inline`, compute `symmetric_eigen()` on every bin's $M_b$. Report any bin with $\lambda_{\min}(M_b) < -10^{-10}\lambda_{\max}$ (with exact eigenvector direction $\vec a_{\text{neg}}$ where yield goes negative!), and offer `--PO projectPSD=1` to project noisy MC interference matrices onto the nearest positive semi-definite cone in Frobenius norm before fitting.
- **Verification Criteria:**
  - Verify 6-template VBF `qqHH` at 6 arbitrary benchmark points `(CV, C2V, kl)` reproduces all 6 input templates identically and matches CMS `HHModel.py` weights to `< 1e-12` across $(C_V, C_{2V}, \kappa_\lambda) \in [-2, 2] \times [-5, 5] \times [-20, 20]$.
  - Verify `HiggsWidth` fits converge smoothly to `r = 0.0` (on downward-fluctuating Asimov/toy data) with zero `NaN`/`inf` gradients.
  - Feed a deliberately non-PSD $3\times 3$ interference JSON matrix -> audit identifies the offending bin and negative-yield direction; `projectPSD=1` guarantees strictly non-negative scaling everywhere in $\mathbb{R}^3$.

---

### REV-PHYS-11 — Publication-Grade LHC Unfolding: Physical/Normalized $d\sigma/dx$ (`pb/GeV`), TUnfold Mode, Out-of-Fiducial/Fakes, 2D Double-Differential Regularization & Toy Coverage

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/unfolding.rs:25-90, 415-478, 783-931`
- **Combine's Concession:** Combine has zero native unfolding support beyond generic `multiSignalModel` + manual `constr` strings; physicists must glue together Combine, `TUnfold`, custom post-processing scripts for bin-width/luminosity scaling, normalized differential cross-section Jacobian propagation, and manual toy coverage loops (`CMS-SMP-24-012`, `CMS-TOP-23-004`, `CMS-HIG-23-013`).
- **Current `v0.5.0` State:** `src/unfolding.rs` only unfolds dimensionless signal-strength modifiers $r_i$ in a 1D chain with SVD-style penalty on $r_i$, no TUnfold yield/density penalty, no physical cross-section or normalized-spectrum propagation, no explicit out-of-fiducial/fake handling, no 2D grid topology, and only deterministic Asimov `bias_test` (no frequentist toy coverage check).
- **Recommended Superior Implementation:**
  1. **Physical & Normalized Differential Cross-Section Outputs:** Extend `UnfoldConfig` with optional `truth_fiducial_xsec: Option<Vec<f64>>` (in `pb` or `fb`, or `luminosity` + `gen_yields`) and `xsec_unit: String` (e.g. `"pb/GeV"`). Automatically compute and export:
     - Absolute differential cross section $\frac{d\hat\sigma_i}{dx} = \hat r_i \frac{\sigma_{\text{MC}, i}}{w_i}$ with exact scaled covariance $C^{\text{abs}}_{ij} = \frac{\sigma_{\text{MC}, i}\sigma_{\text{MC}, j}}{w_i w_j} C^r_{ij}$.
     - Fiducial total cross section $\hat\sigma_{\text{fid}} = \sum_i \hat r_i \sigma_{\text{MC}, i}$ and **normalized differential cross section** $\hat f_i = \frac{1}{\hat\sigma_{\text{fid}}} \frac{d\hat\sigma_i}{dx}$ with exact analytic Jacobian $J_{ik} = \frac{\partial \hat f_i}{\partial r_k} = \frac{\sigma_{\text{MC}, i}}{w_i \hat\sigma_{\text{fid}}}\left(\delta_{ik} - \frac{\hat r_i \sigma_{\text{MC}, k}}{\hat\sigma_{\text{fid}}}\right)$ and full marginalized covariance $C^{\text{norm}} = J C^r J^\top$ (and even better: direct reparameterized profile fit with $(\sigma_{\text{fid}}, f_1, \dots, f_{K-1})$ so luminosity and overall normalization nuisances cancel **exact profile-likelihood**!).
  2. **Regularization Target Modes (`RegTarget`):** Support three physicist-standard penalty targets:
     - `StrengthRatio` (SVD-style on $r_i - 1$, default);
     - `CrossSectionDiff` (TUnfold-style on $(r_i - 1)\sigma_{\text{MC},i}/w_i$, matching Combine `regularisation.md` §2.4.2);
     - `AbsoluteDensity` (penalizing curvature of $r_i \sigma_{\text{MC},i}/w_i$ directly when MC has unphysical kinks).
     Also support optional boundary rows (`include_boundary: bool`) and **2D double-differential topology** `Grid2D { nx, ny, wx, wy, aniso_ratio }` applying 2D discrete gradient/Laplacian constraints without ever coupling row wrap-around bins `(nx-1, iy)` to `(0, iy+1)`!
  3. **Out-of-Fiducial (`OOF`), Non-Fiducial & Fake Signal Modes:** Allow declaring `oof_processes: Vec<String>` with configurable treatment: (a) constrained to SM with theory nuisance (`FixedToSM`), (b) scaled coherently by total fiducial strength $\bar r = \sum_i w_i^{\text{MC}} r_i / \sum_i w_i^{\text{MC}}$ (`CoherentScale`), or (c) floated independently as extra unconstrained nuisance (`Floating`). Include `oof_fraction` and `non_signal_fraction` per reco bin in `MigrationMatrix`.
  4. **Parallel Toy-Based Coverage & Regularization Bias Envelope (`coverage_test`):** Alongside Asimov `bias_test`, add a `rayon`-parallelized toy ensemble check testing 68%/95% frequentist coverage across alternative reweighted truth spectra (e.g., $\pm 20\%$ slope tilt, alternative MC generator, peak shift) — directly automating the mandatory CMS Statistics Committee unfolding validation (`regularisation.md:90`) in seconds!
- **Verification Criteria:**
  - Verify normalized differential cross-section Jacobian: on a model with a pure 10% luminosity `lnN` uncertainty, $\sigma(\hat f_i)$ cancels the luminosity uncertainty to `< 1e-10` while $\sigma(\hat\sigma_{\text{fid}}) / \hat\sigma_{\text{fid}} \ge 0.10$.
  - Verify `Grid2D { nx: 3, ny: 3 }` 2nd-order regularization produces zero cross-row wrap constraints between bin `(2, 0)` and `(0, 1)`.
  - Verify `coverage_test` on a 5-bin smeared response matrix measures exact $\approx 68.3\%$ unregularized coverage and quantifies coverage drop vs $\delta$ for a tilted truth spectrum.

---

### REV-PHYS-12 — Real-World ABCD & Transfer-Factor Machinery: Ratio Reparameterization, 6/9-Region VR Non-Closure, Smooth `TF(x)` Polynomials, Multi-CR DAGs & 4-Region Signal Contamination Audits

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/transfer.rs:247-627, 752-940`, `src/main.rs:2374-2430`
- **Combine's Concession:** Combine's `RooParametricHist` requires 100+ lines of fragile PyROOT macro code, crashes on `0/0` when a bin hits 0 (`RooParametricHist.cc` Bug B9), truncates Poisson upper tails at hardcoded `2 * obs`, crashes on scaled shape systematics (`ShapeTools.py:1041`), and has no high-level ABCD/transfer-factor validation or diagnostic tooling.
- **Current `v0.5.0` State:** `src/transfer.rs` cleanly replaces basic 4-region `RooParametricHist` ABCD and 1-process CR$\to$SR transfer factors with exact reverse-mode AD and zero `0/0` NaNs. However, real CMS/ATLAS Run 2 & Run 3 analyses routinely exceed its current single-process, raw-yield schema:
  1. **Extreme low-count CR curvature (`obs = 0–3` in `cr_denom`):** Parameterizing `N_SR = N_B * N_C / N_D` directly in raw counts `(N_B, N_C, N_D)` creates an extreme hyperbolic ridge when `N_D` approaches `min_yield = 1e-6` (typical in high-$E_T^{\text{miss}}$ SUSY/LLP/Exotica tails!). Reparameterizing in **ratio/product form** (`N_D = mu`, `N_B = mu * tau_B`, `N_C = mu * tau_C`, `N_SR = mu * tau_B * tau_C * kappa`, or in log-yield coordinates $\ln N$) eliminates the division singularity completely and dramatically improves Hessian conditioning and `HybridNew` / `AsymptoticLimits` stability!
  2. **No 6-region / 9-region Extended ABCD with simultaneous Validation Regions (`VR`):** Modern CMS/ATLAS LLP and SUSY searches (e.g., `CMS-EXO-23-016`, `ATLAS-SUSY-2019-08`) slice one ABCD axis into 3 bins (6-region `A,B,C,D,E,F` or 9-region $3\times 3$ matrix) so that validation regions simultaneously measure and constrain the non-closure factor $\kappa$ *inside* the likelihood rather than imposing an ad-hoc external $\kappa$ uncertainty.
  3. **No smooth parametric transfer-factor polynomials $T(x;\vec p)$ with F-test order selection:** Flagship CMS boosted $H \to b\bar b$ (`HIG-21-020`, `HIG-23-012`) and multijet/V+jets analyses model the pass/fail transfer factor across $(m_{\text{SD}}, p_T)$ bins as a **2D Bernstein or Chebyshev polynomial** $T(m_{\text{SD}}, p_T) = \sum_{i,j} p_{ij} B_{i,n}(m_{\text{SD}}) B_{j,m}(p_T)$ (strictly positive when $p_{ij} > 0$ for Bernstein basis!), selecting polynomial degree $(n, m)$ via a nested Fisher F-test (`combine-fit gof` / saturated $\Delta\chi^2$). Currently users must hand-expand every polynomial per bin as raw strings in `transfer_exprs`.
  4. **No multi-process / multi-CR DAG with correlated non-closure & multi-background subtraction:** Real CMS monojet (`EXO-20-004`) and $Z(\nu\nu)$ searches link `Z_vv` in SR simultaneously to 5 CRs (`Z_mm`, `Z_ee`, `W_mn`, `W_en`, `gamma+jets`) with shared QCD+EW theory nuisances across ratios, *while simultaneously* using separate CRs (`ttbar_CR`, `QCD_CR`) to constrain and subtract subleading backgrounds in both the SR and the primary CRs! Right now `abcd_cmd` (`src/main.rs:2374-2430`) accepts only one single spec file and only runs `fit()` (cannot run `limits`, `significance`, `impacts`, or blinded CR-only diagnostics!).
  5. **No 4-region signal-contamination audit (`src/transfer.rs`, `src/main.rs:2374`):** Although putting signal processes in B, C, and D in the datacard automatically profiles signal leakage in the joint fit, `apply_abcd` never inspects or reports whether signal is present in all 4 regions, never computes pre-fit / post-fit signal contamination fractions $(S_A/B_A, S_B/B_B, S_C/B_C, S_D/B_D)$, and never warns if signal leakage in CRs exceeds 10% (which causes signal-background anti-correlation and loss of sensitivity or bias if CR signal is missing!).
- **Recommended Superior Implementation:**
  1. Add `AbcdParameterization::Ratio` (`N_denom = mu`, `N_cr1 = mu * tau_1`, `N_cr2 = mu * tau_2`, `N_sr = mu * tau_1 * tau_2 * kappa`) as an option (and auto-recommend/default when any `cr_denom` bin has `n_obs < 5`), eliminating division-by-small-number canyons.
  2. Support `ExtendedAbcdSpec` (general $R \times C$ matrix of regions, e.g., $2\times 3$ and $3\times 3$ with shared row/column transfer ratios and optional parametric non-closure $\kappa$ constrained by VRs) and `BernsteinTransferSpec` (1D/2D positive Bernstein basis evaluated directly at physical `BinEdges` bin centers, with built-in nested F-test order-selection CLI!).
  3. Allow composing **multiple** `TransferRegionSpec` / `AbcdSpec` blocks in a single TOML/JSON pipeline (`[[transfer]]`, `[[abcd]]`) wired cleanly across ALL `combine-fit` commands (`fit`, `limits`, `significance`, `scan`, `impacts`, `postfit-shapes`, `hybrid-limits`) via a shared `--transfer-spec FILE` flag — not isolated in a fit-only `abcd` subcommand!
  4. Emit an automatic **4-region ABCD diagnostic report** in `TransferSummary` and `lint`: per-region signal contamination $S_R/B_R$, minor-background purity $(B_{\text{ABCD}} / B_{\text{tot}})_R$, warning if signal exists in SR but is absent from CRs (potential unmodeled leakage), and exact naive vs likelihood-profiled closure check.
- **Verification Criteria:**
  - Verify `AbcdParameterization::Ratio` produces identical MLE and exact profile likelihood curve $\Delta\text{NLL}(r)$ as `RawYields` on high-count data, AND converges cleanly with finite positive-definite Hessian when `n_obs(cr_denom) == 0`!
  - Test a 4-region ABCD card with 15% signal contamination in B and C + 20% `ttbar` background constrained by a 5th `ttbar_CR`: verify unbiased $\hat r = 1.000$ recovery on Asimov data and exact contamination metrics in JSON output.
  - Test 1D/2D Bernstein `TF(x)` on a 10-bin pass/fail card: verify positivity, exact AD gradients, and nested F-test p-values selecting true polynomial order.

---

### REV-PHYS-13 — Versioned Data-Driven Physics Model Library: External LHCHWG YR4/YR5 (13 & 13.6 TeV) `MH` Spline Packs, `L1`/`K2Width`/`HiggsJPC`, 2HDM Alignment Initialization & `SMEFTsim` Validity/Truncation Diagnostics

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/physics_model/builtin.rs:1296-1461, 1529-2070, 2638-3390`
- **Combine's Concession:** Combine embeds static text tables inside `$CMSSW_BASE/src/HiggsAnalysis/CombinedLimit/data/lhc-hxswg/` with 14 years of hardcoded Python wrappers (`SMHiggsBuilder.py`, `LHCHCGModels.py`, `AdditionalModels.py`, `STXStoSMEFTModel.py`), zero EFT validity/truncation checks, and no reproducible versioned theory-table manifest in fit outputs.
- **Current `v0.5.0` State:** `src/physics_model/builtin.rs` hardcodes ~120 floating-point numbers directly into Rust structs (`SmHiggsParams` at lines `1336-1445`, `builtin_eft_preset` at lines `2638-2822`), is missing several flagship LHC Run 2/3 models (`L1` coupling ratios, `K2Width` floating total width, `twoHypothesisHiggs` JPC, `brChargedHiggs`, `TrilinearCouplingModels`), initializes `twoHiggs` at `cosbma = 0.0` (where $\partial \mu / \partial \tan\beta \equiv 0$ identically — a singular alignment-limit ridge!), and provides zero EFT truncation/validity diagnostics.
- **Recommended Superior Implementation:**
  1. **Versioned Data-Driven Physics Table Packs (TOML/JSON, embedded defaults + `--theory-pack <path>` override):**
     - Ship verified embedded JSON/TOML packs for **`lhchwg-yr4`** (7, 8, 13, 14 TeV, full $m_H \in [120, 130]\text{ GeV}$ and $[80, 1000]\text{ GeV}$ cubic spline knots!) and **`lhchwg-yr5-run3`** (exact LHCHWG 13.6 TeV cross sections, BRs, loop interference coefficients, and partial-width theory uncertainties `BRU` from Combine `v11.1.0` PR #1255).
     - Add a native `Expr::Spline1D` (natural cubic spline node with exact analytic derivative `dS/dx`, matching `RooSpline1D` `CSPLINE`!) so `MH` becomes a genuinely differentiable, live POI whenever `--PO higgsMassRange=lo,hi` is active!
     - Stamp every fit/scan/snapshot JSON output with `theory_pack: { name, version, sha256 }` for full publication reproducibility!
  2. **Complete the LHC Run 2/3 Flagship Built-in Suite:**
     - `L1` / `lambda7` (`kappa_gZ`, `lambda_WZ`, `lambda_Zg`, `lambda_bZ`, `lambda_gamZ`, `lambda_tauZ`, `lambda_muZ`, `lambda_tg`) — the #1 model-independent Higgs coupling result in every ATLAS/CMS combination (eliminating total-width assumptions);
     - `K2Width` / `K2UndetWidth` (floating $\kappa_H^2$ with domain-safe algebraic $\kappa_b$ check) and `BRU=1` properly attaching constrained `param` nuisances (never Combine's silent unconstrained parameters!);
     - `HiggsJPC:twoHypothesisHiggs` (mixing $x \in [0, 1]$, `muFloating`/`muAsPOI`, `fqqFloating`, plus LEP-style $q = -2\ln[\mathcal{L}(H_1)/\mathcal{L}(H_0)]$ toy test) and `ChargedHiggs:brChargedHiggs`;
     - **2HDM alignment-limit hardening (`builtin.rs:3302`):** Warn when starting at the degenerate ridge `cosbma = 0` (`d/d(tanbeta) == 0`), auto-nudge multi-start seeds to `cosbma = ±0.05` during global optimization / `MultiDimFit`, and support optional `BR(h -> AA)` / charged-Higgs loop $\Delta\kappa_\gamma$ hooks + `hMSSM` 2D grid spline pack.
  3. **Beyond-Combine EFT Validity, Positivity & Truncation Uncertainty Diagnostics:**
     - Add a first-class `combine-fit eft-diagnostics` (and automatic summary block for `STXStoSMEFT` / `STXStoEFT`) that computes at any best-fit or 95% CL point $\hat{\vec c}$:
       1. **Linear-vs-Quadratic Ratio per bin:** $R_{\text{quad}, i}(\hat{\vec c}) = |\Delta_{\text{quad}, i}| / |\Delta_{\text{lin}, i}|$ and $|\Delta_{\text{lin}, i} + \Delta_{\text{quad}, i}|$, flagging bins where quadratic dimension-6 squared terms exceed linear interference ($R_{\text{quad}} > 0.5$ or $1.0$, signaling potential sensitivity to missing dimension-8 interference $\mathcal{O}(1/\Lambda^4)$!);
       2. **Automatic Linear vs. Lin+Quad Comparison & Dimension-8 Truncation Envelope:** One-command side-by-side 1D/2D profile intervals comparing `linear_only=1` (pure $\mathcal{O}(1/\Lambda^2)$), `linquad_only=1` rational, and `expand_equations=1` Taylor, plus optional LHCHWG EFT truncation uncertainty nuisances ($\delta_{\text{trunc}, i} \sim \Delta_{\text{quad}, i}$ or $(E_i/\Lambda)^4$);
       3. **Minimum Scaling Factor Audit:** Scan/verify $\min_i \mu_i(\vec c)$ across the 68%/95% CL contour to guarantee no bin crossed zero into unphysical negative yields!
- **Verification Criteria:**
  - Validate embedded `lhchwg-yr4` and `lhchwg-yr5-run3` spline packs against Combine `v11.1.0` `SMHiggsBuilder` at $m_H = 124.5, 125.0, 125.09, 125.38, 126.0\text{ GeV}$ across 7/8/13/13.6/14 TeV to `< 1e-6`.
  - Verify `L1` model reproduces exact width-independent coupling ratios on a multi-channel Higgs datacard with `BRinv` floating (demonstrating exact invariance to `BRinv`!).
  - Verify `twoHiggs` multi-start escapes the `cosbma = 0` flat ridge and recovers an injected non-alignment point `(cosbma = 0.15, tanbeta = 3.0)` reliably.

---

### REV-PHYS-14 — Composable Declarative Physics Models: Multiplicative `[[scale]]` Layers, `[[drop_nuisance]]` (`preProcessNuisances`), Parameterized `--PO` Templates & Ternary `:` Lexer Fix

- **Category:** `ARCHITECTURAL`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/physics_model/declarative.rs:46-95, 217-288`, `src/physics_model/mod.rs:91-107, 388-400, 447-460`, `src/main.rs:840-847`, `src/combine_cli.rs:1298-1300`
- **Combine's Concession:** Combine forces physicists to write imperative Python classes (`PhysicsModelBase`) with fragile RooFit factory strings (`expr::name("@0*@1", ...)`), silent `--PO` typos, and double-invoked `getYieldScale()` hooks whenever a model needs custom scaling, nuisance removal (`preProcessNuisances`), or conditional logic.
- **Current `v0.5.0` State:** `DeclarativeModel` (`src/physics_model/declarative.rs`) is an excellent zero-Python start, but four architectural limitations prevent it from replacing real custom CMS `PhysicsModel.py` scripts:
  1. **Silent drop of `--PO` options on declarative models (`src/physics_model/mod.rs:96-105`, `src/main.rs:840-847`, `src/combine_cli.rs:1298-1300`):** Passing `-P my_model.toml --PO linear_only=1` silently discards `spec.options` without even a warning!
  2. **Overwrite-only `[[scale]]` rules prevent factorized physics (`src/physics_model/declarative.rs:251-261`):** Because only the last matching `[[scale]]` rule applies (`matched = Some(...)`), physicists cannot factorize a model cleanly into independent **production** rules (`ggH* -> xs_ggH`), **decay** rules (`*_hgg -> br_hgg`), and **kinematic/STXS** modifiers (`*_PTH_GT200* -> k_eft`) — forcing an $O(N_{\text{prod}} \times N_{\text{decay}})$ Cartesian explosion of rules!
  3. **No `preProcessNuisances` equivalent (`drop_nuisances` / `replace_nuisances`):** Real CMS cross-section, STXS, and BSM models MUST drop SM signal theory uncertainties (`QCDscale_ggH`, `pdf_Higgs_gg`, `THU_ggH_*`) on signal processes when measuring absolute fiducial/STXS cross sections or replacing them with BSM theory uncertainties. `DeclarativeModel` cannot touch nuisances at all.
  4. **Ternary operator `:` lexer bug (`src/physics_model/mod.rs:392, 451`, `src/model.rs:2112`):** Identifier scanning accepts single `:` (`bytes[i] == b':'`) intended only for `TMath::Sqrt`. Any compact ternary formula without spaces around `:` — e.g., `x > 0 ? a:b` — scans `"a:b"` as a single unknown parameter name and fails!
- **Recommended Superior Implementation:**
  1. Add `combine = "replace" | "multiply"` (default `"replace"` for backward compatibility) on `[[scale]]`, allowing clean multiplicative composition: `yield_scale = prod_scale * decay_scale * eft_scale` compiled automatically into one deduplicated reverse-mode `YieldExpr`!
  2. Add typed `[[option]]` declarations (`name`, `type = "bool" | "float" | "string"`, `default`) to `DeclarativeModel`, wiring `--PO key=val` directly into parameter overrides, conditional `when = "option_expr"` guards on `[[scale]]`/`[[constraint]]`, and strict erroring on unknown `--PO` flags (never silently dropping them!).
  3. Add `[[drop_nuisance]]` (`name`, `channel`, `process`) and `[[param_prior]]` (supporting asymmetric Gaussian and correlated multivariate Gaussian covariance blocks `[[cov_constraint]]` for electroweak precision / external prior combinations!), giving full declarative parity with Combine's `preProcessNuisances()`.
  4. Add `[[table]]` (1D/2D inline or external CSV/JSON lookup + cubic spline interpolation) so BSM/MSSM/2HDM+$a$ models that rely on `RooSpline1D`/`RooSplineND` in Combine become 20-line validated TOML files with exact AD gradients!
  5. Fix `expand_helpers`, `rewrite_params_to_positional`, and `rewrite_named_formula` to accept `::` (double colon only!) inside identifiers, never single `:`.
- **Verification Criteria:**
  - Declarative TOML model implementing `cVcF` via 6 production + 6 decay multiplicative `[[scale]]` rules (12 rules instead of 36) matches built-in `cVcF` NLL and gradients to `< 1e-12`.
  - Verify `-P model.toml --PO unknown_opt=1` returns a clear error and `-P model.toml --PO linear_only=true` toggles conditional scaling rules.
  - Verify `compile_named_expr("x > 0 ? a:b", ...)` parses and differentiates cleanly.

---

### REV-PHYS-15 — Shape Ecosystem Expansion & Phased Wave 3 `RooWorkspace` Bridge: `TH3*` 3D MELA Templates, Immediate `RooDataHist` Ingestion & Clean IR Compilation

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/shapes.rs:23-31, 107-142, 304-308`, `src/validate/official.rs:412-490`, `src/datacard.rs:693, 1001`, `src/postfit_shapes.rs:977-1039`
- **Combine's Concession:** Combine splits 1D (`FastVerticalInterpHistPdf2`), 2D (`FastVerticalInterpHistPdf2D2`, with broken non-square `codegen`), 3D (`RooHistPdf`/`RooDataHist` in `RooWorkspace`), and analytic PDFs across 6 incompatible C++ classes with different `CropUnderflows` rules, different bin-density conventions, and opaque binary `RooWorkspace` dependencies.
- **Current `v0.5.0` State:**
  1. **`TH3*` explicitly rejected (`src/shapes.rs:136-140`):** `hep_root` *already* decodes `AnyHistogram::Three`, yet `shapes.rs` returns an error for all 3D histograms (`TH3F`/`TH3D`), blocking CMS $H \to ZZ^* \to 4\ell$ 3D MELA (`(m_{4\ell}, D_{\text{bkg}}, D_{0^-})`), $H \to WW$, and $t\bar t H$ 3D template analyses.
  2. **`RooDataHist` inside `RooWorkspace` rejected despite existing `hep-root` reader (`src/shapes.rs:305-307` vs `src/validate/official.rs:412-490`):** A large fraction of CMS binned Run 2/3 datacards (`CombineHarvester` exports, `CMS-HIG-19-005`, `CMS-TOP`, `CMS-SMP`, and HEPData public statistical models) store plain binned histograms as `RooDataHist` objects inside a `.root` `RooWorkspace` (`shapes * * ws.root w:$CHANNEL_$PROCESS`) alongside optional `<pdf>_norm` or `extArg`/`rateParam` scalars from the workspace. `src/validate/official.rs` *already* reads `RooWorkspace` node graphs and `RooDataHist` sums via `hep-root`, yet `shapes.rs` rejects every `:` path outright!
  3. **Deeply nested `TDirectoryFile` edge cases & multi-cycle keys:** `shapes.rs:215, 310` delegates to `directory_keys_at(dir)`, which works cleanly for standard directories, but lacks explicit regression coverage for deeply nested `a/b/c/hist` paths, leading slashes `/a/b`, and mixed `TDirectoryFile` + `RooWorkspace` cards.
- **Recommended Superior Implementation:**
  1. **Immediate `TH3*` Support (`BinEdges::ThreeD { x, y, z }`):** Extend `BinEdges` and `extract_histogram` (`src/shapes.rs:23-31, 136-140`) to flatten `AnyHistogram::Three` deterministically (`(ix * ny + iy) * nz + iz`), propagating exact 3D edges into `postfit_shapes.rs` (`TH3D` write or slice export).
  2. **Phased Wave 3 `RooWorkspace` Migration Bridge (Binned-First, Zero-ROOT):**
     - **Phase 3A (High-ROI Immediate Win — Binned `RooDataHist` + Workspace Scalars):** Extend `shapes::Reader::get` when `key` has `ws_name:obj_name` to open the `RooWorkspace` via `hep-root`:
       - If `obj_name` is a `RooDataHist` (or `RooHistPdf` wrapping a `RooDataHist`), extract bin contents, `sumw2` variances, and observable bin edges directly into `ReadHist`!
       - If a `rateParam` or `extArg` references `file.root:ws` (`datacard.rs:693, 1001`), read `RooRealVar` (`val, min, max, isConstant`) and `RooFormulaVar` directly via `hep-root` into `combine-fit`'s native `Model` / `Expr` IR!
       This single step unlocks a huge swath of real CMS binned workspaces and HEPData public models *without* waiting for full unbinned analytic PDFs.
     - **Phase 3B (Analytic Parametric PDFs & `RooMultiPdf`):** Compile workspace analytic PDFs (`RooGaussian`, `RooExponential`, `RooChebychev`, `RooBernsteinFast`, `RooDoubleCBFast`, `RooVoigtian`, `RooGenericPdf`, `RooParametricHist`, `RooMultiPdf`) into a typed, flat Rust **Parametric IR** (sharing the same reverse-mode AD engine and exact analytic bin integrals $\int_{a_j}^{b_j} p(x;\vec\theta)dx$), emitting an explicit **unsupported-class compatibility matrix report** if a workspace contains exotic custom C++ classes (`HZZ4L_RooSpinZeroPdf`, etc.) with actionable guidance.
- **Verification Criteria:**
  - Read + fit a 3D `TH3D` (`2 x 3 x 4` bins) datacard with `shape` systematics and `autoMCStats`, verifying exact bin flattening and `PostFitShapes` round-trip.
  - Read + fit a binned CMS datacard whose `shapes` lines point to `ws.root w:$CHANNEL_$PROCESS` (`RooDataHist` + `RooRealVar` `extArg`/`rateParam`), reproducing Combine `FitDiagnostics` and `AsymptoticLimits` to `< 1e-6` with zero ROOT installation.

---

### REV-PHYS-16 — Beyond-Combine HEP Interoperability Hub: Native HS3 `v0.2` Import/Export, `pyhf` JSON+Patchsets & `SLv1`/`SLv2`/`effective_sigma` HEPData/Spey Export

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `XL`
- **Horizon:** `Wave-4`
- **Where:** `src/model.rs`, `src/diagnostics.rs`, `src/postfit_shapes.rs`, `src/snapshot.rs` (new ecosystem modules `src/interop/{hs3,pyhf,simplified}.rs`)
- **Combine's Concession:** As verified in `research/combine/05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md` (D1.08) and `research/combine/literature/03_methodology_hs3_and_landscape.md`, **Combine `v11.1.0` and `main` STILL lack production HS3 `v0.2` export/import** (`CMSHistFunc`, `AsymPow`, `CMSHistErrorPropagator`, `RooMultiPdf` lack normative RooFit HS3 schemas); Combine cannot read ATLAS `pyhf` JSON workspaces; and Combine's `test/simplifiedLikelihoods/` Python scripts (`makeLHInputs.py`, `convertSLRootToPython.py`) are completely broken in Python 3 (Python 2 `.iteritems()`, closed-file-in-loop crash, zero-filled `aggregateM1/M2/M3`, unstable one-pass `M3` formula)!
- **Current `v0.5.0` State:** `combine-fit v0.5.0` operates exclusively on CMS Combine ASCII datacards + ROOT `TH1`/`TH2` files and exports custom `combine_fit_snapshot_v1` JSON + ROOT outputs (`higgsCombine*.root`, `fitDiagnostics*.root`, `postfit_shapes.root`). It does not yet read/write HS3 `v0.2`, read `pyhf` JSON + patchsets, or export Simplified Likelihood (`SLv1`/`SLv2`/`effective_sigma`) HEPData / `Spey` payloads.
- **Recommended Superior Implementation:**
  Turn `combine-fit` into the **zero-dependency, universal LHC statistical interoperability hub** — beating Combine on every major 2025–2026 preservation and reinterpretation standard:
  1. **Native HS3 `v0.2` (`arXiv:2606.01760`) Exporter & Importer (`combine-fit export-hs3` / direct `.hs3.json` input):**
     - **Export:** Serialize any `combine-fit` `Model` + `Snapshot` (datacard + `TH1`/`TH2`/`TH3` + `PhysicsModel` yield expressions + `TransferRegionSpec`/`AbcdSpec` + `constr` penalties) directly to schema-valid **HS3 `v0.2` JSON** (`metadata`, `distributions` with `histfactory_dist` + explicit `CMS` interpolation tags, `functions` for `YieldExpr`/`rateParam`, `data`, `likelihoods`, `domains`, `parameter_points`, `analyses`). Because `combine-fit`'s internal model is already a clean flat DAG rather than a tangled RooFit C++ pointer graph, exporting lossless HS3 JSON is vastly simpler and cleaner than in Combine!
     - **Import:** Read HS3 `v0.2` `histfactory_dist` + `poisson_dist` + `gaussian_dist` + `generic_function` models directly into `Model` — immediately supporting all **14+ ATLAS HS3 HEPData publications** and cross-experiment **ATLAS (HS3) + CMS (datacard) joint combinations** in a single command!
  2. **Native `pyhf` JSON + Patchset Ingestion (`combine-fit fit workspace.json --patch signal.json`):**
     - Map `pyhf`'s 6 modifiers (`normfactor`, `normsys`, `histosys`, `staterror`, `shapesys`, `shapefactor`) directly onto `Model` (supporting exact HistFactory interp codes 0–4 alongside Combine's `logKappaForX` / `QuadLinear`!).
     - Unlocks all **41+ ATLAS `pyhf` HEPData models** and SModelS/MadAnalysis 5 reinterpretation workflows at Rust native speed ($10\text{–}100\times$ faster than Python `pyhf` + `iminuit`, with zero JAX JIT startup tax!).
  3. **Production Simplified Likelihood (`SLv1`, `SLv2`, `effective_sigma`) & HEPData / `Spey` Exporter (`combine-fit export-sl`):**
     - Replace Combine's broken `test/simplifiedLikelihoods/` scripts with a single deterministic, numerically stable Rust command supporting both **Type A** (CRs in card + `--mask SR` conditional post-fit covariance) and **Type B** (SR-only pre-fit covariance at `r = 0`).
     - Compute `overall_total_M1`, `overall_total_covar` (`M2`), and **two-pass centered** third moments `overall_total_M3` (eliminating Combine's catastrophic-cancellation one-pass $m_3 - 3 m_1 m_2 + 2 m_1^3$ bug!) via parallel `rayon` toy draws (default `10,000` draws, taking milliseconds in Rust!) **plus** exact closed-form `SLv2` inversion $(a_I, b_I, c_I, \rho_{IJ})$ with automatic skewness domain check $|\gamma_I| \le 2\sqrt{2}$ (`arXiv:1809.05548`), `effective_sigma` $(\sigma_I^+, \sigma_I^-)$ fallback, and built-in **pull/limit closure validation** comparing full likelihood vs `SLv1` vs `SLv2` vs `effective_sigma`!
     - Emit ready-to-upload **HEPData YAML** and **`Spey`-compatible JSON** (`CMS-NOTE-2017-001` / `SLv2` / `default_pdf.effective_sigma`) alongside optional `fitDiagnostics`-compatible ROOT histograms.
- **Verification Criteria:**
  - Round-trip test: CMS Combine shape datacard + `autoMCStats` + `multiSignalModel` $\to$ `export-hs3` $\to$ `combine-fit fit model.hs3.json` reproduces MLE, covariance, and 95% CL limit to `< 1e-10` AND validates against the official HS3 `v0.2` JSON Schema (and `pyhs3` / ROOT `RooJSONFactoryWSTool`).
  - Cross-check `pyhf` JSON ingestion against official `pyhf` on 3 public ATLAS HEPData SUSY/Higgs workspaces: agreement on $\hat\mu$, $\sigma_\mu$, and asymptotic $CL_s$ to `< 1e-5`.
  - Validate `export-sl` `SLv2` moments against exact analytical skewness of a known log-normal + `gmN` toy model to `< 1%` MC precision, and verify `Spey` loads the exported JSON cleanly and reproduces the `combine-fit` `SLv2` limit to `< 1e-6`.

---

## Prioritized Remediation Roadmap

1. **Immediate `Pre-Wave-3` Physics & Correctness Patch (`v0.5.1`, ~1–2 weeks):**
   Fix all five `P0` bugs (`REV-PHYS-01` through `REV-PHYS-05`) and the four `P1` hardening bugs (`REV-PHYS-06` through `REV-PHYS-09`). Every single one of these affects real Run 2/3 CMS datacards silently or via hard crashes (`hh_int` zeroing, `stage1_2_smeft` missing decays/width, `gmN` `rate=-1` & `N=0`, `[nofloat]`/`lnU` stat-syst corruption, `xs_VH`/`MH`/`BRinv+BRundet`, `$CHANNEL` in shape file paths, `nuisance edit split` shape map, `transfer.rs` multi-bin normalization & `CellStat`, and `unfolding.rs` 0th-order ridge).
2. **`Wave-3` Physics-First & Workspace Bridge (`v0.6.0`):**
   Deliver `REV-PHYS-10` (generalized $HH$/VBF-HH/HEFT + `HiggsWidth` + PSD audit), `REV-PHYS-11` (publication-grade physical/normalized & 2D unfolding), `REV-PHYS-12` (ratio/extended ABCD, Bernstein `TF(x)`, multi-CR DAGs & 4-region contamination audits), `REV-PHYS-13` (external YR4/YR5 13.6 TeV `MH` spline packs, `L1`/`K2Width`/`HiggsJPC`, `SMEFTsim` + EFT truncation diagnostics), `REV-PHYS-14` (composable `DeclarativeModel`), and `REV-PHYS-15` (`TH3*` + phased `RooDataHist`/workspace scalar ingestion ahead of analytic PDFs).
3. **`Wave-4` HEP Ecosystem Leadership (`v0.7.0` / `v1.0`):**
   Deliver `REV-PHYS-16` (native HS3 `v0.2`, `pyhf` JSON+patchsets, and `SLv1`/`SLv2`/`effective_sigma` HEPData/`Spey` export) — positioning `combine-fit` not merely as a faster Combine clone, but as the first zero-ROOT unified statistical engine capable of running CMS datacards, ATLAS `pyhf`/HS3 models, and cross-experiment LHC combinations seamlessly.
