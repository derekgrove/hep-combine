# p0diag — REV-STAT-02 and the `jacobian` part of REV-ARCH-01

Tree: `<scratch>/snap` (main@8c8e2ba, v0.6.0). CLI: `<scratch>/bin/combine-fit-noplots`. All runs used `RAYON_NUM_THREADS=2`.
Inputs: `p0diag_inputs/{a,b,c}/`. Harnesses: `ext_p0diag_jac.rs`, `ext_p0diag_*.py`. Raw outputs: `outputs/p0diag_{a,b,c}.txt`.

### (a) Linear post-fit yield uncertainty drops the theta–Barlow-Beeston cross-covariance

**Verdict:** CONFIRMED
**Level:** RUN
**Evidence:**
- Code (READ): the `toys == 0` branch builds `j = jacobian(model, params)` from `model.cell_yields` alone (no BB shift) and adds an independent MC term `(share*t*s_x)^2` (`src/diagnostics.rs:955-963`, bin sums `:966-990`, norms `:992-1050`). `s_x` (`:638-650`) is the conditional width `1/sqrt(1+nT²/mu²)`, and the slope `d x̂_b / d theta` is never applied. The toy branch does apply it (`slopes`, `:771-788`, used at `:837-840`), so the two branches disagree on the same fit.
- Card `p0diag_inputs/a/bb.txt`: one bin, n = 100, bkg = 100 ± 10 (T = 10, autoMCStats 0), `lnN` κ = e^0.1 on bkg, sig = 1 (r = 0 in fit_b). Command: `combine-fit-noplots diagnostics bb.txt --out out_bb --no-plots`.
  - Tool, fit_b total: **10.8012** (CSV and JSON; `postfit-shapes` writes the same 10.8012 to `ch_fit_b/TotalProcs`).
  - Reference 1, written independently (`ext_p0diag_a_reference.py`): the full 2×2 covariance including the BB parameter x gives sqrt(J C Jᵀ) = **8.1650**. Sampling from that covariance with the nonlinear lnN gives 8.188.
  - Reference 2, the same model with the MC-stat effect written as an explicit `shape` nuisance (bkg_mcUp/Down = 110/90, `p0diag_inputs/a/expl.txt`) and run through the tool's own linear propagation: **8.1695**.
  - Relative error of the reported σ: **+32.3%** (variance +75%). The review's numbers are reproduced exactly.
  - fit_s (r floating): tool **15.8114**, against exact linear **10.000** (the explicit-nuisance card gives 10.0000): **+58.1%**.
  - The tool's own toy path (`--toys 4000`) gives 8.158 for fit_b, which agrees with the reference. Its fit_s value of 12.77 is skewed because r̂ = 0 sits on r's lower bound and draws are clamped; I did not investigate this further.
- Size of the effect versus MC-stat size, same card with n = 100 and a 10% lnN: T = 1 → +1.0%, 2 → +3.7%, 3 → +7.6%, 5 → +16.6%, 10 → +32.3%. The tool run at T = 3 printed 7.77239, matching the formula's 7.7724.

**Practical severity:** The error affects every default (`toys = 0`) post-fit yield uncertainty in FitDiagnostics-style output, postfit-shapes, norms and total covariance for cards with autoMCStats. The error is roughly proportional to (T_b²/n_b) relative to the systematic term. It is negligible where MC statistics are good (T/√n ≲ 0.1) and tens of percent in low-MC-stat bins. In every case I tested, the error made the band too large (conservative) rather than too small. Plotted post-fit bands and downstream z-scores and chi² are affected, but the fit itself, limits and significances are not.
**Smallest fix:** In the linear branch, add each BB bin's implicit response to the Jacobian row: `J_eff,c = J_c + share_c·(T_b·∂x̂_b/∂θ + x̂_b·∂T_b/∂θ)`. The `slopes` already computed by finite differences for the toy branch (`:771-788`) can be reused, keeping `s_x` as the remaining independent term.

### (b) `diagnostics::jacobian` analytic branch is wrong for more than one POI

**Verdict:** CONFIRMED (reachable and wrong)
**Level:** RUN
**Evidence:**
- Code (READ): `src/diagnostics.rs:41` falls back to central differences only if `templates`, `formulas` or `cell_stats` is non-empty. Built-in physics models write `cell_yield_scale` and `yield_exprs` instead (`src/physics_model/declarative.rs:260`, `src/transfer.rs:783,821,896,920`, `src/unfolding.rs:388`), so any **counting card** (no templates) with such a model takes the analytic branch. `:85-93` then sets `j[(i, last)] = base[i]` for every signal cell, where `last = params.len()-1`, and gives no derivative for any other POI.
- Harness `ext_p0diag_jac.rs` on `p0diag_inputs/b/count2poi.txt` (two bins, sigA, sigB, bkg, two lnN), checked against central differences of `model.cell_yields`:
  - Default model: analytic branch, max |Δ| = 6.8e-10 (correct).
  - `multiSignalModel map=.*/sigA:rA[1,0,10] map=.*/sigB:rB[1,0,10]`: analytic branch taken, names `[lumi,bnorm,r,rA,rB]`. The sigA cells get ∂/∂rA = **0** (true 5.07, 2.03) and ∂/∂rB = **6.60, 2.64** (true 0). The sigB rows are correct only because rB happens to be last.
- End to end: `combine-fit-noplots diagnostics count2poi.txt --model multiSignalModel --po 'map=.*/sigA:rA[1,0,10]' --po 'map=.*/sigB:rB[1,0,10]' --out out_t0 --no-plots`. The table compares the tool's fit_s linear errors with an independent propagation (`ext_p0diag_b_reference.py`) that uses the tool's own covariance and a hand-written Jacobian:

  | cell | tool | correct | error |
  |---|---|---|---|
  | A sigA | 7.127 | 8.405 | −15% |
  | B sigA | 2.851 | 3.362 | −15% |
  | A total | **11.155** | **5.477** (= √30, saturated) | **+104%** |
  | B total | **9.780** | **5.000** | **+96%** |

  The tool's toy path (`--toys 4000`) gives totals of 5.13 and 4.95, so the linear and toy outputs of the same command disagree by about 2×.
- I did not test cVcF, ABCD, transfer or unfold models. They write the same fields (READ), so they should take the same branch, but that is unverified.

**Practical severity:** Any counting-card multi-POI or physics-model fit gets wrong post-fit per-process and total uncertainties in the default diagnostics output. The error can go in either direction, here −15% on signal processes and +100% on totals, and nothing warns the user. Shape cards are unaffected because templates force the finite-difference branch. So is the single-`r` default model.
**Smallest fix:** At `:41`, also fall back to central differences when `!model.yield_exprs.is_empty()`, when `model.pois != [params.len()-1]`, or when any `cell_yield_scale` differs from the default. Simpler still, always use the finite-difference branch, which already exists.

### (c) Observed counts of masked channels leak into outputs

**Verdict:** PARTLY. Diagnostics: CONFIRMED. The cited `src/postfit_shapes.rs:552-556` is mis-attributed.
**Level:** RUN
**Evidence:**
- Code (READ): `s_x[b]` uses `model.n_obs[b]` without checking `model.channel_mask[b]` (`src/diagnostics.rs:646`).
- Two-channel shape card (`p0diag_inputs/c/card.txt`, CR + SR, autoMCStats). The two runs are identical except for the SR observation, (61, 37) in one and (347, 263) in the other. Command: `combine-fit-noplots diagnostics card.txt --out out --mask mask_SR=1 --save-norms --no-plots`.
  - A leaf-by-leaf JSON diff (`ext_p0diag_c_jsondiff.py`) shows that post-fit central values and all fit parameters are identical, as they should be for a masked SR. However, these **SR uncertainties change**:
    - fit_b SR bkg: 6.158 → 4.678 and 4.236 → 2.937
    - fit_s SR bkg: 8.446 → 7.436
    - `norm_fit_b/SR/bkg`: 8.64 → 7.02
    - `norm_fit_s/SR/bkg`: 12.65 → 11.61
  - The correct masked-bin value, with s_x = 1 because no data constrains that BB parameter, is 8.038 (b1) and 5.533 (b2). The tool therefore **underestimates by 23% to 47%**, and by more the larger the hidden count is.
  - The Combine-compatible front end leaks the same way: `combine -M FitDiagnostics ../card.txt --setParameters mask_SR=1 --saveShapes --saveWithUncertainties` writes `shapes_fit_b/SR/total_background` errors of 6.171 → 4.695.
  - The same diagnostics run also **prints the masked SR's observed counts, z-scores (+21.97σ) and a saturated χ² including masked bins (1426.4 over 4 bins)** to stdout and `zscores.txt`. This is direct unblinding of the masked region on the terminal. The CSV, JSON and front-end `shapes_*/SR/data` also contain the SR data. I did not verify whether Combine's own `--saveShapes` also writes data graphs for masked channels.
- `src/postfit_shapes.rs:552-556` is not a masking leak. It rejects BB parameter names: `postfit-shapes bb.txt --freeze prop_binch_bin0` fails with "unknown frozen parameter 'prop_binch_bin0'" (RUN). `postfit-shapes` has no `--mask` option at all (it prints the usage message), so no masked-channel leak through postfit-shapes was testable.

**Practical severity:** Blinded analyses that mask the SR with real data in the card are affected. Post-fit SR background bands come out too narrow, and they are a function of the unblinded data, so the analyst can in principle infer the hidden counts from them. The terminal and z-score output unblinds the region outright. This is moderate to serious for a blinding workflow.
**Smallest fix:** In `s_x` (`:641`), return `1.0` when `model.channel_mask[b]`, and treat the slope of masked bins as 0. Skip masked bins in the z-score and χ² summary, or replace their data with "blinded". In `condition_covariance_and_point`, accept `prop_bin*` names.

Not done:
- REV-STAT-02 item 3's frozen-BB (`bb_frozen`) part and item 4 (`prior_covariance` ignoring `is_constraint_ignored`, prefit summary excluding only the first POI) were not tested.
- No other physics models (cVcF, ABCD, transfer, unfold) were run through `jacobian`.
- The fit_s toy-branch value with r̂ on its bound (12.77 against 10.0 linear-exact) was not investigated.
- Combine itself was not consulted on whether masked-channel data appear in its shapes output.
