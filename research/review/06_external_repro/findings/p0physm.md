# p0physm — external check of REV-PHYS-02 and REV-PHYS-05

Source checked: `<scratch>/snap` (main@8c8e2ba, v0.6.0). `diff -r snap/src/physics_model snap-v050/src/physics_model` shows no
differences, so the v0.5.0 line numbers in the internal review still apply.
Combine reference: single files downloaded from `cms-analysis/HiggsAnalysis-CombinedLimit@main` (never executed):
`python/PhysicsModel.py`, `LHCHCGModels.py`, `SMHiggsBuilder.py`, `HiggsCouplings.py`, `STXStoEFTModel.py`,
`STXStoSMEFTModel.py`, `HiggsBenchmarkModels/*.py`, `data/lhc-hxswg/sm/br/BR4.txt`, `data/lhc-hxswg/sm/xs/13TeV/13TeV-{WH,ZH,ggZH,vbfH}.txt`.

Harness: `ext_p0physm_yields.rs`. It loads a card with `combine_fit::load`, applies a model with
`physics_model::apply_physics_model(PhysicsModelSpec::new(model, POs))`, and prints `Model::cell_yields`, the NLL, and
dNLL/dPOI (analytic and central difference) at the chosen points. Built with
`cargo build --release --no-default-features --offline --example ext_p0physm_yields`.
Every signal process in the cards has rate 10 (bkg 20), so a yield divided by 10 is the model's scale factor.
Cards are in `p0physm_inputs/` and raw outputs in `outputs/p0physm_*.txt`.

Scope note: REV-PHYS-05 has six items. The caller's list (c)-(f) covers items 1, 2, 4 and 6. I did not test item 3
(13.6 TeV interpolation) or item 5 (positive-only kappa bounds and `hgluglu` without kappa_c).
REV-PHYS-02 item 3 (preset inconsistencies and negative yields) was not in scope; I recorded one incidental run of it below.

---

### PHYS-02(a): STXS per-bin rules drop the decay and total-width scaling

**Verdict:** CONFIRMED
**Level:** RUN
**Evidence:**
- Rust, `src/physics_model/builtin.rs:3144-3149`: when a `bins` regex matches `ch/proc`, `matched_formula` is set to the
  production polynomial alone. The factorised `S_P*S_D/S_tot` (or Taylor-expanded) branch at `:3152-3176` runs only
  `if matched_formula.is_none()`, so a matched STXS bin never gets decay or width scaling. The `stage1_2_smeft` preset
  (`:2771-2807`) defines bins such as `.*/ggH_0J.*` and `.*/ggH_PTH_GT200.*`. A user JSON/TOML with `bins` takes the
  same code path.
- Combine, `STXStoSMEFTModel.py` `getHiggsSignalYieldScale` (approx. l.571-680): every (STXS bin, decay) pair is
  `prod::scaling_XS_<bin>_BR_<decay>(scaling_XS_<bin>, scaling_BR_<decay>)`, where
  `scaling_BR = partial/tot` (`makeBRScalingFunction`, l.326-328). With `expand_equations`,
  `makeScalingFunction_expand(production, decay)` (l.331-505) includes the decay and `tot` terms. Combine has no path
  where an STXS bin skips BR/width scaling.
- Run (`outputs/p0physm_eft.txt`): `ext_p0physm_yields eft.txt STXStoSMEFTModel "verbose;preset=stage1_2_smeft" - cHW=1 cHB=1 cHG=1`

  | point | ggH_0J_hgg (bin rule) | ggH_hgg (factorised) | Combine-style S_P·S_D/S_tot for ggH_0J_hgg |
  |---|---|---|---|
  | cHW=1 | **10.000** | 8.1288 | 8.1288 (S_P=1, S_D=1-0.21+0.0115, S_tot=1-0.014) |
  | cHB=1 | **10.000** | 4.2084 | 4.2084 (S_D=1-0.705+0.125, S_tot=0.998) |
  | cHG=1 | 12.056 (= 10·(1+0.196+0.0096)) | 11.8558 | 12.056/1.016886 = 11.856 |

  The bin-matched process has no sensitivity to cHW or cHB, whose effect on H→γγ is through the decay.
  With the default `stage0_smeft` preset (no bins), the same process gets 8.1288 and 4.2084.
**Practical severity:** High for anyone who uses `stage1_2_smeft` or a parameterisation file with `bins` together with
`decay` and `total_width`. EFT constraints from H→γγ (cHW, cHB) and from the width (cdH, through H→bb) are silently lost
for every bin-matched cell. The fit still converges, so nothing warns the user.
**Smallest fix:** in `apply_stxs_eft`, treat a matched bin polynomial as the production term only. Then apply the same
`(S_bin)·(S_D)/(S_tot)` composition, or the Taylor expansion, as the fallback branch whenever `parse_higgs_prod_dec`
yields a decay.
**Side note (out of scope, RUN):** `preset=stage1_2_smeft;linear_only=1` at cHG=-4.1 gives a ggH_PTH_GT200_hgg yield of
**-0.045**, but the NLL stays finite (-134.93) because the bin total is still positive. The review's "NLL=+inf wall"
does not happen here. What happens is a silently negative process yield. The preset coefficients (`:2638-2767`) are
Rust-authored numbers. Combine ships no built-in preset and reads `data/eft/STXStoSMEFT/<param>/{pois.yaml,prod.json,decay.json}`.
I did not check the numbers against those files.

### PHYS-02(b): `STXStoEFTModel` (HEL) silently runs the Warsaw-basis SMEFT preset

**Verdict:** CONFIRMED
**Level:** RUN
**Evidence:**
- Rust, `builtin.rs:55-67`: `stxstoeftmodel`, `stage0toeft`, `allstagestoeft` and similar names set `is_hel=true`.
  At `:3006-3010` that only changes the preset name to `"hel_stage0"`, and `:2770` matches `"stage0_smeft" | "stage0" | "hel_stage0" => {}`,
  so the preset is identical to stage0_smeft (POIs `cHG,cHW,cHB,cHbox,cuH,cdH`, `:2639-2646`). `is_hel` is used nowhere else.
- Combine, `STXStoEFTModel.py`: a separate HEL model (`StageXToEFTModel`, `AllStagesToEFTModel`, l.403-777). Its POIs come from
  `data/lhc-hxswg/eft/HEL/pois.txt`, and it uses `cG, cA, cu, cd, cl, cHW, cHB, cWWMinuscB, cWWPluscB_x02` (l.75-77, 445-455).
  It applies the 16π² factor for cG and cA (l.232-233) and the rotation `cWW_x02=0.5(cWW+cB)`, `cB_x02=0.5(cWW-cB)` (l.454-455, 621-622).
- Run (`outputs/p0physm_eft.txt`): `-P STXStoEFTModel` reports `POIs=["cHG","cHW","cHB","cHbox","cuH","cdH"]`, and every
  yield at cHW=1, cHB=1 and cHG=1 is identical to `STXStoSMEFTModel`, with or without `preset=stage1_2_smeft`.
**Practical severity:** Medium. HEL fits are legacy (Run 1/early Run 2), but a Combine command line that names
`STXStoEFTModel` runs without error and returns results in a different operator basis with different POI names.
Scripts that then ask for `cG`/`cA` fail. Worse, results quoted as HEL are actually Warsaw.
**Smallest fix:** remove the HEL aliases from the dispatch arm, or have `apply_stxs_eft` return an error when
`is_hel && param_file.is_none()` ("HEL basis not built in; supply paramFile=").

### PHYS-05(c), item 1: wrong `xs_VH` weighting (uses the VBF ZZ/WW fusion ratio)

**Verdict:** CONFIRMED (with a correction: Combine does not weight VH at all; it refuses it)
**Level:** RUN
**Evidence:**
- Rust, `builtin.rs:1557-1563`: `xs_VH = (kW² + r_vbf·kZ²)/(1+r_vbf)` with `r_vbf = 0.36398` (13 TeV, `:1397`), the
  same expression as `xs_qqH` (`:1548-1556`). `parse_higgs_prod_dec` accepts `VH` (`KNOWN_PROD`, `:1463`), so
  c5/c7/c7inv/K2Undet/cVcF all silently scale VH cells this way (`bind_higgs_cells`, `:1697-1748`). In rWZrZ without
  decay tags, VH also takes the qqH expression (`:2449`; READ only).
- Combine: `LHCHCGModels.Kappas.getHiggsSignalYieldScale` (l.574-590) handles ggH/qqH/ggZH/tHq/tHW/WH/ZH/ttH/bbH and
  otherwise `raise RuntimeError("Production %s not supported")`. `KappaVKappaF` (l.848-860) does the same.
  `PhysicsModel.StrictSMLikeHiggsModel` (l.364-365) warns "VH production is deprecated and not supported in coupling fits".
  `HiggsCouplings.py` maps `c5`/`c7`/`cVcF` to these LHCHCG classes. Combine has an SM VH cross section,
  `SMHiggsBuilder.makeXS("VH") = sum(SM_XS_WH, SM_XS_ZH)` (l.44-47), but no coupling scaling for VH. So the review's
  verification criterion "match Combine SMHiggsBuilder within 1e-4" cannot be met.
- Combine's own 13 TeV tables at mH=125: σWH=1.383 pb and σZH=0.888 pb, so σZH/σWH = **0.642**, against Rust's 0.364.
- Run (`outputs/p0physm_vh.txt`, `outputs/p0physm_vh_hand.txt`): `ext_p0physm_yields vh.txt c7 verbose - kappa_Z=2 kappa_W=2`

  | point | WH_hbb | ZH_hbb | VH_hbb (Rust) | qqH_hbb | VH from σ-weighted WH+ZH |
  |---|---|---|---|---|---|
  | kZ=2 | 9.2716 | 37.0864 | **16.6941** (=qqH) | 16.6941 | 20.1477 (Rust -17.1%) |
  | kW=2 | 24.3014 | 6.0753 | **19.4377** (=qqH) | 19.4377 | 17.1747 (Rust +13.2%) |

  The Rust VH values are reproduced exactly by `base·(kW²+0.36398·kZ²)/1.36398`.
**Practical severity:** Medium-low. It affects only cards that label signal `VH_*` in a kappa model; Combine would
refuse such a card. Anyone porting a card that merges WH and ZH gets a silently mis-weighted kW/kZ dependence
(13-17% at kappa=2, and the kZ sensitivity is underweighted by about 2x).
**Smallest fix:** match Combine and return an error for `production == "VH"` in `bind_higgs_cells`. Alternatively, weight
by σWH and σZH (+σggZH) from the table, `(σWH kW² + σZH kZ²)/(σWH+σZH)`.

### PHYS-05(d), item 2: `higgsMassRange` creates a dead `MH` POI

**Verdict:** CONFIRMED for the coupling models (c5/c7/K2*/cVcF…), and a real deviation from Combine there. REFUTED for `defaultModel`, where Combine behaves the same on a counting card.
**Level:** RUN
**Evidence:**
- Rust: every model adds `MH` as a floating POI (`ensure_parameter(..."MH"...)` at `builtin.rs:128, 1818, 2014, 2223, 2314, 2461, 3200, 3324`),
  but no expression references it. The BR and coupling tables are fixed when the model is built, from the
  `mass=` PO (`SmHiggsParams::for_mass_energy`, `:1331-1333`). That function interpolates only between 125.00 and 125.09
  and clamps to [125.00, 125.38].
- Combine: `LHCHCGBaseModel.doMH` (l.131-144) floats `MH`, and `SMHiggsBuilder.makeBR` builds `SM_BR_*` as CSPLINEs in
  `MH` from `BR4.txt` (`textToSpline(..., xvar="MH")`, l.54-74, 316). In K2, `c7_Gscal_tot` (l.~553) uses those BRs, so
  off-SM yields depend on MH.
- Run (`outputs/p0physm_mh.txt`): `ext_p0physm_yields mh.txt c7 "higgsMassRange=120,130" MH=120 MH=125 MH=130 "MH=120,kappa_b=1.5" "MH=130,kappa_b=1.5"`.
  The yields of ggH_hgg and qqH_hzz are 5.786207 at both MH=120 and MH=130 (κb=1.5), and dNLL/dMH = 0 (analytic and FD) at every point.
  Hand calculation from Combine's formula and BR4.txt (`ext_p0physm_mh_combine.py`, `outputs/p0physm_mh_combine.txt`):
  10/Gscal_tot = **5.5025 (MH=120)**, 5.7862 (MH=125, matching Rust), **6.1599 (MH=130)**. That is a ±5-6% MH dependence which Rust drops.
  At the SM point (all κ=1), Gscal_tot ≡ 1 in Combine too, so a flat MH there is not a deviation.
- CLI (`outputs/p0physm_mh_cli.txt`): `combine-fit combine -M MultiDimFit mh.txt -P c7 --PO higgsMassRange=120,130 --algo singles --parameters MH`
  prints `MH : +125.000 -5.000/+5.000 (68%)`. The "interval" is the whole allowed range, and there is no warning. The review's predicted
  "singular Hessian" hard failure did not occur.
- `defaultModel` with higgsMassRange: dNLL/dMH = 0 in Rust. In Combine's default model, MH only affects mass-parametric
  shapes, so a counting card is flat there too (READ). For datacards whose signal pdfs depend on `MH`, I did not test
  whether Rust's MH POI reaches the workspace variable (`src/workspace/compile.rs:988` sets `MH` from the mass argument).
**Practical severity:** Medium. A mass scan or a floating-MH coupling fit returns a meaningless flat interval for MH
and drops the ~1%/GeV BR dependence off the SM point. The output looks like a valid result.
**Smallest fix:** when `higgsMassRange=` is given to a coupling model, return an error (or warn) until the BR/XS tables are
made MH-dependent expressions. At minimum, flag a POI with identically zero gradient in the MultiDimFit output.

### PHYS-05(e), item 4: `BRinv + BRundet >= 1` is unguarded

**Verdict:** REFUTED as a deviation from Combine. Combine has the same unguarded algebra and bounds. The numerical hazard itself is real.
**Level:** RUN (Rust) + READ (Combine)
**Evidence:**
- Rust, `builtin.rs:1682-1691`: `kappa_H2 = num/(br_sum·(1-BRinv-BRundet))`. `BRinv` and `BRundet` each have bounds `(0,1)`
  (`:1992`, `:2003`).
- Combine, `LHCHCGModels.Kappas` l.461-462: `BRinv[0,0,1]`, `BRundet[0,0,1]`. l.~553:
  `c7_Gscal_tot = (Σ…)/c7_SMBRs/(1-BRinv-BRundet)`, and l.572: `c7_BRscal_hinv = BRinv`. The formula and the bounds are the same,
  and there is no constraint on the sum. `KappaVKappaF` (l.825) also uses `/(1-BRinv)`.
- Run (`outputs/p0physm_inv.txt`), `inv.txt` with ggH_hbb and ggH_hinv, `-P K2Undet`:
  (0.5,0.4) gives hbb=1.0, hinv=5.0. (0.6,0.4) gives hbb=**0.0**, and the analytic dNLL/dBRinv=-9.23 against FD 0, i.e. the gradient is wrong at the
  singular point. (0.7,0.5) gives hbb=**-2.0**, a silently negative yield with a finite NLL. With `c7inv` at BRinv=1.0, hbb=0 and the analytic gradient
  is -6.67 against FD 0. No NaN or inf appeared. The CLI fit `-M MultiDimFit -P K2Undet` stayed at (0,0) on this card.
**Practical severity:** Low. It only matters in fits that drive BRinv+BRundet toward 1. Combine users have the same behaviour.
**Smallest fix (optional hardening, beyond Combine):** clamp `1-BRinv-BRundet` at ≥0, or add a constraint on the sum.
Write the visible yield as `pw·br_sum·(1-BRinv-BRundet)/num` so the gradient stays finite at the boundary.

### PHYS-05(f), item 6: `parse_higgs_prod_dec` mis-parses process names

**Verdict:** PARTLY. The review's listed names (`ggH_hgg_2018`, `qqZH`, `ggF`, `VBF`, `ggH125`, `hmumu`, `htautau`, `hgamgam`, `WplusH`, …)
are rejected by Combine too, so those rejections are REFUTED as bugs. Separately, Rust silently mis-parses several cases where Combine raises an error, which is a real (new) bug.
**Level:** RUN (Rust) + READ (Combine)
**Evidence:**
- Combine, `PhysicsModel.getHiggsProdDecMode` (l.300-344): production is `process.split("_")[0]` and must be in
  `ALL_HIGGS_PROD` (the same 12 names as Rust `KNOWN_PROD`, `:1463`). The decay is a substring of the **last** `_` token only, or of
  `fileName:bin` when the process has no `_`. More than one match raises an error, and no match raises an error. The energy is taken from the decay token, then from
  `fileName:bin`, and defaults to 13TeV.
- Rust, `builtin.rs:1474-1521`: the same first-token and last-token rule, but (i) when the last token holds no decay, it falls back
  to the **channel name** (`:1498-1506`), (ii) it takes the first match in `KNOWN_DECAYS` order instead of raising on multiple matches (`:1491-1495`, `:1500-1505`),
  (iii) it never looks at the datacard file name for the decay or the energy, and (iv) it searches for the energy in `process:channel` (`:1508`).
- Run (`outputs/p0physm_parse.txt`, model `c7 verbose`, one card per name):
  - Rejected by both Rust and Combine: `ggH_hgg_2018`, `qqH_hzz_13TeV`, `ggH_htt_0J_PTH_0_10`, `WH_hbb_13p6TeV`, `ggH_hmumu`,
    `ggH_htautau`, `ggH_hgamgam`, `qqZH_hbb`, `ggF_hgg`, `VBF_hgg`, `ggH125_hzz`, `WplusH_hbb`, `ggH_0J_PTH_0_10_hgg_2018`.
  - Accepted by both with the same result: `ggH_hzz4l`→hzz, `ggH_hww2l2nu`→hww (Combine prints a non-fatal "ERROR" line), `WPlusH_hbb`→WH.
  - **Silent divergences (Combine raises, Rust guesses):** bin `cat_hzz`, process `ggH_hgg_2018` gives **hzz** (the true decay is hgg).
    Bin `hgg_hzz`, process `ggH_2018` gives hzz (first-listed match). Process `ggH_hzzhgg` gives hzz (Combine: "multiple known decay names").
  - **Divergence the other way:** file `hzz_8TeV.txt`, bin `ch1`, process `ggH`: Rust errors, while Combine takes hzz from the file name.
    File `hgg_8TeV.txt`, process `ggH_hzz`: Rust uses **13TeV** coefficients, while Combine takes **8TeV** from the file name.
**Practical severity:** Low-medium. The review's main complaint (Run 2/3 naming) is a feature request, because Combine fails on those names too.
The silent channel-name fallback can assign the wrong decay's partial width to a signal without any message. That affects
cards with year or category suffixes on signal names and a decay word in the bin name. Using the file name for the energy matters only for 7/8 TeV legacy cards.
**Smallest fix:** drop the channel fallback when the process contains `_`, as Combine does. Raise an error on multiple decay matches.
Optionally pass the datacard file stem in place of Combine's `options.fileName`.

---

Not done:
- REV-PHYS-05 items 3 (13.6 TeV interpolation) and 5 (kappa sign bounds, `hgluglu` without kappa_c, `dohcc`/`BRU` no-ops).
- REV-PHYS-02 item 3 beyond the single linear-only run noted above. Preset coefficients were not compared with Combine's `data/eft` JSON.
- Whether Rust's `MH` POI reaches a workspace-pdf `MH` variable for parametric-shape cards.
- `rWZrZ` VH path (`:2449`): READ only. Its no-decay-tag branch has no Combine counterpart, because Combine requires a decay.
- I could not confirm that YR4 σZH=0.8839 pb (review) includes ggZH. I used Combine's `13TeV-ZH.txt` value of 0.888 pb instead.
- `outputs/p0physm_vh.txt` ends with two harness panics (I used wrong POI names for cVcF). The c7 runs above are unaffected.
