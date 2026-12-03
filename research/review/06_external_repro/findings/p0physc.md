# p0physc — REV-PHYS-04 and REV-PHYS-03 (external reproduction)

Source tree: `snap` (main@8c8e2ba, v0.6.0); cited lines are identical in v0.5.0. Combine behaviour is taken from
single source files fetched from `cms-analysis/HiggsAnalysis-CombinedLimit@main` (read only, never run). Combine
line numbers below refer to that fetch (`python/DatacardParser.py`, `python/ModelTools.py`, `python/ShapeTools.py`,
`scripts/combineCards.py`, `src/Combine.cc`, `src/HybridNew.cc`, `src/ProfiledLikelihoodRatioTestStatExt.cc`).
Combine was not run anywhere: every "Combine does X" below is level READ.

Harnesses: `ext_p0physc_probe.rs` (prints, per parameter, constant / lnU / constrained / `is_flat_param` /
attributes, the `allConstrainedNuisances` selection, per-cell yields with each gmN parameter shifted, and a free fit),
`ext_p0physc_isflat.rs`, `ext_p0physc_mk_shapes.py` (writes `p0physc_inputs/shapes5.root`). Cards are in
`p0physc_inputs/`, raw outputs in `outputs/p0physc_*.txt`. Build: `cargo build --release --no-default-features
--offline --example ext_p0physc_probe`, run `.../ext_p0physc_probe <card>`.

---

### (a1) `[nofloat]` is parsed but never reaches `Model`, so the parameter floats

**Verdict:** PARTLY (the mechanics are confirmed; the claim that this is a deviation from Combine is refuted for fits)
**Level:** RUN (combine-fit), READ (Combine)
**Evidence:**
- `src/datacard.rs:639-641` strips `[nofloat]` into `card.nofloat`; `src/model.rs` never reads `card.nofloat`
  (grep: the only non-`cards/` consumer is `src/workspace/compile.rs:4419-4423`).
- RUN: `a_nofloat.txt` (`bsys[nofloat] lnN - 1.30`) and `a_plain.txt` (same without the flag) give byte-identical
  models and fits: `combine-fit fit a_nofloat.txt --fix r=1` → `bsys = +2.1215 ± 0.7182`, `lumi = +0.1877 ± 0.9981`,
  identical to `a_plain.txt` (`outputs/p0physc_a_fit.txt`). `bsys` is not constant, is in `allConstrainedNuisances`.
- Combine: `[nofloat]` does NOT freeze anything. `DatacardParser.py:493-495` sets `nofloat=True`;
  the only consumer is `ModelTools.py:798-799`, which sets the RooFit attribute `globalConstrained`. That attribute
  is read only in `HybridNew.cc:884-895` (and `ProfiledLikelihoodRatioTestStatExt.cc:347-352`): with
  `--testStat LHC` and `optimizeTestStatistics` (default true, `HybridNew.cc:85`) the nuisance is set to its global
  observable and made constant *inside the toy test statistic*. In MultiDimFit / FitDiagnostics / AsymptoticLimits a
  `[nofloat]` nuisance floats in Combine exactly as in combine-fit.
- The review's own "Verification Criteria" ("verify `s` stays fixed at 0") describes behaviour Combine does not have.
- Two real (narrower) deviations found by reading:
  1. `src/workspace/compile.rs:4412-4428` (RooWorkspace-card path) *does* add `card.nofloat` to `model.constant`,
     i.e. freezes `[nofloat]` nuisances in every fit. That disagrees both with Combine and with the text-card path.
     Not run (no ROOT to write a RooWorkspace input).
  2. combine-fit has no `globalConstrained` concept (grep: no hit in `src/` outside card I/O), so HybridNew with
     `--testStat LHC` treats `[nofloat]` nuisances as ordinary profiled nuisances, unlike Combine. Not run.
**Practical severity:** Low. Text-card fits match Combine. Users of `-M HybridNew --testStat LHC` with `[nofloat]`
nuisances get a different test statistic (rare usage). Workspace-card users get a frozen nuisance where Combine
floats it (rare flag, but a silent change in uncertainty).
**Smallest fix:** Do not freeze `nofloat` in `workspace/compile.rs:4423` (drop the `.chain(card.nofloat.iter())`);
carry `card.nofloat` into `Model` as a set used only by the HybridNew LHC test statistic (pin to global observable),
or refuse `--testStat LHC` when `card.nofloat` is non-empty. Fix the review's verification criterion.

### (a2) `card.flat_params` is parsed but never reaches `Model`

**Verdict:** PARTLY (confirmed, but the effect only appears for parameters that are not plain rateParams/extArgs)
**Level:** RUN (combine-fit), READ (Combine)
**Evidence:**
- `src/datacard.rs:951-955` fills `card.flat_params`; `src/model.rs` never reads it (only
  `src/workspace/compile.rs:4413-4418` uses it, to un-freeze). The `flatParam` attribute is derived solely from
  `Model::is_flat_param` (`src/selector.rs:139-141`).
- For plain rateParams/extArgs this matches Combine anyway: Combine sets `flatParam` on every rateParam/extArg it
  creates (`ModelTools.py:262, 334`). RUN `a_flatparam.txt`: `bnorm` (rateParam) and `kb` (extArg) carry
  `["flatParam"]` with or without the `flatParam` line (`outputs/p0physc_a.txt`).
- Where it differs: Combine also tags *any* existing variable named on a `flatParam` line
  (`ModelTools.py:1032-1034`, in `doModelConfigs`), including a rateParam that a `param` line constrains (the `param`
  line creates the variable first, `ModelTools.py:167-170`, so `doRateParams` skips it and it would otherwise have no
  attribute) and physics-model variables. `--freezeWithAttributes` then freezes it if it is in the nuisance set
  (`Combine.cc:695-705`; `param` lines are in `DC.systs` → `nuisances`, `ModelTools.py:829`).
- RUN `a_flat_constrained.txt` (`bnorm rateParam` + `bnorm param 1 0.1` + `bnorm flatParam`):
  combine-fit gives `bnorm` attrs `["createGaussianConstraint"]`, no `flatParam`;
  `combine -M MultiDimFit --algo singles --freezeWithAttributes flatParam` → `r = 1.000 -1.000/+1.139`, i.e. nothing
  frozen; freezing `bnorm` explicitly → `r = 1.000 -0.957/+1.106`, which is what Combine's source implies the
  attribute freeze yields (inferred, not run in Combine) (`outputs/p0physc_a_flatc.txt`).
- `--X-assign-flatParam-prior`: in Combine a `flatParam` line is then appended to `DC.systs`
  (`DatacardParser.py:529-536`) and gets a RooUniform (`ModelTools.py:529-552`), making it a nuisance. Not tested
  in combine-fit.
**Practical severity:** Low. Affects only `--freezeWithAttributes flatParam` / flat-prior Bayesian runs on cards that
put `flatParam` on a constrained or physics-model parameter.
**Smallest fix:** In `Model::build`, store `card.flat_params` indices in `param_attributes` and have
`selector::param_attributes` emit `flatParam` for them too (leave `is_flat_param` alone for the default case).

### (b) `allConstrainedNuisances` and `breakdown` freeze unconstrained `lnU` / `shapeU`

**Verdict:** REFUTED as a deviation from Combine (the behaviour is real and identical to Combine's)
**Level:** RUN (combine-fit), READ (Combine)
**Evidence:**
- `src/selector.rs:92-97` counts `is_flat` (lnU/shapeU) as model nuisances; `:275-279` freezes all of them.
- RUN `b_lnU.txt` (`bnorm lnU - 2.0 - 2.0`, SR+CR) vs `b_rp.txt` (`bnorm rateParam * bkg 1 [0.5,2]`), identical
  data/yields (`outputs/p0physc_b.txt`, `p0physc_b_cli.txt`):
  - probe: `allConstrainedNuisances -> ["lumi","bnorm"]` (lnU) vs `["lumi"]` (rateParam).
  - `combine -M MultiDimFit --algo singles --freezeParameters allConstrainedNuisances`:
    lnU card `r = 1.000 -0.934/+1.068`; rateParam card `r = 1.000 -1.000/+1.135`.
  - `combine-fit breakdown`: lnU stat `-0.9345/+1.068`, syst `-0.356/+0.4792`; rateParam stat `-1/+1.135`,
    syst `-0/+0.2861` (total `-1/+1.17` in both).
- Combine: `allConstrainedNuisances` is `mc->GetNuisanceParameters()` in full (`Combine.cc:637-640, 663`), and that set
  is every `DC.systs` entry (`ModelTools.py:812-818, 829`), which includes `lnU` and `shapeU` (they are `systs` lines
  with a `Uniform` pdf, `ModelTools.py:525-526`). rateParams are not in `DC.systs`. So Combine freezes the lnU in
  exactly the same way and would report the same lnU/rateParam split. The review's statement that Combine's
  `allConstrainedNuisances` "checks constraint PDFs so unconstrained lnU, shapeU ... stay floating" is wrong.
- The physics point (an lnU-floated CR normalisation is "stat-like") is a legitimate analyst concern, but changing
  it would break Combine parity.
**Practical severity:** None as a compatibility bug. Analysts who use lnU for free normalisations see the CR-driven
normalisation uncertainty in "syst", exactly as in Combine.
**Smallest fix:** None required. Optionally document it, or add a native opt-in breakdown flag that keeps lnU/shapeU
floating; keep `allConstrainedNuisances` as is.

### (c) `Model::is_flat_param` misclassifies parameters

**Verdict:** PARTLY (mechanically confirmed for parameters added after build; for Combine-mapped cases it matches Combine)
**Level:** RUN
**Evidence:**
- `src/model.rs:1387-1393` restricts to `n_lnn <= k < n_lnn + n_rp`.
- RUN `ext_p0physc_isflat.rs` on `b_rp.txt` after `model.add_parameter("added_free", 1.0, (0.1, 10.0))` with
  `flat_param_prior = true`: `bnorm is_flat_param=true has_uniform_prior=true attrs=["flatParam"]`;
  `added_free is_flat_param=false has_uniform_prior=false attrs=[]` (`outputs/p0physc_c.txt`).
- Compared with Combine: physics-model parameters created by `doVar` carry no `flatParam` attribute in Combine either
  (it is set only on rateParams/extArgs, `ModelTools.py:262, 334`, and on names listed on `flatParam` lines,
  `:1032-1034`). A `param`-constrained rateParam has no attribute in Combine unless a `flatParam` line names it (see a2),
  so excluding constrained parameters is also right. The only cases with a different result are (i) the `flatParam`-line
  case in (a2) and (ii) native `transfer.rs` / ABCD free parameters (`src/transfer.rs:713-721` via
  `ensure_parameter`→`add_parameter`), which have no Combine counterpart; they get no `flatParam` attribute and no
  uniform prior under `--X-assign-flatParam-prior`.
**Practical severity:** Low: only native transfer/ABCD fits run with flat-prior Bayesian options or
`--freezeWithAttributes flatParam` (which, as in Combine, only scans the nuisance set, so it would not freeze them
anyway).
**Smallest fix:** Give `add_parameter` callers in `transfer.rs` an explicit `flatParam` attribute
(`param_attributes[k].push("flatParam")`) and have `is_flat_param` also return true for that attribute.

### (d) `gmN` on a shape process with `rate -1` is rejected at parse time

**Verdict:** CONFIRMED (deviation from Combine)
**Level:** RUN
**Evidence:**
- `src/datacard.rs:905-911` compares `alpha*N` with the literal card rate before shapes are read.
- RUN `d_rateminus1.txt` (5-bin TH1 `bkg`, integral 20, `rate -1`, `cr gmN 10 - 2.0`):
  `LOAD ERROR: d_rateminus1.txt:11: cr: alpha x N = 20 but the rate is -1`. The same card with `rate 20`
  (`d_rate20.txt`) loads and gives yields `alpha*theta*h_k/I`: at theta=11 (start value N+1, as Combine
  `ModelTools.py:502-506`) bkg = [1.1,2.2,3.3,4.4,11.0] = 22; theta=12 → 24; theta=3 → 6 (correct shape and total)
  (`outputs/p0physc_de.txt`).
- Combine: `ShapeTools.py:564-566` replaces `exp == -1` by the TH1 integral during `prepareAllShapes`, before
  `doExpectedEvents` runs the `alpha*N` check (`ModelTools.py:957-962`). So Combine accepts this card.
- Side effect of the same check: `rate -1` + `gmN 0 alpha` is accepted when `alpha >= 1` and rejected when
  `alpha < 1` (`e_gmn0_rm1_a2.txt` loads, `e_gmn0_rm1.txt` fails). Combine would compare `0` with the integral (20) and
  reject both.
**Practical severity:** Medium for users porting shape cards with sideband-extrapolated backgrounds: a valid Combine
card is refused (loud failure, workaround: write the integral explicitly).
**Smallest fix:** Skip the check at `src/datacard.rs:905` when `rates[cell] < 0`, and redo it in `src/shapes.rs`
after line 490 against the resolved `rate`.

### (e) `gmN 0` on a multi-bin shape process puts the full alpha in every bin

**Verdict:** CONFIRMED (in the no-template case only; with a template the yield is right)
**Level:** RUN
**Evidence:**
- `src/shapes.rs:497-503`: `rate 0` → `c0 = 0`, all cell rates 0; `:616` drops the template when there are no morphs
  and no autoMCStats; `:637` then uses `alpha` per bin because `total == 0`.
- RUN `e_gmn0.txt` (5-bin bkg template [1,2,3,4,10], `rate 0`, `cr gmN 0 - 0.5`, no autoMCStats, no shape syst):
  bkg cells at theta = 1 (nominal start, N+1): [0.5,0.5,0.5,0.5,0.5], sum 2.5; theta = 2: 1.0 each, sum 5.0;
  theta = 3: sum 7.5. Correct: alpha*theta*h_k/I = theta*[0.025,0.05,0.075,0.1,0.25], sum 0.5*theta.
  Inflation = number of bins (5x) and the shape is flattened.
- Controls: same card with `ch autoMCStats 0` (`e_gmn0_auto.txt`) or with a `jes shape` systematic on bkg
  (`e_gmn0_shape.txt`): bkg = [0.025,0.05,0.075,0.1,0.25] at theta=1, sum 0.5; theta=2 → sum 1.0 (correct).
  The bug needs both "no autoMCStats" and "no shape systematic on that process".
- Combine: `DatacardParser.py:650-651` rewrites the rate of a `gmN` cell with `rate 0` to `1e-6`; `ShapeTools.py:567-569`
  then compares it with the TH1 integral (20) and raises "Mismatch in normalizations" unless `--noCheckNorm`. With
  `--noCheckNorm` and no autoMCStats, `ProcessNormalization` gets `nominal = alpha` (`ModelTools.py:967, 979`) times
  theta, times the normalised TH1 shape: sum alpha*theta with the template shape. So combine-fit silently gives a
  number Combine never gives (Combine errors by default). (Note: with autoMCStats Combine's self-normalising branch,
  `ModelTools.py:969-971, 979`, would use the TH1 integral × theta, i.e. 20*theta, not 0.5*theta; combine-fit gives
  0.5*theta there. Read only.)
**Practical severity:** High for anyone it hits (background off by a factor of the bin count, wrong shape, no
warning), but the trigger is narrow: shape process with `rate 0`, `gmN 0`, non-empty template, no autoMCStats and no
shape systematic. In Combine that card fails loudly instead.
**Smallest fix:** In `src/shapes.rs:637` use the template's unit shape when `total == 0` and the nominal histogram has
positive integral: weight `alpha * h0[k] / integral` (keep `h0`/integral per old cell); or, matching Combine, refuse a
non-empty template on a `rate 0` cell with the same "Mismatch in normalizations" error.

### (f) `combine-cards` wrongly prunes nuisances when merging

**Verdict:** CONFIRMED (deviation from Combine; numerical effect small in the test)
**Level:** RUN
**Evidence:**
- `src/cards/combine_cards.rs:966-969`: an lnN/shape is pruned when all its cells have `out_rates == 0`.
- RUN `combine-fit combine-cards A=f_sr.txt B=f_other.txt` where `f_sr.txt` has bkg `rate 0`, `cr gmN 0 - 0.5`,
  `tf lnN - 1.20`: output has `kmax 2` and no `tf` line; with `--no-prune` `tf lnN - 1.2` is kept
  (`outputs/p0physc_f.txt`). Same for a plain lnN on a rate-0 process (`f_zero.txt`: `zsys` dropped).
- The merged card also writes the gmN 0 rate as `0`; Combine writes `1e-06` (rewritten at parse,
  `DatacardParser.py:650-651`; printed by `combineCards.py:206`).
- Combine (`combineCards.py:425`) removes a systematic only if every entry over the keyline is `-`; keyline includes
  zero-rate processes (`combineCards.py:202-207`). So Combine keeps `tf` and `zsys`.
- Effect on results in this test: fit of pruned vs unpruned merged card: `r = 1.467 -0.682/+0.975` both; Asimov
  `r = 2.250 -1.858/+2.600` (pruned) vs `-1.861/+2.600` (unpruned); AsymptoticLimits identical to 4 digits
  (`outputs/p0physc_f_fit.txt`). The Gamma(1) uncertainty on a 0-event CR dominates the 20% transfer-factor term.
**Practical severity:** Low numerically, but the merged card is not the card Combine would write: a nuisance
disappears from impacts, groups and the nuisance list, and fits on the merged card are no longer comparable
parameter-by-parameter with Combine.
**Smallest fix:** In `src/cards/combine_cards.rs:968` and `:972` test "has any non-`-` entry" (as Combine), not
"touches a non-zero rate"; at minimum treat cells listed in any `gmN` with alpha > 0 as active.

---

Not done:
- Combine itself was not run; all Combine behaviour above is from reading its source.
- The RooWorkspace path that freezes `[nofloat]` (`src/workspace/compile.rs:4412-4428`) was not run (no way to write
  a RooWorkspace without ROOT).
- HybridNew `--testStat LHC` with a `[nofloat]` nuisance was not run in combine-fit.
- `--X-assign-flatParam-prior` with a `flatParam` line in combine-fit was not run.
- (e) with `--noCheckNorm`-style options in combine-fit was not explored.
