# diag — post-fit bands & masks (A.2), ChannelCompatibilityCheck & GoF KS/AD (B.3)   (audit target b58cd41; track T2 of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)

Status: COMPLETE (Primary 1–3 done; secondary sweep partly done, see §5)

Paths: `$R2=/private/tmp/claude-501/s/838206675021/scratchpad/r2`; binary `$R2/cf/target/release/combine-fit` (v1.0.1, b58cd41);
bundle `research/review/07_external_repro/` (this repo). All runs `RAYON_NUM_THREADS=2..4`. Round 1 inputs copied from
`$R2/cf/research/review/06_external_repro/p0diag_inputs/`.

## 1. Part A verdicts

| ID | verdict | level | old (8c8e2ba) | new (b58cd41) | what was stressed |
|---|---|---|---|---|---|
| REV-STAT-02 (a) one-bin BB cross-covariance | VERIFIED | RUN, COMBINE | linear fit_b **10.8012**, fit_s 15.8114 (exact 8.1650 / 10.000) | linear fit_b **8.16497**, fit_s **10.0000**; `--toys 4000` 8.1584; front end (4000 toys) 8.363, (40 000 toys, 3 seeds) 8.15–8.21 | frozen BB (`--freeze prop_binch_bin0`, `rgx{prop_bin.*}`, `--freeze-groups autoMCStats`, front end `--freezeParameters`/`--freezeNuisanceGroups autoMCStats`): all give 7.0711 = exact (σ_θ²=1/2 ⇒ 100·0.1·√½); Combine 6.99 (2000 toys). Frozen lnN: 7.0711; Combine writes **no** fit_b shapes (0 floating params) and neither does the front end — faithful. |
| REV-STAT-02 (b) two-POI totals | VERIFIED | RUN | A/B total 11.155 / 9.780, sigA 7.127 / 2.851 | **5.4772 / 5.0000** (=√30, √25), sigA **8.4054 / 3.3622** = Round 1 reference to 4 digits | linear vs `--toys 4000` (5.13/4.95) and front end `-P multiSignalModel` with `shapes * * FAKE` (5.17/5.01): toy values smaller because rA=1.25±1.69 is clamped at 0 in the draws (Combine's `RooFitResult::randomizePars` path does the same kind of clamping, see card (a) fit_s row in §3). |
| EXT-13 masked channel band | VERIFIED | RUN, COMBINE | native 6.16/4.24 → 4.68/2.94; front end 6.17/4.25 → 4.69/2.97 (changed with hidden data) | native linear **8.0376 / 5.5332** in both hidden-count runs (exact 8.038 / 5.533); native toys 8.116/5.543; front end (default 200 toys) 8.073/5.537, identical in both runs; Combine 8.009/5.379 | complete tree diff (`ext2_diag_treediff.py`) of every JSON/CSV/TXT/log/ROOT object across hidden counts (61,37)↔(347,263): only SR `data` differs (diagnostics.json `/data`, CSV/zscore-CSV data column, `shapes_*/SR/data` graph — Combine also writes the masked data graph, see §3). Also identical: `impacts --mask`, front-end `GoodnessOfFit --algo saturated` and `MultiDimFit --algo singles` with `mask_SR=1`, and every frozen variant below. Terminal table now prints `[MASKED]`, `-` for n/z/χ², and "saturated chi-square total 0.00 over 2 unmasked bins (2 masked bin(s) excluded)". |
| REV-STAT-05 (HybridNew MLZ `inf`) | VERIFIED (inf gone; presentation note) | RUN | `Significance: inf +/- 0` | `combine -M HybridNew sig13.txt --testStat MLZ -T 100`: `Significance: 2.27633 +/- 0.38833 (p-value = 0 +/- 0.011413, q0_obs = 8.28775)` | with 0 tail toys the printed Z is Φ⁻¹ of the p error (a lower bound shown as a value ± error); bracket lock-in not re-run |
| REV-UX-04 (`hybrid-limits --expected` printed observed) | VERIFIED | RUN | observed limit printed and written as extra row | 5 expected quantiles only; `hl.json` `"observed": null` | — |
| REV-PHYS-03 (`gmN` + `rate -1`; `gmN 0` + non-empty template) | VERIFIED | RUN | first rejected, second silently accepted (Combine: accepts first, refuses second) | `fit d_rateminus1.txt` fits; `fit e_gmn0.txt` → "Mismatch in normalizations … gmN 'cr' has N = 0 (rate 0) but shape integral is 20" | matches Round 1 Combine behaviour |
| REV-PHYS-06.1 (`$CHANNEL` in shapes file path) | VERIFIED | RUN | `$CHANNEL.root: No such file` | `fit cardA.txt` opens `ch.root` and fits (r = 0.0000 ± 1.6275) | — |
| REV-ARCH-01 (`jacobian` single-POI) | VERIFIED | READ, RUN | analytic branch wrong for ≥2 POIs | `jacobian()` now always central-differences `cell_yields` (`src/diagnostics.rs:22-72`); linear band uses `effective_jacobian` (`:130-188`) | (b) above, and 12 random cards incl. 6 two-POI `multiSignalModel` cards: linear = closed-form Fisher band to 3e-8 (§4.3) |

## 2. New findings

**diag-1 — P1 — Front-end `-M ChannelCompatibilityCheck` silently uses r ∈ [−20, 20] where Combine uses the POI's own range [0, 20]; χ² and r̂_i differ on the default command.** (RUN, COMBINE)
- `src/combine_cli.rs:5353-5363`: `r_min = if poi_range_explicit && lo.is_finite() { lo } else { -20.0 }` — the model's lower bound 0 is ignored unless `--rMin`/`--setParameterRanges` is given. Combine (source `src/ChannelCompatibilityCheck.cc:83-87`, READ) gives every r_i the range `{r->getMin(), r->getMax()}` = [0, 20] by default, and fits the nominal r in the same range.
- Repro: `cd live/diag/inputs/ccc; combine-fit combine -M ChannelCompatibilityCheck ccc1f.txt` (3 channels, chB has a deficit).
  combine-fit: chB r̂ = **−0.5000**, χ² = **9.8652** (limit tree `limit` = 9.865238). Real Combine, same command: chB r̂ = **0.0000** (−0.0000/+0.2979), χ² = **9.11151**. Combine with `--rMin -20 --rMax 20` gives 9.86524 = combine-fit, so the only difference is the range.
  Same effect on `ccc4.txt` (no mask): SR2 r̂ −0.0758 vs Combine 0.0000, χ² 29.1240 vs 29.1182; on `ccc3f.txt` the no-signal channel's lower profile error is −40 (range −20) where Combine prints −20.
- Expected: Combine's numbers (it is the front end's contract). Smallest fix: use `model.bounds[poi]` as is (`lo` when finite) — drop the `poi_range_explicit` condition.

**diag-2 — P1 — `--group NAME=rMin,rMax` (Combine's range syntax) is silently parsed as a group whose *pattern* is "rMin,rMax"; the channels are not grouped and the range is not applied.** (RUN, COMBINE)
- `src/combine_cli.rs:5145-5160` `parse_ccc_group_spec` splits on `=` into `(name, pattern)`. Combine (`src/ChannelCompatibilityCheck.cc:46-57`, READ) splits `-g` on `=,`: `ee=0,5` is group `ee` with range [0, 5] (prints "Will set range of channel ee to [0, 5]").
- Repro: `combine-fit combine -M ChannelCompatibilityCheck ccc5f.txt --group ee=0,5 --group mm` → groups **ee_1, ee_2, mm**, χ² = **0.1038**, "ndof = 2". Real Combine `-g ee=0,5 -g mm` → groups **ee, mm**, χ² = **0.0644448** (identical to `-g ee -g mm` = 0.0644446; combine-fit `--group ee --group mm` = 0.0644, agrees). No warning that "0,5" matched no channel.
- Smallest fix: accept Combine's `NAME[=MIN,MAX]` form (two comma-separated numbers after `=` ⇒ range), and error when a group pattern matches no channel.

**diag-3 — P2 — CCC prints an ndof and χ² p-value that Combine does not define, counting channels whose r_i sits on a bound or is unconstrained.** (RUN, READ)
- Combine stores only `limit = 2(nll_nominal − nll_freeform)` and prints "Chi2-like compatibility variable" (`ChannelCompatibilityCheck.cc:113,144`); no ndof, no p-value. combine-fit (`src/ccc.rs:693-703`) prints `ndof = n_groups − 1` and `chi2_pvalue`.
- `ccc3f.txt` (chC has signal 0.01 on background 25): chC r̂ = +20.0000 (upper bound), Hesse σ = 548.96, i.e. no information, yet ndof = 2 and p = 0.5598; with the non-informative channel removed the asymptotic p is χ²₁(1.1605) = 0.2814. With `--r-min 0` (native `ccc ccc1f.txt --r-min 0 --r-max 20`) chB sits at r=0 and is still counted (p = 0.0105 from χ²₂; the bounded-parameter null is a χ̄² mixture).
- Smallest fix: exclude groups with `lo_at_bound/hi_at_bound` at the best fit or σ beyond the range from ndof and flag the p-value as approximate, or do not print a p-value (Combine does not).

**diag-4 — P2 — Front end refuses three Combine CCC flags: `-g` (short form of `--group`), `--saveFitResult`, `--runMinos`.** (RUN)
All three stop with "combine: <flag>: not supported; stopping rather than ignoring it" (loud, so no wrong number). Combine defines them at `ChannelCompatibilityCheck.cc:34-38`. `-g` is the spelling in Combine's documentation examples.

**diag-5 — P2 — `postfit-shapes --freeze` rejects every selector the help text advertises for it.** (RUN)
`combine-fit --help`: "--freeze SEL  fit, diagnostics, postfit-shapes: freeze parameters (supports rgx{}, allConstrainedNuisances, prop_bin*)".
`postfit-shapes bb.txt --out x.root --freeze prop_binch_bin0` / `'rgx{prop_bin.*}'` / `'prop_bin*'` / `allConstrainedNuisances` all fail with `unknown frozen parameter '<sel>'` (rc 1); only a plain model parameter name (`lnk`) works. Cause: `src/postfit_shapes.rs:504-513, 550-557` look the string up in `model.names` (BB-lite parameters are not model parameters; selectors are not expanded). Round 1 saw the `prop_bin` case; the help text still claims support in v1.0.1. Workaround: `diagnostics --freeze` (works, §4.2).

**diag-7 — P2 — GoodnessOfFit KS/AD `limit` tree lacks Combine's per-channel branches.** (RUN, COMBINE)
Combine writes one `/F` branch per channel with that channel's statistic (`src/GoodnessOfFit.cc:117`, e.g. `A`, `B`, `C` in
`higgsCombine.g2KSfrz.GoodnessOfFit.mH120.root`); combine-fit's file (`combine-fit combine -M GoodnessOfFit g2.txt --algo KS ...`)
has only limit/limitErr/mh/syst/iToy/iSeed/iChannel/t_cpu/t_real/quantileExpected, although it computes and prints the
per-channel values. Any script reading the per-channel branches gets nothing.
Fix: add the branches from `res.observed.channels` (and each toy's) in `src/combine_cli.rs:4146-4215`.

**diag-6 — P2 — `nuisances_prefit_res` lists every POI after the first as an "Unconstrained" nuisance with zero error.** (RUN, READ)
`src/diagnostics.rs:478-482` skips only `model.poi`. Two-POI card (`multiSignalModel`, rA, rB): `nuisances_prefit_res` contains `{'name': 'rB', 'kind': 'Unconstrained', 'error': 0.0, …}`. Round 1's open item 4 ("prefit summary excluding only the first POI") is still open.

## 3. Oracle comparisons

| what | Combine v10.3.1 / closed form | combine-fit b58cd41 | outcome |
|---|---|---|---|
| (a) fit_b band, free | closed form 8.1650; Combine 8.0804 (2000 toys) | linear 8.1650; toys 8.158; front end 8.36 (4000) / 8.15–8.21 (40 000) | agree |
| (a) prefit band, free | closed form (lognormal) √(101.5+100)=14.195; Combine 14.108 | linear 14.142; toys 14.17; front end 14.49 (4000, seed 123456) / 14.21–14.28 (40 000) | agree |
| (a) fit_s **total** band (r̂=0 on its lower bound) | exact linear 10.000; Combine **12.41** (2000 toys; clamped draws) | linear **10.000**; native toys 12.77; front end 12.38 | linear ≠ Combine by construction (Combine reports clamped-toy spread); front end matches Combine. Documented, not a bug. |
| (a) frozen BB fit_b | closed form 7.0711; Combine 6.9866 | 7.0711 (lin), 7.00 (toys), 7.12 (fe) | agree |
| (a) frozen BB prefit | Combine 10.136 (BB not sampled) | 10.00 lin / 9.95 toys / 10.11 fe | agree |
| (a) frozen lnN fit_b | Combine: no `shapes_fit_b` written | front end: no `shapes_fit_b` written; native 7.0711 | agree (front end) |
| (c) masked SR fit_b, free | exact 8.038 / 5.533; Combine 8.009 / 5.379 | 8.0376 / 5.5332 (lin), front end 8.073 / 5.537 | agree; invariant to hidden data |
| (c) masked, freeze `rgx{prop_bin.*}` fit_b CR / SR | Combine CR 6.634/5.307, SR 3.317/1.990 | lin CR 6.599/5.279, SR 3.300/1.980 | agree |
| (c) masked, `--freezeNuisanceGroups autoMCStats` | identical to rgx freeze in Combine | identical to rgx freeze | agree |
| (c) masked, freeze `rgx{prop_binSR.*}` fit_b CR / SR | Combine CR **8.247**/6.960, SR 4.008/2.405 | lin CR 7.889/6.764, SR 3.950/2.370 | SR agrees; CR 4.5% below Combine (2.8σ of 2000-toy error) — Combine's own free run gives CR 7.896, and freezing a masked bin's BB cannot change CR, so I read this as Combine toy noise (not re-run) |
| (c) masked, freeze bnorm fit_b CR / SR | Combine CR 6.528/5.664, SR 7.045/4.942 | lin CR 6.415/5.639, SR 7.101/5.051 | agree within toy error |
| CCC `ccc1f` (3 ch counting via `shapes * * FAKE`), default | χ² 9.11151; r̂ = 1.1872 (−0.4838/+0.5331); chA 2.4280, chB **0.0000**, chC 2.3228 | front end & native: χ² **9.8652**; r̂ 1.1872 (−0.4838/+0.5331); chA 2.4000, chB **−0.5000**, chC 2.2500 | **differ** (diag-1, range) |
| CCC `ccc1f --rMin -20 --rMax 20` | χ² 9.86524; chA 2.4000, chB −0.5000 (−0.4788/+0.5835), chC 2.2500 | χ² 9.8652; same r̂_i and profile errors to 4 digits | agree |
| CCC `ccc1f --fixedSignalStrength 1` | χ² 9.2525 (chB at 0) | χ² 10.0062, ndof 3 (chB −0.5) | differ (range, diag-1) |
| CCC native `ccc ccc1f.txt --r-min 0 --r-max 20` | χ² 9.11151 | χ² 9.1115; chA 2.4287, chB 0.0000 (+0.2979), chC 2.3248 | agree |
| CCC counting card without shapes line (`ccc1.txt`) | "Cannot use ChannelCompatibilityCheck if the pdf is not a RooSimultaneous" | runs (χ² 9.8652) | extension, not a defect |
| CCC `ccc2` (2 ch shape + autoMCStats) | χ² 1.15198; r̂ 1.0052 (−0.5942/+0.5966); SR1 1.2536, SR2 0.1745 (−0.1721/+0.9731) | χ² 1.1520; r̂ 1.0051 (−0.5942/+0.5966); SR1 1.2517, SR2 0.1697 (−0.9758/+0.9754) | χ² agrees; SR2 lower error differs (range, diag-1) |
| CCC `ccc3f` (chC no signal) | χ² 1.16049; chC 20.0000 −20.0000/+0 | χ² 1.1605; chC +20.0000 −40.0000/+0, Hesse 548.96, ndof 2, p 0.5598 | χ² agrees; error/ndof see diag-1, diag-3 |
| CCC `ccc4 --setParameters mask_SR3=1` | **χ² −456.177**: the alternate fit still fits SR3 (r_SR3 = 4.6587) — Combine's freeform `RooSimultaneous` (`ChannelCompatibilityCheck.cc:72`) carries no channel masks | χ² 1.1520, SR3 excluded from both fits (= 2-channel card `ccc2`) | Combine is broken here; combine-fit's answer is the sensible one |
| CCC `ccc4` (no mask) | χ² 29.1182; SR2 0.0000 | χ² 29.1240; SR2 −0.0758 | differ slightly (range, diag-1) |
| CCC `ccc5f -g ee -g mm` | χ² 0.0644446; ee 1.8817, mm 1.6017 | `--group ee --group mm`: χ² 0.0644; ee 1.8818, mm 1.6019 | agree |
| CCC `ccc5f -g ee=0,5 -g mm` | χ² 0.0644448, groups ee, mm, range [0,5] on ee | `--group ee=0,5 --group mm`: groups ee_1, ee_2, mm, χ² 0.1038 | **differ** (diag-2) |
| CCC `limit` tree | branches limit/limitErr/mh/syst/iToy/iSeed/iChannel/t_cpu/t_real/quantileExpected, types double/double/double/int32/int32/int32/int32/float/float/float; limit = χ², limitErr 0, quantileExpected −1; plus `fit_nominal`, `fit_alternate` with `--saveFitResult` | same branches, types and conventions; no fit results (`--saveFitResult` refused, diag-4) | agree |
| GoF KS/AD formula, frozen nuisances, r=1 (g2, g3, g5) | exact transcription `ext2_diag_gofref.py`: g2 KS 0.14631, AD 12.2967; g3 KS 0.288639, AD 10.7553; g5 KS 0.0835113, AD 10.2657. Combine: g2 0.146200 / 12.2711; g3 0.28863 / 10.7398; g5 **1.53026 / 73.2629** | equal to the transcription at every printed digit | combine-fit exact; Combine 0.06–0.3% off its own formula (CDF numerics) and wrong for one-bin channels |
| GoF KS/AD fitted (g1, g2, g3) | Combine KS 0.0573864 / 0.109179 / 0.23363; AD 4.75496 / 5.8772 / 5.00877 | KS 0.0574361 / 0.109289 / 0.233627; AD 4.76581 / 5.89516 / 5.0196 | agree within Combine's own numerical deviation (≤0.3%) |
| GoF g2 `--fixedSignalStrength 1` | KS 0.11337, AD 7.22401 | KS 0.113481, AD 7.24404 | agree (same ≤0.3%) |
| GoF one-bin channel (g5, fitted) | KS 1.50797, AD 69.1891 | KS 0.057397, AD 4.76201 (channel O = 0) | Combine wrong (exact = 0 for a one-bin channel) |
| GoF all-empty channel (g6) | KS −0.919517, AD 3.97074 (−1 added) | KS 0.0804709, AD 4.98068 (flagged empty) | deliberate documented deviation |
| GoF masked channel (g2, mask_C=1) | KS 0.118812, includes C (0.0383) from hidden data | KS 0.08046, C excluded | combine-fit safer; Combine unblinds |
| GoF limit tree | per-channel `/F` branches A, B, C | absent | diag-7 |
| GoF AD toys, g1 (mis-modelled, obs ≈ 4.76) | 168 toys (56 of 75 three-toy batches survived Combine segfaults): 0 ≥ obs (p < 0.018 at 95% CL), mean 0.630, q16/50/84 = 0.159/0.412/1.044 | `-t 1000 -s 11`: p = 0.003 (3/1000), mean 0.642, q16/50/84 = 0.192/0.468/1.074; `--toysFrequentist` p = 0.001 | compatible within binomial/toy error |
| masked data graph | Combine writes `shapes_*/SR/data` = hidden counts (Round 1 transcript `live/outputs/masked_channel_combine.txt`) | same | agree |

## 4. Details

### 4.1 REV-STAT-02 (a), (b), EXT-13 re-runs
Raw: `outputs/diag_partA_abc.txt`. Commands (from a copy of `p0diag_inputs`):
- (a) `combine-fit diagnostics bb.txt --out out_lin --no-plots`; `... --toys 4000`; `... expl.txt`.
- (b) `combine-fit diagnostics count2poi.txt --model multiSignalModel --po 'map=.*/sigA:rA[1,0,10]' --po 'map=.*/sigB:rB[1,0,10]' --out out_lin --no-plots` (+ `--toys 4000`); front end: `combine -M FitDiagnostics fake.txt -P multiSignalModel --PO ... --saveShapes --saveWithUncertainties --numToysForShapes 4000` with `shapes * * FAKE` added (counting cards get no shapes, as in Combine).
- (c) per hidden-count variant: `combine-fit diagnostics card.txt --out nat --mask mask_SR=1 --save-norms --no-plots`, same with `--toys 4000`, and `combine-fit combine -M FitDiagnostics card.txt --setParameters mask_SR=1 --saveShapes --saveWithUncertainties`; then `python ext2_diag_treediff.py c_61_37/out c_347_263/out`.
- Fix (READ): `src/diagnostics.rs:81-125` `profiled_cell_yields` adds the BB shift so the finite-difference Jacobian carries ∂x̂/∂θ; `:720-734` `s_x` = 0 for frozen, `√scale` for masked post-fit; toy slopes zeroed for masked/frozen bins (`:870-878`); `src/model.rs:1682-1717` `bb_profile` holds masked bins at `bb_gobs` and frozen bins at their value.
- Commands without `--mask`: `postfit-shapes`, `pulls`, `gof`, `html-report` reject `--mask` ("unknown option --mask", rc 2), so masked invariance is not applicable/testable there; a blinded user cannot mask through them at all (see §2 when written up).

### 4.2 Frozen Barlow-Beeston (not reached in Round 1)
Raw: `outputs/diag_frozen_cardA.txt`, `outputs/diag_frozen_cardC.txt`; Combine: `live/diag/outputs/diag_cmb_cardA_free_frozen.txt`,
`live/diag/outputs/diag_cmb_cardC_masked_frozen.txt` (commands at the top of each run:
`text2workspace.py bb.txt -o bb.root; combine -M FitDiagnostics bb.root --saveShapes --saveWithUncertainties --numToysForShapes 2000 -n .TAG [--freezeParameters prop_binch_bin0|lnk]`, and for (c) `text2workspace.py card.txt --channel-masks`, `--setParameters mask_SR=1`, freezes `rgx{prop_bin.*}`, `rgx{prop_binSR.*}`, `--freezeNuisanceGroups autoMCStats`, `bnorm`).
Closed form for (a), frozen BB: only θ floats; Fisher n·(0.1)² = 1 plus constraint 1 ⇒ Var θ = ½ ⇒ σ = 100·0.1·√½ = 7.0711; frozen lnN is symmetric (n T²/μ² = 1) ⇒ 7.0711.
All four freeze spellings (native `--freeze prop_bin…`, `--freeze 'rgx{prop_bin.*}'`, `--freeze-groups autoMCStats`, front-end equivalents) give bit-identical outputs. Masked + frozen outputs are invariant to the hidden counts (diffed tables identical).

### 4.3 Property check (i): random linear high-statistics cards
Harness `ext2_diag_linprop.py` (generator + independent closed-form Fisher band; runs `combine-fit diagnostics` linear
and `--toys 4000`). Raw: `outputs/diag_linprop.txt`. Command:
`$R2/venv/bin/python -I ext2_diag_linprop.py $R2/cf/target/release/combine-fit <outdir> 12 20261203 4000`.
12 cards × {fit_s on S+B Asimov, fit_b on B Asimov}: 2–3 channels, 1–3 bins each, 2–4 processes, 1–3 symmetric lnN,
0–2 pure-shape `shape`, `autoMCStats 0`; one POI (`--r-min -5`) or two (`multiSignalModel`, rA/rB in [-5,10]);
every third card masks its last channel, every fourth freezes `--freeze-groups autoMCStats`.
- Linear band vs closed form, every bin × {total, total_background, each process}: **worst |lin/ref − 1| = 3.2e-8** (RUN).
- Toy vs linear: within 3.3σ of the 4000-toy estimate everywhere except card11 fit_s (5.3σ on `total`): that card has
  lnN κ=1.079 on sigA with σ(rA)=0.71 — the r·κ^θ product is genuinely nonlinear (second-order variance ≈ (ν lnκ σ_r σ_θ)² ≈ 29
  on 304, i.e. 17.4 → 18.2; toy 18.47), so the toy is the better number there, not a defect.
  A first run with large *signal* MC errors gave 5–10σ toy excess for the same reason (T_b depends on r); the generator now
  keeps signal MC errors at 0.2–1%.
- Two-POI fit_b: the first run disagreed by 13–60% until the reference let rB float: native `diagnostics` fixes **only the first
  POI** in fit_b ("fit: 5 free parameters, 2 fixed (rA=0, r=1)"), which is what Combine does (Combine source
  `src/FitDiagnostics.cc:159` `r = first POI`, `:266-268` `r->setVal(0); r->setConstant(true)`, READ). `postfit-shapes` in
  v1.0.1 instead fixes *all* POIs (`src/postfit_shapes.rs:903-911`), but it has no `--model` option, so the two cannot disagree
  from the CLI (only through the library).

### 4.4 Mutual consistency (card00 of 4.3; `postfit-shapes --covariance` and `diagnostics --save-norms`)
For prefit, fit_b, fit_s and each channel: diag(`total_covar`) = `TotalProcs` err² to 2e-12; Σ`total_covar` = Σ`covar`
(process × process) exactly; √diag(`covar`) = `norm_*` errors of `diagnostics --save-norms` to 4 digits (RUN).
`postfit-shapes` card (a): fit_b `TotalProcs` 8.16497 (Round 1 10.8012), fit_s 10.0000 (Round 1 15.811).

### 4.5 Masked bins in printed tables
Terminal table: masked bins shown as `[MASKED]`, `-` for n, z and χ²; χ² total over unmasked bins only (RUN, §4.1).
`zscores.txt` does not depend on hidden counts; `fitDiagnosticsCSV.csv` and `fitDiagnosticsCSV_zscore.txt` still carry the
masked bins' observed counts in their data column (as Combine's `shapes_*/<masked>/data` graph does).

### 4.6 ChannelCompatibilityCheck (Primary 2)
Cards: `live/diag/inputs/ccc/` (`ccc1f`, `ccc3f`, `ccc5f` = counting cards with `shapes * * FAKE` added because Combine refuses
non-`RooSimultaneous` pdfs; `ccc2`, `ccc4` shape cards with `ccc_shapes.root`). Combine transcript `live/diag/outputs/diag_cmb_ccc.txt`
(`text2workspace.py X.txt [-–channel-masks] -o X.root; combine -M ChannelCompatibilityCheck X.root --saveFitResult -n .TAG [...]`);
combine-fit transcript `outputs/diag_ccc_combinefit.txt` (`combine-fit combine -M ChannelCompatibilityCheck X.txt -n .TAG [...]`, `combine-fit ccc X.txt [...]`).
What Combine does (READ, Combine source `src/ChannelCompatibilityCheck.cc`): first POI r; `--fixedSignalStrength` fixes it (`:63`);
one `_ChannelCompatibilityCheck_r_<label>` per channel of the `RooSimultaneous` with r's range or the group range (`:75-91`);
labels grouped by first substring match (`:153-162`); nominal and freeform fits with Minos by default (`:95-104`);
`limit = 2(nll_nominal − nll_freeform)` (`:113`); prints the "Chi2-like compatibility variable", no ndof or p-value (`:144`).
Nuisances are re-profiled in the alternate fit in both tools (χ² agree to 4–5 digits whenever the ranges agree). Masked channels:
combine-fit drops them from both fits (`src/ccc.rs:494-525`), Combine does not apply the mask to its freeform pdf (χ² −456).

### 4.7 GoodnessOfFit KS / AD (Primary 3)
Combine conventions (READ, Combine source `src/GoodnessOfFit.cc`): one unconstrained-r fit of the full NLL with constraints
(`:259-263`; r fixed with `--fixedSignalStrength`, `:86-87`); per `RooSimultaneous` category the statistic of
`EvaluateADDistance(cat_pdf, cat_data)` is stored in a per-channel `/F` branch named after the channel (`:105-119, :294-304`)
and `limit` = **sum** over channels (`:305`); in `EvaluateADDistance` (`:325-427`) every RooDataHist entry (zero-weight bins too) is
visited in observable order, the model CDF is `pdf.createCdf(..., ScanAllCdf())` at the bin's upper edge, the EDF is cumulative
weight / Σweight; KS = max|EDF−CDF|; AD = Σ s·(EDF−CDF)²/(CDF(1−CDF))·ΔCDF with the term set to 0 when CDF ≥ 1 (Demortier);
an all-empty channel sets its statistic to **−1**, which is then summed into `limit`. Masked channels are not skipped (no mask
logic in `runKSandAD`). Toys come from the generic `-t` machinery (not in this file).
combine-fit (`src/gof_extra.rs`): same per-channel formulas (`:302-347`), sum over channels (`:383-395`), empty channel → 0 and
flagged (deliberate deviation, file header `:4-12`), masked channels skipped (`:239-241`).
Independent transcription of Combine's formula: `ext2_diag_gofref.py`.
Cards `live/diag/inputs/gof/` (`g1` = one 6-bin channel with a mis-modelled slope; `g2` = 3 channels A/B/C; `g3` = A + low-count
channel L with empty bins; `g5` = one-bin channel O + A; `g6` = A, B + all-empty channel E; all with lnN + `autoMCStats 0`).
Combine transcript `live/diag/outputs/diag_cmb_gof.txt` (`text2workspace.py gN.txt -o gN.root; combine -M GoodnessOfFit gN.root --algo KS|AD -n .TAG [...]`);
combine-fit `outputs/diag_gof_combinefit.txt` (`combine-fit combine -M GoodnessOfFit gN.txt --algo KS|AD -n .TAG [...]`).
- **Formula** (deterministic; `--fixedSignalStrength 1 --freezeParameters allConstrainedNuisances` so the expectation is the nominal
  template): combine-fit equals the transcription of Combine's formula to every printed digit on g2/g3/g5, both algorithms
  (e.g. g2 KS 0.14631 = A 0.0835113 + B 0.0228991 + C 0.0398994; AD 12.2967; g3 AD L 0.48957). Real Combine on the same command:
  g2 KS 0.146200 (A 0.0834602, B 0.0229618, C 0.0397783), AD 12.2711; g3 KS 0.28863, AD 10.7398 (A 10.2502, L 0.489561).
  So Combine itself is 0.06–0.3% off its own formula in channels A/B/C and exact in L; the residual comes from Combine's numerical
  `createCdf` (`ScanAllCdf`) — mechanism not proven, but combine-fit's number is the formula's exact value.
- **Fitted** (default): g1 KS 0.0573864 (Combine) vs 0.0574361; AD 4.75496 vs 4.76581; g2 KS 0.109179 vs 0.109289, AD 5.8772 vs 5.89516;
  g3 KS 0.23363 vs 0.233627, AD 5.00877 vs 5.0196; `--fixedSignalStrength 1` g2 KS 0.11337 vs 0.113481, AD 7.22401 vs 7.24404.
  KS agrees to ≤0.1%, AD to 0.2–0.3% — the same size as Combine's own deviation from the exact formula above. Not a combine-fit defect.
- **One-bin channel** (`g5`, channel O has 1 bin): exact value of the channel is 0 (EDF = CDF = 1 at the only edge). combine-fit 0.
  Real Combine: KS **1.50797** (frozen: 1.53026) and AD **69.1891** (frozen: 73.2629) — i.e. Combine adds ≈1.45 / ≈64 for the one-bin
  channel. Combine bug (its CDF of a one-bin channel); combine-fit is right.
- **All-empty channel** (`g6`, E has no events): Combine sets it to −1 and sums it: KS −0.919517 (= 0.0805 − 1), AD 3.97074
  (= 4.97 − 1). combine-fit flags E "empty" and adds 0: KS 0.0804709, AD 4.98068. Deliberate, documented deviation (`gof_extra.rs:4-12`).
- **Masked channel** (`g2 --setParameters mask_C=1`): Combine still evaluates C on the hidden data and adds it (limit 0.118812,
  branch C = 0.0383399) — an unblinding path in Combine. combine-fit skips C: 0.08046.
- **`limit` tree**: Combine adds one float branch per channel (A, B, C …, `GoodnessOfFit.cc:117`); combine-fit's tree has only
  the standard branches (diag-7).
- **Toys** (g1, mis-modelled, AD obs 4.766): combine-fit `-t 1000 -s 11` p = 0.003 (3/1000; toy mean 0.642, median 0.468);
  `--toysFrequentist` p = 0.001; KS p = 0.008. Real Combine: see §3 (crash-tolerant batches; Combine segfaults intermittently in
  GoodnessOfFit under the emulated container, see §5).
- **Edge cases, combine-fit only** (`live/diag/inputs/gofedge/`): zero expected yield (sig = bkg = 0) in a bin with 3 events, and a
  template with a negative bin (bkg −3, sig 1, data 4): both stop with "run_gof_extra: observed-data fit produced non-finite NLL"
  (loud). Single bin: 0 (above). All-empty: flagged (above).

### 4.8 Mutation check (secondary)
Private copy `$R2/tracks/diag/cf-mut` (rsync of `cf-pristine`), removed the masked-bin branch
`else if model.channel_mask[b] { scale.sqrt() }` of `s_x` in `src/diagnostics.rs:726-727`, ran
`cargo test --offline -j 3 --test hardening_core`: **15 passed, 1 failed** — `ext13_masked_channel_invariance_and_chi2_exclusion`
panics at `tests/hardening_core.rs:523` ("EXT-13 leak in fit_b SR bin"). The test tier catches this mutation (RUN; `outputs/diag_mutation_hardening_core.txt`).

## 5. Not done
- Combine GoodnessOfFit segfaults intermittently in the emulated container ("*** Break *** segmentation violation", ~25–40% of
  invocations, retries succeed); toy comparison therefore uses 168 surviving Combine toys, not a single run. Measured under load
  (machine load ~94); I did not investigate the crash.
- Combine's 0.06–0.3% deviation from its own KS/AD formula is attributed to its numerical `createCdf`; mechanism not proven.
- KS/AD toy generation point (combine-fit: observed r̂; Combine: generic `-t` machinery) only compared empirically on one card; not
  read in Combine's toy code.
- Secondary not reached: REV-STAT-05 200-toys-per-point bracket lock-in; REV-STAT-06 (toy clamping, `saturated()` `constr`, asymmetric
  `param`) and REV-STAT-07 (Feldman-Cousins, `bin_z`) re-runs — the hardening_core test names (`rev_stat06_toy_sampling_resamples_within_bounds…`,
  `rev_stat07_feldman_cousins_negative_domain…`, `rev_stat07_6a_bin_z_finite…`) pass in the mutant run above, but I did not run Round 1's
  commands; REV-PHYS-01 (negative-integral template) and REV-PHYS-07 (`combine-cards` constr renaming, `turnoff=`, `r param`).
- `html-report`, `pulls`, `gof` (native), `postfit-shapes` have no `--mask`, so masked invariance could not be tested through them (§4.1).
- Combine's prop_binSR-frozen CR value 8.247 vs combine-fit 7.889 (§3) attributed to Combine toy noise, not re-run with another seed.
- Combine was not run on random linear cards (§4.3 uses a closed form instead).

## 6. Headline commands for spot-check
Run from `$R2/cf` with `B=/Users/derekgrove/Code/combine-fit/research/review/07_external_repro`, `R1=$R2/cf/research/review/06_external_repro`,
`CF=$PWD/target/release/combine-fit`, `export RAYON_NUM_THREADS=2`, and a scratch dir `S=$R2/tracks/diag/spot` (`mkdir -p $S`).
1. REV-STAT-02(a): `cd $R1/p0diag_inputs/a && $CF diagnostics bb.txt --out $S/a --no-plots >/dev/null && cat $S/a/fitDiagnosticsCSV.csv` → `ch 1 100 14.1421 100 8.16497 100 10.5214`
2. Frozen BB: `cd $R1/p0diag_inputs/a && $CF diagnostics bb.txt --out $S/af --no-plots --freeze-groups autoMCStats >/dev/null && cat $S/af/fitDiagnosticsCSV.csv` → `ch 1 100 10 100 7.07107 100 10.5214`
3. REV-STAT-02(b): `cd $R1/p0diag_inputs/b && $CF diagnostics count2poi.txt --model multiSignalModel --po 'map=.*/sigA:rA[1,0,10]' --po 'map=.*/sigB:rB[1,0,10]' --out $S/b --no-plots >/dev/null && python3 -c "import json;j=json.load(open('$S/b/diagnostics.json'));print(j['fit_s']['bins']['A']['total'][1],j['fit_s']['bins']['B']['total'][1])"` → `5.477225… 5.000000…`
4. EXT-13: `mkdir -p $S/c && cp $R1/p0diag_inputs/c/card.txt $S/c/ && cp $R1/p0diag_inputs/c/shapes_sr347_263.root $S/c/shapes.root && cd $S/c && $CF diagnostics card.txt --mask mask_SR=1 --out o --no-plots | grep MASKED` → `SR__b1 [MASKED] - 50.000 8.038 - -` (and `5.533` for SR__b2; same with `shapes_sr61_37.root`)
5. diag-1 (CCC range): `cd $S && $CF combine -M ChannelCompatibilityCheck $B/live/diag/inputs/ccc/ccc1f.txt -n .spot | grep -E "chB|Chi2"` → `chB  -0.5000 …` and `Chi2 compatibility = 9.8652` (real Combine: chB 0.0000, 9.11151 — `live/diag/outputs/diag_cmb_ccc.txt`)
6. diag-2 (group range syntax): `cd $S && $CF combine -M ChannelCompatibilityCheck $B/live/diag/inputs/ccc/ccc5f.txt --group ee=0,5 --group mm -n .spot2 | grep -E "^ee|Chi2"` → rows `ee_1`, `ee_2`, `Chi2 compatibility = 0.1038  (ndof = 2 …)` (Combine: groups ee, mm, 0.0644448)
7. KS/AD formula: `cd $B/live/diag/inputs/gof && $CF combine -M GoodnessOfFit g2.txt --algo AD --fixedSignalStrength 1 --freezeParameters allConstrainedNuisances -n .spot | grep Best` → `Best fit test statistic: 12.2967` (= `python3 $B/ext2_diag_gofref.py gof_shapes.root 1 A,B,C` with the venv python: `AD total=12.2967`; writes a ROOT file into that directory — delete `higgsCombine.spot*` afterwards)
8. diag-5: `cd $R1/p0diag_inputs/a && $CF postfit-shapes bb.txt --out $S/x.root --freeze prop_binch_bin0` → `combine-fit: unknown frozen parameter 'prop_binch_bin0'`

## 7. Cleanup
`$R2/bin/cmb2_clean.sh diag` output (my `/tmp/extreview2_diag` removed; remaining processes belong to other tracks / the owner):
```
[cmb2_clean] /tmp now:
catvec_test.root
extreview2_eng
extreview2_orch
hsperfdata_root
[cmb2_clean] live (non-zombie) processes:
    PID STAT     ELAPSED COMMAND
  67194 Ss         43:10 /usr/bin/bash -c mkdir -p /tmp/extreview2_eng && cd /cmssw/CMSSW_14_1_0_pre4/src && source /cvmfs/cms.cern.ch/cmsse
  67361 S          43:08 /usr/bin/coreutils --coreutils-prog-shebang=timeout /usr/bin/timeout -k 10 3000 nice -n 5 bash -c bash card1_cmd1.s
  67362 SN         43:08 /usr/bin/bash card1_cmd1.sh
  70407 RN         35:29 /cmssw/CMSSW_14_1_0_pre4/bin/el9_amd64_gcc12/combine -M MultiDimFit -m 120 -d ws_card1_opt.root --algo singles -P r
  79704 Ss         10:43 /usr/bin/bash -lc find / -name "*ModZ*" -o -name "*SumTwoExp*" -o -name "*FastVerticalInterpHistPdf*" -o -name "*Ro
  79840 S          10:41 /usr/bin/find / -name *ModZ* -o -name *SumTwoExp* -o -name *FastVerticalInterpHistPdf* -o -name *RooFFTConvPdf*
  79841 S          10:41 /usr/bin/coreutils --coreutils-prog-shebang=head /usr/bin/head -n 60
  80326 Ss         09:57 /usr/bin/bash -lc source /cvmfs/cms.cern.ch/cmsset_default.sh 2>/dev/null || true; cd /cmssw/CMSSW_14_1_0_pre4/src 
  80408 S          09:55 /usr/bin/find /cvmfs /usr /opt /cmssw -maxdepth 6 -name RooFFTConvPdf.h
  80409 S          09:55 /usr/bin/coreutils --coreutils-prog-shebang=head /usr/bin/head -n 10
  84135 S          00:00 /usr/bin/coreutils --coreutils-prog-shebang=cut /usr/bin/cut -c1-140
```
Host: no background jobs of this track remain (`pgrep -fl 'tracks/diag|cmb2.sh diag|extreview2_diag'` empty). Built nothing in `$R2/cf` (no examples added); mutant build lives in `$R2/tracks/diag/cf-mut` with its own target dir.

## Cross-track notes
- (T1/T6, fit quality) `combine-fit fit live/diag/inputs/gofedge/eN.txt` (a template bin of −3 makes the start point infeasible)
  prints "L-BFGS-B: 0 iterations, NLL inf … NLL is not finite" and then `r +1.0000 ± NaN`, **exit code 0** (RUN). The front-end
  GoF on the same card stops with "observed-data fit produced non-finite NLL".
- (T6, front end) GoodnessOfFit KS/AD toys are generated around the observed best fit including r̂ (`src/gof_extra.rs:547-555`,
  `base_params = obs_fit.point`), whereas the saturated path in the same file of the front end deliberately generates at the
  expected/default POI (`src/combine_cli.rs` comment "STAT-06.2c"). Only READ; the g1 toy comparison in §3 is the empirical check.
