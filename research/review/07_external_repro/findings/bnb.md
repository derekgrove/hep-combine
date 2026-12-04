# bnb — Discrete-profiling branch-and-bound soundness (EXT-01/02/10) and card tools   (audit target b58cd41; track T3 of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)

Status: COMPLETE. All paths: `$R2=/private/tmp/claude-501/s/838206675021/scratchpad/r2`,
bundle `B=/Users/derekgrove/Code/combine-fit/research/review/07_external_repro`.

Harness: `$R2/cf/examples/bnb_main.rs` (+ helpers `examples/bnb_lib/{common.rs,twoch.rs,base3.rs}`; copies in
`$B/ext2_bnb_*`). It calls ONLY the library's public `fit_discrete_with` / `profile_envelope_1d` (no copy of the
algorithm). Model builders are Round 1's (`ext_b3b_common.rs`, `ext_b3bnb_twoch.rs`, `tests/wave3_discrete.rs:458-601`)
with two additions to TwoCh: `mh_con`/`mh_con_mean` (Gaussian constraint on MH) and `b_bern=N` (category B candidates
[Bernstein-N (default), exp]). Build: `cd $R2/cf && cargo build --release --offline --example bnb_main`.

## 1. Part A verdicts
| ID | verdict | level | old (8c8e2ba) | new (b58cd41) | what was stressed |
|---|---|---|---|---|---|
| EXT-01 | **VERIFIED** (default path) | RUN | cx1: Auto→BnB winner [1,0,0,0,0,0,0] 23.524245 after 1/128; 115/128 invalid bounds; R1 campaign: 6/96 count-models wrong (+0.045…+0.548) | cx1: Auto→**Exhaustive** [0,…,0] 22.110735 (128/128); explicit BnB [0,…,0] 22.110735 after 2/128, no fallback. R1 campaign same seeds (360): BnB worse 0/96 count models, 0 models with an unsound prune, leaf fallback fired 0× | masked/unmasked gmN0/1/3/10, lnN, formula, nuis, twoslot, negpoi (R1 generator); partition by READ (§4.3) |
| EXT-02 | **PARTIAL** | RUN | cx2: BnB [0,0] 11.390020 after 1/4 (Exh [1,0] 6.964881); campaign: 2/26 trigger-B models wrong | cx2: BnB [1,0] 6.964881 after 2/4. R1 campaign: 0 unsound prunes in 360. **New targeted family (600 models): 5 models with a provably invalid bound / pruned better branch, all with a *constrained* shared MH** (bnb-1) | multistart: needle basins, constrained vs unconstrained shared parameter, incumbent in wrong basin |
| REV-STAT-03 (front end, `--rule Pmu`) | **PARTIAL** | RUN + COMBINE (R1 transcript `06_external_repro/live/outputs/stat03_pmu_combine.txt`, v10.3.1) | CL 0.95: 0.2508/0.5419/1.5611/2.8295/4.3144 vs Combine 0.2441/0.5428/1.5625/2.8316/4.3144; CL 0.9: 0.5674/**0.2277**/1.1609/2.3361/3.7256 vs Combine 0.5638/0.5662/1.1641/2.3349/3.7297 | **identical to R1**: CL 0.9 −1σ still 0.2277 vs Combine 0.5662 (band non-monotone, 2.5 % > 16 %), although the front end now prints "[quirk Q003] --rule Pmu negative quantile branch reproduces Combine". Native `limits --rule Pmu --blind`: −2σ = **0** at both CLs, −1σ 0.54189 (0.95) / 0.22765 (0.9), monotone (corrected rule). `outputs/bnb_revstat03.txt`. Parametric/discrete copies not run. |
| EXT-10 | **VERIFIED** | RUN | 27-combo: BnB free energy −543.2823 vs −544.4937, winner weight 0.53 vs 0.16, unlabelled; Auto→CD > 2048 silent | identical numbers, but result now carries `resolved_strategy`, `bma_is_exact=false` and a warning naming "3/27 combinations"; CoordDescent always warns (`is_heuristic=true`) | 4096-combination model (RUN, `outputs/bnb_ext10_4096combos.txt`): Auto → CoordDescent, `is_heuristic=true`, warning "Auto strategy resolved to heuristic CoordDescent for 4096 combinations (> 2048)…"; same winner 36.670277 as Exhaustive (4096/4096) and BnB (3/4096) |

### Secondary re-runs (incl. T2's)
Closing pass. Paths relative to `$R2/cf`; R1 = `research/review/06_external_repro`. Old = Round 1 (8c8e2ba), new = b58cd41.

| ID | verdict | level | old → new | command / evidence |
|---|---|---|---|---|
| REV-PHYS-02 (bin rule skips BR) | VERIFIED | RUN | ggH_0J_hgg at cHW=1: 10.000 → **8.1288**; cHB=1: 10.000 → **4.2084**; cHG=1: 12.056 → 11.8558 (= factorised ggH_hgg in all three) | `target/release/examples/bnb_p0physm_yields R1/p0physm_inputs/eft.txt STXStoSMEFTModel "verbose;preset=stage1_2_smeft" - cHW=1 cHB=1 cHG=1` → `outputs/bnb_sec_phys0205.txt` (harness = R1 `ext_p0physm_yields.rs`, unmodified) |
| REV-PHYS-02 (STXStoEFTModel alias) | VERIFIED | RUN | silently aliased to Warsaw preset → hard error "STXStoEFTModel (HEL basis …) is distinct from STXStoSMEFTModel … supply an explicit …" | same harness, model `STXStoEFTModel` |
| REV-PHYS-05 (VH weight) | VERIFIED | RUN | σZH/σWH weight 0.364 → **0.642** (from VH(κZ=2)=20.1468, WH(κZ=2)=9.2716: 1+3f = 2.1730, f = 0.391, f/(1−f) = 0.642; Combine table 0.642) | `… bnb_p0physm_yields R1/p0physm_inputs/vh.txt c7 verbose - kappa_Z=2 kappa_W=2` |
| REV-PHYS-05 (dead MH POI) | PARTIAL | RUN | `MH : +125.000 -5.000/+5.000` silent → same numbers, now preceded by "warning: c7: floating POI 'MH' … has no yield or BR dependence … fits will report a flat interval" and a flat-Hessian warning | `combine-fit combine -M MultiDimFit R1/p0physm_inputs/mh.txt -P c7 --PO higgsMassRange=120,130 --algo singles --parameters MH` |
| REV-PHYS-08.1 (density drift 0.667) | VERIFIED (READ) | READ | single-pass rate → two-pass: all placeholder bins fixed first, rates from the final sum, siblings rescaled | `src/transfer.rs:648-720` (`prepare_parametric_cells`); not run (R1 was hand arithmetic) |
| REV-PHYS-08.2 (stale cell_stats) | VERIFIED (READ) | READ | not touched → removed/frozen on converted cells, `bb[b]` recomputed | `src/transfer.rs:648-653` doc + body |
| REV-PHYS-09.1 (zeroth ridge to 0) | VERIFIED (READ) | READ | penalty on r_i → on (r_i − r_0), r_0 = 1 default, configurable | `src/unfolding.rs:28-30,309-310` |
| REV-PHYS-09.4 (`--allow-negative`) | VERIFIED (READ) | READ | CLI default false vs library true → CLI default true | `src/main.rs:2278-2290`, `src/unfolding.rs:87` |
| REV-STAT-03 parametric / discrete copies | not re-run | — | — | no parametric/discrete Pmu workspace prepared within budget; code at `src/parametric.rs:4344,4372`, `src/discrete.rs:3258,3295` mirrors the native rule (READ) |
| REV-STAT-06.1 (toy clamping) | VERIFIED (READ) | READ | `.clamp(lo,hi)` at 3 sites → `sample_within` rejection (10,000 tries, then clamp) | `src/model.rs:1441,1444,1469,1480,1490,2110-2125` |
| REV-STAT-06.2a (`saturated()` omits constr) | VERIFIED (READ) | READ | no `formula_constraints` term → handled | `src/combine_cli.rs:3907-3947` |
| REV-STAT-06.2b (asym param sampled symmetric) | VERIFIED (READ) | READ | `rng.normal(0, ½(σd+σu))` → `c.sample_gobs(..)` inside `within()` | `src/combine_cli.rs:4051,4298` |
| REV-STAT-07.1a (FC μ ≥ 0) | VERIFIED (READ) | READ | LhcFc forced lower bound 0 → LhcFc "respecting the model's physical domain"; `Lhc` (one-sided) keeps 0, as intended | `src/toys/test_stats.rs:180,204-206` |
| REV-STAT-07.1c (FC islands) | VERIFIED (READ) | READ | one peak, crossings outward → all runs with p ≥ α returned | `src/toys/feldman_cousins.rs:256-301` |
| REV-STAT-07.6a (`bin_z`) | VERIFIED | RUN | `bin_z(5,0,0)` = (0, NaN, NaN) → (16.69, 8.3e-63, 1.0); n=3,s=1, b=0.90…1.10: 0.972, 0.936, 0.978, 0.944, 0.909 (non-monotone) → 0.9984, 0.9730, 0.9474, 0.9216, 0.8957; 2,000-point scan b∈[0.05,10.05]: 0 monotonicity violations, 0 NaN | `target/release/examples/bnb_sec` (`examples/bnb_sec.rs`, copy `ext2_bnb_sec.rs`) → `outputs/bnb_sec_binz.txt` |
| REV-PHYS-01 (negative-integral template dropped) | VERIFIED (READ) | READ | silent zero → refused: `integral < 0 \|\| (integral == 0 && (rate != 0 \|\| nonzero bin))` | `src/shapes.rs:508-514`; not run (R1 was READ) |
| REV-PHYS-07.5 (`constr` args not renamed) | VERIFIED (READ) | READ | only `formulas` renamed → loop over `card.constrs` | `src/cards/nuisance_edit.rs:608` |
| REV-PHYS-07.7a (unanchored `turnoff=`) | VERIFIED (READ) | READ | `map=.*/(ggH):0` unanchored → anchored with `$` | `src/physics_model/builtin.rs:186-198` |
| REV-PHYS-07.7c (`r param` lo ≠ 0 rejected) | VERIFIED (READ) | READ | error when lo ≠ 0 → accepted | `src/datacard.rs:881` |
| REV-STAT-05 (HybridNew MLZ) | PARTIAL | RUN | `Significance: inf +/- 0` → `Significance: 2.27633 +/- 0.38833` (finite; value not cross-checked against Combine) | `cd R1/p0stat_inputs && combine-fit combine -M HybridNew sig13.txt --testStat MLZ -T 100` → `outputs/bnb_sec_stat05.txt`; 200-toy bracket lock-in not re-run |

### Mutation check of `tests/hardening_discrete.rs` (RUN, private copy `$R2/tracks/bnb/cf-mut`, rsync of `cf-pristine`)
Command in the copy: `RAYON_NUM_THREADS=3 cargo test --offline --release -j 4 --test hardening_discrete` (7 tests).
| mutation | edit | result |
|---|---|---|
| (i) multistart reduced to the nominal start | `src/discrete.rs:1685` early `return Ok(best)` after the first fit | **1 of 7 fails**: `ext02_counterexample_multimodal_floating_mh_exact_winner` (`tests/hardening_discrete.rs:563`). It fails only on its *no-warning* assertion: the leaf check fired ("lower-bound violation on default combo [0, 0] (lower_bound=15.576560 > achieved=11.390020 …); falling back to Exhaustive") and the winner stayed correct. 6 pass, incl. the 36-model property test. `outputs/bnb_mut_i.txt` |
| (ii) leaf check / Exhaustive fallback disabled | both violation tests (`:2137`, `:2212`) made always-false | **0 of 7 fail**; also `cargo test --lib discrete::` 3/3 pass. The fallback has **no test that depends on it** (with the multistart intact nothing in the suite triggers it). `outputs/bnb_mut_ii.txt` |
Reading: the tier detects loss of multistart (through the warning), but not loss of the safety net. A test with a known multistart miss (e.g. bnb-1's 8-combination model, where the fallback does *not* fire, or a model built to make it fire) would cover it.

## 2. New findings

### bnb-1 (P1) — BranchAndBound still prunes with an invalid bound when the multimodal sub-problem parameter is *constrained*
- **Where:** `src/discrete.rs:1749-1764` (1D screening is restricted to shared parameters that have **no** constraint:
  `if relaxed.constraints.iter().any(|c| c.index == p) { return false; }` at `:1757`), with `:1843-1883` (only three
  stratified starts; a constrained parameter is drawn from N(gobs, σ√k)) and the incumbent start `:1737-1747`.
- **Repro (8 combinations, every fit converged):**
  `cd $R2/cf && RAYON_NUM_THREADS=2 BNB_DETAIL=1 target/release/examples/bnb_main two mh_float=1 mh_init=115.23 siga=0.3 sigb=8 a_bumps=122.44:189,134.81:46,116.70:87 b_bumps=141.81:743,121.07:731 sa=168 sb=993 fa=0.13 fb=0.75 mh_con=10 mh_con_mean=129.74 n_a=2`
  → `outputs/bnb_new_cx3_detail.txt`:
  Exhaustive winner [0,0,1] pen_nll **98.462501** (8/8); BranchAndBound winner [1,1,0] **118.723461** after 4/8,
  `resolved=BranchAndBound`, **no warning**, Δ = **+20.26**. Combo [0,0,1] was pruned although a feasible point with
  98.4625 < incumbent exists, so its lower bound was > 118.72 (prune rule `:2190-2195`, `:2237-2243`): a proven invalid bound.
  Same model with MH *unconstrained* (`mh_con=0`) or a wide constraint (σ=30, 100): no invalid prune
  (`outputs/bnb_new_cx3_constraint_toggle.txt`).
- **Mechanism (diagnosis harness, `bnb_main relax 0,0,1 …`, `outputs/bnb_new_cx3_relax.txt`):** Σ_c R_c(θ*) = 96.962501 =
  full raw NLL (partition exact). The A-category relaxations have a deep basin at MH = 122.47 (22.45) that is missed from the
  nominal start (51.68, MH 114.0) and from the default-combination optimum used as incumbent hint (50.63, MH 129.0). With a
  constraint on MH the 1D MH grid is skipped, so only three random draws remain.
- **Targeted campaign** (`bnb_main needle 600 1`, `outputs/bnb_needle_1.txt`, 2–16 combinations, floating MH, 1–3 narrow
  bumps, optional MH constraint, Bernstein B candidates, optional counting channel): 600 models → 5 with a pruned branch
  whose *achieved* exhaustive value is below BnB's returned optimum (s25 +650.7, s120 +67.5, s154 +397.6, s181 +0.24,
  s377 +27.1) — **all 5 have `mh_con` set (5/373); 0 of the 227 unconstrained-MH models**. Leaf fallback fired in 21 models
  (always loud and correct).
- **Honest caveat:** this family is deliberately pathological. Multistart "truth" (`brute_force_truth`, 60 random starts per
  combination, `outputs/bnb_new_cx3_truth.txt`, `bnb_new_s120_truth.txt`) shows 16–23 basins per combination and global minima
  far below *Exhaustive's* values too (cx3: true best [1,1,0] 48.40 vs Exhaustive 98.46). So Exhaustive is not the truth here
  either; what is specific to BnB is that it **claims a proof** ("provably global", doc `:912-914`) on an invalid bound,
  silently. Not reachable on the default path (`Auto` never selects BnB, `:924-935`); needs `--strategy bnb`.
- **Smallest fix:** include constrained shared parameters in the 1D screening over [gobs − 5σ√k, gobs + 5σ√k] ∩ bounds (or drop
  the `:1757` exclusion); and, because no finite start set is complete, do not describe BnB as provably global — say "exact
  given globally solved sub-fits", and keep it opt-in.

### bnb-2 (P2) — BranchAndBound / CoordDescent leaves are warm-started from the incumbent and keep a converged *worse* local minimum
- **Where:** `src/discrete.rs:2202-2203` (`hint = st.best_point`) with `evaluate_combo` `:1075-1081` (cold retry only if the
  warm fit is *not converged*); CoordDescent the same (`:1387-1396`). Exhaustive fits every combination cold (`:1323`).
- **RUN:** R1 campaign (well-posed models): 1/360 — `twoslot:s326` BnB 17.079630 vs Exhaustive 16.741825 (+0.338), the
  winning combination *was* evaluated by BnB (no unsound prune) → leaf local minimum (`outputs/bnb_camp_2.txt`). Needle family:
  39/600 BnB-worse cases are of this kind (e.g. `… n_a=3 dfa=0.1 mh_con=0`: BnB evaluated 16/16 and returned 164.83 vs
  Exhaustive 103.72). Partition family (`bnb_part_1.txt`, well-posed models): 2/137, incl. `nuis:s132` +1.239
  (Exhaustive [1,2,1] 44.253494 vs BnB [1,0,1] 45.492343, no unsound prune). In the needle family BnB is also *better* than Exhaustive in 49/600, so this is "different local
  optimiser", not a bound defect; it means BnB ≠ Exhaustive even when nothing is pruned.
- **Smallest fix:** in the DFS leaf, also run the cold start (or the caller `start_hint`) and keep the lower of the two — the
  cost is ≤ 2× leaf fits, still far below exhaustive in the regime where BnB is used.

### bnb-3 (P1) — `prune-card --drop-zero-bkg` deletes `gmN 0` (data-driven, zero-count control region) backgrounds
- **Where:** `src/cards/tools.rs:224-233` (`should_drop = !is_signal && rate >= 0 && rate <= min_rate && bin_rem > 1`) — the
  card rate of a `gmN 0` cell is 0 by construction (α·N), but its yield is α·n with n a floating Gamma-constrained parameter;
  the cell is not structurally zero. The step then also removes the now-empty `gmN` row (`:405-415`).
- **Repro:** `bnb_inputs/prune_gmn0.txt` (1 bin, obs 3, sig 1, bkg 1, `ddbkg` rate 0 with `cr_stat gmN 0 - - 2.0`):
  `combine-fit prune-card bnb_inputs/prune_gmn0.txt --drop-zero-bkg --out pruned.txt` → "dropped 1 cells (1 processes) …
  dropped systematics: cr_stat". `combine-fit limits` before/after (`outputs/bnb_prune_gmn0.txt`): expected median
  **4.5445 → 3.404 (−25 %)**, band 2.1995/3.0486/4.5445/7.0315/10.581 → 1.4693/2.1469/3.404/5.5953/8.838, observed 6.2042 →
  6.0121 — anti-conservative. Combine on both cards: see §3.
- The tool does print the dropped process and systematic, so it is not fully silent, but the option is documented as dropping
  "zero-rate backgrounds" and a gmN-0 background is exactly the case where the zero is not real.
- **Smallest fix:** never drop a cell that carries a `gmN` (or any rate-modifying `rateParam`/shape) effect; drop only when
  rate ≤ min_rate *and* the cell has no gmN alpha.

### bnb-4 (P2) — `prune-card --out` to another directory breaks relative `shapes` paths; output 11× larger
- `src/main.rs:4951-4954` writes `format_datacard(&pruned)` without the path rebasing that `combine_cards.rs:185` implements.
  RUN: pruning the 1,786-bin card into `$R2/tracks/bnb/real/` then `combine-fit fit pruned.txt` →
  "TChiWZ_genHT50_SMS_30000_25000_shapes.root: I/O error: No such file or directory" (exit 1,
  `outputs/bnb_prune_real_fit_noroot.txt`). Works after symlinking the ROOT file.
- The written card is 148.5 MB vs 13.0 MB input (column padding to the widest bin name: 2.15 M characters per line) — 88 lines;
  JSON export 70 MB. Cosmetic but impractical for a 1,786-bin card.
- **Fix:** rebase relative shapes paths against `--out`'s directory (reuse `combine_cards.rs:185`); cap column padding.

### bnb-5 (P2, READ) — multistart can replace a deeper non-converged point by a shallower converged one
- `src/discrete.rs:1705-1708`: `if cand.converged { if !best.converged || cand.nll < best.nll { *best = cand; } }`. If an earlier
  start ended non-converged but *deeper* (kept deliberately by `:1709-1724` so that the bound becomes −∞), any later converged
  start replaces it regardless of its NLL, and the sub-fit is then reported converged at a value above a known feasible point —
  exactly the unsound case the guard was written to prevent. Not constructed by RUN (needs a non-converged deeper start
  followed by a converged shallower one); fix: `if cand.converged && (cand.nll < best.nll || (!best.converged && cand.nll <= best.nll + 1e-6))`.

### Observation (P2, READ) — scan-point warnings are not propagated
`profile_envelope_1d` builds `warnings` from `best_fit` only (`src/discrete.rs:2613`); a BnB leaf-fallback or a
CoordDescent heuristic warning raised at a scan point (`raw_results`) is dropped. `bma_is_exact` does aggregate them.

## 3. Oracle comparisons
| what | Combine / pyhf / closed form | combine-fit | outcome |
|---|---|---|---|
| gmN-0 card `prune_gmn0.txt`, AsymptoticLimits exp −2…+2σ / obs | COMBINE v10.3.1: 2.2024/3.0449/4.5469/7.0299/10.5874, obs 6.2114 | 2.1995/3.0486/4.5445/7.0315/10.581, obs 6.2042 | agree ≤ 0.2 % |
| same after `prune-card --drop-zero-bkg` | COMBINE: 1.4636/2.1466/**3.4062**/5.6058/8.8357, obs 6.0207 | 1.4693/2.1469/3.404/5.5953/8.838, obs 6.0121 | both tools: pruning moves the median −25 % → confirms bnb-3 (the dropped cell is not zero in Combine either) |
| `text2workspace.py` on pruned `prune_sem_pruned.txt` | exit 0; AsymptoticLimits median 2.0781 (orig card 2.0859) | 2.0809 (orig 2.0814) | pruned card parses in real Combine; shift from pruning 0.4 %/0.02 %, within Combine's limit root-finding tolerance |
| `--rule Pmu` CL 0.9 −1σ (count.txt) | COMBINE (R1 transcript) 0.5662 | front end 0.2277 | **mismatch persists** (REV-STAT-03) |

Transcripts: `live/bnb/outputs/prune_combine.txt` (script `live/bnb/scripts/run_prune.sh`, inputs `live/bnb/inputs/`).

## 4. Details

### 4.0 Re-runs of the Round 1 repros (RUN)
Commands (from `$R2/cf`, `RAYON_NUM_THREADS=2`):
- cx1: `target/release/examples/bnb_main two b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05` → `outputs/bnb_ext01_cx1.txt`
- cx2: `target/release/examples/bnb_main two mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34` → `outputs/bnb_ext02_cx2.txt`
- 27-combo BMA: `target/release/examples/bnb_main base3` → `outputs/bnb_ext10_base3.txt`
- campaign (R1 generator, seeds 1–360): `bnb_main camp mix 180 1`, `… camp mix 180 181` → `outputs/bnb_camp_{1,2}.txt`,
  analysis `python ext2_bnb_analyze_camp.py outputs/bnb_camp_1.txt outputs/bnb_camp_2.txt` → `outputs/bnb_camp_analysis.txt`.

| case | strategy | old (R1, 8c8e2ba) | new (b58cd41) |
|---|---|---|---|
| cx1 (128 combos) | Exhaustive | [0,0,0,0,0,0,0] 22.110735, 128/128 | same, 128/128, 2.7 s |
| cx1 | Auto | → BnB [1,0,0,0,0,0,0] 23.524245, 1/128, no warning | → **Exhaustive**, 22.110735, `resolved_strategy=Exhaustive`, `bma_is_exact=true` |
| cx1 | BranchAndBound | 23.524245, 1/128 | **22.110735, 2/128**, no fallback (bound valid), 0.16 s |
| cx1 | CoordDescent | — | 22.110735, 8/128, warning "heuristic local search" |
| cx2 (4 combos) | BranchAndBound | [0,0] 11.390020, 1/4 | **[1,0] 6.964881, 2/4** |
| 27-combo | BnB BMA | F = −543.2823, w_win 0.53, unlabelled | F = −543.2823, w_win 0.531, `bma_is_exact=false`, warning "computed over the 3/27 combinations … not exact" |
| 27-combo | Exhaustive / Auto BMA | F = −544.4937, w_win 0.16 | F = −544.4937, w_win 0.158, `bma_is_exact=true` |
| 27-combo | CoordDescent BMA | — | F = −544.0467 (11/27), `is_heuristic=true`, both warnings |

R1 campaign, same seeds, against the library (`outputs/bnb_camp_analysis.txt`):

| | R1 (old library) | new library |
|---|---|---|
| models | 360 | 360, 0 errors |
| `Auto` resolves to | BnB above 64 combos (57 models) | Exhaustive in 360/360 (all ≤ 256 combos); Auto value == Exhaustive value 360/360 |
| BnB worse than Exhaustive (> 1e-5) | 8 (6 trigger A, 2 trigger B) | **1** (`twoslot:s326`, +0.338, leaf local minimum — bnb-2, not a prune) |
| models with an unsound prune | 27 models with invalid bounds > 1e-4 | **0** (no unevaluated combination achieved a value below BnB's optimum) |
| count family (trigger A) BnB worse | 6/96 | 0/96 |
| leaf fallback fired | n/a | 0/360 |
| CoordDescent worse | 6 (max +1.47) | 9 (max +2.385), always flagged `is_heuristic` + warning |
| evaluated fraction / wall vs Exhaustive, 4–16 combos | 0.41 of fits, ×1.09 | 0.40, ×1.72 summed (median per model ×1.92) |
| 17–64 | ×0.90 | 0.28, ×0.73 (median ×0.64) |
| 65–256 | ×0.57 | 0.27, ×1.67 summed (median ×0.33; a few models with slow sub-fits dominate the sum) |

`profile_envelope_1d` on cx1 (61 points, `bnb_main profile`, `outputs/bnb_ext01_profile.txt`): Exhaustive, Auto and
BranchAndBound all give r̂ = −0.82701, pen 22.110735, 68 % (−1.03220, −0.61971), 95 % (−1.22717, −0.41872) — R1 had
r̂ = −0.71840 under Auto/BnB. BnB scan warns that BMA / `bma_delta_2nll` is subset-based; wall 262 s / 222 s / 12 s (under load).
Thread-count determinism (`outputs/bnb_determinism.txt`): cx1 and cx3 give identical winners, values and evaluated counts with
RAYON_NUM_THREADS=1 and 3 (twice each).

Timing caveat: the two campaign halves and the needle campaign ran concurrently (2 rayon threads each) on a shared machine,
so wall-time ratios are indicative only. "Fits performed" is not observable through the public API (relaxation sub-fits are
internal); I report evaluated combinations instead.

### 4.1 What changed (READ, `src/discrete.rs` at b58cd41)
- `EnvelopeStrategy::resolve` (`:924-935`): `Auto` → `Exhaustive` for ≤ 2048 combinations, else `CoordDescent`.
  **`Auto` never selects BranchAndBound any more**; BnB is reachable only with explicit `--strategy bnb`.
- `DiscreteFitResult` gained `resolved_strategy`, `is_heuristic`, `bma_is_exact`, `warnings` (`:967-979`); a heuristic
  `CoordDescent` (Auto > 2048 or explicit) always pushes a warning (`:1192-1207`); non-exhaustive BMA pushes a warning
  (`:1281-1285`).
- Relaxations: `build_single_channel_relaxation` keeps only the target channel (`:1533`); masked templates with private
  terms get one stand-alone relaxation (`:1939-1979`); orphan global constraints added analytically (`:1637-1663`).
- Sub-fits: `fit_relaxation_multistart` (`:1675-1886`): nominal start, caller hint, incumbent (default-combo optimum),
  17-point 1D grid on up to 4 *shared, unconstrained, bounded, non-POI* parameters (best 3 grid points refit), 3
  stratified starts (seed = splitmix of channel/option index; deterministic).
- Margin `bnb_prune_margin` (`:59-80`): max(50·n_sub·tol, 1e-4, 1e-3·tol·max(1,|lb|,|ref|)) — prune only if
  lb − margin > incumbent.
- Leaf check on the default combo before DFS (`:2120-2148`) and on every evaluated leaf (`:2204-2216`) → full
  Exhaustive rerun with warning, `resolved_strategy = Exhaustive`.

### 4.2 Card tools (Part B.4)
- **Rebinning (RUN, `examples/bnb_tools.rs` → `outputs/bnb_rebin_props.txt`):** 20,000 random histograms (1–40 bins,
  non-uniform edges, 10 % zero and 10 % negative bins, random min_yield/max_rel_err/min_bins, all three directions): total
  count and Σw² conserved to ≤ 1e-12 relative, merged-bin Σw² = sum of members (errors add in quadrature), edges contiguous,
  stops only when all bins pass or `min_bins` is reached, `apply_rebin_map` reproduces the result (7,549 differ by rounding
  only). 0 failures. Observation (P2): `apply_rebin_map` does not check that the template's edges match the map's source
  binning — map [0,0,0] applied to edges [0,5,6,100] silently returns one bin [0,100]. There is **no card-level rebin**
  (no CLI, no function that applies one map to data + every process + every Up/Down template), so "consistent application"
  is entirely the caller's job; the API is histogram-level only (Rust + Python `bindings/python/src/lib.rs:833`).
- **Pruning semantics (RUN, `bnb_inputs/prune_sem.txt` → `outputs/bnb_prune_sem.txt`):** threshold is per entry on
  max(|κ_up−1|,|κ_down−1|) < 0.005: dropped 1.004, 0.996, 0.996/1.003 and a *coherent* 0.4 % effect on all four cells incl.
  signal; kept 0.995 (edge, not <) and 0.990/1.004. `group` membership updated (`grp = lumi`). gmN rows untouched. Report
  lists dropped *rows* but not per-entry details in the CLI summary (JSON/`PruneReport.dropped_entries` has them).
- **Real 1,786-bin card (RUN):** `prune-card` default → 437,063 lnN entries and 23 systematics removed, kmax 88 → 65
  (`outputs/bnb_prune_real.txt`). `fit`: r = 0 ± 0.4398 → 0 ± 0.4400 (`bnb_prune_real_fit_{orig,pruned}.txt`).
  `limits --blind` (Asimov card): expected 0.47803/0.64067/**0.89844**/1.2695/1.7219 → 0.47823/0.64092/**0.89872**/1.2697/1.7218
  (median +0.03 %; `bnb_prune_real_limits_{orig,pruned}.txt`, wall 6:44 → 3:23 under load). So at the default `--min-lnn 0.005`
  pruning is harmless on this card. The output-path and size problems are bnb-4.

## 5. Not done
- Secondary: REV-PHYS-02/05/08/09 not reached; REV-STAT-03 parametric and discrete copies not run (front end and native only);
  mutation check: done in the closing pass (§1).
- Closing pass, not re-run: REV-STAT-03 parametric/discrete copies; REV-STAT-05 200-toys-per-point bracket lock-in; REV-PHYS-01,
  -07.5/.7a/.7c, -08, -09, STAT-06/07.1 are READ-only re-checks (Round 1 evidence for them was READ as well).
- Relaxation sub-fit counts ("fits performed") are not observable through the public API; evaluated combinations reported instead.
- Wall times were **measured under heavy load** (up to three of my processes + five other tracks); not re-timed in isolation.
- Partition campaign `part` stopped at 137/300 models to reduce load (`outputs/bnb_part_1.txt`): 0 unsound prunes, 0 fallbacks,
  2 BnB-worse (leaf local minima, bnb-2) over gmN 0/1/2/3/10, nominal & pulled lnN, lnN shared with parametric `lumi`, a gmN
  parameter shared by two templates, orphan constraints, a formula constraint spanning template and parametric parameters,
  masked in 104 templates. No hybrid card with binned *shape* templates + autoMCStats inside a discrete model was built.
- bnb-5 is READ only (not constructed).
- A bnb-1 instance on a non-pathological model (where Exhaustive equals the multistart truth) was not found; every instance
  found is in the needle family where full fits are also multimodal.
- `prune-card` on a card with `nuisance edit` lines and on rateParam formulas referencing a fully pruned lnN: not tested.

## 6. Headline commands for spot-check
All from `$R2/cf`, binaries already built.
1. `RAYON_NUM_THREADS=3 target/release/examples/bnb_main two b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05 | grep -E "^(BranchAndBound|Auto)"`
   → `BranchAndBound : winner [0,0,0,0,0,0,0] pen_nll = 22.110735 evaluated 2/128 …` and `Auto … evaluated 128/128 resolved=Exhaustive`
2. `RAYON_NUM_THREADS=3 target/release/examples/bnb_main two mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34 | grep ^Branch`
   → `winner [1,0] pen_nll = 6.964881 evaluated 2/4`
3. bnb-1: `RAYON_NUM_THREADS=3 target/release/examples/bnb_main two mh_float=1 mh_init=115.23 siga=0.3 sigb=8 a_bumps=122.44:189,134.81:46,116.70:87 b_bumps=141.81:743,121.07:731 sa=168 sb=993 fa=0.13 fb=0.75 mh_con=10 mh_con_mean=129.74 n_a=2 | grep -E "^(Exhaustive|BranchAndBound)"`
   → Exhaustive `[0,0,1] pen_nll = 98.462501`; BranchAndBound `[1,1,0] pen_nll = 118.723461 evaluated 4/8 … fallback=false unsound_prunes=1 (max 20.2610)`
4. same with `mh_con=0` appended → no `unsound_prunes` (BnB 115.821117 evaluated 8/8)
5. `RAYON_NUM_THREADS=3 target/release/examples/bnb_main base3 | grep -E "^(Exhaustive|BranchAndBound)"` → free_energy −544.4937 / −543.2823, `bma_exact=false` for BnB
6. bnb-3: `cd $B/bnb_inputs && $R2/cf/target/release/combine-fit prune-card prune_gmn0.txt --drop-zero-bkg --out /tmp/p.txt && $R2/cf/target/release/combine-fit limits /tmp/p.txt | grep expected`
   → `expected: exp-2 1.4693, exp-1 2.1469, exp0 3.404, …` (original card: `exp0 4.5445`)
7. `target/release/examples/bnb_tools | head -2` → `checked 20000 random histograms: ok 20000, failures 0`
8. REV-STAT-03: `target/release/combine-fit combine -M AsymptoticLimits research/review/06_external_repro/live/inputs/count.txt --run blind --rule Pmu --cl 0.9 2>/dev/null | grep 16.0` → `Expected 16.0%: r < 0.2277` (Combine 0.5662)

## 7. Cleanup
`$R2/bin/cmb2_clean.sh bnb` (run after my last Combine command):
```
[cmb2_clean] /tmp now:
catvec_test.root  extreview2_diag  extreview2_eng  extreview2_front  extreview2_interop  extreview2_pdf  hsperfdata_root
[cmb2_clean] live (non-zombie) processes: (only other tracks' eng/pdf/diag jobs; none of bnb)
```
`/tmp/extreview2_bnb` removed. Host: `pgrep -fl "bnb_main|combine-fit"` → nothing of mine running. Harness sources remain in
`$R2/cf/examples/bnb_main.rs`, `bnb_tools.rs`, `bnb_lib/` (copies in the bundle as `ext2_bnb_*`). Large scratch outputs (pruned
148 MB card) stay in `$R2/tracks/bnb/real/` only.
