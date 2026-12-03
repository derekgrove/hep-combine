# b3bnb — BranchAndBound soundness audit (completion)

Source tree: `<scratch>/snap` = main@8c8e2ba (v0.6.0). Harness: `ext_b3bnb_main.rs` (+ `ext_b3bnb_twoch.rs`, a pub copy of the
TwoCh builder in `ext_b3a_audit.rs:893-1141`), uses the verbatim helper copies in `ext_b3b_common.rs`.
Build: `cd $SNAP && cargo build --release --no-default-features --offline --example ext_b3bnb_main`. All runs with `RAYON_NUM_THREADS=2`.

## Step 1 — Penalty consistency under `fixed` / constant parameters

**Level:** RUN + READ. Command: `ext_b3bnb_main penalty` → `outputs/b3bnb_step1_penalty.txt`.

**Verdict: CONSISTENT (no bound defect).** The bound penalty and the full-objective penalty are always identical, because
both call the same function with the same mask: the bound uses `model.slots[s].penalty_for(c, &mask)` with
`mask = model.constant_mask()` (`src/discrete.rs:1531,1570`), and `materialize` uses `slot.penalty_for(cand_idx, &mask)`
with the same `self.constant_mask()` (`src/discrete.rs:420,470`). `penalty_for` → `effective_n_params` →
`pdf.n_free_shape_params(Some(constant_mask))` (`src/discrete.rs:183-195`, `src/pdfs/mod.rs:831-840`). Neither looks at the
caller's `fixed` list. So the bound stays sound under `fixed`, but **both** over-count the penalty for a parameter frozen
through `fixed`.

Model: 3 binned categories, candidates {Exp, Bern3}, {Pow, Bern2}, {Exp, Laurent3} (`penalty()` in the harness). Per-combination
results (all 8 combinations in the output):

| case | combo [1,0,1] bound pen | materialize pen | floating shape params in the actual fit ×0.5 | max(bound − achieved) | Exh / BnB winner |
|---|---|---|---|---|---|
| as built | 3.00 | 3.00 | 3.00 | −0.533 | [1,1,0] / [1,1,0] |
| `b2_c0_k1`, `la2_c2_k1` frozen via `fixed` | 3.00 | 3.00 | **2.00** | −0.533 | [0,1,0] / [0,1,0] |
| same two params put in `base.constant` | 2.00 | 2.00 | 2.00 | −0.533 | [1,1,0] / [1,1,0] |

All 24 rows give `equal=true`. The replica matches the library in every case. The bound is valid in all three
(max(bound − achieved) < 0).

**Secondary defect (fidelity, not soundness).** If a shape parameter is frozen through `fixed` (for example
`--freezeParameters` or a scan point), it still costs c = 0.5 in the penalty. If it is made constant in the model, it costs
nothing. The two ways of freezing the same parameter therefore give different penalised NLLs, and here different winners
([0,1,0] versus [1,1,0]), although the fitted data are identical. I did not check whether Combine counts only floating
parameters at evaluation time: Combine's source is not available offline. The asymmetry inside combine-fit holds either way.
**Smallest fix:** in `evaluate_combo` (`src/discrete.rs:1016`) and the bound loop (`:1568-1571`), build the mask as
`constant_mask()` OR (name ∈ `fixed`), and pass that same mask to both. Changing only one is not safe: if only
`evaluate_combo` lowers its penalty, the bound's penalty exceeds the real one and the bound becomes unsound.

## Campaign used by steps 2, 3, 4 and 6

Command: `RAYON_NUM_THREADS=2 ext_b3bnb_main camp mix 180 1` and `... camp mix 180 181` (seeds 1-360, two processes, about 6 min
in total). Output: `outputs/b3bnb_camp_{1,2}.txt`. Analysis: `ext_b3bnb_analyze.py` and `ext_b3bnb_analyze_extra.py` →
`outputs/b3bnb_analysis.txt` and `outputs/b3bnb_analysis_extra.txt`.

Each model has 2-4 binned categories (15-30 bins) with 2-4 candidates each, so 4-256 combinations. The family is drawn
uniformly from: `plain`; `nuis` (shared lumi with Gaussian σ ∈ {0.03, 0.3, 1, 3}, pulled 0.5-3 κ in the same or opposite
direction, plus a JES mean shift half the time); `count` (×2 weight: a datacard counting channel with
gmN0/gmN1/gmN3/gmN10/lnN, masked 30 % of the time = trigger A); `negpoi` (POI ranges (−5,5), (−10,10), (−2,3); linear,
quadratic or interference yields; deficits); `formula` (rateParam-style `add_formula_constraint` on the shared lumi
parameter, or a ratio constraint `nbkg_c0 − R·nbkg_c1` across two channels); `twoslot` (two discrete slots on one channel);
`hard` (adds SumExp2 and GausBkg candidates). In 20 % of models `r` is fixed.

For each model the harness runs the library's Exhaustive, BranchAndBound and CoordDescent through `fit_discrete_with`, and
the guarded replica in five configurations.

- **Replica fidelity:** with no guards, the replica gives the same number of evaluations and the same winner value as the
  library in 360/360 models.
- **Invalid bound:** some combination k where the library's leaf bound L(k) exceeds the penalised NLL that Exhaustive
  *achieved* for k. An achieved value is an upper bound on that combination's minimum, so L(k) above it is a proven violation.
- **Trigger A:** the model contains the counting channel.
- **Trigger B:** an 8-start multistart of a relaxation sub-fit finds a value more than 1e-4 below the library's sub-fit.

## Step 2 — Other suspected holes

**Level:** RUN (campaign plus `dump`) and READ.

**Verdict: no new hole.** Every invalid bound in 360 models is explained by A or B. Per family (`outputs/b3bnb_analysis.txt`):

| family | n | models with an invalid bound | B detected | BnB worse than Exh |
|---|---|---|---|---|
| nuis (strong shared pull) | 39 | 0 | 8 | 0 |
| formula (rateParam-style, shared or cross-channel) | 41 | 0 | 0 | 0 |
| negpoi (negative or bounded POI, interference) | 56 | 0 | 0 | 0 |
| hard (badly scaled or multimodal candidates) | 43 | 0 | 0 | 0 |
| plain | 36 | 0 | 0 | 0 |
| twoslot (two slots on one channel) | 49 | 4 | 18 | 2 |
| count (trigger A) | 96 | 24 | 0 | 6 |

Two `twoslot` models (s84, s268) have invalid bounds but were not flagged B by the 8 random starts.
`ext_b3bnb_main dump mix 268` and `dump mix 84` (`outputs/b3bnb_dump_twoslot.txt`) evaluate every relaxation at the full-fit
optimum θ* of each violating combination:

- Σ_c R_c(θ*) equals F(θ*) to machine precision (diff = +0.000e0). So the decomposition is exact.
- Re-fitting the relaxations from θ* gives a lower minimum than the library's sub-fit, so these are also B. Example: s268
  channel 2, cold-start 17.32995 versus 17.28777 from θ*. With these sub-fits the bound equals the achieved value
  (44.696618), which makes it valid.

Read-level reasons for each suspect:

- **Shared nuisance with a strong pull: sound.** Each base Gaussian constraint is split as σ→σ√k over the k channels that can
  reference it (`src/discrete.rs:1351-1366,1444-1455`). k is counted over the union of *all* candidates, so the weights sum
  to at most 1. Base constraints are pure ½z² with no normalisation term (`src/model.rs:205-209`), so they are ≥ 0, and
  dropping or down-weighting one can only lower the bound. Separability then gives Σ min ≤ min Σ.
- **Formula (rateParam) constraints: sound.** ½(f/σ)² ≥ 0. A constraint is kept only in channels that contain *all* its
  arguments (`:1373`), with the same √k split (`:1376-1378`). A cross-channel ratio constraint is dropped everywhere, which
  loosens the bound but keeps it valid. Base-level constraints only; constraints inside a masked template are trigger A.
- **Negative or bounded POI: sound** apart from B. Bounds and yield expressions are identical in the relaxation and in the
  full model.
- **Two slots on one channel:** handled as a joint local product (`:1547-1564`), falling back to Exhaustive above 64 local
  combinations. Sound apart from B, and B is frequent here: 18 of 49 models, because a two-component background is
  multimodal.
- **Two channels sharing one discrete index: cannot be expressed.** `validate_slots` rejects a duplicate `index_name`
  (`src/discrete.rs:718-722`), and the workspace compiler emits one slot per RooMultiPdf named after its category
  (`src/workspace/compile.rs:2966-2973`). A workspace in which two RooMultiPdfs share one category would therefore fail at
  `DiscreteModel::new` rather than search the wrong space. NOT RUN, because I had no such workspace.
- **Non-converged sub-fit (bound = −∞): sound.** It sorts first and makes `min_lb` and `suffix_min` equal −∞. Every prune
  test requires `is_finite()` (`:1671,1692`), so nothing under that group is pruned. Only pruning efficiency is lost.
  A non-converged fixed-channel relaxation falls back to Exhaustive (`:1515-1517`). READ only: I did not count −∞
  options in the campaign.
- **Two different defects can make BnB worse.** One is an invalid prune (A, or B in a relaxation). The other is a
  warm-started *leaf* fit landing in a worse local minimum than Exhaustive's cold start. Example: `twoslot:s164` has the same
  winning combination, but BnB's value is +0.0198 worse.

## Step 3 — Differential campaign: Exhaustive vs BranchAndBound vs CoordDescent (360 models)

**Level:** RUN. **Verdict:** in 360 models BranchAndBound was never worse than Exhaustive without A or B. With A it is worse in
6/96 models (6.3 %); with B in 2/26.

Penalised-NLL gaps are relative to Exhaustive; "worse" or "better" means a gap above 1e-5.

| triggers | n | BnB worse / better | BnB gap where nonzero | CD worse / better | CD gap where nonzero | models with ≥1 invalid bound |
|---|---|---|---|---|---|---|
| none | 238 | 0 / 0 | — | 4 / 2 | −0.68 … +1.47 (median +0.20) | 2: s190 is 1.9e-6 above the achieved value, below the 1e-4 prune margin; s268 is 0.042 above, a B case found only by starting from θ* (step 2) |
| A only | 96 | 6 / 0 | +0.045 … +0.548 (median +0.22) | 0 / 0 | — | 24 |
| B only | 26 | 2 / 2 | −0.114 … +0.290 | 2 / 4 | −0.205 … +0.190 | 2 |
| A and B | 0 | — | — | — | — | — |
| all | 360 | 8 / 2 | median +0.149, p90 +0.450, max +0.548 | 6 / 6 | max +1.47 | 28 (27 above 1e-4) |

- The winning combination differs from Exhaustive's in 15 models for BnB and 18 for CD. The rest of these are ties within
  1e-5 or cases where BnB or CD is better.
- An invalid bound does not always change the winner: 20 of the 27 models with a violation above 1e-4 still get
  Exhaustive's value.
- All 6 A failures evaluated exactly **1** combination and pruned the rest (`outputs/b3bnb_analysis_extra.txt`). The
  library reported this as a normal result.
- Three failing models have more than 64 combinations: count:s133 (108), count:s330 (144), twoslot:s164 (144). That is the
  range where `Auto` picks BranchAndBound (`src/discrete.rs:892-902`). In this campaign 3/57 such models (5 %) get a worse
  result from `Auto`.
- CoordDescent fails only in twoslot models (6 cases, up to +1.47). That is the expected weakness of a local search, not a
  bound defect.

## Step 4 — Guards (in the replica)

**Level:** RUN. Code: `Guards`, `relax_fit` and `bnb_guarded` in `ext_b3bnb_main.rs`. A failing case is BnB(lib) > Exh + 1e-5:
8 cases, 6 caused by A and 2 by B.

- **(a) Assert.** `bound ≤ achieved + 1e-4` at every leaf; if it fails, fall back to Exhaustive.
- **(b) Drop non-target channels from each relaxation.** My first version simply dropped them. That was **itself unsound**:
  for a base-masked gmN10 channel the private term v − g·ln v has a negative minimum (−13), so dropping it raises the bound.
  It produced 18/18 and 36/36 invalid bounds in count:s9 and count:s222 (both gmN10, masked), where the library's own bound
  was valid. Evidence: the aborted first run, 87 models, `outputs/b3bnb_camp_firstrun_naive_drop.txt`, column `b:pen,inval`.
  The correct version, used below, keeps a masked template's private terms in exactly **one** stand-alone relaxation, with
  only the private-term parameters floating. The same reasoning bounds the library: it counts every template private term
  G times (G = number of discrete-channel groups) plus once more in the template's own relaxation when it is unmasked. With gmN g ≥ 3 the minimum is negative and the over-count is harmless; with g ∈ {1,2} or a pulled lnN it
  inflates the bound.
- **(c) Multistart.** Each sub-fit gets 3 extra random starts.

| guard | catches failing | new failures | fits (sub + leaf) vs library BnB | wall time vs library BnB | other |
|---|---|---|---|---|---|
| (a) assert + fallback | 6/8 (all A) | 0 | ×1.12 | ×1.05 | fired in 22 models, every one with an invalid evaluated leaf |
| (b) one copy of each private term | 6/8 (all A) | 0 | ×0.97 | ×0.98 | models with an invalid bound: 28 → 4 |
| (c) 3-start multistart | 2/8 (both B) | 0 | ×2.21 | ×1.01 | invalid bounds unchanged (28): it does not touch A |
| (a)+(b)+(c) | **8/8** | 0 | ×2.20 | ×0.96 | 4 models keep invalid bounds that nothing hits; (a) never fires |

- Guard (a) cannot see a violation on a combination it never evaluates. That is why it misses both B cases. It catches A
  because A inflates *every* bound, including the first leaf's.
- Guard (c) is cheap in wall time: a relaxation is a single-channel fit. It is not complete, though. In s268, 3 or even 8
  random starts miss the deeper sub-fit basin that a start from θ* finds (step 2).
- **Smallest fix:**
  - A: in `build_single_channel_relaxation` (`src/discrete.rs:1342-1345`), do not carry the non-target `BinnedTemplate`
    channels. Instead give each template's private constraints exactly one relaxation: its own relaxation when it is
    unmasked, or a stand-alone masked one when the base masks it.
  - B: keep the `bound ≤ achieved` check at each leaf (`:1677-1685`) with fallback to Exhaustive, and add multistart.

## Step 6 — Cost where the bound is valid

**Level:** RUN. These are the 332 models with no violation above 1e-6 (`outputs/b3bnb_analysis.txt`, last block).
Wall times are summed over the models in each row and use `RAYON_NUM_THREADS=2`.

| combinations | n | full fits Exh → BnB | single-channel sub-fits BnB also pays | wall Exh → BnB (sum) | BnB faster in | median per-model t_BnB/t_Exh | CoordDescent wall |
|---|---|---|---|---|---|---|---|
| 4-16 | 139 | 1440 → 589 (−59 %) | 922 | 3.5 s → 3.8 s (×1.09) | 103/139 | 0.60 | 3.5 s |
| 17-64 | 141 | 4957 → 1733 (−65 %) | 1436 | 41.2 s → 37.0 s (×0.90) | 110/141 | 0.35 | 10.4 s |
| 65-256 | 52 | 6204 → 1995 (−68 %) | 715 | 67.7 s → 38.6 s (×0.57) | 48/52 | 0.25 | 8.5 s |

- BranchAndBound saves about 60-70 % of the full fits. The sub-fits are not free: below 64 combinations the summed wall
  time is roughly equal to Exhaustive (×0.9-1.1), because a few models with slow leaf fits dominate. Per model the median
  speed-up is 1.7-4×.
- In the range where `Auto` uses it (65-256 here), BnB takes 0.57× Exhaustive's summed time, while CoordDescent takes 0.13×.

## Step 5 — `profile_envelope_1d` on counterexample A

**Level:** RUN. Command: `RAYON_NUM_THREADS=2 ext_b3bnb_main profile`. Model: TwoCh `b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05`,
128 combinations; scan r ∈ [−3, 3] in steps of 0.1 (61 points). Output: `outputs/b3bnb_step5_profile.txt`.

**Verdict: the reported best fit is wrong; the intervals are almost unaffected.**

| strategy | best-fit r | best-fit penalised NLL | best combination | evaluations in the global fit | 68 % interval | 95 % interval | wall |
|---|---|---|---|---|---|---|---|
| Exhaustive | **−0.82701** | 22.110735 | [0,0,0,0,0,0,0] | 128 | (−1.03220, −0.61971) | (−1.22717, −0.41872) | 104.5 s |
| Auto (→ BranchAndBound) | **−0.71840** | 23.524245 | [1,0,0,0,0,0,0] | 1 | (−1.03394, −0.61793) | (−1.22805, −0.41780) | 3.3 s |
| BranchAndBound | −0.71840 | 23.524245 | [1,0,0,0,0,0,0] | 1 | same as Auto | same as Auto | 3.2 s |

- The best-fit value is off by +0.109 in r, about 0.53 of the 68 % half-width (0.206). The best-fit penalised NLL is
  1.41 too high.
- The 68 % and 95 % endpoints move by at most 0.0018.
- The Δ2NLL curves agree up to a constant offset of −0.017 at every printed point, and the winner at every printed scan
  point matches Exhaustive's (the output lists every fifth point). So the fixed-r fits at those points select the
  same winners; I did not check the rest.
- Mechanism (READ, `src/discrete.rs:1857-1925`): `min_pen_nll` is the minimum over the wrong global fit and the scan points.
  The scan's best point sits about 0.0085 above Exhaustive's true minimum, which shifts the curve by the constant.
- The "polish" step (`:1894-1910`) re-runs the global fit from the deepest scan point with the same strategy. It did not
  correct the best fit: the reported best fit is still [1,0,0,0,0,0,0] at 23.52. I infer that the polished BnB fit was also
  wrong or not lower; I did not instrument it.
- So with A present, a user reading `best_fit` from a profile scan gets a wrong central value, and its winning
  combination, while the interval looks right.

**Smallest fix:** same as step 4 (the A fix), plus making `best_fit` consistent with the curve: if any scan point is below
it, replace `best_fit`, not only when the re-polished fit is lower.

## Not done

- Combine's own penalty counting under `--freezeParameters` (step 1) is not verified: no Combine source or binary was
  available offline.
- I did not test a workspace in which two RooMultiPdfs share one category (step 2). This is READ only: such a model is
  rejected by `validate_slots`.
- I did not count non-converged (−∞) relaxation options in the campaign. That item is READ only.
- The campaign has no unbinned channels, no models above 256 combinations, and no model with A and B together (the
  generator never produced one). The Auto range is covered only up to 256 combinations (57 models).
- The guards are tested only in the replica, not patched into the library. Guard (a)'s fallback reuses the already computed
  Exhaustive result, so its cost is modelled (+ all combinations), not timed separately.
- B detection uses 8 random starts. The `dump` check from θ* was run on only 2 models, s84 and s268. Other undetected B cases
  may exist among the trigger-free models; none of those models failed.
- The full-fit leaf local-minimum issue (`twoslot:s164`) was not investigated further.
