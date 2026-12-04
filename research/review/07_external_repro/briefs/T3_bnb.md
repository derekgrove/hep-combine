# Track T3 `bnb` — discrete profiling soundness (Part A.3) and card tools (Part B.4)

Read `00_GROUND_RULES.md` first. Then: Round 1 report §7.3 in full, §2.3 (`REV-STAT-03`, `REV-PHYS-02`,
`REV-PHYS-05`), §2.4; Round 1 `findings/b3bnb.md`, `findings/p0physm.md`, `findings/sweepbugs.md`. Then
`git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/discrete.rs` (1,311 changed lines) and
`tests/hardening_discrete.rs` (1,600 lines: read what it covers so that you test what it does not).

## Primary 1 — `EXT-01`, `EXT-02`, `EXT-10`: is branch-and-bound sound now? (Part A.3)

Round 1 harnesses: `ext_b3a_audit.rs`, `ext_b3bnb_main.rs`, `ext_b3bnb_twoch.rs`, `ext_b3bnb_analyze*.py`;
outputs `outputs/b3bnb_*`, `outputs/bnb_*`. Important: the Round 1 campaign tested the proposed guards
(a) leaf assertion with exhaustive fallback, (b) private terms counted once, (c) multi-start sub-fits **in a
harness copy of the algorithm**. You must now run the campaign against the **library's**
`src/discrete.rs` (`build_single_channel_relaxation` ~:1522, `fit_relaxation_multistart` ~:1675, the bound
assembly ~:1896, strategy resolution, leaf fallback), calling the public entry points.

Round 1 numbers:
- Counterexample 1 (`EXT-01`): `ext_b3a_audit two b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05` → bound violations
  115 of 128, max (bound − achieved) 8.896; Exhaustive winner [0,0,0,0,0,0,0] pen_nll 22.110735; Auto →
  BranchAndBound winner [1,0,0,0,0,0,0] pen_nll 23.524245 after evaluating 1/128. `profile_envelope_1d`:
  r̂ = −0.718 (Auto) vs −0.827 (Exhaustive).
- Counterexample 2 (`EXT-02`): `ext_b3a_audit two mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34`
  → Exhaustive [1,0] 6.964881; BranchAndBound [0,0] 11.390020 after 1/4.
- Campaign, 360 random models: no trigger 238 → 0 wrong; masked counting channel with private constraints 96 →
  6 wrong (+0.045 … +0.548); second minimum in a sub-fit 26 → 2 wrong (up to +0.290). `CoordDescent` worse in 6.
- `EXT-10`: on the crate's 27-combination model a correct branch-and-bound gave BMA free energy −543.2823 vs
  −544.4937 exhaustive and winner weight 0.53 vs 0.16; `Auto` became `CoordDescent` above 2,048 combinations
  with no indication.

Do, in this order:
1. Both counterexamples and the 360-model campaign (same seeds) against the patched library, for `Exhaustive`,
   `BranchAndBound`, `Auto`, `CoordDescent`. Report wrong winners, bound violations, combinations evaluated,
   fits performed, wall time, and how often the leaf fallback fired — old vs new. What does `Auto` resolve to at
   each size now, and does the result say which strategy actually ran?
2. **Construct new counterexamples.** Goal: a model on which the *default path* returns a worse penalised NLL
   than exhaustive with no warning; second-best: a pruned branch whose true minimum is below the incumbent.
   Attack each mechanism separately and say for each attack whether it failed, succeeded, or was caught loudly:
   - `fit_relaxation_multistart`: how many starts, drawn how, with what seed? Build sub-problems with more
     local minima than starts, a narrow global basin (needle), a global minimum on a bound, a minimum only
     reachable through a region where the PDF is not positive. Is a non-converged start handled as −∞ or
     dropped? Is the result deterministic across runs and thread counts?
   - **Partition identity** (every term of the full objective counted exactly once across sub-problems): masked
     channels with private `gmN` for N = 0, 1, 2, 3, 10; private `lnN`/`param` that are *pulled*; constraints
     shared by a strict subset of channels; a parameter that appears in a discrete channel and in a
     non-discrete one only; formula `constr` terms and `rateParam` formulas spanning channels; parameters
     constrained but used by no channel; the 0.5-per-parameter penalty when candidates share parameters or
     when parameters are frozen or constant; several `pdfindex` categories in one channel; hybrid cards with
     binned-template channels and `autoMCStats`.
   - **Leaf fallback**: it can only see a violation on a leaf it evaluates. Build a model where the first
     evaluated leaves have valid bounds while a pruned branch has an invalid one. Probe the pruning margin
     (absolute vs relative; objectives of size 1e6 and 1e-6), NaN / ±∞ bounds (does a NaN comparison prune?),
     ties, and sub-fits that fail.
   - Randomised search: extend the campaign generator along the dimensions above (at least a few hundred more
     models, including > 64 and > 2,048 combinations where exhaustive is still affordable as reference).
3. `EXT-10`: are BMA outputs computed only under exhaustive search or labelled otherwise? Is `CoordDescent`
   ever reached silently? Re-measure the 27-combination numbers.
4. What the fix costs: evaluated-combination fraction and wall time vs Round 1 (0.9–1.1× exhaustive below 64
   combinations, 0.57× for 65–256).

## Primary 2 — card tools (Part B.4)

`src/cards/tools.rs` (1,244 lines; read it all): `prune_uncertainties`, `auto_rebin_histogram`,
`apply_rebin_map`, `card_to_records` / CSV / JSON, CLI `prune-card`; tests in `tests/wave4_html_tools.rs`.
- **Rebinning**: is the variance preserved (sum of w² adds; errors add in quadrature, not linearly)? Negative
  and zero bins, under/overflow, non-uniform edges, a merge direction that runs out of bins, thresholds on
  relative error vs yield. Is one rebin map applied consistently to data, every process and every Up/Down
  systematic template (a mismatch silently changes the model)? Does merging preserve the total yield of every
  template to rounding? Build a card, rebin it, and check totals, per-process totals and `autoMCStats` inputs
  before and after.
- **Pruning**: threshold semantics for symmetric vs asymmetric `lnN` (κ_down/κ_up, `-`, values below 1),
  `shape` effects, entries referenced by `group`, `nuisance edit`, `rateParam`/`param` lines. Does
  `--drop-zero-bkg` drop a bin whose background is zero while it holds data or signal? Quantify what pruning
  does to results on two test cards and on the real 1,786-bin card (`limits --blind` and `fit` before and after
  at the default `--min-lnn 0.005`): report the shift and whether the tool reports what it removed.
- Is the output card byte-for-byte parseable by real Combine? One `text2workspace.py` on a pruned small card.

## Secondary (only after the above is written up)

- `REV-STAT-03`, the sign of s_Q in expected bands under `--rule Pmu`, at all three sites (`src/stats.rs`,
  `src/parametric.rs`, `src/discrete.rs`). Round 1, counting card `live/inputs/count.txt`,
  `-M AsymptoticLimits --run blind --rule Pmu`: real Combine 0.2441 / 0.5428 / 1.5625 / 2.8316 / 4.3144;
  front end 0.2508 / 0.5419 / 1.5611 / 2.8295 / 4.3144; with `--cl 0.9` Combine 0.5638 / 0.5662 / 1.1641 / 2.3349 /
  3.7297, front end 0.5674 / **0.2277** / 1.1609 / 2.3361 / 3.7256. The hardening added `legacy_pmu_compat`
  (front end reproduces Combine, native commands use the corrected rule). Check: native `limits --rule Pmu
  --blind` (expect 0 for the −2σ band where s_Q ≤ 0? state what it does and whether that is right), the front
  end at both confidence levels against the Combine numbers above, band ordering, and the parametric and
  discrete copies on one workspace each.
- `REV-PHYS-02` (`ggH_0J_hgg` stayed at 10.000 for cHW = 1 where the factorised formula gives 8.129, and 4.208
  for cHB = 1; `STXStoEFTModel` silently aliased to the Warsaw preset), `REV-PHYS-05` (dead `MH` POI reported as
  `125 -5/+5`; VH weighting constant 0.364 vs 0.642): `p0physm_inputs/`, `ext_p0physm_yields.rs`.
- `REV-PHYS-08` (transfer-factor normalisation drift 0.667, by hand calculation) and `REV-PHYS-09` (zeroth-order
  ridge target, `--allow-negative` default) per `findings/sweepbugs.md`.
- Mutation check of the test tier: in a private copy (ground rule 2), make each masked channel's private terms
  count once per discrete channel again (or disable the leaf fallback) and run
  `cargo test --offline --test hardening_discrete`. Does any test fail? Which?

## Deliverables

`findings/bnb.md` with the skeleton from the ground rules; harnesses `ext2_bnb_*`; outputs `outputs/bnb_*.txt`.
Part A rows for `EXT-01`, `EXT-02`, `EXT-10`, `REV-STAT-03` and each secondary ID reached. For every new
counterexample: the exact harness command, the exhaustive and default-path winners and penalised NLLs, and
which mechanism failed.
