# p0stat — REV-STAT-04 (open parts) and REV-STAT-05 (HybridNew)

Source checked: SNAP = main@8c8e2ba (v0.6.0). `src/multidim.rs` and `src/toys/*` are identical to v0.5.0.
Harnesses: `ext_p0stat_dw.rs`, `ext_p0stat_zero.rs`, `ext_p0stat_lep.rs` (this directory). Cards: `p0stat_inputs/`.
Raw outputs: `outputs/p0stat_*.txt`. All runs used `RAYON_NUM_THREADS=2`.

Test model for STAT-04 (two minima in r): bin A has background `10*(1+c*(r-2)^2)` (rateParam formula in r), so A alone
is satisfied at r = 2 ± d; bin B has `10*(1+k*r)`, which tilts the two wells so the upper one (r≈3) is deeper.
`combine-fit fit <card> --starts 20` lists both minima (e.g. NLL +0.0000 and +0.3282 for the high-barrier variant).
"Truth" in the harness is a 1201-point profile scan of r (step 0.005) with every other parameter profiled.

---

### STAT-04(a-singles): `singles` intervals left on the stale minimum after a deeper minimum is found
**Verdict:** CONFIRMED
**Level:** RUN
**Evidence:** `src/multidim.rs:942-946` stores `singles_intervals` from `run_singles`; the deeper-minimum block
`src/multidim.rs:992-1058` updates `best_fit`, `best_nll`, `final_best_pois`, row 0 and every `delta_nll`, but never touches
`singles_intervals`, `contours` or `impact` (they are passed through unchanged at `:1060-1072`).
Card `p0stat_inputs/dw_singles.txt` (truth: global min r = 3.020, 68% set with 2ΔNLL<1 is r ∈ [0.760, 3.540], contiguous
68% interval around the global min [2.020, 3.545]; local min r = 1.12 lies 0.3125 above it).
- Library (`ext_p0stat_dw dw_singles.txt 1.0`): result has `best_poi_values=[3.0212]`, `best_nll=-43.255608`, warning
  "deeper minimum found during singles scan ... improvement 0.312492", but `singles: r best=1.1219 lo68=0.5614 hi68=3.6690`.
  The same result object therefore says r̂ = 3.021 and r̂ = 1.122.
- CLI, silently: `combine-fit combine -M MultiDimFit dw_singles.txt --algo singles --rMin -1 --rMax 5 -P r --setParameters r=1`
  prints only `r :    +1.122   -0.560/+2.547 (68%)` — no warning is printed (the Singles/Mus and None branches of the front end do not print
  `res.warnings`; only the `table()` branch for other algos does, `src/combine_cli.rs:3306-3335`). Truth is r̂ = 3.02, -1.00/+0.525. Same output for `--setParameters r=0.5` and `r=1.1`.
- Without `-P r` and `--setParameters`, the single-POI CLI goes through the separate legacy path
  (`src/combine_cli.rs:3129-3170`, `stats::Profile`) and lands at 3.021 directly (`-2.262/+0.520`); that path is not
  affected by this bug, but it reports the outermost crossing of a disjoint set (lower edge 0.759) — noted, not judged.
**Practical severity:** Moderate for anyone with multimodal likelihoods (EFT/interference models with yields quadratic
in the POI, κ-framework sign ambiguities). The printed best fit and interval belong to a minimum the tool itself knows is
not global, and nothing on stdout says so. Requires `-P`, a non-default start, or multi-POI cards to hit the affected path.
**Smallest fix:** after the deeper-minimum block, if the algo is Singles/Mus, re-run `run_singles(&ctx, &best_fit, log)`
once from the polished minimum (loop at most twice); also print `res.warnings` in the Combine front end.

### STAT-04(a-contour2d): `contour2d` levels referenced to the stale minimum
**Verdict:** CONFIRMED
**Level:** RUN
**Evidence:** `run_contour2d` (`src/multidim.rs:2256-2420`) fixes `(x0, y0)` and the levels relative to the initial
`best` (`:2268-2286`); the block at `:992-1058` does not recompute `contours`. Card `p0stat_inputs/dw_contour.txt`
(POIs r and a free rateParam m pushed into `model.pois`). Initial fit sits at r = 1.03 (NLL −63.671061); the contour scan
finds r = 3.006 (NLL −63.757028, improvement 0.085967). Reported 68% contour r-extent [0.2542, 3.7965] vs truth
(2ΔNLL < 2.2957 from the global min, profiled over m) [0.2850, 3.7700]; 95%: reported [−0.1543, 4.1937] vs truth
[−0.135, 4.175]. Contours are too large, consistent with the level being shifted by 2×0.086 = 0.17. Same via CLI:
`combine -M MultiDimFit dw_contour.txt --algo contour2d -P r -P m --rMin -1 --rMax 5 --setParameters r=0.17`
(table shows best r = 3.0058 plus the WARNING line; contours unchanged). Here `table()` does print the warning.
**Practical severity:** Low–moderate: contour size error equals the NLL improvement; small here (≈1–10% in extent) but
unbounded in principle; centre/radial rays are shot from the wrong point.
**Smallest fix:** on deeper minimum, re-run `run_contour2d` from the new `best_fit` (it already re-zeroes the points).

### STAT-04(a-impact): `impact` left on the stale minimum
**Verdict:** PARTLY
**Level:** RUN (staleness by omission) / READ (post-discovery path)
**Evidence:** Code path identical to singles (`src/multidim.rs:981-986`, not refreshed in `:992-1058`). In my runs the
Impact scan never itself discovered the deeper well (it moves the nuisance, not r): on `dw_singles.txt` it returns
`r best=1.1219 at_lo=0.9902... impact=0.0905` around the local minimum with **no** warning at all
(`outputs/p0stat_stat04_singles.txt`). I did not construct a case where Impact triggers the deeper-minimum block.
Also, with `dw_nodiscovery.txt` (minima 0.086 apart) neither Singles nor Impact detects the deeper minimum: Singles
reports r = 1.031 [0.494, 3.572] vs truth r̂ = 3.005 [0.535, 3.535] silently. This "never discovered" case is the
same practical failure without even a warning; it is a global-optimisation limitation, not this bug.
**Practical severity:** As singles, when it occurs.
**Smallest fix:** same as singles (recompute `run_impact` from the updated minimum).

### STAT-04: which code uses `ndof()` (K + n_otherFloatingPOI)
**Verdict:** (inventory) **Level:** READ
- `MultiDimResult::ndof()` `src/multidim.rs:392-394`: used for JSON `"ndof"` (`:413`) and the table header (`:556`).
- `EvalContext::ndof()` `src/multidim.rs:1089-1091` (same formula), used by:
  `run_grid` `:2071` → `quantile_expected = chi2_pvalue(2ΔNLL, ndof)` (`:2088`);
  `run_cross` `:2134` → crossing target `chi2_quantile(cl, ndof)` (`:2135`) and p-values (`:2165`, `:2208`);
  `run_contour2d` `:2268` → contour levels `chi2_quantile(cl, ndof)` (`:2276`) and point p-values (`:2338`);
  `run_random` `:2526` → p-values (`:2543`);
  `eval_fixed_spec` `:2613` → p-value for `Fixed` and `FromFile`.
- Inline duplicate `src/multidim.rs:1043` (`poi_names.len() + n_other_floating_pois`) re-computes `quantile_expected`
  after a deeper minimum for Grid/Random/Fixed/FromFile/Contour2D.
- Not using it: `Singles`/`Mus` (fixed `effective_delta_nll_68()`, `:1811`), `Impact`, `None`.

---

### STAT-05(b): zero surviving toys → Wald error collapses to zero
**Verdict:** CONFIRMED
**Level:** RUN
**Evidence:** `src/toys/hybrid_new.rs:323-325` `err = sqrt(p(1-p)/n)`; `:331-336` CLs err = 0 when CLb = 0 too.
`ext_p0stat_zero` (`outputs/p0stat_stat05b_zero.txt`): a point with k = 0 of N S+B toys gives `CLs=0 err=0` for N = 5,
20, 100 (Clopper–Pearson 68% upper bound on CLs+b: 0.205, 0.056, 0.011), and `is_converged(r, dr=1e-6, err, defaults)`
returns `true` because `0 <= cls_acc` (`:381`). `eval_point_adaptive` exits on the same test (`:501`, `err <= target_err`).
`hybrid_new_significance` (`:1119-1139`) on `sig13.txt` (count card with obs 13), 500 toys, seeds 1–8: six seeds give
`k=0 → Z=inf, Z_err=0`; seed 2 (k=1) gives `Z=2.878, Z_err=1.733`.
CLI: `combine-fit combine -M HybridNew count.txt --testStat MLZ -T 100` prints `Significance: inf +/- 0 (p-value = 0 +/- 0,
q0_obs = 6.58585)` for an excess whose asymptotic significance is ≈ √6.59 = 2.57σ.
Correction to the internal review: at k = 1, N = 500 the error is 1.73, not 5.33 (Wald p_err = 0.001998 < p, so the 1e-16
clamp is not reached; z_hi = Z(2e-6) = 4.61).
**Practical severity:** High for anyone running toy-based significance with too few toys: "inf ± 0" looks like a decisive
result. For limits, a k=0 point near the crossing counts as perfectly measured and can end refinement early.
**Smallest fix:** use a Clopper–Pearson (or Jeffreys) interval for p in `tail_frac` and in significance; report
`Z > Z(p_hi)` as a lower bound when k = 0.

### STAT-05(c): `.min(0.5*dr)` "stalls the limit search"
**Verdict:** PARTLY (the cap truncates the reported error; it does not drive the search)
**Level:** READ for the search; RUN for the error
**Evidence:** The step uses only `r_est` (`let (r_est, _) = interpolate_crossing(...)`, `src/toys/hybrid_new.rs:955, 999-1000`) and
a log-secant clamped to [0.15, 0.85] of the bracket (`:962-970`); the error from `interpolate_crossing` (`:756`, `:772`) is
discarded during the search, so the cap cannot stall it. The cap does define the reported error: `:1010`
`observed_err = observed_err.min(0.5*(r_hi-r_lo)).max(1e-12)` — once the bracket collapses the reported error is 1e-12
regardless of MC noise (see (d)). The stall in (d) comes from `is_converged` (`:373-383`) requiring `cls_err <= cls_acc`
(default 0.005) as well as the bracket condition.
**Practical severity:** see (d).
**Smallest fix:** report `σ_r = σ_CLs / |dCLs/dr|` from the final points instead of capping by half the bracket.

### STAT-05(d): a noisy bracket locks the search
**Verdict:** CONFIRMED at 200 toys/point (the setting given); NOT REPRODUCED at the default 500 toys/point
**Level:** RUN
**Evidence:** `src/toys/hybrid_new.rs:953-1007`: each new point permanently replaces `r_lo` or `r_hi` on the sign of
`v_mid - alpha` (`:989-997`), and convergence needs both `half_bracket <= 0.05*r` and `cls_err <= cls_acc = 0.005`
(`:373-383`). With 200 toys/point, `eval_point_adaptive` (`:494-510`, at most 8 extra batches) cannot always push
`cls_err` near CLs ≈ 0.05 below 0.005, so once the bracket has collapsed the loop re-evaluates the same r until
`max_iters` = 30. The asymptotic limit (4.5728) is used as the starting hint; many brackets stay anchored to it.
Command: `combine-fit-noplots hybrid-limits count.txt --expected --toys T --seed s`, s = 1..20
(`outputs/p0stat_stat05d_seeds.txt`). Asymptotic (`combine-fit limits count.txt`): observed 4.5728, expected median 1.9816.

| toys/pt | ended at max_iters (collapsed bracket, err 1e-12) | observed mean ± SD across seeds | range | median reported err | runs with err < 0.1·SD | toys used median / max |
|---|---|---|---|---|---|---|
| 200 | 2/20 (seeds 1, 9) | 4.615 ± 0.053 | 4.540–4.746 | 0.011 | 9/20 | 16,200 / 110,800 |
| 500 | 0/20 | 4.619 ± 0.055 | 4.540–4.694 | 0.046 | 0/20 | 16,000 / 18,000 |

At 200 toys the reported errors are 5× too small on median (SD/median err = 4.9) and include 1e-12, 2.7e-5, 1.4e-4,
7.3e-4; at 500 toys SD/median err = 1.2, i.e. roughly honest. The seed-to-seed spread (≈1.2%) is small compared to
the limit, and the toy limits agree with the asymptotic one to ≈1%, so the central values are not badly biased; the
defect is the claimed precision and the wasted toys (up to 7× the median).
**Practical severity:** Moderate. Users who lower `--toys` to save time get a limit with an error bar of 1e-12 and
`(max_iters)` printed only in the log line; the Combine front end prints `Limit: r < X +/- err` with no convergence flag.
**Smallest fix:** stop when the bracket is below `dr_req` even if `cls_err > cls_acc` (report non-convergence instead of
re-sampling one point), and replace the half-bracket cap with propagated MC error (see (c)).

### STAT-05(d, side note): `--expected` still prints an observed limit
**Verdict:** CONFIRMED for every search mode; the grid-read mode of the Combine front end is the exception
**Level:** RUN (`outputs/p0stat_stat05_expected_modes.txt`)
- `hybrid-limits card --expected` (adaptive search): observed + 5 quantiles (`seeds` files).
- `hybrid-limits card --from-grid G --expected`: observed + 5 quantiles.
- `combine -M HybridNew card --expectedFromGrid 0.5 -T 500`: prints `Limit: r < 4.59972 +/- 0.049534` (observed) and
  `Expected 50.0%: r < 2.00068`; the ROOT `limit` tree gets two rows (quantileExpected 0.5 and −1)
  (`src/combine_cli.rs:3817-3841`). Combine instead applies the quantile at every point of the adaptive search
  (`HybridNew.cc:417, 1196, 1226, 1236`, `g_quantileExpected_` at `:227`) and reports one expected limit.
- `combine -M HybridNew card --readHybridResults --grid G --expectedFromGrid 0.5`: expected only (`src/combine_cli.rs:3640-3665`).
Practical effect: an extra `quantileExpected = -1` row in what users treat as an expected-only job; harmless if the
reader filters on `quantileExpected`, wrong if it takes the first/only row or plots all rows.

### STAT-05(e): LEP test statistic uses each toy's global observables
**Verdict:** PARTLY (the dependence is real and differs from Combine; "contamination" overstates it)
**Level:** RUN
**Evidence:** `src/toys/test_stats.rs:137-162`: with `fixed_nuisances = None` (always, via `evaluate_test_stat`
`:117-119`, called for toys at `src/toys/hybrid_new.rs:453, 463`), nuisances are set to `model.nominal(0.0)`, which copies the
model's `gobs` into the lnN parameters (`src/model.rs:1520-1526`). For a frequentist toy that is the toy's fluctuated
global observable. `ext_p0stat_lep count.txt`: same n_obs, `gobs = -1, 0, +1` → q_LEP = 6.164, 5.280, 4.448; with
nuisances fixed at the data nominal it is 5.280 in all three cases. End to end at r = 1, 400 S+B toys: frequentist mode
gives 400 distinct q_LEP values on a one-bin card (q depends on n and gobs), prior-predictive mode gives 16 (q depends on n
only). Combine's LEP uses `SimpleLikelihoodRatioTestStat`/`SimplerLikelihoodRatioTestStat` with fixed `paramsZero`/`params`
snapshots on a pdf without constraint terms (`HybridNew.cc` ~1044-1072), so q depends on the observables only.
It is a self-consistent test statistic (data uses data gobs, toys use toy gobs), so CLs is still a valid frequentist
quantity, but it is not Combine's LEP and numbers will differ (here frequentist CLs = 0.912 vs prior-predictive 0.935).
I did not run Combine; the Combine side is READ.
**Practical severity:** Low: affects only `--testStat LEP` with frequentist toys, an unusual combination. Parity tests vs
Combine in that mode would fail.
**Smallest fix:** in `eval_toy_batch` pass the data-derived nuisance vector through `evaluate_test_stat_with_nuisances`
for `Lep`.

### STAT-05(f): `--testStat MLZ` silently switches the job to discovery significance
**Verdict:** CONFIRMED
**Level:** RUN (combine-fit) / READ (Combine)
**Evidence:** `src/combine_cli.rs:3744`: `if is_sig_mode || test_stat == TestStatKind::Mlz` → `hybrid_new_significance`,
which uses q0 (`src/toys/hybrid_new.rs:1104`). `TestStatKind::parse` maps `mlz`, `q0`, `discovery` to `Mlz`
(`src/toys/test_stats.rs:90`). `combine -M HybridNew count.txt --testStat MLZ -T 100` prints
`Significance: inf +/- 0` (no `--significance` given); with `--testStat q0 -T 100 --singlePoint 1` the `--singlePoint`
request is also ignored and the same significance is printed (`outputs/p0stat_stat05f_mlz.txt`). In Combine, `MLZ` is
`BestFitSigmaTestStat` (μ̂ as test statistic, `HybridNew.cc:1101-1103`) and works for limits/single points;
`--LHCmode LHC-significance` uses `testStat_ = "LHC"` (`HybridNew.cc:250-253`), whereas combine-fit maps it to `Mlz`
(`src/combine_cli.rs:3693`) — internally consistent, but `MLZ` means something else in each tool.
Side note (READ): Combine's HybridNew default without `--LHCmode` is LEP with hybrid toys (`HybridNew.cc:61-64`,
`genNuisances_=true`); combine-fit's default is LHC with frequentist toys (`src/combine_cli.rs:3691`). Not checked whether
this is documented.
**Practical severity:** Moderate for anyone porting Combine commands: a limit or single-point request comes back as a
significance with no warning; combined with (b) it can print "inf ± 0".
**Smallest fix:** separate `Q0` from `Mlz`; implement `Mlz` as μ̂ or refuse it with an error; never let the test
statistic choose the working mode.

---

## Not done
- Did not construct a case where the `Impact` algorithm itself triggers the deeper-minimum block (only staleness without
  discovery was shown).
- Did not test Grid/Cross/Random/Fixed after a deeper minimum (their `delta_nll`/`quantile_expected` are refreshed at
  `src/multidim.rs:1043-1056`; `run_cross` crossing values are not — READ only, not checked).
- Did not test (b) inside a full `hybrid_new_limit` run (premature exit of refinement at a k = 0 point) — shown only at
  point level and for significance.
- Did not run Combine; all Combine behaviour is READ from `src/HybridNew.cc` (main branch, downloaded, not executed).
- Did not examine `expected_metric` order-statistic variance or `limit_from_grid` point usage (review item 4).
