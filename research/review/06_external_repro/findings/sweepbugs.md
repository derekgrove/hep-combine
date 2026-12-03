# sweepbugs — external check of eight P1 bug claims, REV-UX-10 and REV-ARCH-05 leftovers

Source checked: SNAP = main@8c8e2ba (v0.6.0). All `src/...:LINE` references are to that tree.
Harness: `ext_sweepbugs_num.rs` (output `outputs/sweepbugs_num.txt`, input `sweepbugs_inputs/sqrt_card.txt`).
Build: `cargo build --release --no-default-features --offline --example ext_sweepbugs_num`; run: `ext_sweepbugs_num sqrt_card.txt` with `RAYON_NUM_THREADS=2`.

---

## REV-STAT-06

### STAT-06.1 Toy boundary clamping (Dirac spike at a bound)
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/model.rs:1441,1444` (`sample_prior_param`), `src/model.rs:1469,1476,1485` (`sample_gobs_for_toy`), `src/toys/mod.rs:334` all use `.clamp(lo, hi)`. In contrast the GoF paths use rejection (`within()`, `src/combine_cli.rs:3466-3480`, comment "as RooFit draws it: again until it is inside"). `with_combine_ranges` gives Gaussian global observables the ranges [-4,4] (shape) / [-7,7] (`src/model.rs:508-515`), so a toy generated around theta-hat = 3.5 on a `shape` nuisance puts P(N(3.5,1) > 4) = 30.85 % of draws exactly at 4. The 30.85 % figure in the claim is right for that case.
**Practical severity:** Low for typical cards (nuisances fitted well inside +-4); real only for toys generated around strongly pulled shape nuisances or bounded `param`s near a bound. Distorts HybridNew/FC toy distributions in those cases.
**Smallest fix:** reuse the existing `within()` rejection helper in the three sampling sites.

### STAT-06.2a `saturated()` omits `constr` (formula) penalties
**Verdict:** CONFIRMED (omission); effect on the statistic not run  **Level:** READ
**Evidence:** `src/combine_cli.rs:3372-3419` subtracts the saturated Poisson, `poisson`, `constraints` and BB terms but never `m.formula_constraints` (`src/model.rs:350`), while the fitted `f.nll` includes them (`src/model.rs:2080-2087`). The constr penalty at the best fit therefore stays inside the GoF statistic.
**Practical severity:** Only cards with `constr` lines run through saturated GoF (regularised unfolding). Adds a non-negative offset that is present in both data and toys, so the p-value is distorted only to the extent the penalty differs between them.
**Smallest fix:** add the `formula_constraints` term evaluated at the saturated point (or document that it is kept deliberately).

### STAT-06.2b GoF samples asymmetric `param` global observables symmetrically
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/combine_cli.rs:3438` and `:3572`: `rng.normal(0.0, 0.5 * (c.sigma_down + c.sigma_up))`, not `Constraint::sample_gobs`.
**Practical severity:** Low; only asymmetric `param` lines in GoodnessOfFit toys.
**Smallest fix:** call `c.sample_gobs(point[c.index], &mut rng)` inside `within()`.

### STAT-06.2c GoF toys generated at r = 0, only `model.poi` fixed
**Verdict:** PARTLY  **Level:** READ
**Evidence:** `src/combine_cli.rs:3427` `fit(model, &[(model.poi.clone(), 0.0)], ...)`: only the first POI is fixed. Generating at r = 0 with r floating in the fits is Combine's own default for `GoodnessOfFit -t N` (`--expectSignal 0`), so "testing the wrong null" is not a bug in compat mode; the multi-POI part (other POIs left at their fitted values) is real.
**Practical severity:** Multi-POI GoF only.
**Smallest fix:** fix all `pois` to their `--expectSignal`/default values.

### STAT-06.3 Newton "saddle false convergence" (edm < 0)
**Verdict:** PARTLY (premature stop confirmed; false *convergence* refuted)  **Level:** READ
**Evidence:** `src/fit.rs:744-747` breaks on any `edm < tolerance`, including negative values. But `converged` is `nll.is_finite() && edm < tolerance && free_smallest > 0.0` (`src/fit.rs:808`), with `free_smallest` the smallest eigenvalue of the same free-variable Hessian block (`src/fit.rs:778-795`). A negative edm requires `h_move` indefinite, hence `free_smallest < 0` and `converged == false`. So the fit is not *reported* converged; it just stops at the saddle without trying a descent step.
**Practical severity:** Low: a saddle reached by L-BFGS is flagged as not converged; user sees a failed fit rather than a wrong result.
**Smallest fix:** `if edm.is_finite() && edm >= 0.0 && edm < tolerance`, and on `edm < 0` take a shifted-Hessian or gradient step.

---

## REV-STAT-07

### STAT-07.1a FC hard-codes mu-hat >= 0
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/toys/feldman_cousins.rs:124,139` use `TestStatKind::LhcFc`; `src/toys/test_stats.rs:204-206` calls `model_with_poi_lower_bound(model, poi_idx, 0.0, mu)`, which sets `new_lo = lo.max(0.0)` (`:331-341`) whatever the POI's range. Whether Combine's LHCFC does the same was not checked against Combine source.
**Practical severity:** FC intervals on POIs with a negative physical domain (kappa_lambda, Wilson coefficients) are wrong.
**Smallest fix:** use `model.bounds[poi].0` instead of 0 when the user range is negative.

### STAT-07.1b Multi-POI FC changes the domain per point
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/toys/test_stats.rs:293-297` widens `m_adj.bounds[idx]` to contain each tested value, so Omega depends on the point.
**Practical severity:** Only when tested points lie outside the model ranges.
**Smallest fix:** reject points outside the range instead of widening it.

### STAT-07.1c FC 1D drops disconnected islands
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/toys/feldman_cousins.rs:233-290`: one `peak_idx`, crossings searched downward and upward from it only.
**Practical severity:** Multimodal (interference) likelihoods only.
**Smallest fix:** return all runs of points with p >= alpha.

### STAT-07.2 `unfolding::bias_test` Asimov uses real data via BB profiling; Zeroth ridge toward 0
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/unfolding.rs:809` `gen_model.expected(&truth_params)`; `Model::expected` (`src/model.rs:1147-1154`) calls `bb_profile`, which reads `self.n_obs[j]` (`src/model.rs:1694`). Zeroth: `src/unfolding.rs:427-436` penalises `sqrt(w_i)*r_i`, i.e. toward 0. (Same as REV-PHYS-09.1.)
**Practical severity:** bias_test with autoMCStats; closure tests not purely synthetic. Zeroth order biases SM-normalised POIs downward.
**Smallest fix:** Asimov with `bb_gobs = 0` and x = 0; penalise `r_i - 1` (configurable reference).

### STAT-07.3 transfer stale CellStat — see REV-PHYS-08.2 below.

### STAT-07.4 impacts gmN classification / r_min guard / serial loop
**Verdict:** NOT TESTED (out of time budget)

### STAT-07.5 pulls::prior_of vs prefit_nuisance_summary gmN mean
**Verdict:** NOT TESTED (out of time budget)

### STAT-07.6a `zscore::bin_z` discontinuous quadrature and NaN
**Verdict:** CONFIRMED  **Level:** RUN
**Evidence:** `src/zscore.rs:110-117`. `bin_z(5, 0, 0) = (0.0, NaN, NaN)` (all weights zeroed, 0/0). Non-monotone in b at fixed n = 3, s = 1: z = 0.972, 0.936, 0.978, 0.944, 0.909 for b = 0.90, 0.95, 1.00, 1.05, 1.10 (z must fall as b rises). Output `outputs/sweepbugs_num.txt`.
**Practical severity:** Diagnostic z-score tables only; jitter at the 0.03-0.04 sigma level where s is comparable to b; NaN only for a zero-background, zero-error bin.
**Smallest fix:** guard `s == 0`; integrate the truncated Gaussian analytically or with a quadrature on [max(0,-b/s),inf).

### STAT-07.6b `zscores(diag, "fit_s")` ignores signal
**Verdict:** REFUTED as a bug (documented design)  **Level:** READ
**Evidence:** `src/zscore.rs:165` doc: "The z-scores against the total background of fit `which`". Using `total_background` at `:175` is intended.
**Practical severity:** none; arguably an unexpected choice for `fit_s`.
**Smallest fix:** none required; optionally offer `total`.

---

## REV-NUM-05

### NUM-05.1 sqrt(0) makes the NLL infinite at r = 0
**Verdict:** CONFIRMED  **Level:** RUN
**Evidence:** `src/formula.rs:354-357` returns `0.5/s` = inf at 0; `src/model.rs:2089` rejects any non-finite gradient component (including fixed parameters). Card `sweepbugs_inputs/sqrt_card.txt` (`rateParam ch sig (sqrt(@0)) r`): `nll_and_grad` at r = 0 gives `nll = inf`; `Model::nll` also inf; `fit(..., r fixed at 0)` returns `nll = inf, converged = false`; at r = 1e-12 the NLL is finite (-13.0259). Same applies to `interferenceModel` SBI (`src/physics_model/builtin.rs:1223`), not run separately.
**Practical severity:** Medium for anyone using sqrt(r) yields: background-only fits/significance at r = 0 fail.
**Smallest fix:** in `nll_and_grad` only reject non-finite gradients of free parameters, or give `sqrt` a finite one-sided derivative at 0.

### NUM-05.2 pow NaN on non-literal exponents
**Verdict:** PARTLY  **Level:** RUN
**Evidence:** `src/formula.rs:374-389`. `@0^-2` at -2: grad 0.25 (correct; claim's example refuted); `@0^(1+1)` at -2: grad -4 (correct). `@0^@1` at (-2, 2): grad = [-4, NaN] — NaN in d/d@1, which `src/model.rs:2089` turns into NLL = inf even if @1 is fixed.
**Practical severity:** Low: only variable exponents with negative base.
**Smallest fix:** `dy = 0` when x <= 0 and the exponent is constant/fixed (or gate on free params as above).

### NUM-05.3 0*inf / inf/inf
**Verdict:** CONFIRMED (code path)  **Level:** READ
**Evidence:** `src/model.rs:1797` `rate[i] * f[i].exp()`; `src/model.rs:433-436` `h0*exp(h)` with no max-shift before `v / total` at `:449`. Overflow needs |log-term| > 709, i.e. extreme line-search trials; the result is NaN, which `:2089` maps to inf and line searches back off.
**Practical severity:** Very low.
**Smallest fix:** log-sum-exp shift in `shape`; skip zero-rate cells.

### NUM-05.4 brentq returns garbage on NaN
**Verdict:** CONFIRMED  **Level:** RUN
**Evidence:** `src/roots.rs:7-30`, no finiteness check. f(x) = x - 0.3 that returns NaN from the 3rd call: `brentq(.., 0, 1, ..) -> Ok(5.457e-13)` (true root 0.3).
**Practical severity:** Low-medium: any limit/interval root-find whose objective hits a failed fit returns a silent wrong number instead of an error.
**Smallest fix:** `if !fcur.is_finite() { return Err(..) }` after each evaluation.

### NUM-05.5 igam/igamc infinite loop on NaN
**Verdict:** CONFIRMED  **Level:** RUN
**Evidence:** `src/root_math.rs:84-163` (no NaN guard). Public `root_math::poisson_errors(&[NaN])` did not return within 5 s (thread still spinning; killed). `poisson_observable_range(NaN)` and `gamma_parameter_range(NaN)` return NaN quickly (no hang). `poisson_errors` is used for data error bars at `src/combine_cli.rs:2746`.
**Practical severity:** Low: needs a NaN data bin; then the process hangs instead of erroring.
**Smallest fix:** `if a.is_nan() || x.is_nan() { return f64::NAN }` in `igam`/`igamc`.

### NUM-05.6 Rng::poisson accepts huge k when v == 0
**Verdict:** CONFIRMED in principle, negligible  **Level:** READ
**Evidence:** `src/fit.rs:121-127` uniform is `k/2^53`, so 0 is possible; at `src/fit.rs:184-198` v = 0 with us < 0.07 passes the `v > us` test and `ln(0) = -inf <= rhs` accepts k ~ 2a/us. Requires v == 0 exactly *and* us < 0.07 (probability ~1e-17 per draw).
**Practical severity:** none in practice.
**Smallest fix:** `let v = 1.0 - self.uniform();`.

---

## REV-NUM-06

### NUM-06.1 CLs underflow beyond ~38 sigma
**Verdict:** CONFIRMED (documented, deliberate error)  **Level:** RUN (norm_sf) + READ
**Evidence:** `src/stats.rs:219-235`. `norm_sf(38) = 2.9e-316`, `norm_sf(38.5) = 0` (`outputs/sweepbugs_num.txt`). `src/stats.rs:707-716` turns this into an explicit "no observed limit ... 38 standard deviations" error rather than a wrong number. Combine's ratio of normal_cdf_c has the same limit (per the claim; not checked).
**Practical severity:** Negligible: 38-sigma deficits do not occur in real data; the failure is loud.
**Smallest fix:** ratio via erfcx as proposed, optional.

### NUM-06.2 C1 jump at asymmetric `param` mode
**Verdict:** CONFIRMED (code), behaviour shared with Combine's RooBifurGauss  **Level:** READ
**Evidence:** `src/model.rs:205-209` switches sigma at d = 0.
**Practical severity:** Low: FD Hessian at the mode mixes the two curvatures; errors on an Asimov fit for an asymmetric `param` are neither sigma.
**Smallest fix:** one-sided curvature at the mode; or accept as Combine parity.

### NUM-06.3 C0 kink at the 1e-9 template crop
**Verdict:** CONFIRMED (code), matches Combine's crop  **Level:** READ
**Evidence:** `src/model.rs:440-443`.
**Practical severity:** Low.
**Smallest fix:** none required for parity.

---

## REV-PHYS-06
Inputs: `sweepbugs_inputs/mk_phys06.py` (writes `ch.root`), `cardA..D.txt`; output `outputs/sweepbugs_phys.txt`. Command: `combine-fit-noplots combine -M FitDiagnostics cardX.txt`.

### PHYS-06.1 `$CHANNEL`/`$MASS`/`$PROCESS` not substituted in the shapes *file* path
**Verdict:** CONFIRMED (real divergence from Combine)  **Level:** RUN
**Evidence:** `src/shapes.rs:194` and `:297` `base.join(&line.file)` verbatim. Combine substitutes all four keywords into the file name too (`python/ShapeTools.py:722`, `finalNames[0]` opened at `:731`; downloaded copy, not run). cardA (`shapes * * $CHANNEL.root ...`, `ch.root` present): `combine: $CHANNEL.root: I/O error: No such file or directory`.
**Practical severity:** Medium: any card that splits its ROOT files per channel or mass cannot be loaded; fails loudly.
**Smallest fix:** `let path = base.join(name(&line.file, p, b, mass));` at both sites (file cache keyed by the substituted path).

### PHYS-06.2 Zero-integral systematic template aborts the card
**Verdict:** CONFIRMED as behaviour, REFUTED as a divergence  **Level:** RUN
**Evidence:** `src/shapes.rs:571-573`; cardB (sig_jesDown all zero): `combine: jes: non-positive integral for sig in ch`. Combine raises the same way: `ShapeTools.py` `if not kappaDown > 0: raise RuntimeError("Bogus norm ...")` (around line 1173 of the downloaded file).
**Practical severity:** Same as Combine; a feature request, not a bug.
**Smallest fix:** none required for parity.

### PHYS-06.3 Negative NLO bins: unclamped rate without a template; skipped MC-stat error with autoMCStats
**Verdict:** CONFIRMED (code)  **Level:** READ
**Evidence:** `src/shapes.rs:500-502` pushes `c0 * h0[k] * scale_shape` with no floor; `src/model.rs` autoMCStats paths skip `content <= 0` (claimed lines 984/1021; not re-read line by line). Combine's own behaviour for negative bins was not checked.
**Practical severity:** Low-medium for aMC@NLO-weighted templates with negative bins.
**Smallest fix:** floor per-process bin contents as Combine does and keep |err| for MC-stat.

### PHYS-06.4 shapeN zero-bin and 1e-9 crop
**Verdict:** CONFIRMED (code)  **Level:** READ
**Evidence:** `src/shapes.rs:601` `ratio(v)` returns 0 when `v <= 0` (down variation silently disabled in that bin); crop at `src/model.rs:440-443`. Claimed to mirror Combine's `FastTemplate_Old` behaviour, not checked.
**Practical severity:** Low.
**Smallest fix:** warn on the zero-bin case.

### PHYS-06.5 No `--X-no-check-norm`; `data_obs` integral not checked against `observation`
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `grep -rn "no-check-norm\|no_check_norm" src` finds nothing; the 1 % rate check is at `src/shapes.rs:491-493`. At `src/shapes.rs:449-452` a one-bin channel with a non-negative `observation` uses the card value and never compares it with the histogram.
**Practical severity:** Low.
**Smallest fix:** add the flag; warn when |obs - integral| > 0.5 %.

---

## REV-PHYS-07

### PHYS-07.1 `nuisance edit split` on a shape systematic
**Verdict:** CONFIRMED (fails), but Combine does not handle it either  **Level:** RUN
**Evidence:** `src/cards/nuisance_edit.rs:1803-` (`apply_split`) never touches `shape_rename_map` (the only writers are `:990, :1256-1259, :1426-1429`). cardC (`jes shape - 1` + `nuisance edit split bkg ch jes jes_a jes_b 0.6 0.8`): `combine: jes_a: no Up/Down histograms for bkg in ch`; without the edit (cardD) the fit runs. Combine's `doSplitNuisance` (`python/NuisanceModifier.py:351-375`, downloaded) also adds no shape map, and skips entries equal to 1.0 (so a `shape 1` entry is dropped, not split). "Guaranteed crash" is accurate for combine-fit; it is a gap shared with Combine, not a regression.
**Practical severity:** Low-medium: the decorrelation idiom does not work on shapes in either tool; combine-fit at least fails loudly.
**Smallest fix:** record `(new, b, p) -> old` in `shape_rename_map` for both new names.

### PHYS-07.2-4 combine_cards edit reordering / regex pruning / rateParam conflicts
**Verdict:** NOT TESTED (time budget)

### PHYS-07.5 `rename` leaves `constr` arguments stale
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/cards/nuisance_edit.rs:600-607` updates only `card.formulas[*].args`; `Constr` has its own `args` (`src/datacard.rs:146-151`), never renamed. (Renaming a constr *name* is vetoed at `:1130-1133`, as in Combine.)
**Practical severity:** Low: only cards with `constr` lines that reference a renamed nuisance.
**Smallest fix:** loop over `card.constrs` in `rename_in_formula_args`.

### PHYS-07.6 `flip` inverts instead of swapping; shapes flip ignores p2n/n2p
**Verdict:** PARTLY  **Level:** READ
**Evidence:** `src/cards/nuisance_edit.rs:2140-2141` (`kappa_down = 1/kappa_down; kappa_up = 1/kappa_up`) is exactly Combine's `doFlipNuisance` (`NuisanceModifier.py:426-432`), so the behaviour is parity; only the module doc at `src/cards/nuisance_edit.rs:12` ("swaps") is wrong. Combine rejects non-lnN flips; combine-fit's shape flip (`:2155-2166`) is an extension that flips without looking at p2n/n2p.
**Practical severity:** Documentation only, plus a minor extension quirk.
**Smallest fix:** fix the doc line.

### PHYS-07.7a `turnoff=` unanchored
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/physics_model/builtin.rs:198` builds `map=.*/(ggH):0`; patterns are compiled as `^(?:pat)` with no `$` (`:245`), so `ch/ggH_hgg` also matches. `turnoff=` is a combine-fit extension.
**Practical severity:** Low-medium for users of `turnoff=` with prefix-sharing process names: silently zeroes extra processes.
**Smallest fix:** `format!("map=.*/({})$:0", ...)` or anchor with `$`.

### PHYS-07.7b rateParam wildcard detection only looks at `*`
**Verdict:** REFUTED as a bug (Combine parity)  **Level:** READ
**Evidence:** `src/datacard.rs:701`; Combine's `DatacardParser.py` (downloaded, ~line 543) uses `if ("*" in f[3]) or ("*" in f[2])` too.
**Practical severity:** none.
**Smallest fix:** none.

### PHYS-07.7c `r param` with a negative lower bound rejected
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/datacard.rs:816-822` errors when `lo != 0.0`.
**Practical severity:** Low; loud error.
**Smallest fix:** drop the check if negative r is supported elsewhere.

---

## REV-PHYS-08

### PHYS-08.1 Multi-bin normalisation drift in `prepare_parametric_cell`
**Verdict:** CONFIRMED  **Level:** READ (hand arithmetic, not run)
**Evidence:** `src/transfer.rs:653-688` (file unchanged since v0.5.0). For a Density template `h0 = [1, 0]` with both cells made parametric: cell 0 gets `rate = 1/(1/1) = 1`; cell 1 replaces `h0[1] = 0.5`, so the sum becomes 1.5 and `rate[1] = 3`; cell 0's yield is now `1 * 1/1.5 = 0.667` of its parameter. The 33 % figure in the claim follows.
**Practical severity:** Medium for ABCD/transfer-factor cards whose CR placeholder templates have zero bins after a non-zero bin and no autoMCStats (Density mode); silent bias on CR yields.
**Smallest fix:** fix all placeholder bins first, then compute every cell's rate from the final sum.

### PHYS-08.2 Stale `cell_stats` / `bb` flags
**Verdict:** PARTLY  **Level:** READ
**Evidence:** `src/transfer.rs` contains no reference to `cell_stats` or `bb[` (grep), so per-process Poisson MC-stat parameters created by `Model::build` survive on cells turned into free yields. They multiply the same cell as the free yield, but they keep their Poisson constraint, so the direction is constrained rather than "perfectly flat": the result is an inflated/correlated CR uncertainty, not a singular Hessian (not run).
**Practical severity:** Low-medium in low-count CR bins below the autoMCStats threshold.
**Smallest fix:** drop or freeze `cell_stats` whose cell is in the parametric set; recompute `bb[b]`.

### PHYS-08.3 CR initial value ignores other backgrounds; postfit prefit at r = 1, fit_b fixes only pois[0]
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/transfer.rs:696-697` initial = `obs`; `src/postfit_shapes.rs:818` `with_value(.., &model.poi, 1.0)`; fit_b fixes only `poi` (`src/postfit_shapes.rs:~903-907`).
**Practical severity:** Init: starting point only, negligible. Prefit at pois[0] = 1: wrong prefit plots for models whose SM point is 0 (SMEFT, kappa-type). fit_b: multi-POI only.
**Smallest fix:** use the model's initial values for prefit; fix all POIs in fit_b.

---

## REV-PHYS-09

### PHYS-09.1 Zeroth-order ridge toward 0
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/unfolding.rs:427-436` regularises `sqrt(w_i)*r_i`.
**Practical severity:** Medium for users choosing `--reg-order 0`: biases SM-normalised POIs toward 0. First/second order (the usual choices) are unaffected.
**Smallest fix:** regularise `r_i - 1` (configurable reference).

### PHYS-09.2 `migration_matrix` normalisation
**Verdict:** PARTLY  **Level:** READ
**Evidence:** `src/unfolding.rs:867-907`: response is column-normalised over reco bins and documented as `P(reco|gen)`; the card holds only reconstructed yields, so efficiency is not available to it at all. Purity is row-normalised over the listed truth processes only (backgrounds and out-of-fiducial excluded), as the claim says.
**Practical severity:** Low: diagnostic output; the doc should say "conditional on reconstruction".
**Smallest fix:** document; include non-truth signal in the purity denominator if wanted.

### PHYS-09.3 L-curve x = ln(deviance)
**Verdict:** REFUTED as a bug  **Level:** READ
**Evidence:** `src/unfolding.rs:679` uses log of the data deviance, the standard L-curve residual-norm axis. Whether the corner is harder to find is a tuning question; nothing incorrect.
**Practical severity:** none established.
**Smallest fix:** none.

### PHYS-09.4 CLI `--allow-negative` default false vs library default true
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/main.rs:1932` (claim cited 1714 in v0.5.0) `allow_negative: args.flag("--allow-negative")`; library default `true` at `src/unfolding.rs:86`.
**Practical severity:** Low-medium: CLI and library unfold differ by default; CLI truncates truth POIs at 0.
**Smallest fix:** make the CLI flag `--no-negative`, or default the library the same way.

---

## REV-UX-10 (five plotting bugs)
Inputs `sweepbugs_inputs/c61.txt` (61 one-bin counting channels `ch1..ch61`, processes `ggH` (signal) and `bkg`), `c3.txt` (same with 3 channels). Output `outputs/sweepbugs_ux10.txt`.

### UX-10.1 More than 60 bins: zero stack plots
**Verdict:** CONFIRMED  **Level:** RUN
**Evidence:** `src/main.rs:841-856`: above 60 bins, groups are built as `Bin_{k}_*`/`Bin_{k}` patterns whatever the bin names are. `combine-fit diagnostics c61.txt --out out_c61` exits 0 and writes `diagnostics.json`, CSVs, z-scores and `pulls_fit_b.pdf` but no `stacks/` directory at all, with no warning in the log; the same card with 3 channels writes `stacks/prefit_all.pdf` and `stacks/fit_b_all.pdf`.
**Practical severity:** Medium: every card with more than 60 bins not named `Bin_*` silently gets no stack plots (workaround: `--groups groups.toml`).
**Smallest fix:** group by channel name, or fall back to `*` in chunks, and warn when a group matches nothing.

### UX-10.2 `process.contains("SMS")` signal filter
**Verdict:** CONFIRMED  **Level:** RUN
**Evidence:** `src/plots/mod.rs:701`. `diagnostics c3.txt --format svg`: `stacks/prefit_all.svg` contains two stacked process layers (fills `#1f77b4` and `#aec7e8`, three bins each, plus two legend swatches), i.e. the signal `ggH` is stacked on the background. (The band/ratio mismatch the claim describes was not inspected.)
**Practical severity:** Medium for every non-SUSY user of `diagnostics` plots: signal included in the "background" stack.
**Smallest fix:** pass the card's signal set (process index <= 0) into `Diagnostics` and skip those.

### UX-10.3 `limit_bands` hard-coded TChiWZ / two-mass names
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/plots/mod.rs:503-516` requires `names::masses(name)` (two masses, `src/names.rs:15`) and plots against m1 - m2; `src/plots/mod.rs:599` `xlabel(.., spec("TChiWZ").y, ..)`. The doc comment at `:502` says "against dM", so this is a SUSY-only plot presented as generic.
**Practical severity:** Low-medium: 1D mass scans cannot use it; others get a SUSY axis label.
**Smallest fix:** accept single-mass keys and take the label from `--process`/a new `--xlabel`.

### UX-10.4 Pulls for a POI not named `r`; diagnostics plots fit_b only
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/plots/mod.rs:971` filters only `names[i] != "r"`; values are plotted raw and the x-range is the union of [-2, 2] and v +- e (`:985-988`), so other POIs, rateParams or gmN parameters stretch the axis. `src/main.rs:1338-1349` draws stacks for prefit/fit_b and pulls for fit_b only. Not rendered.
**Practical severity:** Low-medium: unreadable pull plots on multi-POI / rateParam / gmN cards.
**Smallest fix:** filter to Gaussian-constrained nuisances (or plot (v - prior)/sigma_prior).

### UX-10.5 Occluded same-sided impact bars
**Verdict:** CONFIRMED  **Level:** READ
**Evidence:** `src/plots/mod.rs:1150-1153`: red (+1 sigma) then blue (-1 sigma) rectangles at opacity 1.0 from 0; when both shifts have the same sign and |down| >= |up| the blue bar covers the red one completely. Not rendered.
**Practical severity:** Low: misleading only for same-sided impacts, which are not rare near boundaries.
**Smallest fix:** draw the two bars in the upper and lower half of the row, or with opacity 0.5.

---

## REV-ARCH-05 leftovers
Outputs: `outputs/sweepbugs_arch05.txt`, `outputs/sweepbugs_panic_count.txt`. Inputs: `sweepbugs_inputs/wildcard_k10.txt`, `mk_deep_formula.py`, `ok.txt`. Harnesses: `ext_sweepbugs_depth.rs`, `ext_sweepbugs_count_panics.py`.

### ARCH-05(i) Exponential wildcard matcher
**Verdict:** CONFIRMED, reachable from a datacard  **Level:** RUN
**Evidence:** `src/datacard.rs:286-300` (`match_from`, `*` tries every skip recursively, no memo). User path: a `rateParam` line whose bin or process field contains `*` (`src/datacard.rs:701-706`, matched against every process and bin name). With a 40-character process name `aaa...a` and pattern `('*a' x k)*b` (never matches), `combine-fit-noplots summary` takes 0.52 s (k = 6), 1.54 s (k = 8), 11.3 s (k = 10), and over 30 s (k = 12, killed). Other callers with user patterns: autoMCStats channel (`src/shapes.rs:425`, `src/model.rs:910,924`), `nuisance edit` (`src/cards/nuisance_edit.rs:1049`), `--setParameters`/channel masks (`src/combine_cli.rs:4251,4320`), transfer targets (`src/transfer.rs:81-82`). Why `nuisance edit drop` did not show it: that path compiles the pattern as a regex (`Matcher`/`compile_fullmatch`, regex crate, linear time), not through `datacard::matches`.
**Practical severity:** Low: cost is about O(n^stars), so it needs about 8 or more `*` in one pattern before it is noticeable; real cards use 1-2. It hangs rather than crashes.
**Smallest fix:** the standard two-pointer greedy glob matcher with backtrack to the last `*` (O(n*m)), or memoise `(pi, ni)`.

### ARCH-05(ii) Unbounded recursion
**Verdict:** CONFIRMED for the formula parser only; container and selector parsers are bounded  **Level:** RUN
**Evidence:** Formula recursive descent `src/formula.rs:70-182` (`expr -> ternary -> ... -> unary -> primary`). Through a `rateParam` formula and `combine-fit-noplots summary` on the main thread: parentheses depth 3125 parses, 3319 aborts with `fatal runtime error: stack overflow` (exit 134). Unary minus overflows between 3,000 and 20,000; a right-associative `^` chain between 3,000 and 100,000; nested `exp(` survives 3,000. `fit` on the depth-3000 card runs fine. The same parser is used by the declarative physics models, `src/workspace/compile.rs`, `src/pdfs/*` and `src/physics_model/*` (grep for `formula::parse`), so the same limit applies to expression strings inside TOML/JSON/HS3 workspaces (not run separately).
Bounded: declarative TOML (`toml` 0.9 / `toml_parser`: clean parse error at array depth 100), declarative JSON and HS3 JSON (`serde_json` recursion limit 128: clean error at depth 1000 and 100000), the selector splitter (`src/selector.rs:176-200`, iterative depth counter: `--freezeParameters var{{{..}}}` at depth 100000 is a clean error), and `--setParameters rgx{(((..)))}` (regex nest limit: "invalid regex" at depth 300 and 100000).
**Practical severity:** Low: about 3,300 nested parentheses never occur in a hand-written card; a generated card could reach it. The process aborts and cannot be caught.
**Smallest fix:** a depth counter in `Parser` (for example, reject above 256 levels with an error).

### ARCH-05(iii) Panic-site census
**Verdict:** PARTLY (counts are about as stated; reachability from user input not shown)  **Level:** RUN (count) + READ (reachability)
**Evidence:** `ext_sweepbugs_count_panics.py` (non-test code: strips `#[cfg(test)]` items and comments). v0.5.0: 47 `unwrap()`, 38 `expect(`, 1 `panic!`, 6 `unreachable!` = 92 explicit sites. v0.6.0: 47 / 38 / 1 / 10 = 96 (+4, all `unreachable!` in `src/combine_cli.rs`). Rough unchecked-index count (regex `x[...]`, over-counts): 2,930 to 4,098. The review's "95 sites" is consistent. 14 bad-input CLI probes (unknown parameters in `--fix`/`--freeze`/`-P`/`--redefineSignalPOIs`, empty `--setParameters r=`, inverted `--rMin/--rMax`, `--points 0/1`, `-T 0`, `--top 0`, an empty range `r=1,1`): none panicked; each failed with a clean error or ran.
Ten sites most directly reachable from user input (READ; only the first two reproduced):
1. `src/formula.rs:70-182`: recursion, stack overflow (reproduced above).
2. `src/datacard.rs:296-300`: exponential glob (reproduced above).
3. `src/model.rs:1165-1169`: `Model::index` `panic!("no parameter {name}")`, public API taking a name; CLI callers mostly use the `Option` variant on `dm.base`, but `src/combine_cli.rs:2417` calls it directly.
4. `src/shapes.rs:656-658`: three chained `find/rposition(..).unwrap()` in the gmN-with-shapes path.
5. `src/shapes.rs:477`: `position(..).unwrap()` on the channel list.
6. `src/shapes.rs:208,303`: `files.get_mut(&path).unwrap()` right after insert (safe by construction).
7. `src/cards/nuisance_edit.rs:1158,1182,1207`: `find(..).unwrap()` after existence checks; `:1337-1338` `process.unwrap()/channel.unwrap()` on the local-rename branch.
8. `src/toys/feldman_cousins.rs:237`: `expect("points >= 2")`, guarded at `:184`.
9. `src/stats.rs:96-107,138-177`: `fit(..).expect(..)`; `fit` only returns `Err` for unknown fixed names (`src/fit.rs:587`), so these cannot fire here.
10. `src/combine_cli.rs:3226,5440,5767,5799,5849`: `unreachable!` on enum/method dispatch.
**Practical severity:** Low: the explicit sites read as invariant-guarded; the reproducible user-triggered failures are the two in (i) and (ii).
**Smallest fix:** formula depth limit, glob rewrite; turn `Model::index` into `Result` at the CLI boundary.

---

## Not done
- REV-STAT-07.4 (impacts gmN classification, r_min == 0 guard, serial loop) and STAT-07.5 (pulls::prior_of vs prefit summary gmN mean): not read.
- REV-PHYS-07.2-4 (combine_cards edit reordering, regex pruning, rateParam conflict merge, metadata wipe): not read.
- REV-PHYS-06.3: Combine's handling of negative per-process bins not checked; model.rs autoMCStats lines not re-read.
- REV-PHYS-08.1/08.2: not run (hand arithmetic / reading only); Hessian conditioning with stale CellStats not measured.
- REV-UX-10.3/.4/.5: not rendered; UX-10.2 band/ratio mismatch not inspected.
- REV-STAT-06.1: no KS test of the clamped toy distribution; the 30.85 % pile-up is analytic.
- REV-STAT-07.1a: Combine's LHCFC lower bound not checked against Combine source.
- Formula-depth limit on rayon worker threads (2 MB stacks) and inside TOML/HS3 expression strings: not run.
