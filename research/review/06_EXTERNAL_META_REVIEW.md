# 06 — External Meta-Review of the Master Backlog and of Wave 3

**Audit target:** `main` @ `8c8e2ba` (`v0.6.0`), compared against `v0.5.0` @ `d5c0003` (the tree the internal review cited).
**Not audited:** the `wave-4` branch. Where Wave 4 commit messages claim to address something below, I say so, but I did not read that code.
**Reviewer stance:** independent; I did not write `combine-fit` and took no part in reports `00`–`05`.
**Revision 2, 2026-12-03.** The first version was cut short. This one completes what it left out; section 0 lists what changed and what is still open.

## 0. How to read this report

Every claim carries an evidence level.

| Level | Meaning |
|---|---|
| **RUN** | I reproduced it by running code against the frozen `8c8e2ba` tree. |
| **COMBINE** | I compared it with real Combine in the project's oracle container (section 8). |
| **AGENT** | A review sub-agent ran it under my direction. Its findings file, harness and raw output are in the bundle (section 9). I read the findings but did not re-execute. A few first-round items rest on raw logs of agents that were stopped early; they are marked. |
| **AGENT ✓** | As AGENT, and I re-ran the headline number myself and got the same value. |
| **READ** | Confirmed by reading the cited lines. Not executed. |
| **—** | Not checked. |

All `src/...:line` references are to `8c8e2ba`. Commands, inputs and outputs are in `research/review/06_external_repro/`.

**What changed since the first version.**

- All 20 requested P0 claims are checked (15 before), plus the eight P1 bug claims. All 80 backlog items are triaged (section 5).
- Results were compared with real Combine wherever a small card could settle the question (section 8).
- Part B is complete: the decoder corpus and fuzzing (7.1), the Asimov audit including other line shapes, 2D, 3D and conditional observables (7.2), a 360-model branch-and-bound campaign with tested fixes (7.3), combinators and numerical normalisation (7.4), and measured facts behind the adoption advice (7.6).
- Eight new findings, `EXT-13` to `EXT-20` (section 4).
- Three checks were added last: `REV-STAT-03` against real Combine (2.3); how exposed a real analysis card is to `REV-STAT-01` (2.1); and the project's two showcase cards, one of them a real analysis, through both tools (8).

**Corrections to the first version.**

| First version said | Correct statement |
|---|---|
| No Combine installation was available. | The project has an oracle container; I had not looked for it. |
| `REV-STAT-01` is a gradient inconsistency. | It moves best-fit values and significances relative to Combine on few-bin cards. On a real 1,786-bin card the effect is negligible (2.1). |
| Fix `EXT-01` by making masked channels contribute nothing to a relaxation. | That is itself unsound. Their private terms must be counted exactly once (7.3). |
| The decoder read 64 of 66 workspaces. | Two of the 66 were not workspaces. On the full corpus it reads 618 of 618 (7.1). |
| Composite signal PDFs can be off by a factor of three in Asimov yield. | The error is two-sided: from −100% to +1,655% (7.2). |
| `REV-STAT-02`, `REV-NUM-07`, `REV-PHYS-02`, `-04`, `-05` not checked. | Checked (2.2, 2.3). |

**Still not done.**

- The Wave 4 code was not read. Nothing here says whether it fixes or repeats a finding.
- Most Combine comparisons use small synthetic cards, each isolating one mechanism. One real analysis card was run through both tools, with one method only (expected significance). Toy-based methods, the physics models and discrete profiling were not compared with real Combine; statements about Combine there come from its source.
- AGENT results without ✓ were not re-executed by me.
- `REV-STAT-03` was run on the binned path only. Its copies in the parametric and discrete stacks, and its second and third sub-claims, are READ only.
- Sub-items not reached: the 13.6 TeV interpolation and κ sign bounds in `REV-PHYS-05`; the impacts and pulls parts of `REV-STAT-07`; the `combine-cards` parts of `REV-PHYS-07`; the frozen Barlow-Beeston part of `REV-STAT-02`; the grid-reading parts of `REV-STAT-05` and `REV-UX-01`; 3D expected limits and floating-background cases in the Asimov audit; compiling public workspaces through their datacards; RooFit's own values for the product layouts in 7.4. Each findings file ends with its own "Not done" list.
- The proposed fixes for branch-and-bound and for the Asimov mesh were tested in harness copies of the algorithms, not in a patched library. The 13–20× figure for `REV-NUM-07` is an attribution estimate, not a patched build.
- Sections 3 and 7.5 and the recommendations in 7.6 are judgement informed by these measurements, not experiments.

---

## 1. Executive verdict

1. **The internal review finds real bugs, but is unreliable about Combine.** In all 20 P0 claims the Rust code does what the review says. Eleven are confirmed in substance, six are real but overstated, and three describe Combine's own behaviour or reference behaviour. Seven of its "Combine does X, we do Y" statements were wrong in whole or in part; each would have produced a fix that moves the tool away from Combine.
2. **One P0 is worse than the review says: `REV-STAT-01` changes results.** On a two-bin shape card with one empty bin whose MC error exceeds its yield, `combine-fit combine` reports r̂ = 0.580 and Z = 0.998 where real Combine reports 0.651 and 1.011, with no warning and exit status 0. The likelihood itself agrees with Combine's to 3 × 10⁻⁸; only the analytic gradient is wrong. The effect scales with the share of the likelihood in such bins: on the repository's one real analysis card (1,786 bins) it appeared in 5 of 60 pseudo-experiments and moved r̂ by 0.03σ at most. The fix is one line.
3. **The review's plan was not followed, and that is now the main problem.** The backlog prescribed a bug sprint (H1) and an architecture foundation (H2) *before* Wave 3. Instead, Wave 3 added about 34,000 lines on top of an engine that is byte-identical to `v0.5.0`. Every engine P0 is therefore still present in `v0.6.0`. Of the 80 items, one is half fixed and four are partly built; the rest are not started.
4. **Wave 3 copied bugs.** The inference procedures were duplicated from `stats.rs` into `parametric.rs` and `discrete.rs` (about 1,800 lines). The `REV-STAT-03` defect now exists at three sites.
5. **Wave 3 has release-blocking defects of its own.**
   - **Branch-and-bound is unsound.** On the default `Auto` path it returned the wrong envelope winner after evaluating 1 of 128 combinations, shifting the reported best fit by half its 68% half-width. In 360 random models it was wrong in 6 of 96 that contain a masked counting channel and 2 of 26 that have a second minimum, and never otherwise.
   - **The continuous Asimov dataset mis-integrates narrow peaks.** Against real Combine on the same cards, the median expected limit is 10.5% low for a 0.5 GeV Gaussian on a 900 GeV range, 61% low at higher background, and between 15% low and 3.8 times too high for a two-Gaussian signal. For peaks that the mesh resolves, the two tools agree to 0.1%.
   - **`GenericPdf` normalisation is silently wrong for narrow peaks.** A "normalised" density of 10⁶⁵ is returned as a success.
6. **Post-fit uncertainty bands are wrong in two ways, both confirmed against Combine.** The band is 32% too wide when MC statistical errors are 10% of the yield (10.80 against 8.08). For a masked channel it is 23–47% too narrow and depends on the hidden data (6.17 or 4.69 against 8.01).
7. **The binary workspace decoder is robust, with two gaps.** It read 618 of 618 real workspaces written by ROOT 5.22 to 6.40, with values that match independent readers, and neither hung nor panicked uncontained in 3.9 million mutated inputs. But four changed bytes can make it request 17 GB, and 26 classes used by public CMS workspaces are unsupported, including the whole binned `autoMCStats` family.
8. **Special functions and analytic PDFs are solid.** 669 edge cases against 60-digit references showed no physically relevant error in the closed forms, and the per-event-error product (m4ℓ | σ_m) is exact to 10⁻¹⁴.
9. **Where no defect is triggered, the tool agrees with Combine to 0.1% or better.** On the project's two showcase cards, one of them a real 1,786-channel analysis, the expected significance agrees to 5 × 10⁻⁵, and the real card took 6 seconds against about 15 minutes for Combine in the oracle container. Fully static binaries build offline and run on EL9. The drop-in command line is further from parity than the numbers are: 17 of 43 tested behaviours differ.
10. **The backlog over-invests in new methods and architecture and under-invests in verification.** 43 of 80 items are BEYOND-COMBINE or ARCHITECTURAL. None asks for the generic self-consistency tests that would have caught the worst defects here mechanically. My triage: 26 approve, 24 reprioritise, 29 defer, 1 already fixed in part.
11. **Recommendation:** stop adding methods for one release. Fix the gradient, the post-fit bands, branch-and-bound and the Asimov generator; make the front end report fit quality; add a property-test tier and a regenerable Combine oracle. Then unify the three inference stacks behind one trait so each fix lands once. Do not do the 6-crate split or the full error-type migration now.

---

## 2. Part A.1 — P0 spot-checks

All 20 requested claims are now checked. Because the engine files are byte-identical to `v0.5.0`, the internal review's line numbers are still exact there, and "already fixed" is ruled out for every claim located in those files.

| Claim | Verdict | Level | Evidence |
|---|---|---|---|
| `REV-STAT-01` / `REV-NUM-02` zero-count BB-lite gradient | **Confirmed, and it changes results** | RUN, COMBINE | Analytic ∂NLL/∂r = +0.3000, central difference = +0.2400. On a two-bin card the front end reports r̂ = 0.580 where Combine reports 0.651. On the repository's real 1,786-bin card the effect is at most 0.03σ. See 2.1. |
| `REV-STAT-02` yield uncertainties, `jacobian()` | **Confirmed** (one citation wrong) | AGENT ✓, COMBINE | Post-fit band 32% too wide on a one-bin card (10.80; Combine 8.08). Two-POI counting cards get totals about 2× too large. A masked channel's band depends on its hidden data and is 23–47% too narrow (new `EXT-13`; Combine 8.01, `combine-fit` 6.17 or 4.69). See 2.2. |
| `REV-STAT-03` expected-limit wrong branch | **Confirmed and replicated; real Combine prints the same** | RUN, COMBINE | `src/stats.rs:495-496` squares `s_q` without checking its sign. Same code at `src/parametric.rs:3497-3498` and `src/discrete.rs:2650-2651` (READ). Default CLs is unaffected (`s_q` > 0 for all five quantiles). With `--rule Pmu`, `s_q` = −0.315 at the −2σ quantile and the front end prints a positive limit, 0.2508; real Combine prints 0.2441, because its code squares the same quantity. See 2.3. |
| `REV-STAT-04` `--floatOtherPOIs` DoF, stale results | **DoF: Combine's own behaviour. Stale intervals: confirmed, but Combine is no better on the same card** | READ, AGENT ✓, COMBINE | See 2.3. |
| `REV-STAT-05` HybridNew | **Confirmed in the main** | RUN, AGENT ✓ | Zero surviving toys print `Significance: inf +/- 0` for a 2.9σ excess. See 2.3. |
| `REV-NUM-01` Poisson NLL cancellation | **Real, severity overstated** | READ | `src/model.rs:1879-1889` sums `mu - n ln mu` with no offset. At 10⁸ events per bin over 100 bins the NLL is of order 10¹¹, so rounding noise is about 10⁻⁵–10⁻⁴: it disturbs tight EDM tolerances, not physics results. Cheap to fix by subtracting the saturated term. P1, not P0. |
| `REV-NUM-03` Newton polish | **One part confirmed, two parts not silent** | READ, AGENT ✓ | The fixed finite-difference step is a real defect: a parameter of natural size 10⁻⁵ gets an error 200× too small on a fit reported as converged. The saddle exit and the stale Hessian both end with `converged = false`. See 2.3. |
| `REV-NUM-04` L-BFGS-B | **Challenge stands** | READ, AGENT | No wrong `converged = true` could be constructed. The weaknesses found are elsewhere (bound handling, line search). See 2.3. |
| `REV-NUM-07` 30–300× performance | **Mechanism confirmed, headline number not** | AGENT | The O(M²B) loop is real and worth 13–20× at 64 shape nuisances per template, under 2.3× at 4. Nothing supports 300×. See 2.3. |
| `REV-ARCH-01` stale single-POI assumptions | **Confirmed for `jacobian`** | AGENT, READ | The analytic branch is reachable with two POIs and wrong (2.2). `Morph { param: usize::MAX }` at `src/shapes.rs:609` read only. |
| `REV-ARCH-05` panics, parser recursion, wildcard backtracking | **All three mechanisms confirmed; severity overstated** | RUN, AGENT ✓ | A `rateParam` process glob with 10 stars takes 10.5 s to fail to match, over 30 s with 12. The formula parser overflows the stack between 3,125 and 3,319 nested parentheses; the TOML, JSON, HS3 and selector parsers are bounded. Explicit panic sites: 92 at `v0.5.0`, 96 now (the review's 95 is right); 14 bad-input CLI probes produced no panic. Denial of service on self-authored input: P1. |
| `REV-UX-01` README and batch-script | **README part already fixed; batch-script part still present** | READ / RUN | The seven quick-start commands and the stale "Not yet" sentence were rewritten in `v0.6.0`. `batch-script` still writes a non-executable worker and creates `logs/` inside the job that Slurm needs it for. The `hybrid-grid merge` sub-claim was not checked. |
| `REV-UX-04` `hybrid-limits --expected` prints observed | **Confirmed, and wider than stated** | RUN, AGENT | Every search mode prints an observed limit under `--expected` and writes it as a second row of the `limit` tree; only the grid-read mode is clean. |
| `REV-UX-10` plotting bugs | **All five confirmed** | AGENT | More than 60 bins: no stack plot is written, silently. The `contains("SMS")` filter (`src/plots/mod.rs:701`) stacks a non-SMS signal on the background. `TChiWZ` label, pulls axis and occluded impact bars confirmed by reading. |
| `REV-PHYS-01` negative-integral templates | **Confirmed** | READ | `scale_shape` is 0 when `integral <= 0` (`src/shapes.rs:499`), the template is dropped (`:616`), and bins are clamped per process before summation (`src/model.rs:441-444`). No error or warning. |
| `REV-PHYS-02` STXS/SMEFT scaling | **Confirmed, both parts** | AGENT ✓ | A bin-matched process gets no decay or width scaling: `ggH_0J_hgg` stays at 10.000 for cHW = 1, where the factorised formula gives 8.129. `STXStoEFTModel` silently runs the Warsaw-basis preset. See 2.3. |
| `REV-PHYS-03` `gmN` failures | **Confirmed, all three parts** | AGENT ✓, COMBINE | Combine accepts the `rate -1` card that `combine-fit` rejects, and raises an error on the `gmN 0` card for which `combine-fit` returns 5× the yield. See 2.3. |
| `REV-PHYS-04` `[nofloat]`, `flatParam`, `lnU` freezing | **Mostly not a deviation from Combine** | AGENT, COMBINE | Real Combine also floats `[nofloat]` parameters in fits, and its source includes `lnU` in `allConstrainedNuisances`. Two narrow differences remain. See 2.3. |
| `REV-PHYS-05` SM Higgs coupling models | **Mixed** | AGENT | Dead `MH` POI confirmed for the coupling models. `BRinv + BRundet` is Combine's own algebra. Combine does not support VH weighting at all. See 2.3. |

### 2.1 `REV-STAT-01` — reproduction and comparison with Combine

**The defect (RUN).** A two-bin shape card with `autoMCStats 0`. Bin 1 observes 0; background is 0.8 ± 1.0, so the yield is below the MC variance and the Barlow-Beeston nuisance is pinned (`Model::warnings` reports the kink itself).

```
r = 0:    d/dr  analytic = +0.300000000   central-diff = +0.240000000
r = 0.2:  d/dr  analytic = +0.308923668   central-diff = +0.266958102
r = 0.5:  d/dr  analytic = +0.321582594   central-diff = +0.306464621
r = 1:    d/dr  analytic = +0.341107417   central-diff = +0.341107417   (bin no longer pinned)
```

The cause is at `src/model.rs:1850-1864`. For a pinned zero-count bin the NLL contribution is ½(V/T)², with V the expected yield and T the MC error, so its derivative with respect to the yield is V/T². The code uses that formula only when V < 0 and keeps `pull = 1.0` for V ≥ 0, with the comment "keep Combine/Python-reference pull = 1.0 for backwards compatibility". Combine has no analytic gradient to be compatible with; it differentiates the profiled NLL numerically. The value 0.24 is exactly 0.3 × V/T² = 0.3 × 0.8.

**The NLL value is right; only the gradient is wrong (COMBINE).** A 41-point profile scan of the same card in real Combine and in `combine-fit` agrees to 3 × 10⁻⁸ in ΔNLL over r ∈ [−1.2, 2.0], once both are referred to the same point. So the likelihood is the one Combine computes, and the minimiser is being steered away from its minimum.

**What that does to results (RUN, COMBINE).** Three cards, each run through real Combine, through `combine-fit combine …` with the same command line, and through a gradient-free minimisation of `combine-fit`'s own `Model::nll` (nested golden section; harness `ext_live_stat01_min.rs`).

| Card | Real Combine | Gradient-free minimum of `combine-fit`'s NLL | `combine-fit` front end |
|---|---|---|---|
| **A.** Two bins, data (0, 5); the empty bin has background 0.8 ± 1.0 | r̂ = −1.645 (−0.355/+2.636) | r̂ = −1.646 | r̂ = −2.000 (−0.000/+3.020), the lower bound. The library reports `converged = true`, EDM 1.5 × 10⁻¹⁷, at a point where the true slope is −0.056 and the analytic one +0.186. |
| **B.** Five empty bins (background 0.8 ± 1.0 each) and a control bin | r̂ = −0.803 (−0.197/+0.452); observed limit 0.5364 | r̂ = −0.806 | r̂ = −0.806 (−0.194/+0.454); observed limit 0.5358 |
| **C.** One empty bin with background 3 ± 3 and signal 2; one bin with data 10, background 5, signal 4 | r̂ = +0.651 (−0.644/+0.684); Z = 1.011; observed limit 1.930; median expected 1.523 | r̂ = +0.651; Z = 1.012 | r̂ = +0.580 (−0.580/+0.754); Z = 0.998; observed limit 1.913; median expected 1.515 |

- Commands, identical for both tools: `-M MultiDimFit --algo singles` with the r range [−2, 2], [−1, 3] and [0, 20] for A, B and C; `-M AsymptoticLimits`; `-M Significance`. Transcripts: `live/outputs/stat01_cards_*_transcript.txt`. Combine's own r̂ is reproducible to about 0.01 on these cards: an earlier run, whose exact options I did not log, gave −1.632, −0.805 and +0.654.
- The wrong gradient has the right sign and is too large by the factor T²/V. It therefore over-pushes the fit in whatever direction empties the pinned bins.
- When the minimum sits at the V = 0 kink, as in card B, nothing changes. When pinned bins are balanced against other bins, as in A and C, the fit stops short of the minimum or runs to a bound.
- Card C is not exotic: a bin is pinned when it observes nothing and its MC variance exceeds its yield, which is what one or two MC events with weights above 1 produce in an empty data bin.
- The gradient-free minimum agrees with Combine in all three cases, so the fix is confined to the gradient.

Three things in the same runs make this harder for a user to notice:

- On card C the native `fit` command prints `L-BFGS-B: … ABNORMAL: LINE SEARCH FAILED` and `EDM above tolerance`. The Combine front end prints `r : +0.580 -0.580/+0.754 (68%)` and `Significance: 0.997773` with no warning and exit status 0 (`EXT-15`).
- On card A the grid scan wrote ΔNLL = 0.000000 for eight points that lie up to 0.0098 *below* the reported best fit. Negative values are clamped (`src/multidim.rs:1051`, `:1436`), so a plotted scan looks healthy.
- The pinned-bin warning prints the yield where it says `sqrt(yield)`: "MC error (3.24) exceeds sqrt(yield) (4.34)".

**How much it matters on a real card (RUN).** The repository's `cms_combine_showcase/` holds one real analysis card: 1,786 single-bin channels, 21 processes, 88 `lnN` nuisances, 8 `rateParam`s and `autoMCStats 0` on every channel. Its observation is pseudo-data, so I threw background-only pseudo-experiments from it (harness `ext_live_card_exposure.rs`, output `live/outputs/realcard_exposure_60toys.txt`).

- *Exposure.* 100 of the 1,786 bins have an MC variance above their yield, but each of those expects more than one event and is rarely empty. A pseudo-experiment has 25 empty bins on average and 0.02 pinned ones at the nominal point. A negative r raises that number, because it empties signal-rich bins.
- *Fits.* 60 pseudo-experiments with r free in [−5, 20]. After each library fit, the crate's own L-BFGS-B was restarted from the library's answer with a central-difference gradient of `Model::nll`. Five fits ended with one or two pinned bins, all at r̂ < −0.7.
  - In two of the five the library had stopped above the minimum of its own NLL, by 1.3 × 10⁻³ and 0.8 × 10⁻³. One was reported as converged, with an EDM of 5.6 × 10⁻¹¹, and its r̂ was off by 0.001σ. The other was reported as not converged and was off by 0.034σ. The test statistic q(r = 1) changed by at most 0.002.
  - In the 55 fits with no pinned bin the restart lowered the NLL by at most 1.7 × 10⁻⁸ and left r̂ unchanged to five decimals.
- So on this card the defect appears in about one pseudo-experiment in twelve and its effect is negligible, because one or two pinned bins carry little weight among 1,786. The effect grows with the share of the likelihood that sits in pinned bins: large on the few-bin cards above, small here. An analyst can tell in advance by counting the bins whose MC variance exceeds a yield of order one.
- The same run checks the analytic gradient at scale. With 97 parameters and 28,824 cells, a finite-difference minimiser found nothing to improve whenever no bin was pinned.

**Fix.** Use V/T² for every pinned bin (one line), then add the finite-difference gradient test of section 3.1 so that it cannot return.

### 2.2 `REV-STAT-02` — post-fit yield uncertainties

Details: `06_external_repro/findings/p0diag.md`.

- **(a) Barlow-Beeston cross-covariance dropped: confirmed (AGENT ✓, COMBINE).** One bin, 100 observed, background 100 ± 10 from MC statistics, a 10% `lnN`. The correct post-fit uncertainty on the total is 8.165 (two priors of 10 each combined with a measurement of 10). `combine-fit diagnostics` reports **10.8012**. Real Combine's `FitDiagnostics --saveShapes --saveWithUncertainties` gives 8.08 with 2,000 toys. The tool's own `--toys` path gives 8.16, so its two modes disagree with each other.
  - Cause: the linear branch (`src/diagnostics.rs:955-963`) takes the Jacobian from `cell_yields` alone and adds the MC term as if independent; the slope of the profiled bin parameter with respect to the other nuisances, which the toy branch does apply (`:771-788`), is missing.
  - Size: +1% when the MC error is 1% of the yield at this statistics, +7.6% at 3%, +32% at 10%. In every case tried the band came out too wide, never too narrow.
- **(b) `jacobian` analytic branch with more than one POI: confirmed (AGENT).** `src/diagnostics.rs:41` falls back to finite differences only when templates, formulas or `cell_stats` exist. A counting card with `multiSignalModel` and two POIs therefore takes the analytic branch, which assigns every signal cell's derivative to the *last* parameter (`:85-93`). On a two-bin, two-signal card the reported total uncertainties are 11.16 and 9.78 where the data fix them at √30 = 5.48 and 5.00; per-signal uncertainties are 15% too small. Shape cards and the single-`r` model are unaffected.
- **(c) Masked channels: confirmed for `diagnostics`, as a wrong uncertainty (RUN, COMBINE).** This is `EXT-13` in section 4. Two-channel shape card, signal region masked, run twice with different signal-region observations through `-M FitDiagnostics --setParameters mask_SR=1 --saveShapes --saveWithUncertainties`. The fit and all central values are identical, as they should be, but `combine-fit` reports a signal-region background uncertainty of 6.17 / 4.25 with hidden counts (61, 37) and 4.69 / 2.97 with (347, 263). Real Combine reports 8.01 / 5.38 in both runs (2,000 toys; the exact values are 8.04 / 5.53). The native `diagnostics --mask` command gives 6.16 / 4.24 and 4.68 / 2.94.
  - Cause: the profiled Barlow-Beeston response `s_x` uses the observed count without checking the channel mask (`src/diagnostics.rs:646`).
  - The same run prints the masked region's observed counts and z-scores (+21.97σ) and a saturated χ² over all bins, masked ones included (1,426 over 4 bins), which is not a statement about the fit that was done.
  - On blinding: real Combine also stores the masked channel's `data` graph in its output file, so a mask is not a blinding mechanism in either tool. The terminal summary should still mark masked bins and leave them out of the χ².
  - The line the internal review cites (`src/postfit_shapes.rs:552-556`) is unrelated: it rejects Barlow-Beeston parameter names in `--freeze`.

Fix for (a) and (b) together: always differentiate `cell_yields` numerically, and add the profiled-bin response to each row using the slopes the toy branch already computes.

### 2.3 Notes on the other claims checked in this revision

**`REV-STAT-03`** (RUN, COMBINE; transcripts `live/outputs/stat03_pmu_*.txt`).
- The internal review files this as a weakness inherited from Combine, and that is what it is. Combine's band search uses `0.5 * pow(N + normal_quantile_c(...), 2)` (`src/AsymptoticLimits.cc:467` in the oracle container), so the sign of s_Q is lost there as well.
- Counting card, `-M AsymptoticLimits --run blind --rule Pmu`, both tools:

  | | −2σ | −1σ | Median | +1σ | +2σ |
  |---|---|---|---|---|---|
  | Real Combine, 95% CL | 0.2441 | 0.5428 | 1.5625 | 2.8316 | 4.3144 |
  | `combine-fit combine`, 95% CL | 0.2508 | 0.5419 | 1.5611 | 2.8295 | 4.3144 |
  | Real Combine, `--cl 0.9` | 0.5638 | 0.5662 | 1.1641 | 2.3349 | 3.7297 |
  | `combine-fit combine`, `--cl 0.9` | 0.5674 | **0.2277** | 1.1609 | 2.3361 | 3.7256 |

- At 95% CL both tools print a positive −2σ limit where a CLs+b limit with r ≥ 0 should be 0, which is the fix the internal review proposes.
- At 90% CL both are wrong, differently. `combine-fit`'s bands are out of order (−2σ above −1σ). Combine's −1σ value is stuck at its −2σ value, because it searches each band upwards from the previous one (`:436-437`). `combine-fit`'s 0.2277 is the value the formula prescribes for that quantile.
- So this is a real defect, shared with Combine, in a non-default mode. Fix it in the native commands at all three sites. In the front end it is a case for the quirk policy of section 7.6, not for a silent change.
- Not run: the copies in the parametric and discrete stacks, and the review's second and third sub-claims (the fall-through with a non-zero injected signal, and the convention at q = 0), which I confirmed by reading only.

**`REV-STAT-04`** (`findings/p0stat.md`).
- *Degrees of freedom.* `src/multidim.rs:391-394` uses `K + n_other`. Combine does the same: `src/MultiDimFit.cc`, both on its `main` branch and in the oracle container, uses `n+nOtherFloatingPoi_` at lines 909, 950, 1003, 1027, 1130, 1156 and 1169. Statistically wrong, but "fixing" it silently breaks drop-in parity (section 7.6). It feeds contour levels and p-values for `contour2d`, `cross`, `grid`, `random`, `fixed` and from-file points, plus a duplicate formula at `:1043`; `singles` and `impact` do not use it.
- *Stale results after a deeper minimum (AGENT ✓).* The block at `:992-1058` updates the best fit and every ΔNLL but not `singles_intervals`, `contours` or `impact`. On a card with two minima, `combine-fit combine -M MultiDimFit … --algo singles -P r --setParameters r=1` prints `r : +1.122 -0.560/+2.547`, while the same card without `-P r` prints `+3.021 -2.262/+0.520`. The first path reports a minimum the library itself has recorded as not global, and prints no warning.
- *What Combine does with the same card (COMBINE).* With `-P r --setParameters r=1` real Combine prints `r : +1.122 +0.928/+2.417`, the same local minimum with a lower "error" of the wrong sign. Without it Combine prints `+3.022 -0.972/+0.517`. So the start-point dependence is shared. What differs is the default path's lower error: Combine stops at the nearest crossing (2.05), `combine-fit` at the outermost crossing of a disjoint 68% set (0.76). Neither is wrong, but an analyst comparing the two tools will see −0.97 against −2.26.
- `contour2d` after a deeper minimum: confirmed, small effect in the test (68% extent [0.254, 3.797] against [0.285, 3.770]). `impact`: never recomputed (READ), but the scan could not be made to find the deeper minimum.

**`REV-STAT-05`** (`findings/p0stat.md`).
- *Zero surviving toys (AGENT ✓).* `src/toys/hybrid_new.rs:323-336` uses the Wald error √(p(1−p)/n), which is 0 at k = 0, and `is_converged` accepts it (`:381`). `combine-fit combine -M HybridNew sig13.txt --testStat MLZ -T 100` prints `Significance: inf +/- 0 (p-value = 0 +/- 0, q0_obs = 8.28775)`; the asymptotic significance of that card is 2.88. Six of eight seeds at 500 toys give the same. The internal review's "5.33" at k = 1 is wrong; the value is 1.73.
- *Bracket lock-in (RUN, AGENT).* At 200 toys per point, 2 of 20 seeds end at `max_iters` with a reported error of 10⁻¹², and the seed-to-seed spread of the limit (0.053) is about five times the median reported error. At the default 500 toys per point it did not happen in 20 seeds and the errors are roughly right. The `.min(0.5*dr)` cap does not drive the search; it only truncates the reported error.
- *`--testStat MLZ` (AGENT).* Silently turns the job into a q0 significance, overriding `--singlePoint`.
- *LEP test statistic (AGENT).* Each toy's statistic depends on its own fluctuated global observables, which differs from Combine; data and toys use the same definition, so "contamination" overstates it.

**`REV-NUM-03`** (`findings/p0num.md`).
- *Fixed step 10⁻⁵ in `hessian_fg` (AGENT ✓).* Two-bin cards with one `rateParam` R whose exact error is known:

  | R̂ | reported error / exact | `converged` |
  |---|---|---|
  | 1, 10⁶ | 1.000 | true |
  | 10⁹ to 10¹¹ | 0.95 to 1.06 | true |
  | 10¹² | NaN (the step is below the spacing of doubles) | false |
  | 10⁻⁴ | 0.995 | true |
  | 10⁻⁵ | **0.0049** | **true** |
  | 10⁻⁶ (range [0, 1]), 10⁻⁷, 10⁻⁹ | **3.3, 10, 100** | true |

  Small-scale parameters are the dangerous side: the error is wrong by orders of magnitude and nothing says so. A step relative to the parameter's scale fixes it.
- *Saddle exit.* The loop can leave on a negative EDM (`src/fit.rs:744-745`), but the final flag also requires a positive smallest eigenvalue (`:808`), so the fit is reported as not converged.
- *Stale Hessian.* Happens only when `max_newton` runs out after an accepted step; `converged` is then false. Not reachable with the default of 50.
- *Side finding (`EXT-16`).* A converged fit can report `r = 10.000000 ± NaN` when another parameter sits on its bound with zero curvature, because the covariance is the inverse of the full Hessian (`src/fit.rs:810`) instead of its free block.

**`REV-NUM-04`** (`findings/p0num.md`). Replacing `sy > eps * y·y` (`src/lbfgs.rs:232`) with the reference form changed no result on any test problem. `ftol` matches scipy's. Two real weaknesses were found instead: L-BFGS-B stops at the first bound it hits with a projected gradient of 10 where scipy converges, and the line search fails at iteration 0 on very stiff problems (condition number ≥ 10¹⁵). In both cases the Newton stage rescues the fit or it is flagged as not converged. Robustness work, P2.

**`REV-NUM-07`** (`findings/p0num.md`). Synthetic shape cards with M shape nuisances on a template of B bins.
- `nll_and_grad` scales as M^1.75 and B^0.98. At M = 64 a shape card is 40× slower than an `lnN` card with the same number of parameters.
- An O(MB) adjoint version of the loop at `src/model.rs:2041-2048`, written in the harness and agreeing with the library gradient to 8 × 10⁻¹⁴, would give 13–20× at M = 64, 4–6× at M = 16 and under 2.3× at M ≤ 4.
- The double eigen-decomposition and LU inverse cost 1.5–1.7× of the tail of a fit; minor.
- Newton-stage Hessians take 19–78% of fit time, so skipping them at profiled scan points saves at most 4.5× per point.
- "30×" is plausible only above about 100 shape systematics per template with both changes; nothing measured supports 300×. No patched library was built.

**`REV-PHYS-02`** (`findings/p0physm.md`). In `apply_stxs_eft`, a process that matches a `bins` rule gets the production polynomial only (`src/physics_model/builtin.rs:3144-3149`); the decay and total-width factors are applied only when no bin matched (`:3152-3176`). Combine's `STXStoSMEFTModel` always multiplies by partial width over total width. With `preset=stage1_2_smeft`, `ggH_0J_hgg` therefore has no sensitivity to cHW or cHB (yield 10.000 at cHW = 1 and at cHB = 1, against 8.129 and 4.208). `STXStoEFTModel`, a separate HEL-basis model in Combine, is aliased to the Warsaw preset (`:65`, `:2770`, `:3006`). The preset's coefficients are written in the Rust source and were not compared with Combine's data files.

**`REV-PHYS-03`** (`findings/p0physc.md`).
- *`gmN` with `rate -1` on a shape process.* `combine-fit` stops with `cr: alpha x N = 20 but the rate is -1` (`src/datacard.rs:905-911`). Real Combine's `text2workspace.py` accepts the card (COMBINE).
- *`gmN 0` with a non-empty template.* `combine-fit` gives 0.5 in each of five bins (2.5 in total, flat) where α·θ = 0.5 distributed like the template is meant (`src/shapes.rs:637`). It happens only when the process has neither `autoMCStats` nor a shape systematic. Real Combine refuses the card: `Mismatch in normalizations for bin ch, process bkg: rate 0.000001, shape 20.000000` (COMBINE).
- *`combine-cards`.* Drops a nuisance, and any `lnN` on a zero-rate process, that Combine keeps. The numerical effect in the test was 0.2%.

**`REV-PHYS-04`** (`findings/p0physc.md`). The mechanics are as the internal review describes, but Combine does the same in two of three cases: one checked in real Combine, one read in its source.
- `[nofloat]` parameters float in fits in Combine as well (COMBINE). On a counting card with `bsys[nofloat] lnN`, fitting `bsys` with r fixed gives `+3.786 -0.806/+0.744` in real Combine, with the flag and without it; `combine-fit` gives `+3.786 -0.811/+0.748` for both. According to its source Combine pins such parameters only inside HybridNew with the LHC-style test statistic. The internal review's proposed test ("stays fixed at 0") would encode the wrong behaviour.
- Combine's `allConstrainedNuisances` set includes `lnU` and `shapeU`, so freezing them matches Combine.
- Real differences: a `rateParam` that also has a `param` line does not get the `flatParam` attribute, so `--freezeWithAttributes flatParam` skips it; `src/workspace/compile.rs:4423` freezes `[nofloat]`, unlike Combine; HybridNew ignores the flag. All small. P2.

**`REV-PHYS-05`** (`findings/p0physm.md`).
- *Dead `MH` POI: confirmed for the coupling models.* ∂NLL/∂MH is exactly 0 and the CLI reports `MH = 125 -5/+5`, the whole allowed range, with no warning. From Combine's branching-ratio splines the yield should move from 5.50 to 6.16 between 120 and 130 GeV. For `defaultModel` Combine is flat in MH too.
- *`xs_VH`.* The Rust code weights VH by the VBF ratio 0.364 where Combine's cross-section tables give 0.642 (13–17% on the VH yield at κ = 2). But Combine's κ models do not weight VH at all; they raise "Production VH not supported". This is an extension with a questionable constant, not a deviation.
- *`BRinv + BRundet ≥ 1`.* Same algebra and bounds as Combine. The hazard is real (a yield of −2.0 at a sum of 1.2, no warning) but shared.
- *Process-name parsing.* Combine rejects the names the review lists too. Separately, `combine-fit` silently accepts names for which Combine raises an error (for example `cat_hzz/ggH_hgg_2018` is read as H→ZZ).
- Items 3 (13.6 TeV interpolation) and 5 (κ sign bounds) of the claim were not tested.

### 2.4 The eight P1 bug claims

Not requested in the brief, but needed for a complete triage. Details: `findings/sweepbugs.md`. Levels are AGENT throughout; sub-items marked READ there were not executed.

| Claim | Verdict | Main points |
|---|---|---|
| `REV-STAT-06` | Partly | Confirmed by reading: toy draws are clamped to the bound instead of redrawn; `saturated()` omits `constr` penalties; GoF samples asymmetric `param`s symmetrically. Generating toys at r = 0 is Combine's default, not a defect. |
| `REV-STAT-07` | Mostly confirmed | Feldman-Cousins hard-codes μ ≥ 0 and drops islands (READ). `bin_z` returns NaN at b = s = 0 and is non-monotone in b (RUN). The `fit_s` z-score item is documented design. Impacts and pulls sub-items not checked. |
| `REV-NUM-05` | **Confirmed** | A `sqrt(r)` card gives NLL = +∞ at r = 0. `brentq` returns `Ok(5e-13)` when the function is NaN (the true root is 0.3). `poisson_errors(NaN)` does not terminate. |
| `REV-NUM-06` | Low value | The 38σ underflow ends in an explicit error, and the kinks are the same as Combine's. |
| `REV-PHYS-06` | Partly | `$CHANNEL` is not substituted in the shapes *file path*; Combine substitutes it (RUN). A zero-integral Down template aborts in Combine too ("Bogus norm"). |
| `REV-PHYS-07` | Partly | Confirmed: `constr` arguments not renamed, unanchored `turnoff=`, `r param` with a non-zero lower bound rejected. `flip` and `rateParam *` match Combine. |
| `REV-PHYS-08` | Confirmed | By reading and a hand calculation (normalisation drift 0.667). |
| `REV-PHYS-09` | Partly | Zeroth-order ridge and the `--allow-negative` default confirmed; the L-curve axis item is wrong. |

### 2.5 Overall reading of the P0 list

- **False positives about the Rust code:** none. In all 20 claims the code does what the internal review says it does.
- **Confirmed in substance (11):** `REV-STAT-01`, `-02`, `-03`, `-05`, `REV-NUM-02`, `REV-ARCH-01`, `REV-UX-04`, `-10`, `REV-PHYS-01`, `-02`, `-03`.
  - One of these, `REV-STAT-03`, is shared with Combine, as the review itself says; real Combine prints the same −2σ value (section 2.3).
- **Real but overstated or only partly right (6):** `REV-NUM-01` (severity), `REV-NUM-03` (one of three parts is silent), `REV-NUM-07` (13–20×, not 30–300×), `REV-ARCH-05` (severity), `REV-UX-01` (half fixed), `REV-PHYS-05` (two of four tested items).
- **Not a deviation from Combine, or reference behaviour (3):** `REV-STAT-04` (degrees of freedom), `REV-NUM-04`, `REV-PHYS-04`.
- **Worse than described:** `REV-STAT-01` (it moves best-fit values, section 2.1), `REV-STAT-03` (three copies), `REV-UX-04` (all search modes), `REV-STAT-02` (the masked-channel part is a wrong uncertainty, `EXT-13`), and duplication in general (`REV-ARCH-12` listed 6 cases; there are now about 40 near-duplicate pairs, section 7.5).

**A pattern worth acting on.** The internal review is reliable about what `combine-fit` does and unreliable about what Combine does. Statements of the form "Combine does X, we do Y" turned out to be wrong, wholly or in part, for `REV-STAT-04`, `REV-PHYS-04`, `REV-PHYS-05`, `REV-PHYS-06`, `REV-PHYS-07`, `REV-STAT-06` and `REV-NUM-06`. Each of those would have produced a "fix" that moves the tool *away* from Combine. Before any parity-motivated change is made, run the card in Combine. The project's own oracle container makes that a one-minute check (section 8).

---

## 3. Part A.2 — Prioritisation and ROI

### 3.1 What actually multiplies force

1. **Fix the engine once, then make it impossible to fix it three times.** The procedures in `stats.rs`, `parametric.rs` and `discrete.rs` are 0.9–1.0 token-similar for CLs, bracketing, significance and the profile cache. A trait over the three kernels (section 7.5) turns every future statistical fix into one edit.
2. **A property-test tier.** Four generic checks would have caught the worst defects in this report with no physics knowledge:
   - finite-difference versus analytic gradient at random points on every fixture (`REV-STAT-01`);
   - Asimov closure, Σ(weights) per component against the analytic yield (`EXT-03`, `EXT-04`, and the normalisation failure `EXT-14`);
   - branch-and-bound versus exhaustive on every model with at most 64 combinations (`EXT-01`, `EXT-02`);
   - invariance: nothing reported for a masked channel may change when its observed counts change (`EXT-13`), and the linear and toy uncertainty bands must agree on a linear model (`REV-STAT-02`).
   The current 401 tests pass with all of these defects present, because they are example-based. The first three were written as harnesses for this review and can be lifted into the test suite almost as they are.
3. **An oracle that runs in public CI.** Committed golden vectors from Combine, plus pyhf as a live second implementation for binned cards via the HS3/pyhf codec (`REV-PHYS-16`). That makes `REV-PHYS-16` a testing asset, not only an interoperability feature.
   - The project already has the oracle: a Combine container that its own tests cite. Every Combine number in this report came from it, at one to three minutes per card (section 8).
   - What is missing is a committed script that regenerates the reference numbers, so that each one can be traced to a card, a command and a Combine version.
   - The same container settles parity questions. Seven "Combine does X" statements in the internal review were wrong, wholly or in part (section 2.5); each would have cost one run to check.
4. **Exact Hessian-vector products, written once on the trait** (`REV-NUM-09`), feeding an O(N) Hesse (`REV-NUM-12`). This is the one numerics investment with a clear payoff on 1,000-nuisance fits.
5. **Measure before optimising.** The one performance claim that was measured (`REV-NUM-07`, "30–300×") came out at 13–20× for templates with 64 shape nuisances and under 2.3× for templates with 4 (section 2.3). The adjoint loop is worth doing; the rest of that item, and `REV-NUM-08`, `-10`, `-11`, should wait for a benchmark on a real card.

### 3.2 The 6-crate workspace split (`REV-ARCH-13`)

**Recommendation: defer. Break one cycle, keep one library crate, and add at most a Python crate later.**

- The stated pain is not present today. A release build of the library takes 44 s and the full test suite builds and runs in under a minute on a laptop.
- The three cycles (`cards`↔`datacard`, `model`↔`shapes`, `selector`↔`snapshot`) are real (READ), but cycles inside one crate are legal and harmless. Only `model`↔`shapes` is worth breaking now, because it pulls ROOT I/O into the core; the proposed data-transfer struct does that without a crate boundary.
- Splitting before narrowing the public surface freezes the wrong boundaries. With 56 public modules and 1,260 public struct fields at `v0.6.0` (43 and 984 at `v0.5.0`; `REV-ARCH-07`), every internal change becomes a cross-crate breaking change, and crate boundaries remove `pub(crate)`, forcing even more to become public.
- Six published crates mean six version numbers and six release steps for a single-maintainer project.
- The concrete goals are reachable with Cargo features: `plots` already exists; add `cli` and `root-io`. A PyO3 extension must be its own crate anyway, so the end state I would aim for is `combine-fit` (library and binaries, feature-gated) plus `combine-fit-py`.

### 3.3 The full `CombineError` migration (`REV-ARCH-06`)

**Recommendation: keep the idea, cut most of the work.**

- By the same regular expression, `Result<_, String>` signatures grew from 389 at `v0.5.0` to 683 at `v0.6.0`. A full migration is now a 683-signature mechanical change with almost no physics value.
- What users and a Python layer need is the error *kind* at the public boundary. Introduce a small `#[non_exhaustive]` enum of about eight kinds (I/O, datacard with location, ROOT data, unsupported feature, unknown name, numerical, schema, CLI) on `load`, the workspace readers and the CLI entry points, with `From<String>` for everything internal.
- Fix the two places that match on error text now (`src/shapes.rs:352, 392` and `src/combine_cli.rs:1263-1278`), because those are real bugs waiting for a wording change.

### 3.4 Which BEYOND-COMBINE methods matter for real papers

| Method (item) | My view | Reason |
|---|---|---|
| Gamma / full Barlow-Beeston (`REV-STAT-08`) | Worth doing, after the engine fixes | Low-statistics MC bins are everywhere and the Gaussian "lite" form is known to degrade there. Needs an oracle to validate. |
| Discrete-profiling bias study, M×M (`REV-STAT-13`, built) | Matters | Bias studies are mandatory for parametric-background analyses. It rests on the envelope search, so `EXT-01` and `EXT-02` come first. |
| Common-random-number / importance-sampled HybridNew (`REV-NUM-15`) | Matters | Directly addresses the seed-to-seed spread measured in section 2.3 (five times the reported error at 200 toys per point); importance sampling is how 5σ toy p-values are made affordable. |
| Continuation (warm-started) scans (part of `REV-STAT-14`) | Matters | Robustness of every likelihood scan. |
| Yield bands by sampling (`REV-STAT-12`) | Useful, after `REV-STAT-02` | Every paper has post-fit plots. The existing `--toys` path already gives the right band where the linear one is 32% too wide (section 2.2), so the first step is to make the two agree. |
| 2D look-elsewhere via Euler characteristic (`REV-STAT-15`) | Niche but used | Two-dimensional mass scans. |
| "Asymptotics breakdown" warning (part of `REV-STAT-09`) | Useful as a diagnostic | Tells the analyst when to run toys. |
| PCL, Double-Asimov (`REV-STAT-09`) | Park | PCL was abandoned by the experiments in favour of CLs. |
| Barndorff-Nielsen r*, Bartlett (`REV-STAT-09`) | Park | Higher-order asymptotics do not appear in LHC results; toys are the accepted remedy. |
| Laplace-BMA over discrete choices (`REV-STAT-13`) | Park | The envelope is the collaboration convention; and see `EXT-10`. |
| Orthogonal / Shapley impacts (`REV-STAT-10`) | Park | Not required by any review process. |
| Berger-Boos, multi-island Feldman-Cousins (`REV-STAT-14`) | Park | Rare in high-pT analyses. |
| NUTS / HMC (`REV-STAT-16`) | Park | Bayesian limits are a legacy corner of CMS practice. Wave 4 is already building this; I would not extend it. |
| TRON (`REV-NUM-10`), SSA bytecode/SIMD (`REV-NUM-08`), sparse LDLT (`REV-NUM-11`) | Defer until a benchmark shows the need | No measured bottleneck was presented. |

---

## 4. Part A.3 — Blind spots (new findings)

None of these is in the internal backlog. `EXT-01` to `EXT-12` were in the first version of this report; their evidence levels are updated. `EXT-13` to `EXT-20` are new in this revision.

| ID | Priority | Finding | Level | Section |
|---|---|---|---|---|
| `EXT-01` | P0 | Branch-and-bound counts the private constraint terms of masked binned channels once per discrete channel, so its lower bound is invalid. Wrong envelope winner on the default `Auto` path, after evaluating 1 of 128 combinations. In a 360-model campaign, 6 of 96 models with the trigger got a worse answer. | RUN, AGENT ✓ | 7.3 |
| `EXT-02` | P0 | Branch-and-bound treats a locally converged sub-fit as a global lower bound. Wrong envelope with a floating mass; 2 of 26 models with the trigger. | RUN, AGENT | 7.3 |
| `EXT-03` | P0 | The Asimov quadrature has no peak handling for composite PDFs (`Add`, `Prod`, `Generic`, `Hist`) or for any 2D or 3D channel. For a two-Gaussian signal with a 3 GeV core on a 900 GeV range, the median expected limit is 15% below or 15% above real Combine's depending on the peak position; with a 2 GeV core it is 3.8 times Combine's. | AGENT ✓, COMBINE | 7.2 |
| `EXT-04` | P0 | Even with hints, the signal mass beyond the outermost hint is lost (0.27% for a Gaussian, up to 3% for a Crystal Ball), and the deficit is amplified by √B_eff. For a 0.5 GeV Gaussian on a 900 GeV range the median expected limit is 2.5–10.5% below real Combine's at B_eff = 10⁴ and 61% below at 10⁶. | AGENT ✓, COMBINE | 7.2 |
| `EXT-05` | P1 | The conditional Asimov dataset uses 64 to 127 conditioning events taken by stride in file order (`src/parametric.rs:2706-2707`). The expected limit then depends on the order of events: a 2.3% spread over random orderings, up to 5.5%. | AGENT | 7.2 |
| `EXT-06` | P1 | A corrupted file can make the workspace reader request up to 17 GB (three sites in `src/workspace/graph.rs`) and `hep-root` up to 4.3 GB (four sites); two slice-index panics in `hep-root`. No hang and no uncontained panic in 3.9 million mutated inputs. | AGENT ✓ | 7.1 |
| `EXT-07` | P1 | Workspace class coverage: 26 classes used in public CMS workspaces are unsupported, including the whole binned `autoMCStats` family (`CMSHistFunc`, `CMSHistErrorPropagator`, `RooRealSumPdf`), `RooSpline1D` and `RooParametricHist`. Failures are clean, named errors. | AGENT | 7.1 |
| `EXT-08` | P0 | Three parallel inference stacks; P0 bugs copied into each; the backlog's H1 and H2 stages were skipped. | READ | 1, 7.5 |
| `EXT-09` | P0 | No property or self-consistency test tier. CI is one job with three `cargo` commands, no Clippy step and no lint configuration. | READ, AGENT | 3.1 |
| `EXT-10` | P1 | BMA outputs depend on the search strategy, and `Auto` silently becomes a heuristic above 2,048 combinations. | RUN, READ | 7.3 |
| `EXT-11` | P1 | No policy for reproducing Combine quirks. `REV-STAT-04` was the first case that needs one; this revision found six more. | READ, COMBINE | 7.6 |
| `EXT-12` | P2 | ARGUS loses relative accuracy within about 10⁻⁹ of the endpoint. | RUN | 7.4 |
| `EXT-13` | **P0** | **The post-fit uncertainty of a masked channel is computed from its hidden data.** With the signal region masked, the front end's `FitDiagnostics --saveShapes --saveWithUncertainties` reports a signal-region background uncertainty of 6.17 / 4.25 when the hidden counts are (61, 37) and 4.69 / 2.97 when they are (347, 263). Real Combine gives 8.01 / 5.38 in both cases. The native `diagnostics --mask mask_SR=1` agrees with the front end within 1%. The band is 23–47% too narrow in exactly the fit used to predict a signal region from control regions (`src/diagnostics.rs:646`). The same command prints z-scores and a saturated χ² that include the masked bins. | RUN, COMBINE | 2.2 |
| `EXT-14` | P0 for formula PDFs | `GenericPdf` normalisation is silently wrong for narrow peaks (σ/range ≤ 3 × 10⁻³): the "normalised" density can be 10⁶⁵ instead of 133, returned as `Ok`. It also depends on the formula's overall scale, and the 2D path is not adaptive. | AGENT ✓ | 7.4 |
| `EXT-15` | P1 | The Combine front end drops fit-quality warnings that the native commands print ("LINE SEARCH FAILED", "EDM above tolerance") and exits 0. Likelihood scans clamp negative ΔNLL to zero (`src/multidim.rs:1051`, `:1436`), which hides a best fit that is not the minimum. | RUN, COMBINE | 2.1 |
| `EXT-16` | P1 | A converged fit can report `r = … ± NaN` when another parameter sits on a bound with zero curvature, because the covariance is the inverse of the full Hessian (`src/fit.rs:810`), not of its free block. | AGENT | 2.3 |
| `EXT-17` | P2 | A `ProdPdf` in which a conditional factor shares its observable with an unconditional factor is silently mis-normalised (integral 0.003 to 4.0 instead of 1). | AGENT ✓ | 7.4 |
| `EXT-18` | P1 | The drop-in front end differs from Combine in 17 of 43 tested command-line and output behaviours; five confirmed against real Combine. The most damaging is that unambiguous option prefixes, which Boost accepts and scripts use, are rejected. | AGENT, COMBINE | 7.6 |
| `EXT-19` | P1 | `compile_workspace` on a workspace with no `ModelConfig` picks a PDF and a dataset by itself and reports success. 62 of 63 distinct public workspaces that "compile" do so this way, and 13 of them evaluate to NLL = +∞. | AGENT | 7.1 |
| `EXT-20` | P2 | The public function `stats::significance` returns Z = 0 and p = 0.5 when the computation fails, instead of an error (`src/stats.rs:1180-1199`). Only tests call it today, so a failing significance looks like "no excess" to them. | READ | 7.6 |

Two things this list does not contain, on purpose. The disagreements with Combine that turned out to be Combine's own behaviour are in section 2, not here. And the Wave 4 code was not read, so nothing here says whether it fixes or repeats any of these.

---

## 5. Triage table

Tags: `APPROVE` (do it as proposed), `REPRIORITIZE` (right idea, wrong priority or scope), `CHALLENGE / DEFER`, `ALREADY_FIXED`, `NEW`.

All 80 backlog items are listed. "Status" is what exists in `v0.6.0` (`findings/sweepstatus.md`, AGENT): unless a row says otherwise, nothing has been started, because the files the item concerns are byte-identical to `v0.5.0`.

### 5.1 Statistics (`REV-STAT`)

| Item | Internal | Tag | Comment |
|---|---|---|---|
| `REV-STAT-01` | P0 bug | APPROVE (first) | Reproduced; moves best-fit values relative to Combine (2.1). Merge with `REV-NUM-02`. |
| `REV-STAT-02` | P0 bug | APPROVE | Confirmed (2.2). Fix (a) and (b) together; (c) is `EXT-13`. |
| `REV-STAT-03` | P0 bug | REPRIORITIZE → P1 | Real, but only non-default `--rule Pmu` and a fall-through under `--signalStrengthForExpected`. Real Combine prints the same −2σ value (2.3). Fix all three copies in the native commands; in the front end treat it under the quirk policy (`EXT-11`). |
| `REV-STAT-04` | P0 bug | CHALLENGE / DEFER (DoF); APPROVE at P1 (stale intervals) | The DoF is Combine's own; resolve by quirk policy (`EXT-11`). Re-run `singles` after a deeper minimum and print the warning. |
| `REV-STAT-05` | P0 bug | APPROVE | `inf +/- 0` on zero surviving toys is the worst part; use a Clopper-Pearson interval. The `.min(0.5*dr)` part is cosmetic. |
| `REV-STAT-06` | P1 bug | REPRIORITIZE (narrow) | Keep: redraw instead of clamping toys at a bound, `constr` terms in `saturated()`, asymmetric `param` sampling. Drop the r = 0 generation item; it is Combine's default. |
| `REV-STAT-07` | P1 bug | APPROVE | Mostly confirmed. Drop the `fit_s` z-score item (documented design). |
| `REV-STAT-08` | P0 beyond | REPRIORITIZE → P1 | Gamma / full Barlow-Beeston. After the engine fixes and an oracle. |
| `REV-STAT-09` | P1 beyond | CHALLENGE / DEFER | Keep only the asymptotics-breakdown warning. |
| `REV-STAT-10` | P1 beyond | CHALLENGE / DEFER | Not required by any review process. |
| `REV-STAT-11` | P1 beyond | CHALLENGE / DEFER | After `REV-PHYS-09`. |
| `REV-STAT-12` | P1 beyond | REPRIORITIZE | After `REV-STAT-02`. The tool's toy path already gives the right fit_b band (8.16 against 8.165). |
| `REV-STAT-13` | P1 beyond | REPRIORITIZE | Partly built: branch-and-bound, BMA weights, bias matrix, one 27-combination test. Now needs `EXT-01`, `EXT-02`, `EXT-10`. |
| `REV-STAT-14` | P1 beyond | REPRIORITIZE | Approve continuation scans; defer the rest. |
| `REV-STAT-15` | P2 beyond | CHALLENGE / DEFER | |
| `REV-STAT-16` | P2 beyond | CHALLENGE / DEFER | |

### 5.2 Numerics (`REV-NUM`)

| Item | Internal | Tag | Comment |
|---|---|---|---|
| `REV-NUM-01` | P0 bug | REPRIORITIZE → P1 | Small fix, low urgency. |
| `REV-NUM-02` | P0 bug | APPROVE (first) | Same root cause as `REV-STAT-01`. |
| `REV-NUM-03` | P0 bug | REPRIORITIZE → P1 (narrow) | Do the relative finite-difference step; errors are off by up to 200× for small-scale parameters. The other two parts already end in `converged = false`. |
| `REV-NUM-04` | P0 bug | CHALLENGE / DEFER | The cited tests are reference behaviour and harmless. Replace with a P2 item on bound handling and line-search robustness. |
| `REV-NUM-05` | P1 bug | APPROVE (promote) | Confirmed by running: a silent wrong root from `brentq` on NaN and a non-terminating `poisson_errors(NaN)`. |
| `REV-NUM-06` | P1 bug | CHALLENGE / DEFER | The underflow already ends in an explicit error; the kinks match Combine. |
| `REV-NUM-07` | P0 perf | REPRIORITIZE → P1 (narrow) | Do the O(MB) adjoint loop only: 13–20× at 64 shape nuisances per template. Skip the rest until a real card shows a need. |
| `REV-NUM-08` | P1 arch | CHALLENGE / DEFER | No measured bottleneck. |
| `REV-NUM-09` | P0 beyond | REPRIORITIZE | Good, but implement once on the trait (section 7.5). |
| `REV-NUM-10` | P0 beyond | CHALLENGE / DEFER | No evidence the current minimiser is the bottleneck. |
| `REV-NUM-11` | P1 arch | CHALLENGE / DEFER | |
| `REV-NUM-12` | P1 beyond | APPROVE | Include inverting only the free block of the Hessian (`EXT-16`). |
| `REV-NUM-13` | P1 beyond | CHALLENGE / DEFER | |
| `REV-NUM-14` | P1 beyond | REPRIORITIZE (promote) | Multi-start is needed for `EXT-02` and for the double-minimum case in 2.3. |
| `REV-NUM-15` | P1 beyond | APPROVE | Directly addresses the HybridNew noise in 2.3. |
| `REV-NUM-16` | P2 perf | REPRIORITIZE (promote to P1, narrow) | Parameter scaling is a correctness matter (`REV-NUM-03`). Diagonal scaling already exists in the parametric fitter (`src/parametric.rs:2282`); bring it to the binned one. |

### 5.3 Architecture (`REV-ARCH`)

| Item | Internal | Tag | Comment |
|---|---|---|---|
| `REV-ARCH-01` | P0 bug | APPROVE | `jacobian` part confirmed by running (2.2). |
| `REV-ARCH-02` | P0 arch | CHALLENGE / DEFER | Large refactor of a stable kernel with no user-visible gain. |
| `REV-ARCH-03` | P0 arch | REPRIORITIZE (promote, rescope) | Now the top architecture item, as a trait over existing kernels rather than a rewrite. |
| `REV-ARCH-04` | P1 perf | CHALLENGE / DEFER | The measured hot spots are the morph gradient and the Newton Hessians, not allocation. |
| `REV-ARCH-05` | P0 bug | REPRIORITIZE → P1 | Add a recursion-depth limit and a linear glob matcher. |
| `REV-ARCH-06` | P0 arch | CHALLENGE / DEFER | Boundary error kinds only (section 3.3). |
| `REV-ARCH-07` | P1 UX | REPRIORITIZE (promote) | The public surface grew: 43 → 56 `pub mod`, 984 → 1,260 public fields. Prerequisite for any crate split or Python wheel. |
| `REV-ARCH-08` | P1 arch | APPROVE | None of the 17 types a Python facade needs implements `Serialize`; CLI JSON is assembled by hand. |
| `REV-ARCH-09` | P0 arch | APPROVE (more urgent) | `combine_cli.rs` is now 5,951 lines and holds a second, parallel family of command handlers. |
| `REV-ARCH-10` | P1 arch | CHALLENGE / DEFER | File splitting has no user value; do it when the file is next touched (`REV-PHYS-02`, `-05`). |
| `REV-ARCH-11` | P1 arch | CHALLENGE / DEFER | Same. |
| `REV-ARCH-12` | P1 arch | REPRIORITIZE | Superseded by `EXT-08`. |
| `REV-ARCH-13` | P1 arch | CHALLENGE / DEFER | Section 3.2. |
| `REV-ARCH-14` | P1 bug | APPROVE (promote) | Cheap: 4 Clippy warnings in `src/`, the same 4 as at `v0.5.0`; no Clippy step in CI and no `[lints]` table. Extend with the property tier. |
| `REV-ARCH-15` | P1 beyond | APPROVE | Determinism is a precondition for golden vectors. |
| `REV-ARCH-16` | P2 beyond | CHALLENGE / DEFER | Python bindings only after a narrow facade exists. |

### 5.4 User experience (`REV-UX`)

| Item | Internal | Tag | Comment |
|---|---|---|---|
| `REV-UX-01` | P0 bug | ALREADY_FIXED (README) / APPROVE (batch-script) | |
| `REV-UX-02` | P0 UX | CHALLENGE / DEFER | A general-purpose argument parser cannot reproduce Boost semantics; 17 of 43 tested behaviours of the front end already differ from Combine (section 7.6). The front end needs a table-driven parser with Boost's rules. Apply `clap`-style work only to the native CLI, at P1. |
| `REV-UX-03` | P1 UX | APPROVE (narrow) | Scope to the front end: warnings must reach the user (`EXT-15`). |
| `REV-UX-04` | P0 beyond | APPROVE | Reproduced in every search mode. One explicit `--blind` should also govern what `diagnostics` prints for masked channels (`EXT-13`). Highest-priority UX item. |
| `REV-UX-05` | P1 beyond | APPROVE | Provenance hashes are a cheap adoption aid. |
| `REV-UX-06` | P1 beyond | CHALLENGE / DEFER | A product feature; after correctness. |
| `REV-UX-07` | P1 UX | REPRIORITIZE → P2 | Datacard errors already carry file and line. |
| `REV-UX-08` | P1 beyond | REPRIORITIZE (narrow) | The native CLI already prints "LINE SEARCH FAILED" and "EDM above tolerance". The cheap, valuable part is to make the front end print them (`EXT-15`). |
| `REV-UX-09` | P2 beyond | CHALLENGE / DEFER | Fold a Combine-diff command into the oracle tier instead. |
| `REV-UX-10` | P0 bug | REPRIORITIZE → P1 | All five confirmed; plot defects, not inference defects. |
| `REV-UX-11` | P1 UX | CHALLENGE / DEFER | |
| `REV-UX-12` | P2 beyond | CHALLENGE / DEFER | Wave 4 built an HTML viewer; not audited. |
| `REV-UX-13` | P1 beyond | APPROVE | Migration help is a cheap adoption aid. |
| `REV-UX-14` | P2 UX | APPROVE | Small. Include `--version`, which is currently "unknown command". |
| `REV-UX-15` | P2 UX | APPROVE | CI-verified recipes are cheap insurance against the README rot that `REV-UX-01` found. |
| `REV-UX-16` | P2 beyond | CHALLENGE / DEFER | |

### 5.5 Physics models and ecosystem (`REV-PHYS`)

| Item | Internal | Tag | Comment |
|---|---|---|---|
| `REV-PHYS-01` | P0 bug | APPROVE | Ship "hard error instead of silent zero" first; signed templates later. |
| `REV-PHYS-02` | P0 bug | APPROVE | Both parts confirmed by running. |
| `REV-PHYS-03` | P0 bug | APPROVE | All three parts confirmed, two against real Combine. |
| `REV-PHYS-04` | P0 bug | CHALLENGE / DEFER → P2 | Two of three parts are Combine's own behaviour; the proposed test would encode the wrong one. |
| `REV-PHYS-05` | P0 bug | REPRIORITIZE → P1 (narrow) | Keep the dead `MH` POI (at least warn) and the VH constant. Drop the `BRinv + BRundet` item as stated; it is Combine's algebra. |
| `REV-PHYS-06` | P1 bug | APPROVE (narrow) | `$CHANNEL` in the shapes file path. The zero-integral item is parity. |
| `REV-PHYS-07` | P1 bug | REPRIORITIZE (narrow) | Three sub-items confirmed; `flip` and `rateParam *` match Combine. |
| `REV-PHYS-08` | P1 bug | APPROVE | Confirmed by reading. |
| `REV-PHYS-09` | P1 bug | APPROVE (narrow) | Ridge target and `--allow-negative` default; drop the L-curve axis item. |
| `REV-PHYS-10` | P1 beyond | REPRIORITIZE (narrow) | Only the `sqrt(0)` boundary fix, confirmed under `REV-NUM-05`. |
| `REV-PHYS-11` | P1 beyond | CHALLENGE / DEFER | After `REV-PHYS-09`. |
| `REV-PHYS-12` | P1 beyond | CHALLENGE / DEFER | After `REV-PHYS-08`. |
| `REV-PHYS-13` | P1 beyond | REPRIORITIZE (narrow) | Needed by `REV-PHYS-05`: mass-dependent branching ratios with provenance, in place of numbers written in the source. |
| `REV-PHYS-14` | P2 arch | CHALLENGE / DEFER | |
| `REV-PHYS-15` | P1 arch | REPRIORITIZE | Partly built (pure-Rust workspace reader). Now needs `EXT-06`, `EXT-07`, `EXT-19`. |
| `REV-PHYS-16` | P1 beyond | APPROVE (promote) | Partly built: HS3 import and export from a workspace. The pyhf oracle needs export from a datacard. |

### 5.6 New items

`EXT-01` … `EXT-20`, all tagged `NEW`: see section 4.

### 5.7 Tally

| Tag | Items |
|---|---|
| APPROVE (as proposed, promoted, or narrowed) | 26 |
| REPRIORITIZE | 24 |
| CHALLENGE / DEFER | 29 |
| ALREADY_FIXED (in part) | 1 |

---

## 6. Recommended post-Wave-4 action plan

In execution order. Items 1–7 are one hardening release with no new features. Each should be checked against the Wave 4 code first, which this review did not read.

1. **Fix the zero-count Barlow-Beeston gradient (`REV-STAT-01`, `REV-NUM-02`).** One line: use V/T² for every pinned bin (`src/model.rs:1850-1864`). It is the only defect found that moves best-fit values on binned cards relative to Combine: r̂ = 0.580 against 0.651 on a two-bin card, and at most 0.03σ on the real card of section 2.1. Add the finite-difference gradient test in the same change.
2. **Make the front end honest about fit quality, and clear the small correctness list.**
   - `EXT-15`: print the warnings the native commands print; do not exit 0 with an unconverged fit; stop clamping negative ΔNLL in scans.
   - `REV-STAT-05`: no `inf +/- 0`; use an exact binomial interval when few toys survive.
   - `REV-UX-04`, `REV-PHYS-01` as a hard error, `REV-PHYS-02`, `REV-PHYS-03`, `REV-STAT-03` at all three sites (native commands; the front end under item 9), `REV-NUM-05`.
   - `REV-NUM-03` narrowed to a relative finite-difference step, with `EXT-16` (invert only the free block of the Hessian).
   - The stale `singles` intervals of `REV-STAT-04`.
3. **Fix post-fit bands (`REV-STAT-02`, `EXT-13`, `REV-ARCH-01`).** Differentiate `cell_yields` numerically and add the profiled-bin response; check the channel mask in `s_x`; leave masked bins out of the χ² summary. Test: linear band equals toy band on a linear model, and a masked channel's outputs do not change with its data.
4. **Make branch-and-bound safe (`EXT-01`, `EXT-02`, `EXT-10`).**
   - Immediately: resolve `Auto` to `Exhaustive` up to 2,048 combinations (`src/discrete.rs:895-898`), and assert at every evaluated leaf that the bound does not exceed the achieved objective, falling back to exhaustive if it does.
   - Then: count each masked channel's private terms in exactly one relaxation (not in none), add multi-start to the sub-fits, and make the pruning margin relative. The three together fixed 8 of 8 failing models (section 7.3).
   - Label BMA outputs unless the search was exhaustive, and report the strategy actually used.
5. **Fix the Asimov generator and `GenericPdf` normalisation (`EXT-03`, `EXT-04`, `EXT-05`, `EXT-14`).**
   - First, the closure check: fail with the component's name when Σ(weights × density) differs from 1 by more than 10⁻⁹. A few lines, and it converts every silent error in section 7.2 into a loud one.
   - Then the graded mesh with recursive peak features (tested: 10⁻¹³), quantile-spaced conditioning values, and an adaptive, relative-tolerance normalisation for `GenericPdf`.
   - Warn when an observable's binning is coarser than the narrowest signal feature, because Combine's own Asimov dataset is then wrong and the two tools will disagree.
   - Correct the "near machine precision" comment.
6. **Put the property tier and lints into CI (`EXT-09`, `REV-ARCH-14`).** The four checks of section 3.1 on every fixture, a Clippy step, and a 60-second fuzz smoke.
7. **Harden the input path (`EXT-06`, `EXT-19`, `REV-ARCH-05`).** Validate every count against the bytes that remain before allocating (three sites in `src/workspace/graph.rs`, four in `hep-root`, plus two bounds checks there). Make `compile_workspace` say which PDF and dataset it chose when there is no `ModelConfig`, or refuse. Add a formula recursion limit and a linear-time glob.
8. **Oracle tiers.** A committed script that regenerates golden vectors from the Combine container, with the card, command and version recorded; pyhf through the HS3 codec starting from a datacard (`REV-PHYS-16`).
9. **Quirk policy and front-end parity (`EXT-11`, `EXT-18`, `REV-UX-02` rescoped).** A table-driven option parser with Boost's rules, prefix matching first. A quirk registry with one notice line per reproduced quirk. Settle `REV-STAT-04`'s degrees of freedom, `[nofloat]`, the lower error on disjoint intervals, the −2σ band under `--rule Pmu` (`REV-STAT-03`) and the discrete-profiling penalty count under it (section 7.6).
10. **Introduce the `Likelihood` trait over the three kernels (`REV-ARCH-03` rescoped, `EXT-08`).** Start with the procedures that are already near-identical; fit drivers last (section 7.5).
11. **Merge the duplicated CLI handler family and split `combine_cli.rs` (`REV-ARCH-09`).**
12. **Close the workspace coverage gaps that block real analyses (`EXT-07`).** `RooSpline1D` and `RooParametricHist` first, then the binned `autoMCStats` family (`CMSHistFunc`, `CMSHistErrorPropagator`, `RooRealSumPdf`) mapped onto the existing binned kernel, then `RooPoisson` and `RooHistFunc`.
13. **Distribution.** Stripped static musl binaries for x86_64 and aarch64 with every release, then conda-forge, then CVMFS (section 7.6). Add `--version`.
14. **Performance, measured.** The O(MB) adjoint morph gradient (`REV-NUM-07` narrowed; 13–20× on shape-heavy templates). Then `hvp` on the trait and an O(N) Hesse (`REV-NUM-09`, `REV-NUM-12`). Nothing else without a benchmark on a real card.
15. **Narrow the public API, then build outwards.** Boundary error kinds (`REV-ARCH-06` reduced), `REV-ARCH-07`, `Serialize` on result types (`REV-ARCH-08`), then a 12-function Python facade. Only after that, selected new methods: Gamma / full Barlow-Beeston, common-random-number or importance-sampled HybridNew, continuation scans.

Explicitly not on this list: the 6-crate split, the full error-type migration, a general-purpose argument parser for the Combine front end, and any further inference method.

---

## 7. Part B — the six double-checks

### 7.1 B1 — Binary `RooWorkspace` decoder

Details: `findings/b1dec.md`. The fuzz and corpus runs are AGENT; I re-ran one replay and made the composite-store file myself.

**Version drift.** 604 public `.root` files (575 distinct) were collected: Combine's own `data/` tree, ROOT's RooFit test data and public CMS statistical-model records. 570 contain at least one `RooWorkspace`, written by 17 ROOT versions from 5.22/00 to 6.40/04.

- **Decode: 618 of 618 workspace objects** (585 of 585 after removing duplicates), no errors, no panics.
- The "64 of 66" in the first version of this report counted two `RooStats::HistFactory::Measurement` objects, which are not workspaces.
- Two files that contain only TH1D fail at open, in `hep-root`: `hep-root-0.4.0/src/file.rs:499-502` treats any header version ≥ 1,000,000 as a 64-bit header, and these have 0xFFC3EA00. uproot reads them.

**Are the decoded values right?** Checked on four files written by ROOT 5.27, 6.22 and 6.30, against readers that share no code with the decoder.

- 147 of 147 `RooRealVar`s (value, error, constant flag, binning) agree with an independent Python scan of the decompressed payload.
- 80 of 80 bins of eight `RooDataHist`s equal the sibling TH1s read with uproot, exactly.
- Dataset columns were found byte for byte in the payload; nine ROOT-5 datasets stored as inline TTrees (16,114 events) re-histogram exactly to their binned twins.
- No disagreement was found. Not compared: variable-width `RooBinning` edges (only indirectly), sum-of-weights-squared, category states.

**Malformed input.** A deterministic mutation fuzzer, every byte offset × four replacement values plus truncations, at four layers.

| Layer | Inputs | Hangs (2 s) | Panics reaching the caller | Contained panics | Allocation requests ≥ 512 MiB |
|---|---|---|---|---|---|
| Raw file bytes, 7 targets | 422,714 | 0 | 0 | 30 | 207 |
| Uncompressed copy of each file, full read path | 1,639,851 | 0 | 0 | 51 | 261 |
| Decompressed workspace payload, 7 targets | 457,082 | 0 | 0 | 0 | 36 |
| Same, two ROOT-5 files with inline trees | 319,364 | 0 | 0 | 6 | 48 |
| Mutated streamer-info list, pristine payload | 1,056,574 | 0 | 0 | 0 | 0 |
| **Total** | **3,895,585** | **0** | **0** | **87** | **552** |

Every one of the 552 requests and 87 panics was replayed and attributed. They come from nine places.

| Where | Driven by | Effect |
|---|---|---|
| **`combine-fit`**: `RooBinning::edges`, `src/workspace/graph.rs:49-61`, reached from `extract_data_hist` (`:1911`) | `RooUniformBinning::_nbins`, and the other bin counts read at `:609`, `:636`, `:643` | A 4-byte change requests 17.2 GB. Replay: `ext_b1a_fuzz replay L3 fixtures/ws.root - 2842 6158 <tmp> --random 0 --trace` (RUN). |
| **`combine-fit`**: `Vec::with_capacity(n_entries)`, `graph.rs:1694` and `:1706` | Inline `TTree::fEntries`, a 64-bit integer checked only for sign (`:1675`) | Requests up to 5.8 × 10¹⁷ bytes; above 2⁶¹ a `capacity overflow` panic. |
| **`combine-fit`**: `graph.rs:1641`, composite-store merge | The same unchecked entry count | Not reached by the fuzzer (no fixture has a composite store). |
| `hep-root`: `file.rs:211` | Top-directory `fNbytesKeys` | Allocation up to 4.29 GB from a 20 kB file. |
| `hep-root`: `streamer_info.rs:396` via `file.rs:237-238` | Header `fNbytesInfo` | 4.28 GB. |
| `hep-root`: `file.rs:264` | `fNbytes` of the workspace key | 2.15 GB. |
| `hep-root`: `source.rs:25` | Basket byte count of an out-of-line tree | Oversized read. |
| `hep-root`: `tree.rs:314` | `fKeylen` of a basket key larger than the buffer | Slice-index panic. |
| `hep-root`: `bulk.rs:99` | Basket entry range | Slice-index panic. |

- `src/workspace/streamer.rs` came through clean: every count goes through `read_count` (`:1969`), is compared with the bytes that remain, and is charged against an allocation budget (`:40-43`). The fuzzer reached no allocation or panic site in it.
- All panics are caught because the reader runs on its own thread. That protection disappears if the crate is ever built with `panic = "abort"`.
- About 53,000 mutants parsed successfully with different values or structure. ROOT files carry no checksums, so this is inherent, but cheap cross-checks (declared entry count against decoded column length, bin count against weight count) would turn some into errors. One concrete case: `extract_inline_tree_dataset` reports `num_entries = fEntries` and uses it as the sum of weights even when the decoded columns are shorter (`graph.rs:1749-1759`).

Recommendation: one helper that validates a count against the remaining bytes or a sane cap before any `with_capacity`, used at the three `graph.rs` sites; the same in `hep-root` at the four allocation sites, plus two bounds checks; and a 60-second fuzz smoke in CI. `hep-root` is a single-maintainer dependency on the input path of every analysis, so it deserves its own fuzz job.

**CMS class coverage.** `compile_workspace` with default options on the same corpus.

- 75 of 162 workspaces compile once 456 copies of one signal-only workspace are set aside (63 of 129 distinct). Raw decoding never failed, and every failure is a clean, named error.
- 26 C++ classes are unsupported. By number of workspaces affected: `RooPoisson` (31), `RooRealSumPdf` (26), `RooSpline1D` (26), `CMSHistFunc`, `CMSHistFuncWrapper` and `CMSHistErrorPropagator` (24 each, all workspaces of one binned analysis), `RooHistFunc` (11), `RooModZPdf` and `RooSumTwoExpPdf` (10 each), `RooParametricHist` (8), `RooFFTConvPdf` and `RooBifurGauss` (7 each), `FastVerticalInterpHistPdf2D` (6), then `RooRelBWUFParam`, `RooUniform`, `RooGamma`, `RooFermi`, the `RooggZZPdf`/`RooqqZZPdf` families and others. Full table: `outputs/b1dec_coverage_tables.txt`.
- **"Compiles" is weaker than it sounds (`EXT-19`).** Only 1 of the 63 distinct successes has a `ModelConfig`. For the other 62, `compile_workspace` picked a PDF and a dataset by itself and reported success; 13 of those evaluate to NLL = +∞ at the initial point. Most are shape inputs meant to be driven by a datacard, so the count says little about whether an analysis was reproduced. The adoption metric in section 7.6 should count "compiles through its datacard with a finite NLL", and the tool should say which PDF and dataset it chose, or refuse to guess.

| Class asked about in the brief | Status on `main` |
|---|---|
| `CMSHistFunc`, `CMSHistErrorPropagator` (with `CMSHistFuncWrapper`, `RooRealSumPdf`) | Clean error. All 24 workspaces of one modern binned analysis fail at `RooRealSumPdf`. Not mentioned in `src/workspace/`. |
| `RooParametricHist` | Clean error (8 files). |
| `RooSpline1D` | Unsupported; a clean error if a model reaches one (`src/workspace/compile.rs:1997`). Found in cross-section and branching-ratio workspaces. Wave 4 commit messages mention `Spline1D`; not audited. |
| Nested `RooAddition` / `RooProduct` | Supported (`graph.rs:1165-1175`). Three real ROOT-5 workspaces that use them compile with a finite NLL. Values not compared with ROOT. |
| `RooCompositeDataStore` | **Works on the one file I could make (RUN).** None of the 604 public files contains one, so I wrote one with ROOT 6.30.07 in the Combine container: a `RooFit::Link` dataset over two sub-datasets, imported into a workspace. `combine-fit` decodes all 8 entries, both observables and the category index exactly as ROOT lists them. The merge is by column position (`graph.rs:1627-1629`); I created the two sub-datasets with opposite observable order and the result was still right, so I could not produce a file in which that matters. |

No class in this list produced a silently wrong result.

The binned-template gap matters less than it looks, because those analyses can be run from the text datacard, which `combine-fit` handles natively. It matters when only the workspace was published.

### 7.2 B2 — Continuous Asimov accuracy on narrow peaks

Details: `findings/b2asi.md` (AGENT ✓: I re-ran the Gaussian σ = 0.5 GeV block and got identical numbers). The comparison with real Combine below is mine.

**How it works.** `generate_asimov_parametric_at` (`src/parametric.rs:2576`) places 8-point Gauss-Legendre nodes on a uniform mesh of 32 panels in 1D, 5 per axis in 2D and 2 per axis in 3D (`:2619-2624`), plus extra panel edges at "hints". Hints are collected only from components with exactly one observable (`:2613-2614`), and only seven PDF types return any (`src/pdfs/mod.rs:787-801`). A Gaussian's hints are μ, μ ± σ and μ ± 3σ (`src/pdfs/analytic.rs:177-181`). The observable's own binning is not used.

**What Combine does (READ, COMBINE).** For an unbinned channel Combine builds a *binned* Asimov dataset: one weighted entry at the centre of each bin of the observable's binning, with weight bin width × PDF value (`src/ToyMCSamplerOpt.cc:191-260` in the container's Combine). I saved the dataset from `combine -M GenerateOnly -t -1 --saveToys`: with `x.setBins(3600)` on [100, 1000] it has 3,600 entries at 100.125, 100.375, …; with no binning set it has RooFit's default of 100 entries, 9 GeV apart.

So the two tools use different constructions, and each has a failure mode. Combine's is exact for practical purposes once the bins are narrower than the peak, and wrong when they are not; the analyst controls that with `setBins`. `combine-fit`'s depends on an internal mesh that the user cannot see.

**Both tools on the same cards (COMBINE).** Unbinned signal on an exponential background, no nuisance parameters, `-M AsymptoticLimits --run blind`. B_eff is the background under the peak, and the signal is sized for an expected significance of 1, so the exact median limit is 1.975 at B_eff = 10⁴ and 1.961 at 10⁶.

| Card | Real Combine: −2σ / median / +2σ | `combine-fit combine`: −2σ / median / +2σ | Median, `combine-fit` vs Combine |
|---|---|---|---|
| H→γγ-like control: Gaussian σ = 1.5 GeV on [100, 180], 320 bins, B_eff = 10⁴ | 1.0655 / 1.9766 / 3.6660 | 1.0675 / 1.9743 / 3.6666 | −0.1% |
| Gaussian σ = 0.5 GeV at 493.89 on [100, 1000], 3,600 bins, B_eff = 10⁴ | 1.0655 / 1.9766 / 3.6689 | 0.8741 / 1.7694 / 3.4528 | **−10.5%** (−2σ edge −18%) |
| Same, peak at 507.81 | 1.0655 / 1.9766 / 3.6689 | 1.0211 / 1.9272 / 3.6188 | −2.5% |
| Same as the second row, B_eff = 10⁶ | 1.0647 / 1.9609 / 3.6213 | 0.2510 / 0.7654 / 2.0699 | **−61%** |
| Same as the second row, default binning (100 bins) | 0.0057 / 0.0192 / 0.0583 | 0.8741 / 1.7694 / 3.4528 | Combine itself is 100× too low |
| Two-Gaussian signal (`RooAddPdf`, core σ = 3 GeV) at 508.16, 3,600 bins, B_eff = 10⁴ | 1.0655 / 1.9766 / 3.6721 | 0.7788 / 1.6785 / 3.3949 | **−15.1%** |
| Same, peak at 504.65 | 1.0655 / 1.9766 / 3.6721 | 1.3715 / 2.2640 / 3.9324 | **+14.5%** |
| Two-Gaussian signal, core σ = 2 GeV at 505.35 | 1.0655 / 1.9766 / 3.6721 | 6.7125 / 7.5671 / 9.1643 | **×3.8** |

- Where both constructions resolve the peak, the tools agree to 0.1%, the same level as on counting cards (section 8). In that row `combine-fit` is the closer of the two to the exact values (1.0677 / 1.9748 / 3.6675).
- For a narrow peak `combine-fit` is wrong by an amount that depends on where the peak sits relative to its mesh. For a plain Gaussian the limit is always too low, which is the anti-conservative direction. For a composite signal it can go either way.
- Every number in the `combine-fit` column equals the audit harness's prediction for the library to all printed digits, so the front end adds nothing of its own.
- Row 5 is a reminder that Combine's construction is not a reference in itself. `combine-fit` should not reproduce it there; it should warn when the observable's binning is coarser than the narrowest signal feature, because that is when the two tools will disagree for a reason that is Combine's.

**Why a small yield error becomes a large limit error.** If the signal's integral over the Asimov mesh is S(1 − ε) instead of S, the background-only Asimov dataset no longer has its best fit at r = 0 but at

  r̂_A ≈ −ε · B_eff / S,  that is  r̂_A / σ_r ≈ −ε · √B_eff.

A 0.2% deficit with B_eff = 10⁴ is a 0.2σ shift of the Asimov dataset. The audit confirmed the relation over four decades of B_eff (for example ε = 2.127 × 10⁻³ and B_eff = 10⁴ predict −0.2127 and the scan gives −0.2146).

**Finding `EXT-04`: tails beyond the outermost hint are lost (AGENT ✓).** With a plain Gaussian on [100, 1000] the panels outside μ ± 3σ are tens of GeV wide and no node lands in the tail.

| σ (GeV) | Gaussian | CrystalBall | DoubleCrystalBall | Voigtian (Γ = σ) | Breit-Wigner (Γ = σ) |
|---|---|---|---|---|---|
| 2 | ±5 × 10⁻⁶ | −5 × 10⁻⁶ | −3 × 10⁻⁷ | 3 × 10⁻⁹ | −5 × 10⁻⁸ |
| 1 | −0.05% | −0.03% | −0.003% | −3 × 10⁻⁷ | −5 × 10⁻⁶ |
| 0.5 | −0.05% to −0.21% | −0.01% to −0.18% | up to −0.07% | −0.002% | up to −0.02% |
| 0.2 | −0.14% to −0.27% | −0.12% to −1.2% | −0.08% to −0.63% | up to −0.07% | −0.05% to −0.38% |
| 0.1 | −0.14% to −0.27% | −0.12% to **−3.0%** | −0.19% to −1.4% | −0.07% to −0.39% | −0.38% to −1.4% |

(Signal-yield error in the Asimov dataset, range over 40 peak positions. Entries below 0.001% are written as fractions.)

- The Gaussian deficit saturates at 0.27%, the mass beyond 3σ. The others do not saturate, because power-law tails carry more.
- Resulting median expected limit at σ = 0.5 GeV, Gaussian: low by 0.3–1.2% at B_eff = 10², 2.4–10% at 10⁴ and 21–61% at 10⁶. At σ = 0.1 GeV and B_eff = 10⁴ the four other shapes are low by 18–70%.
- Three limits were recomputed independently with mpmath at 30 digits and agree with the harness's reference to 3 × 10⁻¹⁰, 4 × 10⁻⁷ and 1 × 10⁻⁸.
- The statement in the code that the dataset is accurate "near machine precision" (`src/parametric.rs:2572`) is false.

**Finding `EXT-03`: no hints at all for composite PDFs or for 2D and 3D channels (AGENT, COMBINE).** A sum of Gaussians (`Pdf::Add`), a product, a `Generic` formula or a `Hist` gets only the uniform panels.

| σ (GeV) on [100, 1000] | Single Gaussian inside an `Add` | 0.7·G(σ) + 0.3·G(3σ) |
|---|---|---|
| 5 | ±0.001% | ±0.001% |
| 3 | −0.5% to +0.5% | −0.36% to +0.34% |
| 2 | −10% to +10% | −7.2% to +7.0% |
| 1 | −80% to +102% | −56% to +72% |
| 0.5 | −100% to +296% | −81% to +218% |
| 0.1 | −100% to +1,655% | −100% to +1,304% |

(Signal-yield error in the Asimov dataset, range over 40 peak positions.)

- The first version of this report gave only the positive side. The error is two-sided: at σ ≤ 0.5 GeV the signal can vanish from the Asimov dataset altogether.
- Multi-Gaussian signal models are the standard choice in parametric analyses, so this is the common case, not a corner. A typical H→γγ window is safe (80 GeV wide, σ ≈ 1.5 GeV, panels of 2.5 GeV). A resonance search fitted over a range several hundred times its resolution is not.
- **2D and 3D.** A product signal has two or three observables, so it gets no hints, on 40 × 40 or 16 × 16 × 16 nodes. With resolutions of 2% and 0.5% of the range in 2D the signal-yield error is −98% to +188%, and the median limit is wrong by a factor of 9 at B_eff = 10². At 5% and 2%, which is ordinary for a 2D fit, the median is still off by +38% at B_eff = 10⁴. In 3D at 2%, 0.5%, 0.5% the yield error is −100% to +1,720%; at 5%, 2%, 2% it is −69% to +165%.
- `Generic` fails earlier and differently: its own normalisation integral is wrong for a narrow peak, so every density it returns is wrong, not only the Asimov dataset. That is `EXT-14` (section 7.4).

**What is not affected.** Binned-parametric channels do not use this quadrature. Their Asimov counts are per-bin integrals and agree with mpmath to 10⁻¹⁵, including for `Generic` and for a 0.1 GeV peak in 9 GeV bins.

**Finding `EXT-05`: conditional observables (AGENT).** With a per-event conditional observable, the Asimov dataset pairs the mesh with every (n/64)-th event in file order (`src/parametric.rs:2706-2707`), so 64 to 127 events stand in for the whole conditioning distribution. On a mass fit with per-event resolution (2,000 events):

| Asimov built from | Median expected limit, relative to using all events |
|---|---|
| All events, the library's quadrature | −1 × 10⁻⁷ |
| Library default, input sorted by increasing resolution | −0.65% |
| Library default, input sorted by decreasing resolution | +0.35% |
| Library default, 40 random orderings of the same events | Mean +0.18%, standard deviation 2.3%, largest 5.5% |

The expected limit therefore depends on the order of events in the file. Use quantile-spaced conditioning values, or all events when there are few.

**Recommended replacement, tested (AGENT ✓ for the Gaussian case).** Implemented in the harness, not in the library.

```
features = pdf.features(params)        # recurse: Add -> all children; Prod -> factors on this axis;
                                       # leaf -> (centre, scale) from its hints
edges    = uniform(lo, hi, 32)
         ∪ for each (c, s): panels of width s/2 out to c ± 12 s, then growing ×1.4 outwards
refine:    bisect any panel where GL8 on the panel and on its two halves disagree
           by more than 1e-10 of the component's total
closure:   require |Σ w·f_c − 1| ≤ 1e-9 for every component; refine again, or fail naming the component
```

| | Current | Proposed |
|---|---|---|
| Worst signal-yield error, 7 shapes × 7 widths × 40 positions | 1,655% | 1.6 × 10⁻¹³ (1.1 × 10⁻¹¹ for Breit-Wigner) |
| Worst median-limit error | −97% / +10⁵% | 2 × 10⁻⁶ up to B_eff = 10⁴; 10⁻⁴ at 10⁶ |
| Nodes, 1D | 256–312 | 760–1,464 |
| Generation time, 1D | 0.02–0.3 ms | 0.3–1 ms (Voigtian 0.2–0.3 s) |
| 2D | 1,600 nodes | Exact, but 270,000–420,000 nodes and 4–6 s per limit |

- The graded mesh alone reached these numbers; the bisection step never triggered.
- **The closure check is the part to ship first.** It is a few lines, it would have caught `EXT-03`, `EXT-04` and `EXT-14`, and it turns a silently wrong expected limit into an error that names the component.
- A tensor-product graded mesh is not viable in 3D (10⁸ points). 2D and 3D need per-component exact sums or product-aware quadrature; until then, the closure check should make those channels fail loudly instead of returning a number.
- The tolerance follows from the amplification formula: ε must be far below 1/√B_eff, so 10⁻¹⁰ is safe up to B_eff of order 10¹².

Not done: 3D expected limits; limits with floating background parameters or nuisances (every row here has only r free); Landau and ARGUS signals; weighted conditional datasets.

### 7.3 B3 — `BranchAndBound` soundness

Details of the follow-up campaign: `findings/b3bnb.md` (AGENT; the two counterexamples are RUN).

**The argument the code relies on.** For a combination k, the bound is the sum of independent minima: one for the non-discrete channels, and one per discrete channel with all other channels masked (`build_single_channel_relaxation`, `src/discrete.rs:1336-1388`), with each shared constraint split evenly across the channels that use it. A branch is pruned when its bound exceeds the incumbent by more than 10⁻⁴ (`:1672`, constant at `:48`). The sum of minima is a valid lower bound only if (i) every term of the full objective is counted exactly once across the sub-problems and (ii) every sub-problem is solved to its *global* minimum. Both fail.

**Counterexample 1 — `EXT-01`, default path (RUN).** A masked `BinnedTemplate` channel still adds its private Poisson (`gmN`) and formula constraint terms (`src/parametric.rs:1890-1934`). In each single-channel relaxation the other channels are masked and their private parameters are held at their initial values, so that constant is added once per discrete channel.

Model: 7 parametric categories with 2 background candidates each (128 combinations) plus one counting channel with `fake_stat0 gmN 1`, built the way hybrid datacards are compiled.

```
ext_b3a_audit two b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05

bound violations: 115 of 128 ; max (bound − achieved) = 8.896
Exhaustive               : winner [0,0,0,0,0,0,0]  pen_nll = 22.110735  evaluated 128/128
Auto (-> BranchAndBound) : winner [1,0,0,0,0,0,0]  pen_nll = 23.524245  evaluated 1/128
```

- The control without the counting channel has 0 violations and identical winners.
- The leaked constant is visible directly: each sub-problem's raw minimum is 1.306853 = 2 − ln 2, the `gmN 1` term at its initial value.
- The sign depends on N: violations and wrong winners for N = 0, 1, 2; a negative leak (valid but weaker bound) for N = 3 and 10; none for `lnN` at its nominal value, but a *pulled* `lnN` inflates the bound too.
- **What a user would see** (`profile_envelope_1d` on this model, 61-point scan): the reported best fit is r̂ = −0.718 with `Auto` against −0.827 with `Exhaustive`, a shift of half the 68% half-width, and the winning combination is wrong. The 68% and 95% interval ends move by at most 0.002, because the fixed-r fits along the scan select the right winners and the curve only shifts by a constant. So the central value is wrong and the interval looks right.

**Counterexample 2 — `EXT-02`, multimodal sub-problem (RUN).** Two categories sharing a floating mass, with two bumps in one of them:

```
ext_b3a_audit two mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34

sub-fit converged=true at MH=116.83, 4.75 above the sub-problem's global minimum (MH=130.01)
Exhaustive      : winner [1,0]  pen_nll =  6.964881  evaluated 4/4
BranchAndBound  : winner [0,0]  pen_nll = 11.390020  evaluated 1/4
```

A sub-fit that reports `converged` in a local minimum yields a bound that is too high. With 4 combinations `Auto` picks `Exhaustive`, so this needs `--strategy bnb` or a model above 64 combinations; the mechanism does not depend on size.

**How often, and is there a third cause? (AGENT)** 360 randomly generated small models (2–4 categories, 2–4 candidates each, fixed seeds), each solved with `Exhaustive`, `BranchAndBound` and `CoordDescent`.

| Trigger present in the model | Models | Branch-and-bound worse than exhaustive | Size of the error in penalised NLL |
|---|---|---|---|
| Neither | 238 | 0 | — |
| Masked counting channel with private constraints (`EXT-01`) | 96 | 6 | +0.045 to +0.548 |
| Sub-fit with a second minimum (`EXT-02`) | 26 | 2 | up to +0.290 |

- Every invalid bound in the campaign traced to one of the two known causes. Shared nuisances with strong pulls, formula constraints shared between channels, negative or bounded POIs and non-converged sub-fits (bound set to −∞) are all sound. Two channels sharing one discrete index cannot be built (`validate_slots` rejects it).
- All six `EXT-01` failures evaluated exactly one combination, pruned the rest and returned as a normal result.
- In the range where `Auto` selects branch-and-bound (more than 64 combinations), 3 of 57 models got a worse answer.
- `CoordDescent` was worse in 6 models, by up to +1.47. That is the expected behaviour of a local search, which is why it should not be reached silently (`EXT-10`).

**Fixes, tested on the eight failing models (AGENT).** Each guard was added to a copy of the algorithm in the harness.

| Guard | Failures caught | Extra fits | Notes |
|---|---|---|---|
| (a) Assert `bound ≤ achieved + tol` at every evaluated leaf; fall back to exhaustive | 6 of 8 (all `EXT-01`) | ×1.12 | Cannot see a violation on a combination it never evaluates, so it misses `EXT-02`. |
| (b) Count each masked channel's private terms in exactly one relaxation | 6 of 8 (all `EXT-01`) | ×0.97 | Models with any invalid bound: 28 → 4. |
| (c) Three extra random starts per sub-fit | 2 of 8 (both `EXT-02`) | ×2.2 fits, same wall time | Not complete: one model needed a start from the full optimum. |
| (a) + (b) + (c) | **8 of 8** | ×2.2 fits, wall time ×0.96 | |

- **A correction to the first version of this report.** I wrote that masked channels "must contribute nothing" to a relaxation. That is wrong: simply dropping their private terms is itself unsound, because for `gmN` with N ≥ 3 the term's minimum is negative and removing it *raises* the bound (18 of 18 and 36 of 36 invalid bounds in two test models). The private terms must be counted once, not zero times and not once per channel.
- Do (a) first; it is a few lines and turns the default-path failure into a slower but correct answer.
- Make the pruning margin relative to the fit tolerance instead of an absolute 10⁻⁴.

**Is the penalty in the bound the penalty in the objective? (AGENT, READ)** Yes. Both use `penalty_for` with the same `constant_mask()` (`src/discrete.rs:1531`, `:1570` and `:420`, `:470`), and all 24 combination-case pairs in a three-category test were equal. For workspaces read from ROOT the count comes from the values stored in `RooMultiPdf` (`src/workspace/graph.rs:1126`, used at `src/discrete.rs:186`), so it equals Combine's.

One behaviour to document: a shape parameter frozen at fit time still costs 0.5, while one that is constant in the model costs nothing, and the two gave different winners in the test. This is also what Combine does: its `RooMultiPdf` counts non-constant variables once, at construction (`src/CachingMultiPdf.cc:31-34` in the container's Combine; READ), so fit-time freezing never changes the penalty there either.

**What branch-and-bound buys when it is right (AGENT).** On the 332 models with valid bounds it saves 59–68% of the full fits. Because the sub-fits are not free, the summed wall time is 0.9–1.1× exhaustive below 64 combinations and 0.57× between 65 and 256. The gain is real but modest, which is one more reason to prefer safety on the default path.

**Finding `EXT-10` (RUN + READ).** `bma_weights` and `bma_free_energy` are computed from the combinations that were evaluated (`src/discrete.rs:935-962`). On the crate's own 27-combination model, with a *correct* branch-and-bound run, the free energy is −543.2823 against −544.4937 for exhaustive, and the winner's weight is 0.53 against 0.16. `profile_envelope_1d` turns those into a `bma_delta_2nll` curve (`:1917-1952`), which is therefore strategy-dependent. Separately, `Auto` switches to `CoordDescent` above 2,048 combinations (`:892-902`) with no indication that the result is then heuristic. Either compute BMA only under `Exhaustive` or label it; and report the resolved strategy in the result.

### 7.4 B4 — Special functions and quadrature edge cases

Two passes, both against 60-digit mpmath references: 248 cases on the closed-form functions (RUN), then 421 rows on the combinators and the numerical paths plus a gradient check of every PDF type (`findings/b4pdf.md`, AGENT ✓: I re-ran the harness and its 421 rows are identical to the recorded output).

**The closed-form functions are solid.**

| Family | Cases | Worst relative error | Notes |
|---|---|---|---|
| Faddeeva, imaginary part | 150 | 4.9 × 10⁻¹⁶ | |
| Faddeeva, real part | 154 | ≤ 10⁻⁹ in 148 cases | The other 6 are at x ≥ 26, y = 10⁻³⁰⁰, where the value is below 10⁻²⁹⁰ and my reference is itself unreliable. No physical relevance. |
| Voigtian integral and density | 18 | 3.1 × 10⁻¹⁴ | Includes Γ/σ from 7 × 10⁻⁷ to 2,500, and the σ = 0 and Γ = 0 limits. |
| CrystalBall integral and density | 256 | 7.9 × 10⁻¹⁰ | n = 1, 1 + 10⁻¹², 1 + 10⁻⁸, 1.0001 are all ≤ 6 × 10⁻¹². Worst case is α = 10⁻⁶ with n = 150. Negative α is correct. |
| DoubleCrystalBall | 180 integrals, 900 densities | 5.0 × 10⁻⁸ | Only for α ≤ 10⁻⁶, from `w.ln()` where `ln_1p` is needed (`src/pdfs/analytic.rs:229`). n → 1 on either side is fine. Negligible. |
| Bernstein, degree 2 to 80; squared coefficients | 74 | 7.5 × 10⁻¹⁵ | Including alternating coefficients of 1 and 10⁻⁹. |
| Chebychev to order 20, Exponential (slope → 0), PowerLaw (index −1) | 40 | 4 × 10⁻¹⁵ | |
| Gaussian and CrystalBall normalised over a far window ([μ + 8σ, μ + 9σ], [μ + 30σ, μ + 31σ]) | 24 | 4.6 × 10⁻¹¹ | Beyond about 37.6σ the normalisation underflows and an error is returned. |
| `Hist` | 6 | 8.4 × 10⁻¹⁵ | Closed form. |
| `AddPdf` with recursive fractions | 13 | 1.2 × 10⁻¹⁵ | See the note on invalid coefficients below. |
| Landau over [10⁶, 10⁶ + 1] | 6 | 6.4 × 10⁻⁵ | CDF cancellation far in the tail. |
| ARGUS, p ≥ 0 | 48 | 1.2 × 10⁻² | Only within 10⁻⁹ of the endpoint; see `EXT-12`. A further 27 cases with p < 0 are worse; see "Other numerical paths". |

**Gradients.** For all 19 PDF types, analytic gradients agree with Richardson-extrapolated central differences to 10⁻⁸ or better wherever the component is not negligible. One gap: the Voigtian returns an error when gradients are requested and σ/Γ lies between 10⁻⁸ and 3 × 10⁻³ (`src/pdfs/special.rs:624-685`); the value alone works.

**`ProdPdf` conditional normalisation (m4ℓ | σ_m).** The case the brief asks about is exact.

- A Gaussian in mass whose width is s·σ_m, with σ_m a per-event conditioning observable, times a density in σ_m: the normalised density equals the hand-computed truncated Gaussian for each event to 2.5 × 10⁻¹⁴, including events where the Gaussian is wider than half the mass range.
- ∫dm p(m, σ_m)/q(σ_m) = 1 to 1.1 × 10⁻¹⁵ for every σ_m. The batch log-likelihood equals the per-event sum to the last digit, and gradients agree to 3.8 × 10⁻¹⁰.
- A conditional `AddPdf` factor is also exact.
- **`EXT-17` (P2).** If a conditional factor shares its normalised observable with an *unconditional* factor, for example a resolution model times an acceptance shape in the same mass, the product is silently mis-normalised: ∫dm comes out at 0.018 in one layout and anywhere from 0.003 to 4.0, depending on σ_m, in another. `unconditional_disjoint` (`src/pdfs/combinators.rs:1180-1195`) looks only at unconditional factors, and the overlap branch (`:1388-1411`) divides by an integral that ignores both the overlap and the conditional factor (`:1258-1284`). The fit runs with a normalisation that depends on the parameters. Either integrate numerically over the shared observable at fixed conditioning values, or return an error. What RooFit does with this layout was not checked.
- Two cautions remain from the first version: the conditional Asimov issue (`EXT-05`), and there is no warning when signal and background share a conditional factor whose conditioning distribution differs between them, which is the classic source of bias with per-event errors.

**`EXT-14` (P0 for anyone using formula PDFs): `GenericPdf` normalisation.** A `GenericPdf` is normalised numerically, and three things are wrong with how.

- **Narrow peaks are missed.** The 1D path calls `adaptive_integrate_vec` with no break points (`src/pdfs/combinators.rs:128-148`). When every node of a panel sees about zero, the |K15 − G7| test passes and refinement stops (`src/pdfs/special.rs:675-687`). With a Gaussian formula on [0, 1]:

  | σ / range | Peak positions wrong, of 6 | Example |
  |---|---|---|
  | 10⁻² | 0 | |
  | 3 × 10⁻³ | 2, both returned as `Ok` | Peak at 0.5519: integral 1.6 × 10⁻⁶⁶ instead of 7.5 × 10⁻³, so the "normalised" density is 6.2 × 10⁶⁵ instead of 133. Peak at 0.77: density 7.7 × 10¹³. |
  | 10⁻³ | 2 wrong by 10⁸⁶ and 10¹¹⁴, 1 error | |
  | 10⁻⁴ | Values such as 10¹⁰¹, one `Ok(inf)`, or an error | |
  | 10⁻⁵ | An error at every position | |

  σ/range = 3 × 10⁻³ is a 1.5 GeV peak on a 500 GeV range. Because the result depends on where the peak sits relative to the nodes, a fit with a floating mass would see the normalisation jump between correct and absurd values.
- **The result depends on the formula's overall scale.** The absolute tolerance is 10⁻¹² (`combinators.rs:131`). Multiplying the same formula by 10⁻¹² changes the normalised density by 0.55%, although a normalised density cannot depend on a constant factor.
- **The 2D path is not adaptive in the outer variable** (fixed 32-point rule, `combinators.rs:170-213`): 72–79% error at σ = 10⁻² of the range.
- Fix: collect break points from the formula where possible, always subdivide a minimum number of times before trusting an error estimate, use a purely relative tolerance, and make the outer 2D integral adaptive. The closure check proposed in section 7.2 would catch all of this too, since it compares against the same integral.

**Other numerical paths.**

- A product of two factors on the same observable loses the mass beyond ±3σ of a narrow factor (2.7 × 10⁻³ at σ/range = 10⁻⁴), because the adaptive integral takes break points from the same seven hinted types as the Asimov mesh (`combinators.rs:1318-1342`). Same root cause as `EXT-04`.
- ARGUS with a negative power p is off by 4–65%, and the dijet function with p1 < 0 near √s by up to 9 × 10⁻⁴.
- `AddPdf` with invalid coefficients (sum above 1, negative values) returns negative densities and negative bin probabilities without complaint; an error is raised only for NaN coefficients, a non-positive total yield, or an event that lands where the density is not positive.
- The Exponential density underflows to exactly 0 in one far-tail case with no error.

**`EXT-12`.** ARGUS computes 1 − (m/m₀)² by subtraction, so relative accuracy degrades near the endpoint: up to 8 × 10⁻⁸ at a relative distance of 10⁻⁹, and 0.1–1.2% at 10⁻¹⁵. The density is exactly zero at and beyond the endpoint, and the two integrals over [5, m₀] and [5, 5.3] agree exactly. Writing the term as (1 − m/m₀)(1 + m/m₀) removes the loss. Low priority.

Not covered: sampling from the PDFs, conditional `GenericPdf`, and comparison with RooFit's own values for the combinator layouts.

### 7.5 B5 — One `Likelihood` trait, or `Model` as a specialised kernel?

**Recommendation: both, in that order of responsibility. Keep the binned `Model` as the fast kernel, and put one thin trait above all three models so the statistical procedures exist once.**

Facts:

- There are essentially no traits in the crate (one private helper in a plotting file). Each model type has its own free functions.
- The binned kernel is already embedded in the parametric model through `ParametricModel::add_binned_template` (`src/parametric.rs:726`), so "`Model` as a specialised kernel inside `ParametricChannel::BinnedTemplate`" is how hybrid cards work today.
- Since `v0.5.0` the crate grew from 50,199 to 84,193 lines. The three largest files are `workspace/declarative.rs` (6,622 lines), `combine_cli.rs` (5,951) and `workspace/compile.rs` (4,789).
- The procedures above the kernels are copies (AGENT, token similarity, from the first round):

| Procedure | Binned | Parametric | Discrete | Similarity |
|---|---|---|---|---|
| Fit driver | `fit.rs:570-861` | `parametric.rs:2147-2526` | — | 0.67 |
| Profile cache | `stats.rs:72-165` | `parametric.rs:3030-3144` | `discrete.rs:2202-2326` | 0.75–0.90 |
| Significance | `stats.rs:1088-1176` | `parametric.rs:3213-3303` | `discrete.rs:2332-2431` | 0.92–0.94 |
| CLs at one μ | `stats.rs:219-235` | `parametric.rs:3305-3326` | `discrete.rs:2433-2454` | 0.96–0.98 |
| Bracketing | `stats.rs:243-299` | `parametric.rs:3328-3387` | `discrete.rs:2456-2515` | 1.00 |
| Asymptotic limits | `stats.rs:452-738` | `parametric.rs:3411-3644` | `discrete.rs:2543-2790` | 0.68–0.86 |
| CLI handlers | `combine_cli.rs:1315-3986` | `combine_cli.rs:4263-5743` | | 0.18–0.72 |

  About 1,800 duplicated lines in total across some 40 pairs.

Design:

- A small trait: parameter names, bounds, initial values, POIs; `nll_and_grad`; optional `hvp`; Asimov and toy generation; masking. `Model` and `ParametricModel` implement it directly.
- `DiscreteModel` becomes an outer wrapper that minimises over indices of an inner `Likelihood`, so the envelope logic is written once and works for any inner model.
- Do not force `Model` into the parametric representation, and do not rewrite the kernels (`REV-ARCH-02`); the fast binned path is the project's performance advantage.

Order of migration: fix the P0s in place first (they are small). Then move the procedures that are already identical (bracketing, CLs, significance, profile cache; about 450 lines) and delete the copies. Then limits. Fit drivers last, since they differ most. This is `REV-ARCH-03` rescoped from XL to L.

What the split costs today, as seen in this revision: the post-fit uncertainty code (`REV-STAT-02`, `EXT-13`) exists only for the binned kernel; fit-quality warnings reach the user from the native commands but not from the front end (`EXT-15`); and the Asimov defects (`EXT-03`, `EXT-04`) live only in the parametric stack while the binned one is exact. Each follows from procedures being attached to a model type instead of an interface.

### 7.6 B6 — Adoption strategy

The recommendation is unchanged from the first version. This revision adds measurements behind it (`findings/b6adopt.md`, AGENT; rows marked COMBINE were checked against real Combine by me).

**Strict parity or safe defaults?** Analysts decide whether to trust a replacement by running it on their own cards and comparing numbers with Combine. An unexplained difference reads as a bug in the new tool, even when Combine is the one that is wrong. So:

- **`combine-fit combine …` reproduces Combine by default**, including documented statistical quirks such as `n + nOtherFloatingPOI`, and including Boost `program_options` parsing behaviour.
- **Every reproduced quirk prints one line with a stable identifier**, for example `[quirk Q012] dof = K + floating POIs, as Combine; the native command uses K`.
- **A quirk registry drives a switch** (`--quirks strict|safe|list`). The existing `research/combine/04_QUIRKS` is the natural source. Each quirk gets a test in both modes.
- **Never reproduce** silent-failure behaviour (for example exiting 0 after an error). Matching Combine's exact non-zero exit codes is low priority, since scripts test for non-zero.
- **The native `combine-fit <command>` interface always uses the correct behaviour.**

A `--strict-combine` opt-in, with safe behaviour as the drop-in default, gets this backwards: the first comparison an analyst makes would fail.

Section 2 supplies candidates for the registry beyond `REV-STAT-04`: the lower error on a disjoint 68% set (nearest crossing in Combine, outermost in `combine-fit`), `[nofloat]` floating in fits, `lnU` in `allConstrainedNuisances`, the construction-time parameter count in the discrete-profiling penalty, toys generated at r = 0, and the positive −2σ expected limit under `--rule Pmu` (`REV-STAT-03`). Section 7.2 adds one of a different kind, a difference to announce and not to reproduce: Combine's Asimov dataset for an unbinned channel is binned at the observable's binning, so the two tools part ways when that binning is coarser than the signal.

**How close is the front end today?** 43 command-line and output behaviours were tested on a counting card and compared with Combine's source: **26 match, 17 differ.** I confirmed five of the differences against real Combine.

| Behaviour | Combine | `combine-fit combine` | |
|---|---|---|---|
| Unambiguous prefix of a long option (`--nam Foo`) | Accepted; writes `higgsCombineFoo.AsymptoticLimits.mH120.root` | `--nam: not supported; stopping rather than ignoring it` | COMBINE |
| Unknown option | `Invalid options: unrecognised option '--fooBar'`, exit status 231 | Exit status 1 | COMBINE |
| No datacard | Exit status 234 | Exit status 1 | COMBINE |
| `--saveToys` with the default seed | File name gains `.123456.` | No seed in the name; the `toys` directory is empty and the toys go to a JSON sidecar | COMBINE (name) |
| A `value<bool>` option given bare (`--uncapped`) | `the required argument for option '--uncapped' is missing` | Accepted, prints a significance | COMBINE |
| A switch followed by a value (`--useMinos 0`) | Rejected | Accepted | |
| `--PO` and `-P <model>` outside MultiDimFit; `-M ProfileLikelihood`, `-M MaxLikelihoodFit` | Rejected or not registered | Accepted | |
| `--expectedFromGrid Q` | File name gains `quantQ.` | Not added | |
| `--keyword-value FOO=3` | String branch | Float branch | |
| Output file after a failed run | An empty file is left behind | No file | |
| `-h` | Boost's option table, filtered by `-M` | A fixed 46-line text | |

- What matches matters more: the output file name, and all ten branches of the `limit` tree with their types, which is what downstream scripts read.
- Rejected methods: `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`, `ChannelCompatibilityCheck`, and `GoodnessOfFit` with `KS` or `AD`. About 45 commonly used options are rejected with a clear message, among them `--text2workspace`, `--saveFitResult`, `--saveSpecifiedNuis`, `--plots`, `--fork`, `--frequentist`, and `-t N` with N > 0 for the asymptotic methods and fits. Refusing loudly is the right behaviour, but each is a script that will not run unchanged. Wave 4 commit messages claim several of these; not audited.
- The prefix rule is the one to fix first. Boost accepts any unambiguous prefix, real scripts rely on it, and the front end hard-codes only two aliases.

**Numerical parity on what was compared (COMBINE).** Section 8 lists every card run through both tools. Where no defect from this report is triggered, the two agree to about 0.1%: asymptotic limits on a counting card (4.5728 against 4.5682 observed), limits and best fit on a card with five empty bins, and a profile-likelihood scan to 3 × 10⁻⁸ in ΔNLL. On the repository's two showcase cards, a 300-nuisance counting card and a real 1,786-channel analysis, the expected significance agrees to 5 × 10⁻⁵ and 2 × 10⁻⁵.

**Distribution.**

- **Static musl binaries first.** This now rests on a build, not an inference. `Cargo.lock` has no `-sys`, `cc`, `cmake` or `pkg-config` packages and there is no `build.rs`. All four builds (x86_64 and aarch64 musl, with and without `plots`) succeeded offline from a macOS host using only the toolchain's own `rust-lld`, in one to two minutes each.
  - The x86_64 binary is static-pie, the aarch64 one a plain static executable.
  - **I ran the x86_64 binary on AlmaLinux 9.8** in the Combine container: `ldd` reports "statically linked", and its asymptotic limits on the counting card agree with the Combine installed next to it to 0.1%.
  - The release profile keeps debug information, so the binaries are 74–125 MB as built and 8–15 MB stripped. Strip them for distribution.
  - Publish both architectures per release and place them on CVMFS. For binary users the 1.91 minimum Rust version is then irrelevant.
- **conda-forge second.** It is where much of the analysis community already gets non-CMSSW tools. The minimum Rust version (1.91, released 2025-10-30) is satisfied by conda-forge's current `rust` package.
- **Python wheels third**, built with an `abi3` wheel per platform, and only after a narrow facade exists.
  - A minimal facade is 12 functions over two model families (binned datacard, and workspace or parametric); they are listed with signatures in `findings/b6adopt.md`.
  - None of the 17 argument and result types implements `Serialize`; `serde` is built without `derive`, and the CLI assembles its JSON by hand. `REV-ARCH-08` is therefore a prerequisite.
  - One function in that set hides failures: `stats::significance` (`src/stats.rs:1180`) returns a zero `Significance` on error instead of a `Result`. A facade must not inherit that.
  - Exposing the current public surface would freeze it.

**Testing without CMSSW in public CI.**

1. **Hermetic tier, every push:** unit tests plus the property tier from section 3.1 and the fuzz smoke.
2. **Golden-vector tier, every push:** Combine outputs for a fixed corpus, generated offline, committed with the Combine version and container digest; CI only compares.
3. **Live open oracle, every push:** pyhf for binned cards through the HS3/pyhf codec; arbitrary-precision references for special functions.
4. **Refresh tier, manual:** a job on a runner with CVMFS or the standalone Combine container, used only to regenerate golden vectors. The project already works this way informally: its tests embed numbers obtained from a local Combine container. What is missing is a script that regenerates them, so that each number can be traced and refreshed.
5. **Adoption metric, nightly:** load-and-fit sweep over public statistical-model records, counting models that compile through their datacard *with a finite NLL* (section 7.1 explains why "compiles" alone is not enough).

---

## 8. Comparison against real Combine

The first version of this report said no Combine installation was available. That was wrong: the project has its own oracle, a Docker container (`cascades-combine`) that its integration tests cite. Everything marked COMBINE in this report was run there by me.

| Property | Value |
|---|---|
| Container | `cascades-combine`, image `cascades-combine:el9`; AlmaLinux 9.8; x86_64, emulated on an arm64 host |
| Software | CMSSW_14_1_0_pre4, ROOT 6.30.07, Combine under `/cmssw/CMSSW_14_1_0_pre4/src/HiggsAnalysis/CombinedLimit` |
| Combine version | v10.3.1: the binary prints `<<< v10.3.1 >>>` at start-up, and the project's documentation says the same. The source tree has no git metadata. |
| `combine-fit` | `8c8e2ba`, release build without `plots`, run on the host; and the static musl build, run inside the container |
| How | `live/scripts/cmb.sh '<commands>'` runs the commands with the CMSSW environment in a scratch directory inside the container. Files go in and out with `docker cp`. A Combine command on a small card takes one to three minutes under emulation; the largest run took 15 minutes. |

One observation about versions: the front end's banner says `Combine v11.1.0 command line`, while the oracle is v10.3.1. Parity statements, and the quirk registry of section 7.6, should record the Combine version each behaviour was checked against.

**Every comparison made.**

| # | What | Real Combine | `combine-fit` | Outcome | Section |
|---|---|---|---|---|---|
| 1 | Counting card, `-M AsymptoticLimits` | Observed 4.5682; expected 0.9612 / 1.3369 / 1.9844 / 3.0126 / 4.4172 | 4.5728; 0.9618 / 1.3374 / 1.9816 / 3.0106 / 4.4172 | Agree to 0.1% | 7.6 |
| 2 | Card A (empty bin, background 0.8 ± 1.0): best fit, limits, significance | r̂ = −1.645 (−0.355/+2.636); observed 5.4320; Z = 0 | r̂ = −2.000 (−0.000/+3.020); observed 5.4271; Z = 0 | **Best fit differs** (`REV-STAT-01`); limits agree to 0.2% | 2.1 |
| 3 | Card A, 41-point profile scan | — | — | ΔNLL shapes agree to 3 × 10⁻⁸ wherever `combine-fit` does not clamp | 2.1 |
| 4 | Card B (five empty bins and a control bin) | r̂ = −0.803 (−0.197/+0.452); observed 0.5364 | r̂ = −0.806 (−0.194/+0.454); observed 0.5358 | Agree | 2.1 |
| 5 | Card C (empty bin, background 3 ± 3) | r̂ = +0.651 (−0.644/+0.684); Z = 1.011; observed 1.9298; median 1.5234 | r̂ = +0.580 (−0.580/+0.754); Z = 0.998; observed 1.9128; median 1.5145 | **Differ** (`REV-STAT-01`) | 2.1 |
| 6 | One-bin card with MC statistics, post-fit background band, `-M FitDiagnostics --saveShapes --saveWithUncertainties` | 8.08 (2,000 toys; exact 8.165) | 10.80 | **Differ** (`REV-STAT-02`) | 2.2 |
| 7 | Masked signal region, same method, two hidden observations | 8.01 / 5.38 in both runs | 6.17 / 4.25, then 4.69 / 2.97 | **Differ** (`EXT-13`) | 2.2 |
| 8 | `gmN` with `rate -1` on a shape process, `text2workspace.py` | Accepted | Stops with an error | Differ (`REV-PHYS-03`) | 2.3 |
| 9 | `gmN 0` with a non-empty template | `RuntimeError: Mismatch in normalizations` | Runs, 0.5 per bin | Differ; Combine refuses the card | 2.3 |
| 10 | Card with two minima, `-M MultiDimFit --algo singles`, with and without `-P r --setParameters r=1` | `+1.122 +0.928/+2.417`; `+3.022 -0.972/+0.517` | `+1.122 -0.560/+2.547`; `+3.021 -2.262/+0.520` | Same minima; errors differ (convention) | 2.3 |
| 10b | `[nofloat]` nuisance fitted with r fixed, `-M MultiDimFit --algo singles --redefineSignalPOIs bsys` | `+3.786 -0.806/+0.744`, with and without the flag | `+3.786 -0.811/+0.748`, with and without the flag | Agree; the flag has no effect on a fit in either tool | 2.3 |
| 10c | Counting card, `-M AsymptoticLimits --run blind --rule Pmu`, at 95% and 90% CL | −2σ limit 0.2441; at 90% CL 0.5638, with −1σ at 0.5662 | −2σ limit 0.2508; at 90% CL 0.5674, with −1σ at 0.2277 | Same positive −2σ value in both (`REV-STAT-03` is shared); the −1σ value at 90% CL differs | 2.3 |
| 11 | Narrow-peak unbinned cards, `-M AsymptoticLimits --run blind`, eight cards | See the table in 7.2 | | Agree to 0.1% when the peak is resolved; **differ by −61% to ×3.8** otherwise (`EXT-03`, `EXT-04`) | 7.2 |
| 12 | Asimov dataset written by `-M GenerateOnly -t -1 --saveToys` | 3,600 entries at bin centres with `setBins(3600)`; 100 with default binning | Continuous quadrature mesh | Different constructions | 7.2 |
| 13 | Five command-line behaviours | See the table in 7.6 | | Differ (`EXT-18`) | 7.6 |
| 14 | A `RooCompositeDataStore` workspace written with ROOT 6.30.07 | 8 entries, two observables, one category | Decoded identically | Agree | 7.1 |
| 15 | Static x86_64 musl binary executed inside the container | — | Runs; limits as in row 1 | — | 7.6 |
| 16 | The repository's showcase card 2 (100 bins, 300 `lnN` nuisances, counting), `-M Significance -t -1 --expectSignal 1` | Z = 0.855894 | Z = 0.855934 | Agree to 5 × 10⁻⁵ | 8 |
| 17 | The repository's showcase card 1, a real analysis (1,786 channels, 88 `lnN`, 8 `rateParam`, `autoMCStats`), same method. Workspace built with the showcase's four expert options to `text2workspace.py`. | Z = 2.19565 | Z = 2.19569 | Agree to 2 × 10⁻⁵ | 8 |

Read in the container's Combine source, not executed: the Asimov construction (`src/ToyMCSamplerOpt.cc:191-260`), the discrete-profiling penalty count (`src/CachingMultiPdf.cc:31-34`, `interface/RooMultiPdfCombine.h:29`, `:49`), and the normalisation check behind row 9 (`python/ShapeTools.py:550`).

**What this does and does not establish.**

- Where no defect in this report is triggered, the two tools agree to about 0.1% on limits and to 3 × 10⁻⁸ on a likelihood scan. That is a good base.
- Rows 16 and 17 reproduce the agreement figures in the showcase's own README (0.004% and 0.002%). For row 17 real Combine needed 345 s to build the workspace and 532 s to fit in the emulated container, and `combine-fit` 6 s on the host. The two timings are not like for like, but they are in line with the native figures quoted there.
- Rows 1 to 15 use small synthetic cards, written to isolate one mechanism each. Only one real analysis card was run through both tools, and only with one method.
- Toy-based methods, the physics models (`REV-PHYS-02`, `-05`) and discrete profiling were not compared with real Combine; the statements about Combine there come from its source.
- One attempt failed: Combine's `FitDiagnostics` wrote no post-fit shapes for the two-POI workspace of `REV-STAT-02`(b), so that reference value is from first principles.

---

## 9. Reproduction bundle

`research/review/06_external_repro/` holds the harnesses, inputs and outputs behind every RUN, AGENT and COMBINE result. Nothing in it is part of the build.

**Layout.**

| Path | Content |
|---|---|
| `findings/<key>.md` | One file per sub-agent task: verdict, evidence level, commands and a "Not done" list for each claim. These are the detailed record behind sections 2 and 7. |
| `ext_<key>_*.rs` | Rust harnesses. Copy into `examples/` on a checkout of `8c8e2ba`, then `cargo build --release --no-default-features --example <name>`. |
| `ext_<key>_*.py`, `*_mpmath.py` | Reference calculations and helpers (need numpy, mpmath or uproot). |
| `<key>_inputs/`, `stat01_card/` | Datacards and shape files used by the harnesses. |
| `outputs/<key>_*.txt` | Raw outputs quoted in the findings. First-round outputs have the prefixes `asimov_`, `bnb_`, `fuzz_`, `b4_`, `stat01_` and `workspace_`. |
| `live/` | The comparisons with real Combine: `scripts/` (container wrapper, workspace generators, readers), `inputs/` (cards, shape files and workspaces) and `outputs/` (transcripts from both tools). |

**Keys.**

| Key | Subject | Sections |
|---|---|---|
| `p0stat` | `REV-STAT-04`, `REV-STAT-05` | 2.3 |
| `p0diag` | `REV-STAT-02`, `REV-ARCH-01` | 2.2 |
| `p0num` | `REV-NUM-03`, `-04`, `-07` | 2.3 |
| `p0physm` | `REV-PHYS-02`, `-05` | 2.3 |
| `p0physc` | `REV-PHYS-03`, `-04` | 2.3 |
| `sweepbugs` | The eight P1 bug claims, `REV-UX-10`, `REV-ARCH-05` | 2.4 |
| `sweepstatus` | Status of every backlog item at `v0.6.0`; code metrics | 5, 7.5 |
| `b1dec`, `b1a` | Workspace decoder: corpus, fuzzing, class coverage | 7.1 |
| `b2asi`, `b2a` | Asimov generator | 7.2 |
| `b3bnb`, `b3a` | Branch-and-bound | 7.3 |
| `b4pdf`, `b4` | PDFs and special functions | 7.4 |
| `b6adopt` | Command-line parity, static builds, Python facade | 7.6 |
| `live` | Everything in section 8 | 2.1, 2.2, 2.3, 7.2, 8 |

**The commands behind the headline results.**

| Result | Command |
|---|---|
| `REV-STAT-01` gradient | `ext_p0_stat01 stat01_card/card.txt` |
| `REV-STAT-01` against Combine | `live/scripts/run_stat01_cards.sh combine` in the container, and the same script with `<path>/combine-fit combine` on the host, from `live/inputs/` |
| Gradient-free minimum | `ext_live_stat01_min <card> <r_lo> <r_hi>` |
| `REV-STAT-01` on a real card | `ext_live_card_exposure <card> 120 60 777 -5 20` on the card in the repository's `cms_combine_showcase/card1_cms_susy_1786bin_88lnN/` |
| `REV-STAT-03` against Combine | `combine -M AsymptoticLimits live/inputs/count.txt --run blind --rule Pmu -m 125` with each tool, then again with `--cl 0.9` |
| Showcase cards through both tools | The commands of the repository's `cms_combine_showcase/run_comparison.sh`; transcripts `live/outputs/showcase_*.txt` |
| `EXT-01` | `ext_b3a_audit two b_bumps=125:-160 count=gmn1 n_a=6 dfa=0.05` |
| `EXT-02` | `ext_b3a_audit two mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34` |
| `EXT-03`, `EXT-04` in the library | `ext_b2asi_lab eps1d <shape> <sigma> 40 1e2,1e4,1e6` |
| `EXT-03`, `EXT-04` against Combine | `live/scripts/mk_asimov_ws.py` and `mk_asimov_ws2.py` in the container, then `combine -M AsymptoticLimits card_<tag>.txt --run blind` with each tool |
| `EXT-06` allocation request | `ext_b1a_fuzz replay L3 <ws.root> - 2842 6158 <tmpdir> --random 0 --trace` |
| `EXT-13` | `combine -M FitDiagnostics card.txt --setParameters mask_SR=1 --saveShapes --saveWithUncertainties` on `p0diag_inputs/c/` with each of the two shape files copied to `shapes.root` (Combine needs `text2workspace.py --channel-masks` first) |
| `EXT-14`, `EXT-17` | `ext_b4pdf_main`, then `ext_b4pdf_ref.py` |

Notes for anyone re-running:

- Fuzz replays need `--random 0`, the setting the sweeps were run with.
- The public `.root` corpus used in section 7.1 (604 files) is not in the bundle; `findings/b1dec.md` lists its sources.
- Paths in the outputs were rewritten to `<scratch>`.
- The harnesses were written by review sub-agents and by me as evidence, not as maintained code. I read the parts that produce the quoted numbers, not every line.
