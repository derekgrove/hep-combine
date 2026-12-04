# Track T1 `eng` — binned-engine fixes (Part A.1) and Krylov / global impacts (Part B.1)

Read `00_GROUND_RULES.md` first. Then: Round 1 report §2.1, §2.3 (`REV-NUM-03`, `REV-STAT-04`, side finding
`EXT-16`), §2.4 (`REV-NUM-05`), §3.1; Round 1 `findings/p0num.md`, `findings/p0stat.md`, `findings/sweepbugs.md`
and the harness table in the Round 1 `README.md`. Then look at what the hardening actually changed:
`git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/model.rs src/fit.rs src/krylov.rs src/robust_hesse.rs src/multidim.rs src/roots.rs src/root_math.rs`.

## Primary 1 — do the `v1.0.1` engine fixes hold? (Part A.1)

**1a. `REV-STAT-01` / `REV-NUM-02`, zero-count Barlow-Beeston gradient.** Round 1 numbers:
- Gradient harness `ext_p0_stat01 stat01_card/card.txt` (after `mk_shapes.py`): at r = 0 analytic +0.300000000
  vs central difference +0.240000000; r = 0.2: 0.308923668 vs 0.266958102; r = 0.5: 0.321582594 vs 0.306464621;
  r = 1 equal.
- Cards A, B, C (`live/inputs/stat01`, `stat01b`, `stat01c`; script `live/scripts/run_stat01_cards.sh <bin> combine`;
  Combine reference transcript `live/outputs/stat01_cards_combine_transcript.txt`):

  | Card | Real Combine | `combine-fit` front end at `8c8e2ba` |
  |---|---|---|
  | A | r̂ = −1.645 (−0.355/+2.636); observed limit 5.4320; Z = 0 | r̂ = −2.000 (−0.000/+3.020); 5.4271 |
  | B | r̂ = −0.803 (−0.197/+0.452); observed limit 0.5364 | r̂ = −0.806 (−0.194/+0.454); 0.5358 |
  | C | r̂ = +0.651 (−0.644/+0.684); Z = 1.011; observed 1.9298; median 1.5234 | r̂ = +0.580 (−0.580/+0.754); Z = 0.998; 1.9128; 1.5145 |

- Gradient-free minimum harness `ext_live_stat01_min <card> <r_lo> <r_hi>` (ranges `-2 2`, `-1 3`, `0 20`).
- Real card: `ext_live_card_exposure <card> 120 60 777 -5 20`; Round 1 output
  `live/outputs/realcard_exposure_60toys.txt` (5 of 60 fits ended with pinned bins; two stopped 1.3e-3 and 0.8e-3
  above the minimum of the library's own NLL).

Re-run all of it against `b58cd41` with the same commands (front end *and* native `fit` / `limits` /
`significance`), old vs new side by side. Then stress it:
- Write a randomized **finite-difference vs analytic gradient** harness (`eng_gradcheck`): many small random
  cards (1–8 bins; zero-count bins whose MC error is above and below the yield; yields driven negative by a
  negative r or by a shape morph; `rateParam` with formulas; asymmetric `lnN`; `gmN`; `shape` morphs;
  `autoMCStats` thresholds 0 and > 0, i.e. both Gaussian and Poisson per-process variants), random parameter
  points including points close to the pinning transition and to parameter bounds. Use Richardson-extrapolated
  central differences; at a genuine kink compare each one-sided derivative with what the code returns. Report
  the worst relative error per case class, and any point where the analytic gradient is not a sub-gradient.
- Is the pinned-bin logic duplicated? Find every place that re-derives the profiled Barlow-Beeston parameter or
  its derivative (`grep -n "pinned\|bb_" src/*.rs src/**/*.rs`): Hessian, HVP (`krylov.rs`), `diagnostics.rs`,
  `postfit_shapes.rs`, `global_impacts.rs`, `impacts.rs`, the parametric `BinnedTemplate` channel, toys. Check
  each copy against finite differences at a pinned bin.
- Card A's likelihood scan (`-M MultiDimFit --algo grid`): Round 1 found ΔNLL clamped to 0 for points below the
  reported best fit (`src/multidim.rs`). Is a deeper point now reported honestly?

**1b. `EXT-16`, covariance with a parameter on a bound.** Round 1: a converged fit reported `r = 10.000000 ± NaN`
because the full Hessian was inverted (`ext_p0num_bound.rs`, `p0num_inputs/mk_bound_card.py`). Re-run; then
stress: several parameters on bounds, a bound parameter strongly correlated with r, r itself on a bound, a
zero-curvature *free* direction. Compare reported errors with the inverse of the free block of an independent
finite-difference Hessian of `Model::nll` (numpy). Check the same cards through `--robust-hesse`
(`src/robust_hesse.rs`) and through the Krylov covariance (`poi_covariance_matrix_free`, `hessian_diag`).

**1c. `REV-NUM-03`, finite-difference step scale.** Round 1 (`ext_p0num_scale.rs`, `p0num_inputs/mk_scale_cards.sh`),
reported error / exact for a `rateParam` of size R̂: 1 and 1e6 → 1.000; 1e9–1e11 → 0.95–1.06; 1e12 → NaN
(not converged); 1e-4 → 0.995; **1e-5 → 0.0049 (converged = true)**; 1e-6, 1e-7, 1e-9 → 3.3, 10, 100.
Re-run the whole ladder 1e-9 … 1e12, then stress: two parameters of scale 1e-9 and 1e12 in the same fit, a
parameter whose allowed range is [0, 1e-6], strongly correlated pairs of different scales. A wrong error on a
fit reported as converged is the failure to look for.

## Primary 2 — Krylov HVP and global impacts (Part B.1; not read in Round 1)

Files: `src/krylov.rs` (2,635 lines: `nll_grad_hvp`, `hvp`, `hvp_free`, `hessian_diag`, `hinv_solve`,
`poi_covariance_matrix_free`, `fit_krylov`, `directional_decomposition`), `src/global_impacts.rs` (1,775 lines:
`global_observable_impacts*`, `propagate_masked_observables*`, `propagate_all_masked_channels`), CLI
`krylov-fit` and `global-impacts`, tests `tests/wave4_krylov_impacts.rs`. Read both files in full.

**2a. `hvp(v)` against central differences of `Model::nll_and_grad`.** Random directions v at random points, on
small cards and on the real 1,786-bin card, covering explicitly: pinned zero-count BB-lite bins (both sides of
the pinning transition), parameters on active bounds (`hvp` vs `hvp_free`), `rateParam` formulas, shape morphs
(inside and outside |θ| = 1), asymmetric `lnN` near θ = 0, `gmN`. Report worst relative error per class. Also:
`hessian_diag` vs the true diagonal; `hinv_solve` — does `PcgResult` ever report success with a large true
residual ‖Hx − b‖, what happens with negative curvature or a singular direction, is the preconditioner valid
when a diagonal entry is ≤ 0; `poi_covariance_matrix_free` vs the dense inverse of the free block.

**2b. `fit_krylov` vs `fit()` vs real Combine, on the real card.** Solution (r̂ and max |Δθ|/σ over all 97
parameters), the library's own `Model::nll` at each solution (which is lower, by how much), EDM, convergence
flags, iterations, wall time (median of 5). Also on ~20 background-only pseudo-experiments from the exposure
harness (including ones with r̂ < 0 and pinned bins) and with r̂ on its lower bound: does `fit_krylov` ever
return a worse minimum while reporting convergence? Then real Combine on the same card: build the workspace
with the exact `text2workspace.py` options of `cms_combine_showcase/run_comparison.sh` (Round 1 transcript:
`live/outputs/showcase_card1_combine.txt`; ~345 s, 2.3 GB) and get r̂ with its 68% interval for the card's
observation plus one offset-free quantity (observed significance or q(r = 1)) to compare with `fit`,
`krylov-fit` and the front end. At most three Combine commands on this card, sequential, ≤ 3000 s each, in the
background while you do 2a and 2c. Round 1 reference: expected significance 2.19565 (Combine) vs 2.19569.

**2c. `global_observable_impacts`.** First establish from the code what is being computed and state it as a
formula. Then test:
- *Closure*: do the impacts of all global observables plus the data-statistics term add in quadrature to the
  POI variance from the Hessian? On which cards does it fail (pinned bins, bounds, asymmetric `lnN`,
  `rateParam` with no constraint, Poisson-constrained `gmN`/BB terms)?
- *Against brute force*: shift one global observable (a constraint's central value) by its σ, refit, and compare
  Δr̂ with the reported impact (sign and size); do the same for a ±√n shift of one bin's observed count.
- *Group decomposition*: groups with strongly correlated members; a nuisance in two groups; the remainder term.
- *Dense vs `--krylov`* on the real card: per-entry agreement, ranking of the top 20, wall time.
- *Masked channels* (`propagate_masked_observables*`): nothing reported for a masked channel may depend on its
  hidden observed counts — change them and diff the complete output. Compare the propagated uncertainty with
  the exact value on Round 1's masked card `p0diag_inputs/c/` (two shape files with hidden counts (61, 37) and
  (347, 263); Combine 8.01 / 5.38 with 2,000 toys, exact 8.04 / 5.53).
- CLI: `krylov-fit` and `global-impacts` on the real card — are convergence problems reported, are exit codes
  non-zero on failure, is the JSON complete?

## Secondary (only after the above is written up)

- `REV-STAT-04` stale `singles` intervals after a deeper minimum: `p0stat_inputs/dw_singles.txt`, commands in
  Round 1 `findings/p0stat.md` (Round 1: `+1.122 -0.560/+2.547` with `-P r --setParameters r=1`, no warning).
- `REV-NUM-05`: `sweepbugs_inputs/sqrt_card.txt` (NLL = +∞ at r = 0), `brentq` returning `Ok(5e-13)` on a NaN
  function, `poisson_errors(NaN)` not terminating (`ext_sweepbugs_num.rs`).
- Mutation check of the test tier: in a private copy (ground rule 2), put the old `pull = 1.0` behaviour back
  for pinned bins and run `cargo test --offline --test hardening_core`. Does any test fail? Which?

## Deliverables

`findings/eng.md` in the bundle with the skeleton from the ground rules; harnesses as `ext2_eng_*.rs`; raw
outputs `outputs/eng_*.txt`; Combine transcripts under `live/eng/`. Include the Part A rows for `REV-STAT-01`,
`REV-NUM-02`, `REV-NUM-03`, `EXT-16`, `REV-STAT-04`, `REV-NUM-05`, and a real-card table: `fit` / `krylov-fit` /
front end / Combine for r̂, interval, significance or q, NLL difference, wall time.
