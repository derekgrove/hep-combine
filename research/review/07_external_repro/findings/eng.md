# eng — binned-engine fixes (Part A.1) and Krylov / global impacts (Part B.1)   (audit target b58cd41; track T1 of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)

Status: COMPLETE

Paths: `$R2 = /private/tmp/claude-501/s/838206675021/scratchpad/r2`, `$E = $R2/tracks/eng` (scratch), bundle
`$BUNDLE = research/review/07_external_repro`. Harnesses were built in `$R2/cf` with
`cargo build --release --offline --example <name>` (default features) and are copied into the bundle as `ext2_eng_*.rs`.
Round 1 harnesses were copied unchanged as `examples/eng_<orig>.rs` (no API drift: all compiled as-is).

## 1. Part A verdicts

| ID | verdict | level | old (8c8e2ba) | new (b58cd41) | what was stressed |
|---|---|---|---|---|---|
| REV-STAT-01 | VERIFIED (so far) | RUN | card A r̂ = −2.000 (−0.000/+3.020); card C r̂ = +0.580, Z = 0.998; gradient-free min 9.8e-3 / 3.5e-4 / 3.9e-2 below lib fit | card A r̂ = −1.646 (−0.354/+2.637) [Combine −1.645 −0.355/+2.636]; B −0.806 (−0.194/+0.455) [−0.803 −0.197/+0.452]; C +0.651 (−0.644/+0.684), Z = 1.01169 [+0.651 −0.644/+0.684, Z 1.01114]; lib fit = gradient-free min to ≤ 6e-14 on all 3 | 1,655 random points × 60 random cards (gradient vs Richardson FD), toy-like bb_gobs ≠ 0, points bisected onto the pinning transition; 1-D transition probe |
| REV-NUM-02 | VERIFIED (so far) | RUN | ∂NLL/∂r analytic 0.300 vs FD 0.240 (r=0); 0.3089 vs 0.2670 (0.2); 0.3216 vs 0.3065 (0.5) | 0.240000000 vs 0.240000000; 0.266958101 vs 0.266958102; 0.306464622 vs 0.306464621 | same as above |
| REV-NUM-03 | VERIFIED for `fit`; PARTLY for `krylov-fit` (new eng-2) | RUN | err/σ_exact: 1e-5 → 0.0049 (conv=true); 1e-6 → 3.32; 1e-7 → 10.05; 1e-9 → 100.0; 1e12 → NaN (not conv.) | 1e-9…1e-4 → 0.99995; 1 … 1e12 → 1.000000; all converged. Range [0,1e-6] (N2): 5e-10 exact. Scales 1e-9 & 1e12 in one fit (N1): `fit` exact; `krylov-fit` conv=false "EDM above tolerance", NLL 8.5e8 above `fit` (loud). Correlated pair, ratio ≥ 1e9: `fit` σ exact but conv=false (P2); `krylov-fit` σ_r 0.197× exact, conv=true (eng-2) | `ext2_eng_mk_cov_cards.py`, `ext2_eng_n6_scales.sh`, `ext2_eng_pcg.rs`; `outputs/eng_cov_exact_reference.txt`, `eng_covcheck.txt`, `eng_n6_scales.txt` |
| EXT-16 | VERIFIED for the Round 1 repro; new inconsistency eng-3 | RUN | K5 cards: r = 10.000000 ± NaN (conv=true); L1/L2 converged=false r = 1.000000 ± NaN | K5: r = 10.000000 ± 1.00e-2 (exact √n/s = 1.00e-2); L1/L2: r = 1.000010 ± 1.00e-3 (exact 1.000005e-3), conv=true; L3: 1.100000 ± 1.05e-3 (exact 1.0488e-3). Several bound params (B3), r on its bound (B2): finite, match the free-block reference. Flat free direction (B4): conv=true with arbitrary finite σ_R1 = 2.66e4 (krylov 4.95e4, robust 1.78; true ∞) → P2. Bound param correlated with r: eng-3 | cov cards in `eng_inputs/cov/` |
| REV-STAT-04 (singles part, secondary) | VERIFIED (singles); Impact unchanged | RUN | CLI `-P r --setParameters r=1`: r = +1.122 −0.560/+2.547, no warning; library `singles: best 1.1219` next to best_poi 3.0212 | CLI (r=1, 0.5, 1.1): `+3.021 −0.997/+0.520`, warning printed twice; library `singles: best 3.0212 lo 2.0238 hi 3.5410` (truth 3.020, [2.020, 3.545] at grid step 0.005). `Impact("bkgsys")` still reports r̂ = 1.1219 at the local minimum with no warning (Round 1's "staleness by omission", not addressed) | `outputs/eng_revstat04_dw_singles.txt`, `eng_revstat04_dw_library.txt` |
| REV-NUM-05 (secondary) | VERIFIED | RUN | sqrt_card: NLL = +∞ at r = 0, fixed-r fit not converged; `brentq` → `Ok(5.457e-13)` on NaN; `poisson_errors(NaN)` hangs; `@0^@1` d/d@1 NaN | NLL at r = 0 finite (−13.0259), fixed-r = 0 fit converged; `fit`/`significance`/`limits` on sqrt_card exit 0 (obs 3.8537); `brentq` → `Err("NaN evaluation f(0.3)")`; `poisson_errors(&[NaN])` → `[(NaN, NaN)]` immediately; `@0^@1` at (−2,2) grad [−4, 0]. Guard is `x == 0` exact (`src/formula.rs:383`), so the derivative is still +∞-like just above 0 — fine for a fixed r = 0, noted only | `outputs/eng_revnum05.txt` (`eng_sweepbugs_num <sqrt_card>`) |

## 2. New findings

### eng-1 (P1) — global impacts drop the MC-stat impact of every *pinned* zero-count Barlow-Beeston bin and book it as "data_stat"
- Where: `src/krylov.rs:912-918` (pinned branch of the BB tangent computes `x_b.d` but never sets `bb_active[j]`)
  consumed by `src/global_impacts.rs:471-475` (`impact = if decomp.bb_active[b] { decomp.bb_dx[b] } else { 0.0 }`).
  The pinned bin's whole NLL, ½(x_pin(θ) − g_b)², is the BB constraint term, but its curvature is accumulated in the
  "data" reverse pass (pinned pull `−(x−g)/T`, `src/krylov.rs:1003-1004`), so `data_hessian_quad` absorbs it and the
  closure still holds exactly — the breakdown is silently wrong, not the total.
- Expected value: the impact of global observable g_b is dθ̂_p/dg_b = u_p·∂x_pin/∂θ (differentiate
  ½(x_pin(θ) − g)²: ∂²/∂θ∂g = −∂x_pin/∂θ), checked by brute force: shift `bb_gobs[b]` by ±0.05, refit at EDM 1e-14,
  central difference.
- Measured (`ext2_eng_gimpacts.rs`, `outputs/eng_gimpacts_bruteforce.txt`; random cards from
  `ext2_eng_mk_random_cards.py $E/rc 60 2026`, r range [−10, 20]):

  | card | pinned bin | reported impact | brute force | u·dx_pin/dθ (computed by the library, discarded) |
  |---|---|---|---|---|
  | rc/c39 | prop_binch1_bin4 | 0 | −1.724464 | −1.724411 (largest single impact on the card; total σ_r = 1.992) |
  | rc/c13 | prop_binch1_bin4 | 0 | −0.185562 | −0.185187 (largest single impact) |
  | rc/c54 | prop_binch0_bin1 | 0 | −0.167442 | −0.167435 |
  | rc/c52 | prop_binch0_bin0 | 0 | −0.145807 | −0.145762 (largest single impact; reported top entry is −0.040) |

  On the same cards every Gaussian / asymmetric / Poisson / active-BB entry agrees with brute force to ≤ 1 %
  (e.g. c26 lumi −0.155273 vs −0.155273, BB −2.800582 vs −2.801737; c50 per-process Poisson −0.800581 vs −0.801513;
  c2 gmN −2.145600 vs −2.145601). c39: reported BB-MC total 0.926 and data_stat 1.644; with the pinned entries the
  BB-MC total is 1.97.
- Repro: `cd $R2/cf && ./target/release/examples/eng_gimpacts $E/rc/c39/card.txt -10 20` (after
  `python -I ext2_eng_mk_random_cards.py $E/rc 60 2026`).
- Consequence for the breakdown (c39): σ_r² = 3.969 = data 2.704 + nuis 0.408 + active BB 0.857. The brute-force
  pinned impacts alone have Σ² = 3.01, so the pinned bins' gobs carry most of the uncertainty while the report
  ranks them 0 and inflates `data_stat` (brute-force data response √Σ(∂r̂/∂n_b)² n_b = 0.742 vs reported 1.644;
  on c52 0.022 vs 0.133).
- Smallest fix: in the pinned branch set a `bb_pinned[j]` flag and report `impact = x_b.d` for pinned bins. Note the
  pinned term's curvature is ∇x_pin∇x_pinᵀ + (x_pin − g)∇²x_pin; only the first part is (impact)², the signed second
  part has to stay in a signed remainder for the closure (on c39 moving all of it out of data would make the data
  variance negative).
- Level: RUN.

### eng-2 (P1) — `hinv_solve` declares convergence on a scale-dependent residual: `krylov-fit` POI error 5× too small, reported converged
- Where: `src/krylov.rs:1808` (`target = tol * ||rhs||` in raw parameter units), tests at `:1838`, `:1846`, `:1880`;
  consumer `fit_krylov` POI errors `src/krylov.rs:2584-2591` (also ignores `PcgResult::converged`),
  `poi_covariance_matrix_free` (`:1934-1945`, ignores `converged` too), `global_impacts::solve_adjoint` (`:330`).
- With parameters of very different scale, ‖H u − e_p‖/‖e_p‖ is tiny after a single Jacobi-preconditioned step even
  though u is far from H⁻¹e_p (the residual components of the large-scale parameter are ~1e-12 in raw units).
- Measured, `ext2_eng_n6_scales.sh` (3-bin linear Poisson card, POI r ≈ 10⁻ᵃ anti-correlated, ρ = −0.98, with a
  rateParam R ≈ 10ᵇ; exact σ_r = 0.224711·10⁻ᵃ in closed form) → `outputs/eng_n6_scales.txt`:

  | r scale / R scale | `krylov-fit` σ_r / exact | `krylov-fit` converged | `fit` σ_r / exact | `fit` converged |
  |---|---|---|---|---|
  | 1 / 1, 1e-3 / 1, 1e-3 / 1e3, 1e-6 / 1 | 1.0000 | true | 1.0000 | true |
  | 1e-3 / 1e6, 1e-6 / 1e3, 1e-6 / 1e6, 1e-9 / 1e3 | **0.1971** | **true** | 1.0000 | **false** ("Hessian not positive definite") |

  Direct `hinv_solve` (`ext2_eng_pcg.rs` on `eng_inputs/cov/N3_corrscales.txt`, `N4_corrscales2.txt`):
  `PcgResult converged=true, iters=1, relative_residual=9.8e-13` with u_Rs = 0.039 × (H⁻¹)_RsRs (N3) and
  `converged=true, rel.res 1e-18`, 0.0016 × exact (N4).
- Same binary, same card (`eng_inputs/cov/N6_3_6.txt`, r ≈ 1e-3, R ≈ 1e6; `outputs/eng_cli_exitcodes_N6_3_6.txt`):
  `krylov-fit` prints `r +0.001000 +/- 0.000044`, "converged", exit 0; `global-impacts --krylov` (same TRON fit,
  but `hinv_solve` at tol 1e-11) prints `0.001 ± 0.0002247` (exact 2.2471e-4); `fit` prints ± 0.0002 with
  "Hessian not positive definite", exit 2; `global-impacts` (dense) prints the correct value but exits 0.
- Threshold: a scale ratio ≥ ~1e9 between correlated parameters (e.g. a cross-section POI in pb ~1e-3 next to a
  rateParam that is an event count ~1e6). Ratios ≤ 1e6 are fine.
- Smallest fix: test convergence in the preconditioned norm (`sqrt(r·M⁻¹r) ≤ tol · sqrt(b·M⁻¹b)`), i.e. solve the
  Jacobi-scaled system; and propagate `!converged` as an error / NaN in `fit_krylov`, `poi_covariance_matrix_free`.
- Side effect seen in the same table: `fit` reports `converged=false` on these well-posed problems because the
  positive-definiteness test uses eigenvalues of the *unscaled* Hessian (`src/fit.rs:935-936`); errors themselves are
  right → P2, loud.
- Level: RUN (closed form).

### eng-3 (P1) — EXT-16 fix makes `fit`'s POI error depend on an unrelated parameter; `fit`, `krylov-fit`, `--robust-hesse` disagree
- Where: `src/fit.rs:929-972` (full inverse when the *whole* Hessian is PD, otherwise the free block with held
  parameters removed).
- Card `eng_inputs/cov/B1_boundcorr.txt`: R (rateParam, [0,5]) held at 0 by an empty bin but with positive curvature
  from bin a, correlated with r. Card `B1b_boundcorr_plus_empty.txt` = B1 plus one extra empty bin `e` with its own,
  independent rateParam `RE` (also held at 0, zero curvature). Physics of r is identical.

  | route | B1 σ_r | B1b σ_r |
  |---|---|---|
  | `combine-fit fit` | **0.7558** (full inverse incl. R) | **0.4078** (R, RE removed) |
  | `combine-fit diagnostics` (fit_s) | 0.7558 | 0.4078 |
  | `diagnostics --robust-hesse` | 0.7602 | 0.7592 |
  | `krylov-fit` | 0.4078 | 0.4078 |
  | exact: inverse of full Hessian / of free block | 0.755765 / 0.407826 | same |

  | Combine v10.3.1 MultiDimFit `--saveFitResult` (Hesse, `fit_mdf`) | **0.40541** (R = 2e-8 ± 0.0101) | **0.40541** (R ± 0.0101, RE ± 0.478) |
  | Combine MultiDimFit `--algo singles` (profile) | −0.395/+0.417 | −0.395/+0.417 |

  So adding an unrelated empty-bin normalisation flips the reported σ_r by 1.85×, and `fit` vs `krylov-fit` disagree
  on B1 by the same factor. **Combine reports the free-block-like value on both cards** (0.4054, status 0,
  covQual 3; Minuit's bound transform gives the held R a tiny error, hence 0.4054 vs 0.4078); its profile interval
  is ±0.41. `fit`/`diagnostics` on B1 (0.7558) and `--robust-hesse` on both cards (0.76) are 1.86× larger than
  Combine; `krylov-fit` (both) and `fit` on B1b agree with Combine.
- Repro: `combine-fit fit eng_inputs/cov/B1_boundcorr.txt` vs `... B1b_boundcorr_plus_empty.txt`; `krylov-fit` on both;
  Combine: `live/eng/scripts/b1_cmd.sh` → `live/eng/outputs/b1_transcript.txt`.
- Smallest fix: always invert the free block (held = active bound with gradient pointing out), independent of
  whether the full Hessian happens to be PD; apply the same rule in `robust_hesse`.
- Level: RUN + COMBINE.

### eng-4 (P1) — `global-impacts` on the real card with its default r range prints `r: 0 ± 0`, every impact 0, exit 0
- Where: `src/global_impacts.rs:600-605` and `:619-623` put every `at_bound` parameter into `fixed`, including the
  POI itself; `src/main.rs:4250-4280` prints the table and returns `Ok(0)`; the CLI has no `--rMin/--r-min` option
  (`unknown option --r-min`, exit 2) to move r off its bound.
- Real card (`cms_combine_showcase/card1_cms_susy_1786bin_88lnN/TChiWZ_1786bin_88lnN_autoMCStats.txt`, `--mass 120`,
  default r ∈ [0, 20]; Asimov-like data so r̂ = 0 sits on the bound): `combine-fit fit` → `r +0.0000 ± 0.4398`,
  "converged (r at a bound)", exit 0; `krylov-fit` → JSON `pois.r.error = 0.43975`, `at_bound = ["r"]`;
  `global-impacts` and `global-impacts --krylov` → `Global-Observable Impacts on r: 0 ± 0 (stat 0, nuis 0, BB-MC 0,
  closure 0)`, every one of 1,874 entries `+0.00000`, JSON `poi_error: 0.0`, exit 0, no warning
  (`outputs/eng_realcard_cli_krylov_gimpacts.txt`, `outputs/eng_realcard_rbound.txt`).
- With r ∈ [−5, 20] (library, `ext2_eng_gi_dk.rs`) the same card gives σ_r = 0.43975 = stat 0.40716 ⊕ nuis 0.06011 ⊕
  BB 0.15489 — so the zero output is entirely the bound conditioning. Any signal-search card whose r̂ lands at 0 (the
  common case for a null result with the default `[0, …]` range) gets an all-zero breakdown that looks valid.
- Smallest fix: never condition out the requested POI; if the POI is at a bound either compute the free-block
  breakdown with the POI kept or return an error; add `--rMin/--rMax`; non-zero exit when the POI was dropped.
- Level: RUN + READ.

## 3. Oracle comparisons

| what | Combine / pyhf / closed form | combine-fit b58cd41 | outcome |
|---|---|---|---|
| Card A MultiDimFit singles (r∈[−2,2]) | COMBINE (Round 1 transcript) r = −1.645 −0.355/+2.636 | −1.646 −0.354/+2.637 | agree (was −2.000 at 8c8e2ba) |
| Card A AsymptoticLimits obs / median | 5.4320 / 6.1719 | 5.4271 / 6.1689 | 0.09 % / 0.05 %: inside Combine's own `rRelAcc` = 0.005 (READ Combine source `src/AsymptoticLimits.cc:26`), unchanged since Round 1 |
| Card B singles / obs limit | −0.803 −0.197/+0.452 / 0.5364 | −0.806 −0.194/+0.455 / 0.5358 | agree within tolerance |
| Card C singles / Z / obs / median | +0.651 −0.644/+0.684 / 1.01114 / 1.9298 / 1.5234 | +0.651 −0.644/+0.684 / 1.01169 / 1.9283 / 1.5245 | agree (Z +0.05 %, limits within rRelAcc) |
| K5 / L1 / L3 σ_r (EXT-16) | closed form √n_obs / s: 1.000e-2 / 1.000005e-3 / 1.0488e-3 | 1.00e-2 / 1.00e-3 / 1.05e-3 | agree |
| Scale ladder σ_R | closed form R̂/√n | ratio 0.99995 – 1.000000 for R̂ = 1e-9 … 1e12 | agree |
| eng-3 B1 / B1b σ_r (MultiDimFit Hesse; singles) | COMBINE 0.40541 / 0.40541; −0.395/+0.417 on both | `fit` 0.7558 / 0.4078; `krylov-fit` 0.4078 / 0.4078; `--robust-hesse` 0.760 / 0.759 | `fit` on B1 and robust-hesse disagree (1.86×) |
| **Real 1,786-bin card**, r ∈ [−1, 20], MultiDimFit singles | COMBINE v10.3.1 (`live/eng/scripts/card1_cmd1.sh`, transcript `live/eng/outputs/card1_cmd1_transcript.txt`; t2w `--use-histsum --no-wrappers --no-b-only --optimize-simpdf-constraints=cms`, 456 s; MultiDimFit 2,313 s under x86 emulation + host load): r = +0.00082 −0.4330/+0.4481 (tree: r̂ 0.00082160, lo −0.43143839, hi 0.44896582) | front end `combine-fit combine -M MultiDimFit … --algo singles -P r --rMin -1 --rMax 20` (`outputs/eng_realcard_frontend_singles.txt`, 15.9 s under load): r̂ 0.00000000, lo −0.43141341, hi 0.44892630 (ΔNLL 0.50000006); `fit` (r ∈ [−5,20]) +0.0000300 ± 0.439753; `krylov-fit` −0.0000038 ± 0.439748 | agree: endpoints differ by 2.5e-5 / 3.9e-5 (≤ 1e-4σ); r̂ 0.0008 vs 0.0000 is 0.002σ, within Minuit's tolerance on a flat Asimov-like minimum. Combine's `deltaNLL` rows are 0 (singles does not store them), so q(r=1) was not obtained from Combine (combine-fit q(r=1) = 4.714478 from both minimisers) |
| Real card reference output shipped with the card | `cms_combine_showcase/card1_cms_susy_1786bin_88lnN/` contains only the card and the shapes ROOT file (READ) — no owner reference logs | — | — |

## 4. Details

### 4.1 REV-STAT-01 / REV-NUM-02 re-runs (RUN)
- Gradient harness: `$R2/cf/target/release/examples/eng_p0_stat01 $E/stat01_card/card.txt` (shapes from Round 1
  `stat01_card/mk_shapes.py`) → `outputs/eng_stat01_gradient.txt`. Analytic = FD to ≤ 1.7e-9 at r = 0, 0.2, 0.5, 1.
- Front end, cards A/B/C, Round 1 script `live/scripts/run_stat01_cards.sh $R2/cf/target/release/combine-fit combine`
  → `outputs/eng_stat01_cards_combinefit_b58cd41.txt`.
- Native `fit` / `limits` / `significance` / `krylov-fit` → `outputs/eng_stat01_cards_native_b58cd41.txt`
  (A: fit r̂ −1.6464 ± 2.5363, krylov-fit −1.646445 ± 2.536266, limits obs 5.4271, Z 0; B: −0.8056, 0.53585;
  C: +0.6512, Z 1.0117, obs 1.9283). All agree with the front end.
- Gradient-free minimum: `eng_live_stat01_min <card> lo hi` → `outputs/eng_stat01_gradient_free_min.txt`:
  nll(lib) − nll(value-only) = −8.9e-16 (A), −5.7e-14 (B), −5.3e-15 (C) (Round 1: +9.8e-3, +3.5e-4, +3.9e-2).
- Real-card exposure (Round 1 harness unchanged, `eng_live_card_exposure <1786-bin card> 120 60 777 -5 20` →
  `outputs/eng_realcard_exposure_60toys_b58cd41.txt`): 60/60 toys converged; 5 toys end with pinned bins (4 × 1,
  1 × 2) — same count as Round 1; library NLL − refined NLL ≤ 1.65e-8 (free) and ≤ 3.6e-8 (r = 1 fixed) on every toy,
  r̂ differences 0.000σ (Round 1: two toys stopped 1.3e-3 and 0.8e-3 above the library's own minimum). Timings in
  that file were measured under heavy machine load.
- Card A grid scan (`combine-fit combine -M MultiDimFit card.txt --algo grid --points 81 --rMin -2 --rMax 2`, read with
  uproot → `outputs/eng_cardA_grid.txt`): row 0 r̂ = −1.6464, 81 points, minimum ΔNLL = +2.2e-5 at r = −1.6296 (the
  nearest grid point), **no negative ΔNLL** (Round 1: the scan found points below the "best fit", clamped to 0).
- Remaining nit (P2, not a regression): `Model::warnings` (`src/model.rs:1726-1731`) flags a bin as pinned when
  `T² ≥ V`, the g = 0 form of the pinning condition; the likelihood uses `x_pin > x_int`, i.e. `V < T² − g·T`
  (`src/model.rs:1871-1873`). In toys (g ≠ 0) the warning can name bins that are not pinned and miss bins that are.
  Also, card C's B-only fit logs `L-BFGS-B ... ABNORMAL: LINE SEARCH FAILED` before Newton converges (cosmetic).

### 4.2 Randomized gradient / HVP check (RUN)
- Cards: `python -I ext2_eng_mk_random_cards.py $E/rc 60 2026` (60 cards: 1–2 channels × 1–8 bins, zero-count bins
  with T above and below √V, asymmetric lnN, rateParam, formula rateParam `(0.5+@0*@1)`, `shape` morphs,
  autoMCStats threshold 0 (BB-lite) and 5/50/1000 (per-process Gaussian/Poisson), with/without signal, gmN counting
  cards). Harness: `ext2_eng_gradcheck.rs` → `eng_gradcheck $E/rc/index.txt 30 7` → `outputs/eng_gradcheck.txt`.
- 1,655 finite points (145 skipped: infinite NLL), 1/3 with toy-like `bb_gobs ~ N(0,1)`, 1/3 bisected onto a
  pinning transition (offsets 0, ±1e-7, ±1e-3 in r).
- (D) `krylov::directional_decomposition` vs `Model::nll_and_grad` (two independent implementations): worst
  5.7e-7 relative, at a point exactly on a transition (double root of the BB quadratic, √ε loss); ≤ 2e-9 elsewhere.
- (G) analytic gradient vs Richardson FD: worst away from transitions 1.1e-6 (toy g ≠ 0) and 9.2e-6 (formula);
  at transitions ≤ 1.0e-4 — attributable to the FD stencil straddling the curvature jump and to the √ε noise of
  the double root (the gradient is C¹ across the transition: pinned pull −(x−g)/T = 1 at x_pin = x_int).
  Away from transitions the only "not a sub-gradient" flags were at a rateParam 1e-3 from its pole at 0 with
  |∂NLL/∂R| = 6e7 (relative difference 3e-5, FD noise).
- (H) `hvp` vs FD of the analytic gradient: no mismatch at any point ≥ 1e-3 from a transition. All flagged H
  mismatches are at points ≤ 1e-7 from a transition where central FD straddles the curvature jump. A dedicated
  1-D probe (`ext2_eng_transprobe.rs`, `outputs/eng_transprobe.txt`) shows H_rr from `hvp` equals the one-sided FD
  derivative on each side (e.g. card rc/c6: pinned side 2.9611 vs FD 2.9612, interior side 0.96228 vs 0.96227;
  exactly at r* the code takes the interior branch, matching the forward FD 0.981 within the FD noise).
- `hessian_diag` is documented (`src/krylov.rs:1324-1329`) as "agreeing with diag(H) at the MLE"; it is a
  Gauss–Newton diagonal and differs from the FD diagonal at the MLE by up to 16× on cards with pinned / zero-count
  bins (e.g. rc/c20) and on Poisson data generally; it agrees on Asimov-like cards (rc/c26 5.5e-11, rc/c50 1.3e-10).
  Only used as a preconditioner, so it costs iterations, not correctness → P2 doc inaccuracy.

### 4.3 Global-observable impacts (B.1 2c) (READ + RUN)
- Formula (READ `src/global_impacts.rs:1-30, 348-590`, `src/krylov.rs:651-1282`): u_p = H_free⁻¹ e_p (dense
  covariance from `fit`, or `hinv_solve(tol 1e-11)` for `--krylov`); Gaussian Δ_k = u_k/σ_k; Poisson (gmN /
  per-process MC) Δ_k = u_k √g_k / θ̂_k; active BB-lite bin Δ_b = u·∂x̂_b/∂θ; formula constraints fc_dd/σ;
  `data_stat` = √max(0, uᵀH_data u) (observed data Hessian, includes residual-weighted second-derivative terms);
  `data_stat_fisher` = √(uᵀJ_data u); closure = |data_var + Σ Δ² − u_p|.
- Closure: ≤ 3.4e-9 on all 9 random cards tested, also with pinned bins (because of eng-1's bookkeeping).
- Brute force (`ext2_eng_gimpacts.rs`, ±0.05σ gobs shifts, refit at tol 1e-14) → `outputs/eng_gimpacts_bruteforce.txt`:
  every Gaussian, asymmetric-lnN, gmN, per-process Poisson/Gaussian MC and active BB entry agrees in sign and size
  to ≤ 1 % (worst ratio 0.9903, asym2 on c52: asymmetric lnN curvature). Pinned BB bins: eng-1.
- Data term: `data_stat` is the observed-Hessian quadratic form, not the linear response Σ(∂r̂/∂n_b)² n_b; they agree
  on Asimov-like cards (c26 1.525117 = 1.525117) and differ otherwise (c2 0.719 vs 0.785, c14 0.886 vs 0.872), as
  documented. `data_stat_fisher` matches the brute-force Σ(∂r̂/∂n_b)² μ̂_b on cards without BB (c2 4.6264 vs 4.6240,
  c14 0.82971 vs 0.82970, c50 1.09336 vs 1.09322) but not with BB-lite bins (c6 0.812 vs 0.871, c39 0.657 vs 0.420):
  the Fisher term holds the BB x fixed. Not filed (definition question, documented as "RABBIT expected-Fisher").
- `--krylov` vs dense on rc/c26: identical entries, closure 1.8e-15 vs 1.0e-9.
- Groups (`eng_inputs/eng_groups_c50.toml` on rc/c50 → `outputs/eng_gimpacts_groups_c50.txt`): wildcard groups of
  correlated per-process MC-stat parameters, and a group overlapping another (lumi + prop_binch0_bin3_sig): every
  group equals √Σ member² exactly (bkgstat 0.37885 vs 0.37886 by hand, overlap 0.80106 vs 0.80105, sigstat 0.82152).
  Overlapping groups are not deduplicated across groups (fractions sum > 100 %, as expected for overlapping sets). A
  misspelt literal member (`typo = ["lumii"]`) is silently accepted and printed as a 0-term group with impact 0 →
  P3 (should warn/error). No "remainder" group is printed.
- Masked channels (`ext2_eng_masked.rs` on Round 1 `p0diag_inputs/c/` with hidden SR counts (61,37) and
  (347,263), SR masked via `transfer::apply_channel_masks`) → `outputs/eng_masked_c.txt`: the complete output
  (per-bin BinTotal, `propagate_all_masked_channels` JSON, global-impacts JSON; s+b and b-only; dense and
  matrix-free) is **byte-identical** for both hidden-count files. b-only SR bkg errors 8.0375558714 / 5.5332476521
  = exact 8.038 / 5.533 (Round 1 tool: 6.158/4.678 and 4.236/2.937; Combine toys 8.01/5.38). REV-STAT-02 (c) leak is
  gone in this path. Dense = matrix-free to 4e-7.
- CLI: `global-impacts` has no `--mask`/`--channel-masks` option (`unknown option --mask`, exit 2), so the blind-safe
  propagation is reachable only through the library or a model whose masks come from the input (HS3/snapshot)
  → P3 usability. `--poi nosuch` → error, exit 1. `global-impacts` always returns 0 otherwise, even when the fit
  did not converge (`src/main.rs:4280` `Ok(0)`), see §4.5.

### 4.5 Real card: `fit` vs `fit_krylov` (B.1 2b) (RUN; all wall times measured under heavy machine load, RAYON_NUM_THREADS=2)
- `ext2_eng_realcard.rs`: `eng_realcard <card> 120 1 20 4242 -5 20` → `outputs/eng_realcard_fit_vs_krylov.txt`.
  Observed (Asimov-like pseudo-data): `fit` r̂ = +0.0000300 ± 0.439753, EDM 2.9e-7, NLL −1877571.029792371;
  `fit_krylov` r̂ = −0.0000038 ± 0.439748, EDM 2.8e-8, 4 outer / 387 HVPs, NLL lower by 2.9e-7;
  max |Δθ|/σ over 97 parameters 2.2e-4 (tnp_elNOT_Prompt_ISOID_fs). q(r=1) = 4.714478 from both;
  q(r=0) = −1e-6 from `fit` (its free minimum is 3e-7 above its own r=0 fit; harmless).
  Wall 5.8 s vs 4.1 s (n = 1, under load).
- 20 background-only Poisson toys (17–38 zero-count bins each, 3 with a pinned bin at the `fit` minimum): all 40 fits
  converged; `fit_krylov` NLL lower in all 20 (by 2e-9 … 9e-7); |Δr̂| ≤ 1.8e-4 (≤ 4e-4σ). No case of either
  minimiser converged-but-worse by > 1e-4.
- CLI on the real card (`outputs/eng_realcard_cli_krylov_gimpacts.txt`): `krylov-fit --mass 120 --json` exit 0,
  JSON has converged/message/nll/edm/grad_norm/iters/HVPs/at_bound/pois/parameters. `global-impacts`: eng-4.
- Dense vs matrix-free global impacts, r ∈ [−5, 20] (`ext2_eng_gi_dk.rs` → `outputs/eng_realcard_gimpacts_dense_vs_krylov.txt`):
  1,874 entries each, max relative difference 3.0e-4 (entries > 1e-3σ), top-20 ranking identical 20/20,
  closure 3.8e-12 / 1.8e-14; 3.0 s vs 4.0 s (under load).

### 4.4 Mutation check of the test tier (secondary, RUN)
- Private copy `rsync -a --exclude target $R2/cf-pristine/ $R2/tracks/eng/cf-mut/`; mutation = the pinned-bin pull in
  `Model::nll_and_grad` set back to the old `1.0` (`src/model.rs:1922-1923`, patch `outputs/eng_mutation_patch.diff`).
  The Krylov copy was left unmutated. `cargo test --offline --release --test hardening_core` (in cf-mut only) →
  `outputs/eng_mutation_hardening_core.txt`: **1 of 16 fails**, `rev_stat01_pinned_bb_gradient_hvp_and_cards_abc_match_combine`
  (`tests/hardening_core.rs:83`: "Card A r=-1.5: grad[1] (r) mismatch: analytic=0.21895 vs fd=0.02251"). The tier
  catches the regression.

## 5. Not done

- Combine q(r=1) / significance on the real card: one `singles` run took 2,313 s (+456 s t2w) under emulation; a
  second command (`--algo fixed`) was not run. Only the singles interval is a COMBINE comparison.
- `fit_krylov` vs Combine on toys: not done (toys compared `fit` vs `fit_krylov` only).
- Real-card wall times (fit 5.8 s, krylov 4.1 s, toys 4–10 s, global impacts 3.0/4.0 s, front end 15.9 s) were all
  measured under heavy load (RAYON_NUM_THREADS=2); the coordinator re-times them.
- Random-card coverage (60 cards, `ext2_eng_mk_random_cards.py`): asymmetric lnN, rateParam incl. bounds, formula
  rateParam `(0.5+@0*@1)`, `shape` morphs, BB-lite (threshold 0) and per-process Gaussian/Poisson MC stats, gmN,
  zero-count bins on both sides of the pinning transition, toy-like `bb_gobs`. Not covered: HVP / gradient with a
  parameter exactly *at an active bound* (only interior points were sampled), `bb_range`-clamped BB bins, channel
  masks in the gradcheck, frozen BB (`bb_frozen`), `lnU`/`param` constraints, multi-POI physics models.
- Global impacts: brute force on 9 random cards + the masked card; not on the real card (1,786 data shifts too
  costly). Formula-constraint (`fc`) entries not tested. `data_stat_fisher` with BB bins: definition question only.
- Masked-channel blinding through the CLI: `global-impacts` has no mask option, so only the library path was
  tested; `diagnostics --mask` (Round 1 leak path) was not re-run by this track.
- eng-3: Combine's FitDiagnostics / `--robustHesse` on B1/B1b not run (MultiDimFit `--saveFitResult` + singles only).
- REV-NUM-02 copies: the pinned logic in `krylov.rs` (2 copies), `global_impacts.rs:1175` and `model.rs` were READ
  and agree (bounds handled by clamping first in `global_impacts.rs`); only `model.rs` and `directional_decomposition`
  were exercised numerically.
- `robust_hesse` occasionally dropping r (error 0) seen in a harness on B1b/B3 was not reproduced through the CLI → not filed.

## 6. Headline commands for spot-check

```
export RAYON_NUM_THREADS=3
R2=/private/tmp/claude-501/s/838206675021/scratchpad/r2; E=$R2/tracks/eng
BU=/Users/derekgrove/Code/combine-fit/research/review/07_external_repro
cd $R2/cf; C=cms_combine_showcase/card1_cms_susy_1786bin_88lnN/TChiWZ_1786bin_88lnN_autoMCStats.txt
# eng-4: expect "Global-Observable Impacts on r: 0 ± 0 (stat 0, nuis 0, BB-MC 0, closure 0)", exit 0;
#        fit prints "r  +0.0000 ± 0.4398"
./target/release/combine-fit global-impacts $C --mass 120; echo "exit=$?"; ./target/release/combine-fit fit $C --mass 120 | grep '^r '
# real-card re-timing, quiet machine (5 repeats, no toys): expect OBS fit r +0.00003 ± 0.439753, krylov -0.0000038 ± 0.439748
./target/release/examples/eng_realcard $C 120 5 0 1 -5 20
time ./target/release/combine-fit fit $C --mass 120 >/dev/null; time ./target/release/combine-fit krylov-fit $C --mass 120 >/dev/null
# eng-1: cards already generated in $E/rc (regenerate: $R2/venv/bin/python -I $BU/ext2_eng_mk_random_cards.py $E/rc 60 2026)
#        expect "BB bin prop_binch1_bin4 not active (pinned/clamped) but u.dx_b/dtheta = -1.724411 (reported impact 0)"
#        and row "prop_binch1_bin4  BarlowBeeston  +0.000000  -1.724464"
./target/release/examples/eng_gimpacts $E/rc/c39/card.txt -10 20
# eng-2: expect krylov-fit "r +0.001000 +/- 0.000044" converged, exit 0; global-impacts --krylov "0.001 ± 0.0002247"
./target/release/combine-fit krylov-fit $BU/eng_inputs/cov/N6_3_6.txt | grep '^  r '; ./target/release/combine-fit global-impacts $BU/eng_inputs/cov/N6_3_6.txt --krylov | grep Impacts
# eng-3: expect "r +4.8441 ± 0.7558" then "r +4.8441 ± 0.4078" (Combine: 0.4054 on both); krylov-fit "+4.844064 +/- 0.407826"
./target/release/combine-fit fit $BU/eng_inputs/cov/B1_boundcorr.txt | grep '^r '; ./target/release/combine-fit fit $BU/eng_inputs/cov/B1b_boundcorr_plus_empty.txt | grep '^r '
./target/release/combine-fit krylov-fit $BU/eng_inputs/cov/B1_boundcorr.txt | grep '^  r '
```

## 7. Cleanup

`$R2/bin/cmb2_clean.sh eng` (exit 0):
```
[cmb2_clean] /tmp now:
catvec_test.root
extreview2_orch
hsperfdata_root
[cmb2_clean] live (non-zombie) processes:
    PID STAT     ELAPSED COMMAND
  84973 S          00:00 /usr/bin/coreutils --coreutils-prog-shebang=cut /usr/bin/cut -c1-140
```
(the `cut` is the clean script's own pipeline). Host: `pgrep -fl "eng_|extreview2_eng|cmb2.sh eng|combine-fit"` → no
processes. No background jobs left. Snapshot `$R2/cf`: only `examples/eng_*.rs` added (no src/tests/Cargo changes);
mutation build confined to `$R2/tracks/eng/cf-mut` (own target dir). No git writes.
