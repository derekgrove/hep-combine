# 07 — External Audit, Round 2: the `v1.0.1` fixes and Wave 4

**Audit target:** `main` @ `b58cd41542f4b57d89780058493b48c392527aa0` (`v1.0.1`).
**Previous round:** `06_EXTERNAL_META_REVIEW.md`, audited at `8c8e2ba` (`v0.6.0`).
**Reviewer stance:** independent; I did not write `combine-fit` and took no part in the `v1.0.1` hardening.

## 0. How to read this report

### 0.1 What was audited, and how the tree was kept clean

- A `git archive` of `b58cd41` (tree `a53ab8b2780e43c86164de103d613b6c6dfa59f8`, archive SHA-256
  `28b6357c113e0743f83a7095781e04165b7b11bc2130389a1fd51a73093d3761`) extracted outside the repository. Nothing
  was committed, checked out or stashed. The repository's working tree was on development branches the whole
  time (`v1.1.0-unification` when the audit started, `v1.2.0-polish` at `5e4b5a6` when it ended) and was not
  built; `main` stayed at `b58cd41`. **None of the findings below was checked against the development
  branches** — that was outside the instructions. `07_external_repro/ext2_orch_spotcheck.sh <binary>` re-runs
  one command per headline number against any build (§6).
- The only files written inside the repository are this report and `research/review/07_external_repro/`.
- Harnesses were compiled as `examples/` against the unmodified library of the snapshot. Where a patched
  library was needed (mutation checks of the test tier), a private copy was used and the row says so.

### 0.2 Evidence levels

| Level | Meaning |
|---|---|
| **RUN** | I ran it myself against the `b58cd41` snapshot. |
| **AGENT** | A review sub-agent (Claude Opus 5.5) ran it under my direction. Its findings file, harness and raw output are in the bundle. I read the findings and the cited lines but did not re-execute. |
| **AGENT ✓** | As AGENT, and I re-ran the headline command myself and got the same number (transcript: `07_external_repro/outputs/orch_spotcheck_b58cd41.txt`, or the commands in §6 of the track's findings file). |
| **COMBINE** | Compared with real Combine v10.3.1 in the project's oracle container. |
| **PYHF** | Compared with real `pyhf` 0.7.6. |
| **READ** | Confirmed by reading the cited lines at `b58cd41`. Not executed. |

Priorities: **P0** — a silent wrong physics result on a plausible analysis input; **P1** — a wrong result in a
non-default or rare configuration, a failure of an advertised feature, a denial of service, or a misleading
diagnostic; **P2** — minor.

### 0.3 Tracks

| Track | Key | Scope | Findings file |
|---|---|---|---|
| T1 | `eng` | `REV-STAT-01`, `REV-NUM-02/03/05`, `EXT-16`; Krylov HVP, `fit_krylov`, global impacts; real card vs Combine | `findings/eng.md` |
| T2 | `diag` | `REV-STAT-02`, `EXT-13`, `REV-ARCH-01`; `ChannelCompatibilityCheck`; GoF `KS`/`AD` | `findings/diag.md` |
| T3 | `bnb` | `EXT-01`, `EXT-02`, `EXT-10`; card tools; the secondary re-runs | `findings/bnb.md` |
| T4 | `pdf` | `EXT-03/04/05/14/17`, `EXT-12`; exotic constraint PDFs; `morph.rs` | `findings/pdf.md` |
| T5 | `interop` | `EXT-06`; HS3 / pyhf; simplified likelihoods; Python bindings | `findings/interop.md` |
| T6 | `front` | `EXT-15`; Bayesian / MCMC / HMC; front-end wiring; HTML viewer; CI gate | `findings/front.md` |

Six tracks, each one sub-agent; T1, T3 and T4 were resumed once for a short closing pass. The briefs are in
`07_external_repro/briefs/`. Track-local finding names (`eng-1`, `front-3`, …) appear in the findings files;
this report renumbers them `EXT-21` … `EXT-43`.

### 0.4 Environment

| Item | Value |
|---|---|
| Host | macOS (arm64), Rust 1.91.0, release build with default features, `cargo --offline` |
| Combine oracle | Docker container `cascades-combine`: CMSSW_14_1_0_pre4, ROOT 6.30.07, Combine v10.3.1, x86_64 emulated |
| pyhf | 0.7.6 (Python 3.12, scipy 1.18, numpy 2.5), mpmath 1.4.1 |

The host was heavily loaded for most of the audit (six tracks plus the owner's own builds). Wall times in the
findings files are marked "measured under load"; §4.1 quotes my own re-timing.

## 1. Executive verdict

**The `v1.0.1` fixes are real and live in the library.** All three Round 1 P0 defects are gone when the
original failing harnesses are pointed at the patched library:

- the pinned Barlow–Beeston gradient (`REV-STAT-01`): cards A, B, C now match Combine (A: r̂ = −1.646
  −0.354/+2.637 against Combine's −1.645 −0.355/+2.636; it was −2.000), and the library's minimum equals a
  gradient-free minimum to 6e-14;
- post-fit bands and the masked-channel leak (`REV-STAT-02`, `EXT-13`): closed-form values to five digits
  (8.16497 for 8.1650), and every output is identical for two different hidden signal-region datasets;
- branch-and-bound soundness (`EXT-01`, `EXT-02`): both counterexamples and the 360-model campaign are clean,
  and `Auto` no longer selects branch-and-bound at all.

Of the 40 fix IDs in the brief, **26 are VERIFIED (five of them by reading only), 14 are PARTIAL and none has
regressed** (§2). Six mutations of the fixed code were tried in private copies: the new hardening tests catch
four; disabling the branch-and-bound leaf fallback, or the Asimov closure check, fails no test (`EXT-42`).

**The partial fixes share one cause, the same one Round 1 named: parallel copies.** A fix lands in the library
path and a front-end or sibling path bypasses it. The 1-POI grid scan still clamps negative ΔNLL (`EXT-28`);
seven front-end methods still print a number with exit status 0 on a card whose fit fails (`EXT-29`); the
`EXT-16` covariance fix gives a POI error 1.86 times Combine's on one branch and the right value on another
(`EXT-26`); the Asimov closure check is evaluated only at the nominal shape parameters, so a floating narrow
peak still gives a median limit of 26.29 where Combine gives 2.18 (`EXT-23`).

**Wave 4: the numerical cores are sound, the edges are not.** Wherever a Wave 4 kernel was compared with an
independent reference it held: `fit_krylov` against the dense fit and against real Combine on the 1,786-bin
card (interval end points agree to 4e-5), the Hessian-vector product against finite differences, global
impacts against brute-force refits (≤ 1 %), `BayesianSimple` against exact posteriors (≤ 1e-5), HMC and
Metropolis sampling (unbiased over 20 seeds), the KS/AD statistics (exact, and better than Combine in three
edge cases), `ChannelCompatibilityCheck` (4–5 digits when the ranges agree), `th1fmorph` (6e-14), the SLv2
coefficients (3e-16), the HS3 round trip (4e-16). The HTML viewer has no injection sink and no network
reference; the Python bindings are a narrow, panic-free facade that releases the GIL.

The defects are in what surrounds those kernels — exports, defaults and front-end wiring — and they are not
small: **2 P0, 14 P1 and 7 groups of P2 findings** (§3). The two P0 are both silent and both in interchange
features: the pyhf export drops `rateParam` formulas and mis-writes `gmN` (limits off by +18 % and by a
factor 2, `EXT-21`), and `simplified` builds its likelihood from a fit to the same data it is then compared
with (limits 6.5 % too strong, `EXT-22`). The most visible P1: `global-impacts` on the showcase card prints
`r: 0 ± 0` and 1,874 zero impacts with exit status 0, because the best fit sits on the default bound r ≥ 0
(`EXT-24`).

The hardening release did not touch ten of the twelve Wave 4 entries named in the brief
(`git diff 58f3642 b58cd41`: 20 lines in `src/krylov.rs`, 4 in `bindings/python`, nothing in the other ten),
and the Wave 4 tests are self-referential (the pyhf round trip is tested against the crate's own importer;
Asimov closure is tested at the nominal point; the `EXT-15` test covers five of twelve methods). That is why
these survived.

**Recommendation:** do not tag `v1.1.0` until the two P0 and the nine P1 listed in §5.1 are fixed or the
affected commands refuse loudly. The remaining items can ride to `v1.2.0`.

## 2. Part A — verdict on each `v1.0.1` fix

Verdicts: **VERIFIED** — the Round 1 failure is gone in the library and the adversarial stress found nothing
new; **PARTIAL** — the Round 1 repro is fixed and a remnant is listed (with its `EXT` number in §3);
**REGRESSED** — worse than at `8c8e2ba` (none found). "Old" is `8c8e2ba`, "new" is `b58cd41`.

### 2.1 `REV-STAT-01`, `EXT-15`, `EXT-16`, `REV-NUM-02/03/05` (binned engine)

| ID | Verdict | Level | Old | New, measured | Remains |
|---|---|---|---|---|---|
| `REV-STAT-01` | **VERIFIED** | AGENT ✓, COMBINE, READ | Card A r̂ = −2.000 (−0.000/+3.020); card C r̂ = +0.580, Z = 0.998; a gradient-free minimiser found minima 9.8e-3 / 3.5e-4 / 3.9e-2 below the library's | A: −1.646 −0.354/+2.637 (Combine −1.645 −0.355/+2.636). B: −0.806 −0.194/+0.455 (−0.803 −0.197/+0.452). C: +0.651 −0.644/+0.684, Z = 1.01169 (same interval, Z = 1.01114). Library minimum = gradient-free minimum to ≤ 6e-14 on all three. Gradient vs Richardson differences at 1,655 points on 60 random cards, a third of them bisected onto the pinning transition: worst 1.1e-6 away from transitions. Real 1,786-bin card, 60 toys (`ext_live_card_exposure`, unchanged harness): library NLL − refined NLL ≤ 1.65e-8 (was 1.3e-3), five toys with pinned bins. Card A grid scan: no negative ΔNLL. Mutation (pull set back to 1.0) fails 1 of 16 `hardening_core` tests | `Model::warnings` tests the g = 0 form of the pinning condition (`src/model.rs:1726-1731`), so in toys it can name the wrong bins (P2, `EXT-43`) |
| `REV-NUM-02` | **VERIFIED** | AGENT | ∂NLL/∂r analytic 0.300 vs finite difference 0.240 (r = 0); 0.3089 vs 0.2670; 0.3216 vs 0.3065 | 0.240000000 vs 0.240000000; 0.266958101 vs 0.266958102; 0.306464622 vs 0.306464621 | — |
| `REV-NUM-03` | **VERIFIED** for `fit` | AGENT | error / exact at parameter scale 1e-5: 0.0049; 1e-6: 3.32; 1e-7: 10.05; 1e-9: 100.0; 1e12: NaN | 0.99995 for 1e-9 … 1e-4; 1.000000 for 1 … 1e12; all converged; scales 1e-9 and 1e12 in one fit: exact | `krylov-fit` with correlated parameters whose scales differ by ≥ 1e9 (`EXT-27`); `fit` calls the same well-posed cards "Hessian not positive definite" although its errors are right (P2) |
| `EXT-16` | **PARTIAL** | AGENT ✓, COMBINE | zero-curvature bound parameter: r = 10.000000 ± NaN, "converged"; two more cards not converged, ± NaN | 10.000000 ± 1.00e-2 (exact √n/s = 1.00e-2); 1.000010 ± 1.00e-3 (exact 1.000005e-3); 1.100000 ± 1.05e-3 (exact 1.0488e-3); several bound parameters and r on its own bound: finite and equal to the free-block reference | **`EXT-26`**: a bound-held parameter *with* curvature gives σ_r = 0.7558 where Combine gives 0.4054. An exactly flat free direction is reported converged with a finite, arbitrary error (2.66e4 from `fit`, 4.95e4 from `krylov-fit`, 1.78 from `--robust-hesse`) (P2) |
| `EXT-15` | **PARTIAL** | AGENT ✓, COMBINE | `combine-fit combine` printed r̂ and Z on card C with no warning, exit 0; scans clamped ΔNLL < 0 to 0 | On a failing card, `AsymptoticLimits` (non-blind), `Significance`, `FitDiagnostics`, `MultiDimFit` (every `--algo`), `GoodnessOfFit --algo saturated` and `ChannelCompatibilityCheck` now warn on stderr and exit 1. 5 failing cards × 25 method variants in `findings/front.md` §4.1 | **`EXT-28`** (1-POI grid still clamps), **`EXT-29`** (`HybridNew`, `FeldmanCousins`, GoF `KS`/`AD`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`, `GenerateOnly`: a number, exit 0, no warning) |
| `REV-STAT-04` | **PARTIAL** | AGENT | `-P r --setParameters r=1`: +1.122 −0.560/+2.547, no warning (true minimum 3.021) | +3.021 −0.997/+0.520 with a warning, from three starting points | `Impact("bkgsys")` still reports r̂ = 1.1219 at the local minimum, no warning (P2, `EXT-43`) |
| `REV-NUM-05` | **VERIFIED** | AGENT | `sqrt` card: NLL = +∞ at r = 0; `brentq` returned `Ok(5.457e-13)` on NaN; `poisson_errors(NaN)` hung | NLL at r = 0 finite (−13.0259), fixed-r fit converges; `brentq` → `Err("NaN evaluation f(0.3)")`; `poisson_errors(&[NaN])` returns at once | — |

### 2.2 `REV-STAT-02`, `EXT-13`, `REV-ARCH-01` (post-fit bands, masks)

| ID | Verdict | Level | Old | New, measured | Remains |
|---|---|---|---|---|---|
| `REV-STAT-02` (a) one-bin BB | **VERIFIED** | AGENT ✓, COMBINE | linear `fit_b` band 10.8012, `fit_s` 15.8114 | **8.16497** (exact 8.1650; Combine 8.0804 from 2,000 toys); `fit_s` 10.0000 (exact). Toy band (4,000) 8.158. Frozen BB-lite, five spellings of the freeze: 7.07107 (exact 7.0711; Combine 6.99) | — |
| `REV-STAT-02` (b) two POIs | **VERIFIED** | AGENT ✓ | totals 11.155 / 9.780; sigA 7.127 / 2.851 | 5.4772 / 5.0000 (= √30, √25); sigA 8.4054 / 3.3622 = Round 1 reference | — |
| `EXT-13` | **VERIFIED** | AGENT ✓, COMBINE | masked SR band 6.16 / 4.24 with one hidden dataset, 4.68 / 2.94 with another | 8.0376 / 5.5332 with **both** hidden-count files (exact 8.038 / 5.533; Combine 8.009 / 5.379). Every JSON, CSV, text, log and ROOT object diffed between the two runs: only the SR `data` graph differs, which Combine writes too. Same through `impacts --mask`, front-end GoF saturated and `MultiDimFit`, frozen variants, and the library's `propagate_all_masked_channels` + global impacts (byte-identical). Mutation (masked branch of `s_x` removed) fails `ext13_masked_channel_invariance…` | `pulls`, `gof`, `html-report`, `postfit-shapes`, `global-impacts` have no mask option (P2, `EXT-43`) |
| linear vs toy bands | **VERIFIED** | AGENT | — | 12 random cards (lnN, shape, autoMCStats, one or two POIs, masked channels, frozen BB), 24 fits: linear band = an independent closed-form Fisher band to 3.2e-8; toy bands within 3.3σ, one card at 5.3σ explained by the r·κ^θ non-linearity | — |
| `REV-ARCH-01` | **VERIFIED** | AGENT, READ | analytic Jacobian wrong for ≥ 2 POIs | central differences of the cell yields (`src/diagnostics.rs:22-72`); six two-POI random cards match the closed form | — |

### 2.3 `EXT-01`, `EXT-02`, `EXT-10` (discrete profiling)

| ID | Verdict | Level | Old | New, measured | Remains |
|---|---|---|---|---|---|
| `EXT-01` | **VERIFIED** | AGENT ✓ | counterexample 1: `Auto` → branch-and-bound, winner [1,0,0,0,0,0,0] 23.524245 after 1/128; campaign: 6 of 96 count-family models wrong | `Auto` → Exhaustive, 22.110735 (128/128); explicit branch-and-bound 22.110735 after 2/128; r̂ −0.718 → −0.82701 with every strategy; same 360 seeds: 0 of 96 wrong, 0 models with an unsound prune (was 27), leaf fallback fired 0 times | — |
| `EXT-02` | **PARTIAL** | AGENT ✓ | counterexample 2: [0,0] 11.390020 after 1/4 (Exhaustive [1,0] 6.964881) | [1,0] 6.964881 after 2/4; Round 1 campaign clean; partition identity Σ_c R_c(θ*) = full NLL holds exactly; partition family 137 models (gmN 0/1/2/3/10, shared and orphan constraints, masks): 0 unsound prunes | **`EXT-33`**: a new 600-model family breaks explicit `--strategy bnb` when the multimodal shared parameter is *constrained* (5 of 373; 0 of 227 unconstrained) |
| `EXT-10` | **VERIFIED** | AGENT ✓ | 27-combination model-averaging: free energy −543.2823 from 3 evaluated combinations vs −544.4937 exact, winner weight 0.53 vs 0.16, unlabelled; `Auto` → coordinate descent above 2,048, silent | same numbers, now with `bma_is_exact = false`, `resolved_strategy` and a warning naming "3/27 combinations"; a 4,096-combination model resolves to coordinate descent with `is_heuristic = true` and a warning | — |

### 2.4 `EXT-03`, `EXT-04`, `EXT-05`, `EXT-12`, `EXT-14`, `EXT-17` (parametric Asimov, PDF numerics)

| ID | Verdict | Level | Old | New, measured | Remains |
|---|---|---|---|---|---|
| `EXT-03` / `EXT-04` | **PARTIAL** | AGENT ✓, COMBINE | eight live cards, median blind limit (Combine / `combine-fit`): σ = 0.5 at 493.89: 1.9766 / 1.7694; at B_eff 1e6: 1.9609 / 0.7654; two-Gaussian cards: 1.9766 / 1.6785, 2.2640, 7.5671 | all eight equal the exact continuum value to ≤ 3e-5: 1.9748 (exact 1.974761), 1.9614 (1.961442), 1.9763 ×3 (1.976328), control 1.9743. Round 1 grid (7 shapes × 7 widths × 40 positions × 3 B_eff): closure ≤ 1.4e-13, largest deviation of any limit quantile 0.013 % | **`EXT-23`**: the mesh is adapted and closure-checked at the nominal parameters only; with the peak position floating over ±50 the median is 26.29 (Combine 2.18) |
| `EXT-05` | **VERIFIED** | AGENT | 40 orderings of the same 2,000 events: spread 2.3 % (max 5.5 %) | 42 orderings: one identical median 1.85030126; bias against using all events −3.8e-5 | — |
| `EXT-14` | **PARTIAL** | AGENT ✓ | `GenericPdf` at σ/range 3e-3: "normalised" density 6.2e65 instead of 133, returned `Ok` | every formula whose peak the parser can see is right to ≤ 2e-11: Gaussians at σ/range 1e-2 … 1e-6 at 11 positions, formula scales 1e±300, two peaks, steps and kinks, 2D | **`EXT-38`**: peaks the parser cannot see (an expanded quadratic exponent, a hidden narrow term) still give 0, a negative number or half the normalisation as `Ok` |
| `EXT-17` multi-D | **VERIFIED** | AGENT ✓ | signal-yield error −98 % … +188 % (2D), −100 % … +1,720 % (3D), silent | 2D down to σ/range 1e-3: closure ≤ 1.1e-14 with ≤ 222,784 nodes, median = scipy 2D reference (0.89922763); 3D at σ/range ≤ 0.15: `Err` "requires 262144 quadrature nodes … exceeding node budget 250000", naming the channel | — |
| `EXT-17` overlapping `ProdPdf` | **VERIFIED** | AGENT | a conditional factor sharing its observable with an unconditional one: ∫dm = 0.018 in one layout, 0.003 … 4.0 in another | Round 1's harness, unchanged: ∫dm = 1 to 1.9e-15 at eight values of the conditioning variable in the first layout and to 1e-15 in the second; batch path = per-event path to 5e-14; the non-overlapping case still 1 to 1.1e-15; a width that depends on an observable not declared conditional is still a clear error | — |
| Voigtian gradient | **VERIFIED** | AGENT | `Err` for σ/Γ between 1e-8 and 3e-3 | no error for σ/Γ from 1e-10 to 10; worst gradient error 2.4e-7 | — |
| `EXT-12` | **PARTIAL** | AGENT | ARGUS density near its end point: relative error 8e-8, and 0.1–1.2 % at the edge | at m₀(1 − 1e-9) and m₀(1 − 1e-15) equal to a 50-digit reference to ≤ 3.3e-15 in six cases with power p ≥ 0; integrals to ≤ 1e-13 | negative power, also from Round 1: at p = −0.99 the normalisation integral is 63 % low (was 65 %), at p = −0.9 about 4 % low, no error (P2, `EXT-43`) |

### 2.5 `EXT-06`, `EXT-19`, `REV-ARCH-05` (inputs)

| ID | Verdict | Level | Old | New, measured | Remains |
|---|---|---|---|---|---|
| `EXT-06` | **PARTIAL** | AGENT ✓ | a 4-byte change made `RooUniformBinning` request 17.2 GB; `TTree::fEntries` up to 5.8e17 bytes | the same mutant: `Err(RooUniformBinning::_nbins: count 2147483647 exceeds maximum allowed limit 1000000)`, largest single allocation 4,168 bytes, 263 µs. Fresh fuzz smoke, 629,741 mutants: 0 hangs, 0 panics reaching the caller; on the decompressed payload 0 of 349,507 mutants request ≥ 512 MiB. Mutation (`checked_count` removed) fails `ext06_huge_binning_counts…` | **`EXT-35`**: the four allocation sites in the `hep-root` 0.4.0 dependency are unchanged — a 21 kB file still requests 4.28 GB and aborts the process |
| `EXT-19` | **VERIFIED** | AGENT | a workspace without `ModelConfig`: PDF and dataset chosen silently | a warning on stderr names the PDF and dataset chosen | — |
| `REV-ARCH-05` | **VERIFIED** | AGENT | wildcard card took 11.27 s to fail to match; deep formula overflowed the stack | 0.00 s; "nesting depth exceeded maximum limit (256)" | — |

### 2.6 The rest of the hardening list

| ID | Verdict | Level | Old → new |
|---|---|---|---|
| `REV-STAT-03` | **PARTIAL** | AGENT ✓, COMBINE (Round 1 transcript) | Native `limits --rule Pmu` now uses the corrected rule (−2σ = 0 exactly, monotone band). The front end is unchanged: at CL 0.9 its 16 % quantile is still **0.2277 where Combine gives 0.5662** (band not monotone), while printing "[quirk Q003] … reproduces Combine". Parametric and discrete copies not re-run (READ: they mirror the native rule) |
| `REV-STAT-05` | **VERIFIED** | AGENT | `HybridNew --testStat MLZ -T 100`: `Significance: inf +/- 0` → `2.27633 +/- 0.38833 (p-value = 0 +/- 0.011413)`. With no toy in the tail the printed Z is a lower bound shown as a value. Not compared with Combine; the 200-toy bracket case not re-run |
| `REV-STAT-06` | **VERIFIED** | READ (agent) | toy draws clamped at a bound → rejection sampling (`src/model.rs:2110-2125`); `saturated()` now includes `constr` terms; asymmetric `param` sampled with its own widths |
| `REV-STAT-07` | **VERIFIED** | AGENT (bin_z), READ (rest) | `bin_z(5,0,0)`: (0, NaN, NaN) → (16.69, 8.3e-63, 1.0); 2,000-point scan in b: 0 monotonicity violations, 0 NaN. Feldman–Cousins uses the model's physical domain and returns all islands (READ) |
| `EXT-09`, `REV-ARCH-14` | **PARTIAL** | AGENT | The CI gate exists and is green when replayed: clippy `-D warnings` clean; 512 tests + 1 doc test + 55 hardening + 36 without default features; 0 failed, 0 ignored. Remnants in **`EXT-42`** |
| `REV-PHYS-01` | **VERIFIED** | READ (agent) | a template with negative integral was silently dropped → refused (`src/shapes.rs:508-514`) |
| `REV-PHYS-02` | **VERIFIED** | AGENT | `ggH_0J_hgg` at cHW = 1: 10.000 → 8.1288 (factorised formula 8.129); at cHB = 1: 10.000 → 4.2084 (4.208); `STXStoEFTModel` silently aliased → hard error |
| `REV-PHYS-03` | **VERIFIED** | AGENT | `gmN` with `rate -1` now accepted; `gmN 0` with a non-empty template now refused — both as Combine does |
| `REV-PHYS-05` | **PARTIAL** | AGENT | VH weighting 0.364 → 0.642 (Combine's table: 0.642). The dead `MH` parameter is still reported as `125 -5/+5`, now preceded by a warning that it has no effect |
| `REV-PHYS-06` | **VERIFIED** (item 1) | AGENT | `$CHANNEL` in a shapes file path: "No such file" → substituted, the card fits. Other sub-items not re-run |
| `REV-PHYS-07` | **VERIFIED** | READ (agent) | `constr` arguments are renamed by `combine-cards`; `turnoff=` anchored; `r param` accepts a non-zero lower bound |
| `REV-PHYS-08` | **VERIFIED** | READ (agent) | transfer-factor normalisation is two-pass (`src/transfer.rs:648-720`) |
| `REV-PHYS-09` | **VERIFIED** | READ (agent) | ridge penalty targets r₀ = 1; CLI default for `--allow-negative` equals the library's |
| `REV-UX-01` | **PARTIAL** | AGENT | worker script is executable and `<out>/logs` exists before submission; but a stray `<out>/<out>/logs` is created and the submit file mixes paths relative to two different directories (P2, `EXT-43`) |
| `REV-UX-04` | **VERIFIED** | AGENT | `hybrid-limits --expected` no longer prints or writes an observed limit |
| `REV-UX-10` | **VERIFIED** | AGENT (item 1), READ | a 70-bin card now gets its stack plots, in two parts |
| `REV-UX-14` | **VERIFIED** | AGENT ✓ | `combine-fit --version` → `combine-fit 1.0.1` |

**Mutation checks of the new test tier** (private copies, AGENT): `hardening_core` catches the pinned-pull
mutation and the masked-band mutation; `hardening_inputs` catches the removed count check;
`hardening_discrete` catches a single-start multistart (through a no-warning assertion) but **not** a disabled
leaf fallback (0 of 7 fail); `hardening_parametric` does **not** notice when both Asimov closure checks are
disabled (9 of 9 pass). The patches are in `07_external_repro/mutations/`.

## 3. Part B — new findings (`EXT-21` … `EXT-43`)

| ID | P | One line | Level |
|---|---|---|---|
| `EXT-21` | **P0** | `hs3 --to-pyhf` drops `rateParam` formulas, mis-writes `gmN`, changes asymmetric lnN and MC statistics; nothing is reported | AGENT ✓, PYHF, COMBINE |
| `EXT-22` | **P0** | `simplified` takes its moments from a fit to the data it then reuses: limits 6.5 % too strong | AGENT ✓, READ |
| `EXT-23` | P1 | parametric Asimov mesh is valid only at the nominal shape parameters: floating peak position → median 26.29, Combine 2.18 | AGENT ✓, COMBINE (mine) |
| `EXT-24` | P1 | `global-impacts` prints `r: 0 ± 0` and all-zero impacts when r̂ is on its bound — the showcase card, by default | AGENT ✓, READ |
| `EXT-25` | P1 | global impacts report 0 for pinned zero-count Barlow–Beeston bins and book them as data statistics | AGENT ✓, READ |
| `EXT-26` | P1 | σ_r from `fit` is 1.86 × Combine's when a bound-held parameter has curvature, and changes when an unrelated bin is added | AGENT ✓, COMBINE |
| `EXT-27` | P1 | `hinv_solve` tests an unscaled residual: `krylov-fit` reports σ_r five times too small as converged | AGENT ✓ |
| `EXT-28` | P1 | 1-POI `MultiDimFit --algo grid` clamps negative ΔNLL to 0 and hides a deeper minimum | AGENT ✓, COMBINE |
| `EXT-29` | P1 | seven front-end methods print a result with exit 0 when the fit or the sampler failed | AGENT ✓ |
| `EXT-30` | P1 | `HybridNew` reports the bisection bracket (1e-7) as the limit uncertainty; Combine reports 0.125 | AGENT ✓, COMBINE |
| `EXT-31` | P1 | Bayesian front end: no extension of rMax (19.42 vs Combine 38.15), `-t` and `-i` mean something else, `limitErr` 0 | AGENT ✓, COMBINE (mine) |
| `EXT-32` | P1 | `ChannelCompatibilityCheck`: default r range [−20, 20] instead of the POI's [0, 20]; `--group NAME=MIN,MAX` misparsed | AGENT ✓, COMBINE |
| `EXT-33` | P1 | explicit `--strategy bnb` prunes on an invalid bound when the multimodal shared parameter is constrained | AGENT ✓ |
| `EXT-34` | P1 | `prune-card --drop-zero-bkg` deletes `gmN 0` backgrounds: median limit −25 % | AGENT ✓, COMBINE |
| `EXT-35` | P1 | `hep-root` allocation sites still open: 21 kB file → 4.28 GB request, abort | AGENT ✓, READ |
| `EXT-36` | P1 | SLv2 silently clamps third moments and correlations it cannot represent | AGENT ✓, READ |
| `EXT-37` | P2 | inverted bounds panic (exit 101) from a pyhf file and from `--rMax < 0` | AGENT ✓ |
| `EXT-38` | P2 | `GenericPdf`: narrow features invisible to the formula parser (remnant of `EXT-14`) | AGENT ✓ |
| `EXT-39` | P2 | the narrow-peak binning warning is dropped by the front end and assumes 100 bins | AGENT ✓ |
| `EXT-40` | P2 | `--X-rtd`: `GENTLE_LEE` is a no-op, `longName` renames the wrong file, unknown `FOO=0` accepted | AGENT ✓, COMBINE |
| `EXT-41` | P2 | library-only Wave 4 modules (`morph.rs`, `SplineND`, exotic constraints) differ from the tools they cite | AGENT, COMBINE |
| `EXT-42` | P2 | test tier: vacuous tests, one weakened assertion, uncovered safety nets (remnant of `EXT-09`) | AGENT, READ |
| `EXT-43` | P2 | fifteen smaller items | AGENT |

Paths below are relative to `research/review/07_external_repro/` unless they start with `src/`; `CF` is the
`combine-fit` binary.

### 3.1 P0

#### `EXT-21` (P0) — the pyhf export is not the datacard's likelihood, and says nothing

- **Where:** `src/hs3.rs:3181-3502` (exporter): `rateParam` `:3270-3312`, `gmN` `:3284-3298` and `:3455-3485`,
  asymmetric lnN `:3314-3333`, autoMCStats `:3389-3416`, bounds `:118-124` and `:3473`.
- **What happens** (95 % CL limits, observed / median expected):

  | card feature | Combine | `combine-fit` on the card | real pyhf on the export | |
  |---|---|---|---|---|
  | `rateParam` with a formula (`rB rateParam CR bkg (@0*@0) rA`) | 1.4262 / 0.8906 | 1.4283 / 0.8914 | **1.6788 / 1.2209** | the formula and both parameters are dropped: +18 % / +37 % |
  | `gmN` (+ `lnU`) | 3.2977 / 2.6094 | 3.2947 / 2.6062 | **1.5773 / 3.2734** | event counts written as the initial value and bounds of a pyhf γ (`"inits": [26.0]`); a `gmN` shared by two channels gives `InvalidModel` |
  | autoMCStats, Gaussian regime | 1.4980 / 0.9766 | 1.4971 / 0.9770 | 1.5197 / **0.9132** | exported as `staterror`, a different constraint: median −6.5 % |
  | autoMCStats, ≥ 2 Poisson-regime processes | — | — | `InvalidModel` | one `shapesys` name per channel |
  | asymmetric lnN | 2.9216 / 2.4609 | 2.9189 / 2.4566 | 2.9085 / 2.4052 | `normsys` code4 is not Combine's interpolation: median −2.1 % |
  | every card | | | `InvalidSpecification: None is not of type 'number'` | `bounds: [0, null]`; the numbers above needed the nulls replaced by hand |

  The tool agrees with itself that the model changed: `CF hs3 s5.json --limits` on its own export prints 1.6788.
  The export prints three lines, none a warning. The crate's round-trip test
  (`tests/wave4_hs3_sl_morph.rs:461-463`) re-imports with the crate's own importer, so it cannot see any of this.
- **What is right:** symmetric lnN, shape systematics and plain `rateParam` ranges agree with real pyhf (single
  bin: 2ΔNLL to < 1e-5 at 19 points; shapes: limits to 0.15 %; `rateParam [0,5]`: 1.44836 vs 1.44834). The
  import direction agrees to ≤ 0.1 % except `staterror` (0.9 %). HS3 v0.2 export → import is the identity on 15
  binned models (relative ΔNLL ≤ 4e-16); ROOT 6.30's `RooJSONFactoryWSTool` cannot read the HS3 export
  (`type must be number, but is null`).
- **Repro:** `CF limits interop_inputs/cards/s5_rateformula.txt` → `observed: 1.4283`;
  `CF hs3 interop_inputs/cards/s5_rateformula.txt --to-pyhf s5.json && CF hs3 s5.json --limits` → `1.6788`.
  All cases: `ext2_interop_pyhf_cmp.py`.
- **Smallest fix:** make the exporter return an error naming the card line for anything it cannot represent
  exactly (formula `rateParam`, `gmN`, Poisson-regime autoMCStats); list approximations (asymmetric lnN,
  `staterror`) on stderr and in the file; write finite bounds; add a CI test that loads every exported
  fixture with real pyhf and compares 2ΔNLL at θ = ±1.

#### `EXT-22` (P0) — `simplified` double-counts the data

- **Where:** `src/main.rs:4458-4464` — the command fits the card with r fixed to 0 **on the observed data** and
  passes that fit to `extract_simplified_likelihood` (`src/simplified.rs:396-643`); the simplified likelihood is
  then evaluated on the same observed counts.
- **What happens:** card `sl_gauss.txt` (two bins, two lnN): full model observed 3.6822, median 3.1624;
  `simplified --limits` (SLv2) 3.4428 / 3.0775; `--mode sl1` 3.4376 — **6.5 % stronger** than the full model.
  With pre-fit moments the same code reproduces the full model (3.6951 / 3.1700, r̂ = 0.7089). The command
  prints nothing about where the moments come from. Combine's recipe (READ, `docs/part3/simplifiedlikelihood.md`
  in the container) masks every signal channel in that fit, or uses pre-fit values: "The SL input must NOT
  include any control regions that were not masked in the fit." The size of the effect grows with how
  strongly the data constrain the nuisances; this card is a mild case.
- **Repro:** `CF limits interop_inputs/cards/sl_gauss.txt`;
  `CF simplified interop_inputs/cards/sl_gauss.txt --toys 20000 --seed 7 --limits`.
- **Smallest fix:** take pre-fit moments by default; offer `--mask` for a control-region-only fit and refuse to
  use an unmasked fitted channel as a simplified-likelihood bin; print which was used.

### 3.2 P1 — engine, Krylov, global impacts

#### `EXT-23` (P1) — the parametric Asimov mesh is valid only at the nominal shape parameters

- **Where:** `src/parametric.rs`, `generate_asimov_parametric_at` (`:2909`): the features that steer the
  quadrature mesh are collected at the generation parameters only (`collect_quadrature_features`, `:2761`;
  mesh from `gl8_nodes_from_edges` `:2673` and `adapt_panel_edges_1d` `:2852`), and the closure test
  (|Σ w·p − 1| ≤ 1e-9, `:3189-3199`, error at `:3255-3266`; conditional path `:3542`) is evaluated at that
  point only.
- **What happens:** a Gaussian of width 0.5 on [100, 1000] whose mean is a free parameter. The mesh has 888
  nodes, spaced 0.046 near the nominal peak and up to 2.6 elsewhere. In the fits the peak may sit between or on
  coarse nodes, and the "Asimov" data then prefer signal: 2ΔNLL(r = 2.2) = −451 at one mass.

  | mean allowed to move by | Combine v10.3.1 (median) | `combine-fit` | continuum reference |
  |---|---|---|---|
  | ±10 | 2.0156 | 2.0144 | 2.01436 |
  | ±15 | — | 2.0474 | 2.0345 |
  | ±20 | — | 3.0299 | 2.0547 |
  | ±50 | **2.1797** (my run, 89 s) | **26.2883** | 2.18089 |

  With a Gaussian constraint of width 5 on the mean the median is right (1.97513) and the +1σ and +2σ bands are
  both 87.25. Generation returns `Ok` and passes closure every time; nothing is printed. A floating background
  slope and a resolution nuisance stay exact, and so does B_eff up to 1e8.
- **Scope:** what decides it is the widest node spacing the peak can reach, in units of its width; failure
  starts near 1.5. An H→γγ-like set-up (σ = 1.5 on [100, 180], mass free over the whole range, spacing 0.46)
  is exact: 2.69410253 against a reference of 2.69410246. On the same range σ = 0.3 gives 2.706 for 2.824
  (−4.2 %) and σ = 0.2 gives 11.06 for 2.837. So this is a defect of narrow resonances with a free position,
  not of typical Higgs-like widths — hence P1. It reaches everything computed on an Asimov dataset: expected
  limits, the *observed* asymptotic CLs limit too (it uses the background-only Asimov profile, `:4294-4299`),
  expected significance, `-t -1`, and discrete profiling on Asimov data. Fits and scans of real data are not
  affected. The hardening tests check closure at the nominal point only.
- **Repro:** `CF combine live/pdf/inputs/card_F1.txt -M AsymptoticLimits --run blind -m 125` → `26.2883`.
  Scope cases (harness `ext2_pdf_attack.rs`; my re-run in `outputs/orch_hgg_floatmh_rerun.txt`):
  `LO=100 HI=180 LAM=-0.03 MHLO=100 MHHI=180 pdf_attack mhfree 0.2 125 1e4` → `11.05833524`.
- **Smallest fix:** refine over every position the feature can reach inside the parameter bounds (or ±kσ of a
  constraint), or re-check closure at the fitted point of each fit and return an error when it fails.

#### `EXT-24` (P1) — `global-impacts` returns zeros when the best fit is on the POI bound

- **Where:** `src/global_impacts.rs:600-605` and `:618-623`: every parameter in `fit.at_bound` is conditioned out,
  the POI included; `src/main.rs:4250-4280` prints the table and returns 0. The command has no `--r-min`.
- **What happens:** on the 1,786-bin card (r̂ = 0 on the default bound r ≥ 0): `fit` prints
  `r +0.0000 ± 0.4398`; `global-impacts`, with and without `--krylov`, prints
  `Global-Observable Impacts on r: 0 ± 0 (stat 0, nuis 0, BB-MC 0, closure 0)` and 1,874 entries of `+0.00000`,
  exit 0, empty stderr. Through the library with r ∈ [−5, 20]: σ_r = 0.43975 = 0.40716 (data) ⊕ 0.06011
  (nuisances) ⊕ 0.15489 (MC statistics). Any search whose best fit is r = 0 gets this table.
- **Repro:** `CF global-impacts <1,786-bin card> --mass 120`.
- **Smallest fix:** never condition out the requested POI (or return an error); add `--r-min` / `--r-max`; exit
  non-zero when the POI was dropped or the fit did not converge.

#### `EXT-25` (P1) — pinned zero-count Barlow–Beeston bins are missing from the impact table

- **Where:** `src/krylov.rs:912-918` computes the tangent of a pinned bin and never sets `bb_active`;
  `src/global_impacts.rs:471-475` then reports 0.
- **What happens:** the bin's curvature is accumulated in the data pass, so the closure test still passes and
  only the breakdown is wrong. Random card `c39`: bin `prop_binch1_bin4` reported 0, brute force (shift the
  global observable, refit) −1.7245 — the largest impact on a card with σ_r = 1.99; reported MC-statistics
  total 0.926 against 1.97, `data_stat` 1.644 against a brute-force 0.742. Three more cards in
  `findings/eng.md`. Every other kind of entry (Gaussian, asymmetric lnN, `gmN`, per-process MC, active BB
  bins) agrees with brute force to ≤ 1 %.
- **Repro:** `eng_gimpacts <c39/card.txt> -10 20` (harness `ext2_eng_gimpacts.rs`, cards from
  `ext2_eng_mk_random_cards.py <dir> 60 2026`).
- **Smallest fix:** flag pinned bins and report the tangent that is already computed; keep the signed
  second-order part in the remainder.

#### `EXT-26` (P1) — after the `EXT-16` fix, σ_r depends on which branch the Hessian takes

- **Where:** `src/fit.rs:929-972`: the full Hessian is inverted when it is positive definite, otherwise only the
  free block. The comment calls the first branch "Minuit-compatible"; Combine disagrees.
- **What happens:** card B1 has a `rateParam` held at 0 by an empty bin, with curvature from another bin. B1b is
  B1 plus one unrelated empty bin with its own parameter.

  | | B1 | B1b |
  |---|---|---|
  | `fit`, `diagnostics` | **0.7558** | 0.4078 |
  | `diagnostics --robust-hesse` | 0.7602 | 0.7592 |
  | `krylov-fit` | 0.4078 | 0.4078 |
  | Combine v10.3.1, Hesse (`--saveFitResult`) | **0.40541** | 0.40541 |
  | Combine v10.3.1, `--algo singles` | −0.395 / +0.417 | −0.395 / +0.417 |

- **Repro:** `CF fit eng_inputs/cov/B1_boundcorr.txt`; `CF fit eng_inputs/cov/B1b_boundcorr_plus_empty.txt`.
- **Smallest fix:** always invert the free block when a parameter is held at an active bound; apply the same rule
  in `robust_hesse`.

#### `EXT-27` (P1) — `hinv_solve` declares convergence on a residual that depends on parameter units

- **Where:** `src/krylov.rs:1808` (`target = tol · ‖rhs‖` in raw units; tests at `:1838`, `:1846`, `:1880`);
  `fit_krylov` (`:2584-2591`) and `poi_covariance_matrix_free` (`:1934-1945`) ignore `PcgResult::converged`.
- **What happens:** with two correlated parameters whose scales differ by ≥ 1e9 (r ≈ 1e-3 next to an event-count
  `rateParam` ≈ 1e6, ρ = −0.98) the solver stops after one iteration: `krylov-fit` prints
  `r +0.001000 +/- 0.000044`, "converged", exit 0; the exact error is 2.2471e-4. `global-impacts --krylov`
  (tolerance 1e-11) gets it right. Scale ratios ≤ 1e6 are fine.
- **Repro:** `CF krylov-fit eng_inputs/cov/N6_3_6.txt`.
- **Smallest fix:** test convergence in the preconditioned norm; turn `!converged` into an error.

### 3.3 P1 — front end

#### `EXT-28` (P1) — the 1-POI grid scan still clamps negative ΔNLL (remnant of `EXT-15`)

- **Where:** `src/combine_cli.rs:3645-3741` (the path every 1-POI scan takes; `:3734` `.max(0.0)`) through
  `Profile::q` (`src/stats.rs:157-163`). The `v1.0.1` fix is in `src/multidim.rs:1055-1105`, which this path
  does not use.
- **What happens:** card `F7_twomin.txt`: both tools start in the same local minimum (r̂ = 0.4886, Combine
  0.4909). Combine's tree shows `deltaNLL` = −0.72320 and −0.94619 at r = 3.3333 and 4.2857; `combine-fit`
  writes 0.00000 for both, exit 0, no warning.
- **Repro:** `CF combine -M MultiDimFit --algo grid --points 21 front_inputs/F7_twomin.txt -n Grid`.
- **Smallest fix:** write the unclamped difference and emit the warning of `multidim.rs:1099`, or route the
  1-POI scan through `multidim.rs`. The same clamp feeds the scan in `html-report`.

#### `EXT-29` (P1) — seven methods report a result with exit 0 when the fit or sampler failed (remnant of `EXT-15`)

- **Where:** no `check_fit_quality` in `HybridNew` / `FeldmanCousins` (`src/combine_cli.rs:4759-5072`), GoF
  `KS`/`AD`, the three Bayesian methods (`:5162-5345`), `GenerateOnly`, nor in the parametric
  `wave3_significance` / `wave3_asymptotic_limits` (`:6979-7138`, READ only). `split_rhat_and_ess`
  (`src/bayesian.rs:2671-2674`) returns R̂ = 1 and the full sample count for a constant chain.
- **What happens:** card `F2_cliff.txt` (native `fit`: "Hessian not positive definite", exit 2): `HybridNew` →
  `Limit: r < 13.939 +/- 3.0341e-08`; `--singlePoint 1` → CLs = 0.42; `FeldmanCousins` → `0 < r < 4.84694`;
  `KS`/`AD` → 0; Bayesian limits 12.6 / 12.0 / 12.9 — all exit 0 with no warning. `MarkovChainMC` on a range
  where the posterior is zero: `Limit: r < -5.5`, `split-Rhat = 1, ESS = 4000, accept = 0.000`, exit 0. On a
  bimodal card: R̂ = 1.0746, ESS 56 of 8,000, 521 divergences, exit 0. Failed toy fits are not counted.
- **Repro:** `CF combine -M HybridNew -T 50 --rRelAcc 0.2 front_inputs/F2_cliff.txt`; matrix script
  `ext2_front_ext15_matrix.sh`.
- **Smallest fix:** call `check_profile_best_fit` in those methods and print the number of failed toy fits;
  return R̂ = NaN, ESS = 0 for zero-variance chains; warn and exit non-zero when acceptance is 0, R̂ > 1.01 or
  ESS < 100 per chain.

#### `EXT-30` (P1) — `HybridNew` reports the bisection bracket as the uncertainty of the limit

- **Where:** `src/toys/hybrid_new.rs:790` and `:806` cap the error at half the bracket; `:409-419` keeps halving
  while the CLs error exceeds its target, which 50 toys never meet.
- **What happens:** card `F5_count.txt`, `-T 50 --rRelAcc 0.2`: seeds 1–6 give 2.728, 2.799, 2.773, 2.691,
  2.782, 2.687 (standard deviation 0.047) with reported errors 1.8e-07 … 6.8e-10, written to `limitErr`.
  Combine: `2.78811 +/- 0.125`.
- **Repro:** `CF combine -M HybridNew -T 50 --rRelAcc 0.2 -s 1 front_inputs/F5_count.txt`.
- **Smallest fix:** error = σ_CLs / |dCLs/dr| from a local fit, never capped by the bracket.

#### `EXT-31` (P1) — the Bayesian front end differs from Combine without saying so

- **(a) Range.** `effective_poi_bounds` (`src/combine_cli.rs:5162-5168`) integrates on [0, 20] and stops.
  Combine doubles rMax while the limit is above half of it. n = 100, b = 80: `combine-fit` **19.4223**, Combine
  **38.1509** (my run: "r max < 20", "r max < 40", then the limit). 19.4223 is the exact answer on [0, 20];
  38.1508 on [0, 80].
- **(b) `-t` and `-i`.** `BayesianToyMC -t N` is read as N nuisance draws (`:5226-5230`) and gives one observed
  row; in Combine it is N toy datasets and N rows. Combine's own knob for the draws, `-i`, is accepted and
  ignored: `-i 500` and `-i 50000` print the identical `12.1707 +/- 0.023165`.
- **(c) Uncertainty.** `MarkovChainMC` writes `limitErr = 0` (`:5324-5325`) while its seed-to-seed scatter is
  1.5–3 % (0.19 for HMC, 0.32 for Metropolis on a limit of 12.18); Combine writes 0.0588. `--tries` becomes the
  number of chains and `--proposal ortho` becomes Metropolis, silently.
- **What is right:** `BayesianSimple` equals the exact posterior limit to ≤ 1e-5 on every card, prior and
  interval tested (one exception: log-uniform prior with a nuisance, +0.21 %) and equals Combine's first pass on
  the same range digit for digit (12.1832, 12.0571). HMC and Metropolis are unbiased over 20 seeds (z = −0.75,
  −0.56); adaptation stops at the end of burn-in; R̂ and ESS match an independent numpy implementation.
- **Repro:** `CF combine -M BayesianSimple front_inputs/c100_80.txt`.
- **Smallest fix:** reproduce the doubling and say so, or warn when the limit exceeds half of rMax; refuse
  `-t N` for `BayesianToyMC` or implement it; map `-i`; write a Monte Carlo standard error.

#### `EXT-32` (P1) — `ChannelCompatibilityCheck` differs from Combine on the default command

- **(a) Range.** `src/combine_cli.rs:5353-5363` uses r ∈ [−20, 20] unless `--rMin` is given; Combine gives every
  channel the POI's own range, [0, 20]. Card `ccc1f.txt` (one channel with a deficit): `combine-fit` χ² =
  **9.8652**, channel B at −0.5000; Combine **9.11151**, channel B at 0.0000. With `--rMin 0` both give 9.1115.
- **(b) Groups.** `--group ee=0,5` is Combine's syntax for group `ee` with range [0, 5]. `parse_ccc_group_spec`
  (`:5145-5160`) reads "0,5" as a channel pattern, matches nothing, and reports three ungrouped channels:
  χ² = 0.1038 against Combine's 0.0644448. No warning.
- **(c)** P2: an ndof and a p-value are printed that Combine does not define; channels on a bound or with no
  information count as degrees of freedom (`src/ccc.rs:693-703`): p = 0.56 where dropping the empty channel
  gives 0.28. `-g`, `--saveFitResult` and `--runMinos` are refused, loudly.
- **What is right:** χ² and the per-channel fits agree with Combine to 4–5 digits on nine runs when the ranges
  agree. With a masked channel `combine-fit` gives 1.152 where Combine gives −456 (its second fit ignores the
  mask).
- **Repro:** `CF combine -M ChannelCompatibilityCheck live/diag/inputs/ccc/ccc1f.txt`.
- **Smallest fix:** use the model's bound; accept `NAME=MIN,MAX`; error when a pattern matches no channel.

### 3.4 P1 — discrete profiling, card tools, inputs, simplified likelihoods

#### `EXT-33` (P1) — explicit branch-and-bound still prunes on an invalid bound (remnant of `EXT-02`)

- **Where:** `src/discrete.rs:1757` excludes *constrained* shared parameters from the 1D screening of
  `fit_relaxation_multistart`, leaving three random starts (`:1843-1883`).
- **What happens:** an 8-combination model with a Gaussian-constrained floating mass: Exhaustive [0,0,1]
  98.462501; `--strategy bnb` returns [1,1,0] **118.723461** after 4 of 8, no warning, no fallback. Without the
  constraint there is no invalid prune. Targeted family: 5 of 373 constrained models, 0 of 227 unconstrained.
  Two caveats: the family is deliberately pathological (16–23 basins per combination, and Exhaustive is not at
  the global minimum either), and the default path cannot reach it (`Auto` never selects branch-and-bound,
  `:924-935`). Separately (P2): leaves are warm-started from the incumbent and keep a worse local minimum on
  well-posed models, 1 of 360 (+0.338) and 2 of 137 (+1.239) (`:2202-2203`).
- **Repro:** `bnb_main two mh_float=1 mh_init=115.23 siga=0.3 sigb=8 a_bumps=122.44:189,134.81:46,116.70:87
  b_bumps=141.81:743,121.07:731 sa=168 sb=993 fa=0.13 fb=0.75 mh_con=10 mh_con_mean=129.74 n_a=2`.
- **Smallest fix:** screen constrained shared parameters over ±5σ within their bounds; also run a cold start at
  each leaf; describe the strategy as exact *given* globally solved sub-fits, not as provably global.

#### `EXT-34` (P1) — `prune-card --drop-zero-bkg` deletes `gmN 0` backgrounds

- **Where:** `src/cards/tools.rs:224-233`: a cell is dropped when its card rate is ≤ the threshold; a `gmN 0`
  cell has rate 0 by construction and a floating yield. The empty `gmN` row then goes too (`:405-415`).
- **What happens:** median limit 4.5445 → **3.404** (−25 %), observed 6.2042 → 6.0121. Combine on the same two
  cards: 4.5469 → 3.4062. The tool does list the dropped process and row.
- **What is right:** default pruning on the 1,786-bin card removes 437,063 lnN entries and 23 systematics and
  moves the blind median from 0.89844 to 0.89872; rebinning conserves totals and Σw² to 1e-12 on 20,000 random
  histograms. P2: `--out` in another directory leaves relative `shapes` paths pointing nowhere
  (`src/main.rs:4951-4954`), and the pruned real card is 148 MB against 13 MB.
- **Repro:** `CF prune-card bnb_inputs/prune_gmn0.txt --drop-zero-bkg --out p.txt; CF limits p.txt`.
- **Smallest fix:** never drop a cell that carries a `gmN`, `rateParam` or shape effect.

#### `EXT-35` (P1) — `hep-root` still allocates what a file tells it to (remnant of `EXT-06`)

- **Where:** dependency `hep-root` 0.4.0, unchanged; in its own `src/`: `file.rs:211`
  (`vec![0u8; directory.nbytes_keys as usize]`), `file.rs:264`, `streamer_info.rs:396`, `source.rs:25`.
- **What happens:** mutants of a 21 kB workspace request 3.19, 4.28, 2.15 and 2.15 GB inside `RootFile::open`;
  136 of 629,741 mutants request ≥ 512 MiB. My replay of one: `memory allocation of 4278202393 bytes failed`,
  process aborted. Two slice-index panics (`tree.rs:314`, `bulk.rs:99` of the same crate) are caught by the
  caller.
- **Repro:** fuzz harness `ext2_interop_fuzz_main.rs`, replay `L1 hgg_multipdf_ws.root`, mutant 483.
- **Smallest fix:** bound each count by the bytes remaining in the file before allocating (upstream patch or a
  vendored copy); until then say in the README that ROOT inputs must be trusted.

#### `EXT-36` (P1) — SLv2 clamps moments it cannot represent

- **Where:** `src/simplified.rs:1569-1570` (skewness ratio clamped to ±(1 − 1e-12)) and `:1594` (correlation
  clamped to ±1).
- **What happens:** a third moment at twice the representable bound (45.2548) is accepted; the coefficients
  reproduce 22.6274. The correlation clamp can flip the sign of a covariance element, and SLv2 accepts a
  covariance that is not positive semi-definite and that SLv1 refuses. Inside the domain the coefficients equal
  an mpmath implementation to ≤ 2.6e-16 on 38 inputs.
- **Repro:** `ext2_interop_sl.rs` with `ext2_interop_sl_ref.py`.
- **Smallest fix:** return an error, or record a warning in the output file and on stderr, when 8·m₂³ < m₃² or
  |ρ| > 1.

### 3.5 P2

| ID | What, where, numbers | Smallest fix |
|---|---|---|
| `EXT-37` | Inverted bounds reach `f64::clamp` in `fit_with` (`src/fit.rs:729-734`) and panic, exit 101: from a pyhf file with `"bounds": [[5, 1]]` (`src/hs3.rs:2498-3178` does not validate; `CF hs3 interop_inputs/json_adv/bounds_inverted.json --fit`) and from `--rMin -10 --rMax -1` in `AsymptoticLimits` and `HybridNew` (`src/combine_cli.rs:2346-2351` puts the lower bound at 0, above the upper). Also in the importer: a workspace without a POI is accepted, `lumi` without a configuration gets σ = 0.017 (`src/hs3.rs:2894-2905`), invalid JSON falls through to the datacard parser | check lo ≤ hi where a model is built and where a range option is applied; return `Err` |
| `EXT-38` | `GenericPdf` (`src/pdfs/combinators.rs:89-251`, `:298-320`): features are found by walking the formula; the numeric scan runs only when the walk finds nothing and keeps one peak. An expanded exponent `exp(a·x²+b·x+c)` with σ/range 1e-5 gives `Ok(0.0)` at 2 of 11 positions; a visible wide term plus a hidden narrow one gives half the normalisation. One such PDF passes Asimov closure with a median of 4.9602 instead of 0.19994 (σ/range 1.1e-5) | always run the scan and keep every local maximum; a normalisation ≤ 0 is an error |
| `EXT-39` | `asimov_binning_warnings` (`src/parametric.rs:600-656`) starts its message with lower-case `warning:`; the front end's filter (`src/combine_cli.rs:2027-2069`) passes only `WARNING:`. `set_observable_nbins` (`src/parametric.rs:577`) has no caller, so the text always assumes 100 bins: it fires on a workspace declared with 3,600 bins and the front end prints nothing on the 100-bin card where Combine really is wrong (0.0192) | call `set_observable_nbins` from the workspace compiler; match the prefix case-insensitively |
| `EXT-40` | `--X-rtd GENTLE_LEE=1` is accepted; `gentle_lee_penalty` (`src/exotic_pdfs.rs:1132`) has no caller. `longName` renames the main output (`higgsCombineR.MultiDimFit.mH120.algo_singles.root`) where Combine renames only the companion file. Unknown `FOO=0` is accepted (`src/combine_cli.rs:734`); `FITTER_*` flags that change Combine's intervals are accepted silently | wire or refuse each flag |
| `EXT-41` | Not called from `src/` or the bindings. `morph.rs:552-569` SineLinear uses weight ½(1 − cos πt); RooMomentMorph gives up to 72 % different bins. Outside the grid `horizontal_morph_1d` clamps where `th1fmorph` extrapolates (inside: equal to 5.9e-14). `SplineND` returns 3.9e6 on O(1) data for two nodes 1e-8 apart (elsewhere equal to scipy to 1e-11). Exotic constraints: `dFD` is one-sided where Combine's is a two-sided window; truncated Gaussian far from its mean gives NLL = +∞ inside the support. Datacards using these types are refused loudly | fix or document before wiring any of them in |
| `EXT-42` | Seven tests in `tests/stats.rs` return early when `references/` is absent, and `Cargo.toml:14` excludes it from the package. `diagnostics_equal_python` now asserts only `is_finite && >= 0` for the MC-statistics post-fit error. No fuzz smoke. No test fails when the branch-and-bound leaf fallback is disabled, nor when both Asimov closure checks are disabled; none floats a shape parameter in an Asimov closure; the `EXT-15` test covers 5 of 12 methods; the pyhf round trip never meets pyhf | see §5.3 |
| `EXT-43` | (1) KS/AD `limit` tree lacks Combine's per-channel branches (`src/combine_cli.rs:4146-4215`). (2) `postfit-shapes --freeze` rejects the selectors its help text lists (`src/postfit_shapes.rs:504-513`). (3) `nuisances_prefit_res` lists the second POI as a nuisance (`src/diagnostics.rs:478-482`). (4) `html-report` blinding is cosmetic: observed counts are in the embedded JSON; report mode sets `blind: false` (`src/main.rs:4911`). (5) `batch-script` path mix (`REV-UX-01`). (6) Python: `fit(fixed={'r': nan})` returns `converged=False` instead of raising; every error is `RuntimeError`; calls cannot be interrupted. (7) `fit` on an infeasible starting point prints `r +1.0000 ± NaN` and exits 0. (8) `Model::warnings` pinned-bin condition (`src/model.rs:1726-1731`). (9) `hessian_diag` is documented as diag(H) at the best fit and differs from it by up to 16× (`src/krylov.rs:1324-1329`; preconditioner only). (10) `global-impacts`: a misspelt group member becomes an empty group; no `--mask`; exit 0 on a non-converged fit. (11) `Impact` reports a stale local minimum (`REV-STAT-04`). (12) dead `MH` parameter still printed as `125 -5/+5`. (13) `BayesianToyMC` with a log-uniform prior is biased by its grid (1.0010 vs exact 1.0499) and reports zero error. (14) the front-end banner names Combine v11.1.0; every comparison here is with v10.3.1. (15) ARGUS with a negative power: normalisation 63 % low at p = −0.99, no error (`EXT-12`) | — |

## 4. Real-card and oracle comparisons

### 4.1 The 1,786-bin card (`TChiWZ_1786bin_88lnN_autoMCStats.txt`, `--mass 120`, 97 parameters)

| Quantity | Reference | `combine-fit` `b58cd41` | Outcome | Level |
|---|---|---|---|---|
| best fit and 68 % interval, r ∈ [−1, 20] | Combine v10.3.1 `MultiDimFit --algo singles`: r̂ = 0.00082, [−0.43144, +0.44897] (text2workspace 456 s + fit 2,313 s under emulation) | front end, same command: r̂ = 0.00000, [−0.43141, +0.44893] | end points agree to 4e-5 | AGENT, COMBINE |
| `fit` vs `krylov-fit`, observed data | — | `fit`: +0.0000300 ± 0.439753; `krylov-fit`: −0.0000038 ± 0.439748 (4 outer iterations, 387 Hessian-vector products), NLL lower by 2.9e-7; largest parameter difference 2.2e-4 σ; q(r = 1) = 4.714478 from both | same minimum | AGENT |
| the same on 20 background-only toys | — | both converge 20/20; \|Δr̂\| ≤ 4e-4 σ; `krylov-fit` NLL lower by 2e-9 … 9e-7 in all 20 | same minima | AGENT |
| wall time, `fit` vs `krylov-fit` | — | whole command, best of five: 2.46 s vs 2.56 s (medians 4.35 s and 4.92 s — the owner's own jobs kept the host busy); solver alone 1.7 s vs 1.8 s (`outputs/orch_realcard_timing.txt`) | no measurable difference: this card has 97 explicit parameters (the 1,786 Barlow–Beeston ones are profiled analytically), too few for a matrix-free method to pay off | RUN |
| Hessian-vector product | finite differences of the analytic gradient | no mismatch ≥ 1e-3 away from a pinning transition on 60 random cards (pinned bins, formula `rateParam`, shape morphs, per-process MC statistics); one-sided derivative matched on each side of a transition | agree | AGENT |
| global impacts, r ∈ [−5, 20] (library) | closure in quadrature | σ_r = 0.43975 = 0.40716 ⊕ 0.06011 ⊕ 0.15489; closure 3.8e-12 (dense), 1.8e-14 (Krylov); dense vs Krylov: 1,874 entries, largest relative difference 3.0e-4, top 20 identical | agree | AGENT |
| global impacts, CLI default | `fit`: ± 0.4398 | `r: 0 ± 0`, all entries 0, exit 0 | **`EXT-24`** | AGENT ✓ |
| global impacts vs brute-force refits (9 random cards) | shift each global observable, refit | ≤ 1 % for every kind of entry except pinned bins | agree; **`EXT-25`** | AGENT ✓ |
| masked channel through `propagate_all_masked_channels` | exact 8.038 / 5.533 | 8.0376 / 5.5332; complete output byte-identical for two hidden datasets | agree, blind-safe | AGENT |
| `prune-card`, default threshold | — | blind median 0.89844 → 0.89872 (+0.03 %) | harmless here | AGENT |

Not obtained: Combine's q(r = 1) on this card (one more 40-minute job), and `fit_krylov` against Combine on toys.

### 4.2 Live Combine v10.3.1

| What | Combine | `combine-fit` | Outcome |
|---|---|---|---|
| Cards A / B / C, `MultiDimFit --algo singles` | −1.645 −0.355/+2.636; −0.803 −0.197/+0.452; +0.651 −0.644/+0.684 | −1.646 −0.354/+2.637; −0.806 −0.194/+0.455; +0.651 −0.644/+0.684 | agree |
| Cards A / B / C, observed limit; card C significance | 5.4320; 0.5364; 1.9298; Z = 1.01114 | 5.4271; 0.5358; 1.9283; Z = 1.01169 | agree within Combine's `rRelAcc` |
| `FitDiagnostics` band, one-bin BB card | 8.0804 (2,000 toys); exact 8.1650 | 8.16497 | agree |
| the same with BB frozen | 6.9866; exact 7.0711 | 7.07107 | agree |
| masked SR band | 8.009 / 5.379; exact 8.038 / 5.533 | 8.0376 / 5.5332 | agree |
| σ_r with a bound-held parameter (B1) | 0.40541 | `fit` 0.7558; `krylov-fit` 0.4078 | **`EXT-26`** |
| floating-mass card, ±50 / ±10 (blind median) | 2.1797 / 2.0156 | 26.2883 / 2.0144 | **`EXT-23`** / agree |
| eight narrow-peak cards (Combine values stored in Round 1): control, two single-Gaussian, three two-Gaussian; B_eff 1e6; 100 default bins | 1.9766 ×6; 1.9609; 0.0192 (Combine wrong: bins wider than the peak) | 1.9743, 1.9748 ×2, 1.9763 ×3; 1.9614; 1.9748 | equal to the exact continuum values; Combine is +0.09 % from its bin-centre construction |
| `MultiDimFit --algo grid`, two-minimum card | ΔNLL −0.72320 / −0.94619 | 0.00000 / 0.00000 | **`EXT-28`** |
| `HybridNew -T 50` | 2.78811 ± 0.125 | 2.69–2.80 over six seeds, ± 1e-7 | value agrees; **`EXT-30`** |
| `ChannelCompatibilityCheck`, three channels, default | χ² 9.11151, channel B at 0.0000 | 9.8652, −0.5000 | **`EXT-32`** |
| the same with `--rMin -20 --rMax 20` | 9.86524; per-channel values and profile errors | 9.8652; identical to four digits | agree |
| CCC, two shape channels with autoMCStats | 1.15198 | 1.1520 | agree |
| CCC, `-g ee -g mm` | 0.0644446 | 0.0644 | agree |
| CCC with a masked channel | **−456.177** (the second fit ignores the mask) | 1.1520 | `combine-fit` is right |
| GoF `KS` / `AD`, nuisances frozen, three channels | 0.146200 / 12.2711 | 0.14631 / 12.2967 = an independent transcription of Combine's formula, digit for digit | Combine is 0.06–0.3 % off its own formula |
| GoF `KS` / `AD`, fitted | 0.0573864 / 4.75496; 0.109179 / 5.8772; 0.23363 / 5.00877 | 0.0574361 / 4.76581; 0.109289 / 5.89516; 0.233627 / 5.0196 | agree to ≤ 0.3 % |
| GoF with a one-bin channel | 1.50797 / 69.1891 | 0.057397 / 4.76201 | Combine is wrong (exact contribution 0) |
| GoF with a masked channel | includes the masked channel's data | excludes it | `combine-fit` is blind-safe |
| GoF `AD` toys, mis-modelled card | 0 of 168 toys above the observed value (Combine segfaulted in 25–40 % of the batches) | p = 0.003 (3 of 1,000) | compatible |
| `BayesianSimple`, n = 0, 3, 10 with b = 3, 3, 5 | 2.99569; 5.39545; 11.9918 (range extended to 40) | 2.99573; 5.39544; 11.9677 (exact on [0, 20]) | agree at equal range; **`EXT-31`** |
| `BayesianSimple` with lnN / with `gmN` | first pass on [0, 20]: 12.1832 / 12.0571; final 12.2134 / 12.0861 | 12.1832 / 12.0571 | agree at equal range |
| `BayesianSimple`, n = 100, b = 80 | 38.1509 | 19.4223 | **`EXT-31`** |
| `BayesianToyMC` with lnN | 12.2119 ± 0.0029 (range 40; exact 12.2134) | 12.1865, sd 0.015 over five seeds (exact on [0, 20]: 12.1832) | agree at equal range |
| `MarkovChainMC` with lnN | 12.0495 ± 0.0588 | HMC 12.152 (sd 0.19), Metropolis 12.143 (sd 0.32) over 20 seeds | unbiased; `limitErr` 0 (**`EXT-31`**) |
| `gmN 0` card, expected band and observed | 2.2024 / 3.0449 / 4.5469 / 7.0299 / 10.5874; 6.2114 | 2.1995 / 3.0486 / 4.5445 / 7.0315 / 10.581; 6.2042 | agree to 0.2 % |
| `th1fmorph`, inside the grid | Combine's C++ | equal to 5.9e-14 | agree |
| `RooMomentMorph` Linear / NonLinear / SineLinear | RooFit | ≤ 1.5e-3 / ≤ 1.5e-3 / 72 % | **`EXT-41`** |

### 4.3 pyhf 0.7.6

| Case (observed / median expected limit) | pyhf | `combine-fit` | Outcome |
|---|---|---|---|
| single bin, symmetric lnN | 2.6253 / 1.9374 | 2.6253 / 1.9373 | agree; 2ΔNLL at 19 points to < 1e-5 |
| two channels, seven bins, shape systematics | 1.4241 / 0.8708 | 1.4242 / 0.8719 | agree to 0.15 % |
| `rateParam` with a range | 1.44834 / 0.92998 | 1.44836 / 0.93017 | agree |
| `rateParam` with a formula, exported | 1.6788 / 1.2209 | 1.4283 / 0.8914 on the card | **`EXT-21`** |
| `gmN`, exported | 1.5773 / 3.2734 | 3.2947 / 2.6062 | **`EXT-21`** |
| autoMCStats, exported | 1.5197 / 0.9132 | 1.4971 / 0.9770 | **`EXT-21`** |
| asymmetric lnN, exported | 2.9085 / 2.4052 | 2.9189 / 2.4566 | **`EXT-21`** |
| pyhf file with `normsys`, `histosys`, `lumi`, `shapefactor`, shared `normfactor`, imported | 2.6621 / 2.6223; μ̂ = 0.43542 | 2.6629 / 2.6251; 0.43636 | agree to 0.1 % |
| the same with `shapesys` | 2.7334 | 2.7339 | agree |
| the same with `staterror` | 2.7516 | 2.7768 | 0.9 %: imported as Barlow–Beeston-lite |
| HS3 v0.2 export → import, 15 binned models | identity | relative ΔNLL ≤ 4e-16 | agree |

Closed forms and independent implementations: exact Bayesian posteriors (mpmath and scipy, agreeing to 1e-13),
SLv2 coefficients (mpmath), continuum Asimov limits (mpmath, scipy), Fisher bands, spline and RBF interpolants
(scipy: ≤ 2.5e-15 and ≤ 1e-11), R̂ and ESS (numpy) — all in the bundle as `ext2_*_ref*.py`.

## 5. Updated action plan

### 5.1 Before tagging `v1.1.0`

These either print a wrong number without saying so on an input a physicist would plausibly use, or break the
headline Wave 4 feature on the showcase card. For each, a loud refusal is an acceptable interim fix.

1. **`EXT-21`** — pyhf export: refuse what cannot be represented; finite bounds; a CI test against real pyhf.
2. **`EXT-22`** — `simplified`: pre-fit moments by default, or mask the signal regions; print the provenance.
3. **`EXT-23`** — Asimov mesh: cover the reachable range of every shape parameter, or verify closure at each
   fitted point and fail.
4. **`EXT-24`**, **`EXT-25`** — global impacts: keep the POI; report pinned bins; `--r-min`; honest exit status.
5. **`EXT-26`** — invert the free block whenever a parameter is held at a bound.
6. **`EXT-28`**, **`EXT-29`** — finish `EXT-15`: one fit-quality check shared by every front-end method, and the
   unclamped scan.
7. **`EXT-31` (a)**, **`EXT-32`** — the front end's contract with Combine: the Bayesian range and the
   `ChannelCompatibilityCheck` range and group syntax.
8. **`EXT-34`** — `prune-card --drop-zero-bkg` must not drop `gmN` cells.

### 5.2 Before tagging `v1.2.0`

9. **`EXT-27`**, **`EXT-30`**, **`EXT-31` (b, c)**, **`EXT-33`**, **`EXT-36`** — each a few lines.
10. **`EXT-35`** — bound the `hep-root` allocations, or state the trust assumption.
11. **`REV-STAT-03`** — make the front end's `Pmu` branch reproduce Combine at CL 0.9, or stop saying it does.
12. **`EXT-37`** … **`EXT-41`**, **`EXT-43`** — P2.

### 5.3 Tests that would have caught these (`EXT-42`)

- A front-end matrix: every method × a small set of failing cards, asserting a non-zero exit status or a
  warning (`ext2_front_ext15_matrix.sh` is one).
- Asimov closure with every floating shape parameter moved to several points of its range.
- pyhf export validated by real pyhf, where it is installed, and a schema check where it is not.
- Global impacts against brute-force refits on small random cards, including cards with pinned bins and with
  the best fit on a bound (`ext2_eng_gimpacts.rs`).
- Covariance against Combine's Hesse on cards with bound-held parameters (`eng_inputs/cov/`).
- One test that only the branch-and-bound leaf fallback can pass.
- A bounded fuzz smoke in CI (`ext2_interop_fuzz_main.rs` runs 600,000 mutants in under 15 minutes).
- Ship `references/` with the crate or mark the seven tests that need it as ignored when it is absent, so that
  they do not pass vacuously.

## 6. Reproduction bundle

`research/review/07_external_repro/` (3.9 MB, 347 files):

| Path | Content |
|---|---|
| `ext2_orch_spotcheck.sh` | one CLI command per headline number of this report; `ext2_orch_spotcheck.sh <combine-fit binary> [python with uproot]`. Its output at `b58cd41` is `outputs/orch_spotcheck_b58cd41.txt` |
| `findings/<key>.md` | the six track reports: verdict rows, findings, oracle tables, details, what was not done, headline commands, cleanup |
| `ext2_<key>_*` | harness sources (Rust examples against the library, Python references, shell matrices) |
| `<key>_inputs/`, `live/<key>/` | cards, workspaces and JSON files; Combine scripts and transcripts |
| `outputs/<key>_*.txt` | raw outputs; `outputs/orch_*` are my own runs (spot checks, real-card timing, floating-mass re-run) |
| `mutations/` | the patch each track left in its private mutated copy (the test-tier checks of §2.6) |
| `briefs/` | the ground rules and the brief given to each track |

**What was not done.**

- Nothing was checked against the development branches (§0.1).
- On the real card: Combine's q(r = 1); `fit_krylov` against Combine on toys; brute-force impacts (1,786 refits).
- Gradient and Hessian-vector product exactly at an active bound, with `bb_range`-clamped bins, with masks or
  frozen Barlow–Beeston parameters, with `lnU` / `param` constraints, and for multi-POI physics models.
- `EXT-15` on parametric and workspace inputs (READ only); a card whose main fit converges and whose conditional
  fits fail.
- `REV-STAT-03` parametric and discrete copies; `REV-STAT-05` bracket case; `REV-PHYS-06` beyond its first item.
  Rows marked READ in §2.6 were not executed.
- The branch-and-bound partition campaign stopped at 137 of 300 models; no instance of `EXT-33` on a well-posed
  model was found.
- Exotic constraint cards through Combine (`combine-fit` refuses them, so there is nothing to compare).
- HS3 export of parametric workspaces; any NLL comparison inside ROOT (it cannot read the export).
- The HTML viewer was opened in headless Chrome only. The Python bindings were built on macOS arm64 only.
- A +2.1 % bias of the fixed-shape Asimov median at B_eff = 1e10 was seen and not explained.
- Combine's `GoodnessOfFit` crashed intermittently in the emulated container; its toy comparison uses the 168
  toys that survived.
- Asimov closure attacks with histogram PDFs or many channels; weighted conditional datasets; the cost of the
  conditional Asimov above 1e5 events.

**Cleanup.** Container `cascades-combine`: every `/tmp/extreview2_*` scratch directory is removed and no
process of the audit is left. At the end `/tmp` held `catvec_test.root` and `hsperfdata_root`, which predate
the audit, and three `v120_*.root` files of another session of the owner; I did not touch them or that
session's processes. Every Combine job ran under `timeout`. Two `find` commands that review agents had
started outside the wrapper script hung on `/cvmfs`; I killed them. Host: no background job is left; the
snapshot, its builds and the Python environment live in the session's scratch directory, not in the
repository. Repository: `git status` shows three untracked paths — `cms_combine_showcase/` (already there),
this report and the bundle. No commit, checkout, stash or branch operation was made.
