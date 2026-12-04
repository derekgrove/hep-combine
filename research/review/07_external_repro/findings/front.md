# front — front-end honesty, Bayesian methods, Wave 4 CLI wiring, HTML viewer, CI gate   (audit target b58cd41; track T6 of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)

Status: COMPLETE

Paths: `$R2=/private/tmp/claude-501/s/838206675021/scratchpad/r2`, `CF=$R2/cf/target/release/combine-fit`,
bundle `B=research/review/07_external_repro`. Cards: `$B/front_inputs/`. Combine = v10.3.1 in `cascades-combine`
(the front end's banner says v11.1.0; every Combine statement below was checked on v10.3.1).

## 1. Part A verdicts
| ID | verdict | level | old (8c8e2ba) | new (b58cd41) | what was stressed |
|---|---|---|---|---|---|
| EXT-15 | **PARTIAL** | RUN, COMBINE | card C: `combine` printed r̂/Z with no warning, rc 0; grid clamped ΔNLL<0 to 0 | AsymptoticLimits (non-blind), Significance, FitDiagnostics, MultiDimFit, GoF saturated, CCC now print `combine: warning (…): fit did not converge` on **stderr** and exit 1 on a failing card (F2). Still silent (rc 0, a number in the `limit` tree, no warning): HybridNew (limit and `--singlePoint`), FeldmanCousins, GoF KS/AD, BayesianSimple/ToyMC, MarkovChainMC, GenerateOnly. 1-POI `--algo grid` **still clamps** ΔNLL<0 to 0 with no warning (F7: Combine writes −0.72320/−0.94619, combine-fit 0.00000/0.00000). New panic (exit 101) on `--rMax < 0`. | 5 failing cards × 25 method/algo variants; Combine on F7 grid |
| REV-UX-01 | **PARTIAL** | RUN | worker not executable; `logs/` created inside the job | worker `run_hybrid_grid.sh` is `-rwxr-xr-x`; `<out>/logs` exists before submission (condor and slurm). But a stray `<out>/<out>/logs` is also created, and the files mix paths relative to the parent (`output = bs/logs/…`, task outputs `bs/hybrid_grid_…json`) with paths relative to `<out>` (`executable = run_hybrid_grid.sh`, `queue … from hybrid_grid_tasks.txt`, prerequisite comment `chmod +x "run_hybrid_grid.sh"`): works only if submitted from a directory where both resolve. The card (`card.txt`) is not in any `transfer_input_files` with `should_transfer_files = YES` (READ; HTCondor behaviour not run). `outputs/front_ux01_batch.txt` | `batch-script --backend condor|slurm --out bs` |
| REV-UX-10 | **VERIFIED** (10.1 RUN; 10.2–10.5 READ + `tests/hardening_cli_plots.rs:511`) | RUN, READ | > 60 bins wrote no stack plot, silently | 70-bin card with signal `ggH`: `diagnostics` writes `stacks/prefit_part_1.pdf`, `prefit_part_2.pdf`, `fit_b_part_{1,2}.pdf`; `--process` label (`src/plots/mod.rs:594`), impact bars (`:1278`) | 70-bin non-SMS card |
| REV-UX-14 | **VERIFIED** | RUN | no `--version` | `combine-fit --version` and `-V` → `combine-fit 1.0.1`, rc 0; `combine-fit combine --version` → "not supported; stopping" rc 1 | flags |
| EXT-09 / REV-ARCH-14 | **PARTIAL** | RUN, READ | 401 example-based tests, no CI gate for clippy/hardening | `.gitlab-ci.yml` now runs clippy `-D warnings`, all targets, doc tests, the 5 hardening files, `--no-default-features` check + lib/bin tests. Clippy gate: PASS. Test results (§4.6): 512 + 1 doc + 55 hardening + 36 no-default-features, 0 failed, 0 ignored. Property tier exists but partial: gradient vs FD on 4 models × 5 pseudo-random points (`ext09_property_grad_and_hvp_across_diverse_models`), Asimov closure (`ext03_ext04_ext09_asimov_closure_property…`), B&B vs exhaustive on 36 random models, masked-channel invariance (`ext13_…`); no fuzz smoke; no committed Combine golden-vector regeneration script checked. 7 tests in `tests/stats.rs` pass vacuously when `references/` is absent — and `Cargo.toml:14` excludes `references/` from the published crate. One pre-existing assertion was weakened to `is_finite && >= 0` (§4.6). | CI commands in cf-pristine |

## 2. New findings

- **front-1 (P1) — 1-POI `MultiDimFit --algo grid` still clamps negative ΔNLL to 0 and says nothing (EXT-15 remnant).**
  `src/combine_cli.rs:3645-3741` (legacy single-POI path taken by every 1-POI `none|singles|grid` without Wave 2 flags) writes `0.5 * p.q(x)` with `Profile::q = max(0, 2ΔNLL)` (`src/stats.rs:157-163`), and `(res.nll - p.min_nll).max(0.0)` when `--trackParameters` is given (`src/combine_cli.rs:3734`). The v1.0.1 fix (re-zero + "dropped below the reported global minimum" warning, `src/multidim.rs:1055-1105`) is in the library path, which this front-end path bypasses (Round 1's "parallel copy" pattern).
  Card `front_inputs/F7_twomin.txt` (two local minima in r). Repro: `$CF combine -M MultiDimFit --algo grid --points 21 $B/front_inputs/F7_twomin.txt -n Grid` → stderr empty, rc 0; tree rows r=3.3333 and r=4.2857 have `deltaNLL = 0.00000`, `quantileExpected = 1.0`. True conditional NLLs (`$CF fit F7_twomin.txt --fix r=3.3333` → −15.668100, `r=4.2857` → −15.891163, free fit −14.944972): ΔNLL = −0.723, −0.946.
  **Combine v10.3.1, same command on the text2workspace'd card: best fit r = 0.4909 (same local minimum), rows `r=3.3333 deltaNLL=-0.72320`, `r=4.2857 deltaNLL=-0.94619`** — Combine shows the deeper minimum, combine-fit hides it. Outputs: `outputs/front_ext15_F7_grid_tree.txt`, `outputs/front_ext15_F7_condfits.txt`, `live/front/outputs/F7_grid_combine_transcript.txt`.
  Fix: in the legacy path use `p.nll(x) - p.min_nll` unclamped and emit the same warning as `multidim.rs:1099` (or route 1-POI grid through `multidim.rs`). The same `Profile::q` clamp feeds the scan curve in `html-report` (`src/main.rs` `html_report_cmd`). Level COMBINE.

- **front-2 (P1) — methods with no fit-quality check still print a result, rc 0, no warning, on a card whose fits fail.**
  Card `front_inputs/F2_cliff.txt` (n=0, bkg×(1−α)): native `fit` → `Hessian not positive definite`, rc 2; `fit --fix r=0` → `EDM above tolerance`. The six checked methods exit 1 with a stderr warning, but: `HybridNew -T 50` → `Limit: r < 13.939 +/- 3.0341e-08`, rc 0; `HybridNew --singlePoint 1` → `CLs = 0.42`, rc 0; `FeldmanCousins` → `0 < r < 4.84694`, rc 0; GoF `KS`/`AD` → `0`, rc 0; `BayesianSimple/ToyMC/MarkovChainMC` → limits 12.6/12.0/12.9, rc 0; zero warning lines on stderr or stdout in all of them (matrix `outputs/front_ext15_matrix_F2.txt`). The hardening test `tests/hardening_cli_plots.rs:897-1022` covers only MultiDimFit none, FitDiagnostics, Significance, AsymptoticLimits, GoF saturated. HybridNew/FC run the data fit and toy fits through `stats`/`toys` with `combine_warn_log`, but no call to `check_fit_quality` (`src/combine_cli.rs:4759-5072`); failed toy fits are not counted or reported. Parametric/workspace inputs: `wave3_significance` and `wave3_asymptotic_limits` (`src/combine_cli.rs:6979-7138`) have no `check_fit_quality` either (READ; not run).
  Fix: call `check_profile_best_fit` on the data in `hybrid_new`, `feldman_cousins`, GoF KS/AD and the wave3 methods; count non-converged toy fits and print the count.

- **front-3 (P1) — HybridNew's reported limit uncertainty is the bisection bracket, not the toy error: 10⁻⁷–10⁻⁹ instead of ~0.1.**
  Card `F5_count.txt` (n=8, s=5, b=0.001, lnN 2%), `-M HybridNew -T 50 --rRelAcc 0.2`:
  - **Combine v10.3.1: `Limit: r < 2.78811 +/- 0.125`** (`live/front/outputs/F5_hybridnew_T50_combine.txt`).
  - combine-fit, seeds 1–6: 2.72816, 2.79914, 2.77257, 2.69116, 2.78175, 2.68717 (sample sd 0.047) with reported errors 1.8e-07, 2.1e-08, 6.8e-10, 2.0e-08, 1.9e-07, 6.1e-07 (`outputs/front_hybridnew_seeds_F5.txt`). The reported error is 10⁵–10⁸ times smaller than the seed-to-seed scatter; it is written to `limitErr`.
  - Cause (READ): `interpolate_crossing` caps the propagated error at `0.5 * dr` (`src/toys/hybrid_new.rs:790` and `:806`, `prop.max(0.1 * dr).min(0.5 * dr)` and the linear branch), and the bisection keeps halving the bracket while `cls_err > clsAcc` (AND-convergence `src/toys/hybrid_new.rs:409-419`), which with 50 toys never happens, so `dr` → 10⁻⁷ and the error with it (`:1042-1044`, recomputed at `:1059-1061`).
  - Fix: error = |σ_CLs / (dCLs/dr)| from a fit of CLs(r) over the bracket neighbourhood (as Combine does), never capped by the bracket width; stop bisecting once `dr` is far below that error. Level COMBINE.

- **front-4 (P2) — `--rMax < 0` panics** (exit 101, `min > max, or either was NaN. min = 0.0, max = -1.0`) in `AsymptoticLimits --run both|observed` and `HybridNew`. `src/combine_cli.rs:2346-2351` sets the POI lower bound to 0 (`--qtilde 1`) while the upper is −1; `fit_with` then calls `f64::clamp` with inverted bounds (`src/fit.rs:729-734`, via `check_profile_best_fit` `src/combine_cli.rs:2186`; HybridNew via `stats::Profile::new_with_hint` ← `src/toys/hybrid_new.rs:864`). Repro: `$CF combine -M AsymptoticLimits $B/front_inputs/F5_count.txt --rMin -10 --rMax -1`. Combine v10.3.1 on the same input: rc 0, prints `Observed Limit: r < 0.0000` after `RooRealVar::setMin(r): Proposed new fit min. larger than max.` (`live/front/outputs/F5neg_combine_transcript.txt`) — both are garbage, but a panic is a crash. Fix: reject `rMax <= 0` for limits with `qtilde`, and make `fit_with` return `Err` on inverted bounds. Level COMBINE.

- **front-5 (P1) — MarkovChainMC: no warning or error when the sampler fails; constant chains reported with full ESS.**
  `--rMin -10 --rMax -1` on `F5_count.txt` (posterior zero everywhere): `Limit: r < -5.5` (the midpoint), rc 0, `split-Rhat = 1, ESS = 4000, accept = 0.000`. BayesianSimple and BayesianToyMC on the same input stop with `posterior is zero everywhere` (rc 1). Causes (READ): `split_rhat_and_ess` returns `(1.0, m·n)` when the within-chain variance is 0 and the between-chain variance ≈ 0 (`src/bayesian.rs:2671-2674`) — a constant chain gets the maximum ESS; and with W=0, B>0 it returns R̂=∞ with ESS still m·n. `markov_chain_mc_method` prints R̂/ESS/acceptance but never checks them (`src/combine_cli.rs:5277-5345`); `markov_chain_mc` logs through `crate::quiet`. Also on the bimodal card F7 (`bayesian --method hmc --seed 1`): R̂ 1.0746, ESS 56/8000, 521 divergences, rc 0, no warning (§4.2). Fix: R̂ = NaN and ESS = 0 for zero-variance chains (ArviZ/Stan convention); warn and exit non-zero when acceptance = 0, R̂ > 1.01 or ESS < 100·chains.

- **front-6 (P2) — `--X-rtd GENTLE_LEE=1` is accepted and does nothing.** `SemanticRtdConfig::gentle_lee_penalty` (`src/exotic_pdfs.rs:1132`) has no caller anywhere in `src/` (`grep -rn gentle_lee src` → only `exotic_pdfs.rs`). In Combine it changes the NLL of bins with negative expectation and weight < 0.01 (`CachingNLL.cc:644,665-670,1013,1039`, Combine source). Help text lists it as "semantic". Fix: wire it into `Model::nll` or refuse it.

- **front-7 (P2) — `--X-rtd longName` renames the wrong file.** Combine v10.3.1 with `--X-rtd longName -n R`: MultiDimFit writes `higgsCombineR.MultiDimFit.mH120.root` + `multidimfitR.mH120.root`; FitDiagnostics writes `fitDiagnosticsR.mH120.root` (Combine source `MultiDimFit.cc:1184-1189`, `FitDiagnostics.cc:148-153`: only the companion file changes). combine-fit writes `higgsCombineR.MultiDimFit.mH120.algo_singles.root` (main file renamed, so a script looking for Combine's name finds nothing) and `fitDiagnosticsR.root` (companion not renamed). `src/combine_cli.rs:1645-1676`, `src/exotic_pdfs.rs:1153-1176`. Outputs `outputs/front_xrtd_matrix.txt`, `live/front/outputs/longname_combine.txt`. Level COMBINE.

- **front-8 (P1) — Bayesian methods do not extend the r range as Combine does; the default rMax = 20 silently truncates the posterior.** Combine `BayesianSimple`/`BayesianToyMC` double `rMax` while the limit is ≥ 0.5·rMax (up to 20×) (`BayesianFlatPrior.cc:57-63`, `BayesianToyMC.cc:93-99`, Combine source). combine-fit uses `effective_poi_bounds(model, 0, 20)` (`src/combine_cli.rs:5162-5168`) and integrates on [0, 20] only. Card `c100_80` (n=100, b=80): **Combine 38.1509** (after "r max < 20 … r max < 40"), combine-fit `-M BayesianSimple` → 19.4223 (exact on [0,20]: 19.4223; exact on [0,80]: 38.1508 = Combine) — a limit half the right size, rc 0, no message. Also visible at 0.2 % on c10_5 (Combine 11.9918, combine-fit 11.9677) and lnN/gmN. Fix: reproduce the doubling (and say so on stderr), or at least warn when the limit is above 0.5·rMax. Level COMBINE.

- **front-9 (P2) — BayesianToyMC with `--prior log-uniform` is biased by the POI grid and reports zero error.** No-nuisance cards, `--r-min 0.01`: c0_3 1.0010 vs exact 1.0499 (−4.7 %), c3_3 2.3004 vs 2.3660 (−2.8 %), c10_5 8.9802 vs 9.0492, c100_80 18.3804 vs 18.4328; `limit_err = 0` and identical across 5 seeds. BayesianSimple is exact to 1e-5 on the same inputs. Cause (READ): `bayesian_toy_mc` tabulates the posterior on `build_posterior_grid` (≥200 nodes) and summarises it with the tabulated CDF (`src/bayesian.rs:1925-1990`), which under-resolves the 1/r spike at r_min; `limit_err` only measures batch-to-batch MC scatter and is set to 0 without nuisances (`:2007-2033`). Outputs `outputs/front_bayes_native.jsonl`, comparison `outputs/front_bayes_cmp.txt`. Level RUN vs mpmath.

- **front-10 (P1) — `-M BayesianToyMC -t N` means something else than in Combine, silently.** Combine v10.3.1 `-M BayesianToyMC -t 2 --tries 1 -i 300 -s 7` on `c10_5_lnN`: generates 2 toy datasets, writes **2 rows** (`iToy` 1, 2; limits 12.18, 6.64) and prints "mean expected limit … (2 toyMC)" (`live/front/outputs/bayesian_toymc_t2_combine.txt`). combine-fit `-M BayesianToyMC -t 3 -s 1`: one row (`iToy` 0) — the *observed* limit computed with **3 nuisance draws** (`r < 11.915 +/- 0.29283`), because `-t` is mapped to `n_toys` (`src/combine_cli.rs:5226-5230`). Meanwhile Combine's own knob for the draws, `-i`, is accepted and ignored: `-i 500` and `-i 50000` give the identical `12.1707 +/- 0.023165` (`outputs/front_bayes_frontend_matrix.txt`). Fix: refuse `-t N>0` for BayesianToyMC (or implement toys), map `-i` to the number of draws. Level COMBINE.

- **front-11 (P2) — MarkovChainMC writes `limitErr = 0` and prints no uncertainty, while its run-to-run scatter is 1.5–3 %.** `markov_chain_mc_method` writes `(res.upper, 0.0, …)` (`src/combine_cli.rs:5324-5325`; BayesianSimple likewise `:5208`). On `c10_5_lnN`, 20 seeds: HMC sd 0.19, MH sd 0.32 on a limit of 12.18 (`outputs/front_mcmc_lnN_20seeds_summary.txt`). Combine v10.3.1 default MarkovChainMC (10 tries × 10000): `12.0495 +/- 0.0587757`, `limitErr` 0.0588 in the tree (`live/front/outputs/mcmc_lnN_combine.txt`). Also `--tries` is reinterpreted as the number of pooled chains (Combine: independent runs averaged with IQR truncation, `MarkovChainMC.cc:151-167,348-399`, Combine source), and `--proposal ortho` silently becomes random-walk MH (`src/combine_cli.rs:5131-5143`) — Combine's default `ortho` is RooStats `TestProposal` (`MarkovChainMC.cc:34,110,256`). Fix: report the MC standard error (e.g. batch means over chains) in `limitErr`.

## 3. Oracle comparisons
| what | Combine / pyhf / closed form | combine-fit | outcome |
|---|---|---|---|
| F7 1-POI grid, ΔNLL at r=3.3333 / 4.2857 | Combine −0.72320 / −0.94619 | 0.00000 / 0.00000 | **differs** (front-1) |
| F7 best fit r | Combine 0.4909 | 0.4886 | agree (same local min) |
| F5 HybridNew -T 50 limit ± err | Combine 2.78811 ± 0.125 | 2.69–2.80 (6 seeds) ± 1e-7 | value agrees within toy scatter; **error wrong** (front-3) |
| F5 Significance with --rMax 1 / 0.5 | Combine 11.3036 (rMax ignored) | 11.3036 | agree (Combine also ignores rMax here) |
| BayesianSimple c0_3, flat [0,20] | exact 2.99573; Combine 2.99569 | 2.99573 | agree |
| BayesianSimple c3_3 | exact 5.39544; Combine 5.39545 | 5.39544 | agree |
| BayesianSimple c10_5 | exact[0,20] 11.9677; Combine 11.9918 (rMax→40) | 11.9677 | differs by range convention (front-8) |
| BayesianSimple c100_80 | exact[0,20] 19.4223; Combine 38.1509 (rMax→80) | 19.4223 | **differs ×2** (front-8) |
| BayesianSimple c10_5 lnN 1.3 | exact[0,20] 12.18324, exact[0,40] 12.21338; Combine first pass on [0,20] `Limit r < 12.1832`, final 12.2134 (rMax→40) | 12.1832 | agree at equal range; differs by range convention (front-8) |
| BayesianSimple c10_5 gmN 10 0.5 | Combine first pass on [0,20] `Limit r < 12.0571`, final 12.0861 (rMax→40) | 12.0571 | agree at equal range (confirms the gmN convention); range (front-8) |
| BayesianToyMC c10_5 lnN | Combine `--tries 5`: 12.2119 ± 0.00287 (rMax→40; exact[0,40] 12.2134) | 5 seeds: 12.1865, sd 0.015, reported err 0.017 (exact[0,20] 12.1832) | agree within MC error at equal range; Combine's err is SEM/√tries (its formula `BayesianToyMC.cc:107`) |
| MarkovChainMC c10_5 lnN | Combine defaults (10×10000): 12.0495 ± 0.0588 (exact[0,40] 12.2134: Combine is −1.3 %, 2.8σ of its own error) | 20 seeds: HMC 12.1516 (sd 0.19), MH 12.1429 (sd 0.32); exact[0,20] 12.1832 | combine-fit unbiased (z −0.75/−0.56); limitErr 0 (front-11) |
| BayesianToyMC -t 2 | Combine: 2 toy rows, iToy 1,2 | 1 row, iToy 0, -t = nuisance draws | **differs** (front-10) |
| BayesianSimple truncation / ranges, flat, no nuisances | exact (mpmath and scipy agree to 1e-13): c3_3[0,5] 4.18487, c100_80[0,60] 38.12695, c0_3[0,100] 2.99573 | 4.1849, 38.1270, 2.9957 | agree (range honoured literally) |
| `--X-rtd longName` file names | Combine: main file unchanged, `multidimfitR.mH120.root` / `fitDiagnosticsR.mH120.root` | main file renamed `…mH120.algo_singles.root`; `fitDiagnosticsR.root` | **differs** (front-7) |
| HTML viewer | — | no executable injection, no network refs | OK (§4.4) |

## 4. Details

### 4.1 EXT-15 method × failing-card matrix (RUN)
Script `ext2_front_ext15_matrix.sh <card> <tag> [extra]`, outputs `outputs/front_ext15_matrix_<tag>.txt` (columns: rc, number of
warning-like lines on stderr/stdout, first result line, files, limit-tree rows).
Cards (native `fit` verdict at b58cd41):
- `F5_count.txt` (healthy control, n=8, s=5, b=0.001): `converged`. All 25 variants rc 0 except FeldmanCousins `--points 5` (rc 1, "no scan point … has p_value >= 0.05", loud).
- `F2_cliff.txt` (n=0, bkg×(1−α), α~N(0,1)): native fit `Hessian not positive definite`, rc 2; `fit --fix r=0`: `EDM above tolerance`.
- `F5_count.txt --rMin -10 --rMax -1` (no finite NLL in the POI range): native `NLL is not finite`.
- `F4_flatpoi.txt` (signal × free rateParam k: r·k flat): native `Hessian not positive definite`, rc 2.
- `F7_twomin.txt` (two minima in r): native `converged` at the local minimum r=0.489.

Summary (rc / warning on stderr):

| method | F2 cliff | F5 range [−10,−1] | F4 flat r·k |
|---|---|---|---|
| AsymptoticLimits both/observed | 1 / yes | **101 panic** | 0 / yes (flat-valley warning) |
| AsymptoticLimits expected | 1 / yes | **0 / no — prints r < 0.3846, outside the range** | 0 / yes |
| AsymptoticLimits blind | 0 / no (no data fit needed) | 0 / no (same) | 0 / no |
| Significance | 1 / yes | 0 / no — 11.3036 (Combine ignores rMax too, gives 0 here) | 0 / yes |
| FitDiagnostics | 1 / yes | 1 / yes | 0 / yes |
| MultiDimFit none/singles/grid/cross/random/fixed | 1 / yes | 1 / yes | 0 / yes |
| MultiDimFit impact -P lumi | 1 / no warning text | 1 / yes | 1 |
| GoF saturated | 1 / yes | 1 / yes | 0 / yes |
| GoF KS / AD | **0 / no** | 1 / no text | **0 / no** |
| HybridNew limit | **0 / no** | **101 panic** | 1 |
| HybridNew --singlePoint 1 | **0 / no** | **0 / no — CLs=1 at r=1, outside the range** | **0 / no** |
| FeldmanCousins | **0 / no** | **0 / no — interval = whole range [−10,−1], "+/- 0"** | **0 / no** |
| GenerateOnly | 0 / no | 0 / clamps r to −1 with a message | 0 / no |
| BayesianSimple / ToyMC | **0 / no** | 1 / "posterior is zero everywhere" | 0 / no |
| MarkovChainMC (hmc, mh) | **0 / no** | **0 / no — r < −5.5, accept 0, ESS 4000** | 0 / no |
| ChannelCompatibilityCheck | 1 / yes | 1 / yes | 0 / yes |

The flat-valley exception (`is_stationary_flat_valley`, `src/combine_cli.rs:2076-2117`) lets F4 through with a warning
("flat/singular Hessian at stationary minimum") and rc 0: honest enough (Combine's Minuit would report status 2–3).

### 4.2 Bayesian (RUN, COMBINE)
Cards (`front_inputs/c*.txt`, s = 1): (n,b) = (0,3), (3,3), (10,5), (100,80) with no nuisance; (10,5) with `lnN 1.3` on b;
(10,5) with `gmN 10 0.5` on b. Exact references: `ext2_front_bayes_ref.py` (mpmath, 20 digits) and
`ext2_front_bayes_ref2.py`/`ref3.py` (scipy, Gauss–Hermite 160 nodes for lnN, adaptive quad): posterior
p(r) ∝ prior(r)·L(r) on the stated [rMin, rMax]; lnN as b·κ^θ, θ ~ N(0,1) over ℝ; gmN as b = α·t, t ~ Gamma(N+1, 1);
Jeffreys = √I(r) with I = 1/(r+b) (no nuisance) and the profiled form 1/(r+b+(b ln κ)²) for lnN (the definition in
`src/bayesian.rs:517-640`, which is a choice — Combine has no Jeffreys prior for these methods); log-uniform 1/r with
rMin = 0.01. The two reference implementations agree to 1e-13 (c3_3 [0,20]: 5.395439405627635 vs …615).
Sweep: 6 cards × 2–4 priors/ranges × 3 intervals × {simple, toymc, mcmc, hmc}, sampling methods with seeds 1–5 =
960 runs (`ext2_front_bayes_run.py`, `outputs/front_bayes_native.jsonl`); table with exact value, seed mean, seed sd,
z = (mean − exact)/(sd/√5): `outputs/front_bayes_cmp.txt` (`ext2_front_bayes_cmp.py`).
- **BayesianSimple**: equal to the exact value to ≤ 1e-5 relative for every card, prior and interval, except
  log-uniform with a nuisance (lnN: 8.8494 vs 8.8308, +0.21 %; central upper 10.3546 vs 10.3376) — the spline of the
  log-posterior built from the marginalised grid (`src/bayesian.rs:1584-1610`) misses the 1/r spike; reported error 0.
- **BayesianToyMC**: flat/Jeffreys within MC error (lnN: 12.1865, sd 0.015 vs reported 0.017 — honest). Log-uniform:
  biased by the tabulated grid (front-9), with nuisance −1.05 % at z = −10 (8.7378 vs 8.8308; reported err 0.030).
- **MCMC (MH) / HMC**: all upper limits within ≈2σ of exact over 5 seeds; one 5-seed outlier (HMC lnN flat, z = −4.2)
  disappeared with 20 seeds (z = −0.75, sd 0.19 — the 5-seed sd had been 0.063). HPD lower edges for monotone
  posteriors sit at 0.0003–0.15 instead of 0 (sample HPD cannot reach the boundary): small, expected.
- Boundary posterior n=0, b=3 (e^{−r}, exact 2.99573): MH 2.987 ± 0.035, HMC 2.979 ± 0.082 (sd over 5 seeds): fine.
- **HMC/MH implementation (READ)**: step-size dual averaging and MH scale adaptation run only during burn-in
  (`src/bayesian.rs:2513-2530`, `:2577-2592`); the mass matrix is the Hessian at the mode, fixed
  (`:2832-2833`); bounds handled by a smooth bijection (log / logit) **with** the log-Jacobian in the potential and its
  gradient (`:2127-2160`, `:2176-2236`); leapfrog with full Metropolis correction on ΔH, non-finite trajectory = rejection
  (`:2358-2417`); random-walk proposals are symmetric Gaussians in unconstrained space, so no Hastings term is needed.
  Step-size jitter (×U[0.85,1.15]) in sampling is state-independent: valid. Energy error is not reported, only
  divergences (|ΔH|>1000). No detailed-balance defect found.
- **Diagnostics**: `split_rhat_and_ess` implements the *classic* split-R̂ (BDA3, not rank-normalised) and Geyer
  initial-monotone ESS on split chains (`src/bayesian.rs:2637-2716`). Independent numpy implementation
  (`ext2_front_rhat_ess.py`, `outputs/front_rhat_ess_numpy.txt`) reproduces it exactly on saved chains (lnN MH:
  1.00520 / 753.1 both; F7 HMC: 1.07464 / 56.0 both); rank-normalised values differ modestly (F7 HMC 1.0688 / bulk-ESS
  90). The doc comment cites Vehtari et al. 2021, which defines the rank-normalised version — minor mislabel. Constant
  chains: R̂ = 1, ESS = m·n (front-5).
- **Bad mixing is not flagged**: bimodal card F7, `bayesian --method hmc --seed 1`: R̂ = 1.0746, ESS = 56 of 8000,
  521 divergences, exit 0, no warning; `combine -M MarkovChainMC` over 5 seeds prints R̂ up to 1.060, ESS down to 61,
  rc 0 (`outputs/front_mcmc_f7_front_seeds.txt`). (Its limits, 4.428–4.513, are near BayesianSimple's 4.4966.)
- `--prior log-uniform` with the default rMin = 0: refused ("LogUniform prior requires r_min > 0"): correct.
- Combine conventions (Combine source): BayesianSimple uses RooStats `BayesianCalculator` with
  `SetLeftSideTailFraction(0)` and doubles rMax while limit ≥ 0.5·rMax (`BayesianFlatPrior.cc:51-70`), refuses
  POI+nuisances ≥ `maxDim` = 4 (`:31-38`; combine-fit allows 3 nuisances = dim 4, and refuses `--maxDim`);
  BayesianToyMC: `--tries` default 1, `-i` = draws (default 1000), limit = mean over tries,
  limitErr = √((Σl²/T − l̄²)/((T−1)T)) (`BayesianToyMC.cc:107`) — that is SEM/√T, as the combine-fit doc comment says;
  MarkovChainMC: 10 tries × 10000 iterations, burn-in 200 or 25 %, proposal `ortho`, limit = IQR-truncated mean of
  per-try limits with SEM (`MarkovChainMC.cc:40-46,151-167,348-399`).
### 4.3 Wave 4 Bayesian methods through `combine-fit combine` (RUN, COMBINE)
Matrix `outputs/front_bayes_frontend_matrix.txt` (card `c10_5_lnN`); Combine transcripts `live/front/outputs/*.txt`.
- **File names**: BayesianSimple `higgsCombine<n>.BayesianSimple.mH120.root`; BayesianToyMC and MarkovChainMC put the
  seed in the name (`….mH120.1.root` with `-s 1`), as Combine v10.3.1 does (`higgsCombineBTlnN.BayesianToyMC.mH120.1.root`,
  `higgsCombineMClnN.MarkovChainMC.mH120.1.root`). With the default seed combine-fit wrote
  `higgsCombineTest.MarkovChainMC.mH120.root` (no seed) but `higgsCombineTest.BayesianToyMC.mH120.123456.root`
  (`outputs/front_ext15_matrix_F5ok.txt`); Combine's default-seed MCMC name was not run (Not done).
- **`limit` tree**: same 10 branches and types as Combine (`limit, limitErr, mh, syst, iToy, iSeed, iChannel, t_cpu,
  t_real, quantileExpected`), one row, `quantileExpected = -1`, `iToy = 0`, `iSeed` = seed. Differences a script would
  see: `limitErr` = 0 for MarkovChainMC (Combine: SEM over tries) (front-11); BayesianToyMC `limitErr` = batch SEM
  (Combine: SEM/√tries, its own formula); `-t N` gives 1 row instead of N toy rows (front-10).
- **Options**: refused loudly (rc 1, "not supported; stopping rather than ignoring it"): `--maxDim`, `--burnInFraction`,
  `--adaptiveTruncation`, `--truncatedMeanFraction`, `--hintMethod`, `--integrationType`, `-b`, `--runMinos`, `-S 0`,
  `--proposal gaus|fit|uniform`, `-t N` for BayesianSimple and MarkovChainMC. Accepted with a different meaning:
  `-t N` (BayesianToyMC), `--tries` (MCMC: chains), `--proposal ortho` (→ MH), `-i` (MCMC: samples per chain after
  burn-in; Combine: total iterations incl. burn-in). **Accepted and ignored**: `-i` for BayesianToyMC (front-10).
  Defaults differ: MCMC 4 chains × 2000 + 500 burn-in, HMC (Combine: 10 × 10000, `ortho`); the prior range never
  extends (front-8).
### 4.4 HTML viewer (RUN)
Card `front_inputs/html_inj.txt`: channel `ch</script><script>document.title='PWN1'</script>`, channel `b2<!--"'\`,
process `sig<img/src=x/onerror=…setAttribute('data-pwn','P2')>`, process `bkg]]>&amp; `, nuisance
`n<svg/onload=…>`, nuisance `javascript:alert(1)`, group `grp<script>x</script>`; `--title` with `</title><script>…`,
`<!--`, raw U+2028/U+2029, `]]>`, quotes, backslash, `<img src=x onerror=…>`. The datacard grammar admits any
non-whitespace token (U+2028 counts as whitespace for the parser: `'x' (u2028) is not supported yet`, so it can only enter
through `--title`). `html-report --mode report|datacard|covariance` all rc 0.
- Raw HTML: exactly one `<script>` and one `</script>` per page (the page's own), zero `<img`, `<svg/onload`, `<!--`;
  JSON in the script is escaped by `escape_json_for_script` (`<`→`<` etc.), text by `escape_html`, client-side
  strings by `esc()` (`src/html_viewer.rs:1275-1282`) which escapes `& < > " '`. No `href`/`src` built from data; the only
  `href` is a blob URL for "Download JSON" (`:1295`).
- Headless Chrome (`--headless=new --dump-dom`, offline, file://): no `data-pwn*` attribute on any element, the title is
  the escaped text, the payload names appear escaped in the rendered tables (`outputs/front_html_injection_scan.txt`).
- Network references: none in any mode (`https?://`, `//host/`, `@import`, `url(`, `fetch(`, `<link`: only matches are
  `URL.createObjectURL(` and escaped payload text). html-report embeds no plots from the CLI.
- Masked channels: `html-report` has no `--mask` option. Blinding is cosmetic: `--mode datacard` shows "BLINDED" but the
  observed counts are in the embedded JSON (`"observation":10.0`, `"total_observation":17.0`) and in "Download JSON";
  `--mode report` sets `blind: false` and runs the observed fit, observed limit and significance
  (`src/main.rs:4850-4912`, `blind: false` at `:4911`). (P2 note, not a bug claim: a blinded analyst should not run html-report on real data.)

### 4.5 `--X-rtd` (RUN, COMBINE, READ)
Matrix `outputs/front_xrtd_matrix.txt` (MultiDimFit singles on F5):
- Semantic flags accepted. `OPTIMIZE_BOUNDS` (Combine: `combine.cpp:304` sets it to 1; `FitterAlgoBase.cc:701-725` unbounds
  nuisances with the `optimizeBounds` attribute inside FitterAlgoBase fits) — combine-fit default true, applied only in
  FitDiagnostics/MultiDimFit fits (`src/combine_cli.rs:1540-1552`). `UNBOUND_GAUSSIANS` (Combine `FitterAlgoBase.cc:689-699`:
  only nuisances whose `_Pdf` is a RooGaussian, only in FitterAlgoBase) — combine-fit applies it to every method
  (`src/combine_cli.rs:1530-1534`, before the `if !fits` return). `REMOVE_CONSTANT_ZERO_POINT` (Combine `CachingNLL.cc:646`) —
  changes `nll0`/`deltaNLL` reference only. `GENTLE_LEE` — no-op (front-6). `longName` — wrong file (front-7).
- Unknown `--X-rtd FOO=1` / bare `FOO`: refused, rc 1 ("not supported; it may change what Combine computes"). Unknown
  `FOO=0`: **accepted silently** (`runtime_define`: any value 0 is taken, `src/combine_cli.rs:734`).
- `MINIMIZER_*`, `FITTER_*`, `ADDNLL_*`, `CACHINGPDF_*`, `SIMNLL_*`, `CMIN_*`, `DEBUG_*` with any value: accepted silently
  (`HARMLESS_DEFINES`, `src/combine_cli.rs:211-213`), e.g. `FITTER_NEW_CROSSING_ALGO`, `FITTER_NEVER_GIVE_UP`, `FITTER_BOUND`,
  `MINIMIZER_MaxCalls=…`, `ADDNLL_RECURSIVE=0`. The help says "The options of Combine's minimiser are read and change nothing
  here" — documented, but `FITTER_BOUND`/`FITTER_NEW_CROSSING_ALGO` change Combine's intervals, so a user is told nothing at
  run time. `TMCSO_*`: refused.

### 4.6 CI gate and test tier (RUN in cf-pristine, READ)
Script `ext2_front_ci_gate.sh` (the `.gitlab-ci.yml` commands with `--locked --offline`, `-j 3`, `--test-threads=3`,
`RAYON_NUM_THREADS=2`, per the coordinator's load cap); logs summarised in `outputs/front_ci_summary.txt`. Wall times
were measured under a machine load of ~94 on 10 cores and are not meaningful.
| step | command (all `--locked --offline`) | rc | pass / fail / ignored |
|---|---|---|---|
| 1 | `cargo clippy --lib --bins -- -D warnings` | 0 | clean |
| 2 | `cargo test -j 3 --all-targets -- --test-threads=3` | 0 | 512 / 0 / 0 (40 test binaries) |
| 3 | `cargo test -j 3 --doc` | 0 | 1 / 0 / 0 |
| 4 | `cargo test -j 3 --test hardening_{core,discrete,parametric,inputs,cli_plots}` | 0 | 55 / 0 / 0 |
| 5 | `cargo check -j 3 --no-default-features --all-targets` | 0 | — |
| 6 | `cargo test -j 3 --no-default-features --lib --bins` | 0 | 36 / 0 / 0 |
No test failed, so no single-test re-run was needed. No `#[ignore]` anywhere in `tests/`.
- **Vacuous tests.** In this snapshot every guarded fixture is present, so nothing skipped. But 7 tests in
  `tests/stats.rs` (those reaching `oracle()` via `cards()`, `tests/stats.rs:253-307`) return early with
  "skipped: … is not in the published crate" when `references/oracle_stats.json` is absent, and `Cargo.toml:14`
  excludes `references/` from the package — a `cargo test` from crates.io passes them vacuously. They are `limits_equal_python`, `significances_equal_python`,
  `yields_and_linear_errors_equal_python_at_the_same_point`, `diagnostics_equal_python`,
  `toy_errors_agree_with_python_statistically`, `impacts_equal_python`, `zscores_and_garwood_equal_python` (5 oracle cards).
  `gradient_on_every_input_type` (`tests/combine_fit.rs:315-336`) `continue`s past missing inputs, and the
  `ws.root` byte-mutation block (`tests/hardening_inputs.rs:145`) is skipped if the file is absent (both present here).
- **Property tier vs Round 1 §3.1**: present but partial — FD gradient/HVP on 4 models × 5 pseudo-random points
  (`tests/hardening_core.rs` `ext09_property_grad_and_hvp_across_diverse_models`, not "every fixture"); Asimov closure
  across shapes/widths (`tests/hardening_parametric.rs`); B&B vs exhaustive on 36 randomised models
  (`tests/hardening_discrete.rs`); masked-channel invariance (`ext13_masked_channel_invariance_and_chi2_exclusion`);
  linear vs toy bands (`rev_stat02_linear_matches_toy…`). The rest of the hardening tests are example-based and named
  after Round 1 IDs. No fuzz smoke (no `proptest`/`quickcheck`/fuzz target in `Cargo.toml` or `tests/`). None of the
  tests would have caught front-1 (the EXT-15 test of `MultiDimFit` uses `--algo none` only) or front-2.
- **Changes to pre-existing tests (`git diff 58f3642 b58cd41 -- tests/{stats,combine_fit,combine_rules,wave2_*,wave3_*}.rs`,
  saved as `outputs/front_testdiff_preexisting.txt`)**: 21 assertion lines removed, 51 added.
  - `tests/combine_fit.rs::small_card_nll_and_gradient_equal_python`: point 1 (pinned BB bin) now checked against
    central differences (1e-7) instead of the old Python gradient — correct (REV-STAT-01 showed the reference wrong).
  - `tests/stats.rs::diagnostics_equal_python`: for `mcstats` cards post-fit, the per-bin yield error is no longer compared
    with any reference; only `g[1].is_finite() && g[1] >= 0.0` (plus fit_s = fit_b when r is on its bound). The old
    oracle is argued wrong (REV-STAT-02), but no replacement value was committed: **a weakened assertion**.
  - Same test: fit_s parameter errors with r on the bound now compared with the fit_b oracle (EXT-16) — reasoned.
  - Expected-number changes: native `--rule Pmu` exp −2σ now asserted `== 0.0` (REV-STAT-03) in wave2_stats,
    wave3_compile, wave3_parametric, wave2_oracle; the Combine numbers moved to `legacy_pmu_compat` runs with the
    same tolerances; `lim_q0.expected` positivity of the first quantile dropped for native mode (kept for legacy).
  - Tolerance widened: RooArgusBG unnormalised values 1e-13 → 2e-13 / 3e-13 (`tests/wave3_pdfs.rs`), negligible.
    The `rtol = 7e-3` at q = 4 in wave3_compile pre-existed.
  - `tests/combine_rules.rs`: a rateParam range that used to be refused is now accepted and its bounds asserted (feature).
  - `tests/wave2_physics_unfold.rs`: the ridge assertion now expects shrinkage toward 1 (REV-PHYS-09) — behaviour change.

## 5. Not done
- EXT-15 on parametric/workspace inputs (`wave3_significance`, `wave3_asymptotic_limits` have no `check_fit_quality`):
  READ only, no failing parametric card built and run.
- A card whose main fit converges but whose *conditional* or Asimov fits fail (to test the warnings inside a method,
  and the toy-fit failure count of HybridNew/FC) — not constructed; HybridNew/FC print no failure count at all (READ).
- Exact references for the gmN card (mpmath/scipy nested quadrature too slow under the shared load; killed). The gmN
  flat value is instead cross-checked against Combine's own first pass on [0,20] (12.0571 = 12.0571).
- Combine `-M MarkovChainMC` with the default seed (file-name convention) and Combine runs on c0_3/c3_3 for the
  sampling methods (only lnN run for ToyMC/MCMC, within the 900 s budget).
- Headless-browser execution of the HTML viewer covered Chrome only; Firefox/Safari not tried. Plots-embedded mode:
  the CLI cannot embed SVG plots, so `sanitize_embedded_svg` (`src/html_viewer.rs:82-101`, strips only `<script>`,
  not `on*=` attributes or `javascript:` hrefs inside SVG) is reachable only through the library API — READ, not run.
- HTCondor/Slurm submission of the batch scripts (no scheduler available).

## 6. Headline commands for spot-check
(run from any scratch dir with `RAYON_NUM_THREADS=2`, `CF=$R2/cf/target/release/combine-fit`, `B=…/07_external_repro`)
1. `$CF combine -M MultiDimFit --algo grid --points 21 $B/front_inputs/F7_twomin.txt -n Grid 2>&1 | grep -ci warn; $R2/venv/bin/python -c "import uproot;a=uproot.open('higgsCombineGrid.MultiDimFit.mH120.root')['limit'].arrays(['r','deltaNLL'],library='np');print([(round(float(r),4),float(d)) for r,d in zip(a['r'],a['deltaNLL'])][4:6])"` → `0` then `[(3.3333, 0.0), (4.2857, 0.0)]` (Combine: −0.72320, −0.94619).
2. `$CF combine -M HybridNew -T 50 --rRelAcc 0.2 -s 1 $B/front_inputs/F5_count.txt 2>&1 | grep ^Limit` → `Limit: r < 2.72816 +/- 1.7731e-07 @ 95.0% CL` (Combine ± 0.125).
3. `$CF combine -M HybridNew -T 50 --rRelAcc 0.2 $B/front_inputs/F2_cliff.txt; echo rc=$?` → `Limit: r < 13.939 +/- 3.0341e-08 @ 95.0% CL`, `rc=0`, nothing on stderr; while `$CF fit $B/front_inputs/F2_cliff.txt` says `Hessian not positive definite`.
4. `$CF combine -M AsymptoticLimits $B/front_inputs/F5_count.txt --rMin -10 --rMax -1; echo rc=$?` → `panicked … min > max`, `rc=101`.
5. `$CF combine -M MarkovChainMC -i 2000 --tries 2 $B/front_inputs/F5_count.txt --rMin -10 --rMax -1 | grep -A1 ^Limit` → `Limit: r < -5.5 @ 95.0% CL` / `… (split-Rhat = 1, ESS = 4000, accept = 0.000)`.
6. `$CF combine -M BayesianSimple $B/front_inputs/c100_80.txt | grep ^Limit` → `Limit: r < 19.4223 @ 95.0% CL` (Combine 38.1509).
7. `for i in 500 50000; do $CF combine -M BayesianToyMC -i $i -s 1 $B/front_inputs/c10_5_lnN.txt | grep ^Limit; done` → identical `Limit: r < 12.1707 +/- 0.023165 @ 95.0% CL` twice.
8. `$CF bayesian $B/front_inputs/c0_3.txt --method toymc --prior log-uniform --r-min 0.01 | head -1` → `[0.01000, 1.00103] +/- 0.00000` (exact 1.04993).
9. `$CF combine -M MultiDimFit --algo singles $B/front_inputs/F5_count.txt --X-rtd longName -n R >/dev/null; ls higgsCombineR*` → `higgsCombineR.MultiDimFit.mH120.algo_singles.root` (Combine: `higgsCombineR.MultiDimFit.mH120.root` + `multidimfitR.mH120.root` only with `--saveFitResult`).
10. `grep -rn gentle_lee_penalty $R2/cf/src` → only the definition `src/exotic_pdfs.rs:1132`.

## 7. Cleanup
`$R2/bin/cmb2_clean.sh front` output (the live processes listed belong to other tracks — `extreview2_eng`, `_pdf`, `_diag`; no `front` process remains, `/tmp/extreview2_front` removed):
```
[cmb2_clean] /tmp now:
catvec_test.root
extreview2_diag
extreview2_eng
extreview2_pdf
hsperfdata_root
[cmb2_clean] live (non-zombie) processes:
    PID STAT     ELAPSED COMMAND
  67194 Ss         33:05 /usr/bin/bash -c mkdir -p /tmp/extreview2_eng && cd /cmssw/CMSSW_14_1_0_pre4/src && source /cvmfs/cms.cern.ch/cmsse
  67361 S          33:03 /usr/bin/coreutils --coreutils-prog-shebang=timeout /usr/bin/timeout -k 10 3000 nice -n 5 bash -c bash card1_cmd1.s
  67362 SN         33:03 /usr/bin/bash card1_cmd1.sh
  70407 RN         25:24 /cmssw/CMSSW_14_1_0_pre4/bin/el9_amd64_gcc12/combine -M MultiDimFit -m 120 -d ws_card1_opt.root --algo singles -P r
  76867 Ss         08:51 /usr/bin/bash -c mkdir -p /tmp/extreview2_pdf && cd /cmssw/CMSSW_14_1_0_pre4/src && source /cvmfs/cms.cern.ch/cmsse
  77368 S          08:43 /usr/bin/coreutils --coreutils-prog-shebang=timeout /usr/bin/timeout -k 10 600 nice -n 5 bash -c python3 ext2_pdf_r
  77369 SN         08:43 /usr/bin/bash -c python3 ext2_pdf_root_morph.py > root_morph.jsonl 2> root_morph.err; echo rc=$?; wc -l root_morph.
  77374 RN         08:43 /cvmfs/cms.cern.ch/el9_amd64_gcc12/cms/cmssw/CMSSW_14_1_0_pre4/external/el9_amd64_gcc12/bin/python3 ext2_pdf_root_m
  78603 Ss         03:32 /usr/bin/bash -c mkdir -p /tmp/extreview2_diag && cd /cmssw/CMSSW_14_1_0_pre4/src && source /cvmfs/cms.cern.ch/cmss
  78770 S          03:25 /usr/bin/coreutils --coreutils-prog-shebang=timeout /usr/bin/timeout -k 10 880 nice -n 5 bash -c cd gof; rm -f higg
  78771 SN         03:25 /usr/bin/bash -c cd gof; rm -f higgsCombine.g1ADt.*; ok=0; fail=0; end=$((SECONDS+780)); s=100; while [ $SECONDS -l
  79704 Ss         00:38 /usr/bin/bash -lc find / -name "*ModZ*" -o -name "*SumTwoExp*" -o -name "*FastVerticalInterpHistPdf*" -o -name "*Ro
  79840 R          00:36 /usr/bin/find / -name *ModZ* -o -name *SumTwoExp* -o -name *FastVerticalInterpHistPdf* -o -name *RooFFTConvPdf*
  79841 S          00:36 /usr/bin/coreutils --coreutils-prog-shebang=head /usr/bin/head -n 60
  79990 RN         00:16 /cmssw/CMSSW_14_1_0_pre4/bin/el9_amd64_gcc12/combine -M GoodnessOfFit g1.root --algo AD -t 3 -s 123 -n .g1ADt
  80223 S          00:00 /usr/bin/coreutils --coreutils-prog-shebang=cut /usr/bin/cut -c1-140
```
Host: CI-gate script finished (`DONE`), `pgrep -fl ext2_front` empty; no `examples/front_*.rs` were added to `$R2/cf` (all harnesses are Python/shell in the bundle); nothing written in cf-pristine except `target/`.
