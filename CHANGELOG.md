# Changelog

All notable changes to `hep-combine` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html) over its declared public API surface (`hep_combine::api`, `hep_combine::error`, and crate-root re-exports).

---

## [Unreleased]

---

## [2.4.0] - 2026-12-30

Toy ensembles can be fitted on a GPU. Without `--features gpu` and `--backend`, nothing changes: the CPU is still the
default, with the same results to the last bit.

### Added

- **The fits of toys on a GPU** (`--features gpu`, off by default): `--backend gpu` (or `metal`, `cuda`, `reference`) for
  `hybrid-limits`, `feldman-cousins`, `gof`, and `combine -M HybridNew|FeldmanCousins|GoodnessOfFit`; `with_backend` on
  `HybridNewOptions`, `FeldmanCousinsOptions`, `GofExtraOptions`, `HybridConfig` and `GofConfig`; and
  `saturated_gof_with_backend`. The GPU only minimizes: the CPU proves every end point to be a minimum in double
  precision, computes every test statistic, and fits the toys near the observed value itself, so tail counts, p-values
  and limits are the same. Models with parts the kernels lack are refused by name. The Metal and CUDA code is in the new
  crate `hep-combine-gpu` (`gpu/`), which has to be published before this one.
- **CUDA in the precision that suits the GPU:** double precision where that runs at full rate (V100, A100, H100, B200),
  and compensated single precision, as on Apple GPUs, where it is throttled (Tesla T4, L4, A10, GeForce RTX).
- **Verified on both kinds of GPU:** for 10,000 toys of a card with 500 bins and 545 parameters, an Apple M5 (Metal 4)
  is 29× as fast as all cores of its CPU for `HybridNew`, 28× for `FeldmanCousins` and 85× for `GoodnessOfFit`. An
  NVIDIA Tesla T4 (CUDA) is 70×, 55× and 172× as fast as the Xeon next to it; its kernels alone are 33×–45× as fast as
  the same algorithm on that Xeon. Test statistics agree within 1.2e-8, and CLs and p-values are bit-identical
  ([benchmarks](docs/VALIDATION_AND_BENCHMARKS.md#fits-of-toys-on-a-gpu)).
- `api::Backend`, `api::EnsembleStats` and `backend::EnsembleMonitor`: backend selection and per-toy certification telemetry.
- `examples/bench_gpu.rs`: times of the backends, and a comparison of their results.

### Changed

- `HybridNewOptions`, `FeldmanCousinsOptions` and `GofExtraOptions` have the new fields `backend` and `monitor`. Code
  that lists all their fields has to end with `..Default::default()`.
- In `combine` mode, the prefix `--b` is ambiguous for `HybridNew`, `FeldmanCousins` and `GoodnessOfFit`; `--by` still
  means `--bypassFrequentistFit`.

---

## [2.3.1] - 2026-12-29

No breaking changes to the public API, CLI, or statistical methods. Large modules have been split by
responsibility with duplicated logic consolidated.

### Fixed

Results that change for valid input:

- **`BayesianToyMC`, `BayesianSimple`, `bayesian`: posteriors much narrower than the `r` range.** The grid could
  previously miss narrow peaks (e.g., 300,003 events over 300 background with signal 10⁶ gave `r < 0.0683` instead of
  `0.3009`, and 5 events over 5 background with signal 1000 gave `r < 0.0035` instead of `0.0063`; on cards with
  nuisances and a best fit at `r = 0`, limits below ~2% of the `r` range were off by 0.1–40%, mostly low). The grid now
  tracks the peak width (capped so large `|NLL|` cannot drop the uniform sweep), moments are centered around the peak
  and normalized by panel mass, quantile tolerances are clamped on Newton steps only, and cubic Hermite segments cannot
  overshoot next to steep drops or in the far tails.
- **`MultiDimFit -P` on a workspace holds unscanned POIs constant** unless `--floatOtherPOIs 1` is passed, matching
  Combine and binned text-card scans (quirk Q012 is now applied as well as emitted), and deduplicates repeated `-P`
  entries in order.
- **Workspace scan p-values count one degree of freedom per POI** (`--algo fixed`, and `--algo grid` with a floating
  discrete index). Points with non-finite likelihood now consistently report `deltaNLL = NaN` and `quantileExpected = 0`.
- **Signal grids** recover the global minimum on cards where the warm start previously converged to a local minimum,
  report the observed limit when previously omitted, shift global observables of exotic constraints for expected limits,
  and accept channel patterns containing brackets.
- **`HHModel` accepts shape cards** with multiple bins per channel (each bin previously triggered a false duplicate
  benchmark coupling error).
- **pyhf patchsets:** workspace SHA-256 digests now match `pyhf` (previously every real patchset digest reported a
  mismatch).
- **`batch-script`** no longer rounds signal strengths below 10⁻⁸ down to `r = 0`.
- **`MultiDimFit`** tangent scans now warm-start each row from the matching `x`, 95% interval endpoints beyond a kink
  are located accurately, and exhausted doubling brackets report `hit_bound = true`.
- **HS3 and TOML:** a 2-bin channel `a` and a channel `a__b1` no longer collide; non-identifier names stay positional in
  HS3 formulas (avoiding parsing `n-sig` as subtraction), and portable HS3 export rejects non-identifier formula
  parameters with guidance to use `Hs3ExportProfile::LegacyInline`; integers `>= 10¹⁵` format cleanly for TOML; default
  observables use a deterministic order.
- **ROOT workspaces:** files with class names, names, or titles longer than 200 characters pass header checks;
  `RooBinning` boundaries outside `[lo, hi]` or non-finite are discarded; `RooTreeDataStore` supports all numeric
  column types; `RooVectorDataStore::sum_weights` reads `_sumWeight` directly without double-counting `_sumWeightCarry`.
- **Discrete profiling:** branch-and-bound lower bounds now select the proper global observable for each formula
  constraint instead of falling back to fitting every combination; `WorkspaceFitter` avoids eagerly materializing a
  locked model when discrete indices float.
- **`floatingBRHiggs`** preserves a deterministic order for remapped POIs across runs; **`STXStoEFTModel`** records
  its model label before registering unused mass POIs; unspaced ternary expressions (`r>0 ? a:b`) in physics-model
  formulas no longer swallow `:b` into an identifier.
- **CLI / viewer hardening:** `unfold` honors the last `--no-negative` / `--allow-negative` flag regardless of other
  flags; SVG sanitization regexes fail fast rather than silently degrading; `heat_map` guards `< 2` grid axes.

Hangs and panics:

- Fixed a deadlock when fitting unbinned channels with a parameter on a bound (the Hessian center gradient was computed
  while holding a lock across Rayon work-stealing).
- Fixed panics/hangs on `simplified CARD --toys N --fit` with zero nuisances, `contour` and `fast-scan` with invalid or
  ultra-narrow ranges, signal grids with `r_min >= 100`, confidence intervals on extreme counts, constraints with user
  ranges outside their support, malformed `expr::` factory expressions, mismatched HS3 list lengths, integer overflows
  in ROOT header/2D template bounds checks, and self-referential `RooLinTransBinning` chains.
- Workspaces: deeply nested function and PDF chains now fail cleanly beyond 1000 functions or 500 PDFs (compiling
  large graphs on a dedicated 16 MiB scoped stack so 2 MiB worker threads never overflow), and diamond function DAGs
  compile in linear rather than exponential time.

Invalid inputs that previously produced silent wrong or NaN likelihoods are now rejected:

- Duplicate channel names in a datacard `bin` line; NaN or infinite `Up`/`Down` templates and MC errors; NaN or infinite
  physics-model options and couplings; infinite migration-matrix yields; `krylov-fit --fix r=nan`; unparseable HS3
  functions; ROOT columns with NaN, infinity, or out-of-range category indices; horizontal morphs with mismatched
  templates or binning.
- L-BFGS-B no longer reports convergence on non-finite initial or mid-loop gradients; Newton backtracking halves steps
  that evaluate to non-finite NLL; Krylov fits guard `self.edm` against NaN predicted decreases; profile intervals around
  a best fit with infinite NLL return an error.

### Changed

- Split large files by responsibility (`src/likelihood/`, `src/fit/`, `src/pdfs/`, `src/toys/`, `src/multidim/`,
  `src/workspace/compile/`, ...). All public module paths and symbols remain unchanged.
- Toy ensembles that require all toys to succeed now deterministically report the first failing toy regardless of thread
  scheduling.
- Added `tests/hostile/`, a dedicated adversarial integration test target covering malformed cards, zero/negative rates,
  extreme asymmetries, empty `autoMCStats` bins, cyclic formulas, non-finite histograms, and corrupt ROOT/TOML/HS3/pyhf
  inputs.

### Performance

Measured against 2.3.0 with `bench_scale` (best of 25 runs, same machine) and as retired instructions on analysis cards:

| | 2.3.0 | 2.3.1 |
|---|---:|---:|
| `scale_500bin`: load | 7.5 ms | 5.5 ms |
| `scale_500bin`: fit | 11.4 ms | 10.4 ms |
| `scale_500bin`: NLL and gradient | 63 µs | 53 µs |
| `scale_500bin`: `AsymptoticLimits` | 82 ms | 69 ms |
| `scale_500bin`: `HybridNew`, 10 toys | 112 ms | 98 ms |
| analysis cards: `HybridNew` | 1 | 0.38 |
| analysis cards: `MarkovChainMC` | 1 | 0.55 |
| analysis cards: grids, limits and impacts | 1 | 0.65 to 0.75 |
| small cards: `BayesianSimple` | 1 | 0.32 |

---

## [2.3.0] - 2026-12-20

### Added

- **Linear yield uncertainties are checked against parameter draws (`diagnostics`):** with `--toys 0` (the default) the post-fit yield uncertainties are propagated linearly (`J C Jᵀ`), which is not what Combine's `FitDiagnostics --saveWithUncertainties` writes: that is the RMS of each yield about its fitted value over draws of the fit covariance. The two differ wherever a yield is not linear in the parameters over their uncertainties, e.g. a fake-rate `rateParam` known to 20–40% and almost fully anti-correlated with a lepton-efficiency `lnN` (linear 5–28% below Combine in the median bin of such control-region fits, up to 60% in single bins). `fit_diagnostics_profiled` now repeats the propagation with `LINEARITY_CHECK_DRAWS = 1000` draws for `fit_b` and `fit_s`, compares every bin total (`LinearityCheck`), and when one bin differs by more than 12% (`LINEARITY_BIN_TOLERANCE`) or the median bin by more than 4% (`LINEARITY_MEDIAN_TOLERANCE`) pushes a warning into that fit's `warnings`, logs it, and prints it on stderr. Opt out with `ProfileDiagnosticsOptions::linearity_check = false` / `--no-linearity-check`.
- **`diagnostics.json` records how its yield uncertainties were made:** new top-level `yield_uncertainty` object (`method`: `"linear"` or `"toys"`, `toys`, `seed`, and `linearity_check` with the numbers of the check per fit); new `Diagnostics::{uncertainty_toys, uncertainty_seed, linearity_b, linearity_s}`.
- `tests/linear_uncertainty_guard.rs`: covers nonlinear anti-correlated `rateParam × lnN` flagging (and exact RMS closure), near-linear models with and without active `autoMCStats` BB-lite + `--robust-hesse`, pinned-zero `data = 0` `autoMCStats` bins, bound-held parameters, singular covariance, empty fits, non-finite draw handling, `combine -M FitDiagnostics` CLI behavior, and `diagnostics.json` schema invariants.

### Changed

- `docs/CLI_REFERENCE.md`, `docs/MIGRATION_FROM_COMBINE.md`: the equivalent of `--saveWithUncertainties` is `diagnostics --toys N`, not plain `diagnostics`.

### Fixed

- **`combine -M FitDiagnostics` and `hep-combine pulls` skip the native linearity check:** `combine -M FitDiagnostics` without `--saveWithUncertainties` writes zero shape uncertainties (and never writes `diagnostics.json`), and `pulls` discards yields; both now pass `linearity_check: false` so they avoid 2,000 wasted draws and never emit a native `--toys 2000` warning on stderr.
- **`LinearityCheck::compare` numerical hardening:** excludes pinned-zero `autoMCStats` (`data = 0`) and roundoff-zero bins (`value <= 1e-12` or `lin <= 1e-12 * value`) instead of dividing by `~1e-16` noise, seeds `worst_bin` with a real bin name when all relative differences are `0.0`, and fails `adequate` (counting `n_bins_over` and warning without emitting `null` JSON fields) if any comparable bin produces a non-finite draw-based uncertainty.

### Performance

- **Toy yield propagation & linearity check (`yields_detailed`):** eliminates duplicate `Model::cell_coeffs` evaluation per toy (`cell_yields_from_coeffs`), skips `mc_error` / BB-lite draws when the card has no `autoMCStats`, hoists per-toy scratch buffers inside each `RUN = 64` chunk, transposes BB-lite `slopes` to contiguous per-bin rows, caps parallel in-flight memory to `32` chunks (`2,048` toys) regardless of `--toys N`, and runs the 1,000-draw linearity check via an internal `bin_totals_only` fast path (skipping per-cell and `O(n_bins²)` channel `total_covariance` work) — all bit-for-bit identical to full toy propagation.

---

## [2.2.0] - 2026-12-19

### Changed

- **`--robust-hesse` / `--robustHesse 1` with `autoMCStats`: the Hessian is over Combine's parameters.** Combine profiles each bin's Barlow–Beeston-lite parameter in closed form while it minimises and switches that off once the fit is done (`CascadeMinimizer`), so its `RobustHesse` finds those parameters among the floating ones (`>> Found N floating parameters` counts them) and steps each with everything else held. `robust_hesse::apply` stepped only the fitted parameters, over a likelihood profiled in the per-bin ones: the same on a parabola, different elsewhere, because the profiled likelihood reaches a rise of 0.1 further out and the finite differences average the curvature over another range. On a 148-bin control-region card with two almost degenerate scale factors (correlation −0.976) that was 4% in their errors (`0.806` / `0.924` against Combine's `0.772` / `0.887`); a profile-likelihood scan had shown both tools to hold the same likelihood to `3e-5`. `apply` now steps the fitted parameters and every active, unfrozen, unmasked bin's parameter (first step 1, bounds from `Model::bb_effective_bounds`, matching Combine's default `OPTIMIZE_BOUNDS=1` unbounded or `[-7, 7]` under `OPTIMIZE_BOUNDS=0`) and reports the fitted parameters' block of the inverse. Cards without `autoMCStats` are unchanged to the bit; `McStatModel::GammaBbLite`, which is not Combine's model, keeps its parameters profiled.
  - *Exact per-bin additive decomposition & Schur fast path.* Because `NLL(θ, x) = C(θ) + ∑_j l_j(V_j(θ), T_j(θ), x_j)` is strictly additive across bins, `apply` reuses thread-local `NllScratch` for the `O(n²)` fitted-parameter evaluations (zero `Model` clones), captures each kept bin's `(V_j, T_j)` during the fitted single-parameter pass, and evaluates every per-bin stencil, diagonal, and fitted-bin mixed derivative via `O(1)` scalar per-bin terms (two bins' parameters share no term of the likelihood, so their off-diagonal block is identically zero). When a rigorous lower bound on `λ_min(H)` guarantees zero eigenvalue pruning, the fitted inverse block is computed directly as the Schur-complement inverse `(A - B D⁻¹ Bᵀ)⁻¹`; otherwise the full `(n + bins) × (n + bins)` matrix is assembled and pruned with Combine's 20-step eigenvector loop.

- **Checked against Combine `v10.3.1` on LPC** (built with the Rust 1.98 toolchain on cvmfs; ten control-region cards of 148 to 1,080 bins, six of them with `autoMCStats`, plus the ill-conditioned 192-bin `CR_sub_Comb_3L4L_SB__mcstats_on` card; Combine's default-strategy fit of nine whole cards and `3L4L_SB`).
  - *Same start, same answer.* On the 148-bin card above, started at Combine's fitted point with Combine's first steps (both read from `combine -v 2`), `apply` ends each of the 200 stencils where Combine does and gives Combine's Hessian to `2.5e-8` and all 200 errors to `1.3e-6`. On a 156-bin card (`CR_sub_Run2_2L0SJ_SB`, 208 parameters) the same: 208 of 208 stencils, the Hessian to `3.3e-8`, the errors to `2.7e-7`.
  - *From this crate's own fit*, on that card: `0.779` / `0.895` for the pair (+0.9% against Combine; `0.806` / `0.924`, +4.4% / +4.1%, before), the largest difference of a fitted parameter's error 1.40% (0.39% rms; 4.40% and 0.86% before), and post-fit yield errors from 20,000 toys within 0.47% of Combine's propagated fit in the median bin and 1.27% at the 95th percentile (0.95% and 3.29% before).
  - *Ill-conditioned card with active bound & pinned-zero kink (`CR_sub_Comb_3L4L_SB__mcstats_on`).* Reduces `Run3_scale_fake_LF_electron`'s error discrepancy against Combine from `+132.6%` (2.0.1 profiled BB-lite) to `-0.71%` (`0.5207` vs `0.5245`), drops the bound parameter `Run3_scale_fake_HF_electron = 0.01 ± 0`, and brings all 75 floating parameters within `1.34%` of Combine in `2 s` (4 threads, `12,191` full NLL evaluations).
  - *What is left is the start, not the algorithm.* A stencil may end anywhere between an NLL rise of 0.095 and 0.105, and the first step decides where: Combine's first steps are Minuit's errors (8% below to 23% above its own robust ones on that card, whose log has `Error when calculating Hessian`), this crate's are the exact local ones, and scaling them by 0.9–1.1 moves single errors by up to 2.2%. Combine's fit also stops `4.7e-5` in NLL above this crate's minimum, which is 0.9% and 0.8% in the pair. The Hessian is that badly conditioned (condition number `2e4` once scaled, among the fitted parameters, with or without the per-bin ones): moving every element by `1e-5` of itself moves the errors by 0.2% rms and up to 0.7%. Combine's own strategy-0 and default-strategy fits of the card are 3.5% apart in one error. On the 156-bin card the difference from Combine (1.0%) is the first steps alone: with Combine's, from this crate's own fitted point, it is 0.11%.
  - *The other cards.* Without `autoMCStats` (four cards) the code is unchanged, and the errors agree with release 2.0.1 to `0.005%` (`0` against `2.1.1`). With it, the errors of the fitted parameters are within 1.02%, 0.27%, 0.45% and 1.14% of Combine's (two 156-bin and two 540-bin cards), where the profiled stencils had been within 0.22%, 0.21%, 0.16% and 0.71%: the change removes the 4% (and 133%) cases and puts every card at the ~1% that the conditioning allows. The post-fit yield errors, from 20,000 toys against Combine's propagated fit, are closer or equal on all five: 0.43–0.78% in the median bin and 1.27–1.69% at the 95th percentile (0.49–0.95% and 1.45–3.29% before), where the toys alone leave 0.48% and 1.4%.
  - *Without `--robust-hesse`* (release 2.0.1, the same nine cards) the errors are 0.3–1.6% from Combine's, and 0.6–0.7% on the two 540-bin cards without `autoMCStats`, where the robust Hessian is within 0.07%: the plain Hessian is not a substitute. Its toy yield errors pass the same check (0.45–0.57% and 1.19–1.89%).
  - *Cost*, the whole `diagnostics` fit on four threads (matching the brute-force full-space Hessian to `7e-11`–`3e-9`): `1 s` on 148 bins (`3 s` before decomposition), `2 s` and `2 s` on the two 540-bin cards (`34 s` and `21 s` before), and `8 s` on 1,080 bins with 88 fitted parameters (`191 s` before; `19 s` in 2.0.1). On one thread: `6 s`, `4 s`, and `21 s` on those three (`190 s`, `49 s`, and `888 s` before). On the 1,080-bin card the robust Hessian takes `16,622` full NLL evaluations (instead of `412,159` without decomposition).
  - *The first step of a bin's parameter.* Combine starts from the parameter's error in its last fit (0.88–1.00 on that card), this crate from 1; the fitted parameters' errors differ by `2e-6` between the two.

### Added

- `robust_hesse::robust_hesse_with_separate_pairs`: Combine's algorithm for a likelihood in which named pairs of parameters share no term.
- `tests/robust_hesse_full_space.rs`: 11 tests covering `apply` against the explicit full-space likelihood (including S+B free and at-bound, mixed-threshold `autoMCStats`, high-pull `OPTIMIZE_BOUNDS` unbounded vs `[-7, 7]`, zero-MC-error nonzero-`gobs` centering, pinned-zero + negative-eigenvalue dense-fallback pruning, `O(n_fitted²)` scaling, and a stored CMS Combine `v10.3.1` reference regression).

### Fixed

- **`Model::bb_effective_bounds` in `robust_hesse::apply`:** Respects Combine's default `OPTIMIZE_BOUNDS=1` unbounded per-bin BB-lite parameters (and `[-7, 7]` under `OPTIMIZE_BOUNDS=0` / explicit `bb_bounds`) instead of clamping per-bin stencils to `±7`.
- **`Model::bb_bin_sensitivity_with_data` for zero MC error with non-zero global observable:** Returns `x = g.clamp(lo, hi)` and `cond_var = 1` (when unpinned) instead of `x = 0` when `tj <= 0` under `GaussianBbLite`.
- **`FitDiagnostics` toy loop:** Removed a dead `robust_hesse::apply` call on the background-only toy fit (`fb`) in `run_fit_diagnostics_toys` whose covariance and errors were never read.

---

## [2.1.1] - 2026-12-18

### Fixed

- **Post-fit Asimov precision parity across Linux x86_64 and macOS arm64:** `Model::generate_asimov_at_typed` and `expected_significance_postfit_asimov_with_mode_typed` (`src/likelihood.rs`) now use `fit()` (with `minimize_typed` fallback and `> 400`-parameter guard) matching `stats::asimov_fitted` and `SharedBackgroundCache::build` (`EDM ~ 1e-25` vs `~1e-8`), tightening `signal_grid` vs. `AsymptoticLimits` expected-limit parity on `scale_500bin` from `1.75e-6` (Linux x86_64) to `1.1e-9` and further accelerating `AsymptoticLimits`.
- **`SharedBackgroundCache::build` `LnnGroups` consistency:** Automatically rebuilds `lnn_groups` on the cloned base model when `Model::structure_mut()` invalidated it before `run_signal_grid`.

---

## [2.1.0] - 2026-12-18

### Added

- **Portable exact HS3 `v0.2` export & live `pyhs3` interoperability (`PROP-05`):**
  - Default `Hs3ExportProfile::PortableExact` (`model_to_hs3`, `api::export_hs3`, `api::export_hs3_with_profile`, `Model.export_hs3`, `Model.export_hs3_with_warnings`) produces normative HS3 `v0.2` JSON verified live against both `pyhs3 0.4.2` and `pyhs3 HEAD` (JAX `x64`, `max |ΔNLL| ≤ 7.6e-12` across asymmetric `lnN`, shape morphing, negative shape pulls, and 160-γ `autoMCStats`, with finite `jax.grad` and `jax.hessian` at knots `θ = -0.5, 0, +0.5`) as well as live ROOT `RooJSONFactoryWSTool` (`|ΔNLL| = 0.0`).
  - Encodes asymmetric `lnN` via signature-grouped, branch-free quintic smoothstep `generic_function` (`normfactor` / `shapefactor`) + explicit `gaussian_dist` constraints, Gaussian `autoMCStats` via `barlow_beeston_method: "full"` per-sample γ + nominal/zero-nominal `{proc}__shape` twin split for shape-morphed MC-stat processes, and bifurcated `param` constraints via branch-free `generic_dist`.
  - Quarantines all Combine round-trip metadata under `misc.hep_combine` guarded by a FIPS 180-4 `normative_sha256` digest of canonical normative JSON (with automatic normative-only import fallback on tamper/edit), emits named variables and `pow(x, y)` (no `@k`, `^`, `?:`, or scientific-notation literals that trip ROOT's formula parser), and keeps the strict `hs3_version: "0.2"` gate (rejecting `"0.3"`). Also provides `Hs3ExportProfile::CompactApprox` (with explicit approximation warning) and `Hs3ExportProfile::LegacyInline` for transition.
  - Added `api::load_binned_hs3` and `api::load_binned_hs3_json` (Rust) plus `Model.load_hs3`, `Model.from_hs3_json`, `hep_combine.load_binned_hs3`, `hep_combine.load_binned_hs3_json`, and `Workspace.export_hs3_json(profile=...)` (Python).
  - Added HS3 `v0.2` import support for `product`, `sum`, `interpolation`, `lognormal_dist` auxiliary constraints, optional `analyses`, and `pyhs3` `CMS::` aliases (`CMS::process_normalization`, `CMS::asympow`, `CMS::fastverticalinterphistpdf2`, `CMS::FastVerticalInterpHistPdf2D2`, `CMS::ggZZ_background_dist`, `CMS::qqZZ_background_dist`, `crystalball_doublesided_dist`).
- **Kink-safe Hessian contract & diagnostics (`PROP-03`):**
  - Added `HessianMethod` (`FdStraddle` / `Exact`), `KinkKind`, `KinkSite`, `Model::kink_report`, and `Model::kink_report_with_data` covering bifurcated constraints, BB-lite clamps and zero-count pin boundaries, `SumClamped` floors, exotic constraint boundaries, template `1e-9` clamp floors, and active parameter bounds.
  - Added additive `hessian_method` and `kink_sites` fields to `FitResult` and `api::FitSummary` (plus `FitResult.hessian_method`, `FitResult.kink_sites`, and `Model.kink_report(...)` in Python). Reported covariances strictly remain `HessianMethod::FdStraddle` (never one-sided exact Hessians at kinks), and interior likelihood kinks within the FD step (`1e-5`) emit a diagnostic warning in `FitResult::warnings`.
- **Kernel & expression scratch APIs (`PROP-02`, `PROP-04`, `PROP-07`):**
  - Added `LnnGroups` (`Model::lnn_groups`, `Model::rebuild_lnn_groups`), `DualScratch` (`Model::new_dual_scratch`, `Model::eval_dual_with_scratch`, `Model::eval_dual_with_data`, `Model::eval_dual_with_data_and_scratch`), `krylov::exact_hessian_with_data`, and `formula::ExprScratch` / `Expr::eval_grad_into`.

### Performance

- **Two-phase minimization (`PROP-01`):** `fit_with` runs coarse offset-shifted Phase-1 L-BFGS-B (`ftol = 1e-7`, `max_iterations = 30`, keeping `FitResult::nll` strictly raw unshifted) followed by guarded exact-Hessian Newton polishing and final straddling FD covariance + consistent EDM recomputation (with clean full-budget fallback). Cuts `scale_500bin` `fit()` from `36.0 ms → 10.8 ms` (`3.3×`) and a 1,786-bin / 97-param CMS SUSY card (`card1`) from `1,055 ms → 207 ms` (`5.1×`) while reaching tighter NLL and EDM.
- **`lnN` signature-group compression (`PROP-02`):** Compresses cells sharing identical canonical `(col, log_hi, log_lo)` signatures across all 4 binned evaluation paths (`eval_yield_forward_into`, `yield_reverse_pass_into`, `eval_nll_only_with_data`, `cell_coeffs`), cutting `scale_500bin` `nll_and_grad` from `124.6 µs → 63.1 µs` (`2.0×`) and `card1` from `1,701 µs → 883 µs` (`1.9×`) with bitwise-identical forward NLL and automatic invalidation on `Model::structure_mut()`.
- **Warm `Metric` + `fit::minimize` in Minos & tracked-error grids (`PROP-06`):** `PoiProfile::at` / `FitDiagnostics` reuse a single warm `Metric::from_model` + `fit::minimize` (speeding up `scale_500bin` `FitDiagnostics` Minos `14.5×`, `715 ms → 49.5 ms`, and `card1` `pulls` `9.6×`, `12.4 s → 1.3 s`); `MultiDimFit` with `track_errors` runs `hesse_typed` once on the winning start.
- **Unbinned `ParamRef` hoisting, zero-alloc `Expr` gradients & 10-core scaling (`PROP-04`):** Hoists compound non-observable `ParamRef`s in `PreparedPdf`, eliminates per-event `Vec` allocations via `Expr::eval_grad_into`, and switches unbinned parallel evaluation to deterministic thread-count-independent chunking with cache-line-aligned `rayon::map_init` worker scratch — cutting 1M-event Gaussian+Exp `nll_and_grad` on 10 cores from `27.1 ms → 3.95 ms` (`6.9×`, direct) and `44.4 ms → 4.79 ms` (`9.3×`, formula-derived; `9.5×` single-thread) while remaining 100% bitwise reproducible across thread counts.
- **Optimizer & HVP scratch reuse (`PROP-07`):** Eliminated per-eval scratch churn across `fit.rs`, `krylov.rs` (`exact_hessian*` via `rayon::map_init`), `Metric::from_model`, `signal_grid.rs`, and `toys::test_stats`.

### Fixed

- **HS3 P0 import bug:** Stopped silently substituting `"1"` for missing or non-`generic_function` HS3 `functions` entries; unsupported/malformed functions now return a hard error.
- **`ParamRef::uses_obs()` soundness:** `ParamRef::PdfIntegralRatio` now recursively checks whether its wrapped PDF depends on conditioning observables instead of unconditionally returning `false`.
- **Residual FD cleanup (`PROP-03`):** Replaced finite-difference BB-lite Jacobians in `postfit_shapes.rs` with the exact chain rule (`bb_bin_sensitivity` + `sparse_yield_jacobian` into both `dnu_b/dtheta` and `dt_b/dtheta`, `< 1e-10` vs FD), replaced FD yield Jacobians in `bayesian::jeffreys_fisher_info` and `ccc`, and corrected stale `"exact"` doc comments over FD paths.

---

## [2.0.1] - 2026-12-10

### Changed

- **Cross-platform CI & MCMC test stabilization:** Increased HMC/MH sample budgets in Linux x86_64 / macOS arm64 integration tests (`tests/wave1a_toys.rs`, `tests/wave4_cli.rs`, `tests/wave4_tier4.rs`) and relaxed wall-clock timing thresholds in shared-runner performance tests (`tests/wave2_perf_pdfs.rs`, `tests/wave3a_arch_model.rs`, `tests/wave5_rnd_signal_grid.rs`) so both CERN GitLab CI and GitHub Actions (Linux x86_64/aarch64 & macOS universal2 Python `abi3` wheels + sdist) pass cleanly.
- Library, CLI, and Python API behavior is identical to `2.0.0`.

---

## [2.0.0] - 2026-12-10

### Breaking Changes (v2.0.0)

- **Declared SemVer stability boundary:** Only `hep_combine::api`, `hep_combine::error`, and the crate-root re-exports (`load`, `fit`, `find_minima`, `read`, `Datacard`, `DatacardError`, `FitResult`, `Minimum`, `Model`, `print`, `quiet`) are SemVer-stable. Internal engine modules are marked `#[doc(hidden)]` and third-party dependency types (`hep_root`, `regex`) are removed from stable public signatures.
- **`#[non_exhaustive]` on public enums and extensible structs:** Added `#[non_exhaustive]` across `EngineError`, `hep_combine::api` enums (`ModelRef`, `ApiLimitRule`, `ApiEnvelopeStrategy`, `ApiGofAlgorithm`, `ApiToyMode`, `ApiTestStat`), Wave-5 / signal-grid / differentiable / asymptotic-validity option and result types (`SignalRates`, `SignalPointSpec`, `SignalGridOptions`, `SignalGridPointResult`, `SignalGridResult`, `AsymptoticRegime`, `AsymptoticValidityOptions`, `AsymptoticValidityScore`, `ExpectedSignificanceSensitivity`, `FitSensitivity`), `FitResult`, `HypoTestPoint`, `HybridNewOptions`, `ImportanceSamplingConfig`, `MultiDimOptions`, `LimitsOptions`, `SignificanceOptions`, `ModelAveragingMethod`, `ParameterPrior`, and `BiasStudyConfig`.
- **Typed `EngineResult<T>` on crate-root kernel APIs & removal of panicking/stringly-typed entry points:**
  - Promoted `hep_combine::load`, `hep_combine::fit`, `hep_combine::find_minima`, `Model::new`, `Model::build`, `stats::asimov_fitted`, `stats::asimov_background`, and `stats::Profile::new` to return typed `EngineResult<T>` (`Result<T, EngineError>`) instead of `Result<_, String>` or panicking.
  - Changed `Model::index` to return `Option<usize>` (instead of panicking on unknown names) and `Model::with_value` to return `EngineResult<Vec<f64>>`.
  - Removed `Model::with_poi_bounds` (use `Model::try_with_poi_bounds`) and removed `impl DerefMut for Model` (use explicit `Model::structure_mut()` so clones cannot silently deep-copy `Arc<ModelStructure>`).
  - Removed `From<String>` and `From<&str>` for `CombineError`, and restricted `CombineError::classify` to `pub(crate)` so structured error kinds never depend on nuisance names interpolated into error messages.
- **Python bindings (`bindings/python/`):**
  - Made all optional arguments after the first positional argument keyword-only across the Python API.
  - Unified `significance` / `api_significance` argument ordering across `Model`, `Workspace`, and module-level helpers.
  - Dropped legacy `Py*` aliases (`PyModel`, `PyFitResult`, `PyWorkspace`) from `__all__`.
- **Discrete model-averaging separation:** Separated CMS Combine's `PVAL` penalized profile-NLL scheme (`c = 0.5`, `ModelAveragingMethod::PenalizedProfile`) from true Akaike Information Criterion weights (`c = 1.0`, `ModelAveragingMethod::Aic`), and renamed `DiscreteFitResult::aic_weights` / `aic_free_energy` to `penalized_weights` / `penalized_free_energy`.
- **Physics-model Combine default alignment:**
  - `K1`/`K2` (`c5`/`c7`) now automatically enable a floating `kappa_mu` when the datacard contains an `hmm` ($H \to \mu\mu$) signal process (matching Combine's `LHCHCGModels.py` `promote_hmm = True`), instead of tying $H \to \mu\mu$ to `kappa_tau` by default.
  - `STXSModels:stage0` now defaults to CMS Combine's `StageZero(denominator="WW")` ratio parameterization (`mu_XS_<P>_x_BR_WW`, `mu_BR_<D>_r_BR_WW`); the per-production-mode `r_*` signal-strength model moved to `STXSModels:stage0PerProc`.
- **ROOT I/O dependency upgrade:** Upgraded `hep-root` from `0.4` to `0.8.0` (updating `ruzstd` to `0.9.1`, clearing `RUSTSEC-2026-0344`).

### Performance (Wave 2)

- **10–85× end-to-end speedups on `examples/scale_500bin/card.txt`** (500 bins / 545 parameters, Apple Silicon, vs pre-Wave-2 `v1.2.2`): global ML fit in **42.2 ms**, `AsymptoticLimits` in **0.23 s** wall (down from `2.40 s`), parallel 44-nuisance `impacts` in **0.27 s** wall (down from `23.1 s`), 50-point 1D `MultiDimFit` grid in **112.4 ms**, and 500-toy `HybridNew` in **2.11 s**.
- Added Hessian-preconditioned active-set L-BFGS-B, value-only `Model::nll()` (**2.38×** faster than `nll_and_grad()`), covariance-free `fit::minimize` with shared exact HVP `Metric`, conditional multi-start retries, parallelized `impacts`, parallel `MultiDimFit` continuation, parallel discrete envelopes, hoisted BB-lite and 2-fit per-toy loops, `PreparedPdf` / Chebyshev Landau / analytic FFT convolution, and analytic Hessians for `SLv1`/`SLv2`.

### Architecture (Wave 3)

- Split `Model` into copy-on-write `Arc<ModelStructure>` plus lightweight overlays (`DataOverlay`) and reusable evaluation scratch buffers.
- Unified yield and Barlow–Beeston-lite evaluation into a generic `YieldScalar` kernel shared across value, analytic gradient, forward-over-reverse dual-number HVP, and exact `GammaBbLite` closure + analytic Jacobian.
- Added schema-driven declarative workspace compilation, a unified HS3 `v0.2` registry with live `ROOT 6.34` `RooJSONFactoryWSTool` bidirectional round-trip tests, a single authoritative `COMMANDS` CLI registry, and typed `EngineError` propagation throughout the core engine.

### Combine Parity (Wave 4 & RC2 Hardening)

- **Binary `RooWorkspace` & analytic PDFs:** Decoded and live-verified against CMS Combine `v10.3.1` (`ROOT 6.34.10`): 1D `FastVerticalInterpHistPdf2` (including unequal-bin `text2workspace.py` `optimizeTemplateBins` layouts with and without `autoMCStats`), binary `CMSHistSum`, `VerticalInterpPdf` (`_quadraticAlgo` `-1`/`0`/`1`/`2`), `CMSHistFunc` horizontal morphing (with horizontal-before-vertical ordering and midpoint tie parity), `RooMultiVarGaussian`, nested `RooMultiPdf`, `RooHistPdf` `intOrder >= 2`, analytic PDFs (`Lognormal`, `Novosibirsk`, `Johnson`, `ExpPdf`, `PowerLawPdf`), and named/disjoint sideband `fit_ranges`.
- **Physics models:** Added LHC Higgs XS WG YR4 `[120, 130]` GeV cross-section/BR splines, `BRU` theory nuisances, `HiggsWidth`, `STXSModels` (`stage0`, `stage0ZZ`, `stage0PerProc`, `stage1_2`), `TrilinearCouplingModels`, `floatingHiggsMass`/`BR`/`XSBR`, `K1`/`K2` `kappa_mu` auto-detection, and `HHModel` (ggF 3-sample / VBF 6-sample quadratic coupling-interference algebra per `(channel, final_state)` group without external CMS HH NNLO k-factor / $\kappa$-BR / single-H corrections).
- **Toys, Combine CLI & diagnostics:** Added `-t N` toy loops across `FitDiagnostics`, `AsymptoticLimits`, `Significance`, `MultiDimFit`, and `GoodnessOfFit` (including `--toysFile` replay), Combine ROOT toys/grid I/O (`--toysFile`, `--readHybridResults`), `FitDiagnostics` non-finite `--rMin` bracketing, multi-POI and `--approx profile|hesse|robust|linear-exact|linear-newton` `impacts`, `--profile-nuisances`, `--combine-bug-compat`, `--robustHesseSave`/`Load` JSON snapshots (`FitDiagnostics`), post-fit Asimov significance, and scale-invariant EDM stationarity across `fit::minimize` and flat-valley fits.
- **Datacard exotic constraints:** Wired `gmM`, `trG`, `unif`, `dFD`, and `dFD2` end-to-end into datacard parsing, `Model`, post-fit Asimov datasets, frequentist toys, Krylov directional decomposition, and snapshots via Combine's `<name>_In` global observables (and removed them from `validate`'s unsupported list).

### Beyond-Combine R&D (Wave 5 & RC2 Hardening)

- **Shared-background `signal-grid`:** Added `hep-combine signal-grid`, `hep_combine::api::signal_grid`, and Python `signal_grid` / `Model.signal_grid` for rapid multi-mass / multi-signal hypothesis scans reusing a cached background-only fit, Asimov dataset, and factored Hessian, with bimodal-safe global S+B minimization, clean `None` bound/singular `r_err`, and fail-closed structural invariance checks.
- **Exact second-order & implicit differentiation:** Added exact dual-number full Hessian & HVP, `LinearNewton` impacts, lower-envelope-checked predictor-corrector tangent continuation scans (`multidim::multi_dim_fit_tangent`), and adjoint implicit differentiation (`expected_significance_gradient` for $\partial Z_0 / \partial(\text{yield})$ and `fit_poi_gradient` for $\partial\hat{r} / \partial(\text{yield}, n_{\text{obs}})$).
- **Asymptotic validity, audited toys & rigorous discrete profiling:** Added `AsymptoticValidityScore` (`assess_asymptotic_validity`), audited CRN and weighted importance-sampling `HybridNew` grids (preserving `w_sb`/`w_b` weights across JSON/ROOT I/O, `recompute_at_q`, `expected_metric`, and `merge_grids`, with deadlock-free metric hoisting), box-integrated Laplace Hessian-determinant model averaging (`ModelAveragingMethod::LaplaceEvidence` with truncated Gaussian box mass and active-bound/flat-direction diagnostics), envelope-based `bias-study` (retaining bound-hitting toys in coverage and reporting 3-valued `Pass`/`Inconclusive`/`Fail` verdicts), and audited Branch-and-Bound discrete profiling (`discrete::fit_discrete_bnb_audited`).

---

## [1.2.2] - 2026-12-04

- Packaged PyO3 `abi3` Python bindings for PyPI with tests and release workflow.
- Prefixed default Combine-mode ROOT outputs as `hepCombine*.root` and `hepFitDiagnostics*.root` (opt-in `--combine-filenames` for `higgsCombine*.root` / `fitDiagnostics*.root`).
- Added self-contained synthetic benchmark datacards (`examples/quick_demo/` and `examples/scale_500bin/`).
- Added explicit unofficial R&D disclaimer, v10.3.1 validation parity summary, and stabilized cross-platform HMC/MH quantile tests.

## [1.2.1] - 2026-12-04

- Condensed crates.io `README.md` and added comprehensive guides under `docs/` (`CLI_REFERENCE.md`, `EXAMPLES.md`, `STATISTICAL_METHODS.md`, `MIGRATION_FROM_COMBINE.md`, `VALIDATION_AND_BENCHMARKS.md`).

## [1.2.0] - 2026-12-03

- Renamed crate, CLI binary, Python bindings, and docs from `combine-fit` to `hep-combine`.
- Introduced structured `CombineError`, FIPS 180-4 SHA-256 `RunProvenance`, `hep_combine::api` serialization facade, decomposed `combine_cli` submodule tree, `GammaBbLite`, CRN/IS `HybridNew` prototypes, `RooFFTConvPdf`, `FastVerticalInterpHistPdf2D`, `RooModZPdf`, `RooSumTwoExpPdf`, and Round 2 audit closure.

## [1.1.0] - 2026-12-03

- Unified statistical inference behind `Likelihood` and `ProfileableLikelihood` traits.
- Added centralized `--quirks strict|safe|list` compatibility registry, table-driven Boost `program_options` parser, CMS `RooWorkspace` C++ class coverage, $O(MB)$ reverse-mode morph adjoint, regenerable live Combine oracle tier, and static musl packaging.

## [1.0.1] - 2026-12-03

- Zero-feature hardening and trust release across BB-lite pinned gradients/HVP, masked channels, parametric Asimov quadrature, discrete profiling B&B soundness, workspace parser bounds, and Combine CLI honesty.

## [1.0.0] - 2026-12-03

- First `1.0` superset release (previously published as `cardfit` through `0.3.0` and `combine-fit` through `0.3.2`): multi-POI fits, physics models, Tikhonov unfolding, ABCD, `HybridNew` / `FeldmanCousins` / Gross–Vitells LEE, parametric & `RooMultiPdf` workspaces, matrix-free Krylov HVP, RABBIT global impacts, HS3/`pyhf`, `SLv1`/`SLv2`, Bayesian/HMC, `ChannelCompatibilityCheck`, KS/AD GoF, offline HTML5 dashboard, and PyO3 Python bindings.
