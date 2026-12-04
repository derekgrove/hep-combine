# interop — workspace input hardening, HS3/pyhf, simplified likelihoods, Python bindings   (audit target b58cd41; track T5 of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)

Status: COMPLETE

`$R2` = `/private/tmp/claude-501/s/838206675021/scratchpad/r2`; `$D` = this bundle (`research/review/07_external_repro`).
Harnesses: `ext2_interop_fuzz_main.rs` + `ext2_interop_fuzz_Cargo.toml` (Round 1 `ext_b1a_fuzz.rs`, unchanged, built
as its own cargo project at `$R2/tracks/interop/fuzz` because it has a counting global allocator = `unsafe`; it
compiled against b58cd41 with **no API adaptation**), `ext2_interop_nll.rs` (= `$R2/cf/examples/interop_nll.rs`),
`ext2_interop_pyhf_cmp.py`.

## 1. Part A verdicts
| ID | verdict | level | old (8c8e2ba) | new (b58cd41) | what was stressed |
|---|---|---|---|---|---|
| **EXT-06 overall** | **PARTIAL** | RUN | 552 requests ≥512 MiB (36 in L3) + 6 capacity-overflow panics | combine-fit's own decoder: 0 in 349,507 L3 + 271,703 ROOT-5 inline-tree mutants; hep-root: 136 in 280,234 L1 mutants, unchanged (0.4.0) | R1 replays + fresh 15-min smoke |
| EXT-06 (combine-fit sites) | VERIFIED | RUN | `_nbins` mutant: 17,179,869,184-byte request (abort) | `Err(RooUniformBinning::_nbins: count 2147483647 exceeds maximum allowed limit 1000000)`, largest single alloc 4,168 B, 214 µs | R1 replays |
| EXT-19 | VERIFIED | RUN | silent heuristic PDF/dataset choice | `warning: workspace 'w' has no ModelConfig; heuristically selected PDF 'bkg' and dataset 'data_obs'` (stderr only; heuristic still picks a component) | ws_N1.root |
| REV-ARCH-05 | VERIFIED | RUN | wildcard k=10: 11.27 s; formula depth 3,319: stack-overflow abort | 0.00 s; depth 3,125…10^6: clean `formula nesting depth exceeded maximum limit (256)` | depths up to 10^6 |
| EXT-06 (hep-root sites) | **NOT-FIXED** | RUN | 3.19 / 4.28 / 2.15 / 2.15 GB requests; 2 slice panics | identical: 3,194,877,869 / 4,278,202,393 / 2,147,483,647 / 2,147,483,647-byte requests; `tree.rs:314` and `bulk.rs:99` panics (contained) | R1 replays; `hep-root` still 0.4.0 in `Cargo.lock` |

## 2. New findings

### interop-1 (P1) — every datacard exported with `hs3 --to-pyhf` is rejected by real pyhf
- `src/hs3.rs:118-124` (`bound_to_json` writes `null` for an infinite bound), used at `:3473` for measurement `bounds`.
  A datacard loaded by `combine_fit::load` has POI bounds `[0, +inf)`, so the POI entry is always
  `"bounds": [[0.0, null]]`. pyhf's schema requires numbers.
- Repro: `combine-fit hs3 $D/interop_inputs/cards/c1_count.txt --to-pyhf c1.json; python -c "import pyhf,json; pyhf.Workspace(json.load(open('c1.json')))"`
  → `pyhf.exceptions.InvalidSpecification: None is not of type 'number'. Path: measurements[0].config.parameters[0].bounds[0][1]`.
  Output: `outputs/interop_pyhf_export_null_bound.txt`. Level PYHF.
- The crate's own round-trip test (`tests/wave4_hs3_sl_morph.rs:461-463`) re-imports with `import_pyhf_json`, which
  maps `null` back to ±inf, so it cannot see this.
- Fix: write a finite bound (Combine's default `r ∈ [0, 20]`, or the model's `r_max`), or omit `bounds`.
- All pyhf comparisons below replace `null` by ±50 in the JSON given to BOTH tools (`--poi-hi 50`).

### interop-2 (P1) — pyhf export silently changes the likelihood of asymmetric `lnN` (no warning, not documented)
- `src/hs3.rs:3314-3333` exports Combine's asymmetric `lnN` (interpolated in log κ with the smoothstep
  `src/model.rs:105-141`, |θ|<0.5) as pyhf `normsys`, which pyhf interpolates with code4 (polynomial in |α|<1).
  The functions differ inside |θ|<1; nothing is printed, README:45 advertises a "bidirectional" codec.
- Card `interop_inputs/cards/c2_asym.txt` (κ = 0.75/1.40 and 1.20/1.10 on bkg, 1.10 on sig). 2ΔNLL with the other
  parameters at nominal: `bhilo=-0.5`: pyhf 0.47807, combine-fit (card and imported JSON) 0.51133; `basym=+0.5`:
  0.75334 vs 0.76081. Profile in r: `r=0`: 0.40567 vs 0.37329.
- Downstream (asymptotic CLs, qtilde): observed limit pyhf 2.9085, combine-fit 2.9189, **Combine 2.9216**;
  median expected pyhf 2.4052, combine-fit 2.4566, **Combine 2.4609** (2.1 % gap pyhf vs Combine). Level PYHF + COMBINE.
- Symmetric `lnN` is fine: on `c1_count.txt` every 2ΔNLL agrees to < 1e-5 and observed/median limits agree to 1e-8.
- Fix: print a warning on export when any `lnN` is asymmetric (and for `histosys`, see below), and document it;
  there is no pyhf interpcode equal to Combine's `AsymPow`/smoothstep.

### interop-3 (P0 on the export path) — `rateParam` with a formula is silently dropped on pyhf export
- `src/hs3.rs:3270-3312` exports only `model.cell_rate_params` (plain rateParams); `model.formulas` /
  `yield_exprs` / `formula_constraints` are never read by `export_pyhf_json` (`:3181-3502`). No error, no warning.
- Card `interop_inputs/cards/s5_rateformula.txt` (`rA rateParam SR bkg 1`, `rB rateParam CR bkg (@0*@0) rA`): the
  exported CR `bkg` sample has **no** modifier for rB; rA no longer touches CR.
- Observed / median expected limit: Combine 1.4262 / 0.8906, combine-fit (card) 1.4283 / 0.8914,
  **pyhf on the export 1.6788 / 1.2209 (+18 % / +37 %)**; `combine-fit` re-importing its own export agrees with
  pyhf (1.6788), i.e. the round trip loses it too. Profile 2ΔNLL at rA=0.5: card 89.29, export 3.26.
  Outputs `outputs/interop_pyhf_s4s5.txt`, `live/interop/outputs/asymptotic_shapes.txt`. Level PYHF + COMBINE.
- Fix: `export_pyhf_json` must return `Err` when `!model.formulas.is_empty() || !model.yield_exprs.is_empty() ||
  !model.formula_constraints.is_empty()` (pyhf has no formula modifier). Same check needed in the HS3 exporter
  (not yet verified, see 4.4).

### interop-4 (P1) — `gmN` export writes Combine's event-count bounds/inits onto pyhf's γ (silently wrong model)
- `src/hs3.rs:3284-3298` maps a `gmN N α` to `shapesys` (correct: τ = N), but the measurement block
  (`:3455-3485`, `has_bounds` true for the gmN parameter) also writes the Combine parameter's bounds and init,
  which are in units of N: `{"name": "cr", "inits": [26.0], "bounds": [[3.489661, 93.162701]]}`. pyhf applies them
  to γ (nominal 1), so the background is forced ≥ 3.49× nominal.
- Card `c4_gmn_lnu.txt` (1 bin, obs 9, gmN 25 × 0.2): pyhf best fit `cr` = 3.48966 (on the bound), r = 0;
  observed limit **pyhf 1.577**, combine-fit (card) 3.295, **Combine 3.2977**. `outputs/interop_pyhf_c4_gmn_lnu.txt`.
- A gmN shared by two channels (`c3_gmn_lnu_param.txt`) is exported as two `shapesys` of the same name →
  pyhf `InvalidModel: Trying to add paramset shapesys/cr on bkg sample in B channel but other paramsets exist with
  the same name.` (`outputs/interop_pyhf_s2s3s6c3.txt`).
- Fix: skip Poisson (gmN / shapesys) parameters in the measurement block; refuse a gmN shared across channels or
  processes (pyhf cannot express it).

### interop-5 (P1) — `autoMCStats` Poisson-regime parameters: exported under one shared name (pyhf rejects) or dropped
- `src/hs3.rs:3389-3416`: each process's Poisson BB parameter `prop_binSR_bin3_bkg` is exported as `shapesys` named
  by stripping everything after the last `_bin` → `prop_binSR`, the **same name for every process** of the channel.
  Combine has one independent parameter per process (Combine source `src/CMSHistErrorPropagator.cc:384-398`, READ).
  With ≥2 processes in the Poisson regime (`s6_mcstats_allpois.txt`): pyhf `InvalidModel: Trying to add paramset
  shapesys/prop_binSR on bkg sample in SR channel but other paramsets exist with the same name.`
- Per-process **Gaussian** BB parameters (Poisson regime but n_p > threshold, Combine `:399-407`; here
  `prop_binSR_bin3_sig` in `s2_mcstats.txt`) are dropped: the sample gets staterror 0 in that bin and no other modifier.
- The measurement block also lists `prop_binSR_bin3_bkg` etc. (names that do not exist in the pyhf model) with
  N-unit bounds, as interop-4.
- Effect on `s2_mcstats.txt` (loads in pyhf; one process in the Poisson regime): observed limit pyhf 1.5067,
  combine-fit 1.4976, Combine 1.4985; median expected 0.9602 / 0.9944 / 0.9961.

### interop-6 (P1) — `autoMCStats` (Gaussian regime) → pyhf `staterror` is a different likelihood; `lnU` → constrained `normsys`
- Combine's merged BB parameter adds x·T_b(r) with T_b recomputed from the current (r-scaled) yields
  (Combine `CMSHistErrorPropagator.cc:121-164`, READ; combine-fit `src/model.rs:1667-1677`); pyhf `staterror`
  multiplies the samples by γ with σ_rel fixed at the nominal (r = 1) yields. They agree only at r = 1.
- `s3_mcstats_sig.txt` (all bins Gaussian regime, signal included): profile 2ΔNLL at r = 3: pyhf 11.939,
  combine-fit 13.872; r = 0: 1.952 vs 1.539. Observed limit pyhf 1.5197, combine-fit 1.4971, **Combine 1.4980**;
  median expected 0.9132 / 0.9770 / **0.9766** (−6.5 % in pyhf). No warning on export.
- `lnU` (flat in [-1, 1]) is exported as `normsys` (`c4_gmn_lnu.txt`: `flatu` → normsys hi 1.5 lo 0.667 with bounds
  [-1, 1]); pyhf adds a unit Gaussian, and combine-fit's own re-import does the same: profile 2ΔNLL at flatu = ±1
  is 0 for the card and 1.0 for the re-imported export.
- Fix: warn (or refuse under a `--strict`) whenever the export is not likelihood-preserving: asymmetric lnN,
  shape systematics (normalisation part, see 3), autoMCStats, lnU.

### interop-7 (P2) — pyhf import: invalid or unsupported inputs accepted silently where pyhf refuses
`src/hs3.rs:2498-3178`. Outputs `outputs/interop_json_frontdoor.txt`, `outputs/interop_pyhf_import_config.txt`. RUN + PYHF.
- **Inverted bounds panic**: `measurements[0].config.parameters[mu].bounds = [[5, 1]]` →
  `thread 'main' panicked at …/core/src/num/f64.rs:1413:9: min > max, or either was NaN. min = 5.0, max = 1.0`
  (exit 101) from `f64::clamp` at `src/fit.rs:731` (`fit_with`), duplicated at `src/parametric.rs:2345`. The datacard
  path validates ranges (`rateParam range should be [min,max]`), the JSON path does not (`hs3.rs:2808-2811`). pyhf
  refuses with a ValueError. Through the Python bindings this would be a `PanicException`.
- POI not in the model (`"poi": "nonexistent"`): combine-fit creates a free dummy parameter and fits ("not
  converged", exit 0); pyhf: `InvalidModel: The parameter of interest 'nonexistent' cannot be fit`.
- Type confusion silently ignored (pyhf's schema rejects all three): `"modifiers": {"a": 1}` → sample without
  modifiers (`hs3.rs:2662-2666`, `unwrap_or(&[])`); `"poi": 3` → POI silently becomes `"mu"`; bad `inits`/`auxdata`/
  `sigmas` (`.ok()` at `:2560, 2577, 2580`).
- `lumi` with no measurement config: pyhf refuses; combine-fit invents σ = 0.017 around 1 (`hs3.rs:2894-2905`).
- Vector-valued config (pyhf `fixed`/`bounds`/`inits` for `staterror`, `shapesys`, `shapefactor`) is ignored, because
  the lookup is by name and combine-fit names the per-bin parameters `<name>_bin<i>` (`hs3.rs:2801-2802`):
  `p5_config.json` with `staterror_SR` fixed and `sf` bounded to [0, 5]: pyhf fixes the γs, combine-fit profiles
  them (μ̂ 0.42004 vs 0.42076).
- Negative sample yields / negative or fractional observations / NaN-free huge yields are accepted (pyhf also
  accepts most of these; listed only for completeness).
- JSON that is not valid (`NaN`, `Infinity`, nesting deeper than serde's 128 levels) is not recognised as JSON by
  `detect_binned_json` and falls through to the datacard parser: `combine-fit: deep_nest.json: no bin/observation
  lines` (misleading; should be the serde error).
- Memory: a 10 MB pyhf file with 10^6 bins peaks at 568 MB RSS just to load (57×; `/usr/bin/time`-style RSS
  watchdog `rsscap.sh`); a 100 MB file with 10^7 bins was killed by the 3 GB cap after 4 s. Linear, but there is
  no size limit on this front door.
- Patches (`apply_pyhf_patch*`): out-of-range index, huge index, bad pointer, failed `test`, removed
  `observations`, replaced root, unknown patch name → all clean errors. No finding.

### interop-8 (P1) — `simplified` extracts post-fit moments from a fit to the same data, then re-uses the data: double counting
- `src/main.rs` `simplified_cmd` fits the whole card with r = 0 and passes that fit to
  `extract_simplified_likelihood` (`src/simplified.rs:396-643`), which takes the background mean and covariance
  around the **post-fit** point with the **post-fit** (data-constrained) covariance (`:414-415`, toys `:555-623`),
  and the SL then multiplies by the Poisson terms of the **same observed counts** (`observed: model.n_obs`, `:637`).
  The data constrain the background twice.
- Card `interop_inputs/cards/sl_gauss.txt` (2 bins, 100/80 bkg, two lnN, obs 105/82, nearly Gaussian):
  full model obs 3.6822, exp0 3.1624, r̂ 0.7089; **SLv1 3.4376 / 3.0835 / 0.4858; SLv2 3.4428 / 3.0775 / 0.5028**
  (−6.6 % observed limit, r̂ −31 %). The same SLv1 built from the pre-fit moments (100/80, covariance from the two
  lnN, computed by hand in the command) gives **3.6951 / 3.1700 / r̂ 0.7089** = the full model. Outputs
  `outputs/interop_sl_endtoend.txt` (the CLI `combine-fit simplified sl_gauss.txt --toys 20000 --seed 7 --limits`
  prints the same 3.4428). Level RUN + closed form.
- Low-count skewed card `sl_skew.txt`: full 1.9111 (r̂ 0.383), SLv1 1.6873 (0.055), SLv2 1.7197 (0.152): SLv2 moves
  toward the full model, but both inherit the double counting.
- Fix: extract from the pre-fit model (or a fit with the signal-region bins masked, as the CMS SL recipe uses
  control regions only) and say which in the JSON; at least document that the observed data must not be reused.

### interop-9 (P1) — SLv2 silently replaces unrepresentable moments (no error, no warning)
`src/simplified.rs:1569-1600`. Coefficients otherwise exact (see 4.5). Output `outputs/interop_sl_coeffs_domain.txt`.
- **Skewness beyond the bound** m3² > 8 m2³: `ratio.clamp(±(1−1e−12))` (`:1570`). m3 = 2× and 100× the bound give
  identical coefficients and reproduce m3 = 22.627 instead of 45.25 / 2262.7. Limits are computed and printed as
  usual.
- **Correlation not representable**: `disc.max(0.0)` (`:1591`) and `clamp(-1, 1)` (`:1594`). Input m2 = [[4, −3.9],
  [−3.9, 4]] with m3 = 0.95 × bound in both bins: ρ = −1, and the moments the SLv2 actually implies have
  **m2_12 = +1.267** (sign flipped). Input [[4, 3], [3, 4]] with one skewed bin: ρ clamped to 1, implied m2_12 = 2.737.
- **Non-PSD covariance**: SLv1 refuses (`covariance is not positive semi-definite (min eigenvalue -2)`), SLv2
  clamps ρ to 1 and returns limits (obs 6.4425).
- Inconsistent input (variance 0 with m3 = 5) silently drops m3.
- Fix: return `Err` (or at least a warning with the reproduced moments) whenever the clamp is active, i.e. when
  `reproduced_moments()` differs from the input by more than a tolerance; the function already exists.

### interop-10 (READ, design note) — `CompositeSlLikelihood` shares only named parameters
`src/simplified.rs:1980-2150`: each SL block adds its own `"<block>__theta_i"` nuisances; a nuisance common to the
full model and the SL (luminosity, theory) is treated as independent unless the user passes it explicitly in
`param_names` — which only works for parameters scaling a signal template. Not wrong, but not stated in the CLI.

### interop-11 (P2) — Python bindings: small gaps (otherwise clean)
`bindings/python/src/lib.rs`. Output `outputs/interop_pybind.txt`, `outputs/interop_pybind_gil.txt`. RUN.
- `Model.fit(fixed={'r': nan|inf|-5})` returns a `FitResult` with `converged=False, nll=inf` instead of raising
  (`lib.rs:271-278`; the CLI's `--fix` path is not this one). `prune(min_lnn_effect=nan)` silently prunes nothing.
- A long call cannot be interrupted: `py.detach` around every fit (`lib.rs:243, 275, 308, 342, 380, 421, 563, 599,
  636, 741`) never checks signals; SIGINT sent 1 s into a 3.2 s fit of the 1,786-bin card did not end the call early.
- All library errors are `RuntimeError(str)` (`to_py_runtime_err`, `:36-38`); no exception hierarchy.
- Panics inside `hep-root` (EXT-06 P1 mutant) are caught by the reader thread and become
  `RuntimeError('RooWorkspace reader thread panicked unexpectedly')`, but the raw Rust panic text is printed to the
  Python process's stderr. No `PanicException` was produced by any of the ~45 bad-input calls.
- The EXT-19 heuristic-selection warning is `eprintln!` (`src/workspace/compile.rs:266`): Python users get it on
  stderr only, not as a Python warning or in `FitResult.warnings`.

## 3. Oracle comparisons
| what | Combine / pyhf / closed form | combine-fit | outcome |
|---|---|---|---|
| c1 (1 bin, sym lnN) obs / exp limits | Combine 2.6267 / 0.9763 1.3368 1.9375 2.8720 4.1105; pyhf 2.6253 / 0.9622 1.3319 1.9374 2.8772 4.1677 | 2.6253 / 0.9737 1.3345 1.9373 2.8710 4.1102 | cf = Combine (≤0.1 %); pyhf ±2σ band differs by convention (1.2–1.4 %) |
| c1 2ΔNLL profile & fixed, 19 points | pyhf | same | agree < 1e-5 |
| c2 (asym lnN) obs / median exp | Combine 2.9216 / 2.4609; pyhf 2.9085 / 2.4052 | 2.9189 / 2.4566 | cf ≈ Combine; pyhf export differs (interop-2) |
| s1 (2 ch, 7 bins, shape syst, lnN) obs / median | Combine 1.4222 / 0.8711; pyhf 1.4241 / 0.8708 | 1.4242 / 0.8719 | agree 0.15 %; 2ΔNLL ≤ 0.004 off at shp = ±0.5 (normalisation part of the shape = asym lnN, interop-2) |
| s4 (rateParam [0,5]) obs / median | pyhf 1.44834 / 0.92998 | 1.44836 / 0.93017 | agree |
| s5 (rateParam formula) obs / median | Combine 1.4262 / 0.8906; pyhf(export) 1.6788 / 1.2209 | card 1.4283 / 0.8914 | export wrong (interop-3) |
| s3 (autoMCStats Gaussian) obs / median | Combine 1.4980 / 0.9766; pyhf(export) 1.5197 / 0.9132 | 1.4971 / 0.9770 | export ≠ (interop-6) |
| s2 (autoMCStats, 1 Poisson bin) obs / median | Combine 1.4985 / 0.9961; pyhf(export) 1.5067 / 0.9602 | 1.4976 / 0.9944 | export ≠ (interop-5/6) |
| c4 (gmN, lnU) obs / median | Combine 3.2977 / 2.6094; pyhf(export) 1.5773 / 3.2734 | 3.2947 / 2.6062 | export wrong (interop-4) |
| s6, c3 (≥2 Poisson-BB processes; shared gmN) | pyhf `InvalidModel` | — | export unusable (interop-4/5) |
| pyhf JSON → combine-fit, p1 (normsys hi<1<lo + histosys same name, lumi, shapefactor, shared normfactor) | pyhf obs 2.6621, exp0 2.6223; μ̂ 0.43542 | 2.6629, 2.6251; μ̂ 0.43636 | ≤ 0.1 %; 2ΔNLL ≤ 2e-3 (asym normsys interpolated with Combine's function on import) |
| p2 (+ shapesys) | pyhf obs 2.7334 | 2.7339 | agree |
| p3 (+ staterror on sig+bkg) | pyhf obs 2.7516; prof 2ΔNLL(μ=3) 4.502 | 2.7768; 4.399 | 0.9 %: staterror imported as Combine BB-lite (interop-6, reverse direction) |
| HS3 v0.2 export→import (15 models: c1–c4, s1–s6, p1–p3, p5, s5) | identity | max rel ΔNLL 4e-16 at 20 random points each; fits identical | VERIFIED (binned only) |
| HS3 export → ROOT 6.30 `RooJSONFactoryWSTool` | ROOT: `type must be number, but is null`; after replacing nulls: `DependencyMissingError: object 'constr_lumi' is missing dependency 'lumi_obs'` | — | not importable by ROOT (`live/interop/outputs/root_hs3_import_c1*.txt`) |
| Best fits (s1, s4, s5-json, s3) | pyhf | — | r agrees to ≤ 5e-4 where the models are the same |

## 4. Details

### 4.1 EXT-06 replays (RUN)
`$R2/tracks/interop/fuzz/target/release/ext2_interop_fuzz replay <layer> <fixture> - 2842 <index> <tmp> --random 0`
(fixtures = `tests/vectors/validate/ws.root`, `tests/vectors/wave3/*.root`). Output `outputs/interop_ext06_replay_r1.txt`.

| R1 site | replay | b58cd41 outcome |
|---|---|---|
| A4 `graph.rs` `RooBinning::edges` | L3 ws.root 6158 / 6160 | clean `Err(RooUniformBinning::_nbins: count 2147483647 exceeds maximum allowed limit 1000000)`; largest alloc 4,168 B |
| A1 `hep-root file.rs:211` | L1 hgg 373 | **3,194,877,869-byte request** (capped harness aborts) |
| A2 `hep-root streamer_info.rs:396` | L1 hgg 483 | **4,278,202,393-byte request** |
| A3 `hep-root file.rs:264` | L1 hgg 83919 | **2,147,483,647-byte request** |
| A5 `hep-root source.rs:25` | L2 simul_2d 79799 | **2,147,483,647-byte request** |
| P1 `hep-root tree.rs:314` | L1 simul_2d 2005 | panic caught on reader thread → `Err(RooWorkspace reader thread panicked unexpectedly)` |
| P2 `hep-root bulk.rs:99` | L2 simul_2d 79951 | same, contained |

With the real CLI (`combine-fit inspect-workspace <mutant>`, `/usr/bin/time -l`, `outputs/interop_ext06_cli_mutants.txt`)
the three L1 mutants end in a clean error (`cannot read 3194877869 bytes: failed to fill whole buffer`) with max RSS
3.7 MB: on macOS the `vec![0u8; n]` is a lazily mapped calloc, so the request costs no RSS here. On a batch node with
a virtual-memory limit (ulimit -v / cgroup without overcommit) a 4 GB calloc from a 21 kB file aborts the process.
The panic mutant prints a raw `thread 'combine-fit-rooworkspace-reader' panicked at …hep-root-0.4.0/src/tree.rs:314:24`
to stderr before the clean error.

### 4.2 Fresh bounded fuzz smoke (RUN), ≤ 15 min wall
`ext2_interop_fuzz driver fixtures fz_r6 --jobs 3 --random 2000 --seed 2842 --layers L1,L3` (450 s cap) and
`driver fixtures5 fz_r5 --jobs 3 --random 0 --layers L3` (420 s cap) on the two ROOT-5 inline-tree files from
Combine's `data/benchmarks` (copied out of the container). Summary `outputs/interop_fuzz_smoke_summary.txt`.
- 629,741 mutants (ROOT 6 fixtures): 0 hangs, 0 panics reaching the caller, 31 contained panics (all
  `hep-root tree.rs:314`), **136 requests ≥ 512 MiB, all in L1 (raw file), every one sampled
  (7 of 7, `outputs/interop_fuzz_L1_attrib.txt`) at `hep_root::file::RootFile::open`**; largest admitted single
  allocation 301 MB, also `RootFile::open`.
- L3 (decompressed payload, combine-fit's own decoder): **0 requests ≥ 512 MiB in 349,507 mutants** (Round 1: 36 in
  457,082); largest single allocation 1.18 MB.
- ROOT-5 inline-tree payloads: `simple-shapes-UnbinnedParam` 35,005 mutants all clean; `toy-ZZ-mh140` 236,698 mutants
  in 420 s before the cap, no giant request, no panic, no hang (Round 1: 48 giant + 6 `capacity overflow` panics).

### 4.5 Simplified likelihoods (RUN; references derived here)
- Parameterisation implemented: SLv1 μ_i = r s_i + b_i + θ_i, θ ~ N(0, C) (whitened if rank-deficient);
  SLv2 μ_i = r s_i + A_i + B_i θ_i + C_i θ_i², θ ~ N(0, ρ), with m2_ii = B² + 2C², m3 = 6B²C + 8C³,
  C = √(2V) sin(asin(m3 / (2√2 V^{3/2})) / 3) (trigonometric root, equals the paper's
  −sign(m3)√(2m2) cos(4π/3 + atan(√(8m2³/m3² − 1))/3)), A = m1 − C, ρ_ij = 2m2_ij / (B_iB_j + √((B_iB_j)² + 8C_iC_j m2_ij))
  (rationalised form of the paper's (√(…) − B_iB_j)/(4C_iC_j); finite as C → 0). 
- `ext2_interop_sl_ref.py`: 38 random payloads (1–5 bins, skew 0–0.999 of the bound) against an mpmath reference:
  worst relative difference a 2.4e-16, b 2.6e-16, c 2.0e-16, ρ 2.2e-16. (2 random covariances made ρ non-PSD →
  clean `Err`.) c → 0 (m3 = 1e-300): ρ = 0.75 = m2_12/(B_iB_j), SLv1 and SLv2 limits identical to 1e-14.
- a + bθ + cθ² < 0 inside the range is handled as an infinite-NLL wall (`:1741`), not reported.
- Moments from toys (`sl_mom.txt`: 1 bin, b = 10, lnN 1.3, obs = b, so θ̂ = 0, σ² = 1/(1 + 10 ln²1.3) = 0.5923,
  b lognormal): exact m1 10.2059, m2 4.3345, m3 5.5992. Toys 10^5 (seeds 1, 2): m1 10.2025 / 10.2028, m2 4.3154 /
  4.3219, m3 5.311 / 5.561; 10^3: m3 5.66 / 3.87. Consistent with Monte-Carlo noise (m2 uses 1/n, negligible).
  Same seed → identical payload (`outputs/interop_sl_moments.txt`). Parameters are drawn from the Gaussian
  post-fit covariance and clamped to bounds (`:582`), so bounded parameters bias the moments (not measured).

### 4.6 Python bindings (Part B.4, RUN)
- Built offline in a private copy: `rsync -a --exclude target $R2/cf-pristine/ $R2/tracks/interop/cf-py/; cd
  bindings/python; PYO3_PYTHON=$R2/venv/bin/python RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup"
  cargo build --release --offline -j 3` → 3 min 06 s, `libcombine_fit.dylib` copied to `combine_fit.so`; imports
  with the venv Python 3.12 (pyo3 0.30.1).
- Surface: `Model` (load, from_text, fit, limits, significance, impacts, multidim_singles, summary, names, pois,
  bins, datacard_html, to_csv, to_records_json, prune), `FitResult` (getters + to_dict/table/covariance_html),
  `Workspace` (load_workspace, summarize, export_hs3_json, parametric_fit, envelope_scan, bias_study),
  `load_workspace`, `auto_rebin`, `apply_rebin_map`. Only wrapper classes are exposed (no internal structs or
  fields), results are plain dicts/lists. Against Round 1's 12-function facade: it is a narrow facade over the
  datacard and workspace families; it has **no pyhf/HS3-binned import and no simplified-likelihood entry point**,
  and `Significance` is reached through `significance_with`, which returns `Result` (no Z = 0 swallowing: NaN
  arguments raise).
- Bad input (45 calls): missing file, wrong types, malformed card, unknown parameter in `fixed`/`impacts`/
  `multidim_singles`/`parametric_fit`, NaN/0/1.5 CL, NaN expect_signal/r_min, bad rebin maps, the hep-root panic
  mutant, a datacard passed as workspace → all raise `RuntimeError`/`ValueError`/`TypeError`/`OverflowError`; no
  `PanicException`, no abort. Exceptions listed under interop-11.
- GIL: while the 1,786-bin card (`cms_combine_showcase/...autoMCStats.txt`, RAYON_NUM_THREADS=2) was being fit in a
  second thread, the main thread kept running (245 ticks of a 10 ms sleep loop during the 3.2 s fit): the GIL is
  released.
- Same numbers as the CLI: `Model.load(c1_count).limits()` obs 2.6253265864224757 and exp 0.97375 … 4.1102 =
  `combine-fit limits c1_count.txt` (2.6253, 0.97375 … 4.1102) = the Rust harness to the last digit; s1 obs
  1.4242285237261876 identical to the harness.

### 4.7 Secondary
- EXT-19 (RUN, `outputs/interop_ext19.txt`): `combine-fit parametric-fit live/inputs/asimov/ws_N1.root` (no
  ModelConfig) now prints `warning: workspace 'w' has no ModelConfig; heuristically selected PDF 'bkg' and dataset
  'data_obs' (…use compile_workspace_strict…)`. The heuristic still picked a background component (`bkg`, 0 free
  parameters) rather than refusing, but it says so. Round 1: silent.
- REV-ARCH-05 (RUN, `outputs/interop_arch05.txt`): `summary wildcard_k10.txt` 0.00 s (Round 1 11.27 s);
  formula nesting depth 3,125 / 3,319 / 10^5 / 10^6 parentheses → `formula nesting depth exceeded maximum limit
  (256)`, no stack overflow (Round 1: abort at 3,319).

### 4.8 Mutation check of the test tier (RUN)
Private copy `$R2/tracks/interop/cf-mut` (rsync of cf-pristine). Mutation: `src/workspace/graph.rs:701-708`
`RooUniformBinning::_nbins` `checked_count(...)` replaced by the old `usize::try_from(...)`. `cargo test --offline
--release -j 3 --test hardening_inputs` → **1 of 15 fails**: `ext06_huge_binning_counts_return_clean_err_without_oom`
(panics at `tests/hardening_inputs.rs:116`, expected the `RooUniformBinning::_nbins` cap error). The tier detects
the removal (the remaining `checked_edges` guard would still have prevented the allocation, so the test asserts
the message, not the memory). Output `outputs/interop_mutation_test.txt`.

## 5. Not done
- No ROOT-side NLL comparison of an HS3 export: ROOT 6.30 cannot import it (null bounds, then missing `lumi_obs`).
- HS3 export of parametric (RooWorkspace) models: only the binned exporter was round-tripped; `inspect-workspace
  --export-hs3` / `Workspace.export_hs3_json` was exercised (10,295-byte output) but not re-imported and compared.
- pyhf `histosys` with code4p vs Combine's shape morph: measured only folded into s1 (2ΔNLL ≤ 0.004); not isolated.
- `masked channel`, `bb_frozen`, `bb_range`, `flat_param_prior` on pyhf export: READ only — `export_pyhf_json`
  (`src/hs3.rs:3181-3502`) never reads `channel_mask`, `bb_frozen`, `bb_range`, `formulas`/`yield_exprs` or
  `flat_param_prior`; the CLI `hs3` has no `--mask`, so not run.
- SL moment bias from parameter clamping at bounds (`simplified.rs:582`): not measured.
- The fuzz smoke ran at ~94 load on 10 cores (other tracks): its "0 hangs" is not a timing claim; nothing is
  reported as slow.

## 6. Headline commands for spot-check
Run from `$R2/cf` (`D=/Users/derekgrove/Code/combine-fit/research/review/07_external_repro`, `X=$R2/tracks/interop/fuzz/target/release/ext2_interop_fuzz`).
1. `$X replay L3 $R2/cf/tests/vectors/validate/ws.root - 2842 6158 /tmp --random 0` → `outcome: Err(RooUniformBinning::_nbins: count 2147483647 exceeds maximum allowed limit 1000000)`
2. `$X replay L1 $R2/cf/tests/vectors/wave3/hgg_multipdf_ws.root - 2842 483 /tmp --random 0` → `G 4278202393` / `memory allocation of 4278202393 bytes failed`
3. `./target/release/combine-fit hs3 $D/interop_inputs/cards/c1_count.txt --to-pyhf /tmp/c1.json && grep -A1 '"bounds"' /tmp/c1.json` → `[0.0, null]` (pyhf: `None is not of type 'number'`)
4. `./target/release/combine-fit hs3 $D/interop_inputs/cards/s5_rateformula.txt --to-pyhf /tmp/s5.json && python3 -c "import json;d=json.load(open('/tmp/s5.json'));print([m['name'] for c in d['channels'] if c['name']=='CR' for s in c['samples'] if s['name']=='bkg' for m in s['modifiers']])"` → `['shp', 'shp']` (no rA/rB)
5. `./target/release/combine-fit hs3 $D/interop_inputs/cards/c4_gmn_lnu.txt --to-pyhf /tmp/c4.json && grep -A3 '"cr"' /tmp/c4.json | tail -3` → `"inits": [26.0]`, bounds `[3.489661, 93.162701]`
6. `cd $D/interop_inputs/cards && $R2/cf/target/release/combine-fit simplified sl_gauss.txt --toys 20000 --seed 7 --limits | grep Observed` → `Observed      : r < 3.4428` (full model: `combine-fit limits sl_gauss.txt` → observed 3.6822)
7. `$R2/cf/target/release/combine-fit hs3 $D/interop_inputs/pyhf/p1_plain.json --fit` after setting mu bounds to `[[5,1]]` (file `$R2/tracks/interop/json_adv/bounds_inverted.json`) → `panicked at …f64.rs:1413:9: min > max`
8. `$R2/venv/bin/python -I $D/ext2_interop_sl_ref.py $R2/cf/target/release/examples/interop_sl /tmp/slref | sed -n '/2x the bound/,+2p'` → `reproduced … m3=[22.627416997946895]` for input 45.25

## 7. Cleanup
`$R2/bin/cmb2_clean.sh interop` output: `outputs/interop_cmb2_clean.txt` — no `/tmp/extreview2_interop` left, no
interop process listed (the processes shown belong to `eng`, `pdf`, `diag`). Host: no background jobs of this track
remain (checked with `jobs` / `pgrep -fl interop` at the end). Files added to `$R2/cf`: `examples/interop_nll.rs`,
`examples/interop_sl.rs` only.
