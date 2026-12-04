# Track T5 `interop` — workspace input hardening (Part A.5), HS3 / pyhf, simplified likelihoods, Python bindings (Part B.2, B.4)

Read `00_GROUND_RULES.md` first. Then: Round 1 report §7.1 and §7.6 in full; Round 1 `findings/b1dec.md`,
`findings/b6adopt.md` (the 12-function facade and the adoption criteria), `findings/sweepbugs.md`. Then
`git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/workspace/ src/formula.rs src/datacard.rs`
and `tests/hardening_inputs.rs`.

## Primary 1 — `EXT-06`: malformed-input allocation (Part A.5)

Round 1: `ext_b1a_fuzz.rs` (`replay L3 <ws.root> - 2842 6158 <tmpdir> --random 0 --trace` reproduced a 4-byte
change that made `RooBinning::edges` request 17.2 GB, `src/workspace/graph.rs:49-61` reached from `:1911`);
`Vec::with_capacity(n_entries)` on an inline `TTree::fEntries` checked only for sign (`:1694`, `:1706`, and the
composite-store merge `:1641`), up to 5.8e17 bytes and a `capacity overflow` panic above 2^61; in `hep-root`
four allocation sites (`file.rs:211`, `:264`, `streamer_info.rs:396`, `source.rs:25`; up to 4.3 GB from a 20 kB
file) and two slice-index panics (`tree.rs:314`, `bulk.rs:99`). The fix adds `checked_count*`
(`src/workspace/graph.rs:26-57`).

- Replay the exact Round 1 crashers (the 17.2 GB `RooUniformBinning` mutant, huge `fEntries`, and every other
  recorded mutant you can recover from the Round 1 outputs `outputs/fuzz_*`, `outputs/b1dec_*`): each must
  return a clean `Err` (quote the message) with bounded memory — measure peak RSS (`/usr/bin/time -l`) and the
  largest single allocation request (the harness's tracking allocator; note ground rule 2 on `unsafe`).
- Is every count on the decode path now validated? List each `with_capacity` / `vec![…; n]` / `reserve` /
  `resize` in `src/workspace/*.rs` whose size comes from file content and say whether it is checked against the
  remaining bytes or a cap. What about the `hep-root` sites (is the dependency version changed, or are they
  guarded from outside, or still open)? A 20 kB file that makes the process request 4 GB is still a finding.
- A fresh, bounded fuzz smoke (≤ 15 minutes of wall time) on the decompressed payload and on the raw file with
  the tracking allocator: hangs > 2 s, panics that reach the caller, allocation requests ≥ 512 MiB.
- The new JSON front doors (`import_model_from_hs3_json`, `import_pyhf_json`, `apply_pyhf_patch*`, the
  `.json`/`.hs3` inputs of the front end): deep nesting, huge declared arrays, 1e7-bin samples, NaN / ±inf /
  negative yields, duplicate names, a JSON-patch path outside the document, type confusion. Clean errors and
  bounded memory, or panics / silent acceptance?

## Primary 2 — HS3 v0.2 and pyhf round trips against real pyhf (Part B.2)

`src/hs3.rs` (3,824 lines; read at least the pyhf import/export and the modifier mapping in full), CLI
`hs3 <input> [--to-hs3 OUT] [--to-pyhf OUT] [--patch FILE] [--fit] [--limits]`, front end `-d model.json`,
tests `tests/wave4_hs3_sl_morph.rs`. Real `pyhf` 0.7.6 is at `$R2/venv/bin/python`.

For each case below go **datacard → pyhf JSON → real pyhf** and **pyhf JSON → `combine-fit`**, and compare
(i) the NLL as a function of parameters — differences of 2·NLL between at least five points per parameter
(θ = 0, ±0.5, ±1, ±2), not only at the nominal point, (ii) the unconditional best fit of μ and of every
nuisance, (iii) asymptotic CLs at two μ values and the observed and expected upper limit
(`pyhf.infer.hypotest(..., test_stat="qtilde")`, `pyhf.infer.intervals.upper_limits`), with the matching
`combine-fit` settings; state the bounds and conventions you matched.
Cases: single-bin counting; multi-bin shapes with shape systematics; **asymmetric `lnN`**; **`autoMCStats`**
(→ `staterror`; both the Gaussian and the Poisson regime of the threshold; a process excluded from the sum; a
zero-content bin); **`rateParam`** (→ `normfactor`; with a range; with a formula — must be refused or right);
a `lnN` on signal; `gmN`; `lnU`; `param`; several channels; a masked channel. In the other direction also
`shapesys`, `shapefactor`, `lumi`, correlated modifiers sharing a name across channels and types, a `normsys`
with hi < 1 < lo, per-modifier `interpcode` if present, and a patched workspace (`--patch`, patchsets).
Points to pin down, as questions and not as known answers:
- Combine's asymmetric log-normal interpolation and its shape-normalisation treatment are not obviously the
  same functions as pyhf's `normsys` (code4) and `histosys` (code4p). Does the exporter produce a pyhf model
  whose likelihood equals the datacard's away from θ = 0? If not, how large is the difference in 2·ΔNLL and in
  the upper limit, and does the tool say so?
- Is anything that cannot be represented dropped silently on export or import (a modifier type, a constraint,
  a parameter bound, an inactive process, measurement `config` such as fixed parameters and POI bounds)?
- Names: what happens with pyhf names that are not valid Combine identifiers, and the reverse?
- HS3 v0.2: is export → import the identity on the NLL (to 1e-10) for every supported model class, including
  parametric workspaces? If ROOT 6.30's `RooJSONFactoryWSTool` in the container can import one exported HS3
  file, compare one NLL difference there; if it cannot, record its message and move on.

## Primary 3 — simplified likelihoods (Part B.2)

`src/simplified.rs` (2,283 lines; read it all): `extract_simplified_likelihood`, `Slv1Likelihood`,
`Slv2Likelihood`, `CompositeSlLikelihood`, CLI `simplified <input> [--toys N] [--mode sl1|sl2] …`.
- Write down the SLv1 and SLv2 parameterisations the code implements and compare with the published ones (the
  CMS simplified-likelihood note and the skewed/"quadratic" extension: per-bin a + bθ + cθ² with coefficients
  from the first three moments, and the induced correlation of θ). Derive the reference formulas yourself and
  implement them independently in Python; check the code's coefficients against yours to 1e-10 on random
  inputs.
- **Domain and validity**: the cubic for c has a real solution only for a bounded skewness (8·m2³ ≥ m3²). What
  does the code do beyond it — error, clamp (to what, and is it reported?), NaN? What happens as c → 0 (the
  correlation formula is 0/0 there), with a non-positive-definite correlation matrix, when a + bθ + cθ² turns
  negative inside the fit range, with a zero-variance bin, with `overall_total_M3` and any other moment input
  that is inconsistent with the per-bin moments?
- Moments from toys: accuracy and bias of mean, covariance and third moment vs toy count on a card whose
  moments you can compute exactly; seed reproducibility.
- End to end: full-model vs SLv1 vs SLv2 expected and observed limits and best fit on two cards (one nearly
  Gaussian, one with low-count skewed backgrounds). Does SLv2 move towards the full model? `CompositeSlLikelihood`:
  what is combined, and are shared nuisances handled or silently treated as independent?

## Primary 4 — Python bindings (Part B.4)

`bindings/python/src/lib.rs` (860 lines; read it all), `Cargo.toml`, `pyproject.toml`, `README.md`.
- Build it in a private copy of the tree (`rsync -a --exclude target $R2/cf-pristine/ $R2/tracks/interop/cf-py/`,
  then in `bindings/python`: `PYO3_PYTHON=$R2/venv/bin/python cargo build --release --offline`; on macOS an
  extension module needs `RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup"`; copy the `.dylib` to
  `combine_fit.so` and import it with the venv Python). If it does not build offline, say exactly why.
- Against Round 1's adoption criteria (§7.6, `findings/b6adopt.md`): is it a narrow, stable facade, or does it
  expose internal types and fields? Does `stats::significance`-style error swallowing leak through (Z = 0 on
  failure)? Are errors typed or strings?
- Run it: every exported function on a good card and on bad input (missing file, malformed card, wrong types,
  NaN arguments, unknown parameter names). Does any input produce a panic (`PanicException`), an abort, or a
  silently wrong value? Is the GIL released during fits (a second Python thread must keep counting while a
  long fit runs — use the 1,786-bin card)? Can a long call be interrupted? Are results identical to the CLI's?

## Secondary

- `EXT-19`: `compile_workspace` on a workspace without a `ModelConfig` — does it now say which PDF and dataset
  it chose, or refuse? `REV-ARCH-05`: `sweepbugs_inputs/wildcard_k10.txt` (10.5 s to fail to match at `8c8e2ba`),
  formula nesting depth (`mk_deep_formula.py`, `ext_sweepbugs_depth.rs`: stack overflow between 3,125 and 3,319
  parentheses). One line each, old vs new.
- Mutation check of the test tier: in a private copy, remove one `checked_count` call and run
  `cargo test --offline --test hardening_inputs`. Does any test fail? Which?

## Deliverables

`findings/interop.md` with the skeleton from the ground rules; harnesses `ext2_interop_*`; pyhf scripts and
their outputs; `outputs/interop_*.txt`. Part A rows for `EXT-06`, `EXT-19`, `REV-ARCH-05`. A pyhf table: case |
quantity | real pyhf | `combine-fit` | difference.
