# Independent Architectural Review: Rust Systems Design, Invariants & Technical Debt (`combine-fit v0.5.0`)

> **Reviewer Role:** Independent External Reviewer — Principal Rust Systems Architect & Code Quality Reviewer  
> **Audit Target:** `combine-fit v0.5.0` (**50,199 lines** across **54** `.rs` files in `src/`, edition `2021`, MSRV `1.91`, `#![forbid(unsafe_code)]`)  
> **Reference Baselines:** [`04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md`](file:///Users/derekgrove/Code/combine-fit/research/combine/04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md), [`05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md`](file:///Users/derekgrove/Code/combine-fit/research/combine/05_CAPABILITY_MATRIX_VS_COMBINE_FIT.md)  
> **Strategic Mandate:** Expose structural debt, invariant fragility, panic/unwrap hazards, silent Wave 2 regressions, and architectural bottlenecks **before** Waves 3 & 4 (parametric PDFs, unbinned `RooDataSet`, `RooMultiPdf`, HS3 `v0.2`, PyO3 bindings) compound them into a maintenance wall — ensuring `combine-fit` never recreates CMS Combine's own C++/RooFit god-object and stringly-typed anti-patterns.

---

## Codebase Health Snapshot (`v0.5.0` Measured Audit)

| Metric | Measured Value in `v0.5.0` | Architectural Signal |
|---|---|---|
| Total Rust source (`src/**/*.rs`) | **50,199 lines** (54 files) | Rapid Wave 1+2 growth outpaced single-crate modularization |
| Top 5 monolith files | **`combine_cli.rs` (4,170)**, **`builtin.rs` (3,645)**, **`multidim.rs` (2,846)**, **`main.rs` (2,689)**, **`nuisance_edit.rs` (2,186)** | **15,536 lines (31%)** concentrated in 5 files; 7 functions exceed 240 lines (`parse_raw`: 640, `yields_detailed`: 583, `apply_rename`: 431, `combine_cli::parse`: 422) |
| `Model` struct size & mutation leakage | **44 `pub` fields**, **20+ parallel `Vec`s**, **125 direct field mutations** across **14 external files** | High invariant-desync risk; already caused silent wrong-physics bugs (`REV-ARCH-01`) |
| `combine_cli::Options` / `Datacard` size | **108 fields** (`Options`) / **31 `pub` fields** (`Datacard`) | Flat untyped option bags & multi-container AST duplication |
| Internal circular module cycles | **3 cycles** (`cards <-> datacard`, `model <-> shapes`, `selector <-> snapshot`) | Blocks clean workspace extraction & zero-ROOT core compilation |
| Library CLI/IO inversion | `pub mod combine_cli` in `src/lib.rs:25` (**76 `println!`/`eprintln!`**, `hep_root`, `saturated_gof`) | Library cannot be embedded silently in servers/PyO3 without CLI & ROOT baggage |
| Production panic sites (`#[cfg(test)]` excluded) | **95 explicit sites** (**48** `.unwrap()`, **38** `.expect()`, **7** `panic!`/`unreachable!`, **2** `assert!`) + **14** panicking `Model::index()` calls + unchecked slice indexing | Includes live panics on valid/edge inputs (`stats.rs:177`, `robust_hesse.rs:39`, `fit.rs:612`, `impacts.rs:260`) |
| Stringly error handling | **308 `Result<_, String>`** signatures; **1** error struct (`DatacardError(String)`, erased at `lib.rs:71`) | Callers string-match error text (`e.contains("No such file")`, `strip_prefix("unknown parameter '")`) |
| Public API surface & SemVer exposure | **43 `pub mod`**, **151 `pub struct`**, **37 `pub enum`**, **521 `pub fn`**, **984 `pub` fields**, **0 `#[non_exhaustive]`** | Every Wave 3/4 field addition is a breaking API change |
| Serde derives & schema versioning | **0** `#[derive(Serialize/Deserialize)]`; **3/13** JSON outputs carry a format/version tag | Hand-rolled JSON builders/parsers everywhere; `ToyDataset` has no bin/param header |
| Per-eval allocation & `Model::clone()` waste | **~20 `Vec` allocs** per `nll_and_grad`; **14 `.nll()` calls** compute & discard full gradients; **42** `Model::clone()`/`with_data()` calls | `nll_prefit` clones entire `Model` + computes full gradient twice per LEP toy |
| Clippy & CI hygiene | **4** `cargo clippy` warnings (`datacard.rs` ×3, `robust_hesse.rs` ×1); **8-line** `.gitlab-ci.yml` | No `fmt`, `clippy -D warnings`, `rustdoc`, or thread-determinism CI gates |
| Determinism surface | **212 `HashMap`/`HashSet`** vs **24 `BTreeMap`/`BTreeSet`**; **3** divergent toy-seed formulas | Risk of accidental iteration-order drift and seed collisions in GoF |

---

## Executive Summary Table

| ID | Title | Category | Priority | Effort | Horizon | Primary Location(s) |
|---|---|---|---|---|---|---|
| **REV-ARCH-01** | Silent wrong-physics bugs from stale single-POI & `Model` partition assumptions (`jacobian`, `is_flat_param`, `model_checks`, `Morph::param = usize::MAX`) | `BUG / HARDENING` | **P0** | `S` | `Pre-Wave-3` | `src/diagnostics.rs:40-95`, `src/model.rs:1387`, `src/validate/model_checks.rs:428`, `src/shapes.rs:609` |
| **REV-ARCH-02** | Decompose 44-field `Model` god-struct into typed IDs, `ParameterStore`, `BinnedChannelData` & transactional overlays | `ARCHITECTURAL` | **P0** | `L` | `Pre-Wave-3` | `src/model.rs:261-360, 1055-1115`, `src/snapshot.rs:433`, `src/selector.rs:521` |
| **REV-ARCH-03** | Introduce polymorphic `Likelihood` & `ChannelLikelihood` trait architecture for Wave 3 (parametric, unbinned, `RooMultiPdf`) | `ARCHITECTURAL` | **P0** | `XL` | `Pre-Wave-3` | `src/model.rs`, `src/fit.rs:570`, `src/toys/test_stats.rs:409`, `src/multidim.rs` |
| **REV-ARCH-04** | Eliminate per-evaluation heap allocations, `Model::clone()` in `nll_prefit`, and wasted gradient work in `Model::nll()` | `PERFORMANCE` | **P1** | `M` | `Pre-Wave-3` | `src/model.rs:1742-2093`, `src/formula.rs:540-694`, `src/robust_hesse.rs:227` |
| **REV-ARCH-05** | Eliminate live production panic hazards (95 sites), unchecked slice indexing, and unbounded recursion / backtracking | `BUG / HARDENING` | **P0** | `M` | `Pre-Wave-3` | `src/stats.rs:177`, `src/robust_hesse.rs:39`, `src/fit.rs:608`, `src/impacts.rs:260`, `src/datacard.rs:295`, `src/formula.rs:70` |
| **REV-ARCH-06** | Replace 308 `Result<T, String>` & `DatacardError(String)` with structured `CombineError` hierarchy + `SourceSpan` | `ARCHITECTURAL` | **P0** | `L` | `Pre-Wave-3` | `src/datacard.rs:18`, `src/lib.rs:71`, `src/combine_cli.rs:1263`, `src/shapes.rs:352,392` |
| **REV-ARCH-07** | Tame public API leakage (43 `pub mod`, 984 `pub` fields, 0 `#[non_exhaustive]`) & add builders / `FitOptions` / `LogSink` | `UX / ERGONOMICS` | **P1** | `M` | `Pre-Wave-3` | `src/lib.rs:24-58`, `src/fit.rs:560-577`, `src/impacts.rs:222` |
| **REV-ARCH-08** | Enable `serde` derive & enforce versioned JSON schemas with model-fingerprint headers across all 13 output formats | `ARCHITECTURAL` | **P1** | `M` | `Pre-Wave-3` | `Cargo.toml:23`, `src/snapshot.rs`, `src/toys/mod.rs`, `src/toys/hybrid_new.rs:584,648`, `src/impacts.rs`, `src/unfolding.rs` |
| **REV-ARCH-09** | Decompose `src/combine_cli.rs` (4,170 lines) & `src/main.rs` (2,689 lines); fix library/CLI inversion & GoF asymmetric-toy drift | `ARCHITECTURAL` | **P0** | `L` | `Pre-Wave-3` | `src/combine_cli.rs:1-4170`, `src/main.rs:1-2689` |
| **REV-ARCH-10** | Split `src/physics_model/builtin.rs` (3,645 lines) into a `PhysicsModel` trait registry & data-driven YR4/YR5/SMEFT tables | `ARCHITECTURAL` | **P1** | `M` | `Pre-Wave-3` | `src/physics_model/builtin.rs:1-3645`, `src/physics_model/mod.rs:1-548` |
| **REV-ARCH-11** | Decompose remaining monoliths (`multidim.rs` 2.8k, `nuisance_edit.rs` 2.2k, `diagnostics.rs` 1.8k, `datacard.rs::parse_raw` 640L) | `ARCHITECTURAL` | **P1** | `M` | `Pre-Wave-3` | `src/multidim.rs`, `src/cards/nuisance_edit.rs`, `src/diagnostics.rs:557`, `src/datacard.rs:507` |
| **REV-ARCH-12** | Consolidate 6 major cross-module code duplications (5× crossing solvers, 3× ROOT readers, 2× ROOT writers, 2× L-BFGS drivers, 2× RNGs, 4× matchers) | `ARCHITECTURAL` | **P1** | `M` | `Pre-Wave-3` | `src/stats.rs`, `src/impacts.rs`, `src/diagnostics.rs`, `src/multidim.rs`, `src/shapes.rs`, `src/validate/hists.rs`, `src/postfit_shapes.rs` |
| **REV-ARCH-13** | Break all 3 circular module cycles & split into a 6-crate Cargo workspace (`combine-core`, `combine-cards`, `combine-io`, `combine-validate`, `combine-plots`, `combine-cli`) | `ARCHITECTURAL` | **P1** | `L` | `Pre-Wave-3` | `Cargo.toml`, `src/lib.rs`, `src/cards/`, `src/shapes.rs`, `src/selector.rs`, `src/snapshot.rs` |
| **REV-ARCH-14** | Fix all 4 remaining Clippy warnings, add strict `[lints]` table in `Cargo.toml`, and harden `.gitlab-ci.yml` quality gates | `BUG / HARDENING` | **P1** | `S` | `Pre-Wave-3` | `src/datacard.rs:206,523,645`, `src/robust_hesse.rs:142`, `Cargo.toml`, `.gitlab-ci.yml` |
| **REV-ARCH-15** | Enforce cross-thread, cross-run & cross-platform bit-exact determinism (unify SplitMix64 seeding, audit `HashMap`s, canonicalize eigensigns) | `BEYOND-COMBINE` | **P1** | `M` | `Pre-Wave-3` | `src/combine_cli.rs:3402,3535`, `src/diagnostics.rs:799`, `src/toys/mod.rs:178`, `src/fit.rs:85` |
| **REV-ARCH-16** | Wave 3 & 4 architectural contract: compiled bytecode AD (`formula.rs`), `PdfKernel`/`WorkspaceCodec` traits, and zero-copy PyO3 design | `BEYOND-COMBINE` | **P2** | `M` | `Wave-3` | `src/formula.rs`, `src/model.rs`, `src/shapes.rs` |

---

## Detailed Findings & Refactoring Blueprints

---

### `REV-ARCH-01` — Silent Wrong-Physics Bugs from Stale Single-POI & Legacy `Model` Partition Assumptions

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/diagnostics.rs:40-95`](file:///Users/derekgrove/Code/combine-fit/src/diagnostics.rs#L40-L95) (`jacobian`)
  - [`src/model.rs:1387-1393`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1387-L1393) (`is_flat_param`) & [`src/model.rs:1224-1248`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1224-L1248) (`add_parameter`)
  - [`src/validate/model_checks.rs:428, 444`](file:///Users/derekgrove/Code/combine-fit/src/validate/model_checks.rs#L428-L444) (`directions`)
  - [`src/shapes.rs:609`](file:///Users/derekgrove/Code/combine-fit/src/shapes.rs#L609) (`Morph { param: usize::MAX, ... }`)

#### Combine's Concession
In CMS Combine (`04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md` §A.1, §B.1 Bug B1), statistical methods and helpers inspect internal RooFit container layout and hardcode special-case assumptions (such as `r` being the sole POI or checking only `RooGaussian` while dropping other constraint classes). When newer features (multi-POI models, `ChannelSumNLL`) are added, older subsystems silently skip them without compiler errors.

#### Current `v0.5.0` State
Wave 2 grafted `pois: Vec<usize>`, `cell_yield_scale: Vec<YieldScale>`, `yield_exprs: Vec<YieldExpr>`, and `Model::add_parameter(...)` onto Wave 1's single-POI `Model` struct. Because downstream callers read `Model`'s raw layout fields directly, **four silent invariant breaks** shipped without a single compiler warning:

1. **Silent wrong linear yield uncertainties on counting-card multi-POI / physics / ABCD / unfolding models (`src/diagnostics.rs:40-95`):**
   `diagnostics::jacobian` only falls back to finite differences if `!model.templates.is_empty() || !model.formulas.is_empty() || !model.cell_stats.is_empty()` (`L41`). It **never checks** `!model.yield_exprs.is_empty()`, custom `cell_yield_scale`, or `model.pois != [params.len() - 1]`. On line `85`, it hardcodes `let last = params.len() - 1;` and assigns `j[(i, last)] = base[i]` for every `model.is_signal[i]`. Consequently, for **every** counting datacard using `multiSignalModel`, `cVcF`, `c5`, `interferenceModel`, `stxs_eft`, `twoHiggs`, `unfold`, `apply_transfer_factors`, or `apply_abcd`:
   - Every POI or floating background yield except `params.len() - 1` receives **zero** column in $J$,
   - Parameter `params.len() - 1` receives bogus derivatives across every `is_signal` cell,
   - Both `diagnostics` and `postfit_shapes` (default `toys = 0` linear propagation $J C J^T$) silently emit **corrupted yield uncertainties and covariances**.
2. **`is_flat_param` silently misclassifies dynamically added floating parameters (`src/model.rs:1387-1393`):**
   `is_flat_param(k)` requires `k >= self.n_lnn && k < self.n_lnn + self.n_rp`. Parameters appended via `Model::add_parameter` (`L1240` — e.g., floating CR background yields in `transfer.rs:781, 894` or auxiliary non-POI parameters in `physics_model/declarative.rs`) sit at `k >= n_lnn + n_rp + 1`, so `is_flat_param(k)` returns `false`. This silently breaks `has_uniform_prior` (`L1397`), `validate_flat_param_prior` (`L1410`, `--X-assign-flatParam-prior`), and `selector::param_attributes` (`src/selector.rs:139`, `--freezeWithAttributes flatParam`).
3. **Hardcoded last-index POI in `validate/model_checks.rs:428`:**
   `let poi = model.names.len() - 1;` misclassifies weak directions along non-last POIs as `Severity::Warning` instead of `Severity::Info`, and misclassifies a non-POI appended after `r` as the POI.
4. **Uninitialized `usize::MAX` sentinel in `shapes::expand` (`src/shapes.rs:609`):**
   `Morph { param: usize::MAX, ... }` relies on `Model::build` (`src/model.rs:788`) patching `m.param` later; any caller inspecting `Expanded::templates` before `Model::build` hits an immediate OOB panic.

#### Recommended Superior Implementation
- **Immediate P0 hotfix (pre-refactor):**
  1. Replace `diagnostics::jacobian`'s ad-hoc fast-path with an exact analytic `Model::cell_yield_jacobian(&self, params: &[f64]) -> DMatrix<f64>` method inside `model.rs` that handles `lnN`, `rateParams`, `formulas`, `cell_yield_scale` (`One`/`Param`/`Expr` via `eval_grad`), `templates`, and `cell_stats` uniformly — eliminating the stale special-case branch and finite-difference fallback altogether!
  2. Replace index-range checks (`k < n_lnn`, `k < n_lnn + n_rp`) with an explicit `ParamKind` enum stored per parameter (`LogNormal`, `FlatSystematic`, `RateParam`, `Gamma`, `CellStat`, `PhysicsParam`, `TransferYield`) so `is_flat_param` is O(1) and semantically exact regardless of insertion order.
  3. Update `validate/model_checks.rs:428, 444` to test `model.pois.contains(&free[by_size[0]])`.
  4. Split `shapes::RawMorph { name, scale, region, diff, sum }` (no `param` index) from resolved `model::Morph { param: ParamId, ... }` so uninitialized indices are unrepresentable at compile time.

#### Verification Criteria
- Add regression tests in `tests/` asserting `diagnostics::jacobian(model, &p)` matches central finite differences to $< 10^{-7}$ on counting cards with `multiSignalModel`, `cVcF`, `interferenceModel`, `apply_abcd`, and `apply_transfer_factors`.
- Assert `is_flat_param` and `--freezeWithAttributes flatParam` match dynamically added `transfer.rs` / `declarative.rs` unconstrained non-POI parameters.
- `grep -rn 'names\.len() - 1\|params\.len() - 1\|usize::MAX' src/model.rs src/diagnostics.rs src/validate/ src/shapes.rs` returns zero stale POI/sentinel hits.

---

### `REV-ARCH-02` — Decompose the 44-Field `Model` God-Struct & Eliminate 20+ Synchronized Parallel `Vec`s

- **Category:** `ARCHITECTURAL`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/model.rs:261-360`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L261-L360) (`pub struct Model` — 44 `pub` fields)
  - [`src/model.rs:1036-1121`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1036-L1121) (`setup_mc_stats` shifting 10 separate index vectors on insert)
  - [`src/snapshot.rs:433-523`](file:///Users/derekgrove/Code/combine-fit/src/snapshot.rs#L433-L523) (`Snapshot::apply` non-transactional mutation)
  - [`src/selector.rs:521-695`](file:///Users/derekgrove/Code/combine-fit/src/selector.rs#L521-L695) (`apply_combine_v11_config` non-transactional mutation)
  - **125 direct external field mutations** across 14 files (`builtin.rs`: 47, `snapshot.rs`: 15, `selector.rs`: 14, `transfer.rs`: 10, `combine_cli.rs`: 9, `main.rs`: 8, `physics_model/mod.rs`: 6, `declarative.rs`: 5, `multidim.rs`: 2, `test_stats.rs`: 2, `validate/{official,structure}.rs`: 4, `fit.rs`: 1, `impacts.rs`: 1, `shapes.rs`: 1).

#### Combine's Concession
Combine stores model topology, parameter values, ranges, constants, global observables, and channel masks as mutually-aliased global RooFit `RooRealVar` objects mutated in place by `ModelTools.py`, `Combine.cc`, `FitterAlgoBase`, and `AsymptoticLimits` (`04_QUIRKS` §A.7.1 `rMax` mutation leaking from expected to observed fits; §A.5.6 `bb_.gobs` stale cache on exception unwind; §B.1 B17 `doImpact` forgetting to unfreeze POIs).

#### Current `v0.5.0` State
`Model` (`src/model.rs:261-360`) has grown into a **44-field all-`pub` god-struct** holding **four entangled parallel-`Vec` universes** with zero compile-time enforcement:

| Parallel Universe | Synchronized `pub` Fields | Invariant Fragility |
|---|---|---|
| **Bins (`N_bins`)** | `bins`, `n_obs`, `bb`, `bb_gobs`, `channel_of`, `channel_mask`, `bb_names`, `bb_initial`, `bb_bounds`, `bb_frozen` (**10 parallel `Vec`s**) | Mutating `bins` or `bb` without updating the other 9 causes silent OOB panics |
| **Cells (`N_cells`)** | `cells`, `cell_bin`, `rate`, `is_signal`, `cell_rate_params`, `rel_err`, `cell_yield_scale` (**7 parallel `Vec`s**) | Referenced by `LnNColumn.cells: Vec<u32>`, `Template.cells`, `rate_param_cells`, `Formula.cells`, `CellStat.cell` |
| **Parameters (`N_params`)** | `names`, `initial`, `bounds`, `gobs`, `gobs_bounds`, `param_attributes` (**6 full `Vec`s**) + `lnn_names`, `lnn`, `rp_names`, `rate_param_cells` (**4 partition `Vec`s**) + `n_lnn`, `n_rp`, `poi: String` (**3 redundant mirrors**) | Stale docstring at `L284` still says `poi` is *"always the last parameter"*; `setup_mc_stats` (`L1055-1115`) inserts before POI and manually shifts **10** index lists (`pois`, `cell_yield_scale`, `yield_exprs`, `formula_constraints`, `ignored_constraints`, `constant`, `constraints`, `poisson`, `formulas`, `templates`)! |
| **Observed Data vs Structure** | `n_obs`, `gobs`, `bb_gobs` live directly on `Model` alongside immutable `lnn`, `templates`, `cells` | Every toy (`combine_cli.rs:3425, 3559`, `toys/mod.rs:124`) calls `model.with_data(...)`, deep-cloning all `String`s, `Template`s, and `LnNColumn`s! |

Furthermore:
- **No $O(1)$ parameter name lookup:** `model.names.iter().position(|n| n == name)` is repeated across dozens of hot/setup loops (`O(N_par)` per lookup; `O(N_par^2)` in `Snapshot::apply` at `src/snapshot.rs:452, 464, 499, 511`!).
- **Non-transactional mutations:** If `Snapshot::apply` (`src/snapshot.rs:484` or `L500`) or `apply_combine_v11_config` (`src/selector.rs:607`) returns `Err(...)` mid-way, earlier steps have already mutated `model.initial`, `model.bounds`, `model.constant`, and `model.channel_mask` in place.

#### Recommended Superior Implementation
Split `Model` cleanly into **typed IDs**, **immutable shared structure (`Arc`)**, and **lightweight mutable configuration/data overlays**:

```rust
/// Zero-cost typed indices preventing BinId/CellId/ParamId mixups at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ParamId(u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BinId(u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellId(u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChannelId(u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    LogNormal,
    FlatSystematic,    // lnU / shapeU
    RateParam,
    Gamma,
    CellStat { poisson: bool },
    PhysicsPoi,
    AuxiliaryFree,     // transfer/ABCD/declarative non-POI floating parameter
}

/// Encapsulated parameter registry: O(1) name -> ParamId lookup, no public parallel Vecs.
pub struct ParameterStore {
    metas: Vec<ParamMeta>,              // name, kind, attributes, default_initial, default_bounds
    by_name: HashMap<String, ParamId>,  // O(1) lookup, always synced via builder/mutator methods
    groups: Vec<NuisanceGroup>,
}

/// Mutable per-run configuration overlay (tiny clone, transactional apply).
#[derive(Debug, Clone)]
pub struct ModelState {
    initial: Vec<f64>,
    bounds: Vec<(f64, f64)>,
    frozen: Vec<bool>,                  // O(1) lookup replacing O(N) `constant.contains(&k)`!
    pois: Vec<ParamId>,
    ignored_constraints: Vec<bool>,
    channel_mask: Vec<bool>,
    bb_state: Vec<BbBinState>,          // initial, bounds, frozen per bin
    flat_param_prior: bool,
}

/// Observed or toy dataset separated from immutable model topology (cheap per-toy swap!).
#[derive(Debug, Clone)]
pub struct Dataset {
    pub n_obs: Vec<f64>,
    pub gobs: Vec<f64>,
    pub gobs_bounds: Vec<(f64, f64)>,
    pub bb_gobs: Vec<f64>,
}
```

- **Transactional config application:** `Snapshot::apply` and `apply_combine_v11_config` clone only the tiny `ModelState` (a few kilobytes of `f64`/`bool`s, never `Template`s or `LnNColumn`s), apply all steps to the staging copy, and commit `*model.state_mut() = staged;` only on `Ok(())`.
- **Append-only parameter creation:** Eliminate `Vec::insert(len - 1, ...)` in `setup_mc_stats` completely; all parameters (including per-process `cell_stats`) are appended with `ParamId`, removing all 10 index-shifting loops (`src/model.rs:1055-1115`).
- **Keep hot SoA arrays private** inside `BinnedChannelData` (`LnNColumn`, `cell_bin`, `rate`, `rel_err`) so SIMD/cache performance is preserved *without* exposing raw parallel `Vec`s to callers.

#### Verification Criteria
- Zero `pub` parallel `Vec` fields on `Model`; all mutations go through validated methods returning `Result<_, CombineError>`.
- `Snapshot::apply` and `apply_combine_v11_config` have unit tests asserting that on mid-operation error (e.g., invalid parameter at step 4), the target `Model` is bit-for-bit unchanged.
- Benchmark `generate_toys` + `eval_hypo_test` showing zero cloning of `Template` / `LnNColumn` structures per toy.

---

### `REV-ARCH-03` — Polymorphic `Likelihood` & `ChannelLikelihood` Trait Architecture for Wave 3

- **Category:** `ARCHITECTURAL`
- **Priority:** `P0`
- **Effort:** `XL`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/model.rs`](file:///Users/derekgrove/Code/combine-fit/src/model.rs) (binned-only concrete struct)
  - [`src/fit.rs:560-630`](file:///Users/derekgrove/Code/combine-fit/src/fit.rs#L560-L630) (`fit` / `fit_with` hardcoded to `&Model`)
  - [`src/stats.rs`](file:///Users/derekgrove/Code/combine-fit/src/stats.rs), [`src/multidim.rs`](file:///Users/derekgrove/Code/combine-fit/src/multidim.rs), [`src/toys/test_stats.rs:409`](file:///Users/derekgrove/Code/combine-fit/src/toys/test_stats.rs#L409), [`src/impacts.rs`](file:///Users/derekgrove/Code/combine-fit/src/impacts.rs), [`src/unfolding.rs`](file:///Users/derekgrove/Code/combine-fit/src/unfolding.rs)

#### Combine's Concession
Combine bolted four incompatible NLL backends (`combine`/`CachingSimNLL`, `cpu`, `codegen`/`ChannelSumNLL`, `legacy`) onto mutable RooFit PDFs (`04_QUIRKS` §C.3). The result is catastrophic fragmentation: `autoMCStats` AD is `ExpectFail`, channel masks (`mask_<ch>`) are silently ignored on `cpu`/`codegen` (`Bug B1`), `--nllbackend` is unreachable from `AsymptoticLimits`/`Significance`/`HybridNew`, and `RooMultiPdf` discrete profiling requires fragile `CascadeMinimizer` global `runtimedef` toggles (`§C.5`).

#### Current `v0.5.0` State
Every inference algorithm in `combine-fit` (`fit`, `stats`, `multidim`, `diagnostics`, `impacts`, `toys`, `fast_scan`, `unfolding`, `pulls`, `zscore`) accepts `&crate::model::Model` directly — a concrete struct that assumes **every channel is a binned Poisson histogram with `cells`, `bins`, and `n_obs`**. If Wave 3 adds parametric analytic PDFs (`RooDoubleCBFast`, `RooBernstein`, `RooExponential`), unbinned `RooDataSet` channels, and `RooMultiPdf` discrete profiling directly onto `Model` as more `Vec<...>` fields:
1. `Model` will explode past 70+ fields and 4,000+ lines,
2. Every inference module will sprout `if model.has_unbinned() || model.has_discrete()` branches (recreating `diagnostics::jacobian`'s `REV-ARCH-01` failure mode across 15 files!),
3. Simultaneous combinations mixing binned `TH1` + unbinned `H -> γγ` + `RooMultiPdf` categories (`HIG-21-018`) will become unmaintainable.

#### Recommended Superior Implementation
Establish a clean **trait + enum-dispatch composite likelihood architecture** *before* Wave 3 begins:

```mermaid
flowchart TD
    CL["CompositeLikelihood (implements Likelihood)"] --> PS["Arc&lt;ParameterStore&gt; + ModelState"]
    CL --> CH["Vec&lt;ChannelLikelihood&gt;"]
    CL --> CT["Vec&lt;ConstraintTerm&gt;"]
    CH --> B["Binned(BinnedChannel) — Wave 1+2 TH1/counting + autoMCStats"]
    CH --> PB["ParametricBinned(ParametricBinnedChannel) — Wave 3 bin-integrated PDFs"]
    CH --> UB["Unbinned(UnbinnedChannel) — Wave 3 RooDataSet EML"]
    CH --> MP["DiscreteEnvelope(MultiPdfChannel) — Wave 3 RooMultiPdf + dynamic N_free"]
    CT --> G["Gaussian / BifurGauss / Poisson / Formula / Uniform"]
    FIT["fit / stats / multidim / toys / impacts / unfolding"] -->|"generic over L: Likelihood + Sync"| CL
```

```rust
/// Core statistical objective consumed by fit, stats, multidim, toys, impacts, and unfolding.
pub trait Likelihood: Sync {
    fn params(&self) -> &ParameterStore;
    fn state(&self) -> &ModelState;

    /// Value-only evaluation (zero gradient work; used by RobustHesse, LEP, line checks).
    fn nll(&self, x: &[f64], scratch: &mut EvalScratch) -> f64;

    /// Exact analytic value + reverse-mode gradient in one pass into reusable scratch buffers.
    fn nll_and_grad(&self, x: &[f64], scratch: &mut EvalScratch, grad: &mut [f64]) -> f64;

    /// Discrete category indices (empty for purely continuous models; non-empty for RooMultiPdf).
    fn discrete_params(&self) -> &[DiscreteParam] { &[] }

    /// Optional binned projection for binned-only diagnostics (stacks, PostFitShapes, saturated GoF).
    fn as_binned(&self) -> Option<&BinnedModelView<'_>> { None }
}
```

Key properties that beat Combine structurally:
- **Channel masks enforced ONCE** in `CompositeLikelihood`'s channel loop (`if self.state.is_channel_masked(ch_id) { continue; }`) — making Combine Bug B1 (channel masks ignored by a backend) **structurally impossible** across binned, parametric, unbinned, and `MultiPdf` channels!
- **Discrete profiling (`RooMultiPdf`) integrated cleanly** via `DiscreteEnvelope` + a `DiscreteMinimizer` wrapper around `fit::minimize`, computing active free-parameter penalties `n_free(state)` dynamically at evaluation time (fixing Combine's construction-time frozen parameter count quirk, `04_QUIRKS` §A.7.6!).
- **Zero dynamic-dispatch overhead inside hot loops:** `ChannelLikelihood` is a closed `enum` (static dispatch per channel) while `fit`/`stats`/`multidim`/`toys` are generic over `L: Likelihood` (or `&dyn Likelihood` at CLI/PyO3 boundaries).

#### Verification Criteria
- `fit::minimize`, `stats::limits`, `stats::significance`, `multidim::multi_dim_fit`, `impacts::impacts`, and `toys::hybrid_new_limit` compile and pass all existing Wave 1 & Wave 2 tests against a mock non-binned `QuadraticLikelihood` implementing `Likelihood` as well as `BinnedModel`.
- Zero `Model`-specific field accesses remain inside `src/fit.rs` or `src/toys/test_stats.rs`.

---

### `REV-ARCH-04` — Eliminate Per-Evaluation Heap Allocations, `Model::clone()` in `nll_prefit`, and Wasted Gradient Work in `Model::nll()`

- **Category:** `PERFORMANCE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/model.rs:1788-1790`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1788-L1790) (`Model::nll` calls `self.nll_and_grad(params).0`)
  - [`src/model.rs:1742-1770`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1742-L1770) (`nll_prefit` clones entire `Model` via `with_mc_stats_off()` + calls `nll()`!)
  - [`src/model.rs:1794-2093`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1794-L2093) (`nll_and_grad` performs ~20 `Vec` allocations per call)
  - [`src/model.rs:418-457`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L418-L457) (`Template::shape` allocates 4 `Vec`s per call, called $1 + K_{\text{morph}}$ times per template!)
  - [`src/formula.rs:660-694`](file:///Users/derekgrove/Code/combine-fit/src/formula.rs#L660-L694) (`Expr::eval_grad` allocates `tape`, `adj`, `grad` `Vec`s per expression per call)
  - [`src/robust_hesse.rs:227`](file:///Users/derekgrove/Code/combine-fit/src/robust_hesse.rs#L227) ($2n^2$ calls to `model.nll`) & [`src/toys/test_stats.rs:154-155`](file:///Users/derekgrove/Code/combine-fit/src/toys/test_stats.rs#L154-L155) (2 `nll_prefit` calls per LEP toy)

#### Combine's Concession
Combine allocates/rebuilds RooFit caching proxies, calls `remakeMinimizer()` around every step, and lacks fast value-only vs AD gradient separation (`04_QUIRKS` §C.2).

#### Current `v0.5.0` State
While `combine-fit` is already orders of magnitude faster than Combine on 456-bin cards, profiling the hot paths reveals severe avoidable allocator pressure and redundant computation that will hurt directly on Wave 2/3 workloads (`HybridNew` 10k toys, `RobustHesse` $O(N^2)$ NLL grid, and Wave 3 unbinned fits):

1. **Every `model.nll(params)` call computes and throws away the entire analytic gradient (`src/model.rs:1788`):**
   Across **14 production call sites** — notably `robust_hesse.rs:227` (which evaluates `model.nll` $2N^2 + O(N)$ times!) — calling `.nll()` runs the full reverse-mode pass: per-morph `t.shape(params, Some(k))` ($O(M_{\text{morph}})$ re-evaluations per template!), `rate_param_cells` product loops, `yield_exprs` reverse tapes, and `lnN` adjoint passes, then drops `grad`!
2. **`nll_prefit` clones the entire `Model` (`src/model.rs:1761-1770`):**
   Just to obtain the auxiliary constraint NLL, `nll_prefit` calls `let saved = self.with_mc_stats_off();` (cloning every `String`, `LnNColumn`, `Template`, `Formula`, `YieldExpr` in `Model`!), calls `saved.nll(params)` (full gradient!), and subtracts `saved.nll_without_constraints(params)`! `TestStatKind::Lep` (`src/toys/test_stats.rs:154-155`) calls `nll_prefit` **twice on every single toy**!
3. **~20+ heap allocations per `nll_and_grad` evaluation (`src/model.rs:1794-2093`):**
   Allocates `f`, `coefficients`, `base`, `formula_evals` (+ inner `args`, `tape`, `adj`, `grad` per formula!), `formula_vals`, `rp_factor`, `ye_evals` (+ inner `Vec`s), `scale_vec`, `nu_c`, `shape` (+ `h`, `dh`, `f`, `df` per template!), `nu_b`, `x`, `t`, `mu_b`, `empty`, `clamped_zero`, `bb_pinned_zero`, `pull`, `g_nu`, `w`, `grad`, `ye_adjoint`, `stat_factor`. Under `rayon` (`HybridNew`, `MultiDimFit --algo grid`), concurrent threads contend on the global allocator thousands of times per second.
4. **Template morphing gradient is $O(M^2 \cdot B)$ instead of $O(M \cdot B)$ (`src/model.rs:418-457, 2041-2048`):**
   For a template with $M$ shape morphs and $B$ bins, `nll_and_grad` calls `t.shape(params, None)` once and then `t.shape(params, Some(k))` **$M$ separate times**, recomputing the entire sum over all $M$ morphs inside each `k` call! A single forward pass computing `(h, total)` plus one loop over $k$ computing `dh_k` cuts morphing gradient cost by **$M\times$**!

#### Recommended Superior Implementation
- Implement a dedicated **`EvalScratch`** workspace struct (one per `rayon` worker thread via `map_init` / thread-local scratch) holding pre-sized reusable `Vec` buffers (`log_f`, `nu_c`, `shape`, `nu_b`, `bb_x`, `bb_t`, `pull`, `g_nu`, `w`, `expr_tape`, `expr_adj`).
- Split **`nll_into(&self, params, scratch) -> f64`** (pure forward pass, zero gradient loops) from **`nll_and_grad_into(&self, params, scratch, grad) -> f64`**.
- Extract **`constraint_nll(&self, params) -> f64`** directly (15 lines, zero allocations, zero `Model::clone()`) and use it inside `nll_prefit`.
- Compute all $M$ shape-morph derivatives in a **single $O(M \cdot B)$ pass** reusing `h` and `total` from the forward pass.

#### Verification Criteria
- `Model::nll` vs `Model::nll_and_grad().0` bit-identical across all test cards.
- Allocation-counting test (or benchmark) verifying **0 heap allocations** inside `nll_into` / `nll_and_grad_into` after scratch warm-up.
- Measurable speedup ($\ge 3\times$ on `robust_hesse` and `TestStatKind::Lep`, $\ge 2\times$ on multi-morph `shape` cards).

---

### `REV-ARCH-05` — Eliminate Live Production Panic Hazards (95 Sites), Unchecked Indexing & Unbounded Recursion

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - **Live panic #1:** [`src/stats.rs:177`](file:///Users/derekgrove/Code/combine-fit/src/stats.rs#L177) (`asimov_background` `.expect("the POI is a parameter")` on fallible `asimov_fitted`)
  - **Live panic #2:** [`src/robust_hesse.rs:39, 86, 113-120, 219`](file:///Users/derekgrove/Code/combine-fit/src/robust_hesse.rs#L39-L120) (`m.lu().solve(&b).expect("distinct stencil points")` + `model.index`)
  - **Live panic #3:** [`src/fit.rs:608-613`](file:///Users/derekgrove/Code/combine-fit/src/fit.rs#L608-L613) (`start` length unchecked -> OOB panic on `full[idx]`) & [`src/model.rs:1165, 1184, 1794`](file:///Users/derekgrove/Code/combine-fit/src/model.rs#L1165-L1192) (`Model::index` panics at 14 call sites; `with_poi_bounds` `assert!`; `nll_and_grad` unchecked `params.len()`)
  - **Live panic #4:** [`src/impacts.rs:260`](file:///Users/derekgrove/Code/combine-fit/src/impacts.rs#L260) (`error_of(&poi)` panics if primary POI is frozen)
  - **Band-aid symptom:** [`src/validate/model_checks.rs:39`](file:///Users/derekgrove/Code/combine-fit/src/validate/model_checks.rs#L39) (`std::panic::catch_unwind(AssertUnwindSafe(...))` catching internal library panics!)
  - **DoS / stack-overflow hazards:** [`src/datacard.rs:295-308`](file:///Users/derekgrove/Code/combine-fit/src/datacard.rs#L295-L308) (exponential backtracking `match_from`), [`src/formula.rs:70-285`](file:///Users/derekgrove/Code/combine-fit/src/formula.rs#L70-L285) (unbounded recursion depth in `Parser` & `Expr::forward`)
  - **All 95 prod panic sites audited:** 48 `.unwrap()` (`nuisance_edit.rs`: 8, `validate/official.rs`: 7, `validate/structure.rs`: 7, `shapes.rs`: 6, `formula.rs`: 3, `hybrid_new.rs`: 2, `robust_hesse.rs`: 2, `model.rs`: 2, + 11 others), 38 `.expect()` (`main.rs`: 12, `stats.rs`: 7, `diagnostics.rs`: 5, `impacts.rs`: 3, `validate/output.rs`: 2, `pyfmt.rs`: 2, `postfit_shapes.rs`: 2, + 5 others), 7 `panic!`/`unreachable!`, 2 `assert!`.

#### Combine's Concession
Combine crashes with C++ `segfault`s, `assert(0)`, `nullptr` dereferences, heap overflows (`RooSplineND`, `RooParametricShapeBinPdf`), and stack overflows requiring `ulimit -s unlimited` (`04_QUIRKS` §B.1 B7–B21, §B.4.1).

#### Current `v0.5.0` State
`#![forbid(unsafe_code)]` (`src/lib.rs:22`) eliminates memory corruption, which is a huge advantage over Combine. However, panicking inside a Rust library crate (and especially inside Wave 4 PyO3 bindings, where an uncaught Rust panic aborts or throws a fatal `PanicException`!) is still unacceptable on valid or malformed scientific inputs:

1. **`stats::asimov_background` (`src/stats.rs:177`) crashes on signal-only cards:** It calls `asimov_fitted(model, 0.0).expect("the POI is a parameter")`. Yet `asimov_fitted` (`L192-198`) explicitly returns `Err("cannot construct Asimov dataset at r = 0: non-finite NLL")` whenever the background-only fit has non-finite NLL (e.g., any channel with $n_{\text{obs}} > 0$ and zero background!). Instead of propagating a clean error, `asimov_background` **panics** with a misleading `"the POI is a parameter"` message.
2. **`robust_hesse::coefficients` (`src/robust_hesse.rs:39`) panics on degenerate stencils:** In `side()` (`L45-87`), if `delta(trial)` returns `+inf` at a domain wall (or `NaN`), 20 bisections can shrink `trial` to `x` (especially when `|x| >> err`), yielding `trial - x == 0.0`. Then `L113-114` produces `points = [-2.0, 0.0, 0.0]` or `[NaN, 0.0, NaN]`, making the $3\times 3$ Vandermonde matrix singular and triggering `.expect("distinct stencil points")`!
3. **Unchecked parameter slice lengths (`fit.rs:608`, `model.rs:1794`) & panicking `Model::index` (`model.rs:1165`):** Any library/PyO3 caller passing a `start` or `params` slice of length `!= model.names.len()`, or passing a `FitResult` whose parameter names don't match `model` into `robust_hesse::apply` (`L219`) or `diagnostics::full_covariance` (`L1142`), triggers a raw panic.
4. **Check-then-unwrap antipatterns** (`nuisance_edit.rs:266-269, 1158, 1182, 1207, 1337-1338`, `shapes.rs:208, 303`, `transfer.rs:541`, `zscore.rs:498`, `main.rs` 12× `.expect("checked")`): fragile under future refactors because the check and the `.unwrap()` can drift apart.
5. **Exponential glob backtracking & stack overflow:** `datacard::match_from` (`src/datacard.rs:298`) explores `(0..=n.len()).any(|skip| match_from(&p[1..], &n[skip..]))` — $O(2^k)$ time on `a*a*a*a*...b` patterns! And `formula::Parser` (`src/formula.rs:70-285`) has no recursion guard, so `"(".repeat(50_000)` overflows the stack.

#### Recommended Superior Implementation
- Fix every live panic bug immediately:
  - Change `asimov_background` to return `Result<Model, CombineError>` (keeping a deprecated panicking wrapper only if needed pre-1.0, or breaking cleanly pre-1.0).
  - In `robust_hesse.rs`: reject `delta` if `!d.is_finite()` properly in `side()`, require `l < -1e-15 && h > 1e-15` before building a stencil (else mark parameter as `removed`), and replace `m.lu().solve(&b).expect(...)` with `m.lu().solve(&b)` returning `Option<[f64; 3]>`.
  - Validate `params.len() == self.num_params()` at all public `Model`/`fit` entry points; replace `Model::index(&str) -> usize` with `Model::param_id(&str) -> Result<ParamId, CombineError>`.
  - Guard `impacts::impacts` (`src/impacts.rs:255`) cleanly if primary POI is frozen (`Err(CombineError::FrozenPoi)`).
  - Replace `datacard::match_from` with a standard two-pointer / iterative DP glob matcher ($O(|p| \cdot |n|)$ worst-case, zero allocations).
  - Add `depth: usize` with `MAX_EXPR_DEPTH = 128` to `formula::Parser` and compile to a flat iterative bytecode tape (`REV-ARCH-16`).
- Remove the `catch_unwind` band-aid in `validate/model_checks.rs:39` once library panics are eliminated (or log it as a CI-failing assertion in tests).
- Enforce `#![deny(clippy::unwrap_used, clippy::panic)]` and `#![warn(clippy::expect_used)]` in all library crates (`REV-ARCH-14`).

#### Verification Criteria
- Fuzz/property tests on `datacard::parse`, `formula::parse`, `Model::build`, `fit`, `asimov_background`, `robust_hesse`, and `impacts` with adversarial inputs (signal-only cards, frozen POIs, mismatched slice lengths, `((((...))))`, `*a*a*a*a*a*a*a*a*b`) produce **zero panics**.
- `cargo clippy --lib -- -D clippy::unwrap_used -D clippy::panic` passes with **0 warnings**.

---

### `REV-ARCH-06` — Replace 308 `Result<T, String>` & `DatacardError(String)` with a Structured `CombineError` Hierarchy

- **Category:** `ARCHITECTURAL`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - **308** `Result<_, String>` signatures across 38 files (`combine_cli.rs`: 40, `main.rs`: 37, `builtin.rs`: 26, `multidim.rs`: 22, `hybrid_new.rs`: 18, `stats.rs`: 15, `transfer.rs`: 13, `formula.rs`: 12, `diagnostics.rs`: 11, ...)
  - [`src/datacard.rs:18-26`](file:///Users/derekgrove/Code/combine-fit/src/datacard.rs#L18-L26) (`pub struct DatacardError(pub String)`)
  - [`src/lib.rs:71`](file:///Users/derekgrove/Code/combine-fit/src/lib.rs#L71) (`read(path).map_err(|e| e.to_string())?` — erases `DatacardError`)
  - **Fragile error-string matching already present in production:**
    - [`src/shapes.rs:352, 392`](file:///Users/derekgrove/Code/combine-fit/src/shapes.rs#L352): `Err(e) if e.contains("No such file")` — **breaks on non-English OS locales and Windows (`"The system cannot find the file specified"`)!!**
    - [`src/combine_cli.rs:1263-1278, 1518`](file:///Users/derekgrove/Code/combine-fit/src/combine_cli.rs#L1263-L1278): `err.strip_prefix("unknown parameter '").and_then(|s| s.strip_suffix('\''))` — breaks silently if `selector.rs` changes a single word of its error string!

#### Combine's Concession
Combine throws unstructured `std::runtime_error` / `std::invalid_argument` strings, prints errors directly to `stderr` and calls `exit(0)` (`04_QUIRKS` §B.3 `CascadeMinimizer`), or forgets `throw` (`utils.cc:950`).

#### Current `v0.5.0` State
`combine-fit` has zero structured error types (`DatacardError(pub String)` is a newtype around `String` with no line/column span fields, no `source()`, and no error kind enum). Because every library function returns `Result<T, String>`:
1. Callers cannot programmatically distinguish `ErrorKind::NotFound` from corrupt ROOT files — forcing `src/shapes.rs:352, 392` into the OS-dependent `e.contains("No such file")` bug!
2. CLI layers cannot recontextualize errors cleanly — forcing `src/combine_cli.rs:1263, 1518` to parse English error prose with `strip_prefix`!
3. Wave 4 PyO3 bindings will be forced to map everything into generic `RuntimeError` instead of typed Python exceptions (`FileNotFoundError`, `ValueError`, `KeyError`, `ConvergenceError`, `SchemaError`)!

#### Recommended Superior Implementation
Introduce a typed, `#[non_exhaustive]` `CombineError` enum (using `thiserror = "2"` — tiny proc-macro dep — or clean zero-dep manual `Display` + `std::error::Error` impls) with structured `SourceSpan`:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSpan {
    pub path: PathBuf,
    pub line: usize,
    pub col_start: Option<usize>,
    pub col_end: Option<usize>,
}

#[derive(Debug)]
#[non_exhaustive]
pub enum CombineError {
    Io { path: PathBuf, source: std::io::Error },
    Datacard { span: Option<SourceSpan>, kind: DatacardErrorKind, message: String },
    RootIo { path: PathBuf, key: Option<String>, source: Box<dyn std::error::Error + Send + Sync> },
    Formula { expr: String, offset: Option<usize>, message: String },
    UnknownParameter { name: String, available_hint: Option<String> },
    UnknownChannel { name: String },
    OutOfRange { name: String, value: f64, bounds: (f64, f64) },
    DimensionMismatch { context: &'static str, expected: usize, actual: usize },
    Schema { format: String, message: String },
    IncompatibleGrid { expected: String, found: String },
    Numerical { context: &'static str, message: String },
    Unsupported { feature: &'static str, hint: String },
    Cli { flag: Option<String>, message: String },
}
```

- Immediately eliminates `e.contains("No such file")` (`matches!(err, CombineError::Io { source, .. } if source.kind() == io::ErrorKind::NotFound)`) and `strip_prefix("unknown parameter '")` (`CombineError::UnknownParameter { name, .. }`)!
- Enables rich rustc/miette-style caret diagnostics in CLI (`card.txt:42:15`) by sharing `SourceSpan` with `validate/`.
- Maps 1-to-1 to Python exception subclasses in Wave 4 (`CombineError::Io` $\to$ `OSError`/`FileNotFoundError`, `UnknownParameter` $\to$ `KeyError`, `OutOfRange` $\to$ `ValueError`, `Numerical` $\to$ `CombineNumericalError`).

#### Verification Criteria
- Zero `Result<_, String>` remaining in `combine-core`, `combine-cards`, `combine-io` public APIs.
- Zero `e.contains("No such file")` or `strip_prefix("unknown parameter")` error-text scraping anywhere in `src/`.
- `CombineError` implements `std::error::Error + Send + Sync + 'static` with preserved `source()` chain on I/O and `hep-root` errors.

---

### `REV-ARCH-07` — Tame Public API Leakage & Introduce Fluent Builders, `FitOptions` & `LogSink`

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/lib.rs:24-58`](file:///Users/derekgrove/Code/combine-fit/src/lib.rs#L24-L58) (all 30 internal modules exposed as `pub mod`, including `combine_cli`, `pyfmt`, `lbfgs`, `roots`, `root_math`)
  - Measured across `src/` (excluding `main.rs`): **43 `pub mod`**, **151 `pub struct`**, **37 `pub enum`**, **521 `pub fn`**, **984 `pub` fields**, **0 `#[non_exhaustive]`**
  - Positional-argument APIs: [`src/fit.rs:560-577`](file:///Users/derekgrove/Code/combine-fit/src/fit.rs#L560-L577), [`src/impacts.rs:222-228`](file:///Users/derekgrove/Code/combine-fit/src/impacts.rs#L222-L228), [`src/lib.rs:70`](file:///Users/derekgrove/Code/combine-fit/src/lib.rs#L70)

#### Combine's Concession
Combine exposes hundreds of public C++ headers with raw mutable members and no stability boundary, forcing private-member `reinterpret_cast` hacks (`RooBernsteinFast::ioStreamerPass2`, `04_QUIRKS` §B.4.4) just to evolve internal classes.

#### Current `v0.5.0` State
1. **Unbounded SemVer commitment:** Every struct in `combine-fit` exposes all of its fields as `pub` (984 `pub` fields total) with **zero `#[non_exhaustive]` attributes**. Adding a single Wave 3 option (`discrete_penalty`, `unbinned_batch_size`, `quadrature_order`) to `MultiDimOptions`, `FitDiagnosticsOptions`, `HybridNewOptions`, `PostFitShapesOptions`, `LimitsOptions`, or `FitResult` breaks every downstream struct literal!
2. **Internal plumbing leaked as public API:** `src/lib.rs` exports `pub mod combine_cli` (pulling 76 `println!`/`eprintln!` calls into the library!), `pub mod pyfmt` (internal `%g` formatting), `pub mod roots`, `pub mod root_math`, and `pub mod lbfgs` alongside top-level statistical APIs.
3. **Inconsistent function signatures & `&dyn Fn(&str)` logging:**
   - Some APIs use option structs (`MultiDimOptions`, `HybridNewOptions`, `PostFitShapesOptions`, `LimitsOptions`, `FitDiagnosticsOptions`), while others still take 5–6 positional arguments (`fit_with(model, fixed, start, tolerance, max_newton, log)`, `impacts(model, r_min, nuisances, expect_signal, log)`).
   - Logging passes `&dyn Fn(&str)` everywhere — unstructured prose that cannot power progress bars, structured JSON logs, verbosity filtering, or Python `logging` integration.

#### Recommended Superior Implementation
- **Curate the library facade:** Make internal helpers (`pyfmt`, `roots`, `root_math`) `pub(crate)` (or expose under a clearly documented `pub mod math` if externally useful); move `combine_cli` completely out of the library into `combine-cli` (`REV-ARCH-09`, `REV-ARCH-13`).
- **Apply `#[non_exhaustive]`** to all public `Options`, `Config`, `Result`, `Summary`, and `Error` structs/enums, pairing every `Options`/`Config` struct with `Default` + fluent builder methods:
  ```rust
  let res = FitOptions::new()
      .fix("r", 0.0)
      .tolerance(1e-7)
      .compute_hessian(false)       // replaces toys/test_stats.rs::fast_minimize!
      .run(&model, &mut sink)?;
  ```
- **Introduce a structured `Observer` / `LogSink` trait** (default `QuietSink`, `StdoutSink`, `CallbackSink`, plus `ProgressEvent { stage, completed, total }` for `HybridNew`, `MultiDimFit`, and `Impacts`).

#### Verification Criteria
- `cargo public-api` snapshot (or doc audit) shows zero CLI modules, zero `println!`/`eprintln!` calls, and `#[non_exhaustive]` on all public option/result types in library crates.
- All Wave 1 & Wave 2 inference entry points accept a uniform `Options` builder + `&dyn Observer` (or default quiet helper).

---

### `REV-ARCH-08` — Unify Serde Serialization & Enforce Versioned JSON Schemas Across All 13 Formats

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`Cargo.toml:23-24`](file:///Users/derekgrove/Code/combine-fit/Cargo.toml#L23-L24) (`serde = "1"` without `derive`; `serde_json` with `preserve_order`)
  - Versioned (3/13): [`src/snapshot.rs:27`](file:///Users/derekgrove/Code/combine-fit/src/snapshot.rs#L27) (`"combine_fit_snapshot_v1"`), [`src/toys/mod.rs:55`](file:///Users/derekgrove/Code/combine-fit/src/toys/mod.rs#L55) (`"combine_fit_toys_v1"`), [`src/toys/hybrid_new.rs:572`](file:///Users/derekgrove/Code/combine-fit/src/toys/hybrid_new.rs#L572) (`"combine_fit_hybrid_grid_v1"` — **not enforced on read** at `L584`!)
  - Unversioned (10/13): `impacts.rs`, `unfolding.rs`, `multidim.rs`, `diagnostics.rs`, `postfit_shapes.rs`, `pulls.rs`, `fast_scan.rs`, `zscore.rs`, `stats.rs`, `validate/mod.rs`
  - Silent merge corruption: [`src/toys/hybrid_new.rs:648-659`](file:///Users/derekgrove/Code/combine-fit/src/toys/hybrid_new.rs#L648-L659) (`merge_grids` ignores mismatched `test_stat`/`toy_mode`)
  - Missing model identity on toys: [`src/toys/mod.rs:106-119`](file:///Users/derekgrove/Code/combine-fit/src/toys/mod.rs#L106-L119) (`ToyDataset` stores positional `n_obs`/`gobs`/`bb_gobs` with no bin/parameter names!)

#### Combine's Concession
Combine serializes everything into opaque ROOT binary `TTree`/`RooWorkspace` blobs tied to exact ROOT streamer versions (requiring `ioStreamerPass2` private-offset hacks, `04_QUIRKS` §B.4.4), while its JSON sidecars (`impacts.json`, `validation.json`, `gof.json`) have zero schema versions and brittle positional conventions.

#### Current `v0.5.0` State
1. **Zero `#[derive(Serialize, Deserialize)]` in 50k lines:** Because `Cargo.toml:23` omits `features = ["derive"]`, **all 13 JSON-producing modules** hand-write verbose `serde_json::json!({...})` / `Map::new()` serializers and ~700+ lines of boilerplate hand-written `from_json` deserializers (`snapshot.rs:78-140, 284-408`, `toys/mod.rs:144-172`, `transfer.rs:333-420, 530-626, 946-1045`, `builtin.rs:2842-2985`, `combine_cli.rs:1757-1821`). Even `Snapshot` (`snapshot.rs:526-537`) manually implements `Serialize`/`Deserialize` by bouncing through an intermediate `serde_json::Value` tree!
2. **Missing schema versioning & lax validation:** Only 3 of 13 formats carry `"format"`. `HybridNewGrid::from_json` (`hybrid_new.rs:584`) skips the format check whenever `"format"` is absent, and `merge_grids` (`hybrid_new.rs:648`) silently merges grids generated with incompatible `TestStatKind` (e.g. `LHC` + `LEP` with opposite tail directions!) or `ToyMode`.
3. **Positional toy-replay corruption risk (`src/toys/mod.rs:106-129`):** `ToyDataset` saves bare `n_obs: Vec<f64>`, `gobs: Vec<f64>`, `bb_gobs: Vec<f64>` with **no bin names or parameter names** (unlike `Snapshot`, which saves `names` and `bins`!). Replaying a saved `toys.json` against a datacard with one added nuisance or reordered channel silently corrupts every index or panics in `Model::nll_and_grad`.

#### Recommended Superior Implementation
- Enable `serde = { version = "1", features = ["derive"] }` (minimal compile-time cost, massive boilerplate reduction) plus reusable helper modules `serde_helpers::{opt_finite_f64, bound_pair}` for `±inf`/`NaN` handling.
- Wrap all native `combine-fit` JSON outputs (`snapshot`, `toys`, `grid`, `unfold`, `multidim`, `diagnostics`, `postfit_shapes`, `pulls`, `fast_scan`) in a uniform schema header:
  ```json
  {
    "schema": "combine_fit.unfold.v1",
    "producer": "combine-fit 0.6.0",
    "model_fingerprint": { "bins": [...], "params": [...], "pois": [...] },
    ...
  }
  ```
  *(For external Combine-compatible outputs — `impacts.json`, `validation.json`, `gof.json` — preserve exact top-level Combine schema compatibility, adding optional `"_combine_fit_schema"` metadata only where downstream `plotImpacts.py`/`CombineHarvester` tolerates extra keys, or behind a `--strict-combine-json` toggle.)*
- Store `bin_names: Vec<String>` and `param_names: Vec<String>` once in the top-level `ToyEnsemble` envelope (`combine_fit_toys_v2`, with backward-compatible `v1` reader) and verify alignment in `ToyDataset::to_model(&base) -> Result<Model, CombineError>`.
- Change `merge_grids(&[HybridNewGrid]) -> Result<HybridNewGrid, CombineError>` to reject mismatched `test_stat`, `toy_mode`, or `model_fingerprint`.

#### Verification Criteria
- Round-trip serde tests (`serialize -> deserialize -> assert_eq!`) on every persisted format (`Snapshot`, `ToyEnsemble`, `HybridNewGrid`, `UnfoldResult`, `MultiDimResult`, `DeclarativeModel`, `AbcdSpec`, `TransferRegionSpec`).
- `merge_grids` returns `Err(CombineError::IncompatibleGrid { .. })` when merging `Lhc` with `Lep` or `Frequentist` with `NoSystematics`.
- `ToyEnsemble::apply_toy` returns `Err(CombineError::DimensionMismatch { .. })` on mismatched model bin/parameter names.

---

### `REV-ARCH-09` — Decompose `src/combine_cli.rs` (4,170 Lines) & `src/main.rs` (2,689 Lines); Fix CLI/Engine Inversion

- **Category:** `ARCHITECTURAL`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/combine_cli.rs:1-4170`](file:///Users/derekgrove/Code/combine-fit/src/combine_cli.rs#L1-L4170) (**4,170 lines**, 93 fns, 108-field `Options`, 422-line `parse()`, **76 `println!`/`eprintln!`** inside `lib.rs`!)
  - [`src/combine_cli.rs:3391-3562`](file:///Users/derekgrove/Code/combine-fit/src/combine_cli.rs#L3391-L3562) (library engine `saturated_gof` buried in CLI module + duplicated `poisson` RNG + stale symmetric asymmetric-`param` gobs sampling + weak `(seed << 20) ^ (i + 1)` seeding!)
  - [`src/main.rs:1-2689`](file:///Users/derekgrove/Code/combine-fit/src/main.rs#L1-L2689) (**2,689 lines**, 26 subcommands in hand-rolled `COMMANDS` array, **12 `.expect("checked")`** calls, duplicated model-loading & `#[cfg(not(feature = "plots"))]` `Group` stub)

#### Combine's Concession
Combine's `bin/combine.cpp` + `src/Combine.cc` (~1,500 lines) + per-method `boost::program_options` parsing tightly couples CLI flags, ROOT file writing, stdout logging, and statistical engine state — causing dead flags, method-specific parsing surprises, and untestable CLI/engine seams (`04_QUIRKS` §A.8.5, §B.3).

#### Current `v0.5.0` State
`combine_cli.rs` and `main.rs` total **6,859 lines (13.7% of the entire codebase)** across just two files, with **five concrete architectural defects**:
1. **Inverted library/CLI dependency:** `src/lib.rs:25` exports `pub mod combine_cli`, and `src/main.rs` calls `combine_fit::combine_cli::saturated_gof` (`L3391`). Core Goodness-of-Fit statistical logic lives inside a CLI module that calls `println!` 76 times and directly constructs `hep_root::write::Tree`/`Histogram` objects!
2. **Live physics/RNG drift from duplication (`src/combine_cli.rs:3402-3425, 3449-3483, 3535-3558`):**
   `saturated_gof` and `goodness_of_fit` still contain a Wave 1 copy of toy generation:
   - Duplicate 35-line `fn poisson` (`L3449`) instead of `Rng::poisson` (`fit.rs:160`), using unguarded `v.ln()` where `v = rng.uniform()` can hit `0.0`!
   - Symmetric approximation `0.5 * (c.sigma_down + c.sigma_up)` (`L3407, L3541`) instead of `Model::sample_gobs_for_toy` (`model.rs:1458`, which implements exact `RooBifurGauss` `sigma_down`/`sigma_up` swap!).
   - Weak seed mixing `(o.seed as u64) << 20 ^ (i as u64 + 1)` (`L3402, L3535`) which collides for `i >= 2^20` or `seed >= 2^44` and sign-extends negative `i32` seeds — diverging from `toys::derive_toy_seed`.
3. **108-field flat `Options` god-struct (`src/combine_cli.rs:180-306`):** All 8 Combine methods share one flat struct with manual `unknown_to_the_method(&o)` cross-checks and a **422-line** `parse()` switch (`L661-1082`).
4. **Hand-rolled 26-subcommand CLI in `src/main.rs:188-660`:** Flat `COMMANDS: [(&str, &[(&str, bool)]); 26]` table forces every subcommand handler to re-parse strings and call `.expect("checked")` (**12 sites** in `main.rs`!).
5. **Duplicated model-loading & physics/mask application pipelines:** `main.rs:833-893` (`apply_native_physics_and_masks` + `apply_native_poi_bounds`), `combine_cli.rs:1246-1425` (`load_card_with_keywords` + `prepared`), `lib.rs:70` (`load`), and `postfit_shapes.rs:610` (`load_with_bin_edges`) each reimplement card loading + shape expansion + model setup slightly differently.

#### Recommended Superior Implementation
- **Extract `gof` into `combine-core`** (`src/gof.rs`), reusing `Model::sample_gobs_for_toy`, `Rng::poisson`, and `toys::derive_toy_seed` (fixing the asymmetric-`param` & seed-collision drift immediately!).
- **Move `combine_cli` out of the library crate** into `combine-cli/src/combine/`:
  - `combine/options.rs`: `CommonOptions` + typed `enum MethodOptions { Asymptotic(...), Significance(...), FitDiagnostics(...), MultiDimFit(...), GoodnessOfFit(...), HybridNew(...), FeldmanCousins(...), GenerateOnly(...) }` (eliminating the 108-field flat bag!).
  - `combine/parser.rs`: boost-compatible tokenizer/lexer (preserving exact Combine error messages & `Refused` precedence) outputting typed `CommonOptions` + `MethodOptions`.
  - `combine/root_writer.rs`: shared with `combine-io::root_writer` (eliminating `th1f`/`TH2F` duplication with `postfit_shapes.rs`).
  - `combine/methods/{asymptotic,significance,diagnostics,multidim,gof,hybrid,fc,generate}.rs` (~150–250 lines each).
- **Split `src/main.rs` into `combine-cli/src/native/`** (`mod.rs`, `commands/{fit,limits,diagnostics,impacts,scan,contour,toys,unfold,abcd,cards,validate,plots}.rs`) using typed per-subcommand structs (validated once at parse time — **0 `.expect("checked")`**!).
- **Unify model loading** behind a single `WorkspaceLoader` builder in `combine-io`.

#### Verification Criteria
- No file in `combine-cli/` exceeds ~500 lines; `combine-core` has **0** `println!`/`eprintln!` calls.
- All existing Combine CLI parity tests pass unchanged (exact boost-compat error wording preserved).
- `saturated_gof` uses `Model::sample_gobs_for_toy` and `toys::derive_toy_seed`, with a unit test covering asymmetric `param` constraints in GoF toys.

---

### `REV-ARCH-10` — Split `src/physics_model/builtin.rs` (3,645 Lines) & Data-Drive Hardcoded Physics Tables

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/physics_model/builtin.rs:1-3645`](file:///Users/derekgrove/Code/combine-fit/src/physics_model/builtin.rs#L1-L3645) (6 physics families in one file; 33 functions; 47 direct `model.cell_yield_scale` mutations; 38 `HashMap`s)
  - [`src/physics_model/mod.rs:117-548`](file:///Users/derekgrove/Code/combine-fit/src/physics_model/mod.rs#L117-L548) (grab-bag of `pub(crate)` helpers imported by `transfer.rs` and `unfolding.rs`)
  - [`src/physics_model/declarative.rs:1-581`](file:///Users/derekgrove/Code/combine-fit/src/physics_model/declarative.rs#L1-L581)

#### Combine's Concession
Combine scatters physics models across 15+ fragile Python files (`PhysicsModel.py`, `HiggsCouplings.py`, `LHCHCGModels.py`, `SMHiggsBuilder.py`, `TwoHiggsModels.py`, `STXStoEFTModel.py`) with hardcoded tables, copy-pasted regexes, unvalidated `--PO` strings, and live Python crashes (`FloatingXSBRHiggs`, `RatioBRSMHiggs`, `LHCHCGModels` `bbH_pdf`, `04_QUIRKS` §B.2.8).

#### Current `v0.5.0` State
`combine-fit`'s Wave 2 physics models are dramatically cleaner and bug-free compared to Combine's Python, *but* cramming all 6 model families + SM Higgs YR4/YR5 cross-section/BR tables + SMEFT presets + JSON/TOML loaders into a single **3,645-line** `builtin.rs` file creates serious maintenance friction:
- Hardcoded physics constants (YR4/YR5 13 TeV vs 13.6 TeV tables, SMEFT presets at `L2638-2823`) are intertwined directly with Rust control flow, making physics-table updates (e.g., Run 3 YR5 updates or new mass points) require editing Rust source code.
- Adding a new Wave 3 model (e.g., `HiggsJPC`, `floatingHiggsMass` with horizontal template morphing, or user-registered Rust plugins) requires modifying the giant `match short` switch (`L31-82`).
- `physics_model/mod.rs` doubles as an unrelated utility crate for `transfer.rs` and `unfolding.rs` (`ensure_parameter`, `compile_named_expr`, `toml_to_json`, `freeze_unused_params`).

#### Recommended Superior Implementation
- **Introduce a clean `PhysicsModel` trait & `PhysicsModelRegistry`:**
  ```rust
  pub trait PhysicsModel: Send + Sync {
      fn canonical_name(&self) -> &'static str;
      fn aliases(&self) -> &'static [&'static str];
      fn apply(&self, view: &mut PhysicsModelBuilder<'_>, options: &[String]) -> Result<PhysicsModelSummary, CombineError>;
  }
  ```
- **Decompose `src/physics_model/` into focused submodules (~300–500 lines each):**
  - `mod.rs` + `registry.rs` (trait + alias dispatch + declarative `.toml`/`.json` fallback)
  - `default.rs`, `multi_signal.rs`, `interference.rs`, `higgs_couplings.rs`, `stxs_eft.rs`, `bsm.rs`, `declarative.rs`
  - `data/sm_higgs_yr4_13tev.toml`, `data/sm_higgs_yr5_13p6tev.toml`, `data/smeft_presets.toml` embedded via `include_str!` and deserialized via `serde` — allowing users to **override or inspect** physics tables cleanly via `--PO table=my_yr5.toml`!
- **Move generic expression-compilation & TOML/JSON utilities** (`compile_named_expr`, `parse_var_spec`, `toml_to_json`) out of `physics_model/mod.rs` into `formula::named` / `io::config` so `transfer` and `unfolding` do not depend on `physics_model`!

#### Verification Criteria
- `src/physics_model/` contains no file > 650 lines.
- `transfer.rs` and `unfolding.rs` have zero imports from `crate::physics_model`.
- All built-in physics models register into `PhysicsModelRegistry::default()` and pass all existing Wave 2 physics-model parity tests.

---

### `REV-ARCH-11` — Decompose Remaining Monoliths (`multidim.rs`, `nuisance_edit.rs`, `diagnostics.rs`, `datacard.rs`)

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`src/multidim.rs`](file:///Users/derekgrove/Code/combine-fit/src/multidim.rs) (**2,846 lines**; 10 algorithms + crossing solvers + marching squares + CSV + JSON)
  - [`src/cards/nuisance_edit.rs`](file:///Users/derekgrove/Code/combine-fit/src/cards/nuisance_edit.rs) (**2,186 lines**; `apply_rename`: **431 lines**, `apply_split`: **259 lines**, `apply_add`: **247 lines**)
  - [`src/diagnostics.rs`](file:///Users/derekgrove/Code/combine-fit/src/diagnostics.rs) (**1,775 lines**; `yields_detailed`: **583 lines** at `L557-1140`)
  - [`src/datacard.rs`](file:///Users/derekgrove/Code/combine-fit/src/datacard.rs) (**1,170 lines**; `parse_raw`: **640 lines** at `L507-1146`)

#### Combine's Concession
Combine's `MultiDimFit.cc` (~1,800 lines), `FitDiagnostics.cc` (~1,300 lines), `DatacardParser.py` (~700 lines), and `NuisanceModifier.py` (~500 lines) are famously hard to debug because unrelated algorithms, I/O formatting, and state mutation live in single 300–600-line functions.

#### Current `v0.5.0` State
1. **`src/multidim.rs` (2,846 lines):** Packs option definitions, $\chi^2$ math, global fitting + auto-bound expansion, 1D/ray crossing root finders (`310` lines), all 10 `MultiDimAlgo` runners, marching-squares contour extraction, Latin Hypercube sampling, CSV parsing, and JSON formatting into a single file.
2. **`src/cards/nuisance_edit.rs` (2,186 lines):** Because `Datacard` splits systematics across 4 disconnected `Vec`s (`lognormals`, `shape_systs`, `gammas`, `params`) plus 4 auxiliary maps (`shape_rename_map`, `param_rename_map`, `flipped_shapes`, `shape_opt_asym`), every edit command (`add`, `drop`, `rename`, `changepdf`, `merge`, `split`, `freeze`, `flip`) repeats 4-way container searches and index updates. `apply_rename` alone is **431 lines** (`L1117-1547`)!
3. **`src/diagnostics.rs` (`yields_detailed`, 583 lines at `L557-1140`):** A single function computes nominal yields, BB-lite shift redistribution, Cholesky/eigen decomposition for toy sampling, parallel `RUN = 64` chunked resampling, linear Jacobian error propagation, per-channel bin covariances, process-by-process normalizations, process covariances, and per-toy predictions — using a 6-tuple `type Squares = (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<Vec<Vec<f64>>>, Vec<ToyPrediction>)` (`L718-725`)!
4. **`src/datacard.rs` (`parse_raw`, 640 lines at `L507-1146`):** Combines line tokenization, comment stripping, Phase 1 header parsing, Phase 2 systematic line parsing (10+ directive kinds), and inline `nuisance edit` dispatch in one giant loop.

#### Recommended Superior Implementation
- **`src/multidim/` directory module:** `mod.rs` (options/result types + dispatch), `context.rs` (shared `MultiDimContext`, initial fit, auto-bounds, deeper-min tracking), `singles.rs` (delegating to unified `profile::Profile1D`), `grid.rs` (`grid` + `fromfile` + `fixed` + `random`/LHS), `contour.rs` (`cross` + `contour2d` + marching squares), `impact.rs` (`impact` + `mus`), `io.rs` (CSV + serde JSON).
- **`src/cards/nuisance_edit/` directory module:** `mod.rs` + `ast.rs` + `parser.rs` + `ops/{add_drop,rename,merge_split,misc}.rs`, backed by a unified `SystLookup<'a>` / `SystEntry` view over `Datacard` to eliminate repeated 4-container scans.
- **`src/diagnostics/` directory module:** Replace the 6-tuple `Squares` with a named `struct ToyAccumulator`, and split `yields_detailed` into `mod.rs`, `jacobian.rs`, `linear.rs`, `toys.rs`, `pulls.rs`, `csv.rs`.
- **`src/datacard/` directory module:** Split into `ast.rs`, `parser.rs` (small focused helpers `parse_header_line`, `parse_rate_param`, `parse_systematic_line`, `parse_param_line`), `glob.rs`, `error.rs`.

#### Verification Criteria
- No production function exceeds ~150 lines (excluding declarative match/table data) and no module file exceeds ~650 lines.
- Replace the 6-tuple `Squares` in `diagnostics` with a named struct and verify all `FitDiagnostics` and `PostFitShapes` tests remain bit-identical.

---

### `REV-ARCH-12` — Consolidate Six High-Impact Cross-Module Code Duplications

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** See exact 6-item table below.

#### Combine's Concession
Combine duplicates histogram manipulation, toy resampling, and likelihood evaluation logic across `FitDiagnostics`, `MultiDimFit`, `HybridNew`, `CombineHarvester`, and `PostFitShapesFromWorkspace` — causing systematic divergence (e.g. `GetShapeWithUncertainty` mean-centered vs `Get2DShapeWithUncertainty` nominal-centered, `04_QUIRKS` §B.6.4).

#### Current `v0.5.0` State
Auditing all 54 files surfaced **six major cross-module duplications** where subtle bugs and maintenance drift have *already* appeared:

| # | Duplicated Capability | Exact Duplicate Locations in `v0.5.0` | Observed Drift / Penalty |
|---|---|---|---|
| **1** | **1D Profile-Likelihood Crossing Solver** (5 copies!) | `stats::Profile` (`src/stats.rs:85`), `diagnostics::PoiProfile` (`src/diagnostics.rs:1436`), `impacts::Scan` (`src/impacts.rs:21`), `multidim::find_crossing_1d` (`src/multidim.rs:1496`), `combine_cli::r_interval` (`src/combine_cli.rs:2429`) | Divergent infinite-NLL domain-wall bisection (`40` vs `50` steps, different fallback step heuristics); **`impacts::impacts` (`src/impacts.rs:287`) is completely sequential** while `multidim` is parallel! |
| **2** | **L-BFGS-B Parameter-Fixing & Expansion Driver** (2 copies) | `fit::fit_with` (`src/fit.rs:570-692`) vs `toys::test_stats::fast_minimize` (`src/toys/test_stats.rs:409-510`) | 100 lines of duplicated `bb_overrides` / `held` / `expand` / `lbfgs::minimize` plumbing; different non-finite start recovery heuristics! |
| **3** | **Poisson RNG & Frequentist Toy Gobs Sampling** (2 copies) | `fit::Rng::poisson` (`src/fit.rs:160`) vs `combine_cli::poisson` (`src/combine_cli.rs:3449`); `Model::sample_gobs_for_toy` (`src/model.rs:1458`) vs `combine_cli.rs:3405, 3539` | **`combine_cli` uses symmetric `0.5*(s_dn+s_up)` on asymmetric `param`** (wrong!) and unguarded `v.ln()` in PTRS! |
| **4** | **ROOT File Cache Readers (3 copies) & ROOT Histogram/Matrix Writers (2 copies)** | Readers: `shapes::read_cells` (`src/shapes.rs:182`), `shapes::Reader` (`src/shapes.rs:274`), `validate::hists::Files` (`src/validate/hists.rs:355`); Writers: `combine_cli.rs:1689, 1712, 2771` vs `postfit_shapes.rs:256, 965-1090` | Repeated `LocalFile::open` + `directory_keys_at` + `latest_cycles` + error-formatting boilerplate; `TH1`/`TH2` layout logic duplicated across 2 crates' worth of code |
| **5** | **Glob/Regex Matching & Small Utilities** (4+ copies) | `datacard::matches` (`L286`), `selector::compile_full_regex` (`L204`), `nuisance_edit::{compile_fullmatch, Matcher}` (`L187, 206`), `declarative` (`L350`), `transfer::match_channel_bins` (`L76`) + 18 scattered `Regex::new` calls; `unique_channels` verbatim in `selector.rs:475` & `transfer.rs:93`; `freeze_ref` vs `freeze_param_ref` (`selector.rs:485`, `snapshot.rs:647`); `auto_bin_count`/`auto_x_range`/`choose_box_right`/`draw_observed_arrow` verbatim in `plots/gof.rs:304-365` & `plots/toys.rs:326-549` | Inconsistent escaping (`+` in channels only escaped in `nuisance_edit.rs:168`), exponential glob backtracking in `datacard.rs:298`, duplicated histogram plot helpers |
| **6** | **Card Loading & Model Preparation** (4 copies) | `lib.rs:70` (`load`), `postfit_shapes.rs:610` (`load_with_bin_edges`), `combine_cli.rs:1246, 1284` (`load_card_with_keywords` + `prepared`), `main.rs:833-893` (`apply_native_physics_and_masks`) | Drift in `$MASS`/keyword substitution, bin-edge preservation, and POI bound validation |

#### Recommended Superior Implementation
- **`combine_core::profile::Profile1D`:** Single battle-tested warm-start 1D profiler supporting arbitrary `ParamId`, finite-domain bisection, deeper-minimum discovery, and optional `rayon` outer parallelism — then parallelize `impacts::impacts` (`src/impacts.rs:287`) with `.par_iter()` for a free $N_{\text{cores}}\times$ speedup on large nuisance lists!
- **`FitOptions::fast_lbfgs_only()`** inside `fit.rs`, deleting `toys/test_stats.rs::fast_minimize`'s 100-line clone.
- **Delete `combine_cli::poisson`** and delegate all toy gobs draws to `Model::sample_gobs_for_toy` + `toys::derive_toy_seed`.
- **`combine_io::root_cache::RootFileCache`** + **`combine_io::root_writer`** shared across `shapes`, `validate`, `postfit_shapes`, and `combine_cli`.
- **`combine_core::pattern::{Glob, FullRegex, Pattern}`** (linear-time DP glob + compiled regex helper) + `plots::hist_utils` shared by `plots/gof.rs` and `plots/toys.rs`.

#### Verification Criteria
- `impacts::impacts` runs in parallel over nuisances via `rayon` with deterministic output ordering (sorted by impact with name tie-breaker).
- All 5 crossing callers delegate to `profile::Profile1D` with zero duplicate `brentq` + warm-start caches.
- Single `RootFileCache` implementation shared between `shapes` and `validate`.

---

### `REV-ARCH-13` — Break All 3 Circular Module Cycles & Evolve into a 6-Crate Cargo Workspace

- **Category:** `ARCHITECTURAL`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - [`Cargo.toml`](file:///Users/derekgrove/Code/combine-fit/Cargo.toml), [`src/lib.rs`](file:///Users/derekgrove/Code/combine-fit/src/lib.rs)
  - Verified module dependency cycles:
    1. **`cards <-> datacard`** (`datacard.rs:223` holds `Vec<cards::nuisance_edit::NuisanceEdit>` & calls `parse_edit_words`/`apply_edits`; `cards/*` imports `datacard::{Datacard, DatacardError}`)
    2. **`model <-> shapes`** (`model.rs:539, 909` imports `shapes::Expanded` & `shapes::rule`; `shapes.rs:371` constructs `model::{Morph, Template, TemplateMode}`)
    3. **`selector <-> snapshot`** (`selector.rs:21` embeds `Option<snapshot::Snapshot>`; `snapshot.rs:22-24` calls `selector::{active_nuisances, resolve_group, ...}`)
  - `#[cfg(not(feature = "plots"))]` stub workaround in [`src/main.rs:760-781`](file:///Users/derekgrove/Code/combine-fit/src/main.rs#L760-L781)

#### Combine's Concession
Combine compiles everything into a single giant shared library `libHiggsAnalysisCombinedLimit.so` coupled to ROOT, RooFit, Minuit2, Boost, VDT, and PyROOT — forcing every downstream tool (even simple card inspectors or Python bindings) to load the entire CMSSW/ROOT stack (`04_QUIRKS` §B.4.3, §B.4.6).

#### Current `v0.5.0` State
Right now, `combine-fit` is a single 50k-line crate with **3 mutual module cycles** and **zero build isolation**:
- Compiling even a pure in-memory likelihood test or a future Wave 4 `combine-py` wheel pulls in `hep-root`, `resvg`, `svg2pdf`, `ttf-parser`, `delaunator`, and the 4.1k-line `combine_cli`!
- Editing a single line in `src/plots/scan.rs` or `src/combine_cli.rs` forces recompiling the entire 50k-line crate and re-linking all integration tests!
- Adding Wave 3 (`RooWorkspace` reader, HS3 `v0.2` JSON, analytic PDFs, `RooMultiPdf`) and Wave 4 (PyO3 bindings) into a single crate will severely inflate compile times and blur I/O vs core-math boundaries.

#### Recommended Superior Implementation
Break all 3 cycles first, then extract a **6-crate Cargo workspace** (preserving `combine-fit` as a thin top-level umbrella crate for crates.io & binary compatibility):

```mermaid
flowchart BT
    CORE["combine-core (zero hep-root, zero plots, zero CLI)"]
    CARDS["combine-cards (Datacard AST, parser, nuisance_edit, combine_cards)"]
    IO["combine-io (hep-root, RootFileCache, shapes, PostFitShapes, Wave 3 RooWorkspace & HS3 v0.2)"]
    VAL["combine-validate (3-layer validation engine)"]
    PLOTS["combine-plots (resvg, svg2pdf, delaunator, ttf-parser)"]
    CLI["combine-cli (native combine-fit + compat combine binary)"]
    PY["combine-py (Wave 4 PyO3 wheel — zero CLI/plots bloat)"]

    CORE --> CARDS
    IO --> CORE
    IO --> CARDS
    VAL --> CORE
    VAL --> CARDS
    VAL --> IO
    PLOTS --> CORE
    CLI --> CORE
    CLI --> CARDS
    CLI --> IO
    CLI --> VAL
    CLI --> PLOTS
    PY --> CORE
    PY --> CARDS
    PY --> IO
```

How each of the **3 cycles breaks cleanly**:
1. **`cards <-> datacard`:** Place `Datacard`, `NuisanceEdit` AST, `parse`, `nuisance_edit`, and `combine_cards` together inside `combine-cards` (pure text/AST crate, zero `model` or `hep-root` dependency!).
2. **`model <-> shapes`:** Define a pure data transfer struct `ExpandedTemplates` (with `RawMorph`, `BinEdges`, `McErrors`) inside `combine-core::binned_input` (no `hep-root`!). `combine-io::shapes` reads ROOT files via `hep-root` and produces `ExpandedTemplates`, which `combine-core::Model::build` consumes! Now `combine-core` compiles with **ZERO `hep-root` dependency**!
3. **`selector <-> snapshot`:** Move `Snapshot` (pure state persistence: `capture`, `to_json`, `from_json`, `apply`) below `selector` inside `combine-core::snapshot`, and move the higher-level `breakdown()` workflow (which depends on `selector` + `impacts` + `snapshot`) into `combine-core::inference::breakdown`!

**Isolating Wave 3 I/O (`hep-root` / HS3 / `RooWorkspace`):**
Because **all** `hep-root` types are confined strictly inside `combine-io`, upgrading `hep-root 0.4 -> 0.5+` or adding `RooWorkspace` (`Wave 3`) and `HS3 v0.2` JSON codecs touches **only `combine-io`**, never `combine-core`, `combine-plots`, or `combine-cli`!

#### Verification Criteria
- `cargo tree -p combine-core` contains **zero** `hep-root`, `resvg`, `svg2pdf`, `ttf-parser`, or `delaunator` edges.
- `cargo check --workspace --all-targets` and `cargo test --workspace` pass with zero cyclic dependencies.
- Incremental rebuild after modifying `combine-cli` does not recompile `combine-core` or `combine-io`.

---

### `REV-ARCH-14` — Eliminate All 4 Remaining Clippy Warnings, Harden `[lints]` & Upgrade `.gitlab-ci.yml`

- **Category:** `BUG / HARDENING`
- **Priority:** `P1`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - Verified `cargo clippy --all-targets --locked --no-deps` warnings (4 exact hits):
    1. [`src/datacard.rs:206`](file:///Users/derekgrove/Code/combine-fit/src/datacard.rs#L206): `clippy::type_complexity` on `pub ext_args: Vec<(String, f64, Option<(f64, f64)>)>`
    2. [`src/datacard.rs:523`](file:///Users/derekgrove/Code/combine-fit/src/datacard.rs#L523): `clippy::type_complexity` on local `ext_args`
    3. [`src/datacard.rs:645`](file:///Users/derekgrove/Code/combine-fit/src/datacard.rs#L645): `clippy::collapsible_if` nested `if`
    4. [`src/robust_hesse.rs:142`](file:///Users/derekgrove/Code/combine-fit/src/robust_hesse.rs#L142): `clippy::needless_range_loop` (`for k in 0..3`)
  - [`Cargo.toml`](file:///Users/derekgrove/Code/combine-fit/Cargo.toml) (no `[lints]` section)
  - [`.gitlab-ci.yml:1-8`](file:///Users/derekgrove/Code/combine-fit/.gitlab-ci.yml#L1-L8) (only 3 test/check commands; no `fmt`, `clippy`, `doc`, or `--no-default-features` tests)

#### Combine's Concession
Combine's CI skips tests on unvalidated paths (`ExpectFail` on AD, zero CI tests on `--pullDef compatAsym`), leaves CMake version stale (`10.2.1` post-`v11.1.0`), and accumulates hundreds of compiler warnings (`04_QUIRKS` §B.4.2, §B.5).

#### Current `v0.5.0` State
- 4 live Clippy warnings exist right now; `.gitlab-ci.yml` does **not** run `cargo clippy`, `cargo fmt --check`, `cargo doc`, or `cargo test --no-default-features` (it only runs `cargo check --no-default-features`, meaning a runtime regression when `plots` is disabled is never executed in CI!).
- `src/datacard.rs:206` uses an anonymous 3-tuple `(String, f64, Option<(f64, f64)>)` for `ext_args` instead of a named `pub struct ExtArg { pub name: String, pub initial: f64, pub bounds: Option<(f64, f64)> }` (also cleaning up `.iter().map(|(n, ..)| n)` readability at `src/model.rs:584`).

#### Recommended Superior Implementation
1. Fix all 4 warnings cleanly: introduce `pub struct ExtArg` (`src/datacard.rs:206, 523`), collapse the nested `if` (`src/datacard.rs:645`), and iterate `out.iter_mut().enumerate()` (`src/robust_hesse.rs:142`).
2. Add workspace-level `[workspace.lints]` in `Cargo.toml`:
   ```toml
   [workspace.lints.rust]
   unsafe_code = "forbid"
   missing_debug_implementations = "warn"
   rust_2018_idioms = { level = "warn", priority = -1 }

   [workspace.lints.clippy]
   all = { level = "warn", priority = -1 }
   unwrap_used = "deny"        # in library crates (allow in tests)
   panic = "deny"              # in library crates
   dbg_macro = "deny"
   print_stdout = "deny"       # in combine-core / combine-cards / combine-io
   print_stderr = "deny"       # in combine-core / combine-cards / combine-io
   todo = "deny"
   unimplemented = "deny"
   ```
3. Upgrade `.gitlab-ci.yml` to enforce:
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --all-targets --all-features --locked -- -D warnings`
   - `cargo clippy --workspace --all-targets --no-default-features --locked -- -D warnings`
   - `cargo test --workspace --all-targets --locked`
   - `cargo test --workspace --no-default-features --locked`
   - `cargo test --workspace --doc --locked`
   - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked`
   - Thread-determinism job: `RAYON_NUM_THREADS=1` vs `RAYON_NUM_THREADS=4` output equality check (`REV-ARCH-15`).

#### Verification Criteria
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` exits `0` with zero warnings.
- `cargo clippy --workspace --all-targets --no-default-features -- -D warnings` exits `0`.
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` exits `0`.

---

### `REV-ARCH-15` — Guarantee Cross-Thread, Cross-Run & Cross-Platform Bit-Exact Determinism

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:**
  - **3 inconsistent RNG stream formulas:**
    1. [`src/toys/mod.rs:178-186`](file:///Users/derekgrove/Code/combine-fit/src/toys/mod.rs#L178-L186) (`derive_toy_seed` — strong SplitMix64 counter-based mixing, best in crate!)
    2. [`src/diagnostics.rs:799`](file:///Users/derekgrove/Code/combine-fit/src/diagnostics.rs#L799) (`seed.wrapping_mul(1_000_003).wrapping_add(toy as u64 + 1)`)
    3. [`src/combine_cli.rs:3402, 3535`](file:///Users/derekgrove/Code/combine-fit/src/combine_cli.rs#L3402) (`(o.seed as u64) << 20 ^ (i as u64 + 1)` — collides for `i >= 2^20` or `seed >= 2^44` and sign-extends negative `i32` seeds!)
  - **212 `HashMap`/`HashSet`** occurrences vs **24 `BTreeMap`/`BTreeSet`** across `src/` (random SipHash per process!)
  - **Eigensign sensitivity:** [`src/fit.rs:85`](file:///Users/derekgrove/Code/combine-fit/src/fit.rs#L85), [`src/validate/model_checks.rs:438`](file:///Users/derekgrove/Code/combine-fit/src/validate/model_checks.rs#L438), [`src/diagnostics.rs`](file:///Users/derekgrove/Code/combine-fit/src/diagnostics.rs) (eigenvector square-root factor `l` for PSD fallback), [`src/robust_hesse.rs:191-197`](file:///Users/derekgrove/Code/combine-fit/src/robust_hesse.rs#L191-L197)

#### Combine's Concession
Combine relies on global mutable `TRandom3` (`RooRandom::randomGenerator()`) state, making toy reproducibility fragile across job splitting, `--fork`, and `TMCSO_AdaptivePseudoAsimov` (`04_QUIRKS` §A.6.4, §C.4).

#### Current `v0.5.0` State
`combine-fit` already gets the hardest part right in several places: `diagnostics.rs:921-932` uses fixed-chunk `RUN = 64` deterministic reduction order, `toys/` uses `derive_toy_seed` per toy index, `Cargo.toml:24` enables `serde_json`'s `preserve_order`, and `combine_cards.rs:1021` + `postfit_shapes.rs:560` explicitly sort outputs. However, **four subtle non-determinism cracks** remain before Wave 3/4 scale-up:

1. **Three divergent seed-derivation formulas** (`combine_cli.rs:3402, 3535`, `diagnostics.rs:799`, `toys/mod.rs:178`), with `combine_cli`'s bit-shift XOR suffering collisions and sign-extension hazards.
2. **212 `HashMap`/`HashSet` uses with `RandomState`:** Although most current iterations are lookup-only or explicitly sorted afterward, `HashMap` iteration is an ever-present footgun across future Wave 3/4 contributions (e.g., iterating `HashMap` when emitting parameters, expressions, or EFT polynomial terms changes floating-point summation order!).
3. **Eigensign ambiguity in PSD covariance factorization (`src/diagnostics.rs` & `src/robust_hesse.rs:197`):** When `diagnostics::yields_detailed` falls back from Cholesky to eigendecomposition for semi-definite covariances, or `robust_hesse` breaks near-degenerate eigenvalue ties (`L197`), eigenvector signs $\pm v$ can flip across architectures (x86_64 vs aarch64 FMA/libm 1-ULP diffs), changing toy draws `L * z` even at identical seeds!
4. **No CI enforcement of thread-count invariance:** Nothing currently asserts in CI that `RAYON_NUM_THREADS=1` and `RAYON_NUM_THREADS=8` produce bit-for-bit identical outputs across `HybridNew`, `FeldmanCousins`, `MultiDimFit`, `FitDiagnostics --toys`, `saturated_gof`, `find_minima`, and `unfold --scan-deltas`.

#### Recommended Superior Implementation
- **Promote `derive_stream_seed(base_seed: u64, domain_tag: u64, index: u64) -> u64`** (SplitMix64 counter-based) into `combine_core::rng` and mandate it everywhere (`toys`, `diagnostics`, `gof`, `multidim::random`, `fit::random_starts`) with distinct 64-bit domain constants (`STREAM_TOY_SB`, `STREAM_TOY_B`, `STREAM_GOF`, `STREAM_DIAG_TOYS`, `STREAM_MULTISTART`).
- **Canonicalize eigenvector signs** immediately after every `symmetric_eigen()` call (largest-magnitude component strictly positive, deterministic index tie-breaker) so PSD covariance factors $L = V \Lambda^{1/2}$ are sign-canonical across platforms.
- **Standardize on `BTreeMap`/`BTreeSet` (or `indexmap::IndexMap` with fixed seed)** for any map whose keys/values are ever iterated into model structures, JSON, or floating-point sums; restrict `std::collections::HashMap` strictly to pure lookup caches (`by_name`, `RootFileCache`).
- **Add a CI determinism suite** running all parallel engines under `ThreadPoolBuilder::new().num_threads(1)` vs `num_threads(4)` and asserting exact bit-equality (`to_bits()`) of results!

#### Verification Criteria
- Dedicated `tests/determinism.rs` verifying bit-exact equivalence (`f64::to_bits()`) between 1-thread and 4-thread Rayon pools across `generate_toys`, `hybrid_new_limit`, `feldman_cousins_1d`, `multi_dim_fit` (`grid`/`contour2d`/`random`), `yields_detailed` (with toys), `saturated_gof`, `robust_hesse`, `find_minima`, and `scan_regularization`.
- Single unified `derive_stream_seed` used at all RNG stream creation sites.

---

### `REV-ARCH-16` — Wave 3 & Wave 4 Extensibility Contract: Bytecode AD, `PdfKernel`/`WorkspaceCodec` & Zero-Copy PyO3

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:**
  - [`src/formula.rs:36-46, 540-694`](file:///Users/derekgrove/Code/combine-fit/src/formula.rs#L36-L46) (`Box<Expr>` tree interpreter + per-call `Vec<TapeOp>` allocation)
  - [`src/model.rs`](file:///Users/derekgrove/Code/combine-fit/src/model.rs), [`src/shapes.rs`](file:///Users/derekgrove/Code/combine-fit/src/shapes.rs)

#### Combine's Concession
Combine's Clad JIT AD (`--nllbackend codegen`) suffers slow cold-start compilation on CVMFS, `ExpectFail` on `autoMCStats`, buggy 2D/parametric codegen (`Bug B9`), and total inability to interoperate cleanly with HS3 `v0.2` (`04_QUIRKS` §C.3, `05_CAPABILITY_MATRIX` D1.08). Its Python interface is PyROOT/cppyy wrapper glue that leaks C++ objects and holds the GIL.

#### Current `v0.5.0` State
`combine-fit` has an opportunity to leapfrog Combine completely in Waves 3 & 4, provided three interfaces are designed cleanly right now:
1. **`formula::Expr` (`src/formula.rs:36-46`) is a heap-allocated `Box<Expr>` AST** re-walked recursively on every evaluation (`forward` allocates a fresh `Vec<TapeOp>` every time). That is fast enough for 20 `rateParam`s per binned fit, but will bottleneck severely on Wave 3 **unbinned `RooDataSet` fits** evaluating analytic PDFs over $10^5\text{–}10^6$ events per NLL step!
2. **No `PdfKernel` or `WorkspaceCodec` abstraction exists yet:** Without a clean trait boundary in `combine-core` and `combine-io`, Wave 3's `RooWorkspace` importer, HS3 `v0.2` JSON serializer, and `RooMultiPdf` discrete profiling risk introducing Combine-style special cases directly into core model code.
3. **PyO3 ergonomics (`Wave 4`) depend directly on Pre-Wave-3 choices:** `Model` mutability (`REV-ARCH-02`), `CombineError` (`REV-ARCH-06`), `#[non_exhaustive]` (`REV-ARCH-07`), and workspace separation (`REV-ARCH-13`) determine whether `combine-py` is a thin, zero-copy, GIL-free Python wrapper or a fragile glue layer.

#### Recommended Superior Implementation
1. **Compiled flat SSA bytecode for `formula.rs` (`CompiledExpr`):**
   Compile `Expr` once at model-build time into a flat `Vec<Inst>` (no pointers, no recursion, dead-constant folding, CSE for shared subexpressions!) with two evaluators:
   - Scalar `eval_grad_into(&self, args: &[f64], scratch: &mut ExprScratch, grad: &mut [f64]) -> f64` (zero allocations!),
   - Batched `eval_batch_and_grad(&self, events: &[f64], params: &[f64], out_pdf: &mut [f64], out_grad: &mut [f64])` operating on 64-event SIMD-friendly chunks — achieving Clad-class throughput on unbinned `RooDataSet` fits with **zero JIT cold-start latency** and **100% safe Rust**!
2. **`trait PdfKernel: Send + Sync` (Wave 3 analytic PDFs & `RooMultiPdf`):**
   ```rust
   pub trait PdfKernel: Send + Sync {
       fn param_ids(&self) -> &[ParamId];
       fn eval_batch_and_grad(&self, xs: &[f64], params: &[f64], vals: &mut [f64], grads: &mut [f64]);
       /// Exact analytic integral over [a, b] and its parameter gradient (for normalization & ParametricBinned).
       fn integral_and_grad(&self, a: f64, b: f64, params: &[f64], grad: &mut [f64]) -> f64;
       /// Dynamic free parameter count honoring current frozen state (fixes Combine RooMultiPdf quirk!).
       fn active_dof(&self, state: &ModelState) -> usize;
   }
   ```
   Builtin fast analytical kernels (`DoubleCrystalBall`, `Bernstein<N>`, `Exponential`, `PowerLaw`, `Chebychev`, `Voigtian`, `Dijet`, `Gaussian`, `AddPdf`, `ProdPdf`, `GenericExprPdf`) implement `PdfKernel` directly with exact analytic integrals and gradients.
3. **`trait WorkspaceCodec` in `combine-io`:**
   `DatacardCodec`, `RooWorkspaceCodec` (via `hep-root`), `Hs3V02Codec` (`arXiv:2606.01760`), and `PyhfCodec` all map to/from the same canonical `combine_core::CompositeLikelihood` IR — making `combine-fit` the **first HEP engine with native, lossless Datacard $\leftrightarrow$ HS3 `v0.2` $\leftrightarrow$ `RooWorkspace` interop**!
4. **Wave 4 `combine-py` (PyO3) Blueprint:**
   - Depend ONLY on `combine-core` + `combine-cards` + `combine-io` (zero CLI, zero `resvg`/`svg2pdf`).
   - Wrap `Arc<CompositeLikelihood>` in `#[pyclass(frozen)] struct PyModel` with copy-on-write state builders (`model.with_frozen(...).with_masked(...)`).
   - Release the Python GIL (`py.allow_threads(|| ...)`) around every Rayon-parallel fit/scan/toy call.
   - Export covariance matrices, Hessians, 2D grids, and toy ensembles directly as zero-copy NumPy `PyArray1`/`PyArray2` buffers via `numpy` crate.

#### Verification Criteria
- `CompiledExpr` matches AST `Expr::eval_grad` to $< 10^{-14}$ across all existing formula tests with 0 allocations per eval and $\ge 3\times$ speedup on complex SMEFT/2HDM expressions.
- Prototype `PdfKernel` (e.g. `Exponential` + `Gaussian` unbinned EML) plugs into `CompositeLikelihood` and fits cleanly via `fit::minimize` + `multidim` + `toys` without changing a single line of optimizer or inference code.

---

## Recommended Pre-Wave-3 Refactoring Sequence

To land this refactoring safely without stalling feature velocity — keeping `cargo test` green at every commit — execute in **four strictly ordered phases**:

| Phase | Items | Goal & Risk Control |
|---|---|---|
| **Phase 1 — P0 Correctness & Safety Hotfixes** *(1–2 days)* | `REV-ARCH-01`, `REV-ARCH-05`, `REV-ARCH-14` | Fix silent `diagnostics::jacobian` multi-POI bug, `is_flat_param` dynamic-param bug, `asimov_background` / `robust_hesse` / `fit_with` / `impacts` live panics, GoF asymmetric-`param` & seed bug, 4 Clippy warnings, and `.gitlab-ci.yml` lint gates. Zero architectural churn; immediate production hardening. |
| **Phase 2 — Core Types, Error Hierarchy & Zero-Alloc Hot Path** *(1 week)* | `REV-ARCH-02`, `REV-ARCH-04`, `REV-ARCH-06`, `REV-ARCH-08`, `REV-ARCH-15` | Introduce `CombineError` + `SourceSpan`, typed `ParamId`/`BinId`/`CellId`, `ParameterStore` + transactional `ModelState` + separated `Dataset`, `EvalScratch` + `nll_into` + $O(MB)$ morph gradients, `serde` derive + versioned JSON envelopes, and unified `derive_stream_seed` + thread-determinism tests. |
| **Phase 3 — Deduplication, Monolith Decomposition & Workspace Split** *(1 week)* | `REV-ARCH-07`, `REV-ARCH-09`, `REV-ARCH-10`, `REV-ARCH-11`, `REV-ARCH-12`, `REV-ARCH-13` | Break the 3 circular module cycles, extract `profile::Profile1D` (parallelizing `impacts`) + `RootFileCache` + `PhysicsModel` trait + data-driven tables, split `combine_cli.rs`/`main.rs`/`builtin.rs`/`multidim.rs`/`nuisance_edit.rs`, move into the 6-crate Cargo workspace with `#![deny(clippy::unwrap_used, clippy::panic)]` and `#[non_exhaustive]` public APIs. |
| **Phase 4 — Wave 3/4 Extensibility Foundation** *(3–5 days)* | `REV-ARCH-03`, `REV-ARCH-16` | Lift `fit`/`stats`/`multidim`/`toys`/`impacts`/`unfolding` onto `trait Likelihood` + `CompositeLikelihood { channels: Vec<ChannelLikelihood> }`, upgrade `formula.rs` to flat SSA bytecode `CompiledExpr`, and define `PdfKernel` + `WorkspaceCodec` traits ready for Wave 3 parametric/unbinned/`RooMultiPdf`/HS3 and Wave 4 PyO3. |
