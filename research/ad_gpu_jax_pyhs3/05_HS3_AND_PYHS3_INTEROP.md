# 05 — HS3 Standard, scipp-atlas/pyhs3 & hep-combine HS3 Audit

**Target snapshot:** `main` @ `10b986f` (`hep-combine v2.0.1`, `#![forbid(unsafe_code)]`, MSRV `1.91`)  
**Track source:** Internal preliminary study (`pyhs3-analyst`), packaged for independent external review.

---

**HS3 Standard, `scipp-atlas/pyhs3`, and `hep-combine` HS3 Audit & Interoperability Report**

---

### 1. What HS3 Is & Its Current Status (2025–2026)

**HS3 (HEP Statistics Serialization Standard)** ([GitHub](https://github.com/hep-statistics-serialization-standard/hep-statistics-serialization-standard)) is a declarative, backend-agnostic JSON (YAML/TOML-compatible) DSL representing HEP statistical models as loop-free, static-single-assignment directed acyclic graphs (DAGs). It reached formal publication in **Burgard, Schulz, Stark, Rembser, Cello & Grunwald (2026)**, *"HS3: A Descriptive, Interoperable Serialization Standard for Statistical Models in High-Energy Physics"* ([arXiv:2606.01760](https://arxiv.org/abs/2606.01760)), backed by ~8 FTE over 3 years via DFG grant 551818918 ("Public Likelihood Combination") and BMFTR ErUM-Data "DEMOS".

* **Top-Level Schema Structure**: 8 normative sections — `metadata` (`hs3_version`), `distributions` (PDFs & composite models), `functions` (deterministic expressions/modifiers), `data` (`binned`, `unbinned`, `point`), `likelihoods` (pairing distributions, data, and `aux_distributions`), `domains` (`product_domain` bounds/axes), `parameter_points` (initial/snapshot/Asimov parameter sets), `analyses` (POIs, nuisances, domains, init) — plus 1 strictly non-normative scratchpad (`misc`).
* **Hybrid Granularity**: Combines elementary DAG nodes (`gaussian_dist`, `poisson_dist`, `generic_function`, etc.) with high-level composite templates — crucially **`histfactory_dist`**, whose syntax mirrors `pyhf` JSON (`axes`, `samples`, `modifiers`).
* **Spec Versioning (`v0.2` vs `v0.3` vs `1.0`)**:
  * **Pre-1.0 policy**: Breaking changes are allowed prior to `1.0`; strict backward compatibility is promised only from `1.x` onward.
  * **`v0.2` (`0.2.x`, up to `v0.2.9`)**: The active production target across `arXiv:2606.01760`, ROOT `6.34`–`6.40`, `pyhs3`, and `hep-combine`.
  * **`v0.3` drafts**: Introduced two-component versioning, stricter Crystal Ball naming (`crystalball_dist` strictly single-sided; double-sided MUST be `crystalball_doublesided_dist`), refined POI/domain array syntax, and clarified continuous-PDF + binned-data / extended-likelihood semantics.
* **Ecosystem Adoption (2025–2026)**:
  * **ROOT (`RooJSONFactoryWSTool` / `RooFitHS3`)**: In ROOT since `6.26`; reached ~100% standard-RooFit/HistFactory coverage in ROOT `6.36`–`6.40` as the C++ reference implementation. However, §V.2 of `arXiv:2606.01760` still flags exporter deviations/omissions in `RooFit -> HS3 -> pyhs3` round-trips and unresolved cross-experiment nuisance naming conventions.
  * **ATLAS**: Strongest early adopter — **14+ published HS3 analyses on HEPData** by mid-2026 (with a dedicated HEPData HS3 badge), alongside 41+ `pyhf` JSON models. ATLAS $VH \to WW$ (`arXiv:2503.19420`) served as the benchmark validating numerical parity between ROOT and `pyhs3`.
  * **CMS (Combine / `text2workspace` / `combineTool` / `evermore`)**:
    * **Official Combine `v11.1.0`/`main` still has NO native full-workspace HS3 export/import.** In `Combine`, `.json` in `ShapeTools.py` routes to `DataFrameWrapper`, not `RooJSONFactoryWSTool`; custom CMS C++ classes (`CMSHistFunc`, `CMSHistSum`, `CMSHistErrorPropagator`, `AsymPow`, `ProcessNormalization`, `RooMultiPdf`) lack finalized normative HS3 schemas.
    * The closest Combine integration is the **AGC hybrid prototype** (`arXiv:2609.19753`, Galli & Smith 2026), pointing datacard `shapes` lines to HS3 histogram JSON files while `text2workspace.py` still compiles them into binary `.root` `RooWorkspace`s.
    * **`evermore`** (Fackeldey et al.) provides pure-JAX binned likelihoods with CMS Combine modifier parity (`AsymmetricExponential`, `VerticalTemplateMorphing`, `StatErrors`), sitting alongside `pyhs3`, `everwillow`, `paramore`, and `statelib` in the modular JAX stack (`arXiv:2609.19992`).
  * **IRIS-HEP & Broader Ecosystem**: Anchored in the IRIS-HEP 2026 Statistical Ecosystem Blueprint (`arXiv:2609.19992`, Feickert & Galli 2026), plus Julia `HS3.jl` (`BAT.jl`), `zfit.hs3`, and the `spey-hs3` reinterpretation plugin.

---

### 2. Deep-Dive on `scipp-atlas/pyhs3`

* **Maintainers, Version & Maturity**:
  * Maintained under **`scipp-atlas`** (SCIPP / UC Santa Cruz / ATLAS / IRIS-HEP), led by **Giordon Stark (`kratsg`)** with contributions across the ATLAS/IRIS-HEP/Scikit-HEP community (incl. Matthew Feickert and HS3 spec collaborators).
  * Pure-Python (`>= 3.12`), distributed on [PyPI](https://pypi.org/project/pyhs3/) and conda-forge. Active pre-1.0 series (`0.2.0` → `0.3.0` → **`0.4.2`**).
* **Core Architecture**:
  * **Schema Validation**: **Pydantic** (`BaseModel`) parses and validates HS3 `v0.2` JSON (`Workspace`, `Metadata`, `ProductDomain`/`DomainAxis`, `ParameterSet`/`ParameterPoint`, `distributions`, `functions`, `data`, `likelihoods`, `analyses`, `misc`).
  * **DAG & Expressions**: **`rustworkx`** (Rust-backed Python graph library) resolves component DAG topology; **`SymPy`** (`pyhs3.generic_parse`) parses `generic_function` and `generic_dist` mathematical strings into symbolic trees.
  * **PyTensor Compilation Engine (`pytensor >= 2.33.0`)**: `ws.model(..., mode=...)` lowers the HS3 DAG into a **PyTensor** symbolic graph and compiles to multiple execution backends:
    * `CVM` / `FAST_RUN` (default optimized C/Python graph execution) and `FAST_COMPILE`
    * `NUMBA` (Numba CPU JIT)
    * **`JAX`** (`mode="JAX"` / `mode="jax"` + `pyhs3.jaxify`): transpiles the PyTensor graph directly into JAX/XLA expressions, unlocking `jax.jit`, reverse-mode AD (`jax.grad`), batch vectorization (`jax.vmap`), and GPU/TPU execution (respecting `jax.config.update("jax_enable_x64", True)` for FP64 HEP likelihoods).
* **Supported Components**:
  * `pyhs3.distributions`:
    * *Basic*: `GaussianDist`, `UniformDist`, `PoissonDist`, `ExponentialDist`, `LogNormalDist`, `LandauDist`
    * *Composite*: `MixtureDist`, `ProductDist`
    * *Binned/HistFactory*: `HistogramDist`, `HistFactoryDistChannel` (`histfactory_dist` with `normsys`, `histosys`, `normfactor`, `shapefactor`, `shapesys`, `staterror`, `lumi`, and standard HistFactory interpolation codes `code0`–`code4` / `interp_poly6_exp`; raises `UnknownInterpolationCodeError` on unknown codes)
    * *Analytic/Physics*: `GenericDist`, `PolynomialDist`, `BernsteinPolyDist`, `CrystalBallDist`, `AsymmetricCrystalBallDist`, `ArgusDist`
    * *CMS extensions (`pyhs3.distributions.cms`)*: `FastVerticalInterpHistPdf2Dist`, `FastVerticalInterpHistPdf2D2Dist`, `GGZZBackgroundDist`, `QQZZBackgroundDist` (using `CMS::` namespace)
  * `pyhs3.functions`: `ProductFunction`, `SumFunction`, `GenericFunction`, `InterpolationFunction`, and CMS `ProcessNormalizationFunction` (`CMS::ProcessNormalization`).
* **Minimization / Inference Scope**:
  * **`pyhs3` is a model/likelihood compiler & evaluator (`model.pdf(...)`, `model.logpdf(...)`), NOT a built-in Combine-style fitter/limits/toys engine.**
  * Users pair compiled `pyhs3` NLLs with external optimizers (`scipy.optimize.minimize`, `iminuit`, or JAX-native **`optimistix`**) and external inference packages (`everwillow` for JIT/vmap $CL_s$ limits, `spey-hs3` for reinterpretation).
* **ATLAS vs. CMS Coverage, Strengths & Gaps**:
  * *Strengths*: Pure-Python/zero-ROOT HS3 `v0.2` reference consumer; Pydantic schema validation; multi-backend PyTensor compilation (C, Numba, JAX/XLA/GPU + exact AD); validated against ROOT on ATLAS $VH \to WW$; actively adding CMS HZZ/RooFit classes (GitHub `#69`, `#109`).
  * *CMS & Architectural Gaps*:
    1. **No `RooMultiPdf` discrete profiling** (categorical model-index switching / envelope minimization is outside standard HS3 DAGs and continuous PyTensor graphs).
    2. **No `CMSHistFunc` / `CMSHistSum` / `CMSHistErrorPropagator`** (modern Combine v10/v11 binned stack) and **no analytic Barlow-Beeston-lite profiling** (`staterror` adds explicit per-bin NPs, degrading scaling at large $N_{\text{bins}}$).
    3. **Graph compilation scaling ("graph explosion")**: Unvectorized multi-channel HistFactory models with thousands of scalar `code4` nodes cause heavy PyTensor/JAX compile latency (an active optimization focus in `pyhs3`).
    4. **Pre-1.0 churn & Python 3.12+ stack** (`pytensor`, `sympy`, `jax`/`jaxlib`, external fitter glue).

---

### 3. Audit of `hep-combine`'s EXISTING HS3 Implementation

`hep-combine` **already has an extensive, live-ROOT-tested bidirectional HS3 `v0.2` implementation** — notably ahead of official CMS Combine `v11.1.0`/`main` — structured as **two codecs sharing one canonical registry & dialect classifier** (`src/workspace/declarative/schema.rs:1800-1890`, `ARCH-09`):

1. **Binned HistFactory HS3 `v0.2` Codec** (`src/hs3.rs`, lines 1–3422; plus `pyhf v1.0.0` & RFC 6902 patchsets in lines 3424–6021):
   * **Entry points**: `export_model_to_hs3_json`, `import_model_from_hs3_json`, `datacard_to_hs3` (`src/hs3.rs:1237,3038,5365`).
   * **Reads/Writes**: `metadata` (`hs3_version: "0.2"`), `distributions` (`histfactory_dist`, `gaussian_dist`/`normal_dist`, `bifurcated_gaussian_dist`/`bifur_gauss_dist`/`bifurkated_gaussian_dist`, `poisson_dist`), `functions` (`generic_function` for formula `rateParam`s, `YieldExpr`s, formula `constr`s), `data` (`binned`, plus reads `point`), `likelihoods`, `domains` (`product_domain` with finite JSON-safe bounds capped at `±1e6`), `parameter_points` (`default_values` with `const: true` auxiliary observables `*_obs` + `global_observables`), `analyses` (`parameters_of_interest`, `init`, `domains`, `likelihood`), and `misc.hep_combine` (for `< 1e-11` exact Combine round-trip parity).
   * **Modifiers**: Exports `normsys`, `histosys`, `normfactor`, `shapesys`, `staterror`; imports all 7 standard modifiers (`normsys`, `histosys`, `normfactor`, `shapefactor`, `shapesys`, `lumi`, `staterror`).
2. **Parametric / `RooWorkspace` HS3 `v0.2` Codec** (`src/workspace/declarative/hs3_io.rs`, 4,211 lines; `schema.rs`, 1,920 lines):
   * **Entry points**: `parse_hs3_json`, `export_hs3_json`, `export_hs3_json_typed`.
   * **Reads/Writes**: **All 42 `RooPdfDef` variants** (`PDF_SCHEMAS`) and **all 16 `RooFuncDef` variants** (`FUNC_SCHEMAS`) with compile-time exhaustive matching (`#[deny(clippy::wildcard_enum_match_arm)]`) and strict `check_allowed_keys` unknown-field rejection. Handles `unbinned` (inline or external ROOT/CSV/TSV), `binned`, and `point` data; snapshots (`is_snapshot`); `misc` (`categories`, `named_sets`, `discrete_params`, `snapshot_categories`); and HS3's `exp(-c*x)` sign convention for `exponential_dist` via automatic `__hs3_neg_*` formula wrapping/unwrapping (`hs3_io.rs:2826,3016`).
3. **CLI & API Integration**:
   * `src/main.rs`: `hep-combine hs3 <input> [--to-hs3 OUT] [--to-pyhf OUT] [--patch FILE] [--fit] [--limits]` (`main.rs:5434`); `inspect-workspace --export-hs3 OUT.json` (`main.rs:4136`); seamless auto-detection of binned & parametric `.hs3`/`.json` inputs across Combine CLI commands (`src/combine_cli/wave4.rs:697-820`).
   * `src/api.rs`: `WorkspaceModel::from_file` / `load_workspace` supports `.hs3`/`.json` (parametric), **but `api.rs` only exposes `export_pyhf` — no top-level `export_hs3` or `load_binned_hs3` facade yet** (`src/api.rs:19,37,412`).
   * **Dialect Split**: `classify_hs3_dialect` detects `BinnedHistFactory`, `ParametricWorkspace`, `Hybrid`, and `Empty`, but **neither importer handles `Hs3Dialect::Hybrid`** (each rejects the other dialect with cross-routing diagnostics).
4. **Existing Round-Trip & Interop Test Suite**:
   * `tests/wave3a_arch_schema.rs`:
     * Exhaustive 42-PDF / 16-Func schema integrity & alias collision tests (`L85–217`) + full TOML/HS3 round-trip (`L225+`).
     * **Live ROOT `RooJSONFactoryWSTool` bidirectional test** (`L1632–1959`, auto-skips if ROOT unavailable):
       * *Direction A1*: `hep-combine` parametric HS3 → live ROOT `importJSONfromString` → $|\Delta\text{NLL}| < 10^{-9}$.
       * *Direction A2*: `hep-combine` binned HistFactory HS3 → live ROOT `importJSONfromString` (`ModelConfig`, `model_sr`, `data_sr` verified).
       * *Direction B*: live ROOT exports 14 RooFit PDFs (`Gaussian`, `Exponential`, `SUM`, `BifurGauss`, `CBShape`, `CrystalBall`, `Bernstein`, `Polynomial`, `ArgusBG`, `Landau`, `Gamma`, `Poisson`, `Uniform`, `PROD`) → `hep-combine` `parse_hs3_json` + compile → $|\Delta\text{NLL}| < 10^{-9}$.
   * `tests/wave4_hs3_sl_morph.rs`: Rich multi-bin Combine model (asymmetric `lnN`, `lnU`, `gmN`, `rateParam`, formula `rateParam`, asymmetric `param`, `autoMCStats` BB-lite, shape morphing, multi-POI `YieldScale::Expr`, `constr`, `channel_mask`) round-trips through `src/hs3.rs` to `< 1e-11` NLL & analytic gradient parity and `< 1e-6` MLE/CLs parity, plus pure external HS3 without `misc`.
   * `tests/wave3_declarative.rs`: Lossless, fixed-point idempotent HS3 `v0.2` round-trip on 3 real binary `.root` CMS workspaces (`hgg_multipdf_ws.root`, `simul_2d_ws.root`, `t2w_parametric_ws.root`) + standalone external HS3 without `misc`.
   * `tests/wave1a_phys_interop.rs`: Per-parameter constraint edge cases, aux observable isolation (`PHYS-02`), named `generic_function` without explicit `parameters`.
   * **Missing**: **Zero live `pyhs3` round-trip tests** exist yet.

#### Concrete Schema & Representation Discrepancies vs. HS3 `v0.2` Spec & `scipp-atlas/pyhs3`

| # | Location in `hep-combine` | What `hep-combine` Currently Does | Why It Breaks / Diverges from `pyhs3` & Strict HS3 `v0.2` |
|---|---|---|---|
| **1** | `src/hs3.rs:162,415,432,1109`; `hs3_io.rs:3035,3258,3683` | Exports `generic_function` & `generic_dist` `expression` using ROOT positional syntax (`"@0 + 2.0*@1"`, `"-@0"`). | **`pyhs3` uses SymPy (`generic_parse`) and expects named variables** (`"mean + 2.0*sigma"`, `"-lam"`). SymPy cannot parse `@0`! (Note: `hep-combine` already converts named → `@0` on *import*, just not `@0` → named on *export*.) |
| **2** | `src/hs3.rs:502,489-495` | Emits `normsys` with `"interpolation": "AsymPow"` and non-standard per-bin arrays (`hi_bins`, `lo_bins`, `log_hi_bins`, `log_lo_bins`). | `pyhs3` expects standard HS3/HistFactory interpolation codes (`code0`/`code1`/`code4`/`code4p` — throws `UnknownInterpolationCodeError` on `"AsymPow"`) and scalar `hi`/`lo` per `normsys` sample modifier. |
| **3** | `src/hs3.rs:606,738-741,781,804,818,947,967,1064-1075,1120,1187-1189` | Embeds custom Combine fields directly inside normative HS3 objects (`channel`, `combine_sample`, `combine_morph`, `combine_role`, `bins`, `combine_gmn`, `combine_cell_stat`, `nominal_mean`, `ignored`, `combine_formula_constraint_name`, `parameter`/`bounds` in `global_observables`). | Violates HS3's rule that non-normative metadata belongs strictly under top-level `misc`, and fails strict Pydantic schema validators (`extra="forbid"`). |
| **4** | `src/hs3.rs:1064-1065` | Binned exporter writes `bifurcated_gaussian_dist` with `sigma_down`/`sigma_up`, while `hs3_io.rs:3791` writes `sigma_l`/`sigma_r`. | Internal inconsistency; external HS3 consumers expect `sigma_l`/`sigma_r` or `sigmaL`/`sigmaR`. |
| **5** | `src/hs3.rs:2513-2558` | Binned importer assumes *every* entry in `functions` is a `generic_function` with `"expression"`, ignoring `"type"`. | Fails on `pyhs3`/ROOT binned workspaces containing `product`, `sum`, `interpolation`, or `CMS::ProcessNormalization` in `functions`. |
| **6** | `src/hs3.rs:93` | Maps `Hs3DistKind::LogNormal` to `Hs3BinnedDistRole::Unsupported` (contradicting `schema.rs:1829`, which classifies `lognormal_dist` as a binned auxiliary). | Rejects valid `pyhs3`/HS3 binned workspaces using `lognormal_dist` constraints. |
| **7** | `src/hs3.rs:2196` | Hard-errors if `analyses[0].parameters_of_interest` is absent. | Many valid `pyhs3` workspaces omit `analyses` (specifying only `distributions` + `data` + `likelihoods` or `parameter_points`). |
| **8** | `src/workspace/declarative/schema.rs:208,933,1052,1499` | Parametric exporter emits un-namespaced snake_case (`double_crystalball_dist`, `roolognormal_dist`, `fast_vertical_interp_hist_dist`, `process_normalization`, `asym_pow`) and enforces strict `check_allowed_keys`. | `pyhs3` / HS3 `v0.2`–`v0.3` uses `crystalball_doublesided_dist`, `lognormal_dist`, and `CMS::`-namespaced types (`CMS::FastVerticalInterpHistPdf2`, `CMS::ProcessNormalization`, `CMS::GGZZBackground`, `CMS::QQZZBackground`). |
| **9** | `src/hs3.rs:3047`; `hs3_io.rs:107` | Strict `ver.starts_with("0.2")` version gate. | Will reject upcoming HS3 `v0.3` documents. |
| **10** | `src/hs3.rs:2848` | Maps HS3 `staterror` unconditionally to Gaussian analytic Barlow-Beeston-lite (`bb[b] = true`). | Matches Gaussian BB-lite at optimum, but diverges subtly when an external `pyhs3` workspace specifies `staterror` with `"constraint": "Poisson"` (gamma/Poisson MC-stat). |

---

### 4. Compatibility, Interoperability & Strategic Verdict

#### Bidirectional Interoperability Verdict
* **Direction 1 — CMS Datacard / `RooWorkspace` → `hep-combine` → HS3 `v0.2` → `pyhs3` (PyTensor → JAX/GPU)**:
  * **High-leverage strategic opportunity:** Because official CMS Combine `v11.1.0`/`main` still cannot export HS3 workspaces, **`hep-combine` can serve as the missing zero-ROOT CMS datacard / `.root` → HS3 `v0.2` compiler** bridging CMS analyses directly into `pyhs3` → PyTensor → JAX/XLA (AD, `vmap`, GPU) and `spey-hs3` — **without embedding JAX or GPU runtimes inside core Rust `hep-combine`**.
  * **Current readiness:** **Not drop-in today**, blocked primarily by `@0` formula export, `"interpolation": "AsymPow"`, inline `combine_*` keys on normative nodes, and `CMS::` type naming. All of these are clean, localized serialization fixes (no core solver rewrite needed).
  * **Intrinsic ceiling:** CMS constructs without HS3/`pyhs3` equivalents (`RooMultiPdf` discrete profiling, `CMSHistSum`/`CMSHistErrorPropagator` analytic BB-lite, custom `RooSpline1D`) cannot round-trip losslessly into `pyhs3` until upstream HS3/`pyhs3` adopts them (though binned `autoMCStats` cleanly maps to explicit `staterror` for `pyhs3`, and asymmetric `lnN` can map to `CMS::ProcessNormalization` or standard `normsys` `code4`).
* **Direction 2 — ATLAS / HEPData / `pyhs3` HS3 `v0.2` → `hep-combine` (Fast Native Rust Engine)**:
  * **Already largely working** for pure `histfactory_dist` and standard parametric HS3 `v0.2` workspaces, immediately giving `pyhs3`/ATLAS HS3 users **zero-JIT, ~40 ms native Rust fits, limits, impacts, and `rayon`-parallel toys** on CPU.
  * Fixing gaps #5–#9 makes `hep-combine` a near-drop-in high-speed native consumer for real-world HEPData/`pyhs3` JSON workspaces.

#### Concrete Prioritized Gap List for `hep-combine` → Seamless `pyhs3` Interop
* **P0 (Required for `hep-combine` → `pyhs3` acceptance)**:
  1. **Named expressions on HS3 export** (`src/hs3.rs`, `src/workspace/declarative/hs3_io.rs`): Rewrite `@0`, `@1`, … back to parameter names (e.g. `-lam`, `0.8 + 0.2 * sf_bkg`) when emitting `generic_function` and `generic_dist`.
  2. **Pure/Strict HS3 `v0.2` export hygiene** (`src/hs3.rs`): Move ALL `combine_*` / `channel` / `nominal_mean` / `ignored` / `log_hi` / `hi_bins` extensions out of normative objects into top-level `misc.hep_combine` (keep reading legacy inline fields for backward compat); emit standard `code4` (or `CMS::ProcessNormalization` option) instead of `"interpolation": "AsymPow"`, emit standard `histosys` interpolation code, and split/encode per-bin `lnN` cleanly (e.g. via `histosys` or `CMS::ProcessNormalization`).
  3. **Canonical HS3 & `CMS::` type alignment** (`src/workspace/declarative/schema.rs`, `hs3_io.rs`): Emit `crystalball_doublesided_dist` and `lognormal_dist` (preserving aliases on import), emit `sigma_l`/`sigma_r` consistently in `src/hs3.rs`, and add `CMS::FastVerticalInterpHistPdf2`, `CMS::FastVerticalInterpHistPdf2D2`, `CMS::ProcessNormalization` aliases (both import & optional `CMS::` export).
* **P1 (Required for `pyhs3` / HEPData → `hep-combine` robustness)**:
  4. **Support `product`, `sum`, `interpolation`, and `CMS::ProcessNormalization` inside `functions` in `src/hs3.rs`** (instead of assuming every function is `generic_function`), plus support `lognormal_dist` auxiliary constraints (`src/hs3.rs:93`) and Poisson `staterror` constraint fidelity.
  5. **Allow missing `analyses` / `parameters_of_interest`** in `import_model_from_hs3_json` (fall back to CLI `--poi` or first `normfactor` when `analyses` is omitted).
  6. **Expose HS3 in `src/api.rs`** (`export_hs3`, `load_binned_hs3`) and add a **live `pyhs3` round-trip integration test** alongside `live_root_roojsonfactorywstool_roundtrip_if_available` in `tests/wave3a_arch_schema.rs` (testing both `hep-combine -> pyhs3 (CVM & JAX)` and `pyhs3 -> hep-combine` NLL parity).
* **P2 (Forward-looking)**:
  7. **HS3 `v0.3` version support** (`0.2` + `0.3` parser compatibility) and **unified `Hs3Dialect::Hybrid` loading** (combining `histfactory_dist` channels with parametric PDFs in one likelihood).

#### Division of Labor: What Belongs in `hep-combine` vs. `pyhs3`

| Capability | `hep-combine` (Rust, zero-ROOT, zero-JIT) | `scipp-atlas/pyhs3` (Python, Pydantic + PyTensor) |
|---|---|---|
| **CMS datacard & binary `.root` `RooWorkspace` ingestion + linting** | **Core ownership** (`datacard`, `hep-root`, `validate`/`lint`) | Out of scope (expects pre-serialized HS3 JSON) |
| **HS3 `v0.2` serialization bridge (CMS → HS3 & HS3 → native fits)** | **Core ownership** (strict HS3 export/import + `pyhf` codec) | Core HS3 consumer/validator (Pydantic + `rustworkx`) |
| **Fast CPU inference (fits, CLs limits, impacts, `HybridNew` toys, `signal-grid`)** | **Core ownership** (exact analytic grads, Krylov HVP, `rayon`, 0 ms JIT) | Delegated to external fitters (`iminuit`/`scipy`/`optimistix`/`everwillow`) |
| **CMS-specific non-DAG / analytic features (`RooMultiPdf`, analytic BB-lite, `CMSHistSum`)** | **Core ownership** (native Combine parity) | Unsupported / partial (explicit per-bin `staterror`, no `RooMultiPdf`) |
| **Symbolic AD, XLA/JAX compilation, `vmap`, GPU/TPU & ML-coupled likelihoods** | **Delegate via HS3 export** (do not bloat pure safe Rust core with XLA/CUDA) | **Core ownership** (PyTensor → C / Numba / JAX / GPU) |
