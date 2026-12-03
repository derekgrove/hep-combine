# Independent External Review 04 — Scientific UX, Workflows, Diagnostics & Plotting (`combine-fit v0.5.0`)

> **Reviewer Persona:** Senior LHC Analysis Convenor (CMS/ATLAS) & Modern CLI / Scientific Developer-Tooling UX Designer (Cargo / Ruff / uv standard)  
> **Target Codebase:** `combine-fit v0.5.0` (`/Users/derekgrove/Code/combine-fit`, commit `d5c0003` on `wave-2`)  
> **Scope Audited:** `src/main.rs`, `src/combine_cli.rs`, `src/lint.rs`, `src/validate/{mod,model_checks,official,output,structure}.rs`, `src/fit.rs`, `src/model.rs`, `src/diagnostics.rs`, `src/pulls.rs`, `src/impacts.rs`, `src/fast_scan.rs`, `src/snapshot.rs`, `src/postfit_shapes.rs`, `src/plots/{mod,axes,canvas,contour,gof,grid,scan,toys,viridis}.rs`, `src/toys/{mod,hybrid_new}.rs`, `src/datacard.rs`, `src/physics_model/declarative.rs`, `src/lib.rs`, `Cargo.toml`, `README.md`.  
> **Reference Context:** `research/combine/03_UX_AND_WORKFLOW_ATLAS.md`, `research/combine/04_QUIRKS_GOTCHAS_AND_TECH_DEBT.md`.

---

## Executive Summary

`combine-fit v0.5.0` has already solved several of CMS Combine's most notorious architectural problems: zero ROOT/CMSSW runtime installation, single-command `impacts` and `breakdown`, analytic Barlow–Beeston-lite gradients with sub-second fits, exact bug fixes for Combine's broken `compatAsym` pulls and `plot1DScan.py` boundary intervals, and a clean zero-ROOT vector plotting engine (`usvg`/`resvg`/`svg2pdf`).

However, auditing `v0.5.0` as an external LHC convenor and modern CLI UX engineer reveals a sharp split: **the statistical engine is far ahead of its user experience**. Several critical `P0` bugs from Wave 2 integration and legacy SUSY assumptions remain live in `src/main.rs`, `src/plots/mod.rs`, `src/toys/hybrid_new.rs`, and `README.md` (including **7 broken Quick-Start commands in `README.md`**, a **non-existent merge command emitted by `batch-script`**, a **silent 0-plot failure on >60-bin non-SUSY cards**, and **hardcoded `process.contains("SMS")` signal filtering**). Beyond bugs, the native CLI has grown organically to 26 subcommands without a unified flag grammar, blinding safety rails, cryptographic provenance, rustc-grade source diagnostics, or migration tooling. Fixing the `P0` defects before Wave 3 and building the `P1`–`P2` workflows below is what turns `combine-fit` from "a faster Combine reimplementation" into **the tool LHC physicists actively campaign to switch to**.

### Findings Overview

| ID | Title | Category | Priority | Effort | Horizon | Primary Location(s) |
|---|---|---|---|---|---|---|
| **REV-UX-01** | Broken `README.md` Quick-Start commands, stale capability claims, and broken `batch-script` worker/merge output | `BUG / HARDENING` | `P0` | `S` | `Pre-Wave-3` | `README.md:31-38,520`; `src/toys/hybrid_new.rs:1261-1385`; `src/main.rs:100,2469-2484` |
| **REV-UX-02** | Replace hand-rolled CLI parser with unified flag grammar, shared arg groups, `--version`, per-command `--help`, typo hints & completions | `UX / ERGONOMICS` | `P0` | `L` | `Pre-Wave-3` | `src/main.rs:53-660,1158,1280,1863-1974,2553-2586`; `src/impacts.rs:241-243` |
| **REV-UX-03** | Clean `stdout`/`stderr` stream separation, TTY-aware parallel progress bars & `SIGINT` checkpoint/resume | `UX / ERGONOMICS` | `P1` | `M` | `Wave-3` | `src/lib.rs:60-66`; `src/main.rs:843-1510`; `src/impacts.rs:272-323` |
| **REV-UX-04** | Unforgeable blinding guardrails across all commands, project-level blinding lock (`combine-fit.toml`), and dataset provenance banners | `BEYOND-COMBINE` | `P0` | `M` | `Pre-Wave-3` | `src/main.rs:231,1001,1101-1335,1833-1903`; `src/combine_cli.rs:1903-1937` |
| **REV-UX-05** | Cryptographic provenance manifests embedded in JSON, SVG & PDF metadata + `inspect` / `replay` verification | `BEYOND-COMBINE` | `P1` | `M` | `Wave-3` | `src/main.rs:663-672,1052-2548`; `src/plots/canvas.rs:896-955`; `src/snapshot.rs:31-68` |
| **REV-UX-06** | Single-command pre-approval dossier (`combine-fit report`) & declarative `combine-fit.toml` project manifest | `BEYOND-COMBINE` | `P1` | `L` | `Wave-3` | `src/main.rs:188-523,1067-1180`; `src/diagnostics.rs` |
| **REV-UX-07** | `rustc`/Ruff-grade source-annotated datacard diagnostics, `--explain <RULE>`, rule filtering, mixed-card shape checks & safe `--fix` | `UX / ERGONOMICS` | `P1` | `M` | `Pre-Wave-3` | `src/validate/{mod,output,official,model_checks}.rs`; `src/lint.rs`; `src/main.rs:796-807,965-990` |
| **REV-UX-08** | Automated fit-failure autopsy engine (`FIT001`–`FIT004`) pinpointing offending bins, flat eigenvectors, kinks & secondary minima | `BEYOND-COMBINE` | `P1` | `M` | `Wave-3` | `src/fit.rs:643-666,736-845`; `src/model.rs:1715-1736`; `src/fast_scan.rs:10-120` |
| **REV-UX-09** | Universal `--dry-run` execution plan & built-in `combine-fit diff-combine` parity verifier with discrepancy explanations | `BEYOND-COMBINE` | `P2` | `M` | `Wave-3` | `src/main.rs:188-523,833-948`; `README.md:918-920`; `Cargo.toml:14` |
| **REV-UX-10** | Fix 5 live SUSY-hardcoded & visual-occlusion plotting bugs (0-plot bug >60 bins, `"SMS"` signal filter, TChiWZ x-axis, unconstrained pulls, bar overlap) | `BUG / HARDENING` | `P0` | `M` | `Pre-Wave-3` | `src/main.rs:741-758,1102-1133`; `src/plots/mod.rs:55-87,593,695,910,964-995,1144-1147`; `src/diagnostics.rs:1243-1276` |
| **REV-UX-11** | Publication-grade `PlotTheme`: CMS/ATLAS/Generic headers, Petroff/Okabe–Ito colorblind-safe palettes, ratio arrows, pagination & collision-free layout | `UX / ERGONOMICS` | `P1` | `L` | `Wave-3` | `src/plots/{mod,scan,contour,gof,toys,axes,canvas}.rs`; `src/main.rs:1501,1671,2325` |
| **REV-UX-12** | Zero-dependency offline interactive HTML/SVG inspector (`--out *.html`) for datacards, covariances, pulls, impacts & scans | `BEYOND-COMBINE` | `P2` | `L` | `Wave-4` | `src/plots/canvas.rs:896-955`; `src/plots/mod.rs`; `src/diagnostics.rs` |
| **REV-UX-13** | Legacy script migrator (`combine-fit translate` / `migrate`) converting Combine/T2W/combineTool bash rituals into native CLI + `model.toml` | `BEYOND-COMBINE` | `P1` | `L` | `Wave-3` | `src/combine_cli.rs:108-152`; `src/physics_model/declarative.rs`; `src/main.rs` |
| **REV-UX-14** | `combine-fit doctor` environment, build-feature, `$PATH`/symlink & card-readiness preflight checker | `UX / ERGONOMICS` | `P2` | `S` | `Pre-Wave-3` | `src/main.rs:1134-1138,1512-1516`; `Cargo.toml:30-33` |
| **REV-UX-15** | Restructured, CI-verified physics workflow recipes & versioned JSON schema catalog | `UX / ERGONOMICS` | `P2` | `M` | `Wave-3` | `README.md:1-922`; `src/main.rs:1052-2548`; `src/snapshot.rs:27`; `src/toys/mod.rs:55` |
| **REV-UX-16** | Fast interactive nuisance triage: `pulls` from saved JSON + filters/plots, parallel `impacts` + `--approx hesse` + orthogonal global-observable impacts | `BEYOND-COMBINE` | `P2` | `M` | `Wave-3` | `src/main.rs:280-294,345-353,1145-1180,1306-1335`; `src/pulls.rs:628-910`; `src/impacts.rs:222-330` |

---

## 1. Native CLI Architecture, Ergonomics & Documentation Integrity

### REV-UX-01: Broken `README.md` Quick-Start Commands, Stale Claims, and Broken `batch-script` Output

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `README.md:31-38, 81, 173, 260, 303-304, 520`; `src/main.rs:100, 503-522, 2469-2484`; `src/toys/hybrid_new.rs:1261-1271, 1340-1366, 1372-1394`.
- **Combine's Concession:** Combine's own official tutorials (`standardflow.md`, `unfolding_exercise.md`) and `combineTool.py` presets (`opts.py`) suffer from chronic doc-vs-code drift and broken copy-paste commands (`research/combine/03_UX_AND_WORKFLOW_ATLAS.md:315, 361-363`). First-time evaluators lose trust immediately when the very first Quick-Start block fails.
- **Current `v0.5.0` State:**
  1. **7 of 8 Wave-2 commands in `README.md:31-38` fail `parse_args` on first try:**
     - `README.md:31`: `combine-fit contour card.txt -P multiSignalModel --pois r1,r2 --out c2d.pdf` → `-P` lacks `--`, so `src/main.rs:590` pushes `-P` and `multiSignalModel` into `positional`, failing with `contour: expected one card` (actual flag is `--model`).
     - `README.md:32`: `combine-fit unfold card.txt --reg tikhonov --scan-delta --out unfold.json` → `--reg`, `--scan-delta`, and `--out` are all rejected as unknown options, and required `--pois` is omitted (actual flags: `--pois ... --order 2 --scan-deltas ... --json`).
     - `README.md:33`: `combine-fit abcd card.txt --spec abcd.toml --out abcd.json` → `--out` is unknown (actual flag: `--json`).
     - `README.md:34`: `combine-fit hybrid-limits card.txt --lhc-mode LHC-limits --toys 2000 --plot h.pdf` → `--lhc-mode` is unknown (actual flag: `--test-stat LHC`).
     - `README.md:35`: `combine-fit feldman-cousins card.txt --cl 0.90 --toys 1000 --out fc.json` → `--out` is unknown (actual flag: `--json`).
     - `README.md:37`: `combine-fit lee scan.json --reference-z 1.0 --out lee.json` → `--reference-z` and `--out` are unknown (actual flags: `--c0`, `--json`).
     - `README.md:38`: `combine-fit batch-script card.txt --scheduler slurm --jobs 20 --out batch/` → `--scheduler` and `--jobs` are unknown, and required `--grid-points` is omitted (actual flags: `--backend slurm --jobs-per-point 20 --grid-points ...`).
  2. **Contradictory stale claims in `README.md`:** Line `520` still lists `constr`, `nuisance edit`, and `toy-based (HybridNew) limits` under `Not yet:`, directly contradicting lines `34, 72, 81`. Lines `173, 260, 303-304` still state `-M HybridNew`, `rgx{...}`, `allConstrainedNuisances`, `prop_bin*`, `--saveNLL`, and `--saveToys` are refused in `combine-fit combine`, contradicting `src/combine_cli.rs:112-149`.
  3. **Broken `batch-script` artifacts (`src/toys/hybrid_new.rs` & `src/main.rs`):**
     - `src/toys/hybrid_new.rs:1359-1366` prints a **`merge_command` for a subcommand that does not exist**:
       ```sh
       "combine-fit" hybrid-grid merge --inputs "out/name_r*.json" --output "out/name_merged.json" --cl 0.95 --rule CLs
       ```
       `hybrid-grid` is absent from `COMMANDS` (`src/main.rs:188-523`); the actual subcommand is `hybrid-limits --from-grid ...`, and quoting `"out/name_r*.json"` prevents shell glob expansion!
     - `src/main.rs:2469-2484` overrides `bundle.worker_script` when `--command` is supplied by unconditionally appending Combine-mode flags (`--singlePoint "$R_VAL" -s "$SEED" --saveGrid "$GRID_OUT"`), breaking any native command template like `--command "combine-fit hybrid-limits card.txt"`.
     - `BatchBundle::write_to_dir` (`src/toys/hybrid_new.rs:1261-1271`) writes `run_<name>.sh` without setting Unix executable permissions (`0o755`), does not create `{out}/logs/` (causing `condor_submit` to fail immediately because HTCondor requires the log directory to pre-exist for `output = {out}/logs/...` at line `1377`), and emits `should_transfer_files = YES` (`line 1383`) without `transfer_input_files` (breaking non-shared-FS worker nodes).
     - `USAGE` (`src/main.rs:100`) documents only 5 of `batch-script`'s 16 accepted flags (`src/main.rs:503-522`).
- **Recommended Superior Implementation:**
  - **Today:**
    ```sh
    $ combine-fit unfold card.txt --reg tikhonov --scan-delta --out unfold.json
    combine-fit: unfold: unknown option --reg
    # ...followed by 133 lines of USAGE...

    $ combine-fit batch-script --backend condor --grid-points 0.5,1.0 --out batch/
    # prints: merge: "combine-fit" hybrid-grid merge --inputs "batch/hybrid_grid_r*.json" ...
    $ combine-fit hybrid-grid merge ...
    combine-fit: unknown command hybrid-grid
    ```
  - **Proposed:**
    1. Fix all 7 Quick-Start lines and stale capability sections in `README.md`, and list all `batch-script` options in help.
    2. Fix `generate_batch_script` (`src/toys/hybrid_new.rs:1359-1366`) to emit a real executable merge command using unquoted shell glob expansion (or add a dedicated `hybrid-limits --from-grid <GLOB_OR_DIR>` handler that expands globs natively in Rust!), e.g.:
       ```sh
       combine-fit hybrid-limits --from-grid batch/hybrid_grid_r*.json --grid-out batch/hybrid_grid_merged.json --cl 0.95 --rule CLs
       ```
    3. In `BatchBundle::write_to_dir`, create `{out}/logs`, set `0o755` permissions on `worker_filename` (on `#[cfg(unix)]`), support placeholder substitution (`{r}`, `{seed}`, `{out}`) in `--command` (falling back safely to Combine flags only when the template invokes `combine`), and emit `transfer_input_files = <card>, <resolved_shapes_files>` plus forward `--model`/`--po`/`--model-file`/`--mask`/`--mass` into `BatchConfig`!
    4. Add an integration test (`tests/cli_docs_smoke.rs`) that extracts every `combine-fit ...` snippet from `README.md` and verifies it parses cleanly (and executes `batch-script` + `merge_command` end-to-end on a temp fixture).
- **Verification Criteria:**
  - Every `combine-fit` invocation in `README.md` passes CLI parsing in CI with zero unknown-option errors.
  - `BatchBundle::write_to_dir` creates executable `run_*.sh`, creates `logs/`, and its emitted `merge_command` runs verbatim against generated worker outputs and exits `0`.

---

### REV-UX-02: Unified `clap`-Grade Native CLI Grammar, Shared Option Groups, `--version`, Per-Command Help & Shell Completions

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P0`
- **Effort:** `L`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/main.rs:53-660, 872-893, 930-948, 1077, 1158, 1280-1283, 1863-1864, 1973-1974, 2553-2586`; `src/impacts.rs:241-243`; `Cargo.toml:16-28`.
- **Combine's Concession:** Combine's two-pass Boost CLI mixes camelCase, kebab-case, single-dash multi-char options (`-t-1`), silent option-ignoring across methods, and inconsistent flag names (`--algo` vs `--algorithm`, `--input` vs positional args).
- **Current `v0.5.0` State:** `src/main.rs` uses a 600-line hand-rolled `COMMANDS` table and loop (`parse_args`, lines `575-660`) that has accumulated severe inconsistencies across 26 subcommands:
  1. **Missing CLI table stakes:** No `--version` / `-V` (`combine-fit --version` prints `unknown command --version` + 133 lines of `USAGE` and exits `2`); no per-subcommand help (`combine-fit scan --help` dumps all 26 commands at `main.rs:2568-2571`); no `--` end-of-options sentinel; no short flags (`-o`, `-m`, `-q`, `-v`); any single-dash flag like `-m 125` or `-P model` is silently pushed into `args.positional` (`main.rs:590-593`), producing confusing `"expected one card"` errors!
  2. **Output flag fragmentation across commands:**
     - Plot output is `--out FILE` on `scan` (`main.rs:365`) and `contour` (`main.rs:469`), but `--plot FILE` on `gof` (`main.rs:381`) and `hybrid-limits` (`main.rs:420`).
     - `--out` means a **directory** on `diagnostics`/`impacts`/`batch-script`, a **ROOT file** on `postfit-shapes`, a **JSON file** on `toys`, a **datacard** on `combine-cards`, and a **plot** on `scan`/`contour`/`plot-*`.
     - JSON output is `--json FILE` on 13 commands, `--out FILE` on `toys` (`main.rs:486`), and `--format json` (stdout only, no file flag!) on `pulls` (`main.rs:349, 1325`).
     - `--format` means image format (`pdf|png|svg`) on `diagnostics`/`impacts`, but text table format (`text|markdown|latex|json`) on `pulls` (`main.rs:139`).
  3. **Inconsistent availability of core model/fit flags:**
     - `breakdown` (`main.rs:319`), `fast-scan` (`main.rs:322`), `postfit-shapes` (`main.rs:334`), `pulls` (`main.rs:345`), and `gof` (`main.rs:375`) **all omit `--model`, `--po`, `--model-file`, and `--mask`** — making it impossible to run pulls, GoF, or breakdowns on any `PhysicsModel` or channel-masked analysis!
     - `limits`, `significance`, `diagnostics`, `impacts`, and `abcd` accept `--r-min` but **not `--r-max`**.
     - `diagnostics` (`main.rs:1077`) and `postfit-shapes` (`main.rs:1283`) accept `--toys N` but have **no `--seed` flag** (hardcoding `seed: 1`).
     - Only `fit`, `diagnostics`, and `postfit-shapes` accept `--freeze`; and `postfit-shapes` (`main.rs:1280`) bypasses `apply_native_freezes` / the Combine v11 `selector` engine (`rgx{}`, `allConstrainedNuisances`, `prop_bin*`), while omitting `--freeze-groups` altogether.
     - `hybrid-limits` (`main.rs:1863-1864`) and `feldman-cousins` (`main.rs:1973-1974`) ignore `model.bounds` (hardcoding `r_min = 0.0`, `r_max = 20.0` / `5.0`).
     - `impacts` (`src/impacts.rs:241-243`) checks `if r_min != 0.0`, so explicitly passing `--r-min 0` on a physics model whose default lower bound is negative (e.g., `r_ggH[1,-2,5]`) is **silently ignored**!
  4. **Overloaded flags & missing typo hints:** `--groups` takes a TOML file path on `diagnostics` vs. a comma-separated nuisance group list on `breakdown` (`main.rs:133`); `--breakdown` takes nuisance groups on `scan` vs. `label=file.json` overlays on `plot-scan` (`main.rs:153`). Typing a Combine muscle-memory flag (`--rMin`, `--expectSignal`, `--freezeParameters`) produces a bare `unknown option` error + 133-line USAGE wall instead of a targeted `"did you mean --r-min?"` hint.
- **Recommended Superior Implementation:**
  - Migrate `src/main.rs` to declarative `clap` v4 derive structs (or an equivalent zero-macro typed arg schema if compile-time minimalism is preferred, though `clap` with `default-features = false, features = ["std", "derive", "help", "usage", "error-context", "suggestions"]` adds minimal weight and gives Cargo/Ruff/uv-grade UX immediately) with **composable shared arg structs** flattened onto every model-consuming subcommand:
    - `ModelArgs`: `--mass / -m` (default `120` with note, or configurable in `combine-fit.toml`), `--model`, `--po`, `--model-file`, `--mask`, `--freeze`, `--freeze-groups`, `--fix`, `--r-min`, `--r-max`.
    - `OutputArgs`: consistent `--json <FILE>` (or `-` for stdout), `--plot <FILE>` (extension sets format), `--out / -o <DIR|FILE>` strictly for primary artifact / bundle output. Rename `diagnostics --groups` → `--plot-groups` (keeping `--groups` as a deprecated alias with a warning) and `plot-scan --breakdown` → `--overlay` (keeping `--breakdown` for quadrature labels).
    - `GlobalArgs`: `--version / -V`, `--quiet / -q`, `--verbose / -v`, `--color auto|always|never`.
    - **Combine-muscle-memory hint table:** On unknown native flags matching known Combine flags (`--rMin` → `--r-min`, `--rMax` → `--r-max`, `--expectSignal` → `--expect-signal`, `--freezeParameters` → `--freeze`, `--freezeNuisanceGroups` → `--freeze-groups`, `--PO` → `--po`, `-P` → `--model` / `--pois`, `--LHCmode` → `--test-stat`), emit a 2-line targeted suggestion:
      ```text
      error: unexpected argument '--rMin' found

        tip: in native mode use '--r-min' (or run 'combine-fit combine ...' for Combine flags)

      Usage: combine-fit fit <CARD> [OPTIONS]
      For more information, try '--help'.
      ```
    - Pass `r_min: Option<f64>` (not `f64` defaulting to `0.0`) into `impacts::impacts` so `--r-min 0` explicitly overrides negative model bounds.
    - Add `combine-fit completions <bash|zsh|fish|elvish>` (`clap_complete`) and document standardized exit codes (`0`: ok, `1`: runtime/fit failure, `2`: CLI usage error, `3`: validation/lint findings, `4`: blinding policy block).
- **Verification Criteria:**
  - `combine-fit --version` exits `0` with `combine-fit 0.5.x`.
  - `combine-fit <subcmd> --help` prints focused help (<35 lines) for that subcommand only.
  - All 15 model-consuming subcommands (`fit`, `limits`, `significance`, `diagnostics`, `impacts`, `breakdown`, `fast-scan`, `postfit-shapes`, `pulls`, `scan`, `gof`, `unfold`, `hybrid-limits`, `feldman-cousins`, `contour`, `toys`, `abcd`) accept `ModelArgs` uniformly.
  - Passing `--rMin -5` on native `fit` suggests `--r-min` in stderr without dumping all 26 commands; passing `--r-min 0` to `impacts` on a `[-5, 5]` model clamps `r >= 0`.

---

### REV-UX-03: Clean `stdout`/`stderr` Separation, Live Parallel Progress & `SIGINT` Checkpoint/Resume

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/lib.rs:60-66`; `src/main.rs:843-863, 999, 1053, 1141, 1216, 1317, 1456, 1510, 1893`; `src/impacts.rs:272-323`; `src/toys/hybrid_new.rs`.
- **Combine's Concession:** Combine mixes RooFit/Minuit2 banners, warnings, and results onto `stdout` (causing `combineCards.py ... &> card.txt` to corrupt datacards with stderr warnings!) and provides zero progress/ETA feedback during 30-minute toy runs.
- **Current `v0.5.0` State:**
  - `combine_fit::print` (`src/lib.rs:61-63`) writes all diagnostic logs to `stdout` (`println!`), forcing `pulls_cmd` (`src/main.rs:1317`) to suppress all logs with `&combine_fit::quiet` just so `combine-fit pulls card.txt --format json | jq` doesn't corrupt JSON! Meanwhile `combine-cards` (`src/main.rs:1218`) prints card text to `stdout`, and `apply_native_physics_and_masks` (`src/main.rs:843-863`) prints `"physics model ..."` directly to `stdout` regardless of whether structured output is requested.
  - Long parallel workloads (`impacts`, `hybrid-limits --toys 5000`, `feldman-cousins`, `gof --toys 1000`, `contour --points 400`) print nothing until completion or spam unbuffered lines with no ETA, throughput, or failed-fit counter, and pressing `Ctrl-C` loses 100% of completed toys/grid points.
- **Recommended Superior Implementation:**
  - **Stream contract (Cargo/Ruff/uv convention):**
    - `stdout`: **only** primary structured data (`--json -`, `pulls --format json|markdown|latex`, `combine-cards` without `--out`, final summary tables).
    - `stderr`: all progress logs, solver steps, warnings, `"wrote <path>"` notices, and live TTY progress bars (`--progress auto|bar|plain|none`; disabled automatically when `!stderr.is_terminal()` or `--quiet`).
  - **Rich parallel telemetry:** Pass an atomic `ProgressReporter` trait (replacing `&dyn Fn(&str)` for batch loops) tracking `(completed, total, failed, elapsed)` to render a single clean stderr line on TTYs:
    ```text
    [hybrid-limits] r=0.842  ████████████░░░░  1420/2000 toys (312 toys/s, 0 failed, ETA 1.9s)
    ```
  - **Graceful `SIGINT` checkpointing:** For `hybrid-limits --grid-out`, `feldman-cousins`, and `impacts`, register a minimal Ctrl-C flag checked between grid points/NPs so pressing `Ctrl-C` flushes all completed points atomically (`tmp` → `rename`) and prints the exact `--from-grid` / `--resume` command to continue without losing cluster walltime.
- **Verification Criteria:**
  - Piping `combine-fit fit card.txt --model multiSignalModel --po map=.*/sig:r --json - | jq .` succeeds with valid JSON on `stdout` and all logs on `stderr`.
  - Non-TTY runs emit clean single-line plain summaries (no `\r` ANSI escape garbage in Slurm/Condor `.err` logs).

---

## 2. Unforgeable Blinding Safety, Cryptographic Provenance & Pre-Approval Bundles

### REV-UX-04: Unforgeable Blinding Guardrails, Project-Level Blinding Lock & Dataset Provenance Banners

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/main.rs:120, 231, 1001, 1101-1133, 1151, 1286-1289, 1318, 1833-1903, 2395`; `src/datacard.rs:258-281`; `src/combine_cli.rs:1903-1937`.
- **Combine's Concession:** Combine makes accidental unblinding perilously easy: default `AsymptoticLimits` (`--run both` and even `--run expected`!) fits real observed data (`asimovDatasetWithFit`), `HybridNew --LHCmode LHC-limits` fits observed data by default, and even Combine's own official `unfolding_exercise.md:186` accidentally omitted `-t -1` in its "pre-unblinding" `Impacts` command (`research/combine/03_UX_AND_WORKFLOW_ATLAS.md:192, 345-346`).
- **Current `v0.5.0` State:**
  - Across all 26 native subcommands, **`--blind` exists ONLY on `limits` (`src/main.rs:231`)**!
  - `fit`, `diagnostics`, `pulls`, `breakdown`, `scan`, `contour`, `gof`, `unfold`, `feldman-cousins`, `abcd`, and `postfit-shapes` **unconditionally evaluate and display observed data** — none of them even offer `--blind` or `--expected`!
  - Even worse, `combine-fit hybrid-limits card.txt --expected` (`src/main.rs:1833, 1867-1895`) **still computes and prints `observed r < ...`** on real observed data!
  - `impacts --expected` (`src/main.rs:1151`) uses pre-fit Asimov, but there is no `--blind` mode (which in CMS `plotImpacts.py --blind` fits real data for nuisance pulls/constraints while **redacting $\hat{r}$** from both stdout and plot title!).
  - No project-level blinding lock exists to protect a whole analysis directory during the months between WG setup and PAG unblinding approval.
- **Recommended Superior Implementation:**
  1. **Universal blinding semantics across all inference commands:**
     - `--blind` (pre-fit Asimov at `--expect-signal <R>`, default `0` for limits/GoF, `1` for fits/impacts/scans/unfolding; **never reads `n_obs` into any fit or plot**).
     - `--blind-poi` (fits real data or CR-only masked data to inspect nuisance pulls, constraints, and `fit_b` compatibility while redacting POI MLEs $\hat{\mu}$, observed limits, and SR data points — matching CMS's mandatory pre-unblinding review mode).
     - Fix `hybrid-limits --blind` so observed data are never touched and `observed` is omitted (`null`) in stdout/JSON.
  2. **Project-level blinding lock (`.combine-fit.toml` / `COMBINE_FIT_BLIND`):**
     ```toml
     # .combine-fit.toml (checked into analysis Git repo!)
     [blinding]
     policy = "strict"               # "strict" | "cr-only" | "unblinded"
     signal_regions = ["SR_*"]       # auto-masked when policy = "cr-only"
     asimov_signal = 1.0
     ```
     - **Today vs Proposed:**
       ```sh
       # Today: silently unblinds and prints observed r and SR data!
       $ combine-fit diagnostics card.txt --out diag/
       r = 1.842 -0.61/+0.68 ...

       # Proposed (with .combine-fit.toml policy = "strict"):
       $ combine-fit diagnostics card.txt --out diag/
       error[BLIND001]: unblinded run blocked by blinding lock (.combine-fit.toml: policy = "strict")
         note: observed data in 'card.txt' may not be fitted while policy = "strict"
         help: run blinded with pre-fit Asimov:  combine-fit diagnostics card.txt --blind --out diag/
         help: run CR-only (masking SR_*):       combine-fit diagnostics card.txt --blind-poi --mask SR_* --out diag/
         help: override explicitly (logged):     combine-fit diagnostics card.txt --unblind --out diag/
       # exit code 4
       ```
  3. **Unmistakable dataset & blinding badges everywhere:**
     - Terminal header: `[BLINDED: pre-fit Asimov, r=1]` vs `[UNBLINDED: real observed data]` vs `[A-POSTERIORI EXPECTED: nuisances fitted to observed data]`.
     - Every JSON output includes `"blinding": {"mode": "blind"|"blind_poi"|"unblinded", "observed_data_used": bool, "asimov": "a-priori"|"a-posteriori"|null}`.
     - Every plot rendered under `--blind` / `--blind-poi` stamps a clean corner badge (`"Blinded (Asimov, r=1)"` or `"POI Blinded"`) so a blinded figure can never be mistaken for an unblinded paper plot (and vice versa).
  4. **Compatibility mode safety:** `combine-fit combine` keeps exact Combine flags, emits a `stderr` warning whenever `--run expected` (without `--noFitAsimov`) fits real data, and enforces `COMBINE_FIT_BLIND=1` when set by an analysis group's CI/environment.
- **Verification Criteria:**
  - Under `[blinding] policy = "strict"`, every inference subcommand exits `4` unless `--blind`, `--blind-poi`, or `--unblind` is passed; mutating `observation` in the card produces bit-identical output under `--blind`.
  - `hybrid-limits --blind` never evaluates `q_obs` on real data and outputs `"observed": null`.

---

### REV-UX-05: Cryptographic Provenance Manifests Embedded in JSON, SVG & PDF Outputs (`inspect` / `replay`)

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/main.rs:663-672, 1052, 1101, 1164, 1477, 1944, 2001, 2156, 2413, 2543`; `src/plots/canvas.rs:896-955`; `src/snapshot.rs:31-68`; `src/postfit_shapes.rs`.
- **Combine's Concession:** Combine outputs (`higgsCombine*.root`, `fitDiagnostics*.root`, `impacts.pdf`, `scan.pdf`) contain no input file hashes, no datacard fingerprint, no CLI argv, and no blinding flag — leading to chronic CMS ARC horror stories of stale plots in Analysis Notes whose provenance can no longer be reproduced 3 weeks later.
- **Current `v0.5.0` State:**
  - `write_json` (`src/main.rs:663-672`) and every JSON serializer omit tool version (`env!("CARGO_PKG_VERSION")`), exact CLI arguments, datacard SHA-256, referenced shapes ROOT file SHA-256s, active physics model / masks / freezes, RNG seed, blinding state, and wall timestamp. Even `fit`'s JSON (`src/main.rs:2543-2546`) stores only the relative string `"card": args.card()` and `"fixed"` — dropping `--model`, `--mask`, `--freeze`, `--r-min`, `--starts`, and `--mass`.
  - `Canvas::svg()` and `Canvas::save()` (`src/plots/canvas.rs:896-955`) write bare SVG/PDF/PNG files with zero `<metadata>`, PDF `/Info` / XMP properties, or PNG `tEXt` metadata chunks.
- **Recommended Superior Implementation:**
  1. Introduce a zero-overhead `Provenance` struct (using lightweight pure-Rust `sha2` or FNV/BLAKE3; SHA-256 is standard for CERN/HEPData archival):
     ```json
     "_provenance": {
       "schema": "combine_fit_provenance_v1",
       "tool": "combine-fit",
       "version": "0.6.0",
       "timestamp_utc": "2026-12-02T21:50:00Z",
       "argv": ["combine-fit", "scan", "card.txt", "--points", "50", "--blind"],
       "card": {"path": "card.txt", "sha256": "e3b0c442..."},
       "shapes": [{"path": "shapes.root", "sha256": "9f86d081..."}],
       "mass": "125",
       "physics_model": {"name": "multiSignalModel", "po": ["map=.*/ggH:r_ggH"]},
       "masks": ["SR_high"],
       "freezes": ["lumi"],
       "seed": 123456,
       "blinding": {"mode": "blind", "observed_data_used": false},
       "warnings": 0,
       "wall_seconds": 0.412
     }
     ```
     Attach `"_provenance"` to native JSON outputs (for strict Combine-schema files like `--official-json` or `impacts.json`, write `<file>.provenance.json` sidecar or allow `--strict-schema` to omit extra keys).
  2. **Embed provenance directly into vector & raster plots (`src/plots/canvas.rs`):**
     - SVG: `<metadata><combine-fit:provenance xmlns:combine-fit="https://combine-fit.org/ns/v1">...</combine-fit:provenance></metadata>` (note: `usvg::Tree::to_string` strips custom XML, so inject `<metadata>` into the final SVG wrapper after `usvg` outline conversion!).
     - PDF: populate PDF `/Subject` / `/Keywords` / `/Creator` (via `svg2pdf` / PDF trailer metadata) with compact JSON provenance.
     - PNG: embed an uncompressed `tEXt` chunk (`combine-fit-provenance`) into the encoded PNG bytes before writing.
  3. **Add `combine-fit inspect <ARTIFACT>` and `combine-fit replay <ARTIFACT> [--verify-hashes]`:**
     ```sh
     $ combine-fit inspect impacts/impacts.pdf
     Artifact:   impacts/impacts.pdf (combine-fit v0.6.0, 2026-12-02T21:50:00Z)
     Blinding:   BLINDED (pre-fit Asimov, r=1)
     Command:    combine-fit impacts card.txt --blind --out impacts/
     Inputs:
       ✓ card.txt       sha256:e3b0c442... (matches file on disk)
       ✗ shapes.root    sha256:9f86d081... (MODIFIED on disk -> STALE PLOT!)
     ```
- **Verification Criteria:**
  - `combine-fit inspect` extracts identical `Provenance` JSON from `.json`, `.svg`, `.pdf`, and `.png` artifacts.
  - Modifying a single byte in `card.txt` or `shapes.root` causes `combine-fit inspect` / `replay --verify-hashes` to flag the artifact as `STALE` with non-zero exit code.

---

### REV-UX-06: Declarative `combine-fit.toml` Project Manifest & Single-Command Pre-Approval Dossier (`combine-fit report`)

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/main.rs:188-523, 1067-1180`; `src/diagnostics.rs`; `research/combine/03_UX_AND_WORKFLOW_ATLAS.md:44-128`.
- **Combine's Concession:** Real CMS analyses pass through three institutional gates (WG Setup → GoingToPreApproval/Unblinding → ARC Preapproval), requiring 8–15 separate Combine/CombineHarvester/plotting scripts where forgetting `-m 125`, `--mask`, or `--rMin -5` on a single step silently invalidates cross-comparisons.
- **Current `v0.5.0` State:** `combine-fit` has unified individual tasks (`diagnostics`, `impacts`, `breakdown`), yet there is no project-level config file (`combine-fit.toml`) to keep `card`, `mass`, `model`, `masks`, `freezes`, `groups`, `lumi`, and `blinding` in one source of truth, and no single-command pre-approval bundle generator.
- **Recommended Superior Implementation:**
  1. **Declarative `combine-fit.toml` (auto-discovered upwards like `Cargo.toml`):**
     ```toml
     [analysis]
     name = "HIG-25-XXX"
     card = "cards/combined.txt"
     mass = "125"
     lumi = "138 fb$^{-1}$ (13 TeV)"
     experiment = "CMS"
     status = "Preliminary"

     [blinding]
     policy = "strict"
     signal_regions = ["SR_*"]
     asimov_signal = 1.0

     [model]
     file = "models/stxs.toml"          # or builtin = "multiSignalModel", po = [...]
     r_min = -5.0
     r_max = 10.0

     [plots]
     palette = "cms-petroff"
     groups = "plots/groups.toml"
     ```
     Every subcommand (`combine-fit fit`, `combine-fit impacts`, `combine-fit scan`, etc.) automatically reads defaults from `combine-fit.toml` when no explicit card/flags are passed, while CLI flags always override config values.
  2. **Single-command `combine-fit report [--stage gate1|gate2|gate3] --out preapproval/`:**
     - Runs the exact CMS review checklist in parallel:
       - **Gate 1 (Blinded Setup):** `validate` + `summary` + `limits --blind` + `significance --blind` + pre-fit stacks.
       - **Gate 2 (Pre-Approval / Unblinding Readiness):** Gate 1 + Asimov closure fit (`r_inj = 0, 1`) + blinded `impacts` + CR-only `diagnostics`/`pulls`/`gof` + `fast-scan` pathology check + multi-start uniqueness check (`--starts 10`).
       - **Gate 3 (Unblinded Approval Bundle, requires `--unblind`):** Full observed `diagnostics` (B-only & S+B), `pulls` (Markdown + LaTeX tables ready for AN `\input{}`), `impacts`, saturated `gof`, 1D/2D `scan --breakdown`, `limits`, `significance`, `postfit-shapes`, and `provenance.json`.
     - Emits `preapproval/index.html` (offline dashboard with traffic-light Pass/Warn/Fail gate criteria: `0 validation errors`, `|Asimov bias| < 0.01`, `GoF p > 0.05`, `min constraint > 0.5`, `1 distinct minimum`) + `preapproval/tables/*.tex` + `preapproval/plots/*.pdf`.
- **Verification Criteria:**
  - Running `combine-fit report combine-fit.toml --stage gate2 --out out/` produces a complete, reproducible pre-approval bundle in one command with zero observed-data leakage and all provenance hashes recorded.

---

## 3. Actionable `rustc`/Ruff-Grade Diagnostics & Interactive Debugging

### REV-UX-07: `rustc`/Ruff-Grade Source-Annotated Datacard Diagnostics, `--explain <RULE>`, Rule Filtering & Safe `--fix`

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/validate/mod.rs:73-154, 306-325`; `src/validate/output.rs:343-407`; `src/validate/official.rs:149-151, 1193-1200`; `src/validate/model_checks.rs:31-54, 310-342`; `src/lint.rs:58-154`; `src/main.rs:796-807, 965-990`.
- **Combine's Concession:** `text2workspace.py` crashes on the very first error with a raw Python traceback, `ValidateDatacards.py` always exits `0`, skips all shape checks on mixed cards (`ValidationTools.cc:384`), and produces walls of unfilterable text (8,000+ warnings on real combinations).
- **Current `v0.5.0` State:** `src/validate` already has an impressive 62-rule engine with exact 1-based `line` and `columns` tracking (`Location` in `src/validate/mod.rs:147-154`), **yet the presentation wastes most of that precision**:
  1. `src/validate/output.rs:397` renders flat plain text (`    message [line 42, columns 15-22]`) with **no source line snippet, no `^^^` caret underline, no ANSI color**, and unconditionally prepends the noisy legacy `ValidateDatacards.py` `>>>There were no warnings of type ...` block (14+ boilerplate lines even on clean cards!). (Minor polish bug: line `367` prints `"=======combine-fit checks==========="` with misaligned `=` count vs line `366`/`368`.)
  2. **No `--explain <RULE>`**, no `--select`/`--ignore`/`--deny-warnings` filtering, and no actionable remediation (`help:` commands) or safe `--fix`!
  3. **`validate` omits `--model`, `--po`, `--model-file`, and `--mask`** (`src/main.rs:192-203`, `src/validate/model_checks.rs:39`), so its Hessian flat/weak-direction check (`directions`, `model_checks.rs:411-449`) evaluates the wrong unmasked single-`r` model on multi-POI/EFT/masked analyses!
  4. **Mixed-card blind spot:** In `src/validate/official.rs:1200`, `if ch.is_shape_card()` faithfully reproduces CombineHarvester's bug of skipping all template checks if even one channel is counting/parametric — but `combine-fit`'s own `model_checks` layer never runs per-channel shape checks (`uncertVarySameDirect`, `emptySystematicShape`, `binErrorIsNotSumw2`, `largeBinError`) on the shape channels of a mixed card!
  5. **`lint` vs `validate` overlap:** `combine-fit lint` (`src/lint.rs`) duplicates 4 rules already inside `validate` (`model_checks.rs:311`), and `lint_coded` returns bare `String`s without `Location` (`channel`, `process`, `nuisance`, `line`)!
- **Recommended Superior Implementation:**
  - **Today:**
    ```text
    >>>error badNumber (1): a number that does not parse, or one Combine refuses
        an observation '12.5x' is not a number [line 9, columns 18-22]
    ```
  - **Proposed (`rustc`/Ruff-grade default renderer; keep `--official-text` for exact Python `ValidateDatacards.py` stdout parity):**
    ```text
    error[badNumber]: observation '12.5x' is not a valid number
      --> cards/sr.txt:9:18
       |
     9 | observation  42  12.5x  19
       |                  ^^^^^ expected finite number or -1
       |
       = note: Combine stops reading the card at this token
       = help: run `combine-fit explain badNumber` for details

    warning[lintSameSidedKappa]: same-sided lnN on ('SR_bin4', 'ttbar') makes NLL non-convex
      --> cards/sr.txt:37:24
       |
    37 | CMS_jes  lnN  1.05  1.12/1.08  -
       |                     ^^^^^^^^^ both kappa_down (1.12) and kappa_up (1.08) > 1
       |
       = help: symmetrize or inspect the underlying JES template; to test impact of freezing:
               combine-fit fit cards/sr.txt --freeze CMS_jes
    ```
  - Populate `Location` (channel, process, nuisance, card line/columns) on all 4 `lint` findings so `lint` and `validate` share one diagnostic pipeline.
  - Add `--explain <RULE>` (or `combine-fit explain <CODE>`) shipping built-in concise docs for all 62 validation rules + fit diagnostic codes (`FIT001`–`FIT004`).
  - Add `--select`, `--ignore`, `--severity error|warning|info`, `--deny-warnings`, `--model`/`--po`/`--mask`, and run per-channel template checks in the `model` layer even on mixed cards.
  - Add `combine-fit validate card.txt --fix [--dry-run]` for strictly safe mechanical fixes: recomputing `imax/jmax/kmax`, pruning `nuisanceNoEffect` rows, stripping illegal pre-`rate` inline comments, and printing a unified diff before writing.
- **Verification Criteria:**
  - All `Location` findings with `line`/`columns` render source snippets + exact caret columns; `NO_COLOR=1` and `--color never` strip all ANSI codes.
  - `combine-fit validate --ignore smallShapeEff --deny-warnings` filters noisy rules cleanly and exits `3` on remaining warnings.
  - Mixed shape + counting card runs template health checks on every shape channel while preserving byte-identical `--official-json`.

---

### REV-UX-08: Automated Fit-Failure Root-Cause Autopsy Engine (`FIT001`–`FIT004`)

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/fit.rs:643-666, 736-739, 808-845`; `src/model.rs:1715-1736`; `src/fast_scan.rs:10-20, 81-120`; `src/main.rs:2500-2551`.
- **Combine's Concession:** Combine prints cryptic Minuit2 status integers (`MIGRAD=4`, `covQual=2`, `Hesse failed`) without explaining which bin, nuisance, or eigenvector broke — the #1 prompt driving CMS to build the `combagent` LLM assistant (`research/combine/03_UX_AND_WORKFLOW_ATLAS.md:369`).
- **Current `v0.5.0` State:** When a fit fails in `src/fit.rs:820-828`, the user gets only one of three bare phrases: `"NLL is not finite"`, `"Hessian not positive definite"`, or `"EDM above tolerance"`. `Model::warnings(&point)` (`src/model.rs:1715-1736`) checks only one pathology (`autoMCStats` zero-data pinning). Meanwhile `src/fast_scan.rs` already implements a superb 5-pathology 1D derivative analyzer (`Kink`, `NegativeCurvature`, `FlatDirection`, `DomainCliff`, `Asymmetry`), yet `fit` never calls it automatically to diagnose failures!
- **Recommended Superior Implementation:**
  - Implement `fit::autopsy(model, res) -> Vec<FitDiagnostic>` with structured codes (`FIT001`–`FIT006`), triggered automatically whenever `!res.converged` (or when `--diagnose` is passed):
    1. **`FIT001` (Non-finite NLL / Domain Cliff):** Scan bins at `res.point` to name the exact offending `(bin, channel, n_obs, expected_yield, mc_shift)` where `expected <= 0 && n_obs > 0` or `rateParam`/`lnN` overflowed, list the top 3 parameters with largest `|d(yield_b)/d(theta_k)|`, and print a concrete fix (`--r-min 0`, `--mask <ch>`, or checking a negative template bin).
    2. **`FIT002` (Flat / Singular Hessian Direction):** Report every eigenmode with $\lambda_j \le 10^{-8}\lambda_{\max}$, distinguish **structural flatness** (unconstrained `rateParam` or empty signal bin) from **negative curvature / saddle** ($\lambda_j < 0$, e.g. same-sided `lnN` or quadratic interference), and suggest exact commands (`--starts 20`, `--freeze <lead_param>`, or `--robust-hesse`).
    3. **`FIT003` (Slow / Unconverged EDM):** Rank top 5 parameters by $|g_i|$ and $|\Delta x_i|$, automatically run targeted 1D `fast_scan` slices ONLY on those 5 parameters (<20 ms total!) to report any `Kink` or `DomainCliff` pinning the line search!
    4. **`FIT004` (Extreme Pull / Bound-Hit Alert):** Flag parameters hitting hard bounds or pulling $|\theta| > 3\sigma$, and surface any `autoMCStats` bin where dynamic error growth $E_j(\vec{\theta})$ exceeds $2\times$ its pre-fit value (the exact signature of a runaway secondary minimum!).
  - **Today vs Proposed:**
    ```text
    # Today:
    fit: 48 free parameters, 0 fixed ()
      L-BFGS-B: 42 iterations, NLL inf, line search failed
      Newton: 0 step(s), EDM inf
      NLL is not finite; NLL inf; smallest Hessian eigenvalue nan; 0.0 s

    # Proposed:
    error[FIT001]: fit failed — NLL became non-finite at bin 'SR_high__b7'
      cause:  observed n = 3 events, but expected total yield dropped to -0.142
      drivers:
        1. r = -0.85  (signal contribution = -1.70, background = +1.56)
        2. CMS_jes = -2.41  (scales ttbar by 0.62x)
      hint:   signal strength crossed below physical positivity bound for this bin.
              try: combine-fit fit card.txt --r-min 0
              or inspect the cliff: combine-fit fast-scan card.txt --match '^(r|CMS_jes)$'
    ```
- **Verification Criteria:**
  - Unit tests for all 4 failure modes (negative yield with `n_obs > 0`, flat `rateParam` direction, same-sided `lnN` saddle, BB-lite zero-data kink) assert that `fit::autopsy` returns the exact diagnostic code, offending bin/parameter name, and non-empty remediation hint.

---

### REV-UX-09: Universal `--dry-run` Execution Plan & Built-In `combine-fit diff-combine` Parity Verifier

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/main.rs:188-523, 833-948`; `README.md:918-920`; `Cargo.toml:14`.
- **Combine's Concession:** Combine has `--just-check-physics-model` on `text2workspace.py` only, no dry-run on `combine`, and no built-in way to cross-validate a new engine against an analysis group's existing Combine workspace/container.
- **Current `v0.5.0` State:**
  - No `--dry-run` option exists on any subcommand. Before launching a 5,000-toy `hybrid-limits` or 400-point `contour` scan, physicists cannot inspect resolved POIs, bounds, active masks, frozen parameter counts, autoMCStats breakdown, or blinding state without actually starting the computation.
  - Validation scripts (`references/compare_with_combine.py`) live outside the shipped crate (`Cargo.toml:14` excludes `references/`), so end-user physicists cannot verify Combine parity on *their own* production datacard with a single command.
- **Recommended Superior Implementation:**
  1. **Universal `--dry-run`:** Loads card + shapes, applies `--model`/`--po`/`--mask`/`--freeze`/`--r-min`/`--r-max` and blinding lock, prints a concise Execution Plan (including exact parameter counts by type, masked channels, BB-lite vs Poisson MC-stat bin counts, blinding mode, and estimated fit/toy work), and exits `0` in milliseconds.
  2. **`combine-fit diff-combine <card> [--methods limits,significance,diagnostics,impacts] [--combine-bin "combine"] [--tol 1e-3] [--json parity.json]`:**
     - Runs both `combine-fit` (native + `combine-fit combine` mode) and the user's local/containerized `combine` (configurable via `--combine-cmd`, e.g. `apptainer exec /cvmfs/... combine`) in a temp directory.
     - Produces a crisp side-by-side table of $\hat{r}$, asymmetric errors, limits (all 5 expected + obs), significance, top 10 pulls, and max post-fit yield delta.
     - **Smart discrepancy explainer:** Whenever a metric differs beyond `--tol`, automatically diagnoses *known intentional Combine divergences* (e.g., Combine `tol=0.1` drift, `[-7,7]`/`[-4,4]` `optimizeBounds` cap hit, `0.494473` vs `0.5` error level, or multi-modal secondary minimum via `--starts 10`) rather than leaving the physicist wondering which tool is wrong!
- **Verification Criteria:**
  - `--dry-run` on `hybrid-limits` / `contour` / `impacts` / `diagnostics` completes in `<100 ms` without running any toys or profile scans and reports exact active POI/NP/mask counts.
  - `diff-combine` cleanly reports PASS/EXPLAINED/DIFF with exit code `0` on parity and `1` on unexplained discrepancy, and gracefully explains how to pass `--combine-cmd` when `combine` is not on `$PATH`.

---

## 4. Publication-Grade Plotting & Interactive Visuals (`src/plots/*`)

### REV-UX-10: Fix 5 Live SUSY-Hardcoded & Visual-Occlusion Bugs in `src/plots/*` and `src/main.rs`

- **Category:** `BUG / HARDENING`
- **Priority:** `P0`
- **Effort:** `M`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/main.rs:741-758, 1102-1133, 1671-1683`; `src/plots/mod.rs:43, 55-87, 508, 593, 669-712, 910, 958-1044, 1142-1148`; `src/diagnostics.rs:1243-1276`.
- **Combine's Concession:** Combine has no built-in stack plotter at all (forcing every CMS group to write bespoke PyROOT/mplhep macros), while `plotImpacts.py` silently clips pulls beyond `[-2.9, 2.9]` (`research/combine/03_UX_AND_WORKFLOW_ATLAS.md:357`).
- **Current `v0.5.0` State:** Direct code inspection uncovered **five concrete bugs** carried over from `combine-fit`'s early SUSY (`TChiWZ`, `Bin_*`, `*SMS*`) heritage that actively break or corrupt plots on standard CMS Higgs, Top, SMEFT, and Exotica cards:
  1. **Silent 0-plot failure on any >60-bin card whose bins don't start with `Bin_` (`src/main.rs:741-758`):**
     ```rust
     // src/main.rs:746-755
     let stripped = b.replace("Bin_", "");
     let k = stripped.split('_').take(4).collect::<Vec<_>>().join("_");
     ...
     keys.iter().map(|k| Group::new(k, vec![format!("Bin_{k}_*"), format!("Bin_{k}")]))
     ```
     On any standard histogram card with >60 expanded bins (e.g., 4 channels × 20 bins named `ch1__b1`..`ch4__b20`), `format!("Bin_{k}_*")` matches **zero** bins in `plots::stack` (`src/plots/mod.rs:685-690`), so `combine-fit diagnostics` silently writes **zero stack plots**!
  2. **SUSY-hardcoded signal exclusion corrupts non-SMS stacks (`src/plots/mod.rs:695`):**
     ```rust
     if process.contains("SMS") { continue; }
     ```
     Because `Diagnostics` (`src/diagnostics.rs:1243-1276`) does not store `signals: HashSet<String>`, `plots::stack` only skips processes containing `"SMS"`. For Higgs (`ggH`, `VBF`), `ttH`, or `Zprime` cards, the signal process is **stacked on top of the backgrounds**, while `total_background` (`diagnostics.rs:1071`) excludes it — causing the stacked histogram height to visibly disagree with both the hatched background uncertainty band and the `data / bkg` ratio panel!
  3. **`limit_bands` hardcodes `TChiWZ` SUSY axis and crashes on 1D mass scans (`src/plots/mod.rs:508, 593`; `src/main.rs:1671-1672`):**
     `limit_bands` always calls `masses(name)?` (requiring two-mass `<m1>_<m2>` SUSY names — crashing on standard 1D Higgs/BSM keys like `"125.0"` or `"Zprime_2000"`!) and always sets `xlabel(&mut c, &ax, spec("TChiWZ").y, ...)` (`$\Delta m(\tilde{\chi}^\pm_1, \tilde{\chi}^0_1)$ [GeV]`), completely ignoring `--process` and `--note`!
  4. **`pulls_plot` corrupts x-axis scale on multi-POI / `rateParam` / `gmN` cards, and `diagnostics` never plots `fit_s` (`src/plots/mod.rs:964-995`; `src/main.rs:1102-1133`):**
     `pulls_plot` filters only `res.names[i] != "r"` (`line 965`) and plots raw `res.values[i] ± res.errors[i]` onto the green/yellow `[-2, 2]` Gaussian pull bands! Any non-`"r"` POI (`r_ggH`, `kV`), `rateParam` (`~2.5`), or `gmN` (`N = 50`) blows out the x-axis to `[-2, 60]` and crushes every genuine Gaussian nuisance pull into an unreadable hairline. Furthermore, `diagnostics` (`src/main.rs:1103-1132`) hardcodes `"fit_b"` for `prepost_csv`, `zscores`, `stacks`, and `pulls_plot` — never plotting `fit_s` even when S+B was fitted!
  5. **Same-sided impact bar occlusion (`src/plots/mod.rs:1144-1147`):**
     ```rust
     for (d, color) in [(p.r[2] - r_hat, "#e0464b"), (p.r[0] - r_hat, "#4b7be0")] {
         let (a, b) = (axi.px(0.0).min(axi.px(d)), axi.px(0.0).max(axi.px(d)));
         c.rect(a, y0, b - a, y1 - y0, color, 1.0, false);
     }
     ```
     Whenever both $+1\sigma$ and $-1\sigma$ variations shift $\hat{r}$ in the **same direction** (common near $r=0$ boundaries, quadratic EFT, or non-monotonic shapes), the opaque blue bar (`opacity = 1.0`) completely paints over and erases the red bar if $|d_{\text{down}}| \ge |d_{\text{up}}|$!
- **Recommended Superior Implementation:**
  1. Store `channels: Vec<String>`, `signals: Vec<String>`, `pois: Vec<String>`, and `prior_info` (`NuisancesPrefitRes` already exists!) directly on `Diagnostics`.
  2. Replace `groups(None, ...)` in `src/main.rs:741-758` to group by `diag.channels` (one stack plot per datacard channel when total bins > 40, falling back to `Bin_*` only if single-bin channels exceed 60 and share a prefix, and matching the exact bin names with `{k}__*` / `{k}*` — never prepending `"Bin_"` unconditionally!).
  3. In `plots::stack`, exclude `diag.signals` from the background stack (and optionally overlay total signal as a dashed unstacked line!), strip `"Bin_"` only when present, and also emit `fit_s` stacks & pulls when `diag.fit_s.is_some()`.
  4. In `limit_bands`, support single-mass numeric keys (`"125.0"`, `"Zprime_2000"`, `m1`) in addition to 2D `(m1, m2)` SUSY keys, honor `--process` / `--xlabel` / `--note`, and default to `$m$ [GeV]` for 1D scans!
  5. In `pulls_plot`, exclude all `diag.pois`, plot constrained nuisances normalized as $(\hat\theta - \theta_0)/\sigma_0 \pm \hat\sigma/\sigma_0$ (using `pulls::PullTable`!), and display unconstrained `rateParam`/`flatParam` values in a clean separate panel or right-aligned numeric annotation (just like `plotImpacts.py`), never on the `[-2, 2]` Gaussian band!
  6. In `impacts_plot`, when `d_up` and `d_down` have the same sign, split the row vertically (top half `+1σ` red, bottom half `-1σ` blue) or draw the narrower bar on top with an outline/hatch so **both** shifts are always visible!
- **Verification Criteria:**
  - Regression test: 4-channel × 20-bin Higgs card (`ch1__b1`..`ch4__b20`, signal `ggH`, `rateParam SF`, `gmN 50`) produces 4 non-empty stack plots with `ggH` excluded from background stack, clean `[-2.5, 2.5]` pulls plot, and both `fit_b` and `fit_s` outputs.
  - Regression test: `plot-limits --bands` succeeds on 1D Higgs mass JSON (`{"120": ..., "125": ..., "130": ...}`) with `$m$ [GeV]` label; same-sided impact SVG contains both `#e0464b` and `#4b7be0` visible areas.

---

### REV-UX-11: Publication-Grade `PlotTheme`: CMS/ATLAS/Generic Headers, Colorblind-Safe Palettes, Ratio Arrows, Pagination & Collision-Free Layout

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/plots/mod.rs:43, 321-328, 381-418, 551-552, 659-663, 750-762, 839-870, 968-978, 1048-1189`; `src/plots/scan.rs:35-37, 258-301, 532, 540-618`; `src/plots/contour.rs:19-59, 581-612`; `src/plots/gof.rs:25-45, 291`; `src/plots/toys.rs:24-46, 265`; `src/main.rs:1501, 1671, 2325`.
- **Combine's Concession:** Combine's Python plotting scripts (`plotImpacts.py`, `plot1DScan.py`, `plotLimits.py`, `plotGof.py`) hardcode inconsistent CMS/ROOT styles, have broken Python 3 logo alignment (`DrawCMSLogo`), omit colorblind-safe palettes, and force physicists to patch plotting scripts manually for every paper/PAS/ATLAS/pheno plot.
- **Current `v0.5.0` State:**
  1. **Hardcoded `"CMS Preliminary"` & missing CLI styling hooks:** `CMS_TEXT` (`src/plots/mod.rs:43`) is hardcoded on `limit_map`, `limit_bands`, `stack`, `scan`, `contour`, `gof`, and `toys`, with **no experiment/status override** on the CLI (`ATLAS`, `CMS Work in Progress`, `CMS Simulation`, `CMS Supplementary`, `Private Work`, or none!). Even where `ScanPlotOptions`, `ContourPlotOptions`, `GofPlotOptions`, and `ToyPlotOptions` *already* have `lumi`, `cms_label`, `x_title`, `y_title`, `log_y`, `show_points`, `zmax`, `show_heatmap`, `src/main.rs` (`lines 1501, 1623, 1925, 2325`) never exposes them as CLI flags!
  2. **Non-colorblind-safe palettes:** `stack` uses `TAB20` (`src/plots/mod.rs:659-663`), `limit_bands` uses raw `#00cc00`/`#ffcc00` (`lines 551-552`), and `limit_map` draws `magenta` over `viridis` (`line 322`). None use the official **CMS CAT Petroff colorblind-safe palette** (`arXiv:2107.02270`, 6-color `#5790fc, #f89c20, #e42536, #964a8b, #9c9ca1, #7a21dd` and 10-color extension) or Okabe–Ito!
  3. **Severe layout & readability issues on real LHC cards:**
     - **Negative/crushed `ax.width` on long CMS names:** Both `pulls_plot` (`plots/mod.rs:969-972`) and `impacts_plot` (`plots/mod.rs:1053-1071`) use fixed canvas widths (`7.0"` / `11.0"`) and compute `width = c.width - left - right` where `left` scales linearly with `widest(&names, 8.0)`. Real CMS names (`CMS_scale_j_RelativeSample_2018_era_B_highPt`, 44 chars) shrink the plotting panels to a sliver or negative width!
     - **No pagination:** A card with 150 nuisances renders a 47-inch-tall single page in `pulls_plot` (`0.25 * 150 + 1.5`) and `impacts_plot` (`0.3 * 150 + 2.0`), unreadable in any PDF viewer or slide deck!
     - **Missing features on `impacts_plot` (`plots/mod.rs:1048-1189`):** No legend explaining red (`+1σ`) vs blue (`-1σ`) bars; no numeric `Δr` column; no CDF-5776 `diffPullAsym` blue cross overlay; no experiment/lumi header; unconstrained `rateParam`s aren't rendered as numeric text `val +hi/-lo`!
     - **Missing features on `stack` (`plots/mod.rs:669-949`):** Always log-y (`line 755`, no linear scale); fixed `[0, 2]` ratio panel (`line 761`) with **no up/down arrows** when `data/bkg > 2.0` (silently hiding excesses!); no `(data - bkg) / σ` pull-panel option; right-side legend overflows vertically when >12 processes; no signal overlay curve.
     - **Missing `c.tight(...)` & header collision:** `plot_scan` (`scan.rs:532`), `plot_gof` (`gof.rs:291`), and `plot_hypo_test` (`toys.rs:265`) never call `c.tight(...)`, risking clipped labels; `draw_scan_header_box` (`scan.rs:577`) is hardcoded top-center (colliding with boundary-peaked scans) instead of using `contour.rs:336`'s obstacle-avoiding `choose_corner`!
- **Recommended Superior Implementation:**
  1. Introduce a shared `PlotTheme` struct (configured via `combine-fit.toml` `[plots]` and uniform CLI flags `--style cms|atlas|generic`, `--status TEXT`, `--lumi TEXT`, `--palette cms-petroff|okabe-ito|classic`, `--log-y`/`--linear-y`, `--ratio-mode ratio|pull`, `--ratio-range LO,HI`, `--per-page N`):
     - Default to CMS Petroff 6/10-color palette (for stacks/curves) and CMS modern Brazil colors (`#85D1FB` / `#FFDF7F` or `#00CC00` / `#FFCC00`, selectable via `--palette`), plus subtle hatching/dash differentiation so plots remain readable in grayscale and for all color-vision deficiencies.
     - Auto-size canvas width cleanly (`c.width = (left + min_panel_width + right).max(default_w)`) and call `c.tight(0.12)` uniformly across all plotters.
     - Add pagination (`--per-page 30` default for PDFs / numbered pages `_p1`, `_p2` for PNG/SVG) on `pulls_plot` and `impacts_plot`.
     - Upgrade `impacts_plot`: add `+1σ`/`-1σ` legend, optional CDF-5776 pull crosses, raw numeric text for unconstrained parameters, numeric `±Δr` labels, and `PlotTheme` CMS/ATLAS/lumi header.
     - Upgrade `stack`: add `--linear-y`, out-of-range triangles in the ratio panel (with numeric value callout when `data/bkg > ymax`), optional `(data - bkg)/σ` pull panel, signal overlay line, and multi-column top/adaptive legend that never overflows.
     - Upgrade `plot_scan`: reuse `choose_corner` obstacle avoidance against all curve points instead of hardcoding top-center.
- **Verification Criteria:**
  - Stress test with 60-character nuisance names and 120 nuisances verifies positive panel width (`>= 240 px`), paginated output (`4` pages of `30`), and zero text/axis clipping.
  - Ratio panel with `data/bkg = 3.4` draws an explicit upward triangle at `y = 2.0` inside the SVG; `--style atlas --status Internal --lumi "140 fb$^{-1}$ (13 TeV)"` renders `"ATLAS Internal"` cleanly on every plot type.

---

### REV-UX-12: Zero-Dependency Offline Interactive HTML/SVG Inspector (`--out *.html`)

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P2`
- **Effort:** `L`
- **Horizon:** `Wave-4`
- **Where:** `src/plots/canvas.rs:896-955`; `src/plots/mod.rs`; `src/diagnostics.rs`; `src/validate/output.rs`; `research/combine/03_UX_AND_WORKFLOW_ATLAS.md:301`.
- **Combine's Concession:** Combine `v10.3.0+` added two standalone browser viewers (`docs/part6/view_datacard.html` and `view_cov_json.html`) because static PDFs break down on 500-bin / 1,000-NP analyses — yet Combine has **no CLI command** to export `.cov.json` for its own viewer, no interactive impacts/pulls/stacks viewer, and `view_datacard.html` silently drops parser warnings (`research/combine/03_UX_AND_WORKFLOW_ATLAS.md:290, 343`).
- **Current `v0.5.0` State:** `Canvas::save` (`src/plots/canvas.rs:907-954`) supports only static `svg`, `png`, and `pdf`. Users inspecting a 456-bin card with 200 nuisances have to grep giant text tables or scroll static PDFs to correlate a pulled nuisance with the bins it affects.
- **Recommended Superior Implementation:**
  - Add a fourth zero-dependency output target **`.html`** (single self-contained HTML file with inline vector SVG + embedded JSON + ~15 KB vanilla JS/CSS — zero CDN, zero network, works locally via `file://` or on CERNBox/GitLab Pages!).
  - Support across four high-value surfaces:
    1. `combine-fit inspect-card card.txt --out card.html` (datacard matrix viewer: **blind-by-default observation toggle**, live regex filter DSL, logarithmic $\kappa$ heatmap, inline `validate` warnings rendered directly on offending cells!).
    2. `combine-fit diagnostics card.txt --out diag/ --html` (unified interactive dashboard: click any nuisance in the sortable pulls/impacts table or correlation matrix → highlights the exact bins and processes it shifts in the pre/post-fit stack!).
    3. `combine-fit impacts card.txt --out impacts/ --format html` (searchable, group-filterable, `_`-token color-clustered interactive impacts with exact hover tooltips for `prefit`, `fit`, `diffPullAsym`, `compatAsym` deconvolved data-only estimate, and `Δr±`).
    4. `combine-fit scan` / `contour` `--out scan.html` (hover readout of exact `(x, 2ΔNLL)` + breakdown deltas + crossing coordinates).
- **Verification Criteria:**
  - Generated `.html` files have zero external `<script src>` / `<link href>` URLs, pass strict HTML/JSON validity checks, and default `showObserved = false` when generated under `--blind` or for `inspect-card`.

---

## 5. Frictionless Onboarding, Migration & Ecosystem Adoption

### REV-UX-13: Legacy Script Migrator (`combine-fit translate` / `combine-fit migrate`)

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P1`
- **Effort:** `L`
- **Horizon:** `Wave-3`
- **Where:** `src/combine_cli.rs:108-152, 4029-4170`; `src/physics_model/declarative.rs`; `src/main.rs:188-523`.
- **Combine's Concession:** Real LHC analysis teams accumulate 20–50 brittle bash scripts wrapping `text2workspace.py`, `combine`, `combineTool.py`, `PostFitShapesFromWorkspace`, `diffNuisances.py`, and `plot*.py`, loaded with tribal `--X-rtd` and `--cminFallbackAlgo` flags passed down from past PhD students.
- **Current `v0.5.0` State:** `combine-fit combine` runs legacy commands directly — great for drop-in testing — **but** gives physicists no automated path to modernize their scripts into clean native `combine-fit` workflows and readable declarative `model.toml` files!
- **Recommended Superior Implementation:**
  - Add two onboarding subcommands:
    1. **`combine-fit translate -- <legacy command...>`** (instant one-liner translator):
       ```sh
       $ combine-fit translate -- combineTool.py -M Impacts -d ws.root -m 125 --rMin -2 --rMax 5 --robustFit 1 --doFits --parallel 8 -t -1 --expectSignal 1
       Equivalent native combine-fit command (replaces all 4 combineTool.py + plotImpacts.py steps):

         combine-fit impacts card.txt --mass 125 --r-min -2 --r-max 5 --blind --expect-signal 1 --out impacts/

       Notes:
         • --robustFit 1: unnecessary — combine-fit solves exact ΔNLL = 0.5 crossings natively.
         • --parallel 8: automatic via rayon (override with RAYON_NUM_THREADS=8).
         • -t -1 --expectSignal 1: mapped to --blind --expect-signal 1 (pre-fit Asimov, never touches data).
         • No text2workspace.py step needed — pass card.txt directly!
       ```
    2. **`combine-fit migrate <legacy_script.sh> [--emit-dir migrated/]`:**
       - Scans a bash script for `combineCards.py`, `ValidateDatacards.py`, `text2workspace.py`, `combine`, `combineTool.py`, `PostFitShapesFromWorkspace`, `diffNuisances.py`, and `plot*.py`.
       - Collapses multi-step ceremonies (4-step `Impacts` → 1 command; 2-step snapshot breakdown → 1 `combine-fit scan --breakdown`; `GoF` obs + toys + `CollectGoodnessOfFit` + `plotGof.py` → 1 `combine-fit gof --toys N --plot gof.pdf`).
       - Converts `text2workspace.py -P ... --PO ...` invocations into a clean, commented `model.toml` (`DeclarativeModel`) + `combine-fit.toml` project manifest!
       - Flags every **blinding hazard** (`--run expected` without `--noFitAsimov`), every **cargo-cult/dead Combine flag** (`MINIMIZER_analytic`, `--cminDefaultMinimizerStrategy`), and every **not-yet-supported construct** (`RooMultiPdf` → `"planned Wave 3; keep combine for this step"`).
- **Verification Criteria:**
  - Translating all 6 canonical workflows from `research/combine/03_UX_AND_WORKFLOW_ATLAS.md` (§1.1–§1.6) produces valid, parseable native `combine-fit` commands (and valid `DeclarativeModel` TOML for `multiSignalModel` / `cVcF` / `interferenceModel`) verified by unit tests.

---

### REV-UX-14: `combine-fit doctor` Environment, Build-Feature & Card-Readiness Preflight Checker

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P2`
- **Effort:** `S`
- **Horizon:** `Pre-Wave-3`
- **Where:** `src/main.rs:1134-1138, 1171-1178, 1512-1516, 2557`; `Cargo.toml:30-33`.
- **Combine's Concession:** Combine has 7 conflicting installation pathways (`CMSSW`, CVMFS Apptainer, Conda, Pixi, CMake, Docker, PaaS) and silent environment pitfalls (`ulimit -s`, `$CMSSW_BASE`, Python/ROOT mismatches).
- **Current `v0.5.0` State:** `combine-fit` has zero environment/readiness diagnostics. If built with `--no-default-features`, plotting silently drops (`diagnostics`, `impacts`, `src/main.rs:1137, 1175`) or errors mid-run after finishing an expensive scan (`scan --out`, `src/main.rs:1515`; `hybrid-limits --plot`, `src/main.rs:1935` — wasting the entire toy run before failing at plot save!).
- **Recommended Superior Implementation:**
  1. **Fail-fast preflight before expensive runs:** Check plot feature availability and output directory writability *before* starting fits/toys in `scan`, `gof`, `hybrid-limits`, and `contour` (never after 2,000 toys finish!).
  2. **Add `combine-fit doctor [card.txt]`:**
     ```text
     combine-fit doctor (v0.6.0, aarch64-apple-darwin)
       ✓ Features:          plots=enabled (PNG/SVG/PDF), embedded DejaVu Sans OK
       ✓ Parallelism:       10 logical CPUs (RAYON_NUM_THREADS unset -> using 10)
       ✓ Blinding lock:     .combine-fit.toml found (policy = strict)
       • Combine symlink:   not installed (run `ln -s $(which combine-fit) ~/.local/bin/combine` for drop-in mode)
       • Reference Combine: found at /cvmfs/.../combine (v11.1.0) — `diff-combine` ready

     Card readiness: cards/combined.txt
       ✓ Parseable natively: 12 channels, 240 bins, 18 processes (2 signals), 94 systematics
       ✓ Shapes files:       3/3 ROOT files readable (hep-root)
       ✓ Feature support:    lnN, shape, autoMCStats, rateParam — 100% supported natively
       ! Lint quick-check:   2 same-sided lnN entries (run `combine-fit validate cards/combined.txt`)
       → Recommended first step: combine-fit limits cards/combined.txt --blind
     ```
- **Verification Criteria:**
  - `combine-fit doctor` exits `0` on healthy environments and cleanly reports missing shapes files, `--no-default-features` build status, or unsupported Wave-3 card constructs (`RooWorkspace`, `gmM`, `trG`, `discrete`) with actionable next steps.
  - Running `hybrid-limits --plot out.pdf` on a `--no-default-features` build fails in `<10 ms` before running any toys.

---

### REV-UX-15: Restructured, CI-Verified Physics Workflow Recipes & Versioned JSON Schema Catalog

- **Category:** `UX / ERGONOMICS`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `README.md:1-922`; `src/main.rs:1052, 1101, 1164, 1477, 1944, 2001, 2156, 2413, 2543`; `src/snapshot.rs:27`; `src/toys/mod.rs:55`.
- **Combine's Concession:** Combine's documentation spreads operational knowledge across MkDocs, paper text, `cms-talk`, and HyperNews, with unverified tutorial commands that routinely break on new releases.
- **Current `v0.5.0` State:**
  - `README.md` is 922 lines long, with **~400 lines** (`lines 84-396, 659-917`) devoted to dense prose on Boost `strtof`/Combine v10.3.1 micro-quirks, while **zero** complete copy-pasteable recipes exist for the flagship LHC workflows (Multi-POI/STXS/SMEFT, Unfolding, ABCD, `HybridNew` + Condor/Slurm, Pre-Approval Checklist) or for `declarative` TOML models!
  - While `Snapshot` (`combine_fit_snapshot_v1`) and `ToyDataset` (`combine_fit_toys_v1`) include an explicit `"format"` version tag, **8 other JSON outputs** (`fit`, `limits`, `significance`, `diagnostics`, `scan`, `hybrid-limits`, `feldman-cousins`, `lee`, `abcd`) have no schema version field and no documented JSON Schema contract for Python/`uproot`/HEPData/AI-agent consumers.
- **Recommended Superior Implementation:**
  1. **Restructure documentation for rapid physicist onboarding:**
     - `README.md` (~180 lines): crisp value prop, install, 60-second blinded quickstart, Combine-to-`combine-fit` cheat-sheet table, and links to deep guides.
     - `docs/recipes/`: 6 short, self-contained, **CI-executed** recipes using bundled toy cards (`01_counting_search.md`, `02_multi_poi_and_eft.md`, `03_unfolding_tikhonov.md`, `04_abcd_and_transfer.md`, `05_hybrid_toys_and_batch.md`, `06_preapproval_checklist.md`).
     - `docs/combine-parity.md`: move the detailed 400-line Combine v10.3.1/v11.1.0 parity notes out of `README.md` so power users still have the complete reference without overwhelming newcomers.
  2. **Versioned JSON schema contracts:** Add `"schema": "combine_fit_<kind>_v1"` to every native JSON output (outside strict Combine-compat files like `impacts.json` / `validation.json` / `limits.json` where legacy keys must remain clean), and ship `docs/schemas/*.schema.json` validated in CI tests.
- **Verification Criteria:**
  - A CI doc-test executes every shell recipe under `docs/recipes/` against fixture cards and asserts exit code `0` and schema conformance for every emitted JSON file.

---

### REV-UX-16: Fast Interactive Nuisance Triage (`pulls` from Saved JSON + Filters/Plots, Parallel `impacts` + `--approx hesse` + Orthogonal Global-Observable Impacts)

- **Category:** `BEYOND-COMBINE`
- **Priority:** `P2`
- **Effort:** `M`
- **Horizon:** `Wave-3`
- **Where:** `src/main.rs:280-294, 345-353, 1145-1180, 1306-1335`; `src/pulls.rs:369-376, 628-910`; `src/impacts.rs:222-330`; `src/plots/mod.rs:958-1189`.
- **Combine's Concession:** `combineTool.py -M Impacts` requires a 4-step ceremony and slow profile refits (forcing physicists to use `--approx hesse` for exploration), `diffNuisances.py` has broken `compatAsym` and wrong linear impacts (`diffNuisances.py:409`), and standard profile impacts do **not** sum in quadrature (unlike global-observable impacts in CMS `RABBIT`, `EPJC 84 (2024) 593`).
- **Current `v0.5.0` State:**
  - `combine-fit pulls` (`src/main.rs:1306-1335`) already fixes all 4 Combine pull math bugs and prints text/Markdown/LaTeX/JSON — **but**:
    1. It **always re-runs `fit_diagnostics`** from scratch on `<card>` (`main.rs:1318`) — it cannot read an existing `diagnostics.json` to instantly re-sort (`--sort constraint`), switch `--pull-def compatAsym`, or export LaTeX!
    2. It cannot filter by regex (`--match` / `--exclude`) or anomaly thresholds (`--min-pull 1.0`, `--max-constraint 0.7`, `--min-impact 0.01`), cannot write to a file (`--out FILE`), and cannot render a pull plot (`--plot pulls.pdf`).
  - `combine-fit impacts` (`src/impacts.rs:287-323`):
    1. Iterates over every nuisance **serially** (`for name in &names` at `src/impacts.rs:287`, never using `rayon::into_par_iter()` even though every nuisance scan is 100% independent once `best` is found!).
    2. Has no `--approx hesse` mode (for instant <1 s exploratory impacts during iteration), no `--poi <name>` selector for multi-POI models (`impacts.rs:229` hardcodes `model.poi`), no `--match`/`--exclude` nuisance filter, and no `--blind-poi` redaction.
    3. Does not offer **orthogonal global-observable impacts** (`EPJC 84 (2024) 593`) alongside traditional profile impacts.
- **Recommended Superior Implementation:**
  - **Upgrade `combine-fit pulls`:**
    ```sh
    # Instant re-query from saved diagnostics.json (zero refit!), highlighting anomalies:
    combine-fit pulls diag/diagnostics.json --pull-def compatAsym --min-pull 1.0 --max-constraint 0.7 \
      --sort impact --format latex --out tables/pulls.tex --plot plots/pulls_compat.pdf
    ```
    Accept either `<card.txt>` or `<diagnostics.json>` (auto-detected by `.json` extension / JSON magic), expose `ModelArgs` + `--blind-poi` + `--match`/`--exclude`/`--min-pull`/`--max-constraint`/`--min-impact`/`--out`/`--plot`.
  - **Upgrade `combine-fit impacts`:**
    1. Parallelize `src/impacts.rs:287` with `rayon::par_iter()` (deterministic output order preserved via final sort), cutting wall time by $4\text{--}16\times$ on multi-core laptops/LXPLUS!
    2. Add `--approx hesse` (computing $\Delta\hat{\mu}_k = \pm \rho_{\theta_k,\mu}\hat{\sigma}_\mu$ directly from the best-fit covariance in `<1 s`, marking `"method": "hesse"` in `impacts.json` matching Combine) and `--approx global-obs` (exact quadrature-additive global-observable impacts $\Delta\hat{\mu}_k^{\text{glob}} = (\mathbf{C}\mathbf{H}_{\theta g})_{rk}\sigma_{g_k}$, summing in quadrature to total systematic variance!).
    3. Add `--poi <NAME>` (or `--poi all` for multi-POI models), `--match`/`--exclude`, and `--blind-poi` (redacting $\hat{r}$ on plot title and stdout).
- **Verification Criteria:**
  - Parallel `impacts` produces bit-identical `impacts.json` across `RAYON_NUM_THREADS=1` and `8`.
  - `combine-fit pulls diag/diagnostics.json --sort constraint` completes in `<20 ms` without invoking `fit`.
  - `--approx hesse` matches `pulls::linear_impact` to `<1e-12`; `--approx global-obs` impacts sum in quadrature to total systematic variance within `<1e-4` on Gaussian-dominated cards.

---

## Prioritized Execution Roadmap

| Phase | Items | Why This Order |
|---|---|---|
| **Pre-Wave-3 (Immediate Hardening & Trust Baseline)** | `REV-UX-01`, `REV-UX-02`, `REV-UX-04`, `REV-UX-07`, `REV-UX-10`, `REV-UX-14` | Eliminates every broken `README.md` / `batch-script` / SUSY-hardcoded plotting bug, establishes the unified CLI grammar + blinding guardrails before Wave 3 adds parametric/`RooWorkspace` commands, and upgrades `validate` to `rustc`-grade diagnostics. |
| **Wave-3 (Dream LHC Analysis Workflows)** | `REV-UX-03`, `REV-UX-05`, `REV-UX-06`, `REV-UX-08`, `REV-UX-09`, `REV-UX-11`, `REV-UX-13`, `REV-UX-15`, `REV-UX-16` | Delivers the "why physicists switch" differentiators: cryptographic provenance (`inspect`/`replay`), declarative `combine-fit.toml` + `combine-fit report` pre-approval bundle, automated fit-failure autopsy, `diff-combine` parity verifier, CMS Petroff publication plots, `translate`/`migrate` onboarding, and parallel/Hesse/global-obs triage. |
| **Wave-4 (Interactive Inspection Frontier)** | `REV-UX-12` | Adds zero-dependency offline interactive HTML/SVG inspection for mega-combinations and cross-linked diagnostic dashboards. |
