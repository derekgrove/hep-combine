# Round 2 external audit of `combine-fit` @ `b58cd41` (`v1.0.1`) — ground rules for every track

You are one of six parallel tracks of an **independent external audit**. The orchestrator assembles the
final report (`research/review/07_EXTERNAL_WAVE4_AND_V101_AUDIT.md`) from your findings file. Read this
file completely, then your track brief (`briefs/T<n>_<key>.md`), then start.

## Stance

- **Adversarial and honest.** Part A: assume each `v1.0.1` fix is incomplete until you have measured it; first
  re-run the Round 1 repro, then try to break the fix with inputs the fix's author did not think of. Part B:
  hunt for silent wrong answers, not style.
- **A false positive costs as much as a miss.** Before you call something a bug, make sure the *expected*
  value is right: a closed form you derived and state, an independent reference implementation you wrote
  (mpmath / numpy / scipy), a real `pyhf` run, or a real Combine run. Say which.
- **Never state what Combine does from memory.** Round 1 found seven "Combine does X" statements in the
  project's internal review that were wrong. Either run it in the oracle container (level `COMBINE`) or cite
  the Combine source in the container by `file:line` (level `READ`, and say it is Combine source):
  `/cmssw/CMSSW_14_1_0_pre4/src/HiggsAnalysis/CombinedLimit/{src,interface,python}`.
- Don't pad. Three solid, reproduced findings beat ten speculative ones. Keep "suspected by reading" clearly
  apart from "confirmed by running".

## Paths

| What | Where |
|---|---|
| `R2` | `/private/tmp/claude-501/s/838206675021/scratchpad/r2` |
| **Audit snapshot** (clean `git archive` of `b58cd41`) | `$R2/cf` — every `file:line` you cite must come from here |
| Prebuilt binary (release, default features, `v1.0.1`) | `$R2/cf/target/release/combine-fit` |
| Pristine second copy (no harnesses; for `cargo test` / `clippy`) | `$R2/cf-pristine` |
| Round 1 report | `$R2/cf/research/review/06_EXTERNAL_META_REVIEW.md` |
| Round 1 bundle (harnesses `ext_*.rs`, inputs, outputs, `findings/<key>.md`, `live/`) | `$R2/cf/research/review/06_external_repro/` (start with its `README.md`) |
| Real analysis card (1,786 bins, 88 lnN, 8 rateParam, autoMCStats; **read-only**) | `$R2/cf/cms_combine_showcase/card1_cms_susy_1786bin_88lnN/TChiWZ_1786bin_88lnN_autoMCStats.txt` |
| Python 3.12 with pyhf 0.7.6, scipy, numpy, mpmath, uproot, iminuit | `$R2/venv/bin/python` |
| Your scratch | `$R2/tracks/<key>/` |
| **Durable bundle** — the only place in the main repository you may write | `/Users/derekgrove/Code/combine-fit/research/review/07_external_repro/` |
| Combine oracle wrapper | `$R2/bin/cmb2.sh <key> [timeout_s] '<commands>'`, cleanup `$R2/bin/cmb2_clean.sh <key>` |

Bundle layout (mirror of Round 1; your `<key>` keeps the six tracks from colliding):
`findings/<key>.md`, harness sources `ext2_<key>_*.{rs,py,sh}`, inputs `<key>_inputs/`, raw outputs
`outputs/<key>_*.txt`, Combine comparisons `live/<key>/{inputs,outputs,scripts}`. Keep it under ~3 MB per
track: no build products, no large `.root` files (regenerate them with a script instead).

## Hard rules

1. **Git.** Never commit, checkout, switch, stash, reset, add, or create worktrees — in any tree. The main
   repository `/Users/derekgrove/Code/combine-fit` is on a *different branch* (`v1.1.0` development): do not
   build there, do not read source from its working tree, do not modify anything except files under
   `research/review/07_external_repro/`. Read-only history queries are fine and useful for seeing exactly
   what a fix changed: `git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/x.rs`
   (`58f3642` = `v1.0.0`/Wave 4, `8c8e2ba` = `v0.6.0`/Round 1 target), `git show b58cd41:<path>`, `git log`.
2. **Shared snapshot `$R2/cf`.** Do not modify `src/`, `tests/`, `bindings/`, `Cargo.toml`, `Cargo.lock`.
   Add harnesses only as `$R2/cf/examples/<key>_<name>.rs`. Build with
   `cd $R2/cf && cargo build --release --offline --example <key>_<name>` (default features; passing feature
   flags would rebuild the library for everyone). Six tracks share this target directory: cargo may print
   "Blocking waiting for file lock" — wait (use a long Bash timeout, up to 600000 ms, or a background job).
   Never run `cargo clean`. Never run `cargo test`, `cargo clippy` or `--all-targets` builds in `$R2/cf`
   (they would compile other tracks' half-written examples).
   - The crate sets `[lints.rust] unsafe_code = "forbid"`, which also applies to `examples/`. A harness that
     needs `unsafe` (for example a tracking global allocator) must be its own small cargo project in your
     scratch with `combine-fit = { path = ".../r2/cf" }` and its own target directory.
   - Running an existing test file: `cd $R2/cf-pristine && cargo test --offline --test <name>` (shared by the
     tracks; same lock etiquette; do not add files there).
   - A patched or instrumented library (mutation checks): `rsync -a --exclude target $R2/cf-pristine/
     $R2/tracks/<key>/cf-mut/`, edit there, build there. Say so in your findings.
3. **Combine container** (`cascades-combine`: CMSSW_14_1_0_pre4, ROOT 6.30.07, Combine v10.3.1; x86_64
   emulated, 4 CPUs, 7 GB, shared with the owner's own jobs).
   - Only through `$R2/bin/cmb2.sh <key> [timeout_s] '<commands>'`: it works in `/tmp/extreview2_<key>`
     inside the container, sets up CMSSW, and enforces `timeout` + `nice` inside the container. Files in and
     out: `docker cp <host> cascades-combine:/tmp/extreview2_<key>/` and back.
   - **One Combine process at a time per track.** Always pass a timeout: small cards ≤ 600 s;
     `BayesianSimple` / `BayesianToyMC` / `MarkovChainMC` / toy jobs ≤ 900 s with small toy counts; only T1
     may run the 1,786-bin card (≤ 3000 s per command). A small card takes 1–3 minutes per command.
   - Touch nothing else in the container: not `/tmp/catvec_test.root`, not the bind-mounted analysis
     directory, not other processes. Python there has numpy, scipy, mpmath, uproot, ROOT (no pyhf).
   - **Before you finish: run `$R2/bin/cmb2_clean.sh <key>`** and paste its output into your findings.
   - The front end's banner says "Combine v11.1.0"; the oracle is v10.3.1. Where a behaviour could be
     version-dependent, say which version you checked.
4. **Host hygiene.** No background jobs left running when you finish (`jobs`, `pgrep -fl <key>_`). Redirect
   harness output to files and `tail`/`grep` them instead of flooding your context. Do not `pip install`
   anywhere except `$R2/venv`. Nothing about this project goes to any external service.
5. **Round 1 harnesses.** Copy to `$R2/cf/examples/<key>_<orig>.rs`. If one no longer compiles (API drift),
   make the minimal adaptation and list what you changed. Where Round 1 tested a *proposed fix in a harness
   copy of the algorithm*, you must now exercise the **patched library function**, not the copy.
   Round 1 numbers quoted in your brief were transcribed from the report: confirm them in the Round 1
   output files before relying on them.

## Evidence levels (put one on every claim)

| Level | Meaning |
|---|---|
| `RUN` | You executed it against `$R2/cf`. Give the exact command and the raw output file in the bundle. |
| `COMBINE` | You compared with real Combine in the container. Give the command and the transcript file. |
| `PYHF` | You compared with real `pyhf` 0.7.6. Give the script and output file. |
| `READ` | You read the cited `file:line` at `b58cd41` (or Combine source). Not executed. |

## Verdicts for Part A (one row per fix ID)

`VERIFIED` — the Round 1 repro now passes **and** your stress did not break it.
`PARTIAL` — the Round 1 repro passes but you found a remaining failure, or only some sub-claims are fixed.
`REGRESSED` — worse than Round 1, or the fix introduced a new defect (say which).
`NOT-FIXED` — the Round 1 repro still fails.
Always give old (`8c8e2ba`) and new (`b58cd41`) numbers side by side.

## New findings

Provisional ID `<key>-N` (the orchestrator assigns `EXT-21+`). For each one:
priority — **P0** silent wrong physics result on a plausible analysis input, or memory-safety class;
**P1** wrong result in a non-default or rare configuration, loud failure of an advertised feature, denial of
service, or a misleading diagnostic; **P2** minor —
then: exact `file:line` at `b58cd41`; a minimal repro command that can be pasted; measured numbers; the
expected numbers and where the expectation comes from; the smallest fix; evidence level.

Because the hardening release did not touch most Wave 4 files (`global_impacts.rs`, `hs3.rs`, `simplified.rs`,
`morph.rs`, `bayesian.rs`, `gof_extra.rs`, `ccc.rs`, `exotic_pdfs.rs`, `html_viewer.rs`, `cards/tools.rs`; only
20 lines of `krylov.rs`, 16 of `postfit_shapes.rs`), check in your area whether a Wave 4 module carries its
**own copy** of engine logic that `v1.0.1` fixed elsewhere (pinned zero-count Barlow-Beeston bins, channel
masks, the sign of s_q in expected bands, toy clamping, Wald error at k = 0). Round 1's most damaging pattern
was bugs copied into parallel code paths.

## Working method

1. Within the first ~15 minutes create `findings/<key>.md` with this skeleton, and update it after every
   completed item. If you are stopped early it must already hold everything you established.
   ```
   # <key> — <title>            (audit target b58cd41; track of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)
   ## 1. Part A verdicts          table: ID | verdict | level | old number | new number | what you stressed
   ## 2. New findings             <key>-1 …  (format above)
   ## 3. Oracle comparisons       table: what | Combine / pyhf / closed form | combine-fit | outcome
   ## 4. Details                  per item: commands, numbers, file:line
   ## 5. Not done                 honest list
   ## 6. Headline commands for spot-check
   ## 7. Cleanup                  output of cmb2_clean.sh; confirmation no host jobs remain
   ```
2. Primary objectives first and completely; secondary ones only afterwards. If something cannot be finished,
   put it under "Not done" with the reason — do not guess.
3. Section 6 is for the orchestrator's own re-run: up to 10 commands, each runnable in under 60 s from
   `$R2/cf` with binaries you already built, each with the exact output line to expect. Choose the ones your
   most important claims rest on.
4. **Final message to the orchestrator: at most ~700 words.** Part A verdict rows with numbers; one line per
   new finding (priority, `file:line`, repro command); oracle comparison rows; "not done"; cleanup
   confirmation; pointer to the findings file. Everything else lives in the findings file.

## Who covers what (so you can route instead of chase)

| Track | Key | Part A | Part B / other |
|---|---|---|---|
| T1 | `eng` | REV-STAT-01, REV-NUM-02/03, EXT-16; sweep REV-STAT-04, REV-NUM-05 | Krylov HVP / `fit_krylov` / global impacts, real card + Combine |
| T2 | `diag` | REV-STAT-02, EXT-13, REV-ARCH-01; sweep REV-STAT-05/06/07, REV-UX-04, REV-PHYS-01/03/06/07 | `ChannelCompatibilityCheck`, GoF `KS`/`AD` vs Combine |
| T3 | `bnb` | EXT-01, EXT-02, EXT-10; sweep REV-STAT-03, REV-PHYS-02/05/08/09 | card tools (`prune`, `rebin`) |
| T4 | `pdf` | EXT-03, EXT-04, EXT-05, EXT-14, EXT-17, EXT-12 | exotic constraint PDFs; `morph.rs` |
| T5 | `interop` | EXT-06; sweep EXT-19, REV-ARCH-05 | HS3 / pyhf vs real pyhf; simplified likelihoods; Python bindings |
| T6 | `front` | EXT-15; sweep REV-UX-01/10/14, EXT-09, REV-ARCH-14 (CI gate, test suite) | Bayesian / MCMC / HMC vs Combine; front-end wiring; `--X-rtd`; HTML viewer |

If you see a problem in another track's area, write two lines under "Cross-track notes" in your findings and
move on.
