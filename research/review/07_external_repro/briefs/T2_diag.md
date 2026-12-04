# Track T2 `diag` — post-fit bands and masks (Part A.2), ChannelCompatibilityCheck and GoF KS/AD (Part B.3)

Read `00_GROUND_RULES.md` first. Then: Round 1 report §2.2, §2.3 (`REV-STAT-05`, `REV-PHYS-03`), §2.4; Round 1
`findings/p0diag.md`, `findings/p0stat.md`, `findings/p0physc.md`, `findings/sweepbugs.md`. Then
`git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/diagnostics.rs src/postfit_shapes.rs src/zscore.rs src/toys/ src/shapes.rs src/datacard.rs`.

## Primary 1 — `REV-STAT-02`, `EXT-13`, `REV-ARCH-01`: post-fit yield uncertainties (Part A.2)

Round 1 inputs and helpers: `p0diag_inputs/{a,b,c}`, `ext_p0diag_a_mkshapes.py`, `ext_p0diag_a_reference.py`,
`ext_p0diag_b_reference.py`, `ext_p0diag_c_mkshapes.py`, `ext_p0diag_c_jsondiff.py`, `ext_p0diag_jac.rs`,
`live/scripts/read_fd*.py`; Combine transcripts `live/outputs/masked_channel_*.txt`.

Round 1 numbers to reproduce or see changed:
- **(a)** one bin, 100 observed, background 100 ± 10 MC, 10% `lnN`: exact post-fit uncertainty 8.165; native
  `diagnostics` (linear) **10.8012**; `--toys` 8.16; real Combine `FitDiagnostics --saveShapes
  --saveWithUncertainties` 8.08 (2,000 toys). Size of the error vs MC error: +1% at 1%, +7.6% at 3%, +32% at 10%.
- **(b)** two-POI counting card (`multiSignalModel`): totals reported 11.16 and 9.78 where the data fix them at
  √30 = 5.48 and 5.00; per-signal uncertainties 15% too small.
- **(c)** masked signal region, two shape files with hidden counts (61, 37) and (347, 263): front end 6.17 / 4.25
  and 4.69 / 2.97; native `diagnostics --mask mask_SR=1` 6.16 / 4.24 and 4.68 / 2.94; real Combine 8.01 / 5.38 in
  both runs (exact 8.04 / 5.53). The same run printed z-scores (+21.97σ) and a saturated χ² (1,426 over 4 bins)
  for the masked bins.

Re-run a, b, c through **both** native `diagnostics` (linear band and `--toys`) and
`combine-fit combine -M FitDiagnostics … --saveShapes --saveWithUncertainties`, old vs new side by side. Re-use
Round 1's Combine numbers where they exist; run Combine again only for new cards. Then stress:
- **Frozen Barlow-Beeston** (not reached in Round 1): freeze the MC-statistics parameters
  (`--freezeParameters` with `prop_bin*` / `rgx{…}`, `--freezeNuisanceGroups autoMCStats`, native `--freeze` /
  `--freeze-groups`) on cards (a) and (c). Derive the exact band for the frozen case, get real Combine's value
  with the same freeze, and compare with linear band, toy band and front end. Also freeze the `lnN` instead.
- **Property checks.** (i) On randomly generated *linear, high-statistics* cards (several channels and processes,
  `lnN` + `shape` + `autoMCStats`, one and two POIs) the linear band must equal the toy band within toy error and
  must equal a closed-form Gaussian posterior you compute independently. (ii) Masked invariance: change the
  hidden counts of a masked channel and diff the *complete* outputs (terminal text, every JSON, ROOT
  `shapes_fit_*`, plot data): only the stored `data` may differ. Do it for `diagnostics`, the front end,
  `postfit-shapes` (it has its own code in `src/postfit_shapes.rs`, which the hardening barely touched: does it
  carry the old behaviour?), `impacts`, `pulls`, `gof`, `html-report`.
- Per-process vs total bands, `fit_b` and `fit_s`, pre-fit bands, `--saveNormalizations`,
  `postfit-shapes --covariance`: are they mutually consistent (total² = Σ covariance)?
- Masked bins in the printed χ² / z-score table: left out, marked, or still included?

## Primary 2 — `ChannelCompatibilityCheck` vs real Combine (Part B.3)

`src/ccc.rs` (774 lines; read it all), native `ccc`, front end `-M ChannelCompatibilityCheck`
(`--group NAME=PATTERN`, `--rMin/--rMax`, `--fixedSignalStrength`), tests in `tests/wave4_*`.
Write 4–5 small cards and run each through real Combine and through both `combine-fit` entry points:
a 3-channel counting card with a shared `lnN`; a 2-channel shape card with `autoMCStats`; a channel with almost
no signal (its r̂_i runs to the range bound); a card with a masked channel; grouped channels (`-g`). Compare
the nominal r̂, each per-channel r̂_i with its interval, the χ²-like variable, the degrees of freedom and
p-value (what does Combine itself print and store? read `src/ChannelCompatibilityCheck.cc` in the container and
say exactly), and the `limit` tree of the output ROOT file (uproot on both files: branches, types, values).
Look for: per-channel fits that hit a bound and are still counted as a degree of freedom; a p-value that
Combine does not define; masked channels entering the χ²; nuisances not re-profiled in the alternate fit.

## Primary 3 — `GoodnessOfFit --algo KS|AD` vs real Combine (Part B.3)

`src/gof_extra.rs` (647 lines; read it all), native `gof --algo ks|ad`, front end `-M GoodnessOfFit --algo KS|AD`.
Read Combine's `src/GoodnessOfFit.cc` in the container (the KS and AD parts) and write down its conventions:
how the empirical and model CDFs are normalised, how multiple channels are combined, what is done with empty
bins, which parameters are fitted before the statistic is evaluated, how toys are generated.
- The **observed statistic is deterministic**: on 4–5 cards (one multi-bin channel; several channels; a card
  with empty and low-count bins; a card with signal and `--fixedSignalStrength`; a one-bin channel) the value
  must match Combine's to its printed precision. Compare the `limit` trees too.
- Toy distribution: one card with deliberate mis-modelling; Combine with a small toy count (timeout ≤ 900 s)
  against `combine-fit` with more toys; are the p-values compatible within binomial error?
- Edge cases through `combine-fit` alone: all-empty channel, zero expected yield in a bin with data, a single
  bin, negative expected yield.

## Secondary (only after the above is written up)

Quick regression re-runs of Round 1 repros; one line each, old vs new:
- `REV-STAT-05`: `combine-fit combine -M HybridNew p0stat_inputs/sig13.txt --testStat MLZ -T 100` printed
  `Significance: inf +/- 0`; also 200-toys-per-point bracket lock-in if cheap.
- `REV-STAT-06` (toy draws clamped at a bound; `saturated()` omitting `constr` terms; asymmetric `param`
  sampled symmetrically) and `REV-STAT-07` (Feldman-Cousins μ ≥ 0 and islands; `bin_z` NaN at b = s = 0 and
  non-monotone in b): see `findings/sweepbugs.md` for the Round 1 commands.
- `REV-UX-04`: `hybrid-limits --expected` printed an observed limit and wrote it as a second row.
- `REV-PHYS-01` (negative-integral template silently dropped), `REV-PHYS-03` (`gmN` with `rate -1`; `gmN 0` with
  a non-empty template — Round 1: Combine accepts the first and refuses the second), `REV-PHYS-06` (`$CHANNEL`
  in the shapes file path), `REV-PHYS-07` (`constr` arguments not renamed by `combine-cards`, unanchored
  `turnoff=`, `r param` with a non-zero lower bound): inputs in `p0physc_inputs/` and `sweepbugs_inputs/`.
- Mutation check of the test tier: in a private copy (ground rule 2), remove the channel-mask check from the
  profiled Barlow-Beeston response in `src/diagnostics.rs` and run
  `cargo test --offline --test hardening_core`. Does any test fail? Which?

## Deliverables

`findings/diag.md` with the skeleton from the ground rules; harnesses `ext2_diag_*`; inputs `diag_inputs/`;
outputs `outputs/diag_*.txt`; Combine transcripts and cards under `live/diag/`. Part A rows for `REV-STAT-02`
(a, b separately), `EXT-13`, `REV-ARCH-01`, and each secondary ID you reached. Oracle table: every card run
through Combine, with both tools' numbers.
