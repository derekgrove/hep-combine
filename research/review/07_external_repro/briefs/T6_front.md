# Track T6 `front` — front-end honesty (Part A, `EXT-15`), Bayesian methods, Wave 4 CLI wiring, HTML viewer, CI gate (Part B.3, B.4, B.5)

Read `00_GROUND_RULES.md` first. Then: Round 1 report §2.1 (the three bullets on what hides `REV-STAT-01`),
§3.1, §7.6; Round 1 `findings/b6adopt.md`, `findings/sweepbugs.md`. Then
`git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/combine_cli.rs src/main.rs src/plots/mod.rs .gitlab-ci.yml Cargo.toml`
and `tests/hardening_cli_plots.rs`. `combine-fit combine -h` lists the twelve methods of the front end.

## Primary 1 — `EXT-15`: does any front-end method still hide a bad fit?

Round 1: on card C (`live/inputs/stat01c`) the native `fit` printed `ABNORMAL: LINE SEARCH FAILED` and
`EDM above tolerance` while `combine-fit combine` printed a result with no warning and exit status 0; likelihood
scans clamped negative ΔNLL to zero (`src/multidim.rs`).
- Build a small set of cards on which the fit *does not converge or is not at the minimum* at `b58cd41` — card C
  no longer qualifies because its cause was fixed, so find other ways (the hardening tests use an infeasible
  NLL; look for different mechanisms: extremely stiff scales, a `rateParam` formula that produces NaN in part
  of the range such as `sweepbugs_inputs/sqrt_card.txt`, a POI range that excludes every finite-NLL point, a
  flat direction, two minima). Verify with the native `fit` that the library flags them.
- Then run **every** method and algorithm of the front end on them (`AsymptoticLimits` with each `--run`,
  `Significance`, `FitDiagnostics`, `MultiDimFit` with every `--algo`, `GoodnessOfFit` with each `--algo`,
  `HybridNew`, `FeldmanCousins`, `GenerateOnly`, `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC`,
  `ChannelCompatibilityCheck`) and tabulate: warning printed (stderr or stdout?), exit status, and whether a
  number is still printed and written to the `limit` tree as if valid. The same for the fits *inside* a method
  (conditional fits of a scan, the Asimov fit of expected limits, toy fits: how many failed, and is the count
  reported?).
- Likelihood scans: is a point below the reported best fit shown as negative ΔNLL / flagged, or clamped?

## Primary 2 — Bayesian limits, MCMC and HMC (Part B.3)

`src/bayesian.rs` (2,939 lines; read it all): `bayesian_simple`, `bayesian_toy_mc`, `markov_chain_mc`,
`jeffreys_fisher_info`, `split_rhat_and_ess`; native `bayesian --method simple|toymc|mcmc|hmc --prior … --interval …`;
front end `-M BayesianSimple | BayesianToyMC | MarkovChainMC [--proposal ortho|mh|hmc]`.
- **Exact references.** Counting experiment with known background and a flat prior on r ≥ 0: the posterior is a
  truncated Gamma form; compute the 95% upper limit with mpmath for (n, b) ∈ {(0, 3), (3, 3), (10, 5), (100, 80)}
  and for a finite `--rMax` that truncates. With one `lnN` and with one `gmN` nuisance: a 2-D numerical
  integral (scipy/mpmath, error < 1e-6). Compare every method, prior (`flat`, `jeffreys`, `log-uniform`) and
  interval (`upper`, `central`, `hpd`) with the reference; for sampling methods use ≥ 5 seeds and judge the
  deviation against the Monte Carlo error. Is the reported uncertainty of the limit honest?
  `jeffreys_fisher_info` vs the closed form; `log-uniform` at r → 0 (improper: what does the code do?).
- **Real Combine**, same cards (≤ 900 s each, sequential, small settings): `-M BayesianSimple`,
  `-M BayesianToyMC`, `-M MarkovChainMC` with modest `-i` / `--tries`. Read Combine's
  `src/BayesianFlatPrior.cc`, `src/BayesianToyMC.cc`, `src/MarkovChainMC.cc` for the conventions (prior range,
  how the limit over tries is combined, burn-in) and state where `combine-fit` differs.
- **HMC / MCMC correctness**: is adaptation of step size and mass matrix confined to burn-in (adaptation that
  continues into the retained samples biases them)? How is the boundary r ≥ 0 handled — reflection with
  momentum flip, rejection, or a transform with its Jacobian? Test on a posterior that is maximal *at* the
  boundary (n = 0, b = 3: e^{-r}, exact 95% limit 2.9957) and on bounded nuisances. Energy conservation and
  acceptance rate reported? Detailed balance of the `mh` and `ortho` proposals (asymmetric proposals need the
  Hastings ratio).
- **Diagnostics**: `split_rhat_and_ess` against an independent numpy implementation (rank-normalised split-R̂
  and bulk ESS; say which definition the code implements) on saved chains (`--chains-json`), including chains
  that have not mixed and constant chains. When R̂ is bad or ESS tiny, does the command warn and exit non-zero,
  or print a limit anyway?
- `BayesianToyMC`: which estimator, its bias at small toy counts, and its reported error.

## Primary 3 — Wave 4 methods through `combine-fit combine` (Part B.5)

For `BayesianSimple`, `BayesianToyMC`, `MarkovChainMC` (T2 does `ChannelCompatibilityCheck` and
`GoodnessOfFit --algo KS|AD`; you may reuse its Combine outputs under `live/diag/` if they exist):
- output file name, and the `limit` tree read with uproot from both tools for the same command: branches,
  types, number of rows, `quantileExpected`, `limitErr`, `iSeed`, `iToy` — what would a script written for
  Combine see differently?
- options that Combine has for these methods and the front end lacks or treats differently: refused loudly, or
  accepted and ignored?
- **`--X-rtd`**: the help lists `OPTIMIZE_BOUNDS`, `UNBOUND_GAUSSIANS`, `REMOVE_CONSTANT_ZERO_POINT`,
  `GENTLE_LEE`, `longName` as "semantic" (`SemanticRtdConfig` in `src/exotic_pdfs.rs`). For each: what does
  Combine do with the flag (grep the container's Combine source for the name and cite the lines), what does
  `combine-fit` do, and does a result change when it should? What happens with an unknown `--X-rtd FOO=1` and
  with the common `MINIMIZER_*` / `ADDNLL_*` / `FITTER_*` flags of real scripts: refused, warned about, or
  silently accepted?

## Primary 4 — HTML viewer (Part B.4)

`src/html_viewer.rs` (2,382 lines; read `escape_html`, `escape_json_for_script` and every place a string from
the card or the command line enters the page), CLI `html-report <card> --out … --mode report|datacard|covariance --title T`.
- Injection: build cards whose channel, process, nuisance, group and file names, `--title`, mass and any other
  user-controlled text contain `</script>`, `<!--`, `<script`, quotes and backslashes, `<img onerror=…>`,
  `javascript:` URLs, U+2028/U+2029, `]]>`, very long strings and non-UTF-8-looking escapes (as far as the
  datacard grammar admits them — say what it admits). Inspect the generated HTML for every sink: element
  content, attribute values (quoted?), inline `<script>` JSON, inline SVG, `style`, event handlers, URLs. Report
  each unescaped sink with the exact output bytes. If a headless browser is easy to reach offline, confirm one
  execution; otherwise argue from the HTML grammar.
- Zero external network references: no `http(s)://`, `//host`, `@import`, `url(` to remote, `fetch`, `src=`/`href=`
  to remote, web fonts, CDNs — in every mode, with and without plots.
- Is any data from a masked channel written into the page?

## Secondary

- `REV-UX-01` (`batch-script` worker not executable, `logs/` created inside the job), `REV-UX-10` (the five plot
  defects: > 60 bins writes no stack plot silently; `contains("SMS")` signal filter; `TChiWZ` label; pulls axis;
  occluded impact bars), `REV-UX-14` (`--version` and friends): one line each, old vs new.
- **`EXT-09` / `REV-ARCH-14`, the CI gate.** In `$R2/cf-pristine` run the commands of `.gitlab-ci.yml` with
  `--offline` in place of `--locked` where needed: clippy with `-D warnings`, `cargo test --all-targets`,
  `cargo test --doc`, the five `hardening_*` test files, the `--no-default-features` check and tests. Record
  pass / fail / ignored counts and wall time. Then:
  - How many tests **return early or pass vacuously** when an external file is absent ("when those cards are on
    the machine")? Count them and say what they would have covered.
  - Is there a *property* tier in the sense of Round 1 §3.1 — the four generic checks (finite-difference vs
    analytic gradient at random points on every fixture; Asimov closure per component; branch-and-bound vs
    exhaustive on every model with ≤ 64 combinations; masked-channel invariance and linear band = toy band) —
    or example-based tests named after the Round 1 cases? Is there a fuzz smoke?
  - The hardening modified pre-existing tests (`tests/stats.rs`, `tests/wave2_*.rs`, `tests/wave3_*.rs`,
    `tests/combine_fit.rs`, `tests/combine_rules.rs`). Review that diff: were expected numbers changed
    (which, and is the new one right?), tolerances widened, or assertions removed?

## Deliverables

`findings/front.md` with the skeleton from the ground rules; harnesses `ext2_front_*`; cards `front_inputs/`;
outputs `outputs/front_*.txt`; Combine material under `live/front/`. Part A rows for `EXT-15`, `EXT-09`,
`REV-ARCH-14`, `REV-UX-01`, `REV-UX-10`, `REV-UX-14`. A method × failing-card matrix for `EXT-15`. A Bayesian
table: card | prior | exact | Combine | each `combine-fit` method with its Monte Carlo error.
