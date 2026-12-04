# pdf — parametric Asimov & PDF numerics, exotic constraint PDFs, morph.rs   (audit target b58cd41; track T4 of 07_EXTERNAL_WAVE4_AND_V101_AUDIT.md)

Status: DONE (closing pass included)

Conventions: `$R2 = /private/tmp/claude-501/s/838206675021/scratchpad/r2`, `$E = $R2/cf/target/release/examples`,
`$B` = this bundle. All harnesses are built with `cd $R2/cf && cargo build -j 3 --release --offline --example pdf_<name>`
(default features) and call the **library** at b58cd41 (no algorithm copies). Bundle copies: `ext2_pdf_*.rs` / `.py`.
Round 1 harnesses were copied unchanged as `examples/pdf_b2asi_lab.rs`, `pdf_b4pdf_main.rs`, `pdf_b4pdf_grad.rs`,
`pdf_b4_probe.rs` (they compiled without edits). All runs after the coordinator note used `RAYON_NUM_THREADS=2`.
**All timings in this file were measured under heavy load (~94 on 10 cores)**; node counts are the primary cost metric.

## 1. Part A verdicts

| ID | verdict | level | old (8c8e2ba) | new (b58cd41) | what stressed |
|---|---|---|---|---|---|
| EXT-03/04 (8 live cards) | **VERIFIED** at nominal shape parameters — all eight medians equal the exact continuum value to ≤ 3e-5 | RUN + mpmath | N1 1.7694, N4 0.7654, C1 1.6785, C2 2.2640, C3 7.5671 | N1 1.9748, N4 1.9614, C1–C3 1.9763 | §4.1 |
| EXT-03/04 (1D grid) | **VERIFIED** — Round 1 grid 7 shapes × 7 σ × 40 positions × 3 B_eff: max \|closure ε\| 1.4e-13, max \|lib/ref−1\| over all 252 LIM rows × 5 quantiles 0.013 % (worst median 3.4e-5) | RUN + numpy ref | ε up to O(1e-2) | §4.2 | gauss, add1g, add2g, CB, DCB, Voigt, BW; σ 0.1…5 |
| EXT-03/04 (floating peak) | **NOT FIXED / NEW (pdf-3)** — closure is checked only at the nominal parameters; a floating signal mean produces median 26.29 where Combine gives 2.18. H→γγ-like σ = 1.5 on [100, 180] with MH free on [120,130] / [110,170] / [100,180]: **exact** (≤ 3e-8) | COMBINE + RUN + scipy | — | §4.4, pdf-3 | MH free |
| EXT-05 | **VERIFIED** — N = 2000: 42 event orderings give one identical median (sd 0); bias vs all-events −3.8e-5; N = 40: −8e-12 | RUN | sd 2.3 %, max 5.5 % | sd 0 | §4.5 |
| EXT-14 | **PARTIAL** — every AST-visible form ≤ 2e-11 (66+ cases); AST-hidden peaks give Z = 0, Z < 0 or −50 % as `Ok` and bypass the closure (pdf-2) | RUN + mpmath | σ/range 3e-3: 6.2e65 instead of 133 | see pdf-2 | §4.3 |
| EXT-17 (a) multi-D Asimov closure | **VERIFIED for the tested ranges; refusals are loud** — 2D works to σ/range 1e-3 (≤ 222,784 nodes, closure ≤ 1e-14, median = scipy 2D ref to 1e-8 at σ/range 0.05); 3D refuses for σ/range ≤ 0.15 with an `Err` naming channel, node count and budget | RUN + scipy | Round 1: silent bias | §4.6 | product Gaussians |
| EXT-17 (b) overlapping conditional `ProdPdf` | **VERIFIED (fixed)** — Round 1 case D `[Gauss(m\|σ_m) cond, Exp(m), Exp(σ_m)]`: ∫dm p / q(σ_m) = 1 to **1.9e-15** at all 8 σ_m (Round 1: 0.0021…0.018 / q, i.e. ≈ 0.018); case E `[Gauss(m\|σ_m) cond, Exp(m), Bernstein(m)]`: ∫dm p = 1 to **1e-15** (Round 1: 4e-4 … 1.6e-2, ratio 0.003…4.0); batch NLL = per-event sum (rel. 5e-14). Non-overlapping m \| σ_m (case A): 1.1e-15. Case B (Obs-dependent σ without `conditional_obs`) still loud `Err` | RUN (Round 1 harness `pdf_b4pdf_main` unchanged + Round 1 `ext_b4pdf_ref.py`) | see left | `outputs/pdf_b4pdf_main_b58.txt`, `_cmp.txt` | |
| Voigtian gradient (Round 1 side note) | **VERIFIED** — no `Err` for σ/Γ 1e-10…10; worst gradient error 2.4e-7 | RUN | `Err` for σ/Γ 1e-8…3e-3 | §4.7 | |
| EXT-12 (ARGUS endpoint, p ≥ 0) | **VERIFIED** — density at m0(1−1e-9) and m0(1−1e-15) vs mpmath 50 digits: ≤ 3.3e-15 rel. for 6 (c, p) cases incl. c = −200, −1e-6, +5, p = 0.1…1.5; integrals ≤ 1e-13 | RUN + mpmath (`$E/pdf_b4_probe`, `ext2_pdf_argus_ref.py`, `outputs/pdf_argus_endpoint.txt`) | 8e-8; 0.1–1.2 % at the edge | ≤ 3.3e-15 | |
| ARGUS p < 0 (Round 1 b4pdf side note) | **NOT FIXED** — p = −0.99: integral 63 % low, p = −0.9: 3.5–4.2 % low (Round 1: 65.5 % / 4.2 %); silent `Ok` | RUN (`outputs/pdf_b4pdf_main_b58_cmp.txt`) | 65.5 % | 63 % | unusual parameters (P3) |

## 2. New findings

### pdf-3 (P1 for narrow floating peaks; does not trigger for an H→γγ-like σ = 1.5 GeV set-up) — asymptotic limits with a floating signal-shape parameter are wrong by up to ×12: the Asimov mesh is refined (and closure-checked) only at the nominal parameters
- Code path (READ, b58cd41): `generate_asimov_parametric_at` (`src/parametric.rs:2909`) builds the mesh from
  `collect_quadrature_features` (`:2761`, features of each leaf **at the generation `params`**), GL8 panels
  (`gl8_nodes_from_edges` `:2673`) and `adapt_panel_edges_1d` (`:2852`, called `:3063`, tolerance `ASIMOV_ADAPT_TOL`
  `:2633`); the mandatory closure check `worst_closure` (`:3189-3199`, error return `:3255-3266`, tolerance
  `ASIMOV_CLOSURE_TOL` `:2630`) evaluates Σw·p_c at the same `params` only. Nothing re-checks the mesh at the fitted
  shape parameters.
- Nothing is printed: the F1 `combine` run prints only the five expected lines (no warning/error), and the library
  returns `Ok` with no quality flag (`asimov_binning_warnings` only concerns RooFit binning).
- Scope: the mesh only builds Asimov datasets; observed-data NLLs use the real events. Affected: blind and unblind
  expected limits (`asymptotic_limits_parametric` `:4251`, Asimov at `:4294`/`:4432`), **observed asymptotic limits too**,
  because observed CLs uses the background-only Asimov profile `pa_bkg` (`:4299`, used in `cls_parametric` `:4484`);
  expected significance (`significance_parametric` `:4050`, `:4074`); `-t -1` (`src/combine_cli.rs:7214`); post-fit
  Asimov (`generate_asimov_parametric` `:3654`); discrete-profiling Asimov (`src/discrete.rs:693`). Not affected: observed
  best fit, observed NLL scans, observed significance on data.
- What decides failure (RUN, `MESH` lines in `outputs/pdf_hgg_floatmh.txt`): the largest node spacing of the mesh
  inside the MH range, away from the nominal peak, relative to σ. Measured: [100,180] base spacing 0.459 (vs 0.0275–0.138
  within 1σ of the nominal peak); [100,1000] base spacing 2.60. Results, MH free over the full range, B_eff 1e4,
  lib vs scipy profile reference: spacing/σ = 0.31 (σ 1.5): exact; 0.46 (σ 1): 2.74453984 vs 2.74453987; 0.92 (σ 0.5):
  −0.007 %; **1.53 (σ 0.3): 2.7062 vs 2.8245 (−4.2 %, +1σ band 4.14 jumps)**; **2.3 (σ 0.2): 11.06 vs 2.837 (×3.9),
  min 2ΔNLL −17.6**; 5.2 (σ 0.5 on [100,1000], MH ±50): ×12, min 2ΔNLL −451. So failure starts at spacing ≈ 1.5σ.
- H→γγ-like case requested by the coordinator (σ = 1.5, [100,180], exponential slope −0.03, B_eff 1e4):

  | MH range | combine-fit median | scipy ref | min over MH of 2ΔNLL(r=2) on r=0 Asimov (lib / ref) |
  |---|---|---|---|
  | [120,130] | 2.12688190 | 2.12688190 | 3.3996 / 3.3996 (≥ 0) |
  | [110,170] | 2.46868705 | 2.46868705 | 2.5270 / 2.5270 |
  | [100,180] | 2.69410253 | 2.69410246 | 2.1230 / 2.1230 |
  None off by > 1 %, so no extra Combine run was made (Combine comparison stays F1/F2 below).
- Priority: P1 for narrow resonances with a floating mass (dimuon/dijet-resolution searches, σ ≲ 1.5 × base spacing,
  roughly σ ≲ range/120 here); P2 for typical H→γγ-style widths, which are unaffected.
- Mechanism detail: the GL8 mesh is graded/adapted to
  the features of the components **at the generation parameters**, the closure check (|Σw·p_c − 1| ≤ 1e-9) is evaluated at
  the same point only. In the profile fits that follow, the narrow signal is free to move to a region where the mesh is
  coarse (node spacing ≫ σ); there Σ w·b·log(1 + r s/b) overestimates the integral whenever the peak sits on a node, so the
  fit "finds" a signal in the background-only Asimov.
- **Combine comparison (COMBINE, `live/pdf/outputs/floatmh_combine.txt`; RUN, `floatmh_combinefit.txt`).** Card F1 = Round 1
  card N1 (Gaussian σ 0.5 on exponential, [100, 1000], 3600 bins, B_eff 1e4) with the mean `MHs` floating in ±50 GeV
  (script `live/pdf/scripts/ext2_pdf_mk_floatmh.py`, cards `live/pdf/inputs/card_F*.txt`):

  | card | Combine v10.3.1 median [2.5 %, 97.5 %] | combine-fit b58cd41 | continuum ref (scipy profile) |
  |---|---|---|---|
  | F1 MH ±50 | **2.1797** [1.1750, 4.0490] | **26.2883** [25.3476, 28.0415] | 2.18089 |
  | F2 MH ±10 (control) | 2.0156 [1.0865, 3.7313] | 2.0144 [1.0892, 3.7406] | 2.01436 |

- Library sweep (RUN, `$E/pdf_attack mhfree 0.5 493.890625 1e4 <half>`, `outputs/pdf_attack.txt`; ref
  `ext2_pdf_attack_ref.py`, `outputs/pdf_attack_ref.txt`): half-range 2, 5, 7.5, 10 → exact to ≤ 1e-6; 15 → 2.0474 vs
  2.0345 (+0.6 %); 20 → 3.0299 vs 2.0547 (+47 %); 30 → 3.1198 vs 2.0960 (+49 %); 50 → 26.29 vs 2.181 (×12). Generation
  returns `Ok(888 nodes)` and passes closure in all cases.
- Mechanism shown directly (RUN, `SCAN=2.2 $E/pdf_attack mhfree 0.5 493.890625 1e4 50`, `outputs/pdf_attack_scan_nll.txt`):
  on the r = 0 Asimov, 2ΔNLL(r = 2.2, MH) = 4.76 at the nominal MH, but **−451** at MH = 444.95 and −11.5 at 453.9 — a
  negative q, i.e. the mesh "prefers" signal + background over the true background-only model.
- **Also: Gaussian-constrained MH (σ_MH = 5) breaks the +1σ/+2σ bands**: `$E/pdf_attack mhcon 0.5 493.890625 1e4 5` →
  median 1.97513 (ref 1.97513) but 84 % / 97.5 % = **87.246 / 87.246** (should be ~2.75 / 3.67). σ_MH ≤ 3 is fine.
- What is robust (RUN, same harness vs ref): B_eff 1e4…1e10 with fixed shape (≤ 1e-5 rel. except B_eff 1e10: 2.0010 vs
  1.9600, +2.1 % — numerical, see §4.4); floating background slope (1.97583 vs 1.97583); resolution nuisance σ(1+0.2θ)
  (2.00915 vs 2.00915).
- Expected: Combine/the continuum. Smallest fix: refine the mesh over the union of feature locations reachable within the
  parameter bounds (or within ±kσ of constrained nuisances), or re-generate/verify the mesh at the fitted parameters and
  refuse if the closure fails there.
- Level: COMBINE + RUN + scipy reference.

### pdf-1 (P2) — the narrow-peak Asimov binning warning is never shown by the `combine` front end, and is wrong where it is shown
- `src/parametric.rs:600-656` (`asimov_binning_warnings`) emits messages that start with lower-case `"warning: channel ..."`.
  The `combine` front end routes `log` through `combine_warn_log` (`src/combine_cli.rs:2048-2069`), which prints only
  messages matching `is_fit_quality_warning` (`:2027-2037`, upper-case `"WARNING:"`). The warning is dropped.
- `ParametricModel::set_observable_nbins` (`src/parametric.rs:577`) has **no caller** in `src/` (only tests), so the
  declared `RooRealVar` binning is never used: the warning always assumes RooFit's 100 default bins.
- Repro (RUN, `$B/outputs/pdf_binwarn_native.txt`): `combine-fit limits card_N1.txt --blind` warns although `ws_N1.root`
  has `setBins(3600)` (Combine is fine there: 1.9766); `card_N3.txt` (100 bins, Combine really wrong: 0.0192) gets the
  same text; `combine-fit combine card_N3.txt -M AsymptoticLimits --run blind` prints nothing.
- Fix: call `set_observable_nbins` from the workspace compiler; prefix the message `WARNING:` or match case-insensitively.
- Level: RUN + READ.

### pdf-2 (P2, borderline P1) — GenericPdf normalisation silently wrong when a narrow feature is invisible to the AST walker; the closure check cannot see it
- `src/pdfs/combinators.rs:89-251`: features come from the formula AST; the 128-point numeric scan (`:193-243`) runs **only
  if the AST found no interior feature** and keeps **one** peak; the integral (`:298-320`) uses 64 panels, rtol 1e-10, atol 0.
- Measured (RUN, `$E/pdf_generic`, ref `ext2_pdf_generic_ref.py`, mpmath 40 digits): expanded Gaussian `exp(a x²+b x+c)`
  σ = 1e-5: `Ok(0.0)` at 2/11 positions, σ = 1e-6: 9/11; log-normal σ = 1e-5: `Ok(-2.79e-33)`; sqrt-Gaussian: `Ok(0.0)`;
  visible wide term + hidden narrow term → Z low by **50.0 %**, `Ok` (three variants). `eval_norm` refuses Z = 0 at first use.
- **Closure bypass** (`$E/pdf_generic2 asimov`, `pdf_generic2_asimov.txt`): G(480,20) + hidden narrow peak σn = 0.01 on
  [100, 1000]: Z = 50.13 instead of 100.27, closure ε = −2.2e-16, median **4.9602** vs 0.19994 for the same signal written
  AST-visibly and for `AddPdf(Gaussian, Gaussian)` (×24.8). σn = 0.1: all agree (0.56594).
- What works: every AST-visible form (Gaussian σ/range 1e-2…1e-6 at 11 positions ≤ 1.9e-11; scales 1e±300; two-peak;
  steps/kinks ≤ 3.4e-10; relativistic BW ≤ 2e-12; 2D ≤ 2e-13, ≤ 0.36 s per 2D integral under load).
- Fix: always run the scan and keep all local maxima; treat Z ≤ 0 as an error inside `integral`; document the AST limit.
- Level: RUN.

### pdf-4 (P2) — `morph.rs` SineLinear is not RooMomentMorph's SineLinear; out-of-range behaviour differs from th1fmorph / RooMomentMorph
- `src/morph.rs:552-569` uses weight s = 0.5(1 − cos πt). RooMomentMorph (COMBINE container, ROOT 6.30.07,
  `live/pdf/outputs/root_morph.jsonl`, comparison `outputs/pdf_root_morph_cmp.txt`) at p = 0.25 between templates with means
  3 and 6 gives mean 4.148 (i.e. weight 0.383 = sin(π/8) numerically); combine-fit gives 3.439 (weight 0.146). Max bin
  difference 72 % (p = 0.25), 51 % (p = 0.5), 43 % (3 templates, p = 1.4).
- Linear and NonLinear agree with RooMomentMorph to the precision of the 20-point-per-bin container integration
  (≤ 1.5e-3). Outside the grid: RooMomentMorph Linear/SineLinear at p = 2.5 (3 templates) returns NaN; combine-fit clamps
  to the last template.
- th1fmorph (Combine's own C++): inside [0, 1] agrees with `horizontal_morph_1d` to ≤ 5.9e-14 (p = 0, 0.3, 0.5, 0.77, 1);
  outside, Combine's th1fmorph extrapolates (p = 1.5: negative bin −1.19, integral 293.9) while combine-fit clamps
  (max difference 99 % at p = −0.5, 85 % at p = 1.5).
- Impact is limited: `morph.rs` has **no caller** in `src/` or `bindings/` (grep, READ) — it is library-only and not wired
  into any datacard/workspace path. Documentation claims RooMomentMorph equivalence (`morph.rs:9-12`).
- Level: COMBINE + RUN + READ.

### pdf-5 (P3) — SplineND returns silent garbage when the RBF system is ill-conditioned
- Gaussian kernel without polynomial (Cholesky path) with two points 1e-8 apart: interpolant reaches f = 3.9e6 for O(1)
  data, no error. Duplicate points with different values: silent least-squares average (residual ±0.5). Gaussian kernel
  ε = 1.5 with polynomial (SVD, tolerance 1e-12·σ_max): node residuals 3e-3…7e-3, silent. Otherwise SplineND matches
  scipy `RBFInterpolator` to ≤ 1e-11 in 1–4D (`outputs/pdf_morph_cmp.txt`). Library-only (no caller). Level: RUN + scipy.

### pdf-6 (P3) — exotic constraint PDFs: semantics differ from Combine and several edge cases are non-finite; not reachable from datacards
- Reach (RUN, `outputs/pdf_exotic_datacard_reach.txt`): datacards using `gmM`, `trG`, `unif`, `dFD`, `dFD2` are refused
  loudly by both `combine` and `fit` (`src/datacard.rs:1102`: "not supported yet"). Library only.
- nll and gradient vs an independent mpmath reference: max rel. error nll 1.9e-10, gradient 6.6e-15 over the 44 compared
  points (`outputs/pdf_exotic_cmp_partial.txt`; reference run stopped early, gmM/part of trG covered).
- Semantics (READ of the container's `ModelTools.py:450-583, 955-961`, `live/pdf/outputs/combine_ModelTools_exotics_excerpt.txt`):
  Combine's `dFD` is a double-sided flat-top window `1/(2(1+e^{k((θ−θ_In)−1)})(1+e^{−k((θ−θ_In)+1)}))` that follows the
  global observable; combine-fit's `FermiDirac` "dFD" is a **single-sided** Fermi function on [0, ∞) (`exotic_pdfs.rs`).
  `DoubleFermiDirac{−1, 1, 1/k}` matches Combine's dFD2 up to a constant. gmM / trG / unif match up to constants.
- Edge cases (RUN, `outputs/pdf_exotic.txt`): trG window [39, 40] σ = 1 → nll = +inf inside the support and
  `theoretical_mean` NaN (`normal_interval_mass` underflow); trG σ = 1e8 on [−1, 1] → `theoretical_variance` −2.22;
  gmM δ = 10 → 113/200k samples exactly 0 with infinite nll; dFD center −800 → Z = 0, nll inf everywhere; dFD2 w = 1e-6
  → `theoretical_variance` 0.333123 vs exact 1/3 (documented as "Exact").
- Level: RUN + READ + mpmath.

## 3. Oracle comparisons
| what | reference | combine-fit b58cd41 | outcome |
|---|---|---|---|
| 8 live narrow-peak cards, median | exact continuum (mpmath); Combine stored | §4.1 | equal to exact on all 8 |
| F1 floating MH ±50 | **Combine 2.1797** (COMBINE, run this round); scipy 2.1809 | 26.2883 | **×12 wrong (pdf-3)** |
| F2 floating MH ±10 | Combine 2.0156; scipy 2.01436 | 2.0144 | agree |
| th1fmorph p ∈ [0, 1] | Combine th1fmorph (container) | hmorph | ≤ 5.9e-14 |
| th1fmorph p = −0.5, 1.5 | Combine th1fmorph | hmorph clamps | differ (pdf-4) |
| RooMomentMorph Linear / NonLinear | RooFit (container) | mmorph | ≤ 1.5e-3 (integration-limited) |
| RooMomentMorph SineLinear | RooFit (container) | mmorph | 72 % max bin diff (pdf-4) |
| horizontal morph | numpy quantile ref | | ≤ 3.3e-14 |
| Spline1D (5 kinds) | scipy CubicSpline/Akima/Pchip | | ≤ 2.5e-15 |
| SplineND | scipy RBFInterpolator | | ≤ 1e-11 (except pdf-5 cases) |
| 2D Asimov median σ/range 0.05 | scipy 2D quad | 0.89922763 | 0.89922763 |
| exotic nll/grad | mpmath | | ≤ 1.9e-10 / 6.6e-15 |

## 4. Details

### 4.1 The eight live cards (EXT-03 / EXT-04)
Command (RUN): `cd $R2/tracks/pdf/cards && combine-fit combine card_<T>.txt -M AsymptoticLimits --run blind -m 125`.
Output `$B/outputs/pdf_live8_combinefit_b58cd41.txt`; exact reference `ext2_pdf_cardref.py` → `pdf_live8_exact_mpmath.txt`.

| card | Combine (stored, Round 1) | combine-fit 8c8e2ba | combine-fit b58cd41 | exact (mpmath) |
|---|---|---|---|---|
| H1 control σ = 1.5 on [100, 180] | 1.9766 | 1.9743 | 1.9743 | 1.974271 |
| N1 σ = 0.5 at 493.89, B_eff 1e4 | 1.9766 | 1.7694 | **1.9748** | 1.974761 |
| N2 same at 507.81 | 1.9766 | 1.9272 | **1.9748** | 1.974761 |
| N4 N1 with B_eff 1e6 | 1.9609 | 0.7654 | **1.9614** | 1.961442 |
| N3 N1 with 100 default bins | 0.0192 (Combine wrong) | 1.7694 | 1.9748 (no warning, pdf-1) | 1.974761 |
| C1 two-Gaussian core σ = 3 at 508.16 | 1.9766 | 1.6785 | **1.9763** | 1.976328 |
| C2 same at 504.65 | 1.9766 | 2.2640 | **1.9763** | 1.976328 |
| C3 core σ = 2 at 505.35 | 1.9766 | 7.5671 | **1.9763** | 1.976328 |

0.04–0.06 s per card (under load). Residual Combine–exact +0.09 % is Combine's bin-centre construction.

### 4.2 1D grid (Round 1 lab, `$E/pdf_b2asi_lab`)
`outputs/pdf_eps1d_summary.txt`, `pdf_eps1d_lim.txt`, full log `pdf_eps1d_all.txt.gz`. Nodes 760–1464 per channel
(Gaussian σ 0.5: 888; two-Gaussian: up to 1464); closure ε: \|ε\| ≤ 1.4e-13 everywhere; r̂_A matches −ε√B_eff prediction.
Generation ≤ 3e-4 s (Voigt ~7e-4 s), under load.

### 4.3 GenericPdf (EXT-14)
See pdf-2. Raw: `pdf_generic.txt`, `pdf_generic_cmp.txt`, `pdf_generic2_*.txt`.

### 4.4 Closure-check attacks (`ext2_pdf_attack.rs`, `ext2_pdf_attack_ref.py`)
| mode | combine-fit median | continuum ref |
|---|---|---|
| fixed B_eff 1e4 / 1e6 / 1e8 / 1e10 | 1.974761 / 1.961439 / 1.959872 / **2.001003** | 1.974761 / 1.961442 / 1.960111 / 1.959978 |
| MH free ±2 / ±10 / ±15 / ±20 / ±30 / ±50 | 1.982617 / 2.014353 / 2.0474 / **3.0299** / **3.1198** / **26.288** | 1.982617 / 2.014355 / 2.0345 / 2.0547 / 2.0960 / 2.1809 |
| MH constrained σ 5 | 1.975132, **bands +1σ/+2σ 87.25** | 1.975132 |
| λ_bkg free | 1.975834 | 1.975834 |
| σ(1+0.2θ), θ ~ N(0,1) | 2.009153 | 2.009153 |
B_eff 1e10 (+2.1 %) is a smaller separate effect (likely double-precision cancellation in the NLL at NB ≈ 6.6e12; not
pursued). All modes: 888 nodes, generation ≤ 1e-3 s.

### 4.5 Conditional Asimov (EXT-05)
`outputs/pdf_cond_N2000.txt`, `pdf_cond_N40.txt`: N = 2000, 40 random permutations + ascending/descending → median
1.85030126 identical; vs all-events −3.84e-5. N = 40: −8.2e-12. 268,288 library nodes. Closure is averaged over the
conditioning events (per-event failures could cancel; not exploited).

### 4.6 Multi-D (EXT-17) — `ext2_pdf_nd.rs`, `outputs/pdf_nd.txt`
2D (x∈[100,200], y∈[0,200], product Gaussians on product exponentials, S 100, NB 1e5): σ/range 0.05 … 0.001 all `Ok`,
87,552–222,784 nodes, closure ≤ 1.1e-14, limit 1.7–4.6 s (under load). At 0.001 the node count drops to 87,616 (coarser
retry), closure still 1e-15. Median at 0.05 = scipy 2D ref (0.89922763, `ext2_pdf_nd_ref.py`); other 2D refs not finished.
3D: σ/range 0.3, 0.2 → `Ok` (64,000 / 175,616 nodes); ≤ 0.15 → `Err: channel 'ch3d' (3D) requires 262144 quadrature
nodes ([64, 64, 64]/axis), exceeding node budget 250000` — loud, names channel, not component. EXT-17 ProdPdf with
overlapping conditional factors: not done.

### 4.7 Voigtian gradients
`outputs/pdf_voigt_grad.txt`: 2 Γ × 16 σ/Γ ratios × 7 points: no `Err`; worst relative error 2.4e-7.

### 4.8 morph.rs
`outputs/pdf_morph.jsonl.gz`, `pdf_morph_cmp.txt`, `pdf_root_morph_cmp.txt`. See pdf-4, pdf-5. Horizontal morph
derivative vs FD fine except measure-zero kinks. Moment morph NonLinear with 3 templates outside the grid → `Err`
(negative σ); 2 templates at p = −0.5 → integral 0.0048 (negative counts possible further out, untested).

## 5. Not done / closing-pass results
- **Mutation check (RUN, `outputs/pdf_mutation_closure_off.txt`):** private copy `$R2/tracks/pdf/cf-mut`, both closure
  predicates (`src/parametric.rs:3197`, `:3542`) changed to `(false && err > ASIMOV_CLOSURE_TOL)`, i.e. the closure check
  and the refinement it triggers are disabled; `cargo test --offline --release -j 4 --test hardening_parametric` →
  **9 passed, 0 failed**. No test exercises the closure-failure path or depends on the closure refinement; the tests
  compute their own closure residual (`asimov_signal_closure_err`, test file `:136`) on cases the base mesh already gets
  right. None tests floating shape parameters (pdf-3).
- EXT-12 done (§1). EXT-17 overlapping layouts done (§1).
- Skipped by coordinator decision: exotic cards in Combine, weighted / N > 1e5 conditional Asimov, Hist / many-channel
  closure attacks, further 2D refs, exotic mpmath beyond 44 points, un-loaded re-timing, B_eff 1e10 +2.1 %.
- No extra Combine run for the H→γγ-like pdf-3 cases (all within 3e-8 of the reference, so the > 1 % rule did not apply).

## 6. Headline commands for spot-check
1. `cd $R2/tracks/pdf/fcards && combine-fit combine card_F1.txt -M AsymptoticLimits --run blind -m 125` → 26.2883 (Combine: 2.1797).
2. `RAYON_NUM_THREADS=2 $E/pdf_attack mhfree 0.5 493.890625 1e4 50` → median 26.288; `$R2/venv/bin/python ext2_pdf_attack_ref.py mhfree 0.5 493.890625 1e4 50` → 2.18089.
3. `SCAN=2.2 $E/pdf_attack mhfree 0.5 493.890625 1e4 50 | tail -2` → min 2ΔNLL −451 at MH 444.95.
4. `$E/pdf_attack mhcon 0.5 493.890625 1e4 5` → bands +1σ/+2σ 87.25.
5. `combine-fit combine card_N1.txt -M AsymptoticLimits --run blind -m 125` → 1.9748.
6. `$E/pdf_generic2 asimov` → median 4.9602 vs 0.19994 (pdf-2).
7. `combine-fit limits card_N1.txt --blind` → spurious 100-bin warning (pdf-1).
8. `$E/pdf_nd 3 0.15 153.2 104.7 51.3` → loud node-budget `Err`.
9. `ext2_pdf_root_morph_cmp.py morph.jsonl root_morph.jsonl` → SineLinear 72 % (pdf-4).
10. `$E/pdf_voigt_grad | tail -1` → worst 2.4e-7.

## 7. Cleanup
`$R2/bin/cmb2_clean.sh pdf` after the closing pass (`outputs/pdf_cleanup.txt`): container `/tmp` lists
`catvec_test.root, extreview2_orch, hsperfdata_root, v120_fft.root, v120_hmumu.root, v120_morph2d.root` — no
`extreview2_pdf`; the only live process listed is the script's own `cut`. Host: all my background tasks finished or
stopped; the `cf-mut` copy (with its own target dir) remains under `$R2/tracks/pdf/`.

## Cross-track notes
- pdf-3 affects any track computing expected limits on unbinned parametric channels with floating shape parameters
  (e.g. CMS H→γγ-style workspaces with free MH or floating signal-shape nuisances): compare against Combine before
  trusting such medians/bands.
- pdf-1's case-sensitive `is_fit_quality_warning` filter may swallow other lower-case `warning:` messages (diag/eng tracks).
