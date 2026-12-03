# b2asi — Continuous Asimov generator (`generate_asimov_parametric_at`) accuracy audit

Source tree: `<scratch>/snap` (main@8c8e2ba, v0.6.0). Code under test: `src/parametric.rs:2576-2760`
(mesh `composite_gl8_nodes` `:2534-2565`; 32/5/2 base panels per axis for 1/2/3 integrated dimensions `:2619-2624`;
hints only from components with exactly one observable `:2611-2616`; hints from `Pdf::sampling_hints`
`src/pdfs/mod.rs:787-801`).

New harness: `ext_b2asi_lab.rs` (this directory; built with
`cargo build --release --no-default-features --offline --example ext_b2asi_lab` in `<scratch>/snap`).
Python: `ext_b2asi_mp_ref.py`, `ext_b2asi_binned_check.py`, `ext_b2asi_summ.py` (this directory).
Raw outputs: `outputs/b2asi_*.txt`. `b2asi_eps1d_all.txt` holds the SUMMARY and LIM lines. The per-position POS lines are
split into `b2asi_eps1d_pos_{a,b,c}.txt` (a: gauss and add1g; b: add2g and cb; c: dcb, voigt and bw). The tables are in
`b2asi_summary_1d.md`. All runs used `RAYON_NUM_THREADS=2`.

Conventions used in all `ext_b2asi_lab` tables:
- `eps = (S - S_quad)/S`, computed exactly as dNLL/dr at r = 0 on the library's r = 0 Asimov dataset divided by S
  (positive = signal deficit in the Asimov dataset, negative = signal excess). No reference quadrature involved.
  "Signal-yield error" below is `-eps`.
- `B_eff = S^2 / ∫ s^2/b dx` (evaluated with the reference mesh), `Z = S/sqrt(B_eff)`; every limit row uses Z = 1.
- Expected limits: CLs asymptotic, b-only Asimov, r_hat clamped at >= 0, background fixed (no nuisances), so q_A needs
  no profiling: own 1D solver. It agrees with the library driver `asymptotic_limits_parametric(blind)` run on the same
  model to <= 2.5e-6 on every row (`mine_def_vs_lib` column of `outputs/b2asi_eps1d_all.txt`).
- Reference ("ref"): proposed mesh (step 6) with 128 uniform panels, tol 1e-13, then every panel split in 4.
- Peak positions: 40 positions `mean = 100 + (14 + f)·28.125`, f = (j+0.5)/40, i.e. across base panel 14 of [100, 1000];
  background `exp(-0.004 x)`.

## 1. Re-run of claims (i) and (ii); definitions of B_eff and Z

**Level:** RUN (+ READ for the definitions)

Commands (in `<scratch>/work/b2asi`, B = `<scratch>/snap/target/release/examples`):
```
$B/ext_b2a_asimov geom sig=gauss sigmas=3,2,1,0.5,0.2,0.1 nf=100 nref=6400          > geom_gauss.txt
for s in addgauss add2gauss genericgauss prodgauss; do $B/ext_b2a_asimov geom sig=$s sigmas=5,3,2,1,0.5 nf=100 nref=6400; done > geom_composite.txt
for be in 1e2 1e4 1e6; do $B/ext_b2a_asimov masses sig=gauss sigmas=0.5 masses=493.890625,496.5625,500.78125,507.8125,514.84375,519.0625,521.734375 beff=$be zs=1 dosig=0; done > limits_gauss_s05.txt
for k in gauss add1g add2g cb dcb voigt bw; do for s in 5 3 2 1 0.5 0.2 0.1; do $B/ext_b2asi_lab eps1d $k $s 40 1e2,1e4,1e6; done; done > eps1d_all.txt
python ext_b2asi_summ.py eps1d_all.txt > summary_1d.md
```

**How the earlier harnesses define B_eff and Z (READ):**
- `ext_b2a_asimov.rs:334,466-472,510-513`: `B_eff = 2·sqrt(pi)·scale·b(M)`, with `b(M) = NB·p_b(M)` the background
  density (events/GeV) at the peak and `scale = sqrt(sigma^2 + Gamma^2/4)` (`Gamma` for BW). `S = zs·sqrt(B_eff)`, so the
  "Z" in claim (i) is `zs = S/sqrt(B_eff)` (the small-signal Asimov significance). For a Gaussian on a locally flat
  background `2 sqrt(pi) sigma b(M) = S^2/∫s^2/b`, i.e. the same as the definition used here.
- `ext_b2b_lab.rs:1292-1297` uses a different normalisation: `B_win = 4·sigma·b(M)` (background within ±2 sigma) and
  `S = z·sqrt(B_win)`; for a Gaussian `B_eff/B_win = sqrt(pi)/2 = 0.886`. Claim (i)'s numbers come from b2a.

**Claim (i), plain Gaussian — CONFIRMED with a small correction on eps.**

| sigma (GeV) | eps over 40 positions [min, max] (b2asi) | b2a geom, 100 positions: worst dS/S |
|---|---|---|
| 3 | [-1.28e-6, +6.8e-8] | +1.30e-6 |
| 2 | [-5.4e-6, +5.1e-6] | +5.41e-6 |
| 1 | [-5.3e-6, +4.78e-4] | -4.81e-4 |
| 0.5 | [+4.71e-4, +2.127e-3] | -2.127e-3 |
| 0.2 | [+1.347e-3, +2.699e-3] | -2.699e-3 |
| 0.1 | [+1.350e-3, +2.6994e-3] | -2.700e-3 |

The ceiling 2.6994e-3 equals `2(1-Phi(3))` = the Gaussian mass outside the outermost hints mu±3 sigma
(`src/pdfs/analytic.rs:177-181`). Correction: at sigma = 0.5 the worst eps is 2.13e-3; the 2.7e-3 ceiling is only
reached for sigma <= 0.2.

Bias relation (unclamped r_hat on the library's r = 1 Asimov, bisection on dNLL/dr):

| case | eps | r_hat - 1 | -eps·sqrt(B_eff)/Z |
|---|---|---|---|
| gauss 0.5, B_eff 1e2 | +2.127e-3 | -2.365e-2 | -2.127e-2 |
| gauss 0.5, B_eff 1e4 | +2.127e-3 | -0.2146 | -0.2127 |
| gauss 0.5, B_eff 1e6 | +2.127e-3 | -2.124 | -2.127 |
| cb 0.1, B_eff 1e4 | +2.97e-2 | -2.909 | -2.970 |

Confirmed in the linear regime. It is an absolute shift in r (equal to the relative shift only at r = 1). It holds
regardless of how large the shift is.

Median expected limit, library vs reference, sigma = 0.5 (7 positions, b2a harness, `outputs/b2asi_limits_gauss_s05.txt`):

| B_eff | median low by | 2.5 % quantile low by |
|---|---|---|
| 1e2 | 0.28 – 1.24 % | 0.48 – 2.14 % |
| 1e4 | 2.41 – 10.4 % | 4.36 – 18.1 % |
| 1e6 | 21.2 – 61.0 % | 34.9 – 76.4 % |

Confirmed as stated (0.3–1.2 / 2.4–10 / 21–61 %). The b2asi harness reproduces the worst position independently
(-1.240 / -10.397 / -60.973 % median). The r = 0 Asimov gives r_hat < 0, so r_hat is clamped at 0 and the limit is
always too low (anti-conservative).

mpmath cross-checks (independent `ext_b2asi_mp_ref.py`, 30 digits, closed-form normalisations; `outputs/b2asi_mp_ref.txt`):

| case | mpmath median | Rust reference | rel. diff |
|---|---|---|---|
| gauss sigma 0.5, M = 494.1015625, B_eff 1e4 | 1.97476240048 | 1.97476240 | < 3e-10 |
| gauss sigma 0.5, M = 494.1015625, B_eff 1e6 | 1.96144269029 | 1.96144339 | 3.6e-7 |
| BW Gamma 0.5, M = 495.5078125, B_eff 1e4 | 1.97916437794 | 1.97916435 | 1.4e-8 |

The mpmath NB (from the B_eff definition) also matches the Rust NB to the 7 printed digits (6.636794e6, 7.536469e6).

**Claim (ii), composite PDFs — CONFIRMED in magnitude for the excess side, but INCOMPLETE: the error is two-sided,
and the deficit side reaches −100 %.**

Signal-yield error (−eps) over 40 positions, single Gaussian wrapped in `Pdf::Add` (`add1g`, same density as `gauss`)
and RooAddPdf-like 0.7·G(sigma) + 0.3·G(3 sigma) (`add2g`):

| sigma | add1g [min, max] | add2g [min, max] | b2a geom addgauss, 100 pos: worst |
|---|---|---|---|
| 5 | [-0.0013 %, +0.0011 %] | [-0.0009 %, +0.0008 %] | -1.33e-5 |
| 3 | [-0.51 %, +0.48 %] | [-0.36 %, +0.34 %] | -0.54 % |
| 2 | [-10.3 %, +10.0 %] | [-7.2 %, +7.0 %] | -11.1 % |
| 1 | [-80.2 %, +102 %] | [-56.3 %, +71.6 %] | +103 % |
| 0.5 | [-99.98 %, +296 %] | [-80.5 %, +218 %] | +300 % |
| 0.2 | [-100 %, +779 %] | [-99.9 %, +604 %] | — |
| 0.1 | [-100 %, +1655 %] | [-100 %, +1304 %] | — |

The b2a "worst" column reports only the larger |value|. At sigma <= 0.5 the signal can also vanish almost entirely
from the Asimov dataset, when the peak falls between GL8 nodes of a 28.1 GeV panel. `Pdf::Prod` with one Gaussian factor
behaves the same as `add1g` (b2a geom `prodgauss`: identical numbers).

Consequence for limits (worst position each side, Z = 1): add1g sigma 3: B_eff 1e4 median −20.9 % / +20.5 %;
B_eff 1e6 −81.5 % / +229 %. sigma 2: B_eff 1e2 −35 % / +29 %, 1e4 −90.6 % / +384 %. sigma <= 1: limits wrong by
factors of 10–1000 (full table in `outputs/b2asi_summary_1d.md`).

**`Generic` is a different failure (new):** for `genericgauss` the b2a diagnostic dS/S is +6.4e17 (sigma 5), +2.0e51
(sigma 3), +8.1e116 (sigma 2) (`outputs/b2asi_geom_composite.txt`), and sigma <= 1 did not finish. These numbers do not
measure the Asimov quadrature. They show that the GenericPdf **normalisation** integral collapses: `integral_over_obs_and_grad`
(`src/pdfs/combinators.rs:111-155`) calls `adaptive_integrate_vec` (`src/pdfs/special.rs:576-650`) on the whole
[100, 1000] with no breakpoints. One GK15 panel whose 15 nodes all miss a narrow peak returns K15 ≈ G7 ≈ 0 within
atol = 1e-12, so the panel is accepted. Z is then too small by up to 1e-117, and every density evaluation of that
component is wrong, not only the Asimov dataset. Generic with sigma = 20 is fine (eps ≈ 6e-15,
`outputs/b2asi_eps1d_generic.txt`). See step 6 for what the closure check shows here.

## 2. CrystalBall, DoubleCrystalBall, Voigtian, BreitWigner

**Level:** RUN (same command as step 1, `eps1d_all.txt`). Shapes: CB alpha 1.2, n 3; DCB alpha_L 1.5, n_L 4, alpha_R 2,
n_R 6; Voigtian Gamma = sigma; BW Gamma (FWHM) = "sigma" column.

Signal-yield error −eps, [min, max] over 40 positions:

| sigma | gauss | cb | dcb | voigt | bw |
|---|---|---|---|---|---|
| 2 | ±5e-4 % | [-4.8e-4, +2.4e-4] % | -3.4e-5 % | +2.7e-7 % | -4.7e-6 % |
| 1 | -0.048 % | -0.030 % | -0.0030 % | -2.7e-5 % | -5.0e-4 % |
| 0.5 | [-0.213, -0.047] % | [-0.176, -0.013] % | [-0.066, -0.002] % | -0.0015 % | [-0.019, -0.0004] % |
| 0.2 | [-0.270, -0.135] % | [-1.19, -0.12] % | [-0.63, -0.08] % | [-0.067, -0.004] % | [-0.38, -0.05] % |
| 0.1 | [-0.270, -0.135] % | [-2.97, -0.12] % | [-1.40, -0.19] % | [-0.39, -0.07] % | [-1.42, -0.38] % |

All four shapes produce a pure deficit at small sigma, as expected from mass beyond the outermost hint. Unlike the
Gaussian, this deficit does not saturate. For CB the hints are `mu±3s, mu±a·s` (`src/pdfs/analytic.rs:418-422`), but the
power-law tail beyond mu−3s carries several percent. DCB hints reach `mu−(aL+2)s … mu+(aR+2)s` (`:646-657`). Voigt hints
reach ±6·sqrt(s²+Γ²/4) (`:869-883`), and BW hints reach ±4Γ (`mod.rs:795-799`). The CB deficit at sigma = 0.1 (3 %) is 11×
the Gaussian ceiling.

Limit errors (worst position, Z = 1, median / 2.5 % quantile; library minus reference):

| shape, sigma | B_eff 1e2 | B_eff 1e4 | B_eff 1e6 |
|---|---|---|---|
| cb 0.5 | (see raw) | -8.7 % / -15.3 % | -55.5 % / -72.2 % |
| cb 0.1 | (see raw) | -70.2 % / -82.7 % | -96.7 % / -98.2 % |
| dcb 0.5 | | -3.3 % / -6.0 % | -28.0 % / -44.2 % |
| dcb 0.1 | | -48.8 % / -66.4 % | -93.0 % / -96.2 % |
| voigt 0.5 | | -0.08 % / -0.14 % | -0.77 % / -1.42 % |
| voigt 0.1 | | -18.2 % / -30.3 % | -76.3 % / -86.6 % |
| bw 0.5 | | -0.96 % / -1.75 % | -9.1 % / -16.0 % |
| bw 0.1 | | -49.3 % / -66.8 % | -93.1 % / -96.3 % |

(The B_eff = 1e2 rows are in `outputs/b2asi_eps1d_all.txt`.) Rule of thumb, which the table confirms:
median shift ≈ −eps·sqrt(B_eff) in units of the limit, before saturation.

## 3. 2D and 3D channels

**Level:** RUN. Model: signal = `Prod(Gauss(x), Gauss(y)[, Gauss(z)])`, background = `Prod` of exponentials. Domains:
x ∈ [100, 200] (λ −0.02), y ∈ [0, 200] (λ −0.01), z ∈ [0, 100] (λ −0.015). Peak positions are random inside the middle
base panel of each axis (20 positions in 2D, 12 in 2D-b; seeded xorshift). The signal component has 2 or 3
observables, so it gets **no hints at all** (`src/parametric.rs:2613`). Default grids are 40×40 = 1600 and
16×16×16 = 4096 nodes.
```
$B/ext_b2asi_lab twod 0.02 0.005 20 1e2,1e4 16      # sigma_x = 2 (2 % of range), sigma_y = 1 (0.5 %)
$B/ext_b2asi_lab twod 0.05 0.02 12 1e2,1e4 16       # sigma_x = 5, sigma_y = 4
$B/ext_b2asi_lab threed 0.02 0.005 20               # sigma = 2, 1, 0.5
$B/ext_b2asi_lab threed 0.05 0.02 20                # sigma = 5, 4, 2
```

| case | signal-yield error −eps over positions [min, max] | median-limit error at worst position, B_eff 1e2 / 1e4 |
|---|---|---|
| 2D, sigma 2 % × 0.5 % | [−97.7 %, +188 %] | +805 % / +8123 % (r_hat_A = 15.9 / 159) |
| 2D, sigma 5 % × 2 % | [−0.59 %, +0.87 %] | +1.19 % / +37.8 % (2.5 % quantile: +4.4 % / +72.6 %) |
| 3D, sigma 2 %, 0.5 %, 0.5 % | [−100 %, +1720 %] | not computed |
| 3D, sigma 5 %, 2 %, 2 % | [−69 %, +165 %] | not computed |

Even 5 %/2 % resolutions, which are realistic for many 2D fits, bias the B_eff = 1e4 median by +38 %.

## 4. Binned-parametric channels

**Level:** READ + RUN. `generate_asimov_parametric_at` sets `counts[b] = Σ_c ν_c · P_c(bin b)` with
`P_c = comp.pdf.bin_integrals_and_grad(bin_edges)` (`src/parametric.rs:2763-2789`). The per-bin integrals come from
`integral_and_grad` per bin, normalised by their sum (`src/pdfs/mod.rs:612-672`). The continuous GL8 quadrature is
**not** used. Checked against mpmath (erf / direct quadrature) for every bin within ±5·max(sigma, bin width) of the peak:
```
$B/ext_b2asi_lab binned {gauss|generic|cb} <binw> <mean> <sigma>   > binned.txt
python ext_b2asi_binned_check.py binned.txt
```

| signal, bin width, sigma | max \|count/exact − 1\| | max \|count − exact\|/S |
|---|---|---|
| gauss, 1 GeV, 0.1 | 1.2e-15 | 1.0e-15 |
| gauss, 9 GeV, 0.1 | 7.8e-16 | 5.6e-15 |
| generic, 1 GeV, 0.1 | 1.2e-15 | 1.0e-15 |
| generic, 9 GeV, 0.1 | 7.8e-16 | 5.6e-15 |
| generic, 9 GeV, 5 | 6.5e-16 | 5.0e-15 |
| cb, 9 GeV, 0.1 | 7.8e-16 | 5.6e-15 |

The binned-parametric Asimov dataset is exact per bin to machine precision. That includes `Generic`: its per-bin
adaptive integration starts on 9-GeV intervals, which resolve a 0.1-GeV peak. In the unbinned case it starts on the
whole domain.

## 5. Conditional observables (every (n/64)-th event)

**Level:** RUN. Model: m ∈ [100, 180], signal `Gauss(m; 125, sigma = Obs(sigma_m))`, S = 30, background
NB = 1e4·exp(−0.02 m). sigma_m ~ lognormal(median 1.5 GeV, 0.35), N = 2000 events (stride 31, so 65 events used).
TRUE = all 2000 events, each with a fine graded mesh.
```
$B/ext_b2asi_lab cond 2000 40 30 1e4 > cond_N2000.txt
```
Side finding (RUN): with `sigma = Obs(1)` the Gaussian hints are `mu±k·NaN` except mu itself, so only the breakpoint
125 survives. A replica using `composite_gl8_nodes(lo, hi, 32, [125])` reproduces the library exactly (16640 nodes,
0.0 difference).

| Asimov construction | median expected limit | rel. to TRUE |
|---|---|---|
| TRUE (all events, fine mesh) | 1.85037237 | — |
| all events, library quadrature | 1.85037219 | −9.6e-8 |
| library, input sorted ascending in sigma_m | 1.83827967 | −0.65 % |
| library, input sorted descending | 1.85684850 | +0.35 % |
| library, 40 random orders | — | mean +0.18 %, sd 2.29 %, max \|.\| 5.5 % |

At sigma_m ≈ 1.5 GeV the quadrature is harmless. The subsampling is the issue. Choosing 64 events adds a ±2.3 % (1 sd)
spread to the expected limit, and the result depends on file order. Sorted input acts as a systematic quantile sample
starting at the minimum, so it biases toward the best (ascending) or worst (descending) resolutions.

## 6. Proposed replacement (example-only implementation)

**Level:** RUN. Implemented in `ext_b2asi_lab.rs` (`collect_feats`, `graded_edges`, `adapt_edges`,
`proposed_axis_nodes`, `closure`):
- features are collected recursively through `Add`/`Prod` from each 1D leaf's hints: centre = median hint, scale =
  smallest gap between hints;
- the graded mesh uses panels of width scale/2 out to ±12·scale, then widths growing by ×1.4 up to the uniform width,
  united with the hint points and with 32 uniform panels (16 per axis in 2D);
- adaptive bisection splits a panel wherever GL8 on the panel and on its two halves differ by more than 1e-10 for any
  component's normalised density (component total = 1);
- the closure check is Σ w_i p_c(x_i) − 1 for every component.

1D results (all 7 shapes × 7 sigmas × 40 positions, `outputs/b2asi_summary_1d.md`):

| | default | proposed |
|---|---|---|
| max \|eps\| (gauss … bw, add1g, add2g) | up to 16.5 (add1g sigma 0.1) | ≤ 1.6e-13 (dcb 0.1); ≤ 1.1e-11 (bw) |
| max \|closure\| | not checked by the library | ≤ 1.6e-13 (≤ 1.1e-11 for BW) — passes 1e-9 |
| nodes | 256–312 | 760–1464 |
| generation time | 2e-5 – 3e-4 s | 3e-4 – 1e-3 s (Voigtian: 0.2–0.3 s, from Voigt evaluation cost) |
| median-limit error vs reference | up to −97 % / +10^5 % | ≤ 2e-6 for B_eff ≤ 1e4; ≤ 1e-4 at B_eff 1e6 (solver round-off; mpmath agrees with the reference to 3.6e-7 there) |

The graded mesh alone reaches the same eps as graded + bisection on every 1D row (`eps_graded_only` column).
Bisection never triggered for these shapes.

2D (step-3 scenarios): proposed eps ≤ 1.7e-15, closure ≤ 7.3e-14, median limits equal to the reference to ≤ 5.7e-8.
Cost: 272k–419k tensor nodes (vs 1600), generation 0.04–0.06 s, one expected-limit solve 3.7–6 s (vs 0.03 s).
3D tensor meshes would need 576–776 nodes per axis (≈ 2–4·10^8 points), so 3D was not run with the proposed mesh. A
tensor graded mesh is not viable in 3D; it would need sparse/product-aware quadrature or per-component exact sums.

Generic: the proposed scheme cannot fix a GenericPdf with a narrow peak. Generic has no hints, and its library
normalisation (step 1) is already wrong. The closure check is the useful part here: it reports the wrong normalisation.
For Generic sigma = 20 the closure is 5.9e-15. At sigma = 5 (1 position, M = 497.27; the run was killed after it):
eps_def = eps_prop = eps_ref = −3.7e13 and closure = +3.7e13 for the signal. The library's own Z is too small by a
factor of about 3.7e13, so every quadrature, the reference included, gives "S_quad = 3.7e13·S". Bisection, driven by
the mis-normalised density, grew the mesh to 35232 nodes but cannot repair the normalisation
(`outputs/b2asi_eps1d_generic.txt`). Each Generic evaluation re-runs the adaptive normalisation, so the 7.9M-node
reference took > 9 min per position. That is why the run was stopped.

## 7. What Combine does (READ)

Files read: `src/AsimovUtils.cc`, `src/ToyMCSamplerOpt.cc`, `src/AsymptoticLimits.cc` (copies in
`<scratch>/work/b2b/dl_*`, upstream commit 4d199a0c), `src/Combine.cc` and `src/utils.cc` (fetched to
`<scratch>/work/b2asi/dl_*`, main branch on 2026-12-03).
- `AsymptoticLimits::asimovDataset` (AsymptoticLimits.cc:773-799) calls `asimovutils::asimovDatasetNominal` (blind /
  `--noFitAsimov`) or `asimovDatasetWithFit`. Both build `toymcoptutils::SimPdfGenInfo(pdf, obs, preferBinned=false)`
  and call `generateAsimov` (AsimovUtils.cc:22-34, 77-79). `combine -t -1` does the same (Combine.cc:915-929).
- `SinglePdfGenInfo::generateAsimov` (ToyMCSamplerOpt.cc:137-165) goes to `generateWithHisto(..., asimov=true)` unless
  the runtime defines `TMCSO_PseudoAsimov` (N unbinned weighted random toys) or `TMCSO_AdaptivePseudoAsimov` are set.
  The adaptive variant counts `getBins()` per observable, **or 100 if unset**.
- `generateWithHisto` (ToyMCSamplerOpt.cc:192-260): `pdf->createHistogram("htemp", x[, y, z], Scaling(false))` over the
  observable's own binning. It rescales so that `Integral("width")` equals expectedEvents of the **total** pdf, then adds
  one weighted entry per bin at the **bin centre** with weight `binwidth·content`. It supports at most 3 observables and
  throws for more.
- So Combine's Asimov dataset for an unbinned channel is a binned, midpoint-rule dataset in the observable's RooRealVar
  binning. RooFit's default for a `RooRealVar` is 100 bins; analyses usually override it with `setBins` (that is
  workspace content, not Combine code). The bin contents are pdf values at bin centres, which is RooFit
  `fillHistogram` behaviour (not read here, from knowledge). They are renormalised only in total, not per component.
- Implication: "parity with Combine" would mean a 100-bin (or `getBins()`) bin-centre dataset. That has its own
  narrow-peak error: a sigma = 0.5 GeV peak sampled on 9-GeV bins. It is not an exact-integral target. The Rust
  generator is far more accurate than that construction for peaks wider than its panels. Matching Combine numerically
  for narrow peaks would require reproducing its binning, not improving the quadrature.

## Not done
- No Combine/ROOT execution (not installed; Docker disallowed). Step 7 is source reading only. RooFit `fillHistogram`
  bin-centre behaviour is stated from knowledge, not read.
- 3D expected limits, and the proposed mesh in 3D (too large as a tensor product).
- Limits with floating background or nuisance parameters (all limit rows have only r free).
- Generic PDF sweeps for sigma ≤ 1 (the library normalisation already fails at sigma = 5; adaptive integration is slow).
- Landau and Argus signals; weighted conditional datasets; conditional runs with N > 2000 (TRUE costs ~45 s at N = 2000).
- Unclamped r_hat values of ±19/−21 in the raw tables are the bisection bounds [−20, 20], not real values (they occur
  only where |eps|·sqrt(B_eff) ≫ 1).
