# b4pdf: numerical audit of src/pdfs/ (continues b4)

Snapshot: main@8c8e2ba (v0.6.0). All `file:LINE` references are to that tree (`<scratch>/snap`).
Method: the Rust examples `ext_b4pdf_main.rs` (steps 1-5) and `ext_b4pdf_grad.rs` (step 6) print TSV rows.
`ext_b4pdf_ref.py` recomputes every row with mpmath at 60 digits. Densities are compared as the ratio
density/integral, so normalisation conventions cancel. Raw rows: `outputs/b4pdf_main.tsv.txt`,
`outputs/b4pdf_grad.txt`. Reference summary: `outputs/b4pdf_ref_main.txt`.
Gradient check: the central difference is Richardson-extrapolated at 5 step sizes (1e-2 to 1e-6 times max(|p|, 0.1)),
and the step that agrees best is kept. The relative error is |analytic − FD| / max(|FD|, |analytic|, 1e-8·|p(x)|/scale).

## Step 1: ProdPdf with conditional factors

**Verdict: DEFECT.** The per-event-error model is exact. But when a conditional factor shares its normalised
observable with an unconditional factor, the product is not normalised, and nothing reports it.
**Level:** RUN.
**Cases:** 7 product layouts × 8 events (m, σ_m) on m ∈ [100,150], σ_m ∈ [0.5,30], with params
(μ=125, s=1.1, λ_σ=−0.12, λ_m=−0.03, f=0.7), plus 5 points of a same-observable product.
- **Per-event-error model:** Gauss(m | μ, s·σ_m) uses `ParamRef::MixedExpr("@0*@1",[Param, Obs])` with
  `conditional_obs=Some([m])`, multiplied by Exp(σ_m).
  - The density agrees with the hand-computed truncated Gaussian (normalised over m only, separately for each
    event's σ_m) times the normalised Exp(σ_m). **Worst relative error 2.5e-14** (worst row m=125, σ_m=1).
    The events include strong truncation (σ = 27.5 on a 50-wide range).
  - ∫dm p(m,σ_m) / q(σ_m) = 1 to within 1.1e-15 for every σ_m.
  - `eval_log_norm_batch` equals Σ log p to the last digit. The batch gradient equals the per-event sum to within 9e-16.
  - A conditional `AddPdf` (0.7·Gauss(m|σ_m) + 0.3·Exp(m)) is also exact: worst relative error 1.0e-14, normalisation 1.1e-15.
  - Path: `src/pdfs/mod.rs:392-478` → `eval_leaf_norm_and_grad`, `src/pdfs/mod.rs:499` (the integral over m only, at this event's x).
- **Gradients:** the analytic gradient matches central differences. The step-6 rerun with the robust step gives a
  worst of 3.8e-10 for the conditional product and 7e-6 for the conditional AddPdf (on a component ~1e-9 of the
  value scale). The 2e-5 to 7e-4 values in the step-1 table (`P1 grad FD`) come from the coarse fixed step at
  densities ≤1e-80 or on gradient components ≤1e-12. They are FD noise, not defects.
- **Same-observable product, no conditional factor:** Gauss(m)·Exp(m) agrees with mpmath to within 4.4e-15.
  Its gradient agrees to within 8.6e-11.
- **DEFECT, case D:** `[Gauss(m|σ_m) cond on m, Exp(m), Exp(σ_m)]`. ∫dm p(m,σ_m)/q(σ_m) = **0.0182** instead of 1,
  for every σ_m. The code returns the product of two densities that are each normalised over m.
  - Cause: `unconditional_disjoint` (`src/pdfs/combinators.rs:1180-1195`) looks only at unconditional factors.
    So `eval_norm_and_grad` (`:1363-1386`) multiplies separately normalised factors that share m.
- **DEFECT, case E:** `[Gauss(m|σ_m) cond on m, Exp(m), Bernstein(m)]`. The ratio ranges from **0.0034 to 4.0**,
  depending on σ_m.
  - The overlap branch (`:1388-1411`) divides the *unnormalised* conditional Gaussian times the other factors by
    `integral_and_grad_at`. With `has_cond` set, that integral (`:1258-1284`) returns only Z_Exp·Z_Bern and ignores
    the overlap and the conditional factor.
  - The batch path (`:1490-1545`) uses the same Z.
  - The log-likelihoods are finite and the fit runs, with a normalisation that depends on the parameters.
- **Loud, not silent:**
  - (B) The Obs-dependent Gaussian marked `conditional_obs: None` inside a product gives Err
    ("overlapping ... got 2 observables").
  - (G) The bare leaf with an Obs-dependent σ works in `eval_norm`, but `eval_log_norm_batch` gives Err
    "sigma NaN". The batch path calls `integral_and_grad` with an empty cond_x (`src/pdfs/mod.rs:555`).
- **Practical severity:** Medium-Low. Only users who put an unconditional factor on the same observable as a
  conditional factor are affected (for example an efficiency or acceptance shape times a resolution model).
  For them the likelihood is silently mis-normalised and the fit is biased.
  I did not check what RooFit does for this layout, because ROOT is not installed.
- **Smallest fix:** in `unconditional_disjoint`, count each conditional factor's `conditional_obs` as occupied
  observables. In `integral_and_grad_at`/`eval_norm_and_grad`, return Err when a conditional factor overlaps an
  unconditional one (or integrate the product numerically over the shared observable at fixed conditioning values).

## Step 2: DoubleCrystalBall

**Verdict: DEFECT (minor).** The integral loses about 7 digits when α ≲ 1e-4. Everything else is clean to 3e-9 or better.
**Level:** RUN.
**Cases:** 180 integrals and 900 densities. The grid is (n_L,n_R) ∈ {(1,1), (1+1e-12,1+1e-12), (1+1e-8,1.0001),
(3,150), (150,1), (0.5,0.5)} × (α_L,α_R) ∈ {(1e-6,1e-6), (0.05,3), (1,1), (3,0.05), (40,40), (8,1e-6)} × ranges
[100,180], [100,110] (left tail only), [140,180] (right tail only), [124.9,125.1] (core, with junctions inside or
outside), [124,180]. μ=125, σ=1.5.
- **Worst relative error 5.0e-8** (integral and density alike), at n=(3,150), α=(1e-6,1e-6) on [124.9,125.1].
  All 6 cases above 1e-9 have α ≤ 1e-6. n → 1 itself is smooth (1.5e-9 worst, only together with α=1e-6).
  Every case with α ≥ 0.05 is below 1e-9.
- **Likely cause (READ):** `cb_tail_integral_and_derivs` computes `u = w.ln()` with `w = 1 + (a/n)·d`
  (`src/pdfs/analytic.rs:227-230`). The same pattern is in `cb_tail_eval_and_derivs` (`:195-199`).
  When (a/n)·d ~ 1e-8, `ln(w)` has a relative error of about 1e-16/1e-8. I did not test the fix.
- **Gradient (step 6):** worst 8e-9.
- **Practical severity:** Negligible. Physical DCB fits have α ~ 0.5-3.
- **Smallest fix:** `let u = ((a / n) * d).ln_1p();` in both helpers.

## Step 3: Numerical-normalisation paths

**Verdict: DEFECT.** The adaptive quadrature misses narrow features that fall between its nodes. Its absolute
tolerance makes `GenericPdf` normalisation depend on the overall scale of the formula. The 2D `GenericPdf` uses a
fixed, non-adaptive 32-point outer rule.
**Level:** RUN (plus READ for the inventory).

**Inventory of numerical normalisation (READ):**

| Where | Method | Breakpoints |
|---|---|---|
| `GenericPdf` 1D (`combinators.rs:128-148`) | `adaptive_integrate_vec`, rtol 1e-10, **atol 1e-12**, depth 14 | none |
| `GenericPdf` 2D (`combinators.rs:170-213`) | **fixed GL32 outer** × adaptive inner | none |
| Overlapping `ProdPdf` (`combinators.rs:1318-1342`) | adaptive | hints only from Gaussian/CB/DCB/Voigtian/Landau/Argus/BW factors |
| `Voigtian` general (`analytic.rs:816-841`) | adaptive | 7 hints |
| `Voigtian` dZ/dΓ at Γ=0 (`analytic.rs:799`) | adaptive | — |
| `Argus` (`analytic.rs:1190-1225`) | GL32 if p ≥ 0 and \|c\| ≤ 50, else adaptive | — |
| `Dijet` (`analytic.rs:2033-2053`) | adaptive in ln x | — |
| Landau CDF (`special.rs:769-856`) | GL32 panels | — |

`gauss_legendre_64` is not used by any PDF. `adaptive_integrate` (scalar) is not used in src/pdfs.
`Pdf::Hist` is exact (piecewise-constant or linear closed form): the integral agrees with mpmath to 8.4e-15
(6 cases, partial bins and partial segments).

Findings (cases = rows in `outputs/b4pdf_ref_main.txt`):

- **GenericPdf 1D, narrow Gaussian on [0,1].** 30 cases: σ/range ∈ {1e-2, 3e-3, 1e-3, 1e-4, 1e-5} × 6 peak
  positions, including 0.5519462, which lies between the centre node and the first Kronrod node.
  - σ = 1e-2: all 6 positions are correct.
  - σ = 3e-3: 2 of 6 positions are silently wrong. With the peak between nodes, Z = 1.6e-66 instead of 7.5e-3
    and the normalised density is **6.2e65 instead of 133**. At μ=0.77 it is 7.7e13. Both are returned as Ok.
  - σ = 1e-3: 2 of 6 positions are silently wrong (by factors of 1e86 and 1e114), 1 returns Err, and 3 are correct.
  - σ = 1e-4: densities like 1e101, 3e186, or **Ok(inf)** (Z = 1.1e-311 subnormal at μ=0.9995), or Err.
  - σ = 1e-5: Err at every position.
  - The early stop is the `|K15−G7| ≤ tol` test on a panel where every node sees ~0 (`special.rs:675-687`).
- **Scale dependence (atol).** The same Gaussian (σ=0.05) multiplied by a constant `@3` (6 scales):
  - scale 1e-10: density error 5.6e-7
  - scale 1e-12: **5.5e-3**
  - scale ≤ 1e-14: 5.5e-3 (one panel, no refinement)
  - The normalised density should be scale-invariant. `atol = 1e-12` (`combinators.rs:131`) dominates once the
    integrand is ≲ 1e-12.
- **GenericPdf 2D** with σ in the outer variable (6 cases):
  - σ = 0.1: correct.
  - σ = 1e-2: Z wrong by **72-79 %**.
  - σ = 1e-3: wrong by a factor of 1e88-1e125.
  - All are returned as Ok. Cause: the fixed GL32 outer rule (`combinators.rs:175`).
- **Overlapping ProdPdf** of a narrow peak × Exp on [0,1] (3 σ values each):
  - With a Generic peak (no hints): Err at σ = 1e-3 and 1e-4.
  - With a hinted Gaussian peak: σ = 1e-4 gives **2.7e-3** error. That is exactly the mass beyond ±3σ: hints stop at
    μ±3σ (`analytic.rs:177-181`) and the long outer panels never see the tails.
  - σ ≤ 1e-3 is fine.
- **Argus.**
  - The GL32 path is clean at c = −50, −49.99, 49 (all < 1e-9). The adaptive path is clean at c = −50.01 and p = 0.25, 2.3.
  - For p ∈ (−1, −0.5) the integrand s^{2p+1} is singular at s=0 and the adaptive rule silently stops:
    p = −0.9 is off by **4 %** and p = −0.99 by **65 %** (27 cases; worst c=−5, p=−0.99, [0, 5.29]).
- **Dijet.**
  - Realistic parameters, 2 or 5 parameters on [1000,8000], and even values of 1e-17: ≤ 1.1e-10 (7 cases).
  - p1 < 0 (an integrable singularity at u → 1) near √s: 1.7e-4 (p1=−0.9) and **9.0e-4** (p1=−0.5).
  - Domain hi = √s is rejected (Err).
- **Voigtian with gradient:** see step 6. The adaptive rule fails (Err) for σ/Γ between ~1e-8 and ~3e-3.
- **Practical severity:** High for `GenericPdf` (RooGenericPdf) signal models with resolution/range ≲ 3e-3
  (for example a 1 GeV peak on a 300-1000 GeV window) and for any small-valued formula. The result is either a hard
  failure or, worse, an Ok density off by many orders of magnitude, which would bias every fit that uses it.
  Medium for 2D GenericPdf. Low for Argus p<0 and Dijet p1<0 (unusual parameters).
- **Smallest fix:**
  - In `adaptive_integrate_vec`, never accept a depth-0 panel. Seed at least 8-16 uniform panels (or, for Generic,
    sample the formula on a grid to find peaks and pass them as breakpoints).
  - Make `atol` relative: for example `atol = 1e-14 · max|f|` from the seed evaluations, instead of 1e-12.
  - For 2D Generic, use adaptive quadrature on the outer variable too.
  - Extend the Gaussian/CB hints to ±8σ.

## Step 4: AddPdf coefficient edge cases

**Verdict: CLEAN** (the arithmetic is exact; invalid mixtures are not clamped). Behaviour per case below.
**Level:** RUN.
**Cases:** 13 coefficient configurations × 4 x-points. **Worst relative error 1.2e-15** against the mpmath mixture of
normalised components (40 cases).
- **Fractions summing above 1, negative fractions, recursive fractions outside [0,1], or extended mode with one
  negative yield and a positive total:**
  - `eval_norm` returns the **negative density** unchanged: no clamping, no NaN, no Err. For example f=1.3 at x=100
    gives −0.01528, which matches the reference.
  - `eval_log_norm_batch` returns **Err** ("non-positive normalized AddPdf value") only when an event lands where the
    mixture is ≤ 0. Otherwise it returns a finite log-likelihood.
  - `bin_integrals_and_grad` returns **negative bin probabilities without error**, for example [−0.185, 1.240, −0.055].
  - `Pdf::integral` returns the raw weighted sum.
- **Extended mode, total yield ≤ 0** (yields 10 and −20, or 0 and 0): Err in `eval_norm`, batch, integral and bins.
  But `expected_events_and_grad` returns `Some(-10)` and `Some(0)` without error (`combinators.rs:1048-1060`).
- **NaN fraction:** Err everywhere. `eval_unnorm` returns NaN.
- **Recursive fractions in range:** the weights f0, (1−f0)f1, (1−f0)(1−f1) are reproduced exactly.
- **Gradients (step 6):** non-recursive, recursive and extended modes are all consistent (worst 5e-6, on components
  ~1e-13 of the value).
- **Note:** RooAddPdf likewise does not clamp. I did not verify RooFit's handling here. If anything downstream
  consumes `bin_integrals_and_grad`, it must check for negative probabilities itself.

## Step 5: Tail and limit cases

**Verdict: CLEAN numerically.** Failures are loud (Err) except for one silent underflow of the Exponential density
to 0, and Landau's far-tail window loses about 4 digits.
**Level:** RUN.
- **Gaussian and CrystalBall over far windows** (16 + 50 cases): [8,9], [30,31], [37,38], [−31,−30], [8,1000];
  CB with α = ±2, n ∈ {3,1}, including the power-law tail window.
  - **Worst relative error 4.6e-11** (Gaussian, x=38 in [37,38], where the density is 1.9e-15).
  - At [38,39] both return Err "non-positive normalization integral 0". `erfc` underflows to 0 for x ≳ 26.6
    (≈ 37.6σ) instead of returning subnormals. The `erfc` spot checks are otherwise correct to within 7e-14.
  - Practical severity: none.
- **Exponential** (`exp_integral_and_deriv`, `special.rs:325`), 11 integrals and 41 densities. λ ∈ {0, 1e-300,
  −1e-12, 1e-8, −1e-3, ±0.0125 (the Taylor/closed-form switch at |z|=0.5, probed at 1+1e-12 on either side),
  −0.05, −1, +1, −30}:
  - Integral: worst relative error **1.2e-16**. dI/dλ: **1.5e-16**. Density: ≤ 1e-15. The switch is seamless.
  - λ=−1 on [750,760]: Err (Z underflows to 0).
  - λ=+1 on [700,800]: Err (overflow).
  - λ=−1 on [700,800]: the density at x=800 is **0** where the true value is 3.7e-44, because e^{λx} underflows in
    `eval_unnorm` (`analytic.rs:1292`). That is silent, and gives log 0 = −∞ for such an event.
  - RooExponential evaluates exp(c·x) the same way. Severity: Low.
- **PowerLaw,** α ∈ {−1, −1+1e-12, −1−1e-9, −1+1e-6, −5, 3, −0.5} on [1,1000] and [100,180]:
  - Integral: worst 2.0e-15. dI/dα: 1.9e-15. Density: 2.1e-15 (42 cases).
- **Chebychev,** orders 3, 10, 15, 20 on the full range, a subrange, and a 0.5-wide edge window:
  - Integral: worst 3.9e-15 (12 cases). Density: 4.0e-15 (36 cases).
- **Landau** (6 windows):
  - Density against the mpmath Fourier integral: worst 3.4e-11 (12 cases).
  - Integral: worst **6.4e-5** on [1e6, 1e6+1]. Cause: the difference of two CDFs near 1 (`analytic.rs:1056`,
    `special.rs:769-856`). The [1e4, 1e4+1] window gives 5.1e-10, and all others are below 1e-11.
  - Practical severity: negligible.
  - Smallest fix: integrate the upper tail as 1−CDF, or switch to the ~1/λ² asymptotic form for λ ≫ 1.
- **Bernstein with `squared_coeffs`** (degree 5, mixed-sign coefficients, full range and subrange):
  - Integral: worst 3.0e-16. Density: 2.4e-16.
- **Dijet at the edge:** see step 3 (≤ 1e-10 for regular p1; up to 9e-4 for p1<0 near √s).

## Step 6: Gradient check for every Pdf type

**Verdict: DEFECT (narrow).** The analytic gradients are consistent for all 19 variants. But `Voigtian` cannot
return a gradient (Err) when σ/Γ ≲ 3e-3.
**Level:** RUN.
**Cases:** 3 parameter points × 3 x-points (or as listed) for each variant. The count n is the number of compared
gradient components. Worst relative discrepancy:

| Type | n | worst | Type | n | worst |
|---|---|---|---|---|---|
| Gaussian | 18 | 5.7e-11 | Chebychev | 30 | 1.7e-10 |
| CrystalBall | 36 | 2.4e-10 | Laurent | 27 | 6.9e-8 † |
| DoubleCrystalBall | 54 | 8.2e-9 † | Dijet | 36 | 1.1e-11 |
| Voigtian | 18 (+3 Err) | 4.1e-11 | Generic | 27 | 6.2e-5 † |
| BreitWigner | 18 | 8.5e-12 | Hist (no params) | 3 | 0 (gradient identically 0) |
| Landau | 18 | 4.7e-11 | Add non-recursive / recursive / extended | 54 each | 4.0e-6 / 4.8e-6 / 3.5e-6 † |
| Argus | 27 | 5.2e-9 | Prod factorized 2D / overlapping 1D | 36 each | 9.8e-11 / 9.8e-11 |
| Exponential | 9 | 1.2e-12 | Prod conditional / conditional AddPdf | 36 each | 3.8e-10 / 7.3e-6 † |
| SumExp | 36 | 2.5e-6 † | ParametricShapeBin | 18 | 1.5e-7 † |
| PowerLaw | 9 | 1.1e-11 | Bernstein / Bernstein(squared) | 30 each | 6.8e-12 / 1.0e-8 |

† The worst entry falls on a gradient component that is 1e-9 to 1e-13 of the value scale. Examples: SumExp
3.7e-12 at p=1.1e-2; Generic 4.2e-15 at p=1.2e-3; Add 1.3e-15 at p=2.6e-2. ParametricShapeBin is ~1e-18 where the
exact value is 0, by symmetry. These are within the quadrature tolerance or FD noise. Every component larger than
1e-8 of the value scale agrees to better than 1e-8.

- **Voigtian failure:**
  - `eval_norm_and_grad` returns **Err "adaptive vector quadrature exceeded subinterval limit"** for
    Γ=3 with σ ∈ [1e-6, 0.01], and for Γ=0.5 with σ ∈ [1e-8, 3e-3].
  - `eval_norm` without the gradient succeeds at the same points. Above 1e-8·Γ the exact Cauchy branch takes over
    (`analytic.rs:762`).
  - Cause: the convergence test applies rtol/atol to each gradient component separately (`special.rs:677-685`).
    The ∂V/∂σ and ∂V/∂Γ integrands are sharply structured for σ ≪ Γ, and the 4096-panel cap (`special.rs:624-631`)
    turns into Err.
  - Practical severity: Medium-Low. A Voigtian fit in which σ floats towards 0 relative to Γ (or a model with a fixed
    small σ) fails at the first gradient evaluation.
  - Smallest fix: judge the gradient components against max(|ext_k|, scale·|value|) rather than per component, and
    when the panel cap is reached accept the current estimate instead of returning Err (or widen the Cauchy switch).

## Not done
- ParametricShapeBin and HistPdf sampling, and `sample()` for every type (out of scope).
- 2D `GenericPdf` scale/atol dependence, and conditional `GenericPdf` (`integral_over_obs_and_grad` with conditioning
  observables). Both are READ only.
- The Voigtian general-path accuracy without the gradient was not re-measured (b4 covered it).
- I did not test the DCB `ln_1p` fix or any other proposed fix (the snapshot is read-only).
- I did not compare against RooFit/Combine output for the mis-normalised conditional products or for negative AddPdf
  coefficients, because ROOT is not installed. Statements about RooFit behaviour are unverified.
- Laurent with non-integer powers, SumExp with many terms, and Chebychev beyond order 20 were not tested.
