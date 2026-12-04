# Track T4 `pdf` — parametric Asimov and PDF numerics (Part A.4), exotic constraint PDFs and morphing (Part B)

Read `00_GROUND_RULES.md` first. Then: Round 1 report §7.2 and §7.4 in full; Round 1 `findings/b2asi.md`,
`findings/b4pdf.md`. Then
`git -C /Users/derekgrove/Code/combine-fit diff 58f3642 b58cd41 -- src/parametric.rs src/pdfs/` and
`tests/hardening_parametric.rs` (read what it covers so that you test what it does not).

## Primary 1 — `EXT-03`, `EXT-04`, `EXT-05`, `EXT-14`, `EXT-17` (Part A.4)

Round 1 harnesses and references: `ext_b2asi_lab.rs`, `ext_b2a_asimov.rs`, `ext_b2asi_mp_ref.py`,
`ext_b2asi_summ.py`, `ext_b2asi_binned_check.py`, `asimov_xcheck_mpmath.py`, `ext_b4pdf_main.rs`,
`ext_b4pdf_grad.rs`, `ext_b4pdf_ref.py`, `ext_b4_probe.rs`, `b4_reference_mpmath.py`; live cards and workspaces
`live/inputs/asimov/`; Combine's limits for them `live/outputs/asimov_combine_limits_from_trees.txt`.
The fix now lives in `generate_asimov_parametric_at` (`src/parametric.rs` ~:2909) with
`ASIMOV_CLOSURE_TOL = 1e-9`, `ASIMOV_ADAPT_TOL = 1e-10` (~:2629), a node budget for multi-D (~:3134), and in
`src/pdfs/combinators.rs` (1,339 changed lines).

Round 1 numbers:
- `ext_b2asi_lab eps1d <shape> <sigma> 40 1e2,1e4,1e6`, signal-yield error of the Asimov dataset on [100, 1000]:
  Gaussian up to −0.27%; CrystalBall up to −3.0% at σ = 0.1; inside an `Add` −100% … +1,655% at σ = 0.1.
- Eight live cards, `-M AsymptoticLimits --run blind -m 125`, median (Combine | `combine-fit` at `8c8e2ba`):
  control σ = 1.5 on [100, 180] 1.9766 | 1.9743; Gaussian σ = 0.5 at 493.89, B_eff = 1e4: 1.9766 | 1.7694; same at
  507.81: 1.9766 | 1.9272; same at B_eff = 1e6: 1.9609 | 0.7654; default binning (100 bins): 0.0192 | 1.7694
  (Combine itself is wrong there); two-Gaussian core σ = 3 at 508.16: 1.9766 | 1.6785; at 504.65: 1.9766 | 2.2640;
  core σ = 2 at 505.35: 1.9766 | 7.5671.
- `EXT-14` `GenericPdf` on [0, 1]: at σ/range 3e-3 a "normalised" density of 6.2e65 instead of 133, returned
  as `Ok`; at 1e-4 values like 1e101 or `Ok(inf)`; at 1e-5 an error at every position; multiplying the formula
  by 1e-12 changed the normalised density by 0.55%; 2D path 72–79% wrong at σ = 1e-2 of the range.
- `EXT-05` conditional Asimov: 40 random orderings of the same 2,000 events → median limit spread 2.3% (max 5.5%).
- `EXT-17` `ProdPdf` with a conditional factor sharing its observable with an unconditional factor: ∫dm = 0.018
  in one layout, 0.003 … 4.0 in another.
- Voigtian gradients: an error for σ/Γ between 1e-8 and 3e-3.
- 2D / 3D: signal-yield error −98% … +188% (2D, resolutions 2% and 0.5% of range), −100% … +1,720% (3D).

Do:
1. Re-run all of the above against `b58cd41` (library calls, not harness copies), old vs new side by side. For
   the eight live cards run only `combine-fit` and compare with Combine's stored numbers.
2. `GenericPdf`: σ/range from 1e-2 down to 1e-4 and 1e-5 at several peak positions, formula scale ×1e-12 and
   ×1e+12, the 2D path, a peak at the range edge and one outside the range, two peaks of very different widths,
   a formula with a discontinuity. Each case must be right to a stated accuracy or a loud error.
3. Conditional Asimov: ≥ 40 random permutations of the event order (spread must be ~0), sorted both ways, a
   weighted conditional dataset, few events (< 64) and many (> 1e5; cost?).
4. `ProdPdf` overlapping conditional + unconditional layouts: error, or ∫ = 1 to what accuracy? Check the
   non-overlapping m | σ_m case did not regress (Round 1: exact to 2.5e-14).
5. 2D and 3D: what happens on closure failure — a loud error naming the component, a silent fallback, or a
   very slow success? Time it. Find the boundary between "works" and "refuses" in resolution/range.
6. Voigtian gradients vs Richardson finite differences across σ/Γ ∈ [1e-8, 3e-3] and on both sides of it.
7. **Try to get a wrong expected limit past the closure check.** Ideas, none of them verified: the closure is
   per component at the generation point, while the fit then moves parameters — give the signal a floating
   mass, scale or resolution nuisance, or a floating background shape, so that the fitted PDF has structure
   where the mesh is coarse; B_eff up to 1e8–1e10 (the deficit is amplified by √B_eff: is 1e-9 enough?);
   components that pass closure through cancelling errors; very narrow + very wide components together; peaks
   within 3σ of a range edge; `Hist` and other discontinuous PDFs; many channels. Compare each with an
   independent high-accuracy reference (mpmath / dense trapezoid in numpy) for the median expected limit.
   If you add a card where Combine is a meaningful reference (bins narrower than the peak), run it in the
   container too (2–3 new cards at most).
8. Cost of the fix: nodes and wall time per expected limit vs Round 1 (1D 0.02–0.3 ms → ?), especially
   Voigtian and 2D.

## Primary 2 — exotic constraint PDFs (Part B.3)

`src/exotic_pdfs.rs` (1,188 lines; read it all): `ExoticConstraint` with the five datacard types `gmM`, `trG`,
`unif`, `dFD`, `dFD2`, `linear_yield_scale`, `evaluate_with_exotics`, `fit_with_exotics`. (`SemanticRtdConfig` in
the same file belongs to T6.) For each of the five: what density and what yield response does the code
implement (write the formula), and is that what Combine does (read `python/ModelTools.py` and
`python/DatacardParser.py` in the container and cite lines)? Then:
- normalisation over the support to 1e-10 (mpmath), including the truncation of `trG` and the edges of `unif`
  and `dFD` / `dFD2`;
- analytic gradient vs Richardson finite differences, including at and near the support edges;
- behaviour at parameter edges: very small and very large widths, the truncation point, yields going negative
  through `linear_yield_scale`;
- a tiny counting card per type through real Combine and `combine-fit` (`-M MultiDimFit --algo singles` and
  `-M AsymptoticLimits`; at most ten Combine commands in total). If Combine's `text2workspace.py` rejects a
  type, record its message — that is a result.
- Are these types reachable from a normal datacard through every command (fit, limits, toys, front end), or
  only through `fit_with_exotics`? What happens to an exotic nuisance in a command that does not support it:
  refused, or silently treated as something else?

## Primary 3 — `src/morph.rs` (Part B.2)

1,460 lines; read it all. Tests in `tests/wave4_hs3_sl_morph.rs`.
- `horizontal_morph_1d` / `horizontal_morph_grid` (A. Read's `th1fmorph`): write an independent numpy
  implementation of CDF-inversion morphing and compare on Gaussians (the morph of two Gaussians is the Gaussian
  with interpolated mean and width: an exact check), on histograms with empty bins, zero-integral inputs,
  identical inputs, extrapolation beyond the two anchors, different normalisations. Is the result's
  normalisation the interpolated one? If ROOT's `th1fmorph` is available in the container (Combine ships
  `interface/th1fmorph.h`), compare one case.
- `moment_morph_1d`, all five `MomentMorphMode`s: weights sum to 1; exactness at the anchor points; linear
  interpolation of mean and width for Gaussians; negative densities in the non-positive modes; behaviour with
  2, 3 and many anchors, unsorted or duplicate anchors, and extrapolation. Compare the definitions with
  `RooMomentMorph` (cite the source you compare with).
- `Spline1D` (Akima, PCHIP, cubic, …): the derivative method vs central differences everywhere including the
  knots; continuity class; monotonicity of PCHIP on monotone data; the three `Extrapolation` modes;
  two-point and duplicate-x inputs; compare values with `scipy.interpolate` (`Akima1DInterpolator`,
  `PchipInterpolator`, `CubicSpline` with the matching boundary condition — say which boundary condition the
  code uses).
- `SplineND` RBF: condition number of the interpolation matrix as points get close or numerous, what the code
  does when it is singular or near-singular (error, regularisation, garbage?), exact reproduction at the
  nodes, each `RbfKernel`, duplicate points, dimension 1–4; compare with `scipy.interpolate.RBFInterpolator`.

## Secondary

- `EXT-12`: ARGUS relative accuracy within 1e-9 … 1e-15 of the endpoint (Round 1: 8e-8 and 0.1–1.2%).
- Mutation check of the test tier: in a private copy (ground rule 2), disable the Asimov closure check and run
  `cargo test --offline --test hardening_parametric`. Does any test fail? Which?

## Deliverables

`findings/pdf.md` with the skeleton from the ground rules; harnesses `ext2_pdf_*`; outputs `outputs/pdf_*.txt`;
Combine material under `live/pdf/`. Part A rows for `EXT-03`, `EXT-04`, `EXT-05`, `EXT-14`, `EXT-17`, `EXT-12`,
including the eight-card table (Combine | old | new).
