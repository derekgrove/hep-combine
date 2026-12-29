//! Wave 2 performance & correctness parity tests for `src/discrete.rs` (`PAR-09`, `PAR-18`)
//! and `src/simplified.rs` (`PHYS-25`).

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use hep_combine::discrete::{
    fit_discrete, profile_envelope_1d, run_bias_study, BiasStudyConfig, DiscreteCandidate,
    DiscreteModel, DiscreteSlot, EnvelopeStrategy,
};
use hep_combine::fit::{hessian_fg, Rng, ValueGradFn};
use hep_combine::load;
use hep_combine::multidim::{DELTA_NLL_1SIGMA, DELTA_NLL_95_1D};
use hep_combine::parametric::{
    fit_parametric_with, ParamComponent, ParametricChannel, ParametricFitOptions, ParametricModel,
    UnbinnedDataset,
};
use hep_combine::pdfs::{Bernstein, Exponential, Gaussian, ParamRef, Pdf, PowerLaw};
use hep_combine::quiet;
use hep_combine::roots::brentq;
use hep_combine::simplified::{
    extract_simplified_likelihood_prefit, SimplifiedLikelihood, Slv1Likelihood, Slv2Likelihood,
};
use hep_combine::stats::{norm_cdf, norm_isf, norm_ppf, norm_sf, QUANTILES};
use nalgebra::DMatrix;

/// Build a 3-slot x 3-candidate (27-combination) unbinned discrete model with:
/// - distinct background shapes across categories so some combinations are strongly dominated
///   (> 25 NLL above the envelope, exercising safe crossing-bracket pruning),
/// - competitive alternative candidates in other categories so envelope switching & active
///   subsets are exercised non-trivially,
/// - a shared Gaussian-constrained luminosity nuisance coupling all 3 categories.
fn build_3x3_discrete_model(n_bkg_per_cat: usize, seed: u64) -> DiscreteModel {
    let mut rng = Rng::new(seed);
    let (lo, hi) = (105.0_f64, 160.0_f64);

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-4.0, 10.0)).unwrap();
    let lumi_idx = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
    base.add_gaussian_constraint(lumi_idx, 0.0, 1.0).unwrap();

    let mut slots = Vec::new();
    for cat in 0..3 {
        let n_sig = (n_bkg_per_cat / 10).max(20);
        let mut ev = Vec::with_capacity(n_sig + n_bkg_per_cat);
        for _ in 0..n_sig {
            loop {
                let v = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&v) {
                    ev.push(v);
                    break;
                }
            }
        }
        match cat {
            0 => {
                // Smooth falling exponential (Exp and PowerLaw are close; Bern2 competitive).
                let lam = -0.032_f64;
                let (ea, eb) = ((lam * lo).exp(), (lam * hi).exp());
                for _ in 0..n_bkg_per_cat {
                    let u = rng.uniform();
                    ev.push((ea + u * (eb - ea)).ln() / lam);
                }
            }
            1 => {
                // Strong non-monotonic Bernstein hump: Exp and PowerLaw lose by >> 25 NLL!
                let mut cnt = 0usize;
                while cnt < n_bkg_per_cat {
                    let x = lo + rng.uniform() * (hi - lo);
                    let t = (x - lo) / (hi - lo);
                    let g = 0.15 * (1.0 - t).powi(2) + 4.5 * t * (1.0 - t) + 0.1 * t * t;
                    if rng.uniform() * 1.3 <= g {
                        ev.push(x);
                        cnt += 1;
                    }
                }
            }
            _ => {
                // Steep power law x^-5.5 (PowerLaw vs Exp vs Bern2 competitive).
                let a = -5.5_f64;
                let (pa, pb) = (lo.powf(a + 1.0), hi.powf(a + 1.0));
                for _ in 0..n_bkg_per_cat {
                    let u = rng.uniform();
                    ev.push((pa + u * (pb - pa)).powf(1.0 / (a + 1.0)));
                }
            }
        }

        let nbkg_idx = base
            .add_param(
                format!("nbkg_c{cat}"),
                n_bkg_per_cat as f64,
                (1.0, (n_bkg_per_cat * 10) as f64),
            )
            .unwrap();
        let lam_idx = base
            .add_param(format!("lam_c{cat}"), -0.03, (-0.5, 0.2))
            .unwrap();
        let c0_idx = base.add_constant_param(format!("c0_c{cat}"), 1.0).unwrap();
        let c1_idx = base
            .add_param(format!("c1_c{cat}"), 0.8, (0.001, 30.0))
            .unwrap();
        let c2_idx = base
            .add_param(format!("c2_c{cat}"), 0.3, (0.001, 30.0))
            .unwrap();
        let alpha_idx = base
            .add_param(format!("alpha_c{cat}"), -4.0, (-15.0, 5.0))
            .unwrap();

        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(1.8),
        });
        let bkg_exp = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_idx),
        });
        let bkg_bern2 = Pdf::Bernstein(Bernstein {
            obs_idx: 0,
            x_min: lo,
            x_max: hi,
            coeffs: vec![
                ParamRef::Param(c0_idx),
                ParamRef::Param(c1_idx),
                ParamRef::Param(c2_idx),
            ],
            squared_coeffs: false,
        });
        let bkg_pow = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alpha_idx),
        });

        let sig_yield = ParamRef::from_expr_str(
            &format!("{:.2} * @0 * exp(0.025 * @1)", n_sig as f64 * 0.9),
            vec![r_idx, lumi_idx],
        )
        .unwrap();
        let ds = UnbinnedDataset::from_1d(format!("mgg_c{cat}"), ev).unwrap();

        base.add_channel(ParametricChannel::Unbinned {
            name: format!("cat{cat}"),
            observables: vec![format!("mgg_c{cat}")],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: sig_yield,
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: bkg_exp.clone(),
                    yield_ref: ParamRef::Param(nbkg_idx),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();

        slots.push(DiscreteSlot::new(
            format!("pdfindex_c{cat}"),
            cat,
            1,
            vec![
                DiscreteCandidate::new("exp", bkg_exp),
                DiscreteCandidate::new("bern2", bkg_bern2),
                DiscreteCandidate::new("pow", bkg_pow),
            ],
        ));
    }

    DiscreteModel::new(base, slots).unwrap()
}

/// Independent, completely unpruned reference evaluation of the exact lower envelope at `r = x`
/// by materializing and fitting ALL active combinations directly via `fit_parametric_with`.
fn unpruned_exhaustive_envelope_nll(model: &DiscreteModel, poi: &str, x: f64) -> f64 {
    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let mut best = f64::INFINITY;
    for combo in model.enumerate_combinations() {
        let (mat, mut fixed, penalty) = model.materialize(&combo).unwrap();
        fixed.push((poi.to_string(), x));
        let fit = fit_parametric_with(&mat, &fixed, None, &opts, &quiet).unwrap();
        if fit.nll.is_finite() {
            let pen = fit.nll + penalty;
            if pen < best {
                best = pen;
            }
        }
    }
    best
}

// ============================================================================
// 1. PAR-09: Parallel Exhaustive + Fast Envelope Scan & Crossing Parity
// ============================================================================

#[test]
fn par09_3x3_envelope_scan_intervals_and_points_match_exact_unpruned() {
    let model = build_3x3_discrete_model(240, 20261209);
    assert_eq!(model.total_combinations(), 27);

    // Verify deterministic repeatability of parallel `solve_exhaustive`.
    let fit_a = fit_discrete(&model, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
    let fit_b = fit_discrete(&model, &[], EnvelopeStrategy::Exhaustive, &quiet).unwrap();
    assert_eq!(fit_a.best_combo, fit_b.best_combo);
    assert_eq!(fit_a.per_combo_nll.len(), 27);
    assert_eq!(fit_a.per_combo_nll.len(), fit_b.per_combo_nll.len());
    for (ra, rb) in fit_a.per_combo_nll.iter().zip(&fit_b.per_combo_nll) {
        assert_eq!(ra.0, rb.0, "deterministic combo ordering in per_combo_nll");
        assert!(
            (ra.1 - rb.1).abs() <= 1e-12,
            "deterministic penalized NLL for {:?}: {} vs {}",
            ra.0,
            ra.1,
            rb.1
        );
    }

    // Confirm dominated combinations exist (> 25 NLL above winner) so bracket pruning is exercised.
    let n_dominated = fit_a
        .per_combo_nll
        .iter()
        .filter(|(_, pen, _, conv)| *conv && *pen > fit_a.penalized_nll + 25.0)
        .count();
    assert!(
        n_dominated >= 10,
        "expected >= 10 combinations > 25 NLL above envelope to exercise bracket pruning, got {n_dominated}"
    );

    // 1. Run grid-bracketed 9-point envelope scan.
    let grid: Vec<f64> = (-2..=6).map(|k| 0.5 * k as f64).collect();
    let t0 = Instant::now();
    let scan = profile_envelope_1d(
        &model,
        "r",
        &grid,
        &[],
        EnvelopeStrategy::Exhaustive,
        &quiet,
    )
    .unwrap();
    let scan_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "PAR-09 3x3 (27 combos) 9-point envelope_scan took {scan_secs:.3}s (68%={:?}, 95%={:?})",
        scan.interval_68, scan.interval_95
    );

    let min_pen = scan.best_fit.penalized_nll;
    let (lo68, hi68) = scan.interval_68.expect("68% interval must exist");
    let (lo95, hi95) = scan.interval_95.expect("95% interval must exist");
    assert!(lo95 < lo68 && lo68 < scan.best_fit.best_fit.point[0]);
    assert!(scan.best_fit.best_fit.point[0] < hi68 && hi68 < hi95);

    // Verify scan points match independent unpruned all-27 evaluation to < 1e-6.
    for pt in &scan.points {
        let ref_pen = unpruned_exhaustive_envelope_nll(&model, "r", pt.poi_val);
        let ref_2dnll = (2.0 * (ref_pen - min_pen)).max(0.0);
        assert!(
            (pt.delta_2nll - ref_2dnll).abs() < 1e-6,
            "scan point r={}: delta_2nll={} vs unpruned ref={ref_2dnll}",
            pt.poi_val,
            pt.delta_2nll
        );
    }

    // Verify all 4 crossing endpoints against independent unpruned all-27 evaluation AND exact
    // unpruned brentq root (< 1e-6 agreement on both 2*dNLL residual and root coordinate!).
    let target_68 = 2.0 * DELTA_NLL_1SIGMA;
    let target_95 = 2.0 * DELTA_NLL_95_1D;
    for (label, x_opt, target) in [
        ("68% lo", lo68, target_68),
        ("68% hi", hi68, target_68),
        ("95% lo", lo95, target_95),
        ("95% hi", hi95, target_95),
    ] {
        let ref_pen = unpruned_exhaustive_envelope_nll(&model, "r", x_opt);
        let ref_2dnll = (2.0 * (ref_pen - min_pen)).max(0.0);
        assert!(
            (ref_2dnll - target).abs() < 1e-5,
            "{label} at x={x_opt:.8}: unpruned 2*dNLL={ref_2dnll:.8} != target={target:.8}"
        );
        // Tight local unpruned brentq around x_opt confirms exact root coordinate to < 1e-6.
        let mut f_ref = |x: f64| {
            (2.0 * (unpruned_exhaustive_envelope_nll(&model, "r", x) - min_pen)).max(0.0) - target
        };
        let x_ref = brentq(&mut f_ref, x_opt - 0.02, x_opt + 0.02, 1e-8, 1e-8, 40)
            .unwrap_or_else(|e| panic!("{label}: unpruned brentq failed near {x_opt}: {e}"));
        assert!(
            (x_opt - x_ref).abs() < 1e-6,
            "{label}: optimized crossing {x_opt:.9} vs unpruned exact {x_ref:.9} (diff={:.3e})",
            (x_opt - x_ref).abs()
        );
    }

    // 2. Also verify a coarse 3-point grid (where outward probing + best_x endpoint reuse fire!)
    //    produces the EXACT same 68% and 95% intervals to < 1e-6!
    let coarse_grid = [0.5, 1.0, 1.5];
    let scan_coarse = profile_envelope_1d(
        &model,
        "r",
        &coarse_grid,
        &[],
        EnvelopeStrategy::Exhaustive,
        &quiet,
    )
    .unwrap();
    let (clo68, chi68) = scan_coarse.interval_68.expect("coarse 68% interval");
    let (clo95, chi95) = scan_coarse.interval_95.expect("coarse 95% interval");
    for (label, a, b) in [
        ("coarse vs fine 68% lo", clo68, lo68),
        ("coarse vs fine 68% hi", chi68, hi68),
        ("coarse vs fine 95% lo", clo95, lo95),
        ("coarse vs fine 95% hi", chi95, hi95),
    ] {
        assert!(
            (a - b).abs() < 1e-6,
            "{label}: {a:.9} vs {b:.9} (diff={:.3e})",
            (a - b).abs()
        );
    }

    // 3. Also verify BranchAndBound strategy envelope scan intervals agree to < 1e-6.
    let scan_bnb = profile_envelope_1d(
        &model,
        "r",
        &grid,
        &[],
        EnvelopeStrategy::BranchAndBound,
        &quiet,
    )
    .unwrap();
    let (blo68, bhi68) = scan_bnb.interval_68.expect("BnB 68% interval");
    let (blo95, bhi95) = scan_bnb.interval_95.expect("BnB 95% interval");
    for (label, a, b) in [
        ("BnB vs Exh 68% lo", blo68, lo68),
        ("BnB vs Exh 68% hi", bhi68, hi68),
        ("BnB vs Exh 95% lo", blo95, lo95),
        ("BnB vs Exh 95% hi", bhi95, hi95),
    ] {
        assert!(
            (a - b).abs() < 1e-6,
            "{label}: {a:.9} vs {b:.9} (diff={:.3e})",
            (a - b).abs()
        );
    }
}

// ============================================================================
// 2. PAR-18 (Discrete): Bias Study `--fit-fixed` Reuses Envelope Evaluations
// ============================================================================

#[test]
fn par18_bias_study_fit_fixed_reuses_envelope_evals_with_identical_output() {
    // 2 slots x 2 candidates = 4 combos (fast enough for thorough multi-strategy comparison).
    let mut rng = Rng::new(20261210);
    let (lo, hi) = (105.0_f64, 160.0_f64);
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-4.0, 10.0)).unwrap();
    let mut slots = Vec::new();
    for cat in 0..2 {
        let mut ev = Vec::with_capacity(220);
        for _ in 0..20 {
            loop {
                let v = rng.normal(125.0, 1.8);
                if (lo..=hi).contains(&v) {
                    ev.push(v);
                    break;
                }
            }
        }
        let lam = -0.032_f64;
        let (ea, eb) = ((lam * lo).exp(), (lam * hi).exp());
        for _ in 0..200 {
            let u = rng.uniform();
            ev.push((ea + u * (eb - ea)).ln() / lam);
        }
        let nbkg = base
            .add_param(format!("nbkg_{cat}"), 200.0, (1.0, 2000.0))
            .unwrap();
        let lam_i = base
            .add_param(format!("lam_{cat}"), -0.03, (-0.5, -1e-4))
            .unwrap();
        let alp_i = base
            .add_param(format!("alp_{cat}"), -4.0, (-15.0, -0.1))
            .unwrap();
        let sig = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(1.8),
        });
        let exp_pdf = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam_i),
        });
        let pow_pdf = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alp_i),
        });
        let ds = UnbinnedDataset::from_1d(format!("m_{cat}"), ev).unwrap();
        base.add_channel(ParametricChannel::Unbinned {
            name: format!("c{cat}"),
            observables: vec![format!("m_{cat}")],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig,
                    yield_ref: ParamRef::from_expr_str("20.0 * @0", vec![r_idx]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: exp_pdf.clone(),
                    yield_ref: ParamRef::Param(nbkg),
                    is_signal: false,
                },
            ],
            data: ds,
            masked: false,
            extended: true,
        })
        .unwrap();
        slots.push(DiscreteSlot::new(
            format!("idx_{cat}"),
            cat,
            1,
            vec![
                DiscreteCandidate::new("exp", exp_pdf),
                DiscreteCandidate::new("pow", pow_pdf),
            ],
        ));
    }
    let model = DiscreteModel::new(base, slots).unwrap();

    let make_cfg = |strategy: EnvelopeStrategy, fit_fixed_combos: bool| {
        BiasStudyConfig::default()
            .with_truth_combos(vec![vec![0, 0]])
            .with_fit_fixed_combos(fit_fixed_combos)
            .with_injected_signals(vec![1.0])
            .with_n_toys(6)
            .with_seed(777)
            .with_strategy(strategy)
            .with_pull_threshold(0.14)
    };

    let res_exh = run_bias_study(
        &model,
        &make_cfg(EnvelopeStrategy::Exhaustive, true),
        &quiet,
    )
    .unwrap();
    let res_bnb = run_bias_study(
        &model,
        &make_cfg(EnvelopeStrategy::BranchAndBound, true),
        &quiet,
    )
    .unwrap();
    let res_cd = run_bias_study(
        &model,
        &make_cfg(EnvelopeStrategy::CoordDescent, true),
        &quiet,
    )
    .unwrap();
    let res_bnb_nofixed = run_bias_study(
        &model,
        &make_cfg(EnvelopeStrategy::BranchAndBound, false),
        &quiet,
    )
    .unwrap();

    // 1 envelope cell + 4 fixed cells = 5 cells.
    assert_eq!(res_exh.cells.len(), 5);
    assert_eq!(res_bnb.cells.len(), 5);
    assert_eq!(res_cd.cells.len(), 5);
    assert_eq!(res_bnb_nofixed.cells.len(), 1);

    // Every fixed-combo cell under BnB and CoordDescent (which reuse cached envelope ComboEvals)
    // must match Exhaustive fixed-combo cells identically (< 1e-5 on every per-toy pull & summary)!
    let exh_by_label: HashMap<&str, _> = res_exh
        .cells
        .iter()
        .map(|c| (c.fit_label.as_str(), c))
        .collect();
    for (strat_name, res) in [("BranchAndBound", &res_bnb), ("CoordDescent", &res_cd)] {
        for cell in res.cells.iter().filter(|c| c.fit_label != "envelope") {
            let ref_cell = exh_by_label[cell.fit_label.as_str()];
            assert_eq!(
                cell.n_converged, ref_cell.n_converged,
                "{strat_name} fixed '{}': n_converged mismatch",
                cell.fit_label
            );
            assert!(
                (cell.median_pull - ref_cell.median_pull).abs() < 1e-5,
                "{strat_name} fixed '{}': median_pull {} vs {}",
                cell.fit_label,
                cell.median_pull,
                ref_cell.median_pull
            );
            assert!(
                (cell.mean_bias_mu - ref_cell.mean_bias_mu).abs() < 1e-5,
                "{strat_name} fixed '{}': mean_bias_mu {} vs {}",
                cell.fit_label,
                cell.mean_bias_mu,
                ref_cell.mean_bias_mu
            );
            assert!(
                (cell.coverage_68 - ref_cell.coverage_68).abs() < 1e-12,
                "{strat_name} fixed '{}': coverage_68 {} vs {}",
                cell.fit_label,
                cell.coverage_68,
                ref_cell.coverage_68
            );
            for (t, (&p_got, &p_ref)) in cell.pulls.iter().zip(&ref_cell.pulls).enumerate() {
                assert!(
                    (p_got - p_ref).abs() < 1e-5,
                    "{strat_name} fixed '{}' toy {t}: pull {p_got} vs {p_ref}",
                    cell.fit_label
                );
            }
        }
    }

    // Envelope cell under BnB with fit_fixed_combos=true must match fit_fixed_combos=false!
    let env_with = &res_bnb.cells[0];
    let env_without = &res_bnb_nofixed.cells[0];
    assert_eq!(env_with.n_converged, env_without.n_converged);
    assert!((env_with.median_pull - env_without.median_pull).abs() < 1e-6);
    for (&a, &b) in env_with.pulls.iter().zip(&env_without.pulls) {
        assert!((a - b).abs() < 1e-6, "envelope pull mismatch: {a} vs {b}");
    }
}

// ============================================================================
// 3. PHYS-25: Analytic Hessian Parity & Performance on SLv1 and SLv2
// ============================================================================

fn assert_hessian_matches_fd(
    label: &str,
    h_analytic: &DMatrix<f64>,
    fg: &ValueGradFn<'_>,
    x: &[f64],
    rel_tol: f64,
) {
    let h_fd = hessian_fg(fg, x, 1e-5, None);
    assert_eq!(h_analytic.shape(), h_fd.shape(), "{label}: shape mismatch");
    let n = x.len();
    let mut max_rel = 0.0_f64;
    for r in 0..n {
        for c in 0..n {
            let a = h_analytic[(r, c)];
            let f = h_fd[(r, c)];
            assert!(
                a.is_finite() && f.is_finite(),
                "{label}[{r},{c}]: non-finite ({a}, {f})"
            );
            // Check exact symmetry of analytic Hessian
            assert!(
                (a - h_analytic[(c, r)]).abs() <= 1e-13 * a.abs().max(1.0),
                "{label}[{r},{c}]: asymmetric analytic Hessian ({a} vs {})",
                h_analytic[(c, r)]
            );
            let denom = f.abs().max(1.0);
            let rel = (a - f).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
            }
            assert!(
                rel < rel_tol,
                "{label}[{r},{c}]: analytic={a:.12e} vs fd={f:.12e} (rel={rel:.3e} >= {rel_tol:.1e})"
            );
        }
    }
    eprintln!("  {label}: max_rel_err = {max_rel:.3e}");
}

#[test]
fn phys25_analytic_hessian_matches_central_fd_for_slv1_and_slv2() {
    // --- Case 1: Full-rank 5-bin correlated covariance, mixed skewness (+ and -), including empty bin ---
    let mut cov_full = DMatrix::zeros(5, 5);
    let sigmas = [2.5, 4.0, 1.8, 3.2, 1.2];
    for i in 0..5 {
        for j in 0..5 {
            let rho = if i == j {
                1.0
            } else {
                0.35 * 0.65_f64.powi((i as i32 - j as i32).abs() - 1)
                    * if (i + j) % 3 == 0 { -0.5 } else { 1.0 }
            };
            cov_full[(i, j)] = rho * sigmas[i] * sigmas[j];
        }
    }
    let sl_full = SimplifiedLikelihood {
        bin_names: (0..5).map(|i| format!("b{i}")).collect(),
        observed: vec![24.0, 48.0, 0.0, 31.0, 9.0],
        background: vec![20.0, 42.0, 3.5, 29.0, 8.0],
        covariance: cov_full,
        third_moments: Some(vec![6.0, -18.0, 1.5, 11.0, -0.7]),
        signal_nominal: vec![5.0, 9.0, 1.5, 4.0, 2.0],
    };

    let sl1_full = Slv1Likelihood::new(&sl_full).unwrap().with_data(
        sl_full.observed.clone(),
        Some(vec![0.1, -0.2, 0.05, -0.1, 0.15]),
    );
    let sl2_full = Slv2Likelihood::new(&sl_full).unwrap().with_data(
        sl_full.observed.clone(),
        Some(vec![0.1, -0.2, 0.05, -0.1, 0.15]),
    );

    for (tag, pt) in [
        ("near_nom", vec![0.2, -0.3, 0.1, 0.4, -0.2, 1.1]),
        ("pulled_hi_r", vec![-0.8, 0.7, 0.3, -0.5, 0.4, 2.7]),
        ("pulled_lo_r", vec![0.5, -0.6, -0.2, 0.6, -0.3, 0.25]),
    ] {
        assert_hessian_matches_fd(
            &format!("SLv1 full-rank {tag}"),
            &sl1_full.hessian(&pt),
            &|p| sl1_full.nll_and_grad(p),
            &pt,
            1e-7,
        );
        assert_hessian_matches_fd(
            &format!("SLv2 full-rank skewed {tag}"),
            &sl2_full.hessian(&pt),
            &|p| sl2_full.nll_and_grad(p),
            &pt,
            1e-7,
        );
    }

    // --- Case 2: Rank-deficient PSD covariance (Whitened prior) + zero-variance inactive bin ---
    // 5 bins where bin 4 has 0 variance and bins 0..4 span rank 2: C = L * L^T
    let l_mat =
        DMatrix::from_row_slice(5, 2, &[2.0, 0.5, 1.5, -1.2, 0.8, 1.4, -0.6, 1.8, 0.0, 0.0]);
    let cov_rank2 = &l_mat * l_mat.transpose();
    // Third moments small enough to be representable on active bins 0..4, 0.0 on inactive bin 4.
    let m3_rank2: Vec<f64> = (0..5)
        .map(|i| {
            let v = cov_rank2[(i, i)];
            if v <= 0.0 {
                0.0
            } else {
                let s = if i % 2 == 0 { 0.2 } else { -0.18 };
                s * 2.0 * std::f64::consts::SQRT_2 * v * v.sqrt()
            }
        })
        .collect();
    let sl_rank2 = SimplifiedLikelihood {
        bin_names: (0..5).map(|i| format!("w{i}")).collect(),
        observed: vec![30.0, 22.0, 18.0, 15.0, 12.0],
        background: vec![26.0, 20.0, 16.0, 14.0, 10.0],
        covariance: cov_rank2,
        third_moments: Some(m3_rank2),
        signal_nominal: vec![4.0, 3.0, 2.5, 2.0, 3.5],
    };

    let sl1_whitened = Slv1Likelihood::new(&sl_rank2).unwrap();
    assert_eq!(
        sl1_whitened.n_nuisances(),
        2,
        "rank-2 covariance must use whitened prior"
    );
    let (sl2_whitened, _) = Slv2Likelihood::new_clamped(&sl_rank2).unwrap();
    let k2 = sl2_whitened.n_nuisances();

    let pt_w1 = vec![0.35, -0.45, 1.3];
    assert_hessian_matches_fd(
        "SLv1 whitened rank-2",
        &sl1_whitened.hessian(&pt_w1),
        &|p| sl1_whitened.nll_and_grad(p),
        &pt_w1,
        1e-7,
    );

    let mut pt_w2 = vec![0.0; k2 + 1];
    for (j, v) in pt_w2.iter_mut().take(k2).enumerate() {
        *v = if j % 2 == 0 { 0.25 } else { -0.3 };
    }
    pt_w2[k2] = 1.25;
    assert_hessian_matches_fd(
        "SLv2 whitened + inactive bin",
        &sl2_whitened.hessian(&pt_w2),
        &|p| sl2_whitened.nll_and_grad(p),
        &pt_w2,
        1e-7,
    );

    // --- Case 3: SLv2 fit convergence & covariance parity even with strong skewness ---
    let fit_sl2 = sl2_full.fit(None).unwrap();
    assert!(
        fit_sl2.converged,
        "SLv2 full-rank fit failed: {}",
        fit_sl2.message
    );
    let h_fd_opt = hessian_fg(&|p| sl2_full.nll_and_grad(p), &fit_sl2.point, 1e-5, None);
    let cov_fd_opt = h_fd_opt
        .try_inverse()
        .expect("FD Hessian invertible at SLv2 optimum");
    for i in 0..fit_sl2.covariance.nrows() {
        for j in 0..fit_sl2.covariance.ncols() {
            let a = fit_sl2.covariance[(i, j)];
            let f = cov_fd_opt[(i, j)];
            assert!(
                (a - f).abs() < 1e-6 * f.abs().max(1.0),
                "SLv2 covariance[{i},{j}]: analytic={a} vs fd={f}"
            );
        }
    }

    // --- Case 4: Symmetric full-rank SLv2 (`C_i == 0`, u-bijection path) with an inactive bin ---
    let mut cov_sym = DMatrix::zeros(4, 4);
    cov_sym[(0, 0)] = 9.0;
    cov_sym[(1, 1)] = 16.0;
    cov_sym[(2, 2)] = 4.0;
    cov_sym[(0, 1)] = 4.5;
    cov_sym[(1, 0)] = 4.5;
    cov_sym[(1, 2)] = -2.0;
    cov_sym[(2, 1)] = -2.0;
    // Bin 3 has zero variance (inactive in SLv2 active_bins, contributes directly to r curvature!)
    let sl_sym_inactive = SimplifiedLikelihood {
        bin_names: vec!["s0".into(), "s1".into(), "s2".into(), "s_fixed".into()],
        observed: vec![28.0, 44.0, 11.0, 19.0],
        background: vec![22.0, 40.0, 10.0, 12.0],
        covariance: cov_sym,
        third_moments: None,
        signal_nominal: vec![5.0, 6.0, 2.0, 8.0],
    };
    let sl2_sym = Slv2Likelihood::new(&sl_sym_inactive).unwrap();
    let fit_sym = sl2_sym.fit(None).unwrap();
    assert!(
        fit_sym.converged,
        "symmetric SLv2 w/ inactive bin failed: {}",
        fit_sym.message
    );
    let h_fd_sym = hessian_fg(&|p| sl2_sym.nll_and_grad(p), &fit_sym.point, 1e-5, None);
    let cov_fd_sym = h_fd_sym
        .try_inverse()
        .expect("symmetric SLv2 FD Hessian invertible");
    for i in 0..fit_sym.covariance.nrows() {
        for j in 0..fit_sym.covariance.ncols() {
            let a = fit_sym.covariance[(i, j)];
            let f = cov_fd_sym[(i, j)];
            assert!(
                (a - f).abs() < 1e-6 * f.abs().max(1.0),
                "symmetric SLv2 covariance[{i},{j}]: analytic={a} vs fd={f}"
            );
        }
    }
    // Also check exact parity between SLv1 and symmetric SLv2 (`C_i == 0`) on fit + limits!
    let sl1_sym = Slv1Likelihood::new(&sl_sym_inactive).unwrap();
    let fit_sl1_sym = sl1_sym.fit(None).unwrap();
    let lim_sl1_sym = sl1_sym.limits(0.95, false, true).unwrap();
    let lim_sl2_sym = sl2_sym.limits(0.95, false, true).unwrap();
    assert!((fit_sym.nll - fit_sl1_sym.nll).abs() < 1e-9);
    assert!(
        (lim_sl2_sym.observed.unwrap() - lim_sl1_sym.observed.unwrap()).abs() < 1e-6,
        "symmetric SLv2 vs SLv1 observed limit: {} vs {}",
        lim_sl2_sym.observed.unwrap(),
        lim_sl1_sym.observed.unwrap()
    );
}

#[test]
fn phys25_quick_demo_slv1_and_slv2_parity_and_speed() {
    let card_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/quick_demo/card.txt");
    let (_, model) = load(card_path.to_str().unwrap(), "125", &quiet).unwrap();
    let sl = extract_simplified_likelihood_prefit(&model, 500, 42).unwrap();

    let sl1 = Slv1Likelihood::new(&sl).unwrap();
    let (sl2, _warnings) = Slv2Likelihood::new_clamped(&sl).unwrap();

    // Time SLv1 fit + limits + significance.
    let t1 = Instant::now();
    let f1 = sl1.fit(None).unwrap();
    let l1 = sl1.limits(0.95, false, true).unwrap();
    let s1 = sl1.significance(false, 1.0).unwrap();
    let s1_exp = sl1.significance(true, 1.0).unwrap();
    let dt1 = t1.elapsed().as_secs_f64();

    // Time SLv2 fit + limits + significance.
    let t2 = Instant::now();
    let f2 = sl2.fit(None).unwrap();
    let l2 = sl2.limits(0.95, false, true).unwrap();
    let s2 = sl2.significance(false, 1.0).unwrap();
    let s2_exp = sl2.significance(true, 1.0).unwrap();
    let dt2 = t2.elapsed().as_secs_f64();

    eprintln!(
        "PHYS-25 quick_demo (40 bins): SLv1 fit+limits+sig = {:.4}s (r={:.6}+/-{:.6}, obs_lim={:.6}), SLv2 = {:.4}s (r={:.6}+/-{:.6}, obs_lim={:.6})",
        dt1,
        f1.point[sl1.n_nuisances()],
        f1.errors[sl1.n_nuisances()],
        l1.observed.unwrap(),
        dt2,
        f2.point[sl2.n_nuisances()],
        f2.errors[sl2.n_nuisances()],
        l2.observed.unwrap(),
    );

    assert!(f1.converged && f2.converged);
    assert!(s1.significance.is_finite() && s1.significance > 0.0);
    assert!(s1_exp.significance.is_finite() && s1_exp.significance > 0.0);
    assert!(s2.significance.is_finite() && s2.significance > 0.0);
    assert!(s2_exp.significance.is_finite() && s2_exp.significance > 0.0);

    // Verify exact analytic Hessian at optimum vs central FD on quick_demo (40 bins, 41 params)!
    assert_hessian_matches_fd(
        "quick_demo SLv1 optimum",
        &sl1.hessian(&f1.point),
        &|p| sl1.nll_and_grad(p),
        &f1.point,
        1e-7,
    );
    assert_hessian_matches_fd(
        "quick_demo SLv2 optimum",
        &sl2.hessian(&f2.point),
        &|p| sl2.nll_and_grad(p),
        &f2.point,
        1e-7,
    );

    // Verify exact profile-likelihood equations at all 5 expected limits and observed CLs limit (< 1e-6)!
    let alpha = 0.05_f64;
    // SLv1 Asimov check
    {
        let b_fit = sl1.fit(Some(0.0)).unwrap();
        let exp_b: Vec<f64> = sl1
            .expected(&b_fit.point)
            .into_iter()
            .map(|v| v.max(0.0))
            .collect();
        let asimov = sl1.with_data(exp_b, Some(b_fit.point[..sl1.n_nuisances()].to_vec()));
        let a_min = asimov.fit(None).unwrap().nll;
        for (i, &(_, p)) in QUANTILES.iter().enumerate() {
            let s_q = norm_ppf(p) + norm_isf(alpha * p);
            let target = s_q * s_q;
            let q_a = (2.0 * (asimov.fit(Some(l1.expected[i])).unwrap().nll - a_min)).max(0.0);
            assert!(
                (q_a - target).abs() < 1e-6,
                "SLv1 expected[{i}]={} q_A={q_a} != target={target}",
                l1.expected[i]
            );
        }
        let obs_lim = l1.observed.unwrap();
        let qmu = (2.0 * (sl1.fit(Some(obs_lim)).unwrap().nll - f1.nll)).max(0.0);
        let qa = (2.0 * (asimov.fit(Some(obs_lim)).unwrap().nll - a_min)).max(0.0);
        let (pmu, one_minus_pb) = if qmu > qa && qa > 0.0 {
            let mos = qa.sqrt();
            (
                norm_sf((qmu + qa) / (2.0 * mos)),
                norm_sf((qmu - qa) / (2.0 * mos)),
            )
        } else {
            (norm_sf(qmu.sqrt()), norm_cdf(qa.sqrt() - qmu.sqrt()))
        };
        let cls = pmu / one_minus_pb;
        assert!((cls - alpha).abs() < 1e-6, "SLv1 obs CLs={cls} != {alpha}");
        // Verify exact significance q0 == 2*(NLL(0) - NLL(r_hat))
        let q0_check = (2.0 * (b_fit.nll - f1.nll)).max(0.0);
        assert!((s1.q0 - q0_check).abs() < 1e-9);
    }

    // SLv2 Asimov check
    {
        let b_fit = sl2.fit(Some(0.0)).unwrap();
        let exp_b: Vec<f64> = sl2
            .expected(&b_fit.point)
            .into_iter()
            .map(|v| v.max(0.0))
            .collect();
        let asimov = sl2.with_data(exp_b, Some(b_fit.point[..sl2.n_nuisances()].to_vec()));
        let a_min = asimov.fit(None).unwrap().nll;
        for (i, &(_, p)) in QUANTILES.iter().enumerate() {
            let s_q = norm_ppf(p) + norm_isf(alpha * p);
            let target = s_q * s_q;
            let q_a = (2.0 * (asimov.fit(Some(l2.expected[i])).unwrap().nll - a_min)).max(0.0);
            assert!(
                (q_a - target).abs() < 1e-6,
                "SLv2 expected[{i}]={} q_A={q_a} != target={target}",
                l2.expected[i]
            );
        }
        let obs_lim = l2.observed.unwrap();
        let qmu = (2.0 * (sl2.fit(Some(obs_lim)).unwrap().nll - f2.nll)).max(0.0);
        let qa = (2.0 * (asimov.fit(Some(obs_lim)).unwrap().nll - a_min)).max(0.0);
        let (pmu, one_minus_pb) = if qmu > qa && qa > 0.0 {
            let mos = qa.sqrt();
            (
                norm_sf((qmu + qa) / (2.0 * mos)),
                norm_sf((qmu - qa) / (2.0 * mos)),
            )
        } else {
            (norm_sf(qmu.sqrt()), norm_cdf(qa.sqrt() - qmu.sqrt()))
        };
        let cls = pmu / one_minus_pb;
        assert!((cls - alpha).abs() < 1e-6, "SLv2 obs CLs={cls} != {alpha}");
        let q0_check = (2.0 * (b_fit.nll - f2.nll)).max(0.0);
        assert!((s2.q0 - q0_check).abs() < 1e-9);
    }

    // Performance budget (in test profile opt-level=2, should be ~0.01-0.03s; allow generous 0.5s
    // ceiling for loaded CI hosts while flagging any regression back to FD Hessian!).
    assert!(
        dt1 < 0.5,
        "SLv1 quick_demo fit+limits+sig took {dt1:.3}s (expected << 0.5s)"
    );
    assert!(
        dt2 < 0.5,
        "SLv2 quick_demo fit+limits+sig took {dt2:.3}s (expected << 0.5s)"
    );
}
