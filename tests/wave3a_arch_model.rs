//! Wave 3A tests covering `ARCH-01`, `ARCH-02`, `INF-08`, `INF-11`, and `INF-15`:
//! - `ARCH-01`: `Arc<ModelStructure>` sharing, CoW detach, `DataOverlay`/`ConfigOverlay`,
//!   zero-clone `nll_with_data`/`nll_and_grad_with_data`, reusable `NllScratch`, and clone speedup.
//! - `ARCH-02` + `INF-08` + `INF-15`: single shared generic-scalar yield & BB-lite kernel parity
//!   across `model.rs`, `krylov.rs`, `global_impacts.rs`, and `diagnostics.rs` on a kitchen-sink
//!   model exercising EVERY systematic type for BOTH `GaussianBbLite` and `GammaBbLite`.
//! - `INF-11`: `fit_krylov` explicit `cg_met_tol` EDM validity, tight `pg_tol`, zero-step exit,
//!   truthful log message, and parity with dense `fit()`.

use std::time::Instant;

use nalgebra::DMatrix;

use hep_combine::datacard;
use hep_combine::diagnostics::{effective_jacobian, full_covariance, jacobian, yields};
use hep_combine::fit::fit;
use hep_combine::formula;
use hep_combine::global_impacts::{
    global_observable_impacts, propagate_masked_observables, DerivedObservableSpec, ObservableArg,
};
use hep_combine::krylov::{
    directional_decomposition, fit_krylov, hessian_diag, hvp, KrylovOptions,
};
use hep_combine::model::{
    CellStat, ConfigOverlay, Constraint, DataOverlay, Formula, LnNColumn, McStatModel, Model,
    ModelOverlay, ModelStructure, Morph, Template, TemplateMode, YieldScale,
};
use hep_combine::quiet;

/// Build a comprehensive kitchen-sink [`Model`] exercising EVERY systematic and yield feature:
/// - symmetric `lnN` (`lumi`)
/// - asymmetric `lnN` (`asym_syst`)
/// - 4 templates covering `Density`, `Events`, `Unnormalized`, and `shapeN` (`log = true`)
/// - free & Gaussian-constrained `rateParam` (`rp_free`, `rp_constr`)
/// - formula `rateParam` (`fm_scale`)
/// - nonlinear `YieldScale::Expr` (`r * r + 0.35 * r * kappa`)
/// - `gmN` Poisson constraint (`gmn_bkg`)
/// - per-process `cell_stats` (both Poisson and Gaussian)
/// - `FormulaConstraint` (`constr`)
/// - `channel_mask` (blind SR channel)
/// - merged `autoMCStats` BB-lite bins (interior, nonzero `bb_gobs`, frozen BB bin, zero-count bin)
fn build_kitchen_sink_model(mc_stat_model: McStatModel) -> Model {
    let card_txt = "\
imax 5
jmax 2
kmax *
------------
bin          ch_dens  ch_ev   ch_unnorm  ch_log  ch_sr_mask
observation  48.0     62.0    35.0       41.0    999.0
------------
bin          ch_dens ch_dens ch_dens  ch_ev ch_ev ch_ev  ch_unnorm ch_unnorm  ch_log ch_log  ch_sr_mask ch_sr_mask
process      sig     bkg1    bkg2     sig   bkg1  bkg2   sig       bkg1       sig    bkg1    sig        bkg1
process      0       1       2        0     1     2      0         1          0      1       0          1
rate         12.0    25.0    10.0     15.0  30.0  12.0   11.0      22.0       14.0   26.0    9.0        18.0
------------
lumi         lnN     1.04    1.04    -        1.04  1.04  -      1.04      1.04       1.04   1.04    1.04       1.04
asym_syst    lnN     0.92/1.12 1.05/0.94 -    0.90/1.15 1.06/0.93 - 0.93/1.11 1.04/0.95 0.91/1.13 1.05/0.94 0.92/1.10 1.04/0.96
shape_lin    lnN     1.01    -       -        1.01  -     -      -         -          -      -       -          -
shape_log    lnN     -       -       -        -     -     -      -         -          1.01   -       -          -
gmn_bkg      gmN 16  -       -       0.625    -     -     0.75   -         -          -      -       -          -
rp_free      rateParam ch_dens bkg1 1.05 [0.2,3.0]
rp_constr    rateParam ch_ev   bkg1 0.95 [0.2,3.0]
rp_constr    param     1.0     0.15
";
    let card = datacard::parse("kitchen_sink.txt", card_txt).expect("parse kitchen_sink card");
    let mut model = Model::new(&card, None).expect("build kitchen_sink model");

    // Add an extra parameter `kappa` and attach a nonlinear YieldScale::Expr on ch_unnorm/sig & ch_sr_mask/sig
    let r_idx = model.index("r").unwrap();
    let kappa_idx = model
        .add_parameter("kappa", 0.8, (-2.0, 3.0))
        .expect("add kappa");
    model.constraints.push(Constraint {
        index: kappa_idx,
        mean: 0.8,
        sigma_down: 0.4,
        sigma_up: 0.5, // asymmetric bifurcated Gaussian!
    });
    model.gobs[kappa_idx] = 0.8;

    let expr_ye = formula::parse("@0 * @0 + 0.35 * @0 * @1").expect("parse yield expr");
    let ye_idx = model
        .add_yield_expr("sig_nl", expr_ye, vec![r_idx, kappa_idx])
        .expect("add yield expr");

    // Add a formula rateParam scaling ch_ev/bkg1 and ch_unnorm/bkg1
    let rp_free_idx = model.index("rp_free").unwrap();
    let rp_constr_idx = model.index("rp_constr").unwrap();
    let fm_expr = formula::parse("0.85 + 0.15 * @0 * @1").expect("parse formula rateParam");

    // Add a FormulaConstraint tying rp_free and kappa together
    let fc_expr = formula::parse("@0 - 1.0 + 0.5 * (@1 - 0.8)").expect("parse constr");
    model
        .add_formula_constraint("fc_tie", fc_expr, vec![rp_free_idx, kappa_idx], 0.35)
        .expect("add formula constraint");

    // Add per-process cell_stats (one Poisson on ch_dens/bkg2 cell 2, one Gaussian on ch_ev/bkg2 cell 5)
    let cs_pois_idx = model
        .add_parameter("prop_cell_pois", 12.0, (0.01, 100.0))
        .expect("add poisson cell_stat param");
    model.gobs[cs_pois_idx] = 12.0;
    model.poisson.push(cs_pois_idx);

    let cs_gauss_idx = model
        .add_parameter("prop_cell_gauss", 0.0, (-6.0, 6.0))
        .expect("add gaussian cell_stat param");
    model.constraints.push(Constraint {
        index: cs_gauss_idx,
        mean: 0.0,
        sigma_down: 1.0,
        sigma_up: 1.0,
    });
    model.gobs[cs_gauss_idx] = 0.0;

    let shape_lin_idx = model.index("shape_lin").unwrap();
    let shape_log_idx = model.index("shape_log").unwrap();

    // Wire structural features (templates, formula rateParam, cell_yield_scale, rel_err, cell_stats)
    {
        let st = model.structure_mut();
        // Nonlinear YieldScale::Expr on cell 6 (ch_unnorm/sig) and cell 10 (ch_sr_mask/sig)
        st.cell_yield_scale[6] = YieldScale::Expr(ye_idx);
        st.cell_yield_scale[10] = YieldScale::Expr(ye_idx);

        // Formula rateParam scaling cells 4 (ch_ev/bkg1) and 7 (ch_unnorm/bkg1)
        st.formulas.push(Formula {
            name: "fm_scale".into(),
            expr: fm_expr,
            args: vec![rp_free_idx, rp_constr_idx],
            cells: vec![4, 7],
        });

        // Relative MC errors for all cells
        st.rel_err = vec![
            0.08, 0.06, 0.05, // ch_dens
            0.07, 0.09, 0.04, // ch_ev
            0.10, 0.08, // ch_unnorm
            0.09, 0.07, // ch_log
            0.11, 0.08, // ch_sr_mask
        ];

        // 4 templates covering Density, Events, Unnormalized, and shapeN (log = true)
        // Template 1 (Density) on cells [0, 3] (sig across ch_dens, ch_ev)
        st.templates.push(Template {
            cells: vec![0, 3],
            h0: vec![12.0, 15.0],
            morphs: vec![Morph {
                name: "shape_lin".into(),
                param: shape_lin_idx,
                scale: 1.0,
                region: 1.0,
                diff: vec![1.8, -1.5],
                sum: vec![0.4, 0.3],
            }],
            mode: TemplateMode::Density,
            log: false,
            integral: 27.0,
            err: vec![0.08, 0.07],
        });
        // Template 2 (Events) on cells [1, 4] (bkg1 across ch_dens, ch_ev)
        st.templates.push(Template {
            cells: vec![1, 4],
            h0: vec![25.0, 30.0],
            morphs: vec![Morph {
                name: "shape_lin".into(),
                param: shape_lin_idx,
                scale: 1.0,
                region: 1.0,
                diff: vec![-2.0, 2.5],
                sum: vec![0.5, -0.2],
            }],
            mode: TemplateMode::Events,
            log: false,
            integral: 55.0,
            err: vec![0.06, 0.09],
        });
        // Template 3 (Unnormalized) on cells [6, 7] (ch_unnorm)
        st.templates.push(Template {
            cells: vec![6, 7],
            h0: vec![11.0, 22.0],
            morphs: vec![Morph {
                name: "shape_lin".into(),
                param: shape_lin_idx,
                scale: 1.0,
                region: 1.0,
                diff: vec![1.2, -1.6],
                sum: vec![0.3, 0.25],
            }],
            mode: TemplateMode::Unnormalized,
            log: false,
            integral: 33.0,
            err: vec![0.10, 0.08],
        });
        // Template 4 (shapeN, log = true) on cells [8, 9] (ch_log)
        st.templates.push(Template {
            cells: vec![8, 9],
            h0: vec![14.0, 26.0],
            morphs: vec![Morph {
                name: "shape_log".into(),
                param: shape_log_idx,
                scale: 1.0,
                region: 1.0,
                diff: vec![0.14, -0.10],
                sum: vec![0.02, 0.03],
            }],
            mode: TemplateMode::Density,
            log: true,
            integral: 40.0,
            err: vec![0.09, 0.07],
        });

        // Per-process cell_stats on non-BB or BB cells
        st.cell_stats.push(CellStat {
            param: cs_pois_idx,
            cell: 2,
            poisson: Some(12.0),
        });
        st.cell_stats.push(CellStat {
            param: cs_gauss_idx,
            cell: 5,
            poisson: None,
        });
    }

    // Enable merged BB-lite on all 5 bins:
    // - bin 0 (ch_dens): active interior with bb_gobs = 0.0
    // - bin 1 (ch_ev): active interior with nonzero bb_gobs = 0.25
    // - bin 2 (ch_unnorm): active interior with bb_gobs = -0.15
    // - bin 3 (ch_log): frozen BB bin at x = 0.2
    // - bin 4 (ch_sr_mask): masked signal-region bin with bb_gobs = 0.1
    model.bb = vec![true; 5];
    model.bb_gobs = vec![0.0, 0.25, -0.15, 0.0, 0.1];
    model.bb_frozen = vec![None, None, None, Some(0.2), None];
    model.set_channel_masked("ch_sr_mask", true);
    model.mc_stat_model = mc_stat_model;
    model
}

fn profiled_cell_yields_ref(model: &Model, params: &[f64]) -> Vec<f64> {
    let nu = model.cell_yields(params);
    let coeffs = model.cell_coeffs(params);
    let nu_b = model.sum_by_bin(nu.iter().copied());
    let (x, t) = model.bb_profile(&coeffs, &nu_b);
    (0..nu.len())
        .map(|i| {
            let b = model.cell_bin[i];
            if model.bb[b] && t[b] > 0.0 {
                let share = (model.rel_err[i] * coeffs[i] / t[b]).powi(2);
                nu[i] + share * t[b] * x[b]
            } else {
                nu[i]
            }
        })
        .collect()
}

fn fd_jacobian(
    model: &Model,
    params: &[f64],
    eval: impl Fn(&Model, &[f64]) -> Vec<f64>,
) -> DMatrix<f64> {
    let n_cells = model.cells.len();
    let n_params = model.names.len();
    let mut j = DMatrix::zeros(n_cells, n_params);
    for k in 0..n_params {
        let h = 1e-6 * params[k].abs().max(1.0);
        let mut up = params.to_vec();
        let mut dn = params.to_vec();
        up[k] += h;
        dn[k] -= h;
        let a = eval(model, &up);
        let b = eval(model, &dn);
        for i in 0..n_cells {
            j[(i, k)] = (a[i] - b[i]) / (2.0 * h);
        }
    }
    j
}

// ============================================================================
// 1. ARCH-01: Arc<ModelStructure> sharing, CoW detach, overlays, NllScratch, perf
// ============================================================================

#[test]
fn arch01_arc_sharing_cow_detach_overlays_and_scratch_parity() {
    for &mc_mode in &[McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let base = build_kitchen_sink_model(mc_mode);

        // Cloning and overlay-only builders share Arc<ModelStructure>
        let c1 = base.clone();
        assert!(base.shares_structure(&c1));
        assert!(std::ptr::eq(base.structure(), c1.structure()));

        let overlay = DataOverlay {
            n_obs: vec![51.0, 58.0, 39.0, 44.0, 123.0],
            gobs: base
                .gobs
                .iter()
                .enumerate()
                .map(|(i, &g)| g + 0.05 * ((i % 3) as f64 - 1.0))
                .collect(),
            bb_gobs: vec![0.1, -0.2, 0.15, -0.05, 0.2],
        };
        let m_data = base.with_data(
            Some(overlay.n_obs.clone()),
            Some(overlay.gobs.clone()),
            Some(overlay.bb_gobs.clone()),
        );
        assert!(base.shares_structure(&m_data));

        let m_data2 = base.with_data_overlay(overlay.clone());
        assert!(base.shares_structure(&m_data2));
        assert_eq!(m_data2.data_overlay(), overlay);

        let m_bounds = base.try_with_poi_bounds(-1.0, 5.0).expect("valid bounds");
        assert!(base.shares_structure(&m_bounds));
        let m_try_bounds = base.try_with_poi_bounds(-1.0, 5.0).expect("valid bounds");
        assert!(base.shares_structure(&m_try_bounds));
        assert!(base.try_with_poi_bounds(5.0, 1.0).is_err());
        assert!(base.try_with_poi_bounds(f64::NAN, 1.0).is_err());

        let m_neg = base.allow_negative_poi();
        assert!(base.shares_structure(&m_neg));

        let m_mc = base.with_mc_stat_model(McStatModel::GammaBbLite);
        assert!(base.shares_structure(&m_mc));

        let mut mask = base.channel_mask.clone();
        mask[0] = true;
        let m_mask = base.with_channel_mask(mask.clone());
        assert!(base.shares_structure(&m_mask));
        let mut m_mask_mut = base.clone();
        m_mask_mut.set_channel_masked("ch_dens", true);
        assert!(base.shares_structure(&m_mask_mut));

        let mut frozen = base.bb_frozen.clone();
        frozen[0] = Some(0.1);
        let m_frz = base.with_bb_frozen(frozen.clone());
        assert!(base.shares_structure(&m_frz));

        let cfg = ConfigOverlay {
            bounds: m_bounds.bounds.clone(),
            constant: vec![0],
            bb_frozen: frozen,
            channel_mask: mask,
            mc_stat_model: mc_mode,
        };
        let m_cfg = base.with_config_overlay(cfg.clone());
        assert!(base.shares_structure(&m_cfg));
        assert_eq!(m_cfg.config_overlay(), cfg);

        // Copy-on-write mutation via explicit structure_mut() detaches cleanly without mutating base
        let orig_rate0 = base.rate[0];
        let mut detached = base.clone();
        assert!(base.shares_structure(&detached));
        detached.structure_mut().rate[0] *= 1.5;
        assert!(!base.shares_structure(&detached));
        assert_eq!(base.rate[0], orig_rate0);
        assert!((detached.rate[0] - 1.5 * orig_rate0).abs() < 1e-14);

        // Zero-clone DataOverlay evaluation matches with_data_overlay().nll_and_grad() to < 1e-14
        let mut params = base.initial.clone();
        params[base.index("lumi").unwrap()] = 0.25;
        params[base.index("asym_syst").unwrap()] = -0.3; // inside |theta| < 0.5
        params[base.index("shape_lin").unwrap()] = 0.35;
        params[base.index("shape_log").unwrap()] = -0.25;
        params[base.index("r").unwrap()] = 1.25;

        let (nll_ref, grad_ref) = m_data2.nll_and_grad(&params);
        let nll_val_ref = m_data2.nll(&params);
        assert!((nll_val_ref - nll_ref).abs() < 1e-13);

        let nll_zero_clone = base.nll_with_data(&params, &overlay);
        let (nll_zc_g, grad_zc) = base.nll_and_grad_with_data(&params, &overlay);
        assert!(
            (nll_zero_clone - nll_ref).abs() < 1e-13,
            "mode={mc_mode:?}: nll_with_data mismatch: {nll_zero_clone} vs {nll_ref}"
        );
        assert!((nll_zc_g - nll_ref).abs() < 1e-13);
        for (a, b) in grad_zc.iter().zip(&grad_ref) {
            assert!((a - b).abs() < 1e-13, "grad mismatch: {a} vs {b}");
        }

        // Reusable NllScratch matches fresh calls bit-for-bit across multiple points & overlays
        let mut scratch = base.new_scratch();
        for step in 0..4 {
            let mut p = params.clone();
            p[base.index("r").unwrap()] = 0.7 + 0.35 * (step as f64);
            p[base.index("asym_syst").unwrap()] = -0.8 + 0.55 * (step as f64); // crosses +-0.5 boundaries

            assert_eq!(base.nll(&p), base.nll_with_scratch(&p, &mut scratch));
            assert_eq!(
                base.nll_saturated(&p),
                base.nll_saturated_with_scratch(&p, &mut scratch)
            );
            assert_eq!(
                base.nll_and_grad(&p),
                base.nll_and_grad_with_scratch(&p, &mut scratch)
            );
            assert_eq!(
                base.nll_and_grad_saturated(&p),
                base.nll_and_grad_saturated_with_scratch(&p, &mut scratch)
            );
            assert_eq!(
                m_data2.nll(&p),
                base.nll_with_data_and_scratch(&p, &overlay, &mut scratch)
            );
            assert_eq!(
                m_data2.nll_and_grad(&p),
                base.nll_and_grad_with_data_and_scratch(&p, &overlay, &mut scratch)
            );
        }

        // Mismatched DataOverlay returns NaN cleanly without panicking
        let bad_overlay = DataOverlay {
            n_obs: vec![1.0],
            gobs: vec![0.0],
            bb_gobs: vec![0.0],
        };
        assert!(base.nll_with_data(&params, &bad_overlay).is_nan());
        assert!(base
            .nll_and_grad_with_data(&params, &bad_overlay)
            .0
            .is_nan());
    }
}

#[test]
fn arch01_clone_and_with_data_speedup_over_deep_structure_copy() {
    // Build a large synthetic model (~12,000 cells, 300 bins, 120 nuisances) to verify O(1) structural clone
    let n_bins = 300usize;
    let n_procs = 40usize;
    let n_cells = n_bins * n_procs;
    let n_lnn = 120usize;
    let n_params = n_lnn + 1;

    let bins: Vec<String> = (0..n_bins).map(|b| format!("ch_{}_b{b}", b / 30)).collect();
    let channel_of: Vec<String> = (0..n_bins).map(|b| format!("ch_{}", b / 30)).collect();
    let mut cells = Vec::with_capacity(n_cells);
    let mut cell_bin = Vec::with_capacity(n_cells);
    let mut rate = Vec::with_capacity(n_cells);
    let mut is_signal = Vec::with_capacity(n_cells);
    let mut rel_err = Vec::with_capacity(n_cells);
    for (b, bin_name) in bins.iter().enumerate() {
        for p in 0..n_procs {
            cells.push((bin_name.clone(), format!("proc_{p:02}")));
            cell_bin.push(b);
            rate.push(5.0 + ((b + p) % 17) as f64);
            is_signal.push(p == 0);
            rel_err.push(0.05);
        }
    }
    let lnn_names: Vec<String> = (0..n_lnn).map(|k| format!("syst_{k:03}")).collect();
    let mut lnn = Vec::with_capacity(n_lnn);
    for k in 0..n_lnn {
        let mut col = LnNColumn::default();
        for c in (k..n_cells).step_by(n_lnn / 4) {
            col.cells.push(c as u32);
            col.log_hi.push(0.03);
            col.log_lo.push(0.025);
            col.avg.push(0.0275);
            col.halfdiff.push(0.0025);
        }
        lnn.push(col);
    }
    let mut names = lnn_names.clone();
    names.push("r".into());
    let r_idx = n_lnn;
    let cell_yield_scale: Vec<YieldScale> = is_signal
        .iter()
        .map(|&s| {
            if s {
                YieldScale::Param(r_idx)
            } else {
                YieldScale::One
            }
        })
        .collect();
    let constraints: Vec<Constraint> = (0..n_lnn)
        .map(|k| Constraint {
            index: k,
            mean: 0.0,
            sigma_down: 1.0,
            sigma_up: 1.0,
        })
        .collect();
    let model = Model::from_parts(
        ModelStructure {
            bins,
            cells,
            cell_bin,
            rate,
            is_signal,
            lnn_names,
            lnn,
            rp_names: Vec::new(),
            cell_rate_params: vec![Vec::new(); n_cells],
            rate_param_cells: Vec::new(),
            n_lnn,
            n_rp: 0,
            rel_err,
            groups: Vec::new(),
            templates: Vec::new(),
            cell_stats: Vec::new(),
            formulas: Vec::new(),
            channel_of,
            cell_yield_scale,
            yield_exprs: Vec::new(),
            bb_names: (0..n_bins).map(|b| format!("prop_bin{b}")).collect(),
            formula_constraints: Vec::new(),
            exotic_constraints: Vec::new(),
            param_attributes: vec![Vec::new(); n_params],
        },
        ModelOverlay {
            n_obs: vec![150.0; n_bins],
            poi: "r".into(),
            names,
            initial: {
                let mut v = vec![0.0; n_params];
                v[r_idx] = 1.0;
                v
            },
            bounds: {
                let mut v = vec![(f64::NEG_INFINITY, f64::INFINITY); n_params];
                v[r_idx] = (0.0, f64::INFINITY);
                v
            },
            constraints,
            poisson: Vec::new(),
            gobs: vec![0.0; n_params],
            gobs_bounds: vec![(f64::NEG_INFINITY, f64::INFINITY); n_params],
            bb: vec![true; n_bins],
            bb_range: None,
            bb_gobs: vec![0.0; n_bins],
            constant: Vec::new(),
            r_max: None,
            pois: vec![r_idx],
            channel_mask: vec![false; n_bins],
            bb_initial: vec![0.0; n_bins],
            bb_bounds: vec![None; n_bins],
            bb_frozen: vec![None; n_bins],
            ignored_constraints: Vec::new(),
            flat_param_prior: false,
            mc_stat_model: McStatModel::GaussianBbLite,
        },
    );

    let iters = 200;
    let t_clone = Instant::now();
    let mut last_shared = true;
    for _ in 0..iters {
        let m2 = std::hint::black_box(&model).clone();
        last_shared &= model.shares_structure(&m2);
        std::hint::black_box(m2);
    }
    let dt_clone = t_clone.elapsed();
    assert!(last_shared);

    let toy_n_obs = vec![50.0; n_bins];
    let t_with_data = Instant::now();
    for _ in 0..iters {
        let m2 = std::hint::black_box(&model).with_data(Some(toy_n_obs.clone()), None, None);
        last_shared &= model.shares_structure(&m2);
        std::hint::black_box(m2);
    }
    let dt_with_data = t_with_data.elapsed();
    assert!(last_shared);

    let t_shallow = Instant::now();
    for _ in 0..iters {
        let m2 = std::hint::black_box(&model)
            .try_with_poi_bounds(-1.0, 10.0)
            .expect("valid bounds");
        last_shared &= model.shares_structure(&m2);
        std::hint::black_box(m2);
    }
    let dt_shallow = t_shallow.elapsed();
    assert!(last_shared);

    let t_deep = Instant::now();
    let mut checksum = 0usize;
    for _ in 0..iters {
        let s2 = std::hint::black_box(model.structure()).clone();
        checksum = checksum.wrapping_add(s2.cells.len() + s2.lnn.len());
        std::hint::black_box(s2);
    }
    let dt_deep = t_deep.elapsed();
    assert!(checksum > 0);

    // Arc<ModelStructure> clone must be dramatically faster than deep-cloning ModelStructure
    let speedup_clone = dt_deep.as_secs_f64() / dt_clone.as_secs_f64().max(1e-9);
    let speedup_data = dt_deep.as_secs_f64() / dt_with_data.as_secs_f64().max(1e-9);
    let speedup = dt_deep.as_secs_f64() / dt_shallow.as_secs_f64().max(1e-9);
    eprintln!(
        "[ARCH-01 bench 12k cells x {iters}]: Model::clone = {:.3} ms ({:.2} us/op, {:.1}x), with_data = {:.3} ms ({:.2} us/op, {:.1}x), with_poi_bounds = {:.3} ms ({:.2} us/op, {:.1}x), deep ModelStructure::clone = {:.3} ms ({:.2} us/op)",
        dt_clone.as_secs_f64() * 1e3,
        dt_clone.as_secs_f64() * 1e6 / iters as f64,
        speedup_clone,
        dt_with_data.as_secs_f64() * 1e3,
        dt_with_data.as_secs_f64() * 1e6 / iters as f64,
        speedup_data,
        dt_shallow.as_secs_f64() * 1e3,
        dt_shallow.as_secs_f64() * 1e6 / iters as f64,
        speedup,
        dt_deep.as_secs_f64() * 1e3,
        dt_deep.as_secs_f64() * 1e6 / iters as f64,
    );
    assert!(
        speedup > 3.0 && speedup_clone > 3.0 && speedup_data > 3.0,
        "expected >3x speedup from Arc<ModelStructure>, got clone={speedup_clone:.2}x, with_data={speedup_data:.2}x, with_poi_bounds={speedup:.2}x (shallow={dt_shallow:?}, deep={dt_deep:?})"
    );
}

// ============================================================================
// 2. ARCH-02 + INF-08 + INF-15: Full systematic cross-copy parity (Gaussian & Gamma)
// ============================================================================

#[test]
fn arch02_inf08_inf15_full_systematic_parity_both_mc_stat_models() {
    for &mc_mode in &[McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let model = build_kitchen_sink_model(mc_mode);
        let n_params = model.names.len();

        // Test at TWO points: one inside |asym_syst| < 0.5 smoothstep and one outside |asym_syst| > 0.5
        let mut p_in = model.initial.clone();
        p_in[model.index("lumi").unwrap()] = 0.3;
        p_in[model.index("asym_syst").unwrap()] = -0.28;
        p_in[model.index("shape_lin").unwrap()] = 0.42;
        p_in[model.index("shape_log").unwrap()] = -0.33;
        p_in[model.index("gmn_bkg").unwrap()] = 15.2;
        p_in[model.index("rp_free").unwrap()] = 1.12;
        p_in[model.index("rp_constr").unwrap()] = 0.91;
        p_in[model.index("r").unwrap()] = 1.15;
        p_in[model.index("kappa").unwrap()] = 0.95;
        p_in[model.index("prop_cell_pois").unwrap()] = 11.4;
        p_in[model.index("prop_cell_gauss").unwrap()] = 0.35;

        let mut p_out = p_in.clone();
        p_out[model.index("asym_syst").unwrap()] = 0.72; // linear upper tail
        p_out[model.index("shape_lin").unwrap()] = -1.25; // outside smoothstep region

        for (tag, p) in [("interior", &p_in), ("tail", &p_out)] {
            // --- A. model.rs nll_and_grad vs krylov.rs directional_decomposition vs central FD ---
            let v: Vec<f64> = (0..n_params)
                .map(|k| 0.37 * ((k as f64 + 1.0).sin()) + 0.13)
                .collect();
            let (nll_m, grad_m) = model.nll_and_grad(p);
            let decomp = directional_decomposition(&model, p, &v);
            assert!(
                (nll_m - decomp.nll).abs() < 1e-12,
                "{mc_mode:?}/{tag}: nll mismatch {nll_m} vs {}",
                decomp.nll
            );
            for (k, &gm) in grad_m.iter().enumerate().take(n_params) {
                assert!(
                    (gm - decomp.grad[k]).abs() < 1e-12 * (1.0 + gm.abs()),
                    "{mc_mode:?}/{tag}: grad[{k}] ({}) mismatch {} vs {}",
                    model.names[k],
                    gm,
                    decomp.grad[k]
                );
            }

            // Central FD check of grad
            for k in 0..n_params {
                let h = 1e-6 * p[k].abs().max(1.0);
                let mut up = p.clone();
                let mut dn = p.clone();
                up[k] += h;
                dn[k] -= h;
                let fd_g = (model.nll(&up) - model.nll(&dn)) / (2.0 * h);
                let tol = 1e-7 * (1.0 + fd_g.abs() + nll_m.abs() * 1e-4);
                assert!(
                    (grad_m[k] - fd_g).abs() < tol,
                    "{mc_mode:?}/{tag}: grad[{k}] ({}) analytic={} vs fd={}",
                    model.names[k],
                    grad_m[k],
                    fd_g
                );
            }

            // Central FD check of HVP H(p) * v
            let eps = 1e-6;
            let p_up: Vec<f64> = p.iter().zip(&v).map(|(&a, &b)| a + eps * b).collect();
            let p_dn: Vec<f64> = p.iter().zip(&v).map(|(&a, &b)| a - eps * b).collect();
            let (_, g_up) = model.nll_and_grad(&p_up);
            let (_, g_dn) = model.nll_and_grad(&p_dn);
            for k in 0..n_params {
                let fd_hvp = (g_up[k] - g_dn[k]) / (2.0 * eps);
                let tol = 1e-6 * (1.0 + fd_hvp.abs());
                assert!(
                    (decomp.hvp[k] - fd_hvp).abs() < tol,
                    "{mc_mode:?}/{tag}: hvp[{k}] ({}) analytic={} vs fd={}",
                    model.names[k],
                    decomp.hvp[k],
                    fd_hvp
                );
            }

            // hessian_diag is finite and non-negative
            let hdiag = hessian_diag(&model, p);
            for (k, &d) in hdiag.iter().enumerate() {
                assert!(
                    d.is_finite() && d >= 0.0,
                    "{mc_mode:?}/{tag}: bad hessian_diag[{k}] = {d}"
                );
            }

            // --- D. diagnostics::jacobian & effective_jacobian vs central FD (INF-08, INF-15) ---
            let j_raw = jacobian(&model, p);
            let j_raw_fd = fd_jacobian(&model, p, |m, q| m.cell_yields(q));
            for i in 0..model.cells.len() {
                for k in 0..n_params {
                    let tol = 1e-7 * (1.0 + j_raw_fd[(i, k)].abs());
                    assert!(
                        (j_raw[(i, k)] - j_raw_fd[(i, k)]).abs() < tol,
                        "{mc_mode:?}/{tag}: jacobian[({i},{k})] analytic={} vs fd={}",
                        j_raw[(i, k)],
                        j_raw_fd[(i, k)]
                    );
                }
            }

            let eye_cov = DMatrix::identity(n_params, n_params);
            let j_pre = effective_jacobian(&model, p, &eye_cov, true);
            for i in 0..model.cells.len() {
                for k in 0..n_params {
                    assert!(
                        (j_pre[(i, k)] - j_raw[(i, k)]).abs() < 1e-13,
                        "{mc_mode:?}/{tag}: prefit effective_jacobian != jacobian"
                    );
                }
            }

            let j_post = effective_jacobian(&model, p, &eye_cov, false);
            let j_post_fd = fd_jacobian(&model, p, profiled_cell_yields_ref);
            for i in 0..model.cells.len() {
                for k in 0..n_params {
                    let tol = 1e-7 * (1.0 + j_post_fd[(i, k)].abs());
                    assert!(
                        (j_post[(i, k)] - j_post_fd[(i, k)]).abs() < tol,
                        "{mc_mode:?}/{tag}: postfit effective_jacobian[({i},{k})] ({}/{}) analytic={} vs fd={}",
                        model.cells[i].0,
                        model.names[k],
                        j_post[(i, k)],
                        j_post_fd[(i, k)]
                    );
                }
            }
        }

        // --- B. global_impacts exact quadrature closure (INF-08) ---
        let fit_res = fit(&model, &[], None, &quiet).expect("kitchen-sink fit");
        assert!(
            fit_res.converged,
            "{mc_mode:?}: fit did not converge: {}",
            fit_res.message
        );
        let cov_full = full_covariance(&model, &fit_res);

        let imp_dense =
            global_observable_impacts(&model, &fit_res.point, &[], Some(&cov_full), "r")
                .expect("dense global impacts");
        let imp_mf = global_observable_impacts(&model, &fit_res.point, &[], None, "r")
            .expect("matrix-free global impacts");

        assert!(
            imp_dense.closure_residual < 1e-9,
            "{mc_mode:?}: dense global impacts closure residual = {:.3e} (poi_err={}, sum_var mismatch)",
            imp_dense.closure_residual,
            imp_dense.poi_error
        );
        assert!(
            imp_mf.closure_residual < 1e-9,
            "{mc_mode:?}: matrix-free global impacts closure residual = {:.3e}",
            imp_mf.closure_residual
        );
        assert!(
            (imp_dense.poi_error - imp_mf.poi_error).abs() < 1e-6,
            "{mc_mode:?}: dense vs matrix-free poi_error: {} vs {}",
            imp_dense.poi_error,
            imp_mf.poi_error
        );
        assert!(
            (imp_dense.total_bb_mc_stat - imp_mf.total_bb_mc_stat).abs() < 1e-6,
            "{mc_mode:?}: dense vs matrix-free total_bb_mc_stat: {} vs {}",
            imp_dense.total_bb_mc_stat,
            imp_mf.total_bb_mc_stat
        );
        // Verify BB impacts are actually non-trivial (not silently zero!)
        assert!(
            imp_dense.total_bb_mc_stat > 1e-3,
            "{mc_mode:?}: expected non-trivial BB MC-stat impact, got {}",
            imp_dense.total_bb_mc_stat
        );
        let bb_sq_sum: f64 = imp_dense
            .bb_impacts
            .iter()
            .map(|e| e.impact * e.impact)
            .sum();
        assert!(
            (bb_sq_sum.sqrt() - imp_dense.total_bb_mc_stat).abs() < 1e-12,
            "{mc_mode:?}: per-bin BB quadrature sum mismatch"
        );

        // --- C. YieldSensitivity / propagate_masked_observables parity & blinding (INF-08) ---
        let specs = vec![
            DerivedObservableSpec::channel_total("sr_total", "ch_sr_mask"),
            DerivedObservableSpec::channel_background("sr_bkg", "ch_sr_mask"),
            DerivedObservableSpec::process_yield("dens_sig", "ch_dens", "sig"),
            DerivedObservableSpec::BinTotal {
                name: "ev_total".into(),
                bin: "ch_ev".into(),
                include_signal: true,
                include_background: true,
            },
            DerivedObservableSpec::ratio(
                "sr_over_ev",
                DerivedObservableSpec::channel_total("sr_num", "ch_sr_mask"),
                DerivedObservableSpec::BinTotal {
                    name: "ev_den".into(),
                    bin: "ch_ev".into(),
                    include_signal: true,
                    include_background: true,
                },
            ),
            DerivedObservableSpec::expr(
                "r_times_sr",
                formula::parse("@0 * @1").expect("expr"),
                vec![
                    ObservableArg::Param("r".into()),
                    ObservableArg::Observable(Box::new(DerivedObservableSpec::channel_total(
                        "sr_arg",
                        "ch_sr_mask",
                    ))),
                ],
            ),
        ];
        let prop =
            propagate_masked_observables(&model, &fit_res.point, &[], Some(&cov_full), &specs)
                .expect("propagate_masked_observables");

        // Compare `ev_total` and `sr_total` against diagnostics::yields (linear analytic!)
        let diag_y =
            yields(&model, &fit_res.point, &cov_full, 0, 1, false).expect("diagnostics::yields");
        let ev_idx = model.bins.iter().position(|b| b == "ch_ev").expect("ch_ev");
        let sr_idx = model
            .bins
            .iter()
            .position(|b| b == "ch_sr_mask")
            .expect("ch_sr_mask");

        let prop_ev = prop
            .observables
            .iter()
            .find(|o| o.name == "ev_total")
            .expect("ev_total");
        let prop_sr = prop
            .observables
            .iter()
            .find(|o| o.name == "sr_total")
            .expect("sr_total");

        assert!(
            (prop_ev.value - diag_y.bins[ev_idx].total[0]).abs() < 1e-11,
            "{mc_mode:?}: ev_total value mismatch {} vs {}",
            prop_ev.value,
            diag_y.bins[ev_idx].total[0]
        );
        assert!(
            (prop_ev.error - diag_y.bins[ev_idx].total[1]).abs() < 1e-10,
            "{mc_mode:?}: ev_total error mismatch {} vs {}",
            prop_ev.error,
            diag_y.bins[ev_idx].total[1]
        );
        assert!(
            (prop_sr.value - diag_y.bins[sr_idx].total[0]).abs() < 1e-11,
            "{mc_mode:?}: sr_total value mismatch {} vs {}",
            prop_sr.value,
            diag_y.bins[sr_idx].total[0]
        );
        assert!(
            (prop_sr.error - diag_y.bins[sr_idx].total[1]).abs() < 1e-10,
            "{mc_mode:?}: sr_total error mismatch {} vs {}",
            prop_sr.error,
            diag_y.bins[sr_idx].total[1]
        );

        // Strict blinding check: changing masked channel n_obs MUST NOT affect propagated observables
        let mut alt_obs = model.n_obs.clone();
        alt_obs[sr_idx] = 123456.0;
        let model_alt = model.with_data(Some(alt_obs), None, None);
        let prop_alt =
            propagate_masked_observables(&model_alt, &fit_res.point, &[], Some(&cov_full), &specs)
                .expect("propagate_masked_observables alt");
        for (a, b) in prop.observables.iter().zip(&prop_alt.observables) {
            assert_eq!(
                a.value, b.value,
                "{mc_mode:?}: blinding leaked value on {}",
                a.name
            );
            assert_eq!(
                a.error, b.error,
                "{mc_mode:?}: blinding leaked error on {}",
                a.name
            );
        }

        // Exact Asimov check for GammaBbLite: hessian_diag == exact diag(H) & sandwich == exact POI error
        if mc_mode == McStatModel::GammaBbLite {
            let asimov_p = model.initial.clone();
            let (exp_counts, exp_x) = model.expected(&asimov_p);
            let asimov_model =
                model.with_data(Some(exp_counts), Some(asimov_p.clone()), Some(exp_x));
            let hdiag_a = hessian_diag(&asimov_model, &asimov_p);
            for k in 0..n_params {
                let mut ek = vec![0.0; n_params];
                ek[k] = 1.0;
                let h_kk = hvp(&asimov_model, &asimov_p, &ek)[k];
                let tol = 1e-7 * (1.0 + h_kk.abs());
                assert!(
                    (hdiag_a[k] - h_kk).abs() < tol,
                    "GammaBbLite Asimov hessian_diag[{k}] ({}) = {} vs exact H_kk = {}",
                    asimov_model.names[k],
                    hdiag_a[k],
                    h_kk
                );
            }
            let imp_a = global_observable_impacts(&asimov_model, &asimov_p, &[], None, "r")
                .expect("GammaBbLite Asimov impacts");
            assert!(imp_a.closure_residual < 1e-9);
            assert!(
                (imp_a.poi_error_sandwich - imp_a.poi_error).abs() < 1e-7,
                "GammaBbLite Asimov sandwich {} != exact poi_error {}",
                imp_a.poi_error_sandwich,
                imp_a.poi_error
            );
        }
    }
}

// ============================================================================
// 3. INF-11: fit_krylov CG convergence tracking, EDM, zero-step exit & logging
// ============================================================================

#[test]
fn inf11_fit_krylov_cg_tol_edm_zero_step_logging_and_dense_parity() {
    for &mc_mode in &[McStatModel::GaussianBbLite, McStatModel::GammaBbLite] {
        let model = build_kitchen_sink_model(mc_mode);
        let dense = fit(&model, &[], None, &quiet).expect("dense fit");
        assert!(dense.converged);

        let logs = std::sync::Mutex::new(Vec::<String>::new());
        let opts = KrylovOptions {
            tolerance: 1e-8,
            ..KrylovOptions::default()
        };
        let kf = fit_krylov(&model, &[], None, &opts, &|msg| {
            logs.lock().expect("lock logs").push(msg.to_string());
        })
        .expect("fit_krylov");

        assert!(
            kf.converged,
            "{mc_mode:?}: fit_krylov failed to converge: {} (edm={}, grad_norm={})",
            kf.message, kf.edm, kf.grad_norm
        );
        assert!(
            kf.edm < opts.tolerance,
            "edm={} >= tol={}",
            kf.edm,
            opts.tolerance
        );
        assert!(
            (kf.nll - dense.nll).abs() < 1e-7,
            "{mc_mode:?}: NLL mismatch krylov={} vs dense={}",
            kf.nll,
            dense.nll
        );
        let r_idx = model.index("r").unwrap();
        assert!(
            (kf.point[r_idx] - dense.point[r_idx]).abs() < 1e-5,
            "{mc_mode:?}: r mismatch krylov={} vs dense={}",
            kf.point[r_idx],
            dense.point[r_idx]
        );
        let dense_r_err = dense
            .names
            .iter()
            .position(|n| n == "r")
            .map(|i| dense.errors[i])
            .expect("dense r error");
        let krylov_r_err = kf
            .poi_errors
            .iter()
            .find(|(n, _)| n == "r")
            .expect("krylov r error")
            .1;
        assert!(
            (krylov_r_err - dense_r_err).abs() < 1e-5 * (1.0 + dense_r_err),
            "{mc_mode:?}: r_err mismatch krylov={} vs dense={}",
            krylov_r_err,
            dense_r_err
        );

        // Verify truthful log message ("Krylov Trust-Region Newton-CG", never "Krylov TRON")
        let joined = logs.lock().expect("lock logs").join("\n");
        assert!(
            joined.contains("Krylov Trust-Region Newton-CG:"),
            "missing truthful log message: {joined}"
        );
        assert!(
            !joined.contains("Krylov TRON"),
            "legacy misleading 'Krylov TRON' still present: {joined}"
        );

        // Zero-step exit test: starting right at the converged minimum must terminate in <= 2 outer iters
        let zero_opts = KrylovOptions {
            use_lbfgs_warmup: false,
            tolerance: 1e-8,
            max_outer_iter: 40,
            ..KrylovOptions::default()
        };
        let kf_start_opt = fit_krylov(&model, &[], Some(&dense.point), &zero_opts, &quiet)
            .expect("fit_krylov at optimum");
        assert!(kf_start_opt.converged);
        assert!(
            kf_start_opt.outer_iters <= 2,
            "{mc_mode:?}: expected immediate exit at optimum, took {} outer iters",
            kf_start_opt.outer_iters
        );
    }

    // Verify cg_met_tol gating: with cg_max_iter = 1 and max_outer_iter = 1 (no L-BFGS warmup)
    // on a coupled multi-parameter problem far from the minimum, CG stops on cg_max_iter (not stop_tol),
    // so EDM MUST remain infinite (not falsely set to the 1-iteration CG pred!) and NOT claim convergence.
    let model = build_kitchen_sink_model(McStatModel::GaussianBbLite);
    let mut bad_start = model.initial.clone();
    bad_start[model.index("r").unwrap()] = 2.5;
    bad_start[model.index("lumi").unwrap()] = 1.2;
    bad_start[model.index("rp_free").unwrap()] = 1.6;
    let truncated_opts = KrylovOptions {
        use_lbfgs_warmup: false,
        max_outer_iter: 1,
        cg_max_iter: 1,
        cg_tol_factor: 1e-12,
        tolerance: 1e-6,
        compute_poi_errors: false,
        ..KrylovOptions::default()
    };
    let kf_trunc = fit_krylov(&model, &[], Some(&bad_start), &truncated_opts, &quiet)
        .expect("truncated CG fit");
    assert!(
        !kf_trunc.converged,
        "1-iter truncated CG far from minimum must NOT claim convergence"
    );
    assert!(
        !kf_trunc.edm.is_finite(),
        "EDM must stay infinite when CG stopped on cg_max_iter instead of meeting stop_tol, got {}",
        kf_trunc.edm
    );

    // Verify zero-step break on a box-bound pinned point (all moving directions clipped to 0 step):
    // pin r at lower bound 0 with positive gradient by setting n_obs = 0 on a 1-bin card.
    let card_zero = "\
imax 1
jmax 1
kmax 0
------------
bin          b1
observation  0.0
------------
bin          b1   b1
process      sig  bkg
process      0    1
rate         10.0 5.0
------------
";
    let card = datacard::parse("zero_step.txt", card_zero).expect("parse zero_step");
    let m_zero = Model::new(&card, None).expect("build zero_step");
    let start_zero = vec![0.0];
    let z_opts = KrylovOptions {
        use_lbfgs_warmup: false,
        max_outer_iter: 50,
        compute_poi_errors: false,
        ..KrylovOptions::default()
    };
    let kf_z = fit_krylov(&m_zero, &[], Some(&start_zero), &z_opts, &quiet)
        .expect("fit_krylov on bound-pinned point");
    assert!(kf_z.converged);
    assert_eq!(
        kf_z.outer_iters, 1,
        "bound-pinned zero-step fit must exit cleanly on iter 1, not spin"
    );
}
