//! Wave 4 Combine Parity Expansion test suite for Physics Models (`PHYS-05`, `PHYS-08`, `PHYS-27`).
//!
//! Verifies:
//! 1. `PHYS-08`: Real mass-dependent LHCHXSWG YR4 SM Higgs XS & BR cubic Hermite splines across
//!    `[120.0, 130.0]` GeV (values vs Combine `SMHiggsBuilder`, exact `d/dMH` vs central FD,
//!    sum of BRs == 1.0, differentiable `Expr` splines, and floating-`MH` NLL gradients).
//! 2. `PHYS-05`: YR4 `BRU` partial-width theoretical & parametric nuisances (`HiggsDecayWidthTHU_*`,
//!    `param_*`, card alias support, auto-activation, numerator + total-width closure preserving
//!    `sum_d BR_d == 1.0`, exact analytic gradients, and coupling fit uncertainty broadening).
//! 3. `PHYS-27`: Full parity for all priority Combine physics models:
//!    `floatingHiggsMass`, `floatingBRHiggs`, `floatingXSBRHiggs`,
//!    `doubleRatioHiggs`/`doublesRatioHiggs`, `ratioBRSMHiggs`, `rVFBRHiggs`, `thetaVFBRHiggs`,
//!    `LHCHCGModels:L1`, `STXSModels:stage0`/`stage0ZZ`, `STXSModels:stage1_2`/`stage1_2_fine`,
//!    `HiggsWidth:higgswidth`, `FloatingHiggsWidth:floatingHiggsWidth`,
//!    `TrilinearCouplingModels:trilinearHiggskVkF`, and `HHModel` (ggF 3-sample, VBF 6-sample,
//!    combined ggF+VBF, overcomplete `HHModelPinv`, and diagram mode), including SM = 1.0 checks,
//!    exact off-SM formula verification (`< 1e-10`), analytic vs central-FD gradients (`< 1e-7`),
//!    Combine `Module:object` aliases, unknown-PO error checks, and end-to-end Asimov MLE recovery.

use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::model::Model;
use hep_combine::physics_model::{
    apply_physics_model, sm_higgs_br, sm_higgs_br_and_deriv, sm_higgs_br_expr,
    sm_higgs_total_width, sm_higgs_xs, sm_higgs_xs_and_deriv, sm_higgs_xs_expr, PhysicsModelSpec,
    YR4_BRU_PARAM_NAMES, YR4_BRU_THU_GROUPS,
};

fn model_from_card(text: &str) -> Model {
    let card = parse("wave4_phys.txt", text).expect("valid test datacard");
    Model::new(&card, None).expect("valid test model")
}

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: got {actual:.12}, expected {expected:.12} (|diff| = {:.3e}, tol = {tol:.3e})",
        (actual - expected).abs()
    );
}

fn assert_rel_close(actual: f64, expected: f64, rel_tol: f64, label: &str) {
    let scale = expected.abs().max(1e-15);
    let rel = (actual - expected).abs() / scale;
    assert!(
        rel <= rel_tol,
        "{label}: got {actual:.12}, expected {expected:.12} (rel_diff = {rel:.3e}, tol = {rel_tol:.3e})"
    );
}

/// Verify `Model::nll_and_grad` analytic gradient against central finite differences for every
/// floating parameter at `params` (uses `nll_saturated` to avoid catastrophic cancellation in
/// `mu - n ln(mu)` for large `n`, while verifying `nll_and_grad` == `nll_and_grad_saturated`).
fn assert_analytic_grad_matches_fd(model: &Model, params: &[f64], eps: f64, rel_tol: f64) {
    let (nll0, grad) = model.nll_and_grad(params);
    let (sat0, sat_grad) = model.nll_and_grad_saturated(params);
    assert!(
        nll0.is_finite() && sat0.is_finite(),
        "base NLL is not finite: {nll0} / {sat0}"
    );
    for k in 0..params.len() {
        if model.constant.contains(&k) {
            continue;
        }
        assert_close(
            grad[k],
            sat_grad[k],
            1e-11 * grad[k].abs().max(1.0),
            "raw vs sat grad",
        );
        let (lo, hi) = model.bounds[k];
        if params[k] - eps < lo || params[k] + eps > hi {
            continue;
        }
        let mut up = params.to_vec();
        let mut dn = params.to_vec();
        up[k] += eps;
        dn[k] -= eps;
        let fd = (model.nll_saturated(&up) - model.nll_saturated(&dn)) / (2.0 * eps);
        let scale = grad[k].abs().max(fd.abs()).max(1.0);
        assert!(
            (grad[k] - fd).abs() <= rel_tol * scale,
            "gradient mismatch on param '{}' (idx {k}): analytic={:.10}, fd={:.10}, diff={:.3e}",
            model.names[k],
            grad[k],
            fd,
            (grad[k] - fd).abs()
        );
    }
}

/// Look up the effective yield scaling factor of `(channel, process)` at `params`.
fn cell_scale_of(model: &Model, params: &[f64], channel: &str, proc_name: &str) -> f64 {
    let yields = model.cell_yields(params);
    for (i, (ch, p)) in model.cells.iter().enumerate() {
        if ch == channel && p == proc_name {
            return yields[i] / model.rate[i];
        }
    }
    panic!("cell ({channel}, {proc_name}) not found in model");
}

/// Build an exact Asimov dataset at `injected` parameter vector, run `fit`, and assert convergence.
fn fit_asimov_at(model: &Model, injected: &[f64]) -> hep_combine::fit::FitResult {
    let (obs, _) = model.expected(injected);
    let asimov = model.with_data(Some(obs), None, None);
    let res = fit(&asimov, &[], None, &hep_combine::quiet).expect("Asimov fit should run");
    assert!(
        res.converged,
        "Asimov fit failed to converge: {}",
        res.message
    );
    res
}

// ===========================================================================
// 1. PHYS-08: Mass-Dependent SM Higgs XS & BR Splines (`[120, 130]` GeV)
// ===========================================================================

#[test]
fn phys08_yr4_br_and_xs_values_match_combine_smhiggsbuilder() {
    // Reference values from official CMS Combine v10.3.1 YR4 tables (`BR4.txt` and `13TeV.txt`):
    // Exact knots at 120.0, 125.0, 125.09, 130.0 plus off-knot interpolation at 125.38 GeV.
    let br_ref_120 = [
        ("hbb", 6.536e-01),
        ("htt", 6.981e-02),
        ("hgg", 2.218e-03),
        ("hww", 1.405e-01),
        ("hzz", 1.572e-02),
        ("hgluglu", 8.410e-02),
    ];
    let br_ref_125 = [
        ("hbb", 5.824e-01),
        ("htt", 6.272e-02),
        ("hmm", 2.176e-04),
        ("hcc", 2.891e-02),
        ("hss", 2.480e-04),
        ("hgluglu", 8.187e-02),
        ("hgg", 2.270e-03),
        ("hzg", 1.533e-03),
        ("hww", 2.137e-01),
        ("hzz", 2.619e-02),
    ];
    let br_ref_125_09 = [
        ("hbb", 5.809e-01),
        ("htt", 6.256e-02),
        ("hmm", 2.171e-04),
        ("hcc", 2.884e-02),
        ("hgg", 2.270e-03),
        ("hww", 2.152e-01),
        ("hzz", 2.641e-02),
    ];
    // Off-knot 125.38 GeV lies between 125.30 (hbb=0.5775, hww=0.2188, hzz=0.2693e-1)
    // and 125.40 (hbb=0.5759, hww=0.2204, hzz=0.2718e-1); linear benchmark gives ~1e-4 precision.
    let br_ref_125_38 = [
        ("hbb", 0.5775 + 0.8 * (0.5759 - 0.5775)),
        ("hww", 0.2188 + 0.8 * (0.2204 - 0.2188)),
        ("hzz", 2.693e-2 + 0.8 * (2.718e-2 - 2.693e-2)),
        ("hgg", 2.271e-3),
    ];
    let br_ref_130 = [
        ("hbb", 4.985e-01),
        ("htt", 5.411e-02),
        ("hgg", 2.238e-03),
        ("hww", 3.021e-01),
        ("hzz", 3.955e-02),
        ("hgluglu", 7.640e-02),
    ];

    for (mass, refs) in [
        (120.0, br_ref_120.as_slice()),
        (125.0, br_ref_125.as_slice()),
        (125.09, br_ref_125_09.as_slice()),
        (125.38, br_ref_125_38.as_slice()),
        (130.0, br_ref_130.as_slice()),
    ] {
        for &(dec, expected) in refs {
            let val = sm_higgs_br(dec, mass).expect("BR lookup");
            assert_rel_close(val, expected, 1e-3, &format!("BR({dec}, {mass})"));
        }
    }

    // 13 TeV YR4 cross sections [pb] at 120.0, 125.0, 125.09, 125.38, 130.0 GeV
    let xs_13tev_refs: &[(&str, f64, f64)] = &[
        ("ggH", 120.0, 52.22),
        ("ggH", 125.0, 48.58),
        ("ggH", 125.09, 48.52),
        ("ggH", 125.38, 48.32),
        ("ggH", 130.0, 45.31),
        ("qqH", 120.0, 3.935),
        ("qqH", 125.0, 3.782),
        ("qqH", 125.09, 3.779),
        ("qqH", 125.38, 3.770),
        ("qqH", 130.0, 3.637),
        ("VBF", 125.09, 3.779),
        ("WH", 120.0, 1.565),
        ("WH", 125.0, 1.373),
        ("WH", 125.09, 1.369),
        ("WH", 130.0, 1.209),
        ("ZH", 120.0, 0.9939),
        ("ZH", 125.0, 0.8839),
        ("ZH", 125.09, 0.8824),
        ("ZH", 130.0, 0.7899),
        ("ggZH", 120.0, 0.1299),
        ("ggZH", 125.0, 0.1227),
        ("ggZH", 125.09, 0.1227),
        ("ggZH", 130.0, 0.1164),
        ("ttH", 120.0, 0.5697),
        ("ttH", 125.0, 0.5071),
        ("ttH", 125.09, 0.5065),
        ("ttH", 130.0, 0.4539),
        ("bbH", 120.0, 0.5534),
        ("bbH", 125.0, 0.4880),
        ("bbH", 125.09, 0.4863),
        ("bbH", 130.0, 0.4304),
        ("tHq", 120.0, 0.08047),
        ("tHq", 125.0, 0.07713),
        ("tHq", 125.09, 0.07714),
        ("tHq", 130.0, 0.07447),
        ("tHW", 120.0, 0.01517),
        ("tHW", 125.0, 0.01517),
        ("tHW", 130.0, 0.01517),
    ];
    for &(prod, mass, expected) in xs_13tev_refs {
        let val = sm_higgs_xs(prod, "13TeV", mass).expect("XS lookup");
        assert_rel_close(val, expected, 1e-3, &format!("XS({prod}, 13TeV, {mass})"));
    }

    // Also verify 7TeV, 8TeV, 14TeV, and 13p6TeV at 125.0 GeV
    assert_rel_close(
        sm_higgs_xs("ggH", "7TeV", 125.0).unwrap(),
        16.85,
        1e-3,
        "ggH 7TeV",
    );
    assert_rel_close(
        sm_higgs_xs("ggH", "8TeV", 125.0).unwrap(),
        21.42,
        1e-3,
        "ggH 8TeV",
    );
    assert_rel_close(
        sm_higgs_xs("ggH", "14TeV", 125.0).unwrap(),
        54.67,
        1e-3,
        "ggH 14TeV",
    );
    let xs13 = sm_higgs_xs("ggH", "13TeV", 125.0).unwrap();
    let xs14 = sm_higgs_xs("ggH", "14TeV", 125.0).unwrap();
    assert_rel_close(
        sm_higgs_xs("ggH", "13p6TeV", 125.0).unwrap(),
        0.4 * xs13 + 0.6 * xs14,
        1e-12,
        "ggH 13.6TeV interpolation",
    );

    // Total width at 125.0 and 125.09 GeV (YR4 BR4.txt: 4.09e-3 GeV / 4.10e-3 GeV)
    assert_rel_close(
        sm_higgs_total_width(125.0).unwrap().0,
        4.090e-3,
        1e-4,
        "Gamma_tot(125.0)",
    );
    assert_rel_close(
        sm_higgs_total_width(125.09).unwrap().0,
        4.100e-3,
        1e-4,
        "Gamma_tot(125.09)",
    );

    // Out-of-domain masses must fail cleanly
    assert!(sm_higgs_br("hgg", 119.9).is_err());
    assert!(sm_higgs_br("hgg", 130.1).is_err());
    assert!(sm_higgs_xs("ggH", "13TeV", f64::NAN).is_err());
}

#[test]
fn phys08_br_closure_smooth_derivatives_and_expr_ad() {
    let all_decays = [
        "hbb", "htt", "hmm", "hcc", "hss", "hgluglu", "hgg", "hzg", "hww", "hzz",
    ];
    let test_masses = [
        120.0, 120.37, 122.5, 125.0, 125.09, 125.38, 127.73, 129.4, 130.0,
    ];

    // 1. Exact closure: sum_d BR_d(MH) == 1.0 and sum_d dBR_d/dMH == 0.0 across [120, 130] GeV
    for &m in &test_masses {
        let mut sum_br = 0.0;
        let mut sum_dbr = 0.0;
        for &d in &all_decays {
            let (v, dv) = sm_higgs_br_and_deriv(d, m).unwrap();
            assert!(v > 0.0 && v < 1.0, "BR({d}, {m}) = {v}");
            assert!(dv.is_finite());
            sum_br += v;
            sum_dbr += dv;
        }
        assert_close(sum_br, 1.0, 1e-12, &format!("sum BR at {m}"));
        assert_close(sum_dbr, 0.0, 1e-12, &format!("sum dBR/dMH at {m}"));
    }

    // 2. Smooth d/dMH derivative vs central finite difference (< 1e-6) AND Expr AD parity (< 1e-12)
    // Verify C^1 continuity across knot 125.09 (cubic Hermite has continuous f' and piecewise-linear f''),
    // plus tight central FD at non-knot interior points (eps=1e-6) and at knot 125.09 (eps=1e-7).
    let interior_masses = [120.37, 123.15, 125.05, 125.38, 127.73, 129.62];
    let eps = 1e-6;
    for &d in &all_decays {
        let expr = sm_higgs_br_expr(d, 0).unwrap();
        let (_, d_left) = sm_higgs_br_and_deriv(d, 125.09 - 1e-9).unwrap();
        let (v_knot, d_knot) = sm_higgs_br_and_deriv(d, 125.09).unwrap();
        let (_, d_right) = sm_higgs_br_and_deriv(d, 125.09 + 1e-9).unwrap();
        assert_close(
            d_left,
            d_knot,
            1e-8,
            &format!("C1 left continuity at 125.09 ({d})"),
        );
        assert_close(
            d_right,
            d_knot,
            1e-8,
            &format!("C1 right continuity at 125.09 ({d})"),
        );
        let fd_knot = (sm_higgs_br(d, 125.09 + 1e-7).unwrap()
            - sm_higgs_br(d, 125.09 - 1e-7).unwrap())
            / (2.0 * 1e-7);
        let knot_scale = d_knot.abs().max(fd_knot.abs()).max(1e-3);
        assert!(
            (d_knot - fd_knot).abs() <= 1e-6 * knot_scale,
            "knot dBR/dMH mismatch for {d} at 125.09: analytic={d_knot:.10e}, fd={fd_knot:.10e}"
        );
        let (ev_k, egrad_k) = expr.eval_grad(&[125.09]);
        assert_close(ev_k, v_knot, 1e-12, &format!("Expr BR({d}, 125.09)"));
        assert_close(
            egrad_k[0],
            d_knot,
            1e-12,
            &format!("Expr dBR/dMH({d}, 125.09)"),
        );
        for &m in &interior_masses {
            let (v, dv) = sm_higgs_br_and_deriv(d, m).unwrap();
            let fd =
                (sm_higgs_br(d, m + eps).unwrap() - sm_higgs_br(d, m - eps).unwrap()) / (2.0 * eps);
            let scale = dv.abs().max(fd.abs()).max(1e-4);
            assert!(
                (dv - fd).abs() <= 1e-6 * scale,
                "dBR/dMH mismatch for {d} at {m}: analytic={dv:.10e}, fd={fd:.10e}"
            );
            let (ev, egrad) = expr.eval_grad(&[m]);
            assert_close(ev, v, 1e-12, &format!("Expr BR({d}, {m})"));
            assert_close(egrad[0], dv, 1e-12, &format!("Expr dBR/dMH({d}, {m})"));
        }
    }

    for &prod in &[
        "ggH", "qqH", "WH", "ZH", "VH", "ggZH", "ttH", "bbH", "tHq", "tHW",
    ] {
        for &energy in &["7TeV", "8TeV", "13TeV", "14TeV", "13p6TeV"] {
            let expr = sm_higgs_xs_expr(prod, energy, 0).unwrap();
            for &m in &[120.37, 125.05, 125.38, 128.4] {
                let (v, dv) = sm_higgs_xs_and_deriv(prod, energy, m).unwrap();
                let fd = (sm_higgs_xs(prod, energy, m + eps).unwrap()
                    - sm_higgs_xs(prod, energy, m - eps).unwrap())
                    / (2.0 * eps);
                let scale = dv.abs().max(fd.abs()).max(1e-6);
                assert!(
                    (dv - fd).abs() <= 1e-6 * scale,
                    "dXS/dMH mismatch for {prod}/{energy} at {m}: analytic={dv:.10e}, fd={fd:.10e}"
                );
                let (ev, egrad) = expr.eval_grad(&[m]);
                assert_rel_close(ev, v, 1e-12, &format!("Expr XS({prod},{energy},{m})"));
                assert_rel_close(
                    egrad[0],
                    dv,
                    1e-10,
                    &format!("Expr dXS/dMH({prod},{energy},{m})"),
                );
            }
        }
    }

    // Total width smooth derivative check
    for &m in &interior_masses {
        let (_, dw) = sm_higgs_total_width(m).unwrap();
        let fd = (sm_higgs_total_width(m + eps).unwrap().0
            - sm_higgs_total_width(m - eps).unwrap().0)
            / (2.0 * eps);
        assert_rel_close(dw, fd, 1e-6, &format!("dGamma_tot/dMH at {m}"));
    }
}

// ===========================================================================
// 2. PHYS-05: YR4 BRU Partial-Width Uncertainty Nuisances
// ===========================================================================

const CARD_ALL_10_DECAYS: &str = "\
imax 10
jmax *
kmax 1
bin          c_bb   c_tt   c_mm   c_cc   c_ss   c_gl   c_gg   c_zg   c_ww   c_zz
observation  140    130    120    115    110    125    135    112    145    150
bin          c_bb     c_bb  c_tt     c_tt  c_mm     c_mm  c_cc     c_cc  c_ss     c_ss  c_gl         c_gl  c_gg     c_gg  c_zg     c_zg  c_ww     c_ww  c_zz     c_zz
process      ggH_hbb  bkg   ggH_htt  bkg   ggH_hmm  bkg   ggH_hcc  bkg   ggH_hss  bkg   ggH_hgluglu  bkg   ggH_hgg  bkg   ggH_hzg  bkg   ggH_hww  bkg   ggH_hzz  bkg
process      0        1     0        1     0        1     0        1     0        1     0            1     0        1     0        1     0        1     0        1
rate         40       100   30       100   20       100   15       100   10       100   25           100   35       100   12       100   45       100   50       100
lumi   lnN   1.02     -     1.02     -     1.02     -     1.02     -     1.02     -     1.02         -     1.02     -     1.02     -     1.02     -     1.02     -
";

#[test]
fn phys05_bru_nuisances_preserve_br_sum_and_match_exact_yr4_shifts() {
    let mut m = model_from_card(CARD_ALL_10_DECAYS);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new("LHCHCGModels:K3", vec!["BRU=1".into()]).with_mass(125.09),
    )
    .expect("K3 with BRU=1");
    assert_eq!(summary.pois, vec!["kappa_V", "kappa_F"]);

    // Verify all 6 THU + 4 parametric BRU nuisances exist and are Gaussian-constrained
    for &(thu, _) in YR4_BRU_THU_GROUPS {
        let idx = m.index(thu).unwrap();
        assert!(
            m.is_constrained(idx),
            "{thu} must have a Gaussian constraint"
        );
        assert!(!m.constant.contains(&idx), "{thu} must float");
    }
    for &p in YR4_BRU_PARAM_NAMES {
        let idx = m.index(p).unwrap();
        assert!(m.is_constrained(idx), "{p} must have a Gaussian constraint");
        assert!(!m.constant.contains(&idx), "{p} must float");
    }

    let chan_dec = [
        ("c_bb", "ggH_hbb", "hbb"),
        ("c_tt", "ggH_htt", "htt"),
        ("c_mm", "ggH_hmm", "hmm"),
        ("c_cc", "ggH_hcc", "hcc"),
        ("c_ss", "ggH_hss", "hss"),
        ("c_gl", "ggH_hgluglu", "hgluglu"),
        ("c_gg", "ggH_hgg", "hgg"),
        ("c_zg", "ggH_hzg", "hzg"),
        ("c_ww", "ggH_hww", "hww"),
        ("c_zz", "ggH_hzz", "hzz"),
    ];

    // SM point: every scale == 1.0
    let mut p0 = m.initial.clone();
    for &(ch, proc_n, _) in &chan_dec {
        assert_close(cell_scale_of(&m, &p0, ch, proc_n), 1.0, 1e-12, proc_n);
    }

    // Shift every single THU and parametric nuisance by +1 sigma and -1 sigma:
    // 1. sum_d BR_d^{SM} * BRscal_d == 1.0 identically (exact total-width closure!)
    // 2. Target partial width shifts by exp(±w), shifting other decays oppositely via Gamma_H!
    let expected_shifts: &[(&str, &[(&str, f64)])] = &[
        ("HiggsDecayWidthTHU_hvv", &[("hww", 0.005), ("hzz", 0.005)]),
        ("HiggsDecayWidthTHU_hqq", &[("hbb", 0.005), ("hcc", 0.005)]),
        ("HiggsDecayWidthTHU_hll", &[("htt", 0.005), ("hmm", 0.005)]),
        ("HiggsDecayWidthTHU_hgg", &[("hgg", 0.010)]),
        ("HiggsDecayWidthTHU_hzg", &[("hzg", 0.050)]),
        ("HiggsDecayWidthTHU_hgluglu", &[("hgluglu", 0.032)]),
        (
            "param_alphaS",
            &[("hbb", -0.014), ("hcc", -0.019), ("hgluglu", 0.030)],
        ),
        ("param_mB", &[("hbb", 0.017)]),
        ("param_mC", &[("hcc", 0.053)]),
        ("param_mt", &[("hgluglu", -0.001)]),
    ];

    for &(nuis_name, affected) in expected_shifts {
        for &sigma in &[-1.0, 1.0] {
            let mut p = p0.clone();
            p[m.index(nuis_name).unwrap()] = sigma;

            // Compute exact expected total width factor Gamma_H / Gamma_H^SM
            let mut gamma_tot_ratio = 0.0;
            for &(_, _, dec) in &chan_dec {
                let br_sm = sm_higgs_br(dec, 125.09).unwrap();
                let w = affected
                    .iter()
                    .find(|&&(d, _)| d == dec)
                    .map(|&(_, w)| w)
                    .unwrap_or(0.0);
                gamma_tot_ratio += br_sm * (w * sigma).exp();
            }

            // Check every single decay's yield scale AND BR closure sum == 1.0
            let mut br_sum = 0.0;
            for &(ch, proc_n, dec) in &chan_dec {
                let br_sm = sm_higgs_br(dec, 125.09).unwrap();
                let w = affected
                    .iter()
                    .find(|&&(d, _)| d == dec)
                    .map(|&(_, w)| w)
                    .unwrap_or(0.0);
                let expected_scale = (w * sigma).exp() / gamma_tot_ratio;
                let actual_scale = cell_scale_of(&m, &p, ch, proc_n);
                assert_close(
                    actual_scale,
                    expected_scale,
                    1e-12,
                    &format!("{nuis_name}={sigma:+} -> {dec}"),
                );
                br_sum += br_sm * actual_scale;
            }
            assert_close(
                br_sum,
                1.0,
                1e-12,
                &format!("BR closure at {nuis_name}={sigma:+}"),
            );
        }
    }

    // Verify analytic gradients w.r.t. kappa_V, kappa_F, AND all 10 BRU nuisances at off-SM point
    p0[m.index("kappa_V").unwrap()] = 1.12;
    p0[m.index("kappa_F").unwrap()] = 0.91;
    p0[m.index("HiggsDecayWidthTHU_hqq").unwrap()] = 0.6;
    p0[m.index("HiggsDecayWidthTHU_hgg").unwrap()] = -0.4;
    p0[m.index("param_alphaS").unwrap()] = 0.35;
    p0[m.index("param_mB").unwrap()] = -0.25;
    assert_analytic_grad_matches_fd(&m, &p0, 1e-6, 1e-7);
}

#[test]
fn phys05_bru_auto_activates_from_card_aliases_and_broadens_fit_uncertainty() {
    // Card declaring BRU nuisance using alias `HiggsDecayWidth_mb` and `HiggsDecayWidthTHU_hgg`
    let card_with_bru = "\
imax 3
jmax *
kmax *
bin          ch_gg    ch_zz    ch_bb
observation  1000     1000     1000
bin          ch_gg    ch_gg    ch_zz    ch_zz    ch_bb    ch_bb
process      ggH_hgg  bkg      qqH_hzz  bkg      WH_hbb   bkg
process      0        1        0        1        0        1
rate         900      100      900      100      900      100
lumi   lnN   1.01     -        1.01     -        1.01     -
HiggsDecayWidth_mb     param 0.0 1.0
HiggsDecayWidthTHU_hgg param 0.0 1.0
";
    let mut m_auto = model_from_card(card_with_bru);
    apply_physics_model(
        &mut m_auto,
        &PhysicsModelSpec::new("cVcF", vec![]).with_mass(125.09),
    )
    .expect("cVcF auto-BRU");
    // Must reuse card's `HiggsDecayWidth_mb` rather than duplicating `param_mB`
    assert!(m_auto.names.iter().any(|n| n == "HiggsDecayWidth_mb"));
    assert!(!m_auto.names.iter().any(|n| n == "param_mB"));
    // Shifting HiggsDecayWidth_mb by +1 sigma must visibly shift WH_hbb scale!
    let mut p = m_auto.initial.clone();
    p[m_auto.index("HiggsDecayWidth_mb").unwrap()] = 1.0;
    let s_bb = cell_scale_of(&m_auto, &p, "ch_bb", "WH_hbb");
    assert!(
        (s_bb - 1.0).abs() > 5e-3,
        "auto-enabled BRU must propagate card alias HiggsDecayWidth_mb into WH_hbb: got {s_bb}"
    );

    // Compare fitted kappa_V uncertainty with BRU=0 vs BRU=1 on high-stat card
    let card_clean = "\
imax 3
jmax *
kmax 0
bin          ch_gg     ch_zz     ch_bb
observation  50000     50000     50000
bin          ch_gg     ch_gg     ch_zz     ch_zz     ch_bb     ch_bb
process      ggH_hgg   bkg       qqH_hzz   bkg       WH_hbb    bkg
process      0         1         0         1         0         1
rate         49000     1000      49000     1000      49000     1000
";
    let mut m0 = model_from_card(card_clean);
    apply_physics_model(
        &mut m0,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=0".into()]),
    )
    .unwrap();
    let mut m1 = model_from_card(card_clean);
    apply_physics_model(
        &mut m1,
        &PhysicsModelSpec::new("cVcF", vec!["BRU=1".into()]),
    )
    .unwrap();

    let f0 = fit(&m0, &[], None, &hep_combine::quiet).unwrap();
    let f1 = fit(&m1, &[], None, &hep_combine::quiet).unwrap();
    assert!(f0.converged && f1.converged);
    let err_kv_0 = f0.errors[0];
    let err_kv_1 = f1.errors[0];
    assert!(
        err_kv_1 > err_kv_0,
        "BRU=1 should enlarge fitted kappa_V uncertainty: err(BRU=1)={err_kv_1:.6} vs err(BRU=0)={err_kv_0:.6}"
    );
}

#[test]
fn phys08_floating_mh_in_kappa_models_has_exact_nonzero_gradient() {
    let card = "\
imax 2
jmax *
kmax 0
bin          ch_bb    ch_zz
observation  140      130
bin          ch_bb    ch_bb    ch_zz    ch_zz
process      ggH_hbb  bkg      qqH_hzz  bkg
process      0        1        0        1
rate         40       100      30       100
";
    let mut m = model_from_card(card);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "cVcF",
            vec!["higgsMassRange=120,130".into(), "BRU=0".into()],
        ),
    )
    .unwrap();
    assert_eq!(summary.pois, vec!["kappa_V", "kappa_F", "MH"]);
    // At off-SM kappa_V != kappa_F, total width kappa_H2 depends smoothly on MH via YR4 BR splines!
    let mut p = m.initial.clone();
    p[m.index("kappa_V").unwrap()] = 1.25;
    p[m.index("kappa_F").unwrap()] = 0.80;
    p[m.index("MH").unwrap()] = 125.38;
    let (_, grad) = m.nll_and_grad(&p);
    let d_mh = grad[m.index("MH").unwrap()];
    assert!(
        d_mh.abs() > 1e-4,
        "floating MH in cVcF must have non-zero dNLL/dMH when kappa_V != kappa_F, got {d_mh}"
    );
    assert_analytic_grad_matches_fd(&m, &p, 1e-5, 1e-7);
}

// ===========================================================================
// 3. PHYS-27: Priority Missing Combine Physics Models
// ===========================================================================

const CARD_HIGGS_MULTI: &str = "\
imax 4
jmax *
kmax 1
bin          c1       c2       c3       c4
observation  160      155      145      150
bin          c1       c1       c1       c2       c2       c2       c3       c3       c3       c4       c4       c4
process      ggH_hgg  qqH_hgg  bkg      ggH_hzz  qqH_hzz  bkg      WH_hbb   ZH_hbb   bkg      ttH_htt  ggH_hww  bkg
process      -1       0        1        -1       0        1        -1       0        1        -1       0        1
rate         40       20       100      35       20       100      25       20       100      20       30       100
lumi   lnN   1.02     1.02     -        1.02     1.02     -        1.02     1.02     -        1.02     1.02     -
";

#[test]
fn phys27_floating_higgs_mass_standard_and_xsbr_scaling() {
    // 1. Standard Combine FloatingHiggsMass modes: poi, nuisance, fixed,<val>
    let mut m_poi = model_from_card(CARD_HIGGS_MULTI);
    let s_poi = apply_physics_model(
        &mut m_poi,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.PhysicsModel:floatingHiggsMass",
            vec![
                "higgsMassRange=122,128".into(),
                "signalStrengthMode=poi".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(s_poi.pois, vec!["r", "MH"]);
    assert_eq!(m_poi.bounds[m_poi.index("MH").unwrap()], (122.0, 128.0));

    let mut m_fix = model_from_card(CARD_HIGGS_MULTI);
    let s_fix = apply_physics_model(
        &mut m_fix,
        &PhysicsModelSpec::new(
            "PhysicsModel:floatingHiggsMass",
            vec!["signalStrengthMode=fixed,1.5".into()],
        ),
    )
    .unwrap();
    assert_eq!(s_fix.pois, vec!["MH"]);
    assert!(m_fix.constant.contains(&m_fix.index("r").unwrap()));
    assert_close(
        cell_scale_of(&m_fix, &m_fix.initial, "c1", "ggH_hgg"),
        1.5,
        1e-12,
        "fixed r=1.5",
    );

    // 2. Smooth YR4 mass-dependent XS*BR scaling (`scaleXSBR=1`)
    let card_mass = "\
imax 2
jmax *
kmax 0
bin          c_bb     c_zz
observation  500      500
bin          c_bb     c_bb     c_zz     c_zz
process      ggH_hbb  bkg      qqH_hzz  bkg
process      0        1        0        1
rate         400      100      400      100
";
    let mut m = model_from_card(card_mass);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "PhysicsModel:floatingHiggsMass",
            vec![
                "scaleXSBR=1".into(),
                "higgsMassRange=120,130".into(),
                "energy=13TeV".into(),
            ],
        )
        .with_mass(125.09),
    )
    .unwrap();
    assert_eq!(summary.pois, vec!["r", "MH"]);

    // SM reference point (r=1, MH=125.09): scaling == 1.0 identically
    assert_close(
        cell_scale_of(&m, &m.initial, "c_bb", "ggH_hbb"),
        1.0,
        1e-12,
        "SM ggH_hbb",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "c_zz", "qqH_hzz"),
        1.0,
        1e-12,
        "SM qqH_hzz",
    );

    // Off-reference point (r=1.18, MH=127.40): exact XS(MH)/XS(125.09) * BR(MH)/BR(125.09)
    let mut p = m.initial.clone();
    p[m.index("r").unwrap()] = 1.18;
    p[m.index("MH").unwrap()] = 127.40;
    let exp_bb = 1.18
        * (sm_higgs_xs("ggH", "13TeV", 127.40).unwrap()
            / sm_higgs_xs("ggH", "13TeV", 125.09).unwrap())
        * (sm_higgs_br("hbb", 127.40).unwrap() / sm_higgs_br("hbb", 125.09).unwrap());
    let exp_zz = 1.18
        * (sm_higgs_xs("qqH", "13TeV", 127.40).unwrap()
            / sm_higgs_xs("qqH", "13TeV", 125.09).unwrap())
        * (sm_higgs_br("hzz", 127.40).unwrap() / sm_higgs_br("hzz", 125.09).unwrap());
    assert_close(
        cell_scale_of(&m, &p, "c_bb", "ggH_hbb"),
        exp_bb,
        1e-10,
        "off-ref ggH_hbb",
    );
    assert_close(
        cell_scale_of(&m, &p, "c_zz", "qqH_hzz"),
        exp_zz,
        1e-10,
        "off-ref qqH_hzz",
    );
    assert_analytic_grad_matches_fd(&m, &p, 1e-5, 1e-7);

    // End-to-end Asimov fit recovers injected (r=1.18, MH=127.40) because H->bb drops & H->ZZ rises with MH!
    let fit_res = fit_asimov_at(&m, &p);
    assert_close(
        fit_res.point[m.index("r").unwrap()],
        1.18,
        1e-4,
        "recovered r",
    );
    assert_close(
        fit_res.point[m.index("MH").unwrap()],
        127.40,
        1e-3,
        "recovered MH",
    );
}

#[test]
fn phys27_floating_br_and_floating_xsbr_higgs() {
    // 1. floatingBRHiggs with `map=` remapping
    let mut m_br = model_from_card(CARD_HIGGS_MULTI);
    let s_br = apply_physics_model(
        &mut m_br,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.PhysicsModel:floatingBRHiggs",
            vec!["map=htt:hbb".into(), "map=hww:1".into()],
        ),
    )
    .unwrap();
    assert_eq!(s_br.pois, vec!["r_hbb", "r_hgg", "r_hzz"]);
    let mut p_br = m_br.initial.clone();
    p_br[m_br.index("r_hgg").unwrap()] = 1.3;
    p_br[m_br.index("r_hzz").unwrap()] = 0.85;
    p_br[m_br.index("r_hbb").unwrap()] = 1.15;
    assert_close(
        cell_scale_of(&m_br, &p_br, "c1", "ggH_hgg"),
        1.3,
        1e-12,
        "ggH_hgg",
    );
    assert_close(
        cell_scale_of(&m_br, &p_br, "c1", "qqH_hgg"),
        1.3,
        1e-12,
        "qqH_hgg",
    );
    assert_close(
        cell_scale_of(&m_br, &p_br, "c2", "ggH_hzz"),
        0.85,
        1e-12,
        "ggH_hzz",
    );
    assert_close(
        cell_scale_of(&m_br, &p_br, "c4", "ttH_htt"),
        1.15,
        1e-12,
        "htt mapped to hbb",
    );
    assert_close(
        cell_scale_of(&m_br, &p_br, "c4", "ggH_hww"),
        1.0,
        1e-12,
        "hww mapped to 1",
    );
    assert_analytic_grad_matches_fd(&m_br, &p_br, 1e-6, 1e-7);

    let fit_br = fit_asimov_at(&m_br, &p_br);
    assert_close(
        fit_br.point[m_br.index("r_hgg").unwrap()],
        1.3,
        1e-4,
        "fit r_hgg",
    );
    assert_close(
        fit_br.point[m_br.index("r_hzz").unwrap()],
        0.85,
        1e-4,
        "fit r_hzz",
    );
    assert_close(
        fit_br.point[m_br.index("r_hbb").unwrap()],
        1.15,
        1e-4,
        "fit r_hbb",
    );

    // 2. floatingXSBRHiggs (merged VH default & splitVH=1)
    let card_xsbr = "\
imax 4
jmax *
kmax 0
bin          c1       c2       c3       c4
observation  140      130      135      125
bin          c1       c1       c2       c2       c3       c3       c4       c4
process      ggH_hgg  bkg      qqH_hzz  bkg      WH_hbb   bkg      ZH_hbb   bkg
process      0        1        0        1        0        1        0        1
rate         40       100      30       100      35       100      25       100
";
    let mut m_xsbr = model_from_card(card_xsbr);
    let s_xsbr = apply_physics_model(
        &mut m_xsbr,
        &PhysicsModelSpec::new("PhysicsModel:floatingXSBRHiggs", vec![]),
    )
    .unwrap();
    assert_eq!(s_xsbr.pois, vec!["r_ggH_hgg", "r_qqH_hzz", "r_VH_hbb"]);

    let mut p_x = m_xsbr.initial.clone();
    p_x[m_xsbr.index("r_ggH_hgg").unwrap()] = 1.25;
    p_x[m_xsbr.index("r_qqH_hzz").unwrap()] = 0.75;
    p_x[m_xsbr.index("r_VH_hbb").unwrap()] = 1.40;
    assert_close(
        cell_scale_of(&m_xsbr, &p_x, "c3", "WH_hbb"),
        1.40,
        1e-12,
        "WH -> r_VH_hbb",
    );
    assert_close(
        cell_scale_of(&m_xsbr, &p_x, "c4", "ZH_hbb"),
        1.40,
        1e-12,
        "ZH -> r_VH_hbb",
    );
    assert_analytic_grad_matches_fd(&m_xsbr, &p_x, 1e-6, 1e-7);

    let fit_x = fit_asimov_at(&m_xsbr, &p_x);
    assert_close(
        fit_x.point[m_xsbr.index("r_ggH_hgg").unwrap()],
        1.25,
        1e-4,
        "fit r_ggH_hgg",
    );
    assert_close(
        fit_x.point[m_xsbr.index("r_qqH_hzz").unwrap()],
        0.75,
        1e-4,
        "fit r_qqH_hzz",
    );
    assert_close(
        fit_x.point[m_xsbr.index("r_VH_hbb").unwrap()],
        1.40,
        1e-4,
        "fit r_VH_hbb",
    );

    let mut m_split = model_from_card(card_xsbr);
    let s_split = apply_physics_model(
        &mut m_split,
        &PhysicsModelSpec::new("floatingXSBRHiggs", vec!["splitVH=1".into()]),
    )
    .unwrap();
    assert_eq!(
        s_split.pois,
        vec!["r_ggH_hgg", "r_qqH_hzz", "r_WH_hbb", "r_ZH_hbb"]
    );
}

#[test]
fn phys27_double_ratio_ratio_br_sm_rvf_and_theta_vf() {
    let card_2x2 = "\
imax 4
jmax *
kmax 0
bin          f_gg     v_gg     f_zz     v_zz
observation  140      130      150      125
bin          f_gg     f_gg     v_gg     v_gg     f_zz     f_zz     v_zz     v_zz
process      ggH_hgg  bkg      qqH_hgg  bkg      ggH_hzz  bkg      qqH_hzz  bkg
process      0        1        0        1        0        1        0        1
rate         40       100      30       100      50       100      25       100
";

    // 1. doubleRatioHiggs / doublesRatioHiggs alias
    let mut m_dr = model_from_card(card_2x2);
    let s_dr = apply_physics_model(
        &mut m_dr,
        &PhysicsModelSpec::new(
            "PhysicsModel:doublesRatioHiggs",
            vec!["modes=hgg,hzz".into()],
        ),
    )
    .unwrap();
    assert_eq!(s_dr.pois, vec!["rho", "Rvf", "rf_hgg"]);
    assert_close(
        cell_scale_of(&m_dr, &m_dr.initial, "v_zz", "qqH_hzz"),
        1.0,
        1e-12,
        "SM dr",
    );

    let mut p_dr = m_dr.initial.clone();
    p_dr[m_dr.index("rho").unwrap()] = 1.35;
    p_dr[m_dr.index("Rvf").unwrap()] = 0.80;
    p_dr[m_dr.index("rf_hgg").unwrap()] = 1.20;
    assert_close(
        cell_scale_of(&m_dr, &p_dr, "f_gg", "ggH_hgg"),
        1.20,
        1e-12,
        "rf_hgg",
    );
    assert_close(
        cell_scale_of(&m_dr, &p_dr, "v_gg", "qqH_hgg"),
        0.80 * 1.20,
        1e-12,
        "rv_hgg",
    );
    assert_close(
        cell_scale_of(&m_dr, &p_dr, "f_zz", "ggH_hzz"),
        1.35 * 1.20,
        1e-12,
        "rf_hzz",
    );
    assert_close(
        cell_scale_of(&m_dr, &p_dr, "v_zz", "qqH_hzz"),
        0.80 * 1.35 * 1.20,
        1e-12,
        "rv_hzz",
    );
    assert_analytic_grad_matches_fd(&m_dr, &p_dr, 1e-6, 1e-7);
    let fit_dr = fit_asimov_at(&m_dr, &p_dr);
    assert_close(
        fit_dr.point[m_dr.index("rho").unwrap()],
        1.35,
        1e-4,
        "fit rho",
    );
    assert_close(
        fit_dr.point[m_dr.index("Rvf").unwrap()],
        0.80,
        1e-4,
        "fit Rvf",
    );
    assert_close(
        fit_dr.point[m_dr.index("rf_hgg").unwrap()],
        1.20,
        1e-4,
        "fit rf_hgg",
    );

    // 2. ratioBRSMHiggs
    let mut m_rb = model_from_card(card_2x2);
    let s_rb = apply_physics_model(
        &mut m_rb,
        &PhysicsModelSpec::new(
            "PhysicsModel:ratioBRSMHiggs",
            vec!["denominator=hzz".into()],
        ),
    )
    .unwrap();
    assert_eq!(s_rb.pois, vec!["r_hgg_hzz"]);
    let mut p_rb = m_rb.initial.clone();
    p_rb[m_rb.index("r_hgg_hzz").unwrap()] = 1.45;
    p_rb[m_rb.index("r_VF").unwrap()] = 0.90;
    p_rb[m_rb.index("r_F_hzz").unwrap()] = 1.10;
    assert_close(
        cell_scale_of(&m_rb, &p_rb, "f_zz", "ggH_hzz"),
        1.10,
        1e-12,
        "r_F_hzz",
    );
    assert_close(
        cell_scale_of(&m_rb, &p_rb, "v_zz", "qqH_hzz"),
        0.90 * 1.10,
        1e-12,
        "r_V_hzz",
    );
    assert_close(
        cell_scale_of(&m_rb, &p_rb, "f_gg", "ggH_hgg"),
        1.10 * 1.45,
        1e-12,
        "r_F_hgg",
    );
    assert_close(
        cell_scale_of(&m_rb, &p_rb, "v_gg", "qqH_hgg"),
        0.90 * 1.10 * 1.45,
        1e-12,
        "r_V_hgg",
    );
    assert_analytic_grad_matches_fd(&m_rb, &p_rb, 1e-6, 1e-7);
    let fit_rb = fit_asimov_at(&m_rb, &p_rb);
    assert_close(
        fit_rb.point[m_rb.index("r_hgg_hzz").unwrap()],
        1.45,
        1e-4,
        "fit r_hgg_hzz",
    );

    // 3. rVFBRHiggs & thetaVFBRHiggs
    let mut m_rvf = model_from_card(card_2x2);
    let s_rvf = apply_physics_model(
        &mut m_rvf,
        &PhysicsModelSpec::new("PhysicsModel:rVFBRHiggs", vec![]),
    )
    .unwrap();
    assert_eq!(s_rvf.pois, vec!["Rvf", "r_hgg", "r_hzz"]);
    let mut p_rvf = m_rvf.initial.clone();
    p_rvf[m_rvf.index("Rvf").unwrap()] = 1.25;
    p_rvf[m_rvf.index("r_hgg").unwrap()] = 0.90;
    p_rvf[m_rvf.index("r_hzz").unwrap()] = 1.15;
    assert_close(
        cell_scale_of(&m_rvf, &p_rvf, "v_gg", "qqH_hgg"),
        1.25 * 0.90,
        1e-12,
        "rv_hgg",
    );
    assert_analytic_grad_matches_fd(&m_rvf, &p_rvf, 1e-6, 1e-7);
    let fit_rvf = fit_asimov_at(&m_rvf, &p_rvf);
    assert_close(
        fit_rvf.point[m_rvf.index("Rvf").unwrap()],
        1.25,
        1e-4,
        "fit Rvf",
    );

    let mut m_th = model_from_card(card_2x2);
    let s_th = apply_physics_model(
        &mut m_th,
        &PhysicsModelSpec::new("PhysicsModel:thetaVFBRHiggs", vec![]),
    )
    .unwrap();
    assert_eq!(s_th.pois, vec!["thetaVF", "r_hgg", "r_hzz"]);
    let mut p_th = m_th.initial.clone();
    let th = 0.62;
    p_th[m_th.index("thetaVF").unwrap()] = th;
    p_th[m_th.index("r_hgg").unwrap()] = 1.4;
    p_th[m_th.index("r_hzz").unwrap()] = 1.2;
    assert_close(
        cell_scale_of(&m_th, &p_th, "f_gg", "ggH_hgg"),
        th.cos() * 1.4,
        1e-12,
        "rf_th",
    );
    assert_close(
        cell_scale_of(&m_th, &p_th, "v_zz", "qqH_hzz"),
        th.sin() * 1.2,
        1e-12,
        "rv_th",
    );
    assert_analytic_grad_matches_fd(&m_th, &p_th, 1e-6, 1e-7);
}

#[test]
fn phys27_lhchcg_l1_lambdas_with_and_without_bru() {
    let card_l1 = "\
imax 7
jmax *
kmax 0
bin          c1       c2       c3       c4       c5       c6       c7
observation  140      135      130      125      145      130      120
bin          c1       c1       c2       c2       c3       c3       c4       c4       c5       c5       c6       c6       c7       c7
process      ggH_hzz  bkg      ggH_hww  bkg      ggH_hgg  bkg      ggH_hbb  bkg      ggH_htt  bkg      ZH_hzz   bkg      ttH_hzz  bkg
process      0        1        0        1        0        1        0        1        0        1        0        1        0        1
rate         40       100      35       100      30       100      25       100      45       100      30       100      20       100
";
    let mut m = model_from_card(card_l1);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.LHCHCGModels:L1",
            vec!["BRU=1".into()],
        )
        .with_mass(125.09),
    )
    .unwrap();
    assert_eq!(
        summary.pois,
        vec![
            "lambda_WZ",
            "lambda_Zg",
            "lambda_bZ",
            "lambda_gamZ",
            "lambda_tauZ",
            "lambda_tg",
            "kappa_gZ"
        ]
    );
    // SM point == 1.0
    for (ch, p) in [
        ("c1", "ggH_hzz"),
        ("c2", "ggH_hww"),
        ("c3", "ggH_hgg"),
        ("c6", "ZH_hzz"),
        ("c7", "ttH_hzz"),
    ] {
        assert_close(cell_scale_of(&m, &m.initial, ch, p), 1.0, 1e-12, p);
    }

    // Exact off-SM check matching Combine LHCHCGModels.py:664-720
    let mut p = m.initial.clone();
    p[m.index("kappa_gZ").unwrap()] = 1.15;
    p[m.index("lambda_WZ").unwrap()] = 0.92;
    p[m.index("lambda_Zg").unwrap()] = 1.08;
    p[m.index("lambda_bZ").unwrap()] = 0.88;
    p[m.index("lambda_gamZ").unwrap()] = 1.05;
    p[m.index("lambda_tauZ").unwrap()] = 0.95;
    p[m.index("lambda_tg").unwrap()] = 1.12;
    p[m.index("HiggsDecayWidthTHU_hgg").unwrap()] = 0.7;
    p[m.index("HiggsDecayWidthTHU_hvv").unwrap()] = -0.5;

    let u_hgg = (0.010 * 0.7_f64).exp();
    let u_hzz = (0.005 * -0.5_f64).exp();
    assert_close(
        cell_scale_of(&m, &p, "c1", "ggH_hzz"),
        1.15_f64.powi(2) * u_hzz,
        1e-10,
        "L1 ggH_hzz",
    );
    assert_close(
        cell_scale_of(&m, &p, "c3", "ggH_hgg"),
        1.15_f64.powi(2) * 1.05_f64.powi(2) * (u_hgg / u_hzz),
        1e-10,
        "L1 ggH_hgg",
    );
    assert_close(
        cell_scale_of(&m, &p, "c6", "ZH_hzz"),
        1.15_f64.powi(2) * 1.08_f64.powi(2) * u_hzz,
        1e-10,
        "L1 ZH_hzz",
    );
    assert_close(
        cell_scale_of(&m, &p, "c7", "ttH_hzz"),
        1.15_f64.powi(2) * 1.12_f64.powi(2) * u_hzz,
        1e-10,
        "L1 ttH_hzz",
    );
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-7);

    // Asimov fit without BRU recovers all 7 lambda/kappa POIs exactly!
    let mut m_nobru = model_from_card(card_l1);
    apply_physics_model(
        &mut m_nobru,
        &PhysicsModelSpec::new("LHCHCGModels:L1", vec!["BRU=0".into()]),
    )
    .unwrap();
    let mut inj = m_nobru.initial.clone();
    inj[m_nobru.index("kappa_gZ").unwrap()] = 1.10;
    inj[m_nobru.index("lambda_WZ").unwrap()] = 0.90;
    inj[m_nobru.index("lambda_Zg").unwrap()] = 1.15;
    inj[m_nobru.index("lambda_bZ").unwrap()] = 0.85;
    inj[m_nobru.index("lambda_gamZ").unwrap()] = 1.20;
    inj[m_nobru.index("lambda_tauZ").unwrap()] = 0.95;
    inj[m_nobru.index("lambda_tg").unwrap()] = 1.05;
    let res = fit_asimov_at(&m_nobru, &inj);
    for (name, target) in [
        ("kappa_gZ", 1.10),
        ("lambda_WZ", 0.90),
        ("lambda_Zg", 1.15),
        ("lambda_bZ", 0.85),
        ("lambda_gamZ", 1.20),
        ("lambda_tauZ", 0.95),
        ("lambda_tg", 1.05),
    ] {
        assert_close(res.point[m_nobru.index(name).unwrap()], target, 1e-4, name);
    }
}

#[test]
fn phys27_stxs_stage0_and_stage1_2_models() {
    // 1. Per-production-mode Stage-0 convenience model (`STXSModels:stage0PerProc`):
    //    r_ggH, r_qqH, r_VH, r_ttH, r_bbH, r_tH
    let card_s0 = "\
imax 6
jmax *
kmax 0
bin          b1       b2       b3       b4       b5       b6
observation  140      130      150      125      120      135
bin          b1       b1       b2       b2       b3       b3       b3       b4       b4       b5       b5       b6       b6       b6
process      ggH_hgg  bkg      qqH_hgg  bkg      WH_lep_hbb ZH_lep_hbb bkg  ttH_hgg  bkg      bbH_hbb  bkg      tHq_hgg  tHW_hgg  bkg
process      0        1        0        1        -1       0        1        0        1        0        1        -1       0        1
rate         40       100      30       100      25       25       100      25       100      20       100      20       15       100
";
    let mut m0 = model_from_card(card_s0);
    let s0 = apply_physics_model(
        &mut m0,
        &PhysicsModelSpec::new("STXSModels:stage0PerProc", vec![]),
    )
    .unwrap();
    assert_eq!(
        s0.pois,
        vec!["r_ggH", "r_qqH", "r_VH", "r_ttH", "r_bbH", "r_tH"]
    );
    let mut p0 = m0.initial.clone();
    p0[m0.index("r_ggH").unwrap()] = 1.10;
    p0[m0.index("r_qqH").unwrap()] = 0.90;
    p0[m0.index("r_VH").unwrap()] = 1.25;
    p0[m0.index("r_ttH").unwrap()] = 0.85;
    p0[m0.index("r_bbH").unwrap()] = 1.40;
    p0[m0.index("r_tH").unwrap()] = 1.30;
    assert_close(
        cell_scale_of(&m0, &p0, "b3", "WH_lep_hbb"),
        1.25,
        1e-12,
        "WH -> r_VH",
    );
    assert_close(
        cell_scale_of(&m0, &p0, "b3", "ZH_lep_hbb"),
        1.25,
        1e-12,
        "ZH -> r_VH",
    );
    assert_close(
        cell_scale_of(&m0, &p0, "b6", "tHq_hgg"),
        1.30,
        1e-12,
        "tHq -> r_tH",
    );
    assert_close(
        cell_scale_of(&m0, &p0, "b6", "tHW_hgg"),
        1.30,
        1e-12,
        "tHW -> r_tH",
    );
    assert_analytic_grad_matches_fd(&m0, &p0, 1e-6, 1e-7);

    let fit0 = fit_asimov_at(&m0, &p0);
    for (name, val) in [
        ("r_ggH", 1.10),
        ("r_qqH", 0.90),
        ("r_VH", 1.25),
        ("r_ttH", 0.85),
        ("r_bbH", 1.40),
        ("r_tH", 1.30),
    ] {
        assert_close(fit0.point[m0.index(name).unwrap()], val, 1e-4, name);
    }

    // 1b. Combine's official `STXSModels:stage0` (`StageZero(denominator="WW")`, REV-29)
    let mut m0_comb = model_from_card(card_s0);
    let s0_comb = apply_physics_model(
        &mut m0_comb,
        &PhysicsModelSpec::new("HiggsAnalysis.CombinedLimit.STXSModels:stage0", vec![]),
    )
    .unwrap();
    assert_eq!(
        s0_comb.pois,
        vec![
            "mu_XS_ggH_x_BR_WW",
            "mu_BR_gamgam_r_BR_WW",
            "mu_XS_qqH_x_BR_WW",
            "mu_XS_QQ2HLNU_x_BR_WW",
            "mu_BR_bb_r_BR_WW",
            "mu_XS_QQ2HLL_x_BR_WW",
            "mu_XS_ttH_x_BR_WW",
        ]
    );
    let mut p0_comb = m0_comb.initial.clone();
    p0_comb[m0_comb.index("mu_XS_ggH_x_BR_WW").unwrap()] = 1.2;
    p0_comb[m0_comb.index("mu_BR_gamgam_r_BR_WW").unwrap()] = 0.9;
    p0_comb[m0_comb.index("mu_BR_bb_r_BR_WW").unwrap()] = 1.1;
    assert_close(
        cell_scale_of(&m0_comb, &p0_comb, "b1", "ggH_hgg"),
        1.2 * 0.9,
        1e-12,
        "stage0 WW ratio ggH_hgg",
    );
    assert_close(
        cell_scale_of(&m0_comb, &p0_comb, "b5", "bbH_hbb"),
        1.2 * 1.1,
        1e-12,
        "stage0 WW ratio bbH_hbb (grouped into ggH)",
    );
    assert_analytic_grad_matches_fd(&m0_comb, &p0_comb, 1e-6, 1e-7);

    // 2. Combine StageZero ratio mode (`STXSModels:stage0ZZ`)
    let card_s0zz = "\
imax 3
jmax *
kmax 0
bin          c1       c2       c3
observation  140      130      135
bin          c1       c1       c2       c2       c3       c3
process      ggH_hzz  bkg      ggH_hgg  bkg      qqH_hzz  bkg
process      0        1        0        1        0        1
rate         40       100      30       100      35       100
";
    let mut mzz = model_from_card(card_s0zz);
    let szz = apply_physics_model(
        &mut mzz,
        &PhysicsModelSpec::new("STXSModels:stage0ZZ", vec![]),
    )
    .unwrap();
    assert_eq!(
        szz.pois,
        vec![
            "mu_XS_ggH_x_BR_ZZ",
            "mu_BR_gamgam_r_BR_ZZ",
            "mu_XS_qqH_x_BR_ZZ"
        ]
    );
    let mut pzz = mzz.initial.clone();
    pzz[mzz.index("mu_XS_ggH_x_BR_ZZ").unwrap()] = 1.20;
    pzz[mzz.index("mu_BR_gamgam_r_BR_ZZ").unwrap()] = 0.85;
    pzz[mzz.index("mu_XS_qqH_x_BR_ZZ").unwrap()] = 1.35;
    assert_close(
        cell_scale_of(&mzz, &pzz, "c2", "ggH_hgg"),
        1.20 * 0.85,
        1e-12,
        "stage0ZZ ratio",
    );
    assert_analytic_grad_matches_fd(&mzz, &pzz, 1e-6, 1e-7);

    // 3. Stage-1.2 bin matching, cross-decay sharing, fine rollup, fwdH = 1, custom merge
    let card_s12 = "\
imax 5
jmax *
kmax 0
bin          cat1     cat2     cat3     cat4     cat5
observation  160      150      140      135      145
bin          cat1                         cat1                      cat1                      cat1   cat2                         cat2                                          cat2   cat3                       cat3                       cat3   cat4               cat4   cat5                   cat5
process      ggH_0J_PTH_0_10_hgg          ggH_fwdH_hgg              ggZH_had_0J_PTH_0_10_hgg  bkg    ggH_0J_PTH_0_10_hzz          qqH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25_hzz bkg    WH_lep_PTV_250_400_hbb     WH_lep_PTV_GT400_hbb       bkg    ttH_PTH_0_60_hgg   bkg    ggH_PTH_200_300_hgg    bkg
process      -2                           -1                        0                         1      -1                           0                                             1      -1                         0                          1      0                  1      0                      1
rate         30                           10                        5                         100    25                           25                                            100    20                         20                         100    35                 100    45                     100
";
    let mut m12 = model_from_card(card_s12);
    let s12 = apply_physics_model(
        &mut m12,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.STXSModels:stage1_2",
            vec!["merge=r_ggH_highPT=ggH_PTH_*".into()],
        ),
    )
    .unwrap();
    assert_eq!(
        s12.pois,
        vec![
            "r_ggH_0J_PTH_0_10",
            "r_qqH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25",
            "r_WH_lep_PTV_GT250",
            "r_ttH_PTH_0_60",
            "r_ggH_highPT",
        ]
    );

    let mut p12 = m12.initial.clone();
    p12[m12.index("r_ggH_0J_PTH_0_10").unwrap()] = 1.15;
    p12[m12
        .index("r_qqH_GE2J_MJJ_350_700_PTH_0_200_PTHJJ_0_25")
        .unwrap()] = 0.80;
    p12[m12.index("r_WH_lep_PTV_GT250").unwrap()] = 1.35;
    p12[m12.index("r_ttH_PTH_0_60").unwrap()] = 0.90;
    p12[m12.index("r_ggH_highPT").unwrap()] = 1.25;

    // Cross-decay sharing + fine rollup + fwdH kept at 1.0
    assert_close(
        cell_scale_of(&m12, &p12, "cat1", "ggH_0J_PTH_0_10_hgg"),
        1.15,
        1e-12,
        "ggH_0J hgg",
    );
    assert_close(
        cell_scale_of(&m12, &p12, "cat2", "ggH_0J_PTH_0_10_hzz"),
        1.15,
        1e-12,
        "ggH_0J hzz",
    );
    assert_close(
        cell_scale_of(&m12, &p12, "cat1", "ggZH_had_0J_PTH_0_10_hgg"),
        1.15,
        1e-12,
        "ggZH_had rollup",
    );
    assert_close(
        cell_scale_of(&m12, &p12, "cat1", "ggH_fwdH_hgg"),
        1.0,
        1e-12,
        "fwdH fixed to 1",
    );
    assert_close(
        cell_scale_of(&m12, &p12, "cat3", "WH_lep_PTV_250_400_hbb"),
        1.35,
        1e-12,
        "WH fine rollup 1",
    );
    assert_close(
        cell_scale_of(&m12, &p12, "cat3", "WH_lep_PTV_GT400_hbb"),
        1.35,
        1e-12,
        "WH fine rollup 2",
    );
    assert_close(
        cell_scale_of(&m12, &p12, "cat5", "ggH_PTH_200_300_hgg"),
        1.25,
        1e-12,
        "custom merge",
    );
    assert_analytic_grad_matches_fd(&m12, &p12, 1e-6, 1e-7);

    let fit12 = fit_asimov_at(&m12, &p12);
    assert_close(
        fit12.point[m12.index("r_ggH_0J_PTH_0_10").unwrap()],
        1.15,
        1e-4,
        "fit ggH_0J",
    );
    assert_close(
        fit12.point[m12.index("r_WH_lep_PTV_GT250").unwrap()],
        1.35,
        1e-4,
        "fit WH_GT250",
    );
    assert_close(
        fit12.point[m12.index("r_ggH_highPT").unwrap()],
        1.25,
        1e-4,
        "fit ggH_highPT",
    );

    // Stage-1.2 fine mode separates fine sub-bins
    let mut m_fine = model_from_card(card_s12);
    let s_fine = apply_physics_model(
        &mut m_fine,
        &PhysicsModelSpec::new("STXSModels:stage1_2_fine", vec![]),
    )
    .unwrap();
    assert!(s_fine.pois.contains(&"r_WH_lep_PTV_250_400".to_string()));
    assert!(s_fine.pois.contains(&"r_WH_lep_PTV_GT400".to_string()));
    assert!(s_fine.pois.contains(&"r_ggZH_had_0J_PTH_0_10".to_string()));
}

#[test]
fn phys27_higgs_width_sbi_direct_sib_and_floating_width() {
    // 1. Standard Combine HiggsWidth:higgswidth (on-shell + off-shell S/B/SBI templates)
    // Note: ggH_b and qqH_b are declared as background (process > 0), matching real CMS H->ZZ->4l cards!
    let card_hw = "\
imax 4
jmax *
kmax 1
bin          on_ggh   on_vbf   off_ggh  off_vbf
observation  140      125      200      180
bin          on_ggh  on_ggh  on_vbf  on_vbf  off_ggh  off_ggh  off_ggh  off_ggh  off_vbf  off_vbf  off_vbf  off_vbf
process      ggH     bkg     qqH     bkg     ggH_s    ggH_sbi  ggH_b    qqZZ     qqH_s    qqH_sbi  qqH_b    qqZZ
process      0       1       0       1       -1       0        1        2        -1       0        1        2
rate         40      100     25      100     20       90       100      100      15       75       80       100
lumi   lnN   1.02    -       1.02    -       1.02     1.02     1.02     -        1.02     1.02     1.02     -
";
    let mut m = model_from_card(card_hw);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new("HiggsAnalysis.CombinedLimit.HiggsWidth:higgswidth", vec![]),
    )
    .unwrap();
    assert_eq!(summary.pois, vec!["CMS_zz4l_GGsm"]);

    // Verify SM point (R=1, RF=1, RV=1, GGsm=1, kbkg=1):
    // ggH_s_func = 0, ggH_b_func = 0, ggH_sbi_func = 1 -> off_ggh yield = 0*20 + 1*90 + 0*100 + 100 = 190
    assert_close(
        cell_scale_of(&m, &m.initial, "on_ggh", "ggH"),
        1.0,
        1e-12,
        "SM on_ggh",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "off_ggh", "ggH_s"),
        0.0,
        1e-12,
        "SM ggH_s",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "off_ggh", "ggH_b"),
        0.0,
        1e-12,
        "SM ggH_b",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "off_ggh", "ggH_sbi"),
        1.0,
        1e-12,
        "SM ggH_sbi",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "off_vbf", "qqH_s"),
        0.0,
        1e-12,
        "SM qqH_s",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "off_vbf", "qqH_b"),
        0.0,
        1e-12,
        "SM qqH_b",
    );
    assert_close(
        cell_scale_of(&m, &m.initial, "off_vbf", "qqH_sbi"),
        1.0,
        1e-12,
        "SM qqH_sbi",
    );

    // Verify exact Combine HiggsWidth.py:181-187 off-SM scaling:
    // Off-shell yield equals (R*GGsm*RF)*S + sqrt(R*GGsm*kbkg*RF)*I + kbkg*B where I = SBI - S - B!
    let mut p = m.initial.clone();
    let ggsm = 2.6;
    let rf = 1.15;
    let rv = 0.88;
    let kbkg = 1.12;
    p[m.index("CMS_zz4l_GGsm").unwrap()] = ggsm;
    p[m.index("RF").unwrap()] = rf;
    p[m.index("RV").unwrap()] = rv;
    p[m.index("CMS_widthH_kbkg").unwrap()] = kbkg;

    let s_ggh = 20.0;
    let b_ggh = 100.0;
    let i_ggh = 90.0 - s_ggh - b_ggh; // destructive interference I = -30
    let expected_off_ggh =
        (ggsm * rf) * s_ggh + (ggsm * kbkg * rf).sqrt() * i_ggh + kbkg * b_ggh + 100.0;
    let (bin_y, _) = m.expected(&p);
    assert_close(
        bin_y[2],
        expected_off_ggh,
        1e-10,
        "off_ggh S+I+B exact reconstruction",
    );

    let s_vbf = 15.0;
    let b_vbf = 80.0;
    let i_vbf = 75.0 - s_vbf - b_vbf; // I = -20
    let expected_off_vbf = (ggsm * rv) * s_vbf + (ggsm * rv).sqrt() * i_vbf + b_vbf + 100.0;
    assert_close(
        bin_y[3],
        expected_off_vbf,
        1e-10,
        "off_vbf S+I+B exact reconstruction",
    );

    // Analytic gradient matches central FD (< 1e-7)
    p[m.index("CMS_widthH_kbkg").unwrap()] = 1.0; // restore fixed kbkg
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-7);

    // End-to-end Asimov fit recovers injected Gamma_H / Gamma_SM = 2.6, RF = 1.15, RV = 0.88!
    let fit_hw = fit_asimov_at(&m, &p);
    assert_close(
        fit_hw.point[m.index("CMS_zz4l_GGsm").unwrap()],
        2.6,
        1e-4,
        "fit GGsm",
    );
    assert_close(fit_hw.point[m.index("RF").unwrap()], 1.15, 1e-4, "fit RF");
    assert_close(fit_hw.point[m.index("RV").unwrap()], 0.88, 1e-4, "fit RV");

    // 2. Test RVRFfixed, ACfai1 + forbidPMF, and direct S/I/B mode
    let mut m_ac = model_from_card(card_hw);
    let s_ac = apply_physics_model(
        &mut m_ac,
        &PhysicsModelSpec::new(
            "HiggsWidth:higgswidth",
            vec!["RVRFfixed".into(), "ACfai1,forbidPMF".into()],
        ),
    )
    .unwrap();
    assert_eq!(s_ac.pois, vec!["CMS_zz4l_GGsm", "CMS_zz4l_fai1"]);
    assert_eq!(
        m_ac.bounds[m_ac.index("CMS_zz4l_fai1").unwrap()],
        (0.0, 1.0)
    );
    assert!(m_ac.constant.contains(&m_ac.index("RV").unwrap()));
    assert!(m_ac.constant.contains(&m_ac.index("RF").unwrap()));

    // Direct S/I/B card (`ggH_s`, `ggH_i`, `ggH_b`)
    let card_sib = "\
imax 2
jmax *
kmax 0
bin          on_ggh  off_ggh
observation  140     190
bin          on_ggh  on_ggh  off_ggh  off_ggh  off_ggh  off_ggh
process      ggH     bkg     ggH_s    ggH_i    ggH_b    qqZZ
process      0       1       -1       0        1        2
rate         40      100     20       -15      100      85
";
    let mut m_sib = model_from_card(card_sib);
    apply_physics_model(
        &mut m_sib,
        &PhysicsModelSpec::new("HiggsWidth:higgswidth", vec!["RVRFfixed".into()]),
    )
    .unwrap();
    let mut p_sib = m_sib.initial.clone();
    p_sib[m_sib.index("CMS_zz4l_GGsm").unwrap()] = 3.0;
    p_sib[m_sib.index("R").unwrap()] = 1.2;
    assert_close(
        cell_scale_of(&m_sib, &p_sib, "off_ggh", "ggH_s"),
        3.6,
        1e-12,
        "direct S",
    );
    assert_close(
        cell_scale_of(&m_sib, &p_sib, "off_ggh", "ggH_i"),
        3.6_f64.sqrt(),
        1e-12,
        "direct I",
    );
    assert_close(
        cell_scale_of(&m_sib, &p_sib, "off_ggh", "ggH_b"),
        1.0,
        1e-12,
        "direct B",
    );
    assert_analytic_grad_matches_fd(&m_sib, &p_sib, 1e-6, 1e-7);

    // 3. FloatingHiggsWidth:floatingHiggsWidth
    let mut m_fhw = model_from_card(CARD_HIGGS_MULTI);
    let s_fhw = apply_physics_model(
        &mut m_fhw,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.FloatingHiggsWidth:floatingHiggsWidth",
            vec![
                "higgsWidthRange=0.001,100".into(),
                "higgsMassRange=122,128".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(s_fhw.pois, vec!["r", "MH", "HiggsDecayWidth"]);
    assert_eq!(
        m_fhw.bounds[m_fhw.index("HiggsDecayWidth").unwrap()],
        (0.001, 100.0)
    );
}

#[test]
fn phys27_trilinear_coupling_model_kv_kf_klambda() {
    let card_tri = "\
imax 5
jmax *
kmax 0
bin          c1       c2       c3       c4       c5
observation  200      180      170      160      190
bin          c1       c1       c2       c2       c3       c3       c4       c4       c5       c5
process      ggH_hgg  bkg      qqH_hzz  bkg      WH_hbb   bkg      ttH_hww  bkg      ZH_htt   bkg
process      0        1        0        1        0        1        0        1        0        1
rate         100      100      80       100      70       100      60       100      90       100
";
    let mut m = model_from_card(card_tri);
    let summary = apply_physics_model(
        &mut m,
        &PhysicsModelSpec::new(
            "HiggsAnalysis.CombinedLimit.TrilinearCouplingModels:trilinearHiggskVkF",
            vec!["BRU=0".into()],
        )
        .with_mass(125.09),
    )
    .unwrap();
    assert_eq!(summary.pois, vec!["kappa_V", "kappa_F", "kappa_lambda"]);

    // 1. SM point (kappa_V=1, kappa_F=1, kappa_lambda=1): all scalings == 1.0
    for (ch, p) in [
        ("c1", "ggH_hgg"),
        ("c2", "qqH_hzz"),
        ("c3", "WH_hbb"),
        ("c4", "ttH_hww"),
        ("c5", "ZH_htt"),
    ] {
        assert_close(cell_scale_of(&m, &m.initial, ch, p), 1.0, 1e-12, p);
    }

    // 2. Exact analytical check at (kappa_V=1.0, kappa_F=1.0, kappa_lambda=4.5) matching
    //    Combine `TrilinearCouplingModels.py:74-226` to < 1e-10!
    let kl = 4.5_f64;
    let dzh = -1.536e-3;
    let dz_denom = 1.0 - (kl * kl - 1.0) * dzh;
    let c_dec: &[(&str, f64)] = &[
        ("hbb", 0.0),
        ("htt", 0.0),
        ("hmm", 0.0),
        ("hcc", 0.0),
        ("hss", 0.0),
        ("hgluglu", 0.66e-2),
        ("hgg", 0.49e-2),
        ("hzg", 0.0),
        ("hww", 0.73e-2),
        ("hzz", 0.83e-2),
    ];
    let mut g_tot = 0.0;
    for &(d, c1d) in c_dec {
        g_tot += sm_higgs_br(d, 125.09).unwrap() * (1.0 + (kl - 1.0) * c1d);
    }

    let mut p = m.initial.clone();
    p[m.index("kappa_lambda").unwrap()] = kl;
    let expected_cases = [
        ("c1", "ggH_hgg", 0.66e-2, 1.049, 0.49e-2),
        ("c2", "qqH_hzz", 0.64e-2, 0.932, 0.83e-2),
        ("c3", "WH_hbb", 1.03e-2, 0.93, 0.0),
        ("c4", "ttH_hww", 3.51e-2, 1.014, 0.73e-2),
        ("c5", "ZH_htt", 1.19e-2, 0.947, 0.0),
    ];
    for (ch, proc_n, c1p, ewk, c1d) in expected_cases {
        let xs_s = (1.0 + (kl - 1.0) * c1p / ewk) / dz_denom;
        let br_s = (1.0 + (kl - 1.0) * c1d) / g_tot;
        assert_close(
            cell_scale_of(&m, &p, ch, proc_n),
            xs_s * br_s,
            1e-10,
            proc_n,
        );
    }

    // 3. Analytic gradient vs central FD at general off-SM (kappa_V, kappa_F, kappa_lambda)
    p[m.index("kappa_V").unwrap()] = 1.08;
    p[m.index("kappa_F").unwrap()] = 0.94;
    p[m.index("kappa_lambda").unwrap()] = 3.2;
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-7);

    // 4. End-to-end Asimov MLE fit recovers injected (kappa_V, kappa_F, kappa_lambda)!
    let fit_tri = fit_asimov_at(&m, &p);
    assert_close(
        fit_tri.point[m.index("kappa_V").unwrap()],
        1.08,
        1e-4,
        "fit kappa_V",
    );
    assert_close(
        fit_tri.point[m.index("kappa_F").unwrap()],
        0.94,
        1e-4,
        "fit kappa_F",
    );
    assert_close(
        fit_tri.point[m.index("kappa_lambda").unwrap()],
        3.2,
        1e-3,
        "fit kappa_lambda",
    );
}

#[test]
fn phys27_hh_model_ggf_vbf_combined_overcomplete_and_diagrams() {
    // True synthetic ggF diagram yields (box, tri, int) and VBF diagram yields (6 terms)
    let ggf_diag = [70.0_f64, 18.0, -52.0]; // SM (1,1): 70 + 18 - 52 = 36 > 0
    let ggf_yield = |kl: f64, kt: f64| -> f64 {
        ggf_diag[0] * kt.powi(4)
            + ggf_diag[1] * kt.powi(2) * kl.powi(2)
            + ggf_diag[2] * kt.powi(3) * kl
    };
    let vbf_diag = [40.0_f64, 25.0, 10.0, -48.0, -18.0, 14.0]; // SM (1,1,1): 40+25+10-48-18+14 = 23 > 0
    let vbf_yield = |cv: f64, c2v: f64, kl: f64| -> f64 {
        vbf_diag[0] * cv.powi(4)
            + vbf_diag[1] * c2v.powi(2)
            + vbf_diag[2] * cv.powi(2) * kl.powi(2)
            + vbf_diag[3] * cv.powi(2) * c2v
            + vbf_diag[4] * cv.powi(3) * kl
            + vbf_diag[5] * cv * c2v * kl
    };

    // Build a multi-category combined ggF (3 samples: kl=0, 1, 2.45; kt=1) + VBF (6 CMS samples)
    // card with 2 ggF categories (different box/tri/int kinematics) and 2 VBF categories so all 4
    // couplings (kl, kt, C2V, CV) are identifiable in a fit with r=1!
    let ggf_diag2 = [35.0_f64, 42.0, -45.0]; // high-mHH vs low-mHH discrimination
    let ggf_y2 = |kl: f64, kt: f64| -> f64 {
        ggf_diag2[0] * kt.powi(4)
            + ggf_diag2[1] * kt.powi(2) * kl.powi(2)
            + ggf_diag2[2] * kt.powi(3) * kl
    };
    let vbf_diag2 = [18.0_f64, 44.0, 16.0, -40.0, -10.0, 22.0];
    let vbf_y2 = |cv: f64, c2v: f64, kl: f64| -> f64 {
        vbf_diag2[0] * cv.powi(4)
            + vbf_diag2[1] * c2v.powi(2)
            + vbf_diag2[2] * cv.powi(2) * kl.powi(2)
            + vbf_diag2[3] * cv.powi(2) * c2v
            + vbf_diag2[4] * cv.powi(3) * kl
            + vbf_diag2[5] * cv * c2v * kl
    };
    let vbf_diag3 = [55.0_f64, 15.0, 28.0, -32.0, -25.0, 8.0];
    let vbf_y3 = |cv: f64, c2v: f64, kl: f64| -> f64 {
        vbf_diag3[0] * cv.powi(4)
            + vbf_diag3[1] * c2v.powi(2)
            + vbf_diag3[2] * cv.powi(2) * kl.powi(2)
            + vbf_diag3[3] * cv.powi(2) * c2v
            + vbf_diag3[4] * cv.powi(3) * kl
            + vbf_diag3[5] * cv * c2v * kl
    };

    // Standard 6 linearly independent CMS VBF HH points
    let vbf_pts = [
        ("qqHH_CV_1_C2V_1_kl_1", 1.0, 1.0, 1.0),
        ("qqHH_CV_1_C2V_1_kl_0", 1.0, 1.0, 0.0),
        ("qqHH_CV_1_C2V_1_kl_2", 1.0, 1.0, 2.0),
        ("qqHH_CV_1_C2V_0_kl_1", 1.0, 0.0, 1.0),
        ("qqHH_CV_1_C2V_2_kl_1", 1.0, 2.0, 1.0),
        ("qqHH_CV_0p5_C2V_1_kl_1", 0.5, 1.0, 1.0),
    ];
    let ggf_pts = [
        ("ggHH_kl_0_kt_1", 0.0, 1.0),
        ("ggHH_kl_1_kt_1", 1.0, 1.0),
        ("ggHH_kl_2p45_kt_1", 2.45, 1.0),
    ];

    let card_hh = format!(
        "\
imax 5
jmax *
kmax 0
bin          gg1  gg2  vb1  vb2  vb3
observation  200  200  200  200  200
bin          gg1 gg1 gg1 gg1  gg2 gg2 gg2 gg2  vb1 vb1 vb1 vb1 vb1 vb1 vb1  vb2 vb2 vb2 vb2 vb2 vb2 vb2  vb3 vb3 vb3 vb3 vb3 vb3 vb3
process      {g0}_hbbhgg {g1}_hbbhgg {g2}_hbbhgg bkg  {g0}_hbbhtt {g1}_hbbhtt {g2}_hbbhtt bkg  {v0} {v1} {v2} {v3} {v4} {v5} bkg  {v0} {v1} {v2} {v3} {v4} {v5} bkg  {v0} {v1} {v2} {v3} {v4} {v5} bkg
process      -2 -1 0 1  -2 -1 0 1  -5 -4 -3 -2 -1 0 1  -5 -4 -3 -2 -1 0 1  -5 -4 -3 -2 -1 0 1
rate         {r_g1_0:.12} {r_g1_1:.12} {r_g1_2:.12} 100.0  {r_g2_0:.12} {r_g2_1:.12} {r_g2_2:.12} 100.0  {r_v1_0:.12} {r_v1_1:.12} {r_v1_2:.12} {r_v1_3:.12} {r_v1_4:.12} {r_v1_5:.12} 100.0  {r_v2_0:.12} {r_v2_1:.12} {r_v2_2:.12} {r_v2_3:.12} {r_v2_4:.12} {r_v2_5:.12} 100.0  {r_v3_0:.12} {r_v3_1:.12} {r_v3_2:.12} {r_v3_3:.12} {r_v3_4:.12} {r_v3_5:.12} 100.0
",
        g0 = ggf_pts[0].0,
        g1 = ggf_pts[1].0,
        g2 = ggf_pts[2].0,
        v0 = vbf_pts[0].0,
        v1 = vbf_pts[1].0,
        v2 = vbf_pts[2].0,
        v3 = vbf_pts[3].0,
        v4 = vbf_pts[4].0,
        v5 = vbf_pts[5].0,
        r_g1_0 = ggf_yield(0.0, 1.0),
        r_g1_1 = ggf_yield(1.0, 1.0),
        r_g1_2 = ggf_yield(2.45, 1.0),
        r_g2_0 = ggf_y2(0.0, 1.0),
        r_g2_1 = ggf_y2(1.0, 1.0),
        r_g2_2 = ggf_y2(2.45, 1.0),
        r_v1_0 = vbf_yield(1.0, 1.0, 1.0),
        r_v1_1 = vbf_yield(1.0, 1.0, 0.0),
        r_v1_2 = vbf_yield(1.0, 1.0, 2.0),
        r_v1_3 = vbf_yield(1.0, 0.0, 1.0),
        r_v1_4 = vbf_yield(1.0, 2.0, 1.0),
        r_v1_5 = vbf_yield(0.5, 1.0, 1.0),
        r_v2_0 = vbf_y2(1.0, 1.0, 1.0),
        r_v2_1 = vbf_y2(1.0, 1.0, 0.0),
        r_v2_2 = vbf_y2(1.0, 1.0, 2.0),
        r_v2_3 = vbf_y2(1.0, 0.0, 1.0),
        r_v2_4 = vbf_y2(1.0, 2.0, 1.0),
        r_v2_5 = vbf_y2(0.5, 1.0, 1.0),
        r_v3_0 = vbf_y3(1.0, 1.0, 1.0),
        r_v3_1 = vbf_y3(1.0, 1.0, 0.0),
        r_v3_2 = vbf_y3(1.0, 1.0, 2.0),
        r_v3_3 = vbf_y3(1.0, 0.0, 1.0),
        r_v3_4 = vbf_y3(1.0, 2.0, 1.0),
        r_v3_5 = vbf_y3(0.5, 1.0, 1.0),
    );

    // 1. Default 5-POI mode: r, kl, kt, C2V, CV (deduplicating ggHH across hbbhgg & hbbhtt!)
    let mut m = model_from_card(&card_hh);
    let summary =
        apply_physics_model(&mut m, &PhysicsModelSpec::new("HHModel:HHModel", vec![])).unwrap();
    assert_eq!(summary.pois, vec!["r", "kl", "kt", "C2V", "CV"]);

    // SM point: exact SM yield in all 4 bins (and individual sample weights = delta_{i, SM})
    let (y_sm, _) = m.expected(&m.initial);
    assert_close(y_sm[0], ggf_yield(1.0, 1.0) + 100.0, 1e-10, "SM gg1");
    assert_close(y_sm[1], ggf_y2(1.0, 1.0) + 100.0, 1e-10, "SM gg2");
    assert_close(y_sm[2], vbf_yield(1.0, 1.0, 1.0) + 100.0, 1e-10, "SM vb1");
    assert_close(y_sm[3], vbf_y2(1.0, 1.0, 1.0) + 100.0, 1e-10, "SM vb2");

    // Arbitrary off-SM point: exact reconstruction of quadratic ggF + VBF yields to < 1e-10!
    let mut p = m.initial.clone();
    let (r_val, kl_val, kt_val, c2v_val, cv_val) = (1.35, -1.7, 1.15, 1.65, 0.92);
    p[m.index("r").unwrap()] = r_val;
    p[m.index("kl").unwrap()] = kl_val;
    p[m.index("kt").unwrap()] = kt_val;
    p[m.index("C2V").unwrap()] = c2v_val;
    p[m.index("CV").unwrap()] = cv_val;
    let (y_off, _) = m.expected(&p);
    assert_close(
        y_off[0],
        r_val * ggf_yield(kl_val, kt_val) + 100.0,
        1e-10,
        "off-SM gg1",
    );
    assert_close(
        y_off[1],
        r_val * ggf_y2(kl_val, kt_val) + 100.0,
        1e-10,
        "off-SM gg2",
    );
    assert_close(
        y_off[2],
        r_val * vbf_yield(cv_val, c2v_val, kl_val) + 100.0,
        1e-10,
        "off-SM vb1",
    );
    assert_close(
        y_off[3],
        r_val * vbf_y2(cv_val, c2v_val, kl_val) + 100.0,
        1e-10,
        "off-SM vb2",
    );
    assert_analytic_grad_matches_fd(&m, &p, 1e-6, 1e-7);

    // 2. End-to-end Asimov fit fixing r=1 recovers (kl, kt, C2V, CV) cleanly!
    let mut m_fit = model_from_card(&card_hh);
    let s_fit = apply_physics_model(
        &mut m_fit,
        &PhysicsModelSpec::new(
            "HHModel",
            vec![
                "fix=r=1".into(),
                "ktRange=0.2,3.0".into(),
                "CVRange=0.2,3.0".into(),
                "C2VRange=0.2,3.0".into(),
                "klRange=-5.0,5.0".into(),
            ],
        ),
    )
    .unwrap();
    assert_eq!(s_fit.pois, vec!["kl", "kt", "C2V", "CV"]);
    let mut inj = m_fit.initial.clone();
    inj[m_fit.index("kl").unwrap()] = 2.1;
    inj[m_fit.index("kt").unwrap()] = 1.12;
    inj[m_fit.index("C2V").unwrap()] = 1.45;
    inj[m_fit.index("CV").unwrap()] = 0.90;
    let fit_hh = fit_asimov_at(&m_fit, &inj);
    assert_close(
        fit_hh.point[m_fit.index("kl").unwrap()],
        2.1,
        1e-3,
        "fit kl",
    );
    assert_close(
        fit_hh.point[m_fit.index("kt").unwrap()],
        1.12,
        1e-3,
        "fit kt",
    );
    assert_close(
        fit_hh.point[m_fit.index("C2V").unwrap()],
        1.45,
        1e-3,
        "fit C2V",
    );
    assert_close(
        fit_hh.point[m_fit.index("CV").unwrap()],
        0.90,
        1e-3,
        "fit CV",
    );

    // 3. Overcomplete 4-sample ggF (`HHModelPinv`: kl = 0, 1, 2.45, 5) reproduces exact quadratic!
    let card_pinv = format!(
        "\
imax 1
jmax 4
kmax 0
bin          ch
observation  150
bin          ch              ch              ch                 ch              ch
process      ggHH_kl_0_kt_1  ggHH_kl_1_kt_1  ggHH_kl_2p45_kt_1  ggHH_kl_5_kt_1  bkg
process      -3              -2              -1                 0               1
rate         {:.12} {:.12} {:.12} {:.12} 100.0
",
        ggf_yield(0.0, 1.0),
        ggf_yield(1.0, 1.0),
        ggf_yield(2.45, 1.0),
        ggf_yield(5.0, 1.0),
    );
    let mut m_pinv = model_from_card(&card_pinv);
    let s_pinv =
        apply_physics_model(&mut m_pinv, &PhysicsModelSpec::new("HHModelPinv", vec![])).unwrap();
    assert_eq!(s_pinv.pois, vec!["r", "kl", "kt"]);
    let mut pp = m_pinv.initial.clone();
    pp[m_pinv.index("kl").unwrap()] = 3.7;
    pp[m_pinv.index("kt").unwrap()] = 0.85;
    let (yp, _) = m_pinv.expected(&pp);
    assert_close(
        yp[0],
        ggf_yield(3.7, 0.85) + 100.0,
        1e-10,
        "HHModelPinv 4-sample exact",
    );
    assert_analytic_grad_matches_fd(&m_pinv, &pp, 1e-6, 1e-7);

    // 4. Direct diagram mode (`ggHH_box/tri/int`)
    let card_diag = "\
imax 1
jmax 3
kmax 0
bin          ch
observation  140
bin          ch        ch        ch        ch
process      ggHH_box  ggHH_tri  ggHH_int  bkg
process      -2        -1        0         1
rate         70        18        -52       100
";
    let mut m_diag = model_from_card(card_diag);
    apply_physics_model(&mut m_diag, &PhysicsModelSpec::new("HHModel", vec![])).unwrap();
    let mut pd = m_diag.initial.clone();
    pd[m_diag.index("kl").unwrap()] = 2.5;
    pd[m_diag.index("kt").unwrap()] = 1.2;
    let (yd, _) = m_diag.expected(&pd);
    assert_close(
        yd[0],
        ggf_yield(2.5, 1.2) + 100.0,
        1e-10,
        "HHModel diagram basis",
    );

    // 5. Rank-deficient benchmark set (only 2 ggF samples) must fail closed with a clear error
    let card_bad = "\
imax 1
jmax 2
kmax 0
bin          ch
observation  140
bin          ch              ch              ch
process      ggHH_kl_0_kt_1  ggHH_kl_1_kt_1  bkg
process      -1              0               1
rate         70              36              100
";
    let mut m_bad = model_from_card(card_bad);
    let err = apply_physics_model(&mut m_bad, &PhysicsModelSpec::new("HHModel", vec![]))
        .expect_err("2 ggF samples must fail rank check");
    assert!(err.contains("at least 3"), "unexpected error: {err}");
}

#[test]
fn phys27_combine_module_aliases_and_unknown_po_errors() {
    let models_and_bad_opts = [
        (
            "HiggsAnalysis.CombinedLimit.PhysicsModel:floatingHiggsMass",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.PhysicsModel:floatingBRHiggs",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.PhysicsModel:floatingXSBRHiggs",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.PhysicsModel:doubleRatioHiggs",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.PhysicsModel:ratioBRSMHiggs",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.STXSModels:stage0",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.STXSModels:stage1_2",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.HiggsWidth:higgswidth",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.FloatingHiggsWidth:floatingHiggsWidth",
            "bogusOpt=1",
        ),
        (
            "HiggsAnalysis.CombinedLimit.TrilinearCouplingModels:trilinearHiggskVkF",
            "bogusOpt=1",
        ),
        ("HiggsAnalysis.CombinedLimit.LHCHCGModels:L1", "bogusOpt=1"),
        ("HHModel", "bogusOpt=1"),
    ];
    for (name, bad_opt) in models_and_bad_opts {
        let mut m = model_from_card(CARD_HIGGS_MULTI);
        let err = apply_physics_model(&mut m, &PhysicsModelSpec::new(name, vec![bad_opt.into()]))
            .expect_err(&format!("{name} must reject unknown option {bad_opt}"));
        assert!(
            err.contains("unknown physics option"),
            "{name}: expected 'unknown physics option', got: {err}"
        );
    }

    // Unknown model name gives clear diagnostic mentioning the new Wave 4 models
    let mut m = model_from_card(CARD_HIGGS_MULTI);
    let err = apply_physics_model(&mut m, &PhysicsModelSpec::new("NonExistentModel", vec![]))
        .expect_err("unknown model must error");
    assert!(err.contains("HHModel") && err.contains("HiggsWidth:higgswidth"));
}
