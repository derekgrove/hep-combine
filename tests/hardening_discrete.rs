//! Hardening & soundness regression/property suite for discrete profiling (`src/discrete.rs`):
//! - `EXT-01`: exact single-channel relaxation partition (masked/unmasked `BinnedTemplate` private
//!   `gmN 0,1,2,3,10` & pulled `lnN` constraints counted once, never K times or 0 times);
//! - `EXT-02`: multi-start relaxation sub-fits + 1D screening for multimodal floating shared params
//!   (e.g. `MH` with two narrow bumps), adaptive pruning margin, and leaf bound-invariant check;
//! - `EXT-09`: randomized differential property test (36 deterministic models) verifying
//!   `BranchAndBound` matches `Exhaustive` on 100% of models;
//! - `EXT-10`: `Auto` strategy threshold (<= 2048 -> `Exhaustive`), `resolved_strategy`,
//!   `is_heuristic`, `bma_is_exact`, and explicit warnings on subset/heuristic BMA;
//! - `REV-STAT-03`: discrete `envelope_limits` `--rule Pmu` and `--signalStrengthForExpected`
//!   non-positive `s_q` handling with `legacy_pmu_compat` toggle.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

mod common;
use common::assert_close;

use hep_combine::discrete::{
    envelope_limits, fit_discrete, fit_discrete_with, profile_envelope_1d, DiscreteCandidate,
    DiscreteModel, DiscreteSlot, EnvelopeStrategy,
};
use hep_combine::fit::Rng;
use hep_combine::parametric::{
    BinnedParametricData, ParamComponent, ParametricChannel, ParametricFitOptions, ParametricModel,
};
use hep_combine::pdfs::{
    Bernstein, Chebychev, Exponential, Gaussian, Laurent, ParamRef, Pdf, PowerLaw,
};
use hep_combine::stats::{LimitRule, LimitsOptions};

// ============================================================================
// Exact TwoCh counterexample builder (from research/review/06_external_repro/ext_b3a_audit.rs)
// ============================================================================

#[derive(Clone, Debug)]
struct TwoCh {
    lo: f64,
    hi: f64,
    nbins: usize,
    mh_float: bool,
    mh_init: f64,
    mh_lo: f64,
    mh_hi: f64,
    r_init: f64,
    r_lo: f64,
    r_hi: f64,
    lam0: f64,
    alp0: f64,
    na: f64,
    fa: f64,
    sa: f64,
    siga: f64,
    a_bumps: Vec<(f64, f64)>,
    nb: f64,
    fb: f64,
    sb: f64,
    sigb: f64,
    b_bumps: Vec<(f64, f64)>,
    b_cands: usize,
    count: String,
    n_nuis: usize,
    n_a: usize,
    dfa: f64,
    mask_cnt: bool,
}

impl Default for TwoCh {
    fn default() -> Self {
        Self {
            lo: 100.0,
            hi: 180.0,
            nbins: 80,
            mh_float: false,
            mh_init: 125.0,
            mh_lo: 110.0,
            mh_hi: 150.0,
            r_init: 1.0,
            r_lo: -50.0,
            r_hi: 50.0,
            lam0: -0.03,
            alp0: -4.083,
            na: 20000.0,
            fa: 0.5,
            sa: 50.0,
            siga: 2.0,
            a_bumps: Vec::new(),
            nb: 20000.0,
            fb: 1.0,
            sb: 200.0,
            sigb: 2.0,
            b_bumps: Vec::new(),
            b_cands: 2,
            count: "none".into(),
            n_nuis: 1,
            n_a: 1,
            dfa: 0.0,
            mask_cnt: false,
        }
    }
}

impl TwoCh {
    fn edges(&self) -> Vec<f64> {
        (0..=self.nbins)
            .map(|i| self.lo + (self.hi - self.lo) * (i as f64) / (self.nbins as f64))
            .collect()
    }

    fn counts(&self, n_bkg: f64, f_exp: f64, sigma: f64, bumps: &[(f64, f64)]) -> Vec<f64> {
        let edges = self.edges();
        let e = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(self.lam0),
        });
        let p = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Const(self.alp0),
        });
        let (pe, _) = e.bin_integrals_and_grad(&edges, &[]).unwrap();
        let (pp, _) = p.bin_integrals_and_grad(&edges, &[]).unwrap();
        let mut c: Vec<f64> = (0..self.nbins)
            .map(|b| n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]))
            .collect();
        for &(m, y) in bumps {
            let g = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(m),
                sigma: ParamRef::Const(sigma),
            });
            let (pg, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
            for b in 0..self.nbins {
                c[b] += y * pg[b];
            }
        }
        c
    }

    fn build(&self) -> DiscreteModel {
        let edges = self.edges();
        let mut base = ParametricModel::new();
        let r_idx = base
            .add_poi("r", self.r_init, (self.r_lo, self.r_hi))
            .unwrap();
        let mean_ref = if self.mh_float {
            let mh = base
                .add_param("MH", self.mh_init, (self.mh_lo, self.mh_hi))
                .unwrap();
            ParamRef::Param(mh)
        } else {
            ParamRef::Const(self.mh_init)
        };
        struct CatRow<'a> {
            tag: String,
            n: f64,
            f_exp: f64,
            s: f64,
            sigma: f64,
            bumps: &'a [(f64, f64)],
            n_cands: usize,
        }
        let mut slots = Vec::new();
        let mut cats: Vec<CatRow<'_>> = Vec::new();
        for i in 0..self.n_a.max(1) {
            let tag = if self.n_a <= 1 {
                "A".to_string()
            } else {
                format!("A{i}")
            };
            cats.push(CatRow {
                tag,
                n: self.na,
                f_exp: self.fa + (i as f64) * self.dfa,
                s: self.sa,
                sigma: self.siga,
                bumps: &self.a_bumps,
                n_cands: 2,
            });
        }
        cats.push(CatRow {
            tag: "B".to_string(),
            n: self.nb,
            f_exp: self.fb,
            s: self.sb,
            sigma: self.sigb,
            bumps: &self.b_bumps,
            n_cands: self.b_cands,
        });
        for (ci, row) in cats.into_iter().enumerate() {
            let CatRow {
                tag,
                n,
                f_exp,
                s,
                sigma,
                bumps,
                n_cands,
            } = row;
            let counts = self.counts(n, f_exp, sigma, bumps);
            let nb_idx = base
                .add_param(format!("nbkg_{tag}"), n, (1.0, 20.0 * n))
                .unwrap();
            let lam_idx = base
                .add_param(format!("lam_{tag}"), self.lam0, (-0.5, -1e-4))
                .unwrap();
            let alp_idx = base
                .add_param(format!("alp_{tag}"), self.alp0, (-30.0, -0.05))
                .unwrap();
            let sig_pdf = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: mean_ref.clone(),
                sigma: ParamRef::Const(sigma),
            });
            let exp_pdf = Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Param(lam_idx),
            });
            let pow_pdf = Pdf::PowerLaw(PowerLaw {
                obs_idx: 0,
                alpha: ParamRef::Param(alp_idx),
            });
            let sig_yield = ParamRef::from_expr_str(&format!("{s} * @0"), vec![r_idx]).unwrap();
            let data =
                BinnedParametricData::new(format!("m_{tag}"), edges.clone(), counts).unwrap();
            base.add_channel(ParametricChannel::BinnedParametric {
                name: format!("cat{tag}"),
                observable: format!("m_{tag}"),
                bin_edges: edges.clone(),
                components: vec![
                    ParamComponent {
                        name: "sig".into(),
                        pdf: sig_pdf,
                        yield_ref: sig_yield,
                        is_signal: true,
                    },
                    ParamComponent {
                        name: "bkg".into(),
                        pdf: exp_pdf.clone(),
                        yield_ref: ParamRef::Param(nb_idx),
                        is_signal: false,
                    },
                ],
                data,
                masked: false,
            })
            .unwrap();
            let mut cands = vec![DiscreteCandidate::new("exp", exp_pdf)];
            if n_cands >= 2 {
                cands.push(DiscreteCandidate::new("pow", pow_pdf));
            }
            slots.push(DiscreteSlot::new(format!("pdfindex_{tag}"), ci, 1, cands));
        }

        if self.count != "none" {
            let n = self.n_nuis.max(1);
            let mut bins = String::new();
            let mut procs = String::new();
            let mut pids = String::new();
            let mut rates = String::new();
            let mut nuis = String::new();
            let gm: Option<u32> = self.count.strip_prefix("gmn").map(|t| t.parse().unwrap());
            let alpha = 0.6_f64;
            for j in 0..n {
                bins += " cnt";
                procs += &format!(" fake{j}");
                pids += &format!(" {}", j + 2);
                let rate = match gm {
                    Some(k) => alpha * k as f64,
                    None => alpha,
                };
                rates += &format!(" {rate}");
            }
            for j in 0..n {
                let mut cols = String::from(" - -");
                for i in 0..n {
                    if i == j {
                        cols += &match gm {
                            Some(_) => format!(" {alpha}"),
                            None => " 1.5".to_string(),
                        };
                    } else {
                        cols += " -";
                    }
                }
                nuis += &match gm {
                    Some(k) => format!("fake_stat{j} gmN {k}{cols}\n"),
                    None => format!("fake_stat{j} lnN{cols}\n"),
                };
            }
            let card_text = format!(
                "imax 1\njmax {}\nkmax {}\nbin cnt\nobservation 4\nbin cnt cnt{bins}\nprocess sig zz{procs}\nprocess 0 1{pids}\nrate 0.5 3.0{rates}\n{nuis}",
                n + 1,
                n
            );
            let card = hep_combine::datacard::parse("hardening_cnt.txt", &card_text).unwrap();
            let cnt_model = hep_combine::model::Model::new(&card, None).unwrap();
            base.add_binned_template("cnt", cnt_model).unwrap();
            if self.mask_cnt {
                assert!(base.set_channel_masked("cnt", true));
            }
        }
        DiscreteModel::new(base, slots).unwrap()
    }
}

// ============================================================================
// 1. EXT-01 Counterexample & gmN/lnN Partition Soundness
// ============================================================================

#[test]
fn ext01_counterexample_7cat_gmn1_128_combos_exact_winner_and_profile() {
    // Exact EXT-01 counterexample from 06_EXTERNAL_META_REVIEW.md §7.3:
    // 7 parametric categories x 2 background candidates (128 combos) + counting channel with gmN 1.
    let cfg = TwoCh {
        b_bumps: vec![(125.0, -160.0)],
        count: "gmn1".into(),
        n_a: 6,
        dfa: 0.05,
        ..TwoCh::default()
    };
    let model = cfg.build();
    assert_eq!(model.total_combinations(), 128);

    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let exh = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    let auto = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Auto,
        &hep_combine::quiet,
    )
    .unwrap();

    // Exhaustive reference from §7.3: winner [0,0,0,0,0,0,0], pen_nll ≈ 22.110735, r_hat ≈ -0.827.
    let r_idx = model.base.index("r").unwrap();
    assert_eq!(exh.best_combo, vec![0; 7]);
    assert_close(
        exh.penalized_nll,
        22.110735,
        1e-3,
        1e-4,
        "EXT-01 Exh pen_nll",
    );
    assert_close(
        exh.best_fit.point[r_idx],
        -0.82701,
        1e-3,
        1e-3,
        "EXT-01 Exh r_hat",
    );

    // BranchAndBound must find the EXACT same winner and pen_nll, with ZERO fallback and strict pruning!
    assert_eq!(
        bnb.best_combo, exh.best_combo,
        "EXT-01: BranchAndBound returned wrong winner {:?} vs Exhaustive {:?}",
        bnb.best_combo, exh.best_combo
    );
    assert_close(
        bnb.penalized_nll,
        exh.penalized_nll,
        1e-6,
        1e-7,
        "EXT-01 BnB vs Exh pen_nll",
    );
    assert_close(
        bnb.best_fit.point[r_idx],
        exh.best_fit.point[r_idx],
        1e-5,
        1e-5,
        "EXT-01 BnB vs Exh r_hat",
    );
    assert_eq!(bnb.resolved_strategy, EnvelopeStrategy::BranchAndBound);
    assert!(
        bnb.candidates_evaluated < 128,
        "BranchAndBound should strictly prune on EXT-01 (got {}/128)",
        bnb.candidates_evaluated
    );
    assert!(
        !bnb.warnings.iter().any(|w| w.contains("violation")),
        "EXT-01 must have 0 bound violations, got warnings: {:?}",
        bnb.warnings
    );

    // Auto (<= 2048) resolves to Exhaustive -> exact winner & exact BMA!
    assert_eq!(auto.resolved_strategy, EnvelopeStrategy::Exhaustive);
    assert!(auto.bma_is_exact);
    assert_eq!(auto.best_combo, exh.best_combo);
    assert_close(
        auto.penalized_nll,
        exh.penalized_nll,
        1e-9,
        1e-9,
        "EXT-01 Auto vs Exh pen_nll",
    );

    // Compact profile scan around r = -0.827: BnB best_fit must agree with Exhaustive (NOT -0.718!).
    let pts = [-1.2, -1.0, -0.85, -0.8, -0.6, -0.4];
    let scan_bnb = profile_envelope_1d(
        &model,
        "r",
        &pts,
        &[],
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(scan_bnb.best_fit.best_combo, exh.best_combo);
    assert_close(
        scan_bnb.best_fit.best_fit.point[r_idx],
        exh.best_fit.point[r_idx],
        1e-4,
        1e-4,
        "EXT-01 profile best r (BnB)",
    );
    assert!(!scan_bnb.bma_is_exact);
}

#[test]
fn ext01_all_gmn_orders_and_pulled_lnn_masked_and_unmasked() {
    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };

    for &(count_kind, mask_cnt, fix_pull) in &[
        ("gmn0", false, false),
        ("gmn1", false, false),
        ("gmn2", false, false),
        ("gmn3", false, false),
        ("gmn10", false, false),
        ("gmn0", true, false),
        ("gmn1", true, false),
        ("gmn2", true, false),
        ("gmn3", true, false),
        ("gmn10", true, false),
        ("lnn", false, false),
        ("lnn", false, true),
        ("lnn", true, false),
        ("lnn", true, true),
    ] {
        let cfg = TwoCh {
            nbins: 30,
            b_bumps: vec![(125.0, -140.0)],
            count: count_kind.into(),
            n_a: 2,
            dfa: 0.1,
            mask_cnt,
            ..TwoCh::default()
        };
        let mut model = cfg.build();
        // Pull gobs of lnN nuisance away from initial when testing pulled lnN.
        if count_kind == "lnn" && fix_pull {
            if let Some(fi) = model.base.index("fake_stat0") {
                model.base.gobs[fi] = 2.5;
            }
        }
        let fixed: Vec<(String, f64)> = if count_kind == "lnn" && fix_pull {
            vec![("fake_stat0".to_string(), -1.5)]
        } else {
            Vec::new()
        };

        let exh = fit_discrete_with(
            &model,
            &fixed,
            None,
            &opts,
            EnvelopeStrategy::Exhaustive,
            &hep_combine::quiet,
        )
        .unwrap();
        let bnb = fit_discrete_with(
            &model,
            &fixed,
            None,
            &opts,
            EnvelopeStrategy::BranchAndBound,
            &hep_combine::quiet,
        )
        .unwrap();

        assert_close(
            bnb.penalized_nll,
            exh.penalized_nll,
            1e-5,
            1e-6,
            &format!("EXT-01 ({count_kind}, mask={mask_cnt}, pull={fix_pull}) pen_nll"),
        );
        assert_eq!(
            bnb.best_combo, exh.best_combo,
            "EXT-01 ({count_kind}, mask={mask_cnt}, pull={fix_pull}): winner mismatch"
        );
        assert!(
            !bnb.warnings.iter().any(|w| w.contains("violation")),
            "EXT-01 ({count_kind}, mask={mask_cnt}, pull={fix_pull}) had bound violation: {:?}",
            bnb.warnings
        );
    }
}

// ============================================================================
// 2. EXT-02 Counterexample (Multimodal Floating MH) & Off-Center Bump
// ============================================================================

#[test]
fn ext02_counterexample_multimodal_floating_mh_exact_winner() {
    // Exact EXT-02 counterexample from 06_EXTERNAL_META_REVIEW.md §7.3:
    // mh_float=1 mh_init=122 siga=1 sa=150 a_bumps=121:80,130:150 sigb=4 sb=600 b_bumps=130:600 fa=0.34
    let cfg = TwoCh {
        mh_float: true,
        mh_init: 122.0,
        siga: 1.0,
        sa: 150.0,
        a_bumps: vec![(121.0, 80.0), (130.0, 150.0)],
        sigb: 4.0,
        sb: 600.0,
        b_bumps: vec![(130.0, 600.0)],
        fa: 0.34,
        ..TwoCh::default()
    };
    let model = cfg.build();
    assert_eq!(model.total_combinations(), 4);

    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let exh = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();

    // Exhaustive reference from §7.3: winner [1, 0], pen_nll ≈ 6.964881 (NOT [0, 0] / 11.390020!).
    assert_eq!(exh.best_combo, vec![1, 0]);
    assert_close(
        exh.penalized_nll,
        6.964881,
        1e-3,
        1e-4,
        "EXT-02 Exh pen_nll",
    );

    assert_eq!(
        bnb.best_combo,
        vec![1, 0],
        "EXT-02: BranchAndBound picked {:?} (pen={:.6}) instead of [1, 0] (pen={:.6})",
        bnb.best_combo,
        bnb.penalized_nll,
        exh.penalized_nll
    );
    assert_close(
        bnb.penalized_nll,
        exh.penalized_nll,
        1e-5,
        1e-6,
        "EXT-02 BnB vs Exh pen_nll",
    );
    assert!(
        !bnb.warnings.iter().any(|w| w.contains("violation")),
        "EXT-02 multi-start should find global sub-fit minimum without violation: {:?}",
        bnb.warnings
    );

    // Harder off-center variant: second bump at MH = 138.5 (away from range midpoint 130.0!).
    let cfg_offcenter = TwoCh {
        mh_float: true,
        mh_init: 121.5,
        siga: 1.0,
        sa: 150.0,
        a_bumps: vec![(121.0, 80.0), (138.5, 170.0)],
        sigb: 4.0,
        sb: 600.0,
        b_bumps: vec![(138.5, 600.0)],
        fa: 0.34,
        ..TwoCh::default()
    };
    let model2 = cfg_offcenter.build();
    let exh2 = fit_discrete_with(
        &model2,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb2 = fit_discrete_with(
        &model2,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        bnb2.penalized_nll <= exh2.penalized_nll + 1e-4,
        "EXT-02 off-center: BnB ({:.6}) worse than Exh ({:.6})",
        bnb2.penalized_nll,
        exh2.penalized_nll
    );
}

// ============================================================================
// 3. EXT-09 Generic Randomized Property Test: BranchAndBound vs Exhaustive (36 models)
// ============================================================================

#[derive(Clone, Copy)]
enum RandCand {
    Exp,
    Pow,
    Bern1,
    Bern2,
    Cheb2,
    Laurent2,
}

fn add_rand_candidate(
    base: &mut ParametricModel,
    tag: &str,
    lo: f64,
    hi: f64,
    kind: RandCand,
) -> DiscreteCandidate {
    match kind {
        RandCand::Exp => {
            let p = base
                .add_param(format!("lam_{tag}"), -0.03, (-0.5, -1e-4))
                .unwrap();
            DiscreteCandidate::new(
                "exp",
                Pdf::Exponential(Exponential {
                    obs_idx: 0,
                    lambda: ParamRef::Param(p),
                }),
            )
        }
        RandCand::Pow => {
            let p = base
                .add_param(format!("alp_{tag}"), -4.0, (-25.0, -0.05))
                .unwrap();
            DiscreteCandidate::new(
                "pow",
                Pdf::PowerLaw(PowerLaw {
                    obs_idx: 0,
                    alpha: ParamRef::Param(p),
                }),
            )
        }
        RandCand::Bern1 => {
            let c0 = base.add_constant_param(format!("b1c0_{tag}"), 1.0).unwrap();
            let c1 = base
                .add_param(format!("b1c1_{tag}"), 0.35, (1e-3, 15.0))
                .unwrap();
            DiscreteCandidate::new(
                "bern1",
                Pdf::Bernstein(Bernstein {
                    obs_idx: 0,
                    x_min: lo,
                    x_max: hi,
                    coeffs: vec![ParamRef::Param(c0), ParamRef::Param(c1)],
                    squared_coeffs: false,
                }),
            )
        }
        RandCand::Bern2 => {
            let c0 = base.add_constant_param(format!("b2c0_{tag}"), 1.0).unwrap();
            let c1 = base
                .add_param(format!("b2c1_{tag}"), 0.6, (1e-3, 15.0))
                .unwrap();
            let c2 = base
                .add_param(format!("b2c2_{tag}"), 0.25, (1e-3, 15.0))
                .unwrap();
            DiscreteCandidate::new(
                "bern2",
                Pdf::Bernstein(Bernstein {
                    obs_idx: 0,
                    x_min: lo,
                    x_max: hi,
                    coeffs: vec![
                        ParamRef::Param(c0),
                        ParamRef::Param(c1),
                        ParamRef::Param(c2),
                    ],
                    squared_coeffs: false,
                }),
            )
        }
        RandCand::Cheb2 => {
            let c1 = base
                .add_param(format!("ch1_{tag}"), -0.4, (-0.95, 0.95))
                .unwrap();
            let c2 = base
                .add_param(format!("ch2_{tag}"), 0.15, (-0.95, 0.95))
                .unwrap();
            DiscreteCandidate::new(
                "cheb2",
                Pdf::Chebychev(Chebychev {
                    obs_idx: 0,
                    x_min: lo,
                    x_max: hi,
                    coeffs: vec![ParamRef::Param(c1), ParamRef::Param(c2)],
                }),
            )
        }
        RandCand::Laurent2 => {
            let c0 = base.add_constant_param(format!("la0_{tag}"), 1.0).unwrap();
            let c1 = base
                .add_param(format!("la1_{tag}"), 0.2, (1e-4, 20.0))
                .unwrap();
            DiscreteCandidate::new(
                "laurent2",
                Pdf::Laurent(Laurent {
                    obs_idx: 0,
                    coeffs: vec![ParamRef::Param(c0), ParamRef::Param(c1)],
                    powers: Laurent::cms_default_powers(2),
                }),
            )
        }
    }
}

fn build_random_property_model(seed: u64) -> (DiscreteModel, Vec<(String, f64)>, String) {
    let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xE909_A55E);
    let lo = 100.0_f64;
    let hi = 160.0_f64;
    let n_bins = 16 + ((rng.uniform() * 9.0) as usize).min(8); // 16..=24 bins
    let edges: Vec<f64> = (0..=n_bins)
        .map(|i| lo + (hi - lo) * (i as f64) / (n_bins as f64))
        .collect();

    let n_cat = 2 + ((rng.uniform() * 2.0) as usize).min(1); // 2 or 3 categories
    let family = match seed % 6 {
        0 => "plain",
        1 => "count_gmn",
        2 => "count_masked",
        3 => "pulled_lnn_formula",
        4 => "shared_nuis_negpoi",
        _ => "floating_mh",
    };

    let mut base = ParametricModel::new();
    let poi_bounds = if family == "shared_nuis_negpoi" {
        (-8.0, 8.0)
    } else {
        (-5.0, 10.0)
    };
    let r_idx = base.add_poi("r", 1.0, poi_bounds).unwrap();

    let lumi_idx = if family == "shared_nuis_negpoi"
        || family == "pulled_lnn_formula"
        || seed.is_multiple_of(3)
    {
        let l = base.add_param("lumi", 0.0, (-5.0, 5.0)).unwrap();
        let sig = if seed.is_multiple_of(2) { 1.0 } else { 0.4 };
        base.add_gaussian_constraint(l, 0.0, sig).unwrap();
        if family == "shared_nuis_negpoi" {
            base.gobs[l] = if seed.is_multiple_of(4) { 1.2 } else { -0.9 };
        }
        Some(l)
    } else {
        None
    };

    let mean_ref = if family == "floating_mh" {
        let mh = base.add_param("MH", 122.0, (112.0, 145.0)).unwrap();
        ParamRef::Param(mh)
    } else {
        ParamRef::Const(125.0)
    };

    let cand_pool = [
        RandCand::Exp,
        RandCand::Pow,
        RandCand::Bern1,
        RandCand::Bern2,
        RandCand::Cheb2,
        RandCand::Laurent2,
    ];
    let mut slots = Vec::new();
    let true_mh = if family == "floating_mh" {
        118.0 + (rng.uniform() * 20.0)
    } else {
        125.0
    };

    for ci in 0..n_cat {
        let n_bkg = 400.0 + (rng.uniform() * 1200.0).round();
        let f_exp = 0.2 + 0.6 * rng.uniform();
        let lam_true = -0.02 - 0.025 * rng.uniform();
        let alp_true = -3.0 - 2.5 * rng.uniform();

        let e_true = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(lam_true),
        });
        let p_true = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Const(alp_true),
        });
        let (pe, _) = e_true.bin_integrals_and_grad(&edges, &[]).unwrap();
        let (pp, _) = p_true.bin_integrals_and_grad(&edges, &[]).unwrap();

        let sig_sigma = if family == "floating_mh" && ci == 0 {
            1.4
        } else {
            2.2
        };
        let g_true = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(true_mh),
            sigma: ParamRef::Const(sig_sigma),
        });
        let (pg, _) = g_true.bin_integrals_and_grad(&edges, &[]).unwrap();
        let sig_amp = if family == "shared_nuis_negpoi" {
            -40.0 + 90.0 * rng.uniform()
        } else {
            25.0 + 60.0 * rng.uniform()
        };

        let mut counts: Vec<f64> = (0..n_bins)
            .map(|b| (n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]) + sig_amp * pg[b]).max(0.5))
            .collect();

        // Add a secondary bump in cat0 for floating_mh to create genuine multimodality!
        if family == "floating_mh" && ci == 0 {
            let bump2_m = if true_mh > 128.0 { 119.0 } else { 137.0 };
            let g2 = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(bump2_m),
                sigma: ParamRef::Const(1.4),
            });
            let (pg2, _) = g2.bin_integrals_and_grad(&edges, &[]).unwrap();
            for b in 0..n_bins {
                counts[b] += 40.0 * pg2[b];
            }
        }

        let nb_idx = base
            .add_param(format!("nbkg_c{ci}"), n_bkg, (1.0, 20.0 * n_bkg))
            .unwrap();
        let sig_s = 25.0 + 30.0 * (ci as f64);
        let sig_yield = match lumi_idx {
            Some(l) => {
                let kappa = if ci % 2 == 0 { 0.08 } else { -0.06 };
                ParamRef::from_expr_str(
                    &format!("{sig_s} * @0 * exp({kappa} * @1)"),
                    vec![r_idx, l],
                )
                .unwrap()
            }
            None => ParamRef::from_expr_str(&format!("{sig_s} * @0"), vec![r_idx]).unwrap(),
        };

        let n_cands = if n_cat == 3 {
            2
        } else {
            2 + ((rng.uniform() * 2.0) as usize).min(1) // 2 or 3 candidates
        };
        let offset = ((rng.uniform() * cand_pool.len() as f64) as usize).min(cand_pool.len() - 1);
        let mut cands = Vec::with_capacity(n_cands);
        for k in 0..n_cands {
            let kind = cand_pool[(offset + k) % cand_pool.len()];
            cands.push(add_rand_candidate(
                &mut base,
                &format!("c{ci}_k{k}"),
                lo,
                hi,
                kind,
            ));
        }

        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: mean_ref.clone(),
            sigma: ParamRef::Const(sig_sigma),
        });
        let init_bkg_pdf = cands[0].pdf.clone();
        let data = BinnedParametricData::new(format!("m_c{ci}"), edges.clone(), counts).unwrap();
        base.add_channel(ParametricChannel::BinnedParametric {
            name: format!("cat{ci}"),
            observable: format!("m_c{ci}"),
            bin_edges: edges.clone(),
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: sig_pdf,
                    yield_ref: sig_yield,
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: init_bkg_pdf,
                    yield_ref: ParamRef::Param(nb_idx),
                    is_signal: false,
                },
            ],
            data,
            masked: false,
        })
        .unwrap();
        slots.push(DiscreteSlot::new(format!("pdfindex_c{ci}"), ci, 1, cands));
    }

    // Add counting channel (gmN N in {0,1,2,3,10} or pulled lnN), masked or unmasked.
    let mut fixed = Vec::new();
    if matches!(family, "count_gmn" | "count_masked" | "pulled_lnn_formula") {
        let gmn_orders = [0u32, 1, 2, 3, 10];
        let is_lnn = family == "pulled_lnn_formula";
        let mask_cnt = family == "count_masked" || (is_lnn && seed.is_multiple_of(2));
        let alpha = 0.6_f64;
        let (rate, nuis) = if is_lnn {
            (alpha, "fake_stat0 lnN - - 1.5\n".to_string())
        } else {
            let k = gmn_orders[(seed as usize) % gmn_orders.len()];
            (
                alpha * k as f64,
                format!("fake_stat0 gmN {k} - - {alpha}\n"),
            )
        };
        let card_text = format!(
            "imax 1\njmax 2\nkmax 1\nbin cnt\nobservation 4\nbin cnt cnt cnt\nprocess sig zz fake0\nprocess 0 1 2\nrate 0.5 3.0 {rate}\n{nuis}"
        );
        let card = hep_combine::datacard::parse("prop_cnt.txt", &card_text).unwrap();
        let cnt = hep_combine::model::Model::new(&card, None).unwrap();
        base.add_binned_template("cnt", cnt).unwrap();
        if mask_cnt {
            assert!(base.set_channel_masked("cnt", true));
        }
        if is_lnn {
            if let Some(fi) = base.index("fake_stat0") {
                base.gobs[fi] = 1.8;
                if seed % 4 == 3 {
                    fixed.push(("fake_stat0".to_string(), -0.7));
                }
            }
            if let Some(l) = lumi_idx {
                let expr = hep_combine::formula::parse("@0 - 0.6").unwrap();
                base.add_formula_constraint("fc_lumi", expr, vec![l], 0.8)
                    .unwrap();
            }
        }
    }

    if seed.is_multiple_of(5) {
        fixed.push(("r".to_string(), 0.5));
    }

    let dm = DiscreteModel::new(base, slots).unwrap();
    (dm, fixed, format!("{family}:s{seed}"))
}

#[test]
fn ext09_property_bnb_matches_exhaustive_on_36_randomized_models() {
    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };

    for seed in 1..=36u64 {
        let (model, fixed, label) = build_random_property_model(seed);
        let exh = fit_discrete_with(
            &model,
            &fixed,
            None,
            &opts,
            EnvelopeStrategy::Exhaustive,
            &hep_combine::quiet,
        )
        .unwrap_or_else(|e| panic!("{label}: Exhaustive failed: {e}"));
        let bnb = fit_discrete_with(
            &model,
            &fixed,
            None,
            &opts,
            EnvelopeStrategy::BranchAndBound,
            &hep_combine::quiet,
        )
        .unwrap_or_else(|e| panic!("{label}: BranchAndBound failed: {e}"));

        assert!(
            exh.penalized_nll.is_finite() && bnb.penalized_nll.is_finite(),
            "{label}: non-finite penalized NLL (exh={}, bnb={})",
            exh.penalized_nll,
            bnb.penalized_nll
        );
        // BnB must NEVER return a worse penalized NLL than Exhaustive!
        assert!(
            bnb.penalized_nll <= exh.penalized_nll + 1e-4,
            "{label} (combos={}): BranchAndBound pen_nll ({:.6}, {:?}) worse than Exhaustive ({:.6}, {:?}) by {:+.3e} (warnings: {:?})",
            model.total_combinations(),
            bnb.penalized_nll,
            bnb.best_combo,
            exh.penalized_nll,
            exh.best_combo,
            bnb.penalized_nll - exh.penalized_nll,
            bnb.warnings
        );
    }
}

// ============================================================================
// 4. EXT-10: Auto Strategy Threshold & BMA Strategy Honesty
// ============================================================================

#[test]
fn ext10_auto_threshold_and_bma_strategy_honesty() {
    // 1. Auto resolves to Exhaustive up to 2,048 combinations, and CoordDescent above 2,048.
    assert_eq!(
        EnvelopeStrategy::Auto.resolve(1),
        EnvelopeStrategy::Exhaustive
    );
    assert_eq!(
        EnvelopeStrategy::Auto.resolve(64),
        EnvelopeStrategy::Exhaustive
    );
    assert_eq!(
        EnvelopeStrategy::Auto.resolve(65),
        EnvelopeStrategy::Exhaustive
    );
    assert_eq!(
        EnvelopeStrategy::Auto.resolve(256),
        EnvelopeStrategy::Exhaustive
    );
    assert_eq!(
        EnvelopeStrategy::Auto.resolve(2048),
        EnvelopeStrategy::Exhaustive
    );
    assert_eq!(
        EnvelopeStrategy::Auto.resolve(2049),
        EnvelopeStrategy::CoordDescent
    );
    assert!(!EnvelopeStrategy::Exhaustive.is_heuristic());
    assert!(!EnvelopeStrategy::BranchAndBound.is_heuristic());
    assert!(EnvelopeStrategy::CoordDescent.is_heuristic());

    // 2. On an 8-combo model (3 categories x 2 candidates), compare Auto / Exhaustive / BnB / CoordDescent.
    let cfg = TwoCh {
        nbins: 30,
        b_bumps: vec![(125.0, -140.0)],
        n_a: 2,
        dfa: 0.1,
        ..TwoCh::default()
    };
    let model = cfg.build();
    assert_eq!(model.total_combinations(), 8);

    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let auto = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Auto,
        &hep_combine::quiet,
    )
    .unwrap();
    let exh = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    let cd = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::CoordDescent,
        &hep_combine::quiet,
    )
    .unwrap();

    // Auto (<= 2048) -> Exhaustive, exact BMA, zero warnings!
    assert_eq!(auto.resolved_strategy, EnvelopeStrategy::Exhaustive);
    assert!(!auto.is_heuristic);
    assert!(auto.bma_is_exact);
    assert!(auto.warnings.is_empty());
    assert_eq!(auto.candidates_evaluated, 8);
    assert_close(
        auto.bma_free_energy(),
        exh.bma_free_energy(),
        1e-12,
        1e-12,
        "Auto vs Exh BMA free energy",
    );

    // Exhaustive -> exact BMA, zero warnings.
    assert_eq!(exh.resolved_strategy, EnvelopeStrategy::Exhaustive);
    assert!(!exh.is_heuristic);
    assert!(exh.bma_is_exact);
    assert!(exh.warnings.is_empty());

    // BranchAndBound -> non-heuristic, bma_is_exact = false with explicit BMA subset warning.
    assert_eq!(bnb.resolved_strategy, EnvelopeStrategy::BranchAndBound);
    assert!(!bnb.is_heuristic);
    assert!(!bnb.bma_is_exact);
    assert!(
        bnb.warnings.iter().any(|w| w.contains("BMA")),
        "BranchAndBound must warn about subset BMA, got: {:?}",
        bnb.warnings
    );

    // CoordDescent -> heuristic = true, bma_is_exact = false, explicit heuristic + BMA warnings.
    assert_eq!(cd.resolved_strategy, EnvelopeStrategy::CoordDescent);
    assert!(cd.is_heuristic);
    assert!(!cd.bma_is_exact);
    assert!(
        cd.warnings.iter().any(|w| w.contains("heuristic")),
        "CoordDescent must warn that it is heuristic, got: {:?}",
        cd.warnings
    );
    assert!(
        cd.warnings.iter().any(|w| w.contains("BMA")),
        "CoordDescent must warn about subset BMA, got: {:?}",
        cd.warnings
    );

    // 3. Profile envelope scan metadata & JSON honesty.
    let pts = [-1.0, -0.5, 0.0];
    let scan_exh = profile_envelope_1d(
        &model,
        "r",
        &pts,
        &[],
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(scan_exh.resolved_strategy, EnvelopeStrategy::Exhaustive);
    assert!(scan_exh.bma_is_exact);
    assert!(scan_exh.warnings.is_empty());

    let scan_bnb = profile_envelope_1d(
        &model,
        "r",
        &pts,
        &[],
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(scan_bnb.resolved_strategy, EnvelopeStrategy::BranchAndBound);
    assert!(!scan_bnb.bma_is_exact);
    assert!(!scan_bnb.warnings.is_empty());
    let jv: serde_json::Value = serde_json::from_str(&scan_bnb.to_json()).unwrap();
    assert_eq!(jv["resolved_strategy"], "BranchAndBound");
    assert_eq!(jv["is_heuristic"], false);
    assert_eq!(jv["bma_is_exact"], false);
    assert!(!jv["warnings"].as_array().unwrap().is_empty());

    // 4. Runtime Auto > 2048 combinations (12 masked categories x 2 candidates = 4096 combos -> fast CoordDescent).
    let edges = vec![100.0, 140.0, 180.0];
    let mut big_base = ParametricModel::new();
    let r_idx = big_base.add_poi("r", 1.0, (-5.0, 5.0)).unwrap();
    let mut big_slots = Vec::new();
    for ci in 0..12 {
        let nb = big_base
            .add_param(format!("nb_{ci}"), 100.0, (1.0, 1000.0))
            .unwrap();
        let lam = big_base
            .add_param(format!("lam_{ci}"), -0.02, (-0.5, -1e-4))
            .unwrap();
        let alp = big_base
            .add_param(format!("alp_{ci}"), -3.0, (-20.0, -0.1))
            .unwrap();
        let sig_pdf = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(125.0),
            sigma: ParamRef::Const(2.0),
        });
        let exp_pdf = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Param(lam),
        });
        let pow_pdf = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Param(alp),
        });
        let data =
            BinnedParametricData::new(format!("x_{ci}"), edges.clone(), vec![55.0, 45.0]).unwrap();
        // Keep channel 0 unmasked and channels 1..12 masked so 4096-combo CoordDescent finishes in < 50 ms!
        big_base
            .add_channel(ParametricChannel::BinnedParametric {
                name: format!("c{ci}"),
                observable: format!("x_{ci}"),
                bin_edges: edges.clone(),
                components: vec![
                    ParamComponent {
                        name: "sig".into(),
                        pdf: sig_pdf,
                        yield_ref: ParamRef::from_expr_str("10.0 * @0", vec![r_idx]).unwrap(),
                        is_signal: true,
                    },
                    ParamComponent {
                        name: "bkg".into(),
                        pdf: exp_pdf.clone(),
                        yield_ref: ParamRef::Param(nb),
                        is_signal: false,
                    },
                ],
                data,
                masked: ci > 0,
            })
            .unwrap();
        big_slots.push(DiscreteSlot::new(
            format!("idx_{ci}"),
            ci,
            1,
            vec![
                DiscreteCandidate::new("exp", exp_pdf),
                DiscreteCandidate::new("pow", pow_pdf),
            ],
        ));
    }
    let big_model = DiscreteModel::new(big_base, big_slots).unwrap();
    assert_eq!(big_model.total_combinations(), 4096);

    let big_res =
        fit_discrete(&big_model, &[], EnvelopeStrategy::Auto, &hep_combine::quiet).unwrap();
    assert_eq!(big_res.resolved_strategy, EnvelopeStrategy::CoordDescent);
    assert!(big_res.is_heuristic);
    assert!(!big_res.bma_is_exact);
    assert!(
        big_res
            .warnings
            .iter()
            .any(|w| w.contains("Auto strategy resolved to heuristic CoordDescent")),
        "expected Auto->CoordDescent warning, got: {:?}",
        big_res.warnings
    );
}

// ============================================================================
// 5. REV-STAT-03: Discrete envelope_limits with --rule Pmu & signal_for_expected
// ============================================================================

fn build_small_discrete_limit_model() -> DiscreteModel {
    let edges: Vec<f64> = (0..=25).map(|i| 105.0 + 2.0 * i as f64).collect();
    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (0.0, 10.0)).unwrap();
    let nb_idx = base.add_param("nbkg", 600.0, (1.0, 5000.0)).unwrap();
    let lam_idx = base.add_param("lam", -0.03, (-0.5, -1e-4)).unwrap();
    let alp_idx = base.add_param("alp", -4.0, (-20.0, -0.05)).unwrap();

    let sig_pdf = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let exp_pdf = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_idx),
    });
    let pow_pdf = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alp_idx),
    });

    let e_const = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.03),
    });
    let g_const = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let (pe, _) = e_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let (pg, _) = g_const.bin_integrals_and_grad(&edges, &[]).unwrap();
    let counts: Vec<f64> = (0..25).map(|b| 600.0 * pe[b] + 25.0 * pg[b]).collect();

    let data = BinnedParametricData::new("mgg", edges.clone(), counts).unwrap();
    base.add_channel(ParametricChannel::BinnedParametric {
        name: "cat0".into(),
        observable: "mgg".into(),
        bin_edges: edges,
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf,
                yield_ref: ParamRef::from_expr_str("40.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: exp_pdf.clone(),
                yield_ref: ParamRef::Param(nb_idx),
                is_signal: false,
            },
        ],
        data,
        masked: false,
    })
    .unwrap();

    let slot = DiscreteSlot::new(
        "pdfindex_cat0",
        0,
        1,
        vec![
            DiscreteCandidate::new("exp", exp_pdf),
            DiscreteCandidate::new("pow", pow_pdf),
        ],
    );
    DiscreteModel::new(base, vec![slot]).unwrap()
}

#[test]
fn rev_stat_03_discrete_envelope_limits_pmu_and_injected_signal() {
    let model = build_small_discrete_limit_model();

    // 1. 95% CL --rule Pmu (qtilde = true, native !legacy_pmu_compat):
    //    exp-2 has s_q = -0.31511 <= 0 -> exact 0.0 (never squared into > 0!), monotonic bands.
    let lim_95 = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_blind(true),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(lim_95.expected[0], 0.0, 1e-12, 0.0, "Pmu 95% exp-2 == 0.0");
    assert!(
        lim_95.expected.windows(2).all(|w| w[1] > w[0]),
        "Pmu 95% bands must be strictly increasing: {:?}",
        lim_95.expected
    );

    // 2. 90% CL --rule Pmu (qtilde = true, native !legacy_pmu_compat):
    //    previously inverted (exp-2 > exp-1)! Now exp-2 == 0.0 < exp-1 < exp0 < exp+1 < exp+2.
    let lim_90 = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_cl(0.90)
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_blind(true),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(lim_90.expected[0], 0.0, 1e-12, 0.0, "Pmu 90% exp-2 == 0.0");
    assert!(lim_90.expected[1] > 0.0, "Pmu 90% exp-1 must be > 0");
    assert!(
        lim_90.expected.windows(2).all(|w| w[1] > w[0]),
        "Pmu 90% bands must NOT be inverted: {:?}",
        lim_90.expected
    );

    // 3. legacy_pmu_compat = true preserves Combine's legacy squared branch (> 0 for exp-2).
    let lim_95_legacy = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_blind(true)
            .with_legacy_pmu_compat(true),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        lim_95_legacy.expected[0] > 0.0,
        "legacy_pmu_compat=true must reproduce Combine's positive squared exp-2, got {}",
        lim_95_legacy.expected[0]
    );
    // Median & upward quantiles (s_q > 0) must agree to brentq root tolerance (1e-7)
    // between native and sequential-upward legacy search!
    for q in 1..5 {
        assert_close(
            lim_95.expected[q],
            lim_95_legacy.expected[q],
            1e-7,
            1e-7,
            &format!("Pmu 95% q={q} native vs legacy"),
        );
    }

    // 4. signal_for_expected > 0 + --rule Pmu + qtilde = true where q_A(0) < s_q^2:
    //    must saturate at 0.0, NEVER fall through to bracket_above and return > mu0!
    let mu_small = 0.05;
    let lim_inj_sat = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_cl(0.90)
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_blind(true)
            .with_signal_for_expected(mu_small),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_close(
        lim_inj_sat.expected[0],
        0.0,
        1e-12,
        0.0,
        "Pmu mu0=0.05 saturated exp-2 == 0.0 (no right-side fallthrough)",
    );
    assert!(
        lim_inj_sat.expected.windows(2).all(|w| w[1] >= w[0]),
        "mu0=0.05 bands must be monotonic: {:?}",
        lim_inj_sat.expected
    );

    // 5. signal_for_expected > 0 + --rule Pmu + qtilde = true where q_A(0) > s_q^2:
    //    must find exact left-side crossing in (0.0, mu0)!
    let mu_big = 2.0;
    let lim_inj_left = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_cl(0.95)
            .with_qtilde(true)
            .with_rule(LimitRule::Pmu)
            .with_blind(true)
            .with_signal_for_expected(mu_big),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        lim_inj_left.expected[0] > 0.0 && lim_inj_left.expected[0] < mu_big,
        "Pmu mu0=2.0 exp-2 must lie strictly in (0, mu0), got {:?}",
        lim_inj_left.expected
    );
    assert!(
        lim_inj_left.expected.windows(2).all(|w| w[1] > w[0]),
        "Pmu mu0=2.0 bands must be strictly increasing: {:?}",
        lim_inj_left.expected
    );

    // 6. signal_for_expected > 0 + --rule Pmu + qtilde = false with s_q < 0:
    //    must search strictly left of best_r (never fall through to > mu0)!
    let lim_inj_q0 = envelope_limits(
        &model,
        &LimitsOptions::default()
            .with_cl(0.90)
            .with_qtilde(false)
            .with_rule(LimitRule::Pmu)
            .with_blind(true)
            .with_signal_for_expected(mu_small),
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        lim_inj_q0.expected[0] < mu_small,
        "Pmu qtilde=false mu0=0.05 exp-2 must lie strictly left of mu0, got {:?}",
        lim_inj_q0.expected
    );
    assert!(
        lim_inj_q0.expected.windows(2).all(|w| w[1] > w[0]),
        "Pmu qtilde=false mu0=0.05 bands must be strictly increasing: {:?}",
        lim_inj_q0.expected
    );
}

#[test]
fn ext02_two_slots_on_same_channel_soundness() {
    // Two discrete background slots attached to the SAME channel (multimodal two-component
    // background, as flagged in findings/b3bnb.md Step 2) plus a second discrete channel.
    let lo = 100.0_f64;
    let hi = 160.0_f64;
    let n_bins = 24usize;
    let edges: Vec<f64> = (0..=n_bins)
        .map(|i| lo + (hi - lo) * (i as f64) / (n_bins as f64))
        .collect();

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-5.0, 10.0)).unwrap();

    // Channel 0: signal + TWO discrete background components (slot 0 on comp 1, slot 1 on comp 2).
    let e_a = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Const(-0.045),
    });
    let p_b = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Const(-3.2),
    });
    let g_sig = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    let (pea, _) = e_a.bin_integrals_and_grad(&edges, &[]).unwrap();
    let (ppb, _) = p_b.bin_integrals_and_grad(&edges, &[]).unwrap();
    let (pg, _) = g_sig.bin_integrals_and_grad(&edges, &[]).unwrap();
    let counts0: Vec<f64> = (0..n_bins)
        .map(|b| 600.0 * pea[b] + 400.0 * ppb[b] + 35.0 * pg[b])
        .collect();

    let nb0_a = base.add_param("nb0_a", 600.0, (1.0, 10000.0)).unwrap();
    let nb0_b = base.add_param("nb0_b", 400.0, (1.0, 10000.0)).unwrap();
    let cands_0a = vec![
        add_rand_candidate(&mut base, "c0a_exp", lo, hi, RandCand::Exp),
        add_rand_candidate(&mut base, "c0a_pow", lo, hi, RandCand::Pow),
    ];
    let cands_0b = vec![
        add_rand_candidate(&mut base, "c0b_exp", lo, hi, RandCand::Exp),
        add_rand_candidate(&mut base, "c0b_bern2", lo, hi, RandCand::Bern2),
    ];
    let sig_pdf0 = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    base.add_channel(ParametricChannel::BinnedParametric {
        name: "cat0".into(),
        observable: "m0".into(),
        bin_edges: edges.clone(),
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf0,
                yield_ref: ParamRef::from_expr_str("35.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg_a".into(),
                pdf: cands_0a[0].pdf.clone(),
                yield_ref: ParamRef::Param(nb0_a),
                is_signal: false,
            },
            ParamComponent {
                name: "bkg_b".into(),
                pdf: cands_0b[0].pdf.clone(),
                yield_ref: ParamRef::Param(nb0_b),
                is_signal: false,
            },
        ],
        data: BinnedParametricData::new("m0", edges.clone(), counts0).unwrap(),
        masked: false,
    })
    .unwrap();

    // Channel 1: signal + single discrete background slot.
    let counts1: Vec<f64> = (0..n_bins).map(|b| 800.0 * ppb[b] + 25.0 * pg[b]).collect();
    let nb1 = base.add_param("nb1", 800.0, (1.0, 10000.0)).unwrap();
    let cands_1 = vec![
        add_rand_candidate(&mut base, "c1_exp", lo, hi, RandCand::Exp),
        add_rand_candidate(&mut base, "c1_pow", lo, hi, RandCand::Pow),
        add_rand_candidate(&mut base, "c1_bern2", lo, hi, RandCand::Bern2),
    ];
    let sig_pdf1 = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Const(125.0),
        sigma: ParamRef::Const(2.0),
    });
    base.add_channel(ParametricChannel::BinnedParametric {
        name: "cat1".into(),
        observable: "m1".into(),
        bin_edges: edges.clone(),
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_pdf1,
                yield_ref: ParamRef::from_expr_str("25.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: cands_1[0].pdf.clone(),
                yield_ref: ParamRef::Param(nb1),
                is_signal: false,
            },
        ],
        data: BinnedParametricData::new("m1", edges, counts1).unwrap(),
        masked: false,
    })
    .unwrap();

    let model = DiscreteModel::new(
        base,
        vec![
            DiscreteSlot::new("idx_0a", 0, 1, cands_0a),
            DiscreteSlot::new("idx_0b", 0, 2, cands_0b),
            DiscreteSlot::new("idx_1", 1, 1, cands_1),
        ],
    )
    .unwrap();
    assert_eq!(model.total_combinations(), 12);

    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let exh = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();

    assert!(
        bnb.penalized_nll <= exh.penalized_nll + 1e-4,
        "twoslot: BnB ({:.6}) worse than Exhaustive ({:.6})",
        bnb.penalized_nll,
        exh.penalized_nll
    );
}

// ============================================================================
// 8. EXT-42: Mutation-killing test forcing B&B leaf bound-violation fallback
// ============================================================================

#[test]
fn ext42_bnb_leaf_bound_violation_triggers_exhaustive_fallback() {
    // Construct a 2-channel, 4-combination model with a shared floating mass `MH` where:
    // - Channel A has an ultra-narrow signal (`sigma = 0.08`) and a strong narrow bump at
    //   `MH = 143.75` — dead midway between the 33-point 1D screening grid points (`142.5` and
    //   `145.0`, >= 15.6 sigma away from every screening point and >= 196 sigma from `mh_init = 128`).
    //   Its single-channel relaxation therefore misses the needle basin.
    // - Channel B has a wide bump at `143.75` (`sigma = 8.0`) and two discrete candidates on
    //   component 0: candidate 0 (default) is narrow (`sigma = 0.08`), so `default_combo = [0, 0]`
    //   stays near `MH = 128` without leaking `143.75` into the incumbent hint; candidate 1 is
    //   wide (`sigma = 8.0`), so on leaf `[0, 1]` Channel B smoothly pulls shared `MH` into
    //   `143.75`, lighting up Channel A's needle and driving the joint NLL far below
    //   `R_A + R_B`.
    // The B&B leaf lower-bound invariant check MUST catch this violation, emit a warning, and
    // fall back to `Exhaustive` to recover the exact winner (killing mutations that disable the
    // leaf bound-violation check).
    let lo = 100.0_f64;
    let hi = 180.0_f64;
    let nbins = 400usize;
    let edges: Vec<f64> = (0..=nbins)
        .map(|i| lo + (hi - lo) * (i as f64) / (nbins as f64))
        .collect();
    let m_anchor_a = 110.0_f64; // Exact 1D screening grid point (100 + 4*2.5) so R_A converges cleanly here.
    let m_init = 136.0_f64; // Away from m_anchor_a, within 1.3 sigma_wide of m_needle (146.25).
    let m_needle = 146.25_f64; // Dead midway between grid points 145.0 and 147.5 (>= 12.5 sigma away).
    let sig_narrow = 0.10_f64;
    let sig_wide = 8.0_f64;

    let make_counts = |n_bkg: f64, f_exp: f64, bumps: &[(f64, f64, f64)]| -> Vec<f64> {
        let e = Pdf::Exponential(Exponential {
            obs_idx: 0,
            lambda: ParamRef::Const(-0.03),
        });
        let p = Pdf::PowerLaw(PowerLaw {
            obs_idx: 0,
            alpha: ParamRef::Const(-4.0),
        });
        let (pe, _) = e.bin_integrals_and_grad(&edges, &[]).unwrap();
        let (pp, _) = p.bin_integrals_and_grad(&edges, &[]).unwrap();
        let mut c: Vec<f64> = (0..nbins)
            .map(|b| n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]))
            .collect();
        for &(m, s, y) in bumps {
            let g = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Const(m),
                sigma: ParamRef::Const(s),
            });
            let (pg, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
            for b in 0..nbins {
                c[b] += y * pg[b];
            }
        }
        c
    };

    let mut base = ParametricModel::new();
    let r_idx = base.add_poi("r", 1.0, (-5.0, 20.0)).unwrap();
    let mh_idx = base.add_param("MH", m_init, (lo, hi)).unwrap();

    // Channel A: narrow signal + discrete background [exp, pow].
    // Anchor bump at 110.0 (on the 33-pt grid) ensures R_A converges cleanly (finite lower bound)
    // at MH = 110.0 while missing the huge off-grid needle at 143.75, with zero trap at m_init = 136.
    let nb_a = base.add_param("nbkg_A", 5000.0, (1.0, 50000.0)).unwrap();
    let lam_a = base.add_param("lam_A", -0.03, (-0.5, -1e-4)).unwrap();
    let alp_a = base.add_param("alp_A", -4.0, (-30.0, -0.05)).unwrap();
    let exp_a = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_a),
    });
    let pow_a = Pdf::PowerLaw(PowerLaw {
        obs_idx: 0,
        alpha: ParamRef::Param(alp_a),
    });
    let sig_a = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(mh_idx),
        sigma: ParamRef::Const(sig_narrow),
    });
    let counts_a = make_counts(
        5000.0,
        0.2,
        &[
            (m_anchor_a, sig_narrow, 150.0),
            (m_needle, sig_narrow, 1200.0),
        ],
    );
    base.add_channel(ParametricChannel::BinnedParametric {
        name: "catA".into(),
        observable: "m_A".into(),
        bin_edges: edges.clone(),
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_a,
                yield_ref: ParamRef::from_expr_str("600.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: exp_a.clone(),
                yield_ref: ParamRef::Param(nb_a),
                is_signal: false,
            },
        ],
        data: BinnedParametricData::new("m_A", edges.clone(), counts_a).unwrap(),
        masked: false,
    })
    .unwrap();

    // Channel B: discrete signal [narrow (default), wide] + fixed-family exponential background.
    // Small narrow bump at m_init = 136 anchors default_combo = [0, 0] at 136; huge wide bump
    // at 143.75 slides leaf [0, 1] straight into Channel A's 143.75 needle!
    let nb_b = base.add_param("nbkg_B", 5000.0, (1.0, 50000.0)).unwrap();
    let lam_b = base.add_param("lam_B", -0.03, (-0.5, -1e-4)).unwrap();
    let exp_b = Pdf::Exponential(Exponential {
        obs_idx: 0,
        lambda: ParamRef::Param(lam_b),
    });
    let sig_b_narrow = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(mh_idx),
        sigma: ParamRef::Const(sig_narrow),
    });
    let sig_b_wide = Pdf::Gaussian(Gaussian {
        obs_idx: 0,
        mean: ParamRef::Param(mh_idx),
        sigma: ParamRef::Const(sig_wide),
    });
    let counts_b = make_counts(
        5000.0,
        1.0,
        &[(m_init, sig_narrow, 150.0), (m_needle, sig_wide, 3000.0)],
    );
    base.add_channel(ParametricChannel::BinnedParametric {
        name: "catB".into(),
        observable: "m_B".into(),
        bin_edges: edges.clone(),
        components: vec![
            ParamComponent {
                name: "sig".into(),
                pdf: sig_b_narrow.clone(),
                yield_ref: ParamRef::from_expr_str("500.0 * @0", vec![r_idx]).unwrap(),
                is_signal: true,
            },
            ParamComponent {
                name: "bkg".into(),
                pdf: exp_b,
                yield_ref: ParamRef::Param(nb_b),
                is_signal: false,
            },
        ],
        data: BinnedParametricData::new("m_B", edges, counts_b).unwrap(),
        masked: false,
    })
    .unwrap();

    let model = DiscreteModel::new(
        base,
        vec![
            DiscreteSlot::new(
                "idx_A",
                0,
                1,
                vec![
                    DiscreteCandidate::new("exp", exp_a),
                    DiscreteCandidate::new("pow", pow_a),
                ],
            ),
            DiscreteSlot::new(
                "idx_B",
                1,
                0,
                vec![
                    DiscreteCandidate::new("sig_narrow", sig_b_narrow),
                    DiscreteCandidate::new("sig_wide", sig_b_wide),
                ],
            ),
        ],
    )
    .unwrap();
    assert_eq!(model.total_combinations(), 4);

    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };
    let exh = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb = fit_discrete_with(
        &model,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();

    // Must detect the leaf lower-bound violation, warn loudly, and fall back to Exhaustive!
    assert!(
        bnb.warnings
            .iter()
            .any(|w| w.contains("lower-bound violation") && w.contains("falling back to Exhaustive")),
        "EXT-42: expected B&B leaf lower-bound violation fallback warning, got warnings={:?}, resolved={:?}, evals={}/4, exh=({:?}, pen={:.4}, MH={:.4}, r={:.4}), bnb=({:?}, pen={:.4}, MH={:.4}, r={:.4})",
        bnb.warnings,
        bnb.resolved_strategy,
        bnb.candidates_evaluated,
        exh.best_combo,
        exh.penalized_nll,
        exh.best_fit.point[mh_idx],
        exh.best_fit.point[r_idx],
        bnb.best_combo,
        bnb.penalized_nll,
        bnb.best_fit.point[mh_idx],
        bnb.best_fit.point[r_idx],
    );
    assert_eq!(
        bnb.resolved_strategy,
        EnvelopeStrategy::Exhaustive,
        "EXT-42: B&B leaf violation must resolve to Exhaustive fallback"
    );
    assert_eq!(
        bnb.best_combo, exh.best_combo,
        "EXT-42: fallback must recover Exhaustive winner {:?}, got {:?}",
        exh.best_combo, bnb.best_combo
    );
    assert_close(
        bnb.penalized_nll,
        exh.penalized_nll,
        1e-5,
        1e-6,
        "EXT-42 fallback pen_nll vs Exhaustive",
    );
}
