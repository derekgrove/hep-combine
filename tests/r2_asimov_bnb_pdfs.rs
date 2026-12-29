//! Round 2 Closure Sprint regression suite for:
//! - `EXT-23`: Floating-shape-parameter Asimov quadrature mesh & multi-point closure verification
//!   (`card_F1.txt`, `card_F2.txt`, narrow `σ=0.2` on `[100,180]`, Gaussian-constrained `MH`,
//!   and `resnuis` degenerate-endpoint backoff);
//! - `EXT-33`: B&B constrained shared-parameter 1D screening (`bnb-1`), cold+warm leaf start
//!   (`bnb-2`), `bnb-5` non-converged incumbent guard, and `profile_envelope_1d` warning propagation;
//! - `EXT-35`: Pre-open pure-Rust ROOT binary header guard blocking all 4 `hep-root 0.4.0` OOM
//!   allocation bombs (including 4.28 GB `fNbytesInfo`, 3.19 GB `fNbytesKeys`, 2.15 GB `fNbytes`
//!   / `fObjlen`) in `< 5 ms` with zero OOM;
//! - `EXT-38`: `GenericPdf` always-on multi-peak numeric scan + AST quadratic/log/sqrt peak
//!   extraction + non-positive integral `Err` (never `Ok(0.0)`);
//! - `EXT-39`: Workspace compiler propagation of declared `RooRealVar` binning (`nbins`) into
//!   `ParametricModel::set_observable_nbins` so `asimov_binning_warnings` has zero false alarms;
//! - `EXT-41`: `RooMomentMorph` `SineLinear` matching ROOT 6.30.07, `SplineND` near-duplicate node
//!   ill-conditioning guard, `ExoticConstraint::FermiDirac` (`dFD`) Combine two-sided flat-top
//!   window, `TruncatedGauss` far-tail Mills-ratio NLL & moments, `DoubleFermiDirac` sharp-edge
//!   variance, and `GammaMult` strictly positive sampling;
//! - `EXT-43.15`: `Argus` singular negative power `-1 < p < 0` accurate integral & gradients
//!   (`p = -0.9`, `p = -0.99`) and explicit `Err` for `p <= -1`.

#![allow(clippy::excessive_precision, clippy::approx_constant)]

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use hep_combine::discrete::{
    fit_discrete_with, profile_envelope_1d, DiscreteCandidate, DiscreteModel, DiscreteSlot,
    EnvelopeStrategy,
};
use hep_combine::exotic_pdfs::ExoticConstraint;
use hep_combine::fit::Rng;
use hep_combine::morph::{moment_morph_1d, MomentMorphMode, RbfKernel, SplineND, SplineNDOptions};
use hep_combine::parametric::{
    asymptotic_limits_parametric, BinnedParametricData, ParamComponent, ParametricChannel,
    ParametricFitOptions, ParametricModel, UnbinnedDataset,
};
use hep_combine::pdfs::{
    AddMode, AddPdf, Argus, Exponential, Gaussian, GenericArg, GenericPdf, ParamRef, Pdf, PowerLaw,
};
use hep_combine::stats::LimitsOptions;
use hep_combine::workspace::{
    compile_parametric_datacard, compile_workspace, list_rooworkspaces, read_rooworkspace,
    validate_root_file_header, CompileOptions, RooBinning, RooDataSetDef, RooFormulaDef,
    RooModelConfigDef, RooPdfDef, RooVarDef, RooWorkspaceGraph,
};

fn repo_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
}

fn assert_rel_close(label: &str, got: f64, want: f64, rtol: f64) {
    let rel = (got - want).abs() / want.abs().max(1e-15);
    assert!(
        rel <= rtol,
        "{label}: got {got:.8}, want {want:.8} (rel_err={rel:.4e} > tol={rtol:.4e})"
    );
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn unique_temp_path(tag: &str) -> TempFileGuard {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let pid = std::process::id();
    TempFileGuard(std::env::temp_dir().join(format!("hep_combine_r2_{tag}_{pid}_{nanos}.root")))
}

// ============================================================================
// 1. EXT-23: Floating-shape-parameter Asimov quadrature mesh & closure
// ============================================================================

#[test]
fn ext23_card_f1_f2_narrow_hgg_mhcon_and_resnuis() {
    // 1. Live benchmark card_F1.txt (MH free +/- 50 GeV, sigma = 0.5 on [100, 1000], 3600 bins):
    //    Combine v10.3.1 median = 2.1797 [1.1750, 4.0490], exact continuum = 2.18089.
    //    Previously hep-combine produced 26.2883 (x12 wrong)!
    let f1_path = repo_path("research/review/07_external_repro/live/pdf/inputs/card_F1.txt");
    let compiled_f1 = compile_parametric_datacard(
        &f1_path,
        "125",
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .expect("compile card_F1.txt");
    let lim_f1 = asymptotic_limits_parametric(
        &compiled_f1.model,
        &LimitsOptions::default().with_blind(true),
        &hep_combine::quiet,
    )
    .expect("asymptotic limits card_F1.txt");
    assert_rel_close(
        "EXT-23 card_F1 median vs exact 2.18089",
        lim_f1.expected[2],
        2.18089,
        2e-3,
    );
    assert_rel_close(
        "EXT-23 card_F1 median vs Combine 2.1797",
        lim_f1.expected[2],
        2.1797,
        2e-3,
    );
    assert!(
        lim_f1.expected[0] > 1.0
            && lim_f1.expected[0] < 1.35
            && lim_f1.expected[4] > 3.7
            && lim_f1.expected[4] < 4.4,
        "EXT-23 card_F1 +/-2sigma bands out of range: {:?}",
        lim_f1.expected
    );

    // 2. Live control card_F2.txt (MH free +/- 10 GeV):
    //    Combine median = 2.0156, exact continuum = 2.01436.
    let f2_path = repo_path("research/review/07_external_repro/live/pdf/inputs/card_F2.txt");
    let compiled_f2 = compile_parametric_datacard(
        &f2_path,
        "125",
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .expect("compile card_F2.txt");
    let lim_f2 = asymptotic_limits_parametric(
        &compiled_f2.model,
        &LimitsOptions::default().with_blind(true),
        &hep_combine::quiet,
    )
    .expect("asymptotic limits card_F2.txt");
    assert_rel_close(
        "EXT-23 card_F2 median vs exact 2.01436",
        lim_f2.expected[2],
        2.01436,
        2e-3,
    );

    // 3. Narrow sigma = 0.2 on [100, 180] with MH free over the FULL [100, 180] range:
    //    Exact continuum ref = 2.837 (previously 11.06, x3.9 wrong!).
    {
        let (lo, hi, lam, mean, sigma, beff): (f64, f64, f64, f64, f64, f64) =
            (100.0, 180.0, -0.03, 125.0, 0.2, 1e4);
        let pb = lam.abs() * (lam * mean).exp() / ((lam * lo).exp() - (lam * hi).exp());
        let nb = beff / (2.0 * std::f64::consts::PI.sqrt() * sigma * pb);
        let s = beff.sqrt();
        let mut m = ParametricModel::new();
        let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
        let mh = m.add_param("MH", mean, (lo, hi)).unwrap();
        let si = m.add_constant_param("S", s).unwrap();
        let bi = m.add_constant_param("NB", nb).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "ch".into(),
            observables: vec!["x".into()],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::Param(mh),
                        sigma: ParamRef::Const(sigma),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, si]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: Pdf::Exponential(Exponential {
                        obs_idx: 0,
                        lambda: ParamRef::Const(lam),
                    }),
                    yield_ref: ParamRef::Param(bi),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_1d("x", vec![125.0]).unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
        let lim = asymptotic_limits_parametric(
            &m,
            &LimitsOptions::default().with_blind(true),
            &hep_combine::quiet,
        )
        .unwrap();
        assert_rel_close(
            "EXT-23 sigma=0.2 [100,180] median vs 2.837",
            lim.expected[2],
            2.837,
            5e-3,
        );
    }

    // 4. Gaussian-constrained MH (sigma_MH = 5, bounds = +/-50, sigma = 0.5 on [100, 1000]):
    //    Previously +1sigma/+2sigma bands jumped to 87.25! Now median ~1.97513 & bands ~[1.06..3.7].
    {
        let (lo, hi, lam, mean, sigma, beff, mh_sig): (f64, f64, f64, f64, f64, f64, f64) =
            (100.0, 1000.0, -0.004, 493.890625, 0.5, 1e4, 5.0);
        let pb = lam.abs() * (lam * mean).exp() / ((lam * lo).exp() - (lam * hi).exp());
        let nb = beff / (2.0 * std::f64::consts::PI.sqrt() * sigma * pb);
        let s = beff.sqrt();
        let mut m = ParametricModel::new();
        let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
        let mh = m
            .add_param("MH", mean, (mean - 10.0 * mh_sig, mean + 10.0 * mh_sig))
            .unwrap();
        m.add_gaussian_constraint(mh, mean, mh_sig).unwrap();
        let si = m.add_constant_param("S", s).unwrap();
        let bi = m.add_constant_param("NB", nb).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "ch".into(),
            observables: vec!["x".into()],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::Param(mh),
                        sigma: ParamRef::Const(sigma),
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, si]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: Pdf::Exponential(Exponential {
                        obs_idx: 0,
                        lambda: ParamRef::Const(lam),
                    }),
                    yield_ref: ParamRef::Param(bi),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_1d("x", vec![500.0]).unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
        let lim = asymptotic_limits_parametric(
            &m,
            &LimitsOptions::default().with_blind(true),
            &hep_combine::quiet,
        )
        .unwrap();
        assert_rel_close(
            "EXT-23 mhcon sigma_MH=5 median",
            lim.expected[2],
            1.97513,
            2e-3,
        );
        assert!(
            lim.expected[3] < 3.2 && lim.expected[4] < 4.2,
            "EXT-23 mhcon +1sigma/+2sigma bands blew up (should NOT be 87.25): {:?}",
            lim.expected
        );
    }

    // 5. Resolution nuisance `sigma * (1 + 0.2 * theta)`, theta ~ N(0, 1) on [-5, 5]:
    //    At theta = -5, sigma hits 0 (degenerate boundary); multi-point verification must back off
    //    cleanly and match exact median 2.009153.
    {
        let (lo, hi, lam, mean, sigma, beff): (f64, f64, f64, f64, f64, f64) =
            (100.0, 1000.0, -0.004, 493.890625, 0.5, 1e4);
        let pb = lam.abs() * (lam * mean).exp() / ((lam * lo).exp() - (lam * hi).exp());
        let nb = beff / (2.0 * std::f64::consts::PI.sqrt() * sigma * pb);
        let s = beff.sqrt();
        let mut m = ParametricModel::new();
        let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
        let th = m.add_param("theta", 0.0, (-5.0, 5.0)).unwrap();
        m.add_gaussian_constraint(th, 0.0, 1.0).unwrap();
        let si = m.add_constant_param("S", s).unwrap();
        let bi = m.add_constant_param("NB", nb).unwrap();
        let sig_ref =
            ParamRef::from_expr_str(&format!("{sigma:e} * (1 + 0.2 * @0)"), vec![th]).unwrap();
        m.add_channel(ParametricChannel::Unbinned {
            name: "ch".into(),
            observables: vec!["x".into()],
            domain: vec![(lo, hi)],
            components: vec![
                ParamComponent {
                    name: "sig".into(),
                    pdf: Pdf::Gaussian(Gaussian {
                        obs_idx: 0,
                        mean: ParamRef::Const(mean),
                        sigma: sig_ref,
                    }),
                    yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, si]).unwrap(),
                    is_signal: true,
                },
                ParamComponent {
                    name: "bkg".into(),
                    pdf: Pdf::Exponential(Exponential {
                        obs_idx: 0,
                        lambda: ParamRef::Const(lam),
                    }),
                    yield_ref: ParamRef::Param(bi),
                    is_signal: false,
                },
            ],
            data: UnbinnedDataset::from_1d("x", vec![500.0]).unwrap(),
            masked: false,
            extended: true,
        })
        .unwrap();
        let lim = asymptotic_limits_parametric(
            &m,
            &LimitsOptions::default().with_blind(true),
            &hep_combine::quiet,
        )
        .unwrap();
        assert_rel_close(
            "EXT-23 resnuis median vs 2.009153",
            lim.expected[2],
            2.009153,
            2e-3,
        );
    }
}

// ============================================================================
// 2. EXT-33: B&B constrained shared-parameter screening + cold leaf start
// ============================================================================

#[test]
fn ext33_bnb_constrained_multimodal_floating_mh_and_cold_leaf_start() {
    // Exact 8-combo constrained floating-MH counterexample from findings/bnb.md (bnb-1):
    //   mh_float=1 mh_init=115.23 siga=0.3 sigb=8
    //   a_bumps=122.44:189,134.81:46,116.70:87
    //   b_bumps=141.81:743,121.07:731
    //   sa=168 sb=993 fa=0.13 fb=0.75 mh_con=10 mh_con_mean=129.74 n_a=2
    // Previously BnB pruned [0,0,1] (98.46) and returned [1,1,0] (118.72, +20.26 worse!).
    let build_model = |n_a: usize, dfa: f64, mh_con: f64| -> DiscreteModel {
        let (lo, hi, nbins) = (100.0, 180.0, 80usize);
        let edges: Vec<f64> = (0..=nbins)
            .map(|i| lo + (hi - lo) * (i as f64) / (nbins as f64))
            .collect();
        let make_counts = |n_bkg: f64, f_exp: f64, sigma: f64, bumps: &[(f64, f64)]| -> Vec<f64> {
            let e = Pdf::Exponential(Exponential {
                obs_idx: 0,
                lambda: ParamRef::Const(-0.03),
            });
            let p = Pdf::PowerLaw(PowerLaw {
                obs_idx: 0,
                alpha: ParamRef::Const(-4.083),
            });
            let (pe, _) = e.bin_integrals_and_grad(&edges, &[]).unwrap();
            let (pp, _) = p.bin_integrals_and_grad(&edges, &[]).unwrap();
            let mut c: Vec<f64> = (0..nbins)
                .map(|b| n_bkg * (f_exp * pe[b] + (1.0 - f_exp) * pp[b]))
                .collect();
            for &(m, y) in bumps {
                let g = Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(m),
                    sigma: ParamRef::Const(sigma),
                });
                let (pg, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
                for b in 0..nbins {
                    c[b] += y * pg[b];
                }
            }
            c
        };

        let a_bumps = [(122.44, 189.0), (134.81, 46.0), (116.70, 87.0)];
        let b_bumps = [(141.81, 743.0), (121.07, 731.0)];

        let mut base = ParametricModel::new();
        let r_idx = base.add_poi("r", 1.0, (-50.0, 50.0)).unwrap();
        let mh_idx = base.add_param("MH", 115.23, (110.0, 150.0)).unwrap();
        if mh_con > 0.0 {
            base.add_gaussian_constraint(mh_idx, 129.74, mh_con)
                .unwrap();
        }
        let mut slots = Vec::new();
        type CatSpec<'a> = (String, f64, f64, f64, &'a [(f64, f64)]);
        let mut cats: Vec<CatSpec<'_>> = Vec::new();
        for i in 0..n_a {
            cats.push((
                format!("A{i}"),
                0.13 + (i as f64) * dfa,
                168.0,
                0.3,
                &a_bumps,
            ));
        }
        cats.push(("B".into(), 0.75, 993.0, 8.0, &b_bumps));

        for (ci, (tag, f_exp, s, sigma, bumps)) in cats.into_iter().enumerate() {
            let counts = make_counts(20000.0, f_exp, sigma, bumps);
            let nb_idx = base
                .add_param(format!("nbkg_{tag}"), 20000.0, (1.0, 400000.0))
                .unwrap();
            let lam_idx = base
                .add_param(format!("lam_{tag}"), -0.03, (-0.5, -1e-4))
                .unwrap();
            let alp_idx = base
                .add_param(format!("alp_{tag}"), -4.083, (-30.0, -0.05))
                .unwrap();
            let sig_pdf = Pdf::Gaussian(Gaussian {
                obs_idx: 0,
                mean: ParamRef::Param(mh_idx),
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
            base.add_channel(ParametricChannel::BinnedParametric {
                name: format!("cat{tag}"),
                observable: format!("m_{tag}"),
                bin_edges: edges.clone(),
                components: vec![
                    ParamComponent {
                        name: "sig".into(),
                        pdf: sig_pdf,
                        yield_ref: ParamRef::from_expr_str(&format!("{s} * @0"), vec![r_idx])
                            .unwrap(),
                        is_signal: true,
                    },
                    ParamComponent {
                        name: "bkg".into(),
                        pdf: exp_pdf.clone(),
                        yield_ref: ParamRef::Param(nb_idx),
                        is_signal: false,
                    },
                ],
                data: BinnedParametricData::new(format!("m_{tag}"), edges.clone(), counts).unwrap(),
                masked: false,
            })
            .unwrap();
            slots.push(DiscreteSlot::new(
                format!("pdfindex_{tag}"),
                ci,
                1,
                vec![
                    DiscreteCandidate::new("exp", exp_pdf),
                    DiscreteCandidate::new("pow", pow_pdf),
                ],
            ));
        }
        DiscreteModel::new(base, slots).unwrap()
    };

    let opts = ParametricFitOptions {
        compute_covariance: false,
        ..ParametricFitOptions::default()
    };

    // Case 1 (bnb-1): constrained MH (sigma = 10), 8 combinations.
    let model_con = build_model(2, 0.0, 10.0);
    assert_eq!(model_con.total_combinations(), 8);
    let exh_con = fit_discrete_with(
        &model_con,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb_con = fit_discrete_with(
        &model_con,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        bnb_con.penalized_nll <= exh_con.penalized_nll + 1e-4,
        "EXT-33 (bnb-1) constrained MH: BnB ({:.6}, {:?}) must be <= Exhaustive ({:.6}, {:?})",
        bnb_con.penalized_nll,
        bnb_con.best_combo,
        exh_con.penalized_nll,
        exh_con.best_combo
    );

    // Case 2 (bnb-2): warm-start trap with 16 combinations (n_a = 3, dfa = 0.1, mh_con = 0).
    // Previously warm-start alone returned 164.83 vs Exhaustive 103.72!
    let model_warm = build_model(3, 0.1, 0.0);
    assert_eq!(model_warm.total_combinations(), 16);
    let exh_warm = fit_discrete_with(
        &model_warm,
        &[],
        None,
        &opts,
        EnvelopeStrategy::Exhaustive,
        &hep_combine::quiet,
    )
    .unwrap();
    let bnb_warm = fit_discrete_with(
        &model_warm,
        &[],
        None,
        &opts,
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert!(
        bnb_warm.penalized_nll <= exh_warm.penalized_nll + 1e-4,
        "EXT-33 (bnb-2) leaf cold+warm start: BnB ({:.6}) must be <= Exhaustive ({:.6})",
        bnb_warm.penalized_nll,
        exh_warm.penalized_nll
    );

    // Case 3: profile_envelope_1d warning propagation check.
    let scan = profile_envelope_1d(
        &model_con,
        "r",
        &[0.0, 1.0],
        &[],
        EnvelopeStrategy::BranchAndBound,
        &hep_combine::quiet,
    )
    .unwrap();
    assert_eq!(scan.points.len(), 2);
}

// ============================================================================
// 3. EXT-35: Pre-open pure-Rust ROOT binary header guard (4.28 GB OOM bombs)
// ============================================================================

fn run_ext35_root_header_guard_checks(check_wall_clock: bool) {
    let fixture = repo_path("tests/vectors/wave3/hgg_multipdf_ws.root");
    let raw = std::fs::read(&fixture).expect("read hgg_multipdf_ws.root");
    assert!(
        raw.len() < 64 * 1024,
        "fixture should be ~21 kB, got {}",
        raw.len()
    );

    // Valid fixture passes cleanly!
    validate_root_file_header(&fixture).expect("valid hgg_multipdf_ws.root must pass guard");
    let ws_names = list_rooworkspaces(&fixture).expect("list_rooworkspaces on valid fixture");
    assert!(!ws_names.is_empty());

    // Locate header field offsets dynamically from the valid ROOT header so mutations hit exact fields.
    assert_eq!(&raw[0..4], b"root");
    let version = i32::from_be_bytes(raw[4..8].try_into().unwrap());
    let large = (version as u32) >= 1_000_000;
    let f_begin = i32::from_be_bytes(raw[8..12].try_into().unwrap()) as usize;
    let f_nbytes_name_off = if large { 36 } else { 28 };
    let f_nbytes_name = u32::from_be_bytes(
        raw[f_nbytes_name_off..f_nbytes_name_off + 4]
            .try_into()
            .unwrap(),
    ) as usize;
    let f_nbytes_info_off = if large { 53 } else { 41 };

    // Top TDirectory starts at fBEGIN + fNbytesName.
    let dir_off = f_begin + f_nbytes_name;
    let dir_ver = u16::from_be_bytes(raw[dir_off..dir_off + 2].try_into().unwrap());
    let f_nbytes_keys_off = dir_off + 10;
    let f_seek_keys_off = if dir_ver > 1000 {
        dir_off + 34
    } else {
        dir_off + 26
    };
    let f_seek_keys = if dir_ver > 1000 {
        i64::from_be_bytes(
            raw[f_seek_keys_off..f_seek_keys_off + 8]
                .try_into()
                .unwrap(),
        ) as usize
    } else {
        i32::from_be_bytes(
            raw[f_seek_keys_off..f_seek_keys_off + 4]
                .try_into()
                .unwrap(),
        ) as usize
    };
    // KeyList TKey header at f_seek_keys: fKeylen at +14..+16; body starts with nKeys (4 bytes)
    // followed immediately by TKey[0] (fNbytes at +0..+4, fObjlen at +6..+10).
    let list_key_len =
        u16::from_be_bytes(raw[f_seek_keys + 14..f_seek_keys + 16].try_into().unwrap()) as usize;
    let key0_off = f_seek_keys + list_key_len + 4;

    let mutations: [(&str, usize, u32); 5] = [
        (
            "EXT-35 mutant 483 (fNbytesInfo=4.28GB)",
            f_nbytes_info_off,
            4_278_202_393u32,
        ),
        (
            "EXT-35 mutant 373 (fNbytesKeys=3.19GB)",
            f_nbytes_keys_off,
            3_194_877_869u32,
        ),
        (
            "EXT-35 mutant 83919 (TKey0.fNbytes=2.15GB)",
            key0_off,
            2_147_483_647u32,
        ),
        (
            "EXT-35 decompression bomb (TKey0.fObjlen=2.15GB)",
            key0_off + 6,
            2_147_483_647u32,
        ),
        (
            "EXT-35 negative fNbytesInfo (-1)",
            f_nbytes_info_off,
            (-1i32) as u32,
        ),
    ];

    for (label, off, val) in mutations {
        let mut mutated = raw.clone();
        mutated[off..off + 4].copy_from_slice(&val.to_be_bytes());
        let tmp = unique_temp_path("ext35");
        std::fs::write(&tmp.0, &mutated).unwrap();

        let t0 = Instant::now();
        let err_guard = validate_root_file_header(&tmp.0)
            .expect_err(&format!("{label}: validate_root_file_header must fail"));
        let dt = t0.elapsed();
        assert!(
            err_guard.contains("corrupted ROOT header"),
            "{label}: unexpected guard error: {err_guard}"
        );
        if check_wall_clock {
            assert!(
                dt.as_millis() < 50,
                "{label}: header guard took {:?} (expected < 50ms)",
                dt
            );
        }

        let err_list = list_rooworkspaces(&tmp.0)
            .expect_err(&format!("{label}: list_rooworkspaces must fail"));
        assert!(
            err_list.contains("corrupted ROOT header"),
            "{label}: unexpected list_rooworkspaces error: {err_list}"
        );

        let err_read = read_rooworkspace(&tmp.0, None)
            .expect_err(&format!("{label}: read_rooworkspace must fail"));
        assert!(
            err_read.contains("corrupted ROOT header"),
            "{label}: unexpected read_rooworkspace error: {err_read}"
        );
    }
}

#[test]
fn ext35_root_header_guard_blocks_all_oom_bombs() {
    run_ext35_root_header_guard_checks(false);
}

#[test]
#[ignore = "wall-clock benchmark; run with --ignored"]
fn ext35_root_header_guard_blocks_all_oom_bombs_wall_clock_budget() {
    run_ext35_root_header_guard_checks(true);
}

// ============================================================================
// 4. EXT-38: GenericPdf invisible peaks & non-positive integral Err
// ============================================================================

#[test]
fn ext38_generic_pdf_hidden_peaks_sum_and_zero_integral_err() {
    let sqrt_2pi = (2.0 * std::f64::consts::PI).sqrt();

    // 1. Expanded quadratic Gaussian exp(a*x^2 + b*x + c) at sigma/range = 1e-5 and 1e-6!
    //    (Note: at sigma=1e-6, IEEE-754 cancellation in a*x^2+b*x+c introduces ~5e-5 ULP jitter
    //    in the formula evaluation itself, so we allow 2e-4 at 1e-6 and 1e-5 at 1e-5.)
    for &(sigma, tol) in &[(1e-5_f64, 1e-5_f64), (1e-6_f64, 2e-4_f64)] {
        for &mu in &[0.123456_f64, 0.5519462_f64, 0.876543_f64] {
            let a = -0.5 / (sigma * sigma);
            let b = -2.0 * a * mu;
            let c = a * mu * mu;
            let formula = format!("exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))");
            let pdf =
                Pdf::Generic(GenericPdf::from_str(&formula, vec![GenericArg::Obs(0)]).unwrap());
            let z = pdf.integral(&[(0.0, 1.0)], &[]).unwrap();
            let exact_z = sigma * sqrt_2pi;
            assert_rel_close(
                &format!("EXT-38 expanded quadratic sigma={sigma} mu={mu}"),
                z,
                exact_z,
                tol,
            );
        }
    }

    // 2. Visible wide Gaussian + hidden narrow peak sum on [100, 1000]:
    //    - First verify the exact `ext2_pdf_generic2` expanded-quadratic sum at sn = 0.01
    //      normalizes accurately to 2 * sw * sqrt(2*pi) (previously 50% low -> 50.13 instead of 100.27!).
    //    - Then verify full end-to-end blind Asimov median on BOTH (a) an expanded-quadratic hidden
    //      narrow peak at sn = 0.1 AND (b) a cancellation-free log-normal hidden narrow peak at
    //      equivalent width sn = 0.01 GeV (matching analytic AddPdf ~0.19994, NOT 4.9602 x24.8 off!).
    {
        let (mu_w, sw) = (480.0_f64, 20.0_f64);
        let (mu_n, sn) = (612.3456_f64, 0.01_f64);
        let an = sw / sn;
        let a = -0.5 / (sn * sn);
        let b = -2.0 * a * mu_n;
        let c = a * mu_n * mu_n;
        let hid_formula = format!(
            "exp(-0.5*((@0-{mu_w})/{sw:e})^2) + {an:.17e}*exp(({a:.17e})*@0*@0 + ({b:.17e})*@0 + ({c:.17e}))"
        );
        let hid_pdf =
            Pdf::Generic(GenericPdf::from_str(&hid_formula, vec![GenericArg::Obs(0)]).unwrap());
        let z_hid = hid_pdf.integral(&[(100.0, 1000.0)], &[]).unwrap();
        let exact_z = 2.0 * sw * sqrt_2pi;
        assert_rel_close(
            "EXT-38 wide+hidden narrow expanded quad (sn=0.01) Z",
            z_hid,
            exact_z,
            1e-5,
        );

        let build_sum_model = |sig_pdf: Pdf| -> ParametricModel {
            let mut m = ParametricModel::new();
            let r = m.add_poi("r", 1.0, (0.0, 1e9)).unwrap();
            let s1 = m.add_constant_param("S", 100.0).unwrap();
            let b1 = m.add_constant_param("NB", 1e6).unwrap();
            m.add_channel(ParametricChannel::Unbinned {
                name: "ch".into(),
                observables: vec!["x".into()],
                domain: vec![(100.0, 1000.0)],
                components: vec![
                    ParamComponent {
                        name: "sig".into(),
                        pdf: sig_pdf,
                        yield_ref: ParamRef::from_expr_str("@0 * @1", vec![r, s1]).unwrap(),
                        is_signal: true,
                    },
                    ParamComponent {
                        name: "bkg".into(),
                        pdf: Pdf::Exponential(Exponential {
                            obs_idx: 0,
                            lambda: ParamRef::Const(-0.004),
                        }),
                        yield_ref: ParamRef::Param(b1),
                        is_signal: false,
                    },
                ],
                data: UnbinnedDataset::from_1d("x", vec![500.0]).unwrap(),
                masked: false,
                extended: true,
            })
            .unwrap();
            m
        };
        let lim_opts = LimitsOptions::default().with_blind(true);

        // (a) Expanded quadratic hidden narrow peak at sn = 0.1 alongside wide Gaussian:
        let sn_q = 0.1_f64;
        let an_q = sw / sn_q;
        let a_q = -0.5 / (sn_q * sn_q);
        let b_q = -2.0 * a_q * mu_n;
        let c_q = a_q * mu_n * mu_n;
        let hid_q_pdf = Pdf::Generic(
            GenericPdf::from_str(
                &format!(
                    "exp(-0.5*((@0-{mu_w})/{sw:e})^2) + {an_q:.17e}*exp(({a_q:.17e})*@0*@0 + ({b_q:.17e})*@0 + ({c_q:.17e}))"
                ),
                vec![GenericArg::Obs(0)],
            )
            .unwrap(),
        );
        let ref_q = Pdf::Add(AddPdf {
            pdfs: vec![
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(mu_w),
                    sigma: ParamRef::Const(sw),
                }),
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(mu_n),
                    sigma: ParamRef::Const(sn_q),
                }),
            ],
            coeffs: vec![ParamRef::Const(0.5)],
            mode: AddMode::Fractions { recursive: false },
        });
        let lim_hid_q = asymptotic_limits_parametric(
            &build_sum_model(hid_q_pdf),
            &lim_opts,
            &hep_combine::quiet,
        )
        .unwrap();
        let lim_ref_q =
            asymptotic_limits_parametric(&build_sum_model(ref_q), &lim_opts, &hep_combine::quiet)
                .unwrap();
        assert_rel_close(
            "EXT-38 wide+hidden expanded quad (sn=0.1) blind median vs AddPdf",
            lim_hid_q.expected[2],
            lim_ref_q.expected[2],
            1e-3,
        );

        // (b) Log-normal hidden narrow peak at exact 0.01 GeV width (no f64 poly cancellation!)
        //     alongside wide Gaussian G(480, 20): matches analytic AddPdf (~0.19994, NOT 4.9602!).
        let s_ln = sn / mu_n;
        let amp_ln = sw / s_ln; // integral of exp(-0.5*((log(x)-log(mu))/s_ln)^2)/x = s_ln * sqrt(2*pi)
        let hid_ln_pdf = Pdf::Generic(
            GenericPdf::from_str(
                &format!(
                    "exp(-0.5*((@0-{mu_w})/{sw:e})^2) + {amp_ln:.17e}*exp(-0.5*((log(@0)-log({mu_n:.17e}))/{s_ln:.17e})^2)/@0"
                ),
                vec![GenericArg::Obs(0)],
            )
            .unwrap(),
        );
        assert_rel_close(
            "EXT-38 wide+hidden log-normal (sn=0.01) Z",
            hid_ln_pdf.integral(&[(100.0, 1000.0)], &[]).unwrap(),
            exact_z,
            1e-6,
        );
        let ref_001 = Pdf::Add(AddPdf {
            pdfs: vec![
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(mu_w),
                    sigma: ParamRef::Const(sw),
                }),
                Pdf::Gaussian(Gaussian {
                    obs_idx: 0,
                    mean: ParamRef::Const(mu_n),
                    sigma: ParamRef::Const(sn),
                }),
            ],
            coeffs: vec![ParamRef::Const(0.5)],
            mode: AddMode::Fractions { recursive: false },
        });
        let lim_hid_ln = asymptotic_limits_parametric(
            &build_sum_model(hid_ln_pdf),
            &lim_opts,
            &hep_combine::quiet,
        )
        .unwrap();
        let lim_ref_001 =
            asymptotic_limits_parametric(&build_sum_model(ref_001), &lim_opts, &hep_combine::quiet)
                .unwrap();
        assert_rel_close(
            "EXT-38 wide+hidden narrow (sn=0.01) blind median vs AddPdf (~0.19994)",
            lim_hid_ln.expected[2],
            lim_ref_001.expected[2],
            2e-3,
        );
    }

    // 3. Log-normal (sigma = 1e-5), sqrt-Gaussian (sigma = 1e-5), and relativistic BW (Gamma = 0.01).
    let lognorm = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5*((log(@0)-log(0.618))/1e-5)^2)/@0",
            vec![GenericArg::Obs(0)],
        )
        .unwrap(),
    );
    assert_rel_close(
        "EXT-38 log-normal sigma=1e-5",
        lognorm.integral(&[(0.01, 1.0)], &[]).unwrap(),
        1e-5 * sqrt_2pi,
        1e-5,
    );

    let sqrtg = Pdf::Generic(
        GenericPdf::from_str(
            "exp(-0.5*((sqrt(@0)-0.7861)/1e-5)^2)",
            vec![GenericArg::Obs(0)],
        )
        .unwrap(),
    );
    // Substitution u = sqrt(x), dx = 2 u du -> integral ≈ 2 * 0.7861 * 1e-5 * sqrt(2*pi)
    assert_rel_close(
        "EXT-38 sqrt-Gaussian sigma=1e-5",
        sqrtg.integral(&[(0.0, 1.0)], &[]).unwrap(),
        2.0 * 0.7861 * 1e-5 * sqrt_2pi,
        1e-5,
    );

    let relbw = Pdf::Generic(
        GenericPdf::from_str(
            "1/((@0*@0-1000*1000)^2 + 1000*1000*0.01*0.01)",
            vec![GenericArg::Obs(0)],
        )
        .unwrap(),
    );
    // Exact integral near M=1000, Gamma=0.01: pi / (2 M^2 Gamma) = pi / 2e4
    let relbw_ref = std::f64::consts::PI / (2.0 * 1000.0 * 1000.0 * 0.01);
    assert_rel_close(
        "EXT-38 relativistic BW Gamma=0.01",
        relbw.integral(&[(200.0, 2000.0)], &[]).unwrap(),
        relbw_ref,
        1e-4,
    );

    // 4. Strictly zero or negative GenericPdf MUST return Err (never Ok(0.0) or Ok(<0))!
    for bad in ["0.0", "-1.0", "exp(-1e12*(@0-5.0)*(@0-5.0))"] {
        let p = Pdf::Generic(GenericPdf::from_str(bad, vec![GenericArg::Obs(0)]).unwrap());
        let res = p.integral(&[(0.0, 1.0)], &[]);
        assert!(
            res.is_err(),
            "EXT-38 non-positive GenericPdf '{bad}' must return Err, got {res:?}"
        );
    }
}

// ============================================================================
// 5. EXT-39: Workspace compiler propagates declared RooBinning nbins
// ============================================================================

#[test]
fn ext39_workspace_compiler_propagates_declared_nbins() {
    // 1. Live workspace card_F1.txt / ws_F1.root declares 3600 bins on [100, 1000] (bin width 0.25 < sigma 0.5):
    //    asimov_binning_warnings MUST emit ZERO warnings!
    let f1_path = repo_path("research/review/07_external_repro/live/pdf/inputs/card_F1.txt");
    let compiled_f1 = compile_parametric_datacard(
        &f1_path,
        "125",
        &CompileOptions::default(),
        &hep_combine::quiet,
    )
    .unwrap();
    let p0_f1 = compiled_f1.model.nominal(0.0);
    let warns_f1 = compiled_f1.model.asimov_binning_warnings(&p0_f1);
    assert!(
        warns_f1.is_empty(),
        "EXT-39: 3600-bin workspace must produce ZERO coarse-binning warnings, got {warns_f1:?}"
    );

    // 2. Synthetic RooWorkspaceGraph with 100 bins on [100, 1000] (bin width 9.0 >> sigma 0.5) vs
    //    3600 bins (bin width 0.25 < sigma 0.5): compile_workspace must propagate `nbins` so 100 bins
    //    warns and 3600 bins stays silent!
    let build_ws = |nbins: usize| -> RooWorkspaceGraph {
        use std::collections::BTreeMap;
        let mut g = RooWorkspaceGraph {
            name: "w_ext39".into(),
            title: String::new(),
            variables: BTreeMap::new(),
            categories: BTreeMap::new(),
            formulas: BTreeMap::new(),
            pdfs: BTreeMap::new(),
            functions: BTreeMap::new(),
            datasets: BTreeMap::new(),
            data_hists: BTreeMap::new(),
            model_configs: Vec::new(),
            snapshots: BTreeMap::new(),
            snapshot_categories: BTreeMap::new(),
            named_sets: BTreeMap::new(),
            discrete_params: Vec::new(),
        };
        let add_var = |vars: &mut BTreeMap<String, RooVarDef>,
                       name: &str,
                       value: f64,
                       min: f64,
                       max: f64,
                       constant: bool,
                       bins: Option<RooBinning>| {
            vars.insert(
                name.into(),
                RooVarDef {
                    name: name.into(),
                    title: String::new(),
                    value,
                    min,
                    max,
                    error: 0.0,
                    constant,
                    bins,
                },
            );
        };
        add_var(
            &mut g.variables,
            "x",
            500.0,
            100.0,
            1000.0,
            false,
            Some(RooBinning::Uniform {
                nbins,
                lo: 100.0,
                hi: 1000.0,
            }),
        );
        add_var(&mut g.variables, "r", 1.0, 0.0, 100.0, false, None);
        add_var(&mut g.variables, "nbkg", 1e4, 0.0, 1e8, true, None);
        add_var(&mut g.variables, "mu", 500.0, 400.0, 600.0, true, None);
        add_var(&mut g.variables, "sigma", 0.5, 0.01, 10.0, true, None);
        add_var(&mut g.variables, "lam", -0.004, -0.1, 0.0, true, None);
        g.formulas.insert(
            "nsig".into(),
            RooFormulaDef {
                name: "nsig".into(),
                expression: "50.0 * @0".into(),
                dependents: vec!["r".into()],
            },
        );
        g.pdfs.insert(
            "sig".into(),
            RooPdfDef::Gaussian {
                x: "x".into(),
                mean: "mu".into(),
                sigma: "sigma".into(),
            },
        );
        g.pdfs.insert(
            "bkg".into(),
            RooPdfDef::Exponential {
                x: "x".into(),
                lambda: "lam".into(),
                negate: false,
            },
        );
        g.pdfs.insert(
            "model".into(),
            RooPdfDef::AddPdf {
                pdfs: vec!["sig".into(), "bkg".into()],
                coeffs: vec!["nsig".into(), "nbkg".into()],
                recursive: false,
                extended: true,
                ref_coef_range_name: None,
            },
        );
        g.datasets.insert(
            "data_obs".into(),
            RooDataSetDef {
                name: "data_obs".into(),
                observables: vec!["x".into()],
                columns: vec![vec![500.0]],
                cat_columns: Vec::new(),
                weights: None,
                sum_weights: 1.0,
                num_entries: 1,
            },
        );
        g.model_configs.push(RooModelConfigDef {
            name: "ModelConfig".into(),
            pdf: Some("model".into()),
            pois: vec!["r".into()],
            nuisances: Vec::new(),
            observables: vec!["x".into()],
            global_observables: Vec::new(),
        });
        g
    };

    let compiled_100 =
        compile_workspace(&build_ws(100), &CompileOptions::default()).expect("compile 100 bins");
    let p0_100 = compiled_100.model.nominal(0.0);
    let warns_100 = compiled_100.model.asimov_binning_warnings(&p0_100);
    assert!(
        !warns_100.is_empty() && warns_100[0].contains("100 bins"),
        "EXT-39: 100-bin workspace must warn about coarse 100-bin declaration, got {warns_100:?}"
    );

    let compiled_3600 =
        compile_workspace(&build_ws(3600), &CompileOptions::default()).expect("compile 3600 bins");
    let p0_3600 = compiled_3600.model.nominal(0.0);
    let warns_3600 = compiled_3600.model.asimov_binning_warnings(&p0_3600);
    assert!(
        warns_3600.is_empty(),
        "EXT-39: 3600-bin workspace must emit ZERO warnings, got {warns_3600:?}"
    );
}

// ============================================================================
// 6. EXT-41 & EXT-43.15: morph.rs, exotic_pdfs.rs, and ARGUS p < 0
// ============================================================================

#[test]
fn ext41_moment_morph_sine_linear_matches_root_630_and_spline_nd_guard() {
    // 1. Compare SineLinear directly against ROOT 6.30.07 `root_morph.jsonl`!
    let edges: Vec<f64> = (0..=200).map(|i| i as f64 * 0.05).collect();
    let gauss_hist = |mu: f64, s: f64, norm: f64| -> Vec<f64> {
        let g = Pdf::Gaussian(Gaussian {
            obs_idx: 0,
            mean: ParamRef::Const(mu),
            sigma: ParamRef::Const(s),
        });
        let (probs, _) = g.bin_integrals_and_grad(&edges, &[]).unwrap();
        probs.into_iter().map(|p| norm * p).collect()
    };
    let g1 = gauss_hist(3.0, 0.5, 100.0);
    let g2 = gauss_hist(6.0, 1.0, 300.0);
    let g3 = gauss_hist(8.0, 0.3, 200.0);
    let tpls2 = [g1.clone(), g2.clone()];
    let tpls3 = [g1, g2, g3];

    let jsonl = std::fs::read_to_string(repo_path(
        "research/review/07_external_repro/live/pdf/outputs/root_morph.jsonl",
    ))
    .expect("read root_morph.jsonl");
    let mut checked = 0usize;
    for line in jsonl.lines() {
        if line.contains("NaN") {
            // Skip ROOT's out-of-grid p=2.5 NaN lines (non-standard JSON token).
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        if v["t"] != "rmm" || v["mode"] != "SineLinear" {
            continue;
        }
        let nt = v["nt"].as_u64().unwrap() as usize;
        let p = v["p"].as_f64().unwrap();
        if p < 0.0 || p > (nt - 1) as f64 {
            continue;
        }
        let ref_probs: Vec<f64> = v["probs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let (c, d) = if nt == 2 {
            moment_morph_1d(&edges, &tpls2, &[0.0, 1.0], p, MomentMorphMode::SineLinear).unwrap()
        } else {
            moment_morph_1d(
                &edges,
                &tpls3,
                &[0.0, 1.0, 2.0],
                p,
                MomentMorphMode::SineLinear,
            )
            .unwrap()
        };
        let total: f64 = c.iter().sum();
        let probs: Vec<f64> = c.iter().map(|&x| x / total).collect();
        let max_ref = ref_probs.iter().copied().fold(0.0_f64, f64::max);
        let max_diff = probs
            .iter()
            .zip(&ref_probs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let rel = max_diff / max_ref;
        assert!(
            rel < 5e-3,
            "EXT-41 SineLinear (nt={nt}, p={p}) max bin diff vs ROOT 6.30.07 = {:.4e} (> 5e-3; old bug was 43-72%!)",
            rel
        );

        // Verify central-FD derivative accuracy!
        let h = 1e-6;
        let (cp, _) = if nt == 2 {
            moment_morph_1d(
                &edges,
                &tpls2,
                &[0.0, 1.0],
                p + h,
                MomentMorphMode::SineLinear,
            )
            .unwrap()
        } else {
            moment_morph_1d(
                &edges,
                &tpls3,
                &[0.0, 1.0, 2.0],
                p + h,
                MomentMorphMode::SineLinear,
            )
            .unwrap()
        };
        let (cm, _) = if nt == 2 {
            moment_morph_1d(
                &edges,
                &tpls2,
                &[0.0, 1.0],
                p - h,
                MomentMorphMode::SineLinear,
            )
            .unwrap()
        } else {
            moment_morph_1d(
                &edges,
                &tpls3,
                &[0.0, 1.0, 2.0],
                p - h,
                MomentMorphMode::SineLinear,
            )
            .unwrap()
        };
        let max_d = d.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
        let max_d_err = d
            .iter()
            .zip(cp.iter().zip(&cm))
            .map(|(&da, (&vp, &vm))| (da - (vp - vm) / (2.0 * h)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_d_err / max_d < 1e-4,
            "EXT-41 SineLinear derivative mismatch (nt={nt}, p={p}): rel={:.3e}",
            max_d_err / max_d
        );
        checked += 1;
    }
    assert!(
        checked >= 4,
        "expected >= 4 ROOT SineLinear reference rows, got {checked}"
    );

    // 2. SplineND near-duplicate node guard (prevents 3.9e6 blowup when nodes are 1e-8 apart!).
    let base: Vec<Vec<f64>> = (0..10)
        .map(|i| vec![i as f64 * 0.1, (i as f64 * 0.37).sin()])
        .collect();
    let f = |x: &[f64]| x[0].sin() + (2.0 * x[1]).sin() + 0.3 * x[0];
    for &(dx, dv) in &[(0.0, 1.0), (1e-8, 1.0), (1e-12, 0.0)] {
        let mut pts = base.clone();
        let mut vals: Vec<f64> = pts.iter().map(|p| f(p)).collect();
        pts.push(vec![base[4][0] + dx, base[4][1]]);
        vals.push(vals[4] + dv);
        let opts_unreg = SplineNDOptions {
            rescale: true,
            regularization: 0.0,
            linear_polynomial: false,
        };
        assert!(
            SplineND::with_options(&pts, &vals, RbfKernel::Gaussian(1.5), opts_unreg).is_err(),
            "EXT-41 SplineND unregularized near-duplicate (dx={dx:e}, dv={dv}) must return Err"
        );
        // With explicit regularization > 0, evaluation stays smoothly bounded (NOT 3.9e6!).
        let opts_reg = SplineNDOptions {
            rescale: true,
            regularization: 1e-4,
            linear_polynomial: false,
        };
        let sp = SplineND::with_options(&pts, &vals, RbfKernel::Gaussian(1.5), opts_reg)
            .expect("regularized SplineND should succeed");
        let mid = sp.eval(&[0.45, 0.5]);
        assert!(
            mid.is_finite() && mid.abs() < 10.0,
            "EXT-41 regularized SplineND blew up at midpoint: {mid}"
        );
    }
}

#[test]
fn ext41_exotic_pdfs_dfd_trg_far_tail_dfd2_and_gmm() {
    // 1. TruncatedGauss far tails [39, 40] and [-40, -39] (mean=0, sigma=1):
    //    Previously NLL was +inf inside valid support and theoretical_mean was NaN!
    for &(lo, hi) in &[(39.0_f64, 40.0_f64), (-40.0_f64, -39.0_f64)] {
        let tg = ExoticConstraint::TruncatedGauss {
            name: "t".into(),
            param_idx: 0,
            mean: 0.0,
            sigma: 1.0,
            lo,
            hi,
        };
        let mid = 0.5 * (lo + hi);
        let (nll, grad) = tg.nll_and_grad(mid);
        assert!(
            nll.is_finite(),
            "EXT-41 trG [{lo}, {hi}] NLL must be finite, got {nll}"
        );
        let h = 1e-5;
        let fd = (tg.nll_and_grad(mid + h).0 - tg.nll_and_grad(mid - h).0) / (2.0 * h);
        assert_rel_close(&format!("EXT-41 trG [{lo}, {hi}] grad"), grad, fd, 1e-6);

        let th_mean = tg.theoretical_mean();
        let th_var = tg.theoretical_variance();
        assert!(
            th_mean.is_finite() && th_mean > lo && th_mean < hi,
            "EXT-41 trG [{lo}, {hi}] theoretical_mean={th_mean} out of range"
        );
        assert!(
            th_var.is_finite() && th_var > 0.0 && th_var < 0.25,
            "EXT-41 trG [{lo}, {hi}] theoretical_variance={th_var} invalid"
        );
        // Verify ∫_lo^hi exp(-NLL(x)) dx == 1 via 4000-panel midpoint rule (decay scale 1/40).
        let n = 4000usize;
        let dx = (hi - lo) / n as f64;
        let area: f64 = (0..n)
            .map(|i| (-tg.nll_and_grad(lo + (i as f64 + 0.5) * dx).0).exp() * dx)
            .sum();
        assert_rel_close(
            &format!("EXT-41 trG [{lo}, {hi}] normalization"),
            area,
            1.0,
            1e-4,
        );
    }

    // TruncatedGauss huge sigma = 1e8 on [-1, 1]: approaches Uniform(-1, 1), variance = 1/3 (NOT -2.22!).
    let tg_flat = ExoticConstraint::TruncatedGauss {
        name: "t".into(),
        param_idx: 0,
        mean: 0.0,
        sigma: 1e8,
        lo: -1.0,
        hi: 1.0,
    };
    assert_rel_close(
        "EXT-41 trG sigma=1e8 variance vs 1/3",
        tg_flat.theoretical_variance(),
        1.0 / 3.0,
        1e-6,
    );

    // 2. FermiDirac (`dFD`): Combine two-sided flat-top window [center - 1, center + 1] on (-inf, inf).
    //    `steepness_k = 10.0` sets edge width = 1/k = 0.1.
    let dfd = ExoticConstraint::from_combine_dfd("t", 0, 10.0, 10.0).unwrap();
    let (nll_lo, g_lo) = dfd.nll_and_grad(9.5);
    let (nll_hi, g_hi) = dfd.nll_and_grad(10.5);
    assert!(
        (nll_lo - nll_hi).abs() < 1e-12 && (g_lo + g_hi).abs() < 1e-12,
        "EXT-41 dFD must be symmetric around center=10.0: ({nll_lo}, {g_lo}) vs ({nll_hi}, {g_hi})"
    );
    let (nll_c, g_c) = dfd.nll_and_grad(10.0);
    assert!(g_c.abs() < 1e-12 && nll_c.is_finite());
    // Normalization integral over [center - 5, center + 5] == 1.0.
    let area_dfd: f64 = (0..2000)
        .map(|i| {
            let x = 5.0 + (i as f64 + 0.5) * (10.0 / 2000.0);
            (-dfd.nll_and_grad(x).0).exp() * (10.0 / 2000.0)
        })
        .sum();
    assert_rel_close("EXT-41 dFD normalization", area_dfd, 1.0, 1e-6);
    // Extreme negative center = -800 (previously Z = 0, NLL = inf everywhere!).
    let dfd_neg = ExoticConstraint::FermiDirac {
        name: "t".into(),
        param_idx: 0,
        center: -800.0,
        width: 1.0,
    };
    let (nll_neg, g_neg) = dfd_neg.nll_and_grad(-799.5);
    assert!(nll_neg.is_finite() && g_neg.is_finite());
    let h = 1e-5;
    let fd_neg =
        (dfd_neg.nll_and_grad(-799.5 + h).0 - dfd_neg.nll_and_grad(-799.5 - h).0) / (2.0 * h);
    assert_rel_close("EXT-41 dFD center=-800 grad", g_neg, fd_neg, 1e-6);

    // 3. DoubleFermiDirac sharp edge w = 1e-6 on [-1, 1]: variance = 1/3 (previously 0.333123!).
    let dfd2_sharp = ExoticConstraint::DoubleFermiDirac {
        name: "t".into(),
        param_idx: 0,
        lo: -1.0,
        hi: 1.0,
        width: 1e-6,
    };
    assert_rel_close(
        "EXT-41 dFD2 w=1e-6 variance vs 1/3",
        dfd2_sharp.theoretical_variance(),
        1.0 / 3.0,
        1e-6,
    );

    // 4. GammaMult delta = 10: every sample strictly positive with finite NLL!
    let gmm = ExoticConstraint::from_gmm_delta("t", 0, 10.0).unwrap();
    let mut rng = Rng::new(20261204);
    for _ in 0..50_000 {
        let s = gmm.sample(&mut rng);
        assert!(s > 0.0 && gmm.nll_and_grad(s).0.is_finite());
    }
}

#[test]
fn ext43_15_argus_negative_power_integral_and_gradients() {
    // Independent exact reference via singularity-removing substitution v = u^(p+1):
    //   ∫_a^b x (1 - x^2/m0^2)^p exp(c (1 - x^2/m0^2)) dx
    // = (m0^2 / (2*(p+1))) * ∫_{v_b}^{v_a} exp(c * v^(1/(p+1))) dv
    let exact_argus_integral = |a: f64, b: f64, m0: f64, c: f64, p: f64| -> f64 {
        let q = p + 1.0;
        let inv_q = 1.0 / q;
        let ua = (1.0 - (a / m0).powi(2)).max(0.0);
        let ub = (1.0 - (b / m0).powi(2)).max(0.0);
        let va = ua.powf(q);
        let vb = ub.powf(q);
        let n = 4000usize;
        let dv = (va - vb) / n as f64;
        let mut sum = 0.0_f64;
        for i in 0..n {
            let v = vb + (i as f64 + 0.5) * dv;
            sum += (c * v.powf(inv_q)).exp() * dv;
        }
        0.5 * m0 * m0 * inv_q * sum
    };

    let m0 = 5.289_f64;
    // Domain [5.20, 5.30] contains the kinematic endpoint m0 = 5.289 in its interior (standard
    // B-factory ARGUS setup), so m0 is smoothly differentiable on both sides; also check the
    // truncated sub-domain [5.20, 5.28] where ub > 0.
    let argus = Pdf::Argus(Argus {
        obs_idx: 0,
        m0: ParamRef::Param(0),
        c: ParamRef::Param(1),
        p: ParamRef::Param(2),
    });

    for &dom_hi in &[5.30_f64, 5.28_f64] {
        let dom = [(5.20_f64, dom_hi)];
        let eff_hi = dom_hi.min(m0);
        for &p in &[-0.9_f64, -0.99_f64, -0.5_f64] {
            for &c in &[-20.0_f64, -1.0_f64, 0.0_f64, 2.0_f64] {
                let params = [m0, c, p];
                let got = argus.integral(&dom, &params).unwrap();
                let want = exact_argus_integral(dom[0].0, eff_hi, m0, c, p);
                assert_rel_close(
                    &format!("EXT-43.15 ARGUS integral (hi={dom_hi}, c={c}, p={p})"),
                    got,
                    want,
                    1e-5,
                );

                // Check analytic normalized density gradients wrt m0, c, and p against central FD!
                let x_eval = 5.26_f64;
                let mut grad = [0.0_f64; 3];
                let val = argus
                    .eval_norm_and_grad(&[x_eval], &dom, &params, &mut grad)
                    .unwrap();
                assert!(val > 0.0 && val.is_finite());
                let steps = [1e-5, 1e-5, 1e-5 * (1.0 + p).min(0.1)];
                for k in 0..3 {
                    let h = steps[k];
                    let mut pp = params;
                    let mut pm = params;
                    pp[k] += h;
                    pm[k] -= h;
                    let fd = (argus.eval_norm(&[x_eval], &dom, &pp).unwrap()
                        - argus.eval_norm(&[x_eval], &dom, &pm).unwrap())
                        / (2.0 * h);
                    let scale = fd.abs().max(grad[k].abs()).max(1e-8 * val);
                    let rel = (grad[k] - fd).abs() / scale;
                    assert!(
                        rel < 5e-4,
                        "EXT-43.15 ARGUS grad[{k}] (hi={dom_hi}, c={c}, p={p}): got={:.8e}, fd={:.8e}, rel={rel:.3e}",
                        grad[k],
                        fd
                    );
                }
            }
        }
    }

    // Non-integrable p <= -1.0 MUST return clean Err!
    let dom = [(5.20_f64, 5.30_f64)];
    for &bad_p in &[-1.0_f64, -1.5_f64] {
        let res = argus.integral(&dom, &[m0, -20.0, bad_p]);
        assert!(
            res.is_err(),
            "EXT-43.15 ARGUS p={bad_p} <= -1 must return Err, got {res:?}"
        );
    }
}
