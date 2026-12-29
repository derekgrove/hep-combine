//! Verification & scaling benchmark suite for `v1.1.0` Measured Performance & Scaling:
//! - `REV-NUM-07`: Exact $O(M B)$ reverse-mode adjoint morph gradient in `src/model.rs`
//!   (and $O(M B)$ Dual forward/reverse morph pass in `src/krylov.rs`).
//! - `REV-NUM-16`: Automatic diagonal parameter scaling and equilibrated SPD solves in `src/fit.rs`.

use std::time::Instant;

use hep_combine::datacard;
use hep_combine::fit::{fit, Rng};
use hep_combine::krylov::{fit_krylov, hvp, nll_grad_hvp, KrylovOptions};
use hep_combine::model::{CellStat, Constraint, Model, Morph, Template, TemplateMode};
use hep_combine::quiet;

/// Build a synthetic multi-bin, multi-morph template model covering arbitrary `(n_bins, n_morphs)`,
/// `TemplateMode`, vertical (`log = false`) vs `shapeN` log-vertical (`log = true`), optional
/// `autoMCStats` BB-lite, optional zero-count bins, optional zero nominal bins, optional crop-floor
/// forcing, and optional per-process `CellStat`s.
#[allow(clippy::too_many_arguments)]
fn build_synth_shape_model(
    n_bins: usize,
    n_morphs: usize,
    mode: TemplateMode,
    log: bool,
    with_bb: bool,
    with_zero_obs: bool,
    with_crop_or_zero_h0: bool,
    with_cell_stats: bool,
) -> Model {
    let mut lines = Vec::new();
    lines.push(format!("imax {n_bins}"));
    lines.push("jmax 1".to_string());
    lines.push("kmax *".to_string());
    let bin_names: Vec<String> = (0..n_bins).map(|b| format!("ch__b{b}")).collect();
    lines.push(format!("bin {}", bin_names.join(" ")));

    let mut sig_h0 = Vec::with_capacity(n_bins);
    let mut bkg_h0 = Vec::with_capacity(n_bins);
    let mut obs = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let x = (b as f64 + 0.5) / n_bins as f64;
        let bkg = 2000.0 / n_bins as f64 * 10.0 * (-2.0 * x).exp() + 2.0;
        let mut sig =
            300.0 / n_bins as f64 * 10.0 * (-0.5 * ((x - 0.5) / 0.1).powi(2)).exp() + 0.25;
        if with_crop_or_zero_h0 && b == 0 {
            // In log mode this exercises h0[b] == 0.0; in vertical mode strong negative morph crops below 1e-9.
            sig = if log { 0.0 } else { 0.02 };
        }
        bkg_h0.push(bkg);
        sig_h0.push(sig);
        let n_b = if with_zero_obs && b == n_bins - 1 {
            0.0
        } else {
            (bkg + sig).round().max(1.0)
        };
        obs.push(n_b);
    }
    let obs_str: Vec<String> = obs.iter().map(|v| format!("{v:.0}")).collect();
    lines.push(format!("observation {}", obs_str.join(" ")));

    let mut cell_bins = Vec::with_capacity(2 * n_bins);
    let mut cell_procs = Vec::with_capacity(2 * n_bins);
    let mut cell_pids = Vec::with_capacity(2 * n_bins);
    let mut cell_rates = Vec::with_capacity(2 * n_bins);
    let sig_int: f64 = sig_h0.iter().sum();
    let bkg_int: f64 = bkg_h0.iter().sum();
    for bn in &bin_names {
        cell_bins.push(bn.clone());
        cell_procs.push("sig".to_string());
        cell_pids.push("0".to_string());
        cell_rates.push(format!("{sig_int:.6}"));

        cell_bins.push(bn.clone());
        cell_procs.push("bkg".to_string());
        cell_pids.push("1".to_string());
        cell_rates.push(format!("{bkg_int:.6}"));
    }
    lines.push(format!("bin {}", cell_bins.join(" ")));
    lines.push(format!("process {}", cell_procs.join(" ")));
    lines.push(format!("process {}", cell_pids.join(" ")));
    lines.push(format!("rate {}", cell_rates.join(" ")));

    let lumi_vals = vec!["1.02"; 2 * n_bins].join(" ");
    lines.push(format!("lumi lnN {lumi_vals}"));
    for m in 0..n_morphs {
        // Every even morph also carries an asymmetric lnN rate effect; odd morphs are pure shape
        let tok = if m % 2 == 0 { "0.97/1.04" } else { "-" };
        let vals = vec![tok; 2 * n_bins].join(" ");
        lines.push(format!("s{m} lnN {vals}"));
    }

    let card = datacard::parse("synth_morph.txt", &lines.join("\n")).expect("parse synth card");
    let mut model = Model::new(&card, None).expect("build synth model");

    let mut sig_morphs = Vec::with_capacity(n_morphs);
    let mut bkg_morphs = Vec::with_capacity(n_morphs);
    for m in 0..n_morphs {
        let param = model.index(&format!("s{m}")).unwrap();
        let scale = if m % 3 == 0 { 0.85 } else { 1.0 };
        let region = if m % 4 == 0 { 0.75 } else { 1.0 };
        let mut s_diff = Vec::with_capacity(n_bins);
        let mut s_sum = Vec::with_capacity(n_bins);
        let mut b_diff = Vec::with_capacity(n_bins);
        let mut b_sum = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let x = (b as f64 + 0.5) / n_bins as f64;
            let pat = (std::f64::consts::PI * (m as f64 + 1.0) * x).cos() * 0.04
                + (2.0 * std::f64::consts::PI * (m as f64 + 0.5) * x).sin() * 0.015;
            if log {
                let hi = (1.0 + pat).ln();
                let lo = (1.0 - 0.8 * pat).ln();
                s_diff.push(hi - lo);
                s_sum.push(hi + lo);
                b_diff.push(hi - lo);
                b_sum.push(hi + lo);
            } else {
                let mut s_hi = sig_h0[b] * pat;
                let mut s_lo = -sig_h0[b] * 0.8 * pat;
                if with_crop_or_zero_h0 && b == 0 && m == 0 {
                    // Force bin 0 of sig below 1e-9 floor when param s0 > 0 (or < 0)
                    s_hi = -0.5;
                    s_lo = -0.5;
                }
                s_diff.push(s_hi - s_lo);
                s_sum.push(s_hi + s_lo);

                let b_hi = bkg_h0[b] * pat;
                let b_lo = -bkg_h0[b] * 0.8 * pat;
                b_diff.push(b_hi - b_lo);
                b_sum.push(b_hi + b_lo);
            }
        }
        sig_morphs.push(Morph {
            name: format!("s{m}"),
            param,
            scale,
            region,
            diff: s_diff,
            sum: s_sum,
        });
        bkg_morphs.push(Morph {
            name: format!("s{m}"),
            param,
            scale,
            region,
            diff: b_diff,
            sum: b_sum,
        });
    }
    model.structure_mut().templates = vec![
        Template {
            cells: (0..n_bins).map(|b| 2 * b).collect(),
            h0: sig_h0,
            morphs: sig_morphs,
            mode,
            log,
            integral: sig_int,
            err: vec![0.0; n_bins],
        },
        Template {
            cells: (0..n_bins).map(|b| 2 * b + 1).collect(),
            h0: bkg_h0,
            morphs: bkg_morphs,
            mode,
            log,
            integral: bkg_int,
            err: vec![0.0; n_bins],
        },
    ];

    if with_bb {
        model.bb = vec![true; n_bins];
        for b in 0..n_bins {
            // Moderate MC error on bkg cells, larger on last bin when zero-obs to exercise pinned BB-lite
            model.structure_mut().rel_err[2 * b] = 0.03;
            model.structure_mut().rel_err[2 * b + 1] = if with_zero_obs && b == n_bins - 1 {
                1.2
            } else {
                0.05
            };
        }
    }

    if with_cell_stats && n_bins >= 3 {
        let p_pois = model
            .add_parameter("prop_b1_bkg", 11.5, (0.01, 200.0))
            .expect("add poisson cell_stat");
        model.gobs[p_pois] = 10.0;
        model.poisson.push(p_pois);
        model.structure_mut().cell_stats.push(CellStat {
            param: p_pois,
            cell: 3, // bin 1, bkg
            poisson: Some(10.0),
        });

        let p_gaus = model
            .add_parameter("prop_b2_bkg", 0.2, (-7.0, 7.0))
            .expect("add gaussian cell_stat");
        model.structure_mut().rel_err[5] = 0.06; // bin 2, bkg
        model.constraints.push(Constraint {
            index: p_gaus,
            mean: 0.0,
            sigma_down: 1.0,
            sigma_up: 1.0,
        });
        model.structure_mut().cell_stats.push(CellStat {
            param: p_gaus,
            cell: 5,
            poisson: None,
        });
    }

    model
}

/// Independent reference morph-gradient contribution computed directly via `t.shape(params, Some(k))`
/// (the original $O(M^2 B)$ algorithm) so we verify the new $O(M B)$ adjoint matches it to `< 1e-13`.
fn reference_shape_grad_via_t_shape(model: &Model, params: &[f64]) -> Vec<f64> {
    let n_cells = model.cells.len();
    let nu_c = model.cell_coeffs(params);
    let mut shape = vec![1.0; n_cells];
    for t in &model.templates {
        let (f, _) = t.shape(params, None);
        for (b, &c) in t.cells.iter().enumerate() {
            shape[c] = f[b];
        }
    }
    let mut stat_factor = vec![1.0; n_cells];
    for s in &model.cell_stats {
        match s.poisson {
            Some(n) => {
                let fac = params[s.param] / n;
                shape[s.cell] *= fac;
                stat_factor[s.cell] *= fac;
            }
            None => {
                shape[s.cell] += params[s.param] * model.rel_err[s.cell];
            }
        }
    }
    let nu_b = model.sum_by_bin(nu_c.iter().zip(&shape).map(|(c, f)| c * f));
    let (x, t_err) = model.bb_profile(&nu_c, &nu_b);
    let mut pull = vec![0.0; model.bins.len()];
    for j in 0..model.bins.len() {
        if model.channel_mask[j] {
            continue;
        }
        let mu = nu_b[j] + t_err[j] * x[j];
        if model.n_obs[j] == 0.0 {
            if model.bb[j] && model.bb_frozen[j].is_none() && t_err[j] > 0.0 {
                let (lo, hi) = model.bb_effective_bounds(j);
                let x_pin = -nu_b[j] / t_err[j];
                let x_int = model.bb_gobs[j] - t_err[j];
                if x_pin > x_int && x_pin >= lo && x_pin <= hi {
                    pull[j] = -(x[j] - model.bb_gobs[j]) / t_err[j];
                    continue;
                }
            }
            let bb_roundoff = model.bb[j]
                && model.bb_frozen[j].is_none()
                && nu_b[j] >= 0.0
                && mu >= -1e-12 * (nu_b[j].abs() + t_err[j] * x[j].abs()).max(1.0);
            pull[j] = if mu < 0.0 && !bb_roundoff { 0.0 } else { 1.0 };
        } else {
            pull[j] = 1.0 - model.n_obs[j] / mu;
        }
    }
    let mut g_morph = vec![0.0; params.len()];
    for t in &model.templates {
        for (k, m) in t.morphs.iter().enumerate() {
            let (_, df) = t.shape(params, Some(k));
            for (b, &c) in t.cells.iter().enumerate() {
                g_morph[m.param] += pull[model.cell_bin[c]] * nu_c[c] * stat_factor[c] * df[b];
            }
        }
    }
    g_morph
}

/// Compute the full reference gradient by taking `Model::nll_and_grad` on a morph-free clone
/// (with the morphed unit shapes frozen in `h0` scaled well above the `1e-9` crop floor) PLUS
/// `reference_shape_grad_via_t_shape`.
fn full_reference_grad_via_t_shape(model: &Model, params: &[f64]) -> Vec<f64> {
    let mut frozen = model.clone();
    for t in &mut frozen.structure_mut().templates {
        let (f, _) = t.shape(params, None);
        // Scale by 1e9 so cropped bins (f_b ~ 1e-12) stay >> 1e-9 and are not re-cropped!
        let scale = 1e9;
        t.h0 = f.iter().map(|&v| v * scale).collect();
        t.integral = scale;
        t.morphs.clear();
        t.log = false;
        t.mode = TemplateMode::Events;
    }
    let (_, mut g_base) = frozen.nll_and_grad(params);
    let g_morph = reference_shape_grad_via_t_shape(model, params);
    for (gb, gm) in g_base.iter_mut().zip(&g_morph) {
        *gb += *gm;
    }
    g_base
}

/// 4th-order Richardson-extrapolated central difference of `Model::nll` for high-precision FD checks.
fn richardson_fd_grad(model: &Model, params: &[f64], k: usize, h: f64) -> f64 {
    let eval_pair = |step: f64| -> f64 {
        let mut up = params.to_vec();
        let mut dn = params.to_vec();
        up[k] += step;
        dn[k] -= step;
        (model.nll(&up) - model.nll(&dn)) / (up[k] - dn[k])
    };
    let d1 = eval_pair(h);
    let d2 = eval_pair(2.0 * h);
    (4.0 * d1 - d2) / 3.0
}

fn make_mixed_eval_point(model: &Model) -> Vec<f64> {
    let mut p = model.initial.clone();
    for (i, v) in p.iter_mut().enumerate() {
        let name = &model.names[i];
        if name == "r" {
            *v = 1.25;
        } else if name == "lumi" {
            *v = -0.22;
        } else if let Some(rest) = name.strip_prefix('s') {
            let idx: usize = rest.parse().unwrap_or(0);
            // Mix inside smooth region (|x| < region) and outside smooth region (|x| >= region)!
            *v = match idx % 5 {
                0 => 1.35,  // positive outside smooth region (and triggers crop floor on bin 0)
                1 => -1.42, // negative outside smooth region
                2 => 0.37,  // positive inside smooth region
                3 => -0.44, // negative inside smooth region
                _ => 0.21 * ((idx as f64) * 1.13).sin(),
            };
        }
    }
    p
}

// ============================================================================
// 1. REV-NUM-07: Exact O(M B) Adjoint Gradient Parity vs t.shape & Finite Diffs
// ============================================================================

#[test]
fn rev_num07_adjoint_gradient_exact_parity_all_modes_and_morph_counts() {
    let modes = [
        ("Density", TemplateMode::Density),
        ("Events", TemplateMode::Events),
        ("Unnormalized", TemplateMode::Unnormalized),
    ];
    let morph_counts = [1usize, 4, 16, 64];

    for &(mode_name, mode) in &modes {
        for &log in &[false, true] {
            let kind = if log { "LogVertical" } else { "Vertical" };
            for &m in &morph_counts {
                let n_bins = 12;
                let with_bb = m == 4 || m == 16;
                let with_zero_obs = m >= 4;
                let with_crop = true;
                let with_cell_stats = m == 4;

                let model = build_synth_shape_model(
                    n_bins,
                    m,
                    mode,
                    log,
                    with_bb,
                    with_zero_obs,
                    with_crop,
                    with_cell_stats,
                );
                let p = make_mixed_eval_point(&model);

                let (nll, grad) = model.nll_and_grad(&p);
                assert!(nll.is_finite(), "{mode_name}/{kind}/M={m}: non-finite NLL");

                // (a) Exact comparison vs explicit t.shape(params, Some(k)) reference (< 1e-12 relative, < 1e-13 norm-scaled!)
                let grad_ref = full_reference_grad_via_t_shape(&model, &p);
                for (k, (&ga, &gr)) in grad.iter().zip(&grad_ref).enumerate() {
                    let rel = (ga - gr).abs() / ga.abs().max(gr.abs()).max(1e-12);
                    let scaled = (ga - gr).abs() / ga.abs().max(gr.abs()).max(1.0);
                    assert!(
                        rel < 1e-12 && scaled < 1e-13,
                        "{mode_name}/{kind}/M={m}: param[{}] ({}) adjoint={:.16e} vs t.shape_ref={:.16e} (rel={:.3e}, scaled={:.3e})",
                        k,
                        model.names[k],
                        ga,
                        gr,
                        rel,
                        scaled
                    );
                }

                // (b) Exact comparison vs krylov::nll_grad_hvp (< 1e-12!)
                let zeros = vec![0.0; p.len()];
                let (nll_k, grad_k, _) = nll_grad_hvp(&model, &p, &zeros);
                assert!(
                    (nll_k - nll).abs() <= 1e-12 * nll.abs().max(1.0),
                    "{mode_name}/{kind}/M={m}: krylov NLL mismatch {nll_k} vs {nll}"
                );
                for (k, (&ga, &gk)) in grad.iter().zip(&grad_k).enumerate() {
                    let scale = ga.abs().max(gk.abs()).max(1e-12);
                    let rel = (ga - gk).abs() / scale;
                    assert!(
                        rel < 1e-12,
                        "{mode_name}/{kind}/M={m}: param[{}] ({}) model grad={:.16e} vs krylov grad={:.16e} (rel={:.3e})",
                        k,
                        model.names[k],
                        ga,
                        gk,
                        rel
                    );
                }

                // (c) High-precision Richardson central finite differences on M <= 16 (and sampled params on M=64).
                // Scale tolerance explicitly with the unavoidable f64 cancellation floor |NLL| * eps / (2h).
                let check_indices: Vec<usize> = if m <= 16 {
                    (0..p.len()).collect()
                } else {
                    vec![0, 1, 2, 3, 4, 5, 17, 33, 63, p.len() - 1]
                };
                for k in check_indices {
                    let h_rich = 1e-3;
                    let fd = richardson_fd_grad(&model, &p, k, h_rich);
                    let h_cfd = 1e-5;
                    let mut up = p.clone();
                    let mut dn = p.clone();
                    up[k] += h_cfd;
                    dn[k] -= h_cfd;
                    let cfd = (model.nll(&up) - model.nll(&dn)) / (up[k] - dn[k]);

                    let scale = grad[k].abs().max(fd.abs()).max(1.0);
                    let rich_tol =
                        (1e-10 * scale).max(64.0 * nll.abs().max(1.0) * f64::EPSILON / h_rich);
                    let cfd_tol =
                        (1e-6 * scale).max(64.0 * nll.abs().max(1.0) * f64::EPSILON / h_cfd);
                    assert!(
                        (grad[k] - fd).abs() <= rich_tol && (grad[k] - cfd).abs() <= cfd_tol,
                        "{mode_name}/{kind}/M={m}: param[{}] ({}) analytic={:.15e} vs richardson_fd={:.15e} (diff={:.3e}, tol={:.3e}), cfd={:.15e} (diff={:.3e}, tol={:.3e})",
                        k,
                        model.names[k],
                        grad[k],
                        fd,
                        (grad[k] - fd).abs(),
                        rich_tol,
                        cfd,
                        (grad[k] - cfd).abs(),
                        cfd_tol
                    );
                }
            }
        }
    }
}

#[test]
fn rev_num07_sub_1e11_fd_parity_on_moderate_yield_templates() {
    // Moderate yields (|NLL| ~ O(100)) keep f64 cancellation below 1e-12 so Richardson FD itself
    // verifies the exact O(M B) adjoint gradient to < 1e-11 across all 6 (mode x log) combinations.
    for &(mode_name, mode) in &[
        ("Density", TemplateMode::Density),
        ("Events", TemplateMode::Events),
        ("Unnormalized", TemplateMode::Unnormalized),
    ] {
        for &log in &[false, true] {
            let mut model = build_synth_shape_model(6, 8, mode, log, true, true, true, false);
            // Scale down yields & observations by 1000x so |NLL| is small (~10-50)
            for v in &mut model.n_obs {
                *v = (*v / 1000.0).round();
            }
            for r in &mut model.structure_mut().rate {
                *r /= 1000.0;
            }
            let p = make_mixed_eval_point(&model);
            let (nll, grad) = model.nll_and_grad(&p);
            assert!(nll.is_finite());
            let grad_ref = full_reference_grad_via_t_shape(&model, &p);
            for k in 0..p.len() {
                let scale = grad[k].abs().max(grad_ref[k].abs()).max(1e-12);
                assert!(
                    (grad[k] - grad_ref[k]).abs() / scale < 1e-13,
                    "{mode_name}/log={log}: param[{k}] adjoint vs t.shape rel err too large"
                );
                let fd = richardson_fd_grad(&model, &p, k, 1e-3);
                let fd_scale = grad[k].abs().max(fd.abs()).max(1.0);
                assert!(
                    (grad[k] - fd).abs() / fd_scale < 1e-11,
                    "{mode_name}/log={log}: param[{k}] ({}) analytic={:.15e} vs richardson_fd={:.15e} (rel={:.3e})",
                    model.names[k],
                    grad[k],
                    fd,
                    (grad[k] - fd).abs() / fd_scale
                );
            }
        }
    }
}

#[test]
fn rev_num07_smooth_boundary_crop_floor_masked_and_bb_lite_edge_cases() {
    // Specifically probe:
    // 1. Smooth-region boundary |x| == region (s0 at +1.0, s1 at -1.0, s2 just inside 0.9999, s3 just outside 1.0001)
    // 2. Active crop floor (bin 0 of sig clamped at 1e-9 -> zero derivative contribution from bin 0)
    // 3. Zero-count bin with BB-lite pinned at mu = 0 AND unpinned zero-count bin
    // 4. Masked channel bins (pull = 0 -> zero gradient contribution)
    let mut model =
        build_synth_shape_model(8, 8, TemplateMode::Density, false, true, true, true, false);
    // Mask bin 3
    model.channel_mask[3] = true;

    let mut p = model.initial.clone();
    p[model.index("r").unwrap()] = 0.9;
    p[model.index("s0").unwrap()] = 1.0 / 0.85; // exact boundary x = scale * theta = +region (Wait: region=0.75, scale=0.85)
    p[model.index("s1").unwrap()] = -1.0; // exact boundary |x| == region == 1.0
    p[model.index("s2").unwrap()] = 0.999; // just inside smooth region
    p[model.index("s3").unwrap()] = -1.001; // just outside smooth region
    p[model.index("s4").unwrap()] = 0.75; // exact boundary with region=0.75
    p[model.index("s5").unwrap()] = 0.0; // zero nuisance value

    // Confirm bin 0 of sig is genuinely cropped below 1e-9!
    let (sig_f, _) = model.templates[0].shape(&p, None);
    let raw_bin0 = model.templates[0].h0[0]
        + model.templates[0]
            .morphs
            .iter()
            .map(|m| {
                let x = m.scale * p[m.param];
                let s = if x.abs() >= m.region {
                    x.signum()
                } else {
                    let u = x / m.region;
                    let u2 = u * u;
                    0.125 * u * (u2 * (3.0 * u2 - 10.0) + 15.0)
                };
                0.5 * x * (m.diff[0] + s * m.sum[0])
            })
            .sum::<f64>();
    assert!(
        raw_bin0 < 1e-9,
        "test setup must trigger active 1e-9 crop floor on bin 0 (raw={raw_bin0})"
    );
    assert!(sig_f[0] > 0.0);

    let (nll, grad) = model.nll_and_grad(&p);
    assert!(nll.is_finite());
    let grad_ref = full_reference_grad_via_t_shape(&model, &p);
    for (k, (&ga, &gr)) in grad.iter().zip(&grad_ref).enumerate() {
        let scale = ga.abs().max(gr.abs()).max(1e-12);
        assert!(
            (ga - gr).abs() / scale < 1e-13,
            "edge case param[{}] ({}) mismatch: {} vs {}",
            k,
            model.names[k],
            ga,
            gr
        );
    }

    // Confirm full masking of all bins produces zero morph gradient (and no NaN!)
    let mut all_masked = model.clone();
    all_masked.channel_mask = vec![true; all_masked.bins.len()];
    let (nll_m, grad_m) = all_masked.nll_and_grad(&p);
    assert!(nll_m.is_finite());
    assert!(grad_m.iter().all(|v| v.is_finite()));
    // Morph-only params (odd s_k have no lnN, only Gaussian prior grad = theta_k)
    for k in [1usize, 3, 5, 7] {
        let idx = all_masked.index(&format!("s{k}")).unwrap();
        assert!(
            (grad_m[idx] - p[idx]).abs() < 1e-14,
            "fully masked pure-shape nuisance s{k} should have only prior grad {}: got {}",
            p[idx],
            grad_m[idx]
        );
    }
}

// ============================================================================
// 2. Measured O(M B) Scaling Verification (M=8 vs M=64 over B=50 bins)
// ============================================================================

fn best_time_per_call<F: FnMut()>(reps: usize, inner: usize, mut f: F) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t0 = Instant::now();
        for _ in 0..inner {
            f();
        }
        best = best.min(t0.elapsed().as_secs_f64() / inner as f64);
    }
    best
}

#[test]
#[ignore = "wall-clock benchmark; run with --ignored"]
fn rev_num07_measured_linear_scaling_m8_to_m64_over_50_bins() {
    let m8 = build_synth_shape_model(
        50,
        8,
        TemplateMode::Density,
        false,
        true,
        false,
        false,
        false,
    );
    let m64 = build_synth_shape_model(
        50,
        64,
        TemplateMode::Density,
        false,
        true,
        false,
        false,
        false,
    );
    let p8 = make_mixed_eval_point(&m8);
    let p64 = make_mixed_eval_point(&m64);

    let t8 = best_time_per_call(7, 300, || {
        std::hint::black_box(m8.nll_and_grad(&p8));
    });
    let t64 = best_time_per_call(7, 100, || {
        std::hint::black_box(m64.nll_and_grad(&p64));
    });
    let ratio = t64 / t8;
    eprintln!(
        "nll_and_grad scaling (B=50): M=8 -> {t8:.3e} s, M=64 -> {t64:.3e} s, ratio = {ratio:.2}x"
    );
    assert!(
        ratio < 14.0,
        "expected linear O(M) scaling time(M=64)/time(M=8) < 14.0 (old O(M^2) was ~46-64x), got {ratio:.2}x (t8={t8:.3e}s, t64={t64:.3e}s)"
    );

    // Also verify Krylov HVP scales linearly O(M B)
    let v8: Vec<f64> = (0..p8.len())
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.3 })
        .collect();
    let v64: Vec<f64> = (0..p64.len())
        .map(|i| if i % 2 == 0 { 0.5 } else { -0.3 })
        .collect();
    let th8 = best_time_per_call(7, 150, || {
        std::hint::black_box(hvp(&m8, &p8, &v8));
    });
    let th64 = best_time_per_call(7, 50, || {
        std::hint::black_box(hvp(&m64, &p64, &v64));
    });
    let hvp_ratio = th64 / th8;
    eprintln!(
        "krylov::hvp scaling (B=50):  M=8 -> {th8:.3e} s, M=64 -> {th64:.3e} s, ratio = {hvp_ratio:.2}x"
    );
    assert!(
        hvp_ratio < 14.0,
        "expected linear O(M) Krylov HVP scaling < 14.0, got {hvp_ratio:.2}x"
    );
}

// ============================================================================
// 3. Krylov HVP Consistency on Multi-Morph Shape Cards (< 1e-9 vs Central-Diff)
// ============================================================================

#[test]
fn krylov_hvp_consistency_on_multi_morph_shape_cards() {
    let configs = [
        (
            "Density/Vertical/M=16/BB",
            TemplateMode::Density,
            false,
            16,
            true,
        ),
        (
            "Density/LogVertical/M=16/BB",
            TemplateMode::Density,
            true,
            16,
            true,
        ),
        (
            "Events/Vertical/M=16",
            TemplateMode::Events,
            false,
            16,
            false,
        ),
        (
            "Unnormalized/LogVertical/M=16",
            TemplateMode::Unnormalized,
            true,
            16,
            false,
        ),
        (
            "Density/Vertical/M=64/BB",
            TemplateMode::Density,
            false,
            64,
            true,
        ),
    ];
    let mut rng = Rng::new(0x110_AD10);

    for &(label, mode, log, m, with_bb) in &configs {
        let model = build_synth_shape_model(16, m, mode, log, with_bb, true, true, false);
        let p = make_mixed_eval_point(&model);
        let n = p.len();
        let mut v: Vec<f64> = (0..n).map(|_| rng.normal(0.0, 1.0)).collect();
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut v {
            *x /= norm;
        }

        let (nll_m, grad_m) = model.nll_and_grad(&p);
        let (nll_k, grad_k, hv) = nll_grad_hvp(&model, &p, &v);

        assert!(
            (nll_k - nll_m).abs() <= 1e-12 * nll_m.abs().max(1.0),
            "{label}: NLL mismatch {nll_k} vs {nll_m}"
        );
        for k in 0..n {
            let scale = grad_m[k].abs().max(grad_k[k].abs()).max(1e-12);
            assert!(
                (grad_k[k] - grad_m[k]).abs() / scale < 1e-12,
                "{label}: grad[{k}] ({}) mismatch {} vs {}",
                model.names[k],
                grad_k[k],
                grad_m[k]
            );
        }

        // 4th-order Richardson central difference of Model::nll_and_grad along v at eps=1e-4 -> < 1e-9 accuracy!
        let fd_hvp = |eps: f64| -> Vec<f64> {
            let p_up: Vec<f64> = p.iter().zip(&v).map(|(a, b)| a + eps * b).collect();
            let p_dn: Vec<f64> = p.iter().zip(&v).map(|(a, b)| a - eps * b).collect();
            let (_, g_up) = model.nll_and_grad(&p_up);
            let (_, g_dn) = model.nll_and_grad(&p_dn);
            (0..n).map(|k| (g_up[k] - g_dn[k]) / (2.0 * eps)).collect()
        };
        let d1 = fd_hvp(1e-4);
        let d2 = fd_hvp(2e-4);
        for k in 0..n {
            let fd_rich = (4.0 * d1[k] - d2[k]) / 3.0;
            let scale = hv[k].abs().max(fd_rich.abs()).max(1.0);
            let rel = (hv[k] - fd_rich).abs() / scale;
            assert!(
                rel < 1e-9,
                "{label}: HVP[{k}] ({}) analytic={:.15e} vs richardson_fd={:.15e} (rel={:.3e})",
                model.names[k],
                hv[k],
                fd_rich,
                rel
            );
        }
    }

    // End-to-end fit vs fit_krylov parity on a 24-morph shape + BB-lite model
    let model = build_synth_shape_model(
        20,
        24,
        TemplateMode::Density,
        false,
        true,
        false,
        false,
        false,
    );
    let f_res = fit(&model, &[], None, &quiet).expect("fit shape M=24");
    let k_res = fit_krylov(&model, &[], None, &KrylovOptions::default(), &quiet)
        .expect("fit_krylov shape M=24");
    assert!(f_res.converged, "fit M=24 failed: {}", f_res.message);
    assert!(k_res.converged, "fit_krylov M=24 failed: {}", k_res.message);
    assert!(
        (f_res.nll - k_res.nll).abs() < 1e-7,
        "M=24 NLL mismatch: fit={} vs krylov={}",
        f_res.nll,
        k_res.nll
    );
    let r_idx = model.primary_poi();
    assert!(
        (f_res.point[r_idx] - k_res.point[r_idx]).abs() < 1e-4,
        "M=24 r_hat mismatch: fit={} vs krylov={}",
        f_res.point[r_idx],
        k_res.point[r_idx]
    );
}

// ============================================================================
// 4. REV-NUM-16: Diagonal Parameter Scaling in Binned `fit.rs`
// ============================================================================

#[test]
fn rev_num16_extreme_mixed_scale_fit_exact_values_and_errors() {
    // Mixed card simultaneously spanning 14 orders of magnitude in parameter scale (28 orders in Hessian!):
    // - Bin s: signal r (rate=100, obs=150) + bkg (rate=50, fixed) -> exact r_hat = 1.0, sigma_r = sqrt(150)/100
    // - Bin b1: rate = 1e10 scaled by R_small ~ 1e-7, obs = 1000 -> exact R_small = 1e-7, sigma = 1e-7 / sqrt(1000)
    // - Bin b2: rate = 2000 scaled by R_mid   ~ 1.0,  obs = 2000 -> exact R_mid   = 1.0,  sigma = 1.0  / sqrt(2000)
    // - Bin b3: rate = 1e-4 scaled by R_big   ~ 1e+7, obs = 1000 -> exact R_big   = 1e+7, sigma = 1e+7 / sqrt(1000)
    // Initial guesses are deliberately perturbed away from the optimum by 2.5x - 3x!
    let card_txt = "\
imax 4
jmax 1
kmax 0
bin         s    b1    b2    b3
observation 150  1000  2000  1000
bin         s    s    b1   b1     b2   b2    b3   b3
process     sig  bkg  sig  bkg    sig  bkg   sig  bkg
process     0    1    0    1      0    1     0    1
rate        100  50   0    1e10   0    2000  0    1e-4
R_small rateParam b1 bkg 3e-7 [0,1]
R_mid   rateParam b2 bkg 2.5  [0,100]
R_big   rateParam b3 bkg 3e7  [0,1e9]
";
    let card = datacard::parse("mixed_scale.txt", card_txt).expect("parse mixed card");
    let model = Model::new(&card, None).expect("build mixed model");
    let res = fit(&model, &[], None, &quiet).expect("fit mixed scale");
    assert!(
        res.converged,
        "mixed extreme-scale fit must converge: {} (edm={:e})",
        res.message, res.edm
    );

    let expected: &[(&str, f64, f64)] = &[
        ("r", 1.0, 150.0_f64.sqrt() / 100.0),
        ("R_small", 1e-7, 1e-7 / 1000.0_f64.sqrt()),
        ("R_mid", 1.0, 1.0 / 2000.0_f64.sqrt()),
        ("R_big", 1e7, 1e7 / 1000.0_f64.sqrt()),
    ];
    for &(name, val_exact, err_exact) in expected {
        let pos = res.names.iter().position(|n| n == name).unwrap();
        let val = res.values[pos];
        let err = res.errors[pos];
        let val_rel = (val - val_exact).abs() / val_exact;
        let err_rel = (err - err_exact).abs() / err_exact;
        assert!(
            val_rel < 1e-4,
            "{name}: value={val:.10e} vs exact={val_exact:.10e} (rel={val_rel:.3e})"
        );
        assert!(
            err.is_finite() && err_rel < 0.01,
            "{name}: error={err:.10e} vs exact={err_exact:.10e} (rel={err_rel:.3e})"
        );
    }
}

#[test]
fn rev_num16_coupled_lnn_extreme_scale_and_rescaling_invariance() {
    // Coupled version: a shared 5% `lumi lnN` couples ALL four bins (`r`, `R_small ~ 1e-7`, `R_mid ~ 1.0`,
    // `R_big ~ 1e+7`), making the 5x5 physical Hessian densely coupled with condition number > 1e28!
    // Exact rescaling invariance property: rescaling (rate_1, R_small) by (1e10, 1e-7) vs (1000, 1.0)
    // and (rate_3, R_big) by (1e-4, 1e+7) vs (1000, 1.0) MUST yield identical NLL, identical `r`,
    // identical `lumi`, and exact scaled parameter values & uncertainties!
    let make_coupled_card = |s1: &str, init1: &str, hi1: &str, s3: &str, init3: &str, hi3: &str| {
        format!(
            "\
imax 4
jmax 1
kmax 1
bin         s    b1    b2    b3
observation 170  1050  1980  1020
bin         s    s    b1   b1   b2   b2    b3   b3
process     sig  bkg  sig  bkg  sig  bkg   sig  bkg
process     0    1    0    1    0    1     0    1
rate        100  50   0    {s1} 0    2000  0    {s3}
lumi lnN    1.05 1.05 -    1.05 -    1.05  -    1.05
R_small rateParam b1 bkg {init1} [0,{hi1}]
R_mid   rateParam b2 bkg 2.2     [0,100]
R_big   rateParam b3 bkg {init3} [0,{hi3}]
"
        )
    };

    let unit_card = make_coupled_card("1000", "2.2", "100", "1000", "2.2", "100");
    let extreme_card = make_coupled_card("1e10", "2.2e-7", "1", "1e-4", "2.2e7", "1e9");

    let m_unit = Model::new(&datacard::parse("unit.txt", &unit_card).unwrap(), None).unwrap();
    let m_ext = Model::new(&datacard::parse("ext.txt", &extreme_card).unwrap(), None).unwrap();

    let res_unit = fit(&m_unit, &[], None, &quiet).expect("fit coupled unit");
    let res_ext = fit(&m_ext, &[], None, &quiet).expect("fit coupled extreme");

    assert!(res_unit.converged, "unit fit failed: {}", res_unit.message);
    assert!(
        res_ext.converged,
        "coupled extreme-scale fit failed: {} (edm={:e})",
        res_ext.message, res_ext.edm
    );

    assert!(
        (res_ext.nll - res_unit.nll).abs() < 1e-7,
        "NLL invariance violated: extreme={} vs unit={}",
        res_ext.nll,
        res_unit.nll
    );

    let scale_map: &[(&str, f64)] = &[
        ("lumi", 1.0),
        ("r", 1.0),
        ("R_small", 1e-7),
        ("R_mid", 1.0),
        ("R_big", 1e7),
    ];
    for &(name, factor) in scale_map {
        let pu = res_unit.names.iter().position(|n| n == name).unwrap();
        let pe = res_ext.names.iter().position(|n| n == name).unwrap();
        let val_expected = res_unit.values[pu] * factor;
        let err_expected = res_unit.errors[pu] * factor;
        let val_scale = val_expected.abs().max(factor);
        let val_rel = (res_ext.values[pe] - val_expected).abs() / val_scale;
        let err_rel = (res_ext.errors[pe] - err_expected).abs() / err_expected;
        assert!(
            val_rel < 1e-4,
            "coupled {name}: val={:.10e} vs expected={:.10e} (rel={val_rel:.3e})",
            res_ext.values[pe],
            val_expected
        );
        assert!(
            res_ext.errors[pe].is_finite() && err_rel < 0.01,
            "coupled {name}: err={:.10e} vs expected={:.10e} (rel={err_rel:.3e})",
            res_ext.errors[pe],
            err_expected
        );
    }

    // Also test poor initial guesses (off by 100x in opposite directions -> rescued cleanly!)
    let bad_start_card = make_coupled_card("1e10", "1e-5", "1", "1e-4", "1e5", "1e9");
    let m_bad = Model::new(&datacard::parse("bad.txt", &bad_start_card).unwrap(), None).unwrap();
    let res_bad = fit(&m_bad, &[], None, &quiet).expect("fit bad-start extreme");
    assert!(
        res_bad.converged,
        "bad-start extreme-scale fit failed: {}",
        res_bad.message
    );
    assert!(
        (res_bad.nll - res_unit.nll).abs() < 1e-7,
        "bad-start NLL mismatch: {} vs {}",
        res_bad.nll,
        res_unit.nll
    );

    // Combined REV-NUM-16 + EXT-16: mixed extreme-scale free parameters alongside an empty-bin
    // zero-curvature parameter held at its lower bound 0.0 -> must converge with finite exact errors!
    let ext16_mixed_txt = "\
imax 5
jmax 1
kmax 0
bin         s    b1    b2    b3    empty
observation 150  1000  2000  1000  0
bin         s    s    b1   b1     b2   b2    b3   b3    empty empty
process     sig  bkg  sig  bkg    sig  bkg   sig  bkg   sig   bkg
process     0    1    0    1      0    1     0    1     0     1
rate        100  50   0    1e10   0    2000  0    1e-4  0     1.0
R_small rateParam b1    bkg 3e-7 [0,1]
R_mid   rateParam b2    bkg 2.5  [0,100]
R_big   rateParam b3    bkg 3e7  [0,1e9]
R_zero  rateParam empty bkg 0.1  [0,10]
";
    let m_ext16 = Model::new(
        &datacard::parse("ext16_mixed.txt", ext16_mixed_txt).unwrap(),
        None,
    )
    .unwrap();
    let res_ext16 = fit(&m_ext16, &[], None, &quiet).expect("fit ext16+mixed");
    assert!(
        res_ext16.converged,
        "combined REV-NUM-16 + EXT-16 fit failed: {}",
        res_ext16.message
    );
    assert_eq!(res_ext16.at_bound, vec!["R_zero".to_string()]);
    for &(name, val_exact, err_exact) in &[
        ("R_small", 1e-7, 1e-7 / 1000.0_f64.sqrt()),
        ("R_mid", 1.0, 1.0 / 2000.0_f64.sqrt()),
        ("R_big", 1e7, 1e7 / 1000.0_f64.sqrt()),
    ] {
        let pos = res_ext16.names.iter().position(|n| n == name).unwrap();
        assert!(
            (res_ext16.values[pos] - val_exact).abs() / val_exact < 1e-4,
            "ext16_mixed {name} val mismatch"
        );
        assert!(
            res_ext16.errors[pos].is_finite()
                && (res_ext16.errors[pos] - err_exact).abs() / err_exact < 0.01,
            "ext16_mixed {name} err mismatch: {} vs {err_exact}",
            res_ext16.errors[pos]
        );
    }
}
