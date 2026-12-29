//! `--robust-hesse` with `autoMCStats`: the Hessian is over the fitted parameters and every bin's
//! Barlow-Beeston-lite parameter, each stepped with the others held, as Combine's RobustHesse does once the analytic
//! Barlow-Beeston is switched off after the fit. Stepping only the fitted parameters over the likelihood profiled in
//! the per-bin ones is the same on a parabola and differs elsewhere.
//!
//! The pattern is a control-region fit: a fake-rate scale factor (`rateParam`) that the data fix only in its product
//! with a lepton-efficiency lnN nuisance, on bins of tens of events whose templates have few MC events. The reference
//! is Combine's algorithm (`robust_hesse`, checked against Combine on cards without `autoMCStats`) on the card's
//! likelihood written out over all its parameters.

use hep_combine::datacard::parse;
use hep_combine::fit::fit;
use hep_combine::model::Model;
use hep_combine::quiet;
use hep_combine::robust_hesse::{
    self, robust_hesse, robust_hesse_with_protected, robust_hesse_with_separate_pairs,
};

const BINS: usize = 4;
const FAKE: [f64; BINS] = [14.0, 21.0, 30.0, 6.0];
const TOP: [f64; BINS] = [8.0, 10.0, 12.0, 5.0];
/// MC error over content of the two backgrounds: templates of 3 and 11 MC events a bin.
const REL_FAKE: f64 = 0.60;
const REL_TOP: f64 = 0.30;
const OBSERVED: [f64; BINS] = [40.0, 60.0, 80.0, 25.0];
const FITTED: [&str; 3] = ["id_eff", "xs_top", "sf_fake"];

fn card_text(scale: f64, observed: [f64; BINS]) -> String {
    let rates: Vec<String> = (0..BINS)
        .map(|b| format!("1 {} {}", FAKE[b] * scale, TOP[b] * scale))
        .collect();
    let obs: Vec<String> = observed.iter().map(|n| n.to_string()).collect();
    format!(
        "imax 4\njmax 2\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin a b c d\nobservation {}\n\
         bin a a a b b b c c c d d d\nprocess sig fake top sig fake top sig fake top sig fake top\n\
         process 0 1 2 0 1 2 0 1 2 0 1 2\nrate {}\n\
         id_eff lnN - 1.3 - - 1.3 - - 1.3 - - 1.3 -\nxs_top lnN - - 1.1 - - 1.1 - - 1.1 - - 1.1\n\
         sf_fake rateParam * fake 1 [0.01,10]\n* autoMCStats 0 1 1\n",
        obs.join(" "),
        rates.join(" ")
    )
}

/// The card's model, with templates of relative MC errors `rel_fake` and `rel_top`.
fn model(scale: f64, observed: [f64; BINS], rel_fake: f64, rel_top: f64) -> Model {
    let card = parse("cr.txt", &card_text(scale, observed)).expect("valid card");
    let mc: Vec<(f64, f64)> = card
        .rates
        .iter()
        .enumerate()
        .map(|(i, &rate)| (rate, rate * [0.1, rel_fake, rel_top][i % 3]))
        .collect();
    let m = Model::new(&card, Some(&mc)).expect("valid model");
    assert!(
        m.bb.iter().all(|&b| b),
        "every bin has its Barlow-Beeston-lite parameter: {:?}",
        m.bb
    );
    m
}

/// The background-only likelihood of the card written out, as a function of `[id_eff, xs_top, sf_fake, x_a .. x_d]`:
/// Combine's once its analytic Barlow-Beeston is off.
fn explicit_nll(
    scale: f64,
    observed: [f64; BINS],
    rel_fake: f64,
    rel_top: f64,
) -> impl Fn(&[f64]) -> f64 + Sync {
    move |p: &[f64]| {
        let (id_eff, xs_top, sf_fake) = (p[0], p[1], p[2]);
        let mut nll = 0.5 * (id_eff * id_eff + xs_top * xs_top);
        for b in 0..BINS {
            let fake = FAKE[b] * scale * 1.3_f64.powf(id_eff) * sf_fake;
            let top = TOP[b] * scale * 1.1_f64.powf(xs_top);
            let t = ((rel_fake * fake).powi(2) + (rel_top * top).powi(2)).sqrt();
            let x = p[3 + b];
            let mu = fake + top + t * x;
            if mu <= 0.0 {
                return f64::INFINITY;
            }
            nll += mu - observed[b] * mu.ln() + 0.5 * x * x;
        }
        nll
    }
}

struct Compared {
    /// `robust_hesse::apply`: errors of `FITTED`.
    applied: [f64; 3],
    /// Combine's algorithm on the explicit likelihood over all seven parameters.
    full: [f64; 3],
    /// The same algorithm over the three fitted parameters, the per-bin ones profiled.
    profiled: [f64; 3],
    /// `apply`'s covariance against the explicit one, largest difference relative to the errors' product.
    covariance_diff: f64,
    log: Vec<String>,
}

fn compare(scale: f64, observed: [f64; BINS], rel_fake: f64, rel_top: f64) -> Compared {
    let m = model(scale, observed, rel_fake, rel_top);
    let fixed = [("r".to_string(), 0.0)];
    let fitted = fit(&m, &fixed, None, &quiet).expect("fit");
    assert!(fitted.converged, "{}", fitted.message);
    let at = |name: &str| {
        fitted
            .names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("{name} is fitted"))
    };
    let order: Vec<usize> = FITTED.iter().map(|n| at(n)).collect();

    let mut res = fitted.clone();
    let lines = std::sync::Mutex::new(Vec::new());
    robust_hesse::apply(&m, &mut res, &|s: &str| {
        lines.lock().unwrap().push(s.to_string())
    });

    // the reference: every parameter, the bins' at their best values, first step 1 and effective bounds (-inf, +inf)
    let x_best = m.expected(&fitted.point).1;
    let mut values: Vec<f64> = order.iter().map(|&k| fitted.values[k]).collect();
    let mut steps: Vec<f64> = order.iter().map(|&k| fitted.errors[k]).collect();
    let mut bounds: Vec<(f64, f64)> = FITTED
        .iter()
        .map(|n| m.bounds[m.index(n).unwrap()])
        .collect();
    let profiled_nll = |x: &[f64]| {
        let mut p = fitted.point.clone();
        for (n, v) in FITTED.iter().zip(x) {
            p[m.index(n).unwrap()] = *v;
        }
        m.nll(&p)
    };
    let profiled = robust_hesse(&profiled_nll, &values, &steps, &bounds);
    values.extend(&x_best);
    steps.extend([1.0; BINS]);
    bounds.extend((0..BINS).map(|j| m.bb_effective_bounds(j)));
    let explicit = explicit_nll(scale, observed, rel_fake, rel_top);
    // (the two likelihoods are one function: the model's with its per-bin parameters held is the explicit one)
    let frozen = m.with_bb_frozen(x_best.iter().map(|&x| Some(x + 0.25)).collect());
    let mut shifted = values.clone();
    for v in &mut shifted[3..] {
        *v += 0.25;
    }
    let d_model = frozen.nll(&fitted.point) - m.nll(&fitted.point);
    let d_explicit = explicit(&shifted) - explicit(&values);
    assert!(
        (d_model - d_explicit).abs() < 1e-9 * d_explicit.abs().max(1.0),
        "{d_model} against {d_explicit}"
    );
    let full = robust_hesse(&explicit, &values, &steps, &bounds);
    assert!(full.removed.is_empty() && profiled.removed.is_empty());

    let mut covariance_diff = 0.0_f64;
    for (i, &a) in order.iter().enumerate() {
        for (j, &b) in order.iter().enumerate() {
            let d = (res.covariance[(a, b)] - full.covariance[(i, j)]).abs()
                / (full.errors[i] * full.errors[j]);
            covariance_diff = covariance_diff.max(d);
        }
    }
    Compared {
        applied: [
            res.errors[order[0]],
            res.errors[order[1]],
            res.errors[order[2]],
        ],
        full: [full.errors[0], full.errors[1], full.errors[2]],
        profiled: [profiled.errors[0], profiled.errors[1], profiled.errors[2]],
        covariance_diff,
        log: lines.into_inner().unwrap(),
    }
}

fn assert_same(what: &str, got: [f64; 3], want: [f64; 3], tolerance: f64) {
    for ((name, g), w) in FITTED.iter().zip(got).zip(want) {
        assert!(
            (g / w - 1.0).abs() < tolerance,
            "{what}, {name}: {g} against {w}"
        );
    }
}

/// On bins of tens of events the two ways differ by percents in the scale factor and the nuisance it is degenerate
/// with (3.7% and 6.5% here; 4% on the 148-bin card that showed it against Combine), and `apply` gives Combine's.
#[test]
fn the_hessian_is_over_the_bins_parameters_too() {
    let c = compare(1.0, OBSERVED, REL_FAKE, REL_TOP);
    println!(
        "applied {:?}\nfull    {:?}\nprofiled {:?}",
        c.applied, c.full, c.profiled
    );
    assert_same("apply", c.applied, c.full, 1e-6);
    assert!(
        c.covariance_diff < 1e-6,
        "covariance: {}",
        c.covariance_diff
    );
    // what stepping the fitted parameters alone gives: larger errors for the degenerate pair, none for the third
    for (k, low, high) in [(0, 0.02, 0.06), (1, -0.002, 0.002), (2, 0.04, 0.09)] {
        let off = c.profiled[k] / c.full[k] - 1.0;
        assert!(
            low < off && off < high,
            "{}: profiled {} against {} ({off:+.4})",
            FITTED[k],
            c.profiled[k],
            c.full[k]
        );
    }
    assert!(
        c.log.iter().any(
            |l| l.contains("over 3 fitted parameters and the 4 bins' MC-statistics parameters")
        ),
        "{:?}",
        c.log
    );
}

/// Templates with MC errors of a part in ten thousand leave the bins' parameters nothing to do: both ways give one
/// answer, on a likelihood that is no more of a parabola than before.
#[test]
fn with_negligible_mc_errors_the_two_are_one() {
    let c = compare(1.0, OBSERVED, 1e-4, 1e-4);
    println!(
        "applied {:?}\nfull    {:?}\nprofiled {:?}",
        c.applied, c.full, c.profiled
    );
    assert_same("apply", c.applied, c.full, 1e-6);
    assert_same("the fitted parameters alone", c.profiled, c.full, 1e-6);
}

/// A card without `autoMCStats` has no such parameter: the Hessian is the one over the fitted parameters, to the bit.
#[test]
fn a_card_without_mc_statistics_is_unchanged() {
    let text = card_text(1.0, OBSERVED).replace("* autoMCStats 0 1 1\n", "");
    let card = parse(
        "plain.txt",
        &text.replace("shapes * * hists.root $CHANNEL/$PROCESS\n", ""),
    )
    .expect("valid card");
    let m = Model::new(&card, None).expect("valid model");
    assert!(m.bb.iter().all(|&b| !b));
    let fitted = fit(&m, &[("r".to_string(), 0.0)], None, &quiet).expect("fit");
    let mut res = fitted.clone();
    let lines = std::sync::Mutex::new(Vec::new());
    robust_hesse::apply(&m, &mut res, &|s: &str| {
        lines.lock().unwrap().push(s.to_string())
    });
    let idx: Vec<usize> = fitted.names.iter().map(|n| m.index(n).unwrap()).collect();
    let bounds: Vec<(f64, f64)> = idx.iter().map(|&i| m.bounds[i]).collect();
    let nll = |x: &[f64]| {
        let mut p = fitted.point.clone();
        for (&i, v) in idx.iter().zip(x) {
            p[i] = *v;
        }
        m.nll(&p)
    };
    let plain = robust_hesse(&nll, &fitted.values, &fitted.errors, &bounds);
    assert_eq!(res.errors, plain.errors);
    assert_eq!(res.covariance, plain.covariance);
    assert!(!lines
        .into_inner()
        .unwrap()
        .iter()
        .any(|l| l.contains("MC-statistics")));
}

/// Pairs that share no term are not evaluated, and nothing else changes.
#[test]
fn separate_pairs_cost_nothing_and_change_nothing() {
    // 0 is tied to 1 and to 2; 1 and 2 meet in no term
    let f = |x: &[f64]| {
        0.5 * (x[0] * x[0] + 2.0 * x[1] * x[1] + 3.0 * x[2] * x[2]) + 0.4 * x[0] * x[1]
            - 0.7 * x[0] * x[2]
            + 0.05 * x[1].powi(4)
            + 0.02 * x[0].powi(3)
    };
    let (x, start, bounds) = ([0.0; 3], [0.5; 3], [(-5.0, 5.0); 3]);
    let all = robust_hesse_with_protected(&f, &x, &start, &bounds, &[]);
    let sparse =
        robust_hesse_with_separate_pairs(&f, &x, &start, &bounds, &[], &|a, b| (a, b) == (1, 2));
    assert_eq!(all.evaluations - sparse.evaluations, 4);
    for i in 0..3 {
        for j in 0..3 {
            let d = (all.covariance[(i, j)] - sparse.covariance[(i, j)]).abs();
            assert!(
                d < 1e-12,
                "({i}, {j}): {} against {}",
                all.covariance[(i, j)],
                sparse.covariance[(i, j)]
            );
        }
    }
}

/// Helper: brute-force full-space reference over `(active fitted + active BB-lite)` via `robust_hesse_with_separate_pairs`.
fn brute_force_full_space(
    m: &Model,
    fitted: &hep_combine::fit::FitResult,
) -> (nalgebra::DMatrix<f64>, Vec<f64>, Vec<usize>) {
    let free: Vec<usize> = fitted.names.iter().map(|n| m.index(n).unwrap()).collect();
    let active_idx: Vec<usize> = (0..fitted.names.len())
        .filter(|&k| {
            let is_poi = m.pois.contains(&free[k]) || fitted.names[k] == m.poi;
            is_poi || !fitted.at_bound.contains(&fitted.names[k])
        })
        .collect();
    let n_fitted = active_idx.len();
    let active_model: Vec<usize> = active_idx.iter().map(|&k| free[k]).collect();
    let bb_bins: Vec<usize> = (0..m.bb.len())
        .filter(|&j| m.bb[j] && m.bb_frozen[j].is_none() && !m.channel_mask[j])
        .collect();
    let bb_best = m.expected(&fitted.point).1;
    let diag_fallback = active_idx
        .iter()
        .any(|&k| !(fitted.errors[k] > 0.0 && fitted.errors[k].is_finite()))
        .then(|| hep_combine::krylov::hessian_diag(m, &fitted.point));
    let mut values: Vec<f64> = active_idx.iter().map(|&k| fitted.values[k]).collect();
    let mut steps: Vec<f64> = active_idx
        .iter()
        .map(|&k| {
            let e = fitted.errors[k];
            if e > 0.0 && e.is_finite() {
                e
            } else if let Some(ref d) = diag_fallback {
                let dk = d[free[k]];
                if dk > 0.0 && dk.is_finite() {
                    1.0 / dk.sqrt()
                } else {
                    1e-3
                }
            } else {
                1e-3
            }
        })
        .collect();
    let mut bounds: Vec<(f64, f64)> = active_idx.iter().map(|&k| m.bounds[free[k]]).collect();
    let protected: Vec<usize> = active_idx
        .iter()
        .enumerate()
        .filter_map(|(pos, &k)| {
            (m.pois.contains(&free[k]) || fitted.names[k] == m.poi).then_some(pos)
        })
        .collect();
    for &j in &bb_bins {
        let v = bb_best[j];
        let (lo, hi) = m.bb_effective_bounds(j);
        values.push(v);
        steps.push(1.0);
        bounds.push((lo.min(v), hi.max(v)));
    }
    let mut held_at = m.bb_frozen.clone();
    for &j in &bb_bins {
        held_at[j] = Some(bb_best[j]);
    }
    let held = m.with_bb_frozen(held_at);
    let point = fitted.point.clone();
    let nll = |x: &[f64]| {
        let mut p = point.clone();
        for (k, &i) in active_model.iter().enumerate() {
            p[i] = x[k];
        }
        let mut moved: Option<Model> = None;
        for (k, &j) in bb_bins.iter().enumerate() {
            let v = x[n_fitted + k];
            if v != bb_best[j] {
                moved.get_or_insert_with(|| held.clone()).bb_frozen[j] = Some(v);
            }
        }
        moved.as_ref().unwrap_or(&held).nll(&p)
    };
    let r =
        robust_hesse_with_separate_pairs(&nll, &values, &steps, &bounds, &protected, &|a, b| {
            a >= n_fitted && b >= n_fitted
        });
    let mut full_cov = nalgebra::DMatrix::zeros(fitted.names.len(), fitted.names.len());
    for (ra, &ia) in active_idx.iter().enumerate() {
        for (rb, &ib) in active_idx.iter().enumerate() {
            full_cov[(ia, ib)] = r.covariance[(ra, rb)];
        }
    }
    let full_err: Vec<f64> = (0..fitted.names.len())
        .map(|i| {
            if full_cov[(i, i)] >= 0.0 {
                full_cov[(i, i)].sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();
    (full_cov, full_err, r.removed)
}

fn assert_cov_close(
    what: &str,
    got: &hep_combine::fit::FitResult,
    want_cov: &nalgebra::DMatrix<f64>,
    want_err: &[f64],
    tol: f64,
) {
    assert_eq!(got.errors.len(), want_err.len());
    for (i, name) in got.names.iter().enumerate() {
        if want_err[i] == 0.0 {
            assert_eq!(
                got.errors[i], 0.0,
                "{what}: {name} expected 0 error, got {}",
                got.errors[i]
            );
        } else {
            let rel = (got.errors[i] / want_err[i] - 1.0).abs();
            assert!(
                rel < tol,
                "{what}: {name} err {} vs {} (rel {rel:.3e})",
                got.errors[i],
                want_err[i]
            );
        }
        for j in 0..got.names.len() {
            let denom = (want_err[i] * want_err[j]).max(1e-12);
            let d = (got.covariance[(i, j)] - want_cov[(i, j)]).abs() / denom;
            assert!(
                d < tol,
                "{what}: cov({},{}) {} vs {} (rel {d:.3e})",
                got.names[i],
                got.names[j],
                got.covariance[(i, j)],
                want_cov[(i, j)]
            );
        }
    }
}

/// Under Combine's default `OPTIMIZE_BOUNDS=1`, `prop_bin*` bounds are removed (`(-inf, +inf)`), whereas
/// under `OPTIMIZE_BOUNDS=0` (`bb_range = Some(7.0)`) they stay in `[-7, 7]`. A high-pull bin (`x_d > 6.5`)
/// must step symmetrically past 7 in the default case and switch to a one-sided stencil only when bounded.
#[test]
fn high_pull_bb_parameter_respects_optimize_bounds() {
    // High-stats bins a-c pin `sf_fake`/`xs_top` near 1 while bin d has a large excess -> `x_d > 7.5` when unbounded.
    let obs = [2200.0, 3100.0, 4200.0, 2600.0];
    let m_unbounded = model(100.0, obs, 0.04, 0.04);
    assert_eq!(m_unbounded.bb_range, None);
    let fitted_u = fit(&m_unbounded, &[("r".to_string(), 0.0)], None, &quiet).expect("fit");
    let x_u = m_unbounded.expected(&fitted_u.point).1;
    assert!(
        x_u[3] > 7.5,
        "expected high BB pull > 7.5 in bin d, got {}",
        x_u[3]
    );

    let mut res_u = fitted_u.clone();
    robust_hesse::apply(&m_unbounded, &mut res_u, &quiet);
    let (cov_u, err_u, _) = brute_force_full_space(&m_unbounded, &fitted_u);
    assert_cov_close("unbounded high-pull", &res_u, &cov_u, &err_u, 1e-10);

    // Now clamp BB range to ±7 (OPTIMIZE_BOUNDS=0): x_d sits at +7 so the upper stencil side is clipped.
    let mut m_bounded = m_unbounded.clone();
    m_bounded.bb_range = Some(7.0);
    let fitted_b = fit(&m_bounded, &[("r".to_string(), 0.0)], None, &quiet).expect("fit bounded");
    let x_b = m_bounded.expected(&fitted_b.point).1;
    assert!(
        (x_b[3] - 7.0).abs() < 1e-9,
        "expected bounded BB pull clamped at 7, got {}",
        x_b[3]
    );

    let mut res_b = fitted_b.clone();
    robust_hesse::apply(&m_bounded, &mut res_b, &quiet);
    let (cov_b, err_b, _) = brute_force_full_space(&m_bounded, &fitted_b);
    assert_cov_close("bounded high-pull", &res_b, &cov_b, &err_b, 1e-8);

    // And verify that unbounded vs bounded actually differ on this high-pull card
    let max_diff = res_u
        .errors
        .iter()
        .zip(&res_b.errors)
        .map(|(a, b)| (a / b - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff > 1e-3,
        "expected unbounded vs [-7,7] high-pull errors to differ, max_diff={max_diff:.3e}"
    );
}

/// A bin whose only MC error comes from signal under `autoMCStats 0 1 1` has `t_b == 0` when `r = 0`
/// (B-only or S+B at bound). When `bb_gobs != 0` (as in toys or post-fit Asimov), its exact minimum is
/// `bb_gobs`, not `0.0`.
#[test]
fn zero_mc_error_bin_with_nonzero_gobs_centers_at_gobs() {
    let text = "\
imax 2
jmax 1
kmax *
shapes * * hists.root $CHANNEL/$PROCESS
bin a sigdom
observation 40 0
bin a a sigdom sigdom
process sig fake sig fake
process 0 1 0 1
rate 1 14 5 0.01
id_eff lnN - 1.3 - -
sf_fake rateParam a fake 1 [0.01,10]
* autoMCStats 0 1 1
";
    let card = parse("sigdom.txt", text).expect("valid card");
    // Background in `sigdom` has zero MC error; only signal has MC error -> `t_b[1] == 0` at `r = 0`!
    let mc = vec![(1.0, 0.1), (14.0, 14.0 * 0.6), (5.0, 1.5), (0.01, 0.0)];
    let mut m = Model::new(&card, Some(&mc)).expect("valid model");
    assert!(
        m.bb[0] && m.bb[1],
        "both bins should have BB-lite params: {:?}",
        m.bb
    );
    m.bb_gobs[1] = 1.8;

    // B-only fit (`r = 0`): bin 1 has `t_b == 0`, so `bb_best[1]` must be `1.8`.
    let fitted_b = fit(&m, &[("r".to_string(), 0.0)], None, &quiet).expect("b-only fit");
    let x_b = m.expected(&fitted_b.point).1;
    assert!(
        (x_b[1] - 1.8).abs() < 1e-12,
        "expected bb_best[1] == 1.8, got {}",
        x_b[1]
    );
    let mut res_b = fitted_b.clone();
    robust_hesse::apply(&m, &mut res_b, &quiet);
    let (cov_b, err_b, _) = brute_force_full_space(&m, &fitted_b);
    assert_cov_close("sigdom b-only", &res_b, &cov_b, &err_b, 1e-10);

    // S+B fit (`n_obs[1] = 0` pushes `r` to lower bound `0.0`): stepping `r > 0` activates `t_b[1] > 0`!
    let fitted_s = fit(&m, &[], None, &quiet).expect("s+b fit");
    let r_idx = fitted_s.names.iter().position(|n| n == "r").unwrap();
    assert!(
        fitted_s.values[r_idx] < 1e-6,
        "expected r at bound 0, got {}",
        fitted_s.values[r_idx]
    );
    let mut res_s = fitted_s.clone();
    robust_hesse::apply(&m, &mut res_s, &quiet);
    let (cov_s, err_s, _) = brute_force_full_space(&m, &fitted_s);
    assert_cov_close("sigdom s+b at r=0", &res_s, &cov_s, &err_s, 1e-10);
}

/// S+B fits with `autoMCStats` — both interior (`r > 0`) and on the lower bound (`r = 0`) —
/// must match the explicit full-space likelihood.
#[test]
fn sb_fit_free_and_at_bound_matches_explicit_full_space() {
    // 1. Interior S+B fit (`sig` enhanced in bin `a` with excess observed so `r_hat > 1`)
    let card_str = "\
imax 4
jmax 2
kmax *
shapes * * hists.root $CHANNEL/$PROCESS
bin a b c d
observation 80 60 80 25
bin a a a b b b c c c d d d
process sig fake top sig fake top sig fake top sig fake top
process 0 1 2 0 1 2 0 1 2 0 1 2
rate 10 14 8 1 21 10 1 30 12 1 6 5
id_eff lnN - 1.3 - - 1.3 - - 1.3 - - 1.3 -
xs_top lnN - - 1.1 - - 1.1 - - 1.1 - - 1.1
sf_fake rateParam * fake 1 [0.01,10]
* autoMCStats 0 1 1
";
    let card = parse("sb_int.txt", card_str).expect("valid card");
    let mc: Vec<(f64, f64)> = card
        .rates
        .iter()
        .enumerate()
        .map(|(i, &rate)| (rate, rate * [0.1, REL_FAKE, REL_TOP][i % 3]))
        .collect();
    let m_int = Model::new(&card, Some(&mc)).expect("valid model");
    let fitted_int = fit(&m_int, &[], None, &quiet).expect("s+b interior fit");
    let r_pos = fitted_int.names.iter().position(|n| n == "r").unwrap();
    assert!(
        fitted_int.values[r_pos] > 0.5,
        "expected interior r_hat > 0.5, got {}",
        fitted_int.values[r_pos]
    );
    let mut res_int = fitted_int.clone();
    robust_hesse::apply(&m_int, &mut res_int, &quiet);
    let (cov_int, err_int, _) = brute_force_full_space(&m_int, &fitted_int);
    assert_cov_close("s+b interior", &res_int, &cov_int, &err_int, 1e-10);

    // 2. Boundary S+B fit (`r = 0` at lower bound; POI stays active with one-sided stencil)
    let card_r0 = card_str.replace("observation 80 60 80 25", "observation 40 60 80 25");
    let card0 = parse("sb_r0.txt", &card_r0).expect("valid card");
    let m_r0 = Model::new(&card0, Some(&mc)).expect("valid model");
    let fitted_r0 = fit(&m_r0, &[], None, &quiet).expect("s+b r=0 fit");
    let r_pos0 = fitted_r0.names.iter().position(|n| n == "r").unwrap();
    assert!(
        fitted_r0.values[r_pos0] < 1e-6,
        "expected r_hat at bound 0, got {}",
        fitted_r0.values[r_pos0]
    );
    let mut res_r0 = fitted_r0.clone();
    robust_hesse::apply(&m_r0, &mut res_r0, &quiet);
    let (cov_r0, err_r0, _) = brute_force_full_space(&m_r0, &fitted_r0);
    assert_cov_close("s+b r=0 bound", &res_r0, &cov_r0, &err_r0, 1e-10);
    assert!(res_r0.errors[r_pos0].is_finite() && res_r0.errors[r_pos0] > 0.0);
}

/// Mixed `autoMCStats 10 0 1` (bins below threshold get per-process Poisson/Gaussian fitted params,
/// bins above threshold get merged Gaussian BB-lite params) matches brute-force full space.
#[test]
fn mixed_threshold_auto_mc_stats_matches_brute_force() {
    let text = card_text(1.0, OBSERVED).replace("* autoMCStats 0 1 1\n", "* autoMCStats 10 0 1\n");
    let card = parse("thresh10.txt", &text).expect("valid card");
    // Bins a, b get small rel errors (n_eff > 10 -> merged BB-lite); bins c, d get large rel errors (n_eff <= 10 -> per-process)
    let mc: Vec<(f64, f64)> = card
        .rates
        .iter()
        .enumerate()
        .map(|(i, &rate)| {
            let b = i / 3;
            let rel = if b < 2 {
                [0.1, 0.25, 0.20][i % 3]
            } else {
                [0.1, 0.60, 0.50][i % 3]
            };
            (rate, rate * rel)
        })
        .collect();
    let m = Model::new(&card, Some(&mc)).expect("valid model");
    assert!(
        m.bb[0] && m.bb[1] && !m.bb[2] && !m.bb[3],
        "expected mixed bb bins: {:?}",
        m.bb
    );
    assert!(
        m.names.iter().any(|n| n.starts_with("prop_bin")),
        "expected per-process MC-stat params in model.names"
    );

    let fitted = fit(&m, &[("r".to_string(), 0.0)], None, &quiet).expect("fit");
    let mut res = fitted.clone();
    robust_hesse::apply(&m, &mut res, &quiet);
    let (cov, err, _) = brute_force_full_space(&m, &fitted);
    assert_cov_close("mixed threshold=10", &res, &cov, &err, 1e-10);
}

/// Pinned-zero `n_obs = 0` BB-lite kink bins AND negative/singular-eigenvalue full-matrix pruning fallback
/// both match brute-force `robust_hesse_with_separate_pairs`.
#[test]
fn pinned_zero_bin_and_negative_eigenvalue_fallback_match_brute_force() {
    // 1. Pinned-zero kink bin (`n_obs = 0`, MC error > sqrt(yield))
    let m_pin = model(1.0, [40.0, 60.0, 80.0, 0.0], 0.85, 0.40);
    let fitted_pin = fit(&m_pin, &[("r".to_string(), 0.0)], None, &quiet).expect("fit pinned");
    let (counts, _) = m_pin.expected(&fitted_pin.point);
    assert!(
        counts[3] < 1e-9,
        "expected bin d pinned at mu=0, got {}",
        counts[3]
    );
    let mut res_pin = fitted_pin.clone();
    robust_hesse::apply(&m_pin, &mut res_pin, &quiet);
    let (cov_pin, err_pin, _) = brute_force_full_space(&m_pin, &fitted_pin);
    assert_cov_close("pinned-zero kink", &res_pin, &cov_pin, &err_pin, 1e-10);

    // 2. Exact linear collinearity (two identical unconstrained `lnU` nuisances on `fake`)
    //    forces a zero eigenvalue -> Schur fast path declines and full-matrix pruning drops one.
    let collin = "\
imax 2
jmax 1
kmax *
shapes * * hists.root $CHANNEL/$PROCESS
bin a b
observation 20 30
bin a a b b
process sig fake sig fake
process 0 1 0 1
rate 1 14 1 21
u1 lnU - 2.0 - 2.0
u2 lnU - 2.0 - 2.0
* autoMCStats 0 1 1
";
    let card = parse("collin_bb.txt", collin).expect("valid card");
    let mc = vec![(1.0, 0.1), (14.0, 8.4), (1.0, 0.1), (21.0, 12.6)];
    let m_col = Model::new(&card, Some(&mc)).expect("valid model");
    let fitted_col = fit(&m_col, &[("r".to_string(), 0.0)], None, &quiet).expect("fit collin");
    let mut res_col = fitted_col.clone();
    robust_hesse::apply(&m_col, &mut res_col, &quiet);
    let (cov_col, err_col, removed_col) = brute_force_full_space(&m_col, &fitted_col);
    assert!(
        !removed_col.is_empty(),
        "expected collinearity to drop a parameter"
    );
    assert_cov_close("collinear fallback", &res_col, &cov_col, &err_col, 1e-10);
}

/// Exact additive bin decomposition keeps full NLL evaluations O(n_fitted^2) even with dozens of BB-lite bins
/// and matches brute-force full-space RobustHesse to `< 1e-10`.
#[test]
fn exact_decomposition_scales_with_fitted_params_only() {
    let nb = 40usize;
    let bin_names: Vec<String> = (0..nb).map(|k| format!("b{k}")).collect();
    let obs: Vec<String> = (0..nb).map(|k| format!("{}", 25 + (k % 7) * 5)).collect();
    let mut b_row = Vec::new();
    let mut p_row = Vec::new();
    let mut id_row = Vec::new();
    let mut r_row = Vec::new();
    let mut lnn_id = Vec::new();
    let mut lnn_top = Vec::new();
    let mut mc = Vec::new();
    for (k, bin_name) in bin_names.iter().enumerate() {
        let f = 12.0 + (k % 5) as f64 * 3.0;
        let t = 6.0 + (k % 4) as f64 * 2.0;
        b_row.extend([bin_name.clone(), bin_name.clone(), bin_name.clone()]);
        p_row.extend(["sig", "fake", "top"]);
        id_row.extend(["0", "1", "2"]);
        r_row.extend(["1".to_string(), format!("{f}"), format!("{t}")]);
        lnn_id.extend(["-", "1.3", "-"]);
        lnn_top.extend(["-", "-", "1.1"]);
        mc.extend([(1.0, 0.1), (f, f * 0.55), (t, t * 0.30)]);
    }
    let card_str = format!(
        "imax {nb}\njmax 2\nkmax *\nshapes * * hists.root $CHANNEL/$PROCESS\nbin {}\nobservation {}\n\
         bin {}\nprocess {}\nprocess {}\nrate {}\n\
         id_eff lnN {}\nxs_top lnN {}\nsf_fake rateParam * fake 1 [0.01,10]\n* autoMCStats 0 1 1\n",
        bin_names.join(" "),
        obs.join(" "),
        b_row.join(" "),
        p_row.join(" "),
        id_row.join(" "),
        r_row.join(" "),
        lnn_id.join(" "),
        lnn_top.join(" "),
    );
    let card = parse("many_bins.txt", &card_str).expect("valid card");
    let m = Model::new(&card, Some(&mc)).expect("valid model");
    let fitted = fit(&m, &[("r".to_string(), 0.0)], None, &quiet).expect("fit 40 bins");
    let mut res = fitted.clone();
    let evals = robust_hesse::apply(&m, &mut res, &quiet);
    // 3 fitted params -> O(3^2) full NLL evals (~30-80), NOT 4 * 3 * 40 = 480+ extra full NLL evals!
    assert!(
        evals < 150,
        "expected O(n_fitted^2) full NLL evals (< 150), got {evals}"
    );
    let (cov, err, _) = brute_force_full_space(&m, &fitted);
    assert_cov_close("40-bin exact decomposition", &res, &cov, &err, 1e-10);
}

/// Regression against stored CMS HiggsCombine `v10.3.1` (`CMSSW_14_1_0_pre4`) `--robustHesse 1`
/// reference outputs on the 4-bin synthetic card:
/// 1. Background-only fit (`* autoMCStats 0 1 1`);
/// 2. S+B fit at the lower bound `r = 0`, where `r` is protected and Combine's negative-eigenvalue
///    pruning drops the BB-lite parameter `prop_bina_bin0`;
/// 3. Mixed threshold (`* autoMCStats 10 0 1`, per-process Poisson + Gaussian MC-stat parameters).
#[test]
fn stored_combine_v10_3_1_reference_regression() {
    // 1. Background-only fit of `syn4_orig`: Combine v10.3.1 errors (id_eff, xs_top, sf_fake)
    let c = compare(1.0, OBSERVED, REL_FAKE, REL_TOP);
    let cms_bonly = [1.006_115_475, 1.000_318_269, 1.081_125_328];
    for ((name, got), want) in FITTED.iter().zip(c.applied).zip(cms_bonly) {
        let rel = (got / want - 1.0).abs();
        assert!(
            rel < 0.01,
            "Combine v10.3.1 B-only {name}: got {got}, Combine {want} ({rel:.4})"
        );
    }

    // 2. S+B fit at r = 0 (`sig` rate 10 in bin a, 1 in b-d): Combine v10.3.1 drops `prop_bina_bin0`
    //    due to a negative eigenvalue (-9.75e-4) while keeping POI `r` protected.
    let sb_text = "\
imax 4
jmax 2
kmax *
shapes * * hists.root $CHANNEL/$PROCESS
bin a b c d
observation 40 60 80 25
bin a a a b b b c c c d d d
process sig fake top sig fake top sig fake top sig fake top
process 0 1 2 0 1 2 0 1 2 0 1 2
rate 10 14 8 1 21 10 1 30 12 1 6 5
id_eff lnN - 1.3 - - 1.3 - - 1.3 - - 1.3 -
xs_top lnN - - 1.1 - - 1.1 - - 1.1 - - 1.1
sf_fake rateParam * fake 1 [0.01,10]
* autoMCStats 0 1 1
";
    let sb_card = parse("syn4_sb.txt", sb_text).expect("valid card");
    let sb_mc: Vec<(f64, f64)> = sb_card
        .rates
        .iter()
        .enumerate()
        .map(|(i, &rate)| (rate, rate * [0.1, REL_FAKE, REL_TOP][i % 3]))
        .collect();
    let m_sb = Model::new(&sb_card, Some(&sb_mc)).expect("valid model");
    let mut res_sb = fit(&m_sb, &[], None, &quiet).expect("fit sb");
    let captured_sb =
        robust_hesse::apply_and_capture(&m_sb, &mut res_sb, &quiet).expect("capture sb");
    println!("syn4_sb removed: {:?}", captured_sb.removed);
    assert!(
        captured_sb.removed.iter().any(|n| n == "prop_bina_bin0"),
        "expected prop_bina_bin0 dropped by negative-eigenvalue pruning like Combine v10.3.1, got {:?}",
        captured_sb.removed
    );
    let cms_sb = [
        ("id_eff", 1.002_127_767),
        ("xs_top", 1.000_289_669),
        ("sf_fake", 1.389_095_380),
        ("r", 1.789_638_889),
    ];
    for (name, want) in cms_sb {
        let pos = res_sb.names.iter().position(|n| n == name).unwrap();
        let got = res_sb.errors[pos];
        let rel = (got / want - 1.0).abs();
        println!("syn4_sb {name}: got {got:.6}, Combine {want:.6} (rel {rel:+.4})");
        assert!(
            rel < 0.02,
            "Combine v10.3.1 S+B {name}: got {got}, Combine {want} ({rel:.4})"
        );
    }

    // 3. `autoMCStats 10 0 1` on `syn4_orig` (all 4 bins fall below threshold 10 -> per-process Poisson/Gaussian)
    let t10_text =
        card_text(1.0, OBSERVED).replace("* autoMCStats 0 1 1\n", "* autoMCStats 10 0 1\n");
    let t10_card = parse("syn4_t10.txt", &t10_text).expect("valid card");
    let t10_mc: Vec<(f64, f64)> = t10_card
        .rates
        .iter()
        .enumerate()
        .map(|(i, &rate)| (rate, rate * [0.1, REL_FAKE, REL_TOP][i % 3]))
        .collect();
    let m_t10 = Model::new(&t10_card, Some(&t10_mc)).expect("valid model");
    let mut res_t10 = fit(&m_t10, &[("r".to_string(), 0.0)], None, &quiet).expect("fit t10");
    robust_hesse::apply(&m_t10, &mut res_t10, &quiet);
    let cms_t10 = [
        ("id_eff", 1.002_376_855),
        ("xs_top", 1.000_271_523),
        ("sf_fake", 1.013_312_327),
    ];
    for (name, want) in cms_t10 {
        let pos = res_t10.names.iter().position(|n| n == name).unwrap();
        let got = res_t10.errors[pos];
        let rel = (got / want - 1.0).abs();
        println!("syn4_t10 {name}: got {got:.6}, Combine {want:.6} (rel {rel:+.4})");
        assert!(
            rel < 0.01,
            "Combine v10.3.1 thresh=10 {name}: got {got}, Combine {want} ({rel:.4})"
        );
    }
}
