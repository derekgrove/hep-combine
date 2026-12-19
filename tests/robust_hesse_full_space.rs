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
use hep_combine::robust_hesse::{self, robust_hesse, robust_hesse_with_protected, robust_hesse_with_separate_pairs};

const BINS: usize = 4;
const FAKE: [f64; BINS] = [14.0, 21.0, 30.0, 6.0];
const TOP: [f64; BINS] = [8.0, 10.0, 12.0, 5.0];
/// MC error over content of the two backgrounds: templates of 3 and 11 MC events a bin.
const REL_FAKE: f64 = 0.60;
const REL_TOP: f64 = 0.30;
const OBSERVED: [f64; BINS] = [40.0, 60.0, 80.0, 25.0];
const FITTED: [&str; 3] = ["id_eff", "xs_top", "sf_fake"];

fn card_text(scale: f64, observed: [f64; BINS]) -> String {
    let rates: Vec<String> = (0..BINS).map(|b| format!("1 {} {}", FAKE[b] * scale, TOP[b] * scale)).collect();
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
    assert!(m.bb.iter().all(|&b| b), "every bin has its Barlow-Beeston-lite parameter: {:?}", m.bb);
    m
}

/// The background-only likelihood of the card written out, as a function of `[id_eff, xs_top, sf_fake, x_a .. x_d]`:
/// Combine's once its analytic Barlow-Beeston is off.
fn explicit_nll(scale: f64, observed: [f64; BINS], rel_fake: f64, rel_top: f64) -> impl Fn(&[f64]) -> f64 + Sync {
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
    let at = |name: &str| fitted.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("{name} is fitted"));
    let order: Vec<usize> = FITTED.iter().map(|n| at(n)).collect();

    let mut res = fitted.clone();
    let lines = std::sync::Mutex::new(Vec::new());
    robust_hesse::apply(&m, &mut res, &|s: &str| lines.lock().unwrap().push(s.to_string()));

    // the reference: every parameter, the bins' at their best values, first step 1 and range -7 to 7
    let x_best = m.expected(&fitted.point).1;
    let mut values: Vec<f64> = order.iter().map(|&k| fitted.values[k]).collect();
    let mut steps: Vec<f64> = order.iter().map(|&k| fitted.errors[k]).collect();
    let mut bounds: Vec<(f64, f64)> = FITTED.iter().map(|n| m.bounds[m.index(n).unwrap()]).collect();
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
    bounds.extend([(-7.0, 7.0); BINS]);
    let explicit = explicit_nll(scale, observed, rel_fake, rel_top);
    // (the two likelihoods are one function: the model's with its per-bin parameters held is the explicit one)
    let frozen = m.with_bb_frozen(x_best.iter().map(|&x| Some(x + 0.25)).collect());
    let mut shifted = values.clone();
    for v in &mut shifted[3..] {
        *v += 0.25;
    }
    let d_model = frozen.nll(&fitted.point) - m.nll(&fitted.point);
    let d_explicit = explicit(&shifted) - explicit(&values);
    assert!((d_model - d_explicit).abs() < 1e-9 * d_explicit.abs().max(1.0), "{d_model} against {d_explicit}");
    let full = robust_hesse(&explicit, &values, &steps, &bounds);
    assert!(full.removed.is_empty() && profiled.removed.is_empty());

    let mut covariance_diff = 0.0_f64;
    for (i, &a) in order.iter().enumerate() {
        for (j, &b) in order.iter().enumerate() {
            let d = (res.covariance[(a, b)] - full.covariance[(i, j)]).abs() / (full.errors[i] * full.errors[j]);
            covariance_diff = covariance_diff.max(d);
        }
    }
    Compared {
        applied: [res.errors[order[0]], res.errors[order[1]], res.errors[order[2]]],
        full: [full.errors[0], full.errors[1], full.errors[2]],
        profiled: [profiled.errors[0], profiled.errors[1], profiled.errors[2]],
        covariance_diff,
        log: lines.into_inner().unwrap(),
    }
}

fn assert_same(what: &str, got: [f64; 3], want: [f64; 3], tolerance: f64) {
    for ((name, g), w) in FITTED.iter().zip(got).zip(want) {
        assert!((g / w - 1.0).abs() < tolerance, "{what}, {name}: {g} against {w}");
    }
}

/// On bins of tens of events the two ways differ by percents in the scale factor and the nuisance it is degenerate
/// with (3.7% and 6.5% here; 4% on the 148-bin card that showed it against Combine), and `apply` gives Combine's.
#[test]
fn the_hessian_is_over_the_bins_parameters_too() {
    let c = compare(1.0, OBSERVED, REL_FAKE, REL_TOP);
    println!("applied {:?}\nfull    {:?}\nprofiled {:?}", c.applied, c.full, c.profiled);
    assert_same("apply", c.applied, c.full, 1e-6);
    assert!(c.covariance_diff < 1e-6, "covariance: {}", c.covariance_diff);
    // what stepping the fitted parameters alone gives: larger errors for the degenerate pair, none for the third
    for (k, low, high) in [(0, 0.02, 0.06), (1, -0.002, 0.002), (2, 0.04, 0.09)] {
        let off = c.profiled[k] / c.full[k] - 1.0;
        assert!(low < off && off < high, "{}: profiled {} against {} ({off:+.4})", FITTED[k], c.profiled[k], c.full[k]);
    }
    assert!(
        c.log.iter().any(|l| l.contains("over 3 fitted parameters and the 4 bins' MC-statistics parameters")),
        "{:?}",
        c.log
    );
}

/// Templates with MC errors of a part in ten thousand leave the bins' parameters nothing to do: both ways give one
/// answer, on a likelihood that is no more of a parabola than before.
#[test]
fn with_negligible_mc_errors_the_two_are_one() {
    let c = compare(1.0, OBSERVED, 1e-4, 1e-4);
    println!("applied {:?}\nfull    {:?}\nprofiled {:?}", c.applied, c.full, c.profiled);
    assert_same("apply", c.applied, c.full, 1e-6);
    assert_same("the fitted parameters alone", c.profiled, c.full, 1e-6);
}

/// A card without `autoMCStats` has no such parameter: the Hessian is the one over the fitted parameters, to the bit.
#[test]
fn a_card_without_mc_statistics_is_unchanged() {
    let text = card_text(1.0, OBSERVED).replace("* autoMCStats 0 1 1\n", "");
    let card = parse("plain.txt", &text.replace("shapes * * hists.root $CHANNEL/$PROCESS\n", "")).expect("valid card");
    let m = Model::new(&card, None).expect("valid model");
    assert!(m.bb.iter().all(|&b| !b));
    let fitted = fit(&m, &[("r".to_string(), 0.0)], None, &quiet).expect("fit");
    let mut res = fitted.clone();
    let lines = std::sync::Mutex::new(Vec::new());
    robust_hesse::apply(&m, &mut res, &|s: &str| lines.lock().unwrap().push(s.to_string()));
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
    assert!(!lines.into_inner().unwrap().iter().any(|l| l.contains("MC-statistics")));
}

/// Pairs that share no term are not evaluated, and nothing else changes.
#[test]
fn separate_pairs_cost_nothing_and_change_nothing() {
    // 0 is tied to 1 and to 2; 1 and 2 meet in no term
    let f = |x: &[f64]| {
        0.5 * (x[0] * x[0] + 2.0 * x[1] * x[1] + 3.0 * x[2] * x[2]) + 0.4 * x[0] * x[1] - 0.7 * x[0] * x[2]
            + 0.05 * x[1].powi(4)
            + 0.02 * x[0].powi(3)
    };
    let (x, start, bounds) = ([0.0; 3], [0.5; 3], [(-5.0, 5.0); 3]);
    let all = robust_hesse_with_protected(&f, &x, &start, &bounds, &[]);
    let sparse = robust_hesse_with_separate_pairs(&f, &x, &start, &bounds, &[], &|a, b| (a, b) == (1, 2));
    assert_eq!(all.evaluations - sparse.evaluations, 4);
    for i in 0..3 {
        for j in 0..3 {
            let d = (all.covariance[(i, j)] - sparse.covariance[(i, j)]).abs();
            assert!(d < 1e-12, "({i}, {j}): {} against {}", all.covariance[(i, j)], sparse.covariance[(i, j)]);
        }
    }
}
