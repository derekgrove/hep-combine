//! What Combine does with a card's lines and with a fit that ends on a bound, on small cards written here: which
//! lines it reads, which line makes a parameter, where that parameter starts and what range it has, how a flat
//! nuisance and the MC-statistics parameters are drawn for the uncertainties, and what the uncertainties are when the
//! signal strength ends at 0. The numbers called Combine's are those of Combine v10.3.1 on the same cards (with a
//! `shapes * * FAKE` line, which it needs to save shapes of a counting card).

use std::path::PathBuf;

use cardfit::diagnostics::fit_diagnostics_with;
use cardfit::{fit, load, quiet, Model};

/// Write `text` as `<tmp>/rules/<name>/card.txt`.
fn card(name: &str, text: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rules").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("card.txt");
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

/// Two channels A and B, each with sig and bkg, a 2% lumi on all four, and `lines` after it.
fn two_channels(observation: &str, rates: &str, lines: &str) -> String {
    format!("imax 2\njmax 1\nkmax *\n---\nbin A B\nobservation {observation}\n---\nbin A A B B\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate {rates}\n---\nlumi lnN 1.02 1.02 1.02 1.02\n{lines}")
}

fn model(name: &str, text: &str) -> Model {
    load(&card(name, text), "120", &quiet).unwrap().1
}

/// The yields of (A, bkg) and (B, bkg) at the background-only fit, and the fitted value of every parameter by name.
fn background_fit(m: &Model) -> ((f64, f64), impl Fn(&str) -> f64 + '_) {
    let fb = fit(m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let y = m.cell_yields(&fb.point);
    assert_eq!(m.cells[1], ("A".to_string(), "bkg".to_string()));
    assert_eq!(m.cells[3], ("B".to_string(), "bkg".to_string()));
    ((y[1], y[3]), move |name: &str| fb.point[m.index(name)])
}

fn near(got: f64, want: f64, tolerance: f64) -> bool {
    (got - want).abs() <= tolerance * want.abs().max(1.0)
}

/// Before the `rate` line Combine reads only the lines that start with one of the card's own keywords
/// (`DatacardParser.py`): `combineCards.py` writes `Combination of ...` first, and a card may carry a title. Both give
/// the model of the card without them, and so does `Observation` with a capital.
#[test]
fn lines_that_are_not_the_cards_are_skipped_before_the_rate_line() {
    let plain = two_channels("30 200", "5 25 0.5 190", "");
    let with_text = format!("Combination of card.txt\nTwo channels, written by hand\n{}", plain.replace("observation", "Observation"));
    let (a, b) = (model("header_plain", &plain), model("header_text", &with_text));
    assert_eq!(a.names, b.names);
    assert_eq!(a.n_obs, b.n_obs);
    assert_eq!(a.n_obs, [30.0, 200.0]);
    assert_eq!(a.nll_and_grad(&a.nominal(1.0)).0, b.nll_and_grad(&b.nominal(1.0)).0);
}

/// A systematic above the `rate` line is one of the lines Combine skips: the fit would run without it and say nothing.
/// Here it stops the card, naming the line.
#[test]
fn a_systematic_before_the_rate_line_is_an_error() {
    for (name, line) in [("lnn", "lumi lnN 1.02 1.02 1.02 1.02"), ("rateparam", "SF rateParam A bkg 1 [0,5]"), ("param", "tf param 1 0.1"), ("auto", "* autoMCStats 10")] {
        let text = two_channels("30 200", "5 25 0.5 190", "").replace("bin A A B B", &format!("{line}\nbin A A B B"));
        let e = cardfit::read(&card(&format!("early_{name}"), &text)).unwrap_err().to_string();
        assert!(e.contains("card.txt:8:") && e.contains("comes before the rate line"), "{line}: {e}");
    }
}

/// Combine keeps `rateParam` lines by (bin, process) in the order each pair is first named, and the first line of a
/// name it meets going through the pairs makes the parameter: value and range (`ModelTools.py`, `doRateParams`).
#[test]
fn the_first_rate_param_line_in_combines_order_makes_the_parameter() {
    // the first line has no range, so SF has none, whatever the second says: A needs 45 and B 150 from 25 SF and
    // 100 SF, which SF = 1.56 gives both. Combine: 38.9997 and 155.9989. With the second line's range SF stops at 1.1.
    let first = two_channels("45 150", "5 25 0.5 100", "SF rateParam A bkg 1\nSF rateParam B bkg 1 [0.9,1.1]\n");
    let (card_read, m) = load(&card("rp_first", &first), "120", &quiet).unwrap();
    assert_eq!(card_read.rate_params.iter().find(|p| p.name == "SF").unwrap().bounds, None);
    let ((a, b), _) = background_fit(&m);
    assert!(near(a, 39.0, 1e-4) && near(b, 156.0, 1e-4), "{a} {b}");

    // `norm` names (B, bkg) first, so that pair comes before (A, bkg) and SF's line on B, with its range, is the first
    // one met: SF in 0.9 to 1.1 although its line on A is earlier in the card. Combine: 27.6868 and 149.9999.
    let keys = two_channels("45 150", "5 25 0.5 100", "norm rateParam B bkg 1 [0,10]\nSF rateParam A bkg 1\nSF rateParam B bkg 1 [0.9,1.1]\n");
    let (card_read, m) = load(&card("rp_keys", &keys), "120", &quiet).unwrap();
    assert_eq!(card_read.rate_params.iter().find(|p| p.name == "SF").unwrap().bounds, Some((0.9, 1.1)));
    let ((a, b), value) = background_fit(&m);
    assert!(near(a, 27.687, 1e-4) && near(b, 150.0, 1e-4), "{a} {b}");
    assert!(near(value("SF"), 1.1, 1e-6), "{}", value("SF"));

    // a wildcard line names every process, and for each every bin, in the order of the card: `* bkg` reaches (A, bkg)
    // before the line on B alone
    let wild = two_channels("45 150", "5 25 0.5 100", "SF rateParam * bkg 1 [0.5,2]\nSF rateParam B bkg 3 [0.9,1.1]\n");
    let (card_read, _) = load(&card("rp_wild", &wild), "120", &quiet).unwrap();
    let sf = card_read.rate_params.iter().find(|p| p.name == "SF").unwrap();
    assert_eq!((sf.initial, sf.bounds), (1.0, Some((0.5, 2.0))));
}

/// A `param` line makes its parameter before any `rateParam` line is read (`ModelTools.py`: `doNuisances`, then
/// `doRateParams`, which leaves a variable that exists alone): the parameter starts at the line's mean and stays
/// within 4 sigma of it, or within the `[min,max]` the line gives.
#[test]
fn a_param_line_makes_its_parameter() {
    // the rateParam line says 1.2 in 0 to 5; the parameter is 1 in 0.6 to 1.4
    let start = two_channels("30 200", "5 25 0.5 190", "tf param 1 0.1\ntf rateParam A bkg 1.2 [0,5]\n");
    let m = model("param_start", &start);
    let k = m.index("tf");
    assert_eq!(m.initial[k], 1.0);
    assert!(near(m.bounds[k].0, 0.6, 1e-12) && near(m.bounds[k].1, 1.4, 1e-12), "{:?}", m.bounds[k]);
    assert!(near(m.cell_yields(&m.nominal(1.0))[1], 25.0, 1e-12)); // Combine's pre-fit A/bkg: 25, not 30
    let ((a, b), value) = background_fit(&m);
    // Combine: 26.0771, 190.9677, tf 1.0378
    assert!(near(a, 26.0771, 2e-5) && near(b, 190.9677, 2e-5) && near(value("tf"), 1.0378, 1e-4), "{a} {b} {}", value("tf"));

    // 400 observed where 100 are expected: the parameter stops at 4 sigma, 1.08. Combine: 27.9176, 120.6039, 1.08
    let clamp = two_channels("30 400", "5 25 0.01 100", "bscale param 1.0 0.02\nbscale rateParam B bkg 1 [0,5]\n");
    let m = model("param_clamp", &clamp);
    let ((a, b), value) = background_fit(&m);
    assert!(near(value("bscale"), 1.08, 1e-9), "{}", value("bscale"));
    assert!(near(a, 27.9176, 2e-5) && near(b, 120.6039, 2e-5), "{a} {b}");

    // the line's own range
    let ranged = two_channels("30 200", "5 25 0.5 190", "tf param 1 0.1 [0.9,1.3]\ntf rateParam A bkg 1.2 [0,5]\n");
    let m = model("param_range", &ranged);
    assert_eq!(m.bounds[m.index("tf")], (0.9, 1.3));
    let bad = two_channels("30 200", "5 25 0.5 190", "tf param 1 0.1 0.9,1.3\ntf rateParam A bkg 1.2 [0,5]\n");
    let e = cardfit::read(&card("param_bad_range", &bad)).unwrap_err().to_string();
    assert!(e.contains("param range should be [min,max]"), "{e}");
}

/// A parameter only a `param` line makes, used by a formula: it is a parameter of the model like any other (it was an
/// error, "no such parameter"). Combine on this card: significance 2.31591, A/bkg 8.7523 and B/bkg 97.2476 at the
/// background-only fit.
#[test]
fn a_formula_can_use_a_parameter_a_param_line_makes() {
    let text = two_channels("16 90", "4 9 1 100", "scale rateParam * bkg 1 [0.5,1.5]\neff param 1.0 0.1\neffscale rateParam A sig @0 eff\n");
    let m = model("param_formula", &text);
    let k = m.index("eff");
    assert_eq!(m.initial[k], 1.0);
    assert!(near(m.bounds[k].0, 0.6, 1e-12) && near(m.bounds[k].1, 1.4, 1e-12), "{:?}", m.bounds[k]);
    // the formula scales A's signal: 4 at eff = 1, 4.4 at 1.1
    let mut p = m.nominal(1.0);
    assert!(near(m.cell_yields(&p)[0], 4.0, 1e-12));
    p[k] = 1.1;
    assert!(near(m.cell_yields(&p)[0], 4.4, 1e-12));
    let ((a, b), _) = background_fit(&m);
    assert!(near(a, 8.7523, 2e-5) && near(b, 97.2476, 2e-5), "{a} {b}");
    let z = cardfit::stats::significance(&m, false, 1.0, &quiet).significance;
    assert!(near(z, 2.31591, 2e-5), "{z}");
}

/// Pre-fit, a flat nuisance (lnU) is uniform over its range, -1 to 1: Combine draws it so (its constraint is a
/// `Uniform` pdf), and the yield of bg2 in the counting card, 6 with an lnU of 1.5 and an asymmetric lnN, has an error
/// of 1.77 in Combine (5,000 toys). A normal draw of width 1 gives 2.6; no draw at all, 1.04.
#[test]
fn a_flat_nuisance_is_uniform_before_the_fit() {
    let path = format!("{}/tests/vectors/inputs/counting.txt", env!("CARGO_MANIFEST_DIR"));
    let (_, m) = load(&path, "120", &quiet).unwrap();
    let sc = m.index("sc");
    assert!(m.is_flat(sc) && !m.is_flat(m.index("lumi")) && !m.is_flat(m.index("r")));
    assert_eq!(m.bounds[sc], (-1.0, 1.0));
    let bg2 = m.cells.iter().position(|c| c == &("a".to_string(), "bg2".to_string())).unwrap();
    let toys = fit_diagnostics_with(&m, 20_000, 123456, true, false, &quiet).unwrap().prefit;
    assert!(near(toys.cells[bg2][1], 1.78, 0.03), "{:?}", toys.cells[bg2]);
    // without toys: a twelfth of the range squared as its variance, 1/3
    let linear = fit_diagnostics_with(&m, 0, 1, true, false, &quiet).unwrap().prefit;
    let slope = 6.0 * 1.5f64.ln();
    let asym = 6.0 * 0.5 * (1.15f64.ln() - 0.8f64.ln());
    assert!(near(linear.cells[bg2][1], (slope * slope / 3.0 + asym * asym).sqrt(), 1e-6), "{:?}", linear.cells[bg2]);
}

const DEFICIT: &str = "imax 2\njmax 1\nkmax *\n---\nbin a b\nobservation 14 40\n---\nbin a a b b\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 6 20 3 45\n---\nlumi lnN 1.02 1.02 1.02 1.02\nbnorm lnN - 1.15 - 1.10\neff lnN 1.08 - 1.08 -\n";

/// Fewer events than the background alone: the signal strength ends at 0, its lower bound. Minuit's covariance, from
/// which Combine draws, has no variance for a parameter at a limit and none of its correlations, so the signal is
/// 0 +- 0 and the backgrounds have the uncertainties of the background-only fit: 18.003 +- 1.943 and 41.854 +- 3.10
/// in Combine (40,000 toys), in both fits. The inverse of the whole Hessian gives the signal +- 3.8 and the totals
/// almost twice Combine's.
#[test]
fn a_signal_strength_at_zero_has_no_variance_in_the_yields() {
    let m = model("deficit", DEFICIT);
    for toys in [0usize, 20_000] {
        let d = fit_diagnostics_with(&m, toys, 123456, false, false, &quiet).unwrap();
        let fs = d.fit_s.as_ref().unwrap();
        assert_eq!(fs.result.at_bound, ["r"]);
        assert_eq!(fs.result.point[m.index("r")], 0.0);
        for (bin, (value, error)) in [(0usize, (18.003, 1.943)), (1, (41.854, 3.10))] {
            for (which, y) in [("fit_b", &d.fit_b.yields), ("fit_s", &fs.yields)] {
                let b = &y.bins[bin];
                assert_eq!(b.total_signal, [0.0, 0.0], "{which} {toys}");
                assert!(near(b.total_background[0], value, 1e-4), "{which} {toys}: {:?}", b.total_background);
                // the toys' errors to their precision; the linear ones are 1% to 2% above (the yields are not linear)
                assert!(near(b.total_background[1], error, 0.03), "{which} {toys}: {:?}", b.total_background);
                assert_eq!(b.total, b.total_background, "{which} {toys}");
            }
            let (s, b) = (fs.yields.bins[bin].total[1], d.fit_b.yields.bins[bin].total[1]);
            assert!(near(s, b, 1e-4), "{toys}: fit_s {s}, fit_b {b}");
        }
    }
    // the covariance the yields take: nothing for r, and the others as the background-only fit has them
    let fs = fit(&m, &[], None, &quiet).unwrap();
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let (cs, cb) = (cardfit::diagnostics::full_covariance(&m, &fs), cardfit::diagnostics::full_covariance(&m, &fb));
    let r = m.index("r");
    for i in 0..m.names.len() {
        assert_eq!(cs[(i, r)], 0.0);
        assert_eq!(cs[(r, i)], 0.0);
        for k in 0..m.names.len() {
            assert!((cs[(i, k)] - cb[(i, k)]).abs() < 1e-5, "{} {}: {} vs {}", m.names[i], m.names[k], cs[(i, k)], cb[(i, k)]);
        }
    }
    // the fit's own errors are still the whole Hessian's
    assert!(fs.covariance[(fs.names.len() - 1, fs.names.len() - 1)] > 0.01);
}

/// The MC-statistics parameter of a bin is, in Combine, a parameter of the fit, and the bin's error and each
/// process's share of the shift follow the processes' normalisations in every draw (`CMSHistErrorPropagator`). On the
/// card with a 4.0/0.5 lnN on B's background, its normalisation varies a lot and B's signal takes a fifth of the
/// shift only where the background is as in the card. Pre-fit, Combine's error on B/sig is 0.195 to 0.198 in four runs
/// of 20,000 toys, and 0.1951 with 8 million draws of the same rule; with the card's shares in every draw it is 0.8.
/// Post-fit, B's total is 0.12 +- 6.0 to 9.9 in eight Combine fits' toys (7.9 as their root mean square), from one normal
/// draw of all the parameters, the MC-statistics one with them; with that parameter at its best value for every draw
/// instead, the error is 4.6.
#[test]
fn mc_statistics_parameters_are_drawn_with_the_fit_and_shared_by_each_draw() {
    let path = format!("{}/tests/vectors/mcstats.txt", env!("CARGO_MANIFEST_DIR"));
    let (_, m) = load(&path, "120", &quiet).unwrap();
    let cell = |bin: &str, process: &str| m.cells.iter().position(|c| c.0 == bin && c.1 == process).unwrap();
    let d = fit_diagnostics_with(&m, 200_000, 123456, true, false, &quiet).unwrap();
    let sig = d.prefit.cells[cell("B", "sig")];
    assert!(near(sig[1], 0.1951, 0.02), "{sig:?}");
    let sig = d.prefit.cells[cell("A", "sig")];
    assert!(near(sig[1], 0.3798, 0.02), "{sig:?}");
    let b = m.bins.iter().position(|b| b == "B").unwrap();
    let total = d.fit_b.yields.bins[b].total;
    assert!(near(total[0], 0.12126, 1e-3), "{total:?}");
    // the square of this yield has a heavy tail (4 to the power of a normal deviate): 200,000 draws give its root mean
    // square to about a tenth
    assert!(total[1] > 6.5 && total[1] < 10.0, "{total:?}");
}

/// A signal only in a bin without events, with no systematic of its own: the NLL is linear in r, the fit ends at
/// r = 0 and the Hessian has a zero row there, so it has no inverse. The yields' uncertainties are those with r held
/// at 0 all the same, from the Hessian over the other parameters: Combine has 0.4474 +- 0.102 and 43.218 +- 3.46 in
/// its s+b fit (5,000 toys), as in its background-only fit (0.104 and 3.50); they were 0 here.
#[test]
fn a_hessian_without_an_inverse_still_gives_the_yields_their_errors() {
    let text = "imax 2\njmax 1\nkmax *\n---\nbin a b\nobservation 0 40\n---\nbin a a b b\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 3 0.5 0.0 45\n---\nbnorm lnN - 1.3 - 1.10\n";
    let m = model("zero_obs", text);
    let fs = fit(&m, &[], None, &quiet).unwrap();
    assert_eq!(fs.at_bound, ["r"]);
    assert!(fs.covariance.iter().any(|v| !v.is_finite()), "the whole Hessian has an inverse: {}", fs.covariance);
    let d = fit_diagnostics_with(&m, 20_000, 123456, false, false, &quiet).unwrap();
    let (s, b) = (&d.fit_s.as_ref().unwrap().yields, &d.fit_b.yields);
    for (bin, (value, error)) in [(0usize, (0.44736, 0.103)), (1, (43.218, 3.48))] {
        assert!(near(s.bins[bin].total[0], value, 1e-4) && near(s.bins[bin].total[1] / error, 1.0, 0.03), "{:?}", s.bins[bin].total);
        assert!(near(s.bins[bin].total[1], b.bins[bin].total[1], 1e-4), "{:?} {:?}", s.bins[bin].total, b.bins[bin].total);
        assert_eq!(s.bins[bin].total_signal, [0.0, 0.0]);
    }
}
