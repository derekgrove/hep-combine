//! What Combine does with a card's lines and with a fit that ends on a bound, on small cards written here: which
//! lines it reads, which line makes a parameter, where that parameter starts and what range it has, how a flat
//! nuisance and the MC-statistics parameters are drawn for the uncertainties, and what the uncertainties are when the
//! signal strength ends at 0. The numbers called Combine's are those of Combine v10.3.1 on the same cards (with a
//! `shapes * * FAKE` line, which it needs to save shapes of a counting card).

use std::path::PathBuf;

use hep_combine::diagnostics::fit_diagnostics_with;
use hep_combine::{fit, load, quiet, Model};
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options};

/// Write `text` as `<tmp>/rules/<name>/card.txt`.
fn card(name: &str, text: &str) -> String {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("rules")
        .join(name);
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
    ((y[1], y[3]), move |name: &str| {
        fb.point[m.index(name).unwrap()]
    })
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
    let with_text = format!(
        "Combination of card.txt\nTwo channels, written by hand\n{}",
        plain.replace("observation", "Observation")
    );
    let (a, b) = (
        model("header_plain", &plain),
        model("header_text", &with_text),
    );
    assert_eq!(a.names, b.names);
    assert_eq!(a.n_obs, b.n_obs);
    assert_eq!(a.n_obs, [30.0, 200.0]);
    assert_eq!(
        a.nll_and_grad(&a.nominal(1.0)).0,
        b.nll_and_grad(&b.nominal(1.0)).0
    );
}

/// A systematic above the `rate` line is one of the lines Combine skips: the fit would run without it and say nothing.
/// Here it stops the card, naming the line.
#[test]
fn a_systematic_before_the_rate_line_is_an_error() {
    for (name, line) in [
        ("lnn", "lumi lnN 1.02 1.02 1.02 1.02"),
        ("rateparam", "SF rateParam A bkg 1 [0,5]"),
        ("param", "tf param 1 0.1"),
        ("auto", "* autoMCStats 10"),
    ] {
        let text = two_channels("30 200", "5 25 0.5 190", "")
            .replace("bin A A B B", &format!("{line}\nbin A A B B"));
        let e = hep_combine::read(&card(&format!("early_{name}"), &text))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("card.txt:8:") && e.contains("comes before the rate line"),
            "{line}: {e}"
        );
    }
}

/// Combine keeps `rateParam` lines by (bin, process) in the order each pair is first named, and the first line of a
/// name it meets going through the pairs makes the parameter: value and range (`ModelTools.py`, `doRateParams`).
#[test]
fn the_first_rate_param_line_in_combines_order_makes_the_parameter() {
    // the first line has no range, so SF has none, whatever the second says: A needs 45 and B 150 from 25 SF and
    // 100 SF, which SF = 1.56 gives both. Combine: 38.9997 and 155.9989. With the second line's range SF stops at 1.1.
    let first = two_channels(
        "45 150",
        "5 25 0.5 100",
        "SF rateParam A bkg 1\nSF rateParam B bkg 1 [0.9,1.1]\n",
    );
    let (card_read, m) = load(&card("rp_first", &first), "120", &quiet).unwrap();
    assert_eq!(
        card_read
            .rate_params
            .iter()
            .find(|p| p.name == "SF")
            .unwrap()
            .bounds,
        None
    );
    let ((a, b), _) = background_fit(&m);
    assert!(near(a, 39.0, 1e-4) && near(b, 156.0, 1e-4), "{a} {b}");

    // `norm` names (B, bkg) first, so that pair comes before (A, bkg) and SF's line on B, with its range, is the first
    // one met: SF in 0.9 to 1.1 although its line on A is earlier in the card. Combine: 27.6868 and 149.9999.
    let keys = two_channels(
        "45 150",
        "5 25 0.5 100",
        "norm rateParam B bkg 1 [0,10]\nSF rateParam A bkg 1\nSF rateParam B bkg 1 [0.9,1.1]\n",
    );
    let (card_read, m) = load(&card("rp_keys", &keys), "120", &quiet).unwrap();
    assert_eq!(
        card_read
            .rate_params
            .iter()
            .find(|p| p.name == "SF")
            .unwrap()
            .bounds,
        Some((0.9, 1.1))
    );
    let ((a, b), value) = background_fit(&m);
    assert!(near(a, 27.687, 1e-4) && near(b, 150.0, 1e-4), "{a} {b}");
    assert!(near(value("SF"), 1.1, 1e-6), "{}", value("SF"));

    // a wildcard line names every process, and for each every bin: `* *` puts (B, sig) before (A, bkg), so SF's line
    // on (B, sig) makes it although the one on (A, bkg) is earlier in the card. Combine: A/bkg 25 before the fit and
    // SF in 0.9 to 1.1 (37.5 if the pairs went bin by bin).
    let wild = two_channels("45 150", "5 25 0.5 100", "X rateParam * * 1 [0.5,2]\nSF rateParam A bkg 1.5 [0.5,2]\nSF rateParam B sig 1 [0.9,1.1]\n");
    let (card_read, m) = load(&card("rp_wild", &wild), "120", &quiet).unwrap();
    let sf = card_read
        .rate_params
        .iter()
        .find(|p| p.name == "SF")
        .unwrap();
    assert_eq!((sf.initial, sf.bounds), (1.0, Some((0.9, 1.1))));
    assert!(near(m.cell_yields(&m.nominal(1.0))[1], 25.0, 1e-12));
}

/// A `param` line makes its parameter before any `rateParam` line is read (`ModelTools.py`: `doNuisances`, then
/// `doRateParams`, which leaves a variable that exists alone): the parameter starts at the line's mean and stays
/// within 4 sigma of it, or within the `[min,max]` the line gives.
#[test]
fn a_param_line_makes_its_parameter() {
    // the rateParam line says 1.2 in 0 to 5; the parameter is 1 in 0.6 to 1.4
    let start = two_channels(
        "30 200",
        "5 25 0.5 190",
        "tf param 1 0.1\ntf rateParam A bkg 1.2 [0,5]\n",
    );
    let m = model("param_start", &start);
    let k = m.index("tf").unwrap();
    assert_eq!(m.initial[k], 1.0);
    assert!(
        near(m.bounds[k].0, 0.6, 1e-12) && near(m.bounds[k].1, 1.4, 1e-12),
        "{:?}",
        m.bounds[k]
    );
    assert!(near(m.cell_yields(&m.nominal(1.0))[1], 25.0, 1e-12)); // Combine's pre-fit A/bkg: 25, not 30
    let ((a, b), value) = background_fit(&m);
    // Combine: 26.0771, 190.9677, tf 1.0378
    assert!(
        near(a, 26.0771, 2e-5) && near(b, 190.9677, 2e-5) && near(value("tf"), 1.0378, 1e-4),
        "{a} {b} {}",
        value("tf")
    );

    // 400 observed where 100 are expected: the parameter stops at 4 sigma, 1.08. Combine: 27.9176, 120.6039, 1.08
    let clamp = two_channels(
        "30 400",
        "5 25 0.01 100",
        "bscale param 1.0 0.02\nbscale rateParam B bkg 1 [0,5]\n",
    );
    let m = model("param_clamp", &clamp);
    let ((a, b), value) = background_fit(&m);
    assert!(near(value("bscale"), 1.08, 1e-9), "{}", value("bscale"));
    assert!(near(a, 27.9176, 2e-5) && near(b, 120.6039, 2e-5), "{a} {b}");

    // the line's own range
    let ranged = two_channels(
        "30 200",
        "5 25 0.5 190",
        "tf param 1 0.1 [0.9,1.3]\ntf rateParam A bkg 1.2 [0,5]\n",
    );
    let m = model("param_range", &ranged);
    assert_eq!(m.bounds[m.index("tf").unwrap()], (0.9, 1.3));
    let bad = two_channels(
        "30 200",
        "5 25 0.5 190",
        "tf param 1 0.1 0.9,1.3\ntf rateParam A bkg 1.2 [0,5]\n",
    );
    let e = hep_combine::read(&card("param_bad_range", &bad))
        .unwrap_err()
        .to_string();
    assert!(e.contains("param range should be [min,max]"), "{e}");
}

/// A parameter only a `param` line makes, used by a formula: it is a parameter of the model like any other (it was an
/// error, "no such parameter"). Combine on this card: significance 2.31591, A/bkg 8.7523 and B/bkg 97.2476 at the
/// background-only fit.
#[test]
fn a_formula_can_use_a_parameter_a_param_line_makes() {
    let text = two_channels(
        "16 90",
        "4 9 1 100",
        "scale rateParam * bkg 1 [0.5,1.5]\neff param 1.0 0.1\neffscale rateParam A sig @0 eff\n",
    );
    let m = model("param_formula", &text);
    let k = m.index("eff").unwrap();
    assert_eq!(m.initial[k], 1.0);
    assert!(
        near(m.bounds[k].0, 0.6, 1e-12) && near(m.bounds[k].1, 1.4, 1e-12),
        "{:?}",
        m.bounds[k]
    );
    // the formula scales A's signal: 4 at eff = 1, 4.4 at 1.1
    let mut p = m.nominal(1.0);
    assert!(near(m.cell_yields(&p)[0], 4.0, 1e-12));
    p[k] = 1.1;
    assert!(near(m.cell_yields(&p)[0], 4.4, 1e-12));
    let ((a, b), _) = background_fit(&m);
    assert!(near(a, 8.7523, 2e-5) && near(b, 97.2476, 2e-5), "{a} {b}");
    let z = hep_combine::stats::significance(&m, false, 1.0, &quiet).significance;
    assert!(near(z, 2.31591, 2e-5), "{z}");
}

/// Pre-fit, a flat nuisance (lnU) is uniform over its range, -1 to 1: Combine draws it so (its constraint is a
/// `Uniform` pdf), and the yield of bg2 in the counting card, 6 with an lnU of 1.5 and an asymmetric lnN, has an error
/// of 1.77 in Combine (5,000 toys). A normal draw of width 1 gives 2.6; no draw at all, 1.04.
#[test]
fn a_flat_nuisance_is_uniform_before_the_fit() {
    let path = format!(
        "{}/tests/vectors/inputs/counting.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let (_, m) = load(&path, "120", &quiet).unwrap();
    let sc = m.index("sc").unwrap();
    assert!(
        m.is_flat(sc) && !m.is_flat(m.index("lumi").unwrap()) && !m.is_flat(m.index("r").unwrap())
    );
    assert_eq!(m.bounds[sc], (-1.0, 1.0));
    let bg2 = m
        .cells
        .iter()
        .position(|c| c == &("a".to_string(), "bg2".to_string()))
        .unwrap();
    let toys = fit_diagnostics_with(&m, 20_000, 123456, true, false, &quiet)
        .unwrap()
        .prefit;
    assert!(
        near(toys.cells[bg2][1], 1.78, 0.03),
        "{:?}",
        toys.cells[bg2]
    );
    // without toys: a twelfth of the range squared as its variance, 1/3
    let linear = fit_diagnostics_with(&m, 0, 1, true, false, &quiet)
        .unwrap()
        .prefit;
    let slope = 6.0 * 1.5f64.ln();
    let asym = 6.0 * 0.5 * (1.15f64.ln() - 0.8f64.ln());
    assert!(
        near(
            linear.cells[bg2][1],
            (slope * slope / 3.0 + asym * asym).sqrt(),
            1e-6
        ),
        "{:?}",
        linear.cells[bg2]
    );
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
        assert_eq!(fs.result.point[m.index("r").unwrap()], 0.0);
        for (bin, (value, error)) in [(0usize, (18.003, 1.943)), (1, (41.854, 3.10))] {
            for (which, y) in [("fit_b", &d.fit_b.yields), ("fit_s", &fs.yields)] {
                let b = &y.bins[bin];
                assert_eq!(b.total_signal, [0.0, 0.0], "{which} {toys}");
                assert!(
                    near(b.total_background[0], value, 1e-4),
                    "{which} {toys}: {:?}",
                    b.total_background
                );
                // the toys' errors to their precision; the linear ones are 1% to 2% above (the yields are not linear)
                assert!(
                    near(b.total_background[1], error, 0.03),
                    "{which} {toys}: {:?}",
                    b.total_background
                );
                assert_eq!(b.total, b.total_background, "{which} {toys}");
            }
            let (s, b) = (
                fs.yields.bins[bin].total[1],
                d.fit_b.yields.bins[bin].total[1],
            );
            assert!(near(s, b, 1e-4), "{toys}: fit_s {s}, fit_b {b}");
        }
    }
    // the covariance the yields take: nothing for r, and the others as the background-only fit has them
    let fs = fit(&m, &[], None, &quiet).unwrap();
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    let (cs, cb) = (
        hep_combine::diagnostics::full_covariance(&m, &fs),
        hep_combine::diagnostics::full_covariance(&m, &fb),
    );
    let r = m.index("r").unwrap();
    for i in 0..m.names.len() {
        assert_eq!(cs[(i, r)], 0.0);
        assert_eq!(cs[(r, i)], 0.0);
        for k in 0..m.names.len() {
            assert!(
                (cs[(i, k)] - cb[(i, k)]).abs() < 1e-5,
                "{} {}: {} vs {}",
                m.names[i],
                m.names[k],
                cs[(i, k)],
                cb[(i, k)]
            );
        }
    }
    // EXT-26: fit() consistently inverts only the free (!held) Hessian block whenever any
    // parameter is held at an active bound, zeroing held rows/cols to match Combine Hesse
    // and krylov-fit regardless of whether unrelated bound-held parameters have curvature.
    let r_i = fs.names.iter().position(|n| n == "r").unwrap();
    assert_eq!(fs.covariance[(r_i, r_i)], 0.0);
    assert_eq!(fs.errors[r_i], 0.0);
    for (a, name) in fs.names.iter().enumerate() {
        if a != r_i {
            assert!(
                fs.covariance[(a, a)] > 0.0,
                "free nuisance {name} must retain positive variance"
            );
        }
    }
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
    let cell = |bin: &str, process: &str| {
        m.cells
            .iter()
            .position(|c| c.0 == bin && c.1 == process)
            .unwrap()
    };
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
    // EXT-16: full Hessian is singular (zero curvature along bound-held r), so fit() inverts only the free block
    // and zeroes held rows/cols instead of returning NaN covariance for free parameters like bnorm.
    assert!(
        fs.covariance.iter().all(|v| v.is_finite()),
        "free-block inverse must stay finite: {}",
        fs.covariance
    );
    let r_i = fs.names.iter().position(|n| n == "r").unwrap();
    let b_i = fs.names.iter().position(|n| n == "bnorm").unwrap();
    assert_eq!(fs.covariance[(r_i, r_i)], 0.0);
    assert!(fs.covariance[(b_i, b_i)] > 0.0);
    let d = fit_diagnostics_with(&m, 20_000, 123456, false, false, &quiet).unwrap();
    let (s, b) = (&d.fit_s.as_ref().unwrap().yields, &d.fit_b.yields);
    for (bin, (value, error)) in [(0usize, (0.44736, 0.103)), (1, (43.218, 3.48))] {
        assert!(
            near(s.bins[bin].total[0], value, 1e-4)
                && near(s.bins[bin].total[1] / error, 1.0, 0.03),
            "{:?}",
            s.bins[bin].total
        );
        assert!(
            near(s.bins[bin].total[1], b.bins[bin].total[1], 1e-4),
            "{:?} {:?}",
            s.bins[bin].total,
            b.bins[bin].total
        );
        assert_eq!(s.bins[bin].total_signal, [0.0, 0.0]);
    }
}

/// One channel `a` with sig 5 and bkg 10, a lumi lnN on both, and `lines` after it.
fn one_channel(observation: &str, lumi: &str, lines: &str) -> String {
    format!("imax 1\njmax 1\nkmax *\n---\nbin a\nobservation {observation}\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 10\n---\nlumi lnN {lumi} {lumi}\n{lines}")
}

/// Combine makes a bin's MC-statistics parameter in -7 to 7 and takes the range away for the fit and its draws, as
/// for every Gaussian-constrained nuisance (`FitterAlgoBase::optimizeBounds`). With 400 events on 105 +- 20 its
/// background-only fit ends at 8.562 and the total is 283.88 +- 12.04 (20,000 toys; 12.03 to 12.15 here over four
/// seeds). Held to 7 in the draws and not in the fit, the error was 33.
#[test]
fn an_mc_statistics_parameter_has_no_range() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("rules")
        .join("beyond7");
    std::fs::create_dir_all(&dir).unwrap();
    let mut top = Directory::new();
    let a = top.add_directory("A", Directory::new()).unwrap();
    for (name, value, error) in [
        ("bkg", 100.0, 20.0),
        ("sig", 5.0, 0.5),
        ("data_obs", 400.0, 20.0),
    ] {
        let axis = Axis::Fixed {
            bins: 1,
            min: 0.0,
            max: 1.0,
        };
        a.add_histogram(
            Histogram::new(HistogramClass::TH1F, name, name, axis)
                .with_values(&[value])
                .with_variances(&[error * error]),
        )
        .unwrap();
    }
    top.write_file(dir.join("s.root"), &Options::default())
        .unwrap();
    let text = "imax 1\njmax 1\nkmax *\n---\nshapes * * s.root $CHANNEL/$PROCESS\n---\nbin A\nobservation 400\n---\nbin A A\nprocess sig bkg\nprocess 0 1\nrate 5 100\n---\nlumi lnN 1.02 1.02\n* autoMCStats 0\n";
    let m = model("beyond7", text);
    let d = fit_diagnostics_with(&m, 20_000, 123456, true, false, &quiet).unwrap();
    let (_, x) = m.expected(&d.fit_b.result.point);
    assert!(near(x[0], 8.5621, 1e-4), "{x:?}");
    let total = d.fit_b.yields.bins[0].total;
    assert!(
        near(total[0], 283.879, 1e-5) && near(total[1] / 12.09, 1.0, 0.02),
        "{total:?}"
    );
}

/// A `param` line on the signal strength is its constraint, and gives r the line's range in Combine: 0.819898 with
/// `r param 1 0.5 [0,3]`, there and here. (A second parameter named r was made for it, which scaled nothing, and r was
/// left free: 0.4.) With a range that does not start at 0 Combine fits r below 0, or the background-only fit above
/// it: refused, with the line that gives the range.
#[test]
fn a_param_line_on_the_signal_strength_constrains_it() {
    let m = model(
        "param_r",
        &one_channel("12", "1.05", "r param 1 0.5 [0,3]\n"),
    );
    assert_eq!(m.names.iter().filter(|name| *name == "r").count(), 1);
    assert_eq!(m.r_max, Some(3.0));
    let f = fit(&m, &[], None, &quiet).unwrap();
    assert!(
        near(f.point[m.index("r").unwrap()], 0.819898, 2e-5),
        "{}",
        f.point[m.index("r").unwrap()]
    );
    // 4 sigma below the mean is 0 here, and the line needs no range of its own: Combine's 0.944191 in 0 to 2
    let m = model(
        "param_r_4sigma",
        &one_channel("12", "1.05", "r param 1 0.25\n"),
    );
    assert_eq!(m.r_max, Some(2.0));
    let f = fit(&m, &[], None, &quiet).unwrap();
    assert!(
        near(f.point[m.index("r").unwrap()], 0.944191, 2e-5),
        "{}",
        f.point[m.index("r").unwrap()]
    );
    assert_eq!(
        model("param_r_none", &one_channel("12", "1.05", "")).r_max,
        None
    );
    // `REV-PHYS-07.7c`: `r param` with negative or non-zero lower bounds is accepted cleanly.
    for (line, expected_bounds) in [
        ("r param 1 0.5", (-1.0, 3.0)),
        ("r param 0 0.5", (-2.0, 2.0)),
        ("r param 2 0.25", (1.0, 3.0)),
        ("r param 1 0.5 [0.5,3]", (0.5, 3.0)),
    ] {
        let parsed = hep_combine::read(&card(
            "param_r_range",
            &one_channel("12", "1.05", &format!("{line}\n")),
        ))
        .unwrap_or_else(|e| panic!("{line} should parse: {e}"));
        let rp = parsed.params.iter().find(|p| p.name == "r").unwrap();
        assert_eq!(rp.bounds(), expected_bounds, "{line}");
    }
}

/// Combine makes one variable of a name, by the first of its lines it comes to: param lines, then extArgs, then the
/// rateParams with a number, then the formulas (`ModelTools.py`). The lines it leaves alone still say which rates the
/// variable scales.
#[test]
fn one_name_is_one_parameter_made_by_the_first_of_its_lines() {
    // a param line and a formula: the formula is not made, and x (2 +- 0.1) scales a/bkg. Combine: 20 before the fit,
    // 20.893 with x 2.04454 in the background-only fit. (The formula of lumi gave 0.)
    let m = model(
        "name_param_formula",
        &one_channel(
            "30",
            "1.05",
            "x rateParam a bkg (@0*3) lumi\nx param 2 0.1\n",
        ),
    );
    assert!(m.formulas.is_empty());
    assert!(near(m.cell_yields(&m.nominal(1.0))[1], 20.0, 1e-12));
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        near(m.cell_yields(&fb.point)[1], 20.893, 1e-4)
            && near(fb.point[m.index("x").unwrap()], 2.04454, 2e-5),
        "{:?}",
        fb.point
    );

    // a number and a formula: k, made by the number, scales b/bkg too. Combine: 20 and 20 before the fit (30 from the
    // formula), 25 and 25 after.
    let lines = "k rateParam A bkg 2 [0,5]\nk rateParam B bkg (@0+3) lumi\n";
    let m = model(
        "name_number_formula",
        &two_channels("30 20", "5 10 5 10", lines).replace("1.02", "1.05"),
    );
    assert!(m.formulas.is_empty());
    let y = m.cell_yields(&m.nominal(1.0));
    assert!(near(y[1], 20.0, 1e-12) && near(y[3], 20.0, 1e-12), "{y:?}");
    let ((a, b), _) = background_fit(&m);
    assert!(near(a, 25.0, 1e-5) && near(b, 25.0, 1e-5), "{a} {b}");

    // an extArg and a rateParam: the extArg's 3 in 0 to 10, not the rateParam's 1 in 0 to 2. Combine: 30 before the
    // fit, 60 after (20.3 with the rateParam's range).
    let m = model(
        "name_extarg",
        &one_channel(
            "60",
            "1.02",
            "k extArg 3 [0,10]\nk rateParam a bkg 1 [0,2]\n",
        ),
    );
    let k = m.index("k").unwrap();
    assert_eq!((m.initial[k], m.bounds[k]), (3.0, (0.0, 10.0)));
    assert!(near(m.cell_yields(&m.nominal(1.0))[1], 30.0, 1e-12));
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        near(m.cell_yields(&fb.point)[1], 60.0, 1e-4),
        "{:?}",
        fb.point
    );
}

/// What Combine reads without a word and no card means is refused: a rate scaled by the square of a parameter, a
/// constraint that depends on the order of two lines, a parameter made outside its range (there Combine stops too).
#[test]
fn names_that_no_card_means_are_refused() {
    let refused = |name: &str, text: &str| {
        load(&card(name, text), "120", &quiet)
            .map(|_| ())
            .unwrap_err()
    };
    // a/bkg named by two lines of k: Combine multiplies it by k twice (40 before the fit for 10 times 2)
    let twice = "imax 2\njmax 1\nkmax *\n---\nbin a b\nobservation 30 20\n---\nbin a a b b\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 5 10 5 10\n---\nk rateParam a bkg 2 [0,10]\nk rateParam * bkg 2 [0,10]\n";
    let e = refused("twice", twice);
    assert!(
        e.to_string()
            .contains("rateParam k: two of its lines name a/bkg"),
        "{e}"
    );
    let e = refused("twice_formula", &twice.replace("2 [0,10]", "(@0*2) r"));
    assert!(
        e.to_string()
            .contains("rateParam k: two of its lines name a/bkg"),
        "{e}"
    );
    // a systematic that is also a param line: Combine keeps the lnN's unit constraint and starts lumi at 0.5, or the
    // reverse with the lines the other way round
    let e = refused("lnn_param", &one_channel("12", "1.1", "lumi param 0.5 1\n"));
    assert!(
        e.to_string()
            .contains("lumi is a systematic of the rate table and a param line"),
        "{e}"
    );
    // a rateParam, an extArg or a formula of the name of a systematic or of r: Combine scales the rate by that variable
    for (name, line) in [
        ("lumi", "lumi rateParam a bkg 1"),
        ("lumi", "lumi extArg 1"),
        ("lumi", "lumi rateParam a bkg (@0*2) r"),
        ("r", "r rateParam a bkg 1"),
    ] {
        let e = refused(
            "named_twice",
            &one_channel("12", "1.1", &format!("{line}\n")),
        );
        assert!(
            e.to_string().starts_with(&format!("{name} is "))
                && e.to_string().contains("one name is one variable"),
            "{line}: {e}"
        );
    }
    // two formulas of one name: Combine makes the first and takes the other for it
    let e = refused(
        "two_formulas",
        &two_channels(
            "30 20",
            "5 10 5 10",
            "f rateParam A bkg (@0*2) r\nf rateParam B bkg (@0*3) r\n",
        ),
    );
    assert!(
        e.to_string().contains("card.txt:15:")
            && e.to_string()
                .contains("rateParam f is the formula (@0*2) of r on another line"),
        "{e}"
    );
    // a rateParam made outside its range; not one a param line makes first, whose rateParam lines are not looked at
    let e = refused(
        "out_of_range",
        &one_channel("12", "1.1", "k rateParam a bkg 7 [0,5]\n"),
    );
    assert!(
        e.to_string().contains("card.txt:14:")
            && e.to_string()
                .contains("rateParam k starts at 7, outside its range [0,5]"),
        "{e}"
    );
    let m = model(
        "out_of_range_param",
        &one_channel("12", "1.1", "k param 1 0.1\nk rateParam a bkg 7 [0,5]\n"),
    );
    assert_eq!(m.initial[m.index("k").unwrap()], 1.0);
}

/// After the `rate` line Combine reads every line as a systematic: one of the card's keywords there stops it
/// ("Unsupported pdf"). A second `rate` line replaced the rates here.
#[test]
fn the_cards_keywords_are_read_before_the_rate_line_only() {
    let plain = two_channels("30 200", "5 25 0.5 190", "");
    for line in [
        "rate 50 100 50 100",
        "bin A A B B",
        "process sig bkg sig bkg",
        "observation 1 2",
        "shapes * * FAKE",
        "kmax 3",
    ] {
        let e = hep_combine::read(&card("keyword_after", &format!("{plain}{line}\n")))
            .unwrap_err()
            .to_string();
        let key = line.split(' ').next().unwrap();
        assert!(
            e.contains("card.txt:14:") && e.contains(&format!("a {key} line after the rate line")),
            "{line}: {e}"
        );
    }
    // a title whose second word is a type of systematic is still a title: Combine skips it, as any text there
    for title in [
        "Signal shape study",
        "A lnN example",
        "The rateParam lines are further down",
        "Two-channel param card v2",
    ] {
        let m = model("title", &format!("{title}\n{plain}"));
        assert_eq!(m.names, model("title_plain", &plain).names, "{title}");
    }
    // a card without a rate line is told that, not that its systematics come before one
    let e = hep_combine::read(&card("no_rate", &plain.replace("rate 5 25 0.5 190\n", "")))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("incomplete bin/process/process/rate block")
            && !e.contains("before the rate line"),
        "{e}"
    );
}

/// A rateParam's bin and process are patterns when one of them has a `*`, and names as they stand otherwise
/// (`DatacardParser.py`: Combine stops at `?` alone, "No such channel/process").
#[test]
fn rate_param_patterns_need_a_star() {
    let e = hep_combine::read(&card(
        "pattern_name",
        &two_channels("30 200", "5 25 0.5 190", "SF rateParam ? bkg 1\n"),
    ))
    .unwrap_err()
    .to_string();
    assert!(
        e.contains("card.txt:14: rateParam SF: no such channel/process '?/bkg'"),
        "{e}"
    );
    let m = model(
        "pattern_star",
        &two_channels("30 200", "5 25 0.5 190", "SF rateParam ? bk* 2\n"),
    );
    let y = m.cell_yields(&m.nominal(1.0));
    assert_eq!((y[0], y[1], y[2], y[3]), (5.0, 50.0, 0.5, 380.0));
}

/// `=` names a group of nuisances and `+=` adds to it; Combine stops at anything else, and at a group named twice.
#[test]
fn a_group_is_named_once_and_added_to() {
    let lines = "jes lnN 1.01 1.01 1.01 1.01\nexp group = lumi\nexp group += jes lumi\n";
    let (card_read, _) = load(
        &card("groups", &two_channels("30 200", "5 25 0.5 190", lines)),
        "120",
        &quiet,
    )
    .unwrap();
    assert_eq!(
        card_read.groups,
        [(
            "exp".to_string(),
            vec!["lumi".to_string(), "jes".to_string()]
        )]
    );
    for (bad, message) in [
        ("exp group lumi", "needs = or +="),
        ("exp group = lumi\nexp group = lumi", "defined twice"),
        ("exp group += lumi", "before it is defined"),
    ] {
        let e = hep_combine::read(&card(
            "groups_bad",
            &two_channels("30 200", "5 25 0.5 190", &format!("{bad}\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(e.contains(message), "{bad}: {e}");
    }
}

/// An extArg with `[const]` where its range goes is constant (it floated here). With k = 2 held, Combine's
/// background-only fit moves lumi alone (a/bkg 20.314, lumi 0.785893) and r is 8; with k free a/bkg is 60. A param
/// line of the name makes the parameter first, and Combine does not look at the extArg line: 22.07 with k 2.17444.
#[test]
fn an_ext_arg_can_be_constant() {
    let formula = "f rateParam a bkg (@0) k\n";
    let m = model(
        "extarg_const",
        &one_channel("60", "1.02", &format!("k extArg 2 [const]\n{formula}")),
    );
    assert_eq!(m.constant, [m.index("k").unwrap()]);
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(!fb.names.iter().any(|name| name == "k"));
    assert!(
        near(m.cell_yields(&fb.point)[1], 20.314, 1e-4)
            && near(fb.point[m.index("lumi").unwrap()], 0.785893, 2e-5),
        "{:?}",
        fb.point
    );
    let fs = fit(&m, &[], None, &quiet).unwrap();
    assert!(
        near(fs.point[m.index("r").unwrap()], 8.0, 1e-5) && fs.point[m.index("k").unwrap()] == 2.0,
        "{:?}",
        fs.point
    );

    let m = model(
        "extarg_floating",
        &one_channel("60", "1.02", &format!("k extArg 2\n{formula}")),
    );
    assert!(m.constant.is_empty());
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        near(m.cell_yields(&fb.point)[1], 60.0, 1e-4),
        "{:?}",
        fb.point
    );

    let m = model(
        "extarg_const_param",
        &one_channel(
            "60",
            "1.02",
            &format!("k param 2 0.1\nk extArg 2 [const]\n{formula}"),
        ),
    );
    assert!(m.constant.is_empty());
    let fb = fit(&m, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        near(m.cell_yields(&fb.point)[1], 22.07, 1e-4)
            && near(fb.point[m.index("k").unwrap()], 2.17444, 2e-5),
        "{:?}",
        fb.point
    );

    // Combine keeps one line for each name, the last: 3 in 0 to 10 and floating here (30 before the fit, 60 after)
    let m = model(
        "extarg_twice",
        &one_channel(
            "60",
            "1.02",
            &format!("k extArg 2 [const]\nk extArg 3 [0,10]\n{formula}"),
        ),
    );
    assert!(m.constant.is_empty());
    assert_eq!(
        (
            m.initial[m.index("k").unwrap()],
            m.bounds[m.index("k").unwrap()]
        ),
        (3.0, (0.0, 10.0))
    );
    let m = model(
        "extarg_twice_const",
        &one_channel(
            "60",
            "1.02",
            &format!("k extArg 3 [0,10]\nk extArg 2 [const]\n{formula}"),
        ),
    );
    assert_eq!(
        (m.constant.len(), m.initial[m.index("k").unwrap()]),
        (1, 2.0)
    );

    // a value outside the range starts at its nearer end: Combine's 100 before the fit, for 20 in 0 to 10
    let m = model(
        "extarg_clip",
        &one_channel("60", "1.02", &format!("k extArg 20 [0,10]\n{formula}")),
    );
    assert!(near(m.cell_yields(&m.nominal(1.0))[1], 100.0, 1e-12));

    // anything else where the range goes is refused. Combine stops at a word without a bracket and at a word after
    // the range; `[5]` it reads as the range from the value to 5, and after `[10,0]` it goes on with a variable in an
    // empty range, which no card means.
    for bad in [
        "k extArg 2 const",
        "k extArg 2 [0,10] x",
        "k extArg 2 [5]",
        "k extArg 2 [10,0]",
    ] {
        let e = hep_combine::read(&card(
            "extarg_bad",
            &one_channel("60", "1.02", &format!("{bad}\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("extArg range should be [min,max] or [const], got"),
            "{bad}: {e}"
        );
    }
}

/// `nan` and `inf` parse as numbers, in Rust as in Python, and no card means either: the results were NaN, or a panic
/// where a range is applied. An infinite end of a range is an open end.
#[test]
fn nan_and_inf_are_no_numbers_of_a_card() {
    let lines = [
        "k extArg 1 [nan,nan]",
        "k extArg nan",
        "k extArg inf",
        "k rateParam a bkg nan",
        "k rateParam a bkg inf",
        "k rateParam a bkg 1 [nan,2]",
        "k rateParam a bkg 1 [0,NaN]",
        "k rateParam a bkg 1 [inf,inf]",
        "k param nan 1",
        "k param 1 nan",
        "k param inf 1",
        "jes lnN nan 1.1",
        "jes lnN 1.1/nan 1.1",
        "jes lnN inf 1.1",
        "g gmN 4 nan -",
    ];
    for line in lines {
        let e = hep_combine::read(&card(
            "nan",
            &one_channel("60", "1.02", &format!("{line}\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("card.txt:14")
                && (e.contains("expected a number, got")
                    || e.contains("range should be [min,max]")),
            "{line}: {e}"
        );
    }
    for (old, new) in [
        ("observation 60", "observation nan"),
        ("rate 5 10", "rate 5 nan"),
        ("rate 5 10", "rate inf 10"),
    ] {
        let e = hep_combine::read(&card(
            "nan",
            &one_channel("60", "1.02", "").replace(old, new),
        ))
        .unwrap_err()
        .to_string();
        assert!(e.contains("expected a number, got"), "{new}: {e}");
    }
    let m = model(
        "open_range",
        &one_channel("60", "1.02", "k rateParam a bkg 1 [0,inf]\n"),
    );
    assert_eq!(m.bounds[m.index("k").unwrap()], (0.0, f64::INFINITY));
}

/// A param line with a sigma of 0 or below, or a range that holds nothing: RooFit says so and Combine goes on, with
/// a variable in an empty range. Here the fit panicked.
#[test]
fn a_param_line_needs_a_width_and_a_range_that_holds_something() {
    for (line, message) in [
        ("x param 1 -0.1", "param x needs a sigma above 0, got -0.1"),
        ("x param 1 0", "param x needs a sigma above 0, got 0"),
        (
            "x param 1 0.1 [2,0]",
            "param range should be [min,max], got [2,0]",
        ),
    ] {
        let e = hep_combine::read(&card(
            "param_bad",
            &one_channel("60", "1.02", &format!("{line}\nf rateParam a bkg (@0) x\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("card.txt:14") && e.contains(message),
            "{line}: {e}"
        );
    }
    // the two widths of an asymmetric constraint are written with their signs
    let m = model(
        "param_asymmetric",
        &one_channel(
            "60",
            "1.02",
            "x param 1 -0.1/+0.2\nf rateParam a bkg (@0) x\n",
        ),
    );
    assert!(
        near(m.bounds[m.index("x").unwrap()].0, 0.6, 1e-12)
            && near(m.bounds[m.index("x").unwrap()].1, 1.8, 1e-12)
    );
}

/// `combineCards.py` writes a line for every bin a `*` matched, also where the bin has no such process. Combine wants
/// the bin and the process to be the card's, not the pair to be a cell (`addRateParam`), and such a line scales
/// nothing; it was refused here. The pairs that are no cells still count in the order in which Combine comes to the
/// lines: X below is made by its line on (b, qcd), a pair that Y's line names first, and a/qcd is 30 before the fit
/// in Combine (20 if the cells alone counted).
#[test]
fn a_rate_param_pair_need_not_be_a_cell() {
    let head = "imax 2\njmax 2\nkmax *\n---\nbin a b\nobservation 60 45\n---\nbin a a a b b\nprocess sig bkg qcd sig bkg\nprocess 0 1 2 0 1\nrate 5 20 10 4 30\n---\nlumi lnN 1.02 1.02 1.02 1.02 1.02\n";
    let wild = model(
        "noncell_wild",
        &format!("{head}SF rateParam * qcd 1 [0,5]\nSB rateParam * bkg 1 [0,5]\n"),
    );
    let lines = "SF rateParam a qcd 1 [0,5]\nSF rateParam b qcd 1 [0,5]\nSB rateParam a bkg 1 [0,5]\nSB rateParam b bkg 1 [0,5]\n";
    let written = model("noncell_lines", &format!("{head}{lines}"));
    assert_eq!(wild.names, written.names);
    assert!(wild.constant.is_empty() && written.constant.is_empty());
    // Combine's background-only fit of either: 30, 30 and 45 (to 0.02, where it stops)
    for m in [&wild, &written] {
        let fb = fit(m, &[("r".into(), 0.0)], None, &quiet).unwrap();
        let y = m.cell_yields(&fb.point);
        assert!(
            near(y[1], 30.0, 1e-5) && near(y[2], 30.0, 1e-5) && near(y[4], 45.0, 1e-5),
            "{y:?}"
        );
    }

    let order = model("noncell_order", &format!("{head}Y rateParam b * 1 [0,5]\nX rateParam a qcd 2 [0,5]\nX rateParam b qcd 3 [0,10]\n"));
    let x = order.index("X").unwrap();
    assert_eq!((order.initial[x], order.bounds[x]), (3.0, (0.0, 10.0)));
    assert!(near(order.cell_yields(&order.nominal(1.0))[2], 30.0, 1e-12));

    // a bin or a process that is not the card's, a pattern that matches none, a word too many: Combine stops at each
    let cases = [
        (
            "SF rateParam c qcd 1",
            "rateParam SF: no such channel/process 'c/qcd'",
        ),
        (
            "SF rateParam a top 1",
            "rateParam SF: no such channel/process 'a/top'",
        ),
        (
            "SF rateParam a top (@0) lumi",
            "rateParam SF: no such channel/process 'a/top'",
        ),
        (
            "SF rateParam c* qcd 1",
            "rateParam SF with process 'qcd' bin 'c*' doesn't match anything",
        ),
        (
            "SF rateParam a qcd 1 [0,5] x",
            "rateParam takes a bin, a process and a value",
        ),
    ];
    for (line, message) in cases {
        let e = hep_combine::read(&card("noncell_bad", &format!("{head}{line}\n")))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("card.txt:14: ") && e.contains(message),
            "{line}: {e}"
        );
    }
}

/// Combine's fit has the parameters its likelihood depends on. An extArg that no formula uses is none of them, nor is
/// a rateParam none of whose bins has its process. Here each was a flat direction of the fit, whose Hessian then had
/// no inverse: no error for any parameter, where Combine has r = 2 with the errors of the card without the line.
#[test]
fn a_parameter_nothing_depends_on_is_held() {
    let head = "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 30\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 20\n---\nlumi lnN 1.02 1.1\n";
    let plain = fit(&model("unused_plain", head), &[], None, &quiet).unwrap();
    let m = model("unused_extarg", &format!("{head}k extArg 2\n"));
    assert_eq!(m.constant, [m.index("k").unwrap()]);
    let f = fit(&m, &[], None, &quiet).unwrap();
    assert_eq!(f.names, plain.names);
    assert!(
        near(f.point[m.index("r").unwrap()], 2.0, 1e-6) && f.point[m.index("k").unwrap()] == 2.0,
        "{:?}",
        f.point
    );
    assert!(
        f.errors
            .iter()
            .zip(&plain.errors)
            .all(|(a, b)| a.is_finite() && near(*a, *b, 1e-9)),
        "{:?} {:?}",
        f.errors,
        plain.errors
    );
    // one that a formula uses, or that a param line constrains, is a parameter of the fit
    assert!(model(
        "used_formula",
        &format!("{head}k extArg 2\nf rateParam a bkg (@0/2) k\n")
    )
    .constant
    .is_empty());
    assert!(
        model("used_param", &format!("{head}k extArg 2\nk param 2 0.5\n"))
            .constant
            .is_empty()
    );

    let two = "imax 2\njmax 2\nkmax *\n---\nbin a b\nobservation 60 45\n---\nbin a a a b b\nprocess sig bkg qcd sig bkg\nprocess 0 1 2 0 1\nrate 5 20 10 4 30\n---\nlumi lnN 1.02 1.02 1.02 1.02 1.02\n";
    let m = model(
        "unused_rateparam",
        &format!("{two}SF rateParam b qcd 1 [0,5]\n"),
    );
    assert_eq!(m.constant, [m.index("SF").unwrap()]);
    let f = fit(&m, &[], None, &quiet).unwrap();
    assert!(
        near(f.point[m.index("r").unwrap()], 5.07288, 2e-5)
            && f.errors.iter().all(|e| e.is_finite()),
        "{:?} {:?}",
        f.point,
        f.errors
    );
}

/// After the rate line Combine skips a line of one word, and a line that starts with two dashes (before it, any line
/// that is not the card's). Both were errors.
#[test]
fn a_word_alone_and_a_dashed_line_are_skipped_after_the_rate_line() {
    let plain = two_channels("30 200", "5 25 0.5 190", "jes lnN 1.05 1.03 1.05 1.03\n");
    let noisy = format!(
        "{}end\n",
        plain.replace(
            "lumi lnN",
            "Systematics\n-- the luminosity --\n--\nlumi lnN"
        )
    );
    assert!(noisy.contains("Systematics\n-- the luminosity --\n--\nlumi lnN 1.02"));
    let (a, b) = (
        model("skipped_plain", &plain),
        model("skipped_noisy", &noisy),
    );
    assert_eq!(a.names, b.names);
    assert_eq!(
        a.nll_and_grad(&a.nominal(1.0)).0,
        b.nll_and_grad(&b.nominal(1.0)).0
    );
}

/// A rateParam formula comes with its arguments: the value of a line of five words, and of a line that ends in a
/// range, is a number to Combine (`addRateParam`), which stops where it is none ("could not convert string to
/// float"). A formula alone was read as a constant here, and gave a fit where Combine has none.
#[test]
fn a_rate_param_formula_comes_with_its_arguments() {
    for line in [
        "f rateParam a bkg (2.0)",
        "f rateParam a bkg (@0*2) [0,5]",
        "f rateParam a bkg two",
    ] {
        let e = hep_combine::read(&card(
            "formula_alone",
            &one_channel("12", "1.05", &format!("{line}\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("card.txt:14:")
                && e.contains("is not a number, and a formula needs its arguments after it"),
            "{line}: {e}"
        );
    }
    let m = model(
        "formula_args",
        &one_channel("12", "1.05", "k extArg 3\nf rateParam a bkg (@0*2.0) k\n"),
    );
    assert!(near(m.cell_yields(&m.initial)[1], 60.0, 1e-12));
}

/// The count of a gmN line is what Python's `int()` reads: Combine stops at `2.5` and at `2.0` ("invalid literal for
/// int()"), and at a count below 0. They were read as 2.5, 2 and -1 events.
#[test]
fn a_gmn_count_is_a_whole_number() {
    for (n, alpha) in [("2.5", "4"), ("2.0", "5"), ("-1", "2")] {
        let e = hep_combine::read(&card(
            "gmn_count",
            &one_channel("60", "1.02", &format!("cr gmN {n} - {alpha}\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("card.txt:14")
                && e.contains(&format!("gmN cr: N is a whole number, 0 or more, got {n}")),
            "{n}: {e}"
        );
    }
    let m = model("gmn_whole", &one_channel("60", "1.02", "cr gmN 2 - 5\n"));
    assert_eq!(m.gobs[m.index("cr").unwrap()], 2.0);
}

/// An autoMCStats line names a channel of the card, or a pattern with a `*`, and has up to three numbers: Combine
/// stops at another name ("No such channel 'zz'") and at a fourth number. A pattern that matches no channel is read,
/// there and here.
#[test]
fn an_automcstats_line_names_a_channel_and_up_to_three_numbers() {
    for (line, message) in [
        ("zz autoMCStats 25", "autoMCStats: no such channel 'zz'"),
        (
            "* autoMCStats 0 1 1 7",
            "autoMCStats takes a threshold, include-signal and hist-mode, got 0 1 1 7",
        ),
    ] {
        let e = hep_combine::read(&card(
            "auto_line",
            &one_channel("60", "1.02", &format!("{line}\n")),
        ))
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("card.txt:14") && e.contains(message),
            "{line}: {e}"
        );
    }
    let read = hep_combine::read(&card(
        "auto_pattern",
        &one_channel("60", "1.02", "z* autoMCStats 25\n"),
    ))
    .unwrap();
    assert_eq!(read.auto_mc_stats.len(), 1);
}

/// Which channels get parameters for their MC statistics. Combine makes none on a card without a shapes line, which
/// is a counting experiment to it whatever an autoMCStats line says: its significance on 30 events on 5 + 20 is
/// 1.88739 with `* autoMCStats 0` and without. It makes none for a threshold below 0 (`ShapeTools.py` sets them up
/// from 0): 400 events on 105 +- 20 have a significance of 21.1489 with `* autoMCStats -1`, as without the line,
/// and of 11.0717 with a threshold of 0. And it stops where the line covers a channel that has a shapes line and no
/// histograms (`FAKE`), having no observable to give the parameters: so does the model here, naming the channel.
#[test]
fn which_channels_get_mc_statistics_parameters() {
    let counting = "imax 1\njmax 1\nkmax *\n---\nbin a\nobservation 30\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 20\n---\nlumi lnN 1.02 1.1\n";
    for (name, lines) in [
        ("auto_counting", "* autoMCStats 0\n"),
        ("auto_counting_none", ""),
    ] {
        let m = model(name, &format!("{counting}{lines}"));
        assert!(m.bb.iter().all(|b| !b));
        let z = hep_combine::stats::significance(&m, false, 0.0, &quiet).significance;
        assert!(near(z, 1.88739, 1e-5), "{name}: {z}");
    }

    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rules");
    let mut top = Directory::new();
    let a = top.add_directory("A", Directory::new()).unwrap();
    for (name, value, error) in [
        ("bkg", 105.0, 20.0),
        ("sig", 5.0, 0.5),
        ("data_obs", 400.0, 20.0),
    ] {
        let axis = Axis::Fixed {
            bins: 1,
            min: 0.0,
            max: 1.0,
        };
        a.add_histogram(
            Histogram::new(HistogramClass::TH1F, name, name, axis)
                .with_values(&[value])
                .with_variances(&[error * error]),
        )
        .unwrap();
    }
    let shapes = |lines: &str| {
        format!("imax 1\njmax 1\nkmax *\n---\nshapes * * s.root $CHANNEL/$PROCESS\n---\nbin A\nobservation 400\n---\nbin A A\nprocess sig bkg\nprocess 0 1\nrate 5 105\n---\nlumi lnN 1.02 1.02\n{lines}")
    };
    for (name, lines, parameters, combine) in [
        ("auto_negative", "* autoMCStats -1\n", false, 21.1489),
        ("auto_none", "", false, 21.1489),
        ("auto_zero", "* autoMCStats 0\n", true, 11.0717),
    ] {
        std::fs::create_dir_all(dir.join(name)).unwrap();
        top.write_file(dir.join(name).join("s.root"), &Options::default())
            .unwrap();
        let path = card(name, &shapes(lines));
        let (c, m) = load(&path, "120", &quiet).unwrap();
        assert_eq!(m.bb.iter().any(|&b| b), parameters, "{name}");
        let z = hep_combine::stats::significance(&m.with_combine_ranges(&c), false, 0.0, &quiet)
            .significance;
        assert!(near(z, combine, 2e-5), "{name}: {z}");
    }

    let fake = counting.replace("---\nbin a\n", "---\nshapes * * FAKE\n---\nbin a\n");
    assert!(model("auto_fake_none", &fake).bb.iter().all(|b| !b));
    for line in ["* autoMCStats 0", "a autoMCStats -1"] {
        let e = load(
            &card("auto_fake", &format!("{fake}{line}\n")),
            "120",
            &quiet,
        )
        .map(|_| ())
        .unwrap_err();
        assert!(e.to_string().contains("autoMCStats on channel a, which has no histograms (shapes FAKE): Combine stops there"), "{line}: {e}");
    }
}
