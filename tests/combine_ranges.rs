//! The ranges Combine makes its parameters and their global observables in, and what they do to a fit that would
//! pull a nuisance past one. Combine's limits, significance and goodness of fit keep the ranges; its FitDiagnostics
//! and MultiDimFit take those of the Gaussian nuisances away, which is the model as it is built here, and
//! `Model::with_combine_ranges` is the model of the others. The numbers called Combine's are those of Combine
//! v10.3.1: the ranges of the variables in its workspaces, and its results on the same cards (with a
//! `shapes * * FAKE` line on a counting card, which Combine needs there).

use std::path::PathBuf;

use hep_combine::root_math::{
    gamma_parameter_range, poisson_observable_range, poisson_parameter_range, GMN_TAIL,
    MC_STAT_TAIL,
};
use hep_combine::{fit, load, quiet, stats, Datacard, Model};
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options};

const FREE: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// A card of `tests/vectors/inputs/` and its model.
fn vector(name: &str) -> (Datacard, Model) {
    load(
        &format!("{}/tests/vectors/inputs/{name}", env!("CARGO_MANIFEST_DIR")),
        "120",
        &quiet,
    )
    .unwrap()
}

fn dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("ranges")
        .join(name);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `text` written as `<tmp>/ranges/<name>/card.txt`, and its model.
fn written(name: &str, text: &str) -> (Datacard, Model) {
    let path = dir(name).join("card.txt");
    std::fs::write(&path, text).unwrap();
    load(&path.to_string_lossy(), "120", &quiet).unwrap()
}

/// `<tmp>/ranges/<name>/shapes.root` with a directory `a` of histograms (name, contents, errors).
fn templates(name: &str, histograms: &[(&str, &[f64], &[f64])]) {
    let mut top = Directory::new();
    let a = top.add_directory("a", Directory::new()).unwrap();
    for (h, values, errors) in histograms {
        let axis = Axis::Fixed {
            bins: values.len(),
            min: 0.0,
            max: values.len() as f64,
        };
        let variances: Vec<f64> = errors.iter().map(|e| e * e).collect();
        a.add_histogram(
            Histogram::new(HistogramClass::TH1F, *h, *h, axis)
                .with_values(values)
                .with_variances(&variances),
        )
        .unwrap();
    }
    top.write_file(dir(name).join("shapes.root"), &Options::default())
        .unwrap();
}

/// One channel `a` with the processes sig and bkg read from shapes.root, and `lines` after the rates.
fn shape_card(lines: &str) -> String {
    format!("imax 1\njmax 1\nkmax *\n---\nshapes * * shapes.root $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC\n---\nbin a\nobservation -1\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n---\n{lines}")
}

/// One counting channel `a`: `observation` events on a signal of 5 and a background of `background`.
fn counting_card(observation: u32, background: u32, lines: &str) -> String {
    format!("imax 1\njmax 1\nkmax *\n---\nbin a\nobservation {observation}\n---\nbin a a\nprocess sig bkg\nprocess 0 1\nrate 5 {background}\n---\n{lines}")
}

fn range(m: &Model, name: &str) -> (f64, f64) {
    m.bounds[m.index(name).unwrap()]
}

fn observable(m: &Model, name: &str) -> (f64, f64) {
    m.gobs_bounds[m.index(name).unwrap()]
}

fn close(got: f64, want: f64, tolerance: f64) -> bool {
    (got - want).abs() <= tolerance * want.abs().max(1e-300)
}

/// The model with Combine's ranges and r in 0 to `top`, as Combine's limits fit it on the data and on the Asimov
/// dataset (its search for the limit itself goes as far as it needs).
fn for_limits(card: &Datacard, model: &Model, top: f64) -> Model {
    let mut m = model.with_combine_ranges(card);
    let last = m.names.len() - 1;
    m.bounds[last] = (0.0, top);
    m
}

/// The ranges of the variables in the workspaces `text2workspace.py` makes of the cards of `tests/vectors/inputs/`.
#[test]
fn the_ranges_are_those_of_combines_workspace() {
    // a counting card: lnN lines, a gmN 40 and an lnU
    let (card, built) = vector("counting.txt");
    let ranged = built.with_combine_ranges(&card);
    assert_eq!((range(&built, "lumi"), range(&built, "asym")), (FREE, FREE));
    assert_eq!(
        (range(&ranged, "lumi"), range(&ranged, "asym")),
        ((-7.0, 7.0), (-7.0, 7.0))
    );
    assert_eq!(
        (observable(&built, "lumi"), observable(&ranged, "lumi")),
        (FREE, (-7.0, 7.0))
    );
    // the Poisson parameter of the gmN line has its range in every method, and so has the flat nuisance
    for m in [&built, &ranged] {
        assert_eq!(
            (range(m, "cr"), range(m, "sc")),
            ((8.598323, 122.425344), (-1.0, 1.0))
        );
    }
    assert_eq!(
        (observable(&built, "cr"), observable(&ranged, "cr")),
        (FREE, (2.052668, 98.920998))
    );
    assert_eq!((built.bb_range, ranged.bb_range), (None, Some(7.0)));

    // autoMCStats below its threshold: a Poisson parameter for a process with few MC events, a Gaussian one otherwise
    let (card, built) = vector("lowstat.txt");
    let ranged = built.with_combine_ranges(&card);
    let poisson = [
        (
            "prop_binC_bin2_bkg",
            1.0,
            (1.279963920484024e-12, 30.84515157560254),
            (0.0, 19.0),
        ),
        (
            "prop_binC_bin1_other",
            2.0,
            (1.599999819762281e-06, 33.79064197486984),
            (0.0, 24.0),
        ),
        (
            "prop_binC_bin0_other",
            3.0,
            (0.00019731713933041179, 36.46489287991381),
            (0.0, 27.0),
        ),
        (
            "prop_binC_bin1_bkg",
            4.0,
            (0.002355477230173264, 38.96178569309549),
            (0.0, 28.0),
        ),
        (
            "prop_binC_bin0_bkg",
            7.0,
            (0.06817386414760764, 45.788923322585134),
            (0.0, 37.0),
        ),
    ];
    for (name, n, (lo, hi), seen) in poisson {
        assert_eq!(built.initial[built.index(name).unwrap()], n, "{name}");
        for m in [&built, &ranged] {
            let (a, b) = range(m, name);
            assert!(
                close(a, lo, 1e-9) && close(b, hi, 1e-12),
                "{name}: {a:e} {b}"
            );
        }
        assert_eq!(
            (observable(&built, name), observable(&ranged, name)),
            (FREE, seen),
            "{name}"
        );
    }
    for name in [
        "prop_binC_bin0_sig",
        "prop_binC_bin2_other",
        "prop_binC_bin3_bkg",
    ] {
        assert_eq!(
            (
                range(&built, name),
                range(&ranged, name),
                observable(&ranged, name)
            ),
            (FREE, (-7.0, 7.0), (-7.0, 7.0)),
            "{name}"
        );
    }
    // a `shape` line is made in -4 to 4, an lnN line in -7 to 7
    assert_eq!(
        (
            range(&ranged, "jes"),
            observable(&ranged, "jes"),
            range(&ranged, "lumi")
        ),
        ((-4.0, 4.0), (-4.0, 4.0), (-7.0, 7.0))
    );

    // the other shape kinds in -7 to 7; the bins' parameters in -7 to 7
    let (card, built) = vector("shapeN.txt");
    assert_eq!(range(&built.with_combine_ranges(&card), "jes"), (-7.0, 7.0));
    let (card, built) = vector("shape_auto.txt");
    let ranged = built.with_combine_ranges(&card);
    assert_eq!(
        (
            range(&ranged, "jes"),
            range(&ranged, "res"),
            range(&ranged, "bnorm")
        ),
        ((-4.0, 4.0), (-4.0, 4.0), (-7.0, 7.0))
    );
    assert_eq!((built.bb_range, ranged.bb_range), (None, Some(7.0)));

    // gmN counts from 0 up, parameter and observable; and the two functions for a process's MC statistics at 10
    let gmn = [
        (0.0, (0.0, 31.948), (0.0, 16.0)),
        (1.0, (0.0, 36.976852), (0.0, 19.0)),
        (2.0, (1e-06, 38.517554), (0.0, 24.0)),
        (4.0, (0.002028, 44.580502), (0.0, 28.0)),
        (12.0, (0.457397, 67.077145), (-1.856406, 48.641016)),
        (40.0, (8.598323, 122.425344), (2.052668, 98.920998)),
    ];
    for (n, parameter, seen) in gmn {
        assert_eq!(
            (
                gamma_parameter_range(n),
                poisson_observable_range(n, GMN_TAIL)
            ),
            (parameter, seen),
            "gmN {n}"
        );
    }
    let (lo, hi) = poisson_parameter_range(10.0);
    assert!(
        close(lo, 0.30100003903299793, 1e-12) && close(hi, 52.000634735715835, 1e-12),
        "{lo} {hi}"
    );
    assert_eq!(poisson_observable_range(7.0, MC_STAT_TAIL), (0.0, 37.0));

    // a param line: 4 sigma each way, for the parameter (in every method) and its observable
    let (card, built) = written("param", &counting_card(30, 20, "lumi lnN 1.02 1.1\nx param 1.5 0.25\ny param 0 -0.5/+2\nf rateParam a bkg (@0+@1) x,y\n"));
    let ranged = built.with_combine_ranges(&card);
    assert_eq!(
        (
            range(&built, "x"),
            range(&ranged, "x"),
            observable(&ranged, "x")
        ),
        ((0.5, 2.5), (0.5, 2.5), (0.5, 2.5))
    );
    assert_eq!(
        (range(&ranged, "y"), observable(&ranged, "y")),
        ((-2.0, 8.0), (-2.0, 8.0))
    );
}

/// 150 events on 5 + 20 with a 10% lnN on the background: the background-only fit would pull the nuisance to 9.5,
/// and Combine's significance holds it at 7: 15.2075, where the fit without a range has 14.89. With a control
/// channel of 150 events on 20 the nuisance is at 7 in every fit of the limits: 3.4311 observed and 2.9062 expected
/// in Combine, 2.52 observed without the range.
#[test]
fn an_lnn_nuisance_stays_within_seven() {
    let (card, built) = written("lnn7", &counting_card(150, 20, "lumi lnN 1.02 1.1\n"));
    let ranged = built.with_combine_ranges(&card);
    let z = stats::significance(&ranged, false, 0.0, &quiet).significance;
    assert!(close(z, 15.2075, 1e-5), "{z}");
    let free = stats::significance(&built, false, 0.0, &quiet).significance;
    assert!(close(free, 14.89, 1e-3), "{free}");
    let b = fit(&ranged, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert_eq!(b.point[ranged.index("lumi").unwrap()], 7.0);

    let text = "imax 2\njmax 1\nkmax *\n---\nbin a b\nobservation 45 150\n---\nbin a a b b\nprocess sig bkg sig bkg\nprocess 0 1 0 1\nrate 5 20 0.001 20\n---\nlumi lnN 1.02 1.02 1.02 1.02\nnorm lnN - 1.1 - 1.1\n";
    let (card, built) = written("control", text);
    let l = stats::limits(&for_limits(&card, &built, 20.0), 0.95, false, true, &quiet).unwrap();
    assert!(
        close(l.observed.unwrap(), 3.4311, 6e-3) && close(l.expected[2], 2.9062, 6e-3),
        "{l:?}"
    );
    let free = stats::limits(&built, 0.95, false, true, &quiet).unwrap();
    assert!(close(free.observed.unwrap(), 2.519, 2e-3), "{free:?}");
}

/// Data six standard deviations along a background's shape variation: the fits of Combine's limits hold a `shape`
/// nuisance at 4 (0.8543 observed, 1.8984 expected) and a `shapeN` one within 7, which the fit does not reach
/// (0.9284 and 2.2891). Without a range the first card has 1.04.
#[test]
fn a_shape_nuisance_stays_within_four() {
    let histograms: [(&str, &[f64], &[f64]); 5] = [
        ("data_obs", &[160.0, 130.0, 70.0, 40.0], &[0.0; 4]),
        ("sig", &[1.0, 2.0, 4.0, 8.0], &[0.0; 4]),
        ("bkg", &[100.0, 100.0, 100.0, 100.0], &[0.0; 4]),
        ("bkg_jesUp", &[110.0, 105.0, 95.0, 90.0], &[0.0; 4]),
        ("bkg_jesDown", &[90.0, 95.0, 105.0, 110.0], &[0.0; 4]),
    ];
    for (name, kind, observed, median) in [
        ("shape4", "shape", 0.8543, 1.8984),
        ("shape7", "shapeN", 0.9284, 2.2891),
    ] {
        templates(name, &histograms);
        let (card, built) = written(
            name,
            &shape_card(&format!("lumi lnN 1.02 1.02\njes {kind} - 1\n")),
        );
        let ranged = for_limits(&card, &built, 20.0);
        assert_eq!(
            range(&ranged, "jes").1,
            if kind == "shape" { 4.0 } else { 7.0 }
        );
        let l = stats::limits(&ranged, 0.95, false, true, &quiet).unwrap();
        assert!(
            close(l.observed.unwrap(), observed, 6e-3) && close(l.expected[2], median, 6e-3),
            "{kind}: {l:?}"
        );
        if kind == "shape" {
            let free = stats::limits(&built, 0.95, false, true, &quiet).unwrap();
            assert!(close(free.observed.unwrap(), 1.0402, 2e-3), "{free:?}");
        }
    }
}

/// 400 events on a background of 105 +- 20: the background-only fit would move the bin's parameter to 8.56, and
/// Combine's significance holds it at 7: 10.2246, for 9.9151 without the range.
#[test]
fn a_bins_parameter_stays_within_seven() {
    templates(
        "bin7",
        &[
            ("data_obs", &[400.0, 100.0], &[0.0; 2]),
            ("sig", &[5.0, 1.0], &[0.1, 0.1]),
            ("bkg", &[105.0, 100.0], &[20.0, 2.0]),
        ],
    );
    let (card, built) = written("bin7", &shape_card("lumi lnN 1.02 1.02\n* autoMCStats 0\n"));
    let ranged = built.with_combine_ranges(&card);
    let z = stats::significance(&ranged, false, 0.0, &quiet).significance;
    assert!(close(z, 10.2246, 1e-5), "{z}");
    let b = fit(&ranged, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert_eq!(ranged.expected(&b.point).1[0], 7.0);
    let free = stats::significance(&built, false, 0.0, &quiet).significance;
    assert!(close(free, 9.9151, 1e-4), "{free}");
}

/// A gmN line with 2 events and 60 events observed: the background-only fit ends at the top of the parameter's range,
/// 38.517554 (a background of 19.259), in FitDiagnostics too, and the significance is Combine's 10.7743. For the
/// expected limits Combine moves the observable to the fitted parameter, and it goes no further than 24, the top of
/// its own range: the Asimov dataset's best fit is then at r = 1.455, not 0, and the limits are the crossings above
/// it. Combine with --rMax 40: 14.5606 observed, and 2.5801, 2.9741, 3.6094, 4.5877, 5.8104 expected.
#[test]
fn a_gmn_parameter_and_its_observable_stay_in_their_ranges() {
    let (card, built) = written(
        "gmn",
        &counting_card(60, 1, "lumi lnN 1.02 -\ncr gmN 2 - 0.5\n"),
    );
    assert_eq!(range(&built, "cr"), (1e-6, 38.517554));
    let b = fit(&built, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert_eq!(b.point[built.index("cr").unwrap()], 38.517554);
    assert!(close(built.cell_yields(&b.point)[1], 19.258777, 1e-9));
    let ranged = for_limits(&card, &built, 40.0);
    let z = stats::significance(&ranged, false, 0.0, &quiet).significance;
    assert!(close(z, 10.7743, 1e-5), "{z}");

    let (asimov, _) = stats::asimov_fitted(&ranged, 0.0).unwrap();
    assert_eq!(asimov.gobs[asimov.index("cr").unwrap()], 24.0);
    let best = fit(&asimov, &[], None, &quiet).unwrap();
    assert!(
        close(best.point[asimov.index("r").unwrap()], 1.455, 5e-3),
        "{:?}",
        best.point
    );
    let l = stats::limits(&ranged, 0.95, false, true, &quiet).unwrap();
    assert!(close(l.observed.unwrap(), 14.5606, 6e-3), "{l:?}");
    for (got, combine) in l
        .expected
        .iter()
        .zip([2.5801, 2.9741, 3.6094, 4.5877, 5.8104])
    {
        assert!(close(*got, combine, 6e-3), "{l:?}");
    }
}

/// A background of one MC event in a bin with 80 events: the Poisson parameter of its MC statistics ends at the top
/// of its range, 30.845, where the fit would go to 40.5. Combine's significance is 10.2017; its limits with
/// --rMax 40 are 18.6259 observed and 5.1875 expected.
#[test]
fn a_poisson_mc_statistics_parameter_stays_in_its_range() {
    templates(
        "poisson",
        &[
            ("data_obs", &[80.0, 100.0], &[0.0; 2]),
            ("sig", &[5.0, 1.0], &[0.1, 0.1]),
            ("bkg", &[1.0, 100.0], &[1.0, 2.0]),
        ],
    );
    let (card, built) = written(
        "poisson",
        &shape_card("lumi lnN 1.02 1.02\n* autoMCStats 10\n"),
    );
    let b = fit(&built, &[("r".into(), 0.0)], None, &quiet).unwrap();
    assert!(
        close(
            b.point[built.index("prop_bina_bin0_bkg").unwrap()],
            30.84515157560254,
            1e-9
        ),
        "{:?}",
        b.point
    );
    let ranged = for_limits(&card, &built, 40.0);
    let z = stats::significance(&ranged, false, 0.0, &quiet).significance;
    assert!(close(z, 10.2017, 1e-5), "{z}");
    let l = stats::limits(&ranged, 0.95, false, true, &quiet).unwrap();
    assert!(
        close(l.observed.unwrap(), 18.6259, 6e-3) && close(l.expected[2], 5.1875, 6e-3),
        "{l:?}"
    );
}

/// Combine's frequentist Asimov dataset (`-t -1 --toysFrequentist`): the nuisances fitted to the data with r held,
/// the counts expected there, the observables moved to the fitted values. On it, Combine has a significance of
/// 1.00873 at r = 1 on the counting card, and at r = 0 a limit of 2.2611 with a median expected one of 2.2578.
#[test]
fn the_frequentist_asimov_dataset_is_combines() {
    let (card, built) = vector("counting.txt");
    let ranged = for_limits(&card, &built, 20.0);
    let (asimov, fitted) = stats::asimov_fitted(&ranged, 1.0).unwrap();
    assert_eq!(
        asimov.gobs[asimov.index("cr").unwrap()],
        fitted.point[ranged.index("cr").unwrap()]
    );
    assert_eq!(
        asimov.gobs[asimov.index("lumi").unwrap()],
        fitted.point[ranged.index("lumi").unwrap()]
    );
    assert_eq!(asimov.gobs[asimov.index("sc").unwrap()], 0.0); // a flat nuisance has no observable
    let z = stats::significance(&asimov, false, 0.0, &quiet).significance;
    assert!(close(z, 1.00873, 1e-4), "{z}");
    let (asimov, _) = stats::asimov_fitted(&ranged, 0.0).unwrap();
    let l = stats::limits(&asimov, 0.95, false, true, &quiet).unwrap();
    assert!(
        close(l.observed.unwrap(), 2.2611, 6e-3) && close(l.expected[2], 2.2578, 6e-3),
        "{l:?}"
    );
}

/// A name on two lines of the rate table is one variable in Combine, made where the first line is read: `jes shapeN`
/// before `jes shape` is a nuisance in -7 to 7, and one in -4 to 4 with the lines the other way round. Data six
/// standard deviations along the background's variation, as above, with a variation of the signal too: Combine's
/// limits are 0.7500 observed and 1.6484 expected with the first card, and 0.6518 and 1.4453 with the second.
#[test]
fn the_first_line_of_a_name_makes_its_range() {
    let histograms: [(&str, &[f64], &[f64]); 7] = [
        ("data_obs", &[160.0, 130.0, 70.0, 40.0], &[0.0; 4]),
        ("sig", &[1.0, 2.0, 4.0, 8.0], &[0.0; 4]),
        ("sig_jesUp", &[1.1, 2.1, 4.2, 8.6], &[0.0; 4]),
        ("sig_jesDown", &[0.9, 1.9, 3.8, 7.4], &[0.0; 4]),
        ("bkg", &[100.0, 100.0, 100.0, 100.0], &[0.0; 4]),
        ("bkg_jesUp", &[110.0, 105.0, 95.0, 90.0], &[0.0; 4]),
        ("bkg_jesDown", &[90.0, 95.0, 105.0, 110.0], &[0.0; 4]),
    ];
    let cards = [
        (
            "kinds7",
            "jes shapeN 1 -\njes shape - 1\n",
            7.0,
            0.7500,
            1.6484,
        ),
        (
            "kinds4",
            "jes shape - 1\njes shapeN 1 -\n",
            4.0,
            0.6518,
            1.4453,
        ),
    ];
    for (name, lines, top, observed, median) in cards {
        templates(name, &histograms);
        let (card, built) = written(name, &shape_card(&format!("lumi lnN 1.02 1.02\n{lines}")));
        let ranged = for_limits(&card, &built, 20.0);
        assert_eq!(
            (range(&ranged, "jes"), observable(&ranged, "jes")),
            ((-top, top), (-top, top)),
            "{name}"
        );
        let l = stats::limits(&ranged, 0.95, false, true, &quiet).unwrap();
        assert!(
            close(l.observed.unwrap(), observed, 6e-3) && close(l.expected[2], median, 6e-3),
            "{name}: {l:?}"
        );
    }
}
