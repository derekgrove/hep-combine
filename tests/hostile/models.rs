//! Physics models, shapes, transfer factors and simplified likelihoods.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hep_combine::datacard;
use hep_combine::model::Model;
use hep_combine::physics_model::{apply_physics_model, PhysicsModelSpec, PhysicsModelSummary};
use hep_combine::simplified::extract_simplified_likelihood_prefit;
use hep_combine::snapshot::Snapshot;
use hep_combine::unfolding::migration_matrix;
use hep_root::write::{Axis, Directory, Histogram, HistogramClass, Options};

/// A directory of its own for one test, removed again when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "hep_combine_hostile_models_{tag}_{}_{n}",
            std::process::id()
        );
        let dir = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, file: &str, text: &str) -> PathBuf {
        let path = self.0.join(file);
        std::fs::write(&path, text).unwrap();
        path
    }

    /// Write `shapes.root` with one histogram of unit-width bins per `(name, contents)`.
    fn write_shapes(&self, histograms: &[(&str, &[f64])]) {
        let mut dir = Directory::new();
        for &(name, contents) in histograms {
            let edges = (0..=contents.len()).map(|i| i as f64).collect();
            let histogram = Histogram::new(HistogramClass::TH1D, name, name, Axis::Variable(edges));
            dir.add_histogram(histogram.with_values(contents)).unwrap();
        }
        let path = self.0.join("shapes.root");
        dir.write_file(&path, &Options::default()).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn load(card: &Path) -> Result<Model, String> {
    hep_combine::load(card.to_str().unwrap(), "125", &hep_combine::quiet)
        .map(|(_, model)| model)
        .map_err(|e| e.to_string())
}

/// A counting card with one bin, a background and these signal processes at rate 1.
fn counting_model(signals: &[&str]) -> Model {
    let n = signals.len();
    let ids: Vec<String> = (0..n).map(|i| format!("-{i}")).collect();
    let text = format!(
        "imax 1\njmax {n}\nkmax 0\nbin ch\nobservation 10\nbin{}\nprocess {} bkg\nprocess {} 1\nrate{} 5\n",
        " ch".repeat(n + 1),
        signals.join(" "),
        ids.join(" "),
        " 1".repeat(n),
    );
    let card = datacard::parse("card.txt", &text).unwrap();
    Model::new(&card, None).unwrap()
}

fn apply(model: &mut Model, name: &str, options: &[&str]) -> Result<PhysicsModelSummary, String> {
    let options = options.iter().map(|o| o.to_string()).collect();
    apply_physics_model(model, &PhysicsModelSpec::new(name, options))
}

/// The error of a physics model that must refuse its options; the model keeps finite parameters.
fn refused(signals: &[&str], name: &str, options: &[&str]) -> String {
    let mut model = counting_model(signals);
    let error = apply(&mut model, name, options).expect_err(name);
    assert!(
        model.initial.iter().all(|v| v.is_finite()),
        "{name}: {error}"
    );
    error
}

#[test]
fn physics_model_options_refuse_nan() {
    for (signal, name, option) in [
        ("ggH_hgg", "cVcF", "higgsMassRange=nan,130"),
        ("ggH_hgg", "cVcF", "mass=nan"),
        ("ggH_hgg", "rVrF", "RVRange=0,nan"),
        (
            "ggH_hgg",
            "floatingHiggsMass",
            "signalStrengthMode=fixed,nan",
        ),
        ("ggH_hgg", "multiSignalModel", "map=.*/ggH.*:x[nan,0,1]"),
        ("ggHH_box", "HHModel", "fix=kl=NaN"),
        ("ggHH_a", "HHModel", "ggF_samples=ggHH_a:0,nan"),
        ("sig", "interferenceModel", "samples=.*a:nan,.*b:1,.*c:5"),
    ] {
        let error = refused(&[signal], name, &[option]);
        assert!(
            error.to_lowercase().contains("nan"),
            "{name} {option}: {error}"
        );
    }
}

#[test]
fn hh_samples_at_huge_couplings_are_refused() {
    let signals = ["ggHH_a", "ggHH_b", "ggHH_c"];
    for kl in ["inf", "1e90", "1e200"] {
        let samples = format!("ggF_samples=ggHH_a:0,1;ggHH_b:1,1;ggHH_c:{kl},1");
        let error = refused(&signals, "HHModel", &[&samples]);
        assert!(error.contains("infinite or too large"), "{error}");
    }
}

/// Every bin of a shape card repeats the benchmark processes; these are not duplicate coupling points.
#[test]
fn hh_benchmarks_work_on_shape_cards() {
    let dir = Scratch::new("hh_bins");
    dir.write_shapes(&[
        ("data_obs", &[10.0, 12.0]),
        ("ggHH_kl_0_kt_1", &[3.0, 1.0]),
        ("ggHH_kl_1_kt_1", &[1.0, 2.0]),
        ("ggHH_kl_5_kt_1", &[4.0, 5.0]),
        ("bkg", &[8.0, 9.0]),
    ]);
    let card = dir.write(
        "card.txt",
        "imax 1\njmax 3\nkmax 0\nshapes * * shapes.root $PROCESS\nbin ch\nobservation -1\n\
         bin ch ch ch ch\nprocess ggHH_kl_0_kt_1 ggHH_kl_1_kt_1 ggHH_kl_5_kt_1 bkg\n\
         process -2 -1 0 1\nrate -1 -1 -1 -1\n",
    );
    let mut model = load(&card).unwrap();
    apply(&mut model, "HHModel", &[]).unwrap();
    let kl_index = model.index("kl").unwrap();
    // At a benchmark's own couplings the interpolation gives that benchmark's template
    for (kl, expected) in [(0.0, [3.0, 1.0]), (1.0, [1.0, 2.0]), (5.0, [4.0, 5.0])] {
        model.initial[kl_index] = kl;
        let yields = model.cell_yields(&model.initial);
        for (bin, expected) in expected.into_iter().enumerate() {
            let signal =
                (0..yields.len()).filter(|&c| model.cell_bin[c] == bin && model.is_signal[c]);
            let total: f64 = signal.map(|c| yields[c]).sum();
            assert!(
                (total - expected).abs() < 1e-9,
                "kl={kl} bin {bin}: {total}"
            );
        }
    }
}

/// The remap targets were collected in the random order of a hash map.
#[test]
fn floating_br_remap_targets_have_a_fixed_poi_order() {
    let options = [
        "map=hzz:hbb",
        "map=hww:htt",
        "map=hmm:hcc",
        "map=hgg:hzg",
        "map=hgluglu:hss",
    ];
    for _ in 0..10 {
        let mut model = counting_model(&["ggH_hgg", "ggH_hzz", "ggH_hww", "ggH_hmm"]);
        let summary = apply(&mut model, "floatingBRHiggs", &options).unwrap();
        assert_eq!(summary.pois, ["r_hzg", "r_hss", "r_hcc", "r_htt", "r_hbb"],);
    }
}

#[test]
fn malformed_expressions_and_exponents_are_refused() {
    // `)` before `(` used to slice the text backwards
    let map = "map=.*/sig:r2=expr::r2)x(";
    let error = refused(&["sig"], "multiSignalModel", &[map]);
    assert!(error.contains("missing ')'"), "{error}");

    let dir = Scratch::new("malformed");
    let scaling = dir.write(
        "scaling.json",
        r#"[{"channel":"ch","process":"sig","parameters":["expr::a)x("],"scaling":[[1]]}]"#,
    );
    let option = format!("scalingData={}", scaling.display());
    let error = refused(&["sig"], "interferenceModel", &[&option]);
    assert!(error.contains("bad expr"), "{error}");

    // 10^exponent must stay a finite, non-zero number
    let table = dir.write(
        "eft.json",
        r#"{"pois":[{"name":"cG","exponent":2147483648}],"bins":[{"name":"b","linear":{"cG":1}}]}"#,
    );
    let option = format!("paramFile={}", table.display());
    let error = refused(&["ggH_hgg"], "stxs_eft", &[&option]);
    assert!(error.contains("exponent 2147483648"), "{error}");
}

/// Without nuisance parameters no bin varies: SLv2 decomposed an empty correlation matrix and panicked.
#[test]
fn simplified_likelihood_of_a_card_without_nuisances() {
    let model = counting_model(&["sig"]);
    let toys = extract_simplified_likelihood_prefit(&model, 50, 1).unwrap();
    assert_eq!(toys.third_moments, Some(vec![0.0]));
    let likelihood = toys.to_slv2().unwrap();
    assert_eq!(likelihood.n_nuisances(), 0);

    let fit = likelihood.fit(None).unwrap();
    assert!(fit.converged, "{}", fit.message);
    // 10 events over a background of 5
    assert!((fit.point[0] - 5.0).abs() < 1e-6, "r = {}", fit.point[0]);
    let limits = likelihood.limits(0.95, false, true).unwrap();
    let exact = hep_combine::stats::limits(&model, 0.95, false, true, &hep_combine::quiet).unwrap();
    let (observed, expected) = (limits.observed.unwrap(), exact.observed.unwrap());
    assert!(
        (observed / expected - 1.0).abs() < 1e-3,
        "{observed} {expected}"
    );
}

/// Two channels `a` and `b` with a signal and a background each, and `extra` lines after the rates.
fn two_channel_card(rates: &str, extra: &str) -> String {
    format!(
        "imax *\njmax *\nkmax *\nbin a b\nobservation 10 20\nbin a a b b\n\
         process sig bkg sig bkg\nprocess 0 1 0 1\nrate {rates}\n{extra}\n"
    )
}

/// The error for a card that parses or builds to none.
fn card_error(text: &str) -> String {
    let built = datacard::parse("card.txt", text)
        .map_err(|e| e.to_string())
        .and_then(|card| Model::new(&card, None).map_err(|e| e.to_string()));
    match built {
        Ok(_) => panic!("accepted:\n{text}"),
        Err(e) => e,
    }
}

fn built(text: &str) -> Model {
    let card = datacard::parse("card.txt", text).unwrap();
    Model::new(&card, None).unwrap()
}

/// `initial` with one parameter somewhere else.
fn at(model: &Model, name: &str, value: f64) -> Vec<f64> {
    let mut params = model.initial.clone();
    params[model.index(name).unwrap()] = value;
    params
}

/// The analytic gradient agrees with central differences at `params`.
fn check_gradient(model: &Model, params: &[f64]) {
    let (_, gradient) = model.nll_and_grad(params);
    for (k, analytic) in gradient.iter().enumerate() {
        let shifted = |step: f64| {
            let mut p = params.to_vec();
            p[k] += step;
            model.nll(&p)
        };
        let step = 1e-5;
        let numeric = (shifted(step) - shifted(-step)) / (2.0 * step);
        assert!(
            (analytic - numeric).abs() < 1e-3 * (1.0 + numeric.abs()),
            "{} at {params:?}: {analytic} {numeric}",
            model.names[k]
        );
    }
}

#[test]
fn channels_with_one_name_are_refused() {
    // The cells of `a` went to one of the two, and the other had an observation without a prediction
    let text = two_channel_card("1 5 2 10", "").replace("bin a b\n", "bin a a\n");
    let text = text.replace("bin a a b b", "bin a a a a");
    let text = text.replace("process sig bkg sig bkg", "process sig bkg sig2 bkg2");
    let error = card_error(&text);
    assert!(error.contains("channel 'a' appears twice"), "{error}");

    let repeated = two_channel_card("1 5 2 10", "").replace("bin a a b b", "bin a a b a");
    let error = card_error(&repeated);
    assert!(
        error.contains("(bin, process) pair appears twice"),
        "{error}"
    );
}

#[test]
fn header_counts_at_the_integer_limit_are_compared() {
    let max = usize::MAX;
    for (key, message) in [
        ("imax", format!("imax {max}, but datacard has 2 bin(s)")),
        ("jmax", format!("jmax {max} expects")),
        ("kmax", format!("kmax {max}, but datacard has 0 systematic")),
    ] {
        let text =
            two_channel_card("1 5 2 10", "").replace(&format!("{key} *"), &format!("{key} {max}"));
        let error = card_error(&text);
        assert!(error.contains(&message), "{error}");
        let beyond = text.replace(&max.to_string(), "18446744073709551616");
        let error = card_error(&beyond);
        assert!(error.contains("must be a non-negative integer"), "{error}");
    }
}

#[test]
fn formulas_that_depend_on_each_other_are_refused() {
    for lines in [
        "x rateParam a bkg @0*2 x",
        "x rateParam a bkg @0*2 y\ny rateParam b bkg @0*2 x",
        "x rateParam a bkg @0*2 y\ny rateParam b bkg @0*2 z\nz rateParam b sig @0*2 x",
        "x rateParam a bkg @0*@1 z,x\nz rateParam b sig 1 [0,2]",
    ] {
        let error = card_error(&two_channel_card("1 5 2 10", lines));
        assert!(
            error.contains("rateParam") && error.contains("is not a parameter"),
            "{lines}: {error}"
        );
    }
    let error = card_error(&two_channel_card("1 5 2 10", "c constr c-1 0.1"));
    assert!(error.contains("unknown parameter c"), "{error}");
}

#[test]
fn processes_without_a_rate_have_no_yield() {
    // Combine takes out a systematic that only acts on processes without a rate
    let extra = "gone lnN 1.5 - - -\nkept lnN 1.5 1.2 - -";
    let model = built(&two_channel_card("0 5 2 10", extra));
    assert!(model.index("gone").is_none());
    for value in [-5.0, 0.0, 5.0] {
        let yields = model.cell_yields(&at(&model, "kept", value));
        assert_eq!(yields[0], 0.0);
        assert!(
            yields.iter().all(|y| y.is_finite() && *y >= 0.0),
            "{yields:?}"
        );
    }
    assert!(model.nll(&model.initial).is_finite());
    let error = card_error(&two_channel_card("1 0 2 10", ""));
    assert!(error.contains("Bin a has no background"), "{error}");
}

/// A negative yield has no Poisson probability: infinity, which a fit reports, and not NaN.
#[test]
fn negative_rates_give_an_infinite_nll() {
    let model = built(&two_channel_card("1 -5 2 10", ""));
    for r in [0.0, 1.0, 4.0] {
        assert_eq!(model.nll(&at(&model, "r", r)), f64::INFINITY, "r = {r}");
    }
    // enough signal makes the sum positive again
    let compensated = model.nll(&at(&model, "r", 8.0));
    assert!(compensated.is_finite(), "{compensated}");
}

#[test]
fn extreme_asymmetric_lognormals_reach_their_kappas() {
    let extra = "up lnN - 1e-5/1e5 - 0.5/3\nsame lnN - 1.2/1.3 - 0.9/0.8";
    let model = built(&two_channel_card("1 5 2 10", extra));
    for (name, value, expected) in [
        ("up", 1.0, [5e5, 30.0]),
        ("up", -1.0, [5e-5, 5.0]),
        ("same", 1.0, [6.5, 8.0]),
        ("same", -1.0, [6.0, 9.0]),
        ("same", 0.0, [5.0, 10.0]),
    ] {
        let yields = model.cell_yields(&at(&model, name, value));
        for (got, expected) in [yields[1], yields[3]].into_iter().zip(expected) {
            let distance = (got / expected - 1.0).abs();
            assert!(distance < 1e-12, "{name} = {value}: {got} {expected}");
        }
    }
    // the interpolation meets the exponentials at |theta| = 0.5
    for theta in [-0.5, 0.5, -1e-3, 0.0, 0.7] {
        check_gradient(&model, &at(&model, "same", theta));
    }
    let far = model.nll(&at(&model, "up", 60.0));
    assert!(!far.is_nan(), "{far}");
    let error = card_error(&two_channel_card("1 5 2 10", "l lnN - 0/1.2 - -"));
    assert!(error.contains("lnN kappas must be > 0"), "{error}");
}

/// One channel `ch` with a signal and a background from `shapes.root`.
fn write_shape_card(dir: &Scratch, extra: &str) -> PathBuf {
    let text = format!(
        "imax 1\njmax 1\nkmax *\nshapes * * shapes.root $PROCESS $PROCESS_$SYSTEMATIC\n\
         bin ch\nobservation -1\nbin ch ch\nprocess sig bkg\nprocess 0 1\nrate -1 -1\n{extra}\n"
    );
    dir.write("card.txt", &text)
}

const DATA: (&str, &[f64]) = ("data_obs", &[12.0, 19.0, 6.0]);
const SIGNAL: (&str, &[f64]) = ("sig", &[1.0, 3.0, 2.0]);
const BACKGROUND: (&str, &[f64]) = ("bkg", &[10.0, 20.0, 5.0]);

#[test]
fn morphing_reaches_its_templates_and_is_smooth_there() {
    let dir = Scratch::new("morph");
    let (up, down) = ([12.0, 18.0, 6.0], [9.0, 22.0, 4.0]);
    dir.write_shapes(&[
        DATA,
        SIGNAL,
        BACKGROUND,
        ("bkg_jesUp", &up),
        ("bkg_jesDown", &down),
    ]);
    for kind in ["shape", "shapeN2"] {
        let model = load(&write_shape_card(&dir, &format!("jes {kind} - 1"))).unwrap();
        let background = |theta: f64| -> Vec<f64> {
            let yields = model.cell_yields(&at(&model, "jes", theta));
            let cells = yields.into_iter().zip(&model.is_signal);
            cells.filter(|(_, &s)| !s).map(|(y, _)| y).collect()
        };
        for (theta, template) in [(1.0, &up[..]), (0.0, BACKGROUND.1), (-1.0, &down[..])] {
            for (got, expected) in background(theta).iter().zip(template) {
                // the kappa of the integral has six decimals
                let distance = (got / expected - 1.0).abs();
                assert!(distance < 2e-6, "{kind} {theta}: {got} {expected}");
            }
        }
        for boundary in [-1.0, 1.0] {
            let inside = background(boundary * (1.0 - 1e-9));
            let outside = background(boundary * (1.0 + 1e-9));
            for (a, b) in inside.iter().zip(&outside) {
                assert!((a - b).abs() < 1e-6, "{kind} {boundary}: {a} {b}");
            }
            check_gradient(&model, &at(&model, "jes", boundary));
        }
        // far outside a linear morph would be negative: Combine crops it
        for theta in [-20.0, 20.0] {
            let yields = background(theta);
            assert!(
                yields.iter().all(|y| *y > 0.0 && y.is_finite()),
                "{yields:?}"
            );
        }
    }
}

#[test]
fn histograms_with_nan_or_infinity_are_refused() {
    let shapes = [
        DATA,
        SIGNAL,
        BACKGROUND,
        ("bkg_jesUp", &[12.0, 18.0, 6.0][..]),
        ("bkg_jesDown", &[9.0, 22.0, 4.0]),
    ];
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for k in 0..shapes.len() {
            let dir = Scratch::new("nonfinite");
            let mut shapes = shapes;
            let contents = [shapes[k].1[0], bad, shapes[k].1[2]];
            shapes[k].1 = &contents;
            dir.write_shapes(&shapes);
            let result = load(&write_shape_card(&dir, "jes shape - 1"));
            let error = result
                .err()
                .unwrap_or_else(|| panic!("{} {bad}", shapes[k].0));
            assert!(error.contains("integral"), "{} {bad}: {error}", shapes[k].0);
        }
    }
}

/// The square root of a negative sum of squared weights is NaN.
#[test]
fn mc_statistics_need_finite_errors() {
    let dir = Scratch::new("errors");
    let mut shapes = Directory::new();
    for (name, contents) in [DATA, SIGNAL, BACKGROUND] {
        let axis = Axis::Variable(vec![0.0, 1.0, 2.0, 3.0]);
        let histogram = Histogram::new(HistogramClass::TH1D, name, name, axis);
        let variances = if name == "bkg" {
            [1.0, -1.0, 1.0]
        } else {
            [1.0; 3]
        };
        let histogram = histogram.with_values(contents).with_variances(&variances);
        shapes.add_histogram(histogram).unwrap();
    }
    let path = dir.0.join("shapes.root");
    shapes.write_file(&path, &Options::default()).unwrap();
    let error = load(&write_shape_card(&dir, "* autoMCStats 10"))
        .err()
        .unwrap();
    assert!(error.contains("bkg in ch: autoMCStats needs"), "{error}");
    // without autoMCStats nothing uses them
    let model = load(&write_shape_card(&dir, "")).unwrap();
    assert!(model.nll(&model.initial).is_finite());
}

#[test]
fn mc_statistics_of_empty_bins_stay_finite() {
    let dir = Scratch::new("empty_bins");
    // a bin without data, one without background, one without either
    dir.write_shapes(&[
        ("data_obs", &[0.0, 3.0, 0.0, 9.0]),
        ("sig", &[1.0, 1.0, 0.0, 2.0]),
        ("bkg", &[4.0, 0.0, 0.0, 8.0]),
    ]);
    for threshold in ["0", "10", "1e9"] {
        let model = load(&write_shape_card(
            &dir,
            &format!("* autoMCStats {threshold}"),
        ))
        .unwrap();
        for r in [0.01, 1.0, 3.0] {
            let params = at(&model, "r", r);
            assert!(model.nll(&params).is_finite(), "{threshold} r = {r}");
            check_gradient(&model, &params);
        }
        // three events and nothing expected
        let nll = model.nll(&at(&model, "r", 0.0));
        assert!(!nll.is_nan() && nll > 10.0, "{threshold}: {nll}");
    }
}

/// A file may be cut or damaged anywhere: an error or a card, and no panic or huge allocation.
#[test]
fn damaged_shapes_files_are_errors() {
    let dir = Scratch::new("damaged");
    dir.write_shapes(&[DATA, SIGNAL, BACKGROUND]);
    let card = write_shape_card(&dir, "");
    let path = dir.0.join("shapes.root");
    let intact = std::fs::read(&path).unwrap();
    assert!(load(&card).is_ok());
    let mut refused = 0;
    for at in (0..300).chain((300..intact.len()).step_by(37)) {
        for byte in [0x00, 0x7F, 0xFF] {
            let mut damaged = intact.clone();
            damaged[at] = byte;
            std::fs::write(&path, &damaged).unwrap();
            if let Ok(model) = load(&card) {
                assert!(!model.nll(&model.initial).is_nan(), "byte {at}");
            } else {
                refused += 1;
            }
        }
    }
    assert!(refused > 50, "{refused}");
    for length in [0, 3, 63, 64, 100, intact.len() / 2, intact.len() - 1] {
        std::fs::write(&path, &intact[..length]).unwrap();
        assert!(load(&card).is_err(), "{length} bytes");
    }
}

/// Every line cut short or with a word replaced: the reader indexes words by position.
#[test]
fn damaged_cards_are_errors() {
    let extra = "l lnN 1.1 0.9/1.2 - 1.3\nu lnU - 1.5 - -\ng gmN 5 - 1 - -\nm gmM 0.1 - 0.2 -\n\
                 t trG 0.1 -0.1 - -\nf unif -1 1 0.1 - - -\nd dFD 2 - 0.1 - -\n\
                 x rateParam a bkg 1 [0,2]\ny rateParam b bkg @0*2 x\np param 0 -1/+1 [-3,3]\n\
                 c constr x-p {x,p} 0.1\ne extArg 1 [0,2]\nq flatParam\nz discrete\n\
                 grp group = l u\ngrp group += g\n* autoMCStats 10 1 1\nnuisance edit drop * * u";
    let text = two_channel_card("1 5 2 10", extra);
    assert!(
        datacard::parse("card.txt", &text).is_ok(),
        "{:?}",
        datacard::parse("card.txt", &text)
    );
    let lines: Vec<&str> = text.lines().collect();
    let odd = [
        "nan", "inf", "-", "", "1e999", "-1", "[", "[1,0]", "@9", "a/b", "é", "=",
    ];
    let mut refused = 0;
    for (n, line) in lines.iter().enumerate() {
        let words: Vec<&str> = line.split(' ').collect();
        let mut variants: Vec<Vec<&str>> = (0..words.len()).map(|k| words[..k].to_vec()).collect();
        for k in 0..words.len() {
            for word in odd {
                let mut variant = words.clone();
                variant[k] = word;
                variants.push(variant);
            }
        }
        for variant in variants {
            let mut damaged = lines.clone();
            let line = variant.join(" ");
            damaged[n] = &line;
            let card = datacard::parse("card.txt", &damaged.join("\n"));
            match card
                .map_err(|e| e.to_string())
                .and_then(|card| Model::new(&card, None).map_err(|e| e.to_string()))
            {
                Ok(model) => assert!(!model.nll(&model.initial).is_nan(), "{line}"),
                Err(e) => {
                    assert!(!e.is_empty());
                    refused += 1;
                }
            }
        }
    }
    assert!(refused > 500, "{refused}");
}

/// The fields of a `Snapshot` are public: arrays that do not fit each other are an error, not a panic.
#[test]
fn snapshots_with_arrays_of_other_lengths_are_refused() {
    let model = built(&two_channel_card("1 5 2 10", "l lnN 1.1 1.2 - -"));
    let intact = Snapshot::capture_state(&model, "clean", None);
    let cuts: [fn(&mut Snapshot); 6] = [
        |s| s.values.truncate(1),
        |s| s.gobs.clear(),
        |s| s.bb_values.truncate(1),
        |s| s.bb_bounds.clear(),
        |s| s.bb_frozen.truncate(1),
        |s| s.channel_mask.clear(),
    ];
    for cut in cuts {
        let mut snapshot = intact.clone();
        cut(&mut snapshot);
        let error = snapshot.apply(&mut model.clone(), false).unwrap_err();
        assert!(error.contains("mismatched lengths"), "{error}");
    }
    assert!(intact.apply(&mut model.clone(), false).is_ok());
}

/// The singular value decomposition panicked on them.
#[test]
fn migration_matrix_of_infinite_yields_is_refused() {
    let extra = "x rateParam a sig 1/@0 z\nz rateParam b bkg 1 [-1,1]";
    let model = built(&two_channel_card("1 5 2 10", extra));
    let truth = ["sig".to_string(), "bkg".to_string()];
    assert!(migration_matrix(&model, &truth, None).is_ok());
    for value in [0.0, f64::NAN] {
        let error = migration_matrix(&model, &truth, Some(&at(&model, "z", value))).unwrap_err();
        assert!(error.contains("not finite"), "{error}");
    }
}
