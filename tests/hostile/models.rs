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

#[test]
fn channels_with_one_name_are_refused() {
    // The cells of `a` went to one of the two, and the other had an observation without a prediction
    let text = two_channel_card("1 5 2 10", "").replace("bin a b\n", "bin a a\n");
    let text = text.replace("bin a a b b", "bin a a a a");
    let text = text.replace("process sig bkg sig bkg", "process sig bkg sig2 bkg2");
    let error = card_error(&text);
    assert!(error.contains("channel a appears twice"), "{error}");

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
